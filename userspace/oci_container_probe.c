#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/sem.h>
#include <sys/shm.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/user.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

/* Self-contained Linux UAPI definitions (musl-gcc does not ship Linux UAPI headers). */
#define NETLINK_AUDIT 9
struct sockaddr_nl {
    unsigned short nl_family;
    unsigned short nl_pad;
    uint32_t nl_pid;
    uint32_t nl_groups;
};

struct sock_filter {
    uint16_t code;
    uint8_t jt;
    uint8_t jf;
    uint32_t k;
};
struct sock_fprog {
    unsigned short len;
    struct sock_filter *filter;
};
struct seccomp_data {
    int nr;
    uint32_t arch;
    uint64_t instruction_pointer;
    uint64_t args[6];
};

#define BPF_LD 0x00
#define BPF_W 0x00
#define BPF_ABS 0x20
#define BPF_JMP 0x05
#define BPF_JEQ 0x10
#define BPF_K 0x00
#define BPF_RET 0x06
#define BPF_STMT(code, k) { (uint16_t)(code), 0, 0, (uint32_t)(k) }
#define BPF_JUMP(code, k, jt, jf) { (uint16_t)(code), (uint8_t)(jt), (uint8_t)(jf), (uint32_t)(k) }

#define SECCOMP_RET_ERRNO 0x00050000U
#define SECCOMP_RET_ALLOW 0x7fff0000U
#define SECCOMP_RET_DATA 0x0000ffffU

/*
 * Nilix N5 (#69) & N6 (#70) End-to-End Ring-3 QEMU Verification Probe.
 *
 * Exercises:
 *   N5 (#69):
 *     1. OCI bundle + overlayfs rootfs mount / copy-up isolation / BusyBox exec / umount2
 *     2. Namespaces (UTS/IPC/cgroup) unshare + /proc/self/ns inode transitions + setns
 *     3. cgroup v2 mount + delegation + /proc/self/cgroup membership
 *     4. SysV IPC (shmget/shmat/shmctl + semget/semop/semctl) in isolated IPC ns
 *     5. Seccomp-BPF + SECCOMP_FILTER_FLAG_TSYNC across multi-threaded container
 *     6. Container network connectivity over real virtio-net SLIRP hostfwd + firewall
 *   N6 (#70, QEMU/software scope; bare-metal physical VT-d split to #261):
 *     7. ptrace (PTRACE_TRACEME / PTRACE_GETREGS / PTRACE_CONT)
 *     8. NETLINK_AUDIT, lsm_list_modules(461), tracefs kprobes/function_graph,
 *        bpf(BPF_BTF_LOAD=18), hugetlbfs + /proc/vmstat, map_shadow_stack(453) ABI
 */

#ifndef SYS_kcmp
#define SYS_kcmp 312
#endif
#ifndef SYS_bpf
#define SYS_bpf 321
#endif
#ifndef SYS_map_shadow_stack
#define SYS_map_shadow_stack 453
#endif
#ifndef SYS_lsm_list_modules
#define SYS_lsm_list_modules 461
#endif
#ifndef SECCOMP_SET_MODE_FILTER
#define SECCOMP_SET_MODE_FILTER 1
#endif
#ifndef SECCOMP_FILTER_FLAG_TSYNC
#define SECCOMP_FILTER_FLAG_TSYNC (1UL << 0)
#endif
#ifndef CLONE_NEWCGROUP
#define CLONE_NEWCGROUP 0x02000000
#endif

static void die(const char *tag, int err) {
    fprintf(stderr, "OCI-PROBE-ERROR %s errno=%d (%s)\n", tag, err, strerror(err));
    fflush(stderr);
    _exit(1);
}

static void mkdir_p(const char *path) {
    if (mkdir(path, 0755) != 0 && errno != EEXIST) {
        die(path, errno);
    }
}

static void read_link_or_die(const char *path, char *buf, size_t sz) {
    ssize_t n = readlink(path, buf, sz - 1);
    if (n <= 0) {
        die(path, errno);
    }
    buf[n] = '\0';
}

static int run_busybox_cmd(const char *bb_path, const char *cmd, char *out, size_t out_sz) {
    int pfd[2];
    if (pipe(pfd) != 0) {
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        char *const argv[] = {(char *)"sh", (char *)"-c", (char *)cmd, NULL};
        char *const envp[] = {(char *)"PATH=/tmp/oci/merged/bin:/mnt/test/bin:/bin", NULL};
        execve(bb_path, argv, envp);
        _exit(127);
    }
    close(pfd[1]);
    size_t total = 0;
    while (total + 1 < out_sz) {
        ssize_t r = read(pfd[0], out + total, out_sz - 1 - total);
        if (r <= 0) {
            break;
        }
        total += (size_t)r;
    }
    out[total] = '\0';
    close(pfd[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}

static void test_n5_overlayfs_and_oci_bundle(void) {
    /* Verify OCI config.json exists in staged bundle. */
    struct stat st;
    if (stat("/mnt/test/oci/config.json", &st) != 0 || st.st_size == 0) {
        die("oci_config_json", errno);
    }

    mkdir_p("/tmp/oci");
    mkdir_p("/tmp/oci/upper");
    mkdir_p("/tmp/oci/work");
    mkdir_p("/tmp/oci/merged");

    const char *opts = "lowerdir=/mnt/test/oci/lower,upperdir=/tmp/oci/upper,workdir=/tmp/oci/work";
    if (mount("overlay", "/tmp/oci/merged", "overlay", 0, opts) != 0) {
        die("mount_overlay", errno);
    }

    /* Read lower file via merged rootfs, then test copy-up write isolation. */
    int fd = open("/tmp/oci/merged/etc/oci-release", O_RDONLY);
    if (fd < 0) {
        die("overlay_open_lower", errno);
    }
    char rel[64] = {0};
    ssize_t n = read(fd, rel, sizeof(rel) - 1);
    close(fd);
    if (n <= 0 || strstr(rel, "NILIX-OCI-LOWER") == NULL) {
        die("overlay_lower_content", EINVAL);
    }

    /* Write a new file into merged -> lands in upper, NOT lower. */
    int wfd = open("/tmp/oci/merged/etc/container-copyup", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (wfd < 0) {
        die("overlay_write_upper", errno);
    }
    const char *tok = "COPYUP-OK\n";
    if (write(wfd, tok, strlen(tok)) != (ssize_t)strlen(tok)) {
        die("overlay_write_bytes", errno);
    }
    close(wfd);

    if (stat("/tmp/oci/upper/etc/container-copyup", &st) != 0) {
        die("overlay_upper_missing", errno);
    }
    if (stat("/mnt/test/oci/lower/etc/container-copyup", &st) == 0) {
        die("overlay_lower_mutated", EEXIST);
    }

    /* Execute BusyBox directly out of the overlayfs merged rootfs. */
    char out[128] = {0};
    if (run_busybox_cmd("/tmp/oci/merged/bin/busybox", "echo OVERLAY-BUSYBOX-EXEC-OK", out, sizeof(out)) != 0 ||
        strstr(out, "OVERLAY-BUSYBOX-EXEC-OK") == NULL) {
        die("overlay_busybox_exec", EIO);
    }

    printf("OCI-MOUNT-OVERLAY-OK\n");
    fflush(stdout);
}

static void test_n5_namespaces_and_setns(void) {
    char uts0[64], ipc0[64], cgrp0[64];
    read_link_or_die("/proc/self/ns/uts", uts0, sizeof(uts0));
    read_link_or_die("/proc/self/ns/ipc", ipc0, sizeof(ipc0));
    read_link_or_die("/proc/self/ns/cgroup", cgrp0, sizeof(cgrp0));

    int orig_uts_fd = open("/proc/self/ns/uts", O_RDONLY);
    if (orig_uts_fd < 0) {
        die("open_orig_uts_ns", errno);
    }

    struct utsname host_uts;
    if (uname(&host_uts) != 0) {
        die("uname_host", errno);
    }

    if (unshare(CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWCGROUP) != 0) {
        die("unshare_uts_ipc_cgroup", errno);
    }

    char uts1[64], ipc1[64], cgrp1[64];
    read_link_or_die("/proc/self/ns/uts", uts1, sizeof(uts1));
    read_link_or_die("/proc/self/ns/ipc", ipc1, sizeof(ipc1));
    read_link_or_die("/proc/self/ns/cgroup", cgrp1, sizeof(cgrp1));

    if (strcmp(uts0, uts1) == 0 || strcmp(ipc0, ipc1) == 0 || strcmp(cgrp0, cgrp1) == 0) {
        die("ns_inodes_unchanged", EINVAL);
    }

    const char *cname = "nilix-oci-n5";
    if (sethostname(cname, strlen(cname)) != 0) {
        die("sethostname_container", errno);
    }
    struct utsname cont_uts;
    if (uname(&cont_uts) != 0 || strcmp(cont_uts.nodename, cname) != 0) {
        die("uname_container_mismatch", EINVAL);
    }

    /* Verify setns() restores original UTS namespace and then re-enters container UTS. */
    int cont_uts_fd = open("/proc/self/ns/uts", O_RDONLY);
    if (cont_uts_fd < 0) {
        die("open_cont_uts_ns", errno);
    }
    if (setns(orig_uts_fd, CLONE_NEWUTS) != 0) {
        die("setns_restore_host_uts", errno);
    }
    struct utsname back_uts;
    if (uname(&back_uts) != 0 || strcmp(back_uts.nodename, host_uts.nodename) != 0) {
        die("setns_host_uts_mismatch", EINVAL);
    }
    if (setns(cont_uts_fd, CLONE_NEWUTS) != 0) {
        die("setns_reenter_cont_uts", errno);
    }
    close(orig_uts_fd);
    close(cont_uts_fd);

    printf("OCI-NAMESPACES-SETNS-OK\n");
    fflush(stdout);
}

static void test_n5_cgroupv2(void) {
    mkdir_p("/sys");
    mkdir_p("/sys/fs");
    mkdir_p("/sys/fs/cgroup");
    if (mount("cgroup2", "/sys/fs/cgroup", "cgroup2", 0, NULL) != 0 && errno != EBUSY) {
        die("mount_cgroup2", errno);
    }
    mkdir_p("/sys/fs/cgroup/oci-n5");

    int fd = open("/sys/fs/cgroup/oci-n5/cgroup.procs", O_WRONLY);
    if (fd < 0) {
        die("open_cgroup_procs", errno);
    }
    char pid_buf[32];
    int len = snprintf(pid_buf, sizeof(pid_buf), "%d\n", (int)getpid());
    if (write(fd, pid_buf, (size_t)len) != len) {
        die("write_cgroup_procs", errno);
    }
    close(fd);

    int cfd = open("/proc/self/cgroup", O_RDONLY);
    if (cfd < 0) {
        die("open_proc_self_cgroup", errno);
    }
    char cbuf[256] = {0};
    ssize_t n = read(cfd, cbuf, sizeof(cbuf) - 1);
    close(cfd);
    if (n <= 0 || strstr(cbuf, "oci-n5") == NULL) {
        die("proc_self_cgroup_missing", EINVAL);
    }

    printf("OCI-CGROUPV2-OK\n");
    fflush(stdout);
}

static void test_n5_sysv_ipc(void) {
    int shmid = shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0600);
    if (shmid < 0) {
        die("shmget", errno);
    }
    char *addr = (char *)shmat(shmid, NULL, 0);
    if (addr == (void *)-1) {
        die("shmat", errno);
    }
    strcpy(addr, "NILIX-SYSV-SHM-OK");
    if (strcmp(addr, "NILIX-SYSV-SHM-OK") != 0) {
        die("shm_verify", EIO);
    }
    if (shmdt(addr) != 0) {
        die("shmdt", errno);
    }
    if (shmctl(shmid, IPC_RMID, NULL) != 0) {
        die("shmctl_rmid", errno);
    }

    int semid = semget(IPC_PRIVATE, 1, IPC_CREAT | 0600);
    if (semid < 0) {
        die("semget", errno);
    }
    if (semctl(semid, 0, SETVAL, 1) != 0) {
        die("semctl_setval", errno);
    }
    struct sembuf op = {.sem_num = 0, .sem_op = -1, .sem_flg = 0};
    if (semop(semid, &op, 1) != 0) {
        die("semop_dec", errno);
    }
    if (semctl(semid, 0, IPC_RMID) != 0) {
        die("semctl_rmid", errno);
    }

    printf("OCI-SYSV-IPC-OK\n");
    fflush(stdout);
}

static volatile int g_tsync_ready = 0;
static volatile int g_tsync_go = 0;
static volatile int g_tsync_worker_errno = 0;

static void *tsync_worker(void *arg) {
    (void)arg;
    __sync_synchronize();
    g_tsync_ready = 1;
    __sync_synchronize();
    while (!g_tsync_go) {
        usleep(1000);
    }
    errno = 0;
    long r = syscall(SYS_kcmp, getpid(), getpid(), 0, 0, 0);
    g_tsync_worker_errno = (r == -1) ? errno : -1;
    return NULL;
}

static void test_n5_seccomp_tsync(void) {
    /* Run TSYNC test in a dedicated child so parent remains unrestricted for N6 tests. */
    pid_t pid = fork();
    if (pid < 0) {
        die("fork_tsync", errno);
    }
    if (pid == 0) {
        pthread_t tid;
        if (pthread_create(&tid, NULL, tsync_worker, NULL) != 0) {
            _exit(2);
        }
        while (!g_tsync_ready) {
            usleep(1000);
        }
        if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
            _exit(3);
        }
        struct sock_filter filter[] = {
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, nr)),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_kcmp, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        };
        struct sock_fprog prog = {
            .len = (unsigned short)(sizeof(filter) / sizeof(filter[0])),
            .filter = filter,
        };
        if (syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &prog) != 0) {
            _exit(4);
        }
        errno = 0;
        long self_r = syscall(SYS_kcmp, getpid(), getpid(), 0, 0, 0);
        if (self_r != -1 || errno != EPERM) {
            _exit(5);
        }
        __sync_synchronize();
        g_tsync_go = 1;
        __sync_synchronize();
        pthread_join(tid, NULL);
        if (g_tsync_worker_errno != EPERM) {
            _exit(6);
        }
        _exit(0);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        die("seccomp_tsync_child", WIFEXITED(status) ? WEXITSTATUS(status) : EFAULT);
    }
    printf("OCI-SECCOMP-TSYNC-OK\n");
    fflush(stdout);
}

static void test_n5_container_network(void) {
    /* Allow TCP dport 8080 through Nilix firewall. */
    int fw = open("/proc/net/firewall", O_WRONLY);
    if (fw < 0) {
        die("open_firewall", errno);
    }
    const char *rule = "allow tcp dport 8080\n";
    if (write(fw, rule, strlen(rule)) != (ssize_t)strlen(rule)) {
        die("write_firewall", errno);
    }
    close(fw);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        die("socket_tcp", errno);
    }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(8080);

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        die("bind_8080", errno);
    }
    if (listen(srv, 4) != 0) {
        die("listen_8080", errno);
    }

    printf("OCI-NET-READY\n");
    fflush(stdout);

    int cli = accept(srv, NULL, NULL);
    if (cli < 0) {
        die("accept_8080", errno);
    }
    char req[512] = {0};
    (void)read(cli, req, sizeof(req) - 1);

    /* Query live hostname & overlayfs content from container BusyBox. */
    char bb_out[128] = {0};
    if (run_busybox_cmd("/tmp/oci/merged/bin/busybox", "uname -n", bb_out, sizeof(bb_out)) != 0) {
        die("container_uname_busybox", EIO);
    }
    char *nl = strchr(bb_out, '\n');
    if (nl) {
        *nl = '\0';
    }

    char body[256];
    int body_len = snprintf(body, sizeof(body), "NILIX-OCI-N5-CONTAINER-OK host=%s\n", bb_out);
    char resp[512];
    int resp_len = snprintf(
        resp,
        sizeof(resp),
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
        body_len,
        body
    );
    if (write(cli, resp, (size_t)resp_len) != resp_len) {
        die("write_http_resp", errno);
    }
    close(cli);
    close(srv);

    /* Cleanly unmount overlayfs to prove umount2 works end-to-end. */
    if (umount2("/tmp/oci/merged", 0) != 0) {
        die("umount2_overlay", errno);
    }

    printf("OCI-CONTAINER-NET-OK\n");
    fflush(stdout);
}

static void test_n6_ptrace(void) {
    pid_t child = fork();
    if (child < 0) {
        die("fork_ptrace", errno);
    }
    if (child == 0) {
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0) {
            _exit(2);
        }
        raise(SIGSTOP);
        _exit(0);
    }

    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFSTOPPED(status)) {
        die("ptrace_wait_stop", errno);
    }
    struct user_regs_struct regs;
    memset(&regs, 0, sizeof(regs));
    if (ptrace(PTRACE_GETREGS, child, NULL, &regs) != 0 || regs.rip == 0 || regs.rsp == 0) {
        die("ptrace_getregs", errno);
    }
    if (ptrace(PTRACE_CONT, child, NULL, NULL) != 0) {
        die("ptrace_cont", errno);
    }
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        die("ptrace_wait_exit", errno);
    }
    printf("N6-PTRACE-OK\n");
    fflush(stdout);
}

static void test_n6_audit_lsm_trace_btf_hugetlb(void) {
    /* 1. NETLINK_AUDIT socket open + bind. */
    int nl = socket(AF_NETLINK, SOCK_RAW, NETLINK_AUDIT);
    if (nl < 0) {
        die("socket_netlink_audit", errno);
    }
    struct sockaddr_nl nl_addr;
    memset(&nl_addr, 0, sizeof(nl_addr));
    nl_addr.nl_family = AF_NETLINK;
    if (bind(nl, (struct sockaddr *)&nl_addr, sizeof(nl_addr)) != 0) {
        die("bind_netlink_audit", errno);
    }
    close(nl);

    /* 2. lsm_list_modules(461). */
    uint64_t lsm_ids[8] = {0};
    uint32_t lsm_sz = sizeof(lsm_ids);
    long n_lsm = syscall(SYS_lsm_list_modules, lsm_ids, &lsm_sz, 0);
    if (n_lsm < 1) {
        die("lsm_list_modules", errno);
    }

    /* 3. tracefs mount + available_tracers + kprobe_events + trace_marker. */
    mkdir_p("/sys");
    mkdir_p("/sys/kernel");
    mkdir_p("/sys/kernel/tracing");
    if (mount("tracefs", "/sys/kernel/tracing", "tracefs", 0, NULL) != 0 && errno != EBUSY) {
        die("mount_tracefs", errno);
    }
    int afd = open("/sys/kernel/tracing/available_tracers", O_RDONLY);
    if (afd < 0) {
        die("open_available_tracers", errno);
    }
    char tbuf[128] = {0};
    ssize_t tn = read(afd, tbuf, sizeof(tbuf) - 1);
    close(afd);
    if (tn <= 0 || strstr(tbuf, "function_graph") == NULL || strstr(tbuf, "uprobe") == NULL) {
        die("tracefs_tracers_missing", EINVAL);
    }
    int kfd = open("/sys/kernel/tracing/kprobe_events", O_WRONLY);
    if (kfd < 0) {
        die("open_kprobe_events", errno);
    }
    const char *kp = "p:n6probe do_sys_open+0x0\n";
    if (write(kfd, kp, strlen(kp)) != (ssize_t)strlen(kp)) {
        die("write_kprobe_events", errno);
    }
    close(kfd);

    /* 4. eBPF BTF load (BPF_BTF_LOAD = 18). */
    uint8_t btf_blob[32];
    memset(btf_blob, 0, sizeof(btf_blob));
    btf_blob[0] = 0x9f;
    btf_blob[1] = 0xeb; /* BTF_MAGIC = 0xeb9f */
    btf_blob[2] = 1;    /* version = 1 */
    btf_blob[4] = 24;   /* hdr_len = 24 */
    btf_blob[20] = 8;   /* str_len = 8 */
    memcpy(&btf_blob[24], "\0nilix\0\0", 8);

    uint8_t bpf_attr[128];
    memset(bpf_attr, 0, sizeof(bpf_attr));
    uint64_t btf_ptr = (uint64_t)(uintptr_t)btf_blob;
    uint32_t btf_sz = sizeof(btf_blob);
    memcpy(&bpf_attr[0], &btf_ptr, sizeof(btf_ptr));
    memcpy(&bpf_attr[16], &btf_sz, sizeof(btf_sz));
    long btf_fd = syscall(SYS_bpf, 18 /* BPF_BTF_LOAD */, bpf_attr, 32);
    if (btf_fd < 0) {
        die("bpf_btf_load", errno);
    }
    close((int)btf_fd);

    /* 5. hugetlbfs mount + /proc/vmstat readability. */
    mkdir_p("/tmp/huge");
    if (mount("hugetlbfs", "/tmp/huge", "hugetlbfs", 0, "pagesize=2M") != 0) {
        die("mount_hugetlbfs", errno);
    }
    int vfd = open("/proc/vmstat", O_RDONLY);
    if (vfd < 0) {
        die("open_proc_vmstat", errno);
    }
    char vbuf[256] = {0};
    ssize_t vn = read(vfd, vbuf, sizeof(vbuf) - 1);
    close(vfd);
    if (vn <= 0 || strstr(vbuf, "pgscan_kswapd") == NULL) {
        die("proc_vmstat_content", EINVAL);
    }
    (void)umount2("/tmp/huge", 0);

    /* 6. map_shadow_stack(453) fail-closed flag validation. */
    errno = 0;
    long ss = syscall(SYS_map_shadow_stack, 0, 4096, 0xdeadU);
    if (ss != -1 || errno != EINVAL) {
        die("map_shadow_stack_abi", errno);
    }

    printf("N6-AUDIT-LSM-TRACE-BPF-OK\n");
    fflush(stdout);
}

int main(void) {
    test_n5_overlayfs_and_oci_bundle();
    test_n5_namespaces_and_setns();
    test_n5_cgroupv2();
    test_n5_sysv_ipc();
    test_n5_seccomp_tsync();
    test_n5_container_network();
    test_n6_ptrace();
    test_n6_audit_lsm_trace_btf_hugetlb();
    printf("OCI-N5-N6-PROBE-DONE\n");
    fflush(stdout);
    return 0;
}
