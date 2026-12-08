#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PR_SET_VMA
#define PR_SET_VMA 0x53564d41
#endif
#ifndef PR_SET_VMA_ANON_NAME
#define PR_SET_VMA_ANON_NAME 0
#endif
#ifndef PR_SET_CHILD_SUBREAPER
#define PR_SET_CHILD_SUBREAPER 36
#endif
#ifndef PR_GET_CHILD_SUBREAPER
#define PR_GET_CHILD_SUBREAPER 37
#endif

/* ============================================================================
 * Phase 4 Demand-Paged ELF payloads (> 96 KiB on disk, well above 64 KiB cap)
 * ============================================================================ */

#define RODATA_PAGES 24
#define RODATA_SIZE (RODATA_PAGES * 4096)
#define DATA_SIZE (4 * 4096)
#define BSS_SIZE (8 * 4096)

#define REP4(x) x, x, x, x
#define REP16(x) REP4(x), REP4(x), REP4(x), REP4(x)
#define REP64(x) REP16(x), REP16(x), REP16(x), REP16(x)
#define REP256(x) REP64(x), REP64(x), REP64(x), REP64(x)
#define REP1024(x) REP256(x), REP256(x), REP256(x), REP256(x)
#define PAGE4096(v) REP1024(v), REP1024(v), REP1024(v), REP1024(v)

/* 24 distinct 4 KiB pages in .rodata so every page can be verified uniquely */
__attribute__((aligned(4096)))
static const unsigned char demand_rodata_payload[RODATA_SIZE] = {
    PAGE4096(0x11), PAGE4096(0x12), PAGE4096(0x13), PAGE4096(0x14),
    PAGE4096(0x15), PAGE4096(0x16), PAGE4096(0x17), PAGE4096(0x18),
    PAGE4096(0x21), PAGE4096(0x22), PAGE4096(0x23), PAGE4096(0x24),
    PAGE4096(0x25), PAGE4096(0x26), PAGE4096(0x27), PAGE4096(0x28),
    PAGE4096(0x31), PAGE4096(0x32), PAGE4096(0x33), PAGE4096(0x34),
    PAGE4096(0x35), PAGE4096(0x36), PAGE4096(0x37), PAGE4096(0x38),
};

static const unsigned char expected_page_byte[RODATA_PAGES] = {
    0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
    0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38,
};

/* Separate 4 KiB-aligned .rodata page holding a path string never touched from
 * Ring-3 before open(2), exercising Ring-0 copy_user_cstring demand fault-in. */
__attribute__((aligned(4096)))
static const char demand_rodata_path[4096] = "/proc/filesystems";

/* 16 KiB writable initialized .data payload (4 pages) */
__attribute__((aligned(4096)))
static unsigned char demand_data_payload[DATA_SIZE] = {
    PAGE4096(0x5a), PAGE4096(0x6b), PAGE4096(0x7c), PAGE4096(0x8d),
};

/* 32 KiB zero-initialized .bss payload (8 pages) */
__attribute__((aligned(4096)))
static unsigned char demand_bss_payload[BSS_SIZE];

static void fail(const char *tag, const char *msg) {
    printf("PHASE3-FAIL [%s]: %s (errno=%d)\n", tag, msg, errno);
    fflush(stdout);
    _exit(1);
}

static ssize_t read_file_str(const char *path, char *buf, size_t cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return -1;
    }
    ssize_t n = read(fd, buf, cap - 1);
    int saved = errno;
    close(fd);
    errno = saved;
    if (n < 0) {
        return -1;
    }
    buf[n] = '\0';
    return n;
}

static int write_file_str(const char *path, const char *val) {
    int fd = open(path, O_WRONLY);
    if (fd < 0) {
        return -1;
    }
    size_t len = strlen(val);
    ssize_t n = write(fd, val, len);
    int saved = errno;
    close(fd);
    errno = saved;
    return (n == (ssize_t)len) ? 0 : -1;
}

/* ============================================================================
 * Phase 4 Demand-Paged Child Entry
 * ============================================================================ */

static long read_self_vmrss_kb(void) {
    char buf[4096];
    if (read_file_str("/proc/self/status", buf, sizeof(buf)) <= 0) {
        return -1;
    }
    const char *p = strstr(buf, "VmRSS:");
    if (!p) {
        return -1;
    }
    p += 6;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    return strtol(p, NULL, 10);
}

static int run_demand_child(const char *tag, const char *self_path) {
    /* 0. Snapshot VmRSS before touching any of the 144 KiB .rodata/.data/.bss
     *    payload pages. Under eager loading VmRSS would already include them;
     *    under demand-paged ELF loading VmRSS grows dynamically by >= 96 KiB. */
    long rss_before = read_self_vmrss_kb();
    if (rss_before < 0) {
        fail("demand-child", "failed reading initial VmRSS from /proc/self/status");
    }

    /* 0b. Verify Linux deny_write_access: while demand-paged ELF is active,
     *     opening the backing binary for write or truncating it must fail EBUSY. */
    errno = 0;
    int wfd = open(self_path, O_WRONLY);
    if (wfd >= 0 || errno != EBUSY) {
        if (wfd >= 0) close(wfd);
        fail("demand-child", "open(O_WRONLY) on active demand ELF did not fail EBUSY");
    }
    errno = 0;
    if (truncate(self_path, 0) == 0 || errno != EBUSY) {
        fail("demand-child", "truncate() on active demand ELF did not fail EBUSY");
    }

    /* 1. Ring-0 copy_user_cstring fault-in on untouched .rodata page */
    int ffd = open(demand_rodata_path, O_RDONLY);
    if (ffd < 0) {
        fail("demand-child", "open(demand_rodata_path) failed");
    }
    close(ffd);

    /* 2. Ring-0 copy_from_user (write) + copy_to_user (read) on untouched
     *    .rodata page #16 and untouched .bss page #4 via pipe */
    int pfd[2];
    if (pipe(pfd) != 0) {
        fail("demand-child", "pipe failed");
    }
    ssize_t wr = write(pfd[1], &demand_rodata_payload[16 * 4096], 64);
    if (wr != 64) {
        fail("demand-child", "write from untouched .rodata failed");
    }
    ssize_t rd = read(pfd[0], &demand_bss_payload[4 * 4096], 64);
    if (rd != 64) {
        fail("demand-child", "read into untouched .bss failed");
    }
    close(pfd[0]);
    close(pfd[1]);
    for (int i = 0; i < 64; i++) {
        if (demand_bss_payload[4 * 4096 + i] != expected_page_byte[16]) {
            fail("demand-child", "usercopy .rodata -> .bss byte mismatch");
        }
    }

    /* 3. Verify untouched .bss pages are strictly zero */
    for (int p = 0; p < 8; p++) {
        if (p == 4) {
            continue;
        }
        if (demand_bss_payload[p * 4096] != 0 ||
            demand_bss_payload[p * 4096 + 4095] != 0) {
            fail("demand-child", "untouched .bss page not zero");
        }
    }

    /* 4. mprotect materialization on untouched .data pages (pages 2..4) */
    if (mprotect(&demand_data_payload[2 * 4096], 2 * 4096, PROT_READ) != 0) {
        fail("demand-child", "mprotect(PROT_READ) on demand .data failed");
    }
    if (demand_data_payload[2 * 4096] != 0x7c ||
        demand_data_payload[3 * 4096 + 4095] != 0x8d) {
        fail("demand-child", "mprotect materialized .data content mismatch");
    }
    if (mprotect(&demand_data_payload[2 * 4096], 2 * 4096,
                 PROT_READ | PROT_WRITE) != 0) {
        fail("demand-child", "mprotect(PROT_READ|PROT_WRITE) failed");
    }
    demand_data_payload[2 * 4096] = 0xa5;
    if (demand_data_payload[2 * 4096] != 0xa5) {
        fail("demand-child", "write after mprotect(RW) mismatch");
    }

    /* 5. Ring-3 read faults on first 20 pages of .rodata (leave pages 20..23
     *    untouched for fork() inheritance test below) */
    for (int p = 0; p < 20; p++) {
        unsigned char expect = expected_page_byte[p];
        if (demand_rodata_payload[p * 4096] != expect ||
            demand_rodata_payload[p * 4096 + 2048] != expect ||
            demand_rodata_payload[p * 4096 + 4095] != expect) {
            fail("demand-child", ".rodata page content mismatch");
        }
    }

    /* 6. fork() inheriting unfaulted demand-ELF tail pages (20..23) */
    pid_t gpid = fork();
    if (gpid < 0) {
        fail("demand-child", "fork inside demand child failed");
    }
    if (gpid == 0) {
        for (int p = 20; p < RODATA_PAGES; p++) {
            unsigned char expect = expected_page_byte[p];
            if (demand_rodata_payload[p * 4096] != expect ||
                demand_rodata_payload[p * 4096 + 4095] != expect) {
                _exit(42);
            }
        }
        if (demand_data_payload[0] != 0x5a || demand_data_payload[2 * 4096] != 0xa5) {
            _exit(43);
        }
        _exit(0);
    }
    int status = 0;
    if (waitpid(gpid, &status, 0) != gpid || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fail("demand-child", "forked grandchild demand-ELF check failed");
    }

    /* Parent also faults tail pages 20..23 independently */
    for (int p = 20; p < RODATA_PAGES; p++) {
        if (demand_rodata_payload[p * 4096 + 123] != expected_page_byte[p]) {
            fail("demand-child", "parent tail .rodata mismatch after fork");
        }
    }

    long rss_after = read_self_vmrss_kb();
    long rss_delta = rss_after - rss_before;
    if (rss_after < 0 || rss_delta < 96) {
        printf("PHASE3-FAIL [demand-child]: expected VmRSS growth >= 96 kB, got %ld -> %ld (delta=%ld)\n",
               rss_before, rss_after, rss_delta);
        fflush(stdout);
        _exit(1);
    }

    printf("PHASE4-DEMAND-CHILD-OK:%s rss_delta_kb=%ld\n", tag, rss_delta);
    fflush(stdout);
    return 0;
}

/* ============================================================================
 * Phase 3.1: linux_compat uname toggle
 * ============================================================================ */

static void test_linux_compat_uname(void) {
    struct utsname u;
    if (uname(&u) != 0) {
        fail("uname", "initial uname failed");
    }
    if (strcmp(u.sysname, "Zero-OS") != 0) {
        fail("uname", "initial sysname not Zero-OS");
    }

    char buf[32];
    if (read_file_str("/proc/sys/kernel/linux_compat", buf, sizeof(buf)) <= 0 ||
        buf[0] != '0') {
        fail("uname", "initial /proc/sys/kernel/linux_compat not 0");
    }

    if (write_file_str("/proc/sys/kernel/linux_compat", "1\n") != 0) {
        fail("uname", "failed enabling linux_compat");
    }
    if (uname(&u) != 0) {
        fail("uname", "uname with linux_compat=1 failed");
    }
    if (strcmp(u.sysname, "Linux") != 0 || strncmp(u.release, "6.", 2) != 0 ||
        strcmp(u.machine, "x86_64") != 0) {
        fail("uname", "linux_compat=1 did not report Linux 6.x x86_64");
    }

    if (write_file_str("/proc/sys/kernel/linux_compat", "0\n") != 0) {
        fail("uname", "failed disabling linux_compat");
    }
    if (uname(&u) != 0 || strcmp(u.sysname, "Zero-OS") != 0) {
        fail("uname", "sysname did not restore to Zero-OS");
    }
    printf("PHASE3-UNAME-OK\n");
    fflush(stdout);
}

/* ============================================================================
 * Phase 3.2: Go & Python runtime primitives (arena mmap, sigaltstack, epoll,
 *            pthread, high-FD RLIMIT_NOFILE)
 * ============================================================================ */

static uintptr_t g_altstack_lo = 0;
static uintptr_t g_altstack_hi = 0;
static volatile sig_atomic_t g_sigusr1_on_altstack = 0;

static void sigusr1_altstack_handler(int sig) {
    volatile char marker = (char)sig;
    uintptr_t sp = (uintptr_t)&marker;
    if (sp >= g_altstack_lo && sp < g_altstack_hi) {
        g_sigusr1_on_altstack = 1;
    }
}

struct epoll_writer_arg {
    int write_fd;
};

static void *epoll_writer_thread(void *arg) {
    struct epoll_writer_arg *a = (struct epoll_writer_arg *)arg;
    const char *msg = "go-epoll-ok";
    if (write(a->write_fd, msg, strlen(msg)) != (ssize_t)strlen(msg)) {
        return (void *)1;
    }
    return NULL;
}

static void test_go_runtime_primitives(void) {
    /* 1. Go heap arena reservation hint + mprotect + PR_SET_VMA */
    size_t arena_len = 2 * 1024 * 1024;
    void *arena = mmap((void *)0x00c000000000ULL, arena_len, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) {
        fail("go-rt", "arena mmap failed");
    }
    if (mprotect(arena, 64 * 1024, PROT_READ | PROT_WRITE) != 0) {
        fail("go-rt", "arena mprotect(RW) failed");
    }
    unsigned char *p = (unsigned char *)arena;
    p[0] = 0x42;
    p[64 * 1024 - 1] = 0x99;
    if (p[0] != 0x42 || p[64 * 1024 - 1] != 0x99) {
        fail("go-rt", "arena read/write mismatch");
    }
    if (prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, (unsigned long)arena,
              64 * 1024, (unsigned long)"go:heap") != 0) {
        fail("go-rt", "prctl(PR_SET_VMA_ANON_NAME) failed");
    }
    if (munmap(arena, arena_len) != 0) {
        fail("go-rt", "arena munmap failed");
    }

    /* 2. sigaltstack + SA_ONSTACK */
    size_t alt_sz = 32 * 1024;
    void *alt = mmap(NULL, alt_sz, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (alt == MAP_FAILED) {
        fail("go-rt", "altstack mmap failed");
    }
    g_altstack_lo = (uintptr_t)alt;
    g_altstack_hi = g_altstack_lo + alt_sz;
    stack_t ss;
    memset(&ss, 0, sizeof(ss));
    ss.ss_sp = alt;
    ss.ss_size = alt_sz;
    ss.ss_flags = 0;
    if (sigaltstack(&ss, NULL) != 0) {
        fail("go-rt", "sigaltstack failed");
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sigusr1_altstack_handler;
    sa.sa_flags = SA_ONSTACK;
    if (sigaction(SIGUSR1, &sa, NULL) != 0) {
        fail("go-rt", "sigaction(SIGUSR1, SA_ONSTACK) failed");
    }
    if (raise(SIGUSR1) != 0 || !g_sigusr1_on_altstack) {
        fail("go-rt", "SIGUSR1 did not execute on altstack");
    }
    ss.ss_flags = SS_DISABLE;
    (void)sigaltstack(&ss, NULL);
    (void)munmap(alt, alt_sz);

    /* 3. RLIMIT_NOFILE bump (1024 -> 2048, hard 4096) + high FD (>= 128) +
     *    pthread + epoll */
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur != 1024 ||
        rl.rlim_max != 4096) {
        fail("go-rt", "unexpected default RLIMIT_NOFILE");
    }
    rl.rlim_cur = 2048;
    if (setrlimit(RLIMIT_NOFILE, &rl) != 0) {
        fail("go-rt", "setrlimit(RLIMIT_NOFILE, 2048) failed");
    }
    int pfd[2];
    if (pipe2(pfd, O_CLOEXEC | O_NONBLOCK) != 0) {
        fail("go-rt", "pipe2 failed");
    }
    int high_fd = 500;
    if (dup2(pfd[0], high_fd) != high_fd) {
        fail("go-rt", "dup2 to high FD 500 failed");
    }
    int epfd = epoll_create1(EPOLL_CLOEXEC);
    if (epfd < 0) {
        fail("go-rt", "epoll_create1 failed");
    }
    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.events = EPOLLIN;
    ev.data.fd = high_fd;
    if (epoll_ctl(epfd, EPOLL_CTL_ADD, high_fd, &ev) != 0) {
        fail("go-rt", "epoll_ctl ADD high_fd failed");
    }

    pthread_t th;
    struct epoll_writer_arg warg = { .write_fd = pfd[1] };
    if (pthread_create(&th, NULL, epoll_writer_thread, &warg) != 0) {
        fail("go-rt", "pthread_create failed");
    }
    struct epoll_event out;
    int nready = epoll_wait(epfd, &out, 1, 5000);
    if (nready != 1 || out.data.fd != high_fd || !(out.events & EPOLLIN)) {
        fail("go-rt", "epoll_wait did not observe high_fd EPOLLIN");
    }
    char rbuf[32];
    memset(rbuf, 0, sizeof(rbuf));
    ssize_t rn = read(high_fd, rbuf, sizeof(rbuf) - 1);
    if (rn != 11 || strcmp(rbuf, "go-epoll-ok") != 0) {
        fail("go-rt", "high_fd pipe payload mismatch");
    }
    void *tret = NULL;
    if (pthread_join(th, &tret) != 0 || tret != NULL) {
        fail("go-rt", "pthread_join failed");
    }
    close(epfd);
    close(high_fd);
    close(pfd[0]);
    close(pfd[1]);

    printf("PHASE3-GO-RT-OK\n");
    fflush(stdout);
}

/* ============================================================================
 * Phase 3.3: /proc + prctl (subreaper, pdeathsig, keepcaps, capbset)
 * ============================================================================ */

static volatile sig_atomic_t g_got_pdeathsig = 0;

static void pdeathsig_handler(int sig) {
    (void)sig;
    g_got_pdeathsig = 1;
}

static void test_proc_and_prctl(void) {
    char buf[4096];

    if (read_file_str("/proc/filesystems", buf, sizeof(buf)) <= 0 ||
        strstr(buf, "tmpfs") == NULL) {
        fail("proc", "/proc/filesystems missing tmpfs");
    }
    if (read_file_str("/proc/cgroups", buf, sizeof(buf)) <= 0 ||
        strstr(buf, "#subsys_name") == NULL) {
        fail("proc", "/proc/cgroups invalid");
    }
    if (read_file_str("/proc/stat", buf, sizeof(buf)) <= 0 ||
        strstr(buf, "cpu ") == NULL) {
        fail("proc", "/proc/stat missing cpu");
    }
    if (read_file_str("/proc/loadavg", buf, sizeof(buf)) <= 0) {
        fail("proc", "/proc/loadavg empty");
    }
    if (read_file_str("/proc/sys/kernel/random/uuid", buf, sizeof(buf)) < 36 ||
        buf[8] != '-' || buf[13] != '-' || buf[18] != '-' || buf[23] != '-') {
        fail("proc", "/proc/sys/kernel/random/uuid invalid");
    }
    if (read_file_str("/proc/net/dev", buf, sizeof(buf)) <= 0 ||
        strstr(buf, "lo:") == NULL) {
        fail("proc", "/proc/net/dev missing lo");
    }
    if (read_file_str("/proc/net/route", buf, sizeof(buf)) <= 0 ||
        strstr(buf, "Iface") == NULL) {
        fail("proc", "/proc/net/route missing header");
    }
    if (read_file_str("/proc/self/status", buf, sizeof(buf)) <= 0 ||
        strstr(buf, "CapBnd:") == NULL || strstr(buf, "CapAmb:") == NULL) {
        fail("proc", "/proc/self/status missing CapBnd/CapAmb");
    }
    if (read_file_str("/proc/self/comm", buf, sizeof(buf)) <= 0) {
        fail("proc", "/proc/self/comm empty");
    }
    if (read_file_str("/proc/self/oom_score_adj", buf, sizeof(buf)) <= 0) {
        fail("proc", "/proc/self/oom_score_adj empty");
    }
    if (read_file_str("/proc/self/environ", buf, sizeof(buf)) < 0) {
        fail("proc", "/proc/self/environ unreadable");
    }
    char linkbuf[256];
    ssize_t ln = readlink("/proc/self/cwd", linkbuf, sizeof(linkbuf) - 1);
    if (ln <= 0 || linkbuf[0] != '/') {
        fail("proc", "readlink(/proc/self/cwd) failed");
    }
    ln = readlink("/proc/self/root", linkbuf, sizeof(linkbuf) - 1);
    if (ln <= 0 || linkbuf[0] != '/') {
        fail("proc", "readlink(/proc/self/root) failed");
    }

    /* prctl keepcaps + capbset */
    if (prctl(PR_SET_KEEPCAPS, 1, 0, 0, 0) != 0 ||
        prctl(PR_GET_KEEPCAPS, 0, 0, 0, 0) != 1 ||
        prctl(PR_SET_KEEPCAPS, 0, 0, 0, 0) != 0) {
        fail("prctl", "PR_GET/SET_KEEPCAPS failed");
    }
    if (prctl(PR_CAPBSET_READ, 0, 0, 0, 0) != 1) {
        fail("prctl", "PR_CAPBSET_READ(CAP_CHOWN) != 1");
    }

    /* Subreaper + PR_SET_PDEATHSIG end-to-end */
    pid_t sr = fork();
    if (sr < 0) {
        fail("prctl", "fork subreaper failed");
    }
    if (sr == 0) {
        int val = 0;
        if (prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0 ||
            prctl(PR_GET_CHILD_SUBREAPER, (unsigned long)&val, 0, 0, 0) != 0 ||
            val != 1) {
            _exit(10);
        }
        pid_t sr_pid = getpid();
        int sync_pipe[2];
        if (pipe(sync_pipe) != 0) {
            _exit(11);
        }
        pid_t mid = fork();
        if (mid < 0) {
            _exit(12);
        }
        if (mid == 0) {
            pid_t gc = fork();
            if (gc < 0) {
                _exit(13);
            }
            if (gc == 0) {
                close(sync_pipe[0]);
                struct sigaction sa;
                memset(&sa, 0, sizeof(sa));
                sa.sa_handler = pdeathsig_handler;
                if (sigaction(SIGUSR2, &sa, NULL) != 0) {
                    _exit(14);
                }
                if (prctl(PR_SET_PDEATHSIG, SIGUSR2, 0, 0, 0) != 0) {
                    _exit(15);
                }
                int got_sig = 0;
                if (prctl(PR_GET_PDEATHSIG, (unsigned long)&got_sig, 0, 0, 0) != 0 ||
                    got_sig != SIGUSR2) {
                    _exit(16);
                }
                /* Tell middle child we armed PDEATHSIG */
                char ok = '1';
                if (write(sync_pipe[1], &ok, 1) != 1) {
                    _exit(17);
                }
                close(sync_pipe[1]);
                for (int i = 0; i < 200; i++) {
                    if (g_got_pdeathsig && getppid() == sr_pid) {
                        _exit(0);
                    }
                    usleep(10000);
                }
                _exit(18);
            }
            close(sync_pipe[1]);
            char ch = 0;
            if (read(sync_pipe[0], &ch, 1) != 1) {
                _exit(19);
            }
            close(sync_pipe[0]);
            _exit(0);
        }
        close(sync_pipe[0]);
        close(sync_pipe[1]);
        /* Subreaper must reap BOTH mid and reparented grandchild */
        int reaped = 0;
        while (reaped < 2) {
            int st = 0;
            pid_t w = wait(&st);
            if (w < 0) {
                if (errno == EINTR) {
                    continue;
                }
                _exit(20);
            }
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                _exit(21);
            }
            reaped++;
        }
        _exit(0);
    }
    int status = 0;
    if (waitpid(sr, &status, 0) != sr || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fail("prctl", "subreaper + PDEATHSIG test failed");
    }

    printf("PHASE3-PROC-PRCTL-OK\n");
    fflush(stdout);
}

/* ============================================================================
 * Phase 2/3.4: tmpfs mknod (/dev/null, /dev/full), single-file MS_BIND,
 *              MS_SHARED propagation tag in mountinfo
 * ============================================================================ */

static void test_mount_and_mknod(void) {
    if (mkdir("/tmp_p3", 0755) != 0 && errno != EEXIST) {
        fail("mount", "mkdir /tmp_p3 failed");
    }
    if (mount("tmpfs", "/tmp_p3", "tmpfs", 0, NULL) != 0) {
        fail("mount", "mount tmpfs on /tmp_p3 failed");
    }

    /* mknod /dev/null (1,3) + /dev/full (1,7) */
    if (mknod("/tmp_p3/null", S_IFCHR | 0666, makedev(1, 3)) != 0) {
        fail("mknod", "mknod /tmp_p3/null failed");
    }
    int nfd = open("/tmp_p3/null", O_RDWR);
    if (nfd < 0 || write(nfd, "abc", 3) != 3) {
        fail("mknod", "write /tmp_p3/null failed");
    }
    char c = 0x55;
    if (read(nfd, &c, 1) != 0) {
        fail("mknod", "read /tmp_p3/null not EOF");
    }
    close(nfd);

    if (mknod("/tmp_p3/full", S_IFCHR | 0666, makedev(1, 7)) != 0) {
        fail("mknod", "mknod /tmp_p3/full failed");
    }
    int ffd = open("/tmp_p3/full", O_RDWR);
    if (ffd < 0) {
        fail("mknod", "open /tmp_p3/full failed");
    }
    errno = 0;
    if (write(ffd, "abc", 3) != -1 || errno != ENOSPC) {
        fail("mknod", "write /tmp_p3/full did not return ENOSPC");
    }
    c = 0x7f;
    if (read(ffd, &c, 1) != 1 || c != 0) {
        fail("mknod", "read /tmp_p3/full did not return zero");
    }
    close(ffd);

    /* Single-file MS_BIND */
    int sfd = open("/tmp_p3/src.txt", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (sfd < 0 || write(sfd, "bind-ok", 7) != 7) {
        fail("mount", "create /tmp_p3/src.txt failed");
    }
    close(sfd);
    int dfd = open("/tmp_p3/dst.txt", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (dfd < 0) {
        fail("mount", "create /tmp_p3/dst.txt failed");
    }
    close(dfd);
    if (mount("/tmp_p3/src.txt", "/tmp_p3/dst.txt", NULL, MS_BIND, NULL) != 0) {
        fail("mount", "single-file MS_BIND failed");
    }
    char rbuf[32];
    if (read_file_str("/tmp_p3/dst.txt", rbuf, sizeof(rbuf)) != 7 ||
        strcmp(rbuf, "bind-ok") != 0) {
        fail("mount", "single-file bind mount content mismatch");
    }

    /* MS_SHARED mount propagation tag */
    if (mkdir("/tmp_p3/shared", 0755) != 0) {
        fail("mount", "mkdir /tmp_p3/shared failed");
    }
    if (mount("/tmp_p3/shared", "/tmp_p3/shared", NULL, MS_BIND, NULL) != 0) {
        fail("mount", "bind /tmp_p3/shared failed");
    }
    if (mount(NULL, "/tmp_p3/shared", NULL, MS_SHARED, NULL) != 0) {
        fail("mount", "MS_SHARED on /tmp_p3/shared failed");
    }
    char mi[8192];
    if (read_file_str("/proc/self/mountinfo", mi, sizeof(mi)) <= 0 ||
        strstr(mi, "/tmp_p3/shared") == NULL || strstr(mi, "shared:") == NULL) {
        fail("mount", "mountinfo missing /tmp_p3/shared shared:<id> tag");
    }

    printf("PHASE3-MOUNT-MKNOD-OK\n");
    fflush(stdout);
}

/* ============================================================================
 * Phase 4: Demand-Paged File-Backed ELF Loading (ext2 + tmpfs)
 * ============================================================================ */

static void copy_file(const char *src, const char *dst) {
    struct stat st;
    if (stat(src, &st) != 0) {
        fail("demand-elf", "stat src binary failed");
    }
    int in_fd = open(src, O_RDONLY);
    if (in_fd < 0) {
        fail("demand-elf", "open src binary failed");
    }
    int out_fd = open(dst, O_CREAT | O_WRONLY | O_TRUNC, 0755);
    if (out_fd < 0) {
        close(in_fd);
        fail("demand-elf", "create tmpfs binary failed");
    }
    if (ftruncate(out_fd, st.st_size) != 0) {
        close(in_fd);
        close(out_fd);
        fail("demand-elf", "ftruncate tmpfs binary failed");
    }
    char buf[8192];
    for (;;) {
        ssize_t n = read(in_fd, buf, sizeof(buf));
        if (n < 0) {
            close(in_fd);
            close(out_fd);
            fail("demand-elf", "read src binary failed");
        }
        if (n == 0) {
            break;
        }
        ssize_t off = 0;
        while (off < n) {
            ssize_t w = write(out_fd, buf + off, (size_t)(n - off));
            if (w <= 0) {
                close(in_fd);
                close(out_fd);
                fail("demand-elf", "write tmpfs binary failed");
            }
            off += w;
        }
    }
    close(in_fd);
    close(out_fd);
}

static void spawn_demand_child(const char *path, const char *tag) {
    pid_t pid = fork();
    if (pid < 0) {
        fail("demand-elf", "fork demand child failed");
    }
    if (pid == 0) {
        char *argv[] = { (char *)path, "--demand-child", (char *)tag, NULL };
        char *envp[] = { "PHASE3_ENV=1", NULL };
        execve(path, argv, envp);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fail("demand-elf", "demand-paged child exited non-zero");
    }
}

static void test_demand_paged_elf(const char *self_path) {
    struct stat st;
    if (stat(self_path, &st) != 0 || st.st_size < 65536) {
        fail("demand-elf", "self binary missing or < 64 KiB");
    }

    /* 1. Demand-paged execve directly from ext2 (/mnt/phase3_runtime_probe) */
    spawn_demand_child(self_path, "ext2");

    /* 2. Demand-paged execve from tmpfs (/tmp_p3/demand_probe) */
    copy_file(self_path, "/tmp_p3/demand_probe");
    spawn_demand_child("/tmp_p3/demand_probe", "tmpfs");

    /* 3. Once the demand-paged child exits, write access must be restored cleanly. */
    int rwfd = open("/tmp_p3/demand_probe", O_WRONLY);
    if (rwfd < 0) {
        fail("demand-elf", "open(O_WRONLY) failed after demand child exited");
    }
    close(rwfd);

    printf("PHASE4-DEMAND-ELF-OK\n");
    fflush(stdout);
}

/* ============================================================================
 * Phase 3.5: glibc-style non-CLONE_VM fork via clone(CLONE_CHILD_SETTID |
 *            CLONE_CHILD_CLEARTID | SIGCHLD)
 * ============================================================================ */

static void test_glibc_style_fork_clone(void) {
    const unsigned long kCloneChildSettid = 0x01000000UL;
    const unsigned long kCloneChildCleartid = 0x00200000UL;
    const unsigned long kGlibcForkFlags =
        kCloneChildSettid | kCloneChildCleartid | (unsigned long)SIGCHLD;

    /* 1. Private COW page (matches glibc `&THREAD_SELF->tid`):
     *    child observes its own PID in `private_tid`, while parent's copy stays intact. */
    volatile int32_t private_tid = (int32_t)getpid();
    int32_t parent_pid = private_tid;
    long pid = syscall(SYS_clone, kGlibcForkFlags, (void *)0, (void *)0,
                       (void *)&private_tid, 0UL);
    if (pid < 0) {
        fail("glibc-fork", "clone(CLONE_CHILD_SETTID|CLONE_CHILD_CLEARTID|SIGCHLD) failed");
    }
    if (pid == 0) {
        int32_t my_pid = (int32_t)getpid();
        if (private_tid != my_pid || private_tid == parent_pid) {
            _exit(21);
        }
        private_tid = 0x12345678;
        if (private_tid != 0x12345678) {
            _exit(22);
        }
        _exit(0);
    }
    int status = 0;
    if (waitpid((pid_t)pid, &status, 0) != (pid_t)pid || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fail("glibc-fork", "private-page child_tid check failed");
    }
    if (private_tid != parent_pid) {
        fail("glibc-fork", "parent private_tid was corrupted across COW fork");
    }

    /* 2. MAP_SHARED page: child observes its own TID via CLONE_CHILD_SETTID and
     *    exit zeroes the shared word via CLONE_CHILD_CLEARTID. */
    volatile int32_t *shared_tid =
        (volatile int32_t *)mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared_tid == MAP_FAILED) {
        fail("glibc-fork", "MAP_SHARED mmap failed");
    }
    *shared_tid = 0x55555555;
    pid = syscall(SYS_clone, kGlibcForkFlags, (void *)0, (void *)0,
                  (void *)shared_tid, 0UL);
    if (pid < 0) {
        fail("glibc-fork", "MAP_SHARED clone(SETTID|CLEARTID|SIGCHLD) failed");
    }
    if (pid == 0) {
        if (*shared_tid != (int32_t)getpid()) {
            _exit(31);
        }
        _exit(0);
    }
    status = 0;
    if (waitpid((pid_t)pid, &status, 0) != (pid_t)pid || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        fail("glibc-fork", "MAP_SHARED child_tid check failed");
    }
    if (*shared_tid != 0) {
        fail("glibc-fork", "CLONE_CHILD_CLEARTID did not clear MAP_SHARED word on exit");
    }
    (void)munmap((void *)shared_tid, 4096);

    /* 3. Read-only child_tid target must fail closed with EFAULT. */
    void *ro_page = mmap(NULL, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ro_page == MAP_FAILED) {
        fail("glibc-fork", "PROT_READ mmap failed");
    }
    errno = 0;
    pid = syscall(SYS_clone, kCloneChildSettid | (unsigned long)SIGCHLD,
                  (void *)0, (void *)0, ro_page, 0UL);
    if (pid != -1 || errno != EFAULT) {
        fail("glibc-fork", "read-only child_tid did not fail with EFAULT");
    }
    (void)munmap(ro_page, 4096);

    printf("PHASE3-GLIBC-FORK-OK\n");
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--demand-child") == 0) {
        return run_demand_child(argv[2], argv[0]);
    }

    const char *self_path = (argc >= 1 && argv[0] && argv[0][0] == '/')
                                ? argv[0]
                                : "/mnt/phase3_runtime_probe";

    printf("PHASE3-PROBE-START (%s)\n", self_path);
    fflush(stdout);

    test_linux_compat_uname();
    test_go_runtime_primitives();
    test_proc_and_prctl();
    test_mount_and_mknod();
    test_glibc_style_fork_clone();
    test_demand_paged_elf(self_path);

    printf("PHASE3-RUNTIME-ALL-PASSED\n");
    fflush(stdout);
    return 0;
}
