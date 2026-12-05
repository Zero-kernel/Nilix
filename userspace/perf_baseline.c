#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/*
 * Nilix N4.6 (#68) reproducible PERF-BASELINE userspace microbenchmark suite.
 *
 * Emits machine-readable lines:
 *   PERF-METRIC name=<name> value=<u64> unit=<unit>
 * followed by:
 *   PERF-BASELINE-GUEST-OK
 *
 * Designed to run identically on both Nilix (KVM/TCG) and host Linux for
 * apples-to-apples performance regression tracking.
 */

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void emit_metric(const char *name, uint64_t value, const char *unit) {
    printf("PERF-METRIC name=%s value=%llu unit=%s\n",
           name,
           (unsigned long long)value,
           unit);
    fflush(stdout);
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static int read_all(int fd, uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = read(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static uint64_t median3(uint64_t a, uint64_t b, uint64_t c) {
    if (a > b) { uint64_t t = a; a = b; b = t; }
    if (b > c) { uint64_t t = b; b = c; c = t; }
    if (a > b) { uint64_t t = a; a = b; b = t; }
    return b;
}

static int bench_syscall_getpid(void) {
    const uint64_t warmup = 2000;
    const uint64_t iters = 50000;
    volatile pid_t sink = 0;
    for (uint64_t i = 0; i < warmup; i++) {
        sink = getpid();
    }
    uint64_t samples[3];
    for (int s = 0; s < 3; s++) {
        uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < iters; i++) {
            sink = getpid();
        }
        uint64_t elapsed = now_ns() - t0;
        if (elapsed == 0) elapsed = 1;
        uint64_t ns_per_op = elapsed / iters;
        samples[s] = ns_per_op ? ns_per_op : 1;
    }
    (void)sink;
    emit_metric("syscall_getpid_ns", median3(samples[0], samples[1], samples[2]), "ns");
    return 0;
}

static int bench_ctx_switch_pipe(void) {
    const uint64_t rounds = 1500;
    int p1[2], p2[2];
    if (pipe(p1) != 0 || pipe(p2) != 0) {
        perror("pipe");
        return 1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        close(p1[1]);
        close(p2[0]);
        uint8_t b = 0;
        for (uint64_t i = 0; i < rounds; i++) {
            if (read_all(p1[0], &b, 1) != 0) _exit(2);
            if (write_all(p2[1], &b, 1) != 0) _exit(3);
        }
        _exit(0);
    }
    close(p1[0]);
    close(p2[1]);
    uint8_t b = 0x5a;
    /* Warmup 30 rounds */
    for (int w = 0; w < 30; w++) {
        if (write_all(p1[1], &b, 1) != 0 || read_all(p2[0], &b, 1) != 0) return 1;
    }
    uint64_t samples[3];
    const uint64_t seg = (rounds - 30) / 3;
    for (int s = 0; s < 3; s++) {
        uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < seg; i++) {
            if (write_all(p1[1], &b, 1) != 0 || read_all(p2[0], &b, 1) != 0) return 1;
        }
        uint64_t elapsed = now_ns() - t0;
        uint64_t ns_per_switch = elapsed / (seg * 2);
        samples[s] = ns_per_switch ? ns_per_switch : 1;
    }
    close(p1[1]);
    close(p2[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 1;
    emit_metric("ctx_switch_pipe_ns", median3(samples[0], samples[1], samples[2]), "ns");
    return 0;
}

static int bench_page_fault_and_alloc(void) {
    const size_t pages = 4096; /* 16 MiB -> multi-ms even on 1ms tick clock */
    const size_t len = pages * 4096;
    uint64_t pf_samples[3];
    for (int s = 0; s < 3; s++) {
        uint8_t *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            perror("mmap");
            return 1;
        }
        volatile uint8_t *vp = (volatile uint8_t *)p;
        uint64_t t0 = now_ns();
        for (size_t i = 0; i < pages; i++) {
            vp[i * 4096] = (uint8_t)(i & 0xff);
        }
        uint64_t t1 = now_ns();
        if (munmap(p, len) != 0) {
            perror("munmap");
            return 1;
        }
        uint64_t elapsed_ns = (t1 > t0) ? (t1 - t0) : 1;
        uint64_t ns_per_fault = elapsed_ns / pages;
        pf_samples[s] = ns_per_fault ? ns_per_fault : 1;
    }
    emit_metric("page_fault_anon_ns", median3(pf_samples[0], pf_samples[1], pf_samples[2]), "ns");

    /* 4 KiB mmap+touch+munmap ops/sec */
    const uint64_t alloc_iters = 1000;
    uint64_t alloc_samples[3];
    for (int s = 0; s < 3; s++) {
        uint64_t a0 = now_ns();
        for (uint64_t i = 0; i < alloc_iters; i++) {
            uint8_t *q = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (q == MAP_FAILED) return 1;
            volatile uint8_t *vq = (volatile uint8_t *)q;
            vq[0] = (uint8_t)i;
            if (munmap(q, 4096) != 0) return 1;
        }
        uint64_t a_ns = now_ns() - a0;
        if (a_ns == 0) a_ns = 1;
        alloc_samples[s] = (alloc_iters * 1000000000ULL) / a_ns;
    }
    emit_metric("mmap_alloc_ops_sec", median3(alloc_samples[0], alloc_samples[1], alloc_samples[2]), "ops/s");
    return 0;
}

static int bench_vfs_open_close(void) {
    const char *path = "/tmp/perf_vfs_probe.txt";
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        perror("open create");
        return 1;
    }
    const char msg[] = "nilix-perf-baseline\n";
    if (write_all(fd, (const uint8_t *)msg, sizeof(msg) - 1) != 0) {
        close(fd);
        return 1;
    }
    close(fd);

    const uint64_t iters = 1500;
    char buf[32];
    uint64_t samples[3];
    for (int s = 0; s < 3; s++) {
        uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < iters; i++) {
            int rfd = open(path, O_RDONLY);
            if (rfd < 0) return 1;
            ssize_t n = read(rfd, buf, sizeof(buf));
            close(rfd);
            if (n <= 0) return 1;
        }
        uint64_t elapsed_ns = now_ns() - t0;
        if (elapsed_ns == 0) elapsed_ns = 1;
        samples[s] = (iters * 1000000000ULL) / elapsed_ns;
    }
    unlink(path);
    emit_metric("vfs_open_close_ops_sec", median3(samples[0], samples[1], samples[2]), "ops/s");
    return 0;
}

static int bench_epoll_pipe(void) {
    int p[2];
    if (pipe(p) != 0) return 1;
    int ep = epoll_create1(EPOLL_CLOEXEC);
    if (ep < 0) return 1;
    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.events = EPOLLIN;
    ev.data.fd = p[0];
    if (epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev) != 0) return 1;

    const uint64_t iters = 2000;
    uint8_t b = 1;
    struct epoll_event out;
    uint64_t samples[3];
    for (int s = 0; s < 3; s++) {
        uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < iters; i++) {
            if (write_all(p[1], &b, 1) != 0) return 1;
            int n = epoll_wait(ep, &out, 1, 1000);
            if (n != 1 || out.data.fd != p[0]) return 1;
            if (read_all(p[0], &b, 1) != 0) return 1;
        }
        uint64_t elapsed_ns = now_ns() - t0;
        if (elapsed_ns == 0) elapsed_ns = 1;
        uint64_t ns_per_op = elapsed_ns / iters;
        samples[s] = ns_per_op ? ns_per_op : 1;
    }
    close(ep);
    close(p[0]);
    close(p[1]);
    emit_metric("epoll_pipe_ns", median3(samples[0], samples[1], samples[2]), "ns");
    return 0;
}

static int bench_unix_stream(void) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        perror("socketpair");
        return 1;
    }
    const size_t chunk = 4096;
    const size_t chunks = 1024; /* 4 MiB */
    const uint64_t total_bytes = (uint64_t)chunk * chunks;
    uint8_t *buf = malloc(chunk);
    if (!buf) return 1;
    memset(buf, 0xA5, chunk);

    pid_t pid = fork();
    if (pid < 0) return 1;
    if (pid == 0) {
        close(sv[0]);
        for (size_t i = 0; i < chunks; i++) {
            if (read_all(sv[1], buf, chunk) != 0) _exit(2);
        }
        _exit(0);
    }
    close(sv[1]);
    uint64_t t0 = now_ns();
    for (size_t i = 0; i < chunks; i++) {
        if (write_all(sv[0], buf, chunk) != 0) return 1;
    }
    close(sv[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    uint64_t elapsed_ns = now_ns() - t0;
    free(buf);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 1;
    if (elapsed_ns == 0) elapsed_ns = 1;
    /* Megabits per second = bytes * 8 * 1e9 / (elapsed_ns * 1e6) = bytes * 8000 / elapsed_ns */
    uint64_t mbps = (total_bytes * 8000ULL) / elapsed_ns;
    if (mbps == 0) mbps = 1;
    emit_metric("unix_stream_mbps", mbps, "Mbps");
    return 0;
}

static int bench_tcp_loopback_once(uint64_t *out_mbps, int verify) {
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return 1;
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(lfd);
        return 1;
    }
    socklen_t alen = sizeof(addr);
    if (getsockname(lfd, (struct sockaddr *)&addr, &alen) != 0) {
        close(lfd);
        return 1;
    }
    if (listen(lfd, 8) != 0) {
        close(lfd);
        return 1;
    }

    const size_t chunk = 4096;
    const size_t chunks = 128; /* 512 KiB per sample */
    const uint64_t total_bytes = (uint64_t)chunk * chunks;
    uint8_t *buf = malloc(chunk);
    if (!buf) {
        close(lfd);
        return 1;
    }
    memset(buf, 0x5A, chunk);

    pid_t pid = fork();
    if (pid < 0) {
        free(buf);
        close(lfd);
        return 1;
    }
    if (pid == 0) {
        close(lfd);
        int cfd = socket(AF_INET, SOCK_STREAM, 0);
        if (cfd < 0) _exit(2);
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) _exit(3);
        for (size_t i = 0; i < chunks; i++) {
            if (verify) {
                for (size_t j = 0; j < chunk; j++) buf[j] = (uint8_t)(i + j);
            }
            size_t off = 0;
            while (off < chunk) {
                ssize_t n = write(cfd, buf + off, chunk - off);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) {
                        struct timespec ts = {0, 1000000};
                        nanosleep(&ts, NULL);
                        continue;
                    }
                    dprintf(2, "PERF-ERROR stage=tcp-write errno=%d chunk=%zu offset=%zu\n", errno, i, off);
                    _exit(4);
                }
                if (n == 0) _exit(5);
                off += (size_t)n;
            }
        }
        close(cfd);
        _exit(0);
    }

    int afd = accept(lfd, NULL, NULL);
    if (afd < 0) {
        free(buf);
        close(lfd);
        return 1;
    }
    close(lfd);
    /* Let the sender fill the receive window in correctness replay only. */
    if (verify) {
        struct timespec delay = {0, 20000000};
        nanosleep(&delay, NULL);
    }
    uint64_t t0 = now_ns();
    for (size_t i = 0; i < chunks; i++) {
        if (read_all(afd, buf, chunk) != 0) {
            dprintf(2, "PERF-ERROR stage=tcp-read errno=%d chunk=%zu\n", errno, i);
            free(buf);
            close(afd);
            return 1;
        }
        if (verify) {
            for (size_t j = 0; j < chunk; j++) {
                if (buf[j] != (uint8_t)(i + j)) {
                    dprintf(2, "PERF-ERROR stage=tcp-content chunk=%zu offset=%zu\n", i, j);
                    free(buf);
                    close(afd);
                    return 1;
                }
            }
        }
    }
    uint64_t elapsed_ns = now_ns() - t0;
    close(afd);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    free(buf);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return 1;
    if (elapsed_ns == 0) elapsed_ns = 1;
    uint64_t mbps = (total_bytes * 8000ULL) / elapsed_ns;
    *out_mbps = mbps ? mbps : 1;
    return 0;
}

static int bench_tcp_loopback(void) {
    uint64_t samples[3];
    for (int s = 0; s < 3; s++) {
        if (bench_tcp_loopback_once(&samples[s], 0) != 0) return 1;
    }
    emit_metric("tcp_loopback_mbps", median3(samples[0], samples[1], samples[2]), "Mbps");
    return 0;
}

int main(void) {
    if (bench_syscall_getpid() != 0) return 1;
    if (bench_ctx_switch_pipe() != 0) return 2;
    if (bench_page_fault_and_alloc() != 0) return 3;
    if (bench_vfs_open_close() != 0) return 4;
    if (bench_epoll_pipe() != 0) return 5;
    if (bench_unix_stream() != 0) return 6;
    if (bench_tcp_loopback() != 0) return 7;
    /* Separate from all measured samples: repeat real fork/connect/write/read/
       close paths while prior connections can still be in closing states. */
    for (int round = 0; round < 12; round++) {
        uint64_t ignored;
        if (bench_tcp_loopback_once(&ignored, 1) != 0) {
            dprintf(2, "PERF-ERROR stage=tcp-replay round=%d\n", round);
            return 8;
        }
    }
    printf("TCP-REPLAY-OK rounds=12 bytes=6291456\n");
    printf("PERF-BASELINE-GUEST-OK\n");
    fflush(stdout);
    return 0;
}
