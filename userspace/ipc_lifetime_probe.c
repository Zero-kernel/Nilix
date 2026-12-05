// Real libc/syscall probe, shared unchanged by Linux and Nilix guest builds.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
// Linux x86-64 futex UAPI values; no Linux headers required by musl.
#define IPC_FUTEX_WAIT_PRIVATE 128
#define IPC_FUTEX_WAKE_PRIVATE 129
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <ucontext.h>

static int ipc_probe_fail(const char *stage) {
    printf("MUSL-IPC-LIFETIME-FAIL stage=%s errno=%d\n", stage, errno);
    return 1;
}

// Read scheduler-visible state after a one-byte readiness handshake. The child
// has no other blocking operation between that handshake and the tested syscall.
static int ipc_wait_sleeping(pid_t pid) {
    char path[64], text[512];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start)) return -1;
    do {
        int fd = open(path, O_RDONLY);
        if (fd < 0) return -1;
        ssize_t n = read(fd, text, sizeof(text) - 1);
        close(fd);
        if (n > 0) {
            text[n] = 0;
            char *end = strrchr(text, ')');
            if (end && end[1] == ' ' && end[2] == 'S') return 0;
        }
        sched_yield();
        if (clock_gettime(CLOCK_MONOTONIC, &now)) return -1;
    } while (now.tv_sec - start.tv_sec < 4);
    return -1;
}
static void ipc_interrupt(int sig) { (void)sig; }
static int ipc_blocked_pipe_smoke(void) {
    struct sigaction action = {.sa_handler = ipc_interrupt}, old;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGUSR1, &action, &old)) return ipc_probe_fail("blocked-action");
    for (int round = 0; round < 8; ++round) {
        for (int mode = 0; mode < 3; ++mode) {
            int fd[2], ready[2];
            char byte = 'x';
            if (pipe(fd) || pipe(ready)) return ipc_probe_fail("blocked-pipe");
            if (mode == 1) {
                if (fcntl(fd[1], F_SETFL, O_NONBLOCK)) return ipc_probe_fail("fill-flags");
                char fill[4096]; memset(fill, 0x5a, sizeof(fill));
                ssize_t n;
                do { n = write(fd[1], fill, sizeof(fill)); } while (n > 0);
                if (n != -1 || errno != EAGAIN || fcntl(fd[1], F_SETFL, 0))
                    return ipc_probe_fail("fill-pipe");
            }
            pid_t pid = fork();
            if (pid < 0) return ipc_probe_fail("blocked-fork");
            if (pid == 0) {
                signal(SIGALRM, SIG_DFL);
                alarm(6); // Bound a missed wake; parent still reaps the child.
                close(ready[0]);
                close(mode == 1 ? fd[0] : fd[1]);
                if (write(ready[1], &byte, 1) != 1) _exit(20);
                close(ready[1]);
                errno = 0;
                ssize_t n = mode == 1 ? write(fd[1], &byte, 1) : read(fd[0], &byte, 1);
                int error = errno;
                close(mode == 1 ? fd[1] : fd[0]);
                _exit(mode == 0 ? (n == 0 ? 0 : 21) :
                      (n == -1 && error == (mode == 1 ? EPIPE : EINTR) ? 0 : 22));
            }
            close(ready[1]);
            close(mode == 1 ? fd[1] : fd[0]);
            int ok = read(ready[0], &byte, 1) == 1 && ipc_wait_sleeping(pid) == 0;
            close(ready[0]);
            if (ok && mode == 2) ok = kill(pid, SIGUSR1) == 0;
            // Last reader/writer disappears only after observed blocking.
            if (mode != 2 || !ok) close(mode == 1 ? fd[0] : fd[1]);
            if (!ok) kill(pid, SIGKILL);
            int status = 0;
            pid_t reaped;
            do { reaped = waitpid(pid, &status, 0); } while (reaped < 0 && errno == EINTR);
            if (mode == 2 && ok) close(fd[1]);
            if (!ok || reaped != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
                return ipc_probe_fail("blocked-result");
        }
    }
    if (sigaction(SIGUSR1, &old, NULL)) return ipc_probe_fail("blocked-restore");
    return 0;
}

struct ipc_futex_waiter { int word; int result; int error; };
static void *ipc_futex_wait(void *opaque) {
    struct ipc_futex_waiter *w = opaque;
    const struct timespec timeout = {.tv_sec = 5, .tv_nsec = 0};
    errno = 0;
    w->result = (int)syscall(SYS_futex, &w->word, IPC_FUTEX_WAIT_PRIVATE, 0, &timeout, 0, 0);
    w->error = errno;
    return NULL;
}

static int ipc_lifetime_smoke(void) {
    unsigned char input[128], output[128];
    void *bad = mmap(NULL, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (bad == MAP_FAILED) return ipc_probe_fail("fault-page");
    for (unsigned i = 0; i < sizeof(input); ++i) input[i] = (unsigned char)(i * 37 + 11);
    struct sigaction ignored = {.sa_handler = SIG_IGN}, saved;
    sigemptyset(&ignored.sa_mask);
    if (sigaction(SIGPIPE, &ignored, &saved)) return ipc_probe_fail("sigpipe-ignore");
    // Repeated descriptor allocation catches stale endpoint/refcount state.
    uint32_t seed = 0x4e494c49u;
    for (int round = 0; round < 64; ++round) {
        for (unsigned i = 0; i < sizeof(input); ++i) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            input[i] = (unsigned char)seed;
        }
        int fd[2];
        if (pipe(fd)) return ipc_probe_fail("pipe");
        // Real copyin/copyout faults: failed writes publish no bytes and failed
        // reads must not consume a small atomic pipe record.
        errno = 0;
        if (syscall(SYS_write, fd[1], bad, 128) != -1 || errno != EFAULT)
            return ipc_probe_fail("copyin-efault");
        struct pollfd empty = {.fd = fd[0], .events = POLLIN};
        if (poll(&empty, 1, 0) != 0) return ipc_probe_fail("copyin-rollback");
        if (write(fd[1], input, 128) != 128) return ipc_probe_fail("fault-record");
        errno = 0;
        if (syscall(SYS_read, fd[0], bad, 128) != -1 || errno != EFAULT)
            return ipc_probe_fail("copyout-efault");
        if (read(fd[0], output, 128) != 128 || memcmp(input, output, 128))
            return ipc_probe_fail("copyout-rollback");
        int duplicate = dup(fd[1]);
        if (duplicate < 0 || close(fd[1])) return ipc_probe_fail("duplicate-writer");
        struct pollfd probe = {.fd = fd[0], .events = POLLIN};
        if (poll(&probe, 1, 0) != 0) return ipc_probe_fail("premature-eof");
        if (write(duplicate, input, sizeof(input)) != (ssize_t)sizeof(input)) return ipc_probe_fail("write");
        if (read(fd[0], output, 63) != 63 || memcmp(input, output, 63)) return ipc_probe_fail("prefix");
        if (close(duplicate)) return ipc_probe_fail("last-writer-close");
        if (read(fd[0], output + 63, 65) != 65 || memcmp(input, output, sizeof(input))) return ipc_probe_fail("drain-after-close");
        if (read(fd[0], output, 1) != 0) return ipc_probe_fail("eof");
        int stale = fd[0];
        if (close(stale)) return ipc_probe_fail("reader-close");
        errno = 0;
        if (read(stale, output, 1) != -1 || errno != EBADF) return ipc_probe_fail("closed-fd");
        if (pipe(fd) || close(fd[0])) return ipc_probe_fail("broken-pipe-setup");
        errno = 0;
        if (write(fd[1], input, 1) != -1 || errno != EPIPE) return ipc_probe_fail("broken-pipe");
        if (close(fd[1])) return ipc_probe_fail("broken-pipe-close");
    }
    if (ipc_blocked_pipe_smoke()) return 1;
    if (sigaction(SIGPIPE, &saved, NULL)) return ipc_probe_fail("sigpipe-restore");
    for (int round = 0; round < 32; ++round) {
        struct ipc_futex_waiter waiter = {.word = 0, .result = -99, .error = 0};
        pthread_t thread;
        if (pthread_create(&thread, NULL, ipc_futex_wait, &waiter)) return ipc_probe_fail("waiter-create");
        struct timespec start, now;
        if (clock_gettime(CLOCK_MONOTONIC, &start)) return ipc_probe_fail("clock");
        long woke = 0;
        // A positive wake count proves a waiter actually entered the kernel
        // queue. No fixed sleep or 'thread ready' flag stands in for enrollment.
        do {
            woke = syscall(SYS_futex, &waiter.word, IPC_FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
            if (woke != 0) break;
            sched_yield();
            if (clock_gettime(CLOCK_MONOTONIC, &now)) return ipc_probe_fail("clock");
        } while (now.tv_sec - start.tv_sec < 4);
        if (pthread_join(thread, NULL)) return ipc_probe_fail("waiter-join");
        if (woke != 1 || waiter.result != 0) return ipc_probe_fail("enrolled-wake");
        if (syscall(SYS_futex, &waiter.word, IPC_FUTEX_WAKE_PRIVATE, 1, 0, 0, 0) != 0) return ipc_probe_fail("stale-waiter");
        errno = 0;
        if (syscall(SYS_futex, &waiter.word, IPC_FUTEX_WAIT_PRIVATE, 1, 0, 0, 0) != -1 || errno != EAGAIN) return ipc_probe_fail("value-mismatch");
        const struct timespec timeout = {.tv_sec = 0, .tv_nsec = 1000000};
        errno = 0;
        if (syscall(SYS_futex, &waiter.word, IPC_FUTEX_WAIT_PRIVATE, 0, &timeout, 0, 0) != -1 || errno != ETIMEDOUT) return ipc_probe_fail("timeout");
        if (syscall(SYS_futex, &waiter.word, IPC_FUTEX_WAKE_PRIVATE, 1, 0, 0, 0) != 0) return ipc_probe_fail("timeout-cleanup");
    }
    if (munmap(bad, 4096)) return ipc_probe_fail("fault-page-release");
    puts("MUSL-IPC-LIFETIME-OK pipes=64 futex=32 faults=128 blocked=24");
    return 0;
}

static volatile sig_atomic_t frame_calls, frame_valid;
static uintptr_t frame_stack_start, frame_stack_end;
static void frame_handler(int number, siginfo_t *info, void *context) {
    volatile char stack_byte;
    sigset_t mask;
    int saved_errno = errno;
    uintptr_t sp = (uintptr_t)&stack_byte;
    frame_valid = number == SIGUSR1 && info && info->si_signo == SIGUSR1 && context &&
        sp >= frame_stack_start && sp < frame_stack_end &&
        sigprocmask(SIG_SETMASK, NULL, &mask) == 0 && sigismember(&mask, SIGUSR1) == 1 && sigismember(&mask, SIGUSR2) == 1;
    ++frame_calls;
    errno = saved_errno;
}

static int forged_field;
static uint64_t forged_address;
static volatile sig_atomic_t forged_ready_fd;
static void forged_handler(int number, siginfo_t *info, void *opaque) {
    (void)number; (void)info;
    ucontext_t *context = opaque;
    const char ready = 'f';
    if (write(forged_ready_fd, &ready, 1) != 1) _exit(30);
    context->uc_mcontext.gregs[forged_field] = (greg_t)forged_address;
}
static void *forged_thread(void *arg) {
    (void)arg;
    raise(SIGUSR1);
    _exit(33);
}
static int signal_forged_return_smoke(void) {
    // Numeric exit code 139 must stay distinguishable from SIGSEGV.
    pid_t ordinary = fork();
    if (ordinary < 0) return ipc_probe_fail("ordinary-exit-fork");
    if (ordinary == 0) _exit(139);
    int ordinary_status = 0;
    if (waitpid(ordinary, &ordinary_status, 0) != ordinary ||
        !WIFEXITED(ordinary_status) || WEXITSTATUS(ordinary_status) != 139)
        return ipc_probe_fail("ordinary-exit-status");
    // x86 kernels may report a bad restored stack as SIGBUS or SIGSEGV.
    // Normalize only that documented memory-fault class; timeout, ordinary
    // exit, missing handler receipt and every other signal remain failures.
    for (int which = 0; which < 8; ++which) {
        int ready[2];
        if (pipe(ready)) return ipc_probe_fail("forged-pipe");
        pid_t pid = fork();
        if (pid < 0) return ipc_probe_fail("forged-fork");
        if (pid == 0) {
            close(ready[0]);
            forged_ready_fd = ready[1];
            forged_field = which % 4 < 2 ? REG_RIP : REG_RSP;
            forged_address = which % 2 ? UINT64_C(0xffff800000000000) : UINT64_C(0x0100000000000000);
            struct sigaction action = {.sa_sigaction = forged_handler, .sa_flags = SA_SIGINFO};
            sigemptyset(&action.sa_mask);
            signal(SIGSEGV, SIG_DFL);
            signal(SIGALRM, SIG_DFL);
            alarm(6);
            if (sigaction(SIGUSR1, &action, NULL)) _exit(31);
            if (which >= 4) {
                pthread_t thread;
                if (pthread_create(&thread, NULL, forged_thread, NULL)) _exit(34);
                pthread_join(thread, NULL);
            } else {
                raise(SIGUSR1);
            }
            _exit(32); // An unsafe context must never return here.
        }
        close(ready[1]);
        char byte = 0;
        ssize_t n = read(ready[0], &byte, 1);
        close(ready[0]);
        int status = 0;
        pid_t reaped;
        do { reaped = waitpid(pid, &status, 0); } while (reaped < 0 && errno == EINTR);
        if (n != 1 || byte != 'f' || reaped != pid || !WIFSIGNALED(status) || (WTERMSIG(status) != SIGSEGV && WTERMSIG(status) != SIGBUS))
            { printf("FORGED-DIAG case=%d ready=%zd byte=%d status=%x pid=%d reaped=%d\n", which,n,byte,status,(int)pid,(int)reaped); return ipc_probe_fail("forged-sigreturn-rejection"); }
    }
    return 0;
}

static int signal_frame_lifetime_smoke(void) {
    const size_t bytes = 65536;
    void *memory = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return ipc_probe_fail("altstack-mmap");
    stack_t stack = {.ss_sp = memory, .ss_size = bytes}, old_stack, current_stack;
    struct sigaction action = {.sa_sigaction = frame_handler, .sa_flags = SA_SIGINFO | SA_ONSTACK}, old_action;
    sigset_t one, sentinel, old_mask, pending, current;
    sigemptyset(&action.sa_mask);
    sigemptyset(&one);
    sigaddset(&one, SIGUSR1);
    sigemptyset(&sentinel);
    sigaddset(&sentinel, SIGUSR2);
    if (sigaltstack(&stack, &old_stack) || sigaction(SIGUSR1, &action, &old_action) ||
        sigprocmask(SIG_BLOCK, &one, &old_mask) || sigprocmask(SIG_BLOCK, &sentinel, NULL)) return ipc_probe_fail("frame-setup");
    frame_stack_start = (uintptr_t)memory;
    frame_stack_end = frame_stack_start + bytes;
    for (int round = 0; round < 16; ++round) {
        frame_calls = frame_valid = 0;
        if (sigprocmask(SIG_BLOCK, &one, NULL) || raise(SIGUSR1) || frame_calls != 0 ||
            sigpending(&pending) || sigismember(&pending, SIGUSR1) != 1)
            return ipc_probe_fail("frame-pending");
        if (sigprocmask(SIG_UNBLOCK, &one, NULL) || frame_calls != 1 || !frame_valid)
            return ipc_probe_fail("frame-delivery");
        if (sigprocmask(SIG_SETMASK, NULL, &current) || sigismember(&current, SIGUSR1) != 0 || sigismember(&current, SIGUSR2) != 1 ||
            sigaltstack(NULL, &current_stack) || (current_stack.ss_flags & SS_ONSTACK) ||
            sigpending(&pending) || sigismember(&pending, SIGUSR1) != 0)
            return ipc_probe_fail("sigreturn-restore");
    }
    if (sigaction(SIGUSR1, &old_action, NULL) || sigaltstack(&old_stack, NULL) ||
        sigprocmask(SIG_SETMASK, &old_mask, NULL) || munmap(memory, bytes))
        return ipc_probe_fail("frame-teardown");
    if (signal_forged_return_smoke()) return 1;
    puts("MUSL-SIGNAL-FRAME-OK rounds=16 forged=8");
    return 0;
}

#ifdef NILIX_IPC_PROBE_STANDALONE
int main(void) { return ipc_lifetime_smoke() || signal_frame_lifetime_smoke(); }
#endif
