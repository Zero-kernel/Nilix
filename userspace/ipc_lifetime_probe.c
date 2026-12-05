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
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static int ipc_probe_fail(const char *stage) {
    printf("MUSL-IPC-LIFETIME-FAIL stage=%s errno=%d\n", stage, errno);
    return 1;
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
    for (unsigned i = 0; i < sizeof(input); ++i) input[i] = (unsigned char)(i * 37 + 11);
    struct sigaction ignored = {.sa_handler = SIG_IGN}, saved;
    sigemptyset(&ignored.sa_mask);
    if (sigaction(SIGPIPE, &ignored, &saved)) return ipc_probe_fail("sigpipe-ignore");
    // Repeated descriptor allocation catches stale endpoint/refcount state.
    for (int round = 0; round < 64; ++round) {
        int fd[2];
        if (pipe(fd)) return ipc_probe_fail("pipe");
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
    puts("MUSL-IPC-LIFETIME-OK pipes=64 futex=32");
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
    puts("MUSL-SIGNAL-FRAME-OK rounds=16");
    return 0;
}

#ifdef NILIX_IPC_PROBE_STANDALONE
int main(void) { return ipc_lifetime_smoke() || signal_frame_lifetime_smoke(); }
#endif
