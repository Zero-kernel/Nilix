/* Check the CPU actually exposed to Ring 3, with one binary for both profiles.
 * Keep the startup path at the baseline ISA, including on a non-AVX guest. */
#include <cpuid.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>

/* GCC 11 does not accept "x86-64-v3" in __builtin_cpu_supports. Check the
 * psABI v2 and v3 requirements directly, including the OS-enabled state. */
static int supports_v3(unsigned leaf1_ecx) {
    const unsigned required1 = bit_SSE3 | bit_SSSE3 | bit_CMPXCHG16B |
        bit_SSE4_1 | bit_SSE4_2 | bit_POPCNT | bit_FMA | bit_MOVBE |
        bit_XSAVE | bit_OSXSAVE | bit_AVX | bit_F16C;
    const unsigned required7 = bit_BMI | bit_BMI2 | bit_AVX2;
    const unsigned extended = (1u << 0) | (1u << 5); /* LAHF/SAHF, LZCNT */
    unsigned a, b, c, d;
    if ((leaf1_ecx & required1) != required1 ||
        !__get_cpuid_count(7, 0, &a, &b, &c, &d) || (b & required7) != required7 ||
        !__get_cpuid(0x80000001, &a, &b, &c, &d) || (c & extended) != extended)
        return 0;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (a & 7) == 7; /* x87, SSE and YMM */
}

__attribute__((target("avx2"), noinline))
static int ymm_syscall_ok(void) {
    long pid = SYS_getpid;
    unsigned mask;
    /* An all-ones 256-bit result exercises AVX2 and both halves of YMM0.
     * Read it immediately after SYSCALL, before the C ABI can clobber it. */
    __asm__ volatile("vpcmpeqd %%ymm0, %%ymm0, %%ymm0\n\t"
                     "syscall\n\t"
                     "vpmovmskb %%ymm0, %1\n\t"
                     "vzeroupper"
                     : "+a"(pid), "=r"(mask)
                     :
                     : "rcx", "r11", "ymm0", "cc", "memory");
    return pid == 1 && mask == 0xffffffffu;
}

/* The musl fixture re-execs itself in children with redirected descriptors. */
__attribute__((constructor))
static void check_guest_cpu(void) {
    if (getpid() != 1)
        return;
    unsigned a, b, c, d;
    __cpuid(1, a, b, c, d);
    if (!(c & bit_AVX)) {
        puts("MUSL-CPU baseline");
    } else if (supports_v3(c) && ymm_syscall_ok()) {
        puts("MUSL-CPU x86-64-v3 ymm-syscall=ok");
    } else {
        puts("MUSL-CPU incomplete");
        fflush(stdout);
        _exit(1);
    }
}
