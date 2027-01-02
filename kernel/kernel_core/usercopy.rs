//! Fault-tolerant user-space memory copy
//!
//! This module provides safe copy operations between kernel and user space
//! that can recover from page faults (TOCTOU protection).
//!
//! # Design (H-26 FIX: Exception Table EFAULT Semantics)
//!
//! Uses a per-CPU state to track when a user copy is in progress.
//! If a page fault occurs during a user copy:
//! 1. User memory accesses go through small x86_64 assembly helpers
//! 2. Each faulting instruction has an exception-table entry mapping to a fixup label
//! 3. The page_fault_handler consults the exception table; on match, rewrites RIP to fixup
//! 4. The helper returns an error code, and the copy routine returns `Err(())` (EFAULT)
//!
//! This allows syscalls to return EFAULT instead of terminating the process.
//!
//! # Type-Safe API (A.1 Security Hardening)
//!
//! This module provides type-safe user pointer wrappers:
//! - `UserPtr<T>`: Single object pointer with alignment validation
//! - `UserSlice<T>`: Slice pointer with bounds and alignment validation
//!
//! These wrappers enforce:
//! - Non-null pointers
//! - User-space address range validation
//! - Type alignment requirements
//! - Overflow-safe arithmetic
//!
//! # SMAP Guard Nesting
//!
//! UserAccessGuard supports nesting via a depth counter. Only the outermost
//! guard executes STAC/CLAC, preventing premature SMAP re-enablement when
//! guards are nested (e.g., copy_user_str_array calling copy_user_cstring).
//!
//! # PID Binding
//!
//! Usercopy state is bound to the owning process PID to prevent cross-process
//! false positive fault detection in future SMP scenarios.
//!
//! # Per-CPU State (V-5 fix)
//!
//! Both usercopy state and SMAP guard depth are now per-CPU via CpuLocal<T>.
//! This ensures correct behavior in SMP environments where multiple CPUs may
//! be performing user copies concurrently.

use core::marker::PhantomData;
use core::mem::{align_of, size_of};
use core::sync::atomic::{compiler_fence, AtomicBool, AtomicUsize, Ordering};
use cpu_local::current_cpu_id;

// ============================================================================
// Exception-table assisted user accesses (x86_64)
// ============================================================================
//
// x86 has variable-length instructions, so on a fault we can't reliably advance RIP.
// Instead, we emit a Linux-style exception table that maps the faulting instruction
// address to a fixup address inside the same helper. The page fault handler rewrites
// RIP to the fixup, and the helper returns an error to the caller.
//
// Assembly helpers use the System V AMD64 ABI:
// - rdi = first argument (dst for get_u8, dst for put_u8)
// - rsi = second argument (src for get_u8, val for put_u8)
// - rax = return value (0 = success, 1 = fault)
//
// NOTE: Uses Intel syntax (default for Rust inline assembly on x86_64)
core::arch::global_asm!(
    r#"
    .text

    // Copy one byte from user space [rsi] to kernel space [rdi]
    // Returns 0 on success, 1 on fault
    .global __zero_os_usercopy_get_u8
    .hidden __zero_os_usercopy_get_u8
__zero_os_usercopy_get_u8:
.Lget_u8_access:
    mov al, [rsi]           // Read byte from user space - may fault here
    mov [rdi], al           // Write to kernel buffer
    xor eax, eax            // Return 0 (success)
    ret
.Lget_u8_fixup:
    mov eax, 1              // Return 1 (fault)
    ret

    // Exception table entry for get_u8 (PC-relative for PIE/KASLR compatibility)
    // Each .long is a signed 32-bit offset from its own address to the target.
    .pushsection .ex_table,"a"
    .balign 8
.Lex_get_u8_fault:  .long .Lget_u8_access - .Lex_get_u8_fault
.Lex_get_u8_fixup:  .long .Lget_u8_fixup - .Lex_get_u8_fixup
    .popsection

    // Atomically copy one aligned u32 from user space [rsi] to
    // kernel space [rdi]. One dword load is required for futex comparison;
    // four byte loads can synthesize a value that never existed concurrently.
    // Returns 0 on success, 1 on fault.
    .global __zero_os_usercopy_get_u32
    .hidden __zero_os_usercopy_get_u32
__zero_os_usercopy_get_u32:
    .global __zero_os_usercopy_get_u32_access
__zero_os_usercopy_get_u32_access:
.Lget_u32_access:
    mov eax, dword ptr [rsi] // Aligned atomic user load - may fault here
    mov dword ptr [rdi], eax
    xor eax, eax
    ret
.Lget_u32_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_get_u32_fault: .long .Lget_u32_access - .Lex_get_u32_fault
.Lex_get_u32_fixup: .long .Lget_u32_fixup - .Lex_get_u32_fixup
    .popsection

    // Atomically copy one aligned u64 from user space [rsi] to
    // kernel space [rdi].  Robust-list pointers and the signed futex offset
    // are naturally word-sized on the x86_64 ABI; a single load prevents a
    // concurrent userspace update from being synthesized from torn halves.
    // Returns 0 on success, 1 on fault.
    .global __zero_os_usercopy_get_u64
    .hidden __zero_os_usercopy_get_u64
__zero_os_usercopy_get_u64:
.Lget_u64_access:
    mov rax, qword ptr [rsi] // Aligned atomic user load - may fault here
    mov qword ptr [rdi], rax
    xor eax, eax
    ret
.Lget_u64_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_get_u64_fault: .long .Lget_u64_access - .Lex_get_u64_fault
.Lex_get_u64_fixup: .long .Lget_u64_fixup - .Lex_get_u64_fixup
    .popsection

    // Write one byte (sil) to user space [rdi]
    // Returns 0 on success, 1 on fault
    .global __zero_os_usercopy_put_u8
    .hidden __zero_os_usercopy_put_u8
__zero_os_usercopy_put_u8:
.Lput_u8_access:
    mov [rdi], sil          // Write byte to user space - may fault here
    xor eax, eax            // Return 0 (success)
    ret
.Lput_u8_fixup:
    mov eax, 1              // Return 1 (fault)
    ret

    // Exception table entry for put_u8 (PC-relative for PIE/KASLR compatibility)
    .pushsection .ex_table,"a"
    .balign 8
.Lex_put_u8_fault:  .long .Lput_u8_access - .Lex_put_u8_fault
.Lex_put_u8_fixup:  .long .Lput_u8_fixup - .Lex_put_u8_fixup
    .popsection

    // One naturally aligned 32-bit store to user memory.
    .global __zero_os_usercopy_put_u32
    .hidden __zero_os_usercopy_put_u32
__zero_os_usercopy_put_u32:
.Lput_u32_access:
    mov dword ptr [rdi], esi
    xor eax, eax
    ret
.Lput_u32_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_put_u32_fault: .long .Lput_u32_access - .Lex_put_u32_fault
.Lex_put_u32_fixup: .long .Lput_u32_fixup - .Lex_put_u32_fixup
    .popsection

    // One 64-bit store to user memory (fast path for 8-byte copy_to_user).
    .global __zero_os_usercopy_put_u64
    .hidden __zero_os_usercopy_put_u64
__zero_os_usercopy_put_u64:
.Lput_u64_access:
    mov qword ptr [rdi], rsi
    xor eax, eax
    ret
.Lput_u64_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_put_u64_fault: .long .Lput_u64_access - .Lex_put_u64_fault
.Lex_put_u64_fixup: .long .Lput_u64_fixup - .Lex_put_u64_fixup
    .popsection

    // Two 64-bit stores to user memory (16-byte copy_to_user: rlimit, timespec, etc.).
    .global __zero_os_usercopy_put_u64x2
    .hidden __zero_os_usercopy_put_u64x2
__zero_os_usercopy_put_u64x2:
.Lput_u64x2_a0:
    mov qword ptr [rdi], rsi
.Lput_u64x2_a1:
    mov qword ptr [rdi + 8], rdx
    xor eax, eax
    ret
.Lput_u64x2_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_put_u64x2_f0: .long .Lput_u64x2_a0 - .Lex_put_u64x2_f0
.Lex_put_u64x2_r0: .long .Lput_u64x2_fixup - .Lex_put_u64x2_r0
.Lex_put_u64x2_f1: .long .Lput_u64x2_a1 - .Lex_put_u64x2_f1
.Lex_put_u64x2_r1: .long .Lput_u64x2_fixup - .Lex_put_u64x2_r1
    .popsection

    // Three 64-bit stores to user memory (24-byte copy_to_user: sigaltstack).
    .global __zero_os_usercopy_put_u64x3
    .hidden __zero_os_usercopy_put_u64x3
__zero_os_usercopy_put_u64x3:
.Lput_u64x3_a0:
    mov qword ptr [rdi], rsi
.Lput_u64x3_a1:
    mov qword ptr [rdi + 8], rdx
.Lput_u64x3_a2:
    mov qword ptr [rdi + 16], rcx
    xor eax, eax
    ret
.Lput_u64x3_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_put_u64x3_f0: .long .Lput_u64x3_a0 - .Lex_put_u64x3_f0
.Lex_put_u64x3_r0: .long .Lput_u64x3_fixup - .Lex_put_u64x3_r0
.Lex_put_u64x3_f1: .long .Lput_u64x3_a1 - .Lex_put_u64x3_f1
.Lex_put_u64x3_r1: .long .Lput_u64x3_fixup - .Lex_put_u64x3_r1
.Lex_put_u64x3_f2: .long .Lput_u64x3_a2 - .Lex_put_u64x3_f2
.Lex_put_u64x3_r2: .long .Lput_u64x3_fixup - .Lex_put_u64x3_r2
    .popsection

    // Four 64-bit stores to user memory (32-byte copy_to_user: rt_sigaction).
    .global __zero_os_usercopy_put_u64x4
    .hidden __zero_os_usercopy_put_u64x4
__zero_os_usercopy_put_u64x4:
.Lput_u64x4_a0:
    mov qword ptr [rdi], rsi
.Lput_u64x4_a1:
    mov qword ptr [rdi + 8], rdx
.Lput_u64x4_a2:
    mov qword ptr [rdi + 16], rcx
.Lput_u64x4_a3:
    mov qword ptr [rdi + 24], r8
    xor eax, eax
    ret
.Lput_u64x4_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_put_u64x4_f0: .long .Lput_u64x4_a0 - .Lex_put_u64x4_f0
.Lex_put_u64x4_r0: .long .Lput_u64x4_fixup - .Lex_put_u64x4_r0
.Lex_put_u64x4_f1: .long .Lput_u64x4_a1 - .Lex_put_u64x4_f1
.Lex_put_u64x4_r1: .long .Lput_u64x4_fixup - .Lex_put_u64x4_r1
.Lex_put_u64x4_f2: .long .Lput_u64x4_a2 - .Lex_put_u64x4_f2
.Lex_put_u64x4_r2: .long .Lput_u64x4_fixup - .Lex_put_u64x4_r2
.Lex_put_u64x4_f3: .long .Lput_u64x4_a3 - .Lex_put_u64x4_f3
.Lex_put_u64x4_r3: .long .Lput_u64x4_fixup - .Lex_put_u64x4_r3
    .popsection

    // fault-tolerant atomic compare-and-exchange of one aligned
    // user u32.  Arguments are (addr=rdi, expected=rsi, desired=rdx).  The
    // low 32 bits of the return value contain the value observed by cmpxchg;
    // bit 32 is set only when the user access faulted.  This lets robust-futex
    // teardown distinguish a racing owner update from an unmapped word and
    // fail closed on the latter.
    .global __zero_os_usercopy_cmpxchg_u32
    .hidden __zero_os_usercopy_cmpxchg_u32
__zero_os_usercopy_cmpxchg_u32:
    mov eax, esi
.Lcmpxchg_u32_access:
    .global __zero_os_usercopy_cmpxchg_u32_access
__zero_os_usercopy_cmpxchg_u32_access:
    lock cmpxchg dword ptr [rdi], edx
    ret
.Lcmpxchg_u32_fixup:
    mov rax, 0x100000000
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_cmpxchg_u32_fault: .long .Lcmpxchg_u32_access - .Lex_cmpxchg_u32_fault
.Lex_cmpxchg_u32_fixup: .long .Lcmpxchg_u32_fixup - .Lex_cmpxchg_u32_fixup
    .popsection

    // Issue #109 §4.2: Hardware-accelerated bulk usercopy (x86_64 ERMS/FSRM).
    // System V AMD64 ABI:
    //   rdi = dst (kernel dst for copy_from_user, user dst for copy_to_user)
    //   rsi = src (user src for copy_from_user, kernel src for copy_to_user)
    //   rdx = len (bytes to copy)
    // Returns:
    //   rax = remaining uncopied byte count (0 = complete success, >0 = faulted)
    .global __zero_os_usercopy_copy_bytes
    .hidden __zero_os_usercopy_copy_bytes
__zero_os_usercopy_copy_bytes:
    mov rcx, rdx            // rcx = byte count for rep movsb
    cld                     // Guarantee forward copy (DF=0)
.Lcopy_bytes_access:
    .global __zero_os_usercopy_copy_bytes_access
__zero_os_usercopy_copy_bytes_access:
    rep movsb               // Hardware bulk copy; on #PF, RIP stays here and rcx = remaining
    xor eax, eax            // Return 0 (all bytes copied)
    ret
.Lcopy_bytes_fixup:
    mov rax, rcx            // Return remaining uncopied bytes (> 0)
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_copy_bytes_fault:  .long .Lcopy_bytes_access - .Lex_copy_bytes_fault
.Lex_copy_bytes_fixup:  .long .Lcopy_bytes_fixup - .Lex_copy_bytes_fixup
    .popsection

    // Perf Phase 6/8: Fast small-buffer usercopy (1..=256 bytes) avoiding
    // `rep movsb` microcode startup overhead (~20-30 cycles) with a 32-byte
    // unrolled GPR loop + 8/4/2/1-byte tail and exact `.ex_table` fault recovery.
    //   rdi = dst, rsi = src, rdx = len (> 0)
    // Returns 0 on success, 1 on fault.
    .global __zero_os_usercopy_copy_small
    .hidden __zero_os_usercopy_copy_small
__zero_os_usercopy_copy_small:
    cmp rdx, 32
    jb .Lcs_check8
.Lcs_loop32:
.Lcs_ld32_0:
    mov rax, qword ptr [rsi]
.Lcs_ld32_1:
    mov rcx, qword ptr [rsi + 8]
.Lcs_ld32_2:
    mov r8, qword ptr [rsi + 16]
.Lcs_ld32_3:
    mov r9, qword ptr [rsi + 24]
.Lcs_st32_0:
    mov qword ptr [rdi], rax
.Lcs_st32_1:
    mov qword ptr [rdi + 8], rcx
.Lcs_st32_2:
    mov qword ptr [rdi + 16], r8
.Lcs_st32_3:
    mov qword ptr [rdi + 24], r9
    add rsi, 32
    add rdi, 32
    sub rdx, 32
    cmp rdx, 32
    jae .Lcs_loop32
.Lcs_check8:
    cmp rdx, 8
    jb .Lcs_tail4
.Lcs_loop8:
.Lcs_ld8:
    mov rax, qword ptr [rsi]
.Lcs_st8:
    mov qword ptr [rdi], rax
    add rsi, 8
    add rdi, 8
    sub rdx, 8
    cmp rdx, 8
    jae .Lcs_loop8
.Lcs_tail4:
    cmp rdx, 4
    jb .Lcs_tail2
.Lcs_ld4:
    mov eax, dword ptr [rsi]
.Lcs_st4:
    mov dword ptr [rdi], eax
    add rsi, 4
    add rdi, 4
    sub rdx, 4
.Lcs_tail2:
    cmp rdx, 2
    jb .Lcs_tail1
.Lcs_ld2:
    movzx eax, word ptr [rsi]
.Lcs_st2:
    mov word ptr [rdi], ax
    add rsi, 2
    add rdi, 2
    sub rdx, 2
.Lcs_tail1:
    test rdx, rdx
    jz .Lcs_done
.Lcs_ld1:
    mov al, byte ptr [rsi]
.Lcs_st1:
    mov byte ptr [rdi], al
.Lcs_done:
    xor eax, eax
    ret
.Lcs_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_cs_ld32_0_f: .long .Lcs_ld32_0 - .Lex_cs_ld32_0_f
.Lex_cs_ld32_0_x: .long .Lcs_fixup - .Lex_cs_ld32_0_x
.Lex_cs_ld32_1_f: .long .Lcs_ld32_1 - .Lex_cs_ld32_1_f
.Lex_cs_ld32_1_x: .long .Lcs_fixup - .Lex_cs_ld32_1_x
.Lex_cs_ld32_2_f: .long .Lcs_ld32_2 - .Lex_cs_ld32_2_f
.Lex_cs_ld32_2_x: .long .Lcs_fixup - .Lex_cs_ld32_2_x
.Lex_cs_ld32_3_f: .long .Lcs_ld32_3 - .Lex_cs_ld32_3_f
.Lex_cs_ld32_3_x: .long .Lcs_fixup - .Lex_cs_ld32_3_x
.Lex_cs_st32_0_f: .long .Lcs_st32_0 - .Lex_cs_st32_0_f
.Lex_cs_st32_0_x: .long .Lcs_fixup - .Lex_cs_st32_0_x
.Lex_cs_st32_1_f: .long .Lcs_st32_1 - .Lex_cs_st32_1_f
.Lex_cs_st32_1_x: .long .Lcs_fixup - .Lex_cs_st32_1_x
.Lex_cs_st32_2_f: .long .Lcs_st32_2 - .Lex_cs_st32_2_f
.Lex_cs_st32_2_x: .long .Lcs_fixup - .Lex_cs_st32_2_x
.Lex_cs_st32_3_f: .long .Lcs_st32_3 - .Lex_cs_st32_3_f
.Lex_cs_st32_3_x: .long .Lcs_fixup - .Lex_cs_st32_3_x
.Lex_cs_ld8_f: .long .Lcs_ld8 - .Lex_cs_ld8_f
.Lex_cs_ld8_x: .long .Lcs_fixup - .Lex_cs_ld8_x
.Lex_cs_st8_f: .long .Lcs_st8 - .Lex_cs_st8_f
.Lex_cs_st8_x: .long .Lcs_fixup - .Lex_cs_st8_x
.Lex_cs_ld4_f: .long .Lcs_ld4 - .Lex_cs_ld4_f
.Lex_cs_ld4_x: .long .Lcs_fixup - .Lex_cs_ld4_x
.Lex_cs_st4_f: .long .Lcs_st4 - .Lex_cs_st4_f
.Lex_cs_st4_x: .long .Lcs_fixup - .Lex_cs_st4_x
.Lex_cs_ld2_f: .long .Lcs_ld2 - .Lex_cs_ld2_f
.Lex_cs_ld2_x: .long .Lcs_fixup - .Lex_cs_ld2_x
.Lex_cs_st2_f: .long .Lcs_st2 - .Lex_cs_st2_f
.Lex_cs_st2_x: .long .Lcs_fixup - .Lex_cs_st2_x
.Lex_cs_ld1_f: .long .Lcs_ld1 - .Lex_cs_ld1_f
.Lex_cs_ld1_x: .long .Lcs_fixup - .Lex_cs_ld1_x
.Lex_cs_st1_f: .long .Lcs_st1 - .Lex_cs_st1_f
.Lex_cs_st1_x: .long .Lcs_fixup - .Lex_cs_st1_x
    .popsection

    // Exception-table protected 1-byte probe read (used by eBPF probe_read_kernel
    // and non-faulting probe_read_user). Returns 0 on success, 1 on fault.
    // Placed in `.noprobe.text` so the linker bounds it exactly against kprobes/livepatches.
    .pushsection .noprobe.text,"ax",@progbits
    .global __zero_os_usercopy_probe_get_u8
    .hidden __zero_os_usercopy_probe_get_u8
__zero_os_usercopy_probe_get_u8:
    .global __zero_os_usercopy_probe_get_u8_access
__zero_os_usercopy_probe_get_u8_access:
.Lprobe_get_u8_access:
    mov al, [rsi]
    mov [rdi], al
    xor eax, eax
    ret
.Lprobe_get_u8_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_probe_get_u8_fault: .long .Lprobe_get_u8_access - .Lex_probe_get_u8_fault
.Lex_probe_get_u8_fixup: .long .Lprobe_get_u8_fixup - .Lex_probe_get_u8_fixup
    .popsection

    // Exception-table protected aligned 8-byte probe read (used by lock-free CR3
    // page-table validation in eBPF probe_read_kernel). Returns 0 on success, 1 on fault.
    .global __zero_os_usercopy_probe_get_u64
    .hidden __zero_os_usercopy_probe_get_u64
__zero_os_usercopy_probe_get_u64:
    .global __zero_os_usercopy_probe_get_u64_access
__zero_os_usercopy_probe_get_u64_access:
.Lprobe_get_u64_access:
    mov rax, qword ptr [rsi]
    mov qword ptr [rdi], rax
    xor eax, eax
    ret
.Lprobe_get_u64_fixup:
    mov eax, 1
    ret

    .pushsection .ex_table,"a"
    .balign 8
.Lex_probe_get_u64_fault: .long .Lprobe_get_u64_access - .Lex_probe_get_u64_fault
.Lex_probe_get_u64_fixup: .long .Lprobe_get_u64_fixup - .Lex_probe_get_u64_fixup
    .popsection
    .popsection

"#
);

extern "C" {
    /// Copy one byte from user space to kernel buffer.
    /// Returns 0 on success, 1 on fault.
    fn __zero_os_usercopy_get_u8(dst: *mut u8, src: *const u8) -> u32;

    /// Copy one aligned u32 from user space with one atomic load.
    /// Returns 0 on success, 1 on fault.
    fn __zero_os_usercopy_get_u32(dst: *mut u32, src: *const u32) -> u32;

    /// Copy one aligned u64 from user space with one atomic load.
    /// Returns 0 on success, 1 on fault.
    fn __zero_os_usercopy_get_u64(dst: *mut u64, src: *const u64) -> u32;

    /// Atomically compare-and-exchange one aligned user u32.
    /// Returns the observed old value in bits 0..31 and sets bit 32 on fault.
    fn __zero_os_usercopy_cmpxchg_u32(dst: *mut u32, expected: u32, desired: u32) -> u64;

    /// Write one byte to user space.
    /// Returns 0 on success, 1 on fault.
    #[allow(dead_code)]
    fn __zero_os_usercopy_put_u8(dst: *mut u8, val: u8) -> u32;

    /// Store one user u32. Returns 0 on success and 1 on fault.
    fn __zero_os_usercopy_put_u32(dst: *mut u32, val: u32) -> u32;

    /// Store one user u64. Returns 0 on success and 1 on fault.
    fn __zero_os_usercopy_put_u64(dst: *mut u64, val: u64) -> u32;

    /// Store two user u64 values. Returns 0 on success and 1 on fault.
    fn __zero_os_usercopy_put_u64x2(dst: *mut u64, w0: u64, w1: u64) -> u32;

    /// Store three user u64 values. Returns 0 on success and 1 on fault.
    fn __zero_os_usercopy_put_u64x3(dst: *mut u64, w0: u64, w1: u64, w2: u64) -> u32;

    /// Store four user u64 values. Returns 0 on success and 1 on fault.
    fn __zero_os_usercopy_put_u64x4(dst: *mut u64, w0: u64, w1: u64, w2: u64, w3: u64) -> u32;

    /// Issue #109 §4.2: Hardware-accelerated bulk copy between kernel and user memory.
    /// Returns 0 on complete copy, or remaining uncopied byte count (> 0) on fault.
    fn __zero_os_usercopy_copy_bytes(dst: *mut u8, src: *const u8, len: usize) -> usize;

    /// Perf Phase 6: Fast small-buffer copy (1..=256 bytes) avoiding `rep movsb` startup.
    /// Returns 0 on success, 1 on fault.
    fn __zero_os_usercopy_copy_small(dst: *mut u8, src: *const u8, len: usize) -> u32;

    /// The user-access instructions of the two helpers the
    /// no-fault readers run (labels inside the helpers; never read or called).
    static __zero_os_usercopy_get_u32_access: u8;
    static __zero_os_usercopy_cmpxchg_u32_access: u8;

    /// Exception-table protected probe readers for eBPF `probe_read_{kernel,user}`.
    fn __zero_os_usercopy_probe_get_u8(dst: *mut u8, src: *const u8) -> u32;
    fn __zero_os_usercopy_probe_get_u64(dst: *mut u64, src: *const u64) -> u32;
    static __zero_os_usercopy_probe_get_u8_access: u8;
    static __zero_os_usercopy_probe_get_u64_access: u8;
}

/// Direct PC-relative call wrappers for bare-metal PIE builds: avoids GOT
/// indirect `call *GOT(%rip)` + System V ABI caller-saved clobber assumptions
/// (these asm helpers clobber ONLY `rax` and flags, eliminating 5 callee-saved
/// spills in hot usercopy functions while keeping `.ex_table` intact).
#[inline(always)]
unsafe fn call_get_u8(dst: *mut u8, src: *const u8) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_get_u8,
            in("rdi") dst,
            in("rsi") src,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_get_u8(dst, src)
    }
}

#[inline(always)]
unsafe fn call_get_u32(dst: *mut u32, src: *const u32) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_get_u32,
            in("rdi") dst,
            in("rsi") src,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_get_u32(dst, src)
    }
}

#[inline(always)]
unsafe fn call_copy_small(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_copy_small,
            inout("rdi") dst => _,
            inout("rsi") src => _,
            inout("rdx") len => _,
            lateout("eax") fault,
            out("rcx") _,
            out("r8") _,
            out("r9") _,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_copy_small(dst, src, len)
    }
}

#[inline(always)]
unsafe fn call_copy_bytes(dst: *mut u8, src: *const u8, len: usize) -> usize {
    #[cfg(target_os = "none")]
    {
        let rem: usize;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_copy_bytes,
            inout("rdi") dst => _,
            inout("rsi") src => _,
            inout("rdx") len => _,
            lateout("rax") rem,
            out("rcx") _,
        );
        rem
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_copy_bytes(dst, src, len)
    }
}

#[inline(always)]
unsafe fn call_get_u64(dst: *mut u64, src: *const u64) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_get_u64,
            in("rdi") dst,
            in("rsi") src,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_get_u64(dst, src)
    }
}

#[inline(always)]
unsafe fn call_put_u8(dst: *mut u8, val: u8) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_put_u8,
            in("rdi") dst,
            in("sil") val,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_put_u8(dst, val)
    }
}

#[inline(always)]
unsafe fn call_put_u32(dst: *mut u32, val: u32) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_put_u32,
            in("rdi") dst,
            in("esi") val,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_put_u32(dst, val)
    }
}

#[inline(always)]
unsafe fn call_put_u64(dst: *mut u64, val: u64) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_put_u64,
            in("rdi") dst,
            in("rsi") val,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_put_u64(dst, val)
    }
}

#[inline(always)]
unsafe fn call_put_u64x2(dst: *mut u64, w0: u64, w1: u64) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_put_u64x2,
            in("rdi") dst,
            in("rsi") w0,
            in("rdx") w1,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_put_u64x2(dst, w0, w1)
    }
}

#[inline(always)]
unsafe fn call_put_u64x3(dst: *mut u64, w0: u64, w1: u64, w2: u64) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_put_u64x3,
            in("rdi") dst,
            in("rsi") w0,
            in("rdx") w1,
            in("rcx") w2,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_put_u64x3(dst, w0, w1, w2)
    }
}

#[inline(always)]
unsafe fn call_put_u64x4(dst: *mut u64, w0: u64, w1: u64, w2: u64, w3: u64) -> u32 {
    #[cfg(target_os = "none")]
    {
        let fault: u32;
        core::arch::asm!(
            "call {f}",
            f = sym __zero_os_usercopy_put_u64x4,
            in("rdi") dst,
            in("rsi") w0,
            in("rdx") w1,
            in("rcx") w2,
            in("r8") w3,
            lateout("eax") fault,
        );
        fault
    }
    #[cfg(not(target_os = "none"))]
    {
        __zero_os_usercopy_put_u64x4(dst, w0, w1, w2, w3)
    }
}

/// Whether `ip` is the user-access instruction of
/// `__zero_os_usercopy_get_u32` or `__zero_os_usercopy_cmpxchg_u32`, the only
/// helpers that run with `nofault` set.
fn nofault_access_ip(ip: usize) -> bool {
    nofault_access_ips().contains(&ip)
}

/// One binding list for the handler, hosted test and linked-ELF verifier.
fn nofault_access_ips() -> [usize; 2] {
    [
        core::ptr::addr_of!(__zero_os_usercopy_get_u32_access) as usize,
        core::ptr::addr_of!(__zero_os_usercopy_cmpxchg_u32_access) as usize,
    ]
}

/// Exercise the Rust symbol bindings in the booted, relocated kernel too.
#[cfg(feature = "syscall_test")]
pub fn verify_nofault_bindings() {
    for access in nofault_access_ips() {
        assert!(nofault_access_ip(access));
        assert!(crate::exception_table::lookup(access).is_some());
        assert!(!nofault_access_ip(access - 1) && !nofault_access_ip(access + 1));
    }
    klog_always!("TD-USERCOPY-1: runtime nofault bindings verified");
}

/// Exception-safe byte read from user space
#[inline(always)]
unsafe fn copy_byte_from_user(dst: *mut u8, src: *const u8) -> Result<(), ()> {
    if __zero_os_usercopy_get_u8(dst, src) == 0 {
        Ok(())
    } else {
        Err(())
    }
}

/// Issue #109 §4.2: Boot-latched CR4.SMAP status shared by `UserAccessGuard`.
///
/// Published once by the BSP in `enable_protections()` and fail-closed verified
/// on every AP before online publication. Eliminates per-access `mov rax, cr4`
/// privileged reads on hot futex/syscall paths while staying safe in `--features kcov`
/// environments without SMAP.
static SMAP_ENABLED: AtomicBool = AtomicBool::new(false);

/// Publish the BSP's latched CR4.SMAP enablement state for `UserAccessGuard`.
pub fn publish_smap_enabled(enabled: bool) {
    SMAP_ENABLED.store(enabled, Ordering::Release);
}

/// Return the boot-latched CR4.SMAP enablement state.
#[inline(always)]
pub fn smap_enabled_cached() -> bool {
    SMAP_ENABLED.load(Ordering::Relaxed)
}

/// User-copy state with PID binding for SMP safety (V-5 fix)
///
/// Each CPU maintains its own copy state via CpuLocal<T>, ensuring that
/// concurrent user copies on different CPUs do not interfere with each other.
///
/// Removed the `faulted` flag. Exception table fixups now handle
/// fault recovery directly in the assembly helpers.
/// Issue #109 §4.2: Removed write-only `remaining` field and downgraded per-CPU
/// stores from `SeqCst` (`LOCK XCHG`) to `Relaxed` payload + `Release`/`Acquire`
/// `active` gate with `compiler_fence(SeqCst)`.
/// Maximum CPUs supported by the fixed `.bss` per-CPU usercopy table.
/// Matches `cpu_local::max_cpus()` (64).
const USERCOPY_MAX_CPUS: usize = 64;

/// Maximum copy size routed through the zero-CLI fast small-copy path.
const USERCOPY_SMALL_FAST_MAX: usize = 512;

/// Per-CPU usercopy state and SMAP nesting depth in one 64-byte cache line.
///
/// Stored in fixed `.bss` (`PERCPU_USERCOPY`) to avoid two `CpuLocal` lazy-init
/// indirections and cross-cacheline traffic on every usercopy.
#[repr(align(64))]
struct UserCopyState {
    /// True if currently executing a user copy operation
    active: AtomicBool,
    /// PI parity (review D2-1): the active access must not have its
    /// fault resolved (Linux `pagefault_disable`); see [`nofault_usercopy_fault`].
    nofault: AtomicBool,
    /// PID that owns the active user copy (0 = none/kernel)
    pid: AtomicUsize,
    /// Inclusive start address of the current user buffer
    start: AtomicUsize,
    /// Exclusive end address of the current user buffer
    end: AtomicUsize,
    /// Per-CPU SMAP guard nesting depth counter (S-5 + V-5 fix)
    smap_depth: AtomicUsize,
    /// Exact user address that triggered the most recent exception-table fixup
    /// inside an active usercopy scope (used by Ring-0 demand-ELF / swap retry).
    last_fault_addr: AtomicUsize,
    /// Set by `#PF` when a Ring-0 usercopy fault hit physical frame exhaustion
    /// (`NeedsReclaim`) so the retry slow path runs synchronous direct reclaim
    /// outside `UserCopyScope` with `IF=1`.
    oom_reclaim_needed: AtomicBool,
    /// Set by `#PF` when nonblocking lazy main-stack growth contended across
    /// its bounded try-lock budget so preemptible task context can finish the
    /// stack expansion outside `UserCopyScope`.
    stack_grow_needed: AtomicBool,
}

impl UserCopyState {
    /// Create a new zeroed UserCopyState
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            nofault: AtomicBool::new(false),
            pid: AtomicUsize::new(0),
            start: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            smap_depth: AtomicUsize::new(0),
            last_fault_addr: AtomicUsize::new(0),
            oom_reclaim_needed: AtomicBool::new(false),
            stack_grow_needed: AtomicBool::new(false),
        }
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_USERCOPY_STATE: UserCopyState = UserCopyState::new();

/// Fixed `.bss` per-CPU usercopy state + SMAP nesting depth (zero heap, zero `CpuLocal` indirection).
static PERCPU_USERCOPY: [UserCopyState; USERCOPY_MAX_CPUS] =
    [EMPTY_USERCOPY_STATE; USERCOPY_MAX_CPUS];

#[inline(always)]
fn percpu_usercopy_slot(cpu_id: usize) -> &'static UserCopyState {
    let idx = if cpu_id < USERCOPY_MAX_CPUS {
        cpu_id
    } else {
        0
    };
    &PERCPU_USERCOPY[idx]
}

#[inline(always)]
fn with_usercopy_state<R>(cpu_id: usize, f: impl FnOnce(&UserCopyState) -> R) -> R {
    f(percpu_usercopy_slot(cpu_id))
}

#[inline(always)]
fn with_smap_depth<R>(cpu_id: usize, f: impl FnOnce(&AtomicUsize) -> R) -> R {
    f(&percpu_usercopy_slot(cpu_id).smap_depth)
}

/// Compatibility no-op. `PERCPU_USERCOPY` statically stores each CPU's
/// fault-tracking state and SMAP nesting depth.
pub fn force_init_usercopy_locals() {}

/// Combined SMAP + per-CPU fault-tracking scope for hot usercopy paths.
///
/// Perf Phase 6/7:
/// - `enter_fast`: used for production `copy_from_user`/`copy_to_user` (both
///   small copies `<= USERCOPY_SMALL_FAST_MAX` and chunked copies), C-string
///   scans, and atomic scalar loads/stores. Executes `STAC` / `CLAC` WITHOUT
///   `pushfq` / `cli` / `sti`, matching Linux x86-64 `user_access_begin` /
///   `user_access_end`. This is safe because Nilix Ring-0 execution is strictly
///   non-preemptible (timer IRQ only preempts `RPL==3`), every IDT entry
///   executes `clac_if_smap()` before touching any kernel code, and `IRETQ`
///   atomically restores `RFLAGS.AC`.
/// - `enter_irq_disabled`: used for `compare_exchange_user_u32` and for the
///   `syscall_test`-only `IF=0` shared-fault Busy/remote-holder probes
///   (`ST-K2-FORCED-BUSY-USERCOPY-IF0`, `ST-K2-REMOTE-HOLDER-ACK`).
#[inline(always)]
fn read_rflags_raw() -> u64 {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let flags: u64;
        unsafe {
            core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
        }
        flags
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        0
    }
}

const RFLAGS_IF_BIT: u64 = 1 << 9;
const RFLAGS_AC_BIT: u64 = 1 << 18;

struct UserCopyScope {
    slot: &'static UserCopyState,
    smap_active: bool,
    did_stac: bool,
    nofault: bool,
    restore_interrupts: bool,
}

impl UserCopyScope {
    /// Fast zero-CLI usercopy scope for small copies (`<= 256` bytes) and scalar ops.
    #[inline(always)]
    fn enter_fast(buffer_start: usize, len: usize, nofault: bool) -> Option<Self> {
        Self::enter_fast_for_pid(None, buffer_start, len, nofault)
    }

    /// Check the tracked address space and bind the fault slot with the
    /// same CPU sample. The check itself must be non-blocking.
    #[inline(always)]
    fn active_binding(
        check_cr3: impl FnOnce(usize) -> bool,
    ) -> Option<(usize, &'static UserCopyState)> {
        let cpu = current_cpu_id();
        check_cr3(cpu).then(|| (cpu, percpu_usercopy_slot(cpu)))
    }

    /// The caller's PID survives a blocking fault-in. Its CPU may change
    /// between copies or retries. Sample the executing CPU for both CR3 and
    /// the fault slot at each scope boundary. No sleep is allowed until drop.
    #[inline(always)]
    fn enter_fast_for_pid(
        pid: Option<usize>,
        buffer_start: usize,
        len: usize,
        nofault: bool,
    ) -> Option<Self> {
        let (cpu_id, slot) = Self::active_binding(ensure_user_address_space_active)?;
        let pid = pid.unwrap_or_else(|| crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0));
        let smap_active = smap_enabled_cached();

        let mut did_stac = false;
        if smap_active {
            let prev = slot.smap_depth.load(Ordering::Relaxed);
            slot.smap_depth.store(prev + 1, Ordering::Relaxed);
            // Common unnested path (`prev == 0`) sets AC without reading RFLAGS.
            // If nested (`prev != 0`, e.g. inside an IRQ/exception handler that
            // interrupted an outer `enter_fast` after IDT ran `clac_if_smap()`),
            // inspect hardware `RFLAGS.AC` so we execute `STAC`/`CLAC` iff AC==0.
            did_stac = prev == 0 || (read_rflags_raw() & RFLAGS_AC_BIT) == 0;
            if did_stac {
                // SAFETY: Every IDT handler clears AC at entry (`clac_if_smap`),
                // Ring-0 is non-preemptible, and `IRETQ` restores RFLAGS.AC.
                unsafe {
                    core::arch::asm!("stac", options(nostack, nomem));
                }
            }
        }

        slot.pid.store(pid, Ordering::Relaxed);
        slot.start.store(buffer_start, Ordering::Relaxed);
        slot.end
            .store(buffer_start.saturating_add(len), Ordering::Relaxed);
        slot.last_fault_addr.store(0, Ordering::Relaxed);
        slot.oom_reclaim_needed.store(false, Ordering::Relaxed);
        slot.stack_grow_needed.store(false, Ordering::Relaxed);
        if nofault {
            slot.nofault.store(true, Ordering::Relaxed);
        }
        slot.active.store(true, Ordering::Release);
        compiler_fence(Ordering::SeqCst);

        Some(Self {
            slot,
            smap_active,
            did_stac,
            nofault,
            restore_interrupts: false,
        })
    }

    /// Interrupt-disabled usercopy scope for `compare_exchange_user_u32` and
    /// `syscall_test` `IF=0` shared-fault Busy probes.
    #[inline]
    fn enter_irq_disabled(buffer_start: usize, len: usize, nofault: bool) -> Option<Self> {
        let smap_active = smap_enabled_cached();
        let saved_rflags = read_rflags_raw();
        let restore_interrupts = (saved_rflags & RFLAGS_IF_BIT) != 0;
        if restore_interrupts {
            x86_64::instructions::interrupts::disable();
        }
        let did_stac = smap_active && (saved_rflags & RFLAGS_AC_BIT) == 0;
        let cpu_id = current_cpu_id();
        if !ensure_user_address_space_active(cpu_id) {
            if restore_interrupts {
                x86_64::instructions::interrupts::enable();
            }
            return None;
        }
        let slot = percpu_usercopy_slot(cpu_id);
        let pid = current_pid_raw();

        if smap_active {
            let prev = slot.smap_depth.load(Ordering::Relaxed);
            slot.smap_depth.store(prev + 1, Ordering::Relaxed);
            if did_stac {
                unsafe {
                    core::arch::asm!("stac", options(nostack, nomem));
                }
            }
        }

        slot.pid.store(pid, Ordering::Relaxed);
        slot.start.store(buffer_start, Ordering::Relaxed);
        slot.end
            .store(buffer_start.saturating_add(len), Ordering::Relaxed);
        slot.last_fault_addr.store(0, Ordering::Relaxed);
        slot.oom_reclaim_needed.store(false, Ordering::Relaxed);
        slot.stack_grow_needed.store(false, Ordering::Relaxed);
        if nofault {
            slot.nofault.store(true, Ordering::Relaxed);
        }
        slot.active.store(true, Ordering::Release);
        compiler_fence(Ordering::SeqCst);

        Some(Self {
            slot,
            smap_active,
            did_stac,
            nofault,
            restore_interrupts,
        })
    }

    /// Update the active user address range in-place for multi-pointer helpers.
    #[inline(always)]
    fn set_range(&self, start: usize, len: usize) {
        self.slot.start.store(start, Ordering::Relaxed);
        self.slot
            .end
            .store(start.saturating_add(len), Ordering::Relaxed);
        compiler_fence(Ordering::SeqCst);
    }
}

impl Drop for UserCopyScope {
    #[inline(always)]
    fn drop(&mut self) {
        compiler_fence(Ordering::SeqCst);
        self.slot.active.store(false, Ordering::Release);
        if self.nofault {
            self.slot.nofault.store(false, Ordering::Relaxed);
        }
        if self.smap_active {
            let cur_depth = self.slot.smap_depth.load(Ordering::Relaxed);
            debug_assert!(cur_depth > 0, "SMAP guard depth underflow");
            self.slot
                .smap_depth
                .store(cur_depth.saturating_sub(1), Ordering::Relaxed);
            if self.did_stac || cur_depth == 1 {
                unsafe {
                    core::arch::asm!("clac", options(nostack, nomem));
                }
            }
        }
        if self.restore_interrupts {
            x86_64::instructions::interrupts::enable();
        }
    }
}

/// Helper to get current process PID (0 if none)
#[inline]
fn current_pid_raw() -> usize {
    crate::process::current_pid().unwrap_or(0)
}

/// RAII guard to temporarily lift SMAP for intentional user memory access
///
/// When SMAP (Supervisor Mode Access Prevention) is enabled, the kernel cannot
/// directly read/write user memory. This guard uses STAC (Set AC flag) to
/// temporarily allow kernel access to user pages, and CLAC (Clear AC flag)
/// on drop to restore protection.
///
/// # Nesting Support
///
/// This guard supports nesting: only the outermost guard executes STAC/CLAC.
/// Nested guards simply increment/decrement a depth counter without affecting
/// the AC flag. This prevents the bug where nested guard drops would clear AC
/// prematurely (e.g., when `copy_user_str_array` calls `copy_user_cstring`).
///
/// # Interrupt Safety
///
/// The outermost guard disables interrupts before executing STAC and restores
/// them after CLAC. This prevents interrupt handlers from running with the AC
/// flag set, which could allow unintended access to user memory.
///
/// # Safety
///
/// This guard should only be used around intentional user memory accesses
/// in controlled contexts (e.g., copy_from_user, copy_to_user).
#[must_use]
pub struct UserAccessGuard {
    /// Whether SMAP was active when the guard was created
    smap_active: bool,
    /// Whether this guard executed `STAC` (and therefore must execute `CLAC` on drop)
    did_stac: bool,
    /// CPU this guard was created on (per-CPU depth must be balanced on same CPU)
    cpu_id: usize,
    /// Whether THIS guard disabled interrupts on entry (must always re-enable on drop)
    interrupts_were_enabled: bool,
}

impl UserAccessGuard {
    /// Create a new guard that temporarily disables SMAP if active
    ///
    /// # Nesting Behavior
    ///
    /// - Executes `STAC`/`CLAC` whenever hardware `RFLAGS.AC` was 0 on entry
    ///   (covering both outermost guards and IRQ/exception handlers that
    ///   interrupted an `IF=1` `UserCopyScope::enter_fast` after IDT `CLAC`).
    /// - Always restores interrupts if *this* guard disabled them on entry.
    ///
    /// # R25-10 Fix
    ///
    /// Interrupts are disabled before STAC to prevent interrupt handlers from
    /// running with AC=1 (user access allowed).
    #[inline]
    pub fn new() -> Self {
        let smap_active = smap_enabled_cached();

        if smap_active {
            // Capture RFLAGS.{IF,AC} and disable interrupts before reading cpu_id or setting AC.
            let saved_rflags = read_rflags_raw();
            let interrupts_were_enabled = (saved_rflags & RFLAGS_IF_BIT) != 0;
            if interrupts_were_enabled {
                x86_64::instructions::interrupts::disable();
            }
            let did_stac = (saved_rflags & RFLAGS_AC_BIT) == 0;
            let cpu_id = current_cpu_id();
            // V-5 + Phase 4: IRQs are disabled and `cpu_id` is strictly per-CPU,
            // so load+store avoids a ~20-cycle bus-locked `LOCK XADD` on every usercopy.
            with_smap_depth(cpu_id, |d| {
                let prev = d.load(Ordering::Relaxed);
                d.store(prev + 1, Ordering::Relaxed);
            });
            if did_stac {
                // Set AC flag to allow supervisor access to user pages
                unsafe {
                    core::arch::asm!("stac", options(nostack, nomem));
                }
            }
            UserAccessGuard {
                smap_active: true,
                did_stac,
                cpu_id,
                interrupts_were_enabled,
            }
        } else {
            UserAccessGuard {
                smap_active: false,
                did_stac: false,
                cpu_id: current_cpu_id(),
                interrupts_were_enabled: false,
            }
        }
    }

    /// Issue #109 §4.2: Acquire SMAP guard for usercopy only after proving the
    /// pinned CPU is running on a user address space (`active_cr3 != boot_cr3`).
    ///
    /// Interrupts are disabled BEFORE reading `cpu_id` and checking CR3 so no
    /// task migration can interpose between the check and `STAC`. On failure,
    /// interrupts are restored and `None` is returned without ever setting `AC`.
    #[inline]
    fn try_new_for_usercopy() -> Option<Self> {
        let smap_active = smap_enabled_cached();

        if smap_active {
            let saved_rflags = read_rflags_raw();
            let interrupts_were_enabled = (saved_rflags & RFLAGS_IF_BIT) != 0;
            if interrupts_were_enabled {
                x86_64::instructions::interrupts::disable();
            }
            let did_stac = (saved_rflags & RFLAGS_AC_BIT) == 0;
            let cpu_id = current_cpu_id();
            if !ensure_user_address_space_active(cpu_id) {
                if interrupts_were_enabled {
                    x86_64::instructions::interrupts::enable();
                }
                return None;
            }
            with_smap_depth(cpu_id, |d| {
                let prev = d.load(Ordering::Relaxed);
                d.store(prev + 1, Ordering::Relaxed);
            });
            if did_stac {
                unsafe {
                    core::arch::asm!("stac", options(nostack, nomem));
                }
            }
            Some(UserAccessGuard {
                smap_active: true,
                did_stac,
                cpu_id,
                interrupts_were_enabled,
            })
        } else {
            let cpu_id = current_cpu_id();
            if !ensure_user_address_space_active(cpu_id) {
                return None;
            }
            Some(UserAccessGuard {
                smap_active: false,
                did_stac: false,
                cpu_id,
                interrupts_were_enabled: false,
            })
        }
    }
}

impl Default for UserAccessGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for UserAccessGuard {
    /// Drop the guard, restoring SMAP protection if this is the outermost guard
    ///
    /// # Nesting Behavior
    ///
    /// - Outermost guard (depth 1→0): Executes CLAC to re-enable SMAP, restores interrupts
    /// - Inner guards (depth >1): Only decrements counter, no CLAC/interrupt change
    ///
    /// # R25-10 Fix
    ///
    /// Interrupts are restored after CLAC to maintain the interrupt-disabled window
    /// around the AC=1 period.
    #[inline]
    fn drop(&mut self) {
        let current_cpu = current_cpu_id();

        // Detect CPU migration and apply corrective CLAC instead of panicking.
        // In a non-preemptible kernel this should never happen, but if preemption is added
        // in the future, a panic here would be fatal. Instead, issue a corrective CLAC on
        // the current CPU to guarantee SMAP is re-enabled, and log a warning.
        if current_cpu != self.cpu_id {
            if self.smap_active {
                // Corrective: ensure SMAP is re-enabled on the current CPU regardless
                // of depth counter state. This may leave the original CPU's depth counter
                // incremented, but that's safer than leaving SMAP disabled anywhere.
                unsafe {
                    core::arch::asm!("clac", options(nostack, nomem));
                }
                // Best-effort: decrement the *current* CPU's depth counter if possible.
                // This is imprecise but prevents underflow assertion on subsequent guards.
                let slot = percpu_usercopy_slot(current_cpu);
                let cur_depth = slot.smap_depth.load(Ordering::Relaxed);
                if cur_depth > 0 {
                    slot.smap_depth.fetch_sub(1, Ordering::Relaxed);
                }
                if self.interrupts_were_enabled {
                    x86_64::instructions::interrupts::enable();
                }
            }
            kprintln!(
                "[usercopy] R106-7 WARNING: UserAccessGuard created on CPU {} dropped on CPU {}; \
                 corrective CLAC issued",
                self.cpu_id,
                current_cpu
            );
            return;
        }

        if self.smap_active {
            // Only execute CLAC when this is the outermost guard (depth 1→0)
            // V-5 fix: Use per-CPU depth counter
            // Check BEFORE atomic sub to avoid leaving the counter
            // at usize::MAX on underflow. The assert after fetch_sub would panic
            // anyway, but the counter state would be corrupted.
            let prev_depth = with_smap_depth(current_cpu, |d| {
                let cur_depth = d.load(Ordering::Relaxed);
                assert!(cur_depth > 0, "SMAP guard depth underflow");
                d.store(cur_depth - 1, Ordering::Relaxed);
                cur_depth
            });
            if self.did_stac || prev_depth == 1 {
                // Clear AC flag to restore SMAP protection
                unsafe {
                    core::arch::asm!("clac", options(nostack, nomem));
                }
            }
            // Always restore interrupts if *this* guard disabled them on entry.
            if self.interrupts_were_enabled {
                x86_64::instructions::interrupts::enable();
            }
        }
    }
}

/// Check if a user copy is currently in progress for the current process
///
/// # PID Binding
///
/// Returns true only if:
/// 1. A usercopy is active, AND
/// 2. The active usercopy belongs to the current process
///
/// This prevents false positive fault detection in SMP scenarios where
/// one CPU might fault while another CPU is doing a usercopy.
///
/// # V-5 fix
///
/// Now uses per-CPU state, so each CPU only checks its own usercopy status.
#[inline]
pub fn is_in_usercopy() -> bool {
    let pid = current_pid_raw();
    let s = percpu_usercopy_slot(current_cpu_id());
    s.active.load(Ordering::Acquire) && s.pid.load(Ordering::Relaxed) == pid
}

// Removed set_usercopy_fault() and check_and_clear_fault()
// Exception table fixups now handle fault recovery directly in assembly helpers.

/// RAII guard for user copy state with PID binding
struct UserCopyGuard {
    /// CPU this guard was created on (per-CPU state lives in that CPU's slot)
    cpu_id: usize,
    /// PID that owns this usercopy operation.
    ///
    /// Stored so migration-tolerant drop can clear the originating
    /// CPU's per-CPU state only if it still belongs to the same process.
    pid: usize,
}

impl UserCopyGuard {
    /// Create a new UserCopyGuard on `cpu_id`, registering the current copy operation.
    ///
    /// Issue #109 §4.2: Uses `Relaxed` stores for payload fields followed by
    /// `active.store(true, Release)` + `compiler_fence(SeqCst)` — zero `LOCK XCHG`
    /// hardware fences while preserving strict program-order visibility for
    /// same-CPU `#PF` and Release/Acquire visibility for cross-CPU cleanup.
    #[inline]
    fn new_on_cpu(cpu_id: usize, buffer_start: usize, len: usize, nofault: bool) -> Self {
        let pid = current_pid_raw();
        with_usercopy_state(cpu_id, |s| {
            s.pid.store(pid, Ordering::Relaxed);
            s.start.store(buffer_start, Ordering::Relaxed);
            s.end
                .store(buffer_start.saturating_add(len), Ordering::Relaxed);
            s.last_fault_addr.store(0, Ordering::Relaxed);
            s.oom_reclaim_needed.store(false, Ordering::Relaxed);
            s.stack_grow_needed.store(false, Ordering::Relaxed);
            // PI review D2-1: faults resolve unless the helper opts out.
            s.nofault.store(nofault, Ordering::Relaxed);
            s.active.store(true, Ordering::Release);
        });
        compiler_fence(Ordering::SeqCst);
        UserCopyGuard { cpu_id, pid }
    }
}

impl Drop for UserCopyGuard {
    #[inline]
    fn drop(&mut self) {
        compiler_fence(Ordering::SeqCst);
        let current_cpu = current_cpu_id();

        // Detect CPU migration and perform best-effort cleanup instead
        // of panicking.  Follows the same pattern as UserAccessGuard.
        if current_cpu != self.cpu_id {
            let s = percpu_usercopy_slot(self.cpu_id);
            let cleared =
                if !s.active.load(Ordering::Acquire) || s.pid.load(Ordering::Relaxed) != self.pid {
                    false
                } else {
                    s.active.store(false, Ordering::Release);
                    s.pid.store(0, Ordering::Relaxed);
                    s.start.store(0, Ordering::Relaxed);
                    s.end.store(0, Ordering::Relaxed);
                    s.nofault.store(false, Ordering::Release);
                    true
                };

            kprintln!(
                "[usercopy] R108-2 WARNING: UserCopyGuard created on CPU {} dropped on CPU {} \
                 (pid={}); {}",
                self.cpu_id,
                current_cpu,
                self.pid,
                if cleared {
                    "stale per-CPU state cleared"
                } else {
                    "state not cleared (pid mismatch or CPU out of range)"
                }
            );
            return;
        }

        with_usercopy_state(current_cpu, |s| {
            s.active.store(false, Ordering::Release);
            s.pid.store(0, Ordering::Relaxed);
            s.start.store(0, Ordering::Relaxed);
            s.end.store(0, Ordering::Relaxed);
            s.nofault.store(false, Ordering::Relaxed);
        });
    }
}

/// User space address boundary (canonical lower half on x86_64)
pub const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;

/// Minimum user-space mapping address.
///
/// Prevents NULL pointer dereference exploitation by disallowing mappings
/// at low addresses. A kernel NULL pointer bug can be exploited if user
/// space can map page 0 with controlled content.
///
/// 64KB is the Linux default (vm.mmap_min_addr). This prevents:
/// - Direct NULL dereference exploitation
/// - Near-NULL dereference exploitation (struct member access)
/// - Integer overflow to near-zero addresses
///
/// This should be enforced in both mmap and pointer validation.
pub const MMAP_MIN_ADDR: usize = 0x10000; // 64KB

/// Maximum bytes to copy before yielding to interrupts.
///
/// When copying large buffers with interrupts disabled (SMAP mode), we risk
/// starving timer interrupts and causing scheduler/watchdog timeouts.
/// Copy in chunks and briefly re-enable interrupts between chunks.
///
/// 4KB (page size) is a good balance:
/// - Small enough to not noticeably delay timer interrupts (~1ms @ 1GHz)
/// - Large enough to amortize the interrupt enable/disable overhead
const USERCOPY_CHUNK_SIZE: usize = 32768;

/// Smaller chunk size for user-string copy helpers.
///
/// String copies are byte-by-byte and run in hot syscall paths (open, exec).
/// Using a smaller SMAP window (256 bytes vs. 4KB) reduces the time spent
/// with interrupts disabled and SMAP bypassed.  Between chunks, interrupts
/// are re-enabled and per-CPU state is cleared, making migration safe.
const USERCOPY_STR_CHUNK_SIZE: usize = 256;

/// Check if a pointer is properly aligned for type T
#[inline]
fn is_aligned(ptr: usize, align: usize) -> bool {
    // Alignment must be power of 2; 0 or 1 means no alignment requirement
    if align <= 1 {
        return true;
    }
    debug_assert!(align.is_power_of_two(), "alignment must be power of two");
    ptr & (align - 1) == 0
}

/// Validate that an address range is in user space
///
/// # Arguments
/// * `ptr` - Starting address
/// * `len` - Length in bytes
///
/// # Returns
/// * `true` if the range [ptr, ptr+len) is entirely in valid user space
/// * `false` if null, below MMAP_MIN_ADDR, in kernel space, or would overflow
///
/// # Zero Length Handling
///
/// When `len == 0`, returns `true` if `ptr` is a valid non-null user-space
/// address. This allows validation of pointer-only operations where no
/// actual memory access will occur.
///
/// # R65-11 FIX: Minimum Address Check
///
/// Rejects pointers below MMAP_MIN_ADDR to prevent NULL dereference
/// exploitation attacks.
#[inline(always)]
fn validate_user_range(ptr: usize, len: usize) -> bool {
    if ptr < MMAP_MIN_ADDR || ptr >= USER_SPACE_TOP {
        return false;
    }
    len <= (USER_SPACE_TOP - 1) - ptr
}

/// Validate that an address range is in user space with alignment check
///
/// Like `validate_user_range` but also checks alignment requirements.
#[inline]
fn validate_user_range_aligned(ptr: usize, len: usize, align: usize) -> bool {
    validate_user_range(ptr, len) && is_aligned(ptr, align)
}

/// Issue #109 §4.2 (Invariant S2): pure predicate checking that the active CR3
/// is a tracked user address space rather than the boot PML4 template (which
/// retains the 0-4 GiB supervisor identity map in PML4[0]).
#[inline(always)]
fn is_user_address_space_active(active_cr3: u64, boot_cr3: u64) -> bool {
    active_cr3 != 0 && boot_cr3 != 0 && active_cr3 != boot_cr3
}

/// Issue #109 §4.2 (Invariant S2): O(1) fail-closed non-boot-CR3 guard.
///
/// Approach A removed all lower-half supervisor mappings from user
/// address spaces (verified by `PageTableManager` guards, `mitigation_probe`,
/// and Ring-3 `test_identity_map_boundary`), and `CR0.WP=1` is enforced on BSP
/// and every AP. Refusing `boot_cr3` (and untracked CR3 `0`) before
/// `STAC` replaces per-page 4-level software page-table walks on hot usercopy
/// paths while closing the only address space that retains a lower-half
/// supervisor identity map.
#[inline(always)]
fn ensure_user_address_space_active(cpu_id: usize) -> bool {
    let active_cr3 = mm::tlb_shootdown::tracked_cr3_for_cpu(cpu_id);
    let boot_cr3 = crate::process::boot_cr3_phys();
    is_user_address_space_active(active_cr3, boot_cr3)
}

// ============================================================================
// UserAddr — Provenance-Safe User-Space Address Wrapper
// ============================================================================

/// Provenance-safe user-space address wrapper.
///
/// Wraps a `usize` instead of a raw pointer to avoid Rust pointer provenance UB
/// when performing arithmetic on user-space addresses. User addresses are not
/// within any Rust allocation, so `ptr.add(offset)` is technically undefined
/// behavior under Rust's provenance model. `UserAddr` uses integer arithmetic
/// exclusively, side-stepping the issue.
///
/// # Design
///
/// `UserAddr` is intentionally minimal — it holds an untrusted address and
/// provides safe offset arithmetic. Validation (null checks, user-space range
/// checks, alignment) is performed by the usercopy functions that consume it,
/// not by `UserAddr` itself. This keeps the type lightweight and composable.
///
/// # Example
///
/// ```ignore
/// let addr = UserAddr::new(user_buf_ptr as usize);
/// let offset_addr = addr.checked_add(42).ok_or(())?;
/// copy_from_user_addr(&mut kernel_buf, addr)?;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UserAddr(usize);

impl UserAddr {
    /// Create a new `UserAddr` from a raw address.
    ///
    /// No validation is performed here; the usercopy functions that consume
    /// this value will validate range and alignment as needed.
    #[inline]
    pub const fn new(addr: usize) -> Self {
        Self(addr)
    }

    /// Return the underlying address as `usize`.
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }

    /// Convert to a const raw pointer (for passing to assembly helpers).
    ///
    /// The returned pointer has no Rust provenance; it is manufactured from
    /// an integer. This is intentional — user addresses should never carry
    /// kernel provenance.
    #[inline]
    pub const fn as_const_ptr(self) -> *const u8 {
        self.0 as *const u8
    }

    /// Convert to a mut raw pointer (for passing to assembly helpers).
    #[inline]
    pub const fn as_mut_ptr(self) -> *mut u8 {
        self.0 as *mut u8
    }

    /// Checked offset: returns `None` on integer overflow.
    #[inline]
    pub const fn checked_add(self, offset: usize) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(addr) => Some(Self(addr)),
            None => None,
        }
    }

    /// Checked offset that returns `None` on overflow or if the
    /// result would land outside user-space.  Callers that need overflow detection
    /// (e.g., buffer-end computation) should use this instead of `wrapping_offset`.
    #[inline]
    pub fn checked_offset(self, off: usize) -> Option<Self> {
        let addr = self.0.checked_add(off)?;
        if addr >= USER_SPACE_TOP {
            return None;
        }
        Some(Self(addr))
    }

    /// Wrapping offset (matches the existing `wrapping_add` pattern in usercopy).
    ///
    /// Renamed from `offset` to `wrapping_offset` to clearly
    /// communicate the wrapping semantics. The old name `offset` is retained
    /// as a deprecated alias to avoid breaking existing callers.
    #[inline]
    pub const fn wrapping_offset(self, offset: usize) -> Self {
        Self(self.0.wrapping_add(offset))
    }

    /// Deprecated: use `wrapping_offset` (wrapping) or `checked_offset` (safe).
    #[deprecated(note = "R103-L1: use checked_offset() or wrapping_offset() instead")]
    #[inline]
    pub const fn offset(self, offset: usize) -> Self {
        self.wrapping_offset(offset)
    }
}

impl core::fmt::LowerHex for UserAddr {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::LowerHex::fmt(&self.0, f)
    }
}

/// Copy from user space to a kernel buffer using a provenance-safe `UserAddr`.
///
/// This is the recommended API for new code. It delegates to `copy_from_user_safe`
/// internally, converting the `UserAddr` to a raw pointer only at the FFI boundary.
#[inline]
pub fn copy_from_user_addr(dst: &mut [u8], src: UserAddr) -> Result<(), ()> {
    copy_from_user_safe(dst, src.as_const_ptr())
}

/// Copy from a kernel buffer to user space using a provenance-safe `UserAddr`.
///
/// This is the recommended API for new code. It delegates to `copy_to_user_safe`
/// internally, converting the `UserAddr` to a raw pointer only at the FFI boundary.
#[inline]
pub fn copy_to_user_addr(dst: UserAddr, src: &[u8]) -> Result<(), ()> {
    copy_to_user_safe(dst.as_mut_ptr(), src)
}

/// fault-tolerant, atomic-width futex-word read.
///
/// The aligned x86 dword load is a single-copy atomic observation. This helper
/// performs no page-table lookup and takes no blocking lock, so callers may use
/// it while holding a futex wait-queue lock with interrupts already disabled.
pub fn read_user_u32_atomic(src: UserAddr) -> Result<u32, ()> {
    read_user_u32_atomic_inner(src, false)
}

/// PI parity (review D2-1): [`read_user_u32_atomic`] whose fault is
/// never resolved (Linux `pagefault_disable` around `get_futex_value_locked`).
/// A futex holding its bucket lock, or `FUTEX_TABLE`, must not run the
/// copy-on-write or demand-fault paths (PT_LOCK, frame allocation, TLB
/// shootdown waits). Any fault returns `Err(())`; the caller drops its futex
/// locks, faults the page in with [`read_user_u32_atomic`] or
/// [`compare_exchange_user_u32`], and retries.
pub fn read_user_u32_atomic_nofault(src: UserAddr) -> Result<u32, ()> {
    read_user_u32_atomic_inner(src, true)
}

/// Read the executing CPU's retry metadata only outside SMAP and usercopy
/// scopes with interrupts enabled. Consume it before the next blocking call.
#[inline]
fn fault_in_usercopy_slot(pid: usize) -> Option<&'static UserCopyState> {
    let slot = percpu_usercopy_slot(current_cpu_id());
    if pid == 0
        || (!slot.oom_reclaim_needed.load(Ordering::Acquire)
            && !slot.stack_grow_needed.load(Ordering::Acquire)
            && !crate::swap::has_active_swap()
            && !mm::thp::has_thp_collapse_wp_started()
            && !crate::elf_loader::has_active_demand_elf()
            && !crate::process::has_active_demand_file())
    {
        return None;
    }
    if slot.active.load(Ordering::Relaxed) || slot.smap_depth.load(Ordering::Relaxed) != 0 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        x86_64::instructions::interrupts::are_enabled().then_some(slot)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        None
    }
}

/// Record that the active Ring-0 usercopy fault on this CPU hit physical buddy
/// exhaustion so the outer slow path (outside `UserCopyScope`, with `IF=1`) can
/// run synchronous direct reclaim and retry the copy.
#[inline]
pub fn mark_usercopy_needs_reclaim() {
    let slot = percpu_usercopy_slot(current_cpu_id());
    if slot.active.load(Ordering::Acquire) {
        slot.oom_reclaim_needed.store(true, Ordering::Release);
    }
}

#[inline]
fn mark_usercopy_needs_stack_grow() {
    let slot = percpu_usercopy_slot(current_cpu_id());
    if slot.active.load(Ordering::Acquire) {
        slot.stack_grow_needed.store(true, Ordering::Release);
    }
}

#[inline]
fn stack_floor_within_rlimit(stack_top: usize, floor: usize, rlim_cur: u64) -> bool {
    floor >= crate::elf_loader::stack_grow_floor_from(stack_top, rlim_cur)
}

#[inline]
fn try_grow_lazy_stack_range_task_ctx(
    pid: usize,
    base: usize,
    len: usize,
    fault_va: usize,
) -> usize {
    if len == 0 || !cpu_local::current_cpu_is_preemptible_task_context() {
        return 0;
    }
    let (_, usable, eager, _) = crate::elf_loader::user_stack_layout();
    let target_va = if fault_va != 0 {
        if !(usable..eager).contains(&fault_va) {
            return 0;
        }
        fault_va
    } else {
        if !(usable..eager).contains(&base) {
            return 0;
        }
        base
    };
    let floor = target_va & !0xfff;
    #[cfg(target_os = "none")]
    if crate::process::PROCESS_TABLE.writer_held_by_current_cpu() {
        return 0;
    }
    let Some(process) = crate::process::get_process(pid) else {
        return 0;
    };
    #[cfg(target_os = "none")]
    if process.held_by_current_cpu()
        || process
            .try_lock()
            .is_some_and(|p| p.mm.held_by_current_cpu())
    {
        return 0;
    }
    match crate::syscall::try_grow_user_stack(&process, floor) {
        Ok(()) => 1,
        Err(crate::syscall::SyscallError::EAGAIN) => {
            crate::scheduler_hook::force_reschedule();
            1
        }
        Err(crate::syscall::SyscallError::ENOMEM) => {
            let within_rlimit = {
                let p = process.lock();
                let rlim = p.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur;
                let stack_top = p.mm.lock().stack_top;
                stack_floor_within_rlimit(stack_top, floor, rlim)
            };
            usize::from(within_rlimit && crate::fork::reclaim_for_page_fault())
        }
        Err(crate::syscall::SyscallError::EINVAL) => {
            usize::from(process.lock().mm.lock().stack_floor_committed <= floor)
        }
        Err(_) => 0,
    }
}

#[inline]
fn try_fault_in_user_range(pid: usize, base: usize, len: usize, is_write: bool) -> usize {
    try_fault_in_user_range_with_fault_va(pid, base, len, 0, is_write)
}

#[inline]
fn try_fault_in_user_range_with_fault_va(
    pid: usize,
    base: usize,
    len: usize,
    fault_va: usize,
    is_write: bool,
) -> usize {
    let slot = percpu_usercopy_slot(current_cpu_id());
    if slot.oom_reclaim_needed.swap(false, Ordering::AcqRel)
        && crate::fork::reclaim_for_page_fault()
    {
        return 1;
    }
    if slot.stack_grow_needed.swap(false, Ordering::AcqRel) {
        let grown = try_grow_lazy_stack_range_task_ctx(pid, base, len, fault_va);
        if grown > 0 {
            return grown;
        }
    }
    let mut count = 0usize;
    if crate::swap::has_active_swap() || mm::thp::has_thp_collapse_wp_started() {
        count = count.saturating_add(crate::swap::try_swap_in_user_range_for_pid_access(
            pid, base, len, is_write,
        ));
    }
    if count == 0
        && (crate::elf_loader::has_active_demand_elf() || crate::process::has_active_demand_file())
    {
        count = count.saturating_add(crate::fork::try_fault_in_elf_demand_range_for_pid(
            pid, base, len, is_write,
        ));
    }
    count
}

/// Pure fallback helper for [`try_fault_in_user_range_with_last_fault`]:
/// tries the whole range first and, if a racing sibling resolved it before the
/// scan (or the fault landed on a specific page), falls back to the saved
/// page-aligned `fault_va` when it lies in valid user VA space.
#[inline]
fn resolve_user_range_with_last_fault(
    base: usize,
    len: usize,
    fault_va: usize,
    mut fault_range: impl FnMut(usize, usize) -> usize,
) -> usize {
    let swapped = fault_range(base, len);
    if swapped > 0 {
        return swapped;
    }
    if fault_va >= MMAP_MIN_ADDR && fault_va < USER_SPACE_TOP {
        return fault_range(fault_va & !0xfff, 4096);
    }
    0
}

#[inline]
fn try_fault_in_user_range_with_last_fault(
    pid: usize,
    base: usize,
    len: usize,
    is_write: bool,
) -> usize {
    let Some(slot) = fault_in_usercopy_slot(pid) else {
        return 0;
    };
    // Consume per-CPU fault metadata BEFORE any blocking call (`usercopy.rs:1722`)
    // so migration or another usercopy cannot overwrite it if a sibling resolved
    // the faulting page before our range scan.
    let fault_va = slot.last_fault_addr.swap(0, Ordering::Relaxed);
    let swapped = resolve_user_range_with_last_fault(base, len, fault_va, |scan_base, scan_len| {
        if crate::cgroup::has_deferred_nonblocking_io_throttle() {
            return 0;
        }
        try_fault_in_user_range_with_fault_va(pid, scan_base, scan_len, fault_va, is_write)
    });
    if swapped == 0 && crate::cgroup::has_deferred_nonblocking_io_throttle() {
        let target_base = if fault_va >= MMAP_MIN_ADDR && fault_va < USER_SPACE_TOP {
            fault_va & !0xfff
        } else {
            base
        };
        let target_len = if fault_va >= MMAP_MIN_ADDR && fault_va < USER_SPACE_TOP {
            4096
        } else {
            len
        };
        crate::cgroup::note_nonblocking_io_throttle_user_range(target_base, target_len, is_write);
    }
    swapped
}

/// Fault in a user virtual address range OUTSIDE OFD/filesystem locks (used
/// when a nested demand-paged file fault deferred `io.max` throttling under an
/// OFD position guard). When `target` is `Some((target_pid, target_gen, exec_gen))`
/// (e.g. an `io-wq` worker copying into its owner's address space), delegates
/// directly to generation- and `mm_exec_gen`-pinned
/// `try_fault_in_elf_demand_range_checked` so an intervening `exec` or PID
/// replacement can never fault a different address space. Returns
/// `Ok(pages_faulted)` or `Err(EINTR)` on fatal signal interruption.
pub fn prefault_user_range_blocking_for_target(
    target: Option<(usize, u64, u64)>,
    base: usize,
    len: usize,
    is_write: bool,
) -> Result<usize, crate::syscall::SyscallError> {
    let caller_pid = crate::process::current_pid();
    let n = match target {
        Some((tpid, tgen, texec_gen)) => crate::fork::try_fault_in_elf_demand_range_checked(
            tpid, tgen, texec_gen, base, len, is_write,
        ),
        None => match caller_pid {
            Some(pid) => try_fault_in_user_range(pid, base, len, is_write),
            None => return Ok(0),
        },
    };
    if n == 0 {
        if let Some(cpid) = caller_pid {
            if crate::process::wait_should_abort(cpid) || crate::signal::has_pending_sigkill(cpid) {
                return Err(crate::syscall::SyscallError::EINTR);
            }
        }
    }
    Ok(n)
}

/// Fault in the current task's user virtual address range OUTSIDE OFD/filesystem locks.
pub fn prefault_user_range_blocking(
    base: usize,
    len: usize,
    is_write: bool,
) -> Result<usize, crate::syscall::SyscallError> {
    prefault_user_range_blocking_for_target(None, base, len, is_write)
}

#[inline]
fn retry_last_usercopy_fault(pid: usize, is_write: bool) -> bool {
    let Some(slot) = fault_in_usercopy_slot(pid) else {
        return false;
    };
    if slot.oom_reclaim_needed.swap(false, Ordering::AcqRel) {
        let _ = slot.last_fault_addr.swap(0, Ordering::Relaxed);
        return crate::fork::reclaim_for_page_fault();
    }
    let fault_va = slot.last_fault_addr.swap(0, Ordering::Relaxed);
    if fault_va < MMAP_MIN_ADDR || fault_va >= USER_SPACE_TOP {
        return false;
    }
    try_fault_in_user_range(pid, fault_va & !0xfff, 4096, is_write) > 0
}

fn read_user_u32_atomic_inner(src: UserAddr, nofault: bool) -> Result<u32, ()> {
    let addr = src.as_usize();
    if addr & (core::mem::align_of::<u32>() - 1) != 0
        || !validate_user_range(addr, core::mem::size_of::<u32>())
    {
        return Err(());
    }

    let attempt = || -> Result<u32, ()> {
        let _scope =
            UserCopyScope::enter_fast(addr, core::mem::size_of::<u32>(), nofault).ok_or(())?;
        let mut value = 0u32;
        let status =
            unsafe { __zero_os_usercopy_get_u32(&mut value, src.as_const_ptr().cast::<u32>()) };
        if status == 0 {
            Ok(value)
        } else {
            Err(())
        }
    };
    if let Ok(v) = attempt() {
        return Ok(v);
    }
    if !nofault {
        let pid = current_pid_raw();
        if fault_in_usercopy_slot(pid).is_some()
            && try_fault_in_user_range(pid, addr, core::mem::size_of::<u32>(), false) > 0
        {
            return attempt();
        }
    }
    Err(())
}

/// fault-tolerant, atomic-width robust-list pointer read.
///
/// Robust-list pointers and the futex offset are 64-bit fields on x86_64.  A
/// single aligned load is required here for the same reason as the u32 futex
/// helper above: two narrower loads could observe a value that userspace never
/// published.  Mapping faults are converted to `Err(())` by the exception
/// table, so callers can abort the complete walk without risking a kernel fault.
pub fn read_user_u64_atomic(src: UserAddr) -> Result<u64, ()> {
    let addr = src.as_usize();
    if addr & (core::mem::align_of::<u64>() - 1) != 0
        || !validate_user_range(addr, core::mem::size_of::<u64>())
    {
        return Err(());
    }

    let attempt = || -> Result<u64, ()> {
        let _scope =
            UserCopyScope::enter_fast(addr, core::mem::size_of::<u64>(), false).ok_or(())?;
        let mut value = 0u64;
        let status =
            unsafe { __zero_os_usercopy_get_u64(&mut value, src.as_const_ptr().cast::<u64>()) };
        if status == 0 {
            Ok(value)
        } else {
            Err(())
        }
    };
    if let Ok(v) = attempt() {
        return Ok(v);
    }
    let pid = current_pid_raw();
    if fault_in_usercopy_slot(pid).is_some()
        && try_fault_in_user_range(pid, addr, core::mem::size_of::<u64>(), false) > 0
    {
        return attempt();
    }
    Err(())
}

/// fault-tolerant atomic compare-and-exchange of a user futex word.
///
/// `Ok(true)` means the word was replaced, `Ok(false)` means another thread
/// changed it before the exchange, and `Err(())` means the address faulted or
/// failed the range/alignment checks.  Callers must bound retries on `false` and
/// abort their walk on `Err(())`.
pub fn compare_exchange_user_u32(dst: UserAddr, expected: u32, desired: u32) -> Result<bool, ()> {
    compare_exchange_user_u32_inner(dst, expected, desired, false)
}

/// PI parity (review D2-1): [`compare_exchange_user_u32`] whose fault
/// (a copy-on-write word, a page not present) is never resolved, for use under
/// a futex lock (Linux `cmpxchg_futex_value_locked`). `Err(())` on any fault;
/// see [`read_user_u32_atomic_nofault`].
pub fn compare_exchange_user_u32_nofault(
    dst: UserAddr,
    expected: u32,
    desired: u32,
) -> Result<bool, ()> {
    compare_exchange_user_u32_inner(dst, expected, desired, true)
}

fn compare_exchange_user_u32_inner(
    dst: UserAddr,
    expected: u32,
    desired: u32,
    nofault: bool,
) -> Result<bool, ()> {
    let addr = dst.as_usize();
    if addr & (core::mem::align_of::<u32>() - 1) != 0
        || !validate_user_range(addr, core::mem::size_of::<u32>())
    {
        return Err(());
    }

    let attempt = || -> Result<bool, ()> {
        let _scope = UserCopyScope::enter_irq_disabled(addr, core::mem::size_of::<u32>(), nofault)
            .ok_or(())?;
        let observed = unsafe {
            __zero_os_usercopy_cmpxchg_u32(dst.as_mut_ptr().cast::<u32>(), expected, desired)
        };
        if observed & 0x1_0000_0000 != 0 {
            Err(())
        } else {
            Ok(observed as u32 == expected)
        }
    };
    if let Ok(v) = attempt() {
        return Ok(v);
    }
    if !nofault {
        let pid = current_pid_raw();
        if fault_in_usercopy_slot(pid).is_some()
            && try_fault_in_user_range(pid, addr, core::mem::size_of::<u32>(), true) > 0
        {
            return attempt();
        }
    }
    Err(())
}

/// Publish an aligned user word with one x86 store. A sibling can update the
/// word concurrently without changing the width or success of this store.
/// Copy-on-write and demand faults take the ordinary usercopy fault path.
pub fn write_user_u32_atomic(dst: UserAddr, value: u32) -> Result<(), ()> {
    let addr = dst.as_usize();
    let len = size_of::<u32>();
    if !validate_user_range_aligned(addr, len, align_of::<u32>()) {
        return Err(());
    }

    let attempt = || -> Result<(), ()> {
        let _scope = UserCopyScope::enter_fast(addr, len, false).ok_or(())?;
        // SAFETY: the aligned word fits in one validated user page. The assembly
        // store has an exception-table fixup for a mapping that changes or faults.
        let status = unsafe { __zero_os_usercopy_put_u32(dst.as_mut_ptr().cast(), value) };
        if status == 0 {
            Ok(())
        } else {
            Err(())
        }
    };
    if attempt().is_ok() {
        return Ok(());
    }
    let pid = current_pid_raw();
    if fault_in_usercopy_slot(pid).is_some() && try_fault_in_user_range(pid, addr, len, true) > 0 {
        return attempt();
    }
    Err(())
}

#[inline]
fn in_lazy_stack_window(addr: usize) -> bool {
    let (_, usable, eager, _) = crate::elf_loader::user_stack_layout();
    (usable..eager).contains(&addr)
}

/// Called only for an unmatched, non-present supervisor data fault with
/// an exception-table fixup. The interrupted code can hold locks, so use
/// the try-only grower and never wait indefinitely for a reservation here.
/// A successful prefix is progress. IRET retries the actual access (and
/// may fault again if the target was more than one batch below the floor).
pub fn try_grow_usercopy_stack(pid: usize, addr: usize) -> bool {
    use crate::syscall::DemandStackGrowOutcome;
    if !in_lazy_stack_window(addr) || !try_handle_usercopy_fault(addr) {
        return false;
    }
    let mut saw_retry = false;
    for _ in 0..8 {
        match crate::syscall::try_demand_grow_user_stack_outcome(pid, addr) {
            DemandStackGrowOutcome::Handled => return true,
            DemandStackGrowOutcome::Retry => {
                saw_retry = true;
                mm::tlb_shootdown::drain_from_fault();
            }
            DemandStackGrowOutcome::NeedsReclaim => {
                saw_retry = false;
                mark_usercopy_needs_reclaim();
                break;
            }
            DemandStackGrowOutcome::Fatal(_) => {
                saw_retry = false;
                break;
            }
        }
    }
    if saw_retry {
        mark_usercopy_needs_stack_grow();
    }
    false
}

/// Keep resident stack pages on the single-probe fast path. For a missing
/// page, grow outside the SMAP scope, then check the translation again.
/// A failed grow may mean a sibling already grew it, or a present PTE
/// needs COW or swap handling. Only the ordinary access decides success.
fn fault_in_user_page_with(
    page: usize,
    mut probe: impl FnMut(bool) -> Result<(), ()>,
    grow: impl FnOnce(usize),
) -> Result<(), ()> {
    if in_lazy_stack_window(page) && cpu_local::current_cpu_is_preemptible_task_context() {
        if probe(true).is_ok() {
            return Ok(());
        }
        grow(page);
    }
    probe(false)
}

/// Make the user page holding `addr` present for a later read or,
/// with `write`, write access, without changing its contents.
///
/// One guarded access to the page's first word goes through the ordinary #PF
/// path, which demand-installs a shared-anonymous page or breaks copy-on-write
/// exactly as it would for the caller's own copy; a fault it cannot resolve
/// returns `Err(())` through the exception table. A write uses
/// `lock cmpxchg` of 0 with 0 (as `fault_in_word` in the futex code does): it
/// needs write permission like any store, stores back the value it read, and is
/// atomic against concurrent user writers. The word is in the same page as
/// `addr`, so the same mapping and permissions govern it.
///
/// The caller must hold no lock that fault resolution takes (`PROCESS_TABLE`,
/// the current PCB, `MmState`, a shared region's slots, `PT_LOCK`, the buddy
/// allocator, a cgroup charge): a contended resolution is retried until it
/// succeeds, so a lock held on this CPU would never be released.
pub fn fault_in_user_page(addr: UserAddr, write: bool) -> Result<(), ()> {
    debug_assert_ne!(mm::pt_lock_owner_cpu(), Some(current_cpu_id()));
    let page = UserAddr::new(addr.as_usize() & !0xfff);
    fault_in_user_page_with(
        page.as_usize(),
        |nofault| {
            if write {
                compare_exchange_user_u32_inner(page, 0, 0, nofault).map(|_| ())
            } else {
                read_user_u32_atomic_inner(page, nofault).map(|_| ())
            }
        },
        |floor| {
            if let Some(process) =
                crate::process::current_pid().and_then(crate::process::get_process)
            {
                let _ = crate::syscall::try_grow_user_stack(&process, floor);
            }
        },
    )
}

/// Fault-tolerant copy from user space to kernel buffer
///
/// This function handles page faults gracefully by returning EFAULT
/// instead of panicking. It copies one byte at a time to ensure
/// we can detect faults at any point.
///
/// # R65-10 FIX: Chunked Copy
///
/// For large buffers, copy in USERCOPY_CHUNK_SIZE chunks and briefly
/// re-enable interrupts between chunks. This prevents timer starvation
/// and scheduler delays during large copies.
///
/// # H-26 FIX: Exception Table EFAULT
///
/// Uses exception-safe assembly helpers that return error on fault instead
/// of terminating the process. The page fault handler rewrites RIP to the
/// fixup label when a fault occurs in the helper.
///
/// # Arguments
/// * `dst` - Destination kernel buffer
/// * `src` - Source user space pointer
///
/// # Returns
/// * `Ok(())` - Copy succeeded
/// * `Err(())` - Page fault occurred (EFAULT)
///
/// # Safety
/// The caller must ensure `dst` is a valid kernel buffer.
pub fn copy_from_user_safe(dst: &mut [u8], src: *const u8) -> Result<(), ()> {
    let cpu_id = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(current_cpu_id);
    let pid = crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0);
    copy_from_user_safe_on_cpu(cpu_id, pid, dst, src)
}

/// Variant of [`copy_from_user_safe`] with a pre-resolved PID. The CPU hint
/// is retained for compatibility and never selects per-CPU state.
#[inline]
pub fn copy_from_user_safe_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    dst: &mut [u8],
    src: *const u8,
) -> Result<(), ()> {
    if copy_from_user_safe_once(pid, dst, src).is_ok() {
        return Ok(());
    }
    if fault_in_usercopy_slot(pid).is_some() {
        let mut swapped_total = 0usize;
        while swapped_total < 1024 {
            let swapped =
                try_fault_in_user_range_with_last_fault(pid, src as usize, dst.len(), false);
            if swapped == 0 {
                break;
            }
            swapped_total += swapped;
            if copy_from_user_safe_once(pid, dst, src).is_ok() {
                return Ok(());
            }
        }
    }
    Err(())
}

#[inline]
fn copy_from_user_safe_once(pid: usize, dst: &mut [u8], src: *const u8) -> Result<(), ()> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }

    // Validate user pointer range
    let src_base = src as usize;
    if !validate_user_range(src_base, len) {
        return Err(());
    }

    // Zero-CLI fast paths for small copies (<= 512 bytes), avoiding
    // `pushfq`/`cli`/`sti`, `CpuLocal` indirection, and `rep movsb` startup.
    if len <= USERCOPY_SMALL_FAST_MAX {
        let _scope = UserCopyScope::enter_fast_for_pid(Some(pid), src_base, len, false).ok_or(())?;
        match len {
            1 => {
                if unsafe { call_get_u8(dst.as_mut_ptr(), src_base as *const u8) } != 0 {
                    return Err(());
                }
            }
            4 => {
                let mut val = 0u32;
                if unsafe { call_get_u32(&mut val, src_base as *const u32) } != 0 {
                    return Err(());
                }
                dst.copy_from_slice(&val.to_ne_bytes());
            }
            8 => {
                let mut val = 0u64;
                if unsafe { call_get_u64(&mut val, src_base as *const u64) } != 0 {
                    return Err(());
                }
                dst.copy_from_slice(&val.to_ne_bytes());
            }
            16 => {
                let mut lo = 0u64;
                let mut hi = 0u64;
                if unsafe { call_get_u64(&mut lo, src_base as *const u64) } != 0 {
                    return Err(());
                }
                if unsafe { call_get_u64(&mut hi, src_base.wrapping_add(8) as *const u64) } != 0 {
                    return Err(());
                }
                dst[0..8].copy_from_slice(&lo.to_ne_bytes());
                dst[8..16].copy_from_slice(&hi.to_ne_bytes());
            }
            _ => {
                if unsafe { call_copy_small(dst.as_mut_ptr(), src_base as *const u8, len) } != 0 {
                    return Err(());
                }
            }
        }
        return Ok(());
    }

    let dst_ptr = dst.as_mut_ptr();

    // Copy in chunks to allow interrupt servicing.
    // Issue #109 §4.2: Each 4 KiB chunk uses hardware-accelerated `rep movsb`
    // with exact `.ex_table` fault recovery and O(1) non-boot-CR3 verification.
    let mut offset = 0usize;
    while offset < len {
        let chunk_end = (offset + USERCOPY_CHUNK_SIZE).min(len);
        let chunk_len = chunk_end - offset;
        let user_chunk_start = src_base.wrapping_add(offset);

        let _scope =
            UserCopyScope::enter_fast_for_pid(Some(pid), user_chunk_start, chunk_len, false)
                .ok_or(())?;

        // SAFETY: user range validated in [MMAP_MIN_ADDR, USER_SPACE_TOP);
        // dst is a disjoint kernel slice; `.ex_table` recovers any user #PF.
        let remaining = unsafe {
            __zero_os_usercopy_copy_bytes(
                dst_ptr.add(offset),
                user_chunk_start as *const u8,
                chunk_len,
            )
        };
        if remaining != 0 {
            return Err(());
        }

        offset = chunk_end;
    }

    Ok(())
}

/// Fault-tolerant copy from user space into an uninitialized kernel byte slice.
///
/// Identical safety and exception-table recovery to [`copy_from_user_safe`],
/// avoiding redundant pre-zeroing of stack write-staging buffers (`write`,
/// `pwrite64`, `writev`, `pwritev`). On `Ok(())`, every byte in `dst` has been
/// written from user memory.
pub fn copy_from_user_uninit(
    dst: &mut [core::mem::MaybeUninit<u8>],
    src: *const u8,
) -> Result<(), ()> {
    let cpu_id = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(current_cpu_id);
    let pid = crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0);
    copy_from_user_uninit_on_cpu(cpu_id, pid, dst, src)
}

/// Variant of [`copy_from_user_uninit`] with a pre-resolved PID. The CPU hint
/// is retained for compatibility and never selects per-CPU state.
#[inline]
pub fn copy_from_user_uninit_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
    src: *const u8,
) -> Result<(), ()> {
    if copy_from_user_uninit_once(pid, dst, src).is_ok() {
        return Ok(());
    }
    if fault_in_usercopy_slot(pid).is_some() {
        let mut swapped_total = 0usize;
        while swapped_total < 1024 {
            let swapped =
                try_fault_in_user_range_with_last_fault(pid, src as usize, dst.len(), false);
            if swapped == 0 {
                break;
            }
            swapped_total += swapped;
            if copy_from_user_uninit_once(pid, dst, src).is_ok() {
                return Ok(());
            }
        }
    }
    Err(())
}

#[inline]
fn copy_from_user_uninit_once(
    pid: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
    src: *const u8,
) -> Result<(), ()> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }

    let src_base = src as usize;
    if !validate_user_range(src_base, len) {
        return Err(());
    }

    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    if len <= USERCOPY_SMALL_FAST_MAX {
        let _scope = UserCopyScope::enter_fast_for_pid(Some(pid), src_base, len, false).ok_or(())?;
        match len {
            1 => {
                if unsafe { __zero_os_usercopy_get_u8(dst_ptr, src_base as *const u8) } != 0 {
                    return Err(());
                }
            }
            4 => {
                let mut val = 0u32;
                if unsafe { __zero_os_usercopy_get_u32(&mut val, src_base as *const u32) } != 0 {
                    return Err(());
                }
                // lint-repr-c-copy: allow (4-byte u32 to_ne_bytes copy, zero padding)
                unsafe {
                    core::ptr::copy_nonoverlapping(val.to_ne_bytes().as_ptr(), dst_ptr, 4);
                }
            }
            8 => {
                let mut val = 0u64;
                if unsafe { __zero_os_usercopy_get_u64(&mut val, src_base as *const u64) } != 0 {
                    return Err(());
                }
                // lint-repr-c-copy: allow (8-byte u64 to_ne_bytes copy, zero padding)
                unsafe {
                    core::ptr::copy_nonoverlapping(val.to_ne_bytes().as_ptr(), dst_ptr, 8);
                }
            }
            _ => {
                if unsafe { __zero_os_usercopy_copy_small(dst_ptr, src_base as *const u8, len) }
                    != 0
                {
                    return Err(());
                }
            }
        }
        return Ok(());
    }

    let mut offset = 0usize;
    while offset < len {
        let chunk_end = (offset + USERCOPY_CHUNK_SIZE).min(len);
        let chunk_len = chunk_end - offset;
        let user_chunk_start = src_base.wrapping_add(offset);

        let _scope =
            UserCopyScope::enter_fast_for_pid(Some(pid), user_chunk_start, chunk_len, false)
                .ok_or(())?;

        // SAFETY: user range validated in [MMAP_MIN_ADDR, USER_SPACE_TOP);
        // dst is a disjoint kernel buffer; `.ex_table` recovers any user #PF.
        let remaining = unsafe {
            __zero_os_usercopy_copy_bytes(
                dst_ptr.add(offset),
                user_chunk_start as *const u8,
                chunk_len,
            )
        };
        if remaining != 0 {
            return Err(());
        }

        offset = chunk_end;
    }

    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmptyPathFastFault {
    Read,
    Write,
    InvalidRange,
}

/// Pure retry state machine for [`check_empty_path_and_copy_to_user_on_cpu`].
///
/// Retries `path[0]` read faults before any write happens; once `path[0] == 0`
/// is observed and destination copying begins, retries ONLY `copy_dst_only` so
/// a partial write overlapping `path` can never flip the result to `Ok(false)`.
#[inline]
fn drive_empty_path_copy_retries(
    len: usize,
    mut attempt_fused: impl FnMut() -> Result<bool, EmptyPathFastFault>,
    mut copy_dst_only: impl FnMut() -> Result<(), ()>,
    mut retry_fault: impl FnMut(bool) -> bool,
) -> Result<bool, ()> {
    let mut err = match attempt_fused() {
        Ok(v) => return Ok(v),
        Err(EmptyPathFastFault::InvalidRange) => return Err(()),
        Err(e) => e,
    };
    // Retry reading `path[0]` before any destination write occurs.
    if matches!(err, EmptyPathFastFault::Read) {
        for _ in 0..2 {
            if !retry_fault(false) {
                return Err(());
            }
            match attempt_fused() {
                Ok(v) => return Ok(v),
                Err(EmptyPathFastFault::InvalidRange) => return Err(()),
                Err(EmptyPathFastFault::Read) => {}
                Err(EmptyPathFastFault::Write) => {
                    err = EmptyPathFastFault::Write;
                    break;
                }
            }
        }
    }
    if !matches!(err, EmptyPathFastFault::Write) {
        return Err(());
    }
    // Once `path[0] == 0` has been observed and destination copying began,
    // preserve that decision and retry ONLY the destination copy so a partial
    // write overlapping `path` can never flip the result to `Ok(false)`.
    let max_write_retries = (len / 4096).saturating_add(4).min(64);
    for _ in 0..max_write_retries {
        if !retry_fault(true) {
            break;
        }
        if copy_dst_only().is_ok() {
            return Ok(true);
        }
    }
    Err(())
}

/// Verify that `path[0] == 0` and copy `src` (`<= 256` bytes) to `dst` under ONE
/// single `UserCopyScope` (`1× STAC` + `1× CLAC`) on the resident fast path, used
/// by `newfstatat(AT_EMPTY_PATH)` (musl `fstat()`).
///
/// On a user page fault (e.g., unfaulted demand-zero ELF BSS or swapped-out page),
/// exits `UserCopyScope`, faults in the missing page outside SMAP with `IF=1`, and
/// retries (retaining the `path[0] == 0` decision once destination writes start).
///
/// Returns:
/// - `Ok(true)` if `path[0] == 0` and `src` was copied to `dst`
/// - `Ok(false)` if `path[0] != 0` (`dst` untouched; caller falls back to path lookup)
/// - `Err(())` on invalid address range or unrecoverable user page fault (`EFAULT`)
#[inline]
pub fn check_empty_path_and_copy_to_user_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    path: *const u8,
    dst: *mut u8,
    src: &[u8],
) -> Result<bool, ()> {
    let path_addr = path as usize;
    if !validate_user_range(path_addr, 1) {
        return Err(());
    }
    let dst_base = dst as usize;
    let len = src.len();
    let copy_dst_only = || -> Result<(), ()> {
        if len == 0 {
            return Ok(());
        }
        let _scope = UserCopyScope::enter_fast_for_pid(Some(pid), dst_base, len, false).ok_or(())?;
        if len <= USERCOPY_SMALL_FAST_MAX {
            if unsafe { __zero_os_usercopy_copy_small(dst_base as *mut u8, src.as_ptr(), len) } != 0
            {
                return Err(());
            }
        } else {
            let remaining =
                unsafe { __zero_os_usercopy_copy_bytes(dst_base as *mut u8, src.as_ptr(), len) };
            if remaining != 0 {
                return Err(());
            }
        }
        Ok(())
    };
    let attempt_fused = || -> Result<bool, EmptyPathFastFault> {
        let scope = UserCopyScope::enter_fast_for_pid(Some(pid), path_addr, 1, false)
            .ok_or(EmptyPathFastFault::InvalidRange)?;
        let mut first = 0u8;
        if unsafe { call_get_u8(&mut first, path_addr as *const u8) } != 0 {
            return Err(EmptyPathFastFault::Read);
        }
        if first != 0 {
            return Ok(false);
        }
        if !validate_user_range(dst_base, len) {
            return Err(EmptyPathFastFault::InvalidRange);
        }
        if len > 0 {
            scope.set_range(dst_base, len);
            if len <= USERCOPY_SMALL_FAST_MAX {
                if unsafe { __zero_os_usercopy_copy_small(dst_base as *mut u8, src.as_ptr(), len) }
                    != 0
                {
                    return Err(EmptyPathFastFault::Write);
                }
            } else {
                let remaining = unsafe {
                    __zero_os_usercopy_copy_bytes(dst_base as *mut u8, src.as_ptr(), len)
                };
                if remaining != 0 {
                    return Err(EmptyPathFastFault::Write);
                }
            }
        }
        Ok(true)
    };
    drive_empty_path_copy_retries(len, attempt_fused, copy_dst_only, |is_write| {
        retry_last_usercopy_fault(pid, is_write)
    })
}

/// Fault-tolerant copy from kernel buffer to user space
///
/// # R65-10 FIX: Chunked Copy
///
/// For large buffers, copy in USERCOPY_CHUNK_SIZE chunks and briefly
/// re-enable interrupts between chunks. This prevents timer starvation
/// and scheduler delays during large copies.
///
/// # H-26 FIX: Exception Table EFAULT
///
/// Uses exception-safe assembly helpers that return error on fault instead
/// of terminating the process.
///
/// # Arguments
/// * `dst` - Destination user space pointer
/// * `src` - Source kernel buffer
///
/// # Returns
/// * `Ok(())` - Copy succeeded
/// * `Err(())` - Page fault occurred (EFAULT)
pub fn copy_to_user_safe(dst: *mut u8, src: &[u8]) -> Result<(), ()> {
    let cpu_id = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(current_cpu_id);
    let pid = crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0);
    copy_to_user_safe_on_cpu(cpu_id, pid, dst, src)
}

/// Variant of [`copy_to_user_safe`] with a pre-resolved PID. The CPU hint
/// is retained for compatibility and never selects per-CPU state.
#[inline]
pub fn copy_to_user_safe_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    dst: *mut u8,
    src: &[u8],
) -> Result<(), ()> {
    if copy_to_user_safe_once(pid, dst, src).is_ok() {
        return Ok(());
    }
    if fault_in_usercopy_slot(pid).is_some() {
        let mut swapped_total = 0usize;
        while swapped_total < 1024 {
            let swapped =
                try_fault_in_user_range_with_last_fault(pid, dst as usize, src.len(), true);
            if swapped == 0 {
                break;
            }
            swapped_total += swapped;
            if copy_to_user_safe_once(pid, dst, src).is_ok() {
                return Ok(());
            }
        }
    }
    Err(())
}

#[inline]
fn copy_to_user_safe_once(pid: usize, dst: *mut u8, src: &[u8]) -> Result<(), ()> {
    let len = src.len();
    if len == 0 {
        return Ok(());
    }

    // Validate user pointer range
    let dst_base = dst as usize;
    if !validate_user_range(dst_base, len) {
        return Err(());
    }

    #[cfg(feature = "syscall_test")]
    let force_irq_disabled = crate::fork::is_shared_fault_busy_usercopy_probe_armed()
        || crate::fork::shared_fault_test::is_remote_holder_target(dst_base, len);
    #[cfg(not(feature = "syscall_test"))]
    let force_irq_disabled = false;

    // Perf Phase 6/8: Zero-CLI fast paths for small copies (<= USERCOPY_SMALL_FAST_MAX),
    // avoiding `pushfq`/`cli`/`sti`, `CpuLocal` indirection, and `rep movsb` startup.
    if len <= USERCOPY_SMALL_FAST_MAX {
        let _scope = if force_irq_disabled {
            UserCopyScope::enter_irq_disabled(dst_base, len, false).ok_or(())?
        } else {
            UserCopyScope::enter_fast_for_pid(Some(pid), dst_base, len, false).ok_or(())?
        };
        match len {
            1 => {
                if unsafe { call_put_u8(dst_base as *mut u8, src[0]) } != 0 {
                    return Err(());
                }
            }
            4 => {
                let val = u32::from_ne_bytes([src[0], src[1], src[2], src[3]]);
                if unsafe { call_put_u32(dst_base as *mut u32, val) } != 0 {
                    return Err(());
                }
            }
            8 => {
                let val = u64::from_ne_bytes([
                    src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
                ]);
                if unsafe { call_put_u64(dst_base as *mut u64, val) } != 0 {
                    return Err(());
                }
            }
            16 => {
                let w0 = u64::from_ne_bytes([
                    src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
                ]);
                let w1 = u64::from_ne_bytes([
                    src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
                ]);
                if unsafe { call_put_u64x2(dst_base as *mut u64, w0, w1) } != 0 {
                    return Err(());
                }
            }
            24 => {
                let w0 = u64::from_ne_bytes([
                    src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
                ]);
                let w1 = u64::from_ne_bytes([
                    src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
                ]);
                let w2 = u64::from_ne_bytes([
                    src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
                ]);
                if unsafe { call_put_u64x3(dst_base as *mut u64, w0, w1, w2) } != 0 {
                    return Err(());
                }
            }
            32 => {
                let w0 = u64::from_ne_bytes([
                    src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
                ]);
                let w1 = u64::from_ne_bytes([
                    src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
                ]);
                let w2 = u64::from_ne_bytes([
                    src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
                ]);
                let w3 = u64::from_ne_bytes([
                    src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
                ]);
                if unsafe { call_put_u64x4(dst_base as *mut u64, w0, w1, w2, w3) } != 0 {
                    return Err(());
                }
            }
            _ => {
                if unsafe { __zero_os_usercopy_copy_small(dst_base as *mut u8, src.as_ptr(), len) }
                    != 0
                {
                    return Err(());
                }
            }
        }
        return Ok(());
    }

    let src_ptr = src.as_ptr();

    // Copy in chunks to allow interrupt servicing.
    // Issue #109 §4.2: Each 4 KiB chunk uses hardware-accelerated `rep movsb`
    // with CR0.WP=1 write protection, CoW/shared-anon #PF resume, and `.ex_table`
    // recovery on unmapped or non-COW read-only pages.
    let mut offset = 0usize;
    while offset < len {
        let chunk_end = (offset + USERCOPY_CHUNK_SIZE).min(len);
        let chunk_len = chunk_end - offset;
        let user_chunk_start = dst_base.wrapping_add(offset);

        let _scope = if force_irq_disabled {
            UserCopyScope::enter_irq_disabled(user_chunk_start, chunk_len, false).ok_or(())?
        } else {
            UserCopyScope::enter_fast_for_pid(Some(pid), user_chunk_start, chunk_len, false)
                .ok_or(())?
        };

        // SAFETY: user range validated in [MMAP_MIN_ADDR, USER_SPACE_TOP);
        // src is a disjoint kernel slice; `.ex_table` recovers any user #PF.
        let remaining = unsafe {
            __zero_os_usercopy_copy_bytes(
                user_chunk_start as *mut u8,
                src_ptr.add(offset),
                chunk_len,
            )
        };
        if remaining != 0 {
            return Err(());
        }

        offset = chunk_end;
    }

    Ok(())
}

/// Write two `u64` words directly to user space under one `UserCopyScope`
/// (`clock_gettime`, `clock_getres`, `gettimeofday`) with zero stack slice or
/// length-dispatch overhead.
#[inline(always)]
pub fn copy_to_user_u64x2_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    dst: *mut u8,
    w0: u64,
    w1: u64,
) -> Result<(), ()> {
    let dst_base = dst as usize;
    if !validate_user_range(dst_base, 16) {
        return Err(());
    }
    let attempt = || -> Result<(), ()> {
        let _scope = UserCopyScope::enter_fast_for_pid(Some(pid), dst_base, 16, false).ok_or(())?;
        if unsafe { call_put_u64x2(dst_base as *mut u64, w0, w1) } != 0 {
            return Err(());
        }
        Ok(())
    };
    if attempt().is_ok() {
        return Ok(());
    }
    for _ in 0..2 {
        if !retry_last_usercopy_fault(pid, true) {
            break;
        }
        if attempt().is_ok() {
            return Ok(());
        }
    }
    Err(())
}

/// Write three `u32` values to three user pointers under a single SMAP/IRQ
/// guard (used by `getresuid`/`getresgid` to avoid 3× `cli`/`stac`/`clac`/`sti`).
/// Updates the per-CPU usercopy range before each store so `#PF` fault
/// attribution stays exact for non-contiguous destination pointers.
#[inline]
pub fn copy_to_user_u32_triple_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    first_dst: *mut u32,
    first_val: u32,
    second_dst: *mut u32,
    second_val: u32,
    third_dst: *mut u32,
    third_val: u32,
) -> Result<(), ()> {
    let first_addr = first_dst as usize;
    let second_addr = second_dst as usize;
    let third_addr = third_dst as usize;
    if !validate_user_range(first_addr, 4)
        || !validate_user_range(second_addr, 4)
        || !validate_user_range(third_addr, 4)
    {
        return Err(());
    }
    let attempt = || -> Result<(), ()> {
        let scope = UserCopyScope::enter_fast_for_pid(Some(pid), first_addr, 4, false).ok_or(())?;
        if unsafe { call_put_u32(first_addr as *mut u32, first_val) } != 0 {
            return Err(());
        }
        scope.set_range(second_addr, 4);
        if unsafe { call_put_u32(second_addr as *mut u32, second_val) } != 0 {
            return Err(());
        }
        scope.set_range(third_addr, 4);
        if unsafe { call_put_u32(third_addr as *mut u32, third_val) } != 0 {
            return Err(());
        }
        Ok(())
    };
    if attempt().is_ok() {
        return Ok(());
    }
    for _ in 0..6 {
        if !retry_last_usercopy_fault(pid, true) {
            break;
        }
        if attempt().is_ok() {
            return Ok(());
        }
    }
    Err(())
}

/// Scatter-copy `src` across validated user `iovs` (`(base, len)`) under ONE
/// `UserCopyScope` (`1× STAC` + `1× CLAC`), updating per-CPU fault range per
/// segment for exact `#PF` attribution. Intended for `<= 4096` total bytes.
#[inline]
pub fn copy_to_user_iov_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    iovs: &[(usize, usize)],
    src: &[u8],
) -> Result<(), ()> {
    if copy_to_user_iov_once(pid, iovs, src).is_ok() {
        return Ok(());
    }
    for _ in 0..64 {
        if !retry_last_usercopy_fault(pid, true) {
            break;
        }
        if copy_to_user_iov_once(pid, iovs, src).is_ok() {
            return Ok(());
        }
    }
    Err(())
}

#[inline]
fn copy_to_user_iov_once(pid: usize, iovs: &[(usize, usize)], src: &[u8]) -> Result<(), ()> {
    let total = src.len();
    if total == 0 {
        return Ok(());
    }
    let mut coalesced = [(0usize, 0usize); 8];
    let mut c_len = 0usize;
    let mut rem_check = total;
    for &(base, len) in iovs {
        if rem_check == 0 {
            break;
        }
        if len == 0 {
            continue;
        }
        let take = len.min(rem_check);
        if !validate_user_range(base, take) {
            return Err(());
        }
        if c_len > 0 && coalesced[c_len - 1].0.wrapping_add(coalesced[c_len - 1].1) == base {
            coalesced[c_len - 1].1 += take;
        } else if c_len < coalesced.len() {
            coalesced[c_len] = (base, take);
            c_len += 1;
        } else {
            // Fallback for >8 segments: copy uncoalesced directly below.
            c_len = usize::MAX;
            break;
        }
        rem_check -= take;
    }
    if c_len == 0 {
        return Ok(());
    }
    if c_len != usize::MAX {
        let (first_base, first_len) = coalesced[0];
        let scope =
            UserCopyScope::enter_fast_for_pid(Some(pid), first_base, first_len, false).ok_or(())?;
        let mut off = 0usize;
        for (idx, &(base, take)) in coalesced[..c_len].iter().enumerate() {
            if idx != 0 {
                scope.set_range(base, take);
            }
            let seg = &src[off..off + take];
            if take <= USERCOPY_SMALL_FAST_MAX {
                if unsafe { call_copy_small(base as *mut u8, seg.as_ptr(), take) } != 0 {
                    return Err(());
                }
            } else if unsafe { call_copy_bytes(base as *mut u8, seg.as_ptr(), take) } != 0 {
                return Err(());
            }
            off += take;
        }
        return Ok(());
    }
    let mut first_nonempty: Option<(usize, usize)> = None;
    let mut rem_check = total;
    for &(base, len) in iovs {
        if rem_check == 0 {
            break;
        }
        if len == 0 {
            continue;
        }
        let take = len.min(rem_check);
        if !validate_user_range(base, take) {
            return Err(());
        }
        if first_nonempty.is_none() {
            first_nonempty = Some((base, take));
        }
        rem_check -= take;
    }
    let Some((first_base, first_len)) = first_nonempty else {
        return Ok(());
    };
    let scope =
        UserCopyScope::enter_fast_for_pid(Some(pid), first_base, first_len, false).ok_or(())?;
    let mut off = 0usize;
    let mut is_first = true;
    for &(base, len) in iovs {
        if off >= total {
            break;
        }
        if len == 0 {
            continue;
        }
        let take = len.min(total - off);
        if !is_first {
            scope.set_range(base, take);
        }
        is_first = false;
        let seg = &src[off..off + take];
        if take <= USERCOPY_SMALL_FAST_MAX {
            if unsafe { call_copy_small(base as *mut u8, seg.as_ptr(), take) } != 0 {
                return Err(());
            }
        } else if unsafe { call_copy_bytes(base as *mut u8, seg.as_ptr(), take) } != 0 {
            return Err(());
        }
        off += take;
    }
    Ok(())
}

/// Gather-copy validated user `iovs` (`(base, len)`) into uninitialized kernel
/// buffer `dst` under ONE `UserCopyScope` (`1× STAC` + `1× CLAC`), updating
/// per-CPU fault range per segment. Returns total bytes copied (`<= dst.len()`).
#[inline]
pub fn copy_from_user_iov_uninit_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
    iovs: &[(usize, usize)],
) -> Result<usize, ()> {
    if let Ok(n) = copy_from_user_iov_uninit_once(pid, dst, iovs) {
        return Ok(n);
    }
    for _ in 0..64 {
        if !retry_last_usercopy_fault(pid, false) {
            break;
        }
        if let Ok(n) = copy_from_user_iov_uninit_once(pid, dst, iovs) {
            return Ok(n);
        }
    }
    Err(())
}

#[inline]
fn copy_from_user_iov_uninit_once(
    pid: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
    iovs: &[(usize, usize)],
) -> Result<usize, ()> {
    let cap = dst.len();
    let mut first_nonempty: Option<(usize, usize)> = None;
    let mut total = 0usize;
    for &(base, len) in iovs {
        if len == 0 {
            continue;
        }
        let next = total.checked_add(len).ok_or(())?;
        if next > cap || !validate_user_range(base, len) {
            return Err(());
        }
        if first_nonempty.is_none() {
            first_nonempty = Some((base, len));
        }
        total = next;
    }
    let Some((first_base, first_len)) = first_nonempty else {
        return Ok(0);
    };
    let scope =
        UserCopyScope::enter_fast_for_pid(Some(pid), first_base, first_len, false).ok_or(())?;
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let mut off = 0usize;
    let mut is_first = true;
    for &(base, len) in iovs {
        if len == 0 {
            continue;
        }
        if !is_first {
            scope.set_range(base, len);
        }
        is_first = false;
        let out_ptr = unsafe { dst_ptr.add(off) };
        if len <= USERCOPY_SMALL_FAST_MAX {
            if unsafe { call_copy_small(out_ptr, base as *const u8, len) } != 0 {
                return Err(());
            }
        } else if unsafe { call_copy_bytes(out_ptr, base as *const u8, len) } != 0 {
            return Err(());
        }
        off += len;
    }
    Ok(off)
}

/// Copy multiple disjoint `(user_dst, kernel_src)` segments inside ONE `UserCopyScope`
/// (`cli; stac; ...; clac; sti`), eliminating redundant SMAP transitions for syscalls
/// returning both a payload buffer and metadata (`mq_timedreceive`, `getsockname`, `recvfrom`).
pub fn copy_to_user_segs_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    segs: &[(*mut u8, &[u8])],
) -> Result<(), ()> {
    if copy_to_user_segs_once(pid, segs).is_ok() {
        return Ok(());
    }
    for _ in 0..64 {
        if !retry_last_usercopy_fault(pid, true) {
            break;
        }
        if copy_to_user_segs_once(pid, segs).is_ok() {
            return Ok(());
        }
    }
    Err(())
}

fn copy_to_user_segs_once(pid: usize, segs: &[(*mut u8, &[u8])]) -> Result<(), ()> {
    let mut first_nonempty: Option<(usize, usize)> = None;
    for &(dst, src) in segs {
        if src.is_empty() {
            continue;
        }
        let addr = dst as usize;
        if !validate_user_range(addr, src.len()) {
            return Err(());
        }
        if first_nonempty.is_none() {
            first_nonempty = Some((addr, src.len()));
        }
    }
    let Some((first_addr, first_len)) = first_nonempty else {
        return Ok(());
    };
    let scope =
        UserCopyScope::enter_fast_for_pid(Some(pid), first_addr, first_len, false).ok_or(())?;
    let mut is_first = true;
    for &(dst, src) in segs {
        if src.is_empty() {
            continue;
        }
        let len = src.len();
        if !is_first {
            scope.set_range(dst as usize, len);
        }
        is_first = false;
        if len <= USERCOPY_SMALL_FAST_MAX {
            if unsafe { call_copy_small(dst, src.as_ptr(), len) } != 0 {
                return Err(());
            }
        } else if unsafe { call_copy_bytes(dst, src.as_ptr(), len) } != 0 {
            return Err(());
        }
    }
    Ok(())
}

/// Fused single-iovec copy-from-user (`iov_ptr` 16B header + `base[..len]` payload)
/// inside ONE `UserCopyScope` (`cli; stac; ...; clac; sti`), saving a full SMAP
/// window on single-segment `vmsplice` / `pwritev` calls (`<= dst.len()`).
/// Returns `Ok(Some(len))` on success, `Ok(None)` if `len > dst.len()`, or `Err(())` on fault.
pub fn copy_from_user_single_iov_uninit_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    iov_ptr: *const u8,
    dst: &mut [core::mem::MaybeUninit<u8>],
) -> Result<Option<usize>, ()> {
    if let Ok(v) = copy_from_user_single_iov_uninit_once(pid, iov_ptr, dst) {
        return Ok(v);
    }
    for _ in 0..64 {
        if !retry_last_usercopy_fault(pid, false) {
            break;
        }
        if let Ok(v) = copy_from_user_single_iov_uninit_once(pid, iov_ptr, dst) {
            return Ok(v);
        }
    }
    Err(())
}

fn copy_from_user_single_iov_uninit_once(
    pid: usize,
    iov_ptr: *const u8,
    dst: &mut [core::mem::MaybeUninit<u8>],
) -> Result<Option<usize>, ()> {
    let iov_addr = iov_ptr as usize;
    if !validate_user_range(iov_addr, 16) {
        return Err(());
    }
    let scope = UserCopyScope::enter_fast_for_pid(Some(pid), iov_addr, 16, false).ok_or(())?;
    let mut raw_iov = [0u8; 16];
    if unsafe { call_copy_small(raw_iov.as_mut_ptr(), iov_addr as *const u8, 16) } != 0 {
        return Err(());
    }
    let base = usize::from_ne_bytes(raw_iov[0..8].try_into().unwrap());
    let len = usize::from_ne_bytes(raw_iov[8..16].try_into().unwrap());
    if len == 0 {
        return Ok(Some(0));
    }
    if len > dst.len() {
        return Ok(None);
    }
    if !validate_user_range(base, len) {
        return Err(());
    }
    scope.set_range(base, len);
    let out_ptr = dst.as_mut_ptr().cast::<u8>();
    if len <= USERCOPY_SMALL_FAST_MAX {
        if unsafe { call_copy_small(out_ptr, base as *const u8, len) } != 0 {
            return Err(());
        }
    } else if unsafe { call_copy_bytes(out_ptr, base as *const u8, len) } != 0 {
        return Err(());
    }
    Ok(Some(len))
}

/// Fused multi-iovec (`1..=8`) copy-from-user (`iov_ptr` array + all segment
/// payloads) inside ONE `UserCopyScope` (`1× STAC` + `1× CLAC`), coalescing
/// adjacent contiguous segments and avoiding zero-initializing the `iovec` staging
/// buffer. Returns `Ok(Some(total))` on success, `Ok(None)` if any segment has
/// negative `isize` length or total exceeds `dst.len()`, or `Err(())` on fault.
pub fn copy_from_user_iov_array_uninit_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    iov_ptr: *const u8,
    iovcnt: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
) -> Result<Option<usize>, ()> {
    if let Ok(v) = copy_from_user_iov_array_uninit_once(pid, iov_ptr, iovcnt, dst) {
        return Ok(v);
    }
    for _ in 0..64 {
        if !retry_last_usercopy_fault(pid, false) {
            break;
        }
        if let Ok(v) = copy_from_user_iov_array_uninit_once(pid, iov_ptr, iovcnt, dst) {
            return Ok(v);
        }
    }
    Err(())
}

fn copy_from_user_iov_array_uninit_once(
    pid: usize,
    iov_ptr: *const u8,
    iovcnt: usize,
    dst: &mut [core::mem::MaybeUninit<u8>],
) -> Result<Option<usize>, ()> {
    if iovcnt == 0 || iovcnt > 8 {
        return Ok(None);
    }
    let iov_addr = iov_ptr as usize;
    let iov_bytes = iovcnt * 16;
    if !validate_user_range(iov_addr, iov_bytes) {
        return Err(());
    }
    let scope =
        UserCopyScope::enter_fast_for_pid(Some(pid), iov_addr, iov_bytes, false).ok_or(())?;
    let mut raw_iovs = [core::mem::MaybeUninit::<u8>::uninit(); 8 * 16];
    if unsafe {
        call_copy_small(
            raw_iovs.as_mut_ptr().cast::<u8>(),
            iov_addr as *const u8,
            iov_bytes,
        )
    } != 0
    {
        return Err(());
    }
    let cap = dst.len();
    let mut segs = [(0usize, 0usize); 8];
    let mut seg_cnt = 0usize;
    let mut total = 0usize;
    // SAFETY: `call_copy_small` initialized `raw_iovs[..iov_bytes]`.
    let raw_ptr = raw_iovs.as_ptr().cast::<u8>();
    for i in 0..iovcnt {
        let base = unsafe { core::ptr::read_unaligned(raw_ptr.add(i * 16).cast::<usize>()) };
        let len = unsafe { core::ptr::read_unaligned(raw_ptr.add(i * 16 + 8).cast::<usize>()) };
        if (len as isize) < 0 {
            return Ok(None);
        }
        if len == 0 {
            continue;
        }
        let Some(next) = total.checked_add(len) else {
            return Ok(None);
        };
        if next > cap {
            return Ok(None);
        }
        if !validate_user_range(base, len) {
            return Err(());
        }
        if seg_cnt > 0 && segs[seg_cnt - 1].0.wrapping_add(segs[seg_cnt - 1].1) == base {
            segs[seg_cnt - 1].1 += len;
        } else {
            segs[seg_cnt] = (base, len);
            seg_cnt += 1;
        }
        total = next;
    }
    if total == 0 {
        return Ok(Some(0));
    }
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    let mut off = 0usize;
    for &(base, len) in &segs[..seg_cnt] {
        scope.set_range(base, len);
        let out_ptr = unsafe { dst_ptr.add(off) };
        if len <= USERCOPY_SMALL_FAST_MAX {
            if unsafe { call_copy_small(out_ptr, base as *const u8, len) } != 0 {
                return Err(());
            }
        } else if unsafe { call_copy_bytes(out_ptr, base as *const u8, len) } != 0 {
            return Err(());
        }
        off += len;
    }
    Ok(Some(off))
}

pub fn copy_to_user_u32_triple(
    first_dst: *mut u32,
    first_val: u32,
    second_dst: *mut u32,
    second_val: u32,
    third_dst: *mut u32,
    third_val: u32,
) -> Result<(), ()> {
    let cpu_id = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(current_cpu_id);
    let pid = crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0);
    copy_to_user_u32_triple_on_cpu(
        cpu_id, pid, first_dst, first_val, second_dst, second_val, third_dst, third_val,
    )
}

/// Variant of [`copy_to_user_u32_pair`] with a pre-resolved PID.
#[inline]
pub fn copy_to_user_u32_pair_on_cpu(
    _cpu_hint: usize,
    pid: usize,
    first_dst: *mut u32,
    first_val: u32,
    second_dst: *mut u32,
    second_val: u32,
) -> Result<(), ()> {
    let first_addr = first_dst as usize;
    let second_addr = second_dst as usize;
    if !validate_user_range(first_addr, 4) || !validate_user_range(second_addr, 4) {
        return Err(());
    }
    let attempt = || -> Result<(), ()> {
        let scope = UserCopyScope::enter_fast_for_pid(Some(pid), first_addr, 4, false).ok_or(())?;
        if unsafe { call_put_u32(first_addr as *mut u32, first_val) } != 0 {
            return Err(());
        }
        scope.set_range(second_addr, 4);
        if unsafe { call_put_u32(second_addr as *mut u32, second_val) } != 0 {
            return Err(());
        }
        Ok(())
    };
    if attempt().is_ok() {
        return Ok(());
    }
    for _ in 0..4 {
        if !retry_last_usercopy_fault(pid, true) {
            break;
        }
        if attempt().is_ok() {
            return Ok(());
        }
    }
    Err(())
}

/// Write two `u32` values to two user pointers under a single zero-CLI SMAP guard
/// (used by `getcpu` to avoid 2× `stac`/`clac`).
pub fn copy_to_user_u32_pair(
    first_dst: *mut u32,
    first_val: u32,
    second_dst: *mut u32,
    second_val: u32,
) -> Result<(), ()> {
    let cpu_id = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(current_cpu_id);
    let pid = crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0);
    copy_to_user_u32_pair_on_cpu(cpu_id, pid, first_dst, first_val, second_dst, second_val)
}

/// Read up to three optional `u64` words from user pointers under a single
/// zero-CLI SMAP guard (used by 1-word `select`/`pselect6` for `fd_set` copy-in).
pub fn copy_from_user_u64_opt_triple(
    first_src: *const u8,
    second_src: *const u8,
    third_src: *const u8,
) -> Result<(u64, u64, u64), ()> {
    let ptrs = [first_src as usize, second_src as usize, third_src as usize];
    for &addr in &ptrs {
        if addr != 0 && !validate_user_range(addr, 8) {
            return Err(());
        }
    }
    let Some(first) = ptrs.iter().copied().find(|&a| a != 0) else {
        return Ok((0, 0, 0));
    };
    let attempt = || -> Result<(u64, u64, u64), ()> {
        let scope = UserCopyScope::enter_fast(first, 8, false).ok_or(())?;
        let mut out = [0u64; 3];
        let mut cur_start = first;
        for (i, &addr) in ptrs.iter().enumerate() {
            if addr == 0 {
                continue;
            }
            if addr != cur_start {
                scope.set_range(addr, 8);
                cur_start = addr;
            }
            let mut val = 0u64;
            if unsafe { __zero_os_usercopy_get_u64(&mut val, addr as *const u64) } != 0 {
                return Err(());
            }
            out[i] = val;
        }
        Ok((out[0], out[1], out[2]))
    };
    if let Ok(v) = attempt() {
        return Ok(v);
    }
    let pid = current_pid_raw();
    for _ in 0..6 {
        if !retry_last_usercopy_fault(pid, false) {
            break;
        }
        if let Ok(v) = attempt() {
            return Ok(v);
        }
    }
    Err(())
}

/// Write up to three optional `u64` words to user pointers under a single
/// zero-CLI SMAP guard (used by 1-word `select`/`pselect6` for `fd_set` write-back).
pub fn copy_to_user_u64_opt_triple(
    first_dst: *mut u8,
    first_val: u64,
    second_dst: *mut u8,
    second_val: u64,
    third_dst: *mut u8,
    third_val: u64,
) -> Result<(), ()> {
    let entries = [
        (first_dst as usize, first_val),
        (second_dst as usize, second_val),
        (third_dst as usize, third_val),
    ];
    for &(addr, _) in &entries {
        if addr != 0 && !validate_user_range(addr, 8) {
            return Err(());
        }
    }
    let Some(first) = entries.iter().find_map(|&(a, _)| (a != 0).then_some(a)) else {
        return Ok(());
    };
    let attempt = || -> Result<(), ()> {
        let scope = UserCopyScope::enter_fast(first, 8, false).ok_or(())?;
        let mut cur_start = first;
        for &(addr, val) in &entries {
            if addr == 0 {
                continue;
            }
            if addr != cur_start {
                scope.set_range(addr, 8);
                cur_start = addr;
            }
            if unsafe { __zero_os_usercopy_put_u64(addr as *mut u64, val) } != 0 {
                return Err(());
            }
        }
        Ok(())
    };
    if attempt().is_ok() {
        return Ok(());
    }
    let pid = current_pid_raw();
    for _ in 0..6 {
        if !retry_last_usercopy_fault(pid, true) {
            break;
        }
        if attempt().is_ok() {
            return Ok(());
        }
    }
    Err(())
}

/// Try to handle a page fault that occurred during user copy
///
/// This should be called AFTER COW handling in the page_fault_handler.
///
/// # Arguments
/// * `fault_addr` - The address that caused the fault
///
/// # Returns
/// * `true` - Fault was in usercopy range; page_fault_handler may apply exception-table fixup
/// * `false` - Not a user copy fault, handle normally
///
/// # PID Binding
///
/// Only returns true if the faulting process owns the active usercopy.
/// This prevents incorrect fault attribution in SMP scenarios.
///
/// # V-5 fix
///
/// Uses per-CPU state, ensuring each CPU checks only its own usercopy status.
///
/// # H-26 FIX: Exception Table EFAULT
///
/// When this returns true, the page fault handler should consult the exception table
/// using the faulting RIP. If a fixup entry is found, rewrite RIP to the fixup and
/// return so the usercopy helper can return `Err(())` to the syscall layer (EFAULT).
pub fn try_handle_usercopy_fault(fault_addr: usize) -> bool {
    // Only handle user-space addresses
    if fault_addr >= USER_SPACE_TOP {
        return false;
    }

    let current = current_pid_raw();
    let s = percpu_usercopy_slot(current_cpu_id());
    if !s.active.load(Ordering::Acquire) {
        return false;
    }
    if s.pid.load(Ordering::Relaxed) != current {
        return false;
    }
    let start = s.start.load(Ordering::Relaxed);
    let end = s.end.load(Ordering::Relaxed);
    let hit = start != 0 && fault_addr >= start && fault_addr < end;
    if hit {
        s.last_fault_addr.store(fault_addr, Ordering::Relaxed);
    }
    hit
}

/// PI parity (review D2-1): whether a kernel-mode fault at `fault_addr`
/// belongs to this CPU's active no-fault user access
/// ([`read_user_u32_atomic_nofault`], [`compare_exchange_user_u32_nofault`]).
/// The page-fault handler then takes the exception-table fixup at once,
/// without resolving copy-on-write or demand faults.
///
/// Only a fault raised by those helpers' access
/// instruction (`fault_ip`) qualifies. Another exception-table instruction
/// faulting on the range while the flag is set takes the ordinary path, so its
/// fault is resolved instead of turned into a spurious `EFAULT`.
pub fn nofault_usercopy_fault(fault_addr: usize, fault_ip: usize) -> bool {
    nofault_access_ip(fault_ip)
        && try_handle_usercopy_fault(fault_addr)
        && percpu_usercopy_slot(current_cpu_id())
            .nofault
            .load(Ordering::Relaxed)
}

/// Whether a Ring-0 page fault at `(fault_addr, fault_ip)` originated from an
/// `.ex_table`-protected eBPF probe helper (`probe_read_kernel` or non-faulting
/// `probe_read_user`). The `#PF` handler rewrites `RIP` to the exception-table
/// fixup immediately without taking any locks or invoking demand-paging.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn is_probe_access_fault(fault_addr: usize, fault_ip: usize) -> bool {
    let probe_u8_ip = core::ptr::addr_of!(__zero_os_usercopy_probe_get_u8_access) as usize;
    let probe_u64_ip = core::ptr::addr_of!(__zero_os_usercopy_probe_get_u64_access) as usize;
    if fault_addr >= 0xffff_8000_0000_0000 {
        return fault_ip == probe_u8_ip || fault_ip == probe_u64_ip;
    }
    fault_ip == probe_u8_ip
        && try_handle_usercopy_fault(fault_addr)
        && percpu_usercopy_slot(current_cpu_id())
            .nofault
            .load(Ordering::Relaxed)
}

/// Fault-safe single-byte kernel probe read backed by `.ex_table`.
///
/// Rejects non-canonical or lower-half addresses before touching memory.
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn probe_read_kernel_u8_ex(addr: usize) -> Option<u8> {
    if addr < 0xffff_8000_0000_0000 {
        return None;
    }
    let mut val = 0u8;
    let fault = unsafe { __zero_os_usercopy_probe_get_u8(&mut val, addr as *const u8) };
    if fault == 0 {
        Some(val)
    } else {
        None
    }
}

/// Fault-safe aligned 8-byte kernel probe read backed by `.ex_table` (used for
/// lock-free page-table entry inspection).
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn probe_read_kernel_u64_ex(addr: usize) -> Option<u64> {
    if addr < 0xffff_8000_0000_0000 || (addr & 7) != 0 {
        return None;
    }
    let mut val = 0u64;
    let fault = unsafe { __zero_os_usercopy_probe_get_u64(&mut val, addr as *const u64) };
    if fault == 0 {
        Some(val)
    } else {
        None
    }
}

/// Reentrant, IRQ-disabled RAII guard for non-faulting user probes.
///
/// Saves and restores the per-CPU `UserCopyState` and hardware `RFLAGS.{IF,AC}`
/// so tracing/eBPF probes can safely execute even if they nest inside an active
/// `UserCopyScope` or inside an IRQ handler whose IDT entry executed `clac`.
struct NoFaultProbeScope {
    slot: &'static UserCopyState,
    prev_active: bool,
    prev_nofault: bool,
    prev_pid: usize,
    prev_start: usize,
    prev_end: usize,
    prev_last_fault_addr: usize,
    prev_oom_reclaim_needed: bool,
    prev_stack_grow_needed: bool,
    did_stac: bool,
    restore_interrupts: bool,
}

impl NoFaultProbeScope {
    #[inline]
    fn enter(src_base: usize, len: usize) -> Option<Self> {
        const RFLAGS_IF: u64 = 1 << 9;
        const RFLAGS_AC: u64 = 1 << 18;

        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        let saved_rflags: u64 = {
            let flags: u64;
            unsafe {
                core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
            }
            if (flags & RFLAGS_IF) != 0 {
                x86_64::instructions::interrupts::disable();
            }
            flags
        };
        #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
        let saved_rflags: u64 = 0;

        let restore_interrupts = (saved_rflags & RFLAGS_IF) != 0;
        let cpu_id = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(current_cpu_id);
        if !ensure_user_address_space_active(cpu_id) {
            #[cfg(all(target_arch = "x86_64", target_os = "none"))]
            if restore_interrupts {
                x86_64::instructions::interrupts::enable();
            }
            return None;
        }
        let pid = crate::process::current_pid_on_cpu(cpu_id).unwrap_or(0);
        let slot = percpu_usercopy_slot(cpu_id);

        let prev_active = slot.active.load(Ordering::Acquire);
        let prev_nofault = slot.nofault.load(Ordering::Relaxed);
        let prev_pid = slot.pid.load(Ordering::Relaxed);
        let prev_start = slot.start.load(Ordering::Relaxed);
        let prev_end = slot.end.load(Ordering::Relaxed);
        let prev_last_fault_addr = slot.last_fault_addr.load(Ordering::Relaxed);
        let prev_oom_reclaim_needed = slot.oom_reclaim_needed.load(Ordering::Relaxed);
        let prev_stack_grow_needed = slot.stack_grow_needed.load(Ordering::Relaxed);

        slot.pid.store(pid, Ordering::Relaxed);
        slot.start.store(src_base, Ordering::Relaxed);
        slot.end
            .store(src_base.saturating_add(len), Ordering::Relaxed);
        slot.last_fault_addr.store(0, Ordering::Relaxed);
        slot.oom_reclaim_needed.store(false, Ordering::Relaxed);
        slot.stack_grow_needed.store(false, Ordering::Relaxed);
        slot.nofault.store(true, Ordering::Relaxed);
        slot.active.store(true, Ordering::Release);
        compiler_fence(Ordering::SeqCst);

        let did_stac = smap_enabled_cached() && (saved_rflags & RFLAGS_AC) == 0;
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        if did_stac {
            unsafe {
                core::arch::asm!("stac", options(nostack, nomem));
            }
        }

        Some(Self {
            slot,
            prev_active,
            prev_nofault,
            prev_pid,
            prev_start,
            prev_end,
            prev_last_fault_addr,
            prev_oom_reclaim_needed,
            prev_stack_grow_needed,
            did_stac,
            restore_interrupts,
        })
    }
}

impl Drop for NoFaultProbeScope {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        if self.did_stac {
            unsafe {
                core::arch::asm!("clac", options(nostack, nomem));
            }
        }
        compiler_fence(Ordering::SeqCst);
        self.slot.active.store(false, Ordering::Release);
        self.slot.pid.store(self.prev_pid, Ordering::Relaxed);
        self.slot.start.store(self.prev_start, Ordering::Relaxed);
        self.slot.end.store(self.prev_end, Ordering::Relaxed);
        self.slot
            .last_fault_addr
            .store(self.prev_last_fault_addr, Ordering::Relaxed);
        self.slot
            .oom_reclaim_needed
            .store(self.prev_oom_reclaim_needed, Ordering::Relaxed);
        self.slot
            .stack_grow_needed
            .store(self.prev_stack_grow_needed, Ordering::Relaxed);
        self.slot
            .nofault
            .store(self.prev_nofault, Ordering::Relaxed);
        self.slot.active.store(self.prev_active, Ordering::Release);
        compiler_fence(Ordering::SeqCst);
        #[cfg(all(target_arch = "x86_64", target_os = "none"))]
        if self.restore_interrupts {
            x86_64::instructions::interrupts::enable();
        }
    }
}

/// Strictly non-faulting copy from user memory (`pagefault_disable` semantics).
///
/// Never triggers demand-paging, swap-in, COW resolution, or any lock acquisition
/// in the `#PF` handler; any non-present user page immediately takes the
/// `.ex_table` fixup and returns `Err(())`. Safe to nest inside an active
/// `UserCopyScope` or IRQ context without clobbering outer usercopy or SMAP state.
pub fn copy_from_user_no_fault(dst: &mut [u8], src: *const u8) -> Result<(), ()> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    let src_base = src as usize;
    if !validate_user_range(src_base, len) {
        return Err(());
    }
    let _scope = NoFaultProbeScope::enter(src_base, len).ok_or(())?;
    for (i, slot) in dst.iter_mut().enumerate() {
        let mut byte = 0u8;
        let fault =
            unsafe { __zero_os_usercopy_probe_get_u8(&mut byte, (src_base + i) as *const u8) };
        if fault != 0 {
            return Err(());
        }
        *slot = byte;
    }
    Ok(())
}

/// Maximum length for user-space C strings (paths, arguments)
pub const MAX_CSTRING_LEN: usize = 4096;

/// Fault-tolerant copy of a NUL-terminated string from user space
///
/// Copies bytes from user space until a NUL terminator is found or
/// MAX_CSTRING_LEN is reached. Returns the string bytes WITHOUT the NUL.
///
/// # Arguments
/// * `src` - Source user space pointer to NUL-terminated string
///
/// # Returns
/// * `Ok(Vec<u8>)` - String bytes (not including NUL terminator)
/// * `Err(())` - Page fault occurred, null pointer, or string too long
///
/// # Security (Z-3 fix)
///
/// This function uses fault-tolerant byte-by-byte copy to safely handle:
/// - Unmapped user memory (returns EFAULT instead of kernel panic)
/// - TOCTOU attacks where memory is unmapped during copy
/// - Overly long strings (bounded by MAX_CSTRING_LEN)
/// Fast stack-buffered copy of a short NUL-terminated C string from userspace.
///
/// Copies bytes into `dst` with the exact same chunked SMAP/fault-guard safety
/// as [`copy_user_cstring`], without allocating on the heap:
/// - `Ok(Some(len))`: NUL terminator found within `dst.len()` bytes; `&dst[..len]`
///   contains the string without the NUL terminator.
/// - `Ok(None)`: string is longer than `dst.len()`; caller should fall back to
///   [`copy_user_cstring`].
/// - `Err(())`: invalid user pointer or page fault.
/// Copy a NUL-terminated userspace C-string into a caller-supplied uninitialized
/// buffer without pre-zeroing unused tail bytes.
///
/// On `Ok(Some(bytes))`, `bytes` is the initialized prefix of `dst` containing
/// the string bytes without the NUL terminator.
pub fn copy_user_cstring_into_uninit<'a>(
    src: *const u8,
    dst: &'a mut [core::mem::MaybeUninit<u8>],
) -> Result<Option<&'a [u8]>, ()> {
    for _ in 0..4 {
        match copy_user_cstring_into_uninit_once(src, dst) {
            Ok(Some(len)) => {
                // SAFETY: Every element in `dst[..len]` was initialized by `*_once`.
                // lint-repr-c-copy: allow (initialized u8 byte prefix from usercopy cstring)
                let slice = unsafe { core::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), len) };
                return Ok(Some(slice));
            }
            Ok(None) => return Ok(None),
            Err(()) => {
                let pid = current_pid_raw();
                if !retry_last_usercopy_fault(pid, false) {
                    return Err(());
                }
            }
        }
    }
    Err(())
}

fn copy_user_cstring_into_uninit_once(
    src: *const u8,
    dst: &mut [core::mem::MaybeUninit<u8>],
) -> Result<Option<usize>, ()> {
    if src.is_null() {
        return Err(());
    }
    let start_addr = src as usize;
    if start_addr < MMAP_MIN_ADDR || start_addr >= USER_SPACE_TOP {
        return Err(());
    }
    let max_scan = dst.len().min(MAX_CSTRING_LEN);
    let mut offset = 0usize;
    while offset < max_scan {
        let chunk_end = (offset + USERCOPY_STR_CHUNK_SIZE).min(max_scan);
        let chunk_start = match start_addr.checked_add(offset) {
            Some(addr) if addr < USER_SPACE_TOP => addr,
            _ => return Err(()),
        };
        let chunk_len = chunk_end - offset;
        let _scope = UserCopyScope::enter_fast(chunk_start, chunk_len, false).ok_or(())?;
        let mut i = offset;
        while i < chunk_end {
            let byte_addr = match start_addr.checked_add(i) {
                Some(addr) if addr < USER_SPACE_TOP => addr,
                _ => return Err(()),
            };
            // Fast 8-byte SWAR scan while strictly inside the same 4 KiB page
            // and within `chunk_end` and `USER_SPACE_TOP`. Never crosses a page
            // boundary, so a fault can only reflect an unmapped target page.
            if i + 8 <= chunk_end
                && (byte_addr & 0xfff) <= (4096 - 8)
                && byte_addr <= USER_SPACE_TOP - 8
            {
                let mut word = 0u64;
                if unsafe {
                    __zero_os_usercopy_get_u64(&mut word as *mut u64, byte_addr as *const u64)
                } != 0
                {
                    return Err(());
                }
                let has_zero =
                    word.wrapping_sub(0x0101_0101_0101_0101) & !word & 0x8080_8080_8080_8080;
                let bytes = word.to_ne_bytes();
                if has_zero == 0 {
                    for (k, &b) in bytes.iter().enumerate() {
                        dst[i + k].write(b);
                    }
                    i += 8;
                    continue;
                }
                let nul_idx = (has_zero.trailing_zeros() / 8) as usize;
                for (k, &b) in bytes[..nul_idx].iter().enumerate() {
                    dst[i + k].write(b);
                }
                return Ok(Some(i + nul_idx));
            }
            let mut byte = 0u8;
            unsafe { copy_byte_from_user(&mut byte as *mut u8, byte_addr as *const u8) }?;
            if byte == 0 {
                return Ok(Some(i));
            }
            dst[i].write(byte);
            i += 1;
        }
        offset = chunk_end;
    }
    if max_scan < MAX_CSTRING_LEN {
        let nul_addr = match start_addr.checked_add(max_scan) {
            Some(addr) if addr < USER_SPACE_TOP => addr,
            _ => return Err(()),
        };
        let _scope = UserCopyScope::enter_fast(nul_addr, 1, false).ok_or(())?;
        let mut byte = 0u8;
        unsafe { copy_byte_from_user(&mut byte as *mut u8, nul_addr as *const u8) }?;
        if byte == 0 {
            return Ok(Some(max_scan));
        }
    }
    Ok(None)
}

pub fn copy_user_cstring_into(src: *const u8, dst: &mut [u8]) -> Result<Option<usize>, ()> {
    for _ in 0..4 {
        match copy_user_cstring_into_once(src, dst) {
            Ok(v) => return Ok(v),
            Err(()) => {
                let pid = current_pid_raw();
                if !retry_last_usercopy_fault(pid, false) {
                    return Err(());
                }
            }
        }
    }
    Err(())
}

fn copy_user_cstring_into_once(src: *const u8, dst: &mut [u8]) -> Result<Option<usize>, ()> {
    if src.is_null() {
        return Err(());
    }
    let start_addr = src as usize;
    if start_addr < MMAP_MIN_ADDR || start_addr >= USER_SPACE_TOP {
        return Err(());
    }
    let max_scan = dst.len().min(MAX_CSTRING_LEN);
    let mut offset = 0usize;
    while offset < max_scan {
        let chunk_end = (offset + USERCOPY_STR_CHUNK_SIZE).min(max_scan);
        let chunk_start = match start_addr.checked_add(offset) {
            Some(addr) if addr < USER_SPACE_TOP => addr,
            _ => return Err(()),
        };
        let chunk_len = chunk_end - offset;
        let _scope = UserCopyScope::enter_fast(chunk_start, chunk_len, false).ok_or(())?;
        for i in offset..chunk_end {
            let byte_addr = match start_addr.checked_add(i) {
                Some(addr) if addr < USER_SPACE_TOP => addr,
                _ => return Err(()),
            };
            let mut byte = 0u8;
            unsafe { copy_byte_from_user(&mut byte as *mut u8, byte_addr as *const u8) }?;
            if byte == 0 {
                return Ok(Some(i));
            }
            dst[i] = byte;
        }
        offset = chunk_end;
    }
    // Check if the NUL terminator sits immediately at `max_scan` (string length == dst.len()).
    if max_scan < MAX_CSTRING_LEN {
        let nul_addr = match start_addr.checked_add(max_scan) {
            Some(addr) if addr < USER_SPACE_TOP => addr,
            _ => return Err(()),
        };
        let _scope = UserCopyScope::enter_fast(nul_addr, 1, false).ok_or(())?;
        let mut byte = 0u8;
        unsafe { copy_byte_from_user(&mut byte as *mut u8, nul_addr as *const u8) }?;
        if byte == 0 {
            return Ok(Some(max_scan));
        }
    }
    Ok(None)
}

/// Failure reason for [`copy_user_cstring_checked`], distinguishing bad
/// user pointers (`EFAULT`) from strings exceeding `MAX_CSTRING_LEN`
/// (`ENAMETOOLONG` for path syscalls) and OOM (`ENOMEM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyCstringError {
    Fault,
    TooLong,
    NoMem,
}

pub fn copy_user_cstring_checked(src: *const u8) -> Result<alloc::vec::Vec<u8>, CopyCstringError> {
    for _ in 0..4 {
        match copy_user_cstring_once(src) {
            Ok(v) => return Ok(v),
            Err(CopyCstringError::Fault) => {
                let pid = current_pid_raw();
                if !retry_last_usercopy_fault(pid, false) {
                    return Err(CopyCstringError::Fault);
                }
            }
            Err(other) => return Err(other),
        }
    }
    Err(CopyCstringError::Fault)
}

pub fn copy_user_cstring(src: *const u8) -> Result<alloc::vec::Vec<u8>, ()> {
    copy_user_cstring_checked(src).map_err(|_| ())
}

fn copy_user_cstring_once(src: *const u8) -> Result<alloc::vec::Vec<u8>, CopyCstringError> {
    use alloc::vec::Vec;

    if src.is_null() {
        return Err(CopyCstringError::Fault);
    }

    // Validate that starting address is in user space
    let start_addr = src as usize;
    // Reject addresses below MMAP_MIN_ADDR, matching
    // validate_user_range. Prevents reads near address zero with SMAP bypassed.
    if start_addr < MMAP_MIN_ADDR || start_addr >= USER_SPACE_TOP {
        return Err(CopyCstringError::Fault);
    }

    // Fallible allocation (with_capacity is infallible).
    let mut result = Vec::new();
    if result.try_reserve(256).is_err() {
        return Err(CopyCstringError::NoMem);
    }
    let mut offset = 0usize;

    // Chunked SMAP windows for string copies.  Each chunk scopes its
    // own UserAccessGuard (STAC/CLAC) and UserCopyGuard (per-CPU fault state).
    // Between chunks, interrupts are re-enabled and per-CPU state is cleared,
    // making task migration safe (same pattern as R109-1 fix for bulk copies).
    //
    // CONTRACT: this chunked copy is NOT an atomic snapshot of user
    // memory. A concurrent thread that munmap/mmap-races or plain-stores into
    // the source range can make later chunks observe different content than
    // earlier chunks (a "hybrid" string). This is the same contract as Linux
    // strncpy_from_user: NO copy-from-user primitive is atomic against other
    // user threads — even a single-chunk copy races byte-by-byte with stores
    // from another CPU, so holding SMAP/IRQ-off across the whole string would
    // not close the window (and would trade an integrity non-issue for an
    // unbounded IRQ-off DoS, violating Safety > Efficiency > Speed). Kernel
    // safety is preserved unconditionally: every chunk re-validates its own
    // mapping (EFAULT on unmap), bounds are checked per byte, and the result
    // is treated as untrusted userspace bytes by every consumer. Consumers
    // that need semantic validity (e.g. exec's argv/envp) MUST validate the
    // COPIED buffer, never re-read user memory (single-fetch rule).
    //
    // Copy bytes into a stack-local buffer inside the SMAP window,
    // then extend the Vec *outside* the window.  This avoids heap allocation
    // (Vec growth/realloc) while interrupts are disabled and SMAP is bypassed.
    while offset < MAX_CSTRING_LEN {
        let chunk_end = (offset + USERCOPY_STR_CHUNK_SIZE).min(MAX_CSTRING_LEN);
        let chunk_start = match start_addr.checked_add(offset) {
            Some(addr) if addr < USER_SPACE_TOP => addr,
            _ => return Err(CopyCstringError::Fault),
        };

        let chunk_len = chunk_end - offset;
        let mut chunk_buf = [0u8; USERCOPY_STR_CHUNK_SIZE];
        let mut chunk_count = 0usize;
        let mut found_nul = false;

        // Scoped: SMAP guard + fault-tracking state live only for this chunk.
        // No heap allocation occurs inside this block.
        {
            let smap_guard =
                UserAccessGuard::try_new_for_usercopy().ok_or(CopyCstringError::Fault)?;
            let _guard =
                UserCopyGuard::new_on_cpu(smap_guard.cpu_id, chunk_start, chunk_len, false);

            for i in offset..chunk_end {
                // Validate each byte address is still in user space
                let byte_addr = match start_addr.checked_add(i) {
                    Some(addr) if addr < USER_SPACE_TOP => addr,
                    _ => return Err(CopyCstringError::Fault),
                };

                // Read using exception-safe helper
                let mut byte = 0u8;
                unsafe { copy_byte_from_user(&mut byte as *mut u8, byte_addr as *const u8) }
                    .map_err(|()| CopyCstringError::Fault)?;

                // NUL terminator found - done
                if byte == 0 {
                    found_nul = true;
                    break;
                }

                chunk_buf[chunk_count] = byte;
                chunk_count += 1;
            }
            // Guards dropped here: CLAC executed, interrupts re-enabled.
        }

        // Fallible allocation before extend. The initial
        // try_reserve(256) only covers the first 256 bytes; strings up to
        // MAX_CSTRING_LEN (4096) caused infallible Vec growth via
        // extend_from_slice, which panics under OOM.
        if chunk_count > 0 {
            if result.try_reserve(chunk_count).is_err() {
                return Err(CopyCstringError::NoMem);
            }
            result.extend_from_slice(&chunk_buf[..chunk_count]);
        }

        if found_nul {
            return Ok(result);
        }

        offset = chunk_end;
    }

    // String too long (no NUL found within MAX_CSTRING_LEN)
    Err(CopyCstringError::TooLong)
}

// ============================================================================
// Type-Safe User Pointer API (A.1 Security Hardening)
// ============================================================================

/// Error type for usercopy operations
///
/// This is a simple unit error type. Callers should convert to appropriate
/// syscall error codes (typically EFAULT) at the syscall boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsercopyError;

/// Type-safe wrapper for a single user-space object pointer
///
/// `UserPtr<T>` enforces:
/// - Non-null pointer
/// - Address within user space bounds
/// - Proper alignment for type T
/// - Typed copies additionally require the appropriate directional safety trait.
///
/// # Example
///
/// ```ignore
/// // In syscall handler:
/// let user_ptr = UserPtr::<u64>::new(arg as *mut u64)?;
/// let mut value: u64 = 0;
/// copy_from_user(&mut value, user_ptr)?;
/// ```
///
/// # Security
///
/// This type prevents common user pointer bugs:
/// - Null pointer dereference (validated at construction)
/// - Kernel pointer confusion (must be below USER_SPACE_TOP)
/// - Alignment violations (checked against align_of::<T>())
/// - Type confusion (enforced by generic parameter)
#[derive(Debug)]
pub struct UserPtr<T: Copy> {
    ptr: *mut T,
    _marker: PhantomData<T>,
}

// SAFETY: UserPtr only holds a user-space address, not actual data.
// The pointer is validated to be in user space at construction.
// Sending the address between threads is safe; actual access requires
// proper synchronization through the copy functions.
unsafe impl<T: Copy> Send for UserPtr<T> {}
unsafe impl<T: Copy> Sync for UserPtr<T> {}

impl<T: Copy> Clone for UserPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Copy> Copy for UserPtr<T> {}

impl<T: Copy> UserPtr<T> {
    /// Create a new UserPtr from a mutable raw pointer
    ///
    /// Validates that the pointer is:
    /// - Non-null
    /// - Within user space address range
    /// - Properly aligned for type T
    /// - Has room for size_of::<T>() bytes
    ///
    /// # Errors
    ///
    /// Returns `UsercopyError` if validation fails.
    pub fn new(ptr: *mut T) -> Result<Self, UsercopyError> {
        if ptr.is_null() {
            return Err(UsercopyError);
        }

        let addr = ptr as usize;
        let size = size_of::<T>();
        let align = align_of::<T>();

        // Validate address range and alignment
        // For ZSTs (size == 0), we still validate the pointer is in user space
        if !validate_user_range_aligned(addr, size, align) {
            return Err(UsercopyError);
        }

        Ok(Self {
            ptr,
            _marker: PhantomData,
        })
    }

    /// Create a UserPtr from a const raw pointer (read-only access)
    ///
    /// This is useful when you only need to read from user space.
    /// The internal representation is mutable for API uniformity,
    /// but the source being const signals read-only intent.
    pub fn from_const(ptr: *const T) -> Result<Self, UsercopyError> {
        Self::new(ptr as *mut T)
    }

    /// Get the underlying pointer as const
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    /// Get the underlying pointer as mutable
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Get the address as usize
    #[inline]
    pub fn addr(&self) -> usize {
        self.ptr as usize
    }

    /// Offset the pointer by a given number of elements
    ///
    /// Returns `UsercopyError` if the result would overflow or
    /// exceed user space bounds.
    pub fn offset(&self, count: isize) -> Result<Self, UsercopyError> {
        let elem_size = size_of::<T>();
        let offset_bytes = (count as isize)
            .checked_mul(elem_size as isize)
            .ok_or(UsercopyError)?;

        // Use checked_neg to avoid overflow on isize::MIN
        let new_addr = if offset_bytes >= 0 {
            self.addr().checked_add(offset_bytes as usize)
        } else {
            let pos = offset_bytes.checked_neg().ok_or(UsercopyError)? as usize;
            self.addr().checked_sub(pos)
        }
        .ok_or(UsercopyError)?;

        Self::new(new_addr as *mut T)
    }
}

/// Type-safe wrapper for a user-space slice pointer
///
/// `UserSlice<T>` enforces:
/// - Non-null base pointer
/// - Base address within user space bounds
/// - Proper alignment for type T
/// - Total byte count doesn't overflow
/// - Entire range is within user space
///
/// # Example
///
/// ```ignore
/// // In syscall handler:
/// let user_buf = UserSlice::<u8>::new(buf as *mut u8, len)?;
/// let mut kernel_buf = vec![0u8; len];
/// let copied = copy_from_user_slice(&mut kernel_buf, user_buf)?;
/// ```
#[derive(Debug)]
pub struct UserSlice<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy> Send for UserSlice<T> {}
unsafe impl<T: Copy> Sync for UserSlice<T> {}

impl<T: Copy> Clone for UserSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Copy> Copy for UserSlice<T> {}

impl<T: Copy> UserSlice<T> {
    /// Create a new UserSlice from a raw pointer and element count
    ///
    /// Validates that:
    /// - Base pointer is non-null
    /// - Base is within user space and properly aligned
    /// - Total byte size (len * size_of::<T>()) doesn't overflow
    /// - Entire range [ptr, ptr + len*sizeof(T)) is in user space
    ///
    /// # Arguments
    /// * `ptr` - Base pointer to the slice
    /// * `len` - Number of elements (not bytes)
    ///
    /// # Errors
    ///
    /// Returns `UsercopyError` if validation fails.
    pub fn new(ptr: *mut T, len: usize) -> Result<Self, UsercopyError> {
        if ptr.is_null() {
            return Err(UsercopyError);
        }

        let addr = ptr as usize;
        let elem_size = size_of::<T>();
        let align = align_of::<T>();

        // Calculate total byte size, checking for overflow
        let byte_len = elem_size.checked_mul(len).ok_or(UsercopyError)?;

        // Validate the entire range
        if !validate_user_range_aligned(addr, byte_len, align) {
            return Err(UsercopyError);
        }

        Ok(Self {
            ptr,
            len,
            _marker: PhantomData,
        })
    }

    /// Create a UserSlice from const pointers (read-only access)
    pub fn from_const(ptr: *const T, len: usize) -> Result<Self, UsercopyError> {
        Self::new(ptr as *mut T, len)
    }

    /// Get the number of elements
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if the slice is empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the total byte size
    ///
    /// This is guaranteed not to overflow because the constructor validates
    /// that `len * size_of::<T>()` fits within user space bounds.
    #[inline]
    pub fn byte_len(&self) -> usize {
        // Use saturating_mul as defense-in-depth, though the constructor
        // already validated this won't overflow
        self.len.saturating_mul(size_of::<T>())
    }

    /// Get the base pointer as const
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    /// Get the base pointer as mutable
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Get the base address as usize
    #[inline]
    pub fn addr(&self) -> usize {
        self.ptr as usize
    }
}

// ============================================================================
// Generic Copy Functions
// ============================================================================

/// Types that may be overwritten with arbitrary user bytes.
///
/// # Safety
/// Every bit pattern must be valid for `Self`, including a partial overwrite
/// on a fault. No value may require pointer provenance or other invariants.
///
/// ```compile_fail
/// use kernel_core::usercopy::{copy_from_user, UserPtr};
/// fn read_bool(ptr: UserPtr<bool>) { let _ = copy_from_user(&mut false, ptr); }
/// ```
pub unsafe trait UserCopyFrom: Copy {}

/// Types whose entire representation can be exposed to userspace.
///
/// # Safety
/// All bytes of every value must be initialized and safe to disclose, even
/// after a typed move. In particular, implicit padding is forbidden.
///
/// ```compile_fail
/// use kernel_core::usercopy::{copy_to_user, UserPtr};
/// #[derive(Clone, Copy)]
/// #[repr(C)]
/// struct Padded(u8, u32);
/// fn leak(ptr: UserPtr<Padded>) { let _ = copy_to_user(ptr, &Padded(0, 0)); }
/// ```
pub unsafe trait UserCopyTo: Copy {}

macro_rules! usercopy_integers {
    ($($ty:ty),* $(,)?) => {$(
        // SAFETY: every bit pattern represents an integer.
        unsafe impl UserCopyFrom for $ty {}
        // SAFETY: integers have no padding or uninitialized bytes.
        unsafe impl UserCopyTo for $ty {}
    )*};
}
usercopy_integers!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

// SAFETY: an array is valid for every combination of valid element values.
unsafe impl<T: UserCopyFrom, const N: usize> UserCopyFrom for [T; N] {}
// SAFETY: arrays introduce no padding between or after elements.
unsafe impl<T: UserCopyTo, const N: usize> UserCopyTo for [T; N] {}

/// Copy a single typed value from user space
///
/// # Type Safety
///
/// The `UserPtr<T>` wrapper ensures:
/// - The pointer is properly aligned for T
/// - The pointer is in user space
/// - There is room for size_of::<T>() bytes
///
/// # Arguments
/// * `dst` - Destination kernel buffer
/// * `src` - Source user space pointer (validated)
///
/// # Errors
///
/// Returns `UsercopyError` if:
/// - A page fault occurs during the copy
/// - The user memory is not mapped or readable
pub fn copy_from_user<T: UserCopyFrom>(dst: &mut T, src: UserPtr<T>) -> Result<(), UsercopyError> {
    let size = size_of::<T>();
    if size == 0 {
        // ZST: nothing to copy
        return Ok(());
    }

    // SAFETY: UserCopyFrom permits even a partial overwrite. MaybeUninit
    // avoids assuming that any padding in the original destination is initialized.
    // lint-repr-c-copy: allow (write-only, arbitrary input is valid for T)
    let dst_bytes = unsafe { core::slice::from_raw_parts_mut((dst as *mut T).cast(), size) };
    copy_from_user_uninit(dst_bytes, src.as_ptr().cast()).map_err(|_| UsercopyError)
}

/// Copy a single typed value to user space
///
/// # Type Safety
///
/// The `UserPtr<T>` wrapper ensures:
/// - The pointer is properly aligned for T
/// - The pointer is in user space
/// - There is room for size_of::<T>() bytes
///
/// # Arguments
/// * `dst` - Destination user space pointer (validated)
/// * `src` - Source kernel value
///
/// # Errors
///
/// Returns `UsercopyError` if:
/// - A page fault occurs during the copy
/// - The user memory is not mapped or writable
/// - COW page could not be resolved
pub fn copy_to_user<T: UserCopyTo>(dst: UserPtr<T>, src: &T) -> Result<(), UsercopyError> {
    let size = size_of::<T>();
    if size == 0 {
        // ZST: nothing to copy
        return Ok(());
    }

    // SAFETY: UserCopyTo guarantees every byte in this shared borrow is initialized.
    // lint-repr-c-copy: allow (UserCopyTo forbids implicit padding)
    let src_bytes = unsafe { core::slice::from_raw_parts(src as *const T as *const u8, size) };

    copy_to_user_safe(dst.as_mut_ptr() as *mut u8, src_bytes).map_err(|_| UsercopyError)
}

/// Copy bytes from user space slice to kernel buffer
///
/// Copies up to `min(dst.len(), src.len())` bytes.
///
/// # Arguments
/// * `dst` - Destination kernel buffer
/// * `src` - Source user space slice (validated)
///
/// # Returns
/// * `Ok(n)` - Number of bytes successfully copied
/// * `Err(UsercopyError)` - Copy failed (page fault, unmapped, etc.)
pub fn copy_from_user_slice(dst: &mut [u8], src: UserSlice<u8>) -> Result<usize, UsercopyError> {
    if dst.is_empty() || src.is_empty() {
        return Ok(0);
    }

    let to_copy = dst.len().min(src.len());

    copy_from_user_safe(&mut dst[..to_copy], src.as_ptr() as *const u8)
        .map(|_| to_copy)
        .map_err(|_| UsercopyError)
}

/// Copy bytes from kernel buffer to user space slice
///
/// Copies up to `min(dst.len(), src.len())` bytes.
///
/// # Arguments
/// * `dst` - Destination user space slice (validated)
/// * `src` - Source kernel buffer
///
/// # Returns
/// * `Ok(n)` - Number of bytes successfully copied
/// * `Err(UsercopyError)` - Copy failed (page fault, unmapped, etc.)
pub fn copy_to_user_slice(dst: UserSlice<u8>, src: &[u8]) -> Result<usize, UsercopyError> {
    if dst.is_empty() || src.is_empty() {
        return Ok(0);
    }

    let to_copy = dst.len().min(src.len());

    copy_to_user_safe(dst.as_mut_ptr() as *mut u8, &src[..to_copy])
        .map(|_| to_copy)
        .map_err(|_| UsercopyError)
}

/// Copy a NUL-terminated string from user space into a fixed-size kernel buffer
///
/// Unlike `copy_user_cstring`, this function:
/// - Copies into a caller-provided buffer (no heap allocation)
/// - Returns the number of bytes copied (excluding NUL)
/// - Writes NUL terminator to dst if found within bounds
///
/// # Arguments
/// * `dst` - Destination kernel buffer
/// * `src` - Source user space pointer to start of string
///
/// # Returns
/// * `Ok(n)` - `n` bytes copied (excluding NUL); dst[n] == 0 if NUL was found
/// * `Err(UsercopyError)` - Page fault or other error
///
/// # Behavior
///
/// - Copies at most `min(dst.len() - 1, MAX_CSTRING_LEN)` bytes (DoS protection)
/// - If NUL is found within the limit, dst is NUL-terminated
/// - If NUL is not found, all copied bytes are in dst without NUL
///   (caller should check if result == max_copy)
///
/// # Security
///
/// This function is safe against:
/// - TOCTOU attacks (fault-tolerant byte-by-byte copy)
/// - Buffer overflow (bounded by dst.len())
/// - DoS attacks (bounded by MAX_CSTRING_LEN)
/// - Kernel pointer confusion (UserPtr validation)
pub fn strncpy_from_user(dst: &mut [u8], src: UserPtr<u8>) -> Result<usize, UsercopyError> {
    if dst.is_empty() {
        return Ok(0);
    }

    // Reserve space for NUL and cap at MAX_CSTRING_LEN to prevent DoS
    let max_copy = dst.len().saturating_sub(1).min(MAX_CSTRING_LEN);
    if max_copy == 0 {
        dst[0] = 0;
        return Ok(0);
    }

    let start_addr = src.addr();
    let mut copied = 0usize;
    let dst_ptr = dst.as_mut_ptr();
    let mut offset = 0usize;

    // Chunked SMAP windows for string copies.  Each chunk scopes its
    // own UserAccessGuard (STAC/CLAC) and UserCopyGuard (per-CPU fault state).
    // Between chunks, interrupts are re-enabled and per-CPU state is cleared,
    // making task migration safe (same pattern as R109-1 fix for bulk copies).
    while offset < max_copy {
        let chunk_end = (offset + USERCOPY_STR_CHUNK_SIZE).min(max_copy);
        let chunk_start = match start_addr.checked_add(offset) {
            Some(addr) if addr < USER_SPACE_TOP => addr,
            _ => return Err(UsercopyError),
        };

        // Scoped: SMAP guard + fault-tracking state live only for this chunk.
        let smap_guard = UserAccessGuard::try_new_for_usercopy().ok_or(UsercopyError)?;
        let _guard =
            UserCopyGuard::new_on_cpu(smap_guard.cpu_id, chunk_start, chunk_end - offset, false);

        for i in offset..chunk_end {
            // Calculate byte address with overflow check
            let byte_addr = match start_addr.checked_add(i) {
                Some(addr) if addr < USER_SPACE_TOP => addr,
                _ => return Err(UsercopyError),
            };

            // Read using exception-safe helper
            unsafe { copy_byte_from_user(dst_ptr.add(i), byte_addr as *const u8) }
                .map_err(|_| UsercopyError)?;

            // NUL terminator found
            if dst[i] == 0 {
                return Ok(copied);
            }

            copied += 1;
        }
        // Guards dropped here: CLAC executed, interrupts re-enabled.
        // Migration between chunks is safe (no active per-CPU state).

        offset = chunk_end;
    }

    // Reached max_copy without finding NUL
    // Do NOT write NUL - caller should check if returned == max_copy
    Ok(copied)
}

#[cfg(test)]
mod robust_usercopy_tests {
    use super::*;

    #[test]
    fn fault_in_user_page_reprobes_only_lazy_main_stack_after_growth() {
        let (guard, usable, eager, _) = crate::elf_loader::user_stack_layout();
        for page in [usable, eager - 4096] {
            let grew = core::cell::Cell::new(false);
            let result = fault_in_user_page_with(
                page,
                |nofault| {
                    assert_eq!(nofault, !grew.get());
                    grew.get().then_some(()).ok_or(())
                },
                |floor| {
                    assert_eq!(floor, page);
                    assert!(!grew.replace(true));
                },
            );
            assert_eq!(result, Ok(()));
            assert!(grew.get());
            assert!(fault_in_user_page_with(page, |_| Err(()), |_| {}).is_err());
            assert!(fault_in_user_page_with(page, |_| Ok(()), |_| panic!("resident")).is_ok());
        }
        for page in [0, guard, eager, USER_SPACE_TOP] {
            assert!(fault_in_user_page_with(
                page,
                |nofault| {
                    assert!(!nofault);
                    Err(())
                },
                |_| panic!("outside lazy stack")
            )
            .is_err());
        }
    }

    #[test]
    fn typed_usercopy_requires_directional_byte_validity() {
        fn round_trip<T: UserCopyFrom + UserCopyTo>() {
            let _ = copy_from_user::<T>;
            let _ = copy_to_user::<T>;
        }
        round_trip::<[u32; 2]>();
        round_trip::<[[i128; 0]; 4]>();
        round_trip::<usize>();

        // A second applicable impl makes the inferred marker ambiguous if
        // a blanket impl ever admits these types.
        macro_rules! assert_excluded {
            ($ty:ty, $bound:ident) => {{
                trait Check<Marker> {
                    fn check() {}
                }
                impl<T> Check<()> for T {}
                impl<T: $bound> Check<u8> for T {}
                let _ = <$ty as Check<_>>::check;
            }};
        }
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct Padded(u8, u32);
        assert_excluded!(bool, UserCopyFrom);
        assert_excluded!(char, UserCopyFrom);
        assert_excluded!(core::num::NonZeroU32, UserCopyFrom);
        assert_excluded!(&'static u8, UserCopyFrom);
        assert_excluded!([bool; 2], UserCopyFrom);
        assert_excluded!(Padded, UserCopyTo);
        assert_excluded!([Padded; 2], UserCopyTo);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn cmpxchg_mapped_success_and_mismatch() {
        let mut word = u32::MAX;
        let observed = unsafe { __zero_os_usercopy_cmpxchg_u32(&mut word, u32::MAX, 17) };
        assert_eq!(observed, u64::from(u32::MAX));
        assert_eq!(word, 17);
        let observed = unsafe { __zero_os_usercopy_cmpxchg_u32(&mut word, 18, u32::MAX) };
        assert_eq!(observed, 17);
        assert_eq!(word, 17);
        let observed = unsafe { __zero_os_usercopy_cmpxchg_u32(&mut word, 17, 0) };
        assert_eq!(observed, 17);
        assert_eq!(word, 0);
    }

    #[test]
    fn usercopy_nofault_arm_matches_only_the_access_instructions() {
        let get_u32 = __zero_os_usercopy_get_u32 as *const () as usize;
        let cmpxchg_u32 = __zero_os_usercopy_cmpxchg_u32 as *const () as usize;
        // Bind to assembler labels rather than an assumed instruction length.
        for access in nofault_access_ips() {
            assert!(nofault_access_ip(access));
            assert!(!nofault_access_ip(access - 1));
            assert!(!nofault_access_ip(access + 1));
        }
        assert!(!nofault_access_ip(cmpxchg_u32));
        for other in [
            __zero_os_usercopy_get_u8 as *const () as usize,
            __zero_os_usercopy_get_u64 as *const () as usize,
            __zero_os_usercopy_put_u8 as *const () as usize,
            __zero_os_usercopy_put_u32 as *const () as usize,
            get_u32 + 1,
        ] {
            assert!(!nofault_access_ip(other));
        }
    }

    #[test]
    fn robust_atomic_helpers_reject_invalid_ranges_before_assembly() {
        // Below MMAP_MIN_ADDR and misaligned addresses must be rejected without
        // touching the exception-table helpers. This is the cheap first layer;
        // mapped-but-faulting addresses are covered by the no-fault assembly in
        // the target/boot test suite.
        assert!(read_user_u64_atomic(UserAddr::new(MMAP_MIN_ADDR - 8)).is_err());
        assert!(read_user_u64_atomic(UserAddr::new(MMAP_MIN_ADDR + 1)).is_err());
        assert!(compare_exchange_user_u32(UserAddr::new(MMAP_MIN_ADDR + 1), 1, 2).is_err());
        assert!(write_user_u32_atomic(UserAddr::new(MMAP_MIN_ADDR - 8), 0).is_err());
        assert!(write_user_u32_atomic(UserAddr::new(MMAP_MIN_ADDR + 1), 0).is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn put_u32_writes_only_the_destination_word() {
        for value in [0, 0x501, u32::MAX] {
            let mut words = [17u32, !value, 23];
            // SAFETY: the destination is a live, aligned, writable u32.
            assert_eq!(
                unsafe { __zero_os_usercopy_put_u32(&mut words[1], value) },
                0
            );
            assert_eq!(words, [17, value, 23]);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn put_u32_publishes_whole_words_under_contention() {
        extern crate std;
        use core::sync::atomic::AtomicU32;
        use std::{sync::Barrier, thread};

        const TID: u32 = 0x0101_0501;
        const CLEARS: usize = 200_000;
        let word = AtomicU32::new(TID);
        let ready = Barrier::new(2);
        thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let first = word.load(Ordering::Relaxed);
                ready.wait();
                for _ in 0..CLEARS {
                    // Inspect the previous value and race the next kernel store.
                    let value = word.swap(TID, Ordering::Relaxed);
                    assert!(value == TID || value == 0, "read a partial TID {value:#x}");
                }
                first
            });
            ready.wait();
            for _ in 0..CLEARS {
                // SAFETY: the shared atomic stays aligned and live through the join.
                assert_eq!(unsafe { __zero_os_usercopy_put_u32(word.as_ptr(), 0) }, 0);
            }
            assert_eq!(reader.join().expect("reader thread"), TID);
        });
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn copy_bytes_mapped_sizes_and_alignments() {
        let mut src = [0u8; 4096 + 31];
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = ((i * 73) ^ (i >> 3) ^ 0x5A) as u8;
        }
        for &(src_off, dst_off, len) in &[
            (0usize, 0usize, 0usize),
            (0, 0, 1),
            (3, 5, 7),
            (1, 7, 64),
            (13, 2, 255),
            (0, 0, 4096),
            (7, 11, 4096),
        ] {
            let mut dst = [0xCCu8; 4096 + 31];
            let rem = unsafe {
                __zero_os_usercopy_copy_bytes(
                    dst.as_mut_ptr().add(dst_off),
                    src.as_ptr().add(src_off),
                    len,
                )
            };
            assert_eq!(rem, 0, "mapped copy_bytes must return 0 remaining");
            assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
            assert!(dst[..dst_off].iter().all(|&b| b == 0xCC));
            assert!(dst[dst_off + len..].iter().all(|&b| b == 0xCC));
        }
        // Also verify copy_bytes is NOT matched by nofault_access_ip.
        assert!(!nofault_access_ip(
            __zero_os_usercopy_copy_bytes as *const () as usize
        ));
    }

    #[test]
    fn usercopy_scope_binds_cr3_and_fault_state_to_the_running_cpu() {
        let here = current_cpu_id();
        let previous = (here + 1) % USERCOPY_MAX_CPUS;
        // A tracked user CR3 on the previous CPU cannot authorize a fresh copy.
        assert!(UserCopyScope::active_binding(|cpu| cpu == previous).is_none());
        let (cpu, slot) = UserCopyScope::active_binding(|cpu| cpu == here).unwrap();
        assert_eq!(cpu, here);
        assert!(core::ptr::eq(slot, percpu_usercopy_slot(here)));
        assert!(!core::ptr::eq(slot, percpu_usercopy_slot(previous)));
    }

    #[test]
    fn boot_root_guard_rejects_boot_and_untracked_cr3() {
        assert!(!is_user_address_space_active(0, 0));
        assert!(!is_user_address_space_active(0, 0x10_0000));
        assert!(!is_user_address_space_active(0x10_0000, 0));
        assert!(!is_user_address_space_active(0x10_0000, 0x10_0000));
        assert!(is_user_address_space_active(0x20_0000, 0x10_0000));
        // In hosted tests without a tracked user CR3, bulk copies fail closed
        // before attempting any memory access.
        let mut buf = [0u8; 8];
        assert!(copy_from_user_safe(&mut buf, MMAP_MIN_ADDR as *const u8).is_err());
        assert!(copy_to_user_safe(MMAP_MIN_ADDR as *mut u8, &buf).is_err());
    }

    #[test]
    fn validate_user_range_rejects_boundaries_and_overflow() {
        assert!(!validate_user_range(0, 1));
        assert!(!validate_user_range(MMAP_MIN_ADDR - 1, 1));
        assert!(validate_user_range(MMAP_MIN_ADDR, 0));
        assert!(validate_user_range(MMAP_MIN_ADDR, 4096));
        assert!(validate_user_range(USER_SPACE_TOP - 1, 0));
        assert!(!validate_user_range(USER_SPACE_TOP - 1, 1));
        assert!(!validate_user_range(USER_SPACE_TOP, 1));
        assert!(!validate_user_range(USER_SPACE_TOP - 8, 16));
        assert!(!validate_user_range(MMAP_MIN_ADDR, usize::MAX));
    }

    #[test]
    fn usercopy_demand_fault_fallback_and_empty_path_retry_contract() {
        // 1. Range scan returns > 0: saved fault_va fallback is not invoked.
        let mut calls = alloc::vec::Vec::new();
        let res = resolve_user_range_with_last_fault(0x40_0000, 0x2000, 0x40_1234, |base, len| {
            calls.push((base, len));
            2
        });
        assert_eq!(res, 2);
        assert_eq!(calls, alloc::vec![(0x40_0000, 0x2000)]);

        // 2. Range scan returns 0 (e.g. sibling resolved range or single saved fault):
        //    falls back to page-aligned `fault_va` when inside valid user VA space.
        calls.clear();
        let res = resolve_user_range_with_last_fault(0x40_0000, 0x2000, 0x40_1234, |base, len| {
            calls.push((base, len));
            usize::from(base == 0x40_1000 && len == 4096)
        });
        assert_eq!(res, 1);
        assert_eq!(calls, alloc::vec![(0x40_0000, 0x2000), (0x40_1000, 4096)]);

        // Invalid saved fault addresses (0, below MMAP_MIN_ADDR, >= USER_SPACE_TOP) do not retry.
        for bad_va in [0usize, MMAP_MIN_ADDR - 1, USER_SPACE_TOP] {
            calls.clear();
            let res = resolve_user_range_with_last_fault(0x40_0000, 0x1000, bad_va, |b, l| {
                calls.push((b, l));
                0
            });
            assert_eq!(res, 0);
            assert_eq!(calls, alloc::vec![(0x40_0000, 0x1000)]);
        }

        // 3. Fused empty-path copy: read-fault recovery -> write-fault recovery -> Ok(true),
        //    preserving empty-path decision (never re-invoking `attempt_fused` after a write
        //    fault even when overlapping partial writes would have clobbered `path[0]`).
        let mut fused_calls = 0usize;
        let mut dst_calls = 0usize;
        let mut faults = alloc::vec::Vec::new();
        let ok = drive_empty_path_copy_retries(
            144,
            || {
                fused_calls += 1;
                match fused_calls {
                    1 => Err(EmptyPathFastFault::Read),
                    2 => Err(EmptyPathFastFault::Write),
                    _ => Ok(false), // would flip if erroneously re-invoked after Write
                }
            },
            || {
                dst_calls += 1;
                if dst_calls == 1 {
                    Err(())
                } else {
                    Ok(())
                }
            },
            |is_write| {
                faults.push(is_write);
                true
            },
        );
        assert_eq!(ok, Ok(true));
        assert_eq!(fused_calls, 2);
        assert_eq!(dst_calls, 2);
        assert_eq!(faults, alloc::vec![false, true, true]);

        // 4. Non-empty path returns Ok(false) without faulting; invalid range fails closed.
        assert_eq!(
            drive_empty_path_copy_retries(144, || Ok(false), || Ok(()), |_| unreachable!()),
            Ok(false)
        );
        assert_eq!(
            drive_empty_path_copy_retries(
                144,
                || Err(EmptyPathFastFault::InvalidRange),
                || Ok(()),
                |_| unreachable!(),
            ),
            Err(())
        );

        // 5. Unrecoverable read fault, read retry exhaustion, and write retry exhaustion all EFAULT.
        assert_eq!(
            drive_empty_path_copy_retries(
                144,
                || Err(EmptyPathFastFault::Read),
                || Ok(()),
                |is_write| {
                    assert!(!is_write);
                    false
                },
            ),
            Err(())
        );
        let mut read_retries = 0usize;
        assert_eq!(
            drive_empty_path_copy_retries(
                144,
                || Err(EmptyPathFastFault::Read),
                || Ok(()),
                |is_write| {
                    assert!(!is_write);
                    read_retries += 1;
                    true
                },
            ),
            Err(())
        );
        assert_eq!(read_retries, 2);

        let mut write_retries = 0usize;
        assert_eq!(
            drive_empty_path_copy_retries(
                144,
                || Err(EmptyPathFastFault::Write),
                || Err(()),
                |is_write| {
                    assert!(is_write);
                    write_retries += 1;
                    true
                },
            ),
            Err(())
        );
        assert_eq!(write_retries, 4);
    }

    #[test]
    fn lazy_stack_rlimit_check_and_nofault_probe_preserve_stack_grow_flag() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let (_, usable, eager, _) = crate::elf_loader::user_stack_layout();
        // Randomized stack_top below static USER_STACK_TOP by 64 KiB.
        let aslr_top = (crate::elf_loader::USER_STACK_TOP as usize) - 0x1_0000;
        let rlim = 0x2_0000u64; // 128 KiB
        let limit_floor = crate::elf_loader::stack_grow_floor_from(aslr_top, rlim);
        assert!(limit_floor >= usable && limit_floor < eager);
        // Must never underflow and must match `stack_grow_floor_from(stack_top, rlim)`.
        assert!(stack_floor_within_rlimit(aslr_top, limit_floor, rlim));
        assert!(!stack_floor_within_rlimit(
            aslr_top,
            limit_floor - 0x1000,
            rlim
        ));
        assert!(!stack_floor_within_rlimit(aslr_top, usable, rlim));

        // Nested NoFaultProbeScope must clear `stack_grow_needed` while active
        // and restore the outer CPU slot's flag on drop.
        struct Cr3Guard {
            prev_boot: u64,
            prev_cr3: u64,
        }
        impl Drop for Cr3Guard {
            fn drop(&mut self) {
                mm::tlb_shootdown::track_cr3_switch(self.prev_cr3);
                crate::process::swap_boot_cr3_phys_for_test(self.prev_boot);
            }
        }
        let prev_boot = crate::process::swap_boot_cr3_phys_for_test(0x1000_0000);
        let prev_cr3 = mm::tlb_shootdown::current_cpu_cr3();
        let _cr3_guard = Cr3Guard {
            prev_boot,
            prev_cr3,
        };
        mm::tlb_shootdown::track_cr3_switch(0x2000_0000);

        let cpu = current_cpu_id();
        let slot = percpu_usercopy_slot(cpu);
        let saved_grow = slot.stack_grow_needed.swap(true, Ordering::AcqRel);
        let scope = NoFaultProbeScope::enter(usable, 64).expect("enter NoFaultProbeScope");
        assert!(
            !slot.stack_grow_needed.load(Ordering::Acquire),
            "NoFaultProbeScope must clear stack_grow_needed while active"
        );
        drop(scope);
        assert!(
            slot.stack_grow_needed.load(Ordering::Acquire),
            "NoFaultProbeScope::drop must restore outer stack_grow_needed"
        );
        slot.stack_grow_needed.store(saved_grow, Ordering::Release);
    }
}
