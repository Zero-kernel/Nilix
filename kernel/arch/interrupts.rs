//! 中断和异常处理
//!
//! 实现完整的x86_64中断描述符表（IDT）和异常处理器
//!
//! # SMAP 安全 (S-6 fix + V-4 SMP fix)
//!
//! 当中断发生在 STAC 区域（SMAP 临时禁用）时，中断处理器必须立即执行 CLAC
//! 以恢复 SMAP 保护。这防止了攻击者利用中断窗口绕过 SMAP。
//!
//! V-4 fix: 直接读取CR4而非使用全局缓存，确保SMP环境下每个CPU正确检测SMAP状态。
//!
//! # FPU/SSE 安全 (R65-18 fix + R66-7 SMP fix)
//!
//! 硬件中断处理器必须保存/恢复 FPU/SSE 状态，因为：
//! 1. x86-interrupt 调用约定不保存 FPU 寄存器
//! 2. 中断处理器内的代码（如 kprintln!, memcpy）可能使用 SSE 指令
//! 3. 不保存会破坏被中断进程的 FPU 状态
//!
//! FPU save area is now per-CPU to support SMP. Each CPU has its
//! own 512-byte aligned buffer, preventing FPU state corruption when multiple
//! CPUs handle interrupts concurrently.

use crate::apic;
use crate::context_switch;
use crate::gdt;
use crate::ipi;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use cpu_local::{current_cpu, CpuLocal, NO_FPU_OWNER};
use kernel_core::on_scheduler_tick_with_mode_and_delta;
use kernel_core::process::{current_pid, try_with_process_ref_irq, ExceptionExit};
use mm::tlb_shootdown;
use x86_64::instructions::interrupts as x86_interrupts;
use x86_64::registers::control::{Cr0, Cr0Flags};
use x86_64::structures::idt::{
    InterruptDescriptorTable, InterruptStackFrameValue, PageFaultErrorCode,
};

// Observability: Per-CPU counter integration
use trace::counters::{increment_counter, TraceCounter};
// Observability: Watchdog polling for hung-task detection
use trace::watchdog::poll_watchdogs;
// Observability: PC sampling profiler
use trace::profiler::record_pc_sample;

// Serial port for debug output (0x3F8)
const SERIAL_PORT: u16 = 0x3F8;

// ============================================================================
// + R66-7 SMP FIX: Per-CPU FPU/SSE State Save for Interrupt Handlers
// ============================================================================

/// FPU/SIMD/XSAVE 区域大小（832 字节，64B 对齐）
const FXSAVE_SIZE: usize = kernel_core::fpu::FPU_STATE_SIZE;

/// 64-byte-aligned stack buffer for on-demand FPU/XSAVE signal-frame capture.
///
/// The kernel is compiled soft-float (`-mmx,-sse,+soft-float`), so IRQ and
/// exception handlers never clobber hardware x87/SSE/AVX registers. Capturing
/// directly into an aligned out-parameter only when building a user signal frame
/// eliminates redundant `XSAVE`/`XRSTOR` + `CR0.TS` VMEXITs on every timer tick,
/// device IRQ, and IPI, and removes ~1.6 KiB of redundant stack copies.
#[repr(C, align(64))]
struct AlignedFpuBuf([u8; FXSAVE_SIZE]);

impl AlignedFpuBuf {
    #[inline]
    const fn zeroed() -> Self {
        Self([0u8; FXSAVE_SIZE])
    }
}

/// Compatibility no-op. Soft-float IRQ handlers need no per-CPU FPU save slots.
pub fn force_init_irq_cpu_locals() {}

/// Cached indicator that SMAP (`CPUID.07H:EBX[20]` + `CR4.SMAP`) is active on
/// this machine. Set once `Cr4::read()` observes `CR4.SMAP == 1`; since `CLAC`
/// only checks `CPUID.SMAP` (guaranteed across all SMP cores once BSP enforces
/// `require_smap_support()`) and `CPL == 0`, caching avoids a `mov reg, cr4`
/// instruction on every exception, timer tick, device IRQ, and IPI.
static SMAP_ENABLED_CACHE: AtomicBool = AtomicBool::new(false);

/// Clear Direction Flag and AC flag if SMAP is enabled (S-6 fix + R65-17 fix)
///
/// Called at the entry of interrupt handlers to:
/// 1. Clear DF to prevent backwards string operations if user entered with DF=1.
/// 2. Restore SMAP protection in case the interrupt occurred during a STAC region.
#[inline(always)]
fn clac_if_smap() {
    // Always clear Direction Flag to prevent backwards string operations.
    unsafe {
        core::arch::asm!("cld", options(nostack, nomem));
    }

    if SMAP_ENABLED_CACHE.load(Ordering::Relaxed) {
        unsafe {
            core::arch::asm!("clac", options(nostack, nomem));
        }
        return;
    }

    use x86_64::registers::control::{Cr4, Cr4Flags};
    if Cr4::read().contains(Cr4Flags::SUPERVISOR_MODE_ACCESS_PREVENTION) {
        SMAP_ENABLED_CACHE.store(true, Ordering::Relaxed);
        unsafe {
            core::arch::asm!("clac", options(nostack, nomem));
        }
    }
}

// Bounded THR poll before each byte write, matching R155-14.
#[inline(always)]
unsafe fn serial_outb(port: u16, val: u8) {
    const LSR_PORT_OFFSET: u16 = 5;
    const LSR_THR_EMPTY: u8 = 0x20;
    const MAX_WAIT: u32 = 1000;
    let lsr_port = port + LSR_PORT_OFFSET;
    for _ in 0..MAX_WAIT {
        let lsr: u8;
        core::arch::asm!("in al, dx", in("dx") lsr_port, out("al") lsr, options(nomem, nostack));
        if lsr & LSR_THR_EMPTY != 0 {
            break;
        }
    }
    core::arch::asm!(
        "out dx, al",
        in("dx") port,
        in("al") val,
        options(nomem, nostack)
    );
}

/// Write string to serial port (for early debug)
#[allow(dead_code)]
unsafe fn serial_write_str(s: &str) {
    for byte in s.bytes() {
        serial_outb(SERIAL_PORT, byte);
    }
}

/// Write hex value to serial port
#[allow(dead_code)]
unsafe fn serial_write_hex(val: u64) {
    serial_write_str("0x");
    for i in (0..16).rev() {
        let nibble = ((val >> (i * 4)) & 0xF) as u8;
        let c = if nibble < 10 {
            b'0' + nibble
        } else {
            b'a' + nibble - 10
        };
        serial_outb(SERIAL_PORT, c);
    }
}

/// 中断统计信息快照（用于外部查询）
#[derive(Debug, Default, Clone, Copy)]
pub struct InterruptStatsSnapshot {
    pub breakpoint: u64,
    pub page_fault: u64,
    pub double_fault: u64,
    pub general_protection_fault: u64,
    pub invalid_opcode: u64,
    pub divide_error: u64,
    pub overflow: u64,
    pub bound_range_exceeded: u64,
    pub invalid_tss: u64,
    pub segment_not_present: u64,
    pub stack_segment_fault: u64,
    pub alignment_check: u64,
    pub machine_check: u64,
    pub simd_floating_point: u64,
    pub virtualization: u64,
    pub timer: u64,
    pub keyboard: u64,
}

impl InterruptStatsSnapshot {
    pub fn print(&self) {
        klog!(Info, "=== Interrupt Statistics ===");
        klog!(Info, "Exceptions:");
        klog!(Info, "  Breakpoint:       {}", self.breakpoint);
        klog!(Info, "  Page Fault:       {}", self.page_fault);
        klog!(Info, "  Double Fault:     {}", self.double_fault);
        klog!(
            Info,
            "  GP Fault:         {}",
            self.general_protection_fault
        );
        klog!(Info, "  Invalid Opcode:   {}", self.invalid_opcode);
        klog!(Info, "  Divide Error:     {}", self.divide_error);
        klog!(Info, "Hardware Interrupts:");
        klog!(Info, "  Timer:            {}", self.timer);
        klog!(Info, "  Keyboard:         {}", self.keyboard);
    }
}

/// 原子中断统计计数器（用于中断处理程序内部，避免死锁）
struct AtomicInterruptStats {
    breakpoint: AtomicU64,
    page_fault: AtomicU64,
    double_fault: AtomicU64,
    general_protection_fault: AtomicU64,
    invalid_opcode: AtomicU64,
    divide_error: AtomicU64,
    overflow: AtomicU64,
    bound_range_exceeded: AtomicU64,
    invalid_tss: AtomicU64,
    segment_not_present: AtomicU64,
    stack_segment_fault: AtomicU64,
    alignment_check: AtomicU64,
    machine_check: AtomicU64,
    simd_floating_point: AtomicU64,
    virtualization: AtomicU64,
    timer: AtomicU64,
    keyboard: AtomicU64,
}

impl AtomicInterruptStats {
    const fn new() -> Self {
        Self {
            breakpoint: AtomicU64::new(0),
            page_fault: AtomicU64::new(0),
            double_fault: AtomicU64::new(0),
            general_protection_fault: AtomicU64::new(0),
            invalid_opcode: AtomicU64::new(0),
            divide_error: AtomicU64::new(0),
            overflow: AtomicU64::new(0),
            bound_range_exceeded: AtomicU64::new(0),
            invalid_tss: AtomicU64::new(0),
            segment_not_present: AtomicU64::new(0),
            stack_segment_fault: AtomicU64::new(0),
            alignment_check: AtomicU64::new(0),
            machine_check: AtomicU64::new(0),
            simd_floating_point: AtomicU64::new(0),
            virtualization: AtomicU64::new(0),
            timer: AtomicU64::new(0),
            keyboard: AtomicU64::new(0),
        }
    }

    /// 获取当前统计的快照
    fn snapshot(&self) -> InterruptStatsSnapshot {
        let mut breakpoint = self.breakpoint.load(Ordering::Relaxed);
        for counter in &PER_CPU_BREAKPOINT_COUNT {
            breakpoint = breakpoint.saturating_add(counter.0.load(Ordering::Relaxed));
        }
        InterruptStatsSnapshot {
            breakpoint,
            page_fault: self.page_fault.load(Ordering::Relaxed),
            double_fault: self.double_fault.load(Ordering::Relaxed),
            general_protection_fault: self.general_protection_fault.load(Ordering::Relaxed),
            invalid_opcode: self.invalid_opcode.load(Ordering::Relaxed),
            divide_error: self.divide_error.load(Ordering::Relaxed),
            overflow: self.overflow.load(Ordering::Relaxed),
            bound_range_exceeded: self.bound_range_exceeded.load(Ordering::Relaxed),
            invalid_tss: self.invalid_tss.load(Ordering::Relaxed),
            segment_not_present: self.segment_not_present.load(Ordering::Relaxed),
            stack_segment_fault: self.stack_segment_fault.load(Ordering::Relaxed),
            alignment_check: self.alignment_check.load(Ordering::Relaxed),
            machine_check: self.machine_check.load(Ordering::Relaxed),
            simd_floating_point: self.simd_floating_point.load(Ordering::Relaxed),
            virtualization: self.virtualization.load(Ordering::Relaxed),
            timer: self.timer.load(Ordering::Relaxed),
            keyboard: self.keyboard.load(Ordering::Relaxed),
        }
    }
}

/// Cache-line aligned per-CPU `#BP` counter to avoid cross-core atomic RMW
/// contention when multiple CPUs invoke livepatched functions concurrently.
#[repr(C, align(64))]
struct PerCpuBreakpointCounter(AtomicU64);

const BREAKPOINT_STAT_CPUS: usize = 64;
static PER_CPU_BREAKPOINT_COUNT: [PerCpuBreakpointCounter; BREAKPOINT_STAT_CPUS] =
    [const { PerCpuBreakpointCounter(AtomicU64::new(0)) }; BREAKPOINT_STAT_CPUS];

/// 全局原子中断统计（避免中断处理程序中的锁争用）
static INTERRUPT_STATS: AtomicInterruptStats = AtomicInterruptStats::new();

// Terminal CPL0-only EDU profile; no userspace or DMA driver is launched.
#[cfg(feature = "iommu_device_probe")]
static IOMMU_PROBE_IRQS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "iommu_device_probe")]
pub fn iommu_probe_irq_count() -> u64 {
    IOMMU_PROBE_IRQS.load(Ordering::Acquire)
}

#[cfg(feature = "iommu_device_probe")]
extern "C" fn iommu_probe_irq(_frame: &mut InterruptStackFrameValue) {
    IOMMU_PROBE_IRQS.fetch_add(1, Ordering::Release);
    unsafe { crate::apic::lapic_eoi() };
}

// ============================================================================
// Issue #109 §2.1: Unified full-IDT SWAPGS + KPTI naked entry/exit stubs
// ============================================================================
//
// Ring-0 GS-base per-CPU addressing (`gs:[80]` = cpu_id+1, `gs:[88]` = &PerCpuData)
// requires `IA32_GS_BASE == &SYSCALL_PERCPU[cpu]` on EVERY Ring-0 instruction in
// EVERY IDT vector, not just SYSCALL and the timer IRQ.
//
// Two stub families cover all 26 non-timer IDT vectors:
// 1. Normal vectors (CS-RPL-gated): when `CS & 3 != 0` (came from Ring 3), execute
//    `swapgs; lfence` and switch `kpti_user_cr3 -> kpti_kernel_cr3` on entry, and
//    reverse (`kpti_kernel_cr3 -> kpti_user_cr3; swapgs`) before `iretq`. Ring-0
//    entries skip both. Mirrors `timer_interrupt_stub`.
// 2. Paranoid vectors (`#NMI`, `#DB`, `#MC`, `#DF`): can fire inside a `swapgs` or
//    KPTI-switch window where `CS.RPL == 0` while user `GS_BASE` or `user_cr3` is
//    still loaded. Check `IA32_GS_BASE` bit 63 (kernel canonical high-half) and
//    `IA32_KERNEL_GS_BASE` bit 63 via `rdmsr`, saving swap/CR3 state in callee-saved
//    `r12`/`r13`/`r14` across the Rust body call and restoring on exit.
//
// Preconditions:
// - User `IA32_GS_BASE` is enforced `< 0x0000_8000_0000_0000` (bit 63 == 0) by
//   `arch_prctl(ARCH_SET_GS)` and `CR4.FSGSBASE == 0` on BSP and every AP.
// - Kernel `&SYSCALL_PERCPU[cpu]` is always in canonical high-half (bit 63 == 1).

// Check the final CPL3 frame before the KPTI copy, CR3 restore or
// swapgs. Hard IRQs may still use the entry-stack alias, so abandon it
// for the task's private RSP0 before fatal teardown. All GPRs are saved.
macro_rules! check_user_iret {
    ($error_bytes:literal) => {
        concat!(
            "mov rdi, [rsp + {gpr_bytes} + ",
            $error_bytes,
            "]\n",
            "mov rsi, [rsp + {gpr_bytes} + ",
            $error_bytes,
            " + 24]\n",
            "mov rax, rdi\n",
            "or rax, rsi\n",
            "shr rax, 47\n",
            "jz 97f\n",
            "mov rsp, qword ptr gs:[{percpu_kernel_rsp0}]\n",
            "and rsp, -16\n",
            "cld\n",
            "call {bad_return}\n",
            "97:"
        )
    };
}

macro_rules! define_idt_stub_no_err {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                // CS sits at [rsp + IRQ_GPR_FRAME_BYTES + 8] (no hardware error code).
                "mov rax, [rsp + {gpr_bytes} + 8]",
                "test al, 3",
                "jz 1f",
                "swapgs",
                "lfence",
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 1f",
                "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "je 1f",
                "mov cr3, rax",
                "1:",
                // KPTI: if entered from Ring 3 on the user-only per-address-space entry
                // stack (`rsp >= KPTI_USER_ENTRY_STACK_VA_BASE`), relocate the 20-qword
                // frame from its direct-map alias onto this task's private kernel stack.
                "mov rax, {kpti_tramp_va_base}",
                "cmp rsp, rax",
                "jb 15f",
                "mov rsi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rsi, rsi",
                "jz 15f",
                "mov rdi, qword ptr gs:[{percpu_kernel_rsp0}]",
                "test rdi, rdi",
                "jz 15f",
                "sub rsi, {frame_bytes}",
                "sub rdi, {frame_bytes}",
                "mov rax, rdi",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "mov rsp, rax",
                "15:",
                // The optional second argument exposes the same saved GPRs
                // as the paranoid exception stubs, without another stack copy.
                "lea rdi, [rsp + {gpr_bytes}]",
                "mov rsi, rsp",
                "mov rbp, rsp",
                "and rsp, -16",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                "mov rax, [rsp + {gpr_bytes} + 8]",
                "test al, 3",
                "jz 2f",
                "cli",
                check_user_iret!(0),
                // KPTI: copy the 20-qword frame into this address space's private
                // entry-stack slot (direct-map alias) before switching CR3.
                "mov rdi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rdi, rdi",
                "jz 16f",
                "sub rdi, {frame_bytes}",
                "mov rsi, rsp",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "16:",
                "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "test rax, rax",
                "jz 3f",
                "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "je 3f",
                "mov cr3, rax",
                "3:",
                "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
                "je 31f",
                "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "sub rsp, {frame_bytes}",
                "31:",
                "swapgs",
                "2:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                "iretq",
                bad_return = sym crate::syscall::syscall_bad_return,
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                frame_bytes = const IRQ_NO_ERR_FRAME_BYTES,
                frame_qwords = const IRQ_NO_ERR_FRAME_QWORDS,
                kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
                percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
                percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
                percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
                body = sym $body,
            );
        }
    };
}

macro_rules! define_idt_stub_err {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                // Hardware error code is at [rsp + IRQ_GPR_FRAME_BYTES],
                // InterruptStackFrameValue starts at [rsp + IRQ_GPR_FRAME_BYTES + 8],
                // and CS sits at [rsp + IRQ_GPR_FRAME_BYTES + 16].
                "mov rax, [rsp + {gpr_bytes} + 16]",
                "test al, 3",
                "jz 1f",
                "swapgs",
                "lfence",
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 1f",
                "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "je 1f",
                "mov cr3, rax",
                "1:",
                // KPTI: relocate the 21-qword frame from the private entry-stack
                // direct-map alias onto this task's private kernel stack.
                "mov rax, {kpti_tramp_va_base}",
                "cmp rsp, rax",
                "jb 15f",
                "mov rsi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rsi, rsi",
                "jz 15f",
                "mov rdi, qword ptr gs:[{percpu_kernel_rsp0}]",
                "test rdi, rdi",
                "jz 15f",
                "sub rsi, {frame_bytes}",
                "sub rdi, {frame_bytes}",
                "mov rax, rdi",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "mov rsp, rax",
                "15:",
                // rdi = interrupt frame, rsi = error code, rdx = saved GPRs
                "lea rdi, [rsp + {gpr_bytes} + 8]",
                "mov rsi, [rsp + {gpr_bytes}]",
                "mov rdx, rsp",
                "mov rbp, rsp",
                "and rsp, -16",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                "mov rax, [rsp + {gpr_bytes} + 16]",
                "test al, 3",
                "jz 2f",
                "cli",
                check_user_iret!(8),
                // KPTI: copy the 21-qword frame into this address space's private
                // entry-stack slot (direct-map alias) before switching CR3.
                "mov rdi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rdi, rdi",
                "jz 16f",
                "sub rdi, {frame_bytes}",
                "mov rsi, rsp",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "16:",
                "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "test rax, rax",
                "jz 3f",
                "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "je 3f",
                "mov cr3, rax",
                "3:",
                "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
                "je 31f",
                "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "sub rsp, {frame_bytes}",
                "31:",
                "swapgs",
                "2:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                // Discard CPU-pushed error code before IRETQ.
                "add rsp, 8",
                "iretq",
                bad_return = sym crate::syscall::syscall_bad_return,
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                frame_bytes = const IRQ_ERR_FRAME_BYTES,
                frame_qwords = const IRQ_ERR_FRAME_QWORDS,
                kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
                percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
                percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
                percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
                body = sym $body,
            );
        }
    };
}

macro_rules! define_paranoid_idt_stub_no_err {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                // r12d = 1 iff entry executed swapgs; r14d = 1 iff entry switched CR3 (saved in r13).
                "xor r12d, r12d",
                "xor r14d, r14d",
                // Inspect IA32_GS_BASE (0xC0000101) bit 63 (edx bit 31).
                "mov ecx, 0xC0000101",
                "rdmsr",
                "test edx, edx",
                "js 1f",
                // Low-half GS_BASE: check if IA32_KERNEL_GS_BASE (0xC0000102) holds kernel pointer.
                "mov ecx, 0xC0000102",
                "rdmsr",
                "test edx, edx",
                "jns 15f",
                "swapgs",
                "lfence",
                "mov r12d, 1",
                "1:",
                // Kernel GS is active; ensure kernel KPTI CR3 is loaded.
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 2f",
                "mov r13, cr3",
                // Strip CR3 bit 63 (NOFLUSH) when comparing against `mov r13, cr3`
                // (hardware always reads bit 63 as 0 even under CR4.PCIDE=1).
                "mov rdx, rax",
                "btr rdx, 63",
                "cmp r13, rdx",
                "je 2f",
                // Preserve CR3_NOFLUSH (bit 63) on saved `r13` when CR4.PCIDE=1
                // (indicated by bit 63 on `percpu_kpti_kernel_cr3`) so restoring
                // `r13` on exit does not flush the interrupted PCID's TLB.
                "bt rax, 63",
                "jnc 21f",
                "bts r13, 63",
                "21:",
                "mov cr3, rax",
                "mov r14d, 1",
                "2:",
                // KPTI: if a non-IST paranoid exception (e.g. #MC) entered while RSP is on
                // the user-only per-address-space entry stack (`>= KPTI_USER_ENTRY_STACK_VA_BASE`),
                // remap `rsp` to its direct-map alias under `kernel_cr3` preserving exact offset
                // (and set bit 1 of r14d so exit pivots back after restoring CR3).
                "mov rax, {kpti_tramp_va_base}",
                "cmp rsp, rax",
                "jb 15f",
                "mov rcx, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "test rcx, rcx",
                "jz 15f",
                "mov rax, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rax, rax",
                "jz 15f",
                "sub rsp, rcx",
                "add rsp, rax",
                "or r14d, 2",
                "15:",
                "lea rdi, [rsp + {gpr_bytes}]",
                "mov rbp, rsp",
                "and rsp, -16",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                // Paranoid exit: restore CR3 first, then pivot RSP back if remapped, then swapgs.
                "test r14d, 1",
                "jz 3f",
                "mov cr3, r13",
                "3:",
                "test r14d, 2",
                "jz 31f",
                "sub rsp, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "add rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "31:",
                "test r12d, r12d",
                "jz 4f",
                "swapgs",
                "lfence",
                "4:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                "iretq",
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
                percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
                percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                body = sym $body,
            );
        }
    };
}

macro_rules! define_paranoid_idt_stub_err {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                "xor r12d, r12d",
                "xor r14d, r14d",
                "mov r13, cr3",
                "mov ecx, 0xC0000101",
                "rdmsr",
                "test edx, edx",
                "js 1f",
                "mov ecx, 0xC0000102",
                "rdmsr",
                "test edx, edx",
                "jns 2f",
                "swapgs",
                "lfence",
                "mov r12d, 1",
                "1:",
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 2f",
                "mov rdx, rax",
                "btr rdx, 63",
                "cmp r13, rdx",
                "je 2f",
                "mov cr3, rax",
                "mov r14d, 1",
                "2:",
                "lea rdi, [rsp + {gpr_bytes} + 8]",
                "mov rsi, [rsp + {gpr_bytes}]",
                "mov rdx, r13",
                "mov ecx, r14d",
                "shl ecx, 1",
                "or ecx, r12d",
                "mov rbp, rsp",
                "and rsp, -16",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                "test r14d, r14d",
                "jz 3f",
                "mov cr3, r13",
                "3:",
                "test r12d, r12d",
                "jz 4f",
                "swapgs",
                "lfence",
                "4:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                "add rsp, 8",
                "iretq",
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                body = sym $body,
            );
        }
    };
}

// Normal exceptions without hardware error code (#DE/#DB/#BP/#UD/#MF/#XM use paranoid GPR stubs below)
define_idt_stub_no_err!(overflow_stub, overflow_handler);
define_idt_stub_no_err!(bound_range_exceeded_stub, bound_range_exceeded_handler);
define_idt_stub_no_err!(device_not_available_stub, device_not_available_handler);
define_idt_stub_no_err!(virtualization_stub, virtualization_handler);

// Normal exceptions with hardware error code (#PF/#GP/#AC use GPR-preserving stubs below)
define_idt_stub_err!(invalid_tss_stub, invalid_tss_handler);
define_idt_stub_err!(segment_not_present_stub, segment_not_present_handler);
define_idt_stub_err!(stack_segment_fault_stub, stack_segment_fault_handler);

macro_rules! define_idt_stub_err_with_gprs {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                "mov rax, [rsp + {gpr_bytes} + 16]",
                "test al, 3",
                "jz 1f",
                "swapgs",
                "lfence",
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 1f",
                "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "je 1f",
                "mov cr3, rax",
                "1:",
                // KPTI: if entered from Ring 3 on the user-only per-address-space entry
                // stack, relocate the 21-qword frame from its direct-map alias onto this
                // task's private kernel stack so #PF can re-enable interrupts, sleep
                // (userfaultfd/demand-page), or migrate CPUs.
                "mov rax, {kpti_tramp_va_base}",
                "cmp rsp, rax",
                "jb 15f",
                "mov rsi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rsi, rsi",
                "jz 15f",
                "mov rdi, qword ptr gs:[{percpu_kernel_rsp0}]",
                "test rdi, rdi",
                "jz 15f",
                "sub rsi, {frame_bytes}",
                "sub rdi, {frame_bytes}",
                "mov rax, rdi",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "mov rsp, rax",
                "15:",
                // rdi = &mut InterruptStackFrameValue, rsi = error_code, rdx = &mut ParanoidGprFrame
                "lea rdi, [rsp + {gpr_bytes} + 8]",
                "mov rsi, [rsp + {gpr_bytes}]",
                "mov rdx, rsp",
                "mov rbp, rsp",
                "and rsp, -16",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                "mov rax, [rsp + {gpr_bytes} + 16]",
                "test al, 3",
                "jz 2f",
                "cli",
                check_user_iret!(8),
                // KPTI: copy the 21-qword frame into this address space's private
                // entry-stack slot (direct-map alias) before switching CR3.
                "mov rdi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rdi, rdi",
                "jz 16f",
                "sub rdi, {frame_bytes}",
                "mov rsi, rsp",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "16:",
                "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "test rax, rax",
                "jz 3f",
                "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "je 3f",
                "mov cr3, rax",
                "3:",
                "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
                "je 31f",
                "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "sub rsp, {frame_bytes}",
                "31:",
                "swapgs",
                "2:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                "add rsp, 8",
                "iretq",
                bad_return = sym crate::syscall::syscall_bad_return,
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                frame_bytes = const IRQ_ERR_FRAME_BYTES,
                frame_qwords = const IRQ_ERR_FRAME_QWORDS,
                kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
                percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
                percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
                percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
                body = sym $body,
            );
        }
    };
}

define_idt_stub_err_with_gprs!(page_fault_stub, page_fault_handler);
define_idt_stub_err_with_gprs!(
    general_protection_fault_stub,
    general_protection_fault_handler
);
define_idt_stub_err_with_gprs!(alignment_check_stub, alignment_check_handler);

/// Exception and timer stubs use the same 15-register push order.
type ParanoidGprFrame = IrqGprFrame;

macro_rules! define_paranoid_idt_stub_no_err_with_gprs {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                "xor r12d, r12d",
                "xor r14d, r14d",
                "mov ecx, 0xC0000101",
                "rdmsr",
                "test edx, edx",
                "js 1f",
                "mov ecx, 0xC0000102",
                "rdmsr",
                "test edx, edx",
                "jns 2f",
                "swapgs",
                "lfence",
                "mov r12d, 1",
                "1:",
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 2f",
                "mov r13, cr3",
                "mov rdx, rax",
                "btr rdx, 63",
                "cmp r13, rdx",
                "je 2f",
                // Preserve CR3_NOFLUSH (bit 63) on saved `r13` when CR4.PCIDE=1
                // so Ring-0 paranoid exits (e.g. `mov ss; syscall`) never flush
                // the interrupted PCID's TLB.
                "bt rax, 63",
                "jnc 21f",
                "bts r13, 63",
                "21:",
                "mov cr3, rax",
                "mov r14d, 1",
                "2:",
                // KPTI + CVE-2018-8897: relocate Ring-3 `#DE`/`#DB`/`#BP`/`#UD`
                // frames onto this task's private kernel stack so ptrace stops
                // and signal delivery can enable IRQs, sleep, or migrate CPUs:
                //   - If `rsp >= KPTI_USER_ENTRY_STACK_VA_BASE` (non-IST Ring-3
                //     entry on the user-only KPTI entry stack), read from its
                //     direct-map alias `gs:[percpu_kpti_entry_kern_top]`.
                //   - Otherwise, if `CS.RPL != 0` (e.g. Ring-3 `#DB` delivered
                //     on `.bss.kpti` `DEBUG_IST_INDEX` stack), read directly
                //     from `rsp` (already mapped in `kernel_cr3`) and copy onto
                //     `gs:[percpu_kernel_rsp0]` unless already on it.
                // Ring-0 entries (`CS.RPL == 0`, including kprobes and `mov ss;
                // syscall`) stay non-blocking on their entry/IST stack.
                // Preserves r12d/r13/r14d.
                "mov rax, {kpti_tramp_va_base}",
                "cmp rsp, rax",
                "jb 14f",
                "mov rsi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rsi, rsi",
                "jz 15f",
                "sub rsi, {frame_bytes}",
                "jmp 141f",
                "14:",
                "test byte ptr [rsp + {gpr_bytes} + 8], 3",
                "jz 15f",
                "mov rsi, rsp",
                "141:",
                "mov rdi, qword ptr gs:[{percpu_kernel_rsp0}]",
                "test rdi, rdi",
                "jz 15f",
                "sub rdi, {frame_bytes}",
                "cmp rsi, rdi",
                "je 15f",
                "mov rax, rdi",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "mov rsp, rax",
                "15:",
                "lea rdi, [rsp + {gpr_bytes}]",
                "mov rsi, rsp",
                "mov rbp, rsp",
                "and rsp, -16",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                // KPTI: for Ring-3 `#DE`/`#DB`/`#BP`/`#UD` return, refresh `r13`
                // from the current CPU's `percpu_kpti_user_cr3` (preserving
                // `CR3_NOFLUSH` and staying valid across CPU migrations during
                // ptrace stops), then copy the 20-qword frame into this address
                // space's private entry-stack slot (direct-map alias) and set
                // r14d bit 1 so RSP pivots to the user-CR3 VA alias after CR3 restore.
                "mov rax, [rsp + {gpr_bytes} + 8]",
                "test al, 3",
                "jz 16f",
                "cli",
                check_user_iret!(0),
                "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "test rax, rax",
                "jz 161f",
                "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "je 161f",
                "mov r13, rax",
                "or r14d, 1",
                "161:",
                "mov rdi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rdi, rdi",
                "jz 16f",
                "sub rdi, {frame_bytes}",
                "mov rsi, rsp",
                "mov ecx, {frame_qwords}",
                "cld",
                "rep movsq",
                "or r14d, 2",
                "16:",
                "test r14d, 1",
                "jz 3f",
                "mov cr3, r13",
                "3:",
                "test r14d, 2",
                "jz 31f",
                "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "sub rsp, {frame_bytes}",
                "31:",
                "test r12d, r12d",
                "jz 4f",
                "swapgs",
                "lfence",
                "4:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                "iretq",
                bad_return = sym crate::syscall::syscall_bad_return,
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                frame_bytes = const IRQ_NO_ERR_FRAME_BYTES,
                frame_qwords = const IRQ_NO_ERR_FRAME_QWORDS,
                kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
                percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
                percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
                percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
                body = sym $body,
            );
        }
    };
}

// Paranoid / GPR-preserving exceptions: #DE, #DB, #BP, #UD, NMI, #MC (no error code) and #DF (with error code)
define_paranoid_idt_stub_no_err_with_gprs!(divide_error_stub, divide_error_handler);
define_paranoid_idt_stub_no_err_with_gprs!(debug_stub, debug_handler);
define_paranoid_idt_stub_no_err_with_gprs!(breakpoint_stub, breakpoint_handler);
define_paranoid_idt_stub_no_err_with_gprs!(invalid_opcode_stub, invalid_opcode_handler);
define_paranoid_idt_stub_no_err_with_gprs!(x87_floating_point_stub, x87_floating_point_handler);
define_paranoid_idt_stub_no_err_with_gprs!(simd_floating_point_stub, simd_floating_point_handler);
define_paranoid_idt_stub_no_err!(nmi_stub, nmi_handler);
define_paranoid_idt_stub_no_err!(machine_check_stub, machine_check_handler);
define_paranoid_idt_stub_err!(double_fault_stub, double_fault_handler);

/// Hardware IRQ/IPI naked stub with Linux x86-64 `call_on_irqstack` semantics:
/// after saving GPRs and establishing kernel GS + KPTI CR3, switches `RSP` onto
/// this CPU's dedicated 16 KiB `HARDIRQ_STACK` (`gs:[PERCPU_HARDIRQ_STACK_TOP_OFFSET]`)
/// when not already on it (`gs:[PERCPU_HARDIRQ_STACK_IN_USE_OFFSET] == 0`), so
/// hardware interrupts and IPIs never consume the interrupted task's kernel stack.
macro_rules! define_hw_irq_stub {
    ($(#[$meta:meta])* $stub:ident, $body:ident) => {
        $(#[$meta])*
        #[unsafe(naked)]
        #[cfg_attr(target_os = "none", link_section = ".kpti.text")]
        unsafe extern "C" fn $stub() -> ! {
            core::arch::naked_asm!(
                "push rax",
                "push rbx",
                "push rcx",
                "push rdx",
                "push rsi",
                "push rdi",
                "push rbp",
                "push r8",
                "push r9",
                "push r10",
                "push r11",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                // CS sits at [rsp + IRQ_GPR_FRAME_BYTES + 8] (no hardware error code).
                "mov rax, [rsp + {gpr_bytes} + 8]",
                "test al, 3",
                "jz 1f",
                "swapgs",
                "lfence",
                "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "test rax, rax",
                "jz 1f",
                "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "je 1f",
                "mov cr3, rax",
                "1:",
                // KPTI: if entered from Ring 3 on the user-only per-address-space entry
                // stack, remap `rsp` to its direct-map alias under `kernel_cr3` (zero
                // copy: hardware IRQs run with IF=0 on HARDIRQ_STACK and never sleep).
                "mov rax, {kpti_tramp_va_base}",
                "cmp rsp, rax",
                "jb 15f",
                "mov rax, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
                "test rax, rax",
                "jz 15f",
                "sub rax, {frame_bytes}",
                "mov rsp, rax",
                "15:",
                // rdi = &mut InterruptStackFrameValue (lives on the interrupted stack).
                "lea rdi, [rsp + {gpr_bytes}]",
                "mov rbp, rsp",
                // Switch to this CPU's dedicated hardirq stack if initialized & idle.
                "xor r12d, r12d",
                "mov rax, qword ptr gs:[{percpu_hardirq_top}]",
                "test rax, rax",
                "jz 10f",
                "cmp qword ptr gs:[{percpu_hardirq_in_use}], 0",
                "jne 10f",
                "mov qword ptr gs:[{percpu_hardirq_in_use}], 1",
                "mov r12d, 1",
                "mov rsp, rax",
                "jmp 11f",
                "10:",
                "and rsp, -16",
                "11:",
                "cld",
                "call {body}",
                "mov rsp, rbp",
                "test r12d, r12d",
                "jz 12f",
                "mov qword ptr gs:[{percpu_hardirq_in_use}], 0",
                "12:",
                "mov rax, [rsp + {gpr_bytes} + 8]",
                "test al, 3",
                "jz 2f",
                "cli",
                check_user_iret!(0),
                "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
                "test rax, rax",
                "jz 3f",
                "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
                "je 3f",
                "mov cr3, rax",
                "3:",
                "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
                "je 31f",
                "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
                "sub rsp, {frame_bytes}",
                "31:",
                "swapgs",
                "2:",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop r11",
                "pop r10",
                "pop r9",
                "pop r8",
                "pop rbp",
                "pop rdi",
                "pop rsi",
                "pop rdx",
                "pop rcx",
                "pop rbx",
                "pop rax",
                "iretq",
                percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
                bad_return = sym crate::syscall::syscall_bad_return,
                gpr_bytes = const IRQ_GPR_FRAME_BYTES,
                frame_bytes = const IRQ_NO_ERR_FRAME_BYTES,
                kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
                percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
                percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
                percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
                percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
                percpu_hardirq_top = const crate::syscall::PERCPU_HARDIRQ_STACK_TOP_OFFSET,
                percpu_hardirq_in_use = const crate::syscall::PERCPU_HARDIRQ_STACK_IN_USE_OFFSET,
                body = sym $body,
            );
        }
    };
}

// Hardware IRQs & IPIs (all without hardware error code; timer uses timer_interrupt_stub).
// Every normal hardware IRQ/IPI runs on this CPU's dedicated 16 KiB HARDIRQ_STACK.
define_hw_irq_stub!(keyboard_interrupt_stub, keyboard_interrupt_handler);
define_hw_irq_stub!(mouse_interrupt_stub, mouse_interrupt_handler);
define_hw_irq_stub!(
    #[cfg(feature = "iommu_device_probe")]
    iommu_probe_irq_stub,
    iommu_probe_irq
);
define_hw_irq_stub!(serial_interrupt_stub, serial_interrupt_handler);

/// Reschedule IPI (vector 0xFB) two-phase naked stub mirroring `timer_interrupt_stub`
/// (Linux `call_on_irqstack` + `irqentry_exit_to_user_mode`):
/// Phase 1 runs `reschedule_ipi_handler` on `HARDIRQ_STACK`; Phase 2 (when returning
/// to Ring 3, `CS.RPL == 3`) switches back to the task's kernel stack and invokes
/// `timer_irq_exit_user` so cross-CPU wakeup preemption, pending kills, and signal
/// delivery take effect immediately instead of waiting for the next timer tick.
#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text")]
unsafe extern "C" fn reschedule_ipi_stub() -> ! {
    core::arch::naked_asm!(
        "push rax",
        "push rbx",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push rbp",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov rax, [rsp + {gpr_bytes} + 8]",
        "test al, 3",
        "jz 1f",
        "swapgs",
        "lfence",
        "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "test rax, rax",
        "jz 1f",
        "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "je 1f",
        "mov cr3, rax",
        "1:",
        "mov rax, {kpti_tramp_va_base}",
        "cmp rsp, rax",
        "jb 15f",
        "mov rsi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "test rsi, rsi",
        "jz 15f",
        "mov rdi, qword ptr gs:[{percpu_kernel_rsp0}]",
        "test rdi, rdi",
        "jz 15f",
        "sub rsi, {frame_bytes}",
        "sub rdi, {frame_bytes}",
        "mov rax, rdi",
        "mov ecx, {frame_qwords}",
        "cld",
        "rep movsq",
        "mov rsp, rax",
        "15:",
        "lea rdi, [rsp + {gpr_bytes}]",
        "mov rbp, rsp",
        "xor r12d, r12d",
        "mov rax, qword ptr gs:[{percpu_hardirq_top}]",
        "test rax, rax",
        "jz 10f",
        "cmp qword ptr gs:[{percpu_hardirq_in_use}], 0",
        "jne 10f",
        "mov qword ptr gs:[{percpu_hardirq_in_use}], 1",
        "mov r12d, 1",
        "mov rsp, rax",
        "jmp 11f",
        "10:",
        "and rsp, -16",
        "11:",
        "cld",
        "call {hardirq_body}",
        "mov rsp, rbp",
        "test r12d, r12d",
        "jz 12f",
        "mov qword ptr gs:[{percpu_hardirq_in_use}], 0",
        "12:",
        "mov rax, [rsp + {gpr_bytes} + 8]",
        "test al, 3",
        "jz 2f",
        "mov rdi, rsp",
        "lea rsi, [rsp + {gpr_bytes}]",
        "and rsp, -16",
        "cld",
        "call {user_exit_body}",
        "mov rsp, rbp",
        "cli",
        check_user_iret!(0),
        "mov rdi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "test rdi, rdi",
        "jz 16f",
        "sub rdi, {frame_bytes}",
        "mov rsi, rsp",
        "mov ecx, {frame_qwords}",
        "cld",
        "rep movsq",
        "16:",
        "mov rax, [rsp + {gpr_bytes} + 8]",
        "test al, 3",
        "jz 2f",
        "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "test rax, rax",
        "jz 3f",
        "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 3f",
        "mov cr3, rax",
        "3:",
        "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
        "je 31f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
        "sub rsp, {frame_bytes}",
        "31:",
        "swapgs",
        "2:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rbp",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rbx",
        "pop rax",
        "iretq",
        bad_return = sym crate::syscall::syscall_bad_return,
        gpr_bytes = const IRQ_GPR_FRAME_BYTES,
        frame_bytes = const IRQ_NO_ERR_FRAME_BYTES,
        frame_qwords = const IRQ_NO_ERR_FRAME_QWORDS,
        kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
        percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
        percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
        percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_hardirq_top = const crate::syscall::PERCPU_HARDIRQ_STACK_TOP_OFFSET,
        percpu_hardirq_in_use = const crate::syscall::PERCPU_HARDIRQ_STACK_IN_USE_OFFSET,
        hardirq_body = sym reschedule_ipi_handler,
        user_exit_body = sym timer_irq_exit_user,
    );
}
define_hw_irq_stub!(tlb_shootdown_ipi_stub, tlb_shootdown_ipi_handler);
define_hw_irq_stub!(membarrier_ipi_stub, membarrier_ipi_handler);
define_idt_stub_no_err!(panic_ipi_stub, panic_ipi_handler);
define_idt_stub_no_err!(spurious_interrupt_stub, spurious_interrupt_handler);
define_hw_irq_stub!(pmu_overflow_stub, pmu_overflow_handler);
define_hw_irq_stub!(pic_irq7_stub, pic_irq7_handler);
define_hw_irq_stub!(pic_irq15_stub, pic_irq15_handler);

const UNEXPECTED_VECTOR_STUB_STRIDE: usize = 8;

/// Common KPTI/HARDIRQ-safe naked stub for unallocated external vectors
/// (`32..=255`). Entered from `unexpected_vector_stub_table` with the 1-byte
/// sign-extended vector number already pushed onto the stack immediately below
/// the hardware `InterruptStackFrameValue` (identical layout to an error-code
/// exception frame).
#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text")]
unsafe extern "C" fn unexpected_vector_common_stub() -> ! {
    core::arch::naked_asm!(
        "push rax",
        "push rbx",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push rbp",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        // CS sits at [rsp + IRQ_GPR_FRAME_BYTES + 16] (pushed vector occupies +0..+8).
        "mov rax, [rsp + {gpr_bytes} + 16]",
        "test al, 3",
        "jz 1f",
        "swapgs",
        "lfence",
        "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "test rax, rax",
        "jz 1f",
        "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "je 1f",
        "mov cr3, rax",
        "1:",
        // KPTI: if entered from Ring 3 on the user-only per-address-space entry
        // stack, remap `rsp` to its direct-map alias under `kernel_cr3`.
        "mov rax, {kpti_tramp_va_base}",
        "cmp rsp, rax",
        "jb 15f",
        "mov rax, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "test rax, rax",
        "jz 15f",
        "sub rax, {frame_bytes}",
        "mov rsp, rax",
        "15:",
        // rdi = &mut InterruptStackFrameValue, esi = exact delivered vector (32..=255).
        "lea rdi, [rsp + {gpr_bytes} + 8]",
        "movzx esi, byte ptr [rsp + {gpr_bytes}]",
        "mov rbp, rsp",
        // Switch to this CPU's dedicated hardirq stack if initialized & idle.
        "xor r12d, r12d",
        "mov rax, qword ptr gs:[{percpu_hardirq_top}]",
        "test rax, rax",
        "jz 10f",
        "cmp qword ptr gs:[{percpu_hardirq_in_use}], 0",
        "jne 10f",
        "mov qword ptr gs:[{percpu_hardirq_in_use}], 1",
        "mov r12d, 1",
        "mov rsp, rax",
        "jmp 11f",
        "10:",
        "and rsp, -16",
        "11:",
        "cld",
        "call {body}",
        "mov rsp, rbp",
        "test r12d, r12d",
        "jz 12f",
        "mov qword ptr gs:[{percpu_hardirq_in_use}], 0",
        "12:",
        "mov rax, [rsp + {gpr_bytes} + 16]",
        "test al, 3",
        "jz 2f",
        "cli",
        check_user_iret!(8),
        "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "test rax, rax",
        "jz 3f",
        "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 3f",
        "mov cr3, rax",
        "3:",
        "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
        "je 31f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
        "sub rsp, {frame_bytes}",
        "31:",
        "swapgs",
        "2:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rbp",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rbx",
        "pop rax",
        "add rsp, 8",
        "iretq",
        bad_return = sym crate::syscall::syscall_bad_return,
        gpr_bytes = const IRQ_GPR_FRAME_BYTES,
        frame_bytes = const IRQ_ERR_FRAME_BYTES,
        kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
        percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
        percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
        percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_hardirq_top = const crate::syscall::PERCPU_HARDIRQ_STACK_TOP_OFFSET,
        percpu_hardirq_in_use = const crate::syscall::PERCPU_HARDIRQ_STACK_IN_USE_OFFSET,
        body = sym unexpected_vector_handler,
    );
}

/// 224-entry per-vector trampoline table (vectors `32..=255`, 8 bytes per entry)
/// pushing the exact IDT vector number before jumping to `unexpected_vector_common_stub`.
///
/// Defined via `global_asm!` with `.balign 8` strictly BEFORE the exported symbol
/// so the symbol itself is 8-byte aligned in `.kpti.text` (no leading NOP padding
/// between the symbol address and entry 32).
#[cfg(target_os = "none")]
core::arch::global_asm!(
    ".pushsection .kpti.text, \"ax\", @progbits",
    ".balign 8",
    ".globl nilix_unexpected_vector_stub_table",
    ".type nilix_unexpected_vector_stub_table, @function",
    "nilix_unexpected_vector_stub_table:",
    ".set _uvec, 32",
    ".rept 224",
    ".byte 0x6a, _uvec",
    "jmp {common}",
    ".balign 8",
    ".set _uvec, _uvec + 1",
    ".endr",
    ".size nilix_unexpected_vector_stub_table, . - nilix_unexpected_vector_stub_table",
    ".popsection",
    common = sym unexpected_vector_common_stub,
);

#[cfg(not(target_os = "none"))]
core::arch::global_asm!(
    ".pushsection .text, \"ax\", @progbits",
    ".balign 8",
    ".globl nilix_unexpected_vector_stub_table",
    ".type nilix_unexpected_vector_stub_table, @function",
    "nilix_unexpected_vector_stub_table:",
    ".set _uvec, 32",
    ".rept 224",
    ".byte 0x6a, _uvec",
    "jmp {common}",
    ".balign 8",
    ".set _uvec, _uvec + 1",
    ".endr",
    ".size nilix_unexpected_vector_stub_table, . - nilix_unexpected_vector_stub_table",
    ".popsection",
    common = sym unexpected_vector_common_stub,
);

unsafe extern "C" {
    fn nilix_unexpected_vector_stub_table();
}

#[inline]
fn unexpected_vector_stub_addr(vector: u8) -> u64 {
    debug_assert!(vector >= 32);
    let base = nilix_unexpected_vector_stub_table as *const () as usize as u64;
    debug_assert_eq!(base & 7, 0);
    base + ((vector - 32) as u64) * (UNEXPECTED_VECTOR_STUB_STRIDE as u64)
}

// PCI MSI / MSI-X vectors (0x40..0x50): 16 SWAPGS+KPTI-safe naked stubs with
// per-CPU HARDIRQ_STACK switching, SMAP restoration (`clac_if_smap`), and IRQ
// context tracking (soft-float kernel needs no hardware FPU save/restore).
macro_rules! define_msi_irq_entry {
    ($stub:ident, $body:ident, $slot:expr) => {
        extern "C" fn $body(_frame: &mut InterruptStackFrameValue) {
            clac_if_smap();
            current_cpu().irq_enter();
            crate::msi::dispatch_msi_irq($slot);
            current_cpu().irq_exit();
        }
        define_hw_irq_stub!($stub, $body);
    };
}

define_msi_irq_entry!(msi_irq_0_stub, msi_irq_0_handler, 0);
define_msi_irq_entry!(msi_irq_1_stub, msi_irq_1_handler, 1);
define_msi_irq_entry!(msi_irq_2_stub, msi_irq_2_handler, 2);
define_msi_irq_entry!(msi_irq_3_stub, msi_irq_3_handler, 3);
define_msi_irq_entry!(msi_irq_4_stub, msi_irq_4_handler, 4);
define_msi_irq_entry!(msi_irq_5_stub, msi_irq_5_handler, 5);
define_msi_irq_entry!(msi_irq_6_stub, msi_irq_6_handler, 6);
define_msi_irq_entry!(msi_irq_7_stub, msi_irq_7_handler, 7);
define_msi_irq_entry!(msi_irq_8_stub, msi_irq_8_handler, 8);
define_msi_irq_entry!(msi_irq_9_stub, msi_irq_9_handler, 9);
define_msi_irq_entry!(msi_irq_10_stub, msi_irq_10_handler, 10);
define_msi_irq_entry!(msi_irq_11_stub, msi_irq_11_handler, 11);
define_msi_irq_entry!(msi_irq_12_stub, msi_irq_12_handler, 12);
define_msi_irq_entry!(msi_irq_13_stub, msi_irq_13_handler, 13);
define_msi_irq_entry!(msi_irq_14_stub, msi_irq_14_handler, 14);
define_msi_irq_entry!(msi_irq_15_stub, msi_irq_15_handler, 15);

/// 全局中断描述符表，驻留在 `.data.kpti` 使其在用户态 KPTI 页表下始终可读，
/// 避免 Ring-3 中断/异常在切换 CR3 之前查表时触发页错误。
#[cfg_attr(target_os = "none", link_section = ".data.kpti")]
static mut IDT_STORAGE: InterruptDescriptorTable = InterruptDescriptorTable::new();

static IDT_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Populate CPU exception gates (0..32) on `idt`.
unsafe fn populate_exception_idt_entries(idt: &mut InterruptDescriptorTable) {
    // Issue #109 §2.1: ALL IDT entries target naked SWAPGS/KPTI stubs in `.kpti.text`
    // so `IA32_GS_BASE == &SYSCALL_PERCPU[cpu]` holds across every Ring-0 vector.
    // SAFETY: Every stub is a valid naked interrupt/exception entry in `.kpti.text`
    // that saves/restores all 15 GPRs, establishes kernel GS/KPTI CR3 on entry,
    // pops any hardware error code, and exits via IRETQ (or diverges for #DF/#MC).
    // CPU异常处理器 (0-31)
    idt.divide_error
        .set_handler_addr(x86_64::VirtAddr::new(divide_error_stub as u64));
    // `#DB` uses a dedicated IST stack in `.bss.kpti` to mitigate CVE-2018-8897
    // (`MOV SS`/`POP SS` + `SYSCALL` delivering deferred `#DB` at CPL0 with user RSP).
    idt.debug
        .set_handler_addr(x86_64::VirtAddr::new(debug_stub as u64))
        .set_stack_index(gdt::DEBUG_IST_INDEX);
    // NMI uses a dedicated IST stack (in `.bss.kpti`) to prevent stack corruption
    // when NMI fires during other exception handlers or under user CR3.
    idt.non_maskable_interrupt
        .set_handler_addr(x86_64::VirtAddr::new(nmi_stub as u64))
        .set_stack_index(gdt::NMI_IST_INDEX);
    idt.breakpoint
        .set_handler_addr(x86_64::VirtAddr::new(breakpoint_stub as u64))
        .set_privilege_level(x86_64::PrivilegeLevel::Ring3);
    idt.overflow
        .set_handler_addr(x86_64::VirtAddr::new(overflow_stub as u64));
    idt.bound_range_exceeded
        .set_handler_addr(x86_64::VirtAddr::new(bound_range_exceeded_stub as u64));
    idt.invalid_opcode
        .set_handler_addr(x86_64::VirtAddr::new(invalid_opcode_stub as u64));
    idt.device_not_available
        .set_handler_addr(x86_64::VirtAddr::new(device_not_available_stub as u64));

    // 双重错误使用 IST 栈（位于 `.bss.kpti`），防止栈溢出导致三重错误
    idt.double_fault
        .set_handler_addr(x86_64::VirtAddr::new(double_fault_stub as u64))
        .set_stack_index(gdt::DOUBLE_FAULT_IST_INDEX);

    idt.invalid_tss
        .set_handler_addr(x86_64::VirtAddr::new(invalid_tss_stub as u64));
    idt.segment_not_present
        .set_handler_addr(x86_64::VirtAddr::new(segment_not_present_stub as u64));
    idt.stack_segment_fault
        .set_handler_addr(x86_64::VirtAddr::new(stack_segment_fault_stub as u64));
    idt.general_protection_fault
        .set_handler_addr(x86_64::VirtAddr::new(general_protection_fault_stub as u64));
    idt.page_fault
        .set_handler_addr(x86_64::VirtAddr::new(page_fault_stub as u64));
    idt.x87_floating_point
        .set_handler_addr(x86_64::VirtAddr::new(x87_floating_point_stub as u64));
    idt.alignment_check
        .set_handler_addr(x86_64::VirtAddr::new(alignment_check_stub as u64));
    idt.machine_check
        .set_handler_addr(x86_64::VirtAddr::new(machine_check_stub as u64));
    idt.simd_floating_point
        .set_handler_addr(x86_64::VirtAddr::new(simd_floating_point_stub as u64));
    idt.virtualization
        .set_handler_addr(x86_64::VirtAddr::new(virtualization_stub as u64));
}

/// Populate all external interrupt gates (32..=255) on `idt`.
///
/// Every external vector `32..=255` receives at minimum the safe default
/// `unexpected_vector_stub` so no unexpected or spurious vector can ever raise
/// `#NP` (kernel panic at CPL0 or process death at CPL3).
unsafe fn populate_external_idt_entries(idt: &mut InterruptDescriptorTable) {
    // Default safe handler for all external vectors 32..=255 so no unallocated
    // or spurious hardware vector can ever hit a not-present gate (#NP).
    for vector in 32u8..=255u8 {
        idt[vector].set_handler_addr(x86_64::VirtAddr::new(unexpected_vector_stub_addr(vector)));
    }

    // 硬件中断处理器 (32-255)
    // IRQ 0: Timer (also passes &mut IrqGprFrame for preemptive signal delivery)
    idt[32].set_handler_addr(x86_64::VirtAddr::new(timer_interrupt_stub as u64));
    // IRQ 1: Keyboard
    idt[33].set_handler_addr(x86_64::VirtAddr::new(keyboard_interrupt_stub as u64));
    #[cfg(feature = "iommu_device_probe")]
    idt[0x31].set_handler_addr(x86_64::VirtAddr::new(iommu_probe_irq_stub as u64));
    // IRQ 4: Serial COM1
    idt[36].set_handler_addr(x86_64::VirtAddr::new(serial_interrupt_stub as u64));
    // IRQ 7: Master 8259 PIC spurious/LPT1 vector (32 + 7 = 39)
    idt[PIC1_OFFSET + 7].set_handler_addr(x86_64::VirtAddr::new(pic_irq7_stub as u64));
    // IRQ 12: PS/2 Auxiliary Mouse (vector 32 + 12 = 44)
    idt[44].set_handler_addr(x86_64::VirtAddr::new(mouse_interrupt_stub as u64));
    // IRQ 15: Slave 8259 PIC spurious/secondary IDE vector (40 + 7 = 47)
    idt[PIC2_OFFSET + 7].set_handler_addr(x86_64::VirtAddr::new(pic_irq15_stub as u64));

    // PCI MSI / MSI-X vectors (0x40..0x50)
    let msi_stubs: [u64; crate::msi::MSI_VECTOR_COUNT] = [
        msi_irq_0_stub as u64,
        msi_irq_1_stub as u64,
        msi_irq_2_stub as u64,
        msi_irq_3_stub as u64,
        msi_irq_4_stub as u64,
        msi_irq_5_stub as u64,
        msi_irq_6_stub as u64,
        msi_irq_7_stub as u64,
        msi_irq_8_stub as u64,
        msi_irq_9_stub as u64,
        msi_irq_10_stub as u64,
        msi_irq_11_stub as u64,
        msi_irq_12_stub as u64,
        msi_irq_13_stub as u64,
        msi_irq_14_stub as u64,
        msi_irq_15_stub as u64,
    ];
    for (slot, &stub_addr) in msi_stubs.iter().enumerate() {
        idt[crate::msi::MSI_VECTOR_BASE + slot as u8]
            .set_handler_addr(x86_64::VirtAddr::new(stub_addr));
    }

    // IPI handlers (high vectors)
    idt[ipi::IPI_VECTOR_RESCHEDULE]
        .set_handler_addr(x86_64::VirtAddr::new(reschedule_ipi_stub as u64));
    idt[ipi::IPI_VECTOR_TLB_SHOOTDOWN]
        .set_handler_addr(x86_64::VirtAddr::new(tlb_shootdown_ipi_stub as u64));
    idt[ipi::IPI_VECTOR_MEMBARRIER]
        .set_handler_addr(x86_64::VirtAddr::new(membarrier_ipi_stub as u64));
    // Register panic IPI handler (vector 0xFD, moved from 0xFF)
    idt[ipi::IPI_VECTOR_PANIC].set_handler_addr(x86_64::VirtAddr::new(panic_ipi_stub as u64));

    // Register PMU overflow handler (vector 0xF9)
    idt[crate::pmu::PMU_OVERFLOW_VECTOR]
        .set_handler_addr(x86_64::VirtAddr::new(pmu_overflow_stub as u64));
    // LAPIC Spurious Interrupt Vector (SIVR = 0xFF).
    // Per Intel SDM Vol. 3A Section 10.9, spurious interrupts must NOT
    // receive EOI. This handler is intentionally a no-op.
    idt[0xFF].set_handler_addr(x86_64::VirtAddr::new(spurious_interrupt_stub as u64));
}

/// Populate `IDT_STORAGE` once on the BSP before loading IDTR and before SMP.
unsafe fn init_idt_storage() {
    if IDT_INITIALIZED.load(Ordering::Acquire) {
        return;
    }
    let idt = &mut *(&raw mut IDT_STORAGE);
    *idt = InterruptDescriptorTable::new();
    populate_exception_idt_entries(idt);
    populate_external_idt_entries(idt);
    kernel_core::syscall::register_pmu_hw_callbacks(kernel_core::syscall::PmuHwCallbacks {
        arm: crate::pmu::arm_pmu_overflow_irq,
        disarm: crate::pmu::disarm_pmu_overflow_irq,
    });

    IDT_INITIALIZED.store(true, Ordering::Release);
}

/// 初始化中断处理
pub fn init() {
    // 首先初始化 GDT 和 TSS（IDT 的 IST 依赖 TSS）
    gdt::init();

    // 初始化 FPU/SIMD 支持（必须在使用 FXSAVE/FXRSTOR 前）
    context_switch::init_fpu();

    // 初始化 IPI 子系统（注册 TLB shootdown IPI 发送器）
    // 必须在 SMP 启动前调用，以便 TLB shootdown 可以正常工作
    ipi::init();

    // 初始化 8259 PIC，重映射 IRQ 向量避免与 CPU 异常冲突
    unsafe {
        pic_init();
    }

    // 初始化并加载驻留在 `.bss.kpti` 的中断描述符表（必须在初始化硬件中断之前）
    unsafe {
        init_idt_storage();
        (*(&raw const IDT_STORAGE)).load();
    }

    // 初始化串口接收中断（用于 -nographic 模式输入）
    // 注意：必须在 IDT 加载后调用，确保中断处理器已就绪
    unsafe {
        serial_init_interrupt();
    }

    klog_always!("Interrupt Descriptor Table (IDT) loaded");
    klog_always!("  Exception handlers: 20 (double fault uses IST)");
    klog_always!("  Hardware interrupt handlers: 3 (Timer, Keyboard, Serial)");
    if kernel_core::fpu::xsave_enabled() {
        klog_always!(
            "  FPU/SIMD support enabled ({} ready, XCR0=0x{:x})",
            if kernel_core::fpu::xsaveopt_enabled() {
                "XSAVEOPT/XRSTOR"
            } else {
                "XSAVE/XRSTOR"
            },
            kernel_core::fpu::xcr0_mask()
        );
    } else {
        klog_always!("  FPU/SIMD support enabled (FXSAVE/FXRSTOR ready)");
    }
}

/// Load IDT on an Application Processor.
///
/// Called during AP bring-up to load the pre-built IDT.
/// Does not reinitialize PIC or GDT - these are already set up by BSP.
///
/// # Safety
///
/// - Must only be called on APs during SMP bring-up
/// - BSP must have already initialized the IDT
pub unsafe fn load_idt_for_ap() {
    assert!(
        IDT_INITIALIZED.load(Ordering::Acquire),
        "load_idt_for_ap called before BSP initialized IDT_STORAGE"
    );
    (*(&raw const IDT_STORAGE)).load();
}

/// 初始化串口接收中断
///
/// 配置 COM1 (0x3F8) 以触发接收数据中断
///
/// 关键：必须配置 MCR 的 OUT2 位 (bit 3)，否则 UART 中断信号
/// 无法传递到 8259 PIC，导致中断永远不会触发。
unsafe fn serial_init_interrupt() {
    let ier: u16 = SERIAL_PORT + 1; // Interrupt Enable Register
    let fcr: u16 = SERIAL_PORT + 2; // FIFO Control Register
    let lcr: u16 = SERIAL_PORT + 3; // Line Control Register
    let mcr: u16 = SERIAL_PORT + 4; // Modem Control Register

    // 1. 先禁用所有串口中断
    core::arch::asm!("out dx, al", in("dx") ier, in("al") 0x00u8, options(nostack, nomem));

    // 2. 配置 LCR: 8N1 格式 (8 data bits, no parity, 1 stop bit)
    //    确保 DLAB (bit 7) 为 0，这样访问的是 RBR/THR 而非 divisor
    core::arch::asm!("out dx, al", in("dx") lcr, in("al") 0x03u8, options(nostack, nomem));

    // 3. 配置 FCR: 启用 FIFO 并清空 RX/TX 缓冲区
    //    0xC7 = 启用FIFO(1) + 清空RX FIFO(2) + 清空TX FIFO(4) + 14字节触发阈值(0xC0)
    core::arch::asm!("out dx, al", in("dx") fcr, in("al") 0xC7u8, options(nostack, nomem));

    // 4. 配置 MCR: 关键！OUT2 必须设置才能让中断信号到达 PIC
    //    0x0B = DTR(1) + RTS(2) + OUT2(8)
    //    OUT2 是 8250/16550 的中断使能位，控制 IRQ 线是否连接到 PIC
    core::arch::asm!("out dx, al", in("dx") mcr, in("al") 0x0Bu8, options(nostack, nomem));

    // 5. 清空可能残留的接收数据，确保 FIFO 为空（有界循环防止无 COM1 返回 0xFF 时启动挂死）
    for _ in 0..64 {
        let lsr: u8;
        core::arch::asm!("in al, dx", out("al") lsr, in("dx") (SERIAL_PORT + 5), options(nostack, nomem));
        if lsr == 0xFF || (lsr & 0x01) == 0 {
            break;
        }
        // 读取并丢弃数据
        let mut dummy: u8;
        core::arch::asm!("in al, dx", out("al") dummy, in("dx") SERIAL_PORT, options(nostack, nomem));
        let _ = dummy; // Suppress unused warning
    }

    // 6. 读取 IIR 清除可能挂起的中断标识
    let mut iir: u8;
    core::arch::asm!("in al, dx", out("al") iir, in("dx") (SERIAL_PORT + 2), options(nostack, nomem));
    let _ = iir; // Suppress unused warning

    // 注意：不在此处开启 IER，避免在全局中断未启用时积压数据
    // 串口接收中断将由 enable_serial_interrupts() 在 sti 前启用
}

/// 启用串口接收中断
///
/// 应在 IDT 已加载、即将开启全局中断时调用。
/// 这样可以最小化在禁用中断期间积压串口数据的窗口。
pub fn enable_serial_interrupts() {
    let ier: u16 = SERIAL_PORT + 1;
    unsafe {
        // 启用接收数据中断 (IER bit 0)；发送中断 (bit 1) 由 TX 环形缓冲按需置位
        core::arch::asm!("out dx, al", in("dx") ier, in("al") 0x01u8, options(nostack, nomem));
    }
    drivers::vga_buffer::enable_serial_tx_irq();
}

/// 获取中断统计信息
pub fn get_stats() -> InterruptStatsSnapshot {
    INTERRUPT_STATS.snapshot()
}

// ============================================================================
// CPU异常处理器 (0-31)
// ============================================================================

/// Copy only the registers saved by a Ring-3 trap. In particular, RCX and
/// R11 are ordinary GPRs here, not the SYSCALL return RIP and flags.
fn exception_regs(
    frame: &InterruptStackFrameValue,
    gprs: &IrqGprFrame,
    fs_base: u64,
    gs_base: u64,
) -> kernel_core::coredump::CoreRegs {
    use kernel_core::coredump::CoreRegs;
    if frame.code_segment.0 & 3 != 3 {
        return CoreRegs::default();
    }
    CoreRegs {
        r15: gprs.r15,
        r14: gprs.r14,
        r13: gprs.r13,
        r12: gprs.r12,
        rbp: gprs.rbp,
        rbx: gprs.rbx,
        r11: gprs.r11,
        r10: gprs.r10,
        r9: gprs.r9,
        r8: gprs.r8,
        rax: gprs.rax,
        rcx: gprs.rcx,
        rdx: gprs.rdx,
        rsi: gprs.rsi,
        rdi: gprs.rdi,
        orig_rax: u64::MAX,
        rip: frame.instruction_pointer.as_u64(),
        cs: u64::from(frame.code_segment.0),
        eflags: frame.cpu_flags.bits(),
        rsp: frame.stack_pointer.as_u64(),
        ss: u64::from(frame.stack_segment.0),
        fs_base,
        gs_base,
        ..CoreRegs::default()
    }
}

/// Preserve the verified hardware frame on this task's stack until the dump
/// has consumed it, even if blocking exit work migrates to a different CPU.
#[cold]
#[inline(never)]
fn terminate_from_trap(
    frame: &InterruptStackFrameValue,
    gprs: &IrqGprFrame,
    pid: usize,
    reason: ExceptionExit,
) -> ! {
    let (fs_base, gs_base) = crate::syscall::interrupted_user_bases();
    let regs = exception_regs(frame, gprs, fs_base, gs_base);
    kernel_core::process::terminate_user_exception_and_halt(pid, reason, &regs)
}

/// Shared helper for user-mode exception discrimination.
///
/// Checks whether the CPU exception originated from Ring 3 (user-mode) by
/// inspecting the CS RPL (Request Privilege Level) in the saved stack frame.
/// If user-mode with a valid current PID, honors any pending process exit
/// (e.g. a sibling's `exit_group` or deferred kernel kill that cancelled signal
/// delivery) or terminates the whole thread group with `sig` and diverges
/// (`-> !`). Returns `false` if kernel-mode or orphaned Ring 3 (caller should
/// panic).
///
/// This prevents user-triggerable kernel panics across all exception handlers.
/// The CS RPL check is the same technique used by `timer_interrupt_handler`.
///
/// # Arguments
///
/// * `stack_frame` - Saved interrupt stack frame containing CS selector
/// * `sig` - Explicit POSIX signal number (mapped to `128 + sig` exit code)
///
/// # Signals
///
/// | Signal | Number | Exit Code | Exceptions |
/// |--------|--------|-----------|------------|
/// | SIGILL | 4 | 132 | #UD |
/// | SIGTRAP | 5 | 133 | #BP |
/// | SIGBUS | 7 | 135 | #AC |
/// | SIGFPE | 8 | 136 | #DE, #OF, #MF, #XM |
/// | SIGSEGV | 11 | 139 | #BR, #TS, #NP, #SS, #GP |
#[inline]
fn handle_user_exception(
    stack_frame: &InterruptStackFrameValue,
    gprs: &ParanoidGprFrame,
    sig: u8,
) -> bool {
    // CS selector low 2 bits = RPL (Ring Privilege Level).
    // RPL == 3 indicates the exception occurred in user-mode (Ring 3).
    let is_user_mode = (stack_frame.code_segment.0 & 0x3) == 3;
    if !is_user_mode {
        return false;
    }

    // Issue #109 §2.1: the naked IDT entry stub already established kernel GS
    // and the kernel KPTI root on Ring-3 entry; assert rather than double-swapping.
    crate::syscall::assert_kernel_gs_base();
    if let Some(pid) = current_pid() {
        // After terminate_process(), we MUST NOT return to the caller.
        // The x86-interrupt ABI will IRET back to the faulting user instruction,
        // but the process is now Zombie. On SMP, the parent can concurrently reap
        // via waitpid → cleanup_zombie → free_address_space, freeing the CR3 page
        // tables and kernel stack while this CPU is still executing the IRET path.
        // Honor any pending process exit (e.g. a sibling's `exit_group` that
        // cancelled signal delivery) before terminating with explicit `sig`.
        terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(sig));
    }

    // No current PID despite CS.RPL==3: this is a kernel bug (orphaned user-mode
    // context). Fall through to panic rather than silently ignoring.
    false
}

/// Check pending-kill before returning from non-fatal exceptions.
///
/// Some exception handlers (#DB, #BP, #NM) return to user-mode without passing
/// through the syscall-return or timer IRQ pending_kill check points. This helper
/// consumes the flag so cross-CPU exit requests are honored even for threads that
/// trigger these exceptions without making syscalls.
///
/// Must be called at the end of the handler, after all exception-specific work
/// (e.g., FPU state management for #NM) is complete.
#[inline]
fn check_pending_kill_on_exception_return(
    stack_frame: &InterruptStackFrameValue,
    gprs: &ParanoidGprFrame,
) {
    // Only check if returning to user-mode (CS.RPL == 3).
    let returning_to_user = (stack_frame.code_segment.0 & 0x3) == 3;
    if !returning_to_user {
        return;
    }

    if let Some(pid) = current_pid() {
        if let Some(exit_code) = kernel_core::process::take_pending_process_exit(pid) {
            // Issue #109 §2.1: entry stub already established kernel GS + KPTI root.
            crate::syscall::assert_kernel_gs_base();
            terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Pending(exit_code));
        }
    }
}

/// #DE - Divide Error (除法错误)
///
/// Delivers `SIGFPE` (`FPE_INTDIV`) to a user-installed handler when triggered in
/// Ring 3, falling back to group-fatal termination (exit code 136).
extern "C" fn divide_error_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS.divide_error.fetch_add(1, Ordering::Relaxed);
    if (stack_frame.code_segment.0 & 0x3) == 3 {
        if let Some(pid) = kernel_core::process::current_pid() {
            crate::syscall::assert_kernel_gs_base();
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            const FPE_INTDIV: i32 = 1;
            const X86_TRAP_DE: u64 = 0;
            let fault_rip = stack_frame.instruction_pointer.as_u64();
            let outcome = kernel_core::syscall::deliver_forced_trap_signal_on_exception_return(
                pid as u64,
                kernel_core::signal::Signal::SIGFPE,
                FPE_INTDIV,
                X86_TRAP_DE,
                0,
                fault_rip,
                fault_rip,
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(8));
                }
            }
        }
        if handle_user_exception(stack_frame, gprs, 8) {
            return;
        }
    }
    panic!("Divide by zero or division overflow");
}

/// #DB - Debug Exception (调试异常)
///
/// Handles Ring-0 kprobe single-steps, Ring-0 usercopy data-watchpoint hits
/// (resumed cleanly with `RFLAGS.RF`), and Ring-3 hardware breakpoints /
/// watchpoints (`DR0..DR3`) and single-step (`RFLAGS.TF`) traps via `ptrace`.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn debug_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    // Read hardware DR6 and immediately clear it so subsequent `#DB` traps
    // observe only newly triggered status bits.
    let raw_dr6: u64;
    unsafe {
        core::arch::asm!(
            "mov {dr6}, dr6",
            "mov dr6, {zero}",
            dr6 = out(reg) raw_dr6,
            zero = in(reg) 0usize,
            options(nostack, nomem)
        );
    }

    let returning_to_user = (stack_frame.code_segment.0 & 0x3) == 3;
    if !returning_to_user {
        let mut rip = stack_frame.instruction_pointer.as_u64();
        let mut rflags = stack_frame.cpu_flags.bits();
        // A watchpoint alone does not establish that the displaced instruction stepped.
        if raw_dr6 & (1 << 14) != 0
            && kernel_core::probes::handle_kprobe_singlestep(&mut rip, &mut rflags)
        {
            stack_frame.instruction_pointer = x86_64::VirtAddr::new(rip);
            stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(rflags);
        } else {
            // Non-kprobe Ring-0 `#DB`: covers both Ring-0 `usercopy` hitting a
            // task's Ring-3 data watchpoint (`raw_dr6 & 0x0f != 0`) and deferred
            // `MOV SS; SYSCALL` (CVE-2018-8897, which can deliver DR6.B0..B3
            // together with `TF = 1`). Clear non-kprobe `TF` and arm DR scrub if
            // clean (no-op when `dr_dirty == DR_STATE_USER_ACTIVE`), and set
            // `RF` whenever a hardware breakpoint bit fired so the interrupted
            // instruction completes cleanly without re-faulting.
            crate::syscall::mark_debug_regs_dirty();
            if !kernel_core::probes::at_kprobe_xol_start(rip) {
                stack_frame
                    .cpu_flags
                    .remove(x86_64::registers::rflags::RFlags::TRAP_FLAG);
            }
            if (raw_dr6 & 0x0f) != 0 {
                stack_frame
                    .cpu_flags
                    .insert(x86_64::registers::rflags::RFlags::RESUME_FLAG);
            }
        }
        return;
    }

    // Complete any pending Ring-3 uprobe XOL step (`DR6.BS` bit 14 or trap-class
    // data watchpoint `DR6.B0..B3`) before ptrace `#DB` handling so `PTRACE_SINGLESTEP`
    // and data watchpoints observe the architectural continuation RIP (`user_va + insn_len`)
    // instead of the internal XOL slot address. Fault-class HW exec breakpoints at `xol_va`
    // do not match `xol_va + insn_len` and leave the step intact.
    if (raw_dr6 & ((1u64 << 14) | 0x0f)) != 0 && kernel_core::probes::has_active_int3_uprobes() {
        if let Some(pid) = kernel_core::process::current_pid() {
            let mut rip = stack_frame.instruction_pointer.as_u64();
            let mut rflags = stack_frame.cpu_flags.bits();
            match kernel_core::probes::handle_uprobe_singlestep(pid as u64, &mut rip, &mut rflags) {
                kernel_core::probes::UprobeStepOutcome::NotHandled => {}
                kernel_core::probes::UprobeStepOutcome::Handled => {
                    if rip < 0x0000_8000_0000_0000 {
                        stack_frame.instruction_pointer = x86_64::VirtAddr::new(rip);
                    }
                    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                        (rflags & crate::syscall::RFLAGS_USER_MASK) | 0x202,
                    );
                    if (raw_dr6 & 0x0f) == 0 {
                        check_pending_kill_on_exception_return(stack_frame, gprs);
                        return;
                    }
                }
                kernel_core::probes::UprobeStepOutcome::HandledForwardToPtrace => {
                    if rip < 0x0000_8000_0000_0000 {
                        stack_frame.instruction_pointer = x86_64::VirtAddr::new(rip);
                    }
                    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                        (rflags & crate::syscall::RFLAGS_USER_MASK) | 0x202,
                    );
                }
            }
        }
    }

    // Turn a Ring-3 hardware breakpoint/watchpoint (`DR0..DR3`) or
    // `PTRACE_SINGLESTEP` (`TF`) `#DB` trap into a waitable ptrace SIGTRAP stop
    // while preserving true user `RCX`/`R11` GPRs independently of `RIP`/`RFLAGS`.
    if kernel_core::process::active_ptrace_count() > 0
        || (stack_frame.cpu_flags.bits() & 0x100) != 0
        || (raw_dr6 & 0x0f) != 0
    {
        let mut frame = kernel_core::SyscallFrame {
            rax: gprs.rax,
            rcx: gprs.rcx,
            rdx: gprs.rdx,
            rbx: gprs.rbx,
            rsp: stack_frame.stack_pointer.as_u64(),
            rbp: gprs.rbp,
            rsi: gprs.rsi,
            rdi: gprs.rdi,
            r8: gprs.r8,
            r9: gprs.r9,
            r10: gprs.r10,
            r11: gprs.r11,
            r12: gprs.r12,
            r13: gprs.r13,
            r14: gprs.r14,
            r15: gprs.r15,
        };
        let mut rip = stack_frame.instruction_pointer.as_u64();
        let mut rflags = stack_frame.cpu_flags.bits();
        // Enable IRQs before acquiring blocking PROCESS_TABLE/Process/sigactions
        // locks inside `handle_ptrace_debug_trap` so SMP TLB shootdown IPIs can
        // never AB-BA deadlock against a spinning CPU with IF == 0 (Ring-3 frame
        // was already relocated from `#DB` IST onto this task's kernel stack).
        x86_64::instructions::interrupts::enable();
        let db_ptrace_outcome = kernel_core::syscall::handle_ptrace_debug_trap(
            raw_dr6,
            &mut frame,
            &mut rip,
            &mut rflags,
        );
        x86_64::instructions::interrupts::disable();
        match db_ptrace_outcome {
            kernel_core::syscall::PtraceTrapOutcome::NotHandled => {}
            outcome @ (kernel_core::syscall::PtraceTrapOutcome::Resumed
            | kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler) => {
                gprs.rax = frame.rax;
                gprs.rcx = frame.rcx;
                gprs.rdx = frame.rdx;
                gprs.rbx = frame.rbx;
                gprs.rbp = frame.rbp;
                gprs.rsi = frame.rsi;
                gprs.rdi = frame.rdi;
                gprs.r8 = frame.r8;
                gprs.r9 = frame.r9;
                gprs.r10 = frame.r10;
                gprs.r11 = frame.r11;
                gprs.r12 = frame.r12;
                gprs.r13 = frame.r13;
                gprs.r14 = frame.r14;
                gprs.r15 = frame.r15;
                // Sanitize return RIP/RSP/RFLAGS before returning to Ring 3,
                // preserving `RFLAGS.RF` (bit 16) locally for hardware exec
                // breakpoint resumption without weakening `RFLAGS_USER_MASK`.
                set_ptrace_return(stack_frame, rip, frame.rsp);
                let rf_bit = rflags & (1u64 << 16);
                stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                    (rflags & crate::syscall::RFLAGS_USER_MASK) | rf_bit | 0x202,
                );
                if matches!(
                    outcome,
                    kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler
                ) {
                    deliver_approved_handler_on_exception_return(stack_frame, gprs, None);
                }
            }
            kernel_core::syscall::PtraceTrapOutcome::Fatal(pid, code) => {
                terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Pending(code));
            }
        }
    }

    // 调试异常：静默处理
    // Check pending_kill before returning to user-mode.
    check_pending_kill_on_exception_return(stack_frame, gprs);
}

#[inline]
fn is_valid_ptrace_return(rip: u64, rsp: u64) -> bool {
    (rip | rsp) < kernel_core::USER_SPACE_TOP as u64
}

fn set_ptrace_return(frame: &mut InterruptStackFrameValue, rip: u64, rsp: u64) {
    if !is_valid_ptrace_return(rip, rsp) {
        crate::syscall::syscall_bad_return(rip, rsp);
    }
    frame.instruction_pointer = x86_64::VirtAddr::new(rip);
    frame.stack_pointer = x86_64::VirtAddr::new(rsp);
}

/// #NMI - Non-Maskable Interrupt (不可屏蔽中断)
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn nmi_handler(stack_frame: &mut InterruptStackFrameValue) {
    // NMI delivery does not reliably clear RFLAGS.IF and bypasses
    // the ordinary IRQ nesting counter. Account it explicitly so KCOV's
    // task-context admission rejects every NMI before a CPU pin or mutex probe.
    cpu_local::nmi_enter();
    clac_if_smap();
    let cpu = cpu_local::current_cpu_id();
    if cpu < 64 && (KEXEC_HALT_NMI_MASK.load(Ordering::Acquire) & (1u64 << cpu)) != 0 {
        x86_interrupts::disable();
        mark_current_cpu_halted();
        loop {
            x86_64::instructions::hlt();
        }
    }
    // NMI cannot sleep or abandon its IST stack. Complete IRET with a
    // canonical frame and let the reserved guard page fault in user mode.
    if stack_frame.code_segment.0 & 3 != 0
        && (stack_frame.instruction_pointer.as_u64() | stack_frame.stack_pointer.as_u64())
            >= kernel_core::USER_SPACE_TOP as u64
    {
        stack_frame.instruction_pointer =
            x86_64::VirtAddr::new(kernel_core::USER_SPACE_TOP as u64 - 4096);
        stack_frame.stack_pointer = x86_64::VirtAddr::zero();
    }
    cpu_local::nmi_exit();
}

/// Apply a signal-handler redirect returned by `try_deliver_signal_on_irq_return`
/// or `try_deliver_forced_sigtrap_on_irq_return` onto a `ParanoidGprFrame` + ISF
/// (installing x86-64 ABI argument registers `rdi`/`rsi`/`rdx`, `rax = 0`, RIP,
/// RSP, and sanitized RFLAGS). The signal commit has already initialized
/// the handler's FPU environment under the interrupted task's PCB lock.
fn apply_paranoid_sig_redirect(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
    redir: kernel_core::syscall::IrqSignalRedirect,
) {
    gprs.rax = 0;
    gprs.rdi = redir.rdi;
    gprs.rsi = redir.rsi;
    gprs.rdx = redir.rdx;
    stack_frame.instruction_pointer = x86_64::VirtAddr::new(redir.handler_rip);
    stack_frame.stack_pointer = x86_64::VirtAddr::new(redir.handler_rsp);
    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_truncate(redir.new_rflags);
}

/// Immediately deliver a tracer-approved caught signal on return from a Ring-3
/// `#DB` or `#BP` exception so no subsequent user instruction executes before
/// the signal handler runs. Runs in task context with IRQs temporarily enabled
/// so lock contention and lazy user-stack growth are handled without deferral.
fn deliver_approved_handler_on_exception_return(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
    fault_ctx: Option<(u64, u64, u64)>,
) {
    if let Some(pid) = kernel_core::process::current_pid() {
        let mut fpu_state = AlignedFpuBuf::zeroed();
        unsafe {
            capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
        }
        let outcome = kernel_core::syscall::deliver_ptrace_handler_on_exception_return(
            pid as u64,
            stack_frame.instruction_pointer.as_u64(),
            stack_frame.stack_pointer.as_u64(),
            stack_frame.cpu_flags.bits(),
            gprs.rax,
            gprs.rbx,
            gprs.rcx,
            gprs.rdx,
            gprs.rsi,
            gprs.rdi,
            gprs.rbp,
            gprs.r8,
            gprs.r9,
            gprs.r10,
            gprs.r11,
            gprs.r12,
            gprs.r13,
            gprs.r14,
            gprs.r15,
            &fpu_state.0,
            fault_ctx,
        );
        x86_64::instructions::interrupts::disable();
        match outcome {
            kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                apply_paranoid_sig_redirect(stack_frame, gprs, redir);
            }
            kernel_core::syscall::ExceptionSignalOutcome::Fatal(code) => {
                terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(code));
            }
            kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {}
        }
    }
}

/// #BP - Breakpoint (断点)
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn breakpoint_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    let cpu_idx = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or(0)
        .min(BREAKPOINT_STAT_CPUS - 1);
    // Pure diagnostic counter. lint-fetch-add: allow
    PER_CPU_BREAKPOINT_COUNT[cpu_idx]
        .0
        .fetch_add(1, Ordering::Relaxed);
    if (stack_frame.code_segment.0 & 3) == 0 {
        // Ring-0 signed livepatch `int3` detour dispatch (mutually exclusive with kprobes).
        if kernel_core::livepatch_ops::has_active_livepatches() {
            if let Some(new_rip) = kernel_core::livepatch_ops::handle_livepatch_breakpoint(
                stack_frame.instruction_pointer.as_u64(),
            ) {
                stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                return;
            }
        }
        // Ring-0 `int3` kprobe dispatch + single-step restore.
        if kernel_core::probes::has_active_int3_kprobes() {
            let regs = kernel_core::probes::ProbePtRegs {
                rdi: gprs.rdi,
                rsi: gprs.rsi,
                rdx: gprs.rdx,
                rcx: gprs.rcx,
                r8: gprs.r8,
                r9: gprs.r9,
                rax: gprs.rax,
                rip: stack_frame.instruction_pointer.as_u64(),
                rsp: stack_frame.stack_pointer.as_u64(),
                rbp: gprs.rbp,
                rbx: gprs.rbx,
                r10: gprs.r10,
                r11: gprs.r11,
                r12: gprs.r12,
                r13: gprs.r13,
                r14: gprs.r14,
                r15: gprs.r15,
            };
            let mut rflags = stack_frame.cpu_flags.bits();
            if let Some(new_rip) = kernel_core::probes::handle_kprobe_breakpoint(
                stack_frame.instruction_pointer.as_u64(),
                &regs,
                &mut rflags,
            ) {
                stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(rflags);
                return;
            }
        }
        return;
    }
    if (stack_frame.code_segment.0 & 3) == 3 {
        // Ring-3 `int3` uprobe dispatch + single-step restore (before ptrace/SIGTRAP).
        if kernel_core::probes::has_active_int3_uprobes() {
            if let Some(pid) = kernel_core::process::current_pid() {
                let regs = kernel_core::probes::ProbePtRegs {
                    rdi: gprs.rdi,
                    rsi: gprs.rsi,
                    rdx: gprs.rdx,
                    rcx: gprs.rcx,
                    r8: gprs.r8,
                    r9: gprs.r9,
                    rax: gprs.rax,
                    rip: stack_frame.instruction_pointer.as_u64(),
                    rsp: stack_frame.stack_pointer.as_u64(),
                    rbp: gprs.rbp,
                    rbx: gprs.rbx,
                    r10: gprs.r10,
                    r11: gprs.r11,
                    r12: gprs.r12,
                    r13: gprs.r13,
                    r14: gprs.r14,
                    r15: gprs.r15,
                };
                let mut rflags = stack_frame.cpu_flags.bits();
                if let Some(new_rip) = kernel_core::probes::handle_uprobe_breakpoint(
                    pid as u64,
                    stack_frame.instruction_pointer.as_u64(),
                    &regs,
                    &mut rflags,
                ) {
                    if new_rip < 0x0000_8000_0000_0000 {
                        stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                    }
                    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                        (rflags & crate::syscall::RFLAGS_USER_MASK) | 0x202,
                    );
                    check_pending_kill_on_exception_return(stack_frame, gprs);
                    return;
                }
            }
        }
        let mut handled_by_ptrace = false;
        if kernel_core::process::active_ptrace_count() > 0 {
            let mut frame = kernel_core::SyscallFrame {
                rax: gprs.rax,
                rcx: gprs.rcx,
                rdx: gprs.rdx,
                rbx: gprs.rbx,
                rsp: stack_frame.stack_pointer.as_u64(),
                rbp: gprs.rbp,
                rsi: gprs.rsi,
                rdi: gprs.rdi,
                r8: gprs.r8,
                r9: gprs.r9,
                r10: gprs.r10,
                r11: gprs.r11,
                r12: gprs.r12,
                r13: gprs.r13,
                r14: gprs.r14,
                r15: gprs.r15,
            };
            let mut rip = stack_frame.instruction_pointer.as_u64();
            let mut rflags = stack_frame.cpu_flags.bits();
            // Enable IRQs before acquiring blocking PROCESS_TABLE/Process/sigactions
            // locks inside `handle_ptrace_breakpoint_trap` so SMP TLB shootdown IPIs
            // never AB-BA deadlock against a spinning CPU with IF == 0.
            x86_64::instructions::interrupts::enable();
            let bp_ptrace_outcome = kernel_core::syscall::handle_ptrace_breakpoint_trap(
                &mut frame,
                &mut rip,
                &mut rflags,
            );
            x86_64::instructions::interrupts::disable();
            match bp_ptrace_outcome {
                kernel_core::syscall::PtraceTrapOutcome::NotHandled => {}
                outcome @ (kernel_core::syscall::PtraceTrapOutcome::Resumed
                | kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler) => {
                    handled_by_ptrace = true;
                    gprs.rax = frame.rax;
                    gprs.rcx = frame.rcx;
                    gprs.rdx = frame.rdx;
                    gprs.rbx = frame.rbx;
                    gprs.rbp = frame.rbp;
                    gprs.rsi = frame.rsi;
                    gprs.rdi = frame.rdi;
                    gprs.r8 = frame.r8;
                    gprs.r9 = frame.r9;
                    gprs.r10 = frame.r10;
                    gprs.r11 = frame.r11;
                    gprs.r12 = frame.r12;
                    gprs.r13 = frame.r13;
                    gprs.r14 = frame.r14;
                    gprs.r15 = frame.r15;
                    set_ptrace_return(stack_frame, rip, frame.rsp);
                    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                        (rflags & crate::syscall::RFLAGS_USER_MASK) | 0x202,
                    );
                    if matches!(
                        outcome,
                        kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler
                    ) {
                        deliver_approved_handler_on_exception_return(stack_frame, gprs, None);
                    }
                }
                kernel_core::syscall::PtraceTrapOutcome::Fatal(pid, code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Pending(code));
                }
            }
        }
        // Untraced Ring-3 `int3`: deliver SIGTRAP (`SI_KERNEL`, zero payload)
        // to an unblocked user handler (blocking locks + stack growth allowed),
        // terminating only on a confirmed fatal disposition or frame failure.
        if !handled_by_ptrace {
            let outcome = if let Some(pid) = kernel_core::process::current_pid() {
                let mut fpu_state = AlignedFpuBuf::zeroed();
                unsafe {
                    capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
                }
                let res = kernel_core::syscall::deliver_forced_sigtrap_on_exception_return(
                    pid as u64,
                    stack_frame.instruction_pointer.as_u64(),
                    stack_frame.stack_pointer.as_u64(),
                    stack_frame.cpu_flags.bits(),
                    gprs.rax,
                    gprs.rbx,
                    gprs.rcx,
                    gprs.rdx,
                    gprs.rsi,
                    gprs.rdi,
                    gprs.rbp,
                    gprs.r8,
                    gprs.r9,
                    gprs.r10,
                    gprs.r11,
                    gprs.r12,
                    gprs.r13,
                    gprs.r14,
                    gprs.r15,
                    &fpu_state.0,
                );
                x86_64::instructions::interrupts::disable();
                res
            } else {
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(133)
            };
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    if let Some(pid) = kernel_core::process::current_pid() {
                        terminate_from_trap(
                            stack_frame,
                            gprs,
                            pid,
                            ExceptionExit::Fatal(exit_code),
                        );
                    }
                    if handle_user_exception(stack_frame, gprs, 5) {
                        return;
                    }
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {}
            }
        }
    }
    // Check pending_kill before returning to user-mode.
    check_pending_kill_on_exception_return(stack_frame, gprs);
}

/// Register exact linker-bounded arch entry/exception sections (`.kpti.text`
/// for naked IDT/syscall stubs and `.noprobe.text` for critical exception
/// handlers `#BP`, `#DB`, `#NMI`, `#PF`, `#DF`, `#MC`, `#GP`, `#UD`) in the
/// kprobe/livepatch blacklist without guessed 4-16 KiB guard spans (P0-4, livepatch-5).
pub fn register_arch_kprobe_blacklist() {
    #[cfg(target_os = "none")]
    {
        extern "C" {
            static kpti_text_start: u8;
            static kpti_text_end: u8;
            static __noprobe_text_start: u8;
            static __noprobe_text_end: u8;
        }
        let kpti_start = core::ptr::addr_of!(kpti_text_start) as usize as u64;
        let kpti_end = core::ptr::addr_of!(kpti_text_end) as usize as u64;
        if kpti_start != 0 && kpti_end > kpti_start {
            kernel_core::probes::register_kprobe_blacklist_range(kpti_start, kpti_end);
        }
        let noprobe_start = core::ptr::addr_of!(__noprobe_text_start) as usize as u64;
        let noprobe_end = core::ptr::addr_of!(__noprobe_text_end) as usize as u64;
        if noprobe_start != 0 && noprobe_end > noprobe_start {
            kernel_core::probes::register_kprobe_blacklist_range(noprobe_start, noprobe_end);
        }
    }
}

/// #OF - Overflow (溢出)
///
/// User-mode overflow terminates process with SIGFPE instead of kernel panic.
extern "C" fn overflow_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS.overflow.fetch_add(1, Ordering::Relaxed);
    // User-mode #OF → terminate process with SIGFPE (128 + 8 = 136)
    if handle_user_exception(stack_frame, gprs, 8) {
        return;
    }
    panic!("Arithmetic overflow");
}

/// #BR - Bound Range Exceeded (边界范围超出)
///
/// User-mode bound violation terminates process with SIGSEGV instead of kernel panic.
extern "C" fn bound_range_exceeded_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS
        .bound_range_exceeded
        .fetch_add(1, Ordering::Relaxed);
    // User-mode #BR → terminate process with SIGSEGV (128 + 11 = 139)
    if handle_user_exception(stack_frame, gprs, 11) {
        return;
    }
    panic!("Bound range exceeded");
}

/// #UD - Invalid Opcode (无效操作码)
///
/// Delivers `SIGILL` (`ILL_ILLOPC`) to a user-installed signal handler when triggered
/// in Ring 3 (allowing runtime ISA probes in `stress-ng`, OpenSSL, OpenJDK, etc. to
/// recover via `sigsetjmp`/`siglongjmp`), falling back to group-fatal termination
/// (exit code 132) when unhandled or blocked.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn invalid_opcode_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS
        .invalid_opcode
        .fetch_add(1, Ordering::Relaxed);
    if (stack_frame.code_segment.0 & 0x3) == 3 {
        if let Some(pid) = kernel_core::process::current_pid() {
            crate::syscall::assert_kernel_gs_base();
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            const ILL_ILLOPC: i32 = 1;
            const X86_TRAP_UD: u64 = 6;
            let fault_rip = stack_frame.instruction_pointer.as_u64();
            let outcome = kernel_core::syscall::deliver_forced_trap_signal_on_exception_return(
                pid as u64,
                kernel_core::signal::Signal::SIGILL,
                ILL_ILLOPC,
                X86_TRAP_UD,
                0,
                fault_rip,
                fault_rip,
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(4));
                }
            }
        }
        if handle_user_exception(stack_frame, gprs, 4) {
            return;
        }
    }
    // Only output RIP/RSP in debug builds to avoid leaking kernel addresses
    #[cfg(debug_assertions)]
    unsafe {
        serial_write_str("\n[#UD] Invalid opcode at RIP=");
        serial_write_hex(stack_frame.instruction_pointer.as_u64());
        serial_write_str(" RSP=");
        serial_write_hex(stack_frame.stack_pointer.as_u64());
        serial_write_str("\n");
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        serial_write_str("\n[#UD]\n");
    }
    panic!("Invalid or undefined opcode");
}

/// #NM - Device Not Available (设备不可用)
///
/// Lazy FPU save/restore implementation.
///
/// This handler is triggered when:
/// 1. CR0.TS is set (by context switch) AND
/// 2. An FPU/SSE/AVX instruction is executed
///
/// The handler:
/// 1. Clears CR0.TS to allow FPU access
/// 2. Saves previous owner's FPU state (if any) to their PCB
/// 3. Restores current process's FPU state (or initializes if never used)
/// 4. Marks current process as FPU owner on this CPU
///
/// This is more efficient than eager save/restore because many processes
/// never use FPU between context switches.
extern "C" fn device_not_available_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &ParanoidGprFrame,
) {
    clac_if_smap();

    // Clear CR0.TS to allow FPU instructions in the handler
    let cr0 = Cr0::read();
    if cr0.contains(Cr0Flags::TASK_SWITCHED) {
        let mut new_cr0 = cr0;
        new_cr0.remove(Cr0Flags::TASK_SWITCHED);
        unsafe { Cr0::write(new_cr0) };
    }

    // Get current process PID
    let current = match current_pid() {
        Some(pid) => pid,
        None => {
            // No current process (early boot or kernel thread).
            // TS is cleared, so FPU will work. No state tracking needed.
            return;
        }
    };

    // Disable interrupts for the ENTIRE handler body to prevent
    // FPU state leakage via nested timer IRQ.
    //
    // VULNERABILITY: The previous code re-enabled IRQs after the transfer
    // closure (line 891) but before the retry-restore check (line 895). A
    // timer IRQ firing in that window could use FPU instructions, clobbering
    // live architectural state (XMM registers holding encryption keys, KASLR
    // cookies, etc.) mid-transfer. This is a CRITICAL privilege escalation
    // vector (cross-process key leakage).
    //
    // FIX: Extend without_interrupts() to cover the retry-restore (lines
    // 895-897) and the pending_kill check (line 900), ensuring NO preemption
    // until FPU ownership is fully settled.
    //
    // SAFETY: The extended IRQ-masked region is acceptable because:
    // 1. The handler is fast (try_lock, not blocking)
    // 2. FPU state is architectural secret data requiring atomic handling
    // 3. The pending_kill check is also fast (lock-free atomic read + optional syscall)
    x86_interrupts::without_interrupts(|| {
        let per_cpu = current_cpu();
        let prev_owner = per_cpu.get_fpu_owner();

        // Fast path: same process re-accessing FPU
        if prev_owner == current {
            per_cpu.set_fpu_owner(current);
            // Check pending_kill after FPU state is settled.
            check_pending_kill_on_exception_return(stack_frame, gprs);
            return;
        }

        // Use try_lock() to avoid deadlock if #NM interrupts code
        // already holding a Process lock.
        // If ANY try_lock fails, abort the transfer and restore
        // CR0.TS below so the faulting instruction retries #NM later.
        // Borrow each owner separately so no ProcessArc can be freed in #NM.
        //
        // IMPORTANT: We must not fxrstor current without first fxsave previous,
        // because that would destroy the previous owner's unsaved live FPU state.

        // Step 1: Save previous owner's FPU state if needed
        let prev_saved = if prev_owner != NO_FPU_OWNER {
            match try_with_process_ref_irq(prev_owner, |prev_proc| {
                if let Some(mut pcb) = prev_proc.try_lock() {
                    let fx_ptr = pcb.context.fx.data.as_mut_ptr();
                    unsafe {
                        kernel_core::fpu::save_fpu_state(fx_ptr);
                    }
                    pcb.fpu_used = true;
                    true
                } else {
                    false // PCB contended - retry
                }
            }) {
                Some(Some(done)) => done,
                Some(None) => {
                    // Process gone
                    per_cpu.clear_fpu_owner_if(prev_owner);
                    true
                }
                None => {
                    // PROCESS_TABLE contended - retry
                    false
                }
            }
        } else {
            true
        };

        // Step 2: Only restore current if we successfully saved previous
        let transfer_complete = if prev_saved {
            match try_with_process_ref_irq(current, |cur_proc| {
                if let Some(mut pcb) = cur_proc.try_lock() {
                    let fx_ptr = pcb.context.fx.data.as_ptr();
                    unsafe {
                        kernel_core::fpu::restore_fpu_state(fx_ptr);
                    }
                    pcb.fpu_used = true;
                    per_cpu.set_fpu_owner(current);
                    true
                } else {
                    false // PCB contended - retry
                }
            }) {
                Some(Some(done)) => done,
                Some(None) => {
                    // Process gone
                    per_cpu.set_fpu_owner(NO_FPU_OWNER);
                    true
                }
                None => {
                    // PROCESS_TABLE contended - retry
                    false
                }
            }
        } else {
            false
        };

        // If ownership transfer failed (try_lock contention), restore
        // CR0.TS so the faulting instruction re-triggers #NM for retry.
        // This retry-restore is now IRQ-masked (was previously unmasked).
        if !transfer_complete {
            unsafe { Cr0::write(cr0) };
        }

        // Check pending_kill after FPU state is settled.
        // This check is now IRQ-masked (was previously unmasked).
        check_pending_kill_on_exception_return(stack_frame, gprs);
    });
}

/// #DF - Double Fault (双重错误)
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn double_fault_handler(
    stack_frame: &mut InterruptStackFrameValue,
    error_code: u64,
    entry_cr3: u64,
    stub_flags: u64,
) -> ! {
    // Immediately restore SMAP protection
    clac_if_smap();

    // Issue #109 §2.1: paranoid #DF stub already established kernel GS + KPTI root
    // regardless of whether #DF originated from Ring 3, Ring 0, or a swapgs window.
    crate::syscall::assert_kernel_gs_base();

    #[cfg(not(feature = "ci_fault_diagnostics"))]
    let _ = (error_code, entry_cr3, stub_flags);

    // Emit detailed register/stack diagnostics lock-free in dedicated CI
    // diagnostic builds (never taking SERIAL_LOCK or dereferencing faulting RSP)
    // and in debug builds; keep production release builds redacted (KASLR).
    #[cfg(feature = "ci_fault_diagnostics")]
    unsafe {
        let cpu = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(cpu_local::current_cpu_id);
        let pid = kernel_core::process::current_pid_on_cpu(cpu).unwrap_or(0);
        let cr2 = x86_64::registers::control::Cr2::read_raw();
        let (cr3_frame, cr3_pcid) = x86_64::registers::control::Cr3::read_raw();
        let cur_cr3 = cr3_frame.start_address().as_u64() | (cr3_pcid as u64);
        let rsp0 = crate::gdt::get_kernel_stack().as_u64();
        let irqtop = crate::gdt::hardirq_stack_top(cpu);
        serial_write_str("\n[DOUBLE FAULT] cpu=");
        serial_write_hex(cpu as u64);
        serial_write_str(" pid=");
        serial_write_hex(pid as u64);
        serial_write_str(" err=");
        serial_write_hex(error_code);
        serial_write_str(" rip=");
        serial_write_hex(stack_frame.instruction_pointer.as_u64());
        serial_write_str(" cs=");
        serial_write_hex(stack_frame.code_segment.0 as u64);
        serial_write_str(" rsp=");
        serial_write_hex(stack_frame.stack_pointer.as_u64());
        serial_write_str(" ss=");
        serial_write_hex(stack_frame.stack_segment.0 as u64);
        serial_write_str(" rflags=");
        serial_write_hex(stack_frame.cpu_flags.bits());
        serial_write_str(" cr2=");
        serial_write_hex(cr2);
        serial_write_str(" entry_cr3=");
        serial_write_hex(entry_cr3);
        serial_write_str(" cr3=");
        serial_write_hex(cur_cr3);
        serial_write_str(" swap=");
        serial_write_hex(stub_flags);
        serial_write_str(" rsp0=");
        serial_write_hex(rsp0);
        serial_write_str(" irqtop=");
        serial_write_hex(irqtop);
        serial_write_str("\n");
    }
    #[cfg(all(debug_assertions, not(feature = "ci_fault_diagnostics")))]
    unsafe {
        serial_write_str("\n[DOUBLE FAULT] RIP=");
        serial_write_hex(stack_frame.instruction_pointer.as_u64());
        serial_write_str(" RSP=");
        serial_write_hex(stack_frame.stack_pointer.as_u64());
        serial_write_str("\n");
    }
    #[cfg(all(not(debug_assertions), not(feature = "ci_fault_diagnostics")))]
    unsafe {
        serial_write_str("\n[DOUBLE FAULT]\n");
    }

    INTERRUPT_STATS.double_fault.fetch_add(1, Ordering::Relaxed);
    panic!("Double fault - system halted");
}

/// #TS - Invalid TSS (无效TSS)
///
/// User-mode #TS terminates the process with SIGSEGV instead of
/// crashing the kernel (mirrors the #GP handler pattern).
extern "C" fn invalid_tss_handler(
    stack_frame: &mut InterruptStackFrameValue,
    _error_code: u64,
    gprs: &ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS.invalid_tss.fetch_add(1, Ordering::Relaxed);
    if handle_user_exception(stack_frame, gprs, 11) {
        return;
    }
    panic!("Invalid Task State Segment");
}

/// #NP - Segment Not Present (段不存在)
///
/// User-mode #NP terminates the process with SIGSEGV instead of
/// crashing the kernel (mirrors the #GP handler pattern).
extern "C" fn segment_not_present_handler(
    stack_frame: &mut InterruptStackFrameValue,
    _error_code: u64,
    gprs: &ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS
        .segment_not_present
        .fetch_add(1, Ordering::Relaxed);
    if handle_user_exception(stack_frame, gprs, 11) {
        return;
    }
    panic!("Segment not present");
}

/// #SS - Stack Segment Fault (栈段错误)
///
/// User-mode #SS terminates the process with SIGSEGV instead of
/// crashing the kernel (mirrors the #GP handler pattern).
extern "C" fn stack_segment_fault_handler(
    stack_frame: &mut InterruptStackFrameValue,
    _error_code: u64,
    gprs: &ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS
        .stack_segment_fault
        .fetch_add(1, Ordering::Relaxed);
    if handle_user_exception(stack_frame, gprs, 11) {
        return;
    }
    panic!("Stack segment fault");
}

/// #GP - General Protection Fault (一般保护错误)
///
/// User-mode #GP (e.g., privileged instructions, non-canonical pointers, unaligned SSE,
/// or UMIP traps) delivers `SIGSEGV` (`SI_KERNEL`) to user handlers when installed,
/// falling back to fatal group termination (exit code 139).
/// Serial output guarded by `#[cfg(debug_assertions)]` to prevent KASLR bypass.
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn general_protection_fault_handler(
    stack_frame: &mut InterruptStackFrameValue,
    error_code: u64,
    gprs: &mut ParanoidGprFrame,
) {
    // Immediately restore SMAP protection
    clac_if_smap();

    INTERRUPT_STATS
        .general_protection_fault
        .fetch_add(1, Ordering::Relaxed);
    // User-mode #GP → deliver SIGSEGV (SI_KERNEL=0x80, trap=13) to user handler,
    // falling back to group-fatal termination (128 + 11 = 139).
    if (stack_frame.code_segment.0 & 0x3) == 3 {
        if let Some(pid) = kernel_core::process::current_pid() {
            crate::syscall::assert_kernel_gs_base();
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            const SI_KERNEL: i32 = 0x80;
            const X86_TRAP_GP: u64 = 13;
            let outcome = kernel_core::syscall::deliver_forced_trap_signal_on_exception_return(
                pid as u64,
                kernel_core::signal::Signal::SIGSEGV,
                SI_KERNEL,
                X86_TRAP_GP,
                error_code,
                0,
                stack_frame.instruction_pointer.as_u64(),
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(11));
                }
            }
        }
        if handle_user_exception(stack_frame, gprs, 11) {
            return;
        }
    }

    // Address-bearing details are enabled only in the dedicated CI image.
    // Use the SMP-aware writer so concurrent CPU faults cannot corrupt records.
    #[cfg(feature = "ci_fault_diagnostics")]
    drivers::vga_buffer::serial_print(format_args!(
        "\n[GPF-DETAIL] cpu={} error={:#018x} rip={:#018x} cs={:#06x} rflags={:#018x}\n",
        cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(cpu_local::current_cpu_id),
        error_code,
        stack_frame.instruction_pointer.as_u64(),
        stack_frame.code_segment.0,
        stack_frame.cpu_flags.bits(),
    ));
    #[cfg(all(debug_assertions, not(feature = "ci_fault_diagnostics")))]
    unsafe {
        serial_write_str("\n[GPF] error=");
        serial_write_hex(error_code);
        serial_write_str(" RIP=");
        serial_write_hex(stack_frame.instruction_pointer.as_u64());
        serial_write_str("\n");
    }
    #[cfg(all(not(debug_assertions), not(feature = "ci_fault_diagnostics")))]
    unsafe {
        serial_write_str("\n[GPF] error=");
        serial_write_hex(error_code);
        serial_write_str("\n");
    }
    panic!("General protection fault");
}

/// arch-4: the fault handler runs with IF clear. Only reopen IRQs for a
/// direct user trap, never for a kernel access (including guarded usercopy,
/// which may have interrupted a lock holder).
fn can_log_user_fault(cs: u16, flags: x86_64::registers::rflags::RFlags) -> bool {
    cs & 3 == 3 && flags.contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
}

/// Check the current CPU's private bucket before enabling IRQs. No other
/// CPU uses this slot, and the check finishes before formatting or I/O.
fn log_user_fault_at(
    limit: &klog::RateLimitState,
    now_ms: u64,
    args: core::fmt::Arguments,
    emit: impl FnOnce(core::fmt::Arguments),
) {
    if let klog::RateLimitDecision::Allow { suppressed_prev } = limit.check_at(now_ms) {
        if suppressed_prev == 0 {
            emit(args);
        } else {
            emit(format_args!(
                "[#PF] {} messages suppressed\n{}",
                suppressed_prev, args
            ));
        }
    }
}

fn emit_user_fault(args: core::fmt::Arguments) {
    // Normal klog drops on TX backpressure, but can still contend for
    // console locks. Keep IRQs enabled throughout the call, then restore
    // the handler's IF=0 contract before resuming fault processing.
    x86_interrupts::enable();
    klog::nonblocking_print(args);
    x86_interrupts::disable();
}

macro_rules! log_user_fault {
    ($frame:expr, $($arg:tt)+) => {{
        if can_log_user_fault($frame.code_segment.0, $frame.cpu_flags) {
            static LIMITS: [klog::RateLimitState; cpu_local::MAX_CPUS] =
                [const { klog::RateLimitState::default_new() }; cpu_local::MAX_CPUS];
            // A blocking fault resolution or ptrace stop can migrate the task.
            let cpu = cpu_local::current_cpu_id();
            log_user_fault_at(
                &LIMITS[cpu],
                kernel_core::time::current_timestamp_ms(),
                format_args!("{}\n", format_args!($($arg)+)),
                emit_user_fault,
            );
        }
    }};
}

/// Release builds trace only unresolved faults. Omit CR2 and RIP here
/// outside the dedicated CI image. Kernel panic diagnostics bypass the
/// user budget even if a fault storm has exhausted it.
fn trace_unresolved_page_fault(
    error_code: PageFaultErrorCode,
    stack_frame: &InterruptStackFrameValue,
    fault_addr: usize,
    cpu: usize,
) {
    #[cfg(any(not(debug_assertions), feature = "ci_fault_diagnostics"))]
    let trace = |args: core::fmt::Arguments| {
        if stack_frame.code_segment.0 & 3 == 3 {
            log_user_fault!(stack_frame, "{}", args);
        } else {
            drivers::vga_buffer::serial_print(format_args!("\n{}\n", args));
        }
    };
    #[cfg(feature = "ci_fault_diagnostics")]
    trace(format_args!(
        "[PF-DETAIL] cpu={} cr2={:#018x} error={:#018x} rip={:#018x} cs={:#06x} rsp={:#018x} rflags={:#018x}",
        cpu,
        fault_addr,
        error_code.bits(),
        stack_frame.instruction_pointer.as_u64(),
        stack_frame.code_segment.0,
        stack_frame.stack_pointer.as_u64(),
        stack_frame.cpu_flags.bits(),
    ));
    #[cfg(all(not(debug_assertions), not(feature = "ci_fault_diagnostics")))]
    trace(format_args!("[PF ENTRY] err={:#018x}", error_code.bits()));
}

/// #PF - Page Fault (页错误)
///
/// 处理缺页异常：
/// 1. COW 缺页：复制页面并恢复执行
/// 2. 容错用户拷贝中的缺页：异常表恢复，向系统调用返回 EFAULT
/// 3. 用户空间缺页（用户态触发）：终止进程
/// 4. 内核空间缺页或内核态触发的用户空间缺页：内核 bug，panic
///
/// # Safety Note
///
/// 区分用户态触发和内核态触发的缺页：
/// - USER_MODE 标志表示 CPU 在 Ring 3 时触发
/// - 内核态访问用户内存的缺页如果在 usercopy 中会被优雅处理
/// - 其他内核态缺页仍会 panic（内核 bug）
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn page_fault_handler(
    stack_frame: &mut InterruptStackFrameValue,
    raw_error_code: u64,
    gprs: &mut ParanoidGprFrame,
) {
    // Immediately restore SMAP protection
    // If this interrupt occurred during a STAC region, AC is set and SMAP is bypassed.
    // We must clear AC before doing anything else to prevent SMAP bypass attacks.
    clac_if_smap();
    let error_code = PageFaultErrorCode::from_bits_truncate(raw_error_code);

    use kernel_core::{exception_table, usercopy};

    /// 用户空间地址上界
    const USER_SPACE_TOP: usize = 0x0000_8000_0000_0000;

    // Capture CR2 before any nested exception could overwrite it.
    let fault_addr_raw = unsafe {
        let mut addr: u64;
        core::arch::asm!("mov {}, cr2", out(reg) addr, options(nomem, nostack));
        addr
    };

    // Debug builds also sample resolved user faults. Kernel faults print
    // their address below only on the panic path.
    #[cfg(debug_assertions)]
    log_user_fault!(
        stack_frame,
        "[PF ENTRY] CR2={:#018x} err={:#018x}",
        fault_addr_raw,
        error_code.bits()
    );

    let cpu = cpu_local::try_current_cpu_id_gs_fast().unwrap_or_else(cpu_local::current_cpu_id);
    INTERRUPT_STATS.page_fault.fetch_add(1, Ordering::Relaxed);
    // Track page faults in per-CPU observability counters
    trace::increment_counter_on_cpu(cpu, TraceCounter::PageFaults, 1);

    // 获取导致缺页的地址
    let fault_addr = fault_addr_raw as usize;

    // PI parity (review D2-1): a futex-word access made under a futex
    // lock never resolves its fault (Linux `pagefault_disable`): take the
    // exception-table fixup at once. The futex code drops its locks, faults
    // the page in and retries, so the COW and demand paths below (PT_LOCK,
    // frame allocation, TLB-shootdown waits) never run under a futex lock.
    let fault_ip = stack_frame.instruction_pointer.as_u64() as usize;
    if !error_code.contains(PageFaultErrorCode::USER_MODE)
        && (usercopy::nofault_usercopy_fault(fault_addr, fault_ip)
            || usercopy::is_probe_access_fault(fault_addr, fault_ip))
    {
        if let Some(fixup_ip) = exception_table::lookup(fault_ip) {
            stack_frame.instruction_pointer = x86_64::VirtAddr::new(fixup_ip as u64);
            return;
        }
    }

    // 检查是否为写入导致的保护违规缺页（可能是 COW）
    // PROTECTION_VIOLATION 表示页面存在但权限不足，区别于页面不存在的情况
    // 必须先处理 COW，因为 usercopy 写入 COW 页面是合法操作
    if error_code.contains(PageFaultErrorCode::CAUSED_BY_WRITE)
        && error_code.contains(PageFaultErrorCode::PROTECTION_VIOLATION)
    {
        if error_code.contains(PageFaultErrorCode::USER_MODE)
            && stack_frame
                .cpu_flags
                .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
        {
            if let Some(pid) = kernel_core::process::current_pid_on_cpu(cpu) {
                match unsafe { kernel_core::userfaultfd::probe_uffd_wp_fault(pid, fault_addr) } {
                    kernel_core::userfaultfd::UffdWpProbe::Matched(uffd) => {
                        x86_64::instructions::interrupts::enable();
                        let res = kernel_core::userfaultfd::handle_userfault_block(
                            pid,
                            uffd,
                            fault_addr & !0xfff,
                            true,
                            true,
                        );
                        x86_64::instructions::interrupts::disable();
                        if res.is_ok() {
                            if let Some(stub_va) = kernel_core::process::try_exec_handoff_stub(pid)
                            {
                                stack_frame.instruction_pointer = x86_64::VirtAddr::new(stub_va);
                                let mut flags = stack_frame.cpu_flags;
                                flags.remove(
                                    x86_64::registers::rflags::RFlags::TRAP_FLAG
                                        | x86_64::registers::rflags::RFlags::ALIGNMENT_CHECK
                                        | x86_64::registers::rflags::RFlags::DIRECTION_FLAG,
                                );
                                stack_frame.cpu_flags = flags;
                            }
                            return;
                        }
                    }
                    kernel_core::userfaultfd::UffdWpProbe::Busy => {
                        mm::tlb_shootdown::drain_from_fault();
                        return;
                    }
                    kernel_core::userfaultfd::UffdWpProbe::Reentry => {
                        panic!(
                            "MM: UFFD_WP page fault reentered while holding PT lock on same CPU"
                        );
                    }
                    kernel_core::userfaultfd::UffdWpProbe::NotWp => {}
                }
            }
        }
        // (review D4): COW resolution works on the active page table and
        // global frame refcounts; the pid only names the task in logs. The
        // deferred IRQ-kill drain writes a dying task's clear-tid word under
        // that task's CR3 and may run from the idle loop with no current task;
        // requiring one left a COW tid word set and its joiner unwoken.
        {
            let pid = kernel_core::process::current_pid().unwrap_or(0);
            // Act on the exact disposition. The previous shape
            // treated every non-success as fatal, so transient page-table
            // contention terminated valid, unrelated writers (cross-process DoS).
            match unsafe { kernel_core::fork::handle_cow_page_fault(pid, fault_addr) } {
                kernel_core::fork::CowFaultResult::Handled => {
                    kernel_core::fork::clear_pf_reclaim_streak(pid, fault_addr);
                    // Track successful COW page fault handling
                    increment_counter(TraceCounter::CowFaults, 1);
                    return; // COW resolved, resume execution
                }
                kernel_core::fork::CowFaultResult::Busy => {
                    // Returning retries the faulting instruction. Ring-3
                    // restores IF=1; guarded usercopy can restore IF=0, so
                    // service shootdown progress explicitly below.
                    let cpu = cpu_local::current_cpu_id();
                    if mm::pt_lock_owner_cpu() == Some(cpu) {
                        panic!(
                            "RF186-6: same-CPU PT_LOCK reentry during COW fault at {:#x} (pid {})",
                            fault_addr, pid
                        );
                    }
                    // A usercopy SMAP guard saves IF=0. Service this CPU's
                    // lock-free shootdown mailbox explicitly before retrying:
                    // the PT_LOCK holder may be waiting for our acknowledgement.
                    // #PF already cleared AC and keeps IRQs disabled, satisfying
                    // the mailbox's single-consumer contract. The pending IPI
                    // will later drain an empty queue and send its normal EOI.
                    mm::tlb_shootdown::drain_from_fault();
                    // Ordinary cross-CPU contention is never user-fatal. Return
                    // through IRETQ so interrupts and scheduling make progress,
                    // then retry the still-read-only instruction without a budget.
                    return;
                }
                kernel_core::fork::CowFaultResult::SwapOutInProgress => {
                    // Swap-out is transiently write-protecting this page (or
                    // just committed a Swap PTE).
                    // - Ring-3 faults retry via IRETQ so timer preemption can
                    //   schedule kswapd/swap-out to finish.
                    // - Guarded Ring-0 usercopy faults (even with IF=1, since
                    //   timer interrupts only preempt on return to Ring-3) MUST
                    //   fall through to the exception-table fixup so usercopy's
                    //   slow path yields explicitly in schedulable context.
                    // - Non-usercopy Ring-0 faults with IF=1 (e.g. deferred
                    //   clear-tid writes with no exception-table entry) retry
                    //   after draining shootdowns.
                    if error_code.contains(PageFaultErrorCode::USER_MODE)
                        || (!usercopy::is_in_usercopy()
                            && stack_frame
                                .cpu_flags
                                .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG))
                    {
                        mm::tlb_shootdown::drain_from_fault();
                        return;
                    }
                }
                kernel_core::fork::CowFaultResult::NotCow => {
                    // Genuinely not a COW page - fall through to normal handling
                }
                kernel_core::fork::CowFaultResult::NeedsReclaim => {
                    if error_code.contains(PageFaultErrorCode::USER_MODE)
                        && stack_frame
                            .cpu_flags
                            .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
                    {
                        x86_64::instructions::interrupts::enable();
                        let reclaimed =
                            kernel_core::fork::reclaim_for_page_fault_bounded(pid, fault_addr);
                        x86_64::instructions::interrupts::disable();
                        if reclaimed {
                            return;
                        }
                        log_user_fault!(
                            stack_frame,
                            "R186-10: COW resolution failed at {:#x} (pid {}): OutOfMemory (reclaim exhausted)",
                            fault_addr,
                            pid
                        );
                    } else if usercopy::is_in_usercopy() {
                        usercopy::mark_usercopy_needs_reclaim();
                    } else {
                        log_user_fault!(
                            stack_frame,
                            "R186-10: COW resolution failed at {:#x} (pid {}): OutOfMemory",
                            fault_addr,
                            pid
                        );
                    }
                }
                kernel_core::fork::CowFaultResult::Fatal(reason) => {
                    // A real COW page we could not resolve. Terminating is
                    // correct, but the reason must be recorded: the previous
                    // code reported allocator exhaustion and refcount
                    // corruption as "not a COW page", making both invisible.
                    log_user_fault!(
                        stack_frame,
                        "R186-10: COW resolution failed at {:#x} (pid {}): {:?}",
                        fault_addr,
                        pid,
                        reason
                    );
                }
            }
        }
    }

    // 【H-26 修复】容错 usercopy：异常表（exception table）EFAULT 语义
    //
    // 如果缺页发生在 usercopy 的受控访问指令上（RIP 命中异常表），将 RIP 重定向到
    // fixup 代码，让 usercopy helper 返回错误，从而让 syscall 返回 EFAULT。
    // demand-install an unfaulted shared-anonymous page. Shared
    // read-only write violations remain ordinary protection faults; only a
    // non-present access reaches this arm. Contention retries through IRETQ,
    // matching the COW fault contract.
    let mut demand_file_sigbus = false;
    if !error_code.contains(PageFaultErrorCode::PROTECTION_VIOLATION) {
        if let Some(pid) = kernel_core::process::current_pid_on_cpu(cpu) {
            let allow_private_demand = error_code.contains(PageFaultErrorCode::USER_MODE)
                || kernel_core::usercopy::is_in_usercopy();
            match unsafe {
                kernel_core::fork::handle_demand_page_fault(
                    pid,
                    fault_addr,
                    error_code.contains(PageFaultErrorCode::CAUSED_BY_WRITE),
                    error_code.contains(PageFaultErrorCode::INSTRUCTION_FETCH),
                    allow_private_demand,
                )
            } {
                kernel_core::fork::SharedFaultResult::Handled => {
                    kernel_core::fork::clear_pf_reclaim_streak(pid, fault_addr);
                    return;
                }
                kernel_core::fork::SharedFaultResult::NeedsSwapIn(swap_pte) => {
                    if error_code.contains(PageFaultErrorCode::USER_MODE)
                        && stack_frame
                            .cpu_flags
                            .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
                    {
                        // All spinlocks have been released and we trapped directly from Ring-3
                        // on the task's normal 16 KiB kernel stack with IF=1.
                        x86_64::instructions::interrupts::enable();
                        let res =
                            kernel_core::swap::handle_swap_in_fault(pid, fault_addr, swap_pte);
                        x86_64::instructions::interrupts::disable();
                        match res {
                            Ok(()) | Err(kernel_core::swap::SwapInError::Retry) => return,
                            Err(kernel_core::swap::SwapInError::Fatal) => {
                                log_user_fault!(
                                    stack_frame,
                                    "MM: swap-in fault failed at {:#x} (pid {})",
                                    fault_addr,
                                    pid
                                );
                            }
                        }
                    }
                }
                kernel_core::fork::SharedFaultResult::NeedsUserfault {
                    uffd,
                    page_va,
                    is_write,
                    is_wp,
                } => {
                    if error_code.contains(PageFaultErrorCode::USER_MODE)
                        && stack_frame
                            .cpu_flags
                            .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
                    {
                        x86_64::instructions::interrupts::enable();
                        let res = kernel_core::userfaultfd::handle_userfault_block(
                            pid, uffd, page_va, is_write, is_wp,
                        );
                        x86_64::instructions::interrupts::disable();
                        if res.is_ok() {
                            if let Some(stub_va) = kernel_core::process::try_exec_handoff_stub(pid)
                            {
                                stack_frame.instruction_pointer = x86_64::VirtAddr::new(stub_va);
                                let mut flags = stack_frame.cpu_flags;
                                flags.remove(
                                    x86_64::registers::rflags::RFlags::TRAP_FLAG
                                        | x86_64::registers::rflags::RFlags::ALIGNMENT_CHECK
                                        | x86_64::registers::rflags::RFlags::DIRECTION_FLAG,
                                );
                                stack_frame.cpu_flags = flags;
                            }
                            return;
                        }
                    }
                }
                kernel_core::fork::SharedFaultResult::NeedsElfDemand {
                    page_base,
                    mm_exec_gen,
                } => {
                    if error_code.contains(PageFaultErrorCode::USER_MODE)
                        && stack_frame
                            .cpu_flags
                            .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
                    {
                        let is_write = error_code.contains(PageFaultErrorCode::CAUSED_BY_WRITE);
                        let is_exec = error_code.contains(PageFaultErrorCode::INSTRUCTION_FETCH);
                        x86_64::instructions::interrupts::enable();
                        let res = kernel_core::fork::handle_elf_demand_page_fault(
                            pid,
                            page_base,
                            mm_exec_gen,
                            is_write,
                            is_exec,
                        );
                        if matches!(
                            res,
                            Err(kernel_core::fork::ElfDemandFaultError::Interrupted)
                        ) {
                            // Backing I/O throttle wait aborted due to pending fatal signal,
                            // exec handoff, or ptrace stop. Classify atomically under one PCB
                            // guard while IF=1 rather than racing separate exit/SIGKILL checks.
                            use kernel_core::process::DemandFaultInterruptAction;
                            match kernel_core::process::classify_demand_fault_interrupt(pid) {
                                DemandFaultInterruptAction::PendingExit(exit_code) => {
                                    crate::syscall::assert_kernel_gs_base();
                                    terminate_from_trap(
                                        stack_frame,
                                        gprs,
                                        pid,
                                        ExceptionExit::Pending(exit_code),
                                    );
                                }
                                DemandFaultInterruptAction::Sigkill => {
                                    crate::syscall::assert_kernel_gs_base();
                                    terminate_from_trap(
                                        stack_frame,
                                        gprs,
                                        pid,
                                        ExceptionExit::Fatal(128 + 9),
                                    );
                                }
                                DemandFaultInterruptAction::ExecHandoff(stub_va) => {
                                    x86_64::instructions::interrupts::disable();
                                    stack_frame.instruction_pointer =
                                        x86_64::VirtAddr::new(stub_va);
                                    let mut flags = stack_frame.cpu_flags;
                                    flags.remove(
                                        x86_64::registers::rflags::RFlags::TRAP_FLAG
                                            | x86_64::registers::rflags::RFlags::ALIGNMENT_CHECK
                                            | x86_64::registers::rflags::RFlags::DIRECTION_FLAG,
                                    );
                                    stack_frame.cpu_flags = flags;
                                }
                                DemandFaultInterruptAction::PtraceStop => {
                                    // Deliver pending ptrace stop directly at this IF=1 user
                                    // exception safe point using the saved user frame so the
                                    // tracee never spin-faults on the unmapped instruction.
                                    let mut frame = kernel_core::SyscallFrame {
                                        rax: gprs.rax,
                                        rcx: gprs.rcx,
                                        rdx: gprs.rdx,
                                        rbx: gprs.rbx,
                                        rsp: stack_frame.stack_pointer.as_u64(),
                                        rbp: gprs.rbp,
                                        rsi: gprs.rsi,
                                        rdi: gprs.rdi,
                                        r8: gprs.r8,
                                        r9: gprs.r9,
                                        r10: gprs.r10,
                                        r11: gprs.r11,
                                        r12: gprs.r12,
                                        r13: gprs.r13,
                                        r14: gprs.r14,
                                        r15: gprs.r15,
                                    };
                                    let mut rip = stack_frame.instruction_pointer.as_u64();
                                    let mut rflags = stack_frame.cpu_flags.bits();
                                    let mut ptrace_deliver_handler = false;
                                    match kernel_core::syscall::handle_ptrace_irq_stop(
                                        &mut frame,
                                        &mut rip,
                                        &mut rflags,
                                    ) {
                                        kernel_core::syscall::PtraceTrapOutcome::NotHandled => {}
                                        outcome
                                        @ (kernel_core::syscall::PtraceTrapOutcome::Resumed
                                        | kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler) =>
                                        {
                                            gprs.rax = frame.rax;
                                            gprs.rcx = frame.rcx;
                                            gprs.rdx = frame.rdx;
                                            gprs.rbx = frame.rbx;
                                            gprs.rbp = frame.rbp;
                                            gprs.rsi = frame.rsi;
                                            gprs.rdi = frame.rdi;
                                            gprs.r8 = frame.r8;
                                            gprs.r9 = frame.r9;
                                            gprs.r10 = frame.r10;
                                            gprs.r11 = frame.r11;
                                            gprs.r12 = frame.r12;
                                            gprs.r13 = frame.r13;
                                            gprs.r14 = frame.r14;
                                            gprs.r15 = frame.r15;
                                            set_ptrace_return(stack_frame, rip, frame.rsp);
                                            stack_frame.cpu_flags =
                                                x86_64::registers::rflags::RFlags::from_bits_retain(
                                                    (rflags & crate::syscall::RFLAGS_USER_MASK)
                                                        | 0x202,
                                                );
                                            if matches!(
                                                outcome,
                                                kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler
                                            ) {
                                                ptrace_deliver_handler = true;
                                            }
                                        }
                                        kernel_core::syscall::PtraceTrapOutcome::Fatal(
                                            fpid,
                                            code,
                                        ) => {
                                            crate::syscall::assert_kernel_gs_base();
                                            terminate_from_trap(stack_frame, gprs, fpid, ExceptionExit::Pending(code));
                                        }
                                    }
                                    // Re-check for fatal exit / SIGKILL / exec handoff posted
                                    // while stopped in the tracer.
                                    match kernel_core::process::classify_demand_fault_interrupt(pid)
                                    {
                                        DemandFaultInterruptAction::PendingExit(exit_code) => {
                                            crate::syscall::assert_kernel_gs_base();
                                            terminate_from_trap(
                                                stack_frame,
                                                gprs,
                                                pid,
                                                ExceptionExit::Pending(exit_code),
                                            );
                                        }
                                        DemandFaultInterruptAction::Sigkill => {
                                            crate::syscall::assert_kernel_gs_base();
                                            terminate_from_trap(
                                                stack_frame,
                                                gprs,
                                                pid,
                                                ExceptionExit::Fatal(128 + 9),
                                            );
                                        }
                                        DemandFaultInterruptAction::ExecHandoff(stub_va) => {
                                            x86_64::instructions::interrupts::disable();
                                            stack_frame.instruction_pointer =
                                                x86_64::VirtAddr::new(stub_va);
                                            let mut flags = stack_frame.cpu_flags;
                                            flags.remove(
                                                x86_64::registers::rflags::RFlags::TRAP_FLAG
                                                    | x86_64::registers::rflags::RFlags::ALIGNMENT_CHECK
                                                    | x86_64::registers::rflags::RFlags::DIRECTION_FLAG,
                                            );
                                            stack_frame.cpu_flags = flags;
                                            return;
                                        }
                                        DemandFaultInterruptAction::PtraceStop
                                        | DemandFaultInterruptAction::ReturnToUser => {}
                                    }
                                    if ptrace_deliver_handler {
                                        let mut fpu_state = AlignedFpuBuf::zeroed();
                                        x86_64::instructions::interrupts::disable();
                                        unsafe {
                                            capture_exception_sigframe_fpu_and_enable_irqs(
                                                pid,
                                                &mut fpu_state,
                                            );
                                        }
                                        let outcome =
                                            kernel_core::syscall::deliver_ptrace_handler_on_exception_return(
                                                pid as u64,
                                                stack_frame.instruction_pointer.as_u64(),
                                                stack_frame.stack_pointer.as_u64(),
                                                stack_frame.cpu_flags.bits(),
                                                gprs.rax,
                                                gprs.rbx,
                                                gprs.rcx,
                                                gprs.rdx,
                                                gprs.rsi,
                                                gprs.rdi,
                                                gprs.rbp,
                                                gprs.r8,
                                                gprs.r9,
                                                gprs.r10,
                                                gprs.r11,
                                                gprs.r12,
                                                gprs.r13,
                                                gprs.r14,
                                                gprs.r15,
                                                &fpu_state.0,
                                                None,
                                            );
                                        x86_64::instructions::interrupts::disable();
                                        match outcome {
                                            kernel_core::syscall::ExceptionSignalOutcome::Redirected(
                                                redir,
                                            ) => {
                                                gprs.rax = 0;
                                                gprs.rdi = redir.rdi;
                                                gprs.rsi = redir.rsi;
                                                gprs.rdx = redir.rdx;
                                                stack_frame.instruction_pointer =
                                                    x86_64::VirtAddr::new(redir.handler_rip);
                                                stack_frame.stack_pointer =
                                                    x86_64::VirtAddr::new(redir.handler_rsp);
                                                stack_frame.cpu_flags =
                                                    x86_64::registers::rflags::RFlags::from_bits_truncate(
                                                        redir.new_rflags,
                                                    );
                                            }
                                            kernel_core::syscall::ExceptionSignalOutcome::Fatal(
                                                code,
                                            ) => {
                                                crate::syscall::assert_kernel_gs_base();
                                                terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(code));
                                            }
                                            kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {}
                                        }
                                    } else {
                                        x86_64::instructions::interrupts::disable();
                                    }
                                }
                                DemandFaultInterruptAction::ReturnToUser => {
                                    x86_64::instructions::interrupts::disable();
                                }
                            }
                            return;
                        }
                        x86_64::instructions::interrupts::disable();
                        match res {
                            Ok(_)
                            | Err(
                                kernel_core::fork::ElfDemandFaultError::Retry
                                | kernel_core::fork::ElfDemandFaultError::DeferredIoThrottle,
                            ) => return,
                            Err(kernel_core::fork::ElfDemandFaultError::Interrupted) => return,
                            Err(kernel_core::fork::ElfDemandFaultError::Bus) => {
                                demand_file_sigbus = true;
                            }
                            Err(
                                kernel_core::fork::ElfDemandFaultError::OutOfMemory
                                | kernel_core::fork::ElfDemandFaultError::Fatal,
                            ) => {
                                log_user_fault!(
                                    stack_frame,
                                    "MM: demand ELF fault failed at {:#x} (pid {})",
                                    fault_addr,
                                    pid
                                );
                            }
                        }
                    }
                }
                kernel_core::fork::SharedFaultResult::Busy => {
                    assert_ne!(
                        mm::pt_lock_owner_cpu(),
                        Some(cpu_local::current_cpu_id()),
                        "same-CPU PT_LOCK reentry during demand fault"
                    );
                    #[cfg(feature = "syscall_test")]
                    if kernel_core::fork::take_shared_fault_busy_usercopy_probe_hit() {
                        assert_eq!(stack_frame.code_segment.0 & 3, 0);
                        assert!(!stack_frame
                            .cpu_flags
                            .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG));
                        // The saved frame, not the handler's IF=0, proves IRETQ
                        // will retry with interrupts disabled. TD-SERIAL-1: the
                        // serial lock is a terminal leaf, safe from #PF, and
                        // keeps this gate marker whole at 8+ CPUs.
                        drivers::vga_buffer::serial_print(format_args!(
                            "ST-K2-FORCED-BUSY-USERCOPY-IF0\n"
                        ));
                    }
                    #[cfg(feature = "syscall_test")]
                    kernel_core::fork::shared_fault_test::note_busy(fault_addr);
                    mm::tlb_shootdown::drain_from_fault();
                    return;
                }
                kernel_core::fork::SharedFaultResult::Reentry(lock) => {
                    // The context this fault interrupted holds the
                    // lock, so a retry through IRETQ would spin here forever
                    // (with IF=0 on the usercopy path). Stop loudly instead.
                    panic!(
                        "same-CPU {} reentry during demand fault at {:#x} (pid {})",
                        lock.name(),
                        fault_addr,
                        pid
                    );
                }
                kernel_core::fork::SharedFaultResult::NotShared => {
                    // No-fault helpers took their fixup above. Only an annotated,
                    // active Ring-0 usercopy may grow a missing stack page here.
                    if !error_code.intersects(
                        PageFaultErrorCode::USER_MODE | PageFaultErrorCode::INSTRUCTION_FETCH,
                    ) && usercopy::is_in_usercopy()
                        && exception_table::lookup(fault_ip).is_some()
                        && usercopy::try_grow_usercopy_stack(pid, fault_addr)
                    {
                        kernel_core::fork::clear_pf_reclaim_streak(pid, fault_addr);
                        return;
                    }
                }
                kernel_core::fork::SharedFaultResult::NeedsReclaim => {
                    if error_code.contains(PageFaultErrorCode::USER_MODE)
                        && stack_frame
                            .cpu_flags
                            .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
                    {
                        x86_64::instructions::interrupts::enable();
                        let reclaimed =
                            kernel_core::fork::reclaim_for_page_fault_bounded(pid, fault_addr);
                        x86_64::instructions::interrupts::disable();
                        if reclaimed {
                            return;
                        }
                        log_user_fault!(
                            stack_frame,
                            "MM: demand fault resolution failed at {:#x} (pid {}): OutOfMemory (reclaim exhausted)",
                            fault_addr,
                            pid
                        );
                    } else if usercopy::is_in_usercopy() {
                        usercopy::mark_usercopy_needs_reclaim();
                    } else {
                        log_user_fault!(
                            stack_frame,
                            "MM: demand fault resolution failed at {:#x} (pid {}): OutOfMemory",
                            fault_addr,
                            pid
                        );
                    }
                }
                kernel_core::fork::SharedFaultResult::Fatal(reason) => {
                    log_user_fault!(
                        stack_frame,
                        "MM: demand fault resolution failed at {:#x} (pid {}): {:?}",
                        fault_addr,
                        pid,
                        reason
                    );
                }
            }
        }
    }

    if usercopy::try_handle_usercopy_fault(fault_addr) {
        let fault_ip = stack_frame.instruction_pointer.as_u64() as usize;
        if let Some(fixup_ip) = exception_table::lookup(fault_ip) {
            // Rewrite RIP to the fixup address
            stack_frame.instruction_pointer = x86_64::VirtAddr::new(fixup_ip as u64);
            return;
        }

        // Fallback: no exception-table entry for this RIP.
        // Keep old kill behavior to avoid a user-triggerable kernel panic
        // if a non-annotated access slips in.
        //
        // Issue #109 §2.1: page_fault_stub already established kernel GS + KPTI root.
        crate::syscall::assert_kernel_gs_base();
        if let Some(pid) = kernel_core::process::current_pid() {
            // SIGSEGV 的退出码为 128 + 11 = 139
            // Do NOT return after terminate — IRET would resume the
            // zombie on freed page tables. Halt loop prevents UAF.
            // SIGSEGV (11 / 139) — explicit group-fatal signal termination.
            kernel_core::process::terminate_group_with_signal_and_halt(pid, 11);
        }

        // Only the no-PID kernel panic may use the blocking diagnostic.
        trace_unresolved_page_fault(error_code, stack_frame, fault_addr, cpu);
        // 无法识别当前进程时仍保持 panic 以避免静默失败
        // X-8 FIX: Redact kernel pointers in release builds
        #[cfg(debug_assertions)]
        panic!(
            "Usercopy page fault at 0x{:x} - TOCTOU detected (no current PID)\n\
             (User memory unmapped during syscall copy)\n{:#?}",
            fault_addr, stack_frame
        );
        #[cfg(not(debug_assertions))]
        panic!("Usercopy page fault (details redacted) - TOCTOU detected (no current PID)");
    }

    // User-stack demand-grow handler
    //
    // If a user-mode not-present page fault lands in the lazy stack region
    // [usable_base, eager_floor), try to grow the stack to cover it.
    //
    // Synchronous hard-charge design. The try-only fault path keeps
    // Process -> MmState held, hard-charges DATA/PT before PTE publication, and
    // commits every published prefix before returning. It never queues work or
    // waits for an IPI acknowledgement from exception context.
    let is_user_mode = error_code.contains(PageFaultErrorCode::USER_MODE);
    let is_not_present = !error_code.contains(PageFaultErrorCode::PROTECTION_VIOLATION);

    if is_user_mode && is_not_present && fault_addr < USER_SPACE_TOP {
        // Check if this is a stack grow opportunity
        if let Some(pid) = kernel_core::process::current_pid() {
            // P=0 -> P=1 creates no pre-existing valid translation to shoot down;
            // map_page performs the bounded local invalidation. Any other error
            // falls through to the fatal USER_MODE path, after partial accounting
            // has already been committed by the helper.
            match kernel_core::syscall::try_demand_grow_user_stack_outcome(pid, fault_addr) {
                kernel_core::syscall::DemandStackGrowOutcome::Handled => {
                    kernel_core::fork::clear_pf_reclaim_streak(pid, fault_addr);
                    return;
                }
                // F14: every lock on this path is try-only, so another CPU
                // holding PROCESS_TABLE, the PCB, MmState, the cgroup charge or
                // the page tables yields EAGAIN. That is transient, never a bad
                // access: the helper has committed whatever it published, so
                // retry the instruction through IRETQ, as the COW Busy arm does,
                // instead of killing the task with SIGSEGV.
                kernel_core::syscall::DemandStackGrowOutcome::Retry => return,
                kernel_core::syscall::DemandStackGrowOutcome::NeedsReclaim => {
                    if stack_frame
                        .cpu_flags
                        .contains(x86_64::registers::rflags::RFlags::INTERRUPT_FLAG)
                    {
                        x86_64::instructions::interrupts::enable();
                        let reclaimed =
                            kernel_core::fork::reclaim_for_page_fault_bounded(pid, fault_addr);
                        x86_64::instructions::interrupts::disable();
                        if reclaimed {
                            return;
                        }
                    }
                }
                kernel_core::syscall::DemandStackGrowOutcome::Fatal(_) => {}
            }
        }
    }

    let mut user_file_sigbus = demand_file_sigbus;
    if !user_file_sigbus && is_user_mode && is_not_present && fault_addr < USER_SPACE_TOP {
        if let Some(pid) = kernel_core::process::current_pid() {
            // Classify wholly-past-EOF file-mmap faults before
            // committing to fatal termination. On SMP, a remote CPU (e.g.
            // parent wait4 or sibling thread) may transiently hold
            // PROCESS_TABLE / PCB / MmState; retry via IRETQ (matching F14
            // stack-grow EAGAIN) instead of misclassifying SIGBUS as SIGSEGV.
            match kernel_core::fork::is_file_mmap_sigbus_fault(
                pid,
                fault_addr,
                error_code.contains(PageFaultErrorCode::CAUSED_BY_WRITE),
                error_code.contains(PageFaultErrorCode::INSTRUCTION_FETCH),
            ) {
                Some(is_bus) => user_file_sigbus = is_bus,
                None => return,
            }
        }
    }

    // 【安全修复 S-3】检查是否为用户态触发的用户空间缺页
    // USER_MODE 标志表示 CPU 在 Ring 3（用户态）时触发了缺页
    // 优先尝试向用户态注册的 SA_SIGINFO SIGSEGV/SIGBUS 处理函数投递同步信号
    //（支持 OpenJDK HotSpot SafeFetch/safepoint、Wasmtime/V8 trap handler、Go recover 等）；
    // 无有效处理器或栈帧不可写时，再回退到终止整个线程组。
    let is_user_mode = error_code.contains(PageFaultErrorCode::USER_MODE);

    // USER_MODE is authoritative. Ring 3 can fault on a
    // canonical upper-half address; treating that as a kernel fault lets an
    // unprivileged access panic the kernel.
    if is_user_mode {
        if let Some(pid) = kernel_core::process::current_pid() {
            // Issue #109 §2.1: page_fault_stub already established kernel GS + KPTI root.
            crate::syscall::assert_kernel_gs_base();
            // Traced Ring-3 fault: give ptrace tracer a signal-delivery stop before
            // default SIGSEGV/SIGBUS termination (matching Linux `force_sig_fault` ->
            // `ptrace_signal`, required by GDB crash catching and `linux_ptrace_test_ret_to_nx`).
            let mut pf_frame = kernel_core::syscall::SyscallFrame {
                rax: gprs.rax,
                rcx: gprs.rcx,
                rdx: gprs.rdx,
                rbx: gprs.rbx,
                rsp: stack_frame.stack_pointer.as_u64(),
                rbp: gprs.rbp,
                rsi: gprs.rsi,
                rdi: gprs.rdi,
                r8: gprs.r8,
                r9: gprs.r9,
                r10: gprs.r10,
                r11: gprs.r11,
                r12: gprs.r12,
                r13: gprs.r13,
                r14: gprs.r14,
                r15: gprs.r15,
            };
            let mut pf_rip = stack_frame.instruction_pointer.as_u64();
            let mut pf_rflags = stack_frame.cpu_flags.bits();
            // Enable IRQs before acquiring blocking PROCESS_TABLE/Process/MmState locks
            // inside `handle_ptrace_fault_trap` so SMP TLB shootdown IPIs can never deadlock
            // against a spinning CPU with IF == 0 (matching `deliver_forced_page_fault_on_exception_return`).
            x86_64::instructions::interrupts::enable();
            let pf_ptrace_outcome = kernel_core::syscall::handle_ptrace_fault_trap(
                user_file_sigbus,
                fault_addr_raw,
                raw_error_code,
                &mut pf_frame,
                &mut pf_rip,
                &mut pf_rflags,
            );
            x86_64::instructions::interrupts::disable();
            match pf_ptrace_outcome {
                kernel_core::syscall::PtraceTrapOutcome::NotHandled => {}
                outcome @ (kernel_core::syscall::PtraceTrapOutcome::Resumed
                | kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler) => {
                    gprs.rax = pf_frame.rax;
                    gprs.rcx = pf_frame.rcx;
                    gprs.rdx = pf_frame.rdx;
                    gprs.rbx = pf_frame.rbx;
                    gprs.rbp = pf_frame.rbp;
                    gprs.rsi = pf_frame.rsi;
                    gprs.rdi = pf_frame.rdi;
                    gprs.r8 = pf_frame.r8;
                    gprs.r9 = pf_frame.r9;
                    gprs.r10 = pf_frame.r10;
                    gprs.r11 = pf_frame.r11;
                    gprs.r12 = pf_frame.r12;
                    gprs.r13 = pf_frame.r13;
                    gprs.r14 = pf_frame.r14;
                    gprs.r15 = pf_frame.r15;
                    set_ptrace_return(stack_frame, pf_rip, pf_frame.rsp);
                    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                        (pf_rflags & crate::syscall::RFLAGS_USER_MASK) | 0x202,
                    );
                    if matches!(
                        outcome,
                        kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler
                    ) {
                        const X86_TRAP_PF: u64 = 14;
                        deliver_approved_handler_on_exception_return(
                            stack_frame,
                            gprs,
                            Some((raw_error_code, X86_TRAP_PF, fault_addr_raw)),
                        );
                    }
                    return;
                }
                kernel_core::syscall::PtraceTrapOutcome::Fatal(fatal_pid, exit_code) => {
                    let cur_cpu = cpu_local::try_current_cpu_id_gs_fast()
                        .unwrap_or_else(cpu_local::current_cpu_id);
                    trace_unresolved_page_fault(error_code, stack_frame, fault_addr, cur_cpu);
                    terminate_from_trap(
                        stack_frame,
                        gprs,
                        fatal_pid,
                        ExceptionExit::Fatal(exit_code),
                    );
                }
            }
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            let outcome = kernel_core::syscall::deliver_forced_page_fault_on_exception_return(
                pid as u64,
                user_file_sigbus,
                fault_addr_raw,
                raw_error_code,
                stack_frame.instruction_pointer.as_u64(),
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    let cur_cpu = cpu_local::try_current_cpu_id_gs_fast()
                        .unwrap_or_else(cpu_local::current_cpu_id);
                    trace_unresolved_page_fault(error_code, stack_frame, fault_addr, cur_cpu);
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    let cur_cpu = cpu_local::try_current_cpu_id_gs_fast()
                        .unwrap_or_else(cpu_local::current_cpu_id);
                    trace_unresolved_page_fault(error_code, stack_frame, fault_addr, cur_cpu);
                    let sig = if user_file_sigbus { 7 } else { 11 };
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(sig));
                }
            }
        }
    }

    // Kernel-mode page fault — trace and panic below.
    trace_unresolved_page_fault(error_code, stack_frame, fault_addr, cpu);

    // 内核空间缺页或内核态触发的用户空间缺页是严重的内核 bug
    // 先通过串口输出关键信息（避免VGA/堆访问）
    // X-8 FIX: In release builds, avoid leaking kernel pointers
    #[cfg(debug_assertions)]
    unsafe {
        serial_write_str("\n[PAGE FAULT] addr=");
        serial_write_hex(fault_addr as u64);
        serial_write_str(" error=");
        serial_write_hex(error_code.bits());
        serial_write_str(" RIP=");
        serial_write_hex(stack_frame.instruction_pointer.as_u64());
        serial_write_str("\n");
        // DIAG: dump the raw kernel stack around the faulting RSP so the
        // frame chain that led into a wild jump (e.g. `ret` through a clobbered
        // return-address slot) can be symbolized post-mortem. Kernel-mode
        // faults only — the slots above RSP are the stale frames of the path
        // that jumped here.
        if !is_user_mode {
            let rsp = stack_frame.stack_pointer.as_u64();
            serial_write_str("[PF STACK] rsp=");
            serial_write_hex(rsp);
            serial_write_str("\n");
            // Clamp the UPWARD walk to the end of the page
            // holding rsp. Per-process kernel stacks are [guard page][8 stack
            // pages] at a 0x9000 stride, so the page just above a stack top is
            // the NEXT slot's guard page and is never mapped. #PF has no IST,
            // so an unmapped read here would nest a second #PF inside this
            // handler and the final panic would report the DUMP's fault instead
            // of the original one — destroying the diagnosis this dump exists
            // to provide. The page containing rsp is provably mapped (the CPU
            // just pushed the exception frame there).
            let page_end = (rsp | 0xfff) + 1;
            let mut slot = rsp.wrapping_sub(0x40);
            while slot < page_end {
                serial_write_str("  ");
                serial_write_hex(slot);
                serial_write_str(": ");
                serial_write_hex(core::ptr::read_volatile(slot as *const u64));
                serial_write_str("\n");
                slot += 8;
            }
        }
    }
    #[cfg(not(debug_assertions))]
    unsafe {
        serial_write_str("\n[PAGE FAULT] error=");
        serial_write_hex(error_code.bits());
        serial_write_str("\n");
    }

    // X-8 FIX: Redact kernel pointers in release builds
    #[cfg(debug_assertions)]
    panic!(
        "Page fault at 0x{:x} (error={:?}, user_mode={})\n{:#?}",
        fault_addr, error_code, is_user_mode, stack_frame
    );
    #[cfg(not(debug_assertions))]
    panic!(
        "Page fault (details redacted) (error={:?}, user_mode={})",
        error_code, is_user_mode
    );
}

/// Decode x87 FSW / SSE MXCSR exception flags into Linux `FPE_*` `si_code`.
#[inline]
fn decode_fp_si_code(status_bits: u32, mask_bits: u32) -> i32 {
    const FPE_FLTDIV: i32 = 3;
    const FPE_FLTOVF: i32 = 4;
    const FPE_FLTUND: i32 = 5;
    const FPE_FLTRES: i32 = 6;
    const FPE_FLTINV: i32 = 7;
    const SI_KERNEL: i32 = 0x80;
    let active = status_bits & !mask_bits;
    if active & (1 << 0) != 0 {
        FPE_FLTINV
    } else if active & (1 << 2) != 0 {
        FPE_FLTDIV
    } else if active & (1 << 3) != 0 {
        FPE_FLTOVF
    } else if active & 0x12 != 0 {
        // Underflow (bit 4) or denormal operand (bit 1), matching Linux x86
        // `fpu__exception_code()`.
        FPE_FLTUND
    } else if active & (1 << 5) != 0 {
        FPE_FLTRES
    } else {
        SI_KERNEL
    }
}

/// #MF - x87 Floating-Point Exception (x87浮点异常)
///
/// Delivers `SIGFPE` to user-installed handlers in Ring 3, falling back to
/// group-fatal termination (128 + 8 = 136).
extern "C" fn x87_floating_point_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    if (stack_frame.code_segment.0 & 0x3) == 3 {
        if let Some(pid) = kernel_core::process::current_pid() {
            crate::syscall::assert_kernel_gs_base();
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            const X86_TRAP_MF: u64 = 16;
            let fcw = u16::from_le_bytes([fpu_state.0[0], fpu_state.0[1]]) as u32;
            let fsw = u16::from_le_bytes([fpu_state.0[2], fpu_state.0[3]]) as u32;
            let si_code = decode_fp_si_code(fsw & 0x3f, fcw & 0x3f);
            let fault_rip = stack_frame.instruction_pointer.as_u64();
            let outcome = kernel_core::syscall::deliver_forced_trap_signal_on_exception_return(
                pid as u64,
                kernel_core::signal::Signal::SIGFPE,
                si_code,
                X86_TRAP_MF,
                0,
                fault_rip,
                fault_rip,
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(8));
                }
            }
        }
        if handle_user_exception(stack_frame, gprs, 8) {
            return;
        }
    }
    panic!("x87 floating-point exception");
}

/// #AC - Alignment Check (对齐检查)
///
/// Delivers `SIGBUS` (`BUS_ADRALN`) to user-installed handlers in Ring 3,
/// falling back to group-fatal termination (128 + 7 = 135).
extern "C" fn alignment_check_handler(
    stack_frame: &mut InterruptStackFrameValue,
    error_code: u64,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS
        .alignment_check
        .fetch_add(1, Ordering::Relaxed);
    if (stack_frame.code_segment.0 & 0x3) == 3 {
        if let Some(pid) = kernel_core::process::current_pid() {
            crate::syscall::assert_kernel_gs_base();
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            const BUS_ADRALN: i32 = 1;
            const X86_TRAP_AC: u64 = 17;
            let fault_rip = stack_frame.instruction_pointer.as_u64();
            let outcome = kernel_core::syscall::deliver_forced_trap_signal_on_exception_return(
                pid as u64,
                kernel_core::signal::Signal::SIGBUS,
                BUS_ADRALN,
                X86_TRAP_AC,
                error_code,
                fault_rip,
                fault_rip,
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(7));
                }
            }
        }
        if handle_user_exception(stack_frame, gprs, 7) {
            return;
        }
    }
    panic!("Alignment check failed");
}

/// #MC - Machine Check (机器检查)
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
extern "C" fn machine_check_handler(_stack_frame: &mut InterruptStackFrameValue) -> ! {
    clac_if_smap();
    INTERRUPT_STATS
        .machine_check
        .fetch_add(1, Ordering::Relaxed);
    panic!("Machine check - hardware error");
}

/// #XM - SIMD Floating-Point Exception (SIMD浮点异常)
///
/// Delivers `SIGFPE` (decoded from MXCSR status/mask bits) to user-installed
/// handlers in Ring 3, falling back to group-fatal termination (128 + 8 = 136).
extern "C" fn simd_floating_point_handler(
    stack_frame: &mut InterruptStackFrameValue,
    gprs: &mut ParanoidGprFrame,
) {
    clac_if_smap();
    INTERRUPT_STATS
        .simd_floating_point
        .fetch_add(1, Ordering::Relaxed);
    if (stack_frame.code_segment.0 & 0x3) == 3 {
        if let Some(pid) = kernel_core::process::current_pid() {
            crate::syscall::assert_kernel_gs_base();
            let mut fpu_state = AlignedFpuBuf::zeroed();
            unsafe {
                capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
            }
            const X86_TRAP_XF: u64 = 19;
            let mxcsr = u32::from_le_bytes([
                fpu_state.0[24],
                fpu_state.0[25],
                fpu_state.0[26],
                fpu_state.0[27],
            ]);
            let si_code = decode_fp_si_code(mxcsr & 0x3f, (mxcsr >> 7) & 0x3f);
            let fault_rip = stack_frame.instruction_pointer.as_u64();
            let outcome = kernel_core::syscall::deliver_forced_trap_signal_on_exception_return(
                pid as u64,
                kernel_core::signal::Signal::SIGFPE,
                si_code,
                X86_TRAP_XF,
                0,
                fault_rip,
                fault_rip,
                stack_frame.stack_pointer.as_u64(),
                stack_frame.cpu_flags.bits(),
                gprs.rax,
                gprs.rbx,
                gprs.rcx,
                gprs.rdx,
                gprs.rsi,
                gprs.rdi,
                gprs.rbp,
                gprs.r8,
                gprs.r9,
                gprs.r10,
                gprs.r11,
                gprs.r12,
                gprs.r13,
                gprs.r14,
                gprs.r15,
                &fpu_state.0,
            );
            x86_64::instructions::interrupts::disable();
            match outcome {
                kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                    apply_paranoid_sig_redirect(stack_frame, gprs, redir);
                    return;
                }
                kernel_core::syscall::ExceptionSignalOutcome::Fatal(exit_code) => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Fatal(exit_code));
                }
                kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {
                    terminate_from_trap(stack_frame, gprs, pid, ExceptionExit::Signal(8));
                }
            }
        }
        if handle_user_exception(stack_frame, gprs, 8) {
            return;
        }
    }
    panic!("SIMD floating-point exception");
}

/// #VE - Virtualization Exception (虚拟化异常)
extern "C" fn virtualization_handler(_stack_frame: &mut InterruptStackFrameValue) {
    clac_if_smap();
    INTERRUPT_STATS
        .virtualization
        .fetch_add(1, Ordering::Relaxed);
    panic!("Virtualization exception");
}

// ============================================================================
// 硬件中断处理器 (32-255)
// ============================================================================

/// IRQ 0 - Timer Interrupt (定时器中断)
///
/// 每次定时器中断时执行：
/// 1. 更新中断统计
/// 2. 更新系统时钟
/// 3. 通过钩子调用调度器处理时间片
/// 4. 发送 EOI
/// 5. 如果从用户态返回且需要重调度，执行抢占
///
/// Saves/restores FPU state to prevent corruption when IRQ code uses SSE.
/// Uses irq_enter/irq_exit for proper IRQ context tracking on SMP.
///
/// 注意：必须先发送 EOI 再执行抢占，避免上下文切换后 IRQ0 被屏蔽。
/// 内核态中断不抢占，以避免持锁时发生调度。
///
/// # M0-7 SLICE 3a — naked GPR-saving entry stub (behavior-identical refactor)
///
/// The timer vector is registered to the naked `timer_interrupt_stub` (NOT the
/// `extern "x86-interrupt"` ABI) so that the FULL user general-purpose register set
/// (rax..r15) is captured on the stack and made available to the Rust body as
/// `&mut IrqGprFrame`. SLICE 3b will consume those GPRs to build a signal frame for
/// preemptive IRQ-return signal delivery; SLICE 3a adds NO new behavior — the body
/// below is the former handler verbatim, reading the hardware frame via `isf`.
///
/// ## R178-1 FIX: CS-RPL-gated swapgs for Ring-3 timer interrupts
///
/// The timer body's pending-kill path (line 1761: force_reschedule) calls the scheduler,
/// which accesses `gs:[percpu_*]` (enhanced_scheduler.rs). When a Ring-3 timer fires,
/// the attacker-controlled GS_BASE remains active without swapgs, allowing:
/// 1. Attacker places malicious CR3 at GS_BASE+percpu_kpti_user_cr3_offset
/// 2. Scheduler reads it into RDX (context_switch.rs:509)
/// 3. MOV CR3, RDX switches to attacker-controlled page tables
/// 4. Arbitrary physical memory access
///
/// FIX: Add CS-RPL-gated swapgs+lfence after GPR save, mirroring syscall_entry_stub
/// discipline (syscall.rs:942). This ensures kernel GS_BASE is active BEFORE any
/// scheduler call. Kernel-mode timers skip the swap (test CS.RPL==0).
///
/// SAFETY: Eliminates the vulnerability class by enforcing kernel GS_BASE at entry
/// before ANY code path that might call the scheduler. Performance: ~13 cycles on
/// Ring-3 timer (every 1ms) = 0.001% overhead. Negligible.
#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text")]
unsafe extern "C" fn timer_interrupt_stub() -> ! {
    // Push the 15 general-purpose registers so the interrupted user (or kernel) GPR
    // state is contiguous on the stack directly below the CPU-pushed InterruptStackFrame.
    // PUSH ORDER (must match IrqGprFrame field order EXACTLY — pinned by
    // irq_gpr_frame_layout_self_test): rax FIRST => highest address (just below the HW
    // frame); r15 LAST => lowest address == &IrqGprFrame. RSP itself is NOT pushed (it is
    // sourced from the HW InterruptStackFrame.stack_pointer by the body).
    //
    // The timer vector (32) is an interrupt gate with NO error code, so the HW frame
    // (5 words: RIP/CS/RFLAGS/RSP/SS) sits at [rsp + IRQ_GPR_FRAME_BYTES] after all GPRs
    // are pushed, and the CS word is at [rsp + IRQ_GPR_FRAME_BYTES + 8].
    core::arch::naked_asm!(
        "push rax",
        "push rbx",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push rbp",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        // CS-RPL-gated swapgs for Ring-3 entries.
        // Load CS from hardware frame at [rsp + GPR_BYTES + 8].
        "mov rax, [rsp + {gpr_bytes} + 8]",
        // Test RPL bits (CS & 0x3). If zero (kernel mode), skip swapgs.
        "test al, 3",
        "jz 1f",
        // Ring-3: swap to kernel GS_BASE and fence speculation.
        "swapgs",
        "lfence",
        // KPTI: enter the kernel root before invoking Rust or the scheduler.
        "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "test rax, rax",
        "jz 1f",
        "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "je 1f",
        "mov cr3, rax",
        "1:",
        // KPTI: if entered from Ring 3 on the user-only per-address-space entry
        // stack (`rsp >= KPTI_USER_ENTRY_STACK_VA_BASE`), relocate the 20-qword
        // frame from its direct-map alias onto this task's private kernel stack so
        // Phase 2 (`timer_irq_exit_user`) can preempt, deliver signals, or migrate
        // CPUs safely. Placed AFTER label `1:` so `mitigation_check.py`'s entry
        // CS-guard remains exact.
        "mov rax, {kpti_tramp_va_base}",
        "cmp rsp, rax",
        "jb 15f",
        "mov rsi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "test rsi, rsi",
        "jz 15f",
        "mov rdi, qword ptr gs:[{percpu_kernel_rsp0}]",
        "test rdi, rdi",
        "jz 15f",
        "sub rsi, {frame_bytes}",
        "sub rdi, {frame_bytes}",
        "mov rax, rdi",
        "mov ecx, {frame_qwords}",
        "cld",
        "rep movsq",
        "mov rsp, rax",
        "15:",
        // Phase 1: execute the pure hard-IRQ tick body (`timer_hardirq_body`) on
        // this CPU's dedicated 16 KiB HARDIRQ_STACK (mirroring Linux x86-64
        // `call_on_irqstack`), so Ring-0 timer ticks never consume the interrupted
        // task's kernel stack. `rdi = &mut InterruptStackFrameValue`.
        "lea rdi, [rsp + {gpr_bytes}]",
        "mov rbp, rsp",
        "xor r12d, r12d",
        "mov rax, qword ptr gs:[{percpu_hardirq_top}]",
        "test rax, rax",
        "jz 10f",
        "cmp qword ptr gs:[{percpu_hardirq_in_use}], 0",
        "jne 10f",
        "mov qword ptr gs:[{percpu_hardirq_in_use}], 1",
        "mov r12d, 1",
        "mov rsp, rax",
        "jmp 11f",
        "10:",
        "and rsp, -16",
        "11:",
        "cld",
        "call {hardirq_body}",
        "mov rsp, rbp",
        "test r12d, r12d",
        "jz 12f",
        "mov qword ptr gs:[{percpu_hardirq_in_use}], 0",
        "12:",
        // Phase 2: only when returning to Ring-3 (CS.RPL == 3), run user-exit work
        // (pending exit, signal delivery, rseq, ptrace stop, preemption) back on
        // the task's own kernel stack so `switch_context` never saves HARDIRQ_STACK.
        "mov rax, [rsp + {gpr_bytes} + 8]",
        "test al, 3",
        "jz 2f",
        "mov rdi, rsp",
        "lea rsi, [rsp + {gpr_bytes}]",
        "and rsp, -16",
        "cld",
        "call {user_exit_body}",
        "mov rsp, rbp",
        "cli",
        check_user_iret!(0),
        // KPTI: copy the (possibly signal-modified) 20-qword frame into this
        // address space's private entry-stack slot (via its direct-map alias)
        // before switching CR3 back to user mode. `rsp` remains on the task
        // kernel stack across the exit CS-guard so `mitigation_check.py`'s
        // adjacency check remains exact, then pivots to the user-CR3 VA alias
        // immediately after `mov cr3, rax`.
        "mov rdi, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "test rdi, rdi",
        "jz 16f",
        "sub rdi, {frame_bytes}",
        "mov rsi, rsp",
        "mov ecx, {frame_qwords}",
        "cld",
        "rep movsq",
        "16:",
        // Re-verify hardware-frame CS.RPL directly adjacent to KPTI user-CR3
        // restore + swapgs (defense-in-depth and satisfies mitigation_check.py).
        "mov rax, [rsp + {gpr_bytes} + 8]",
        "test al, 3",
        "jz 2f",
        // KPTI: restore the current task's user root while kernel GS is active.
        "mov rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "test rax, rax",
        "jz 3f",
        "cmp rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 3f",
        "mov cr3, rax",
        "3:",
        "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
        "je 31f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
        "sub rsp, {frame_bytes}",
        "31:",
        "swapgs",
        "2:",
        // Restore in reverse push order.
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rbp",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rbx",
        "pop rax",
        "iretq",
        bad_return = sym crate::syscall::syscall_bad_return,
        gpr_bytes = const IRQ_GPR_FRAME_BYTES,
        frame_bytes = const IRQ_NO_ERR_FRAME_BYTES,
        frame_qwords = const IRQ_NO_ERR_FRAME_QWORDS,
        kpti_tramp_va_base = const kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE,
        percpu_kernel_rsp0 = const crate::syscall::PERCPU_KERNEL_RSP0_OFFSET,
        percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
        percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_hardirq_top = const crate::syscall::PERCPU_HARDIRQ_STACK_TOP_OFFSET,
        percpu_hardirq_in_use = const crate::syscall::PERCPU_HARDIRQ_STACK_IN_USE_OFFSET,
        hardirq_body = sym timer_hardirq_body,
        user_exit_body = sym timer_irq_exit_user,
    );
}

/// The interrupted general-purpose register file, laid out to match the
/// `timer_interrupt_stub` push order (rax pushed first => highest address; r15 pushed
/// last => lowest address, which is where `&IrqGprFrame` points). `#[repr(C)]` fixes the
/// field order; `irq_gpr_frame_layout_self_test` asserts every `offset_of!` against the
/// push offsets so a mis-wire fails `make test` instead of triple-faulting silently.
#[repr(C)]
pub struct IrqGprFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
}

/// Byte size of the pushed GPR block (15 × 8 = 120 = 0x78). The stub uses this as the
/// offset from the saved GPRs to the CPU-pushed InterruptStackFrame.
const IRQ_GPR_FRAME_BYTES: usize = 0x78;
/// Total size of a no-error-code interrupt frame (15 GPRs + 5-qword hardware ISF = 20 qwords).
const IRQ_NO_ERR_FRAME_QWORDS: usize = 20;
const IRQ_NO_ERR_FRAME_BYTES: usize = IRQ_NO_ERR_FRAME_QWORDS * 8;
/// Total size of an error-code exception frame (15 GPRs + error code + 5-qword ISF = 21 qwords).
const IRQ_ERR_FRAME_QWORDS: usize = 21;
const IRQ_ERR_FRAME_BYTES: usize = IRQ_ERR_FRAME_QWORDS * 8;

// ────────────────────────────────────────────────────────────────────────────────
// IRQ-context signal delivery helpers
// ────────────────────────────────────────────────────────────────────────────────

/// Extract scalar user-context values from the IRQ-captured GPR frame
/// and hardware interrupt stack frame. Returns None if this was a kernel-mode interrupt
/// (RPL != 3).
fn extract_irq_user_context(
    gpr: &IrqGprFrame,
    isf: &x86_64::structures::idt::InterruptStackFrameValue,
) -> Option<(
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
)> {
    // Only extract for Ring-3 interrupts (RPL == 3 in CS).
    let cs_value: u16 = isf.code_segment.0;
    if cs_value & 3 != 3 {
        return None;
    }

    // Return (rip, rsp, rflags, rax..r15) — all GPRs needed for signal frame construction.
    Some((
        isf.instruction_pointer.as_u64(),
        isf.stack_pointer.as_u64(),
        isf.cpu_flags.bits(),
        gpr.rax,
        gpr.rbx,
        gpr.rcx,
        gpr.rdx,
        gpr.rsi,
        gpr.rdi,
        gpr.rbp,
        gpr.r8,
        gpr.r9,
        gpr.r10,
        gpr.r11,
        gpr.r12,
        gpr.r13,
        gpr.r14,
        gpr.r15,
    ))
}

/// Outcome of non-blocking signal-frame FPU capture (`arch-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SigframeFpuCaptureOutcome {
    /// Captured live hardware FPU state owned by `pid` on this CPU.
    CapturedLive,
    /// Captured saved FPU state from `proc.context.fx` without contention.
    CapturedFromPcb,
    /// FPU state is not live on this CPU and `PROCESS_TABLE` or PCB lock
    /// contended. Caller MUST NOT fabricate a default FPU image.
    Contended,
}

#[inline]
fn capture_irq_sigframe_fpu_core<FLive, FPcb>(
    ts_was_set: bool,
    fpu_owner: usize,
    pid: usize,
    out: &mut [u8; kernel_core::fpu::FPU_STATE_SIZE],
    save_live: FLive,
    try_load_pcb: FPcb,
) -> SigframeFpuCaptureOutcome
where
    FLive: FnOnce(&mut [u8; kernel_core::fpu::FPU_STATE_SIZE]),
    FPcb: FnOnce(&mut [u8; kernel_core::fpu::FPU_STATE_SIZE]) -> bool,
{
    if !ts_was_set && fpu_owner == pid {
        save_live(out);
        kernel_core::syscall::sanitize_fxsave_for_export(out);
        SigframeFpuCaptureOutcome::CapturedLive
    } else if try_load_pcb(out) {
        kernel_core::syscall::sanitize_fxsave_for_export(out);
        SigframeFpuCaptureOutcome::CapturedFromPcb
    } else {
        SigframeFpuCaptureOutcome::Contended
    }
}

/// Non-blocking capture of FPU/XSAVE state for a signal frame directly into `out`.
///
/// Must be called with interrupts disabled (`IF == 0`). Returns `true` if the
/// task's real FPU state was captured (either live from hardware when
/// `CR0.TS == 0 && fpu_owner == pid`, or from `proc.context.fx` via `try_lock`).
/// Returns `false` on lock contention without fabricating a default FPU image
/// (fixes `arch-3` so `rt_sigreturn` never silently wipes user FP/SIMD registers).
unsafe fn try_capture_irq_sigframe_fpu(pid: usize, out: &mut AlignedFpuBuf) -> bool {
    let ts_was_set = Cr0::read().contains(Cr0Flags::TASK_SWITCHED);
    let fpu_owner = current_cpu().get_fpu_owner();

    !matches!(
        capture_irq_sigframe_fpu_core(
            ts_was_set,
            fpu_owner,
            pid,
            &mut out.0,
            |buf| {
                // Live hardware FPU belongs to `pid` and `CR0.TS == 0`, so `xsave64`/
                // `fxsave64` cannot `#NM` and captures exact live user state directly.
                kernel_core::fpu::save_fpu_state_syscall(buf.as_mut_ptr());
            },
            |buf| {
                try_with_process_ref_irq(pid, |arc| {
                    let Some(proc) = arc.try_lock() else {
                        return false;
                    };
                    buf.copy_from_slice(&proc.context.fx.data);
                    true
                })
                .flatten()
                .unwrap_or(false)
            },
        ),
        SigframeFpuCaptureOutcome::Contended
    )
}

/// Capture FPU/XSAVE state for synchronous Ring-3 exception / ptrace-resume
/// delivery and leave interrupts enabled (`IF == 1`) on return.
///
/// First attempts non-blocking capture with `IF == 0` so live hardware FPU state
/// is saved atomically before enabling interrupts. If FPU state is parked in the
/// PCB and `PROCESS_TABLE`/PCB try-locks contend, enables interrupts first and
/// reads `proc.context.fx` using blocking locks so user FP/SIMD state is never
/// silently replaced with architectural defaults (`arch-3`).
unsafe fn capture_exception_sigframe_fpu_and_enable_irqs(pid: usize, out: &mut AlignedFpuBuf) {
    if try_capture_irq_sigframe_fpu(pid, out) {
        x86_64::instructions::interrupts::enable();
        return;
    }

    // FPU state is parked in the PCB (not live on this CPU) and try-lock
    // contended. Enable interrupts before taking blocking locks.
    x86_64::instructions::interrupts::enable();
    if kernel_core::process::with_process_ref(pid, |arc| {
        out.0.copy_from_slice(&arc.lock().context.fx.data);
    })
    .is_none()
    {
        out.0
            .copy_from_slice(&kernel_core::syscall::default_fxsave_area());
    }
    kernel_core::syscall::sanitize_fxsave_for_export(&mut out.0);
}

/// Per-CPU tick counter pacing hardware HPET refreshes for the 1 Hz / 10 s
/// watchdog checks in `timer_hardirq_body` (32 ticks = ~32 ms per CPU).
/// Cache-line aligned so timer ticks on sibling CPUs never false-share.
#[repr(align(64))]
struct PerCpuWatchdogTick(AtomicU32);

const WATCHDOG_HPET_REFRESH_TICKS: u32 = 32;
const _: () = assert!(WATCHDOG_HPET_REFRESH_TICKS.is_power_of_two());

static PER_CPU_WATCHDOG_TICK: [PerCpuWatchdogTick; cpu_local::MAX_CPUS] =
    [const { PerCpuWatchdogTick(AtomicU32::new(0)) }; cpu_local::MAX_CPUS];

/// Phase 1 of timer IRQ: pure hard-IRQ tick accounting + EOI, executed on this
/// CPU's dedicated 16 KiB `HARDIRQ_STACK`. Always returns cleanly without
/// switching tasks or terminating processes.
extern "C" fn timer_hardirq_body(isf: &mut x86_64::structures::idt::InterruptStackFrameValue) {
    let stack_frame = isf;
    // Immediately restore SMAP protection
    clac_if_smap();

    // C3 repair 2 (#90): the id the lookup gives must be the CPU this CPU's
    // LAPIC names. First, before any per-CPU access: the handler uses the id
    // to decide whether this CPU is the BSP.
    cpu_local::check_identity_tick();

    // Mark entering IRQ context for preemption tracking
    current_cpu().irq_enter();

    INTERRUPT_STATS.timer.fetch_add(1, Ordering::Relaxed);
    // Track scheduler ticks and interrupts in per-CPU observability counters
    increment_counter(TraceCounter::SchedulerTicks, 1);
    increment_counter(TraceCounter::Interrupts, 1);

    // Check if this is BSP (CPU 0) or an AP
    // BSP receives PIT IRQ0 via 8259 PIC, APs receive LAPIC timer interrupts
    let cpu_id = cpu_local::current_cpu_id();
    kernel_core::process::note_cpu_interrupt(cpu_id);
    let is_bsp = cpu_id == 0;

    let uses_tsc_deadline = apic::cpu_uses_tsc_deadline(cpu_id);
    let uses_lapic_oneshot = !uses_tsc_deadline && apic::cpu_uses_lapic_oneshot(cpu_id);
    // Expire any due per-CPU nanosecond hrtimers BEFORE re-arming the LAPIC
    // timer; skip reading `monotonic_ns()` when no hrtimer is armed on this
    // CPU (`next_expiry_ns == u64::MAX`).
    let mut cached_mono_ns: Option<u64> = None;
    let next_hrtimer_delta_ns = if kernel_core::hrtimer::next_expiry_ns(cpu_id) != u64::MAX {
        let now_ns = kernel_core::time::monotonic_ns();
        kernel_core::hrtimer::hrtimer_interrupt(cpu_id, now_ns).map(|next_abs_ns| {
            let post_ns = kernel_core::time::monotonic_ns();
            cached_mono_ns = Some(post_ns);
            next_abs_ns.saturating_sub(post_ns)
        })
    } else {
        None
    };
    let delta_ticks = if uses_tsc_deadline {
        apic::on_tsc_deadline_timer_irq_with_hrtimer(cpu_id, next_hrtimer_delta_ns)
    } else if uses_lapic_oneshot {
        apic::on_lapic_oneshot_timer_irq(cpu_id)
    } else {
        1
    };

    // Only advance 1000 Hz jiffies, watchdogs, profiler samples, and scheduler
    // ticks when at least 1 ms has actually elapsed (sub-millisecond hrtimer
    // IRQs return `delta_ticks == 0` while keeping `PER_CPU_LAST_TICK_TSC` intact).
    if delta_ticks > 0 {
        // Only BSP should increment global tick count to avoid time advancing N× faster
        // APs get their own LAPIC timer interrupts but don't maintain wall-clock time
        let timestamp_ms = if is_bsp {
            kernel_core::time::on_timer_tick_delta(delta_ticks);
            drivers::vga_buffer::serial_tx_kick_if_pending();
            kernel_core::time::current_timestamp_ms()
        } else {
            // APs also need a timestamp for profiling
            kernel_core::time::current_timestamp_ms()
        };

        // Observability: Refresh per-CPU heartbeat ONLY when interrupting user
        // mode (non-preemptible kernel loops with IF=1 must NOT self-refresh so
        // soft lockups are detected by the online neighbour CPU; `execute_switch`,
        // `cond_resched`, and `wait_kick` idle/halt record Ring-0 progress).
        // Run the 1 Hz online-neighbour lockup check and globally rate-limited
        // 1 Hz hung-task scan using hardware-backed monotonic ms on all CPUs,
        // refreshing HPET at most once per 32 ticks (~32 ms) per CPU to avoid
        // saturating the HPET MMIO / global monotonicity floor on high core counts.
        let in_user_mode = (stack_frame.code_segment.0 & 0x3) == 3;
        let tick_phase = if cpu_id < cpu_local::MAX_CPUS {
            let slot = &PER_CPU_WATCHDOG_TICK[cpu_id].0;
            let prev = slot.load(Ordering::Relaxed);
            slot.store(prev.wrapping_add(1), Ordering::Relaxed);
            prev
        } else {
            0
        };
        let (mono_ns, fresh_mono_ns) = if let Some(ns) = cached_mono_ns {
            (ns, Some(ns))
        } else if delta_ticks > 1 || (tick_phase & (WATCHDOG_HPET_REFRESH_TICKS - 1)) == 0 {
            let ns = kernel_core::time::monotonic_ns();
            (ns, Some(ns))
        } else {
            let cached = kernel_core::time::last_monotonic_ns();
            if cached != 0 {
                (cached, None)
            } else {
                let ns = kernel_core::time::monotonic_ns();
                (ns, Some(ns))
            }
        };
        let mono_ms = mono_ns / 1_000_000;
        if in_user_mode {
            trace::watchdog::cpu_heartbeat(cpu_id, mono_ms);
        } else {
            // Retire `CPU_IDLE_BIT` with a fresh hardware timestamp (zero HPET
            // reads when busy, and reuses `fresh_mono_ns` on tickless/refresh
            // ticks) so a >10 s VM pause never stamps a stale idle-exit time.
            trace::watchdog::cpu_exit_idle_on_irq(cpu_id, || {
                fresh_mono_ns.unwrap_or_else(kernel_core::time::monotonic_ns) / 1_000_000
            });
        }
        let _ = trace::watchdog::poll_neighbor_cpu_lockup(
            cpu_id,
            cpu_local::online_cpu_mask(),
            mono_ms,
            trace::watchdog::DEFAULT_CPU_LOCKUP_TIMEOUT_MS,
        );
        let _tripped = poll_watchdogs(mono_ms);

        // Observability: Sample RIP for PC profiler on all CPUs.
        // This captures the instruction pointer where the timer interrupted execution.
        // Convert timestamp from ms to ns for higher precision in analysis tools.
        // Note: Use unwrap_or(0) for PID - current_pid() is already called from
        // IRQ context elsewhere (page fault handler) and the per-CPU mutex is
        // extremely short-lived, but profiler samples are best-effort anyway.
        let timestamp_ns = timestamp_ms.saturating_mul(1_000_000);
        let pid = current_pid().unwrap_or(0) as u64;
        let rip = stack_frame.instruction_pointer.as_u64();
        record_pc_sample(timestamp_ns, pid, rip);
        kernel_core::syscall::perf_on_timer_tick_sample(
            timestamp_ns,
            pid,
            rip,
            cpu_local::current_cpu_id() as u32,
        );
        let _ = trace::TP_TIMER_TICK.emit(timestamp_ns, &[pid, rip]);

        // 通过钩子调用调度器的时钟 tick 处理
        // 调度器会更新时间片并设置 NEED_RESCHED 标志（如需要）
        // All CPUs need scheduler ticks for time slice management
        on_scheduler_tick_with_mode_and_delta(in_user_mode, delta_ticks);
    } else if stack_frame.code_segment.0 & 3 == 0 {
        // A sub-ms deadline can wake HLT without advancing a scheduler tick.
        // Retire that idle announcement before irq_exit makes it visible again.
        trace::watchdog::cpu_exit_idle_on_irq(cpu_id, || {
            kernel_core::time::monotonic_ns() / 1_000_000
        });
    }

    // EOI handling: legacy BSP PIT IRQ0 sends to both PIC and LAPIC;
    // LAPIC TSC-deadline (BSP or AP) and AP periodic timers send only LAPIC EOI.
    unsafe {
        if is_bsp && !uses_tsc_deadline && !uses_lapic_oneshot {
            // BSP (PIT IRQ0): Send EOI to 8259 PIC
            core::arch::asm!("mov al, 0x20; out 0x20, al", options(nostack, nomem));
        }
        // All CPUs: Send EOI to LAPIC
        apic::lapic_eoi();
    }

    // Mark leaving hard-IRQ context before switching back to the task stack.
    current_cpu().irq_exit();
}

/// Phase 2 of timer IRQ (Ring-3 returns only): executed back on the task's own
/// kernel stack after `timer_hardirq_body` has finished EOI and left the
/// per-CPU `HARDIRQ_STACK`. Mirrors Linux `irqentry_exit_to_user_mode()`.
extern "C" fn timer_irq_exit_user(
    gpr: &mut IrqGprFrame,
    isf: &mut x86_64::structures::idt::InterruptStackFrameValue,
) {
    let stack_frame = isf;
    clac_if_smap();
    debug_assert!(!current_cpu().in_irq());
    debug_assert!(!x86_interrupts::are_enabled());

    let mut retry_pending_exit = false;
    // Check pending_kill before returning to user-mode.
    if let Some(pid) = current_pid() {
        match kernel_core::process::try_defer_pending_process_exit(pid) {
            kernel_core::process::IrqExitDefer::Local(code) => {
                // EOI and irq_exit are complete on the task's own stack.
                // Keep the task schedulable through blocking file releases and
                // attempt eligible core dumps for remotely delivered signals.
                terminate_from_trap(stack_frame, gpr, pid, ExceptionExit::Pending(code));
            }
            kernel_core::process::IrqExitDefer::Queued => {
                // Queue claim, pending consumption, and provisional
                // Zombie publication are one exact-PCB try-lock transaction.
                // Already back on the task's own kernel stack with `irq_count == 0`.
                x86_interrupts::disable();
                kernel_core::process::activate_memory_space(0, Some(0));

                // A bounded local selection may legitimately miss because
                // a queue/PCB is contended or the runnable task lies in a
                // later cursor window. Stay on boot CR3, allow interrupts,
                // and retry after each wake. Deferred teardown is gated by
                // `on_cpu`, so this kernel stack remains pinned until a
                // replacement context has actually been saved.
                loop {
                    kernel_core::force_reschedule_from_irq();
                    x86_64::instructions::interrupts::enable_and_hlt();
                    x86_interrupts::disable();
                }
            }
            kernel_core::process::IrqExitDefer::Retry => retry_pending_exit = true,
            kernel_core::process::IrqExitDefer::NoRequest => {}
        }
    }

    let mut early_rseq_fault: Option<kernel_core::syscall::IrqRseqFault> = None;
    let mut signal_rseq_residency_retry = false;
    let mut initial_pending_rseq_commit: Option<(kernel_core::process::ProcessId, u32, u16)> = None;
    let mut irq_signal_post: Option<(
        kernel_core::process::ProcessId,
        bool,
        Option<kernel_core::signal_frame::SignalFrameRecord>,
    )> = None;

    {
        // IRQ-context signal delivery hook.
        // INVARIANT FOR FUTURE EDITS (FIX B): This hook site requires: (1) the
        // syscall-path signal-frame build (maybe_deliver_signal Phase 2/3) completes
        // entirely at Ring-0 with no SYSRET-to-user before signal_handler_depth/blocked commit
        // (see INVARIANT comment at syscall.rs:6966), and (2) the timer IRQ delivers
        // ONLY when interrupting Ring-3 (RPL==3 gate: `timer_irq_exit_user` is
        // called exclusively when CS.RPL == 3).
        //
        // exec step 2: a group leader holding an exec handed over by a
        // non-leader is sent to the trampoline instead (after the pending-exit
        // deferral above, so a fatal exit wins; before signal delivery, whose
        // handler would run in the image being replaced). Its next instruction
        // enters a syscall, whose entry runs the exec. TF/AC/DF are cleared so
        // the trampoline cannot trap before it gets there.
        let handoff_stub = if retry_pending_exit {
            None
        } else {
            kernel_core::process::current_pid()
                .and_then(kernel_core::process::try_exec_handoff_stub)
        };
        if let Some(stub_va) = handoff_stub {
            stack_frame.instruction_pointer = x86_64::VirtAddr::new(stub_va);
            let mut flags = stack_frame.cpu_flags;
            flags.remove(
                x86_64::registers::rflags::RFlags::TRAP_FLAG
                    | x86_64::registers::rflags::RFlags::ALIGNMENT_CHECK
                    | x86_64::registers::rflags::RFlags::DIRECTION_FLAG,
            );
            stack_frame.cpu_flags = flags;
            kernel_core::request_resched_from_irq();
        } else if !retry_pending_exit && kernel_core::signal::any_handler_installed() {
            if let Some(pid) = kernel_core::process::current_pid() {
                // Extract scalar user context from arch-local types.
                if let Some((
                    rip,
                    rsp,
                    rflags,
                    rax,
                    rbx,
                    rcx,
                    rdx,
                    rsi,
                    rdi,
                    rbp,
                    r8,
                    r9,
                    r10,
                    r11,
                    r12,
                    r13,
                    r14,
                    r15,
                )) = extract_irq_user_context(gpr, stack_frame)
                {
                    // Helper to run the detailed IRQ-return rseq check when no
                    // signal handler redirected execution (preserving any
                    // `CommitPending` bookkeeping and thread-directed SIGSEGV).
                    fn apply_detailed_irq_rseq(
                        pid: kernel_core::process::ProcessId,
                        stack_frame: &mut x86_64::structures::idt::InterruptStackFrameValue,
                        initial_pending_rseq_commit: &mut Option<(
                            kernel_core::process::ProcessId,
                            u32,
                            u16,
                        )>,
                        early_rseq_fault: &mut Option<kernel_core::syscall::IrqRseqFault>,
                    ) {
                        match kernel_core::syscall::try_rseq_on_irq_return_detailed(
                            pid,
                            stack_frame.instruction_pointer.as_u64(),
                        ) {
                            kernel_core::syscall::IrqRseqOutcome::Aborted(new_rip) => {
                                stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                            }
                            kernel_core::syscall::IrqRseqOutcome::CommitPending {
                                pid: commit_pid,
                                committed_cpu,
                                preempt_seq,
                                aborted_rip,
                            } => {
                                if let Some(new_rip) = aborted_rip {
                                    stack_frame.instruction_pointer =
                                        x86_64::VirtAddr::new(new_rip);
                                }
                                *initial_pending_rseq_commit =
                                    Some((commit_pid, committed_cpu, preempt_seq));
                            }
                            kernel_core::syscall::IrqRseqOutcome::Fault(fault) => {
                                *early_rseq_fault = Some(fault);
                            }
                            kernel_core::syscall::IrqRseqOutcome::NoAction
                            | kernel_core::syscall::IrqRseqOutcome::Contended
                            | kernel_core::syscall::IrqRseqOutcome::ResidencyRetry => {}
                        }
                    }

                    // arch-3: Check whether this task actually has a deliverable
                    // signal before capturing FPU state (avoids an XSAVE on every
                    // user-mode tick), and if FPU capture contends on a parked
                    // PCB, defer delivery + request resched instead of writing a
                    // default FPU image into the signal frame.
                    match kernel_core::syscall::try_has_deliverable_irq_signal(pid as u64) {
                        Some(false) | None => {
                            // Even when no catchable IRQ-return signal is deliverable
                            // (normal tick, pending_kill, SIGKILL/SIGSTOP, or traced
                            // task), we must still request reschedule so preemptive
                            // scheduling and deferred fatal/stop/ptrace handling run.
                            apply_detailed_irq_rseq(
                                pid,
                                stack_frame,
                                &mut initial_pending_rseq_commit,
                                &mut early_rseq_fault,
                            );
                            kernel_core::request_resched_from_irq();
                        }
                        Some(true) => {
                            let mut fpu_state = AlignedFpuBuf::zeroed();
                            if unsafe { try_capture_irq_sigframe_fpu(pid, &mut fpu_state) } {
                                // Try to deliver (all-try_lock call graph, FIX A).
                                // Pass `&mut rip` and `&mut initial_pending_rseq_commit` so any
                                // rseq abort RIP or pending `rseq_last_cpu` commit survives even
                                // if signal-frame commit encounters contention and defers (R10-02/R10-03).
                                let mut rip = rip;
                                let delivery =
                                    kernel_core::syscall::try_deliver_signal_on_irq_return(
                                        pid as u64,
                                        &mut rip,
                                        rsp,
                                        rflags,
                                        rax,
                                        rbx,
                                        rcx,
                                        rdx,
                                        rsi,
                                        rdi,
                                        rbp,
                                        r8,
                                        r9,
                                        r10,
                                        r11,
                                        r12,
                                        r13,
                                        r14,
                                        r15,
                                        &fpu_state.0,
                                        &mut initial_pending_rseq_commit,
                                    );
                                if let Ok(Some(redir)) = delivery {
                                    // Delivery succeeded — redirect the interrupted context and
                                    // install x86-64 signal-handler ABI args (rdi/rsi/rdx).
                                    gpr.rax = 0;
                                    gpr.rbx = rbx;
                                    gpr.rcx = rcx;
                                    gpr.rdx = redir.rdx;
                                    gpr.rsi = redir.rsi;
                                    gpr.rdi = redir.rdi;
                                    gpr.rbp = rbp;
                                    gpr.r8 = r8;
                                    gpr.r9 = r9;
                                    gpr.r10 = r10;
                                    gpr.r11 = r11;
                                    gpr.r12 = r12;
                                    gpr.r13 = r13;
                                    gpr.r14 = r14;
                                    gpr.r15 = r15;
                                    stack_frame.instruction_pointer =
                                        x86_64::VirtAddr::new(redir.handler_rip);
                                    stack_frame.stack_pointer =
                                        x86_64::VirtAddr::new(redir.handler_rsp);
                                    stack_frame.cpu_flags =
                                        x86_64::registers::rflags::RFlags::from_bits_truncate(
                                            redir.new_rflags,
                                        );
                                    if redir.retarget_shared || redir.promote_frame.is_some() {
                                        irq_signal_post =
                                            Some((pid, redir.retarget_shared, redir.promote_frame));
                                    }
                                    // Do NOT call request_resched_from_irq — we just redirected the return.
                                    // The committed handler's clean FPU state survives IRETQ.
                                } else {
                                    // Preserve any signal-time rseq abort RIP even when signal-frame
                                    // commit deferred on contention (R10-02).
                                    if rip != stack_frame.instruction_pointer.as_u64() {
                                        stack_frame.instruction_pointer =
                                            x86_64::VirtAddr::new(rip);
                                    }
                                    match delivery {
                                        Err(kernel_core::syscall::IrqSignalDeliveryError::RseqFault(
                                            fault,
                                        )) => {
                                            early_rseq_fault = Some(fault);
                                        }
                                        Err(
                                            kernel_core::syscall::IrqSignalDeliveryError::RseqResidencyRetry,
                                        ) => {
                                            // Signal-time rseq usercopy hit a recoverable IF=0
                                            // residency fault: force IF=1 process-context rseq
                                            // reconciliation regardless of CPU/seq equality and
                                            // retry signal delivery (B2-02 / C-M6).
                                            signal_rseq_residency_retry = true;
                                        }
                                        Ok(None) => {
                                            apply_detailed_irq_rseq(
                                                pid,
                                                stack_frame,
                                                &mut initial_pending_rseq_commit,
                                                &mut early_rseq_fault,
                                            );
                                        }
                                        Ok(Some(_)) => {}
                                    }
                                    kernel_core::request_resched_from_irq();
                                }
                            } else {
                                // FPU state parked in PCB and lock contended — defer
                                // delivery rather than corrupting user FP/SIMD state.
                                apply_detailed_irq_rseq(
                                    pid,
                                    stack_frame,
                                    &mut initial_pending_rseq_commit,
                                    &mut early_rseq_fault,
                                );
                                kernel_core::request_resched_from_irq();
                            }
                        }
                    }
                } else {
                    // Kernel-mode interrupt — original path.
                    kernel_core::request_resched_from_irq();
                }
            } else {
                kernel_core::request_resched_from_irq();
            }
        } else {
            // If no signal redirected the Ring-3 return, refresh rseq CPU-ID
            // and abort any active rseq critical section on cross-CPU migration,
            // preserving any `CommitPending` bookkeeping for the final gate (R10-03).
            if !retry_pending_exit {
                if let Some(pid) = kernel_core::process::current_pid() {
                    match kernel_core::syscall::try_rseq_on_irq_return_detailed(
                        pid,
                        stack_frame.instruction_pointer.as_u64(),
                    ) {
                        kernel_core::syscall::IrqRseqOutcome::Aborted(new_rip) => {
                            stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                        }
                        kernel_core::syscall::IrqRseqOutcome::CommitPending {
                            pid: commit_pid,
                            committed_cpu,
                            preempt_seq,
                            aborted_rip,
                        } => {
                            if let Some(new_rip) = aborted_rip {
                                stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                            }
                            initial_pending_rseq_commit =
                                Some((commit_pid, committed_cpu, preempt_seq));
                        }
                        kernel_core::syscall::IrqRseqOutcome::Fault(fault) => {
                            early_rseq_fault = Some(fault);
                        }
                        kernel_core::syscall::IrqRseqOutcome::NoAction
                        | kernel_core::syscall::IrqRseqOutcome::Contended
                        | kernel_core::syscall::IrqRseqOutcome::ResidencyRetry => {}
                    }
                }
            }
            kernel_core::request_resched_from_irq();
        }
    }

    let mut rseq_fault_already_delivered = early_rseq_fault.is_some();
    let mut retry_signal_after_rseq_residency = false;
    let mut final_force_rseq_residency_retry = false;

    // VT-d fault progress: a syscall-free Ring-3 workload must not starve
    // blocking fault containment forever. EOI is complete, the interrupted
    // context held no kernel locks, kernel GS/CR3 remain active, and
    // irq_count is now zero. Temporarily enable interrupts for the fixed
    // level-triggered callback snapshot, then restore IF=0 before the existing
    // IRQ-return scheduler/IRET path. A nested timer interrupts CPL0 and therefore
    // cannot recurse into this CPL3-only soft progress point.
    {
        debug_assert!(!current_cpu().in_irq());
        debug_assert!(!x86_interrupts::are_enabled());
        x86_interrupts::enable();
        debug_assert!(x86_interrupts::are_enabled());
        // Back on the task stack with kernel GS/CR3. The IRQ hooks have
        // dropped all PCB and MM references. Send thread-directed SIGSEGV
        // before any callback or schedule (never routing to a sibling — R9-03/R10-01),
        // as a fatal default/blocked/ignored action terminates immediately.
        if let Some(fault) = early_rseq_fault {
            deliver_irq_rseq_fault_thread_directed(fault);
        } else if signal_rseq_residency_retry {
            // Forced IF=1 process-context rseq recovery for a signal-time
            // residency fault on the same CPU with unchanged preemption seq
            // (B2-02 / C-M6). Preserves any abort RIP on `stack_frame`.
            if let Some(pid) = kernel_core::process::current_pid() {
                match kernel_core::syscall::try_rseq_fixup_process_ctx_forced(
                    pid,
                    stack_frame.instruction_pointer.as_u64(),
                    true,
                ) {
                    Ok(Some(new_rip)) => {
                        stack_frame.instruction_pointer = x86_64::VirtAddr::new(new_rip);
                        retry_signal_after_rseq_residency = true;
                    }
                    Ok(None) => {
                        retry_signal_after_rseq_residency = true;
                    }
                    Err(fault) => {
                        rseq_fault_already_delivered = true;
                        deliver_irq_rseq_fault_thread_directed(fault);
                    }
                }
            }
        }
        kernel_core::drain_requested_soft_progress();
        if let Some((sig_pid, retarget_shared, promote_frame)) = irq_signal_post {
            kernel_core::syscall::finish_irq_signal_delivery(
                sig_pid,
                retarget_shared,
                promote_frame,
            );
        }
        // Deliver pending per-thread PTRACE_ATTACH / PTRACE_INTERRUPT
        // stops to CPU-bound Ring-3 tracees at this safe CPL3 progress point
        // (EOI/FPU done, irq_count == 0, IRQs enabled, no kernel locks held).
        let mut ptrace_deliver_handler = false;
        if kernel_core::process::active_ptrace_count() > 0 {
            let mut frame = kernel_core::SyscallFrame {
                rax: gpr.rax,
                rcx: gpr.rcx,
                rdx: gpr.rdx,
                rbx: gpr.rbx,
                rsp: stack_frame.stack_pointer.as_u64(),
                rbp: gpr.rbp,
                rsi: gpr.rsi,
                rdi: gpr.rdi,
                r8: gpr.r8,
                r9: gpr.r9,
                r10: gpr.r10,
                r11: gpr.r11,
                r12: gpr.r12,
                r13: gpr.r13,
                r14: gpr.r14,
                r15: gpr.r15,
            };
            let mut rip = stack_frame.instruction_pointer.as_u64();
            let mut rflags = stack_frame.cpu_flags.bits();
            match kernel_core::syscall::handle_ptrace_irq_stop(&mut frame, &mut rip, &mut rflags) {
                kernel_core::syscall::PtraceTrapOutcome::NotHandled => {}
                outcome @ (kernel_core::syscall::PtraceTrapOutcome::Resumed
                | kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler) => {
                    gpr.rax = frame.rax;
                    gpr.rcx = frame.rcx;
                    gpr.rdx = frame.rdx;
                    gpr.rbx = frame.rbx;
                    gpr.rbp = frame.rbp;
                    gpr.rsi = frame.rsi;
                    gpr.rdi = frame.rdi;
                    gpr.r8 = frame.r8;
                    gpr.r9 = frame.r9;
                    gpr.r10 = frame.r10;
                    gpr.r11 = frame.r11;
                    gpr.r12 = frame.r12;
                    gpr.r13 = frame.r13;
                    gpr.r14 = frame.r14;
                    gpr.r15 = frame.r15;
                    set_ptrace_return(stack_frame, rip, frame.rsp);
                    stack_frame.cpu_flags = x86_64::registers::rflags::RFlags::from_bits_retain(
                        (rflags & crate::syscall::RFLAGS_USER_MASK) | 0x202,
                    );
                    if matches!(
                        outcome,
                        kernel_core::syscall::PtraceTrapOutcome::ResumedWithHandler
                    ) {
                        ptrace_deliver_handler = true;
                    }
                }
                kernel_core::syscall::PtraceTrapOutcome::Fatal(pid, code) => {
                    x86_interrupts::disable();
                    terminate_from_trap(stack_frame, gpr, pid, ExceptionExit::Pending(code));
                }
            }
        }
        x86_interrupts::disable();
        debug_assert!(!x86_interrupts::are_enabled());
        // If the tracer approved a caught signal during this timer-IRQ stop,
        // build the user signal frame immediately via the stack-growing task-context
        // path (matching `#DB`/`#BP` stops) so a CPU-bound tracee whose frame
        // extends below the committed stack floor never loops deferring delivery.
        // If signal-time rseq residency recovery just succeeded with IF=1 and
        // no ptrace stop already delivered a handler, immediately retry IRQ
        // signal delivery using the updated `stack_frame.instruction_pointer`
        // (which preserves any abort RIP from process-context rseq fixup).
        if retry_signal_after_rseq_residency
            && !ptrace_deliver_handler
            && !rseq_fault_already_delivered
        {
            if let Some(pid) = kernel_core::process::current_pid() {
                if let Some((
                    mut rip,
                    rsp,
                    rflags,
                    rax,
                    rbx,
                    rcx,
                    rdx,
                    rsi,
                    rdi,
                    rbp,
                    r8,
                    r9,
                    r10,
                    r11,
                    r12,
                    r13,
                    r14,
                    r15,
                )) = extract_irq_user_context(gpr, stack_frame)
                {
                    let mut fpu_state = AlignedFpuBuf::zeroed();
                    if unsafe { try_capture_irq_sigframe_fpu(pid, &mut fpu_state) } {
                        match kernel_core::syscall::try_deliver_signal_on_irq_return(
                            pid as u64,
                            &mut rip,
                            rsp,
                            rflags,
                            rax,
                            rbx,
                            rcx,
                            rdx,
                            rsi,
                            rdi,
                            rbp,
                            r8,
                            r9,
                            r10,
                            r11,
                            r12,
                            r13,
                            r14,
                            r15,
                            &fpu_state.0,
                            &mut initial_pending_rseq_commit,
                        ) {
                            Ok(Some(redir)) => {
                                gpr.rax = 0;
                                gpr.rbx = rbx;
                                gpr.rcx = rcx;
                                gpr.rdx = redir.rdx;
                                gpr.rsi = redir.rsi;
                                gpr.rdi = redir.rdi;
                                gpr.rbp = rbp;
                                gpr.r8 = r8;
                                gpr.r9 = r9;
                                gpr.r10 = r10;
                                gpr.r11 = r11;
                                gpr.r12 = r12;
                                gpr.r13 = r13;
                                gpr.r14 = r14;
                                gpr.r15 = r15;
                                stack_frame.instruction_pointer =
                                    x86_64::VirtAddr::new(redir.handler_rip);
                                stack_frame.stack_pointer =
                                    x86_64::VirtAddr::new(redir.handler_rsp);
                                stack_frame.cpu_flags =
                                    x86_64::registers::rflags::RFlags::from_bits_truncate(
                                        redir.new_rflags,
                                    );
                                if redir.retarget_shared || redir.promote_frame.is_some() {
                                    x86_interrupts::enable();
                                    kernel_core::syscall::finish_irq_signal_delivery(
                                        pid,
                                        redir.retarget_shared,
                                        redir.promote_frame,
                                    );
                                    x86_interrupts::disable();
                                }
                            }
                            Ok(None) => {
                                if rip != stack_frame.instruction_pointer.as_u64() {
                                    stack_frame.instruction_pointer = x86_64::VirtAddr::new(rip);
                                }
                            }
                            Err(kernel_core::syscall::IrqSignalDeliveryError::RseqFault(fault)) => {
                                rseq_fault_already_delivered = true;
                                x86_interrupts::enable();
                                deliver_irq_rseq_fault_thread_directed(fault);
                                x86_interrupts::disable();
                            }
                            Err(
                                kernel_core::syscall::IrqSignalDeliveryError::RseqResidencyRetry,
                            ) => {
                                final_force_rseq_residency_retry = true;
                            }
                        }
                    }
                }
            }
        }

        if ptrace_deliver_handler {
            if let Some(pid) = kernel_core::process::current_pid() {
                if let Some((
                    rip,
                    rsp,
                    rflags,
                    rax,
                    rbx,
                    rcx,
                    rdx,
                    rsi,
                    rdi,
                    rbp,
                    r8,
                    r9,
                    r10,
                    r11,
                    r12,
                    r13,
                    r14,
                    r15,
                )) = extract_irq_user_context(gpr, stack_frame)
                {
                    let mut fpu_state = AlignedFpuBuf::zeroed();
                    unsafe {
                        capture_exception_sigframe_fpu_and_enable_irqs(pid, &mut fpu_state);
                    }
                    let outcome = kernel_core::syscall::deliver_ptrace_handler_on_exception_return(
                        pid as u64,
                        rip,
                        rsp,
                        rflags,
                        rax,
                        rbx,
                        rcx,
                        rdx,
                        rsi,
                        rdi,
                        rbp,
                        r8,
                        r9,
                        r10,
                        r11,
                        r12,
                        r13,
                        r14,
                        r15,
                        &fpu_state.0,
                        None,
                    );
                    x86_interrupts::disable();
                    match outcome {
                        kernel_core::syscall::ExceptionSignalOutcome::Redirected(redir) => {
                            gpr.rax = 0;
                            gpr.rdi = redir.rdi;
                            gpr.rsi = redir.rsi;
                            gpr.rdx = redir.rdx;
                            stack_frame.instruction_pointer =
                                x86_64::VirtAddr::new(redir.handler_rip);
                            stack_frame.stack_pointer = x86_64::VirtAddr::new(redir.handler_rsp);
                            stack_frame.cpu_flags =
                                x86_64::registers::rflags::RFlags::from_bits_truncate(
                                    redir.new_rflags,
                                );
                        }
                        kernel_core::syscall::ExceptionSignalOutcome::Fatal(code) => {
                            terminate_from_trap(stack_frame, gpr, pid, ExceptionExit::Fatal(code));
                        }
                        kernel_core::syscall::ExceptionSignalOutcome::NotDeliverable => {}
                    }
                }
            }
        }
    }

    // If a paced `sch_fq` TX deadline matured while CPU-bound Ring-3 code was
    // running without syscalls, drain or wake `SoftirqVec::NetTx` now on the
    // task's own kernel stack (zero kernel locks held, `!in_irq()`) before
    // returning to user mode.
    if kernel_core::softirq::has_pending_net_tx_softirq() {
        x86_interrupts::enable();
        kernel_core::softirq::drain_or_wake_net_tx_on_user_irq_exit();
        x86_interrupts::disable();
    }

    // Check need_resched with IRQs off immediately before iretq.
    //
    // VULNERABILITY: The previous code only called request_resched_from_irq() which sets
    // a flag, but never actually checked it before returning. A user-mode infinite loop
    // that never makes syscalls could monopolize the CPU indefinitely, starving other tasks.
    //
    // FIX: Check need_resched with interrupts DISABLED (they are disabled throughout this
    // x86-interrupt handler), and if set, invoke the scheduler. The x86-interrupt calling
    // convention keeps IRQs disabled from entry through return, and iretq atomically restores
    // RFLAGS (re-enabling IF), so there's no window between the check and the actual return
    // where an IRQ could set need_resched and be missed.
    //
    // SAFETY: Only preempt when returning to user mode (RPL==3). Kernel code is non-preemptible.
    // The scheduler must not re-enable interrupts, or we reintroduce the race. We use
    // x86_interrupts::without_interrupts() which is a no-op when IRQs are already disabled,
    // ensuring the scheduler runs with IRQs off.
    // Unconditional registration-aware final rseq check (R9-02): even if
    // `handle_ptrace_irq_stop()` or another CPL3 progress hook switched this
    // task out and resumed it on another CPU with both scheduling flags now
    // clear, reconcile `rseq(2)` under `IF=0` before `iretq`. When no thread
    // has registered `rseq`, `any_rseq_registered_fast()` is a single relaxed
    // load returning `false`.
    let need_final_rseq =
        !rseq_fault_already_delivered && kernel_core::syscall::any_rseq_registered_fast();
    if current_cpu().need_resched.load(Ordering::Acquire)
        || kernel_core::scheduler_hook::is_mandatory_desched_pending()
        || need_final_rseq
        || initial_pending_rseq_commit.is_some()
        || final_force_rseq_residency_retry
    {
        let mut user_rip = stack_frame.instruction_pointer.as_u64();
        finalize_irq_exit_user_resched_and_rseq(
            &mut user_rip,
            need_final_rseq,
            rseq_fault_already_delivered,
            initial_pending_rseq_commit,
            final_force_rseq_residency_retry,
            || current_cpu().need_resched.load(Ordering::Acquire),
            kernel_core::scheduler_hook::is_mandatory_desched_pending,
            || {
                x86_interrupts::without_interrupts(|| {
                    kernel_core::scheduler_hook::force_reschedule_from_irq();
                });
            },
            || {
                x86_interrupts::enable();
                core::hint::spin_loop();
                x86_interrupts::disable();
            },
            |rip| {
                let Some(pid) = kernel_core::process::current_pid() else {
                    return IrqExitRseqStep::NoAction;
                };
                match kernel_core::syscall::try_rseq_on_irq_return_detailed(pid, rip) {
                    kernel_core::syscall::IrqRseqOutcome::NoAction => IrqExitRseqStep::NoAction,
                    kernel_core::syscall::IrqRseqOutcome::Aborted(new_rip) => {
                        IrqExitRseqStep::Aborted(new_rip)
                    }
                    kernel_core::syscall::IrqRseqOutcome::Contended => IrqExitRseqStep::Contended,
                    kernel_core::syscall::IrqRseqOutcome::CommitPending {
                        pid,
                        committed_cpu,
                        preempt_seq,
                        aborted_rip,
                    } => IrqExitRseqStep::CommitPending {
                        pid,
                        committed_cpu,
                        preempt_seq,
                        aborted_rip,
                    },
                    kernel_core::syscall::IrqRseqOutcome::ResidencyRetry => {
                        IrqExitRseqStep::ResidencyRetry
                    }
                    kernel_core::syscall::IrqRseqOutcome::Fault(fault) => {
                        IrqExitRseqStep::Fault(fault)
                    }
                }
            },
            |rip, force_reconcile| {
                // Recoverable usercopy residency retry with IF=1 so demand-paging /
                // swap-in can bring in a valid nonresident `rseq` page (B-06 / B2-02).
                x86_interrupts::enable();
                let res = match kernel_core::process::current_pid() {
                    Some(pid) => kernel_core::syscall::try_rseq_fixup_process_ctx_forced(
                        pid,
                        rip,
                        force_reconcile,
                    ),
                    None => Ok(None),
                };
                x86_interrupts::disable();
                res
            },
            kernel_core::syscall::try_commit_rseq_last_cpu,
            |fault| {
                // Safe CPL3 point: EOI complete, irq_count == 0, kernel GS/CR3
                // active, no locks held. Briefly unmask IRQs to deliver
                // thread-directed SIGSEGV (terminating if default/blocked/ignored),
                // then re-disable IRQs before the loop rechecks mandatory
                // scheduling obligations.
                x86_interrupts::enable();
                deliver_irq_rseq_fault_thread_directed(fault);
                x86_interrupts::disable();
            },
        );
        stack_frame.instruction_pointer = x86_64::VirtAddr::new(user_rip);
    }
}

/// Enforce Linux `force_sigsegv(SIGSEGV)` termination for an invalid/corrupt
/// `rseq(2)` ABI area observed on IRQ return (R9-03 / R10-01 / R11-01 / B-05).
///
/// Uses the shared [`kernel_core::signal::terminate_rseq_fault_self`] helper so
/// IRQ return, syscall return, and signal delivery record identical
/// `WIFSIGNALED(SIGSEGV)` wait-status metadata.
#[cold]
fn deliver_irq_rseq_fault_thread_directed(fault: kernel_core::syscall::IrqRseqFault) {
    if let Some(pid) = fault.into_current_target(current_pid()) {
        kernel_core::signal::terminate_rseq_fault_self(pid);
    }
}

/// Final Ring-3 IRQ-return scheduling + post-migration `rseq(2)`
/// reconciliation loop (R5-1 / R8-02 / R9-01 / R9-02 / R9-03).
///
/// Entry and exit invariant: `IF=0` (interrupts disabled).
/// - Runs `force_resched_irq_off` whenever `need_resched` or
///   `is_mandatory_pending` is armed.
/// - Preserves any unsatisfied mandatory descheduling obligation across
///   transient lock contention via `brief_unmask_and_relock`.
/// - Reconciles `rseq(2)` under `IF=0` whenever `initial_need_rseq_reconcile`
///   is set (covering ptrace-stop/soft-progress migrations even when no further
///   reschedule is pending) OR after any scheduling attempt:
///   - `Aborted(new_rip)`: redirects `*user_rip` and completes.
///   - `Contended`: briefly unmasks and retries from the top (rechecking
///     mandatory desched).
///   - `CommitPending { pid, committed_cpu, aborted_rip }`: IMMEDIATELY preserves
///     `aborted_rip` in `*user_rip`, unmasks, commits `proc.rseq_last_cpu` via
///     `try_commit_last_cpu`, and re-verifies `rseq` + mandatory desched under
///     `IF=0` so `rseq_last_cpu` is never silently lost and any further migration
///     during the retry window is caught.
///   - `Fault(fault)`: delivers thread-directed `SIGSEGV` at most once across
///     the entire IRQ exit (honoring `initial_rseq_fault_delivered`), then
///     rechecks mandatory desched under `IF=0`.
enum IrqExitRseqStep<F> {
    NoAction,
    Aborted(u64),
    Contended,
    CommitPending {
        pid: usize,
        committed_cpu: u32,
        preempt_seq: u16,
        aborted_rip: Option<u64>,
    },
    ResidencyRetry,
    Fault(F),
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finalize_irq_exit_user_resched_and_rseq<
    F,
    NeedResched,
    IsMandatory,
    ForceResched,
    BriefUnmask,
    TryRseq,
    RetryRseqProcessCtx,
    TryCommitLastCpu,
    DeliverFault,
>(
    user_rip: &mut u64,
    initial_need_rseq_reconcile: bool,
    initial_rseq_fault_delivered: bool,
    initial_pending_commit: Option<(usize, u32, u16)>,
    initial_force_residency_retry: bool,
    mut need_resched: NeedResched,
    mut is_mandatory_pending: IsMandatory,
    mut force_resched_irq_off: ForceResched,
    mut brief_unmask_and_relock: BriefUnmask,
    mut try_rseq: TryRseq,
    mut retry_rseq_process_ctx: RetryRseqProcessCtx,
    mut try_commit_last_cpu: TryCommitLastCpu,
    mut deliver_fault: DeliverFault,
) where
    NeedResched: FnMut() -> bool,
    IsMandatory: FnMut() -> bool,
    ForceResched: FnMut(),
    BriefUnmask: FnMut(),
    TryRseq: FnMut(u64) -> IrqExitRseqStep<F>,
    RetryRseqProcessCtx: FnMut(u64, bool) -> Result<Option<u64>, F>,
    TryCommitLastCpu: FnMut(usize, u32, u16) -> Result<(), ()>,
    DeliverFault: FnMut(F),
{
    let mut rseq_fault_delivered = initial_rseq_fault_delivered;
    let mut need_rseq_reconcile = initial_need_rseq_reconcile && !rseq_fault_delivered;
    let mut pending_commit = initial_pending_commit;
    let mut force_residency_retry = initial_force_residency_retry && !rseq_fault_delivered;
    loop {
        if need_resched() || is_mandatory_pending() {
            force_resched_irq_off();
            if !rseq_fault_delivered {
                need_rseq_reconcile = true;
            }
            if is_mandatory_pending() {
                brief_unmask_and_relock();
                continue;
            }
        }
        if force_residency_retry && !rseq_fault_delivered {
            force_residency_retry = false;
            match retry_rseq_process_ctx(*user_rip, true) {
                Ok(aborted_rip) => {
                    if let Some(new_rip) = aborted_rip {
                        *user_rip = new_rip;
                    }
                    need_rseq_reconcile = true;
                    continue;
                }
                Err(fault) => {
                    rseq_fault_delivered = true;
                    need_rseq_reconcile = false;
                    deliver_fault(fault);
                    continue;
                }
            }
        }
        if let Some((pid, committed_cpu, preempt_seq)) = pending_commit {
            if try_commit_last_cpu(pid, committed_cpu, preempt_seq).is_ok() {
                pending_commit = None;
                // Re-check `try_rseq` once after committing `rseq_last_cpu` in
                // case the task migrated or was preempted again while unmasked.
                if !rseq_fault_delivered {
                    need_rseq_reconcile = true;
                }
            } else {
                brief_unmask_and_relock();
                continue;
            }
        }
        if need_rseq_reconcile && !rseq_fault_delivered {
            match try_rseq(*user_rip) {
                IrqExitRseqStep::NoAction => {
                    need_rseq_reconcile = false;
                }
                IrqExitRseqStep::Aborted(new_rip) => {
                    *user_rip = new_rip;
                    need_rseq_reconcile = false;
                }
                IrqExitRseqStep::Contended => {
                    brief_unmask_and_relock();
                    continue;
                }
                IrqExitRseqStep::CommitPending {
                    pid,
                    committed_cpu,
                    preempt_seq,
                    aborted_rip,
                } => {
                    if let Some(new_rip) = aborted_rip {
                        *user_rip = new_rip;
                    }
                    pending_commit = Some((pid, committed_cpu, preempt_seq));
                    brief_unmask_and_relock();
                    continue;
                }
                IrqExitRseqStep::ResidencyRetry => {
                    match retry_rseq_process_ctx(*user_rip, false) {
                        Ok(aborted_rip) => {
                            if let Some(new_rip) = aborted_rip {
                                *user_rip = new_rip;
                            }
                            // Re-verify under IF=0 in case another migration or
                            // preemption occurred while IRQs were enabled.
                            need_rseq_reconcile = true;
                            continue;
                        }
                        Err(fault) => {
                            rseq_fault_delivered = true;
                            need_rseq_reconcile = false;
                            deliver_fault(fault);
                            continue;
                        }
                    }
                }
                IrqExitRseqStep::Fault(fault) => {
                    rseq_fault_delivered = true;
                    need_rseq_reconcile = false;
                    deliver_fault(fault);
                    continue;
                }
            }
        }
        if !is_mandatory_pending()
            && pending_commit.is_none()
            && !need_rseq_reconcile
            && !force_residency_retry
        {
            break;
        }
    }
}

/// Pin the `IrqGprFrame` layout against the
/// `timer_interrupt_stub` push order. A mismatch between the asm push sequence and the
/// `#[repr(C)]` field order would make the body read the WRONG register (and SLICE 3b
/// would build a corrupt signal frame) — but worse, a size/offset drift triple-faults
/// the kernel on the very first timer tick with no diagnostic. This boot-time
/// `offset_of!` assertion is the only defense that localizes such a mis-wire. Pure.
pub fn run_irq_gpr_frame_layout_self_test() {
    use core::mem::{offset_of, size_of};
    // Push order: rax FIRST (highest addr), r15 LAST (lowest addr == &IrqGprFrame).
    // So r15 is at offset 0 and rax is at offset 0x70 (14 * 8).
    assert_eq!(offset_of!(IrqGprFrame, r15), 0x00, "r15 offset");
    assert_eq!(offset_of!(IrqGprFrame, r14), 0x08, "r14 offset");
    assert_eq!(offset_of!(IrqGprFrame, r13), 0x10, "r13 offset");
    assert_eq!(offset_of!(IrqGprFrame, r12), 0x18, "r12 offset");
    assert_eq!(offset_of!(IrqGprFrame, r11), 0x20, "r11 offset");
    assert_eq!(offset_of!(IrqGprFrame, r10), 0x28, "r10 offset");
    assert_eq!(offset_of!(IrqGprFrame, r9), 0x30, "r9 offset");
    assert_eq!(offset_of!(IrqGprFrame, r8), 0x38, "r8 offset");
    assert_eq!(offset_of!(IrqGprFrame, rbp), 0x40, "rbp offset");
    assert_eq!(offset_of!(IrqGprFrame, rdi), 0x48, "rdi offset");
    assert_eq!(offset_of!(IrqGprFrame, rsi), 0x50, "rsi offset");
    assert_eq!(offset_of!(IrqGprFrame, rdx), 0x58, "rdx offset");
    assert_eq!(offset_of!(IrqGprFrame, rcx), 0x60, "rcx offset");
    assert_eq!(offset_of!(IrqGprFrame, rbx), 0x68, "rbx offset");
    assert_eq!(offset_of!(IrqGprFrame, rax), 0x70, "rax offset");
    // The whole block is exactly 15 GPRs, and the stub's offset constant must match.
    assert_eq!(size_of::<IrqGprFrame>(), 0x78, "IrqGprFrame size");
    assert_eq!(IRQ_GPR_FRAME_BYTES, 0x78, "IRQ_GPR_FRAME_BYTES");
    assert_eq!(
        size_of::<IrqGprFrame>(),
        IRQ_GPR_FRAME_BYTES,
        "IrqGprFrame size must equal the stub's GPR-block byte offset"
    );
}

/// IRQ 1 - Keyboard Interrupt (键盘中断)
///
/// Saves/restores FPU state to prevent corruption.
/// Uses irq_enter/irq_exit for proper IRQ context tracking on SMP.
extern "C" fn keyboard_interrupt_handler(_stack_frame: &mut InterruptStackFrameValue) {
    // Immediately restore SMAP protection
    clac_if_smap();

    // Mark entering IRQ context
    current_cpu().irq_enter();

    INTERRUPT_STATS.keyboard.fetch_add(1, Ordering::Relaxed);
    // Track hardware interrupts in per-CPU observability counters
    increment_counter(TraceCounter::Interrupts, 1);

    // Drain pending i8042 bytes routed strictly by status bit 5 (AUX_OBF) so
    // keyboard and PS/2 mouse IRQs can never steal bytes from each other.
    let mut woke_kbd = false;
    let mut woke_mouse = false;
    for _ in 0..16 {
        let status: u8;
        unsafe {
            core::arch::asm!("in al, 0x64", out("al") status, options(nostack, nomem));
        }
        if (status & 0x01) == 0 {
            break;
        }
        let byte: u8;
        unsafe {
            core::arch::asm!("in al, 0x60", out("al") byte, options(nostack, nomem));
        }
        if (status & 0x20) != 0 {
            if let Some(pkt) = drivers::keyboard::push_ps2_mouse_byte(byte) {
                kernel_core::evdev::push_mouse_packet_irq(pkt.buttons, pkt.dx, pkt.dy, pkt.wheel);
                woke_mouse = true;
            }
        } else {
            if !drivers::keyboard::is_console_translation_off() {
                drivers::push_scancode(byte);
                woke_kbd = true;
            }
            kernel_core::evdev::push_ps2_scancode_irq(byte);
        }
    }

    if woke_kbd {
        kernel_core::wake_stdin_waiters();
    }
    if woke_kbd || woke_mouse {
        kernel_core::request_resched_from_irq();
    }

    // 发送 EOI 到 PIC
    unsafe {
        core::arch::asm!("mov al, 0x20; out 0x20, al", options(nostack, nomem));
        // Also ack LAPIC for ExtINT mode
        apic::lapic_eoi();
    }

    // Mark leaving IRQ context
    current_cpu().irq_exit();
}

/// IRQ 12 - PS/2 Auxiliary Mouse Interrupt (vector 44)
extern "C" fn mouse_interrupt_handler(_stack_frame: &mut InterruptStackFrameValue) {
    clac_if_smap();
    current_cpu().irq_enter();

    increment_counter(TraceCounter::Interrupts, 1);

    let mut woke_kbd = false;
    let mut woke_mouse = false;
    for _ in 0..16 {
        let status: u8;
        unsafe {
            core::arch::asm!("in al, 0x64", out("al") status, options(nostack, nomem));
        }
        if (status & 0x01) == 0 {
            break;
        }
        let byte: u8;
        unsafe {
            core::arch::asm!("in al, 0x60", out("al") byte, options(nostack, nomem));
        }
        if (status & 0x20) != 0 {
            if let Some(pkt) = drivers::keyboard::push_ps2_mouse_byte(byte) {
                kernel_core::evdev::push_mouse_packet_irq(pkt.buttons, pkt.dx, pkt.dy, pkt.wheel);
                woke_mouse = true;
            }
        } else {
            if !drivers::keyboard::is_console_translation_off() {
                drivers::push_scancode(byte);
                woke_kbd = true;
            }
            kernel_core::evdev::push_ps2_scancode_irq(byte);
        }
    }

    if woke_kbd {
        kernel_core::wake_stdin_waiters();
    }
    if woke_kbd || woke_mouse {
        kernel_core::request_resched_from_irq();
    }

    unsafe {
        pic_send_eoi(12);
        apic::lapic_eoi();
    }

    current_cpu().irq_exit();
}

/// IRQ 4 - Serial COM1 Interrupt (串口中断)
///
/// 处理串口接收数据，用于 `-nographic` 模式下的键盘输入
///
/// 注意：16550 UART 有16字节的 FIFO 缓冲区，必须有界循环读取可用数据，
/// 防止持续 RX 流或浮空串口 (`LSR == 0xFF`) 在 `IF == 0` 下卡死 CPU。
///
/// Uses irq_enter/irq_exit for proper IRQ context tracking on SMP.
extern "C" fn serial_interrupt_handler(_stack_frame: &mut InterruptStackFrameValue) {
    // Immediately restore SMAP protection
    clac_if_smap();

    // Mark entering IRQ context
    current_cpu().irq_enter();

    let mut received_any = false;
    let mut tty_signal_latched = false;

    // Drain RX FIFO (bounded to 64 bytes per pass; break on LSR == 0xFF), then
    // emit one bounded async TX burst, then re-check RX once so an RX byte
    // arriving during TX drain never leaves edge-triggered 8259 PIC IRQ4 stuck high.
    for pass in 0..2 {
        for _ in 0..64 {
            // 检查是否有数据可读 (LSR bit 0 = Data Ready)
            let lsr: u8;
            unsafe {
                core::arch::asm!("in al, dx", out("al") lsr, in("dx") (SERIAL_PORT + 5), options(nostack, nomem));
            }

            // 浮空/不存在的 UART 返回 0xFF，或无数据可读时立即退出循环
            if lsr == 0xFF || (lsr & 0x01) == 0 {
                break;
            }

            // 读取数据
            let data: u8;
            unsafe {
                core::arch::asm!("in al, dx", out("al") data, in("dx") SERIAL_PORT, options(nostack, nomem));
            }

            // BusyBox: classify control characters (^C/^Z/^\) lock-free
            // in IRQ context and push ordinary data (with ICRNL translation).
            match kernel_core::tty::on_rx_byte_irq(data) {
                kernel_core::tty::RxAction::Signal => {
                    tty_signal_latched = true;
                }
                kernel_core::tty::RxAction::Data(ch) => {
                    if drivers::keyboard::push_char(ch) {
                        received_any = true;
                    }
                }
            }
        }

        if pass == 0 {
            // Service any pending TLB shootdown immediately under IF=0 so
            // back-to-back PIC ExtINT (IRQ4) bursts never delay remote ACKs.
            if tlb_shootdown::has_pending_shootdown() {
                tlb_shootdown::handle_shootdown_ipi();
            }
            if tlb_shootdown::has_pending_membarrier() {
                tlb_shootdown::handle_membarrier_ipi();
            }
            let yield_to_lapic = tlb_shootdown::has_pending_shootdown()
                || tlb_shootdown::has_pending_membarrier()
                || current_cpu().need_resched.load(Ordering::Acquire);
            drivers::vga_buffer::serial_tx_irq_drain(yield_to_lapic);
            if tlb_shootdown::has_pending_shootdown() {
                tlb_shootdown::handle_shootdown_ipi();
            }
            if tlb_shootdown::has_pending_membarrier() {
                tlb_shootdown::handle_membarrier_ipi();
            }
        }

        let lsr: u8;
        unsafe {
            core::arch::asm!("in al, dx", out("al") lsr, in("dx") (SERIAL_PORT + 5), options(nostack, nomem));
        }
        if lsr == 0xFF || (lsr & 0x01) == 0 {
            break;
        }
    }

    // 如果收到了输入或锁存了 TTY 作业控制信号，唤醒等待输入的进程并请求重调度
    if tty_signal_latched {
        kernel_core::request_soft_progress_from_irq();
    }
    if received_any || tty_signal_latched {
        // 唤醒等待 stdin 输入的进程
        kernel_core::wake_stdin_waiters();
        kernel_core::request_resched_from_irq();
    }

    // 发送 EOI 到 PIC
    unsafe {
        core::arch::asm!("mov al, 0x20; out 0x20, al", options(nostack, nomem));
        // Also ack LAPIC for ExtINT mode
        apic::lapic_eoi();
    }

    // Mark leaving IRQ context
    current_cpu().irq_exit();
}

/// 触发断点异常（用于测试）
pub fn trigger_breakpoint() {
    x86_64::instructions::interrupts::int3();
}

/// 触发页错误（用于测试）
pub fn trigger_page_fault() {
    unsafe {
        let ptr = 0xdeadbeef as *mut u8;
        *ptr = 42;
    }
}

// ============================================================================
// 8259 PIC (Programmable Interrupt Controller) 支持
// ============================================================================

/// PIC 端口定义
const PIC1_CMD: u16 = 0x20; // 主 PIC 命令端口
const PIC1_DATA: u16 = 0x21; // 主 PIC 数据端口
const PIC2_CMD: u16 = 0xA0; // 从 PIC 命令端口
const PIC2_DATA: u16 = 0xA1; // 从 PIC 数据端口

/// PIC 中断向量偏移
pub const PIC1_OFFSET: u8 = 0x20; // 主 PIC: IRQ 0-7 -> 向量 32-39
pub const PIC2_OFFSET: u8 = 0x28; // 从 PIC: IRQ 8-15 -> 向量 40-47

/// 等待 I/O 完成（用于 PIC 初始化时的延迟）
#[inline]
unsafe fn io_wait() {
    // 向未使用的端口 0x80 写入任意值，产生足够的延迟
    core::arch::asm!("out 0x80, al", in("al") 0u8, options(nostack, nomem));
}

/// 初始化并重映射 8259 PIC
///
/// 将主 PIC (IRQ 0-7) 映射到向量 offset1 开始
/// 将从 PIC (IRQ 8-15) 映射到向量 offset2 开始
///
/// # Safety
///
/// 必须在启用中断前调用。offset1 和 offset2 不得与 CPU 异常向量 (0-31) 重叠。
pub unsafe fn pic_init() {
    // 保存当前中断掩码
    let mask1: u8;
    let mask2: u8;
    core::arch::asm!("in al, dx", out("al") mask1, in("dx") PIC1_DATA, options(nostack, nomem));
    core::arch::asm!("in al, dx", out("al") mask2, in("dx") PIC2_DATA, options(nostack, nomem));

    // ICW1: 开始初始化序列（边沿触发，级联模式，需要 ICW4）
    core::arch::asm!("out dx, al", in("dx") PIC1_CMD, in("al") 0x11u8, options(nostack, nomem));
    io_wait();
    core::arch::asm!("out dx, al", in("dx") PIC2_CMD, in("al") 0x11u8, options(nostack, nomem));
    io_wait();

    // ICW2: 设置中断向量偏移
    core::arch::asm!("out dx, al", in("dx") PIC1_DATA, in("al") PIC1_OFFSET, options(nostack, nomem));
    io_wait();
    core::arch::asm!("out dx, al", in("dx") PIC2_DATA, in("al") PIC2_OFFSET, options(nostack, nomem));
    io_wait();

    // ICW3: 配置级联
    // 主 PIC: IR2 连接从 PIC (位掩码 0x04)
    core::arch::asm!("out dx, al", in("dx") PIC1_DATA, in("al") 4u8, options(nostack, nomem));
    io_wait();
    // 从 PIC: 级联标识为 2
    core::arch::asm!("out dx, al", in("dx") PIC2_DATA, in("al") 2u8, options(nostack, nomem));
    io_wait();

    // ICW4: 设置 8086/88 模式
    core::arch::asm!("out dx, al", in("dx") PIC1_DATA, in("al") 0x01u8, options(nostack, nomem));
    io_wait();
    core::arch::asm!("out dx, al", in("dx") PIC2_DATA, in("al") 0x01u8, options(nostack, nomem));
    io_wait();

    // Keep all 8259 PIC IRQ lines masked while early boot and self-tests run
    // with IF=0 on the BSP. Otherwise firmware/boot PIT ticks or i8042 probe
    // edges latch an external pending IRQ on BSP LINT0 before `sti`. Runtime
    // lines are unmasked by `unmask_boot_pic_irqs()` and `apic::init_bsp_tick()`
    // right before `sti`.
    let new_mask1: u8 = 0xFF;
    let new_mask2: u8 = 0xFF;
    core::arch::asm!("out dx, al", in("dx") PIC1_DATA, in("al") new_mask1, options(nostack, nomem));
    core::arch::asm!("out dx, al", in("dx") PIC2_DATA, in("al") new_mask2, options(nostack, nomem));

    klog_always!(
        "PIC initialized: IRQ0-7 -> vectors {}-{}, IRQ8-15 -> vectors {}-{}",
        PIC1_OFFSET,
        PIC1_OFFSET + 7,
        PIC2_OFFSET,
        PIC2_OFFSET + 7
    );
}

/// Unmask the legacy 8259 PIC lines used at runtime (IRQ1 keyboard, IRQ2 slave
/// cascade, IRQ4 COM1, IRQ12 PS/2 mouse) while keeping IRQ0 (PIT) masked until
/// `apic::init_bsp_tick()` explicitly enables PIT fallback or keeps it masked
/// for LAPIC TSC-deadline mode.
///
/// # Safety
///
/// Must be called on the BSP with interrupts disabled right before `sti`.
pub unsafe fn unmask_boot_pic_irqs() {
    let new_mask1: u8 = 0xE9; // 11101001 - 启用 IRQ1, IRQ2(cascade), IRQ4 (IRQ0 由 init_bsp_tick 控制)
    let new_mask2: u8 = 0xEF; // 11101111 - 启用 IRQ12 (PS/2 mouse)
    core::arch::asm!("out dx, al", in("dx") PIC1_DATA, in("al") new_mask1, options(nostack, nomem));
    core::arch::asm!("out dx, al", in("dx") PIC2_DATA, in("al") new_mask2, options(nostack, nomem));
}

/// OCW3 command: read 8259 PIC In-Service Register (ISR).
const PIC_OCW3_READ_ISR: u8 = 0x0B;

/// Count of 8259 master spurious IRQ7 interrupts (vector 39, ISR bit 7 clear).
static PIC_SPURIOUS_IRQ7_COUNT: AtomicU64 = AtomicU64::new(0);
/// Count of 8259 slave spurious IRQ15 interrupts (vector 47, ISR bit 7 clear).
static PIC_SPURIOUS_IRQ15_COUNT: AtomicU64 = AtomicU64::new(0);
/// Count of unexpected external vectors (32..=255) hitting the default gate.
static UNEXPECTED_VECTOR_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of 8259 master spurious IRQ7 interrupts observed since boot.
#[inline]
pub fn pic_spurious_irq7_count() -> u64 {
    PIC_SPURIOUS_IRQ7_COUNT.load(Ordering::Relaxed)
}

/// Number of 8259 slave spurious IRQ15 interrupts observed since boot.
#[inline]
pub fn pic_spurious_irq15_count() -> u64 {
    PIC_SPURIOUS_IRQ15_COUNT.load(Ordering::Relaxed)
}

/// Number of unexpected external interrupts (vectors 32..=255) observed since boot.
#[inline]
pub fn unexpected_interrupt_count() -> u64 {
    UNEXPECTED_VECTOR_COUNT.load(Ordering::Relaxed)
}

/// EOI decision for 8259 PIC IRQ7 (master) or IRQ15 (slave) based on OCW3 ISR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PicSpuriousDecision {
    spurious: bool,
    eoi_master: bool,
    eoi_slave: bool,
}

/// Classify an 8259 PIC IRQ7 (vector 39) or IRQ15 (vector 47) interrupt from
/// the controller's OCW3 In-Service Register byte.
///
/// - Master IRQ7 (`is_slave == false`): if bit 7 is clear it is spurious ->
///   send NO EOI to either PIC. If bit 7 is set -> send master EOI only.
/// - Slave IRQ15 (`is_slave == true`): if bit 7 is clear it is spurious ->
///   send EOI to master PIC ONLY (cascade line IR2), NOT to slave PIC. If bit 7
///   is set -> send EOI to both slave and master PIC.
/// Pure decision helper for 8259 PIC IRQ7 (master) and IRQ15 (slave) spurious
/// handling, also accounting for LAPIC delivery (where 8259 PIC must NOT be
/// acknowledged) and master cascade IR2 ISR state for slave IRQ15.
#[inline]
const fn classify_pic_irq7_or_15(is_slave: bool, isr: u8) -> PicSpuriousDecision {
    classify_pic_irq_delivery(is_slave, isr, 1 << 2, false)
}

#[inline]
const fn classify_pic_irq_delivery(
    is_slave: bool,
    target_pic_isr: u8,
    master_pic_isr: u8,
    lapic_in_service: bool,
) -> PicSpuriousDecision {
    if lapic_in_service {
        // Delivered via Local APIC / IOAPIC: never issue an 8259 PIC EOI, which
        // on an AP could prematurely acknowledge an unrelated PIC IRQ on the BSP.
        return PicSpuriousDecision {
            spurious: false,
            eoi_master: false,
            eoi_slave: false,
        };
    }
    let real = (target_pic_isr & 0x80) != 0;
    if !is_slave {
        PicSpuriousDecision {
            spurious: !real,
            eoi_master: real,
            eoi_slave: false,
        }
    } else {
        let master_cascade_in_service = (master_pic_isr & (1 << 2)) != 0;
        PicSpuriousDecision {
            spurious: !real,
            eoi_master: real || master_cascade_in_service,
            eoi_slave: real,
        }
    }
}

/// 8259A specific EOI command (`OCW2 = 0x60 | irq_level`).
const PIC_OCW2_SPECIFIC_EOI_BASE: u8 = 0x60;
/// Specific EOI for master PIC cascade line IR2 (slave PIC).
const PIC1_SPECIFIC_EOI_IRQ2: u8 = PIC_OCW2_SPECIFIC_EOI_BASE | 2;
/// Specific EOI for IRQ7 (on master PIC) or IRQ15 (level 7 on slave PIC).
const PIC_SPECIFIC_EOI_LEVEL7: u8 = PIC_OCW2_SPECIFIC_EOI_BASE | 7;

/// Read the 8259 PIC In-Service Register (OCW3 = 0x0B) from `cmd_port`.
#[inline]
unsafe fn pic_read_isr(cmd_port: u16) -> u8 {
    core::arch::asm!("out dx, al", in("dx") cmd_port, in("al") PIC_OCW3_READ_ISR, options(nostack, nomem));
    let isr: u8;
    core::arch::asm!("in al, dx", out("al") isr, in("dx") cmd_port, options(nostack, nomem));
    isr
}

/// 发送 EOI (End of Interrupt) 到 PIC
///
/// # Arguments
/// * `irq` - 中断请求号 (0-15)
#[inline]
pub unsafe fn pic_send_eoi(irq: u8) {
    if irq >= 8 {
        // 从 PIC 的中断，需要同时发送 EOI 到从 PIC 和主 PIC
        core::arch::asm!("out dx, al", in("dx") PIC2_CMD, in("al") 0x20u8, options(nostack, nomem));
    }
    core::arch::asm!("out dx, al", in("dx") PIC1_CMD, in("al") 0x20u8, options(nostack, nomem));
}

/// 8259 Master PIC IRQ7 handler (vector 39).
///
/// If delivered via LAPIC, acknowledges ONLY the LAPIC without touching the
/// 8259 PIC. Otherwise checks the master PIC ISR (OCW3 0x0B): if bit 7 is
/// clear the interrupt is spurious, so it increments `PIC_SPURIOUS_IRQ7_COUNT`
/// and issues NO PIC EOI; if real, sends specific EOI for IRQ7.
extern "C" fn pic_irq7_handler(_stack_frame: &mut InterruptStackFrameValue) {
    clac_if_smap();
    current_cpu().irq_enter();
    let lapic_active = unsafe { apic::lapic_is_vector_in_service(PIC1_OFFSET + 7) };
    if lapic_active {
        unsafe {
            apic::lapic_eoi();
        }
        current_cpu().irq_exit();
        return;
    }
    let master_isr = unsafe { pic_read_isr(PIC1_CMD) };
    let decision = classify_pic_irq_delivery(false, master_isr, master_isr, false);
    if decision.spurious {
        // Pure diagnostic counter. lint-fetch-add: allow
        PIC_SPURIOUS_IRQ7_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    unsafe {
        if decision.eoi_master {
            core::arch::asm!("out dx, al", in("dx") PIC1_CMD, in("al") PIC_SPECIFIC_EOI_LEVEL7, options(nostack, nomem));
        }
    }
    current_cpu().irq_exit();
}

/// 8259 Slave PIC IRQ15 handler (vector 47).
///
/// If delivered via LAPIC (e.g. unexpected vector 47 on an AP), acknowledges
/// ONLY the LAPIC and never touches the 8259 PIC. Otherwise checks the slave
/// PIC ISR (OCW3 0x0B) and master cascade IR2 ISR: spurious IRQ15 increments
/// `PIC_SPURIOUS_IRQ15_COUNT` and issues specific EOI for cascade IR2 (`0x62`)
/// to the master PIC ONLY when master IR2 is actually in service.
extern "C" fn pic_irq15_handler(_stack_frame: &mut InterruptStackFrameValue) {
    clac_if_smap();
    current_cpu().irq_enter();
    let lapic_active = unsafe { apic::lapic_is_vector_in_service(PIC2_OFFSET + 7) };
    if lapic_active {
        unsafe {
            apic::lapic_eoi();
        }
        current_cpu().irq_exit();
        return;
    }
    let slave_isr = unsafe { pic_read_isr(PIC2_CMD) };
    let master_isr = unsafe { pic_read_isr(PIC1_CMD) };
    let decision = classify_pic_irq_delivery(true, slave_isr, master_isr, false);
    if decision.spurious {
        // Pure diagnostic counter. lint-fetch-add: allow
        PIC_SPURIOUS_IRQ15_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    unsafe {
        if decision.eoi_slave {
            core::arch::asm!("out dx, al", in("dx") PIC2_CMD, in("al") PIC_SPECIFIC_EOI_LEVEL7, options(nostack, nomem));
        }
        if decision.eoi_master {
            core::arch::asm!("out dx, al", in("dx") PIC1_CMD, in("al") PIC1_SPECIFIC_EOI_IRQ2, options(nostack, nomem));
        }
    }
    current_cpu().irq_exit();
}

/// Default catch-all handler for unallocated external interrupt vectors (32..=255).
///
/// Counts occurrences, emits a rate-limited diagnostic warning, and issues a
/// LAPIC EOI ONLY if the Local APIC In-Service Register bit for THIS EXACT
/// delivered `vector` is set (so a nested software `INT` can never prematurely
/// acknowledge an unrelated hardware IRQ in service).
extern "C" fn unexpected_vector_handler(_stack_frame: &mut InterruptStackFrameValue, vector: u8) {
    clac_if_smap();
    current_cpu().irq_enter();
    // Pure diagnostic counter. lint-fetch-add: allow
    let count = UNEXPECTED_VECTOR_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    let in_service = unsafe { apic::lapic_is_vector_in_service(vector) };
    if count <= 8 || count.is_power_of_two() {
        klog_always!(
            "IRQ: unexpected interrupt vector {} (lapic_in_service={}, count={})",
            vector,
            in_service,
            count
        );
    }
    if in_service {
        unsafe {
            apic::lapic_eoi();
        }
    }
    current_cpu().irq_exit();
}

// ============================================================================
// IPI Handlers (Inter-Processor Interrupts for SMP)
// ============================================================================

/// Reschedule IPI Handler (vector 0xFB)
///
/// Called when this CPU receives a reschedule request from another CPU.
/// This handler:
/// 1. Clears SMAP if active (CLAC)
/// 2. Sets the need_resched flag on this CPU
/// 3. Requests a reschedule from IRQ context
/// 4. Sends LAPIC EOI to acknowledge the interrupt
///
/// The actual context switch will occur at the next safe scheduling point
/// (e.g., syscall return or timer interrupt).
///
/// Uses irq_enter/irq_exit for proper IRQ context tracking on SMP.
///
/// # Safety
///
/// - Must be called with interrupts disabled (x86-interrupt calling convention)
/// - Uses LAPIC EOI (not PIC) since this is an IPI
extern "C" fn reschedule_ipi_handler(_stack_frame: &mut InterruptStackFrameValue) {
    // Clear SMAP to prevent user-page access during handler
    clac_if_smap();

    // Mark entering IRQ context
    let this_cpu = current_cpu();
    this_cpu.irq_enter();
    let cpu_id = this_cpu.cpu_id.load(Ordering::Relaxed);
    // Only this vector can acknowledge a boot-time wake attempt. No clock
    // reads or counter snapshots on behalf of the probe when disarmed.
    let receipt = kernel_core::wait_kick::probe::RESCHEDULE_PROBE.reschedule_entry(cpu_id);
    let probed = receipt.is_some();
    // C3 E1 (#90): per-CPU handled count for /proc/schedstat.
    kernel_core::process::note_ipi_handled(cpu_id);
    if let Some(record) = receipt {
        let kicks = kernel_core::wait_kick::kicks();
        record(
            kicks.is_halted(cpu_id),
            kicks.halt_exits(cpu_id),
            kernel_core::process::cpu_interrupts(cpu_id),
        );
    }

    // Reprogram local LAPIC TSC-deadline if a remote CPU armed an earlier
    // nanosecond hrtimer targeting this CPU and kicked us via Reschedule IPI.
    // Skip HPET MMIO when no hrtimer is queued on this CPU.
    let mut cached_now_ns: Option<u64> = None;
    if kernel_core::hrtimer::next_expiry_ns(cpu_id) != u64::MAX {
        let now_ns = kernel_core::time::monotonic_ns();
        cached_now_ns = Some(now_ns);
        let _ = kernel_core::hrtimer::reprogram_local_cpu(cpu_id, now_ns);
    }
    if probed {
        // A late kick can wake the *next* halt. Retire that announcement
        // before irq_exit so the BSP cannot arm it again while HLT cleanup
        // is still pending. Reuse the hrtimer or cached clock sample without
        // blocking on HPET MMIO inside the timed reschedule path; if a cached
        // sample was used, schedule a fresh heartbeat in `after_halt_exit()`
        // outside the timed wake interval so a long VM pause never leaves a
        // stale watchdog timestamp.
        let mut used_cached = false;
        trace::watchdog::cpu_exit_idle_on_irq(cpu_id, || {
            let now_ns = cached_now_ns.unwrap_or_else(|| {
                let cached = kernel_core::time::last_monotonic_ns();
                if cached != 0 {
                    used_cached = true;
                    cached
                } else {
                    kernel_core::time::monotonic_ns()
                }
            });
            now_ns / 1_000_000
        });
        if used_cached {
            kernel_core::wait_kick::mark_deferred_watchdog_heartbeat(cpu_id);
        }
    }

    // Mark this CPU as needing a reschedule
    current_cpu().set_need_resched();

    // Request reschedule from IRQ context (sets IRQ_RESCHED_PENDING)
    kernel_core::request_resched_from_irq();

    // Send LAPIC EOI (not PIC - this is an IPI)
    unsafe {
        apic::lapic_eoi();
    }

    // Mark leaving IRQ context
    current_cpu().irq_exit();
}

/// TLB Shootdown IPI Handler (vector 0xFE)
///
/// Called when this CPU receives a TLB shootdown request from another CPU.
/// This handler:
/// 1. Clears SMAP if active (CLAC)
/// 2. Delegates to mm::tlb_shootdown::handle_shootdown_ipi()
/// 3. Sends LAPIC EOI to acknowledge the interrupt
///
/// Uses irq_enter/irq_exit for proper IRQ context tracking on SMP.
///
/// # Safety
///
/// - Must be called with interrupts disabled (x86-interrupt calling convention)
/// - Uses LAPIC EOI (not PIC) since this is an IPI
extern "C" fn tlb_shootdown_ipi_handler(_stack_frame: &mut InterruptStackFrameValue) {
    // Clear SMAP to prevent user-page access during handler
    clac_if_smap();

    // Mark entering IRQ context
    let this_cpu = current_cpu();
    this_cpu.irq_enter();
    // C3 E1 (#90): per-CPU handled count for /proc/schedstat.
    kernel_core::process::note_ipi_handled(this_cpu.cpu_id.load(Ordering::Relaxed));

    // Delegate to the TLB shootdown module
    tlb_shootdown::handle_shootdown_ipi();

    // Send LAPIC EOI (not PIC - this is an IPI)
    unsafe {
        apic::lapic_eoi();
    }

    // Mark leaving IRQ context
    current_cpu().irq_exit();
}

/// Membarrier Barrier-Only IPI Handler (vector 0xF8)
///
/// Executes a full memory barrier (`SeqCst` fence) and core-serializing
/// interrupt return (`iretq`) WITHOUT reloading CR3, flushing TLB entries,
/// or touching `STATS_FULL_FLUSHES`.
extern "C" fn membarrier_ipi_handler(_stack_frame: &mut InterruptStackFrameValue) {
    clac_if_smap();

    let this_cpu = current_cpu();
    this_cpu.irq_enter();
    kernel_core::process::note_ipi_handled(this_cpu.cpu_id.load(Ordering::Relaxed));

    tlb_shootdown::handle_membarrier_ipi();

    unsafe {
        apic::lapic_eoi();
    }

    current_cpu().irq_exit();
}

/// Bitmask of CPUs (0..64) that have entered a permanent halt loop (`cli; hlt`)
/// via `panic_ipi_handler` or kexec NMI stop escalation.
pub(crate) static HALTED_CPU_MASK: AtomicU64 = AtomicU64::new(0);

/// Bitmask of peer CPUs (0..64) targeted for unmaskable NMI halt escalation
/// during kexec. Scoped strictly to unhalted peers (never the coordinating CPU)
/// so a hardware NMI on the coordinator cannot self-halt the handoff.
pub(crate) static KEXEC_HALT_NMI_MASK: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn mark_current_cpu_halted() {
    let cpu = cpu_local::current_cpu_id();
    if cpu < 64 {
        HALTED_CPU_MASK.fetch_or(1u64 << cpu, Ordering::Release);
    }
}

/// Panic IPI Handler (vector 0xFD)
///
/// Called when this CPU receives a panic broadcast from another CPU.
/// This handler:
/// 1. Clears SMAP if active (CLAC)
/// 2. Sends LAPIC EOI to acknowledge the IPI
/// 3. Disables interrupts, publishes halt acknowledgement in `HALTED_CPU_MASK`,
///    and enters a permanent halt loop
///
/// The originating CPU's panic handler broadcasts this IPI to stop all
/// other CPUs from executing further, preventing concurrent access to
/// shared data structures during panic state collection.
///
/// # Safety
///
/// - Must be called with interrupts disabled (x86-interrupt calling convention)
/// - Uses LAPIC EOI (not PIC) since this is an IPI
/// - After EOI, disables interrupts permanently and halts
extern "C" fn panic_ipi_handler(_stack_frame: &mut InterruptStackFrameValue) {
    // Immediately restore SMAP protection
    clac_if_smap();

    // Send LAPIC EOI before halting — must acknowledge the IPI to prevent
    // the LAPIC from blocking further interrupts on other vectors.
    unsafe {
        apic::lapic_eoi();
    }

    // Permanently halt this CPU. Disable interrupts first, then publish our
    // acknowledgement bit so kexec/panic coordinators know this CPU will never
    // touch memory again.
    x86_interrupts::disable();
    mark_current_cpu_halted();
    loop {
        x86_64::instructions::hlt();
    }
}

/// LAPIC Spurious Interrupt Handler (vector 0xFF)
///
/// Vector 0xFF is configured as the LAPIC Spurious Interrupt Vector Register
/// (SIVR). The LAPIC generates spurious interrupts when:
/// - An edge-triggered interrupt is retracted before delivery
/// - During APIC reinitialization or certain hardware glitches
///
/// Per Intel SDM Vol. 3A, Section 10.9: "A software handler for the spurious
/// interrupt should return without issuing an EOI."
///
/// This handler intentionally does NOT send EOI.
///
/// # Safety
///
/// - Must be called with interrupts disabled (x86-interrupt calling convention)
/// - Must NOT send EOI per Intel SDM specification
extern "C" fn spurious_interrupt_handler(_stack_frame: &mut InterruptStackFrameValue) {
    // Immediately restore SMAP protection
    clac_if_smap();

    // Intentionally no EOI — spurious interrupts must not be acknowledged.
    // Per Intel SDM Vol. 3A Section 10.9, the ISR bit is NOT set for
    // spurious interrupts, so an EOI would clear the wrong bit.
}

/// Hardware PMU counter overflow interrupt handler (vector 0xF9).
extern "C" fn pmu_overflow_handler(stack_frame: &mut InterruptStackFrameValue) {
    clac_if_smap();
    current_cpu().irq_enter();
    if crate::pmu::acknowledge_pmu_overflow() {
        let rip = stack_frame.instruction_pointer.as_u64();
        let pid = current_pid().unwrap_or(0) as u64;
        let ts = kernel_core::time::monotonic_ns();
        let cpu = cpu_local::current_cpu_id() as u32;
        kernel_core::syscall::perf_on_pmu_overflow_sample(ts, pid, rip, cpu);
    }
    unsafe {
        apic::lapic_eoi();
    }
    current_cpu().irq_exit();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring3_trap_records_hardware_rip_and_flags_independently_of_gprs() {
        use x86_64::registers::{rflags::RFlags, segmentation::SegmentSelector};
        use x86_64::VirtAddr;
        let mut frame = InterruptStackFrameValue::new(
            VirtAddr::new(0x401234),
            SegmentSelector(0x33),
            RFlags::from_bits_retain(0x246),
            VirtAddr::new(0x7fff_c000),
            SegmentSelector(0x2b),
        );
        let gprs = IrqGprFrame {
            rax: 1,
            rbx: 2,
            rcx: 3,
            rdx: 4,
            rsi: 5,
            rdi: 6,
            rbp: 7,
            r8: 8,
            r9: 9,
            r10: 10,
            r11: 11,
            r12: 12,
            r13: 13,
            r14: 14,
            r15: 15,
        };
        let regs = exception_regs(&frame, &gprs, 0x1000, 0x2000);
        assert_eq!(
            (regs.rip, regs.rsp, regs.eflags),
            (0x401234, 0x7fff_c000, 0x246)
        );
        assert_eq!(
            (regs.cs, regs.ss, regs.fs_base, regs.gs_base),
            (0x33, 0x2b, 0x1000, 0x2000)
        );
        assert_eq!(
            [
                regs.rax, regs.rbx, regs.rcx, regs.rdx, regs.rsi, regs.rdi, regs.rbp, regs.r8,
                regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15
            ],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        frame.code_segment = SegmentSelector(8);
        let kernel = exception_regs(&frame, &gprs, 0x1000, 0x2000);
        assert_eq!(
            (kernel.rip, kernel.rsp, kernel.rax, kernel.fs_base),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn arch4_user_fault_burst_reports_suppression_once_per_cpu() {
        let limits = [const { klog::RateLimitState::new(100, 2) }; 2];
        let mut output = alloc::string::String::new();
        let mut fault = |cpu: usize, now| {
            log_user_fault_at(&limits[cpu], now, format_args!("cpu{cpu}\n"), |args| {
                use core::fmt::Write;
                output.write_fmt(args).unwrap();
            });
        };

        for _ in 0..1024 {
            fault(0, 0);
        }
        fault(1, 50);
        fault(0, 99);
        fault(0, 100);
        fault(0, 101);
        assert_eq!(
            output,
            "cpu0\ncpu0\ncpu1\n[#PF] 1023 messages suppressed\ncpu0\ncpu0\n"
        );
    }

    #[test]
    fn arch4_user_fault_console_requires_interruptible_user_frame() {
        use x86_64::registers::rflags::RFlags;

        assert!(can_log_user_fault(0x23, RFlags::INTERRUPT_FLAG));
        assert!(!can_log_user_fault(0x23, RFlags::empty()));
        assert!(!can_log_user_fault(0x08, RFlags::INTERRUPT_FLAG));
        assert!(!can_log_user_fault(0x08, RFlags::empty()));
    }

    #[test]
    fn arch4_full_console_does_not_retry_or_bypass_the_burst_limit() {
        let limit = klog::RateLimitState::default_new();
        let mut attempts = 0;
        for _ in 0..4096 {
            // Model a saturated nonblocking sink that drops every record.
            log_user_fault_at(&limit, 0, format_args!("fault"), |_| attempts += 1);
        }
        assert_eq!(attempts, klog::DEFAULT_RATELIMIT_BURST);
    }

    #[test]
    fn arch3_sigframe_fpu_capture_never_fabricates_default_on_contention() {
        let mut sentinel_xmm = [0u8; kernel_core::fpu::FPU_STATE_SIZE];
        sentinel_xmm[24..28].copy_from_slice(&0x1fa0u32.to_le_bytes()); // non-default MXCSR
        sentinel_xmm[160..176].copy_from_slice(&[0x5Au8; 16]); // XMM0 payload

        // 1. Live hardware FPU owned by `pid` with CR0.TS == 0 captures live
        //    state without touching the PCB path.
        let mut out = AlignedFpuBuf::zeroed();
        let mut pcb_called = false;
        let outcome = capture_irq_sigframe_fpu_core(
            false,
            42,
            42,
            &mut out.0,
            |buf| buf.copy_from_slice(&sentinel_xmm),
            |_| {
                pcb_called = true;
                true
            },
        );
        assert_eq!(outcome, SigframeFpuCaptureOutcome::CapturedLive);
        assert!(!pcb_called);
        assert_eq!(&out.0[160..176], &[0x5Au8; 16]);

        // 2. When FPU is not live (CR0.TS == 1) and PCB try-lock contends,
        //    capture MUST report Contended and MUST NOT overwrite `out` with
        //    architectural default MXCSR (0x1F80).
        let mut contended_out = AlignedFpuBuf::zeroed();
        let outcome = capture_irq_sigframe_fpu_core(
            true,
            42,
            42,
            &mut contended_out.0,
            |_| panic!("live save must not run when CR0.TS is set"),
            |_| false,
        );
        assert_eq!(outcome, SigframeFpuCaptureOutcome::Contended);
        assert_eq!(
            u32::from_le_bytes([
                contended_out.0[24],
                contended_out.0[25],
                contended_out.0[26],
                contended_out.0[27],
            ]),
            0,
            "contended capture must not fabricate default MXCSR"
        );

        // 3. When FPU is owned by another task and PCB load succeeds, exact
        //    saved XMM/MXCSR state is exported.
        let mut pcb_out = AlignedFpuBuf::zeroed();
        let outcome = capture_irq_sigframe_fpu_core(
            false,
            99,
            42,
            &mut pcb_out.0,
            |_| panic!("live save must not run when another task owns FPU"),
            |buf| {
                buf.copy_from_slice(&sentinel_xmm);
                true
            },
        );
        assert_eq!(outcome, SigframeFpuCaptureOutcome::CapturedFromPcb);
        assert_eq!(&pcb_out.0[160..176], &[0x5Au8; 16]);
        assert_eq!(
            u32::from_le_bytes([pcb_out.0[24], pcb_out.0[25], pcb_out.0[26], pcb_out.0[27]]),
            0x1fa0
        );
    }
}

#[cfg(test)]
mod spurious_idt_tests {
    use super::*;

    #[test]
    fn idt_vectors_32_to_255_all_have_present_gates_including_pic_spurious() {
        let mut idt = InterruptDescriptorTable::new();
        unsafe {
            populate_external_idt_entries(&mut idt);
        }

        for vector in 32u8..=255u8 {
            let entry = &idt[vector];
            let raw: &[u16; 8] = unsafe { &*(entry as *const _ as *const [u16; 8]) };
            // IDT gate descriptor bytes [4..6] = options, bit 15 = Present.
            assert_ne!(
                raw[2] & 0x8000,
                0,
                "IDT vector {} must have Present bit set",
                vector
            );
            assert_ne!(
                entry.handler_addr().as_u64(),
                0,
                "IDT vector {} must have non-zero handler address",
                vector
            );
        }

        // Master/slave 8259 spurious vectors (39 / 47) and LAPIC SIVR (0xFF).
        assert_eq!(idt[39].handler_addr().as_u64(), pic_irq7_stub as u64);
        assert_eq!(idt[47].handler_addr().as_u64(), pic_irq15_stub as u64);
        assert_eq!(
            idt[0xFF].handler_addr().as_u64(),
            spurious_interrupt_stub as u64
        );

        // Unallocated vectors fall through to their distinct per-vector catch-all stubs.
        for unused in [34u8, 35, 37, 38, 40, 46, 0x50, 0xF0] {
            let addr = idt[unused].handler_addr().as_u64();
            assert_eq!(
                addr,
                unexpected_vector_stub_addr(unused),
                "unallocated vector {} should use its per-vector unexpected stub",
                unused
            );
            // Verify exact 8-byte trampoline stride: each slot begins with `push imm8` (0x6a, vector).
            let opcode = unsafe { *(addr as *const u8) };
            let imm = unsafe { *((addr + 1) as *const u8) };
            assert_eq!(
                opcode, 0x6a,
                "vector {} stub must start with push imm8",
                unused
            );
            assert_eq!(
                imm, unused,
                "vector {} stub must push its exact vector",
                unused
            );
        }
        assert_ne!(
            idt[34].handler_addr().as_u64(),
            idt[0xF0].handler_addr().as_u64(),
            "distinct unallocated vectors must enter distinct vector-tagged stubs"
        );
    }

    #[test]
    fn pic_spurious_irq7_and_irq15_eoi_policy() {
        // Master IRQ7: ISR bit 7 clear => spurious, NO EOI.
        assert_eq!(
            classify_pic_irq7_or_15(false, 0x00),
            PicSpuriousDecision {
                spurious: true,
                eoi_master: false,
                eoi_slave: false,
            }
        );
        assert_eq!(
            classify_pic_irq7_or_15(false, 0x7F),
            PicSpuriousDecision {
                spurious: true,
                eoi_master: false,
                eoi_slave: false,
            }
        );
        // Master IRQ7: ISR bit 7 set => real IRQ7, EOI to master only.
        assert_eq!(
            classify_pic_irq7_or_15(false, 0x80),
            PicSpuriousDecision {
                spurious: false,
                eoi_master: true,
                eoi_slave: false,
            }
        );
        // Slave IRQ15: ISR bit 7 clear with cascade IR2 in master ISR => spurious, EOI to master ONLY.
        assert_eq!(
            classify_pic_irq7_or_15(true, 0x00),
            PicSpuriousDecision {
                spurious: true,
                eoi_master: true,
                eoi_slave: false,
            }
        );
        assert_eq!(
            classify_pic_irq7_or_15(true, 0x7F),
            PicSpuriousDecision {
                spurious: true,
                eoi_master: true,
                eoi_slave: false,
            }
        );
        // Slave IRQ15: spurious with NO master cascade IR2 in service => NO PIC EOI.
        assert_eq!(
            classify_pic_irq_delivery(true, 0x00, 0x00, false),
            PicSpuriousDecision {
                spurious: true,
                eoi_master: false,
                eoi_slave: false,
            }
        );
        // LAPIC-delivered vector 47/39 => NEVER touch 8259 PICs.
        assert_eq!(
            classify_pic_irq_delivery(true, 0x00, 0x04, true),
            PicSpuriousDecision {
                spurious: false,
                eoi_master: false,
                eoi_slave: false,
            }
        );
        // Slave IRQ15: ISR bit 7 set => real IRQ15, EOI to both slave and master.
        assert_eq!(
            classify_pic_irq7_or_15(true, 0x80),
            PicSpuriousDecision {
                spurious: false,
                eoi_master: true,
                eoi_slave: true,
            }
        );
    }

    #[test]
    fn irq_exit_boundary_reconciles_rseq_after_mandatory_resched_migration() {
        use core::cell::Cell;

        // 1. Task interrupted inside an rseq critical section on CPU A hits
        //    mandatory budget exhaustion, switches out, and resumes on CPU B.
        //    - First rseq check contends before user fixup (`Contended`) ->
        //      briefly unmasks (late timer IRQ re-arms mandatory desched) ->
        //      reschedules again.
        //    - Next rseq check updates userspace to CPU B & computes abort RIP
        //      0x401900 (clearing userspace `rseq_cs`), but post-fixup PCB lock
        //      contends (`CommitPending`, R9-01).
        //    - First `try_commit_last_cpu` also contends; second succeeds and
        //      writes `rseq_last_cpu = 1`. Abort RIP 0x401900 is preserved even
        //      though `rseq_cs` was already cleared!
        let mut user_rip = 0x401200u64;
        let irqs_enabled = Cell::new(false);
        let need_resched = Cell::new(true);
        let mandatory_pending = Cell::new(true);
        let current_cpu_sim = Cell::new(0u32);
        let rseq_last_cpu = Cell::new(0u32);
        let userspace_cs_active = Cell::new(true);
        let rseq_contend_once = Cell::new(true);
        let commit_contend_once = Cell::new(true);
        let resched_calls = Cell::new(0usize);

        finalize_irq_exit_user_resched_and_rseq(
            &mut user_rip,
            true,
            false,
            None,
            false,
            || need_resched.get(),
            || mandatory_pending.get(),
            || {
                assert!(!irqs_enabled.get(), "force_resched must run with IF=0");
                let call = resched_calls.get() + 1;
                resched_calls.set(call);
                need_resched.set(false);
                if call == 1 {
                    // Migrate task from CPU 0 -> CPU 1 during mandatory switch.
                    current_cpu_sim.set(1);
                }
                mandatory_pending.set(false);
            },
            || {
                irqs_enabled.set(true);
                // Late timer IRQ re-arms mandatory desched during unmask window.
                if resched_calls.get() == 1 {
                    mandatory_pending.set(true);
                }
                irqs_enabled.set(false);
            },
            |rip| -> IrqExitRseqStep<usize> {
                assert!(!irqs_enabled.get(), "rseq check must run with IF=0");
                if rseq_contend_once.get() {
                    rseq_contend_once.set(false);
                    return IrqExitRseqStep::Contended;
                }
                if rseq_last_cpu.get() != current_cpu_sim.get() {
                    let abort = if userspace_cs_active.get() {
                        assert_eq!(rip, 0x401200);
                        userspace_cs_active.set(false);
                        Some(0x401900)
                    } else {
                        None
                    };
                    // Simulate post-fixup PCB lock contention (`CommitPending`).
                    return IrqExitRseqStep::CommitPending {
                        pid: 77,
                        committed_cpu: current_cpu_sim.get(),
                        preempt_seq: 1,
                        aborted_rip: abort,
                    };
                }
                IrqExitRseqStep::NoAction
            },
            |_, _| panic!("unexpected residency retry"),
            |pid, cpu, _seq| {
                assert!(!irqs_enabled.get(), "commit must run with IF=0");
                assert_eq!(pid, 77);
                if commit_contend_once.get() {
                    commit_contend_once.set(false);
                    return Err(());
                }
                rseq_last_cpu.set(cpu);
                Ok(())
            },
            |_| panic!("unexpected rseq fault"),
        );
        assert!(!irqs_enabled.get(), "must return to IRETQ with IF=0");
        assert!(!mandatory_pending.get());
        assert_eq!(resched_calls.get(), 2);
        assert_eq!(
            rseq_last_cpu.get(),
            1,
            "rseq_last_cpu MUST be committed even after post-fixup PCB contention (R9-01)"
        );
        assert_eq!(
            user_rip, 0x401900,
            "abort RIP MUST be preserved across CommitPending retries (R9-01)"
        );

        // 2. Ptrace-stop migration (R9-02): task migrated during
        //    `handle_ptrace_irq_stop()` so BOTH `need_resched` and
        //    `mandatory_pending` are ALREADY false at the final gate, yet
        //    `initial_need_rseq_reconcile == true` still reconciles rseq and
        //    aborts the critical section under IF=0!
        let mut ptrace_rip = 0x403000u64;
        let irqs_p = Cell::new(false);
        let ptrace_last_cpu = Cell::new(0u32);
        let ptrace_resched_calls = Cell::new(0usize);
        finalize_irq_exit_user_resched_and_rseq(
            &mut ptrace_rip,
            true,
            false,
            None,
            false,
            || false,
            || false,
            || ptrace_resched_calls.set(ptrace_resched_calls.get() + 1),
            || {
                irqs_p.set(true);
                irqs_p.set(false);
            },
            |rip| -> IrqExitRseqStep<usize> {
                assert!(!irqs_p.get());
                assert_eq!(rip, 0x403000);
                ptrace_last_cpu.set(2);
                IrqExitRseqStep::Aborted(0x403500)
            },
            |_, _| panic!("unexpected residency retry"),
            |_, _, _| Ok(()),
            |_| panic!("unexpected fault"),
        );
        assert_eq!(ptrace_resched_calls.get(), 0);
        assert_eq!(ptrace_last_cpu.get(), 2);
        assert_eq!(ptrace_rip, 0x403500);

        // 3. Corrupt rseq user area after migration queues thread-directed
        //    SIGSEGV at most once with IRQs unmasked and re-verifies mandatory
        //    desched with IF=0 (and respects `initial_rseq_fault_delivered`
        //    from an earlier IRQ-exit fault — R9-03).
        let mut fault_rip = 0x402000u64;
        let irqs_enabled2 = Cell::new(false);
        let need_resched2 = Cell::new(true);
        let mandatory2 = Cell::new(false);
        let faults_delivered = Cell::new(0usize);
        let resched2 = Cell::new(0usize);
        finalize_irq_exit_user_resched_and_rseq(
            &mut fault_rip,
            true,
            false,
            None,
            false,
            || need_resched2.get(),
            || mandatory2.get(),
            || {
                assert!(!irqs_enabled2.get());
                resched2.set(resched2.get() + 1);
                need_resched2.set(false);
                mandatory2.set(false);
            },
            || {
                irqs_enabled2.set(true);
                irqs_enabled2.set(false);
            },
            |_| -> IrqExitRseqStep<usize> {
                assert!(!irqs_enabled2.get());
                IrqExitRseqStep::Fault(42)
            },
            |_, _| panic!("unexpected residency retry"),
            |_, _, _| Ok(()),
            |pid| {
                assert_eq!(pid, 42);
                irqs_enabled2.set(true);
                faults_delivered.set(faults_delivered.get() + 1);
                // Simulate timer IRQ firing during SIGSEGV delivery.
                mandatory2.set(true);
                irqs_enabled2.set(false);
            },
        );
        assert!(!irqs_enabled2.get());
        assert!(!mandatory2.get());
        assert_eq!(faults_delivered.get(), 1);
        assert_eq!(resched2.get(), 2);
        assert_eq!(fault_rip, 0x402000);

        // 4. Carried `initial_pending_commit` from early/signal reconciliation
        //    (R10-03): early path wrote CPU 1 to userspace while PCB kept CPU 0
        //    due to contention, then task migrated BACK to CPU 0 before final gate.
        //    Final gate MUST commit CPU 1 first and then re-run `try_rseq` which
        //    detects `cur_cpu (0) != rseq_last_cpu (1)` and updates userspace to 0!
        let mut carried_rip = 0x404000u64;
        let irqs_c = Cell::new(false);
        let carried_pcb_last_cpu = Cell::new(0u32);
        let carried_user_cpu = Cell::new(1u32);
        finalize_irq_exit_user_resched_and_rseq(
            &mut carried_rip,
            true,
            false,
            Some((88, 1, 0)),
            false,
            || false,
            || false,
            || panic!("no reschedule expected"),
            || {
                irqs_c.set(true);
                irqs_c.set(false);
            },
            |_rip| -> IrqExitRseqStep<usize> {
                assert!(!irqs_c.get());
                let cur_cpu = 0u32;
                if carried_pcb_last_cpu.get() != cur_cpu {
                    carried_user_cpu.set(cur_cpu);
                    carried_pcb_last_cpu.set(cur_cpu);
                }
                IrqExitRseqStep::NoAction
            },
            |_, _| panic!("unexpected residency retry"),
            |pid, cpu, _seq| {
                assert_eq!(pid, 88);
                carried_pcb_last_cpu.set(cpu);
                Ok(())
            },
            |_| panic!("unexpected fault"),
        );
        assert_eq!(carried_pcb_last_cpu.get(), 0);
        assert_eq!(
            carried_user_cpu.get(),
            0,
            "userspace CPU-ID MUST be reconciled back to CPU 0 after committing carried CPU 1"
        );

        // 5. Recoverable residency fault under IF=0 (B-06): nonresident rseq
        //    page triggers `ResidencyRetry`, process-context retry with IF=1
        //    faults the page in and aborts the critical section cleanly with
        //    zero fatal SIGSEGV, then re-verifies under IF=0!
        let mut res_rip = 0x405000u64;
        let irqs_r = Cell::new(false);
        let page_resident = Cell::new(false);
        let residency_retries = Cell::new(0usize);
        finalize_irq_exit_user_resched_and_rseq(
            &mut res_rip,
            true,
            false,
            None,
            false,
            || false,
            || false,
            || panic!("no reschedule expected"),
            || {
                irqs_r.set(true);
                irqs_r.set(false);
            },
            |_rip| -> IrqExitRseqStep<usize> {
                assert!(!irqs_r.get());
                if !page_resident.get() {
                    IrqExitRseqStep::ResidencyRetry
                } else {
                    IrqExitRseqStep::NoAction
                }
            },
            |rip, forced| {
                assert!(!forced);
                assert_eq!(rip, 0x405000);
                residency_retries.set(residency_retries.get() + 1);
                page_resident.set(true);
                Ok(Some(0x405900))
            },
            |_, _, _| Ok(()),
            |_| panic!("recoverable residency fault must not deliver SIGSEGV"),
        );
        assert_eq!(residency_retries.get(), 1);
        assert_eq!(res_rip, 0x405900);

        // 6. Signal-time rseq residency fault on the SAME CPU with unchanged
        //    preemption sequence (B2-02 / C-M6): ordinary `try_rseq` returns
        //    `NoAction`, yet `initial_force_residency_retry == true` MUST force
        //    process-context reconciliation (`forced == true`) and preserve the
        //    resulting abort RIP.
        let mut sig_res_rip = 0x406000u64;
        let forced_calls = Cell::new(0usize);
        finalize_irq_exit_user_resched_and_rseq(
            &mut sig_res_rip,
            true,
            false,
            None,
            true,
            || false,
            || false,
            || panic!("no reschedule expected"),
            || {},
            |_rip| -> IrqExitRseqStep<usize> {
                // Same CPU, unchanged preempt_seq -> ordinary check is NoAction.
                IrqExitRseqStep::NoAction
            },
            |rip, forced| {
                assert!(
                    forced,
                    "signal residency retry must force process-context fixup"
                );
                assert_eq!(rip, 0x406000);
                forced_calls.set(forced_calls.get() + 1);
                Ok(Some(0x406800))
            },
            |_, _, _| Ok(()),
            |_| panic!("recoverable signal residency fault must not deliver SIGSEGV"),
        );
        assert_eq!(forced_calls.get(), 1);
        assert_eq!(sig_res_rip, 0x406800);
    }

    #[test]
    fn ptrace_demand_fault_return_validation_rejects_kernel_and_noncanonical_addrs() {
        let user_top = kernel_core::USER_SPACE_TOP as u64;
        assert!(is_valid_ptrace_return(0x40_1000, 0x7fff_ff00_0000));
        assert!(is_valid_ptrace_return(user_top - 1, user_top - 8));
        // Kernel-space and noncanonical addresses must be rejected before VirtAddr::new().
        assert!(!is_valid_ptrace_return(user_top, 0x7fff_ff00_0000));
        assert!(!is_valid_ptrace_return(0x40_1000, user_top));
        assert!(!is_valid_ptrace_return(
            0x0000_8000_0000_0000,
            0x7fff_ff00_0000
        ));
        assert!(!is_valid_ptrace_return(0x40_1000, 0xffff_8000_0000_0000));
    }

    /// Regression test for #453 / PR #857: `PER_CPU_BREAKPOINT_COUNT` slots are
    /// cache-line padded and summed across all CPUs in `INTERRUPT_STATS.snapshot().breakpoint`.
    #[test]
    fn per_cpu_breakpoint_counters_aggregate_in_interrupt_stats_snapshot() {
        static BP_STAT_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());
        let _serial = BP_STAT_TEST_LOCK.lock();

        assert_eq!(core::mem::align_of::<PerCpuBreakpointCounter>(), 64);
        assert!(core::mem::size_of::<PerCpuBreakpointCounter>() >= 64);

        const SLOTS: [(usize, u64); 4] = [(0, 3), (1, 5), (17, 11), (BREAKPOINT_STAT_CPUS - 1, 19)];
        struct RestoreSlots;
        impl Drop for RestoreSlots {
            fn drop(&mut self) {
                for &(cpu, delta) in &SLOTS {
                    PER_CPU_BREAKPOINT_COUNT[cpu]
                        .0
                        .fetch_sub(delta, Ordering::Relaxed);
                }
            }
        }

        let before = INTERRUPT_STATS.snapshot().breakpoint;
        for &(cpu, delta) in &SLOTS {
            PER_CPU_BREAKPOINT_COUNT[cpu]
                .0
                .fetch_add(delta, Ordering::Relaxed);
        }
        let _restore = RestoreSlots;

        let expected_delta: u64 = SLOTS.iter().map(|&(_, d)| d).sum();
        assert_eq!(
            INTERRUPT_STATS.snapshot().breakpoint,
            before.saturating_add(expected_delta),
            "INTERRUPT_STATS.snapshot().breakpoint must sum all per-CPU #BP slots"
        );
    }
}
