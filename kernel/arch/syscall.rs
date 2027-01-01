//! SYSCALL/SYSRET 系统调用入口配置
//!
//! 配置 x86_64 的快速系统调用机制，包括：
//! - IA32_STAR: 内核/用户代码段选择子
//! - IA32_LSTAR: 系统调用入口点地址
//! - IA32_SFMASK: RFLAGS 掩码
//! - IA32_EFER: 启用 SYSCALL/SYSRET 扩展
//!
//! # Phase 6: User Space Support
//!
//! 这是实现 Ring 3 用户态支持的关键组件。
//!
//! ## SYSCALL 寄存器约定
//!
//! 用户态调用 SYSCALL 时：
//! - RAX: 系统调用号
//! - RDI: arg0, RSI: arg1, RDX: arg2
//! - R10: arg3 (不是 RCX，因为 SYSCALL 会覆盖它)
//! - R8: arg4, R9: arg5
//!
//! SYSCALL 指令执行后：
//! - RCX = 用户态 RIP (返回地址)
//! - R11 = 用户态 RFLAGS
//! - CS/SS 根据 STAR MSR 切换

use crate::gdt;
use core::arch::asm;

/// IA32_STAR MSR 地址
const IA32_STAR: u32 = 0xC000_0081;

/// IA32_LSTAR MSR 地址 (64-bit SYSCALL 入口点)
const IA32_LSTAR: u32 = 0xC000_0082;

/// IA32_CSTAR MSR 地址 (32-bit 兼容模式，暂不使用)
#[allow(dead_code)]
const IA32_CSTAR: u32 = 0xC000_0083;

/// IA32_SFMASK MSR 地址 (SYSCALL RFLAGS 掩码)
const IA32_SFMASK: u32 = 0xC000_0084;

/// IA32_EFER MSR 地址
const IA32_EFER: u32 = 0xC000_0080;

/// IA32_FS_BASE MSR 地址 (用户态 FS 基址 / TLS)
const IA32_FS_BASE: u32 = 0xC000_0100;

/// IA32_GS_BASE MSR 地址 (用户态 GS 基址)
///
/// Used with SWAPGS instruction to swap between user and kernel GS base.
/// User-space programs can set this via arch_prctl(ARCH_SET_GS).
const IA32_GS_BASE: u32 = 0xC000_0101;

/// IA32_KERNEL_GS_BASE MSR 地址 (内核态 GS 基址)
///
/// Contains the kernel's GS base address. The SWAPGS instruction atomically
/// swaps IA32_GS_BASE and IA32_KERNEL_GS_BASE. In single-core mode, this is
/// set to 0. In SMP mode, this would point to per-CPU data structures.
const IA32_KERNEL_GS_BASE: u32 = 0xC000_0102;

/// EFER.SCE 位 (System Call Extensions)
const EFER_SCE: u64 = 1 << 0;

/// RFLAGS 中断标志位
const RFLAGS_IF: u64 = 1 << 9;
/// RFLAGS 单步标志位
const RFLAGS_TF: u64 = 1 << 8;
/// RFLAGS 方向标志位
const RFLAGS_DF: u64 = 1 << 10;
/// RFLAGS AC 标志位 (SMAP)
const RFLAGS_AC: u64 = 1 << 18;
/// RFLAGS IOPL 位 (I/O 特权级)
const RFLAGS_IOPL: u64 = 0b11 << 12;
/// RFLAGS NT 位 (嵌套任务)
const RFLAGS_NT: u64 = 1 << 14;
/// RFLAGS RF 位 (恢复标志)
const RFLAGS_RF: u64 = 1 << 16;
/// RFLAGS VM 位 (virtual-8086 mode)
const RFLAGS_VM: u64 = 1 << 17;
/// RFLAGS VIF 位 (virtual interrupt flag)
const RFLAGS_VIF: u64 = 1 << 19;
/// RFLAGS VIP 位 (virtual interrupt pending)
const RFLAGS_VIP: u64 = 1 << 20;

/// RFLAGS bits a user context never carries back to
/// Ring 3 on SYSRET or IRET: IOPL(12-13), NT(14), RF(16), VM(17), AC(18),
/// VIF(19), VIP(20). R67-9 documented IOPL/NT/RF/VM/VIF/VIP, but its literal
/// `~0x1D3000` cleared AC (bit 18) in place of NT and VM. AC stays cleared, as
/// it has been since R67-9, so user AC does not survive a kernel entry (Linux
/// preserves it). `kernel_core::signal_frame::RFLAGS_USER_CLEAR` must equal
/// this (the kernel crate asserts it).
pub const RFLAGS_USER_CLEAR: u64 =
    RFLAGS_IOPL | RFLAGS_NT | RFLAGS_RF | RFLAGS_VM | RFLAGS_AC | RFLAGS_VIF | RFLAGS_VIP;
/// The SYSRET/IRET user RFLAGS mask (`!RFLAGS_USER_CLEAR`).
pub const RFLAGS_USER_MASK: u64 = !RFLAGS_USER_CLEAR;
const _: () = assert!(RFLAGS_USER_CLEAR == 0x1F_7000);

/// 用户代码段选择子 (SYSRET/IRET 回退用)
const USER_CODE_SELECTOR: u64 = 0x23;
/// 用户数据段选择子
const USER_DATA_SELECTOR: u64 = 0x1B;

// ============================================================================
// 系统调用帧定义
// ============================================================================

/// 系统调用保存帧中的寄存器数量
const SYSCALL_FRAME_QWORDS: usize = 16;

/// 系统调用帧大小（字节）
const SYSCALL_FRAME_SIZE: usize = SYSCALL_FRAME_QWORDS * 8;

/// Scratch stack size per logical CPU.
///
/// DOC: Each CPU gets a private 4 KiB scratch stack used exclusively
/// inside the `syscall_entry` assembly trampoline.  The stack is active only
/// while maskable interrupts are disabled (SFMASK clears IF), so it cannot be
/// re-entered by another syscall.  NMIs and machine-check exceptions can still
/// fire on this stack; their handlers must be minimal.
///
/// **Budget breakdown (scratch stack usage before kernel-stack switch):**
///   - Register save frame:  SYSCALL_FRAME_QWORDS × 8 = 128 bytes
///   - `cld` + nested-syscall detection (`lock bts`): negligible stack
///   - `call get_rsp0`:      one return-address push = 8 bytes
///   - **Total estimated:**  ~136 bytes  ⇒  headroom ≈ 3.9 KiB
///
/// Note: The FXSAVE area (512 bytes) and the duplicated register frame are
/// allocated on the **kernel stack** (TSS RSP0), not here.  See the assembly
/// at phase 4 of `syscall_entry` for the kernel-stack layout.
///
/// If additional work is added to the assembly trampoline before the kernel-
/// stack switch (e.g. shadow-stack CET verification), revisit this budget.
const SYSCALL_SCRATCH_SIZE: usize = 4096;

/// FPU/SIMD/XSAVE 保存区大小（832 字节且 64 字节对齐）
/// Z-1 fix + N3.5: 用于在 syscall 路径中保存/恢复用户态 FPU/SSE/AVX 状态
const FPU_SAVE_AREA_SIZE: usize = kernel_core::fpu::FPU_STATE_SIZE;

// 帧内各寄存器的偏移量
const OFF_RAX: usize = 0; // 系统调用号 / 返回值
const OFF_RCX: usize = 8; // 用户 RIP
const OFF_RDX: usize = 16; // arg2
const OFF_RBX: usize = 24; // callee-saved
const OFF_RSP: usize = 32; // 用户 RSP
const OFF_RBP: usize = 40; // callee-saved
const OFF_RSI: usize = 48; // arg1
const OFF_RDI: usize = 56; // arg0
const OFF_R8: usize = 64; // arg4
const OFF_R9: usize = 72; // arg5
const OFF_R10: usize = 80; // arg3
const OFF_R11: usize = 88; // 用户 RFLAGS
const OFF_R12: usize = 96; // callee-saved
const OFF_R13: usize = 104; // callee-saved
const OFF_R14: usize = 112; // callee-saved
const OFF_R15: usize = 120; // callee-saved

/// 对齐的栈存储（确保 16 字节对齐满足 ABI 要求）
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct AlignedStack<const N: usize>([u8; N]);

// ============================================================================
// Per-CPU syscall 临时数据
// ============================================================================
// 将原来的全局变量改为 per-CPU 数组，为 SMP 支持做准备。
// current_cpu_id() 返回真实的逻辑 CPU 编号：SMP 启动完成前读取 LAPIC ID，
// 之后（C3 repair 2, #90）在每个 CPU 都发布了 IA32_TSC_AUX 时用 RDPID 或 RDTSCP。
//
// **SMP 升级路径**：
// 1. 实现 current_cpu_id() 读取 APIC ID
// 2. 在汇编中通过 GS 段或 APIC ID 计算 per-CPU 偏移
// 3. 将 `lea rsp, [{scratch_stacks}]` 改为 `lea rsp, [{scratch_stacks} + cpu_id * SCRATCH_SIZE]`

/// 最大支持的 CPU 数量（必须与 cpu_local crate 保持一致）
const SYSCALL_MAX_CPUS: usize = 64;

// 编译时断言：确保 SYSCALL_MAX_CPUS 与 cpu_local::max_cpus() 一致
const _: () = {
    assert!(
        SYSCALL_MAX_CPUS == 64,
        "SYSCALL_MAX_CPUS must match cpu_local::max_cpus()"
    );
    // 注意：cpu_local::max_cpus() 是 const fn，但由于跨 crate 常量引用限制，
    // 这里硬编码为 64。如果 cpu_local 修改了 MAX_CPUS，需要同步更新此处。
};

/// Per-CPU scratch 栈数组
///
/// 每个 CPU 有独立的 4KB 临时栈，用于 syscall 入口时保存用户寄存器。
/// 使用 `#[no_mangle]` 以便汇编代码可以直接引用符号地址。
///
/// # Safety
///
/// - 在中断禁用状态下使用（SFMASK 清除 IF），不会重入
/// - 每个 CPU 只访问自己的 slot，通过 CPU ID 索引
/// - 数组元素继承 AlignedStack 的 16 字节对齐属性
#[no_mangle]
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut SYSCALL_SCRATCH_STACKS: [AlignedStack<SYSCALL_SCRATCH_SIZE>; SYSCALL_MAX_CPUS] =
    [AlignedStack([0; SYSCALL_SCRATCH_SIZE]); SYSCALL_MAX_CPUS];

// ============================================================================
// GS-based per-CPU syscall metadata
// ============================================================================
// Instead of using slot 0 for all CPUs, we use GS-relative addressing.
// After SWAPGS, GS points to this CPU's SyscallPerCpu structure.
// This avoids the race condition where multiple CPUs clobber slot 0.

/// Per-CPU syscall metadata accessible via GS segment.
///
/// After SWAPGS in syscall entry, GS base points to this structure.
/// The assembly uses `gs:[offset]` to access per-CPU data without
/// needing to compute CPU ID.
///
/// Added `syscall_active` field to detect nested syscalls.
/// This prevents stack corruption when an interrupt handler attempts
/// to execute a syscall while one is already in progress.
///
/// # R102-L7: SWAPGS State Machine Invariant
///
/// The per-CPU GS base follows a strict two-state invariant that must be
/// maintained by ALL entry/exit paths (syscall, interrupt, NMI, MCE):
///
/// **Kernel context** (after `init_syscall_percpu` SWAPGS or on syscall entry):
///   - `IA32_GS_BASE` = `&SYSCALL_PERCPU[cpu_id]` (per-CPU data, active in kernel)
///   - `IA32_KERNEL_GS_BASE` = user GS value (swapped out, for user restore)
///
/// **User context** (after SWAPGS in `enter_usermode` or SYSRETQ path):
///   - `IA32_GS_BASE` = user GS value (active in userspace)
///   - `IA32_KERNEL_GS_BASE` = `&SYSCALL_PERCPU[cpu_id]` (swapped out, for kernel restore)
///
/// A misplaced SWAPGS in any code path corrupts this state machine, causing:
/// 1. Null dereference on per-CPU access (kernel crash)
/// 2. Per-CPU data written to user-controlled memory (privilege escalation)
/// 3. User GS pointing to kernel memory (information leak)
///
/// **Critical rule**: Every path from user→kernel must execute exactly one SWAPGS,
/// and every path from kernel→user must execute exactly one SWAPGS. NMI/MCE handlers
/// must check whether they interrupted kernel or user context before deciding whether
/// to SWAPGS (using the IST-based entry mechanism or checking saved CS RPL).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct SyscallPerCpu {
    /// Top of this CPU's scratch stack (pre-computed for fast access)
    pub scratch_top: u64,
    /// User RSP shadow - saved on syscall entry, restored on exit
    pub user_rsp_shadow: u64,
    /// Pointer to current syscall frame on kernel stack
    pub frame_ptr: u64,
    /// Per-CPU syscall active flag (0 = idle, 1 = active).
    /// Accessed atomically via `lock bts` in assembly. Plain u64
    /// (not AtomicU64) to maintain Copy trait for array initialization.
    pub syscall_active: u64,

    // ---- H.3 KPTI: Dual-CR3 values for syscall entry/exit CR3 switching ----
    //
    // When KPTI is active, `kpti_kernel_cr3 != kpti_user_cr3` and the syscall
    // trampoline switches CR3 on entry (user → kernel) and exit (kernel → user).
    // When KPTI is inactive, both values are identical and the `cmp/je` in the
    // assembly skips the `mov cr3` entirely — zero overhead on non-KPTI systems.
    //
    // Written by `arch_set_kpti_cr3s()` during context switch (interrupts disabled).
    // Read by the syscall entry/exit assembly via GS-relative addressing.
    /// CR3 to load on user→kernel transition (full kernel page tables).
    pub kpti_kernel_cr3: u64,
    /// CR3 to load on kernel→user transition (user page tables + trampoline).
    pub kpti_user_cr3: u64,
    /// Scratch slot used by the exit trampoline to preserve a user register
    /// during the CR3 switch (currently: RDX).
    pub kpti_tmp: u64,

    /// M0 item 5: the PID that owns the current `frame_ptr`. Set by the syscall
    /// dispatcher at entry (via `set_frame_owner`) and validated by the MUTABLE
    /// frame accessor (`get_current_syscall_frame_mut_inner`) so a signal-delivery
    /// write can never target a STALE cross-task frame. The bare `frame_ptr != 0`
    /// gate is already sufficient at the syscall-return tail (the tail is always
    /// preceded by THIS syscall's entry, which sets `frame_ptr`; a block zeroes it
    /// via `switch_context`), but the owner check is defense-in-depth and the
    /// invariant the future preemptive-IRQ-delivery slice will rely on (where the
    /// hook is NOT preceded by a syscall entry). Not touched by the ASM.
    pub frame_owner_pid: u64,

    /// The FS_BASE / KERNEL_GS_BASE that the CURRENTLY-running task must
    /// have on the MSRs when it returns to ring 3. STAGED (in Rust) by the closed
    /// writer set — W1: the scheduler before `switch_context`/`switch_to_user`
    /// switch-in; W3: `arch_prctl(SET_FS/SET_GS)`; W4: exec TLS reset — and COMMITTED
    /// (in ASM) by the SYSRET fast-path epilogue with two `wrmsr`, BEFORE user
    /// RCX/RDX become live and while kernel GS is still active. The scheduler also
    /// installs the live pair before every incoming context, including timer IRET
    /// and kernel continuations that can reblock before reaching this epilogue.
    /// SYSRET keeps an idempotent boundary commit for the same staged task state.
    /// CR4.FSGSBASE is never enabled, so the PCB (and hence this staged pair) is the
    /// authoritative source for the task's FS/GS. Appended at the struct TAIL so the
    /// existing GS-relative offsets (frame_ptr/syscall_active/kpti_*) are unchanged.
    pub pending_fs_base: u64,
    /// Companion to `pending_fs_base` (the user GS base, programmed into
    /// IA32_KERNEL_GS_BASE so the epilogue SWAPGS makes it the active user GS).
    pub pending_gs_base: u64,
    /// Issue #109 §2.1: 1-based logical CPU ID (`cpu_id + 1`) read via `gs:[80]`.
    /// Stored in the struct's existing trailing 64-byte alignment padding (offset 80),
    /// keeping `size_of::<SyscallPerCpu>() == 128` unchanged. Zero means uninitialized.
    pub encoded_cpu_id: u64,
    /// Issue #109 §2.1: direct `&'static PerCpuData` pointer for this CPU read via `gs:[88]`.
    /// Eliminates both the CPU-ID lookup and the `PER_CPU_DATA.cpus[cpu_id]` index in
    /// `cpu_local::current_cpu()`.
    pub per_cpu_data_ptr: u64,
    /// Non-zero when hardware debug registers (`DR0..DR3`, `DR6`, `DR7`) may hold
    /// non-zero state and must be scrubbed on the next syscall entry or context
    /// switch. Initialized to 1 (fail-closed), cleared once per CPU at bring-up
    /// after scrubbing all DRs, and re-armed on every `#DB` exception. Ring-3
    /// cannot execute `mov dr*` (`#GP`), so a 0 value proves hardware DRs remain
    /// zero without triggering KVM `EXIT_REASON_DR_ACCESS` VM-exits on every
    /// syscall and context switch.
    pub dr_dirty: u64,
    /// Cached TSS RSP0 (kernel stack top) for the currently running task on
    /// this CPU. Updated by `gdt::set_kernel_stack()` alongside `PER_CPU_TSS`
    /// so `syscall_get_kernel_rsp0` reads `gs:[104]` in one instruction without
    /// querying `current_cpu_id()` or indexing `PER_CPU_TSS`. Stored within the
    /// existing 128-byte aligned struct padding.
    pub kernel_rsp0: u64,
    /// Top of this CPU's dedicated 28 KiB hardware IRQ stack (pre-computed at
    /// `init_syscall_percpu` from `gdt::hardirq_stack_top(cpu_id)`). Mirrors
    /// Linux x86-64 `hardirq_stack_ptr` (`arch/x86/kernel/irq_64.c`).
    pub hardirq_stack_top: u64,
    /// Reentrancy guard for this CPU's hardware IRQ stack (0 = on task stack,
    /// 1 = already switched onto `hardirq_stack_top`).
    pub hardirq_stack_in_use: u64,
    /// Top user-CR3 VA of this CPU's slot in the active address space's private
    /// KPTI entry-stack window (`gdt::kpti_user_entry_stack_top(cpu)`), or `0`
    /// when KPTI is inactive on this CPU.
    pub kpti_entry_stack_user_top: u64,
    /// Direct-map (`PML4[273]`) alias of the exact same per-address-space KPTI
    /// entry-stack slot top for this CPU, used while `CR3 == kpti_kernel_cr3`,
    /// or `0` when KPTI is inactive on this CPU.
    pub kpti_entry_stack_kern_top: u64,
}

impl SyscallPerCpu {
    const fn new() -> Self {
        Self {
            scratch_top: 0,
            user_rsp_shadow: 0,
            frame_ptr: 0,
            syscall_active: 0,
            kpti_kernel_cr3: 0,
            kpti_user_cr3: 0,
            kpti_tmp: 0,
            frame_owner_pid: 0,
            pending_fs_base: 0,
            pending_gs_base: 0,
            encoded_cpu_id: 0,
            per_cpu_data_ptr: 0,
            dr_dirty: 1,
            kernel_rsp0: 0,
            hardirq_stack_top: 0,
            hardirq_stack_in_use: 0,
            kpti_entry_stack_user_top: 0,
            kpti_entry_stack_kern_top: 0,
        }
    }
}

/// Update this CPU's cached `kernel_rsp0` mirror alongside `PER_CPU_TSS`.
///
/// # Safety
/// Must be called on CPU `cpu_id` with `cpu_id < SYSCALL_MAX_CPUS`.
#[inline]
pub(crate) unsafe fn set_percpu_kernel_rsp0(cpu_id: usize, stack_top: u64) {
    if cpu_id < SYSCALL_MAX_CPUS {
        SYSCALL_PERCPU[cpu_id].kernel_rsp0 = stack_top;
    }
}

/// Per-CPU syscall metadata array, indexed by CPU ID.
/// Each entry is 64-byte aligned for cache line isolation and placed in
/// `.data.kpti` so GS-relative accesses work under both kernel and user CR3.
#[no_mangle]
#[cfg_attr(target_os = "none", link_section = ".data.kpti")]
static mut SYSCALL_PERCPU: [SyscallPerCpu; SYSCALL_MAX_CPUS] =
    [SyscallPerCpu::new(); SYSCALL_MAX_CPUS];

/// Return true iff CPU `cpu_id` currently has a per-address-space KPTI entry
/// stack active (in which case hardware `TSS.RSP0` stays pinned to it).
#[inline]
pub(crate) fn cpu_has_kpti_entry_stack(cpu_id: usize) -> bool {
    if cpu_id >= SYSCALL_MAX_CPUS {
        return false;
    }
    unsafe { SYSCALL_PERCPU[cpu_id].kpti_entry_stack_user_top != 0 }
}

/// KPTI: Update the per-CPU dual-CR3 pair and per-address-space private KPTI
/// entry-stack aliases used by the syscall/interrupt/IRETQ trampolines.
///
/// Called from `activate_memory_space()` during context switch with interrupts
/// disabled. When `entry_stack_kern_top != 0`, hardware `TSS.RSP0` is pinned
/// to `gdt::kpti_user_entry_stack_top(cpu)` (mapped exclusively in the active
/// process's `user_pml4`); otherwise `TSS.RSP0` tracks the task's kernel stack.
pub fn arch_set_kpti_cr3s(user_cr3: u64, kernel_cr3: u64, entry_stack_kern_top: u64) {
    let cpu_id = cpu_local::current_cpu_id();
    if cpu_id >= SYSCALL_MAX_CPUS {
        return;
    }
    // SAFETY: single-writer (interrupts disabled during context switch), no aliasing.
    unsafe {
        SYSCALL_PERCPU[cpu_id].kpti_kernel_cr3 = kernel_cr3;
        SYSCALL_PERCPU[cpu_id].kpti_user_cr3 = user_cr3;
        SYSCALL_PERCPU[cpu_id].kpti_entry_stack_kern_top = entry_stack_kern_top;
        if entry_stack_kern_top != 0 {
            let user_top = gdt::kpti_user_entry_stack_top(cpu_id);
            SYSCALL_PERCPU[cpu_id].kpti_entry_stack_user_top = user_top;
            gdt::set_tss_rsp0_raw(cpu_id, user_top);
        } else {
            SYSCALL_PERCPU[cpu_id].kpti_entry_stack_user_top = 0;
            let task_rsp0 = gdt::get_kernel_stack().as_u64();
            if task_rsp0 != 0 {
                gdt::set_tss_rsp0_raw(cpu_id, task_rsp0);
            }
        }
    }
}

/// Offset of scratch_top in SyscallPerCpu (for GS-relative addressing)
///
/// Made `pub` so `context_switch.rs` can import these offsets
/// instead of duplicating them as hard-coded literals. A single source of
/// truth prevents silent desync when fields are reordered.
pub const PERCPU_SCRATCH_TOP_OFFSET: usize = 0;
/// Offset of user_rsp_shadow in SyscallPerCpu
pub const PERCPU_USER_RSP_OFFSET: usize = 8;
/// Offset of frame_ptr in SyscallPerCpu
pub const PERCPU_FRAME_PTR_OFFSET: usize = 16;
/// Offset of syscall_active flag in SyscallPerCpu
pub const PERCPU_SYSCALL_ACTIVE_OFFSET: usize = 24;
/// KPTI: Offset of kpti_kernel_cr3 in SyscallPerCpu
pub const PERCPU_KPTI_KERNEL_CR3_OFFSET: usize = 32;
/// KPTI: Offset of kpti_user_cr3 in SyscallPerCpu
pub const PERCPU_KPTI_USER_CR3_OFFSET: usize = 40;
/// KPTI: Offset of kpti_tmp scratch slot in SyscallPerCpu
pub const PERCPU_KPTI_TMP_OFFSET: usize = 48;
/// M0 item 5: Offset of frame_owner_pid in SyscallPerCpu (Rust-only, no ASM use).
pub const PERCPU_FRAME_OWNER_OFFSET: usize = 56;
/// Offset of pending_fs_base (GS-relative; read by the SYSRET epilogue wrmsr).
pub const PERCPU_PENDING_FS_BASE_OFFSET: usize = 64;
/// Offset of pending_gs_base (GS-relative; read by the SYSRET epilogue wrmsr).
pub const PERCPU_PENDING_GS_BASE_OFFSET: usize = 72;
/// Issue #109 §2.1: Offset of encoded_cpu_id (`cpu_id + 1`) in SyscallPerCpu.
pub const PERCPU_ENCODED_CPU_ID_OFFSET: usize = 80;
/// Issue #109 §2.1: Offset of per_cpu_data_ptr (`&'static PerCpuData`) in SyscallPerCpu.
pub const PERCPU_PER_CPU_DATA_PTR_OFFSET: usize = 88;
/// Offset of `dr_dirty` in SyscallPerCpu (1 = scrub DR0..DR3/DR6/DR7 on next entry/switch).
pub const PERCPU_DR_DIRTY_OFFSET: usize = 96;
/// Offset of cached `kernel_rsp0` in SyscallPerCpu (mirror of `PER_CPU_TSS[cpu].rsp0`).
pub const PERCPU_KERNEL_RSP0_OFFSET: usize = 104;
/// Offset of `hardirq_stack_top` in SyscallPerCpu (Linux `hardirq_stack_ptr` equivalent).
pub const PERCPU_HARDIRQ_STACK_TOP_OFFSET: usize = 112;
/// Offset of `hardirq_stack_in_use` in SyscallPerCpu (0 = task stack, 1 = on hardirq stack).
pub const PERCPU_HARDIRQ_STACK_IN_USE_OFFSET: usize = 120;
/// Offset of `kpti_entry_stack_user_top` in SyscallPerCpu (user-CR3 VA top of this CPU's slot).
pub const PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET: usize = 128;
/// Offset of `kpti_entry_stack_kern_top` in SyscallPerCpu (direct-map alias top of this CPU's slot).
pub const PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET: usize = 136;

// Compile-time assertions that the offsets match the struct layout.
// If SyscallPerCpu is reordered, these will produce a build error.
const _: () = {
    assert!(
        core::mem::offset_of!(SyscallPerCpu, scratch_top) == PERCPU_SCRATCH_TOP_OFFSET,
        "PERCPU_SCRATCH_TOP_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, user_rsp_shadow) == PERCPU_USER_RSP_OFFSET,
        "PERCPU_USER_RSP_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, frame_ptr) == PERCPU_FRAME_PTR_OFFSET,
        "PERCPU_FRAME_PTR_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, syscall_active) == PERCPU_SYSCALL_ACTIVE_OFFSET,
        "PERCPU_SYSCALL_ACTIVE_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, kpti_kernel_cr3) == PERCPU_KPTI_KERNEL_CR3_OFFSET,
        "PERCPU_KPTI_KERNEL_CR3_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, kpti_user_cr3) == PERCPU_KPTI_USER_CR3_OFFSET,
        "PERCPU_KPTI_USER_CR3_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, kpti_tmp) == PERCPU_KPTI_TMP_OFFSET,
        "PERCPU_KPTI_TMP_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, frame_owner_pid) == PERCPU_FRAME_OWNER_OFFSET,
        "PERCPU_FRAME_OWNER_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, pending_fs_base) == PERCPU_PENDING_FS_BASE_OFFSET,
        "PERCPU_PENDING_FS_BASE_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, pending_gs_base) == PERCPU_PENDING_GS_BASE_OFFSET,
        "PERCPU_PENDING_GS_BASE_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, encoded_cpu_id) == PERCPU_ENCODED_CPU_ID_OFFSET,
        "PERCPU_ENCODED_CPU_ID_OFFSET does not match struct layout"
    );
    assert!(
        PERCPU_ENCODED_CPU_ID_OFFSET == cpu_local::GS_CPU_ID_OFFSET,
        "PERCPU_ENCODED_CPU_ID_OFFSET must match cpu_local::GS_CPU_ID_OFFSET"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, per_cpu_data_ptr) == PERCPU_PER_CPU_DATA_PTR_OFFSET,
        "PERCPU_PER_CPU_DATA_PTR_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, kernel_rsp0) == PERCPU_KERNEL_RSP0_OFFSET,
        "PERCPU_KERNEL_RSP0_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, dr_dirty) == PERCPU_DR_DIRTY_OFFSET,
        "PERCPU_DR_DIRTY_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, hardirq_stack_top) == PERCPU_HARDIRQ_STACK_TOP_OFFSET,
        "PERCPU_HARDIRQ_STACK_TOP_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, hardirq_stack_in_use)
            == PERCPU_HARDIRQ_STACK_IN_USE_OFFSET,
        "PERCPU_HARDIRQ_STACK_IN_USE_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, kpti_entry_stack_user_top)
            == PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        "PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET does not match struct layout"
    );
    assert!(
        core::mem::offset_of!(SyscallPerCpu, kpti_entry_stack_kern_top)
            == PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
        "PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET does not match struct layout"
    );
    assert!(
        PERCPU_PER_CPU_DATA_PTR_OFFSET == cpu_local::GS_PER_CPU_DATA_PTR_OFFSET,
        "PERCPU_PER_CPU_DATA_PTR_OFFSET must match cpu_local::GS_PER_CPU_DATA_PTR_OFFSET"
    );
    assert!(
        core::mem::size_of::<SyscallPerCpu>() == 192,
        "SyscallPerCpu must remain three 64-byte cache lines (192 bytes)"
    );
};

/// Error code for nested syscall rejection.
/// Using -EBUSY (16) to indicate the syscall layer is busy.
const SYSCALL_NESTED_ERROR: i64 = -16;

/// A SYSCALL instruction does not push a return frame; it leaves the
/// continuation RIP in RCX. Kernel code resides in the canonical high half
/// (bit 63 == 1), whereas Ring-3 code lives in the low canonical half (and even
/// a Ring-3 `syscall` placed at `0x0000_7fff_ffff_fffe` wraps `RCX` to
/// `0x0000_8000_0000_0000`, which has bit 47 == 1 but bit 63 == 0). Testing
/// bit 63 ensures only true kernel-origin entries take the no-SWAPGS kernel
/// rejection block while any non-canonical Ring-3 `RCX` enters the normal
/// SWAPGS + KPTI path and is cleanly terminated by the exit canonicality guard.
#[inline]
#[allow(dead_code)]
const fn syscall_rcx_is_kernel_origin(rcx: u64) -> bool {
    (rcx & (1u64 << 63)) != 0
}

// ============================================================================
// MSR 操作
// ============================================================================

/// 读取 MSR
#[inline]
unsafe fn rdmsr(msr: u32) -> u64 {
    let low: u32;
    let high: u32;
    asm!(
        "rdmsr",
        in("ecx") msr,
        out("eax") low,
        out("edx") high,
        options(nomem, nostack, preserves_flags)
    );
    ((high as u64) << 32) | (low as u64)
}

/// 写入 MSR
#[inline]
unsafe fn wrmsr(msr: u32, value: u64) {
    let low = value as u32;
    let high = (value >> 32) as u32;
    asm!(
        "wrmsr",
        in("ecx") msr,
        in("eax") low,
        in("edx") high,
        options(nomem, nostack, preserves_flags)
    );
}

// ============================================================================
// P1-A D1-ARC-ENTRY-STATE: kernel GS enforcement
// ============================================================================

/// Bit N set after CPU N has programmed `SYSCALL_PERCPU[N]` and performed
/// the boot SWAPGS so *this* CPU runs with kernel `IA32_GS_BASE`.
///
/// Per-CPU (not a single global) so an early AP cannot false-positive against
/// BSP's ready bit before the AP's own `init_syscall_percpu` + swapgs.
static SYSCALL_GS_READY_MASK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Assert that `IA32_GS_BASE` points at **this CPU's** `SYSCALL_PERCPU` slot.
///
/// After a correct CPL3→kernel entry (`swapgs` on syscall/timer Ring-3 path, or
/// already-kernel GS on CPL0 IRQ), GS must address per-CPU syscall metadata.
/// Scheduling or KPTI CR3 loads with user GS active is the R178-1 class.
///
/// The check is exact-slot, not array-range. A foreign
/// CPU's slot inside `SYSCALL_PERCPU` would still mean cross-CPU state
/// corruption on schedule, so range membership alone is insufficient.
///
/// No-op until **this** CPU has completed `init_syscall_percpu` (bit in
/// `SYSCALL_GS_READY_MASK`).
#[inline]
pub fn assert_kernel_gs_base() {
    use core::sync::atomic::Ordering;
    let cpu = cpu_local::current_cpu_id();
    if cpu >= 64 {
        return;
    }
    let mask = SYSCALL_GS_READY_MASK.load(Ordering::Acquire);
    if (mask & (1u64 << cpu)) == 0 {
        return;
    }

    let gs_base = unsafe { rdmsr(IA32_GS_BASE) };

    assert!(
        gs_base_is_exact_slot(gs_base, cpu),
        "P1-A ENTRY-STATE: CPU {} IA32_GS_BASE=0x{:x} != exact SYSCALL_PERCPU slot 0x{:x} — \
         missing swapgs / enter_kernel_state before schedule, or foreign-CPU GS slot?",
        cpu,
        gs_base,
        expected_gs_slot(cpu)
    );
}

/// The enforcement predicate — `gs_base` must be **exactly** this CPU's
/// `SYSCALL_PERCPU` slot. Factored out so the negative self-test exercises the
/// same predicate the production assertion uses (an array-range check would
/// wrongly return true for a foreign CPU's slot).
#[inline]
fn gs_base_is_exact_slot(gs_base: u64, cpu: usize) -> bool {
    gs_base == expected_gs_slot(cpu)
}

/// Address of the exact `SYSCALL_PERCPU[cpu]` slot this CPU must have in
/// `IA32_GS_BASE` after kernel entry.
///
/// # Panics
/// Panics if `cpu >= SYSCALL_MAX_CPUS`; callers gate on the ready mask first.
#[inline]
fn expected_gs_slot(cpu: usize) -> u64 {
    assert!(
        cpu < SYSCALL_MAX_CPUS,
        "CPU index out of SYSCALL_PERCPU range"
    );
    // SAFETY: raw address computation only (addr_of! creates no reference to
    // the mutable static); SYSCALL_PERCPU has fixed layout for the kernel's life.
    unsafe {
        (core::ptr::addr_of!(SYSCALL_PERCPU) as u64)
            + (core::mem::size_of::<SyscallPerCpu>() as u64) * (cpu as u64)
    }
}

/// Boot self-check: kernel GS must already be active after `init_syscall_percpu(0)`.
///
/// S-2 negative probe: an adjacent CPU's slot must NOT satisfy the exact-slot
/// predicate — this pins the D3-ARC-GS-ASSERT hardening (exact ownership, not
/// array-range membership).
pub fn run_entry_state_gs_self_test() {
    assert_kernel_gs_base();

    let cpu = cpu_local::current_cpu_id();
    if cpu + 1 < SYSCALL_MAX_CPUS {
        // Feed the adjacent slot's address through the SAME enforcement
        // predicate: it lies inside SYSCALL_PERCPU, so a regressed
        // array-range check would accept it; the exact-slot check must not.
        let foreign = expected_gs_slot(cpu + 1);
        assert!(
            !gs_base_is_exact_slot(foreign, cpu),
            "S-2 GS self-test: adjacent-slot address must fail the exact-slot predicate"
        );
    }
}

/// 系统调用入口是否已初始化
/// Use AtomicBool instead of static mut to prevent data races
/// if multiple CPUs attempt concurrent init_syscall_msr calls.
static SYSCALL_INITIALIZED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// 初始化 SYSCALL/SYSRET MSR
///
/// 配置快速系统调用机制，使用户态程序可以通过 SYSCALL 指令进入内核。
///
/// # Arguments
///
/// * `syscall_entry` - 系统调用入口函数地址（汇编存根）
///
/// # Safety
///
/// - 必须在每个 CPU 上调用，且在该 CPU 的 GDT 加载之后
///   （STAR/LSTAR/SFMASK 与 EFER.SCE 均为 per-CPU MSR，BSP 与每个 AP 都必须各自配置）
/// - syscall_entry 必须是有效的系统调用处理程序地址
///
/// # STAR MSR 布局 (64-bit 模式)
///
/// ```text
/// bits 63:48 = 用户代码段选择子基址（SYSRET 加载 CS = 此值 + 16, SS = 此值 + 8）
/// bits 47:32 = 内核代码段选择子（SYSCALL 加载 CS = 此值, SS = 此值 + 8）
/// bits 31:0  = 保留（32-bit 模式使用）
/// ```
pub unsafe fn init_syscall_msr(syscall_entry: u64) {
    // STAR/LSTAR/SFMASK and EFER.SCE are PER-CPU MSRs — every
    // logical CPU (the BSP and each AP) MUST program its own copy. The previous
    // global `SYSCALL_INITIALIZED` early-return ran the MSR programming only on
    // the first (BSP) call and skipped it on every AP, leaving APs with a
    // reset-value LSTAR (=0): a `syscall` executed on an AP then transferred to
    // RIP 0 in ring 0 (and SYSRET loaded reset-value selectors). The writes
    // below are per-CPU (wrmsr affects only the executing CPU) and idempotent,
    // so they now run UNCONDITIONALLY on every CPU. `SYSCALL_INITIALIZED` is kept
    // only to (a) back `is_initialized()` and (b) gate the one-time, KASLR-
    // sensitive MSR dump so the LSTAR address is not logged once per CPU.
    let sel = gdt::selectors();

    // 获取选择子的原始值（不含 RPL）
    let kernel_cs = sel.kernel_code.0 as u64;
    let user_data = sel.user_data.0 as u64;

    // STAR 布局计算：
    // SYSRET (64-bit): CS = STAR[63:48] + 16, SS = STAR[63:48] + 8
    // 目标：CS = 0x23 (user_code | RPL=3), SS = 0x1b (user_data | RPL=3)
    // 计算：STAR[63:48] = 0x23 - 16 = 0x13 = (user_data - 8) | 3
    let sysret_base = (user_data - 8) | 3;

    let star_value = (sysret_base << 48) | (kernel_cs << 32);

    // 写入 STAR
    wrmsr(IA32_STAR, star_value);

    // 写入 LSTAR (系统调用入口点)
    wrmsr(IA32_LSTAR, syscall_entry);

    // 写入 SFMASK (SYSCALL 时清除的 RFLAGS 位)
    // 清除 IF/TF/DF/AC 以及 IOPL/NT/RF，防止特权/调试位带入内核
    let sfmask =
        RFLAGS_IF | RFLAGS_TF | RFLAGS_DF | RFLAGS_AC | RFLAGS_IOPL | RFLAGS_NT | RFLAGS_RF;
    wrmsr(IA32_SFMASK, sfmask);

    // GS base initialization moved to init_syscall_percpu()
    // which is called per-CPU after stack allocation. The kernel GS base
    // will point to each CPU's SyscallPerCpu structure for GS-relative
    // addressing in syscall entry/exit.
    // Note: For BSP, init_syscall_percpu(0) must be called after this function.

    // 启用 EFER.SCE (System Call Extensions)
    let efer = rdmsr(IA32_EFER);
    wrmsr(IA32_EFER, efer | EFER_SCE);

    // Publish "first CPU done" exactly once. The CAS both backs
    // `is_initialized()` and selects the single CPU allowed to emit the one-time
    // dump/log below — so the per-CPU re-programming never re-logs the KASLR-
    // sensitive LSTAR address (debug) or spams the line once per AP (release).
    let first_cpu = SYSCALL_INITIALIZED
        .compare_exchange(
            false,
            true,
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        )
        .is_ok();

    // Gate LSTAR/STAR/SFMASK values behind debug_assertions.
    // These contain kernel code addresses that defeat KASLR if leaked
    // to serial console or log output in production builds.
    #[cfg(debug_assertions)]
    if first_cpu {
        kprintln!("SYSCALL MSR initialized:");
        kprintln!("  STAR:   0x{:016x}", star_value);
        kprintln!("  LSTAR:  0x{:016x}", syscall_entry);
        kprintln!("  SFMASK: 0x{:016x}", sfmask);
        kprintln!(
            "  Kernel CS: 0x{:x}, SYSRET base: 0x{:x}",
            kernel_cs,
            sysret_base
        );
    }
    #[cfg(not(debug_assertions))]
    if first_cpu {
        klog_always!("SYSCALL MSR initialized");
    }
}

/// 检查 SYSCALL/SYSRET 是否已初始化
pub fn is_initialized() -> bool {
    SYSCALL_INITIALIZED.load(core::sync::atomic::Ordering::Acquire)
}

/// 获取当前 STAR MSR 值（调试用）
pub fn get_star() -> u64 {
    unsafe { rdmsr(IA32_STAR) }
}

/// 获取当前 LSTAR MSR 值（调试用）
pub fn get_lstar() -> u64 {
    unsafe { rdmsr(IA32_LSTAR) }
}

// ============================================================================
// Syscall 帧访问（供 clone/fork 使用）
// ============================================================================

/// Syscall 帧结构（与汇编保存布局一致）
///
/// 这个结构体表示 syscall_entry_stub 保存到内核栈上的寄存器帧。
/// 布局必须与汇编中的偏移量完全匹配。
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SyscallFrame {
    pub rax: u64, // 0x00: 系统调用号 / 返回值
    pub rcx: u64, // 0x08: 用户 RIP (syscall 保存)
    pub rdx: u64, // 0x10: arg2
    pub rbx: u64, // 0x18: callee-saved
    pub rsp: u64, // 0x20: 用户 RSP
    pub rbp: u64, // 0x28: callee-saved
    pub rsi: u64, // 0x30: arg1
    pub rdi: u64, // 0x38: arg0
    pub r8: u64,  // 0x40: arg4
    pub r9: u64,  // 0x48: arg5
    pub r10: u64, // 0x50: arg3
    pub r11: u64, // 0x58: 用户 RFLAGS (syscall 保存)
    pub r12: u64, // 0x60: callee-saved
    pub r13: u64, // 0x68: callee-saved
    pub r14: u64, // 0x70: callee-saved
    pub r15: u64, // 0x78: callee-saved
}

/// 获取当前 CPU 的 syscall 帧指针
///
/// 在 syscall 处理期间调用，返回指向当前 syscall 帧的指针。
/// 用于 clone/fork 读取调用者的寄存器状态。
///
/// # Safety
///
/// 只能在 syscall 处理器内部调用（即 syscall_dispatcher 执行期间）。
/// 在 syscall 处理结束后，返回的指针将无效。
///
/// # R102-6 FIX: Lifetime Containment
///
/// The underlying data is only valid for the duration of the active syscall on
/// this CPU. This function is private (`fn`, not `pub fn`) and exists solely as
/// the registered callback for `kernel_core::register_syscall_frame_callback`.
/// External callers MUST use `with_current_syscall_frame()` which contains the
/// reference inside a closure, preventing escape.
///
/// # Returns
///
/// 返回 Some(&SyscallFrame) 如果在 syscall 上下文中，否则返回 None
fn get_current_syscall_frame_inner() -> Option<&'static kernel_core::SyscallFrame> {
    // Keep `current_cpu_id()` and the `SYSCALL_PERCPU[cpu_id]` read atomic with
    // respect to preemption/CPU migration so a migrated task never observes
    // another CPU's `frame_ptr` slot.
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return None;
        }
        unsafe {
            let ptr = SYSCALL_PERCPU[cpu_id].frame_ptr;
            if ptr == 0 {
                None
            } else {
                // 类型转换安全：arch::SyscallFrame 和 kernel_core::SyscallFrame 布局完全相同
                Some(&*(ptr as *const kernel_core::SyscallFrame))
            }
        }
    })
}

/// Execute a closure with the current syscall frame.
///
/// This is the public API for accessing the syscall frame during a syscall handler.
/// The closure-based design prevents the frame reference from escaping beyond the
/// active syscall window, eliminating the use-after-free hazard of the old
/// `get_current_syscall_frame() -> Option<&'static SyscallFrame>` API.
///
/// # Arguments
///
/// * `f` - Closure that receives `&SyscallFrame` and returns a value of type `R`.
///
/// # Returns
///
/// `Some(R)` if called during an active syscall on this CPU, `None` otherwise.
pub fn with_current_syscall_frame<F, R>(f: F) -> Option<R>
where
    F: FnOnce(&kernel_core::SyscallFrame) -> R,
{
    get_current_syscall_frame_inner().map(f)
}

/// M0 item 5: record the PID that owns the current syscall frame.
///
/// Called by the kernel_core syscall dispatcher at entry (via a registered callback)
/// so the MUTABLE frame accessor can reject a STALE cross-task `frame_ptr`. Runs on
/// the per-CPU GS structure with interrupts effectively disabled for the relevant
/// window (the dispatcher runs in the task's own context); a plain write is safe
/// (single writer per CPU, no concurrent reader on the same CPU).
fn set_frame_owner_inner(pid: u64) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return;
        }
        // SAFETY: per-CPU slot, single-writer with IRQs disabled on this CPU.
        unsafe {
            SYSCALL_PERCPU[cpu_id].frame_owner_pid = pid;
        }
    });
}

/// M0 item 5 (1b-2): read this CPU's raw `(frame_ptr, frame_owner_pid)` binding.
///
/// Used at the syscall dispatcher entry to SNAPSHOT the live frame binding into the
/// PCB so a blocked-and-resumed return tail can republish it (the per-CPU `frame_ptr`
/// is zeroed by `switch_context` on a block). Returns `(0, 0)` for an out-of-range
/// CPU index. Reads only — never mutates per-CPU state.
fn get_frame_binding_inner() -> (u64, u64) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return (0, 0);
        }
        // SAFETY: per-CPU slot, atomic w.r.t. migration with IRQs disabled.
        unsafe {
            (
                SYSCALL_PERCPU[cpu_id].frame_ptr,
                SYSCALL_PERCPU[cpu_id].frame_owner_pid,
            )
        }
    })
}

/// M0 item 5 (1b-2): REPUBLISH this CPU's `(frame_ptr, frame_owner_pid)` binding.
///
/// Called by `maybe_deliver_signal` from a PCB-saved binding when a blocked syscall
/// has resumed (its per-CPU `frame_ptr` was zeroed on the block). Writes BOTH fields
/// together so the owner-checked mutable accessor sees a consistent pair. The signal
/// delivery path runs in the task's own syscall context on this CPU with no concurrent
/// same-CPU reader.
///
/// LEAK BOUND (NOT "zeroed before any return"): the republished pointer is re-zeroed by
/// the ordinary syscall epilogue and by every `switch_context` switch-out. The dispatcher
/// tail's post-delivery `reschedule_if_needed` MAY switch away first via the
/// `save_context`+`enter_usermode` path, which does NOT zero `frame_ptr` — so a republished
/// value can briefly outlive this CPU's switch. That is harmless: the owner-checked MUTABLE
/// accessor rejects it for any other PID, and the only un-owner-checked reader
/// (`get_current_syscall_frame_inner`, used by clone/fork) runs ONLY mid-syscall, where the
/// entry ASM has already overwritten `frame_ptr` with that task's own live frame.
fn set_frame_binding_inner(frame_ptr: u64, owner_pid: u64) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return;
        }
        // SAFETY: per-CPU slot, single-writer with IRQs disabled on this CPU.
        unsafe {
            SYSCALL_PERCPU[cpu_id].frame_ptr = frame_ptr;
            SYSCALL_PERCPU[cpu_id].frame_owner_pid = owner_pid;
        }
    });
}

/// Hardware debug register state stored in `SyscallPerCpu::dr_dirty`:
/// - `0` (`DR_STATE_CLEAN`): hardware `DR0..DR3`, `DR6`, `DR7` are zero.
/// - `1` (`DR_STATE_DIRTY_SCRUB`): hardware DRs need scrubbing on the next
///   syscall entry or context switch-out.
/// - `2` (`DR_STATE_USER_ACTIVE`): current Ring-3 task has validated ptrace
///   hardware breakpoints/watchpoints armed in `DR0..DR3`/`DR7`; kept armed
///   across syscalls and scrubbed automatically on context switch-out (`!= 0`).
pub const DR_STATE_CLEAN: u64 = 0;
pub const DR_STATE_DIRTY_SCRUB: u64 = 1;
pub const DR_STATE_USER_ACTIVE: u64 = 2;

/// Mark this CPU's hardware debug registers (`DR0..DR3`, `DR6`, `DR7`) dirty so
/// the next syscall entry or context switch scrubs them to zero.
///
/// Only transitions `DR_STATE_CLEAN (0) -> DR_STATE_DIRTY_SCRUB (1)` so active
/// user ptrace watchpoints (`DR_STATE_USER_ACTIVE == 2`) are not prematurely
/// scrubbed on unrelated syscalls (context switch-out still scrubs any `!= 0`).
#[inline]
pub fn mark_debug_regs_dirty() {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id < SYSCALL_MAX_CPUS {
            // SAFETY: single-writer per CPU with interrupts disabled.
            unsafe {
                if SYSCALL_PERCPU[cpu_id].dr_dirty == DR_STATE_CLEAN {
                    SYSCALL_PERCPU[cpu_id].dr_dirty = DR_STATE_DIRTY_SCRUB;
                }
            }
        }
    });
}

/// Apply (`Some`) or scrub (`None`) the current CPU's hardware debug registers
/// (`DR0..DR3`, `DR6`, `DR7`) for the running Ring-3 task.
///
/// Disarms `DR7` before writing `DR0..DR3` so no transient half-updated
/// breakpoint can fire, and sets `dr_dirty = DR_STATE_USER_ACTIVE (2)` when
/// armed so context switch-out (`cmp gs:[percpu_dr_dirty], 0`) unconditionally
/// scrubs hardware DRs before switching to another task.
pub fn apply_user_debug_regs(regs: Option<kernel_core::process::ActiveDebugRegs>) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return;
        }
        #[cfg(target_os = "none")]
        unsafe {
            match regs {
                Some(active) => {
                    let zero = 0u64;
                    asm!(
                        "mov dr7, {zero}",
                        "mov dr0, {d0}",
                        "mov dr1, {d1}",
                        "mov dr2, {d2}",
                        "mov dr3, {d3}",
                        "mov dr6, {zero}",
                        "mov dr7, {d7}",
                        zero = in(reg) zero,
                        d0 = in(reg) active.dr[0],
                        d1 = in(reg) active.dr[1],
                        d2 = in(reg) active.dr[2],
                        d3 = in(reg) active.dr[3],
                        d7 = in(reg) active.dr7,
                        options(nostack),
                    );
                    SYSCALL_PERCPU[cpu_id].dr_dirty = DR_STATE_USER_ACTIVE;
                }
                None => {
                    if SYSCALL_PERCPU[cpu_id].dr_dirty != DR_STATE_CLEAN {
                        asm!(
                            "xor eax, eax",
                            "mov dr7, rax",
                            "mov dr0, rax",
                            "mov dr1, rax",
                            "mov dr2, rax",
                            "mov dr3, rax",
                            "mov dr6, rax",
                            out("rax") _,
                            options(nostack),
                        );
                        SYSCALL_PERCPU[cpu_id].dr_dirty = DR_STATE_CLEAN;
                    }
                }
            }
        }
        #[cfg(not(target_os = "none"))]
        unsafe {
            SYSCALL_PERCPU[cpu_id].dr_dirty = if regs.is_some() {
                DR_STATE_USER_ACTIVE
            } else {
                DR_STATE_CLEAN
            };
        }
    });
}

/// Stage and unconditionally commit the FS/GS bases the
/// currently-running task must have on the MSRs.
///
/// Unconditional `wrmsr` is required even with `CR4.FSGSBASE=0`: Ring-3 can
/// execute `mov fs, sel` / `mov gs, sel` to reload a segment descriptor base
/// (zeroing the hardware base without trapping), so a software cache of the
/// last-written MSR value would silently disagree with hardware.
pub fn stage_pending_tls_bases(fs_base: u64, gs_base: u64) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return;
        }
        // SAFETY: per-CPU slot, single-writer on this CPU with IRQs disabled.
        unsafe {
            let slot = &mut SYSCALL_PERCPU[cpu_id];
            slot.pending_fs_base = fs_base;
            slot.pending_gs_base = gs_base;
            wrmsr(IA32_FS_BASE, fs_base);
            wrmsr(IA32_KERNEL_GS_BASE, gs_base);
        }
    });
}

/// Boot probe for the actual kernel switch-out assembly. Use one context
/// as both operands: the save precedes every restore, so the continuation
/// is our own call site and no other stack, task or CR3 becomes current.
pub fn run_switch_out_probe(in_syscall: bool) -> Result<(), &'static str> {
    use crate::context_switch::{switch_context, Context};
    use x86_64::registers::segmentation::{Segment, CS, SS};

    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu = cpu_local::current_cpu_id();
        if cpu >= SYSCALL_MAX_CPUS || kernel_core::process::current_pid().is_some() {
            return Err("switch probe requires the boot context");
        }
        let mut ctx = Context::new();
        let ptr = core::ptr::addr_of_mut!(ctx);
        // SAFETY: SyscallFrame consists entirely of u64 registers. Keep the
        // frame alive until the GS binding has been cleared, even on failure.
        let frame: kernel_core::SyscallFrame = unsafe { core::mem::zeroed() };
        // SAFETY: BSP after GS and FPU initialization, IRQs off, no live
        // task or active debug registers. Access only our exact GS slot.
        // The direct call saves into a live, aligned kernel Context, resumes
        // on this same stack and restores CR0 (including lazy TS) before
        // returning to Rust. No user selector or user-supplied IP is loaded.
        unsafe {
            if !gs_base_is_exact_slot(rdmsr(IA32_GS_BASE), cpu)
                || SYSCALL_PERCPU[cpu].dr_dirty != DR_STATE_CLEAN
                || SYSCALL_PERCPU[cpu].syscall_active != 0
                || SYSCALL_PERCPU[cpu].frame_ptr != 0
            {
                return Err("switch probe found a busy GS slot");
            }
            if in_syscall {
                SYSCALL_PERCPU[cpu].syscall_active = 1;
                SYSCALL_PERCPU[cpu].frame_ptr = core::ptr::addr_of!(frame) as u64;
            }
            let (rip, flags, rsp): (u64, u64, u64);
            asm!(
                "mov r12, cr0",
                "stc",
                "call {switch}",
                "2:",
                "pushfq",
                "pop r8",
                "lea rax, [rip + 2b]",
                "mov r9, rsp",
                "mov cr0, r12",
                switch = sym switch_context,
                in("rdi") ptr,
                in("rsi") ptr,
                out("r12") _,
                out("rax") rip,
                out("r8") flags,
                out("r9") rsp,
                clobber_abi("C"),
            );
            let idle =
                SYSCALL_PERCPU[cpu].syscall_active == 0 && SYSCALL_PERCPU[cpu].frame_ptr == 0;
            SYSCALL_PERCPU[cpu].syscall_active = 0;
            SYSCALL_PERCPU[cpu].frame_ptr = 0;
            if !idle {
                return Err("syscall_active or frame_ptr survived switch-out");
            }
            if ctx.rip != rip
                || ctx.rsp != rsp
                || ctx.rflags != flags
                || flags & 0x201 != 1
                || ctx.cs != u64::from(CS::get_reg().0)
                || ctx.ss != u64::from(SS::get_reg().0)
            {
                return Err("saved RIP/RSP, RFLAGS or selectors differ from the resumed context");
            }
        }
        Ok(())
    })
}

/// Exercise the switch-in TLS writer with two tasks' bases in A/B/A order.
pub fn run_tls_isolation_probe() -> Result<(), &'static str> {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu = cpu_local::current_cpu_id();
        if cpu >= SYSCALL_MAX_CPUS || kernel_core::process::current_pid().is_some() {
            return Err("TLS probe requires the boot context");
        }
        // SAFETY: IRQs pin us to this initialized slot. Only canonical,
        // never dereferenced lower-half bases are staged. Save the live and
        // pending pairs independently and restore both before reenabling IRQs.
        unsafe {
            let kernel_gs = rdmsr(IA32_GS_BASE);
            if !gs_base_is_exact_slot(kernel_gs, cpu) {
                return Err("TLS probe found a foreign GS slot");
            }
            let live = (rdmsr(IA32_FS_BASE), rdmsr(IA32_KERNEL_GS_BASE));
            let pending = (
                SYSCALL_PERCPU[cpu].pending_fs_base,
                SYSCALL_PERCPU[cpu].pending_gs_base,
            );
            let a = (0x1234_5000, 0x3456_7000);
            let b = (0x7654_3000, 0x5678_9000);
            let mut result = Ok(());
            for (fs, gs) in [a, b, a] {
                stage_pending_tls_bases(fs, gs);
                if (rdmsr(IA32_FS_BASE), rdmsr(IA32_KERNEL_GS_BASE)) != (fs, gs)
                    || (
                        SYSCALL_PERCPU[cpu].pending_fs_base,
                        SYSCALL_PERCPU[cpu].pending_gs_base,
                    ) != (fs, gs)
                    || rdmsr(IA32_GS_BASE) != kernel_gs
                {
                    result = Err("staged FS/GS leaked or kernel GS changed");
                    break;
                }
            }
            wrmsr(IA32_FS_BASE, live.0);
            wrmsr(IA32_KERNEL_GS_BASE, live.1);
            SYSCALL_PERCPU[cpu].pending_fs_base = pending.0;
            SYSCALL_PERCPU[cpu].pending_gs_base = pending.1;
            result
        }
    })
}

/// M0 item 5: MUTABLE access to the current syscall frame, for signal-handler
/// delivery (it redirects RIP/RSP/args to the handler).
///
/// Returns the raw frame pointer ONLY when ALL hold: the CPU index is valid, the GS
/// `frame_ptr` is non-zero (a live syscall frame is present — zeroed on a blocking
/// `switch_context`), AND the recorded `frame_owner_pid` equals `expected_pid` (the
/// caller's `current_pid()`). The owner check rejects a stale `frame_ptr` left by the
/// Ring-3 schedule path (`save_context` + `enter_usermode`, which does NOT zero it);
/// at the syscall-return tail the bare non-zero check already suffices, but the owner
/// check is the invariant a future preemptive-IRQ-delivery slice will rely on.
///
/// # Safety contract for the caller
/// The returned pointer is the live kernel-stack `SyscallFrame`; it is valid only for
/// the duration of the active syscall on this CPU (the same lifetime contract as
/// `with_current_syscall_frame`). The FPU save area is the 512 bytes immediately
/// ABOVE the frame (`frame_ptr + SYSCALL_FRAME_SIZE`), unconditionally `fxsave64`d on
/// entry and `fxrstor64`d on exit.
fn get_current_syscall_frame_mut_inner(
    expected_pid: u64,
) -> Option<*mut kernel_core::SyscallFrame> {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = cpu_local::current_cpu_id();
        if cpu_id >= SYSCALL_MAX_CPUS {
            return None;
        }
        unsafe {
            let ptr = SYSCALL_PERCPU[cpu_id].frame_ptr;
            let owner = SYSCALL_PERCPU[cpu_id].frame_owner_pid;
            if ptr == 0 || owner != expected_pid {
                None
            } else {
                Some(ptr as *mut kernel_core::SyscallFrame)
            }
        }
    })
}

/// 注册 syscall 帧回调到 kernel_core
///
/// 在 syscall 初始化时调用，让 kernel_core 能访问当前 syscall 帧
pub fn register_frame_callback() {
    kernel_core::register_syscall_frame_callback(get_current_syscall_frame_inner);
    // M0 item 5: register the mutable-frame accessor + the owner-setter used by the
    // syscall-return signal-delivery path.
    kernel_core::syscall::register_syscall_frame_mut_callback(get_current_syscall_frame_mut_inner);
    kernel_core::syscall::register_set_frame_owner_callback(set_frame_owner_inner);
    // M0 item 5 (1b-2): the raw (frame_ptr, owner) get/set used to snapshot the live
    // binding at syscall entry and republish it on the blocked-resume return tail.
    kernel_core::syscall::register_get_frame_binding_callback(get_frame_binding_inner);
    kernel_core::syscall::register_set_frame_binding_callback(set_frame_binding_inner);
    // The FS/GS staging writer used by arch_prctl (W3) and exec TLS reset (W4)
    // in kernel_core (which cannot depend on arch directly).
    kernel_core::syscall::register_stage_pending_tls_bases_callback(stage_pending_tls_bases);
    kernel_core::syscall::register_sync_current_debug_regs_callback(apply_user_debug_regs);
}

/// Initialize per-CPU syscall metadata and kernel GS base.
///
/// Must be called once per CPU after its scratch stacks are allocated.
/// This sets up the GS-based per-CPU addressing used in syscall entry.
///
/// # Arguments
///
/// * `cpu_id` - Logical CPU index (0 = BSP, 1+ = APs)
///
/// # Safety
///
/// - Must be called with interrupts disabled
/// - Must be called only once per CPU
/// - Must be called after SYSCALL_SCRATCH_STACKS is initialized
pub unsafe fn init_syscall_percpu(cpu_id: usize) {
    assert!(
        cpu_id < SYSCALL_MAX_CPUS,
        "CPU ID {} out of range for syscall per-CPU init",
        cpu_id
    );

    // Pre-compute scratch stack top for this CPU
    let scratch_base = SYSCALL_SCRATCH_STACKS[cpu_id].0.as_ptr() as usize;
    SYSCALL_PERCPU[cpu_id].scratch_top = (scratch_base + SYSCALL_SCRATCH_SIZE) as u64;
    SYSCALL_PERCPU[cpu_id].user_rsp_shadow = 0;
    SYSCALL_PERCPU[cpu_id].frame_ptr = 0;
    // Initialize syscall active flag to 0 (idle)
    SYSCALL_PERCPU[cpu_id].syscall_active = 0;
    // No staged TLS at init (kernel has FS/GS base 0 until a user task runs).
    SYSCALL_PERCPU[cpu_id].pending_fs_base = 0;
    SYSCALL_PERCPU[cpu_id].pending_gs_base = 0;
    // Issue #109 §2.1: store 1-based CPU ID and direct PerCpuData pointer in the
    // trailing alignment padding so current_cpu_id() / current_cpu() become a single
    // `mov rax, qword ptr gs:[offset]` once every online CPU has published.
    SYSCALL_PERCPU[cpu_id].encoded_cpu_id = (cpu_id + 1) as u64;
    SYSCALL_PERCPU[cpu_id].per_cpu_data_ptr = cpu_local::PER_CPU_DATA
        .get_cpu(cpu_id)
        .map_or(0, |per_cpu| per_cpu as *const cpu_local::PerCpuData as u64);

    // Scrub hardware debug registers once per CPU at bring-up and clear `dr_dirty`.
    // Ring-3 cannot execute `mov dr*` (#GP); `#DB` re-arms `dr_dirty = 1`.
    asm!(
        "xor eax, eax",
        "mov dr0, rax",
        "mov dr1, rax",
        "mov dr2, rax",
        "mov dr3, rax",
        "mov dr6, rax",
        "mov dr7, rax",
        out("rax") _,
        options(nostack, nomem),
    );
    SYSCALL_PERCPU[cpu_id].dr_dirty = 0;
    SYSCALL_PERCPU[cpu_id].kernel_rsp0 = gdt::get_kernel_stack().as_u64();
    SYSCALL_PERCPU[cpu_id].hardirq_stack_top = gdt::hardirq_stack_top(cpu_id);
    SYSCALL_PERCPU[cpu_id].hardirq_stack_in_use = 0;
    SYSCALL_PERCPU[cpu_id].kpti_entry_stack_user_top = 0;
    SYSCALL_PERCPU[cpu_id].kpti_entry_stack_kern_top = 0;

    // Program kernel GS base to point to this CPU's SyscallPerCpu
    // After SWAPGS, GS:0 will point to SYSCALL_PERCPU[cpu_id]
    let percpu_addr = &SYSCALL_PERCPU[cpu_id] as *const SyscallPerCpu as u64;
    wrmsr(IA32_KERNEL_GS_BASE, percpu_addr);

    // User FS/GS base start at 0 (matching committed_fs_base/committed_gs_base = 0)
    wrmsr(IA32_FS_BASE, 0);
    wrmsr(IA32_GS_BASE, 0);

    // 立即执行 SWAPGS，使内核从启动
    // 开始就运行在 "post-SWAPGS" 状态：
    //   IA32_GS_BASE         = 内核 per-CPU 指针（内核态活跃使用）
    //   IA32_KERNEL_GS_BASE  = 0（将由调度器写入用户 GS 值）
    //
    // 若不执行此 SWAPGS，首次 enter_usermode() 路径中的 SWAPGS 会将两个
    // MSR 从 (GS_BASE=0, KERNEL_GS_BASE=0) 交换为 (0, 0)，导致后续
    // SYSCALL 入口的 SWAPGS 无法恢复 per-CPU 指针，引发 DOUBLE FAULT。
    asm!("swapgs", options(nostack, preserves_flags));

    // Mark THIS CPU ready for GS entry-state checks (per-CPU bit).
    if cpu_id < 64 {
        SYSCALL_GS_READY_MASK.fetch_or(1u64 << cpu_id, core::sync::atomic::Ordering::Release);
    }
    // Wire the checker into kernel_core schedule entry (kernel_core holds a fn
    // pointer; arch registers it here — Once is idempotent across BSP/APs).
    kernel_core::scheduler_hook::register_kernel_gs_assert(assert_kernel_gs_base);
}

/// Issue #109 §2.1: populate and verify this CPU's GS-base per-CPU identity fields
/// (`gs:[80]` = `cpu_id + 1`, `gs:[88]` = `&PER_CPU_DATA.cpus[cpu_id]`), then set
/// this CPU's bit in `cpu_local`'s GS identity publication mask.
///
/// Must be called on CPU `cpu_id` after both `PER_CPU_DATA` and `init_syscall_percpu(cpu_id)`
/// have run and before `start_aps()` selects the system-wide identity method.
pub fn publish_gs_percpu_identity(cpu_id: usize) {
    assert!(
        cpu_id < SYSCALL_MAX_CPUS,
        "publish_gs_percpu_identity: CPU ID {} out of range",
        cpu_id
    );
    let per_cpu_ptr = cpu_local::PER_CPU_DATA
        .get_cpu(cpu_id)
        .expect("PER_CPU_DATA must be initialized before publishing GS identity")
        as *const cpu_local::PerCpuData as u64;
    // SAFETY: called once per CPU during bring-up before GS identity is selected;
    // this CPU exclusively owns SYSCALL_PERCPU[cpu_id].
    unsafe {
        SYSCALL_PERCPU[cpu_id].encoded_cpu_id = (cpu_id + 1) as u64;
        SYSCALL_PERCPU[cpu_id].per_cpu_data_ptr = per_cpu_ptr;
    }
    assert_kernel_gs_base();
    cpu_local::publish_gs_identity(cpu_id);
}

// ============================================================================
// C ABI 辅助函数
// ============================================================================

/// Scrub hardware debug registers (`DR0..DR3`, `DR6`, `DR7`) when `dr_dirty` is
/// set on this CPU. Runs from `syscall_get_kernel_rsp0` while interrupts remain
/// disabled (`IF=0`), keeping `syscall_entry_stub`'s static branch set exact
/// for the KPTI/SWAPGS mitigation proof while avoiding 6 KVM `MOV DR` VM-exits
/// on clean syscalls.
#[inline]
unsafe fn scrub_debug_regs_if_dirty() {
    let dirty: u64;
    asm!(
        "mov {dirty}, qword ptr gs:[{off}]",
        dirty = out(reg) dirty,
        off = const PERCPU_DR_DIRTY_OFFSET,
        options(nostack, readonly, preserves_flags),
    );
    if dirty == DR_STATE_DIRTY_SCRUB {
        asm!(
            "xor eax, eax",
            "mov dr7, rax",
            "mov dr0, rax",
            "mov dr1, rax",
            "mov dr2, rax",
            "mov dr3, rax",
            "mov dr6, rax",
            "mov qword ptr gs:[{off}], rax",
            off = const PERCPU_DR_DIRTY_OFFSET,
            out("rax") _,
            options(nostack),
        );
    }
}

/// 获取内核栈顶（TSS RSP0）
///
/// # Safety
///
/// 仅由 syscall_entry_stub 汇编代码调用
#[no_mangle]
extern "C" fn syscall_get_kernel_rsp0() -> u64 {
    // SAFETY: called from `syscall_entry_stub` with kernel GS active and IF=0.
    unsafe {
        scrub_debug_regs_if_dirty();
        let cached: u64;
        asm!(
            "mov {rsp0}, qword ptr gs:[{off}]",
            rsp0 = out(reg) cached,
            off = const PERCPU_KERNEL_RSP0_OFFSET,
            options(nostack, readonly, preserves_flags),
        );
        if cached != 0 {
            return cached;
        }
    }
    gdt::get_kernel_stack().as_u64()
}

/// Outcome of the final IRQ-masked syscall-return boundary check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SyscallExitCommit {
    /// Commit via normal `SYSRETQ` (or `RFLAGS.TF` `IRETQ`) with `IF=0`.
    NormalOrTf,
    /// Commit via pending `PtraceRipRflags::Syscall` `IRETQ` with `IF=0`.
    PendingIretq {
        user_rip: u64,
        user_rflags: u64,
        frame_ptr: u64,
    },
}

/// Final interrupt-disabled syscall-exit boundary protocol for BOTH `SYSRETQ`
/// and `IRETQ` returns (R7-1 / R7-03).
///
/// Closes the Ring-0 interrupt window between the process-context scheduler's
/// last observation (and `rseq_on_syscall_return`) and the hardware return to
/// userspace:
/// - Disables interrupts (`disable_irqs`) before checking `is_mandatory_pending`.
/// - If a mandatory descheduling obligation arrived late (e.g., timer IRQ
///   exhausting CBS/RT/cgroup budget while still in Ring 0), re-enables
///   interrupts, runs `resched_and_rseq` (preserving any `ptrace_irq_rip_rflags`
///   overlay across migration), and rechecks with `IF=0`.
/// - If a syscall-specific `IRETQ` overlay is pending, takes it via non-blocking
///   `try_take_iretq` while `IF=0`; on transient lock contention (`Err(())`),
///   briefly unmasks IRQs + `spin_loop()` and loops back to recheck mandatory
///   obligations with `IF=0`.
/// - Always returns with `IF=0` STILL disabled so no Ring-0 timer IRQ can fire
///   before `SYSRETQ` / `IRETQ` atomically restores user `RFLAGS`.
#[inline]
fn finalize_syscall_exit_irq_off<Disable, Enable, IsPending, Resched, HasIretq, TryTakeIretq>(
    mut disable_irqs: Disable,
    mut enable_irqs: Enable,
    mut is_mandatory_pending: IsPending,
    mut resched_and_rseq: Resched,
    mut has_pending_iretq: HasIretq,
    mut try_take_iretq: TryTakeIretq,
) -> SyscallExitCommit
where
    Disable: FnMut(),
    Enable: FnMut(),
    IsPending: FnMut() -> bool,
    Resched: FnMut(),
    HasIretq: FnMut() -> bool,
    TryTakeIretq: FnMut() -> Result<Option<(u64, u64, u64)>, ()>,
{
    loop {
        disable_irqs();
        if is_mandatory_pending() {
            enable_irqs();
            resched_and_rseq();
            continue;
        }
        if has_pending_iretq() {
            match try_take_iretq() {
                Ok(Some((user_rip, user_rflags, frame_ptr))) => {
                    return SyscallExitCommit::PendingIretq {
                        user_rip,
                        user_rflags,
                        frame_ptr,
                    };
                }
                Ok(None) => return SyscallExitCommit::NormalOrTf,
                Err(()) => {
                    enable_irqs();
                    core::hint::spin_loop();
                    continue;
                }
            }
        }
        return SyscallExitCommit::NormalOrTf;
    }
}

#[cold]
#[inline(never)]
fn syscall_exit_mandatory_or_iretq_cold(fp: u64) -> SyscallExitCommit {
    finalize_syscall_exit_irq_off(
        x86_64::instructions::interrupts::disable,
        x86_64::instructions::interrupts::enable,
        kernel_core::scheduler_hook::is_mandatory_desched_pending,
        || {
            kernel_core::scheduler_hook::reschedule_if_needed_syscall_return();
            // SAFETY: `fp` was captured from `gs:[PERCPU_FRAME_PTR_OFFSET]` on
            // syscall entry before `sti` and points to this task's live
            // kernel-stack `SyscallFrame` until `SYSRETQ`/`IRETQ`.
            unsafe {
                kernel_core::syscall::refresh_current_rseq_after_syscall_resched(fp);
            }
        },
        kernel_core::process::has_pending_syscall_iretq,
        kernel_core::syscall::try_take_current_syscall_iretq,
    )
}

#[cold]
#[inline(never)]
extern "C" fn syscall_return_tf_iretq_cold(ret: i64, fp: u64) -> i64 {
    unsafe {
        let f = &*(fp as *const SyscallFrame);
        syscall_return_via_iretq(ret as u64, f.rcx, f.r11, fp);
    }
}

#[inline(always)]
fn read_percpu_frame_ptr() -> u64 {
    let fp: u64;
    unsafe {
        asm!(
            "mov {fp}, qword ptr gs:[{off_fp}]",
            fp = out(reg) fp,
            off_fp = const PERCPU_FRAME_PTR_OFFSET,
            options(nostack, readonly, preserves_flags),
        );
    }
    fp
}

#[inline(always)]
fn syscall_return_check_tf_inline(ret: i64, fp: u64) -> i64 {
    // Also route any outgoing syscall frame with `RFLAGS.TF` set (e.g. user-set
    // TF via `popfq; syscall` without a ptrace overlay) through `IRETQ` so x86-64
    // steps one user instruction before `#DB` instead of trapping immediately at
    // the return RIP on `SYSRETQ`.
    unsafe {
        if fp != 0 && ((*(fp as *const SyscallFrame)).r11 & 0x100u64) != 0 {
            return syscall_return_tf_iretq_cold(ret, fp);
        }
    }
    ret
}

#[inline(never)]
extern "C" fn syscall_dispatcher_bridge_slow(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    arg5: u64,
) -> i64 {
    // Capture this task's private `SyscallFrame` pointer BEFORE `sti` so any
    // blocking, yielding, or preempted syscall (`switch_context` zeroes
    // `gs:[PERCPU_FRAME_PTR_OFFSET]`) still preserves `RFLAGS.TF` IRETQ routing
    // on return (including across CPU migrations).
    let fp = read_percpu_frame_ptr();
    // Re-enable interrupts for Tier-1 / full syscalls (deferred past Tier-0
    // zero-call, zero-fault, zero-lock leaves to avoid a ~20 ns `sti`+`cli`
    // round-trip on ~10 ns register-only syscalls).
    unsafe {
        asm!("sti", options(nomem, nostack, preserves_flags));
    }
    let ret = kernel_core::syscall::syscall_dispatcher_tier1_or_full(
        syscall_num,
        arg0,
        arg1,
        arg2,
        arg3,
        arg4,
        arg5,
    );
    // Final interrupt-disabled mandatory-desched and pending-IRETQ gate
    // (R7-1 / R7-03 / R8-2 / R8-03). `interrupts::disable()` omits `nomem`,
    // providing the full compiler memory barrier before inspecting
    // `is_mandatory_desched_pending()`, and leaves `IF=0` all the way into
    // `syscall_return_via_iretq` or `syscall_entry_stub`'s `SYSRETQ` epilogue
    // without modifying `syscall_entry_stub`'s closed branch set.
    x86_64::instructions::interrupts::disable();
    if kernel_core::scheduler_hook::is_mandatory_desched_pending()
        || kernel_core::process::has_pending_syscall_iretq()
    {
        if let SyscallExitCommit::PendingIretq {
            user_rip,
            user_rflags,
            frame_ptr,
        } = syscall_exit_mandatory_or_iretq_cold(fp)
        {
            // SAFETY: still executing on this task's syscall kernel stack with
            // `IF=0`, no unsatisfied mandatory descheduling obligation, and the
            // task-owned `SyscallFrame` pointer carried across any reschedule.
            unsafe {
                syscall_return_via_iretq(ret as u64, user_rip, user_rflags, frame_ptr);
            }
        }
    }
    syscall_return_check_tf_inline(ret, fp)
}

/// Cold reload path for rare Tier-0 bailouts (cache miss, pending signal/resched,
/// or non-zero arg0). Taking zero arguments lets `syscall_dispatcher_bridge_tier0`
/// use all 9 caller-saved registers without spilling any callee-saved registers.
#[cold]
#[inline(never)]
extern "C" fn syscall_dispatcher_bridge_reload_slow() -> i64 {
    let fp: u64;
    unsafe {
        asm!(
            "mov {fp}, qword ptr gs:[{off_fp}]",
            fp = out(reg) fp,
            off_fp = const PERCPU_FRAME_PTR_OFFSET,
            options(nostack, readonly, preserves_flags),
        );
        let f = &*(fp as *const SyscallFrame);
        syscall_dispatcher_bridge_slow(f.rax, f.rdi, f.rsi, f.rdx, f.r10, f.r8, f.r9)
    }
}

/// Zero-spill Tier-0 leaf handler: runs with `IF=0` (~10 ns, zero locks, zero
/// user memory accesses, zero faults); `try_dispatch_tier0_leaf` already verified
/// `cpu_local::syscall_fast_blockers() == 0` and `!per_cpu.has_syscall_iretq_pending()`,
/// so on hit only the `RFLAGS.TF` check runs before returning.
///
/// Shares the exact 7-arg C ABI signature with `syscall_dispatcher_bridge` so
/// LLVM emits pure sibling `jmp` tail-calls for BOTH `tier0` and `slow`.
#[inline(never)]
extern "C" fn syscall_dispatcher_bridge_tier0(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    _arg5: u64,
) -> i64 {
    if let Some(ret) =
        kernel_core::syscall::try_dispatch_tier0_leaf(syscall_num, arg0, arg1, arg2, arg3, arg4)
    {
        return syscall_return_check_tf_inline(ret, read_percpu_frame_ptr());
    }
    syscall_dispatcher_bridge_reload_slow()
}

/// 系统调用分发器桥接
///
/// 将 C ABI 调用转发到 Rust 的 syscall_dispatcher；仅查单表判断 Tier-0 候选后
/// 零压栈尾调用 `syscall_dispatcher_bridge_tier0` 或 `syscall_dispatcher_bridge_slow`。
///
/// # Safety
///
/// 仅由 syscall_entry_stub 汇编代码调用
#[no_mangle]
extern "C" fn syscall_dispatcher_bridge(
    syscall_num: u64,
    arg0: u64,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    arg4: u64,
    arg5: u64,
) -> i64 {
    if kernel_core::syscall::is_tier0_candidate(syscall_num) {
        return syscall_dispatcher_bridge_tier0(syscall_num, arg0, arg1, arg2, arg3, arg4, arg5);
    }
    syscall_dispatcher_bridge_slow(syscall_num, arg0, arg1, arg2, arg3, arg4, arg5)
}

/// Slow-path syscall return via `IRETQ` when a tracer (or `rt_sigreturn`) set
/// `RCX`/`R11` independently of `RIP`/`RFLAGS` (`SYSRETQ` cannot restore them
/// separately). Uses the task-owned `frame_ptr` directly so voluntary yields
/// (`sched_yield`) or preemption that clear `gs:[PERCPU_FRAME_PTR_OFFSET]`
/// never lose the live frame. Mirrors `syscall_entry_stub`'s canonicality/
/// high-half guards, RFLAGS sanitization, per-CPU flag cleanup, KPTI CR3
/// switch, and `SWAPGS+LFENCE`.
unsafe fn syscall_return_via_iretq(
    ret_val: u64,
    user_rip: u64,
    user_rflags: u64,
    frame_ptr: u64,
) -> ! {
    x86_64::instructions::interrupts::disable();
    asm!(
        "mov qword ptr gs:[{off_fp}], 0",
        "mov qword ptr gs:[{off_active}], 0",
        off_fp = const PERCPU_FRAME_PTR_OFFSET,
        off_active = const PERCPU_SYSCALL_ACTIVE_OFFSET,
        options(nostack, preserves_flags),
    );
    if frame_ptr == 0 {
        syscall_bad_return(user_rip, 0);
    }
    let user_rsp = (*(frame_ptr as *const SyscallFrame)).rsp;
    // Canonical lower-half Ring-3 address check (matches `syscall_entry_stub`).
    const USER_HALF_LIMIT: u64 = 0x0000_8000_0000_0000;
    if user_rip >= USER_HALF_LIMIT || user_rsp >= USER_HALF_LIMIT {
        syscall_bad_return(user_rip, user_rsp);
    }
    let safe_rflags = (user_rflags & RFLAGS_USER_MASK) | 0x200u64;
    syscall_iretq_trampoline(
        frame_ptr as *const SyscallFrame,
        ret_val,
        user_rip,
        safe_rflags,
    )
}

#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text")]
unsafe extern "C" fn syscall_iretq_trampoline(
    frame_ptr: *const SyscallFrame,
    ret_val: u64,
    user_rip: u64,
    safe_rflags: u64,
) -> ! {
    core::arch::naked_asm!(
        // rdi = frame_ptr (in kernel_cr3 on the task's kernel stack)
        // rsi = ret_val (restored into rax)
        // rdx = validated canonical low-half user_rip
        // rcx = sanitized safe_rflags (IF=1, privileged bits cleared)
        // KPTI: if a per-address-space private entry stack is active, build the
        // 5-qword IRETQ frame via its direct-map alias under `kernel_cr3`, then
        // switch RSP to its user-CR3 VA alias after loading `kpti_user_cr3`.
        "mov rax, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "test rax, rax",
        "jz 1f",
        "mov rsp, rax",
        "1:",
        "push {user_ss}",
        "push qword ptr [rdi + {off_rsp}]",
        "push rcx",
        "push {user_cs}",
        "push rdx",
        "mov rax, rsi",
        "mov rbx, [rdi + {off_rbx}]",
        "mov rcx, [rdi + {off_rcx}]",
        "mov rdx, [rdi + {off_rdx}]",
        "mov rsi, [rdi + {off_rsi}]",
        "mov rbp, [rdi + {off_rbp}]",
        "mov r8,  [rdi + {off_r8}]",
        "mov r9,  [rdi + {off_r9}]",
        "mov r10, [rdi + {off_r10}]",
        "mov r11, [rdi + {off_r11}]",
        "mov r12, [rdi + {off_r12}]",
        "mov r13, [rdi + {off_r13}]",
        "mov r14, [rdi + {off_r14}]",
        "mov r15, [rdi + {off_r15}]",
        "mov rdi, [rdi + {off_rdi}]",
        // KPTI: switch to user CR3 before SWAPGS + IRETQ while kernel GS is active.
        "mov qword ptr gs:[{percpu_kpti_tmp}], rdx",
        "mov rdx, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "test rdx, rdx",
        "jz 2f",
        "cmp rdx, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 2f",
        "mov cr3, rdx",
        "2:",
        "mov rdx, qword ptr gs:[{percpu_kpti_tmp}]",
        "mov qword ptr gs:[{percpu_kpti_tmp}], 0",
        "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
        "je 21f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
        "sub rsp, 40",
        "21:",
        "swapgs",
        "lfence",
        "iretq",
        user_cs = const crate::context_switch::USER_CODE_SELECTOR,
        user_ss = const crate::context_switch::USER_DATA_SELECTOR,
        off_rcx = const OFF_RCX,
        off_rdx = const OFF_RDX,
        off_rbx = const OFF_RBX,
        off_rsp = const OFF_RSP,
        off_rbp = const OFF_RBP,
        off_rsi = const OFF_RSI,
        off_rdi = const OFF_RDI,
        off_r8 = const OFF_R8,
        off_r9 = const OFF_R9,
        off_r10 = const OFF_R10,
        off_r11 = const OFF_R11,
        off_r12 = const OFF_R12,
        off_r13 = const OFF_R13,
        off_r14 = const OFF_R14,
        off_r15 = const OFF_R15,
        percpu_kpti_kernel_cr3 = const PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_kpti_tmp = const PERCPU_KPTI_TMP_OFFSET,
        percpu_kpti_entry_user_top = const PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        percpu_kpti_entry_kern_top = const PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
    );
}

/// Register-preserving fast trampoline for loading TSS RSP0 on syscall entry.
///
/// Kept outside `syscall_entry_stub` so `syscall_entry_stub` preserves the exact
/// closed branch set verified by `mitigation_check.py`. On the hot path
/// (`dr_dirty == 0 && kernel_rsp0 != 0`), returns `gs:[PERCPU_KERNEL_RSP0_OFFSET]`
/// in `rax` without touching any other user GPR or spilling to the scratch stack.
/// On the cold path (early boot or after `#DB`), preserves all caller-saved user
/// GPRs and delegates to `syscall_get_kernel_rsp0` for fail-closed DR scrubbing
/// and TSS fallback.
#[unsafe(naked)]
#[no_mangle]
extern "C" fn syscall_get_kernel_rsp0_preserve() -> u64 {
    core::arch::naked_asm!(
        "cmp qword ptr gs:[{percpu_dr_dirty}], 1",
        "je 2f",
        "mov rax, qword ptr gs:[{percpu_kernel_rsp0}]",
        "test rax, rax",
        "jz 2f",
        "ret",
        "2:",
        // Scratch stack was 16B-aligned before `call`; `call` pushed an 8B
        // return address, so `sub rsp, 8` + 8 pushes (64B) restores 16B
        // alignment before calling `syscall_get_kernel_rsp0`.
        "sub rsp, 8",
        "push rdi",
        "push rsi",
        "push rdx",
        "push rcx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "call {get_rsp0}",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rcx",
        "pop rdx",
        "pop rsi",
        "pop rdi",
        "add rsp, 8",
        "ret",
        percpu_dr_dirty = const PERCPU_DR_DIRTY_OFFSET,
        percpu_kernel_rsp0 = const PERCPU_KERNEL_RSP0_OFFSET,
        get_rsp0 = sym syscall_get_kernel_rsp0,
    );
}

// ============================================================================
// 系统调用入口点
// ============================================================================

/// 系统调用入口点
///
/// 处理从用户态通过 SYSCALL 指令进入内核的情况。
///
/// ## 执行流程
///
/// 1. 保存用户 RSP 到暂存区
/// 2. 切换到临时栈
/// 3. 保存所有用户寄存器
/// 4. 获取内核栈并复制帧
/// 5. 启用中断，调用 syscall_dispatcher
/// 6. 禁用中断，恢复寄存器
/// 7. 执行 SYSRETQ 返回用户态
///
/// ## 寄存器约定
///
/// 进入时（来自 SYSCALL）：
/// - RAX = 系统调用号
/// - RDI/RSI/RDX/R10/R8/R9 = arg0-arg5
/// - RCX = 用户 RIP
/// - R11 = 用户 RFLAGS
/// - RSP = 用户栈（需要保存）
///
/// 退出时（SYSRETQ 前）：
/// - RAX = 返回值
/// - RCX = 用户 RIP
/// - R11 = 用户 RFLAGS
/// - 其他寄存器已恢复
///
/// ## 已知限制
///
/// 1. **R67-8 FIX: Per-CPU 数据**：使用 GS-relative 寻址访问 per-CPU 数据。
///    SWAPGS 后 GS 指向当前 CPU 的 SyscallPerCpu 结构，包含 scratch_top、
///    user_rsp_shadow 和 frame_ptr。每个 CPU 必须调用 init_syscall_percpu()
///    初始化其 GS base。
///
/// 2. **FPU/SIMD 状态**：在分发器调用前后使用 FXSAVE64/FXRSTOR64 保存并
///    恢复用户态 FPU/SIMD 状态。当前在内核栈上分配保存区。（Z-1 fix）
///
/// # Safety
///
/// 此函数不应被直接调用，仅作为 LSTAR 的目标。
#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text.syscall_entry_stub")]
pub unsafe extern "C" fn syscall_entry_stub() -> ! {
    core::arch::naked_asm!(
        // ========================================
        // 阶段 1: SMAP 安全 & SWAPGS & 保存用户 RSP
        // ========================================
        // Replace NOPs with CLAC for explicit SMAP defense-in-depth.
        //
        // Although SFMASK includes RFLAGS_AC (so hardware clears AC on SYSCALL entry),
        // using CLAC here provides redundant protection and makes the security intent
        // explicit for future maintainers. CLAC is part of the SMAP instruction set
        // (same as STAC) and is guaranteed to be available on any CPU with SMAP support.
        //
        // SMAP is a hard boot requirement for Zero-OS (enforced by
        // `require_smap_support()` during early boot). Since SMAP support is guaranteed
        // at this point, CLAC is always a valid instruction and will never #UD.
        // The kernel uses STAC/CLAC throughout usercopy paths (UserAccessGuard) and
        // relies on SMAP to prevent inadvertent kernel access to user memory.
        "clac",

        // CVE-2019-1125 SWAPGS 防护：
        // A SYSCALL executed by a kernel bug has RCX in the canonical high half
        // (bit 63 == 1). Test bit 63 — NOT bit 47 — while GS still holds the
        // caller's value, and fence speculation before branching. A Ring-3
        // `syscall` placed at `0x0000_7fff_ffff_fffe` sets `RCX = 0x0000_8000_0000_0000`
        // (bit 47 == 1, bit 63 == 0); testing bit 63 forces it onto the normal
        // Ring-3 `swapgs` + KPTI path where the exit canonicality guard kills it.
        "bt rcx, 63",
        "lfence",
        "jc 8f",

        // User-origin entry: switch to this CPU's kernel GS base and fence
        // speculation.  The active-bit reservation is deliberately the first
        // memory operation after SWAPGS, before user-RSP/scratch metadata.
        // `lock bts` is atomic and preserves every user GPR,
        // unlike the old `cmpxchg` sequence which had to clobber RAX/RDX.
        // A set bit means another entry owns the trampoline; return directly
        // to user mode without touching the owner's state.
        // After SWAPGS, GS points to this CPU's SyscallPerCpu structure
        "swapgs",
        "lfence",

        // Reserve the trampoline for this entry only after GS points at the
        // kernel per-CPU record.  `bts` leaves every user register untouched;
        // a set bit means another entry already owns the scratch metadata.
        "lock bts qword ptr gs:[{percpu_syscall_active}], 0",
        "jc 7f",

        // Use GS-relative addressing instead of hardcoded slot 0
        // GS:PERCPU_USER_RSP_OFFSET points to this CPU's user_rsp_shadow field
        "mov qword ptr gs:[{percpu_user_rsp}], rsp",   // 保存用户 RSP 到 per-CPU 暂存区

        // ========================================
        // 阶段 2: 切换到临时栈（mitigation_check 校验的 10 指令入口序言）
        // ========================================
        // Load this CPU's pre-computed scratch stack top via GS
        "mov rsp, qword ptr gs:[{percpu_scratch_top}]", // 使用 per-CPU 临时栈
        "cld",                                      // 清除方向标志

        // ========================================
        // 阶段 3 & 4: 单次写入内核栈 SyscallFrame（零临时栈双拷贝）
        // ========================================
        // Save only RAX (syscall_num) into the per-CPU KPTI scratch slot while
        // switching CR3 and loading TSS RSP0; all 16 user GPRs are written ONCE
        // directly into the kernel-stack SyscallFrame below.
        "mov qword ptr gs:[{percpu_kpti_tmp}], rax",

        // KPTI: Switch to kernel CR3 before touching per-task kernel data.
        //
        // If kpti_kernel_cr3 == kpti_user_cr3 (KPTI disabled), the compare-and-skip
        // avoids the expensive `mov cr3` entirely.
        "mov rax, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "cmp rax, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "je 1f",
        "mov cr3, rax",
        "1:",

        // 获取内核栈顶（TSS RSP0）- 调用保寄存器快路径 trampoline，避免
        // 在 `syscall_entry_stub` 内引入额外分支（保持 mitigation_check 闭集）
        // 且热路径不向临时栈保存/恢复任何用户寄存器。
        "call {get_rsp0_preserve}",                 // 返回值在 rax，保留 rdi/rsi/rdx/rcx/r8-r11
        "mov rsp, rax",                             // 切换到内核栈

        // Z-1 fix + N3.5: 在内核栈上分配 64B 对齐的 FPU/XSAVE 保存区与通用寄存器帧
        // 内存布局（从高到低）：
        //   [TSS RSP0]        <- 内核栈顶（向下对齐到 64B 满足 XSAVE64/XRSTOR64）
        //   [FPU save area]   <- 832 字节（13 * 64），64B 对齐
        //   [syscall frame]   <- 128 字节（2 * 64），64B 对齐
        "and rsp, -64",                             // 保证 64B 对齐
        "sub rsp, {fpu_save_size}",                 // 832B FPU/XSAVE 保存区
        "sub rsp, {frame_size}",                    // 128B 通用寄存器帧

        // Save all 16 user registers ONCE directly into the kernel-stack SyscallFrame.
        "mov [rsp + {off_rcx}], rcx",               // 用户 RIP
        "mov [rsp + {off_rdx}], rdx",               // arg2
        "mov [rsp + {off_rbx}], rbx",               // callee-saved
        "mov [rsp + {off_rbp}], rbp",               // callee-saved
        "mov [rsp + {off_rsi}], rsi",               // arg1
        "mov [rsp + {off_rdi}], rdi",               // arg0
        "mov [rsp + {off_r8}],  r8",                // arg4
        "mov [rsp + {off_r9}],  r9",                // arg5
        "mov [rsp + {off_r10}], r10",               // arg3
        "mov [rsp + {off_r11}], r11",               // 用户 RFLAGS
        "mov [rsp + {off_r12}], r12",               // callee-saved
        "mov [rsp + {off_r13}], r13",               // callee-saved
        "mov [rsp + {off_r14}], r14",               // callee-saved
        "mov [rsp + {off_r15}], r15",               // callee-saved
        "mov rax, qword ptr gs:[{percpu_user_rsp}]",
        "mov [rsp + {off_rsp}], rax",               // 用户 RSP
        "mov qword ptr gs:[{percpu_user_rsp}], 0",  // Scrub residual user RSP from shared slot
        "mov rax, qword ptr gs:[{percpu_kpti_tmp}]",
        "mov [rsp + {off_rax}], rax",               // 系统调用号
        "mov qword ptr gs:[{percpu_kpti_tmp}], 0",  // Scrub residual syscall_num from shared slot

        // Shift live user registers directly into System V AMD64 ABI arguments for
        // `syscall_dispatcher_bridge(num, a0, a1, a2, a3, a4, a5)`.
        "mov r12, rsp",                             // r12 = 内核栈帧指针（保留用于恢复）
        "mov rcx, rdx",                             // arg2 (原 RDX) -> RCX
        "mov rdx, rsi",                             // arg1 (原 RSI) -> RDX
        "mov rsi, rdi",                             // arg0 (原 RDI) -> RSI
        "mov rdi, rax",                             // syscall_num (原 RAX) -> RDI
        "mov rax, r10",                             // tmp = arg3 (原 R10)
        "mov r10, r9",                              // arg5 (原 R9) -> R10 (stack push)
        "mov r9,  r8",                              // arg4 (原 R8) -> R9
        "mov r8,  rax",                             // arg3 (原 R10) -> R8

        // On-demand syscall FPU materialization: the kernel is built soft-float
        // (`-mmx,-sse,+soft-float`), `switch_context`/`irq` preserve live FPU across
        // preemption, and `sha_ni` preserves XMM verbatim. The 64B-aligned 832B slot
        // at `[r12 + SYSCALL_FRAME_SIZE]` remains reserved for `fork`/`clone`/`exec`/
        // `rt_sigreturn`/`setup_rt_sigframe`, which materialize/commit hardware FPU
        // on demand under `without_interrupts`.

        // 保存 syscall 帧指针供 clone/fork 使用 (via GS)
        "mov qword ptr gs:[{percpu_frame_ptr}], r12",

        // ========================================
        // 阶段 5: 调用系统调用分发器
        // ========================================
        // System V AMD64 ABI: rdi, rsi, rdx, rcx, r8, r9, [stack]
        // syscall_dispatcher(num, arg0, arg1, arg2, arg3, arg4, arg5)
        // Note: `sti` is deferred into `syscall_dispatcher_bridge_slow` so
        // ~10 ns lock-free/fault-free Tier-0 leaves avoid `sti`+`cli` round-trip.

        // Z-2 fix: 栈对齐修复
        // 当前 RSP 是 16B 对齐（frame 和 FPU 区都是 16 的倍数）
        // System V ABI: call 前 RSP 必须 16B 对齐（call 后入口 RSP+8 是 16B 对齐）
        // 需要 sub 8 + push = 16B，保持对齐
        "sub rsp, 8",                               // 对齐填充
        "push r10",                                 // arg5 (原 R9)

        "call {dispatcher}",                        // 调用分发器

        "add rsp, 16",                              // 清理栈参数 + 对齐填充

        // 清除 syscall 帧指针（syscall 处理完成）(via GS)
        "mov qword ptr gs:[{percpu_frame_ptr}], 0",

        // 正常路径跳转到公共退出
        "jmp 4f",

        // ========================================
        // 公共退出路径
        // ========================================
        "4:",

        // ========================================
        // 阶段 6: 恢复寄存器
        // ========================================
        "cli",                                      // 禁用中断

        // ========================================
        // Release the active bit.  Nested entries never reach
        // this epilogue: they use the register-only paths at labels 7/8.
        "mov qword ptr gs:[{percpu_syscall_active}], 0",  // 释放标志

        // SMP TLS: every writer in the closed set (scheduler
        // switch-in W1, arch_prctl W3, execve W4, and init_syscall_percpu)
        // unconditionally commits both `IA32_FS_BASE` and `IA32_KERNEL_GS_BASE`
        // via `stage_pending_tls_bases()` before returning or switching in.
        // Live hardware FPU already holds the task's state (or the new state
        // committed by `with_current_syscall_frame_mut` for `execve`/`rt_sigreturn`).
        // Syscall return value is already in `RAX`.

        // SYSRET 安全检查：用户 RIP/RSP 必须是规范地址且在低半区
        // 这是防御 CVE-2014-4699/CVE-2014-9322 类漏洞的关键
        "mov rdx, [r12 + {off_rcx}]",               // 用户 RIP
        "mov rbx, rdx",
        "shl rbx, 16",
        "sar rbx, 16",
        "cmp rbx, rdx",
        "jne 2f",                                   // 非规范地址，跳转到 IRETQ 回退
        "bt rdx, 47",
        "jc 2f",                                    // 高半区地址，跳转到 IRETQ 回退

        "mov rdx, [r12 + {off_rsp}]",               // 用户 RSP
        "mov rbx, rdx",
        "shl rbx, 16",
        "sar rbx, 16",
        "cmp rbx, rdx",
        "jne 2f",                                   // 非规范地址，跳转到 IRETQ 回退
        "bt rdx, 47",
        "jc 2f",                                    // 高半区地址，跳转到 IRETQ 回退

        // 地址检查通过，执行正常 SYSRET 路径
        // RAX 已经是返回值，不需要恢复
        "mov rcx, [r12 + {off_rcx}]",               // 用户 RIP
        "mov rdx, [r12 + {off_rdx}]",
        "mov rbx, [r12 + {off_rbx}]",
        "mov rbp, [r12 + {off_rbp}]",
        "mov rsi, [r12 + {off_rsi}]",
        "mov rdi, [r12 + {off_rdi}]",
        "mov r8,  [r12 + {off_r8}]",
        "mov r9,  [r12 + {off_r9}]",
        "mov r10, [r12 + {off_r10}]",

        // Mask RFLAGS to remove privileged bits before SYSRET
        // Clear RFLAGS_USER_CLEAR = IOPL(12-13), NT(14), RF(16), VM(17),
        // AC(18), VIF(19), VIP(20); mask ~0x1F7000 = 0xFFFFFFFFFFE08FFF
        // Set: IF(9) to enable interrupts in user mode
        // Note: x86-64 AND r64,imm only accepts 32-bit sign-extended immediates,
        // so we must load the mask into a register first (use r13 as scratch)
        "mov r11, [r12 + {off_r11}]",               // 用户 RFLAGS
        "movabs r13, {rflags_user_mask}",           // Load mask into scratch
        "and r11, r13",                             // Clear privileged bits
        "or  r11, {rflags_if}",                     // Ensure IF is set
        "mov r13, [r12 + {off_r13}]",
        "mov r14, [r12 + {off_r14}]",
        "mov r15, [r12 + {off_r15}]",

        // 恢复用户 RSP（必须在 r12 恢复前完成）
        "mov rsp, [r12 + {off_rsp}]",

        // 最后恢复 r12
        "mov r12, [r12 + {off_r12}]",

        // ========================================
        // 阶段 7: 返回用户态 (SYSRET 快速路径)
        // ========================================
        // KPTI: Switch back to user CR3 immediately before SYSRETQ.
        //
        // At this point RSP holds the user RSP and all user registers except RDX
        // have been restored.  We use the per-CPU kpti_tmp scratch slot to preserve
        // RDX during the CR3 switch.  GS still points to kernel per-CPU data
        // (SWAPGS happens next).
        //
        // If kpti_user_cr3 == kpti_kernel_cr3 (KPTI disabled), the compare-and-skip
        // avoids the `mov cr3` entirely.
        "mov qword ptr gs:[{percpu_kpti_tmp}], rdx",
        "mov rdx, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "cmp rdx, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 6f",
        "mov cr3, rdx",
        "6:",
        "mov rdx, qword ptr gs:[{percpu_kpti_tmp}]",
        "mov qword ptr gs:[{percpu_kpti_tmp}], 0",

        // CVE-2019-1125 SWAPGS 防护：
        // 返回用户态前执行 SWAPGS 恢复用户 GS 基址
        // LFENCE 序列化以关闭推测窗口
        "swapgs",
        "lfence",
        "sysretq",                                  // 返回用户态

        // ========================================
        // 回退路径 - 终止进程而非尝试返回
        // ========================================
        // 当检测到非规范或高半区 RIP/RSP 时，不执行 swapgs/iretq，
        // 因为使用攻击者提供的无效地址会导致 #GP 并在错误的 GS 状态下处理。
        // 相反，调用 syscall_bad_return() 终止当前进程并调度其他任务。
        "2:",
        // 设置 System V ABI 调用参数
        "mov rdi, [r12 + {off_rcx}]",               // arg0 = 用户 RIP (用于日志)
        "mov rsi, [r12 + {off_rsp}]",               // arg1 = 用户 RSP (用于日志)
        "mov r12, [r12 + {off_r12}]",               // 恢复 r12 保持 ABI 整洁
        // 对齐栈：call 后 RSP+8 应为 16B 对齐
        "sub rsp, 8",                               // 对齐填充
        "call {bad_return}",                        // syscall_bad_return() 不返回

        // ========================================
        // register-only nested-entry exits
        // ========================================
        // Label 7 handles a second user-origin entry while the active bit is
        // owned.  The hardware left RSP on the user stack, so no stack switch
        // is needed; sanitize the already-masked RFLAGS and SYSRET directly.
        "7:",
        "mov rax, {nested_err}",
        "movabs r10, {rflags_user_mask}",
        "and r11, r10",
        "or r11, {rflags_if}",
        "swapgs",
        "lfence",
        "sysretq",

        // Label 8 handles a kernel-origin SYSCALL.  SYSCALL does not create a
        // return frame, but it leaves the continuation in RCX and the caller's
        // flags in R11.  Restore those flags and jump to the continuation;
        // this preserves the kernel GS state and cannot pivot through user GS.
        "8:",
        "mov rax, {nested_err}",
        "push r11",
        "popfq",
        "jmp rcx",

        // 符号绑定
        // Use GS-relative offsets instead of hardcoded slot 0
        percpu_user_rsp = const PERCPU_USER_RSP_OFFSET,
        percpu_scratch_top = const PERCPU_SCRATCH_TOP_OFFSET,
        percpu_frame_ptr = const PERCPU_FRAME_PTR_OFFSET,
        // Offset for nested syscall detection flag
        percpu_syscall_active = const PERCPU_SYSCALL_ACTIVE_OFFSET,
        // KPTI: Per-CPU dual-CR3 offsets for entry/exit CR3 switching
        percpu_kpti_kernel_cr3 = const PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_kpti_tmp = const PERCPU_KPTI_TMP_OFFSET,
        // Error code for nested syscall rejection (-EBUSY = -16)
        nested_err = const SYSCALL_NESTED_ERROR,
        frame_size = const SYSCALL_FRAME_SIZE,
        fpu_save_size = const FPU_SAVE_AREA_SIZE,
        // RFLAGS mask to clear privileged bits
        // The named clear set; the old literal ~0x1D3000 kept NT/VM.
        rflags_user_mask = const RFLAGS_USER_MASK,
        // Ensure IF is set for user mode
        rflags_if = const 0x200u64,
        off_rax = const OFF_RAX,
        off_rcx = const OFF_RCX,
        off_rdx = const OFF_RDX,
        off_rbx = const OFF_RBX,
        off_rsp = const OFF_RSP,
        off_rbp = const OFF_RBP,
        off_rsi = const OFF_RSI,
        off_rdi = const OFF_RDI,
        off_r8 = const OFF_R8,
        off_r9 = const OFF_R9,
        off_r10 = const OFF_R10,
        off_r11 = const OFF_R11,
        off_r12 = const OFF_R12,
        off_r13 = const OFF_R13,
        off_r14 = const OFF_R14,
        off_r15 = const OFF_R15,
        get_rsp0_preserve = sym syscall_get_kernel_rsp0_preserve,
        dispatcher = sym syscall_dispatcher_bridge,
        bad_return = sym syscall_bad_return,
    );
}

// ============================================================================
// Fatal handler for invalid SYSRET targets
// ============================================================================

/// Fatal handler for invalid SYSRET targets (non-canonical or high-half RIP/RSP).
///
/// This function is called when a user-return path detects that the user's RIP or RSP
/// is non-canonical or points to kernel space. Instead of attempting IRETQ with invalid
/// addresses (which would cause #GP with corrupted GS state), we terminate the process.
///
/// # Safety
///
/// Call on the current task's private kernel stack with kernel GS and CR3 active.
/// It never returns - it either reschedules to another task or halts.
///
/// # Arguments
///
/// * `user_rip` - The invalid user RIP that triggered the fallback
/// * `user_rsp` - The invalid user RSP that triggered the fallback
#[no_mangle]
pub(crate) extern "C" fn syscall_bad_return(user_rip: u64, user_rsp: u64) -> ! {
    kprintln!(
        "syscall: SECURITY - rejecting invalid return RIP=0x{:x} RSP=0x{:x}",
        user_rip,
        user_rsp
    );

    // Terminate the current process with SIGSEGV-style exit code
    if let Some(pid) = kernel_core::process::current_pid() {
        // Exit code 128 + 11 = 139 (SIGSEGV)
        // Do NOT call cleanup_zombie() on self — it frees
        // the active CR3 page tables and kernel stack while we are still
        // executing on them. Parent will reap via waitpid.
        // Terminate the whole thread group with explicit SIGSEGV (11 / 139) so
        // accounting (`AXSIG` / `ac_exitcode`) and wait status match signal death.
        kernel_core::process::terminate_group_with_signal_and_halt(pid, 11);
    }

    // No current PID — should not happen. Force halt as fallback.
    kernel_core::scheduler_hook::force_reschedule();
    loop {
        x86_64::instructions::hlt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_msr_helpers() {
        assert_eq!(IA32_STAR, 0xC000_0081);
        assert_eq!(IA32_LSTAR, 0xC000_0082);
    }

    #[test]
    fn test_frame_layout() {
        // 验证帧大小正确
        assert_eq!(SYSCALL_FRAME_SIZE, 128);
        // 验证所有偏移量都在帧范围内
        assert!(OFF_R15 + 8 <= SYSCALL_FRAME_SIZE);
        // Z-1 fix + N3.5: 验证 FPU/XSAVE 保存区大小和 64B 对齐要求
        assert_eq!(FPU_SAVE_AREA_SIZE, kernel_core::fpu::FPU_STATE_SIZE);
        assert_eq!(FPU_SAVE_AREA_SIZE % 64, 0); // XSAVE64/XRSTOR64 需要 64B 对齐
    }

    #[test]
    fn syscall_origin_classifier_rejects_high_half_and_accepts_user_half() {
        assert!(!syscall_rcx_is_kernel_origin(0x0000_7fff_ffff_ffff));
        assert!(syscall_rcx_is_kernel_origin(0xffff_8000_0000_0000));
        // Non-canonical `0x0000_8000_0000_0000` (from Ring-3 `syscall` at
        // `0x0000_7fff_ffff_fffe`) has bit 63 == 0 so it MUST NOT take the
        // kernel-origin no-SWAPGS path; it enters SWAPGS+KPTI and dies at the
        // exit canonicality check instead.
        assert!(!syscall_rcx_is_kernel_origin(0x0000_8000_0000_0000));
    }

    #[test]
    fn hardirq_stack_percpu_layout_and_bounds() {
        assert_eq!(core::mem::size_of::<SyscallPerCpu>(), 192);
        assert_eq!(PERCPU_HARDIRQ_STACK_TOP_OFFSET, 112);
        assert_eq!(PERCPU_HARDIRQ_STACK_IN_USE_OFFSET, 120);
        assert_eq!(PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET, 128);
        assert_eq!(PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET, 136);
        assert_eq!(crate::gdt::HARDIRQ_STACK_SIZE, 8 * 4096);
        assert_eq!(crate::gdt::KPTI_ENTRY_STACK_SLOT_SIZE, 256);
        let top0 = crate::gdt::hardirq_stack_top(0);
        assert_ne!(top0, 0);
        assert_eq!(top0 & 0xF, 0);
        assert_eq!(crate::gdt::hardirq_stack_top(crate::gdt::MAX_CPUS), 0);
        let kpti_top0 = crate::gdt::kpti_user_entry_stack_top(0);
        assert_eq!(
            kpti_top0,
            kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE
                + kernel_core::KPTI_USER_ENTRY_STACK_SLOT_BYTES
        );
        assert_eq!(kpti_top0 & 0xF, 0);
        assert_eq!(
            crate::gdt::kpti_user_entry_stack_top(crate::gdt::MAX_CPUS),
            0
        );
    }

    #[test]
    fn syscall_exit_boundary_enforces_late_mandatory_desched_for_sysret_and_iretq() {
        use core::cell::Cell;

        // 1. Normal SYSRET path: late mandatory obligation arrives after the
        //    process-context scheduler's last observation, AND a second late
        //    timer IRQ fires during the rseq refresh after the first retry.
        //    Must never commit until `IF=0` AND `!mandatory_pending`.
        let irqs_enabled = Cell::new(true);
        let mandatory_pending = Cell::new(true);
        let late_irq_remaining = Cell::new(1usize);
        let resched_calls = Cell::new(0usize);

        let commit_sysret = finalize_syscall_exit_irq_off(
            || irqs_enabled.set(false),
            || irqs_enabled.set(true),
            || {
                assert!(!irqs_enabled.get(), "mandatory check must run with IF=0");
                mandatory_pending.get()
            },
            || {
                assert!(irqs_enabled.get(), "reschedule + rseq must run with IF=1");
                resched_calls.set(resched_calls.get() + 1);
                if late_irq_remaining.get() > 0 {
                    late_irq_remaining.set(late_irq_remaining.get() - 1);
                    // Simulate another timer IRQ arriving during rseq fixup.
                    mandatory_pending.set(true);
                } else {
                    mandatory_pending.set(false);
                }
            },
            || false,
            || Ok(None),
        );
        assert_eq!(commit_sysret, SyscallExitCommit::NormalOrTf);
        assert!(!irqs_enabled.get(), "SYSRET commit must return with IF=0");
        assert!(!mandatory_pending.get());
        assert_eq!(resched_calls.get(), 2);

        // 2. Syscall-specific IRETQ path: late mandatory obligation + transient
        //    lock contention on `try_take_iretq` (during which another late IRQ
        //    re-arms mandatory desched). Must keep the ptrace overlay intact
        //    across reschedule retries and only commit `PendingIretq` with IF=0
        //    and `!mandatory_pending`.
        let irqs_enabled = Cell::new(true);
        let mandatory_pending = Cell::new(true);
        let overlay = Cell::new(Some((0x401000u64, 0x202u64, 0x7000u64)));
        let iretq_contend_once = Cell::new(true);
        let iretq_resched_calls = Cell::new(0usize);

        let commit_iretq = finalize_syscall_exit_irq_off(
            || irqs_enabled.set(false),
            || irqs_enabled.set(true),
            || {
                assert!(!irqs_enabled.get(), "mandatory check must run with IF=0");
                mandatory_pending.get()
            },
            || {
                assert!(irqs_enabled.get(), "reschedule + rseq must run with IF=1");
                assert!(
                    overlay.get().is_some(),
                    "ptrace IRETQ overlay must remain intact during reschedule/rseq"
                );
                iretq_resched_calls.set(iretq_resched_calls.get() + 1);
                mandatory_pending.set(false);
            },
            || {
                assert!(
                    !irqs_enabled.get(),
                    "pending IRETQ check must run with IF=0"
                );
                overlay.get().is_some()
            },
            || {
                assert!(!irqs_enabled.get(), "try_take_iretq must run with IF=0");
                if iretq_contend_once.get() {
                    iretq_contend_once.set(false);
                    // Simulate a late timer IRQ firing during the contention retry window.
                    mandatory_pending.set(true);
                    return Err(());
                }
                Ok(overlay.take())
            },
        );
        assert_eq!(
            commit_iretq,
            SyscallExitCommit::PendingIretq {
                user_rip: 0x401000,
                user_rflags: 0x202,
                frame_ptr: 0x7000,
            }
        );
        assert!(!irqs_enabled.get(), "IRETQ commit must return with IF=0");
        assert!(!mandatory_pending.get());
        assert!(overlay.get().is_none());
        assert_eq!(iretq_resched_calls.get(), 2);
    }
}
