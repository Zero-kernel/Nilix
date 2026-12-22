//! 进程上下文切换
//!
//! 提供进程上下文的保存、恢复和切换功能

use x86_64::registers::control::{Cr0, Cr0Flags, Cr4, Cr4Flags};

/// FPU/SIMD/XSAVE 区域大小（832 字节 = 512B FXSAVE + 64B XSAVE header + 256B YMM_Hi128，64B 对齐）
const FXSAVE_SIZE: usize = kernel_core::fpu::FPU_STATE_SIZE;

/// FPU 保存区在 Context 中的偏移量
/// 原有寄存器占用 0xA0 字节，向上取 64 字节对齐得到 0xC0
const FXSAVE_OFFSET: usize = 0xC0;

/// 512 字节的 FXSAVE/FXRSTOR 区域
/// 按 64 字节对齐以兼容 XSAVE 路径
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct FxSaveArea {
    pub data: [u8; FXSAVE_SIZE],
}

impl core::fmt::Debug for FxSaveArea {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FxSaveArea")
            .field("fcw", &u16::from_le_bytes([self.data[0], self.data[1]]))
            .field("fsw", &u16::from_le_bytes([self.data[2], self.data[3]]))
            .field(
                "mxcsr",
                &u32::from_le_bytes([self.data[24], self.data[25], self.data[26], self.data[27]]),
            )
            .finish_non_exhaustive()
    }
}

impl Default for FxSaveArea {
    fn default() -> Self {
        let mut area = FxSaveArea {
            data: [0; FXSAVE_SIZE],
        };
        // 设置默认的 FCW（FPU Control Word）：双精度、所有异常屏蔽
        area.data[0] = 0x7F;
        area.data[1] = 0x03;
        // 设置默认的 MXCSR（SSE Control/Status）：所有异常屏蔽
        area.data[24] = 0x80;
        area.data[25] = 0x1F;
        area
    }
}

/// 进程上下文结构
///
/// 保存进程执行时的CPU寄存器状态，包括通用寄存器和 FPU/SIMD 状态
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct Context {
    // 通用寄存器 (偏移 0x00 - 0x7F)
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,

    // 指令指针和标志寄存器 (偏移 0x80 - 0x8F)
    pub rip: u64,
    pub rflags: u64,

    // 段寄存器 (偏移 0x90 - 0x9F)
    pub cs: u64,
    pub ss: u64,

    // 填充以对齐 FxSaveArea 到 64 字节边界 (偏移 0xA0 - 0xBF)
    _padding: [u64; 4],

    /// FPU/SIMD 保存区 (偏移 0xC0)
    /// 用于 FXSAVE/FXRSTOR 指令
    pub fx: FxSaveArea,
}

impl Context {
    /// 创建一个新的空上下文
    pub const fn new() -> Self {
        Context {
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            rbp: 0,
            rsp: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rip: 0,
            rflags: 0x202, // IF (中断使能) 位设置
            cs: 0x08,      // 内核代码段
            ss: 0x10,      // 内核数据段
            _padding: [0; 4],
            fx: FxSaveArea {
                data: [0; FXSAVE_SIZE],
            },
        }
    }

    /// 为新进程初始化上下文
    ///
    /// # Arguments
    ///
    /// * `entry_point` - 进程入口点地址
    /// * `stack_top` - 栈顶地址
    pub fn init_for_process(entry_point: u64, stack_top: u64) -> Self {
        let mut ctx = Self::new();
        ctx.rip = entry_point;
        ctx.rsp = stack_top;
        ctx.rbp = stack_top;
        ctx.rflags = 0x202; // IF位使能
        ctx.fx = FxSaveArea::default(); // 使用默认的 FPU 状态
        ctx
    }

    /// 为用户态进程初始化上下文
    ///
    /// 设置正确的用户态段选择子：
    /// - CS = 0x23 (user_code selector with RPL=3)
    /// - SS = 0x1B (user_data selector with RPL=3)
    pub fn init_for_user_process(entry_point: u64, stack_top: u64) -> Self {
        let mut ctx = Self::new();
        ctx.rip = entry_point;
        ctx.rsp = stack_top;
        ctx.rbp = stack_top;
        ctx.rflags = 0x202; // IF位使能
        ctx.cs = 0x23; // 用户代码段 (GDT索引4, RPL=3): 0x20 | 3
        ctx.ss = 0x1B; // 用户数据段 (GDT索引3, RPL=3): 0x18 | 3
        ctx.fx = FxSaveArea::default(); // 使用默认的 FPU 状态
        ctx
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate that a context has kernel-mode segments.
///
/// This function should be called before switch_context to prevent
/// a critical privilege escalation vulnerability where user-mode code
/// could be executed at Ring 0 privilege level.
///
/// # Returns
///
/// `true` if the context has kernel-mode segments (cs/ss RPL=0),
/// `false` if it has user-mode segments.
///
/// # Safety
///
/// The ctx pointer must be valid and point to a properly initialized Context.
#[inline]
pub unsafe fn validate_kernel_context(ctx: *const Context) -> bool {
    let cs = (*ctx).cs;
    let ss = (*ctx).ss;
    // Check Ring Privilege Level (RPL) - bits 0-1 of segment selector
    // RPL=0 means kernel mode, RPL=3 means user mode
    (cs & 0x3) == 0 && (ss & 0x3) == 0
}

/// Assert that a context has kernel-mode segments.
///
/// Panics if the context has user-mode segments, preventing privilege escalation.
/// This should be called before switch_context in debug builds or when
/// extra validation is desired.
///
/// # Safety
///
/// The ctx pointer must be valid and point to a properly initialized Context.
#[inline]
pub unsafe fn assert_kernel_context(ctx: *const Context) {
    let cs = (*ctx).cs;
    let ss = (*ctx).ss;
    let cs_rpl = cs & 0x3;
    let ss_rpl = ss & 0x3;

    if cs_rpl != 0 || ss_rpl != 0 {
        panic!(
            "R65-16 SECURITY: Attempted to switch to non-kernel context! \
             cs={:#x} (RPL={}), ss={:#x} (RPL={}). \
             Use enter_usermode for user-mode transitions.",
            cs, cs_rpl, ss, ss_rpl
        );
    }
}

/// 保存当前上下文并切换到新上下文
///
/// # R65-16 Security Note
///
/// This function must ONLY be called with kernel-mode contexts (cs/ss RPL=0).
/// Calling with user-mode contexts would be a critical privilege escalation
/// vulnerability. Use `assert_kernel_context` or `validate_kernel_context`
/// before calling in debug builds or sensitive code paths.
///
/// For user-mode transitions, use the enter_usermode path with proper IRETQ.
///
/// # Z-5 fix: rdi/rsi 按 SysV AMD64 caller-saved 处理
///
/// 按 SysV AMD64 约定，内核线程的 rdi/rsi 视为 caller-saved，
/// 切换后不保证保留，默认被清零以避免误用函数参数指针。
/// 用户态进程使用 save_context/enter_usermode 路径，不受影响。
///
/// # Safety
///
/// 此函数直接操作CPU寄存器，必须确保：
/// - old_ctx 和 new_ctx 指向有效的Context结构
/// - 调用者了解上下文切换的影响
/// - FPU 已通过 init_fpu() 初始化
/// - 目标上下文必须是内核上下文（cs/ss RPL=0）- 使用 validate_kernel_context 验证
#[unsafe(naked)]
pub unsafe extern "C" fn switch_context(_old_ctx: *mut Context, _new_ctx: *const Context) {
    core::arch::naked_asm!(
        // Save RFLAGS and disable interrupts FIRST to keep the switch atomic.
        "pushfq",
        "pop qword ptr [rdi + 0x88]",  // Save RFLAGS to old_ctx before cli
        "cli",                          // Disable interrupts during context switch

        // Lazy FPU: Removed FXSAVE64 - FPU state saved on-demand by #NM handler

        // 先保存 rcx/rdx（在覆盖前使用 rdi 作为基址）
        "mov [rdi + 0x10], rcx",   // 保存rcx
        "mov [rdi + 0x18], rdx",   // 保存rdx

        // Z-5 fix: 将 rdi/rsi 移至 rdx/rcx 作为上下文指针
        // 入口 rdi/rsi 是函数参数（old_ctx/new_ctx），按 SysV 属于 caller-saved
        "mov rdx, rdi",            // rdx = old_ctx 指针
        "mov rcx, rsi",            // rcx = new_ctx 指针

        // 保存当前上下文到 old_ctx (rdx)
        "mov [rdx + 0x00], rax",   // 保存rax
        "mov [rdx + 0x08], rbx",   // 保存rbx
        // Z-5 fix: rdi/rsi 按 caller-saved 处理，不跨调度保留，设为 0
        "xor rax, rax",
        "mov [rdx + 0x20], rax",   // rsi = 0 (caller-saved)
        "mov [rdx + 0x28], rax",   // rdi = 0 (caller-saved)
        "mov [rdx + 0x30], rbp",   // 保存rbp
        // Save rsp with AS-IF-RETURNED semantics
        // (entry rsp + 8, i.e. the return-address slot CONSUMED). The restore
        // half ends `push ctx.rip; ...; ret`, which consumes only the pushed
        // copy and leaves rsp == ctx.rsp — so ctx.rsp must be the POST-return
        // rsp the compiled continuation at ctx.rip expects. Saving the raw
        // entry rsp resumed every task 8 bytes low; any continuation that
        // reaches an rsp-arithmetic (frame-pointer-less) epilogue then pops
        // every callee-saved slot shifted by one and `ret`s into the saved-rbp
        // slot (observed: parent of the first Ring-3 fork resumed through
        // reschedule_now's closure and jumped to rbp==1). rax is 0 here
        // (zeroed above for the rsi/rdi Z-5 save) — free as scratch.
        "lea rax, [rsp + 8]",
        "mov [rdx + 0x38], rax",   // 保存rsp（已消费返回地址槽）
        "mov [rdx + 0x40], r8",    // 保存r8
        "mov [rdx + 0x48], r9",    // 保存r9
        "mov [rdx + 0x50], r10",   // 保存r10
        "mov [rdx + 0x58], r11",   // 保存r11
        "mov [rdx + 0x60], r12",   // 保存r12
        "mov [rdx + 0x68], r13",   // 保存r13
        "mov [rdx + 0x70], r14",   // 保存r14
        "mov [rdx + 0x78], r15",   // 保存r15

        // 保存rip (返回地址在栈顶)
        "mov rax, [rsp]",
        "mov [rdx + 0x80], rax",

        // RFLAGS already saved at function entry (before cli)
        // No need to save again here

        // 保存段寄存器
        // Zero rax FIRST. `mov ax, cs` writes only the low 16
        // bits, so without this the saved cs/ss inherit whatever was in the
        // upper 48 bits (the return address, or the ud2 guard's shifted value)
        // — i.e. `(garbage & !0xffff) | 0x08`. Every current consumer masks
        // with &3, but a future `== 0x08` comparison would silently fail. One
        // zeroing covers both stores (cs leaves rax = 0x8, then ax<-ss).
        "xor eax, eax",
        "mov ax, cs",
        "mov [rdx + 0x90], rax",
        "mov ax, ss",
        "mov [rdx + 0x98], rax",

        // DIAG/HARDEN: a kernel save MUST record a canonical-high rip
        // ([rsp] = return address into kernel text). A non-canonical-high value
        // means the stack top held data, not a return address — resuming such a
        // context jumps to garbage (observed: parent resumed at rip=0x1 during
        // the first Ring-3 fork). Trap AT THE SAVE so the QEMU int log captures
        // the corrupting call site, instead of crashing at the later restore.
        "mov rax, [rdx + 0x80]",
        "shr rax, 47",
        "cmp rax, 0x1ffff",
        "je 2f",
        "ud2",
        "2:",

        // Clear per-CPU syscall_active and frame_ptr on switch-out.
        // If the outgoing task was preempted inside a syscall, its syscall_active
        // flag (set via lock cmpxchg in syscall_entry_stub) would leak to the next
        // task scheduled on this CPU, causing spurious -EBUSY rejections.
        // frame_ptr is similarly stale after a switch and must not be dereferenced
        // by the incoming task.
        "mov qword ptr gs:[{percpu_syscall_active}], 0",
        "mov qword ptr gs:[{percpu_frame_ptr}], 0",

        // Lazy FPU: Set CR0.TS to trigger #NM on first FPU/SIMD use
        // This defers FXSAVE/FXRSTOR until actually needed, saving overhead
        // when processes don't use FPU between context switches
        "mov rax, cr0",
        "test rax, {cr0_ts}",
        "jnz 8f",
        "or rax, {cr0_ts}",
        "mov cr0, rax",
        "8:",

        // Zero DR0-DR3, DR6, DR7 whenever `dr_dirty != 0`
        // (initialized to 1 at boot, cleared after boot scrub, re-armed on every `#DB`).
        // Skipping redundant `mov dr*, 0` when hardware DRs are provably zero avoids
        // six KVM `EXIT_REASON_DR_ACCESS` VM-exits per context switch.
        "cmp qword ptr gs:[{percpu_dr_dirty}], 0",
        "je 9f",
        "xor eax, eax",
        "mov dr7, rax",
        "mov dr0, rax",
        "mov dr1, rax",
        "mov dr2, rax",
        "mov dr3, rax",
        "mov dr6, rax",
        "mov qword ptr gs:[{percpu_dr_dirty}], 0",
        "9:",

        // 加载新上下文从 new_ctx (rcx)
        "mov rax, [rcx + 0x00]",   // 恢复rax
        "mov rbx, [rcx + 0x08]",   // 恢复rbx
        "mov rdx, [rcx + 0x18]",   // 恢复rdx
        "mov rbp, [rcx + 0x30]",   // 恢复rbp
        "mov rsp, [rcx + 0x38]",   // 恢复rsp
        "mov r8,  [rcx + 0x40]",   // 恢复r8
        "mov r9,  [rcx + 0x48]",   // 恢复r9
        "mov r10, [rcx + 0x50]",   // 恢复r10
        "mov r11, [rcx + 0x58]",   // 恢复r11
        "mov r12, [rcx + 0x60]",   // 恢复r12
        "mov r13, [rcx + 0x68]",   // 恢复r13
        "mov r14, [rcx + 0x70]",   // 恢复r14
        "mov r15, [rcx + 0x78]",   // 恢复r15

        // 恢复rip (跳转地址)
        "push qword ptr [rcx + 0x80]",

        // Z-5 fix: 恢复 rdi/rsi（caller-saved，内核线程为 0）
        // 在 popfq 之前恢复这些寄存器，避免 IF=1 时的中断窗口
        "mov rdi, [rcx + 0x28]",   // 恢复rdi (内核线程: 0)
        "mov rsi, [rcx + 0x20]",   // 恢复rsi (内核线程: 0)

        // 将 RFLAGS 压栈（在恢复 rcx 之前）
        "push qword ptr [rcx + 0x88]",

        // 最后恢复 rcx（必须最后，因为 rcx 是基址）
        "mov rcx, [rcx + 0x10]",

        // 恢复 rflags 紧接着 ret，最小化 IF=1 后的中断窗口
        "popfq",

        // 返回到新进程
        "ret",
        cr0_ts = const 0x8u64,  // CR0.TS (Task Switched) bit
        // Import GS-relative offsets from syscall.rs (single source of truth)
        // instead of duplicating magic numbers. If SyscallPerCpu is reordered, the
        // compile-time assertions in syscall.rs will catch the mismatch at build time.
        percpu_frame_ptr = const crate::syscall::PERCPU_FRAME_PTR_OFFSET,
        percpu_syscall_active = const crate::syscall::PERCPU_SYSCALL_ACTIVE_OFFSET,
        percpu_dr_dirty = const crate::syscall::PERCPU_DR_DIRTY_OFFSET,
    )
}

/// Unified outgoing-save + user-entry primitive (replaces the unsound
/// `save_context(old) + enter_usermode(new)` pairing the scheduler used on its
/// `next_is_user` branch).
///
/// ## Why the old pairing was a CRITICAL privilege escalation
///
/// The deleted `save_context` saved GPRs/rbp/rsp/cs/ss/FXSAVE but OMITTED rip(0x80)
/// and rflags(0x88), and stamped cs=0x08 (it ran in kernel mode). When the scheduler
/// switched OUT a task `O` via `save_context(O); enter_usermode(new)` (taken whenever
/// the INCOMING task was fresh, cs=0x23), `O.context.rip` was left at its CREATION
/// user-entry while `O.context.cs` became 0x08. On `O`'s NEXT resume the scheduler saw
/// cs=0x08 → routed through `switch_context`, which does `push O.rip; ret` with NO
/// privilege transition → `O`'s user `.text` executed at CPL0 (sandbox escape). The
/// reproducer was `clone(); sched_yield()`.
///
/// ## The fix
///
/// `switch_to_user` captures the outgoing context with the SAME mechanism that drives
/// its resume: a save-half that is BYTE-IDENTICAL to `switch_context`'s save-half
/// (records the REAL kernel return rip via `[rsp]`, rflags via `pushfq`, truthful
/// cs=0x08/ss=0x10, clears per-CPU syscall_active+frame_ptr = R102-3/R172-05 parity,
/// sets CR0.TS, zeroes the debug registers). Because the save-half is byte-identical
/// to `switch_context`'s, the saved context is a matched pair with `switch_context`'s
/// restore — when `O` is later reselected it resumes at the post-`switch_to_user`
/// kernel continuation and unwinds out of `reschedule_now` exactly like any
/// kernel-saved task, so `assert_kernel_context` stays a SOUND witness on the
/// `switch_context` branch.
///
/// It does NOT fxsave the outgoing FPU: the scheduler already fxsave'd the outgoing
/// owner's FPU into its PCB and cleared per-CPU ownership before calling here (same
/// lazy-FPU contract `switch_context` relies on). The enter-half is byte-identical to
/// `enter_usermode` (validate rip/rsp, sanitize rflags, fxrstor the NEW ctx, build the
/// IRETQ frame with FORCED user cs/ss, KPTI user-CR3 swap, SWAPGS, IRETQ).
///
/// SMP NOTE: this primitive is sound on its own CPU only in conjunction with the
/// `on_cpu` claim-guard, which keeps the outgoing task unselectable by any
/// CPU until the save-half above has completed (see `Process::on_cpu` and the
/// scheduler `finish_pending_prev` deferred clear). Without that guard a remote CPU
/// could steal the outgoing task mid-save and resume a torn context.
///
/// # Safety
///
/// - `old_ctx`/`new_ctx` must point to valid `Context`s.
/// - `new_ctx.rip`/`.rsp` must be valid user addresses (canonical, bit 47 == 0); the
///   enter-half checks the final post-switch snapshot before loading user CR3.
/// - Must be called with the incoming address space already active and TSS RSP0 set
///   (the scheduler does both before calling), interrupts disabled by the caller.
/// - When `post_switch_tail` is `Some`, `next_kstack_top` must be the non-zero,
///   mapped, unused top of the incoming task's private kernel stack.
#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text")]
pub unsafe extern "C" fn switch_to_user(
    _old_ctx: *mut Context,
    _new_ctx: *const Context,
    _next_kstack_top: u64,
    _post_switch_tail: Option<extern "C" fn(*const Context) -> *const Context>,
) {
    core::arch::naked_asm!(
        // ================= SAVE-HALF (byte-identical semantics to switch_context) =================
        // rdi = old_ctx, rsi = new_ctx, rdx = next_kstack_top, rcx = post_switch_tail on entry.
        // Preserve rsi, rdx, and rcx across the save-half so the post-switch tail
        // can switch onto `next_kstack_top` and invoke `post_switch_tail()` after
        // `old_ctx` is completely saved.
        "pushfq",
        "pop qword ptr [rdi + 0x88]",  // save RFLAGS to old_ctx before cli
        "cli",
        "mov [rdi + 0x00], rax",
        "mov [rdi + 0x08], rbx",
        "mov [rdi + 0x10], rcx",
        "mov [rdi + 0x18], rdx",
        "xor eax, eax",
        "mov [rdi + 0x20], rax",       // rsi = 0 (caller-saved)
        "mov [rdi + 0x28], rax",       // rdi = 0 (caller-saved)
        "mov [rdi + 0x30], rbp",
        // as-if-returned rsp — see the matching
        // comment in switch_context's save-half.
        "lea rax, [rsp + 8]",
        "mov [rdi + 0x38], rax",
        "mov [rdi + 0x40], r8",
        "mov [rdi + 0x48], r9",
        "mov [rdi + 0x50], r10",
        "mov [rdi + 0x58], r11",
        "mov [rdi + 0x60], r12",
        "mov [rdi + 0x68], r13",
        "mov [rdi + 0x70], r14",
        "mov [rdi + 0x78], r15",
        // REAL kernel return rip = the instruction after `call switch_to_user`.
        "mov rax, [rsp]",
        "mov [rdi + 0x80], rax",
        // Truthful kernel segments (this runs in Ring 0).
        // Zero rax first — see the matching comment in
        // switch_context's save-half.
        "xor eax, eax",
        "mov ax, cs",
        "mov [rdi + 0x90], rax",
        "mov ax, ss",
        "mov [rdi + 0x98], rax",
        // DIAG/HARDEN: same saved-rip canonicality trap as switch_context
        // (see comment there) — the outgoing kernel context must resume at a
        // canonical-high kernel address.
        "mov rax, [rdi + 0x80]",
        "shr rax, 47",
        "cmp rax, 0x1ffff",
        "je 6f",
        "ud2",
        "6:",
        // Clear per-CPU syscall_active + frame_ptr on switch-out.
        "mov qword ptr gs:[{percpu_syscall_active}], 0",
        "mov qword ptr gs:[{percpu_frame_ptr}], 0",
        // Lazy-FPU: arm #NM for the incoming task (skip CR0 write if TS already set).
        // Unlike `enter_usermode` (boot-only, CR0.TS=0), `switch_to_user` leaves
        // CR0.TS=1 armed so FPU/SSE state is restored lazily on first Ring-3 use
        // without triggering a spurious Ring-0 #NM trap with IF=0.
        "mov rax, cr0",
        "test rax, {cr0_ts}",
        "jnz 8f",
        "or rax, {cr0_ts}",
        "mov cr0, rax",
        "8:",
        // Zero all debug registers when `dr_dirty != 0` (R158-12/R159-11 parity).
        "cmp qword ptr gs:[{percpu_dr_dirty}], 0",
        "je 9f",
        "xor eax, eax",
        "mov dr7, rax",
        "mov dr0, rax",
        "mov dr1, rax",
        "mov dr2, rax",
        "mov dr3, rax",
        "mov dr6, rax",
        "mov qword ptr gs:[{percpu_dr_dirty}], 0",
        "9:",

        // ================= POST-SWITCH TAIL (Linux schedule_tail model) =================
        // `old_ctx` is now completely saved. Switch onto `next`'s private kernel
        // stack (`rdx`) before invoking `post_switch_tail` (`rcx`) so the outgoing
        // task's kernel stack is off-CPU before its `on_cpu` gate clears and its
        // blocked reaper/parent is woken immediately (instead of stalling until the
        // new Ring-3 child's next syscall or timer tick).
        "mov r12, rsi",                // callee-saved: preserve new_ctx across call
        "test rdx, rdx",
        "jz 7f",
        "mov rsp, rdx",
        "and rsp, -16",
        "xor ebp, ebp",
        "test rcx, rcx",
        "jz 7f",
        "mov rdi, r12",
        // Inline retpoline call to `post_switch_tail` (rcx) so this hand-written
        // stub emits zero unmitigated indirect `call` instructions.
        "call 71f",
        "jmp 73f",
        "71:",
        "call 72f",
        "70:",
        "pause",
        "lfence",
        "jmp 70b",
        "72:",
        "mov qword ptr [rsp], rcx",
        "ret",
        "73:",
        "mov r12, rax",
        "7:",

        // ================= ENTER-HALF =================
        // Point rdi at new_ctx for the enter-half (which dereferences [rdi + ...]).
        "mov rdi, r12",
        // Validate user RIP canonical + low-half.
        "mov rax, [rdi + 0x80]",
        "mov rcx, rax",
        "shl rcx, 16",
        "sar rcx, 16",
        "cmp rcx, rax",
        "jne 3f",
        "bt rax, 47",
        "jc 3f",
        // Validate user RSP canonical + low-half.
        "mov rcx, [rdi + 0x38]",
        "mov rbx, rcx",
        "shl rbx, 16",
        "sar rbx, 16",
        "cmp rbx, rcx",
        "jne 3f",
        "bt rcx, 47",
        "jc 3f",
        // Sanitize RFLAGS (clear IOPL/NT/RF/VM/AC/VIF/VIP, force IF) -> stash in r15.
        "mov rax, [rdi + 0x88]",
        "and rax, {rflags_user_mask}",
        "or  rax, {rflags_if}",
        "mov r15, rax",
        "cli",
        // Restore general registers (RSP via IRETQ frame).
        "mov rax, [rdi + 0x00]",
        "mov rbx, [rdi + 0x08]",
        "mov rcx, [rdi + 0x10]",
        "mov rdx, [rdi + 0x18]",
        "mov rsi, [rdi + 0x20]",
        "mov rbp, [rdi + 0x30]",
        "mov r8,  [rdi + 0x40]",
        "mov r9,  [rdi + 0x48]",
        "mov r10, [rdi + 0x50]",
        "mov r11, [rdi + 0x58]",
        "mov r12, [rdi + 0x60]",
        "mov r13, [rdi + 0x68]",
        "mov r14, [rdi + 0x70]",
        // Build IRETQ frame (low->high: RIP, CS, RFLAGS, RSP, SS) via the
        // direct-map alias of this address space's private KPTI entry-stack slot
        // (when KPTI is active), then pivot RSP to the user-CR3 VA alias after
        // loading `kpti_user_cr3`. Forced user selectors.
        "cmp qword ptr gs:[{percpu_kpti_entry_kern_top}], 0",
        "je 40f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "40:",
        "push {user_ss}",
        "push qword ptr [rdi + 0x38]",
        "push r15",
        "push {user_cs}",
        "push qword ptr [rdi + 0x80]",
        // Restore r15 (real ctx value) then rdi last.
        "mov r15, [rdi + 0x78]",
        "mov rdi, [rdi + 0x28]",
        "cli",
        // KPTI: switch to user CR3 before IRETQ (GS still kernel; use kpti_tmp scratch).
        "mov qword ptr gs:[{percpu_kpti_tmp}], rdx",
        "mov rdx, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "test rdx, rdx",
        "jz 4f",
        "cmp rdx, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 4f",
        "mov cr3, rdx",
        "4:",
        "mov rdx, qword ptr gs:[{percpu_kpti_tmp}]",
        "mov qword ptr gs:[{percpu_kpti_tmp}], 0",
        "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
        "je 41f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
        "sub rsp, 40",
        "41:",
        "swapgs",
        "iretq",
        "3:",
        // RDI still points to the final context, including any ptrace edits.
        "mov rsi, [rdi + 0x38]",
        "mov rdi, [rdi + 0x80]",
        "and rsp, -16",
        "cld",
        "call {bad_return}",

        bad_return = sym crate::syscall::syscall_bad_return,

        cr0_ts = const 0x8u64,
        rflags_if = const RFLAGS_IF,
        rflags_user_mask = const RFLAGS_USER_MASK,
        percpu_frame_ptr = const crate::syscall::PERCPU_FRAME_PTR_OFFSET,
        percpu_syscall_active = const crate::syscall::PERCPU_SYSCALL_ACTIVE_OFFSET,
        percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_kpti_tmp = const crate::syscall::PERCPU_KPTI_TMP_OFFSET,
        percpu_dr_dirty = const crate::syscall::PERCPU_DR_DIRTY_OFFSET,
        percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
        user_cs = const USER_CODE_SELECTOR,
        user_ss = const USER_DATA_SELECTOR,
    )
}

/// 初始化 BSP FPU/SIMD/XSAVE 支持
///
/// 必须在使用 FXSAVE/XSAVE/FXRSTOR/XRSTOR 之前调用一次。
/// 设置 CR0 和 CR4 中的相关位以启用 SSE/FPU，并在硬件支持时启用 CR4.OSXSAVE + XCR0
/// （x87 | SSE | AVX，覆盖 AVX/AVX2 与 glibc IFUNC）；不支持 XSAVE 时透明回退 FXSAVE。
pub fn init_fpu() {
    unsafe {
        // CR0: 关闭 EM（协处理器仿真），开启 MP（监控协处理器），清除 TS（任务切换）
        let mut cr0 = Cr0::read();
        cr0.remove(Cr0Flags::EMULATE_COPROCESSOR);
        cr0.remove(Cr0Flags::TASK_SWITCHED); // 清除 TS 防止 #NM
        cr0.insert(Cr0Flags::MONITOR_COPROCESSOR);
        Cr0::write(cr0);

        // CR4: 启用 OSFXSR（允许 FXSAVE/FXRSTOR）和 OSXMMEXCPT（SSE 异常处理）
        let mut cr4 = Cr4::read();
        cr4.insert(Cr4Flags::OSFXSR);
        cr4.insert(Cr4Flags::OSXMMEXCPT_ENABLE);
        Cr4::write(cr4);

        #[cfg(not(test))]
        {
            let cpuid1 = core::arch::x86_64::__cpuid(1);
            let cpuid1_ecx = cpuid1.ecx;
            let cpuid1_edx = cpuid1.edx as u64;

            let mut active_xcr0: u64 = 0;
            let mut active_xsaveopt = false;

            if (cpuid1_ecx & (1 << 26)) != 0 {
                // Probe CPUID.0DH subleaves 0 and 1 before enabling OSXSAVE.
                let leaf0d_0 = core::arch::x86_64::__cpuid_count(0x0D, 0);
                let leaf0d_1 = core::arch::x86_64::__cpuid_count(0x0D, 1);

                // Candidate XCR0 bounded to x87 | SSE | AVX (max 832 bytes).
                let (candidate_xcr0, has_xsaveopt) = kernel_core::fpu::select_xsave_config(
                    cpuid1_ecx,
                    leaf0d_0.eax,
                    // Pre-XSETBV check: pass theoretical size for candidate_xcr0;
                    // we re-verify hardware-reported EBX immediately after XSETBV below.
                    if (cpuid1_ecx & (1 << 28)) != 0 && (leaf0d_0.eax & 0x4) != 0 {
                        832
                    } else {
                        576
                    },
                    leaf0d_1.eax,
                );

                if candidate_xcr0 != 0 {
                    cr4.insert(Cr4Flags::OSXSAVE);
                    Cr4::write(cr4);
                    // Program XCR0 = candidate_xcr0 via XSETBV (ECX=0).
                    core::arch::asm!(
                        "xsetbv",
                        in("ecx") 0u32,
                        in("eax") candidate_xcr0 as u32,
                        in("edx") (candidate_xcr0 >> 32) as u32,
                        options(nomem, nostack)
                    );
                    // Re-read CPUID.0DH:EBX (exact save area size for active XCR0).
                    let verify = core::arch::x86_64::__cpuid_count(0x0D, 0);
                    let (verified_xcr0, verified_opt) = kernel_core::fpu::select_xsave_config(
                        cpuid1_ecx,
                        leaf0d_0.eax,
                        verify.ebx,
                        leaf0d_1.eax,
                    );
                    if verified_xcr0 == candidate_xcr0 {
                        active_xcr0 = verified_xcr0;
                        active_xsaveopt = verified_opt;
                    } else {
                        // Hardware reported an unexpectedly large save area (>832B):
                        // revert XCR0 to x87|SSE or disable OSXSAVE and fall back to FXSAVE.
                        core::arch::asm!(
                            "xsetbv",
                            in("ecx") 0u32,
                            in("eax") 1u32,
                            in("edx") 0u32,
                            options(nomem, nostack)
                        );
                        cr4.remove(Cr4Flags::OSXSAVE);
                        Cr4::write(cr4);
                    }
                }
            }

            kernel_core::fpu::publish_xsave_caps(active_xcr0, active_xsaveopt, cpuid1_edx);
        }
    }
}

/// Initialize FPU/SIMD/XSAVE state on an Application Processor (AP).
///
/// Must be called in `ap_rust_entry()` before enabling interrupts so every AP
/// programs its per-CPU `CR4.OSXSAVE` and `XCR0` to match the BSP.
pub fn init_fpu_for_ap() {
    unsafe {
        let mut cr0 = Cr0::read();
        cr0.remove(Cr0Flags::EMULATE_COPROCESSOR);
        cr0.remove(Cr0Flags::TASK_SWITCHED);
        cr0.insert(Cr0Flags::MONITOR_COPROCESSOR);
        Cr0::write(cr0);

        let mut cr4 = Cr4::read();
        cr4.insert(Cr4Flags::OSFXSR);
        cr4.insert(Cr4Flags::OSXMMEXCPT_ENABLE);
        let xcr0 = kernel_core::fpu::xcr0_mask();
        if xcr0 != 0 {
            cr4.insert(Cr4Flags::OSXSAVE);
            Cr4::write(cr4);
            #[cfg(not(test))]
            core::arch::asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") xcr0 as u32,
                in("edx") (xcr0 >> 32) as u32,
                options(nomem, nostack)
            );
        } else {
            Cr4::write(cr4);
        }
    }
}

// ============================================================================
// 用户态入口
// ============================================================================

/// 用户态段选择子
pub const USER_CODE_SELECTOR: u64 = 0x23; // GDT index 4 with RPL=3
pub const USER_DATA_SELECTOR: u64 = 0x1B; // GDT index 3 with RPL=3

/// RFLAGS 安全掩码常量
const RFLAGS_IF: u64 = 1 << 9; // 中断使能位

/// 用户态 RFLAGS 安全掩码
/// The IRET paths share the SYSRET clear set
/// (IOPL/NT/RF/VM/AC/VIF/VIP); this mask used to omit VM, VIF, VIP and AC.
const RFLAGS_USER_MASK: u64 = crate::syscall::RFLAGS_USER_MASK;

/// 进入用户态（首次）
///
/// 使用 IRETQ 从内核态（Ring 0）切换到用户态（Ring 3）。
/// 这是进程首次进入用户态的唯一方式，因为 SYSRET 只能用于从 SYSCALL 返回。
///
/// ## IRETQ 栈帧布局
///
/// IRETQ 期望栈上有以下数据（从低地址到高地址）：
/// - RIP    (8 bytes) - 用户态入口点
/// - CS     (8 bytes) - 用户代码段选择子
/// - RFLAGS (8 bytes) - 用户态标志寄存器
/// - RSP    (8 bytes) - 用户态栈指针
/// - SS     (8 bytes) - 用户数据段选择子
///
/// ## 安全注意事项
///
/// 1. 此函数不会返回 - 它跳转到用户态代码
/// 2. 在调用前必须设置好 TSS 的 RSP0 以便系统调用返回
/// 3. 中断必须在 IRETQ 后由 RFLAGS.IF 控制
/// 4. RIP/RSP 必须是规范地址且在用户空间（bit 47 == 0）
/// 5. RFLAGS 中的特权位（IOPL/NT/RF）会被清除
/// 6. 段选择子强制使用用户态值，忽略上下文中的值
///
/// # Arguments
///
/// * `ctx` - 包含用户态入口点和栈信息的上下文
///
/// # Safety
///
/// - ctx 必须指向有效的 Context 结构
/// - ctx.rip 必须是有效的用户态代码地址（规范且 bit 47 == 0）
/// - ctx.rsp 必须是有效的用户态栈地址（规范且 bit 47 == 0）
/// - 调用前必须设置 TSS RSP0
#[unsafe(naked)]
#[cfg_attr(target_os = "none", link_section = ".kpti.text.enter_usermode")]
pub unsafe extern "C" fn enter_usermode(ctx: *const Context) -> ! {
    core::arch::naked_asm!(
        // Clear the per-CPU syscall_active + frame_ptr on EVERY user
        // entry through this primitive (R102-3 parity with switch_context:291-292).
        // enter_usermode is the sole no-old-context user-entry primitive (jump_to_usermode
        // first-entry); switch_to_user covers the scheduler switch-out path with the same
        // two clears in its save-half. Without this, a task that blocks mid-syscall (or a
        // fork/clone child first-run) could leak syscall_active=1 to the next user task on
        // this CPU -> spurious -EBUSY nested-syscall rejection -> self-perpetuating CPU
        // wedge. Immediate stores; clobber no register, so RDI (the live ctx ptr the
        // prologue dereferences) is preserved. Runs PRE-SWAPGS (SWAPGS is far below at the
        // IRETQ tail), so gs:[..] resolves to KERNEL per-CPU data (the correct slot).
        "mov qword ptr gs:[{percpu_syscall_active}], 0",
        "mov qword ptr gs:[{percpu_frame_ptr}], 0",
        // ========================================
        // Y-6 安全修复：规范地址验证
        // ========================================
        // 验证 RIP 是规范地址且在用户空间 (bit 47 == 0)
        "mov rax, [rdi + 0x80]",      // 加载用户 RIP
        "mov rcx, rax",
        "shl rcx, 16",
        "sar rcx, 16",
        "cmp rcx, rax",
        "jne 3f",                      // 非规范地址，终止当前任务
        "bt rax, 47",
        "jc 3f",                       // 内核空间地址，终止当前任务

        // 验证 RSP 是规范地址且在用户空间 (bit 47 == 0)
        "mov rcx, [rdi + 0x38]",      // 加载用户 RSP
        "mov rbx, rcx",
        "shl rbx, 16",
        "sar rbx, 16",
        "cmp rbx, rcx",
        "jne 3f",                      // 非规范地址，终止当前任务
        "bt rcx, 47",
        "jc 3f",                       // 内核空间地址，终止当前任务

        // ========================================
        // Y-6 安全修复：RFLAGS 清理
        // ========================================
        // 清除 IOPL/NT/RF/VM/AC/VIF/VIP 等特权位，确保 IF 置位
        "mov rax, [rdi + 0x88]",      // 加载用户 RFLAGS
        "and rax, {rflags_user_mask}", // 清除特权位
        "or  rax, {rflags_if}",        // 确保中断使能
        "mov r15, rax",                // 暂存到 r15

        // Disable interrupts before FPU restore — an interrupt
        // between fxrstor64 and IRETQ could clobber the restored FPU state.
        // IRETQ pops RFLAGS (with IF=1) to re-enable on usermode entry.
        "cli",

        // Zero all debug registers before entering usermode when
        // `dr_dirty != 0`, matching `switch_context`/`switch_to_user`.
        "cmp qword ptr gs:[{percpu_dr_dirty}], 0",
        "je 9f",
        "push rdi",
        "xor eax, eax",
        "mov dr7, rax",
        "mov dr0, rax",
        "mov dr1, rax",
        "mov dr2, rax",
        "mov dr3, rax",
        "mov dr6, rax",
        "mov qword ptr gs:[{percpu_dr_dirty}], 0",
        "pop rdi",
        "9:",

        // Restore extended XSAVE state when enabled, else legacy FXRSTOR64.
        "mov eax, dword ptr [rip + {xcr0_sym}]",
        "test eax, eax",
        "jz 10f",
        "xor edx, edx",
        "xrstor64 [rdi + {fxoff}]",
        "jmp 11f",
        "10:",
        "fxrstor64 [rdi + {fxoff}]",
        "11:",

        // 恢复通用寄存器（除了 RSP，它由 IRETQ 恢复）
        "mov rax, [rdi + 0x00]",
        "mov rbx, [rdi + 0x08]",
        "mov rcx, [rdi + 0x10]",
        "mov rdx, [rdi + 0x18]",
        "mov rsi, [rdi + 0x20]",
        // rdi 最后恢复
        "mov rbp, [rdi + 0x30]",
        "mov r8,  [rdi + 0x40]",
        "mov r9,  [rdi + 0x48]",
        "mov r10, [rdi + 0x50]",
        "mov r11, [rdi + 0x58]",
        "mov r12, [rdi + 0x60]",
        "mov r13, [rdi + 0x68]",
        "mov r14, [rdi + 0x70]",
        // r15 稍后恢复（当前保存着清理后的 RFLAGS）

        // ========================================
        // 构建 IRETQ 栈帧
        // ========================================
        // 注意：IRETQ 期望从低地址到高地址依次为 RIP, CS, RFLAGS, RSP, SS
        // 我们需要先 push SS，最后 push RIP
        // Y-6 安全修复：强制使用用户态段选择子，不信任上下文值

        // KPTI: build the IRETQ frame via the direct-map alias of this address
        // space's private KPTI entry-stack slot with interrupts disabled.
        "cli",
        "cmp qword ptr gs:[{percpu_kpti_entry_kern_top}], 0",
        "je 40f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_kern_top}]",
        "40:",
        // SS (强制用户数据段)
        "push {user_ss}",
        // RSP (用户栈)
        "push qword ptr [rdi + 0x38]",
        // RFLAGS (已清理，从 r15 获取)
        "push r15",
        // CS (强制用户代码段)
        "push {user_cs}",
        // RIP (入口点)
        "push qword ptr [rdi + 0x80]",

        // 恢复 r15（原上下文值）
        "mov r15, [rdi + 0x78]",

        // 最后恢复 rdi
        "mov rdi, [rdi + 0x28]",

        // 执行 SWAPGS 恢复用户态 GS 基址后再 IRETQ
        // 调度器将用户 GS 写入 IA32_KERNEL_GS_BASE，SWAPGS 将其
        // 交换到 IA32_GS_BASE 供用户态使用，同时恢复内核 per-CPU 指针
        // CLI 确保 SWAPGS 与 IRETQ 之间不会被中断（否则中断处理器
        // 会看到用户态 GS 导致 per-CPU 数据访问错误）
        "cli",

        // Switch to user CR3 before returning to Ring 3 (KPTI).
        //
        // When KPTI dual page tables are active, kpti_user_cr3 != kpti_kernel_cr3.
        // We must load the user CR3 before IRETQ to ensure Ring 3 code runs with
        // the restricted user page table (no kernel mappings).
        //
        // GS still points to kernel per-CPU data at this point (SWAPGS hasn't
        // happened yet), so we can safely access the GS-relative CR3 fields.
        // Use the kpti_tmp scratch slot to avoid clobbering RDI (already restored).
        "mov qword ptr gs:[{percpu_kpti_tmp}], rdx",
        "mov rdx, qword ptr gs:[{percpu_kpti_user_cr3}]",
        "test rdx, rdx",
        "jz 4f",                       // Skip if zero (no KPTI)
        "cmp rdx, qword ptr gs:[{percpu_kpti_kernel_cr3}]",
        "je 4f",                       // Skip if same (KPTI not active for this process)
        "mov cr3, rdx",
        "4:",
        "mov rdx, qword ptr gs:[{percpu_kpti_tmp}]",
        "mov qword ptr gs:[{percpu_kpti_tmp}], 0",
        "cmp qword ptr gs:[{percpu_kpti_entry_user_top}], 0",
        "je 41f",
        "mov rsp, qword ptr gs:[{percpu_kpti_entry_user_top}]",
        "sub rsp, 40",
        "41:",

        "swapgs",
        // 执行 IRETQ 进入用户态（IRETQ 会从栈帧恢复 RFLAGS.IF）
        "iretq",

        // ========================================
        // Reject bad user state while the kernel root and GS are live.
        "3:",
        // RDI still points to the final context, including any ptrace edits.
        "mov rsi, [rdi + 0x38]",
        "mov rdi, [rdi + 0x80]",
        "and rsp, -16",
        "cld",
        "call {bad_return}",

        bad_return = sym crate::syscall::syscall_bad_return,

        fxoff = const FXSAVE_OFFSET,
        xcr0_sym = sym kernel_core::fpu::NILIX_FPU_XCR0_LO,
        rflags_if = const RFLAGS_IF,
        rflags_user_mask = const RFLAGS_USER_MASK,
        // Bindings for the prologue syscall_active/frame_ptr clears.
        percpu_frame_ptr = const crate::syscall::PERCPU_FRAME_PTR_OFFSET,
        percpu_syscall_active = const crate::syscall::PERCPU_SYSCALL_ACTIVE_OFFSET,
        percpu_kpti_kernel_cr3 = const crate::syscall::PERCPU_KPTI_KERNEL_CR3_OFFSET,
        percpu_kpti_user_cr3 = const crate::syscall::PERCPU_KPTI_USER_CR3_OFFSET,
        percpu_kpti_tmp = const crate::syscall::PERCPU_KPTI_TMP_OFFSET,
        percpu_dr_dirty = const crate::syscall::PERCPU_DR_DIRTY_OFFSET,
        percpu_kpti_entry_user_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_USER_TOP_OFFSET,
        percpu_kpti_entry_kern_top = const crate::syscall::PERCPU_KPTI_ENTRY_STACK_KERN_TOP_OFFSET,
        user_cs = const USER_CODE_SELECTOR,
        user_ss = const USER_DATA_SELECTOR,
    );
}

/// 使用指定的入口点和栈进入用户态
///
/// 这是一个更简便的接口，直接指定入口点和栈地址。
///
/// # Arguments
///
/// * `entry_point` - 用户态代码入口地址
/// * `user_stack` - 用户态栈顶地址
///
/// # Safety
///
/// - entry_point 必须是有效的用户态代码地址
/// - user_stack 必须是有效的用户态栈地址（向下增长）
/// - 调用前必须设置 TSS RSP0
pub unsafe fn jump_to_usermode(entry_point: u64, user_stack: u64) -> ! {
    let ctx = Context::init_for_user_process(entry_point, user_stack);
    enter_usermode(&ctx)
}
