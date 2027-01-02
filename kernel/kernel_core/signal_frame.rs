//! M0 item 5 (sub-slice 1a) — Linux x86-64 `rt_sigframe` builder + SROP-defended
//! sigreturn-context validator. **Pure logic**: no user-memory access, no PCB/lock
//! touch — every function operates on plain values / kernel buffers so the layout
//! math and the SROP validators are unit-testable (the self-tests at the bottom
//! drive them directly, the way `user_stack.rs` self-tests drive `compute_layout`).
//!
//! Design hierarchy: **Safety > Efficiency > Speed.**
//!
//! # Frame shape (low → high addresses, fully contiguous)
//!
//! The frame is built top-down from `(interrupted_rsp - 128)` (the 128-byte SysV red
//! zone is skipped so a leaf handler's red-zone use does not clobber the frame):
//!
//! ```text
//!   frame_base + 0    : pretcode (8)   = SA_RESTORER VA (the handler returns here)
//!   frame_base + 8    : ucontext (304) = uc_flags/uc_link/uc_stack + sigcontext + uc_sigmask
//!   frame_base + 312  : siginfo  (128) = si_signo/si_errno/si_code(SI_USER) + zero
//!   frame_base + 440  : fpstate  (512) = FXSAVE image (16-aligned)
//!   frame_base + 952  : end
//! ```
//!
//! `frame_base % 16 == 8` (handler entry RSP, as-if just after a `CALL`); the fully
//! contiguous layout makes `fpstate` a FIXED offset (`+432`) from `uc` so
//! `rt_sigreturn` re-derives it from RSP **without trusting** the user `fpstate`
//! pointer (an SROP info-leak gate).

use crate::syscall::SyscallError;

// ── Component sizes (bytes) ──
const PRETCODE_SIZE: u64 = 8;
/// ucontext = uc_flags(8) + uc_link(8) + uc_stack(24) + sigcontext(256) + uc_sigmask(8).
const UC_SIZE: u64 = 304;
const SIGINFO_SIZE: u64 = 128;
/// Unified 832-byte FPU/XSAVE area (512B FXSAVE + 64B XSAVE header + 256B AVX YMM_Hi128).
pub const FXSAVE_SIZE: usize = 832;
const _: () = assert!(FXSAVE_SIZE == crate::fpu::FPU_STATE_SIZE);
/// Total frame size (pretcode + ucontext + siginfo + fpstate).
const FRAME_SIZE: u64 = PRETCODE_SIZE + UC_SIZE + SIGINFO_SIZE + FXSAVE_SIZE as u64; // 1272

/// D1RES-R1: byte size of the caller-provided in-place staging buffer for
/// `assemble_sigframe`. Derived from `FRAME_SIZE` (single source of truth — no
/// duplicated `952`) so a layout-constant change cannot desynchronize the buffer.
pub const SIGFRAME_SIZE: usize = FRAME_SIZE as usize;

/// 64-byte-aligned staging buffer whose `bytes[OFF_FPSTATE..]` slice is
/// guaranteed 64-byte aligned (`8 + 440 == 448 == 7 * 64`) so `xsave64` can
/// write hardware FPU/AVX state directly into the sigframe with zero
/// intermediate 832-byte copies and zero redundant full-frame zeroing.
#[repr(C, align(64))]
pub struct AlignedSigframe {
    _pad: [u8; 8],
    pub bytes: [u8; SIGFRAME_SIZE],
}

const _: () = assert!((8 + OFF_FPSTATE as usize) % 64 == 0);

impl AlignedSigframe {
    #[inline]
    pub fn uninit() -> core::mem::MaybeUninit<Self> {
        core::mem::MaybeUninit::uninit()
    }

    /// Raw 64-byte-aligned pointer to the 832-byte `fpstate` slot inside an
    /// uninitialized `AlignedSigframe`.
    #[inline]
    pub fn fpstate_ptr_uninit(slot: &mut core::mem::MaybeUninit<Self>) -> *mut u8 {
        unsafe {
            let bytes_ptr = core::ptr::addr_of_mut!((*slot.as_mut_ptr()).bytes) as *mut u8;
            bytes_ptr.add(OFF_FPSTATE as usize)
        }
    }
}

// ── Offsets from `frame_base` ──
const OFF_PRETCODE: u64 = 0;
const OFF_UC: u64 = 8;
const OFF_UC_FLAGS: u64 = OFF_UC; // +0
const OFF_UC_STACK_SP: u64 = OFF_UC + 16; // ss_sp within uc_stack
const OFF_UC_STACK_FLAGS: u64 = OFF_UC + 24; // ss_flags within uc_stack (SS_DISABLE)
const OFF_UC_STACK_SIZE: u64 = OFF_UC + 32; // ss_size within uc_stack
/// Offset from `ucontext` (`rt_sigreturn` user RSP) to the 24-byte `uc_stack`.
pub const SIGRETURN_UC_STACK_FROM_UC: u64 = OFF_UC_STACK_SP - OFF_UC; // 16
/// Size of `ucontext.uc_stack` (`stack_t`: `ss_sp` + `ss_flags` + pad + `ss_size`).
pub const UC_STACK_SIZE: usize = 24;
/// sigcontext (uc_mcontext) starts 40 bytes into the ucontext.
const OFF_MCONTEXT: u64 = OFF_UC + 40; // 48
/// uc_sigmask (8-byte kernel sigset_t) sits immediately after the 256-byte sigcontext.
const OFF_UC_SIGMASK: u64 = OFF_MCONTEXT + 256; // 304 (OFF_UC + 296)
/// Offset from `ucontext` (`rt_sigreturn` user RSP) to the 8-byte `uc_sigmask`.
pub const SIGRETURN_SIGMASK_FROM_UC: u64 = OFF_UC_SIGMASK - OFF_UC; // 296
const OFF_SIGINFO: u64 = OFF_UC + UC_SIZE; // 312
const OFF_FPSTATE: u64 = OFF_SIGINFO + SIGINFO_SIZE; // 440

// ── sigcontext greg offsets (absolute from frame_base = OFF_MCONTEXT + field) ──
// Linux x86-64 `struct sigcontext` field order.
const MC_R8: u64 = OFF_MCONTEXT;
const MC_R9: u64 = OFF_MCONTEXT + 8;
const MC_R10: u64 = OFF_MCONTEXT + 16;
const MC_R11: u64 = OFF_MCONTEXT + 24;
const MC_R12: u64 = OFF_MCONTEXT + 32;
const MC_R13: u64 = OFF_MCONTEXT + 40;
const MC_R14: u64 = OFF_MCONTEXT + 48;
const MC_R15: u64 = OFF_MCONTEXT + 56;
const MC_RDI: u64 = OFF_MCONTEXT + 64;
const MC_RSI: u64 = OFF_MCONTEXT + 72;
const MC_RBP: u64 = OFF_MCONTEXT + 80;
const MC_RBX: u64 = OFF_MCONTEXT + 88;
const MC_RDX: u64 = OFF_MCONTEXT + 96;
const MC_RAX: u64 = OFF_MCONTEXT + 104;
const MC_RCX: u64 = OFF_MCONTEXT + 112;
const MC_RSP: u64 = OFF_MCONTEXT + 120;
const MC_RIP: u64 = OFF_MCONTEXT + 128;
const MC_EFLAGS: u64 = OFF_MCONTEXT + 136;
const MC_ERR: u64 = OFF_MCONTEXT + 152;
const MC_TRAPNO: u64 = OFF_MCONTEXT + 160;
const MC_OLDMASK: u64 = OFF_MCONTEXT + 168;
const MC_CR2: u64 = OFF_MCONTEXT + 176;
const MC_FPSTATE_PTR: u64 = OFF_MCONTEXT + 184;
// reserved1[8] follows at +192..+256; left zero.

// ── siginfo field offsets (from frame_base) ──
const SI_SIGNO: u64 = OFF_SIGINFO; // +0
const SI_ERRNO: u64 = OFF_SIGINFO + 4;
const SI_CODE: u64 = OFF_SIGINFO + 8;
const SI_PID: u64 = OFF_SIGINFO + 16;
const SI_UID: u64 = OFF_SIGINFO + 20;
const SI_VALUE: u64 = OFF_SIGINFO + 24;
/// SI_USER — default `si_code` for user `kill()`/`raise()` signals.
const SI_USER: u32 = 0;

/// The red zone skipped below the interrupted RSP (SysV AMD64 §3.2.2).
const RED_ZONE: u64 = 128;

/// The RFLAGS bits no user context carries back to
/// Ring 3: IOPL(12-13), NT(14), RF(16), VM(17), AC(18), VIF(19), VIP(20). The
/// literal this replaces (`~0x1D3000`) cleared AC but kept NT and VM, contrary
/// to its own comment. Must equal `arch::syscall::RFLAGS_USER_CLEAR`, which the
/// kernel crate asserts (this crate does not depend on `arch`).
pub const RFLAGS_USER_CLEAR: u64 =
    (0b11 << 12) | (1 << 14) | (1 << 16) | (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20);

/// RFLAGS sanitize mask: the SYSRET path's clear set (`RFLAGS_USER_CLEAR`),
/// ADDITIONALLY clearing TF (0x100) and DF (0x400). The SYSRET mask keeps DF/TF; a
/// freshly-entered SysV handler requires DF=0, and TF must never be force-set into
/// a handler. IF (0x200) is always forced on.
const RFLAGS_SANITIZE_AND: u64 = !RFLAGS_USER_CLEAR & !0x100 & !0x400;
const RFLAGS_IF: u64 = 0x200;
/// Flags that are never valid at the first instruction of a SysV signal handler.
pub const HANDLER_ENTRY_FORBIDDEN_RFLAGS: u64 = (1u64 << 8) | (1u64 << 10); // TF | DF

/// The architectural FXSAVE MXCSR mask fallback if `CPUID`/the live mask reports 0
/// (Intel SDM: the default usable MXCSR mask is `0x0000_FFBF`). Masking the user
/// MXCSR with the real mask is what guarantees the exit-path `fxrstor64` cannot #GP
/// on reserved MXCSR bits.
pub const MXCSR_DEFAULT_MASK: u32 = 0x0000_FFBF;
/// Byte offset of MXCSR within the 512-byte FXSAVE area.
const FXSAVE_MXCSR_OFF: usize = 24;

/// The POD snapshot of the interrupted user register state (read from the kernel-stack
/// `SyscallFrame` by the caller). `rax` is the FINAL syscall result that the
/// interrupted context must resume with (see the EINTR/short-count contract).
#[derive(Clone, Copy, Default)]
pub struct SavedUserContext {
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
    /// Interrupted user RIP (the syscall return address, `frame.rcx`).
    pub rip: u64,
    /// Interrupted user RFLAGS (`frame.r11`).
    pub rflags: u64,
}

/// Where the assembled frame must be copied, plus the redirected handler-entry
/// register values the caller writes into the live `SyscallFrame`.
#[derive(Debug, Clone, Copy)]
pub struct SigframeLayout {
    /// Handler-entry RSP (= `frame_base`, points at the pretcode; `% 16 == 8`).
    pub frame_base: u64,
    /// VA of the `ucontext` (handler arg3; also where `rt_sigreturn` finds RSP).
    pub uc_va: u64,
    /// VA of the `siginfo` (handler arg2).
    pub siginfo_va: u64,
    /// VA of the 512-byte FXSAVE image (a FIXED `uc_va + 432`).
    pub fpstate_va: u64,
    /// Total frame byte length (always `FRAME_SIZE`).
    pub len: usize,
}

/// Provenance of the interrupted user stack.
///
/// A numeric floor alone cannot distinguish the growable architectural main
/// stack from an ordinary writable mmap. That distinction is load-bearing:
/// only the main stack participates in `MmState::stack_floor_committed` and
/// demand growth; mmap-backed thread stacks must stay within their existing
/// VMA and must never mutate main-stack accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigframeStack {
    Main {
        floor: u64,
        ceiling: u64,
    },
    Mmap {
        floor: u64,
        ceiling: u64,
    },
    /// Explicit `sigaltstack(2)` range `[floor, ceiling)`. Backed by any
    /// writable user memory (mmap, brk heap, `.bss`, or main stack); page-table
    /// writability is enforced by faultable `copy_to_user`.
    AltStack {
        floor: u64,
        ceiling: u64,
        on_main_stack: bool,
    },
    Unlocatable,
}

impl SigframeStack {
    /// Lowest address at which the sigframe may be placed. An unlocatable
    /// stack fails closed by using RSP itself, which necessarily rejects the
    /// lower frame placement.
    #[inline]
    pub const fn layout_floor(self, rsp: u64) -> u64 {
        match self {
            Self::Main { floor, .. } | Self::Mmap { floor, .. } | Self::AltStack { floor, .. } => {
                floor
            }
            Self::Unlocatable => rsp,
        }
    }

    /// Upper bound of the stack region containing the sigframe (used to detect
    /// when `siglongjmp` / `longjmp` unwinds RSP past an abandoned frame).
    #[inline]
    pub const fn layout_ceiling(self, rsp: u64) -> u64 {
        match self {
            Self::Main { ceiling, .. }
            | Self::Mmap { ceiling, .. }
            | Self::AltStack { ceiling, .. } => ceiling,
            Self::Unlocatable => rsp,
        }
    }

    /// Whether this frame may require main-stack demand growth. Mmap-backed
    /// stacks are already bounded by a committed writable VMA and must never
    /// consult or update the main stack's committed-floor watermark.
    #[inline]
    pub const fn needs_main_stack_backing(self, frame_base: u64, eager_floor: u64) -> bool {
        match self {
            Self::Main { .. } => frame_base < eager_floor,
            Self::AltStack { on_main_stack, .. } => on_main_stack && frame_base < eager_floor,
            Self::Mmap { .. } | Self::Unlocatable => false,
        }
    }
}

/// Inline capacity for tracked live signal-handler frames per task once a task
/// installs or delivers a signal handler. Stored out-of-line in a lazily
/// allocated `SignalFrameStateBox` so tasks that never handle signals add zero
/// heap charge and zero PCB size growth (`size_of::<SignalFrameTracker>() == 16`).
pub const SIGNAL_FRAME_TRACKER_CAP: usize = 16;

/// Bounds for one delivered signal handler frame, enabling accurate retirement
/// of frames abandoned by `siglongjmp()` / `longjmp()` while keeping active
/// handlers (including handlers that adjust their mask via `rt_sigprocmask`
/// before `rt_sigreturn`) intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignalFrameRecord {
    /// Exclusive top of the delivered signal frame (`frame_base + SIGFRAME_SIZE`).
    /// While inside the handler (`rsp <= frame_base`) or its `rt_sigreturn`
    /// trampoline (`rsp == frame_base + 8`), `rsp < frame_end`. Once unwound
    /// past this frame on the same stack, `rsp >= frame_end`.
    pub frame_end: u64,
    /// Lower bound of the stack carrying this frame.
    pub stack_floor: u64,
    /// Upper bound of the stack carrying this frame.
    pub stack_ceiling: u64,
    /// When delivery switched onto an alternate signal stack from another stack,
    /// records `interrupted_rsp` (`caller_ceiling != 0`) so jumping off the
    /// altstack back onto the interrupted stack also retires this frame.
    pub caller_rsp: u64,
    /// Upper bound of the caller stack (`0` when same-stack delivery).
    pub caller_ceiling: u64,
}

impl SignalFrameRecord {
    pub const EMPTY: Self = Self {
        frame_end: 0,
        stack_floor: 0,
        stack_ceiling: 0,
        caller_rsp: 0,
        caller_ceiling: 0,
    };

    #[inline]
    pub const fn new(
        frame_base: u64,
        stack_floor: u64,
        stack_ceiling: u64,
        switched_from: Option<(u64, u64)>,
    ) -> Self {
        let (caller_rsp, caller_ceiling) = match switched_from {
            Some((rsp, ceil)) => (rsp, ceil),
            None => (0, 0),
        };
        Self {
            frame_end: frame_base.saturating_add(SIGFRAME_SIZE as u64),
            stack_floor,
            stack_ceiling,
            caller_rsp,
            caller_ceiling,
        }
    }

    /// Returns `true` iff `user_rsp` proves execution has unwound past this
    /// signal frame (e.g. via `siglongjmp`), without false positives on live
    /// handlers, `rt_sigreturn` trampolines, or unrelated stacks.
    #[inline]
    pub const fn is_unwound_by(&self, user_rsp: u64) -> bool {
        if user_rsp >= self.frame_end && user_rsp <= self.stack_ceiling {
            return true;
        }
        if self.caller_ceiling != 0 {
            let on_frame_stack = user_rsp >= self.stack_floor && user_rsp <= self.stack_ceiling;
            if !on_frame_stack && user_rsp >= self.caller_rsp && user_rsp <= self.caller_ceiling {
                return true;
            }
        }
        false
    }
}

/// Heap-backed signal-frame stack owned lazily by `SignalFrameTracker`.
#[derive(Debug)]
pub struct SignalFrameState {
    frames: [SignalFrameRecord; SIGNAL_FRAME_TRACKER_CAP],
    overflow_depth: u32,
    len: u8,
    _heap_charge: mm::HeapCharge,
}

/// Owned heap handle for [`SignalFrameState`] (automatically refunds its
/// `CoreProcess` heap charge when dropped outside PCB locks).
pub type SignalFrameStateBox = alloc::boxed::Box<SignalFrameState>;

/// Fallibly allocate a [`SignalFrameStateBox`] in process context (strictly
/// outside spinlocks and IRQ handlers).
pub fn try_alloc_signal_frame_state() -> Option<SignalFrameStateBox> {
    let bytes = mm::allocation_charge_bytes(
        core::mem::size_of::<SignalFrameState>(),
        core::mem::align_of::<SignalFrameState>(),
    )
    .ok()?;
    let reservation = mm::try_reserve_heap(mm::HeapClass::CoreProcess, bytes).ok()?;
    let charge = reservation.commit().ok()?;
    alloc::boxed::Box::try_new(SignalFrameState {
        frames: [SignalFrameRecord::EMPTY; SIGNAL_FRAME_TRACKER_CAP],
        overflow_depth: 0,
        len: 0,
        _heap_charge: charge,
    })
    .ok()
}

/// Compact per-task signal-handler frame tracker (16 bytes inline in `Process`).
///
/// - Tasks that never install or deliver a signal handler keep `state = None`
///   and `inline_depth = 0` (zero heap allocation, zero PCB size growth).
/// - Once `state` is lazily allocated in process context (`rt_sigaction` or
///   signal delivery), up to `SIGNAL_FRAME_TRACKER_CAP` (16) live frames are
///   tracked with stack bounds so `siglongjmp()` unwinds retire abandoned
///   frames (including recovery after exceeding capacity).
/// - If an IRQ-return delivery fires before `state` is allocated (or under
///   extreme OOM), `inline_depth` still tracks nesting with zero allocation.
#[derive(Debug)]
pub struct SignalFrameTracker {
    state: Option<SignalFrameStateBox>,
    inline_depth: u32,
}

const _: () = assert!(core::mem::size_of::<SignalFrameTracker>() <= 16);

impl SignalFrameTracker {
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: None,
            inline_depth: 0,
        }
    }

    /// Copy only live frames for a child returning on the calling stack.
    /// A fresh stack has no matching user frames. The empty/inline case
    /// needs no allocation, even when the parent preallocated a handler slot.
    pub(crate) fn try_clone(parent: &crate::process::ProcessArc, child_stack: u64) -> Option<Self> {
        if child_stack != 0 {
            return Some(Self::new());
        }
        let mut child = Self::new();
        loop {
            let proc = parent.lock();
            let src = &proc.signal_frames;
            child.inline_depth = src.inline_depth;
            let Some(state) = src
                .state
                .as_deref()
                .filter(|s| s.len != 0 || s.overflow_depth != 0)
            else {
                return Some(child);
            };
            if let Some(dst) = child.state.as_deref_mut() {
                let len = state.len as usize;
                dst.frames[..len].copy_from_slice(&state.frames[..len]);
                dst.len = state.len;
                dst.overflow_depth = state.overflow_depth;
                return Some(child);
            }
            // No borrowed PCB state survives the admission/allocation. Take
            // the complete snapshot together under the second guard.
            drop(proc);
            child.state = Some(try_alloc_signal_frame_state()?);
        }
    }

    #[inline]
    pub fn has_heap_state(&self) -> bool {
        self.state.is_some()
    }

    /// Attach a lazily allocated [`SignalFrameStateBox`]. If an existing state
    /// is already present, returns the unused allocation so the caller can drop
    /// it outside locks.
    #[inline]
    pub fn install_heap_state(
        &mut self,
        mut boxed: SignalFrameStateBox,
    ) -> Option<SignalFrameStateBox> {
        if self.state.is_some() {
            return Some(boxed);
        }
        if self.inline_depth > 0 {
            boxed.overflow_depth = boxed.overflow_depth.saturating_add(self.inline_depth);
            self.inline_depth = 0;
        }
        self.state = Some(boxed);
        None
    }

    /// Attach a lazily allocated [`SignalFrameStateBox`] immediately after an
    /// IRQ-context delivery pushed the outermost frame inline (`inline_depth == 1`).
    /// Promotes that frame's bounds into `frames[0]` so a subsequent `siglongjmp()`
    /// out of an IRQ-delivered handler (e.g. in a forked child with inherited
    /// dispositions) can retire it back to `depth == 0`.
    #[inline]
    pub fn install_heap_state_with_inline_record(
        &mut self,
        mut boxed: SignalFrameStateBox,
        inline_rec: SignalFrameRecord,
    ) -> Option<SignalFrameStateBox> {
        if self.state.is_some() {
            return Some(boxed);
        }
        if self.inline_depth == 1 {
            boxed.frames[0] = inline_rec;
            boxed.len = 1;
            boxed.overflow_depth = 0;
            self.inline_depth = 0;
        } else if self.inline_depth > 1 {
            boxed.overflow_depth = boxed.overflow_depth.saturating_add(self.inline_depth);
            self.inline_depth = 0;
        }
        self.state = Some(boxed);
        None
    }

    /// Reset all active frame counts and detach any heap-backed state so the
    /// caller can drop it outside PCB locks (used by `execve` and PCB parking).
    #[inline]
    pub fn take_heap_state_and_clear(&mut self) -> Option<SignalFrameStateBox> {
        self.inline_depth = 0;
        self.state.take()
    }

    #[inline]
    pub fn depth(&self) -> u32 {
        match self.state.as_deref() {
            Some(s) => (s.len as u32)
                .saturating_add(s.overflow_depth)
                .saturating_add(self.inline_depth),
            None => self.inline_depth,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.depth() == 0
    }

    /// Return `(stack_floor, stack_ceiling)` if `rsp` currently lies inside an
    /// active (non-unwound) tracked signal frame's stack range.
    ///
    /// Preserves nested signal delivery on `.bss` or heap alternate signal
    /// stacks after `SS_AUTODISARM` (or a replacement `sigaltstack(2)`) clears
    /// `Process::sigaltstack` while the outer handler is still running on it.
    #[inline]
    pub fn active_stack_bounds_for_rsp(&self, rsp: u64) -> Option<(u64, u64)> {
        let s = self.state.as_deref()?;
        for i in (0..s.len as usize).rev() {
            let rec = s.frames[i];
            if rec.stack_floor < rec.stack_ceiling
                && rsp > rec.stack_floor
                && rsp <= rec.stack_ceiling
                && !rec.is_unwound_by(rsp)
            {
                return Some((rec.stack_floor, rec.stack_ceiling));
            }
        }
        None
    }

    #[inline]
    pub fn clear(&mut self) {
        self.inline_depth = 0;
        if let Some(s) = self.state.as_deref_mut() {
            s.len = 0;
            s.overflow_depth = 0;
        }
    }

    /// Retire any top frames that `user_rsp` has already unwound past (e.g.
    /// abandoned by `siglongjmp()`). When `overflow_depth > 0` and `user_rsp`
    /// proves unwinding past the deepest recorded frame, every overflow frame
    /// nested inside it was necessarily unwound too, so overflow is cleared
    /// and retirement continues through the recorded frames.
    #[inline]
    pub fn retire_unwound(&mut self, user_rsp: u64) -> u32 {
        let Some(s) = self.state.as_deref_mut() else {
            return 0;
        };
        if s.len == 0 {
            return 0;
        }
        let mut retired = 0u32;
        if s.overflow_depth > 0 {
            let last_stored = s.frames[(s.len - 1) as usize];
            if !last_stored.is_unwound_by(user_rsp) {
                return 0;
            }
            retired = retired.saturating_add(s.overflow_depth);
            s.overflow_depth = 0;
        }
        while s.len > 0 {
            let top = s.frames[(s.len - 1) as usize];
            if top.is_unwound_by(user_rsp) {
                s.len -= 1;
                retired = retired.saturating_add(1);
            } else {
                break;
            }
        }
        retired
    }

    /// Retire frames unwound at `interrupted_rsp`, then push a newly delivered
    /// signal frame (zero allocation; falls back to `inline_depth` if no heap
    /// state has been attached yet). Nested frames delivered on the same
    /// alternate stack inherit the outer frame's `switched_from` link so a
    /// `siglongjmp()` directly out of a nested altstack handler retires both.
    ///
    /// Returns `(depth_before_push, depth_after_push)` after any implicit
    /// `retire_unwound()` so probe XOL step stacks can unwind abandoned frames.
    pub fn push(&mut self, interrupted_rsp: u64, mut rec: SignalFrameRecord) -> (u32, u32) {
        self.retire_unwound(interrupted_rsp);
        let depth_before = self.depth();
        let Some(s) = self.state.as_deref_mut() else {
            self.inline_depth = self.inline_depth.saturating_add(1);
            return (depth_before, self.inline_depth);
        };
        if rec.caller_ceiling == 0 && s.overflow_depth == 0 && s.len > 0 {
            let prev = s.frames[(s.len - 1) as usize];
            if prev.stack_floor == rec.stack_floor
                && prev.stack_ceiling == rec.stack_ceiling
                && prev.caller_ceiling != 0
            {
                rec.caller_rsp = prev.caller_rsp;
                rec.caller_ceiling = prev.caller_ceiling;
            }
        }
        if s.overflow_depth == 0 && (s.len as usize) < SIGNAL_FRAME_TRACKER_CAP {
            s.frames[s.len as usize] = rec;
            s.len += 1;
        } else {
            s.overflow_depth = s.overflow_depth.saturating_add(1);
        }
        (depth_before, self.depth())
    }

    /// Pop the active top frame on `rt_sigreturn`. Returns `false` if no frame
    /// is active (SROP defense).
    #[inline]
    pub fn pop_on_sigreturn(&mut self) -> bool {
        if let Some(s) = self.state.as_deref_mut() {
            if s.overflow_depth > 0 {
                s.overflow_depth -= 1;
                return true;
            }
            if s.len > 0 {
                s.len -= 1;
                return true;
            }
        }
        if self.inline_depth > 0 {
            self.inline_depth -= 1;
            true
        } else {
            false
        }
    }
}

impl Default for SignalFrameTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// `rt_sigreturn` re-derives the fpstate VA from the user RSP at a FIXED offset,
/// NEVER trusting the in-frame `fpstate` pointer (SROP info-leak gate). At
/// `rt_sigreturn`, RSP == `uc_va`, and the contiguous layout puts fpstate at
/// `uc_va + (OFF_FPSTATE - OFF_UC)`.
pub const SIGRETURN_FPSTATE_FROM_UC: u64 = OFF_FPSTATE - OFF_UC; // 432
/// `rt_sigreturn` reads the sigcontext at `uc_va + (OFF_MCONTEXT - OFF_UC)`.
pub const SIGRETURN_MCONTEXT_FROM_UC: u64 = OFF_MCONTEXT - OFF_UC; // 40

/// Compute the frame placement (addresses only — pure, no user-memory access).
///
/// `interrupted_rsp` is the user RSP at the syscall return; `stack_floor` is the
/// lowest VA permitted by the classified stack. For the main stack this is the
/// architectural usable floor (lazy pages are backed before usercopy); for an
/// mmap stack it is the VMA base. Returns `E2BIG` if the frame crosses that floor.
pub fn compute_sigframe_layout(
    interrupted_rsp: u64,
    stack_floor: u64,
) -> Result<SigframeLayout, SyscallError> {
    compute_sigframe_layout_with_redzone(interrupted_rsp, stack_floor, true)
}

/// Compute the sigframe layout with optional red-zone skipping.
///
/// Switching onto a fresh alternate signal stack (`SA_ONSTACK`) passes
/// `skip_red_zone = false` so `MINSIGSTKSZ` (2048 B) is not needlessly reduced
/// by 128 bytes above the top of the alternate stack.
pub fn compute_sigframe_layout_with_redzone(
    target_rsp: u64,
    stack_floor: u64,
    skip_red_zone: bool,
) -> Result<SigframeLayout, SyscallError> {
    let top = if skip_red_zone {
        target_rsp
            .checked_sub(RED_ZONE)
            .ok_or(SyscallError::EFAULT)?
    } else {
        target_rsp
    };
    // Place the frame so frame_base ≡ 8 (mod 64):
    //   - frame_base % 16 == 8 (SysV AMD64 handler entry RSP)
    //   - (frame_base + OFF_FPSTATE) == (8 + 440) = 448 ≡ 0 (mod 64) for XRSTOR64!
    let candidate = top.checked_sub(FRAME_SIZE).ok_or(SyscallError::E2BIG)?;
    let frame_base = (candidate.checked_sub(8).ok_or(SyscallError::E2BIG)? & !0x3F) + 8;
    if frame_base < stack_floor {
        return Err(SyscallError::E2BIG);
    }
    // Structural invariants (defense-in-depth; a corrupt layout must NEVER reach Ring 3).
    debug_assert_eq!(frame_base & 0xF, 8, "handler-entry RSP must be %16==8");
    debug_assert_eq!(
        (frame_base + OFF_FPSTATE) & 0x3F,
        0,
        "fpstate must be 64-aligned for XSAVE/XRSTOR"
    );
    if frame_base & 0xF != 8 {
        return Err(SyscallError::EFAULT);
    }
    Ok(SigframeLayout {
        frame_base,
        uc_va: frame_base + OFF_UC,
        siginfo_va: frame_base + OFF_SIGINFO,
        fpstate_va: frame_base + OFF_FPSTATE,
        len: FRAME_SIZE as usize,
    })
}

#[inline]
fn put_u64(buf: &mut [u8], off: u64, val: u64) {
    let o = off as usize;
    buf[o..o + 8].copy_from_slice(&val.to_ne_bytes());
}

#[inline]
fn put_u32(buf: &mut [u8], off: u64, val: u32) {
    let o = off as usize;
    buf[o..o + 4].copy_from_slice(&val.to_ne_bytes());
}

/// Assemble the full `rt_sigframe` IN PLACE into the caller-provided kernel buffer
/// (pure; heap-free — D1RES-R1). The function zero-fills the ENTIRE buffer before any
/// field write; the zero fill is LOAD-BEARING — it provides the siginfo/ucontext
/// padding, the FXSAVE reserved-tail zeroing, and prevents any kernel-stack residue
/// (including the caller's own dead stack bytes when the buffer is reused) from
/// leaking to userspace. `fpstate` must be the 512-byte live FXSAVE image already
/// sanitized via `sanitize_fxsave_for_export`. Errs (`EFAULT`) ONLY if `layout.len`
/// disagrees with `SIGFRAME_SIZE` — a corrupt layout must never reach the usercopy;
/// the gate runs BEFORE any byte is written. The layout ABI (offsets, `FRAME_SIZE`,
/// `frame_base % 16 == 8`, fixed fpstate offset) is unchanged — only the staging
/// container moved from a heap `Vec` to this caller stack buffer.
#[allow(clippy::too_many_arguments)]
pub fn assemble_sigframe(
    layout: &SigframeLayout,
    ctx: &SavedUserContext,
    fpstate: &[u8; FXSAVE_SIZE],
    signum: u32,
    handler: u64,
    restorer: u64,
    out: &mut [u8; SIGFRAME_SIZE],
) -> Result<(), SyscallError> {
    let info = crate::signal::SigInfo::default_for_raw(signum);
    assemble_sigframe_full(
        layout,
        ctx,
        fpstate,
        &info,
        (0, crate::signal::SS_DISABLE, 0),
        0,
        handler,
        restorer,
        out,
    )
}

/// Full N2.6a `rt_sigframe` builder carrying queued `siginfo_t` metadata,
/// `uc_stack` (`sigaltstack`), and `uc_sigmask`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_sigframe_full(
    layout: &SigframeLayout,
    ctx: &SavedUserContext,
    fpstate: &[u8; FXSAVE_SIZE],
    siginfo: &crate::signal::SigInfo,
    uc_stack: (u64, u32, u64),
    uc_sigmask: u64,
    handler: u64,
    restorer: u64,
    out: &mut [u8; SIGFRAME_SIZE],
) -> Result<(), SyscallError> {
    assemble_sigframe_full_with_fault(
        layout, ctx, fpstate, siginfo, None, uc_stack, uc_sigmask, handler, restorer, out,
    )
}

/// Full `rt_sigframe` builder with optional x86-64 hardware fault metadata
/// `(err, trapno, cr2)` populated into `uc_mcontext.gregs[REG_ERR/REG_TRAPNO/REG_CR2]`
/// for synchronous `#PF` (`SIGSEGV`/`SIGBUS`) delivery.
#[allow(clippy::too_many_arguments)]
pub fn assemble_sigframe_full_with_fault(
    layout: &SigframeLayout,
    ctx: &SavedUserContext,
    fpstate: &[u8; FXSAVE_SIZE],
    siginfo: &crate::signal::SigInfo,
    fault_meta: Option<(u64, u64, u64)>,
    uc_stack: (u64, u32, u64),
    uc_sigmask: u64,
    handler: u64,
    restorer: u64,
    out: &mut [u8; SIGFRAME_SIZE],
) -> Result<(), SyscallError> {
    // Overflow gate BEFORE any write: a corrupt layout can never diverge the
    // initialized region from the caller's fixed-size usercopy. Unreachable in
    // practice (compute_sigframe_layout always sets len == FRAME_SIZE).
    if layout.len != SIGFRAME_SIZE {
        return Err(SyscallError::EFAULT);
    }
    out.fill(0); // zero-fill is LOAD-BEARING (padding + no residue leak).
    let mut buf: &mut [u8] = &mut out[..];

    // pretcode = SA_RESTORER (the handler `ret`s here, which issues rt_sigreturn).
    put_u64(&mut buf, OFF_PRETCODE, restorer);

    // ucontext: uc_flags = 0, uc_link = 0, uc_stack = {ss_sp, ss_flags, ss_size}.
    put_u64(&mut buf, OFF_UC_FLAGS, 0);
    put_u64(&mut buf, OFF_UC_STACK_SP, uc_stack.0);
    put_u32(&mut buf, OFF_UC_STACK_FLAGS, uc_stack.1);
    put_u64(&mut buf, OFF_UC_STACK_SIZE, uc_stack.2);

    // sigcontext (uc_mcontext): the interrupted user register state.
    put_u64(&mut buf, MC_R8, ctx.r8);
    put_u64(&mut buf, MC_R9, ctx.r9);
    put_u64(&mut buf, MC_R10, ctx.r10);
    put_u64(&mut buf, MC_R11, ctx.r11);
    put_u64(&mut buf, MC_R12, ctx.r12);
    put_u64(&mut buf, MC_R13, ctx.r13);
    put_u64(&mut buf, MC_R14, ctx.r14);
    put_u64(&mut buf, MC_R15, ctx.r15);
    put_u64(&mut buf, MC_RDI, ctx.rdi);
    put_u64(&mut buf, MC_RSI, ctx.rsi);
    put_u64(&mut buf, MC_RBP, ctx.rbp);
    put_u64(&mut buf, MC_RBX, ctx.rbx);
    put_u64(&mut buf, MC_RDX, ctx.rdx);
    put_u64(&mut buf, MC_RAX, ctx.rax); // the FINAL syscall result (or restarted syscall nr).
    put_u64(&mut buf, MC_RCX, ctx.rcx);
    put_u64(&mut buf, MC_RSP, ctx.rsp);
    put_u64(&mut buf, MC_RIP, ctx.rip);
    put_u64(&mut buf, MC_EFLAGS, ctx.rflags);
    if let Some((err, trapno, cr2)) = fault_meta {
        put_u64(&mut buf, MC_ERR, err);
        put_u64(&mut buf, MC_TRAPNO, trapno);
        put_u64(&mut buf, MC_OLDMASK, uc_sigmask);
        put_u64(&mut buf, MC_CR2, cr2);
    }
    // uc_mcontext.fpstate pointer is ABI shape only; rt_sigreturn re-derives the VA.
    put_u64(&mut buf, MC_FPSTATE_PTR, layout.fpstate_va);
    // uc_sigmask (restored by rt_sigreturn per Linux/POSIX ucontext ABI).
    put_u64(&mut buf, OFF_UC_SIGMASK, uc_sigmask);

    // siginfo (128-byte Linux x86_64 siginfo_t layout).
    put_u32(&mut buf, SI_SIGNO, siginfo.signo as u32);
    put_u32(&mut buf, SI_ERRNO, siginfo.errno as u32);
    put_u32(&mut buf, SI_CODE, siginfo.code as u32);
    if siginfo.is_sigsys_layout() {
        // `_sifields._sigsys`: +16 `_call_addr` (u64), +24 `_syscall` (i32) | `_arch` (u32).
        put_u64(&mut buf, SI_PID, siginfo.addr);
        put_u64(&mut buf, SI_VALUE, siginfo.value);
    } else if siginfo.is_sigfault_layout() {
        // `_sifields._sigfault.si_addr` occupies bytes +16..+24.
        put_u64(&mut buf, SI_PID, siginfo.addr);
    } else {
        put_u32(&mut buf, SI_PID, siginfo.pid as u32);
        put_u32(&mut buf, SI_UID, siginfo.uid);
        put_u64(&mut buf, SI_VALUE, siginfo.value);
    }

    // fpstate: the 512-byte FXSAVE image.
    let o = OFF_FPSTATE as usize;
    buf[o..o + FXSAVE_SIZE].copy_from_slice(&fpstate[..]);

    // `handler` is recorded by the caller into the live frame's RIP — not stored here.
    let _ = handler;
    Ok(())
}

/// Zero-copy sibling of [`assemble_sigframe_full`] for callers that already
/// wrote and sanitized the 832-byte `fpstate` directly into `out[OFF_FPSTATE..]`.
/// Zeroes only the 440-byte header/ucontext/siginfo prefix and leaves `fpstate`
/// intact, avoiding both the duplicate 1272-byte zero-fill and two 832-byte copies.
#[allow(clippy::too_many_arguments)]
pub fn assemble_sigframe_header_with_inplace_fp(
    layout: &SigframeLayout,
    ctx: &SavedUserContext,
    siginfo: &crate::signal::SigInfo,
    uc_stack: (u64, u32, u64),
    uc_sigmask: u64,
    handler: u64,
    restorer: u64,
    out: &mut [u8; SIGFRAME_SIZE],
) -> Result<(), SyscallError> {
    if layout.len != SIGFRAME_SIZE {
        return Err(SyscallError::EFAULT);
    }
    let header_len = OFF_FPSTATE as usize;
    out[..header_len].fill(0);
    let mut buf: &mut [u8] = &mut out[..header_len];

    put_u64(&mut buf, OFF_PRETCODE, restorer);
    put_u64(&mut buf, OFF_UC_FLAGS, 0);
    put_u64(&mut buf, OFF_UC_STACK_SP, uc_stack.0);
    put_u32(&mut buf, OFF_UC_STACK_FLAGS, uc_stack.1);
    put_u64(&mut buf, OFF_UC_STACK_SIZE, uc_stack.2);

    put_u64(&mut buf, MC_R8, ctx.r8);
    put_u64(&mut buf, MC_R9, ctx.r9);
    put_u64(&mut buf, MC_R10, ctx.r10);
    put_u64(&mut buf, MC_R11, ctx.r11);
    put_u64(&mut buf, MC_R12, ctx.r12);
    put_u64(&mut buf, MC_R13, ctx.r13);
    put_u64(&mut buf, MC_R14, ctx.r14);
    put_u64(&mut buf, MC_R15, ctx.r15);
    put_u64(&mut buf, MC_RDI, ctx.rdi);
    put_u64(&mut buf, MC_RSI, ctx.rsi);
    put_u64(&mut buf, MC_RBP, ctx.rbp);
    put_u64(&mut buf, MC_RBX, ctx.rbx);
    put_u64(&mut buf, MC_RDX, ctx.rdx);
    put_u64(&mut buf, MC_RAX, ctx.rax);
    put_u64(&mut buf, MC_RCX, ctx.rcx);
    put_u64(&mut buf, MC_RSP, ctx.rsp);
    put_u64(&mut buf, MC_RIP, ctx.rip);
    put_u64(&mut buf, MC_EFLAGS, ctx.rflags);
    put_u64(&mut buf, MC_FPSTATE_PTR, layout.fpstate_va);
    put_u64(&mut buf, OFF_UC_SIGMASK, uc_sigmask);

    put_u32(&mut buf, SI_SIGNO, siginfo.signo as u32);
    put_u32(&mut buf, SI_ERRNO, siginfo.errno as u32);
    put_u32(&mut buf, SI_CODE, siginfo.code as u32);
    if siginfo.is_sigsys_layout() {
        put_u64(&mut buf, SI_PID, siginfo.addr);
        put_u64(&mut buf, SI_VALUE, siginfo.value);
    } else if siginfo.is_sigfault_layout() {
        put_u64(&mut buf, SI_PID, siginfo.addr);
    } else {
        put_u32(&mut buf, SI_PID, siginfo.pid as u32);
        put_u32(&mut buf, SI_UID, siginfo.uid);
        put_u64(&mut buf, SI_VALUE, siginfo.value);
    }

    let _ = handler;
    Ok(())
}

/// First byte of the NON-architectural FXSAVE tail. The legacy `fxsave64` area lays
/// out the control/status words (0..32), the x87/MMX registers (32..160) and
/// XMM0..XMM15 (160..416); everything from byte 416 onward is reserved /
/// software-available and is NOT written by every CPU, so it can carry kernel-stack
/// residue from before the `fxsave64`.
const FXSAVE_RESERVED_TAIL: usize = 416;

/// Sanitize a live kernel FPU/XSAVE image for export to the user sigframe:
/// - Zeroes legacy non-architectural reserved bytes `416..464`.
/// - When XSAVE is active (`xcr0_mask() != 0`): populates Linux x86-64
///   `struct _fpx_sw_bytes` (`FP_XSTATE_MAGIC1`, `extended_size = 832`,
///   `xfeatures = xcr0`, `xstate_size = 832`) at `464..512`, masks `xstate_bv`
///   to `xcr0`, zeroes `xcomp_bv` + header reserved bytes `520..576`, and
///   zeroes `YMM_Hi128` (`576..832`) if AVX state is not present in `xstate_bv`.
/// - When XSAVE is inactive (`xcr0_mask() == 0`): zeroes `464..832` completely.
pub fn sanitize_fxsave_for_export(fx: &mut [u8; FXSAVE_SIZE]) {
    use crate::fpu::{
        FPU_STATE_SIZE, FP_XSTATE_MAGIC1, FXSAVE_LEGACY_SIZE, FXSAVE_SW_RESERVED_OFFSET, XCR0_AVX,
        XSAVE_HEADER_OFFSET, XSAVE_YMM_HI_OFFSET,
    };

    for b in &mut fx[FXSAVE_RESERVED_TAIL..FXSAVE_SW_RESERVED_OFFSET] {
        *b = 0;
    }

    let xcr0 = crate::fpu::xcr0_mask();
    if xcr0 == 0 {
        for b in &mut fx[FXSAVE_SW_RESERVED_OFFSET..FPU_STATE_SIZE] {
            *b = 0;
        }
        return;
    }

    // Write Linux x86-64 `struct _fpx_sw_bytes` at [464..512).
    for b in &mut fx[FXSAVE_SW_RESERVED_OFFSET..FXSAVE_LEGACY_SIZE] {
        *b = 0;
    }
    fx[FXSAVE_SW_RESERVED_OFFSET..FXSAVE_SW_RESERVED_OFFSET + 4]
        .copy_from_slice(&FP_XSTATE_MAGIC1.to_le_bytes());
    fx[FXSAVE_SW_RESERVED_OFFSET + 4..FXSAVE_SW_RESERVED_OFFSET + 8]
        .copy_from_slice(&(FPU_STATE_SIZE as u32).to_le_bytes());
    fx[FXSAVE_SW_RESERVED_OFFSET + 8..FXSAVE_SW_RESERVED_OFFSET + 16]
        .copy_from_slice(&xcr0.to_le_bytes());
    fx[FXSAVE_SW_RESERVED_OFFSET + 16..FXSAVE_SW_RESERVED_OFFSET + 20]
        .copy_from_slice(&(FPU_STATE_SIZE as u32).to_le_bytes());

    // Sanitize XSAVE header [512..576): clamp xstate_bv, force xcomp_bv=0 and reserved=0.
    let mut xstate_bv = u64::from_le_bytes([
        fx[XSAVE_HEADER_OFFSET],
        fx[XSAVE_HEADER_OFFSET + 1],
        fx[XSAVE_HEADER_OFFSET + 2],
        fx[XSAVE_HEADER_OFFSET + 3],
        fx[XSAVE_HEADER_OFFSET + 4],
        fx[XSAVE_HEADER_OFFSET + 5],
        fx[XSAVE_HEADER_OFFSET + 6],
        fx[XSAVE_HEADER_OFFSET + 7],
    ]);
    xstate_bv &= xcr0;
    fx[XSAVE_HEADER_OFFSET..XSAVE_HEADER_OFFSET + 8].copy_from_slice(&xstate_bv.to_le_bytes());
    for b in &mut fx[XSAVE_HEADER_OFFSET + 8..XSAVE_YMM_HI_OFFSET] {
        *b = 0;
    }
    if (xstate_bv & XCR0_AVX) == 0 {
        for b in &mut fx[XSAVE_YMM_HI_OFFSET..FPU_STATE_SIZE] {
            *b = 0;
        }
    }
}

/// Sanitize a user-supplied FPU/XSAVE image on `rt_sigreturn` so `xrstor64` /
/// `fxrstor64` on the kernel exit path cannot `#GP`:
/// - Masks `MXCSR` with `cpu_mask` (`MXCSR_DEFAULT_MASK` if 0).
/// - Masks `xstate_bv` (`[512..520)`) with active `xcr0_mask()` (forbidding
///   unsupported XCR0 feature bits that would `#GP` in `xrstor64`).
/// - Forces `xcomp_bv` (`[520..528)`) = 0 and XSAVE header reserved bytes
///   `[528..576)` = 0 (forbidding forged compacted format or non-zero reserved).
/// - Zeroes legacy reserved/sw_reserved bytes `[416..512)`.
pub fn sanitize_inbound_fxsave(fx: &mut [u8; FXSAVE_SIZE], cpu_mask: u32) {
    use crate::fpu::{
        FPU_STATE_SIZE, FXSAVE_LEGACY_SIZE, XCR0_AVX, XSAVE_HEADER_OFFSET, XSAVE_YMM_HI_OFFSET,
    };

    let mask = if cpu_mask == 0 {
        MXCSR_DEFAULT_MASK
    } else {
        cpu_mask
    };
    let mut mxcsr = u32::from_ne_bytes([
        fx[FXSAVE_MXCSR_OFF],
        fx[FXSAVE_MXCSR_OFF + 1],
        fx[FXSAVE_MXCSR_OFF + 2],
        fx[FXSAVE_MXCSR_OFF + 3],
    ]);
    mxcsr &= mask;
    let bytes = mxcsr.to_ne_bytes();
    fx[FXSAVE_MXCSR_OFF..FXSAVE_MXCSR_OFF + 4].copy_from_slice(&bytes);

    for b in &mut fx[FXSAVE_RESERVED_TAIL..FXSAVE_LEGACY_SIZE] {
        *b = 0;
    }

    let xcr0 = crate::fpu::xcr0_mask();
    if xcr0 == 0 {
        for b in &mut fx[XSAVE_HEADER_OFFSET..FPU_STATE_SIZE] {
            *b = 0;
        }
        return;
    }

    let mut xstate_bv = u64::from_le_bytes([
        fx[XSAVE_HEADER_OFFSET],
        fx[XSAVE_HEADER_OFFSET + 1],
        fx[XSAVE_HEADER_OFFSET + 2],
        fx[XSAVE_HEADER_OFFSET + 3],
        fx[XSAVE_HEADER_OFFSET + 4],
        fx[XSAVE_HEADER_OFFSET + 5],
        fx[XSAVE_HEADER_OFFSET + 6],
        fx[XSAVE_HEADER_OFFSET + 7],
    ]);
    xstate_bv &= xcr0;
    fx[XSAVE_HEADER_OFFSET..XSAVE_HEADER_OFFSET + 8].copy_from_slice(&xstate_bv.to_le_bytes());
    // Force standard (non-compacted) format: xcomp_bv = 0, reserved header = 0.
    for b in &mut fx[XSAVE_HEADER_OFFSET + 8..XSAVE_YMM_HI_OFFSET] {
        *b = 0;
    }
    if (xstate_bv & XCR0_AVX) == 0 {
        for b in &mut fx[XSAVE_YMM_HI_OFFSET..FPU_STATE_SIZE] {
            *b = 0;
        }
    }
}

/// SROP gate: a restored user RIP/RSP must be a canonical, low-half (Ring-3) address —
/// identical to the SYSRET-path check (`arch/syscall.rs`: bits 63..47 must all equal
/// bit 47, AND bit 47 must be 0). Used for BOTH the handler/restorer VAs at install
/// AND the restored context at `rt_sigreturn`.
#[inline]
pub fn is_canonical_user_addr(addr: u64) -> bool {
    // Sign-extend bit 47 and require equality (canonical), then require bit 47 == 0
    // (low half / user space).
    let sext = ((addr << 16) as i64 >> 16) as u64;
    sext == addr && (addr & (1u64 << 47)) == 0
}

/// Sanitize a user-provided RFLAGS for handler entry: clear all privileged/dangerous
/// bits (IOPL/NT/RF/VM/AC/VIF/VIP via the SYSRET clear set, plus TF and DF) and force IF on.
/// Both syscall-return and IRQ-return signal delivery MUST use this helper so
/// handler-entry flags cannot diverge between the two paths.
#[inline]
pub fn sanitize_user_rflags(raw: u64) -> u64 {
    (raw & RFLAGS_SANITIZE_AND) | RFLAGS_IF
}

/// Sanitize a user-provided RFLAGS for `rt_sigreturn` resumption: clear all
/// privileged/dangerous bits (`RFLAGS_USER_CLEAR`: IOPL/NT/RF/VM/AC/VIF/VIP)
/// and force IF on, while preserving user-controlled `DF` (0x400, e.g. backward
/// `rep movsb` in `memmove`) and `TF` (0x100, single-step debugging).
#[inline]
pub fn sanitize_sigreturn_rflags(raw: u64) -> u64 {
    (raw & !RFLAGS_USER_CLEAR) | RFLAGS_IF
}

/// Defense-in-depth predicate for a handler-entry RFLAGS value.  Callers that
/// redirect an IRQ return must check this after sanitization and defer if it
/// fails closed; equality with the sanitizer also rejects every privileged bit,
/// while the explicit TF/DF check documents the SysV handler-entry contract.
#[inline]
pub fn is_safe_handler_entry_rflags(rflags: u64) -> bool {
    rflags == sanitize_user_rflags(rflags)
        && rflags & HANDLER_ENTRY_FORBIDDEN_RFLAGS == 0
        && rflags & RFLAGS_IF != 0
}

/// The sigcontext (uc_mcontext) byte length copied back at `rt_sigreturn`.
pub const MCONTEXT_SIZE: usize = 256;

// Within-mcontext field offsets (= the absolute MC_* offsets minus OFF_MCONTEXT).
const MCI_R8: usize = 0;
const MCI_R9: usize = 8;
const MCI_R10: usize = 16;
const MCI_R11: usize = 24;
const MCI_R12: usize = 32;
const MCI_R13: usize = 40;
const MCI_R14: usize = 48;
const MCI_R15: usize = 56;
const MCI_RDI: usize = 64;
const MCI_RSI: usize = 72;
const MCI_RBP: usize = 80;
const MCI_RBX: usize = 88;
const MCI_RDX: usize = 96;
const MCI_RAX: usize = 104;
const MCI_RCX: usize = 112;
const MCI_RSP: usize = 120;
const MCI_RIP: usize = 128;
const MCI_EFLAGS: usize = 136;

#[inline]
fn read_u64_at(bytes: &[u8], offset: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_ne_bytes(raw)
}

/// Parse + SROP-VALIDATE a user-supplied sigcontext (copied from the user stack at
/// `rt_sigreturn`). The restored RIP and RSP MUST be canonical, low-half (Ring-3)
/// addresses (rejecting a forged high-half/kernel target — the SROP class); RFLAGS is
/// sanitized (IF forced, IOPL/TF/DF/NT/RF/VM cleared). CS/SS in the user context are
/// IGNORED entirely (SYSRET re-loads the fixed user selectors). Returns the
/// to-be-restored register state, or `Err(())` if the context is unsafe (the caller
/// then force-terminates with SIGSEGV — never resumes a forged context).
pub fn parse_and_validate_mcontext(mc: &[u8; MCONTEXT_SIZE]) -> Result<SavedUserContext, ()> {
    let rip = read_u64_at(mc, MCI_RIP);
    let rsp = read_u64_at(mc, MCI_RSP);
    if !is_canonical_user_addr(rip) || !is_canonical_user_addr(rsp) {
        return Err(());
    }
    Ok(SavedUserContext {
        rax: read_u64_at(mc, MCI_RAX),
        rbx: read_u64_at(mc, MCI_RBX),
        rcx: read_u64_at(mc, MCI_RCX),
        rdx: read_u64_at(mc, MCI_RDX),
        rsi: read_u64_at(mc, MCI_RSI),
        rdi: read_u64_at(mc, MCI_RDI),
        rbp: read_u64_at(mc, MCI_RBP),
        rsp,
        r8: read_u64_at(mc, MCI_R8),
        r9: read_u64_at(mc, MCI_R9),
        r10: read_u64_at(mc, MCI_R10),
        r11: read_u64_at(mc, MCI_R11),
        r12: read_u64_at(mc, MCI_R12),
        r13: read_u64_at(mc, MCI_R13),
        r14: read_u64_at(mc, MCI_R14),
        r15: read_u64_at(mc, MCI_R15),
        rip,
        // Sanitized for rt_sigreturn: strips privileged bits (IOPL/NT/RF/VM/AC/VIF/VIP)
        // and forces IF while preserving user DF and TF.
        rflags: sanitize_sigreturn_rflags(read_u64_at(mc, MCI_EFLAGS)),
    })
}

// ====================================================================================
// In-kernel self-tests (registered in kernel/src/integration_test.rs). Pure — no user
// memory / no CR3. Cover the mis-wires a green boot cannot catch: the %16==8 alignment
// flip, the contiguous-offset contract, the FXSAVE-tail info-leak zeroing, the MXCSR
// mask, and the SROP RIP/RSP/RFLAGS sanitizers.
// ====================================================================================

fn selftest_layout_alignment() {
    // Sweep a full 64-byte period of interrupted RSPs and assert frame_base % 16 == 8
    // (SysV handler entry) and fpstate_va % 64 == 0 (XSAVE/XRSTOR 64B requirement).
    let floor = 0x10_0000u64;
    for delta in 0..64u64 {
        let rsp = 0x40_0000u64 + delta;
        let layout = compute_sigframe_layout(rsp, floor).expect("layout");
        assert_eq!(
            layout.frame_base & 0xF,
            8,
            "frame_base must be %16==8 (rsp+{delta})"
        );
        assert_eq!(
            layout.fpstate_va & 0x3F,
            0,
            "fpstate must be 64-aligned for XSAVE/XRSTOR (rsp+{delta})"
        );
        // Contiguous-offset contract the rt_sigreturn re-derivation depends on.
        assert_eq!(layout.uc_va, layout.frame_base + OFF_UC);
        assert_eq!(layout.siginfo_va, layout.frame_base + OFF_SIGINFO);
        assert_eq!(layout.fpstate_va, layout.uc_va + SIGRETURN_FPSTATE_FROM_UC);
        assert_eq!(
            layout.frame_base + OFF_MCONTEXT,
            layout.uc_va + SIGRETURN_MCONTEXT_FROM_UC
        );
        assert_eq!(layout.len, FRAME_SIZE as usize);
    }
    // Underflow → E2BIG (never a wild write).
    assert_eq!(
        compute_sigframe_layout(floor + 16, floor).unwrap_err(),
        SyscallError::E2BIG
    );
}

fn selftest_assemble_roundtrip() {
    let floor = 0x10_0000u64;
    let layout = compute_sigframe_layout(0x40_0000, floor).expect("layout");
    let mut ctx = SavedUserContext::default();
    ctx.rip = 0x12_3456;
    ctx.rsp = 0x40_0000;
    ctx.rax = 0xFFFF_FFFF_FFFF_FFFC; // -4 (EINTR) — must round-trip into mcontext.RAX.
    ctx.rdi = 0xAABB;
    ctx.rflags = 0x202;
    let mut fx = [0u8; FXSAVE_SIZE];
    fx[FXSAVE_MXCSR_OFF] = 0x80; // a benign MXCSR low byte (architectural, preserved)
                                 // Plant kernel-stack residue ACROSS the whole non-architectural tail (416..512),
                                 // including the early reserved region 416..463 that the old 464-cutoff missed.
    fx[416] = 0xAA;
    fx[448] = 0xBB;
    fx[FXSAVE_SIZE - 1] = 0xCC;
    sanitize_fxsave_for_export(&mut fx);
    assert_eq!(
        fx[FXSAVE_MXCSR_OFF], 0x80,
        "architectural MXCSR byte must survive"
    );
    for i in FXSAVE_RESERVED_TAIL..crate::fpu::FXSAVE_SW_RESERVED_OFFSET {
        assert_eq!(
            fx[i], 0,
            "FXSAVE reserved tail byte {i} must be zeroed (info-leak gate)"
        );
    }
    for i in (crate::fpu::XSAVE_HEADER_OFFSET + 8)..crate::fpu::XSAVE_YMM_HI_OFFSET {
        assert_eq!(
            fx[i], 0,
            "XSAVE header reserved/xcomp_bv byte {i} must be zeroed"
        );
    }
    if crate::fpu::xcr0_mask() == 0 {
        for i in crate::fpu::FXSAVE_SW_RESERVED_OFFSET..FXSAVE_SIZE {
            assert_eq!(
                fx[i], 0,
                "legacy FXSAVE tail byte {i} must be zeroed when XSAVE is off"
            );
        }
    } else {
        let magic1 = u32::from_le_bytes(
            fx[crate::fpu::FXSAVE_SW_RESERVED_OFFSET..crate::fpu::FXSAVE_SW_RESERVED_OFFSET + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(magic1, crate::fpu::FP_XSTATE_MAGIC1);
        for i in (crate::fpu::FXSAVE_SW_RESERVED_OFFSET + 20)..crate::fpu::FXSAVE_LEGACY_SIZE {
            assert_eq!(fx[i], 0, "sw_reserved padding byte {i} must be zeroed");
        }
    }
    let mut buf = [0u8; SIGFRAME_SIZE];
    assemble_sigframe(&layout, &ctx, &fx, 10, 0xCAFE, 0xBEEF, &mut buf).expect("assemble");
    assert_eq!(buf.len(), FRAME_SIZE as usize);
    // pretcode == restorer.
    assert_eq!(read_u64(&buf, OFF_PRETCODE), 0xBEEF);
    // mcontext RIP/RSP/RAX/RDI round-trip.
    assert_eq!(read_u64(&buf, MC_RIP), 0x12_3456);
    assert_eq!(read_u64(&buf, MC_RSP), 0x40_0000);
    assert_eq!(read_u64(&buf, MC_RAX), 0xFFFF_FFFF_FFFF_FFFC);
    assert_eq!(read_u64(&buf, MC_RDI), 0xAABB);
    // siginfo si_signo == signum, si_code == SI_USER.
    assert_eq!(read_u32(&buf, SI_SIGNO), 10);
    assert_eq!(read_u32(&buf, SI_CODE), SI_USER);
    // fpstate pointer (ABI shape) and the FIXED re-derivation must agree.
    assert_eq!(read_u64(&buf, MC_FPSTATE_PTR), layout.fpstate_va);
    assert_eq!(layout.uc_va + SIGRETURN_FPSTATE_FROM_UC, layout.fpstate_va);
}

/// D1RES-R1 — info-leak oracle + length gate for the heap-free in-place builder.
/// (a) Residue: assembling IDENTICAL inputs into a 0xA5-poisoned buffer and a fresh
/// zeroed buffer must produce byte-identical frames AND leave no 0xA5 sentinel —
/// proving every padding gap (uc_link, uc_stack tail, uc_sigmask, mcontext reserved,
/// siginfo tail, FXSAVE tail) is deterministically written or zeroed, so buffer reuse
/// cannot leak kernel-stack residue. (b) Length gate: a corrupt `layout.len` (either
/// direction) is rejected with EFAULT BEFORE any byte is written.
fn selftest_assemble_inplace_residue_and_len_gate() {
    let floor = 0x10_0000u64;
    let layout = compute_sigframe_layout(0x40_0000, floor).expect("layout");
    let mut ctx = SavedUserContext::default();
    ctx.rip = 0x12_3456;
    ctx.rsp = 0x40_0000;
    ctx.rax = 0x1122_3344_5566_7788;
    ctx.rflags = 0x202;
    let mut fx = [0u8; FXSAVE_SIZE];
    fx[FXSAVE_MXCSR_OFF] = 0x80; // no input byte is 0xA5 (the poison sentinel)

    // (a) residue oracle: poisoned vs fresh must be byte-identical, no sentinel left.
    let mut poisoned = [0xA5u8; SIGFRAME_SIZE];
    let mut fresh = [0u8; SIGFRAME_SIZE];
    assemble_sigframe(&layout, &ctx, &fx, 10, 0xCAFE, 0xBEEF, &mut poisoned).expect("assemble");
    assemble_sigframe(&layout, &ctx, &fx, 10, 0xCAFE, 0xBEEF, &mut fresh).expect("assemble");
    assert!(
        poisoned[..] == fresh[..],
        "poisoned-buffer frame must equal the fresh frame — kernel-stack residue leak"
    );
    assert!(
        poisoned.iter().all(|&b| b != 0xA5),
        "0xA5 sentinel must not survive assembly (an unwritten byte leaked)"
    );

    // (b) length gate: corrupt layout.len (both directions) rejected pre-write.
    let mut bad_short = layout;
    bad_short.len = SIGFRAME_SIZE - 1;
    let mut sink = [0u8; SIGFRAME_SIZE];
    assert_eq!(
        assemble_sigframe(&bad_short, &ctx, &fx, 10, 0xCAFE, 0xBEEF, &mut sink),
        Err(SyscallError::EFAULT),
        "len < SIGFRAME_SIZE must be rejected"
    );
    let mut bad_long = layout;
    bad_long.len = SIGFRAME_SIZE + 1;
    assert_eq!(
        assemble_sigframe(&bad_long, &ctx, &fx, 10, 0xCAFE, 0xBEEF, &mut sink),
        Err(SyscallError::EFAULT),
        "len > SIGFRAME_SIZE must be rejected"
    );
    assert!(
        sink.iter().all(|&b| b == 0),
        "rejection must precede construction — target buffer untouched"
    );
}

fn selftest_mxcsr_and_rflags() {
    // MXCSR masking: reserved bits cleared; zero cpu mask falls back to default.
    let mut fx = [0u8; FXSAVE_SIZE];
    fx[FXSAVE_MXCSR_OFF..FXSAVE_MXCSR_OFF + 4].copy_from_slice(&0xFFFF_FFFFu32.to_ne_bytes());
    sanitize_inbound_fxsave(&mut fx, 0); // zero -> default 0xFFBF
    let m = read_u32_at(&fx, FXSAVE_MXCSR_OFF);
    assert_eq!(
        m, MXCSR_DEFAULT_MASK,
        "MXCSR must be masked to the default usable bits"
    );
    // RFLAGS sanitize: IF forced on, TF/DF/IOPL cleared.
    let dirty = 0x3000 /*IOPL*/ | 0x100 /*TF*/ | 0x400 /*DF*/ | 0x1 /*CF*/;
    let clean = sanitize_user_rflags(dirty);
    assert_eq!(clean & 0x200, 0x200, "IF must be forced");
    assert_eq!(clean & 0x100, 0, "TF must be cleared");
    assert_eq!(clean & 0x400, 0, "DF must be cleared");
    assert_eq!(clean & 0x3000, 0, "IOPL must be cleared");
    assert_eq!(clean & 0x1, 0x1, "user CF preserved");
    // NT, RF, VM, AC, VIF and VIP are cleared too (the old mask kept NT/VM).
    for (bit, name) in [
        (14, "NT"),
        (16, "RF"),
        (17, "VM"),
        (18, "AC"),
        (19, "VIF"),
        (20, "VIP"),
    ] {
        let flag = 1u64 << bit;
        assert_eq!(
            sanitize_user_rflags(flag) & flag,
            0,
            "{} must be cleared",
            name
        );
    }
    assert_eq!(RFLAGS_USER_CLEAR, 0x1F_7000, "documented clear set");
    assert!(
        is_safe_handler_entry_rflags(clean),
        "sanitized handler-entry flags must pass the shared safety predicate"
    );
    assert!(
        !is_safe_handler_entry_rflags(dirty),
        "dirty handler-entry flags must fail the shared safety predicate"
    );
}

fn selftest_srop_canonical() {
    // Low-half canonical user addresses accepted.
    assert!(is_canonical_user_addr(0x40_0000));
    assert!(is_canonical_user_addr(0x0000_7FFF_FFFF_F000));
    // High-half (kernel) rejected.
    assert!(!is_canonical_user_addr(0xFFFF_FFFF_8010_0000));
    // Non-canonical rejected.
    assert!(!is_canonical_user_addr(
        0x0001_0000_0000_0000 | (1u64 << 47)
    ));
    assert!(!is_canonical_user_addr(0x8000_0000_0000_0000));
    // The boundary bit-47-set value is high-half → rejected.
    assert!(!is_canonical_user_addr(1u64 << 47));
}

fn read_u64(buf: &[u8], off: u64) -> u64 {
    let o = off as usize;
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[o..o + 8]);
    u64::from_ne_bytes(b)
}
fn read_u32(buf: &[u8], off: u64) -> u32 {
    read_u32_at(buf, off as usize)
}
fn read_u32_at(buf: &[u8], o: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&buf[o..o + 4]);
    u32::from_ne_bytes(b)
}

/// Test 5 — deliver→rt_sigreturn mcontext round-trip identity + SROP rejection. The
/// single test that proves the save/restore symmetry the FPU-corruption and SROP
/// hazards hinge on: assemble a frame, extract the sigcontext, parse+validate it, and
/// assert the restored register state matches the saved interrupted context; then a
/// forged high-half RIP must be REJECTED.
fn selftest_mcontext_roundtrip() {
    let floor = 0x10_0000u64;
    let layout = compute_sigframe_layout(0x40_0000, floor).expect("layout");
    let mut ctx = SavedUserContext::default();
    ctx.rip = 0x12_3456;
    ctx.rsp = 0x3F_F000;
    ctx.rax = 0xFFFF_FFFF_FFFF_FFFC; // -4
    ctx.rdi = 0xAABB;
    ctx.r15 = 0xDEAD_BEEF;
    ctx.rflags = 0x3 | 0x3000 /*IOPL*/ | 0x100 /*TF*/ | 0x400 /*DF*/;
    let fx = [0u8; FXSAVE_SIZE];
    let mut buf = [0u8; SIGFRAME_SIZE];
    assemble_sigframe(&layout, &ctx, &fx, 11, 0xCAFE, 0xBEEF, &mut buf).expect("assemble");

    // Extract the 256-byte sigcontext at the mcontext offset (uc + 40).
    let mc_off = (SIGRETURN_MCONTEXT_FROM_UC + OFF_UC) as usize; // = OFF_MCONTEXT
    let mut mc = [0u8; MCONTEXT_SIZE];
    mc.copy_from_slice(&buf[mc_off..mc_off + MCONTEXT_SIZE]);
    let restored = parse_and_validate_mcontext(&mc).expect("valid mcontext");
    assert_eq!(restored.rip, 0x12_3456, "RIP round-trip");
    assert_eq!(restored.rsp, 0x3F_F000, "RSP round-trip");
    assert_eq!(
        restored.rax, 0xFFFF_FFFF_FFFF_FFFC,
        "RAX (EINTR) round-trip"
    );
    assert_eq!(restored.rdi, 0xAABB, "RDI round-trip");
    assert_eq!(restored.r15, 0xDEAD_BEEF, "R15 round-trip");
    // RFLAGS on rt_sigreturn: IF forced, privileged bits (IOPL) cleared, DF and TF preserved.
    assert_eq!(restored.rflags & 0x200, 0x200, "IF forced on restore");
    assert_eq!(restored.rflags & 0x100, 0x100, "TF preserved on restore");
    assert_eq!(restored.rflags & 0x400, 0x400, "DF preserved on restore");
    assert_eq!(restored.rflags & 0x3000, 0, "IOPL cleared on restore");

    // Forged high-half (kernel) RIP must be rejected (SROP gate).
    let mut bad = mc;
    bad[MCI_RIP..MCI_RIP + 8].copy_from_slice(&0xFFFF_FFFF_8010_0000u64.to_ne_bytes());
    assert!(
        parse_and_validate_mcontext(&bad).is_err(),
        "forged kernel RIP must be rejected"
    );
    // Forged high-half RSP must be rejected too.
    let mut bad2 = mc;
    bad2[MCI_RSP..MCI_RSP + 8].copy_from_slice(&0xFFFF_8000_0000_0000u64.to_ne_bytes());
    assert!(
        parse_and_validate_mcontext(&bad2).is_err(),
        "forged kernel RSP must be rejected"
    );
}

/// Run all rt_sigframe builder/validator self-tests. Any failure panics (surfaced by
/// the serial Test Summary).
/// Pin stack provenance, floor resolution, and the
/// main-growth policy so a numeric-floor-only regression fails `make test`.
fn selftest_sigframe_floor() {
    let main_floor = crate::elf_loader::user_stack_usable_floor();
    let eager_floor = crate::elf_loader::user_stack_mapped_floor();
    let main_rsp = crate::elf_loader::USER_STACK_TOP - 0x100;

    // Main provenance uses the architectural usable floor and alone may request
    // demand growth below the eager mapping.
    let main = SigframeStack::Main {
        floor: main_floor,
        ceiling: crate::elf_loader::USER_STACK_TOP,
    };
    let f1 = main.layout_floor(main_rsp);
    assert_eq!(
        f1, main_floor,
        "main-thread RSP must resolve to the main usable floor"
    );
    assert!(
        compute_sigframe_layout(main_rsp, f1).is_ok(),
        "a main-thread frame must fit above the main floor"
    );
    assert!(
        main.needs_main_stack_backing(eager_floor - 8, eager_floor),
        "only a main frame below the eager floor requires backing"
    );
    assert!(
        !main.needs_main_stack_backing(eager_floor, eager_floor),
        "a main frame at the eager floor is already backed"
    );

    // An unlocatable BSS/static stack fails closed: floor == RSP forces E2BIG.
    let bss_rsp = 0x0060_0000u64;
    let unlocatable = SigframeStack::Unlocatable;
    let f2 = unlocatable.layout_floor(bss_rsp);
    assert_eq!(
        f2, bss_rsp,
        "an untracked stack must FAIL CLOSED (floor == rsp)"
    );
    assert!(
        compute_sigframe_layout(bss_rsp, f2).is_err(),
        "tier-3 (unlocatable stack) MUST E2BIG, never permit a frame below it"
    );
    assert!(
        !unlocatable.needs_main_stack_backing(0, eager_floor),
        "an unlocatable stack must never enter main-stack growth"
    );

    // Mmap provenance confines the frame to its VMA and never enters main-stack
    // growth, even when its address happens to be below the main eager floor.
    let vma_base = 0x1_0000_0000u64;
    let vma_rsp = vma_base + 0x8000;
    let mmap = SigframeStack::Mmap {
        floor: vma_base,
        ceiling: vma_base + 0x1_0000,
    };
    let f3 = mmap.layout_floor(vma_rsp);
    assert_eq!(
        f3, vma_base,
        "a tracked mmap thread-stack must resolve to its VMA base"
    );
    assert!(
        compute_sigframe_layout(vma_rsp, f3).is_ok(),
        "a frame must fit above the thread VMA base"
    );
    assert!(
        !mmap.needs_main_stack_backing(0, eager_floor),
        "mmap stack provenance must suppress main-stack growth"
    );

    // Genuine mmap underflow still E2BIGs.
    let tight_base = 0x2_0000_0000u64;
    let tight_rsp = tight_base + 0x80; // < RED_ZONE + FRAME_SIZE above the floor
    let f5 = SigframeStack::Mmap {
        floor: tight_base,
        ceiling: tight_base + 0x1000,
    }
    .layout_floor(tight_rsp);
    assert_eq!(f5, tight_base);
    assert!(
        compute_sigframe_layout(tight_rsp, f5).is_err(),
        "a frame with no room above its own floor MUST still E2BIG"
    );
}

fn selftest_xsave_inbound_sanitize() {
    // Forged XSAVE headers from hostile rt_sigreturn must never reach XRSTOR.
    let mut fx = [0xFFu8; FXSAVE_SIZE];
    sanitize_inbound_fxsave(&mut fx, 0);
    let xcr0 = crate::fpu::xcr0_mask();
    let xstate_bv = u64::from_le_bytes(
        fx[crate::fpu::XSAVE_HEADER_OFFSET..crate::fpu::XSAVE_HEADER_OFFSET + 8]
            .try_into()
            .unwrap(),
    );
    let xcomp_bv = u64::from_le_bytes(
        fx[crate::fpu::XSAVE_HEADER_OFFSET + 8..crate::fpu::XSAVE_HEADER_OFFSET + 16]
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        xstate_bv & !xcr0,
        0,
        "forged xstate_bv bits outside XCR0 must be cleared"
    );
    assert_eq!(xcomp_bv, 0, "forged compacted xcomp_bv must be cleared");
    for i in (crate::fpu::XSAVE_HEADER_OFFSET + 16)..crate::fpu::XSAVE_YMM_HI_OFFSET {
        assert_eq!(fx[i], 0, "forged XSAVE header reserved byte {i} must be 0");
    }
    for i in FXSAVE_RESERVED_TAIL..crate::fpu::FXSAVE_LEGACY_SIZE {
        assert_eq!(fx[i], 0, "legacy reserved tail byte {i} must be 0");
    }
}

fn selftest_fault_sigframe_fields() {
    let layout = compute_sigframe_layout(0x7fff_0000_2000, 0x7fff_0000_0000).unwrap();
    let ctx = SavedUserContext {
        rip: 0x0040_1234,
        rsp: 0x7fff_0000_2000,
        rflags: 0x246,
        ..SavedUserContext::default()
    };
    let fx = [0u8; FXSAVE_SIZE];
    let cr2 = 0x0000_7f00_dead_beef;
    let err = 0x4u64;
    let trapno = 14u64;
    let mask = 0x1020u64;
    let si = crate::signal::SigInfo::for_fault(
        crate::signal::Signal::SIGSEGV,
        crate::signal::SEGV_MAPERR,
        cr2,
    );
    assert!(si.is_sigfault_layout());
    let mut buf = [0u8; SIGFRAME_SIZE];
    assemble_sigframe_full_with_fault(
        &layout,
        &ctx,
        &fx,
        &si,
        Some((err, trapno, cr2)),
        (0, crate::signal::SS_DISABLE, 0),
        mask,
        0x0040_9990,
        0x0040_8880,
        &mut buf,
    )
    .unwrap();
    let rd64 = |off: u64| -> u64 {
        let o = off as usize;
        u64::from_ne_bytes(buf[o..o + 8].try_into().unwrap())
    };
    let rd32 = |off: u64| -> u32 {
        let o = off as usize;
        u32::from_ne_bytes(buf[o..o + 4].try_into().unwrap())
    };
    assert_eq!(rd32(SI_SIGNO), 11);
    assert_eq!(rd32(SI_CODE), crate::signal::SEGV_MAPERR as u32);
    assert_eq!(rd64(SI_PID), cr2); // _sifields._sigfault.si_addr at +16
    assert_eq!(rd64(MC_ERR), err);
    assert_eq!(rd64(MC_TRAPNO), trapno);
    assert_eq!(rd64(MC_OLDMASK), mask);
    assert_eq!(rd64(MC_CR2), cr2);
}

pub fn run_signal_frame_self_test() {
    selftest_layout_alignment();
    selftest_assemble_roundtrip();
    selftest_assemble_inplace_residue_and_len_gate();
    selftest_mxcsr_and_rflags();
    selftest_xsave_inbound_sanitize();
    selftest_srop_canonical();
    selftest_mcontext_roundtrip();
    selftest_sigframe_floor();
    selftest_fault_sigframe_fields();
}
