//! Seccomp/Pledge types and data structures.
//!
//! This module defines the core types for syscall filtering:
//! - BPF-like instruction set for flexible filtering
//! - Pledge promises for OpenBSD-style sandboxing
//! - Filter state management

#![allow(dead_code)]

extern crate alloc;

use alloc::alloc::Global;
use alloc::sync::Arc;
use alloc::vec::Vec;
use bitflags::bitflags;
use core::alloc::{AllocError, Allocator, Layout};
use core::fmt;
use core::mem::size_of;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicU64, Ordering};
use mm::{
    arc_charge_bytes, try_reserve_heap, vec_charge_bytes, AdmittedVec, HeapCharge, HeapClass,
};
use spin::Mutex;

// ============================================================================
// Charged Seccomp Filter Arc Allocator
// ============================================================================

/// Maximum simultaneously live seccomp filter Arc allocations (32,768,
/// scaling cleanly beyond the 1x 512 KiB `CoreProcess` floor on multi-GiB RAM).
const SECCOMP_ARC_CHARGE_SLOTS: usize = 32_768;
const _: () = assert!(
    SECCOMP_ARC_CHARGE_SLOTS >= HeapClass::CoreProcess.limit_bytes() / (4 * size_of::<usize>())
);
const _: () = assert!(SECCOMP_ARC_CHARGE_SLOTS <= u16::MAX as usize);

static SECCOMP_ARC_CHARGES: Mutex<[mm::BssChargeSlot; SECCOMP_ARC_CHARGE_SLOTS]> =
    Mutex::new([const { mm::BssChargeSlot::empty() }; SECCOMP_ARC_CHARGE_SLOTS]);
static NEXT_SECCOMP_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);
static SECCOMP_ARC_SEARCH_HINT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Allocator capability carried by every strong and weak filter handle.
///
/// `SeccompFilter` is destroyed at the last strong reference,
/// but the Arc control block remains allocated while any Weak exists. Keeping
/// the charge in this fixed slot until `Allocator::deallocate` accounts for the
/// complete physical lifetime without allocating bookkeeping recursively.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeccompArcAllocator {
    slot: u16,
    generation: u64,
}

impl SeccompArcAllocator {
    fn try_install(charge: HeapCharge) -> Result<Self, HeapCharge> {
        let generation = match NEXT_SECCOMP_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(charge),
        };

        let mut charge = Some(charge);
        let mut slots = SECCOMP_ARC_CHARGES.lock();
        let start = SECCOMP_ARC_SEARCH_HINT.load(Ordering::Relaxed) % SECCOMP_ARC_CHARGE_SLOTS;
        for step in 0..SECCOMP_ARC_CHARGE_SLOTS {
            let index = (start + step) % SECCOMP_ARC_CHARGE_SLOTS;
            if slots[index].is_empty() {
                slots[index].install(
                    generation,
                    charge.take().expect("seccomp Arc charge moved once"),
                );
                SECCOMP_ARC_SEARCH_HINT
                    .store((index + 1) % SECCOMP_ARC_CHARGE_SLOTS, Ordering::Relaxed);
                return Ok(Self {
                    slot: index as u16,
                    generation,
                });
            }
        }
        Err(charge.expect("seccomp Arc slot scan retained charge"))
    }

    fn take_charge(self) -> HeapCharge {
        let mut slots = SECCOMP_ARC_CHARGES.lock();
        let slot = slots
            .get_mut(self.slot as usize)
            .expect("RF180-28 seccomp Arc allocator slot out of range");
        match slot.generation() {
            Some(g) if g == self.generation => {}
            Some(_) => panic!("RF180-28 stale seccomp Arc allocator generation"),
            None => panic!("RF180-28 seccomp Arc charge released twice"),
        }
        let charge = slot
            .take()
            .expect("validated seccomp Arc charge disappeared");
        SECCOMP_ARC_SEARCH_HINT.store(self.slot as usize, Ordering::Relaxed);
        charge
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_charge());
    }

    #[cfg(test)]
    pub(crate) fn charge_bytes_for_test(self) -> usize {
        SECCOMP_ARC_CHARGES
            .lock()
            .get(self.slot as usize)
            .filter(|entry| entry.generation() == Some(self.generation))
            .and_then(|entry| entry.charge_ref())
            .map_or(0, HeapCharge::bytes)
    }
}

unsafe impl Allocator for SeccompArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        {
            let mut slots = SECCOMP_ARC_CHARGES.lock();
            let Some(entry) = slots.get_mut(self.slot as usize) else {
                return Err(AllocError);
            };
            if entry.generation() != Some(self.generation) || entry.is_allocated() {
                return Err(AllocError);
            }
            entry.set_allocated(true);
        }

        match Global.allocate(layout) {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut slots = SECCOMP_ARC_CHARGES.lock();
                if let Some(entry) = slots.get_mut(self.slot as usize) {
                    if entry.generation() == Some(self.generation) {
                        entry.set_allocated(false);
                    }
                }
                Err(error)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // Release physical memory before returning the corresponding capacity
        // to the admission ledger.
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_charge());
    }
}

/// Pre-allocated, heap-admitted `SeccompFilter` ready for lock-minimal
/// insertion via [`SeccompState::try_add_prepared`].
///
/// Building this wrapper outside `Process::inner` ensures that neither
/// `Arc` allocation nor `SeccompFilter::drop` (which invokes the user-notif
/// filter-drop callback) can ever run while a `Process` spinlock is held.
#[derive(Debug)]
pub struct PreparedSeccompFilter(SeccompFilterArc);

impl PreparedSeccompFilter {
    /// Wrap a validated `SeccompFilter` into an admitted `Arc` handle.
    pub fn try_new(filter: SeccompFilter) -> Result<Self, ()> {
        try_new_filter_arc(filter).map(Self)
    }

    /// Filter flags carried by the underlying filter.
    #[inline]
    pub fn flags(&self) -> SeccompFlags {
        self.0.flags()
    }
}

pub(crate) type SeccompFilterArc = Arc<SeccompFilter, SeccompArcAllocator>;
type SeccompChainArc = Arc<AdmittedVec<SeccompFilterArc>, SeccompArcAllocator>;

fn try_new_filter_arc(value: SeccompFilter) -> Result<SeccompFilterArc, ()> {
    let bytes = arc_charge_bytes::<SeccompFilter>().map_err(|_| ())?;
    let reservation = try_reserve_heap(HeapClass::CoreProcess, bytes).map_err(|_| ())?;
    let charge = reservation.commit().map_err(|_| ())?;
    let allocator = SeccompArcAllocator::try_install(charge).map_err(|charge| {
        drop(charge);
    })?;
    match Arc::try_new_in(value, allocator) {
        Ok(value) => Ok(value),
        Err(_) => {
            allocator.cancel_failed_allocation();
            Err(())
        }
    }
}

/// Immutable, reference-counted snapshot of a process's installed seccomp
/// filter chain.
///
/// Cloning this handle is O(1) and allocation-free, allowing syscall entry and
/// `evaluate_seccomp()` to snapshot the chain under the PCB lock, drop both
/// the PCB lock and `PROCESS_TABLE.read()`, and interpret the filter chain
/// completely lock-free while concurrent `TSYNC` installs publish a new `Arc`.
#[derive(Debug, Clone)]
pub struct SeccompChainSnapshot {
    filters: SeccompChainArc,
}

impl SeccompChainSnapshot {
    /// Evaluate every filter in this immutable chain snapshot against a syscall.
    ///
    /// Returns the most restrictive verdict across all filters (breaking ties
    /// in favor of newer filters). Per Linux `SECCOMP_FILTER_FLAG_LOG`
    /// semantics, `should_log` is `false` for `Allow`, always `true` for
    /// `Kill` / `KillProcess` / `Log`, and set for `Errno` / `Trap` / `Trace` /
    /// `UserNotif` only when the winning filter itself carried
    /// `SeccompFlags::LOG`.
    pub fn evaluate_with_ip(
        &self,
        syscall_nr: u64,
        args: &[u64; 6],
        ip: u64,
        _log_violations: bool,
    ) -> SeccompVerdict {
        let mut result = SeccompVerdict::allow();

        for filter in self.filters.as_slice() {
            let action = filter.evaluate_with_ip(syscall_nr, args, ip);

            // Track the most restrictive action seen; break equal-severity ties
            // in favor of the newer (more recently installed) filter, matching Linux.
            if action.severity() >= result.action.severity() {
                let should_log = match action {
                    SeccompAction::Allow => false,
                    SeccompAction::Kill | SeccompAction::KillProcess | SeccompAction::Log => true,
                    SeccompAction::Errno(_)
                    | SeccompAction::Trap(_)
                    | SeccompAction::Trace(_)
                    | SeccompAction::UserNotif => filter.flags().contains(SeccompFlags::LOG),
                };
                result = SeccompVerdict {
                    action,
                    filter_id: filter.id,
                    notif_id: if matches!(action, SeccompAction::UserNotif) {
                        filter.notif_id
                    } else {
                        None
                    },
                    should_log,
                };
            }

            // Early exit on KillProcess (highest severity — can't be more restrictive).
            // Do NOT exit early on Kill (KillThread) because a newer stacked filter
            // may return KillProcess (severity 7 > 6).
            if matches!(result.action, SeccompAction::KillProcess) {
                break;
            }
        }

        result
    }

    /// Number of filters in this snapshot.
    #[inline]
    pub fn len(&self) -> usize {
        self.filters.len()
    }

    /// Returns `true` when this snapshot contains no filters.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[SeccompFilterArc] {
        self.filters.as_slice()
    }

    #[cfg(test)]
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.filters, &other.filters)
    }
}

// ============================================================================
// Syscall number constants are sourced from `crate::syscall_table`.
// ============================================================================
#[allow(unused_imports)]
pub(crate) use crate::syscall_table::*;

// ============================================================================
// Seccomp Actions
// ============================================================================

/// Action to take when a seccomp filter matches.
///
/// Actions have a severity ordering: KillProcess > Kill > Trap > Errno > UserNotif > Trace > Log > Allow.
/// When multiple filters are stacked, the most restrictive action wins (and among
/// equal-precedence actions, the newest filter wins, matching Linux).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeccompAction {
    /// Allow the syscall to proceed.
    Allow,
    /// Log the syscall but allow it.
    Log,
    /// Notify a tracer (`SECCOMP_RET_TRACE`); returns `ENOSYS` if untraced.
    Trace(u16),
    /// Delegate syscall decision to a user-space supervisor (`SECCOMP_RET_USER_NOTIF`).
    UserNotif,
    /// Return an error without executing the syscall.
    Errno(i32),
    /// Trigger a trap (SIGSYS with 16-bit `SECCOMP_RET_DATA` -> `si_errno`).
    Trap(u16),
    /// Kill the offending thread with SIGSYS (`SECCOMP_RET_KILL_THREAD`).
    Kill,
    /// Kill the entire thread group with SIGSYS (`SECCOMP_RET_KILL_PROCESS`).
    KillProcess,
}

impl SeccompAction {
    /// Get the severity level of this action (higher = more restrictive).
    #[inline]
    pub const fn severity(&self) -> u8 {
        match self {
            SeccompAction::Allow => 0,
            SeccompAction::Log => 1,
            SeccompAction::Trace(_) => 2,
            SeccompAction::UserNotif => 3,
            SeccompAction::Errno(_) => 4,
            SeccompAction::Trap(_) => 5,
            SeccompAction::Kill => 6,
            SeccompAction::KillProcess => 7,
        }
    }

    /// Check if this action is more restrictive than another.
    #[inline]
    pub fn more_restrictive_than(&self, other: &SeccompAction) -> bool {
        self.severity() > other.severity()
    }
}

impl Default for SeccompAction {
    fn default() -> Self {
        SeccompAction::Allow
    }
}

/// Result of evaluating a seccomp filter.
#[derive(Debug, Clone, Copy)]
pub struct SeccompVerdict {
    /// The action to take.
    pub action: SeccompAction,
    /// Filter ID that produced this verdict (for logging).
    pub filter_id: u64,
    /// Attached user-notification listener ID when `action == SeccompAction::UserNotif`.
    pub notif_id: Option<u64>,
    /// Whether this verdict should emit an audit record (`Kill`/`KillProcess`/`Log`,
    /// or non-`Allow` actions produced by a filter with `SeccompFlags::LOG`).
    pub should_log: bool,
}

impl SeccompVerdict {
    /// Create an allow verdict.
    #[inline]
    pub const fn allow() -> Self {
        Self {
            action: SeccompAction::Allow,
            filter_id: 0,
            notif_id: None,
            should_log: false,
        }
    }

    /// Create a kill verdict.
    #[inline]
    pub const fn kill(filter_id: u64) -> Self {
        Self {
            action: SeccompAction::Kill,
            filter_id,
            notif_id: None,
            should_log: true,
        }
    }

    /// Create an errno verdict.
    #[inline]
    pub const fn errno(errno: i32, filter_id: u64) -> Self {
        Self {
            action: SeccompAction::Errno(errno),
            filter_id,
            notif_id: None,
            should_log: false,
        }
    }
}

// ============================================================================
// BPF-like Instructions
// ============================================================================

/// BPF-like instruction for seccomp filters.
///
/// This is a simplified instruction set that provides:
/// - Load syscall arguments (read-only)
/// - Arithmetic and logical operations
/// - Comparisons with conditional jumps
/// - Return actions
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeccompInsn {
    /// Load syscall number into accumulator.
    LdSyscallNr,
    /// Load syscall argument (index 0-5) into accumulator.
    LdArg(u8),
    /// Load constant into accumulator.
    LdConst(u64),
    /// Bitwise AND accumulator with constant.
    And(u64),
    /// Bitwise OR accumulator with constant.
    Or(u64),
    /// Right shift accumulator by constant.
    Shr(u8),
    /// Jump if accumulator equals constant.
    JmpEq(u64, u8, u8), // (value, true_offset, false_offset)
    /// Jump if accumulator not equals constant.
    JmpNe(u64, u8, u8),
    /// Jump if accumulator less than constant.
    JmpLt(u64, u8, u8),
    /// Jump if accumulator less than or equal to constant.
    JmpLe(u64, u8, u8),
    /// Jump if accumulator greater than constant.
    JmpGt(u64, u8, u8),
    /// Jump if accumulator greater than or equal to constant.
    JmpGe(u64, u8, u8),
    /// Unconditional jump (relative offset).
    Jmp(u8),
    /// Return with action.
    Ret(SeccompAction),
}

/// Maximum program length to prevent DoS.
pub const MAX_INSNS: usize = 64;

/// Instruction bound for TRUSTED, kernel-generated filters
/// (`pledge_to_filter` / `strict_filter`).
///
/// `MAX_INSNS` (64) is a DoS guard for UNTRUSTED, user-supplied programs copied
/// in via `sys_seccomp` (arbitrary attacker-controlled length). It was wrongly
/// applied to in-kernel generators, whose length is a FIXED compile-time
/// function of the promise vocabulary (worst case `1 + 2*N + 1` with the full
/// deduped pledge union `N <= 48` → 98 insns), so a broad-but-legitimate pledge
/// set hit the 64 bound and the generator `.expect()`ed → kernel panic on valid
/// input. Decoupling the trusted bound keeps the untrusted DoS guard at 64 while
/// letting generators emit their (bounded) worst case. 256 leaves comfortable
/// headroom above 98 for future promise growth (enforced by the const-assert in
/// the seccomp crate's lib.rs).
pub const MAX_TRUSTED_INSNS: usize = 256;

/// Hard cap on the TOTAL number of BPF instructions across a
/// process's ENTIRE seccomp filter chain (all installed filters combined).
///
/// `MAX_INSNS` bounds a SINGLE native filter, and `seccomp(SET_MODE_FILTER)`
/// stacks filters (most-restrictive-wins) whose chain is evaluated on every
/// syscall. Without a chain-total bound a process could loop
/// `seccomp(SET_MODE_FILTER)` to grow the filter chain without limit
/// (kernel-heap exhaustion) and inflate per-syscall CPU cost.
///
/// NOTE: Filter chains are snapshotted via an immutable `SeccompChainSnapshot`
/// `Arc` and interpreted strictly AFTER releasing both `PROCESS_TABLE.read()`
/// and `proc.lock()`, so neither native (`MAX_FILTER_INSNS_TOTAL = 2048`) nor
/// Linux cBPF (`MAX_LINUX_FILTER_INSNS_TOTAL = 32768`) filter evaluation holds
/// process-table or PCB locks.
pub const MAX_FILTER_INSNS_TOTAL: usize = MAX_INSNS * 32; // = 2048

/// Fixed per-filter instruction penalty charged towards the cumulative chain
/// budget (`MAX_FILTER_INSNS_TOTAL` / `MAX_LINUX_FILTER_INSNS_TOTAL`),
/// matching Linux `kernel/seccomp.c`'s `len + 4` accounting.
pub const SECCOMP_FILTER_CHAIN_OVERHEAD: usize = 4;

// ============================================================================
// Seccomp Filter
// ============================================================================

bitflags! {
    /// Seccomp filter flags (matching Linux `uapi/linux/seccomp.h`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SeccompFlags: u32 {
        /// Synchronize filter across all threads in thread group (`SECCOMP_FILTER_FLAG_TSYNC`).
        const TSYNC = 1 << 0;
        /// Log non-allow actions (`SECCOMP_FILTER_FLAG_LOG`).
        const LOG = 1 << 1;
        /// Disable Speculative Store Bypass mitigation (`SECCOMP_FILTER_FLAG_SPEC_ALLOW`).
        const SPEC_ALLOW = 1 << 2;
        /// Create and return an `O_CLOEXEC` user-notification listener FD (`SECCOMP_FILTER_FLAG_NEW_LISTENER`).
        const NEW_LISTENER = 1 << 3;
        /// With `TSYNC`, return `-ESRCH` instead of positive failing TID (`SECCOMP_FILTER_FLAG_TSYNC_ESRCH`).
        const TSYNC_ESRCH = 1 << 4;
        /// Wait killable once notification is received by supervisor (`SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV`).
        const WAIT_KILLABLE_RECV = 1 << 5;
    }
}

/// Linux x86_64 cBPF instruction (`struct sock_filter`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LinuxSockFilter {
    /// Classic BPF opcode (`BPF_LD | BPF_W | BPF_ABS`, `BPF_JMP | BPF_JEQ | BPF_K`, etc.).
    pub code: u16,
    /// Jump offset when branch condition is true.
    pub jt: u8,
    /// Jump offset when branch condition is false.
    pub jf: u8,
    /// Multi-purpose 32-bit operand / immediate / offset.
    pub k: u32,
}

const _: () = assert!(size_of::<LinuxSockFilter>() == 8);

/// Maximum single Linux cBPF seccomp program length (`BPF_MAXINSNS`).
pub const LINUX_BPF_MAXINSNS: usize = 4096;

/// Maximum cumulative instructions across a process's seccomp filter chain when
/// Linux cBPF filters are present (matches Linux `MAX_INSNS_PER_PATH`).
pub const MAX_LINUX_FILTER_INSNS_TOTAL: usize = 32768;

/// Maximum number of stacked filters when Linux cBPF filters are present.
pub const MAX_LINUX_FILTER_CHAIN_DEPTH: usize = 64;

/// Maximum number of stacked native filters per process (matches Linux depth cap).
pub const MAX_NATIVE_FILTER_CHAIN_DEPTH: usize = 64;

/// Shared across all syscall numbers for one filter. Charge only executed
/// instructions so long programs with short dispatch paths remain eligible.
const FAST_ALLOW_STEP_BUDGET: usize = 512 * 256;

/// Linux `AUDIT_ARCH_X86_64` value stored at `seccomp_data.arch` (offset 4).
pub const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;

/// Linux `SECCOMP_RET_*` action mask & constants.
pub const SECCOMP_RET_ACTION_FULL: u32 = 0xffff_0000;
pub const SECCOMP_RET_DATA: u32 = 0x0000_ffff;
pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
pub const SECCOMP_RET_KILL_THREAD: u32 = 0x0000_0000;
pub const SECCOMP_RET_TRAP: u32 = 0x0003_0000;
pub const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
pub const SECCOMP_RET_USER_NOTIF: u32 = 0x7fc0_0000;
pub const SECCOMP_RET_TRACE: u32 = 0x7ff0_0000;
pub const SECCOMP_RET_LOG: u32 = 0x7ffc_0000;
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

/// Linux `MAX_ERRNO` clamp for `SECCOMP_RET_ERRNO`.
const SECCOMP_MAX_ERRNO: u32 = 4095;

/// Decode a Linux `SECCOMP_RET_*` 32-bit return value into a [`SeccompAction`].
///
/// Unknown action bits fail closed to [`SeccompAction::Kill`], matching Linux
/// `kernel/seccomp.c`.
#[inline]
pub fn decode_linux_seccomp_action(ret: u32) -> SeccompAction {
    match ret & SECCOMP_RET_ACTION_FULL {
        SECCOMP_RET_ALLOW => SeccompAction::Allow,
        SECCOMP_RET_LOG => SeccompAction::Log,
        SECCOMP_RET_ERRNO => {
            let err = (ret & SECCOMP_RET_DATA).min(SECCOMP_MAX_ERRNO) as i32;
            SeccompAction::Errno(err)
        }
        // Precedence matches Linux: ERRNO > USER_NOTIF > TRACE > LOG > ALLOW.
        SECCOMP_RET_USER_NOTIF => SeccompAction::UserNotif,
        SECCOMP_RET_TRACE => SeccompAction::Trace((ret & SECCOMP_RET_DATA) as u16),
        SECCOMP_RET_TRAP => SeccompAction::Trap((ret & SECCOMP_RET_DATA) as u16),
        SECCOMP_RET_KILL_THREAD => SeccompAction::Kill,
        SECCOMP_RET_KILL_PROCESS => SeccompAction::KillProcess,
        _ => SeccompAction::KillProcess,
    }
}

/// Internal backing program representation for a compiled [`SeccompFilter`].
#[derive(Debug)]
enum SeccompProgram {
    /// Nilix native 64-bit seccomp instruction stream (used by `strict_filter`,
    /// `pledge_to_filter`, and legacy `UserSeccompProg`).
    Native(Arc<Vec<SeccompInsn>>),
    /// Standard Linux 32-bit classic BPF (`struct sock_filter`) instruction stream.
    LinuxCbpf(Arc<Vec<LinuxSockFilter>>),
}

impl SeccompProgram {
    #[inline]
    fn len(&self) -> usize {
        match self {
            SeccompProgram::Native(v) => v.len(),
            SeccompProgram::LinuxCbpf(v) => v.len(),
        }
    }

    #[inline]
    fn is_linux_cbpf(&self) -> bool {
        matches!(self, SeccompProgram::LinuxCbpf(_))
    }
}

/// A compiled seccomp filter.
// The fields are PRIVATE so a `SeccompFilter` can ONLY be built
// via `new`/`new_trusted`/`new_linux_cbpf` (which run validation).
// Previously every field was `pub` and the struct is re-exported (lib.rs), so an
// out-of-crate caller could assemble a filter via a struct literal carrying an
// arbitrary `prog`, bypassing the MAX_INSNS validation entirely — voiding the
// `new_trusted` seal at the construction boundary. The two fields read
// out-of-crate (id, flags) are exposed through the `id()`/`flags()` accessors below.
#[derive(Debug)]
pub struct SeccompFilter {
    /// Default action when no rule matches.
    default_action: SeccompAction,
    /// BPF-like or Linux cBPF program.
    prog: SeccompProgram,
    /// Fast allow bitmap for common syscalls (syscall_nr < 512).
    /// If bit N is set, syscall N is unconditionally allowed.
    fast_allow: FastAllowSet,
    /// Unique filter ID (hash) for logging/dedup.
    id: u64,
    /// Filter flags.
    flags: SeccompFlags,
    /// Optional user-notification listener ID (`SECCOMP_FILTER_FLAG_NEW_LISTENER`).
    notif_id: Option<u64>,
    /// Complete lifetime charge for the program Vec backing and its Arc.
    _prog_heap_charge: Option<HeapCharge>,
}

static NOTIF_FILTER_DROP_HOOK: spin::Once<fn(u64)> = spin::Once::new();

/// Register a callback invoked when the last reference to a `SeccompFilter` with
/// an attached `SECCOMP_FILTER_FLAG_NEW_LISTENER` is dropped (all tracees exited).
pub fn register_notif_filter_drop_hook(hook: fn(u64)) {
    let _ = NOTIF_FILTER_DROP_HOOK.call_once(|| hook);
}

impl Drop for SeccompFilter {
    fn drop(&mut self) {
        if let Some(id) = self.notif_id {
            if let Some(hook) = NOTIF_FILTER_DROP_HOOK.get().copied() {
                hook(id);
            }
        }
    }
}

impl SeccompFilter {
    /// Create a new filter from a program.
    pub fn new(
        prog: Vec<SeccompInsn>,
        default_action: SeccompAction,
        flags: SeccompFlags,
    ) -> Result<Self, SeccompError> {
        Self::new_from_slice(&prog, default_action, flags)
    }

    /// Construct an admitted retained program from stack or
    /// caller-owned bytes. Admission precedes both Vec and Arc allocation.
    pub fn new_from_slice(
        prog: &[SeccompInsn],
        default_action: SeccompAction,
        flags: SeccompFlags,
    ) -> Result<Self, SeccompError> {
        validate_program(prog)?;
        Self::new_validated_from_slice(prog, default_action, flags)
    }

    /// Create a filter from a TRUSTED, kernel-generated program,
    /// validating its length against `MAX_TRUSTED_INSNS` instead of the
    /// untrusted `MAX_INSNS`. Use ONLY for in-kernel generators
    /// (`pledge_to_filter`, `strict_filter`) whose length is bounded by the
    /// fixed promise vocabulary; NEVER for user-supplied programs — those must
    /// use [`SeccompFilter::new`], which keeps the `MAX_INSNS` DoS guard.
    ///
    /// Sealed `pub(crate)` so the trusted/untrusted split is
    /// TYPE-enforced, not doc-convention: an out-of-crate caller (e.g. a future
    /// syscall path) physically cannot route a user-supplied program past the
    /// `MAX_INSNS` guard. All legitimate callers are this crate's generators
    /// (`deny_all_filter`, `strict_filter`, `pledge_to_filter`).
    pub(crate) fn new_trusted(
        prog: Vec<SeccompInsn>,
        default_action: SeccompAction,
        flags: SeccompFlags,
    ) -> Result<Self, SeccompError> {
        Self::new_trusted_from_slice(&prog, default_action, flags)
    }

    pub(crate) fn new_trusted_from_slice(
        prog: &[SeccompInsn],
        default_action: SeccompAction,
        flags: SeccompFlags,
    ) -> Result<Self, SeccompError> {
        validate_program_with_limit(prog, MAX_TRUSTED_INSNS)?;
        Self::new_validated_from_slice(prog, default_action, flags)
    }

    fn new_validated_from_slice(
        prog: &[SeccompInsn],
        default_action: SeccompAction,
        flags: SeccompFlags,
    ) -> Result<Self, SeccompError> {
        #[cfg(test)]
        {
            static TEST_ADMISSION: spin::Once<()> = spin::Once::new();
            TEST_ADMISSION.call_once(mm::publish_heap_budgets);
        }
        let arc_bytes =
            arc_charge_bytes::<Vec<SeccompInsn>>().map_err(|_| SeccompError::OutOfMemory)?;
        let vec_bytes =
            vec_charge_bytes::<SeccompInsn>(prog.len()).map_err(|_| SeccompError::OutOfMemory)?;
        let total = arc_bytes
            .checked_add(vec_bytes)
            .ok_or(SeccompError::OutOfMemory)?;
        let mut reservation = try_reserve_heap(HeapClass::CoreProcess, total)
            .map_err(|_| SeccompError::OutOfMemory)?;

        let mut owned = Vec::new();
        owned
            .try_reserve_exact(prog.len())
            .map_err(|_| SeccompError::OutOfMemory)?;
        let actual = arc_bytes
            .checked_add(
                vec_charge_bytes::<SeccompInsn>(owned.capacity())
                    .map_err(|_| SeccompError::OutOfMemory)?,
            )
            .ok_or(SeccompError::OutOfMemory)?;
        reservation
            .resize(actual)
            .map_err(|_| SeccompError::OutOfMemory)?;
        owned.extend_from_slice(prog);
        let owned = Arc::try_new(owned).map_err(|_| SeccompError::OutOfMemory)?;

        let fast_allow = compute_fast_allow(prog, default_action);
        let id = compute_filter_id(prog);
        let charge = reservation
            .commit()
            .map_err(|_| SeccompError::OutOfMemory)?;
        Ok(Self {
            default_action,
            prog: SeccompProgram::Native(owned),
            fast_allow,
            id,
            flags,
            notif_id: None,
            _prog_heap_charge: Some(charge),
        })
    }

    /// Construct and validate a standard Linux classic BPF (`struct sock_filter`)
    /// seccomp filter with heap admission under `HeapClass::CoreProcess`.
    pub fn new_linux_cbpf(
        prog: &[LinuxSockFilter],
        flags: SeccompFlags,
    ) -> Result<Self, SeccompError> {
        Self::new_linux_cbpf_from_reader(prog.len(), flags, |dst| {
            dst.copy_from_slice(prog);
            Ok(())
        })
    }

    /// Reserve `HeapClass::CoreProcess` capacity up front, populate a single
    /// admitted `Vec<LinuxSockFilter>` via `fill`, validate it, and build a
    /// [`SeccompFilter`] with zero uncharged allocations and zero duplicate copy.
    pub fn new_linux_cbpf_from_reader<F>(
        len: usize,
        flags: SeccompFlags,
        fill: F,
    ) -> Result<Self, SeccompError>
    where
        F: FnOnce(&mut [LinuxSockFilter]) -> Result<(), SeccompError>,
    {
        if len == 0 {
            return Err(SeccompError::NoTerminator);
        }
        if len > LINUX_BPF_MAXINSNS {
            return Err(SeccompError::ProgramTooLong);
        }
        #[cfg(test)]
        {
            static TEST_ADMISSION: spin::Once<()> = spin::Once::new();
            TEST_ADMISSION.call_once(mm::publish_heap_budgets);
        }
        let arc_bytes =
            arc_charge_bytes::<Vec<LinuxSockFilter>>().map_err(|_| SeccompError::OutOfMemory)?;
        let vec_bytes =
            vec_charge_bytes::<LinuxSockFilter>(len).map_err(|_| SeccompError::OutOfMemory)?;
        let total = arc_bytes
            .checked_add(vec_bytes)
            .ok_or(SeccompError::OutOfMemory)?;
        let mut reservation = try_reserve_heap(HeapClass::CoreProcess, total)
            .map_err(|_| SeccompError::OutOfMemory)?;

        let mut owned = Vec::new();
        owned
            .try_reserve_exact(len)
            .map_err(|_| SeccompError::OutOfMemory)?;
        let actual = arc_bytes
            .checked_add(
                vec_charge_bytes::<LinuxSockFilter>(owned.capacity())
                    .map_err(|_| SeccompError::OutOfMemory)?,
            )
            .ok_or(SeccompError::OutOfMemory)?;
        reservation
            .resize(actual)
            .map_err(|_| SeccompError::OutOfMemory)?;
        owned.resize(len, LinuxSockFilter::default());
        fill(&mut owned)?;
        validate_linux_cbpf(&owned)?;

        let fast_allow = compute_fast_allow_linux_cbpf(&owned);
        let id = compute_linux_cbpf_filter_id(&owned);
        let owned = Arc::try_new(owned).map_err(|_| SeccompError::OutOfMemory)?;
        let charge = reservation
            .commit()
            .map_err(|_| SeccompError::OutOfMemory)?;
        Ok(Self {
            default_action: SeccompAction::Kill,
            prog: SeccompProgram::LinuxCbpf(owned),
            fast_allow,
            id,
            flags,
            notif_id: None,
            _prog_heap_charge: Some(charge),
        })
    }

    /// True if this filter holds a standard Linux cBPF bytecode program.
    #[inline]
    pub fn is_linux_cbpf(&self) -> bool {
        self.prog.is_linux_cbpf()
    }

    pub(crate) fn program_id(prog: &[SeccompInsn]) -> u64 {
        compute_filter_id(prog)
    }

    /// Public accessors for the now-private sealed fields that
    /// out-of-crate code legitimately reads — `id` (seccomp-mode detection) and
    /// `flags` (the LOG bit). Read-only by construction; there is no setter, so
    /// the validated `prog`/`fast_allow` cannot be swapped after construction.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Filter flags (e.g. `SeccompFlags::LOG`).
    #[inline]
    pub fn flags(&self) -> SeccompFlags {
        self.flags
    }

    /// Attached user-notification listener ID, if installed with `NEW_LISTENER`.
    #[inline]
    pub fn notif_id(&self) -> Option<u64> {
        self.notif_id
    }

    /// Attach a user-notification listener ID prior to filter installation.
    #[inline]
    pub fn set_notif_id(&mut self, id: u64) {
        self.notif_id = Some(id);
    }

    /// Number of BPF instructions in this filter's validated program.
    #[inline]
    pub fn prog_len(&self) -> usize {
        self.prog.len()
    }

    /// Evaluate this filter against a syscall.
    ///
    /// A fast_allow bit proves that the executed path returns Allow for
    /// every argument vector and instruction pointer (INV-SEC-01).
    pub fn evaluate(&self, syscall_nr: u64, args: &[u64; 6]) -> SeccompAction {
        self.evaluate_with_ip(syscall_nr, args, 0)
    }

    /// Evaluate this filter against a syscall including user instruction pointer
    /// (`seccomp_data.instruction_pointer`).
    pub fn evaluate_with_ip(&self, syscall_nr: u64, args: &[u64; 6], ip: u64) -> SeccompAction {
        // Fast path: sound only under INV-SEC-01 (see compute_fast_allow*).
        if syscall_nr < 512 && self.fast_allow.get(syscall_nr as usize) {
            return SeccompAction::Allow;
        }
        match &self.prog {
            SeccompProgram::Native(prog) => {
                interpret_program(prog.as_slice(), self.default_action, syscall_nr, args)
            }
            SeccompProgram::LinuxCbpf(prog) => {
                interpret_linux_cbpf(prog.as_slice(), syscall_nr, args, ip)
            }
        }
    }

    /// test/oracle: true iff the install-time fast_allow bit is set.
    #[cfg(test)]
    pub fn fast_allows(&self, syscall_nr: u64) -> bool {
        syscall_nr < 512 && self.fast_allow.get(syscall_nr as usize)
    }
}

/// Single source of truth for seccomp BPF evaluation (no fast_allow).
///
/// The install-time guard can stop before executing an unprovable step.
fn interpret_program(
    prog: &[SeccompInsn],
    default_action: SeccompAction,
    syscall_nr: u64,
    args: &[u64; 6],
) -> SeccompAction {
    run_program(prog, default_action, syscall_nr, args, |_| true)
}

fn run_program(
    prog: &[SeccompInsn],
    default_action: SeccompAction,
    syscall_nr: u64,
    args: &[u64; 6],
    mut can_execute: impl FnMut(SeccompInsn) -> bool,
) -> SeccompAction {
    let mut acc: u64 = 0;
    let mut pc: usize = 0;

    while pc < prog.len() {
        let insn = prog[pc];
        if !can_execute(insn) {
            return SeccompAction::Kill;
        }
        match insn {
            SeccompInsn::LdSyscallNr => {
                acc = syscall_nr;
                pc += 1;
            }
            SeccompInsn::LdArg(idx) => {
                acc = if (idx as usize) < 6 {
                    args[idx as usize]
                } else {
                    0
                };
                pc += 1;
            }
            SeccompInsn::LdConst(val) => {
                acc = val;
                pc += 1;
            }
            SeccompInsn::And(val) => {
                acc &= val;
                pc += 1;
            }
            SeccompInsn::Or(val) => {
                acc |= val;
                pc += 1;
            }
            SeccompInsn::Shr(shift) => {
                let Some(shifted) = acc.checked_shr(shift as u32) else {
                    // defense in depth: trusted construction bugs must
                    // fail closed even if validation was accidentally bypassed.
                    return SeccompAction::Trap(0);
                };
                acc = shifted;
                pc += 1;
            }
            // All jump instructions must validate pc bounds
            // after increment. If pc escapes program bounds, fail-closed with Trap.
            SeccompInsn::JmpEq(val, t, f) => {
                pc += 1 + if acc == val { t as usize } else { f as usize };
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::JmpNe(val, t, f) => {
                pc += 1 + if acc != val { t as usize } else { f as usize };
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::JmpLt(val, t, f) => {
                pc += 1 + if acc < val { t as usize } else { f as usize };
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::JmpLe(val, t, f) => {
                pc += 1 + if acc <= val { t as usize } else { f as usize };
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::JmpGt(val, t, f) => {
                pc += 1 + if acc > val { t as usize } else { f as usize };
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::JmpGe(val, t, f) => {
                pc += 1 + if acc >= val { t as usize } else { f as usize };
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::Jmp(offset) => {
                pc += 1 + offset as usize;
                if pc >= prog.len() {
                    return SeccompAction::Trap(0);
                }
            }
            SeccompInsn::Ret(action) => {
                return action;
            }
        }
    }

    default_action
}

// ============================================================================
// Standard Linux 32-bit Classic BPF (cBPF) Validation & Interpreter
// ============================================================================

const CBPF_LD_IMM: u16 = 0x00;
const CBPF_LDX_IMM: u16 = 0x01;
const CBPF_ST: u16 = 0x02;
const CBPF_STX: u16 = 0x03;
const CBPF_LD_W_ABS: u16 = 0x20;
const CBPF_LD_MEM: u16 = 0x60;
const CBPF_LDX_MEM: u16 = 0x61;
const CBPF_LD_W_LEN: u16 = 0x80;
const CBPF_LDX_W_LEN: u16 = 0x81;

const CBPF_ALU_ADD_K: u16 = 0x04;
const CBPF_ALU_SUB_K: u16 = 0x14;
const CBPF_ALU_MUL_K: u16 = 0x24;
const CBPF_ALU_DIV_K: u16 = 0x34;
const CBPF_ALU_OR_K: u16 = 0x44;
const CBPF_ALU_AND_K: u16 = 0x54;
const CBPF_ALU_LSH_K: u16 = 0x64;
const CBPF_ALU_RSH_K: u16 = 0x74;
const CBPF_ALU_NEG: u16 = 0x84;
const CBPF_ALU_MOD_K: u16 = 0x94;
const CBPF_ALU_XOR_K: u16 = 0xa4;

const CBPF_ALU_ADD_X: u16 = 0x0c;
const CBPF_ALU_SUB_X: u16 = 0x1c;
const CBPF_ALU_MUL_X: u16 = 0x2c;
const CBPF_ALU_DIV_X: u16 = 0x3c;
const CBPF_ALU_OR_X: u16 = 0x4c;
const CBPF_ALU_AND_X: u16 = 0x5c;
const CBPF_ALU_LSH_X: u16 = 0x6c;
const CBPF_ALU_RSH_X: u16 = 0x7c;
const CBPF_ALU_MOD_X: u16 = 0x9c;
const CBPF_ALU_XOR_X: u16 = 0xac;

const CBPF_JMP_JA: u16 = 0x05;
const CBPF_JMP_JEQ_K: u16 = 0x15;
const CBPF_JMP_JGT_K: u16 = 0x25;
const CBPF_JMP_JGE_K: u16 = 0x35;
const CBPF_JMP_JSET_K: u16 = 0x45;
const CBPF_JMP_JEQ_X: u16 = 0x1d;
const CBPF_JMP_JGT_X: u16 = 0x2d;
const CBPF_JMP_JGE_X: u16 = 0x3d;
const CBPF_JMP_JSET_X: u16 = 0x4d;

const CBPF_RET_K: u16 = 0x06;
const CBPF_RET_A: u16 = 0x16;

const CBPF_MISC_TAX: u16 = 0x07;
const CBPF_MISC_TXA: u16 = 0x87;

/// Size of Linux `struct seccomp_data` in bytes (`nr` + `arch` + `ip` + `args[6]`).
const SECCOMP_DATA_SIZE: u32 = 64;

/// Validate a standard Linux cBPF seccomp program (`seccomp_check_filter`).
pub fn validate_linux_cbpf(prog: &[LinuxSockFilter]) -> Result<(), SeccompError> {
    if prog.is_empty() {
        return Err(SeccompError::NoTerminator);
    }
    if prog.len() > LINUX_BPF_MAXINSNS {
        return Err(SeccompError::ProgramTooLong);
    }

    for (i, insn) in prog.iter().enumerate() {
        match insn.code {
            CBPF_LD_W_ABS => {
                if insn.k >= SECCOMP_DATA_SIZE || (insn.k & 3) != 0 {
                    return Err(SeccompError::InvalidInstruction);
                }
            }
            CBPF_LD_W_LEN | CBPF_LDX_W_LEN | CBPF_LD_IMM | CBPF_LDX_IMM => {}
            CBPF_LD_MEM | CBPF_LDX_MEM | CBPF_ST | CBPF_STX => {
                if insn.k >= 16 {
                    return Err(SeccompError::InvalidInstruction);
                }
            }
            CBPF_ALU_DIV_K | CBPF_ALU_MOD_K => {
                if insn.k == 0 {
                    return Err(SeccompError::InvalidInstruction);
                }
            }
            CBPF_ALU_LSH_K | CBPF_ALU_RSH_K => {
                if insn.k >= 32 {
                    return Err(SeccompError::InvalidInstruction);
                }
            }
            CBPF_ALU_ADD_K | CBPF_ALU_SUB_K | CBPF_ALU_MUL_K | CBPF_ALU_OR_K | CBPF_ALU_AND_K
            | CBPF_ALU_NEG | CBPF_ALU_XOR_K | CBPF_ALU_ADD_X | CBPF_ALU_SUB_X | CBPF_ALU_MUL_X
            | CBPF_ALU_DIV_X | CBPF_ALU_OR_X | CBPF_ALU_AND_X | CBPF_ALU_LSH_X | CBPF_ALU_RSH_X
            | CBPF_ALU_MOD_X | CBPF_ALU_XOR_X => {}
            CBPF_JMP_JA => {
                let Some(target) = i
                    .checked_add(1)
                    .and_then(|n| n.checked_add(insn.k as usize))
                else {
                    return Err(SeccompError::InvalidJump);
                };
                if target >= prog.len() {
                    return Err(SeccompError::InvalidJump);
                }
            }
            CBPF_JMP_JEQ_K | CBPF_JMP_JGT_K | CBPF_JMP_JGE_K | CBPF_JMP_JSET_K | CBPF_JMP_JEQ_X
            | CBPF_JMP_JGT_X | CBPF_JMP_JGE_X | CBPF_JMP_JSET_X => {
                let true_target = i + 1 + insn.jt as usize;
                let false_target = i + 1 + insn.jf as usize;
                if true_target >= prog.len() || false_target >= prog.len() {
                    return Err(SeccompError::InvalidJump);
                }
            }
            CBPF_MISC_TAX | CBPF_MISC_TXA | CBPF_RET_K | CBPF_RET_A => {}
            _ => return Err(SeccompError::InvalidInstruction),
        }
    }

    // All jumps are strictly forward and in bounds, so requiring the last
    // instruction to be a RET proves every execution path terminates.
    match prog.last().map(|insn| insn.code) {
        Some(CBPF_RET_K | CBPF_RET_A) => Ok(()),
        _ => Err(SeccompError::NoTerminator),
    }
}

#[inline]
fn load_seccomp_data_word(offset: u32, syscall_nr: u64, args: &[u64; 6], ip: u64) -> Option<u32> {
    if offset >= SECCOMP_DATA_SIZE || (offset & 3) != 0 {
        return None;
    }
    match offset {
        0 => Some(syscall_nr as u32),
        4 => Some(AUDIT_ARCH_X86_64),
        8 => Some(ip as u32),
        12 => Some((ip >> 32) as u32),
        _ => {
            let rel = offset - 16;
            let idx = (rel / 8) as usize;
            let is_hi = (rel & 4) != 0;
            if is_hi {
                Some((args[idx] >> 32) as u32)
            } else {
                Some(args[idx] as u32)
            }
        }
    }
}

/// Interpret a validated standard Linux 32-bit classic BPF seccomp filter.
fn interpret_linux_cbpf(
    prog: &[LinuxSockFilter],
    syscall_nr: u64,
    args: &[u64; 6],
    ip: u64,
) -> SeccompAction {
    run_linux_cbpf(prog, syscall_nr, args, ip, |_| true)
}

fn run_linux_cbpf(
    prog: &[LinuxSockFilter],
    syscall_nr: u64,
    args: &[u64; 6],
    ip: u64,
    mut can_execute: impl FnMut(LinuxSockFilter) -> bool,
) -> SeccompAction {
    let mut a: u32 = 0;
    let mut x: u32 = 0;
    let mut mem = [0u32; 16];
    let mut pc: usize = 0;

    while pc < prog.len() {
        let insn = prog[pc];
        if !can_execute(insn) {
            return SeccompAction::Kill;
        }
        match insn.code {
            CBPF_LD_W_ABS => {
                let Some(word) = load_seccomp_data_word(insn.k, syscall_nr, args, ip) else {
                    return SeccompAction::Kill;
                };
                a = word;
                pc += 1;
            }
            CBPF_LD_W_LEN => {
                a = SECCOMP_DATA_SIZE;
                pc += 1;
            }
            CBPF_LDX_W_LEN => {
                x = SECCOMP_DATA_SIZE;
                pc += 1;
            }
            CBPF_LD_IMM => {
                a = insn.k;
                pc += 1;
            }
            CBPF_LDX_IMM => {
                x = insn.k;
                pc += 1;
            }
            CBPF_LD_MEM => {
                let Some(&val) = mem.get(insn.k as usize) else {
                    return SeccompAction::Kill;
                };
                a = val;
                pc += 1;
            }
            CBPF_LDX_MEM => {
                let Some(&val) = mem.get(insn.k as usize) else {
                    return SeccompAction::Kill;
                };
                x = val;
                pc += 1;
            }
            CBPF_ST => {
                let Some(slot) = mem.get_mut(insn.k as usize) else {
                    return SeccompAction::Kill;
                };
                *slot = a;
                pc += 1;
            }
            CBPF_STX => {
                let Some(slot) = mem.get_mut(insn.k as usize) else {
                    return SeccompAction::Kill;
                };
                *slot = x;
                pc += 1;
            }
            CBPF_ALU_ADD_K => {
                a = a.wrapping_add(insn.k);
                pc += 1;
            }
            CBPF_ALU_SUB_K => {
                a = a.wrapping_sub(insn.k);
                pc += 1;
            }
            CBPF_ALU_MUL_K => {
                a = a.wrapping_mul(insn.k);
                pc += 1;
            }
            CBPF_ALU_DIV_K => {
                if insn.k == 0 {
                    return SeccompAction::Kill;
                }
                a /= insn.k;
                pc += 1;
            }
            CBPF_ALU_OR_K => {
                a |= insn.k;
                pc += 1;
            }
            CBPF_ALU_AND_K => {
                a &= insn.k;
                pc += 1;
            }
            CBPF_ALU_LSH_K => {
                a = a.checked_shl(insn.k).unwrap_or(0);
                pc += 1;
            }
            CBPF_ALU_RSH_K => {
                a = a.checked_shr(insn.k).unwrap_or(0);
                pc += 1;
            }
            CBPF_ALU_NEG => {
                a = 0u32.wrapping_sub(a);
                pc += 1;
            }
            CBPF_ALU_MOD_K => {
                if insn.k == 0 {
                    return SeccompAction::Kill;
                }
                a %= insn.k;
                pc += 1;
            }
            CBPF_ALU_XOR_K => {
                a ^= insn.k;
                pc += 1;
            }
            CBPF_ALU_ADD_X => {
                a = a.wrapping_add(x);
                pc += 1;
            }
            CBPF_ALU_SUB_X => {
                a = a.wrapping_sub(x);
                pc += 1;
            }
            CBPF_ALU_MUL_X => {
                a = a.wrapping_mul(x);
                pc += 1;
            }
            CBPF_ALU_DIV_X => {
                if x == 0 {
                    return SeccompAction::Kill;
                }
                a /= x;
                pc += 1;
            }
            CBPF_ALU_OR_X => {
                a |= x;
                pc += 1;
            }
            CBPF_ALU_AND_X => {
                a &= x;
                pc += 1;
            }
            CBPF_ALU_LSH_X => {
                a = a.checked_shl(x).unwrap_or(0);
                pc += 1;
            }
            CBPF_ALU_RSH_X => {
                a = a.checked_shr(x).unwrap_or(0);
                pc += 1;
            }
            CBPF_ALU_MOD_X => {
                if x == 0 {
                    return SeccompAction::Kill;
                }
                a %= x;
                pc += 1;
            }
            CBPF_ALU_XOR_X => {
                a ^= x;
                pc += 1;
            }
            CBPF_JMP_JA => {
                let Some(next) = pc
                    .checked_add(1)
                    .and_then(|n| n.checked_add(insn.k as usize))
                else {
                    return SeccompAction::Kill;
                };
                if next >= prog.len() {
                    return SeccompAction::Kill;
                }
                pc = next;
            }
            CBPF_JMP_JEQ_K => {
                pc += 1 + if a == insn.k {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JGT_K => {
                pc += 1 + if a > insn.k {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JGE_K => {
                pc += 1 + if a >= insn.k {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JSET_K => {
                pc += 1 + if (a & insn.k) != 0 {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JEQ_X => {
                pc += 1 + if a == x {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JGT_X => {
                pc += 1 + if a > x {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JGE_X => {
                pc += 1 + if a >= x {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_JMP_JSET_X => {
                pc += 1 + if (a & x) != 0 {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
                if pc >= prog.len() {
                    return SeccompAction::Kill;
                }
            }
            CBPF_MISC_TAX => {
                x = a;
                pc += 1;
            }
            CBPF_MISC_TXA => {
                a = x;
                pc += 1;
            }
            CBPF_RET_K => {
                return decode_linux_seccomp_action(insn.k);
            }
            CBPF_RET_A => {
                return decode_linux_seccomp_action(a);
            }
            _ => return SeccompAction::Kill,
        }
    }

    SeccompAction::Kill
}

/// Shadow the interpreter's zero-initialized registers and scratch words.
/// Unknown values have placeholder bits in the interpreter. Never let those
/// bits decide control flow, including an implicit kill on division by zero.
#[derive(Default)]
struct CbpfTaint {
    a: bool,
    x: bool,
    mem: [bool; 16],
}

impl CbpfTaint {
    fn can_execute(&mut self, insn: LinuxSockFilter) -> bool {
        if insn.code == CBPF_LD_W_ABS && insn.k >= 8 {
            self.a = true;
            return true;
        }
        match insn.code {
            CBPF_LD_W_ABS | CBPF_LD_IMM | CBPF_LD_W_LEN => self.a = false,
            CBPF_LDX_IMM | CBPF_LDX_W_LEN => self.x = false,
            CBPF_MISC_TAX => self.x = self.a,
            CBPF_MISC_TXA => self.a = self.x,
            CBPF_ST | CBPF_STX | CBPF_LD_MEM | CBPF_LDX_MEM => {
                let Some(slot) = self.mem.get_mut(insn.k as usize) else {
                    return false;
                };
                match insn.code {
                    CBPF_ST => *slot = self.a,
                    CBPF_STX => *slot = self.x,
                    CBPF_LD_MEM => self.a = *slot,
                    _ => self.x = *slot,
                }
            }
            CBPF_ALU_DIV_X | CBPF_ALU_MOD_X if self.x => return false,
            CBPF_ALU_ADD_X | CBPF_ALU_SUB_X | CBPF_ALU_MUL_X | CBPF_ALU_DIV_X | CBPF_ALU_OR_X
            | CBPF_ALU_AND_X | CBPF_ALU_LSH_X | CBPF_ALU_RSH_X | CBPF_ALU_MOD_X
            | CBPF_ALU_XOR_X => self.a |= self.x,
            CBPF_ALU_ADD_K | CBPF_ALU_SUB_K | CBPF_ALU_MUL_K | CBPF_ALU_DIV_K | CBPF_ALU_OR_K
            | CBPF_ALU_AND_K | CBPF_ALU_LSH_K | CBPF_ALU_RSH_K | CBPF_ALU_NEG | CBPF_ALU_MOD_K
            | CBPF_ALU_XOR_K => {}
            CBPF_JMP_JEQ_K | CBPF_JMP_JGT_K | CBPF_JMP_JGE_K | CBPF_JMP_JSET_K | CBPF_RET_A => {
                return !self.a
            }
            CBPF_JMP_JEQ_X | CBPF_JMP_JGT_X | CBPF_JMP_JGE_X | CBPF_JMP_JSET_X => {
                return !self.a && !self.x;
            }
            CBPF_JMP_JA | CBPF_RET_K => {}
            _ => return false,
        }
        true
    }
}

fn compute_fast_allow_linux_cbpf(prog: &[LinuxSockFilter]) -> FastAllowSet {
    let mut set = FastAllowSet::empty();
    let mut steps = 0..FAST_ALLOW_STEP_BUDGET;
    // Kani substitutes one arbitrary nr in each of the two bitmap loops.
    for nr in 0u64..512 {
        if steps.is_empty() {
            break;
        }
        let mut taint = CbpfTaint::default();
        let action = run_linux_cbpf(prog, nr, &[0; 6], 0, |insn| {
            steps.next().is_some() && taint.can_execute(insn)
        });
        if action == SeccompAction::Allow {
            set.set(nr as usize);
        }
    }
    set
}

/// Domain-separated FNV-1a ID for Linux cBPF filters (never collides with native filter IDs).
fn compute_linux_cbpf_filter_id(prog: &[LinuxSockFilter]) -> u64 {
    #[inline]
    fn fnv_byte(hash: &mut u64, byte: u8) {
        *hash ^= byte as u64;
        *hash = hash.wrapping_mul(0x100000001b3);
    }

    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in b"cbpf:" {
        fnv_byte(&mut hash, b);
    }
    for insn in prog {
        for b in insn.code.to_le_bytes() {
            fnv_byte(&mut hash, b);
        }
        fnv_byte(&mut hash, insn.jt);
        fnv_byte(&mut hash, insn.jf);
        for b in insn.k.to_le_bytes() {
            fnv_byte(&mut hash, b);
        }
    }
    hash
}

// ============================================================================
// Fast Allow Bitmap
// ============================================================================

/// Bitmap for fast syscall allow checks.
///
/// INV-SEC-01: set a bit only for an explicit, input-independent Allow.
/// An inconclusive path or exhausted budget leaves the runtime check intact.
#[derive(Debug, Clone)]
pub struct FastAllowSet {
    /// 512 bits = 8 u64s
    bits: [u64; 8],
}

impl FastAllowSet {
    /// Create an empty set.
    pub const fn empty() -> Self {
        Self { bits: [0; 8] }
    }

    /// Set bit at index.
    pub fn set(&mut self, idx: usize) {
        if idx < 512 {
            self.bits[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    /// Get bit at index.
    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        if idx < 512 {
            (self.bits[idx / 64] >> (idx % 64)) & 1 != 0
        } else {
            false
        }
    }
}

impl Default for FastAllowSet {
    fn default() -> Self {
        Self::empty()
    }
}

// ============================================================================
// Pledge Promises
// ============================================================================

bitflags! {
    /// Pledge promise set (OpenBSD-style).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PledgePromises: u32 {
        /// Basic I/O: read, write, close, fstat, lseek, getpid, etc.
        const STDIO = 1 << 0;
        /// Read-only filesystem access: open(RD), stat, readdir.
        const RPATH = 1 << 1;
        /// Write filesystem access: open(WR|CREAT), write, rename, unlink.
        const WPATH = 1 << 2;
        /// Create files: open(O_CREAT), mkdir, mknod.
        const CPATH = 1 << 3;
        /// Temp files: tmpfile, unlink of temp.
        const TMPPATH = 1 << 4;
        /// Process operations: fork, clone, exec, wait, kill.
        const PROC = 1 << 5;
        /// Thread operations: clone(THREAD), futex.
        const THREAD = 1 << 6;
        /// Execute programs: exec*.
        const EXEC = 1 << 7;
        /// Unix sockets.
        const UNIX = 1 << 8;
        /// Internet sockets.
        const INET = 1 << 9;
        /// DNS resolution.
        const DNS = 1 << 10;
        /// Change file attributes: chmod, chown, utime.
        const FATTR = 1 << 11;
        /// Get/set resource limits: getrlimit, setrlimit.
        const RLIMIT = 1 << 12;
        /// Get current time.
        const TIME = 1 << 13;
        /// Send signals to own process group.
        const SENDSIG = 1 << 14;
        /// Ptrace (for debuggers).
        const PTRACE = 1 << 15;
        /// Memory mapping with EXEC.
        const PROT_EXEC = 1 << 16;
        /// Virtual memory: mmap, mprotect, munmap.
        const VM = 1 << 17;
    }
}

impl PledgePromises {
    /// Parse promise string (space-separated).
    pub fn parse(s: &str) -> Result<Self, SeccompError> {
        let mut promises = PledgePromises::empty();
        for word in s.split_whitespace() {
            match word {
                "stdio" => promises |= PledgePromises::STDIO,
                "rpath" => promises |= PledgePromises::RPATH,
                "wpath" => promises |= PledgePromises::WPATH,
                "cpath" => promises |= PledgePromises::CPATH,
                "tmppath" => promises |= PledgePromises::TMPPATH,
                "proc" => promises |= PledgePromises::PROC,
                "thread" => promises |= PledgePromises::THREAD,
                "exec" => promises |= PledgePromises::EXEC,
                "unix" => promises |= PledgePromises::UNIX,
                "inet" => promises |= PledgePromises::INET,
                "dns" => promises |= PledgePromises::DNS,
                "fattr" => promises |= PledgePromises::FATTR,
                "rlimit" => promises |= PledgePromises::RLIMIT,
                "time" => promises |= PledgePromises::TIME,
                "sendsig" => promises |= PledgePromises::SENDSIG,
                "ptrace" => promises |= PledgePromises::PTRACE,
                "prot_exec" => promises |= PledgePromises::PROT_EXEC,
                "vm" => promises |= PledgePromises::VM,
                _ => return Err(SeccompError::InvalidPromise),
            }
        }
        Ok(promises)
    }
}

/// Pledge state for a process.
#[derive(Debug, Clone)]
pub struct PledgeState {
    /// Current active promises.
    pub promises: PledgePromises,
    /// Promises to apply after exec (if Some).
    pub exec_promises: Option<PledgePromises>,
}

impl PledgeState {
    /// Create a new pledge state with given promises.
    pub fn new(promises: PledgePromises) -> Self {
        Self {
            promises,
            exec_promises: None,
        }
    }

    /// Check if a syscall is allowed by current promises.
    pub fn allows(&self, syscall_nr: u64, args: &[u64; 6]) -> bool {
        promise_allows_syscall(self.promises, syscall_nr, args)
    }
}

// ============================================================================
// Seccomp State
// ============================================================================

/// Per-process seccomp state.
#[derive(Debug)]
pub struct SeccompState {
    /// Immutable `Arc` snapshot of the stacked filter chain (evaluated in order,
    /// most restrictive wins).
    ///
    /// PRIVATE so the only way to grow the chain is through `try_add_prepared` /
    /// `add_filter`, which enforces `MAX_FILTER_INSNS_TOTAL` /
    /// `MAX_LINUX_FILTER_INSNS_TOTAL` (including `SECCOMP_FILTER_CHAIN_OVERHEAD`)
    /// and publishes a fresh immutable `SeccompChainSnapshot`. Syscall entry
    /// clones this `Arc` under the PCB lock and interprets it strictly outside
    /// both `PROCESS_TABLE.read()` and `proc.lock()`.
    chain: Option<SeccompChainSnapshot>,
    /// PR_SET_NO_NEW_PRIVS flag.
    pub no_new_privs: bool,
    /// Log all violations.
    pub log_violations: bool,
}

impl SeccompState {
    /// Create empty seccomp state.
    pub fn new() -> Self {
        Self {
            chain: None,
            no_new_privs: false,
            log_violations: false,
        }
    }

    /// Cheap O(1), allocation-free clone of the immutable filter-chain snapshot
    /// so callers can evaluate filters after dropping `PROCESS_TABLE` and PCB locks.
    #[inline]
    pub fn snapshot_chain(&self) -> Option<SeccompChainSnapshot> {
        self.chain.clone()
    }

    /// Evaluate all filters against a syscall.
    ///
    /// Returns the most restrictive verdict across all filters.
    /// Severity ordering: Kill > Trap > Errno > Log > Allow.
    pub fn evaluate(&self, syscall_nr: u64, args: &[u64; 6]) -> SeccompVerdict {
        self.evaluate_with_ip(syscall_nr, args, 0)
    }

    /// Evaluate all filters against a syscall including user instruction pointer.
    pub fn evaluate_with_ip(&self, syscall_nr: u64, args: &[u64; 6], ip: u64) -> SeccompVerdict {
        match &self.chain {
            Some(chain) => chain.evaluate_with_ip(syscall_nr, args, ip, false),
            None => SeccompVerdict::allow(),
        }
    }

    // Fallible filter addition. The old infallible push + Arc::new
    // could panic under OOM when a user installs many seccomp filters.
    //
    // Enforce the per-process TOTAL-instruction cap (plus per-filter overhead
    // penalty, matching Linux) BEFORE committing the filter, so the chain can
    // never grow without bound (heap DoS) and per-syscall CPU cost stays bounded.
    // `Err(())` maps to ENOMEM at both call sites.
    pub fn add_filter(&mut self, filter: SeccompFilter) -> Result<(), ()> {
        let prepared = PreparedSeccompFilter::try_new(filter)?;
        self.try_add_prepared(prepared).map(|_| ()).map_err(|_| ())
    }

    /// Fallible filter insertion taking a pre-allocated [`PreparedSeccompFilter`].
    ///
    /// On success, publishes a new immutable [`SeccompChainSnapshot`] and returns
    /// the previous snapshot (`Option<SeccompChainSnapshot>`) so the caller can
    /// drop it (or restore it on rollback) strictly outside any held `Process`
    /// spinlock. On failure, returns the untouched `PreparedSeccompFilter` so it
    /// is never dropped while a `Process` spinlock is held.
    pub fn try_add_prepared(
        &mut self,
        prepared_filter: PreparedSeccompFilter,
    ) -> Result<Option<SeccompChainSnapshot>, PreparedSeccompFilter> {
        let filter_arc = prepared_filter.0;
        let existing = self.filters();
        let has_linux_cbpf =
            filter_arc.is_linux_cbpf() || existing.iter().any(|f| f.is_linux_cbpf());
        let max_depth = if has_linux_cbpf {
            MAX_LINUX_FILTER_CHAIN_DEPTH
        } else {
            MAX_NATIVE_FILTER_CHAIN_DEPTH
        };
        if existing.len() >= max_depth {
            return Err(PreparedSeccompFilter(filter_arc));
        }
        let max_total = if has_linux_cbpf {
            MAX_LINUX_FILTER_INSNS_TOTAL
        } else {
            MAX_FILTER_INSNS_TOTAL
        };
        // Linux `seccomp_check_filter` charges `+SECCOMP_FILTER_CHAIN_OVERHEAD`
        // (4) only for each *existing* filter in the chain, not the incoming one.
        let current_total: usize = existing
            .iter()
            .map(|f| f.prog_len().saturating_add(SECCOMP_FILTER_CHAIN_OVERHEAD))
            .fold(0usize, usize::saturating_add);
        let added_cost = filter_arc.prog_len();
        if current_total.saturating_add(added_cost) > max_total {
            return Err(PreparedSeccompFilter(filter_arc));
        }

        // Pre-reserve the `AdmittedVec` and the `SeccompArcAllocator` charge for
        // the new immutable chain BEFORE moving `filter_arc` into the vector so
        // an OOM failure can always return `PreparedSeccompFilter(filter_arc)`
        // without dropping `filter_arc` under the caller's PCB lock.
        let mut next = AdmittedVec::new(HeapClass::CoreProcess);
        let prepared_cap = match next.prepare_capacity_for(existing.len() + 1) {
            Ok(p) => p,
            Err(_) => return Err(PreparedSeccompFilter(filter_arc)),
        };
        if let Some(prepared_cap) = prepared_cap {
            if next.install_prepared(prepared_cap).is_err() {
                return Err(PreparedSeccompFilter(filter_arc));
            }
        }
        let Ok(arc_bytes) = arc_charge_bytes::<AdmittedVec<SeccompFilterArc>>() else {
            return Err(PreparedSeccompFilter(filter_arc));
        };
        let Ok(reservation) = try_reserve_heap(HeapClass::CoreProcess, arc_bytes) else {
            return Err(PreparedSeccompFilter(filter_arc));
        };
        let Ok(charge) = reservation.commit() else {
            return Err(PreparedSeccompFilter(filter_arc));
        };
        let allocator = match SeccompArcAllocator::try_install(charge) {
            Ok(a) => a,
            Err(charge) => {
                drop(charge);
                return Err(PreparedSeccompFilter(filter_arc));
            }
        };

        for f in existing {
            if next.push_reserved(Arc::clone(f)).is_err() {
                allocator.cancel_failed_allocation();
                return Err(PreparedSeccompFilter(filter_arc));
            }
        }
        // Hold a backup clone while moving `filter_arc` into `next` so even if
        // `Arc::try_new_in` fails and drops `next`, `filter_arc`'s refcount
        // stays >= 1 and `SeccompFilter::drop` never runs under a PCB lock.
        let filter_backup = Arc::clone(&filter_arc);
        if next.push_reserved(filter_arc).is_err() {
            allocator.cancel_failed_allocation();
            return Err(PreparedSeccompFilter(filter_backup));
        }
        match Arc::try_new_in(next, allocator) {
            Ok(filters) => {
                // `filters` now holds a strong reference; dropping `filter_backup`
                // only decrements refcount from 2 to 1 (never runs Drop).
                drop(filter_backup);
                let prev = self.chain.replace(SeccompChainSnapshot { filters });
                Ok(prev)
            }
            Err(_) => {
                allocator.cancel_failed_allocation();
                Err(PreparedSeccompFilter(filter_backup))
            }
        }
    }

    /// Restore a previously captured `(chain, no_new_privs, log_violations)`
    /// state on install/TSYNC rollback, returning the replaced chain snapshot
    /// so the caller drops it strictly outside any PCB lock.
    pub fn restore_snapshot(
        &mut self,
        prev_chain: Option<SeccompChainSnapshot>,
        prev_no_new_privs: bool,
        prev_log_violations: bool,
    ) -> Option<SeccompChainSnapshot> {
        let replaced = core::mem::replace(&mut self.chain, prev_chain);
        self.no_new_privs = prev_no_new_privs;
        self.log_violations = prev_log_violations;
        replaced
    }

    /// Extract all installed filters into a separate `SeccompState` (preserving
    /// `no_new_privs` and `log_violations` on `self`) so callers can drop them
    /// outside a held `Process` lock (e.g. on `do_exit` / `terminate_process`).
    pub fn take_filters(&mut self) -> Self {
        Self {
            chain: self.chain.take(),
            no_new_privs: false,
            log_violations: false,
        }
    }

    /// Returns `true` iff `self`'s filter stack is a prefix (ancestor) of `target`'s stack,
    /// matching Linux `kernel/seccomp.c:is_ancestor()` via exact `Arc::ptr_eq` identity so
    /// FNV-1a hash collisions or flag differences can never spoof `TSYNC` ancestry.
    pub fn is_ancestor_of(&self, target: &Self) -> bool {
        let mine = self.filters();
        let theirs = target.filters();
        if mine.len() > theirs.len() {
            return false;
        }
        mine.iter()
            .zip(theirs.iter())
            .all(|(a, b)| Arc::ptr_eq(a, b))
    }

    /// Return `true` if any filter in this chain currently carries a listener ID
    /// for which `is_live(id)` returns `true`.
    pub fn has_live_listener<F: FnMut(u64) -> bool>(&self, mut is_live: F) -> bool {
        self.filters()
            .iter()
            .filter_map(|f| f.notif_id)
            .any(&mut is_live)
    }

    /// Synchronize `self` to match `source`'s immutable filter chain snapshot
    /// (for `SECCOMP_FILTER_FLAG_TSYNC`).
    ///
    /// Allocation-free and O(1): replaces `self.chain` with an `Arc::clone` of
    /// `source.chain` and returns the previous snapshot so callers can drop it
    /// (or restore it on rollback) strictly outside PCB locks.
    /// Caller must verify `self.is_ancestor_of(source)` before invoking.
    pub fn sync_from(&mut self, source: &Self) -> Result<Option<SeccompChainSnapshot>, ()> {
        if !self.is_ancestor_of(source) {
            return Err(());
        }
        let prev = core::mem::replace(&mut self.chain, source.chain.clone());
        self.no_new_privs = true;
        if source.log_violations {
            self.log_violations = true;
        }
        Ok(prev)
    }

    /// Check if any filters are active.
    pub fn has_filters(&self) -> bool {
        self.chain.as_ref().is_some_and(|c| !c.is_empty())
    }

    /// Read-only view of the installed filter chain. The backing immutable
    /// snapshot is private so the only mutation path is `try_add_prepared` /
    /// `add_filter`, which enforces the cumulative instruction budget.
    #[inline]
    pub(crate) fn filters(&self) -> &[SeccompFilterArc] {
        self.chain
            .as_ref()
            .map_or(&[], SeccompChainSnapshot::as_slice)
    }

    /// Number of installed filters without exposing the ownership-bearing Arc.
    #[inline]
    pub fn filter_count(&self) -> usize {
        self.filters().len()
    }

    /// ID of the only filter, if the chain contains exactly one entry.
    #[inline]
    pub fn single_filter_id(&self) -> Option<u64> {
        let filters = self.filters();
        if filters.len() == 1 {
            filters.first().map(|filter| filter.id())
        } else {
            None
        }
    }

    /// O(1), allocation-free clone for fork/clone and TSYNC snapshots.
    pub fn try_clone(&self) -> Result<Self, ()> {
        Ok(Self {
            chain: self.chain.clone(),
            no_new_privs: self.no_new_privs,
            log_violations: self.log_violations,
        })
    }
}

impl Default for SeccompState {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Errors
// ============================================================================

/// Seccomp errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeccompError {
    /// Program is too long.
    ProgramTooLong,
    /// Program has invalid instruction.
    InvalidInstruction,
    /// Program has out-of-bounds jump.
    InvalidJump,
    /// Program doesn't terminate with RET.
    NoTerminator,
    /// Program accesses invalid argument index.
    InvalidArgIndex,
    /// Invalid pledge promise string.
    InvalidPromise,
    /// Retained filter storage could not be admitted or allocated.
    OutOfMemory,
    /// Operation not permitted (no_new_privs).
    NotPermitted,
    /// Memory fault copying from user.
    Fault,
}

impl fmt::Display for SeccompError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SeccompError::ProgramTooLong => write!(f, "seccomp: program too long"),
            SeccompError::InvalidInstruction => write!(f, "seccomp: invalid instruction"),
            SeccompError::InvalidJump => write!(f, "seccomp: invalid jump"),
            SeccompError::NoTerminator => write!(f, "seccomp: program doesn't terminate"),
            SeccompError::InvalidArgIndex => write!(f, "seccomp: invalid argument index"),
            SeccompError::InvalidPromise => write!(f, "seccomp: invalid pledge promise"),
            SeccompError::OutOfMemory => write!(f, "seccomp: out of memory"),
            SeccompError::NotPermitted => write!(f, "seccomp: operation not permitted"),
            SeccompError::Fault => write!(f, "seccomp: memory fault"),
        }
    }
}

// ============================================================================
// Validation and Helpers
// ============================================================================

/// Validate a seccomp program.
///
/// # Security
///
/// Jump targets must be strictly less than prog.len() to ensure they
/// land on a valid instruction. Allowing target == prog.len() enables
/// policy bypass by falling through to the default action.
fn validate_program(prog: &[SeccompInsn]) -> Result<(), SeccompError> {
    validate_program_with_limit(prog, MAX_INSNS)
}

/// Validate a program against a caller-chosen instruction limit so
/// trusted kernel generators can validate against `MAX_TRUSTED_INSNS` while the
/// untrusted `sys_seccomp` path keeps the `MAX_INSNS` DoS guard. All other
/// checks (terminator, jump-target bounds, argument indices) are identical.
fn validate_program_with_limit(prog: &[SeccompInsn], max_insns: usize) -> Result<(), SeccompError> {
    if prog.is_empty() {
        return Err(SeccompError::NoTerminator);
    }
    if prog.len() > max_insns {
        return Err(SeccompError::ProgramTooLong);
    }

    // Check for valid argument indices and jump targets
    for (i, insn) in prog.iter().enumerate() {
        match insn {
            SeccompInsn::LdArg(idx) if *idx >= 6 => {
                return Err(SeccompError::InvalidArgIndex);
            }
            SeccompInsn::Shr(shift) if *shift >= 64 => {
                return Err(SeccompError::InvalidInstruction);
            }
            SeccompInsn::JmpEq(_, t, f)
            | SeccompInsn::JmpNe(_, t, f)
            | SeccompInsn::JmpLt(_, t, f)
            | SeccompInsn::JmpLe(_, t, f)
            | SeccompInsn::JmpGt(_, t, f)
            | SeccompInsn::JmpGe(_, t, f) => {
                let true_target = i + 1 + *t as usize;
                let false_target = i + 1 + *f as usize;
                // Use >= instead of > to prevent jumping past program end
                if true_target >= prog.len() || false_target >= prog.len() {
                    return Err(SeccompError::InvalidJump);
                }
            }
            SeccompInsn::Jmp(offset) => {
                let target = i + 1 + *offset as usize;
                // Use >= instead of > to prevent jumping past program end
                if target >= prog.len() {
                    return Err(SeccompError::InvalidJump);
                }
            }
            _ => {}
        }
    }

    // All jumps are forward and in bounds. Requiring the last instruction to
    // return therefore proves every path terminates, rather than accepting an
    // early RET beside a reachable fall-through to the caller's default action.
    if !matches!(prog.last(), Some(SeccompInsn::Ret(_))) {
        return Err(SeccompError::NoTerminator);
    }

    Ok(())
}

fn program_reads_args(prog: &[SeccompInsn]) -> bool {
    prog.iter().any(|i| matches!(i, SeccompInsn::LdArg(_)))
}

/// Follow the actual native dispatch path, including earlier overlapping
/// rules. Only a fresh constant or syscall load clears argument taint.
fn compute_fast_allow(prog: &[SeccompInsn], default_action: SeccompAction) -> FastAllowSet {
    use SeccompInsn::*;

    let mut set = FastAllowSet::empty();
    if !matches!(prog.last(), Some(Ret(_))) {
        return set;
    }
    // Argument-free programs need only the step counter. Otherwise track
    // the accumulator on each path, starting with the known initial zero.
    let initial_taint = if prog.is_empty() || program_reads_args(prog) {
        Some(false)
    } else {
        None
    };
    let mut steps = 0..FAST_ALLOW_STEP_BUDGET;
    for nr in 0u64..512 {
        if steps.is_empty() {
            break;
        }
        let mut taint = initial_taint;
        let action = run_program(prog, default_action, nr, &[0; 6], |insn| {
            if steps.next().is_none() {
                return false;
            }
            let Some(tainted) = &mut taint else {
                return true;
            };
            match insn {
                LdSyscallNr | LdConst(_) => *tainted = false,
                LdArg(_) => *tainted = true,
                And(_) | Or(_) | Shr(_) | Jmp(_) | Ret(_) => {}
                JmpEq(..) | JmpNe(..) | JmpLt(..) | JmpLe(..) | JmpGt(..) | JmpGe(..) => {
                    return !*tainted;
                }
            }
            true
        });
        if action == SeccompAction::Allow {
            set.set(nr as usize);
        }
    }
    set
}

/// Compute filter ID from program.
///
/// Uses structured field hashing instead of raw enum byte slicing
/// to avoid undefined behavior from uninitialized padding bytes.
fn compute_filter_id(prog: &[SeccompInsn]) -> u64 {
    /// FNV-1a byte fold
    #[inline]
    fn fnv_byte(hash: &mut u64, byte: u8) {
        *hash ^= byte as u64;
        *hash = hash.wrapping_mul(0x100000001b3);
    }

    #[inline]
    fn fnv_u64(hash: &mut u64, v: u64) {
        for b in v.to_le_bytes() {
            fnv_byte(hash, b);
        }
    }

    #[inline]
    fn fnv_i32(hash: &mut u64, v: i32) {
        for b in v.to_le_bytes() {
            fnv_byte(hash, b);
        }
    }

    fn hash_action(hash: &mut u64, action: SeccompAction) {
        match action {
            SeccompAction::Allow => fnv_byte(hash, 0),
            SeccompAction::Log => fnv_byte(hash, 1),
            SeccompAction::Trace(data) => {
                fnv_byte(hash, 5);
                for b in data.to_le_bytes() {
                    fnv_byte(hash, b);
                }
            }
            SeccompAction::UserNotif => fnv_byte(hash, 6),
            SeccompAction::Errno(e) => {
                fnv_byte(hash, 2);
                fnv_i32(hash, e);
            }
            SeccompAction::Trap(data) => {
                fnv_byte(hash, 3);
                for b in data.to_le_bytes() {
                    fnv_byte(hash, b);
                }
            }
            SeccompAction::Kill => fnv_byte(hash, 4),
            SeccompAction::KillProcess => fnv_byte(hash, 7),
        }
    }

    let mut hash: u64 = 0xcbf29ce484222325;

    for insn in prog {
        match *insn {
            SeccompInsn::LdSyscallNr => fnv_byte(&mut hash, 0),
            SeccompInsn::LdArg(idx) => {
                fnv_byte(&mut hash, 1);
                fnv_byte(&mut hash, idx);
            }
            SeccompInsn::LdConst(v) => {
                fnv_byte(&mut hash, 2);
                fnv_u64(&mut hash, v);
            }
            SeccompInsn::And(v) => {
                fnv_byte(&mut hash, 3);
                fnv_u64(&mut hash, v);
            }
            SeccompInsn::Or(v) => {
                fnv_byte(&mut hash, 4);
                fnv_u64(&mut hash, v);
            }
            SeccompInsn::Shr(s) => {
                fnv_byte(&mut hash, 5);
                fnv_byte(&mut hash, s);
            }
            SeccompInsn::JmpEq(v, t, f) => {
                fnv_byte(&mut hash, 6);
                fnv_u64(&mut hash, v);
                fnv_byte(&mut hash, t);
                fnv_byte(&mut hash, f);
            }
            SeccompInsn::JmpNe(v, t, f) => {
                fnv_byte(&mut hash, 7);
                fnv_u64(&mut hash, v);
                fnv_byte(&mut hash, t);
                fnv_byte(&mut hash, f);
            }
            SeccompInsn::JmpLt(v, t, f) => {
                fnv_byte(&mut hash, 8);
                fnv_u64(&mut hash, v);
                fnv_byte(&mut hash, t);
                fnv_byte(&mut hash, f);
            }
            SeccompInsn::JmpLe(v, t, f) => {
                fnv_byte(&mut hash, 9);
                fnv_u64(&mut hash, v);
                fnv_byte(&mut hash, t);
                fnv_byte(&mut hash, f);
            }
            SeccompInsn::JmpGt(v, t, f) => {
                fnv_byte(&mut hash, 10);
                fnv_u64(&mut hash, v);
                fnv_byte(&mut hash, t);
                fnv_byte(&mut hash, f);
            }
            SeccompInsn::JmpGe(v, t, f) => {
                fnv_byte(&mut hash, 11);
                fnv_u64(&mut hash, v);
                fnv_byte(&mut hash, t);
                fnv_byte(&mut hash, f);
            }
            SeccompInsn::Jmp(off) => {
                fnv_byte(&mut hash, 12);
                fnv_byte(&mut hash, off);
            }
            SeccompInsn::Ret(action) => {
                fnv_byte(&mut hash, 13);
                hash_action(&mut hash, action);
            }
        }
    }

    hash
}

/// Check if a pledge promise set allows a syscall (N2.0b: driven directly from
/// `crate::syscall_table::SYSCALL_TABLE`).
///
/// Membership is resolved from the same single table that generates
/// `pledge_syscall_list()` / `pledge_to_filter()`, eliminating R150-3 BPF vs.
/// semantic divergence by construction. Entries marked `PledgePolicy::Guarded`
/// additionally enforce argument-sensitive checks (`open`/`openat` flags,
/// `mmap`/`mprotect` `PROT_EXEC`, `clone` flags).
fn promise_allows_syscall(promises: PledgePromises, syscall_nr: u64, args: &[u64; 6]) -> bool {
    use crate::syscall_table::PledgePolicy;

    let Some(spec) = crate::syscall_table::lookup(syscall_nr) else {
        return false;
    };

    match spec.pledge {
        PledgePolicy::Always => true,
        PledgePolicy::Promises(bits) => promises.intersects(bits),
        PledgePolicy::Guarded(bits) => {
            if !promises.intersects(bits) {
                return false;
            }
            check_guarded_syscall_args(promises, syscall_nr, args)
        }
        PledgePolicy::Unpledged | PledgePolicy::PrivateNeverPledged => false,
    }
}

/// Argument-sensitive semantic checks for `PledgePolicy::Guarded` syscalls.
fn check_guarded_syscall_args(promises: PledgePromises, syscall_nr: u64, args: &[u64; 6]) -> bool {
    // File open flag bits (must match VFS)
    const O_ACCMODE: u64 = 0x3;
    const O_RDONLY: u64 = 0x0;
    const O_WRONLY: u64 = 0x1;
    const O_RDWR: u64 = 0x2;
    const O_CREAT: u64 = 0o100;
    const O_TRUNC: u64 = 0o1000;
    const O_APPEND: u64 = 0o2000;

    // Memory protection flags
    const PROT_EXEC: i32 = 0x4;

    // Clone flags
    const CLONE_NEWTIME: u64 = 0x0000_0080;
    const CLONE_VM: u64 = 0x0000_0100;
    const CLONE_SIGHAND: u64 = 0x0000_0800;
    const CLONE_THREAD: u64 = 0x0001_0000;
    const CLONE_NEWNS: u64 = 0x0002_0000;
    const CLONE_NEWCGROUP: u64 = 0x0200_0000;
    const CLONE_NEWUTS: u64 = 0x0400_0000;
    const CLONE_NEWIPC: u64 = 0x0800_0000;
    const CLONE_NEWUSER: u64 = 0x1000_0000;
    const CLONE_NEWPID: u64 = 0x2000_0000;
    const CLONE_NEWNET: u64 = 0x4000_0000;
    const NS_DISALLOWED: u64 = CLONE_NEWTIME
        | CLONE_NEWNS
        | CLONE_NEWCGROUP
        | CLONE_NEWUTS
        | CLONE_NEWIPC
        | CLONE_NEWUSER
        | CLONE_NEWPID
        | CLONE_NEWNET;
    const THREAD_REQUIRED: u64 = CLONE_THREAD | CLONE_VM | CLONE_SIGHAND;

    match syscall_nr {
        SYS_OPEN | SYS_OPENAT => {
            let flags = if syscall_nr == SYS_OPEN {
                args[1]
            } else {
                args[2]
            };
            let accmode = flags & O_ACCMODE;
            // Reject invalid O_ACCMODE (3) fail-closed.
            if accmode == O_ACCMODE {
                return false;
            }
            const O_PATH: u64 = 0o10000000;
            const O_TMPFILE_BIT: u64 = 0o20000000;
            let wants_read = accmode == O_RDONLY || accmode == O_RDWR;
            let wants_write = accmode == O_WRONLY || accmode == O_RDWR;
            let wants_create = (flags & (O_CREAT | O_TRUNC)) != 0
                || ((flags & O_PATH) == 0 && (flags & O_TMPFILE_BIT) != 0);
            let wants_append = (flags & O_APPEND) != 0;

            // Reading (O_RDONLY / O_RDWR) requires RPATH or TMPPATH.
            if wants_read && !promises.intersects(PledgePromises::RPATH | PledgePromises::TMPPATH) {
                return false;
            }

            // Writing (including append/truncate) requires WPATH/CPATH/TMPPATH
            if (wants_write || wants_append)
                && !promises.intersects(
                    PledgePromises::WPATH | PledgePromises::CPATH | PledgePromises::TMPPATH,
                )
            {
                return false;
            }

            // Creation/truncate requires CPATH or TMPPATH
            if wants_create && !promises.intersects(PledgePromises::CPATH | PledgePromises::TMPPATH)
            {
                return false;
            }

            true
        }
        SYS_MMAP | SYS_MPROTECT => {
            let prot = args[2] as i32;
            (prot & PROT_EXEC) == 0 || promises.contains(PledgePromises::PROT_EXEC)
        }
        SYS_CLONE => {
            let clone_flags = args[0];
            // Always reject namespace-creating flags under PROC/THREAD.
            if (clone_flags & NS_DISALLOWED) != 0 {
                return false;
            }
            // CLONE_VM requires THREAD plus full thread-sharing flags.
            if (clone_flags & CLONE_VM) != 0 {
                return promises.contains(PledgePromises::THREAD)
                    && (clone_flags & THREAD_REQUIRED) == THREAD_REQUIRED;
            }
            // Fork-like clone (no CLONE_VM, no namespace flags) requires PROC.
            promises.contains(PledgePromises::PROC)
        }
        // Fail closed if a new Guarded entry is added to SYSCALL_TABLE without
        // wiring its semantic argument check here.
        _ => false,
    }
}

/// Public probe of the semantic pledge gate for the divergence-prevention
/// parity self-test. Uses all-zero args (a permissive probe for the unconditional
/// allow paths). Arg-sensitive gating (open flags, mmap PROT_EXEC) is approximated
/// at args=0; the headline parity check is over the arg-insensitive BPF union.
pub fn promise_allows_syscall_probe(promises: PledgePromises, syscall_nr: u64) -> bool {
    promise_allows_syscall(promises, syscall_nr, &[0u64; 6])
}

/// Hosted test helper exposing argument-aware pledge evaluation.
#[cfg(test)]
pub(crate) fn promise_allows_syscall_with_args(
    promises: PledgePromises,
    syscall_nr: u64,
    args: &[u64; 6],
) -> bool {
    promise_allows_syscall(promises, syscall_nr, args)
}

#[cfg(test)]
mod invariant_tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn rejects_a_reachable_fallthrough_even_with_an_earlier_return() {
        let program = [
            SeccompInsn::LdSyscallNr,
            SeccompInsn::JmpEq(7, 0, 1),
            SeccompInsn::Ret(SeccompAction::Kill),
            SeccompInsn::LdConst(0),
        ];
        assert_eq!(validate_program(&program), Err(SeccompError::NoTerminator));
        assert_eq!(
            validate_program_with_limit(&program, MAX_TRUSTED_INSNS),
            Err(SeccompError::NoTerminator)
        );
        let valid = [
            SeccompInsn::LdSyscallNr,
            SeccompInsn::JmpEq(7, 0, 1),
            SeccompInsn::Ret(SeccompAction::Kill),
            SeccompInsn::Ret(SeccompAction::Allow),
        ];
        assert_eq!(validate_program(&valid), Ok(()));
    }

    #[test]
    fn shift_range_is_central_and_interpreter_is_fail_closed() {
        let invalid = vec![
            SeccompInsn::LdConst(u64::MAX),
            SeccompInsn::Shr(64),
            SeccompInsn::Ret(SeccompAction::Allow),
        ];
        assert_eq!(
            validate_program_with_limit(&invalid, MAX_INSNS),
            Err(SeccompError::InvalidInstruction)
        );
        assert_eq!(
            validate_program_with_limit(&invalid, MAX_TRUSTED_INSNS),
            Err(SeccompError::InvalidInstruction)
        );
        assert_eq!(
            interpret_program(&invalid, SeccompAction::Kill, 0, &[0; 6]),
            SeccompAction::Trap(0),
            "a trusted-construction bug must trap rather than panic or mask"
        );

        let valid = vec![
            SeccompInsn::LdConst(u64::MAX),
            SeccompInsn::Shr(63),
            SeccompInsn::JmpEq(1, 0, 1),
            SeccompInsn::Ret(SeccompAction::Allow),
            SeccompInsn::Ret(SeccompAction::Kill),
        ];
        assert!(validate_program(&valid).is_ok());
        assert_eq!(
            interpret_program(&valid, SeccompAction::Kill, 0, &[0; 6]),
            SeccompAction::Allow
        );
    }

    fn cbpf(code: u16, k: u32) -> LinuxSockFilter {
        LinuxSockFilter {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }

    fn check_personality_filter(filter: &SeccompFilter) {
        for nr in [0, 1, 39] {
            assert!(filter.fast_allows(nr));
        }
        assert!(!filter.fast_allows(135));

        for nr in 0..512 {
            let mut always_allow = true;
            for value in [0, 1, 1 << 32, u64::MAX, 0x1234_5678_9abc_def0] {
                let args = [value, !value, 2, 3, 4, 5];
                // Bypass the bitmap so a false positive cannot mask itself.
                let full = match &filter.prog {
                    SeccompProgram::Native(prog) => {
                        interpret_program(prog, filter.default_action, nr, &args)
                    }
                    SeccompProgram::LinuxCbpf(prog) => interpret_linux_cbpf(prog, nr, &args, value),
                };
                always_allow &= full == SeccompAction::Allow;
                assert_eq!(
                    filter.evaluate_with_ip(nr, &args, value),
                    full,
                    "nr={nr}, arg0={value}"
                );
            }
            assert_eq!(always_allow, nr != 135);
            assert_eq!(filter.fast_allows(nr), always_allow, "nr={nr}");
        }
    }

    #[test]
    fn native_fast_allow_skips_only_personality() {
        use SeccompInsn::*;
        let prog = [
            LdSyscallNr,
            JmpEq(135, 0, 2),
            LdArg(0),
            JmpEq(0, 0, 1),
            Ret(SeccompAction::Allow),
            Ret(SeccompAction::Kill),
        ];
        let filter =
            SeccompFilter::new_from_slice(&prog, SeccompAction::Kill, SeccompFlags::empty())
                .unwrap();
        check_personality_filter(&filter);
    }

    #[test]
    fn linux_cbpf_fast_allow_skips_only_personality_even_in_long_filters() {
        for padding in [0, 300] {
            let mut prog = vec![
                cbpf(CBPF_LD_W_ABS, 4),
                LinuxSockFilter {
                    jt: 1,
                    ..cbpf(CBPF_JMP_JEQ_K, AUDIT_ARCH_X86_64)
                },
                cbpf(CBPF_RET_K, SECCOMP_RET_KILL_PROCESS),
                cbpf(CBPF_LD_W_ABS, 0),
                LinuxSockFilter {
                    jt: 1,
                    ..cbpf(CBPF_JMP_JEQ_K, 135)
                },
                cbpf(CBPF_JMP_JA, padding + 2),
            ];
            prog.extend(vec![cbpf(CBPF_LD_IMM, 0); padding as usize]);
            prog.extend([
                cbpf(CBPF_LD_W_ABS, 16),
                LinuxSockFilter {
                    jf: 1,
                    ..cbpf(CBPF_JMP_JEQ_K, 0)
                },
                cbpf(CBPF_RET_K, SECCOMP_RET_ALLOW),
                cbpf(CBPF_RET_K, SECCOMP_RET_KILL_PROCESS),
            ]);
            let filter = SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap();
            check_personality_filter(&filter);
        }
    }

    #[test]
    fn linux_cbpf_fast_allow_tracks_unknowns_through_registers_and_scratch() {
        let allow = cbpf(CBPF_RET_K, SECCOMP_RET_ALLOW);
        let prefix = [
            cbpf(CBPF_LD_W_ABS, 12), // high word of instruction pointer
            cbpf(CBPF_MISC_TAX, 0),
            cbpf(CBPF_STX, 15),
            cbpf(CBPF_LDX_IMM, 0),
            cbpf(CBPF_LD_MEM, 15),
            cbpf(CBPF_ST, 0),
            cbpf(CBPF_LDX_MEM, 0),
            cbpf(CBPF_LD_IMM, SECCOMP_RET_ALLOW),
        ];
        let fast = |suffix: &[LinuxSockFilter]| {
            let prog = [prefix.as_slice(), suffix].concat();
            validate_linux_cbpf(&prog).unwrap();
            compute_fast_allow_linux_cbpf(&prog).get(39)
        };
        let ret_a = cbpf(CBPF_RET_A, 0);
        assert!(!fast(&[cbpf(CBPF_ALU_ADD_X, 0), ret_a]));
        assert!(!fast(&[
            cbpf(CBPF_MISC_TXA, 0),
            cbpf(CBPF_ALU_OR_K, SECCOMP_RET_ALLOW),
            ret_a
        ]));
        assert!(!fast(&[cbpf(CBPF_JMP_JEQ_X, 0), allow]));
        for op in [CBPF_ALU_DIV_X, CBPF_ALU_MOD_X] {
            // The placeholder divisor is nonzero but the true value may be zero.
            assert!(!fast(&[
                cbpf(CBPF_MISC_TXA, 0),
                cbpf(CBPF_ALU_ADD_K, 1),
                cbpf(CBPF_MISC_TAX, 0),
                cbpf(op, 0),
                allow
            ]));
        }
        // Unused taint and overwritten values cannot affect this return.
        assert!(fast(&[ret_a]));
        assert!(fast(&[
            cbpf(CBPF_ALU_ADD_X, 0),
            cbpf(CBPF_LD_IMM, SECCOMP_RET_ALLOW),
            ret_a
        ]));
    }

    #[test]
    fn linux_cbpf_supports_openssh_style_high_args_jset_alu_and_scratch() {
        // Exercises arch check, syscall dispatch, 64-bit arg hi/lo word checks,
        // JSET bitmask check, scratch memory M[0], ALU X/K ops, TAX/TXA, and RET|A.
        let prog = [
            // [0] A = seccomp_data.arch
            LinuxSockFilter {
                code: CBPF_LD_W_ABS,
                jt: 0,
                jf: 0,
                k: 4,
            },
            // [1] if A != AUDIT_ARCH_X86_64 -> kill [11]
            LinuxSockFilter {
                code: CBPF_JMP_JEQ_K,
                jt: 0,
                jf: 9,
                k: AUDIT_ARCH_X86_64,
            },
            // [2] A = seccomp_data.nr
            LinuxSockFilter {
                code: CBPF_LD_W_ABS,
                jt: 0,
                jf: 0,
                k: 0,
            },
            // [3] if nr == 1 (write) -> check arg2 (len) hi/lo at [4], else -> [9]
            LinuxSockFilter {
                code: CBPF_JMP_JEQ_K,
                jt: 0,
                jf: 5,
                k: 1,
            },
            // [4] A = args[2] high 32 bits (offset 16 + 2*8 + 4 = 36)
            LinuxSockFilter {
                code: CBPF_LD_W_ABS,
                jt: 0,
                jf: 0,
                k: 36,
            },
            // [5] if high 32 bits != 0 -> EPERM [10]
            LinuxSockFilter {
                code: CBPF_JMP_JEQ_K,
                jt: 0,
                jf: 4,
                k: 0,
            },
            // [6] A = args[2] low 32 bits (offset 32)
            LinuxSockFilter {
                code: CBPF_LD_W_ABS,
                jt: 0,
                jf: 0,
                k: 32,
            },
            // [7] if (A & 0x8000_0000) != 0 -> EPERM [10]
            LinuxSockFilter {
                code: CBPF_JMP_JSET_K,
                jt: 2,
                jf: 0,
                k: 0x8000_0000,
            },
            // [8] allow
            LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            },
            // [9] if nr == 39 (getpid) -> RET|A via scratch M[0] + TAX/TXA -> allow
            LinuxSockFilter {
                code: CBPF_JMP_JEQ_K,
                jt: 2,
                jf: 1,
                k: 39,
            },
            // [10] EPERM (1)
            LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ERRNO | 1,
            },
            // [11] kill
            LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_KILL_PROCESS,
            },
            // [12] A = SECCOMP_RET_ALLOW -> M[0] -> X -> A -> RET|A
            LinuxSockFilter {
                code: CBPF_LD_IMM,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            },
            LinuxSockFilter {
                code: CBPF_ST,
                jt: 0,
                jf: 0,
                k: 0,
            },
            LinuxSockFilter {
                code: CBPF_LDX_MEM,
                jt: 0,
                jf: 0,
                k: 0,
            },
            LinuxSockFilter {
                code: CBPF_MISC_TXA,
                jt: 0,
                jf: 0,
                k: 0,
            },
            LinuxSockFilter {
                code: CBPF_RET_A,
                jt: 0,
                jf: 0,
                k: 0,
            },
        ];

        let filter = SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap();
        assert!(!filter.fast_allows(1), "write branches on args[2]");
        assert_eq!(
            filter.evaluate(1, &[1, 0, 128, 0, 0, 0]),
            SeccompAction::Allow
        );
        assert_eq!(
            filter.evaluate(1, &[1, 0, 1u64 << 32, 0, 0, 0]),
            SeccompAction::Errno(1)
        );
        assert_eq!(
            filter.evaluate(1, &[1, 0, 0x8000_0000, 0, 0, 0]),
            SeccompAction::Errno(1)
        );
        assert!(filter.fast_allows(39));
        assert_eq!(filter.evaluate(39, &[0; 6]), SeccompAction::Allow);
        assert_eq!(filter.evaluate(59, &[0; 6]), SeccompAction::KillProcess);
    }

    #[test]
    fn linux_cbpf_validates_bounds_div_zero_and_large_program() {
        // Division by zero immediate rejected at validation time.
        let div_zero = [
            LinuxSockFilter {
                code: CBPF_ALU_DIV_K,
                jt: 0,
                jf: 0,
                k: 0,
            },
            LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            },
        ];
        assert_eq!(
            validate_linux_cbpf(&div_zero),
            Err(SeccompError::InvalidInstruction)
        );

        // Runtime DIV|X by zero fails closed to Kill (never panics).
        let runtime_div_zero = [
            LinuxSockFilter {
                code: CBPF_LD_IMM,
                jt: 0,
                jf: 0,
                k: 10,
            },
            LinuxSockFilter {
                code: CBPF_LDX_IMM,
                jt: 0,
                jf: 0,
                k: 0,
            },
            LinuxSockFilter {
                code: CBPF_ALU_DIV_X,
                jt: 0,
                jf: 0,
                k: 0,
            },
            LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            },
        ];
        let filter =
            SeccompFilter::new_linux_cbpf(&runtime_div_zero, SeccompFlags::empty()).unwrap();
        assert_eq!(filter.evaluate(0, &[0; 6]), SeccompAction::Kill);

        // Unaligned seccomp_data offset rejected.
        let bad_off = [
            LinuxSockFilter {
                code: CBPF_LD_W_ABS,
                jt: 0,
                jf: 0,
                k: 2,
            },
            LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            },
        ];
        assert_eq!(
            validate_linux_cbpf(&bad_off),
            Err(SeccompError::InvalidInstruction)
        );

        // 256-instruction OpenSSH-sized allowlist passes and populates fast_allow.
        let mut big = Vec::new();
        big.push(LinuxSockFilter {
            code: CBPF_LD_W_ABS,
            jt: 0,
            jf: 0,
            k: 0,
        });
        for nr in 0u32..120 {
            big.push(LinuxSockFilter {
                code: CBPF_JMP_JEQ_K,
                jt: 0,
                jf: 1,
                k: nr,
            });
            big.push(LinuxSockFilter {
                code: CBPF_RET_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            });
        }
        big.push(LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_KILL_PROCESS,
        });
        assert!(big.len() > MAX_INSNS);
        let big_filter = SeccompFilter::new_linux_cbpf(&big, SeccompFlags::empty()).unwrap();
        assert!(big_filter.fast_allows(0));
        assert!(big_filter.fast_allows(119));
        assert!(!big_filter.fast_allows(120));
        assert_eq!(big_filter.evaluate(119, &[0; 6]), SeccompAction::Allow);
        assert_eq!(
            big_filter.evaluate(120, &[0; 6]),
            SeccompAction::KillProcess
        );
    }

    #[test]
    fn stacked_cbpf_errno_beats_trace_and_newest_errno_wins() {
        let trace_prog = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_TRACE | 7,
        }];
        let errno_older = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO | 1, // EPERM
        }];
        let errno_newer = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO | 13, // EACCES
        }];

        let mut state = SeccompState::new();
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&trace_prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        assert_eq!(state.evaluate(39, &[0; 6]).action, SeccompAction::Trace(7));

        // ERRNO has higher precedence than TRACE.
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&errno_older, SeccompFlags::empty()).unwrap())
            .unwrap();
        assert_eq!(state.evaluate(39, &[0; 6]).action, SeccompAction::Errno(1));

        // Among equal-precedence ERRNO filters, the newer filter wins (matching Linux).
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&errno_newer, SeccompFlags::empty()).unwrap())
            .unwrap();
        assert_eq!(state.evaluate(39, &[0; 6]).action, SeccompAction::Errno(13));
    }

    #[test]
    fn pledge_open_enforces_rpath_and_rejects_accmode_3() {
        // WPATH alone must NOT allow O_RDONLY (0), O_RDWR (2), or O_ACCMODE (3).
        let wpath_only = PledgePromises::WPATH;
        assert!(!promise_allows_syscall(
            wpath_only,
            SYS_OPEN,
            &[0, 0, 0, 0, 0, 0]
        ));
        assert!(!promise_allows_syscall(
            wpath_only,
            SYS_OPEN,
            &[0, 2, 0, 0, 0, 0]
        ));
        assert!(!promise_allows_syscall(
            wpath_only,
            SYS_OPEN,
            &[0, 3, 0, 0, 0, 0]
        ));
        assert!(promise_allows_syscall(
            wpath_only,
            SYS_OPEN,
            &[0, 1, 0, 0, 0, 0]
        ));
        assert!(!promise_allows_syscall(
            wpath_only,
            SYS_OPENAT,
            &[0, 0, 0, 0, 0, 0]
        ));
        assert!(promise_allows_syscall(
            wpath_only,
            SYS_OPENAT,
            &[0, 0, 1, 0, 0, 0]
        ));

        // RPATH alone allows O_RDONLY, denies O_WRONLY/O_RDWR/O_ACCMODE.
        let rpath_only = PledgePromises::RPATH;
        assert!(promise_allows_syscall(
            rpath_only,
            SYS_OPEN,
            &[0, 0, 0, 0, 0, 0]
        ));
        assert!(!promise_allows_syscall(
            rpath_only,
            SYS_OPEN,
            &[0, 1, 0, 0, 0, 0]
        ));
        assert!(!promise_allows_syscall(
            rpath_only,
            SYS_OPEN,
            &[0, 2, 0, 0, 0, 0]
        ));
        assert!(!promise_allows_syscall(
            rpath_only,
            SYS_OPEN,
            &[0, 3, 0, 0, 0, 0]
        ));

        // RPATH | WPATH allows O_RDWR, still rejects O_ACCMODE (3).
        let rw = PledgePromises::RPATH | PledgePromises::WPATH;
        assert!(promise_allows_syscall(rw, SYS_OPEN, &[0, 2, 0, 0, 0, 0]));
        assert!(!promise_allows_syscall(rw, SYS_OPEN, &[0, 3, 0, 0, 0, 0]));
    }

    #[test]
    fn tsync_is_ancestor_uses_arc_identity_not_hash() {
        let prog = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ALLOW,
        }];
        let mut s1 = SeccompState::new();
        let mut s2 = SeccompState::new();
        // Two independently constructed filters with identical bytecode/hash must
        // NOT satisfy `is_ancestor_of` (matching Linux pointer-identity semantics).
        s1.add_filter(SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        s2.add_filter(SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        assert!(!s1.is_ancestor_of(&s2));
        assert!(!s2.is_ancestor_of(&s1));

        // Cloning an existing chain shares `Arc` pointers and IS an ancestor.
        let mut child = s1.try_clone().unwrap();
        assert!(s1.is_ancestor_of(&child));
        child
            .add_filter(SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        assert!(s1.is_ancestor_of(&child));
        assert!(!child.is_ancestor_of(&s1));
    }

    #[test]
    fn kill_process_outranks_kill_thread_and_large_cbpf_skips_fast_allow() {
        let kill_thread = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_KILL_THREAD,
        }];
        let kill_process = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_KILL_PROCESS,
        }];
        let mut state = SeccompState::new();
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&kill_thread, SeccompFlags::empty()).unwrap())
            .unwrap();
        assert_eq!(state.evaluate(39, &[0; 6]).action, SeccompAction::Kill);

        // Stacking KILL_PROCESS over KILL_THREAD must not short-circuit on Kill.
        state
            .add_filter(
                SeccompFilter::new_linux_cbpf(&kill_process, SeccompFlags::empty()).unwrap(),
            )
            .unwrap();
        assert_eq!(
            state.evaluate(39, &[0; 6]).action,
            SeccompAction::KillProcess
        );

        // At full length, the first 32 paths consume the budget before getpid.
        let mut prog = vec![cbpf(CBPF_LD_IMM, 0); LINUX_BPF_MAXINSNS - 1];
        prog.push(cbpf(CBPF_RET_K, SECCOMP_RET_ALLOW));
        let filter = SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap();
        assert!(filter.fast_allows(0));
        assert!(!filter.fast_allows(39));
        assert_eq!(filter.evaluate(39, &[0; 6]), SeccompAction::Allow);
    }

    #[test]
    fn linux_cbpf_fast_allow_stops_at_shared_step_budget() {
        let mut prog = vec![cbpf(CBPF_LD_IMM, 0); 299];
        prog.push(cbpf(CBPF_RET_K, SECCOMP_RET_ALLOW));
        let filter = SeccompFilter::new_linux_cbpf(&prog, SeccompFlags::empty()).unwrap();
        let completed = FAST_ALLOW_STEP_BUDGET / prog.len();
        for nr in 0..512 {
            assert_eq!(filter.fast_allows(nr), (nr as usize) < completed);
            assert_eq!(filter.evaluate(nr, &[0; 6]), SeccompAction::Allow);
        }
    }

    #[test]
    fn seccomp_chain_snapshot_is_immutable_across_tsync_and_rollback() {
        let allow_prog = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ALLOW,
        }];
        let errno_prog = [LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO | 1,
        }];
        let mut parent = SeccompState::new();
        parent
            .add_filter(SeccompFilter::new_linux_cbpf(&allow_prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        let snap_before = parent.snapshot_chain().expect("initial snapshot");

        // Cloning state shares the exact immutable chain Arc.
        let mut sibling = parent.try_clone().expect("clone");
        assert!(snap_before.ptr_eq(sibling.snapshot_chain().as_ref().unwrap()));

        // Appending a new filter publishes a fresh Arc without mutating snap_before.
        let prepared = PreparedSeccompFilter::try_new(
            SeccompFilter::new_linux_cbpf(&errno_prog, SeccompFlags::empty()).unwrap(),
        )
        .unwrap();
        let prev_parent = parent.try_add_prepared(prepared).unwrap();
        assert!(snap_before.ptr_eq(prev_parent.as_ref().unwrap()));
        assert_eq!(
            snap_before.evaluate_with_ip(39, &[0; 6], 0, false).action,
            SeccompAction::Allow
        );
        assert_eq!(parent.evaluate(39, &[0; 6]).action, SeccompAction::Errno(1));

        // TSYNC shares parent's new Arc, and rollback restores sibling's exact prior state.
        let prev_sib = sibling.sync_from(&parent).expect("tsync");
        assert!(parent
            .snapshot_chain()
            .as_ref()
            .unwrap()
            .ptr_eq(sibling.snapshot_chain().as_ref().unwrap()));
        let rolled = sibling.restore_snapshot(prev_sib, false, false);
        drop(rolled);
        assert_eq!(sibling.evaluate(39, &[0; 6]).action, SeccompAction::Allow);
        assert!(!sibling.no_new_privs);
        assert!(!sibling.log_violations);
    }

    #[test]
    fn seccomp_chain_budget_charges_per_filter_overhead() {
        // Each 4096-instruction cBPF filter costs 4096 + SECCOMP_FILTER_CHAIN_OVERHEAD (4) = 4100.
        // 7 filters cost 28700 <= 32768 (accepted); the 8th costs 32800 > 32768 (rejected).
        let mut max_prog = Vec::with_capacity(LINUX_BPF_MAXINSNS);
        for _ in 0..(LINUX_BPF_MAXINSNS - 1) {
            max_prog.push(LinuxSockFilter {
                code: CBPF_LD_IMM,
                jt: 0,
                jf: 0,
                k: 0,
            });
        }
        max_prog.push(LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ALLOW,
        });

        let mut state = SeccompState::new();
        for i in 0..7 {
            let f = SeccompFilter::new_linux_cbpf(&max_prog, SeccompFlags::empty()).unwrap();
            assert!(
                state.add_filter(f).is_ok(),
                "filter {} should fit within 32768 budget",
                i + 1
            );
        }
        let eighth = SeccompFilter::new_linux_cbpf(&max_prog, SeccompFlags::empty()).unwrap();
        assert!(
            state.add_filter(eighth).is_err(),
            "8th 4096-insn filter (28700 + 4096 = 32796 > 32768) must be rejected"
        );
        // 7 existing filters cost 7 * (4096 + 4) = 28700; incoming 4068-insn
        // filter has no +4 overhead and reaches exact 32768 budget (Linux parity).
        let exact_fit_len = MAX_LINUX_FILTER_INSNS_TOTAL - 7 * (LINUX_BPF_MAXINSNS + 4);
        let mut exact_prog = Vec::with_capacity(exact_fit_len);
        for _ in 0..(exact_fit_len - 1) {
            exact_prog.push(LinuxSockFilter {
                code: CBPF_LD_IMM,
                jt: 0,
                jf: 0,
                k: 0,
            });
        }
        exact_prog.push(LinuxSockFilter {
            code: CBPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ALLOW,
        });
        let eighth_exact =
            SeccompFilter::new_linux_cbpf(&exact_prog, SeccompFlags::empty()).unwrap();
        assert!(
            state.add_filter(eighth_exact).is_ok(),
            "8th 4068-insn filter (28700 + 4068 = 32768) must be accepted"
        );
    }

    #[test]
    fn filter_flag_log_never_converts_allow_and_tracks_winning_filter() {
        let allow_prog = [cbpf(CBPF_RET_K, SECCOMP_RET_ALLOW)];
        let errno_eperm = [cbpf(CBPF_RET_K, SECCOMP_RET_ERRNO | 1)];
        let errno_eacces = [cbpf(CBPF_RET_K, SECCOMP_RET_ERRNO | 13)];
        let log_prog = [cbpf(CBPF_RET_K, SECCOMP_RET_LOG)];
        let kill_prog = [cbpf(CBPF_RET_K, SECCOMP_RET_KILL_THREAD)];

        // 1. Allow-all filter with SECCOMP_FILTER_FLAG_LOG must remain Allow with should_log=false,
        //    even when caller passes legacy `log_violations = true`.
        let mut state = SeccompState::new();
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&allow_prog, SeccompFlags::LOG).unwrap())
            .unwrap();
        state.log_violations = true;
        let snap = state.snapshot_chain().unwrap();
        let v = snap.evaluate_with_ip(39, &[0; 6], 0, true);
        assert_eq!(v.action, SeccompAction::Allow);
        assert!(!v.should_log);

        // 2. Stacking an ERRNO filter WITHOUT LOG on top of an older filter WITH LOG must
        //    NOT inherit LOG (per-filter semantics, not chain-sticky).
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&errno_eperm, SeccompFlags::empty()).unwrap())
            .unwrap();
        let v = state
            .snapshot_chain()
            .unwrap()
            .evaluate_with_ip(39, &[0; 6], 0, true);
        assert_eq!(v.action, SeccompAction::Errno(1));
        assert!(!v.should_log);

        // 3. Equal-severity tie breaks to the newer filter and honors THAT filter's LOG bit.
        state
            .add_filter(SeccompFilter::new_linux_cbpf(&errno_eacces, SeccompFlags::LOG).unwrap())
            .unwrap();
        let v = state
            .snapshot_chain()
            .unwrap()
            .evaluate_with_ip(39, &[0; 6], 0, false);
        assert_eq!(v.action, SeccompAction::Errno(13));
        assert!(v.should_log);

        // 4. SECCOMP_RET_LOG and SECCOMP_RET_KILL_THREAD always set should_log even without LOG flag.
        let mut log_state = SeccompState::new();
        log_state
            .add_filter(SeccompFilter::new_linux_cbpf(&log_prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        let v = log_state.evaluate(39, &[0; 6]);
        assert_eq!(v.action, SeccompAction::Log);
        assert!(v.should_log);

        let mut kill_state = SeccompState::new();
        kill_state
            .add_filter(SeccompFilter::new_linux_cbpf(&kill_prog, SeccompFlags::empty()).unwrap())
            .unwrap();
        let v = kill_state.evaluate(39, &[0; 6]);
        assert_eq!(v.action, SeccompAction::Kill);
        assert!(v.should_log);
    }
}
