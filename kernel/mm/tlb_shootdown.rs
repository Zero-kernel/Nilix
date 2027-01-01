//! TLB Shootdown Infrastructure
//!
//! Provides cross-CPU TLB invalidation for SMP systems.
//!
//! # R23-1/R23-3 Fix
//!
//! This module addresses the TLB coherency issues identified in Round 23 audit:
//! - R23-1: COW page table modifications need TLB shootdown on all CPUs
//! - R23-3: munmap needs TLB shootdown before frame deallocation
//!
//! # IPI-Based Implementation (SMP)
//!
//! When multiple CPUs are online, TLB shootdown works as follows:
//! 1. Requesting CPU writes request to each target CPU's per-CPU mailbox
//! 2. Requesting CPU sends TLB shootdown IPI (vector 0xFE) to all targets
//! 3. Requesting CPU flushes its own TLB locally
//! 4. Each target CPU's IPI handler reads mailbox, flushes TLB, writes ACK
//! 5. Requesting CPU waits for all ACKs with bounded timeout
//!
//! # Memory Ordering
//!
//! - Requester: writes fields Relaxed, then `request_gen` Release
//! - Handler: loads `request_gen` Acquire, reads fields Relaxed, writes `ack_gen` Release
//! - Waiter: loads `ack_gen` Acquire to ensure flush completion is visible
//!
//! # Safety Guard
//!
//! The `assert_single_core_mode()` function panics if multiple CPUs are online
//! but the IPI sender is not registered, ensuring we never silently skip shootdown.

use core::hint::spin_loop;
use core::mem;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use cpu_local::{
    current_cpu, current_cpu_id, lapic_id_for_cpu, max_cpus, try_current_registered_cpu_id,
    TlbShootdownMailbox, PER_CPU_DATA, TLB_SHOOTDOWN_QUEUE_LEN,
};
use x86_64::instructions::tlb;
use x86_64::registers::control::{Cr3, Cr3Flags, Cr4, Cr4Flags};
use x86_64::{PhysAddr, VirtAddr};

// INVPCID support for efficient TLB invalidation
use tlb_ops::{invpcid_address, invpcid_supported, KPTI_KERNEL_PCID, KPTI_USER_PCID};

pub use tlb_ops::{
    encode_cr3_pcid, finalize_boot_kpti_pcid, invpcid_all_nonglobal, invpcid_single_context,
    is_kpti_reserved_pcid, kpti_pcid_active, write_cr3_pcid, CR3_NOFLUSH as KPTI_CR3_NOFLUSH,
    KPTI_KERNEL_PCID as KPTI_PCID_KERNEL, KPTI_USER_PCID as KPTI_PCID_USER,
};

/// Record the executing CPU's KPTI dual-PCID and local INVPCID eligibility into
/// the SMP capability intersection. If any pre-finalization CPU lacks local
/// CPUID INVPCID, this also clears `INVPCID_SUPPORTED` so `flush_all_local()`
/// falls back safely. Once finalized as active, a late/rejected AP cannot
/// clear `INVPCID_SUPPORTED` on live CPUs.
pub fn record_cpu_kpti_pcid_support(pcide_enabled: bool) -> bool {
    let ok = tlb_ops::record_cpu_kpti_pcid_support(pcide_enabled);
    if !kpti_pcid_active() && !invpcid_supported() {
        INVPCID_SUPPORTED.store(false, Ordering::Release);
    }
    ok
}

/// Statistics for TLB shootdown operations (for debugging/profiling)
/// Uses atomics for SMP-safety (relaxed ordering is sufficient for stats)
#[derive(Debug)]
pub struct TlbShootdownStats {
    /// Number of full address space flushes
    pub full_flushes: u64,
    /// Number of range flushes
    pub range_flushes: u64,
    /// Number of pages flushed in range operations
    pub pages_flushed: u64,
    /// Number of times mailbox saturation forced a full-flush fallback
    pub coalesced_fallbacks: u64,
    /// C3 E1 (#90): target scans that found a CPU running the modified CR3
    /// (Issue #109 §1.2: also counts targeted scans that proved 0 remote CPUs
    /// hold the modified CR3 and therefore skipped all remote IPIs).
    pub targeted_shootdowns: u64,
    /// Issue #109 §1.2: subset of `targeted_shootdowns` where every other online
    /// CPU was tracked on a different CR3, so 0 remote IPIs were sent.
    pub targeted_zero_ipi: u64,
    /// C3 E1: target scans that fell back to every other online CPU (CR3=0,
    /// kernel-half VA, unresolved KPTI/CR3 mismatch, or non-zero PCID active).
    pub broadcast_fallbacks: u64,
    /// C3 E1: shootdown IPIs sent, including ACK-timeout resends
    pub shootdown_ipis: u64,
}

// Atomic statistics for SMP-safe updates
static STATS_FULL_FLUSHES: AtomicU64 = AtomicU64::new(0);
static STATS_RANGE_FLUSHES: AtomicU64 = AtomicU64::new(0);
static STATS_PAGES_FLUSHED: AtomicU64 = AtomicU64::new(0);
/// Counter for mailbox saturation fallbacks
static STATS_COALESCED_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
/// SMP support flag - now true since IPI-based shootdown is implemented
static SMP_SHOOTDOWN_IMPLEMENTED: bool = true;

/// Next generation number for TLB shootdown requests (monotonic, starts at 1).
/// Zero is the unpublished queue-slot sentinel and may never be issued.
static NEXT_SHOOTDOWN_GEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_shootdown_generation() -> u64 {
    // Never wrap the generation into the queue's zero sentinel.
    // A wrapped value would remain indistinguishable from an unpublished entry
    // and could wedge the IPI handler or make completion accounting ambiguous.
    NEXT_SHOOTDOWN_GEN
        .fetch_update(Ordering::SeqCst, Ordering::Acquire, |current| {
            current.checked_add(1).filter(|next| *next != 0)
        })
        .unwrap_or_else(|_| panic!("TLB shootdown generation space exhausted"))
}

// ============================================================================
// Per-Address-Space TLB Tracking (R68 Architecture Improvement)
// ============================================================================

/// Issue #109 §1.2: cache-line-isolated active CR3 slot for one CPU.
///
/// Packing 8 CPUs per 64-byte line caused cross-CPU false sharing on every
/// context switch (`SeqCst` store emits `xchg` on x86-64). Giving each CPU its
/// own 64-byte line keeps remote `CPU_ACTIVE_CR3` lines clean when idle CPUs
/// are scanned by `collect_target_cpus`.
#[repr(align(64))]
struct AlignedActiveCr3(AtomicU64);

impl AlignedActiveCr3 {
    const fn new() -> Self {
        Self(AtomicU64::new(0))
    }
}

/// allocation-free record of the canonical kernel CR3 root currently
/// active on each CPU.
///
/// A fixed array avoids `CpuLocal` first-touch initialization in IRQ-return
/// context. Context switch publishes with `SeqCst` BEFORE loading CR3 (with
/// `IF=0`), and shootdown scans with a preceding `SeqCst` fence plus `SeqCst`
/// loads. This replaces the global CR3->mask BTreeMap, whose write lock and
/// insertion were illegal on the timer-return path.
static CPU_ACTIVE_CR3: [AlignedActiveCr3; cpu_local::max_cpus()] =
    [const { AlignedActiveCr3::new() }; cpu_local::max_cpus()];

/// Cache-line-isolated per-CPU flag indicating that the currently running task
/// on this CPU is the sole owner of its user address space (`Arc::strong_count(&mm) == 1`
/// and `memory_space != 0`). Always cleared fail-closed by `track_cr3_switch()` and
/// before publishing any `CLONE_VM` sibling.
#[repr(align(64))]
struct AlignedAtomicBool(AtomicBool);

impl AlignedAtomicBool {
    const fn new() -> Self {
        Self(AtomicBool::new(false))
    }
}

static CURRENT_CPU_SINGLE_MM: [AlignedAtomicBool; cpu_local::max_cpus()] =
    [const { AlignedAtomicBool::new() }; cpu_local::max_cpus()];

/// Global count of CPUs currently inside `with_temporary_address_space()`.
/// Incremented with `SeqCst` BEFORE switching CR3 and decremented AFTER restoring
/// CR3 and draining pending shootdowns. Paired with a `SeqCst` fence in the
/// single-MM local-flush fast path so temporary foreign-CR3 accesses never miss
/// a shootdown even under x86-64 TSO store-buffer reordering.
#[repr(align(64))]
struct AlignedAtomicUsize(AtomicUsize);

static TEMP_AS_ACTIVE_COUNT: AlignedAtomicUsize = AlignedAtomicUsize(AtomicUsize::new(0));

/// H4 fail-closed guard (Issue #109 §1.2): latched true if any non-zero PCID
/// (1..=4095) is ever allocated or observed in hardware CR3.
///
/// Under `CR4.PCIDE == 1`, skipping a remote CPU whose `CPU_ACTIVE_CR3` differs
/// from `target_cr3` is sound only while every address space uses PCID 0
/// (`NOFLUSH == 0`), so switching CR3 flushes all non-global TLB entries on
/// that CPU. If non-zero PCIDs are ever activated without per-PCID residency
/// tracking, this latch forces broadcast fallback.
static NONZERO_PCID_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Exclusive upper bound of the canonical x86-64 user address space.
///
/// High-half mappings (and the non-canonical hole / overflow) are shared across
/// all kernel CR3 roots and must always broadcast rather than target one CR3.
const USER_HALF_END: u64 = 0x0000_8000_0000_0000;

/// Statistics for optimized TLB shootdowns
static STATS_TARGETED_SHOOTDOWNS: AtomicU64 = AtomicU64::new(0);
static STATS_TARGETED_ZERO_IPI: AtomicU64 = AtomicU64::new(0);

/// Cache-line isolated per-CPU counters for the zero-IPI single-mm local flush
/// fast path, avoiding 4 global `LOCK XADD` cache-line bounces on every 4 KiB
/// `madvise(MADV_DONTNEED)` / `munmap` / `mprotect`.
#[repr(align(64))]
struct PerCpuLocalTlbStats {
    range_flushes: AtomicU64,
    pages_flushed: AtomicU64,
    targeted_shootdowns: AtomicU64,
    targeted_zero_ipi: AtomicU64,
}

impl PerCpuLocalTlbStats {
    const fn new() -> Self {
        Self {
            range_flushes: AtomicU64::new(0),
            pages_flushed: AtomicU64::new(0),
            targeted_shootdowns: AtomicU64::new(0),
            targeted_zero_ipi: AtomicU64::new(0),
        }
    }
}

static PER_CPU_LOCAL_TLB_STATS: [PerCpuLocalTlbStats; cpu_local::MAX_CPUS] =
    [const { PerCpuLocalTlbStats::new() }; cpu_local::MAX_CPUS];

#[inline]
fn record_local_range_flush_stats(cpu_id: usize, pages: u64) {
    if let Some(slot) = PER_CPU_LOCAL_TLB_STATS.get(cpu_id) {
        // Same-CPU Ring-0 non-preemptible counter updates: plain load+store avoids
        // 4 serializing `LOCK XADD`s while remaining monotonic and race-free.
        slot.range_flushes.store(
            slot.range_flushes.load(Ordering::Relaxed).wrapping_add(1),
            Ordering::Relaxed,
        );
        slot.pages_flushed.store(
            slot.pages_flushed
                .load(Ordering::Relaxed)
                .wrapping_add(pages),
            Ordering::Relaxed,
        );
        slot.targeted_shootdowns.store(
            slot.targeted_shootdowns
                .load(Ordering::Relaxed)
                .wrapping_add(1),
            Ordering::Relaxed,
        );
        slot.targeted_zero_ipi.store(
            slot.targeted_zero_ipi
                .load(Ordering::Relaxed)
                .wrapping_add(1),
            Ordering::Relaxed,
        );
    }
}
static STATS_BROADCAST_FALLBACK: AtomicU64 = AtomicU64::new(0);
/// C3 E1 (#90): shootdown IPIs sent; divided by the two counters above, the
/// mean fanout of a remote dispatch.
static STATS_SHOOTDOWN_IPIS: AtomicU64 = AtomicU64::new(0);

/// Cache-line-isolated per-CPU barrier-only IPI slot for `membarrier(2)`.
///
/// Strictly separated from `TlbShootdownMailbox` so `membarrier(2)` never
/// competes with `munmap`/`mprotect` TLB shootdowns, never flushes TLBs or
/// reloads CR3, and never increments `STATS_FULL_FLUSHES` (#450 `kc-syscall-core-3`).
#[repr(align(64))]
struct AlignedMembarrierSlot {
    request_gen: AtomicU64,
    ack_gen: AtomicU64,
    /// Independent request/ACK generation pair for
    /// `MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE`. Keeping `SYNC_CORE` on its
    /// own generation pair prevents a concurrent plain membarrier drain from
    /// ever acknowledging a `SYNC_CORE` ticket before executing `CPUID`.
    sync_core_request_gen: AtomicU64,
    sync_core_ack_gen: AtomicU64,
    /// `true` while the address space active on this CPU has registered
    /// `MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED`.
    global_registered: AtomicBool,
}

impl AlignedMembarrierSlot {
    const fn new() -> Self {
        Self {
            request_gen: AtomicU64::new(0),
            ack_gen: AtomicU64::new(0),
            sync_core_request_gen: AtomicU64::new(0),
            sync_core_ack_gen: AtomicU64::new(0),
            global_registered: AtomicBool::new(false),
        }
    }
}

static CPU_MEMBARRIER_SLOTS: [AlignedMembarrierSlot; cpu_local::max_cpus()] =
    [const { AlignedMembarrierSlot::new() }; cpu_local::max_cpus()];

/// Registered function used to send the dedicated barrier-only membarrier IPI.
static MEMBARRIER_IPI_SENDER: AtomicUsize = AtomicUsize::new(0);

/// Monotonic epoch bumped on entry and exit of
/// `note_current_mm_membarrier_global_registered` (Dekker synchronization with
/// context switches and temporary CR3 scopes that snapshot `global_registered`).
static MEMBARRIER_GLOBAL_REG_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Active count of in-flight `note_current_mm_membarrier_global_registered`
/// calls so concurrent snapshotters fail closed to `global_registered = true`
/// even when sampling mid-registration between the entry and exit epoch bumps.
static MEMBARRIER_GLOBAL_REG_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Dedicated barrier-only membarrier statistics (never touch `STATS_FULL_FLUSHES`).
static STATS_MEMBARRIER_BARRIERS: AtomicU64 = AtomicU64::new(0);
static STATS_MEMBARRIER_IPIS: AtomicU64 = AtomicU64::new(0);

/// Registered function used to send the TLB shootdown IPI
/// Stored as usize to avoid function pointer in static
static TLB_IPI_SENDER: AtomicUsize = AtomicUsize::new(0);

/// Calibrated TSC cycles per millisecond (0 until `set_tsc_ticks_per_ms` is called).
static TSC_TICKS_PER_MS: AtomicU64 = AtomicU64::new(0);

/// Default TSC cycles per millisecond fallback before LAPIC/PIT calibration completes (~3 GHz).
const DEFAULT_TSC_TICKS_PER_MS: u64 = 3_000_000;

/// Publish calibrated TSC frequency (cycles per millisecond) for wall-clock TLB shootdown timeouts.
pub fn set_tsc_ticks_per_ms(tsc_per_ms: u64) {
    if tsc_per_ms >= 1_000 {
        TSC_TICKS_PER_MS.store(tsc_per_ms, Ordering::Release);
    }
}

#[inline]
fn tsc_ticks_per_ms() -> u64 {
    let calibrated = TSC_TICKS_PER_MS.load(Ordering::Acquire);
    if calibrated >= 1_000 {
        calibrated
    } else {
        DEFAULT_TSC_TICKS_PER_MS
    }
}

#[inline]
fn read_tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: RDTSC is always available on x86_64 and has no memory side effects.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Resend shootdown IPIs to unacked CPUs every 50 ms while waiting.
const IPI_RESEND_INTERVAL_MS: u64 = 50;

/// First diagnostic warning after waiting 500 ms for remote TLB shootdown ACKs.
const IPI_WARN_FIRST_MS: u64 = 500;

/// Repeat diagnostic warning every 2 s if a remote CPU remains unresponsive.
const IPI_WARN_INTERVAL_MS: u64 = 2_000;

/// Fatal wall-clock timeout (10 s) before panicking on missing TLB shootdown ACKs.
///
/// Replaces the previous 4M-spin limit (~60 ms on KVM `-cpu host`) which false-panicked
/// under normal host vCPU preemption or large address-space operations.
const IPI_ACK_TIMEOUT_MS: u64 = 10_000;

/// Wall-clock wait (500 ms) for a full shootdown mailbox before falling back to
/// the coalesced full-flush `request_gen` epoch.
const MAILBOX_WAIT_TIMEOUT_MS: u64 = 500;

/// Fallback spin ceiling if RDTSC fails to advance (e.g., virtualized/frozen TSC).
const MAX_FROZEN_TSC_SPINS: u64 = 100_000_000;

/// Page size used for alignment
const PAGE_SIZE: u64 = 4096;

/// If more than this many pages are affected, fall back to full flush
const FULL_FLUSH_THRESHOLD: u64 = 16;

/// Type alias for IPI sender function
type TlbIpiSender = fn(usize);

/// Allocation-free set of logical CPU IDs.
///
/// `cpu_local` supports at most 64 CPUs, so a single word can carry target,
/// fallback, and unacknowledged CPU sets through the entire shootdown path.
/// Keeping this type private also preserves the existing public API while
/// making page-table teardown safe when the heap is unavailable.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
struct CpuMask(u64);

impl CpuMask {
    #[inline]
    const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    fn insert(&mut self, cpu_id: usize) {
        assert!(
            cpu_id < u64::BITS as usize,
            "TLB shootdown CPU ID {} exceeds fixed mask width",
            cpu_id
        );
        self.0 |= 1u64 << cpu_id;
    }

    #[inline]
    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    const fn iter(self) -> CpuMaskIter {
        CpuMaskIter { remaining: self.0 }
    }
}

impl core::fmt::Debug for CpuMask {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_list().entries(self.iter()).finish()
    }
}

struct CpuMaskIter {
    remaining: u64,
}

impl Iterator for CpuMaskIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }

        let cpu_id = self.remaining.trailing_zeros() as usize;
        self.remaining &= self.remaining - 1;
        Some(cpu_id)
    }
}

/// Cached INVPCID support flag (initialized once, never changes)
///
/// Using a static to cache the CPUID result avoids repeated CPUID calls
/// in the hot path.
static INVPCID_SUPPORTED: AtomicBool = AtomicBool::new(false);

/// Initialize INVPCID support flag.
///
/// Must be called once during boot before any TLB shootdown operations.
/// After initialization, `is_invpcid_available()` returns the cached value.
pub fn init_invpcid_support() {
    let supported = invpcid_supported();
    INVPCID_SUPPORTED.store(supported, Ordering::Release);
    if supported {
        kprintln!("[TLB] INVPCID instruction available - using efficient flushes");
    }
}

/// Check if INVPCID instruction is available (cached).
///
/// Uses Acquire ordering to pair with the Release store in init_invpcid_support().
#[inline]
fn is_invpcid_available() -> bool {
    INVPCID_SUPPORTED.load(Ordering::Acquire)
}

/// Check if CR4.PCIDE is enabled on the current CPU (CR4 bit 17).
///
/// Enhancement: The `mm` crate cannot depend on the `security` crate's
/// `is_pcid_enabled()` helper (would create cyclic dependency), so we read
/// CR4 directly. This is a CPU-local check and doesn't require synchronization.
#[inline]
fn is_pcid_enabled() -> bool {
    Cr4::read().contains(Cr4Flags::PCID)
}

/// Flush all PCID-tagged TLB translations on CPUs without INVPCID.
///
/// # R74-1 Enhancement: Non-INVPCID PCID-Wide Flush
///
/// When PCID is enabled but INVPCID is not available, a standard CR3 reload
/// only flushes TLB entries for the *current* PCID. Stale entries for other
/// PCIDs may remain, creating a security vulnerability where:
///
/// 1. CPU1 runs process A (PCID=5), caches TLB entry for 0x1000
/// 2. CPU1 switches to process B (PCID=3), TLB entry for PCID=5 retained
/// 3. Process A unmaps 0x1000, sends TLB shootdown to CPU1
/// 4. CPU1 does CR3 reload, but only flushes PCID=3 (current), not PCID=5
/// 5. CPU1 switches back to process A (PCID=5), stale TLB entry active
/// 6. Process A can access freed memory → Use-after-free
///
/// # Intel SDM Vol. 3A Section 4.10.4.1 Fix
///
/// Clearing CR4.PCIDE invalidates ALL TLB entries for ALL PCIDs. The sequence:
/// 1. Save original CR3 (with PCID in bits [11:0]) and CR4
/// 2. Write CR3 with [11:0]=0 (required before toggling PCIDE)
/// 3. Clear CR4.PCIDE → invalidates all TLB entries for all PCIDs
/// 4. Reload CR3 to serialize the flush
/// 5. Restore CR4.PCIDE (safe now: CR3[11:0]=0)
/// 6. Restore CR3 with original PCID
///
/// # Safety
///
/// - Must be called with interrupts disabled (IPI handler context or wrapped
///   in `without_interrupts()`)
/// - Modifies CR3/CR4 which affects page translation
/// - All kernel mappings must remain valid throughout
/// - Intel SDM requirement: CR3[11:0] must be 0 when toggling CR4.PCIDE
///
/// Callers MUST ensure interrupts are disabled. An interrupt between
/// CR4.PCIDE clear (step 2) and restore (step 4) would find inconsistent CR3/CR4
/// state, potentially corrupting page translation or causing a context switch with
/// PCID disabled. Debug assertion enforces this contract.
///
/// NOTE: This function is NOT NMI-safe. A non-maskable interrupt during CR4.PCIDE
/// manipulation could observe inconsistent page translation state. NMI handlers
/// must only access kernel-space mappings, which remain valid throughout this
/// sequence. The window is extremely small (4 control register writes).
#[inline]
unsafe fn flush_all_pcid_without_invpcid() {
    // Assert interrupts are disabled to catch contract violations in debug builds.
    debug_assert!(
        !x86_64::instructions::interrupts::are_enabled(),
        "flush_all_pcid_without_invpcid: interrupts must be disabled during CR3/CR4 manipulation"
    );
    // Read current CR3 with PCID bits preserved (u16 contains PCID value 0-4095)
    let (frame, raw_pcid) = Cr3::read_raw();

    // Read current CR4
    let cr4 = Cr4::read();

    // Step 1: Ensure CR3[11:0]=0 before touching PCIDE (Intel SDM requirement)
    // Using empty() flags - no cache flags when PCID is in use
    Cr3::write(frame, Cr3Flags::empty());

    // Step 2: Clear CR4.PCIDE
    // Intel SDM: "If CR4.PCIDE was 1 before the MOV to CR4, any TLB entries
    // established with any PCID are invalidated."
    let mut cr4_no_pcid = cr4;
    cr4_no_pcid.remove(Cr4Flags::PCID);
    Cr4::write(cr4_no_pcid);

    // Step 3: Reload CR3 to serialize the invalidation (PCIDE=0, low bits=0)
    Cr3::write(frame, Cr3Flags::empty());

    // Step 4: Restore CR4.PCIDE
    // Intel SDM: "Software can set CR4.PCIDE to 1 only if CR3[11:0] = 000H"
    // CR3[11:0] is 0 from the write above, so this is safe
    Cr4::write(cr4);

    // Step 5: Restore original CR3 with PCID
    // This sets up the correct PCID for the current execution context
    Cr3::write_raw(frame, raw_pcid);
}

#[inline]
fn is_untracked_foreign_pcid(pcid: u16) -> bool {
    if pcid == 0 {
        return false;
    }
    !(kpti_pcid_active() && is_kpti_reserved_pcid(pcid))
}

/// Flush a single virtual page locally across all active PCIDs for the current
/// address space.
///
/// Under fixed 2-PCID KPTI (`kpti_pcid_active()`), `invlpg` alone invalidates
/// only the currently loaded PCID (`KPTI_KERNEL_PCID` in Ring 0) and would
/// leave stale Ring-3 translations in `KPTI_USER_PCID`. We invalidate the
/// current PCID and `KPTI_USER_PCID`, and for kernel-half addresses also
/// invalidate PCID 0 and `KPTI_KERNEL_PCID`.
#[inline]
pub fn flush_page_local(addr: VirtAddr) {
    let raw = addr.as_u64() & !(PAGE_SIZE - 1);
    if kpti_pcid_active() {
        // SAFETY: `kpti_pcid_active()` guarantees `INVPCID` is supported on
        // every online CPU and KPTI PCIDs are within 0..=4095.
        unsafe {
            tlb::flush(VirtAddr::new(raw));
            invpcid_address(KPTI_USER_PCID, raw);
            if raw >= USER_HALF_END {
                invpcid_address(0, raw);
                invpcid_address(KPTI_KERNEL_PCID, raw);
            }
        }
    } else {
        tlb::flush(VirtAddr::new(raw));
    }
}

/// Flush all non-global TLB entries locally, using INVPCID if available.
///
/// This is more efficient than CR3 reload when INVPCID type 2 is available,
/// as it doesn't require reading/writing CR3.
///
/// # R74-1 Enhancement: PCID-Aware Flush
///
/// Three code paths:
/// 1. **INVPCID available**: Use INVPCID type 2 (most efficient, flushes all PCIDs)
/// 2. **PCID enabled, no INVPCID**: Toggle CR4.PCIDE to flush all PCIDs
/// 3. **No PCID**: Standard CR3 reload (fastest, no PCID tracking overhead)
///
///    Made `pub` to allow other kernel crates (security, arch) to use
///    the PCID-aware flush path instead of raw `tlb::flush_all()`.
///
/// This is the **single flush API** that all kernel code should use for local
/// TLB invalidation. Direct calls to `x86_64::instructions::tlb::flush_all()`
/// bypass PCID generation tracking and may leave stale entries.
#[inline]
pub fn flush_all_local() {
    if is_invpcid_available() {
        // INVPCID type 2: flush all non-global entries for all PCIDs
        // Most efficient path - single instruction
        unsafe { invpcid_all_nonglobal() };
    } else if is_pcid_enabled() {
        // Enhancement: PCID without INVPCID
        // Toggle CR4.PCIDE to invalidate all PCID-tagged translations
        // More expensive (4 control register writes) but necessary for correctness
        //
        // Wrap in without_interrupts() to satisfy the IRQ-disabled contract.
        // An interrupt during CR3/CR4 manipulation would find inconsistent page translation
        // state, potentially causing page faults or TLB corruption in the interrupt handler.
        x86_64::instructions::interrupts::without_interrupts(|| {
            unsafe { flush_all_pcid_without_invpcid() };
        });
    } else {
        // No PCID: standard CR3 reload flushes all non-global TLB entries
        // This is the legacy path for older CPUs
        tlb::flush_all();
    }
}

/// Register a CPU as online (legacy interface, uses current CPU ID).
///
/// This function MUST be called by the SMP bring-up code when each AP (Application Processor)
/// is initialized. The BSP (Boot Strap Processor) is already counted (initial value is 1).
///
/// # Safety
///
/// This function is safe to call from any context, but should only be called once per CPU
/// during SMP initialization.
pub fn register_cpu_online() {
    let cpu_id = try_current_registered_cpu_id()
        .expect("cannot publish TLB online state for an unregistered LAPIC identity");
    register_cpu_online_with_id(cpu_id);
}

/// Register a specific CPU as online by its ID.
///
/// This is the preferred interface when the CPU ID is known (e.g., from AP trampoline data).
/// Delegates the corresponding online publication to cpu_local's authoritative
/// mask with its serialized lifecycle ordering.
///
/// # Arguments
///
/// * `cpu_id` - The logical CPU index (0 = BSP, 1+ = APs)
pub fn register_cpu_online_with_id(cpu_id: usize) {
    // `cpu_local` owns the lifecycle transaction and validates the reciprocal
    // LAPIC registration under its topology lock. Keeping this compatibility
    // entry point as a delegation prevents TLB/IPI and KCOV from observing
    // different online masks or a duplicate-only count increment.
    cpu_local::mark_cpu_online_with_id(cpu_id);
}

/// Check if a specific CPU is marked as online.
///
/// Reads cpu_local's authoritative registered-and-online bitmap.
///
/// # R68-6 FIX: Made public for IPI layer
///
/// The IPI layer needs to check online status before sending IPIs to avoid targeting
/// CPUs that have LAPIC IDs registered but haven't completed initialization yet.
#[inline]
pub fn is_cpu_online(cpu_id: usize) -> bool {
    cpu_local::is_cpu_online(cpu_id)
}

/// Get the number of online CPUs.
///
/// Returns the current count of online CPUs. Useful for debugging and SMP validation.
pub fn online_cpu_count() -> u64 {
    cpu_local::num_online_cpus() as u64
}

// ============================================================================
// CR3 Tracking for Optimized TLB Shootdown
// ============================================================================

/// Record that a non-zero PCID (1..=4095) has been allocated or loaded.
///
/// Fail-closed H4 gate: once latched, `collect_target_cpus` falls back to
/// broadcast shootdowns so stale TLB entries retained under another PCID on a
/// remote CPU can never be skipped.
#[inline]
pub fn note_nonzero_pcid_in_use() {
    NONZERO_PCID_ACTIVE.store(true, Ordering::Release);
}

#[inline]
fn is_nonzero_pcid_active() -> bool {
    NONZERO_PCID_ACTIVE.load(Ordering::Acquire)
}

#[inline]
fn current_cr3_pcid() -> u16 {
    if is_pcid_enabled() {
        Cr3::read_raw().1 & 0x0FFF
    } else {
        0
    }
}

/// Publish the next CR3 BEFORE loading it, with interrupts disabled. The
/// serializing CR3 write flushes translations after publication; until then no
/// user address may be accessed. Paired with the target scan's fence, either
/// the requester sees this CPU or the new root load sees its PTE changes.
/// No lock, allocation, or lazy initialization is reachable here.
pub fn track_cr3_switch(new_cr3: u64) {
    let pcid = (new_cr3 & 0x0FFF) as u16;
    if is_untracked_foreign_pcid(pcid) {
        note_nonzero_pcid_in_use();
    }
    let canonical = new_cr3 & !0x0FFF;
    let cpu_id = current_cpu_id();
    if let Some(slot) = CURRENT_CPU_SINGLE_MM.get(cpu_id) {
        slot.0.store(false, Ordering::Release);
    }
    if let Some(mb_slot) = CPU_MEMBARRIER_SLOTS.get(cpu_id) {
        mb_slot.global_registered.store(false, Ordering::SeqCst);
    }
    if let Some(slot) = CPU_ACTIVE_CR3.get(cpu_id) {
        slot.0.store(canonical, Ordering::SeqCst);
    }
}

/// Record whether the user address space just activated on this CPU is owned
/// exclusively by the current task (`Arc::strong_count(&mm) == 1 && space != 0`).
///
/// Must only be set `true` after `activate_memory_space()` has switched to that
/// task's CR3, and cleared via [`clear_current_cpu_single_mm`] before any
/// `CLONE_VM` sibling sharing the `MmState` can be scheduled.
#[inline]
pub fn set_current_cpu_single_mm(exclusive: bool) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu_id = current_cpu_id();
        if let Some(slot) = CURRENT_CPU_SINGLE_MM.get(cpu_id) {
            slot.0.store(exclusive, Ordering::Release);
        }
    });
}

/// Clear the current CPU's single-owner address-space fast-path hint (fail-closed).
#[inline]
pub fn clear_current_cpu_single_mm() {
    set_current_cpu_single_mm(false);
}

/// Fast local-only eligibility check for single-owner user address spaces.
///
/// Soundness:
/// - `CURRENT_CPU_SINGLE_MM[self_id] == true` guarantees no other task shares
///   this `MmState` / CR3 (cleared fail-closed on every `track_cr3_switch`,
///   idle/boot CR3, `exec`, and before publishing any `CLONE_VM` sibling).
/// - Prior CPUs that ever ran this task flushed its TLB via `NOFLUSH=0` CR3
///   load + `invpcid_single_context(KPTI_USER_PCID)` before releasing `on_cpu`.
/// - `fence(SeqCst)` + `TEMP_AS_ACTIVE_COUNT.load(SeqCst) == 0` forms a Dekker
///   pair with `with_temporary_address_space()`'s `fetch_add(1, SeqCst)` before
///   loading a foreign CR3.
#[inline]
fn can_use_single_mm_local_flush(self_id: usize) -> bool {
    if !CURRENT_CPU_SINGLE_MM
        .get(self_id)
        .is_some_and(|slot| slot.0.load(Ordering::Acquire))
    {
        return false;
    }
    if is_nonzero_pcid_active() {
        return false;
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    TEMP_AS_ACTIVE_COUNT.0.load(Ordering::SeqCst) == 0
}

/// Publish this CPU's currently active CR3 root and serialize with a local
/// CR3 reload (flushing any pre-publication non-global TLB entries).
///
/// Must be called on the BSP before SMP bring-up and on each AP with `IF=0`
/// strictly before `register_cpu_online()` so no online CPU lingers in the
/// untracked `0` state.
pub fn track_current_cr3() {
    x86_64::instructions::interrupts::without_interrupts(|| {
        if is_pcid_enabled() {
            let (frame, raw) = Cr3::read_raw();
            let pcid = raw & 0x0FFF;
            if is_untracked_foreign_pcid(pcid) {
                note_nonzero_pcid_in_use();
            }
            track_cr3_switch(frame.start_address().as_u64());
            unsafe {
                Cr3::write_raw(frame, pcid);
            }
        } else {
            let (frame, flags) = Cr3::read();
            track_cr3_switch(frame.start_address().as_u64());
            unsafe {
                Cr3::write(frame, flags);
            }
        }
    });
}

/// Run bounded usercopy in a retained foreign address space, tracking both
/// entry and restoration. Long callbacks must service the shootdown mailbox
/// while interrupts are disabled, and must not take locks that require IRQs.
///
/// # Safety
/// The target root must remain alive throughout the callback. Both roots must
/// map the kernel and current stack identically. The callback must not schedule.
pub unsafe fn with_temporary_address_space<R>(
    target: x86_64::structures::paging::PhysFrame,
    f: impl FnOnce() -> R,
) -> R {
    struct TempAsCountGuard;
    impl TempAsCountGuard {
        #[inline]
        fn enter() -> Self {
            // lint-fetch-add: allow (paired temporary-AS active refcount, bounded by MAX_CPUS)
            TEMP_AS_ACTIVE_COUNT.0.fetch_add(1, Ordering::SeqCst);
            Self
        }
    }
    impl Drop for TempAsCountGuard {
        #[inline]
        fn drop(&mut self) {
            TEMP_AS_ACTIVE_COUNT.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    x86_64::instructions::interrupts::without_interrupts(|| {
        // Declared FIRST so it drops LAST — strictly AFTER CR3 is restored and
        // `handle_shootdown_ipi()` has drained any queued shootdowns.
        let _temp_guard = TempAsCountGuard::enter();
        let saved_mb_epoch = membarrier_global_reg_epoch();
        let saved_mb_in_flight = membarrier_global_reg_in_flight();
        let saved_mb_global = saved_mb_in_flight
            || CPU_MEMBARRIER_SLOTS
                .get(current_cpu_id())
                .is_some_and(|s| s.global_registered.load(Ordering::SeqCst));
        if kpti_pcid_active() {
            struct RestoreRootPcid(u64, u16, bool, u64);
            impl Drop for RestoreRootPcid {
                fn drop(&mut self) {
                    track_cr3_switch(self.0);
                    unsafe {
                        write_cr3_pcid(self.0, self.1, false);
                        // Flush all non-global PCIDs (including PCID 0 where
                        // `target_phys` ran and `KPTI_USER_PCID`), leaving zero
                        // stale foreign-AS entries in any PCID.
                        invpcid_all_nonglobal();
                    }
                    if should_restore_membarrier_global_registered(self.2, self.3) {
                        if let Some(slot) = CPU_MEMBARRIER_SLOTS.get(current_cpu_id()) {
                            slot.global_registered.store(true, Ordering::SeqCst);
                        }
                    }
                    // A request queued while IF=0 must be acknowledged before the
                    // caller resumes; this also handles foreign-root COW faults.
                    handle_shootdown_ipi();
                    handle_membarrier_ipi();
                }
            }
            let (saved_frame, saved_raw) = Cr3::read_raw();
            let saved_phys = saved_frame.start_address().as_u64();
            let saved_pcid = saved_raw & 0x0FFF;
            let _restore = RestoreRootPcid(saved_phys, saved_pcid, saved_mb_global, saved_mb_epoch);
            let target_phys = target.start_address().as_u64();
            track_cr3_switch(target_phys);
            // Flush even for an equal root: a previously untracked CPU must not
            // carry translations from before its publication into the callback.
            unsafe {
                write_cr3_pcid(target_phys, 0, false);
                invpcid_single_context(KPTI_USER_PCID);
            }
            handle_shootdown_ipi();
            handle_membarrier_ipi();
            return f();
        }
        struct RestoreRoot(x86_64::structures::paging::PhysFrame, Cr3Flags, bool, u64);
        impl Drop for RestoreRoot {
            fn drop(&mut self) {
                track_cr3_switch(self.0.start_address().as_u64());
                unsafe {
                    Cr3::write(self.0, self.1);
                }
                if should_restore_membarrier_global_registered(self.2, self.3) {
                    if let Some(slot) = CPU_MEMBARRIER_SLOTS.get(current_cpu_id()) {
                        slot.global_registered.store(true, Ordering::SeqCst);
                    }
                }
                // A request queued while IF=0 must be acknowledged before the
                // caller resumes; this also handles foreign-root COW faults.
                handle_shootdown_ipi();
                handle_membarrier_ipi();
            }
        }
        let (saved, flags) = Cr3::read();
        let _restore = RestoreRoot(saved, flags, saved_mb_global, saved_mb_epoch);
        track_cr3_switch(target.start_address().as_u64());
        // Flush even for an equal root: a previously untracked CPU must not
        // carry translations from before its publication into the callback.
        unsafe {
            Cr3::write(target, flags);
        }
        handle_shootdown_ipi();
        handle_membarrier_ipi();
        f()
    })
}

/// Get the current CPU's tracked CR3 value.
///
/// Returns 0 if no CR3 has been tracked for this CPU yet.
#[inline]
pub fn current_cpu_cr3() -> u64 {
    tracked_cr3_for_cpu(current_cpu_id())
}

/// Issue #109 §4.2: read a specific CPU's tracked canonical CR3 root directly
/// without re-querying `current_cpu_id()`.
#[inline(always)]
pub fn tracked_cr3_for_cpu(cpu_id: usize) -> u64 {
    CPU_ACTIVE_CR3
        .get(cpu_id)
        .map(|slot| slot.0.load(Ordering::Acquire))
        .unwrap_or(0)
}

/// Register the function used to send the TLB shootdown IPI.
///
/// This is called by the arch IPI layer to avoid a circular dependency from `mm` to `arch`.
/// Must be called during early boot before any TLB shootdown operations with SMP.
pub fn register_ipi_sender(sender: TlbIpiSender) {
    TLB_IPI_SENDER.store(sender as usize, Ordering::Release);
}

/// Register the function used to send the dedicated barrier-only membarrier IPI.
pub fn register_membarrier_ipi_sender(sender: TlbIpiSender) {
    MEMBARRIER_IPI_SENDER.store(sender as usize, Ordering::Release);
}

fn membarrier_ipi_sender() -> Option<TlbIpiSender> {
    let ptr = MEMBARRIER_IPI_SENDER.load(Ordering::Acquire);
    if ptr == 0 {
        None
    } else {
        // SAFETY: pointer was written from a real function in `register_membarrier_ipi_sender`.
        Some(unsafe { mem::transmute::<usize, fn(usize)>(ptr) })
    }
}

/// Read the global `MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED` registration epoch.
#[inline]
pub fn membarrier_global_reg_epoch() -> u64 {
    MEMBARRIER_GLOBAL_REG_EPOCH.load(Ordering::SeqCst)
}

/// Return `true` while any CPU is inside `note_current_mm_membarrier_global_registered`.
#[inline]
pub fn membarrier_global_reg_in_flight() -> bool {
    MEMBARRIER_GLOBAL_REG_IN_FLIGHT.load(Ordering::SeqCst) != 0
}

/// Return `true` when restoring a user address space must mark this CPU
/// `global_registered = true` (either already registered or a concurrent
/// global registration ran/is running since `saved_epoch`).
#[inline]
pub fn should_restore_membarrier_global_registered(
    saved_registered: bool,
    saved_epoch: u64,
) -> bool {
    saved_registered
        || membarrier_global_reg_in_flight()
        || membarrier_global_reg_epoch() != saved_epoch
}

/// Publish whether the address space currently running on this CPU has
/// registered for `MEMBARRIER_CMD_GLOBAL_EXPEDITED`.
///
/// Called right after `activate_memory_space_exclusive` / `track_cr3_switch`
/// (which cleared the flag fail-closed to `false`). Only sets `true` so a
/// concurrent `REGISTER_GLOBAL_EXPEDITED` on another CPU can never have its
/// `true` publication overwritten with `false`.
#[inline]
pub fn set_current_cpu_membarrier_global_registered(registered: bool) {
    if !registered {
        return;
    }
    let set_flag = || {
        let cpu_id = current_cpu_id();
        if let Some(slot) = CPU_MEMBARRIER_SLOTS.get(cpu_id) {
            slot.global_registered.store(true, Ordering::SeqCst);
        }
    };
    #[cfg(not(any(test, feature = "host_harness")))]
    x86_64::instructions::interrupts::without_interrupts(set_flag);
    #[cfg(any(test, feature = "host_harness"))]
    set_flag();
}

/// Return `(membarrier_barriers, membarrier_ipis)` counters.
#[inline]
pub fn membarrier_stats() -> (u64, u64) {
    (
        STATS_MEMBARRIER_BARRIERS.load(Ordering::Relaxed),
        STATS_MEMBARRIER_IPIS.load(Ordering::Relaxed),
    )
}

/// Get the registered IPI sender function, if any.
fn tlb_ipi_sender() -> Option<TlbIpiSender> {
    let ptr = TLB_IPI_SENDER.load(Ordering::Acquire);
    if ptr == 0 {
        None
    } else {
        // Safety: pointer was written from a real function in register_ipi_sender()
        Some(unsafe { mem::transmute::<usize, fn(usize)>(ptr) })
    }
}

/// Assert that we're in single-core mode or have IPI sender registered.
///
/// This function should be called at boot time or before any TLB shootdown
/// operation to ensure we don't silently run with broken SMP support.
///
/// # Panics
///
/// Panics if multiple CPUs are online but IPI sender is not registered.
#[inline]
fn assert_single_core_mode() {
    let cpu_count = cpu_local::num_online_cpus() as u64;
    if cpu_count > 1 && tlb_ipi_sender().is_none() {
        panic!(
            "TLB shootdown called with {} CPUs online but IPI sender not registered! \
             This is a critical bug - stale TLB entries may cause memory corruption. \
             Register the TLB IPI sender before enabling SMP.",
            cpu_count
        );
    }

    // Also check current CPU ID as a secondary guard
    let cpu_id = current_cpu_id();
    if cpu_id != 0 && tlb_ipi_sender().is_none() {
        panic!(
            "TLB shootdown called on CPU {} but IPI sender not registered! \
             This is a critical bug - stale TLB entries may cause memory corruption.",
            cpu_id
        );
    }
}

/// Get the current CR3 value (page table base)
#[inline]
fn current_cr3_value() -> u64 {
    Cr3::read().0.start_address().as_u64()
}

/// Get a reference to a specific CPU's TLB shootdown mailbox
fn mailbox_for_cpu(cpu_id: usize) -> Option<&'static TlbShootdownMailbox> {
    PER_CPU_DATA.get_cpu(cpu_id).map(|data| data.tlb_mailbox())
}

/// Force-initialize the per-CPU mailbox storage used by every shootdown path.
///
/// `CpuLocal` allocates its fixed slot array on first access. Callers that must
/// guarantee an allocation-free TLB flush after committing page-table state
/// invoke this in process/boot context before beginning that transaction.
pub fn force_init_tlb_shootdown_locals() {
    PER_CPU_DATA.force_init();
}

/// H1 (Issue #109 §1.2): resolve the canonical address-space root (`kernel_cr3`)
/// for a shootdown initiated on `self_id`.
///
/// Returns `0` (forcing a fail-closed broadcast) if hardware CR3 disagrees with
/// `CPU_ACTIVE_CR3[self_id]` in any way other than a consistent KPTI dual-root
/// Ring-3 `#PF` (where hardware CR3 is `kpti_user_cr3` while the tracked
/// canonical root is `kpti_kernel_cr3`).
#[inline]
fn resolve_canonical_shootdown_cr3(
    hw_cr3: u64,
    tracked_cr3: u64,
    kpti_snapshot: Option<(u64, u64)>,
) -> u64 {
    let hw = hw_cr3 & !0x0FFF;
    let tracked = tracked_cr3 & !0x0FFF;
    if hw == 0 {
        return 0;
    }
    if hw == tracked {
        return hw;
    }
    if tracked != 0 {
        if let Some((user_cr3, kernel_cr3)) = kpti_snapshot {
            if hw == (user_cr3 & !0x0FFF) && tracked == (kernel_cr3 & !0x0FFF) {
                return tracked;
            }
        }
    }
    0
}

/// Resolve the canonical shootdown CR3 on the pinned current CPU `self_id`.
///
/// Fast path (`hw_cr3 == tracked_cr3 != 0`) avoids touching `PER_CPU_DATA`.
/// On mismatch (e.g. Ring-3 `#PF` CoW running on KPTI `user_cr3`), takes a
/// single non-blocking seqlock snapshot of `(kpti_user_cr3, kpti_kernel_cr3)`;
/// any concurrent update or unexpected mismatch fails closed to `0` (broadcast).
#[inline]
fn canonical_shootdown_cr3(self_id: usize) -> u64 {
    let hw_cr3 = current_cr3_value();
    let tracked_cr3 = CPU_ACTIVE_CR3
        .get(self_id)
        .map(|slot| slot.0.load(Ordering::SeqCst))
        .unwrap_or(0);
    if hw_cr3 != 0 && hw_cr3 == tracked_cr3 {
        return hw_cr3;
    }
    let kpti_snapshot = PER_CPU_DATA.get_cpu(self_id).and_then(|pcpu| {
        let seq1 = pcpu.kpti_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 {
            return None;
        }
        let user_cr3 = pcpu.kpti_user_cr3.load(Ordering::Acquire);
        let kernel_cr3 = pcpu.kpti_kernel_cr3.load(Ordering::Acquire);
        let seq2 = pcpu.kpti_seq.load(Ordering::Acquire);
        if seq1 == seq2 {
            Some((user_cr3, kernel_cr3))
        } else {
            None
        }
    });
    resolve_canonical_shootdown_cr3(hw_cr3, tracked_cr3, kpti_snapshot)
}

/// H3 (Issue #109 §1.2): return true if `[start, start + len)` touches the
/// non-canonical hole, overflows, or overlaps the shared kernel high-half.
#[inline]
fn range_touches_kernel_half(start: VirtAddr, len: usize) -> bool {
    let s = start.as_u64();
    if s >= USER_HALF_END {
        return true;
    }
    match s.checked_add(len as u64) {
        Some(end) => end > USER_HALF_END,
        None => true,
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum TargetSelectionKind {
    TargetedIpi,
    TargetedZeroIpi,
    BroadcastFallback,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct TargetSelection {
    targets: CpuMask,
    kind: TargetSelectionKind,
}

/// Pure target-CPU selection logic shared by production shootdowns and hosted
/// unit tests (Issue #109 §1.2).
///
/// # Safety Contract
///
/// Caller must have issued `fence(Ordering::SeqCst)` after mutating PTEs and
/// before invoking `read_active_cr3` (which must load with `Ordering::SeqCst`).
fn select_target_cpus_from_state(
    target_cr3: u64,
    self_id: usize,
    online_mask: u64,
    max_tracked: usize,
    nonzero_pcid_active: bool,
    mut has_lapic: impl FnMut(usize) -> bool,
    mut read_active_cr3: impl FnMut(usize) -> u64,
) -> TargetSelection {
    let mut targets = CpuMask::empty();
    let remote_online = if self_id < u64::BITS as usize {
        online_mask & !(1u64 << self_id)
    } else {
        online_mask
    };

    // Broadcast when requested explicitly (CR3=0, e.g. shared kernel mappings
    // or fail-closed canonical CR3 resolution) or when non-zero PCIDs are in
    // use (H4 fail-closed guard).
    if target_cr3 == 0 || nonzero_pcid_active {
        let mut remaining = remote_online;
        while remaining != 0 {
            let cpu = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            if cpu < max_tracked && has_lapic(cpu) {
                targets.insert(cpu);
            }
        }
        return TargetSelection {
            targets,
            kind: TargetSelectionKind::BroadcastFallback,
        };
    }

    // Targeted sparse scan over online remote CPUs only.
    // Fail-closed (H2): any online remote CPU with tracked CR3 == 0 (untracked)
    // is conservatively included. Only CPUs proven to hold a different non-zero
    // CR3 (`seen != 0 && seen != target_cr3`) are skipped.
    let mut remaining = remote_online;
    while remaining != 0 {
        let cpu = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        if cpu >= max_tracked || !has_lapic(cpu) {
            continue;
        }
        let seen = read_active_cr3(cpu);
        if seen == 0 || seen == target_cr3 {
            targets.insert(cpu);
        }
    }

    let kind = if targets.is_empty() {
        TargetSelectionKind::TargetedZeroIpi
    } else {
        TargetSelectionKind::TargetedIpi
    };
    TargetSelection { targets, kind }
}

/// Collect target CPUs for TLB shootdown based on address space tracking.
///
/// + Issue #109 §1.2: Uses a sparse scan over `online_cpu_mask()` of
/// 64B-aligned per-CPU `SeqCst` CR3 snapshots. When every remote online CPU is
/// tracked on a different non-zero CR3 (and PCID=0/NOFLUSH=0 holds), returns an
/// empty `CpuMask` (0 remote IPIs) instead of broadcasting. Untracked (`0`)
/// remote CPUs, `target_cr3 == 0`, and non-zero PCIDs all fail closed.
fn collect_target_cpus(target_cr3: u64) -> CpuMask {
    core::sync::atomic::fence(Ordering::SeqCst);
    let self_id = current_cpu_id();
    let online = cpu_local::online_cpu_mask();
    let max_tracked = core::cmp::min(max_cpus(), 64);

    let mut nonzero_pcid = is_nonzero_pcid_active();
    if !nonzero_pcid && is_untracked_foreign_pcid(current_cr3_pcid()) {
        note_nonzero_pcid_in_use();
        nonzero_pcid = true;
    }

    let selection = select_target_cpus_from_state(
        target_cr3,
        self_id,
        online,
        max_tracked,
        nonzero_pcid,
        |cpu| lapic_id_for_cpu(cpu).is_some(),
        |cpu| CPU_ACTIVE_CR3[cpu].0.load(Ordering::SeqCst),
    );

    match selection.kind {
        TargetSelectionKind::TargetedIpi => {
            STATS_TARGETED_SHOOTDOWNS.fetch_add(1, Ordering::Relaxed);
        }
        TargetSelectionKind::TargetedZeroIpi => {
            STATS_TARGETED_SHOOTDOWNS.fetch_add(1, Ordering::Relaxed);
            STATS_TARGETED_ZERO_IPI.fetch_add(1, Ordering::Relaxed);
        }
        TargetSelectionKind::BroadcastFallback => {
            STATS_BROADCAST_FALLBACK.fetch_add(1, Ordering::Relaxed);
        }
    }

    selection.targets
}

/// Enqueue a TLB shootdown request into a CPU's mailbox queue.
///
/// # R72: Queue-Based Mailbox
///
/// Instead of spin-waiting for the previous request to be ACKed before posting,
/// this enqueues the request into a bounded ring buffer. The queue allows multiple
/// requests to be batched, reducing serialization and IPI overhead.
///
/// # Issue #109 §1.1 (H2): Per-Mailbox FIFO Completion Ticket
///
/// Under split per-address-space page-table locks, multiple CPUs can enqueue
/// shootdowns to the same target mailbox concurrently. Returning the target
/// mailbox's strictly monotonic FIFO ticket (`tail + 1`) from the CAS ensures
/// `wait_for_acks` waits until `mailbox.head >= ticket`, preventing an
/// out-of-order global generation from prematurely acknowledging an entry
/// that the consumer has not yet flushed.
///
/// # R106-5 FIX: Graceful Fallback on Saturation
///
/// Returns `Some(ticket)` on enqueue, or `None` when the queue is saturated so
/// the caller falls back to a full-flush `request_gen` epoch.
/// Issue #109 rollup audit (ASTRA-2): Drain any pending shootdown requests
/// targeting this CPU while spinning on a remote mailbox or ACK wait.
///
/// Under split page-table locks (`AS_PT_LOCKS` + `KERNEL_PT_LOCK`), two CPUs
/// can concurrently execute `IF=0` page-table transactions and shoot down each
/// other (e.g., per-AS CoW fault vs shared kernel-stack rollback). Masking
/// interrupts around [`handle_shootdown_ipi`] preserves its single-consumer
/// invariant whether the caller entered with `IF=0` or `IF=1`, without ever
/// enabling interrupts inside a protected page-table critical section.
#[inline]
pub(crate) fn drain_local_mailbox_while_waiting() {
    #[cfg(not(test))]
    {
        if has_pending_shootdown() || has_pending_membarrier() {
            x86_64::instructions::interrupts::without_interrupts(|| {
                if has_pending_shootdown() {
                    handle_shootdown_ipi();
                }
                if has_pending_membarrier() {
                    handle_membarrier_ipi();
                }
            });
        }
    }
}

/// Service any pending TLB shootdown targeting this CPU when already running
/// with interrupts disabled (e.g., inside a long page-table critical section).
///
/// Fast-path is 4 Acquire loads on the local CPU's cache line when idle.
#[inline]
pub fn drain_local_mailbox_if_pending() {
    #[cfg(not(test))]
    {
        if has_pending_shootdown() || has_pending_membarrier() {
            x86_64::instructions::interrupts::without_interrupts(|| {
                if has_pending_shootdown() {
                    handle_shootdown_ipi();
                }
                if has_pending_membarrier() {
                    handle_membarrier_ipi();
                }
            });
        }
    }
}

fn enqueue_mailbox(mailbox: &TlbShootdownMailbox, cr3: u64, start: u64, len: u64) -> Option<u64> {
    let ticks_per_ms = tsc_ticks_per_ms();
    let timeout_tsc = MAILBOX_WAIT_TIMEOUT_MS.saturating_mul(ticks_per_ms);
    let mut last_tsc = read_tsc();
    let mut elapsed_tsc = 0u64;
    let mut frozen_spins = 0u64;
    let mut spins = 0u64;

    loop {
        let head = mailbox.head.load(Ordering::Acquire);
        let tail = mailbox.tail.load(Ordering::Acquire);

        // Check if queue has space: tail - head < queue_len
        if tail.wrapping_sub(head) < TLB_SHOOTDOWN_QUEUE_LEN as u64 {
            // Mask local interrupts across slot-claim CAS + entry publication so
            // an IRQ/shootdown IPI cannot preempt this CPU while `entry.generation`
            // is still 0 (which would deadlock any consumer spinning in
            // `handle_shootdown_ipi` with `IF == 0`).
            let publish = || -> Option<u64> {
                if mailbox
                    .tail
                    .compare_exchange_weak(tail, tail + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    let ticket = tail.wrapping_add(1);
                    let pub_marker = if ticket == 0 { 1 } else { ticket };
                    // Successfully claimed slot, write entry
                    let slot = (tail as usize) % TLB_SHOOTDOWN_QUEUE_LEN;
                    let entry = &mailbox.entries[slot];

                    // Write entry fields with Relaxed ordering
                    entry.cr3.store(cr3, Ordering::Relaxed);
                    entry.start.store(start, Ordering::Relaxed);
                    entry.len.store(len, Ordering::Relaxed);

                    // Publish entry by storing non-zero marker with Release
                    entry.generation.store(pub_marker, Ordering::Release);
                    return Some(ticket);
                }
                None
            };
            #[cfg(not(feature = "host_harness"))]
            let claimed = x86_64::instructions::interrupts::without_interrupts(publish);
            #[cfg(feature = "host_harness")]
            let claimed = publish();
            if let Some(ticket) = claimed {
                return Some(ticket);
            }
            // CAS failed, retry
        } else {
            // Queue is full, need to wait — service our own mailbox first so a
            // reciprocal IF=0 shootdown sender waiting on us can make progress.
            drain_local_mailbox_while_waiting();
            spins = spins.wrapping_add(1);
            if (spins & 63) == 0 {
                let now = read_tsc();
                let delta = now.saturating_sub(last_tsc);
                last_tsc = now;
                if delta == 0 {
                    frozen_spins = frozen_spins.saturating_add(64);
                } else {
                    elapsed_tsc = elapsed_tsc.saturating_add(delta);
                    frozen_spins = 0;
                }
                if elapsed_tsc >= timeout_tsc || frozen_spins >= MAX_FROZEN_TSC_SPINS {
                    // Graceful fallback instead of panic.
                    // Use non-blocking ring-only logging (never acquire VGA/UART locks under IF=0/PT_LOCK).
                    klog::ring_only_print(format_args!(
                        "[TLB][R106-5] shootdown mailbox saturated (head={}, tail={}) after {} ms ({} spins); falling back to full flush\n",
                        head,
                        tail,
                        elapsed_tsc / ticks_per_ms,
                        spins
                    ));
                    return None;
                }
            }
        }

        spin_loop();
    }
}

/// Post shootdown requests to all target CPUs' mailboxes.
///
/// Returns `(fallback_cpus, target_tickets)` where `target_tickets[cpu]` holds:
/// - for normal queued entries (`cpu` not in `fallback_cpus`): the per-mailbox
///   FIFO completion ticket (`tail + 1`), completed when `head >= ticket`;
/// - for saturated-mailbox fallbacks (`cpu` in `fallback_cpus`): the per-mailbox
///   atomic fallback epoch (`request_gen.fetch_add(1) + 1`), completed when
///   `ack_gen >= ticket`.
fn post_requests(targets: CpuMask, cr3: u64, start: u64, len: u64) -> (CpuMask, [u64; 64]) {
    let mut fallback_cpus = CpuMask::empty();
    let mut target_tickets = [0u64; 64];
    for cpu in targets.iter() {
        // A target CPU MUST have an initialized mailbox. If it doesn't,
        // this is a critical per-CPU initialization failure that would silently skip
        // TLB flushes, risking use-after-free from stale TLB entries.
        let mailbox = mailbox_for_cpu(cpu).unwrap_or_else(|| {
            panic!(
                "TLB shootdown: CPU {} is in target set but has no mailbox. \
                 This indicates a critical per-CPU initialization failure.",
                cpu
            )
        });
        if let Some(ticket) = enqueue_mailbox(mailbox, cr3, start, len) {
            target_tickets[cpu] = ticket;
        } else {
            // + Issue #109 §1.1 (H2): Queue saturated for this CPU.
            // Atomically mint a strictly-increasing per-mailbox fallback epoch
            // so concurrent MPSC saturated senders can never suffer an
            // out-of-order global generation race on `ack_gen`.
            let fallback_ticket = mailbox.request_gen.fetch_add(1, Ordering::AcqRel) + 1;
            target_tickets[cpu] = fallback_ticket;
            STATS_COALESCED_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            fallback_cpus.insert(cpu);
        }
    }
    (fallback_cpus, target_tickets)
}

/// Send TLB shootdown IPIs to all target CPUs
fn send_ipis(targets: CpuMask, sender: TlbIpiSender) {
    for cpu in targets.iter() {
        sender(cpu);
        STATS_SHOOTDOWN_IPIS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Outcome of a clock-bounded ACK wait loop (shared by production and unit tests).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct AckWaitOutcome {
    acked: bool,
    resends: usize,
    warnings: usize,
    elapsed_ms: u64,
}

/// Issue #109 §1.1 (H2): Check whether `mailbox` has completed this sender's
/// shootdown request. Normal queued requests complete strictly when `head >= ticket`;
/// saturated-mailbox fallbacks complete strictly when `ack_gen >= ticket`.
#[inline]
fn target_mailbox_completed(mailbox: &TlbShootdownMailbox, ticket: u64, is_fallback: bool) -> bool {
    if is_fallback {
        mailbox.ack_gen.load(Ordering::Acquire) >= ticket
    } else {
        mailbox.head.load(Ordering::Acquire) >= ticket
    }
}

/// Check whether every target CPU in `dispatch` has acknowledged its shootdown ticket.
///
/// # R93-9 FIX: Fail-Closed ACK Handling
///
/// Missing mailboxes return `false` (fail-closed) so no target CPU is ever skipped.
#[inline]
fn all_targets_acked(dispatch: &ShootdownDispatch) -> bool {
    dispatch.targets.iter().all(|cpu| {
        let is_fallback = (dispatch.fallback_cpus.0 & (1u64 << cpu)) != 0;
        mailbox_for_cpu(cpu)
            .map(|m| target_mailbox_completed(m, dispatch.target_tickets[cpu], is_fallback))
            // Fail-closed - missing mailbox means NOT acked
            .unwrap_or(false)
    })
}

/// Pure TSC-clock ACK wait state machine shared by production shootdowns and hosted tests.
///
/// Polls `check_acked` in small batches (draining the local mailbox between spins),
/// periodically triggers `on_resend` to re-deliver IPIs to straggling CPUs, emits
/// rate-limited `on_warn` diagnostics, and only times out once `timeout_ms` wall-clock
/// milliseconds have elapsed (or `max_frozen_tsc_spins` if the TSC is frozen).
#[allow(clippy::too_many_arguments)]
fn wait_for_acks_with_clock(
    tsc_per_ms: u64,
    resend_interval_ms: u64,
    warn_first_ms: u64,
    warn_interval_ms: u64,
    timeout_ms: u64,
    max_frozen_tsc_spins: u64,
    mut read_clock: impl FnMut() -> u64,
    mut check_acked: impl FnMut() -> bool,
    mut drain_local: impl FnMut(),
    mut on_resend: impl FnMut(u64),
    mut on_warn: impl FnMut(u64),
) -> AckWaitOutcome {
    if check_acked() {
        core::sync::atomic::fence(Ordering::Release);
        return AckWaitOutcome {
            acked: true,
            resends: 0,
            warnings: 0,
            elapsed_ms: 0,
        };
    }

    let ticks_per_ms = tsc_per_ms.max(1);
    let resend_step = resend_interval_ms.max(1).saturating_mul(ticks_per_ms);
    let warn_step = warn_interval_ms.max(1).saturating_mul(ticks_per_ms);
    let timeout_tsc = timeout_ms.saturating_mul(ticks_per_ms);

    let mut last_tsc = read_clock();
    let mut elapsed_tsc = 0u64;
    let mut frozen_spins = 0u64;
    let frozen_resend_stride = (max_frozen_tsc_spins / 20).max(64);
    let mut next_frozen_resend = frozen_resend_stride;
    let mut next_resend_tsc = resend_step;
    let mut next_warn_tsc = warn_first_ms.max(1).saturating_mul(ticks_per_ms);
    let mut resends = 0usize;
    let mut warnings = 0usize;

    loop {
        for _ in 0..64 {
            if check_acked() {
                core::sync::atomic::fence(Ordering::Release);
                return AckWaitOutcome {
                    acked: true,
                    resends,
                    warnings,
                    elapsed_ms: elapsed_tsc / ticks_per_ms,
                };
            }
            drain_local();
            spin_loop();
        }

        let now = read_clock();
        let delta = now.saturating_sub(last_tsc);
        last_tsc = now;
        if delta == 0 {
            frozen_spins = frozen_spins.saturating_add(64);
        } else {
            elapsed_tsc = elapsed_tsc.saturating_add(delta);
            frozen_spins = 0;
            next_frozen_resend = frozen_resend_stride;
        }

        let elapsed_ms = elapsed_tsc / ticks_per_ms;
        if elapsed_tsc >= timeout_tsc || frozen_spins >= max_frozen_tsc_spins {
            if check_acked() {
                core::sync::atomic::fence(Ordering::Release);
                return AckWaitOutcome {
                    acked: true,
                    resends,
                    warnings,
                    elapsed_ms,
                };
            }
            return AckWaitOutcome {
                acked: false,
                resends,
                warnings,
                elapsed_ms,
            };
        }

        if delta == 0 && frozen_spins >= next_frozen_resend {
            resends = resends.saturating_add(1);
            on_resend(elapsed_ms);
            next_frozen_resend = frozen_spins.saturating_add(frozen_resend_stride);
        }

        if elapsed_tsc >= next_warn_tsc {
            warnings = warnings.saturating_add(1);
            on_warn(elapsed_ms);
            next_warn_tsc = elapsed_tsc.saturating_add(warn_step);
        }

        if elapsed_tsc >= next_resend_tsc {
            resends = resends.saturating_add(1);
            on_resend(elapsed_ms);
            next_resend_tsc = elapsed_tsc.saturating_add(resend_step);
        }
    }
}

/// Get a mask of CPUs that haven't ACKed yet
fn get_unacked_cpus(dispatch: &ShootdownDispatch) -> CpuMask {
    let mut unacked = CpuMask::empty();
    for cpu in dispatch.targets.iter() {
        let is_fallback = (dispatch.fallback_cpus.0 & (1u64 << cpu)) != 0;
        let done = mailbox_for_cpu(cpu)
            .map(|m| target_mailbox_completed(m, dispatch.target_tickets[cpu], is_fallback))
            // Fail-closed - missing mailbox means NOT acked
            .unwrap_or(false);
        if !done {
            unacked.insert(cpu);
        }
    }
    unacked
}

/// Record per-CPU mailbox state into the non-blocking klog ring buffer only
/// (never acquiring VGA display or serial UART locks while holding `AS_PT_LOCK` / `IF=0`).
fn log_unacked_cpu_diagnostics(
    dispatch: &ShootdownDispatch,
    unacked: CpuMask,
    elapsed_ms: u64,
    fatal: bool,
) {
    let self_cpu = current_cpu_id();
    let tag = if fatal { "TIMEOUT" } else { "slow shootdown" };
    for cpu in unacked.iter() {
        let is_fallback = (dispatch.fallback_cpus.0 & (1u64 << cpu)) != 0;
        let ticket = dispatch.target_tickets[cpu];
        let active_cr3 = CPU_ACTIVE_CR3
            .get(cpu)
            .map(|slot| slot.0.load(Ordering::Relaxed))
            .unwrap_or(0);
        if let Some(m) = mailbox_for_cpu(cpu) {
            let head = m.head.load(Ordering::Relaxed);
            let tail = m.tail.load(Ordering::Relaxed);
            let ack_gen = m.ack_gen.load(Ordering::Relaxed);
            let req_gen = m.request_gen.load(Ordering::Relaxed);
            klog::ring_only_print(format_args!(
                "[TLB] {} gen={} from cpu={} -> target cpu={} ({}ms elapsed, fallback={}, ticket={}, head={}, tail={}, ack_gen={}, req_gen={}, cr3=0x{:x})\n",
                tag,
                dispatch.generation,
                self_cpu,
                cpu,
                elapsed_ms,
                is_fallback,
                ticket,
                head,
                tail,
                ack_gen,
                req_gen,
                active_cr3
            ));
        }
    }
}

/// Wait for ACKs using calibrated wall-clock TSC deadlines with periodic IPI resends.
fn wait_for_acks_with_retry(dispatch: &ShootdownDispatch, sender: TlbIpiSender) -> bool {
    let outcome = wait_for_acks_with_clock(
        tsc_ticks_per_ms(),
        IPI_RESEND_INTERVAL_MS,
        IPI_WARN_FIRST_MS,
        IPI_WARN_INTERVAL_MS,
        IPI_ACK_TIMEOUT_MS,
        MAX_FROZEN_TSC_SPINS,
        read_tsc,
        || all_targets_acked(dispatch),
        drain_local_mailbox_while_waiting,
        |_elapsed_ms| {
            let unacked = get_unacked_cpus(dispatch);
            if !unacked.is_empty() {
                send_ipis(unacked, sender);
            }
        },
        |elapsed_ms| {
            let unacked = get_unacked_cpus(dispatch);
            if !unacked.is_empty() {
                log_unacked_cpu_diagnostics(dispatch, unacked, elapsed_ms, false);
            }
        },
    );

    if !outcome.acked {
        let unacked = get_unacked_cpus(dispatch);
        if unacked.is_empty() {
            core::sync::atomic::fence(Ordering::Release);
            return true;
        }
        log_unacked_cpu_diagnostics(dispatch, unacked, outcome.elapsed_ms, true);
        klog::ring_only_print(format_args!(
            "[CRITICAL] TLB shootdown gen {} failed after {}ms ({} IPI resends). CPUs not responding: {:?}\n",
            dispatch.generation, outcome.elapsed_ms, outcome.resends, unacked
        ));
        return false;
    }

    true
}

#[allow(dead_code)]
/// Warn about timeout waiting for ACKs (non-fatal, for debugging)
fn warn_timeout(dispatch: &ShootdownDispatch) {
    #[allow(unused_variables)]
    let missing = get_unacked_cpus(dispatch);

    kprintln!(
        "[WARN] TLB shootdown gen {} timed out waiting for ACK from CPUs {:?}",
        dispatch.generation,
        missing
    );
}

/// Dispatch a TLB shootdown to remote CPUs
struct ShootdownDispatch {
    targets: CpuMask,
    generation: u64,
    /// CPUs that couldn't be enqueued (mailbox full); need full-flush fallback
    fallback_cpus: CpuMask,
    /// Issue #109 §1.1 (H2): per-target completion ticket (`head >= ticket` for
    /// queued entries, `ack_gen >= ticket` for saturated fallbacks).
    target_tickets: [u64; 64],
}

fn dispatch_shootdown_for_cr3(target_cr3: u64, start: u64, len: u64) -> Option<ShootdownDispatch> {
    // optimization: Use per-address-space tracking to target only relevant CPUs.
    // target_cr3 == 0 deliberately broadcasts to every online CPU for shared
    // kernel mappings that are reachable through multiple distinct CR3 roots.
    let targets = collect_target_cpus(target_cr3);
    if targets.is_empty() {
        return None;
    }

    let sender = tlb_ipi_sender().unwrap_or_else(|| {
        panic!(
            "TLB shootdown requested for CPUs {:?} but no IPI sender registered",
            targets
        )
    });

    let generation = next_shootdown_generation();

    // Post requests to all target mailboxes. Under mailbox saturation this may
    // return a list of CPUs that need a full-flush fallback.
    let (fallback_cpus, target_tickets) = post_requests(targets, target_cr3, start, len);

    // Send IPIs to wake up targets
    send_ipis(targets, sender);

    Some(ShootdownDispatch {
        targets,
        generation,
        fallback_cpus,
        target_tickets,
    })
}

#[inline]
fn dispatch_shootdown(self_id: usize, start: u64, len: u64) -> Option<ShootdownDispatch> {
    dispatch_shootdown_for_cr3(canonical_shootdown_cr3(self_id), start, len)
}

/// Range operation type for flush optimization
enum RangeOp {
    /// Full TLB flush
    Full,
    /// Range flush with specific pages
    Pages { start: u64, len: u64, pages: u64 },
}

/// Normalize a virtual address range for TLB flushing
fn normalize_range(start: VirtAddr, len: usize) -> RangeOp {
    let start_aligned = start.align_down(PAGE_SIZE);
    let end = match start.as_u64().checked_add(len as u64) {
        Some(e) => e,
        None => return RangeOp::Full, // Overflow: full flush
    };

    let end_aligned = (end + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let bytes = end_aligned.saturating_sub(start_aligned.as_u64());
    let pages = bytes / PAGE_SIZE;

    if pages == 0 || pages > FULL_FLUSH_THRESHOLD {
        RangeOp::Full
    } else {
        RangeOp::Pages {
            start: start_aligned.as_u64(),
            len: bytes,
            pages,
        }
    }
}

/// Flush a range of pages locally
fn flush_range_local(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    // Normalize at the callee boundary.  Release callers may
    // provide an unaligned start/length; a debug-only assertion previously
    // caused the final partial page to be skipped in production.
    let aligned_start = start & !(PAGE_SIZE - 1);
    let Some(end) = start.checked_add(len) else {
        flush_all_local();
        return;
    };
    let Some(aligned_end) = end.checked_add(PAGE_SIZE - 1) else {
        flush_all_local();
        return;
    };
    let aligned_end = aligned_end & !(PAGE_SIZE - 1);
    let mut addr_raw = aligned_start;
    while addr_raw < aligned_end {
        let addr = VirtAddr::new(addr_raw);
        flush_page_local(addr);
        addr_raw = match addr_raw.checked_add(PAGE_SIZE) {
            Some(next) => next,
            None => break,
        };
    }
}

/// Pin execution to a stable CPU for TLB shootdown operations.
///
/// Under eventual preemption/migration support, a task performing a TLB
/// shootdown could migrate between dispatching IPIs and ACKing its own
/// mailbox. This would cause:
/// - Target set computed on CPU A but self-ACK on CPU B (wrong mailbox)
/// - Missed local TLB flush if range partially completed before migration
/// - Stale per-CPU mailbox reference pointing to wrong CPU's data
///
/// The pin guard disables preemption after verifying the CPU ID is stable,
/// using a retry loop to handle the race window between LAPIC ID read and
/// preempt_disable(). Preemption is re-enabled on drop.
struct ShootdownCpuPin {
    cpu_id: usize,
    preempt_pinned: bool,
    /// PhantomData<*const ()> makes this type !Send + !Sync, preventing
    /// accidental cross-thread/cross-CPU movement or drop.
    _not_send: core::marker::PhantomData<*const ()>,
}

impl ShootdownCpuPin {
    #[inline]
    fn new() -> Self {
        // Fast path: when interrupts are already disabled (e.g. inside `#PF`
        // CoW/demand fault handlers), preemption and CPU migration are
        // impossible on x86-64, so skip `preempt_disable`/`preempt_enable`.
        if !x86_64::instructions::interrupts::are_enabled() {
            return Self {
                cpu_id: current_cpu_id(),
                preempt_pinned: false,
                _not_send: core::marker::PhantomData,
            };
        }

        loop {
            let cpu_id = current_cpu_id();

            // Narrow the race window: if we were already migrated after
            // sampling cpu_id, retry without touching the stale CPU's
            // preemption counter.
            if current_cpu_id() != cpu_id {
                spin_loop();
                continue;
            }

            let per_cpu = PER_CPU_DATA.get_cpu(cpu_id).unwrap_or_else(|| {
                panic!("TLB shootdown: missing per-CPU slot for CPU {}", cpu_id)
            });

            per_cpu.preempt_disable();
            core::sync::atomic::compiler_fence(Ordering::SeqCst);

            if current_cpu_id() == cpu_id {
                return Self {
                    cpu_id,
                    preempt_pinned: true,
                    _not_send: core::marker::PhantomData,
                };
            }

            // Migration detected — undo and retry on the correct CPU.
            core::sync::atomic::compiler_fence(Ordering::SeqCst);
            per_cpu.preempt_enable();
            spin_loop();
        }
    }

    #[inline]
    fn cpu_id(&self) -> usize {
        self.cpu_id
    }
}

impl Drop for ShootdownCpuPin {
    #[inline]
    fn drop(&mut self) {
        if !self.preempt_pinned {
            return;
        }
        let per_cpu = PER_CPU_DATA.get_cpu(self.cpu_id).unwrap_or_else(|| {
            panic!(
                "TLB shootdown: missing per-CPU slot for CPU {}",
                self.cpu_id
            )
        });
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        per_cpu.preempt_enable();
    }
}

/// Flush the entire TLB for the current address space on all CPUs.
///
/// This function should be called after modifying page table entries that
/// affect multiple pages or when the specific pages are not known.
///
/// # R23-1 Fix
///
/// Used in `copy_page_table_cow()` after marking parent PTEs as read-only.
/// Ensures all CPUs (in SMP) see the updated COW mappings.
///
/// # Safety
///
/// Safe to call from any context. In SMP mode, this may block waiting for
/// IPI acknowledgments.
#[inline]
pub fn flush_current_as_all() {
    flush_all_impl(false);
}

/// Flush non-global translations on every online CPU, independent of the CR3
/// currently active on that CPU.
///
/// per-process kernel stacks live in shared high-half page-table
/// subtrees copied into many kernel and KPTI roots. Targeting only CPUs whose
/// active CR3 equals the caller's root can leave a stale translation under a
/// different root. A `target_cr3 == 0` mailbox request makes every receiver do
/// a full non-global flush and ACK before shared frames are reused.
#[inline]
pub fn flush_all_address_spaces() {
    flush_all_impl(true);
}

fn flush_all_impl(broadcast: bool) {
    // Pin to a stable CPU for the entire shootdown operation.
    let _pin = ShootdownCpuPin::new();

    assert_single_core_mode();

    // Dispatch to remote CPUs (if any). Shared kernel mappings use CR3=0 to
    // force a true broadcast; ordinary callers resolve their canonical kernel
    // CR3 root (handling KPTI Ring-3 #PF dual roots and failing closed to 0 on
    // any unexpected mismatch).
    let target_cr3 = if broadcast {
        0
    } else if can_use_single_mm_local_flush(_pin.cpu_id()) {
        flush_all_local();
        STATS_TARGETED_SHOOTDOWNS.fetch_add(1, Ordering::Relaxed);
        STATS_TARGETED_ZERO_IPI.fetch_add(1, Ordering::Relaxed);
        STATS_FULL_FLUSHES.fetch_add(1, Ordering::Relaxed);
        return;
    } else {
        canonical_shootdown_cr3(_pin.cpu_id())
    };
    let shoot = dispatch_shootdown_for_cr3(target_cr3, 0, 0);

    // Flush local TLB immediately using INVPCID if available
    flush_all_local();

    // Wait for remote ACKs with retry support
    if let Some(ref dispatch) = shoot {
        // Get sender for retry
        if let Some(sender) = tlb_ipi_sender() {
            // TLB shootdown failure is FATAL - stale TLB entries are unacceptable.
            if !wait_for_acks_with_retry(dispatch, sender) {
                let unacked = get_unacked_cpus(dispatch);
                panic!(
                    "CRITICAL: TLB shootdown gen {} failed! CPUs {:?} did not ACK. \
                     Cannot continue - stale TLB entries would cause memory corruption.",
                    dispatch.generation, unacked
                );
            }
        }
    }

    STATS_FULL_FLUSHES.fetch_add(1, Ordering::Relaxed);
}

/// Local TLB invalidation strategy for a targeted remote address-space shootdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RemoteLocalFlushKind {
    /// Local CPU is running a known unrelated CR3 with no foreign non-zero PCIDs.
    None,
    /// Local CPU is running `target_cr3` with no foreign non-zero PCIDs; a range flush suffices.
    Range,
    /// Fail closed to a full local non-global flush (covers unknown local CR3,
    /// wildcard target CR3, or active non-zero PCIDs that `flush_range_local`
    /// cannot selectively invalidate).
    Full,
}

/// Determine how a targeted remote address-space shootdown must flush the
/// local CPU's TLB in addition to sending IPIs to matching remote CPUs.
#[inline]
fn remote_as_local_flush_kind(
    target_cr3: u64,
    local_cr3: u64,
    nonzero_pcid: bool,
) -> RemoteLocalFlushKind {
    if target_cr3 == 0 || local_cr3 == 0 || nonzero_pcid {
        RemoteLocalFlushKind::Full
    } else if target_cr3 == local_cr3 {
        RemoteLocalFlushKind::Range
    } else {
        RemoteLocalFlushKind::None
    }
}

/// Normalize a caller-provided canonical kernel page-table root for targeted
/// remote shootdowns (`0` forces fail-closed broadcast across all address spaces).
#[inline]
fn canonical_target_root(root_phys: PhysAddr, start: VirtAddr, len: usize) -> u64 {
    let aligned = root_phys.as_u64() & !0x0FFF;
    if aligned == 0 || range_touches_kernel_half(start, len) {
        0
    } else {
        aligned
    }
}

/// Flush a user virtual address range `[start, start + len)` for a specific
/// address space identified by its canonical kernel page-table root `root_phys`
/// (e.g. `process.memory_space`), without broadcasting to CPUs running unrelated
/// address spaces.
///
/// Safety and fail-closed guarantees:
/// - If `root_phys == 0` or `[start, start + len)` touches the shared kernel
///   high-half or overflows, falls back to [`flush_all_address_spaces`] (`CR3=0`
///   broadcast).
/// - Remote CPUs are selected via `dispatch_shootdown_for_cr3(target_cr3, ...)`
///   so only CPUs running `target_cr3` receive IPIs (falling back to broadcast
///   if non-zero non-KPTI PCIDs are active).
/// - Receiver CPUs invalidate both kernel and KPTI user PCID translations via
///   [`flush_range_local`] / [`flush_page_local`] when active on `target_cr3`,
///   or fail closed to [`flush_all_local`] on mismatch or mailbox saturation.
/// - The local CPU only flushes its own TLB when it is running `target_cr3`
///   (or fails closed when its canonical root is unknown or non-zero PCIDs are
///   active).
pub fn flush_address_space_range(root_phys: PhysAddr, start: VirtAddr, len: usize) {
    assert_single_core_mode();

    let target_cr3 = canonical_target_root(root_phys, start, len);
    if target_cr3 == 0 {
        flush_all_address_spaces();
        return;
    }

    let range_op = normalize_range(start, len);
    let _pin = ShootdownCpuPin::new();
    let local_cr3 = canonical_shootdown_cr3(_pin.cpu_id());
    let mut nonzero_pcid = is_nonzero_pcid_active();
    if !nonzero_pcid && is_untracked_foreign_pcid(current_cr3_pcid()) {
        note_nonzero_pcid_in_use();
        nonzero_pcid = true;
    }
    let local_flush = remote_as_local_flush_kind(target_cr3, local_cr3, nonzero_pcid);

    match range_op {
        RangeOp::Full => {
            let shoot = dispatch_shootdown_for_cr3(target_cr3, 0, 0);
            if !matches!(local_flush, RemoteLocalFlushKind::None) {
                flush_all_local();
            }
            if let Some(ref dispatch) = shoot {
                if let Some(sender) = tlb_ipi_sender() {
                    if !wait_for_acks_with_retry(dispatch, sender) {
                        let unacked = get_unacked_cpus(dispatch);
                        panic!(
                            "CRITICAL: Remote AS TLB shootdown gen {} (cr3=0x{:x}) failed! \
                             CPUs {:?} did not ACK. Cannot continue.",
                            dispatch.generation, target_cr3, unacked
                        );
                    }
                }
            }
            STATS_FULL_FLUSHES.fetch_add(1, Ordering::Relaxed);
        }
        RangeOp::Pages {
            start: aligned_start,
            len: aligned_len,
            pages,
        } => {
            let shoot = dispatch_shootdown_for_cr3(target_cr3, aligned_start, aligned_len);
            let needs_full_flush_fallback = shoot
                .as_ref()
                .map(|s| !s.fallback_cpus.is_empty())
                .unwrap_or(false);
            match local_flush {
                RemoteLocalFlushKind::None => {}
                RemoteLocalFlushKind::Range if !needs_full_flush_fallback => {
                    flush_range_local(aligned_start, aligned_len);
                }
                RemoteLocalFlushKind::Range | RemoteLocalFlushKind::Full => {
                    flush_all_local();
                }
            }
            if let Some(ref dispatch) = shoot {
                if let Some(sender) = tlb_ipi_sender() {
                    if !wait_for_acks_with_retry(dispatch, sender) {
                        let unacked = get_unacked_cpus(dispatch);
                        panic!(
                            "CRITICAL: Remote AS TLB shootdown gen {} (cr3=0x{:x}, \
                             range 0x{:x}+0x{:x}) failed! CPUs {:?} did not ACK. Cannot continue.",
                            dispatch.generation, target_cr3, aligned_start, aligned_len, unacked
                        );
                    }
                }
            }
            if needs_full_flush_fallback || matches!(local_flush, RemoteLocalFlushKind::Full) {
                STATS_FULL_FLUSHES.fetch_add(1, Ordering::Relaxed);
            } else {
                STATS_RANGE_FLUSHES.fetch_add(1, Ordering::Relaxed);
                STATS_PAGES_FLUSHED.fetch_add(pages, Ordering::Relaxed);
            }
        }
    }
}

/// Flush a single user page in a specific address space identified by its
/// canonical kernel page-table root `root_phys`.
#[inline]
pub fn flush_address_space_page(root_phys: PhysAddr, addr: VirtAddr) {
    flush_address_space_range(root_phys, addr, PAGE_SIZE as usize);
}

/// Flush a range of pages from the TLB on all CPUs.
///
/// This function should be called after unmapping a range of pages,
/// before deallocating the underlying physical frames.
///
/// # Arguments
///
/// * `start` - Starting virtual address (will be page-aligned down)
/// * `len` - Length in bytes (will be rounded up to page boundary)
///
/// # R23-3 Fix
///
/// Used in `sys_munmap()` after unmapping pages but before freeing frames.
/// Ensures no CPU (in SMP) retains stale TLB entries pointing to freed frames.
///
/// # Safety
///
/// Safe to call from any context. In SMP mode, this may block waiting for
/// IPI acknowledgments.
pub fn flush_current_as_range(start: VirtAddr, len: usize) {
    assert_single_core_mode();

    // Issue #109 §1.2 (H3 defense-in-depth): shared kernel high-half mappings
    // (as well as non-canonical or overflowing ranges) are reachable through
    // every CR3 root and must always broadcast across all online CPUs, even
    // before `normalize_range` decides between page-range and full flush.
    if range_touches_kernel_half(start, len) {
        flush_all_address_spaces();
        return;
    }

    match normalize_range(start, len) {
        RangeOp::Full => {
            flush_current_as_all();
        }
        RangeOp::Pages {
            start: aligned_start,
            len: aligned_len,
            pages,
        } => {
            // Pin to a stable CPU for the entire range shootdown.
            let _pin = ShootdownCpuPin::new();

            if can_use_single_mm_local_flush(_pin.cpu_id()) {
                flush_range_local(aligned_start, aligned_len);
                record_local_range_flush_stats(_pin.cpu_id(), pages);
                return;
            }

            // Dispatch to remote CPUs
            let shoot = dispatch_shootdown(_pin.cpu_id(), aligned_start, aligned_len);

            // Check if any target CPU's mailbox was saturated
            let needs_full_flush_fallback = shoot
                .as_ref()
                .map(|s| !s.fallback_cpus.is_empty())
                .unwrap_or(false);

            // Flush local TLB — use full flush if any mailbox was saturated
            if needs_full_flush_fallback {
                flush_all_local();
            } else {
                flush_range_local(aligned_start, aligned_len);
            }

            // Wait for remote ACKs with retry support
            if let Some(ref dispatch) = shoot {
                // Get sender for retry
                if let Some(sender) = tlb_ipi_sender() {
                    // Range flush ACK failure is also fatal.
                    // Same reasoning as flush_current_as_all - cannot allow stale TLB.
                    if !wait_for_acks_with_retry(dispatch, sender) {
                        let unacked = get_unacked_cpus(dispatch);
                        panic!(
                            "CRITICAL: TLB shootdown gen {} (range 0x{:x}+0x{:x}) failed! \
                             CPUs {:?} did not ACK. Cannot continue.",
                            dispatch.generation, aligned_start, aligned_len, unacked
                        );
                    }
                }
            }

            // Track stats based on whether fallback was used
            if needs_full_flush_fallback {
                STATS_FULL_FLUSHES.fetch_add(1, Ordering::Relaxed);
            } else {
                STATS_RANGE_FLUSHES.fetch_add(1, Ordering::Relaxed);
                STATS_PAGES_FLUSHED.fetch_add(pages, Ordering::Relaxed);
            }
        }
    }
}

/// Flush a single page from the TLB on all CPUs.
///
/// Convenience wrapper around `flush_current_as_range` for single pages.
///
/// # Arguments
///
/// * `addr` - Virtual address of the page to flush
#[inline]
pub fn flush_current_as_page(addr: VirtAddr) {
    flush_current_as_range(addr, 4096);
}

/// Flush a small batch of non-contiguous user pages in the current address
/// space with ONE `collect_target_cpus()` scan instead of one per page.
///
/// On single-threaded `fork()` (where no remote CPU runs the parent's CR3),
/// this cuts `N` cross-CPU `SeqCst` CR3-table scans down to 1 and runs only
/// local `invlpg`s. When any remote CPU shares the current CR3 (multi-threaded
/// `CLONE_VM` parent), falls back to a single batched `flush_current_as_all()`
/// so each remote target receives at most 1 shootdown IPI instead of `N`.
pub fn flush_current_as_pages(addrs: &[VirtAddr]) {
    if addrs.is_empty() {
        return;
    }
    if addrs.len() == 1 {
        flush_current_as_page(addrs[0]);
        return;
    }
    assert_single_core_mode();

    for &va in addrs {
        if range_touches_kernel_half(va, PAGE_SIZE as usize) {
            flush_all_address_spaces();
            return;
        }
    }

    let _pin = ShootdownCpuPin::new();
    if can_use_single_mm_local_flush(_pin.cpu_id()) {
        for &va in addrs {
            let aligned = VirtAddr::new(va.as_u64() & !(PAGE_SIZE - 1));
            flush_page_local(aligned);
        }
        record_local_range_flush_stats(_pin.cpu_id(), addrs.len() as u64);
        return;
    }
    let target_cr3 = canonical_shootdown_cr3(_pin.cpu_id());
    let targets = collect_target_cpus(target_cr3);
    if targets.is_empty() {
        for &va in addrs {
            let aligned = VirtAddr::new(va.as_u64() & !(PAGE_SIZE - 1));
            flush_page_local(aligned);
        }
        STATS_RANGE_FLUSHES.fetch_add(1, Ordering::Relaxed);
        STATS_PAGES_FLUSHED.fetch_add(addrs.len() as u64, Ordering::Relaxed);
        return;
    }

    // Remote CPUs share this CR3: one full-AS shootdown sends 1 IPI per target
    // CPU instead of `addrs.len()` separate range shootdowns.
    drop(_pin);
    flush_current_as_all();
}

/// Get TLB shootdown statistics.
///
/// Returns a snapshot of the current statistics. Thread-safe due to atomic loads.
pub fn get_stats() -> TlbShootdownStats {
    let mut range_flushes = STATS_RANGE_FLUSHES.load(Ordering::Relaxed);
    let mut pages_flushed = STATS_PAGES_FLUSHED.load(Ordering::Relaxed);
    let mut targeted_shootdowns = STATS_TARGETED_SHOOTDOWNS.load(Ordering::Relaxed);
    let mut targeted_zero_ipi = STATS_TARGETED_ZERO_IPI.load(Ordering::Relaxed);
    for slot in &PER_CPU_LOCAL_TLB_STATS {
        range_flushes = range_flushes.wrapping_add(slot.range_flushes.load(Ordering::Relaxed));
        pages_flushed = pages_flushed.wrapping_add(slot.pages_flushed.load(Ordering::Relaxed));
        targeted_shootdowns =
            targeted_shootdowns.wrapping_add(slot.targeted_shootdowns.load(Ordering::Relaxed));
        targeted_zero_ipi =
            targeted_zero_ipi.wrapping_add(slot.targeted_zero_ipi.load(Ordering::Relaxed));
    }
    TlbShootdownStats {
        full_flushes: STATS_FULL_FLUSHES.load(Ordering::Relaxed),
        range_flushes,
        pages_flushed,
        coalesced_fallbacks: STATS_COALESCED_FALLBACKS.load(Ordering::Relaxed),
        targeted_shootdowns,
        targeted_zero_ipi,
        broadcast_fallbacks: STATS_BROADCAST_FALLBACK.load(Ordering::Relaxed),
        shootdown_ipis: STATS_SHOOTDOWN_IPIS.load(Ordering::Relaxed),
    }
}

/// Handle an incoming TLB shootdown IPI on the current CPU.
///
/// # R72: Queue-Based Draining
///
/// Drains the per-CPU mailbox queue in FIFO order. For each entry:
/// 1. Loads the entry generation with Acquire
/// 2. Reads flush parameters (CR3, start, len)
/// 3. Performs the appropriate TLB flush if CR3 matches
/// 4. ACKs the generation and clears the entry
/// 5. Advances the queue head
///
/// This processes all pending requests, not just the latest, ensuring
/// no flush is dropped.
///
/// Lock-free check whether this CPU's shootdown mailbox has pending work
/// (queued entries or a saturated-mailbox fallback generation gap).
#[inline]
pub fn has_pending_shootdown() -> bool {
    let mailbox = current_cpu().tlb_mailbox();
    mailbox.head.load(Ordering::Acquire) < mailbox.tail.load(Ordering::Acquire)
        || mailbox.ack_gen.load(Ordering::Acquire) < mailbox.request_gen.load(Ordering::Acquire)
}

/// # Safety
///
/// Must be called with interrupts disabled (including bounded foreign-root
/// usercopy). This preserves the mailbox's single-consumer contract.
pub fn handle_shootdown_ipi() {
    let mailbox = current_cpu().tlb_mailbox();
    let this_cr3 = current_cr3_value();

    // Drain all pending requests from the queue
    loop {
        let head = mailbox.head.load(Ordering::Acquire);
        let tail = mailbox.tail.load(Ordering::Acquire);

        // Check if queue is empty
        if head >= tail {
            break; // Queue drained — fall through to the request_gen gap check
        }

        let slot = (head as usize) % TLB_SHOOTDOWN_QUEUE_LEN;
        let entry = &mailbox.entries[slot];

        // Load generation with Acquire to synchronize with producer's Release
        let generation = entry.generation.load(Ordering::Acquire);
        if generation == 0 {
            // Entry not yet published, spin briefly and retry
            spin_loop();
            continue;
        }

        // Read flush parameters (Relaxed is fine, synchronized by generation Acquire)
        let target_cr3 = entry.cr3.load(Ordering::Relaxed);
        let len = entry.len.load(Ordering::Relaxed);
        let start = entry.start.load(Ordering::Relaxed);

        // Always invalidate TLB before ACKing.
        //
        // With PCID enabled, a CPU may have stale TLB entries for an address space
        // it previously ran but is not currently running. If we only flush when
        // target_cr3 == this_cr3, we leave stale entries intact that become active
        // on context switch back to that CR3, enabling use-after-free and W^X bypass.
        //
        // Security fix: Always perform a flush. When the target address space is not
        // currently active, fall back to flushing all non-global entries to ensure
        // any cached entries for target_cr3 are invalidated.
        if len == 0 || target_cr3 == 0 {
            // Full TLB flush requested or unconditional flush
            flush_all_local();
        } else if target_cr3 == this_cr3 {
            // Target address space is currently active - range flush is safe
            flush_range_local(start, len);
        } else {
            // Target address space not currently running here.
            // We may have stale entries from a previous execution of this CR3.
            // Flush all non-global entries (all PCIDs) to ensure no stale
            // translations survive. This is more expensive but necessary for
            // security when PCID is enabled.
            flush_all_local();
        }

        // Issue #109 §1.1 (H2): clear entry and advance head (Release) so senders
        // waiting on `mailbox.head >= ticket` unblock strictly AFTER this slot's
        // TLB invalidation has completed. `ack_gen` is reserved for R106-5
        // saturated-mailbox fallback epochs (global generation space).
        entry.generation.store(0, Ordering::Release);
        mailbox.head.store(head + 1, Ordering::Release);
    }

    // Implicit full-flush fallback for saturated mailbox.
    // When a requester couldn't enqueue (queue full), it advanced request_gen
    // without a queue entry. Detect this case and perform a full flush.
    let requested = mailbox.request_gen.load(Ordering::Acquire);
    let acked = mailbox.ack_gen.load(Ordering::Acquire);
    if requested > acked {
        flush_all_local();
        mailbox.ack_gen.store(requested, Ordering::Release);
    }
}

/// Drains that delivered at least one acknowledgement from a #PF
/// Busy return (guest oracle builds only).
#[cfg(feature = "syscall_test")]
static ACKS_FROM_FAULT_DRAIN: AtomicU64 = AtomicU64::new(0);

/// Pure target-CPU selector for `MEMBARRIER_CMD_GLOBAL_EXPEDITED` (#450 `kc-syscall-core-3`).
///
/// Targets ONLY remote online CPUs currently running an address space that has
/// registered `MEMBARRIER_STATE_GLOBAL_EXPEDITED_READY`.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
fn select_membarrier_global_expedited_targets(
    self_id: usize,
    online_mask: u64,
    max_tracked: usize,
    mut has_lapic: impl FnMut(usize) -> bool,
    mut is_global_registered: impl FnMut(usize) -> bool,
) -> CpuMask {
    let mut targets = CpuMask::empty();
    let mut remaining = if self_id < u64::BITS as usize {
        online_mask & !(1u64 << self_id)
    } else {
        online_mask
    };
    while remaining != 0 {
        let cpu = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        if cpu >= max_tracked || !has_lapic(cpu) {
            continue;
        }
        if is_global_registered(cpu) {
            targets.insert(cpu);
        }
    }
    targets
}

#[inline]
pub fn has_pending_membarrier() -> bool {
    let cpu_id = current_cpu_id();
    CPU_MEMBARRIER_SLOTS.get(cpu_id).is_some_and(|slot| {
        slot.ack_gen.load(Ordering::Acquire) < slot.request_gen.load(Ordering::Acquire)
            || slot.sync_core_ack_gen.load(Ordering::Acquire)
                < slot.sync_core_request_gen.load(Ordering::Acquire)
    })
}

#[inline]
fn execute_core_serializing_barrier() {
    core::sync::atomic::fence(Ordering::SeqCst);
    #[cfg(target_arch = "x86_64")]
    {
        let _ = unsafe { core::arch::x86_64::__cpuid(0) };
    }
    core::sync::atomic::fence(Ordering::SeqCst);
}

#[inline]
fn handle_membarrier_ipi_for_cpu(cpu_id: usize) {
    if let Some(slot) = CPU_MEMBARRIER_SLOTS.get(cpu_id) {
        let sc_req = slot.sync_core_request_gen.load(Ordering::Acquire);
        let sc_ack = slot.sync_core_ack_gen.load(Ordering::Relaxed);
        let req = slot.request_gen.load(Ordering::Acquire);
        let ack = slot.ack_gen.load(Ordering::Relaxed);
        if sc_req > sc_ack {
            // Execute an architectural core-serializing instruction (`CPUID`)
            // whenever a `SYNC_CORE` barrier is pending so both hardware IPIs
            // and cooperative Ring-0 mailbox drains (without `IRETQ`) satisfy
            // `MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE` with zero CR3 reload
            // and zero TLB invalidation.
            execute_core_serializing_barrier();
            slot.sync_core_ack_gen.store(sc_req, Ordering::Release);
            if req > ack {
                slot.ack_gen.store(req, Ordering::Release);
            }
        } else if req > ack {
            core::sync::atomic::fence(Ordering::SeqCst);
            slot.ack_gen.store(req, Ordering::Release);
        }
    }
}

/// Handle an incoming barrier-only membarrier IPI (vector 0xF8) on the current CPU.
///
/// Never reloads CR3, never flushes TLB entries, and never modifies TLB shootdown
/// statistics (`STATS_FULL_FLUSHES`).
#[inline]
pub fn handle_membarrier_ipi() {
    handle_membarrier_ipi_for_cpu(current_cpu_id());
}

fn membarrier_targets_acked(targets: CpuMask, tickets: &[u64; 64], sync_core: bool) -> bool {
    targets.iter().all(|cpu| {
        CPU_MEMBARRIER_SLOTS.get(cpu).is_some_and(|slot| {
            let ack = if sync_core {
                slot.sync_core_ack_gen.load(Ordering::Acquire)
            } else {
                slot.ack_gen.load(Ordering::Acquire)
            };
            ack >= tickets[cpu]
        })
    })
}

fn membarrier_unacked_cpus(targets: CpuMask, tickets: &[u64; 64], sync_core: bool) -> CpuMask {
    let mut unacked = CpuMask::empty();
    for cpu in targets.iter() {
        let done = CPU_MEMBARRIER_SLOTS.get(cpu).is_some_and(|slot| {
            let ack = if sync_core {
                slot.sync_core_ack_gen.load(Ordering::Acquire)
            } else {
                slot.ack_gen.load(Ordering::Acquire)
            };
            ack >= tickets[cpu]
        });
        if !done {
            unacked.insert(cpu);
        }
    }
    unacked
}

fn send_membarrier_ipis(targets: CpuMask, sender: TlbIpiSender) {
    for cpu in targets.iter() {
        sender(cpu);
        STATS_MEMBARRIER_IPIS.fetch_add(1, Ordering::Relaxed);
    }
}

fn execute_membarrier_targets(targets: CpuMask, sync_core: bool) -> bool {
    if sync_core {
        execute_core_serializing_barrier();
    } else {
        core::sync::atomic::fence(Ordering::SeqCst);
    }
    STATS_MEMBARRIER_BARRIERS.fetch_add(1, Ordering::Relaxed);
    if targets.is_empty() {
        return true;
    }

    let sender = membarrier_ipi_sender().unwrap_or_else(|| {
        panic!(
            "membarrier IPI requested for CPUs {:?} but no membarrier IPI sender registered",
            targets
        )
    });

    let mut tickets = [0u64; 64];
    for cpu in targets.iter() {
        let slot = &CPU_MEMBARRIER_SLOTS[cpu];
        let req_gen = if sync_core {
            &slot.sync_core_request_gen
        } else {
            &slot.request_gen
        };
        let ticket = req_gen
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(1)
            })
            .expect("membarrier generation overflow")
            + 1;
        tickets[cpu] = ticket;
    }

    send_membarrier_ipis(targets, sender);

    let outcome = wait_for_acks_with_clock(
        tsc_ticks_per_ms(),
        IPI_RESEND_INTERVAL_MS,
        IPI_WARN_FIRST_MS,
        IPI_WARN_INTERVAL_MS,
        IPI_ACK_TIMEOUT_MS,
        MAX_FROZEN_TSC_SPINS,
        read_tsc,
        || membarrier_targets_acked(targets, &tickets, sync_core),
        drain_local_mailbox_while_waiting,
        |_elapsed_ms| {
            let unacked = membarrier_unacked_cpus(targets, &tickets, sync_core);
            if !unacked.is_empty() {
                send_membarrier_ipis(unacked, sender);
            }
        },
        |elapsed_ms| {
            let unacked = membarrier_unacked_cpus(targets, &tickets, sync_core);
            if !unacked.is_empty() {
                klog::ring_only_print(format_args!(
                    "[MEMBARRIER] slow barrier IPI ({}ms elapsed), unacked CPUs: {:?}\n",
                    elapsed_ms, unacked
                ));
            }
        },
    );

    let all_acked = outcome.acked || membarrier_targets_acked(targets, &tickets, sync_core);
    if !all_acked {
        let unacked = membarrier_unacked_cpus(targets, &tickets, sync_core);
        klog::ring_only_print(format_args!(
            "[CRITICAL] membarrier IPI timed out after {}ms ({} resends), unacked CPUs: {:?}\n",
            outcome.elapsed_ms, outcome.resends, unacked
        ));
    }
    if sync_core {
        execute_core_serializing_barrier();
    } else {
        core::sync::atomic::fence(Ordering::SeqCst);
    }
    all_acked
}

/// Issue a barrier-only IPI to all remote online CPUs currently running the
/// caller's address space (`MEMBARRIER_CMD_PRIVATE_EXPEDITED*`).
///
/// When `sync_core` is `true`, both the calling CPU and every targeted remote
/// CPU execute an architectural core-serializing instruction (`CPUID`).
/// Returns `false` if any target CPU failed to acknowledge within the timeout.
///
/// Never flushes TLBs, never reloads CR3, and never increments `STATS_FULL_FLUSHES`.
pub fn membarrier_current_as_with_sync_core(sync_core: bool) -> bool {
    #[cfg(any(test, feature = "host_harness"))]
    {
        execute_membarrier_targets(CpuMask::empty(), sync_core)
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        if cpu_local::num_online_cpus() <= 1 {
            return execute_membarrier_targets(CpuMask::empty(), sync_core);
        }
        let pin = ShootdownCpuPin::new();
        if can_use_single_mm_local_flush(pin.cpu_id()) {
            return execute_membarrier_targets(CpuMask::empty(), sync_core);
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let self_id = pin.cpu_id();
        let target_cr3 = canonical_shootdown_cr3(self_id);
        let online = cpu_local::online_cpu_mask();
        let max_tracked = core::cmp::min(max_cpus(), 64);
        let sel = select_target_cpus_from_state(
            target_cr3,
            self_id,
            online,
            max_tracked,
            false,
            |cpu| lapic_id_for_cpu(cpu).is_some(),
            |cpu| CPU_ACTIVE_CR3[cpu].0.load(Ordering::SeqCst),
        );
        execute_membarrier_targets(sel.targets, sync_core)
    }
}

/// Issue a barrier-only IPI to all remote online CPUs currently running the
/// caller's address space (`MEMBARRIER_CMD_PRIVATE_EXPEDITED`).
pub fn membarrier_current_as() -> bool {
    membarrier_current_as_with_sync_core(false)
}

/// Issue a barrier-only IPI to all remote online CPUs (`MEMBARRIER_CMD_GLOBAL`).
///
/// Returns `false` if any target CPU failed to acknowledge within the timeout.
/// Never flushes TLBs, never reloads CR3, and never increments `STATS_FULL_FLUSHES`.
pub fn membarrier_global() -> bool {
    #[cfg(any(test, feature = "host_harness"))]
    {
        execute_membarrier_targets(CpuMask::empty(), false)
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        if cpu_local::num_online_cpus() <= 1 {
            return execute_membarrier_targets(CpuMask::empty(), false);
        }
        let pin = ShootdownCpuPin::new();
        core::sync::atomic::fence(Ordering::SeqCst);
        let self_id = pin.cpu_id();
        let online = cpu_local::online_cpu_mask();
        let max_tracked = core::cmp::min(max_cpus(), 64);
        let sel = select_target_cpus_from_state(
            0,
            self_id,
            online,
            max_tracked,
            false,
            |cpu| lapic_id_for_cpu(cpu).is_some(),
            |_| 0,
        );
        execute_membarrier_targets(sel.targets, false)
    }
}

/// Issue a barrier-only IPI ONLY to remote online CPUs whose active address space
/// has registered `MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED`.
///
/// Returns `false` if any target CPU failed to acknowledge within the timeout.
/// Never flushes TLBs, never reloads CR3, and never increments `STATS_FULL_FLUSHES`.
pub fn membarrier_global_expedited() -> bool {
    #[cfg(any(test, feature = "host_harness"))]
    {
        execute_membarrier_targets(CpuMask::empty(), false)
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        if cpu_local::num_online_cpus() <= 1 {
            return execute_membarrier_targets(CpuMask::empty(), false);
        }
        let pin = ShootdownCpuPin::new();
        core::sync::atomic::fence(Ordering::SeqCst);
        let self_id = pin.cpu_id();
        let online = cpu_local::online_cpu_mask();
        let max_tracked = core::cmp::min(max_cpus(), 64);
        let targets = select_membarrier_global_expedited_targets(
            self_id,
            online,
            max_tracked,
            |cpu| lapic_id_for_cpu(cpu).is_some(),
            |cpu| {
                CPU_MEMBARRIER_SLOTS[cpu]
                    .global_registered
                    .load(Ordering::SeqCst)
            },
        );
        execute_membarrier_targets(targets, false)
    }
}

/// Publish `MEMBARRIER_CMD_REGISTER_GLOBAL_EXPEDITED` for the caller's current
/// address space, updating this CPU and any remote CPU currently executing the
/// same CR3 (plus issuing a barrier-only IPI to synchronize sibling threads).
/// Returns `false` if any remote sibling CPU failed to acknowledge within the timeout.
pub fn note_current_mm_membarrier_global_registered(has_other_holders: bool) -> bool {
    struct GlobalRegInFlightGuard;
    impl GlobalRegInFlightGuard {
        #[inline]
        fn enter() -> Self {
            // lint-fetch-add: allow (paired membarrier global registration refcount, bounded by live tasks)
            MEMBARRIER_GLOBAL_REG_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
            let _ =
                MEMBARRIER_GLOBAL_REG_EPOCH.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                    Some(v.wrapping_add(1))
                });
            Self
        }
    }
    impl Drop for GlobalRegInFlightGuard {
        #[inline]
        fn drop(&mut self) {
            let _ =
                MEMBARRIER_GLOBAL_REG_EPOCH.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                    Some(v.wrapping_add(1))
                });
            MEMBARRIER_GLOBAL_REG_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let _in_flight = GlobalRegInFlightGuard::enter();
    #[cfg(any(test, feature = "host_harness"))]
    {
        let _ = has_other_holders;
        set_current_cpu_membarrier_global_registered(true);
        core::sync::atomic::fence(Ordering::SeqCst);
        true
    }
    #[cfg(not(any(test, feature = "host_harness")))]
    {
        let pin = ShootdownCpuPin::new();
        let self_id = pin.cpu_id();
        if let Some(slot) = CPU_MEMBARRIER_SLOTS.get(self_id) {
            slot.global_registered.store(true, Ordering::SeqCst);
        }
        if !has_other_holders || cpu_local::num_online_cpus() <= 1 {
            core::sync::atomic::fence(Ordering::SeqCst);
            return true;
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let my_cr3 = canonical_shootdown_cr3(self_id);
        let online = cpu_local::online_cpu_mask();
        let max_tracked = core::cmp::min(max_cpus(), 64);
        let sel = select_target_cpus_from_state(
            my_cr3,
            self_id,
            online,
            max_tracked,
            false,
            |cpu| lapic_id_for_cpu(cpu).is_some(),
            |cpu| CPU_ACTIVE_CR3[cpu].0.load(Ordering::SeqCst),
        );
        for cpu in sel.targets.iter() {
            if let Some(slot) = CPU_MEMBARRIER_SLOTS.get(cpu) {
                slot.global_registered.store(true, Ordering::SeqCst);
            }
        }
        execute_membarrier_targets(sel.targets, false)
    }
}

/// Drain this CPU's mailbox from a page fault's Busy return.
///
/// Guarded usercopy retries its fault with the saved IF=0, so the shootdown IPI
/// of a remote page-table holder cannot arrive while it spins; this drain is
/// how that holder gets its acknowledgement. #PF has cleared AC and keeps IRQs
/// disabled, which satisfies [`handle_shootdown_ipi`]'s single-consumer rule.
pub fn drain_from_fault() {
    #[cfg(feature = "syscall_test")]
    let (head_before, acked_before) = {
        let mailbox = current_cpu().tlb_mailbox();
        (
            mailbox.head.load(Ordering::Acquire),
            mailbox.ack_gen.load(Ordering::Acquire),
        )
    };
    handle_shootdown_ipi();
    if has_pending_membarrier() {
        handle_membarrier_ipi();
    }
    #[cfg(feature = "syscall_test")]
    {
        let mailbox = current_cpu().tlb_mailbox();
        if mailbox.head.load(Ordering::Acquire) != head_before
            || mailbox.ack_gen.load(Ordering::Acquire) != acked_before
        {
            ACKS_FROM_FAULT_DRAIN.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// See [`drain_from_fault`].
#[cfg(feature = "syscall_test")]
pub fn acks_from_fault_drain() -> u64 {
    ACKS_FROM_FAULT_DRAIN.load(Ordering::Acquire)
}

const _: () = assert!(core::mem::align_of::<AlignedActiveCr3>() == 64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targeted_hits_only_matching_cr3() {
        let active = [0x1000u64, 0x1000, 0x2000, 0x3000];
        let sel =
            select_target_cpus_from_state(0x1000, 0, 0b1111, 4, false, |_| true, |cpu| active[cpu]);
        assert_eq!(sel.kind, TargetSelectionKind::TargetedIpi);
        assert_eq!(sel.targets.0, 1u64 << 1);
    }

    #[test]
    fn targeted_zero_ipi_when_no_remote_matches() {
        let active = [0x1000u64, 0x2000, 0x3000, 0x4000];
        let sel =
            select_target_cpus_from_state(0x1000, 0, 0b1111, 4, false, |_| true, |cpu| active[cpu]);
        assert_eq!(sel.kind, TargetSelectionKind::TargetedZeroIpi);
        assert!(sel.targets.is_empty());
    }

    #[test]
    fn untracked_zero_slot_fails_closed_included() {
        // CPU 1 matches, CPU 2 is untracked (0 -> must be included), CPU 3 is on
        // another tracked CR3 (safely skipped).
        let active = [0x1000u64, 0x1000, 0, 0x3000];
        let sel =
            select_target_cpus_from_state(0x1000, 0, 0b1111, 4, false, |_| true, |cpu| active[cpu]);
        assert_eq!(sel.kind, TargetSelectionKind::TargetedIpi);
        assert_eq!(sel.targets.0, (1u64 << 1) | (1u64 << 2));
    }

    #[test]
    fn all_untracked_zero_slots_fails_closed() {
        let active = [0x1000u64, 0, 0, 0];
        let sel =
            select_target_cpus_from_state(0x1000, 0, 0b1111, 4, false, |_| true, |cpu| active[cpu]);
        assert_eq!(sel.kind, TargetSelectionKind::TargetedIpi);
        assert_eq!(sel.targets.0, 0b1110);
    }

    #[test]
    fn target_cr3_zero_forces_broadcast() {
        let active = [0x1000u64, 0x2000, 0x3000, 0x4000];
        let sel =
            select_target_cpus_from_state(0, 0, 0b1111, 4, false, |_| true, |cpu| active[cpu]);
        assert_eq!(sel.kind, TargetSelectionKind::BroadcastFallback);
        assert_eq!(sel.targets.0, 0b1110);
    }

    #[test]
    fn kernel_half_range_forces_broadcast() {
        assert!(!range_touches_kernel_half(VirtAddr::new(0x1000), 4096));
        assert!(!range_touches_kernel_half(
            VirtAddr::new(USER_HALF_END - 4096),
            4096
        ));
        // Crossing into the non-canonical hole / kernel half fails closed.
        assert!(range_touches_kernel_half(
            VirtAddr::new(USER_HALF_END - 4096),
            8192
        ));
        // Non-canonical boundary and canonical high-half start both fail closed.
        assert!(range_touches_kernel_half(
            unsafe { VirtAddr::new_unsafe(USER_HALF_END) },
            4096
        ));
        assert!(range_touches_kernel_half(
            VirtAddr::new(0xFFFF_8000_0000_0000),
            4096
        ));
        assert!(range_touches_kernel_half(
            VirtAddr::new(crate::page_table::PHYSICAL_MEMORY_OFFSET),
            4096
        ));
        // Address arithmetic overflow fails closed.
        assert!(range_touches_kernel_half(
            VirtAddr::new(u64::MAX - 4095),
            8192
        ));
    }

    #[test]
    fn nonzero_pcid_active_forces_broadcast() {
        let active = [0x1000u64, 0x2000, 0x3000, 0x4000];
        let sel =
            select_target_cpus_from_state(0x1000, 0, 0b1111, 4, true, |_| true, |cpu| active[cpu]);
        assert_eq!(sel.kind, TargetSelectionKind::BroadcastFallback);
        assert_eq!(sel.targets.0, 0b1110);
    }

    #[test]
    fn canonical_cr3_kpti_dual_root_resolution() {
        // Normal Ring-0 fast path: hw == tracked != 0.
        assert_eq!(
            resolve_canonical_shootdown_cr3(0xA000, 0xA000, None),
            0xA000
        );
        // KPTI Ring-3 #PF CoW path: hw == user_cr3, tracked == kernel_cr3.
        assert_eq!(
            resolve_canonical_shootdown_cr3(0xB000, 0xA000, Some((0xB000, 0xA000))),
            0xA000
        );
        // Unexpected CR3 mismatch fails closed to 0 (broadcast).
        assert_eq!(
            resolve_canonical_shootdown_cr3(0xC000, 0xA000, Some((0xB000, 0xA000))),
            0
        );
        // Torn/odd seqlock snapshot (None) with hw != tracked fails closed to 0.
        assert_eq!(resolve_canonical_shootdown_cr3(0xB000, 0xA000, None), 0);
        // Untracked local slot (0) fails closed to 0.
        assert_eq!(
            resolve_canonical_shootdown_cr3(0xA000, 0, Some((0xA000, 0xA000))),
            0
        );
    }

    /// Issue #109 §1.1 (H2) negative-control test: reproduce the MPSC out-of-order
    /// global-generation race where Sender B (global gen=11) wins `mailbox.tail`
    /// slot 0 and is drained BEFORE Sender A (global gen=10) enqueues slot 1.
    ///
    /// Under the old `ack_gen >= global_gen` check, Sender A would falsely observe
    /// `11 >= 10` and free frames before the target CPU ever flushed slot 1.
    /// Under the per-mailbox FIFO `head >= ticket` contract, Sender A stays blocked
    /// until the consumer actually processes slot 1 and advances `head` to 2.
    #[test]
    fn mpsc_out_of_order_enqueue_ticket_prevents_premature_ack() {
        let mailbox = TlbShootdownMailbox::new();

        // Sender B (global gen=11) claims slot 0 first -> ticket 1.
        let ticket_b = enqueue_mailbox(&mailbox, 0x2000, 0x4000, 4096).expect("slot 0");
        assert_eq!(ticket_b, 1);

        // Target CPU drains slot 0 (head: 0 -> 1). Suppose a fallback also
        // advanced ack_gen to 11 (higher than Sender A's global gen=10).
        let slot0 = &mailbox.entries[0];
        assert_ne!(slot0.generation.load(Ordering::Acquire), 0);
        slot0.generation.store(0, Ordering::Release);
        mailbox.head.store(1, Ordering::Release);
        mailbox.ack_gen.store(11, Ordering::Release);

        // Sender B (ticket 1) is now genuinely complete.
        assert!(target_mailbox_completed(&mailbox, ticket_b, false));

        // Now Sender A (global gen=10 < ack_gen=11) claims slot 1 -> ticket 2.
        let ticket_a = enqueue_mailbox(&mailbox, 0x1000, 0x8000, 4096).expect("slot 1");
        assert_eq!(ticket_a, 2);

        // Old buggy check (`ack_gen >= 10`) would falsely return true here!
        assert!(mailbox.ack_gen.load(Ordering::Acquire) >= 10);
        // New FIFO ticket check (`head >= 2`) MUST remain false until slot 1 is drained.
        assert!(
            !target_mailbox_completed(&mailbox, ticket_a, false),
            "H2: out-of-order MPSC sender must NOT observe completion before its slot is drained"
        );

        // Consumer drains slot 1 (head: 1 -> 2): NOW Sender A completes.
        let slot1 = &mailbox.entries[1];
        assert_ne!(slot1.generation.load(Ordering::Acquire), 0);
        slot1.generation.store(0, Ordering::Release);
        mailbox.head.store(2, Ordering::Release);
        assert!(target_mailbox_completed(&mailbox, ticket_a, false));

        // Saturated-mailbox fallback path mints an atomic per-mailbox epoch and
        // waits strictly on `ack_gen >= fallback_ticket`.
        mailbox.request_gen.store(11, Ordering::Release);
        let fallback_ticket = mailbox.request_gen.fetch_add(1, Ordering::AcqRel) + 1;
        assert_eq!(fallback_ticket, 12);
        assert!(!target_mailbox_completed(&mailbox, fallback_ticket, true));
        mailbox.ack_gen.store(12, Ordering::Release);
        assert!(target_mailbox_completed(&mailbox, fallback_ticket, true));
    }

    /// Issue #109 rollup audit (ASTRA-2): Two concurrent IF=0 shootdown senders
    /// targeting each other (e.g. `AS_PT_LOCKS` vs `KERNEL_PT_LOCK`) must both
    /// converge without deadlock when each drains its own mailbox while polling.
    #[test]
    fn reciprocal_if0_shootdown_drains_local_mailbox_and_converges() {
        use std::sync::{Arc, Barrier};
        use std::thread;
        use std::time::{Duration, Instant};

        fn drain_simulated(mailbox: &TlbShootdownMailbox) {
            loop {
                let head = mailbox.head.load(Ordering::Acquire);
                let tail = mailbox.tail.load(Ordering::Acquire);
                if head >= tail {
                    break;
                }
                let slot = (head as usize) % TLB_SHOOTDOWN_QUEUE_LEN;
                let entry = &mailbox.entries[slot];
                if entry.generation.load(Ordering::Acquire) == 0 {
                    spin_loop();
                    continue;
                }
                entry.generation.store(0, Ordering::Release);
                mailbox.head.store(head + 1, Ordering::Release);
            }
            let req = mailbox.request_gen.load(Ordering::Acquire);
            if req > mailbox.ack_gen.load(Ordering::Acquire) {
                mailbox.ack_gen.store(req, Ordering::Release);
            }
        }

        let mb_a = Arc::new(TlbShootdownMailbox::new());
        let mb_b = Arc::new(TlbShootdownMailbox::new());
        let start = Arc::new(Barrier::new(2));

        // Both CPUs enqueue shootdowns targeting each other before waiting.
        let ticket_on_b = enqueue_mailbox(&mb_b, 0x1000, 0x4000, 4096).expect("enqueue B");
        let ticket_on_a = enqueue_mailbox(&mb_a, 0, 0, 0).expect("enqueue A");

        let mb_a2 = Arc::clone(&mb_a);
        let mb_b2 = Arc::clone(&mb_b);
        let start2 = Arc::clone(&start);
        let t_b = thread::spawn(move || {
            start2.wait();
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                // Drain local mailbox on each poll (and upon exiting IF=0,
                // mirroring pending 0xFE IPI delivery when interrupts re-enable).
                drain_simulated(&mb_b2);
                if target_mailbox_completed(&mb_a2, ticket_on_a, false) {
                    drain_simulated(&mb_b2);
                    return true;
                }
                thread::yield_now();
            }
            false
        });

        start.wait();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut a_done = false;
        while Instant::now() < deadline {
            drain_simulated(&mb_a);
            if target_mailbox_completed(&mb_b, ticket_on_b, false) {
                drain_simulated(&mb_a);
                a_done = true;
                break;
            }
            thread::yield_now();
        }
        let b_done = t_b.join().expect("thread B joined");
        assert!(a_done && b_done, "reciprocal shootdown failed to converge");
    }

    #[test]
    fn ack_wait_clock_resends_warns_and_succeeds_before_timeout() {
        let clock = core::cell::Cell::new(0u64);
        let mut drains = 0usize;
        let mut resend_ms = alloc::vec::Vec::new();
        let mut warn_ms = alloc::vec::Vec::new();

        // Advance clock by 25 ms per outer sample; ACK arrives once clock >= 750 ms.
        let outcome = wait_for_acks_with_clock(
            1_000, // 1000 ticks/ms for deterministic synthetic clock
            50,    // resend every 50 ms
            500,   // first warning at 500 ms
            2_000, // repeat warning every 2000 ms
            10_000,
            100_000,
            || {
                let now = clock.get();
                clock.set(now + 25_000);
                now
            },
            || clock.get() >= 775_000,
            || drains += 1,
            |ms| resend_ms.push(ms),
            |ms| warn_ms.push(ms),
        );

        assert!(
            outcome.acked,
            "750ms host pause must succeed before 10s deadline"
        );
        assert!(drains >= 64, "local mailbox must be drained while waiting");
        assert_eq!(warn_ms, [500], "expected exactly one slow warning at 500ms");
        assert!(
            resend_ms.len() >= 14 && resend_ms[0] == 50,
            "expected periodic 50ms IPI resends, got {:?}",
            resend_ms
        );
    }

    #[test]
    fn ack_wait_clock_times_out_at_deadline_and_on_frozen_tsc() {
        // 1. Normal advancing clock hits fatal deadline at 10_000 ms.
        let mut clock = 0u64;
        let mut warnings = 0usize;
        let mut resends = 0usize;
        let out = wait_for_acks_with_clock(
            1_000,
            50,
            500,
            2_000,
            10_000,
            100_000,
            || {
                let now = clock;
                clock += 500_000; // 500 ms per outer sample
                now
            },
            || false,
            || {},
            |_| resends += 1,
            |_| warnings += 1,
        );
        assert!(!out.acked);
        assert_eq!(out.elapsed_ms, 10_000);
        assert!(
            warnings >= 4,
            "expected periodic warnings before 10s timeout"
        );
        assert!(
            resends >= 18,
            "expected periodic resends before 10s timeout"
        );

        // 2. Frozen TSC (delta == 0) still resends IPIs periodically and terminates via max_frozen_tsc_spins.
        let mut frozen_resends = 0usize;
        let frozen = wait_for_acks_with_clock(
            1_000,
            50,
            500,
            2_000,
            10_000,
            256,
            || 42,
            || false,
            || {},
            |_| frozen_resends += 1,
            |_| {},
        );
        assert!(!frozen.acked);
        assert_eq!(frozen.elapsed_ms, 0);
        assert!(
            frozen.resends >= 3 && frozen_resends == frozen.resends,
            "frozen TSC fallback must still periodically resend IPIs"
        );
    }

    #[test]
    fn remote_address_space_shootdown_targets_only_matching_cpus_and_fails_closed() {
        // CPU 0 (caller) runs root 0x1000, CPU 1 runs target 0x2000,
        // CPU 2 runs unrelated 0x3000, CPU 3 runs target 0x2000.
        let active = [0x1000u64, 0x2000, 0x3000, 0x2000];
        let target_cr3 =
            canonical_target_root(PhysAddr::new(0x2000), VirtAddr::new(0x400000), 4096);
        assert_eq!(target_cr3, 0x2000);

        // Local CPU (0x1000) does not need a local flush for target 0x2000.
        assert_eq!(
            remote_as_local_flush_kind(target_cr3, active[0], false),
            RemoteLocalFlushKind::None
        );
        // Only remote CPUs 1 and 3 running 0x2000 should be targeted; CPU 2 is untouched.
        let sel = select_target_cpus_from_state(
            target_cr3,
            0,
            0b1111,
            4,
            false,
            |_| true,
            |cpu| active[cpu],
        );
        assert_eq!(sel.kind, TargetSelectionKind::TargetedIpi);
        assert_eq!(sel.targets.0, (1 << 1) | (1 << 3));

        // Target root 0x4000 not active on ANY CPU -> zero remote IPIs, zero local flush.
        let idle_sel =
            select_target_cpus_from_state(0x4000, 0, 0b1111, 4, false, |_| true, |cpu| active[cpu]);
        assert_eq!(idle_sel.kind, TargetSelectionKind::TargetedZeroIpi);
        assert!(idle_sel.targets.is_empty());
        assert_eq!(
            remote_as_local_flush_kind(0x4000, active[0], false),
            RemoteLocalFlushKind::None
        );

        // Local CPU running target root requires a local range flush.
        assert_eq!(
            remote_as_local_flush_kind(0x1000, active[0], false),
            RemoteLocalFlushKind::Range
        );
        // Unknown local root (0), wildcard target (0), or active non-zero PCID
        // must fail closed to a full local flush (covering inactive foreign PCIDs).
        assert_eq!(
            remote_as_local_flush_kind(0x2000, 0, false),
            RemoteLocalFlushKind::Full
        );
        assert_eq!(
            remote_as_local_flush_kind(0x2000, active[0], true),
            RemoteLocalFlushKind::Full
        );
        assert_eq!(
            remote_as_local_flush_kind(0x1000, active[0], true),
            RemoteLocalFlushKind::Full
        );
        assert_eq!(
            remote_as_local_flush_kind(0, active[0], false),
            RemoteLocalFlushKind::Full
        );

        // Fail-closed CR3=0 broadcast on zero root_phys, kernel-half address, or overflow.
        assert_eq!(
            canonical_target_root(PhysAddr::new(0), VirtAddr::new(0x400000), 4096),
            0
        );
        assert_eq!(
            canonical_target_root(
                PhysAddr::new(0x2000),
                VirtAddr::new(0xffff_8000_0000_0000),
                4096
            ),
            0
        );
        assert_eq!(
            canonical_target_root(
                PhysAddr::new(0x2000),
                VirtAddr::new(USER_HALF_END - 4096),
                8192
            ),
            0
        );
        assert_eq!(
            canonical_target_root(PhysAddr::new(0x2000), VirtAddr::new(u64::MAX - 16), 64),
            0
        );
        // Low PCID/flag bits on root_phys are stripped to the canonical 4 KiB root.
        assert_eq!(
            canonical_target_root(PhysAddr::new(0x2003), VirtAddr::new(0x400000), 4096),
            0x2000
        );
    }

    #[test]
    fn remote_address_space_range_normalization_bounds_pages_and_falls_back() {
        // Multi-page unaligned user write normalizes to exact page-aligned bounds.
        match normalize_range(VirtAddr::new(0x401234), 0x2500) {
            RangeOp::Pages { start, len, pages } => {
                assert_eq!(start, 0x401000);
                assert_eq!(len, 0x3000);
                assert_eq!(pages, 3);
            }
            RangeOp::Full => panic!("expected page-range flush for 3 pages"),
        }

        // Large 2 MiB THP collapse exceeds FULL_FLUSH_THRESHOLD -> Full flush for target CR3.
        assert!(matches!(
            normalize_range(VirtAddr::new(0x200000), 2 * 1024 * 1024),
            RangeOp::Full
        ));
    }

    #[test]
    fn membarrier_global_expedited_targets_only_registered_cpus() {
        let registered = [true, false, true, false, true];
        let targets = select_membarrier_global_expedited_targets(
            0,
            0b1_1111,
            5,
            |_| true,
            |cpu| registered[cpu],
        );
        // Self (CPU 0) excluded; unregistered CPUs 1 and 3 excluded; only CPUs 2 and 4 targeted.
        assert_eq!(targets.0, (1u64 << 2) | (1u64 << 4));

        // When no remote CPU is running a registered mm, zero IPIs are sent.
        let none =
            select_membarrier_global_expedited_targets(0, 0b1_1111, 5, |_| true, |cpu| cpu == 0);
        assert!(none.is_empty());
    }

    #[test]
    fn membarrier_barrier_ipi_executes_without_tlb_full_flushes() {
        use std::sync::atomic::AtomicUsize;

        let stats_before = get_stats();
        let (barriers_before, _) = membarrier_stats();

        // Direct membarrier invocations must succeed and never bump STATS_FULL_FLUSHES
        // or shootdown_ipis.
        assert!(membarrier_global());
        assert!(membarrier_global_expedited());
        assert!(membarrier_current_as());
        assert!(membarrier_current_as_with_sync_core(true));

        let stats_after = get_stats();
        let (barriers_after, _) = membarrier_stats();
        assert_eq!(stats_after.full_flushes, stats_before.full_flushes);
        assert_eq!(stats_after.shootdown_ipis, stats_before.shootdown_ipis);
        assert!(barriers_after >= barriers_before + 4);

        // Exercise both plain and SYNC_CORE barrier-only IPI request/ACK handshakes
        // on a dedicated test CPU slot (slot 3) to avoid interfering with CPU 0.
        let test_cpu = 3usize;
        if test_cpu < CPU_MEMBARRIER_SLOTS.len() {
            let slot = &CPU_MEMBARRIER_SLOTS[test_cpu];
            let ticket = slot.request_gen.fetch_add(1, Ordering::AcqRel) + 1;
            let mut tickets = [0u64; 64];
            tickets[test_cpu] = ticket;
            let mut mask = CpuMask::empty();
            mask.insert(test_cpu);
            assert!(!membarrier_targets_acked(mask, &tickets, false));

            // Receiver handles the plain barrier-only IPI cleanly without flushing TLBs.
            let handled = AtomicUsize::new(0);
            handle_membarrier_ipi_for_cpu(test_cpu);
            handled.fetch_add(1, Ordering::SeqCst);
            assert_eq!(handled.load(Ordering::Acquire), 1);
            assert!(membarrier_targets_acked(mask, &tickets, false));
            assert_eq!(get_stats().full_flushes, stats_before.full_flushes);

            // SYNC_CORE uses its own request/ACK generation pair so a plain drain
            // cannot acknowledge a SYNC_CORE ticket without executing CPUID.
            let sc_ticket = slot.sync_core_request_gen.fetch_add(1, Ordering::AcqRel) + 1;
            let plain_ticket = slot.request_gen.fetch_add(1, Ordering::AcqRel) + 1;
            let mut sc_tickets = [0u64; 64];
            sc_tickets[test_cpu] = sc_ticket;
            let mut plain_tickets = [0u64; 64];
            plain_tickets[test_cpu] = plain_ticket;
            assert!(!membarrier_targets_acked(mask, &sc_tickets, true));
            assert!(!membarrier_targets_acked(mask, &plain_tickets, false));

            handle_membarrier_ipi_for_cpu(test_cpu);
            assert!(membarrier_targets_acked(mask, &sc_tickets, true));
            assert!(membarrier_targets_acked(mask, &plain_tickets, false));
            assert_eq!(get_stats().full_flushes, stats_before.full_flushes);
        }
    }
}
