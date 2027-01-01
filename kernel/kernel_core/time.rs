//! 简单时间管理模块
//!
//! 提供基于时钟中断的时间戳支持

use alloc::vec::Vec;
use core::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use spin::{Mutex, Once};

/// Calibration stage: uncalibrated (waiting for initial >= 10 ms HPET window).
const TSC_CAL_STAGE_NONE: u64 = 0;
/// Calibration stage: initial >= 10 ms calibration active, awaiting >= 100 ms refinement.
const TSC_CAL_STAGE_INITIAL: u64 = 1;
/// Calibration stage: refined >= 100 ms calibration complete.
const TSC_CAL_STAGE_REFINED: u64 = 2;
/// Calibration stage: non-invariant TSC (e.g. QEMU TCG), permanently disabled.
const TSC_CAL_STAGE_DISABLED: u64 = 3;

/// Initial TSC calibration window (10 ms of authoritative HPET time).
const TSC_CAL_INITIAL_NS: u64 = 10_000_000;
/// Precision refinement window (100 ms of authoritative HPET time).
const TSC_CAL_REFINED_NS: u64 = 100_000_000;
/// Maximum interpolation window from the last HPET resync anchor (~64 ms, 8x
/// the 8 ms periodic resync cadence). Older anchors fall back to HPET.
const TSC_MAX_INTERP_NS: u64 = 64_000_000;
/// Reject calibration brackets wider than 5M cycles (~1–2 ms) so a hypervisor
/// vCPU preemption between `tsc_before` and `tsc_after` cannot skew `tsc_mult`.
const TSC_CAL_MAX_BRACKET_CYCLES: u64 = 5_000_000;
/// Reject steady-state resync brackets wider than 500 us while the existing
/// anchor is still fresh (< half of `TSC_MAX_INTERP_NS`).
const TSC_RESYNC_MAX_BRACKET_NS: u64 = 500_000;
/// Maximum Q32.32 multiplier (1000 ns/cycle = 1 MHz minimum supported TSC).
const TSC_MAX_Q32_32_MULT: u128 = 1000u128 << 32;
/// Maximum seqlock reader retries before falling back to hardware HPET.
const TSC_SEQLOCK_MAX_RETRIES: usize = 8;

/// Check whether TSC runs at a constant, invariant rate suitable for
/// HPET-anchored kernel and userspace vDSO timekeeping.
///
/// Mirrors Linux `arch/x86/kernel/tsc.c`:
/// 1. Architectural `CPUID.80000007H:EDX[8]` (Invariant TSC) on bare metal or
///    KVM `-cpu host` / `+invtsc`.
/// 2. KVM paravirtualized guest (`CPUID.01H:ECX[31]` Hypervisor Present,
///    `CPUID.40000000H` signature `"KVMKVMKVM\0\0\0"`, and `CPUID.40000001H:EAX`
///    bit 3 `KVM_FEATURE_CLOCKSOURCE2`), which exposes a host-synchronized
///    constant TSC even when QEMU presents `-cpu qemu64`.
///
/// QEMU TCG does not advertise either bit and stays on direct HPET reads.
#[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
#[inline]
pub(crate) fn invariant_tsc_available() -> bool {
    // SAFETY: CPUID leaves 0x1, 0x4000_0000/0x4000_0001 (gated on HV bit), and
    // 0x8000_0000/0x8000_0007 (gated on max extended leaf) are architecturally safe.
    unsafe {
        let ext = core::arch::x86_64::__cpuid(0x8000_0000);
        if ext.eax >= 0x8000_0007 {
            let apm = core::arch::x86_64::__cpuid(0x8000_0007);
            if (apm.edx & (1 << 8)) != 0 {
                return true;
            }
        }
        let feat = core::arch::x86_64::__cpuid(0x1);
        if (feat.ecx & (1 << 31)) != 0 {
            let hv = core::arch::x86_64::__cpuid(0x4000_0000);
            // "KVMKVMKVM\0\0\0" in EBX, ECX, EDX
            const KVM_EBX: u32 = u32::from_le_bytes(*b"KVMK");
            const KVM_ECX: u32 = u32::from_le_bytes(*b"VMKV");
            const KVM_EDX: u32 = u32::from_le_bytes(*b"M\0\0\0");
            if hv.ebx == KVM_EBX && hv.ecx == KVM_ECX && hv.edx == KVM_EDX && hv.eax >= 0x4000_0001
            {
                let kvm_feat = core::arch::x86_64::__cpuid(0x4000_0001);
                // KVM_FEATURE_CLOCKSOURCE2 (bit 3) indicates stable KVM clock/TSC.
                if (kvm_feat.eax & (1 << 3)) != 0 {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
#[inline]
pub(crate) fn invariant_tsc_available() -> bool {
    false
}

/// Seqlock-protected HPET-calibrated TSC timekeeper for lock-free, zero-MMIO
/// kernel monotonic timekeeping.
///
/// Anchored to the authoritative hardware HPET every 8 ms in `on_timer_tick()`
/// so long-term drift is strictly zero, while steady-state `monotonic_ns()` /
/// `realtime_ns()` calls avoid KVM HPET MMIO VM-exits completely.
#[repr(align(64))]
pub(crate) struct TscTimekeeper {
    /// 0 = inactive, even (>0) = consistent snapshot, odd = resync in progress.
    seq: AtomicU64,
    /// Authoritative HPET monotonic nanoseconds at `tsc_base`.
    base_ns: AtomicU64,
    /// Midpoint TSC reading captured around the HPET read for `base_ns`.
    tsc_base: AtomicU64,
    /// Q32.32 fixed-point nanoseconds-per-TSC-cycle multiplier.
    tsc_mult: AtomicU64,
    /// Maximum TSC delta from `tsc_base` before falling back to HPET (~64 ms).
    tsc_max_delta: AtomicU64,
    /// Calibration baseline HPET nanoseconds.
    cal_start_ns: AtomicU64,
    /// Calibration baseline TSC midpoint.
    cal_start_tsc: AtomicU64,
    /// Calibration state machine (`TSC_CAL_STAGE_*`).
    cal_stage: AtomicU64,
    /// Non-blocking IRQ-safe writer guard.
    update_lock: AtomicBool,
}

impl TscTimekeeper {
    pub(crate) const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            base_ns: AtomicU64::new(0),
            tsc_base: AtomicU64::new(0),
            tsc_mult: AtomicU64::new(0),
            tsc_max_delta: AtomicU64::new(0),
            cal_start_ns: AtomicU64::new(0),
            cal_start_tsc: AtomicU64::new(0),
            cal_stage: AtomicU64::new(TSC_CAL_STAGE_NONE),
            update_lock: AtomicBool::new(false),
        }
    }

    /// Returns `true` while TSC timekeeping is eligible for periodic HPET resync.
    #[inline]
    pub(crate) fn needs_resync(&self) -> bool {
        self.cal_stage.load(Ordering::Relaxed) != TSC_CAL_STAGE_DISABLED
    }

    /// Lock-free seqlock read using an explicit TSC sampling function.
    ///
    /// Returns `None` if uncalibrated, disabled, contended beyond the bounded
    /// retry limit, stale (`> tsc_max_delta`), or wildly regressed.
    #[inline]
    pub(crate) fn try_read_with(&self, mut read_tsc_fn: impl FnMut() -> u64) -> Option<u64> {
        for _ in 0..TSC_SEQLOCK_MAX_RETRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let base_ns = self.base_ns.load(Ordering::Relaxed);
            let tsc_base = self.tsc_base.load(Ordering::Relaxed);
            let tsc_mult = self.tsc_mult.load(Ordering::Relaxed);
            let tsc_max_delta = self.tsc_max_delta.load(Ordering::Relaxed);
            let tsc_now = read_tsc_fn();
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                if tsc_mult == 0 || tsc_max_delta == 0 {
                    return None;
                }
                let signed_delta = tsc_now.wrapping_sub(tsc_base) as i64;
                let delta_tsc = if signed_delta <= 0 {
                    // Small cross-CPU TSC skew clamps to 0 (global floor preserves
                    // strict monotonicity); huge backward jumps fall back to HPET.
                    if signed_delta.unsigned_abs() > tsc_max_delta {
                        return None;
                    }
                    0u64
                } else {
                    let d = signed_delta as u64;
                    if d > tsc_max_delta {
                        return None;
                    }
                    d
                };
                let delta_ns = (((delta_tsc as u128) * (tsc_mult as u128)) >> 32) as u64;
                return Some(base_ns.saturating_add(delta_ns));
            }
        }
        None
    }

    /// Lock-free seqlock read using serialized `lfence; rdtsc`.
    #[inline]
    pub(crate) fn try_read_ns(&self) -> Option<u64> {
        self.try_read_with(read_tsc_ordered)
    }

    /// IRQ-safe, non-blocking HPET calibration and anchor resync.
    ///
    /// `hpet_ns` must come from the authoritative hardware HPET bracketed by
    /// `tsc_before` and `tsc_after`.
    pub(crate) fn resync(
        &self,
        hpet_ns: u64,
        tsc_before: u64,
        tsc_after: u64,
        invariant_tsc: bool,
    ) {
        self.resync_with_floor(hpet_ns, hpet_ns, tsc_before, tsc_after, invariant_tsc);
    }

    /// Like [`resync`], using raw `hpet_ns` for frequency calibration while
    /// clamping the published anchor `base_ns` to at least `anchor_floor_ns`
    /// so resyncs can never pull the TSC anchor behind `LAST_MONOTONIC_NS`.
    pub(crate) fn resync_with_floor(
        &self,
        hpet_ns: u64,
        anchor_floor_ns: u64,
        tsc_before: u64,
        tsc_after: u64,
        invariant_tsc: bool,
    ) {
        if self.cal_stage.load(Ordering::Relaxed) == TSC_CAL_STAGE_DISABLED {
            return;
        }
        if self
            .update_lock
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }

        self.resync_locked(
            hpet_ns,
            anchor_floor_ns,
            tsc_before,
            tsc_after,
            invariant_tsc,
        );
        self.update_lock.store(false, Ordering::Release);
    }

    fn resync_locked(
        &self,
        hpet_ns: u64,
        anchor_floor_ns: u64,
        tsc_before: u64,
        tsc_after: u64,
        invariant_tsc: bool,
    ) {
        if !invariant_tsc {
            self.cal_stage
                .store(TSC_CAL_STAGE_DISABLED, Ordering::Relaxed);
            return;
        }

        let tsc_span = tsc_after.wrapping_sub(tsc_before);
        let tsc_mid = tsc_before.wrapping_add(tsc_span >> 1);

        let mut mult = self.tsc_mult.load(Ordering::Relaxed);
        let mut max_delta = self.tsc_max_delta.load(Ordering::Relaxed);
        let stage = self.cal_stage.load(Ordering::Relaxed);

        if stage < TSC_CAL_STAGE_REFINED && tsc_span <= TSC_CAL_MAX_BRACKET_CYCLES {
            let start_ns = self.cal_start_ns.load(Ordering::Relaxed);
            if start_ns == 0 {
                if hpet_ns > 0 && tsc_mid > 0 {
                    self.cal_start_ns.store(hpet_ns, Ordering::Relaxed);
                    self.cal_start_tsc.store(tsc_mid, Ordering::Relaxed);
                }
            } else {
                let dt_ns = hpet_ns.saturating_sub(start_ns);
                let dt_tsc = tsc_mid.wrapping_sub(self.cal_start_tsc.load(Ordering::Relaxed));
                let target_ns = if stage == TSC_CAL_STAGE_NONE {
                    TSC_CAL_INITIAL_NS
                } else {
                    TSC_CAL_REFINED_NS
                };
                if dt_ns >= target_ns && dt_tsc >= 100_000 {
                    // Nearest-integer Q32.32 fixed-point multiplier:
                    // mult = round((dt_ns << 32) / dt_tsc).
                    let dt_tsc_u128 = dt_tsc as u128;
                    let raw_mult =
                        (((dt_ns as u128) << 32).saturating_add(dt_tsc_u128 >> 1)) / dt_tsc_u128;
                    if raw_mult > 0 && raw_mult <= TSC_MAX_Q32_32_MULT {
                        let clamp_tsc = ((TSC_MAX_INTERP_NS as u128) << 32) / raw_mult;
                        let clamped_max = clamp_tsc.clamp(1, i64::MAX as u128) as u64;
                        mult = raw_mult as u64;
                        max_delta = clamped_max;
                        let next_stage = if dt_ns >= TSC_CAL_REFINED_NS {
                            TSC_CAL_STAGE_REFINED
                        } else {
                            TSC_CAL_STAGE_INITIAL
                        };
                        self.cal_stage.store(next_stage, Ordering::Relaxed);
                    }
                }
            }
        }

        if mult == 0 || max_delta == 0 {
            return;
        }

        // If already active, skip a resync sample whose HPET read suffered a
        // hypervisor vCPU preemption (> 500 us) while the current anchor is
        // still well within half of its validity window.
        let cur_seq = self.seq.load(Ordering::Relaxed);
        if cur_seq >= 2 {
            let span_ns = (((tsc_span as u128) * (mult as u128)) >> 32) as u64;
            let prev_tsc = self.tsc_base.load(Ordering::Relaxed);
            let age_tsc = tsc_mid.wrapping_sub(prev_tsc);
            if span_ns > TSC_RESYNC_MAX_BRACKET_NS && age_tsc < (max_delta >> 1) {
                return;
            }
        }

        let odd_seq = cur_seq.wrapping_add(1);
        let mut even_seq = cur_seq.wrapping_add(2);
        if even_seq == 0 {
            even_seq = 2;
        }
        self.seq.store(odd_seq, Ordering::Release);
        fence(Ordering::Release);

        self.base_ns
            .store(hpet_ns.max(anchor_floor_ns), Ordering::Relaxed);
        self.tsc_base.store(tsc_mid, Ordering::Relaxed);
        self.tsc_mult.store(mult, Ordering::Relaxed);
        self.tsc_max_delta.store(max_delta, Ordering::Relaxed);

        fence(Ordering::Release);
        self.seq.store(even_seq, Ordering::Release);
    }
}

/// Global HPET-anchored kernel TSC timekeeper.
static TSC_TIMEKEEPER: TscTimekeeper = TscTimekeeper::new();

/// 全局时钟计数器（每次时钟中断递增）
static TICK_COUNT: AtomicU64 = AtomicU64::new(0);

/// 系统启动时间的 TSC 值（用于更精确的时间测量）
static BOOT_TSC: AtomicU64 = AtomicU64::new(0);

/// Optional high-resolution monotonic nanosecond clock callback
/// (registered by `arch::hpet` when a 64-bit HPET counter is present).
type MonotonicNsProvider = fn() -> Option<u64>;
static MONOTONIC_NS_PROVIDER: Once<MonotonicNsProvider> = Once::new();

/// Effective high-resolution clock period in nanoseconds (defaults to 1 ms
/// PIT tick resolution until HPET registers its finer period).
static HIGHRES_RESOLUTION_NS: AtomicU64 = AtomicU64::new(1_000_000);

/// Monotonicity floor: guarantees `monotonic_ns()` never regresses across CPUs
/// or across provider activation.
static LAST_MONOTONIC_NS: AtomicU64 = AtomicU64::new(0);

/// Offset added to `monotonic_ns()` to produce Unix epoch nanoseconds
/// for `CLOCK_REALTIME` / `gettimeofday` (seeded from CMOS RTC at boot).
static WALL_CLOCK_OFFSET_NS: AtomicU64 = AtomicU64::new(0);

/// Ordinary clock reads and IRQ handlers use the lock-free offset alone.
/// Timerfds also need the exact endpoints of the most recent clock step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct WallClockSnapshot {
    pub offset_ns: u64,
    pub revision: u64,
    /// Later of the wall times immediately before and after publication.
    pub reached_ns: u64,
}

static WALL_CLOCK_STATE: Mutex<WallClockSnapshot> = Mutex::new(WallClockSnapshot {
    offset_ns: 0,
    revision: 0,
    reached_ns: 0,
});

pub(crate) fn wall_clock_snapshot() -> WallClockSnapshot {
    *WALL_CLOCK_STATE.lock()
}

/// Pair the arm's monotonic sample with its wall projection. A clock step
/// must not split the observation and charge time to the wrong offset.
pub(crate) fn sample_wall_clock() -> (u64, WallClockSnapshot) {
    let wall = WALL_CLOCK_STATE.lock();
    (monotonic_ns(), *wall)
}

/// Earliest armed process timer (ITIMER_REAL or POSIX timer) expiry in
/// monotonic nanoseconds (`u64::MAX` when no timers are armed).
static NEXT_TIMER_EXPIRY_NS: AtomicU64 = AtomicU64::new(u64::MAX);

/// Set from `on_timer_tick()` when `monotonic_ns() >= NEXT_TIMER_EXPIRY_NS`;
/// drained in safe process context by `drain_deferred_process_timers()`.
static PROCESS_TIMER_DEFERRED: AtomicBool = AtomicBool::new(false);

/// Last TIME_WAIT sweep timestamp (ms)
static LAST_TIME_WAIT_SWEEP: AtomicU64 = AtomicU64::new(0);

/// Last TCP timer sweep timestamp (ms) for retransmission/FIN timers.
static LAST_TCP_TIMER_SWEEP: AtomicU64 = AtomicU64::new(0);

/// Deferred TCP timer work pending flag.
///
/// Set when IRQ-time timer processing is incomplete (lock contention or
/// exceeded socket budget). Cleared when work is drained in safe context.
static TCP_TIMER_DEFERRED: AtomicBool = AtomicBool::new(false);

/// Deferred timestamp for retry.
static TCP_TIMER_DEFERRED_TS: AtomicU64 = AtomicU64::new(0);

/// Whether TIME_WAIT sweep is deferred.
static TCP_TIMER_DEFERRED_TW: AtomicBool = AtomicBool::new(false);
/// Monotonic publication generation for deferred timer work.  A drain may run
/// concurrently with an IRQ producer; clearing the flag is valid only if no
/// newer generation was published in the meantime.
static TCP_TIMER_DEFERRED_GEN: AtomicU64 = AtomicU64::new(0);

/// TCP timer sweep interval in milliseconds (data/FIN retransmission).
///
/// Aligned with Linux `TCP_RTO_MIN = 200 ms` so expired retransmissions fire
/// promptly within 50 ms of deadline instead of adding up to 200 ms of sweep jitter.
const TCP_TIMER_SWEEP_INTERVAL_MS: u64 = 50;

/// TIME_WAIT sweep interval in milliseconds (coarse cleanup).
///
/// TIME_WAIT expiry is 120s (2MSL), so a 1s cadence is sufficient
/// while reducing load compared to the fast retransmission timer.
const TIME_WAIT_SWEEP_INTERVAL_MS: u64 = 1000;

/// 初始化时间子系统
pub fn init() {
    // 记录启动时的 TSC 值
    let tsc = read_tsc();
    BOOT_TSC.store(tsc, Ordering::SeqCst);
}

/// Register a lock-free high-resolution monotonic nanosecond clock source
/// (e.g. 64-bit HPET main counter) and its effective resolution in nanoseconds.
pub fn register_monotonic_ns_provider(provider: MonotonicNsProvider, resolution_ns: u64) {
    let clamped_res = resolution_ns.max(1);
    HIGHRES_RESOLUTION_NS.store(clamped_res, Ordering::Release);
    MONOTONIC_NS_PROVIDER.call_once(|| provider);
    // Seed the TSC calibration baseline immediately from the authoritative HPET
    // so the fast path activates on the first >= 10 ms tick after IRQs start.
    let tsc_before = read_tsc_ordered();
    let raw_hw = raw_hardware_monotonic_ns();
    let tsc_after = read_tsc_ordered();
    if let Some(hpet_ns) = raw_hw {
        TSC_TIMEKEEPER.resync(hpet_ns, tsc_before, tsc_after, invariant_tsc_available());
        let _ = enforce_monotonic(hpet_ns);
    } else {
        let _ = monotonic_ns();
    }
}

/// Seed the wall-clock offset for `CLOCK_REALTIME` / `gettimeofday`
/// from the boot-time CMOS RTC reading (UTC Unix epoch seconds).
pub fn set_wall_clock_epoch_secs(unix_secs: u64) {
    let epoch_ns = unix_secs.saturating_mul(1_000_000_000);
    let _ = publish_wall_clock(|mono| Ok(epoch_ns.saturating_sub(mono)));
}

/// Set the `CLOCK_REALTIME` wall-clock time to `target_ns` (nanoseconds
/// since Unix epoch) and refresh the shared vDSO `vvar` page.
///
/// Rejects values strictly below current monotonic uptime (`Err(())`) so the
/// unsigned `WALL_CLOCK_OFFSET_NS` never saturates to a wrong timestamp.
pub fn set_wall_clock_ns(target_ns: u64) -> Result<(), ()> {
    publish_wall_clock(|mono| target_ns.checked_sub(mono).ok_or(()))
}

fn publish_wall_clock(offset_at: impl FnOnce(u64) -> Result<u64, ()>) -> Result<(), ()> {
    let step = {
        let mut wall = WALL_CLOCK_STATE.lock();
        // Sample the boundary while publications are serialized. Using the
        // walk's later monotonic time with the old offset invents elapsed time.
        let mono = monotonic_ns();
        let wall_off = offset_at(mono)?;
        let changed = wall_off != wall.offset_ns;
        if changed {
            *wall = WallClockSnapshot {
                offset_ns: wall_off,
                revision: wall.revision.wrapping_add(1),
                reached_ns: mono.saturating_add(wall.offset_ns.max(wall_off)),
            };
            WALL_CLOCK_OFFSET_NS.store(wall_off, Ordering::Release);
        }
        crate::vdso::update_vvar_time(mono, wall_off, read_tsc());
        changed.then_some(*wall)
    };
    // Each walk carries its own boundary even if a newer publication wins
    // the race. No timerfd lock or wake callback nests under the clock writer.
    if let Some(step) = step {
        crate::event_fd::timerfd_clock_was_set(step);
    }
    Ok(())
}

/// Current wall-clock offset (`realtime_ns - monotonic_ns`).
#[inline]
pub fn wall_clock_offset_ns() -> u64 {
    WALL_CLOCK_OFFSET_NS.load(Ordering::Acquire)
}

/// System boot timestamp in Unix epoch seconds (`(realtime_ns - monotonic_ns) / 1e9`),
/// matching Linux `getboottime64().tv_sec` for `/proc/stat` `btime`.
/// Tracks `set_wall_clock_epoch_secs()` at boot and `clock_settime()`/`settimeofday()`.
#[inline]
pub fn boot_time_secs() -> u64 {
    wall_clock_offset_ns() / 1_000_000_000
}

/// Read the authoritative hardware monotonic clock source directly (HPET MMIO).
#[inline]
fn raw_hardware_monotonic_ns() -> Option<u64> {
    MONOTONIC_NS_PROVIDER.get().and_then(|f| f())
}

/// Enforce strict cross-CPU monotonic non-regression via `LAST_MONOTONIC_NS`.
#[inline]
fn enforce_monotonic(raw: u64) -> u64 {
    let prev = LAST_MONOTONIC_NS.fetch_max(raw, Ordering::AcqRel);
    raw.max(prev)
}

/// Sample the authoritative hardware HPET bracketed by `lfence; rdtsc`,
/// calibrate/resync `TSC_TIMEKEEPER`, enforce the global monotonicity floor,
/// and return `(monotonic_ns, tsc_mid)`.
///
/// Called from `vdso::ensure_vdso_frames()` (calibrates from the boot HPET
/// baseline before the first userspace instruction executes) and every 8 ticks
/// (~8 ms) from `on_timer_tick()` once userspace (vDSO) is active.
pub(crate) fn resync_tsc_from_hpet_and_read() -> (u64, u64) {
    let sample = || {
        let tsc_before = read_tsc_ordered();
        let raw_hw = raw_hardware_monotonic_ns();
        let tsc_after = read_tsc_ordered();
        (tsc_before, raw_hw, tsc_after)
    };
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    let (tsc_before, raw_hw, tsc_after) =
        x86_64::instructions::interrupts::without_interrupts(sample);
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    let (tsc_before, raw_hw, tsc_after) = sample();

    let mono = enforce_monotonic(raw_hw.unwrap_or_else(|| get_ticks().saturating_mul(1_000_000)));
    if let Some(hpet_ns) = raw_hw {
        if TSC_TIMEKEEPER.needs_resync() {
            TSC_TIMEKEEPER.resync_with_floor(
                hpet_ns,
                mono,
                tsc_before,
                tsc_after,
                invariant_tsc_available(),
            );
        }
    }
    let tsc_mid = tsc_before.wrapping_add(tsc_after.wrapping_sub(tsc_before) >> 1);
    (mono, tsc_mid)
}

/// Current monotonic uptime in nanoseconds.
///
/// Fast path: lock-free HPET-calibrated TSC seqlock interpolation on invariant-TSC
/// CPUs (zero HPET MMIO reads / zero KVM VM-exits). Falls back transparently to
/// the registered 64-bit HPET provider (and then `get_ticks() * 1_000_000`) on
/// non-invariant TSCs (QEMU TCG), before calibration, or if an anchor is stale.
/// Enforces strict cross-CPU monotonicity via `LAST_MONOTONIC_NS`.
#[inline]
pub fn monotonic_ns() -> u64 {
    if let Some(raw) = TSC_TIMEKEEPER.try_read_ns() {
        return enforce_monotonic(raw);
    }
    let raw = raw_hardware_monotonic_ns().unwrap_or_else(|| get_ticks().saturating_mul(1_000_000));
    enforce_monotonic(raw)
}

/// Lock-free read of the most recently observed global monotonic timestamp
/// (nanoseconds) without performing HPET MMIO or writing `LAST_MONOTONIC_NS`.
#[inline]
pub fn last_monotonic_ns() -> u64 {
    LAST_MONOTONIC_NS.load(Ordering::Relaxed)
}

/// Current boot-time uptime in nanoseconds (`CLOCK_BOOTTIME` / `bpf_ktime_get_boot_ns`).
#[inline]
pub fn boottime_ns() -> u64 {
    monotonic_ns()
}

/// Boot clock visible to the current task, including its time namespace offset.
pub fn current_boottime_ns() -> u64 {
    let host = boottime_ns();
    if !crate::time_namespace::any_nonzero_timens_offsets() {
        return host;
    }
    crate::process::current_time_ns().map_or(host, |ns| ns.apply_boottime_ns(host))
}

/// Coarse tick-granularity monotonic uptime in nanoseconds (`CLOCK_MONOTONIC_COARSE` /
/// `bpf_ktime_get_coarse_ns`), updated on timer ticks at 1 ms resolution without TSC/HPET reads.
#[inline]
pub fn monotonic_coarse_ns() -> u64 {
    get_ticks().saturating_mul(1_000_000)
}

/// Current wall-clock Unix epoch time in nanoseconds (`CLOCK_REALTIME`).
#[inline]
pub fn realtime_ns() -> u64 {
    WALL_CLOCK_OFFSET_NS
        .load(Ordering::Acquire)
        .saturating_add(monotonic_ns())
}

/// Effective clock resolution in nanoseconds for `clock_getres(2)`.
#[inline]
pub fn clock_resolution_ns(coarse: bool) -> u64 {
    if coarse {
        1_000_000
    } else {
        HIGHRES_RESOLUTION_NS.load(Ordering::Acquire).max(1)
    }
}

/// Returns `true` when `monotonic_ns()` is backed by a continuously advancing
/// sub-millisecond hardware clocksource (HPET or HPET-calibrated invariant TSC)
/// rather than falling back to 1000 Hz millisecond ticks.
#[inline]
pub fn has_subms_monotonic_clock() -> bool {
    clock_resolution_ns(false) < 1_000_000
        && (TSC_TIMEKEEPER.try_read_ns().is_some() || raw_hardware_monotonic_ns().is_some())
}

/// 时钟中断处理 - 递增时钟计数器
///
/// 应由定时器中断处理程序调用
#[inline]
pub fn on_timer_tick() {
    on_timer_tick_delta(1);
}

/// Advance global tick count by `delta` ms (>= 1) and run BSP tick housekeeping.
///
/// Used both by the 1 kHz periodic tick (`delta == 1`) and by tickless `NO_HZ_IDLE`
/// wakeups on BSP (`delta >= 1`) so `get_ticks()`, vDSO resync, POSIX timers,
/// `timerfd`, and TCP sweeps never stall during multi-millisecond idle sleeps.
#[inline]
pub fn on_timer_tick_delta(delta: u64) {
    let step = delta.max(1);
    let prev = TICK_COUNT.fetch_add(step, Ordering::SeqCst); // lint-fetch-add: allow (monotonic tick counter)
    let current = prev.saturating_add(step);

    // Periodically resync both the kernel TSC timekeeper and the shared vvar
    // page from a single authoritative HPET read every 8 ticks (~8 ms) once
    // userspace (vDSO) is active. Keeping early boot / kernel runtime tests
    // HPET-free avoids injecting periodic MMIO VM-exits during oversubscribed
    // 32-vCPU boot validation while keeping steady-state drift strictly zero.
    let mut cached_mono: Option<u64> = None;
    let crossed_resync_boundary = (prev >> 3) != (current >> 3);
    if crossed_resync_boundary && crate::vdso::is_initialized() {
        let (mono, tsc_mid) = resync_tsc_from_hpet_and_read();
        cached_mono = Some(mono);
        crate::vdso::update_vvar_time(mono, wall_clock_offset_ns(), tsc_mid);
    }

    // Lock-free single-load check for expired process itimers / POSIX timers.
    // Delivery runs in safe process context via `drain_deferred_process_timers()`.
    let next_exp = NEXT_TIMER_EXPIRY_NS.load(Ordering::Acquire);
    if next_exp != u64::MAX {
        let now_mono = cached_mono.unwrap_or_else(monotonic_ns);
        cached_mono = Some(now_mono);
        if now_mono >= next_exp {
            PROCESS_TIMER_DEFERRED.store(true, Ordering::Release);
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_PROCESS_TIMERS,
            );
            crate::request_resched_from_irq();
        }
    }

    // Lock-free single-load check for armed `timerfd` deadlines.
    crate::event_fd::check_timerfd_tick_irq(cached_mono);

    // Drive TCP timers at two frequencies:
    // - Fast timer (200ms): Data/FIN retransmission checks
    // - Slow timer (1s): TIME_WAIT cleanup
    //
    // This enables responsive retransmission (within 200ms of RTO expiry)
    // while avoiding excessive TIME_WAIT iteration overhead.

    let last_rto = LAST_TCP_TIMER_SWEEP.load(Ordering::Relaxed);
    let last_tw = LAST_TIME_WAIT_SWEEP.load(Ordering::Relaxed);

    let need_rto = current.saturating_sub(last_rto) >= TCP_TIMER_SWEEP_INTERVAL_MS;
    let need_tw = current.saturating_sub(last_tw) >= TIME_WAIT_SWEEP_INTERVAL_MS;

    // Check if deferred TCP timer work is pending from previous tick.
    let had_deferred = TCP_TIMER_DEFERRED.load(Ordering::Acquire);
    // Evaluate matured `sch_fq` TX deadlines independently of the coarser TCP
    // RTO/TIME_WAIT sweep cadence so FQ wakeups neither wait for a TCP sweep nor
    // trigger unnecessary full TCP socket-table scans on every tick.
    let fq_due = net::fq_tx_next_wakeup_ns().is_some_and(|wake_ns| wake_ns <= monotonic_ns());
    if fq_due {
        crate::softirq::raise_softirq_irqoff(crate::softirq::SoftirqVec::NetTx);
        crate::request_resched_from_irq();
    }

    // Early exit if no actual TCP timer sweep or deferred TCP timer work is due.
    if !tcp_timer_irq_should_defer(need_rto, need_tw, had_deferred) {
        return;
    }

    let mut run_rto = false;
    let mut run_tw = false;

    // Claim the RTO timer (CAS to avoid concurrent sweeps)
    if need_rto
        && LAST_TCP_TIMER_SWEEP
            .compare_exchange(last_rto, current, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        run_rto = true;
    }

    // Claim the TIME_WAIT timer
    if need_tw
        && LAST_TIME_WAIT_SWEEP
            .compare_exchange(last_tw, current, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        run_tw = true;
    }

    // Include deferred TIME_WAIT sweep
    if had_deferred && TCP_TIMER_DEFERRED_TW.load(Ordering::Relaxed) {
        run_tw = true;
    }

    // Never run TCP timers from timer IRQ context.
    //
    // run_tcp_timers() allocates heap memory (Vec, build_tcp_segment → Vec<u8>)
    // and transmits packets (transmit_tcp_segment → device spinlock + DMA alloc).
    // If the timer IRQ fires while the interrupted CPU holds the heap allocator
    // lock or the net device lock, the IRQ spins forever on the same lock
    // (single-CPU deadlock, no interrupt nesting possible).
    //
    // All TCP timer work (retransmit, FIN, keepalive, SYN sweep, cleanup) is
    // deferred to process context via drain_deferred_tcp_timers() which is called
    // from reschedule_if_needed() at every syscall return.
    if tcp_timer_irq_should_defer(run_rto, run_tw, had_deferred) {
        // Store timestamp and TW flag before setting the DEFERRED flag (Release)
        // so drain_deferred_tcp_timers() sees consistent values when it loads
        // DEFERRED with Acquire.
        TCP_TIMER_DEFERRED_TS.store(current, Ordering::Relaxed);
        if run_tw {
            TCP_TIMER_DEFERRED_TW.store(true, Ordering::Relaxed);
        }
        TCP_TIMER_DEFERRED_GEN
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |generation| {
                generation.checked_add(1)
            })
            .ok();
        TCP_TIMER_DEFERRED.store(true, Ordering::Release);
        crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_TCP_TIMERS);
        crate::request_resched_from_irq();
    }
}

/// Pure decision predicate for whether a timer IRQ tick must schedule deferred
/// TCP RTO/TIME_WAIT timer work (`TCP_TIMER_DEFERRED`). Paced `sch_fq` TX
/// deadlines are published independently via `SoftirqVec::NetTx` so FQ ticks
/// never trigger full TCP socket-table scans.
#[inline]
pub(crate) fn tcp_timer_irq_should_defer(
    need_rto: bool,
    need_tw: bool,
    had_deferred: bool,
) -> bool {
    need_rto || need_tw || had_deferred
}

/// Compute the maximum safe tickless `NO_HZ_IDLE` sleep duration (in nanoseconds)
/// for `cpu`, bounded by all pending timers, sleep deadlines, and housekeeping cadence.
///
/// Always returns at least `1_000_000` ns (1 ms). Called with local IRQs disabled
/// immediately before `sti; hlt` in `wait_kick::HaltSite::Idle`.
pub fn next_idle_wake_delta_ns(cpu: usize) -> u64 {
    const MIN_IDLE_NS: u64 = 1_000_000; // 1 ms
                                        // Keep BSP well under `TSC_MAX_INTERP_NS` (64 ms) so vDSO/TSC anchor never
                                        // goes stale and network RX / watchdogs remain responsive.
    const BSP_MAX_IDLE_NS: u64 = 32_000_000; // 32 ms
    const BSP_ACTIVE_MAX_IDLE_NS: u64 = 10_000_000; // 10 ms when vDSO/net active
    const AP_MAX_IDLE_NS: u64 = 100_000_000; // 100 ms (APs wake instantly on IPI)

    if cpu == 0 {
        // Mirror Linux's `tick_do_timer_cpu` invariant: BSP drives global
        // `TICK_COUNT` and global POSIX/timerfd deadlines, so BSP must stay on
        // 1 ms ticks whenever any AP is active or deferred timer work is queued.
        if PROCESS_TIMER_DEFERRED.load(Ordering::Acquire)
            || TCP_TIMER_DEFERRED.load(Ordering::Acquire)
            || net::fq_tx_resched_pending()
            || !crate::rcu::all_other_online_cpus_idle(0)
        {
            return MIN_IDLE_NS;
        }
    }

    let mut max_delta_ns = if cpu == 0 {
        if crate::vdso::is_initialized() || net::has_registered_devices_lockfree() {
            BSP_ACTIVE_MAX_IDLE_NS
        } else {
            BSP_MAX_IDLE_NS
        }
    } else {
        AP_MAX_IDLE_NS
    };

    let now_tick = get_ticks();
    let mut cached_now_ns: Option<u64> = None;
    let mut get_now_ns = || *cached_now_ns.get_or_insert_with(monotonic_ns);

    // When BSP sleeps ticklessly (all CPUs idle), scan sleep & cgroup throttle
    // deadlines across EVERY online CPU so `TICK_COUNT` advances in time for
    // remote AP sleepers and throttled tasks. APs scan their own trackers.
    let mut scan_mask = if cpu == 0 {
        let online = cpu_local::online_cpu_mask();
        if online == 0 {
            1u64
        } else {
            online
        }
    } else if cpu < 64 {
        1u64 << cpu
    } else {
        0
    };

    while scan_mask != 0 {
        let c = scan_mask.trailing_zeros() as usize;
        scan_mask &= scan_mask - 1;

        if let Some(wake_tick) = crate::process::earliest_sleep_wake_tick(c) {
            if wake_tick == 0 || wake_tick <= now_tick {
                return MIN_IDLE_NS;
            }
            let delta_ns = wake_tick.saturating_sub(now_tick).saturating_mul(1_000_000);
            max_delta_ns = max_delta_ns.min(delta_ns);
        }

        if let Some(throttle_until_ns) = crate::cgroup::earliest_throttle_expiry_ns(c) {
            // `throttle_until_ns` is compared against `get_ticks() * 1_000_000`
            // on timer ticks as well as monotonic_ns; bound by the tighter of both.
            let tick_ns = now_tick.saturating_mul(1_000_000);
            let ref_ns = get_now_ns().min(tick_ns);
            if throttle_until_ns == 0 || throttle_until_ns <= ref_ns {
                return MIN_IDLE_NS;
            }
            max_delta_ns = max_delta_ns.min(throttle_until_ns.saturating_sub(ref_ns));
        }

        if let Some(dl_replenish_ns) = crate::process::earliest_dl_replenish_ns(c) {
            let tick_ns = now_tick.saturating_mul(1_000_000);
            if dl_replenish_ns == 0 || dl_replenish_ns <= tick_ns {
                return MIN_IDLE_NS;
            }
            max_delta_ns = max_delta_ns.min(dl_replenish_ns.saturating_sub(tick_ns));
        }

        if let Some(rt_until_ns) = crate::sched_policy::rt_bandwidth_throttled_until_ns(c) {
            let now_ns = get_now_ns();
            if rt_until_ns <= now_ns {
                return MIN_IDLE_NS;
            }
            max_delta_ns = max_delta_ns.min(rt_until_ns.saturating_sub(now_ns));
        }

        let hr_expiry_ns = crate::hrtimer::next_expiry_ns(c);
        if hr_expiry_ns != u64::MAX {
            let now_ns = get_now_ns();
            if hr_expiry_ns <= now_ns {
                return MIN_IDLE_NS;
            }
            max_delta_ns = max_delta_ns.min(hr_expiry_ns.saturating_sub(now_ns));
        }
    }

    // Check global POSIX / `ITIMER_REAL`, `timerfd`, and `sch_fq` paced TX deadlines (serviced on BSP).
    if cpu == 0 {
        let next_proc = NEXT_TIMER_EXPIRY_NS.load(Ordering::Acquire);
        let next_tfd = crate::event_fd::next_timerfd_expiry_ns();
        let next_fq = net::fq_tx_next_wakeup_ns().unwrap_or(u64::MAX);
        let earliest_ns = next_proc.min(next_tfd).min(next_fq);
        if earliest_ns != u64::MAX {
            let now_ns = get_now_ns();
            if earliest_ns <= now_ns {
                return MIN_IDLE_NS;
            }
            max_delta_ns = max_delta_ns.min(earliest_ns.saturating_sub(now_ns));
        }
    }

    max_delta_ns.max(MIN_IDLE_NS)
}

/// 获取当前时钟计数（自启动以来的时钟周期数）
#[inline]
pub fn get_ticks() -> u64 {
    TICK_COUNT.load(Ordering::SeqCst)
}

/// 获取当前时间戳（毫秒）
///
/// BSP PIT channel 0 is programmed for a nominal 1000 Hz; AP ticks do not
/// advance this counter. This is serviced-tick time, not an independent wall
/// clock: long IRQ-disabled intervals can coalesce hardware ticks.
#[inline]
pub fn current_timestamp_ms() -> u64 {
    get_ticks()
}

/// 读取 CPU 的时间戳计数器 (TSC)
#[inline]
pub fn read_tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let low: u32;
        let high: u32;
        core::arch::asm!(
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nostack, nomem)
        );
        ((high as u64) << 32) | (low as u64)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Read the CPU timestamp counter with an `lfence` serialization barrier so
/// `rdtsc` cannot execute speculatively ahead of prior seqlock loads.
#[inline]
pub fn read_tsc_ordered() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let low: u32;
        let high: u32;
        core::arch::asm!(
            "lfence",
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nostack, nomem, preserves_flags)
        );
        ((high as u64) << 32) | (low as u64)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// 获取自启动以来的 TSC 差值
pub fn tsc_since_boot() -> u64 {
    let current = read_tsc();
    let boot = BOOT_TSC.load(Ordering::SeqCst);
    current.saturating_sub(boot)
}

/// Drain deferred TCP timer work in safe (non-IRQ) context.
///
/// Called from syscall return path to ensure timer work is not starved when
/// IRQ-time processing was incomplete due to lock contention or exceeded
/// socket budget.
///
/// This provides a safety net: even if IRQ-time timer processing is repeatedly
/// blocked, the work will eventually complete when a process makes a syscall.
pub fn drain_deferred_tcp_timers() {
    if net::fq_tx_next_wakeup_ns().is_some_and(|wake_ns| wake_ns <= monotonic_ns()) {
        let _ = net::drain_paced_tx_queue(monotonic_ns(), 32);
    }
    // Fast path: nothing deferred
    if !TCP_TIMER_DEFERRED.load(Ordering::Acquire) {
        return;
    }

    // Get deferred parameters
    let ts = TCP_TIMER_DEFERRED_TS.load(Ordering::Relaxed);
    let sweep_tw = TCP_TIMER_DEFERRED_TW.load(Ordering::Relaxed);
    let generation = TCP_TIMER_DEFERRED_GEN.load(Ordering::Acquire);
    let current = if ts == 0 { current_timestamp_ms() } else { ts };

    // Drive fragment reassembly cleanup from the slow TCP timer sweep.
    // cleanup_expired_fragments() is never called from the timer IRQ infrastructure
    // (handle_timer_tick in stack.rs is not wired to kernel/kernel_core/time.rs).
    // Without periodic cleanup, expired fragment queues persist indefinitely,
    // pinning up to 64 MB (GLOBAL_MAX_FRAG_BYTES) and disabling reassembly.
    if sweep_tw {
        let _ = net::handle_timer_tick(current);
    }

    // Use blocking variant which will wait for locks
    let completed = net::socket_table().run_tcp_timers_blocking(current, sweep_tw);

    if completed {
        // Claim the flag only after taking a generation snapshot, then verify
        // the generation again after the claim.  A timer IRQ can publish a
        // newer generation between the first load and the flag CAS; without
        // this second check that publication could be cleared accidentally.
        let before = TCP_TIMER_DEFERRED_GEN.load(Ordering::Acquire);
        if before == generation
            && TCP_TIMER_DEFERRED
                .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let after = TCP_TIMER_DEFERRED_GEN.load(Ordering::Acquire);
            if after == before {
                // No publisher raced the claim.  Leave the timestamp/TW
                // metadata untouched: a publisher may begin its metadata
                // stores immediately after this check, and clearing either
                // field here would overwrite that newer publication.  The
                // fields are consumed only while DEFERRED is true and are
                // refreshed by every producer before it sets that flag.
            } else {
                // A publisher raced after the claim.  Keep the work visible;
                // the publisher may still be between its metadata stores and
                // the Release flag store, so re-arming here is required.
                TCP_TIMER_DEFERRED.store(true, Ordering::Release);
                crate::scheduler_hook::notify_deferred_work(
                    crate::scheduler_hook::DEFERRED_BIT_TCP_TIMERS,
                );
            }
        }
    }
    // If still incomplete, leave deferred flag set for next opportunity
}

/// RX-INGRESS: bring-up process-context RX drain, sibling of
/// `drain_deferred_tcp_timers` at the same deferred-work drain site.
///
/// Unconditional per-pass call is safe: all rate limiting lives in the net
/// crate (`rx_ingress_poll_throttled` — quiesce flag, ~10ms window claimed by
/// CAS, non-reentrant guard), and the drain site's `process_deferred_work_ready`
/// gate guarantees `kernel_core::init` (which registers the netns device hooks)
/// completed before the first call, satisfying the RX-WIRING start-gate the
/// poll asserts. Uses the same process-context clock as the TCP drain.
/// Bounded NAPI RX ingress poll invoked by `SoftirqVec::NetRx`.
pub fn poll_net_rx_only() -> usize {
    net::rx_ingress_poll_throttled(current_timestamp_ms())
}

/// Bounded paced `sch_fq` TX drain invoked by `SoftirqVec::NetTx`.
pub fn drain_net_tx_paced() -> usize {
    if net::fq_tx_next_wakeup_ns().is_some_and(|wake_ns| wake_ns <= monotonic_ns()) {
        net::drain_paced_tx_queue(monotonic_ns(), 32)
    } else {
        0
    }
}

pub fn poll_net_rx_ingress() {
    let _ = poll_net_rx_only();
    let _ = drain_net_tx_paced();
}

// ============================================================================
// Bounded Process Interval Timers (`ITIMER_REAL`/`alarm`) & POSIX Timers
// ============================================================================
//
// Stored out-of-line in a global lock-protected registry keyed by `tgid` so
// `Process` and `ThreadGroup` incur ZERO per-PCB memory overhead. IRQ context
// never acquires `TIMER_REGISTRY`; it only reads `NEXT_TIMER_EXPIRY_NS` and
// sets `PROCESS_TIMER_DEFERRED` for process-context delivery.

/// Maximum number of active POSIX `timer_create` timers per process (thread group).
pub const MAX_POSIX_TIMERS_PER_PROCESS: usize = 256;
/// Global safety cap on POSIX `timer_create` timers across all processes.
const MAX_GLOBAL_POSIX_TIMERS: usize = 4096;
/// Global POSIX timer slots reserved exclusively for initial-`user_ns` host root.
const POSIX_TIMER_ROOT_RESERVE: usize = 256;
/// Per-unprivileged-host-UID POSIX timer cap (1/4 share, further bounded by `RLIMIT_SIGPENDING`).
const MAX_POSIX_TIMERS_PER_UID: usize = MAX_GLOBAL_POSIX_TIMERS / 4;
/// Global safety cap on `ITIMER_REAL` entries to prevent unbounded kernel heap growth.
const MAX_GLOBAL_ITIMERS: usize = 4096;
/// Global `ITIMER_REAL` slots reserved exclusively for initial-`user_ns` host root.
const ITIMER_ROOT_RESERVE: usize = 256;
/// Per-unprivileged-host-UID `ITIMER_REAL` cap (1/4 share).
const MAX_ITIMERS_PER_UID: usize = MAX_GLOBAL_ITIMERS / 4;
/// Maximum expired timers dispatched per single deferred-drain pass (stack-allocated).
const TIMER_DRAIN_BATCH: usize = 16;
/// Sentinel `heap_idx` for a disarmed timer not present in an expiry min-heap.
const HEAP_IDX_NONE: usize = usize::MAX;

/// Shared S7 per-UID / global ledgers for POSIX timers and `ITIMER_REAL` (#450 `kc-syscall-core-6`).
static POSIX_TIMER_LEDGER: mm::ResourceLedger =
    mm::ResourceLedger::new(mm::ResourceClass::PosixTimer, mm::HeapClass::CoreProcess);
static REAL_ITIMER_LEDGER: mm::ResourceLedger =
    mm::ResourceLedger::new(mm::ResourceClass::RealItimer, mm::HeapClass::CoreProcess);

const REAL_ITIMER_QUOTA_POLICY: mm::QuotaPolicy = mm::QuotaPolicy::global_with_root_reserve(
    MAX_GLOBAL_ITIMERS as u64,
    ITIMER_ROOT_RESERVE as u64,
    MAX_ITIMERS_PER_UID as u64,
);

#[inline]
fn posix_timer_quota_policy(rlimit_sigpending: u64) -> mm::QuotaPolicy {
    let per_uid_cap = rlimit_sigpending.min(MAX_POSIX_TIMERS_PER_UID as u64);
    mm::QuotaPolicy::global_with_root_reserve(
        MAX_GLOBAL_POSIX_TIMERS as u64,
        POSIX_TIMER_ROOT_RESERVE as u64,
        per_uid_cap,
    )
}

#[inline]
fn map_posix_timer_ledger_err(err: mm::LedgerError) -> crate::syscall::SyscallError {
    match err {
        mm::LedgerError::OutOfMemory => crate::syscall::SyscallError::ENOMEM,
        _ => crate::syscall::SyscallError::EAGAIN,
    }
}

#[inline]
fn map_itimer_ledger_err(_err: mm::LedgerError) -> crate::syscall::SyscallError {
    crate::syscall::SyscallError::ENOMEM
}

/// Resolve the S7 charging principal (real host UID) and soft `RLIMIT_SIGPENDING`
/// for `tgid` strictly BEFORE acquiring `TIMER_REGISTRY`.
fn resolve_timer_owner_and_rlimit(tgid: crate::process::ProcessId) -> (mm::ResourcePrincipal, u64) {
    if let Some(proc_arc) = crate::process::get_process(tgid) {
        let principal = crate::resource_owner::resolve_real_host_principal(&proc_arc);
        let rlim_sigpending = proc_arc
            .lock()
            .effective_rlimit(crate::process::RLIMIT_SIGPENDING)
            .rlim_cur;
        (principal, rlim_sigpending)
    } else {
        (
            crate::resource_owner::current_real_host_principal(),
            MAX_POSIX_TIMERS_PER_UID as u64,
        )
    }
}

/// How a POSIX timer notifies its owning process/thread on expiry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosixTimerNotify {
    /// `SIGEV_NONE`: record expiry/overrun without sending a signal.
    None,
    /// `SIGEV_SIGNAL`: process-directed signal to `tgid`.
    Signal {
        sig: crate::signal::Signal,
        sival: u64,
    },
    /// `SIGEV_THREAD_ID`: thread-directed signal to specific `tid` in `tgid`.
    ThreadSignal {
        tid: crate::process::ProcessId,
        tid_generation: u64,
        sig: crate::signal::Signal,
        sival: u64,
    },
}

/// Clock base recorded for a POSIX timer (`timer_create`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimerClock {
    Realtime,
    Monotonic,
    Boottime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExpiryHeapNode {
    expiry_ns: u64,
    /// Monotonic arm/re-arm sequence for FIFO tie-breaking on equal deadlines.
    seq: u64,
    /// Index of the owning entry inside `TimerRegistry::itimers` or `posix`.
    entry_idx: usize,
}

impl ExpiryHeapNode {
    #[inline]
    const fn comes_before(self, other: Self) -> bool {
        self.expiry_ns < other.expiry_ns
            || (self.expiry_ns == other.expiry_ns && self.seq < other.seq)
    }
}

struct RealITimerEntry {
    tgid: crate::process::ProcessId,
    group_id: u64,
    /// Armed monotonic deadline in ns (`None` when disarmed).
    expiry_ns: Option<u64>,
    /// Periodic reload interval in ns (`0` for one-shot).
    interval_ns: u64,
    /// Index in `TimerRegistry::real_heap` (`HEAP_IDX_NONE` when disarmed).
    heap_idx: usize,
    /// S7 per-UID / global `ITIMER_REAL` quota reservation (`None` in standalone unit fixtures).
    _quota: Option<mm::LedgerGuard<'static>>,
}

struct PosixTimerEntry {
    tgid: crate::process::ProcessId,
    group_id: u64,
    mm_exec_gen: Option<u64>,
    timer_id: i32,
    clock: TimerClock,
    notify: PosixTimerNotify,
    /// Armed monotonic deadline in ns (`None` when disarmed).
    expiry_ns: Option<u64>,
    /// Periodic reload interval in ns (`0` for one-shot).
    interval_ns: u64,
    /// Overrun count from the most recent expiration (or accumulated dropped
    /// expirations when `RLIMIT_SIGPENDING` blocks delivery).
    overrun: i32,
    /// Accumulated undelivered expirations carried forward across `QueueFull`
    /// rejections until a signal is successfully queued or the timer is rearmed.
    pending_overrun: i32,
    /// Monotonic generation bumped on every `timer_settime` so a stale
    /// `QueueFull` callback never corrupts a rearmed timer's overrun count.
    rearm_gen: u32,
    /// Index in `TimerRegistry::posix_heap` (`HEAP_IDX_NONE` when disarmed).
    heap_idx: usize,
    /// S7 per-UID / global POSIX timer quota reservation (`None` in standalone unit fixtures).
    _quota: Option<mm::LedgerGuard<'static>>,
}

#[derive(Debug, Clone, Copy)]
enum TimerFireEvent {
    Process {
        tgid: crate::process::ProcessId,
        group_id: u64,
        mm_exec_gen: Option<u64>,
        rearm_gen: u32,
        sig: crate::signal::Signal,
        info: crate::signal::SigInfo,
    },
    Thread {
        tid: crate::process::ProcessId,
        group_id: u64,
        tid_generation: u64,
        mm_exec_gen: Option<u64>,
        rearm_gen: u32,
        sig: crate::signal::Signal,
        info: crate::signal::SigInfo,
    },
}

struct TimerRegistry {
    itimers: mm::AdmittedVec<RealITimerEntry>,
    posix: mm::AdmittedVec<PosixTimerEntry>,
    /// O(log N) lookup from `tgid` to index in `itimers`.
    real_by_tgid: mm::AdmittedMap<crate::process::ProcessId, usize>,
    /// O(log N) lookup from `(tgid, timer_id)` to index in `posix`.
    posix_by_key: mm::AdmittedMap<(crate::process::ProcessId, i32), usize>,
    /// Indexed binary min-heap of armed `ITIMER_REAL` deadlines (O(1) peek, O(log N) update).
    real_heap: mm::AdmittedVec<ExpiryHeapNode>,
    /// Indexed binary min-heap of armed POSIX timer deadlines (O(1) peek, O(log N) update).
    posix_heap: mm::AdmittedVec<ExpiryHeapNode>,
    next_timer_id: i32,
    next_heap_seq: u64,
}

impl TimerRegistry {
    const fn new() -> Self {
        Self {
            itimers: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            posix: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            real_by_tgid: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            posix_by_key: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            real_heap: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            posix_heap: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
            next_timer_id: 1,
            next_heap_seq: 1,
        }
    }

    #[inline]
    fn alloc_heap_seq(&mut self) -> u64 {
        let seq = self.next_heap_seq;
        self.next_heap_seq = self.next_heap_seq.wrapping_add(1).max(1);
        seq
    }

    fn real_heap_swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let heap = self.real_heap.as_mut_slice();
        heap.swap(a, b);
        let idx_a = heap[a].entry_idx;
        let idx_b = heap[b].entry_idx;
        self.itimers.as_mut_slice()[idx_a].heap_idx = a;
        self.itimers.as_mut_slice()[idx_b].heap_idx = b;
    }

    fn real_heap_sift_up(&mut self, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let heap = self.real_heap.as_slice();
            if heap[pos].comes_before(heap[parent]) {
                self.real_heap_swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn real_heap_sift_down(&mut self, mut pos: usize) {
        let len = self.real_heap.len();
        loop {
            let left = pos * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let heap = self.real_heap.as_slice();
            let smallest = if right < len && heap[right].comes_before(heap[left]) {
                right
            } else {
                left
            };
            if heap[smallest].comes_before(heap[pos]) {
                self.real_heap_swap(pos, smallest);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    fn real_heap_remove_at(&mut self, hpos: usize) {
        let last = self.real_heap.len() - 1;
        let removed_entry = self.real_heap.as_slice()[hpos].entry_idx;
        self.itimers.as_mut_slice()[removed_entry].heap_idx = HEAP_IDX_NONE;
        if hpos == last {
            let _ = self.real_heap.pop();
            return;
        }
        self.real_heap.as_mut_slice().swap(hpos, last);
        let _ = self.real_heap.pop();
        let moved_entry = self.real_heap.as_slice()[hpos].entry_idx;
        self.itimers.as_mut_slice()[moved_entry].heap_idx = hpos;
        if hpos > 0 {
            let parent = (hpos - 1) / 2;
            let heap = self.real_heap.as_slice();
            if heap[hpos].comes_before(heap[parent]) {
                self.real_heap_sift_up(hpos);
                return;
            }
        }
        self.real_heap_sift_down(hpos);
    }

    fn real_set_expiry(
        &mut self,
        entry_idx: usize,
        new_expiry: Option<u64>,
    ) -> Result<(), crate::syscall::SyscallError> {
        let cur_hpos = self.itimers.as_slice()[entry_idx].heap_idx;
        match (cur_hpos != HEAP_IDX_NONE, new_expiry) {
            (false, None) => {
                self.itimers.as_mut_slice()[entry_idx].expiry_ns = None;
            }
            (true, None) => {
                self.itimers.as_mut_slice()[entry_idx].expiry_ns = None;
                self.real_heap_remove_at(cur_hpos);
            }
            (true, Some(exp)) => {
                let seq = self.alloc_heap_seq();
                self.itimers.as_mut_slice()[entry_idx].expiry_ns = Some(exp);
                let old_node = self.real_heap.as_slice()[cur_hpos];
                let new_node = ExpiryHeapNode {
                    expiry_ns: exp,
                    seq,
                    entry_idx,
                };
                self.real_heap.as_mut_slice()[cur_hpos] = new_node;
                if new_node.comes_before(old_node) {
                    self.real_heap_sift_up(cur_hpos);
                } else {
                    self.real_heap_sift_down(cur_hpos);
                }
            }
            (false, Some(exp)) => {
                self.real_heap
                    .try_reserve(1)
                    .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
                let seq = self.alloc_heap_seq();
                let hpos = self.real_heap.len();
                let _ = self.real_heap.push_reserved(ExpiryHeapNode {
                    expiry_ns: exp,
                    seq,
                    entry_idx,
                });
                let e = &mut self.itimers.as_mut_slice()[entry_idx];
                e.expiry_ns = Some(exp);
                e.heap_idx = hpos;
                self.real_heap_sift_up(hpos);
            }
        }
        Ok(())
    }

    fn posix_heap_swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let heap = self.posix_heap.as_mut_slice();
        heap.swap(a, b);
        let idx_a = heap[a].entry_idx;
        let idx_b = heap[b].entry_idx;
        self.posix.as_mut_slice()[idx_a].heap_idx = a;
        self.posix.as_mut_slice()[idx_b].heap_idx = b;
    }

    fn posix_heap_sift_up(&mut self, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let heap = self.posix_heap.as_slice();
            if heap[pos].comes_before(heap[parent]) {
                self.posix_heap_swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn posix_heap_sift_down(&mut self, mut pos: usize) {
        let len = self.posix_heap.len();
        loop {
            let left = pos * 2 + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let heap = self.posix_heap.as_slice();
            let smallest = if right < len && heap[right].comes_before(heap[left]) {
                right
            } else {
                left
            };
            if heap[smallest].comes_before(heap[pos]) {
                self.posix_heap_swap(pos, smallest);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    fn posix_heap_remove_at(&mut self, hpos: usize) {
        let last = self.posix_heap.len() - 1;
        let removed_entry = self.posix_heap.as_slice()[hpos].entry_idx;
        self.posix.as_mut_slice()[removed_entry].heap_idx = HEAP_IDX_NONE;
        if hpos == last {
            let _ = self.posix_heap.pop();
            return;
        }
        self.posix_heap.as_mut_slice().swap(hpos, last);
        let _ = self.posix_heap.pop();
        let moved_entry = self.posix_heap.as_slice()[hpos].entry_idx;
        self.posix.as_mut_slice()[moved_entry].heap_idx = hpos;
        if hpos > 0 {
            let parent = (hpos - 1) / 2;
            let heap = self.posix_heap.as_slice();
            if heap[hpos].comes_before(heap[parent]) {
                self.posix_heap_sift_up(hpos);
                return;
            }
        }
        self.posix_heap_sift_down(hpos);
    }

    fn posix_set_expiry(
        &mut self,
        entry_idx: usize,
        new_expiry: Option<u64>,
    ) -> Result<(), crate::syscall::SyscallError> {
        let cur_hpos = self.posix.as_slice()[entry_idx].heap_idx;
        match (cur_hpos != HEAP_IDX_NONE, new_expiry) {
            (false, None) => {
                self.posix.as_mut_slice()[entry_idx].expiry_ns = None;
            }
            (true, None) => {
                self.posix.as_mut_slice()[entry_idx].expiry_ns = None;
                self.posix_heap_remove_at(cur_hpos);
            }
            (true, Some(exp)) => {
                let seq = self.alloc_heap_seq();
                self.posix.as_mut_slice()[entry_idx].expiry_ns = Some(exp);
                let old_node = self.posix_heap.as_slice()[cur_hpos];
                let new_node = ExpiryHeapNode {
                    expiry_ns: exp,
                    seq,
                    entry_idx,
                };
                self.posix_heap.as_mut_slice()[cur_hpos] = new_node;
                if new_node.comes_before(old_node) {
                    self.posix_heap_sift_up(cur_hpos);
                } else {
                    self.posix_heap_sift_down(cur_hpos);
                }
            }
            (false, Some(exp)) => {
                self.posix_heap
                    .try_reserve(1)
                    .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
                let seq = self.alloc_heap_seq();
                let hpos = self.posix_heap.len();
                let _ = self.posix_heap.push_reserved(ExpiryHeapNode {
                    expiry_ns: exp,
                    seq,
                    entry_idx,
                });
                let e = &mut self.posix.as_mut_slice()[entry_idx];
                e.expiry_ns = Some(exp);
                e.heap_idx = hpos;
                self.posix_heap_sift_up(hpos);
            }
        }
        Ok(())
    }

    fn insert_real_entry(
        &mut self,
        mut entry: RealITimerEntry,
    ) -> Result<usize, crate::syscall::SyscallError> {
        let initial_exp = entry.expiry_ns;
        entry.expiry_ns = None;
        entry.heap_idx = HEAP_IDX_NONE;
        self.itimers
            .try_reserve(1)
            .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
        self.real_by_tgid
            .ensure_capacity_for(1)
            .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
        if initial_exp.is_some() {
            self.real_heap
                .try_reserve(1)
                .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
        }
        let idx = self.itimers.len();
        let tgid = entry.tgid;
        let _ = self.itimers.push_reserved(entry);
        let _ = self.real_by_tgid.try_insert(tgid, idx);
        if let Some(exp) = initial_exp {
            let _ = self.real_set_expiry(idx, Some(exp));
        }
        Ok(idx)
    }

    fn insert_posix_entry(
        &mut self,
        mut entry: PosixTimerEntry,
    ) -> Result<usize, crate::syscall::SyscallError> {
        let initial_exp = entry.expiry_ns;
        entry.expiry_ns = None;
        entry.heap_idx = HEAP_IDX_NONE;
        self.posix
            .try_reserve(1)
            .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
        self.posix_by_key
            .ensure_capacity_for(1)
            .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
        if initial_exp.is_some() {
            self.posix_heap
                .try_reserve(1)
                .map_err(|_| crate::syscall::SyscallError::ENOMEM)?;
        }
        let idx = self.posix.len();
        let key = (entry.tgid, entry.timer_id);
        let _ = self.posix.push_reserved(entry);
        let _ = self.posix_by_key.try_insert(key, idx);
        if let Some(exp) = initial_exp {
            let _ = self.posix_set_expiry(idx, Some(exp));
        }
        Ok(idx)
    }

    fn remove_real(&mut self, index: usize) {
        let hpos = self.itimers.as_slice()[index].heap_idx;
        if hpos != HEAP_IDX_NONE {
            self.real_heap_remove_at(hpos);
        }
        let removed_tgid = self.itimers.as_slice()[index].tgid;
        let _ = self.real_by_tgid.remove(&removed_tgid);
        let last = self.itimers.len() - 1;
        if index != last {
            self.itimers.as_mut_slice().swap(index, last);
            let moved_tgid = self.itimers.as_slice()[index].tgid;
            let moved_hpos = self.itimers.as_slice()[index].heap_idx;
            if let Some(slot) = self.real_by_tgid.get_mut(&moved_tgid) {
                *slot = index;
            }
            if moved_hpos != HEAP_IDX_NONE {
                self.real_heap.as_mut_slice()[moved_hpos].entry_idx = index;
            }
        }
        let _ = self.itimers.pop();
    }

    fn remove_posix_at(&mut self, index: usize) {
        let hpos = self.posix.as_slice()[index].heap_idx;
        if hpos != HEAP_IDX_NONE {
            self.posix_heap_remove_at(hpos);
        }
        let removed_key = (
            self.posix.as_slice()[index].tgid,
            self.posix.as_slice()[index].timer_id,
        );
        let _ = self.posix_by_key.remove(&removed_key);
        let last = self.posix.len() - 1;
        if index != last {
            self.posix.as_mut_slice().swap(index, last);
            let moved_key = (
                self.posix.as_slice()[index].tgid,
                self.posix.as_slice()[index].timer_id,
            );
            let moved_hpos = self.posix.as_slice()[index].heap_idx;
            if let Some(slot) = self.posix_by_key.get_mut(&moved_key) {
                *slot = index;
            }
            if moved_hpos != HEAP_IDX_NONE {
                self.posix_heap.as_mut_slice()[moved_hpos].entry_idx = index;
            }
        }
        let _ = self.posix.pop();
    }

    fn remove_posix_group(&mut self, tgid: crate::process::ProcessId) {
        // Bounded per-process count (`<= MAX_POSIX_TIMERS_PER_PROCESS = 256`):
        // drain matching keys via O(log N + K) ordered range lookup instead of
        // scanning all global POSIX timers.
        let mut batch_ids = [0i32; 32];
        loop {
            let mut n = 0usize;
            for (&(_, timer_id), _) in self.posix_by_key.range((tgid, i32::MIN)..=(tgid, i32::MAX))
            {
                batch_ids[n] = timer_id;
                n += 1;
                if n == batch_ids.len() {
                    break;
                }
            }
            if n == 0 {
                break;
            }
            for &timer_id in &batch_ids[..n] {
                if let Some(&idx) = self.posix_by_key.get(&(tgid, timer_id)) {
                    self.remove_posix_at(idx);
                }
            }
        }
    }

    /// O(1) earliest deadline across both expiry min-heaps (#450 `kc-syscall-core-6`).
    #[inline]
    fn recompute_next_expiry(&self) -> u64 {
        let min_real = self
            .real_heap
            .as_slice()
            .first()
            .map_or(u64::MAX, |n| n.expiry_ns);
        let min_posix = self
            .posix_heap
            .as_slice()
            .first()
            .map_or(u64::MAX, |n| n.expiry_ns);
        min_real.min(min_posix)
    }

    fn publish_next_expiry(&self) {
        ACTIVE_TIMERS.store(self.itimers.len() + self.posix.len(), Ordering::Release);
        let min_ns = self.recompute_next_expiry();
        NEXT_TIMER_EXPIRY_NS.store(min_ns, Ordering::Release);
        if min_ns != u64::MAX && monotonic_ns() >= min_ns {
            PROCESS_TIMER_DEFERRED.store(true, Ordering::Release);
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_PROCESS_TIMERS,
            );
        }
    }
}

static ACTIVE_TIMERS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static TIMER_REGISTRY: Mutex<TimerRegistry> = Mutex::new(TimerRegistry::new());

/// Compute `(interval_ns, remaining_ns)` for a timer at monotonic time `now_ns`.
#[inline]
fn remaining_pair(expiry_ns: Option<u64>, interval_ns: u64, now_ns: u64) -> (u64, u64) {
    match expiry_ns {
        Some(exp) => (interval_ns, exp.saturating_sub(now_ns).max(1)),
        None => (interval_ns, 0),
    }
}

/// Convert a `(value_ns, interval_ns, abstime, clock)` request into an armed
/// monotonic deadline (`None` when `value_ns == 0`).
#[inline]
pub(crate) fn compute_timer_deadline_ns(
    value_ns: u64,
    abstime: bool,
    clock: TimerClock,
    now_mono_ns: u64,
    wall_offset_ns: u64,
) -> Option<u64> {
    if value_ns == 0 {
        return None;
    }
    if abstime {
        let target_mono = match clock {
            TimerClock::Realtime => value_ns.saturating_sub(wall_offset_ns),
            TimerClock::Monotonic | TimerClock::Boottime => value_ns,
        };
        Some(target_mono)
    } else {
        Some(now_mono_ns.saturating_add(value_ns))
    }
}

/// Read the current `ITIMER_REAL` `(interval_ns, remaining_ns)` for `tgid`.
pub(crate) fn get_real_itimer(tgid: crate::process::ProcessId) -> (u64, u64) {
    if ACTIVE_TIMERS.load(Ordering::Acquire) == 0 {
        return (0, 0);
    }
    let now = monotonic_ns();
    let reg = TIMER_REGISTRY.lock();
    match reg.real_by_tgid.get(&tgid).copied() {
        Some(idx) => {
            let e = &reg.itimers.as_slice()[idx];
            remaining_pair(e.expiry_ns, e.interval_ns, now)
        }
        None => (0, 0),
    }
}

/// Set `ITIMER_REAL` for `tgid` to `(interval_ns, value_ns)` (`value_ns == 0` disarms).
/// Returns the previous `(interval_ns, remaining_ns)`.
pub(crate) fn set_real_itimer(
    tgid: crate::process::ProcessId,
    interval_ns: u64,
    value_ns: u64,
) -> Result<(u64, u64), crate::syscall::SyscallError> {
    set_real_itimer_with_group(tgid, None, interval_ns, value_ns)
}

/// Fast-path `ITIMER_REAL` setter accepting an optional pre-captured `group_id`
/// (from `FastLeafSlot::thread_group_ptr()`) and bypassing both identity lookup
/// and `TIMER_REGISTRY` when disarming with no active timers.
pub(crate) fn set_real_itimer_with_group(
    tgid: crate::process::ProcessId,
    group_id_opt: Option<u64>,
    interval_ns: u64,
    value_ns: u64,
) -> Result<(u64, u64), crate::syscall::SyscallError> {
    if value_ns == 0 && ACTIVE_TIMERS.load(Ordering::Acquire) == 0 {
        return Ok((0, 0));
    }
    let now = monotonic_ns();
    // Resolve thread-group identity and S7 charging principal BEFORE acquiring
    // `TIMER_REGISTRY` (never acquire PCB or credential locks under `TIMER_REGISTRY`).
    let (group_id, owner_principal) = if value_ns == 0 {
        (0, None)
    } else {
        let gid =
            group_id_opt.unwrap_or_else(|| crate::process::process_group_id(tgid).unwrap_or(0));
        let (principal, _) = resolve_timer_owner_and_rlimit(tgid);
        (gid, Some(principal))
    };
    let new_expiry = if value_ns == 0 {
        None
    } else {
        Some(now.saturating_add(value_ns))
    };
    let mut reg = TIMER_REGISTRY.lock();
    let prev = if let Some(pos) = reg.real_by_tgid.get(&tgid).copied() {
        let old = remaining_pair(
            reg.itimers.as_slice()[pos].expiry_ns,
            reg.itimers.as_slice()[pos].interval_ns,
            now,
        );
        if new_expiry.is_none() {
            reg.remove_real(pos);
        } else {
            {
                let entry = &mut reg.itimers.as_mut_slice()[pos];
                entry.group_id = group_id;
                entry.interval_ns = interval_ns;
            }
            reg.real_set_expiry(pos, new_expiry)?;
        }
        old
    } else {
        if let Some(exp) = new_expiry {
            if reg.itimers.len() >= MAX_GLOBAL_ITIMERS {
                return Err(crate::syscall::SyscallError::ENOMEM);
            }
            let principal =
                owner_principal.unwrap_or_else(crate::resource_owner::current_real_host_principal);
            let quota = REAL_ITIMER_LEDGER
                .try_reserve(principal, 1, REAL_ITIMER_QUOTA_POLICY)
                .map_err(map_itimer_ledger_err)?;
            reg.insert_real_entry(RealITimerEntry {
                tgid,
                group_id,
                expiry_ns: Some(exp),
                interval_ns,
                heap_idx: HEAP_IDX_NONE,
                _quota: Some(quota),
            })?;
        }
        (0, 0)
    };
    reg.publish_next_expiry();
    Ok(prev)
}

/// Create a POSIX per-process timer owned by `tgid` and return its `timer_id`.
pub(crate) fn create_posix_timer(
    tgid: crate::process::ProcessId,
    clock: TimerClock,
    notify_opt: Option<PosixTimerNotify>,
) -> Result<i32, crate::syscall::SyscallError> {
    // Snapshot non-reusable identity BEFORE acquiring TIMER_REGISTRY.
    let (group_id, mm_exec_gen) = crate::process::process_signal_identity(tgid)
        .map(|id| (id.group_id, Some(id.mm_exec_gen)))
        .unwrap_or((0, None));
    create_posix_timer_with_identity(tgid, group_id, mm_exec_gen, clock, notify_opt)
}

/// Create a POSIX per-process timer with pre-captured `(group_id, mm_exec_gen)`
/// to avoid a redundant `PROCESS_TABLE` + PCB lock roundtrip in `sys_timer_create`.
pub(crate) fn create_posix_timer_with_identity(
    tgid: crate::process::ProcessId,
    group_id: u64,
    mm_exec_gen: Option<u64>,
    clock: TimerClock,
    notify_opt: Option<PosixTimerNotify>,
) -> Result<i32, crate::syscall::SyscallError> {
    // Snapshot owner principal and `RLIMIT_SIGPENDING` strictly BEFORE `TIMER_REGISTRY`.
    let (principal, rlim_sigpending) = resolve_timer_owner_and_rlimit(tgid);
    let policy = posix_timer_quota_policy(rlim_sigpending);

    let mut reg = TIMER_REGISTRY.lock();
    let owned = reg
        .posix_by_key
        .range((tgid, i32::MIN)..=(tgid, i32::MAX))
        .count();
    if owned >= MAX_POSIX_TIMERS_PER_PROCESS || reg.posix.len() >= MAX_GLOBAL_POSIX_TIMERS {
        return Err(crate::syscall::SyscallError::EAGAIN);
    }
    let quota = POSIX_TIMER_LEDGER
        .try_reserve(principal, 1, policy)
        .map_err(map_posix_timer_ledger_err)?;

    // Allocate a unique positive timer_id not currently held by `tgid`.
    let mut id = reg.next_timer_id.max(1);
    while reg.posix_by_key.contains_key(&(tgid, id)) {
        id = id.checked_add(1).unwrap_or(1);
    }
    reg.next_timer_id = id.checked_add(1).unwrap_or(1);

    let notify = notify_opt.unwrap_or(PosixTimerNotify::Signal {
        sig: crate::signal::Signal::SIGALRM,
        sival: id as u64,
    });
    reg.insert_posix_entry(PosixTimerEntry {
        tgid,
        group_id,
        mm_exec_gen,
        timer_id: id,
        clock,
        notify,
        expiry_ns: None,
        interval_ns: 0,
        overrun: 0,
        pending_overrun: 0,
        rearm_gen: 0,
        heap_idx: HEAP_IDX_NONE,
        _quota: Some(quota),
    })?;
    ACTIVE_TIMERS.store(reg.itimers.len() + reg.posix.len(), Ordering::Release);
    Ok(id)
}

/// Arm or disarm a POSIX timer owned by `tgid`. Returns previous `(interval_ns, remaining_ns)`.
pub(crate) fn settime_posix_timer(
    tgid: crate::process::ProcessId,
    timer_id: i32,
    abstime: bool,
    interval_ns: u64,
    value_ns: u64,
) -> Result<(u64, u64), crate::syscall::SyscallError> {
    let now = monotonic_ns();
    let offset = wall_clock_offset_ns();
    // Snapshot the caller's time namespace BEFORE acquiring `TIMER_REGISTRY`
    // (never nest PCB lock underneath TIMER_REGISTRY).
    let caller_time_ns = if abstime && crate::time_namespace::any_nonzero_timens_offsets() {
        crate::process::current_time_ns()
    } else {
        None
    };
    let mut reg = TIMER_REGISTRY.lock();
    let idx = reg
        .posix_by_key
        .get(&(tgid, timer_id))
        .copied()
        .ok_or(crate::syscall::SyscallError::EINVAL)?;
    let (prev, clock) = {
        let entry = &reg.posix.as_slice()[idx];
        (
            remaining_pair(entry.expiry_ns, entry.interval_ns, now),
            entry.clock,
        )
    };
    // Check `value_ns == 0` (disarm) BEFORE unapplying the TimeNamespace offset
    // so a non-zero past absolute deadline in a positive-offset TimeNamespace
    // arms `Some(0)` for immediate expiry rather than silently disarming.
    let new_expiry = if value_ns == 0 {
        None
    } else if abstime {
        match clock {
            TimerClock::Realtime => compute_timer_deadline_ns(value_ns, true, clock, now, offset),
            TimerClock::Monotonic => Some(
                caller_time_ns
                    .as_ref()
                    .map_or(value_ns, |tns| tns.unapply_monotonic_ns(value_ns)),
            ),
            TimerClock::Boottime => Some(
                caller_time_ns
                    .as_ref()
                    .map_or(value_ns, |tns| tns.unapply_boottime_ns(value_ns)),
            ),
        }
    } else {
        compute_timer_deadline_ns(value_ns, false, clock, now, offset)
    };
    reg.posix_set_expiry(idx, new_expiry)?;
    {
        let entry = &mut reg.posix.as_mut_slice()[idx];
        entry.interval_ns = if entry.expiry_ns.is_some() {
            interval_ns
        } else {
            0
        };
        entry.overrun = 0;
        entry.pending_overrun = 0;
        entry.rearm_gen = entry.rearm_gen.wrapping_add(1);
    }
    reg.publish_next_expiry();
    Ok(prev)
}

/// Query `(interval_ns, remaining_ns)` of a POSIX timer owned by `tgid`.
pub(crate) fn gettime_posix_timer(
    tgid: crate::process::ProcessId,
    timer_id: i32,
) -> Result<(u64, u64), crate::syscall::SyscallError> {
    let (expiry_ns, interval_ns) = {
        let reg = TIMER_REGISTRY.lock();
        let idx = reg
            .posix_by_key
            .get(&(tgid, timer_id))
            .copied()
            .ok_or(crate::syscall::SyscallError::EINVAL)?;
        let entry = &reg.posix.as_slice()[idx];
        (entry.expiry_ns, entry.interval_ns)
    };
    if expiry_ns.is_none() {
        return Ok((interval_ns, 0));
    }
    let now = monotonic_ns();
    Ok(remaining_pair(expiry_ns, interval_ns, now))
}

/// Query the overrun count of a POSIX timer owned by `tgid`.
pub(crate) fn getoverrun_posix_timer(
    tgid: crate::process::ProcessId,
    timer_id: i32,
) -> Result<i32, crate::syscall::SyscallError> {
    let reg = TIMER_REGISTRY.lock();
    let idx = reg
        .posix_by_key
        .get(&(tgid, timer_id))
        .copied()
        .ok_or(crate::syscall::SyscallError::EINVAL)?;
    Ok(reg.posix.as_slice()[idx].overrun)
}

/// Delete a POSIX timer owned by `tgid`.
pub(crate) fn delete_posix_timer(
    tgid: crate::process::ProcessId,
    timer_id: i32,
) -> Result<(), crate::syscall::SyscallError> {
    let mut reg = TIMER_REGISTRY.lock();
    let pos = reg
        .posix_by_key
        .get(&(tgid, timer_id))
        .copied()
        .ok_or(crate::syscall::SyscallError::EINVAL)?;
    reg.remove_posix_at(pos);
    reg.publish_next_expiry();
    Ok(())
}

/// POSIX `execve(2)`: delete all POSIX `timer_create` timers owned by `tgid`
/// while preserving `ITIMER_REAL` (`alarm`/`setitimer`).
pub(crate) fn cleanup_posix_timers_for_exec(tgid: crate::process::ProcessId) {
    if ACTIVE_TIMERS.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut reg = TIMER_REGISTRY.lock();
    let before = reg.posix.len();
    reg.remove_posix_group(tgid);
    if reg.posix.len() != before {
        reg.publish_next_expiry();
    }
}

/// Non-leader (or any) thread exit: neutralize `SIGEV_THREAD_ID` notifications
/// targeting `(tid, tid_generation)` so a recycled TID can never receive stale
/// timer signals while preserving the timer ID for `timer_delete` / `timer_gettime`.
pub(crate) fn cleanup_thread_posix_timers(tid: crate::process::ProcessId, tid_generation: u64) {
    if ACTIVE_TIMERS.load(Ordering::Acquire) == 0 || tid == 0 {
        return;
    }
    let mut reg = TIMER_REGISTRY.lock();
    for entry in reg.posix.iter_mut() {
        if let PosixTimerNotify::ThreadSignal {
            tid: target_tid,
            tid_generation: target_gen,
            ..
        } = entry.notify
        {
            if target_tid == tid && (target_gen == 0 || target_gen == tid_generation) {
                entry.notify = PosixTimerNotify::None;
            }
        }
    }
}

/// Process exit (last live thread of `tgid`): reclaim both `ITIMER_REAL` and
/// all POSIX timers owned by `tgid`.
pub(crate) fn cleanup_all_timers_for_process(tgid: crate::process::ProcessId) {
    if ACTIVE_TIMERS.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut reg = TIMER_REGISTRY.lock();
    let before_i = reg.itimers.len();
    let before_p = reg.posix.len();
    if let Some(pos) = reg.real_by_tgid.get(&tgid).copied() {
        reg.remove_real(pos);
    }
    reg.remove_posix_group(tgid);
    if reg.itimers.len() != before_i || reg.posix.len() != before_p {
        reg.publish_next_expiry();
    }
}

/// Advance a single expired timer entry at `now_ns`, returning `(next_expiry, overrun)`.
#[inline]
pub(crate) fn advance_expired_timer(
    expiry_ns: u64,
    interval_ns: u64,
    now_ns: u64,
) -> (Option<u64>, i32) {
    if interval_ns == 0 {
        (None, 0)
    } else {
        let elapsed = now_ns.saturating_sub(expiry_ns);
        let missed = elapsed / interval_ns;
        let overrun = missed.min(i32::MAX as u64) as i32;
        let next = expiry_ns.saturating_add(missed.saturating_add(1).saturating_mul(interval_ns));
        (Some(next), overrun)
    }
}

/// Wake the process-context timer drain for expired `ITIMER_VIRTUAL`/`ITIMER_PROF` signals.
#[inline]
pub(crate) fn notify_cpu_itimer_deferred() {
    PROCESS_TIMER_DEFERRED.store(true, Ordering::Release);
    crate::scheduler_hook::notify_deferred_work(crate::scheduler_hook::DEFERRED_BIT_PROCESS_TIMERS);
}

// #450 (`kc-syscall-core-1` + `kc-syscall-core-6`): pop earliest expired
// entries from both O(log N) expiry min-heaps in alternating order. Re-armed
// periodic timers advance strictly past `now` with a fresh FIFO tie-break
// sequence, so older expired timers always drain first and neither queue can
// starve the other. Non-expired future timers are never scanned.
fn collect_due_timers(
    reg: &mut TimerRegistry,
    now: u64,
    batch: &mut [Option<TimerFireEvent>; TIMER_DRAIN_BATCH],
) -> usize {
    let mut count = 0usize;
    // Safety cap against `now == u64::MAX` saturating re-arm or `SIGEV_NONE` bursts.
    let mut steps_left = reg
        .real_heap
        .len()
        .saturating_add(reg.posix_heap.len())
        .max(1);
    while count < batch.len() && steps_left != 0 {
        let mut progressed = false;

        if let Some(&top) = reg.real_heap.as_slice().first() {
            if top.expiry_ns <= now {
                steps_left -= 1;
                progressed = true;
                let idx = top.entry_idx;
                let (tgid, group_id, interval_ns) = {
                    let e = &reg.itimers.as_slice()[idx];
                    (e.tgid, e.group_id, e.interval_ns)
                };
                let (next_exp, _overrun) = advance_expired_timer(top.expiry_ns, interval_ns, now);
                batch[count] = Some(TimerFireEvent::Process {
                    tgid,
                    group_id,
                    // POSIX: ITIMER_REAL survives execve(2), so pin thread-group
                    // identity (blocks PID reuse) without pinning mm_exec_gen.
                    mm_exec_gen: None,
                    rearm_gen: 0,
                    sig: crate::signal::Signal::SIGALRM,
                    info: crate::signal::SigInfo::from_sender(
                        crate::signal::Signal::SIGALRM,
                        crate::signal::SI_KERNEL,
                        0,
                        0,
                    ),
                });
                count += 1;
                if let Some(next) = next_exp {
                    let _ = reg.real_set_expiry(idx, Some(next));
                } else {
                    reg.remove_real(idx);
                }
            }
        }

        while count < batch.len() && steps_left != 0 {
            let Some(&top) = reg.posix_heap.as_slice().first() else {
                break;
            };
            if top.expiry_ns > now {
                break;
            }
            steps_left -= 1;
            progressed = true;
            let idx = top.entry_idx;
            let (next_exp, overrun, tgid, group_id, mm_exec_gen, timer_id, rearm_gen, notify) = {
                let t = &mut reg.posix.as_mut_slice()[idx];
                let (next_exp, overrun) = advance_expired_timer(top.expiry_ns, t.interval_ns, now);
                let total_overrun = t.pending_overrun.saturating_add(overrun);
                t.pending_overrun = 0;
                t.overrun = total_overrun;
                (
                    next_exp,
                    total_overrun,
                    t.tgid,
                    t.group_id,
                    t.mm_exec_gen,
                    t.timer_id,
                    t.rearm_gen,
                    t.notify,
                )
            };
            let _ = reg.posix_set_expiry(idx, next_exp);
            match notify {
                PosixTimerNotify::None => continue,
                PosixTimerNotify::Signal { sig, sival } => {
                    batch[count] = Some(TimerFireEvent::Process {
                        tgid,
                        group_id,
                        mm_exec_gen,
                        rearm_gen,
                        sig,
                        info: crate::signal::SigInfo {
                            signo: sig.as_i32(),
                            errno: 0,
                            code: crate::signal::SI_TIMER,
                            pid: timer_id,
                            uid: overrun as u32,
                            value: sival,
                            addr: 0,
                        },
                    });
                    count += 1;
                }
                PosixTimerNotify::ThreadSignal {
                    tid,
                    tid_generation,
                    sig,
                    sival,
                } => {
                    batch[count] = Some(TimerFireEvent::Thread {
                        tid,
                        group_id,
                        tid_generation,
                        mm_exec_gen,
                        rearm_gen,
                        sig,
                        info: crate::signal::SigInfo {
                            signo: sig.as_i32(),
                            errno: 0,
                            code: crate::signal::SI_TIMER,
                            pid: timer_id,
                            uid: overrun as u32,
                            value: sival,
                            addr: 0,
                        },
                    });
                    count += 1;
                }
            }
            break;
        }

        if !progressed {
            break;
        }
    }
    count
}

/// Process-context drain of expired `ITIMER_REAL`, `ITIMER_VIRTUAL`, `ITIMER_PROF`,
/// and POSIX timers.
///
/// Called from `scheduler_hook::process_deferred_work()` right next to
/// `drain_deferred_tcp_timers()`. Never allocates on the heap and always drops
/// `TIMER_REGISTRY` before delivering signals.
pub fn drain_deferred_process_timers() {
    // Read-before-swap avoids an unconditional global `lock xchg` on every syscall return.
    if !PROCESS_TIMER_DEFERRED.load(Ordering::Acquire)
        || !PROCESS_TIMER_DEFERRED.swap(false, Ordering::AcqRel)
    {
        return;
    }
    let now = monotonic_ns();
    let mut batch: [Option<TimerFireEvent>; TIMER_DRAIN_BATCH] = [None; TIMER_DRAIN_BATCH];
    let count;

    {
        let mut reg = TIMER_REGISTRY.lock();

        count = collect_due_timers(&mut reg, now, &mut batch);
        ACTIVE_TIMERS.store(reg.itimers.len() + reg.posix.len(), Ordering::Release);
        let min_ns = reg.recompute_next_expiry();
        NEXT_TIMER_EXPIRY_NS.store(min_ns, Ordering::Release);
        if min_ns != u64::MAX && min_ns <= now {
            PROCESS_TIMER_DEFERRED.store(true, Ordering::Release);
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_PROCESS_TIMERS,
            );
        }
    }

    // Deliver all due signals outside `TIMER_REGISTRY` with deferred fatal
    // self-termination so `ActiveSoftirqGuard` and remaining batch entries
    // always unwind cleanly. POSIX timers (`SI_TIMER`) obey `RLIMIT_SIGPENDING`
    // and fold any `QueueFull` rejection back into `pending_overrun`.
    for slot in batch.iter().take(count) {
        if let Some(event) = *slot {
            match event {
                TimerFireEvent::Process {
                    tgid,
                    group_id,
                    mm_exec_gen,
                    rearm_gen,
                    sig,
                    info,
                } => {
                    let res = if info.code == crate::signal::SI_TIMER && group_id != 0 {
                        crate::signal::send_signal_kernel_with_info_for_identity_rlimit(
                            tgid,
                            sig,
                            info,
                            group_id,
                            mm_exec_gen,
                        )
                    } else if group_id != 0 {
                        crate::signal::send_signal_kernel_with_info_for_identity_deferred(
                            tgid,
                            sig,
                            info,
                            group_id,
                            mm_exec_gen,
                        )
                    } else {
                        crate::signal::send_signal_kernel_with_info_deferred(tgid, sig, info)
                    };
                    if info.code == crate::signal::SI_TIMER
                        && res == Err(crate::signal::SignalError::QueueFull)
                    {
                        let mut reg = TIMER_REGISTRY.lock();
                        if let Some(&idx) = reg.posix_by_key.get(&(tgid, info.pid)) {
                            let t = &mut reg.posix.as_mut_slice()[idx];
                            if t.group_id == group_id && t.rearm_gen == rearm_gen {
                                let missed = (info.uid as i32).saturating_add(1);
                                t.pending_overrun = t.pending_overrun.saturating_add(missed);
                                t.overrun = t.pending_overrun;
                            }
                        }
                    }
                }
                TimerFireEvent::Thread {
                    tid,
                    group_id,
                    tid_generation,
                    mm_exec_gen,
                    rearm_gen,
                    sig,
                    info,
                } => {
                    let res = if group_id != 0 && tid_generation != 0 {
                        crate::signal::send_signal_kernel_thread_with_info_for_identity_rlimit(
                            tid,
                            sig,
                            info,
                            group_id,
                            tid_generation,
                            mm_exec_gen,
                        )
                    } else {
                        crate::signal::send_signal_kernel_thread_with_info_deferred(tid, sig, info)
                    };
                    if info.code == crate::signal::SI_TIMER
                        && res == Err(crate::signal::SignalError::QueueFull)
                    {
                        let mut reg = TIMER_REGISTRY.lock();
                        if let Some(t) = reg.posix.iter_mut().find(|t| {
                            t.group_id == group_id
                                && t.timer_id == info.pid
                                && t.rearm_gen == rearm_gen
                        }) {
                            let missed = (info.uid as i32).saturating_add(1);
                            t.pending_overrun = t.pending_overrun.saturating_add(missed);
                            t.overrun = t.pending_overrun;
                        }
                    }
                }
            }
        }
    }

    // Drain any expired per-group CPU interval timers (`ITIMER_VIRTUAL`/`ITIMER_PROF`).
    crate::process::drain_cpu_itimers();
}

#[cfg(test)]
mod tsc_timekeeper_tests {
    use super::*;

    #[test]
    fn tsc_timekeeper_calibrates_refines_and_interpolates() {
        let tk = TscTimekeeper::new();
        assert!(tk.needs_resync());
        assert_eq!(tk.try_read_with(|| 1_000_000), None);

        // Simulate a 2.5 GHz TSC (2.5 cycles/ns -> 0.4 ns/cycle).
        // Seed baseline at t = 1 ms, tsc = 2_500_000.
        tk.resync(1_000_000, 2_499_900, 2_500_100, true);
        assert_eq!(tk.try_read_with(|| 2_500_000), None);

        // At t = 9 ms (only 8 ms elapsed < 10 ms), still uncalibrated.
        tk.resync(9_000_000, 22_499_900, 22_500_100, true);
        assert_eq!(tk.try_read_with(|| 22_500_000), None);

        // At t = 13 ms (12 ms elapsed >= 10 ms), initial calibration activates.
        tk.resync(13_000_000, 32_499_900, 32_500_100, true);
        assert_eq!(tk.cal_stage.load(Ordering::Relaxed), TSC_CAL_STAGE_INITIAL);

        // Interpolate +4 ms (+10_000_000 cycles) cleanly to 17 ms (+/- 1 ns).
        let read_17ms = tk.try_read_with(|| 42_500_000).expect("calibrated");
        assert!(
            read_17ms.abs_diff(17_000_000) <= 1,
            "expected ~17_000_000 ns, got {}",
            read_17ms
        );

        // At t = 113 ms (112 ms >= 100 ms), precision refinement completes.
        tk.resync(113_000_000, 282_499_900, 282_500_100, true);
        assert_eq!(tk.cal_stage.load(Ordering::Relaxed), TSC_CAL_STAGE_REFINED);

        // Interpolate +8 ms (+20_000_000 cycles) -> 121 ms (+/- 1 ns).
        let read_121ms = tk.try_read_with(|| 302_500_000).expect("refined");
        assert!(
            read_121ms.abs_diff(121_000_000) <= 1,
            "expected ~121_000_000 ns, got {}",
            read_121ms
        );
    }

    #[test]
    fn tsc_timekeeper_handles_skew_stale_and_preemption() {
        let tk = TscTimekeeper::new();
        // 2.0 GHz TSC (2 cycles/ns).
        tk.resync(1_000_000, 2_000_000, 2_000_200, true);
        // Preempted calibration bracket (> 5M cycles) must be ignored.
        tk.resync(20_000_000, 40_000_000, 46_000_000, true);
        assert_eq!(tk.cal_stage.load(Ordering::Relaxed), TSC_CAL_STAGE_NONE);

        // Clean calibration sample at t = 21 ms (dt = 20 ms, dt_tsc = 40_000_000).
        tk.resync(21_000_000, 42_000_000, 42_000_200, true);
        assert_eq!(tk.cal_stage.load(Ordering::Relaxed), TSC_CAL_STAGE_INITIAL);

        // Small cross-CPU negative TSC skew (-500 cycles) clamps to base_ns.
        assert_eq!(tk.try_read_with(|| 42_000_100 - 500), Some(21_000_000));

        // Huge negative skew (> 64 ms backward) falls back to HPET (`None`).
        assert_eq!(
            tk.try_read_with(|| 42_000_100u64.wrapping_sub(200_000_000)),
            None
        );

        // Stale forward window (> 64 ms = > 128M cycles) falls back to HPET (`None`).
        assert_eq!(tk.try_read_with(|| 42_000_100 + 130_000_000), None);

        // Preempted steady-state resync (> 500 us span = > 1M cycles) is skipped
        // while the anchor is still fresh (< 32 ms old).
        let base_before = tk.base_ns.load(Ordering::Relaxed);
        tk.resync(29_000_000, 58_000_000, 60_000_000, true);
        assert_eq!(tk.base_ns.load(Ordering::Relaxed), base_before);

        // Once the anchor is older than half the window (>= 32 ms = 64M cycles),
        // even a wide bracket is accepted so the anchor does not go stale.
        tk.resync(61_000_000, 122_000_000, 124_000_000, true);
        assert_eq!(tk.base_ns.load(Ordering::Relaxed), 61_000_000);
    }

    #[test]
    fn tsc_timekeeper_disables_on_non_invariant_and_bounds_seqlock() {
        // Non-invariant TSC (e.g. QEMU TCG) permanently disables fast path.
        let tcg = TscTimekeeper::new();
        tcg.resync(10_000_000, 1_000, 1_100, false);
        assert!(!tcg.needs_resync());
        assert_eq!(tcg.try_read_with(|| 2_000), None);

        // Sub-1 GHz TSC (500 MHz -> 2.0 ns/cycle, Q32.32 mult = 2 << 32 > u32::MAX)
        // calibrates cleanly without truncation or overflow.
        let slow = TscTimekeeper::new();
        slow.resync(2_000_000, 1_000_000, 1_000_020, true);
        slow.resync(22_000_000, 11_000_000, 11_000_020, true);
        assert_eq!(
            slow.cal_stage.load(Ordering::Relaxed),
            TSC_CAL_STAGE_INITIAL
        );
        let read_24ms = slow.try_read_with(|| 12_000_010).expect("500 MHz TSC");
        assert!(
            read_24ms.abs_diff(24_000_000) <= 2,
            "expected ~24_000_000 ns, got {}",
            read_24ms
        );

        // Odd seqlock (simulated concurrent writer) returns `None` after bounded
        // retries instead of spinning indefinitely.
        slow.seq.store(3, Ordering::Release);
        assert_eq!(slow.try_read_with(|| 12_000_010), None);
    }

    #[test]
    fn expired_timer_batches_rotate_both_queues_and_preserve_cursors_on_remove() {
        mm::publish_heap_budgets();
        let mut reg = TimerRegistry::new();
        for id in 0..TIMER_DRAIN_BATCH + 1 {
            reg.insert_real_entry(RealITimerEntry {
                tgid: id + 1,
                group_id: 1,
                expiry_ns: Some(5),
                interval_ns: if id == 0 { 0 } else { 1 },
                heap_idx: HEAP_IDX_NONE,
                _quota: None,
            })
            .unwrap();
            reg.insert_posix_entry(PosixTimerEntry {
                tgid: 100 + id,
                group_id: 2,
                mm_exec_gen: Some(3),
                timer_id: id as i32,
                clock: TimerClock::Monotonic,
                notify: PosixTimerNotify::Signal {
                    sig: crate::signal::Signal::SIGUSR1,
                    sival: 0,
                },
                expiry_ns: Some(5),
                interval_ns: 1,
                overrun: 0,
                pending_overrun: 0,
                rearm_gen: 4,
                heap_idx: HEAP_IDX_NONE,
                _quota: None,
            })
            .unwrap();
        }
        let mut batch = [None; TIMER_DRAIN_BATCH];
        // All 17 timers start at expiry=5: passes at now=5, 6, 7 drain earliest
        // deadlines first and alternate real/posix without starving the 17th timer.
        for now in 5..=7 {
            assert_eq!(
                collect_due_timers(&mut reg, now, &mut batch),
                TIMER_DRAIN_BATCH
            );
            let first = 1 + (now - 5) as usize * (TIMER_DRAIN_BATCH / 2);
            assert!(
                matches!(batch[0], Some(TimerFireEvent::Process { tgid, .. }) if tgid == first)
            );
            assert!(
                matches!(batch[1], Some(TimerFireEvent::Process { tgid, .. }) if tgid == 99 + first)
            );
            if now == 5 {
                assert_eq!(reg.itimers.len(), TIMER_DRAIN_BATCH);
                // Remove already-rearmed tgid 2 and posix group 100 cleanly.
                let idx2 = reg.real_by_tgid.get(&2).copied().unwrap();
                reg.remove_real(idx2);
                reg.remove_posix_group(100);
            }
        }
        let last_posix_idx = reg
            .posix_by_key
            .get(&(100 + TIMER_DRAIN_BATCH, TIMER_DRAIN_BATCH as i32))
            .copied()
            .unwrap();
        assert_eq!(reg.posix.as_slice()[last_posix_idx].overrun, 2);

        // Disarm all POSIX timers via the heap index; remaining real timers drain cleanly.
        for idx in 0..reg.posix.len() {
            reg.posix_set_expiry(idx, None).unwrap();
        }
        assert!(reg.posix_heap.is_empty());
        assert_eq!(
            collect_due_timers(&mut reg, 8, &mut batch),
            reg.itimers.len()
        );
    }

    #[test]
    fn kc_syscall_core_6_per_uid_timer_quota_prevents_cross_uid_and_root_starvation() {
        use crate::process::{Process, ProcessNameSnapshot, RLimit, RLIMIT_SIGPENDING};
        use mm::resource_ledger::{OwnerKey, ResourcePrincipal};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        // 1. Verify S7 ResourceLedger policy math for both POSIX timers & ITIMER_REAL:
        //    unprivileged UIDs cannot exceed per-UID share or exhaust the root reserve.
        let unpriv_a = ResourcePrincipal::real_host_uid(3001, true);
        let unpriv_b = ResourcePrincipal::real_host_uid(3002, true);
        let root_init = ResourcePrincipal::real_host_uid(0, true);
        let nonroot_ceil_posix = (MAX_GLOBAL_POSIX_TIMERS - POSIX_TIMER_ROOT_RESERVE) as u64;
        let posix_pol = posix_timer_quota_policy(MAX_POSIX_TIMERS_PER_UID as u64);
        assert!(mm::ResourceLedger::check_policy_only(
            nonroot_ceil_posix,
            0,
            unpriv_b,
            1,
            posix_pol
        )
        .is_err());
        assert!(mm::ResourceLedger::check_policy_only(
            nonroot_ceil_posix,
            0,
            root_init,
            1,
            posix_pol
        )
        .is_ok());

        let nonroot_ceil_itimer = (MAX_GLOBAL_ITIMERS - ITIMER_ROOT_RESERVE) as u64;
        assert!(mm::ResourceLedger::check_policy_only(
            nonroot_ceil_itimer,
            0,
            unpriv_b,
            1,
            REAL_ITIMER_QUOTA_POLICY
        )
        .is_err());
        assert!(mm::ResourceLedger::check_policy_only(
            nonroot_ceil_itimer,
            0,
            root_init,
            1,
            REAL_ITIMER_QUOTA_POLICY
        )
        .is_ok());
        assert!(mm::ResourceLedger::check_policy_only(
            MAX_ITIMERS_PER_UID as u64,
            MAX_ITIMERS_PER_UID as u64,
            unpriv_a,
            1,
            REAL_ITIMER_QUOTA_POLICY
        )
        .is_err());
        assert!(mm::ResourceLedger::check_policy_only(
            MAX_ITIMERS_PER_UID as u64,
            0,
            unpriv_b,
            1,
            REAL_ITIMER_QUOTA_POLICY
        )
        .is_ok());

        // 2. End-to-end process-level POSIX timer & ITIMER_REAL quota test:
        //    UID 3001 with RLIMIT_SIGPENDING=4 hits EAGAIN on its 5th timer, while
        //    UID 3002 and initial-user_ns root both succeed; deleting refunds UID 3001.
        let base = {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let b = (900..1020)
                .step_by(3)
                .find(|&p| (p..p + 3).all(|s| table.get(s).is_none_or(Option::is_none)))
                .expect("3 unused pid slots");
            if table.len() < b + 3 {
                let missing = b + 3 - table.len();
                table.try_reserve_exact(missing).unwrap();
                while table.len() < b + 3 {
                    table.push_reserved(None).unwrap();
                }
            }
            b
        };
        let pid_a = base;
        let pid_b = base + 1;
        let pid_root = base + 2;

        let make_proc = |pid: usize, uid: u32, sigpending: u64| {
            let p = Process::try_new_pcb(
                pid,
                0,
                ProcessNameSnapshot::from_parts("timer-quota", ""),
                120,
            )
            .expect("pcb");
            {
                let mut g = p.lock();
                g.shared_credentials()
                    .mutate(|c| {
                        c.uid = uid;
                        c.euid = uid;
                        Ok(crate::process::CredentialMutation::Changed(()))
                    })
                    .unwrap();
                g.set_rlimit(
                    RLIMIT_SIGPENDING,
                    RLimit {
                        rlim_cur: sigpending,
                        rlim_max: sigpending,
                    },
                );
            }
            p
        };

        let proc_a = make_proc(pid_a, 3001, 4);
        let proc_b = make_proc(pid_b, 3002, 16);
        let proc_r = make_proc(pid_root, 0, 16);
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            table[pid_a] = Some(proc_a);
            table[pid_b] = Some(proc_b);
            table[pid_root] = Some(proc_r);
        }

        struct Cleanup([usize; 3]);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                for pid in self.0 {
                    cleanup_all_timers_for_process(pid);
                    let mut table = crate::process::PROCESS_TABLE.lock();
                    if let Some(slot) = table.get_mut(pid) {
                        *slot = None;
                    }
                }
            }
        }
        let _cleanup = Cleanup([pid_a, pid_b, pid_root]);

        let mut ids_a = [0i32; 4];
        for slot in &mut ids_a {
            *slot = create_posix_timer(pid_a, TimerClock::Monotonic, None)
                .expect("UID A within RLIMIT_SIGPENDING");
        }
        assert_eq!(
            POSIX_TIMER_LEDGER.owner_used(OwnerKey::RealHostUid(3001)),
            4
        );
        // 5th timer for UID A must fail with EAGAIN.
        assert_eq!(
            create_posix_timer(pid_a, TimerClock::Monotonic, None),
            Err(crate::syscall::SyscallError::EAGAIN)
        );
        // UID B and root are unaffected by UID A's saturation.
        let id_b = create_posix_timer(pid_b, TimerClock::Monotonic, None)
            .expect("UID B must not be blocked by UID A");
        let id_r = create_posix_timer(pid_root, TimerClock::Monotonic, None)
            .expect("root must not be blocked by UID A");
        assert!(set_real_itimer(pid_a, 0, 10_000_000_000).is_ok());
        assert_eq!(
            REAL_ITIMER_LEDGER.owner_used(OwnerKey::RealHostUid(3001)),
            1
        );
        assert!(set_real_itimer(pid_b, 0, 10_000_000_000).is_ok());
        assert!(set_real_itimer(pid_root, 0, 10_000_000_000).is_ok());

        // Deleting one timer refunds UID A's S7 ledger and lets UID A create again.
        delete_posix_timer(pid_a, ids_a[0]).unwrap();
        assert_eq!(
            POSIX_TIMER_LEDGER.owner_used(OwnerKey::RealHostUid(3001)),
            3
        );
        let replacement = create_posix_timer(pid_a, TimerClock::Monotonic, None)
            .expect("refunded UID A slot must allow creation");
        delete_posix_timer(pid_a, replacement).unwrap();
        delete_posix_timer(pid_b, id_b).unwrap();
        delete_posix_timer(pid_root, id_r).unwrap();
        cleanup_all_timers_for_process(pid_a);
        assert_eq!(
            POSIX_TIMER_LEDGER.owner_used(OwnerKey::RealHostUid(3001)),
            0
        );
        assert_eq!(
            REAL_ITIMER_LEDGER.owner_used(OwnerKey::RealHostUid(3001)),
            0
        );
    }

    #[test]
    fn kc_syscall_core_6_expiry_heap_tracks_min_expiry_accurately_across_many_timers() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let mut reg = TimerRegistry::new();

        let assert_heap_invariants = |r: &TimerRegistry| {
            // Verify every armed real timer matches its heap back-pointer and heap order.
            let mut armed_real = 0usize;
            let mut expected_min = u64::MAX;
            for (idx, e) in r.itimers.as_slice().iter().enumerate() {
                assert_eq!(r.real_by_tgid.get(&e.tgid).copied(), Some(idx));
                if let Some(exp) = e.expiry_ns {
                    armed_real += 1;
                    expected_min = expected_min.min(exp);
                    assert_ne!(e.heap_idx, HEAP_IDX_NONE);
                    let node = r.real_heap.as_slice()[e.heap_idx];
                    assert_eq!(node.entry_idx, idx);
                    assert_eq!(node.expiry_ns, exp);
                } else {
                    assert_eq!(e.heap_idx, HEAP_IDX_NONE);
                }
            }
            assert_eq!(r.real_heap.len(), armed_real);
            for i in 1..r.real_heap.len() {
                let p = (i - 1) / 2;
                assert!(!r.real_heap.as_slice()[i].comes_before(r.real_heap.as_slice()[p]));
            }

            let mut armed_posix = 0usize;
            for (idx, e) in r.posix.as_slice().iter().enumerate() {
                assert_eq!(
                    r.posix_by_key.get(&(e.tgid, e.timer_id)).copied(),
                    Some(idx)
                );
                if let Some(exp) = e.expiry_ns {
                    armed_posix += 1;
                    expected_min = expected_min.min(exp);
                    assert_ne!(e.heap_idx, HEAP_IDX_NONE);
                    let node = r.posix_heap.as_slice()[e.heap_idx];
                    assert_eq!(node.entry_idx, idx);
                    assert_eq!(node.expiry_ns, exp);
                } else {
                    assert_eq!(e.heap_idx, HEAP_IDX_NONE);
                }
            }
            assert_eq!(r.posix_heap.len(), armed_posix);
            for i in 1..r.posix_heap.len() {
                let p = (i - 1) / 2;
                assert!(!r.posix_heap.as_slice()[i].comes_before(r.posix_heap.as_slice()[p]));
            }

            assert_eq!(r.recompute_next_expiry(), expected_min);
        };

        // Insert 256 real itimers and 256 POSIX timers with scrambled deadlines.
        for i in 0..256usize {
            let exp_real = 10_000 + ((i * 73) % 256) as u64 * 10;
            reg.insert_real_entry(RealITimerEntry {
                tgid: 5000 + i,
                group_id: 1,
                expiry_ns: Some(exp_real),
                interval_ns: 0,
                heap_idx: HEAP_IDX_NONE,
                _quota: None,
            })
            .unwrap();
            let exp_posix = 10_005 + ((i * 131) % 256) as u64 * 10;
            reg.insert_posix_entry(PosixTimerEntry {
                tgid: 6000 + (i / 16),
                group_id: 2,
                mm_exec_gen: Some(1),
                timer_id: (i % 16) as i32 + 1,
                clock: TimerClock::Monotonic,
                notify: PosixTimerNotify::Signal {
                    sig: crate::signal::Signal::SIGALRM,
                    sival: i as u64,
                },
                expiry_ns: Some(exp_posix),
                interval_ns: 0,
                overrun: 0,
                pending_overrun: 0,
                rearm_gen: 1,
                heap_idx: HEAP_IDX_NONE,
                _quota: None,
            })
            .unwrap();
        }
        assert_heap_invariants(&reg);
        assert_eq!(reg.recompute_next_expiry(), 10_000);

        // Re-arm a timer earlier (new global minimum) and later (sift down).
        let idx_p = reg.posix_by_key.get(&(6005, 3)).copied().unwrap();
        reg.posix_set_expiry(idx_p, Some(5_000)).unwrap();
        assert_eq!(reg.recompute_next_expiry(), 5_000);
        assert_heap_invariants(&reg);

        reg.posix_set_expiry(idx_p, Some(99_999)).unwrap();
        assert_eq!(reg.recompute_next_expiry(), 10_000);
        assert_heap_invariants(&reg);

        // Disarm the earliest real timer -> next expiry advances immediately to 10_005.
        let min_real_idx = reg.real_heap.as_slice()[0].entry_idx;
        reg.real_set_expiry(min_real_idx, None).unwrap();
        assert_eq!(reg.recompute_next_expiry(), 10_005);
        assert_heap_invariants(&reg);

        // Drain a batch at now = 10_050 and verify heap stays exact.
        let mut batch = [None; TIMER_DRAIN_BATCH];
        let fired = collect_due_timers(&mut reg, 10_050, &mut batch);
        assert!(fired > 0);
        assert_heap_invariants(&reg);
        assert!(reg.recompute_next_expiry() > 10_050);

        // Bulk group removal preserves all remaining heap & map pointers.
        for g in 6000..6008 {
            reg.remove_posix_group(g);
        }
        assert_heap_invariants(&reg);
    }

    #[test]
    fn posix_thread_timer_neutralized_on_thread_exit_preserving_timer_id() {
        mm::publish_heap_budgets();
        let tgid = 98_420;
        let tid = 98_421;
        let timer_id = create_posix_timer(
            tgid,
            TimerClock::Monotonic,
            Some(PosixTimerNotify::ThreadSignal {
                tid,
                tid_generation: 55,
                sig: crate::signal::Signal::SIGUSR1,
                sival: 0xdead_beef,
            }),
        )
        .expect("create thread-directed posix timer");

        // Exiting a different generation of the same TID must leave the timer intact.
        cleanup_thread_posix_timers(tid, 56);
        {
            let reg = TIMER_REGISTRY.lock();
            let entry = reg
                .posix
                .iter()
                .find(|e| e.tgid == tgid && e.timer_id == timer_id)
                .expect("timer still registered");
            assert!(matches!(
                entry.notify,
                PosixTimerNotify::ThreadSignal {
                    tid: 98_421,
                    tid_generation: 55,
                    ..
                }
            ));
        }

        // Exiting the matching (tid, tid_generation) neutralizes delivery to
        // PosixTimerNotify::None while keeping the timer ID valid for timer_delete.
        cleanup_thread_posix_timers(tid, 55);
        {
            let reg = TIMER_REGISTRY.lock();
            let entry = reg
                .posix
                .iter()
                .find(|e| e.tgid == tgid && e.timer_id == timer_id)
                .expect("timer ID preserved for owner");
            assert_eq!(entry.notify, PosixTimerNotify::None);
        }
        delete_posix_timer(tgid, timer_id).expect("owner can still delete timer");
    }

    #[test]
    fn fq_due_triggers_tcp_timer_irq_defer_without_rto_or_tw_sweep() {
        // 1. Predicate: FQ-only deadlines must NOT arm TCP_TIMER_DEFERRED when no
        //    RTO or TIME_WAIT sweep is due.
        assert!(!tcp_timer_irq_should_defer(false, false, false));
        assert!(tcp_timer_irq_should_defer(true, false, false));
        assert!(tcp_timer_irq_should_defer(false, true, false));
        assert!(tcp_timer_irq_should_defer(false, false, true));

        // 2. End-to-end production `on_timer_tick_delta` check: exercise both a
        //    future FQ deadline (negative case) and a matured FQ deadline
        //    (positive case) with TCP RTO/TIME_WAIT sweeps suppressed.
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let prev_rto = LAST_TCP_TIMER_SWEEP.load(Ordering::Acquire);
        let prev_tw = LAST_TIME_WAIT_SWEEP.load(Ordering::Acquire);
        let prev_tcp_def = TCP_TIMER_DEFERRED.load(Ordering::Acquire);
        let prev_tcp_def_tw = TCP_TIMER_DEFERRED_TW.load(Ordering::Acquire);
        let prev_resched = crate::scheduler_hook::irq_resched_pending_for_test();
        let prev_net_tx = crate::softirq::has_pending_net_tx_softirq();
        let prev_sched_softirq = (cpu_local::current_cpu()
            .sched_pending_flags
            .load(Ordering::Acquire)
            & cpu_local::SCHED_FLAG_SOFTIRQ_PENDING)
            != 0;
        struct RestoreTimeFqTest {
            prev_rto: u64,
            prev_tw: u64,
            prev_tcp_def: bool,
            prev_tcp_def_tw: bool,
            prev_resched: bool,
            prev_net_tx: bool,
            prev_sched_softirq: bool,
        }
        impl Drop for RestoreTimeFqTest {
            fn drop(&mut self) {
                let _ = net::fq_drain_ready_tcp_v4(u64::MAX - 1, net::FQ_DEFAULT_PLIMIT, |_| {});
                let _ = net::fq_gc_idle_flows(u64::MAX - 1, net::FQ_MAX_FLOWS);
                LAST_TCP_TIMER_SWEEP.store(self.prev_rto, Ordering::Release);
                LAST_TIME_WAIT_SWEEP.store(self.prev_tw, Ordering::Release);
                TCP_TIMER_DEFERRED.store(self.prev_tcp_def, Ordering::Release);
                TCP_TIMER_DEFERRED_TW.store(self.prev_tcp_def_tw, Ordering::Release);
                crate::scheduler_hook::set_irq_resched_pending_for_test(self.prev_resched);
                if self.prev_net_tx {
                    crate::softirq::set_pending_softirq_for_test(crate::softirq::SoftirqVec::NetTx);
                } else {
                    crate::softirq::clear_pending_softirq_for_test(
                        crate::softirq::SoftirqVec::NetTx,
                    );
                }
                if self.prev_sched_softirq {
                    cpu_local::current_cpu()
                        .set_sched_pending_flag(cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
                } else {
                    cpu_local::current_cpu()
                        .clear_sched_pending_flag(cpu_local::SCHED_FLAG_SOFTIRQ_PENDING);
                }
            }
        }
        let _restore = RestoreTimeFqTest {
            prev_rto,
            prev_tw,
            prev_tcp_def,
            prev_tcp_def_tw,
            prev_resched,
            prev_net_tx,
            prev_sched_softirq,
        };

        // Start clean with no queued FQ work and no pending TCP sweeps.
        let _ = net::fq_drain_ready_tcp_v4(u64::MAX - 1, net::FQ_DEFAULT_PLIMIT, |_| {});
        let _ = net::fq_gc_idle_flows(u64::MAX - 1, net::FQ_MAX_FLOWS);
        let now_ticks = TICK_COUNT.load(Ordering::Acquire);
        LAST_TCP_TIMER_SWEEP.store(now_ticks.saturating_add(1000), Ordering::Release);
        LAST_TIME_WAIT_SWEEP.store(now_ticks.saturating_add(1000), Ordering::Release);
        TCP_TIMER_DEFERRED.store(false, Ordering::Release);
        TCP_TIMER_DEFERRED_TW.store(false, Ordering::Release);
        crate::softirq::clear_pending_softirq_for_test(crate::softirq::SoftirqVec::NetTx);
        crate::scheduler_hook::set_irq_resched_pending_for_test(false);

        let flow = net::fq_flow_hash_v4(
            0,
            net::Ipv4Addr([10, 0, 7, 1]),
            net::Ipv4Addr([10, 0, 7, 2]),
            4444,
            443,
        );
        let mk_seg = || net::FqTxTcpSegment {
            sock_id: None,
            conn_gen: 0,
            src_ip: Some(net::Ipv4Addr([10, 0, 7, 1])),
            dst_ip: net::Ipv4Addr([10, 0, 7, 2]),
            net_ns_id: 0,
            ttl: 64,
            mss: 0,
            tx_device_pin: None,
            segment: net::WirePacket::default(),
        };

        // Negative case: future FQ deadline (10s ahead) must NOT raise NetTx or TCP_TIMER_DEFERRED.
        let future_ns = monotonic_ns().saturating_add(10_000_000_000);
        net::fq_enqueue_tcp_v4(flow, mk_seg(), 0, future_ns)
            .map_err(|(e, _)| e)
            .expect("enqueue future FQ segment");
        on_timer_tick_delta(1);
        assert!(
            !crate::softirq::has_pending_net_tx_softirq(),
            "future FQ deadline must not raise NetTx"
        );
        assert!(!TCP_TIMER_DEFERRED.load(Ordering::Acquire));

        // Positive case: matured FQ deadline (edt = 1ns <= monotonic_ns()) MUST
        // raise NetTx and request resched while leaving TCP_TIMER_DEFERRED false.
        let _ = net::fq_drain_ready_tcp_v4(u64::MAX - 1, net::FQ_DEFAULT_PLIMIT, |_| {});
        let _ = net::fq_gc_idle_flows(u64::MAX - 1, net::FQ_MAX_FLOWS);
        crate::scheduler_hook::set_irq_resched_pending_for_test(false);
        net::fq_enqueue_tcp_v4(flow, mk_seg(), 0, 1)
            .map_err(|(e, _)| e)
            .expect("enqueue matured FQ segment");
        on_timer_tick_delta(1);
        assert!(
            crate::softirq::has_pending_net_tx_softirq(),
            "matured FQ deadline must raise NetTx softirq"
        );
        assert!(
            crate::scheduler_hook::irq_resched_pending_for_test(),
            "matured FQ deadline must request reschedule from IRQ"
        );
        assert!(
            !TCP_TIMER_DEFERRED.load(Ordering::Acquire),
            "FQ-only timer wakeup must not arm TCP_TIMER_DEFERRED"
        );
    }

    #[test]
    fn last_monotonic_ns_tracks_monotonic_reads_without_advancing_clock() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let observed = monotonic_ns();
        let cached = last_monotonic_ns();
        assert!(
            cached >= observed,
            "cached monotonic floor ({cached}) must be at least the observed read ({observed})"
        );
        let cached_again = last_monotonic_ns();
        assert!(cached_again >= cached);
    }
}
