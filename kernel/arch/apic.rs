//! Local APIC and I/O APIC Support for SMP
//!
//! This module provides hardware abstraction for the Advanced Programmable Interrupt
//! Controller (APIC) subsystem, which is required for SMP operation on x86_64.
//!
//! # Architecture
//!
//! ```text
//! +----------------+     +----------------+     +----------------+
//! |     CPU 0      |     |     CPU 1      |     |     CPU N      |
//! |   (BSP)        |     |    (AP)        |     |    (AP)        |
//! +-------+--------+     +-------+--------+     +-------+--------+
//!         |                      |                      |
//!         v                      v                      v
//! +-------+--------+     +-------+--------+     +-------+--------+
//! |    LAPIC 0     |     |    LAPIC 1     |     |    LAPIC N     |
//! | (0xFEE00000)   |     | (0xFEE00000)   |     | (0xFEE00000)   |
//! +-------+--------+     +-------+--------+     +-------+--------+
//!         |                      |                      |
//!         +----------+-----------+----------------------+
//!                    |
//!                    v
//!            +-------+--------+
//!            |    I/O APIC    |
//!            | (0xFEC00000)   |
//!            | IRQ 0-23       |
//!            +----------------+
//! ```
//!
//! # LAPIC
//!
//! The Local APIC handles:
//! - Inter-Processor Interrupts (IPIs)
//! - Local timer interrupts
//! - Performance monitoring
//! - Thermal sensor interrupts
//!
//! # I/O APIC
//!
//! The I/O APIC routes external device interrupts to CPUs:
//! - Replaces the legacy 8259 PIC in SMP mode
//! - Supports up to 24 interrupt redirection entries
//! - Allows per-interrupt CPU targeting
//!
//! # Current Status
//!
//! This module is part of Phase E (SMP) and is currently single-core safe.
//! The LAPIC is initialized but only for single-core timer and interrupt handling.
//! I/O APIC and full SMP support will be added incrementally.

use core::hint::spin_loop;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use x86_64::instructions::port::{Port, PortWriteOnly};

// ============================================================================
// LAPIC Constants and Registers
// ============================================================================

/// Default LAPIC base address (x2APIC mode uses MSRs instead).
///
/// Derived from the single source of truth in `cpu_local` rather
/// than re-declaring the `0xFEE0_0000` literal. The runtime authority for the
/// LAPIC MMIO base lives in `cpu_local::LAPIC_MMIO_BASE`.
pub const LAPIC_DEFAULT_BASE: u64 = cpu_local::LAPIC_MMIO_DEFAULT_BASE as u64;

/// LAPIC register offsets (memory-mapped)
pub mod lapic {
    pub const ID: u32 = 0x020; // LAPIC ID
    pub const VERSION: u32 = 0x030; // LAPIC Version
    pub const TPR: u32 = 0x080; // Task Priority Register
    pub const APR: u32 = 0x090; // Arbitration Priority Register
    pub const PPR: u32 = 0x0A0; // Processor Priority Register
    pub const EOI: u32 = 0x0B0; // End of Interrupt
    pub const RRD: u32 = 0x0C0; // Remote Read Register
    pub const LDR: u32 = 0x0D0; // Logical Destination Register
    pub const DFR: u32 = 0x0E0; // Destination Format Register
    pub const SIVR: u32 = 0x0F0; // Spurious Interrupt Vector Register
    pub const ISR_BASE: u32 = 0x100; // In-Service Register (8 registers)
    pub const TMR_BASE: u32 = 0x180; // Trigger Mode Register (8 registers)
    pub const IRR_BASE: u32 = 0x200; // Interrupt Request Register (8 registers)
    pub const ESR: u32 = 0x280; // Error Status Register
    pub const ICR_LOW: u32 = 0x300; // Interrupt Command Register (low)
    pub const ICR_HIGH: u32 = 0x310; // Interrupt Command Register (high)
    pub const LVT_TIMER: u32 = 0x320; // LVT Timer Register
    pub const LVT_THERMAL: u32 = 0x330; // LVT Thermal Sensor Register
    pub const LVT_PERF: u32 = 0x340; // LVT Performance Monitoring Register
    pub const LVT_LINT0: u32 = 0x350; // LVT LINT0 Register
    pub const LVT_LINT1: u32 = 0x360; // LVT LINT1 Register
    pub const LVT_ERROR: u32 = 0x370; // LVT Error Register
    pub const TIMER_INIT: u32 = 0x380; // Timer Initial Count
    pub const TIMER_CURRENT: u32 = 0x390; // Timer Current Count
    pub const TIMER_DIVIDE: u32 = 0x3E0; // Timer Divide Configuration
}

/// Spurious Interrupt Vector Register bits
pub mod sivr_bits {
    /// APIC Software Enable (bit 8)
    pub const APIC_ENABLED: u32 = 1 << 8;
    /// Focus Processor Checking (bit 9)
    pub const FOCUS_DISABLED: u32 = 1 << 9;
    /// EOI-Broadcast Suppression (bit 12)
    pub const EOI_BROADCAST_SUPPRESSION: u32 = 1 << 12;
}

/// LVT entry bits
pub mod lvt_bits {
    /// Delivery Mode: Fixed (000)
    pub const DELIVERY_FIXED: u32 = 0 << 8;
    /// Delivery Mode: SMI (010)
    pub const DELIVERY_SMI: u32 = 2 << 8;
    /// Delivery Mode: NMI (100)
    pub const DELIVERY_NMI: u32 = 4 << 8;
    /// Delivery Mode: ExtINT (111)
    pub const DELIVERY_EXTINT: u32 = 7 << 8;
    /// Interrupt pending (read-only)
    pub const PENDING: u32 = 1 << 12;
    /// Polarity: Active low (for level-triggered)
    pub const POLARITY_LOW: u32 = 1 << 13;
    /// Trigger Mode: Level (for LINT0/LINT1)
    pub const TRIGGER_LEVEL: u32 = 1 << 15;
    /// Masked (interrupt disabled)
    pub const MASKED: u32 = 1 << 16;
    /// Timer Mode: One-shot
    pub const TIMER_ONESHOT: u32 = 0 << 17;
    /// Timer Mode: Periodic
    pub const TIMER_PERIODIC: u32 = 1 << 17;
    /// Timer Mode: TSC-Deadline
    pub const TIMER_TSC_DEADLINE: u32 = 2 << 17;
}

/// LAPIC Timer Divider values (for TIMER_DIVIDE register)
pub mod timer_divide {
    pub const DIV_1: u32 = 0b1011; // Divide by 1
    pub const DIV_2: u32 = 0b0000; // Divide by 2
    pub const DIV_4: u32 = 0b0001; // Divide by 4
    pub const DIV_8: u32 = 0b0010; // Divide by 8
    pub const DIV_16: u32 = 0b0011; // Divide by 16
    pub const DIV_32: u32 = 0b1000; // Divide by 32
    pub const DIV_64: u32 = 0b1001; // Divide by 64
    pub const DIV_128: u32 = 0b1010; // Divide by 128
}

/// ICR Delivery Mode
pub mod icr_delivery {
    pub const FIXED: u32 = 0 << 8;
    pub const LOWEST_PRIORITY: u32 = 1 << 8;
    pub const SMI: u32 = 2 << 8;
    pub const NMI: u32 = 4 << 8;
    pub const INIT: u32 = 5 << 8;
    pub const STARTUP: u32 = 6 << 8;
}

/// ICR Destination Shorthand
pub mod icr_dest {
    pub const NO_SHORTHAND: u32 = 0 << 18;
    pub const SELF: u32 = 1 << 18;
    pub const ALL_INCLUDING_SELF: u32 = 2 << 18;
    pub const ALL_EXCLUDING_SELF: u32 = 3 << 18;
}

/// ICR flags
pub mod icr_flags {
    /// Level: Assert (for INIT/INIT-deassert)
    pub const LEVEL_ASSERT: u32 = 1 << 14;
    /// Level: De-assert
    pub const LEVEL_DEASSERT: u32 = 0 << 14;
    /// Trigger: Edge
    pub const TRIGGER_EDGE: u32 = 0 << 15;
    /// Trigger: Level
    pub const TRIGGER_LEVEL: u32 = 1 << 15;
    /// Delivery Status: Pending (read-only)
    pub const DELIVERY_PENDING: u32 = 1 << 12;
}

// ============================================================================
// I/O APIC Constants and Registers
// ============================================================================

/// Default I/O APIC base address
pub const IOAPIC_DEFAULT_BASE: u64 = 0xFEC0_0000;

/// I/O APIC register select (write address)
pub const IOAPIC_REGSEL: u32 = 0x00;
/// I/O APIC register data (read/write at REGSEL)
pub const IOAPIC_REGDATA: u32 = 0x10;

/// I/O APIC registers (accessed via REGSEL/REGDATA)
pub mod ioapic {
    /// I/O APIC ID Register
    pub const ID: u8 = 0x00;
    /// I/O APIC Version Register
    pub const VERSION: u8 = 0x01;
    /// I/O APIC Arbitration Register
    pub const ARB: u8 = 0x02;
    /// Redirection Table Entry (0-23, each is 2 registers)
    /// Entry N is at registers 0x10 + 2*N (low) and 0x11 + 2*N (high)
    pub const REDIR_TABLE_BASE: u8 = 0x10;
}

/// I/O APIC Redirection Entry bits
pub mod redir_bits {
    /// Delivery Mode: Fixed
    pub const DELIVERY_FIXED: u64 = 0 << 8;
    /// Delivery Mode: Lowest Priority
    pub const DELIVERY_LOWEST: u64 = 1 << 8;
    /// Delivery Mode: SMI
    pub const DELIVERY_SMI: u64 = 2 << 8;
    /// Delivery Mode: NMI
    pub const DELIVERY_NMI: u64 = 4 << 8;
    /// Delivery Mode: INIT
    pub const DELIVERY_INIT: u64 = 5 << 8;
    /// Delivery Mode: ExtINT
    pub const DELIVERY_EXTINT: u64 = 7 << 8;
    /// Destination Mode: Physical
    pub const DESTMODE_PHYSICAL: u64 = 0 << 11;
    /// Destination Mode: Logical
    pub const DESTMODE_LOGICAL: u64 = 1 << 11;
    /// Delivery Status: Pending (read-only)
    pub const DELIVERY_PENDING: u64 = 1 << 12;
    /// Polarity: Active low
    pub const POLARITY_LOW: u64 = 1 << 13;
    /// Remote IRR (read-only for level-triggered)
    pub const REMOTE_IRR: u64 = 1 << 14;
    /// Trigger Mode: Level
    pub const TRIGGER_LEVEL: u64 = 1 << 15;
    /// Masked (interrupt disabled)
    pub const MASKED: u64 = 1 << 16;
    /// Destination field shift (bits 56-63)
    pub const DEST_SHIFT: u64 = 56;
}

// ============================================================================
// APIC State
// ============================================================================

/// Global APIC initialization state
static LAPIC_INITIALIZED: AtomicBool = AtomicBool::new(false);
static IOAPIC_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// I/O APIC base address
static IOAPIC_BASE: AtomicU32 = AtomicU32::new(IOAPIC_DEFAULT_BASE as u32);

/// BSP LAPIC ID (stored during init)
static BSP_LAPIC_ID: AtomicU32 = AtomicU32::new(0);

// ============================================================================
// LAPIC Timer Configuration
// ============================================================================

/// LAPIC timer interrupt vector (matches IRQ0/PIT on BSP for uniform handling)
const LAPIC_TIMER_VECTOR: u32 = 32;

/// Default LAPIC timer initial count (~1kHz with DIV_16 on typical CPUs)
/// This is a conservative default; call `set_lapic_timer_init_count()` with
/// a calibrated value for accurate timing.
const LAPIC_TIMER_DEFAULT_INIT_COUNT: u32 = 0x10000;

/// Shared LAPIC timer initial count (calibrated on BSP, used by all APs)
static LAPIC_TIMER_INIT_COUNT: AtomicU32 = AtomicU32::new(LAPIC_TIMER_DEFAULT_INIT_COUNT);

// ============================================================================
// PIT runtime clock (channel 0) and calibration reference (channel 2)
// ============================================================================

/// PIT input frequency (Hz).
const PIT_FREQUENCY_HZ: u32 = 1_193_182;
const PIT_CHANNEL0_DATA_PORT: u16 = 0x40;
// Nearest divisor: 1000.153 Hz, about 153 ppm above the nominal 1 ms tick.
const PIT_TICK_DIVISOR: u16 = ((PIT_FREQUENCY_HZ + 500) / 1000) as u16;
/// PIT command port
const PIT_COMMAND_PORT: u16 = 0x43;
/// PIT channel 2 data port (used as gate timer)
const PIT_CHANNEL2_DATA_PORT: u16 = 0x42;
/// PIT channel 2 gate/speaker control port
const PIT_CHANNEL2_GATE_PORT: u16 = 0x61;
/// PIT channel 2 gate enable bit (port 0x61)
const PIT_CHANNEL2_GATE_BIT: u8 = 1 << 0;
/// PIT speaker enable bit (port 0x61) - keep cleared to avoid audible beep
const PIT_CHANNEL2_SPEAKER_BIT: u8 = 1 << 1;
/// PIT channel 2 OUT status bit (port 0x61)
const PIT_CHANNEL2_OUT_BIT: u8 = 1 << 5;
/// Calibration window length in milliseconds
const LAPIC_CALIBRATION_WINDOW_MS: u32 = 10;

/// IA32_TSC_DEADLINE MSR (Intel SDM Vol. 3A §10.5.4.1).
const IA32_TSC_DEADLINE_MSR: u32 = 0x6E0;

/// Calibrated TSC ticks per millisecond (derived alongside LAPIC calibration).
static TSC_TICKS_PER_MS: AtomicU64 = AtomicU64::new(0);
/// Whether LAPIC TSC-deadline timer mode is active across CPUs.
static TSC_DEADLINE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Whether BSP switched from PIT IRQ0 to LAPIC TSC-deadline timer mode.
static BSP_TSC_DEADLINE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Total `NO_HZ_IDLE` tickless idle entries across all CPUs.
static NOHZ_IDLE_ENTRIES: AtomicU64 = AtomicU64::new(0);
/// Total skipped 1 ms ticks saved by `NO_HZ_IDLE`.
static NOHZ_TICKS_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Per-CPU monotonic TSC anchor of the last accounted millisecond tick.
///
/// Preserves exact fractional sub-millisecond remainder across early non-timer
/// wakeups so high-frequency IPIs can never stall `TICK_COUNT` or cause slow drift.
static PER_CPU_LAST_TICK_TSC: [AtomicU64; cpu_local::MAX_CPUS] =
    [const { AtomicU64::new(0) }; cpu_local::MAX_CPUS];
/// Whether `cpu` is currently parked in tickless `NO_HZ_IDLE` (updated with `SeqCst`
/// to pair with `rcu::IDLE_EQS_CPU_MASK` for BSP/AP Dekker wakeup closure).
static PER_CPU_IN_TICKLESS: [AtomicBool; cpu_local::MAX_CPUS] =
    [const { AtomicBool::new(false) }; cpu_local::MAX_CPUS];
/// Per-CPU flag recording whether `start_lapic_timer()` actually enabled
/// LAPIC TSC-deadline mode on that CPU (checked locally via CPUID on each AP).
static PER_CPU_TSC_DEADLINE_ENABLED: [AtomicBool; cpu_local::MAX_CPUS] =
    [const { AtomicBool::new(false) }; cpu_local::MAX_CPUS];
/// Per-CPU LAPIC one-shot countdown and sub-millisecond fractional credit.
///
/// Cache-line aligned so busy sibling APs never false-share on 1 kHz ticks.
/// Mutated only by the owning CPU with local IRQs disabled.
#[repr(align(64))]
struct PerCpuOneshotState {
    armed: AtomicU32,
    frac: AtomicU32,
}

/// Per-CPU flag recording whether `start_lapic_timer()` enabled LAPIC one-shot
/// timer mode (used on non-TSC-deadline APs so idle APs enter tickless
/// `NO_HZ_IDLE` instead of firing 1 kHz periodic interrupts while halted).
static PER_CPU_LAPIC_ONESHOT_ENABLED: [AtomicBool; cpu_local::MAX_CPUS] =
    [const { AtomicBool::new(false) }; cpu_local::MAX_CPUS];
static PER_CPU_ONESHOT_STATE: [PerCpuOneshotState; cpu_local::MAX_CPUS] = [const {
    PerCpuOneshotState {
        armed: AtomicU32::new(0),
        frac: AtomicU32::new(0),
    }
}; cpu_local::MAX_CPUS];
/// Per-CPU armed `IA32_TSC_DEADLINE_MSR` target (`0` when disarmed), used so
/// nanosecond one-shot hrtimer reprogramming only shortens the hardware deadline
/// and never delays an earlier pending 1 ms tick or earlier hrtimer.
static PER_CPU_NEXT_DEADLINE_TSC: [AtomicU64; cpu_local::MAX_CPUS] =
    [const { AtomicU64::new(0) }; cpu_local::MAX_CPUS];

/// Maximum TSC cycle delta permitted for signed wrap-safe `tsc_target_earlier`
/// comparisons (`< i64::MAX / 2` so a far-future timer can never wrap past half
/// the 64-bit cycle space and compare earlier than the pending 1 ms tick).
const MAX_TSC_DEADLINE_DELTA_CYCLES: u64 = (i64::MAX as u64) >> 1;

/// Wrap-safe signed comparison returning `true` iff TSC deadline `a` is strictly
/// earlier than `b`.
#[inline]
const fn tsc_target_earlier(a: u64, b: u64) -> bool {
    (a.wrapping_sub(b) as i64) < 0
}

/// Convert `delta_ns` into TSC cycles bounded to `1..=MAX_TSC_DEADLINE_DELTA_CYCLES`
/// so adding it to `now_tsc` is always signed-safe under [`tsc_target_earlier`].
#[inline]
const fn ns_to_tsc_cycles_bounded(delta_ns: u64, tsc_per_ms: u64) -> u64 {
    if delta_ns == 0 || tsc_per_ms == 0 {
        return 1;
    }
    let raw = ns_to_tsc_cycles(delta_ns, tsc_per_ms);
    if raw == 0 {
        1
    } else if raw > MAX_TSC_DEADLINE_DELTA_CYCLES {
        MAX_TSC_DEADLINE_DELTA_CYCLES
    } else {
        raw
    }
}

#[inline]
unsafe fn write_tsc_deadline_msr(cpu: usize, target: u64) {
    let armed = if target == 0 { 1 } else { target };
    if cpu < cpu_local::MAX_CPUS {
        PER_CPU_NEXT_DEADLINE_TSC[cpu].store(armed, Ordering::Release);
    }
    wrmsr(IA32_TSC_DEADLINE_MSR, armed);
}

/// Snapshot of LAPIC TSC-deadline and `NO_HZ_IDLE` runtime telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TscDeadlineStats {
    pub supported: bool,
    pub active: bool,
    pub bsp_active: bool,
    pub tsc_ticks_per_ms: u64,
    pub nohz_idle_entries: u64,
    pub nohz_ticks_skipped: u64,
}

#[inline]
fn read_tsc_serialized() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let low: u32;
        let high: u32;
        core::arch::asm!(
            "lfence",
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nomem, nostack, preserves_flags)
        );
        ((high as u64) << 32) | (low as u64)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Return whether the CPU advertises LAPIC TSC-deadline mode (`CPUID.01H:ECX[24]`).
#[inline]
pub fn tsc_deadline_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::__cpuid(0).eax >= 1
            && (core::arch::x86_64::__cpuid(1).ecx & (1 << 24)) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Return whether LAPIC TSC-deadline mode is active.
#[inline]
pub fn tsc_deadline_active() -> bool {
    TSC_DEADLINE_ACTIVE.load(Ordering::Acquire)
}

/// Return whether the BSP uses LAPIC TSC-deadline mode (instead of legacy PIT IRQ0).
#[inline]
pub fn bsp_tsc_deadline_active() -> bool {
    BSP_TSC_DEADLINE_ACTIVE.load(Ordering::Acquire)
}

/// Return whether `cpu_id` receives vector 32 timer interrupts from LAPIC TSC-deadline.
#[inline]
pub fn cpu_uses_tsc_deadline(cpu_id: usize) -> bool {
    cpu_id < cpu_local::MAX_CPUS && PER_CPU_TSC_DEADLINE_ENABLED[cpu_id].load(Ordering::Acquire)
}

/// Return whether `cpu_id` uses LAPIC one-shot mode for timer interrupts and
/// tickless `NO_HZ_IDLE`.
#[inline]
pub fn cpu_uses_lapic_oneshot(cpu_id: usize) -> bool {
    cpu_id < cpu_local::MAX_CPUS && PER_CPU_LAPIC_ONESHOT_ENABLED[cpu_id].load(Ordering::Acquire)
}

/// Return whether `cpu_id` supports tickless `NO_HZ_IDLE` (either LAPIC
/// TSC-deadline mode or LAPIC one-shot countdown mode).
#[inline]
pub fn cpu_supports_tickless_idle(cpu_id: usize) -> bool {
    cpu_uses_tsc_deadline(cpu_id) || cpu_uses_lapic_oneshot(cpu_id)
}

/// Lock-free `SeqCst` query whether `cpu_id` is currently parked in tickless `NO_HZ_IDLE`.
#[inline]
pub fn is_cpu_in_tickless_idle(cpu_id: usize) -> bool {
    cpu_id < cpu_local::MAX_CPUS && PER_CPU_IN_TICKLESS[cpu_id].load(Ordering::SeqCst)
}

/// Return calibrated TSC ticks per millisecond (0 if uncalibrated).
#[inline]
pub fn tsc_ticks_per_ms() -> u64 {
    TSC_TICKS_PER_MS.load(Ordering::Acquire)
}

/// Return a snapshot of LAPIC TSC-deadline and `NO_HZ_IDLE` statistics.
pub fn tsc_deadline_stats() -> TscDeadlineStats {
    TscDeadlineStats {
        supported: tsc_deadline_supported(),
        active: tsc_deadline_active(),
        bsp_active: bsp_tsc_deadline_active(),
        tsc_ticks_per_ms: tsc_ticks_per_ms(),
        nohz_idle_entries: NOHZ_IDLE_ENTRIES.load(Ordering::Acquire),
        nohz_ticks_skipped: NOHZ_TICKS_SKIPPED.load(Ordering::Acquire),
    }
}

/// Compute TSC cycles for `delta_ns` nanoseconds using calibrated `tsc_per_ms`.
#[inline]
pub const fn ns_to_tsc_cycles(delta_ns: u64, tsc_per_ms: u64) -> u64 {
    if tsc_per_ms == 0 || delta_ns == 0 {
        return 0;
    }
    let cycles = ((delta_ns as u128).saturating_mul(tsc_per_ms as u128)) / 1_000_000u128;
    if cycles == 0 {
        1
    } else if cycles > u64::MAX as u128 {
        u64::MAX
    } else {
        cycles as u64
    }
}

/// Convert `delta_ns` into LAPIC one-shot counts using calibrated
/// `init_count_per_ms`, saturated to `u32::MAX`.
#[inline]
const fn ns_to_lapic_oneshot_counts(delta_ns: u64, init_count_per_ms: u32) -> u32 {
    if init_count_per_ms == 0 || delta_ns == 0 {
        return 0;
    }
    let counts = ((delta_ns as u128).saturating_mul(init_count_per_ms as u128)) / 1_000_000u128;
    if counts == 0 {
        1
    } else if counts > u32::MAX as u128 {
        u32::MAX
    } else {
        counts as u32
    }
}

/// Compute `(whole_ms, new_frac_counts, next_1ms_counts)` from an elapsed
/// LAPIC one-shot interval while preserving sub-millisecond fractional credit.
#[inline]
const fn lapic_oneshot_elapsed(
    armed: u32,
    remaining: u32,
    frac: u32,
    init_count: u32,
) -> (u64, u32, u32) {
    let unit = if init_count == 0 { 1 } else { init_count };
    let elapsed = armed.saturating_sub(remaining) as u64;
    let total = (frac as u64).saturating_add(elapsed);
    let whole_ms = total / (unit as u64);
    let new_frac = (total % (unit as u64)) as u32;
    let rem_to_tick = unit.saturating_sub(new_frac);
    let next_1ms = if rem_to_tick == 0 { 1 } else { rem_to_tick };
    (whole_ms, new_frac, next_1ms)
}

/// Outcome of attempting to enter LAPIC one-shot `NO_HZ_IDLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OneshotEnterAction {
    /// Prior 1 ms countdown already expired into `IRR[0x20]`; do not touch hardware.
    RefusePendingIrq,
    /// Active+idle elapsed counts already reached 1 ms; arm immediate 1-count tick.
    RefuseOverdue { write_init: u32 },
    /// Requested tickless duration is not longer than a 1 ms tick; keep current timer.
    RefuseTooShort,
    /// Enter tickless idle with updated fractional credit and multi-ms `TIMER_INIT`.
    Enter { new_frac: u32, target: u32 },
}

/// Outcome of handling a LAPIC one-shot vector `0x20` interrupt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OneshotIrqAction {
    /// Stale `IRR[0x20]` delivered after `exit_tickless_idle` already accounted
    /// the expired countdown and armed a fresh countdown (`cur_rem > 0`); leave
    /// hardware and state untouched and account `0` scheduler ticks.
    IgnoreStale,
    /// Account `delta_ticks` (and `skipped_ticks` for `NOHZ_TICKS_SKIPPED`),
    /// update fractional credit, and re-arm `TIMER_INIT = write_init`.
    Account {
        delta_ticks: u64,
        skipped_ticks: u64,
        new_frac: u32,
        write_init: u32,
    },
}

/// Pure transition for LAPIC one-shot tickless idle entry (`IF=0`).
#[inline]
const fn oneshot_enter_tickless(
    prev_armed: u32,
    frac: u32,
    cur_rem: u32,
    delta_ns: u64,
    init_count: u32,
) -> OneshotEnterAction {
    if init_count == 0 || delta_ns < 2_000_000 {
        return OneshotEnterAction::RefuseTooShort;
    }
    if cur_rem == 0 {
        return OneshotEnterAction::RefusePendingIrq;
    }
    let pre_elapsed = prev_armed.saturating_sub(cur_rem);
    let clamped_frac = if frac < init_count {
        frac
    } else {
        init_count - 1
    };
    let effective_frac = (clamped_frac as u64).saturating_add(pre_elapsed as u64);
    if effective_frac >= init_count as u64 {
        return OneshotEnterAction::RefuseOverdue { write_init: 1 };
    }
    let raw_target = ns_to_lapic_oneshot_counts(delta_ns, init_count);
    let eff_frac_u32 = effective_frac as u32;
    let target = raw_target.saturating_sub(eff_frac_u32);
    if target <= init_count {
        return OneshotEnterAction::RefuseTooShort;
    }
    OneshotEnterAction::Enter {
        new_frac: eff_frac_u32,
        target,
    }
}

/// Pure transition for LAPIC one-shot early non-timer idle exit (`IF=0`).
/// Returns `(whole_ms, skipped_ticks, new_frac, next_1ms_counts)`.
#[inline]
const fn oneshot_exit_tickless(
    armed: u32,
    frac: u32,
    cur_rem: u32,
    init_count: u32,
) -> (u64, u64, u32, u32) {
    let (whole_ms, new_frac, next_1ms) = lapic_oneshot_elapsed(armed, cur_rem, frac, init_count);
    let skipped = whole_ms.saturating_sub(1);
    (whole_ms, skipped, new_frac, next_1ms)
}

/// Pure transition for LAPIC one-shot timer IRQ (`IF=0`).
///
/// Uses the LAPIC one-shot hardware invariant (`TIMER_CURRENT` stops at `0` on
/// expiry and only becomes `> 0` after software writes a fresh `TIMER_INIT`)
/// to distinguish real expirations from stale `IRR[0x20]` deliveries across
/// both `exit_tickless_idle` and `enter_tickless_idle` boundaries while
/// preserving sub-millisecond fractional credit across non-integral deadlines.
#[inline]
const fn oneshot_timer_irq(
    was_tickless: bool,
    armed: u32,
    frac: u32,
    cur_rem: u32,
    init_count: u32,
) -> OneshotIrqAction {
    let unit = if init_count == 0 { 1 } else { init_count };
    if !was_tickless {
        if cur_rem > 0 {
            // `exit_tickless_idle` already accounted the prior countdown and
            // programmed a new countdown that has not yet expired.
            return OneshotIrqAction::IgnoreStale;
        }
        let (whole_ms, new_frac, next_1ms) = lapic_oneshot_elapsed(armed, 0, frac, unit);
        if whole_ms >= 1 {
            return OneshotIrqAction::Account {
                delta_ticks: whole_ms,
                skipped_ticks: 0,
                new_frac,
                write_init: next_1ms,
            };
        }
        return OneshotIrqAction::Account {
            delta_ticks: 1,
            skipped_ticks: 0,
            new_frac: 0,
            write_init: unit,
        };
    }

    if cur_rem == 0 {
        // Normal tickless expiration: preserve sub-millisecond fractional credit
        // and align the next 1 ms countdown (zero drift on non-integral deadlines).
        let (whole_ms, new_frac, next_1ms) = lapic_oneshot_elapsed(armed, 0, frac, unit);
        let delta_ticks = if whole_ms == 0 { 1 } else { whole_ms };
        return OneshotIrqAction::Account {
            delta_ticks,
            skipped_ticks: delta_ticks.saturating_sub(1),
            new_frac,
            write_init: next_1ms,
        };
    }

    // Entry-side stale `IRR[0x20]` race: the prior 1 ms countdown expired into
    // `IRR[0x20]` between `lapic_read(TIMER_CURRENT)` and `lapic_write(TIMER_INIT)`
    // in `enter_tickless_idle`. Credit that completed 1 ms tick plus any counts
    // elapsed on the newly armed countdown and re-arm 1 ms cleanly.
    let (extra_ms, new_frac, next_1ms) = lapic_oneshot_elapsed(armed, cur_rem, 0, unit);
    let delta_ticks = 1u64.saturating_add(extra_ms);
    OneshotIrqAction::Account {
        delta_ticks,
        skipped_ticks: delta_ticks.saturating_sub(1),
        new_frac,
        write_init: next_1ms,
    }
}

/// Enter tickless `NO_HZ_IDLE` on `cpu` with local IRQs disabled right before `sti; hlt`.
///
/// On TSC-deadline CPUs, refuses entry if `now_tsc - PER_CPU_LAST_TICK_TSC[cpu] >= tsc_per_ms`
/// so an overdue tick fires immediately even under continuous sub-millisecond IPIs,
/// otherwise programs `IA32_TSC_DEADLINE` relative to the monotonic anchor.
/// On non-TSC-deadline APs running LAPIC one-shot mode, programs `TIMER_INIT`
/// for the requested multi-millisecond idle sleep while preserving sub-millisecond
/// fractional credit across early non-timer wakeups.
/// Publishes `PER_CPU_IN_TICKLESS[cpu] = true` with `SeqCst`.
pub fn enter_tickless_idle(cpu: usize, delta_ns: u64) -> bool {
    if cpu >= cpu_local::MAX_CPUS || delta_ns < 2_000_000 {
        return false;
    }
    if cpu_uses_lapic_oneshot(cpu) {
        let init_count = LAPIC_TIMER_INIT_COUNT.load(Ordering::Acquire);
        let state = &PER_CPU_ONESHOT_STATE[cpu];
        let cur_rem = unsafe { lapic_read(lapic::TIMER_CURRENT) };
        let prev_armed = state.armed.load(Ordering::Relaxed);
        let frac = state.frac.load(Ordering::Relaxed);
        match oneshot_enter_tickless(prev_armed, frac, cur_rem, delta_ns, init_count) {
            OneshotEnterAction::RefusePendingIrq | OneshotEnterAction::RefuseTooShort => {
                return false;
            }
            OneshotEnterAction::RefuseOverdue { write_init } => {
                state.armed.store(write_init, Ordering::Relaxed);
                unsafe {
                    lapic_write(lapic::TIMER_INIT, write_init);
                }
                return false;
            }
            OneshotEnterAction::Enter { new_frac, target } => {
                state.frac.store(new_frac, Ordering::Relaxed);
                state.armed.store(target, Ordering::Relaxed);
                PER_CPU_IN_TICKLESS[cpu].store(true, Ordering::SeqCst);
                unsafe {
                    lapic_write(lapic::TIMER_INIT, target);
                }
                // lint-fetch-add: allow (monotonic telemetry counter)
                NOHZ_IDLE_ENTRIES.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
    }
    if !cpu_uses_tsc_deadline(cpu) {
        return false;
    }
    let tsc_per_ms = TSC_TICKS_PER_MS.load(Ordering::Acquire);
    if tsc_per_ms == 0 {
        return false;
    }
    let delta_cycles = ns_to_tsc_cycles(delta_ns, tsc_per_ms);
    if delta_cycles <= tsc_per_ms {
        return false;
    }
    let now_tsc = read_tsc_serialized().max(1);
    let mut last_tick = PER_CPU_LAST_TICK_TSC[cpu].load(Ordering::Acquire);
    if last_tick == 0 {
        last_tick = now_tsc;
        PER_CPU_LAST_TICK_TSC[cpu].store(last_tick, Ordering::Release);
    }
    if now_tsc.wrapping_sub(last_tick) >= tsc_per_ms {
        // A millisecond tick is already due: refuse tickless suppression and
        // fire an immediate timer interrupt so `TICK_COUNT` and RCU never stall.
        let immediate = now_tsc.wrapping_add(1);
        unsafe {
            write_tsc_deadline_msr(cpu, immediate);
        }
        return false;
    }
    // Align deadline to monotonic tick anchor (`last_tick + delta_cycles > now_tsc`).
    let target = last_tick.wrapping_add(delta_cycles);
    PER_CPU_IN_TICKLESS[cpu].store(true, Ordering::SeqCst);
    unsafe {
        write_tsc_deadline_msr(cpu, target);
    }
    // lint-fetch-add: allow (monotonic telemetry counter)
    NOHZ_IDLE_ENTRIES.fetch_add(1, Ordering::Relaxed);
    true
}

/// Exit tickless `NO_HZ_IDLE` on `cpu` after `hlt` returns (local IRQs masked).
///
/// If a non-timer IRQ (e.g., Reschedule IPI, keyboard) woke this CPU early before
/// the programmed tickless deadline fired, accounts whole elapsed milliseconds
/// (preserving exact fractional remainder), re-arms the next 1 ms tick, and
/// returns elapsed milliseconds for BSP `TICK_COUNT` / idle-tick catch-up.
/// Returns `0` if the timer IRQ already handled wakeup.
pub fn exit_tickless_idle(cpu: usize) -> u64 {
    if cpu >= cpu_local::MAX_CPUS {
        return 0;
    }
    if !PER_CPU_IN_TICKLESS[cpu].swap(false, Ordering::SeqCst) {
        // Timer IRQ already exited tickless idle, advanced anchor, and re-armed 1 ms.
        return 0;
    }
    if cpu_uses_lapic_oneshot(cpu) {
        let init_count = LAPIC_TIMER_INIT_COUNT.load(Ordering::Acquire).max(1);
        let state = &PER_CPU_ONESHOT_STATE[cpu];
        let armed = state.armed.load(Ordering::Relaxed);
        let rem = unsafe { lapic_read(lapic::TIMER_CURRENT) };
        let frac = state.frac.load(Ordering::Relaxed);
        let (whole_ms, skipped, new_frac, next_1ms) =
            oneshot_exit_tickless(armed, frac, rem, init_count);
        state.frac.store(new_frac, Ordering::Relaxed);
        state.armed.store(next_1ms, Ordering::Relaxed);
        unsafe {
            lapic_write(lapic::TIMER_INIT, next_1ms);
        }
        if skipped > 0 {
            // lint-fetch-add: allow (monotonic telemetry counter)
            NOHZ_TICKS_SKIPPED.fetch_add(skipped, Ordering::Relaxed);
        }
        return whole_ms;
    }
    let tsc_per_ms = TSC_TICKS_PER_MS.load(Ordering::Acquire);
    let now_tsc = read_tsc_serialized().max(1);
    let mut last_tick = PER_CPU_LAST_TICK_TSC[cpu].load(Ordering::Acquire);
    let mut elapsed_ms = 0u64;
    if tsc_per_ms > 0 {
        if last_tick == 0 {
            last_tick = now_tsc;
            PER_CPU_LAST_TICK_TSC[cpu].store(last_tick, Ordering::Release);
        } else {
            let whole_ms = now_tsc.wrapping_sub(last_tick) / tsc_per_ms;
            if whole_ms > 0 {
                last_tick = last_tick.wrapping_add(whole_ms.wrapping_mul(tsc_per_ms));
                PER_CPU_LAST_TICK_TSC[cpu].store(last_tick, Ordering::Release);
                elapsed_ms = whole_ms;
                if whole_ms > 1 {
                    // lint-fetch-add: allow (monotonic telemetry counter)
                    NOHZ_TICKS_SKIPPED.fetch_add(whole_ms - 1, Ordering::Relaxed);
                }
            }
        }
        if cpu_uses_tsc_deadline(cpu) {
            // Re-arm relative to monotonic `last_tick + tsc_per_ms` so sub-ms
            // wakeups never discard fractional elapsed time.
            let target = last_tick.wrapping_add(tsc_per_ms);
            unsafe {
                write_tsc_deadline_msr(cpu, target);
            }
        }
    }
    elapsed_ms
}

/// Handle a LAPIC one-shot timer interrupt on `cpu`: exits tickless idle if
/// active, suppresses stale `IRR[0x20]` deliveries already accounted by
/// `exit_tickless_idle` (`delta_ticks == 0`), preserves sub-millisecond
/// fractional credit on non-integral deadlines, and re-arms the next 1 ms tick.
#[inline]
pub fn on_lapic_oneshot_timer_irq(cpu: usize) -> u64 {
    let init_count = LAPIC_TIMER_INIT_COUNT.load(Ordering::Acquire).max(1);
    if cpu >= cpu_local::MAX_CPUS {
        unsafe {
            lapic_write(lapic::TIMER_INIT, init_count);
        }
        return 1;
    }
    let state = &PER_CPU_ONESHOT_STATE[cpu];
    let was_tickless = PER_CPU_IN_TICKLESS[cpu].swap(false, Ordering::SeqCst);
    let armed = state.armed.load(Ordering::Relaxed);
    let frac = state.frac.load(Ordering::Relaxed);
    let cur_rem = unsafe { lapic_read(lapic::TIMER_CURRENT) };
    match oneshot_timer_irq(was_tickless, armed, frac, cur_rem, init_count) {
        OneshotIrqAction::IgnoreStale => 0,
        OneshotIrqAction::Account {
            delta_ticks,
            skipped_ticks,
            new_frac,
            write_init,
        } => {
            if skipped_ticks > 0 {
                // lint-fetch-add: allow (monotonic telemetry counter)
                NOHZ_TICKS_SKIPPED.fetch_add(skipped_ticks, Ordering::Relaxed);
            }
            if frac != new_frac {
                state.frac.store(new_frac, Ordering::Relaxed);
            }
            if armed != write_init {
                state.armed.store(write_init, Ordering::Relaxed);
            }
            unsafe {
                lapic_write(lapic::TIMER_INIT, write_init);
            }
            delta_ticks
        }
    }
}

/// Program the local CPU's LAPIC TSC-deadline one-shot timer to fire no later
/// than `delta_ns` nanoseconds from now.
///
/// Must be called on `cpu` with local IRQs disabled. Only shortens an already
/// armed deadline (never pushes back an earlier pending 1 ms tick or earlier
/// hrtimer). Returns `true` if `IA32_TSC_DEADLINE_MSR` was reprogrammed.
pub fn program_tsc_deadline_oneshot_ns(cpu: usize, delta_ns: u64) -> bool {
    if cpu >= cpu_local::MAX_CPUS || !cpu_uses_tsc_deadline(cpu) {
        return false;
    }
    let tsc_per_ms = TSC_TICKS_PER_MS.load(Ordering::Acquire);
    if tsc_per_ms == 0 {
        return false;
    }
    let now_tsc = read_tsc_serialized().max(1);
    let delta_cycles = ns_to_tsc_cycles_bounded(delta_ns, tsc_per_ms);
    let want_tsc = now_tsc.wrapping_add(delta_cycles);
    let cur_armed = PER_CPU_NEXT_DEADLINE_TSC[cpu].load(Ordering::Acquire);
    if cur_armed == 0 || tsc_target_earlier(want_tsc, cur_armed) {
        unsafe {
            write_tsc_deadline_msr(cpu, want_tsc);
        }
        return true;
    }
    false
}

/// Handle a LAPIC TSC-deadline timer interrupt on `cpu`: exits tickless idle if
/// active, computes exact elapsed millisecond ticks from `PER_CPU_LAST_TICK_TSC[cpu]`
/// (returning `0` when a sub-millisecond hrtimer fired before the next 1 ms boundary),
/// preserves fractional remainder, and re-arms `IA32_TSC_DEADLINE_MSR` to the
/// earlier of the next 1 ms tick and `next_hrtimer_delta_ns`.
#[inline]
pub fn on_tsc_deadline_timer_irq_with_hrtimer(
    cpu: usize,
    next_hrtimer_delta_ns: Option<u64>,
) -> u64 {
    let tsc_per_ms = TSC_TICKS_PER_MS.load(Ordering::Acquire);
    let now_tsc = read_tsc_serialized().max(1);
    let mut delta_ticks = 1u64;
    let mut next_target = now_tsc.wrapping_add(tsc_per_ms.max(1));

    if cpu < cpu_local::MAX_CPUS {
        let was_tickless = PER_CPU_IN_TICKLESS[cpu].swap(false, Ordering::SeqCst);
        if tsc_per_ms > 0 {
            let last_tick = PER_CPU_LAST_TICK_TSC[cpu].load(Ordering::Acquire);
            if last_tick != 0 {
                let whole_ms = now_tsc.wrapping_sub(last_tick) / tsc_per_ms;
                if whole_ms >= 1 {
                    let new_last = last_tick.wrapping_add(whole_ms.wrapping_mul(tsc_per_ms));
                    PER_CPU_LAST_TICK_TSC[cpu].store(new_last, Ordering::Release);
                    delta_ticks = whole_ms;
                    if was_tickless && whole_ms > 1 {
                        // lint-fetch-add: allow (monotonic telemetry counter)
                        NOHZ_TICKS_SKIPPED.fetch_add(whole_ms - 1, Ordering::Relaxed);
                    }
                    next_target = new_last.wrapping_add(tsc_per_ms);
                } else {
                    // Sub-millisecond hrtimer IRQ fired before the next 1 ms tick boundary:
                    // preserve `PER_CPU_LAST_TICK_TSC[cpu]` intact so 1000 Hz `TICK_COUNT`
                    // stays phase-locked and do not advance jiffies prematurely.
                    delta_ticks = 0;
                    next_target = last_tick.wrapping_add(tsc_per_ms);
                }
            } else {
                PER_CPU_LAST_TICK_TSC[cpu].store(now_tsc, Ordering::Release);
                next_target = now_tsc.wrapping_add(tsc_per_ms);
            }
        }
    }
    if tsc_per_ms > 0 {
        if let Some(hr_delta_ns) = next_hrtimer_delta_ns {
            let hr_cycles = ns_to_tsc_cycles_bounded(hr_delta_ns, tsc_per_ms);
            let hr_target = now_tsc.wrapping_add(hr_cycles);
            if tsc_target_earlier(hr_target, next_target) {
                next_target = hr_target;
            }
        }
        unsafe {
            write_tsc_deadline_msr(cpu, next_target);
        }
    }
    delta_ticks
}

/// Handle a LAPIC TSC-deadline timer interrupt on `cpu` without hrtimer narrowing.
#[inline]
pub fn on_tsc_deadline_timer_irq(cpu: usize) -> u64 {
    on_tsc_deadline_timer_irq_with_hrtimer(cpu, None)
}

/// Establish the BSP's nominal millisecond tick independently of firmware.
///
/// When LAPIC TSC-deadline mode is supported and calibrated (`CPUID.01H:ECX[24]`),
/// masks legacy 8259 PIC IRQ0 and switches the BSP to LAPIC TSC-deadline mode
/// (enabling tickless `NO_HZ_IDLE`). Otherwise programs PIT channel 0 at 1000 Hz
/// via IRQ0 -> PIC -> BSP LINT0 (ExtINT) with BSP `LVT_TIMER` masked.
///
/// # Safety
/// Call once on the BSP during boot, right before enabling interrupts.
/// The caller must have exclusive access to the PIT command/data ports.
pub unsafe fn init_bsp_tick() {
    assert!(
        !x86_64::instructions::interrupts::are_enabled(),
        "init_bsp_tick: interrupts must be disabled"
    );
    if tsc_deadline_active() && tsc_deadline_supported() {
        // Quiesce PIT channel 0 (mode 0 one-shot, count 0) and mask 8259 PIC
        // IRQ0 (bit 0 of port 0x21) so legacy PIT no longer toggles or wakes BSP,
        // preserving IRQ1 (keyboard) and IRQ4 (COM1).
        let mut command = PortWriteOnly::<u8>::new(PIT_COMMAND_PORT);
        let mut channel0 = PortWriteOnly::<u8>::new(PIT_CHANNEL0_DATA_PORT);
        command.write(0x30);
        channel0.write(0);
        channel0.write(0);

        let mut pic1_data = Port::<u8>::new(0x21);
        let mask = pic1_data.read();
        pic1_data.write(mask | 0x01);
        BSP_TSC_DEADLINE_ACTIVE.store(true, Ordering::Release);
        start_lapic_timer();
        klog_always!(
            "[BSP-TIMER] LAPIC TSC-deadline active (tsc_per_ms={}, NO_HZ_IDLE enabled)",
            tsc_ticks_per_ms()
        );
        return;
    }

    let mut command = PortWriteOnly::<u8>::new(PIT_COMMAND_PORT);
    let mut channel0 = PortWriteOnly::<u8>::new(PIT_CHANNEL0_DATA_PORT);
    // Channel 0, low byte then high byte, mode 3 periodic, binary counter.
    command.write(0x36);
    channel0.write(PIT_TICK_DIVISOR as u8);
    channel0.write((PIT_TICK_DIVISOR >> 8) as u8);
    // Unmask 8259 PIC IRQ0 now that PIT channel 0 is programmed right before `sti`.
    let mut pic1_data = Port::<u8>::new(0x21);
    let mask = pic1_data.read();
    pic1_data.write(mask & !0x01);
    klog_always!(
        "[BSP-TIMER] PIT channel 0: divisor={}, nominal_hz=1000",
        PIT_TICK_DIVISOR
    );
}

// ============================================================================
// LAPIC Operations (xAPIC MMIO + x2APIC MSR)
// ============================================================================

/// IA32_APIC_BASE architectural MSR address.
const IA32_APIC_BASE_MSR: u32 = 0x1B;
/// IA32_APIC_BASE bit 10: x2APIC Mode Enable (EXTD).
const APIC_BASE_EXTD_BIT: u64 = 1 << 10;
/// IA32_APIC_BASE bit 11: APIC Global Enable (EN).
const APIC_BASE_EN_BIT: u64 = 1 << 11;
/// Base MSR address for x2APIC register space (Intel SDM Vol. 3A §10.12.1.2).
pub const X2APIC_MSR_BASE: u32 = 0x800;
/// Maximum xAPIC register offset mapped into the x2APIC MSR range (`0x800..=0x83F`).
const X2APIC_MAX_OFFSET: u32 = 0x3F0;

/// Convert a 16-byte-aligned xAPIC MMIO register offset into its x2APIC MSR
/// address (`0x800 + (offset >> 4)`).
#[inline]
pub const fn x2apic_msr_for_offset(reg: u32) -> u32 {
    debug_assert!((reg & 0xF) == 0 && reg <= X2APIC_MAX_OFFSET);
    X2APIC_MSR_BASE + (reg >> 4)
}

/// Encode one physical xAPIC destination before touching the split ICR.
/// Reject both broadcast and IDs that would be truncated by the shift.
#[inline]
fn encode_xapic_icr_high(dest_lapic_id: u32) -> u32 {
    assert!(
        cpu_local::is_unicast_lapic_id(dest_lapic_id, false),
        "invalid xAPIC unicast ID {}",
        dest_lapic_id
    );
    dest_lapic_id << 24
}

/// Encode a 64-bit `IA32_X2APIC_ICR` (`MSR 0x830`) value from the 32-bit
/// destination APIC ID (bits 63:32) and 32-bit ICR command word (bits 31:0).
#[inline]
pub const fn encode_x2apic_icr(dest_lapic_id: u32, icr_low: u32) -> u64 {
    ((dest_lapic_id as u64) << 32) | (icr_low as u64)
}

/// Extract the hardware LAPIC ID from a raw ID register value in either x2APIC
/// (full 32-bit MSR `0x802`) or legacy xAPIC (bits 31:24 of MMIO `0x020`) mode.
#[inline]
pub const fn decode_lapic_id(raw: u32, x2apic: bool) -> u32 {
    if x2apic {
        raw
    } else {
        (raw >> 24) & 0xFF
    }
}

/// Return whether the current CPU advertises x2APIC support (`CPUID.01H:ECX[21]`).
#[inline]
pub fn x2apic_supported() -> bool {
    // SAFETY: CPUID leaves 0 and 1 exist on every x86_64 processor.
    unsafe {
        core::arch::x86_64::__cpuid(0).eax >= 1
            && (core::arch::x86_64::__cpuid(1).ecx & (1 << 21)) != 0
    }
}

/// Return whether the platform Local APIC is currently operating in x2APIC mode.
#[inline]
pub fn x2apic_enabled() -> bool {
    cpu_local::x2apic_active()
}

#[inline]
unsafe fn rdmsr(msr: u32) -> u64 {
    let low: u32;
    let high: u32;
    core::arch::asm!(
        "rdmsr",
        in("ecx") msr,
        out("eax") low,
        out("edx") high,
        options(nomem, nostack, preserves_flags)
    );
    ((high as u64) << 32) | (low as u64)
}

#[inline]
unsafe fn wrmsr(msr: u32, value: u64) {
    core::arch::asm!(
        "wrmsr",
        in("ecx") msr,
        in("eax") value as u32,
        in("edx") (value >> 32) as u32,
        options(nomem, nostack, preserves_flags)
    );
}

/// Write the 64-bit `IA32_X2APIC_ICR` MSR (`0x830`).
///
/// Intel SDM Vol. 3A §12.12.3: unlike uncacheable xAPIC MMIO writes, `WRMSR`
/// to `IA32_X2APIC_ICR` is non-serializing with respect to prior WB memory
/// stores. Execute `MFENCE; LFENCE` immediately before `WRMSR` (without
/// `nomem`, acting as a full compiler memory barrier as well) so all
/// mailbox/trampoline/need_resched stores are globally visible and serialized
/// before the IPI reaches its target CPU.
#[inline]
unsafe fn x2apic_write_icr(dest_lapic_id: u32, icr_low: u32) {
    assert!(
        cpu_local::is_unicast_lapic_id(dest_lapic_id, true),
        "invalid x2APIC unicast ID {}",
        dest_lapic_id
    );
    let msr = x2apic_msr_for_offset(lapic::ICR_LOW);
    let value = encode_x2apic_icr(dest_lapic_id, icr_low);
    core::arch::asm!(
        "mfence",
        "lfence",
        "wrmsr",
        in("ecx") msr,
        in("eax") value as u32,
        in("edx") (value >> 32) as u32,
        options(nostack, preserves_flags)
    );
}

/// Read a LAPIC register
///
/// # Safety
///
/// The LAPIC must be mapped at the stored base address (xAPIC) or enabled in
/// x2APIC mode (`reg` must be a valid readable x2APIC register).
#[inline]
pub unsafe fn lapic_read(reg: u32) -> u32 {
    if cpu_local::x2apic_active() {
        debug_assert!(
            reg != lapic::DFR && reg != lapic::ICR_HIGH,
            "x2APIC does not support reading offset {:#x}",
            reg
        );
        return rdmsr(x2apic_msr_for_offset(reg)) as u32;
    }
    // read through the single authoritative base in `cpu_local`.
    let base = cpu_local::lapic_mmio_base();
    let addr = (base + reg as u64) as *const u32;
    read_volatile(addr)
}

/// Write to a LAPIC register
///
/// # Safety
///
/// The LAPIC must be mapped at the stored base address (xAPIC) or enabled in
/// x2APIC mode (`reg` must be a valid writable 32-bit x2APIC register).
#[inline]
pub unsafe fn lapic_write(reg: u32, value: u32) {
    if cpu_local::x2apic_active() {
        debug_assert!(
            reg != lapic::DFR && reg != lapic::LDR && reg != lapic::ICR_HIGH,
            "x2APIC does not support writing offset {:#x}",
            reg
        );
        wrmsr(x2apic_msr_for_offset(reg), value as u64);
        return;
    }
    // write through the single authoritative base in `cpu_local`.
    let base = cpu_local::lapic_mmio_base();
    let addr = (base + reg as u64) as *mut u32;
    write_volatile(addr, value);
}

/// Get the current CPU's LAPIC ID
///
/// # Safety
///
/// LAPIC must be initialized (and in x2APIC mode on this CPU whenever
/// `cpu_local::x2apic_active()` is true).
#[inline]
pub unsafe fn lapic_id() -> u32 {
    let x2apic = cpu_local::x2apic_active();
    decode_lapic_id(lapic_read(lapic::ID), x2apic)
}

/// Send End of Interrupt to LAPIC
///
/// This must be called at the end of interrupt handlers for
/// LAPIC-routed interrupts.
///
/// # Safety
///
/// Must be called in interrupt context after handling the interrupt.
#[inline]
pub unsafe fn lapic_eoi() {
    if cpu_local::x2apic_active() {
        wrmsr(x2apic_msr_for_offset(lapic::EOI), 0);
    } else {
        let base = cpu_local::lapic_mmio_base();
        let addr = (base + lapic::EOI as u64) as *mut u32;
        write_volatile(addr, 0);
    }
}

/// Pure helper: compute `(register_offset, bit_mask)` in the LAPIC 256-bit
/// In-Service Register (`ISR_BASE..=ISR_BASE+0x70`) for `vector`.
#[inline]
pub const fn lapic_isr_offset_and_mask(vector: u8) -> (u32, u32) {
    let reg = lapic::ISR_BASE + (((vector as u32) >> 5) * 0x10);
    let mask = 1u32 << (vector & 31);
    (reg, mask)
}

/// Pure helper: given the 8 LAPIC ISR words (`ISR[0]` = vectors 0..31 through
/// `ISR[7]` = vectors 224..255), return the highest vector `>= 32` currently
/// marked in-service, or `None` if no external vector is in-service.
#[inline]
pub const fn highest_in_service_vector_from_isr(isr_words: &[u32; 8]) -> Option<u8> {
    let mut idx = 7usize;
    while idx >= 1 {
        let word = isr_words[idx];
        if word != 0 {
            let bit = 31 - word.leading_zeros();
            return Some(((idx as u32) * 32 + bit) as u8);
        }
        idx -= 1;
    }
    None
}

/// Return `true` iff the Local APIC is initialized and its In-Service Register
/// bit for `vector` is currently set.
///
/// # Safety
///
/// Reads LAPIC MMIO or x2APIC ISR MSR; must run at CPL0.
#[inline]
pub unsafe fn lapic_is_vector_in_service(vector: u8) -> bool {
    if !lapic_initialized() {
        return false;
    }
    let (reg, mask) = lapic_isr_offset_and_mask(vector);
    (lapic_read(reg) & mask) != 0
}

/// Return the highest external interrupt vector (`32..=255`) currently marked
/// in-service in the Local APIC ISR, or `None` if LAPIC is uninitialized or
/// has no external vector in-service (e.g. spurious or software `INT n`).
///
/// # Safety
///
/// Reads LAPIC MMIO or x2APIC ISR MSRs; must run at CPL0.
#[inline]
pub unsafe fn lapic_highest_in_service_vector() -> Option<u8> {
    if !lapic_initialized() {
        return None;
    }
    let mut words = [0u32; 8];
    let mut idx = 7usize;
    while idx >= 1 {
        words[idx] = lapic_read(lapic::ISR_BASE + (idx as u32) * 0x10);
        if words[idx] != 0 {
            return highest_in_service_vector_from_isr(&words);
        }
        idx -= 1;
    }
    None
}

// ============================================================================
// LAPIC Timer Functions
// ============================================================================

/// Set the calibrated LAPIC timer initial count.
///
/// This value is shared across all CPUs. Call this on the BSP after
/// calibrating against the PIT or another known time source, before
/// starting APs.
///
/// # Arguments
///
/// * `count` - The timer initial count for ~1kHz ticks. If 0, uses default.
pub fn set_lapic_timer_init_count(count: u32) {
    let value = if count == 0 {
        LAPIC_TIMER_DEFAULT_INIT_COUNT
    } else {
        count
    };
    LAPIC_TIMER_INIT_COUNT.store(value, Ordering::Relaxed);
}

/// Get the current LAPIC timer initial count setting.
#[inline]
pub fn get_lapic_timer_init_count() -> u32 {
    LAPIC_TIMER_INIT_COUNT.load(Ordering::Relaxed)
}

/// Calibrate LAPIC timer against PIT channel 2 or HPET (if available).
///
/// HPET: First attempts HPET-based calibration for higher precision.
/// Falls back to PIT channel 2 calibration if HPET is unavailable.
///
/// Programs the reference timer for a fixed window, measures the LAPIC timer
/// decrement over that period, and derives an initial count that yields
/// ~1kHz ticks with a divide-by-16 configuration.
///
/// Returns the calibrated initial count on success and leaves the shared
/// `LAPIC_TIMER_INIT_COUNT` updated. On failure, the previous value is left
/// intact and an error is returned.
///
/// # Safety
///
/// - LAPIC must be initialized
/// - Should be called only on BSP before starting APs
/// - Interrupts MUST be disabled during calibration (enforced by assertion)
///
/// # Panics
///
/// Panics if called with interrupts enabled.
pub unsafe fn calibrate_lapic_timer() -> Result<u32, &'static str> {
    // Assert interrupts are disabled to prevent measurement skew.
    // If an IRQ fires during calibration, the measured LAPIC frequency would
    // be lower than actual, causing timer ticks to fire too slowly.
    assert!(
        !x86_64::instructions::interrupts::are_enabled(),
        "calibrate_lapic_timer: interrupts must be disabled"
    );

    if !lapic_initialized() {
        klog!(Warn, "[APIC] calibrate_lapic_timer: LAPIC not initialized");
        return Err("lapic not initialized");
    }

    // HPET: Prefer HPET-based calibration for higher precision
    let res = if let Some(result) = calibrate_with_hpet() {
        Ok(result)
    } else {
        // Fallback to PIT-based calibration
        calibrate_with_pit()
    };

    if res.is_ok() && tsc_deadline_supported() && TSC_TICKS_PER_MS.load(Ordering::Acquire) >= 1_000
    {
        TSC_DEADLINE_ACTIVE.store(true, Ordering::Release);
        klog_always!(
            "[APIC] TSC-deadline mode enabled (CPUID.01H:ECX[24]=1, tsc_per_ms={})",
            TSC_TICKS_PER_MS.load(Ordering::Acquire)
        );
    }

    res
}

#[inline]
fn hpet_elapsed_ticks(now: u64, start: u64, counter_64bit: bool) -> u64 {
    if counter_64bit {
        now.wrapping_sub(start)
    } else {
        (now as u32).wrapping_sub(start as u32) as u64
    }
}

#[inline]
fn median3(mut a: u64, mut b: u64, mut c: u64) -> u64 {
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    if b > c {
        core::mem::swap(&mut b, &mut c);
    }
    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    b
}

/// HPET: Calibrate LAPIC timer and TSC frequency using HPET as the reference clock.
///
/// Computes ticks/ms from the ACTUAL elapsed HPET counter delta (respecting
/// 32-bit vs 64-bit HPET wrap) across 3 bracketed trials and takes the median,
/// preventing host vCPU preemption skew from miscalibrating `TSC_TICKS_PER_MS`
/// or `LAPIC_TIMER_INIT_COUNT`.
///
/// # Safety
///
/// LAPIC must be initialized and interrupts must be disabled.
unsafe fn calibrate_with_hpet() -> Option<u32> {
    use crate::hpet;

    let info = hpet::info()?;
    if info.frequency_hz == 0 {
        return None;
    }

    let window_ms = LAPIC_CALIBRATION_WINDOW_MS as u64;
    let window_ticks = info.frequency_hz.saturating_mul(window_ms) / 1000;
    if window_ticks == 0 {
        return None;
    }

    lapic_write(
        lapic::LVT_TIMER,
        LAPIC_TIMER_VECTOR | lvt_bits::TIMER_ONESHOT | lvt_bits::MASKED,
    );
    lapic_write(lapic::TIMER_DIVIDE, timer_divide::DIV_16);

    const MAX_HPET_POLLS: u64 = 200_000_000;
    const TRIALS: usize = 3;
    let mut tsc_samples = [0u64; TRIALS];
    let mut lapic_samples = [0u64; TRIALS];
    let mut valid = 0usize;

    for _ in 0..TRIALS {
        let tsc_s0 = read_tsc_serialized();
        let hpet_start = hpet::read_main_counter()?;
        let tsc_s1 = read_tsc_serialized();
        let tsc_start = tsc_s0.wrapping_add(tsc_s1.wrapping_sub(tsc_s0) / 2);
        lapic_write(lapic::TIMER_INIT, u32::MAX);

        let mut polls: u64 = 0;
        loop {
            let hpet_now = hpet::read_main_counter()?;
            if hpet_elapsed_ticks(hpet_now, hpet_start, info.counter_64bit) >= window_ticks {
                break;
            }
            polls = polls.wrapping_add(1);
            if polls >= MAX_HPET_POLLS {
                lapic_write(lapic::TIMER_INIT, 0);
                klog!(Warn, "[APIC] calibrate_with_hpet: HPET wait timeout");
                return None;
            }
            spin_loop();
        }

        let tsc_e0 = read_tsc_serialized();
        let lapic_cur = lapic_read(lapic::TIMER_CURRENT);
        let hpet_end = hpet::read_main_counter()?;
        let tsc_e1 = read_tsc_serialized();
        lapic_write(lapic::TIMER_INIT, 0);

        let actual_hpet = hpet_elapsed_ticks(hpet_end, hpet_start, info.counter_64bit);
        let lapic_delta = (u32::MAX - lapic_cur) as u64;
        if actual_hpet == 0 || lapic_delta == 0 {
            continue;
        }
        let tsc_end = tsc_e0.wrapping_add(tsc_e1.wrapping_sub(tsc_e0) / 2);
        let tsc_delta = tsc_end.wrapping_sub(tsc_start);
        let denom = (actual_hpet as u128).saturating_mul(1_000u128);
        let half = denom / 2;
        let tsc_per_ms =
            ((tsc_delta as u128).saturating_mul(info.frequency_hz as u128) + half) / denom;
        let lapic_per_ms =
            ((lapic_delta as u128).saturating_mul(info.frequency_hz as u128) + half) / denom;

        tsc_samples[valid] = tsc_per_ms.min(u64::MAX as u128) as u64;
        lapic_samples[valid] = lapic_per_ms.min(u32::MAX as u128) as u64;
        valid += 1;
    }

    if valid == 0 {
        klog!(
            Warn,
            "[APIC] calibrate_with_hpet: LAPIC timer did not decrement"
        );
        return None;
    }

    let (tsc_per_ms, lapic_per_ms) = if valid == 3 {
        (
            median3(tsc_samples[0], tsc_samples[1], tsc_samples[2]),
            median3(lapic_samples[0], lapic_samples[1], lapic_samples[2]),
        )
    } else {
        (tsc_samples[0], lapic_samples[0])
    };

    if tsc_per_ms >= 1_000 {
        TSC_TICKS_PER_MS.store(tsc_per_ms, Ordering::Release);
        mm::tlb_shootdown::set_tsc_ticks_per_ms(tsc_per_ms);
    }

    let calibrated = lapic_per_ms.min(u32::MAX as u64) as u32;
    if calibrated == 0 {
        klog!(
            Warn,
            "[APIC] calibrate_with_hpet: computed init count is zero"
        );
        return None;
    }

    LAPIC_TIMER_INIT_COUNT.store(calibrated, Ordering::Release);
    klog_always!(
        "[APIC] LAPIC timer calibrated via HPET ({} samples): init_count={} tsc_per_ms={} (div=16, ~1kHz)",
        valid,
        calibrated,
        tsc_per_ms
    );
    Some(calibrated)
}

/// Calibrate LAPIC timer and TSC using PIT channel 2 as the reference clock.
///
/// Runs 3 trials and selects the minimum elapsed counts so host vCPU preemption
/// (which can only inflate measured counts over a fixed PIT gate window) is rejected.
///
/// # Safety
///
/// LAPIC must be initialized and interrupts must be disabled.
unsafe fn calibrate_with_pit() -> Result<u32, &'static str> {
    let mut pit_cmd = PortWriteOnly::<u8>::new(PIT_COMMAND_PORT);
    let mut pit_ch2 = PortWriteOnly::<u8>::new(PIT_CHANNEL2_DATA_PORT);
    let mut pit_gate = Port::<u8>::new(PIT_CHANNEL2_GATE_PORT);

    let saved_gate = pit_gate.read();
    let pit_window_ms = LAPIC_CALIBRATION_WINDOW_MS as u64;
    let pit_reload = ((PIT_FREQUENCY_HZ as u64 * pit_window_ms) + 500) / 1000;
    if pit_reload == 0 || pit_reload > u16::MAX as u64 {
        klog!(
            Warn,
            "[APIC] calibrate_lapic_timer: invalid PIT reload value {}",
            pit_reload
        );
        return Err("invalid pit reload");
    }

    lapic_write(
        lapic::LVT_TIMER,
        LAPIC_TIMER_VECTOR | lvt_bits::TIMER_ONESHOT | lvt_bits::MASKED,
    );
    lapic_write(lapic::TIMER_DIVIDE, timer_divide::DIV_16);

    const MAX_PIT_POLLS: u32 = 50_000_000;
    const TRIALS: usize = 3;
    let mut min_elapsed = u64::MAX;
    let mut min_tsc_delta = u64::MAX;

    for _ in 0..TRIALS {
        pit_gate.write(saved_gate & !(PIT_CHANNEL2_GATE_BIT | PIT_CHANNEL2_SPEAKER_BIT));
        pit_cmd.write(0b1011_0000);
        pit_ch2.write(pit_reload as u8);
        pit_ch2.write((pit_reload >> 8) as u8);

        pit_gate.write((saved_gate & !PIT_CHANNEL2_SPEAKER_BIT) | PIT_CHANNEL2_GATE_BIT);
        let tsc_start = read_tsc_serialized();
        lapic_write(lapic::TIMER_INIT, u32::MAX);

        let mut polls: u32 = 0;
        while pit_gate.read() & PIT_CHANNEL2_OUT_BIT == 0 {
            polls = polls.wrapping_add(1);
            if polls >= MAX_PIT_POLLS {
                pit_gate.write(saved_gate);
                lapic_write(lapic::TIMER_INIT, 0);
                klog!(Warn, "[APIC] calibrate_lapic_timer: PIT wait timeout");
                return Err("pit timeout");
            }
            spin_loop();
        }

        let tsc_end = read_tsc_serialized();
        let elapsed = (u32::MAX - lapic_read(lapic::TIMER_CURRENT)) as u64;
        lapic_write(lapic::TIMER_INIT, 0);
        if elapsed > 0 {
            min_elapsed = min_elapsed.min(elapsed);
            min_tsc_delta = min_tsc_delta.min(tsc_end.wrapping_sub(tsc_start));
        }
    }
    pit_gate.write(saved_gate);

    if min_elapsed == u64::MAX {
        klog!(
            Warn,
            "[APIC] calibrate_lapic_timer: LAPIC timer did not decrement"
        );
        return Err("lapic timer not running");
    }

    let tsc_per_ms = (min_tsc_delta + (pit_window_ms / 2)) / pit_window_ms;
    if tsc_per_ms >= 1_000 {
        TSC_TICKS_PER_MS.store(tsc_per_ms, Ordering::Release);
        mm::tlb_shootdown::set_tsc_ticks_per_ms(tsc_per_ms);
    }

    let per_ms = (min_elapsed + (pit_window_ms / 2)) / pit_window_ms;
    let calibrated = per_ms.min(u32::MAX as u64) as u32;

    if calibrated == 0 {
        klog!(
            Warn,
            "[APIC] calibrate_lapic_timer: computed init count is zero"
        );
        return Err("calibration result zero");
    }

    LAPIC_TIMER_INIT_COUNT.store(calibrated, Ordering::Release);
    klog_always!(
        "[APIC] LAPIC timer calibrated via PIT: {} ticks in {} ms -> init_count={} tsc_per_ms={} (div=16, ~1kHz)",
        min_elapsed,
        LAPIC_CALIBRATION_WINDOW_MS,
        calibrated,
        tsc_per_ms
    );
    Ok(calibrated)
}

/// Start the LAPIC timer (TSC-deadline mode when supported, otherwise LAPIC
/// one-shot mode with 1 ms active re-arm and tickless `NO_HZ_IDLE` extension).
///
/// Configures the local APIC timer to fire at approximately 1kHz when active
/// using the calibrated initial count. The timer uses vector 32 (same as BSP's
/// PIT IRQ0) for uniform interrupt handling.
///
/// # Safety
///
/// - LAPIC must be enabled and properly mapped
/// - IDT entry for vector 32 must be configured
/// - Must be called on the owning CPU with local interrupts disabled (`IF=0`)
/// - Should be called after LAPIC initialization
pub unsafe fn start_lapic_timer() {
    let cpu = cpu_local::current_cpu_id();
    // Verify `CPUID.01H:ECX[24]` locally on every CPU (including APs) before
    // programming `IA32_TSC_DEADLINE`.
    if tsc_deadline_active() && tsc_deadline_supported() {
        let tsc_per_ms = TSC_TICKS_PER_MS.load(Ordering::Acquire);
        if tsc_per_ms > 0 {
            lapic_write(
                lapic::LVT_TIMER,
                LAPIC_TIMER_VECTOR | lvt_bits::TIMER_TSC_DEADLINE,
            );
            // Intel SDM Vol. 3A §10.5.4.1: serialize LVT mode transition before WRMSR(IA32_TSC_DEADLINE).
            core::arch::asm!("mfence", options(nostack, preserves_flags));
            let now_tsc = read_tsc_serialized().max(1);
            if cpu < cpu_local::MAX_CPUS {
                PER_CPU_LAST_TICK_TSC[cpu].store(now_tsc, Ordering::Release);
                PER_CPU_IN_TICKLESS[cpu].store(false, Ordering::SeqCst);
                PER_CPU_LAPIC_ONESHOT_ENABLED[cpu].store(false, Ordering::Release);
                PER_CPU_ONESHOT_STATE[cpu].armed.store(0, Ordering::Relaxed);
                PER_CPU_ONESHOT_STATE[cpu].frac.store(0, Ordering::Relaxed);
                PER_CPU_TSC_DEADLINE_ENABLED[cpu].store(true, Ordering::Release);
            }
            let target = now_tsc.wrapping_add(tsc_per_ms);
            write_tsc_deadline_msr(cpu, target);
            return;
        }
    }

    let initial_count = LAPIC_TIMER_INIT_COUNT.load(Ordering::Acquire).max(1); // Ensure non-zero to actually start the timer

    if cpu < cpu_local::MAX_CPUS {
        PER_CPU_IN_TICKLESS[cpu].store(false, Ordering::SeqCst);
        PER_CPU_TSC_DEADLINE_ENABLED[cpu].store(false, Ordering::Release);
        PER_CPU_NEXT_DEADLINE_TSC[cpu].store(0, Ordering::Release);
        PER_CPU_ONESHOT_STATE[cpu].frac.store(0, Ordering::Relaxed);
        PER_CPU_ONESHOT_STATE[cpu]
            .armed
            .store(initial_count, Ordering::Relaxed);
        PER_CPU_LAPIC_ONESHOT_ENABLED[cpu].store(true, Ordering::Release);
    }

    // Set divider to 16 for reasonable count range
    lapic_write(lapic::TIMER_DIVIDE, timer_divide::DIV_16);

    // Configure LVT Timer: vector 32, one-shot mode, unmasked. Active CPUs
    // re-arm 1 ms per tick in `on_lapic_oneshot_timer_irq`; idle CPUs extend
    // `TIMER_INIT` via `enter_tickless_idle` for `NO_HZ_IDLE`.
    lapic_write(
        lapic::LVT_TIMER,
        LAPIC_TIMER_VECTOR | lvt_bits::TIMER_ONESHOT,
    );

    // Writing initial count starts the one-shot countdown
    lapic_write(lapic::TIMER_INIT, initial_count);
}

/// Stop the LAPIC timer.
///
/// Masks the timer interrupt and clears the initial count / TSC deadline.
///
/// # Safety
///
/// LAPIC must be enabled and local interrupts must be disabled (`IF=0`) on the
/// owning CPU so per-CPU timer state does not race a local timer interrupt.
pub unsafe fn stop_lapic_timer() {
    let cpu = cpu_local::current_cpu_id();
    if cpu_uses_tsc_deadline(cpu) {
        wrmsr(IA32_TSC_DEADLINE_MSR, 0);
    }
    if cpu < cpu_local::MAX_CPUS {
        PER_CPU_IN_TICKLESS[cpu].store(false, Ordering::SeqCst);
        PER_CPU_TSC_DEADLINE_ENABLED[cpu].store(false, Ordering::Release);
        PER_CPU_LAPIC_ONESHOT_ENABLED[cpu].store(false, Ordering::Release);
        PER_CPU_ONESHOT_STATE[cpu].armed.store(0, Ordering::Relaxed);
        PER_CPU_ONESHOT_STATE[cpu].frac.store(0, Ordering::Relaxed);
        PER_CPU_NEXT_DEADLINE_TSC[cpu].store(0, Ordering::Release);
    }
    // Mask the timer
    lapic_write(lapic::LVT_TIMER, lvt_bits::MASKED);
    // Clear initial count to stop
    lapic_write(lapic::TIMER_INIT, 0);
}

/// Check if this CPU's LAPIC timer is running.
///
/// # Safety
///
/// LAPIC must be mapped.
pub unsafe fn lapic_timer_running() -> bool {
    const TIMER_MODE_MASK: u32 = 0b11 << 17;
    let lvt = lapic_read(lapic::LVT_TIMER);
    if (lvt & lvt_bits::MASKED) != 0 {
        return false;
    }
    if (lvt & TIMER_MODE_MASK) == lvt_bits::TIMER_TSC_DEADLINE {
        return rdmsr(IA32_TSC_DEADLINE_MSR) != 0;
    }
    lapic_read(lapic::TIMER_CURRENT) > 0
}

/// Check if LAPIC is enabled in hardware
pub fn lapic_hw_enabled() -> bool {
    let msr_value = unsafe { rdmsr(IA32_APIC_BASE_MSR) };
    // Bit 11 is the APIC Global Enable flag
    (msr_value & APIC_BASE_EN_BIT) != 0
}

/// Enable LAPIC in hardware via IA32_APIC_BASE MSR
///
/// # Safety
///
/// This modifies CPU state and should only be called during early boot.
pub unsafe fn lapic_hw_enable() {
    let msr_value = rdmsr(IA32_APIC_BASE_MSR);
    if (msr_value & APIC_BASE_EN_BIT) == 0 {
        wrmsr(IA32_APIC_BASE_MSR, msr_value | APIC_BASE_EN_BIT);
    }
}

/// Transition the current CPU's Local APIC into x2APIC mode (`EN=1, EXTD=1`).
///
/// Intel SDM Vol. 3A Table 10-5 forbids transitioning directly from disabled
/// `(EN=0, EXTD=0)` to x2APIC `(EN=1, EXTD=1)` in one write; enable `EN` first
/// if clear, then set `EXTD`.
///
/// # Safety
///
/// Caller must have verified `x2apic_supported()` on this CPU.
unsafe fn enable_x2apic_hw() {
    let mut msr_value = rdmsr(IA32_APIC_BASE_MSR);
    if (msr_value & APIC_BASE_EN_BIT) == 0 {
        msr_value |= APIC_BASE_EN_BIT;
        wrmsr(IA32_APIC_BASE_MSR, msr_value);
    }
    if (msr_value & APIC_BASE_EXTD_BIT) == 0 {
        msr_value |= APIC_BASE_EXTD_BIT;
        wrmsr(IA32_APIC_BASE_MSR, msr_value);
    }
}

/// Synchronize a newly booted AP's Local APIC hardware mode with the BSP's
/// published x2APIC state BEFORE the AP invokes `apic::lapic_id()` or loads
/// an IDT that might consult `cpu_local::current_cpu_id()`.
///
/// Returns `true` if this AP's LAPIC matches the platform mode, or `false` if
/// the BSP enabled x2APIC but this AP does not support it (caller must reject
/// and halt the AP).
///
/// # Safety
///
/// Must run on an AP during early `ap_rust_entry` with interrupts disabled.
pub unsafe fn enable_x2apic_for_ap_if_active() -> bool {
    if !cpu_local::x2apic_active() {
        return true;
    }
    if !x2apic_supported() {
        return false;
    }
    enable_x2apic_hw();
    let msr_value = rdmsr(IA32_APIC_BASE_MSR);
    (msr_value & (APIC_BASE_EN_BIT | APIC_BASE_EXTD_BIT)) == (APIC_BASE_EN_BIT | APIC_BASE_EXTD_BIT)
}

/// Detect the LAPIC operating mode and MMIO base from
/// `IA32_APIC_BASE` and publish them to `cpu_local` — the single runtime
/// authority that `current_cpu_id()` and `lapic_read`/`lapic_write` share.
///
/// In xAPIC mode (`EXTD=0`), fails closed if firmware relocated the LAPIC MMIO
/// base away from `LAPIC_MMIO_DEFAULT_BASE`. In x2APIC mode (`EXTD=1`), all
/// LAPIC accesses use MSRs `0x800..=0x83F` and the MMIO aperture is unused.
///
/// # Safety
///
/// Reads an MSR; must run at CPL0 during early boot on BSP.
pub unsafe fn publish_lapic_state() {
    let msr_value = rdmsr(IA32_APIC_BASE_MSR);
    let x2apic = (msr_value & APIC_BASE_EXTD_BIT) != 0;
    let base = msr_value & 0xFFFF_F000;

    if !x2apic {
        // Only the architected base is supported in xAPIC mode: the identity-map
        // hardening carve-out preserves exactly LAPIC_MMIO_DEFAULT_BASE. A
        // firmware-relocated base would make MMIO reads target an unmapped page.
        assert!(
            base == cpu_local::LAPIC_MMIO_DEFAULT_BASE as u64,
            "publish_lapic_state: relocated LAPIC base {:#x} is unsupported",
            base
        );
    }

    cpu_local::set_x2apic_active(x2apic);
    // Memory initialization publishes a high-half alias for xAPIC mode.
}

/// Validate that an AP's `IA32_APIC_BASE` operating mode (and MMIO base in
/// xAPIC mode) agrees with the global state published by the BSP.
///
/// # Safety
///
/// Must run on an AP at CPL0 during `init_lapic_for_ap`.
unsafe fn validate_ap_lapic_state() {
    let msr_value = rdmsr(IA32_APIC_BASE_MSR);
    let ap_x2apic = (msr_value & APIC_BASE_EXTD_BIT) != 0;
    let expected_x2apic = cpu_local::x2apic_active();
    assert_eq!(
        ap_x2apic, expected_x2apic,
        "validate_ap_lapic_state: AP x2APIC mode ({}) disagrees with BSP ({})",
        ap_x2apic, expected_x2apic
    );
    if !ap_x2apic {
        let base = msr_value & 0xFFFF_F000;
        assert!(
            base == cpu_local::LAPIC_MMIO_DEFAULT_BASE as u64,
            "validate_ap_lapic_state: relocated LAPIC base {:#x} is unsupported",
            base
        );
    }
}

/// Install the LAPIC alias inherited by all process kernel address spaces.
///
/// # Safety
///
/// BSP only, after page-table/allocator initialization and physical LAPIC
/// validation, before creating peer roots or starting APs. The alias is permanent.
pub unsafe fn map_lapic_mmio() -> Result<(), mm::MapError> {
    use mm::page_table::{APIC_MMIO_SIZE, APIC_PHYS_ADDR, APIC_VIRT_ADDR};
    mm::map_mmio(
        x86_64::VirtAddr::new(APIC_VIRT_ADDR),
        x86_64::PhysAddr::new(APIC_PHYS_ADDR),
        APIC_MMIO_SIZE,
        &mut mm::FrameAllocator::new(),
    )?;
    cpu_local::set_lapic_mmio_base(APIC_VIRT_ADDR);
    Ok(())
}

/// Initialize the LAPIC for this CPU
///
/// This sets up the LAPIC for interrupt handling:
/// - Enables the LAPIC software enable bit
/// - Sets the spurious interrupt vector
/// - Masks all LVT entries initially
/// - Clears any pending errors
///
/// # Safety
///
/// - Must be called early in boot before enabling interrupts
/// - LAPIC MMIO region must be identity-mapped or properly mapped
pub unsafe fn init_lapic() {
    // publish/validate the LAPIC base + mode to cpu_local before any
    // MMIO read or current_cpu_id() slot access. Runs on the BSP path inside
    // arch::apic::init(), before arch::init_bsp, so the global x2APIC flag is set
    // for every CPU. Done before the early-return so re-entry is still validated.
    publish_lapic_state();

    if LAPIC_INITIALIZED.load(Ordering::Relaxed) {
        return; // Already initialized
    }

    // Enable LAPIC in hardware if not already
    if !lapic_hw_enabled() {
        lapic_hw_enable();
    }

    // Prefer x2APIC mode when CPUID.01H:ECX[21] is supported: eliminates
    // KVM xAPIC MMIO VM-exits on every IPI, EOI, and timer-tick ID check.
    if !cpu_local::x2apic_active() && x2apic_supported() {
        enable_x2apic_hw();
        publish_lapic_state();
    }
    let x2apic = cpu_local::x2apic_active();

    let id = lapic_id();
    assert!(
        cpu_local::is_unicast_lapic_id(id, x2apic),
        "init_lapic: invalid BSP unicast ID {}",
        id
    );
    BSP_LAPIC_ID.store(id, Ordering::Relaxed);

    // Clear any existing errors
    lapic_write(lapic::ESR, 0);
    let _ = lapic_read(lapic::ESR); // Read clears the register

    // Set Task Priority to accept all interrupts
    lapic_write(lapic::TPR, 0);

    if !x2apic {
        // DFR is reserved and LDR is read-only in x2APIC mode (writing raises #GP).
        // Set Destination Format Register to flat model (xAPIC only).
        lapic_write(lapic::DFR, 0xFFFF_FFFF);

        // Set a per-CPU logical destination bit in flat mode.  Reusing literal 1
        // on every CPU aliases all logical destinations and can deliver a
        // broadcast IPI to the wrong scheduler.  LAPIC flat mode has eight bits;
        // systems with larger IDs use physical-destination IPIs in this kernel.
        let logical_bit = 1u32 << (id & 7);
        lapic_write(lapic::LDR, logical_bit << 24);
    }

    // Configure LVT entries: keep local sources masked, but allow legacy PIC via LINT0 (ExtINT)
    // LINT0 connects to the 8259 PIC's INTR output on the BSP; masking it blocks all PIC IRQs.
    // Use ExtINT delivery mode to pass through PIC interrupts when I/O APIC is not used.
    lapic_write(lapic::LVT_TIMER, lvt_bits::MASKED);
    lapic_write(lapic::LVT_LINT0, lvt_bits::DELIVERY_EXTINT);
    lapic_write(lapic::LVT_LINT1, lvt_bits::MASKED);
    lapic_write(lapic::LVT_ERROR, lvt_bits::MASKED);
    lapic_write(lapic::LVT_PERF, lvt_bits::MASKED);
    lapic_write(lapic::LVT_THERMAL, lvt_bits::MASKED);

    // Set spurious interrupt vector and enable APIC
    // Vector 0xFF is commonly used for spurious interrupts
    lapic_write(lapic::SIVR, sivr_bits::APIC_ENABLED | 0xFF);

    // Clear any pending interrupts by reading ISR
    for i in 0..8 {
        let _ = lapic_read(lapic::ISR_BASE + i * 0x10);
    }

    // Send EOI to clear any pending interrupt state
    lapic_eoi();

    LAPIC_INITIALIZED.store(true, Ordering::Release);
}

/// Initialize the LAPIC for an Application Processor (AP)
///
/// Similar to init_lapic() but keeps LINT0 masked because only the BSP
/// is connected to the 8259 PIC via LINT0. APs should not receive ExtINT.
///
/// # Safety
///
/// - Must be called from AP context (not BSP)
/// - LAPIC MMIO region must be accessible
pub unsafe fn init_lapic_for_ap() {
    // re-validate that this AP's IA32_APIC_BASE operating mode
    // (and MMIO base in xAPIC mode) agrees with the BSP before cpu_local::init_ap.
    validate_ap_lapic_state();

    // Enable LAPIC in hardware if not already
    if !lapic_hw_enabled() {
        lapic_hw_enable();
    }
    let x2apic = cpu_local::x2apic_active();

    // Clear any existing errors
    lapic_write(lapic::ESR, 0);
    let _ = lapic_read(lapic::ESR);

    // Set Task Priority to accept all interrupts
    lapic_write(lapic::TPR, 0);

    if !x2apic {
        // DFR is reserved and LDR is read-only in x2APIC mode (writing raises #GP).
        // Set Destination Format Register to flat model (xAPIC only).
        lapic_write(lapic::DFR, 0xFFFF_FFFF);

        // Match the BSP's flat-mode logical assignment, but derive it from this
        // AP's own LAPIC ID so logical destinations remain distinct.
        let logical_bit = 1u32 << (lapic_id() & 7);
        lapic_write(lapic::LDR, logical_bit << 24);
    }

    // Mask all LVT entries - APs should NOT have ExtINT on LINT0
    // Only the BSP is connected to the 8259 PIC
    lapic_write(lapic::LVT_TIMER, lvt_bits::MASKED);
    lapic_write(lapic::LVT_LINT0, lvt_bits::MASKED);
    lapic_write(lapic::LVT_LINT1, lvt_bits::MASKED);
    lapic_write(lapic::LVT_ERROR, lvt_bits::MASKED);
    lapic_write(lapic::LVT_PERF, lvt_bits::MASKED);
    lapic_write(lapic::LVT_THERMAL, lvt_bits::MASKED);

    // Set spurious interrupt vector and enable APIC
    lapic_write(lapic::SIVR, sivr_bits::APIC_ENABLED | 0xFF);

    // Clear any pending interrupts
    for i in 0..8 {
        let _ = lapic_read(lapic::ISR_BASE + i * 0x10);
    }

    // Send EOI
    lapic_eoi();

    // Start the LAPIC timer for this AP so it can receive scheduler ticks.
    // Without this, AP would never get timer interrupts (PIT IRQ0 only goes to BSP).
    start_lapic_timer();
}

/// Check if LAPIC is initialized
#[inline]
pub fn lapic_initialized() -> bool {
    LAPIC_INITIALIZED.load(Ordering::Acquire)
}

/// Get the BSP's LAPIC ID
#[inline]
pub fn bsp_lapic_id() -> u32 {
    BSP_LAPIC_ID.load(Ordering::Relaxed)
}

// ============================================================================
// IPI Operations
// ============================================================================

const ICR_IDLE_MAX_SPINS: u64 = 1_000_000;

/// Wait for ICR delivery to complete
///
/// # Safety
///
/// LAPIC must be initialized.
unsafe fn wait_icr_idle() {
    // Bit 12 of ICR_LOW is the delivery status
    let mut spins = 0u64;
    while lapic_read(lapic::ICR_LOW) & icr_flags::DELIVERY_PENDING != 0 {
        // The readiness wakeup path must not turn a stuck LAPIC
        // delivery into an unbounded pre-acknowledgement hang. Fail closed so
        // the BSP never admits Ring-3 work without a completed wakeup attempt.
        spins = spins.saturating_add(1);
        if spins >= ICR_IDLE_MAX_SPINS {
            panic!("RF180-58: LAPIC ICR delivery did not become idle");
        }
        core::hint::spin_loop();
    }
}

/// Send an IPI to a specific LAPIC ID
///
/// # Arguments
///
/// * `dest_lapic_id` - Destination LAPIC ID (for physical destination mode)
/// * `vector` - Interrupt vector (0-255)
/// * `delivery_mode` - Delivery mode (use icr_delivery constants)
///
/// # Safety
///
/// LAPIC must be initialized. The vector must be valid for the delivery mode.
pub unsafe fn send_ipi_raw(dest_lapic_id: u32, vector: u8, delivery_mode: u32) {
    let icr_low = (vector as u32)
        | delivery_mode
        | icr_dest::NO_SHORTHAND
        | icr_flags::LEVEL_ASSERT
        | icr_flags::TRIGGER_EDGE;

    if cpu_local::x2apic_active() {
        // Intel SDM Vol. 3A §10.12.9: x2APIC ICR is a single 64-bit MSR write
        // with no Delivery Status polling (bit 12 is reserved in x2APIC).
        x2apic_write_icr(dest_lapic_id, icr_low);
        return;
    }

    // Mask local interrupts across the split xAPIC ICR_HIGH + ICR_LOW writes so
    // an ISR sending an IPI on this CPU cannot clobber ICR_HIGH mid-sequence.
    let icr_high = encode_xapic_icr_high(dest_lapic_id);
    x86_64::instructions::interrupts::without_interrupts(|| {
        wait_icr_idle();

        lapic_write(lapic::ICR_HIGH, icr_high);

        // Write vector, delivery mode, and edge trigger to ICR low
        // This triggers the IPI
        lapic_write(lapic::ICR_LOW, icr_low);
    });
}

/// Send INIT IPI to a specific LAPIC
///
/// This is used to reset an AP to a known state before SIPI.
///
/// # Safety
///
/// Only valid during AP startup sequence.
pub unsafe fn send_init_ipi(dest_lapic_id: u32) {
    if cpu_local::x2apic_active() {
        // Intel SDM Vol. 3A §10.12.9 Table 10-7: x2APIC uses a single
        // edge-triggered INIT Assert write; INIT Level De-assert is invalid.
        x2apic_write_icr(
            dest_lapic_id,
            icr_delivery::INIT | icr_flags::LEVEL_ASSERT | icr_flags::TRIGGER_EDGE,
        );
        return;
    }

    let icr_high = encode_xapic_icr_high(dest_lapic_id);
    x86_64::instructions::interrupts::without_interrupts(|| {
        wait_icr_idle();

        lapic_write(lapic::ICR_HIGH, icr_high);
        lapic_write(
            lapic::ICR_LOW,
            icr_delivery::INIT | icr_flags::LEVEL_ASSERT | icr_flags::TRIGGER_LEVEL,
        );

        // Wait for delivery
        wait_icr_idle();

        // Send INIT de-assert (level-triggered, de-assert)
        lapic_write(lapic::ICR_HIGH, icr_high);
        lapic_write(
            lapic::ICR_LOW,
            icr_delivery::INIT | icr_flags::LEVEL_DEASSERT | icr_flags::TRIGGER_LEVEL,
        );
    });
}

/// Send Startup IPI (SIPI) to a specific LAPIC
///
/// The vector field contains the page number (4K aligned) where the AP
/// will start executing (real mode, CS:IP = vector*0x100:0000).
///
/// # Arguments
///
/// * `dest_lapic_id` - Target AP's LAPIC ID
/// * `start_page` - 4K page number of AP trampoline code (e.g., 0x08 for 0x8000)
///
/// # Safety
///
/// Only valid during AP startup sequence after INIT IPI.
pub unsafe fn send_sipi(dest_lapic_id: u32, start_page: u8) {
    let icr_low = (start_page as u32) | icr_delivery::STARTUP | icr_flags::TRIGGER_EDGE;
    if cpu_local::x2apic_active() {
        x2apic_write_icr(dest_lapic_id, icr_low);
        return;
    }

    let icr_high = encode_xapic_icr_high(dest_lapic_id);
    x86_64::instructions::interrupts::without_interrupts(|| {
        wait_icr_idle();

        lapic_write(lapic::ICR_HIGH, icr_high);
        lapic_write(lapic::ICR_LOW, icr_low);
    });
}

/// Broadcast an IPI to all CPUs except self
///
/// # Safety
///
/// LAPIC must be initialized.
pub unsafe fn broadcast_ipi_all_except_self(vector: u8) {
    let icr_low = (vector as u32)
        | icr_delivery::FIXED
        | icr_dest::ALL_EXCLUDING_SELF
        | icr_flags::TRIGGER_EDGE;
    if cpu_local::x2apic_active() {
        x2apic_write_icr(0, icr_low);
        return;
    }

    x86_64::instructions::interrupts::without_interrupts(|| {
        wait_icr_idle();

        lapic_write(lapic::ICR_HIGH, 0);
        lapic_write(lapic::ICR_LOW, icr_low);
    });
}

// ============================================================================
// I/O APIC Operations
// ============================================================================

/// Serializes indirect `IOREGSEL` (`+0x00`) / `IOWIN` (`+0x10`) I/O APIC accesses
/// across CPUs and local interrupts so concurrent register selections never race.
static IOAPIC_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Read an I/O APIC register while `IOAPIC_LOCK` is held and IRQs are masked.
#[inline]
unsafe fn ioapic_read_unlocked(reg: u8) -> u32 {
    let base = IOAPIC_BASE.load(Ordering::Relaxed) as u64;
    let regsel = base as *mut u32;
    let regdata = (base + IOAPIC_REGDATA as u64) as *const u32;

    write_volatile(regsel, reg as u32);
    read_volatile(regdata)
}

/// Write to an I/O APIC register while `IOAPIC_LOCK` is held and IRQs are masked.
#[inline]
unsafe fn ioapic_write_unlocked(reg: u8, value: u32) {
    let base = IOAPIC_BASE.load(Ordering::Relaxed) as u64;
    let regsel = base as *mut u32;
    let regdata = (base + IOAPIC_REGDATA as u64) as *mut u32;

    write_volatile(regsel, reg as u32);
    write_volatile(regdata, value);
}

#[inline]
unsafe fn ioapic_max_entries_unlocked() -> usize {
    let version = ioapic_read_unlocked(ioapic::VERSION);
    // Bits 16-23 contain the maximum redirection entry number (0-based)
    ((version >> 16) & 0xFF) as usize + 1
}

/// Read an I/O APIC register
///
/// # Safety
///
/// I/O APIC must be mapped at the stored base address.
unsafe fn ioapic_read(reg: u8) -> u32 {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = IOAPIC_LOCK.lock();
        ioapic_read_unlocked(reg)
    })
}

/// Write to an I/O APIC register
///
/// # Safety
///
/// I/O APIC must be mapped at the stored base address.
unsafe fn ioapic_write(reg: u8, value: u32) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = IOAPIC_LOCK.lock();
        ioapic_write_unlocked(reg, value);
    });
}

/// Read an I/O APIC redirection entry (64-bit)
///
/// # Safety
///
/// I/O APIC must be initialized and irq must be valid (0-23).
pub unsafe fn ioapic_read_redir(irq: u8) -> u64 {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = IOAPIC_LOCK.lock();
        assert!(
            (irq as usize) < ioapic_max_entries_unlocked(),
            "I/O APIC IRQ exceeds the discovered redirection table"
        );
        let reg_low = ioapic::REDIR_TABLE_BASE + irq * 2;
        let reg_high = reg_low + 1;

        let low = ioapic_read_unlocked(reg_low) as u64;
        let high = ioapic_read_unlocked(reg_high) as u64;

        low | (high << 32)
    })
}

/// Write an I/O APIC redirection entry (64-bit)
///
/// # Safety
///
/// I/O APIC must be initialized and irq must be valid (0-23).
pub unsafe fn ioapic_write_redir(irq: u8, entry: u64) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = IOAPIC_LOCK.lock();
        assert!(
            (irq as usize) < ioapic_max_entries_unlocked(),
            "I/O APIC IRQ exceeds the discovered redirection table"
        );
        let reg_low = ioapic::REDIR_TABLE_BASE + irq * 2;
        let reg_high = reg_low + 1;

        // Must write high word first, then low word (to avoid race)
        ioapic_write_unlocked(reg_high, (entry >> 32) as u32);
        ioapic_write_unlocked(reg_low, entry as u32);
    });
}

/// Get the number of I/O APIC redirection entries
///
/// # Safety
///
/// I/O APIC must be mapped.
pub unsafe fn ioapic_max_entries() -> usize {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = IOAPIC_LOCK.lock();
        ioapic_max_entries_unlocked()
    })
}

/// Initialize the I/O APIC
///
/// This masks all IRQs and prepares the I/O APIC for configuration.
/// Individual IRQs must be unmasked and routed after initialization.
///
/// # Safety
///
/// - I/O APIC MMIO region must be mapped
/// - Should be called after LAPIC initialization
pub unsafe fn init_ioapic() {
    if IOAPIC_INITIALIZED.load(Ordering::Relaxed) {
        return;
    }

    let max_entries = ioapic_max_entries();

    // Mask all redirection entries
    for irq in 0..max_entries {
        let entry = redir_bits::MASKED;
        ioapic_write_redir(irq as u8, entry);
    }

    IOAPIC_INITIALIZED.store(true, Ordering::Release);
}

/// Route an IRQ through the I/O APIC
///
/// # Arguments
///
/// * `irq` - IRQ number (0-23)
/// * `vector` - IDT vector to trigger (32-255 typically)
/// * `dest_lapic_id` - Destination LAPIC ID (physical mode)
/// * `level_triggered` - true for level-triggered, false for edge-triggered
/// * `active_low` - true for active-low polarity
///
/// # Safety
///
/// I/O APIC must be initialized. IRQ must be valid.
pub unsafe fn ioapic_route_irq(
    irq: u8,
    vector: u8,
    dest_lapic_id: u8,
    level_triggered: bool,
    active_low: bool,
) {
    let mut entry: u64 = vector as u64;
    entry |= redir_bits::DELIVERY_FIXED;
    entry |= redir_bits::DESTMODE_PHYSICAL;

    if level_triggered {
        entry |= redir_bits::TRIGGER_LEVEL;
    }
    if active_low {
        entry |= redir_bits::POLARITY_LOW;
    }

    entry |= (dest_lapic_id as u64) << redir_bits::DEST_SHIFT;

    ioapic_write_redir(irq, entry);
}

/// Mask an I/O APIC IRQ
pub unsafe fn ioapic_mask_irq(irq: u8) {
    let entry = ioapic_read_redir(irq);
    ioapic_write_redir(irq, entry | redir_bits::MASKED);
}

/// Unmask an I/O APIC IRQ
pub unsafe fn ioapic_unmask_irq(irq: u8) {
    let entry = ioapic_read_redir(irq);
    ioapic_write_redir(irq, entry & !redir_bits::MASKED);
}

/// Check if I/O APIC is initialized
#[inline]
pub fn ioapic_initialized() -> bool {
    IOAPIC_INITIALIZED.load(Ordering::Acquire)
}

// ============================================================================
// Combined Initialization
// ============================================================================

/// Initialize the APIC subsystem (LAPIC + I/O APIC)
///
/// This should be called during early kernel boot after memory
/// management is set up but before enabling interrupts.
///
/// # Safety
///
/// - LAPIC and I/O APIC MMIO regions must be accessible
/// - Should be called only once, on BSP
pub unsafe fn init() {
    init_lapic();
    // I/O APIC init is optional for now - we still use 8259 PIC
    // init_ioapic();
    // IOAPIC_BASE is an identity address, absent from user address
    // spaces; map it with `mm::map_mmio` before this path is ever enabled.
}

/// Print APIC status information
pub fn print_status() {
    let lapic_init = lapic_initialized();
    let ioapic_init = ioapic_initialized();

    if lapic_init {
        let bsp_id = bsp_lapic_id();
        let mode = if cpu_local::x2apic_active() {
            "x2APIC"
        } else {
            "xAPIC"
        };
        klog_always!("  LAPIC: enabled (BSP ID: {}, mode: {})", bsp_id, mode);
    } else {
        klog_always!("  LAPIC: not initialized");
    }

    if ioapic_init {
        klog_always!("  I/O APIC: enabled");
    } else {
        klog_always!("  I/O APIC: not initialized (using 8259 PIC)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_ipi_destination_width_depends_on_apic_mode() {
        assert_eq!(encode_xapic_icr_high(0xfe), 0xfe00_0000);
        assert_eq!(encode_x2apic_icr(0xff, 0x40fe), 0x0000_00ff_0000_40fe);
        assert_eq!(
            encode_x2apic_icr(0x1234_56ff, 0x40fe),
            0x1234_56ff_0000_40fe
        );
    }

    #[test]
    #[should_panic(expected = "invalid xAPIC unicast ID")]
    fn xapic_rejects_physical_broadcast() {
        encode_xapic_icr_high(0xff);
    }

    #[test]
    #[should_panic(expected = "invalid xAPIC unicast ID")]
    fn xapic_rejects_destination_truncation() {
        encode_xapic_icr_high(0x100);
    }

    #[test]
    fn x2apic_msr_mapping_and_icr_encoding() {
        assert_eq!(x2apic_msr_for_offset(lapic::ID), 0x802);
        assert_eq!(x2apic_msr_for_offset(lapic::VERSION), 0x803);
        assert_eq!(x2apic_msr_for_offset(lapic::TPR), 0x808);
        assert_eq!(x2apic_msr_for_offset(lapic::EOI), 0x80B);
        assert_eq!(x2apic_msr_for_offset(lapic::SIVR), 0x80F);
        assert_eq!(x2apic_msr_for_offset(lapic::ICR_LOW), 0x830);
        assert_eq!(x2apic_msr_for_offset(lapic::LVT_TIMER), 0x832);
        assert_eq!(x2apic_msr_for_offset(lapic::TIMER_INIT), 0x838);
        assert_eq!(x2apic_msr_for_offset(lapic::TIMER_CURRENT), 0x839);
        assert_eq!(x2apic_msr_for_offset(lapic::TIMER_DIVIDE), 0x83E);

        let icr = encode_x2apic_icr(0x0000_000F, 0x0000_40FE);
        assert_eq!(icr, 0x0000_000F_0000_40FE);
        assert_eq!(
            encode_x2apic_icr(0x1234_5678, 0x89AB_CDEF),
            0x1234_5678_89AB_CDEF
        );
    }

    #[test]
    fn decode_lapic_id_distinguishes_xapic_and_x2apic() {
        // Legacy xAPIC stores the 8-bit ID in bits 31:24.
        assert_eq!(decode_lapic_id(0x0F00_0000, false), 15);
        assert_eq!(decode_lapic_id(0xFF12_3456, false), 0xFF);
        assert_eq!(decode_lapic_id(0x0000_000F, false), 0);

        // Native x2APIC returns the full 32-bit MSR 0x802 value directly.
        assert_eq!(decode_lapic_id(15, true), 15);
        assert_eq!(decode_lapic_id(0x0F00_0000, true), 0x0F00_0000);
        assert_eq!(decode_lapic_id(0xFFFF_FFFF, true), 0xFFFF_FFFF);
    }

    #[test]
    fn tsc_deadline_ns_to_cycles_conversion() {
        // 3 GHz CPU => 3_000_000 TSC cycles per millisecond
        assert_eq!(ns_to_tsc_cycles(1_000_000, 3_000_000), 3_000_000);
        assert_eq!(ns_to_tsc_cycles(32_000_000, 3_000_000), 96_000_000);
        assert_eq!(ns_to_tsc_cycles(500_000, 3_000_000), 1_500_000);
        assert_eq!(ns_to_tsc_cycles(1, 3_000_000), 3);
        assert_eq!(ns_to_tsc_cycles(1, 100), 1); // non-zero floor
        assert_eq!(ns_to_tsc_cycles(0, 3_000_000), 0);
        assert_eq!(ns_to_tsc_cycles(1_000_000, 0), 0);

        // 32-bit HPET wrap and 3-sample median helper
        assert_eq!(hpet_elapsed_ticks(10, 0xFFFF_FFF6, false), 20);
        assert_eq!(hpet_elapsed_ticks(10, u64::MAX - 9, true), 20);
        assert_eq!(median3(300, 100, 200), 200);
        assert_eq!(median3(50, 900, 55), 55);
    }

    #[test]
    fn tsc_deadline_target_comparison_handles_wrap_and_sub_ms() {
        assert!(tsc_target_earlier(100, 200));
        assert!(!tsc_target_earlier(200, 100));
        assert!(!tsc_target_earlier(100, 100));
        // Wrap-around across u64::MAX boundary.
        assert!(tsc_target_earlier(u64::MAX - 10, 20));
        assert!(!tsc_target_earlier(20, u64::MAX - 10));
        // Sub-millisecond 50 us at 2.5 GHz = 125_000 cycles.
        assert_eq!(ns_to_tsc_cycles(50_000, 2_500_000), 125_000);
        // Far-future timer (`u64::MAX` ns) must stay signed-safe and NEVER compare
        // earlier than a pending 1 ms tick.
        let now_tsc = 1_000_000_000u64;
        let tick_target = now_tsc.wrapping_add(2_500_000);
        let far_cycles = ns_to_tsc_cycles_bounded(u64::MAX, 2_500_000);
        assert!(far_cycles <= MAX_TSC_DEADLINE_DELTA_CYCLES);
        let far_target = now_tsc.wrapping_add(far_cycles);
        assert!(!tsc_target_earlier(far_target, tick_target));
    }

    #[test]
    fn lapic_isr_offset_and_highest_vector_decoding() {
        assert_eq!(lapic_isr_offset_and_mask(32), (lapic::ISR_BASE + 0x10, 1));
        assert_eq!(
            lapic_isr_offset_and_mask(39),
            (lapic::ISR_BASE + 0x10, 1u32 << 7)
        );
        assert_eq!(
            lapic_isr_offset_and_mask(47),
            (lapic::ISR_BASE + 0x10, 1u32 << 15)
        );
        assert_eq!(
            lapic_isr_offset_and_mask(0xFF),
            (lapic::ISR_BASE + 0x70, 1u32 << 31)
        );
        // x2APIC ISR MSRs cover 0x810..=0x817.
        assert_eq!(x2apic_msr_for_offset(lapic::ISR_BASE), 0x810);
        assert_eq!(x2apic_msr_for_offset(lapic::ISR_BASE + 0x70), 0x817);

        let empty = [0u32; 8];
        assert_eq!(highest_in_service_vector_from_isr(&empty), None);
        // Low exception word (0..31) is ignored; external vectors 32..=255 are decoded highest-first.
        let low_only = [0xFFFF_FFFF, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(highest_in_service_vector_from_isr(&low_only), None);
        let mut with_vecs = [0u32; 8];
        with_vecs[1] = 1u32 << 7; // vector 39
        assert_eq!(highest_in_service_vector_from_isr(&with_vecs), Some(39));
        with_vecs[6] = 1u32 << 2; // vector 194 (0xC2)
        assert_eq!(highest_in_service_vector_from_isr(&with_vecs), Some(194));
    }

    #[test]
    fn lapic_oneshot_state_machine_handles_stale_irqs_and_fractional_credit() {
        const UNIT: u32 = 62_500; // 1 ms at 62.5 MHz LAPIC bus / 16

        // 1. Conversion bounds and saturation.
        assert_eq!(ns_to_lapic_oneshot_counts(0, UNIT), 0);
        assert_eq!(ns_to_lapic_oneshot_counts(1_000_000, 0), 0);
        assert_eq!(ns_to_lapic_oneshot_counts(1, UNIT), 1);
        assert_eq!(ns_to_lapic_oneshot_counts(1_000_000, UNIT), UNIT);
        assert_eq!(ns_to_lapic_oneshot_counts(100_000_000, UNIT), 100 * UNIT);
        assert_eq!(ns_to_lapic_oneshot_counts(u64::MAX, UNIT), u32::MAX);

        // 2. Entry refusal when prior countdown already expired (`cur_rem == 0`).
        assert_eq!(
            oneshot_enter_tickless(UNIT, 0, 0, 100_000_000, UNIT),
            OneshotEnterAction::RefusePendingIrq
        );

        // 3. F2 regression: IPI wakes AP, countdown reaches 0 while IF=0,
        // `exit_tickless_idle` accounts 100 ms and arms `next_1ms = UNIT`, then
        // stale pending `IRR[0x20]` fires while `cur_rem > 0` -> must return
        // `IgnoreStale` (0 extra ticks, leaving the new 1 ms countdown intact).
        let (whole_ms, skipped, new_frac, next_1ms) = oneshot_exit_tickless(100 * UNIT, 0, 0, UNIT);
        assert_eq!((whole_ms, skipped, new_frac, next_1ms), (100, 99, 0, UNIT));
        assert_eq!(
            oneshot_timer_irq(false, next_1ms, new_frac, next_1ms - 10, UNIT),
            OneshotIrqAction::IgnoreStale
        );
        // When the new 1 ms countdown actually expires (`cur_rem == 0`), it accounts 1 ms.
        assert_eq!(
            oneshot_timer_irq(false, next_1ms, new_frac, 0, UNIT),
            OneshotIrqAction::Account {
                delta_ticks: 1,
                skipped_ticks: 0,
                new_frac: 0,
                write_init: UNIT,
            }
        );

        // 4. F3 regression: non-integral 2.75 ms tickless expiration preserves
        // 0.75 ms fractional credit and aligns the next countdown to 0.25 ms.
        let armed_275 = ns_to_lapic_oneshot_counts(2_750_000, UNIT);
        assert_eq!(armed_275, 2 * UNIT + (3 * UNIT) / 4);
        assert_eq!(
            oneshot_timer_irq(true, armed_275, 0, 0, UNIT),
            OneshotIrqAction::Account {
                delta_ticks: 2,
                skipped_ticks: 1,
                new_frac: (3 * UNIT) / 4,
                write_init: UNIT / 4,
            }
        );
        // 0.25 ms later, active expiration completes the exact 3rd ms with zero drift.
        assert_eq!(
            oneshot_timer_irq(false, UNIT / 4, (3 * UNIT) / 4, 0, UNIT),
            OneshotIrqAction::Account {
                delta_ticks: 1,
                skipped_ticks: 0,
                new_frac: 0,
                write_init: UNIT,
            }
        );

        // 5. Entry-side stale `IRR[0x20]` race (`was_tickless == true`, `cur_rem > 0`):
        // credits the completed prior 1 ms tick without inflating to 100 ms.
        assert_eq!(
            oneshot_timer_irq(true, 100 * UNIT, UNIT / 2, 100 * UNIT - 50, UNIT),
            OneshotIrqAction::Account {
                delta_ticks: 1,
                skipped_ticks: 0,
                new_frac: 50,
                write_init: UNIT - 50,
            }
        );

        // 6. Mixed active/idle sub-ms bursts fold `pre_elapsed` and never starve ticks.
        // Active for 0.6 ms (`cur_rem = 0.4 ms`), then enter tickless 100 ms:
        let active_rem = (2 * UNIT) / 5;
        let enter = oneshot_enter_tickless(UNIT, 0, active_rem, 100_000_000, UNIT);
        let (eff_frac, target) = match enter {
            OneshotEnterAction::Enter { new_frac, target } => (new_frac, target),
            other => panic!("expected Enter, got {other:?}"),
        };
        assert_eq!(eff_frac, (3 * UNIT) / 5);
        assert_eq!(target, 100 * UNIT - eff_frac);
        // Woken early after 0.4 ms idle -> total 1.0 ms credited cleanly!
        let (ms_after, _, frac_after, next_after) =
            oneshot_exit_tickless(target, eff_frac, target - (2 * UNIT) / 5, UNIT);
        assert_eq!((ms_after, frac_after, next_after), (1, 0, UNIT));
    }
}
