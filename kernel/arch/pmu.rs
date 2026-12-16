//! Architectural x86_64 Performance Monitoring Unit (PMU) driver.
//!
//! Probes CPUID leaf `0x0A` (Intel Architectural Performance Monitoring) to discover
//! general-purpose and fixed PMU counters, programs `LAPIC LVT_PERF` -> vector `0xF9`
//! for per-CPU overflow interrupts when supported, and cleanly degrades to RDTSC /
//! timer-tick sampling on virtualized TCG targets without hardware PMU counters.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use spin::Once;
use x86_64::instructions::interrupts;
use x86_64::registers::model_specific::Msr;

use crate::apic;

/// IDT vector reserved for LAPIC PMU counter overflow interrupts (below `0xFA` profile IPI).
pub const PMU_OVERFLOW_VECTOR: u8 = 0xF9;

const MSR_IA32_PMC0: u32 = 0x0C1;
const MSR_IA32_PERFEVTSEL0: u32 = 0x186;
const MSR_IA32_PERF_GLOBAL_STATUS: u32 = 0x38E;
const MSR_IA32_PERF_GLOBAL_CTRL: u32 = 0x38F;
const MSR_IA32_PERF_GLOBAL_OVF_CTRL: u32 = 0x390;

const PERFEVTSEL_USR: u64 = 1 << 16;
const PERFEVTSEL_OS: u64 = 1 << 17;
const PERFEVTSEL_INT: u64 = 1 << 20;
const PERFEVTSEL_EN: u64 = 1 << 22;

/// Intel SDM Vol. 3B §19.2.2: `IA32_PMC0` (`0x0C1`) only accepts 32-bit writes
/// (bits 63:32 MUST be 0 to avoid `#GP(0)`); bit 31 is sign-extended to `bit_width`.
const PMC0_MAX_PERIOD: u64 = 0x7FFF_FFFF;

/// Minimum hardware PMU overflow reload period. Prevents a caller passing
/// `sample_period = 1` on `CPU_CYCLES`/`INSTRUCTIONS` from inducing an
/// uninterruptible `PMU_OVERFLOW_VECTOR` IRQ storm that starves timer ticks
/// and SMP TLB shootdown ACKs.
pub const PMC0_MIN_PERIOD: u64 = 10_000;

/// Architectural PMU capabilities discovered from `CPUID.0Ah`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmuCapabilities {
    pub version: u8,
    pub num_gp_counters: u8,
    pub bit_width: u8,
    pub event_mask_len: u8,
    pub num_fixed_counters: u8,
    pub event_unavailable_mask: u8,
}

impl PmuCapabilities {
    pub const fn supports_overflow_irq(self) -> bool {
        self.version >= 2 && self.num_gp_counters >= 1 && self.bit_width >= 32
    }

    pub const fn counter_mask(self) -> u64 {
        if self.bit_width == 0 || self.bit_width >= 64 {
            u64::MAX
        } else {
            (1u64 << self.bit_width) - 1
        }
    }

    /// Check `CPUID.0Ah.EAX[31:24]` and `EBX` to verify an architectural event bit is available.
    pub const fn is_event_available(self, ebx_bit: u8) -> bool {
        if ebx_bit >= self.event_mask_len || ebx_bit >= 7 {
            return false;
        }
        (self.event_unavailable_mask & (1u8 << ebx_bit)) == 0
    }
}

/// Encode a negative 32-bit reload value for `MSR_IA32_PMC0` (`0x0C1`).
///
/// Guarantees bits 63:32 are strictly zero (avoiding `#GP(0)` on Intel PMU) and bit 31
/// is set (`period in 1..=0x7FFF_FFFF`) so hardware sign-extends to `bit_width`.
#[inline]
pub const fn encode_pmc0_reload(period: u64) -> u64 {
    let clamped = if period == 0 {
        1
    } else if period > PMC0_MAX_PERIOD {
        PMC0_MAX_PERIOD
    } else {
        period
    };
    (0u32.wrapping_sub(clamped as u32)) as u64
}

/// Per-CPU PMU arming state (each CPU owns its own `IA32_PMC0`, `IA32_PERFEVTSEL0`,
/// `IA32_PERF_GLOBAL_CTRL`, and `LAPIC LVT_PERF`).
struct PerCpuPmuState {
    active_count: AtomicU32,
    reload_period: AtomicU64,
}

impl PerCpuPmuState {
    const fn new() -> Self {
        Self {
            active_count: AtomicU32::new(0),
            reload_period: AtomicU64::new(0),
        }
    }
}

static PMU_CAPS: Once<PmuCapabilities> = Once::new();
static PER_CPU_PMU: [PerCpuPmuState; cpu_local::MAX_CPUS] =
    [const { PerCpuPmuState::new() }; cpu_local::MAX_CPUS];

/// Probe CPUID leaf `0x0A` once and return architectural PMU capabilities.
pub fn pmu_capabilities() -> PmuCapabilities {
    *PMU_CAPS.call_once(|| {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: CPUID is always supported on x86_64.
            let max_leaf = unsafe { core::arch::x86_64::__cpuid(0) }.eax;
            if max_leaf < 0x0A {
                return PmuCapabilities::default();
            }
            let res = unsafe { core::arch::x86_64::__cpuid(0x0A) };
            PmuCapabilities {
                version: (res.eax & 0xFF) as u8,
                num_gp_counters: ((res.eax >> 8) & 0xFF) as u8,
                bit_width: ((res.eax >> 16) & 0xFF) as u8,
                event_mask_len: ((res.eax >> 24) & 0xFF) as u8,
                num_fixed_counters: (res.edx & 0x1F) as u8,
                event_unavailable_mask: (res.ebx & 0x7F) as u8,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            PmuCapabilities::default()
        }
    })
}

/// Map Linux `PERF_COUNT_HW_*` config to Intel architectural `(event_sel, umask, cpuid_ebx_bit)`.
pub const fn hw_event_encoding(hw_config: u64) -> Option<(u8, u8, u8)> {
    match hw_config {
        0 => Some((0x3C, 0x00, 0)), // PERF_COUNT_HW_CPU_CYCLES (Unhalted Core Cycles)
        1 => Some((0xC0, 0x00, 1)), // PERF_COUNT_HW_INSTRUCTIONS (Instruction Retired)
        2 => Some((0x2E, 0x4F, 3)), // PERF_COUNT_HW_CACHE_REFERENCES (LLC Reference)
        3 => Some((0x2E, 0x41, 4)), // PERF_COUNT_HW_CACHE_MISSES (LLC Miss)
        4 => Some((0xC4, 0x00, 5)), // PERF_COUNT_HW_BRANCH_INSTRUCTIONS
        5 => Some((0xC5, 0x00, 6)), // PERF_COUNT_HW_BRANCH_MISSES
        _ => None,
    }
}

/// Arm `IA32_PMC0` on the current CPU for hardware PMU overflow interrupts on
/// `PMU_OVERFLOW_VECTOR`. Returns `Some(cpu_id)` if armed on hardware PMU, or `None`
/// if the caller should use timer-tick fallback.
pub fn arm_pmu_overflow_irq(
    hw_config: u64,
    period: u64,
    exclude_user: bool,
    exclude_kernel: bool,
) -> Option<usize> {
    let caps = pmu_capabilities();
    if !caps.supports_overflow_irq() || period == 0 {
        return None;
    }
    let (event_sel, umask, ebx_bit) = hw_event_encoding(hw_config)?;
    if !caps.is_event_available(ebx_bit) {
        return None;
    }
    let clamped = period.clamp(PMC0_MIN_PERIOD, PMC0_MAX_PERIOD);
    let initial = encode_pmc0_reload(clamped);

    interrupts::without_interrupts(|| {
        let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        let slot = &PER_CPU_PMU[cpu];
        let prev = slot
            .active_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1))
            .ok()?;
        slot.reload_period.store(clamped, Ordering::Release);
        if prev == 0 {
            let mut evtsel =
                (event_sel as u64) | ((umask as u64) << 8) | PERFEVTSEL_INT | PERFEVTSEL_EN;
            if !exclude_user {
                evtsel |= PERFEVTSEL_USR;
            }
            if !exclude_kernel {
                evtsel |= PERFEVTSEL_OS;
            }
            unsafe {
                apic::lapic_write(apic::lapic::LVT_PERF, PMU_OVERFLOW_VECTOR as u32);
                Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
                Msr::new(MSR_IA32_PMC0).write(initial);
                Msr::new(MSR_IA32_PERFEVTSEL0).write(evtsel);
                Msr::new(MSR_IA32_PERF_GLOBAL_CTRL).write(1);
            }
        }
        Some(cpu)
    })
}

/// Decrement the per-CPU PMU reference count on `armed_cpu` and disarm `IA32_PMC0` / `LVT_PERF`
/// when the last armed event on that CPU is released. If called after task migration to a
/// different CPU, the reference count on `armed_cpu` drops to 0 and `acknowledge_pmu_overflow()`
/// lazily self-disarms `armed_cpu`'s MSRs and `LVT_PERF` on the next overflow (zero cross-CPU IPI).
pub fn disarm_pmu_overflow_irq(armed_cpu: usize) {
    let caps = pmu_capabilities();
    if !caps.supports_overflow_irq() || armed_cpu >= cpu_local::MAX_CPUS {
        return;
    }
    interrupts::without_interrupts(|| {
        let current_cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
        let slot = &PER_CPU_PMU[armed_cpu];
        let prev = slot
            .active_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
        if prev == Ok(1) && current_cpu == armed_cpu {
            unsafe {
                Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
                Msr::new(MSR_IA32_PERF_GLOBAL_CTRL).write(0);
                apic::lapic_write(apic::lapic::LVT_PERF, apic::lvt_bits::MASKED);
            }
        }
    });
}

/// Handle a PMU overflow interrupt on `PMU_OVERFLOW_VECTOR (0xF9)` on the current CPU:
/// reload `IA32_PMC0` with a safe 32-bit sign-extended value, clear ONLY counter 0's
/// overflow bit in `IA32_PERF_GLOBAL_OVF_CTRL`, and unmask `LVT_PERF`.
pub fn acknowledge_pmu_overflow() -> bool {
    let caps = pmu_capabilities();
    if !caps.supports_overflow_irq() {
        return false;
    }
    let cpu = cpu_local::current_cpu_id().min(cpu_local::MAX_CPUS - 1);
    let slot = &PER_CPU_PMU[cpu];
    if slot.active_count.load(Ordering::Acquire) == 0 {
        // Lazy self-disarm after a cross-CPU `disarm_pmu_overflow_irq(cpu)` call
        // decremented this CPU's active count to 0.
        unsafe {
            Msr::new(MSR_IA32_PERFEVTSEL0).write(0);
            Msr::new(MSR_IA32_PERF_GLOBAL_CTRL).write(0);
            Msr::new(MSR_IA32_PERF_GLOBAL_OVF_CTRL).write(1u64);
            apic::lapic_write(apic::lapic::LVT_PERF, apic::lvt_bits::MASKED);
        }
        return false;
    }
    unsafe {
        let status = Msr::new(MSR_IA32_PERF_GLOBAL_STATUS).read();
        if (status & 1) != 0 {
            let period = slot
                .reload_period
                .load(Ordering::Acquire)
                .clamp(PMC0_MIN_PERIOD, PMC0_MAX_PERIOD);
            let reload = encode_pmc0_reload(period);
            Msr::new(MSR_IA32_PMC0).write(reload);
            // Clear ONLY bit 0 (PMC0 overflow) — never write reserved/read-only upper bits.
            Msr::new(MSR_IA32_PERF_GLOBAL_OVF_CTRL).write(1u64);
        }
        // Intel SDM: LAPIC automatically sets the mask bit on LVT_PERF upon delivery.
        apic::lapic_write(apic::lapic::LVT_PERF, PMU_OVERFLOW_VECTOR as u32);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmu_event_encodings_and_masks() {
        assert_eq!(hw_event_encoding(0), Some((0x3C, 0x00, 0)));
        assert_eq!(hw_event_encoding(1), Some((0xC0, 0x00, 1)));
        assert_eq!(hw_event_encoding(2), Some((0x2E, 0x4F, 3)));
        assert_eq!(hw_event_encoding(3), Some((0x2E, 0x41, 4)));
        assert_eq!(hw_event_encoding(4), Some((0xC4, 0x00, 5)));
        assert_eq!(hw_event_encoding(5), Some((0xC5, 0x00, 6)));
        assert_eq!(hw_event_encoding(99), None);

        let caps = PmuCapabilities {
            version: 4,
            num_gp_counters: 4,
            bit_width: 48,
            event_mask_len: 7,
            num_fixed_counters: 3,
            event_unavailable_mask: 0b0000_0010, // bit 1 (instructions) unavailable
        };
        assert!(caps.supports_overflow_irq());
        assert_eq!(caps.counter_mask(), (1u64 << 48) - 1);
        assert!(caps.is_event_available(0));
        assert!(!caps.is_event_available(1));
        assert!(caps.is_event_available(5));

        // Verify PMC0 reload never sets bits 63:32 (prevents #GP(0) on IA32_PMC0).
        let r = encode_pmc0_reload(100_000);
        assert_eq!(r >> 32, 0);
        assert_eq!(r, (0u32.wrapping_sub(100_000)) as u64);
        let r_max = encode_pmc0_reload(u64::MAX);
        assert_eq!(r_max >> 32, 0);
        assert_eq!(r_max, 0x8000_0001);
    }

    #[test]
    fn pmu_min_period_enforced() {
        assert!(PMC0_MIN_PERIOD >= 10_000);
        let clamped_low = 1u64.clamp(PMC0_MIN_PERIOD, PMC0_MAX_PERIOD);
        assert_eq!(clamped_low, PMC0_MIN_PERIOD);
        let reload = encode_pmc0_reload(clamped_low);
        assert_eq!(reload >> 32, 0);
        assert_eq!(reload, (0u32.wrapping_sub(PMC0_MIN_PERIOD as u32)) as u64);
    }
}
