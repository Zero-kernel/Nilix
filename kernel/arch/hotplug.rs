//! Runtime CPU Hotplug State Machine (`cpu_up` / `cpu_down`).
//!
//! Coordinates safe online/offline transitions for secondary CPUs (`cpu_id > 0`),
//! enforcing that the Bootstrap Processor (CPU 0) cannot be offlined and invoking
//! registered subsystem callbacks to migrate IRQs, timers, RCU callbacks, and
//! scheduler runqueues before parking an offline CPU.

use core::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use spin::Mutex;

use cpu_local::MAX_CPUS;

/// Per-CPU hotplug lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CpuHotplugState {
    /// CPU is offline / halted and excluded from scheduling and IRQ routing.
    Offline = 0,
    /// CPU is executing AP trampoline / bring-up hooks.
    BringingUp = 1,
    /// CPU is online and eligible for tasks, timers, and interrupts.
    Online = 2,
    /// CPU is draining runqueues, migrating IRQs/timers, and flushing RCU.
    PreparingDown = 3,
    /// CPU is executing final teardown before entering `HLT`.
    Dying = 4,
}

impl CpuHotplugState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::BringingUp,
            2 => Self::Online,
            3 => Self::PreparingDown,
            4 => Self::Dying,
            _ => Self::Offline,
        }
    }
}

/// CPU hotplug transition error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotplugError {
    /// CPU index out of range (`>= MAX_CPUS`).
    InvalidCpu,
    /// Attempted to offline BSP (CPU 0) or the last remaining online CPU.
    CannotOfflineBsp,
    /// CPU is already in the requested state.
    InvalidState,
    /// A subsystem migration hook vetoed or failed the transition.
    CallbackFailed,
}

/// Subsystem hook bundle invoked during `cpu_up` / `cpu_down`.
#[derive(Clone, Copy)]
pub struct HotplugCallbacks {
    pub name: &'static str,
    pub on_prepare_down: fn(cpu_id: usize) -> Result<(), ()>,
    pub on_online: fn(cpu_id: usize) -> Result<(), ()>,
}

const MAX_HOTPLUG_CALLBACKS: usize = 8;

struct HotplugTable {
    count: usize,
    entries: [Option<HotplugCallbacks>; MAX_HOTPLUG_CALLBACKS],
}

impl HotplugTable {
    const fn new() -> Self {
        Self {
            count: 0,
            entries: [None; MAX_HOTPLUG_CALLBACKS],
        }
    }
}

static CPU_STATES: [AtomicU8; MAX_CPUS] = {
    let mut arr = [const { AtomicU8::new(CpuHotplugState::Offline as u8) }; MAX_CPUS];
    // BSP (CPU 0) starts online.
    arr[0] = AtomicU8::new(CpuHotplugState::Online as u8);
    arr
};

/// Bitmask of currently online CPUs (up to 64 CPUs).
static ONLINE_CPU_MASK: AtomicU64 = AtomicU64::new(1);
static HOTPLUG_LOCK: Mutex<()> = Mutex::new(());
static HOTPLUG_CALLBACKS: Mutex<HotplugTable> = Mutex::new(HotplugTable::new());

/// Register a subsystem hotplug migration callback (IRQs, timers, RCU, runqueues).
pub fn register_hotplug_callbacks(cb: HotplugCallbacks) -> Result<(), HotplugError> {
    let mut tbl = HOTPLUG_CALLBACKS.lock();
    if tbl.count >= MAX_HOTPLUG_CALLBACKS {
        return Err(HotplugError::CallbackFailed);
    }
    let idx = tbl.count;
    tbl.entries[idx] = Some(cb);
    tbl.count += 1;
    Ok(())
}

/// Query the current hotplug state of `cpu_id`.
#[inline]
pub fn cpu_state(cpu_id: usize) -> CpuHotplugState {
    if cpu_id >= MAX_CPUS {
        return CpuHotplugState::Offline;
    }
    CpuHotplugState::from_u8(CPU_STATES[cpu_id].load(Ordering::Acquire))
}

/// Returns `true` if `cpu_id` is currently [`CpuHotplugState::Online`].
#[inline]
pub fn is_cpu_online(cpu_id: usize) -> bool {
    cpu_state(cpu_id) == CpuHotplugState::Online
}

/// Snapshot the 64-bit online CPU bitmask.
#[inline]
pub fn online_cpu_mask() -> u64 {
    ONLINE_CPU_MASK.load(Ordering::Acquire)
}

/// Count currently online CPUs.
#[inline]
pub fn online_cpu_count() -> u32 {
    online_cpu_mask().count_ones()
}

/// Mark a CPU online during boot SMP bring-up without running hotplug transition hooks.
pub fn mark_boot_cpu_online(cpu_id: usize) {
    if cpu_id < MAX_CPUS {
        CPU_STATES[cpu_id].store(CpuHotplugState::Online as u8, Ordering::Release);
        if cpu_id < 64 {
            ONLINE_CPU_MASK.fetch_or(1u64 << cpu_id, Ordering::AcqRel);
        }
    }
}

/// Bring an offline secondary CPU online (`Offline -> BringingUp -> Online`).
pub fn cpu_up(cpu_id: usize) -> Result<(), HotplugError> {
    if cpu_id >= MAX_CPUS {
        return Err(HotplugError::InvalidCpu);
    }
    let _guard = HOTPLUG_LOCK.lock();
    if cpu_state(cpu_id) != CpuHotplugState::Offline {
        return Err(HotplugError::InvalidState);
    }

    CPU_STATES[cpu_id].store(CpuHotplugState::BringingUp as u8, Ordering::Release);

    // Copy callbacks before invoking to avoid lock nesting.
    let (count, entries) = {
        let tbl = HOTPLUG_CALLBACKS.lock();
        (tbl.count, tbl.entries)
    };
    for i in 0..count {
        if let Some(cb) = entries[i] {
            if (cb.on_online)(cpu_id).is_err() {
                CPU_STATES[cpu_id].store(CpuHotplugState::Offline as u8, Ordering::Release);
                return Err(HotplugError::CallbackFailed);
            }
        }
    }

    CPU_STATES[cpu_id].store(CpuHotplugState::Online as u8, Ordering::Release);
    if cpu_id < 64 {
        ONLINE_CPU_MASK.fetch_or(1u64 << cpu_id, Ordering::AcqRel);
    }
    Ok(())
}

/// Take an online secondary CPU offline (`Online -> PreparingDown -> Dying -> Offline`).
///
/// Refuses to offline CPU 0 (BSP) or the last remaining online CPU. Runs all
/// registered migration callbacks (IRQ, timer, RCU, scheduler) in reverse order;
/// if any callback fails, rolls the CPU cleanly back to `Online`.
pub fn cpu_down(cpu_id: usize) -> Result<(), HotplugError> {
    if cpu_id >= MAX_CPUS {
        return Err(HotplugError::InvalidCpu);
    }
    if cpu_id == 0 {
        return Err(HotplugError::CannotOfflineBsp);
    }
    let _guard = HOTPLUG_LOCK.lock();
    if cpu_state(cpu_id) != CpuHotplugState::Online {
        return Err(HotplugError::InvalidState);
    }
    if online_cpu_count() <= 1 {
        return Err(HotplugError::CannotOfflineBsp);
    }

    CPU_STATES[cpu_id].store(CpuHotplugState::PreparingDown as u8, Ordering::Release);
    if cpu_id < 64 {
        ONLINE_CPU_MASK.fetch_and(!(1u64 << cpu_id), Ordering::AcqRel);
    }

    let (count, entries) = {
        let tbl = HOTPLUG_CALLBACKS.lock();
        (tbl.count, tbl.entries)
    };
    for i in (0..count).rev() {
        if let Some(cb) = entries[i] {
            if (cb.on_prepare_down)(cpu_id).is_err() {
                // Roll back cleanly to Online.
                if cpu_id < 64 {
                    ONLINE_CPU_MASK.fetch_or(1u64 << cpu_id, Ordering::AcqRel);
                }
                CPU_STATES[cpu_id].store(CpuHotplugState::Online as u8, Ordering::Release);
                return Err(HotplugError::CallbackFailed);
            }
        }
    }

    CPU_STATES[cpu_id].store(CpuHotplugState::Dying as u8, Ordering::Release);
    CPU_STATES[cpu_id].store(CpuHotplugState::Offline as u8, Ordering::Release);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicUsize;

    static DOWN_CALLS: AtomicUsize = AtomicUsize::new(0);
    static UP_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn test_down(_cpu: usize) -> Result<(), ()> {
        DOWN_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn test_up(_cpu: usize) -> Result<(), ()> {
        UP_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[test]
    fn cpu_hotplug_state_machine_and_bsp_protection() {
        // BSP (CPU 0) is always online and cannot be offlined.
        assert!(is_cpu_online(0));
        assert_eq!(cpu_down(0), Err(HotplugError::CannotOfflineBsp));

        register_hotplug_callbacks(HotplugCallbacks {
            name: "test-migrator",
            on_prepare_down: test_down,
            on_online: test_up,
        })
        .unwrap();

        // Bring CPU 3 up, verify mask, take it down, verify mask & callbacks.
        assert!(!is_cpu_online(3));
        cpu_up(3).unwrap();
        assert!(is_cpu_online(3));
        assert_ne!(online_cpu_mask() & (1 << 3), 0);
        assert!(UP_CALLS.load(Ordering::Relaxed) >= 1);

        // Duplicate cpu_up fails cleanly.
        assert_eq!(cpu_up(3), Err(HotplugError::InvalidState));

        cpu_down(3).unwrap();
        assert_eq!(cpu_state(3), CpuHotplugState::Offline);
        assert_eq!(online_cpu_mask() & (1 << 3), 0);
        assert!(DOWN_CALLS.load(Ordering::Relaxed) >= 1);

        // Out-of-range CPU rejected.
        assert_eq!(cpu_up(MAX_CPUS), Err(HotplugError::InvalidCpu));
    }
}
