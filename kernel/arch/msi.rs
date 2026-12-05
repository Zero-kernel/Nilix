//! PCI MSI / MSI-X Interrupt Vector Allocator & LAPIC Dispatch Table.
//!
//! Reserves a dedicated range of 16 IDT interrupt vectors (`0x40..0x50`) backed
//! by SWAPGS + KPTI-safe naked stubs in `interrupts.rs` and dispatches incoming
//! device MSI/MSI-X interrupts lock-free with per-vector counters and LAPIC EOI.

use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// First IDT vector reserved for PCI MSI / MSI-X devices.
pub const MSI_VECTOR_BASE: u8 = 0x40;

/// Number of MSI / MSI-X interrupt vectors managed by this allocator (`0x40..0x50`).
pub const MSI_VECTOR_COUNT: usize = 16;

/// Standard x86 LAPIC MSI message address base (`0xFEE0_0000`).
pub const LAPIC_MSI_ADDR_BASE: u64 = 0xFEE0_0000;

/// Bitmask of currently allocated MSI slots (`0..MSI_VECTOR_COUNT`).
static MSI_ALLOCATED_MASK: AtomicU32 = AtomicU32::new(0);

/// Lock-free handler function pointers (`fn(u8)`) indexed by `vector - MSI_VECTOR_BASE`.
static MSI_HANDLERS: [AtomicUsize; MSI_VECTOR_COUNT] =
    [const { AtomicUsize::new(0) }; MSI_VECTOR_COUNT];

/// Lock-free interrupt delivery counters indexed by `vector - MSI_VECTOR_BASE`.
static MSI_IRQ_COUNTS: [AtomicU64; MSI_VECTOR_COUNT] =
    [const { AtomicU64::new(0) }; MSI_VECTOR_COUNT];

/// Compute the direct x86 LAPIC MSI message address targeting `dest_lapic_id`
/// in physical destination mode (Intel SDM Vol. 3A §10.11.1).
#[inline]
pub const fn msi_message_address(dest_lapic_id: u32) -> u64 {
    LAPIC_MSI_ADDR_BASE | (((dest_lapic_id & 0xFF) as u64) << 12)
}

/// Compute the direct x86 LAPIC MSI message data for edge-triggered fixed
/// delivery of `vector` (Intel SDM Vol. 3A §10.11.2).
#[inline]
pub const fn msi_message_data(vector: u8) -> u32 {
    vector as u32
}

/// Return the BSP's LAPIC ID for default MSI routing.
#[inline]
pub fn default_target_lapic_id() -> u32 {
    #[cfg(target_os = "none")]
    {
        crate::apic::bsp_lapic_id()
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

/// Allocate a free MSI interrupt vector (`0x40..0x50`) and install an optional
/// IRQ-safe handler callback (`fn(vector: u8)`).
///
/// The handler runs in hardware IRQ context with interrupts disabled and MUST
/// NEVER sleep, allocate, or acquire locks that can deadlock with interrupted
/// code.
pub fn alloc_msi_vector(handler: Option<fn(u8)>) -> Option<u8> {
    let mut cur = MSI_ALLOCATED_MASK.load(Ordering::Acquire);
    loop {
        let mut chosen = None;
        for slot in 0..MSI_VECTOR_COUNT {
            if (cur & (1u32 << slot)) == 0 {
                chosen = Some(slot);
                break;
            }
        }
        let slot = chosen?;
        let next = cur | (1u32 << slot);
        match MSI_ALLOCATED_MASK.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let fn_addr = handler.map(|f| f as usize).unwrap_or(0);
                MSI_HANDLERS[slot].store(fn_addr, Ordering::Release);
                return Some(MSI_VECTOR_BASE + slot as u8);
            }
            Err(observed) => cur = observed,
        }
    }
}

/// Release a previously allocated MSI interrupt vector.
///
/// The caller MUST disable or mask the device's MSI / MSI-X source before
/// calling this function so no in-flight IRQ can observe a recycled vector.
pub fn free_msi_vector(vector: u8) {
    let Some(slot) = vector_to_slot(vector) else {
        return;
    };
    MSI_HANDLERS[slot].store(0, Ordering::Release);
    let bit = 1u32 << slot;
    let _ =
        MSI_ALLOCATED_MASK.fetch_update(Ordering::AcqRel, Ordering::Acquire, |m| Some(m & !bit));
}

/// Return the cumulative number of interrupts received on MSI `vector`.
#[inline]
pub fn msi_irq_count(vector: u8) -> u64 {
    match vector_to_slot(vector) {
        Some(slot) => MSI_IRQ_COUNTS[slot].load(Ordering::Acquire),
        None => 0,
    }
}

#[inline]
const fn vector_to_slot(vector: u8) -> Option<usize> {
    if vector < MSI_VECTOR_BASE {
        return None;
    }
    let slot = (vector - MSI_VECTOR_BASE) as usize;
    if slot < MSI_VECTOR_COUNT {
        Some(slot)
    } else {
        None
    }
}

/// Common IRQ dispatch body called from `interrupts.rs` IDT stubs (`0x40..0x50`).
#[inline]
pub(crate) fn dispatch_msi_irq(slot: usize) {
    if slot < MSI_VECTOR_COUNT {
        let _ = MSI_IRQ_COUNTS[slot].fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.wrapping_add(1))
        });
        let fn_addr = MSI_HANDLERS[slot].load(Ordering::Acquire);
        if fn_addr != 0 {
            // SAFETY: `fn_addr` was written exclusively from a valid `fn(u8)` in `alloc_msi_vector`.
            let handler: fn(u8) = unsafe { core::mem::transmute(fn_addr) };
            handler(MSI_VECTOR_BASE + slot as u8);
        }
    }
    #[cfg(target_os = "none")]
    unsafe {
        crate::apic::lapic_eoi();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicU8;
    use spin::Mutex;

    static MSI_TEST_SERIAL: Mutex<()> = Mutex::new(());
    static LAST_VECTOR: AtomicU8 = AtomicU8::new(0);

    fn record_vector(vec: u8) {
        LAST_VECTOR.store(vec, Ordering::Release);
    }

    #[test]
    fn msi_vector_alloc_dispatch_exhaustion_and_free() {
        let _serial = MSI_TEST_SERIAL.lock();

        let mut allocated = [0u8; MSI_VECTOR_COUNT];
        for (i, slot) in allocated.iter_mut().enumerate() {
            let v = alloc_msi_vector(Some(record_vector)).expect("allocate MSI vector");
            assert_eq!(v, MSI_VECTOR_BASE + i as u8);
            *slot = v;
        }
        // Pool is now full.
        assert_eq!(alloc_msi_vector(None), None);

        // Dispatch slot 3 and verify counter + handler callback.
        let v3 = allocated[3];
        let before = msi_irq_count(v3);
        LAST_VECTOR.store(0, Ordering::Release);
        dispatch_msi_irq(3);
        assert_eq!(msi_irq_count(v3), before + 1);
        assert_eq!(LAST_VECTOR.load(Ordering::Acquire), v3);

        // Free slot 3 and re-allocate -> returns the freed vector cleanly.
        free_msi_vector(v3);
        let reused = alloc_msi_vector(None).expect("reallocate freed vector");
        assert_eq!(reused, v3);

        for v in allocated {
            free_msi_vector(v);
        }
    }

    #[test]
    fn msi_message_address_and_data_encoding() {
        assert_eq!(msi_message_address(0), 0xFEE0_0000);
        assert_eq!(msi_message_address(5), 0xFEE0_5000);
        assert_eq!(msi_message_data(0x42), 0x42);
    }
}
