//! VirtQueue implementation for Zero-OS
//!
//! This module provides a generic virtqueue implementation that can be shared
//! across different VirtIO device drivers (block, network, etc.).

use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use spin::Mutex;

use crate::{mb, rmb, wmb, VringAvail, VringDesc, VringUsed, VringUsedElem};

/// Execute `f` with local interrupts masked on bare-metal x86_64 so VirtIO IRQ
/// handlers on the same CPU cannot self-deadlock against process-context queue
/// locks. Restores the caller's IF bit via RAII even on unwind.
#[inline]
fn without_irq<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        struct IrqRestore(bool);
        impl Drop for IrqRestore {
            #[inline]
            fn drop(&mut self) {
                if self.0 {
                    // SAFETY: Restores caller's previously-enabled IF flag; no `nomem`
                    // so the compiler cannot reorder lock operations past `sti`.
                    unsafe {
                        core::arch::asm!("sti", options(nostack, preserves_flags));
                    }
                }
            }
        }
        let rflags: u64;
        // SAFETY: `pushfq; pop` touches the stack so do not mark `nomem`/`nostack`.
        unsafe {
            core::arch::asm!(
                "pushfq",
                "pop {flags}",
                "cli",
                flags = out(reg) rflags,
                options(preserves_flags)
            );
        }
        let _restore = IrqRestore((rflags & (1 << 9)) != 0);
        f()
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        f()
    }
}

/// Unified descriptor free-list and allocation bitmap protected by one lock.
struct DescPool {
    free_list: Vec<u16>,
    alloc_bitmap: Vec<bool>,
}

/// Generic virtqueue implementation shared by VirtIO drivers.
///
/// This provides the core virtqueue functionality including:
/// - Descriptor allocation/deallocation
/// - Available ring management
/// - Used ring polling
pub struct VirtQueue {
    /// Queue size (number of descriptors).
    size: u16,
    /// Queue notify offset (for PCI transport).
    notify_off: u16,
    /// Descriptor table (DMA-able memory).
    desc: *mut VringDesc,
    /// Available ring.
    avail: *mut VringAvail,
    /// Used ring.
    used: *mut VringUsed,
    /// Unified descriptor free stack and allocation bitmap (IRQ-safe).
    desc_pool: Mutex<DescPool>,
    /// Serializes available-ring index/slot updates (IRQ-safe).
    avail_lock: Mutex<()>,
    /// Serializes used-ring consumption and cursor updates (IRQ-safe).
    used_lock: Mutex<()>,
    /// Last seen used index.
    last_used_idx: AtomicU16,
    /// Physical address of descriptor table.
    desc_phys: u64,
    /// Physical address of available ring.
    avail_phys: u64,
    /// Physical address of used ring.
    used_phys: u64,
    /// Set when device-controlled ring metadata violates the VirtIO
    /// monotonicity/bounds contract.  A poisoned queue is quarantined until
    /// the owning driver performs a full reset/reinitialization; silently
    /// resynchronizing would orphan in-flight descriptor chains.
    fatal: AtomicBool,
}

// SAFETY: VirtQueue contains raw pointers to DMA-able memory
// which is only accessed within synchronized contexts.
unsafe impl Send for VirtQueue {}
unsafe impl Sync for VirtQueue {}

impl VirtQueue {
    /// Calculate the total DMA memory needed for a virtqueue (bytes).
    ///
    /// Returns the size needed for descriptor table, available ring, and used ring,
    /// each aligned to 4KB for DMA compatibility.
    pub fn layout_size(queue_size: u16) -> usize {
        let desc_size = core::mem::size_of::<VringDesc>() * queue_size as usize;
        // Include +2 for used_event/avail_event per VirtIO spec
        let avail_size = 4 + 2 * queue_size as usize + 2; // flags + idx + ring + used_event
        let used_size = 4 + 8 * queue_size as usize + 2; // flags + idx + ring + avail_event

        // Align each section to 4KB for DMA
        let desc_pages = desc_size.div_ceil(4096);
        let avail_pages = avail_size.div_ceil(4096);
        let used_pages = used_size.div_ceil(4096);

        (desc_pages + avail_pages + used_pages) * 4096
    }

    /// Create a new virtqueue at the given physical base address.
    ///
    /// # Arguments
    /// * `base_phys` - Physical address of the DMA buffer for the queue
    /// * `queue_size` - Number of descriptors in the queue
    /// * `phys_to_virt_offset` - Offset to convert physical to virtual address
    /// * `notify_off` - Notify offset for this queue (from transport)
    ///
    /// # Safety
    /// The caller must ensure:
    /// - The memory region at `base_phys` is valid, DMA-able, and mapped
    /// - The region is large enough (use `layout_size()` to calculate)
    pub unsafe fn new(
        base_phys: u64,
        queue_size: u16,
        phys_to_virt_offset: u64,
        notify_off: u16,
    ) -> Self {
        let desc_size = core::mem::size_of::<VringDesc>() * queue_size as usize;
        // Include +2 for used_event per VirtIO spec
        let avail_size = 4 + 2 * queue_size as usize + 2;

        // Calculate aligned offsets
        let desc_pages = desc_size.div_ceil(4096);
        let avail_pages = avail_size.div_ceil(4096);

        let desc_phys = base_phys;
        let avail_phys = desc_phys + (desc_pages * 4096) as u64;
        let used_phys = avail_phys + (avail_pages * 4096) as u64;

        // Convert to virtual addresses using the provided mapping offset
        let desc = (desc_phys + phys_to_virt_offset) as *mut VringDesc;
        let avail = (avail_phys + phys_to_virt_offset) as *mut VringAvail;
        let used = (used_phys + phys_to_virt_offset) as *mut VringUsed;

        // Initialize free list (push in reverse order so 0 is first to be allocated)
        let mut free_list = Vec::with_capacity(queue_size as usize);
        for i in (0..queue_size).rev() {
            free_list.push(i);
        }

        // Initialize allocation bitmap (all descriptors start as free)
        let alloc_bitmap = vec![false; queue_size as usize];

        // Zero out ALL ring memory, not just the header structs
        // This prevents info leaks from stale memory and ensures consistent state.
        // Descriptor table: queue_size * sizeof(VringDesc)
        core::ptr::write_bytes(desc, 0, queue_size as usize);
        // Available ring: flags(2) + idx(2) + ring(2 * queue_size) + used_event(2)
        let avail_bytes = 4 + 2 * queue_size as usize + 2;
        core::ptr::write_bytes(avail as *mut u8, 0, avail_bytes);
        // Used ring: flags(2) + idx(2) + ring(8 * queue_size) + avail_event(2)
        let used_bytes = 4 + 8 * queue_size as usize + 2;
        core::ptr::write_bytes(used as *mut u8, 0, used_bytes);

        Self {
            size: queue_size,
            notify_off,
            desc,
            avail,
            used,
            desc_pool: Mutex::new(DescPool {
                free_list,
                alloc_bitmap,
            }),
            avail_lock: Mutex::new(()),
            used_lock: Mutex::new(()),
            last_used_idx: AtomicU16::new(0),
            desc_phys,
            avail_phys,
            used_phys,
            fatal: AtomicBool::new(false),
        }
    }

    /// Queue size (number of descriptors).
    #[inline]
    pub fn size(&self) -> u16 {
        self.size
    }

    /// Reset descriptor, available, and used rings in place after the owning
    /// VirtIO device has completed a full reset acknowledgement (VirtIO 1.2 §2.4).
    ///
    /// Performs zero heap allocations: reuses existing `free_list` capacity,
    /// clears `alloc_bitmap`, zeroes the DMA ring memory, and resets
    /// `last_used_idx` and `fatal`.
    ///
    /// # Safety
    /// Caller MUST guarantee the VirtIO device has completed a full reset
    /// acknowledgement so hardware is no longer accessing any ring memory.
    pub unsafe fn reset_in_place(&mut self) {
        let queue_size = self.size;
        core::ptr::write_bytes(self.desc, 0, queue_size as usize);
        let avail_bytes = 4 + 2 * queue_size as usize + 2;
        core::ptr::write_bytes(self.avail as *mut u8, 0, avail_bytes);
        let used_bytes = 4 + 8 * queue_size as usize + 2;
        core::ptr::write_bytes(self.used as *mut u8, 0, used_bytes);

        without_irq(|| {
            let mut pool = self.desc_pool.lock();
            pool.free_list.clear();
            for i in (0..queue_size).rev() {
                pool.free_list.push(i);
            }
            for slot in pool.alloc_bitmap.iter_mut() {
                *slot = false;
            }
        });
        self.last_used_idx.store(0, Ordering::Release);
        self.fatal.store(false, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
    }

    /// Notify offset for this queue (PCI transport).
    #[inline]
    pub fn notify_offset(&self) -> u16 {
        self.notify_off
    }

    /// Physical address of the descriptor table.
    #[inline]
    pub fn desc_table_phys(&self) -> u64 {
        self.desc_phys
    }

    /// Physical address of the available ring.
    #[inline]
    pub fn avail_ring_phys(&self) -> u64 {
        self.avail_phys
    }

    /// Physical address of the used ring.
    #[inline]
    pub fn used_ring_phys(&self) -> u64 {
        self.used_phys
    }

    /// Allocate a descriptor from the free list.
    ///
    /// Returns `None` if no descriptors are available.
    pub fn alloc_desc(&self) -> Option<u16> {
        if self.fatal.load(Ordering::Acquire) {
            return None;
        }
        without_irq(|| {
            let mut pool = self.desc_pool.lock();
            let idx = pool.free_list.pop()?;
            pool.alloc_bitmap[idx as usize] = true;
            Some(idx)
        })
    }

    /// Free a descriptor back to the free list.
    ///
    /// # R43-3 + R44-8 FIX: Added bounds check, allocation tracking, and double-free detection
    /// - Validates index is within queue bounds
    /// - Checks descriptor was actually allocated before freeing
    /// - Ignores duplicate free attempts in O(1) via `alloc_bitmap`
    pub fn free_desc(&self, idx: u16) {
        if idx >= self.size {
            return;
        }

        without_irq(|| {
            let mut pool = self.desc_pool.lock();
            if !pool
                .alloc_bitmap
                .get(idx as usize)
                .copied()
                .unwrap_or(false)
            {
                return;
            }
            pool.alloc_bitmap[idx as usize] = false;
            pool.free_list.push(idx);
        });
    }

    /// Get the number of available descriptors.
    pub fn available_descs(&self) -> usize {
        without_irq(|| self.desc_pool.lock().free_list.len())
    }

    /// Push a descriptor chain to the available ring.
    ///
    /// # Safety
    /// The caller must ensure the descriptor chain is properly set up.
    pub unsafe fn push_avail(&self, head: u16) {
        if self.fatal.load(Ordering::Acquire) || head >= self.size || self.size == 0 {
            return;
        }
        without_irq(|| {
            let _guard = self.avail_lock.lock();
            if self.fatal.load(Ordering::Acquire) {
                return;
            }
            let idx = read_volatile(addr_of!((*self.avail).idx));
            let ring_idx = (idx % self.size) as usize;

            // The variable-length ring begins after the two u16 header fields.
            let ring_ptr = self.avail.cast::<u8>().add(4).cast::<u16>();
            write_volatile(ring_ptr.add(ring_idx), head);

            // Memory barrier before updating idx
            wmb();

            // Update index and ensure visibility before any subsequent doorbell kick.
            write_volatile(addr_of_mut!((*self.avail).idx), idx.wrapping_add(1));
            mb();
        });
    }

    /// Check if there are used entries to process.
    pub fn has_used(&self) -> bool {
        if self.fatal.load(Ordering::Acquire) {
            return false;
        }
        unsafe {
            let used_idx = read_volatile(addr_of!((*self.used).idx));
            let last = self.last_used_idx.load(Ordering::Acquire);
            used_idx != last
        }
    }

    /// Pop a used entry from the used ring.
    ///
    /// Returns `None` if no used entries are available or the queue is quarantined.
    ///
    /// # R44-5 FIX: Validates used.idx jumps to prevent reading stale ring slots.
    /// A malformed jump poisons the queue; the owner must reset before reuse.
    pub fn pop_used(&self) -> Option<VringUsedElem> {
        if self.fatal.load(Ordering::Acquire) {
            return None;
        }
        without_irq(|| {
            let _guard = self.used_lock.lock();
            if self.fatal.load(Ordering::Acquire) {
                return None;
            }
            unsafe {
                let used_idx = read_volatile(addr_of!((*self.used).idx));
                let last = self.last_used_idx.load(Ordering::Acquire);

                // Calculate how many entries are available
                let available = used_idx.wrapping_sub(last);
                if available == 0 {
                    return None;
                }

                // Reject implausible jumps in used.idx
                if available > self.size {
                    self.fatal.store(true, Ordering::Release);
                    return None;
                }

                rmb();

                let ring_idx = (last % self.size) as usize;
                let ring_ptr = self.used.cast::<u8>().add(4).cast::<VringUsedElem>();
                let elem = read_volatile(ring_ptr.add(ring_idx));

                // Validate descriptor ID returned by the device.
                if elem.id >= self.size as u32 {
                    self.fatal.store(true, Ordering::Release);
                    return None;
                }

                self.last_used_idx
                    .store(last.wrapping_add(1), Ordering::Release);

                Some(elem)
            }
        })
    }

    #[inline]
    fn desc_ptr(&self, idx: u16) -> *mut VringDesc {
        if idx >= self.size || self.fatal.load(Ordering::Acquire) {
            panic!("virtio descriptor index outside a live queue");
        }
        // SAFETY: the descriptor table covers exactly size entries.
        unsafe { self.desc.add(idx as usize) }
    }

    /// Fill a descriptor without borrowing device-shared memory.
    ///
    /// # Safety
    /// The caller must own this descriptor until the chain is published.
    pub unsafe fn write_desc(&self, idx: u16, desc: VringDesc) {
        write_volatile(self.desc_ptr(idx), desc);
    }

    /// Read a descriptor by value without borrowing device-shared memory.
    ///
    /// # Safety
    /// The caller must ensure that no concurrent writer owns the descriptor.
    pub unsafe fn read_desc(&self, idx: u16) -> VringDesc {
        read_volatile(self.desc_ptr(idx))
    }

    /// Whether the queue has been quarantined after malformed device input.
    #[inline]
    pub fn is_fatal(&self) -> bool {
        self.fatal.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn volatile_descriptor_and_split_rings_wrap_at_the_last_slot() {
        let size = 4;
        let mut backing = vec![0u64; VirtQueue::layout_size(size) / 8];
        let base = backing.as_mut_ptr() as u64;
        // SAFETY: aligned backing covers all three regions for the whole test.
        unsafe {
            let queue = VirtQueue::new(base, size, 0, 0);
            let head = queue.alloc_desc().unwrap();
            let desc = VringDesc {
                addr: 0x1234_5678_9abc_def0,
                len: 512,
                flags: crate::VRING_DESC_F_WRITE,
                next: 0,
            };
            queue.write_desc(head, desc);
            let snapshot = queue.read_desc(head);
            assert_eq!(snapshot.addr, desc.addr);
            assert_eq!(snapshot.len, desc.len);
            assert_eq!(snapshot.flags, desc.flags);
            let avail = queue.avail.cast::<u8>().add(4).cast::<u16>();
            let used = queue.used.cast::<u8>().add(4).cast::<VringUsedElem>();
            write_volatile(addr_of_mut!((*queue.avail).idx), u16::MAX);
            write_volatile(avail.add(3), u16::MAX);
            write_volatile(avail.add(4), 0xabcd); // used_event
            queue.last_used_idx.store(u16::MAX, Ordering::Relaxed);
            queue.push_avail(head);
            assert_eq!(read_volatile(avail.add(3)), head);
            assert_eq!(read_volatile(avail.add(4)), 0xabcd);
            assert_eq!(read_volatile(addr_of!((*queue.avail).idx)), 0);
            write_volatile(
                used.add(3),
                VringUsedElem {
                    id: u32::from(head),
                    len: 512,
                },
            );
            write_volatile(addr_of_mut!((*queue.used).idx), 0);
            assert!(queue.has_used());
            assert_eq!(queue.pop_used().unwrap().len, 512);
            assert!(!queue.has_used());
            assert!(queue.pop_used().is_none());
            assert!(!queue.is_fatal());
        }
    }

    #[test]
    fn pop_used_stays_quarantined_after_fatal_poison() {
        let size = 4u16;
        let layout = VirtQueue::layout_size(size);
        let mut backing = vec![0u8; layout + 4096];
        let base_addr = (backing.as_mut_ptr() as usize + 4095) & !4095;
        let vq = unsafe { VirtQueue::new(base_addr as u64, size, 0, 0) };

        // Poison the queue via an out-of-bounds used.idx jump.
        unsafe {
            write_volatile(addr_of_mut!((*vq.used).idx), size + 2);
        }
        assert!(vq.pop_used().is_none());
        assert!(vq.is_fatal());

        // Even if a malicious device later restores a valid used.idx and ring entry,
        // pop_used() must remain quarantined.
        unsafe {
            write_volatile(addr_of_mut!((*vq.used).idx), 1);
            write_volatile(
                vq.used.cast::<u8>().add(4).cast::<VringUsedElem>(),
                VringUsedElem { id: 0, len: 16 },
            );
        }
        assert!(vq.pop_used().is_none());
        assert!(vq.alloc_desc().is_none());
    }
}
