//! AC97 32-bit DMA ring allocation and RAII page rollback guard (`#655`).
//!
//! Pure `core` logic shared between the bare-metal kernel (`kernel/src/pci_hw.rs`)
//! and the standalone hosted test suite (`ac97-dma-ring`).
use core::ptr;

pub const AC97_BDL_ENTRIES: usize = 32;
pub const AC97_MAX_IN_FLIGHT: usize = AC97_BDL_ENTRIES - 1;
pub const AC97_SLOT_BYTES: usize = 4096; // 2048 16-bit samples = 1024 stereo frames (~21.3 ms @ 48 kHz)

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Ac97BdlEntry {
    pub phys_addr: u32,
    pub samples: u16,
    pub flags: u16,
}

/// Stack-backed RAII rollback guard that frees recorded single-page DMA
/// allocations on drop unless [`disarm`](Self::disarm) is called after
/// initialization succeeds.
pub struct DmaPageRollbackGuard<F: FnMut(u64), const N: usize> {
    pages: [u64; N],
    len: usize,
    armed: bool,
    free_fn: F,
}

impl<F: FnMut(u64), const N: usize> DmaPageRollbackGuard<F, N> {
    pub fn new(free_fn: F) -> Self {
        Self {
            pages: [0u64; N],
            len: 0,
            armed: true,
            free_fn,
        }
    }

    pub fn record(&mut self, phys: u64) {
        debug_assert!(self.len < N);
        if self.len < N {
            self.pages[self.len] = phys;
            self.len += 1;
        }
    }

    /// Track a newly allocated page before returning its mapping to the caller.
    pub fn alloc_page(
        &mut self,
        alloc: impl FnOnce() -> Option<(u64, *mut u8)>,
    ) -> Option<(u64, *mut u8)> {
        if self.len == N {
            return None;
        }
        let page = alloc()?;
        self.record(page.0);
        Some(page)
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<F: FnMut(u64), const N: usize> Drop for DmaPageRollbackGuard<F, N> {
    fn drop(&mut self) {
        if self.armed {
            for i in (0..self.len).rev() {
                (self.free_fn)(self.pages[i]);
            }
        }
    }
}

/// PO_CR.RR is self-clearing. Never install a BDL while reset is pending.
pub fn ac97_reset_complete(mut read_cr: impl FnMut() -> u8) -> bool {
    for _ in 0..10_000 {
        if read_cr() & 0x02 == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

/// Allocate and populate the AC97 32-entry BDL page and 32 PCM slot pages
/// strictly below 4 GiB, rolling back all allocated frames on any failure.
pub fn allocate_ac97_dma_ring<A, F>(
    mut alloc_below_4g: A,
    free_page: F,
) -> Option<(
    u32,
    *mut Ac97BdlEntry,
    [*mut u8; AC97_BDL_ENTRIES],
    [u32; AC97_BDL_ENTRIES],
)>
where
    A: FnMut() -> Option<(u32, *mut u8)>,
    F: FnMut(u64),
{
    let mut rollback = DmaPageRollbackGuard::<F, { AC97_BDL_ENTRIES + 1 }>::new(free_page);

    let (bdl_phys, bdl_va_u8) = alloc_below_4g()?;
    rollback.record(bdl_phys as u64);
    let bdl_va = bdl_va_u8 as *mut Ac97BdlEntry;

    let mut slot_va = [ptr::null_mut::<u8>(); AC97_BDL_ENTRIES];
    let mut slot_phys = [0u32; AC97_BDL_ENTRIES];
    for i in 0..AC97_BDL_ENTRIES {
        let (p32, va) = alloc_below_4g()?;
        rollback.record(p32 as u64);
        slot_va[i] = va;
        slot_phys[i] = p32;
        unsafe {
            ptr::write_volatile(
                bdl_va.add(i),
                Ac97BdlEntry {
                    phys_addr: p32,
                    samples: (AC97_SLOT_BYTES / 2) as u16,
                    flags: 0,
                },
            );
        }
    }

    rollback.disarm();
    Some((bdl_phys, bdl_va, slot_va, slot_phys))
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate alloc;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    #[test]
    fn ac97_po_cr_rr_timeout_fails_closed_and_last_poll_can_succeed() {
        for clear_at in [1, 10_000, 10_001] {
            let mut reads = 0;
            let ready = ac97_reset_complete(|| {
                reads += 1;
                if reads < clear_at {
                    0x03
                } else {
                    0x01
                }
            });
            assert_eq!(ready, clear_at <= 10_000);
            assert_eq!(reads, clear_at.min(10_000));
        }
    }

    #[test]
    fn xhci_dma_rollback_covers_core_array_scratchpads_and_late_start_failure() {
        const PAGES: usize = 4 + 1 + 512;
        // Include a failed start after every page succeeded.
        for fail_at in 0..=PAGES {
            let mut freed = Vec::new();
            let mut guard = DmaPageRollbackGuard::<_, PAGES>::new(|p| freed.push(p));
            for i in 0..PAGES {
                let page = guard.alloc_page(|| {
                    (i != fail_at).then_some(((i + 1) as u64 * 4096, ptr::null_mut()))
                });
                if page.is_none() {
                    assert_eq!(i, fail_at);
                    break;
                }
            }
            drop(guard);
            assert_eq!(freed.len(), fail_at);
            assert!(freed
                .into_iter()
                .eq((1..=fail_at as u64).rev().map(|i| i * 4096)));
        }
        let mut published =
            DmaPageRollbackGuard::<_, PAGES>::new(|_| panic!("published page freed"));
        for i in 1..=PAGES {
            published
                .alloc_page(|| Some((i as u64 * 4096, ptr::null_mut())))
                .unwrap();
        }
        assert!(published.alloc_page(|| panic!("guard full")).is_none());
        published.disarm();
    }

    #[test]
    fn ac97_dma_ring_success_populates_all_32_bdl_entries_and_disarms_rollback() {
        let mut bdl_backing = [Ac97BdlEntry::default(); AC97_BDL_ENTRIES];
        let mut slot_backing = [[0u8; 16]; AC97_BDL_ENTRIES];
        let freed: RefCell<Vec<u64>> = RefCell::new(Vec::new());
        let mut step = 0usize;

        let res = allocate_ac97_dma_ring(
            || {
                let idx = step;
                step += 1;
                if idx == 0 {
                    Some((0x1000_0000u32, bdl_backing.as_mut_ptr() as *mut u8))
                } else {
                    let s = idx - 1;
                    let phys = 0x2000_0000u32 + (s as u32) * 0x1000;
                    Some((phys, slot_backing[s].as_mut_ptr()))
                }
            },
            |phys| freed.borrow_mut().push(phys),
        );

        let (bdl_phys, bdl_va, slot_va, slot_phys) = res.expect("full allocation must succeed");
        assert_eq!(bdl_phys, 0x1000_0000);
        assert_eq!(bdl_va, bdl_backing.as_mut_ptr());
        assert!(freed.borrow().is_empty(), "disarmed guard must not free");
        for i in 0..AC97_BDL_ENTRIES {
            let expected_phys = 0x2000_0000u32 + (i as u32) * 0x1000;
            assert_eq!(slot_phys[i], expected_phys);
            assert_eq!(slot_va[i], slot_backing[i].as_mut_ptr());
            assert_eq!(
                bdl_backing[i],
                Ac97BdlEntry {
                    phys_addr: expected_phys,
                    samples: (AC97_SLOT_BYTES / 2) as u16,
                    flags: 0,
                }
            );
        }
    }

    #[test]
    fn ac97_dma_ring_partial_failure_rolls_back_prior_pages_lifo_at_every_step() {
        for fail_at in 0..=AC97_BDL_ENTRIES {
            let mut bdl_backing = [Ac97BdlEntry::default(); AC97_BDL_ENTRIES];
            let mut slot_backing = [[0u8; 16]; AC97_BDL_ENTRIES];
            let mut allocated = Vec::new();
            let freed: RefCell<Vec<u64>> = RefCell::new(Vec::new());
            let mut step = 0usize;

            let res = allocate_ac97_dma_ring(
                || {
                    let idx = step;
                    step += 1;
                    if idx == fail_at {
                        return None;
                    }
                    if idx == 0 {
                        let phys = 0x1000_0000u32;
                        allocated.push(phys as u64);
                        Some((phys, bdl_backing.as_mut_ptr() as *mut u8))
                    } else {
                        let s = idx - 1;
                        let phys = 0x2000_0000u32 + (s as u32) * 0x1000;
                        allocated.push(phys as u64);
                        Some((phys, slot_backing[s].as_mut_ptr()))
                    }
                },
                |phys| freed.borrow_mut().push(phys),
            );

            assert!(res.is_none(), "allocation must fail at step {fail_at}");
            let expected_lifo: Vec<u64> = allocated.into_iter().rev().collect();
            assert_eq!(
                *freed.borrow(),
                expected_lifo,
                "step {fail_at} must roll back all prior pages in exact LIFO order"
            );
        }
    }

    #[test]
    fn dma_page_rollback_guard_armed_disarmed_and_empty_drop() {
        let freed: RefCell<Vec<u64>> = RefCell::new(Vec::new());
        {
            let _empty = DmaPageRollbackGuard::<_, 4>::new(|p| freed.borrow_mut().push(p));
        }
        assert!(freed.borrow().is_empty());

        {
            let mut armed = DmaPageRollbackGuard::<_, 4>::new(|p| freed.borrow_mut().push(p));
            armed.record(0x1000);
            armed.record(0x2000);
            armed.record(0x3000);
        }
        assert_eq!(*freed.borrow(), alloc::vec![0x3000, 0x2000, 0x1000]);

        freed.borrow_mut().clear();
        {
            let mut disarmed = DmaPageRollbackGuard::<_, 4>::new(|p| freed.borrow_mut().push(p));
            disarmed.record(0x4000);
            disarmed.record(0x5000);
            disarmed.disarm();
        }
        assert!(freed.borrow().is_empty());
    }
}
