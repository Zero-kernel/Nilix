//! Test-profile observations of the actual dual roots at construction.
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use x86_64::PhysAddr;

// Only the mitigation_probe profile contains this debugger rendezvous. The
// collector validates both relocated symbols before releasing the first root
// constructor; ordinary kernel profiles never wait for a debugger.
#[no_mangle]
pub static ZERO_MITIGATION_PROBE_RELEASE: AtomicU8 = AtomicU8::new(0);
static RENDEZVOUS_STARTED: AtomicBool = AtomicBool::new(false);
/// Physical address of a currently-live observed user root's private entry-stack
/// frame 0 (cleared on teardown so freed & reused frames never false-positive).
static LIVE_OBSERVED_ENTRY_STACK_PHYS: AtomicU64 = AtomicU64::new(0);

/// Notify the probe that a user root's private entry-stack frame is being freed.
pub(crate) fn note_entry_stack_freed(frame_phys: u64) {
    let _ = LIVE_OBSERVED_ENTRY_STACK_PHYS.compare_exchange(
        frame_phys & ADDRESS,
        0,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn zero_mitigation_probe_anchor() {
    // A retained leaf whose first bytes contain no relocation-dependent operand.
    unsafe {
        core::arch::asm!("nop", options(nomem, nostack, preserves_flags));
    }
}

const ADDRESS: u64 = 0x000f_ffff_ffff_f000;
const PRESENT: u64 = 1;
const WRITABLE: u64 = 2;
const USER: u64 = 4;
const HUGE: u64 = 1 << 7;
const NO_EXECUTE: u64 = 1 << 63;

/// Caller owns both roots and their stable table hierarchy through this read.
/// Volatile loads also tolerate hardware updates of the accessed/dirty bits.
unsafe fn word(table: u64, index: usize) -> u64 {
    let pointer = mm::phys_to_virt(PhysAddr::new(table & ADDRESS)).as_ptr::<u64>();
    core::ptr::read_volatile(pointer.add(index))
}

fn translate(
    mut root: u64,
    address: u64,
    mut read: impl FnMut(u64, usize) -> u64,
) -> Option<(u64, bool)> {
    let mut accessible = true;
    for shift in [39, 30, 21, 12] {
        let entry = read(root, ((address >> shift) & 511) as usize);
        if entry & PRESENT == 0 {
            return None;
        }
        accessible &= entry & USER != 0;
        if shift == 12 || ((shift == 30 || shift == 21) && entry & HUGE != 0) {
            let offset_mask = (1u64 << shift) - 1;
            return Some((
                (entry & ADDRESS & !offset_mask) | (address & offset_mask),
                accessible,
            ));
        }
        root = entry & ADDRESS;
    }
    None
}

fn assert_low_mapping_safe(mapping: Option<(u64, bool)>) {
    // Approach A permits user allocations at low virtual addresses.
    // Only a retained supervisor alias violates this probe's boundary contract.
    assert!(
        !mapping.is_some_and(|(_, accessible)| !accessible),
        "low supervisor alias retained"
    );
}

/// Inspect roots before publication, while the constructor still owns their
/// allocation and the shared hierarchy has the constructor's existing lifetime.
/// No pointer, table borrow or physical ownership escapes this observation.
pub(crate) unsafe fn inspect(kernel: u64, user: u64) {
    assert!(kernel != user && kernel & 4095 == 0 && user & 4095 == 0);
    for index in 0..256 {
        // Accessed/dirty are hardware state, not mapping identity.
        assert_eq!(word(kernel, index) & !0x60, word(user, index) & !0x60);
    }
    for index in 256..511 {
        assert_eq!(word(user, index) & PRESENT, 0);
    }
    let kernel_island = word(kernel, 511);
    let user_island = word(user, 511);
    assert_ne!(kernel_island & ADDRESS, user_island & ADDRESS);
    assert_eq!(user_island & (PRESENT | USER), PRESENT);
    let image_pdpt = crate::fork::KPTI_IMAGE_PDPT_INDEX;
    let entry_pdpt = security::KPTI_USER_ENTRY_STACK_PDPT_INDEX;
    for index in 0..512 {
        if index == image_pdpt {
            let user_pd = word(user_island, index);
            let kernel_pd = word(kernel_island, index);
            assert_eq!(
                user_pd & (PRESENT | WRITABLE | USER | HUGE),
                PRESENT | WRITABLE
            );
            // Minimal entry island uses a private PD (never aliasing the full kernel PD).
            assert_ne!(user_pd & ADDRESS, kernel_pd & ADDRESS);
        } else if index == entry_pdpt {
            let entry_pd = word(user_island, index);
            let kernel_pd = word(kernel_island, index);
            assert_eq!(
                entry_pd & (PRESENT | WRITABLE | USER | HUGE),
                PRESENT | WRITABLE
            );
            assert_ne!(entry_pd & ADDRESS, kernel_pd & ADDRESS);
        } else {
            // All other PDPT entries (including KSTACK_REGION 506..=507, heap 508,
            // and MMIO 509) must be completely absent in the user root.
            assert_eq!(word(user_island, index) & PRESENT, 0);
        }
    }
    let layout = security::get_kernel_layout();
    let stack_sample = 0u8;
    let isolated_samples = [
        layout.text_start,
        layout.data_start,
        layout.heap_start,
        &stack_sample as *const u8 as u64,
    ];
    for address in isolated_samples {
        let original = translate(kernel, address, |table, index| word(table, index));
        let user_view = translate(user, address, |table, index| word(table, index));
        assert!(original.is_some(), "kernel sample missing from kernel root");
        assert!(
            user_view.is_none(),
            "kernel sample unexpectedly retained in user root"
        );
    }
    // Positive proof: every page of `.kpti.text`, `.kpti.data`, and usable
    // `.kpti.bss` IS mapped identically (supervisor-only) in the user root,
    // while EVERY designated IST guard page stays unmapped in both roots.
    let kpti = security::kpti_island_ranges();
    assert!(kpti.is_valid(), "KPTI entry-island linker ranges invalid");
    for &(start, end, is_bss) in &[
        (kpti.text_start, kpti.text_end, false),
        (kpti.data_start, kpti.data_end, false),
        (kpti.bss_start, kpti.bss_end, true),
    ] {
        let mut any_present = false;
        let mut addr = start;
        while addr < end {
            let is_guard = is_bss && security::is_kpti_bss_guard_page(addr);
            let original = translate(kernel, addr, |table, index| word(table, index));
            let user_view = translate(user, addr, |table, index| word(table, index));
            match (original, user_view) {
                (Some((kphys, kuser)), Some((uphys, uuser))) => {
                    assert!(!is_guard, "designated IST guard page unexpectedly mapped");
                    assert_eq!(kphys, uphys, "KPTI island physical mismatch");
                    assert!(!kuser && !uuser, "KPTI island became user accessible");
                    any_present = true;
                }
                (None, None) => {
                    assert!(is_guard, "required usable KPTI page unexpectedly unmapped");
                }
                _ => panic!("KPTI island presence mismatch between kernel and user roots"),
            }
            addr += 4096;
        }
        if start < end {
            assert!(any_present, "KPTI island section had no present pages");
        }
    }
    // Verify the live BSP TSS IST[0] (#DF), IST[1] (NMI), and IST[2] (#DB) top
    // usable pages are inside the user root (supervisor-only), so a #DF, NMI, or
    // deferred #DB (CVE-2018-8897) under user CR3 never triple-faults on an
    // unmapped IST stack.
    for ist_idx in 0..3usize {
        let ist_top = security::bsp_ist_stack_top(ist_idx);
        assert_ne!(ist_top, 0, "BSP IST stack top not recorded");
        let top_page = ist_top.checked_sub(4096).expect("BSP IST underflow");
        let k_view = translate(kernel, top_page, |table, index| word(table, index));
        let u_view = translate(user, top_page, |table, index| word(table, index));
        assert!(
            k_view.is_some() && u_view.is_some(),
            "active BSP IST stack top page missing from user root"
        );
        assert_eq!(k_view.unwrap().0, u_view.unwrap().0);
        assert!(!u_view.unwrap().1, "BSP IST stack became user accessible");
    }
    // Exhaustive walk of the user image PD (`PML4[511]/PDPT[510]`): reject any
    // huge-page mapping or any present 4 KiB leaf outside `.kpti.text`,
    // `.kpti.data`, or usable `.kpti.bss`, and verify exact supervisor W^X flags.
    let user_image_pd = word(user_island, image_pdpt) & ADDRESS;
    const IMAGE_WINDOW_BASE: u64 = 0xFFFF_FFFF_8000_0000;
    for pd_idx in 0..512usize {
        let pde = word(user_image_pd, pd_idx);
        if pde & PRESENT == 0 {
            continue;
        }
        assert_eq!(pde & USER, 0, "user image PDE became user accessible");
        assert_eq!(
            pde & HUGE,
            0,
            "user image PD unexpectedly contains 2 MiB huge page"
        );
        let pt_phys = pde & ADDRESS;
        let pd_base = IMAGE_WINDOW_BASE + (pd_idx as u64) * 0x20_0000;
        for pt_idx in 0..512usize {
            let pte = word(pt_phys, pt_idx);
            if pte & PRESENT == 0 {
                continue;
            }
            let vaddr = pd_base + (pt_idx as u64) * 4096;
            assert_eq!(pte & USER, 0, "user image PTE became user accessible");
            if vaddr >= kpti.text_start && vaddr < kpti.text_end {
                assert_eq!(
                    pte & (WRITABLE | NO_EXECUTE),
                    0,
                    "KPTI text leaf in user root must be R-X"
                );
            } else if (vaddr >= kpti.data_start && vaddr < kpti.data_end)
                || (vaddr >= kpti.bss_start
                    && vaddr < kpti.bss_end
                    && !security::is_kpti_bss_guard_page(vaddr))
            {
                assert_eq!(
                    pte & (WRITABLE | NO_EXECUTE),
                    WRITABLE | NO_EXECUTE,
                    "KPTI data/bss leaf in user root must be RW-NX"
                );
            } else {
                panic!(
                    "user root retains unexpected kernel page outside .kpti.* at {:#x}",
                    vaddr
                );
            }
        }
    }
    // Exhaustive walk of the private per-address-space entry-stack PD
    // (`PML4[511]/PDPT[511]`): ONLY `PD[511]/PT[0..4]` may be present,
    // supervisor-only RW-NX, and distinct across user address spaces.
    let user_entry_pd = word(user_island, entry_pdpt) & ADDRESS;
    for pd_idx in 0..512usize {
        let pde = word(user_entry_pd, pd_idx);
        if pd_idx != security::KPTI_USER_ENTRY_STACK_PD_INDEX {
            assert_eq!(
                pde & PRESENT,
                0,
                "unexpected PDE in user PDPT[511] entry-stack directory"
            );
            continue;
        }
        assert_eq!(pde & (PRESENT | WRITABLE | USER | HUGE), PRESENT | WRITABLE);
        let pt_phys = pde & ADDRESS;
        for pt_idx in 0..512usize {
            let pte = word(pt_phys, pt_idx);
            if pt_idx < security::KPTI_USER_ENTRY_STACK_PAGES {
                assert_eq!(
                    pte & (PRESENT | WRITABLE | USER | NO_EXECUTE),
                    PRESENT | WRITABLE | NO_EXECUTE,
                    "private KPTI entry-stack leaf must be supervisor RW-NX"
                );
                let frame_phys = pte & ADDRESS;
                assert_ne!(frame_phys, 0);
                if pt_idx == 0 {
                    let prev = LIVE_OBSERVED_ENTRY_STACK_PHYS.compare_exchange(
                        0,
                        frame_phys,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    if let Err(live_phys) = prev {
                        assert_ne!(
                            frame_phys, live_phys,
                            "two simultaneously live user roots aliased the same KPTI entry-stack frame"
                        );
                    }
                }
            } else {
                assert_eq!(
                    pte & PRESENT,
                    0,
                    "unexpected PTE in user private entry-stack PT"
                );
            }
        }
    }
    let low_mapping = translate(user, 0x10_0000, |table, index| word(table, index));
    assert_low_mapping_safe(low_mapping);
    // Approach A: a supervisor translation here is the identity alias;
    // a user page a task mapped at 1 MiB is not.
    let low_alias = low_mapping.is_some_and(|(_, accessible)| !accessible);
    klog::klog_always!("MITIGATION-MAP PASS kernel={:x} user={:x} shared_user=true recursive_absent=true private_island=true lower_island_absent=true text_retained=false data_retained=false heap_retained=false stack_retained=false low_alias={} full_isolation=true", kernel, user, low_alias);
    // Flush synchronously so a subsequent GDB breakpoint in mitigation_check.py
    // cannot freeze QEMU while the tail of this 245-byte marker is still queued.
    drivers::vga_buffer::flush_serial_sync();
    if !RENDEZVOUS_STARTED.swap(true, Ordering::AcqRel) {
        zero_mitigation_probe_anchor();
        klog::klog_always!(
            "MITIGATION-ANCHOR symbol=zero_mitigation_probe_anchor runtime={:#x} release={:#x}",
            zero_mitigation_probe_anchor as *const () as usize,
            &ZERO_MITIGATION_PROBE_RELEASE as *const AtomicU8 as usize,
        );
        drivers::vga_buffer::flush_serial_sync();
        while ZERO_MITIGATION_PROBE_RELEASE.load(Ordering::Acquire) == 0 {
            core::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_permissions_include_every_level() {
        let read = |table, _| match table {
            0x1000 => 0x2000 | PRESENT | USER,
            0x2000 => 0x3000 | PRESENT,
            0x3000 => 0x4000 | PRESENT | USER,
            _ => 0x5000 | PRESENT | USER,
        };
        assert_eq!(translate(0x1000, 123, read), Some((0x5000 + 123, false)));
    }

    #[test]
    fn missing_level_is_not_a_mapping() {
        let mapping = translate(0x1000, 0, |_, _| 0);
        assert_eq!(mapping, None);
        assert_low_mapping_safe(mapping);
    }

    #[test]
    fn low_user_mapping_is_valid_after_identity_removal() {
        let mapping = translate(0x1000, 0x10_0000, |table, _| match table {
            0x1000 => 0x2000 | PRESENT | USER,
            0x2000 => 0x3000 | PRESENT | USER,
            0x3000 => 0x4000 | PRESENT | USER,
            _ => 0x9000 | PRESENT | USER,
        });
        assert_eq!(mapping, Some((0x9000, true)));
        assert_low_mapping_safe(mapping);
    }

    #[test]
    #[should_panic(expected = "low supervisor alias retained")]
    fn low_supervisor_huge_identity_alias_is_rejected() {
        let mapping = translate(0x1000, 0x10_0000, |table, _| match table {
            0x1000 => 0x2000 | PRESENT,
            0x2000 => 0x3000 | PRESENT,
            _ => PRESENT | HUGE,
        });
        assert_eq!(mapping, Some((0x10_0000, false)));
        assert_low_mapping_safe(mapping);
    }

    #[test]
    fn huge_leaf_uses_its_actual_page_offset() {
        assert_eq!(
            translate(0x1000, 0x203456, |table, _| if table == 0x1000 {
                0x2000 | 5
            } else {
                0x4000_0000 | 5 | HUGE
            }),
            Some((0x4020_3456, true))
        );
    }
}
