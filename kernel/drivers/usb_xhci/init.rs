//! Bounded xHCI register access and bring-up sequencing. Register accessors
//! are supplied by the PCI transport so the same path can run under hosted tests.

pub const XHCI_MMIO_VIRT_SIZE: usize = 8 * 1024 * 1024;
pub const MAX_SCRATCHPADS: usize = 4096 / 8; // one page of 64-bit pointers

/// Cover the operational registers, all ports and doorbells used by the
/// driver, and interrupter zero. Offsets are relative to the BAR base.
pub fn registers_fit(
    mapped_bytes: u64,
    cap_len: u64,
    slots: u8,
    ports: u8,
    dboff: u64,
    rtsoff: u64,
) -> bool {
    let fits = |offset: u64, bytes| {
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= mapped_bytes)
    };
    cap_len >= 0x20
        && cap_len & 7 == 0 // 64-bit CRCR and DCBAAP
        && slots != 0
        && fits(cap_len, 0x400 + u64::from(ports.min(32)) * 0x10)
        && fits(rtsoff, 0x40)
        && fits(dboff, (u64::from(slots.min(32)) + 1) * 4)
}

const HCH: u32 = 1;
const CNR: u32 = 1 << 11;
const HCE: u32 = 1 << 12;
const RS: u32 = 1;
const HCRST: u32 = 2;
const INTE: u32 = 4;
const HALT_NS: u64 = 16_000_000;
const RESET_NS: u64 = 100_000_000;

fn wait_until(
    timeout_ns: u64,
    now: &mut impl FnMut() -> u64,
    mut ready: impl FnMut() -> bool,
) -> bool {
    let start = now();
    // During early boot the clock may still depend on masked timer ticks.
    // Bound stalled-clock polls independently of the monotonic deadline.
    for _ in 0..timeout_ns / 10 {
        if ready() {
            return true;
        }
        if now().saturating_sub(start) >= timeout_ns {
            return false;
        }
        core::hint::spin_loop();
    }
    false
}

/// Outcome of [`start`], distinguishing confirmed DMA quiescence from
/// uncertain hardware teardown so callers never free DMA pages while the
/// controller may still perform bus-master accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartOutcome {
    /// Controller started cleanly (`HCH == 0 && CNR == 0 && HCE == 0`).
    Running,
    /// Controller did not start, and rollback confirmed both `HCH == 1` (or
    /// start was never armed) and Bus Master disabled. Safe to free DMA pages.
    FailedQuiesced,
    /// Controller failed to start and could not be confirmed halted with Bus
    /// Master disabled. Caller MUST quarantine published DMA pages.
    FailedDmaActive,
}

/// Run with memory decoding enabled and bus mastering disabled. A controller
/// that fails to halt must never receive HCRST or new DMA addresses.
pub fn halt_and_reset(
    mut read_cmd: impl FnMut() -> u32,
    mut write_cmd: impl FnMut(u32),
    mut read_sts: impl FnMut() -> u32,
    mut now: impl FnMut() -> u64,
) -> bool {
    write_cmd(read_cmd() & !RS);
    if !wait_until(HALT_NS, &mut now, || {
        let sts = read_sts();
        sts != u32::MAX && (sts & HCH != 0)
    }) {
        return false;
    }
    write_cmd(HCRST);
    wait_until(RESET_NS, &mut now, || {
        read_cmd() & HCRST == 0 && read_sts() & CNR == 0
    })
}

/// All fallible provisioning must be finished before this transition.
/// Roll back RS and bus mastering before returning; only [`StartOutcome::FailedQuiesced`]
/// permits the caller to release published DMA frames.
pub fn start(
    mut bus_master: impl FnMut(bool) -> bool,
    publish_erst: impl FnOnce(),
    mut write_cmd: impl FnMut(u32),
    mut read_sts: impl FnMut() -> u32,
    mut now: impl FnMut() -> u64,
) -> StartOutcome {
    let halted = if bus_master(true) {
        // Writing ERSTBA can itself fetch the segment table (e.g. QEMU).
        // It must be the last step between enabling DMA and setting RS.
        publish_erst();
        write_cmd(RS | INTE);
        if wait_until(HALT_NS, &mut now, || read_sts() & (HCH | CNR | HCE) == 0) {
            return StartOutcome::Running;
        }
        write_cmd(0);
        // Flush the stop write and confirm the controller actually reached HCH=1
        // (rejecting all-ones PCI disconnect reads).
        wait_until(HALT_NS, &mut now, || {
            let sts = read_sts();
            sts != u32::MAX && (sts & HCH != 0)
        })
    } else {
        // Controller was already halted by `halt_and_reset`, and ERSTBA / RS
        // were never written; still confirm BME is cleared below before freeing.
        true
    };
    let bm_disabled = bus_master(false);
    if halted && bm_disabled {
        StartOutcome::FailedQuiesced
    } else {
        StartOutcome::FailedDmaActive
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    fn clock() -> impl FnMut() -> u64 {
        let mut ns = 0;
        move || {
            ns += 1_000_000;
            ns
        }
    }

    #[test]
    fn xhci_bar0_supports_registers_beyond_64_kib_within_the_real_mapping() {
        let fits = |bar_bytes: u64, dboff, rtsoff| {
            registers_fit(
                bar_bytes.min(XHCI_MMIO_VIRT_SIZE as u64),
                0x40,
                32,
                32,
                dboff,
                rtsoff,
            )
        };
        assert!(fits(0x40000, 0x10000, 0x20000));
        assert!(!fits(0x10000, 0x10000, 0x20000));
        assert!(fits(0x800000, 0x700000, 0x7fffc0));
        assert!(!fits(0x1000000, 0x800000, 0x1000));
        assert!(!fits(0x800000, 0x1000, u64::MAX));
    }

    #[test]
    fn xhci_halt_timeout_never_resets_and_stuck_hcrst_or_cnr_fails_closed() {
        for (sts, cmd, expected) in [
            (0, 0, &[4][..]),
            (HCH, HCRST, &[4, 2]),
            (HCH | CNR, 0, &[4, 2]),
        ] {
            let mut writes = Vec::new();
            let mut reads = 0;
            let mut tick = clock();
            assert!(!halt_and_reset(
                || {
                    reads += 1;
                    if reads == 1 {
                        5
                    } else {
                        cmd
                    }
                },
                |value| writes.push(value),
                || sts,
                &mut tick,
            ));
            assert_eq!(writes, expected);
            assert!(tick() >= if sts == 0 { HALT_NS } else { RESET_NS });
        }
    }

    #[test]
    fn xhci_waits_for_both_reset_bits_with_independent_deadlines() {
        let mut writes = Vec::new();
        let mut polls = 0;
        let mut reads = 0;
        assert!(halt_and_reset(
            || {
                reads += 1;
                if reads == 1 {
                    RS
                } else if reads < 51 {
                    HCRST
                } else {
                    0
                }
            },
            |cmd| writes.push(cmd),
            || {
                polls += 1;
                match polls {
                    1..=15 => 0,
                    16 => HCH,
                    17..=66 => HCH | CNR,
                    _ => HCH,
                }
            },
            clock(),
        ));
        assert_eq!(writes, [0, HCRST]);
        assert_eq!(polls, 67);
    }

    #[test]
    fn xhci_start_checks_hch_and_rolls_back_rs_before_disabling_dma() {
        for (enable, disable_ok, sts, expected_outcome) in [
            (true, true, HCH, StartOutcome::FailedQuiesced),
            (true, true, HCE, StartOutcome::FailedDmaActive),
            (true, true, CNR, StartOutcome::FailedDmaActive),
            (true, true, u32::MAX, StartOutcome::FailedDmaActive),
            (true, false, HCH, StartOutcome::FailedDmaActive),
            (true, true, 0, StartOutcome::Running),
            (false, true, 0, StartOutcome::FailedQuiesced),
            (false, false, 0, StartOutcome::FailedDmaActive),
        ] {
            let log = RefCell::new(Vec::new());
            assert_eq!(
                start(
                    |on| {
                        log.borrow_mut().push(if on { "enable" } else { "disable" });
                        if on {
                            enable
                        } else {
                            disable_ok
                        }
                    },
                    || log.borrow_mut().push("erst"),
                    |cmd| log.borrow_mut().push(match cmd {
                        5 => "run",
                        0 => "stop",
                        _ => panic!(),
                    }),
                    || sts,
                    clock(),
                ),
                expected_outcome
            );
            let expected: &[&str] = if expected_outcome == StartOutcome::Running {
                &["enable", "erst", "run"][..]
            } else if enable {
                &["enable", "erst", "run", "stop", "disable"]
            } else {
                &["enable", "disable"]
            };
            assert_eq!(log.into_inner(), expected);
        }
        assert!(!wait_until(1000, &mut || 0, || false));
    }
}
