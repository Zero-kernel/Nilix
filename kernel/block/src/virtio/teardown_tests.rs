//! Exercise the real block recovery and Drop paths with a RAM-backed PCI
//! register window. Each fixture owns its fault injections and observation log.

use super::*;
use crate::pci::BusMasterDisableOutcome;
use alloc::vec;
use virtio::{VirtioPciBarWindow, VirtioPciCommonCfg, VirtioPciWindowAccess};

const BDF: PciDeviceId = PciDeviceId::from_bdf(0, 4, 0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Reset,
    DisablePci { quarantined: bool },
    Detach,
}

pub(super) struct DeviceIo {
    pub(super) refuse_status: u32,
    fail_reset: usize,
    events: Mutex<Vec<Event>>,
}

impl DeviceIo {
    pub(super) fn reset_acked(&self) -> bool {
        let mut events = self.events.lock();
        events.push(Event::Reset);
        events.len() != self.fail_reset
    }

    pub(super) fn disable_pci(
        &self,
        id: PciDeviceId,
        quarantined: bool,
    ) -> BusMasterDisableOutcome {
        assert_eq!(id, BDF);
        self.events.lock().push(Event::DisablePci { quarantined });
        BusMasterDisableOutcome::Cleared
    }

    pub(super) fn detach(&self, id: PciDeviceId) -> bool {
        assert_eq!(id, BDF);
        self.events.lock().push(Event::Detach);
        true
    }

    fn assert_stopped(&self, resets: usize, quarantined: bool) {
        let mut expected = vec![Event::Reset; resets];
        expected.push(Event::DisablePci { quarantined });
        expected.push(Event::Detach);
        assert_eq!(*self.events.lock(), expected);
    }
}

// The device must drop before its register and queue backing.
struct Fixture {
    device: Arc<VirtioBlkDevice>,
    io: Arc<DeviceIo>,
    cfg: *mut VirtioPciCommonCfg,
    _registers: Vec<u64>,
    _queue: tests::HostVirtQueueBacking,
}

fn fixture(refuse_status: u32, fail_reset: usize) -> Fixture {
    mm::publish_heap_budgets();
    let mut registers = vec![0u64; 512];
    let cfg = registers.as_mut_ptr().cast::<VirtioPciCommonCfg>();
    let window = |offset, len, access| {
        VirtioPciBarWindow::try_new(0x4000, 4096, offset, len, access).unwrap()
    };
    let addrs = VirtioPciAddrs {
        virtio_device_type: VIRTIO_DEVICE_BLK as u16,
        common_cfg: window(0, 0x80, VirtioPciWindowAccess::Common),
        notify: window(0x100, 2, VirtioPciWindowAccess::Notify),
        device_cfg: window(0x200, 8, VirtioPciWindowAccess::Device),
        ..VirtioPciAddrs::default()
    };
    // SAFETY: the aligned page covers all three capabilities. The fake
    // device returns 3 for both halves of its feature register, so the high
    // half advertises VERSION_1 and ACCESS_PLATFORM.
    let transport = unsafe {
        write_volatile(addr_of_mut!((*cfg).device_feature), 3);
        write_volatile(addr_of_mut!((*cfg).queue_size), 8);
        write_volatile(addr_of_mut!((*cfg).queue_enable), 1);
        write_volatile(
            addr_of_mut!((*cfg).device_status),
            VIRTIO_STATUS_DRIVER_OK as u8,
        );
        write_volatile(cfg.cast::<u8>().add(0x200).cast::<u64>(), 4096);
        VirtioTransport::Pci(VirtioPciTransport::from_addrs(addrs, cfg as u64 - 0x4000).unwrap())
    };
    let io = Arc::new(DeviceIo {
        refuse_status,
        fail_reset,
        events: Mutex::new(Vec::new()),
    });
    let (core, backing) = tests::build_host_core(8);
    let device = Arc::new(VirtioBlkDevice {
        name: String::from("vda"),
        transport,
        pci_id: Some(BDF),
        iommu_attached: true,
        teardown_armed: AtomicBool::new(true),
        test_io: Some(Arc::clone(&io)),
        dma_domain: 0,
        msi: Mutex::new(None),
        // The hosted queue is backed by ordinary test memory. The fake DMA
        // pool test separately observes that unacked ring owners never drop.
        virtqueue_dma: Mutex::new(None),
        geometry: BlockGeometry::from_virtio(4096, 512).unwrap(),
        physical_block_size: 512,
        read_only: false,
        features: unsafe { transport.device_features() } & SUPPORTED_FEATURES,
        core,
        // The host fixture owns the backing storage. A zero-byte charge
        // leaves the shared ledger unchanged for concurrent BIO accounting tests.
        _heap_charge: try_reserve_heap(HeapClass::Device, 0)
            .unwrap()
            .commit()
            .unwrap(),
    });
    Fixture {
        device,
        io,
        cfg,
        _registers: registers,
        _queue: backing,
    }
}

#[test]
fn virtio_blk_access_platform_survives_reset_and_success_keeps_dma_live() {
    let f = fixture(0, 0);
    assert_eq!(f.device.features, VIRTIO_F_VERSION_1 | (1u64 << 33));
    assert_eq!(VIRTIO_F_VERSION_1 & SUPPORTED_FEATURES, VIRTIO_F_VERSION_1);
    f.device.reset_device(&f.device.core.lock.lock()).unwrap();
    assert!(!f.device.core.device_failed.load(Ordering::Acquire));
    assert_eq!(*f.io.events.lock(), [Event::Reset]);
    unsafe {
        assert_eq!(read_volatile(addr_of!((*f.cfg).driver_feature)), 3);
        assert_eq!(read_volatile(addr_of!((*f.cfg).queue_enable)), 1);
    }
    drop(f.device);
    f.io.assert_stopped(2, false);
}

#[test]
fn publication_rollback_disables_pci_before_final_arc_and_never_touches_mmio_again() {
    let f = fixture(0, 0);
    let guard = crate::ProbedBlockDevice::new(f.device.clone(), "vda");
    drop(guard);
    f.io.assert_stopped(1, false);
    assert!(f.device.core.device_failed.load(Ordering::Acquire));
    unsafe {
        // Only hardware clears PCI queue_enable in response to reset. This
        // fixture records the requested status transition and leaves it alone.
        assert_eq!(read_volatile(addr_of!((*f.cfg).queue_enable)), 1);
        assert_eq!(read_volatile(addr_of!((*f.cfg).device_status)), 0);
        // A replacement could now own the same virtual address.
        write_volatile(addr_of_mut!((*f.cfg).device_status), 0x55);
    }
    assert_eq!(
        f.device.reset_device(&f.device.core.lock.lock()),
        Err(BlockError::Offline)
    );
    f.device.rollback_unpublished().unwrap();
    drop(f.device);
    f.io.assert_stopped(1, false);
    assert_eq!(
        unsafe { read_volatile(addr_of!((*f.cfg).device_status)) },
        0x55
    );
}

#[test]
fn preparation_failure_resets_status_before_publishing_any_queue_address() {
    for (feature_word, queue_max) in [(0, 8), (1, 0), (3, 0)] {
        let f = fixture(0, 0);
        f.device.teardown_armed.store(false, Ordering::Release);
        // SAFETY: the private register page stays live throughout negotiation.
        // These failures precede allocation, MSI-X setup and queue activation.
        unsafe {
            write_volatile(addr_of_mut!((*f.cfg).device_feature), feature_word);
            write_volatile(addr_of_mut!((*f.cfg).queue_size), queue_max);
            write_volatile(addr_of_mut!((*f.cfg).queue_enable), 0);
            let result = VirtioBlkDevice::probe_with_transport(
                f.device.transport,
                Some(BDF),
                true,
                0,
                "vda",
                None,
            );
            assert_eq!(result.err(), Some(BlockError::NotSupported));
            assert_eq!(read_volatile(addr_of!((*f.cfg).device_status)), 0);
            assert_eq!(read_volatile(addr_of!((*f.cfg).queue_enable)), 0);
            assert_eq!(read_volatile(addr_of!((*f.cfg).queue_desc)), 0);
            assert_eq!(
                read_volatile(addr_of!((*f.cfg).driver_feature)),
                feature_word
            );
        }
    }
}

#[test]
fn initial_driver_ok_rejection_transfers_cleanup_to_the_device_exactly_once() {
    for fail_reset in [0, 1] {
        let f = fixture(VIRTIO_STATUS_DRIVER_OK, fail_reset);
        f.device.teardown_armed.store(false, Ordering::Release);
        // SAFETY: this is the only device owner and its queue and PCI backing
        // remain live throughout activation, rollback and destruction.
        let result = unsafe { f.device.activate_queue() };
        let expected = if fail_reset == 0 {
            BlockError::Io
        } else {
            BlockError::Offline
        };
        assert_eq!(result.err(), Some(expected));
        f.io.assert_stopped(1, fail_reset == 1);
        unsafe {
            assert_ne!(read_volatile(addr_of!((*f.cfg).queue_desc)), 0);
            assert_eq!(read_volatile(addr_of!((*f.cfg).device_status)), 0);
        }
    }
}

#[test]
fn staged_owner_drop_leaves_probe_in_charge_of_cleanup() {
    let f = fixture(0, 0);
    f.device.teardown_armed.store(false, Ordering::Release);
    drop(f.device);
    assert!(f.io.events.lock().is_empty());
    // SAFETY: the fixture keeps the register window alive after the last Arc.
    assert_eq!(unsafe { read_volatile(addr_of!((*f.cfg).queue_enable)) }, 1);
}

#[test]
fn mmio_drop_resets_queue_without_pci_access_even_on_timeout() {
    use virtio::{mmio, VIRTIO_MAGIC};

    for fail_reset in [0, 1] {
        let mut registers = [0u32; 1024];
        let base = registers.as_mut_ptr().cast::<u8>();
        let mut f = fixture(0, fail_reset);
        let device = Arc::get_mut(&mut f.device).unwrap();
        device.pci_id = None;
        device.iommu_attached = false;
        // SAFETY: the aligned page remains live and private through Drop.
        unsafe {
            write_volatile(base.add(mmio::MAGIC_VALUE).cast::<u32>(), VIRTIO_MAGIC);
            write_volatile(base.add(mmio::VERSION).cast::<u32>(), VIRTIO_VERSION_MODERN);
            write_volatile(base.add(mmio::DEVICE_ID).cast::<u32>(), VIRTIO_DEVICE_BLK);
            write_volatile(base.add(mmio::QUEUE_READY).cast::<u32>(), 1);
            write_volatile(
                base.add(mmio::STATUS).cast::<u32>(),
                VIRTIO_STATUS_DRIVER_OK,
            );
            device.transport = VirtioTransport::Mmio(MmioTransport::probe(base as u64, 0).unwrap());
            drop(f.device);
            assert_eq!(read_volatile(base.add(mmio::QUEUE_READY).cast::<u32>()), 0);
            assert_eq!(read_volatile(base.add(mmio::STATUS).cast::<u32>()), 0);
        }
        assert_eq!(*f.io.events.lock(), [Event::Reset]);
    }
}

#[test]
fn legacy_pci_drop_disables_both_decoders_without_detaching_an_unowned_domain() {
    let mut f = fixture(0, 0);
    Arc::get_mut(&mut f.device).unwrap().iommu_attached = false;
    drop(f.device);
    assert_eq!(
        *f.io.events.lock(),
        [Event::Reset, Event::DisablePci { quarantined: false }]
    );
}

#[test]
fn final_drop_and_unacked_rollback_contain_once_and_quarantine_only_on_timeout() {
    for fail_reset in [0, 1] {
        let f = fixture(0, fail_reset);
        drop(f.device);
        f.io.assert_stopped(1, fail_reset == 1);
        assert_eq!(
            unsafe { read_volatile(addr_of!((*f.cfg).device_status)) },
            0
        );
    }
    let f = fixture(0, 1);
    assert_eq!(f.device.rollback_unpublished(), Err(BlockError::Offline));
    assert!(f.device.core.dma_quarantined.load(Ordering::Acquire));
    assert_eq!(f.device.rollback_unpublished(), Err(BlockError::Offline));
    drop(f.device);
    f.io.assert_stopped(1, true);
}

#[test]
fn failed_reinitialization_resets_every_exit_including_republished_queue() {
    for (refuse, feature, sectors, queue_max, expected) in [
        (0, 1, 4096, 8, BlockError::NotSupported),
        (
            VIRTIO_STATUS_FEATURES_OK,
            3,
            4096,
            8,
            BlockError::NotSupported,
        ),
        (0, 3, 8192, 8, BlockError::Offline),
        (0, 3, 4096, 4, BlockError::NotSupported),
        (VIRTIO_STATUS_DRIVER_OK, 3, 4096, 8, BlockError::Io),
    ] {
        let f = fixture(refuse, 0);
        unsafe {
            write_volatile(addr_of_mut!((*f.cfg).device_feature), feature);
            write_volatile(addr_of_mut!((*f.cfg).queue_size), queue_max);
            write_volatile(f.cfg.cast::<u8>().add(0x200).cast::<u64>(), sectors);
        }
        assert_eq!(
            f.device.reset_device(&f.device.core.lock.lock()),
            Err(expected)
        );
        assert!(f.device.core.device_failed.load(Ordering::Acquire));
        unsafe {
            assert_eq!(read_volatile(addr_of!((*f.cfg).device_status)), 0);
            assert_eq!(
                read_volatile(addr_of!((*f.cfg).queue_desc)) != 0,
                refuse == VIRTIO_STATUS_DRIVER_OK
            );
        }
        drop(f.device);
        f.io.assert_stopped(2, false);
    }
}

#[test]
fn unacked_runtime_or_cleanup_reset_is_terminal_and_never_retried() {
    for fail_reset in [1, 2] {
        let f = fixture(VIRTIO_STATUS_DRIVER_OK, fail_reset);
        assert_eq!(
            f.device.reset_device(&f.device.core.lock.lock()),
            Err(BlockError::Offline)
        );
        assert!(f.device.core.device_failed.load(Ordering::Acquire));
        assert!(f.device.core.dma_quarantined.load(Ordering::Acquire));
        assert_eq!(f.device.rollback_unpublished(), Err(BlockError::Offline));
        drop(f.device);
        f.io.assert_stopped(fail_reset, true);
    }
}
