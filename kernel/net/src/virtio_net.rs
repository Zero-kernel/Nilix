//! VirtIO Network Device Driver for Zero-OS
//!
//! This module implements a minimal virtio-net driver supporting:
//! - MMIO and PCI modern transports
//! - Basic TX/RX via virtqueues
//! - MAC address reading from device configuration
//!
//! # VirtIO Network Queue Layout
//! - Queue 0: Receive queue (device -> driver)
//! - Queue 1: Transmit queue (driver -> device)
//!
//! # References
//! - VirtIO Spec 1.2 Section 5.1: Network Device

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::buffer::{RxOffload, TxOffload};
use crate::{
    BufPool, DeviceCaps, LinkStatus, MacAddress, NetBuf, NetDevice, NetError, OperatingMode,
    RxError, TxError, VIRTIO_NET_HDR_SIZE,
};
// Import DmaBuffer to store queue memory ownership
use mm::dma::DmaBuffer;
use mm::PHYSICAL_MEMORY_OFFSET;
use virtio::{
    MmioTransport, VirtQueue, VirtioPciAddrs, VirtioPciTransport, VirtioTransport, VringDesc,
    VIRTIO_DEVICE_NET, VIRTIO_F_ACCESS_PLATFORM, VIRTIO_F_VERSION_1, VIRTIO_STATUS_ACKNOWLEDGE,
    VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FEATURES_OK,
    VIRTIO_VERSION_MODERN, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE,
};

// ============================================================================
// VirtIO Network Feature Bits (VirtIO 1.2 §5.1.3)
// ============================================================================

/// Device handles packets with partial checksum (TX checksum offload).
pub const VIRTIO_NET_F_CSUM: u64 = 1 << 0;
/// Driver handles packets with partial checksum (RX checksum offload).
pub const VIRTIO_NET_F_GUEST_CSUM: u64 = 1 << 1;
/// Device has a MAC address in config space.
pub const VIRTIO_NET_F_MAC: u64 = 1 << 5;
/// Device can receive TSOv4 (TX TCPv4 segmentation offload; requires `VIRTIO_NET_F_CSUM`).
pub const VIRTIO_NET_F_HOST_TSO4: u64 = 1 << 11;
/// Device can receive TSOv6 (TX TCPv6 segmentation offload; requires `VIRTIO_NET_F_CSUM`).
pub const VIRTIO_NET_F_HOST_TSO6: u64 = 1 << 12;
/// Device status field is available.
pub const VIRTIO_NET_F_STATUS: u64 = 1 << 16;
/// Control channel is available.
#[allow(dead_code)]
const VIRTIO_NET_F_CTRL_VQ: u64 = 1 << 17;

/// VirtIO net header flag: packet needs partial checksum completion.
pub const VIRTIO_NET_HDR_F_NEEDS_CSUM: u8 = 1;
/// VirtIO net header flag: device already verified transport checksum.
pub const VIRTIO_NET_HDR_F_DATA_VALID: u8 = 2;

/// VirtIO net header GSO type: no segmentation offload.
pub const VIRTIO_NET_HDR_GSO_NONE: u8 = 0;
/// VirtIO net header GSO type: IPv4 TCP segmentation offload.
pub const VIRTIO_NET_HDR_GSO_TCPV4: u8 = 1;
/// VirtIO net header GSO type: IPv6 TCP segmentation offload.
pub const VIRTIO_NET_HDR_GSO_TCPV6: u8 = 4;

// ============================================================================
// Queue Indices
// ============================================================================

const QUEUE_RX: u16 = 0;
const QUEUE_TX: u16 = 1;
const DEFAULT_QUEUE_SIZE: u16 = 256;
/// Maximum number of completed RX buffers we keep queued for delivery.
/// This prevents unbounded memory growth under packet flood conditions.
const MAX_RX_READY_QUEUE: usize = DEFAULT_QUEUE_SIZE as usize;

// ============================================================================
// VirtIO Network Header
// ============================================================================

/// VirtIO network header prepended to each packet (VirtIO 1.2 §5.1.6).
///
/// Carries checksum offload (`NEEDS_CSUM`/`DATA_VALID`) and segmentation
/// offload (`GSO_TCPV4`/`GSO_TCPV6`, `hdr_len`, `gso_size`) metadata.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtioNetHdr {
    pub flags: u8,
    pub gso_type: u8,
    pub hdr_len: u16,
    pub gso_size: u16,
    pub csum_start: u16,
    pub csum_offset: u16,
    pub num_buffers: u16,
}

const _: () = assert!(core::mem::size_of::<VirtioNetHdr>() == VIRTIO_NET_HDR_SIZE);

/// Negotiate VirtIO 1.2 network feature bits and derive advertised [`DeviceCaps`].
///
/// Enforces VirtIO 1.2 §5.1.3.1 feature dependencies (`HOST_TSO4`/`HOST_TSO6`
/// require `CSUM`). `GUEST_TSO4`/`GUEST_TSO6` are intentionally NOT negotiated
/// without `MRG_RXBUF` because single-page 4 KiB RX buffers cannot hold 64 KiB
/// device-coalesced GRO frames (VirtIO 1.2 §5.1.6.3).
pub fn negotiate_virtio_net_features(device_features: u64) -> (u64, DeviceCaps) {
    let mut driver_features = device_features & (VIRTIO_F_VERSION_1 | VIRTIO_F_ACCESS_PLATFORM);
    if device_features & VIRTIO_NET_F_MAC != 0 {
        driver_features |= VIRTIO_NET_F_MAC;
    }
    if device_features & VIRTIO_NET_F_STATUS != 0 {
        driver_features |= VIRTIO_NET_F_STATUS;
    }
    if device_features & VIRTIO_NET_F_CSUM != 0 {
        driver_features |= VIRTIO_NET_F_CSUM;
        if device_features & VIRTIO_NET_F_HOST_TSO4 != 0 {
            driver_features |= VIRTIO_NET_F_HOST_TSO4;
        }
        if device_features & VIRTIO_NET_F_HOST_TSO6 != 0 {
            driver_features |= VIRTIO_NET_F_HOST_TSO6;
        }
    }
    if device_features & VIRTIO_NET_F_GUEST_CSUM != 0 {
        driver_features |= VIRTIO_NET_F_GUEST_CSUM;
    }

    let tx_csum = (driver_features & VIRTIO_NET_F_CSUM) != 0;
    let rx_csum = (driver_features & VIRTIO_NET_F_GUEST_CSUM) != 0;
    let tso4 = (driver_features & VIRTIO_NET_F_HOST_TSO4) != 0;
    let tso6 = (driver_features & VIRTIO_NET_F_HOST_TSO6) != 0;
    let tso = tso4 || tso6;
    let caps = DeviceCaps {
        tx_checksum: tx_csum,
        rx_checksum: rx_csum,
        tso,
        tso4,
        tso6,
        gso: tso,
        mtu: 1500,
        ..DeviceCaps::minimal()
    };
    (driver_features, caps)
}

/// Complete a VirtIO `NEEDS_CSUM` partial one's-complement transport checksum in-place.
///
/// Per VirtIO 1.2 §5.1.6.2, the checksum field at `frame[csum_start + csum_offset..+2]`
/// already holds the uncomplemented pseudo-header sum. Summing all 16-bit big-endian
/// words from `frame[csum_start..]` and complementing produces the final RFC 1071
/// transport checksum. Returns `false` if offsets are out of bounds.
pub fn complete_partial_checksum(frame: &mut [u8], csum_start: usize, csum_offset: usize) -> bool {
    let Some(csum_pos) = csum_start.checked_add(csum_offset) else {
        return false;
    };
    let Some(csum_end) = csum_pos.checked_add(2) else {
        return false;
    };
    if csum_end > frame.len() {
        return false;
    }
    let slice = &frame[csum_start..];
    let mut sum: u32 = 0;
    let mut i = 0usize;
    while i + 1 < slice.len() {
        let word = u16::from_be_bytes([slice[i], slice[i + 1]]);
        sum = sum.wrapping_add(u32::from(word));
        i += 2;
    }
    if i < slice.len() {
        let word = u16::from_be_bytes([slice[i], 0]);
        sum = sum.wrapping_add(u32::from(word));
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    let mut csum = !(sum as u16);
    // UDP (checksum offset 6): RFC 768 / RFC 8200 represent computed 0x0000 as 0xffff.
    if csum == 0 && csum_offset == 6 {
        csum = 0xffff;
    }
    frame[csum_pos..csum_end].copy_from_slice(&csum.to_be_bytes());
    true
}

/// Encode a transmit [`VirtioNetHdr`] from `offload`, validating offsets against `frame_len`
/// and checking negotiated VirtIO feature bits.
pub fn encode_tx_virtio_hdr(
    offload: TxOffload,
    frame_len: usize,
    features: u64,
) -> Result<VirtioNetHdr, TxError> {
    let check_csum_bounds = |start: u16, offset: u16| -> Result<(), TxError> {
        let pos = usize::from(start)
            .checked_add(usize::from(offset))
            .and_then(|v| v.checked_add(2))
            .ok_or(TxError::InvalidBuffer)?;
        if pos > frame_len {
            return Err(TxError::InvalidBuffer);
        }
        Ok(())
    };
    match offload {
        TxOffload::None => Ok(VirtioNetHdr::default()),
        TxOffload::Csum {
            csum_start,
            csum_offset,
        } => {
            check_csum_bounds(csum_start, csum_offset)?;
            if (features & VIRTIO_NET_F_CSUM) == 0 {
                return Err(TxError::InvalidBuffer);
            }
            Ok(VirtioNetHdr {
                flags: VIRTIO_NET_HDR_F_NEEDS_CSUM,
                gso_type: VIRTIO_NET_HDR_GSO_NONE,
                hdr_len: 0,
                gso_size: 0,
                csum_start,
                csum_offset,
                num_buffers: 0,
            })
        }
        TxOffload::Tso4 {
            hdr_len,
            gso_size,
            csum_start,
            csum_offset,
        } => {
            check_csum_bounds(csum_start, csum_offset)?;
            if gso_size == 0
                || usize::from(hdr_len) > frame_len
                || (features & VIRTIO_NET_F_HOST_TSO4) == 0
                || (features & VIRTIO_NET_F_CSUM) == 0
            {
                return Err(TxError::InvalidBuffer);
            }
            Ok(VirtioNetHdr {
                flags: VIRTIO_NET_HDR_F_NEEDS_CSUM,
                gso_type: VIRTIO_NET_HDR_GSO_TCPV4,
                hdr_len,
                gso_size,
                csum_start,
                csum_offset,
                num_buffers: 0,
            })
        }
        TxOffload::Tso6 {
            hdr_len,
            gso_size,
            csum_start,
            csum_offset,
        } => {
            check_csum_bounds(csum_start, csum_offset)?;
            if gso_size == 0
                || usize::from(hdr_len) > frame_len
                || (features & VIRTIO_NET_F_HOST_TSO6) == 0
                || (features & VIRTIO_NET_F_CSUM) == 0
            {
                return Err(TxError::InvalidBuffer);
            }
            Ok(VirtioNetHdr {
                flags: VIRTIO_NET_HDR_F_NEEDS_CSUM,
                gso_type: VIRTIO_NET_HDR_GSO_TCPV6,
                hdr_len,
                gso_size,
                csum_start,
                csum_offset,
                num_buffers: 0,
            })
        }
    }
}

/// Validate and apply a device-supplied receive [`VirtioNetHdr`] to `payload`.
///
/// When `VIRTIO_NET_HDR_F_NEEDS_CSUM` is set by a peer/hypervisor under
/// `VIRTIO_NET_F_GUEST_CSUM`, completes the partial checksum in-place so upper
/// layers verify valid RFC 1071 checksums. Rejects out-of-bounds device headers
/// fail-closed with [`RxError::InvalidPacket`].
pub fn decode_rx_virtio_hdr(
    hdr: &VirtioNetHdr,
    payload: &mut [u8],
    features: u64,
) -> Result<RxOffload, RxError> {
    if (hdr.flags & VIRTIO_NET_HDR_F_NEEDS_CSUM) != 0 {
        if (features & VIRTIO_NET_F_GUEST_CSUM) == 0 {
            return Err(RxError::InvalidPacket);
        }
        if !complete_partial_checksum(
            payload,
            usize::from(hdr.csum_start),
            usize::from(hdr.csum_offset),
        ) {
            return Err(RxError::InvalidPacket);
        }
        return Ok(RxOffload::ChecksumVerified);
    }
    if (hdr.flags & VIRTIO_NET_HDR_F_DATA_VALID) != 0 && (features & VIRTIO_NET_F_GUEST_CSUM) != 0 {
        return Ok(RxOffload::ChecksumVerified);
    }
    Ok(RxOffload::None)
}

/// Software IPv4 TCP Generic Segmentation Offload (GSO) fallback.
///
/// Splits a single Ethernet + IPv4 + TCP super-frame into MSS-sized wire frames
/// (each <= `eth + ip + tcp + gso_size`), recomputing IPv4 total length, IPv4
/// identification, IPv4 header checksum, TCP sequence numbers, PSH/FIN flags
/// (preserved only on the final segment per RFC 793 / Linux GSO), and TCP
/// pseudo-header checksum. Returns the number of emitted segments.
pub fn segment_tcp_v4_gso(
    frame: &[u8],
    gso_size: u16,
    emit: &mut dyn FnMut(&[u8]),
) -> Result<usize, TxError> {
    crate::gso_gro::segment_tcp_v4_gso(frame, gso_size, emit)
}

// ============================================================================
// VirtIO Network Device
// ============================================================================

/// VirtIO network device driver.
///
/// This driver implements the `NetDevice` trait and provides basic
/// packet transmission and reception via virtqueues.
pub struct VirtioNetDevice {
    /// Device name (e.g., "virtio-net0")
    name: String,
    /// Per-device isolated IOMMU DMA domain ID (`0` in Legacy / MMIO mode).
    dma_domain: mm::dma::DomainId,
    /// VirtIO transport (MMIO or PCI)
    transport: VirtioTransport,
    /// Receive virtqueue
    rx_queue: VirtQueue,
    /// Transmit virtqueue
    tx_queue: VirtQueue,
    /// DMA buffer backing the RX queue (owned, not leaked)
    rx_queue_dma: DmaBuffer,
    /// DMA buffer backing the TX queue (owned, not leaked)
    tx_queue_dma: DmaBuffer,
    /// Device MAC address
    mac: MacAddress,
    /// Negotiated features
    features: u64,
    /// Device capabilities
    caps: DeviceCaps,
    /// Current link status
    link: LinkStatus,
    /// Operating mode (polling/interrupt)
    operating_mode: OperatingMode,
    /// PCI MSI-X vector programmed for `QUEUE_RX` (restored across device reset).
    rx_msix_vector: Option<u16>,
    /// Inflight TX buffers (indexed by descriptor head)
    tx_inflight: Vec<Option<NetBuf>>,
    /// Driver-tracked TX chain links (device can't tamper)
    tx_chain_next: Vec<Option<u16>>,
    /// Inflight RX buffers (indexed by descriptor head)
    /// Now stores RxInflight with driver-tracked capacity
    rx_inflight: Vec<Option<RxInflight>>,
    /// Driver-tracked RX chain links (device can't tamper)
    rx_chain_next: Vec<Option<u16>>,
    /// Received packets ready for delivery (strict FIFO so bursts preserve wire order)
    rx_ready: VecDeque<NetBuf>,
    /// RX buffers waiting to be reposted to the device.
    ///
    /// Error and overflow paths place buffers here instead of dropping them,
    /// preventing the BufPool from being drained under adversarial conditions.
    rx_recycle: Vec<NetBuf>,
    /// Statistics
    stats: NetStats,
    /// True only after transport-specific DMA authority and DRIVER_OK commit.
    dma_activated: bool,
    /// Set only after acknowledged reset; suppresses a second MMIO teardown in
    /// `Drop` after the outer PCI guard has cleared MSE.
    teardown_complete: bool,
    /// A malformed used-ring entry observed from IRQ context. Recovery is
    /// deferred until a process-context receive/replenish call can block and
    /// release DMA owners safely.
    queue_fault_pending: bool,
    /// Set when an ownership-boundary reset did not receive hardware
    /// acknowledgement within the bounded spin window. Blocks all queue
    /// submissions and completions until a subsequent flush observes reset
    /// acknowledgement and reinitializes the queues.
    ownership_reset_pending: bool,
}

/// Network device statistics.
#[derive(Default)]
struct NetStats {
    tx_packets: u64,
    tx_bytes: u64,
    rx_packets: u64,
    rx_bytes: u64,
    tx_errors: u64,
    rx_errors: u64,
    /// Count of packets dropped due to RX ready queue overflow.
    rx_dropped: u64,
}

/// Driver-owned metadata for inflight RX buffers.
///
/// Tracks the buffer and the maximum payload capacity we told the device.
/// A completion must fit the posted payload descriptor, even if the backing
/// page has additional tailroom.
struct RxInflight {
    /// The actual buffer
    buf: NetBuf,
    /// Maximum payload capacity posted to the device (excluding virtio-net header)
    capacity: usize,
}

impl RxInflight {
    /// Reject a short header or an oversized frame before inspecting DMA data.
    /// Never pass a truncated prefix to the protocol stack.
    fn complete(
        mut self,
        total_len: usize,
        recycle: &mut Vec<NetBuf>,
        pool: Option<&BufPool>,
    ) -> Result<NetBuf, RxError> {
        if let Some(len) = total_len.checked_sub(VIRTIO_NET_HDR_SIZE) {
            if len <= self.capacity && self.buf.set_len(len) {
                return Ok(self.buf);
            }
        }
        recycle_rx_buffer_into(recycle, pool, self.buf);
        Err(RxError::InvalidPacket)
    }
}

/// A device-supplied ID is authority only for a driver-recorded outstanding
/// chain head, never for an arbitrary allocated descriptor. Validate both
/// ownership records before consuming either; malformed completions leave all
/// DMA owners pinned for reset/quarantine.
fn take_completed_chain<T>(
    id: u32,
    links: &mut [Option<u16>],
    inflight: &mut [Option<T>],
) -> Option<(u16, T)> {
    let head = usize::try_from(id).ok()?;
    let next = links.get(head).copied().flatten()?;
    if next as usize == head || next as usize >= links.len() || inflight.get(head)?.is_none() {
        return None;
    }
    let buffer = inflight[head].take()?;
    links[head] = None;
    Some((next, buffer))
}

// SAFETY: VirtioNetDevice manages virtqueue and transport resources
// which are accessed through synchronized mechanisms.
unsafe impl Send for VirtioNetDevice {}

const PUBLICATION_RESET_ACK_SPINS: u32 = 1_000_000;

impl VirtioNetDevice {
    /// Probe and initialize a virtio-net device via MMIO transport.
    ///
    /// # Safety
    /// Caller must ensure the MMIO region is properly mapped.
    pub unsafe fn probe_mmio(
        mmio_phys: u64,
        virt_offset: u64,
        name: &str,
    ) -> Result<Self, NetError> {
        let transport =
            MmioTransport::probe(mmio_phys, virt_offset).ok_or(NetError::NotInitialized)?;
        let mut device =
            Self::init_with_transport(VirtioTransport::Mmio(transport), virt_offset, 0, name)?;
        device.activate_dma()?;
        Ok(device)
    }

    /// Probe and initialize a virtio-net device via PCI transport.
    ///
    /// # Safety
    /// Caller must ensure the PCI BARs are properly mapped.
    pub unsafe fn probe_pci(
        pci_addrs: VirtioPciAddrs,
        virt_offset: u64,
        dma_domain: mm::dma::DomainId,
        name: &str,
    ) -> Result<Self, NetError> {
        let transport =
            VirtioPciTransport::from_addrs(pci_addrs, virt_offset).ok_or(NetError::NotSupported)?;
        Self::init_with_transport(
            VirtioTransport::Pci(transport),
            virt_offset,
            dma_domain,
            name,
        )
    }

    /// Initialize the device with a given transport.
    unsafe fn init_with_transport(
        transport: VirtioTransport,
        _virt_offset: u64, // Not used - we use PHYSICAL_MEMORY_OFFSET for DMA memory
        dma_domain: mm::dma::DomainId,
        name: &str,
    ) -> Result<Self, NetError> {
        // Verify device type
        let device_id = transport.device_id();
        if device_id != VIRTIO_DEVICE_NET {
            return Err(NetError::NotSupported);
        }

        // Only support modern transport (legacy requires different queue setup)
        let version = transport.version();
        if version != VIRTIO_VERSION_MODERN {
            kprintln!("[net] Legacy virtio-net not supported, need modern transport");
            return Err(NetError::NotSupported);
        }

        // Reset device and start initialization
        transport.reset();
        transport.set_status(VIRTIO_STATUS_ACKNOWLEDGE);
        transport.set_status(transport.status() | VIRTIO_STATUS_DRIVER);

        // Feature negotiation (VirtIO 1.2 §5.1.3: MAC, STATUS, CSUM, GUEST_CSUM, HOST_TSO4/6)
        let device_features = transport.device_features();
        let (driver_features, caps) = negotiate_virtio_net_features(device_features);

        transport.write_driver_features(driver_features);
        transport.set_status(transport.status() | VIRTIO_STATUS_FEATURES_OK);

        // Verify features were accepted
        if transport.status() & VIRTIO_STATUS_FEATURES_OK == 0 {
            return Err(NetError::NotSupported);
        }

        // Read MAC address from config space
        let mut mac = [0u8; 6];
        if driver_features & VIRTIO_NET_F_MAC != 0 {
            transport.read_config_bytes(0, &mut mac);
        }

        // Setup RX queue (use PHYSICAL_MEMORY_OFFSET for DMA memory mapping)
        // Store DmaBuffer ownership instead of leaking
        let (rx_queue, rx_queue_dma) =
            Self::setup_queue(&transport, QUEUE_RX, PHYSICAL_MEMORY_OFFSET, dma_domain)?;
        let rx_size = rx_queue.size() as usize;

        // Setup TX queue
        // Store DmaBuffer ownership instead of leaking
        let (tx_queue, tx_queue_dma) =
            Self::setup_queue(&transport, QUEUE_TX, PHYSICAL_MEMORY_OFFSET, dma_domain)?;
        let tx_size = tx_queue.size() as usize;

        // Prepare every fallible owner before PCI grants bus-master authority or
        // DRIVER_OK. A partial probe can therefore release DMA allocations while
        // BME is still provably clear.
        let mut tx_inflight = Vec::new();
        tx_inflight
            .try_reserve_exact(tx_size)
            .map_err(|_| NetError::NoMemory)?;
        tx_inflight.resize_with(tx_size, || None);
        // Initialize driver-owned chain metadata
        let mut tx_chain_next = Vec::new();
        tx_chain_next
            .try_reserve_exact(tx_size)
            .map_err(|_| NetError::NoMemory)?;
        tx_chain_next.resize_with(tx_size, || None);

        let mut rx_inflight = Vec::new();
        rx_inflight
            .try_reserve_exact(rx_size)
            .map_err(|_| NetError::NoMemory)?;
        rx_inflight.resize_with(rx_size, || None);
        // Initialize driver-owned chain metadata
        let mut rx_chain_next = Vec::new();
        rx_chain_next
            .try_reserve_exact(rx_size)
            .map_err(|_| NetError::NoMemory)?;
        rx_chain_next.resize_with(rx_size, || None);

        let mut owned_name = String::new();
        owned_name
            .try_reserve_exact(name.len())
            .map_err(|_| NetError::NoMemory)?;
        owned_name.push_str(name);

        kprintln!(
            "[net] {} ({}) MAC={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
            name,
            transport.kind(),
            mac[0],
            mac[1],
            mac[2],
            mac[3],
            mac[4],
            mac[5]
        );

        Ok(Self {
            name: owned_name,
            dma_domain,
            transport,
            rx_queue,
            tx_queue,
            // Store DMA buffers to ensure proper cleanup
            rx_queue_dma,
            tx_queue_dma,
            mac,
            features: driver_features,
            caps,
            link: LinkStatus::UP_UNKNOWN,
            operating_mode: OperatingMode::Polling,
            rx_msix_vector: None,
            tx_inflight,
            tx_chain_next,
            rx_inflight,
            rx_chain_next,
            rx_ready: VecDeque::new(),
            rx_recycle: Vec::new(),
            stats: NetStats::default(),
            dma_activated: false,
            teardown_complete: false,
            queue_fault_pending: false,
            ownership_reset_pending: false,
        })
    }

    /// Publish DRIVER_OK only after the caller has granted the transport DMA
    /// authority and armed an owner+mapping rollback guard.
    pub(crate) unsafe fn activate_dma(&mut self) -> Result<(), NetError> {
        self.transport
            .set_status(self.transport.status() | VIRTIO_STATUS_DRIVER_OK);
        if self.transport.status() & VIRTIO_STATUS_DRIVER_OK == 0 {
            return Err(NetError::InvalidState);
        }
        self.dma_activated = true;
        Ok(())
    }

    /// Quiesce an unpublished active device before any DMA-backed owner is
    /// released. A false result means the caller must quarantine the final
    /// owner and its MMIO mapping.
    pub(crate) fn rollback_unpublished(&mut self) -> bool {
        unsafe {
            self.transport.queue_ready(QUEUE_RX, false);
            self.transport.queue_ready(QUEUE_TX, false);
            if !self
                .transport
                .reset_and_await_ack(PUBLICATION_RESET_ACK_SPINS)
            {
                core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                return false;
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.dma_activated = false;
        self.teardown_complete = true;
        true
    }

    /// Setup a single virtqueue.
    ///
    /// # R95-7 FIX: Returns both VirtQueue and DmaBuffer
    ///
    /// The DmaBuffer is now returned instead of being leaked via `mem::forget`.
    /// The caller stores the DmaBuffer in the device struct, ensuring proper
    /// cleanup when the device is dropped.
    unsafe fn setup_queue(
        transport: &VirtioTransport,
        queue_idx: u16,
        virt_offset: u64,
        dma_domain: mm::dma::DomainId,
    ) -> Result<(VirtQueue, DmaBuffer), NetError> {
        let max_size = transport.queue_max(queue_idx);
        let queue_size = max_size.min(DEFAULT_QUEUE_SIZE);

        if queue_size == 0 {
            return Err(NetError::InvalidConfig);
        }

        // Allocate DMA memory for the queue in this device's isolated domain.
        let mem_size = VirtQueue::layout_size(queue_size);
        let dma_buf = mm::dma::alloc_dma_buffer_for_domain(
            dma_domain,
            mem_size,
            mm::dma::DmaDirection::Bidirectional,
        )
        .map_err(|_| NetError::IoError)?;
        let mem_phys = dma_buf.phys();

        // Get notify offset
        let notify_off = transport.queue_notify_off(queue_idx);

        // Create the virtqueue
        let queue = VirtQueue::new(mem_phys, queue_size, virt_offset, notify_off);

        // Configure the queue in the device
        transport.setup_queue(
            queue_idx,
            queue_size,
            queue.desc_table_phys(),
            queue.avail_ring_phys(),
            queue.used_ring_phys(),
        );

        // Enable the queue
        transport.queue_ready(queue_idx, true);

        Ok((queue, dma_buf))
    }

    /// Free a TX descriptor chain using driver-owned metadata.
    ///
    /// # R44-1 FIX: Uses tx_chain_next instead of device-controlled desc.next
    /// This prevents a malicious device from manipulating the descriptor chain
    /// to free descriptors belonging to other in-flight operations.
    fn free_tx_chain(&mut self, head: u16) {
        if head >= self.tx_queue.size() {
            return;
        }

        // Use driver-tracked chain link, not device-controlled descriptor
        if let Some(next) = self
            .tx_chain_next
            .get_mut(head as usize)
            .and_then(Option::take)
        {
            self.tx_queue.free_desc(next);
        }
        self.tx_queue.free_desc(head);
    }

    /// Free an RX descriptor chain using driver-owned metadata.
    ///
    /// # R44-1 FIX: Uses rx_chain_next instead of device-controlled desc.next
    fn free_rx_chain(&mut self, head: u16) {
        if head >= self.rx_queue.size() {
            return;
        }

        // Use driver-tracked chain link, not device-controlled descriptor
        if let Some(next) = self
            .rx_chain_next
            .get_mut(head as usize)
            .and_then(Option::take)
        {
            self.rx_queue.free_desc(next);
        }
        self.rx_queue.free_desc(head);
    }

    /// Recycle an RX buffer for later reposting.
    ///
    /// When buffers cannot be delivered (error, invalid length, queue overflow),
    /// they should be recycled rather than dropped. This prevents the BufPool
    /// from being drained under adversarial conditions (packet floods, malformed
    /// packets, etc.).
    ///
    /// If a pool is available, delegate directly to `pool.free(buf)`, which
    /// performs the single authoritative full-page reset. Otherwise, reset and
    /// stash in `rx_recycle` so `replenish_rx()` can repost it later.
    fn recycle_rx_buffer(&mut self, pool: Option<&BufPool>, buf: NetBuf) {
        recycle_rx_buffer_into(&mut self.rx_recycle, pool, buf);
    }

    /// Process one used RX entry.
    ///
    /// # R43-1 FIX: Validates used.id from device before use as array index
    /// # R44-2 FIX: Validates length and re-arms buffer on error instead of leaking
    fn pop_rx_used(&mut self, pool: Option<&BufPool>) -> Result<Option<NetBuf>, RxError> {
        if self.queue_fault_pending {
            return Err(RxError::LinkDown);
        }
        let used = match self.rx_queue.pop_used() {
            Some(u) => u,
            None => return Ok(None),
        };

        // Validate used.id from device to prevent OOB access
        // A malicious/buggy device could return an arbitrary id value
        let qsize = self.rx_queue.size() as u32;
        let head_raw = used.id;
        if head_raw >= qsize {
            self.stats.rx_errors += 1;
            self.queue_fault_pending = true;
            // Log the invalid descriptor for debugging
            kprintln!(
                "[net] WARNING: device returned invalid used.id {} >= {}",
                head_raw,
                qsize
            );
            return Err(RxError::BufferError);
        }
        let head = head_raw as u16;

        let Some((next, inflight)) =
            take_completed_chain(head_raw, &mut self.rx_chain_next, &mut self.rx_inflight)
        else {
            self.stats.rx_errors += 1;
            self.queue_fault_pending = true;
            return Err(RxError::BufferError);
        };
        // Both descriptors are ours again, including on malformed completions.
        self.rx_queue.free_desc(next);
        self.rx_queue.free_desc(head);
        let mut buf = match inflight.complete(used.len as usize, &mut self.rx_recycle, pool) {
            Ok(buf) => buf,
            Err(err) => {
                self.stats.rx_errors += 1;
                return Err(err);
            }
        };

        // Inspect device-written VirtIO header for RX checksum offload metadata
        // (`NEEDS_CSUM` partial completion / `DATA_VALID`).
        let rx_hdr = unsafe {
            let hdr_virt =
                (buf.buffer_phys_addr().as_u64() + PHYSICAL_MEMORY_OFFSET) as *const VirtioNetHdr;
            core::ptr::read_unaligned(hdr_virt)
        };
        let rx_offload = match decode_rx_virtio_hdr(&rx_hdr, buf.data_mut(), self.features) {
            Ok(off) => off,
            Err(err) => {
                self.stats.rx_errors += 1;
                self.recycle_rx_buffer(pool, buf);
                return Err(err);
            }
        };
        buf.set_rx_offload(rx_offload);

        self.stats.rx_packets += 1;
        self.stats.rx_bytes += buf.len() as u64;

        Ok(Some(buf))
    }

    /// Enqueue a completed RX buffer with bounded queue.
    ///
    /// When the queue exceeds MAX_RX_READY_QUEUE, excess buffers are moved to
    /// rx_recycle for later reposting rather than dropped. This prevents the
    /// BufPool from being drained under packet flood conditions.
    ///
    /// # R96-4 FIX: Recycle overflow buffers
    ///
    /// Previously, overflow buffers were dropped which would eventually drain
    /// the BufPool. Now they are moved to rx_recycle so replenish_rx() can
    /// repost them to the device.
    fn enqueue_rx_ready(&mut self, mut buf: NetBuf) {
        if self.rx_ready.len() >= MAX_RX_READY_QUEUE {
            // Recycle instead of drop to prevent pool drain
            self.stats.rx_dropped += 1;
            buf.reset();
            if self.rx_recycle.len() < MAX_RX_READY_QUEUE {
                self.rx_recycle.push(buf);
            }
            // If recycle queue is also full, buffer is dropped (NetBuf::Drop frees page)
            return;
        }
        self.rx_ready.push_back(buf);
    }

    /// Stop a queue after malformed device-owned ring data and reclaim the
    /// driver-owned chains once reset has acknowledged quiescence. A fatal
    /// queue is never reused with stale cursors or metadata.
    fn quarantine_after_queue_fault(&mut self) {
        if self.teardown_complete {
            return;
        }

        let reset_ok = if self.dma_activated {
            self.rollback_unpublished()
        } else {
            unsafe {
                self.transport.queue_ready(QUEUE_RX, false);
                self.transport.queue_ready(QUEUE_TX, false);
                self.transport
                    .reset_and_await_ack(PUBLICATION_RESET_ACK_SPINS)
            }
        };
        if !reset_ok {
            // Keep all DMA owners pinned until a later teardown attempt can
            // prove reset acknowledgement. Releasing them while the device
            // may still be bus-mastering would be a use-after-free.
            kprintln!(
                "[net] malformed virtio completion; reset not acknowledged, device quarantined"
            );
            return;
        }

        for head in 0..self.tx_queue.size() {
            if let Some(next) = self.tx_chain_next[head as usize].take() {
                self.tx_queue.free_desc(next);
            }
            self.tx_queue.free_desc(head);
            self.tx_inflight[head as usize].take();
        }
        for head in 0..self.rx_queue.size() {
            if let Some(next) = self.rx_chain_next[head as usize].take() {
                self.rx_queue.free_desc(next);
            }
            self.rx_queue.free_desc(head);
        }
        // Keep every pool-origin buffer in its existing owner
        // slot until the next process-context replenish call can return it
        // through the pool's provenance check. Moving into a new Vec here
        // could itself OOM on a malformed-device path; dropping would leave
        // the fixed pool's in_use ledger permanently inflated.
        self.queue_fault_pending = false;
        self.link = LinkStatus::DOWN;
        if !self.dma_activated {
            // The pre-publication branch has no rollback guard to update, but
            // reset acknowledgement still proves the transport is terminal.
            self.teardown_complete = true;
        }
        kprintln!("[net] malformed virtio completion; queues reset and device stopped");
    }

    fn return_quarantined_rx_buffers(&mut self, pool: &BufPool) {
        for buf in self.rx_recycle.drain(..) {
            if let Err(buf) = pool.try_free(buf) {
                drop(buf);
            }
        }
        for buf in self.rx_ready.drain(..) {
            if let Err(buf) = pool.try_free(buf) {
                drop(buf);
            }
        }
        for inflight in &mut self.rx_inflight {
            if let Some(inflight) = inflight.take() {
                if let Err(buf) = pool.try_free(inflight.buf) {
                    drop(buf);
                }
            }
        }
    }
}

/// Implement Drop to quiesce device before DMA buffers are freed.
///
/// This ensures that:
/// 1. The device is reset (stops DMA operations)
/// 2. Queues are disabled (no new DMA can be issued)
/// 3. Then DMA buffers can be safely dropped (IOMMU unmapped + freed)
///
/// Without this, the DMA buffers were leaked via mem::forget(), causing
/// permanent physical memory and IOMMU mapping leaks.
impl Drop for VirtioNetDevice {
    fn drop(&mut self) {
        if self.teardown_complete {
            return;
        }

        // A PCI probe that never granted BME may free its staged allocations
        // without treating reset acknowledgement as a DMA-drain proof. It still
        // resets best-effort while MMIO decode is available.
        if !self.dma_activated {
            unsafe {
                self.transport.queue_ready(QUEUE_RX, false);
                self.transport.queue_ready(QUEUE_TX, false);
                self.transport.reset();
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
            return;
        }

        // SAFETY: These operations are safe as we're the only owner of the device
        // at this point (we're being dropped), and the device is being torn down.
        if !self.rollback_unpublished() {
            panic!(
                "RF186-4: refusing to release active virtio-net DMA ownership without reset acknowledgement"
            );
        }

        // DMA buffers (rx_queue_dma, tx_queue_dma) will be automatically
        // dropped after this, which will:
        // 1. Unmap from IOMMU
        // 2. Scrub the memory
        // 3. Return pages to buddy allocator
    }
}

impl NetDevice for VirtioNetDevice {
    unsafe fn activate_unpublished(&mut self) -> Result<(), NetError> {
        self.activate_dma()
    }

    unsafe fn configure_rx_msix_vector(&mut self, vector: u16) -> bool {
        if self
            .transport
            .configure_pci_msix_queue_vector(QUEUE_RX, vector)
        {
            self.operating_mode = OperatingMode::Interrupt;
            self.rx_msix_vector = Some(vector);
            true
        } else {
            false
        }
    }

    fn dma_domain_id(&self) -> mm::dma::DomainId {
        self.dma_domain
    }

    fn rollback_unpublished(&mut self) -> bool {
        VirtioNetDevice::rollback_unpublished(self)
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn mac_address(&self) -> MacAddress {
        self.mac
    }

    fn set_mac_address(&mut self, _mac: MacAddress) -> Result<(), NetError> {
        // MAC address changing not supported in MVP
        Err(NetError::NotSupported)
    }

    fn capabilities(&self) -> DeviceCaps {
        self.caps
    }

    fn link_status(&self) -> LinkStatus {
        // TODO: Read from device if VIRTIO_NET_F_STATUS is negotiated
        self.link
    }

    fn operating_mode(&self) -> OperatingMode {
        self.operating_mode
    }

    fn set_operating_mode(&mut self, mode: OperatingMode) -> Result<(), NetError> {
        self.operating_mode = mode;
        Ok(())
    }

    fn enable_interrupts(&mut self) -> Result<(), NetError> {
        // TODO: Configure virtqueue interrupt suppression
        Ok(())
    }

    fn disable_interrupts(&mut self) -> Result<(), NetError> {
        // TODO: Configure virtqueue interrupt suppression
        Ok(())
    }

    fn transmit(&mut self, mut buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
        if self.teardown_complete || self.ownership_reset_pending || self.tx_queue.is_fatal() {
            return Err((TxError::LinkDown, buf));
        }
        // Validate buffer
        if buf.headroom() < VIRTIO_NET_HDR_SIZE {
            return Err((TxError::InvalidBuffer, buf));
        }
        if buf.len() == 0 || buf.len() > u16::MAX as usize {
            return Err((TxError::InvalidBuffer, buf));
        }

        // Prepare VirtIO header from TX offload metadata, falling back to software
        // checksum completion if TX checksum offload was not negotiated.
        let mut offload = buf.tx_offload();
        if let TxOffload::Csum {
            csum_start,
            csum_offset,
        } = offload
        {
            if (self.features & VIRTIO_NET_F_CSUM) == 0 {
                if !complete_partial_checksum(
                    buf.data_mut(),
                    usize::from(csum_start),
                    usize::from(csum_offset),
                ) {
                    return Err((TxError::InvalidBuffer, buf));
                }
                offload = TxOffload::None;
                buf.set_tx_offload(TxOffload::None);
            }
        }
        let tx_hdr = match encode_tx_virtio_hdr(offload, buf.len(), self.features) {
            Ok(h) => h,
            Err(err) => return Err((err, buf)),
        };

        // Check queue space (we need 2 descriptors: header + data)
        if self.tx_queue.available_descs() < 2 {
            return Err((TxError::QueueFull, buf));
        }

        // Allocate descriptors
        let header_idx = match self.tx_queue.alloc_desc() {
            Some(i) => i,
            None => return Err((TxError::QueueFull, buf)),
        };
        let data_idx = match self.tx_queue.alloc_desc() {
            Some(i) => i,
            None => {
                self.tx_queue.free_desc(header_idx);
                return Err((TxError::QueueFull, buf));
            }
        };

        unsafe {
            // Write virtio-net header at buffer base (in headroom)
            let hdr_virt =
                (buf.buffer_phys_addr().as_u64() + PHYSICAL_MEMORY_OFFSET) as *mut VirtioNetHdr;
            core::ptr::write_unaligned(hdr_virt, tx_hdr);

            // Setup header descriptor (device reads)
            self.tx_queue.write_desc(
                header_idx,
                VringDesc {
                    addr: buf.buffer_phys_addr().as_u64(),
                    len: VIRTIO_NET_HDR_SIZE as u32,
                    flags: VRING_DESC_F_NEXT,
                    next: data_idx,
                },
            );

            // Setup data descriptor (device reads)
            self.tx_queue.write_desc(
                data_idx,
                VringDesc {
                    addr: buf.phys_addr().as_u64(),
                    len: buf.len() as u32,
                    flags: 0,
                    next: 0,
                },
            );

            // Track inflight buffer BEFORE notifying device (avoid race with completion)
            // Track driver-owned chain link
            self.tx_chain_next[header_idx as usize] = Some(data_idx);
            self.tx_inflight[header_idx as usize] = Some(buf);

            // Add to available ring
            self.tx_queue.push_avail(header_idx);

            // Notify device
            self.transport
                .notify(QUEUE_TX, self.tx_queue.notify_offset());
        }

        Ok(())
    }

    fn reclaim_tx(&mut self) -> usize {
        if self.teardown_complete || self.queue_fault_pending || self.ownership_reset_pending {
            return 0;
        }
        let mut reclaimed = 0;
        let qsize = self.tx_queue.size() as u32;

        while let Some(used) = self.tx_queue.pop_used() {
            let completion = if used.id < qsize {
                take_completed_chain(used.id, &mut self.tx_chain_next, &mut self.tx_inflight)
            } else {
                None
            };
            let Some((next, buf)) = completion else {
                self.stats.tx_errors += 1;
                self.queue_fault_pending = true;
                break;
            };
            self.tx_queue.free_desc(next);
            self.tx_queue.free_desc(used.id as u16);
            self.stats.tx_packets += 1;
            self.stats.tx_bytes += buf.len() as u64;
            reclaimed += 1;
        }

        reclaimed
    }

    fn tx_queue_space(&self) -> usize {
        if self.queue_fault_pending || self.teardown_complete || self.ownership_reset_pending {
            return 0;
        }
        // Each TX needs 2 descriptors
        self.tx_queue.available_descs() / 2
    }

    fn receive(&mut self) -> Result<Option<NetBuf>, RxError> {
        if self.teardown_complete || self.ownership_reset_pending {
            return Err(RxError::LinkDown);
        }
        if self.queue_fault_pending || self.rx_queue.is_fatal() || self.tx_queue.is_fatal() {
            self.quarantine_after_queue_fault();
            return Err(RxError::LinkDown);
        }
        // First check if we have buffered packets (FIFO order preserves TCP segment sequence)
        if let Some(buf) = self.rx_ready.pop_front() {
            return Ok(Some(buf));
        }

        // Poll for new packets (no pool for returning buffers in simple receive path)
        let result = self.pop_rx_used(None);
        if self.queue_fault_pending || self.rx_queue.is_fatal() || self.tx_queue.is_fatal() {
            self.quarantine_after_queue_fault();
            return Err(RxError::LinkDown);
        }
        result
    }

    fn flush_rx_for_ownership_change(&mut self, pool: Option<&BufPool>) -> bool {
        if self.teardown_complete || self.queue_fault_pending {
            return true;
        }
        let recycle_one = |this: &mut Self, mut buf: NetBuf| {
            if let Some(pool) = pool {
                // `BufPool::try_free` -> `free()` performs the single full-page reset.
                if let Err(foreign) = pool.try_free(buf) {
                    drop(foreign);
                }
            } else if this.rx_recycle.len() < MAX_RX_READY_QUEUE {
                buf.reset();
                this.rx_recycle.push(buf);
            }
        };
        if !self.dma_activated {
            while let Some(buf) = self.rx_ready.pop_front() {
                recycle_one(self, buf);
            }
            if let Some(pool) = pool {
                for buf in self.rx_recycle.drain(..) {
                    if let Err(foreign) = pool.try_free(buf) {
                        drop(foreign);
                    }
                }
            }
            return true;
        }

        // VirtIO 1.2 §2.4 / §3.1.1: quiesce the device with a full reset so
        // hardware cannot DMA into any previously posted RX descriptor or
        // publish a late completion after this ownership boundary.
        let reset_ok = unsafe {
            self.transport.queue_ready(QUEUE_RX, false);
            self.transport.queue_ready(QUEUE_TX, false);
            self.transport
                .reset_and_await_ack(PUBLICATION_RESET_ACK_SPINS)
        };
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if !reset_ok {
            // RF186-4: never release in-flight DMA buffers or advance the
            // ownership boundary without hardware reset acknowledgement, and
            // block all new TX/RX queue submissions until a retry succeeds.
            self.ownership_reset_pending = true;
            return false;
        }

        // Hardware DMA is provably stopped: retire every outstanding TX and RX
        // descriptor, ready frame, and queued recycle buffer cleanly.
        for slot in &mut self.tx_chain_next {
            *slot = None;
        }
        for slot in &mut self.tx_inflight {
            drop(slot.take());
        }
        for slot in &mut self.rx_chain_next {
            *slot = None;
        }
        for idx in 0..self.rx_inflight.len() {
            if let Some(inflight) = self.rx_inflight[idx].take() {
                recycle_one(self, inflight.buf);
            }
        }
        while let Some(buf) = self.rx_ready.pop_front() {
            recycle_one(self, buf);
        }
        if let Some(pool) = pool {
            for buf in self.rx_recycle.drain(..) {
                if let Err(foreign) = pool.try_free(buf) {
                    drop(foreign);
                }
            }
        }

        // Re-zero rings in place and re-arm the device with its previously
        // negotiated features and MSI-X vector; no RX descriptors are posted
        // until the new owner's `replenish_rx` populates fresh buffers.
        let reinit_ok = unsafe {
            self.rx_queue.reset_in_place();
            self.tx_queue.reset_in_place();

            self.transport.set_status(VIRTIO_STATUS_ACKNOWLEDGE);
            self.transport
                .set_status(self.transport.status() | VIRTIO_STATUS_DRIVER);
            let _ = self.transport.device_features();
            self.transport.write_driver_features(self.features);
            self.transport
                .set_status(self.transport.status() | VIRTIO_STATUS_FEATURES_OK);
            if (self.transport.status() & VIRTIO_STATUS_FEATURES_OK) == 0 {
                false
            } else {
                self.transport.setup_queue(
                    QUEUE_RX,
                    self.rx_queue.size(),
                    self.rx_queue.desc_table_phys(),
                    self.rx_queue.avail_ring_phys(),
                    self.rx_queue.used_ring_phys(),
                );
                let msix_ok = match self.rx_msix_vector {
                    Some(vec) => self
                        .transport
                        .configure_pci_msix_queue_vector(QUEUE_RX, vec),
                    None => true,
                };
                if !msix_ok {
                    false
                } else {
                    self.transport.queue_ready(QUEUE_RX, true);

                    self.transport.setup_queue(
                        QUEUE_TX,
                        self.tx_queue.size(),
                        self.tx_queue.desc_table_phys(),
                        self.tx_queue.avail_ring_phys(),
                        self.tx_queue.used_ring_phys(),
                    );
                    self.transport.queue_ready(QUEUE_TX, true);

                    self.transport
                        .set_status(self.transport.status() | VIRTIO_STATUS_DRIVER_OK);
                    (self.transport.status() & VIRTIO_STATUS_DRIVER_OK) != 0
                }
            }
        };
        if !reinit_ok {
            // Reinitialization failed after reset: keep queue submissions
            // blocked in a retryable ownership-reset state (do NOT mark
            // `teardown_complete` or report drained) so a subsequent flush
            // retry can reset and re-arm the queues cleanly.
            self.ownership_reset_pending = true;
            return false;
        }
        self.ownership_reset_pending = false;
        true
    }

    fn replenish_rx(&mut self, pool: &BufPool, count: usize) -> usize {
        if self.teardown_complete {
            self.return_quarantined_rx_buffers(pool);
            return 0;
        }
        if self.ownership_reset_pending {
            return 0;
        }
        if self.queue_fault_pending || self.rx_queue.is_fatal() || self.tx_queue.is_fatal() {
            self.quarantine_after_queue_fault();
            return 0;
        }
        let mut posted = 0;

        for _ in 0..count {
            // Check queue space (we need 2 descriptors: header + data)
            if self.rx_queue.available_descs() < 2 {
                break;
            }

            // Prefer recycled buffers to prevent pool drain.
            // Under packet flood or error conditions, buffers get recycled rather
            // than returned to pool. Reusing them here closes the lifecycle loop.
            let buf = if let Some(recycled) = self.rx_recycle.pop() {
                recycled
            } else {
                // Allocate a buffer from the pool
                match pool.alloc() {
                    Some(b) => b,
                    None => break,
                }
            };

            // Verify buffer has enough headroom
            if buf.headroom() < VIRTIO_NET_HDR_SIZE {
                pool.free(buf);
                continue;
            }

            // Allocate descriptors
            let header_idx = match self.rx_queue.alloc_desc() {
                Some(i) => i,
                None => {
                    pool.free(buf);
                    break;
                }
            };
            let data_idx = match self.rx_queue.alloc_desc() {
                Some(i) => i,
                None => {
                    self.rx_queue.free_desc(header_idx);
                    pool.free(buf);
                    break;
                }
            };

            unsafe {
                // Setup header descriptor (device writes header here)
                self.rx_queue.write_desc(
                    header_idx,
                    VringDesc {
                        addr: buf.buffer_phys_addr().as_u64(),
                        len: VIRTIO_NET_HDR_SIZE as u32,
                        flags: VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
                        next: data_idx,
                    },
                );

                // Setup data descriptor (device writes payload here)
                self.rx_queue.write_desc(
                    data_idx,
                    VringDesc {
                        addr: buf.phys_addr().as_u64(),
                        len: buf.payload_capacity() as u32,
                        flags: VRING_DESC_F_WRITE,
                        next: 0,
                    },
                );

                // Add to available ring
                self.rx_queue.push_avail(header_idx);
            }

            // Track inflight buffer
            // Track driver-owned chain link
            self.rx_chain_next[header_idx as usize] = Some(data_idx);
            // Store RxInflight with driver-tracked capacity
            // Capture capacity BEFORE moving buf into the struct
            let posted_capacity = buf.payload_capacity();
            self.rx_inflight[header_idx as usize] = Some(RxInflight {
                buf,
                capacity: posted_capacity,
            });
            posted += 1;
        }

        // Notify device about new buffers
        if posted > 0 {
            unsafe {
                self.transport
                    .notify(QUEUE_RX, self.rx_queue.notify_offset());
            }
        }

        posted
    }

    fn rx_owned_rx_buffers(&self) -> usize {
        // RX-COMPLETION: owned = posted + completed-but-
        // undelivered + recycle-pending. Counting only `rx_inflight` would let
        // completions piling up in `rx_ready` read as zero depth and bypass
        // the ingress loop's per-device pool cap (Codex round-21 finding 4).
        self.rx_inflight.iter().filter(|e| e.is_some()).count()
            + self.rx_ready.len()
            + self.rx_recycle.len()
    }

    fn rx_recycle_pending(&self) -> usize {
        if self.teardown_complete {
            self.rx_recycle.len()
                + self.rx_ready.len()
                + self
                    .rx_inflight
                    .iter()
                    .filter(|entry| entry.is_some())
                    .count()
        } else {
            self.rx_recycle.len()
        }
    }

    fn poll(&mut self) -> bool {
        if self.teardown_complete || self.queue_fault_pending || self.ownership_reset_pending {
            return false;
        }
        let tx_done = self.reclaim_tx();
        if self.queue_fault_pending || self.tx_queue.is_fatal() {
            // Once either device-owned ring is malformed, do not
            // consume entries from the sibling ring before process-context
            // quarantine runs.
            self.queue_fault_pending = true;
            return tx_done > 0;
        }
        let mut rx_done = 0;

        // Process all available RX completions
        // Note: In poll context, we don't have the pool to return buffers on error
        loop {
            match self.pop_rx_used(None) {
                Ok(Some(buf)) => {
                    // Use bounded enqueue to prevent memory exhaustion
                    self.enqueue_rx_ready(buf);
                    rx_done += 1;
                }
                Ok(None) => break,
                Err(_) => {
                    self.stats.rx_errors += 1;
                    break;
                }
            }
        }

        if self.queue_fault_pending || self.rx_queue.is_fatal() || self.tx_queue.is_fatal() {
            // `poll` is also called by `handle_interrupt`; reset/allocator
            // work is therefore deferred to receive/replenish in process
            // context rather than running with IRQs disabled.
            self.queue_fault_pending = true;
            return tx_done > 0;
        }

        tx_done > 0 || rx_done > 0
    }

    fn handle_interrupt(&mut self) {
        // In interrupt context, just poll the queues
        let _ = self.poll();
    }

    fn tx_packets(&self) -> u64 {
        self.stats.tx_packets
    }

    fn tx_bytes(&self) -> u64 {
        self.stats.tx_bytes
    }

    fn rx_packets(&self) -> u64 {
        self.stats.rx_packets
    }

    fn rx_bytes(&self) -> u64 {
        self.stats.rx_bytes
    }

    fn tx_errors(&self) -> u64 {
        self.stats.tx_errors
    }

    fn rx_errors(&self) -> u64 {
        self.stats.rx_errors
    }

    fn rx_dropped(&self) -> u64 {
        self.stats.rx_dropped
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

// Removed alloc_dma_memory() function that used mem::forget().
// DMA buffers are now allocated directly in setup_queue() and stored in the
// VirtioNetDevice struct for proper lifetime management.

#[cfg(test)]
mod completion_tests {
    use super::*;

    #[test]
    fn forged_payload_and_duplicate_ids_cannot_release_live_chains() {
        let mut links = [Some(1), None, Some(3), None];
        let mut buffers = [Some(100), None, Some(200), None];
        for id in [1, 3, 4, u32::MAX] {
            assert_eq!(take_completed_chain(id, &mut links, &mut buffers), None);
            assert_eq!(links, [Some(1), None, Some(3), None]);
            assert_eq!(buffers, [Some(100), None, Some(200), None]);
        }
        assert_eq!(
            take_completed_chain(0, &mut links, &mut buffers),
            Some((1, 100))
        );
        assert_eq!(take_completed_chain(0, &mut links, &mut buffers), None);
        assert_eq!(buffers[2], Some(200));
        assert_eq!(
            take_completed_chain(2, &mut links, &mut buffers),
            Some((3, 200))
        );
        // An orphaned metadata half is not a completion either.
        links[0] = Some(1);
        assert_eq!(take_completed_chain(0, &mut links, &mut buffers), None);
        assert_eq!(links[0], Some(1));
    }

    #[test]
    fn virtio_net_negotiates_access_platform_only_when_offered() {
        let base = VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC;
        let unknown = 1u64 << 60;
        for offered in [base, base | (1u64 << 33)] {
            let (negotiated, _) = negotiate_virtio_net_features(offered | unknown);
            assert_eq!(negotiated, offered);
        }
    }

    #[test]
    fn virtio_net_offload_negotiation_csum_and_tso4_gso() {
        mm::publish_heap_budgets();

        // VirtIO 1.2 §5.1.3.1: HOST_TSO4/6 must NOT be negotiated without CSUM.
        let (feats_no_csum, caps_no_csum) =
            negotiate_virtio_net_features(VIRTIO_F_VERSION_1 | VIRTIO_NET_F_HOST_TSO4);
        assert_eq!(feats_no_csum & VIRTIO_NET_F_HOST_TSO4, 0);
        assert!(!caps_no_csum.tx_checksum);
        assert!(!caps_no_csum.tso);

        // Full offload set negotiates CSUM, GUEST_CSUM, HOST_TSO4, HOST_TSO6.
        let full_dev = VIRTIO_F_VERSION_1
            | VIRTIO_NET_F_MAC
            | VIRTIO_NET_F_STATUS
            | VIRTIO_NET_F_CSUM
            | VIRTIO_NET_F_GUEST_CSUM
            | VIRTIO_NET_F_HOST_TSO4
            | VIRTIO_NET_F_HOST_TSO6;
        let (feats, caps) = negotiate_virtio_net_features(full_dev);
        assert!(
            caps.tx_checksum && caps.rx_checksum && caps.tso && caps.tso4 && caps.tso6 && caps.gso
        );

        // CSUM + HOST_TSO6 without HOST_TSO4 must NOT advertise IPv4 TSO (`tso4`).
        let (tso6_only_feat, tso6_only_caps) = negotiate_virtio_net_features(
            VIRTIO_F_VERSION_1 | VIRTIO_NET_F_CSUM | VIRTIO_NET_F_HOST_TSO6,
        );
        assert_ne!(tso6_only_feat & VIRTIO_NET_F_HOST_TSO6, 0);
        assert_eq!(tso6_only_feat & VIRTIO_NET_F_HOST_TSO4, 0);
        assert!(tso6_only_caps.tx_checksum);
        assert!(tso6_only_caps.tso && tso6_only_caps.tso6 && !tso6_only_caps.tso4);

        // TX header encoding validates bounds and feature bits.
        let tso_hdr = encode_tx_virtio_hdr(
            TxOffload::Tso4 {
                hdr_len: 54,
                gso_size: 1460,
                csum_start: 34,
                csum_offset: 16,
            },
            3000,
            feats,
        )
        .expect("valid TSO4 header");
        assert_eq!(tso_hdr.flags, VIRTIO_NET_HDR_F_NEEDS_CSUM);
        assert_eq!(tso_hdr.gso_type, VIRTIO_NET_HDR_GSO_TCPV4);
        assert_eq!(tso_hdr.hdr_len, 54);
        assert_eq!(tso_hdr.gso_size, 1460);
        assert!(encode_tx_virtio_hdr(
            TxOffload::Csum {
                csum_start: 50,
                csum_offset: 16,
            },
            60,
            feats,
        )
        .is_err());

        // RX NEEDS_CSUM partial checksum completion matches RFC 1071 TCP checksum.
        let src_ip = crate::ipv4::Ipv4Addr::new(10, 0, 2, 15);
        let dst_ip = crate::ipv4::Ipv4Addr::new(10, 0, 2, 2);
        let payload = [0x5Au8; 64];
        let mut frame = alloc::vec![0u8; 14 + 20 + 20 + payload.len()];
        frame[12..14].copy_from_slice(&crate::ethernet::ETHERTYPE_IPV4.to_be_bytes());
        let ip_hdr = crate::ipv4::build_ipv4_header(
            src_ip,
            dst_ip,
            crate::ipv4::Ipv4Proto::Tcp,
            (20 + payload.len()) as u16,
            64,
        );
        frame[14..34].copy_from_slice(&ip_hdr);
        let mut tcp_hdr = crate::tcp::TcpHeader::new(
            12345,
            80,
            1000,
            2000,
            crate::tcp::TCP_FLAG_ACK | crate::tcp::TCP_FLAG_PSH,
            65535,
        );
        // Pre-seed pseudo-header sum (uncomplemented) per VirtIO 1.2 §5.1.6.2.
        let tcp_len = (20 + payload.len()) as u16;
        let mut psum: u32 = 0;
        for b in [
            u16::from_be_bytes([src_ip.0[0], src_ip.0[1]]),
            u16::from_be_bytes([src_ip.0[2], src_ip.0[3]]),
            u16::from_be_bytes([dst_ip.0[0], dst_ip.0[1]]),
            u16::from_be_bytes([dst_ip.0[2], dst_ip.0[3]]),
            crate::tcp::TCP_PROTO as u16,
            tcp_len,
        ] {
            psum += u32::from(b);
        }
        while (psum >> 16) != 0 {
            psum = (psum & 0xffff) + (psum >> 16);
        }
        tcp_hdr.checksum = psum as u16;
        frame[34..54].copy_from_slice(&tcp_hdr.to_bytes());
        frame[54..].copy_from_slice(&payload);

        let rx_hdr = VirtioNetHdr {
            flags: VIRTIO_NET_HDR_F_NEEDS_CSUM,
            csum_start: 34,
            csum_offset: 16,
            ..Default::default()
        };
        assert_eq!(
            decode_rx_virtio_hdr(&rx_hdr, &mut frame, feats),
            Ok(RxOffload::ChecksumVerified)
        );
        assert!(crate::tcp::verify_tcp_checksum(
            src_ip,
            dst_ip,
            &frame[34..]
        ));

        // Malicious OOB RX csum_start/csum_offset must be rejected fail-closed.
        let bad_rx_hdr = VirtioNetHdr {
            flags: VIRTIO_NET_HDR_F_NEEDS_CSUM,
            csum_start: 1000,
            csum_offset: 16,
            ..Default::default()
        };
        assert_eq!(
            decode_rx_virtio_hdr(&bad_rx_hdr, &mut frame, feats),
            Err(RxError::InvalidPacket)
        );

        // Software TSOv4 GSO splits a 300-byte TCP payload into 3x100-byte valid wire frames,
        // preserving PSH only on the final segment.
        let mut big = alloc::vec![0u8; 14 + 20 + 20 + 300];
        big[12..14].copy_from_slice(&crate::ethernet::ETHERTYPE_IPV4.to_be_bytes());
        let big_ip = crate::ipv4::build_ipv4_header(
            src_ip,
            dst_ip,
            crate::ipv4::Ipv4Proto::Tcp,
            (20 + 300) as u16,
            64,
        );
        big[14..34].copy_from_slice(&big_ip);
        let big_tcp = crate::tcp::TcpHeader::new(
            12345,
            80,
            5000,
            1,
            crate::tcp::TCP_FLAG_ACK | crate::tcp::TCP_FLAG_PSH | crate::tcp::TCP_FLAG_FIN,
            65535,
        );
        big[34..54].copy_from_slice(&big_tcp.to_bytes());
        for (i, b) in big[54..].iter_mut().enumerate() {
            *b = (i & 0xff) as u8;
        }
        let mut segs: alloc::vec::Vec<alloc::vec::Vec<u8>> = alloc::vec::Vec::new();
        let n = segment_tcp_v4_gso(&big, 100, &mut |s| segs.push(s.to_vec()))
            .expect("software TSOv4 segmentation");
        assert_eq!(n, 3);
        for (idx, seg) in segs.iter().enumerate() {
            assert_eq!(seg.len(), 14 + 20 + 20 + 100);
            let (ih, _opts, ip_pay) =
                crate::ipv4::parse_ipv4(&seg[14..]).expect("valid segmented IPv4");
            assert_eq!(ih.total_len as usize, 20 + 20 + 100);
            assert!(crate::tcp::verify_tcp_checksum(src_ip, dst_ip, ip_pay));
            let th = crate::tcp::parse_tcp_header(ip_pay).expect("valid segmented TCP");
            assert_eq!(th.seq_num, 5000 + (idx as u32) * 100);
            if idx < 2 {
                assert_eq!(
                    th.flags & (crate::tcp::TCP_FLAG_PSH | crate::tcp::TCP_FLAG_FIN),
                    0
                );
            } else {
                assert_ne!(th.flags & crate::tcp::TCP_FLAG_PSH, 0);
                assert_ne!(th.flags & crate::tcp::TCP_FLAG_FIN, 0);
            }
        }
    }

    #[test]
    fn rx_ready_preserves_strict_fifo_order_across_bursts() {
        let mut rx_ready: alloc::collections::VecDeque<u32> = alloc::collections::VecDeque::new();
        for seq in 0..64u32 {
            rx_ready.push_back(seq);
        }
        for expected in 0..64u32 {
            assert_eq!(rx_ready.pop_front(), Some(expected));
        }
        assert!(rx_ready.is_empty());
    }

    #[test]
    fn issue915_rx_completions_preserve_full_frames_and_recycle_invalid_lengths() {
        let pool = BufPool::new_host_with_mtu_for_test(1, crate::stack::RX_INGRESS_FRAME_CAPACITY);
        let mut recycle = Vec::new();
        let post = || {
            let buf = pool.alloc().expect("RX buffer recycled");
            let capacity = buf.payload_capacity();
            assert_eq!(capacity, 1518);
            RxInflight { buf, capacity }
        };
        for frame_len in [1514, 1518] {
            let mut posted = post();
            posted.buf.dirty_all_dma_bytes(0x5a);
            let buf = posted
                .complete(VIRTIO_NET_HDR_SIZE + frame_len, &mut recycle, Some(&pool))
                .unwrap();
            assert_eq!(buf.len(), frame_len);
            assert_eq!(buf.data()[frame_len - 1], 0x5a);
            pool.free(buf);
        }
        for len in [
            VIRTIO_NET_HDR_SIZE - 1,
            VIRTIO_NET_HDR_SIZE + 1519,
            u32::MAX as usize,
        ] {
            assert!(matches!(
                post().complete(len, &mut recycle, Some(&pool)),
                Err(RxError::InvalidPacket)
            ));
            assert!(recycle.is_empty());
        }
        let mut posted = post();
        posted.capacity = 1500;
        assert!(matches!(
            posted.complete(VIRTIO_NET_HDR_SIZE + 1514, &mut recycle, None),
            Err(RxError::InvalidPacket)
        ));
        assert_eq!(recycle.len(), 1);
        assert!(recycle[0].is_empty());
    }

    #[test]
    fn recycle_rx_buffer_zeros_dma_page_and_resets_exactly_once() {
        let pool = BufPool::new_host_for_test(4);
        let mut rx_recycle = Vec::new();

        // 1) Returning to an active BufPool must perform exactly ONE reset
        //    (inside `BufPool::free`) and leave the entire 4 KiB DMA page zeroed.
        let mut buf = pool.alloc().expect("pool buffer");
        let before_pool = buf.reset_count();
        buf.dirty_all_dma_bytes(0xA5);
        recycle_rx_buffer_into(&mut rx_recycle, Some(&pool), buf);
        assert!(rx_recycle.is_empty());

        let recycled = pool.alloc().expect("recycled buffer from pool");
        assert_eq!(
            recycled.reset_count(),
            before_pool + 1,
            "pool-backed recycle must reset NetBuf exactly once (not twice)"
        );
        assert!(
            recycled.raw_dma_bytes().iter().all(|&b| b == 0),
            "recycled pool buffer DMA page must be completely zeroed"
        );

        // 2) Stashing into `rx_recycle` when no pool is provided must also
        //    reset exactly once and leave the DMA page zeroed.
        let mut buf2 = recycled;
        let before_local = buf2.reset_count();
        buf2.dirty_all_dma_bytes(0x5A);
        recycle_rx_buffer_into(&mut rx_recycle, None, buf2);
        assert_eq!(rx_recycle.len(), 1);
        let stashed = rx_recycle.pop().unwrap();
        assert_eq!(stashed.reset_count(), before_local + 1);
        assert!(stashed.raw_dma_bytes().iter().all(|&b| b == 0));

        pool.free(stashed);
    }
}

/// Core RX buffer recycling helper shared by [`VirtioNetDevice::recycle_rx_buffer`]
/// and hosted tests. Avoids double-zeroing when returning a buffer to `BufPool`,
/// which already calls [`NetBuf::reset`].
fn recycle_rx_buffer_into(rx_recycle: &mut Vec<NetBuf>, pool: Option<&BufPool>, mut buf: NetBuf) {
    if let Some(pool) = pool {
        pool.free(buf);
    } else if rx_recycle.len() < MAX_RX_READY_QUEUE {
        buf.reset();
        rx_recycle.push(buf);
    }
}
