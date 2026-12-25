//! VirtIO-vsock (`AF_VSOCK = 40`) Host↔Guest Socket Transport.
//!
//! Implements VirtIO Spec §5.10 (`VIRTIO_ID_VSOCK = 19`, PCI device `0x1053`):
//! - 44-byte `VirtioVsockHdr` wire framing (`REQUEST`, `RESPONSE`, `RST`,
//!   `SHUTDOWN`, `RW`, `CREDIT_UPDATE`, `CREDIT_REQUEST`).
//! - Context IDs (`VMADDR_CID_HYPERVISOR = 0`, `VMADDR_CID_LOCAL = 1`,
//!   `VMADDR_CID_HOST = 2`, guest CID >= 3).
//! - Credit-based stream flow control (`buf_alloc`, `fwd_cnt`, `tx_cnt`) and
//!   bounded `VsockTransport` connection table.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::sync::Arc;
use spin::Mutex;

/// Linux `AF_VSOCK` address family constant.
pub const AF_VSOCK: u16 = 40;
/// VirtIO-vsock PCI vendor/device IDs.
pub const VIRTIO_VSOCK_PCI_VENDOR: u16 = 0x1AF4;
pub const VIRTIO_VSOCK_PCI_DEVICE: u16 = 0x1053;

/// Well-known VirtIO-vsock Context IDs (CIDs).
pub const VMADDR_CID_HYPERVISOR: u64 = 0;
pub const VMADDR_CID_LOCAL: u64 = 1;
pub const VMADDR_CID_HOST: u64 = 2;

/// VirtIO-vsock packet types (`VirtIO Spec §5.10.6`).
pub const VIRTIO_VSOCK_TYPE_STREAM: u16 = 1;
pub const VIRTIO_VSOCK_TYPE_SEQPACKET: u16 = 2;

/// VirtIO-vsock packet opcodes.
pub const VIRTIO_VSOCK_OP_INVALID: u16 = 0;
pub const VIRTIO_VSOCK_OP_REQUEST: u16 = 1;
pub const VIRTIO_VSOCK_OP_RESPONSE: u16 = 2;
pub const VIRTIO_VSOCK_OP_RST: u16 = 3;
pub const VIRTIO_VSOCK_OP_SHUTDOWN: u16 = 4;
pub const VIRTIO_VSOCK_OP_RW: u16 = 5;
pub const VIRTIO_VSOCK_OP_CREDIT_UPDATE: u16 = 6;
pub const VIRTIO_VSOCK_OP_CREDIT_REQUEST: u16 = 7;

/// 44-byte VirtIO-vsock wire packet header (`struct virtio_vsock_hdr`).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtioVsockHdr {
    pub src_cid: u64,
    pub dst_cid: u64,
    pub src_port: u32,
    pub dst_port: u32,
    pub len: u32,
    pub sock_type: u16,
    pub op: u16,
    pub flags: u32,
    pub buf_alloc: u32,
    pub fwd_cnt: u32,
}

const _: () = assert!(core::mem::size_of::<VirtioVsockHdr>() == 44);

impl VirtioVsockHdr {
    pub fn encode(&self) -> [u8; 44] {
        let mut out = [0u8; 44];
        let src_cid = self.src_cid;
        let dst_cid = self.dst_cid;
        let src_port = self.src_port;
        let dst_port = self.dst_port;
        let len = self.len;
        let sock_type = self.sock_type;
        let op = self.op;
        let flags = self.flags;
        let buf_alloc = self.buf_alloc;
        let fwd_cnt = self.fwd_cnt;
        out[0..8].copy_from_slice(&src_cid.to_le_bytes());
        out[8..16].copy_from_slice(&dst_cid.to_le_bytes());
        out[16..20].copy_from_slice(&src_port.to_le_bytes());
        out[20..24].copy_from_slice(&dst_port.to_le_bytes());
        out[24..28].copy_from_slice(&len.to_le_bytes());
        out[28..30].copy_from_slice(&sock_type.to_le_bytes());
        out[30..32].copy_from_slice(&op.to_le_bytes());
        out[32..36].copy_from_slice(&flags.to_le_bytes());
        out[36..40].copy_from_slice(&buf_alloc.to_le_bytes());
        out[40..44].copy_from_slice(&fwd_cnt.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 44 {
            return None;
        }
        Some(Self {
            src_cid: u64::from_le_bytes(raw[0..8].try_into().ok()?),
            dst_cid: u64::from_le_bytes(raw[8..16].try_into().ok()?),
            src_port: u32::from_le_bytes(raw[16..20].try_into().ok()?),
            dst_port: u32::from_le_bytes(raw[20..24].try_into().ok()?),
            len: u32::from_le_bytes(raw[24..28].try_into().ok()?),
            sock_type: u16::from_le_bytes(raw[28..30].try_into().ok()?),
            op: u16::from_le_bytes(raw[30..32].try_into().ok()?),
            flags: u32::from_le_bytes(raw[32..36].try_into().ok()?),
            buf_alloc: u32::from_le_bytes(raw[36..40].try_into().ok()?),
            fwd_cnt: u32::from_le_bytes(raw[40..44].try_into().ok()?),
        })
    }
}

/// VirtIO-vsock stream connection state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsockConnState {
    Connecting,
    Connected,
    Closed,
}

/// Fallible error returned by [`VsockConnection::build_send_packet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsockSendError {
    NotConnected,
    NoCredit,
    NoMem,
}

/// Fallible error returned by [`VsockConnection::on_rx_packet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsockRxError {
    InvalidState,
    Overflow,
    NoMem,
    Unsupported,
}

/// Credit-tracked VirtIO-vsock stream connection.
pub struct VsockConnection {
    pub local_cid: u64,
    pub local_port: u32,
    pub peer_cid: u64,
    pub peer_port: u32,
    pub state: VsockConnState,
    pub rx_buf_alloc: u32,
    pub rx_fwd_cnt: u32,
    pub peer_buf_alloc: u32,
    pub peer_fwd_cnt: u32,
    pub tx_cnt: u32,
    rx_queue: VecDeque<u8>,
}

impl VsockConnection {
    pub const DEFAULT_BUF_ALLOC: u32 = 64 * 1024;

    pub fn new(local_cid: u64, local_port: u32, peer_cid: u64, peer_port: u32) -> Self {
        Self {
            local_cid,
            local_port,
            peer_cid,
            peer_port,
            state: VsockConnState::Connecting,
            rx_buf_alloc: Self::DEFAULT_BUF_ALLOC,
            rx_fwd_cnt: 0,
            peer_buf_alloc: 0,
            peer_fwd_cnt: 0,
            tx_cnt: 0,
            rx_queue: VecDeque::new(),
        }
    }

    /// Available send credit advertised by peer (`peer_buf_alloc - (tx_cnt - peer_fwd_cnt)`).
    pub fn peer_free_credit(&self) -> u32 {
        let in_flight = self.tx_cnt.wrapping_sub(self.peer_fwd_cnt);
        self.peer_buf_alloc.saturating_sub(in_flight)
    }

    /// Build a `VIRTIO_VSOCK_OP_REQUEST` packet header to initiate connection.
    pub fn build_connect_request(&self) -> VirtioVsockHdr {
        VirtioVsockHdr {
            src_cid: self.local_cid,
            dst_cid: self.peer_cid,
            src_port: self.local_port,
            dst_port: self.peer_port,
            len: 0,
            sock_type: VIRTIO_VSOCK_TYPE_STREAM,
            op: VIRTIO_VSOCK_OP_REQUEST,
            flags: 0,
            buf_alloc: self.rx_buf_alloc,
            fwd_cnt: self.rx_fwd_cnt,
        }
    }

    /// Build a `VIRTIO_VSOCK_OP_RW` packet for up to available peer credit.
    /// Borrow the caller's staged bytes through synchronous transmission.
    pub fn build_send_packet<'a>(
        &mut self,
        payload: &'a [u8],
    ) -> Result<(VirtioVsockHdr, &'a [u8]), VsockSendError> {
        if self.state != VsockConnState::Connected {
            return Err(VsockSendError::NotConnected);
        }
        let credit = self.peer_free_credit() as usize;
        if credit == 0 || payload.is_empty() {
            return Err(VsockSendError::NoCredit);
        }
        let n = payload.len().min(credit);
        let out = &payload[..n];
        self.tx_cnt = self.tx_cnt.wrapping_add(n as u32);
        let hdr = VirtioVsockHdr {
            src_cid: self.local_cid,
            dst_cid: self.peer_cid,
            src_port: self.local_port,
            dst_port: self.peer_port,
            len: n as u32,
            sock_type: VIRTIO_VSOCK_TYPE_STREAM,
            op: VIRTIO_VSOCK_OP_RW,
            flags: 0,
            buf_alloc: self.rx_buf_alloc,
            fwd_cnt: self.rx_fwd_cnt,
        };
        Ok((hdr, out))
    }

    /// Roll back `tx_cnt` accounting when a transport transmission fails after
    /// `build_send_packet` reserved credit.
    pub fn rollback_tx_cnt(&mut self, bytes: usize) {
        self.tx_cnt = self.tx_cnt.wrapping_sub(bytes as u32);
    }

    /// Update peer credit accounting from an incoming header without changing
    /// connection state (used for directional `VIRTIO_VSOCK_OP_SHUTDOWN` and
    /// credit/data updates). Ignores stale out-of-order headers whose `fwd_cnt`
    /// precedes `self.peer_fwd_cnt` so an older `buf_alloc` can never pair with
    /// a newer `fwd_cnt` and inflate peer send credit.
    pub fn update_peer_credit(&mut self, hdr: &VirtioVsockHdr) {
        if hdr.fwd_cnt.wrapping_sub(self.peer_fwd_cnt) <= (u32::MAX / 2) {
            self.peer_fwd_cnt = hdr.fwd_cnt;
            // Clamp peer window to `u32::MAX / 2` so legitimate in-flight
            // credit replenishments never reach or exceed the half-range
            // wraparound threshold.
            self.peer_buf_alloc = hdr.buf_alloc.min(u32::MAX / 2);
        }
    }

    /// Process an incoming packet from the peer with fallible RX queue reservation.
    pub fn on_rx_packet(
        &mut self,
        hdr: &VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<(), VsockRxError> {
        self.on_rx_packet_with_reserve(hdr, payload, |_, _| Err(VsockRxError::NoMem))
    }

    /// Validate the packet and credit window before asking the owning endpoint
    /// to supply admitted capacity. Control packets never need this callback.
    pub fn on_rx_packet_with_reserve(
        &mut self,
        hdr: &VirtioVsockHdr,
        payload: &[u8],
        reserve: impl FnOnce(&mut VecDeque<u8>, usize) -> Result<(), VsockRxError>,
    ) -> Result<(), VsockRxError> {
        if hdr.sock_type != VIRTIO_VSOCK_TYPE_STREAM {
            return Err(VsockRxError::Unsupported);
        }
        if (hdr.len as usize) != payload.len() {
            return Err(VsockRxError::InvalidState);
        }
        if self.state == VsockConnState::Closed {
            return Err(VsockRxError::InvalidState);
        }
        match hdr.op {
            VIRTIO_VSOCK_OP_RESPONSE => {
                if self.state != VsockConnState::Connecting {
                    return Err(VsockRxError::InvalidState);
                }
                self.peer_buf_alloc = hdr.buf_alloc.min(u32::MAX / 2);
                self.peer_fwd_cnt = hdr.fwd_cnt;
                self.state = VsockConnState::Connected;
                Ok(())
            }
            VIRTIO_VSOCK_OP_RW => {
                if self.state != VsockConnState::Connected {
                    return Err(VsockRxError::InvalidState);
                }
                let max_free = (self.rx_buf_alloc as usize).saturating_sub(self.rx_queue.len());
                if payload.len() > max_free {
                    return Err(VsockRxError::Overflow);
                }
                let required = self.rx_queue.len() + payload.len();
                if required > self.rx_queue.capacity() {
                    reserve(&mut self.rx_queue, required)?;
                    if required > self.rx_queue.capacity() {
                        return Err(VsockRxError::NoMem);
                    }
                }
                self.rx_queue.extend(payload.iter().copied());
                self.update_peer_credit(hdr);
                Ok(())
            }
            VIRTIO_VSOCK_OP_CREDIT_UPDATE | VIRTIO_VSOCK_OP_CREDIT_REQUEST => {
                self.update_peer_credit(hdr);
                Ok(())
            }
            VIRTIO_VSOCK_OP_RST | VIRTIO_VSOCK_OP_SHUTDOWN => {
                self.update_peer_credit(hdr);
                self.state = VsockConnState::Closed;
                Ok(())
            }
            _ => Err(VsockRxError::Unsupported),
        }
    }

    /// Copy up to `out.len()` received bytes without removing them or advancing credit (`MSG_PEEK`).
    pub fn peek_rx(&self, out: &mut [u8]) -> usize {
        let n = out.len().min(self.rx_queue.len());
        let (s1, s2) = self.rx_queue.as_slices();
        let n1 = n.min(s1.len());
        out[..n1].copy_from_slice(&s1[..n1]);
        let n2 = n - n1;
        if n2 > 0 {
            out[n1..n].copy_from_slice(&s2[..n2]);
        }
        n
    }

    /// Drain received bytes and advance `rx_fwd_cnt` credit counter.
    pub fn read_rx(&mut self, out: &mut [u8]) -> usize {
        let n = self.peek_rx(out);
        if n > 0 {
            self.rx_queue.drain(..n);
            self.rx_fwd_cnt = self.rx_fwd_cnt.wrapping_add(n as u32);
        }
        n
    }

    /// Discard up to `count` already-copied bytes from the front of the RX queue
    /// and advance `rx_fwd_cnt` credit counter (used for transactional copyout).
    pub fn consume_rx(&mut self, count: usize) -> usize {
        let n = count.min(self.rx_queue.len());
        if n > 0 {
            self.rx_queue.drain(..n);
            self.rx_fwd_cnt = self.rx_fwd_cnt.wrapping_add(n as u32);
        }
        n
    }

    pub fn rx_available(&self) -> usize {
        self.rx_queue.len()
    }

    pub fn clear_rx(&mut self) {
        self.rx_queue.clear();
    }
}

// ============================================================================
// PCI Discovery & Global VirtIO-vsock Transport State
// ============================================================================

/// Default guest CID when no hypervisor VirtIO-vsock PCI config overrides it.
pub const DEFAULT_GUEST_CID: u64 = 3;

/// Global VirtIO-vsock transport metadata (local CID & discovered PCI device).
pub struct VsockGlobalState {
    pub local_cid: u64,
    pub pci_bdf: Option<(u8, u8, u8)>,
    next_ephemeral_port: u32,
}

impl VsockGlobalState {
    pub const fn new() -> Self {
        Self {
            local_cid: DEFAULT_GUEST_CID,
            pci_bdf: None,
            next_ephemeral_port: 49_152,
        }
    }

    pub fn alloc_ephemeral_port(&mut self) -> u32 {
        let port = self.next_ephemeral_port;
        self.next_ephemeral_port = if port >= 65_530 { 49_152 } else { port + 1 };
        port
    }
}

impl Default for VsockGlobalState {
    fn default() -> Self {
        Self::new()
    }
}

pub static GLOBAL_VSOCK_STATE: Mutex<VsockGlobalState> = Mutex::new(VsockGlobalState::new());

static VIRTIO_VSOCK_DRIVER_IDS: [crate::bus::DriverIdTable; 1] = [crate::bus::DriverIdTable {
    bus: crate::bus::BusType::Pci,
    vendor_id: VIRTIO_VSOCK_PCI_VENDOR,
    product_id: VIRTIO_VSOCK_PCI_DEVICE,
    class_code: 0,
}];

/// Probe PCI for VirtIO-vsock (`0x1AF4:0x1053`), register in `GLOBAL_BUS_REGISTRY`,
/// and return `(pci_found, local_cid)`.
pub fn init_vsock_subsystem() -> (bool, u64) {
    let found = crate::bus::pci_scan_matching(|d| {
        d.vendor_id == VIRTIO_VSOCK_PCI_VENDOR && d.device_id == VIRTIO_VSOCK_PCI_DEVICE
    });
    let mut bus = crate::bus::GLOBAL_BUS_REGISTRY.lock();
    bus.register_driver(crate::bus::DriverDescriptor {
        name: "vmw_vsock_virtio_transport",
        id_table: &VIRTIO_VSOCK_DRIVER_IDS,
    });
    let mut st = GLOBAL_VSOCK_STATE.lock();
    if let Some(dev) = found.first() {
        st.pci_bdf = Some((dev.bus, dev.device, dev.function));
        let devpath = format!(
            "/devices/pci0000:{:02x}/{:02x}:{:02x}.{}",
            dev.bus, dev.bus, dev.device, dev.function
        );
        bus.register_device(
            crate::bus::BusType::Pci,
            dev.vendor_id,
            dev.device_id,
            dev.class_code,
            &devpath,
        );
    }
    (st.pci_bdf.is_some(), st.local_cid)
}

/// Live VirtIO-vsock host transport hook (implemented when VirtIO-vsock PCI
/// virtqueues are initialized and connected to the hypervisor/host).
pub trait VsockHostTransport: Send + Sync {
    /// Maximum payload bytes per single `VIRTIO_VSOCK_OP_RW` packet supported by
    /// this transport (defaults to one 4 KiB DMA buffer minus the 44-byte header).
    fn max_payload_bytes(&self) -> usize {
        4096 - 44
    }

    /// Deliver an outgoing VirtIO-vsock control or data packet (`hdr || payload`)
    /// to the host transport.
    fn send_packet(&self, hdr: &VirtioVsockHdr, payload: &[u8]) -> Result<(), ()>;

    /// Ok(false) means no packet was accepted due to temporary queue pressure.
    /// Existing synchronous transports only report success or failure.
    fn try_send_packet(&self, hdr: &VirtioVsockHdr, payload: &[u8]) -> Result<bool, ()> {
        self.send_packet(hdr, payload).map(|_| true)
    }

    /// Same as [`try_send_packet`], returning the transport's current RX batch
    /// epoch sampled atomically under the hardware lock on acceptance (`Ok(Some(epoch))`),
    /// `Ok(None)` when transiently full, or `Err(())` on a permanent error.
    fn try_send_packet_with_rx_epoch(
        &self,
        hdr: &VirtioVsockHdr,
        payload: &[u8],
    ) -> Result<Option<u64>, ()> {
        match self.try_send_packet(hdr, payload)? {
            true => Ok(Some(0)),
            false => Ok(None),
        }
    }

    /// Optionally drain pending completed RX packets in safe process context.
    fn poll_rx(&self) {}
}

static VSOCK_HOST_TRANSPORT: Mutex<Option<Arc<dyn VsockHostTransport>>> = Mutex::new(None);

/// Register a live VirtIO-vsock host transport.
pub fn register_host_transport(transport: Arc<dyn VsockHostTransport>) {
    *VSOCK_HOST_TRANSPORT.lock() = Some(transport);
}

/// Swap the registered host transport, returning the previous one.
pub fn swap_host_transport(
    transport: Option<Arc<dyn VsockHostTransport>>,
) -> Option<Arc<dyn VsockHostTransport>> {
    core::mem::replace(&mut *VSOCK_HOST_TRANSPORT.lock(), transport)
}

/// Return whether a live VirtIO-vsock host transport is active.
pub fn has_live_host_transport() -> bool {
    VSOCK_HOST_TRANSPORT.lock().is_some()
}

/// Snapshot the registered host transport, if any.
pub fn host_transport() -> Option<Arc<dyn VsockHostTransport>> {
    VSOCK_HOST_TRANSPORT.lock().clone()
}

/// Update the local VM Context ID (e.g. after reading `guest_cid` from VirtIO-vsock
/// PCI device-specific configuration space).
pub fn set_local_cid(cid: u64) {
    if cid >= 3 {
        GLOBAL_VSOCK_STATE.lock().local_cid = cid;
    }
}

/// Return the local VM Context ID (`IOCTL_VM_SOCKETS_GET_LOCAL_CID`).
pub fn local_cid() -> u64 {
    GLOBAL_VSOCK_STATE.lock().local_cid
}

/// Allocate an ephemeral `AF_VSOCK` client port (`49152..=65530`).
pub fn alloc_ephemeral_port() -> u32 {
    GLOBAL_VSOCK_STATE.lock().alloc_ephemeral_port()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtio_vsock_framing_credit_flow_and_handshake() {
        let mut client = VsockConnection::new(3, 40000, VMADDR_CID_HOST, 9000);
        let req = client.build_connect_request();
        let wire = req.encode();
        let decoded = VirtioVsockHdr::decode(&wire).unwrap();
        assert_eq!({ decoded.op }, VIRTIO_VSOCK_OP_REQUEST);
        assert_eq!({ decoded.dst_cid }, VMADDR_CID_HOST);

        // Peer responds with 16 bytes of initial buffer credit.
        let resp = VirtioVsockHdr {
            src_cid: VMADDR_CID_HOST,
            dst_cid: 3,
            src_port: 9000,
            dst_port: 40000,
            len: 0,
            sock_type: VIRTIO_VSOCK_TYPE_STREAM,
            op: VIRTIO_VSOCK_OP_RESPONSE,
            flags: 0,
            buf_alloc: 16,
            fwd_cnt: 0,
        };
        client.on_rx_packet(&resp, &[]).unwrap();
        assert_eq!(client.state, VsockConnState::Connected);
        assert_eq!(client.peer_free_credit(), 16);

        // Sending 20 bytes clamps to 16-byte peer credit window.
        let (hdr, data) = client.build_send_packet(&[0x5Au8; 20]).unwrap();
        assert_eq!({ hdr.len }, 16);
        assert_eq!(data.len(), 16);
        assert_eq!(client.peer_free_credit(), 0);
        assert_eq!(
            client.build_send_packet(b"blocked"),
            Err(VsockSendError::NoCredit)
        );

        // Credit request is accepted and refreshes peer credit accounting.
        let credit_req = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_CREDIT_REQUEST,
            len: 0,
            buf_alloc: 16,
            fwd_cnt: 0,
            ..resp
        };
        client.on_rx_packet(&credit_req, &[]).unwrap();

        // Peer sends data + credit update.
        let rx_hdr = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_RW,
            len: 5,
            buf_alloc: 16,
            fwd_cnt: 16,
            ..resp
        };
        let credit = client.peer_free_credit();
        assert_eq!(
            client.on_rx_packet_with_reserve(&rx_hdr, b"hello", |_, _| Err(VsockRxError::NoMem)),
            Err(VsockRxError::NoMem)
        );
        assert_eq!(client.rx_available(), 0);
        assert_eq!(client.peer_free_credit(), credit);
        client
            .on_rx_packet_with_reserve(&rx_hdr, b"hello", |queue, required| {
                queue
                    .try_reserve_exact(required)
                    .map_err(|_| VsockRxError::NoMem)
            })
            .unwrap();
        assert_eq!(client.peer_free_credit(), 16);
        let mut buf = [0u8; 8];
        assert_eq!(client.read_rx(&mut buf), 5);
        assert_eq!(&buf[..5], b"hello");
        assert_eq!(client.rx_fwd_cnt, 5);
    }

    #[test]
    fn vsock_rx_rejects_closed_resurrection_and_header_mismatch() {
        let mut client = VsockConnection::new(3, 40001, VMADDR_CID_HOST, 9001);
        client.state = VsockConnState::Connecting;
        let bad_type = VirtioVsockHdr {
            src_cid: VMADDR_CID_HOST,
            dst_cid: 3,
            src_port: 9001,
            dst_port: 40001,
            len: 0,
            sock_type: 99,
            op: VIRTIO_VSOCK_OP_RESPONSE,
            flags: 0,
            buf_alloc: 9999,
            fwd_cnt: 77,
        };
        assert_eq!(
            client.on_rx_packet(&bad_type, &[]),
            Err(VsockRxError::Unsupported)
        );
        assert_eq!(client.peer_buf_alloc, 0);

        let resp = VirtioVsockHdr {
            sock_type: VIRTIO_VSOCK_TYPE_STREAM,
            buf_alloc: 64,
            fwd_cnt: 0,
            ..bad_type
        };
        client.on_rx_packet(&resp, &[]).unwrap();
        assert_eq!(client.state, VsockConnState::Connected);

        // Header len != payload len must be rejected without mutating peer credit.
        let bad_len = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_RW,
            len: 10,
            buf_alloc: 1234,
            fwd_cnt: 5,
            ..resp
        };
        assert_eq!(
            client.on_rx_packet(&bad_len, b"short"),
            Err(VsockRxError::InvalidState)
        );
        assert_eq!(client.peer_buf_alloc, 64);

        // Stale out-of-order credit updates whose fwd_cnt precedes peer_fwd_cnt
        // must not overwrite peer_buf_alloc with an older advertisement.
        let newer_credit = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_CREDIT_UPDATE,
            len: 0,
            buf_alloc: 32,
            fwd_cnt: 100,
            ..resp
        };
        client.on_rx_packet(&newer_credit, &[]).unwrap();
        assert_eq!(client.peer_fwd_cnt, 100);
        assert_eq!(client.peer_buf_alloc, 32);
        let stale_credit = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_CREDIT_UPDATE,
            len: 0,
            buf_alloc: 4096,
            fwd_cnt: 50,
            ..resp
        };
        client.on_rx_packet(&stale_credit, &[]).unwrap();
        assert_eq!(client.peer_fwd_cnt, 100);
        assert_eq!(
            client.peer_buf_alloc, 32,
            "stale credit update must not overwrite peer_buf_alloc"
        );

        // Close via RST; subsequent OP_RESPONSE must NOT resurrect the socket.
        let rst = VirtioVsockHdr {
            op: VIRTIO_VSOCK_OP_RST,
            len: 0,
            ..resp
        };
        client.on_rx_packet(&rst, &[]).unwrap();
        assert_eq!(client.state, VsockConnState::Closed);
        assert_eq!(
            client.on_rx_packet(&resp, &[]),
            Err(VsockRxError::InvalidState)
        );
        assert_eq!(client.state, VsockConnState::Closed);
    }
}
