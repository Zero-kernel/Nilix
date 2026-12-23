//! VirtIO-FS (FUSE-over-VirtIO) Host Directory Sharing Driver.
//!
//! Implements VirtIO Spec §5.11 (`VIRTIO_ID_FS = 26`, PCI device `0x105A`):
//! - VirtIO-FS configuration space decoding (`tag[36]` UTF-8 mount tag + `num_request_queues`).
//! - Linux FUSE 7.x wire framing (`FuseInHeader` 40 bytes, `FuseOutHeader` 16 bytes)
//!   over VirtIO request virtqueues (`FUSE_LOOKUP`, `FUSE_GETATTR`, `FUSE_OPEN`,
//!   `FUSE_READ`, `FUSE_WRITE`, `FUSE_RELEASE`, `FUSE_INIT`, `FUSE_READDIR`).
//! - `VirtioFsSession` request-ID multiplexer tracking in-flight FUSE requests.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use spin::Mutex;

/// VirtIO-FS PCI vendor/device IDs.
pub const VIRTIO_FS_PCI_VENDOR: u16 = 0x1AF4;
pub const VIRTIO_FS_PCI_DEVICE: u16 = 0x105A;

/// Linux FUSE opcodes transmitted over VirtIO-FS request queues.
pub const FUSE_LOOKUP: u32 = 1;
pub const FUSE_FORGET: u32 = 2;
pub const FUSE_GETATTR: u32 = 3;
pub const FUSE_SETATTR: u32 = 4;
pub const FUSE_READLINK: u32 = 5;
pub const FUSE_OPEN: u32 = 14;
pub const FUSE_READ: u32 = 15;
pub const FUSE_WRITE: u32 = 16;
pub const FUSE_RELEASE: u32 = 18;
pub const FUSE_FSYNC: u32 = 20;
pub const FUSE_INIT: u32 = 26;
pub const FUSE_OPENDIR: u32 = 27;
pub const FUSE_READDIR: u32 = 28;
pub const FUSE_RELEASEDIR: u32 = 29;
pub const FUSE_FSYNCDIR: u32 = 30;
pub const FUSE_SYNCFS: u32 = 50;

/// Parsed VirtIO-FS device configuration space (`struct virtio_fs_config`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioFsConfig {
    pub tag: String,
    pub num_request_queues: u32,
}

impl VirtioFsConfig {
    /// Decode 40-byte VirtIO-FS PCI device config (`tag[36] + num_request_queues[4]`).
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 40 {
            return None;
        }
        let tag_bytes = &raw[0..36];
        let tag_len = tag_bytes.iter().position(|&b| b == 0).unwrap_or(36);
        let tag = core::str::from_utf8(&tag_bytes[..tag_len]).ok()?;
        let num_request_queues = u32::from_le_bytes(raw[36..40].try_into().ok()?);
        if tag.is_empty() || num_request_queues == 0 {
            return None;
        }
        Some(Self {
            tag: String::from(tag),
            num_request_queues,
        })
    }
}

/// 40-byte FUSE request header (`struct fuse_in_header`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FuseInHeader {
    pub len: u32,
    pub opcode: u32,
    pub unique: u64,
    pub nodeid: u64,
    pub uid: u32,
    pub gid: u32,
    pub pid: u32,
    pub padding: u32,
}

const _: () = assert!(core::mem::size_of::<FuseInHeader>() == 40);

impl FuseInHeader {
    pub fn encode(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&self.len.to_le_bytes());
        out[4..8].copy_from_slice(&self.opcode.to_le_bytes());
        out[8..16].copy_from_slice(&self.unique.to_le_bytes());
        out[16..24].copy_from_slice(&self.nodeid.to_le_bytes());
        out[24..28].copy_from_slice(&self.uid.to_le_bytes());
        out[28..32].copy_from_slice(&self.gid.to_le_bytes());
        out[32..36].copy_from_slice(&self.pid.to_le_bytes());
        out[36..40].copy_from_slice(&self.padding.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 40 {
            return None;
        }
        Some(Self {
            len: u32::from_le_bytes(raw[0..4].try_into().ok()?),
            opcode: u32::from_le_bytes(raw[4..8].try_into().ok()?),
            unique: u64::from_le_bytes(raw[8..16].try_into().ok()?),
            nodeid: u64::from_le_bytes(raw[16..24].try_into().ok()?),
            uid: u32::from_le_bytes(raw[24..28].try_into().ok()?),
            gid: u32::from_le_bytes(raw[28..32].try_into().ok()?),
            pid: u32::from_le_bytes(raw[32..36].try_into().ok()?),
            padding: u32::from_le_bytes(raw[36..40].try_into().ok()?),
        })
    }
}

/// 16-byte FUSE response header (`struct fuse_out_header`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FuseOutHeader {
    pub len: u32,
    pub error: i32,
    pub unique: u64,
}

const _: () = assert!(core::mem::size_of::<FuseOutHeader>() == 16);

impl FuseOutHeader {
    pub fn encode(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.len.to_le_bytes());
        out[4..8].copy_from_slice(&self.error.to_le_bytes());
        out[8..16].copy_from_slice(&self.unique.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < 16 {
            return None;
        }
        Some(Self {
            len: u32::from_le_bytes(raw[0..4].try_into().ok()?),
            error: i32::from_le_bytes(raw[4..8].try_into().ok()?),
            unique: u64::from_le_bytes(raw[8..16].try_into().ok()?),
        })
    }
}

/// VirtIO-FS session request multiplexer.
pub struct VirtioFsSession {
    pub config: VirtioFsConfig,
    next_unique: u64,
    in_flight: Vec<u64>,
    pub negotiated_major: u32,
    pub negotiated_minor: u32,
    pub negotiated_max_write: u32,
}

impl VirtioFsSession {
    pub const MAX_IN_FLIGHT: usize = 64;
    pub const DEFAULT_MAX_WRITE: u32 = 65_456; // 65536 - 40 (FuseInHeader) - 40 (fuse_write_in)

    pub fn new(config: VirtioFsConfig) -> Self {
        Self {
            config,
            next_unique: 1,
            in_flight: Vec::new(),
            negotiated_major: 0,
            negotiated_minor: 0,
            negotiated_max_write: Self::DEFAULT_MAX_WRITE,
        }
    }

    /// Build a FUSE request frame (`FuseInHeader || body`) and register its unique ID in-flight.
    pub fn build_request(
        &mut self,
        opcode: u32,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        body: &[u8],
    ) -> Result<(u64, Vec<u8>), ()> {
        if self.in_flight.len() >= Self::MAX_IN_FLIGHT {
            return Err(());
        }
        // Bound single FUSE request frames to 16 MiB and use fallible allocation
        // so large/pressured requests return an error instead of panicking on OOM.
        const MAX_FUSE_REQUEST_BYTES: u32 = 16 * 1024 * 1024;
        let total_len = 40u32
            .checked_add(u32::try_from(body.len()).map_err(|_| ())?)
            .ok_or(())?;
        if total_len > MAX_FUSE_REQUEST_BYTES {
            return Err(());
        }
        let mut frame = Vec::new();
        frame
            .try_reserve_exact(total_len as usize)
            .map_err(|_| ())?;
        self.in_flight.try_reserve(1).map_err(|_| ())?;
        let unique = self.next_unique;
        self.next_unique = self.next_unique.saturating_add(1);
        let hdr = FuseInHeader {
            len: total_len,
            opcode,
            unique,
            nodeid,
            uid,
            gid,
            pid,
            padding: 0,
        };
        frame.extend_from_slice(&hdr.encode());
        frame.extend_from_slice(body);
        self.in_flight.push(unique);
        Ok((unique, frame))
    }

    /// Allocate a wire ID without a reply waiter or heap allocation on Drop.
    pub fn detached_header(
        &mut self,
        opcode: u32,
        nodeid: u64,
        creds: (u32, u32, u32),
        len: u32,
    ) -> FuseInHeader {
        let unique = self.next_unique;
        self.next_unique = self.next_unique.saturating_add(1);
        let (uid, gid, pid) = creds;
        FuseInHeader {
            len,
            opcode,
            unique,
            nodeid,
            uid,
            gid,
            pid,
            padding: 0,
        }
    }

    /// Build a one-way `FUSE_FORGET` request (`FuseInHeader || fuse_forget_in`)
    /// without allocating an in-flight response slot (FUSE_FORGET has no reply).
    pub fn build_forget_request(
        &mut self,
        nodeid: u64,
        uid: u32,
        gid: u32,
        pid: u32,
        nlookup: u64,
    ) -> Result<Vec<u8>, ()> {
        let hdr = self.detached_header(FUSE_FORGET, nodeid, (uid, gid, pid), 48);
        let mut frame = Vec::new();
        frame.try_reserve_exact(48).map_err(|_| ())?;
        frame.extend_from_slice(&hdr.encode());
        frame.extend_from_slice(&nlookup.to_le_bytes());
        Ok(frame)
    }

    /// Release an in-flight request slot when transport submission or framing fails.
    pub fn cancel_request(&mut self, unique: u64) {
        if let Some(pos) = self.in_flight.iter().position(|&u| u == unique) {
            self.in_flight.remove(pos);
        }
    }

    /// Match and complete an incoming FUSE response frame, requiring its `unique`
    /// ID to match `expected_unique`. Always releases `expected_unique` from the
    /// in-flight table on terminal failure so slots never leak.
    pub fn complete_response_for<'a>(
        &mut self,
        expected_unique: u64,
        raw: &'a [u8],
    ) -> Result<(FuseOutHeader, &'a [u8]), ()> {
        let Some(hdr) = FuseOutHeader::decode(raw) else {
            self.cancel_request(expected_unique);
            return Err(());
        };
        if (hdr.len as usize) < 16
            || (hdr.len as usize) > raw.len()
            || hdr.unique != expected_unique
        {
            self.cancel_request(expected_unique);
            return Err(());
        }
        let pos = self
            .in_flight
            .iter()
            .position(|&u| u == expected_unique)
            .ok_or(())?;
        self.in_flight.remove(pos);
        Ok((hdr, &raw[16..hdr.len as usize]))
    }

    /// Match and complete an incoming FUSE response frame.
    pub fn complete_response<'a>(
        &mut self,
        raw: &'a [u8],
    ) -> Result<(FuseOutHeader, &'a [u8]), ()> {
        let hdr = FuseOutHeader::decode(raw).ok_or(())?;
        if (hdr.len as usize) < 16 || (hdr.len as usize) > raw.len() {
            return Err(());
        }
        let pos = self
            .in_flight
            .iter()
            .position(|&u| u == hdr.unique)
            .ok_or(())?;
        self.in_flight.remove(pos);
        Ok((hdr, &raw[16..hdr.len as usize]))
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }
}

// ============================================================================
// PCI Discovery & Global VirtIO-FS Device Registry
// ============================================================================

/// Discovered VirtIO-FS PCI device summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioFsDeviceInfo {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub tag: String,
    pub num_request_queues: u32,
}

/// Live VirtIO-FS hardware or host-bridge transport executing FUSE request frames.
pub trait VirtioFsTransport: Send + Sync {
    /// Mount tag advertised by this VirtIO-FS device (up to 36 UTF-8 bytes).
    fn tag(&self) -> &str;
    /// Number of configured FUSE request virtqueues.
    fn num_request_queues(&self) -> u32 {
        1
    }
    /// Submit one serialized FUSE request (`FuseInHeader || body`) and return the
    /// complete serialized FUSE response (`FuseOutHeader || body`).
    fn submit_fuse_request(&self, req_frame: &[u8]) -> Result<Vec<u8>, ()>;
    /// Drop does not consume a RELEASE response. PCI can retain the reply
    /// buffer until completion and let the closing task return immediately.
    fn submit_fuse_release(&self, req_frame: &[u8]) -> Result<(), ()> {
        self.submit_fuse_request(req_frame).map(|_| ())
    }
    /// Submit a one-way `FUSE_FORGET` frame (no reply expected, transmitted on the
    /// VirtIO-FS hiprio queue per VirtIO Spec §5.11.6).
    fn submit_fuse_forget(&self, _req_frame: &[u8]) -> Result<(), ()> {
        Ok(())
    }
    /// Release the per-lookup cleanup reservation when a `FUSE_LOOKUP` hit an
    /// already-cached inode that will emit a single aggregated `FUSE_FORGET`.
    fn release_duplicate_lookup(&self) {}
}

static VIRTIO_FS_DEVICES: Mutex<Vec<VirtioFsDeviceInfo>> = Mutex::new(Vec::new());
static VIRTIO_FS_TRANSPORTS: Mutex<Vec<Arc<dyn VirtioFsTransport>>> = Mutex::new(Vec::new());

/// Register a live VirtIO-FS transport keyed by its mount `tag()`.
pub fn register_virtio_fs_transport(transport: Arc<dyn VirtioFsTransport>) {
    let mut guard = VIRTIO_FS_TRANSPORTS.lock();
    guard.retain(|existing| existing.tag() != transport.tag());
    guard.push(transport);
}

/// Unregister a previously registered VirtIO-FS transport by `tag`.
pub fn unregister_virtio_fs_transport(tag: &str) {
    VIRTIO_FS_TRANSPORTS.lock().retain(|t| t.tag() != tag);
}

/// Resolve a live VirtIO-FS transport for `tag`, or `None` if no device backs that tag.
pub fn lookup_virtio_fs_transport(tag: &str) -> Option<Arc<dyn VirtioFsTransport>> {
    VIRTIO_FS_TRANSPORTS
        .lock()
        .iter()
        .find(|t| t.tag() == tag)
        .cloned()
}

static VIRTIO_FS_DRIVER_IDS: [crate::bus::DriverIdTable; 1] = [crate::bus::DriverIdTable {
    bus: crate::bus::BusType::Pci,
    vendor_id: VIRTIO_FS_PCI_VENDOR,
    product_id: VIRTIO_FS_PCI_DEVICE,
    class_code: 0,
}];

/// Probe PCI for VirtIO-FS (`0x1AF4:0x105A`) devices and register them in `GLOBAL_BUS_REGISTRY`.
pub fn init_virtio_fs_subsystem() -> usize {
    let found = crate::bus::pci_scan_matching(|d| {
        d.vendor_id == VIRTIO_FS_PCI_VENDOR && d.device_id == VIRTIO_FS_PCI_DEVICE
    });
    let mut bus = crate::bus::GLOBAL_BUS_REGISTRY.lock();
    bus.register_driver(crate::bus::DriverDescriptor {
        name: "virtiofs",
        id_table: &VIRTIO_FS_DRIVER_IDS,
    });
    let mut list = VIRTIO_FS_DEVICES.lock();
    list.clear();
    for (idx, dev) in found.iter().enumerate() {
        let tag = format!("virtiofs{}", idx);
        list.push(VirtioFsDeviceInfo {
            bus: dev.bus,
            device: dev.device,
            function: dev.function,
            tag,
            num_request_queues: 1,
        });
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
    list.len()
}

/// Snapshot discovered VirtIO-FS PCI devices.
pub fn virtio_fs_devices() -> Vec<VirtioFsDeviceInfo> {
    VIRTIO_FS_DEVICES.lock().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtio_fs_config_fuse_framing_and_multiplexer() {
        let mut cfg_raw = [0u8; 40];
        cfg_raw[0..8].copy_from_slice(b"hostroot");
        cfg_raw[36..40].copy_from_slice(&2u32.to_le_bytes());
        let cfg = VirtioFsConfig::decode(&cfg_raw).unwrap();
        assert_eq!(cfg.tag, "hostroot");
        assert_eq!(cfg.num_request_queues, 2);

        let mut sess = VirtioFsSession::new(cfg);
        let (uniq, req) = sess
            .build_request(FUSE_LOOKUP, 1, 0, 0, 42, b"etc\0")
            .unwrap();
        assert_eq!(sess.in_flight_count(), 1);
        let in_hdr = FuseInHeader::decode(&req).unwrap();
        assert_eq!(in_hdr.opcode, FUSE_LOOKUP);
        assert_eq!(in_hdr.unique, uniq);
        assert_eq!(in_hdr.len, 44);

        let out_hdr = FuseOutHeader {
            len: 20,
            error: 0,
            unique: uniq,
        };
        let mut resp = Vec::new();
        resp.extend_from_slice(&out_hdr.encode());
        resp.extend_from_slice(&[1, 2, 3, 4]);
        let (done_hdr, body) = sess.complete_response(&resp).unwrap();
        assert_eq!(done_hdr.unique, uniq);
        assert_eq!(body, &[1, 2, 3, 4]);
        assert_eq!(sess.in_flight_count(), 0);
    }
}
