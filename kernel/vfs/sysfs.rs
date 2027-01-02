//! Linux-compatible `sysfs` pseudo-filesystem (mounted at `/sys`).
//!
//! Dynamically exposes live kernel device, block, network, CPU, and kernel
//! metadata without mutable backing storage:
//! - `/sys/block/<dev>/{size,ro,dev,queue/{logical_block_size,physical_block_size,max_sectors_kb}}`
//! - `/sys/block/<dev>/<part>/{start,size,partition,ro,dev}`
//! - `/sys/class/net/<iface>/{ifindex,mtu,operstate,address,flags,type}` (scoped to caller's netns)
//! - `/sys/devices/system/cpu/{online,possible,present}`
//! - `/sys/fs/cgroup` (mountpoint directory for `cgroup2`)
//! - `/sys/kernel/{ostype,osrelease,version}`

use alloc::string::String;
use alloc::sync::Arc;
use core::any::Any;
use core::fmt::{self, Write as _};
use kernel_core::net_namespace;
use kernel_core::FileDescriptor;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedString, HeapCharge, HeapClass};

use crate::topology::MutationContext;
use crate::traits::{DacMeta, DirectoryParent, FileSystem, Inode, OpenStat, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, SetAttr, Stat, TimeSpec};

/// Linux `SYSFS_MAGIC` (`0x6265_6572`).
pub const SYSFS_MAGIC: u64 = 0x6265_6572;

/// Fixed static inode numbers for top-level directories.
const INO_ROOT: u64 = 1;
const INO_FS: u64 = 2;
const INO_FS_CGROUP: u64 = 3;
const INO_BLOCK: u64 = 4;
const INO_CLASS: u64 = 5;
const INO_CLASS_NET: u64 = 6;
const INO_DEVICES: u64 = 7;
const INO_DEVICES_SYSTEM: u64 = 8;
const INO_DEVICES_SYSTEM_CPU: u64 = 9;
const INO_KERNEL: u64 = 10;
const INO_FS_BPF: u64 = 11;
const INO_KERNEL_TRACING: u64 = 12;
const INO_BUS: u64 = 13;
const INO_POWER: u64 = 14;
const INO_DEVICES_SYSTEM_NODE: u64 = 15;
const INO_KERNEL_SECURITY: u64 = 16;
const INO_KERNEL_SECURITY_IMA: u64 = 17;
const INO_KERNEL_MM: u64 = 18;
const INO_KERNEL_MM_THP: u64 = 19;
const INO_KERNEL_MM_THP_KHUGEPAGED: u64 = 20;
const INO_CLASS_DRM: u64 = 21;
const INO_CLASS_GRAPHICS: u64 = 22;
const INO_CLASS_INPUT: u64 = 23;
const INO_DEVICES_PLATFORM: u64 = 24;
const INO_DEV: u64 = 25;
const INO_DEV_CHAR: u64 = 26;

/// Fixed-capacity stack formatter so sysfs attribute generation never triggers
/// infallible heap allocations.
struct StackBuf {
    data: [u8; 512],
    len: usize,
}

impl StackBuf {
    const fn new() -> Self {
        Self {
            data: [0u8; 512],
            len: 0,
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.data[..self.len]
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        let avail = self.data.len().saturating_sub(self.len);
        let copy_n = bytes.len().min(avail);
        self.data[self.len..self.len + copy_n].copy_from_slice(&bytes[..copy_n]);
        self.len += copy_n;
    }
}

impl fmt::Write for StackBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_bytes(s.as_bytes());
        Ok(())
    }
}

/// Deterministic 64-bit FNV-1a hash for dynamic sysfs inode numbers (`>= 1024`).
fn dynamic_ino(tag: u64, a: &str, b: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ tag;
    for &byte in a.as_bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &byte in b.as_bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (h & 0x7FFF_FFFF_FFFF_FFFF).max(1024)
}

fn try_copy_str(s: &str) -> Result<String, FsError> {
    let mut out = String::new();
    out.try_reserve_exact(s.len()).map_err(|_| FsError::NoMem)?;
    out.push_str(s);
    Ok(out)
}

/// Format a 64-bit CPU bitmask into Linux sysfs CPU list syntax (e.g. `"0\n"`, `"0-1\n"`, `"0,2-3\n"`).
fn format_cpu_mask(mask: u64, out: &mut StackBuf) {
    let eff = if mask == 0 { 1u64 } else { mask };
    let mut first = true;
    let mut bit = 0u32;
    while bit < 64 {
        if (eff & (1u64 << bit)) == 0 {
            bit += 1;
            continue;
        }
        let start = bit;
        while bit + 1 < 64 && (eff & (1u64 << (bit + 1))) != 0 {
            bit += 1;
        }
        let end = bit;
        if !first {
            let _ = out.write_char(',');
        }
        first = false;
        if start == end {
            let _ = write!(out, "{}", start);
        } else {
            let _ = write!(out, "{}-{}", start, end);
        }
        bit += 1;
    }
    let _ = out.write_char('\n');
}

/// Read-only `sysfs` filesystem instance.
pub struct SysFs {
    fs_id: u64,
    root: Arc<SysFsInode>,
    pinned_net_ns: Option<Arc<net_namespace::NetNamespace>>,
    _heap_charge: HeapCharge,
}

impl SysFs {
    fn try_new_inner(
        pinned_net_ns: Option<Arc<net_namespace::NetNamespace>>,
    ) -> Result<Arc<Self>, FsError> {
        let fs_id = crate::identity::allocate_fs_id()?;
        let root = alloc_sysfs_inode(fs_id, INO_ROOT, SysFsKind::Root)?;
        let fs_charge_bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let reservation =
            try_reserve_heap(HeapClass::Vfs, fs_charge_bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            fs_id,
            root,
            pinned_net_ns,
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)
    }

    /// Fallibly create a new `sysfs` instance resolving `/sys/class/net` per caller netns.
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        Self::try_new_inner(None)
    }

    /// Fallibly create a `sysfs` instance pinned to `net_ns` (matching Linux `mount("sysfs", ...)`).
    pub fn try_new_for_net_ns(
        net_ns: Arc<net_namespace::NetNamespace>,
    ) -> Result<Arc<Self>, FsError> {
        Self::try_new_inner(Some(net_ns))
    }

    /// Boot-time infallible wrapper (matches `DevFs::new` / `CgroupFs::new`).
    pub fn new() -> Arc<Self> {
        Self::try_new().expect("sysfs: boot initialization failed")
    }

    fn effective_net_ns(&self) -> Arc<net_namespace::NetNamespace> {
        self.pinned_net_ns
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(net_namespace::current_or_root_net_ns)
    }
}

#[derive(Clone)]
enum BlockAttr {
    Size,
    Ro,
    Dev,
    Start,
    Partition,
    LogicalBlockSize,
    PhysicalBlockSize,
    MaxSectorsKb,
    Scheduler,
    NrRequests,
}

mod block_dir {
    use super::{dir_entry, dynamic_ino, DirEntry, FileType, FsError};

    /// The fixed disk attributes keep their ordinal cookies. Dynamic entries
    /// resume at the next registry slot, so gaps and filtered partitions do
    /// not require replaying the prefix or looking up a copied name.
    pub(super) fn read(
        registry: &block::BlockDeviceRegistry,
        disk: Option<&str>,
        offset: usize,
    ) -> Result<Option<(usize, DirEntry)>, FsError> {
        let base = if let Some(disk) = disk {
            const FIXED: &[(&str, FileType, u64)] = &[
                ("dev", FileType::Regular, 2),
                ("queue", FileType::Directory, 3),
                ("ro", FileType::Regular, 2),
                ("size", FileType::Regular, 2),
            ];
            if let Some(&(name, ftype, tag)) = FIXED.get(offset) {
                return Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(tag, disk, name), ftype)?,
                )));
            }
            FIXED.len()
        } else {
            0
        };

        let mut slot = offset - base;
        while let Some((next, dev)) = registry.next_device_from(slot) {
            slot = next;
            if dev.parent_name() != disk {
                continue;
            }
            let name = dev.name();
            let ino = match disk {
                Some(disk) => dynamic_ino(4, disk, name),
                None => dynamic_ino(1, name, ""),
            };
            return Ok(Some((
                base + next,
                dir_entry(name, ino, FileType::Directory)?,
            )));
        }
        Ok(None)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use alloc::{string::String, sync::Arc};
        use block::{Bio, BlockDevice, BlockDeviceRegistry, BlockError};
        use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        struct Device {
            name: String,
            parent: Option<&'static str>,
            names: AtomicUsize,
            parents: AtomicUsize,
        }

        impl BlockDevice for Device {
            fn name(&self) -> &str {
                self.names
                    .fetch_update(Relaxed, Relaxed, |n| n.checked_add(1))
                    .expect("test probe count overflow");
                &self.name
            }

            fn parent_name(&self) -> Option<&str> {
                self.parents
                    .fetch_update(Relaxed, Relaxed, |n| n.checked_add(1))
                    .expect("test probe count overflow");
                self.parent
            }

            fn capacity_sectors(&self) -> u64 {
                1
            }

            fn submit_bio(&self, _bio: Bio) -> Result<(), BlockError> {
                Err(BlockError::NotSupported)
            }
        }

        fn test_device(name: &str, parent: Option<&'static str>) -> Arc<Device> {
            Arc::new(Device {
                name: name.into(),
                parent,
                names: AtomicUsize::new(0),
                parents: AtomicUsize::new(0),
            })
        }

        #[test]
        fn sparse_slots_keep_registry_order_and_filter_partitions_by_parent() {
            let registry = BlockDeviceRegistry::new();
            for (name, parent) in [
                ("zd", None),
                ("gap", None),
                ("zd2", Some("zd")),
                ("ad", None),
                ("ad1", Some("ad")),
                ("zd1", Some("zd")),
            ] {
                registry.register(test_device(name, parent)).unwrap();
            }
            registry.unregister("gap").unwrap();
            assert_eq!(
                registry.register(test_device("zd", Some("ad"))),
                Err(BlockError::Invalid)
            );
            for (disk, expected) in [
                (None, &["zd", "ad"][..]),
                (
                    Some("zd"),
                    &["dev", "queue", "ro", "size", "zd2", "zd1"][..],
                ),
                (Some("ad"), &["dev", "queue", "ro", "size", "ad1"][..]),
            ] {
                let mut offset = 0;
                for &name in expected {
                    let (next, entry) = read(&registry, disk, offset).unwrap().unwrap();
                    assert!(next > offset);
                    let (kind, ino) = match (disk, name) {
                        (None, _) => (FileType::Directory, dynamic_ino(1, name, "")),
                        (Some(d), "dev" | "ro" | "size") => {
                            (FileType::Regular, dynamic_ino(2, d, name))
                        }
                        (Some(d), "queue") => (FileType::Directory, dynamic_ino(3, d, name)),
                        (Some(d), _) => (FileType::Directory, dynamic_ino(4, d, name)),
                    };
                    assert_eq!(
                        (entry.name.as_str(), entry.file_type, entry.ino),
                        (name, kind, ino)
                    );
                    offset = next;
                }
                for end in [offset, offset, usize::MAX] {
                    assert!(read(&registry, disk, end).unwrap().is_none());
                }
            }
        }

        #[test]
        fn short_buffer_retry_survives_removal_of_an_earlier_disk() {
            let registry = BlockDeviceRegistry::new();
            registry.register(test_device("z", None)).unwrap();
            registry.register(test_device("z1", Some("z"))).unwrap();
            registry.register(test_device("long_name", None)).unwrap();

            // Model the VFS lookahead: only commit the cookie of a fitting record.
            let mut offset = 0;
            let mut remaining = 48;
            while let Some((next, entry)) = read(&registry, None, offset).unwrap() {
                let len = (kernel_core::syscall::LINUX_DIRENT64_NAME_OFFSET + entry.name.len() + 1)
                    .next_multiple_of(8);
                if len > remaining {
                    assert_eq!(entry.name, "long_name");
                    break;
                }
                remaining -= len;
                offset = next;
            }
            assert_eq!(remaining, 24);
            registry.unregister("z").unwrap();
            let (next, entry) = read(&registry, None, offset).unwrap().unwrap();
            assert_eq!(entry.name, "long_name");
            assert!(read(&registry, None, next).unwrap().is_none());
        }

        #[test]
        fn whole_disk_walk_through_eof_reads_each_name_and_parent_once() {
            for count in [0, 1, 16, 64, block::MAX_BLOCK_DEVICES] {
                let registry = BlockDeviceRegistry::new();
                let devices: alloc::vec::Vec<_> = (0..count)
                    .map(|i| test_device(&alloc::format!("d{i}"), None))
                    .collect();
                for dev in &devices {
                    registry.register(dev.clone()).unwrap();
                }
                for dev in &devices {
                    dev.names.store(0, Relaxed);
                    dev.parents.store(0, Relaxed);
                }
                let mut offset = 0;
                for dev in &devices {
                    let (next, entry) = read(&registry, None, offset).unwrap().unwrap();
                    assert_eq!(entry.name, dev.name);
                    offset = next;
                }
                assert!(read(&registry, None, offset).unwrap().is_none());
                for dev in &devices {
                    assert_eq!(dev.parents.load(Relaxed), 1);
                    assert_eq!(dev.names.load(Relaxed), 1);
                }
            }
        }

        #[cfg(feature = "host_harness")]
        #[test]
        fn only_the_returned_name_allocates_and_failure_is_retryable() {
            use crate::allocation_probe;
            let registry = BlockDeviceRegistry::new();
            registry.register(test_device("d1", Some("d"))).unwrap();
            registry.register(test_device("d", None)).unwrap();
            allocation_probe::fail_allocations_from(0);
            let result = read(&registry, None, 0);
            let failed = allocation_probe::finish_failure();
            assert!(failed && matches!(result, Err(FsError::NoMem)));

            allocation_probe::begin_counting();
            let (next, entry) = read(&registry, None, 0).unwrap().unwrap();
            let eof = read(&registry, None, next).unwrap();
            assert_eq!(allocation_probe::end_counting(), 1);
            assert_eq!(entry.name, "d");
            assert!(eof.is_none());
        }
    }
}

#[derive(Clone)]
enum NetAttr {
    Ifindex,
    Mtu,
    Operstate,
    Address,
    Flags,
    Type,
}

/// A readable description and each internal scan get an independent view.
/// Only path inodes have no persistent parent. Their direct, offset-only
/// callers use offset zero to start a new scan.
#[derive(Default)]
struct NetDirListing {
    persistent: Option<Arc<dyn Inode>>,
    state: spin::Mutex<NetDirState>,
}

#[derive(Default)]
struct NetDirState {
    generation: u64,
    snapshot: Option<(
        cap::NamespaceId,
        mm::AdmittedVec<net_namespace::SysfsNetIfaceName>,
    )>,
}

impl NetDirListing {
    fn reset(&self) {
        let old = {
            let mut state = self.state.lock();
            state.generation = state.generation.wrapping_add(1);
            state.snapshot.take()
        };
        drop(old);
    }

    fn name_at(
        &self,
        ns: &net_namespace::NetNamespace,
        offset: usize,
    ) -> Result<Option<net_namespace::SysfsNetIfaceName>, FsError> {
        // Unpinned mounts resolve the caller on every read, including after
        // setns or fd transfer. Netns IDs are monotonic and never recycled.
        let generation = {
            let state = self.state.lock();
            if let Some((id, names)) = &state.snapshot {
                if *id == ns.id() {
                    return Ok(names.get(offset).copied());
                }
            }
            state.generation
        };

        // Registry walks, heap admission, and retiring the previous backing
        // must all happen outside the cache lock.
        let names = net_namespace::list_netns_sysfs_names(ns).map_err(|_| FsError::NoMem)?;
        let name = names.get(offset).copied();
        let mut state = self.state.lock();
        if let Some((id, current)) = &state.snapshot {
            if *id == ns.id() {
                return Ok(current.get(offset).copied());
            }
        }
        if state.generation == generation {
            let old = state.snapshot.replace((ns.id(), names));
            drop(state);
            drop(old);
        }
        Ok(name)
    }
}

#[derive(Clone)]
enum CpuAttr {
    Online,
    Possible,
    Present,
}

#[derive(Clone)]
enum KernelAttr {
    OsType,
    OsRelease,
    Version,
    AuditSink,
    AuditSinkLog,
    CetStatus,
}

#[derive(Clone, Copy)]
enum PowerAttr {
    State,
}

#[derive(Clone, Copy)]
enum CpuSubAttr {
    Online,
    ScalingGovernor,
    ScalingAvailableGovernors,
    ScalingCurFreq,
}

#[derive(Clone, Copy)]
enum NodeAttr {
    Online,
    Possible,
    CpuList(u16),
    Distance(u16),
    MemInfo(u16),
    NumaStat(u16),
}

#[derive(Clone, Copy)]
enum ImaAttr {
    Policy,
    Reference,
    RuntimeMeasurementsCount,
    Violations,
    AsciiRuntimeMeasurements,
}

#[derive(Clone, Copy)]
enum ThpAttr {
    Enabled,
    Defrag,
}

#[derive(Clone, Copy)]
enum KhugepagedAttr {
    PagesCollapsed,
    FullScans,
    ScanSleepMillisecs,
    AllocSleepMillisecs,
    PagesToScan,
    MaxPtesNone,
}

#[derive(Clone, Copy)]
enum PlatformDirKind {
    Root,
    SimpleFb,
    SimpleFbGraphics,
    SimpleFbFb0,
    SimpleFbDrm,
    SimpleFbCard0,
    SimpleFbRenderD128,
    I8042,
    Serio0,
    Serio0Input,
    Input0,
    Event0,
    Serio1,
    Serio1Input,
    Input1,
    Event1,
}

impl PlatformDirKind {
    fn ino(self) -> u64 {
        match self {
            Self::Root => INO_DEVICES_PLATFORM,
            Self::SimpleFb => dynamic_ino(24, "platform", "simple-framebuffer.0"),
            Self::SimpleFbGraphics => dynamic_ino(24, "simple-framebuffer.0", "graphics"),
            Self::SimpleFbFb0 => dynamic_ino(24, "graphics", "fb0"),
            Self::SimpleFbDrm => dynamic_ino(24, "simple-framebuffer.0", "drm"),
            Self::SimpleFbCard0 => dynamic_ino(24, "drm", "card0"),
            Self::SimpleFbRenderD128 => dynamic_ino(24, "drm", "renderD128"),
            Self::I8042 => dynamic_ino(24, "platform", "i8042"),
            Self::Serio0 => dynamic_ino(24, "i8042", "serio0"),
            Self::Serio0Input => dynamic_ino(24, "serio0", "input"),
            Self::Input0 => dynamic_ino(24, "serio0_input", "input0"),
            Self::Event0 => dynamic_ino(24, "input0", "event0"),
            Self::Serio1 => dynamic_ino(24, "i8042", "serio1"),
            Self::Serio1Input => dynamic_ino(24, "serio1", "input"),
            Self::Input1 => dynamic_ino(24, "serio1_input", "input1"),
            Self::Event1 => dynamic_ino(24, "input1", "event1"),
        }
    }
}

#[derive(Clone, Copy)]
enum PlatformAttr {
    FbDev,
    FbName,
    FbUevent,
    FbBitsPerPixel,
    FbStride,
    FbVirtualSize,
    DrmDev,
    DrmUevent,
    DrmRenderDev,
    DrmRenderUevent,
    SimpleFbUevent,
    Input0Name,
    Event0Dev,
    Event0Uevent,
    Input1Name,
    Event1Dev,
    Event1Uevent,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BusDeviceAttr {
    Vendor,
    Device,
    Class,
    Config,
    Resource,
    SubsystemVendor,
    SubsystemDevice,
    Irq,
    Uevent,
}

impl BusDeviceAttr {
    const ALL: &'static [(&'static str, Self)] = &[
        ("class", Self::Class),
        ("config", Self::Config),
        ("device", Self::Device),
        ("irq", Self::Irq),
        ("resource", Self::Resource),
        ("subsystem_device", Self::SubsystemDevice),
        ("subsystem_vendor", Self::SubsystemVendor),
        ("uevent", Self::Uevent),
        ("vendor", Self::Vendor),
    ];

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .find_map(|&(n, attr)| (n == name).then_some(attr))
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Vendor => "vendor",
            Self::Device => "device",
            Self::Class => "class",
            Self::Config => "config",
            Self::Resource => "resource",
            Self::SubsystemVendor => "subsystem_vendor",
            Self::SubsystemDevice => "subsystem_device",
            Self::Irq => "irq",
            Self::Uevent => "uevent",
        }
    }
}

fn parse_hex_range(s: &str, min_len: usize, max_len: usize, max_val: u32) -> bool {
    if s.len() < min_len || s.len() > max_len || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    u32::from_str_radix(s, 16).is_ok_and(|v| v <= max_val)
}

fn is_valid_pci_bdf_short(s: &str) -> bool {
    let Some((bus, dev_fn)) = s.split_once(':') else {
        return false;
    };
    let Some((dev, func)) = dev_fn.split_once('.') else {
        return false;
    };
    parse_hex_range(bus, 2, 2, 0xff)
        && parse_hex_range(dev, 2, 2, 0x1f)
        && parse_hex_range(func, 1, 1, 0x7)
}

fn is_valid_pci_bdf_full(s: &str) -> bool {
    let Some((dom, rest)) = s.split_once(':') else {
        return false;
    };
    parse_hex_range(dom, 4, 4, 0xffff) && is_valid_pci_bdf_short(rest)
}

const BUS_NAME_MAX: usize = 64;

/// Sanitize a registered bus device's `devpath` into a Linux-compatible
/// single-component sysfs directory name under `/sys/bus/<bus>/devices/`.
///
/// For `BusType::Pci`, `libpci`'s `sysfs_scan()` requires `DDDD:BB:DD.F`
/// (four-part domain:bus:dev.fn) and aborts on shorter `BB:DD.F` or non-hex
/// names; validate strict hex BDF syntax and normalize `BB:DD.F` by prepending
/// domain `0000:`.
fn format_bus_device_name(dev: &drivers::bus::DeviceDescriptor, sb: &mut StackBuf) {
    #[cfg(test)]
    bus_tests::record_format();
    let raw = dev.devpath.rsplit('/').next().unwrap_or("");
    let valid = !raw.is_empty()
        && raw != "."
        && raw != ".."
        && !raw.contains('\0')
        && raw.len() <= BUS_NAME_MAX;
    if dev.bus == drivers::bus::BusType::Pci {
        if valid && is_valid_pci_bdf_full(raw) {
            let _ = sb.write_str(raw);
            return;
        }
        if valid && is_valid_pci_bdf_short(raw) {
            let _ = write!(sb, "0000:{}", raw);
            return;
        }
        // Fallback synthetic DDDD:BB:DD.F derived from dev_id so libpci can parse it.
        let bus = (dev.dev_id >> 8) & 0xff;
        let slot = (dev.dev_id >> 3) & 0x1f;
        let func = dev.dev_id & 0x7;
        let _ = write!(sb, "0000:{:02x}:{:02x}.{}", bus, slot, func);
        return;
    }
    if valid {
        let _ = sb.write_str(raw);
    } else {
        let _ = write!(sb, "dev{}", dev.dev_id);
    }
}

// Formatted names exclude NUL and fit in BUS_NAME_MAX bytes, including
// normalized and synthetic PCI addresses. Zero padding preserves equality.
type BusName = [u8; BUS_NAME_MAX];

struct BusNameIndex {
    generation: u64,
    names: mm::AdmittedVec<(BusName, usize)>,
}

struct BusDeviceDirectory {
    bus: drivers::bus::BusType,
    index: spin::Mutex<Option<BusNameIndex>>,
}

impl BusDeviceDirectory {
    fn new(bus: drivers::bus::BusType) -> Self {
        Self {
            bus,
            index: spin::Mutex::new(None),
        }
    }

    /// Cookies are still ordinals in first-registration order. A failed
    /// copyout or a short getdents buffer can retry the same ordinal.
    fn name_at(&self, offset: usize) -> Result<Option<BusName>, FsError> {
        let mut names = mm::AdmittedVec::new(HeapClass::Vfs);
        let generation = loop {
            let registry = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
            let generation = registry.device_generation();
            let mut index = self.index.lock();
            if let Some(cached) = index.as_ref() {
                if Some(cached.generation) == generation {
                    return Ok(cached.names.get(offset).map(|entry| entry.0));
                }
                // Release stale capacity before admitting a replacement, even
                // if this bus is now empty. Neither lock covers deallocation.
                let retired = index.take();
                drop(index);
                drop(registry);
                drop(retired);
                continue;
            }
            drop(index);

            let devices = registry.devices().iter().filter(|dev| dev.bus == self.bus);
            let count = devices.clone().count();
            if offset >= count {
                return Ok(None);
            }
            if count > names.capacity() {
                // Never allocate under the registry lock. Recheck both the
                // generation and required capacity after any hotplug.
                drop(registry);
                names.try_reserve_exact(count).map_err(|_| FsError::NoMem)?;
                continue;
            }
            for (position, dev) in devices.enumerate() {
                let mut formatted = StackBuf::new();
                format_bus_device_name(dev, &mut formatted);
                let mut name = [0; BUS_NAME_MAX];
                name.get_mut(..formatted.len)
                    .ok_or(FsError::Invalid)?
                    .copy_from_slice(formatted.as_slice());
                names
                    .push_reserved((name, position))
                    .map_err(|_| FsError::NoMem)?;
            }
            break generation;
        };

        // Sort outside both locks. The position tie-break selects the same
        // first matching device as lookup, then restores registration order.
        names.sort_unstable();
        let mut previous = None;
        names.retain(|&(name, _)| previous.replace(name) != Some(name));
        names.sort_unstable_by_key(|entry| entry.1);
        let result = names.get(offset).map(|entry| entry.0);
        if let Some(generation) = generation {
            let mut index = self.index.lock();
            if index.as_ref().is_none_or(|old| old.generation < generation) {
                let retired = index.replace(BusNameIndex { generation, names });
                drop(index);
                drop(retired);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod bus_tests {
    extern crate std;

    use super::*;
    use drivers::bus::{BusType, GLOBAL_BUS_REGISTRY};

    std::thread_local! {
        static FORMATS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    pub(super) fn record_format() {
        FORMATS.set(FORMATS.get().checked_add(1).expect("format count"));
    }

    fn devices(fs: &SysFs, bus: &str) -> Arc<dyn Inode> {
        let buses = fs.lookup(&fs.root_inode(), "bus").unwrap();
        let parent = fs.lookup(&buses, bus).unwrap();
        fs.lookup(&parent, "devices").unwrap()
    }

    fn assert_device(fs: &SysFs, dir: &Arc<dyn Inode>, offset: usize, name: &str, id: u32) {
        let (next, entry) = dir.readdir(offset).unwrap().unwrap();
        assert_eq!(next, offset.checked_add(1).unwrap());
        assert_eq!(entry.name, name);
        assert_eq!(entry.file_type, FileType::Directory);
        let inode = fs.lookup(dir, name).unwrap();
        assert_eq!(inode.ino(), entry.ino);
        let node = inode.as_any().downcast_ref::<SysFsInode>().unwrap();
        assert!(matches!(node.kind, SysFsKind::BusDeviceDir { dev_id, .. } if dev_id == id));
    }

    #[test]
    fn bus_names_match_lookup_across_collisions_and_hotplug() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().unwrap();
        let pci = devices(&fs, "pci");
        let usb = devices(&fs, "usb");
        assert!(pci.readdir(0).unwrap().is_none());
        let (other, first, second, duplicate) = {
            let mut reg = GLOBAL_BUS_REGISTRY.lock();
            (
                reg.register_device(BusType::Usb, 1, 1, 0, "/usb/0000:00:05.0"),
                reg.register_device(BusType::Pci, 2, 1, 0, "/pci/00:05.0"),
                reg.register_device(BusType::Pci, 3, 1, 0, "/pci/00:01.0"),
                reg.register_device(BusType::Pci, 4, 1, 0, "/pci/0000:00:05.0"),
            )
        };
        assert_device(&fs, &pci, 0, "0000:00:05.0", first);
        assert_device(&fs, &pci, 1, "0000:00:01.0", second);
        assert!(pci.readdir(2).unwrap().is_none());
        assert_device(&fs, &usb, 0, "0000:00:05.0", other);
        assert!(usb.readdir(1).unwrap().is_none());

        // A same-size replacement must invalidate the index. Removing the
        // winner promotes the later namesake at its own registration position.
        let added = {
            let mut reg = GLOBAL_BUS_REGISTRY.lock();
            assert!(reg.unregister_device(first));
            reg.register_device(BusType::Pci, 5, 1, 0, "/pci/00:03.0")
        };
        assert_device(&fs, &pci, 0, "0000:00:01.0", second);
        assert_device(&fs, &pci, 1, "0000:00:05.0", duplicate);
        assert_device(&fs, &pci, 2, "0000:00:03.0", added);
        assert!(pci.readdir(3).unwrap().is_none());
        for id in [other, second, duplicate, added] {
            assert!(GLOBAL_BUS_REGISTRY.lock().unregister_device(id));
        }
        assert!(pci.readdir(0).unwrap().is_none());
    }

    #[test]
    fn bus_scan_formats_once_per_device_including_retries_and_eof() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().unwrap();
        let dir = devices(&fs, "i2c");
        let mut ids = [0; 32];
        for (i, id) in ids.iter_mut().enumerate() {
            let name = alloc::format!("chip-{i}");
            *id = GLOBAL_BUS_REGISTRY
                .lock()
                .register_device(BusType::I2c, 0, 0, 0, &name);
        }

        FORMATS.set(0);
        let mut offset = 0;
        for i in 0..ids.len() {
            let (next, entry) = dir.readdir(offset).unwrap().unwrap();
            assert_eq!(entry.name, alloc::format!("chip-{i}"));
            // A short getdents buffer leaves this cookie uncommitted.
            let (retry, same) = dir.readdir(offset).unwrap().unwrap();
            assert_eq!((retry, same.name), (next, entry.name));
            offset = next;
        }
        assert!(dir.readdir(offset).unwrap().is_none());
        assert!(dir.readdir(usize::MAX).unwrap().is_none());
        assert_eq!(FORMATS.get(), ids.len());
        for id in ids {
            assert!(GLOBAL_BUS_REGISTRY.lock().unregister_device(id));
        }
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn bus_index_and_entry_allocation_failures_leave_cookie_retryable() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().unwrap();
        let dir = devices(&fs, "virtio");
        let id = GLOBAL_BUS_REGISTRY
            .lock()
            .register_device(BusType::Virtio, 1, 1, 0, "virtio0");
        // Fail the index build, then the returned name on a warm cache.
        for _ in 0..2 {
            crate::allocation_probe::fail_allocations_from(0);
            let result = dir.readdir(0);
            assert!(crate::allocation_probe::finish_failure());
            assert!(matches!(result, Err(FsError::NoMem)));
            assert_device(&fs, &dir, 0, "virtio0", id);
        }
        assert!(GLOBAL_BUS_REGISTRY.lock().unregister_device(id));
    }
}

enum SysFsKind {
    Root,
    FsDir,
    FsCgroupDir,
    FsBpfDir,
    BusDir,
    BusTypeDir(drivers::bus::BusType),
    BusDevicesDir(BusDeviceDirectory),
    BusDeviceDir {
        bus: drivers::bus::BusType,
        dev_id: u32,
    },
    BusDeviceAttrFile {
        bus: drivers::bus::BusType,
        dev_id: u32,
        attr: BusDeviceAttr,
    },
    PowerDir,
    PowerAttrFile(PowerAttr),
    BlockDir,
    BlockDiskDir {
        disk: AdmittedString,
    },
    BlockQueueDir {
        disk: AdmittedString,
    },
    BlockPartDir {
        disk: AdmittedString,
        part: AdmittedString,
    },
    BlockAttrFile {
        dev_name: AdmittedString,
        attr: BlockAttr,
    },
    ClassDir,
    ClassDrmDir,
    ClassGraphicsDir,
    ClassInputDir,
    DevDir,
    DevCharDir,
    ClassNetDir {
        pinned_net_ns: Option<Arc<net_namespace::NetNamespace>>,
        listing: NetDirListing,
    },
    NetIfaceDir {
        iface: AdmittedString,
        net_ns: Arc<net_namespace::NetNamespace>,
    },
    NetAttrFile {
        iface: AdmittedString,
        net_ns: Arc<net_namespace::NetNamespace>,
        attr: NetAttr,
    },
    Symlink(&'static str),
    DevicesDir,
    PlatformDir(PlatformDirKind),
    PlatformAttrFile(PlatformAttr),
    DevicesSystemDir,
    DevicesSystemCpuDir,
    CpuUnitDir(usize),
    CpuFreqDir(usize),
    CpuAttrFile(CpuAttr),
    CpuSubAttrFile {
        cpu_id: usize,
        attr: CpuSubAttr,
    },
    DevicesSystemNodeDir,
    NodeUnitDir(u16),
    NodeAttrFile(NodeAttr),
    KernelDir,
    KernelMmDir,
    KernelMmThpDir,
    KernelMmThpKhugepagedDir,
    ThpAttrFile(ThpAttr),
    KhugepagedAttrFile(KhugepagedAttr),
    KernelTracingDir,
    KernelSecurityDir,
    KernelSecurityImaDir,
    ImaAttrFile(ImaAttr),
    KernelAttrFile(KernelAttr),
}

struct SysFsInode {
    fs_id: u64,
    ino: u64,
    kind: SysFsKind,
    _heap_charge: HeapCharge,
}

fn alloc_sysfs_inode(fs_id: u64, ino: u64, kind: SysFsKind) -> Result<Arc<SysFsInode>, FsError> {
    let charge_bytes = arc_charge_bytes::<SysFsInode>().map_err(|_| FsError::NoMem)?;
    let reservation = try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
    let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
    Arc::try_new(SysFsInode {
        fs_id,
        ino,
        kind,
        _heap_charge: charge,
    })
    .map_err(|_| FsError::NoMem)
}

impl SysFsInode {
    #[inline]
    fn is_symlink_kind(&self) -> bool {
        matches!(self.kind, SysFsKind::Symlink(_))
    }

    #[inline]
    fn is_dir_kind(&self) -> bool {
        !matches!(
            self.kind,
            SysFsKind::BlockAttrFile { .. }
                | SysFsKind::NetAttrFile { .. }
                | SysFsKind::Symlink(_)
                | SysFsKind::PlatformAttrFile(_)
                | SysFsKind::CpuAttrFile(_)
                | SysFsKind::CpuSubAttrFile { .. }
                | SysFsKind::KernelAttrFile(_)
                | SysFsKind::BusDeviceAttrFile { .. }
                | SysFsKind::PowerAttrFile(_)
                | SysFsKind::NodeAttrFile(_)
                | SysFsKind::ImaAttrFile(_)
                | SysFsKind::ThpAttrFile(_)
                | SysFsKind::KhugepagedAttrFile(_)
        )
    }

    #[inline]
    fn is_writable_attr(&self) -> bool {
        matches!(
            self.kind,
            SysFsKind::BlockAttrFile {
                attr: BlockAttr::Scheduler,
                ..
            } | SysFsKind::PowerAttrFile(PowerAttr::State)
                | SysFsKind::CpuSubAttrFile {
                    attr: CpuSubAttr::Online | CpuSubAttr::ScalingGovernor,
                    ..
                }
                | SysFsKind::ImaAttrFile(ImaAttr::Policy | ImaAttr::Reference)
                | SysFsKind::ThpAttrFile(ThpAttr::Enabled | ThpAttr::Defrag)
                | SysFsKind::KhugepagedAttrFile(
                    KhugepagedAttr::ScanSleepMillisecs
                        | KhugepagedAttr::AllocSleepMillisecs
                        | KhugepagedAttr::PagesToScan
                        | KhugepagedAttr::MaxPtesNone
                )
        )
    }

    #[inline]
    fn attr_file_perm(&self) -> u16 {
        if matches!(
            self.kind,
            SysFsKind::KernelAttrFile(KernelAttr::AuditSink | KernelAttr::AuditSinkLog)
        ) {
            0o400
        } else if self.is_writable_attr() {
            0o644
        } else {
            0o444
        }
    }

    fn render_file(&self, out: &mut StackBuf) -> Result<(), FsError> {
        match &self.kind {
            SysFsKind::BlockAttrFile { dev_name, attr } => {
                let dev = block::get_device(dev_name.as_str()).ok_or(FsError::NotFound)?;
                let sector_size = dev.sector_size() as u64;
                let sectors_512 = dev.capacity_sectors().saturating_mul(sector_size) / 512;
                match attr {
                    BlockAttr::Size => {
                        let _ = writeln!(out, "{}", sectors_512);
                    }
                    BlockAttr::Ro => {
                        let _ = writeln!(out, "{}", u8::from(dev.is_read_only()));
                    }
                    BlockAttr::Dev => {
                        let minor = dev
                            .dev_minor_override()
                            .or_else(|| block::get_device_minor(dev_name.as_str()))
                            .ok_or(FsError::NotFound)?;
                        let _ = writeln!(out, "{}:{}", dev.dev_major(), minor);
                    }
                    BlockAttr::Start => {
                        let start_lba = dev.partition_start_lba().ok_or(FsError::NotFound)?;
                        let start_512 = start_lba.saturating_mul(sector_size) / 512;
                        let _ = writeln!(out, "{}", start_512);
                    }
                    BlockAttr::Partition => {
                        let num = dev.partition_number().ok_or(FsError::NotFound)?;
                        let _ = writeln!(out, "{}", num);
                    }
                    BlockAttr::LogicalBlockSize => {
                        let _ = writeln!(out, "{}", dev.sector_size());
                    }
                    BlockAttr::PhysicalBlockSize => {
                        let _ = writeln!(out, "{}", dev.physical_block_size());
                    }
                    BlockAttr::MaxSectorsKb => {
                        let kb =
                            (dev.max_sectors_per_bio() as u64).saturating_mul(sector_size) / 1024;
                        let _ = writeln!(out, "{}", kb);
                    }
                    BlockAttr::Scheduler => {
                        let _ = write!(
                            out,
                            "{}",
                            block::get_device_scheduler_sysfs(dev_name.as_str())
                        );
                    }
                    BlockAttr::NrRequests => {
                        let _ =
                            writeln!(out, "{}", block::get_device_nr_requests(dev_name.as_str()));
                    }
                }
                Ok(())
            }
            SysFsKind::NetAttrFile {
                iface,
                net_ns,
                attr,
            } => {
                let snap = net_namespace::lookup_netns_sysfs_iface(net_ns, iface.as_str())
                    .map_err(|_| FsError::NoMem)?
                    .ok_or(FsError::NotFound)?;
                match attr {
                    NetAttr::Ifindex => {
                        let _ = writeln!(out, "{}", snap.ifindex);
                    }
                    NetAttr::Mtu => {
                        let _ = writeln!(out, "{}", snap.mtu);
                    }
                    NetAttr::Operstate => {
                        let _ = writeln!(out, "{}", if snap.up { "up" } else { "down" });
                    }
                    NetAttr::Address => {
                        let m = snap.mac;
                        let _ = writeln!(
                            out,
                            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                            m[0], m[1], m[2], m[3], m[4], m[5]
                        );
                    }
                    NetAttr::Flags => {
                        let _ = writeln!(out, "0x{:x}", snap.flags);
                    }
                    NetAttr::Type => {
                        let _ = writeln!(out, "{}", snap.arphrd);
                    }
                }
                Ok(())
            }
            SysFsKind::CpuAttrFile(attr) => {
                match attr {
                    CpuAttr::Online => {
                        format_cpu_mask(sysfs_online_cpu_mask(), out);
                    }
                    CpuAttr::Present => {
                        format_cpu_mask(kernel_core::present_cpu_mask(), out);
                    }
                    CpuAttr::Possible => {
                        let max_cpus = kernel_core::MAX_CPUS.min(64);
                        let mask = if max_cpus == 64 {
                            u64::MAX
                        } else {
                            (1u64 << max_cpus) - 1
                        };
                        format_cpu_mask(mask, out);
                    }
                }
                Ok(())
            }
            SysFsKind::KernelAttrFile(attr) => {
                match attr {
                    KernelAttr::OsType => {
                        let _ = writeln!(out, "Linux");
                    }
                    KernelAttr::OsRelease => {
                        let _ = writeln!(out, "6.12.0-nilix");
                    }
                    KernelAttr::Version => {
                        let _ = writeln!(out, "#1 SMP PREEMPT_DYNAMIC Nilix 1.6.0");
                    }
                    KernelAttr::AuditSink => {
                        if !caller_can_read_audit_sink() {
                            return Err(FsError::PermDenied);
                        }
                        if let Some(st) = kernel_core::durable_audit_sink_stats() {
                            let _ = writeln!(
                                out,
                                "enabled=1 exported={} bytes={} rotations={} dropped={} gaps={} skipped={}",
                                st.records_exported,
                                st.bytes_written,
                                st.rotations,
                                st.dropped_backpressure,
                                st.gap_records,
                                st.skipped_events
                            );
                        } else {
                            let _ = writeln!(out, "enabled=0");
                        }
                    }
                    KernelAttr::AuditSinkLog => {
                        // Streamed directly by `read_at` to avoid truncating
                        // binary 256-byte frames into a fixed StackBuf.
                        if !caller_can_read_audit_sink_log() {
                            return Err(FsError::PermDenied);
                        }
                    }
                    KernelAttr::CetStatus => {
                        let retpoline = u8::from(security::spectre::is_retpoline_compiled());
                        if let Some(hooks) = kernel_core::platform_sysfs_hooks() {
                            let (ss, ibt, cr4) = (hooks.cet_summary)();
                            let _ = writeln!(
                                out,
                                "shadow_stack={} ibt={} cr4_cet={} retpoline={}",
                                u8::from(ss),
                                u8::from(ibt),
                                u8::from(cr4),
                                retpoline
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "shadow_stack=0 ibt=0 cr4_cet=0 retpoline={}",
                                retpoline
                            );
                        }
                    }
                }
                Ok(())
            }
            SysFsKind::BusDeviceAttrFile { bus, dev_id, attr } => {
                let reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
                let Some(dev) = reg
                    .devices()
                    .iter()
                    .find(|d| d.bus == *bus && d.dev_id == *dev_id)
                else {
                    return Err(FsError::NotFound);
                };
                match attr {
                    BusDeviceAttr::Vendor => {
                        let _ = writeln!(out, "0x{:04x}", dev.vendor_id);
                    }
                    BusDeviceAttr::Device => {
                        let _ = writeln!(out, "0x{:04x}", dev.product_id);
                    }
                    BusDeviceAttr::Class => {
                        let _ = writeln!(out, "0x{:06x}", dev.class_code);
                    }
                    BusDeviceAttr::Config => {
                        // 64-byte little-endian PCI Type 0 configuration header
                        // (vendor/device at 0..4, class/prog-if at 9..12, subsys at 0x2c..0x30).
                        let mut hdr = [0u8; 64];
                        hdr[0..2].copy_from_slice(&dev.vendor_id.to_le_bytes());
                        hdr[2..4].copy_from_slice(&dev.product_id.to_le_bytes());
                        hdr[9] = (dev.class_code & 0xff) as u8;
                        hdr[10] = ((dev.class_code >> 8) & 0xff) as u8;
                        hdr[11] = ((dev.class_code >> 16) & 0xff) as u8;
                        hdr[0x2c..0x2e].copy_from_slice(&dev.vendor_id.to_le_bytes());
                        hdr[0x2e..0x30].copy_from_slice(&dev.product_id.to_le_bytes());
                        let _ = out.push_bytes(&hdr);
                    }
                    BusDeviceAttr::Resource => {
                        for _ in 0..6 {
                            let _ = writeln!(
                                out,
                                "0x0000000000000000 0x0000000000000000 0x0000000000000000"
                            );
                        }
                    }
                    BusDeviceAttr::SubsystemVendor => {
                        let _ = writeln!(out, "0x{:04x}", dev.vendor_id);
                    }
                    BusDeviceAttr::SubsystemDevice => {
                        let _ = writeln!(out, "0x{:04x}", dev.product_id);
                    }
                    BusDeviceAttr::Irq => {
                        let _ = writeln!(out, "0");
                    }
                    BusDeviceAttr::Uevent => {
                        if let Some(drv) = dev.bound_driver {
                            let _ = writeln!(out, "DRIVER={}", drv);
                        }
                        if *bus == drivers::bus::BusType::Pci {
                            let _ = writeln!(out, "PCI_CLASS={:06X}", dev.class_code);
                            let _ = writeln!(
                                out,
                                "PCI_ID={:04X}:{:04X}",
                                dev.vendor_id, dev.product_id
                            );
                        }
                    }
                }
                Ok(())
            }
            SysFsKind::PowerAttrFile(PowerAttr::State) => {
                // System sleep/suspend transitions (task freezing, device suspend,
                // and ACPI S3 resume) are not yet implemented; report no supported
                // sleep states instead of advertising fake targets.
                let _ = writeln!(out);
                Ok(())
            }
            SysFsKind::CpuSubAttrFile { cpu_id, attr } => {
                match attr {
                    CpuSubAttr::Online => {
                        let on = kernel_core::platform_sysfs_hooks()
                            .map(|h| (h.cpu_is_online)(*cpu_id))
                            .unwrap_or_else(|| {
                                *cpu_id < kernel_core::MAX_CPUS
                                    && (kernel_core::online_cpu_mask() & (1u64 << *cpu_id)) != 0
                            });
                        let _ = writeln!(out, "{}", u8::from(on));
                    }
                    CpuSubAttr::ScalingGovernor => {
                        let gov = kernel_core::platform_sysfs_hooks()
                            .map(|h| (h.get_pstate_governor)())
                            .unwrap_or("schedutil");
                        let _ = writeln!(out, "{}", gov);
                    }
                    CpuSubAttr::ScalingAvailableGovernors => {
                        let _ = writeln!(out, "performance powersave schedutil");
                    }
                    CpuSubAttr::ScalingCurFreq => {
                        let khz = kernel_core::platform_sysfs_hooks()
                            .map(|h| (h.current_freq_khz)())
                            .unwrap_or(2_400_000);
                        let _ = writeln!(out, "{}", khz);
                    }
                }
                Ok(())
            }
            SysFsKind::NodeAttrFile(attr) => {
                match *attr {
                    NodeAttr::Online | NodeAttr::Possible => {
                        format_cpu_mask(mm::numa::online_nodes_mask(), out);
                    }
                    NodeAttr::CpuList(nid) => {
                        let mask = mm::numa::cpu_mask_for_node(nid, sysfs_online_cpu_mask());
                        if mask != 0 {
                            format_cpu_mask(mask, out);
                        } else {
                            let _ = writeln!(out);
                        }
                    }
                    NodeAttr::Distance(nid) => {
                        let mut rem = mm::numa::online_nodes_mask();
                        let mut first = true;
                        while rem != 0 {
                            let dst = rem.trailing_zeros() as u16;
                            rem &= rem - 1;
                            if !first {
                                let _ = out.write_char(' ');
                            }
                            first = false;
                            let _ = write!(out, "{}", mm::numa::node_distance(nid, dst));
                        }
                        let _ = out.write_char('\n');
                    }
                    NodeAttr::MemInfo(nid) => {
                        let (mut total_pages, mut free_pages) =
                            mm::buddy_allocator::numa_node_page_counts(nid);
                        if total_pages == 0 && mm::numa::online_nodes_mask() == 1 && nid == 0 {
                            let stats = mm::memory::FrameAllocator::new().stats();
                            total_pages = stats.total_physical_pages;
                            free_pages = stats.free_physical_pages;
                        }
                        let total_kb = (total_pages as u64).saturating_mul(4);
                        let free_kb = (free_pages as u64).saturating_mul(4);
                        let _ = writeln!(out, "Node {} MemTotal: {} kB", nid, total_kb);
                        let _ = writeln!(out, "Node {} MemFree: {} kB", nid, free_kb);
                    }
                    NodeAttr::NumaStat(nid) => {
                        let st = mm::numa::node_stats_snapshot(nid);
                        let _ = writeln!(out, "numa_hit {}", st.numa_hit);
                        let _ = writeln!(out, "numa_miss {}", st.numa_miss);
                        let _ = writeln!(out, "numa_foreign {}", st.numa_foreign);
                        let _ = writeln!(out, "interleave_hit {}", st.interleave_hit);
                        let _ = writeln!(out, "local_node {}", st.local_node);
                        let _ = writeln!(out, "other_node {}", st.other_node);
                    }
                }
                Ok(())
            }
            SysFsKind::ImaAttrFile(attr) => {
                let (pcr, count, violations) = lsm::ima_status();
                match attr {
                    ImaAttr::Policy => {
                        let name = match lsm::ima_mode() {
                            lsm::ImaMode::Disabled => "disabled",
                            lsm::ImaMode::Audit => "audit",
                            lsm::ImaMode::Enforce => "enforce",
                        };
                        let _ = writeln!(out, "{}", name);
                    }
                    ImaAttr::Reference => {
                        let _ = writeln!(out, "{}", lsm::ima_reference_count());
                    }
                    ImaAttr::RuntimeMeasurementsCount => {
                        let _ = writeln!(out, "{}", count);
                    }
                    ImaAttr::Violations => {
                        let _ = writeln!(out, "{}", violations);
                    }
                    ImaAttr::AsciiRuntimeMeasurements => {
                        let _ = write!(out, "10 ");
                        for b in pcr.iter().take(16) {
                            let _ = write!(out, "{:02x}", b);
                        }
                        let _ = writeln!(out, " ima-ng count={} violations={}", count, violations);
                    }
                }
                Ok(())
            }
            SysFsKind::ThpAttrFile(attr) => {
                match attr {
                    ThpAttr::Enabled => {
                        let _ = out.write_str(mm::thp::thp_enabled_mode().sysfs_display());
                    }
                    ThpAttr::Defrag => {
                        let _ = out.write_str(mm::thp::thp_defrag_mode().sysfs_display());
                    }
                }
                Ok(())
            }
            SysFsKind::KhugepagedAttrFile(attr) => {
                match attr {
                    KhugepagedAttr::PagesCollapsed => {
                        let _ = writeln!(out, "{}", mm::thp::khugepaged_pages_collapsed());
                    }
                    KhugepagedAttr::FullScans => {
                        let _ = writeln!(out, "{}", mm::thp::khugepaged_full_scans());
                    }
                    KhugepagedAttr::ScanSleepMillisecs => {
                        let _ = writeln!(out, "{}", mm::thp::khugepaged_scan_sleep_ms());
                    }
                    KhugepagedAttr::AllocSleepMillisecs => {
                        let _ = writeln!(out, "{}", mm::thp::khugepaged_alloc_sleep_ms());
                    }
                    KhugepagedAttr::PagesToScan => {
                        let _ = writeln!(out, "{}", mm::thp::khugepaged_pages_to_scan());
                    }
                    KhugepagedAttr::MaxPtesNone => {
                        let _ = writeln!(out, "{}", mm::thp::khugepaged_max_ptes_none());
                    }
                }
                Ok(())
            }
            SysFsKind::PlatformAttrFile(attr) => {
                match attr {
                    PlatformAttr::FbDev => {
                        let _ = out.write_str("29:0\n");
                    }
                    PlatformAttr::FbName => {
                        let _ = out.write_str("nilix-gopfb\n");
                    }
                    PlatformAttr::FbUevent => {
                        let _ = out.write_str("MAJOR=29\nMINOR=0\nDEVNAME=fb0\n");
                    }
                    PlatformAttr::FbBitsPerPixel => {
                        let bpp = drivers::framebuffer::fb_info_snapshot()
                            .map(|fb| fb.bpp)
                            .unwrap_or(32);
                        let _ = writeln!(out, "{}", bpp);
                    }
                    PlatformAttr::FbStride => {
                        let stride = drivers::framebuffer::fb_info_snapshot()
                            .map(|fb| fb.stride_bytes)
                            .unwrap_or(800 * 4);
                        let _ = writeln!(out, "{}", stride);
                    }
                    PlatformAttr::FbVirtualSize => {
                        let (w, h) = drivers::framebuffer::fb_info_snapshot()
                            .map(|fb| (fb.width, fb.height))
                            .unwrap_or((800, 600));
                        let _ = writeln!(out, "{},{}", w, h);
                    }
                    PlatformAttr::DrmDev => {
                        let _ = out.write_str("226:0\n");
                    }
                    PlatformAttr::DrmUevent => {
                        let _ = out.write_str(
                            "MAJOR=226\nMINOR=0\nDEVNAME=dri/card0\nDEVTYPE=drm_minor\n",
                        );
                    }
                    PlatformAttr::DrmRenderDev => {
                        let _ = out.write_str("226:128\n");
                    }
                    PlatformAttr::DrmRenderUevent => {
                        let _ = out.write_str(
                            "MAJOR=226\nMINOR=128\nDEVNAME=dri/renderD128\nDEVTYPE=drm_minor\n",
                        );
                    }
                    PlatformAttr::SimpleFbUevent => {
                        let _ = out.write_str(
                            "DRIVER=simple-framebuffer\nMODALIAS=platform:simple-framebuffer\nOF_NAME=simple-framebuffer\nOF_FULLNAME=/simple-framebuffer\nOF_COMPATIBLE_0=simple-framebuffer\nOF_COMPATIBLE_N=1\n",
                        );
                    }
                    PlatformAttr::Input0Name => {
                        let _ = out.write_str("Nilix PS/2 Keyboard\n");
                    }
                    PlatformAttr::Event0Dev => {
                        let _ = out.write_str("13:64\n");
                    }
                    PlatformAttr::Event0Uevent => {
                        let _ = out.write_str("MAJOR=13\nMINOR=64\nDEVNAME=input/event0\n");
                    }
                    PlatformAttr::Input1Name => {
                        let _ = out.write_str("Nilix PS/2 Mouse\n");
                    }
                    PlatformAttr::Event1Dev => {
                        let _ = out.write_str("13:65\n");
                    }
                    PlatformAttr::Event1Uevent => {
                        let _ = out.write_str("MAJOR=13\nMINOR=65\nDEVNAME=input/event1\n");
                    }
                }
                Ok(())
            }
            _ => Err(FsError::IsDir),
        }
    }
}

fn compute_sysfs_online_cpu_mask(present: u64, mut is_online: impl FnMut(usize) -> bool) -> u64 {
    let mut mask = 0u64;
    let mut bits = present;
    while bits != 0 {
        let cpu = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if is_online(cpu) {
            mask |= 1u64 << cpu;
        }
    }
    mask
}

/// Derive the aggregate `/sys/devices/system/cpu/online` mask from the same
/// authoritative hotplug state backing `/sys/devices/system/cpu/cpuN/online`.
fn sysfs_online_cpu_mask() -> u64 {
    let present = kernel_core::present_cpu_mask();
    if let Some(hooks) = kernel_core::platform_sysfs_hooks() {
        compute_sysfs_online_cpu_mask(present, |cpu| (hooks.cpu_is_online)(cpu))
    } else {
        kernel_core::online_cpu_mask() & present
    }
}

fn cpu_unit_ino(cpu_id: usize) -> Result<u64, FsError> {
    let mut sb = StackBuf::new();
    let _ = write!(sb, "cpu{}", cpu_id);
    let name = core::str::from_utf8(sb.as_slice()).map_err(|_| FsError::Invalid)?;
    Ok(dynamic_ino(11, "cpu", name))
}

fn cpu_sub_ino(tag: u64, cpu_id: usize, name: &str) -> Result<u64, FsError> {
    let mut sb = StackBuf::new();
    let _ = write!(sb, "cpu{}", cpu_id);
    let cpu_name = core::str::from_utf8(sb.as_slice()).map_err(|_| FsError::Invalid)?;
    Ok(dynamic_ino(tag, cpu_name, name))
}

impl FileSystem for SysFs {
    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }

    fn enforces_rlimit_fsize(&self) -> bool {
        false
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "sysfs"
    }

    fn is_inherently_readonly(&self) -> bool {
        false
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::CrossDev);
        }
        let node = inode
            .as_any()
            .downcast_ref::<SysFsInode>()
            .ok_or(FsError::Invalid)?;
        if !node.is_dir_kind() {
            return Err(FsError::NotDir);
        }
        let (parent, name): (Arc<SysFsInode>, &str) = match &node.kind {
            SysFsKind::Root => return Ok(None),
            SysFsKind::FsDir => (Arc::clone(&self.root), "fs"),
            SysFsKind::FsCgroupDir => (
                alloc_sysfs_inode(self.fs_id, INO_FS, SysFsKind::FsDir)?,
                "cgroup",
            ),
            SysFsKind::FsBpfDir => (
                alloc_sysfs_inode(self.fs_id, INO_FS, SysFsKind::FsDir)?,
                "bpf",
            ),
            SysFsKind::BlockDir => (Arc::clone(&self.root), "block"),
            SysFsKind::BlockDiskDir { disk } => (
                alloc_sysfs_inode(self.fs_id, INO_BLOCK, SysFsKind::BlockDir)?,
                disk.as_str(),
            ),
            SysFsKind::BlockQueueDir { disk } => {
                let disk_copy = AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                    .map_err(|_| FsError::NoMem)?;
                (
                    alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(1, disk.as_str(), ""),
                        SysFsKind::BlockDiskDir { disk: disk_copy },
                    )?,
                    "queue",
                )
            }
            SysFsKind::BlockPartDir { disk, part } => {
                let disk_copy = AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                    .map_err(|_| FsError::NoMem)?;
                (
                    alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(1, disk.as_str(), ""),
                        SysFsKind::BlockDiskDir { disk: disk_copy },
                    )?,
                    part.as_str(),
                )
            }
            SysFsKind::ClassDir => (Arc::clone(&self.root), "class"),
            SysFsKind::ClassDrmDir => (
                alloc_sysfs_inode(self.fs_id, INO_CLASS, SysFsKind::ClassDir)?,
                "drm",
            ),
            SysFsKind::ClassGraphicsDir => (
                alloc_sysfs_inode(self.fs_id, INO_CLASS, SysFsKind::ClassDir)?,
                "graphics",
            ),
            SysFsKind::ClassInputDir => (
                alloc_sysfs_inode(self.fs_id, INO_CLASS, SysFsKind::ClassDir)?,
                "input",
            ),
            SysFsKind::DevDir => (Arc::clone(&self.root), "dev"),
            SysFsKind::DevCharDir => (
                alloc_sysfs_inode(self.fs_id, INO_DEV, SysFsKind::DevDir)?,
                "char",
            ),
            SysFsKind::ClassNetDir { .. } => (
                alloc_sysfs_inode(self.fs_id, INO_CLASS, SysFsKind::ClassDir)?,
                "net",
            ),
            SysFsKind::NetIfaceDir { iface, .. } => (
                alloc_sysfs_inode(
                    self.fs_id,
                    INO_CLASS_NET,
                    SysFsKind::ClassNetDir {
                        pinned_net_ns: self.pinned_net_ns.as_ref().map(Arc::clone),
                        listing: NetDirListing::default(),
                    },
                )?,
                iface.as_str(),
            ),
            SysFsKind::DevicesDir => (Arc::clone(&self.root), "devices"),
            SysFsKind::PlatformDir(pdir) => match pdir {
                PlatformDirKind::Root => (
                    alloc_sysfs_inode(self.fs_id, INO_DEVICES, SysFsKind::DevicesDir)?,
                    "platform",
                ),
                PlatformDirKind::SimpleFb => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Root.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Root),
                    )?,
                    "simple-framebuffer.0",
                ),
                PlatformDirKind::SimpleFbGraphics => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::SimpleFb.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::SimpleFb),
                    )?,
                    "graphics",
                ),
                PlatformDirKind::SimpleFbFb0 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::SimpleFbGraphics.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::SimpleFbGraphics),
                    )?,
                    "fb0",
                ),
                PlatformDirKind::SimpleFbDrm => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::SimpleFb.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::SimpleFb),
                    )?,
                    "drm",
                ),
                PlatformDirKind::SimpleFbCard0 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::SimpleFbDrm.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::SimpleFbDrm),
                    )?,
                    "card0",
                ),
                PlatformDirKind::SimpleFbRenderD128 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::SimpleFbDrm.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::SimpleFbDrm),
                    )?,
                    "renderD128",
                ),
                PlatformDirKind::I8042 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Root.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Root),
                    )?,
                    "i8042",
                ),
                PlatformDirKind::Serio0 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::I8042.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::I8042),
                    )?,
                    "serio0",
                ),
                PlatformDirKind::Serio0Input => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Serio0.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Serio0),
                    )?,
                    "input",
                ),
                PlatformDirKind::Input0 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Serio0Input.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Serio0Input),
                    )?,
                    "input0",
                ),
                PlatformDirKind::Event0 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Input0.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Input0),
                    )?,
                    "event0",
                ),
                PlatformDirKind::Serio1 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::I8042.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::I8042),
                    )?,
                    "serio1",
                ),
                PlatformDirKind::Serio1Input => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Serio1.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Serio1),
                    )?,
                    "input",
                ),
                PlatformDirKind::Input1 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Serio1Input.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Serio1Input),
                    )?,
                    "input1",
                ),
                PlatformDirKind::Event1 => (
                    alloc_sysfs_inode(
                        self.fs_id,
                        PlatformDirKind::Input1.ino(),
                        SysFsKind::PlatformDir(PlatformDirKind::Input1),
                    )?,
                    "event1",
                ),
            },
            SysFsKind::DevicesSystemDir => (
                alloc_sysfs_inode(self.fs_id, INO_DEVICES, SysFsKind::DevicesDir)?,
                "system",
            ),
            SysFsKind::DevicesSystemCpuDir => (
                alloc_sysfs_inode(self.fs_id, INO_DEVICES_SYSTEM, SysFsKind::DevicesSystemDir)?,
                "cpu",
            ),
            SysFsKind::KernelDir => (Arc::clone(&self.root), "kernel"),
            SysFsKind::KernelTracingDir => (
                alloc_sysfs_inode(self.fs_id, INO_KERNEL, SysFsKind::KernelDir)?,
                "tracing",
            ),
            SysFsKind::BusDir => (Arc::clone(&self.root), "bus"),
            SysFsKind::BusTypeDir(b) => (
                alloc_sysfs_inode(self.fs_id, INO_BUS, SysFsKind::BusDir)?,
                b.as_str(),
            ),
            SysFsKind::BusDevicesDir(dir) => (
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(12, "bus", dir.bus.as_str()),
                    SysFsKind::BusTypeDir(dir.bus),
                )?,
                "devices",
            ),
            SysFsKind::BusDeviceDir { bus, dev_id } => {
                let mut sb = StackBuf::new();
                let attached = {
                    let reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
                    if let Some(dev) = reg
                        .devices()
                        .iter()
                        .find(|d| d.bus == *bus && d.dev_id == *dev_id)
                    {
                        format_bus_device_name(dev, &mut sb);
                        true
                    } else {
                        false
                    }
                };
                let name = if attached {
                    core::str::from_utf8(sb.as_slice()).unwrap_or("")
                } else {
                    ""
                };
                return Ok(Some(DirectoryParent {
                    inode: alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(13, bus.as_str(), "devices"),
                        SysFsKind::BusDevicesDir(BusDeviceDirectory::new(*bus)),
                    )? as Arc<dyn Inode>,
                    name: try_copy_str(name)?,
                    attached,
                }));
            }
            SysFsKind::PowerDir => (Arc::clone(&self.root), "power"),
            SysFsKind::CpuUnitDir(cpu_id) => {
                let mut sb = StackBuf::new();
                let _ = write!(sb, "cpu{}", cpu_id);
                let name = core::str::from_utf8(sb.as_slice()).unwrap_or("cpu0");
                return Ok(Some(DirectoryParent {
                    inode: alloc_sysfs_inode(
                        self.fs_id,
                        INO_DEVICES_SYSTEM_CPU,
                        SysFsKind::DevicesSystemCpuDir,
                    )? as Arc<dyn Inode>,
                    name: try_copy_str(name)?,
                    attached: true,
                }));
            }
            SysFsKind::CpuFreqDir(cpu_id) => (
                alloc_sysfs_inode(
                    self.fs_id,
                    cpu_unit_ino(*cpu_id)?,
                    SysFsKind::CpuUnitDir(*cpu_id),
                )?,
                "cpufreq",
            ),
            SysFsKind::DevicesSystemNodeDir => (
                alloc_sysfs_inode(self.fs_id, INO_DEVICES_SYSTEM, SysFsKind::DevicesSystemDir)?,
                "node",
            ),
            SysFsKind::NodeUnitDir(nid) => {
                let mut sb = StackBuf::new();
                let _ = write!(sb, "node{}", nid);
                let name = core::str::from_utf8(sb.as_slice()).unwrap_or("node0");
                return Ok(Some(DirectoryParent {
                    inode: alloc_sysfs_inode(
                        self.fs_id,
                        INO_DEVICES_SYSTEM_NODE,
                        SysFsKind::DevicesSystemNodeDir,
                    )? as Arc<dyn Inode>,
                    name: try_copy_str(name)?,
                    attached: true,
                }));
            }
            SysFsKind::KernelSecurityDir => (
                alloc_sysfs_inode(self.fs_id, INO_KERNEL, SysFsKind::KernelDir)?,
                "security",
            ),
            SysFsKind::KernelSecurityImaDir => (
                alloc_sysfs_inode(
                    self.fs_id,
                    INO_KERNEL_SECURITY,
                    SysFsKind::KernelSecurityDir,
                )?,
                "ima",
            ),
            SysFsKind::KernelMmDir => (
                alloc_sysfs_inode(self.fs_id, INO_KERNEL, SysFsKind::KernelDir)?,
                "mm",
            ),
            SysFsKind::KernelMmThpDir => (
                alloc_sysfs_inode(self.fs_id, INO_KERNEL_MM, SysFsKind::KernelMmDir)?,
                "transparent_hugepage",
            ),
            SysFsKind::KernelMmThpKhugepagedDir => (
                alloc_sysfs_inode(self.fs_id, INO_KERNEL_MM_THP, SysFsKind::KernelMmThpDir)?,
                "khugepaged",
            ),
            SysFsKind::BlockAttrFile { .. }
            | SysFsKind::NetAttrFile { .. }
            | SysFsKind::Symlink(_)
            | SysFsKind::PlatformAttrFile(_)
            | SysFsKind::CpuAttrFile(_)
            | SysFsKind::CpuSubAttrFile { .. }
            | SysFsKind::KernelAttrFile(_)
            | SysFsKind::BusDeviceAttrFile { .. }
            | SysFsKind::PowerAttrFile(_)
            | SysFsKind::NodeAttrFile(_)
            | SysFsKind::ImaAttrFile(_)
            | SysFsKind::ThpAttrFile(_)
            | SysFsKind::KhugepagedAttrFile(_) => return Err(FsError::NotDir),
        };
        Ok(Some(DirectoryParent {
            inode: parent as Arc<dyn Inode>,
            name: try_copy_str(name)?,
            attached: true,
        }))
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn symlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &str,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn link(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &Arc<dyn Inode>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        let node = parent
            .as_any()
            .downcast_ref::<SysFsInode>()
            .ok_or(FsError::Invalid)?;

        let child: Arc<SysFsInode> = match &node.kind {
            SysFsKind::Root => match name {
                "fs" => alloc_sysfs_inode(self.fs_id, INO_FS, SysFsKind::FsDir)?,
                "bus" => alloc_sysfs_inode(self.fs_id, INO_BUS, SysFsKind::BusDir)?,
                "power" => alloc_sysfs_inode(self.fs_id, INO_POWER, SysFsKind::PowerDir)?,
                "block" => alloc_sysfs_inode(self.fs_id, INO_BLOCK, SysFsKind::BlockDir)?,
                "class" => alloc_sysfs_inode(self.fs_id, INO_CLASS, SysFsKind::ClassDir)?,
                "dev" => alloc_sysfs_inode(self.fs_id, INO_DEV, SysFsKind::DevDir)?,
                "devices" => alloc_sysfs_inode(self.fs_id, INO_DEVICES, SysFsKind::DevicesDir)?,
                "kernel" => alloc_sysfs_inode(self.fs_id, INO_KERNEL, SysFsKind::KernelDir)?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::BusDir => {
                let bus_ty = match name {
                    "pci" => drivers::bus::BusType::Pci,
                    "virtio" => drivers::bus::BusType::Virtio,
                    "usb" => drivers::bus::BusType::Usb,
                    "platform" => drivers::bus::BusType::Platform,
                    "i2c" => drivers::bus::BusType::I2c,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(12, "bus", name),
                    SysFsKind::BusTypeDir(bus_ty),
                )?
            }
            SysFsKind::BusTypeDir(bus_ty) => match name {
                "devices" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(13, bus_ty.as_str(), "devices"),
                    SysFsKind::BusDevicesDir(BusDeviceDirectory::new(*bus_ty)),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::BusDevicesDir(dir) => {
                let bus_ty = &dir.bus;
                let found_dev_id = {
                    let reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
                    let mut matched = None;
                    for dev in reg.devices() {
                        if dev.bus != *bus_ty {
                            continue;
                        }
                        let mut sb = StackBuf::new();
                        format_bus_device_name(dev, &mut sb);
                        if core::str::from_utf8(sb.as_slice()) == Ok(name) {
                            matched = Some(dev.dev_id);
                            break;
                        }
                    }
                    matched
                };
                let dev_id = found_dev_id.ok_or(FsError::NotFound)?;
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(130, bus_ty.as_str(), name),
                    SysFsKind::BusDeviceDir {
                        bus: *bus_ty,
                        dev_id,
                    },
                )?
            }
            SysFsKind::BusDeviceDir { bus, dev_id } => {
                let attr = BusDeviceAttr::from_name(name).ok_or(FsError::NotFound)?;
                let exists = {
                    let reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
                    reg.devices()
                        .iter()
                        .any(|d| d.bus == *bus && d.dev_id == *dev_id)
                };
                if !exists {
                    return Err(FsError::NotFound);
                }
                let mut sb = StackBuf::new();
                let _ = write!(sb, "{}:{}", dev_id, attr.as_str());
                let key = core::str::from_utf8(sb.as_slice()).unwrap_or(attr.as_str());
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(131, bus.as_str(), key),
                    SysFsKind::BusDeviceAttrFile {
                        bus: *bus,
                        dev_id: *dev_id,
                        attr,
                    },
                )?
            }
            SysFsKind::PowerDir => match name {
                "state" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(14, "power", "state"),
                    SysFsKind::PowerAttrFile(PowerAttr::State),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::FsDir => match name {
                "cgroup" => alloc_sysfs_inode(self.fs_id, INO_FS_CGROUP, SysFsKind::FsCgroupDir)?,
                "bpf" => alloc_sysfs_inode(self.fs_id, INO_FS_BPF, SysFsKind::FsBpfDir)?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::FsCgroupDir | SysFsKind::FsBpfDir => return Err(FsError::NotFound),
            SysFsKind::BlockDir => {
                let dev = block::get_device(name).ok_or(FsError::NotFound)?;
                if dev.parent_name().is_some() {
                    return Err(FsError::NotFound);
                }
                let disk = AdmittedString::try_from_str(HeapClass::Vfs, name)
                    .map_err(|_| FsError::NoMem)?;
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(1, name, ""),
                    SysFsKind::BlockDiskDir { disk },
                )?
            }
            SysFsKind::BlockDiskDir { disk } => {
                // Verify disk still exists.
                let _ = block::get_device(disk.as_str()).ok_or(FsError::NotFound)?;
                match name {
                    "size" => alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(2, disk.as_str(), "size"),
                        SysFsKind::BlockAttrFile {
                            dev_name: AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                                .map_err(|_| FsError::NoMem)?,
                            attr: BlockAttr::Size,
                        },
                    )?,
                    "ro" => alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(2, disk.as_str(), "ro"),
                        SysFsKind::BlockAttrFile {
                            dev_name: AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                                .map_err(|_| FsError::NoMem)?,
                            attr: BlockAttr::Ro,
                        },
                    )?,
                    "dev" => alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(2, disk.as_str(), "dev"),
                        SysFsKind::BlockAttrFile {
                            dev_name: AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                                .map_err(|_| FsError::NoMem)?,
                            attr: BlockAttr::Dev,
                        },
                    )?,
                    "queue" => alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(3, disk.as_str(), "queue"),
                        SysFsKind::BlockQueueDir {
                            disk: AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                                .map_err(|_| FsError::NoMem)?,
                        },
                    )?,
                    part_name => {
                        let part_dev = block::get_device(part_name).ok_or(FsError::NotFound)?;
                        if part_dev.parent_name() != Some(disk.as_str()) {
                            return Err(FsError::NotFound);
                        }
                        alloc_sysfs_inode(
                            self.fs_id,
                            dynamic_ino(4, disk.as_str(), part_name),
                            SysFsKind::BlockPartDir {
                                disk: AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                                    .map_err(|_| FsError::NoMem)?,
                                part: AdmittedString::try_from_str(HeapClass::Vfs, part_name)
                                    .map_err(|_| FsError::NoMem)?,
                            },
                        )?
                    }
                }
            }
            SysFsKind::BlockQueueDir { disk } => {
                let _ = block::get_device(disk.as_str()).ok_or(FsError::NotFound)?;
                let attr = match name {
                    "logical_block_size" => BlockAttr::LogicalBlockSize,
                    "physical_block_size" => BlockAttr::PhysicalBlockSize,
                    "max_sectors_kb" => BlockAttr::MaxSectorsKb,
                    "scheduler" => BlockAttr::Scheduler,
                    "nr_requests" => BlockAttr::NrRequests,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(5, disk.as_str(), name),
                    SysFsKind::BlockAttrFile {
                        dev_name: AdmittedString::try_from_str(HeapClass::Vfs, disk.as_str())
                            .map_err(|_| FsError::NoMem)?,
                        attr,
                    },
                )?
            }
            SysFsKind::BlockPartDir { disk: _, part } => {
                let _ = block::get_device(part.as_str()).ok_or(FsError::NotFound)?;
                let attr = match name {
                    "start" => BlockAttr::Start,
                    "size" => BlockAttr::Size,
                    "partition" => BlockAttr::Partition,
                    "ro" => BlockAttr::Ro,
                    "dev" => BlockAttr::Dev,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(6, part.as_str(), name),
                    SysFsKind::BlockAttrFile {
                        dev_name: AdmittedString::try_from_str(HeapClass::Vfs, part.as_str())
                            .map_err(|_| FsError::NoMem)?,
                        attr,
                    },
                )?
            }
            SysFsKind::ClassDir => match name {
                "drm" => alloc_sysfs_inode(self.fs_id, INO_CLASS_DRM, SysFsKind::ClassDrmDir)?,
                "graphics" => {
                    alloc_sysfs_inode(self.fs_id, INO_CLASS_GRAPHICS, SysFsKind::ClassGraphicsDir)?
                }
                "input" => {
                    alloc_sysfs_inode(self.fs_id, INO_CLASS_INPUT, SysFsKind::ClassInputDir)?
                }
                "net" => alloc_sysfs_inode(
                    self.fs_id,
                    INO_CLASS_NET,
                    SysFsKind::ClassNetDir {
                        pinned_net_ns: self.pinned_net_ns.as_ref().map(Arc::clone),
                        listing: NetDirListing::default(),
                    },
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::ClassDrmDir => match name {
                "card0" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(25, "class_drm", "card0"),
                    SysFsKind::Symlink("../../devices/platform/simple-framebuffer.0/drm/card0"),
                )?,
                "renderD128" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(25, "class_drm", "renderD128"),
                    SysFsKind::Symlink(
                        "../../devices/platform/simple-framebuffer.0/drm/renderD128",
                    ),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::ClassGraphicsDir => match name {
                "fb0" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(25, "class_graphics", "fb0"),
                    SysFsKind::Symlink("../../devices/platform/simple-framebuffer.0/graphics/fb0"),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::ClassInputDir => match name {
                "event0" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(25, "class_input", "event0"),
                    SysFsKind::Symlink("../../devices/platform/i8042/serio0/input/input0/event0"),
                )?,
                "event1" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(25, "class_input", "event1"),
                    SysFsKind::Symlink("../../devices/platform/i8042/serio1/input/input1/event1"),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::DevDir => match name {
                "char" => alloc_sysfs_inode(self.fs_id, INO_DEV_CHAR, SysFsKind::DevCharDir)?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::DevCharDir => match name {
                "29:0" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(28, "dev_char", "29:0"),
                    SysFsKind::Symlink("../../devices/platform/simple-framebuffer.0/graphics/fb0"),
                )?,
                "226:0" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(28, "dev_char", "226:0"),
                    SysFsKind::Symlink("../../devices/platform/simple-framebuffer.0/drm/card0"),
                )?,
                "226:128" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(28, "dev_char", "226:128"),
                    SysFsKind::Symlink(
                        "../../devices/platform/simple-framebuffer.0/drm/renderD128",
                    ),
                )?,
                "13:64" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(28, "dev_char", "13:64"),
                    SysFsKind::Symlink("../../devices/platform/i8042/serio0/input/input0/event0"),
                )?,
                "13:65" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(28, "dev_char", "13:65"),
                    SysFsKind::Symlink("../../devices/platform/i8042/serio1/input/input1/event1"),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::ClassNetDir { pinned_net_ns, .. } => {
                let net_ns = pinned_net_ns
                    .as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(|| self.effective_net_ns());
                let found = net_namespace::lookup_netns_sysfs_iface(&net_ns, name)
                    .map_err(|_| FsError::NoMem)?;
                if found.is_none() {
                    return Err(FsError::NotFound);
                }
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(7, name, ""),
                    SysFsKind::NetIfaceDir {
                        iface: AdmittedString::try_from_str(HeapClass::Vfs, name)
                            .map_err(|_| FsError::NoMem)?,
                        net_ns,
                    },
                )?
            }
            SysFsKind::NetIfaceDir { iface, net_ns } => {
                let found = net_namespace::lookup_netns_sysfs_iface(net_ns, iface.as_str())
                    .map_err(|_| FsError::NoMem)?;
                if found.is_none() {
                    return Err(FsError::NotFound);
                }
                let attr = match name {
                    "ifindex" => NetAttr::Ifindex,
                    "mtu" => NetAttr::Mtu,
                    "operstate" => NetAttr::Operstate,
                    "address" => NetAttr::Address,
                    "flags" => NetAttr::Flags,
                    "type" => NetAttr::Type,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(8, iface.as_str(), name),
                    SysFsKind::NetAttrFile {
                        iface: AdmittedString::try_from_str(HeapClass::Vfs, iface.as_str())
                            .map_err(|_| FsError::NoMem)?,
                        net_ns: Arc::clone(net_ns),
                        attr,
                    },
                )?
            }
            SysFsKind::DevicesDir => match name {
                "platform" => alloc_sysfs_inode(
                    self.fs_id,
                    INO_DEVICES_PLATFORM,
                    SysFsKind::PlatformDir(PlatformDirKind::Root),
                )?,
                "system" => {
                    alloc_sysfs_inode(self.fs_id, INO_DEVICES_SYSTEM, SysFsKind::DevicesSystemDir)?
                }
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::PlatformDir(pdir) => match (pdir, name) {
                (PlatformDirKind::Root, "simple-framebuffer.0") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::SimpleFb.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::SimpleFb),
                )?,
                (PlatformDirKind::Root, "i8042") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::I8042.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::I8042),
                )?,
                (PlatformDirKind::SimpleFb, "graphics") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::SimpleFbGraphics.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::SimpleFbGraphics),
                )?,
                (PlatformDirKind::SimpleFb, "drm") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::SimpleFbDrm.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::SimpleFbDrm),
                )?,
                (PlatformDirKind::SimpleFb, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "simple-fb", "subsystem"),
                    SysFsKind::Symlink("../../../bus/platform"),
                )?,
                (PlatformDirKind::SimpleFb, "uevent") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "simple-fb", "uevent"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::SimpleFbUevent),
                )?,
                (PlatformDirKind::SimpleFbGraphics, "fb0") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::SimpleFbFb0.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::SimpleFbFb0),
                )?,
                (PlatformDirKind::SimpleFbFb0, "device") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "fb0", "device"),
                    SysFsKind::Symlink("../../../simple-framebuffer.0"),
                )?,
                (PlatformDirKind::SimpleFbFb0, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "fb0", "subsystem"),
                    SysFsKind::Symlink("../../../../../class/graphics"),
                )?,
                (PlatformDirKind::SimpleFbFb0, "dev") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "fb0", "dev"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::FbDev),
                )?,
                (PlatformDirKind::SimpleFbFb0, "name") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "fb0", "name"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::FbName),
                )?,
                (PlatformDirKind::SimpleFbFb0, "uevent") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "fb0", "uevent"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::FbUevent),
                )?,
                (PlatformDirKind::SimpleFbFb0, "bits_per_pixel") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "fb0", "bits_per_pixel"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::FbBitsPerPixel),
                )?,
                (PlatformDirKind::SimpleFbFb0, "stride") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "fb0", "stride"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::FbStride),
                )?,
                (PlatformDirKind::SimpleFbFb0, "virtual_size") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "fb0", "virtual_size"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::FbVirtualSize),
                )?,
                (PlatformDirKind::SimpleFbDrm, "card0") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::SimpleFbCard0.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::SimpleFbCard0),
                )?,
                (PlatformDirKind::SimpleFbDrm, "renderD128") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::SimpleFbRenderD128.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::SimpleFbRenderD128),
                )?,
                (PlatformDirKind::SimpleFbCard0, "device") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "card0", "device"),
                    SysFsKind::Symlink("../../../simple-framebuffer.0"),
                )?,
                (PlatformDirKind::SimpleFbCard0, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "card0", "subsystem"),
                    SysFsKind::Symlink("../../../../../class/drm"),
                )?,
                (PlatformDirKind::SimpleFbCard0, "dev") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "card0", "dev"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::DrmDev),
                )?,
                (PlatformDirKind::SimpleFbCard0, "uevent") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "card0", "uevent"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::DrmUevent),
                )?,
                (PlatformDirKind::SimpleFbRenderD128, "device") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "renderD128", "device"),
                    SysFsKind::Symlink("../../../simple-framebuffer.0"),
                )?,
                (PlatformDirKind::SimpleFbRenderD128, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "renderD128", "subsystem"),
                    SysFsKind::Symlink("../../../../../class/drm"),
                )?,
                (PlatformDirKind::SimpleFbRenderD128, "dev") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "renderD128", "dev"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::DrmRenderDev),
                )?,
                (PlatformDirKind::SimpleFbRenderD128, "uevent") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "renderD128", "uevent"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::DrmRenderUevent),
                )?,
                (PlatformDirKind::I8042, "serio0") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Serio0.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Serio0),
                )?,
                (PlatformDirKind::I8042, "serio1") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Serio1.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Serio1),
                )?,
                (PlatformDirKind::I8042, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "i8042", "subsystem"),
                    SysFsKind::Symlink("../../../bus/platform"),
                )?,
                (PlatformDirKind::Serio0, "input") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Serio0Input.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Serio0Input),
                )?,
                (PlatformDirKind::Serio0Input, "input0") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Input0.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Input0),
                )?,
                (PlatformDirKind::Input0, "name") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "input0", "name"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::Input0Name),
                )?,
                (PlatformDirKind::Input0, "event0") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Event0.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Event0),
                )?,
                (PlatformDirKind::Event0, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "event0", "subsystem"),
                    SysFsKind::Symlink("../../../../../../../class/input"),
                )?,
                (PlatformDirKind::Event0, "dev") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "event0", "dev"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::Event0Dev),
                )?,
                (PlatformDirKind::Event0, "uevent") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "event0", "uevent"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::Event0Uevent),
                )?,
                (PlatformDirKind::Serio1, "input") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Serio1Input.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Serio1Input),
                )?,
                (PlatformDirKind::Serio1Input, "input1") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Input1.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Input1),
                )?,
                (PlatformDirKind::Input1, "name") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "input1", "name"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::Input1Name),
                )?,
                (PlatformDirKind::Input1, "event1") => alloc_sysfs_inode(
                    self.fs_id,
                    PlatformDirKind::Event1.ino(),
                    SysFsKind::PlatformDir(PlatformDirKind::Event1),
                )?,
                (PlatformDirKind::Event1, "subsystem") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(27, "event1", "subsystem"),
                    SysFsKind::Symlink("../../../../../../../class/input"),
                )?,
                (PlatformDirKind::Event1, "dev") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "event1", "dev"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::Event1Dev),
                )?,
                (PlatformDirKind::Event1, "uevent") => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(26, "event1", "uevent"),
                    SysFsKind::PlatformAttrFile(PlatformAttr::Event1Uevent),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::DevicesSystemDir => match name {
                "cpu" => alloc_sysfs_inode(
                    self.fs_id,
                    INO_DEVICES_SYSTEM_CPU,
                    SysFsKind::DevicesSystemCpuDir,
                )?,
                "node" => alloc_sysfs_inode(
                    self.fs_id,
                    INO_DEVICES_SYSTEM_NODE,
                    SysFsKind::DevicesSystemNodeDir,
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::DevicesSystemCpuDir => {
                if let Some(num_str) = name.strip_prefix("cpu") {
                    if let Ok(cpu_id) = num_str.parse::<usize>() {
                        if cpu_id < kernel_core::MAX_CPUS
                            && kernel_core::present_cpu_mask() & (1u64 << cpu_id) != 0
                            && num_str.as_bytes()[0].is_ascii_digit()
                            && (num_str.len() == 1 || !num_str.starts_with('0'))
                        {
                            return Ok(alloc_sysfs_inode(
                                self.fs_id,
                                cpu_unit_ino(cpu_id)?,
                                SysFsKind::CpuUnitDir(cpu_id),
                            )? as Arc<dyn Inode>);
                        }
                    }
                }
                let attr = match name {
                    "online" => CpuAttr::Online,
                    "possible" => CpuAttr::Possible,
                    "present" => CpuAttr::Present,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(9, "cpu", name),
                    SysFsKind::CpuAttrFile(attr),
                )?
            }
            SysFsKind::CpuUnitDir(cpu_id) => match name {
                "online" => alloc_sysfs_inode(
                    self.fs_id,
                    cpu_sub_ino(15, *cpu_id, "online")?,
                    SysFsKind::CpuSubAttrFile {
                        cpu_id: *cpu_id,
                        attr: CpuSubAttr::Online,
                    },
                )?,
                "cpufreq" => alloc_sysfs_inode(
                    self.fs_id,
                    cpu_sub_ino(16, *cpu_id, "cpufreq")?,
                    SysFsKind::CpuFreqDir(*cpu_id),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::CpuFreqDir(cpu_id) => {
                let attr = match name {
                    "scaling_governor" => CpuSubAttr::ScalingGovernor,
                    "scaling_available_governors" => CpuSubAttr::ScalingAvailableGovernors,
                    "scaling_cur_freq" => CpuSubAttr::ScalingCurFreq,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    cpu_sub_ino(17, *cpu_id, name)?,
                    SysFsKind::CpuSubAttrFile {
                        cpu_id: *cpu_id,
                        attr,
                    },
                )?
            }
            SysFsKind::DevicesSystemNodeDir => {
                if let Some(num_str) = name.strip_prefix("node") {
                    if let Ok(nid) = num_str.parse::<u16>() {
                        if (nid as usize) < mm::numa::MAX_ACPI_NUMA_NODES
                            && (mm::numa::online_nodes_mask() & (1u64 << nid)) != 0
                        {
                            return Ok(alloc_sysfs_inode(
                                self.fs_id,
                                dynamic_ino(18, "node", name),
                                SysFsKind::NodeUnitDir(nid),
                            )? as Arc<dyn Inode>);
                        }
                    }
                }
                let attr = match name {
                    "online" => NodeAttr::Online,
                    "possible" => NodeAttr::Possible,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(19, "node", name),
                    SysFsKind::NodeAttrFile(attr),
                )?
            }
            SysFsKind::NodeUnitDir(nid) => {
                let attr = match name {
                    "cpulist" => NodeAttr::CpuList(*nid),
                    "distance" => NodeAttr::Distance(*nid),
                    "meminfo" => NodeAttr::MemInfo(*nid),
                    "numastat" => NodeAttr::NumaStat(*nid),
                    _ => return Err(FsError::NotFound),
                };
                let mut sb = StackBuf::new();
                let _ = write!(sb, "node{}", nid);
                let node_key = core::str::from_utf8(sb.as_slice()).unwrap_or("node0");
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(20, node_key, name),
                    SysFsKind::NodeAttrFile(attr),
                )?
            }
            SysFsKind::KernelDir => {
                if name == "tracing" {
                    alloc_sysfs_inode(self.fs_id, INO_KERNEL_TRACING, SysFsKind::KernelTracingDir)?
                } else if name == "security" {
                    alloc_sysfs_inode(
                        self.fs_id,
                        INO_KERNEL_SECURITY,
                        SysFsKind::KernelSecurityDir,
                    )?
                } else if name == "mm" {
                    alloc_sysfs_inode(self.fs_id, INO_KERNEL_MM, SysFsKind::KernelMmDir)?
                } else {
                    let attr = match name {
                        "ostype" => KernelAttr::OsType,
                        "osrelease" => KernelAttr::OsRelease,
                        "version" => KernelAttr::Version,
                        "audit_sink" => KernelAttr::AuditSink,
                        "audit_sink_log" => KernelAttr::AuditSinkLog,
                        "cet_status" => KernelAttr::CetStatus,
                        _ => return Err(FsError::NotFound),
                    };
                    alloc_sysfs_inode(
                        self.fs_id,
                        dynamic_ino(10, "kernel", name),
                        SysFsKind::KernelAttrFile(attr),
                    )?
                }
            }
            SysFsKind::KernelMmDir => match name {
                "transparent_hugepage" => {
                    alloc_sysfs_inode(self.fs_id, INO_KERNEL_MM_THP, SysFsKind::KernelMmThpDir)?
                }
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::KernelMmThpDir => match name {
                "khugepaged" => alloc_sysfs_inode(
                    self.fs_id,
                    INO_KERNEL_MM_THP_KHUGEPAGED,
                    SysFsKind::KernelMmThpKhugepagedDir,
                )?,
                "enabled" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(22, "thp", name),
                    SysFsKind::ThpAttrFile(ThpAttr::Enabled),
                )?,
                "defrag" => alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(22, "thp", name),
                    SysFsKind::ThpAttrFile(ThpAttr::Defrag),
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::KernelMmThpKhugepagedDir => {
                let attr = match name {
                    "pages_collapsed" => KhugepagedAttr::PagesCollapsed,
                    "full_scans" => KhugepagedAttr::FullScans,
                    "scan_sleep_millisecs" => KhugepagedAttr::ScanSleepMillisecs,
                    "alloc_sleep_millisecs" => KhugepagedAttr::AllocSleepMillisecs,
                    "pages_to_scan" => KhugepagedAttr::PagesToScan,
                    "max_ptes_none" => KhugepagedAttr::MaxPtesNone,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(23, "khugepaged", name),
                    SysFsKind::KhugepagedAttrFile(attr),
                )?
            }
            SysFsKind::KernelSecurityDir => match name {
                "ima" => alloc_sysfs_inode(
                    self.fs_id,
                    INO_KERNEL_SECURITY_IMA,
                    SysFsKind::KernelSecurityImaDir,
                )?,
                _ => return Err(FsError::NotFound),
            },
            SysFsKind::KernelSecurityImaDir => {
                let attr = match name {
                    "policy" => ImaAttr::Policy,
                    "reference" => ImaAttr::Reference,
                    "runtime_measurements_count" => ImaAttr::RuntimeMeasurementsCount,
                    "violations" => ImaAttr::Violations,
                    "ascii_runtime_measurements" => ImaAttr::AsciiRuntimeMeasurements,
                    _ => return Err(FsError::NotFound),
                };
                alloc_sysfs_inode(
                    self.fs_id,
                    dynamic_ino(21, "ima", name),
                    SysFsKind::ImaAttrFile(attr),
                )?
            }
            SysFsKind::KernelTracingDir => return Err(FsError::NotFound),
            SysFsKind::BlockAttrFile { .. }
            | SysFsKind::NetAttrFile { .. }
            | SysFsKind::Symlink(_)
            | SysFsKind::PlatformAttrFile(_)
            | SysFsKind::CpuAttrFile(_)
            | SysFsKind::CpuSubAttrFile { .. }
            | SysFsKind::KernelAttrFile(_)
            | SysFsKind::BusDeviceAttrFile { .. }
            | SysFsKind::PowerAttrFile(_)
            | SysFsKind::NodeAttrFile(_)
            | SysFsKind::ImaAttrFile(_)
            | SysFsKind::ThpAttrFile(_)
            | SysFsKind::KhugepagedAttrFile(_) => return Err(FsError::NotDir),
        };
        Ok(child as Arc<dyn Inode>)
    }
}

fn dir_entry(name: &str, ino: u64, file_type: FileType) -> Result<DirEntry, FsError> {
    Ok(DirEntry {
        name: try_copy_str(name)?,
        ino,
        file_type,
    })
}

/// Authorize reading `/sys/kernel/audit_sink` (audit volume and loss counters).
///
/// Mirrors `audit::stats()` / `HostOperation::ReadAudit`: requires the caller
/// to belong to the initial root user namespace and hold `CAP_AUDIT_READ` (or
/// `CapRights::AUDIT_READ`), failing closed when credentials are unavailable.
fn process_has_root_audit_read_cap(proc: &kernel_core::process::Process) -> bool {
    proc.user_ns.is_root()
        && proc
            .try_credentials_read()
            .is_some_and(|creds| creds.has_cap(kernel_core::process::CAP_AUDIT_READ))
}

fn caller_can_read_audit_sink() -> bool {
    let Some(pid) = kernel_core::current_pid() else {
        return false;
    };
    let (in_root_ns, has_cap) = {
        let Some(proc_arc) = kernel_core::process::get_process(pid) else {
            return false;
        };
        let proc = proc_arc.lock();
        (
            proc.user_ns.is_root(),
            process_has_root_audit_read_cap(&proc),
        )
    };
    if !in_root_ns {
        return false;
    }
    has_cap || kernel_core::process::current_has_cap_rights(cap::CapRights::AUDIT_READ)
}

/// Authorize reading `/sys/kernel/audit_sink_log` (raw 256-byte `AUDT`/`AGAP`
/// wire frames containing unredacted cross-process syscall `args[0..7]`).
///
/// Matches `sys_audit_export`'s `unredacted_args` policy: requires the initial
/// root user namespace, `euid == 0`, `CAP_AUDIT_CONTROL`, AND either
/// `CAP_AUDIT_READ` or delegated `CapRights::AUDIT_READ`.
fn process_can_read_audit_sink_log(
    proc: &kernel_core::process::Process,
    has_audit_read_right: bool,
) -> bool {
    proc.user_ns.is_root()
        && proc.try_credentials_read().is_some_and(|creds| {
            creds.euid == 0
                && creds.has_cap(kernel_core::process::CAP_AUDIT_CONTROL)
                && (has_audit_read_right || creds.has_cap(kernel_core::process::CAP_AUDIT_READ))
        })
}

fn caller_can_read_audit_sink_log() -> bool {
    let Some(pid) = kernel_core::current_pid() else {
        return false;
    };
    let has_audit_read_right =
        kernel_core::process::current_has_cap_rights(cap::CapRights::AUDIT_READ);
    let Some(proc_arc) = kernel_core::process::get_process(pid) else {
        return false;
    };
    let proc = proc_arc.lock();
    process_can_read_audit_sink_log(&proc, has_audit_read_right)
}

fn map_durable_audit_sink_read(
    res: Result<usize, kernel_core::AuditSinkReadError>,
) -> Result<usize, FsError> {
    match res {
        Ok(n) => Ok(n),
        Err(kernel_core::AuditSinkReadError::Evicted) => Err(FsError::Overflow),
        Err(kernel_core::AuditSinkReadError::Disabled) => Ok(0),
    }
}

/// Per-open handle for `/sys/kernel/audit_sink_log` anchoring sequential file
/// offsets (`0, 32 KiB, ...`) to the sink's monotonic `base_offset` observed at
/// `open(2)` time so mid-read segment rotation returns `EOVERFLOW` instead of
/// silently skipping frames.
struct SysFsAuditLogOpenInode {
    fs_id: u64,
    ino: u64,
    start_base_offset: u64,
    _heap_charge: HeapCharge,
}

impl SysFsAuditLogOpenInode {
    fn try_new(fs_id: u64, ino: u64, start_base_offset: u64) -> Result<Arc<Self>, FsError> {
        let charge_bytes = arc_charge_bytes::<Self>().map_err(|_| FsError::NoMem)?;
        let reservation =
            try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| FsError::NoMem)?;
        let charge = reservation.commit().map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            fs_id,
            ino,
            start_base_offset,
            _heap_charge: charge,
        })
        .map_err(|_| FsError::NoMem)
    }
}

impl Inode for SysFsAuditLogOpenInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_file(&self) -> bool {
        true
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o400,
            uid: 0,
            gid: 0,
        })
    }

    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type: FileType::Regular,
            dac: DacMeta {
                perm: 0o400,
                uid: 0,
                gid: 0,
            },
        })
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o400),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if !caller_can_read_audit_sink_log() {
            return Err(FsError::PermDenied);
        }
        let abs_offset = self
            .start_base_offset
            .checked_add(offset)
            .ok_or(FsError::Overflow)?;
        map_durable_audit_sink_read(kernel_core::read_durable_audit_sink_at(abs_offset, buf))
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::ReadOnly)
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::ReadOnly);
        }
        if flags.is_path() {
            let inode: Arc<dyn Inode> = self;
            return Ok(prepared.finalize(inode, flags, true));
        }
        if !caller_can_read_audit_sink_log() {
            return Err(FsError::PermDenied);
        }
        let start_base_offset = kernel_core::durable_audit_sink_base_offset().unwrap_or(0);
        let opened: Arc<dyn Inode> =
            SysFsAuditLogOpenInode::try_new(self.fs_id, self.ino, start_base_offset)?;
        Ok(prepared.finalize(opened, flags, true))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for SysFsInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        self.is_dir_kind()
    }

    fn is_file(&self) -> bool {
        !self.is_dir_kind() && !self.is_symlink_kind()
    }

    fn is_symlink(&self) -> bool {
        self.is_symlink_kind()
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: if self.is_symlink_kind() {
                0o777
            } else if self.is_dir_kind() {
                0o755
            } else {
                self.attr_file_perm()
            },
            uid: 0,
            gid: 0,
        })
    }

    fn open_stat(&self) -> Result<OpenStat, FsError> {
        let is_symlink = self.is_symlink_kind();
        let is_dir = self.is_dir_kind();
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type: if is_symlink {
                FileType::Symlink
            } else if is_dir {
                FileType::Directory
            } else {
                FileType::Regular
            },
            dac: DacMeta {
                perm: if is_symlink {
                    0o777
                } else if is_dir {
                    0o755
                } else {
                    self.attr_file_perm()
                },
                uid: 0,
                gid: 0,
            },
        })
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let (mode, size, nlink) = if let SysFsKind::Symlink(target) = self.kind {
            (
                FileMode::new(FileType::Symlink, 0o777),
                target.len() as u64,
                1u32,
            )
        } else if self.is_dir_kind() {
            (FileMode::directory(0o755), 0u64, 2u32)
        } else {
            let mut buf = StackBuf::new();
            let sz = match self.render_file(&mut buf) {
                Ok(()) => buf.as_slice().len() as u64,
                Err(FsError::NoMem) => return Err(FsError::NoMem),
                Err(_) => 0,
            };
            (FileMode::regular(self.attr_file_perm()), sz, 1u32)
        };
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode,
            nlink,
            uid: 0,
            gid: 0,
            rdev: 0,
            size,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if let SysFsKind::Symlink(target) = self.kind {
            let bytes = target.as_bytes();
            let off = usize::try_from(offset).unwrap_or(usize::MAX);
            if off >= bytes.len() {
                return Ok(0);
            }
            let n = (bytes.len() - off).min(buf.len());
            buf[..n].copy_from_slice(&bytes[off..off + n]);
            return Ok(n);
        }
        if self.is_dir_kind() {
            return Err(FsError::IsDir);
        }
        if matches!(
            self.kind,
            SysFsKind::KernelAttrFile(KernelAttr::AuditSinkLog)
        ) {
            if !caller_can_read_audit_sink_log() {
                return Err(FsError::PermDenied);
            }
            return map_durable_audit_sink_read(kernel_core::read_durable_audit_sink_at(
                offset, buf,
            ));
        }
        let mut rendered = StackBuf::new();
        self.render_file(&mut rendered)?;
        let bytes = rendered.as_slice();
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= bytes.len() {
            return Ok(0);
        }
        let n = (bytes.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&bytes[off..off + n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        // Privileged kernel control attributes require positive host root / CAP_SYS_ADMIN.
        if !crate::dev_ioctls::caller_is_dev_admin() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        match &self.kind {
            SysFsKind::BlockAttrFile {
                dev_name,
                attr: BlockAttr::Scheduler,
            } => {
                block::set_device_scheduler(dev_name.as_str(), text).map_err(|e| match e {
                    block::BlockError::NotSupported => FsError::NotSupported,
                    block::BlockError::NotFound => FsError::NotFound,
                    _ => FsError::Invalid,
                })?;
                Ok(data.len())
            }
            SysFsKind::PowerAttrFile(PowerAttr::State) => Err(FsError::NotSupported),
            SysFsKind::CpuSubAttrFile {
                cpu_id,
                attr: CpuSubAttr::Online,
            } => {
                let hooks = kernel_core::platform_sysfs_hooks().ok_or(FsError::NotSupported)?;
                match text.trim() {
                    "1" => (hooks.cpu_up)(*cpu_id).map_err(|_| FsError::NotSupported)?,
                    "0" => (hooks.cpu_down)(*cpu_id).map_err(|_| FsError::NotSupported)?,
                    _ => return Err(FsError::Invalid),
                }
                Ok(data.len())
            }
            SysFsKind::CpuSubAttrFile {
                cpu_id: _,
                attr: CpuSubAttr::ScalingGovernor,
            } => {
                let hooks = kernel_core::platform_sysfs_hooks().ok_or(FsError::NotSupported)?;
                (hooks.set_pstate_governor)(text).map_err(|_| FsError::Invalid)?;
                Ok(data.len())
            }
            SysFsKind::ImaAttrFile(ImaAttr::Policy) => {
                let mode = match text.trim() {
                    "disabled" => lsm::ImaMode::Disabled,
                    "audit" => lsm::ImaMode::Audit,
                    "enforce" => lsm::ImaMode::Enforce,
                    _ => return Err(FsError::Invalid),
                };
                if !lsm::try_raise_ima_mode(mode) {
                    return Err(FsError::NotPermitted);
                }
                Ok(data.len())
            }
            SysFsKind::ImaAttrFile(ImaAttr::Reference) => {
                // Provision a reference SHA-256 digest bound to a stable VFS path:
                // format: "<abs_path> <64-hex-sha256>"
                let mut parts = text.split_whitespace();
                let path = parts.next().ok_or(FsError::Invalid)?;
                let hex = parts.next().ok_or(FsError::Invalid)?;
                if !path.starts_with('/') || hex.len() != 64 || parts.next().is_some() {
                    return Err(FsError::Invalid);
                }
                let bytes = hex.as_bytes();
                let mut digest = [0u8; 32];
                for (i, slot) in digest.iter_mut().enumerate() {
                    let hi = match bytes[i * 2] {
                        b'0'..=b'9' => bytes[i * 2] - b'0',
                        b'a'..=b'f' => bytes[i * 2] - b'a' + 10,
                        b'A'..=b'F' => bytes[i * 2] - b'A' + 10,
                        _ => return Err(FsError::Invalid),
                    };
                    let lo = match bytes[i * 2 + 1] {
                        b'0'..=b'9' => bytes[i * 2 + 1] - b'0',
                        b'a'..=b'f' => bytes[i * 2 + 1] - b'a' + 10,
                        b'A'..=b'F' => bytes[i * 2 + 1] - b'A' + 10,
                        _ => return Err(FsError::Invalid),
                    };
                    *slot = (hi << 4) | lo;
                }
                lsm::register_reference_hash(lsm::hash_ima_path(path), digest)
                    .map_err(|_| FsError::NoSpace)?;
                Ok(data.len())
            }
            SysFsKind::ThpAttrFile(ThpAttr::Enabled) => {
                let mode = mm::thp::ThpEnabledMode::parse_sysfs(text).ok_or(FsError::Invalid)?;
                mm::thp::set_thp_enabled_mode(mode);
                if mode != mm::thp::ThpEnabledMode::Never {
                    kernel_core::khugepaged::wake_khugepaged();
                }
                Ok(data.len())
            }
            SysFsKind::ThpAttrFile(ThpAttr::Defrag) => {
                let mode = mm::thp::ThpDefragMode::parse_sysfs(text).ok_or(FsError::Invalid)?;
                mm::thp::set_thp_defrag_mode(mode);
                Ok(data.len())
            }
            SysFsKind::KhugepagedAttrFile(KhugepagedAttr::ScanSleepMillisecs) => {
                let ms: u64 = text.trim().parse().map_err(|_| FsError::Invalid)?;
                mm::thp::set_khugepaged_scan_sleep_ms(ms).map_err(|_| FsError::Invalid)?;
                kernel_core::khugepaged::wake_khugepaged();
                Ok(data.len())
            }
            SysFsKind::KhugepagedAttrFile(KhugepagedAttr::AllocSleepMillisecs) => {
                let ms: u64 = text.trim().parse().map_err(|_| FsError::Invalid)?;
                mm::thp::set_khugepaged_alloc_sleep_ms(ms).map_err(|_| FsError::Invalid)?;
                Ok(data.len())
            }
            SysFsKind::KhugepagedAttrFile(KhugepagedAttr::PagesToScan) => {
                let pages: usize = text.trim().parse().map_err(|_| FsError::Invalid)?;
                mm::thp::set_khugepaged_pages_to_scan(pages).map_err(|_| FsError::Invalid)?;
                Ok(data.len())
            }
            SysFsKind::KhugepagedAttrFile(KhugepagedAttr::MaxPtesNone) => {
                let max_none: usize = text.trim().parse().map_err(|_| FsError::Invalid)?;
                mm::thp::set_khugepaged_max_ptes_none(max_none).map_err(|_| FsError::Invalid)?;
                Ok(data.len())
            }
            _ => Err(FsError::ReadOnly),
        }
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn setattr(&self, _attr: &SetAttr, _context: &MutationContext<'_>) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn fallocate(&self, _mode: i32, _offset: u64, _len: u64) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn append_write(&self, data: &[u8]) -> Result<(usize, u64), FsError> {
        if !self.is_writable_attr() {
            return Err(FsError::ReadOnly);
        }
        let written = self.write_at(0, data)?;
        Ok((written, written as u64))
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match &self.kind {
            SysFsKind::Root => {
                const ENTRIES: &[(&str, u64)] = &[
                    ("block", INO_BLOCK),
                    ("bus", INO_BUS),
                    ("class", INO_CLASS),
                    ("dev", INO_DEV),
                    ("devices", INO_DEVICES),
                    ("fs", INO_FS),
                    ("kernel", INO_KERNEL),
                    ("power", INO_POWER),
                ];
                let Some(&(name, ino)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, ino, FileType::Directory)?,
                )))
            }
            SysFsKind::BusDir => {
                const ENTRIES: &[&str] = &["i2c", "pci", "platform", "usb", "virtio"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(12, "bus", name), FileType::Directory)?,
                )))
            }
            SysFsKind::BusTypeDir(bus_ty) => {
                if offset == 0 {
                    Ok(Some((
                        1,
                        dir_entry(
                            "devices",
                            dynamic_ino(13, bus_ty.as_str(), "devices"),
                            FileType::Directory,
                        )?,
                    )))
                } else {
                    Ok(None)
                }
            }
            SysFsKind::BusDevicesDir(dir) => {
                let Some(name) = dir.name_at(offset)? else {
                    return Ok(None);
                };
                let len = name.iter().position(|&b| b == 0).unwrap_or(name.len());
                let name = core::str::from_utf8(&name[..len]).map_err(|_| FsError::Invalid)?;
                Ok(Some((
                    offset + 1,
                    dir_entry(
                        name,
                        dynamic_ino(130, dir.bus.as_str(), name),
                        FileType::Directory,
                    )?,
                )))
            }
            SysFsKind::BusDeviceDir { bus, dev_id } => {
                let exists = {
                    let reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
                    reg.devices()
                        .iter()
                        .any(|d| d.bus == *bus && d.dev_id == *dev_id)
                };
                if !exists {
                    return Err(FsError::NotFound);
                }
                let Some(&(name, attr)) = BusDeviceAttr::ALL.get(offset) else {
                    return Ok(None);
                };
                let mut sb = StackBuf::new();
                let _ = write!(sb, "{}:{}", dev_id, attr.as_str());
                let key = core::str::from_utf8(sb.as_slice()).unwrap_or(name);
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(131, bus.as_str(), key), FileType::Regular)?,
                )))
            }
            SysFsKind::PowerDir => {
                if offset == 0 {
                    Ok(Some((
                        1,
                        dir_entry(
                            "state",
                            dynamic_ino(14, "power", "state"),
                            FileType::Regular,
                        )?,
                    )))
                } else {
                    Ok(None)
                }
            }
            SysFsKind::FsDir => match offset {
                0 => Ok(Some((
                    1,
                    dir_entry("bpf", INO_FS_BPF, FileType::Directory)?,
                ))),
                1 => Ok(Some((
                    2,
                    dir_entry("cgroup", INO_FS_CGROUP, FileType::Directory)?,
                ))),
                _ => Ok(None),
            },
            SysFsKind::FsCgroupDir | SysFsKind::FsBpfDir | SysFsKind::KernelTracingDir => Ok(None),
            SysFsKind::BlockDir => block_dir::read(&block::BLOCK_REGISTRY, None, offset),
            SysFsKind::BlockDiskDir { disk } => {
                block_dir::read(&block::BLOCK_REGISTRY, Some(disk.as_str()), offset)
            }
            SysFsKind::BlockQueueDir { disk } => {
                const ENTRIES: &[&str] = &[
                    "logical_block_size",
                    "max_sectors_kb",
                    "nr_requests",
                    "physical_block_size",
                    "scheduler",
                ];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(5, disk.as_str(), name), FileType::Regular)?,
                )))
            }
            SysFsKind::BlockPartDir { disk: _, part } => {
                const ENTRIES: &[&str] = &["dev", "partition", "ro", "size", "start"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(6, part.as_str(), name), FileType::Regular)?,
                )))
            }
            SysFsKind::ClassDir => {
                const ENTRIES: &[(&str, u64)] = &[
                    ("drm", INO_CLASS_DRM),
                    ("graphics", INO_CLASS_GRAPHICS),
                    ("input", INO_CLASS_INPUT),
                    ("net", INO_CLASS_NET),
                ];
                let Some(&(name, ino)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, ino, FileType::Directory)?,
                )))
            }
            SysFsKind::ClassDrmDir => {
                const ENTRIES: &[&str] = &["card0", "renderD128"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(25, "class_drm", name), FileType::Symlink)?,
                )))
            }
            SysFsKind::ClassGraphicsDir => {
                if offset == 0 {
                    Ok(Some((
                        1,
                        dir_entry(
                            "fb0",
                            dynamic_ino(25, "class_graphics", "fb0"),
                            FileType::Symlink,
                        )?,
                    )))
                } else {
                    Ok(None)
                }
            }
            SysFsKind::ClassInputDir => {
                const ENTRIES: &[&str] = &["event0", "event1"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(
                        name,
                        dynamic_ino(25, "class_input", name),
                        FileType::Symlink,
                    )?,
                )))
            }
            SysFsKind::DevDir => {
                if offset == 0 {
                    Ok(Some((
                        1,
                        dir_entry("char", INO_DEV_CHAR, FileType::Directory)?,
                    )))
                } else {
                    Ok(None)
                }
            }
            SysFsKind::DevCharDir => {
                const ENTRIES: &[&str] = &["13:64", "13:65", "226:0", "226:128", "29:0"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(28, "dev_char", name), FileType::Symlink)?,
                )))
            }
            SysFsKind::ClassNetDir {
                pinned_net_ns,
                listing,
            } => {
                let net_ns = pinned_net_ns
                    .as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(net_namespace::current_or_root_net_ns);
                if offset == 0 && listing.persistent.is_none() {
                    listing.reset();
                }
                let Some(iface) = listing.name_at(&net_ns, offset)? else {
                    return Ok(None);
                };
                let name = iface.as_str();
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(7, name, ""), FileType::Directory)?,
                )))
            }
            SysFsKind::NetIfaceDir { iface, .. } => {
                const ENTRIES: &[&str] =
                    &["address", "flags", "ifindex", "mtu", "operstate", "type"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(
                        name,
                        dynamic_ino(8, iface.as_str(), name),
                        FileType::Regular,
                    )?,
                )))
            }
            SysFsKind::DevicesDir => {
                const ENTRIES: &[(&str, u64)] = &[
                    ("platform", INO_DEVICES_PLATFORM),
                    ("system", INO_DEVICES_SYSTEM),
                ];
                let Some(&(name, ino)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, ino, FileType::Directory)?,
                )))
            }
            SysFsKind::PlatformDir(pdir) => {
                let entries: &[(&str, u64, FileType)] = match pdir {
                    PlatformDirKind::Root => &[
                        ("i8042", PlatformDirKind::I8042.ino(), FileType::Directory),
                        (
                            "simple-framebuffer.0",
                            PlatformDirKind::SimpleFb.ino(),
                            FileType::Directory,
                        ),
                    ],
                    PlatformDirKind::SimpleFb => &[
                        (
                            "drm",
                            PlatformDirKind::SimpleFbDrm.ino(),
                            FileType::Directory,
                        ),
                        (
                            "graphics",
                            PlatformDirKind::SimpleFbGraphics.ino(),
                            FileType::Directory,
                        ),
                        (
                            "subsystem",
                            dynamic_ino(27, "simple-fb", "subsystem"),
                            FileType::Symlink,
                        ),
                        (
                            "uevent",
                            dynamic_ino(26, "simple-fb", "uevent"),
                            FileType::Regular,
                        ),
                    ],
                    PlatformDirKind::SimpleFbGraphics => &[(
                        "fb0",
                        PlatformDirKind::SimpleFbFb0.ino(),
                        FileType::Directory,
                    )],
                    PlatformDirKind::SimpleFbFb0 => &[
                        (
                            "bits_per_pixel",
                            dynamic_ino(26, "fb0", "bits_per_pixel"),
                            FileType::Regular,
                        ),
                        ("dev", dynamic_ino(26, "fb0", "dev"), FileType::Regular),
                        (
                            "device",
                            dynamic_ino(27, "fb0", "device"),
                            FileType::Symlink,
                        ),
                        ("name", dynamic_ino(26, "fb0", "name"), FileType::Regular),
                        (
                            "stride",
                            dynamic_ino(26, "fb0", "stride"),
                            FileType::Regular,
                        ),
                        (
                            "subsystem",
                            dynamic_ino(27, "fb0", "subsystem"),
                            FileType::Symlink,
                        ),
                        (
                            "uevent",
                            dynamic_ino(26, "fb0", "uevent"),
                            FileType::Regular,
                        ),
                        (
                            "virtual_size",
                            dynamic_ino(26, "fb0", "virtual_size"),
                            FileType::Regular,
                        ),
                    ],
                    PlatformDirKind::SimpleFbDrm => &[
                        (
                            "card0",
                            PlatformDirKind::SimpleFbCard0.ino(),
                            FileType::Directory,
                        ),
                        (
                            "renderD128",
                            PlatformDirKind::SimpleFbRenderD128.ino(),
                            FileType::Directory,
                        ),
                    ],
                    PlatformDirKind::SimpleFbCard0 => &[
                        ("dev", dynamic_ino(26, "card0", "dev"), FileType::Regular),
                        (
                            "device",
                            dynamic_ino(27, "card0", "device"),
                            FileType::Symlink,
                        ),
                        (
                            "subsystem",
                            dynamic_ino(27, "card0", "subsystem"),
                            FileType::Symlink,
                        ),
                        (
                            "uevent",
                            dynamic_ino(26, "card0", "uevent"),
                            FileType::Regular,
                        ),
                    ],
                    PlatformDirKind::SimpleFbRenderD128 => &[
                        (
                            "dev",
                            dynamic_ino(26, "renderD128", "dev"),
                            FileType::Regular,
                        ),
                        (
                            "device",
                            dynamic_ino(27, "renderD128", "device"),
                            FileType::Symlink,
                        ),
                        (
                            "subsystem",
                            dynamic_ino(27, "renderD128", "subsystem"),
                            FileType::Symlink,
                        ),
                        (
                            "uevent",
                            dynamic_ino(26, "renderD128", "uevent"),
                            FileType::Regular,
                        ),
                    ],
                    PlatformDirKind::I8042 => &[
                        ("serio0", PlatformDirKind::Serio0.ino(), FileType::Directory),
                        ("serio1", PlatformDirKind::Serio1.ino(), FileType::Directory),
                        (
                            "subsystem",
                            dynamic_ino(27, "i8042", "subsystem"),
                            FileType::Symlink,
                        ),
                    ],
                    PlatformDirKind::Serio0 => &[(
                        "input",
                        PlatformDirKind::Serio0Input.ino(),
                        FileType::Directory,
                    )],
                    PlatformDirKind::Serio0Input => {
                        &[("input0", PlatformDirKind::Input0.ino(), FileType::Directory)]
                    }
                    PlatformDirKind::Input0 => &[
                        ("event0", PlatformDirKind::Event0.ino(), FileType::Directory),
                        ("name", dynamic_ino(26, "input0", "name"), FileType::Regular),
                    ],
                    PlatformDirKind::Event0 => &[
                        ("dev", dynamic_ino(26, "event0", "dev"), FileType::Regular),
                        (
                            "subsystem",
                            dynamic_ino(27, "event0", "subsystem"),
                            FileType::Symlink,
                        ),
                        (
                            "uevent",
                            dynamic_ino(26, "event0", "uevent"),
                            FileType::Regular,
                        ),
                    ],
                    PlatformDirKind::Serio1 => &[(
                        "input",
                        PlatformDirKind::Serio1Input.ino(),
                        FileType::Directory,
                    )],
                    PlatformDirKind::Serio1Input => {
                        &[("input1", PlatformDirKind::Input1.ino(), FileType::Directory)]
                    }
                    PlatformDirKind::Input1 => &[
                        ("event1", PlatformDirKind::Event1.ino(), FileType::Directory),
                        ("name", dynamic_ino(26, "input1", "name"), FileType::Regular),
                    ],
                    PlatformDirKind::Event1 => &[
                        ("dev", dynamic_ino(26, "event1", "dev"), FileType::Regular),
                        (
                            "subsystem",
                            dynamic_ino(27, "event1", "subsystem"),
                            FileType::Symlink,
                        ),
                        (
                            "uevent",
                            dynamic_ino(26, "event1", "uevent"),
                            FileType::Regular,
                        ),
                    ],
                };
                let Some(&(name, ino, ftype)) = entries.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((offset + 1, dir_entry(name, ino, ftype)?)))
            }
            SysFsKind::DevicesSystemDir => {
                const ENTRIES: &[(&str, u64)] = &[
                    ("cpu", INO_DEVICES_SYSTEM_CPU),
                    ("node", INO_DEVICES_SYSTEM_NODE),
                ];
                let Some(&(name, ino)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, ino, FileType::Directory)?,
                )))
            }
            SysFsKind::DevicesSystemCpuDir => {
                const ATTRS: &[&str] = &["online", "possible", "present"];
                if let Some(&name) = ATTRS.get(offset) {
                    return Ok(Some((
                        offset + 1,
                        dir_entry(name, dynamic_ino(9, "cpu", name), FileType::Regular)?,
                    )));
                }

                // Use CPU IDs as directory cookies so gaps in the mask are stable.
                // Enumerate present (not merely online) CPUs so offline CPUs keep
                // their `/sys/devices/system/cpu/cpuN/online` hotplug control.
                let first = offset - ATTRS.len();
                if first >= kernel_core::MAX_CPUS {
                    return Ok(None);
                }
                let remaining = kernel_core::present_cpu_mask() & (u64::MAX << first);
                if remaining == 0 {
                    return Ok(None);
                }
                let cpu = remaining.trailing_zeros() as usize;
                let mut buf = StackBuf::new();
                let _ = write!(buf, "cpu{}", cpu);
                let name = core::str::from_utf8(buf.as_slice()).map_err(|_| FsError::Invalid)?;
                Ok(Some((
                    ATTRS.len() + cpu + 1,
                    dir_entry(name, cpu_unit_ino(cpu)?, FileType::Directory)?,
                )))
            }
            SysFsKind::CpuUnitDir(cpu_id) => {
                const ENTRIES: &[(&str, FileType, u64)] = &[
                    ("cpufreq", FileType::Directory, 16),
                    ("online", FileType::Regular, 15),
                ];
                let Some(&(name, ftype, tag)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, cpu_sub_ino(tag, *cpu_id, name)?, ftype)?,
                )))
            }
            SysFsKind::CpuFreqDir(cpu_id) => {
                const ENTRIES: &[&str] = &[
                    "scaling_available_governors",
                    "scaling_cur_freq",
                    "scaling_governor",
                ];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, cpu_sub_ino(17, *cpu_id, name)?, FileType::Regular)?,
                )))
            }
            SysFsKind::DevicesSystemNodeDir => {
                const STATIC_ENTRIES: &[&str] = &["online", "possible"];
                if let Some(&name) = STATIC_ENTRIES.get(offset) {
                    return Ok(Some((
                        offset + 1,
                        dir_entry(name, dynamic_ino(19, "node", name), FileType::Regular)?,
                    )));
                }
                let node_idx = offset - STATIC_ENTRIES.len();
                let mut rem = mm::numa::online_nodes_mask();
                let mut seen = 0usize;
                while rem != 0 {
                    let nid = rem.trailing_zeros() as u16;
                    rem &= rem - 1;
                    if seen == node_idx {
                        let mut sb = StackBuf::new();
                        let _ = write!(sb, "node{}", nid);
                        let name = core::str::from_utf8(sb.as_slice()).unwrap_or("node0");
                        let ino = dynamic_ino(18, "node", name);
                        return Ok(Some((
                            offset + 1,
                            dir_entry(name, ino, FileType::Directory)?,
                        )));
                    }
                    seen += 1;
                }
                Ok(None)
            }
            SysFsKind::NodeUnitDir(nid) => {
                const ENTRIES: &[&str] = &["cpulist", "distance", "meminfo", "numastat"];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                let mut sb = StackBuf::new();
                let _ = write!(sb, "node{}", nid);
                let node_key = core::str::from_utf8(sb.as_slice()).unwrap_or("node0");
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(20, node_key, name), FileType::Regular)?,
                )))
            }
            SysFsKind::KernelDir => {
                const ENTRIES: &[(&str, u64, FileType)] = &[
                    ("audit_sink", 0, FileType::Regular),
                    ("audit_sink_log", 0, FileType::Regular),
                    ("cet_status", 0, FileType::Regular),
                    ("mm", INO_KERNEL_MM, FileType::Directory),
                    ("osrelease", 0, FileType::Regular),
                    ("ostype", 0, FileType::Regular),
                    ("security", INO_KERNEL_SECURITY, FileType::Directory),
                    ("tracing", INO_KERNEL_TRACING, FileType::Directory),
                    ("version", 0, FileType::Regular),
                ];
                let Some(&(name, fixed_ino, ftype)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                let ino = if fixed_ino != 0 {
                    fixed_ino
                } else {
                    dynamic_ino(10, "kernel", name)
                };
                Ok(Some((offset + 1, dir_entry(name, ino, ftype)?)))
            }
            SysFsKind::KernelSecurityDir => {
                if offset == 0 {
                    Ok(Some((
                        1,
                        dir_entry("ima", INO_KERNEL_SECURITY_IMA, FileType::Directory)?,
                    )))
                } else {
                    Ok(None)
                }
            }
            SysFsKind::KernelSecurityImaDir => {
                const ENTRIES: &[&str] = &[
                    "ascii_runtime_measurements",
                    "policy",
                    "reference",
                    "runtime_measurements_count",
                    "violations",
                ];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(21, "ima", name), FileType::Regular)?,
                )))
            }
            SysFsKind::KernelMmDir => {
                if offset == 0 {
                    Ok(Some((
                        1,
                        dir_entry(
                            "transparent_hugepage",
                            INO_KERNEL_MM_THP,
                            FileType::Directory,
                        )?,
                    )))
                } else {
                    Ok(None)
                }
            }
            SysFsKind::KernelMmThpDir => {
                const ENTRIES: &[(&str, u64, FileType)] = &[
                    ("defrag", 0, FileType::Regular),
                    ("enabled", 0, FileType::Regular),
                    (
                        "khugepaged",
                        INO_KERNEL_MM_THP_KHUGEPAGED,
                        FileType::Directory,
                    ),
                ];
                let Some(&(name, fixed_ino, ftype)) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                let ino = if fixed_ino != 0 {
                    fixed_ino
                } else {
                    dynamic_ino(22, "thp", name)
                };
                Ok(Some((offset + 1, dir_entry(name, ino, ftype)?)))
            }
            SysFsKind::KernelMmThpKhugepagedDir => {
                const ENTRIES: &[&str] = &[
                    "alloc_sleep_millisecs",
                    "full_scans",
                    "max_ptes_none",
                    "pages_collapsed",
                    "pages_to_scan",
                    "scan_sleep_millisecs",
                ];
                let Some(&name) = ENTRIES.get(offset) else {
                    return Ok(None);
                };
                Ok(Some((
                    offset + 1,
                    dir_entry(name, dynamic_ino(23, "khugepaged", name), FileType::Regular)?,
                )))
            }
            _ => Err(FsError::NotDir),
        }
    }

    fn open_dir_scan(&self, pin: &Arc<dyn Inode>) -> Result<Arc<dyn Inode>, FsError> {
        let SysFsKind::ClassNetDir {
            pinned_net_ns,
            listing,
        } = &self.kind
        else {
            return Ok(Arc::clone(pin));
        };
        Ok(alloc_sysfs_inode(
            self.fs_id,
            self.ino,
            SysFsKind::ClassNetDir {
                pinned_net_ns: pinned_net_ns.clone(),
                listing: NetDirListing {
                    persistent: Some(Arc::clone(listing.persistent.as_ref().unwrap_or(pin))),
                    ..NetDirListing::default()
                },
            },
        )?)
    }

    fn persistent_inode(&self) -> Option<Arc<dyn Inode>> {
        match &self.kind {
            SysFsKind::ClassNetDir { listing, .. } => listing.persistent.clone(),
            _ => None,
        }
    }

    fn has_dir_read_cache(&self) -> bool {
        matches!(self.kind, SysFsKind::ClassNetDir { .. })
    }

    fn on_dir_seek(&self) {
        if let SysFsKind::ClassNetDir { listing, .. } = &self.kind {
            listing.reset();
        }
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            if !self.is_writable_attr() {
                return Err(if self.is_dir_kind() {
                    FsError::IsDir
                } else {
                    FsError::ReadOnly
                });
            }
            if !crate::dev_ioctls::caller_is_dev_admin() {
                return Err(FsError::PermDenied);
            }
        }
        if flags.allows_readdir() && matches!(self.kind, SysFsKind::ClassNetDir { .. }) {
            let pin: Arc<dyn Inode> = self;
            let view = pin.open_dir_scan(&pin)?;
            return Ok(prepared.finalize(view, flags, false));
        }
        if !flags.is_path()
            && matches!(
                self.kind,
                SysFsKind::KernelAttrFile(KernelAttr::AuditSinkLog)
            )
        {
            if !caller_can_read_audit_sink_log() {
                return Err(FsError::PermDenied);
            }
            let start_base_offset = kernel_core::durable_audit_sink_base_offset().unwrap_or(0);
            let opened: Arc<dyn Inode> =
                SysFsAuditLogOpenInode::try_new(self.fs_id, self.ino, start_base_offset)?;
            return Ok(prepared.finalize(opened, flags, true));
        }
        let seekable = !self.is_dir_kind() && !self.is_symlink_kind();
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, seekable))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_to_string(inode: &Arc<dyn Inode>) -> String {
        let mut buf = [0u8; 256];
        let n = inode.read_at(0, &mut buf).expect("read sysfs file");
        let text = core::str::from_utf8(&buf[..n]).expect("utf8");
        try_copy_str(text).expect("copy test string")
    }

    fn net_dir(fs: &Arc<SysFs>) -> Arc<dyn Inode> {
        let class = fs.lookup(&fs.root_inode(), "class").unwrap();
        fs.lookup(&class, "net").unwrap()
    }

    fn open_net_dir(fs: &Arc<SysFs>, path: &Arc<dyn Inode>) -> FileDescriptor {
        let prepared = PreparedFileHandle::try_new()
            .unwrap()
            .bind_filesystem(fs.clone());
        path.clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepared)
            .unwrap()
    }

    #[cfg(feature = "host_harness")]
    #[test]
    fn sysfs_net_reuses_one_listing_across_short_reads_retries_and_eof() {
        use crate::allocation_probe;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = net_namespace::clone_net_namespace(net_namespace::root_net_namespace()).unwrap();
        let id = ns.id().raw();
        for i in 0..16 {
            net::veth::create_veth_pair(id, &alloc::format!("a{i}"), id, &alloc::format!("b{i}"))
                .unwrap();
        }
        net::bridge::create_bridge(id, "br0").unwrap();
        net::tuntap::attach_or_create_tuntap(id, "tun0", net::tuntap::IFF_TUN).unwrap();
        let expected = net_namespace::list_netns_sysfs_ifaces(&ns).unwrap();
        assert_eq!(expected.len(), 35);
        let fs = SysFs::try_new_for_net_ns(ns).unwrap();
        let path = net_dir(&fs);
        let fd = open_net_dir(&fs, &path);
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();
        let view = &fh.inode;
        assert!(Arc::ptr_eq(&view.persistent_inode().unwrap(), &path));

        // Fail snapshot construction after copying the loopback name. A retry
        // must see the full listing, never a partially published prefix.
        allocation_probe::fail_allocations_from(1);
        let failed = view.readdir(0);
        assert!(allocation_probe::finish_failure());
        assert!(matches!(failed, Err(FsError::NoMem)));
        assert_eq!(view.readdir(0).unwrap().unwrap().1.name, "lo");

        let mut cookie = 0;
        for iface in &expected {
            // A short buffer can inspect an entry and retry the same cookie
            // on the next getdents call, including a failed copyout at zero.
            for _ in 0..2 {
                allocation_probe::begin_counting();
                let result = view.readdir_for_caller(cookie, (0, 0, 0));
                let allocations = allocation_probe::end_counting();
                let (next, entry) = result.unwrap().unwrap();
                assert_eq!(allocations, 1, "only the returned name may allocate");
                assert_eq!(next, cookie.checked_add(1).unwrap());
                assert_eq!(entry.name, iface.name);
                assert_eq!(entry.file_type, FileType::Directory);
                assert_eq!(entry.ino, fs.lookup(&path, &entry.name).unwrap().ino());
                view.on_readdir_syscall_done();
            }
            cookie = cookie.checked_add(1).unwrap();
        }
        for off in [cookie, cookie, usize::MAX] {
            allocation_probe::begin_counting();
            let result = view.readdir(off);
            assert_eq!(allocation_probe::end_counting(), 0);
            assert!(result.unwrap().is_none());
        }
    }

    #[test]
    fn sysfs_net_open_scan_and_seek_isolate_hotplug_and_namespace_changes() {
        use crate::types::SeekWhence;
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = net_namespace::clone_net_namespace(net_namespace::root_net_namespace()).unwrap();
        let other =
            net_namespace::clone_net_namespace(net_namespace::root_net_namespace()).unwrap();
        let id = ns.id().raw();
        let peer_id = other.id().raw();
        let old_name = "eth0123456789ab";
        let (a, _) = net::veth::create_veth_pair(id, old_name, peer_id, "peer0").unwrap();
        let parent = net::veth::lookup_veth_by_index(id, a).unwrap();
        net::vlan::create_vlan(id, "dev.42", a, 42, parent.mac, parent.mtu).unwrap();
        let fs = SysFs::try_new_for_net_ns(ns).unwrap();
        let path = net_dir(&fs);
        let fd = open_net_dir(&fs, &path);
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap();
        let scan = path.open_dir_scan(&path).unwrap();
        for view in [&fh.inode, &scan] {
            let (next, lo) = view.readdir(0).unwrap().unwrap();
            assert_eq!((next, lo.name.as_str()), (1, "lo"));
        }
        drop(net::veth::delete_veth_link(id, a).unwrap());
        net::veth::create_veth_pair(id, "replacement", peer_id, "peer1").unwrap();
        assert!(matches!(fs.lookup(&path, old_name), Err(FsError::NotFound)));
        assert!(matches!(fs.lookup(&path, "peer1"), Err(FsError::NotFound)));
        let reopened = open_net_dir(&fs, &path);
        let current = &reopened
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .unwrap()
            .inode;
        assert_eq!(current.readdir(1).unwrap().unwrap().1.name, "replacement");
        assert!(current.readdir(2).unwrap().is_none());
        assert_eq!(fh.seek(0, SeekWhence::Cur), Ok(0));
        for view in [&fh.inode, &scan] {
            assert_eq!(view.readdir(1).unwrap().unwrap().1.name, old_name);
            assert_eq!(view.readdir(2).unwrap().unwrap().1.name, "dev.42");
            assert!(view.readdir(3).unwrap().is_none());
        }
        assert_eq!(fh.seek(0, SeekWhence::Set), Ok(0));
        assert_eq!(fh.inode.readdir(0).unwrap().unwrap().1.name, "lo");
        assert_eq!(fh.inode.readdir(1).unwrap().unwrap().1.name, "replacement");
        assert!(fh.inode.readdir(2).unwrap().is_none());
        assert_eq!(scan.readdir(1).unwrap().unwrap().1.name, old_name);

        // Simulate a shared description previously read in another namespace
        // without changing the process-global current task in hosted tests.
        let dynamic = net_dir(&SysFs::try_new().unwrap());
        let view = dynamic.open_dir_scan(&dynamic).unwrap();
        let node = view.as_any().downcast_ref::<SysFsInode>().unwrap();
        let SysFsKind::ClassNetDir { listing, .. } = &node.kind else {
            unreachable!()
        };
        assert_eq!(
            listing.name_at(&other, 1).unwrap().unwrap().as_str(),
            "peer1"
        );
        let caller = net_namespace::current_or_root_net_ns();
        let visible = net_namespace::list_netns_sysfs_ifaces(&caller).unwrap();
        let resumed = view.readdir(1).unwrap().map(|(_, entry)| entry.name);
        assert_eq!(resumed.as_deref(), visible.get(1).map(|i| i.name.as_str()));
    }

    #[test]
    fn sysfs_exposes_kernel_cpu_net_and_cgroup_mountpoint() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");
        assert_eq!(fs.fs_type(), "sysfs");
        let root = fs.root_inode();

        // /sys/kernel/ostype
        let kernel_dir = fs.lookup(&root, "kernel").expect("kernel dir");
        let ostype = fs.lookup(&kernel_dir, "ostype").expect("ostype");
        assert_eq!(read_to_string(&ostype), "Linux\n");

        // /sys/fs/cgroup exists as a directory mountpoint
        let fs_dir = fs.lookup(&root, "fs").expect("fs dir");
        let cgroup_dir = fs.lookup(&fs_dir, "cgroup").expect("cgroup dir");
        assert!(cgroup_dir.stat().unwrap().mode.is_dir());

        // /sys/devices/system/cpu/online
        let dev_dir = fs.lookup(&root, "devices").expect("devices");
        let sys_dir = fs.lookup(&dev_dir, "system").expect("system");
        let cpu_dir = fs.lookup(&sys_dir, "cpu").expect("cpu");
        let online = fs.lookup(&cpu_dir, "online").expect("online");
        assert!(!read_to_string(&online).is_empty());

        // /sys/class/net/lo/{ifindex,operstate}
        let class_dir = fs.lookup(&root, "class").expect("class");
        let net_dir = fs.lookup(&class_dir, "net").expect("net");
        let lo_dir = fs.lookup(&net_dir, "lo").expect("lo");
        let lo_idx = fs.lookup(&lo_dir, "ifindex").expect("ifindex");
        assert_eq!(read_to_string(&lo_idx), "1\n");
        let lo_state = fs.lookup(&lo_dir, "operstate").expect("operstate");
        assert_eq!(read_to_string(&lo_state), "up\n");

        // /sys/class/{graphics/fb0,drm/card0,input/{event0,event1}} symlinks & platform targets
        let gfx_dir = fs.lookup(&class_dir, "graphics").expect("graphics");
        let fb0_link = fs.lookup(&gfx_dir, "fb0").expect("fb0 symlink");
        assert!(fb0_link.is_symlink());
        assert_eq!(
            read_to_string(&fb0_link),
            "../../devices/platform/simple-framebuffer.0/graphics/fb0"
        );
        let drm_dir = fs.lookup(&class_dir, "drm").expect("drm");
        let card0_link = fs.lookup(&drm_dir, "card0").expect("card0 symlink");
        assert!(card0_link.is_symlink());
        let input_dir = fs.lookup(&class_dir, "input").expect("input");
        assert!(fs
            .lookup(&input_dir, "event0")
            .expect("event0")
            .is_symlink());
        assert!(fs
            .lookup(&input_dir, "event1")
            .expect("event1")
            .is_symlink());
        let plat_dir = fs.lookup(&dev_dir, "platform").expect("platform");
        let sfb_dir = fs
            .lookup(&plat_dir, "simple-framebuffer.0")
            .expect("simple-fb");
        let sfb_gfx = fs.lookup(&sfb_dir, "graphics").expect("sfb graphics");
        let sfb_fb0 = fs.lookup(&sfb_gfx, "fb0").expect("sfb fb0");
        assert_eq!(
            read_to_string(&fs.lookup(&sfb_fb0, "dev").unwrap()),
            "29:0\n"
        );

        // Read-only enforcement
        assert_eq!(ostype.write_at(0, b"nope"), Err(FsError::ReadOnly));
    }

    #[test]
    fn sysfs_exposes_bus_power_numa_ima_and_audit_controls() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");
        let root = fs.root_inode();

        // /sys/bus/{pci,usb,virtio,platform,i2c}/devices must be Linux-compatible
        // directories (so libpci / Chromium / Electron opendir("/sys/bus/pci/devices")
        // succeeds instead of failing with ENOTDIR).
        let bus_dir = fs.lookup(&root, "bus").expect("bus dir");
        for bus_name in ["pci", "usb", "virtio", "platform", "i2c"] {
            let sub = fs.lookup(&bus_dir, bus_name).expect("bus subdir");
            let devs = fs.lookup(&sub, "devices").expect("bus devices");
            assert_eq!(
                devs.stat().expect("stat").mode.file_type,
                FileType::Directory
            );
            let _ = devs.readdir(0).expect("readdir bus devices");
        }
        // Verify registered PCI device entries expose Linux sysfs attributes
        // and normalize short BB:DD.F devpaths to DDDD:BB:DD.F for libpci.
        let pci_id = {
            let mut reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
            reg.register_device(
                drivers::bus::BusType::Pci,
                0x1234,
                0x1111,
                0x030000,
                "/devices/pci/00:02.0",
            )
        };
        let pci_dir = fs.lookup(&bus_dir, "pci").expect("pci dir");
        let pci_devs = fs.lookup(&pci_dir, "devices").expect("pci devices");
        let pci_dev = fs
            .lookup(&pci_devs, "0000:00:02.0")
            .expect("registered pci device dir");
        assert_eq!(
            pci_dev.stat().expect("pci dev stat").mode.file_type,
            FileType::Directory
        );
        assert_eq!(
            read_to_string(&fs.lookup(&pci_dev, "vendor").expect("vendor")),
            "0x1234\n"
        );
        assert_eq!(
            read_to_string(&fs.lookup(&pci_dev, "device").expect("device")),
            "0x1111\n"
        );
        assert_eq!(
            read_to_string(&fs.lookup(&pci_dev, "class").expect("class")),
            "0x030000\n"
        );
        assert!(
            read_to_string(&fs.lookup(&pci_dev, "uevent").expect("uevent"))
                .contains("PCI_ID=1234:1111")
        );
        let cfg_inode = fs.lookup(&pci_dev, "config").expect("config");
        let mut cfg_buf = [0u8; 64];
        assert_eq!(cfg_inode.read_at(0, &mut cfg_buf).expect("read config"), 64);
        assert_eq!(u16::from_le_bytes([cfg_buf[0], cfg_buf[1]]), 0x1234);
        assert_eq!(u16::from_le_bytes([cfg_buf[2], cfg_buf[3]]), 0x1111);
        assert!(pci_id > 0);
        // Unregistering cleans up GLOBAL_BUS_REGISTRY and turns stale handles into NotFound.
        {
            let mut reg = drivers::bus::GLOBAL_BUS_REGISTRY.lock();
            assert!(reg.unregister_device(pci_id));
        }
        assert_eq!(cfg_inode.read_at(0, &mut cfg_buf), Err(FsError::NotFound));
        assert!(matches!(
            fs.lookup(&pci_dev, "vendor"),
            Err(FsError::NotFound)
        ));

        // /sys/power/state (honestly reports no sleep transitions supported yet)
        let power_dir = fs.lookup(&root, "power").expect("power dir");
        let state = fs.lookup(&power_dir, "state").expect("power state");
        assert_eq!(read_to_string(&state), "\n");
        assert_eq!(state.write_at(0, b"freeze\n"), Err(FsError::NotSupported));
        assert_eq!(state.write_at(0, b"mem\n"), Err(FsError::NotSupported));

        // /sys/devices/system/node/{online,possible,node0/{cpulist,distance,meminfo}}
        let dev_dir = fs.lookup(&root, "devices").expect("devices");
        let sys_dir = fs.lookup(&dev_dir, "system").expect("system");
        let cpu_dir = fs.lookup(&sys_dir, "cpu").expect("cpu");
        let mut offset = 0;
        let mut listed = 0u64;
        while let Some((next, entry)) = cpu_dir.readdir(offset).unwrap() {
            assert!(next > offset);
            offset = next;
            if let Some(id) = entry.name.strip_prefix("cpu") {
                let cpu = id.parse::<usize>().unwrap();
                let inode = fs.lookup(&cpu_dir, &entry.name).unwrap();
                assert_eq!(inode.ino(), entry.ino);
                listed |= 1u64 << cpu;
            }
        }
        assert_eq!(listed, kernel_core::present_cpu_mask());
        // Aggregate `/sys/devices/system/cpu/online` must agree with
        // `sysfs_online_cpu_mask()` and exclude present-but-offline CPUs.
        let mut expected_online = StackBuf::new();
        format_cpu_mask(sysfs_online_cpu_mask(), &mut expected_online);
        assert_eq!(
            read_to_string(&fs.lookup(&cpu_dir, "online").expect("cpu online")),
            core::str::from_utf8(expected_online.as_slice()).unwrap()
        );
        assert_eq!(
            compute_sysfs_online_cpu_mask(0b111, |cpu| cpu != 1),
            0b101,
            "present-but-offline CPU 1 must be excluded from aggregate online mask"
        );
        assert!(matches!(
            fs.lookup(&cpu_dir, "cpu00"),
            Err(FsError::NotFound)
        ));
        let node_dir = fs.lookup(&sys_dir, "node").expect("node");
        assert!(!read_to_string(&fs.lookup(&node_dir, "online").expect("node online")).is_empty());
        let node0 = fs.lookup(&node_dir, "node0").expect("node0");
        let mut expected_node0 = StackBuf::new();
        let node0_mask = mm::numa::cpu_mask_for_node(0, sysfs_online_cpu_mask());
        if node0_mask != 0 {
            format_cpu_mask(node0_mask, &mut expected_node0);
        } else {
            let _ = writeln!(expected_node0);
        }
        assert_eq!(
            read_to_string(&fs.lookup(&node0, "cpulist").expect("node0 cpulist")),
            core::str::from_utf8(expected_node0.as_slice()).unwrap()
        );
        let offline_filtered = compute_sysfs_online_cpu_mask(0b111, |cpu| cpu != 1);
        assert_eq!(
            mm::numa::cpu_mask_for_node(0, offline_filtered) & (1u64 << 1),
            0,
            "NUMA node cpulist must exclude present-but-offline CPU 1"
        );
        assert!(!read_to_string(&fs.lookup(&node0, "cpulist").expect("cpulist")).is_empty());
        assert!(!read_to_string(&fs.lookup(&node0, "distance").expect("distance")).is_empty());
        assert!(read_to_string(&fs.lookup(&node0, "meminfo").expect("meminfo")).contains("Node 0"));
        assert!(
            read_to_string(&fs.lookup(&node0, "numastat").expect("numastat")).contains("numa_hit")
        );

        // /sys/kernel/{audit_sink,cet_status,security/ima/*}
        let kernel_dir = fs.lookup(&root, "kernel").expect("kernel");
        let audit_sink = fs.lookup(&kernel_dir, "audit_sink").expect("audit_sink");
        assert_eq!(audit_sink.dac_meta().expect("audit_sink dac").perm, 0o400);
        assert_eq!(
            audit_sink
                .open_stat()
                .expect("audit_sink open_stat")
                .dac
                .perm,
            0o400
        );
        let audit_stat = audit_sink.stat().expect("audit_sink stat");
        assert_eq!(audit_stat.mode.perm, 0o400);
        assert_eq!(audit_stat.size, 0);
        let mut sink_buf = [0u8; 64];
        assert_eq!(
            audit_sink.read_at(0, &mut sink_buf),
            Err(FsError::PermDenied)
        );
        assert!(
            read_to_string(&fs.lookup(&kernel_dir, "cet_status").expect("cet_status"))
                .contains("retpoline=")
        );
        let sec_dir = fs.lookup(&kernel_dir, "security").expect("security");
        let ima_dir = fs.lookup(&sec_dir, "ima").expect("ima");
        let ima_policy = fs.lookup(&ima_dir, "policy").expect("ima policy");
        assert_eq!(read_to_string(&ima_policy), "disabled\n");
    }

    #[test]
    fn sysfs_ima_policy_rejects_downgrades() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        struct RestoreMode(lsm::ImaMode);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                lsm::set_ima_mode(self.0);
            }
        }
        let _restore = RestoreMode(lsm::ima_mode());
        let fs = SysFs::try_new().unwrap();
        let mut policy = fs.root_inode();
        for name in ["kernel", "security", "ima", "policy"] {
            policy = fs.lookup(&policy, name).unwrap();
        }
        assert_eq!(policy.write_at(0, b"disabled\n"), Ok(9));
        assert_eq!(policy.write_at(0, b"audit\n"), Ok(6));
        assert_eq!(policy.write_at(0, b"audit"), Ok(5));
        assert_eq!(policy.write_at(0, b"disabled"), Err(FsError::NotPermitted));
        assert_eq!(read_to_string(&policy), "audit\n");
        assert_eq!(policy.write_at(0, b"enforce\n"), Ok(8));
        assert_eq!(policy.write_at(0, b"audit"), Err(FsError::NotPermitted));
        assert_eq!(policy.write_at(0, b"disabled"), Err(FsError::NotPermitted));
        assert_eq!(policy.write_at(0, b"invalid"), Err(FsError::Invalid));
        assert_eq!(read_to_string(&policy), "enforce\n");
    }

    #[test]
    fn sysfs_numastat_exports_miss_on_allocator_and_foreign_on_preferred() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");

        // Synthetic node directories exercise lookup and read without replacing
        // the shared topology or touching the host's default node counters.
        let read = |nid: u16| {
            let node: Arc<dyn Inode> =
                alloc_sysfs_inode(fs.fs_id(), u64::from(nid), SysFsKind::NodeUnitDir(nid))
                    .expect("node directory");
            let text = read_to_string(&fs.lookup(&node, "numastat").expect("numastat"));
            let counter = |key: &str| {
                text.lines()
                    .find_map(|line| line.strip_prefix(key))
                    .expect("counter present")
                    .parse::<u64>()
                    .expect("numeric counter")
            };
            (counter("numa_miss "), counter("numa_foreign "))
        };

        const ACTUAL: u16 = 15;
        const PREFERRED: u16 = 14;
        let (miss, foreign) = read(ACTUAL);
        let (pref_miss, pref_foreign) = read(PREFERRED);
        mm::numa::record_numa_alloc(ACTUAL, PREFERRED, PREFERRED, false);
        assert_eq!(read(ACTUAL), (miss.wrapping_add(1), foreign));
        assert_eq!(read(PREFERRED), (pref_miss, pref_foreign.wrapping_add(1)));
    }

    #[test]
    fn sysfs_exposes_transparent_hugepage_and_khugepaged_controls() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");
        let root = fs.root_inode();
        let kernel_dir = fs.lookup(&root, "kernel").expect("kernel");
        let mm_dir = fs.lookup(&kernel_dir, "mm").expect("mm");
        let thp_dir = fs.lookup(&mm_dir, "transparent_hugepage").expect("thp");
        let khuge_dir = fs.lookup(&thp_dir, "khugepaged").expect("khugepaged");

        let enabled = fs.lookup(&thp_dir, "enabled").expect("enabled");
        let defrag = fs.lookup(&thp_dir, "defrag").expect("defrag");
        let scan_sleep = fs
            .lookup(&khuge_dir, "scan_sleep_millisecs")
            .expect("scan_sleep");
        let pages_to_scan = fs
            .lookup(&khuge_dir, "pages_to_scan")
            .expect("pages_to_scan");
        let collapsed = fs
            .lookup(&khuge_dir, "pages_collapsed")
            .expect("pages_collapsed");

        assert_eq!(read_to_string(&enabled), "always [madvise] never\n");
        assert_eq!(enabled.write_at(0, b"always\n"), Ok(7));
        assert_eq!(read_to_string(&enabled), "[always] madvise never\n");
        assert_eq!(enabled.write_at(0, b"invalid\n"), Err(FsError::Invalid));
        assert_eq!(enabled.write_at(0, b"madvise\n"), Ok(8));

        assert_eq!(defrag.write_at(0, b"defer+madvise\n"), Ok(14));
        assert_eq!(
            read_to_string(&defrag),
            "always defer [defer+madvise] madvise never\n"
        );
        assert_eq!(defrag.write_at(0, b"madvise\n"), Ok(8));

        assert_eq!(scan_sleep.write_at(0, b"5000\n"), Ok(5));
        assert_eq!(read_to_string(&scan_sleep), "5000\n");
        assert_eq!(scan_sleep.write_at(0, b"10000\n"), Ok(6));

        assert_eq!(pages_to_scan.write_at(0, b"2048\n"), Ok(5));
        assert_eq!(read_to_string(&pages_to_scan), "2048\n");
        assert_eq!(pages_to_scan.write_at(0, b"0\n"), Err(FsError::Invalid));
        assert_eq!(pages_to_scan.write_at(0, b"4096\n"), Ok(5));

        assert_eq!(collapsed.write_at(0, b"1\n"), Err(FsError::ReadOnly));
        assert!(!read_to_string(&collapsed).is_empty());
    }

    #[test]
    fn sysfs_open_regular_files_advance_offset_to_eof() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");
        let root = fs.root_inode();
        let kernel_dir = fs.lookup(&root, "kernel").expect("kernel dir");
        let ostype = fs.lookup(&kernel_dir, "ostype").expect("ostype");

        // Regular sysfs attribute files must be seekable so sequential read()
        // advances the file offset and terminates at EOF instead of looping forever.
        let fs_dyn: Arc<dyn FileSystem> = fs.clone();
        let prepared = PreparedFileHandle::try_new()
            .expect("prepare fh")
            .bind_filesystem(fs_dyn.clone());
        let fd = ostype
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepared)
            .expect("open ostype");
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("vfs FileHandle");
        let mut buf = [0u8; 32];
        let first = fh.read(&mut buf).expect("first read");
        assert_eq!(&buf[..first], b"Linux\n");
        let second = fh.read(&mut buf).expect("second read must hit EOF");
        assert_eq!(second, 0);

        // Seeking back to 0 must allow re-reading the live sysfs attribute.
        assert_eq!(fh.seek(0, crate::types::SeekWhence::Set), Ok(0));
        let reread = fh.read(&mut buf).expect("reread after seek");
        assert_eq!(&buf[..reread], b"Linux\n");
        assert_eq!(fh.read(&mut buf), Ok(0));

        // Directories remain non-seekable (SEEK_END rejected with Invalid).
        let dir_prepared = PreparedFileHandle::try_new()
            .expect("prepare dir fh")
            .bind_filesystem(fs_dyn.clone());
        let dir_fd = kernel_dir
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), dir_prepared)
            .expect("open kernel dir");
        let dir_fh = dir_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("dir FileHandle");
        assert_eq!(
            dir_fh.seek(0, crate::types::SeekWhence::End),
            Err(FsError::Invalid)
        );

        // Writable sysfs controls keep working with O_APPEND while read-only attrs fail.
        assert_eq!(ostype.append_write(b"nope"), Err(FsError::ReadOnly));
        let mm_dir = fs.lookup(&kernel_dir, "mm").expect("mm");
        let thp_dir = fs.lookup(&mm_dir, "transparent_hugepage").expect("thp");
        let enabled = fs.lookup(&thp_dir, "enabled").expect("enabled");
        let app_prepared = PreparedFileHandle::try_new()
            .expect("prepare app fh")
            .bind_filesystem(fs_dyn);
        let app_fd = enabled
            .clone()
            .open(
                OpenFlags(OpenFlags::O_WRONLY | OpenFlags::O_APPEND),
                app_prepared,
            )
            .expect("open enabled with O_APPEND");
        let app_fh = app_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("append FileHandle");
        assert_eq!(app_fh.write(b"always\n"), Ok(7));
        assert_eq!(read_to_string(&enabled), "[always] madvise never\n");
        assert_eq!(app_fh.write(b"madvise\n"), Ok(8));
        assert_eq!(read_to_string(&enabled), "always [madvise] never\n");
    }

    #[test]
    fn sysfs_audit_sink_requires_cap_audit_read_and_mode_0400() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");
        let root = fs.root_inode();
        let kernel_dir = fs.lookup(&root, "kernel").expect("kernel dir");
        let audit_sink = fs.lookup(&kernel_dir, "audit_sink").expect("audit_sink");

        // Mode must be 0400 (root read-only) across dac_meta, open_stat, and stat.
        assert_eq!(audit_sink.dac_meta().expect("dac_meta").perm, 0o400);
        assert_eq!(audit_sink.dac_meta().expect("dac_meta").uid, 0);
        assert_eq!(audit_sink.open_stat().expect("open_stat").dac.perm, 0o400);
        let st = audit_sink.stat().expect("stat");
        assert_eq!(st.mode.perm, 0o400);
        assert_eq!(st.size, 0, "unprivileged stat must not leak counter length");

        // Without CAP_AUDIT_READ, reading fails closed with PermDenied (EACCES).
        let mut buf = [0u8; 64];
        assert_eq!(audit_sink.read_at(0, &mut buf), Err(FsError::PermDenied));

        // /sys/kernel/audit_sink_log enforces the exact same 0400 + CAP_AUDIT_READ gate.
        let audit_sink_log = fs
            .lookup(&kernel_dir, "audit_sink_log")
            .expect("audit_sink_log");
        assert_eq!(audit_sink_log.dac_meta().expect("dac_meta").perm, 0o400);
        assert_eq!(
            audit_sink_log.open_stat().expect("open_stat").dac.perm,
            0o400
        );
        let log_st = audit_sink_log.stat().expect("stat");
        assert_eq!(log_st.mode.perm, 0o400);
        assert_eq!(log_st.size, 0);
        assert_eq!(
            audit_sink_log.read_at(0, &mut buf),
            Err(FsError::PermDenied)
        );

        #[cfg(feature = "host_harness")]
        {
            use kernel_core::process::{
                Process, ProcessNameSnapshot, CAP_AUDIT_CONTROL, CAP_AUDIT_READ,
            };
            use kernel_core::user_namespace::{UserNamespace, ROOT_USER_NAMESPACE};

            let pcb = Process::try_new_pcb(
                9001,
                0,
                ProcessNameSnapshot::from_parts("audit-sink-test", ""),
                120,
            )
            .expect("create test pcb");

            // Unprivileged user (uid 1000, no caps) -> denied for both.
            pcb.lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.uid = 1000;
                    c.euid = 1000;
                    c.cap_effective = 0;
                });
            assert!(!process_has_root_audit_read_cap(&pcb.lock()));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), false));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), true));

            // Bare uid 0 without CAP_AUDIT_READ / CAP_AUDIT_CONTROL -> denied for both.
            pcb.lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.uid = 0;
                    c.euid = 0;
                    c.cap_effective = 0;
                });
            assert!(!process_has_root_audit_read_cap(&pcb.lock()));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), false));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), true));

            // Root user namespace with CAP_AUDIT_READ only -> allowed for stats
            // (`audit_sink`), DENIED for unredacted frame stream (`audit_sink_log`).
            pcb.lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.euid = 0;
                    c.cap_effective = 1u64 << CAP_AUDIT_READ;
                });
            assert!(process_has_root_audit_read_cap(&pcb.lock()));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), false));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), true));

            // Root user namespace with euid 0 + CAP_AUDIT_CONTROL only -> allowed
            // for `audit_sink_log` ONLY when delegated `CapRights::AUDIT_READ` is held.
            pcb.lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.euid = 0;
                    c.cap_effective = 1u64 << CAP_AUDIT_CONTROL;
                });
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), false));
            assert!(process_can_read_audit_sink_log(&pcb.lock(), true));

            // Non-root euid even with CAP_AUDIT_READ + CAP_AUDIT_CONTROL -> DENIED for `audit_sink_log`.
            pcb.lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.uid = 1000;
                    c.euid = 1000;
                    c.cap_effective = (1u64 << CAP_AUDIT_READ) | (1u64 << CAP_AUDIT_CONTROL);
                });
            assert!(process_has_root_audit_read_cap(&pcb.lock()));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), false));
            assert!(!process_can_read_audit_sink_log(&pcb.lock(), true));

            // Root user namespace with euid 0 + CAP_AUDIT_READ + CAP_AUDIT_CONTROL -> allowed.
            pcb.lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.uid = 0;
                    c.euid = 0;
                    c.cap_effective = (1u64 << CAP_AUDIT_READ) | (1u64 << CAP_AUDIT_CONTROL);
                });
            assert!(process_can_read_audit_sink_log(&pcb.lock(), false));

            // Child user namespace even with euid 0 + CAP_AUDIT_READ + CAP_AUDIT_CONTROL -> denied.
            {
                let mut proc = pcb.lock();
                proc.user_ns =
                    UserNamespace::new_child(ROOT_USER_NAMESPACE.clone()).expect("child user_ns");
                assert!(!process_has_root_audit_read_cap(&proc));
                assert!(!process_can_read_audit_sink_log(&proc, false));
                assert!(!process_can_read_audit_sink_log(&proc, true));
                proc.user_ns = ROOT_USER_NAMESPACE.clone();
            }
            assert!(process_has_root_audit_read_cap(&pcb.lock()));
            assert!(process_can_read_audit_sink_log(&pcb.lock(), false));
        }
    }

    #[test]
    fn sysfs_cpu_subdirectories_have_unique_consistent_inodes() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs = SysFs::try_new().expect("create sysfs");

        let cpu0 = alloc_sysfs_inode(fs.fs_id, cpu_unit_ino(0).unwrap(), SysFsKind::CpuUnitDir(0))
            .unwrap() as Arc<dyn Inode>;
        let cpu1 = alloc_sysfs_inode(fs.fs_id, cpu_unit_ino(1).unwrap(), SysFsKind::CpuUnitDir(1))
            .unwrap() as Arc<dyn Inode>;
        let cpu2 = alloc_sysfs_inode(fs.fs_id, cpu_unit_ino(2).unwrap(), SysFsKind::CpuUnitDir(2))
            .unwrap() as Arc<dyn Inode>;
        assert_ne!(cpu0.ino(), cpu1.ino());
        assert_ne!(cpu1.ino(), cpu2.ino());

        let online1 = fs.lookup(&cpu1, "online").unwrap();
        let online2 = fs.lookup(&cpu2, "online").unwrap();
        assert_ne!(online1.ino(), online2.ino());

        let cpufreq1 = fs.lookup(&cpu1, "cpufreq").unwrap();
        let cpufreq2 = fs.lookup(&cpu2, "cpufreq").unwrap();
        assert_ne!(cpufreq1.ino(), cpufreq2.ino());

        let gov1 = fs.lookup(&cpufreq1, "scaling_governor").unwrap();
        let gov2 = fs.lookup(&cpufreq2, "scaling_governor").unwrap();
        assert_ne!(gov1.ino(), gov2.ino());

        // directory_parent of cpu1/cpufreq must match lookup inode of cpu1.
        let parent1 = fs
            .directory_parent(&cpufreq1)
            .unwrap()
            .expect("cpu1/cpufreq parent");
        assert_eq!(parent1.inode.ino(), cpu1.ino());

        // readdir inode numbers must match lookup inode numbers.
        let mut off = 0;
        let mut saw_online = false;
        let mut saw_cpufreq = false;
        while let Some((next, ent)) = cpu1.readdir(off).unwrap() {
            off = next;
            if ent.name == "online" {
                assert_eq!(ent.ino, online1.ino());
                saw_online = true;
            } else if ent.name == "cpufreq" {
                assert_eq!(ent.ino, cpufreq1.ino());
                saw_cpufreq = true;
            }
        }
        assert!(saw_online && saw_cpufreq);

        let mut off = 0;
        let mut saw_gov = false;
        while let Some((next, ent)) = cpufreq1.readdir(off).unwrap() {
            off = next;
            if ent.name == "scaling_governor" {
                assert_eq!(ent.ino, gov1.ino());
                saw_gov = true;
            }
        }
        assert!(saw_gov);
    }

    #[test]
    #[cfg(feature = "host_harness")]
    fn sysfs_audit_sink_log_open_handle_anchors_base_offset_and_overflows_on_rotation() {
        use kernel_core::process::{
            self, Process, ProcessNameSnapshot, CAP_AUDIT_CONTROL, CAP_AUDIT_READ,
        };
        use kernel_core::user_namespace::ROOT_USER_NAMESPACE;

        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Install an authorized root process in the initial user namespace
        // holding both `CAP_AUDIT_READ` and `CAP_AUDIT_CONTROL`.
        let [pid] = process::reserve_test_pids::<1>();
        let pcb = Process::try_new_pcb(
            pid,
            1,
            ProcessNameSnapshot::from_parts("sysfs-audit-log", ""),
            120,
        )
        .expect("create authorized pcb");
        {
            let mut p = pcb.lock();
            p.user_ns = ROOT_USER_NAMESPACE.clone();
            p.shared_credentials().hosted_mutate_credentials(|c| {
                c.uid = 0;
                c.euid = 0;
                c.cap_effective = (1u64 << CAP_AUDIT_READ) | (1u64 << CAP_AUDIT_CONTROL);
                c.cap_permitted = c.cap_effective;
            });
        }
        process::insert_process_for_test(pid, pcb.clone());
        let prev_pid = process::current_pid();
        struct RestorePid(usize, Option<usize>, kernel_core::process::ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        let _restore = RestorePid(pid, prev_pid, pcb);
        process::set_current_pid(Some(pid));

        // Enable the rotating durable audit sink (64 KiB segments, 4 retained =
        // 256 KiB = 1024 x 256-byte frames) and write enough frames to advance
        // `base_offset` strictly past 0 BEFORE opening `/sys/kernel/audit_sink_log`.
        kernel_core::enable_durable_audit_sink_for_test();
        let initial_base = kernel_core::durable_audit_sink_base_offset()
            .expect("enabled durable sink must expose base_offset");
        let mut next_id = 1_000_000u64;
        while kernel_core::durable_audit_sink_base_offset().unwrap_or(0) <= initial_base {
            assert!(kernel_core::record_durable_audit_gap_for_test(
                next_id, next_id
            ));
            next_id += 1;
        }
        let expected_start_base =
            kernel_core::durable_audit_sink_base_offset().expect("non-zero base_offset");
        assert!(
            expected_start_base > initial_base,
            "sink must have rotated at least once before open"
        );

        // Open `/sys/kernel/audit_sink_log` via `SysFsInode::open` -> must yield
        // a `SysFsAuditLogOpenInode` anchored at `expected_start_base`.
        let fs = SysFs::try_new().expect("create sysfs");
        let fs_dyn: Arc<dyn FileSystem> = fs.clone();
        let root = fs.root_inode();
        let kernel_dir = fs.lookup(&root, "kernel").expect("kernel dir");
        let audit_sink_log = fs
            .lookup(&kernel_dir, "audit_sink_log")
            .expect("audit_sink_log");

        let prepared = PreparedFileHandle::try_new()
            .expect("prepare audit_sink_log fh")
            .bind_filesystem(fs_dyn.clone());
        let fd = audit_sink_log
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prepared)
            .expect("open /sys/kernel/audit_sink_log");
        let fh = fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("FileHandle");
        let open_inode = fh
            .inode
            .as_any()
            .downcast_ref::<SysFsAuditLogOpenInode>()
            .expect("open must wrap SysFsAuditLogOpenInode");
        assert_eq!(open_inode.start_base_offset, expected_start_base);

        // Relative `read_at(0, ...)` must read the frame at `start_base_offset`
        // (matching direct absolute `read_durable_audit_sink_at(start_base_offset, ...)`).
        let mut rel_frame = [0u8; 256];
        let mut abs_frame = [0u8; 256];
        assert_eq!(fh.inode.read_at(0, &mut rel_frame), Ok(256));
        assert_eq!(
            kernel_core::read_durable_audit_sink_at(expected_start_base, &mut abs_frame),
            Ok(256)
        );
        assert_eq!(&rel_frame[0..4], b"AGAP");
        assert_eq!(
            rel_frame, abs_frame,
            "relative read_at(0) must read from anchored start_base_offset"
        );

        // Relative `read_at(256, ...)` reads the next sequential frame cleanly.
        let mut second_frame = [0u8; 256];
        assert_eq!(fh.inode.read_at(256, &mut second_frame), Ok(256));
        assert_eq!(&second_frame[0..4], b"AGAP");
        let id0 = u64::from_le_bytes(rel_frame[8..16].try_into().unwrap());
        let id1 = u64::from_le_bytes(second_frame[8..16].try_into().unwrap());
        assert_eq!(id1, id0 + 1);

        // Rotate the durable sink strictly past `expected_start_base`.
        while kernel_core::durable_audit_sink_base_offset().unwrap_or(0) <= expected_start_base {
            assert!(kernel_core::record_durable_audit_gap_for_test(
                next_id, next_id
            ));
            next_id += 1;
        }
        let rotated_base = kernel_core::durable_audit_sink_base_offset().expect("rotated base");
        assert!(rotated_base > expected_start_base);

        // Any subsequent read on the stale open handle MUST fail with `FsError::Overflow`.
        assert_eq!(
            fh.inode.read_at(0, &mut rel_frame),
            Err(FsError::Overflow),
            "reading from an open handle whose start_base_offset was evicted must return Overflow"
        );
        assert_eq!(
            fh.inode.read_at(256, &mut rel_frame),
            Err(FsError::Overflow)
        );

        // A freshly opened handle anchors at `rotated_base` and reads cleanly again.
        let fresh_prepared = PreparedFileHandle::try_new()
            .expect("prepare fresh fh")
            .bind_filesystem(fs_dyn);
        let fresh_fd = audit_sink_log
            .open(OpenFlags(OpenFlags::O_RDONLY), fresh_prepared)
            .expect("reopen /sys/kernel/audit_sink_log");
        let fresh_fh = fresh_fd
            .as_any()
            .downcast_ref::<crate::traits::FileHandle>()
            .expect("fresh FileHandle");
        let fresh_open = fresh_fh
            .inode
            .as_any()
            .downcast_ref::<SysFsAuditLogOpenInode>()
            .expect("fresh SysFsAuditLogOpenInode");
        assert_eq!(fresh_open.start_base_offset, rotated_base);
        assert_eq!(fresh_fh.inode.read_at(0, &mut rel_frame), Ok(256));
        assert_eq!(&rel_frame[0..4], b"AGAP");
    }
}
