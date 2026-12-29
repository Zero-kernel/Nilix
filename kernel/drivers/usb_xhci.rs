//! USB 3.x xHCI Host Controller, USB Descriptors, HID Boot Protocol & Mass-Storage BOT.
//!
//! Implements the architectural wire formats and ring state machines required for
//! USB 3.x xHCI (`PCI class 0x0C0330`):
//! - 16-byte xHCI Transfer/Command/Event TRB encoding, cycle-bit ring producer/consumer,
//!   and Link TRB wrap-around toggle (`XhciRing`).
//! - xHCI `PORTSC` port speed & link-state decoding (FS/LS/HS/SS/SSP).
//! - USB 2.0/3.x Device, Configuration, Interface, and Endpoint descriptor parsers.
//! - USB HID Boot Keyboard (8-byte) and Boot Mouse (3/4-byte) report decoders.
//! - USB Mass Storage Bulk-Only Transport (`CBW` 31-byte command / `CSW` 13-byte status).

use alloc::format;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};
use spin::Mutex;

/// PCI class/subclass/prog-if for xHCI USB 3.x host controllers.
pub const PCI_CLASS_XHCI: u32 = 0x0C0330;

/// xHCI TRB Type codes (xHCI Spec §6.4.6 Table 6-91).
pub const TRB_TYPE_NORMAL: u8 = 1;
pub const TRB_TYPE_SETUP_STAGE: u8 = 2;
pub const TRB_TYPE_DATA_STAGE: u8 = 3;
pub const TRB_TYPE_STATUS_STAGE: u8 = 4;
pub const TRB_TYPE_LINK: u8 = 6;
pub const TRB_TYPE_ENABLE_SLOT_CMD: u8 = 9;
pub const TRB_TYPE_DISABLE_SLOT_CMD: u8 = 10;
pub const TRB_TYPE_ADDRESS_DEV_CMD: u8 = 11;
pub const TRB_TYPE_CONFIGURE_EP_CMD: u8 = 12;
pub const TRB_TYPE_NOOP_CMD: u8 = 23;
pub const TRB_TYPE_TRANSFER_EVENT: u8 = 32;
pub const TRB_TYPE_CMD_COMPLETION_EVENT: u8 = 33;
pub const TRB_TYPE_PORT_STATUS_CHANGE: u8 = 34;

/// 16-byte xHCI Transfer/Command/Event Request Block (TRB).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XhciTrb {
    pub param: u64,
    pub status: u32,
    pub control: u32,
}

const _: () = assert!(core::mem::size_of::<XhciTrb>() == 16);

impl XhciTrb {
    /// Construct a TRB with the given type, cycle bit, and flags.
    pub const fn new(param: u64, status: u32, trb_type: u8, cycle: bool, extra_flags: u32) -> Self {
        let mut ctrl = ((trb_type as u32) << 10) | (extra_flags & !((0x3F << 10) | 1));
        if cycle {
            ctrl |= 1;
        }
        Self {
            param,
            status,
            control: ctrl,
        }
    }

    #[inline]
    pub const fn trb_type(self) -> u8 {
        ((self.control >> 10) & 0x3F) as u8
    }

    #[inline]
    pub const fn cycle(self) -> bool {
        (self.control & 1) != 0
    }

    #[inline]
    pub const fn completion_code(self) -> u8 {
        ((self.status >> 24) & 0xFF) as u8
    }

    #[inline]
    pub const fn slot_id(self) -> u8 {
        ((self.control >> 24) & 0xFF) as u8
    }
}

/// Producer ring for xHCI Command / Transfer rings with automatic Link TRB toggle.
pub struct XhciRing {
    pub ring_phys: u64,
    entries: Vec<XhciTrb>,
    enqueue: usize,
    dequeue: usize,
    in_flight: usize,
    cycle: bool,
}

impl XhciRing {
    /// Allocate an `N`-entry ring (`N >= 2`; last slot is reserved for the Link TRB).
    pub fn new(capacity: usize, ring_phys: u64) -> Option<Self> {
        if capacity < 2 {
            return None;
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(capacity).ok()?;
        entries.resize(capacity, XhciTrb::default());
        Some(Self {
            ring_phys,
            entries,
            enqueue: 0,
            dequeue: 0,
            in_flight: 0,
            cycle: true,
        })
    }

    /// Publish a TRB to a ring slot using volatile field writes with a `Release`
    /// fence before committing `control` (which carries the hardware cycle bit).
    #[inline]
    fn write_trb_ordered(slot: &mut XhciTrb, trb: XhciTrb) {
        // SAFETY: `slot` is an exclusive mutable reference into `self.entries`.
        unsafe {
            core::ptr::write_volatile(&mut slot.param, trb.param);
            core::ptr::write_volatile(&mut slot.status, trb.status);
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::write_volatile(&mut slot.control, trb.control);
        }
    }

    /// Number of usable non-Link TRB slots in this ring.
    #[inline]
    pub fn usable_capacity(&self) -> usize {
        self.entries.len().saturating_sub(1)
    }

    /// Number of TRBs currently tracked as in-flight (`try_enqueue` without `advance_dequeue`).
    #[inline]
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Advance the tracked consumer dequeue pointer after `count` TRBs complete.
    pub fn advance_dequeue(&mut self, count: usize) {
        let usable = self.usable_capacity();
        if usable == 0 {
            return;
        }
        let completed = count.min(self.in_flight);
        self.dequeue = (self.dequeue + completed) % usable;
        self.in_flight -= completed;
    }

    /// Enqueue one TRB onto the ring if at least one non-Link slot is free,
    /// returning `None` when the ring is full so in-flight TRBs are never overwritten.
    pub fn try_enqueue(
        &mut self,
        param: u64,
        status: u32,
        trb_type: u8,
        flags: u32,
    ) -> Option<(usize, u64)> {
        let usable = self.usable_capacity();
        if self.in_flight >= usable {
            return None;
        }
        let res = self.enqueue_inner(param, status, trb_type, flags);
        self.in_flight += 1;
        Some(res)
    }

    /// Enqueue one TRB onto the ring, emitting a Link TRB with Toggle Cycle (`TC=1`)
    /// when wrapping back to index 0. Returns `(index, trb_phys_addr)`.
    pub fn enqueue(&mut self, param: u64, status: u32, trb_type: u8, flags: u32) -> (usize, u64) {
        let usable = self.usable_capacity();
        if self.in_flight < usable {
            self.in_flight += 1;
        } else if usable > 0 {
            self.dequeue = (self.dequeue + 1) % usable;
        }
        self.enqueue_inner(param, status, trb_type, flags)
    }

    fn enqueue_inner(&mut self, param: u64, status: u32, trb_type: u8, flags: u32) -> (usize, u64) {
        let link_idx = self.entries.len() - 1;
        let idx = self.enqueue;
        let trb = XhciTrb::new(param, status, trb_type, self.cycle, flags);
        Self::write_trb_ordered(&mut self.entries[idx], trb);
        let trb_phys = self.ring_phys.wrapping_add((idx as u64) * 16);

        self.enqueue += 1;
        if self.enqueue == link_idx {
            // Write Link TRB pointing back to `ring_phys` with Toggle Cycle bit (bit 1).
            const LINK_TC: u32 = 1 << 1;
            let link = XhciTrb::new(self.ring_phys, 0, TRB_TYPE_LINK, self.cycle, LINK_TC);
            Self::write_trb_ordered(&mut self.entries[link_idx], link);
            self.enqueue = 0;
            self.cycle = !self.cycle;
        }
        (idx, trb_phys)
    }

    pub fn current_cycle(&self) -> bool {
        self.cycle
    }

    pub fn next_enqueue_index(&self) -> usize {
        self.enqueue
    }

    pub fn dequeue_index(&self) -> usize {
        self.dequeue
    }

    pub fn entries(&self) -> &[XhciTrb] {
        &self.entries
    }
}

/// Decoded xHCI Port Speed (`PORTSC[13:10]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsbSpeed {
    Unknown,
    FullSpeed,
    LowSpeed,
    HighSpeed,
    SuperSpeed,
    SuperSpeedPlus,
}

/// Decode xHCI `PORTSC` register (`CCS`, `PED`, `PLS`, `PortSpeed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XhciPortStatus {
    pub connected: bool,
    pub enabled: bool,
    pub reset: bool,
    pub link_state: u8,
    pub speed: UsbSpeed,
}

pub fn decode_portsc(raw: u32) -> XhciPortStatus {
    let speed = match (raw >> 10) & 0xF {
        1 => UsbSpeed::FullSpeed,
        2 => UsbSpeed::LowSpeed,
        3 => UsbSpeed::HighSpeed,
        4 => UsbSpeed::SuperSpeed,
        5 => UsbSpeed::SuperSpeedPlus,
        _ => UsbSpeed::Unknown,
    };
    XhciPortStatus {
        connected: (raw & (1 << 0)) != 0,
        enabled: (raw & (1 << 1)) != 0,
        reset: (raw & (1 << 4)) != 0,
        link_state: ((raw >> 5) & 0xF) as u8,
        speed,
    }
}

// ============================================================================
// USB Standard Descriptors
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsbDeviceDescriptor {
    pub usb_bcd: u16,
    pub device_class: u8,
    pub device_subclass: u8,
    pub device_protocol: u8,
    pub max_packet_size0: u8,
    pub vendor_id: u16,
    pub product_id: u16,
    pub num_configurations: u8,
}

/// Parse an 18-byte USB Device Descriptor (`bDescriptorType == 1`).
pub fn parse_usb_device_descriptor(raw: &[u8]) -> Option<UsbDeviceDescriptor> {
    if raw.len() < 18 || raw[0] < 18 || raw[1] != 1 {
        return None;
    }
    Some(UsbDeviceDescriptor {
        usb_bcd: u16::from_le_bytes([raw[2], raw[3]]),
        device_class: raw[4],
        device_subclass: raw[5],
        device_protocol: raw[6],
        max_packet_size0: raw[7],
        vendor_id: u16::from_le_bytes([raw[8], raw[9]]),
        product_id: u16::from_le_bytes([raw[10], raw[11]]),
        num_configurations: raw[17],
    })
}

// ============================================================================
// USB HID Boot Keyboard / Mouse Report Decoders
// ============================================================================

/// Decoded 8-byte USB HID Boot Keyboard report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HidKeyboardReport {
    pub modifiers: u8,
    pub keycodes: [u8; 6],
    pub rollover_error: bool,
}

pub fn decode_hid_boot_keyboard(report: &[u8]) -> Option<HidKeyboardReport> {
    if report.len() < 8 {
        return None;
    }
    let mut keycodes = [0u8; 6];
    keycodes.copy_from_slice(&report[2..8]);
    let rollover_error = keycodes.iter().all(|&k| k == 0x01);
    Some(HidKeyboardReport {
        modifiers: report[0],
        keycodes,
        rollover_error,
    })
}

/// Decoded 3-or-4-byte USB HID Boot Mouse report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HidMouseReport {
    pub buttons: u8,
    pub dx: i8,
    pub dy: i8,
    pub wheel: i8,
}

pub fn decode_hid_boot_mouse(report: &[u8]) -> Option<HidMouseReport> {
    if report.len() < 3 {
        return None;
    }
    Some(HidMouseReport {
        buttons: report[0],
        dx: report[1] as i8,
        dy: report[2] as i8,
        wheel: report.get(3).copied().unwrap_or(0) as i8,
    })
}

// ============================================================================
// USB Mass Storage Bulk-Only Transport (BOT) CBW (31B) & CSW (13B)
// ============================================================================

pub const USB_MSC_CBW_SIGNATURE: u32 = 0x4342_5355; // "USBC"
pub const USB_MSC_CSW_SIGNATURE: u32 = 0x5342_5355; // "USBS"

/// Encode a 31-byte USB Mass Storage Command Block Wrapper (CBW).
pub fn encode_msc_cbw(
    tag: u32,
    transfer_len: u32,
    dir_in: bool,
    lun: u8,
    cdb: &[u8],
) -> Option<[u8; 31]> {
    if cdb.is_empty() || cdb.len() > 16 || lun > 15 {
        return None;
    }
    let mut buf = [0u8; 31];
    buf[0..4].copy_from_slice(&USB_MSC_CBW_SIGNATURE.to_le_bytes());
    buf[4..8].copy_from_slice(&tag.to_le_bytes());
    buf[8..12].copy_from_slice(&transfer_len.to_le_bytes());
    buf[12] = if dir_in { 0x80 } else { 0x00 };
    buf[13] = lun;
    buf[14] = cdb.len() as u8;
    buf[15..15 + cdb.len()].copy_from_slice(cdb);
    Some(buf)
}

/// Decoded 13-byte USB Mass Storage Command Status Wrapper (CSW).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MscCsw {
    pub tag: u32,
    pub data_residue: u32,
    pub status: u8,
}

pub fn decode_msc_csw(raw: &[u8]) -> Option<MscCsw> {
    if raw.len() < 13 {
        return None;
    }
    let sig = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if sig != USB_MSC_CSW_SIGNATURE {
        return None;
    }
    Some(MscCsw {
        tag: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        data_residue: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        status: raw[12],
    })
}

// ============================================================================
// PCI xHCI Discovery, Controller Registry & HID Input Bridge
// ============================================================================

/// Discovered USB 3.x xHCI PCI host controller metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XhciControllerInfo {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub mmio_base: u64,
    pub irq_line: u8,
}

static XHCI_CONTROLLERS: Mutex<Vec<XhciControllerInfo>> = Mutex::new(Vec::new());

static XHCI_DRIVER_IDS: [crate::bus::DriverIdTable; 1] = [crate::bus::DriverIdTable {
    bus: crate::bus::BusType::Pci,
    vendor_id: crate::bus::DriverIdTable::ANY_ID,
    product_id: crate::bus::DriverIdTable::ANY_ID,
    class_code: PCI_CLASS_XHCI,
}];

/// Probe PCI for xHCI USB 3.x controllers (`class 0x0C0330`), record them in
/// `XHCI_CONTROLLERS`, and register them with `drivers::bus::GLOBAL_BUS_REGISTRY`.
pub fn init_xhci_subsystem() -> usize {
    let found = crate::bus::pci_scan_matching(|d| d.class_code == PCI_CLASS_XHCI);
    let mut bus = crate::bus::GLOBAL_BUS_REGISTRY.lock();
    bus.register_driver(crate::bus::DriverDescriptor {
        name: "xhci_hcd",
        id_table: &XHCI_DRIVER_IDS,
    });
    let mut list = XHCI_CONTROLLERS.lock();
    list.clear();
    for dev in &found {
        let bar_lo = (dev.bar0 & !0xFu32) as u64;
        let is_64 = (dev.bar0 & 0x06) == 0x04;
        let mmio_base = if is_64 {
            bar_lo | ((dev.bar1 as u64) << 32)
        } else {
            bar_lo
        };
        list.push(XhciControllerInfo {
            bus: dev.bus,
            device: dev.device,
            function: dev.function,
            vendor_id: dev.vendor_id,
            device_id: dev.device_id,
            mmio_base,
            irq_line: dev.irq_line,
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

/// Snapshot discovered xHCI host controllers.
pub fn xhci_controllers() -> Vec<XhciControllerInfo> {
    XHCI_CONTROLLERS.lock().clone()
}

/// Optional HID keyboard/mouse/tablet forwarder callbacks to bridge USB HID reports into `evdev`.
pub type XhciHidKeyForwarder = fn(usage_id: u8, pressed: bool);
pub type XhciHidMouseForwarder = fn(endpoint_key: u16, dx: i8, dy: i8, wheel: i8, buttons: u8);
pub type XhciHidTabletForwarder = fn(endpoint_key: u16, x: u16, y: u16, wheel: i8, buttons: u8);

/// Lock-free function-pointer slots (0 = unregistered) so xHCI MSI hard-IRQs
/// and timer fallback sweeps read HID forwarders without ever taking a spinlock.
static XHCI_HID_KEY_FWD: AtomicUsize = AtomicUsize::new(0);
static XHCI_HID_MOUSE_FWD: AtomicUsize = AtomicUsize::new(0);
static XHCI_HID_TABLET_FWD: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn load_hid_key_fwd() -> Option<XhciHidKeyForwarder> {
    let raw = XHCI_HID_KEY_FWD.load(Ordering::Acquire);
    if raw == 0 {
        None
    } else {
        // SAFETY: `raw` was stored by `register_hid_evdev_forwarders` from a valid
        // `XhciHidKeyForwarder` function pointer.
        Some(unsafe { core::mem::transmute::<usize, XhciHidKeyForwarder>(raw) })
    }
}

#[inline]
fn load_hid_mouse_fwd() -> Option<XhciHidMouseForwarder> {
    let raw = XHCI_HID_MOUSE_FWD.load(Ordering::Acquire);
    if raw == 0 {
        None
    } else {
        // SAFETY: `raw` was stored by `register_hid_evdev_forwarders` from a valid
        // `XhciHidMouseForwarder` function pointer.
        Some(unsafe { core::mem::transmute::<usize, XhciHidMouseForwarder>(raw) })
    }
}

#[inline]
fn load_hid_tablet_fwd() -> Option<XhciHidTabletForwarder> {
    let raw = XHCI_HID_TABLET_FWD.load(Ordering::Acquire);
    if raw == 0 {
        None
    } else {
        // SAFETY: `raw` was stored by `register_hid_tablet_forwarder` from a valid
        // `XhciHidTabletForwarder` function pointer.
        Some(unsafe { core::mem::transmute::<usize, XhciHidTabletForwarder>(raw) })
    }
}

/// Decoded QEMU USB HID absolute tablet report (`0627:0001`, 6-byte report).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HidTabletReport {
    pub buttons: u8,
    pub x: u16,
    pub y: u16,
    pub wheel: i8,
}

/// Decode a 6-byte QEMU USB HID absolute tablet report:
/// `[buttons, x_lo, x_hi, y_lo, y_hi, wheel]`.
pub fn decode_hid_usb_tablet(report: &[u8]) -> Option<HidTabletReport> {
    if report.len() < 5 {
        return None;
    }
    let buttons = report[0] & 0x07;
    let x = u16::from_le_bytes([report[1], report[2]]).min(32_767);
    let y = u16::from_le_bytes([report[3], report[4]]).min(32_767);
    let wheel = if report.len() >= 6 {
        report[5] as i8
    } else {
        0
    };
    Some(HidTabletReport {
        buttons,
        x,
        y,
        wheel,
    })
}

/// Register callback to forward USB HID absolute tablet reports into Linux `evdev`.
pub fn register_hid_tablet_forwarder(tablet_fwd: XhciHidTabletForwarder) {
    XHCI_HID_TABLET_FWD.store(tablet_fwd as usize, Ordering::Release);
}

#[derive(Clone, Copy)]
struct HidEndpointKbdState {
    endpoint_key: u16,
    modifiers: u8,
    keycodes: [u8; 6],
}

const MAX_HID_KEYBOARD_ENDPOINTS: usize = 32;

static HID_KEYBOARD_STATES: Mutex<[Option<HidEndpointKbdState>; MAX_HID_KEYBOARD_ENDPOINTS]> =
    Mutex::new([None; MAX_HID_KEYBOARD_ENDPOINTS]);

/// Acquire `HID_KEYBOARD_STATES` with local hardware interrupts disabled so
/// process-context disconnect/dispatch paths cannot deadlock against an xHCI
/// MSI interrupt arriving on the same CPU.
#[inline]
fn with_hid_keyboard_states<R>(
    f: impl FnOnce(&mut [Option<HidEndpointKbdState>; MAX_HID_KEYBOARD_ENDPOINTS]) -> R,
) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| f(&mut HID_KEYBOARD_STATES.lock()))
    }
    #[cfg(not(target_os = "none"))]
    {
        f(&mut HID_KEYBOARD_STATES.lock())
    }
}

/// Register callbacks to forward USB HID reports into Linux `evdev`.
pub fn register_hid_evdev_forwarders(
    key_fwd: XhciHidKeyForwarder,
    mouse_fwd: XhciHidMouseForwarder,
) {
    XHCI_HID_KEY_FWD.store(key_fwd as usize, Ordering::Release);
    XHCI_HID_MOUSE_FWD.store(mouse_fwd as usize, Ordering::Release);
}

fn aggregate_keyboard_state(
    states: &[Option<HidEndpointKbdState>; MAX_HID_KEYBOARD_ENDPOINTS],
) -> (u8, [u8; 32], usize) {
    let mut mods = 0u8;
    let mut keys = [0u8; 32];
    let mut len = 0usize;
    for st in states.iter().flatten() {
        mods |= st.modifiers;
        for &k in &st.keycodes {
            if k != 0 && !keys[..len].contains(&k) && len < keys.len() {
                keys[len] = k;
                len += 1;
            }
        }
    }
    (mods, keys, len)
}

/// Map US keyboard usages to Set 1 positions for the console's shared layout.
/// Evdev receives the original usage even when there is no console character.
fn hid_console_scancode(usage: u8) -> Option<u8> {
    const LETTERS: [u8; 26] = [
        0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, // A-I
        0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19, 0x10, 0x13, // J-R
        0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C, // S-Z
    ];
    Some(match usage {
        0x04..=0x1D => LETTERS[(usage - 0x04) as usize],
        0x1E..=0x27 => 0x02 + (usage - 0x1E), // 1..0
        0x28 => 0x1C,                         // Enter
        0x29 => 0x01,                         // Escape
        0x2A => 0x0E,                         // Backspace
        0x2B => 0x0F,                         // Tab
        0x2C => 0x39,                         // Space
        0x2D..=0x2E => 0x0C + (usage - 0x2D), // Minus, equals
        0x2F..=0x30 => 0x1A + (usage - 0x2F), // Brackets
        0x31 => 0x2B,                         // Backslash
        0x33..=0x35 => 0x27 + (usage - 0x33), // Semicolon, quote, grave
        0x36..=0x38 => 0x33 + (usage - 0x36), // Comma, period, slash
        _ => return None,
    })
}

/// Map USB HID Usage Page 0x07 keyboard usage code (including synthetic
/// modifier usages `0xE0..=0xE7` emitted by [`dispatch_hid_keyboard_report_for`])
/// into a Linux `KEY_*` input event code for `/dev/input/event0`.
pub fn hid_usage_to_linux_keycode(usage: u8) -> Option<u16> {
    if let Some(scancode) = hid_console_scancode(usage) {
        // Linux input-event-codes.h matches non-extended PS/2 Set 1 make codes 1:1.
        return Some(u16::from(scancode));
    }
    Some(match usage {
        0x39 => 58,  // KEY_CAPSLOCK (Set 1: 0x3A)
        0xE0 => 29,  // KEY_LEFTCTRL (Set 1: 0x1D)
        0xE1 => 42,  // KEY_LEFTSHIFT (Set 1: 0x2A)
        0xE2 => 56,  // KEY_LEFTALT (Set 1: 0x38)
        0xE3 => 125, // KEY_LEFTMETA (Set 1: E0 5B)
        0xE4 => 97,  // KEY_RIGHTCTRL (Set 1: E0 1D)
        0xE5 => 54,  // KEY_RIGHTSHIFT (Set 1: 0x36)
        0xE6 => 100, // KEY_RIGHTALT (Set 1: E0 38)
        0xE7 => 126, // KEY_RIGHTMETA (Set 1: E0 5C)
        _ => return None,
    })
}

/// Diff a USB HID Boot Keyboard report for a specific `(slot_id, dci)` endpoint
/// against its previous state while preserving aggregate pressed keys across
/// multiple concurrently attached USB keyboards. Runs with zero heap allocation
/// so it is safe to invoke from timer-interrupt context.
pub fn dispatch_hid_keyboard_report_for(
    endpoint_key: u16,
    report: &[u8],
) -> Option<HidKeyboardReport> {
    let parsed = decode_hid_boot_keyboard(report)?;
    if parsed.rollover_error {
        return Some(parsed);
    }
    let (
        prev_agg_mods,
        prev_agg_keys,
        prev_agg_len,
        prev_ep_keys,
        new_agg_mods,
        new_agg_keys,
        new_agg_len,
    ) = with_hid_keyboard_states(|states| {
        let (pm, pk, pl) = aggregate_keyboard_state(states);
        let prev_ep_keys = if let Some(entry) = states
            .iter_mut()
            .flatten()
            .find(|s| s.endpoint_key == endpoint_key)
        {
            let old = entry.keycodes;
            entry.modifiers = parsed.modifiers;
            entry.keycodes = parsed.keycodes;
            old
        } else {
            if let Some(slot) = states.iter_mut().find(|s| s.is_none()) {
                *slot = Some(HidEndpointKbdState {
                    endpoint_key,
                    modifiers: parsed.modifiers,
                    keycodes: parsed.keycodes,
                });
            }
            [0u8; 6]
        };
        let (nm, nk, nl) = aggregate_keyboard_state(states);
        (pm, pk, pl, prev_ep_keys, nm, nk, nl)
    });
    let key_fwd = load_hid_key_fwd();

    // Emit modifier press/release transitions using aggregate modifier state (0xE0..=0xE7).
    if let Some(fwd) = key_fwd {
        let changed_mods = prev_agg_mods ^ new_agg_mods;
        if changed_mods != 0 {
            for bit in 0u8..8 {
                let mask = 1u8 << bit;
                if (changed_mods & mask) != 0 {
                    fwd(0xE0 + bit, (new_agg_mods & mask) != 0);
                }
            }
        }
    }

    // Emit key-up only for usages no longer pressed on ANY attached keyboard.
    if let Some(fwd) = key_fwd {
        for &old_usage in &prev_agg_keys[..prev_agg_len] {
            if old_usage != 0 && !new_agg_keys[..new_agg_len].contains(&old_usage) {
                fwd(old_usage, false);
            }
        }
    }

    // Emit key-down (and console ASCII) for newly pressed usages on this endpoint.
    // USB HID 1.11 Appendix C states keyboard array order has no significance:
    // detect any newly pressed Caps Lock transition once BEFORE translating
    // printable keys, and deduplicate repeated usages within the same report.
    let shift = (new_agg_mods & 0x22) != 0;
    let ctrl = (new_agg_mods & 0x11) != 0;
    if parsed.keycodes.contains(&0x39) && !prev_ep_keys.contains(&0x39) {
        crate::keyboard::toggle_usb_caps_lock();
    }
    for (idx, &usage) in parsed.keycodes.iter().enumerate() {
        if usage == 0 || prev_ep_keys.contains(&usage) || parsed.keycodes[..idx].contains(&usage) {
            continue;
        }
        if usage != 0x39 {
            if let Some(scancode) = hid_console_scancode(usage) {
                crate::keyboard::push_usb_key(scancode, shift, ctrl);
            }
        }
        if !prev_agg_keys[..prev_agg_len].contains(&usage) {
            if let Some(fwd) = key_fwd {
                fwd(usage, true);
            }
        }
    }
    Some(parsed)
}

/// Convenience wrapper for single-keyboard / default endpoint `0`.
pub fn dispatch_hid_keyboard_report(report: &[u8]) -> Option<HidKeyboardReport> {
    dispatch_hid_keyboard_report_for(0, report)
}

/// Retire every tracked HID keyboard endpoint belonging to disconnected xHCI
/// `slot_id` and emit key-up transitions for any modifier or keycode no longer
/// held on any remaining connected keyboard. Runs with zero heap allocation.
pub fn disconnect_hid_keyboard_slot(slot_id: u8) {
    let Some((prev_agg_mods, prev_agg_keys, prev_agg_len, new_agg_mods, new_agg_keys, new_agg_len)) =
        with_hid_keyboard_states(|states| {
            let (pm, pk, pl) = aggregate_keyboard_state(states);
            let mut removed = false;
            for slot in states.iter_mut() {
                if let Some(entry) = *slot {
                    if ((entry.endpoint_key >> 8) as u8) == slot_id {
                        *slot = None;
                        removed = true;
                    }
                }
            }
            if !removed {
                return None;
            }
            let (nm, nk, nl) = aggregate_keyboard_state(states);
            Some((pm, pk, pl, nm, nk, nl))
        })
    else {
        return;
    };
    let Some(fwd) = load_hid_key_fwd() else {
        return;
    };
    let released_mods = prev_agg_mods & !new_agg_mods;
    if released_mods != 0 {
        for bit in 0u8..8 {
            if (released_mods & (1u8 << bit)) != 0 {
                fwd(0xE0 + bit, false);
            }
        }
    }
    for &old_usage in &prev_agg_keys[..prev_agg_len] {
        if old_usage != 0 && !new_agg_keys[..new_agg_len].contains(&old_usage) {
            fwd(old_usage, false);
        }
    }
}

/// Decode a USB HID Boot Mouse report for a specific `(slot_id, dci)` endpoint
/// and forward into the registered `evdev` aggregator (which publishes the unified
/// aggregate button mask to both `/dev/input/event1` and `/dev/input/mice`), or
/// fall back to the legacy pointer ring when no aggregator is registered.
pub fn dispatch_hid_mouse_report_for(endpoint_key: u16, report: &[u8]) -> Option<HidMouseReport> {
    let parsed = decode_hid_boot_mouse(report)?;
    if let Some(fwd) = load_hid_mouse_fwd() {
        fwd(
            endpoint_key,
            parsed.dx,
            parsed.dy,
            parsed.wheel,
            parsed.buttons & 0x07,
        );
    } else {
        crate::keyboard::push_mouse_packet(crate::keyboard::MousePacket {
            buttons: parsed.buttons & 0x07,
            dx: i16::from(parsed.dx),
            dy: i16::from(parsed.dy),
            wheel: parsed.wheel,
        });
    }
    Some(parsed)
}

/// Convenience wrapper for single-mouse / default endpoint `0x0100`.
pub fn dispatch_hid_mouse_report(report: &[u8]) -> Option<HidMouseReport> {
    dispatch_hid_mouse_report_for(0x0100, report)
}

/// Decode a USB HID absolute tablet report for a specific `(slot_id, dci)` endpoint
/// and forward into the registered `evdev` aggregator.
pub fn dispatch_hid_tablet_report_for(endpoint_key: u16, report: &[u8]) -> Option<HidTabletReport> {
    let parsed = decode_hid_usb_tablet(report)?;
    if let Some(fwd) = load_hid_tablet_fwd() {
        fwd(
            endpoint_key,
            parsed.x,
            parsed.y,
            parsed.wheel,
            parsed.buttons,
        );
    }
    Some(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xhci_ring_wrap_descriptors_hid_and_msc_bot() {
        let mut ring = XhciRing::new(4, 0x0010_0000).unwrap();
        assert!(ring.current_cycle());
        // Fill 3 normal slots -> slot 3 becomes Link TRB and cycle toggles to false.
        let (i0, p0) = ring.enqueue(0x1000, 0, TRB_TYPE_NOOP_CMD, 0);
        let (i1, _) = ring.enqueue(0x2000, 0, TRB_TYPE_ENABLE_SLOT_CMD, 0);
        let (i2, _) = ring.enqueue(0x3000, 0, TRB_TYPE_ADDRESS_DEV_CMD, 0);
        assert_eq!((i0, i1, i2), (0, 1, 2));
        assert_eq!(p0, 0x0010_0000);
        assert!(!ring.current_cycle());
        assert_eq!(ring.entries()[3].trb_type(), TRB_TYPE_LINK);
        assert!(ring.entries()[3].cycle());

        // Next enqueue wraps to index 0 with toggled cycle bit (false).
        let (i3, _) = ring.enqueue(0x4000, 0, TRB_TYPE_NORMAL, 0);
        assert_eq!(i3, 0);
        assert!(!ring.entries()[0].cycle());

        // SuperSpeed connected+enabled PORTSC
        let ps = decode_portsc((4 << 10) | 0b11);
        assert!(ps.connected && ps.enabled && ps.speed == UsbSpeed::SuperSpeed);

        // USB Device Descriptor
        let raw_dev = [
            18, 1, 0x00, 0x03, 0, 0, 0, 9, 0x27, 0x06, 0x01, 0x00, 0x00, 0x01, 1, 2, 3, 1,
        ];
        let desc = parse_usb_device_descriptor(&raw_dev).unwrap();
        assert_eq!(desc.usb_bcd, 0x0300);
        assert_eq!(desc.vendor_id, 0x0627);

        // HID keyboard + mouse
        let kbd = decode_hid_boot_keyboard(&[0x02, 0, 0x04, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(kbd.modifiers, 0x02);
        assert_eq!(kbd.keycodes[0], 0x04);
        assert!(!kbd.rollover_error);
        let mouse = decode_hid_boot_mouse(&[0x01, 0xFE, 0x05, 0xFF]).unwrap();
        assert_eq!(
            (mouse.buttons, mouse.dx, mouse.dy, mouse.wheel),
            (1, -2, 5, -1)
        );

        // Mass Storage CBW/CSW
        let cbw = encode_msc_cbw(0xABCD, 512, true, 0, &[0x28, 0, 0, 0, 0, 0, 0, 0, 1, 0]).unwrap();
        assert_eq!(&cbw[0..4], b"USBC");
        let mut csw_raw = [0u8; 13];
        csw_raw[0..4].copy_from_slice(&USB_MSC_CSW_SIGNATURE.to_le_bytes());
        csw_raw[4..8].copy_from_slice(&0xABCDu32.to_le_bytes());
        let csw = decode_msc_csw(&csw_raw).unwrap();
        assert_eq!((csw.tag, csw.data_residue, csw.status), (0xABCD, 0, 0));
    }

    #[test]
    fn xhci_us_console_matches_ps2_shift_and_ctrl() {
        use crate::keyboard;
        let _console = keyboard::CONSOLE_TEST_LOCK.lock();
        let saved = keyboard::console_kb_mode();
        keyboard::set_console_kb_mode(keyboard::KB_MODE_XLATE);
        keyboard::clear();

        // Shift+1, Ctrl+D, Ctrl+Shift+C with a release between chords.
        for scancode in [
            0x2A, 0x02, 0x82, 0xAA, 0x1D, 0x20, 0xA0, 0x9D, 0x1D, 0x36, 0x2E, 0xAE, 0xB6, 0x9D,
        ] {
            keyboard::push_scancode(scancode);
        }
        let mut ps2 = [0; 3];
        assert_eq!(keyboard::read_buf(&mut ps2), 3);
        assert_eq!(ps2, [b'!', 0x04, 0x03]);

        let tap = |modifiers, usage| {
            let press = [modifiers, 0, usage, 0, 0, 0, 0, 0];
            dispatch_hid_keyboard_report_for(0x0803, &press).unwrap();
            dispatch_hid_keyboard_report_for(0x0803, &[0; 8]).unwrap();
        };
        tap(0x02, 0x1E);
        tap(0x01, 0x07);
        tap(0x30, 0x06);
        let mut usb = [0; 3];
        assert_eq!(keyboard::read_buf(&mut usb), 3);
        assert_eq!(usb, ps2);

        // US keyboard usages in order, skipping the non-US key at 0x32.
        let plain = b"abcdefghijklmnopqrstuvwxyz1234567890\n\x1b\x08\t -=[]\\;'\x60,./";
        let shifted = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()\n\x1b\x08\t _+{}|:\"~<>?";
        for (mods, expected) in [(0, plain), (0x20, shifted)] {
            for usage in (0x04..=0x38).filter(|&u| u != 0x32) {
                tap(mods, usage);
            }
            let mut output = [0; 52];
            assert_eq!(keyboard::read_buf(&mut output), expected.len());
            assert_eq!(&output, expected);
            assert_eq!(keyboard::read_char(), None);
        }

        disconnect_hid_keyboard_slot(8);
        keyboard::set_console_kb_mode(saved);
    }

    #[test]
    fn xhci_lockfree_hid_forwarders_and_keyboard_disconnect() {
        use core::sync::atomic::AtomicU64;
        static KEY_EVENTS: AtomicU64 = AtomicU64::new(0);
        static LAST_PRESS: AtomicUsize = AtomicUsize::new(0);
        static MOUSE_EVENTS: AtomicU64 = AtomicU64::new(0);
        static TABLET_EVENTS: AtomicU64 = AtomicU64::new(0);

        fn on_key(usage: u8, pressed: bool) {
            KEY_EVENTS.fetch_add(1, Ordering::Relaxed);
            if pressed {
                LAST_PRESS.store(usage as usize, Ordering::Relaxed);
            }
        }
        fn on_mouse(_ep: u16, _dx: i8, _dy: i8, _w: i8, _b: u8) {
            MOUSE_EVENTS.fetch_add(1, Ordering::Relaxed);
        }
        fn on_tablet(_ep: u16, _x: u16, _y: u16, _w: i8, _b: u8) {
            TABLET_EVENTS.fetch_add(1, Ordering::Relaxed);
        }

        register_hid_tablet_forwarder(on_tablet);

        // K_OFF suppresses console translation only. Serial and evdev stay
        // active, and switching back must not replay a held key.
        {
            use crate::keyboard;
            let _console = keyboard::CONSOLE_TEST_LOCK.lock();
            register_hid_evdev_forwarders(on_key, on_mouse);
            let saved = keyboard::console_kb_mode();
            keyboard::clear();
            let drops = keyboard::dropped_count();
            let ep = (7u16 << 8) | 3;
            let press = [0, 0, 0x04, 0, 0, 0, 0, 0];
            keyboard::set_console_kb_mode(keyboard::KB_MODE_OFF);
            assert!(dispatch_hid_keyboard_report_for(ep, &press).is_some());
            assert_eq!(KEY_EVENTS.load(Ordering::Relaxed), 1);
            assert_eq!(keyboard::available(), 0);
            assert_eq!(keyboard::dropped_count(), drops);
            assert!(keyboard::push_char(b's'));
            keyboard::set_console_kb_mode(keyboard::KB_MODE_XLATE);
            assert!(dispatch_hid_keyboard_report_for(ep, &press).is_some());
            assert_eq!(keyboard::read_char(), Some(b's'));
            assert_eq!(keyboard::read_char(), None);
            assert!(dispatch_hid_keyboard_report_for(ep, &[0; 8]).is_some());
            assert!(dispatch_hid_keyboard_report_for(ep, &press).is_some());
            assert_eq!(keyboard::read_char(), Some(b'a'));
            disconnect_hid_keyboard_slot(7);
            assert_eq!(KEY_EVENTS.load(Ordering::Relaxed), 4);

            // Shift+1 yields a character only in the console. The input
            // forwarder still receives the modifier and raw digit usage.
            dispatch_hid_keyboard_report_for(ep, &[2, 0, 0x1E, 0, 0, 0, 0, 0]).unwrap();
            assert_eq!(LAST_PRESS.load(Ordering::Relaxed), 0x1E);
            assert_eq!(keyboard::read_char(), Some(b'!'));
            disconnect_hid_keyboard_slot(7);
            assert_eq!(KEY_EVENTS.load(Ordering::Relaxed), 8);

            // USB Caps Lock (0x39) respects K_OFF suppression, and toggles
            // console uppercase state for letters once translation is active.
            keyboard::set_console_kb_mode(keyboard::KB_MODE_OFF);
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x39, 0, 0, 0, 0, 0]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            keyboard::set_console_kb_mode(keyboard::KB_MODE_XLATE);
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x04, 0, 0, 0, 0, 0]).unwrap();
            assert_eq!(keyboard::read_char(), Some(b'a'));
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();

            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x39, 0, 0, 0, 0, 0]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x04, 0, 0, 0, 0, 0]).unwrap();
            assert_eq!(keyboard::read_char(), Some(b'A'));
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            // Toggle Caps Lock back off so global console state is restored.
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x39, 0, 0, 0, 0, 0]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x04, 0, 0, 0, 0, 0]).unwrap();
            assert_eq!(keyboard::read_char(), Some(b'a'));
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();

            // USB HID 1.11 Appendix C: simultaneous Caps Lock + 'a' must produce
            // identical uppercase 'A' regardless of array order or duplicate 0x39.
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x39, 0x04, 0, 0, 0, 0]).unwrap();
            assert_eq!(keyboard::read_char(), Some(b'A'));
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            // Toggle Caps Lock back off.
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x39, 0, 0, 0, 0, 0]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x04, 0x39, 0, 0, 0, 0]).unwrap();
            assert_eq!(keyboard::read_char(), Some(b'A'));
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            // Duplicate Caps Lock entries in one report must toggle only once (back off).
            dispatch_hid_keyboard_report_for(ep, &[0, 0, 0x39, 0x39, 0x04, 0, 0, 0]).unwrap();
            assert_eq!(keyboard::read_char(), Some(b'a'));
            dispatch_hid_keyboard_report_for(ep, &[0; 8]).unwrap();
            disconnect_hid_keyboard_slot(7);

            // Production evdev mapping covers punctuation, Caps Lock, and right Ctrl/Alt.
            assert_eq!(hid_usage_to_linux_keycode(0x2D), Some(0x0C)); // Minus
            assert_eq!(hid_usage_to_linux_keycode(0x38), Some(0x35)); // Slash
            assert_eq!(hid_usage_to_linux_keycode(0x39), Some(58)); // KEY_CAPSLOCK
            assert_eq!(hid_usage_to_linux_keycode(0xE4), Some(97)); // KEY_RIGHTCTRL
            assert_eq!(hid_usage_to_linux_keycode(0xE6), Some(100)); // KEY_RIGHTALT

            XHCI_HID_KEY_FWD.store(0, Ordering::Release);
            keyboard::set_console_kb_mode(saved);
        }

        // Mouse and tablet reports dispatch lock-free through AtomicUsize forwarders.
        assert!(dispatch_hid_mouse_report_for(0x0203, &[0x01, 4, 2, 0]).is_some());
        assert_eq!(MOUSE_EVENTS.load(Ordering::Relaxed), 1);

        assert!(
            dispatch_hid_tablet_report_for(0x0303, &[0x01, 0x10, 0x20, 0x30, 0x40, 0]).is_some()
        );
        assert_eq!(TABLET_EVENTS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn xhci_ring_try_enqueue_enforces_full_and_advances_dequeue() {
        let mut ring = XhciRing::new(4, 0x8000_0000).unwrap();
        assert_eq!(ring.usable_capacity(), 3);
        assert!(ring.try_enqueue(1, 0, TRB_TYPE_NOOP_CMD, 0).is_some());
        assert!(ring.try_enqueue(2, 0, TRB_TYPE_NOOP_CMD, 0).is_some());
        assert!(ring.try_enqueue(3, 0, TRB_TYPE_NOOP_CMD, 0).is_some());
        // Ring is now full (3 in-flight TRBs, slot 3 is Link TRB); must fail closed.
        assert!(ring.try_enqueue(4, 0, TRB_TYPE_NOOP_CMD, 0).is_none());
        assert_eq!(ring.in_flight(), 3);
        // Completing 2 TRBs frees space without overwriting in-flight entries.
        ring.advance_dequeue(2);
        assert_eq!(ring.in_flight(), 1);
        assert_eq!(ring.dequeue_index(), 2);
        assert!(ring.try_enqueue(4, 0, TRB_TYPE_NOOP_CMD, 0).is_some());
    }
}
