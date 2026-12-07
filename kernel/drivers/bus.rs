//! Unified Device/Driver Model, Bus Core, Hotplug Uevents, Hardware RTC/CMOS & Watchdog.
//!
//! Provides Linux-style bus/device/driver matching with hotplug `uevent` payload
//! generation (suitable for `NETLINK_KOBJECT_UEVENT`), a hardware CMOS/RTC
//! BCD/binary clock & alarm decoder, and a hardware watchdog timer state machine
//! (`iTCO` / `i6300esb` compatible semantics with `nowayout` lock).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use spin::Mutex;

// ============================================================================
// Unified Bus / Device / Driver Model
// ============================================================================

/// Hardware bus classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusType {
    Pci,
    Virtio,
    Usb,
    Platform,
    I2c,
}

impl BusType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pci => "pci",
            Self::Virtio => "virtio",
            Self::Usb => "usb",
            Self::Platform => "platform",
            Self::I2c => "i2c",
        }
    }
}

/// Hotplug uevent action verb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UeventAction {
    Add,
    Remove,
    Bind,
    Unbind,
    Change,
}

impl UeventAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Remove => "remove",
            Self::Bind => "bind",
            Self::Unbind => "unbind",
            Self::Change => "change",
        }
    }
}

/// Hardware device descriptor registered on a bus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceDescriptor {
    pub dev_id: u32,
    pub bus: BusType,
    pub vendor_id: u16,
    pub product_id: u16,
    pub class_code: u32,
    pub devpath: String,
    pub bound_driver: Option<&'static str>,
}

/// Driver match rule against `(bus, vendor_id, product_id, class_code)`.
/// `0xFFFF` / `0` act as wildcards for vendor/product/class respectively.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverIdTable {
    pub bus: BusType,
    pub vendor_id: u16,
    pub product_id: u16,
    pub class_code: u32,
}

impl DriverIdTable {
    pub const ANY_ID: u16 = 0xFFFF;

    pub fn matches(&self, dev: &DeviceDescriptor) -> bool {
        if self.bus != dev.bus {
            return false;
        }
        if self.vendor_id != Self::ANY_ID && self.vendor_id != dev.vendor_id {
            return false;
        }
        if self.product_id != Self::ANY_ID && self.product_id != dev.product_id {
            return false;
        }
        if self.class_code != 0 && self.class_code != dev.class_code {
            return false;
        }
        true
    }
}

/// Registered device driver descriptor.
#[derive(Debug, Clone, Copy)]
pub struct DriverDescriptor {
    pub name: &'static str,
    pub id_table: &'static [DriverIdTable],
}

/// Format a NUL-separated Linux `kobject_uevent` payload (`ACTION=...`, `DEVPATH=...`, `SUBSYSTEM=...`, `SEQNUM=...`).
pub fn format_uevent_payload(action: UeventAction, dev: &DeviceDescriptor, seqnum: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let header = format!("{}@{}", action.as_str(), dev.devpath);
    out.extend_from_slice(header.as_bytes());
    out.push(0);
    for kv in [
        format!("ACTION={}", action.as_str()),
        format!("DEVPATH={}", dev.devpath),
        format!("SUBSYSTEM={}", dev.bus.as_str()),
        format!("SEQNUM={}", seqnum),
        format!(
            "MODALIAS={}:v{:04X}d{:04X}",
            dev.bus.as_str(),
            dev.vendor_id,
            dev.product_id
        ),
    ] {
        out.extend_from_slice(kv.as_bytes());
        out.push(0);
    }
    if let Some(drv) = dev.bound_driver {
        let kv = format!("DRIVER={}", drv);
        out.extend_from_slice(kv.as_bytes());
        out.push(0);
    }
    out
}

/// Central device/driver bus registry with hotplug uevent log.
pub struct DeviceBusRegistry {
    next_id: u32,
    seqnum: u64,
    devices: Vec<DeviceDescriptor>,
    drivers: Vec<DriverDescriptor>,
    uevent_log: Vec<Vec<u8>>,
}

impl DeviceBusRegistry {
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            seqnum: 0,
            devices: Vec::new(),
            drivers: Vec::new(),
            uevent_log: Vec::new(),
        }
    }

    fn emit_uevent(&mut self, action: UeventAction, dev: &DeviceDescriptor) {
        self.seqnum = self.seqnum.saturating_add(1);
        let payload = format_uevent_payload(action, dev, self.seqnum);
        if self.uevent_log.len() >= 128 {
            self.uevent_log.remove(0);
        }
        self.uevent_log.push(payload);
    }

    /// Register a hardware device, emit `add`, and automatically bind any matching driver.
    pub fn register_device(
        &mut self,
        bus: BusType,
        vendor_id: u16,
        product_id: u16,
        class_code: u32,
        devpath: &str,
    ) -> u32 {
        let dev_id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let mut dev = DeviceDescriptor {
            dev_id,
            bus,
            vendor_id,
            product_id,
            class_code,
            devpath: String::from(devpath),
            bound_driver: None,
        };
        self.emit_uevent(UeventAction::Add, &dev);

        if let Some(drv) = self
            .drivers
            .iter()
            .find(|d| d.id_table.iter().any(|rule| rule.matches(&dev)))
        {
            dev.bound_driver = Some(drv.name);
            self.emit_uevent(UeventAction::Bind, &dev);
        }
        self.devices.push(dev);
        dev_id
    }

    /// Register a driver and bind it to all currently unbound matching devices.
    pub fn register_driver(&mut self, drv: DriverDescriptor) -> usize {
        self.drivers.push(drv);
        let mut bound = 0usize;
        let mut newly_bound = Vec::new();
        for dev in self.devices.iter_mut() {
            if dev.bound_driver.is_none() && drv.id_table.iter().any(|rule| rule.matches(dev)) {
                dev.bound_driver = Some(drv.name);
                newly_bound.push(dev.clone());
                bound += 1;
            }
        }
        for dev in &newly_bound {
            self.emit_uevent(UeventAction::Bind, dev);
        }
        bound
    }

    /// Unregister a device, emitting `unbind` (if bound) and `remove`.
    pub fn unregister_device(&mut self, dev_id: u32) -> bool {
        let Some(pos) = self.devices.iter().position(|d| d.dev_id == dev_id) else {
            return false;
        };
        let dev = self.devices.remove(pos);
        if dev.bound_driver.is_some() {
            self.emit_uevent(UeventAction::Unbind, &dev);
        }
        self.emit_uevent(UeventAction::Remove, &dev);
        true
    }

    pub fn devices(&self) -> &[DeviceDescriptor] {
        &self.devices
    }

    pub fn uevent_log(&self) -> &[Vec<u8>] {
        &self.uevent_log
    }
}

impl Default for DeviceBusRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Global device/driver bus registry.
pub static GLOBAL_BUS_REGISTRY: Mutex<DeviceBusRegistry> = Mutex::new(DeviceBusRegistry::new());

// ============================================================================
// Hardware CMOS / MC146818 RTC Clock & Alarm Decoder
// ============================================================================

/// Decoded calendar date/time from an x86 MC146818 CMOS RTC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtcDateTime {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

#[inline]
const fn bcd_to_bin(val: u8) -> u8 {
    ((val >> 4) * 10) + (val & 0x0F)
}

/// Decode raw MC146818 CMOS registers `(sec, min, hour, day, month, year, century, status_b)`.
/// Handles both BCD and binary modes, 12-hour PM conversion, and century fallback.
pub fn decode_cmos_rtc(
    mut sec: u8,
    mut min: u8,
    mut hour: u8,
    mut day: u8,
    mut month: u8,
    mut year: u8,
    mut century: u8,
    status_b: u8,
) -> Option<RtcDateTime> {
    let is_binary = (status_b & 0x04) != 0;
    let is_24h = (status_b & 0x02) != 0;
    let pm_flag = (hour & 0x80) != 0;
    hour &= 0x7F;

    if !is_binary {
        sec = bcd_to_bin(sec);
        min = bcd_to_bin(min);
        hour = bcd_to_bin(hour);
        day = bcd_to_bin(day);
        month = bcd_to_bin(month);
        year = bcd_to_bin(year);
        if century != 0 {
            century = bcd_to_bin(century);
        }
    }
    if !is_24h {
        if pm_flag && hour < 12 {
            hour += 12;
        } else if !pm_flag && hour == 12 {
            hour = 0;
        }
    }
    if sec > 59 || min > 59 || hour > 23 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let full_year = if (19..=21).contains(&century) {
        (century as u16) * 100 + (year as u16)
    } else {
        2000 + (year as u16)
    };
    Some(RtcDateTime {
        year: full_year,
        month,
        day,
        hour,
        minute: min,
        second: sec,
    })
}

// ============================================================================
// Hardware Watchdog Timer Driver (iTCO / i6300esb compatible)
// ============================================================================

/// Hardware watchdog timer controller state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwWatchdog {
    pub enabled: bool,
    pub nowayout: bool,
    pub timeout_ms: u32,
    pub remaining_ms: u32,
    pub tripped: bool,
    pub keepalive_count: u64,
}

impl HwWatchdog {
    pub const MIN_TIMEOUT_MS: u32 = 1_000;
    pub const MAX_TIMEOUT_MS: u32 = 600_000;

    pub const fn new(timeout_ms: u32, nowayout: bool) -> Self {
        let clamped = if timeout_ms < Self::MIN_TIMEOUT_MS {
            Self::MIN_TIMEOUT_MS
        } else if timeout_ms > Self::MAX_TIMEOUT_MS {
            Self::MAX_TIMEOUT_MS
        } else {
            timeout_ms
        };
        Self {
            enabled: false,
            nowayout,
            timeout_ms: clamped,
            remaining_ms: clamped,
            tripped: false,
            keepalive_count: 0,
        }
    }

    pub fn enable(&mut self) {
        self.enabled = true;
        self.tripped = false;
        self.remaining_ms = self.timeout_ms;
    }

    /// Disable the watchdog. Returns `Err(())` if `nowayout` is locked.
    pub fn disable(&mut self) -> Result<(), ()> {
        if self.nowayout {
            return Err(());
        }
        self.enabled = false;
        Ok(())
    }

    /// Update timeout period and reload countdown.
    pub fn set_timeout_ms(&mut self, ms: u32) -> Result<(), ()> {
        if !(Self::MIN_TIMEOUT_MS..=Self::MAX_TIMEOUT_MS).contains(&ms) {
            return Err(());
        }
        self.timeout_ms = ms;
        self.remaining_ms = ms;
        Ok(())
    }

    /// Pet / keepalive the hardware watchdog timer.
    pub fn ping(&mut self) {
        if self.enabled && !self.tripped {
            self.remaining_ms = self.timeout_ms;
            self.keepalive_count = self.keepalive_count.saturating_add(1);
        }
    }

    /// Advance countdown by `delta_ms`; returns `true` if watchdog expired (reset trigger).
    pub fn tick(&mut self, delta_ms: u32) -> bool {
        if !self.enabled || self.tripped {
            return self.tripped;
        }
        if delta_ms >= self.remaining_ms {
            self.remaining_ms = 0;
            self.tripped = true;
            true
        } else {
            self.remaining_ms -= delta_ms;
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static VIRTIO_GPU_IDS: [DriverIdTable; 1] = [DriverIdTable {
        bus: BusType::Pci,
        vendor_id: 0x1AF4,
        product_id: 0x1050,
        class_code: 0,
    }];

    #[test]
    fn bus_registry_matching_uevent_rtc_and_hw_watchdog() {
        let mut reg = DeviceBusRegistry::new();
        let id = reg.register_device(
            BusType::Pci,
            0x1AF4,
            0x1050,
            0x038000,
            "/devices/pci0000:00/00:02.0",
        );
        assert_eq!(reg.devices().len(), 1);
        assert!(reg.devices()[0].bound_driver.is_none());

        let bound = reg.register_driver(DriverDescriptor {
            name: "virtio-gpu",
            id_table: &VIRTIO_GPU_IDS,
        });
        assert_eq!(bound, 1);
        assert_eq!(reg.devices()[0].bound_driver, Some("virtio-gpu"));
        assert_eq!(reg.uevent_log().len(), 2); // add + bind

        assert!(reg.unregister_device(id));
        assert_eq!(reg.uevent_log().len(), 4); // + unbind + remove

        // CMOS BCD 24h decoding: 2026-12-07 16:45:30
        let dt = decode_cmos_rtc(0x30, 0x45, 0x16, 0x07, 0x12, 0x26, 0x20, 0x02).unwrap();
        assert_eq!(
            dt,
            RtcDateTime {
                year: 2026,
                month: 12,
                day: 7,
                hour: 16,
                minute: 45,
                second: 30,
            }
        );

        // Hardware watchdog nowayout + keepalive + expiry
        let mut wdt = HwWatchdog::new(5_000, true);
        wdt.enable();
        assert!(wdt.disable().is_err());
        assert!(!wdt.tick(3_000));
        wdt.ping();
        assert_eq!(wdt.keepalive_count, 1);
        assert!(!wdt.tick(3_000));
        assert!(wdt.tick(2_000));
        assert!(wdt.tripped);
    }
}
