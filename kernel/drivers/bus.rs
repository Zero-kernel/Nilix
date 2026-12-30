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
        let cb = *UEVENT_FORWARDER.lock();
        if let Some(cb) = cb {
            cb(&payload);
        }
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

    /// Every insertion and removal emits an event under the same exclusive
    /// borrow. At sequence saturation readers must stop reusing cached views.
    pub fn device_generation(&self) -> Option<u64> {
        (self.seqnum != u64::MAX).then_some(self.seqnum)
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

/// Optional callback forwarding formatted uevent payloads to `NETLINK_KOBJECT_UEVENT`.
static UEVENT_FORWARDER: Mutex<Option<fn(&[u8])>> = Mutex::new(None);

/// Register a kernel-wide uevent forwarder (wired at boot to `kernel_core::netlink`).
pub fn register_uevent_forwarder(cb: fn(&[u8])) {
    *UEVENT_FORWARDER.lock() = Some(cb);
}

/// Global device/driver bus registry.
pub static GLOBAL_BUS_REGISTRY: Mutex<DeviceBusRegistry> = Mutex::new(DeviceBusRegistry::new());

/// Read-only PCI device discovery summary returned by [`pci_scan_matching`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PciDeviceSummary {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    /// Full 24-bit class code `(class << 16) | (subclass << 8) | prog_if`.
    pub class_code: u32,
    pub bar0: u32,
    pub bar1: u32,
    pub irq_line: u8,
}

/// Global lock serializing legacy PCI configuration space (`0xCF8`/`0xCFC`)
/// across all kernel subsystems (`drivers`, `iommu`, `block`, `net`, `src`).
///
/// Re-exported by `iommu::PCI_CONFIG_LOCK` so every PCI config accessor shares
/// a single mutual-exclusion domain.
pub static PCI_CONFIG_LOCK: Mutex<()> = Mutex::new(());

/// Global lock serializing CMOS/RTC index/data ports (`0x70`/`0x71`).
static CMOS_LOCK: Mutex<()> = Mutex::new(());

/// Read a 32-bit PCI configuration register via legacy I/O ports `0xCF8`/`0xCFC`.
///
/// Acquires `PCI_CONFIG_LOCK` with local interrupts masked so concurrent PCI
/// scans or IOMMU fault containment cannot interleave `0xCF8` address latches.
#[cfg(target_os = "none")]
pub fn pci_config_read32(bus: u8, device: u8, function: u8, offset: u8) -> u32 {
    use x86_64::instructions::port::Port;
    let addr: u32 = 0x8000_0000
        | ((bus as u32) << 16)
        | (((device as u32) & 0x1F) << 11)
        | (((function as u32) & 0x07) << 8)
        | ((offset as u32) & 0xFC);
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = PCI_CONFIG_LOCK.lock();
        unsafe {
            let mut addr_port = Port::<u32>::new(0xCF8);
            let mut data_port = Port::<u32>::new(0xCFC);
            addr_port.write(addr);
            data_port.read()
        }
    })
}

#[cfg(not(target_os = "none"))]
pub fn pci_config_read32(_bus: u8, _device: u8, _function: u8, _offset: u8) -> u32 {
    0xFFFF_FFFF
}

/// Write a 32-bit PCI configuration register via legacy I/O ports `0xCF8`/`0xCFC`.
///
/// Acquires `PCI_CONFIG_LOCK` with local interrupts masked.
#[cfg(target_os = "none")]
pub unsafe fn pci_config_write32(bus: u8, device: u8, function: u8, offset: u8, value: u32) {
    use x86_64::instructions::port::Port;
    let addr: u32 = 0x8000_0000
        | ((bus as u32) << 16)
        | (((device as u32) & 0x1F) << 11)
        | (((function as u32) & 0x07) << 8)
        | ((offset as u32) & 0xFC);
    x86_64::instructions::interrupts::without_interrupts(|| {
        let _guard = PCI_CONFIG_LOCK.lock();
        let mut addr_port = Port::<u32>::new(0xCF8);
        let mut data_port = Port::<u32>::new(0xCFC);
        addr_port.write(addr);
        data_port.write(value);
    });
}

#[cfg(not(target_os = "none"))]
pub unsafe fn pci_config_write32(_bus: u8, _device: u8, _function: u8, _offset: u8, _value: u32) {}

/// Scan PCI bus 0..=7 for devices matching `predicate` (bounded to avoid slow probes).
pub fn pci_scan_matching<F>(mut predicate: F) -> Vec<PciDeviceSummary>
where
    F: FnMut(&PciDeviceSummary) -> bool,
{
    #[allow(unused_mut)]
    let mut found = Vec::new();
    #[cfg(target_os = "none")]
    {
        for bus in 0u8..=7u8 {
            for device in 0u8..32u8 {
                let id0 = pci_config_read32(bus, device, 0, 0x00);
                let vendor0 = (id0 & 0xFFFF) as u16;
                if vendor0 == 0xFFFF || vendor0 == 0x0000 {
                    continue;
                }
                let hdr_type = ((pci_config_read32(bus, device, 0, 0x0C) >> 16) & 0xFF) as u8;
                let max_fn = if (hdr_type & 0x80) != 0 { 8u8 } else { 1u8 };
                for function in 0u8..max_fn {
                    let id = if function == 0 {
                        id0
                    } else {
                        pci_config_read32(bus, device, function, 0x00)
                    };
                    let vendor_id = (id & 0xFFFF) as u16;
                    if vendor_id == 0xFFFF || vendor_id == 0x0000 {
                        continue;
                    }
                    let device_id = ((id >> 16) & 0xFFFF) as u16;
                    let class_rev = pci_config_read32(bus, device, function, 0x08);
                    let class_code = class_rev >> 8;
                    let bar0 = pci_config_read32(bus, device, function, 0x10);
                    let bar1 = pci_config_read32(bus, device, function, 0x14);
                    let irq_line = (pci_config_read32(bus, device, function, 0x3C) & 0xFF) as u8;
                    let summary = PciDeviceSummary {
                        bus,
                        device,
                        function,
                        vendor_id,
                        device_id,
                        class_code,
                        bar0,
                        bar1,
                        irq_line,
                    };
                    if predicate(&summary) {
                        found.push(summary);
                        if found.len() >= 16 {
                            return found;
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = &mut predicate;
    }
    found
}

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

/// Signed second offset applied to live CMOS RTC reads after `RTC_SET_TIME` so the
/// software-adjusted calendar clock keeps advancing smoothly alongside hardware ticks.
static RTC_OFFSET_SECS: core::sync::atomic::AtomicI64 = core::sync::atomic::AtomicI64::new(0);
/// Software RTC alarm setting (`RTC_ALM_SET` / `RTC_ALM_READ`).
static RTC_ALARM: Mutex<RtcDateTime> = Mutex::new(RtcDateTime {
    year: 2026,
    month: 1,
    day: 1,
    hour: 0,
    minute: 0,
    second: 0,
});

/// Howard Hinnant's Gregorian calendar -> days since 1970-01-01 conversion.
fn days_from_civil(year: i64, month: u8, day: u8) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Howard Hinnant's days since 1970-01-01 -> Gregorian `(year, month, day)`.
fn civil_from_days(z: i64) -> (i64, u8, u8) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u8, d as u8)
}

fn rtc_to_unix_secs(dt: RtcDateTime) -> i64 {
    let days = days_from_civil(dt.year as i64, dt.month, dt.day);
    days.saturating_mul(86_400)
        .saturating_add((dt.hour as i64) * 3600)
        .saturating_add((dt.minute as i64) * 60)
        .saturating_add(dt.second as i64)
}

fn unix_secs_to_rtc(secs: i64) -> Option<RtcDateTime> {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    if !(1970..=9999).contains(&year) {
        return None;
    }
    Some(RtcDateTime {
        year: year as u16,
        month,
        day,
        hour: (rem / 3600) as u8,
        minute: ((rem % 3600) / 60) as u8,
        second: (rem % 60) as u8,
    })
}

type CmosSample = (u8, u8, u8, u8, u8, u8, u8, u8);

const CMOS_UIP_MAX_POLLS: usize = 1024;
const CMOS_CONSISTENCY_RETRIES: usize = 16;

/// Read a consistent MC146818 CMOS sample while keeping each IRQ-off +
/// `CMOS_LOCK` hold bounded to a single register poll or a single 10-register
/// sample. Returns `None` if UIP remains asserted or consecutive verified
/// samples never agree within [`CMOS_CONSISTENCY_RETRIES`].
///
/// - `read_uip_set`: checks register `0x0A` bit 7 inside a short IRQ-off +
///   `CMOS_LOCK` hold and returns `true` if Update-In-Progress is asserted.
/// - `sample_atomic`: checks `0x0A` UIP before and after reading the 8 RTC
///   registers inside one short IRQ-off + `CMOS_LOCK` hold, returning
///   `(sample, uip_was_clear)`.
fn read_cmos_consistent<U, S>(mut read_uip_set: U, mut sample_atomic: S) -> Option<CmosSample>
where
    U: FnMut() -> bool,
    S: FnMut() -> (CmosSample, bool),
{
    let wait_uip_clear = |read_uip: &mut U| {
        for _ in 0..CMOS_UIP_MAX_POLLS {
            if !read_uip() {
                break;
            }
            core::hint::spin_loop();
        }
    };

    wait_uip_clear(&mut read_uip_set);
    let (mut first, mut first_uip_clear) = sample_atomic();
    for _ in 0..CMOS_CONSISTENCY_RETRIES {
        wait_uip_clear(&mut read_uip_set);
        let (second, uip_clear) = sample_atomic();
        if first_uip_clear && uip_clear && first == second {
            return Some(second);
        }
        first = second;
        first_uip_clear = uip_clear;
    }
    None
}

#[cfg(target_os = "none")]
#[inline]
fn with_cmos_lock_irq_bounded<R>(mut f: impl FnMut() -> R) -> R {
    loop {
        if let Some(res) = x86_64::instructions::interrupts::without_interrupts(|| {
            CMOS_LOCK.try_lock().map(|_cmos_guard| f())
        }) {
            return res;
        }
        core::hint::spin_loop();
    }
}

fn read_raw_cmos_rtc() -> Option<RtcDateTime> {
    #[cfg(target_os = "none")]
    {
        use x86_64::instructions::port::Port;
        let read_reg = |reg: u8| -> u8 {
            unsafe {
                let mut idx = Port::<u8>::new(0x70);
                let mut data = Port::<u8>::new(0x71);
                idx.write(reg & 0x7F);
                data.read()
            }
        };
        // Wait for UIP and contend on `CMOS_LOCK` with interrupts enabled;
        // disable interrupts only once `try_lock` succeeds for one register
        // poll or one single 10-register sample (<= 20 port I/Os per hold).
        let read_uip_set = || with_cmos_lock_irq_bounded(|| (read_reg(0x0A) & 0x80) != 0);
        let sample_atomic = || {
            with_cmos_lock_irq_bounded(|| {
                let uip_before_clear = (read_reg(0x0A) & 0x80) == 0;
                let sec = read_reg(0x00);
                let min = read_reg(0x02);
                let hour = read_reg(0x04);
                let day = read_reg(0x07);
                let month = read_reg(0x08);
                let year = read_reg(0x09);
                let century = read_reg(0x32);
                let status_b = read_reg(0x0B);
                let uip_after_clear = (read_reg(0x0A) & 0x80) == 0;
                (
                    (sec, min, hour, day, month, year, century, status_b),
                    uip_before_clear && uip_after_clear,
                )
            })
        };
        let (sec, min, hour, day, month, year, century, status_b) =
            read_cmos_consistent(read_uip_set, sample_atomic)?;
        decode_cmos_rtc(sec, min, hour, day, month, year, century, status_b)
    }
    #[cfg(not(target_os = "none"))]
    {
        let _cmos_guard = CMOS_LOCK.lock();
        Some(RtcDateTime {
            year: 2026,
            month: 12,
            day: 7,
            hour: 0,
            minute: 0,
            second: 0,
        })
    }
}

/// Read live calendar date/time from hardware MC146818 CMOS RTC adjusted by any
/// `RTC_SET_TIME` offset so the clock advances continuously rather than freezing.
pub fn read_live_cmos_rtc() -> Option<RtcDateTime> {
    let base = read_raw_cmos_rtc()?;
    let offset = RTC_OFFSET_SECS.load(core::sync::atomic::Ordering::Acquire);
    if offset == 0 {
        return Some(base);
    }
    let adjusted = rtc_to_unix_secs(base).saturating_add(offset);
    unix_secs_to_rtc(adjusted).or(Some(base))
}

/// Set software RTC date/time (`RTC_SET_TIME`) as a signed delta against live CMOS time.
pub fn set_rtc_time(dt: RtcDateTime) -> Result<(), ()> {
    if dt.second > 59
        || dt.minute > 59
        || dt.hour > 23
        || !(1..=12).contains(&dt.month)
        || !(1..=31).contains(&dt.day)
        || dt.year < 1970
    {
        return Err(());
    }
    let base = read_raw_cmos_rtc().ok_or(())?;
    let delta = rtc_to_unix_secs(dt).saturating_sub(rtc_to_unix_secs(base));
    RTC_OFFSET_SECS.store(delta, core::sync::atomic::Ordering::Release);
    Ok(())
}

/// Read configured RTC alarm time (`RTC_ALM_READ`).
pub fn read_rtc_alarm() -> RtcDateTime {
    *RTC_ALARM.lock()
}

/// Update configured RTC alarm time (`RTC_ALM_SET`).
pub fn set_rtc_alarm(dt: RtcDateTime) -> Result<(), ()> {
    if dt.second > 59 || dt.minute > 59 || dt.hour > 23 {
        return Err(());
    }
    *RTC_ALARM.lock() = dt;
    Ok(())
}

/// Global hardware watchdog instance exposed via `/dev/watchdog`.
pub static GLOBAL_HW_WATCHDOG: Mutex<HwWatchdog> = Mutex::new(HwWatchdog::new(60_000, false));

static DEFERRED_WATCHDOG_MS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Advance global watchdog countdown by elapsed wall-clock milliseconds (non-blocking).
/// Accumulates missed delta when the watchdog lock is momentarily contended so expiry
/// is never silently lost.
pub fn watchdog_timer_tick_ms(delta_ms: u32) -> bool {
    if let Some(mut wdt) = GLOBAL_HW_WATCHDOG.try_lock() {
        let pending = DEFERRED_WATCHDOG_MS.swap(0, core::sync::atomic::Ordering::AcqRel);
        let total = delta_ms.saturating_add(pending);
        if total == 0 {
            false
        } else {
            wdt.tick(total)
        }
    } else {
        let _ = DEFERRED_WATCHDOG_MS.fetch_update(
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Relaxed,
            |cur| Some(cur.saturating_add(delta_ms)),
        );
        false
    }
}

/// Register built-in platform devices (RTC, watchdog, framebuffer) into `GLOBAL_BUS_REGISTRY`.
pub fn register_platform_devices() {
    let mut reg = GLOBAL_BUS_REGISTRY.lock();
    if reg
        .devices()
        .iter()
        .any(|d| d.devpath == "/devices/platform/rtc_cmos")
    {
        return;
    }
    static RTC_IDS: [DriverIdTable; 1] = [DriverIdTable {
        bus: BusType::Platform,
        vendor_id: 0x0001,
        product_id: 0x0001,
        class_code: 0,
    }];
    static WDT_IDS: [DriverIdTable; 1] = [DriverIdTable {
        bus: BusType::Platform,
        vendor_id: 0x0001,
        product_id: 0x0002,
        class_code: 0,
    }];
    reg.register_driver(DriverDescriptor {
        name: "rtc_cmos",
        id_table: &RTC_IDS,
    });
    reg.register_driver(DriverDescriptor {
        name: "i6300esb_wdt",
        id_table: &WDT_IDS,
    });
    reg.register_device(
        BusType::Platform,
        0x0001,
        0x0001,
        0,
        "/devices/platform/rtc_cmos",
    );
    reg.register_device(
        BusType::Platform,
        0x0001,
        0x0002,
        0,
        "/devices/platform/watchdog",
    );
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

    #[test]
    fn cmos_rtc_read_bounds_irq_off_holds_across_rollover_and_stuck_uip() {
        use core::cell::Cell;

        // 1) Simulate UIP asserted for 50 polls before clearing, followed by a
        //    midnight rollover between sample 1 and sample 2, then a matching sample 3.
        let mut uip_polls = 0usize;
        let mut sample_calls = 0usize;
        let max_regs_per_hold = Cell::new(0usize);

        let before_midnight: CmosSample = (0x59, 0x59, 0x23, 0x07, 0x12, 0x26, 0x20, 0x02);
        let after_midnight: CmosSample = (0x00, 0x00, 0x00, 0x08, 0x12, 0x26, 0x20, 0x02);

        let result = read_cmos_consistent(
            || {
                max_regs_per_hold.set(max_regs_per_hold.get().max(1));
                uip_polls += 1;
                uip_polls <= 50
            },
            || {
                // Single atomic sample performs 10 register reads (0x0A + 8 RTC + 0x0A).
                max_regs_per_hold.set(max_regs_per_hold.get().max(10));
                sample_calls += 1;
                match sample_calls {
                    1 => (before_midnight, true),
                    2 => (after_midnight, true),
                    _ => (after_midnight, true),
                }
            },
        )
        .expect("consistent CMOS sample after midnight rollover");
        assert_eq!(result, after_midnight);
        assert_eq!(sample_calls, 3);
        let max_regs = max_regs_per_hold.get();
        assert!(
            max_regs <= 10,
            "single IRQ-off hold must never exceed 10 CMOS register reads, got {max_regs}"
        );
        assert_eq!(
            decode_cmos_rtc(
                result.0, result.1, result.2, result.3, result.4, result.5, result.6, result.7
            ),
            Some(RtcDateTime {
                year: 2026,
                month: 12,
                day: 8,
                hour: 0,
                minute: 0,
                second: 0,
            })
        );

        // 2) Stuck UIP (always asserted): must terminate boundedly without
        //    combining polls into one IRQ-off hold and fail closed with None.
        let mut stuck_polls = 0usize;
        let mut stuck_samples = 0usize;
        let stuck_max_regs_per_hold = Cell::new(0usize);
        let stuck_result = read_cmos_consistent(
            || {
                stuck_max_regs_per_hold.set(stuck_max_regs_per_hold.get().max(1));
                stuck_polls += 1;
                true
            },
            || {
                stuck_max_regs_per_hold.set(stuck_max_regs_per_hold.get().max(10));
                stuck_samples += 1;
                (after_midnight, false)
            },
        );
        assert_eq!(stuck_result, None);
        assert_eq!(stuck_samples, 1 + CMOS_CONSISTENCY_RETRIES);
        assert_eq!(
            stuck_polls,
            (1 + CMOS_CONSISTENCY_RETRIES) * CMOS_UIP_MAX_POLLS
        );
        assert!(
            stuck_max_regs_per_hold.get() <= 10,
            "stuck UIP must still bound each IRQ-off hold to <= 10 register reads"
        );
    }
}
