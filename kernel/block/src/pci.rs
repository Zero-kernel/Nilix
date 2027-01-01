//! Minimal PCI helper for virtio-blk probing (CF8/CFC)
//!
//! Provides:
//! - pci_config_read32 / pci_config_write16 using legacy I/O ports
//! - probe_virtio_blk: scan PCI buses for virtio-blk (transitional 0x1001 / modern 0x1042)
//! - PCI capability parsing for virtio-pci modern transport

use core::arch::asm;

use crate::virtio::{VirtioPciAddrs, VirtioPciBarWindow};
use iommu::{attach_device_isolated, PciDeviceId};

const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

const VIRTIO_VENDOR: u16 = 0x1af4;
// 0x1001 is transitional (QEMU default) - may expose modern PCI capabilities
const VIRTIO_BLK_TRANSITIONAL: u16 = 0x1001;
const VIRTIO_BLK_MODERN: u16 = 0x1042;

const PCI_COMMAND_OFFSET: u8 = 0x04;
const PCI_COMMAND_MEMORY_SPACE: u16 = 0x02;
const PCI_COMMAND_BUS_MASTER: u16 = 0x04;
const PCI_BAR0_OFFSET: u8 = 0x10;
const PCI_SUBSYSTEM_ID: u8 = 0x2E; // VirtIO device type for transitional IDs only
const PCI_CAP_PTR: u8 = 0x34;

/// VirtIO PCI capability types (VirtIO 1.1 Section 4.1.4)
const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

/// Vendor-specific capability ID for VirtIO
const PCI_CAP_ID_VNDR: u8 = 0x09;

/// Write 32-bit value to an I/O port
#[inline]
unsafe fn outl(port: u16, val: u32) {
    asm!("out dx, eax", in("dx") port, in("eax") val, options(nostack, preserves_flags));
}

/// Read 32-bit value from an I/O port
#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    asm!("in eax, dx", out("eax") val, in("dx") port, options(nostack, preserves_flags));
    val
}

/// Build config address and read 32 bits from PCI configuration space.
///
/// # Arguments
/// * `bus` - PCI bus number (0-255)
/// * `dev` - Device number on the bus (0-31)
/// * `func` - Function number (0-7)
/// * `offset` - Register offset in configuration space (must be 4-byte aligned)
/// Internal unlocked 32-bit PCI config read. Caller must hold `iommu::PCI_CONFIG_LOCK`.
#[inline]
fn pci_config_read32_locked(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    let aligned = (offset & 0xFC) as u32;
    let address = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | aligned;
    unsafe {
        outl(PCI_CONFIG_ADDRESS, address);
        inl(PCI_CONFIG_DATA)
    }
}

/// Read 32 bits from PCI configuration space under `iommu::PCI_CONFIG_LOCK`
/// (IRQ-masked on bare metal).
pub fn pci_config_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let _pci_lock = iommu::PCI_CONFIG_LOCK.lock();
            pci_config_read32_locked(bus, dev, func, offset)
        })
    }
    #[cfg(not(target_os = "none"))]
    {
        let _pci_lock = iommu::PCI_CONFIG_LOCK.lock();
        pci_config_read32_locked(bus, dev, func, offset)
    }
}

/// Write 16 bits into PCI configuration space using a native 16-bit port write
/// (`0xCFC + (offset & 2)`) so adjacent W1C PCI Status bits are never clobbered.
///
/// Internal caller must already hold `iommu::PCI_CONFIG_LOCK`.
#[inline]
fn pci_config_write16_locked(bus: u8, dev: u8, func: u8, offset: u8, val: u16) {
    let aligned = (offset & 0xFC) as u32;
    let address = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | aligned;
    let data_port = PCI_CONFIG_DATA + u16::from(offset & 2);
    unsafe {
        outl(PCI_CONFIG_ADDRESS, address);
        outw(data_port, val);
    }
}

/// Write 16 bits into PCI configuration space under `iommu::PCI_CONFIG_LOCK`
/// (IRQ-masked on bare metal) using a native 16-bit port write (`0xCFC + (offset & 2)`).
pub fn pci_config_write16(bus: u8, dev: u8, func: u8, offset: u8, val: u16) {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let _pci_lock = iommu::PCI_CONFIG_LOCK.lock();
            pci_config_write16_locked(bus, dev, func, offset, val);
        });
    }
    #[cfg(not(target_os = "none"))]
    {
        let _pci_lock = iommu::PCI_CONFIG_LOCK.lock();
        pci_config_write16_locked(bus, dev, func, offset, val);
    }
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    core::arch::asm!("out dx, ax", in("dx") port, in("ax") val, options(nostack, preserves_flags));
}

/// Read 8-bit value from PCI configuration space.
#[inline]
fn pci_config_read8(bus: u8, dev: u8, func: u8, offset: u8) -> u8 {
    let shift = (offset & 3) * 8;
    (pci_config_read32_locked(bus, dev, func, offset & 0xFC) >> shift) as u8
}

/// Read 16-bit value from PCI configuration space.
#[inline]
fn pci_config_read16(bus: u8, dev: u8, func: u8, offset: u8) -> u16 {
    let shift = (offset & 2) * 8;
    (pci_config_read32_locked(bus, dev, func, offset & 0xFC) >> shift) as u16
}

/// Outcome of clearing PCI Memory Space Enable (MSE) and Bus Master Enable
/// (BME) and verifying the bits on config-space readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusMasterDisableOutcome {
    /// MSE and BME were cleared and verified zero on readback.
    Cleared,
    /// PCI vendor ID read back `0xFFFF`, indicating the function vanished
    /// (surprise removal / link down / unresponsive config space).
    DeviceGone,
    /// PCI vendor ID is still present (`!= 0xFFFF`), yet MSE or BME remained
    /// set on readback after writing zero to those bits.
    StillEnabled,
}

/// Classify a PCI config-space `(vendor_id, command)` readback after clearing
/// MSE and BME. Only `vendor_id == 0xFFFF` indicates `DeviceGone`; callers read
/// `command` before `vendor_id` so surprise removal mid-readback produces
/// `vendor_id == 0xFFFF`, while a failed `command == 0xFFFF` read on a still-
/// present device fails closed as `StillEnabled`.
#[inline]
pub(crate) fn classify_bus_master_readback(
    vendor_id: u16,
    command: u16,
) -> BusMasterDisableOutcome {
    if vendor_id == 0xFFFF {
        return BusMasterDisableOutcome::DeviceGone;
    }
    let disabled = PCI_COMMAND_MEMORY_SPACE | PCI_COMMAND_BUS_MASTER;
    if command & disabled == 0 {
        BusMasterDisableOutcome::Cleared
    } else {
        BusMasterDisableOutcome::StillEnabled
    }
}

/// Detach `pci_id` from the kernel IOMMU domain or prove it is completely
/// unattached across all domains under an active VT-d unit covering its exact
/// PCI scope.
///
/// Returns `true` iff `iommu::detach_device(pci_id)` succeeds (`Ok(())`), or
/// `DeviceNotAttached` is corroborated by `iommu::is_device_isolated_unattached`
/// confirming the covering active VT-d unit has a complete registry with no
/// attachment for `pci_id` in any domain (kernel or VM).
#[inline]
pub(crate) fn detach_or_verify_iommu_isolated(pci_id: PciDeviceId) -> bool {
    match iommu::detach_device(pci_id) {
        Ok(()) => true,
        Err(iommu::IommuError::DeviceNotAttached) => iommu::is_device_isolated_unattached(pci_id),
        Err(_) => false,
    }
}

/// True iff a present PCI device still has MSE/BME enabled with no IOMMU
/// isolation (`!iommu_contained`), leaving hardware DMA uncontained.
#[inline]
pub(crate) const fn is_uncontained_bme(
    outcome: BusMasterDisableOutcome,
    iommu_contained: bool,
) -> bool {
    matches!(outcome, BusMasterDisableOutcome::StillEnabled) && !iommu_contained
}

/// Fail closed with a halt ONLY when a present PCI device keeps MSE/BME set
/// and has no IOMMU containment (no active IOMMU or IOMMU detach failed).
/// `Cleared`, `DeviceGone` (`0xFFFF` surprise removal), and `StillEnabled` with
/// IOMMU containment remain non-panicking.
#[inline]
pub(crate) fn panic_if_uncontained_bme(
    pci_id: PciDeviceId,
    outcome: BusMasterDisableOutcome,
    iommu_contained: bool,
    context: &str,
) {
    if is_uncontained_bme(outcome, iommu_contained) {
        panic!(
            "SECURITY: PCI {:02x}:{:02x}.{} kept MSE/BME enabled during {} without IOMMU containment",
            pci_id.bus,
            pci_id.device,
            pci_id.function,
            context
        );
    }
}

/// Clear and verify PCI bus-master enable on refusal paths.
/// Disable both address decode and DMA before a BAR sizing probe.
///
/// Firmware may leave Memory Space Enable set across a warm boot. BAR sizing
/// temporarily writes all-ones into the address registers, so probing with MSE
/// set can make the device claim the probe address. The caller holds the global
/// PCI config lock; keep the clear and readback in that same transaction.
#[must_use = "failure to disable PCI decoders must be handled fail-closed"]
fn clear_memory_and_bus_master(bus: u8, dev: u8, func: u8) -> BusMasterDisableOutcome {
    let initial_vendor = (pci_config_read32_locked(bus, dev, func, 0x00) & 0xFFFF) as u16;
    if initial_vendor == 0xFFFF {
        klog!(
            Warn,
            "    ! PCI device {:02x}:{:02x}.{} returned vendor 0xFFFF while clearing MSE/BME (device gone)",
            bus,
            dev,
            func
        );
        return BusMasterDisableOutcome::DeviceGone;
    }
    let cmd = (pci_config_read32_locked(bus, dev, func, PCI_COMMAND_OFFSET) & 0xFFFF) as u16;
    let disabled = PCI_COMMAND_MEMORY_SPACE | PCI_COMMAND_BUS_MASTER;
    pci_config_write16_locked(bus, dev, func, PCI_COMMAND_OFFSET, cmd & !disabled);
    // Read command BEFORE re-reading vendor ID so surprise removal between the
    // two reads produces `verify_vendor == 0xFFFF` rather than a valid vendor
    // paired with a post-removal `0xFFFF` command word.
    let verify_cmd = (pci_config_read32_locked(bus, dev, func, PCI_COMMAND_OFFSET) & 0xFFFF) as u16;
    let verify_vendor = (pci_config_read32_locked(bus, dev, func, 0x00) & 0xFFFF) as u16;
    let outcome = classify_bus_master_readback(verify_vendor, verify_cmd);
    match outcome {
        BusMasterDisableOutcome::Cleared => {}
        BusMasterDisableOutcome::DeviceGone => {
            klog!(
                Warn,
                "    ! PCI device {:02x}:{:02x}.{} disappeared during MSE/BME clear (vendor=0xFFFF)",
                bus,
                dev,
                func
            );
        }
        BusMasterDisableOutcome::StillEnabled => {
            klog!(
                Warn,
                "    ! MSE/BME still set after clear for {:02x}:{:02x}.{} (cmd={:#06x})",
                bus,
                dev,
                func,
                verify_cmd
            );
        }
    }
    outcome
}

/// Disable and verify PCI bus mastering for a discovered block device.
///
/// This wrapper owns the shared PCI-config lock and is safe to call from
/// driver failure/recovery paths that are outside the initial PCI scan.
#[must_use = "failure to clear PCI bus mastering must be handled fail-closed"]
pub fn disable_bus_master(pci_id: PciDeviceId) -> BusMasterDisableOutcome {
    disable_memory_and_bus_master(pci_id)
}

/// Disable and verify both MMIO decode and DMA for a discovered device.
#[must_use = "failure to clear PCI MSE/BME must be handled fail-closed"]
pub fn disable_memory_and_bus_master(pci_id: PciDeviceId) -> BusMasterDisableOutcome {
    // Legacy CF8/CFC configuration access can address only segment zero. Do
    // not report success after accidentally touching the same BDF elsewhere.
    if pci_id.segment != 0 {
        klog!(
            Warn,
            "    ! Cannot clear BME for unsupported PCI segment {}",
            pci_id.segment
        );
        return BusMasterDisableOutcome::StillEnabled;
    }
    let _pci_lock = iommu::PCI_CONFIG_LOCK.lock();
    clear_memory_and_bus_master(pci_id.bus, pci_id.device, pci_id.function)
}

/// Read a BAR (Base Address Register) and return the physical address.
///
/// Handles both 32-bit and 64-bit BARs. Returns None for I/O BARs.
/// Minimum bytes the block driver actually accesses in each window.
/// `VirtioPciCommonCfg` is 56 bytes; notify is a `u16`; ISR is one byte; the
/// virtio-blk config carries at least the 8-byte capacity field.
const VIRTIO_COMMON_CFG_MIN_LEN: u64 = 56;
const VIRTIO_NOTIFY_MIN_LEN: u64 = 2;
const VIRTIO_ISR_MIN_LEN: u64 = 1;
const VIRTIO_BLK_DEVICE_CFG_MIN_LEN: u64 = 8;

/// A memory BAR whose base AND SIZE are both known.
///
/// Mirrors `net::pci::ValidatedBar`. The two drivers keep separate config-space
/// accessors (this one runs with `PCI_CONFIG_LOCK` held across the whole scan,
/// the net one locks per access), so the type is duplicated rather than shared;
/// the containment rule they enforce is identical.
#[derive(Clone, Copy, Debug)]
struct ValidatedBar {
    base: u64,
    len: u64,
}

impl ValidatedBar {
    /// Is `[offset, offset + len)` wholly inside this aperture? All arithmetic is
    /// checked — the release profile enables no overflow checks, so an unchecked
    /// sum on device-supplied values wraps silently and passes a naive compare.
    fn phys_for(&self, offset: u64, len: u64) -> Option<u64> {
        if len == 0 {
            return None;
        }
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        self.base.checked_add(offset)
    }
}

/// Determine a memory BAR's base and size via the spec write-all-ones
/// probe. See `net::pci::size_bar` for the full rationale; the ordering
/// requirements are the same — Memory Space decode must be OFF, and the original
/// BAR value is restored on every path.
///
/// NOTE: unlike the net driver, callers here already hold `PCI_CONFIG_LOCK` for
/// the whole bus scan, so this must NOT take it again (it is not reentrant).
fn size_bar(bus: u8, dev: u8, func: u8, bar: u8) -> Option<ValidatedBar> {
    if bar >= 6 {
        return None;
    }
    let off = PCI_BAR0_OFFSET + bar * 4;
    let low = pci_config_read32_locked(bus, dev, func, off);

    // Check if this is an I/O BAR (bit 0 = 1)
    if low & 1 != 0 {
        return None;
    }

    // Check BAR type (bits 1-2). 1 and 3 are reserved encodings; treating them as
    // 32-bit (as the old code did) invents an aperture width for a malformed BAR.
    let bar_type = (low >> 1) & 0x3;
    let is_64bit = match bar_type {
        0 => false,
        2 => true,
        _ => return None,
    };
    if is_64bit && bar >= 5 {
        return None; // No room for the high dword
    }

    let high = if is_64bit {
        pci_config_read32_locked(bus, dev, func, off + 4)
    } else {
        0
    };
    let base = ((low & !0xFu32) as u64) | ((high as u64) << 32);
    if base == 0 {
        return None;
    }

    let (size_low, size_high) = probe_bar(bus, dev, func, off, low, is_64bit.then_some(high))?;

    let mask = ((size_low & !0xFu32) as u64) | ((size_high as u64) << 32);
    if mask == 0 {
        return None; // Unimplemented BAR
    }
    let len = (!mask).wrapping_add(1);
    if len == 0 || !len.is_power_of_two() || base % len != 0 {
        return None;
    }
    mm::checked_physical_range(base, len)?;

    Some(ValidatedBar { base, len })
}

/// Perform one atomic BAR sizing transaction and restore the BAR.
///
/// A 64-bit BAR is one resource, so both halves must contain all-ones before
/// either mask half is read. Probing each dword independently can return a mask
/// that never existed as one device resource. The caller already holds
/// `PCI_CONFIG_LOCK`, and Memory Space decode has been verified off.
fn probe_bar(
    bus: u8,
    dev: u8,
    func: u8,
    offset: u8,
    original_low: u32,
    original_high: Option<u32>,
) -> Option<(u32, u32)> {
    let low_address = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset & 0xFC) as u32);
    let high_address = low_address + 4;
    unsafe {
        outl(PCI_CONFIG_ADDRESS, low_address);
        outl(PCI_CONFIG_DATA, u32::MAX);
        if original_high.is_some() {
            outl(PCI_CONFIG_ADDRESS, high_address);
            outl(PCI_CONFIG_DATA, u32::MAX);
        }

        outl(PCI_CONFIG_ADDRESS, low_address);
        let readback_low = inl(PCI_CONFIG_DATA);
        let readback_high = if original_high.is_some() {
            outl(PCI_CONFIG_ADDRESS, high_address);
            inl(PCI_CONFIG_DATA)
        } else {
            u32::MAX
        };

        // Restore the high half first and the low half last. Decode is disabled,
        // but this ordering also avoids exposing an original low half paired with
        // an all-ones high half if the device observes config writes internally.
        if let Some(high) = original_high {
            outl(PCI_CONFIG_ADDRESS, high_address);
            outl(PCI_CONFIG_DATA, high);
        }
        outl(PCI_CONFIG_ADDRESS, low_address);
        outl(PCI_CONFIG_DATA, original_low);
        outl(PCI_CONFIG_ADDRESS, low_address);
        let restored_low = inl(PCI_CONFIG_DATA);
        if let Some(high) = original_high {
            outl(PCI_CONFIG_ADDRESS, high_address);
            let restored = inl(PCI_CONFIG_DATA);
            if restored != high {
                return None;
            }
        }
        if restored_low != original_low {
            return None;
        }
        Some((readback_low, readback_high))
    }
}

/// Parse VirtIO PCI capabilities from the capability list.
///
/// Walks the PCI capability list looking for VirtIO-specific capabilities
/// (vendor ID 0x09) and extracts the addresses for common config, notify,
/// ISR, and device-specific config regions.
fn read_virtio_pci_caps(bus: u8, dev: u8, func: u8) -> Option<VirtioPciAddrs> {
    let mut caps = VirtioPciAddrs::default();
    let mut found_caps = 0u8;
    // Inventory BARs sequentially before trusting a capability's BAR
    // index. A 64-bit BAR consumes two slots; leaving the high slot lazily
    // probeable would let a hostile capability reinterpret it as an independent
    // 32-bit aperture.
    let mut bar_cache: [Option<ValidatedBar>; 6] = [None; 6];
    let mut bar = 0u8;
    while bar < 6 {
        let low = pci_config_read32_locked(bus, dev, func, PCI_BAR0_OFFSET + bar * 4);
        let consumes_pair = low & 1 == 0 && ((low >> 1) & 0x3) == 2;
        bar_cache[usize::from(bar)] = size_bar(bus, dev, func, bar);
        bar = bar.saturating_add(if consumes_pair { 2 } else { 1 });
    }

    // Start from the capability pointer
    let mut ptr = pci_config_read8(bus, dev, func, PCI_CAP_PTR);

    // Walk the capability list (max 48 iterations to prevent infinite loop)
    for _ in 0..48 {
        // `ptr` is driven by the device-controlled `next` byte and
        // the per-cap reads compute `ptr + N` as a u8 (config offsets are u8). A
        // virtio cap is processed only when cap_len >= 16 (it occupies
        // ptr..ptr+15), so a valid start cannot exceed 0xF0 (ptr+15 <= 0xFF).
        // Reject ptr outside [0x40, 0xF0] so the base + notify-len reads (up to
        // ptr+12) never wrap u8 and never read outside the 256-byte config
        // space; the deeper ptr+16 notify-multiplier read is bounded separately
        // below. Without this a malicious device advertising a cap pointer in
        // 0xF1..=0xFF wraps the u8 add (release: misread offset; with
        // overflow-checks: panic-DoS).
        if !(0x40..=0xF0).contains(&ptr) {
            break;
        }

        let cap_id = pci_config_read8(bus, dev, func, ptr);
        let next = pci_config_read8(bus, dev, func, ptr + 1);
        let cap_len = pci_config_read8(bus, dev, func, ptr + 2);

        // Check for VirtIO vendor-specific capability
        if cap_id == PCI_CAP_ID_VNDR && cap_len >= 16 {
            // VirtIO PCI capability structure:
            // offset 0: cap_vndr (0x09)
            // offset 1: cap_next
            // offset 2: cap_len
            // offset 3: cfg_type (1=common, 2=notify, 3=isr, 4=device)
            // offset 4: bar
            // offset 5-7: padding
            // offset 8-11: offset within BAR
            // offset 12-15: length
            let cfg_type = pci_config_read8(bus, dev, func, ptr + 3);
            let bar = pci_config_read8(bus, dev, func, ptr + 4);
            let offset = pci_config_read32_locked(bus, dev, func, ptr + 8);
            // The capability's declared length, previously read only for
            // the notify cap. Every window needs a recorded extent to validate.
            let cap_window_len = pci_config_read32_locked(bus, dev, func, ptr + 12);

            found_caps += 1;

            // Prove the FULL declared window lies inside a SIZED BAR
            // aperture before deriving a physical address from it. The old
            // `bar_base + offset` had no length and no bound, so a hostile device
            // could point CPU MMIO writes anywhere — outside IOMMU DMA containment.
            let required_len = match cfg_type {
                VIRTIO_PCI_CAP_COMMON_CFG => VIRTIO_COMMON_CFG_MIN_LEN,
                VIRTIO_PCI_CAP_NOTIFY_CFG => VIRTIO_NOTIFY_MIN_LEN,
                VIRTIO_PCI_CAP_ISR_CFG => VIRTIO_ISR_MIN_LEN,
                VIRTIO_PCI_CAP_DEVICE_CFG => VIRTIO_BLK_DEVICE_CFG_MIN_LEN,
                _ => 0,
            };

            if required_len != 0 && (cap_window_len as u64) >= required_len {
                let resource = bar_cache.get(usize::from(bar)).copied().flatten();

                let access = match cfg_type {
                    VIRTIO_PCI_CAP_COMMON_CFG => virtio::VirtioPciWindowAccess::Common,
                    VIRTIO_PCI_CAP_NOTIFY_CFG => virtio::VirtioPciWindowAccess::Notify,
                    VIRTIO_PCI_CAP_ISR_CFG => virtio::VirtioPciWindowAccess::Isr,
                    _ => virtio::VirtioPciWindowAccess::Device,
                };
                if let Some(window) = resource.and_then(|res| {
                    VirtioPciBarWindow::try_new(
                        res.base,
                        res.len,
                        offset as u64,
                        cap_window_len,
                        access,
                    )
                }) {
                    match cfg_type {
                        VIRTIO_PCI_CAP_COMMON_CFG => {
                            caps.common_cfg = window;
                        }
                        VIRTIO_PCI_CAP_NOTIFY_CFG => {
                            caps.notify = window;
                            // Notify capability has extra field at offset 16
                            // ptr+16 must not wrap the u8 add; only read
                            // it when ptr <= 0xEF (0xEF+16 == 0xFF). A cap claiming
                            // length >= 20 at a higher start is malformed — skip the
                            // optional multiplier rather than overflow.
                            if cap_len >= 20 && ptr <= 0xEF {
                                caps.notify_off_multiplier =
                                    pci_config_read32_locked(bus, dev, func, ptr + 16);
                            }
                        }
                        VIRTIO_PCI_CAP_ISR_CFG => {
                            caps.isr = window;
                        }
                        VIRTIO_PCI_CAP_DEVICE_CFG => {
                            caps.device_cfg = window;
                        }
                        _ => {}
                    }
                }
            }
        }

        if next == 0 {
            break;
        }
        ptr = next;
    }

    // Validate that we have the required capabilities
    if caps.common_cfg.is_present() && caps.notify.is_present() && caps.device_cfg.is_present() {
        Some(caps)
    } else {
        None
    }
}

/// Probe PCI buses for the first virtio-blk device.
///
/// Scans all device slots on buses 0-255 looking for a virtio-blk device
/// (vendor 0x1af4, device 0x1001 transitional or 0x1042 modern).
///
/// When found, disables device decoders, validates and sizes all capability
/// windows, then enables memory access and bus mastering.
///
/// # Returns
/// * `Some((pci_id, pci_addrs, device_name, iommu_attached, dma_domain))` - Found device with modern virtio-pci capabilities
/// * `None` - No compatible virtio-blk device found
pub fn probe_virtio_blk(
    iommu_required: bool,
) -> Option<(
    PciDeviceId,
    VirtioPciAddrs,
    &'static str,
    bool,
    mm::dma::DomainId,
)> {
    probe_virtio_blk_with_msix(iommu_required)
        .map(|(id, addrs, name, iommu, dma_domain, _)| (id, addrs, name, iommu, dma_domain))
}

/// Tuple returned by [`probe_virtio_blk_with_msix`].
pub type ProbedVirtioBlkWithMsix = (
    PciDeviceId,
    VirtioPciAddrs,
    &'static str,
    bool,
    mm::dma::DomainId,
    Option<crate::pcie::PreprobedMsixBar>,
);

// Modern PCI IDs encode the device type directly. Only transitional devices
// use the subsystem ID to identify the VirtIO function.
fn is_virtio_blk(device: u16, subsystem_id: u16) -> bool {
    match device {
        VIRTIO_BLK_TRANSITIONAL => subsystem_id == virtio::VIRTIO_DEVICE_BLK as u16,
        VIRTIO_BLK_MODERN => true,
        _ => false,
    }
}

/// Probe PCI buses for the first virtio-blk device, also capturing any
/// pre-probed MSI-X table BAR while MSE/BME are still disabled so the driver
/// can arm MSI-X without sizing BARs on a live device.
pub fn probe_virtio_blk_with_msix(iommu_required: bool) -> Option<ProbedVirtioBlkWithMsix> {
    // Acquire shared PCI config lock to prevent concurrent
    // access with IOMMU's PCI operations on SMP.
    let mut pci_lock = iommu::PCI_CONFIG_LOCK.lock();

    // Scan all PCI buses (0-255)
    for bus in 0u8..=255 {
        for dev in 0u8..32 {
            // Check function 0 first
            let header_type = pci_config_read8(bus, dev, 0, 0x0E);
            let max_func = if header_type & 0x80 != 0 { 8 } else { 1 };

            for func in 0u8..max_func {
                let id = pci_config_read32_locked(bus, dev, func, 0x00);

                // Check for valid device (0xFFFF vendor = no device)
                let vendor = (id & 0xFFFF) as u16;
                if vendor == 0xFFFF {
                    if func == 0 {
                        break; // No device at this slot
                    }
                    continue;
                }

                let device = ((id >> 16) & 0xFFFF) as u16;

                if vendor != VIRTIO_VENDOR {
                    continue;
                }
                let subsystem_id = pci_config_read16(bus, dev, func, PCI_SUBSYSTEM_ID);
                if !is_virtio_blk(device, subsystem_id) {
                    continue;
                }

                // Firmware may leave both DMA and memory decode active.
                // Disable and verify both before IOMMU attach and, critically,
                // before the write-all-ones BAR sizing transaction below.
                match clear_memory_and_bus_master(bus, dev, func) {
                    BusMasterDisableOutcome::Cleared => {}
                    BusMasterDisableOutcome::DeviceGone => {
                        klog!(
                            Warn,
                            "    ! virtio-blk {:02x}:{:02x}.{} vanished during scan; skipping",
                            bus,
                            dev,
                            func
                        );
                        continue;
                    }
                    BusMasterDisableOutcome::StillEnabled => {
                        let pci_id = PciDeviceId::from_bdf(bus, dev, func);
                        // Verify this exact BDF is covered and unattached under
                        // an active VT-d unit (releasing PCI_CONFIG_LOCK across
                        // iommu::detach_device). Never rely on global
                        // iommu::is_enabled(), which does not prove scope coverage.
                        drop(pci_lock);
                        let iommu_isolated = detach_or_verify_iommu_isolated(pci_id);
                        pci_lock = iommu::PCI_CONFIG_LOCK.lock();
                        panic_if_uncontained_bme(
                            pci_id,
                            BusMasterDisableOutcome::StillEnabled,
                            iommu_isolated,
                            "virtio-blk PCI scan",
                        );
                        klog!(
                            Error,
                            "    ! Refusing virtio-blk {:02x}:{:02x}.{} because PCI MSE/BME remained set (IOMMU scope verified unattached)",
                            bus,
                            dev,
                            func
                        );
                        continue;
                    }
                }

                // Attach device to an isolated per-device IOMMU domain before
                // enabling bus mastering (fail-closed). Drop `PCI_CONFIG_LOCK`
                // across `attach_device_isolated` so secondary-bus alias-group
                // checks never deadlock on `PCI_CONFIG_LOCK`.
                let pci_id = PciDeviceId::from_bdf(bus, dev, func);
                klog_always!("[BLOCK-PROBE] pci device found; IOMMU attach begin");
                drop(pci_lock);
                let attachment = attach_device_isolated(pci_id);
                pci_lock = iommu::PCI_CONFIG_LOCK.lock();
                klog_always!("[BLOCK-PROBE] pci IOMMU attach returned");
                let (iommu_attached, dma_domain) = match attachment {
                    Ok(domain_id) => (true, domain_id),
                    Err(iommu::IommuError::NotAvailable) => {
                        // Secure profile refuses bus-master for a
                        // device that cannot be IOMMU-isolated (fail closed).
                        // klog_force! pierces the Secure diagnostic blackout.
                        if iommu_required {
                            klog_force!(
                                "    ! [SECURE] Refusing bus-master for {:02x}:{:02x}.{} — no IOMMU isolation",
                                bus, dev, func
                            );
                            // BME already cleared above.
                            continue;
                        }
                        // IOMMU not present - proceed without DMA isolation (legacy mode)
                        // This is an explicit acknowledgment of the security tradeoff.
                        klog!(
                            Warn,
                            "    ! WARNING: No IOMMU - {:02x}:{:02x}.{} has unprotected DMA access",
                            bus,
                            dev,
                            func
                        );
                        (false, 0)
                    }
                    Err(err) => {
                        // Other IOMMU errors - fail closed (skip device)
                        klog!(
                            Warn,
                            "    ! IOMMU attach failed for {:02x}:{:02x}.{}: {:?}",
                            bus,
                            dev,
                            func,
                            err
                        );
                        // BME already cleared above.
                        continue;
                    }
                };

                // Size BARs and validate every declared capability window while
                // Memory Space decode is still off. Enable decode/DMA only after
                // that containment proof succeeds.
                if let Some(mut caps) = read_virtio_pci_caps(bus, dev, func) {
                    let preprobed_msix = crate::pcie::preprobe_msix_bar_under_pci_lock(
                        crate::pcie::PciBdf::new(0, bus, dev, func),
                    );
                    let mut cmd = (pci_config_read32_locked(bus, dev, func, PCI_COMMAND_OFFSET)
                        & 0xFFFF) as u16;
                    cmd |= PCI_COMMAND_MEMORY_SPACE | PCI_COMMAND_BUS_MASTER;
                    pci_config_write16_locked(bus, dev, func, PCI_COMMAND_OFFSET, cmd);
                    let enabled = (pci_config_read32_locked(bus, dev, func, PCI_COMMAND_OFFSET)
                        & 0xFFFF) as u16;
                    let required = PCI_COMMAND_MEMORY_SPACE | PCI_COMMAND_BUS_MASTER;
                    if enabled & required != required {
                        let outcome = clear_memory_and_bus_master(bus, dev, func);
                        if outcome != BusMasterDisableOutcome::Cleared {
                            klog!(
                                Error,
                                "    ! PCI MSE/BME teardown after enable failure for {:02x}:{:02x}.{}: {:?}",
                                bus,
                                dev,
                                func,
                                outcome
                            );
                        }
                        // Release PCI_CONFIG_LOCK across iommu::detach_device().
                        drop(pci_lock);
                        let iommu_contained = detach_or_verify_iommu_isolated(pci_id);
                        pci_lock = iommu::PCI_CONFIG_LOCK.lock();
                        panic_if_uncontained_bme(
                            pci_id,
                            outcome,
                            iommu_contained,
                            "virtio-blk PCI enable failure",
                        );
                        continue;
                    }

                    caps.virtio_device_type = virtio::VIRTIO_DEVICE_BLK as u16;

                    let dev_type = if device == VIRTIO_BLK_MODERN {
                        "modern"
                    } else {
                        "transitional"
                    };
                    klog!(Info,
                        "    Found virtio-blk ({}) at PCI {:02x}:{:02x}.{}, type={}, common_cfg={:#x}",
                        dev_type,
                        bus,
                        dev,
                        func,
                        caps.virtio_device_type,
                        caps.common_cfg.phys()
                    );
                    let _ = pci_lock;
                    return Some((
                        pci_id,
                        caps,
                        "vda",
                        iommu_attached,
                        dma_domain,
                        preprobed_msix,
                    ));
                } else {
                    // Keep both decoders disabled when capability validation
                    // fails; verify the fail-closed state before continuing.
                    let outcome = clear_memory_and_bus_master(bus, dev, func);
                    if outcome != BusMasterDisableOutcome::Cleared {
                        klog!(
                            Error,
                            "    ! PCI MSE/BME teardown for {:02x}:{:02x}.{} without modern caps: {:?}",
                            bus,
                            dev,
                            func,
                            outcome
                        );
                    }
                    let dev_type = if device == VIRTIO_BLK_MODERN {
                        "modern"
                    } else {
                        "transitional"
                    };
                    klog!(Warn,
                        "    virtio-blk ({}) at PCI {:02x}:{:02x}.{} lacks modern capabilities (bus master teardown={:?})",
                        dev_type, bus, dev, func, outcome
                    );
                    drop(pci_lock);
                    let iommu_contained = detach_or_verify_iommu_isolated(pci_id);
                    pci_lock = iommu::PCI_CONFIG_LOCK.lock();
                    panic_if_uncontained_bme(
                        pci_id,
                        outcome,
                        iommu_contained,
                        "virtio-blk missing modern capabilities",
                    );
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtio_blk_matches_modern_id_and_filters_transitional_before_dma() {
        for subsystem in [0x1100, 0x0000, 1, 2] {
            assert!(is_virtio_blk(0x1042, subsystem));
            assert_eq!(is_virtio_blk(0x1001, subsystem), subsystem == 2);
            assert!(!is_virtio_blk(0x1041, subsystem));
            assert!(!is_virtio_blk(0x1000, subsystem));
        }
    }

    #[test]
    fn pci_bus_master_readback_classifies_cleared_gone_and_stuck() {
        assert_eq!(
            classify_bus_master_readback(0x1AF4, 0x0000),
            BusMasterDisableOutcome::Cleared
        );
        assert_eq!(
            classify_bus_master_readback(0xFFFF, 0xFFFF),
            BusMasterDisableOutcome::DeviceGone
        );
        assert_eq!(
            classify_bus_master_readback(0xFFFF, 0x0000),
            BusMasterDisableOutcome::DeviceGone
        );
        assert_eq!(
            classify_bus_master_readback(0x1AF4, 0xFFFF),
            BusMasterDisableOutcome::StillEnabled
        );
        assert_eq!(
            classify_bus_master_readback(0x1AF4, PCI_COMMAND_BUS_MASTER),
            BusMasterDisableOutcome::StillEnabled
        );
        assert_eq!(
            classify_bus_master_readback(0x1AF4, PCI_COMMAND_MEMORY_SPACE),
            BusMasterDisableOutcome::StillEnabled
        );
    }
}
