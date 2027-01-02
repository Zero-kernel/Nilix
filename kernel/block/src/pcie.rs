//! PCIe Extended Configuration Access Mechanism (ECAM), Capability Walking,
//! and PCI MSI / MSI-X Interrupt Configuration.
//!
//! Parses ACPI `MCFG` tables to discover memory-mapped PCIe configuration
//! spaces (4 KiB per function), maps permanent segment windows at boot for
//! kexec, falls back to legacy I/O port `0xCF8`/`0xCFC`
//! configuration access when `MCFG` is absent, walks standard and PCIe
//! extended capability lists with cycle protection, and configures MSI-X / MSI
//! interrupt delivery (including Intel VT-d interrupt remapping when active).
//!
//! # Lock Ordering
//! - Resolve ECAM under `ECAM_STATE` before disabling interrupts and taking
//!   `iommu::PCI_CONFIG_LOCK`. The state guard keeps the window live throughout
//!   the transaction. Mapping and rollback may take `HIGH_MMIO_OFFSET` and
//!   must run outside the PCI lock. Legacy callers already holding the PCI
//!   lock use CF8/CFC directly and never acquire `ECAM_STATE` between accesses.
//! - Aperture validation briefly reads the boot RAM spans under their own
//!   lock and releases it before VA allocation or page-table changes.
//! - All PCI Command register read-modify-write and BAR sizing transactions
//!   execute atomically under `iommu::PCI_CONFIG_LOCK`.
//! - Boot-sequential precondition: callers holding a legacy `BlockPciMmioMapping`
//!   (which pins `HIGH_MMIO_OFFSET`) must commit or drop it before probing
//!   subsequent PCIe devices (enforced by sequential `publish_block_device` in
//!   `kernel/src/main.rs`).

use core::arch::asm;
use core::ptr::{read_volatile, write_volatile};
use iommu::{IrteHandle, PciDeviceId};
use spin::{Mutex, Once};

use crate::MappedMmioWindow;

// ============================================================================
// Constants
// ============================================================================

/// Maximum number of ACPI `MCFG` segment entries retained.
pub const MAX_ECAM_SEGMENTS: usize = 8;

/// On-demand fallback for regular probes if a full segment could not be mapped.
const MAX_MAPPED_ECAM_BUSES: usize = 16;

/// Size of one PCIe ECAM bus window: 32 devices * 8 functions * 4 KiB = 1 MiB.
pub const ECAM_BYTES_PER_BUS: u64 = 1024 * 1024;

/// Size of one PCIe function's extended configuration space (4 KiB).
pub const PCIE_CONFIG_SPACE_BYTES: usize = 4096;

/// Legacy PCI configuration I/O ports.
const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

// Standard PCI configuration register offsets
pub const PCI_REG_VENDOR_ID: u16 = 0x00;
pub const PCI_REG_COMMAND: u16 = 0x04;
pub const PCI_REG_STATUS: u16 = 0x06;
pub const PCI_REG_CLASS_REV: u16 = 0x08;
pub const PCI_REG_HEADER_TYPE: u16 = 0x0E;
pub const PCI_REG_BAR0: u16 = 0x10;
pub const PCI_REG_SECONDARY_BUS: u16 = 0x19;
pub const PCI_REG_CAP_PTR: u16 = 0x34;

// PCI Command register bits
pub const PCI_CMD_IO_SPACE: u16 = 1 << 0;
pub const PCI_CMD_MEMORY_SPACE: u16 = 1 << 1;
pub const PCI_CMD_BUS_MASTER: u16 = 1 << 2;
pub const PCI_CMD_INTX_DISABLE: u16 = 1 << 10;

// PCI Status register bits
pub const PCI_STATUS_CAP_LIST: u16 = 1 << 4;

// Standard PCI Capability IDs
pub const PCI_CAP_ID_MSI: u8 = 0x05;
pub const PCI_CAP_ID_EXP: u8 = 0x10;
pub const PCI_CAP_ID_MSIX: u8 = 0x11;

// MSI capability Message Control bits
const MSI_CTRL_ENABLE: u16 = 1 << 0;
const MSI_CTRL_64BIT: u16 = 1 << 7;
const MSI_CTRL_PVM: u16 = 1 << 8;
const MSI_CTRL_MME_MASK: u16 = 0x7 << 4;

// MSI-X capability Message Control bits
const MSIX_CTRL_TABLE_SIZE_MASK: u16 = 0x07FF;
const MSIX_CTRL_FUNC_MASK: u16 = 1 << 14;
const MSIX_CTRL_ENABLE: u16 = 1 << 15;

/// Standard x86 LAPIC MSI message address base (`0xFEE0_0000`).
const LAPIC_MSI_ADDR_BASE: u64 = 0xFEE0_0000;

/// Maximum capability hops to prevent firmware-crafted infinite loops.
const MAX_STD_CAP_HOPS: usize = 48;
const MAX_EXT_CAP_HOPS: usize = 64;

/// ACPI `MCFG` fixed header size (36-byte SDT header + 8 reserved bytes).
const MCFG_HEADER_BYTES: usize = 44;
/// Size of one ACPI `MCFG` configuration space base address allocation entry.
const MCFG_ENTRY_BYTES: usize = 16;

// ============================================================================
// Types
// ============================================================================

/// PCIe Bus/Device/Function address with PCI segment group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciBdf {
    pub segment: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl PciBdf {
    #[inline]
    pub const fn new(segment: u16, bus: u8, device: u8, function: u8) -> Self {
        Self {
            segment,
            bus,
            device,
            function,
        }
    }

    #[inline]
    pub const fn to_iommu_id(self) -> PciDeviceId {
        PciDeviceId::new(self.segment, self.bus, self.device, self.function)
    }
}

/// Validated ACPI `MCFG` ECAM segment descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct EcamSegment {
    pub base_address: u64,
    pub segment_group: u16,
    pub start_bus: u8,
    pub end_bus: u8,
}

impl EcamSegment {
    /// Physical base address for `bus` within this segment, if covered.
    pub fn bus_phys_base(&self, bus: u8) -> Option<u64> {
        if bus < self.start_bus || bus > self.end_bus {
            return None;
        }
        let bus_offset = (bus as u64).checked_mul(ECAM_BYTES_PER_BUS)?;
        self.base_address.checked_add(bus_offset)
    }
}

/// Errors returned by PCIe `MCFG` parsing and capability / MSI configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcieError {
    AlreadyInitialized,
    InvalidSignature,
    InvalidLength,
    InvalidChecksum,
    InvalidEntry,
    AddressOverflow,
    NoMsiAllocator,
    NoMsiCapability,
    NoFreeVector,
    MmioMapFailed,
    IommuIrFailed,
}

/// Sized MMIO BAR descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciBarInfo {
    pub phys_base: u64,
    pub size: u64,
    pub is_64bit: bool,
}

/// Pre-probed MSI-X table metadata (captured BEFORE enabling a controller's
/// MSE/BME so `configure_msix` never sizes BARs on a live running device).
#[derive(Clone, Copy, Debug)]
pub struct PreprobedMsixBar {
    pub bir: u8,
    pub bar: PciBarInfo,
}

/// Interrupt mode programmed for a PCI device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsiMode {
    Msi,
    MsiX,
}

/// Active MSI or MSI-X interrupt allocation owned by a PCI device driver.
pub struct MsiAllocation {
    pub vector: u8,
    pub mode: MsiMode,
    pub bdf: PciBdf,
    pub cap_offset: u8,
    /// Dedicated MMIO mapping for MSI-X table if it was not inside caller's BAR0.
    msix_table_mapping: Option<MappedMmioWindow>,
    /// Virtual address of MSI-X entry 0 (within either `msix_table_mapping` or caller BAR0).
    msix_entry0_virt: u64,
    /// Optional Intel VT-d Interrupt Remapping Table Entry handle.
    ir_handle: Option<IrteHandle>,
    active: bool,
}

impl MsiAllocation {
    #[inline]
    pub fn vector(&self) -> u8 {
        self.vector
    }

    #[inline]
    pub fn mode(&self) -> MsiMode {
        self.mode
    }

    #[inline]
    pub fn irq_count(&self) -> u64 {
        msi_irq_count(self.vector)
    }

    /// Stop MSI-X delivery during reset without recycling the vector or
    /// interrupt-remapping entry before the controller has quiesced.
    pub(crate) fn disable_msix_source(&self) {
        if self.active && self.mode == MsiMode::MsiX {
            with_config_space(self.bdf, |cfg| self.disable_msix_with_cfg(&cfg));
        }
    }

    fn disable_msix_with_cfg(&self, cfg: &ConfigSpace<'_>) {
        let offset = self.cap_offset as u16 + 2;
        let ctrl = cfg.read16(offset);
        let disabled = (ctrl | MSIX_CTRL_FUNC_MASK) & !MSIX_CTRL_ENABLE;
        if ctrl != disabled {
            cfg.write16(offset, disabled);
            let _ = cfg.read16(offset);
        }
    }

    /// Disable the hardware MSI / MSI-X source, verify disable via config
    /// readback, release any VT-d IRTE, and free the allocated IDT vector.
    pub fn disable(mut self) {
        self.disable_inner();
    }

    fn disable_inner(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        with_config_space(self.bdf, |cfg| {
            match self.mode {
                MsiMode::Msi => {
                    let ctrl_off = self.cap_offset as u16 + 2;
                    let ctrl = cfg.read16(ctrl_off);
                    cfg.write16(ctrl_off, ctrl & !MSI_CTRL_ENABLE);
                    let _ = cfg.read16(ctrl_off);
                }
                MsiMode::MsiX => {
                    // Disable MSI-X in PCI config space FIRST (safe even if BAR0 was already unmapped).
                    self.disable_msix_with_cfg(&cfg);
                    // Only touch MSI-X table MMIO if we still own a dedicated mapping
                    // AND the device's PCI Memory Space Enable (MSE) bit is still set.
                    if self.msix_table_mapping.is_some()
                        && self.msix_entry0_virt != 0
                        && (cfg.read16(PCI_REG_COMMAND) & PCI_CMD_MEMORY_SPACE) != 0
                    {
                        unsafe {
                            write_volatile((self.msix_entry0_virt + 12) as *mut u32, 1);
                            let _ = read_volatile((self.msix_entry0_virt + 12) as *const u32);
                        }
                    }
                }
            }
        });
        if let Some(handle) = self.ir_handle.take() {
            let _ = iommu::free_device_msi_irte(self.bdf.to_iommu_id(), handle);
        }
        free_msi_vector_hook(self.vector);
        let _ = self.msix_table_mapping.take();
    }

    /// Commit any dedicated MSI-X table MMIO mapping once device publication commits.
    pub fn commit_mmio(&mut self) {
        if let Some(ref mut mapping) = self.msix_table_mapping {
            mapping.commit();
        }
    }

    /// Quarantine this MSI allocation without releasing vector/IRTE/MMIO (used
    /// when controller DMA quiescence could not be proven).
    pub fn quarantine(mut self) {
        self.active = false;
        if let Some(ref mut mapping) = self.msix_table_mapping {
            mapping.commit();
        }
        let _ = self.ir_handle.take();
    }
}

impl Drop for MsiAllocation {
    fn drop(&mut self) {
        self.disable_inner();
    }
}

// ============================================================================
// Pure ACPI MCFG Table Parser (Host-Testable)
// ============================================================================

/// Parse and validate an ACPI `MCFG` table into up to `MAX_ECAM_SEGMENTS`
/// [`EcamSegment`] records.
pub fn parse_mcfg_table(
    bytes: &[u8],
) -> Result<([EcamSegment; MAX_ECAM_SEGMENTS], usize), PcieError> {
    if bytes.len() < MCFG_HEADER_BYTES {
        return Err(PcieError::InvalidLength);
    }
    if &bytes[0..4] != b"MCFG" {
        return Err(PcieError::InvalidSignature);
    }
    let declared_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if declared_len < MCFG_HEADER_BYTES || declared_len > bytes.len() {
        return Err(PcieError::InvalidLength);
    }
    let table = &bytes[..declared_len];
    let checksum = table.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    if checksum != 0 {
        return Err(PcieError::InvalidChecksum);
    }

    let entries_bytes = declared_len - MCFG_HEADER_BYTES;
    if entries_bytes % MCFG_ENTRY_BYTES != 0 {
        return Err(PcieError::InvalidLength);
    }
    let entry_count = entries_bytes / MCFG_ENTRY_BYTES;
    // Never declare a partially retained PCI topology safe for VT-d teardown.
    if entry_count == 0 || entry_count > MAX_ECAM_SEGMENTS {
        return Err(PcieError::InvalidLength);
    }

    let mut out = [EcamSegment::default(); MAX_ECAM_SEGMENTS];
    for (i, slot) in out[..entry_count].iter_mut().enumerate() {
        let off = MCFG_HEADER_BYTES + i * MCFG_ENTRY_BYTES;
        let base_address = u64::from_le_bytes([
            table[off],
            table[off + 1],
            table[off + 2],
            table[off + 3],
            table[off + 4],
            table[off + 5],
            table[off + 6],
            table[off + 7],
        ]);
        let segment_group = u16::from_le_bytes([table[off + 8], table[off + 9]]);
        let start_bus = table[off + 10];
        let end_bus = table[off + 11];

        if base_address == 0
            || (base_address & (ECAM_BYTES_PER_BUS - 1)) != 0
            || start_bus > end_bus
        {
            return Err(PcieError::InvalidEntry);
        }
        // Check the arithmetic for the whole segment. RAM disjointness is
        // checked per bus on demand, before evicting or mapping any window.
        let bus_count = (end_bus as u64 - start_bus as u64) + 1;
        let span_start = base_address
            .checked_add((start_bus as u64).saturating_mul(ECAM_BYTES_PER_BUS))
            .ok_or(PcieError::AddressOverflow)?;
        let span_bytes = bus_count
            .checked_mul(ECAM_BYTES_PER_BUS)
            .ok_or(PcieError::AddressOverflow)?;
        let _span_end = span_start
            .checked_add(span_bytes)
            .ok_or(PcieError::AddressOverflow)?;

        *slot = EcamSegment {
            base_address,
            segment_group,
            start_bus,
            end_bus,
        };
    }

    Ok((out, entry_count))
}

// ============================================================================
// Pure Capability Walkers (Host-Testable)
// ============================================================================

/// Walk a PCI device's standard capability list (offsets `0x40..0xFC`) using a
/// caller-supplied 32-bit aligned config reader `read32(aligned_offset)`.
/// Rejects malformed pointers and firmware cycles.
pub fn walk_standard_capabilities(
    mut read32: impl FnMut(u16) -> u32,
    target_cap_id: u8,
) -> Option<u8> {
    let status = (read32(PCI_REG_COMMAND) >> 16) as u16;
    if (status & PCI_STATUS_CAP_LIST) == 0 {
        return None;
    }
    let mut ptr = (read32(PCI_REG_CAP_PTR) & 0xFC) as u8;
    // 64 aligned dword slots cover offsets 0x00..0xFC (bits 0..63).
    let mut visited = 0u64;

    for _ in 0..MAX_STD_CAP_HOPS {
        if ptr < 0x40 {
            return None;
        }
        let slot = (ptr >> 2) as u32;
        if (visited & (1u64 << slot)) != 0 {
            return None;
        }
        visited |= 1u64 << slot;

        let hdr = read32(ptr as u16);
        let cap_id = (hdr & 0xFF) as u8;
        let next = ((hdr >> 8) & 0xFC) as u8;
        if cap_id == target_cap_id {
            return Some(ptr);
        }
        if next == 0 {
            return None;
        }
        ptr = next;
    }
    None
}

/// Walk a PCIe device's extended capability list (offsets `0x100..0xFFC`) using
/// a caller-supplied 32-bit aligned config reader `read32(aligned_offset)`.
/// Rejects malformed pointers and firmware cycles.
pub fn walk_extended_capabilities(
    mut read32: impl FnMut(u16) -> u32,
    target_ext_cap_id: u16,
) -> Option<u16> {
    let mut ptr: u16 = 0x100;
    let mut visited_offsets = [0u16; MAX_EXT_CAP_HOPS];

    for hop in 0..MAX_EXT_CAP_HOPS {
        if ptr < 0x100 || ptr >= 0xFFC || (ptr & 0x3) != 0 {
            return None;
        }
        if visited_offsets[..hop].contains(&ptr) {
            return None;
        }
        visited_offsets[hop] = ptr;

        let hdr = read32(ptr);
        if hdr == 0 || hdr == u32::MAX {
            return None;
        }
        let ext_id = (hdr & 0xFFFF) as u16;
        let next = ((hdr >> 20) & 0xFFC) as u16;
        if ext_id == target_ext_cap_id {
            return Some(ptr);
        }
        if next == 0 {
            return None;
        }
        ptr = next;
    }
    None
}

// ============================================================================
// Permanent ECAM windows and on-demand probe fallback
// ============================================================================

// PML4[511], PDPT[503..=504], below the JIT and kernel stacks. One 256 MiB
// slot per MCFG entry keeps even a full 256-bus segment out of the shared
// block BAR allocator. Only the advertised bus range gets page tables.
const ECAM_VIRT_BASE: u64 = 0xffff_fffd_c000_0000;
const ECAM_SLOT_BYTES: u64 = 256 * ECAM_BYTES_PER_BUS;
const _: () = assert!(mm::PHYSICAL_MEMORY_OFFSET + mm::MAX_DIRECT_MAP_LIMIT <= ECAM_VIRT_BASE);
const _: () =
    assert!(ECAM_VIRT_BASE + MAX_ECAM_SEGMENTS as u64 * ECAM_SLOT_BYTES <= mm::BPF_JIT_REGION_BASE);

struct EcamRegistry {
    segments: [EcamSegment; MAX_ECAM_SEGMENTS],
    count: usize,
    // First advertised bus, not necessarily bus zero. A failed mapping
    // must remain distinguishable from an absent segment at handoff.
    bases: [Option<u64>; MAX_ECAM_SEGMENTS],
}

fn validate_ecam_bus(phys: u64) -> Option<()> {
    let size = ECAM_BYTES_PER_BUS;
    mm::memory::checked_device_mmio_window(phys, size, 0, size, size, size)?;
    Some(())
}

fn map_ecam_segment(index: usize, segment: EcamSegment) -> Option<u64> {
    let first = segment.bus_phys_base(segment.start_bus)?;
    // MCFG spans need not be powers of two. Validate each aligned 1 MiB
    // aperture against MAXPHYADDR and the complete usable-RAM inventory.
    for bus in segment.start_bus..=segment.end_bus {
        validate_ecam_bus(segment.bus_phys_base(bus)?)?;
    }
    let len = (u64::from(segment.end_bus - segment.start_bus) + 1) * ECAM_BYTES_PER_BUS;
    let phys = mm::checked_physical_range(first, len)?;
    let virt = ECAM_VIRT_BASE + index as u64 * ECAM_SLOT_BYTES;
    // SAFETY: boot assigns each entry its own supervisor-only slot once.
    // The validated device span is mapped uncached and never unmapped.
    unsafe {
        mm::map_mmio(
            x86_64::VirtAddr::new(virt),
            phys,
            len as usize,
            &mut mm::FrameAllocator::new(),
        )
        .ok()?;
    }
    Some(virt)
}

static ECAM: Once<EcamRegistry> = Once::new();

struct MappedEcamBus {
    segment: u16,
    bus: u8,
    virt_base: u64,
    mapping: MappedMmioWindow,
    pinned: bool,
}

struct EcamState {
    mapped_buses: [Option<MappedEcamBus>; MAX_MAPPED_ECAM_BUSES],
}

impl EcamState {
    const fn new() -> Self {
        Self {
            mapped_buses: [const { None }; MAX_MAPPED_ECAM_BUSES],
        }
    }

    fn get_or_map_bus(
        &mut self,
        segment: u16,
        bus: u8,
        phys: u64,
        map: impl FnOnce(u64, usize) -> Result<MappedMmioWindow, crate::BlockError>,
    ) -> Option<&MappedEcamBus> {
        if let Some(idx) = self.mapped_buses.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|entry| entry.segment == segment && entry.bus == bus)
        }) {
            return self.mapped_buses[idx].as_ref();
        }
        // Only ordinary device probes may retry a failed full-window map.
        let window = crate::checked_mmio_aperture(phys, ECAM_BYTES_PER_BUS)?;
        let free_slot = match self.mapped_buses.iter().position(Option::is_none) {
            Some(slot) => slot,
            None => {
                // Evict an unpinned probe bus window if all slots are occupied.
                let evict = self
                    .mapped_buses
                    .iter()
                    .position(|slot| slot.as_ref().is_some_and(|b| !b.pinned))?;
                let _ = self.mapped_buses[evict].take();
                evict
            }
        };
        let _ = window;
        let mapping = map(phys, ECAM_BYTES_PER_BUS as usize).ok()?;
        let virt = mapping.virt_base();
        self.mapped_buses[free_slot] = Some(MappedEcamBus {
            segment,
            bus,
            virt_base: virt,
            mapping,
            pinned: false,
        });
        self.mapped_buses[free_slot].as_ref()
    }

    fn pin_bus(&mut self, segment: u16, bus: u8) {
        for entry in self.mapped_buses.iter_mut().flatten() {
            if entry.segment == segment && entry.bus == bus {
                entry.pinned = true;
                entry.mapping.commit();
                break;
            }
        }
    }

    fn take_unpinned_bus(&mut self, segment: u16, bus: u8) -> Option<MappedEcamBus> {
        self.mapped_buses
            .iter_mut()
            .find(|slot| {
                slot.as_ref()
                    .is_some_and(|b| b.segment == segment && b.bus == bus && !b.pinned)
            })?
            .take()
    }
}

static ECAM_STATE: Mutex<EcamState> = Mutex::new(EcamState::new());

/// Publish immutable segment ranges and mappings before enabling kexec.
/// Drivers can still probe individual buses if a full window failed.
pub fn init_ecam_from_mcfg(mcfg_bytes: &[u8]) -> Result<usize, PcieError> {
    let (segments, count) = parse_mcfg_table(mcfg_bytes)?;
    let _guard = ECAM_STATE.lock();
    if ECAM.get().is_some() {
        return Err(PcieError::AlreadyInitialized);
    }
    ECAM.call_once(|| {
        let mut bases = [None; MAX_ECAM_SEGMENTS];
        for (i, &segment) in segments[..count].iter().enumerate() {
            bases[i] = map_ecam_segment(i, segment);
        }
        EcamRegistry {
            segments,
            count,
            bases,
        }
    });
    Ok(count)
}

/// True if at least one ACPI `MCFG` ECAM segment has been registered.
#[inline]
pub fn ecam_is_available() -> bool {
    ECAM.get().is_some()
}

/// Boot preflight: avoid starting an irreversible SMP stop if we already
/// know that a registered segment cannot be scanned without mapping pages.
pub fn ecam_windows_ready() -> bool {
    ECAM.get()
        .is_some_and(|r| r.bases[..r.count].iter().all(Option::is_some))
}

fn ecam_registry_covers_full_segment(r: &EcamRegistry, segment: u16) -> bool {
    if !r.bases[..r.count].iter().all(Option::is_some) {
        return false;
    }
    let mut covered = [0u64; 4];
    for s in &r.segments[..r.count] {
        if s.segment_group == segment {
            for bus in s.start_bus..=s.end_bus {
                covered[usize::from(bus >> 6)] |= 1u64 << (bus & 63);
            }
        }
    }
    covered == [u64::MAX; 4]
}

/// Return true iff every bus (`0..=255`) of `segment` is backed by a permanently
/// mapped ECAM window (and no registered MCFG segment failed to map).
pub fn ecam_segment_fully_mapped(segment: u16) -> bool {
    ECAM.get()
        .is_some_and(|r| ecam_registry_covers_full_segment(r, segment))
}

/// Return a snapshot of discovered ECAM segments (for diagnostics and scanning).
pub fn ecam_segments() -> ([EcamSegment; MAX_ECAM_SEGMENTS], usize) {
    ECAM.get()
        .map_or_else(Default::default, |r| (r.segments, r.count))
}

/// Pin a mapped ECAM bus window permanently (called once a live driver binds a
/// device on `(segment, bus)`).
pub fn pin_ecam_bus(segment: u16, bus: u8) {
    if ecam_is_available() {
        ECAM_STATE.lock().pin_bus(segment, bus);
    }
}

/// Release an unpinned ECAM bus mapping after probing an empty bus so unused
/// buses neither exhaust `MAX_MAPPED_ECAM_BUSES` nor leak VA space.
pub fn release_unused_ecam_bus(segment: u16, bus: u8) {
    if ecam_is_available() {
        let retired = {
            let mut state = ECAM_STATE.lock();
            with_pci_config_lock(|| state.take_unpinned_bus(segment, bus))
        };
        // Rollback unmaps pages and can take HIGH_MMIO_OFFSET.
        drop(retired);
    }
}

// ============================================================================
// Configuration Space Access (ECAM with Legacy CF8/CFC Fallback)
// ============================================================================

/// Serialize against VT-d fault containment, including interrupts on this CPU.
#[inline]
fn with_pci_config_lock<R>(f: impl FnOnce() -> R) -> R {
    let locked = || {
        let _guard = iommu::PCI_CONFIG_LOCK.lock();
        f()
    };
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(locked)
    }
    #[cfg(not(target_os = "none"))]
    {
        locked()
    }
}

#[derive(Clone, Copy)]
enum EcamWindow<'a> {
    Permanent(u64),
    Mapped(&'a MappedEcamBus),
}

impl EcamWindow<'_> {
    #[inline]
    fn virt_base(self) -> u64 {
        match self {
            Self::Permanent(base) => base,
            Self::Mapped(bus) => bus.virt_base,
        }
    }
}

/// The borrow prevents eviction or release between resolving the bus window
/// and the last register access, including multi-register BAR transactions.
#[derive(Clone, Copy)]
struct ConfigSpace<'a> {
    bdf: PciBdf,
    ecam: Option<EcamWindow<'a>>,
}

fn with_config_space<R>(bdf: PciBdf, f: impl FnOnce(ConfigSpace<'_>) -> R) -> R {
    if bdf.device >= 32 || bdf.function >= 8 {
        return with_pci_config_lock(|| f(ConfigSpace { bdf, ecam: None }));
    }
    let Some(registry) = ECAM.get() else {
        return with_pci_config_lock(|| f(ConfigSpace { bdf, ecam: None }));
    };
    let Some((index, segment)) =
        registry.segments[..registry.count]
            .iter()
            .enumerate()
            .find(|(_, s)| {
                s.segment_group == bdf.segment && (s.start_bus..=s.end_bus).contains(&bdf.bus)
            })
    else {
        return with_pci_config_lock(|| f(ConfigSpace { bdf, ecam: None }));
    };
    if let Some(base) = registry.bases[index] {
        let bus_virt = base + u64::from(bdf.bus - segment.start_bus) * ECAM_BYTES_PER_BUS;
        return with_pci_config_lock(|| {
            f(ConfigSpace {
                bdf,
                ecam: Some(EcamWindow::Permanent(bus_virt)),
            })
        });
    }
    let Some(phys) = segment.bus_phys_base(bdf.bus) else {
        return with_pci_config_lock(|| f(ConfigSpace { bdf, ecam: None }));
    };
    with_ecam_config(
        &mut ECAM_STATE.lock(),
        bdf,
        phys,
        crate::map_single_mmio_window,
        f,
    )
}

fn with_ecam_config<R>(
    state: &mut EcamState,
    bdf: PciBdf,
    phys: u64,
    map: impl FnOnce(u64, usize) -> Result<MappedMmioWindow, crate::BlockError>,
    f: impl FnOnce(ConfigSpace<'_>) -> R,
) -> R {
    let ecam = state
        .get_or_map_bus(bdf.segment, bdf.bus, phys, map)
        .map(EcamWindow::Mapped);
    with_pci_config_lock(|| f(ConfigSpace { bdf, ecam }))
}

#[inline]
unsafe fn outl(port: u16, val: u32) {
    asm!("out dx, eax", in("dx") port, in("eax") val, options(nostack, preserves_flags));
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    asm!("in eax, dx", out("eax") val, in("dx") port, options(nostack, preserves_flags));
    val
}

#[inline]
unsafe fn outw(port: u16, val: u16) {
    asm!("out dx, ax", in("dx") port, in("ax") val, options(nostack, preserves_flags));
}

fn legacy_read32_locked(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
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

fn legacy_write32_locked(bus: u8, dev: u8, func: u8, offset: u8, val: u32) {
    let aligned = (offset & 0xFC) as u32;
    let address = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | aligned;
    unsafe {
        outl(PCI_CONFIG_ADDRESS, address);
        outl(PCI_CONFIG_DATA, val);
    }
}

/// Write 16 bits directly to `0xCFC + (offset & 2)` so writing `PCI_REG_COMMAND`
/// (`0x04`) never clobbers latched RW1C bits in `PCI_REG_STATUS` (`0x06`).
fn legacy_write16_locked(bus: u8, dev: u8, func: u8, offset: u8, val: u16) {
    let aligned = (offset & 0xFC) as u32;
    let address = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | aligned;
    let port = PCI_CONFIG_DATA + ((offset & 2) as u16);
    unsafe {
        outl(PCI_CONFIG_ADDRESS, address);
        outw(port, val);
    }
}

/// Visit every function, including sparse functions without a visible function
/// zero. Match VT-d takeover's host and PCI-to-PCI bridge exemptions. A 16-bit
/// Command write leaves the adjacent write-one-to-clear Status bits untouched.
fn quiesce_bus(
    mut read32: impl FnMut(u8, u8, u16) -> u32,
    mut write_command: impl FnMut(u8, u8, u16),
) -> bool {
    let mut ok = true;
    for dev in 0..32 {
        for func in 0..8 {
            if read32(dev, func, PCI_REG_VENDOR_ID) as u16 == u16::MAX
                || matches!(read32(dev, func, PCI_REG_CLASS_REV) >> 16, 0x0600 | 0x0604)
            {
                continue;
            }
            let command = read32(dev, func, PCI_REG_COMMAND) as u16;
            if command & PCI_CMD_BUS_MASTER != 0 {
                write_command(dev, func, command & !PCI_CMD_BUS_MASTER);
                let readback = read32(dev, func, PCI_REG_COMMAND) as u16;
                ok &= readback & PCI_CMD_BUS_MASTER == 0;
            }
        }
    }
    ok
}

fn quiesce_buses(
    registry: Option<&EcamRegistry>,
    mut ecam_bus: impl FnMut(u64) -> bool,
    mut legacy_bus: impl FnMut(u8) -> bool,
) -> bool {
    let mut ok = true;
    let mut seg0_covered = [0u64; 4];
    if let Some(r) = registry {
        for (i, s) in r.segments[..r.count].iter().enumerate() {
            let Some(base) = r.bases[i] else {
                // Never substitute CF8/CFC for an inaccessible MCFG window.
                return false;
            };
            for bus in s.start_bus..=s.end_bus {
                if s.segment_group == 0 {
                    seg0_covered[usize::from(bus >> 6)] |= 1u64 << (bus & 63);
                }
                ok &= ecam_bus(base + u64::from(bus - s.start_bus) * ECAM_BYTES_PER_BUS);
            }
        }
    }
    for bus in 0..=u8::MAX {
        if (seg0_covered[usize::from(bus >> 6)] & (1u64 << (bus & 63))) == 0 {
            ok &= legacy_bus(bus);
        }
    }
    ok
}

/// # Safety
/// `base` must name a permanent, exclusively accessed 1 MiB ECAM bus window.
unsafe fn quiesce_ecam_bus(base: u64) -> bool {
    let function = |dev: u8, func: u8| base + (u64::from(dev) << 15) + (u64::from(func) << 12);
    // SAFETY: quiesce_bus bounds device/function to 5/3 bits and uses only
    // naturally aligned standard config registers within the function.
    unsafe {
        quiesce_bus(
            |dev, func, reg| read_volatile((function(dev, func) + u64::from(reg)) as *const u32),
            |dev, func, cmd| {
                write_volatile(
                    (function(dev, func) + u64::from(PCI_REG_COMMAND)) as *mut u16,
                    cmd,
                )
            },
        )
    }
}

/// Disable and verify bus mastering before kexec tears down DMA translation.
/// Only the immutable boot registry is read. Never wait for a lock, allocate,
/// map a bus or log here: the previous owner may be permanently halted.
///
/// # Safety
/// The coordinator must have stopped all peers and disabled local interrupts,
/// providing exclusive access to ECAM and the legacy address/data port pair.
pub unsafe fn quiesce_pci_bus_masters() -> bool {
    quiesce_buses(
        ECAM.get(),
        // SAFETY: the registry publishes only fully mapped, permanent windows.
        |base| unsafe { quiesce_ecam_bus(base) },
        |bus| {
            quiesce_bus(
                |dev, func, reg| legacy_read32_locked(bus, dev, func, reg as u8),
                |dev, func, cmd| legacy_write16_locked(bus, dev, func, PCI_REG_COMMAND as u8, cmd),
            )
        },
    )
}

impl ConfigSpace<'_> {
    fn ecam_addr(self, offset: u16, access_width: u16) -> Option<u64> {
        let bdf = self.bdf;
        if bdf.device >= 32
            || bdf.function >= 8
            || offset.checked_add(access_width)? > PCIE_CONFIG_SPACE_BYTES as u16
        {
            return None;
        }
        let bus_virt = self.ecam?.virt_base();
        let fn_off = ((bdf.device as u64) << 15) | ((bdf.function as u64) << 12) | (offset as u64);
        bus_virt.checked_add(fn_off)
    }

    fn read32(self, offset: u16) -> u32 {
        let bdf = self.bdf;
        if offset >= PCIE_CONFIG_SPACE_BYTES as u16 || bdf.device >= 32 || bdf.function >= 8 {
            return u32::MAX;
        }
        let aligned = offset & 0xFFC;
        if let Some(addr) = self.ecam_addr(aligned, 4) {
            // SAFETY: the checked, aligned access lies in the borrowed ECAM window.
            return unsafe { read_volatile(addr as *const u32) };
        }
        if bdf.segment != 0 || aligned >= 256 {
            return u32::MAX;
        }
        legacy_read32_locked(bdf.bus, bdf.device, bdf.function, aligned as u8)
    }

    fn write32(self, offset: u16, val: u32) {
        let bdf = self.bdf;
        if offset >= PCIE_CONFIG_SPACE_BYTES as u16 || bdf.device >= 32 || bdf.function >= 8 {
            return;
        }
        let aligned = offset & 0xFFC;
        if let Some(addr) = self.ecam_addr(aligned, 4) {
            // SAFETY: the checked, aligned access lies in the borrowed ECAM window.
            unsafe { write_volatile(addr as *mut u32, val) };
            return;
        }
        if bdf.segment != 0 || aligned >= 256 {
            return;
        }
        legacy_write32_locked(bdf.bus, bdf.device, bdf.function, aligned as u8, val);
    }

    #[inline]
    fn read16(self, offset: u16) -> u16 {
        if offset >= PCIE_CONFIG_SPACE_BYTES as u16 {
            return u16::MAX;
        }
        let shift = ((offset & 2) * 8) as u32;
        (self.read32(offset & 0xFFC) >> shift) as u16
    }

    fn write16(self, offset: u16, val: u16) {
        let bdf = self.bdf;
        if offset >= PCIE_CONFIG_SPACE_BYTES as u16 || bdf.device >= 32 || bdf.function >= 8 {
            return;
        }
        let aligned16 = offset & 0xFFE;
        if let Some(addr) = self.ecam_addr(aligned16, 2) {
            // SAFETY: the checked, aligned access lies in the borrowed ECAM window.
            unsafe { write_volatile(addr as *mut u16, val) };
            return;
        }
        if bdf.segment != 0 || aligned16 >= 256 {
            return;
        }
        legacy_write16_locked(bdf.bus, bdf.device, bdf.function, aligned16 as u8, val);
    }
}

/// Read 32 bits from PCI/PCIe configuration space (supports full 4 KiB offset
/// via ECAM, or 256-byte offset via legacy CF8/CFC on segment 0).
pub fn config_read32(bdf: PciBdf, offset: u16) -> u32 {
    if offset >= PCIE_CONFIG_SPACE_BYTES as u16 {
        return u32::MAX;
    }
    with_config_space(bdf, |cfg| cfg.read32(offset))
}

/// Write 32 bits to PCI/PCIe configuration space.
pub fn config_write32(bdf: PciBdf, offset: u16, val: u32) {
    if offset >= PCIE_CONFIG_SPACE_BYTES as u16 {
        return;
    }
    with_config_space(bdf, |cfg| {
        cfg.write32(offset, val);
    })
}

/// Read 16 bits from PCI/PCIe configuration space.
#[inline]
pub fn config_read16(bdf: PciBdf, offset: u16) -> u16 {
    if offset >= PCIE_CONFIG_SPACE_BYTES as u16 {
        return u16::MAX;
    }
    with_config_space(bdf, |cfg| cfg.read16(offset))
}

/// Read 8 bits from PCI/PCIe configuration space.
#[inline]
pub fn config_read8(bdf: PciBdf, offset: u16) -> u8 {
    if offset >= PCIE_CONFIG_SPACE_BYTES as u16 {
        return u8::MAX;
    }
    with_config_space(bdf, |cfg| {
        let shift = ((offset & 3) * 8) as u32;
        (cfg.read32(offset & 0xFFC) >> shift) as u8
    })
}

/// Write 16 bits to PCI/PCIe configuration space.
pub fn config_write16(bdf: PciBdf, offset: u16, val: u16) {
    if offset >= PCIE_CONFIG_SPACE_BYTES as u16 {
        return;
    }
    with_config_space(bdf, |cfg| {
        cfg.write16(offset, val);
    })
}

/// Locate standard PCI capability `cap_id` for `bdf`.
pub fn find_capability(bdf: PciBdf, cap_id: u8) -> Option<u8> {
    with_config_space(bdf, |cfg| {
        walk_standard_capabilities(|off| cfg.read32(off), cap_id)
    })
}

/// Locate PCIe extended capability `ext_cap_id` (`0x100..0xFFC`) for `bdf`.
/// Returns `None` when ECAM is unavailable.
pub fn find_extended_capability(bdf: PciBdf, ext_cap_id: u16) -> Option<u16> {
    if !ecam_is_available() {
        return None;
    }
    with_config_space(bdf, |cfg| {
        walk_extended_capabilities(|off| cfg.read32(off), ext_cap_id)
    })
}

/// Atomically disable and verify PCI Memory Space Enable and Bus Master Enable
/// under `iommu::PCI_CONFIG_LOCK`.
#[must_use]
pub fn disable_memory_and_bus_master(bdf: PciBdf) -> bool {
    with_config_space(bdf, |cfg| {
        let cmd = cfg.read16(PCI_REG_COMMAND);
        let mask = PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER;
        cfg.write16(PCI_REG_COMMAND, cmd & !mask);
        (cfg.read16(PCI_REG_COMMAND) & mask) == 0
    })
}

/// Atomically enable PCI Memory Space Enable while ensuring Bus Master Enable
/// stays DISABLED under `iommu::PCI_CONFIG_LOCK`.
///
/// Drivers must use this before probing MMIO registers and programming DMA base
/// addresses so no pre-existing bootloader/firmware DMA engine can fire while
/// BME is active.
#[must_use]
pub fn enable_memory_space_only(bdf: PciBdf) -> bool {
    with_config_space(bdf, |cfg| {
        let cmd = cfg.read16(PCI_REG_COMMAND);
        let next = (cmd | PCI_CMD_MEMORY_SPACE) & !PCI_CMD_BUS_MASTER;
        cfg.write16(PCI_REG_COMMAND, next);
        let readback = cfg.read16(PCI_REG_COMMAND);
        (readback & (PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER)) == PCI_CMD_MEMORY_SPACE
    })
}

/// Atomically enable and verify PCI Memory Space Enable and Bus Master Enable
/// under `iommu::PCI_CONFIG_LOCK`.
pub fn enable_memory_and_bus_master(bdf: PciBdf) -> bool {
    with_config_space(bdf, |cfg| {
        let cmd = cfg.read16(PCI_REG_COMMAND);
        let mask = PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER;
        cfg.write16(PCI_REG_COMMAND, cmd | mask);
        (cfg.read16(PCI_REG_COMMAND) & mask) == mask
    })
}

/// Probe and size an MMIO BAR (`bar_index` in `0..=5`) atomically under
/// `iommu::PCI_CONFIG_LOCK`.
///
/// Validates:
/// - `bar_index` is not the upper half of a preceding 64-bit BAR
/// - BAR is MMIO (`bit 0 == 0`) with valid type `0` (32-bit) or `2` (64-bit)
/// - MSE and BME are cleared and verified `0` before writing sizing all-ones
/// - Power-of-two size, natural alignment, no overflow, and a complete
///   page-mappable aperture disjoint from usable RAM
pub fn probe_mmio_bar(bdf: PciBdf, bar_index: u8) -> Option<PciBarInfo> {
    if bar_index >= 6 {
        return None;
    }
    with_config_space(bdf, |cfg| probe_mmio_bar_locked(cfg, bar_index))
}

/// Configuration accesses used while sizing a BAR under `PCI_CONFIG_LOCK`.
/// Hosted tests supply register readback without issuing privileged I/O.
trait BarConfig {
    fn read32(&self, offset: u16) -> u32;
    fn write32(&mut self, offset: u16, value: u32);
    fn read_command(&self) -> u16;
    fn write_command(&mut self, value: u16);
}

impl BarConfig for ConfigSpace<'_> {
    fn read32(&self, offset: u16) -> u32 {
        ConfigSpace::read32(*self, offset)
    }

    fn write32(&mut self, offset: u16, value: u32) {
        ConfigSpace::write32(*self, offset, value);
    }

    fn read_command(&self) -> u16 {
        ConfigSpace::read16(*self, PCI_REG_COMMAND)
    }

    fn write_command(&mut self, value: u16) {
        ConfigSpace::write16(*self, PCI_REG_COMMAND, value);
    }
}

fn probe_mmio_bar_locked(mut config: impl BarConfig, bar_index: u8) -> Option<PciBarInfo> {
    if bar_index >= 6 {
        return None;
    }
    // Walk BARs 0..bar_index so an upper half of a 64-bit BAR can never be misread as a BAR.
    let mut i = 0u8;
    while i < bar_index {
        let raw = config.read32(PCI_REG_BAR0 + (i as u16) * 4);
        let is_mem = (raw & 1) == 0;
        let is_64 = is_mem && (((raw >> 1) & 0x3) == 0x2);
        if is_64 {
            if i + 1 == bar_index {
                return None;
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    let bar_off = PCI_REG_BAR0 + (bar_index as u16) * 4;
    let orig_cmd = config.read_command();
    let orig_lo = config.read32(bar_off);

    // Must be an MMIO BAR (bit 0 == 0) with valid type 0 (32-bit) or 2 (64-bit).
    if (orig_lo & 1) != 0 {
        return None;
    }
    let bar_type = (orig_lo >> 1) & 0x3;
    let is_64bit = match bar_type {
        0 => false,
        2 => {
            if bar_index >= 5 {
                return None;
            }
            true
        }
        _ => return None,
    };
    let orig_hi = if is_64bit {
        config.read32(bar_off + 4)
    } else {
        0
    };

    let phys_base = ((orig_hi as u64) << 32) | ((orig_lo & !0xFu32) as u64);
    if phys_base == 0 {
        return None;
    }

    // Clear and verify MSE/BME/IOSE before writing all-ones to size the BAR.
    let decode_mask = PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_IO_SPACE;
    config.write_command(orig_cmd & !decode_mask);
    if (config.read_command() & (PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER)) != 0 {
        config.write_command(orig_cmd);
        return None;
    }

    // Size 64-bit BARs atomically by writing all-ones to both dwords before
    // reading back, then restore both original dwords and command register.
    config.write32(bar_off, u32::MAX);
    if is_64bit {
        config.write32(bar_off + 4, u32::MAX);
    }
    let size_lo = config.read32(bar_off);
    let size_hi = if is_64bit {
        config.read32(bar_off + 4)
    } else {
        u32::MAX
    };

    // Restore original BAR registers and command register immediately.
    config.write32(bar_off, orig_lo);
    if is_64bit {
        config.write32(bar_off + 4, orig_hi);
    }
    config.write_command(orig_cmd);

    let mask = ((size_hi as u64) << 32) | ((size_lo & !0xFu32) as u64);
    if mask == 0 || mask == u64::MAX {
        return None;
    }
    let size = (!mask).wrapping_add(1);
    // Check the full BAR even when the driver will map only a register prefix.
    crate::checked_mmio_aperture(phys_base, size)?;

    Some(PciBarInfo {
        phys_base,
        size,
        is_64bit,
    })
}

/// Pre-probe a device's MSI-X table BAR (if it uses a separate BAR or lies
/// outside BAR0) while MSE/BME are still disabled during controller bring-up.
pub fn preprobe_msix_bar(bdf: PciBdf) -> Option<PreprobedMsixBar> {
    with_config_space(bdf, preprobe_msix_bar_locked)
}

/// The segment-zero virtio probe already holds the PCI lock and uses
/// CF8/CFC for the rest of its scan. Do not resolve ECAM under that lock.
pub(crate) fn preprobe_msix_bar_under_pci_lock(bdf: PciBdf) -> Option<PreprobedMsixBar> {
    preprobe_msix_bar_locked(ConfigSpace { bdf, ecam: None })
}

fn preprobe_msix_bar_locked(cfg: ConfigSpace<'_>) -> Option<PreprobedMsixBar> {
    let cap = walk_standard_capabilities(|off| cfg.read32(off), PCI_CAP_ID_MSIX)?;
    if (cap as u16) + 12 > 0x100 {
        return None;
    }
    let table_reg = cfg.read32(cap as u16 + 4);
    let bir = (table_reg & 0x7) as u8;
    let bar = probe_mmio_bar_locked(cfg, bir)?;
    Some(PreprobedMsixBar { bir, bar })
}

// ============================================================================
// MSI / MSI-X Interrupt Allocator Hooks & Device Programming
// ============================================================================

struct MsiHooks {
    alloc_vector: fn(Option<fn(u8)>) -> Option<u8>,
    free_vector: fn(u8),
    target_lapic_id: fn() -> u32,
    irq_count: fn(u8) -> u64,
}

static MSI_HOOKS: spin::Once<MsiHooks> = spin::Once::new();

/// Register architecture-level MSI vector allocator callbacks (`arch::msi`).
pub fn register_msi_hooks(
    alloc_vector: fn(Option<fn(u8)>) -> Option<u8>,
    free_vector: fn(u8),
    target_lapic_id: fn() -> u32,
    irq_count: fn(u8) -> u64,
) {
    MSI_HOOKS.call_once(|| MsiHooks {
        alloc_vector,
        free_vector,
        target_lapic_id,
        irq_count,
    });
}

fn free_msi_vector_hook(vector: u8) {
    if let Some(hooks) = MSI_HOOKS.get() {
        (hooks.free_vector)(vector);
    }
}

/// Query cumulative MSI interrupt count for `vector`.
pub fn msi_irq_count(vector: u8) -> u64 {
    MSI_HOOKS.get().map(|h| (h.irq_count)(vector)).unwrap_or(0)
}

/// Compute MSI `(addr_lo, addr_hi, data)` for direct LAPIC delivery (requires
/// 8-bit xAPIC destination ID `<= 255`).
pub fn encode_direct_msi_message(dest_lapic_id: u32, vector: u8) -> Option<(u32, u32, u32)> {
    if dest_lapic_id > 255 {
        return None;
    }
    let addr = LAPIC_MSI_ADDR_BASE | ((dest_lapic_id as u64) << 12);
    Some((addr as u32, (addr >> 32) as u32, vector as u32))
}

/// Enable PCI MSI-X (preferred) or MSI (fallback) for `bdf`, routing vector 0
/// to `handler` on the BSP LAPIC (using VT-d interrupt remapping when active).
///
/// Requires any separate MSI-X BAR to be passed via `preprobed_msix_bar` so
/// this function NEVER clears MSE/BME or sizes BARs on a live controller.
pub fn enable_device_msi(
    bdf: PciBdf,
    handler: Option<fn(u8)>,
    bar0_mapped: Option<(u64, u64, usize)>,
    preprobed_msix_bar: Option<PreprobedMsixBar>,
) -> Result<MsiAllocation, PcieError> {
    let hooks = MSI_HOOKS.get().ok_or(PcieError::NoMsiAllocator)?;
    let msix_cap = find_capability(bdf, PCI_CAP_ID_MSIX);
    let msi_cap = find_capability(bdf, PCI_CAP_ID_MSI);
    if msix_cap.is_none() && msi_cap.is_none() {
        return Err(PcieError::NoMsiCapability);
    }

    let dest_lapic = (hooks.target_lapic_id)();
    let vector = (hooks.alloc_vector)(handler).ok_or(PcieError::NoFreeVector)?;

    // Allocate VT-d IRTE if interrupt remapping is active; fail closed on IOMMU error.
    let mut ir_handle = match iommu::allocate_device_msi_irte(bdf.to_iommu_id(), vector, dest_lapic)
    {
        Ok(handle) => handle,
        Err(_) => {
            (hooks.free_vector)(vector);
            return Err(PcieError::IommuIrFailed);
        }
    };

    let (addr_lo, addr_hi, msg_data) = match ir_handle {
        Some(ref handle) => (
            handle.msi_address_lo(),
            handle.msi_address_hi(),
            handle.msi_data(),
        ),
        None => match encode_direct_msi_message(dest_lapic, vector) {
            Some(msg) => msg,
            None => {
                (hooks.free_vector)(vector);
                return Err(PcieError::IommuIrFailed);
            }
        },
    };

    // Prefer MSI-X when present.
    if let Some(cap) = msix_cap {
        match configure_msix(
            bdf,
            cap,
            msi_cap,
            vector,
            addr_lo,
            addr_hi,
            msg_data,
            ir_handle.take(),
            bar0_mapped,
            preprobed_msix_bar,
        ) {
            Ok(alloc) => return Ok(alloc),
            Err(returned_ir) => {
                ir_handle = returned_ir;
            }
        }
    }

    // Fall back to standard MSI.
    if let Some(cap) = msi_cap {
        return configure_msi(
            bdf,
            cap,
            msix_cap,
            vector,
            addr_lo,
            addr_hi,
            msg_data,
            ir_handle.take(),
        );
    }

    if let Some(handle) = ir_handle {
        let _ = iommu::free_device_msi_irte(bdf.to_iommu_id(), handle);
    }
    (hooks.free_vector)(vector);
    Err(PcieError::NoMsiCapability)
}

/// Compute and validate the MMIO window for a separate MSI-X BAR table (`#538`).
fn msix_separate_bar_window(
    bar: PciBarInfo,
    table_offset: u64,
    table_bytes: usize,
) -> Option<mm::memory::DeviceMmioWindow> {
    let table_len = table_bytes as u64;
    let map_limit = table_len.checked_add(0x1FFF).map(|v| v & !0xFFFu64)?;
    mm::memory::checked_device_mmio_window(
        bar.phys_base,
        bar.size,
        table_offset,
        table_len,
        table_len,
        map_limit,
    )
}

#[allow(clippy::too_many_arguments)]
fn configure_msix(
    bdf: PciBdf,
    cap: u8,
    msi_cap: Option<u8>,
    vector: u8,
    addr_lo: u32,
    addr_hi: u32,
    msg_data: u32,
    ir_handle: Option<IrteHandle>,
    bar0_mapped: Option<(u64, u64, usize)>,
    preprobed_msix_bar: Option<PreprobedMsixBar>,
) -> Result<MsiAllocation, Option<IrteHandle>> {
    // MSI-X capability header is 12 bytes (offsets cap..cap+12 must fit inside 256B config space).
    if (cap as u16) + 12 > 0x100 {
        return Err(ir_handle);
    }

    let (ctrl, table_entries, bir, table_offset) = with_config_space(bdf, |cfg| {
        let ctrl = cfg.read16(cap as u16 + 2);
        let table_entries = ((ctrl & MSIX_CTRL_TABLE_SIZE_MASK) as usize) + 1;
        let table_reg = cfg.read32(cap as u16 + 4);
        let bir = (table_reg & 0x7) as u8;
        let table_offset = (table_reg & !0x7u32) as u64;
        (ctrl, table_entries, bir, table_offset)
    });
    let Some(table_bytes) = table_entries.checked_mul(16) else {
        return Err(ir_handle);
    };

    let (dedicated_mapping, entry0_virt) = if bir == 0
        && bar0_mapped.is_some_and(|(_, _, len)| {
            table_offset
                .checked_add(table_bytes as u64)
                .is_some_and(|end| end <= len as u64)
        }) {
        let (_, bar0_virt, _) = bar0_mapped.unwrap();
        let Some(virt) = bar0_virt.checked_add(table_offset) else {
            return Err(ir_handle);
        };
        (None, virt)
    } else if let Some(pre) = preprobed_msix_bar.filter(|p| p.bir == bir) {
        // Validate the separate MSI-X BAR against alignment, BAR bounds,
        // architectural physical width, and usable-RAM disjointness before
        // mapping or writing table entries.
        let Some(window) = msix_separate_bar_window(pre.bar, table_offset, table_bytes) else {
            return Err(ir_handle);
        };
        let Ok(mapping) = crate::map_checked_mmio_window(window) else {
            return Err(ir_handle);
        };
        let Some(virt) = mapping.virt_base().checked_add(window.in_page) else {
            return Err(ir_handle);
        };
        (Some(mapping), virt)
    } else {
        // Never call probe_mmio_bar on a live device; fall back to MSI if BAR wasn't pre-probed.
        return Err(ir_handle);
    };

    // Enforce PCIe mutual exclusion: disable standard MSI if present, disable INTx,
    // and enable MSI-X with Function Mask set while programming the table.
    with_config_space(bdf, |cfg| {
        if let Some(mcap) = msi_cap {
            if (mcap as u16) + 4 <= 0x100 {
                let mctrl = cfg.read16(mcap as u16 + 2);
                if (mctrl & MSI_CTRL_ENABLE) != 0 {
                    cfg.write16(mcap as u16 + 2, mctrl & !MSI_CTRL_ENABLE);
                }
            }
        }
        let cmd = cfg.read16(PCI_REG_COMMAND);
        cfg.write16(PCI_REG_COMMAND, cmd | PCI_CMD_INTX_DISABLE);
        cfg.write16(
            cap as u16 + 2,
            ctrl | MSIX_CTRL_ENABLE | MSIX_CTRL_FUNC_MASK,
        );
    });

    // Mask all unused MSI-X table entries (1..table_entries) before clearing Function Mask.
    for idx in 1..table_entries {
        let entry_ctrl = entry0_virt + (idx as u64) * 16 + 12;
        unsafe {
            write_volatile(entry_ctrl as *mut u32, 1u32);
        }
    }

    // Program MSI-X Table Entry 0 (addr_lo, addr_hi, msg_data, vector_ctrl=0) and flush via readback.
    unsafe {
        write_volatile(entry0_virt as *mut u32, addr_lo);
        write_volatile((entry0_virt + 4) as *mut u32, addr_hi);
        write_volatile((entry0_virt + 8) as *mut u32, msg_data);
        write_volatile((entry0_virt + 12) as *mut u32, 0u32);
        let _ = read_volatile((entry0_virt + 12) as *const u32);
    }

    // Clear Function Mask so entry 0 can deliver interrupts.
    with_config_space(bdf, |cfg| {
        cfg.write16(
            cap as u16 + 2,
            (ctrl | MSIX_CTRL_ENABLE) & !MSIX_CTRL_FUNC_MASK,
        );
    });

    Ok(MsiAllocation {
        vector,
        mode: MsiMode::MsiX,
        bdf,
        cap_offset: cap,
        msix_table_mapping: dedicated_mapping,
        msix_entry0_virt: entry0_virt,
        ir_handle,
        active: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn configure_msi(
    bdf: PciBdf,
    cap: u8,
    msix_cap: Option<u8>,
    vector: u8,
    addr_lo: u32,
    addr_hi: u32,
    msg_data: u32,
    ir_handle: Option<IrteHandle>,
) -> Result<MsiAllocation, PcieError> {
    let enabled = with_config_space(bdf, |cfg| {
        if (cap as u16) + 10 > 0x100 {
            return false;
        }
        let ctrl = cfg.read16(cap as u16 + 2);
        let is_64bit = (ctrl & MSI_CTRL_64BIT) != 0;
        let has_pvm = (ctrl & MSI_CTRL_PVM) != 0;
        let required_bytes: u16 = match (is_64bit, has_pvm) {
            (false, false) => 12,
            (true, false) => 16,
            (false, true) => 20,
            (true, true) => 24,
        };
        if (cap as u16) + required_bytes > 0x100 || (!is_64bit && addr_hi != 0) {
            return false;
        }

        // Enforce PCIe mutual exclusion: ensure MSI-X is disabled if present.
        if let Some(xcap) = msix_cap {
            if (xcap as u16) + 4 <= 0x100 {
                let xctrl = cfg.read16(xcap as u16 + 2);
                if (xctrl & MSIX_CTRL_ENABLE) != 0 {
                    cfg.write16(
                        xcap as u16 + 2,
                        (xctrl | MSIX_CTRL_FUNC_MASK) & !MSIX_CTRL_ENABLE,
                    );
                }
            }
        }

        // Disable MSI while updating address/data registers.
        cfg.write16(cap as u16 + 2, ctrl & !MSI_CTRL_ENABLE);
        cfg.write32(cap as u16 + 4, addr_lo);
        if is_64bit {
            cfg.write32(cap as u16 + 8, addr_hi);
            cfg.write16(cap as u16 + 12, (msg_data & 0xFFFF) as u16);
            if has_pvm {
                cfg.write32(cap as u16 + 16, 0);
            }
        } else {
            cfg.write16(cap as u16 + 8, (msg_data & 0xFFFF) as u16);
            if has_pvm {
                cfg.write32(cap as u16 + 12, 0);
            }
        }

        // Disable legacy INTx and enable 1-vector MSI (`MME = 0`, `Enable = 1`).
        let cmd = cfg.read16(PCI_REG_COMMAND);
        cfg.write16(PCI_REG_COMMAND, cmd | PCI_CMD_INTX_DISABLE);
        let next_ctrl = (ctrl & !MSI_CTRL_MME_MASK) | MSI_CTRL_ENABLE;
        cfg.write16(cap as u16 + 2, next_ctrl);

        true
    });
    if !enabled {
        if let Some(handle) = ir_handle {
            let _ = iommu::free_device_msi_irte(bdf.to_iommu_id(), handle);
        }
        free_msi_vector_hook(vector);
        return Err(PcieError::NoMsiCapability);
    }

    Ok(MsiAllocation {
        vector,
        mode: MsiMode::Msi,
        bdf,
        cap_offset: cap,
        msix_table_mapping: None,
        msix_entry0_virt: 0,
        ir_handle,
        active: true,
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ecam_maps_before_pci_lock_and_keeps_one_window_for_the_transaction() {
        crate::tests::with_mmio_test_ram(&[(0x0010_0000, 0x0020_0000)], || {
            let mut state = EcamState::new();
            let seg = EcamSegment {
                base_address: 0xe000_0000,
                segment_group: 1,
                start_bus: 2,
                end_bus: 2,
            };
            let phys = seg.bus_phys_base(2).unwrap();
            let bdf = PciBdf::new(1, 2, 31, 7);
            // Use the last function in a real, aligned, hosted backing buffer.
            let mut buf = alloc::vec![0u32; ECAM_BYTES_PER_BUS as usize / 4];
            let map = |phys, len| {
                assert!(iommu::PCI_CONFIG_LOCK.try_lock().is_some());
                assert_eq!((phys, len), (0xe020_0000, ECAM_BYTES_PER_BUS as usize));
                Ok(MappedMmioWindow {
                    reservation_start: 0,
                    reservation_end: 0,
                    virt_base: buf.as_mut_ptr() as u64,
                    len,
                    committed: true, // The Vec owns this memory.
                })
            };
            with_ecam_config(&mut state, bdf, phys, map, |cfg| {
                assert!(iommu::PCI_CONFIG_LOCK.try_lock().is_none());
                cfg.write32(0xffc, 0x1234_5678);
                cfg.write16(0xffe, 0xabcd);
                assert_eq!(cfg.read32(0xffc), 0xabcd_5678);
                assert_eq!(cfg.read16(0xffe), 0xabcd);
                assert_eq!(cfg.ecam_addr(0xffe, 4), None);
            });
            assert!(iommu::PCI_CONFIG_LOCK.try_lock().is_some());
            assert_eq!(buf.last(), Some(&0xabcd_5678));
            with_ecam_config(
                &mut state,
                bdf,
                phys,
                |_, _| panic!("remapped cached bus"),
                |cfg| {
                    assert!(iommu::PCI_CONFIG_LOCK.try_lock().is_none());
                    assert_eq!(cfg.read32(0xffc), 0xabcd_5678);
                },
            );
            assert!(state.take_unpinned_bus(1, 2).is_some());
            // A failed mapping must not retry allocation from a locked accessor.
            with_ecam_config(
                &mut state,
                bdf,
                phys,
                |_, _| Err(crate::BlockError::NoMem),
                |cfg| {
                    assert_eq!(cfg.read32(0x100), u32::MAX);
                },
            );
        });
    }

    fn build_mcfg(entries: &[(u64, u16, u8, u8)]) -> alloc::vec::Vec<u8> {
        let total = MCFG_HEADER_BYTES + entries.len() * MCFG_ENTRY_BYTES;
        let mut buf = alloc::vec![0u8; total];
        buf[0..4].copy_from_slice(b"MCFG");
        buf[4..8].copy_from_slice(&(total as u32).to_le_bytes());
        buf[8] = 1; // revision
        for (i, &(base, seg, start_bus, end_bus)) in entries.iter().enumerate() {
            let off = MCFG_HEADER_BYTES + i * MCFG_ENTRY_BYTES;
            buf[off..off + 8].copy_from_slice(&base.to_le_bytes());
            buf[off + 8..off + 10].copy_from_slice(&seg.to_le_bytes());
            buf[off + 10] = start_bus;
            buf[off + 11] = end_bus;
        }
        let sum = buf.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        buf[9] = 0u8.wrapping_sub(sum);
        buf
    }

    #[test]
    fn mcfg_parser_accepts_valid_multi_segment_table() {
        let raw = build_mcfg(&[(0xB000_0000, 0, 0, 255), (0xC000_0000, 1, 0, 31)]);
        let (segs, count) = parse_mcfg_table(&raw).expect("valid MCFG");
        assert_eq!(count, 2);
        assert_eq!(segs[0].base_address, 0xB000_0000);
        assert_eq!(segs[0].segment_group, 0);
        assert_eq!(segs[0].start_bus, 0);
        assert_eq!(segs[0].end_bus, 255);
        assert_eq!(segs[0].bus_phys_base(3), Some(0xB030_0000));
        assert_eq!(segs[1].segment_group, 1);
        assert_eq!(segs[1].bus_phys_base(32), None);
    }

    #[test]
    fn ecam_bus_mapping_rejects_ram_before_evicting_a_cached_bus() {
        let raw = build_mcfg(&[(0xB000_0000, 1, 3, 5)]);
        let (segs, count) = parse_mcfg_table(&raw).expect("valid MCFG");
        assert_eq!(count, 1);
        let seg = segs[0];
        let mut state = EcamState::new();
        // Only the last page of bus 4 is RAM. The base and both adjacent
        // bus windows are disjoint, and start_bus is not zero.
        crate::tests::with_mmio_test_ram(&[(0xB04F_F000, 0xB050_0000)], || {
            let bus4 = seg.bus_phys_base(4).unwrap();
            assert_eq!(bus4, 0xB040_0000);
            let next = seg.bus_phys_base(5).unwrap();
            assert!(crate::checked_mmio_aperture(next, ECAM_BYTES_PER_BUS).is_some());
            assert!(state
                .get_or_map_bus(1, 4, bus4, crate::map_single_mmio_window)
                .is_none());
            assert!(state.mapped_buses.iter().all(Option::is_none));

            // A full cache makes a too-late check observable even if the
            // lower-level mapper also rejects the bad window.
            for (bus, entry) in state.mapped_buses.iter_mut().enumerate() {
                *entry = Some(MappedEcamBus {
                    segment: 0,
                    bus: bus as u8,
                    virt_base: 0,
                    mapping: MappedMmioWindow {
                        reservation_start: 0,
                        reservation_end: 0,
                        virt_base: 0,
                        len: 0,
                        committed: false,
                    },
                    pinned: false,
                });
            }
            assert!(state
                .get_or_map_bus(1, 4, bus4, crate::map_single_mmio_window)
                .is_none());
            assert!(state.mapped_buses.iter().all(Option::is_some));
        });
    }

    #[test]
    fn mcfg_parser_rejects_bad_checksum_alignment_and_bus_order() {
        let mut bad_cksum = build_mcfg(&[(0xB000_0000, 0, 0, 15)]);
        bad_cksum[9] ^= 1;
        assert_eq!(
            parse_mcfg_table(&bad_cksum),
            Err(PcieError::InvalidChecksum)
        );

        let unaligned = build_mcfg(&[(0xB000_1000, 0, 0, 15)]);
        assert_eq!(parse_mcfg_table(&unaligned), Err(PcieError::InvalidEntry));

        let bad_range = build_mcfg(&[(0xB000_0000, 0, 10, 5)]);
        assert_eq!(parse_mcfg_table(&bad_range), Err(PcieError::InvalidEntry));
    }

    #[test]
    fn kexec_quiesces_multiple_ecam_windows_including_sparse_functions() {
        let raw = build_mcfg(&[(0xb000_0000, 0, 2, 3), (0xc000_0000, 7, 255, 255)]);
        let (segments, count) = parse_mcfg_table(&raw).unwrap();
        let bus_words = ECAM_BYTES_PER_BUS as usize / 4;
        let fn_words = PCIE_CONFIG_SPACE_BYTES / 4;
        let mut cfg = alloc::vec![u32::MAX; 3 * bus_words];
        let endpoints = [0, bus_words + 7 * fn_words, 3 * bus_words - fn_words];
        for offset in endpoints {
            cfg[offset] = 0x1234;
            cfg[offset + 1] = 0xabcd_0007; // Status + BME + memory + I/O
            cfg[offset + 2] = 0x0108_0200;
        }
        for (index, class) in [(1, 0x0600), (2, 0x0604)] {
            let offset = index * fn_words;
            cfg[offset] = 0x1234;
            cfg[offset + 1] = 7;
            cfg[offset + 2] = class << 16;
        }
        let mut bases = [None; MAX_ECAM_SEGMENTS];
        bases[0] = Some(cfg.as_mut_ptr() as u64);
        bases[1] = Some(cfg[2 * bus_words..].as_mut_ptr() as u64);
        let registry = EcamRegistry {
            segments,
            count,
            bases,
        };
        let mut legacy_buses = alloc::vec::Vec::new();
        assert!(quiesce_buses(
            Some(&registry),
            // SAFETY: the three aligned mock buses live until the walk ends.
            |base| unsafe { quiesce_ecam_bus(base) },
            |bus| {
                legacy_buses.push(bus);
                true
            },
        ));
        // Partial segment 0 ECAM covers buses 2..=3; all other 254 segment 0
        // buses must still be quiesced via legacy CF8/CFC without re-visiting 2..=3.
        assert_eq!(legacy_buses.len(), 254);
        assert!(!legacy_buses.contains(&2));
        assert!(!legacy_buses.contains(&3));
        assert!(legacy_buses.contains(&0));
        assert!(legacy_buses.contains(&255));
        for offset in endpoints {
            assert_eq!(cfg[offset + 1], 0xabcd_0003);
        }
        assert_eq!(cfg[fn_words + 1], 7);
        assert_eq!(cfg[2 * fn_words + 1], 7);
        assert_eq!(cfg[3 * fn_words + 1], u32::MAX);

        // Full segment 0 ECAM coverage (0..=255) skips legacy CF8/CFC entirely.
        let full_raw = build_mcfg(&[(0xb000_0000, 0, 0, 255)]);
        let (full_segments, full_count) = parse_mcfg_table(&full_raw).unwrap();
        let mut full_bases = [None; MAX_ECAM_SEGMENTS];
        full_bases[0] = Some(0x2000_0000);
        let full_registry = EcamRegistry {
            segments: full_segments,
            count: full_count,
            bases: full_bases,
        };
        let mut ecam_count = 0usize;
        assert!(quiesce_buses(
            Some(&full_registry),
            |_| {
                ecam_count += 1;
                true
            },
            |_| panic!("full segment zero ECAM must not fall back to legacy CF8/CFC"),
        ));
        assert_eq!(ecam_count, 256);
        assert!(ecam_registry_covers_full_segment(&full_registry, 0));
        assert!(!ecam_registry_covers_full_segment(&full_registry, 1));
        assert!(!ecam_registry_covers_full_segment(&registry, 0));
        assert!(!ecam_registry_covers_full_segment(&registry, 7));

        // Split MCFG windows that jointly cover all 256 buses of segment 1 pass.
        let split_raw = build_mcfg(&[(0xb000_0000, 1, 0, 127), (0xc000_0000, 1, 128, 255)]);
        let (split_segments, split_count) = parse_mcfg_table(&split_raw).unwrap();
        let mut split_bases = [None; MAX_ECAM_SEGMENTS];
        split_bases[0] = Some(0x3000_0000);
        split_bases[1] = Some(0x4000_0000);
        let split_registry = EcamRegistry {
            segments: split_segments,
            count: split_count,
            bases: split_bases,
        };
        assert!(ecam_registry_covers_full_segment(&split_registry, 1));
        let mut missing_base = split_registry;
        missing_base.bases[1] = None;
        assert!(!ecam_registry_covers_full_segment(&missing_base, 1));
    }

    #[test]
    fn kexec_legacy_only_without_segment_zero_and_missing_mappings_fail_closed() {
        let raw = build_mcfg(&[(0xb000_0000, 1, 64, 64)]);
        let (segments, count) = parse_mcfg_table(&raw).unwrap();
        let mut r = EcamRegistry {
            segments,
            count,
            bases: [None; MAX_ECAM_SEGMENTS],
        };
        assert!(!quiesce_buses(Some(&r), |_| panic!(), |_| panic!()));
        r.bases[0] = Some(0x100000);
        let mut legacy_count = 0;
        assert!(quiesce_buses(
            Some(&r),
            |base| base == 0x100000,
            |bus| {
                assert_eq!(usize::from(bus), legacy_count);
                legacy_count += 1;
                true
            }
        ));
        assert_eq!(legacy_count, 256);
        assert!(!quiesce_buses(Some(&r), |_| false, |_| true));
        assert!(!quiesce_buses(None, |_| panic!(), |bus| bus != 255));
        r.segments[0].segment_group = 0;
        r.bases[0] = None;
        assert!(!quiesce_buses(Some(&r), |_| panic!(), |_| panic!()));
        let oversized = build_mcfg(&[(0xb000_0000, 1, 0, 0); MAX_ECAM_SEGMENTS + 1]);
        assert_eq!(parse_mcfg_table(&oversized), Err(PcieError::InvalidLength));
    }

    #[test]
    fn kexec_refuses_stuck_or_unreadable_bus_master() {
        for readback in [7, u32::MAX] {
            let mut reads = 0;
            let mut writes = 0;
            assert!(!quiesce_bus(
                |dev, func, reg| match (dev, func, reg) {
                    (1, 3, PCI_REG_VENDOR_ID) => 0x1234,
                    (1, 3, PCI_REG_CLASS_REV) => 0x0200_0000,
                    (1, 3, PCI_REG_COMMAND) => {
                        reads += 1;
                        if reads == 1 {
                            7
                        } else {
                            readback
                        }
                    }
                    _ => u32::MAX,
                },
                |dev, func, cmd| {
                    assert_eq!((dev, func, cmd), (1, 3, 3));
                    writes += 1;
                },
            ));
            assert_eq!((reads, writes), (2, 1));
        }
    }

    #[test]
    fn capability_walkers_find_msi_msix_and_break_cycles() {
        let mut cfg = [0u32; 1024]; // 4 KiB config space
        cfg[1] = (PCI_STATUS_CAP_LIST as u32) << 16;
        cfg[0x34 / 4] = 0x40;
        cfg[0x40 / 4] = (0x60u32 << 8) | (PCI_CAP_ID_EXP as u32);
        cfg[0x60 / 4] = (0x80u32 << 8) | (PCI_CAP_ID_MSI as u32);
        cfg[0x80 / 4] = PCI_CAP_ID_MSIX as u32;

        cfg[0x100 / 4] = (0x200u32 << 20) | (1u32 << 16) | 0x0001;
        cfg[0x200 / 4] = (1u32 << 16) | 0x000E;

        let read32 = |off: u16| cfg[(off as usize) / 4];
        assert_eq!(
            walk_standard_capabilities(read32, PCI_CAP_ID_EXP),
            Some(0x40)
        );
        assert_eq!(
            walk_standard_capabilities(read32, PCI_CAP_ID_MSI),
            Some(0x60)
        );
        assert_eq!(
            walk_standard_capabilities(read32, PCI_CAP_ID_MSIX),
            Some(0x80)
        );
        assert_eq!(walk_standard_capabilities(read32, 0x09), None);

        assert_eq!(walk_extended_capabilities(read32, 0x0001), Some(0x100));
        assert_eq!(walk_extended_capabilities(read32, 0x000E), Some(0x200));
        assert_eq!(walk_extended_capabilities(read32, 0x0010), None);

        // Inject cycles in both standard and extended capability lists.
        cfg[0x80 / 4] = (0x40u32 << 8) | (PCI_CAP_ID_MSIX as u32);
        cfg[0x200 / 4] = (0x100u32 << 20) | (1u32 << 16) | 0x000E;
        let read_cyc = |off: u16| cfg[(off as usize) / 4];
        assert_eq!(walk_standard_capabilities(read_cyc, 0x99), None);
        assert_eq!(walk_extended_capabilities(read_cyc, 0x9999), None);
    }

    #[test]
    fn direct_msi_message_encoding_rejects_x2apic_dest_ids() {
        assert_eq!(
            encode_direct_msi_message(0, 0x40),
            Some((0xFEE0_0000, 0, 0x40))
        );
        assert_eq!(
            encode_direct_msi_message(3, 0x47),
            Some((0xFEE0_3000, 0, 0x47))
        );
        assert_eq!(encode_direct_msi_message(256, 0x40), None);
    }

    #[test]
    fn probe_mmio_bar_locked_rejects_ram_anywhere_in_bar0_or_bar5() {
        struct Config {
            bars: [u32; 6],
            command: u16,
        }

        impl BarConfig for &mut Config {
            fn read32(&self, offset: u16) -> u32 {
                self.bars[usize::from((offset - PCI_REG_BAR0) / 4)]
            }

            fn write32(&mut self, offset: u16, value: u32) {
                assert_eq!(
                    self.command & (PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER),
                    0
                );
                let index = usize::from((offset - PCI_REG_BAR0) / 4);
                // A 128 KiB 64-bit BAR0 and a 16 KiB 32-bit BAR5.
                self.bars[index] = match (index, value) {
                    (0, u32::MAX) => 0xFFFE_0004,
                    (5, u32::MAX) => 0xFFFF_C000,
                    _ => value,
                };
            }

            fn read_command(&self) -> u16 {
                self.command
            }

            fn write_command(&mut self, value: u16) {
                self.command = value;
            }
        }

        let bars = [0x0000_0004, 1, 0, 0, 0, 0xFE00_0000];
        let command = PCI_CMD_MEMORY_SPACE | PCI_CMD_BUS_MASTER;
        let mut config = Config { bars, command };
        mm::memory::with_usable_ram_spans_for_test(&[(0x0010_0000, 0x8000_0000)], || {
            let bar0 = probe_mmio_bar_locked(&mut config, 0).expect("disjoint NVMe BAR0");
            assert_eq!((bar0.phys_base, bar0.size), (0x1_0000_0000, 0x2_0000));
            let bar5 = probe_mmio_bar_locked(&mut config, 5).expect("disjoint AHCI ABAR");
            assert_eq!((bar5.phys_base, bar5.size), (0xFE00_0000, 0x4000));
        });
        // Only the last page overlaps, beyond either driver's mapped prefix.
        mm::memory::with_usable_ram_spans_for_test(
            &[(0xFE00_3000, 0xFE00_4000), (0x1_0001_F000, 0x1_0002_0000)],
            || {
                assert!(probe_mmio_bar_locked(&mut config, 0).is_none());
                assert!(probe_mmio_bar_locked(&mut config, 5).is_none());
                assert_eq!(config.bars, bars);
                assert_eq!(config.command, command);
            },
        );
        mm::memory::with_usable_ram_spans_for_test(&[], || {
            assert!(probe_mmio_bar_locked(&mut config, 0).is_none());
        });
    }

    #[test]
    fn msix_separate_bar_accepts_offset_table_covering_three_pages() {
        crate::tests::with_mmio_test_ram(&[(0x0010_0000, 0x8000_0000)], || {
            let bar = PciBarInfo {
                phys_base: 0xFE00_0000,
                size: 0x4000,
                is_64bit: true,
            };
            let window = msix_separate_bar_window(bar, 0x1008, 0x2000).unwrap();
            assert_eq!(window.page.as_u64(), 0xFE00_1000);
            assert_eq!((window.in_page, window.map_len), (8, 0x3000));
            // Mapping must accept the BAR-validated subrange as is.
            assert!(matches!(
                crate::map_checked_mmio_window(window),
                Err(crate::BlockError::NoMem)
            ));
        });
    }

    #[test]
    fn msix_separate_bar_window_validates_bounds_overflow_and_ram_disjointness() {
        mm::memory::with_usable_ram_spans_for_test(&[(0x0010_0000, 0x8000_0000)], || {
            let mmio_bar = PciBarInfo {
                phys_base: 0xFE00_0000,
                size: 0x4000,
                is_64bit: true,
            };
            // Valid 256-byte MSI-X table inside separate MMIO BAR.
            let win = msix_separate_bar_window(mmio_bar, 0x2000, 16 * 16)
                .expect("valid separate MSI-X BAR window");
            assert_eq!(win.page.as_u64(), 0xFE00_2000);
            assert_eq!(win.in_page, 0);
            assert_eq!(win.map_len, 4096);

            // Table extending past BAR size must be rejected.
            assert!(msix_separate_bar_window(mmio_bar, 0x3F80, 256).is_none());
            // Sub-page BAR window too small for table must be rejected.
            let tiny_bar = PciBarInfo {
                phys_base: 0xFE00_0000,
                size: 128,
                is_64bit: false,
            };
            assert!(msix_separate_bar_window(tiny_bar, 0, 256).is_none());
            // Overflowing table_bytes must be rejected.
            assert!(msix_separate_bar_window(mmio_bar, 0, usize::MAX).is_none());
            // Zero-sized table must be rejected.
            assert!(msix_separate_bar_window(mmio_bar, 0, 0).is_none());
            // BAR overlapping usable RAM must be rejected fail-closed.
            let ram_bar = PciBarInfo {
                phys_base: 0x1000_0000,
                size: 0x4000,
                is_64bit: true,
            };
            assert!(msix_separate_bar_window(ram_bar, 0, 256).is_none());
        });
    }
}
