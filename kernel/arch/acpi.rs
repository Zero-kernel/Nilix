//! ACPI FADT (Fixed ACPI Description Table) Power Management & Reset.
//!
//! Parses the ACPI `FACP` (FADT) table and referenced `DSDT` `\_S5` sleep-type
//! package during boot, caching `AcpiPowerInfo` in a lock-free `spin::Once` so
//! `try_acpi_poweroff()` and `try_acpi_reset()` perform zero heap allocations
//! and zero page-table mutations on the shutdown/reboot path.

use alloc::vec::Vec;
use spin::Once;

/// ACPI Generic Address Structure (GAS) address space IDs (ACPI Spec §5.2.3.2).
pub const GAS_SPACE_SYSTEM_MEMORY: u8 = 0;
pub const GAS_SPACE_SYSTEM_IO: u8 = 1;
pub const GAS_SPACE_PCI_CONFIG: u8 = 2;

/// FADT Flags bit 10 (`RESET_REG_SUP`): indicates `RESET_REG` and `RESET_VALUE` are valid.
pub const FADT_FLAG_RESET_REG_SUP: u32 = 1 << 10;

/// PM1x_CNT register bit 0 (`SCI_EN`): ACPI mode active.
const PM1_CNT_SCI_EN: u16 = 1 << 0;
/// PM1x_CNT register bit 2 (`GBL_RLS`): write-1-to-clear global release bit (must be written 0 on RMW).
const PM1_CNT_GBL_RLS: u16 = 1 << 2;
/// PM1x_CNT register bits 12:10 (`SLP_TYPx`).
const PM1_CNT_SLP_TYP_MASK: u16 = 0x7 << 10;
/// PM1x_CNT register bit 13 (`SLP_EN`): enter sleep state specified by `SLP_TYPx` (bits 12:10).
const PM1_CNT_SLP_EN: u16 = 1 << 13;

/// Maximum transient DSDT AML table size accepted for `\_S5` scanning (512 KiB).
const MAX_DSDT_BYTES: usize = 512 * 1024;

/// ACPI Generic Address Structure (12 bytes in FADT v2+).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenericAddress {
    pub space_id: u8,
    pub bit_width: u8,
    pub bit_offset: u8,
    pub access_size: u8,
    pub address: u64,
}

impl GenericAddress {
    /// Parse a 12-byte GAS entry from `bytes[offset..offset+12]`.
    pub fn parse(bytes: &[u8], offset: usize) -> Option<Self> {
        let slice = bytes.get(offset..offset.checked_add(12)?)?;
        Some(Self {
            space_id: slice[0],
            bit_width: slice[1],
            bit_offset: slice[2],
            access_size: slice[3],
            address: u64::from_le_bytes(slice[4..12].try_into().ok()?),
        })
    }

    /// Construct a System I/O Generic Address for legacy 32-bit FADT I/O port fields.
    pub const fn system_io(port: u32, bit_width: u8) -> Self {
        Self {
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width,
            bit_offset: 0,
            access_size: 0,
            address: port as u64,
        }
    }
}

/// Parsed ACPI FADT fields prior to DSDT `\_S5` resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedFadt {
    pub revision: u8,
    pub dsdt_phys: u64,
    pub smi_cmd: u32,
    pub acpi_enable: u8,
    pub pm1a_evt: Option<GenericAddress>,
    pub pm1a_cnt: Option<GenericAddress>,
    pub pm1b_cnt: Option<GenericAddress>,
    pub reset_reg: Option<GenericAddress>,
    pub reset_value: u8,
    pub flags: u32,
}

/// Cached ACPI power-management configuration resolved during early boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcpiPowerInfo {
    pub fadt_revision: u8,
    pub smi_cmd: u32,
    pub acpi_enable: u8,
    pub pm1a_evt: Option<GenericAddress>,
    pub pm1a_cnt: Option<GenericAddress>,
    pub pm1b_cnt: Option<GenericAddress>,
    pub slp_typa: Option<u8>,
    pub slp_typb: Option<u8>,
    pub reset_reg: Option<GenericAddress>,
    pub reset_value: u8,
}

static ACPI_POWER_INFO: Once<AcpiPowerInfo> = Once::new();

#[inline]
fn read_le_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

#[inline]
fn read_le_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

/// Parse an ACPI FADT (`FACP`) table byte slice.
///
/// Supports ACPI 1.0 (minimum 116 bytes) through ACPI 6.x (276+ bytes),
/// preferring 64-bit `X_DSDT` / `X_PM1a_CNT_BLK` / `X_PM1b_CNT_BLK` GAS entries
/// when present and non-zero.
pub fn parse_fadt(bytes: &[u8]) -> Option<ParsedFadt> {
    if bytes.len() < 116 || &bytes[0..4] != b"FACP" {
        return None;
    }
    let declared_len = read_le_u32(bytes, 4)? as usize;
    if declared_len < 116 || declared_len > bytes.len() {
        return None;
    }
    let fadt = &bytes[..declared_len];
    if fadt.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)) != 0 {
        return None;
    }
    let revision = fadt[8];

    let dsdt32 = read_le_u32(fadt, 40)? as u64;
    let smi_cmd = read_le_u32(fadt, 48)?;
    let acpi_enable = fadt[52];
    let pm1a_evt32 = read_le_u32(fadt, 56)?;
    let pm1a_cnt32 = read_le_u32(fadt, 64)?;
    let pm1b_cnt32 = read_le_u32(fadt, 68)?;
    let flags = read_le_u32(fadt, 112)?;

    let x_dsdt = if fadt.len() >= 148 {
        read_le_u64(fadt, 140).unwrap_or(0)
    } else {
        0
    };
    let dsdt_phys = if x_dsdt != 0 { x_dsdt } else { dsdt32 };

    let reset_reg = if (flags & FADT_FLAG_RESET_REG_SUP) != 0 && fadt.len() >= 129 {
        GenericAddress::parse(fadt, 116).filter(|g| g.address != 0)
    } else {
        None
    };
    let reset_value = if reset_reg.is_some() && fadt.len() >= 129 {
        fadt[128]
    } else {
        0
    };

    let is_usable_io_gas = |g: &GenericAddress| {
        g.space_id == GAS_SPACE_SYSTEM_IO && g.address != 0 && g.address <= u16::MAX as u64
    };

    let pm1a_evt = if pm1a_evt32 != 0 && pm1a_evt32 <= u16::MAX as u32 {
        Some(GenericAddress::system_io(pm1a_evt32, 16))
    } else {
        None
    };

    let x_pm1a = if fadt.len() >= 184 {
        GenericAddress::parse(fadt, 172).filter(is_usable_io_gas)
    } else {
        None
    };
    let pm1a_cnt = x_pm1a.or_else(|| {
        if pm1a_cnt32 != 0 && pm1a_cnt32 <= u16::MAX as u32 {
            Some(GenericAddress::system_io(pm1a_cnt32, 16))
        } else {
            None
        }
    });

    let x_pm1b = if fadt.len() >= 196 {
        GenericAddress::parse(fadt, 184).filter(is_usable_io_gas)
    } else {
        None
    };
    let pm1b_cnt = x_pm1b.or_else(|| {
        if pm1b_cnt32 != 0 && pm1b_cnt32 <= u16::MAX as u32 {
            Some(GenericAddress::system_io(pm1b_cnt32, 16))
        } else {
            None
        }
    });

    Some(ParsedFadt {
        revision,
        dsdt_phys,
        smi_cmd,
        acpi_enable,
        pm1a_evt,
        pm1a_cnt,
        pm1b_cnt,
        reset_reg,
        reset_value,
        flags,
    })
}

/// Decode an AML sleep-type integer literal (`0..=7`) from `slice`.
///
/// Validates full operand length for `BytePrefix`/`WordPrefix`/`DWordPrefix`/`QWordPrefix`
/// and rejects any decoded value exceeding the 3-bit `SLP_TYPx` range (`0..=7`).
fn parse_aml_integer(slice: &[u8]) -> Option<(u8, usize)> {
    let op = *slice.first()?;
    let (val, width): (u64, usize) = match op {
        0x00 => (0, 1), // ZeroOp
        0x01 => (1, 1), // OneOp
        0x0A => (*slice.get(1)? as u64, 2),
        0x0B => {
            let bytes = slice.get(1..3)?;
            (u16::from_le_bytes([bytes[0], bytes[1]]) as u64, 3)
        }
        0x0C => {
            let bytes = slice.get(1..5)?;
            (
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64,
                5,
            )
        }
        0x0E => {
            let bytes = slice.get(1..9)?;
            (u64::from_le_bytes(bytes.try_into().ok()?), 9)
        }
        _ => return None,
    };
    if val > 7 {
        return None;
    }
    Some((val as u8, width))
}

/// Decode AML `PkgLength` per ACPI Spec §20.2.4, returning `(pkg_len, encoded_width)`.
///
/// Rejects truncated encodings and non-zero reserved bits 5:4 when `extra > 0`.
fn parse_aml_pkg_length(slice: &[u8]) -> Option<(usize, usize)> {
    let first = *slice.first()?;
    let extra = (first >> 6) as usize;
    if extra == 0 {
        return Some(((first & 0x3F) as usize, 1));
    }
    if (first & 0x30) != 0 {
        return None;
    }
    let width = 1 + extra;
    if slice.len() < width {
        return None;
    }
    let mut len = (first & 0x0F) as usize;
    for k in 0..extra {
        len |= (slice[1 + k] as usize) << (4 + k * 8);
    }
    Some((len, width))
}

/// Locate and parse the `\_S5` (`NameOp [RootChar] "_S5_" PackageOp ...`) sleep-type
/// tuple `(SLP_TYPa, SLP_TYPb)` from a raw DSDT AML table.
pub fn parse_dsdt_s5(dsdt: &[u8]) -> Option<(u8, u8)> {
    if dsdt.len() < 36 || &dsdt[0..4] != b"DSDT" {
        return None;
    }
    let declared_len = read_le_u32(dsdt, 4)? as usize;
    if declared_len < 36 || declared_len > dsdt.len() {
        return None;
    }
    let aml = &dsdt[36..declared_len];
    if aml.len() < 8 {
        return None;
    }

    for i in 0..aml.len().saturating_sub(6) {
        if &aml[i..i + 4] != b"_S5_" {
            continue;
        }
        // Require preceding NameOp (0x08), either directly (`0x08 "_S5_"`) or
        // with a leading RootChar (`0x08 '\\' "_S5_"`).
        let has_name_op =
            (i >= 1 && aml[i - 1] == 0x08) || (i >= 2 && aml[i - 1] == b'\\' && aml[i - 2] == 0x08);
        if !has_name_op {
            continue;
        }
        // PackageOp (0x12) immediately follows "_S5_".
        let pkg_pos = i + 4;
        if aml.get(pkg_pos).copied() != Some(0x12) {
            continue;
        }
        let Some(pkg_slice) = aml.get(pkg_pos + 1..) else {
            continue;
        };
        let Some((pkg_len, pkg_len_width)) = parse_aml_pkg_length(pkg_slice) else {
            continue;
        };
        // Package body must contain at least PkgLength + NumElements + 1 element byte,
        // and must stay wholly within the DSDT AML payload.
        if pkg_len < pkg_len_width.saturating_add(2) {
            continue;
        }
        let Some(pkg_end) = (pkg_pos + 1).checked_add(pkg_len) else {
            continue;
        };
        if pkg_end > aml.len() {
            continue;
        }
        let num_elems_pos = pkg_pos + 1 + pkg_len_width;
        let num_elems = aml[num_elems_pos];
        if num_elems < 1 {
            continue;
        }
        let elem0_pos = num_elems_pos + 1;
        let pkg_body = &aml[elem0_pos..pkg_end];
        let Some((slp_typa, len0)) = parse_aml_integer(pkg_body) else {
            continue;
        };
        let slp_typb = if num_elems >= 2 {
            pkg_body
                .get(len0..)
                .and_then(parse_aml_integer)
                .map(|(v, _)| v)
                .unwrap_or(slp_typa)
        } else {
            slp_typa
        };
        return Some((slp_typa, slp_typb));
    }
    None
}

/// Discover and cache ACPI FADT + DSDT `\_S5` power information during early boot.
pub fn init() -> Option<AcpiPowerInfo> {
    let fadt_bytes = crate::smp::find_acpi_table(b"FACP")?;
    let parsed = parse_fadt(fadt_bytes)?;

    let s5 = if parsed.dsdt_phys != 0 {
        crate::smp::read_sdt_header(parsed.dsdt_phys).and_then(|hdr| {
            let total_len = hdr.length as usize;
            if &hdr.signature != b"DSDT" || !(36..=MAX_DSDT_BYTES).contains(&total_len) {
                return None;
            }
            // Copy DSDT into a transient heap buffer via `mm::copy_firmware_bytes`
            // so large DSDTs on >= 2 GiB UEFI guests never exhaust the permanent
            // 64 KiB `mm::firmware::ARENA`.
            let mut dsdt_buf = Vec::new();
            dsdt_buf.try_reserve_exact(total_len).ok()?;
            dsdt_buf.resize(total_len, 0);
            if !mm::copy_firmware_bytes(parsed.dsdt_phys, &mut dsdt_buf) {
                return None;
            }
            if !crate::smp::validate_checksum(&dsdt_buf) {
                return None;
            }
            if let Some((s3_a, s3_b)) = crate::power::parse_dsdt_s3_sleep_types(&dsdt_buf) {
                crate::power::set_s3_sleep_types(s3_a, s3_b);
            }
            parse_dsdt_s5(&dsdt_buf)
        })
    } else {
        None
    };

    let info = AcpiPowerInfo {
        fadt_revision: parsed.revision,
        smi_cmd: parsed.smi_cmd,
        acpi_enable: parsed.acpi_enable,
        pm1a_evt: parsed.pm1a_evt,
        pm1a_cnt: parsed.pm1a_cnt,
        pm1b_cnt: parsed.pm1b_cnt,
        slp_typa: s5.map(|(a, _)| a),
        slp_typb: s5.map(|(_, b)| b),
        reset_reg: parsed.reset_reg,
        reset_value: parsed.reset_value,
    };

    let stored = *ACPI_POWER_INFO.call_once(|| info);
    // Enable ACPI Power Button event latch (PM1a_EN bit 8 = PWRBTN_EN) when PM1a_EVT is available.
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    if let Some(evt) = stored.pm1a_evt {
        if evt.space_id == GAS_SPACE_SYSTEM_IO
            && evt.address != 0
            && evt.address <= (u16::MAX as u64) - 2
        {
            use x86_64::instructions::port::Port;
            unsafe {
                // Clear any stale PWRBTN_STS and enable PWRBTN_EN in PM1a_EN (evt + 2).
                Port::<u16>::new(evt.address as u16).write(1 << 8);
                let mut en = Port::<u16>::new((evt.address as u16).wrapping_add(2));
                let cur = en.read();
                en.write(cur | (1 << 8));
            }
        }
    }
    klog_always!(
        "[ACPI] FADT rev={} PM1a_CNT={:?} S5=({:?},{:?}) RESET_REG={:?} val={:#x}",
        stored.fadt_revision,
        stored.pm1a_cnt.map(|g| (g.space_id, g.address)),
        stored.slp_typa,
        stored.slp_typb,
        stored.reset_reg.map(|g| (g.space_id, g.address)),
        stored.reset_value,
    );
    Some(stored)
}

/// Return cached ACPI FADT power-management info (if parsed at boot).
#[inline]
pub fn power_info() -> Option<AcpiPowerInfo> {
    ACPI_POWER_INFO.get().copied()
}

/// Non-blocking poll of ACPI `PM1a_STS.PWRBTN_STS` (bit 8).
///
/// Returns `true` (and writes 1-to-clear `PWRBTN_STS`) when the user presses
/// the hardware / QEMU ACPI power button (`system_powerdown`).
pub fn poll_acpi_power_button() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        use x86_64::instructions::port::Port;
        let Some(info) = ACPI_POWER_INFO.get() else {
            return false;
        };
        let Some(evt) = info.pm1a_evt else {
            return false;
        };
        if evt.space_id != GAS_SPACE_SYSTEM_IO || evt.address == 0 || evt.address > u16::MAX as u64
        {
            return false;
        }
        unsafe {
            let mut sts = Port::<u16>::new(evt.address as u16);
            let val = sts.read();
            if (val & (1 << 8)) != 0 {
                sts.write(1 << 8);
                return true;
            }
        }
    }
    false
}

/// Attempt hardware poweroff via ACPI FADT `PM1a_CNT_BLK` / `PM1b_CNT_BLK` and `\_S5`.
///
/// Allocation-free and safe to call from shutdown context after VFS sync.
/// Returns only if ACPI S5 did not immediately power off the machine.
#[cfg(target_arch = "x86_64")]
pub fn try_acpi_poweroff() {
    use x86_64::instructions::port::{Port, PortWriteOnly};

    #[cfg(target_os = "none")]
    x86_64::instructions::interrupts::disable();

    let Some(info) = ACPI_POWER_INFO.get() else {
        return;
    };
    let Some(pm1a) = info.pm1a_cnt else {
        return;
    };
    if pm1a.space_id != GAS_SPACE_SYSTEM_IO || pm1a.address == 0 || pm1a.address > u16::MAX as u64 {
        return;
    }
    let Some(slp_typa) = info.slp_typa else {
        return;
    };

    let pm1a_port = pm1a.address as u16;
    unsafe {
        let mut pm1a_io = Port::<u16>::new(pm1a_port);
        // Enable ACPI mode via SMI_CMD if SCI_EN is currently clear.
        if (pm1a_io.read() & PM1_CNT_SCI_EN) == 0
            && info.smi_cmd != 0
            && info.smi_cmd <= u16::MAX as u32
            && info.acpi_enable != 0
        {
            let mut smi = PortWriteOnly::<u8>::new(info.smi_cmd as u16);
            smi.write(info.acpi_enable);
            for _ in 0..100_000 {
                if (pm1a_io.read() & PM1_CNT_SCI_EN) != 0 {
                    break;
                }
                core::hint::spin_loop();
            }
        }

        // ACPI Spec §4.8.3.2.1 & §16.1.6: read-modify-write PM1x_CNT preserving
        // SCI_EN and reserved control bits while clearing SLP_TYPx and GBL_RLS.
        let cur_a = pm1a_io.read();
        let val_a = (cur_a & !(PM1_CNT_SLP_TYP_MASK | PM1_CNT_GBL_RLS))
            | (((slp_typa & 0x07) as u16) << 10)
            | PM1_CNT_SLP_EN;
        pm1a_io.write(val_a);

        if let Some(pm1b) = info.pm1b_cnt {
            if pm1b.space_id == GAS_SPACE_SYSTEM_IO
                && pm1b.address != 0
                && pm1b.address <= u16::MAX as u64
            {
                let slp_typb = info.slp_typb.unwrap_or(slp_typa);
                let mut pm1b_io = Port::<u16>::new(pm1b.address as u16);
                let cur_b = pm1b_io.read();
                let val_b = (cur_b & !(PM1_CNT_SLP_TYP_MASK | PM1_CNT_GBL_RLS))
                    | (((slp_typb & 0x07) as u16) << 10)
                    | PM1_CNT_SLP_EN;
                pm1b_io.write(val_b);
            }
        }
    }

    // Brief spin to let ACPI hardware cut power before caller falls back.
    for _ in 0..100_000 {
        core::hint::spin_loop();
    }
}

/// Attempt hardware reset via ACPI FADT `RESET_REG` / `RESET_VALUE` (or PCI `0xCF9`).
///
/// Allocation-free and safe to call from reboot context after VFS sync.
/// Returns only if reset did not immediately take effect.
#[cfg(target_arch = "x86_64")]
pub fn try_acpi_reset() {
    use x86_64::instructions::port::PortWriteOnly;

    #[cfg(target_os = "none")]
    x86_64::instructions::interrupts::disable();

    if let Some(info) = ACPI_POWER_INFO.get() {
        if let Some(reset_reg) = info.reset_reg {
            if reset_reg.space_id == GAS_SPACE_SYSTEM_IO
                && reset_reg.address != 0
                && reset_reg.address <= u16::MAX as u64
            {
                unsafe {
                    let mut port = PortWriteOnly::<u8>::new(reset_reg.address as u16);
                    port.write(info.reset_value);
                }
                for _ in 0..100_000 {
                    core::hint::spin_loop();
                }
            }
        }
    }

    // Secondary standard chipset reset: PCI Reset Control Register (0xCF9: SYS_RST | RST_CPU).
    unsafe {
        let mut cf9 = PortWriteOnly::<u8>::new(0xCF9);
        cf9.write(0x02);
        cf9.write(0x06);
    }
    for _ in 0..100_000 {
        core::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_fadt_v2_and_reset_reg() {
        let mut buf = [0u8; 244];
        buf[0..4].copy_from_slice(b"FACP");
        buf[4..8].copy_from_slice(&(244u32).to_le_bytes());
        buf[8] = 4; // revision 4
        buf[40..44].copy_from_slice(&0x1000_0000u32.to_le_bytes()); // DSDT
        buf[48..52].copy_from_slice(&0xB2u32.to_le_bytes()); // SMI_CMD
        buf[52] = 0xF1; // ACPI_ENABLE
        buf[64..68].copy_from_slice(&0x604u32.to_le_bytes()); // PM1a_CNT_BLK
        buf[112..116].copy_from_slice(&FADT_FLAG_RESET_REG_SUP.to_le_bytes());
        // RESET_REG GAS at offset 116: System I/O 0xCF9
        buf[116] = GAS_SPACE_SYSTEM_IO;
        buf[117] = 8;
        buf[120..128].copy_from_slice(&0xCF9u64.to_le_bytes());
        buf[128] = 0x06; // RESET_VALUE
                         // X_DSDT at offset 140
        buf[140..148].copy_from_slice(&0x2_0000_1000u64.to_le_bytes());
        // X_PM1a_CNT_BLK at offset 172: MMIO GAS should fall back to legacy I/O PM1a_CNT_BLK
        buf[172] = GAS_SPACE_SYSTEM_MEMORY;
        buf[173] = 16;
        buf[176..184].copy_from_slice(&0xFED0_1000u64.to_le_bytes());
        // Fix ACPI byte checksum at offset 9.
        let sum = buf.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        buf[9] = 0u8.wrapping_sub(sum);

        let parsed = parse_fadt(&buf).expect("valid FADT");
        assert_eq!(parsed.revision, 4);
        assert_eq!(parsed.dsdt_phys, 0x2_0000_1000);
        assert_eq!(parsed.smi_cmd, 0xB2);
        assert_eq!(parsed.acpi_enable, 0xF1);
        assert_eq!(parsed.pm1a_cnt.unwrap().space_id, GAS_SPACE_SYSTEM_IO);
        assert_eq!(parsed.pm1a_cnt.unwrap().address, 0x604);
        assert_eq!(parsed.reset_reg.unwrap().address, 0xCF9);
        assert_eq!(parsed.reset_value, 0x06);

        // Corrupt checksum must fail closed.
        buf[9] = buf[9].wrapping_add(1);
        assert!(parse_fadt(&buf).is_none());
    }

    #[test]
    fn parse_dsdt_s5_byte_and_zero_encodings() {
        // DSDT with an earlier false-positive "_S5_" decoy followed by the real
        // Name(\_S5_, Package(4) { 0x05, 0x00, 0x00, 0x00 })
        let mut dsdt = [0u8; 72];
        dsdt[0..4].copy_from_slice(b"DSDT");
        dsdt[4..8].copy_from_slice(&(72u32).to_le_bytes());
        // AML payload at offset 36
        let aml: &[u8] = &[
            // Decoy with invalid operand (0x0A 0xFF > 7) must NOT abort scan
            0x08, b'_', b'S', b'5', b'_', 0x12, 0x05, 0x01, 0x0A, 0xFF,
            // Real \_S5_ package
            0x08, b'\\', b'_', b'S', b'5', b'_', // Name(\_S5_,
            0x12, 0x08, 0x04, // Package(4), PkgLength = 8
            0x0A, 0x05, // BytePrefix 5 (SLP_TYPa)
            0x00, // ZeroOp (SLP_TYPb)
            0x00, 0x00,
        ];
        dsdt[36..36 + aml.len()].copy_from_slice(aml);
        assert_eq!(parse_dsdt_s5(&dsdt), Some((5, 0)));
    }
}
