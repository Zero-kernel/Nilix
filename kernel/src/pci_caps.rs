//! VirtIO PCI capability list validation and alignment helpers (`#538`).
//!
//! Pure `core` logic shared between `kernel/src/pci_hw.rs` and the standalone
//! hosted test suite (`pci-caps`).

pub const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
pub const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
pub const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
pub const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct VirtioCapLoc {
    pub bar: u8,
    pub offset: u32,
    pub length: u32,
    pub extra: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct VirtioPciCaps {
    pub common: VirtioCapLoc,
    pub notify: VirtioCapLoc,
    pub _isr: Option<VirtioCapLoc>,
    pub device: Option<VirtioCapLoc>,
}

/// Verify that a VirtIO PCI capability BAR offset satisfies register alignment.
#[inline]
pub const fn virtio_cap_offset_aligned(offset: u32, alignment: u32) -> bool {
    alignment != 0 && (offset % alignment) == 0
}

/// Walk a PCI device's conventional 256-byte capability list and validate
/// every VirtIO vendor capability extent (`cap_ptr >= 0x40`, minimum length,
/// and `cap_ptr + cap_len <= 256`) before reading its body fields.
pub fn scan_virtio_pci_caps_with<R: FnMut(u8) -> u32>(mut read32: R) -> Option<VirtioPciCaps> {
    let status = (read32(0x04) >> 16) as u16;
    if (status & 0x0010) == 0 {
        return None;
    }
    let mut cap_ptr = (read32(0x34) & 0xFC) as u8;
    let mut common = None;
    let mut notify = None;
    let mut isr = None;
    let mut device = None;
    let mut guard = 0usize;
    while cap_ptr != 0 && guard < 48 {
        guard += 1;
        let dw0 = read32(cap_ptr);
        let cap_id = (dw0 & 0xFF) as u8;
        let next = ((dw0 >> 8) & 0xFC) as u8;
        let cfg_type = ((dw0 >> 24) & 0xFF) as u8;
        if cap_id == 0x09
            && matches!(
                cfg_type,
                VIRTIO_PCI_CAP_COMMON_CFG
                    | VIRTIO_PCI_CAP_NOTIFY_CFG
                    | VIRTIO_PCI_CAP_ISR_CFG
                    | VIRTIO_PCI_CAP_DEVICE_CFG
            )
        {
            // Check the conventional config-space extent before using u8 offsets.
            let cap_len = ((dw0 >> 16) & 0xff) as u16;
            let required = if cfg_type == VIRTIO_PCI_CAP_NOTIFY_CFG {
                20
            } else {
                16
            };
            if cap_ptr < 0x40 || cap_len < required || u16::from(cap_ptr) + cap_len > 256 {
                return None;
            }
            let dw1 = read32(cap_ptr + 4);
            let bar = (dw1 & 0xFF) as u8;
            let offset = read32(cap_ptr + 8);
            let length = read32(cap_ptr + 12);
            let extra = if cfg_type == VIRTIO_PCI_CAP_NOTIFY_CFG {
                read32(cap_ptr + 16)
            } else {
                0
            };
            let loc = VirtioCapLoc {
                bar,
                offset,
                length,
                extra,
            };
            match cfg_type {
                VIRTIO_PCI_CAP_COMMON_CFG => common = Some(loc),
                VIRTIO_PCI_CAP_NOTIFY_CFG => notify = Some(loc),
                VIRTIO_PCI_CAP_ISR_CFG => isr = Some(loc),
                VIRTIO_PCI_CAP_DEVICE_CFG => device = Some(loc),
                _ => {}
            }
        }
        cap_ptr = next;
    }
    Some(VirtioPciCaps {
        common: common?,
        notify: notify?,
        _isr: isr,
        device,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_cap(
        cfg: &mut [u32; 64],
        ptr: u8,
        next: u8,
        cap_len: u8,
        cfg_type: u8,
        bar: u8,
        offset: u32,
        length: u32,
        extra: Option<u32>,
    ) {
        let idx = (ptr as usize) / 4;
        cfg[idx] =
            0x09u32 | ((next as u32) << 8) | ((cap_len as u32) << 16) | ((cfg_type as u32) << 24);
        if idx + 1 < 64 {
            cfg[idx + 1] = bar as u32;
        }
        if idx + 2 < 64 {
            cfg[idx + 2] = offset;
        }
        if idx + 3 < 64 {
            cfg[idx + 3] = length;
        }
        if let Some(ex) = extra {
            if idx + 4 < 64 {
                cfg[idx + 4] = ex;
            }
        }
    }

    fn base_cfg(first_cap: u8) -> [u32; 64] {
        let mut cfg = [0u32; 64];
        cfg[1] = 0x0010u32 << 16; // PCI_STATUS_CAP_LIST
        cfg[0x34 / 4] = first_cap as u32;
        cfg
    }

    #[test]
    fn virtio_pci_caps_accepts_valid_and_rejects_out_of_bounds_or_short_caps() {
        let mut cfg = base_cfg(0x40);
        put_cap(
            &mut cfg,
            0x40,
            0x60,
            16,
            VIRTIO_PCI_CAP_COMMON_CFG,
            4,
            0x0000,
            0x1000,
            None,
        );
        put_cap(
            &mut cfg,
            0x60,
            0x80,
            20,
            VIRTIO_PCI_CAP_NOTIFY_CFG,
            4,
            0x1000,
            0x1000,
            Some(4),
        );
        put_cap(
            &mut cfg,
            0x80,
            0,
            16,
            VIRTIO_PCI_CAP_DEVICE_CFG,
            4,
            0x2000,
            0x0100,
            None,
        );

        let caps = scan_virtio_pci_caps_with(|off| cfg[(off as usize) / 4])
            .expect("valid virtio caps must parse");
        assert_eq!(caps.common.bar, 4);
        assert_eq!(caps.common.offset, 0x0000);
        assert_eq!(caps.notify.offset, 0x1000);
        assert_eq!(caps.notify.extra, 4);
        assert_eq!(caps.device.unwrap().offset, 0x2000);

        // cap_ptr < 0x40 (pointing into standard PCI header) must be rejected.
        let mut low_ptr = base_cfg(0x20);
        put_cap(
            &mut low_ptr,
            0x20,
            0x60,
            16,
            VIRTIO_PCI_CAP_COMMON_CFG,
            4,
            0,
            0x1000,
            None,
        );
        assert_eq!(
            scan_virtio_pci_caps_with(|off| low_ptr[(off as usize) / 4]),
            None
        );

        // cap_len == 15 for COMMON_CFG (< 16) must be rejected.
        let mut short_common = cfg;
        put_cap(
            &mut short_common,
            0x40,
            0x60,
            15,
            VIRTIO_PCI_CAP_COMMON_CFG,
            4,
            0,
            0x1000,
            None,
        );
        assert_eq!(
            scan_virtio_pci_caps_with(|off| short_common[(off as usize) / 4]),
            None
        );

        // cap_len == 19 for NOTIFY_CFG (< 20) must be rejected.
        let mut short_notify = cfg;
        put_cap(
            &mut short_notify,
            0x60,
            0x80,
            19,
            VIRTIO_PCI_CAP_NOTIFY_CFG,
            4,
            0x1000,
            0x1000,
            Some(4),
        );
        assert_eq!(
            scan_virtio_pci_caps_with(|off| short_notify[(off as usize) / 4]),
            None
        );

        // cap_ptr = 0xF4, cap_len = 16 -> 0xF4 + 16 = 260 > 256 must be rejected.
        let mut past_256 = cfg;
        put_cap(
            &mut past_256,
            0x60,
            0xF4,
            20,
            VIRTIO_PCI_CAP_NOTIFY_CFG,
            4,
            0x1000,
            0x1000,
            Some(4),
        );
        put_cap(
            &mut past_256,
            0xF4,
            0,
            16,
            VIRTIO_PCI_CAP_DEVICE_CFG,
            4,
            0x2000,
            0x100,
            None,
        );
        assert_eq!(
            scan_virtio_pci_caps_with(|off| past_256[(off as usize) / 4]),
            None
        );
    }

    #[test]
    fn virtio_cap_offset_alignment_rejects_misaligned_and_zero_alignment() {
        assert!(virtio_cap_offset_aligned(0x1000, 4));
        assert!(virtio_cap_offset_aligned(0x1004, 4));
        assert!(!virtio_cap_offset_aligned(0x1002, 4));
        assert!(!virtio_cap_offset_aligned(0x1001, 2));
        assert!(!virtio_cap_offset_aligned(0x1000, 0));
    }
}
