//! Intel `e1000` / `82540EM` Gigabit Ethernet PCI NIC driver.
//!
//! Implements [`NetDevice`] with IOMMU-backed DMA descriptor rings
//! (`mm::dma::alloc_dma_buffer`), EEPROM/RAL0 MAC discovery, bounded
//! hardware reset/quiescence (`rollback_unpublished`), and strict
//! `rx_owned_rx_buffers()` / `rx_recycle_pending()` accounting.

use alloc::collections::VecDeque;
use alloc::string::String;
use core::ptr::{addr_of, read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use mm::dma::{alloc_dma_buffer_for_domain, DmaBuffer, DmaDirection, DomainId};

use crate::buffer::{BufPool, NetBuf};
use crate::device::{
    DeviceCaps, LinkStatus, MacAddress, NetDevice, OperatingMode, RxError, TxError,
};
use crate::NetError;

// ============================================================================
// Intel e1000 PCI IDs & MMIO Register Offsets
// ============================================================================

/// Intel PCI Vendor ID.
pub const INTEL_PCI_VENDOR: u16 = 0x8086;

/// Supported Intel e1000 / e1000e PCI Device IDs.
pub const E1000_DEVICE_IDS: &[u16] = &[
    0x100E, // 82540EM Gigabit Ethernet Controller (QEMU default `-device e1000`)
    0x100F, // 82545EM Gigabit Ethernet Controller (Copper)
    0x1004, // 82543GC Gigabit Ethernet Controller
    0x10D3, // 82574L Gigabit Network Connection (QEMU `-device e1000e`)
    0x10EA, // 82577LM Gigabit Network Connection
];

/// Minimum required BAR0 MMIO aperture size (128 KiB).
pub const E1000_MIN_MMIO_LEN: usize = 0x20000;

/// Register offsets within BAR0 MMIO space.
const REG_CTRL: usize = 0x0000; // Device Control
const REG_STATUS: usize = 0x0008; // Device Status
const REG_EECD: usize = 0x0010; // EEPROM/Flash Control
const REG_EERD: usize = 0x0014; // EEPROM Read
const REG_ICR: usize = 0x00C0; // Interrupt Cause Read
const REG_IMS: usize = 0x00D0; // Interrupt Mask Set/Read
const REG_IMC: usize = 0x00D8; // Interrupt Mask Clear
const REG_RCTL: usize = 0x0100; // Receive Control
const REG_TCTL: usize = 0x0400; // Transmit Control
const REG_TIPG: usize = 0x0410; // Transmit Inter-Packet Gap
const REG_RDBAL: usize = 0x2800; // RX Descriptor Base Low
const REG_RDBAH: usize = 0x2804; // RX Descriptor Base High
const REG_RDLEN: usize = 0x2808; // RX Descriptor Length (bytes, multiple of 128)
const REG_RDH: usize = 0x2810; // RX Descriptor Head
const REG_RDT: usize = 0x2818; // RX Descriptor Tail
const REG_TDBAL: usize = 0x3800; // TX Descriptor Base Low
const REG_TDBAH: usize = 0x3804; // TX Descriptor Base High
const REG_TDLEN: usize = 0x3808; // TX Descriptor Length (bytes, multiple of 128)
const REG_TDH: usize = 0x3810; // TX Descriptor Head
const REG_TDT: usize = 0x3818; // TX Descriptor Tail
const REG_MTA_BASE: usize = 0x5200; // Multicast Table Array (128 u32 entries; 32 on PCH 82577LM)
const E1000_MTA_DWORDS: usize = 128;
const E1000_PCH_MTA_DWORDS: usize = 32;
const REG_RAL0: usize = 0x5400; // Receive Address Low 0
const REG_RAH0: usize = 0x5404; // Receive Address High 0

// CTRL register bits
const CTRL_FD: u32 = 1 << 0; // Full Duplex
const CTRL_ASDE: u32 = 1 << 5; // Auto-Speed Detection Enable
const CTRL_SLU: u32 = 1 << 6; // Set Link Up
const CTRL_ILOS: u32 = 1 << 7; // Invert Loss-of-Signal
const CTRL_RST: u32 = 1 << 26; // Device Reset
const CTRL_VME: u32 = 1 << 30; // VLAN Mode Enable
const CTRL_PHY_RST: u32 = 1 << 31; // PHY Reset

// STATUS register bits
const STATUS_FD: u32 = 1 << 0;
const STATUS_LU: u32 = 1 << 1;
const STATUS_SPEED_MASK: u32 = 0x3 << 6;
const STATUS_SPEED_10: u32 = 0x0 << 6;
const STATUS_SPEED_100: u32 = 0x1 << 6;
const STATUS_SPEED_1000: u32 = 0x2 << 6;

// EECD / EERD bits
const EECD_AUTO_RD: u32 = 1 << 9; // EEPROM Auto-Read Done
const EERD_START: u32 = 1 << 0;
const EERD_DONE_8254X: u32 = 1 << 4;
const EERD_DONE_E1000E: u32 = 1 << 1;

/// Hardware-configured receive buffer size (`RCTL.BSIZE = 0`, `BSEX = 0`).
const E1000_RX_BUF_BYTES: usize = 2048;

// RCTL bits
const RCTL_EN: u32 = 1 << 1; // Receiver Enable
const RCTL_MPE: u32 = 1 << 4; // Multicast Promiscuous Enabled
const RCTL_BAM: u32 = 1 << 15; // Broadcast Accept Mode
const RCTL_BSIZE_2048: u32 = 0x0 << 16; // 2048-byte RX buffers (BSEX=0)
const RCTL_SECRC: u32 = 1 << 26; // Strip Ethernet CRC

// TCTL bits
const TCTL_EN: u32 = 1 << 1; // Transmitter Enable
const TCTL_PSP: u32 = 1 << 3; // Pad Short Packets (to 60 bytes)
const TCTL_CT_SHIFT: u32 = 4; // Collision Threshold (0x10)
const TCTL_COLD_SHIFT: u32 = 12; // Collision Distance (0x40 full-duplex)

// RAH0 valid bit
const RAH_AV: u32 = 1 << 31;

// Descriptor ring sizes (power of two; 64 * 16 = 1024 bytes, multiple of 128)
const TX_RING_SIZE: usize = 64;
const RX_RING_SIZE: usize = 64;
const MAX_RX_READY_QUEUE: usize = 64;

// TX Descriptor command & status bits
const TCMD_EOP: u8 = 1 << 0; // End of Packet
const TCMD_IFCS: u8 = 1 << 1; // Insert FCS/CRC
const TCMD_RS: u8 = 1 << 3; // Report Status
const TSTA_DD: u8 = 1 << 0; // Descriptor Done

// RX Descriptor status & error bits
const RSTA_DD: u8 = 1 << 0; // Descriptor Done
const RSTA_EOP: u8 = 1 << 1; // End of Packet

// Bounded MMIO polling limits
const RESET_MAX_POLLS: usize = 1_000_000;
const EECD_SETTLE_MAX_POLLS: usize = 100_000;
const EERD_MAX_POLLS: usize = 100_000;

/// Legacy e1000 Transmit Descriptor (16 bytes, Intel SDM / PCIe GbE Controller Manual §3.3.3).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct E1000TxDesc {
    pub addr: u64,
    pub length: u16,
    pub cso: u8,
    pub cmd: u8,
    pub status: u8,
    pub css: u8,
    pub special: u16,
}

/// Legacy e1000 Receive Descriptor (16 bytes, §3.2.3).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct E1000RxDesc {
    pub addr: u64,
    pub length: u16,
    pub checksum: u16,
    pub status: u8,
    pub errors: u8,
    pub special: u16,
}

const _: () = assert!(core::mem::size_of::<E1000TxDesc>() == 16);
const _: () = assert!(core::mem::size_of::<E1000RxDesc>() == 16);

/// Number of 32-bit Multicast Table Array registers for `device_id`.
/// Intel 82577LM (PCH LAN, `0x10EA`) implements a 32-dword (1024-bit) MTA;
/// 8254x and 82574L controllers implement a 128-dword (4096-bit) MTA.
#[inline]
pub const fn e1000_mta_dword_count(device_id: u16) -> usize {
    match device_id {
        0x10EA => E1000_PCH_MTA_DWORDS,
        _ => E1000_MTA_DWORDS,
    }
}

/// Compute the Intel 8254x 4096-bit Multicast Table Array `(dword_index, bit_mask)`
/// for `mac` using `RCTL.MO = 00b` (bits `[47:36]` of the destination MAC address).
#[inline]
pub const fn e1000_mta_hash(mac: MacAddress) -> (usize, u32) {
    let hash = (((mac[5] as u16) << 4) | ((mac[4] as u16) >> 4)) as usize;
    let dword_idx = (hash >> 5) & (E1000_MTA_DWORDS - 1);
    let bit_mask = 1u32 << (hash & 0x1f);
    (dword_idx, bit_mask)
}

/// Compute the device-specific Multicast Table Array `(dword_index, bit_mask)`
/// for `mac` using `RCTL.MO = 00b`:
/// - 82577LM (`0x10EA`, 32 dwords): 10-bit hash from bits `[47:38]`.
/// - 8254x / 82574L (128 dwords): 12-bit hash from bits `[47:36]`.
#[inline]
pub const fn e1000_mta_hash_for_device(device_id: u16, mac: MacAddress) -> (usize, u32) {
    if e1000_mta_dword_count(device_id) == E1000_PCH_MTA_DWORDS {
        let hash = (((mac[5] as u16) << 2) | ((mac[4] as u16) >> 6)) as usize;
        let dword_idx = (hash >> 5) & (E1000_PCH_MTA_DWORDS - 1);
        let bit_mask = 1u32 << (hash & 0x1f);
        (dword_idx, bit_mask)
    } else {
        e1000_mta_hash(mac)
    }
}

/// Build the `REG_RCTL` value for active RX (`RCTL_EN | BAM | BSIZE_2048 | SECRC`),
/// optionally enabling `RCTL_MPE` (bit 4) for accept-all multicast reception.
#[inline]
pub const fn e1000_active_rctl(multicast_promisc: bool) -> u32 {
    let base = RCTL_EN | RCTL_BAM | RCTL_BSIZE_2048 | RCTL_SECRC;
    if multicast_promisc {
        base | RCTL_MPE
    } else {
        base
    }
}

/// Compute the hardware MTA register words for `device_id` and `addrs`
/// (ignoring non-multicast MAC addresses).
fn build_mta_table_for_device(device_id: u16, addrs: &[MacAddress]) -> [u32; E1000_MTA_DWORDS] {
    let mut table = [0u32; E1000_MTA_DWORDS];
    for &mac in addrs {
        // Ignore unicast addresses; IEEE 802.3 multicast bit is bit 0 of byte 0.
        if (mac[0] & 1) == 0 {
            continue;
        }
        let (dword_idx, bit_mask) = e1000_mta_hash_for_device(device_id, mac);
        table[dword_idx] |= bit_mask;
    }
    table
}

/// Program the device-sized Multicast Table Array (`REG_MTA_BASE`) in an e1000
/// MMIO register window from `table` without writing past `e1000_mta_dword_count(device_id)`.
///
/// # Safety
/// `mmio_virt` must point to a valid writable register window of at least
/// `E1000_MIN_MMIO_LEN` bytes.
unsafe fn write_mta_words_for_device(
    mmio_virt: u64,
    device_id: u16,
    table: &[u32; E1000_MTA_DWORDS],
) {
    let dwords = e1000_mta_dword_count(device_id);
    for (idx, &word) in table.iter().take(dwords).enumerate() {
        write_volatile(
            (mmio_virt + (REG_MTA_BASE + idx * 4) as u64) as *mut u32,
            word,
        );
    }
    fence(Ordering::SeqCst);
}

/// Program the device-sized Multicast Table Array (`REG_MTA_BASE`) in an e1000
/// MMIO register window from `addrs` (ignoring non-multicast MAC addresses).
///
/// # Safety
/// `mmio_virt` must point to a valid writable register window of at least
/// `E1000_MIN_MMIO_LEN` bytes.
unsafe fn write_mta_table_for_device(
    mmio_virt: u64,
    device_id: u16,
    addrs: &[MacAddress],
) -> [u32; E1000_MTA_DWORDS] {
    let table = build_mta_table_for_device(device_id, addrs);
    write_mta_words_for_device(mmio_virt, device_id, &table);
    table
}

/// Check whether `(vendor, device_id)` matches a supported Intel `e1000` controller.
#[inline]
pub fn is_supported_e1000_pci_id(vendor: u16, device_id: u16) -> bool {
    vendor == INTEL_PCI_VENDOR && E1000_DEVICE_IDS.contains(&device_id)
}

/// Decode `e1000` `STATUS` register bits into a [`LinkStatus`].
#[inline]
pub fn decode_e1000_status(status: u32) -> LinkStatus {
    let up = (status & STATUS_LU) != 0;
    let full_duplex = (status & STATUS_FD) != 0;
    let speed_mbps = match status & STATUS_SPEED_MASK {
        STATUS_SPEED_10 => 10,
        STATUS_SPEED_100 => 100,
        STATUS_SPEED_1000 => 1000,
        _ => 1000,
    };
    LinkStatus {
        up,
        speed_mbps: Some(speed_mbps),
        full_duplex: Some(full_duplex),
    }
}

/// Intel `e1000` / `82540EM` Gigabit Ethernet driver instance.
pub struct E1000Device {
    name: String,
    device_id: u16,
    dma_domain: DomainId,
    mmio_virt: u64,
    mmio_len: usize,
    mac: MacAddress,
    operating_mode: OperatingMode,
    activated: bool,
    /// When `true` (default), `RCTL_MPE` is set so IPv6 ND, MLD, and IGMP
    /// multicast frames reach the stack without being filtered by an empty MTA.
    multicast_promisc: bool,
    /// Software shadow of the programmed Multicast Table Array so activation
    /// after pre-activate filtering or hardware reset restores the exact filter.
    mta_table: [u32; E1000_MTA_DWORDS],

    // IOMMU-backed DMA descriptor rings (4 KiB page each, 4096-byte aligned).
    tx_ring_dma: DmaBuffer,
    rx_ring_dma: DmaBuffer,

    // Software ownership mirrors for in-flight TX/RX DMA buffers.
    tx_buffers: [Option<NetBuf>; TX_RING_SIZE],
    rx_buffers: [Option<NetBuf>; RX_RING_SIZE],
    tx_tail: usize,
    tx_clean: usize,
    tx_in_flight: usize,
    rx_tail: usize,
    rx_clean: usize,
    rx_posted_count: usize,
    /// Set while draining a multi-descriptor (jumbo / >2048B) frame so all
    /// trailing fragments are discarded until the terminating `RSTA_EOP`.
    rx_dropping_jumbo: bool,

    rx_ready: VecDeque<NetBuf>,
    rx_recycle: VecDeque<NetBuf>,

    // Telemetry counters.
    tx_packets: u64,
    tx_bytes: u64,
    rx_packets: u64,
    rx_bytes: u64,
    tx_errors: u64,
    rx_errors: u64,
    rx_dropped: u64,
}

// SAFETY: `E1000Device` owns its DMA rings and MMIO mapping exclusively and is
// always accessed under the registry's per-device `Mutex`.
unsafe impl Send for E1000Device {}

impl E1000Device {
    #[inline]
    fn read_reg(&self, offset: usize) -> u32 {
        debug_assert!(offset + 4 <= self.mmio_len);
        // SAFETY: BAR0 MMIO window was validated (`>= E1000_MIN_MMIO_LEN`) and mapped UC.
        unsafe { read_volatile((self.mmio_virt + offset as u64) as *const u32) }
    }

    #[inline]
    fn write_reg(&self, offset: usize, value: u32) {
        debug_assert!(offset + 4 <= self.mmio_len);
        // SAFETY: BAR0 MMIO window was validated (`>= E1000_MIN_MMIO_LEN`) and mapped UC.
        unsafe { write_volatile((self.mmio_virt + offset as u64) as *mut u32, value) }
    }

    #[inline]
    fn tx_desc_ptr(&self, idx: usize) -> *mut E1000TxDesc {
        debug_assert!(idx < TX_RING_SIZE);
        // SAFETY: `tx_ring_dma` is 4096 bytes (`>= TX_RING_SIZE * 16`) and 4 KiB aligned.
        unsafe { (self.tx_ring_dma.virt_ptr() as *mut E1000TxDesc).add(idx) }
    }

    #[inline]
    fn rx_desc_ptr(&self, idx: usize) -> *mut E1000RxDesc {
        debug_assert!(idx < RX_RING_SIZE);
        // SAFETY: `rx_ring_dma` is 4096 bytes (`>= RX_RING_SIZE * 16`) and 4 KiB aligned.
        unsafe { (self.rx_ring_dma.virt_ptr() as *mut E1000RxDesc).add(idx) }
    }

    /// Read a 16-bit word from the e1000 EEPROM via `EERD`.
    fn read_eeprom_word(&self, word_addr: u8) -> Option<u16> {
        // 82574L / e1000e uses bit 1 for DONE and addr<<2; 8254x uses bit 4 and addr<<8.
        let is_e1000e = matches!(self.device_id, 0x10D3 | 0x10EA);
        let (cmd, done_mask) = if is_e1000e {
            (((word_addr as u32) << 2) | EERD_START, EERD_DONE_E1000E)
        } else {
            (((word_addr as u32) << 8) | EERD_START, EERD_DONE_8254X)
        };
        self.write_reg(REG_EERD, cmd);
        for _ in 0..EERD_MAX_POLLS {
            let val = self.read_reg(REG_EERD);
            if (val & done_mask) != 0 {
                return Some((val >> 16) as u16);
            }
            core::hint::spin_loop();
        }
        None
    }

    /// Read MAC address from RAL0/RAH0 or EEPROM, then program RAL0/RAH0 cleanly.
    fn read_and_program_mac(&mut self) -> Result<MacAddress, NetError> {
        let ral = self.read_reg(REG_RAL0);
        let rah = self.read_reg(REG_RAH0);
        let mut mac = [
            (ral & 0xFF) as u8,
            ((ral >> 8) & 0xFF) as u8,
            ((ral >> 16) & 0xFF) as u8,
            ((ral >> 24) & 0xFF) as u8,
            (rah & 0xFF) as u8,
            ((rah >> 8) & 0xFF) as u8,
        ];
        let valid_ra =
            (rah & RAH_AV) != 0 && mac != [0u8; 6] && mac != [0xFFu8; 6] && (mac[0] & 1) == 0;

        if !valid_ra {
            if let (Some(w0), Some(w1), Some(w2)) = (
                self.read_eeprom_word(0),
                self.read_eeprom_word(1),
                self.read_eeprom_word(2),
            ) {
                let ee_mac = [
                    (w0 & 0xFF) as u8,
                    (w0 >> 8) as u8,
                    (w1 & 0xFF) as u8,
                    (w1 >> 8) as u8,
                    (w2 & 0xFF) as u8,
                    (w2 >> 8) as u8,
                ];
                if ee_mac != [0u8; 6] && ee_mac != [0xFFu8; 6] && (ee_mac[0] & 1) == 0 {
                    mac = ee_mac;
                }
            }
        }

        if mac == [0u8; 6] || mac == [0xFFu8; 6] || (mac[0] & 1) != 0 {
            return Err(NetError::InvalidConfig);
        }

        self.mac = mac;
        self.program_ral0_rah0(mac);
        Ok(mac)
    }

    fn program_ral0_rah0(&self, mac: MacAddress) {
        let ral = (mac[0] as u32)
            | ((mac[1] as u32) << 8)
            | ((mac[2] as u32) << 16)
            | ((mac[3] as u32) << 24);
        let rah = (mac[4] as u32) | ((mac[5] as u32) << 8) | RAH_AV;
        self.write_reg(REG_RAL0, ral);
        self.write_reg(REG_RAH0, rah);
    }

    /// Issue a bounded global device reset and silence all interrupts & DMA engines.
    fn reset_and_quiesce(&self) -> bool {
        self.write_reg(REG_IMC, 0xFFFF_FFFF);
        self.write_reg(REG_RCTL, 0);
        self.write_reg(REG_TCTL, 0);
        let _ = self.read_reg(REG_ICR);

        let ctrl = self.read_reg(REG_CTRL);
        self.write_reg(REG_CTRL, ctrl | CTRL_RST);
        fence(Ordering::SeqCst);

        let mut cleared = false;
        for _ in 0..RESET_MAX_POLLS {
            if (self.read_reg(REG_CTRL) & CTRL_RST) == 0 {
                cleared = true;
                break;
            }
            core::hint::spin_loop();
        }
        // Wait boundedly for EEPROM auto-read completion after reset clears
        // (Intel SDM §13.4.3 / §14.3). Virtual NICs without EEPROM settle quickly.
        if cleared {
            for _ in 0..EECD_SETTLE_MAX_POLLS {
                if (self.read_reg(REG_EECD) & EECD_AUTO_RD) != 0 {
                    break;
                }
                core::hint::spin_loop();
            }
        }
        self.write_reg(REG_IMC, 0xFFFF_FFFF);
        self.write_reg(REG_RCTL, 0);
        self.write_reg(REG_TCTL, 0);
        let _ = self.read_reg(REG_ICR);
        fence(Ordering::SeqCst);
        cleared
    }

    /// Probe and prepare an Intel `e1000` device (MSE enabled, BME STILL disabled).
    ///
    /// DMA engines (`RCTL`/`TCTL`) remain disabled until `activate_unpublished()`
    /// runs after PCI Bus Master Enable (`BME`) is set.
    pub unsafe fn probe_pci(
        mmio_virt: u64,
        mmio_len: usize,
        device_id: u16,
        dma_domain: DomainId,
        name: &str,
    ) -> Result<Self, NetError> {
        if mmio_virt == 0 || mmio_len < E1000_MIN_MMIO_LEN {
            return Err(NetError::InvalidConfig);
        }
        let tx_ring_dma =
            alloc_dma_buffer_for_domain(dma_domain, 4096, DmaDirection::Bidirectional)
                .map_err(|_| NetError::NoMemory)?;
        let rx_ring_dma =
            alloc_dma_buffer_for_domain(dma_domain, 4096, DmaDirection::Bidirectional)
                .map_err(|_| NetError::NoMemory)?;
        // Zero both descriptor rings cleanly.
        core::ptr::write_bytes(tx_ring_dma.virt_ptr(), 0, 4096);
        core::ptr::write_bytes(rx_ring_dma.virt_ptr(), 0, 4096);

        // Fallibly pre-allocate the device name and RX queues so the RX/IRQ
        // hot paths never trigger heap allocation or OOM panics.
        let mut dev_name = String::new();
        dev_name
            .try_reserve_exact(name.len())
            .map_err(|_| NetError::NoMemory)?;
        dev_name.push_str(name);

        let mut rx_ready = VecDeque::new();
        rx_ready
            .try_reserve_exact(MAX_RX_READY_QUEUE)
            .map_err(|_| NetError::NoMemory)?;
        let mut rx_recycle = VecDeque::new();
        rx_recycle
            .try_reserve_exact(RX_RING_SIZE)
            .map_err(|_| NetError::NoMemory)?;

        let mut dev = Self {
            name: dev_name,
            device_id,
            dma_domain,
            mmio_virt,
            mmio_len,
            mac: [0u8; 6],
            operating_mode: OperatingMode::Polling,
            activated: false,
            multicast_promisc: true,
            mta_table: [0u32; E1000_MTA_DWORDS],
            tx_ring_dma,
            rx_ring_dma,
            tx_buffers: [const { None }; TX_RING_SIZE],
            rx_buffers: [const { None }; RX_RING_SIZE],
            tx_tail: 0,
            tx_clean: 0,
            tx_in_flight: 0,
            rx_tail: 0,
            rx_clean: 0,
            rx_posted_count: 0,
            rx_dropping_jumbo: false,
            rx_ready,
            rx_recycle,
            tx_packets: 0,
            tx_bytes: 0,
            rx_packets: 0,
            rx_bytes: 0,
            tx_errors: 0,
            rx_errors: 0,
            rx_dropped: 0,
        };

        if !dev.reset_and_quiesce() {
            return Err(NetError::IoError);
        }

        // Bring PHY/MAC link up (ASDE | SLU | FD) and clear VLAN/reset bits.
        let mut ctrl = dev.read_reg(REG_CTRL);
        ctrl |= CTRL_SLU | CTRL_ASDE | CTRL_FD;
        ctrl &= !(CTRL_ILOS | CTRL_VME | CTRL_PHY_RST);
        dev.write_reg(REG_CTRL, ctrl);

        // Clear multicast table array (32 dwords on 82577LM, 128 on 8254x/82574L).
        for idx in 0..e1000_mta_dword_count(dev.device_id) {
            dev.write_reg(REG_MTA_BASE + idx * 4, 0);
        }

        // Discover and program MAC address.
        let _ = dev.read_and_program_mac()?;

        Ok(dev)
    }

    /// Drain completed RX descriptors into `rx_ready` (or `rx_recycle` on error/overflow).
    fn drain_rx_completions(&mut self) -> bool {
        let mut work = false;
        while self.rx_posted_count > 0 {
            let idx = self.rx_clean;
            let desc_ptr = self.rx_desc_ptr(idx);
            // SAFETY: `idx < RX_RING_SIZE`. Read `status` FIRST, then emit an
            // Acquire fence AFTER observing `DD == 1` so subsequent reads of
            // `length`, `errors`, and the DMA packet payload cannot be reordered
            // before hardware's writeback.
            let status = unsafe { read_volatile(addr_of!((*desc_ptr).status)) };
            if (status & RSTA_DD) == 0 {
                break;
            }
            fence(Ordering::Acquire);
            let frame_len = unsafe { read_volatile(addr_of!((*desc_ptr).length)) } as usize;
            let errors = unsafe { read_volatile(addr_of!((*desc_ptr).errors)) };

            let Some(mut buf) = self.rx_buffers[idx].take() else {
                break;
            };
            self.rx_clean = (self.rx_clean + 1) % RX_RING_SIZE;
            self.rx_posted_count -= 1;
            work = true;

            let is_eop = (status & RSTA_EOP) != 0;
            if !is_eop {
                // Multi-descriptor (jumbo) frame: discard this fragment and
                // keep discarding subsequent fragments until `RSTA_EOP`.
                self.rx_dropping_jumbo = true;
                self.rx_errors = self.rx_errors.saturating_add(1);
                buf.reset();
                debug_assert!(self.rx_recycle.len() < self.rx_recycle.capacity());
                if self.rx_recycle.len() < RX_RING_SIZE {
                    self.rx_recycle.push_back(buf);
                }
                continue;
            }
            if self.rx_dropping_jumbo {
                // Terminating EOP fragment of an oversized multi-descriptor frame.
                self.rx_dropping_jumbo = false;
                self.rx_errors = self.rx_errors.saturating_add(1);
                buf.reset();
                debug_assert!(self.rx_recycle.len() < self.rx_recycle.capacity());
                if self.rx_recycle.len() < RX_RING_SIZE {
                    self.rx_recycle.push_back(buf);
                }
                continue;
            }

            let valid_frame = errors == 0 && frame_len >= 14 && buf.set_len(frame_len);
            if !valid_frame {
                self.rx_errors = self.rx_errors.saturating_add(1);
                buf.reset();
                debug_assert!(self.rx_recycle.len() < self.rx_recycle.capacity());
                if self.rx_recycle.len() < RX_RING_SIZE {
                    self.rx_recycle.push_back(buf);
                }
                continue;
            }

            if self.rx_ready.len() >= MAX_RX_READY_QUEUE {
                self.rx_dropped = self.rx_dropped.saturating_add(1);
                buf.reset();
                debug_assert!(self.rx_recycle.len() < self.rx_recycle.capacity());
                if self.rx_recycle.len() < RX_RING_SIZE {
                    self.rx_recycle.push_back(buf);
                }
                continue;
            }

            self.rx_packets = self.rx_packets.saturating_add(1);
            self.rx_bytes = self.rx_bytes.saturating_add(frame_len as u64);
            self.rx_ready.push_back(buf);
        }
        work
    }

    /// Post a single RX buffer into the hardware ring at `self.rx_tail` without
    /// ringing `REG_RDT` (caller batches one `REG_RDT` write per replenish pass).
    ///
    /// Callers supply buffers already reset by `BufPool::free` or the local
    /// `rx_recycle` error/overflow paths, avoiding a redundant full-page scrub.
    fn post_one_rx_buffer_no_doorbell(&mut self, buf: NetBuf) -> Result<(), NetBuf> {
        if !self.activated || self.rx_posted_count >= RX_RING_SIZE - 1 {
            return Err(buf);
        }
        // Hardware is configured for 2048-byte RX buffers (`RCTL_BSIZE_2048`);
        // refuse any buffer whose backing DMA tailroom cannot hold 2048 bytes.
        if buf.dma_tail_capacity() < E1000_RX_BUF_BYTES {
            return Err(buf);
        }
        let idx = self.rx_tail;
        let desc = E1000RxDesc {
            addr: buf.dma_iova(),
            length: 0,
            checksum: 0,
            status: 0,
            errors: 0,
            special: 0,
        };
        // SAFETY: `idx < RX_RING_SIZE`, slot is currently software-owned (`rx_buffers[idx].is_none()`).
        unsafe {
            write_volatile(self.rx_desc_ptr(idx), desc);
        }
        fence(Ordering::Release);
        self.rx_buffers[idx] = Some(buf);
        self.rx_tail = (self.rx_tail + 1) % RX_RING_SIZE;
        self.rx_posted_count += 1;
        Ok(())
    }
}

impl NetDevice for E1000Device {
    unsafe fn activate_unpublished(&mut self) -> Result<(), NetError> {
        // Program TX descriptor ring.
        let tx_phys = self.tx_ring_dma.iova();
        self.write_reg(REG_TDBAL, tx_phys as u32);
        self.write_reg(REG_TDBAH, (tx_phys >> 32) as u32);
        self.write_reg(
            REG_TDLEN,
            (TX_RING_SIZE * core::mem::size_of::<E1000TxDesc>()) as u32,
        );
        self.write_reg(REG_TDH, 0);
        self.write_reg(REG_TDT, 0);
        self.write_reg(REG_TIPG, 0x0060_200A);
        self.write_reg(
            REG_TCTL,
            TCTL_EN | TCTL_PSP | (0x10 << TCTL_CT_SHIFT) | (0x40 << TCTL_COLD_SHIFT),
        );

        // Program RX descriptor ring (RDT=0 == RDH=0 until `replenish_rx` posts buffers).
        let rx_phys = self.rx_ring_dma.iova();
        self.write_reg(REG_RDBAL, rx_phys as u32);
        self.write_reg(REG_RDBAH, (rx_phys >> 32) as u32);
        self.write_reg(
            REG_RDLEN,
            (RX_RING_SIZE * core::mem::size_of::<E1000RxDesc>()) as u32,
        );
        self.write_reg(REG_RDH, 0);
        self.write_reg(REG_RDT, 0);
        write_mta_words_for_device(self.mmio_virt, self.device_id, &self.mta_table);
        self.write_reg(REG_RCTL, e1000_active_rctl(self.multicast_promisc));

        fence(Ordering::SeqCst);
        self.activated = true;
        Ok(())
    }

    fn dma_domain_id(&self) -> DomainId {
        self.dma_domain
    }

    fn rollback_unpublished(&mut self) -> bool {
        self.activated = false;
        self.reset_and_quiesce()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn mac_address(&self) -> MacAddress {
        self.mac
    }

    fn set_mac_address(&mut self, mac: MacAddress) -> Result<(), NetError> {
        if mac == [0u8; 6] || mac == [0xFFu8; 6] || (mac[0] & 1) != 0 {
            return Err(NetError::InvalidConfig);
        }
        self.mac = mac;
        self.program_ral0_rah0(mac);
        Ok(())
    }

    fn set_multicast_filter(&mut self, addrs: &[MacAddress]) -> Result<(), NetError> {
        // SAFETY: `self.mmio_virt` was validated to span at least `E1000_MIN_MMIO_LEN`.
        self.mta_table =
            unsafe { write_mta_table_for_device(self.mmio_virt, self.device_id, addrs) };
        self.multicast_promisc = false;
        if self.activated {
            self.write_reg(REG_RCTL, e1000_active_rctl(false));
        }
        Ok(())
    }

    fn set_multicast_promisc(&mut self, enabled: bool) -> Result<(), NetError> {
        self.multicast_promisc = enabled;
        if self.activated {
            self.write_reg(REG_RCTL, e1000_active_rctl(enabled));
        }
        Ok(())
    }

    fn capabilities(&self) -> DeviceCaps {
        let mut caps = DeviceCaps::minimal();
        caps.multicast_filter = true;
        caps
    }

    fn link_status(&self) -> LinkStatus {
        decode_e1000_status(self.read_reg(REG_STATUS))
    }

    fn operating_mode(&self) -> OperatingMode {
        self.operating_mode
    }

    fn set_operating_mode(&mut self, mode: OperatingMode) -> Result<(), NetError> {
        self.operating_mode = mode;
        Ok(())
    }

    fn enable_interrupts(&mut self) -> Result<(), NetError> {
        // RX Timer, Link Status Change, TX Descriptor Written Back.
        self.write_reg(REG_IMS, (1 << 7) | (1 << 2) | (1 << 0));
        Ok(())
    }

    fn disable_interrupts(&mut self) -> Result<(), NetError> {
        self.write_reg(REG_IMC, 0xFFFF_FFFF);
        let _ = self.read_reg(REG_ICR);
        Ok(())
    }

    fn transmit(&mut self, buf: NetBuf) -> Result<(), (TxError, NetBuf)> {
        if !self.activated {
            return Err((TxError::IoError, buf));
        }
        self.reclaim_tx();

        let len = buf.len();
        if len == 0 || len > 1536 {
            self.tx_errors = self.tx_errors.saturating_add(1);
            return Err((TxError::InvalidBuffer, buf));
        }
        if self.tx_in_flight >= TX_RING_SIZE - 1 {
            return Err((TxError::QueueFull, buf));
        }

        let idx = self.tx_tail;
        let desc = E1000TxDesc {
            addr: buf.dma_iova(),
            length: len as u16,
            cso: 0,
            cmd: TCMD_EOP | TCMD_IFCS | TCMD_RS,
            status: 0,
            css: 0,
            special: 0,
        };
        // SAFETY: `idx < TX_RING_SIZE`, slot is free (`tx_in_flight < TX_RING_SIZE - 1`).
        unsafe {
            write_volatile(self.tx_desc_ptr(idx), desc);
        }
        fence(Ordering::Release);
        self.tx_buffers[idx] = Some(buf);
        self.tx_tail = (self.tx_tail + 1) % TX_RING_SIZE;
        self.tx_in_flight += 1;
        self.write_reg(REG_TDT, self.tx_tail as u32);
        Ok(())
    }

    fn reclaim_tx(&mut self) -> usize {
        let mut reclaimed = 0usize;
        while self.tx_in_flight > 0 {
            let idx = self.tx_clean;
            let desc_ptr = self.tx_desc_ptr(idx);
            // SAFETY: `idx < TX_RING_SIZE`. Read `status` FIRST, then emit an
            // Acquire fence AFTER observing `DD == 1` before freeing the buffer.
            let status = unsafe { read_volatile(addr_of!((*desc_ptr).status)) };
            if (status & TSTA_DD) == 0 {
                break;
            }
            fence(Ordering::Acquire);
            if let Some(buf) = self.tx_buffers[idx].take() {
                self.tx_packets = self.tx_packets.saturating_add(1);
                self.tx_bytes = self.tx_bytes.saturating_add(buf.len() as u64);
                drop(buf);
            }
            self.tx_clean = (self.tx_clean + 1) % TX_RING_SIZE;
            self.tx_in_flight -= 1;
            reclaimed += 1;
        }
        reclaimed
    }

    fn tx_queue_space(&self) -> usize {
        (TX_RING_SIZE - 1).saturating_sub(self.tx_in_flight)
    }

    fn receive(&mut self) -> Result<Option<NetBuf>, RxError> {
        if self.rx_ready.is_empty() {
            let _ = self.drain_rx_completions();
        }
        Ok(self.rx_ready.pop_front())
    }

    fn flush_rx_for_ownership_change(&mut self, pool: Option<&BufPool>) -> bool {
        let recycle_one = |this: &mut Self, mut buf: NetBuf| {
            if let Some(pool) = pool {
                // `BufPool::try_free` -> `free()` performs the single full-page reset.
                if let Err(foreign) = pool.try_free(buf) {
                    drop(foreign);
                }
            } else if this.rx_recycle.len() < RX_RING_SIZE {
                buf.reset();
                this.rx_recycle.push_back(buf);
            }
        };
        if !self.activated {
            while let Some(buf) = self.rx_ready.pop_front() {
                recycle_one(self, buf);
            }
            if let Some(pool) = pool {
                while let Some(buf) = self.rx_recycle.pop_front() {
                    if let Err(foreign) = pool.try_free(buf) {
                        drop(foreign);
                    }
                }
            }
            return true;
        }

        // Intel 82540EM SDM §14.4: disable receiver DMA and flush posted PCI
        // writes before retiring every posted RX descriptor so no pre-move
        // frame can complete after this ownership boundary.
        self.write_reg(REG_RCTL, 0);
        let _ = self.read_reg(REG_STATUS);
        fence(Ordering::SeqCst);

        while let Some(buf) = self.rx_ready.pop_front() {
            recycle_one(self, buf);
        }
        for idx in 0..RX_RING_SIZE {
            // SAFETY: `idx < RX_RING_SIZE` and RX DMA is stopped (`RCTL.EN == 0`).
            unsafe {
                write_volatile(self.rx_desc_ptr(idx), E1000RxDesc::default());
            }
            if let Some(buf) = self.rx_buffers[idx].take() {
                recycle_one(self, buf);
            }
        }
        if let Some(pool) = pool {
            while let Some(buf) = self.rx_recycle.pop_front() {
                if let Err(foreign) = pool.try_free(buf) {
                    drop(foreign);
                }
            }
        }
        self.rx_clean = 0;
        self.rx_tail = 0;
        self.rx_posted_count = 0;
        self.rx_dropping_jumbo = false;

        // Reset hardware RX ring head/tail to empty (`RDH == RDT == 0`) and
        // re-enable receiver; hardware cannot DMA frames until the new owner's
        // `replenish_rx` posts fresh descriptors.
        self.write_reg(REG_RDH, 0);
        self.write_reg(REG_RDT, 0);
        fence(Ordering::SeqCst);
        self.write_reg(REG_RCTL, e1000_active_rctl(self.multicast_promisc));
        let _ = self.read_reg(REG_STATUS);
        true
    }

    fn replenish_rx(&mut self, pool: &BufPool, count: usize) -> usize {
        if !self.activated {
            return 0;
        }
        let mut posted = 0usize;
        // First repost internally recycled buffers (ownership-neutral).
        while posted < count && self.rx_posted_count < RX_RING_SIZE - 1 {
            let Some(buf) = self.rx_recycle.pop_front() else {
                break;
            };
            match self.post_one_rx_buffer_no_doorbell(buf) {
                Ok(()) => posted += 1,
                Err(buf) => {
                    self.rx_recycle.push_front(buf);
                    break;
                }
            }
        }
        // Then pull fresh buffers from the shared pool up to `count`.
        while posted < count && self.rx_posted_count < RX_RING_SIZE - 1 {
            let Some(buf) = pool.alloc() else {
                break;
            };
            match self.post_one_rx_buffer_no_doorbell(buf) {
                Ok(()) => posted += 1,
                Err(buf) => {
                    pool.free(buf);
                    break;
                }
            }
        }
        if posted > 0 {
            // Intel SDM §3.2.6: hardware owns descriptors in [RDH, RDT), so RDT
            // points one past the last posted descriptor (`self.rx_tail`).
            self.write_reg(REG_RDT, self.rx_tail as u32);
        }
        posted
    }

    fn rx_owned_rx_buffers(&self) -> usize {
        self.rx_posted_count + self.rx_ready.len() + self.rx_recycle.len()
    }

    fn rx_recycle_pending(&self) -> usize {
        self.rx_recycle.len()
    }

    fn poll(&mut self) -> bool {
        let tx_done = self.reclaim_tx() > 0;
        let rx_done = self.drain_rx_completions();
        tx_done || rx_done
    }

    fn handle_interrupt(&mut self) {
        // Acknowledge hardware interrupt cause only. Never reclaim TX buffers
        // (which frees `DmaBuffer`s) or run RX heap paths in hard-IRQ context;
        // completions are drained by the polling/NAPI context via `poll()`.
        let _cause = self.read_reg(REG_ICR);
    }

    fn tx_packets(&self) -> u64 {
        self.tx_packets
    }

    fn tx_bytes(&self) -> u64 {
        self.tx_bytes
    }

    fn rx_packets(&self) -> u64 {
        self.rx_packets
    }

    fn rx_bytes(&self) -> u64 {
        self.rx_bytes
    }

    fn tx_errors(&self) -> u64 {
        self.tx_errors
    }

    fn rx_errors(&self) -> u64 {
        self.rx_errors
    }

    fn rx_dropped(&self) -> u64 {
        self.rx_dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e1000_pci_id_and_status_decoding() {
        assert!(is_supported_e1000_pci_id(0x8086, 0x100E));
        assert!(is_supported_e1000_pci_id(0x8086, 0x10D3));
        assert!(!is_supported_e1000_pci_id(0x1AF4, 0x1000));
        assert!(!is_supported_e1000_pci_id(0x8086, 0x9999));

        let st = decode_e1000_status(STATUS_LU | STATUS_FD | STATUS_SPEED_1000);
        assert!(st.up);
        assert_eq!(st.full_duplex, Some(true));
        assert_eq!(st.speed_mbps, Some(1000));

        let st_down = decode_e1000_status(STATUS_SPEED_100);
        assert!(!st_down.up);
        assert_eq!(st_down.full_duplex, Some(false));
        assert_eq!(st_down.speed_mbps, Some(100));
    }

    #[test]
    fn e1000_rctl_enables_mpe_by_default_and_toggles_cleanly() {
        let rctl_default = e1000_active_rctl(true);
        assert_ne!(
            rctl_default & RCTL_MPE,
            0,
            "default e1000 RCTL must set RCTL_MPE (bit 4) so IPv6 ND/MLD/IGMP are not dropped"
        );
        assert_ne!(rctl_default & RCTL_EN, 0);
        assert_ne!(rctl_default & RCTL_BAM, 0);
        assert_ne!(rctl_default & RCTL_SECRC, 0);

        let rctl_filtered = e1000_active_rctl(false);
        assert_eq!(rctl_filtered & RCTL_MPE, 0);
        assert_eq!(
            rctl_filtered,
            RCTL_EN | RCTL_BAM | RCTL_BSIZE_2048 | RCTL_SECRC
        );
    }

    #[test]
    fn e1000_multicast_filter_programs_mta_in_mock_register_window() {
        let mut mmio = alloc::vec![0u32; E1000_MIN_MMIO_LEN / 4];
        let mmio_base = mmio.as_mut_ptr() as u64;

        // IPv6 solicited-node multicast (ff02::1:ff12:3456), IPv6 all-nodes (ff02::1),
        // IPv4 IGMP mDNS (224.0.0.251), plus a unicast MAC that must be ignored.
        let sol_node: MacAddress = [0x33, 0x33, 0xff, 0x12, 0x34, 0x56];
        let all_nodes: MacAddress = [0x33, 0x33, 0x00, 0x00, 0x00, 0x01];
        let igmp_mdns: MacAddress = [0x01, 0x00, 0x5e, 0x00, 0x00, 0xfb];
        let unicast: MacAddress = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];

        // SAFETY: `mmio` spans `E1000_MIN_MMIO_LEN` bytes of writable u32 words.
        unsafe {
            let _ = write_mta_table_for_device(
                mmio_base,
                0x100E,
                &[sol_node, all_nodes, igmp_mdns, unicast],
            );
            write_volatile(
                (mmio_base + REG_RCTL as u64) as *mut u32,
                e1000_active_rctl(true),
            );
        }

        // Verify RCTL_MPE is set in the mock window when promiscuous multicast is enabled.
        assert_ne!(mmio[REG_RCTL / 4] & RCTL_MPE, 0);

        // Verify exact MTA bits for each multicast MAC and that unicast did not set any extra bit.
        let mut expected = [0u32; E1000_MTA_DWORDS];
        for mac in [sol_node, all_nodes, igmp_mdns] {
            let (dword, mask) = e1000_mta_hash(mac);
            expected[dword] |= mask;
        }
        for idx in 0..E1000_MTA_DWORDS {
            assert_eq!(
                mmio[(REG_MTA_BASE / 4) + idx],
                expected[idx],
                "MTA dword {idx} mismatch"
            );
        }

        // Verify hash formula matches Intel 8254x MO=0 bits [47:36]:
        // sol_node [.., 0x34, 0x56] => hash = (0x56 << 4) | (0x34 >> 4) = 0x563 = 1379 => dword 43, bit 3.
        assert_eq!(e1000_mta_hash(sol_node), (43, 1u32 << 3));

        // Clearing filter writes zeroes to all 128 MTA dwords.
        unsafe {
            let _ = write_mta_table_for_device(mmio_base, 0x100E, &[]);
        }
        for idx in 0..E1000_MTA_DWORDS {
            assert_eq!(mmio[(REG_MTA_BASE / 4) + idx], 0);
        }

        // Verify 82577LM (0x10EA, PCH LAN) uses the 32-dword MTA with 10-bit MO=0 hash
        // (bits [47:38]) and NEVER writes past dword 31.
        let sentinel = 0xA5A5_5A5Au32;
        for idx in E1000_PCH_MTA_DWORDS..E1000_MTA_DWORDS {
            mmio[(REG_MTA_BASE / 4) + idx] = sentinel;
        }
        // sol_node [.., 0x34, 0x56] => hash = (0x56 << 2) | (0x34 >> 6) = 0x158 = 344 => dword 10, bit 24.
        assert_eq!(
            e1000_mta_hash_for_device(0x10EA, sol_node),
            (10, 1u32 << 24)
        );
        unsafe {
            let _ = write_mta_table_for_device(
                mmio_base,
                0x10EA,
                &[sol_node, all_nodes, igmp_mdns, unicast],
            );
        }
        let mut expected_pch = [0u32; E1000_PCH_MTA_DWORDS];
        for mac in [sol_node, all_nodes, igmp_mdns] {
            let (dword, mask) = e1000_mta_hash_for_device(0x10EA, mac);
            assert!(dword < E1000_PCH_MTA_DWORDS);
            expected_pch[dword] |= mask;
        }
        for idx in 0..E1000_PCH_MTA_DWORDS {
            assert_eq!(
                mmio[(REG_MTA_BASE / 4) + idx],
                expected_pch[idx],
                "82577LM MTA dword {idx} mismatch"
            );
        }
        for idx in E1000_PCH_MTA_DWORDS..E1000_MTA_DWORDS {
            assert_eq!(
                mmio[(REG_MTA_BASE / 4) + idx],
                sentinel,
                "82577LM must not touch registers past 32-dword MTA"
            );
        }
    }
}
