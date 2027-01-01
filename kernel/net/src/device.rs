//! Common network device abstraction for Zero-OS drivers.
//!
//! This module defines the `NetDevice` trait, the core abstraction for network
//! device drivers. It is designed to be compatible with virtio-net and future
//! drivers (e.g., e1000, Intel NIC).
//!
//! # Design Principles
//!
//! 1. **Non-blocking I/O**: Transmit and receive operations are non-blocking.
//!    Drivers manage descriptor queues internally.
//!
//! 2. **Buffer ownership**: Transmit takes ownership of `NetBuf`; completed
//!    buffers are reclaimed by the driver. Receive returns owned `NetBuf`.
//!
//! 3. **Dual mode operation**: Supports both interrupt-driven and polling modes
//!    for flexibility in different kernel contexts.
//!
//! 4. **Capability negotiation**: Devices advertise their capabilities (checksum
//!    offload, TSO, etc.) for protocol stack optimization.

use crate::{BufPool, NetBuf};

// ============================================================================
// Type Aliases
// ============================================================================

/// Standard 6-byte Ethernet MAC address.
pub type MacAddress = [u8; 6];

// ============================================================================
// Device Capabilities
// ============================================================================

/// Capabilities advertised by a network device.
///
/// These flags indicate which offload features the device supports.
/// The network stack can use this information to optimize packet processing.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeviceCaps {
    /// Hardware IP/TCP/UDP checksum offload on transmit.
    pub tx_checksum: bool,
    /// Hardware checksum verification on receive.
    pub rx_checksum: bool,
    /// TCP Segmentation Offload (TSO) - large send offload (IPv4 or IPv6).
    pub tso: bool,
    /// Hardware IPv4 TCP Segmentation Offload (`VIRTIO_NET_F_HOST_TSO4`).
    pub tso4: bool,
    /// Hardware IPv6 TCP Segmentation Offload (`VIRTIO_NET_F_HOST_TSO6`).
    pub tso6: bool,
    /// UDP Fragmentation Offload (UFO).
    pub ufo: bool,
    /// Generic Segmentation Offload (GSO).
    pub gso: bool,
    /// Receive Side Scaling (RSS) - multiple RX queues.
    pub rss: bool,
    /// VLAN tag insertion/stripping.
    pub vlan_offload: bool,
    /// Promiscuous mode support.
    pub promiscuous: bool,
    /// Multicast filtering support.
    pub multicast_filter: bool,
    /// Maximum transmission unit (0 = default 1500).
    pub mtu: u16,
}

impl DeviceCaps {
    /// Create capabilities for a minimal device (no offloads).
    pub const fn minimal() -> Self {
        DeviceCaps {
            tx_checksum: false,
            rx_checksum: false,
            tso: false,
            tso4: false,
            tso6: false,
            ufo: false,
            gso: false,
            rss: false,
            vlan_offload: false,
            promiscuous: false,
            multicast_filter: false,
            mtu: 1500,
        }
    }
}

// ============================================================================
// Link Status
// ============================================================================

/// Current physical link state of a network device.
#[derive(Debug, Clone, Copy, Default)]
pub struct LinkStatus {
    /// Link is up and ready to transmit/receive.
    pub up: bool,
    /// Link speed in Mbps (e.g., 1000 for gigabit).
    /// `None` if speed is unknown or not applicable.
    pub speed_mbps: Option<u32>,
    /// Full duplex mode. `None` if unknown.
    pub full_duplex: Option<bool>,
}

impl LinkStatus {
    /// Link is down.
    pub const DOWN: Self = LinkStatus {
        up: false,
        speed_mbps: None,
        full_duplex: None,
    };

    /// Link is up with unknown speed.
    pub const UP_UNKNOWN: Self = LinkStatus {
        up: true,
        speed_mbps: None,
        full_duplex: None,
    };

    /// Create a link status for a specific speed.
    pub const fn up_at(speed_mbps: u32, full_duplex: bool) -> Self {
        LinkStatus {
            up: true,
            speed_mbps: Some(speed_mbps),
            full_duplex: Some(full_duplex),
        }
    }
}

// ============================================================================
// Operating Mode
// ============================================================================

/// Interrupt/polling mode selection for network device operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OperatingMode {
    /// Poll-based operation - driver must call `poll()` to process completions.
    /// Lower latency in some cases, higher CPU usage.
    #[default]
    Polling,
    /// Interrupt-driven operation - device signals completions via interrupts.
    /// Lower CPU usage, potentially higher latency.
    Interrupt,
    /// Hybrid NAPI-style - use interrupts to trigger polling.
    Napi,
}

// ============================================================================
// Error Types
// ============================================================================

/// Errors from control-plane operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetError {
    /// Operation is not supported by this device.
    NotSupported,
    /// Device is not in a valid state for this operation.
    InvalidState,
    /// Device encountered an I/O or bus error.
    IoError,
    /// Configuration parameter is invalid.
    InvalidConfig,
    /// Device is not initialized.
    NotInitialized,
    /// Control-plane owner allocation or registry growth failed.
    NoMemory,
}

/// Errors from transmit operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxError {
    /// No descriptors available in the TX queue (try again later).
    QueueFull,
    /// Device link is down or TX queue is stopped.
    LinkDown,
    /// The egress firewall rejected the packet before device publication.
    FirewallDenied,
    /// D3 NETNS-ROUTING: the destination can never be reached from this
    /// namespace — self/loopback (until the TX-loopback leg delivers
    /// them), multicast, broadcast, unspecified, or the configured
    /// subnet's network/directed-broadcast address (ENETUNREACH).
    Unreachable,
    /// D3 PENDING-FRAME v2: an on-link destination with NO neighbor entry
    /// yet (EHOSTUNREACH). Surfaced by the pub `resolve_dst_mac` seam and
    /// the pre-registration global-cache window; the production TX path
    /// does not return it for live namespaces — it parks the frame and
    /// probes instead (retransmit-on-learn, drop-on-expiry).
    NeighborUnresolved,
    /// Buffer is invalid (malformed header, misaligned, etc.).
    InvalidBuffer,
    /// Packet exceeds the egress interface or path MTU (`EMSGSIZE`).
    MessageTooLarge,
    /// Ordinary heap/admission failed while preparing the packet owner.
    NoMemory,
    /// DMA/network buffer ownership could not be obtained.
    NoBuffers,
    /// Device encountered an I/O or bus error.
    IoError,
}

/// Errors from receive operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RxError {
    /// No packet available (non-blocking poll returned empty).
    NoPacket,
    /// Device link is down or RX queue is stopped.
    LinkDown,
    /// Failed to allocate or manage receive buffers.
    BufferError,
    /// Device encountered an I/O or bus error.
    IoError,
    /// Received packet was corrupted or invalid.
    InvalidPacket,
}

// ============================================================================
// NetDevice Trait
// ============================================================================

/// Core trait for network device drivers.
///
/// This trait provides a uniform interface for network devices, abstracting
/// over the underlying hardware (virtio-net, e1000, etc.).
///
/// # Buffer Management
///
/// - **Transmit**: Caller provides a `NetBuf` which is consumed by the device.
///   The driver owns the buffer until transmission completes, at which point
///   it may return the buffer to a pool or drop it.
///
/// - **Receive**: Driver pre-posts buffers from a `BufPool`. When packets
///   arrive, `receive()` returns filled `NetBuf` instances.
///
/// # Thread Safety
///
/// Implementations should be safe to call from interrupt context (where noted)
/// and must handle internal synchronization appropriately.
pub trait NetDevice: Send {
    /// Publication hook used only by the PCI ownership transaction after BME
    /// is enabled and before registry insertion. Non-DMA synthetic devices do
    /// not require an activation transition.
    #[doc(hidden)]
    unsafe fn activate_unpublished(&mut self) -> Result<(), NetError> {
        Ok(())
    }

    /// Program the hardware RX queue MSI-X vector (VirtIO PCI modern transport)
    /// once PCI MSI-X has been enabled and before `DRIVER_OK`. Returns `true`
    /// when the device accepted the vector and switched to interrupt-driven RX.
    #[doc(hidden)]
    unsafe fn configure_rx_msix_vector(&mut self, _vector: u16) -> bool {
        false
    }

    /// Attempt to prove an unpublished DMA device quiescent. Returning false
    /// requires the caller to retain/quarantine the final owner permanently.
    #[doc(hidden)]
    fn rollback_unpublished(&mut self) -> bool {
        true
    }

    /// IOMMU DMA domain ID assigned to this device (`0` in Legacy / non-DMA
    /// synthetic mode, or a dedicated per-device isolated domain `>= 1` when
    /// VT-d is active).
    #[inline]
    fn dma_domain_id(&self) -> mm::dma::DomainId {
        0
    }

    // ========================================================================
    // Device Identity & Configuration
    // ========================================================================

    /// Get the device name (e.g., "virtio-net0", "eth0").
    fn name(&self) -> &str;

    /// Get the current MAC address.
    fn mac_address(&self) -> MacAddress;

    /// Set the MAC address, if supported by the device.
    fn set_mac_address(&mut self, mac: MacAddress) -> Result<(), NetError>;

    /// Program the hardware multicast MAC filter list, if supported.
    ///
    /// Drivers that support hardware multicast hash tables (e.g. e1000 MTA)
    /// program the exact multicast MACs supplied here and disable multicast
    /// promiscuous fallback; other devices leave multicast reception unchanged.
    fn set_multicast_filter(&mut self, _addrs: &[MacAddress]) -> Result<(), NetError> {
        Ok(())
    }

    /// Enable or disable hardware multicast promiscuous mode (accept all
    /// multicast frames and let the network stack filter by group membership).
    fn set_multicast_promisc(&mut self, _enabled: bool) -> Result<(), NetError> {
        Ok(())
    }

    /// Get device capabilities.
    fn capabilities(&self) -> DeviceCaps;

    /// Get the current MTU.
    fn mtu(&self) -> u16 {
        self.capabilities().mtu.max(1500)
    }

    // ========================================================================
    // Link State
    // ========================================================================

    /// Get the current link status.
    fn link_status(&self) -> LinkStatus;

    /// Check if the link is up.
    fn is_link_up(&self) -> bool {
        self.link_status().up
    }

    // ========================================================================
    // Operating Mode
    // ========================================================================

    /// Get the current operating mode.
    fn operating_mode(&self) -> OperatingMode;

    /// Set the operating mode (polling, interrupt, or NAPI).
    fn set_operating_mode(&mut self, mode: OperatingMode) -> Result<(), NetError>;

    /// Enable device interrupts.
    fn enable_interrupts(&mut self) -> Result<(), NetError>;

    /// Disable device interrupts.
    fn disable_interrupts(&mut self) -> Result<(), NetError>;

    // ========================================================================
    // Data Path - Transmit
    // ========================================================================

    /// Submit a packet for transmission (non-blocking).
    ///
    /// The buffer is consumed by the device. On success, the driver owns the
    /// buffer until transmission completes. On error, the buffer is returned.
    ///
    /// # Returns
    ///
    /// - `Ok(())` - Packet queued for transmission
    /// - `Err((TxError, NetBuf))` - Failed, buffer returned to caller
    fn transmit(&mut self, buf: NetBuf) -> Result<(), (TxError, NetBuf)>;

    /// Reclaim completed TX buffers.
    ///
    /// Returns the number of buffers reclaimed. In polling mode, this should
    /// be called periodically to free descriptor slots.
    fn reclaim_tx(&mut self) -> usize;

    /// Get the number of available TX descriptor slots.
    fn tx_queue_space(&self) -> usize;

    // ========================================================================
    // Data Path - Receive
    // ========================================================================

    /// Poll for a received packet (non-blocking).
    ///
    /// # Returns
    ///
    /// - `Ok(Some(buf))` - A packet was received
    /// - `Ok(None)` - No packet available
    /// - `Err(RxError)` - An error occurred
    fn receive(&mut self) -> Result<Option<NetBuf>, RxError>;

    /// Flush and recycle all completed RX buffers (both pending hardware
    /// completions and driver-internal ready queues) at a network-namespace
    /// ownership boundary so frames received under a previous owner are never
    /// delivered to the next owner.
    ///
    /// Returns `true` iff the completion queue and internal ready queue were
    /// completely drained (or the device is permanently torn down/quarantined).
    /// Callers must NOT mark the ownership generation drained if this returns
    /// `false`.
    ///
    /// DMA-ring drivers (`VirtioNetDevice`, `E1000Device`) override this to
    /// reap pending completions (continuing past consumed recoverable errors
    /// within the ring bound) and return/recycle every buffer without leaking
    /// `BufPool` descriptors.
    fn flush_rx_for_ownership_change(&mut self, pool: Option<&BufPool>) -> bool {
        let _ = self.poll();
        const MAX_FLUSH_STEPS: usize = 4096;
        for _ in 0..MAX_FLUSH_STEPS {
            match self.receive() {
                Ok(Some(buf)) => {
                    if let Some(pool) = pool {
                        if let Err(foreign) = pool.try_free(buf) {
                            drop(foreign);
                        }
                    }
                }
                Ok(None) | Err(RxError::NoPacket) | Err(RxError::LinkDown) => return true,
                Err(RxError::InvalidPacket) => continue,
                Err(_) => return false,
            }
        }
        false
    }

    /// Replenish the RX queue with buffers from the pool.
    ///
    /// Pre-posts up to `count` buffers for receiving packets.
    ///
    /// # Returns
    ///
    /// Number of buffers successfully posted.
    fn replenish_rx(&mut self, pool: &BufPool, count: usize) -> usize;

    /// RX-COMPLETION invariant: the number of RX buffers
    /// this device currently OWNS from the replenish pool's perspective —
    /// posted descriptors PLUS completed-but-undelivered PLUS recycle-pending
    /// buffers, and every other driver-internal queue that holds a buffer
    /// obtained via `replenish_rx`.
    ///
    /// The ingress loop's per-device outstanding cap is computed as
    /// `CAP - rx_owned_rx_buffers()`. Counting only posted descriptors is a
    /// CAP BYPASS: completions accumulating in a ready queue would read as
    /// zero depth and let the device absorb the shared pool far beyond its
    /// cap (Codex round-21 finding 4).
    fn rx_owned_rx_buffers(&self) -> usize;

    /// Buffers waiting in a driver-internal recycle queue for reposting via
    /// `replenish_rx` (a subset of [`Self::rx_owned_rx_buffers`]). Reposting
    /// these is OWNERSHIP-NEUTRAL — the buffer merely moves recycle-pending
    /// -> posted — so the ingress loop's replenish request is
    /// `rx_recycle_pending() + (CAP - owned)`: without the first term, a
    /// device at its cap with a growing recycle backlog would never be asked
    /// to repost and could strand every buffer it owns, ending with ZERO
    /// posted descriptors (Codex round-23 finding 1). Defaults to 0 for
    /// drivers without a recycle queue.
    fn rx_recycle_pending(&self) -> usize {
        0
    }

    /// Whether this device participates in shared-pool RX stocking (its
    /// `replenish_rx` genuinely attempts to post pool buffers). TELEMETRY
    /// ROUTING ONLY (Codex round-24): the ingress loop counts replenish
    /// shortfalls for participating devices — including the otherwise-silent
    /// first-stock failure, where a descriptor-starved device posts nothing,
    /// draws nothing from the pool, and reads `Ok(None)` on receive — and
    /// skips permanently-refusing test synthetics. Misdeclaration cannot
    /// corrupt state (unlike buffer provenance, which is VERIFIED at the
    /// pool via `try_free`, never trusted from devices): a false `true`
    /// inflates a counter; a false `false` hides that device's starvation
    /// telemetry. Defaults to `true` — real drivers stock from the pool.
    fn supports_rx_replenishment(&self) -> bool {
        true
    }

    // ========================================================================
    // Polling & Interrupt Handling
    // ========================================================================

    /// Process pending work in polling mode.
    ///
    /// This handles both TX completions and RX arrivals. Call this in a loop
    /// when using polling mode.
    ///
    /// # Returns
    ///
    /// `true` if any work was done, `false` if queues were empty.
    fn poll(&mut self) -> bool;

    /// Handle an interrupt from this device.
    ///
    /// This should acknowledge the interrupt and process any pending work.
    /// Safe to call from interrupt context.
    fn handle_interrupt(&mut self);

    // ========================================================================
    // Statistics (Optional)
    // ========================================================================

    /// Get the number of packets transmitted.
    fn tx_packets(&self) -> u64 {
        0
    }

    /// Get the number of bytes transmitted.
    fn tx_bytes(&self) -> u64 {
        0
    }

    /// Get the number of packets received.
    fn rx_packets(&self) -> u64 {
        0
    }

    /// Get the number of bytes received.
    fn rx_bytes(&self) -> u64 {
        0
    }

    /// Get the number of TX errors.
    fn tx_errors(&self) -> u64 {
        0
    }

    /// Get the number of RX errors.
    fn rx_errors(&self) -> u64 {
        0
    }

    /// Get the number of RX packets dropped due to queue overflow.
    /// Added to track bounded RX queue drops.
    fn rx_dropped(&self) -> u64 {
        0
    }
}
