//! TCP (Transmission Control Protocol) for Zero-OS (Phase D.2)
//!
//! This module provides RFC 793 compliant TCP implementation with security-first design.
//!
//! # TCP Header Format (RFC 793)
//!
//! ```text
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! |         Source Port           |       Destination Port        |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! |                        Sequence Number                        |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! |                     Acknowledgment Number                     |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! | Data  |       |U|A|P|R|S|F|                                   |
//! | Offs  | Resv  |R|C|S|S|Y|I|            Window                 |
//! |       |       |G|K|H|T|N|N|                                   |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! |           Checksum            |         Urgent Pointer        |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! |                    Options (if data offset > 5)               |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! |                             Data                              |
//! +-------+-------+-------+-------+-------+-------+-------+-------+
//! ```
//!
//! # Security Features
//!
//! - ISN randomization per RFC 6528 (keyed hash over 4-tuple + time)
//! - Strict sequence number validation (prevents off-path attacks)
//! - SYN flood protection with backlog limits (SYN cookies placeholder)
//! - Connection resource limits
//! - Checksum verification with IPv4 pseudo-header
//! - RST rate limiting
//! - Invalid flag combination rejection
//!
//! # State Machine
//!
//! ```text
//!                              +---------+ ---------\      active OPEN
//!                              |  CLOSED |            \    -----------
//!                              +---------+<---------\   \   create TCB
//!                                |     ^              \   \  snd SYN
//!                   passive OPEN |     |   CLOSE        \   \
//!                   ------------ |     | ----------       \   \
//!                    create TCB  |     | delete TCB         \   \
//!                                V     |                      \   \
//!                              +---------+            CLOSE    |    \
//!                              |  LISTEN |          ---------- |     |
//!                              +---------+          delete TCB |     |
//!                   rcv SYN      |     |     SEND              |     |
//!                  -----------   |     |    -------            |     V
//! +---------+      snd SYN,ACK  /       \   snd SYN          +---------+
//! |         |<-----------------           ------------------>|         |
//! |   SYN   |                    rcv SYN                     |   SYN   |
//! |   RCVD  |<-----------------------------------------------|   SENT  |
//! |         |                    snd ACK                     |         |
//! |         |------------------           -------------------|         |
//! +---------+   rcv ACK of SYN  \       /  rcv SYN,ACK       +---------+
//!   |           --------------   |     |   -----------
//!   |                  x         |     |     snd ACK
//!   |                            V     V
//!   |  CLOSE                   +---------+
//!   | -------                  |  ESTAB  |
//!   | snd FIN                  +---------+
//!   |                   ...continued states...
//! ```
//!
//! # References
//!
//! - RFC 793: Transmission Control Protocol
//! - RFC 1122: Requirements for Internet Hosts
//! - RFC 6528: Defending Against Sequence Number Attacks
//! - RFC 5961: Improving TCP's Robustness to Blind In-Window Attacks

#[cfg(test)]
extern crate std;
#[cfg(test)]
use alloc::vec;
use core::ops::{Index, IndexMut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use spin::{Mutex, Once};

use crate::admitted::{AdmittedAllocError, AdmittedByteQueue, AdmittedVec, WirePacket};
use crate::ipv4::{calculate_checksum_with_pseudo, Ipv4Addr};
use mm::{AdmittedDeque, HeapClass};

#[cfg(test)]
std::thread_local! {
    static OOO_COPY_BYTES_TEST: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static RACK_SEGMENTS_VISITED_TEST: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static PENDING_SCAN_VISITED_TEST: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_ooo_copy_bytes_for_test() {
    OOO_COPY_BYTES_TEST.with(|c| c.set(0));
}

#[cfg(test)]
fn record_ooo_copy_bytes_for_test(bytes: usize) {
    OOO_COPY_BYTES_TEST.with(|c| c.set(c.get().saturating_add(bytes)));
}

#[cfg(test)]
fn ooo_copy_bytes_for_test() -> usize {
    OOO_COPY_BYTES_TEST.with(|c| c.get())
}

#[cfg(test)]
fn reset_ack_visit_counters_for_test() {
    RACK_SEGMENTS_VISITED_TEST.with(|c| c.set(0));
    PENDING_SCAN_VISITED_TEST.with(|c| c.set(0));
}

#[cfg(test)]
fn rack_segments_visited_for_test() -> usize {
    RACK_SEGMENTS_VISITED_TEST.with(|c| c.get())
}

#[cfg(test)]
fn pending_scan_visited_for_test() -> usize {
    PENDING_SCAN_VISITED_TEST.with(|c| c.get())
}

// ============================================================================
// TCP Constants
// ============================================================================

/// TCP header minimum length in bytes (without options)
pub const TCP_HEADER_MIN_LEN: usize = 20;

/// TCP header maximum length in bytes (with max options)
pub const TCP_HEADER_MAX_LEN: usize = 60;

/// TCP protocol number (for IPv4)
pub const TCP_PROTO: u8 = 6;

/// Maximum Segment Size default (RFC 879)
pub const TCP_DEFAULT_MSS: u16 = 536;

/// Maximum Segment Size for Ethernet (1500 - 20 IP - 20 TCP)
pub const TCP_ETHERNET_MSS: u16 = 1460;

/// Maximum segment size for local loopback (`127.0.0.0/8`) TCP connections.
/// Matches large loopback MTU semantics (well below IPv4 65515 B L4 max) so
/// 4-16 KiB writes transmit in a single segment instead of fragmenting into 1460 B.
pub const TCP_LOOPBACK_MSS: u16 = 16_384;

/// Default receive window size (unscaled, for compatibility)
pub const TCP_DEFAULT_WINDOW: u16 = 65535;

/// Per-socket minimum interval (ms) between ACKs emitted for out-of-window,
/// PAWS-failing, or unacceptable-ACK segments (matches Linux
/// `tcp_invalid_ratelimit = 500 ms`).
pub const TCP_OOW_ACK_RATELIMIT_MS: u64 = 500;

// ============================================================================
// SYN Cookie Constants (RFC 4987)
// ============================================================================

/// Supported MSS values encoded in SYN cookies (3 bits => 8 slots).
///
/// These are sorted in ascending order. When generating a cookie, we select
/// the largest value that doesn't exceed the peer's offered MSS.
///
/// # Security Consideration
///
/// SYN cookies lose MSS precision (only 8 values supported). The table covers
/// common network paths from small MTU links to Ethernet. Window scaling
/// information is not preserved in cookies (limitation of the protocol).
pub const TCP_SYN_COOKIE_MSS_TABLE: [u16; 8] = [
    256,              // Minimum practical MSS
    TCP_DEFAULT_MSS,  // 536 - RFC 879 default
    576,              // Common older networks
    1024,             // Intermediate networks
    1200,             // Conservative Ethernet estimate
    1360,             // PPPoE/VPN overhead adjustment
    1400,             // Common datacenter setting
    TCP_ETHERNET_MSS, // 1460 - Full Ethernet
];

/// Time granularity for SYN cookie timestamps (milliseconds).
///
/// Coarser granularity (4 seconds) allows more time slots in fewer bits
/// while still providing reasonable protection against replay attacks.
pub const TCP_SYN_COOKIE_TIME_GRANULARITY_MS: u64 = 4_000;

/// Maximum age for a valid SYN cookie (milliseconds).
///
/// Cookies older than this are rejected to prevent replay attacks.
/// 120 seconds allows for slow networks with high packet loss while
/// limiting the attack window.
pub const TCP_SYN_COOKIE_MAX_AGE_MS: u64 = 120_000;

/// Secret rotation period for SYN cookie MAC (milliseconds).
///
/// The secret is rotated every 5 minutes. During rotation, both the
/// current and previous secrets are accepted to handle in-flight packets.
const TCP_SYN_COOKIE_SECRET_ROTATE_MS: u64 = 300_000;

/// Bit width for time slot in SYN cookie (6 bits = 64 slots × 4 sec = 256 sec range).
const TCP_SYN_COOKIE_TIME_BITS: u32 = 6;

/// Bit width for MSS index in SYN cookie (3 bits = 8 MSS options).
const TCP_SYN_COOKIE_MSS_BITS: u32 = 3;

/// Bit width for MAC in SYN cookie (remaining 23 bits).
const TCP_SYN_COOKIE_MAC_BITS: u32 = 32 - TCP_SYN_COOKIE_TIME_BITS - TCP_SYN_COOKIE_MSS_BITS;

/// Bitmask for time slot extraction.
const TCP_SYN_COOKIE_TIME_MASK: u32 = (1 << TCP_SYN_COOKIE_TIME_BITS) - 1;

/// Bitmask for MSS index extraction.
const TCP_SYN_COOKIE_MSS_MASK: u32 = (1 << TCP_SYN_COOKIE_MSS_BITS) - 1;

/// Bitmask for MAC extraction.
const TCP_SYN_COOKIE_MAC_MASK: u32 = (1 << TCP_SYN_COOKIE_MAC_BITS) - 1;

/// Maximum valid age in time slots for SYN cookie validation.
const TCP_SYN_COOKIE_MAX_AGE_SLOTS: u32 =
    (TCP_SYN_COOKIE_MAX_AGE_MS / TCP_SYN_COOKIE_TIME_GRANULARITY_MS) as u32;

// ============================================================================
// Window Scaling Constants (RFC 7323)
// ============================================================================

/// Maximum window scale shift factor per RFC 7323.
/// Scale factor of 14 allows windows up to 1GB (65535 << 14).
pub const TCP_MAX_WINDOW_SCALE: u8 = 14;

/// Maximum scaled window size in bytes.
/// This is the largest receive window we can advertise (65535 << 14).
pub const TCP_MAX_SCALED_WINDOW: u32 = (u16::MAX as u32) << TCP_MAX_WINDOW_SCALE;

/// Default receive buffer size in bytes (256 KB).
/// This is larger than 64KB to make window scaling worthwhile.
/// Provides good throughput on typical networks.
pub const TCP_DEFAULT_RCV_WINDOW_BYTES: u32 = 256 * 1024;

/// Maximum retransmission attempts before giving up
pub const TCP_MAX_RETRIES: u8 = 15;

/// Initial retransmission timeout in milliseconds
pub const TCP_INITIAL_RTO_MS: u64 = 1000;

/// Minimum retransmission timeout in milliseconds (Linux `TCP_RTO_MIN = HZ / 5`).
///
/// Initial SYN RTO still starts at `TCP_INITIAL_RTO_MS` (1000 ms per RFC 6298 §2.1),
/// while established connections with measured RTTs recover from packet loss in
/// 200 ms instead of stalling for a full second.
pub const TCP_MIN_RTO_MS: u64 = 200;

/// Maximum retransmission timeout in milliseconds
pub const TCP_MAX_RTO_MS: u64 = 120_000;

/// TIME-WAIT duration (2*MSL = 2*60 seconds per RFC 793)
pub const TCP_TIME_WAIT_MS: u64 = 120_000;

/// FIN_WAIT_2 idle timeout (60 seconds).
///
/// RFC 793 does not specify a timeout for FIN_WAIT_2, but without one, connections
/// can remain in this state indefinitely if the peer never sends FIN. This creates
/// a resource exhaustion vulnerability where an attacker can:
/// 1. Establish many connections
/// 2. Send FIN and receive our FIN-ACK (we move to FIN_WAIT_2)
/// 3. Never send their FIN, leaking our TCB resources forever
///
/// Linux uses tcp_fin_timeout sysctl (default 60 seconds) to bound this state.
/// We follow the same approach for consistency and security.
pub const TCP_FIN_WAIT_2_TIMEOUT_MS: u64 = 60_000;

/// SYN timeout for half-open connections in SYN queue.
///
/// Half-open connections (SYN received, SYN-ACK sent, awaiting final ACK) are
/// evicted from the SYN queue after this timeout to prevent SYN flood attacks
/// from exhausting listener resources.
///
/// 30 seconds is a reasonable balance:
/// - Long enough for legitimate slow connections (high-latency, packet loss)
/// - Short enough to recover from SYN flood attacks within minutes
///
/// Reference: Linux uses tcp_synack_retries (default 5) * exponential backoff,
/// resulting in ~63 seconds total. We use a simpler fixed timeout.
pub const TCP_SYN_TIMEOUT_MS: u64 = 30_000;

/// FIN retransmission timeout floor (RFC 6298 style, reuse RTO baseline)
pub const TCP_FIN_TIMEOUT_MS: u64 = TCP_INITIAL_RTO_MS;

/// Maximum FIN retransmission attempts before giving up
pub const TCP_MAX_FIN_RETRIES: u8 = 5;

/// Maximum SYN backlog per listening socket (Linux `net.ipv4.tcp_max_syn_backlog` / `somaxconn`).
pub const TCP_MAX_SYN_BACKLOG: usize = 4096;

/// Maximum pending connections per listening socket (Linux `net.core.somaxconn` = 4096).
pub const TCP_MAX_ACCEPT_BACKLOG: usize = 4096;

/// Maximum active TCP connections (all states) to prevent resource exhaustion
pub const TCP_MAX_ACTIVE_CONNECTIONS: usize = 4096;

/// Maximum TCP send size (bounds kernel allocations).
/// Limits per-send payload to 64KB to align with default receive window.
/// Enforced in tcp_send() to protect all send paths from OOM DoS.
pub const TCP_MAX_SEND_SIZE: usize = 64 * 1024;

/// Maximum per-connection buffered TX bytes (4 MB).
///
/// Bounds total memory usage of `send_buffer` per TCP socket. Prevents a sustained
/// sender (especially with peer-controlled large window or delayed ACKs) from growing
/// the buffer without bound. Also bounds worst-case CPU cost of ACK/SACK processing
/// since those iterate the buffer.
pub const TCP_MAX_SEND_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Explicit per-connection receive buffer cap (256 KB).
///
/// Matches TCP_DEFAULT_RCV_WINDOW_BYTES. The receive window already prevents
/// remote peers from sending more than rcv_wnd bytes, but this constant
/// provides defense-in-depth against OOO drain extending the buffer beyond
/// the advertised window (e.g. after window shrink).
pub const TCP_MAX_RECV_BUFFER_BYTES: usize = 6 * 1024 * 1024;

// ============================================================================
// Congestion Control Constants (RFC 5681)
// ============================================================================

/// Initial slow-start threshold.
///
/// Set to a large value initially; will be reduced on congestion events.
/// 64KB aligns with the default receive window.
pub const TCP_INITIAL_SSTHRESH: u32 = 64 * 1024;

/// Compute the initial congestion window per RFC 6928 (Linux default IW10).
///
/// IW = min(10*SMSS, max(2*SMSS, 14600 bytes))
///
/// Allows up to 10 Ethernet segments (~14.6 KiB) on the first RTT (matching
/// modern Linux/TLS handshakes) while keeping loopback MSS (`16 KiB`) at 2*SMSS.
#[inline]
pub fn initial_cwnd(smss: u16) -> u32 {
    let smss = smss as u32;
    let ten_smss = smss.saturating_mul(10);
    let two_smss = smss.saturating_mul(2);
    core::cmp::min(ten_smss, core::cmp::max(two_smss, 14_600))
}

// ============================================================================
// TCP Flags
// ============================================================================

/// FIN flag - sender has finished sending
pub const TCP_FLAG_FIN: u8 = 0x01;
/// SYN flag - synchronize sequence numbers
pub const TCP_FLAG_SYN: u8 = 0x02;
/// RST flag - reset the connection
pub const TCP_FLAG_RST: u8 = 0x04;
/// PSH flag - push function
pub const TCP_FLAG_PSH: u8 = 0x08;
/// ACK flag - acknowledgment field is significant
pub const TCP_FLAG_ACK: u8 = 0x10;
/// URG flag - urgent pointer field is significant
pub const TCP_FLAG_URG: u8 = 0x20;
/// ECE flag - ECN-Echo (RFC 3168)
pub const TCP_FLAG_ECE: u8 = 0x40;
/// CWR flag - Congestion Window Reduced (RFC 3168)
pub const TCP_FLAG_CWR: u8 = 0x80;

// ============================================================================
// TCP State Machine
// ============================================================================

/// TCP connection state per RFC 793
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpState {
    /// No connection state at all
    Closed,
    /// Waiting for a connection request from any remote TCP
    Listen,
    /// Waiting for a matching connection request after having sent one
    SynSent,
    /// Waiting for confirming connection request acknowledgment
    SynReceived,
    /// Open connection, data can be exchanged
    Established,
    /// Waiting for a connection termination request from remote TCP
    /// (after local close)
    FinWait1,
    /// Waiting for a connection termination request from remote TCP
    FinWait2,
    /// Waiting for a connection termination request from local user
    CloseWait,
    /// Waiting for connection termination request acknowledgment from remote TCP
    Closing,
    /// Waiting for acknowledgment of connection termination request
    LastAck,
    /// Waiting for enough time to pass to be sure remote TCP received
    /// acknowledgment of its connection termination request
    TimeWait,
}

impl TcpState {
    /// Check if the connection is in an established or semi-established state
    pub fn can_send(&self) -> bool {
        matches!(self, TcpState::Established | TcpState::CloseWait)
    }

    /// Check if the connection can receive data
    ///
    /// Include CloseWait — the receive buffer may still contain
    /// data buffered before the peer's FIN.  POSIX requires recv() to drain
    /// the buffer and then return 0 (EOF) in CLOSE_WAIT.
    pub fn can_receive(&self) -> bool {
        matches!(
            self,
            TcpState::Established | TcpState::FinWait1 | TcpState::FinWait2 | TcpState::CloseWait
        )
    }

    /// Check if the connection is closed or closing
    pub fn is_closed(&self) -> bool {
        matches!(self, TcpState::Closed | TcpState::TimeWait)
    }

    /// Check if the connection is synchronized (after handshake)
    pub fn is_synchronized(&self) -> bool {
        !matches!(
            self,
            TcpState::Closed | TcpState::Listen | TcpState::SynSent | TcpState::SynReceived
        )
    }
}

// ============================================================================
// Congestion Control State Machine (RFC 5681)
// ============================================================================

/// Congestion control state per RFC 5681.
///
/// TCP congestion control operates in one of three phases:
/// - Slow Start: Exponential growth of cwnd until ssthresh is reached
/// - Congestion Avoidance: Linear growth after ssthresh
/// - Fast Recovery: Entered after triple duplicate ACK
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpCongestionState {
    /// Exponential cwnd growth (cwnd < ssthresh).
    ///
    /// On each ACK: cwnd += min(N, SMSS) where N is newly acked bytes.
    SlowStart,

    /// Linear cwnd growth (cwnd >= ssthresh).
    ///
    /// On each ACK: cwnd += SMSS * SMSS / cwnd (approximately 1 MSS per RTT).
    CongestionAvoidance,

    /// Fast recovery after triple duplicate ACK (RFC 5681 Section 3.2).
    ///
    /// ssthresh = max(FlightSize/2, 2*SMSS)
    /// cwnd = ssthresh + 3*SMSS (inflate for segments in flight)
    /// Retransmit the first unacked segment.
    FastRecovery,
}

impl Default for TcpCongestionState {
    fn default() -> Self {
        Self::SlowStart
    }
}

/// Result of ACK processing for congestion control decisions.
#[derive(Debug, Default, Clone, Copy)]
pub struct AckUpdate {
    /// Number of newly acknowledged bytes (0 for duplicate ACK).
    pub newly_acked: u32,
    /// True if this ACK did not advance snd_una (duplicate ACK).
    pub duplicate: bool,
}

/// Maximum length of a Linux `TCP_CONGESTION` algorithm name (including NUL).
pub const TCP_CA_NAME_MAX: usize = 16;

/// Upper bound on TCP congestion window (16 MiB) to keep arithmetic bounded.
pub const TCP_MAX_CWND_BYTES: u32 = 16 * 1024 * 1024;

/// Wire size of an aligned TCP Timestamps option (`NOP + NOP + TSopt(10)`).
pub const TCP_TIMESTAMP_OPT_ALIGNED_LEN: usize = 12;

/// PAWS idle validity window (24 days in milliseconds, per RFC 7323 §5.2).
pub const TCP_PAWS_IDLE_MS: u64 = 24 * 86_400 * 1000;

/// Maximum SACK blocks that fit alongside an aligned 12-byte Timestamps option
/// (`12 + 2 NOP + 2 hdr + 3 * 8 = 40 <= 40`).
pub const TCP_SACK_MAX_BLOCKS_WITH_TS: usize = 3;

/// Pluggable TCP congestion control algorithm selector (`TCP_CONGESTION`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpCongestionAlgorithm {
    /// Classic NewReno (RFC 5681 / RFC 6582).
    Reno = 0,
    /// CUBIC congestion control (RFC 8312; Linux default).
    Cubic = 1,
    /// Bottleneck Bandwidth and Round-trip propagation time (BBRv1).
    Bbr = 2,
}

impl TcpCongestionAlgorithm {
    /// Parse a Linux `TCP_CONGESTION` algorithm name (NUL-terminated or raw).
    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim_end_matches('\0');
        match trimmed {
            "reno" => Some(Self::Reno),
            "cubic" => Some(Self::Cubic),
            "bbr" => Some(Self::Bbr),
            _ => None,
        }
    }

    /// Return the canonical Linux `TCP_CONGESTION` algorithm name.
    pub const fn as_name(self) -> &'static str {
        match self {
            Self::Reno => "reno",
            Self::Cubic => "cubic",
            Self::Bbr => "bbr",
        }
    }

    /// Convert from raw atomic representation (defaults to CUBIC on unknown value).
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Reno,
            1 => Self::Cubic,
            2 => Self::Bbr,
            _ => Self::Cubic,
        }
    }

    /// Convert to raw atomic representation.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// System-wide default TCP congestion control algorithm (CUBIC, matching Linux).
static DEFAULT_CONGESTION_ALGORITHM: AtomicU8 = AtomicU8::new(TcpCongestionAlgorithm::Cubic as u8);

/// Read the system-wide default TCP congestion control algorithm.
#[inline]
pub fn default_congestion_algorithm() -> TcpCongestionAlgorithm {
    TcpCongestionAlgorithm::from_u8(DEFAULT_CONGESTION_ALGORITHM.load(Ordering::Relaxed))
}

/// Set the system-wide default TCP congestion control algorithm for new connections.
#[inline]
pub fn set_default_congestion_algorithm(algo: TcpCongestionAlgorithm) {
    DEFAULT_CONGESTION_ALGORITHM.store(algo.as_u8(), Ordering::Relaxed);
}

/// Per-connection CUBIC congestion control state (RFC 8312).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubicState {
    /// Window size (in MSS segments) just prior to the last congestion event.
    pub w_max_segs: u32,
    /// Previous `w_max_segs` used for RFC 8312 §4.6 fast convergence.
    pub w_last_max_segs: u32,
    /// Monotonic timestamp (ms) when the current congestion avoidance epoch started.
    pub epoch_start_ms: u64,
    /// Origin window point (in MSS segments) for the cubic curve.
    pub origin_point_segs: u32,
    /// Cubic inflection time `K` in milliseconds.
    pub k_ms: u64,
}

/// BBR congestion control operating mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BbrMode {
    /// Exponential startup probing to discover bottleneck bandwidth.
    #[default]
    Startup = 0,
    /// Drain the startup queue down to BDP.
    Drain = 1,
    /// Steady-state cyclic bandwidth probing (8-phase pacing gain cycle).
    ProbeBw = 2,
    /// Periodic 200ms minimum-RTT probe (cwnd = 4*MSS).
    ProbeRtt = 3,
}

/// Per-connection BBR congestion control state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BbrState {
    /// Current BBR state machine phase.
    pub mode: BbrMode,
    /// Estimated bottleneck bandwidth in bytes per second.
    pub btl_bw_bps: u64,
    /// Minimum observed round-trip propagation time in microseconds (0 = unset).
    pub rt_prop_us: u64,
    /// Timestamp (ms) when `rt_prop_us` was last refreshed.
    pub rt_prop_stamp_ms: u64,
    /// Timestamp (ms) when the current `ProbeRtt` dwell finishes (0 = pending).
    pub probe_rtt_done_ms: u64,
    /// Cumulative delivered bytes.
    pub delivered_bytes: u64,
    /// Start timestamp (ms) of the current delivery-rate sample window.
    pub rate_window_start_ms: u64,
    /// Bytes delivered within the current delivery-rate sample window.
    pub rate_window_bytes: u64,
    /// Fixed-point pacing gain (denominator = 256).
    pub pacing_gain_num: u16,
    /// Fixed-point cwnd gain (denominator = 256).
    pub cwnd_gain_num: u16,
    /// Current ProbeBW gain cycle index (`0..8`).
    pub cycle_idx: u8,
    /// Timestamp (ms) when the current ProbeBW cycle phase began.
    pub cycle_stamp_ms: u64,
    /// Peak bandwidth observed during Startup for full-pipe detection.
    pub full_bw_bps: u64,
    /// Consecutive Startup rounds with <25% bandwidth increase.
    pub full_bw_count: u8,
    /// Computed target pacing rate in bytes per second.
    pub pacing_rate_bps: u64,
}

impl Default for BbrState {
    fn default() -> Self {
        Self::new()
    }
}

impl BbrState {
    /// Fixed-point gain scale denominator (1.0 == 256).
    pub const GAIN_UNIT: u16 = 256;
    /// Startup pacing gain (~2.89x = 2/ln(2)).
    pub const STARTUP_PACING_GAIN: u16 = 739;
    /// Drain pacing gain (~0.35x = ln(2)/2).
    pub const DRAIN_PACING_GAIN: u16 = 89;
    /// Startup/Drain/ProbeBW cwnd gain (2.0x).
    pub const HIGH_CWND_GAIN: u16 = 512;
    /// 8-phase ProbeBW pacing gain cycle: [1.25, 0.75, 1, 1, 1, 1, 1, 1].
    pub const PROBE_BW_GAINS: [u16; 8] = [320, 192, 256, 256, 256, 256, 256, 256];
    /// Minimum RTT expiry interval before entering `ProbeRtt` (10 seconds).
    pub const RT_PROP_FILTER_MS: u64 = 10_000;
    /// Dwell duration in `ProbeRtt` (200 ms).
    pub const PROBE_RTT_DURATION_MS: u64 = 200;

    /// Construct fresh Startup BBR state.
    pub const fn new() -> Self {
        Self {
            mode: BbrMode::Startup,
            btl_bw_bps: 0,
            rt_prop_us: 0,
            rt_prop_stamp_ms: 0,
            probe_rtt_done_ms: 0,
            delivered_bytes: 0,
            rate_window_start_ms: 0,
            rate_window_bytes: 0,
            pacing_gain_num: Self::STARTUP_PACING_GAIN,
            cwnd_gain_num: Self::HIGH_CWND_GAIN,
            cycle_idx: 0,
            cycle_stamp_ms: 0,
            full_bw_bps: 0,
            full_bw_count: 0,
            pacing_rate_bps: 0,
        }
    }
}

/// Algorithm-specific per-connection congestion control data (`Copy`, zero heap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpCongestionData {
    Reno,
    Cubic(CubicState),
    Bbr(BbrState),
}

impl TcpCongestionData {
    /// Construct initial per-algorithm state for the selected algorithm.
    pub const fn for_algorithm(algo: TcpCongestionAlgorithm) -> Self {
        match algo {
            TcpCongestionAlgorithm::Reno => Self::Reno,
            TcpCongestionAlgorithm::Cubic => Self::Cubic(CubicState {
                w_max_segs: 0,
                w_last_max_segs: 0,
                epoch_start_ms: 0,
                origin_point_segs: 0,
                k_ms: 0,
            }),
            TcpCongestionAlgorithm::Bbr => Self::Bbr(BbrState::new()),
        }
    }

    /// Return the active congestion control algorithm discriminant.
    pub const fn algorithm(&self) -> TcpCongestionAlgorithm {
        match self {
            Self::Reno => TcpCongestionAlgorithm::Reno,
            Self::Cubic(_) => TcpCongestionAlgorithm::Cubic,
            Self::Bbr(_) => TcpCongestionAlgorithm::Bbr,
        }
    }
}

/// Exact floor integer cube root for `u64` (used by CUBIC `K` computation).
#[inline]
pub fn integer_cbrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo: u64 = 1;
    let mut hi: u64 = core::cmp::min(n, 2_642_245); // floor(cbrt(u64::MAX))
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cube = (mid as u128) * (mid as u128) * (mid as u128);
        if cube <= n as u128 {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    hi
}

/// Wraparound-safe 32-bit TCP timestamp comparison (`a < b`, RFC 7323 §5.2).
#[inline]
pub fn ts_lt(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) < 0
}

/// Wraparound-safe 32-bit TCP timestamp comparison (`a >= b`, RFC 7323 §5.2).
#[inline]
pub fn ts_ge(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// Actions that congestion control may request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CongestionAction {
    /// No immediate transmission change needed.
    None,
    /// Trigger fast retransmit of the first unacknowledged segment.
    FastRetransmit,
    /// RFC 3042 Limited Transmit - request sending new data on early dup ACKs.
    ///
    /// On the first or second duplicate ACK (before fast retransmit threshold),
    /// if FlightSize + SMSS <= cwnd + 2*SMSS, send one new segment to help
    /// drive fast retransmit on small-window connections.
    LimitedTransmit,
    /// Retransmit next unacknowledged segment after partial ACK (NewReno).
    ///
    /// NewReno partial ACK handling - stay in fast recovery and
    /// retransmit the next unacked segment instead of exiting FR.
    RetransmitNext,
}

// ============================================================================
// TCP Header
// ============================================================================

/// Parsed TCP header
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpHeader {
    /// Source port
    pub src_port: u16,
    /// Destination port
    pub dst_port: u16,
    /// Sequence number
    pub seq_num: u32,
    /// Acknowledgment number (valid if ACK flag set)
    pub ack_num: u32,
    /// Data offset in 32-bit words (5-15)
    pub data_offset: u8,
    /// Reserved bits (must be zero)
    pub reserved: u8,
    /// Control flags (FIN, SYN, RST, PSH, ACK, URG, ECE, CWR)
    pub flags: u8,
    /// Receive window size
    pub window: u16,
    /// Checksum
    pub checksum: u16,
    /// Urgent pointer (valid if URG flag set)
    pub urgent_ptr: u16,
}

impl TcpHeader {
    /// Create a new TCP header with the given parameters
    pub fn new(
        src_port: u16,
        dst_port: u16,
        seq_num: u32,
        ack_num: u32,
        flags: u8,
        window: u16,
    ) -> Self {
        Self {
            src_port,
            dst_port,
            seq_num,
            ack_num,
            data_offset: 5, // No options, 20 bytes
            reserved: 0,
            flags,
            window,
            checksum: 0,
            urgent_ptr: 0,
        }
    }

    /// Get the header length in bytes
    pub fn header_len(&self) -> usize {
        (self.data_offset as usize) * 4
    }

    /// Check if SYN flag is set
    pub fn is_syn(&self) -> bool {
        self.flags & TCP_FLAG_SYN != 0
    }

    /// Check if ACK flag is set
    pub fn is_ack(&self) -> bool {
        self.flags & TCP_FLAG_ACK != 0
    }

    /// Check if FIN flag is set
    pub fn is_fin(&self) -> bool {
        self.flags & TCP_FLAG_FIN != 0
    }

    /// Check if RST flag is set
    pub fn is_rst(&self) -> bool {
        self.flags & TCP_FLAG_RST != 0
    }

    /// Check if PSH flag is set
    pub fn is_psh(&self) -> bool {
        self.flags & TCP_FLAG_PSH != 0
    }

    /// Serialize header to bytes (without checksum)
    pub fn to_bytes(&self) -> [u8; TCP_HEADER_MIN_LEN] {
        let mut bytes = [0u8; TCP_HEADER_MIN_LEN];
        bytes[0..2].copy_from_slice(&self.src_port.to_be_bytes());
        bytes[2..4].copy_from_slice(&self.dst_port.to_be_bytes());
        bytes[4..8].copy_from_slice(&self.seq_num.to_be_bytes());
        bytes[8..12].copy_from_slice(&self.ack_num.to_be_bytes());
        // Data offset (4 bits) + reserved (4 bits)
        bytes[12] = (self.data_offset << 4) | (self.reserved & 0x0F);
        bytes[13] = self.flags;
        bytes[14..16].copy_from_slice(&self.window.to_be_bytes());
        bytes[16..18].copy_from_slice(&self.checksum.to_be_bytes());
        bytes[18..20].copy_from_slice(&self.urgent_ptr.to_be_bytes());
        bytes
    }
}

// ============================================================================
// TCP Options
// ============================================================================

/// Maximum number of SACK blocks in a single TCP option (RFC 2018).
///
/// Each block is 8 bytes (left_edge + right_edge). With 40 bytes of option
/// space and kind(1) + length(1) overhead, at most 4 blocks fit without
/// other variable-length options. We cap at 4 to avoid heap allocation
/// in the RX hot path.
pub const TCP_SACK_MAX_BLOCKS: usize = 4;

/// A single SACK block representing a contiguous range of received bytes.
///
/// Per RFC 2018, each block describes bytes `[left_edge, right_edge)` that
/// have been received out of order. `left_edge` is the first sequence number
/// of the block; `right_edge` is the sequence number immediately following
/// the last byte in the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SackBlock {
    /// First sequence number of the contiguous block
    pub left_edge: u32,
    /// Sequence number immediately past the last byte in the block
    pub right_edge: u32,
}

/// Allocation-free bounded SACK block collection.
///
/// REVIEW FIX: wire-controlled SACK parsing and scoreboard scratch
/// never need heap storage: the TCP option space can encode at most four
/// blocks. Keeping the exact protocol maximum inline eliminates both retained
/// and transient attacker-driven allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SackBlocks {
    blocks: [SackBlock; TCP_SACK_MAX_BLOCKS],
    len: u8,
}

impl SackBlocks {
    /// Create an empty bounded collection.
    pub const fn new() -> Self {
        Self {
            blocks: [SackBlock {
                left_edge: 0,
                right_edge: 0,
            }; TCP_SACK_MAX_BLOCKS],
            len: 0,
        }
    }

    /// Number of present blocks.
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether no blocks are present.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the initialized prefix.
    pub fn as_slice(&self) -> &[SackBlock] {
        &self.blocks[..self.len()]
    }

    /// Append one block if protocol capacity remains.
    pub fn push(&mut self, block: SackBlock) -> bool {
        let index = self.len();
        if index >= TCP_SACK_MAX_BLOCKS {
            return false;
        }
        self.blocks[index] = block;
        self.len += 1;
        true
    }

    /// Iterate initialized blocks.
    pub fn iter(&self) -> core::slice::Iter<'_, SackBlock> {
        self.as_slice().iter()
    }
}

impl Default for SackBlocks {
    fn default() -> Self {
        Self::new()
    }
}

impl core::ops::Deref for SackBlocks {
    type Target = [SackBlock];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// TCP option kinds
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TcpOptionKind {
    /// End of option list
    EndOfList,
    /// No-operation (padding)
    Nop,
    /// Maximum Segment Size
    Mss(u16),
    /// Window Scale (RFC 7323)
    WindowScale(u8),
    /// Selective Acknowledgment Permitted (RFC 2018)
    SackPermitted,
    /// Selective Acknowledgment blocks (RFC 2018, kind=5)
    Sack(SackBlocks),
    /// Timestamps (RFC 7323)
    Timestamps { ts_val: u32, ts_ecr: u32 },
    /// TCP Fast Open (RFC 7413, kind=34). `len == 0` is a cookie request (2 bytes);
    /// `len in 4..=16` (even) carries a cookie (`2 + len` bytes on the wire).
    FastOpen { cookie: [u8; 16], len: u8 },
    /// Unknown option
    Unknown { kind: u8, len: u8 },
}

/// Parsed TCP options
#[derive(Debug, Clone, Default)]
pub struct TcpOptions {
    /// Maximum Segment Size (clamped to RFC 879 floor of 536 bytes for stream pacing)
    pub mss: Option<u16>,
    /// Unclamped wire MSS value advertised by the peer (used by RFC 7413 §4.1.3 TFO cache)
    pub raw_mss: Option<u16>,
    /// Window Scale factor
    pub window_scale: Option<u8>,
    /// SACK permitted (kind=4, SYN/SYN-ACK only)
    pub sack_permitted: bool,
    /// SACK blocks (kind=5, data segments and ACKs)
    pub sack_blocks: SackBlocks,
    /// Timestamps
    pub timestamps: Option<(u32, u32)>,
    /// TCP Fast Open option (kind=34): `Some((cookie_bytes, cookie_len))` where
    /// `cookie_len == 0` indicates a TFO cookie request and `4..=16` (even) is a cookie.
    pub fastopen: Option<([u8; 16], u8)>,
}

// ============================================================================
// TCP Option Serialization
// ============================================================================

/// Serialize a single TCP option to bytes.
///
/// Returns the raw bytes for the option, including kind and length fields
/// where applicable. Single-byte options (End, NOP) return just the kind byte.
///
#[inline]
fn tcp_option_wire_len(option: &TcpOptionKind) -> usize {
    match option {
        TcpOptionKind::EndOfList | TcpOptionKind::Nop => 1,
        TcpOptionKind::Mss(_) => 4,
        TcpOptionKind::WindowScale(_) => 3,
        TcpOptionKind::SackPermitted => 2,
        TcpOptionKind::Sack(blocks) => 2 + 8 * blocks.len().min(TCP_SACK_MAX_BLOCKS),
        TcpOptionKind::Timestamps { .. } => 10,
        TcpOptionKind::FastOpen { len, .. } => {
            let clen = usize::from((*len).min(16));
            2 + clen
        }
        TcpOptionKind::Unknown { len, .. } => usize::from((*len).max(2)),
    }
}

fn write_tcp_option(option: &TcpOptionKind, output: &mut [u8]) -> usize {
    let len = tcp_option_wire_len(option);
    debug_assert!(output.len() >= len);
    match option {
        TcpOptionKind::EndOfList => output[0] = 0,
        TcpOptionKind::Nop => output[0] = 1,
        TcpOptionKind::Mss(mss) => {
            output[0..2].copy_from_slice(&[2, 4]);
            output[2..4].copy_from_slice(&mss.to_be_bytes());
        }
        TcpOptionKind::WindowScale(scale) => output[0..3].copy_from_slice(&[3, 3, *scale]),
        TcpOptionKind::SackPermitted => output[0..2].copy_from_slice(&[4, 2]),
        TcpOptionKind::Sack(blocks) => {
            output[0] = 5;
            output[1] = len as u8;
            let mut offset = 2;
            for block in blocks.iter().take(TCP_SACK_MAX_BLOCKS) {
                output[offset..offset + 4].copy_from_slice(&block.left_edge.to_be_bytes());
                output[offset + 4..offset + 8].copy_from_slice(&block.right_edge.to_be_bytes());
                offset += 8;
            }
        }
        TcpOptionKind::Timestamps { ts_val, ts_ecr } => {
            output[0..2].copy_from_slice(&[8, 10]);
            output[2..6].copy_from_slice(&ts_val.to_be_bytes());
            output[6..10].copy_from_slice(&ts_ecr.to_be_bytes());
        }
        TcpOptionKind::FastOpen { cookie, len: clen } => {
            let n = usize::from((*clen).min(16));
            output[0] = TCP_OPT_FASTOPEN;
            output[1] = (2 + n) as u8;
            if n > 0 {
                output[2..2 + n].copy_from_slice(&cookie[..n]);
            }
        }
        TcpOptionKind::Unknown { kind, .. } => {
            output[..len].fill(0);
            output[0] = *kind;
            output[1] = len as u8;
        }
    }
    len
}

/// One option serialization owns an admitted wire allocation for
/// its complete lifetime. No intermediate uncharged `Vec` is constructed.
pub fn serialize_tcp_option(option: &TcpOptionKind) -> WirePacket {
    let len = tcp_option_wire_len(option);
    let mut bytes = match WirePacket::try_zeroed(len) {
        Ok(bytes) => bytes,
        Err(_) => return WirePacket::new(),
    };
    write_tcp_option(option, bytes.as_mut_slice());
    bytes
}

/// Serialize a slice of TCP options with padding to 32-bit boundary.
///
/// This function:
/// 1. Serializes each option in order
/// 2. Appends End-of-List marker if not already present
/// 3. Pads with NOP (0x00) bytes to ensure 32-bit alignment
///
/// Returns an empty packet if no options are provided (no padding needed for
/// the minimal header), or if aggregate admission rejects the allocation.
///
/// TCP options are bounded by TCP_HEADER_MAX_LEN (60) minus the
/// minimum header (20), leaving at most 40 bytes of option space.
///
/// Safety guarantees:
/// - The complete bounded option block is serialized into a 40-byte stack
///   scratch buffer, so serialization performs no heap growth.
/// - Every option is length-checked against the remaining option space before
///   it is written; EOL and alignment padding remain within the same bound.
/// - The public serializer performs one admitted final allocation and returns
///   an empty packet if aggregate admission or allocation fails.
fn serialize_tcp_options_into(options: &[TcpOptionKind], output: &mut [u8; 40]) -> usize {
    if options.is_empty() {
        return 0;
    }

    let max_opts = TCP_HEADER_MAX_LEN - TCP_HEADER_MIN_LEN;
    let mut used = 0usize;
    let mut has_end = false;

    for opt in options {
        let option_len = tcp_option_wire_len(opt);
        let Some(end) = used.checked_add(option_len) else {
            break;
        };
        if end > max_opts {
            break;
        }
        write_tcp_option(opt, &mut output[used..end]);
        used = end;

        if matches!(opt, TcpOptionKind::EndOfList) {
            has_end = true;
            break;
        }
    }

    // Append End-of-List only when options are not already 32-bit aligned
    // (RFC 793 §3.1). Skipping redundant EOL on aligned blocks keeps
    // `[Nop, Nop, Timestamps]` at its exact 12-byte wire size.
    if !has_end && (used & 3) != 0 && used < max_opts {
        output[used] = 0;
        used += 1;
    }

    let padded = (used + 3) & !3;
    output[used..padded].fill(0);
    padded
}

pub fn serialize_tcp_options(options: &[TcpOptionKind]) -> WirePacket {
    let mut scratch = [0u8; TCP_HEADER_MAX_LEN - TCP_HEADER_MIN_LEN];
    let len = serialize_tcp_options_into(options, &mut scratch);
    if len == 0 {
        return WirePacket::new();
    }
    WirePacket::try_copy_from_slice(&scratch[..len]).unwrap_or_default()
}

// ============================================================================
// TCP Control Block (TCB)
// ============================================================================

/// 4-tuple connection key
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TcpConnKey {
    /// Local IP address
    pub local_ip: Ipv4Addr,
    /// Local port
    pub local_port: u16,
    /// Remote IP address
    pub remote_ip: Ipv4Addr,
    /// Remote port
    pub remote_port: u16,
}

impl TcpConnKey {
    /// Create a new connection key
    pub fn new(local_ip: Ipv4Addr, local_port: u16, remote_ip: Ipv4Addr, remote_port: u16) -> Self {
        Self {
            local_ip,
            local_port,
            remote_ip,
            remote_port,
        }
    }

    /// Create the reverse key (for matching incoming packets)
    pub fn reverse(&self) -> Self {
        Self {
            local_ip: self.remote_ip,
            local_port: self.remote_port,
            remote_ip: self.local_ip,
            remote_port: self.local_port,
        }
    }
}

/// Provisional SYN-SENT transition committed only after the generated TCP
/// response has passed egress policy and entered the device queue.
///
/// REVIEW FIX: the receive path may prepare the final ACK or a
/// simultaneous-open SYN-ACK, but it must not report `Established`/`SynReceived`
/// to socket observers while that response can still be dropped. Retransmitted
/// peer handshakes may safely replace this plain, allocation-free snapshot.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingHandshakeCommit {
    pub response_flags: u8,
    pub response_seq: u32,
    pub response_ack: u32,
    pub target_state: TcpState,
    pub irs: u32,
    pub rcv_nxt: u32,
    pub ack_to_apply: Option<(u32, u64)>,
    pub snd_wscale: u8,
    pub wscale_received: bool,
    pub sack_received: bool,
    pub ts_enabled: bool,
    pub ts_recent: u32,
    pub ts_recent_age_ms: u64,
    pub last_ack_sent: u32,
    pub snd_mss: u16,
    /// Unclamped wire MSS advertised by the peer in SYN-ACK (RFC 6691 §2),
    /// preserved so retransmits of unsplit TFO data never exceed raw peer MSS.
    pub wire_snd_mss: u16,
    pub cwnd: u32,
    pub snd_wnd: u32,
    pub snd_wl1: u32,
    pub snd_wl2: Option<u32>,
    pub rcv_wnd: u32,
    pub wake_connect: bool,
    /// Number of unacknowledged TFO SYN payload bytes already retransmitted inline
    /// in the 3rd handshake ACK (RFC 7413 §4.2.2).
    pub tfo_retransmitted_len: u16,
}

/// TCP Control Block - per-connection state
pub struct TcpControlBlock {
    /// Connection state
    pub state: TcpState,

    /// Connection key (4-tuple)
    pub key: TcpConnKey,

    // === Send Sequence Space (RFC 793 Section 3.2) ===
    /// Initial Send Sequence Number
    pub iss: u32,
    /// Send Unacknowledged - oldest unacknowledged sequence number
    pub snd_una: u32,
    /// Send Next - next sequence number to send
    pub snd_nxt: u32,
    /// Send Window - send window size
    pub snd_wnd: u32,
    /// Segment sequence number used for last window update
    pub snd_wl1: u32,
    /// Segment acknowledgment number used for last window update
    pub snd_wl2: u32,

    // === Congestion Control (RFC 5681) ===
    /// Congestion window in bytes.
    ///
    /// Limits the amount of data that can be in flight (unacknowledged).
    /// Initialized to IW = min(4*MSS, max(2*MSS, 4380)).
    pub cwnd: u32,
    /// Slow-start threshold in bytes.
    ///
    /// When cwnd < ssthresh: slow start (exponential growth).
    /// When cwnd >= ssthresh: congestion avoidance (linear growth).
    pub ssthresh: u32,
    /// Duplicate ACK counter for fast retransmit detection.
    ///
    /// Incremented on each duplicate ACK; reset on new data ACK.
    /// Fast retransmit triggered when dup_ack_count reaches 3.
    pub dup_ack_count: u8,
    /// Current congestion control state.
    pub congestion_state: TcpCongestionState,
    /// Pluggable per-connection congestion control algorithm and state.
    pub congestion_data: TcpCongestionData,
    /// Recovery point for NewReno partial ACK handling.
    ///
    /// Set to snd_nxt when entering fast recovery. A full ACK (ack >= recover)
    /// exits fast recovery; a partial ACK (ack < recover) triggers retransmit
    /// of the next unacked segment while staying in fast recovery.
    pub recover: u32,

    // === Receive Sequence Space ===
    /// Initial Receive Sequence Number
    pub irs: u32,
    /// Receive Next - next sequence number expected
    pub rcv_nxt: u32,
    /// Receive Window - receive window size
    pub rcv_wnd: u32,
    /// Rightmost receive sequence edge previously advertised to the peer
    /// (`rcv_nxt + decoded_win`). Enforces RFC 793 §3.7 / Linux `tcp_select_window`
    /// right-edge monotonicity so out-of-order segments never shrink `win` on
    /// duplicate ACKs and break peer RFC 5681 Fast Retransmit.
    pub rcv_adv: Option<u32>,

    // === Segment Size ===
    /// Maximum Segment Size for sending
    pub snd_mss: u16,
    /// Maximum Segment Size for receiving
    pub rcv_mss: u16,

    // === Window Scaling (RFC 7323) ===
    /// Send window scale factor (shift count for peer's advertised window).
    /// Applied when decoding peer's window advertisements.
    pub snd_wscale: u8,
    /// Receive window scale factor (shift count for our advertised window).
    /// Applied when encoding our window advertisements.
    pub rcv_wscale: u8,
    /// True if we sent Window Scale option in our SYN/SYN-ACK.
    pub wscale_requested: bool,
    /// True if peer sent Window Scale option in their SYN/SYN-ACK.
    pub wscale_received: bool,

    // === SACK (RFC 2018 / RFC 6675) ===
    /// True if we sent SACK-Permitted in our SYN/SYN-ACK.
    pub sack_requested: bool,
    /// True if peer sent SACK-Permitted in their SYN/SYN-ACK.
    pub sack_received: bool,
    /// Highest SACKed sequence number seen from peer (for RFC 6675 loss detection).
    pub highest_sacked: u32,
    /// Number of bytes currently buffered in the OOO queue (for window accounting).
    pub ooo_bytes: u32,

    // === Timestamps / PAWS / RTTM (RFC 7323) ===
    /// True if we sent TSopt in our SYN/SYN-ACK.
    pub ts_requested: bool,
    /// True if both sides negotiated RFC 7323 Timestamps.
    pub ts_enabled: bool,
    /// Most recent valid peer TSval to echo as TSecr (RFC 7323 §4.3).
    pub ts_recent: u32,
    /// Monotonic timestamp (ms) when `ts_recent` was last updated.
    pub ts_recent_age_ms: u64,
    /// Last acknowledgment number sent to peer (RFC 7323 §4.3).
    pub last_ack_sent: u32,
    /// Per-connection random timestamp offset to avoid exposing kernel uptime.
    pub ts_offset: u32,

    // === Retransmission State ===
    /// Current retransmission timeout in milliseconds
    pub rto_ms: u64,
    /// Smoothed Round-Trip Time (SRTT) in microseconds
    pub srtt_us: u64,
    /// RTT variance (RTTVAR) in microseconds
    pub rttvar_us: u64,
    /// Number of consecutive retransmissions
    pub retries: u8,
    /// Prepared active/simultaneous handshake state awaiting actual egress.
    pub(crate) pending_handshake: Option<PendingHandshakeCommit>,
    /// Single packet/socket operation token that owns the pending handshake
    /// publication. A retransmitted peer handshake replaces this token and
    /// makes every older prepared packet stale before it can reach the device.
    pub(crate) pending_reply_token: Option<u64>,
    /// Initial active SYN has been prepared and registered but has not yet
    /// crossed the device acceptance boundary. The externally visible TCP
    /// state remains Closed until the exact token commits.
    pub(crate) active_open_pending: bool,
    /// Distinguishes listener-owned children from simultaneous-open clients in
    /// SYN-RECEIVED so only passive children move through the accept queues.
    pub(crate) passive_open: bool,
    /// A passive-open child is staged but cannot accept the third ACK until its
    /// SYN-ACK has actually entered the egress queue.
    pub(crate) passive_egress_confirmed: bool,
    /// Number of initial payload bytes transmitted inside an active-open TFO SYN.
    /// Retained in `send_buffer` until acknowledged by the peer's SYN-ACK (RFC 7413 §4.1).
    /// True if the initial active-open SYN carried a TCP Fast Open option (kind=34,
    /// either cookie request or cookie+data) and is eligible for plain-SYN fallback
    /// if a middlebox drops the TFO option (RFC 7413 §4.2.1 / §4.2.2).
    pub(crate) tfo_option_sent: bool,
    /// Number of early-data bytes carried in the initial TFO SYN (RFC 7413).
    pub(crate) tfo_syn_data_len: u16,
    /// Unclamped peer wire MSS advertised in SYN-ACK (0 = fall back to `snd_mss`).
    pub(crate) wire_snd_mss: u16,
    /// True if this passive-open child accepted RFC 7413 Fast Open SYN payload data.
    pub(crate) tfo_child: bool,
    /// True if this passive-open TFO child was already published to the listener's
    /// accept queue upon SYN-ACK commit so the final 3WHS ACK will not double-enqueue it.
    pub(crate) tfo_accepted_early: bool,
    /// True once userspace has dequeued this early-accepted TFO child via `accept()`
    /// and transferred handshake ownership away from the listener's `syn_queue`.
    pub(crate) tfo_detached_from_listener: bool,
    /// True if userspace called `close()` or `shutdown(SHUT_WR)` on an early-accepted
    /// TFO child while still in `SynReceived`; retains `SynReceived` so retransmitted
    /// SYNs still resend the cached SYN-ACK, then emits `FIN|ACK` on 3WHS completion.
    pub(crate) tfo_close_pending: bool,
    /// True once an active-open TFO SYN+DATA has triggered its timer-driven plain-SYN
    /// fallback retransmission on the same 4-tuple and ISN (RFC 7413 §4.2.2).
    pub(crate) tfo_syn_fallback_sent: bool,
    /// True while a single bound plain-SYN fallback frame is in flight (including
    /// parked in the ARP queue) so subsequent timer sweeps do not enqueue duplicates.
    pub(crate) tfo_syn_fallback_in_flight: bool,
    /// Consecutive locally queued zero-window persist probes that have not yet
    /// received any peer ACK; reset to 0 on every acceptable peer ACK so a live
    /// zero-window peer stays open while a dead peer still reaches connection timeout.
    pub(crate) zwp_unanswered_probes: u8,

    // === Buffers ===
    /// Send buffer (unacknowledged segments, O(1) FIFO ring queue)
    pub(crate) send_buffer: TcpSendQueue,
    /// Total bytes currently buffered in `send_buffer`.
    /// Maintained by tcp_send() (increment) and handle_ack() (decrement).
    /// Bounded by `TCP_MAX_SEND_BUFFER_BYTES` to prevent OOM.
    pub send_buffer_bytes: usize,
    /// (Phase J.2 per-tenant quotas): per-TCB mirror of how many send bytes
    /// THIS connection currently has charged to its namespace's aggregate
    /// `per_ns_send_bytes` budget. Kept equal to `send_buffer_bytes` by the
    /// socket layer's reconcile (charge at tcp_send, uncharge via handle_ack). The
    /// teardown path uncharges exactly this amount, so an abruptly-freed TCB
    /// cannot leak per-namespace TX accounting. Init 0; never mutated by tcp.rs.
    pub ns_charged_send_bytes: usize,
    /// (Phase J.2 per-tenant quotas): per-TCB mirror of how many recv bytes
    /// THIS connection currently has charged to its namespace's aggregate
    /// `per_ns_recv_bytes` budget. The recv footprint is F = recv_buffer.len() +
    /// ooo_bytes; this mirror is kept equal to F by the socket layer's
    /// reconcile_ns_recv after every F-mutation, so teardown uncharges exactly this
    /// amount. Init 0; never mutated by tcp.rs (only the socket layer).
    pub ns_charged_recv_bytes: usize,
    /// Receive buffer (in-order data, O(1) read cursor)
    pub(crate) recv_buffer: AdmittedByteQueue,
    /// Wall-clock arrival timestamp (ns since Unix epoch) of the most recently
    /// enqueued TCP payload segment (fallback for `SO_TIMESTAMP` / `SO_TIMESTAMPNS`).
    pub(crate) last_rx_realtime_ns: u64,
    /// Total in-order bytes drained from `recv_buffer` (monotonic stream cursor for `rx_ts_marks`).
    rx_ts_consumed_bytes: u64,
    /// Inline allocation-free slot for the first buffered timestamp range (used by
    /// TFO SYN-ACK commit and pre-enable buffered bytes so commit never allocates or
    /// drops already-acknowledged data).
    rx_ts_inline: Option<(u64, u64)>,
    /// Budgeted queue of `(end_stream_offset, arrival_realtime_ns)` marks so short
    /// reads and `MSG_PEEK` always report the timestamp of the last packet actually returned.
    rx_ts_marks: AdmittedVec<(u64, u64)>,
    rx_ts_head: usize,
    /// True once `SO_TIMESTAMP` or `SO_TIMESTAMPNS` has been enabled (or inherited)
    /// on this socket. Sockets that never enable receive timestamps skip per-segment
    /// mark and OOO span allocation so tiny writes cannot hit `SocketPayload` OOM.
    rx_ts_tracking: bool,
    /// Out-of-order receive queue (sorted by sequence number)
    pub(crate) ooo_queue: AdmittedVec<OooSegment>,
    /// Left edge of the merged range containing the last accepted OOO arrival.
    /// A hint only: draining or purging the queue can remove the range.
    ooo_recent_start: Option<u32>,

    // === Flags ===
    /// FIN has been sent
    pub fin_sent: bool,
    /// Timestamp when FIN was last sent (for retransmission timer)
    pub fin_sent_time: u64,
    /// Successfully queued FIN retransmissions.
    pub fin_retries: u8,
    /// Local failures consume the lifetime budget without claiming a send.
    fin_retry_failures: u8,
    fin_failed_at: u64,
    /// A prepared FIN retry currently has sole ownership of the egress attempt.
    pub(crate) fin_retransmit_in_flight: bool,
    /// FIN has been received
    pub fin_received: bool,
    /// ACK is pending (delayed ACK)
    pub ack_pending: bool,

    // === Timestamps ===
    /// Connection established timestamp (for TIME-WAIT)
    pub established_at: u64,
    /// Last activity timestamp
    pub last_activity: u64,
    /// TIME_WAIT start timestamp (for 2MSL timer)
    pub time_wait_start: u64,
    /// FIN_WAIT_2 start timestamp (for idle timeout)
    pub fin_wait2_start: u64,
    /// Timestamp (ms) of the most recent ACK emitted for an out-of-window,
    /// PAWS-failing, or unacceptable-ACK segment (`None` before the first).
    /// Rate-limited to at most one per `TCP_OOW_ACK_RATELIMIT_MS` (500 ms) per
    /// socket (Linux `tcp_invalid_ratelimit`) to prevent reflection and ACK loops.
    pub last_oow_ack_ms: Option<u64>,

    // === R148-I3 FIX: TCP Keepalive ===
    /// Whether keepalive probes are enabled for this connection.
    pub keepalive_enabled: bool,
    /// Idle time before first keepalive probe (default: 7200s = 2 hours, per RFC 1122).
    pub keepalive_idle_ms: u64,
    /// Interval between successive keepalive probes (default: 75s).
    pub keepalive_interval_ms: u64,
    /// Maximum number of unacknowledged probes before declaring connection dead (default: 9).
    pub keepalive_probes_max: u8,
    /// Number of keepalive probes sent without receiving a response.
    pub keepalive_probes_sent: u8,
    /// Monotonic timestamp (ms) when the most recent keepalive probe was emitted (`0` = none).
    pub keepalive_last_probe_ms: u64,
    /// Monotonic (wrapping) generation advanced for every accepted peer ACK.
    /// Timer completion uses it to avoid counting a probe whose ACK raced the
    /// post-device metadata commit.
    pub(crate) peer_ack_generation: u64,
    /// Monotonic (wrapping) generation advanced for every accepted peer ACK
    /// (including duplicate ACKs replying to keepalive probes) so keepalive
    /// completion never overwrites a synchronous or concurrent liveness reset.
    pub(crate) keepalive_ack_generation: u64,
    /// A keepalive probe is prepared and awaiting its queue result.
    pub(crate) keepalive_probe_in_flight: bool,

    // -- RFC 8985 RACK-TLP (Recent ACKnowledgment & Tail Loss Probe) --
    /// Whether RFC 8985 RACK-TLP time-based loss recovery is enabled.
    pub rack_enabled: bool,
    /// Transmission timestamp (ms) of the most recently delivered segment (`RACK.xmit_ts`).
    pub rack_xmit_ms: u64,
    /// End sequence number of the most recently delivered segment (`RACK.end_seq`).
    pub rack_end_seq: u32,
    /// RTT sample (µs) of the RACK reference delivery (`RACK.rtt`).
    pub rack_rtt_us: u64,
    /// Highest acknowledged/SACKed sequence number seen by RACK (`RACK.fack`).
    pub rack_fack: u32,
    /// Minimum observed RTT (µs) for reordering-window sizing (`RACK.min_rtt`).
    pub rack_min_rtt_us: u64,
    /// Current reordering window in microseconds (`RACK.reo_wnd`).
    pub rack_reo_wnd_us: u64,
    /// True once out-of-order delivery has been observed on this connection.
    pub rack_reord_seen: bool,
    /// Earliest wall-clock ms deadline when an unsacked earlier segment expires its
    /// RACK reordering window (`0` when no reorder timer is armed).
    pub rack_loss_timer_ms: u64,
    /// Sequence watermark (`snd_nxt`) when the current TLP probe was emitted.
    pub tlp_high_seq: u32,
    /// True while an unacknowledged Tail Loss Probe is in flight.
    pub tlp_probe_in_flight: bool,
    /// Monotonic ms deadline for the next Tail Loss Probe (`0` when disarmed).
    pub tlp_pto_deadline_ms: u64,
    /// Total TLP probes emitted on this connection.
    pub tlp_probes_sent: u32,
    /// Total RACK-initiated retransmissions on this connection.
    pub rack_retransmits: u32,
}

/// A TCP segment for buffering
#[derive(Debug)]
pub struct TcpSegment {
    /// Sequence number of first byte
    pub seq: u32,
    /// Segment data
    pub(crate) data: AdmittedVec<u8>,
    /// Timestamp when segment was sent (for RTT)
    sent_at: u64,
    /// True once `sent_at` was moved forward by a retransmission/probe, meaning
    /// this segment's transmit timestamp may exceed subsequent original segments.
    sent_at_reordered: bool,
    /// Number of times retransmitted
    pub retrans_count: u8,
    /// SACK scoreboard: this segment has been selectively acknowledged by the peer
    pub sacked: bool,
    /// SACK scoreboard: this segment has been marked as lost (RFC 6675)
    pub lost: bool,
    /// REVIEW FIX: a NewReno/SACK retransmission whose wire-owner
    /// preparation failed remains explicitly scheduled. Timer/ACK paths retry
    /// it without pretending a transmission occurred or waiting for its RTO.
    retransmit_pending: bool,
    /// Exactly one prepared egress attempt owns this segment's retry commit.
    pub retransmit_in_flight: bool,
    /// The pending attempt originated at RTO and must apply loss recovery only
    /// after a successful device queue operation.
    pub retransmit_requires_rto: bool,
    /// Consecutive device/policy rejections for this segment's retransmission.
    pub(crate) tx_reject_count: u8,
    /// Monotonic time before which ACK/timer recovery must not select it.
    pub(crate) retry_not_before_ms: u64,
    /// True while this segment's initial paced transmission is still queued
    /// inside `sch_fq` (cleared once the paced drainer settles or purges it),
    /// preventing RTO/RACK/TLP/window-reopen from transmitting a duplicate
    /// copy before the original paced packet leaves the qdisc.
    paced_pending: bool,
}

impl TcpSegment {
    pub(crate) fn new(
        seq: u32,
        data: AdmittedVec<u8>,
        sent_at: u64,
        retransmit_pending: bool,
    ) -> Self {
        Self {
            seq,
            data,
            sent_at,
            sent_at_reordered: false,
            retrans_count: 0,
            sacked: false,
            lost: false,
            retransmit_pending,
            retransmit_in_flight: false,
            retransmit_requires_rto: false,
            tx_reject_count: 0,
            retry_not_before_ms: 0,
            paced_pending: false,
        }
    }

    pub(crate) fn new_paced(seq: u32, data: AdmittedVec<u8>, scheduled_sent_at: u64) -> Self {
        Self {
            paced_pending: true,
            ..Self::new(seq, data, scheduled_sent_at, false)
        }
    }

    #[inline]
    pub fn sent_at(&self) -> u64 {
        self.sent_at
    }

    #[inline]
    pub fn is_retransmit_pending(&self) -> bool {
        self.retransmit_pending
    }

    #[inline]
    pub fn is_paced_pending(&self) -> bool {
        self.paced_pending
    }

    #[inline]
    pub(crate) fn retry_due(&self, now_ms: u64) -> bool {
        !self.paced_pending && now_ms >= self.retry_not_before_ms && now_ms >= self.sent_at
    }

    pub(crate) fn record_tx_rejection(&mut self, now_ms: u64) {
        const BASE_MS: u64 = 10;
        const MAX_MS: u64 = 1_000;
        self.tx_reject_count = self.tx_reject_count.saturating_add(1);
        let shift = self.tx_reject_count.saturating_sub(1).min(7) as u32;
        let delay = BASE_MS.checked_shl(shift).unwrap_or(MAX_MS).min(MAX_MS);
        self.retry_not_before_ms = now_ms.saturating_add(delay);
    }

    pub(crate) fn clear_tx_rejection(&mut self) {
        self.tx_reject_count = 0;
        self.retry_not_before_ms = 0;
    }
}

/// Aggregate-admitted O(1) FIFO retransmission queue for unacknowledged TCP segments.
///
/// Backed by [`mm::AdmittedDeque<TcpSegment>`] so ACK retirement is O(1) without
/// `memmove`. Tracks `retransmit_pending_count` to skip pending-retransmit scans
/// in O(1) when none are scheduled, and tracks transmit-time monotonicity so
/// `rack_detect_loss` terminates as soon as it reaches the first non-reordered
/// segment at or after `(rack_xmit_ms, rack_end_seq)`.
#[derive(Debug)]
pub(crate) struct TcpSendQueue {
    segments: AdmittedDeque<TcpSegment>,
    retransmit_pending_count: usize,
    paced_dispatch_cursor: usize,
    paced_pending_count: usize,
    has_dispatched_after_paced: bool,
    xmit_time_monotonic: bool,
    max_initial_sent_at: u64,
    last_pushed_end_seq: u32,
    #[cfg(test)]
    fail_next_growth: bool,
    #[cfg(test)]
    paced_dispatch_steps: usize,
}

impl TcpSendQueue {
    pub(crate) const fn new(class: HeapClass) -> Self {
        Self {
            segments: AdmittedDeque::new(class),
            retransmit_pending_count: 0,
            paced_dispatch_cursor: 0,
            paced_pending_count: 0,
            has_dispatched_after_paced: false,
            xmit_time_monotonic: true,
            max_initial_sent_at: 0,
            last_pushed_end_seq: 0,
            #[cfg(test)]
            fail_next_growth: false,
            #[cfg(test)]
            paced_dispatch_steps: 0,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.segments.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    #[inline]
    pub(crate) fn front(&self) -> Option<&TcpSegment> {
        self.segments.front()
    }

    #[inline]
    pub(crate) fn back(&self) -> Option<&TcpSegment> {
        self.segments.back()
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<&TcpSegment> {
        self.segments.get(index)
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, index: usize) -> Option<&mut TcpSegment> {
        self.segments.get_mut(index)
    }

    #[inline]
    pub(crate) fn iter(&self) -> alloc::collections::vec_deque::Iter<'_, TcpSegment> {
        self.segments.iter()
    }

    #[inline]
    pub(crate) fn iter_mut(&mut self) -> alloc::collections::vec_deque::IterMut<'_, TcpSegment> {
        self.segments.iter_mut()
    }

    #[inline]
    pub(crate) fn retransmit_pending_count(&self) -> usize {
        self.retransmit_pending_count
    }

    #[inline]
    pub(crate) fn xmit_time_monotonic(&self) -> bool {
        self.xmit_time_monotonic
    }

    #[cfg(test)]
    pub(crate) fn take_paced_dispatch_steps_for_test(&mut self) -> usize {
        core::mem::take(&mut self.paced_dispatch_steps)
    }

    /// Clear `paced_pending` for the buffered segment starting at `seq` once
    /// `drain_paced_tx_queue` or `fq_purge_stale_device_tx` settles its initial
    /// transmission at `now_ms`.
    ///
    /// Uses `paced_dispatch_cursor` for amortized O(1) in-order settlement and
    /// O(log N) binary search for out-of-order settlement (e.g. selective device
    /// purge), while preserving `xmit_time_monotonic` whenever the settled
    /// timestamp stays ordered with its queue neighbors.
    pub(crate) fn mark_paced_dispatched(&mut self, seq: u32, now_ms: u64) -> bool {
        let len = self.segments.len();
        while self.paced_dispatch_cursor < len
            && !self.segments[self.paced_dispatch_cursor].paced_pending
        {
            self.paced_dispatch_cursor += 1;
        }
        if self.paced_dispatch_cursor >= len {
            return false;
        }
        let cursor = self.paced_dispatch_cursor;
        #[cfg(test)]
        {
            self.paced_dispatch_steps = self.paced_dispatch_steps.saturating_add(1);
        }
        let head_seq = self.segments[cursor].seq;
        let idx = if head_seq == seq {
            cursor
        } else if seq_lt(seq, head_seq) {
            return false;
        } else {
            // Wraparound-safe binary search over strictly seq-ordered `cursor + 1..len`.
            let mut lo = cursor + 1;
            let mut hi = len;
            let mut found = None;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                #[cfg(test)]
                {
                    self.paced_dispatch_steps = self.paced_dispatch_steps.saturating_add(1);
                }
                let mid_seq = self.segments[mid].seq;
                if mid_seq == seq {
                    found = Some(mid);
                    break;
                } else if seq_lt(mid_seq, seq) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            match found {
                Some(i) if self.segments[i].paced_pending => i,
                _ => return false,
            }
        };
        let had_dispatched_after = self.has_dispatched_after_paced;
        self.segments[idx].paced_pending = false;
        self.paced_pending_count = self.paced_pending_count.saturating_sub(1);
        if idx == self.paced_dispatch_cursor {
            self.paced_dispatch_cursor += 1;
        } else {
            self.has_dispatched_after_paced = true;
        }
        // Validate actual dispatched transmit-time order unconditionally (even when
        // `now_ms == old_sent_at`), because a predecessor may already have settled
        // later than this segment's provisional EDT.
        let prev_ok = idx == 0
            || (!self.segments[idx - 1].paced_pending && self.segments[idx - 1].sent_at <= now_ms);
        let next_ok = if idx + 1 >= len {
            true
        } else if !self.segments[idx + 1].paced_pending {
            now_ms <= self.segments[idx + 1].sent_at
        } else {
            // `idx + 1` is still `paced_pending`; skipping it is sound only when
            // no segment anywhere in `idx + 1..len` was already dispatched.
            !had_dispatched_after && idx + 1 == self.paced_dispatch_cursor
        };
        self.segments[idx].sent_at = now_ms;
        if now_ms == 0 || !prev_ok || !next_ok {
            self.segments[idx].sent_at_reordered = true;
            self.xmit_time_monotonic = false;
        } else if self.xmit_time_monotonic {
            self.max_initial_sent_at = self.max_initial_sent_at.max(now_ms);
        }
        if self.paced_pending_count == 0 {
            self.has_dispatched_after_paced = false;
        }
        true
    }

    /// Clear `paced_pending` on the front segment when a partial ACK trims its
    /// prefix (proving initial wire transmission already occurred).
    pub(crate) fn clear_front_paced_pending(&mut self) {
        if let Some(front) = self.segments.get_mut(0) {
            if front.paced_pending {
                let had_dispatched_after = self.has_dispatched_after_paced;
                let front_sent_at = front.sent_at;
                front.paced_pending = false;
                self.paced_pending_count = self.paced_pending_count.saturating_sub(1);
                if self.paced_dispatch_cursor == 0 {
                    self.paced_dispatch_cursor = 1;
                }
                let next_ok = if self.segments.len() <= 1 {
                    true
                } else if !self.segments[1].paced_pending {
                    front_sent_at <= self.segments[1].sent_at
                } else {
                    !had_dispatched_after
                };
                if front_sent_at == 0 || !next_ok {
                    self.xmit_time_monotonic = false;
                }
                if self.paced_pending_count == 0 {
                    self.has_dispatched_after_paced = false;
                }
            }
        }
    }

    pub(crate) fn ensure_capacity_for(
        &mut self,
        additional: usize,
    ) -> Result<(), AdmittedAllocError> {
        #[cfg(test)]
        if core::mem::take(&mut self.fail_next_growth) {
            return Err(AdmittedAllocError::NoMemory);
        }
        self.segments
            .try_reserve(additional)
            .map_err(|err| match err {
                mm::AdmittedAllocError::Admission(mm::HeapAdmissionError::ArithmeticOverflow) => {
                    AdmittedAllocError::Arithmetic
                }
                mm::AdmittedAllocError::CapacityInvariant => AdmittedAllocError::CapacityInvariant,
                _ => AdmittedAllocError::NoMemory,
            })
    }

    pub(crate) fn push_reserved(&mut self, seg: TcpSegment) -> Result<(), TcpSegment> {
        let was_empty = self.segments.is_empty();
        let seg_pending = seg.retransmit_pending;
        let seg_paced = seg.paced_pending;
        let seg_sent_at = seg.sent_at;
        let seg_seq = seg.seq;
        let seg_end = seg.seq.wrapping_add(seg.data.len() as u32);
        let seg_reordered = seg.sent_at_reordered || seg.retrans_count > 0;
        self.segments.push_back_reserved(seg)?;
        if seg_pending {
            self.retransmit_pending_count = self.retransmit_pending_count.saturating_add(1);
        }
        if seg_paced {
            self.paced_pending_count = self.paced_pending_count.saturating_add(1);
        } else if self.paced_pending_count > 0 {
            self.has_dispatched_after_paced = true;
        }
        if was_empty {
            self.xmit_time_monotonic = seg_sent_at != 0 && !seg_reordered;
            self.max_initial_sent_at = seg_sent_at;
            self.last_pushed_end_seq = seg_end;
        } else if self.xmit_time_monotonic {
            if seg_sent_at == 0
                || seg_sent_at < self.max_initial_sent_at
                || seq_lt(seg_seq, self.last_pushed_end_seq)
                || seg_reordered
            {
                self.xmit_time_monotonic = false;
            } else {
                self.max_initial_sent_at = seg_sent_at;
                self.last_pushed_end_seq = seg_end;
            }
        }
        Ok(())
    }

    pub(crate) fn push_front_reserved(&mut self, seg: TcpSegment) -> Result<(), TcpSegment> {
        let was_empty = self.segments.is_empty();
        let prev_len = self.segments.len();
        let prev_paced = self.paced_pending_count;
        let seg_pending = seg.retransmit_pending;
        let seg_paced = seg.paced_pending;
        let seg_sent_at = seg.sent_at;
        let seg_end = seg.seq.wrapping_add(seg.data.len() as u32);
        let seg_reordered = seg.sent_at_reordered || seg.retrans_count > 0;
        let breaks_front_order = self.segments.front().is_some_and(|front| {
            seg_sent_at == 0
                || front.sent_at == 0
                || seg_sent_at > front.sent_at
                || seq_gt(seg_end, front.seq)
                || seg_reordered
        });
        self.segments.push_front_reserved(seg)?;
        if seg_pending {
            self.retransmit_pending_count = self.retransmit_pending_count.saturating_add(1);
        }
        if seg_paced {
            self.paced_pending_count = self.paced_pending_count.saturating_add(1);
            self.paced_dispatch_cursor = 0;
            if prev_len > prev_paced {
                self.has_dispatched_after_paced = true;
            }
        } else {
            self.paced_dispatch_cursor = self.paced_dispatch_cursor.saturating_add(1);
        }
        if was_empty {
            self.xmit_time_monotonic = seg_sent_at != 0 && !seg_reordered;
            self.max_initial_sent_at = seg_sent_at;
            self.last_pushed_end_seq = seg_end;
        } else if breaks_front_order {
            self.xmit_time_monotonic = false;
        }
        Ok(())
    }

    pub(crate) fn try_push(
        &mut self,
        seg: TcpSegment,
    ) -> Result<(), (AdmittedAllocError, TcpSegment)> {
        if let Err(err) = self.ensure_capacity_for(1) {
            return Err((err, seg));
        }
        self.push_reserved(seg)
            .map_err(|seg| (AdmittedAllocError::CapacityInvariant, seg))
    }

    #[inline]
    pub(crate) fn pop_front(&mut self) -> Option<TcpSegment> {
        let seg = self.segments.pop_front_retaining_capacity()?;
        if seg.retransmit_pending {
            self.retransmit_pending_count = self.retransmit_pending_count.saturating_sub(1);
        }
        if seg.paced_pending {
            self.paced_pending_count = self.paced_pending_count.saturating_sub(1);
        }
        self.paced_dispatch_cursor = self.paced_dispatch_cursor.saturating_sub(1);
        if self.paced_pending_count == 0 {
            self.has_dispatched_after_paced = false;
        }
        if self.segments.is_empty() {
            self.retransmit_pending_count = 0;
            self.paced_dispatch_cursor = 0;
            self.paced_pending_count = 0;
            self.has_dispatched_after_paced = false;
            self.xmit_time_monotonic = true;
            self.max_initial_sent_at = 0;
            self.last_pushed_end_seq = 0;
        }
        Some(seg)
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.segments.clear_retaining_capacity();
        self.retransmit_pending_count = 0;
        self.paced_dispatch_cursor = 0;
        self.paced_pending_count = 0;
        self.has_dispatched_after_paced = false;
        self.xmit_time_monotonic = true;
        self.max_initial_sent_at = 0;
        self.last_pushed_end_seq = 0;
    }

    #[inline]
    pub(crate) fn set_retransmit_pending(&mut self, index: usize, pending: bool) {
        if let Some(seg) = self.segments.get_mut(index) {
            if seg.retransmit_pending != pending {
                seg.retransmit_pending = pending;
                if pending {
                    self.retransmit_pending_count = self.retransmit_pending_count.saturating_add(1);
                } else {
                    self.retransmit_pending_count = self.retransmit_pending_count.saturating_sub(1);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn update_sent_at(&mut self, index: usize, now_ms: u64) {
        if let Some(seg) = self.segments.get_mut(index) {
            let old = seg.sent_at;
            seg.sent_at = now_ms;
            if now_ms == 0 || now_ms < old {
                self.xmit_time_monotonic = false;
            } else if now_ms > old {
                seg.sent_at_reordered = true;
            }
        }
    }

    #[inline]
    pub(crate) fn find_retransmit_pending_due(&self, now_ms: u64) -> Option<usize> {
        if self.retransmit_pending_count == 0 {
            return None;
        }
        self.segments.iter().position(|seg| {
            #[cfg(test)]
            PENDING_SCAN_VISITED_TEST.with(|c| c.set(c.get().saturating_add(1)));
            seg.retransmit_pending && !seg.retransmit_in_flight && seg.retry_due(now_ms)
        })
    }

    #[cfg(test)]
    pub(crate) fn fail_next_growth_for_test(&mut self) {
        self.fail_next_growth = true;
    }
}

impl Index<usize> for TcpSendQueue {
    type Output = TcpSegment;

    fn index(&self, index: usize) -> &Self::Output {
        &self.segments[index]
    }
}

impl IndexMut<usize> for TcpSendQueue {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.segments[index]
    }
}

impl<'a> IntoIterator for &'a TcpSendQueue {
    type Item = &'a TcpSegment;
    type IntoIter = alloc::collections::vec_deque::Iter<'a, TcpSegment>;

    fn into_iter(self) -> Self::IntoIter {
        self.segments.iter()
    }
}

/// Maximum number of out-of-order segments buffered per connection.
///
/// Bounds CPU cost of OOO insertion/merge and prevents memory exhaustion
/// from adversarial tiny-segment floods. 64 segments × ~1460 bytes ≈ 93 KB
/// which is within the default receive window.
pub const TCP_OOO_MAX_SEGMENTS: usize = 64;

/// A contiguous range of out-of-order received data.
///
/// Unlike `TcpSegment` (TX-oriented), this is RX-only and carries no
/// retransmission metadata.
#[derive(Debug)]
pub struct OooSegment {
    /// First sequence number of this contiguous range
    pub seq: u32,
    /// Contiguous received data
    pub(crate) data: AdmittedVec<u8>,
    /// Arrival timestamp boundaries `(end_offset_in_data, realtime_ns)` preserved
    /// across OOO trimming and merging so reassembly reports original arrival times.
    pub(crate) ts_spans: AdmittedVec<(usize, u64)>,
    /// True if this segment carries a FIN at the end of the data.
    /// FIN occupies one sequence number after the data payload.
    pub fin: bool,
}

impl TcpControlBlock {
    pub(crate) fn reset_fin_retries(&mut self) {
        self.fin_retries = 0;
        self.fin_retry_failures = 0;
        self.fin_failed_at = 0;
        self.fin_retransmit_in_flight = false;
    }

    pub(crate) fn record_fin_failure(&mut self, now_ms: u64) {
        self.fin_retry_failures = self.fin_retry_failures.saturating_add(1);
        self.fin_failed_at = now_ms;
    }

    pub(crate) fn fin_retry_start(&self) -> u64 {
        self.fin_sent_time.max(self.fin_failed_at)
    }

    pub(crate) fn fin_attempts(&self) -> u8 {
        self.fin_retries.saturating_add(self.fin_retry_failures)
    }

    /// True while a locally initiated handshake still owns the active-open
    /// deadline. A bare peer SYN moves simultaneous open to SYN-RECEIVED, but
    /// `passive_open` remains false; listener children set it true at birth.
    #[inline]
    pub(crate) fn active_open_needs_timeout(&self) -> bool {
        self.state == TcpState::SynSent
            || (self.state == TcpState::SynReceived
                && (!self.passive_open || self.tfo_detached_from_listener))
    }

    /// Create a new TCB for an outgoing connection (client)
    pub fn new_client(
        local_ip: Ipv4Addr,
        local_port: u16,
        remote_ip: Ipv4Addr,
        remote_port: u16,
        iss: u32,
    ) -> Self {
        Self {
            state: TcpState::Closed,
            key: TcpConnKey::new(local_ip, local_port, remote_ip, remote_port),
            iss,
            snd_una: iss,
            snd_nxt: iss,
            snd_wnd: 0,
            snd_wl1: 0,
            snd_wl2: 0,
            cwnd: initial_cwnd(TCP_DEFAULT_MSS),
            ssthresh: TCP_INITIAL_SSTHRESH,
            dup_ack_count: 0,
            congestion_state: TcpCongestionState::SlowStart,
            congestion_data: TcpCongestionData::for_algorithm(default_congestion_algorithm()),
            recover: 0,
            irs: 0,
            rcv_nxt: 0,
            rcv_wnd: TCP_DEFAULT_RCV_WINDOW_BYTES,
            rcv_adv: None,
            snd_mss: TCP_DEFAULT_MSS,
            rcv_mss: TCP_ETHERNET_MSS,
            snd_wscale: 0,
            rcv_wscale: 0,
            wscale_requested: false,
            wscale_received: false,
            sack_requested: false,
            sack_received: false,
            highest_sacked: iss,
            ooo_bytes: 0,
            ts_requested: false,
            ts_enabled: false,
            ts_recent: 0,
            ts_recent_age_ms: 0,
            last_ack_sent: 0,
            ts_offset: generate_ts_offset(local_ip, local_port, remote_ip, remote_port),
            rto_ms: TCP_INITIAL_RTO_MS,
            srtt_us: 0,
            rttvar_us: 0,
            retries: 0,
            pending_handshake: None,
            pending_reply_token: None,
            active_open_pending: false,
            passive_open: false,
            passive_egress_confirmed: true,
            tfo_option_sent: false,
            tfo_syn_data_len: 0,
            wire_snd_mss: 0,
            tfo_child: false,
            tfo_accepted_early: false,
            tfo_detached_from_listener: false,
            tfo_close_pending: false,
            tfo_syn_fallback_sent: false,
            tfo_syn_fallback_in_flight: false,
            zwp_unanswered_probes: 0,
            send_buffer: TcpSendQueue::new(HeapClass::SocketPayload),
            send_buffer_bytes: 0,
            ns_charged_send_bytes: 0,
            ns_charged_recv_bytes: 0,
            recv_buffer: AdmittedByteQueue::new(HeapClass::SocketPayload),
            last_rx_realtime_ns: 0,
            rx_ts_consumed_bytes: 0,
            rx_ts_inline: None,
            rx_ts_marks: AdmittedVec::new(HeapClass::SocketPayload),
            rx_ts_head: 0,
            rx_ts_tracking: false,
            ooo_queue: AdmittedVec::new(HeapClass::SocketPayload),
            ooo_recent_start: None,
            fin_sent: false,
            fin_sent_time: 0,
            fin_retries: 0,
            fin_retry_failures: 0,
            fin_failed_at: 0,
            fin_retransmit_in_flight: false,
            fin_received: false,
            ack_pending: false,
            established_at: 0,
            last_activity: 0,
            time_wait_start: 0,
            fin_wait2_start: 0,
            last_oow_ack_ms: None,
            // TCP keepalive defaults per RFC 1122 §4.2.3.6.
            // Disabled by default; applications opt in via socket option.
            keepalive_enabled: false,
            keepalive_idle_ms: 7_200_000,  // 2 hours
            keepalive_interval_ms: 75_000, // 75 seconds
            keepalive_probes_max: 9,
            keepalive_probes_sent: 0,
            keepalive_last_probe_ms: 0,
            peer_ack_generation: 0,
            keepalive_ack_generation: 0,
            keepalive_probe_in_flight: false,
            rack_enabled: true,
            rack_xmit_ms: 0,
            rack_end_seq: iss,
            rack_rtt_us: 0,
            rack_fack: iss,
            rack_min_rtt_us: 0,
            rack_reo_wnd_us: 0,
            rack_reord_seen: false,
            rack_loss_timer_ms: 0,
            tlp_high_seq: iss,
            tlp_probe_in_flight: false,
            tlp_pto_deadline_ms: 0,
            tlp_probes_sent: 0,
            rack_retransmits: 0,
        }
    }

    /// Check whether a per-socket OOW/PAWS/invalid-ACK reply may be emitted
    /// at `now_ms`, advancing `last_oow_ack_ms` when admitted.
    ///
    /// Mirrors Linux `tcp_invalid_ratelimit` (500 ms per socket): segments
    /// carrying new in-window data bypass this helper, while unacceptable/OOW/
    /// PAWS-failing segments emit at most one ACK per 500 ms per socket.
    #[inline]
    pub fn allow_oow_ack(&mut self, now_ms: u64) -> bool {
        if let Some(prev) = self.last_oow_ack_ms {
            if now_ms.saturating_sub(prev) < TCP_OOW_ACK_RATELIMIT_MS {
                return false;
            }
        }
        self.last_oow_ack_ms = Some(now_ms);
        true
    }

    /// Create a new TCB for an incoming connection (server)
    pub fn new_server(
        local_ip: Ipv4Addr,
        local_port: u16,
        remote_ip: Ipv4Addr,
        remote_port: u16,
        iss: u32,
        irs: u32,
    ) -> Self {
        let mut tcb = Self::new_client(local_ip, local_port, remote_ip, remote_port, iss);
        tcb.irs = irs;
        tcb.rcv_nxt = irs.wrapping_add(1);
        // Advance snd_nxt past the SYN-ACK sequence number.
        // Per RFC 793, sending SYN-ACK consumes one sequence number, so
        // snd_nxt must be ISS+1. Without this, the SynReceived handler's
        // `ack_num == snd_nxt` check rejects compliant clients that send
        // ack_num = ISS+1, breaking all stateful TCP passive opens.
        tcb.snd_nxt = iss.wrapping_add(1);
        tcb.state = TcpState::SynReceived;
        tcb.passive_open = true;
        tcb.passive_egress_confirmed = false;
        tcb
    }

    /// Create a TCB for a listening socket without a peer.
    ///
    /// Used for TCP passive open (listen/accept).
    pub fn new_listen(local_ip: Ipv4Addr, local_port: u16) -> Self {
        let mut tcb = Self::new_client(local_ip, local_port, Ipv4Addr([0, 0, 0, 0]), 0, 0);
        tcb.state = TcpState::Listen;
        tcb
    }

    /// Check if there is unsent or unacknowledged data
    pub fn has_pending_data(&self) -> bool {
        !self.send_buffer.is_empty() || self.snd_una != self.snd_nxt
    }

    /// Bytes currently in flight (unacknowledged data).
    ///
    /// FlightSize = snd_nxt - snd_una
    #[inline]
    pub fn bytes_in_flight(&self) -> u32 {
        self.snd_nxt.wrapping_sub(self.snd_una)
    }

    /// Enable per-segment arrival timestamp boundary tracking on this TCB.
    ///
    /// If unread bytes are already buffered from before timestamping was enabled,
    /// records their boundary in the allocation-free inline slot using `last_rx_realtime_ns`.
    pub(crate) fn enable_rx_ts_tracking(&mut self) {
        if self.rx_ts_tracking {
            return;
        }
        self.rx_ts_tracking = true;
        if !self.recv_buffer.is_empty()
            && self.rx_ts_inline.is_none()
            && self.rx_ts_head >= self.rx_ts_marks.len()
            && self.last_rx_realtime_ns != 0
        {
            let end_off = self
                .rx_ts_consumed_bytes
                .saturating_add(self.recv_buffer.len() as u64);
            self.rx_ts_inline = Some((end_off, self.last_rx_realtime_ns));
        }
    }

    /// Pre-reserve `additional` timestamp-mark slots when receive timestamp tracking
    /// is active (no-op when tracking is disabled).
    #[inline]
    pub(crate) fn ensure_rx_ts_mark_capacity(&mut self, additional: usize) -> Result<(), ()> {
        if self.rx_ts_tracking && additional > 0 {
            self.rx_ts_marks
                .ensure_capacity_for(additional)
                .map_err(|_| ())?;
        }
        Ok(())
    }

    /// Commit an already-acknowledged, pre-reserved payload (e.g. TFO SYN-ACK response)
    /// into `recv_buffer` without performing any timestamp-vector allocation.
    ///
    /// Stores the first range's arrival timestamp in the inline slot so delivery is
    /// infallible at handshake commit even if `SO_TIMESTAMP*` was enabled after staging.
    pub(crate) fn commit_staged_rx_bytes_at(&mut self, bytes: &[u8], now_ns: u64) -> bool {
        if bytes.is_empty() {
            return false;
        }
        if self.recv_buffer.try_extend_from_slice(bytes).is_err() {
            return false;
        }
        self.last_rx_realtime_ns = now_ns;
        let end_off = self
            .rx_ts_consumed_bytes
            .saturating_add(self.recv_buffer.len() as u64);
        if self.rx_ts_inline.is_none() && self.rx_ts_head >= self.rx_ts_marks.len() {
            self.rx_ts_inline = Some((end_off, now_ns));
        } else if self.rx_ts_tracking && self.rx_ts_marks.ensure_capacity_for(1).is_ok() {
            self.push_rx_timestamp_mark_reserved(end_off, now_ns);
        }
        true
    }

    /// Atomically reserve timestamp-mark capacity (when tracking is active) and
    /// append `bytes` to `recv_buffer`, recording the current wall-clock arrival time.
    ///
    /// If either `rx_ts_marks` or `recv_buffer` admission fails, neither queue is
    /// mutated, leaving all existing unread data and timestamps intact.
    #[inline]
    pub(crate) fn try_enqueue_rx_bytes(&mut self, bytes: &[u8]) -> Result<(), ()> {
        let now_ns = crate::socket::socket_wait_hooks_realtime_ns();
        self.try_enqueue_rx_bytes_at(bytes, now_ns)
    }

    /// Atomically reserve timestamp-mark capacity (when tracking is active) and
    /// append `bytes` to `recv_buffer` with an explicit arrival timestamp (ns since epoch).
    pub(crate) fn try_enqueue_rx_bytes_at(&mut self, bytes: &[u8], now_ns: u64) -> Result<(), ()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if self.rx_ts_tracking {
            self.rx_ts_marks.ensure_capacity_for(1).map_err(|_| ())?;
        }
        self.recv_buffer
            .try_extend_from_slice(bytes)
            .map_err(|_| ())?;
        if self.rx_ts_tracking {
            let end_off = self
                .rx_ts_consumed_bytes
                .saturating_add(self.recv_buffer.len() as u64);
            self.push_rx_timestamp_mark_reserved(end_off, now_ns);
        } else {
            self.last_rx_realtime_ns = now_ns;
        }
        Ok(())
    }

    /// Push a timestamp mark assuming capacity for at least one new entry was already
    /// reserved via `rx_ts_marks.ensure_capacity_for(...)`.
    fn push_rx_timestamp_mark_reserved(&mut self, end_off: u64, now_ns: u64) {
        self.last_rx_realtime_ns = now_ns;
        let active_len = self.rx_ts_marks.len().saturating_sub(self.rx_ts_head);
        if active_len > 0 {
            let back_idx = self.rx_ts_marks.len() - 1;
            let (back_end, back_ts) = self.rx_ts_marks[back_idx];
            if back_end == end_off || back_ts == now_ns {
                self.rx_ts_marks[back_idx] = (end_off, now_ns);
                return;
            }
        }
        let pushed = self.rx_ts_marks.try_push((end_off, now_ns));
        debug_assert!(pushed.is_ok(), "rx_ts_marks capacity must be pre-reserved");
    }

    /// Detach an empty `rx_ts_marks` backing allocation so `finish_close` can release
    /// its retained `SocketPayload` charge outside the TCP lock through FIN/TIME_WAIT.
    pub(crate) fn take_empty_rx_ts_marks(&mut self) -> Option<AdmittedVec<(u64, u64)>> {
        if !self.recv_buffer.is_empty() || self.rx_ts_head < self.rx_ts_marks.len() {
            return None;
        }
        self.rx_ts_marks.clear();
        self.rx_ts_head = 0;
        self.rx_ts_marks.take_empty_backing()
    }

    #[cfg(test)]
    pub(crate) fn rx_ts_marks_fail_next_growth_for_test(&mut self) {
        self.rx_ts_marks.fail_next_growth_for_test();
    }

    #[cfg(test)]
    pub(crate) fn rx_ts_marks_backing_capacity(&self) -> usize {
        self.rx_ts_marks.backing_capacity()
    }

    /// Select the arrival timestamp covering the final byte returned by a `copied`-byte read.
    pub(crate) fn rx_timestamp_for_len(&self, copied: usize) -> u64 {
        if copied == 0 {
            return 0;
        }
        let target_end = self.rx_ts_consumed_bytes.saturating_add(copied as u64);
        if let Some((end_off, ts)) = self.rx_ts_inline {
            if end_off >= target_end {
                return ts;
            }
        }
        let live = &self.rx_ts_marks.as_slice()[self.rx_ts_head..];
        let idx = live.partition_point(|&(end_off, _)| end_off < target_end);
        if let Some(&(_, ts)) = live.get(idx) {
            return ts;
        }
        self.last_rx_realtime_ns
    }

    /// Advance byte-boundary arrival marks after draining `drained` bytes from `recv_buffer`.
    pub(crate) fn advance_rx_timestamps(&mut self, drained: usize) {
        if drained == 0 {
            return;
        }
        self.rx_ts_consumed_bytes = self.rx_ts_consumed_bytes.saturating_add(drained as u64);
        if self
            .rx_ts_inline
            .is_some_and(|(end_off, _)| end_off <= self.rx_ts_consumed_bytes)
        {
            self.rx_ts_inline = None;
        }
        let total = self.rx_ts_marks.len();
        while self.rx_ts_head < total
            && self.rx_ts_marks[self.rx_ts_head].0 <= self.rx_ts_consumed_bytes
        {
            self.rx_ts_head += 1;
        }
        if self.rx_ts_head >= total {
            self.rx_ts_marks.clear();
            self.rx_ts_head = 0;
        } else if self.rx_ts_head >= 64 && self.rx_ts_head * 2 >= total {
            let rem = total - self.rx_ts_head;
            self.rx_ts_marks
                .as_mut_slice()
                .copy_within(self.rx_ts_head..total, 0);
            while self.rx_ts_marks.len() > rem {
                let _ = self.rx_ts_marks.pop();
            }
            self.rx_ts_head = 0;
        }
    }

    /// Drop buffered arrival timestamp marks when `recv_buffer` is cleared.
    #[inline]
    pub(crate) fn clear_rx_timestamps(&mut self) {
        self.rx_ts_inline = None;
        self.rx_ts_marks.clear();
        self.rx_ts_head = 0;
    }

    /// Get the amount of data available to read
    pub fn available_data(&self) -> usize {
        self.recv_buffer.len()
    }

    /// Calculate available send window respecting both peer window and cwnd.
    ///
    /// The effective send window is min(snd_wnd, cwnd) - bytes_in_flight.
    /// This ensures congestion control limits sending even when the peer
    /// advertises a large window.
    pub fn send_window_available(&self) -> u32 {
        let bytes_in_flight = self.bytes_in_flight();
        // Effective window is minimum of peer's advertised window and cwnd
        // Ensure cwnd is at least 1 MSS to allow progress
        let effective_wnd = core::cmp::min(self.snd_wnd, self.cwnd.max(self.snd_mss as u32));
        effective_wnd.saturating_sub(bytes_in_flight)
    }

    /// Return the active congestion control algorithm for this TCB.
    #[inline]
    pub fn congestion_algorithm(&self) -> TcpCongestionAlgorithm {
        self.congestion_data.algorithm()
    }

    /// Switch the active congestion control algorithm for this TCB.
    ///
    /// Keeps current `cwnd` / `ssthresh` while resetting algorithm-specific
    /// estimator state cleanly.
    #[inline]
    pub fn set_congestion_algorithm(&mut self, algo: TcpCongestionAlgorithm) {
        if self.congestion_data.algorithm() != algo {
            self.congestion_data = TcpCongestionData::for_algorithm(algo);
        }
    }

    /// True if RFC 7323 Timestamps have been negotiated on both sides.
    #[inline]
    pub fn timestamps_enabled(&self) -> bool {
        self.ts_enabled
    }

    /// Compute the outbound RFC 7323 TSval for the current monotonic clock (ms).
    #[inline]
    pub fn current_ts_val(&self, now_ms: u64) -> u32 {
        (now_ms as u32).wrapping_add(self.ts_offset)
    }

    /// Compute effective maximum TCP data payload length per segment, deducting
    /// the 12-byte aligned Timestamps option when negotiated.
    #[inline]
    pub fn effective_data_mss(&self, base_mss: usize) -> usize {
        if self.ts_enabled {
            base_mss
                .saturating_sub(TCP_TIMESTAMP_OPT_ALIGNED_LEN)
                .max(64)
        } else {
            base_mss.max(64)
        }
    }

    /// Compute the wire payload cap honoring the unclamped peer `wire_snd_mss`
    /// (if smaller than `snd_mss`, e.g. peer advertised MSS < 536) minus any
    /// negotiated timestamp option bytes.
    #[inline]
    pub fn effective_wire_data_mss(&self) -> usize {
        let base = if self.wire_snd_mss > 0 {
            usize::from(self.wire_snd_mss).min(usize::from(self.snd_mss))
        } else {
            usize::from(self.snd_mss)
        };
        if self.ts_enabled {
            base.saturating_sub(TCP_TIMESTAMP_OPT_ALIGNED_LEN).max(1)
        } else {
            base.max(1)
        }
    }

    /// RFC 7323 §5.2 PAWS (Protection Against Wrapped Sequences) validation.
    ///
    /// Returns `true` if the segment timestamp is acceptable, or `false` if the
    /// segment is an old duplicate whose TSval precedes `ts_recent`.
    #[inline]
    pub fn check_paws(&self, seg_ts_val: u32, now_ms: u64) -> bool {
        if !self.ts_enabled {
            return true;
        }
        // RFC 7323 §5.2: if the connection has been idle for >24 days,
        // `ts_recent` is considered invalid and PAWS does not reject.
        if now_ms.saturating_sub(self.ts_recent_age_ms) > TCP_PAWS_IDLE_MS {
            return true;
        }
        ts_ge(seg_ts_val, self.ts_recent)
    }

    /// Record that an ACK covering `self.rcv_nxt` is being transmitted (RFC 7323 §4.3).
    #[inline]
    pub fn record_ack_sent(&mut self) {
        self.last_ack_sent = self.rcv_nxt;
    }

    /// Record the rightmost receive sequence edge advertised in an outgoing ACK
    /// (`ack + decoded_window`), preserving RFC 793 §3.7 / Linux `tcp_select_window`
    /// monotonicity across out-of-order bursts.
    #[inline]
    pub fn record_rcv_adv(&mut self, ack: u32, adv_wnd: u16) {
        let win_bytes = decode_window(adv_wnd, self.effective_rcv_wscale());
        let right_edge = ack.wrapping_add(win_bytes);
        match self.rcv_adv {
            Some(prev) if seq_ge(prev, right_edge) => {}
            _ => self.rcv_adv = Some(right_edge),
        }
    }

    /// RFC 7323 §4.3 update of `TS.Recent` from an acceptable incoming segment.
    ///
    /// Updates `ts_recent` when `seg_ts_val >= ts_recent` and the segment starts
    /// at or before `last_ack_sent` (filling the left edge of the receive window).
    #[inline]
    pub fn update_ts_recent(&mut self, seg_ts_val: u32, seg_seq: u32, now_ms: u64) {
        if !self.ts_enabled {
            return;
        }
        let idle_expired = now_ms.saturating_sub(self.ts_recent_age_ms) > TCP_PAWS_IDLE_MS;
        if (idle_expired || ts_ge(seg_ts_val, self.ts_recent))
            && (seq_le(seg_seq, self.last_ack_sent) || seg_seq == self.rcv_nxt)
        {
            self.ts_recent = seg_ts_val;
            self.ts_recent_age_ms = now_ms;
        }
    }

    /// RFC 7323 §4.1 RTTM (Round-Trip Time Measurement) from an echoed TSecr.
    ///
    /// Unlike Karn's algorithm, timestamp-based RTTM remains valid even for
    /// retransmitted segments. Returns `true` if a valid RTT sample was applied.
    pub fn update_rtt_from_timestamp(&mut self, seg_ts_ecr: u32, now_ms: u64) -> bool {
        if !self.ts_enabled || seg_ts_ecr == 0 {
            return false;
        }
        let now_ts = self.current_ts_val(now_ms);
        let delta_ms = now_ts.wrapping_sub(seg_ts_ecr) as i32;
        if delta_ms < 0 || (delta_ms as u64) > 600_000 {
            return false;
        }
        let rtt_us = (delta_ms as u64).max(1).saturating_mul(1000);
        update_rtt(self, rtt_us);
        true
    }

    /// Compute the socket's current target TX pacing rate in bytes/second
    /// (`sk_pacing_rate`) from the active congestion control algorithm (BBR or CUBIC)
    /// for consumption by [`crate::qdisc::FqPacingQdisc`].
    ///
    /// - **BBR**: returns `bbr.pacing_rate_bps` once bandwidth estimation has
    ///   converged, falling back to `cwnd * STARTUP_GAIN / srtt` during initial
    ///   startup before the first delivery sample.
    /// - **CUBIC**: mirrors Linux `tcp_update_pacing_rate` (`cwnd * gain / srtt`
    ///   with `2.0x` gain in Slow Start and `1.2x` gain in Congestion Avoidance).
    pub fn pacing_rate_bps(&self) -> u64 {
        let rtt_us = if self.srtt_us > 0 {
            self.srtt_us
        } else {
            self.rto_ms.saturating_mul(1_000).max(1_000)
        };
        let cwnd = u64::from(self.cwnd.max(u32::from(self.snd_mss.max(536))));
        match &self.congestion_data {
            TcpCongestionData::Bbr(bbr) => {
                if bbr.pacing_rate_bps > 0 {
                    bbr.pacing_rate_bps
                } else {
                    let rate = ((cwnd as u128)
                        .saturating_mul(1_000_000u128)
                        .saturating_mul(u128::from(bbr.pacing_gain_num)))
                        / ((rtt_us as u128).saturating_mul(u128::from(BbrState::GAIN_UNIT)));
                    rate.clamp(1, u64::MAX as u128) as u64
                }
            }
            TcpCongestionData::Cubic(_) | TcpCongestionData::Reno => {
                // Linux `tcp_update_pacing_rate`: 200% in Slow Start, 120% in CA.
                let gain_pct: u128 = if self.cwnd < self.ssthresh / 2 {
                    200
                } else {
                    120
                };
                let rate = ((cwnd as u128)
                    .saturating_mul(1_000_000u128)
                    .saturating_mul(gain_pct))
                    / ((rtt_us as u128).saturating_mul(100u128));
                rate.clamp(1, u64::MAX as u128) as u64
            }
        }
    }

    /// Compute the EDT inter-packet pacing delay in nanoseconds for a segment
    /// of `pkt_bytes` at this connection's current [`Self::pacing_rate_bps`].
    #[inline]
    pub fn pacing_delay_ns(&self, pkt_bytes: usize) -> u64 {
        crate::qdisc::FqPacingQdisc::<()>::pacing_delay_ns(pkt_bytes, self.pacing_rate_bps())
    }

    /// Check if window scaling is enabled for this connection.
    ///
    /// Window scaling is only active if both sides exchanged WSopt during handshake.
    #[inline]
    pub fn wscale_enabled(&self) -> bool {
        self.wscale_requested && self.wscale_received
    }

    /// Get effective send window scale (0 if scaling not enabled).
    #[inline]
    pub fn effective_snd_wscale(&self) -> u8 {
        if self.wscale_enabled() {
            self.snd_wscale
        } else {
            0
        }
    }

    /// Get effective receive window scale (0 if scaling not enabled).
    #[inline]
    pub fn effective_rcv_wscale(&self) -> u8 {
        if self.wscale_enabled() {
            self.rcv_wscale
        } else {
            0
        }
    }

    /// Check if SACK is enabled for this connection (RFC 2018).
    ///
    /// SACK is active only if both sides exchanged SACK-Permitted during the
    /// SYN/SYN-ACK handshake.
    #[inline]
    pub fn sack_enabled(&self) -> bool {
        self.sack_requested && self.sack_received
    }

    /// Insert an out-of-order segment into the OOO queue.
    ///
    /// Maintains the queue sorted by sequence number. Overlapping and adjacent
    /// segments are merged to keep the queue compact. Enforces a hard cap on
    /// the number of entries (`TCP_OOO_MAX_SEGMENTS`) to bound CPU/memory cost.
    ///
    /// Returns the byte length of the final merged segment that was inserted.
    /// This may exceed the input `data.len()` if existing segments were merged.
    pub fn ooo_insert(&mut self, seq: u32, data: &[u8], fin: bool) -> u32 {
        let now_ns = crate::socket::socket_wait_hooks_realtime_ns();
        self.ooo_insert_at(seq, data, fin, now_ns)
    }

    /// Insert an out-of-order segment with an explicit arrival timestamp (ns since epoch).
    pub(crate) fn ooo_insert_at(&mut self, seq: u32, data: &[u8], fin: bool, now_ns: u64) -> u32 {
        if data.is_empty() && !fin {
            return 0;
        }

        // Enforce advertised receive window for OOO buffering.
        // Without this check, an attacker can send OOO segments that exceed the
        // advertised window, inflating per-connection memory unboundedly.
        let consumed = (self.recv_buffer.len() as u32).saturating_add(self.ooo_bytes);
        let available = self.rcv_wnd.saturating_sub(consumed);
        if available == 0 {
            return 0;
        }

        // Trim payload to the remaining window budget so a single large
        // OOO segment cannot overshoot the advertised receive window.
        // If we trim, drop FIN because it is beyond the retained bytes.
        let (data, fin) = if (data.len() as u32) > available {
            (&data[..available as usize], false)
        } else {
            (data, fin)
        };

        // Compute the complete transitive merge span without mutating the live
        // queue or copying payload bytes up front. Repeated scans are intentional:
        // an overlap discovered to the left can make an earlier, previously skipped
        // range newly adjacent. TCP_OOO_MAX_SEGMENTS bounds this O(n²) preflight.
        let mut merged_start = seq;
        let mut merged_data_end = seq.wrapping_add(data.len() as u32);
        let mut merged_fin_pos = fin.then_some(merged_data_end);
        loop {
            let mut changed = false;
            for existing in &self.ooo_queue {
                let ex_data_end = existing.seq.wrapping_add(existing.data.len() as u32);
                let ex_seq_end = ex_data_end.wrapping_add(if existing.fin { 1 } else { 0 });
                let merged_seq_end =
                    merged_data_end.wrapping_add(if merged_fin_pos.is_some() { 1 } else { 0 });
                if !seq_le(merged_start, ex_seq_end) || !seq_le(existing.seq, merged_seq_end) {
                    continue;
                }

                let old_start = merged_start;
                let old_end = merged_data_end;
                let old_fin = merged_fin_pos;
                if seq_le(existing.seq, merged_start) {
                    merged_start = existing.seq;
                }
                if seq_ge(ex_data_end, merged_data_end) {
                    merged_data_end = ex_data_end;
                }
                if existing.fin {
                    merged_fin_pos = match merged_fin_pos {
                        Some(current) if seq_le(current, ex_data_end) => Some(current),
                        _ => Some(ex_data_end),
                    };
                }
                if let Some(fin_pos) = merged_fin_pos {
                    if seq_lt(fin_pos, merged_data_end) {
                        merged_data_end = fin_pos;
                    }
                }
                changed |= old_start != merged_start
                    || old_end != merged_data_end
                    || old_fin != merged_fin_pos;
            }
            if !changed {
                break;
            }
        }

        let merged_seq_end =
            merged_data_end.wrapping_add(if merged_fin_pos.is_some() { 1 } else { 0 });
        let mut overlaps = 0usize;
        let mut single_overlap_idx = 0usize;
        for (idx, existing) in self.ooo_queue.iter().enumerate() {
            let ex_data_end = existing.seq.wrapping_add(existing.data.len() as u32);
            let ex_seq_end = ex_data_end.wrapping_add(if existing.fin { 1 } else { 0 });
            if seq_le(merged_start, ex_seq_end) && seq_le(existing.seq, merged_seq_end) {
                overlaps += 1;
                single_overlap_idx = idx;
            }
        }

        // Fast path (net-tcp-stack-4): when the incoming segment purely extends
        // the tail of a single existing run without touching any other entry,
        // append in place using AdmittedVec's amortized geometric growth instead
        // of allocating and recopying the entire buffered run on every segment.
        if overlaps == 1 {
            let existing = &mut self.ooo_queue[single_overlap_idx];
            let ex_data_end = existing.seq.wrapping_add(existing.data.len() as u32);
            if !existing.fin && seq == ex_data_end {
                let need_new_span = self.rx_ts_tracking
                    && !data.is_empty()
                    && !existing
                        .ts_spans
                        .as_slice()
                        .last()
                        .is_some_and(|last| last.1 == now_ns);
                if need_new_span && existing.ts_spans.ensure_capacity_for(1).is_err() {
                    return 0;
                }
                #[cfg(test)]
                let (old_len, old_cap) = (existing.data.len(), existing.data.backing_capacity());
                if !data.is_empty() && existing.data.try_extend_from_slice(data).is_err() {
                    return 0;
                }
                #[cfg(test)]
                if !data.is_empty() {
                    let realloc_copy = if old_cap < old_len.saturating_add(data.len()) {
                        old_len
                    } else {
                        0
                    };
                    record_ooo_copy_bytes_for_test(realloc_copy.saturating_add(data.len()));
                }
                let new_total = existing.data.len();
                if self.rx_ts_tracking && !data.is_empty() {
                    if let Some(last) = existing.ts_spans.as_mut_slice().last_mut() {
                        if last.1 == now_ns {
                            last.0 = new_total;
                        } else {
                            let _ = existing.ts_spans.push_reserved((new_total, now_ns));
                        }
                    } else {
                        let _ = existing.ts_spans.push_reserved((new_total, now_ns));
                    }
                }
                if fin {
                    existing.fin = true;
                }
                self.ooo_bytes = self.ooo_bytes.saturating_add(data.len() as u32);
                self.ooo_recent_start = Some(existing.seq);
                return new_total as u32;
            }
        }

        let final_entries = self
            .ooo_queue
            .len()
            .saturating_sub(overlaps)
            .saturating_add(1);
        if final_entries > TCP_OOO_MAX_SEGMENTS {
            return 0;
        }
        if final_entries > self.ooo_queue.len() && self.ooo_queue.ensure_capacity_for(1).is_err() {
            return 0;
        }

        // Allocate and populate the complete replacement payload before the
        // first removal. Existing bytes are copied first and the newly received
        // bytes overwrite overlaps, preserving the prior merge semantics and
        // per-range arrival timestamps.
        let new_seg = if overlaps == 0 {
            let seg_data = match AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, data) {
                Ok(data) => data,
                Err(_) => return 0,
            };
            #[cfg(test)]
            record_ooo_copy_bytes_for_test(data.len());
            let mut ts_spans = AdmittedVec::new(HeapClass::SocketPayload);
            if self.rx_ts_tracking
                && !seg_data.is_empty()
                && ts_spans.try_push((seg_data.len(), now_ns)).is_err()
            {
                return 0;
            }
            OooSegment {
                seq,
                data: seg_data,
                ts_spans,
                fin,
            }
        } else {
            let merged_len = merged_data_end.wrapping_sub(merged_start) as usize;
            let mut merged_data =
                match AdmittedVec::try_zeroed(HeapClass::SocketPayload, merged_len) {
                    Ok(data) => data,
                    Err(_) => return 0,
                };
            let new_offset = seq.wrapping_sub(merged_start) as usize;
            let new_len = data.len().min(merged_len.saturating_sub(new_offset));
            let new_end = new_offset.saturating_add(new_len);

            let mut merged_spans = AdmittedVec::new(HeapClass::SocketPayload);
            let push_span =
                |spans: &mut AdmittedVec<(usize, u64)>, end: usize, ts: u64| -> Result<(), ()> {
                    if end == 0 {
                        return Ok(());
                    }
                    if let Some(last) = spans.as_mut_slice().last_mut() {
                        if last.0 >= end {
                            return Ok(());
                        }
                        if last.1 == ts {
                            last.0 = end;
                            return Ok(());
                        }
                    }
                    spans.try_push((end, ts)).map_err(|_| ())
                };

            let mut new_emitted = !self.rx_ts_tracking || new_len == 0;
            for existing in &self.ooo_queue {
                let ex_data_end = existing.seq.wrapping_add(existing.data.len() as u32);
                let ex_seq_end = ex_data_end.wrapping_add(if existing.fin { 1 } else { 0 });
                if !seq_le(merged_start, ex_seq_end) || !seq_le(existing.seq, merged_seq_end) {
                    continue;
                }
                let offset = existing.seq.wrapping_sub(merged_start) as usize;
                if offset < merged_len {
                    let len = existing.data.len().min(merged_len.saturating_sub(offset));
                    merged_data.as_mut_slice()[offset..offset + len]
                        .copy_from_slice(&existing.data.as_slice()[..len]);
                    #[cfg(test)]
                    record_ooo_copy_bytes_for_test(len);

                    if !self.rx_ts_tracking {
                        continue;
                    }
                    // Replay existing segment's timestamp spans around `[new_offset..new_end)`.
                    let mut prev_local = 0usize;
                    let fallback_span = [(len, now_ns)];
                    let spans_slice: &[(usize, u64)] = if existing.ts_spans.is_empty() {
                        &fallback_span
                    } else {
                        existing.ts_spans.as_slice()
                    };
                    for &(local_end, span_ts) in spans_slice {
                        let clamped_local = local_end.min(len);
                        if clamped_local <= prev_local {
                            continue;
                        }
                        let s = offset + prev_local;
                        let e = offset + clamped_local;
                        prev_local = clamped_local;
                        if s < new_offset {
                            if push_span(&mut merged_spans, e.min(new_offset), span_ts).is_err() {
                                return 0;
                            }
                        }
                        if !new_emitted && e >= new_offset {
                            if push_span(&mut merged_spans, new_end, now_ns).is_err() {
                                return 0;
                            }
                            new_emitted = true;
                        }
                        if e > new_end {
                            if !new_emitted {
                                if push_span(&mut merged_spans, new_end, now_ns).is_err() {
                                    return 0;
                                }
                                new_emitted = true;
                            }
                            if push_span(&mut merged_spans, e, span_ts).is_err() {
                                return 0;
                            }
                        }
                    }
                }
            }
            if !new_emitted && push_span(&mut merged_spans, new_end, now_ns).is_err() {
                return 0;
            }
            if new_offset < merged_len {
                merged_data.as_mut_slice()[new_offset..new_offset + new_len]
                    .copy_from_slice(&data[..new_len]);
                #[cfg(test)]
                record_ooo_copy_bytes_for_test(new_len);
            }
            OooSegment {
                seq: merged_start,
                data: merged_data,
                ts_spans: merged_spans,
                fin: merged_fin_pos.is_some(),
            }
        };

        // All fallible work is complete. Remove every member of the final merge
        // set, then publish the single replacement allocation-free.
        let mut removed_bytes = 0u32;
        let mut i = 0;
        while i < self.ooo_queue.len() {
            let existing = &self.ooo_queue[i];
            let ex_data_end = existing.seq.wrapping_add(existing.data.len() as u32);
            let ex_seq_end = ex_data_end.wrapping_add(if existing.fin { 1 } else { 0 });
            if seq_le(merged_start, ex_seq_end) && seq_le(existing.seq, merged_seq_end) {
                let removed = self.ooo_queue.remove(i).unwrap();
                removed_bytes = removed_bytes.saturating_add(removed.data.len() as u32);
            } else {
                i += 1;
            }
        }

        // Find insertion position (sorted by sequence number)
        let pos = self
            .ooo_queue
            .iter()
            .position(|s| seq_gt(s.seq, new_seg.seq))
            .unwrap_or(self.ooo_queue.len());

        let new_bytes = new_seg.data.len() as u32;

        self.ooo_queue
            .insert_reserved(pos, new_seg)
            .expect("R180-11 OOO merge lost reserved queue capacity");

        // A duplicate within a buffered range also triggers an ACK. Only
        // promote it after publication, and ignore data cut off by an earlier FIN.
        if seq_lt(seq, merged_data_end) || (data.is_empty() && merged_fin_pos == Some(seq)) {
            self.ooo_recent_start = Some(merged_start);
        }

        // Correct ooo_bytes: subtract all removed segments, add the final merged one.
        // This prevents ooo_bytes from drifting upward on successive overlapping inserts,
        // which would shrink the advertised receive window to zero (DoS vector).
        self.ooo_bytes = self
            .ooo_bytes
            .saturating_sub(removed_bytes)
            .saturating_add(new_bytes);
        new_bytes
    }

    /// Drain contiguous data from the front of the OOO queue into the receive
    /// buffer, advancing `rcv_nxt`.
    ///
    /// Returns the total number of bytes delivered to the receive buffer.
    pub fn ooo_drain_contiguous(&mut self) -> u32 {
        let mut delivered = 0u32;

        while let Some(front) = self.ooo_queue.front() {
            let front_end = front.seq.wrapping_add(front.data.len() as u32);

            if seq_le(front.seq, self.rcv_nxt) {
                // This segment starts at or before rcv_nxt
                if seq_gt(front_end, self.rcv_nxt) {
                    // Some new data past rcv_nxt
                    let skip = self.rcv_nxt.wrapping_sub(front.seq) as usize;
                    let useful = &self.ooo_queue.front().unwrap().data.as_slice()[skip..];
                    // Cap recv_buffer to prevent unbounded growth.
                    let room = TCP_MAX_RECV_BUFFER_BYTES.saturating_sub(self.recv_buffer.len());
                    if useful.len() > room {
                        break;
                    }
                    let useful_len = useful.len() as u32;
                    let take_end = skip + useful.len();
                    let span_count = self.ooo_queue.front().unwrap().ts_spans.len();
                    if self.rx_ts_tracking {
                        let mut needed_marks = 0usize;
                        for idx in 0..span_count {
                            let (span_end, _) = self.ooo_queue.front().unwrap().ts_spans[idx];
                            if span_end.min(take_end) > skip {
                                needed_marks += 1;
                            }
                        }
                        // Reserve timestamp-mark capacity BEFORE extending `recv_buffer` so
                        // an admission failure leaves both queues untouched and never
                        // overwrites an earlier unread timestamp.
                        if self
                            .rx_ts_marks
                            .ensure_capacity_for(needed_marks.max(1))
                            .is_err()
                        {
                            break;
                        }
                    }
                    let pre_stream_end = self
                        .rx_ts_consumed_bytes
                        .saturating_add(self.recv_buffer.len() as u64);
                    // Detached admitted growth means the in-order
                    // buffer cannot allocate during publication.
                    if self.recv_buffer.try_extend_from_slice(useful).is_err() {
                        break;
                    }
                    if self.rx_ts_tracking {
                        let mut transferred = false;
                        // Copy out span boundaries via index so we don't hold an immutable
                        // borrow of `self.ooo_queue` while mutating `self.rx_ts_marks`.
                        for idx in 0..span_count {
                            let (span_end, span_ts) = self.ooo_queue.front().unwrap().ts_spans[idx];
                            let clamped = span_end.min(take_end);
                            if clamped > skip {
                                let stream_end =
                                    pre_stream_end.saturating_add((clamped - skip) as u64);
                                self.push_rx_timestamp_mark_reserved(stream_end, span_ts);
                                transferred = true;
                            }
                        }
                        if !transferred {
                            let end_off = self
                                .rx_ts_consumed_bytes
                                .saturating_add(self.recv_buffer.len() as u64);
                            self.push_rx_timestamp_mark_reserved(
                                end_off,
                                crate::socket::socket_wait_hooks_realtime_ns(),
                            );
                        }
                    } else {
                        self.last_rx_realtime_ns = crate::socket::socket_wait_hooks_realtime_ns();
                    }
                    self.rcv_nxt = self.rcv_nxt.wrapping_add(useful_len);
                    delivered = delivered.saturating_add(useful_len);
                }
                // Remove the segment (fully consumed or redundant)
                let removed = self.ooo_queue.pop_front().unwrap();
                self.ooo_bytes = self.ooo_bytes.saturating_sub(removed.data.len() as u32);

                // Process FIN received in OOO segment.
                // FIN occupies one sequence number after the data payload.
                let removed_end = removed.seq.wrapping_add(removed.data.len() as u32);
                if removed.fin && removed_end == self.rcv_nxt {
                    self.fin_received = true;
                    self.rcv_nxt = self.rcv_nxt.wrapping_add(1);

                    // Trigger state transition for passive close.
                    self.state = match self.state {
                        TcpState::Established => TcpState::CloseWait,
                        TcpState::FinWait1 => TcpState::Closing,
                        TcpState::FinWait2 => TcpState::TimeWait,
                        other => other,
                    };

                    // No data is valid after FIN. Clear remaining OOO segments
                    // to prevent attacker-injected data beyond FIN from being
                    // delivered after the connection is logically closed.
                    while let Some(stale) = self.ooo_queue.pop_front() {
                        self.ooo_bytes = self.ooo_bytes.saturating_sub(stale.data.len() as u32);
                    }
                    break;
                }
            } else {
                // Gap — stop draining
                break;
            }
        }

        delivered
    }

    /// Generate SACK blocks from the current OOO queue.
    ///
    /// RFC 2018 section 4 requires the block containing the triggering segment
    /// first unless the cumulative ACK advanced. Resolve the hint against the
    /// live queue so a drained range is never reported. Apply the option budget
    /// only after promoting the range, without reordering the queue or allocating.
    pub fn generate_sack_blocks(&self) -> SackBlocks {
        let max_blocks = if self.ts_enabled {
            TCP_SACK_MAX_BLOCKS_WITH_TS
        } else {
            TCP_SACK_MAX_BLOCKS
        };
        let mut blocks = SackBlocks::new();
        let recent = self
            .ooo_queue
            .iter()
            .find(|seg| Some(seg.seq) == self.ooo_recent_start);
        let remaining = self
            .ooo_queue
            .iter()
            .rev()
            .filter(|seg| Some(seg.seq) != self.ooo_recent_start);
        for seg in recent
            .into_iter()
            .chain(remaining)
            .filter(|seg| seq_gt(seg.seq, self.rcv_nxt))
            .take(max_blocks)
        {
            // FIN occupies one sequence number after the data
            // payload.  Include it in right_edge so the peer doesn't
            // unnecessarily retransmit the FIN position.
            let fin_len: u32 = if seg.fin { 1 } else { 0 };
            let inserted = blocks.push(SackBlock {
                left_edge: seg.seq,
                right_edge: seg
                    .seq
                    .wrapping_add(seg.data.len() as u32)
                    .wrapping_add(fin_len),
            });
            debug_assert!(
                inserted,
                "bounded SACK generation exceeded protocol maximum"
            );
        }
        blocks
    }

    /// Process incoming SACK blocks from the peer and update the sender-side
    /// scoreboard.
    ///
    /// Rewrote from O(n*m) nested iteration to O(n + m log m)
    /// single-pass algorithm. SACK blocks are clamped to `[snd_una, snd_nxt)`,
    /// normalized to relative offsets, sorted, and merged (eliminating overlaps).
    /// Then a single sweep of `send_buffer` marks covered segments as SACKed.
    ///
    /// This prevents CPU amplification where an attacker crafts ACKs with varied
    /// SACK ranges to trigger O(buffer_len * sack_blocks) processing per packet.
    pub fn process_sack_blocks(&mut self, blocks: &[SackBlock]) {
        let now_ms = self.last_activity;
        self.process_sack_blocks_at(blocks, now_ms);
    }

    /// Process incoming SACK blocks at explicit monotonic timestamp `now_ms`,
    /// updating both the RFC 6675 SACK scoreboard and RFC 8985 RACK state.
    pub fn process_sack_blocks_at(&mut self, blocks: &[SackBlock], now_ms: u64) {
        if blocks.is_empty() {
            return;
        }

        // Phase 1: Clamp blocks to [snd_una, snd_nxt) and normalize to offsets
        // from snd_una so we can sort/merge safely even when sequence numbers wrap.
        let mut rel_blocks = [(0u32, 0u32); TCP_SACK_MAX_BLOCKS];
        let mut rel_len = 0usize;

        for block in blocks.iter().take(TCP_SACK_MAX_BLOCKS) {
            let left = if seq_lt(block.left_edge, self.snd_una) {
                self.snd_una
            } else {
                block.left_edge
            };
            let right = if seq_gt(block.right_edge, self.snd_nxt) {
                self.snd_nxt
            } else {
                block.right_edge
            };

            // Reject degenerate or empty blocks after clamping
            if !seq_gt(right, left) {
                continue;
            }

            rel_blocks[rel_len] = (
                left.wrapping_sub(self.snd_una),
                right.wrapping_sub(self.snd_una),
            );
            rel_len += 1;
        }

        if rel_len == 0 {
            return;
        }

        // Phase 2: Sort by left edge, then merge overlapping/adjacent blocks.
        rel_blocks[..rel_len].sort_by_key(|(l, _)| *l);

        let mut merged = [(0u32, 0u32); TCP_SACK_MAX_BLOCKS];
        let mut merged_len = 0usize;
        for &(l, r) in &rel_blocks[..rel_len] {
            if merged_len != 0 {
                let last = &mut merged[merged_len - 1];
                if l <= last.1 {
                    // Overlapping or adjacent — extend the previous block
                    if r > last.1 {
                        last.1 = r;
                    }
                    continue;
                }
            }
            merged[merged_len] = (l, r);
            merged_len += 1;
        }

        // Phase 3: Update highest_sacked (guaranteed <= snd_nxt after clamping).
        for &(_, r_rel) in &merged[..merged_len] {
            let right = self.snd_una.wrapping_add(r_rel);
            if seq_gt(right, self.highest_sacked) {
                self.highest_sacked = right;
            }
        }

        // Phase 4: Single-pass mark of fully-covered TX segments.
        // Both send_buffer (sorted by seq) and merged blocks (sorted by left)
        // are traversed left-to-right, yielding O(n + m) after the sort.
        let mut bi = 0usize;
        let mut rack_deliveries: [(u64, u32, bool); 16] = [(0, 0, false); 16];
        let mut rack_delivery_len = 0usize;
        for seg in self.send_buffer.iter_mut() {
            let seg_left_rel = seg.seq.wrapping_sub(self.snd_una);
            let seg_end = seg.seq.wrapping_add(seg.data.len() as u32);
            let seg_right_rel = seg_end.wrapping_sub(self.snd_una);

            // Advance past merged blocks that end before this segment starts
            while bi < merged_len && merged[bi].1 <= seg_left_rel {
                bi += 1;
            }

            if bi < merged_len {
                let (bl, br) = merged[bi];
                if bl <= seg_left_rel && seg_right_rel <= br {
                    let newly_sacked = !seg.sacked;
                    seg.sacked = true;
                    seg.lost = false; // SACKed implies not lost
                    if newly_sacked {
                        if rack_delivery_len < rack_deliveries.len() {
                            rack_deliveries[rack_delivery_len] = (
                                seg.sent_at,
                                seg_end,
                                seg.retrans_count > 0 || seg.retransmit_in_flight,
                            );
                            rack_delivery_len += 1;
                        } else {
                            // Keep the most recent delivery timestamp when >16 segments SACKed at once.
                            let last = rack_deliveries.len() - 1;
                            if seg.sent_at > rack_deliveries[last].0
                                || (seg.sent_at == rack_deliveries[last].0
                                    && seq_gt(seg_end, rack_deliveries[last].1))
                            {
                                rack_deliveries[last] = (
                                    seg.sent_at,
                                    seg_end,
                                    seg.retrans_count > 0 || seg.retransmit_in_flight,
                                );
                            }
                        }
                    }
                }
            }
        }

        for &(sent_at, seg_end, retransmitted) in &rack_deliveries[..rack_delivery_len] {
            self.rack_update_on_delivery(sent_at, seg_end, retransmitted, now_ms);
        }
    }

    /// RFC 6675 loss detection: mark unsacked segments as `lost` if
    /// `DupThresh` (3) SACKed segments exist above them.
    ///
    /// Walk from highest-sequence backward. Once we've seen 3 SACKed segments
    /// above an unsacked one, that segment is considered lost.
    pub fn sack_mark_lost(&mut self) {
        const DUP_THRESH: usize = 3;
        let mut sacked_above = 0usize;

        // Walk from tail (highest seq) toward head (lowest seq)
        for i in (0..self.send_buffer.len()).rev() {
            let seg = &self.send_buffer[i];
            let seg_end = seg.seq.wrapping_add(seg.data.len() as u32);

            if seg.sacked {
                sacked_above += 1;
            } else if seq_le(seg_end, self.highest_sacked) && sacked_above >= DUP_THRESH {
                // This segment has 3+ SACKed segments above it → mark lost
                self.send_buffer[i].lost = true;
            }
        }
    }

    /// Compute the RFC 6675 `pipe` estimate: bytes considered still in the network.
    ///
    /// `pipe = bytes_in_flight - sacked_bytes - lost_not_retransmitted_bytes`
    /// This approximation counts segments that are outstanding (not SACKed, not
    /// marked Lost) plus segments that were marked Lost and already retransmitted.
    pub fn sack_pipe(&self) -> u32 {
        let mut pipe = 0u32;
        for seg in &self.send_buffer {
            let seg_len = seg.data.len() as u32;
            if seg.sacked {
                // SACKed: not in the network
                continue;
            }
            if seg.lost {
                // Lost and retransmitted: counts toward pipe
                if seg.retrans_count > 0 {
                    pipe = pipe.saturating_add(seg_len);
                }
                // Lost but not yet retransmitted: does NOT count
            } else {
                // Outstanding (not SACKed, not Lost): in the network
                pipe = pipe.saturating_add(seg_len);
            }
        }
        pipe
    }

    /// Clear SACK scoreboard state (called on RTO or recovery exit).
    pub fn sack_clear_scoreboard(&mut self) {
        self.highest_sacked = self.snd_una;
        for seg in self.send_buffer.iter_mut() {
            seg.sacked = false;
            seg.lost = false;
        }
    }

    /// Find the earliest segment marked as `lost` that has not been retransmitted,
    /// returning its index in the send buffer (if any).
    pub fn sack_find_lost_segment(&self) -> Option<usize> {
        self.send_buffer
            .iter()
            .position(|seg| seg.lost && seg.retrans_count == 0)
    }

    /// Find the earliest segment marked as `lost` by RACK that is not currently
    /// in flight for retransmission. Because accepted retransmissions clear
    /// `seg.lost = false`, a subsequent RACK loss declaration on a retransmitted
    /// segment (`retrans_count > 0`) can be selected once per fresh loss event.
    pub fn rack_find_lost_segment(&self) -> Option<usize> {
        self.send_buffer
            .iter()
            .position(|seg| seg.lost && !seg.retransmit_in_flight)
    }

    // ========================================================================
    // RFC 8985 RACK-TLP (Time-Based Loss Detection & Tail Loss Probe)
    // ========================================================================

    /// Update RACK delivery reference state (`RACK.xmit_ts`, `RACK.end_seq`,
    /// `RACK.rtt`, `RACK.fack`, and `RACK.reo_wnd`) when a segment ending at
    /// `seg_end_seq` transmitted at `seg_xmit_ms` is ACKed or SACKed at `now_ms`.
    pub fn rack_update_on_delivery(
        &mut self,
        seg_xmit_ms: u64,
        seg_end_seq: u32,
        retransmitted: bool,
        now_ms: u64,
    ) {
        if !self.rack_enabled || seg_xmit_ms == 0 {
            return;
        }
        let sample_rtt_us = now_ms.saturating_sub(seg_xmit_ms).saturating_mul(1_000);
        // RFC 8985 §7.2: ignore ambiguous retransmission deliveries whose implied
        // RTT is smaller than `min_rtt` (likely ACK of the original transmission).
        if retransmitted {
            if sample_rtt_us == 0
                || (self.rack_min_rtt_us > 0 && sample_rtt_us < self.rack_min_rtt_us)
            {
                return;
            }
        }
        if sample_rtt_us > 0 && (self.rack_min_rtt_us == 0 || sample_rtt_us < self.rack_min_rtt_us)
        {
            self.rack_min_rtt_us = sample_rtt_us;
        }

        // RFC 8985 §6.2: detect reordering whenever a delivered segment ends
        // strictly before the highest acknowledged/SACKed sequence watermark.
        if seq_gt(seg_end_seq, self.rack_fack) {
            self.rack_fack = seg_end_seq;
        } else if seq_lt(seg_end_seq, self.rack_fack) {
            self.rack_reord_seen = true;
        }

        // Advance RACK reference timestamp / end_seq if this delivery was sent
        // more recently (tie-breaking on higher end sequence number).
        if seg_xmit_ms > self.rack_xmit_ms
            || (seg_xmit_ms == self.rack_xmit_ms && seq_gt(seg_end_seq, self.rack_end_seq))
        {
            self.rack_xmit_ms = seg_xmit_ms;
            self.rack_end_seq = seg_end_seq;
            self.rack_rtt_us = if sample_rtt_us > 0 {
                sample_rtt_us
            } else {
                self.srtt_us
            };
        }

        self.rack_update_reorder_window();
    }

    /// Recompute `rack_reo_wnd_us` per RFC 8985 §6.2.
    pub fn rack_update_reorder_window(&mut self) {
        let min_rtt = if self.rack_min_rtt_us > 0 {
            self.rack_min_rtt_us
        } else {
            self.srtt_us
        };
        let cap = self.srtt_us.max(min_rtt);
        if !self.rack_reord_seen
            && (self.dup_ack_count >= 3
                || self.congestion_state == TcpCongestionState::FastRecovery)
        {
            self.rack_reo_wnd_us = 0;
        } else if self.rack_reord_seen {
            let expanded = (min_rtt / 2).max(2_000);
            self.rack_reo_wnd_us = if cap > 0 {
                expanded.min(cap.max(2_000))
            } else {
                expanded
            };
        } else {
            let base = min_rtt / 4;
            self.rack_reo_wnd_us = if cap > 0 { base.min(cap) } else { base };
        }
    }

    /// Scan `send_buffer` for segments sent strictly earlier than
    /// `(rack_xmit_ms, rack_end_seq)` whose reordering window has elapsed by
    /// `now_ms`. Marks expired segments `lost = true` and returns
    /// `(newly_marked_lost, next_reorder_timer_ms)`.
    pub fn rack_detect_loss(&mut self, now_ms: u64) -> (usize, u64) {
        if !self.rack_enabled || self.rack_xmit_ms == 0 || self.send_buffer.is_empty() {
            self.rack_loss_timer_ms = 0;
            return (0, 0);
        }
        self.rack_update_reorder_window();
        let rack_rtt_ms = self.rack_rtt_us.div_ceil(1_000);
        let reo_wnd_ms = self.rack_reo_wnd_us.div_ceil(1_000);

        let xmit_monotonic = self.send_buffer.xmit_time_monotonic();
        let mut newly_marked = 0usize;
        let mut next_deadline_ms = 0u64;

        for seg in self.send_buffer.iter_mut() {
            #[cfg(test)]
            RACK_SEGMENTS_VISITED_TEST.with(|c| c.set(c.get().saturating_add(1)));
            if seg.sent_at == 0 || seg.paced_pending {
                continue;
            }
            let seg_end = seg.seq.wrapping_add(seg.data.len() as u32);
            let sent_earlier = seg.sent_at < self.rack_xmit_ms
                || (seg.sent_at == self.rack_xmit_ms && seq_lt(seg_end, self.rack_end_seq));
            if !sent_earlier {
                // Non-reordered segments in a monotonic send queue are strictly
                // non-decreasing in `(sent_at, seg_end)`, and any later
                // retransmission only moves `sent_at` forward, so no subsequent
                // segment can have been sent earlier than `(rack_xmit_ms, rack_end_seq)`.
                if xmit_monotonic && !seg.sent_at_reordered {
                    break;
                }
                continue;
            }
            if seg.sacked || seg.lost {
                continue;
            }
            let loss_time_ms = seg
                .sent_at
                .saturating_add(rack_rtt_ms)
                .saturating_add(reo_wnd_ms);
            if now_ms >= loss_time_ms {
                seg.lost = true;
                newly_marked += 1;
            } else if next_deadline_ms == 0 || loss_time_ms < next_deadline_ms {
                next_deadline_ms = loss_time_ms;
            }
        }

        if newly_marked > 0 {
            // lint-fetch-add: allow (monotonic RACK loss telemetry counter)
            TCP_RACK_LOSS_MARKED.fetch_add(newly_marked as u64, Ordering::Relaxed);
        }
        self.rack_loss_timer_ms = next_deadline_ms;
        (newly_marked, next_deadline_ms)
    }

    /// Compute the RFC 8985 §7.3 Tail Loss Probe Timeout (PTO) in milliseconds.
    pub fn compute_tlp_pto_ms(&self) -> u64 {
        if self.srtt_us == 0 {
            return TCP_INITIAL_RTO_MS.min(self.rto_ms.max(TCP_MIN_RTO_MS));
        }
        let mut pto_us = self.srtt_us.saturating_mul(2);
        // RFC 8985 §7.3: when only one segment is in flight, account for the
        // peer's worst-case delayed ACK timer (WCDelAckT = 200 ms).
        if self.send_buffer.len() == 1 {
            let wc_delack = self
                .srtt_us
                .saturating_add(self.srtt_us / 2)
                .saturating_add(200_000);
            pto_us = pto_us.max(wc_delack);
        }
        let pto_ms = (pto_us / 1_000).max(10);
        pto_ms.min(self.rto_ms.max(10))
    }

    /// Arm (or disarm) the RFC 8985 TLP timer at `now_ms`.
    /// When the tail segment in `send_buffer` has a scheduled paced departure
    /// timestamp in the future (`sent_at > now_ms`), base the PTO deadline on
    /// that scheduled departure so TLP never fires before initial transmission.
    pub fn arm_tlp_timer(&mut self, now_ms: u64) {
        if !self.rack_enabled
            || self.state != TcpState::Established
            || self.send_buffer.is_empty()
            || self.tlp_probe_in_flight
            || self.congestion_state == TcpCongestionState::FastRecovery
        {
            self.tlp_pto_deadline_ms = 0;
            return;
        }
        let base_ms = self
            .send_buffer
            .back()
            .map_or(now_ms, |seg| now_ms.max(seg.sent_at));
        self.tlp_pto_deadline_ms = base_ms.saturating_add(self.compute_tlp_pto_ms());
    }

    /// Peek whether a Tail Loss Probe is due at `now_ms` without mutating TCB state.
    pub fn peek_tlp_due(&self, now_ms: u64) -> Option<usize> {
        if !self.rack_enabled
            || self.state != TcpState::Established
            || self.tlp_probe_in_flight
            || self.tlp_pto_deadline_ms == 0
            || now_ms < self.tlp_pto_deadline_ms
            || self.send_buffer.is_empty()
            || self.congestion_state == TcpCongestionState::FastRecovery
            || self.send_buffer.back().is_some_and(|seg| seg.paced_pending)
        {
            return None;
        }
        self.send_buffer
            .iter()
            .enumerate()
            .rev()
            .find(|(_, seg)| {
                !seg.sacked
                    && !seg.retransmit_in_flight
                    && now_ms >= seg.sent_at
                    && seg.retry_due(now_ms)
            })
            .map(|(idx, _)| idx)
    }

    /// Commit an in-flight Tail Loss Probe after the wire packet is prepared.
    pub fn commit_tlp_probe(&mut self) {
        self.tlp_probe_in_flight = true;
        self.tlp_high_seq = self.snd_nxt;
        self.tlp_pto_deadline_ms = 0;
        self.tlp_probes_sent = self.tlp_probes_sent.saturating_add(1);
        record_tlp_probe();
    }

    /// Check whether a Tail Loss Probe is due at `now_ms`.
    ///
    /// When due, selects the highest-sequence unsacked segment in `send_buffer`,
    /// marks `tlp_probe_in_flight = true`, records `tlp_high_seq = snd_nxt`,
    /// increments telemetry counters, and returns `Some(seg_idx)`.
    pub fn check_tlp_due(&mut self, now_ms: u64) -> Option<usize> {
        let tail_idx = self.peek_tlp_due(now_ms)?;
        self.commit_tlp_probe();
        Some(tail_idx)
    }

    /// Enter congestion recovery once per recovery window when RACK detects a
    /// lost segment (RFC 8985 §7.2). Idempotent while already in `FastRecovery`.
    pub fn enter_rack_loss_recovery(&mut self, now_ms: u64) {
        if self.congestion_state == TcpCongestionState::FastRecovery {
            return;
        }
        let mss = (self.snd_mss as u32).max(1);
        let flight = self.bytes_in_flight().max(mss);
        match &mut self.congestion_data {
            TcpCongestionData::Reno => {
                self.ssthresh = core::cmp::max(flight / 2, 2 * mss);
                self.cwnd = self
                    .ssthresh
                    .saturating_add(3 * mss)
                    .min(TCP_MAX_CWND_BYTES);
            }
            TcpCongestionData::Cubic(cubic) => {
                let cur_segs = (self.cwnd / mss).max(2);
                cubic.w_max_segs = cur_segs;
                cubic.w_last_max_segs = cur_segs;
                cubic.epoch_start_ms = now_ms;
                let reduced = ((flight as u64 * 7) / 10) as u32;
                self.ssthresh = core::cmp::max(reduced, 2 * mss);
                self.cwnd = self.ssthresh.max(2 * mss).min(TCP_MAX_CWND_BYTES);
            }
            TcpCongestionData::Bbr(bbr) => {
                let reduced = core::cmp::max(flight / 2, 2 * mss);
                self.ssthresh = reduced;
                self.cwnd = reduced.min(TCP_MAX_CWND_BYTES);
                bbr.pacing_gain_num = BbrState::DRAIN_PACING_GAIN;
            }
        }
        self.recover = self.snd_nxt;
        self.congestion_state = TcpCongestionState::FastRecovery;
    }

    /// Record a RACK-initiated fast retransmission on this connection.
    #[inline]
    pub fn note_rack_retransmit(&mut self) {
        self.rack_retransmits = self.rack_retransmits.saturating_add(1);
        record_rack_retransmit();
    }
}

/// Global TCP RACK-TLP telemetry snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TcpRackTlpStats {
    /// Total segments marked lost by RACK time-based loss detection.
    pub rack_loss_marked: u64,
    /// Total RACK-initiated retransmissions.
    pub rack_retransmits: u64,
    /// Total Tail Loss Probe (TLP) probes emitted.
    pub tlp_probes_sent: u64,
}

static TCP_RACK_LOSS_MARKED: AtomicU64 = AtomicU64::new(0);
static TCP_RACK_RETRANSMITS: AtomicU64 = AtomicU64::new(0);
static TCP_TLP_PROBES_SENT: AtomicU64 = AtomicU64::new(0);

/// Return a snapshot of global TCP RACK-TLP counters.
pub fn tcp_rack_tlp_stats() -> TcpRackTlpStats {
    TcpRackTlpStats {
        rack_loss_marked: TCP_RACK_LOSS_MARKED.load(Ordering::Relaxed),
        rack_retransmits: TCP_RACK_RETRANSMITS.load(Ordering::Relaxed),
        tlp_probes_sent: TCP_TLP_PROBES_SENT.load(Ordering::Relaxed),
    }
}

/// Record a global RACK retransmission.
#[inline]
pub fn record_rack_retransmit() {
    // lint-fetch-add: allow (monotonic RACK retransmit telemetry counter)
    TCP_RACK_RETRANSMITS.fetch_add(1, Ordering::Relaxed);
}

/// Record a global TLP probe emission.
#[inline]
pub fn record_tlp_probe() {
    // lint-fetch-add: allow (monotonic TLP probe telemetry counter)
    TCP_TLP_PROBES_SENT.fetch_add(1, Ordering::Relaxed);
}

// ============================================================================
// Window Scaling Functions (RFC 7323)
// ============================================================================

/// Calculate the window scale factor needed for a desired window size.
///
/// Returns the minimum shift count (0-14) that allows advertising the desired
/// window within the 16-bit window field.
///
/// # Arguments
///
/// * `desired_wnd` - Desired receive window size in bytes
///
/// # Returns
///
/// Window scale shift count (0-14)
pub fn calc_wscale(desired_wnd: u32) -> u8 {
    if desired_wnd <= u16::MAX as u32 {
        return 0;
    }
    // Find minimum shift to fit desired_wnd in 16 bits
    // desired_wnd >> shift <= 65535
    for shift in 1..=TCP_MAX_WINDOW_SCALE {
        if desired_wnd >> shift <= u16::MAX as u32 {
            return shift;
        }
    }
    TCP_MAX_WINDOW_SCALE
}

/// Decode a received window value using the peer's window scale.
///
/// Applies the scale factor and caps at TCP_MAX_SCALED_WINDOW to prevent
/// overflow and unreasonable window sizes.
///
/// # Arguments
///
/// * `raw` - Raw window value from TCP header (16-bit)
/// * `scale` - Window scale shift count (0-14)
///
/// # Returns
///
/// Scaled window size in bytes
#[inline]
pub fn decode_window(raw: u16, scale: u8) -> u32 {
    let shift = scale.min(TCP_MAX_WINDOW_SCALE);
    // Shift is clamped to 14, raw is 16-bit, so max result is 65535 << 14 = ~1GB
    // which fits in u32 without overflow
    let scaled = (raw as u32) << shift;
    scaled.min(TCP_MAX_SCALED_WINDOW)
}

/// Encode a window value for transmission using our window scale.
///
/// Divides the available window by the scale factor for transmission in
/// the 16-bit window field. If avoid_zero is true and the result would be
/// zero but we have some window available, returns 1 to avoid advertising
/// a zero window incorrectly.
///
/// # Arguments
///
/// * `avail` - Available receive window in bytes
/// * `scale` - Window scale shift count (0-14)
/// * `avoid_zero` - If true, return at least 1 when avail > 0
///
/// # Returns
///
/// Encoded window value for TCP header (16-bit)
#[inline]
pub fn encode_window(avail: u32, scale: u8, avoid_zero: bool) -> u16 {
    let shift = scale.min(TCP_MAX_WINDOW_SCALE);
    let mut w = avail >> shift;
    // Avoid advertising zero window when we have some space
    if avoid_zero && w == 0 && avail > 0 {
        w = 1;
    }
    w.min(u16::MAX as u32) as u16
}

// ============================================================================
// RTT Estimation and Retransmission (RFC 6298)
// ============================================================================

/// Clock granularity (G) in microseconds for RTO calculation.
/// RFC 6298 recommends 100ms or finer; we use 100ms.
const RTO_CLOCK_GRANULARITY_US: u64 = 100_000;

/// Smoothing factor alpha = 1/8 for SRTT calculation.
const RTT_ALPHA_NUM: u64 = 1;
const RTT_ALPHA_DEN: u64 = 8;

/// Variance factor beta = 1/4 for RTTVAR calculation.
const RTT_BETA_NUM: u64 = 1;
const RTT_BETA_DEN: u64 = 4;

/// Multiplier K = 4 for RTO variance term.
const RTT_K: u64 = 4;

/// Update RTT estimates and compute RTO per RFC 6298.
///
/// This function implements the standard TCP RTT estimation algorithm:
/// - First sample: SRTT = R, RTTVAR = R/2
/// - Subsequent:   RTTVAR = (1-β)×RTTVAR + β×|SRTT - R|
///                 SRTT = (1-α)×SRTT + α×R
/// - RTO = SRTT + max(G, K×RTTVAR)
///
/// Where α = 1/8, β = 1/4, K = 4, G = 100ms
///
/// # Arguments
///
/// * `tcb` - TCP control block to update
/// * `sample_us` - RTT sample in microseconds
///
/// # Security
///
/// - RTO is clamped to [TCP_MIN_RTO_MS, TCP_MAX_RTO_MS] to prevent
///   both too-aggressive retransmission and unbounded delays.
pub fn update_rtt(tcb: &mut TcpControlBlock, sample_us: u64) {
    // Reject zero or unreasonably large samples (> 10 minutes)
    if sample_us == 0 || sample_us > 600_000_000 {
        return;
    }

    if tcb.rack_min_rtt_us == 0 || sample_us < tcb.rack_min_rtt_us {
        tcb.rack_min_rtt_us = sample_us;
    }

    if tcb.srtt_us == 0 {
        // First RTT measurement (RFC 6298 Section 2.2)
        tcb.srtt_us = sample_us;
        tcb.rttvar_us = sample_us / 2;
    } else {
        // Subsequent measurements (RFC 6298 Section 2.3)
        let srtt = tcb.srtt_us;
        let rttvar = tcb.rttvar_us;

        // Compute absolute RTT error: |SRTT - R|
        let rtt_err = if srtt > sample_us {
            srtt - sample_us
        } else {
            sample_us - srtt
        };

        // RTTVAR = (1 - β)×RTTVAR + β×|SRTT - R|
        // Using integer arithmetic: (3×RTTVAR + error) / 4
        tcb.rttvar_us =
            ((RTT_BETA_DEN - RTT_BETA_NUM) * rttvar + RTT_BETA_NUM * rtt_err) / RTT_BETA_DEN;

        // SRTT = (1 - α)×SRTT + α×R
        // Using integer arithmetic: (7×SRTT + sample) / 8
        tcb.srtt_us =
            ((RTT_ALPHA_DEN - RTT_ALPHA_NUM) * srtt + RTT_ALPHA_NUM * sample_us) / RTT_ALPHA_DEN;
    }

    // RTO = SRTT + max(G, K×RTTVAR)
    let variance_term = RTT_K.saturating_mul(tcb.rttvar_us);
    let rto_us = tcb
        .srtt_us
        .saturating_add(core::cmp::max(RTO_CLOCK_GRANULARITY_US, variance_term));

    // Convert to milliseconds and clamp to valid range
    let rto_ms = (rto_us / 1000).clamp(TCP_MIN_RTO_MS, TCP_MAX_RTO_MS);
    tcb.rto_ms = rto_ms;
}

/// Process incoming ACK: advance snd_una, clean send buffer, sample RTT.
///
/// This function implements ACK processing per RFC 793 with RFC 6298
/// RTT sampling (Karn's algorithm - don't sample retransmitted segments).
///
/// Returns `AckUpdate` for congestion control decisions.
///
/// # Arguments
///
/// * `tcb` - TCP control block to update
/// * `ack_num` - ACK number from incoming segment
/// * `now_ms` - Current monotonic time in milliseconds
///
/// # Effects
///
/// - Removes fully acknowledged segments from send_buffer
/// - Samples RTT from first non-retransmitted acknowledged segment
/// - Updates snd_una to new acknowledgment point
/// - Resets retries counter on progress (new ACK)
///
/// # Security
///
/// - Uses seq_gt() for wraparound-safe sequence comparison
/// - Karn's algorithm prevents RTT corruption from retransmissions
///
/// # Precondition (caller-enforced; R184-7)
///
/// This function assumes `snd_una < ack_num <= snd_nxt` — i.e. the ACK
/// acknowledges data actually sent. It does NOT itself reject a fabricated
/// future ACK (`ack_num > snd_nxt`); the RFC 793 §3.9 acceptability test that
/// bounds `ack_num <= snd_nxt` (inclusive) is enforced by EVERY caller before
/// this runs — the socket-layer per-state ACK guards
/// (`socket.rs` established/FIN_WAIT/CLOSING/etc.: `seq_ge(snd_nxt, ack_num)`)
/// and the exact `ack_num == snd_nxt` handshake/SYN-cookie gates. A future
/// caller that invokes `handle_ack` WITHOUT that guard would let a crafted ACK
/// clear the send buffer and advance `snd_una` past `snd_nxt` (data loss). R184-7
/// was audited as a HIGH on this function in isolation and verified a FALSE
/// POSITIVE precisely because all 10 production callers guard it; this note
/// pins the contract so the guard is not dropped by a future caller.
pub fn handle_ack(tcb: &mut TcpControlBlock, ack_num: u32, now_ms: u64) -> AckUpdate {
    let mut update = AckUpdate::default();

    // Enforce the RFC 793 acceptability boundary at this
    // shared helper as well as at callers.  A future or corrupted ACK must not
    // advance `snd_una` past `snd_nxt` or clear live send-buffer data merely
    // because a new caller forgot the outer precondition.
    if seq_gt(ack_num, tcb.snd_nxt) {
        return update;
    }

    // Any ACK from the peer (including duplicate ACKs from keepalive or
    // zero-window probe responses) proves the connection is alive — reset the
    // keepalive and unanswered zero-window probe counters and refresh activity.
    tcb.keepalive_probes_sent = 0;
    tcb.keepalive_last_probe_ms = 0;
    tcb.keepalive_ack_generation = tcb.keepalive_ack_generation.wrapping_add(1);
    tcb.zwp_unanswered_probes = 0;
    tcb.last_activity = now_ms;

    if seq_gt(ack_num, tcb.snd_una) {
        // New ACK - advances the acknowledgment point
        // REVIEW FIX: RTO completion suppression requires proof of
        // forward progress. Duplicate ACKs still prove liveness for keepalive,
        // but cannot cancel loss recovery for the unchanged oldest target.
        tcb.peer_ack_generation = tcb.peer_ack_generation.wrapping_add(1);
        update.newly_acked = ack_num.wrapping_sub(tcb.snd_una);

        let mut rtt_sampled = false;

        // Remove fully acknowledged segments from send buffer
        while let Some(seg) = tcb.send_buffer.front() {
            // Segment end sequence = seq + data.len()
            let end_seq = seg.seq.wrapping_add(seg.data.len() as u32);

            // Check if entire segment is acknowledged (ack_num >= end_seq)
            if !seq_ge(ack_num, end_seq) {
                // This segment is not fully acknowledged yet
                break;
            }

            // Pop the acknowledged segment
            let seg = tcb.send_buffer.pop_front().unwrap();
            // Decrement byte counter to track cumulative buffer size.
            tcb.send_buffer_bytes = tcb.send_buffer_bytes.saturating_sub(seg.data.len());

            // Virtual egress may return the ACK before the retransmit
            // completion publishes its send timestamp. The RTT is ambiguous.
            let retransmitted = seg.retrans_count > 0 || seg.retransmit_in_flight;
            tcb.rack_update_on_delivery(seg.sent_at, end_seq, retransmitted, now_ms);

            // Karn's algorithm: only sample RTT from non-retransmitted segments
            // This prevents RTT estimate corruption from ambiguous RTT samples
            if !rtt_sampled && !retransmitted {
                let rtt_ms = now_ms.saturating_sub(seg.sent_at);
                // Convert to microseconds (cap to prevent overflow)
                let rtt_us = rtt_ms.saturating_mul(1000);
                update_rtt(tcb, rtt_us);
                rtt_sampled = true;
            }
        }

        // If `ack_num` partially acknowledges the new front segment (e.g., an
        // oversized TFO SYN segment whose replacement split failed under OOM or
        // whose wire send was capped to the negotiated MSS), trim the acknowledged
        // prefix in place without allocating so retries never resend acknowledged
        // bytes and forward progress continues.
        let mut mark_front_pending = false;
        let mut trimmed_front = false;
        if let Some(front) = tcb.send_buffer.get_mut(0) {
            if seq_gt(ack_num, front.seq) {
                let acked_prefix = (ack_num.wrapping_sub(front.seq) as usize).min(front.data.len());
                if acked_prefix > 0 {
                    front.data.drain_prefix(acked_prefix);
                    front.seq = ack_num;
                    front.retransmit_in_flight = false;
                    front.retransmit_requires_rto = false;
                    front.clear_tx_rejection();
                    if tcb.snd_wnd > 0 && tcb.pending_handshake.is_none() {
                        mark_front_pending = true;
                    }
                    tcb.send_buffer_bytes = tcb.send_buffer_bytes.saturating_sub(acked_prefix);
                    trimmed_front = true;
                }
            }
        }
        if trimmed_front {
            tcb.send_buffer.clear_front_paced_pending();
        }
        if mark_front_pending {
            tcb.send_buffer.set_retransmit_pending(0, true);
        }

        // Update send unacknowledged pointer
        tcb.snd_una = ack_num;

        // Clear any in-flight Tail Loss Probe once its high watermark is ACKed.
        if tcb.tlp_probe_in_flight && seq_ge(ack_num, tcb.tlp_high_seq) {
            tcb.tlp_probe_in_flight = false;
        }
        if tcb.send_buffer.is_empty() {
            tcb.tlp_pto_deadline_ms = 0;
            tcb.rack_loss_timer_ms = 0;
        } else {
            tcb.arm_tlp_timer(now_ms);
        }

        // Reset consecutive retransmission counter on progress
        tcb.retries = 0;
    } else if ack_num == tcb.snd_una {
        // Duplicate ACK - same ACK number as before
        update.duplicate = true;
    }

    update
}

// ============================================================================
// Congestion Control (RFC 5681)
// ============================================================================

/// Update congestion control state per RFC 5681.
///
/// Called after ACK processing to adjust cwnd and detect fast retransmit.
///
/// # Arguments
///
/// * `tcb` - TCP control block to update
/// * `acked_bytes` - Number of newly acknowledged bytes (0 for duplicate ACK)
/// * `duplicate_ack` - True if this was a duplicate ACK
///
/// # Returns
///
/// `CongestionAction::FastRetransmit` if 3 duplicate ACKs detected,
/// otherwise `CongestionAction::None`.
///
/// # Algorithm
///
/// **Slow Start** (cwnd < ssthresh):
/// - cwnd += min(N, SMSS) where N is newly acked bytes
///
/// **Congestion Avoidance** (cwnd >= ssthresh):
/// - cwnd += SMSS * SMSS / cwnd (approximately 1 MSS per RTT)
///
/// **Fast Recovery** (RFC 5681 Section 3.2 + NewReno):
/// - On 3rd duplicate ACK: ssthresh = max(FlightSize/2, 2*SMSS)
/// - cwnd = ssthresh + 3*SMSS, trigger fast retransmit
/// - On each additional duplicate ACK: cwnd += SMSS
/// - R55-1: On partial ACK (ack < recover): stay in FR, retransmit next
/// - On full ACK (ack >= recover): exit fast recovery, cwnd = ssthresh
pub fn update_congestion_control(
    tcb: &mut TcpControlBlock,
    acked_bytes: u32,
    duplicate_ack: bool,
    ack_num: u32,
    now_ms: u64,
) -> CongestionAction {
    let mss = (tcb.snd_mss as u32).max(1);

    if acked_bytes > 0 {
        // New data acknowledged - reset duplicate ACK counter
        tcb.dup_ack_count = 0;

        match tcb.congestion_data {
            TcpCongestionData::Bbr(_) => {
                return update_bbr_on_ack(tcb, acked_bytes, ack_num, now_ms, mss);
            }
            TcpCongestionData::Cubic(_) => {
                return update_cubic_on_ack(tcb, acked_bytes, ack_num, now_ms, mss);
            }
            TcpCongestionData::Reno => {}
        }

        match tcb.congestion_state {
            TcpCongestionState::SlowStart => {
                // Slow start: exponential growth
                // cwnd += min(N, SMSS) for each ACK
                let growth = core::cmp::min(acked_bytes, mss).max(1);
                tcb.cwnd = tcb.cwnd.saturating_add(growth).min(TCP_MAX_CWND_BYTES);

                // Transition to congestion avoidance when cwnd >= ssthresh
                if tcb.cwnd >= tcb.ssthresh {
                    tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
                }
            }
            TcpCongestionState::CongestionAvoidance => {
                // RFC 5681: Congestion avoidance - linear growth
                // cwnd += SMSS * SMSS / cwnd (approximately 1 MSS per RTT)
                let increment = mss.saturating_mul(mss).saturating_div(tcb.cwnd.max(1));
                tcb.cwnd = tcb
                    .cwnd
                    .saturating_add(increment.max(1))
                    .min(TCP_MAX_CWND_BYTES);
            }
            TcpCongestionState::FastRecovery => {
                // NewReno partial ACK handling
                if seq_ge(ack_num, tcb.recover) {
                    // Full ACK: all data sent before entering FR is acknowledged
                    // Exit fast recovery and deflate cwnd
                    tcb.cwnd = tcb.ssthresh.max(mss);
                    tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
                    return CongestionAction::None;
                } else {
                    // Partial ACK: some but not all FR data acknowledged
                    // Stay in fast recovery, deflate cwnd, retransmit next
                    // cwnd = ssthresh + 3*MSS - acked_bytes (deflate for acked data)
                    tcb.cwnd = tcb
                        .ssthresh
                        .saturating_add(3 * mss)
                        .saturating_sub(acked_bytes)
                        .max(mss);
                    return CongestionAction::RetransmitNext;
                }
            }
        }

        return CongestionAction::None;
    }

    // Handle duplicate ACKs
    if duplicate_ack {
        tcb.dup_ack_count = tcb.dup_ack_count.saturating_add(1);

        // Only enter fast recovery if not already in it (RFC 6582).
        // After a partial ACK, dup_ack_count resets to 0, so subsequent dup ACKs
        // would hit this branch again. The state check prevents re-cutting ssthresh.
        if tcb.congestion_state != TcpCongestionState::FastRecovery {
            // RFC 3042 Limited Transmit on first/second duplicate ACK.
            if tcb.dup_ack_count <= 2 {
                let flight = tcb.bytes_in_flight();
                if flight.saturating_add(mss) <= tcb.cwnd.saturating_add(2 * mss) {
                    return CongestionAction::LimitedTransmit;
                }
            }

            if tcb.dup_ack_count == 3 {
                // Triple duplicate ACK - enter fast retransmit/recovery
                let flight = tcb.bytes_in_flight().max(mss);
                match &mut tcb.congestion_data {
                    TcpCongestionData::Reno => {
                        // RFC 5681 §3.2: beta = 0.5
                        tcb.ssthresh = core::cmp::max(flight / 2, 2 * mss);
                        tcb.cwnd = tcb.ssthresh.saturating_add(3 * mss);
                    }
                    TcpCongestionData::Cubic(cubic) => {
                        // RFC 8312 §4.5 / §4.6: beta_cubic = 0.7 with fast convergence
                        let cur_segs = (tcb.cwnd / mss).max(2);
                        let mut w_max = cur_segs;
                        if w_max < cubic.w_last_max_segs {
                            cubic.w_last_max_segs = w_max;
                            // Fast convergence: W_max = W_max * (1 + beta) / 2 = 0.85 * W_max
                            w_max = ((w_max as u64 * 17) / 20).max(2) as u32;
                        } else {
                            cubic.w_last_max_segs = w_max;
                        }
                        cubic.w_max_segs = w_max;
                        cubic.epoch_start_ms = 0;
                        let reduced = ((flight as u64 * 7) / 10) as u32;
                        tcb.ssthresh = core::cmp::max(reduced, 2 * mss);
                        tcb.cwnd = tcb.ssthresh.saturating_add(3 * mss);
                    }
                    TcpCongestionData::Bbr(_) => {
                        // BBR is rate/BDP-based: do not collapse ssthresh/cwnd on single loss;
                        // hold cwnd near flight during fast recovery and restore BDP on exit.
                        tcb.ssthresh = core::cmp::max(tcb.cwnd, 4 * mss);
                        tcb.cwnd = core::cmp::max(flight.saturating_add(mss), 4 * mss);
                    }
                }
                tcb.congestion_state = TcpCongestionState::FastRecovery;
                tcb.recover = tcb.snd_nxt;
                return CongestionAction::FastRetransmit;
            }
        }

        // Window inflation on any dup ACK during fast recovery (RFC 6582).
        if tcb.congestion_state == TcpCongestionState::FastRecovery && tcb.dup_ack_count > 0 {
            tcb.cwnd = tcb.cwnd.saturating_add(mss).min(TCP_MAX_CWND_BYTES);
        }
    }

    CongestionAction::None
}

/// CUBIC ACK processing (RFC 8312).
fn update_cubic_on_ack(
    tcb: &mut TcpControlBlock,
    acked_bytes: u32,
    ack_num: u32,
    now_ms: u64,
    mss: u32,
) -> CongestionAction {
    match tcb.congestion_state {
        TcpCongestionState::SlowStart => {
            let growth = core::cmp::min(acked_bytes, mss).max(1);
            tcb.cwnd = tcb.cwnd.saturating_add(growth).min(TCP_MAX_CWND_BYTES);
            if tcb.cwnd >= tcb.ssthresh {
                tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
                if let TcpCongestionData::Cubic(ref mut cubic) = tcb.congestion_data {
                    cubic.epoch_start_ms = 0;
                }
            }
            CongestionAction::None
        }
        TcpCongestionState::FastRecovery => {
            if seq_ge(ack_num, tcb.recover) {
                tcb.cwnd = tcb.ssthresh.max(mss);
                tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
                if let TcpCongestionData::Cubic(ref mut cubic) = tcb.congestion_data {
                    cubic.epoch_start_ms = 0;
                }
                CongestionAction::None
            } else {
                tcb.cwnd = tcb
                    .ssthresh
                    .saturating_add(3 * mss)
                    .saturating_sub(acked_bytes)
                    .max(mss);
                CongestionAction::RetransmitNext
            }
        }
        TcpCongestionState::CongestionAvoidance => {
            let rtt_ms = (tcb.srtt_us / 1000).max(1);
            let cwnd_segs = (tcb.cwnd / mss).max(1);
            if let TcpCongestionData::Cubic(ref mut cubic) = tcb.congestion_data {
                if cubic.epoch_start_ms == 0 {
                    cubic.epoch_start_ms = now_ms.max(1);
                    if cwnd_segs < cubic.w_max_segs {
                        // K = cbrt((W_max - cwnd) / C) seconds, C = 0.4 => 1/C = 2.5
                        // In milliseconds: K_ms = cbrt((W_max - cwnd) * 2_500_000_000)
                        let diff = (cubic.w_max_segs - cwnd_segs) as u64;
                        cubic.k_ms = integer_cbrt_u64(diff.saturating_mul(2_500_000_000));
                        cubic.origin_point_segs = cubic.w_max_segs;
                    } else {
                        cubic.k_ms = 0;
                        cubic.origin_point_segs = cwnd_segs;
                    }
                }

                let t_ms = now_ms.saturating_sub(cubic.epoch_start_ms);
                let t_plus_rtt_ms = t_ms.saturating_add(rtt_ms);
                let dt_ms = if t_plus_rtt_ms >= cubic.k_ms {
                    t_plus_rtt_ms - cubic.k_ms
                } else {
                    cubic.k_ms - t_plus_rtt_ms
                };
                // C * (dt_s)^3 = 0.4 * (dt_ms / 1000)^3 = 4 * dt_ms^3 / 10_000_000_000
                let dt_clamped = dt_ms.min(1_000_000) as u128;
                let delta_segs = ((4u128 * dt_clamped * dt_clamped * dt_clamped)
                    / 10_000_000_000u128)
                    .min(u32::MAX as u128) as u32;
                let w_cubic = if t_plus_rtt_ms >= cubic.k_ms {
                    cubic.origin_point_segs.saturating_add(delta_segs)
                } else {
                    cubic.origin_point_segs.saturating_sub(delta_segs)
                };

                // RFC 8312 §4.2 TCP-friendly region:
                // W_est(t) = W_max * 0.7 + (3 * 0.3 / 1.7) * (t / RTT)
                let w_base = ((cubic.w_max_segs as u64 * 7) / 10) as u32;
                let rtt_elapsed = (t_ms / rtt_ms).min(u32::MAX as u64);
                let w_est = w_base.saturating_add(((rtt_elapsed * 9) / 17) as u32);
                let target_segs = core::cmp::max(w_cubic, w_est);

                // RFC 8312 / Linux `cnt >= 2`: cap per-ACK cwnd growth to at most
                // half an MSS so long idle or app-limited epochs cannot burst cwnd.
                let max_per_ack = (mss / 2).max(1);
                let increment = if target_segs > cwnd_segs {
                    // Grow toward target over 1 RTT (~cwnd_segs ACKs)
                    let gap_bytes = (target_segs - cwnd_segs).saturating_mul(mss);
                    let per_ack = gap_bytes / cwnd_segs.max(1);
                    per_ack
                        .max(mss.saturating_mul(mss) / tcb.cwnd.max(1))
                        .clamp(1, max_per_ack)
                } else {
                    // Concave floor: minimal additive probe
                    let reno_inc = mss.saturating_mul(mss) / tcb.cwnd.max(1);
                    (reno_inc / 10).clamp(1, max_per_ack)
                };
                tcb.cwnd = tcb.cwnd.saturating_add(increment).min(TCP_MAX_CWND_BYTES);
            }
            CongestionAction::None
        }
    }
}

/// BBR ACK processing (bottleneck bandwidth & min-RTT model).
fn update_bbr_on_ack(
    tcb: &mut TcpControlBlock,
    acked_bytes: u32,
    ack_num: u32,
    now_ms: u64,
    mss: u32,
) -> CongestionAction {
    let mut action = CongestionAction::None;
    if tcb.congestion_state == TcpCongestionState::FastRecovery {
        if seq_ge(ack_num, tcb.recover) {
            tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
        } else {
            action = CongestionAction::RetransmitNext;
        }
    }

    let rtt_sample_us = if tcb.srtt_us > 0 {
        tcb.srtt_us
    } else {
        10_000 // 10ms fallback prior to first RTT sample
    };

    let bytes_in_flight = tcb.bytes_in_flight();
    if let TcpCongestionData::Bbr(ref mut bbr) = tcb.congestion_data {
        bbr.delivered_bytes = bbr.delivered_bytes.saturating_add(acked_bytes as u64);
        if bbr.rate_window_start_ms == 0 {
            bbr.rate_window_start_ms = now_ms;
        }
        bbr.rate_window_bytes = bbr.rate_window_bytes.saturating_add(acked_bytes as u64);

        // Update min-RTT filter (10s window).
        let rt_prop_expired = bbr.rt_prop_us == 0
            || now_ms.saturating_sub(bbr.rt_prop_stamp_ms) >= BbrState::RT_PROP_FILTER_MS;
        if bbr.rt_prop_us == 0 || rtt_sample_us <= bbr.rt_prop_us || rt_prop_expired {
            bbr.rt_prop_us = rtt_sample_us.max(1_000);
            bbr.rt_prop_stamp_ms = now_ms;
        }

        // Compute delivery-rate sample in bytes/sec.
        let elapsed_ms = now_ms.saturating_sub(bbr.rate_window_start_ms);
        let rtt_ms = (bbr.rt_prop_us / 1000).max(1);
        let sample_bps = if elapsed_ms >= rtt_ms {
            let bps = ((bbr.rate_window_bytes as u128) * 1_000u128) / (elapsed_ms as u128);
            bbr.rate_window_start_ms = now_ms;
            bbr.rate_window_bytes = 0;
            bps.min(u64::MAX as u128) as u64
        } else {
            // Instantaneous lower-bound sample when ACKs arrive within one RTT
            let denom_us = bbr.rt_prop_us.max(1_000) as u128;
            let bps = ((bbr.rate_window_bytes as u128) * 1_000_000u128) / denom_us;
            bps.min(u64::MAX as u128) as u64
        };

        if sample_bps >= bbr.btl_bw_bps {
            bbr.btl_bw_bps = sample_bps;
        } else if elapsed_ms >= rtt_ms {
            // Gentle EWMA decay (15/16) when rate drops over a full RTT window
            bbr.btl_bw_bps = (bbr.btl_bw_bps / 16)
                .saturating_mul(15)
                .saturating_add(sample_bps / 16);
        }

        // State transitions: Startup -> Drain -> ProbeBw <-> ProbeRtt
        match bbr.mode {
            BbrMode::Startup => {
                bbr.pacing_gain_num = BbrState::STARTUP_PACING_GAIN;
                bbr.cwnd_gain_num = BbrState::HIGH_CWND_GAIN;
                // Check for full pipe (3 rounds without >= 25% bandwidth increase)
                let growth_threshold =
                    (bbr.full_bw_bps.saturating_mul(5) / 4).max(bbr.full_bw_bps.saturating_add(1));
                if bbr.btl_bw_bps >= growth_threshold && bbr.btl_bw_bps > 0 {
                    bbr.full_bw_bps = bbr.btl_bw_bps;
                    bbr.full_bw_count = 0;
                } else if elapsed_ms >= rtt_ms {
                    bbr.full_bw_count = bbr.full_bw_count.saturating_add(1);
                    if bbr.full_bw_count >= 3 {
                        bbr.mode = BbrMode::Drain;
                        bbr.pacing_gain_num = BbrState::DRAIN_PACING_GAIN;
                        bbr.cwnd_gain_num = BbrState::GAIN_UNIT;
                    }
                }
            }
            BbrMode::Drain => {
                bbr.pacing_gain_num = BbrState::DRAIN_PACING_GAIN;
                // Use 1.0x BDP cwnd gain during Drain so backlogged senders
                // reduce bytes_in_flight down to BDP even without timer pacing.
                bbr.cwnd_gain_num = BbrState::GAIN_UNIT;
                let bdp = (((bbr.btl_bw_bps as u128) * (bbr.rt_prop_us as u128)) / 1_000_000u128)
                    .min(TCP_MAX_CWND_BYTES as u128) as u32;
                if bytes_in_flight <= bdp.max(4 * mss) {
                    bbr.mode = BbrMode::ProbeBw;
                    bbr.cycle_idx = 0;
                    bbr.cycle_stamp_ms = now_ms;
                    bbr.pacing_gain_num = BbrState::PROBE_BW_GAINS[0];
                    bbr.cwnd_gain_num = BbrState::HIGH_CWND_GAIN;
                }
            }
            BbrMode::ProbeBw => {
                if rt_prop_expired && now_ms > 0 {
                    bbr.mode = BbrMode::ProbeRtt;
                    bbr.pacing_gain_num = BbrState::GAIN_UNIT;
                    bbr.cwnd_gain_num = BbrState::GAIN_UNIT;
                    bbr.probe_rtt_done_ms = now_ms.saturating_add(BbrState::PROBE_RTT_DURATION_MS);
                } else if now_ms.saturating_sub(bbr.cycle_stamp_ms) >= rtt_ms {
                    bbr.cycle_idx = (bbr.cycle_idx + 1) % (BbrState::PROBE_BW_GAINS.len() as u8);
                    bbr.cycle_stamp_ms = now_ms;
                    bbr.pacing_gain_num = BbrState::PROBE_BW_GAINS[bbr.cycle_idx as usize];
                    bbr.cwnd_gain_num = BbrState::HIGH_CWND_GAIN;
                }
            }
            BbrMode::ProbeRtt => {
                bbr.pacing_gain_num = BbrState::GAIN_UNIT;
                bbr.cwnd_gain_num = BbrState::GAIN_UNIT;
                if now_ms >= bbr.probe_rtt_done_ms {
                    bbr.rt_prop_stamp_ms = now_ms;
                    bbr.mode = BbrMode::ProbeBw;
                    bbr.cycle_idx = 0;
                    bbr.cycle_stamp_ms = now_ms;
                    bbr.pacing_gain_num = BbrState::PROBE_BW_GAINS[0];
                    bbr.cwnd_gain_num = BbrState::HIGH_CWND_GAIN;
                }
            }
        }

        // Compute target pacing rate and BDP-based cwnd.
        bbr.pacing_rate_bps = ((bbr.btl_bw_bps as u128 * bbr.pacing_gain_num as u128)
            / (BbrState::GAIN_UNIT as u128))
            .min(u64::MAX as u128) as u64;

        let target_cwnd = if bbr.mode == BbrMode::ProbeRtt {
            4 * mss
        } else {
            let bdp = ((bbr.btl_bw_bps as u128) * (bbr.rt_prop_us as u128)) / 1_000_000u128;
            let gained = (bdp * bbr.cwnd_gain_num as u128) / (BbrState::GAIN_UNIT as u128);
            let min_cwnd = (4 * mss) as u128;
            gained.max(min_cwnd).min(TCP_MAX_CWND_BYTES as u128) as u32
        };

        if tcb.congestion_state != TcpCongestionState::FastRecovery {
            if bbr.mode == BbrMode::ProbeRtt {
                tcb.cwnd = target_cwnd;
            } else if tcb.cwnd < target_cwnd {
                tcb.cwnd = core::cmp::min(tcb.cwnd.saturating_add(acked_bytes), target_cwnd);
            } else {
                tcb.cwnd = target_cwnd;
            }
            tcb.congestion_state = if bbr.mode == BbrMode::Startup {
                TcpCongestionState::SlowStart
            } else {
                TcpCongestionState::CongestionAvoidance
            };
        }
    }

    action
}

/// Handle retransmission timeout - enter loss recovery (RFC 5681 Section 3.1).
///
/// Called when RTO expires and a segment is retransmitted.
///
/// # Effects
///
/// - ssthresh = max(FlightSize/2, 2*SMSS)
/// - cwnd = 1*SMSS (back to slow start)
/// - congestion_state = SlowStart
/// - dup_ack_count = 0
/// - recover = snd_nxt (R55-1: reset recovery point)
pub fn handle_retransmission_timeout(tcb: &mut TcpControlBlock) {
    let mss = (tcb.snd_mss as u32).max(1);
    let flight = tcb.bytes_in_flight().max(mss);
    match &mut tcb.congestion_data {
        TcpCongestionData::Reno => {
            tcb.ssthresh = core::cmp::max(flight / 2, 2 * mss);
        }
        TcpCongestionData::Cubic(cubic) => {
            cubic.w_max_segs = (tcb.cwnd / mss).max(2);
            cubic.w_last_max_segs = cubic.w_max_segs;
            cubic.epoch_start_ms = 0;
            let reduced = ((flight as u64 * 7) / 10) as u32;
            tcb.ssthresh = core::cmp::max(reduced, 2 * mss);
        }
        TcpCongestionData::Bbr(bbr) => {
            bbr.mode = BbrMode::Startup;
            bbr.pacing_gain_num = BbrState::STARTUP_PACING_GAIN;
            bbr.cwnd_gain_num = BbrState::HIGH_CWND_GAIN;
            bbr.full_bw_count = 0;
            tcb.ssthresh = core::cmp::max(flight / 2, 2 * mss);
        }
    }
    tcb.cwnd = mss; // Back to 1 SMSS
    tcb.congestion_state = TcpCongestionState::SlowStart;
    tcb.recover = tcb.snd_nxt; // Reset recovery point
    tcb.dup_ack_count = 0;
    tcb.tlp_probe_in_flight = false;
    tcb.tlp_pto_deadline_ms = 0;
    tcb.rack_loss_timer_ms = 0;
}

/// RFC 2861 idle cwnd validation to prevent stale bursts.
///
/// A TCP connection is considered "idle" when no data is in flight and no
/// data has been sent for at least one RTO period. After idle periods, cwnd
/// may no longer reflect current network conditions, so we reduce it to avoid
/// congestion bursts.
///
/// # Algorithm
///
/// - After first idle RTO: cap cwnd at initial window (IW)
/// - For each additional idle RTO: halve cwnd until ssthresh floor
/// - If cwnd falls to or below ssthresh, re-enter slow start
///
/// # Arguments
///
/// * `tcb` - TCP control block to validate
/// * `now_ms` - Current monotonic time in milliseconds
///
/// # Security
///
/// Prevents connections from bursting with a stale (potentially large) cwnd
/// after being idle, which could cause network congestion or self-induced
/// packet loss.
#[inline]
pub fn validate_cwnd_after_idle(tcb: &mut TcpControlBlock, now_ms: u64) {
    // Skip if no activity recorded yet or invalid RTO
    if tcb.last_activity == 0 || tcb.rto_ms == 0 {
        return;
    }

    // RFC 2861: Not idle if there is still outstanding data in flight
    if tcb.bytes_in_flight() > 0 {
        return;
    }

    let idle_ms = now_ms.saturating_sub(tcb.last_activity);
    if idle_ms < tcb.rto_ms {
        // Not idle yet - no adjustment needed
        return;
    }

    let iw = initial_cwnd(tcb.snd_mss);
    let idle_rtos = idle_ms / tcb.rto_ms;

    // First idle RTO: collapse inflated cwnd to initial window
    let mut new_cwnd = core::cmp::min(tcb.cwnd, iw);

    // Additional RTOs: exponential decay toward ssthresh floor
    if idle_rtos > 1 && new_cwnd > tcb.ssthresh {
        let floor = core::cmp::max(tcb.ssthresh, tcb.snd_mss as u32).max(1);
        for _ in 1..idle_rtos {
            if new_cwnd <= floor {
                break;
            }
            new_cwnd = new_cwnd.saturating_div(2).max(floor);
        }
    }

    // Reset algorithm-specific epoch / rate timers across idle intervals so
    // CUBIC does not extrapolate across idle time and BBR restarts its rate window.
    match &mut tcb.congestion_data {
        TcpCongestionData::Reno => {}
        TcpCongestionData::Cubic(cubic) => {
            cubic.epoch_start_ms = 0;
        }
        TcpCongestionData::Bbr(bbr) => {
            bbr.rate_window_start_ms = 0;
            bbr.rate_window_bytes = 0;
        }
    }

    // Apply reduction if cwnd decreased
    if new_cwnd < tcb.cwnd {
        tcb.cwnd = new_cwnd;
        // Re-enter slow start if cwnd fell to or below ssthresh
        if tcb.cwnd <= tcb.ssthresh {
            tcb.congestion_state = TcpCongestionState::SlowStart;
        }
    }
}

// ============================================================================
// TCP Errors
// ============================================================================

/// Errors that can occur during TCP processing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpError {
    /// Packet is too short
    Truncated,
    /// Invalid header length (data offset)
    InvalidHeaderLen,
    /// Invalid flags combination
    InvalidFlags,
    /// Checksum verification failed
    BadChecksum,
    /// Connection refused (RST received)
    ConnectionRefused,
    /// Connection reset by peer
    ConnectionReset,
    /// Connection timed out
    Timeout,
    /// Invalid state for operation
    InvalidState,
    /// No route to host
    NoRoute,
    /// Address already in use
    AddressInUse,
    /// Connection already exists
    ConnectionExists,
    /// Not connected
    NotConnected,
    /// Resource temporarily unavailable
    WouldBlock,
    /// Invalid sequence number
    InvalidSeq,
    /// TCP header plus payload exceeds the IPv4 pseudo-header u16 length.
    SegmentTooLong,
    /// TCP option serialization exceeded the 60-byte header limit.
    OptionsTooLong,
    /// Fallible segment storage reservation failed.
    AllocationFailed,
}

/// Result type for TCP operations
pub type TcpResult<T> = Result<T, TcpError>;

// ============================================================================
// TCP Statistics
// ============================================================================

/// TCP stack statistics
#[derive(Debug, Default)]
pub struct TcpStats {
    /// Total segments received
    pub rx_segments: AtomicU64,
    /// Total segments sent
    pub tx_segments: AtomicU64,
    /// Segments dropped (invalid)
    pub rx_dropped: AtomicU64,
    /// Checksum errors
    pub checksum_errors: AtomicU64,
    /// Connections established
    pub connections_established: AtomicU64,
    /// Connections reset
    pub connections_reset: AtomicU64,
    /// Retransmissions
    pub retransmissions: AtomicU64,
    /// Segments received out of order
    pub out_of_order: AtomicU64,
}

impl TcpStats {
    /// Create new statistics
    pub const fn new() -> Self {
        Self {
            rx_segments: AtomicU64::new(0),
            tx_segments: AtomicU64::new(0),
            rx_dropped: AtomicU64::new(0),
            checksum_errors: AtomicU64::new(0),
            connections_established: AtomicU64::new(0),
            connections_reset: AtomicU64::new(0),
            retransmissions: AtomicU64::new(0),
            out_of_order: AtomicU64::new(0),
        }
    }
}

// ============================================================================
// TCP Parsing Functions
// ============================================================================

/// Parse TCP header from raw bytes
///
/// # Security
///
/// - Validates minimum header length
/// - Validates data offset field
/// - Does NOT verify checksum (caller must do this)
///
/// # Arguments
///
/// * `data` - Raw TCP segment bytes
///
/// # Returns
///
/// Parsed header on success
pub fn parse_tcp_header(data: &[u8]) -> TcpResult<TcpHeader> {
    // Check minimum length
    if data.len() < TCP_HEADER_MIN_LEN {
        return Err(TcpError::Truncated);
    }

    let src_port = u16::from_be_bytes([data[0], data[1]]);
    let dst_port = u16::from_be_bytes([data[2], data[3]]);
    let seq_num = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let ack_num = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
    let data_offset = (data[12] >> 4) & 0x0F;
    let reserved = data[12] & 0x0F;
    let flags = data[13];
    let window = u16::from_be_bytes([data[14], data[15]]);
    let checksum = u16::from_be_bytes([data[16], data[17]]);
    let urgent_ptr = u16::from_be_bytes([data[18], data[19]]);

    // Validate data offset (must be at least 5 = 20 bytes)
    if data_offset < 5 {
        return Err(TcpError::InvalidHeaderLen);
    }

    // Validate data offset doesn't exceed packet
    let header_len = (data_offset as usize) * 4;
    if data.len() < header_len {
        return Err(TcpError::Truncated);
    }

    // Validate reserved bits are zero (RFC 793)
    // Note: Modern TCP uses some reserved bits for ECN, so we're lenient here
    if reserved & 0x0E != 0 {
        // Only check bits 1-3, bit 0 is NS flag
        // For strict compliance, could reject here
    }

    Ok(TcpHeader {
        src_port,
        dst_port,
        seq_num,
        ack_num,
        data_offset,
        reserved,
        flags,
        window,
        checksum,
        urgent_ptr,
    })
}

/// Parse TCP options from header
///
/// # Arguments
///
/// * `data` - TCP segment bytes (starting from byte 0)
/// * `header` - Parsed TCP header
///
/// # Returns
///
/// Parsed options
pub fn parse_tcp_options(data: &[u8], header: &TcpHeader) -> TcpOptions {
    let mut options = TcpOptions::default();
    let header_len = header.header_len();

    if header_len <= TCP_HEADER_MIN_LEN || data.len() < header_len {
        return options;
    }

    let opts_data = &data[TCP_HEADER_MIN_LEN..header_len];
    let mut i = 0;

    while i < opts_data.len() {
        match opts_data[i] {
            0 => break,  // End of Option List
            1 => i += 1, // NOP
            2 => {
                // MSS
                if i + 4 <= opts_data.len() && opts_data[i + 1] == 4 {
                    let raw_mss = u16::from_be_bytes([opts_data[i + 2], opts_data[i + 3]]);
                    options.raw_mss = Some(raw_mss);
                    // Clamp to RFC 879 minimum of 536 bytes to prevent
                    // tiny-MSS DoS attacks (CPU/memory amplification via micro-segments)
                    options.mss = Some(raw_mss.max(TCP_DEFAULT_MSS));
                    i += 4;
                } else {
                    break;
                }
            }
            3 => {
                // Window Scale
                if i + 3 <= opts_data.len() && opts_data[i + 1] == 3 {
                    // RFC 7323 mandates maximum shift count of 14.
                    // Values > 14 are treated as 14 to prevent overflow in window calculations.
                    options.window_scale = Some(opts_data[i + 2].min(TCP_MAX_WINDOW_SCALE));
                    i += 3;
                } else {
                    break;
                }
            }
            4 => {
                // SACK Permitted
                if i + 2 <= opts_data.len() && opts_data[i + 1] == 2 {
                    options.sack_permitted = true;
                    i += 2;
                } else {
                    break;
                }
            }
            5 => {
                // SACK Blocks (RFC 2018, kind=5)
                // Format: kind(1) + length(1) + N * (left_edge(4) + right_edge(4))
                // Minimum length is 10 (1 block), (length - 2) must be divisible by 8.
                if i + 2 > opts_data.len() {
                    break;
                }
                let opt_len = opts_data[i + 1] as usize;
                if opt_len < 10 || (opt_len - 2) % 8 != 0 {
                    // Malformed SACK option — skip it safely
                    if let Some(next) = i.checked_add(opt_len.max(2)) {
                        if next <= opts_data.len() {
                            i = next;
                            continue;
                        }
                    }
                    break;
                }
                if i + opt_len > opts_data.len() {
                    break;
                }
                let block_count = (opt_len - 2) / 8;
                let remaining = TCP_SACK_MAX_BLOCKS.saturating_sub(options.sack_blocks.len());
                let count = block_count.min(remaining);
                let mut j = i + 2;
                for _ in 0..count {
                    if j + 8 > opts_data.len() {
                        break;
                    }
                    let left = u32::from_be_bytes([
                        opts_data[j],
                        opts_data[j + 1],
                        opts_data[j + 2],
                        opts_data[j + 3],
                    ]);
                    let right = u32::from_be_bytes([
                        opts_data[j + 4],
                        opts_data[j + 5],
                        opts_data[j + 6],
                        opts_data[j + 7],
                    ]);
                    // Discard invalid blocks where left >= right (wrap-safe)
                    if seq_lt(left, right) {
                        let inserted = options.sack_blocks.push(SackBlock {
                            left_edge: left,
                            right_edge: right,
                        });
                        debug_assert!(inserted, "bounded SACK parser exceeded protocol maximum");
                    }
                    j += 8;
                }
                i += opt_len;
            }
            8 => {
                // Timestamps
                if i + 10 <= opts_data.len() && opts_data[i + 1] == 10 {
                    let ts_val = u32::from_be_bytes([
                        opts_data[i + 2],
                        opts_data[i + 3],
                        opts_data[i + 4],
                        opts_data[i + 5],
                    ]);
                    let ts_ecr = u32::from_be_bytes([
                        opts_data[i + 6],
                        opts_data[i + 7],
                        opts_data[i + 8],
                        opts_data[i + 9],
                    ]);
                    options.timestamps = Some((ts_val, ts_ecr));
                    i += 10;
                } else {
                    break;
                }
            }
            34 => {
                // TCP Fast Open (RFC 7413, kind=34)
                // Len 2 = cookie request; even len in 6..=18 = cookie of (len - 2) bytes.
                if i + 2 > opts_data.len() {
                    break;
                }
                let opt_len = opts_data[i + 1] as usize;
                if opt_len < 2 || i + opt_len > opts_data.len() {
                    break;
                }
                let cookie_len = opt_len - 2;
                if cookie_len == 0
                    || ((TCP_FASTOPEN_COOKIE_MIN..=TCP_FASTOPEN_COOKIE_MAX).contains(&cookie_len)
                        && (cookie_len & 1) == 0)
                {
                    let mut cookie = [0u8; TCP_FASTOPEN_COOKIE_MAX];
                    if cookie_len > 0 {
                        cookie[..cookie_len].copy_from_slice(&opts_data[i + 2..i + opt_len]);
                    }
                    options.fastopen = Some((cookie, cookie_len as u8));
                }
                i += opt_len;
            }
            _ => {
                // Unknown option - skip based on length field with overflow-safe math
                if i + 1 < opts_data.len() {
                    let len = opts_data[i + 1] as usize;
                    // Minimum option length is 2 (kind + length bytes)
                    if len < 2 {
                        break;
                    }
                    // Use checked_add to prevent integer overflow attacks
                    if let Some(next) = i.checked_add(len) {
                        if next <= opts_data.len() {
                            i = next;
                            continue;
                        }
                    }
                    // Overflow or out-of-bounds - stop parsing
                    break;
                } else {
                    break;
                }
            }
        }
    }

    options
}

/// Compute TCP checksum using IPv4 pseudo-header
///
/// # Arguments
///
/// * `src_ip` - Source IPv4 address
/// * `dst_ip` - Destination IPv4 address
/// * `tcp_data` - Complete TCP segment (header + payload)
///
/// # Returns
///
/// TCP checksum value
pub fn compute_tcp_checksum(src_ip: Ipv4Addr, dst_ip: Ipv4Addr, tcp_data: &[u8]) -> u16 {
    try_compute_tcp_checksum(src_ip, dst_ip, tcp_data).unwrap_or(0)
}

/// Checked TCP checksum API. Unlike the compatibility wrapper above, an
/// oversized segment cannot be confused with the valid checksum value zero.
pub fn try_compute_tcp_checksum(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    tcp_data: &[u8],
) -> TcpResult<u16> {
    // Build pseudo-header
    // Checked conversion — reject oversized segments instead of
    // silent truncation (IPv4 prevents >65535 in practice, defense-in-depth).
    let tcp_len = u16::try_from(tcp_data.len()).map_err(|_| TcpError::SegmentTooLong)?;
    let mut pseudo = [0u8; 12];
    pseudo[0..4].copy_from_slice(&src_ip.0);
    pseudo[4..8].copy_from_slice(&dst_ip.0);
    pseudo[8] = 0; // Zero
    pseudo[9] = TCP_PROTO;
    pseudo[10..12].copy_from_slice(&tcp_len.to_be_bytes());

    // Accumulate the pseudo-header and complete TCP segment as
    // raw one's-complement words, then complement exactly once.  The previous
    // implementation added two already-complemented partial checksums and
    // complemented that result again, producing the complement of the wire
    // checksum while its matching verifier repeated the same mistake.
    Ok(calculate_checksum_with_pseudo(&pseudo, tcp_data))
}

/// Verify TCP checksum
///
/// # Arguments
///
/// * `src_ip` - Source IPv4 address
/// * `dst_ip` - Destination IPv4 address
/// * `tcp_data` - Complete TCP segment (header + payload)
///
/// # Returns
///
/// true if checksum is valid
pub fn verify_tcp_checksum(src_ip: Ipv4Addr, dst_ip: Ipv4Addr, tcp_data: &[u8]) -> bool {
    matches!(try_compute_tcp_checksum(src_ip, dst_ip, tcp_data), Ok(0))
}

/// Compute TCP checksum over an IPv6 pseudo-header (RFC 8200 §8.1).
pub fn compute_tcp_checksum_v6(
    src_ip: crate::ipv6::Ipv6Addr,
    dst_ip: crate::ipv6::Ipv6Addr,
    tcp_data: &[u8],
) -> u16 {
    crate::ipv6::compute_ipv6_upper_checksum(src_ip, dst_ip, crate::ipv6::IPV6_NEXT_TCP, tcp_data)
}

/// Verify TCP checksum over IPv6.
pub fn verify_tcp_checksum_v6(
    src_ip: crate::ipv6::Ipv6Addr,
    dst_ip: crate::ipv6::Ipv6Addr,
    tcp_data: &[u8],
) -> bool {
    tcp_data.len() >= TCP_HEADER_MIN_LEN && compute_tcp_checksum_v6(src_ip, dst_ip, tcp_data) == 0
}

/// Build a TCP segment with RFC 8200 §8.1 IPv6 pseudo-header checksum.
#[allow(clippy::too_many_arguments)]
pub fn build_tcp_segment_v6(
    src_ip: crate::ipv6::Ipv6Addr,
    dst_ip: crate::ipv6::Ipv6Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    payload: &[u8],
) -> Result<crate::admitted::WirePacket, TcpError> {
    let total_len = TCP_HEADER_MIN_LEN
        .checked_add(payload.len())
        .ok_or(TcpError::SegmentTooLong)?;
    if total_len > u16::MAX as usize {
        return Err(TcpError::SegmentTooLong);
    }
    let mut pkt =
        crate::admitted::WirePacket::try_zeroed(total_len).map_err(|_| TcpError::SegmentTooLong)?;
    let out = pkt.as_mut_slice();
    out[0..2].copy_from_slice(&src_port.to_be_bytes());
    out[2..4].copy_from_slice(&dst_port.to_be_bytes());
    out[4..8].copy_from_slice(&seq_num.to_be_bytes());
    out[8..12].copy_from_slice(&ack_num.to_be_bytes());
    out[12] = ((TCP_HEADER_MIN_LEN / 4) as u8) << 4;
    out[13] = flags;
    out[14..16].copy_from_slice(&window.to_be_bytes());
    out[16..18].copy_from_slice(&[0, 0]);
    out[18..20].copy_from_slice(&[0, 0]);
    if !payload.is_empty() {
        out[TCP_HEADER_MIN_LEN..].copy_from_slice(payload);
    }
    let cksum = compute_tcp_checksum_v6(src_ip, dst_ip, out);
    out[16..18].copy_from_slice(&cksum.to_be_bytes());
    Ok(pkt)
}

/// byte-level checksum oracle used by the kernel integration suite.
///
/// The expected values were generated from the RFC 1071 raw word sum outside
/// this crate. Keeping them in non-test code makes the boot suite exercise the
/// actual no_std path even when unrelated host-unit tests fail to compile.
pub fn run_tcp_checksum_self_test() {
    let src = Ipv4Addr::new(192, 0, 2, 1);
    let dst = Ipv4Addr::new(198, 51, 100, 2);
    let mut syn = [
        0x30, 0x39, 0x00, 0x50, 0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x00, 0x50, 0x02, 0xfa,
        0xf0, 0x00, 0x00, 0x00, 0x00,
    ];
    assert_eq!(compute_tcp_checksum(src, dst, &syn), 0x53cb);
    syn[16..18].copy_from_slice(&0x53cbu16.to_be_bytes());
    assert!(verify_tcp_checksum(src, dst, &syn));
    syn[4] ^= 0x01;
    assert!(!verify_tcp_checksum(src, dst, &syn));

    let mut odd = [
        0x30, 0x39, 0x00, 0x50, 0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x00, 0x50, 0x02, 0xfa,
        0xf0, 0x00, 0x00, 0x00, 0x00, b'a', b'b', b'c',
    ];
    assert_eq!(compute_tcp_checksum(src, dst, &odd), 0x8f65);
    odd[16..18].copy_from_slice(&0x8f65u16.to_be_bytes());
    assert!(verify_tcp_checksum(src, dst, &odd));
}

/// Build a TCP segment with the given parameters
///
/// # Arguments
///
/// * `src_ip` - Source IPv4 address
/// * `dst_ip` - Destination IPv4 address
/// * `src_port` - Source port
/// * `dst_port` - Destination port
/// * `seq_num` - Sequence number
/// * `ack_num` - Acknowledgment number
/// * `flags` - TCP flags
/// * `window` - Window size
/// * `payload` - Segment payload
///
/// # Returns
///
/// Complete TCP segment with checksum
pub fn build_tcp_segment(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    payload: &[u8],
) -> WirePacket {
    try_build_tcp_segment(
        src_ip, dst_ip, src_port, dst_port, seq_num, ack_num, flags, window, payload,
    )
    .unwrap_or_default()
}

/// Checked segment builder with optional deferred checksum (`net-tcp-stack-11`).
/// When `compute_checksum` is `false`, bytes `[16..18]` remain zero and the
/// returned [`WirePacket`] is marked `tcp_csum_deferred` so the L2/L3 egress
/// path either replaces it with an O(1) partial pseudo-header offload seed or
/// finalizes the full software checksum only when offload is unavailable.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_tcp_segment_admitted_csum(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    payload: &[u8],
    compute_checksum: bool,
) -> TcpResult<WirePacket> {
    let header = TcpHeader::new(src_port, dst_port, seq_num, ack_num, flags, window);
    // Use checked_add to guard against theoretical usize overflow
    // (e.g. payload near usize::MAX). The checked API preserves allocation and
    // admission failures; the compatibility wrapper converts them into the
    // empty-packet sentinel that downstream transmit paths drop fail-closed.
    let segment_len = TCP_HEADER_MIN_LEN
        .checked_add(payload.len())
        .ok_or(TcpError::SegmentTooLong)?;
    if segment_len > u16::MAX as usize {
        return Err(TcpError::SegmentTooLong);
    }
    // The complete SYN/data/control segment is admitted before
    // its allocator request and keeps the charge through transmit/drop.
    let mut segment =
        WirePacket::try_zeroed(segment_len).map_err(|_| TcpError::AllocationFailed)?;
    segment[..TCP_HEADER_MIN_LEN].copy_from_slice(&header.to_bytes());
    segment[TCP_HEADER_MIN_LEN..].copy_from_slice(payload);
    #[cfg(test)]
    if !payload.is_empty() {
        record_tcp_tx_payload_copy_for_test();
    }

    if compute_checksum {
        let checksum = try_compute_tcp_checksum(src_ip, dst_ip, &segment)?;
        segment[16..18].copy_from_slice(&checksum.to_be_bytes());
        #[cfg(test)]
        record_tcp_tx_sw_csum_for_test();
    } else {
        segment.set_tcp_csum_deferred(true);
    }

    Ok(segment)
}

/// Checked segment builder. The compatibility wrapper returns an empty packet
/// on error, while this API preserves the precise rejection reason.
pub fn try_build_tcp_segment(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    payload: &[u8],
) -> TcpResult<WirePacket> {
    try_build_tcp_segment_admitted_csum(
        src_ip, dst_ip, src_port, dst_port, seq_num, ack_num, flags, window, payload, true,
    )
}

/// Build a serialized segment whose backing allocation remains charged until
/// the caller has transmitted and destroyed it.
///
/// Timer and close work cannot use a merely fallible `Vec`:
/// allocation must also participate in the whole-kernel socket-payload ledger.
/// The complete admitted packet is constructed before callers advance TCP
/// sequence, retry, or state fields.
pub(crate) fn try_build_tcp_segment_admitted(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    payload: &[u8],
) -> TcpResult<WirePacket> {
    try_build_tcp_segment_admitted_csum(
        src_ip, dst_ip, src_port, dst_port, seq_num, ack_num, flags, window, payload, true,
    )
}

/// Build a TCP segment with options and correct data offset.
///
/// This function serializes TCP options, pads them to 32-bit boundary,
/// and includes them in the header. The data_offset field is set correctly
/// to reflect the actual header length (base header + options).
///
/// # Arguments
///
/// * `src_ip` - Source IPv4 address
/// * `dst_ip` - Destination IPv4 address
/// * `src_port` - Source port
/// * `dst_port` - Destination port
/// * `seq_num` - Sequence number
/// * `ack_num` - Acknowledgment number
/// * `flags` - TCP flags
/// * `window` - Window size (already scaled by caller if applicable)
/// * `options` - TCP options to include (e.g., MSS, Window Scale)
/// * `payload` - Segment payload
///
/// # Returns
///
/// Complete TCP segment with options and checksum
///
/// # Panics
///
/// Debug-asserts if options exceed maximum header length (40 bytes of options).
pub fn build_tcp_segment_with_options(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    options: &[TcpOptionKind],
    payload: &[u8],
) -> WirePacket {
    try_build_tcp_segment_with_options(
        src_ip, dst_ip, src_port, dst_port, seq_num, ack_num, flags, window, options, payload,
    )
    .unwrap_or_default()
}

/// Checked option-bearing segment builder with optional deferred checksum
/// (`net-tcp-stack-11`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_build_tcp_segment_with_options_csum(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    options: &[TcpOptionKind],
    payload: &[u8],
    compute_checksum: bool,
) -> TcpResult<WirePacket> {
    // Serialize bounded options into stack storage so final-packet admission
    // does not temporarily coexist with a second heap-backed wire buffer.
    let mut option_scratch = [0u8; TCP_HEADER_MAX_LEN - TCP_HEADER_MIN_LEN];
    let options_len = serialize_tcp_options_into(options, &mut option_scratch);
    let header_len = TCP_HEADER_MIN_LEN + options_len;

    // Validate header length doesn't exceed maximum (60 bytes = 15 * 4)
    debug_assert!(
        header_len <= TCP_HEADER_MAX_LEN,
        "TCP options exceed maximum header length: {} > {}",
        header_len,
        TCP_HEADER_MAX_LEN
    );
    if header_len > TCP_HEADER_MAX_LEN {
        return Err(TcpError::OptionsTooLong);
    }

    // Create header with correct data offset
    let mut header = TcpHeader::new(src_port, dst_port, seq_num, ack_num, flags, window);
    header.data_offset = (header_len / 4) as u8;

    // Build segment: header + options + payload
    // Compute and validate the complete option-bearing segment
    // length before its single admitted allocation. The checked API preserves
    // allocation errors; its compatibility wrapper returns an empty packet.
    let segment_len = header_len
        .checked_add(payload.len())
        .ok_or(TcpError::SegmentTooLong)?;
    if segment_len > u16::MAX as usize {
        return Err(TcpError::SegmentTooLong);
    }
    let mut segment =
        WirePacket::try_zeroed(segment_len).map_err(|_| TcpError::AllocationFailed)?;
    segment[..TCP_HEADER_MIN_LEN].copy_from_slice(&header.to_bytes());
    segment[TCP_HEADER_MIN_LEN..header_len].copy_from_slice(&option_scratch[..options_len]);
    segment[header_len..].copy_from_slice(payload);
    #[cfg(test)]
    if !payload.is_empty() {
        record_tcp_tx_payload_copy_for_test();
    }

    if compute_checksum {
        let checksum = try_compute_tcp_checksum(src_ip, dst_ip, &segment)?;
        segment[16..18].copy_from_slice(&checksum.to_be_bytes());
        #[cfg(test)]
        record_tcp_tx_sw_csum_for_test();
    } else {
        segment.set_tcp_csum_deferred(true);
    }

    Ok(segment)
}

/// Checked option-bearing segment builder.
pub fn try_build_tcp_segment_with_options(
    src_ip: Ipv4Addr,
    dst_ip: Ipv4Addr,
    src_port: u16,
    dst_port: u16,
    seq_num: u32,
    ack_num: u32,
    flags: u8,
    window: u16,
    options: &[TcpOptionKind],
    payload: &[u8],
) -> TcpResult<WirePacket> {
    try_build_tcp_segment_with_options_csum(
        src_ip, dst_ip, src_port, dst_port, seq_num, ack_num, flags, window, options, payload, true,
    )
}

#[cfg(test)]
std::thread_local! {
    static TCP_TX_PAYLOAD_COPY_COUNT_FOR_TEST: core::cell::Cell<usize> =
        const { core::cell::Cell::new(0) };
    static TCP_TX_SW_CSUM_COUNT_FOR_TEST: core::cell::Cell<usize> =
        const { core::cell::Cell::new(0) };
}

#[cfg(test)]
#[inline]
pub(crate) fn record_tcp_tx_payload_copy_for_test() {
    TCP_TX_PAYLOAD_COPY_COUNT_FOR_TEST.with(|c| c.set(c.get().saturating_add(1)));
}

#[cfg(test)]
#[inline]
pub(crate) fn record_tcp_tx_sw_csum_for_test() {
    TCP_TX_SW_CSUM_COUNT_FOR_TEST.with(|c| c.set(c.get().saturating_add(1)));
}

#[cfg(test)]
pub(crate) fn reset_tcp_tx_telemetry_for_test() {
    TCP_TX_PAYLOAD_COPY_COUNT_FOR_TEST.with(|c| c.set(0));
    TCP_TX_SW_CSUM_COUNT_FOR_TEST.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn snapshot_tcp_tx_telemetry_for_test() -> (usize, usize) {
    (
        TCP_TX_PAYLOAD_COPY_COUNT_FOR_TEST.with(core::cell::Cell::get),
        TCP_TX_SW_CSUM_COUNT_FOR_TEST.with(core::cell::Cell::get),
    )
}

// ============================================================================
// ISN Generation (RFC 6528)
// ============================================================================

/// Global ISN generator state
static ISN_COUNTER: AtomicU32 = AtomicU32::new(0);

// ============================================================================
// TCP Fast Open (RFC 7413) Cookie Generator & Client Cache
// ============================================================================

/// TCP option kind for TCP Fast Open (RFC 7413 §4.1).
pub const TCP_OPT_FASTOPEN: u8 = 34;

/// Minimum valid TFO cookie length in bytes (RFC 7413 §4.1.2).
pub const TCP_FASTOPEN_COOKIE_MIN: usize = 4;

/// Standard TFO cookie length generated by Nilix (8 bytes = 64 bits).
pub const TCP_FASTOPEN_COOKIE_LEN: usize = 8;

/// Maximum valid TFO cookie length in bytes (RFC 7413 §4.1.2).
pub const TCP_FASTOPEN_COOKIE_MAX: usize = 16;

/// Maximum server `TCP_FASTOPEN` pending-TFO queue length.
pub const TCP_FASTOPEN_QLEN_MAX: u32 = 1024;

/// Maximum cached client TFO cookies per network namespace.
const TFO_COOKIE_CACHE_MAX_PER_NS: usize = 256;

/// Default peer MSS for TFO SYN data when the peer did not advertise one (RFC 7413 §4.1.3).
pub const TFO_DEFAULT_PEER_MSS: u16 = 536;

/// Temporary TFO blackhole suppression window after a data-bearing SYN timeout (RFC 7413 §4.1.3.1).
pub const TFO_BLACKHOLE_MS: u64 = 60_000;

/// CSPRNG-seeded 128-bit TFO secret key. Remains `None` (disabling TFO cookie
/// issuance/validation and falling back to ordinary 3WHS) until `security::fill_random`
/// succeeds, so predictable timestamps are never used as cookie keys.
static TFO_SECRET: Mutex<Option<[u64; 2]>> = Mutex::new(None);

fn tfo_secret_keys() -> Option<[u64; 2]> {
    let mut guard = TFO_SECRET.lock();
    if let Some(keys) = *guard {
        return Some(keys);
    }
    let mut buf = [0u8; 16];
    if security::fill_random(&mut buf).is_ok() {
        let k0 = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let k1 = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let keys = [k0 ^ 0x736f_6d65_7073_6575, k1 ^ 0x646f_7261_6e64_6f6d];
        *guard = Some(keys);
        return Some(keys);
    }
    None
}

#[inline]
fn sipround(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13) ^ *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16) ^ *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21) ^ *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17) ^ *v2;
    *v2 = v2.rotate_left(32);
}

/// Generate a keyed SipHash-2-4 64-bit TCP Fast Open cookie for `(net_ns_id, peer_ip)`.
///
/// Returns `None` if the CSPRNG has not yet produced strong key material (caller
/// must fall back to ordinary 3WHS rather than issuing a predictable cookie).
pub fn generate_tfo_cookie(
    net_ns_id: u64,
    peer_ip: [u8; 16],
) -> Option<[u8; TCP_FASTOPEN_COOKIE_LEN]> {
    let [k0, k1] = tfo_secret_keys()?;
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    let words = [
        net_ns_id,
        u64::from_le_bytes(peer_ip[0..8].try_into().unwrap()),
        u64::from_le_bytes(peer_ip[8..16].try_into().unwrap()),
        (24u64) << 56,
    ];
    for m in words {
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }
    v2 ^= 0xff;
    for _ in 0..4 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    Some((v0 ^ v1 ^ v2 ^ v3).to_be_bytes())
}

/// Constant-time validation of a client-presented TCP Fast Open cookie.
pub fn validate_tfo_cookie(net_ns_id: u64, peer_ip: [u8; 16], cookie: &[u8]) -> bool {
    if cookie.len() != TCP_FASTOPEN_COOKIE_LEN {
        return false;
    }
    let Some(expected) = generate_tfo_cookie(net_ns_id, peer_ip) else {
        return false;
    };
    let mut diff = 0u8;
    for (a, b) in expected.iter().zip(cookie.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

/// Canonical 16-byte TFO peer key for an IPv4 address.
#[inline]
pub const fn tfo_peer_key_v4(ip: Ipv4Addr) -> [u8; 16] {
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, ip.0[0], ip.0[1], ip.0[2], ip.0[3],
    ]
}

/// Cached client-side TFO peer entry (RFC 7413 §4.1.3 & §4.1.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TfoCacheEntry {
    cookie: [u8; TCP_FASTOPEN_COOKIE_MAX],
    len: u8,
    peer_mss: u16,
    blackhole_until_ms: u64,
}

/// Client-side per-namespace TFO cookie cache keyed by `(net_ns_id, peer_ip)`,
/// preserving the peer's exact cookie bytes/length, advertised MSS, and negative
/// blackhole backoff window.
static TFO_COOKIE_CACHE: Mutex<crate::admitted::AdmittedMap<(u64, [u8; 16]), TfoCacheEntry>> =
    Mutex::new(crate::admitted::AdmittedMap::new(HeapClass::SocketObject));

/// Look up an active (non-blackholed) cached client TFO cookie `(cookie_bytes, len, peer_mss)`.
pub fn tfo_cache_lookup(
    net_ns_id: u64,
    peer_ip: [u8; 16],
    now_ms: u64,
) -> Option<([u8; 16], u8, u16)> {
    let cache = TFO_COOKIE_CACHE.lock();
    let entry = cache.get(&(net_ns_id, peer_ip))?;
    if entry.len == 0 || (entry.blackhole_until_ms != 0 && now_ms < entry.blackhole_until_ms) {
        return None;
    }
    Some((entry.cookie, entry.len, entry.peer_mss))
}

/// Returns `true` if TFO is currently suppressed for `(net_ns_id, peer_ip)` due to
/// a recent data-bearing SYN timeout (RFC 7413 §4.1.3.1).
pub fn tfo_is_blackholed(net_ns_id: u64, peer_ip: [u8; 16], now_ms: u64) -> bool {
    let cache = TFO_COOKIE_CACHE.lock();
    cache
        .get(&(net_ns_id, peer_ip))
        .is_some_and(|e| e.blackhole_until_ms != 0 && now_ms < e.blackhole_until_ms)
}

/// Record a data-bearing SYN timeout for `(net_ns_id, peer_ip)`, temporarily suppressing
/// TFO for that peer so retries fall back to ordinary plain SYNs (RFC 7413 §4.1.3.1).
pub fn tfo_cache_record_timeout(net_ns_id: u64, peer_ip: [u8; 16], now_ms: u64) {
    let until = now_ms.saturating_add(TFO_BLACKHOLE_MS);
    let mut cache = TFO_COOKIE_CACHE.lock();
    let key = (net_ns_id, peer_ip);
    if let Some(existing) = cache.get_mut(&key) {
        existing.blackhole_until_ms = until;
        return;
    }
    let ns_count = cache.iter().filter(|(k, _)| k.0 == net_ns_id).count();
    if ns_count >= TFO_COOKIE_CACHE_MAX_PER_NS {
        let evict_key = cache
            .iter()
            .find(|(k, _)| k.0 == net_ns_id)
            .map(|(k, _)| *k);
        if let Some(ek) = evict_key {
            let _ = cache.remove(&ek);
        }
    }
    if cache.ensure_capacity_for(1).is_ok() {
        let _ = cache.insert_unique_reserved(
            key,
            TfoCacheEntry {
                cookie: [0u8; 16],
                len: 0,
                peer_mss: TFO_DEFAULT_PEER_MSS,
                blackhole_until_ms: until,
            },
        );
    }
}

/// Store (or update) a client TFO cookie for `(net_ns_id, peer_ip)`, preserving
/// RFC 7413 §4.1 cookie length (`4..=16`, even) and the peer's advertised MSS
/// (defaulting to IPv4 minimum 536 per RFC 7413 §4.1.3 when absent, and preserving
/// lower peer-advertised MSS values verbatim without inflating them to 536).
pub fn tfo_cache_store(
    net_ns_id: u64,
    peer_ip: [u8; 16],
    cookie: [u8; 16],
    len: u8,
    peer_mss: Option<u16>,
) {
    let len_usize = usize::from(len);
    if len_usize < TCP_FASTOPEN_COOKIE_MIN
        || len_usize > TCP_FASTOPEN_COOKIE_MAX
        || (len_usize & 1) != 0
    {
        return;
    }
    let mut normalized = [0u8; 16];
    normalized[..len_usize].copy_from_slice(&cookie[..len_usize]);
    let effective_mss = peer_mss
        .unwrap_or(TFO_DEFAULT_PEER_MSS)
        .min(TCP_ETHERNET_MSS);
    let entry = TfoCacheEntry {
        cookie: normalized,
        len,
        peer_mss: effective_mss,
        blackhole_until_ms: 0,
    };
    let mut cache = TFO_COOKIE_CACHE.lock();
    let key = (net_ns_id, peer_ip);
    if let Some(existing) = cache.get_mut(&key) {
        *existing = entry;
        return;
    }
    let ns_count = cache.iter().filter(|(k, _)| k.0 == net_ns_id).count();
    if ns_count >= TFO_COOKIE_CACHE_MAX_PER_NS {
        let evict_key = cache
            .iter()
            .find(|(k, _)| k.0 == net_ns_id)
            .map(|(k, _)| *k);
        if let Some(ek) = evict_key {
            let _ = cache.remove(&ek);
        }
    }
    if cache.ensure_capacity_for(1).is_ok() {
        let _ = cache.insert_unique_reserved(key, entry);
    }
}

/// Refresh a peer's cached MSS independently of cookie replacement (RFC 7413 §4.1.3),
/// preserving peer-advertised values below 536 verbatim.
pub fn tfo_cache_update_mss(net_ns_id: u64, peer_ip: [u8; 16], peer_mss: u16) {
    let mut cache = TFO_COOKIE_CACHE.lock();
    if let Some(existing) = cache.get_mut(&(net_ns_id, peer_ip)) {
        existing.peer_mss = peer_mss.min(TCP_ETHERNET_MSS);
    }
}

/// Remove all cached TFO cookies owned by `net_ns_id` during namespace teardown.
pub fn tfo_cache_cleanup_namespace(net_ns_id: u64) {
    let mut cache = TFO_COOKIE_CACHE.lock();
    cache.retain(|k, _| k.0 != net_ns_id);
}

/// ISN secret key with auto-upgrade capability.
///
/// Initially may use a weak RDTSC-based fallback during early boot before
/// CSPRNG is seeded. Once CSPRNG is ready, the secret is transparently
/// upgraded to strong entropy on next use.
///
/// Uses AtomicU64 instead of Once<u64> to enable runtime upgrade.
static ISN_SECRET: AtomicU64 = AtomicU64::new(0);

/// Tracks whether current ISN_SECRET is from weak entropy source.
///
/// When true, subsequent calls to isn_secret() will attempt to upgrade
/// to strong entropy from CSPRNG.
static ISN_SECRET_WEAK: AtomicBool = AtomicBool::new(true);

/// Counter for connections established with weak ISN entropy.
/// Used for monitoring/auditing purposes.
static ISN_WEAK_CONNECTIONS: AtomicU32 = AtomicU32::new(0);
static ISN_WEAK_AUDIT_EMITTED: AtomicBool = AtomicBool::new(false);
static ISN_WEAK_AUDIT_HOOK: Once<fn(u32)> = Once::new();

/// Register the kernel audit bridge for the first weak-entropy ISN event.
/// The net crate stays independent of the top-level audit crate; the hook is
/// a one-time, allocation-free publication performed during subsystem init.
pub fn register_weak_isn_audit_hook(hook: fn(u32)) {
    ISN_WEAK_AUDIT_HOOK.call_once(|| hook);
}

/// Number of connections whose ISN was generated before strong entropy was
/// available.  Exposed for diagnostics and audit consumers rather than
/// leaving the counter as write-only state.
#[inline]
pub fn weak_isn_connection_count() -> u32 {
    ISN_WEAK_CONNECTIONS.load(Ordering::Acquire)
}

/// Get or initialize the ISN secret key from CSPRNG.
///
/// IMPROVEMENT: Auto-upgrades weak secret to strong once CSPRNG is ready.
///
/// # Security Design
///
/// 1. **Fast path**: If strong secret is already installed, return immediately
/// 2. **Upgrade path**: If CSPRNG is now available and current secret is weak,
///    atomically upgrade to strong entropy
/// 3. **Fallback path**: For early boot, use RDTSC-based weak secret that
///    will be upgraded later
///
/// The upgrade is transparent to callers and maintains ISN monotonicity
/// (the counter is never reset, only the secret key changes).
#[inline]
fn isn_secret() -> u64 {
    // Fast path: strong secret already installed
    let current = ISN_SECRET.load(Ordering::Acquire);
    if current != 0 && !ISN_SECRET_WEAK.load(Ordering::Relaxed) {
        return current;
    }

    // Try to install or upgrade to strong entropy from CSPRNG
    // Use fill_random (FIPS boundary pub API).
    let strong_result = {
        let mut buf = [0u8; 8];
        security::fill_random(&mut buf)
            .ok()
            .map(|()| u64::from_le_bytes(buf))
    };
    if let Some(strong) = strong_result {
        let prev = ISN_SECRET.load(Ordering::Acquire);
        let is_weak = ISN_SECRET_WEAK.load(Ordering::Relaxed);

        // Upgrade if: no secret yet OR current secret is weak
        if prev == 0 || is_weak {
            if ISN_SECRET
                .compare_exchange(prev, strong, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                // Successfully installed strong secret
                ISN_SECRET_WEAK.store(false, Ordering::Release);
                return strong;
            }
        }

        // Another thread may have upgraded - check if strong now
        let upgraded = ISN_SECRET.load(Ordering::Acquire);
        if upgraded != 0 && !ISN_SECRET_WEAK.load(Ordering::Relaxed) {
            return upgraded;
        }
    }

    // Fallback: weak secret for early boot (will be upgraded later)
    #[cfg(target_arch = "x86_64")]
    let weak = {
        let lo: u64;
        let hi: u64;
        unsafe {
            core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nostack, nomem));
        }
        // Mix with prime constant for better distribution of weak entropy
        let tsc = (hi << 32) | lo;
        tsc.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let weak = 0xa5a5_5a5a_d3e4_c7d2_u64;

    // Install weak secret only if none exists; keep marked as upgradeable
    if ISN_SECRET
        .compare_exchange(0, weak, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        ISN_SECRET_WEAK.store(true, Ordering::Release);
        return weak;
    }

    // Another thread installed something - use that
    ISN_SECRET.load(Ordering::Acquire)
}

/// Generate an Initial Sequence Number (ISN) per RFC 6528
///
/// Uses keyed hash over 4-tuple + counter for security.
/// The secret key is initialized at boot from CSPRNG entropy.
///
/// # Security
///
/// - Secret key prevents off-path ISN prediction
/// - Counter prevents ISN reuse within connection lifetime
/// - Multiple mixing rounds provide diffusion
///
/// # Arguments
///
/// * `local_ip` - Local IP address
/// * `local_port` - Local port
/// * `remote_ip` - Remote IP address
/// * `remote_port` - Remote port
///
/// # Returns
///
/// Cryptographically unpredictable ISN for the connection
/// Compute a per-connection RFC 7323 timestamp offset keyed by `isn_secret()`
/// and the 4-tuple so wire `TSval` values do not leak host monotonic uptime.
pub fn generate_ts_offset(
    local_ip: Ipv4Addr,
    local_port: u16,
    remote_ip: Ipv4Addr,
    remote_port: u16,
) -> u32 {
    let secret = isn_secret();
    let tuple_ip = u64::from_be_bytes([
        local_ip.0[0],
        local_ip.0[1],
        local_ip.0[2],
        local_ip.0[3],
        remote_ip.0[0],
        remote_ip.0[1],
        remote_ip.0[2],
        remote_ip.0[3],
    ]);
    let tuple_port = ((local_port as u64) << 48) | ((remote_port as u64) << 32) | 0x7473_6f66u64; // domain tag "tsof"
    let mut v0 = secret ^ 0x7473_6f66_6673_6574u64; // "tsoffset"
    let mut v1 = tuple_ip ^ 0x646f_7261_6e64_6f6du64;
    let mut v2 = tuple_port ^ 0x6c79_6765_6e65_7261u64;
    let mut v3 = secret.rotate_left(29) ^ 0x7465_6462_7974_6573u64;
    for _ in 0..4 {
        v0 = v0.wrapping_add(v1);
        v1 = v1.rotate_left(13) ^ v0;
        v0 = v0.rotate_left(32);
        v2 = v2.wrapping_add(v3);
        v3 = v3.rotate_left(16) ^ v2;
        v0 = v0.wrapping_add(v3);
        v3 = v3.rotate_left(21) ^ v0;
        v2 = v2.wrapping_add(v1);
        v1 = v1.rotate_left(17) ^ v2;
        v2 = v2.rotate_left(32);
    }
    let mixed = v0 ^ v1 ^ v2 ^ v3;
    ((mixed >> 32) as u32) ^ (mixed as u32)
}

pub fn generate_isn(
    local_ip: Ipv4Addr,
    local_port: u16,
    remote_ip: Ipv4Addr,
    remote_port: u16,
) -> u32 {
    // RFC 6528-style keyed ISN generation: ISN = F(secret, 4-tuple, counter)
    // Increment counter by 1 (not 64000) since mixing provides enough diffusion
    let counter = ISN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let secret = isn_secret();

    // Track connections established with weak entropy for auditing
    // This allows monitoring of security posture during early boot
    if ISN_SECRET_WEAK.load(Ordering::Relaxed) {
        let count = ISN_WEAK_CONNECTIONS
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        // Emit one bounded informational record per boot/entropy epoch.  A
        // per-connection audit record would itself become an allocation/log
        // amplification vector during SYN floods; the exported counter keeps
        // the full total available to later snapshots.
        if !ISN_WEAK_AUDIT_EMITTED.swap(true, Ordering::AcqRel) {
            if let Some(hook) = ISN_WEAK_AUDIT_HOOK.get() {
                hook(count);
            }
        }
    }

    // Pack 4-tuple into 64-bit values for mixing
    let tuple_ip = u64::from_be_bytes([
        local_ip.0[0],
        local_ip.0[1],
        local_ip.0[2],
        local_ip.0[3],
        remote_ip.0[0],
        remote_ip.0[1],
        remote_ip.0[2],
        remote_ip.0[3],
    ]);
    let tuple_port = ((local_port as u64) << 48) | ((remote_port as u64) << 32) | (counter as u64);

    // SipHash-like mixing for unpredictable output
    // Multiple rounds of multiply-rotate-xor for avalanche effect
    let mut v0 = secret;
    let mut v1 = tuple_ip;

    // Mix secret with IP tuple
    v0 = v0.wrapping_add(v1);
    v1 = v1.rotate_left(13);
    v1 ^= v0;
    v0 = v0.rotate_left(32);

    // Mix with port tuple
    v0 = v0.wrapping_add(tuple_port);
    v1 = v1.rotate_left(17);
    v0 ^= v1;
    v1 = v1.rotate_left(21);

    // Final diffusion with golden ratio prime
    let mixed = v0.wrapping_add(v1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let final_mix = mixed.rotate_left(23);

    // Fold 64-bit result to 32-bit
    (final_mix >> 32) as u32 ^ final_mix as u32
}

// ============================================================================
// SYN Cookies (RFC 4987)
// ============================================================================
//
// SYN cookies provide SYN flood protection without allocating per-connection
// state for half-open connections. When the SYN backlog is full, we encode
// connection parameters into the ISN of the SYN-ACK:
//
// ISN Format (32 bits):
// +------------------------+-----------+------------+
// |     MAC (23 bits)      | Time (6b) | MSS (3b)   |
// +------------------------+-----------+------------+
//
// On receiving the final ACK, we validate the cookie by recomputing the MAC
// and checking the time slot hasn't expired.
//
// Limitations:
// - Window scaling information is lost (reverts to no scaling)
// - Only 8 MSS values supported (reduced precision)
// - SACK/Timestamps cannot be negotiated
//
// Security Properties:
// - CSPRNG-seeded secret rotated every 5 minutes
// - 23-bit MAC provides ~8 million possible values (brute force resistant)
// - 2-minute validity window limits replay attacks
// - Dual-secret system handles rotation gracefully

/// Decoded data from a validated SYN cookie.
///
/// Contains the recovered connection parameters for establishing the TCB.
#[derive(Debug, Clone, Copy)]
pub struct SynCookieData {
    /// Initial Sequence Number (the cookie value)
    pub iss: u32,
    /// MSS table index (0-7)
    pub mss_index: u8,
    /// Recovered MSS value from table
    pub mss: u16,
}

/// SYN cookie secret state with rotation support.
///
/// Maintains current and previous secrets for graceful rotation.
/// In-flight SYN-ACKs using the previous secret remain valid during
/// the transition period.
struct SynCookieSecrets {
    /// Current active 128-bit SipHash-2-4 key for new cookies
    current: [u64; 2],
    /// Previous 128-bit key accepted during rotation grace period
    previous: [u64; 2],
    /// Timestamp of last rotation (milliseconds)
    last_rotated_ms: u64,
}

impl SynCookieSecrets {
    /// Create new secrets initialized from CSPRNG or fallback.
    fn new(now_ms: u64) -> Self {
        let key = syn_cookie_get_key();
        Self {
            current: key,
            // Initialize previous as derived from current (different value)
            previous: [
                key[0].rotate_left(17) ^ 0xA5A5_A5A5_A5A5_A5A5,
                key[1].rotate_right(13) ^ 0x5A5A_5A5A_5A5A_5A5A,
            ],
            last_rotated_ms: now_ms,
        }
    }

    /// Get current and previous secrets, rotating if necessary.
    ///
    /// Rotation occurs when the secret age exceeds TCP_SYN_COOKIE_SECRET_ROTATE_MS.
    /// Both secrets are returned to allow validation of cookies generated with
    /// either the current or previous secret.
    fn get_secrets(&mut self, now_ms: u64) -> ([u64; 2], [u64; 2]) {
        let elapsed = now_ms.saturating_sub(self.last_rotated_ms);
        if elapsed > TCP_SYN_COOKIE_SECRET_ROTATE_MS {
            // Rotate: current becomes previous, generate new current
            self.previous = self.current;
            self.current = syn_cookie_get_key();
            self.last_rotated_ms = now_ms;
        }
        (self.current, self.previous)
    }
}

/// Global SYN cookie secrets storage.
static SYN_COOKIE_SECRETS: Once<Mutex<SynCookieSecrets>> = Once::new();

/// Get the SYN cookie secrets state, initializing if necessary.
#[inline]
fn syn_cookie_state(now_ms: u64) -> &'static Mutex<SynCookieSecrets> {
    SYN_COOKIE_SECRETS.call_once(|| Mutex::new(SynCookieSecrets::new(now_ms)));
    SYN_COOKIE_SECRETS
        .get()
        .expect("SYN cookie secrets must be initialized")
}

/// Get a 128-bit random key for SYN cookie SipHash-2-4 MAC generation.
///
/// Attempts to use CSPRNG; falls back to ISN secret derivation if unavailable.
#[inline]
fn syn_cookie_get_key() -> [u64; 2] {
    // Use fill_random (FIPS boundary pub API).
    let mut buf = [0u8; 16];
    if security::fill_random(&mut buf).is_ok() {
        [
            u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        ]
    } else {
        let s = isn_secret();
        [s, s.rotate_left(29) ^ 0x9E37_79B9_7F4A_7C15]
    }
}

// Preserve the original IPv4 input byte-for-byte. IPv6 authenticates
// both full addresses and the listener generation with a distinct length.
#[derive(Clone, Copy)]
enum CookieAddresses {
    V4([u64; 1]),
    V6([u64; 5]),
}

/// Parameters for SYN cookie MAC computation.
///
/// Packs the namespace ID, 4-tuple, client ISN, and encoded cookie fields.
#[derive(Clone, Copy)]
struct SynCookieMacParams {
    /// Network namespace ID for cross-namespace domain separation
    net_ns_id: u64,
    /// Packed local and remote IP addresses
    tuple_ip: CookieAddresses,
    /// Packed local/remote ports (high 32 bits) and client ISN (low 32 bits)
    ports_and_client_isn: u64,
    /// Time slot (6 bits)
    time_slot: u8,
    /// MSS table index (3 bits)
    mss_index: u8,
}

impl SynCookieMacParams {
    /// Create MAC parameters from namespace, 4-tuple, client ISN, and encoded values.
    #[allow(clippy::too_many_arguments)]
    fn new(
        net_ns_id: u64,
        local_ip: Ipv4Addr,
        local_port: u16,
        remote_ip: Ipv4Addr,
        remote_port: u16,
        client_isn: u32,
        time_slot: u8,
        mss_index: u8,
    ) -> Self {
        let tuple_ip = u64::from_be_bytes([
            local_ip.0[0],
            local_ip.0[1],
            local_ip.0[2],
            local_ip.0[3],
            remote_ip.0[0],
            remote_ip.0[1],
            remote_ip.0[2],
            remote_ip.0[3],
        ]);
        let ports_and_client_isn =
            ((local_port as u64) << 48) | ((remote_port as u64) << 32) | (client_isn as u64);
        Self {
            net_ns_id,
            tuple_ip: CookieAddresses::V4([tuple_ip]),
            ports_and_client_isn,
            time_slot,
            mss_index,
        }
    }
}

/// Compute SYN cookie MAC using keyed SipHash-2-4.
///
/// Returns a 23-bit MAC value for cookie verification bound to `(net_ns_id, 4-tuple,
/// client_isn, time_slot, mss_index)`.
#[inline]
fn syn_cookie_compute_mac(secret: [u64; 2], params: &SynCookieMacParams) -> u32 {
    let [k0, k1] = secret;
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;

    let addresses: &[u64] = match &params.tuple_ip {
        CookieAddresses::V4(words) => words,
        CookieAddresses::V6(words) => words,
    };
    let len = 18 + addresses.len() as u64 * 8;
    let tail_word = (len << 56) | ((params.mss_index as u64) << 8) | params.time_slot as u64;
    let words = core::iter::once(params.net_ns_id)
        .chain(addresses.iter().copied())
        .chain([params.ports_and_client_isn, tail_word]);
    for m in words {
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }
    v2 ^= 0xff;
    for _ in 0..4 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    let out = v0 ^ v1 ^ v2 ^ v3;
    ((out as u32) ^ ((out >> 32) as u32)) & TCP_SYN_COOKIE_MAC_MASK
}

/// Select the best MSS index for SYN cookie encoding.
///
/// Given a peer's offered MSS (or None for default), returns the index into
/// TCP_SYN_COOKIE_MSS_TABLE and the corresponding MSS value to advertise.
///
/// # Algorithm
///
/// Selects the largest table entry that doesn't exceed the offered MSS.
/// This ensures we don't send segments larger than the peer can handle.
///
/// # Arguments
///
/// * `offered` - The MSS value from the peer's SYN, or None if not specified
///
/// # Returns
///
/// A tuple of (table_index, mss_value) where table_index can be encoded
/// in 3 bits and mss_value is the actual MSS to use.
pub fn syn_cookie_select_mss(offered: Option<u16>) -> (u8, u16) {
    let target = offered.unwrap_or(TCP_ETHERNET_MSS);
    let mut best_index = 0usize;

    // Find the largest MSS that doesn't exceed the offered value
    for (i, &candidate) in TCP_SYN_COOKIE_MSS_TABLE.iter().enumerate() {
        if candidate <= target {
            best_index = i;
        } else {
            // Table is sorted, no need to check further
            break;
        }
    }

    (best_index as u8, TCP_SYN_COOKIE_MSS_TABLE[best_index])
}

/// Generate a SYN cookie ISN for stateless SYN-ACK.
///
/// When the SYN backlog is full, this function generates an ISN that encodes:
/// - 23 bits: MAC over (4-tuple, time_slot, mss_index, secret)
/// - 6 bits: Current time slot (4-second granularity)
/// - 3 bits: MSS index into TCP_SYN_COOKIE_MSS_TABLE
///
/// # Arguments
///
/// * `now_ms` - Current timestamp in milliseconds
/// * `local_ip` - Local (server) IP address
/// * `local_port` - Local (server) port
/// * `remote_ip` - Remote (client) IP address
/// * `remote_port` - Remote (client) port
/// * `mss_index` - Index into MSS table (from syn_cookie_select_mss)
///
/// # Returns
///
/// The 32-bit ISN to use in the SYN-ACK segment.
///
/// # Security
///
/// The MAC provides authentication - only the server with the secret can
/// generate valid cookies. The time slot prevents replay attacks beyond
/// the validity window.
#[allow(clippy::too_many_arguments)]
pub fn generate_syn_cookie_isn(
    now_ms: u64,
    net_ns_id: u64,
    local_ip: Ipv4Addr,
    local_port: u16,
    remote_ip: Ipv4Addr,
    remote_port: u16,
    client_isn: u32,
    mss_index: u8,
) -> u32 {
    let params = SynCookieMacParams::new(
        net_ns_id,
        local_ip,
        local_port,
        remote_ip,
        remote_port,
        client_isn,
        0,
        mss_index,
    );
    generate_cookie(now_ms, params)
}

fn generate_cookie(now_ms: u64, mut params: SynCookieMacParams) -> u32 {
    let time_slot =
        ((now_ms / TCP_SYN_COOKIE_TIME_GRANULARITY_MS) as u32) & TCP_SYN_COOKIE_TIME_MASK;
    params.time_slot = time_slot as u8;
    let mss_index = params.mss_index;

    // Get current secret (with rotation check)
    let (current_secret, _) = {
        let mut guard = syn_cookie_state(now_ms).lock();
        guard.get_secrets(now_ms)
    };

    // Compute MAC
    let mac = syn_cookie_compute_mac(current_secret, &params);

    // Pack into ISN: [MAC (23 bits)][Time (6 bits)][MSS (3 bits)]
    let data_bits = ((time_slot & TCP_SYN_COOKIE_TIME_MASK) << TCP_SYN_COOKIE_MSS_BITS)
        | (mss_index as u32 & TCP_SYN_COOKIE_MSS_MASK);
    (mac << (TCP_SYN_COOKIE_TIME_BITS + TCP_SYN_COOKIE_MSS_BITS)) | data_bits
}

/// Validate a SYN cookie from an incoming ACK and recover connection parameters.
///
/// When we receive an ACK completing the handshake but have no half-open
/// connection state, we attempt to validate it as a SYN cookie response.
///
/// # Arguments
///
/// * `now_ms` - Current timestamp in milliseconds
/// * `cookie_isn` - The ISN we sent in the SYN-ACK (ACK number - 1)
/// * `local_ip` - Local (server) IP address
/// * `local_port` - Local (server) port
/// * `remote_ip` - Remote (client) IP address
/// * `remote_port` - Remote (client) port
///
/// # Returns
///
/// * `Some(SynCookieData)` if the cookie is valid and not expired
/// * `None` if the cookie is invalid, expired, or malformed
///
/// # Security
///
/// Validates the cookie against both current and previous secrets to handle
/// rotation gracefully. The time slot is checked against the maximum age
/// to prevent replay attacks. The MSS index is bounds-checked.
#[allow(clippy::too_many_arguments)]
pub fn validate_syn_cookie(
    now_ms: u64,
    net_ns_id: u64,
    cookie_isn: u32,
    local_ip: Ipv4Addr,
    local_port: u16,
    remote_ip: Ipv4Addr,
    remote_port: u16,
    client_isn: u32,
) -> Option<SynCookieData> {
    let params = SynCookieMacParams::new(
        net_ns_id,
        local_ip,
        local_port,
        remote_ip,
        remote_port,
        client_isn,
        0,
        0,
    );
    validate_cookie(now_ms, cookie_isn, params)
}

fn validate_cookie(
    now_ms: u64,
    cookie_isn: u32,
    mut params: SynCookieMacParams,
) -> Option<SynCookieData> {
    // Extract encoded fields from cookie
    let mss_index = (cookie_isn & TCP_SYN_COOKIE_MSS_MASK) as usize;
    if mss_index >= TCP_SYN_COOKIE_MSS_TABLE.len() {
        return None;
    }

    let time_slot = (cookie_isn >> TCP_SYN_COOKIE_MSS_BITS) & TCP_SYN_COOKIE_TIME_MASK;
    let received_mac = cookie_isn >> (TCP_SYN_COOKIE_TIME_BITS + TCP_SYN_COOKIE_MSS_BITS);

    // Check age with wraparound protection.
    // The 6-bit time field wraps after 64 slots (256 seconds). Without this fix,
    // a cookie from slot 63 validated at slot 1 would compute age_slots = 2 after
    // masking, incorrectly passing the age check despite being ~252 seconds old.
    // We reject any age >= half the range (32 slots = 128s) to detect wrap-around.
    let now_slot =
        ((now_ms / TCP_SYN_COOKIE_TIME_GRANULARITY_MS) as u32) & TCP_SYN_COOKIE_TIME_MASK;
    let age_slots = now_slot.wrapping_sub(time_slot) & TCP_SYN_COOKIE_TIME_MASK;
    let half_range = 1u32 << (TCP_SYN_COOKIE_TIME_BITS - 1); // 32 slots = 128 seconds
    if age_slots > TCP_SYN_COOKIE_MAX_AGE_SLOTS || age_slots >= half_range {
        return None;
    }

    params.time_slot = time_slot as u8;
    params.mss_index = mss_index as u8;
    // Get both secrets for rotation grace period
    let (current_secret, previous_secret) = {
        let mut guard = syn_cookie_state(now_ms).lock();
        guard.get_secrets(now_ms)
    };

    // Constant-time MAC comparison (XOR-accumulate pattern).
    // While the 23-bit MAC makes timing attacks impractical over a network,
    // constant-time comparison is defense-in-depth best practice.
    let expected_mac = syn_cookie_compute_mac(current_secret, &params);
    if (received_mac ^ expected_mac) == 0 {
        return Some(SynCookieData {
            iss: cookie_isn,
            mss_index: mss_index as u8,
            mss: TCP_SYN_COOKIE_MSS_TABLE[mss_index],
        });
    }

    // Try previous secret (for rotation grace period)
    let expected_mac_prev = syn_cookie_compute_mac(previous_secret, &params);
    if (received_mac ^ expected_mac_prev) == 0 {
        return Some(SynCookieData {
            iss: cookie_isn,
            mss_index: mss_index as u8,
            mss: TCP_SYN_COOKIE_MSS_TABLE[mss_index],
        });
    }

    // Invalid cookie
    None
}

/// IPv6 passive opens do not negotiate scaling or extra options. Reuse
/// the cookie time, rotation and MSS rules with the complete IPv6 tuple.
pub(crate) struct SynCookieV6(SynCookieMacParams);

impl SynCookieV6 {
    pub(crate) fn new(
        ns: u64,
        listener: u64,
        local: ([u8; 16], u16),
        remote: ([u8; 16], u16),
        client_isn: u32,
    ) -> Self {
        let a = u128::from_be_bytes(local.0);
        let b = u128::from_be_bytes(remote.0);
        Self(SynCookieMacParams {
            net_ns_id: ns,
            tuple_ip: CookieAddresses::V6([
                (a >> 64) as u64,
                a as u64,
                (b >> 64) as u64,
                b as u64,
                listener,
            ]),
            ports_and_client_isn: ((local.1 as u64) << 48)
                | ((remote.1 as u64) << 32)
                | client_isn as u64,
            time_slot: 0,
            mss_index: syn_cookie_select_mss(Some(1220)).0,
        })
    }
    pub(crate) fn issue(&self, now_ms: u64) -> u32 {
        generate_cookie(now_ms, self.0)
    }
    pub(crate) fn validate(&self, now_ms: u64, iss: u32) -> Option<SynCookieData> {
        validate_cookie(now_ms, iss, self.0)
    }
}

// ============================================================================
// Sequence Number Arithmetic (RFC 793 Section 3.3)
// ============================================================================

/// Check if sequence number a is less than b (with wraparound)
#[inline]
pub fn seq_lt(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) < 0
}

/// Check if sequence number a is less than or equal to b (with wraparound)
#[inline]
pub fn seq_le(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) <= 0
}

/// Check if sequence number a is greater than b (with wraparound)
#[inline]
pub fn seq_gt(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) > 0
}

/// Check if sequence number a is greater than or equal to b (with wraparound)
#[inline]
pub fn seq_ge(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) >= 0
}

/// Check if sequence number seq is within window [left, left+size)
#[inline]
pub fn seq_in_window(seq: u32, left: u32, size: u32) -> bool {
    let right = left.wrapping_add(size);
    if size == 0 {
        false
    } else if seq_le(left, right) {
        // No wraparound
        seq_ge(seq, left) && seq_lt(seq, right)
    } else {
        // Window wraps around
        seq_ge(seq, left) || seq_lt(seq, right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tcp_header_parsing() {
        // SYN packet
        let syn = [
            0x00, 0x50, // src port 80
            0x1F, 0x90, // dst port 8080
            0x00, 0x00, 0x00, 0x01, // seq 1
            0x00, 0x00, 0x00, 0x00, // ack 0
            0x50, // data offset 5 (20 bytes)
            0x02, // SYN flag
            0xFF, 0xFF, // window 65535
            0x00, 0x00, // checksum (placeholder)
            0x00, 0x00, // urgent ptr
        ];

        let header = parse_tcp_header(&syn).unwrap();
        assert_eq!(header.src_port, 80);
        assert_eq!(header.dst_port, 8080);
        assert_eq!(header.seq_num, 1);
        assert_eq!(header.ack_num, 0);
        assert!(header.is_syn());
        assert!(!header.is_ack());
    }

    #[test]
    fn test_tcp_checksum_known_syn_wire_vector() {
        // Independently generated Internet-checksum vector for:
        // 192.0.2.1:12345 -> 198.51.100.2:80, seq=0x11223344,
        // SYN, window=64240, no options/payload.  The expected checksum is a
        // fixed wire oracle, not derived by another helper in this crate.
        let src = Ipv4Addr::new(192, 0, 2, 1);
        let dst = Ipv4Addr::new(198, 51, 100, 2);
        let mut syn = [
            0x30, 0x39, // source port 12345
            0x00, 0x50, // destination port 80
            0x11, 0x22, 0x33, 0x44, // sequence
            0x00, 0x00, 0x00, 0x00, // acknowledgment
            0x50, 0x02, // data offset 5, SYN
            0xfa, 0xf0, // window 64240
            0x00, 0x00, // checksum placeholder
            0x00, 0x00, // urgent pointer
        ];

        assert_eq!(compute_tcp_checksum(src, dst, &syn), 0x53cb);
        syn[16..18].copy_from_slice(&0x53cbu16.to_be_bytes());
        assert!(verify_tcp_checksum(src, dst, &syn));

        // A bit flip must not validate against the known checksum.
        syn[4] ^= 0x01;
        assert!(!verify_tcp_checksum(src, dst, &syn));
    }

    #[test]
    fn runtime_syn_fixture_checksum_matches_its_ipv4_endpoints() {
        let src = Ipv4Addr([10, 0, 0, 2]);
        let dst = Ipv4Addr([10, 0, 0, 1]);
        let segment = try_build_tcp_segment(src, dst, 12345, 80, 1, 0, TCP_FLAG_SYN, 8192, &[])
            .expect("runtime SYN fixture should be buildable");
        assert!(verify_tcp_checksum(src, dst, &segment));
    }

    #[test]
    fn test_tcp_checksum_odd_payload_wire_vector() {
        // Same header as the SYN oracle with an odd-length "abc" payload.
        // The independent expected checksum pins high-byte padding of the
        // final odd octet (RFC 1071) as well as pseudo-header composition.
        let src = Ipv4Addr::new(192, 0, 2, 1);
        let dst = Ipv4Addr::new(198, 51, 100, 2);
        let mut segment = [
            0x30, 0x39, 0x00, 0x50, 0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x00, 0x50, 0x02,
            0xfa, 0xf0, 0x00, 0x00, 0x00, 0x00, b'a', b'b', b'c',
        ];

        assert_eq!(compute_tcp_checksum(src, dst, &segment), 0x8f65);
        segment[16..18].copy_from_slice(&0x8f65u16.to_be_bytes());
        assert!(verify_tcp_checksum(src, dst, &segment));
    }

    #[test]
    fn test_oversized_checksum_and_builders_fail_closed() {
        let src = Ipv4Addr::new(192, 0, 2, 1);
        let dst = Ipv4Addr::new(198, 51, 100, 2);
        let oversized_payload = vec![0u8; u16::MAX as usize - TCP_HEADER_MIN_LEN + 1];
        let oversized_segment = vec![0u8; u16::MAX as usize + 1];

        assert_eq!(
            try_compute_tcp_checksum(src, dst, &oversized_segment),
            Err(TcpError::SegmentTooLong)
        );
        assert!(!verify_tcp_checksum(src, dst, &oversized_segment));
        assert_eq!(
            try_build_tcp_segment(
                src,
                dst,
                12345,
                80,
                1,
                0,
                TCP_FLAG_SYN,
                TCP_DEFAULT_WINDOW,
                &oversized_payload,
            ),
            Err(TcpError::SegmentTooLong)
        );
        assert!(build_tcp_segment(
            src,
            dst,
            12345,
            80,
            1,
            0,
            TCP_FLAG_SYN,
            TCP_DEFAULT_WINDOW,
            &oversized_payload,
        )
        .is_empty());

        assert_eq!(
            try_build_tcp_segment_with_options(
                src,
                dst,
                12345,
                80,
                1,
                0,
                TCP_FLAG_SYN,
                TCP_DEFAULT_WINDOW,
                &[TcpOptionKind::Mss(1460)],
                &oversized_payload,
            ),
            Err(TcpError::SegmentTooLong)
        );
    }

    #[test]
    fn tcp_wire_admission_failure_is_fail_closed() {
        let src = Ipv4Addr::new(192, 0, 2, 1);
        let dst = Ipv4Addr::new(198, 51, 100, 2);

        WirePacket::fail_next_admission_for_test();
        assert_eq!(
            try_build_tcp_segment(
                src,
                dst,
                12345,
                80,
                1,
                0,
                TCP_FLAG_SYN,
                TCP_DEFAULT_WINDOW,
                &[],
            ),
            Err(TcpError::AllocationFailed)
        );

        WirePacket::fail_next_admission_for_test();
        assert!(build_tcp_segment(
            src,
            dst,
            12345,
            80,
            1,
            0,
            TCP_FLAG_SYN,
            TCP_DEFAULT_WINDOW,
            &[],
        )
        .is_empty());
    }

    #[test]
    fn tcp_option_wire_bytes_remain_exact() {
        assert_eq!(
            serialize_tcp_option(&TcpOptionKind::Mss(1460)).as_slice(),
            &[2, 4, 0x05, 0xb4]
        );
        assert_eq!(
            serialize_tcp_option(&TcpOptionKind::Unknown { kind: 30, len: 1 }).as_slice(),
            &[30, 2]
        );

        let serialized = serialize_tcp_options(&[
            TcpOptionKind::Mss(1460),
            TcpOptionKind::WindowScale(7),
            TcpOptionKind::SackPermitted,
        ]);
        assert_eq!(
            serialized.as_slice(),
            &[2, 4, 0x05, 0xb4, 3, 3, 7, 4, 2, 0, 0, 0]
        );
    }

    #[test]
    fn test_seq_arithmetic() {
        // Normal case
        assert!(seq_lt(100, 200));
        assert!(seq_le(100, 100));
        assert!(seq_gt(200, 100));

        // Wraparound case
        assert!(seq_lt(0xFFFFFFFF, 0));
        assert!(seq_gt(0, 0xFFFFFFFF));
    }

    #[test]
    fn test_tcp_state() {
        assert!(!TcpState::Closed.can_send());
        assert!(TcpState::Established.can_send());
        assert!(TcpState::Established.can_receive());
        assert!(!TcpState::TimeWait.can_receive());
    }

    #[test]
    fn active_timeout_owns_simultaneous_open_but_not_passive_child() {
        let local = Ipv4Addr::new(10, 0, 0, 1);
        let remote = Ipv4Addr::new(10, 0, 0, 2);
        let mut active = TcpControlBlock::new_client(local, 1000, remote, 2000, 1);

        active.state = TcpState::SynSent;
        assert!(active.active_open_needs_timeout());
        active.state = TcpState::SynReceived;
        assert!(!active.passive_open);
        assert!(active.active_open_needs_timeout());
        active.state = TcpState::Established;
        assert!(!active.active_open_needs_timeout());

        let passive = TcpControlBlock::new_server(local, 1000, remote, 2000, 1, 2);
        assert_eq!(passive.state, TcpState::SynReceived);
        assert!(passive.passive_open);
        assert!(
            !passive.active_open_needs_timeout(),
            "listener SYN queue is the passive child's sole timeout owner"
        );
    }

    fn sack_receiver() -> TcpControlBlock {
        mm::publish_heap_budgets();
        TcpControlBlock::new_client(
            Ipv4Addr::new(10, 0, 0, 1),
            1000,
            Ipv4Addr::new(10, 0, 0, 2),
            2000,
            1,
        )
    }

    fn sack_range(left_edge: u32, right_edge: u32) -> SackBlock {
        SackBlock {
            left_edge,
            right_edge,
        }
    }

    #[test]
    fn sack_first_block_precedes_both_option_limits() {
        for (ts, limit) in [(false, 4), (true, 3)] {
            for starts in [[500, 400, 300, 200, 100], [100, 200, 400, 500, 300]] {
                let mut tcb = sack_receiver();
                tcb.ts_enabled = ts;
                for (idx, seq) in starts.into_iter().enumerate() {
                    assert_eq!(tcb.ooo_insert(seq, &[0; 4], false), 4);
                    let blocks = tcb.generate_sack_blocks();
                    assert_eq!(blocks.len(), (idx + 1).min(limit));
                    assert_eq!(blocks[0], sack_range(seq, seq + 4));
                    for (i, block) in blocks.iter().enumerate() {
                        assert!(!blocks[..i].contains(block));
                    }
                    let mut wire = [0; 40];
                    let len = write_tcp_option(&TcpOptionKind::Sack(blocks), &mut wire);
                    assert_eq!(len, 2 + 8 * blocks.len());
                    assert_eq!(&wire[2..6], &seq.to_be_bytes());
                }
            }
        }
    }

    #[test]
    fn sack_promotes_appends_bridges_and_accepted_duplicates() {
        let mut tcb = sack_receiver();
        for seq in [100, 112, 300] {
            assert_eq!(tcb.ooo_insert(seq, &[0; 4], false), 4);
        }
        assert_eq!(tcb.ooo_insert(104, &[0; 4], false), 8);
        assert_eq!(tcb.generate_sack_blocks()[0], sack_range(100, 108));
        assert_eq!(tcb.ooo_insert(300, &[0; 4], false), 4);
        assert_eq!(tcb.generate_sack_blocks()[0], sack_range(300, 304));
        assert_eq!(tcb.ooo_insert(108, &[0; 4], false), 16);
        let merged = [sack_range(100, 116), sack_range(300, 304)];
        assert_eq!(tcb.generate_sack_blocks().as_slice(), &merged);
        assert_eq!(tcb.ooo_insert(300, &[0; 4], false), 4);
        assert_eq!(tcb.ooo_insert(105, &[0; 2], false), 16);
        assert_eq!(tcb.generate_sack_blocks().as_slice(), &merged);
        assert_eq!(tcb.ooo_bytes, 20);
    }

    #[test]
    fn sack_wraparound_preserves_priority_on_failed_insert() {
        let mut tcb = sack_receiver();
        tcb.rcv_nxt = u32::MAX - 32;
        assert_eq!(tcb.ooo_insert(100, &[0; 4], false), 4);
        assert_eq!(tcb.ooo_insert(u32::MAX - 3, &[0; 8], true), 8);
        let expected = [sack_range(u32::MAX - 3, 5), sack_range(100, 104)];
        assert_eq!(tcb.generate_sack_blocks().as_slice(), &expected);
        tcb.ooo_queue.fail_next_growth_for_test();
        assert_eq!(tcb.ooo_insert(50, &[0; 4], false), 0);
        tcb.ooo_queue[1].data.fail_next_growth_for_test();
        assert_eq!(tcb.ooo_insert(104, &[0; 4], false), 0);
        assert_eq!(tcb.generate_sack_blocks().as_slice(), &expected);

        // Bytes beyond the earlier FIN are discarded, but a duplicate of
        // the FIN itself still belongs to the wrapped block.
        assert_eq!(tcb.ooo_insert(100, &[0; 4], false), 4);
        assert_eq!(tcb.ooo_insert(4, &[0; 4], false), 8);
        assert_eq!(tcb.generate_sack_blocks()[0], sack_range(100, 104));
        assert_eq!(tcb.ooo_insert(4, &[], true), 8);
        assert_eq!(tcb.generate_sack_blocks().as_slice(), &expected);
    }

    #[test]
    fn sack_advancing_ack_omits_drained_and_purged_ranges() {
        let mut tcb = sack_receiver();
        assert_eq!(tcb.ooo_insert(300, &[0; 4], false), 4);
        assert_eq!(tcb.ooo_insert(200, &[0; 4], true), 4);
        assert_eq!(tcb.ooo_insert(100, &[0; 4], false), 4);
        // Even if reassembly stalls, never report a block covering the ACK.
        tcb.rcv_nxt = 101;
        tcb.recv_buffer.fail_next_growth_for_test();
        assert_eq!(tcb.ooo_drain_contiguous(), 0);
        let stalled = tcb.generate_sack_blocks();
        assert_eq!(stalled.len(), 2);
        assert!(!stalled.contains(&sack_range(100, 104)));
        assert_eq!(tcb.ooo_drain_contiguous(), 3);
        assert_eq!(tcb.rcv_nxt, 104);
        let blocks = tcb.generate_sack_blocks();
        assert_eq!(blocks.len(), 2);
        assert!(blocks.contains(&sack_range(200, 205)));
        assert!(blocks.contains(&sack_range(300, 304)));
        tcb.rcv_nxt = 200;
        assert_eq!(tcb.ooo_drain_contiguous(), 4);
        assert_eq!(tcb.rcv_nxt, 205);
        assert!(tcb.generate_sack_blocks().is_empty());
    }

    #[test]
    fn ooo_merge_preflights_complete_transitive_span() {
        mm::publish_heap_budgets();
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr::new(10, 0, 0, 1),
            1000,
            Ipv4Addr::new(10, 0, 0, 2),
            2000,
            1,
        );

        // Seed two adjacent legacy ranges directly. A one-pass scan starting
        // from the new range at 108 would skip [100,104), merge [104,108), and
        // need a second pass to discover the newly adjacent earlier range.
        for (seq, bytes) in [(100, &[1u8; 4][..]), (104, &[2u8; 4][..])] {
            tcb.ooo_queue
                .try_push(OooSegment {
                    seq,
                    data: AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, bytes)
                        .expect("OOO test payload admission"),
                    ts_spans: AdmittedVec::new(HeapClass::SocketPayload),
                    fin: false,
                })
                .map_err(|_| ())
                .expect("OOO test queue admission");
        }
        tcb.ooo_bytes = 8;

        assert_eq!(tcb.ooo_insert(108, &[3u8; 4], false), 12);
        assert_eq!(tcb.ooo_queue.len(), 1);
        let merged = tcb.ooo_queue.front().expect("merged OOO range");
        assert_eq!(merged.seq, 100);
        assert_eq!(
            merged.data.as_slice(),
            &[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
        );
        assert_eq!(tcb.ooo_bytes, 12);
    }

    #[test]
    fn ooo_queue_growth_failure_is_non_mutating() {
        mm::publish_heap_budgets();
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr::new(10, 0, 0, 1),
            1000,
            Ipv4Addr::new(10, 0, 0, 2),
            2000,
            1,
        );
        tcb.ooo_queue.fail_next_growth_for_test();

        assert_eq!(tcb.ooo_insert(100, &[9u8; 4], false), 0);
        assert!(tcb.ooo_queue.is_empty());
        assert_eq!(tcb.ooo_bytes, 0);
    }

    #[test]
    fn ooo_merge_preserves_earliest_fin_across_wrap() {
        mm::publish_heap_budgets();
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr::new(10, 0, 0, 1),
            1000,
            Ipv4Addr::new(10, 0, 0, 2),
            2000,
            1,
        );

        // [MAX-3, 0) carries FIN at sequence 0. The second range begins at 1,
        // immediately after that FIN. An injected byte at the FIN position must
        // merge transitively, preserve the earliest FIN, and discard all data
        // beyond it even though the sequence interval wraps through zero.
        for (seq, bytes, fin) in [
            (u32::MAX - 3, &[1u8; 4][..], true),
            (1, &[2u8; 3][..], false),
        ] {
            tcb.ooo_queue
                .try_push(OooSegment {
                    seq,
                    data: AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, bytes)
                        .expect("OOO wrap payload admission"),
                    ts_spans: AdmittedVec::new(HeapClass::SocketPayload),
                    fin,
                })
                .map_err(|_| ())
                .expect("OOO wrap queue admission");
        }
        tcb.ooo_bytes = 7;

        assert_eq!(tcb.ooo_insert(0, &[9], false), 4);
        assert_eq!(tcb.ooo_queue.len(), 1);
        let merged = tcb.ooo_queue.front().expect("wrapped merged range");
        assert_eq!(merged.seq, u32::MAX - 3);
        assert_eq!(merged.data.as_slice(), &[1, 1, 1, 1]);
        assert!(merged.fin);
        assert_eq!(tcb.ooo_bytes, 4);
    }

    #[test]
    fn cubic_and_bbr_congestion_control_behavior() {
        assert_eq!(
            TcpCongestionAlgorithm::from_name("cubic\0"),
            Some(TcpCongestionAlgorithm::Cubic)
        );
        assert_eq!(
            TcpCongestionAlgorithm::from_name("bbr"),
            Some(TcpCongestionAlgorithm::Bbr)
        );
        assert_eq!(
            TcpCongestionAlgorithm::from_name("reno"),
            Some(TcpCongestionAlgorithm::Reno)
        );
        assert_eq!(TcpCongestionAlgorithm::from_name("unknown"), None);
        assert_eq!(integer_cbrt_u64(0), 0);
        assert_eq!(integer_cbrt_u64(27), 3);
        assert_eq!(integer_cbrt_u64(1_000_000_000), 1000);

        let local = Ipv4Addr::new(10, 0, 0, 1);
        let remote = Ipv4Addr::new(10, 0, 0, 2);

        // CUBIC: beta = 0.7 on triple-dup ACK loss and concave/convex growth in CA.
        let mut cubic_tcb = TcpControlBlock::new_client(local, 12345, remote, 80, 1000);
        cubic_tcb.set_congestion_algorithm(TcpCongestionAlgorithm::Cubic);
        cubic_tcb.snd_mss = 1460;
        cubic_tcb.cwnd = 20 * 1460;
        cubic_tcb.snd_una = 1000;
        cubic_tcb.snd_nxt = 1000 + 20 * 1460;
        cubic_tcb.srtt_us = 20_000; // 20ms RTT

        assert_eq!(
            update_congestion_control(&mut cubic_tcb, 0, true, 1000, 100),
            CongestionAction::LimitedTransmit
        );
        assert_eq!(
            update_congestion_control(&mut cubic_tcb, 0, true, 1000, 105),
            CongestionAction::LimitedTransmit
        );
        assert_eq!(
            update_congestion_control(&mut cubic_tcb, 0, true, 1000, 110),
            CongestionAction::FastRetransmit
        );
        // 0.7 * (20 * 1460) = 20440 > Reno's 0.5 * 29200 = 14600
        assert_eq!(cubic_tcb.ssthresh, 20_440);
        assert_eq!(cubic_tcb.congestion_state, TcpCongestionState::FastRecovery);

        // Full ACK exits FastRecovery into CA and grows along the cubic curve.
        let full_ack = cubic_tcb.recover;
        assert_eq!(
            update_congestion_control(&mut cubic_tcb, 1460, false, full_ack, 200),
            CongestionAction::None
        );
        assert_eq!(
            cubic_tcb.congestion_state,
            TcpCongestionState::CongestionAvoidance
        );
        let cwnd_after_fr = cubic_tcb.cwnd;
        update_congestion_control(&mut cubic_tcb, 1460, false, full_ack + 1460, 1500);
        assert!(cubic_tcb.cwnd > cwnd_after_fr);

        // BBR: estimates bottleneck bandwidth + min RTT and does not halve cwnd on 3 dup ACKs.
        let mut bbr_tcb = TcpControlBlock::new_client(local, 12346, remote, 80, 5000);
        bbr_tcb.set_congestion_algorithm(TcpCongestionAlgorithm::Bbr);
        bbr_tcb.snd_mss = 1460;
        bbr_tcb.srtt_us = 10_000; // 10ms RTT
        bbr_tcb.snd_una = 5000;
        bbr_tcb.snd_nxt = 5000 + 10 * 1460;
        // Feed 4 RTT windows of steady bandwidth to transition Startup -> Drain -> ProbeBw.
        for round in 1..=6u64 {
            let t = round * 20;
            update_congestion_control(
                &mut bbr_tcb,
                4 * 1460,
                false,
                5000 + (round as u32) * 1460,
                t,
            );
        }
        let bbr_cwnd_before_loss = bbr_tcb.cwnd;
        if let TcpCongestionData::Bbr(st) = bbr_tcb.congestion_data {
            assert!(st.btl_bw_bps > 0);
            assert!(st.pacing_rate_bps > 0);
            assert_eq!(st.rt_prop_us, 10_000);
            assert_ne!(st.mode, BbrMode::Startup);
        } else {
            panic!("expected BBR state");
        }
        // Single loss event triggers FastRetransmit without halving ssthresh below 4*MSS.
        update_congestion_control(&mut bbr_tcb, 0, true, 5000, 200);
        update_congestion_control(&mut bbr_tcb, 0, true, 5000, 201);
        assert_eq!(
            update_congestion_control(&mut bbr_tcb, 0, true, 5000, 202),
            CongestionAction::FastRetransmit
        );
        assert!(bbr_tcb.ssthresh >= bbr_cwnd_before_loss.min(4 * 1460));
    }

    #[test]
    fn rfc7323_timestamps_paws_and_rttm() {
        // Aligned 12-byte [Nop, Nop, Timestamps] must NOT emit redundant EOL padding.
        let ts_bytes = serialize_tcp_options(&[
            TcpOptionKind::Nop,
            TcpOptionKind::Nop,
            TcpOptionKind::Timestamps {
                ts_val: 0x0102_0304,
                ts_ecr: 0x0506_0708,
            },
        ]);
        assert_eq!(ts_bytes.len(), TCP_TIMESTAMP_OPT_ALIGNED_LEN);
        let seg = build_tcp_segment_with_options(
            Ipv4Addr::new(127, 0, 0, 1),
            Ipv4Addr::new(127, 0, 0, 1),
            40000,
            8080,
            1000,
            2000,
            TCP_FLAG_ACK,
            65535,
            &[
                TcpOptionKind::Nop,
                TcpOptionKind::Nop,
                TcpOptionKind::Timestamps {
                    ts_val: 0x0102_0304,
                    ts_ecr: 0x0506_0708,
                },
            ],
            &[],
        );
        let hdr = parse_tcp_header(seg.as_slice()).expect("parse ts header");
        let parsed = parse_tcp_options(seg.as_slice(), &hdr);
        assert_eq!(parsed.timestamps, Some((0x0102_0304, 0x0506_0708)));

        // Wraparound-safe 32-bit timestamp comparison.
        assert!(ts_lt(u32::MAX, 0));
        assert!(ts_ge(0, u32::MAX));

        // PAWS rejection + 24-day idle bypass + RTTM measurement.
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr::new(127, 0, 0, 1),
            40000,
            Ipv4Addr::new(127, 0, 0, 1),
            8080,
            10_000,
        );
        tcb.ts_enabled = true;
        tcb.ts_recent = 500;
        tcb.ts_recent_age_ms = 1_000;
        tcb.rcv_nxt = 20_000;
        tcb.last_ack_sent = 20_000;

        // Effective data MSS deducts 12 bytes when timestamps are enabled.
        assert_eq!(tcb.effective_data_mss(1460), 1448);

        // Stale TSval < ts_recent rejected by PAWS within 24-day window.
        assert!(!tcb.check_paws(499, 2_000));
        // Fresh TSval >= ts_recent accepted.
        assert!(tcb.check_paws(500, 2_000));
        assert!(tcb.check_paws(550, 2_000));
        // Idle > 24 days bypasses stale ts_recent.
        assert!(tcb.check_paws(100, 1_000 + TCP_PAWS_IDLE_MS + 1));

        // TS.Recent updates on in-order segment.
        tcb.update_ts_recent(600, 20_000, 2_500);
        assert_eq!(tcb.ts_recent, 600);
        assert_eq!(tcb.ts_recent_age_ms, 2_500);

        // RTTM updates SRTT from echoed TSecr.
        let sent_ts = tcb.current_ts_val(2_000);
        assert!(tcb.update_rtt_from_timestamp(sent_ts, 2_050));
        assert_eq!(tcb.srtt_us, 50_000);
    }

    #[test]
    fn tfo_option_wire_roundtrip_and_cookie_validation() {
        mm::publish_heap_budgets();
        let src = Ipv4Addr::new(10, 0, 0, 1);
        let dst = Ipv4Addr::new(10, 0, 0, 2);

        // Cookie request (kind=34, len=2)
        let req_seg = try_build_tcp_segment_with_options(
            src,
            dst,
            40000,
            80,
            1000,
            0,
            TCP_FLAG_SYN,
            TCP_DEFAULT_WINDOW,
            &[
                TcpOptionKind::Mss(TCP_ETHERNET_MSS),
                TcpOptionKind::FastOpen {
                    cookie: [0u8; 16],
                    len: 0,
                },
            ],
            &[],
        )
        .expect("build TFO cookie request SYN");
        let hdr = parse_tcp_header(req_seg.as_slice()).expect("parse req hdr");
        let opts = parse_tcp_options(req_seg.as_slice(), &hdr);
        assert_eq!(opts.fastopen, Some(([0u8; 16], 0)));

        // Cookie generation requires CSPRNG entropy (never predictable timestamps).
        let _ = security::rng::init_global();
        let key = tfo_peer_key_v4(src);
        let cookie = generate_tfo_cookie(77, key).expect("CSPRNG-backed TFO cookie");
        assert!(validate_tfo_cookie(77, key, &cookie));
        assert!(!validate_tfo_cookie(78, key, &cookie));
        let mut forged = cookie;
        forged[0] ^= 0x01;
        assert!(!validate_tfo_cookie(77, key, &forged));
        assert!(!validate_tfo_cookie(77, key, &cookie[..4]));

        let mut c16 = [0u8; 16];
        c16[..8].copy_from_slice(&cookie);
        let cookie_seg = try_build_tcp_segment_with_options(
            src,
            dst,
            40001,
            80,
            2000,
            0,
            TCP_FLAG_SYN,
            TCP_DEFAULT_WINDOW,
            &[
                TcpOptionKind::Mss(TCP_ETHERNET_MSS),
                TcpOptionKind::FastOpen {
                    cookie: c16,
                    len: 8,
                },
            ],
            b"GET /",
        )
        .expect("build TFO SYN+data");
        let hdr2 = parse_tcp_header(cookie_seg.as_slice()).expect("parse cookie hdr");
        let opts2 = parse_tcp_options(cookie_seg.as_slice(), &hdr2);
        assert_eq!(opts2.fastopen, Some((c16, 8)));
        assert_eq!(&cookie_seg.as_slice()[hdr2.header_len()..], b"GET /");

        // Client cache store/lookup/cleanup preserving 8B/16B cookies, peer MSS, and blackhole backoff.
        tfo_cache_store(77, key, c16, 8, None);
        assert_eq!(
            tfo_cache_lookup(77, key, 100),
            Some((c16, 8, TFO_DEFAULT_PEER_MSS))
        );
        let c16_full = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
            0xff, 0x01,
        ];
        tfo_cache_store(77, key, c16_full, 16, Some(1200));
        assert_eq!(tfo_cache_lookup(77, key, 100), Some((c16_full, 16, 1200)));
        // Invalid odd length must be ignored without corrupting the cached entry.
        tfo_cache_store(77, key, [0u8; 16], 7, Some(1460));
        assert_eq!(tfo_cache_lookup(77, key, 100), Some((c16_full, 16, 1200)));
        // Recording a data-bearing SYN timeout suppresses TFO until the backoff window expires.
        tfo_cache_record_timeout(77, key, 100);
        assert!(tfo_is_blackholed(77, key, 100 + TFO_BLACKHOLE_MS - 1));
        assert_eq!(tfo_cache_lookup(77, key, 100 + TFO_BLACKHOLE_MS - 1), None);
        assert!(!tfo_is_blackholed(77, key, 100 + TFO_BLACKHOLE_MS));
        assert_eq!(
            tfo_cache_lookup(77, key, 100 + TFO_BLACKHOLE_MS),
            Some((c16_full, 16, 1200))
        );
        tfo_cache_cleanup_namespace(77);
        assert_eq!(tfo_cache_lookup(77, key, 100), None);
    }

    #[test]
    fn tcp_pacing_rate_computes_cubic_and_bbr_rates_for_fq_qdisc() {
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr([10, 0, 2, 15]),
            40000,
            Ipv4Addr([10, 0, 2, 2]),
            80,
            1000,
        );
        tcb.srtt_us = 10_000; // 10ms RTT
        tcb.cwnd = 10_000; // 10 KB cwnd
        tcb.ssthresh = 100_000; // Slow Start -> 2.0x gain -> 2 MB/s

        tcb.congestion_data = TcpCongestionData::for_algorithm(TcpCongestionAlgorithm::Cubic);
        assert_eq!(tcb.pacing_rate_bps(), 2_000_000);
        assert_eq!(tcb.pacing_delay_ns(1_000), 500_000); // 0.5 ms per 1KB at 2 MB/s

        // In Congestion Avoidance (cwnd >= ssthresh/2), CUBIC uses 1.2x gain -> 1.2 MB/s.
        tcb.ssthresh = 15_000;
        assert_eq!(tcb.pacing_rate_bps(), 1_200_000);

        // BBR uses its explicit `pacing_rate_bps` when populated.
        let mut bbr = BbrState::new();
        bbr.pacing_rate_bps = 5_000_000;
        tcb.congestion_data = TcpCongestionData::Bbr(bbr);
        assert_eq!(tcb.pacing_rate_bps(), 5_000_000);
        assert_eq!(tcb.pacing_delay_ns(1_000), 200_000); // 0.2 ms per 1KB at 5 MB/s

        // Reno ACKs in congestion avoidance must follow additive-increase cwnd growth.
        tcb.congestion_data = TcpCongestionData::Reno;
        tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
        tcb.ssthresh = 10_000;
        tcb.cwnd = 14_600;
        let before = tcb.cwnd;
        let _ = update_congestion_control(&mut tcb, 1460, false, 2460, 100);
        assert!(
            tcb.cwnd > before,
            "Reno congestion avoidance must increase cwnd on new ACK"
        );
    }

    #[test]
    fn tcp_rack_time_based_loss_detection_and_reorder_window() {
        mm::publish_heap_budgets();
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr([10, 0, 2, 15]),
            41000,
            Ipv4Addr([10, 0, 2, 2]),
            443,
            1000,
        );
        tcb.state = TcpState::Established;
        tcb.snd_una = 1000;
        tcb.snd_nxt = 4000;
        update_rtt(&mut tcb, 20_000); // 20 ms SRTT & min_rtt -> reo_wnd = 5 ms

        let make_seg = |seq: u32, sent_at: u64| {
            let mut data = AdmittedVec::new(HeapClass::SocketPayload);
            let _ = data.try_extend_from_slice(&[0x5au8; 1000]);
            TcpSegment::new(seq, data, sent_at, false)
        };
        // Three segments in flight: seg0 at t=100, seg1 at t=108, seg2 at t=110.
        let _ = tcb.send_buffer.try_push(make_seg(1000, 100));
        let _ = tcb.send_buffer.try_push(make_seg(2000, 108));
        let _ = tcb.send_buffer.try_push(make_seg(3000, 110));
        tcb.send_buffer_bytes = 3000;

        // Only 1 SACK block arrives for seg2 at t=130 (RTT=20ms).
        // Classic RFC 6675 needs 3 SACKed segments above seg0, so it marks nothing.
        tcb.process_sack_blocks_at(
            &[SackBlock {
                left_edge: 3000,
                right_edge: 4000,
            }],
            130,
        );
        tcb.sack_mark_lost();
        assert!(!tcb.send_buffer[0].lost);
        assert!(!tcb.send_buffer[1].lost);

        // RACK detects seg0 as lost immediately (100 + 20 + 5 = 125 <= 130),
        // while sparing seg1 (108 + 20 + 5 = 133 > 130) and arming its timer at 133.
        let (marked, next_timer) = tcb.rack_detect_loss(130);
        assert_eq!(marked, 1);
        assert!(tcb.send_buffer[0].lost);
        assert!(!tcb.send_buffer[1].lost);
        assert_eq!(next_timer, 133);

        // Once the reorder timer reaches 133 ms, seg1 is marked lost too.
        let (marked2, next_timer2) = tcb.rack_detect_loss(133);
        assert_eq!(marked2, 1);
        assert!(tcb.send_buffer[1].lost);
        assert_eq!(next_timer2, 0);

        // Delivering an older segment after a higher sequence sets rack_reord_seen
        // and expands the reordering window.
        tcb.rack_update_on_delivery(108, 3000, false, 134);
        assert!(tcb.rack_reord_seen);
        assert!(tcb.rack_reo_wnd_us >= 10_000);

        // Entering RACK loss recovery reduces cwnd/ssthresh once per recovery window
        // and stays idempotent while already in FastRecovery.
        tcb.cwnd = 20_000;
        tcb.ssthresh = 65_535;
        tcb.congestion_state = TcpCongestionState::CongestionAvoidance;
        tcb.enter_rack_loss_recovery(135);
        assert_eq!(tcb.congestion_state, TcpCongestionState::FastRecovery);
        assert_eq!(tcb.recover, tcb.snd_nxt);
        let cwnd_after_first = tcb.cwnd;
        let ssthresh_after_first = tcb.ssthresh;
        assert!(ssthresh_after_first < 65_535);
        tcb.enter_rack_loss_recovery(136);
        assert_eq!(tcb.cwnd, cwnd_after_first);
        assert_eq!(tcb.ssthresh, ssthresh_after_first);
    }

    #[test]
    fn tcp_tlp_tail_loss_probe_pto_and_firing() {
        mm::publish_heap_budgets();
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr([10, 0, 2, 15]),
            41001,
            Ipv4Addr([10, 0, 2, 2]),
            443,
            5000,
        );
        tcb.state = TcpState::Established;
        tcb.snd_una = 5000;
        tcb.snd_nxt = 7000;
        update_rtt(&mut tcb, 30_000); // 30ms SRTT -> 2*SRTT = 60ms

        let make_seg = |seq: u32, sent_at: u64| {
            let mut data = AdmittedVec::new(HeapClass::SocketPayload);
            let _ = data.try_extend_from_slice(&[0xa5u8; 1000]);
            TcpSegment::new(seq, data, sent_at, false)
        };
        let _ = tcb.send_buffer.try_push(make_seg(5000, 100));
        tcb.send_buffer_bytes = 1000;
        // Single segment in flight includes WCDelAckT (200ms) -> 245ms, clamped by RTO.
        let single_pto = tcb.compute_tlp_pto_ms();
        assert!(single_pto >= 200);

        // Add a second segment: 2 segments in flight -> PTO = 2 * SRTT = 60ms.
        let _ = tcb.send_buffer.try_push(make_seg(6000, 105));
        tcb.send_buffer_bytes = 2000;
        assert_eq!(tcb.compute_tlp_pto_ms(), 60);

        tcb.arm_tlp_timer(105);
        assert_eq!(tcb.tlp_pto_deadline_ms, 165);
        assert_eq!(tcb.check_tlp_due(164), None);

        // At t=165, TLP fires on the tail (highest-sequence) segment index 1.
        assert_eq!(tcb.check_tlp_due(165), Some(1));
        assert!(tcb.tlp_probe_in_flight);
        assert_eq!(tcb.tlp_high_seq, 7000);
        assert_eq!(tcb.tlp_probes_sent, 1);
        // Only one TLP probe allowed in flight at a time.
        assert_eq!(tcb.check_tlp_due(200), None);

        // Full ACK clears tlp_probe_in_flight and disarms timer when buffer empties.
        let _ = handle_ack(&mut tcb, 7000, 195);
        assert!(!tcb.tlp_probe_in_flight);
        assert_eq!(tcb.tlp_pto_deadline_ms, 0);
    }

    #[test]
    fn initial_cwnd_iw10_and_rcv_adv_never_shrinks_right_edge() {
        // RFC 6928 IW10 on Ethernet MSS and 2*MSS on 16 KiB loopback MSS.
        assert_eq!(initial_cwnd(TCP_ETHERNET_MSS), 14_600);
        assert_eq!(initial_cwnd(TCP_LOOPBACK_MSS), 32_768);
        assert_eq!(TCP_MIN_RTO_MS, 200);

        // RFC 793 §3.7 / Linux tcp_select_window right-edge monotonicity:
        // once ack=1000 with win=65535 (right edge 66535) is advertised,
        // subsequent smaller window proposals must not pull rcv_adv backwards.
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr([10, 0, 2, 15]),
            50_000,
            Ipv4Addr([10, 0, 2, 2]),
            80,
            100,
        );
        tcb.rcv_nxt = 1000;
        tcb.record_rcv_adv(1000, 65535);
        assert_eq!(tcb.rcv_adv, Some(66_535));

        tcb.record_rcv_adv(1000, 64_095);
        assert_eq!(tcb.rcv_adv, Some(66_535));

        // Advancing rcv_nxt + window advances right edge monotonically.
        tcb.rcv_nxt = 2440;
        tcb.record_rcv_adv(2440, 65535);
        assert_eq!(tcb.rcv_adv, Some(67_975));
    }

    #[test]
    fn syn_cookie_binds_net_ns_id_and_client_isn() {
        let local_ip = Ipv4Addr([10, 0, 2, 15]);
        let remote_ip = Ipv4Addr([10, 0, 2, 2]);
        let now_ms = 20_000u64;
        let client_isn = 0x1234_5678u32;
        let (mss_idx, mss) = syn_cookie_select_mss(Some(1460));

        let cookie = generate_syn_cookie_isn(
            now_ms, 10, local_ip, 80, remote_ip, 50_000, client_isn, mss_idx,
        );
        // Valid in exact same namespace + client ISN.
        let validated = validate_syn_cookie(
            now_ms + 1000,
            10,
            cookie,
            local_ip,
            80,
            remote_ip,
            50_000,
            client_isn,
        )
        .expect("matching ns and client ISN must validate");
        assert_eq!(validated.mss, mss);

        // Cross-namespace forgery must fail.
        assert!(validate_syn_cookie(
            now_ms + 1000,
            11,
            cookie,
            local_ip,
            80,
            remote_ip,
            50_000,
            client_isn,
        )
        .is_none());

        // Client ISN replay/substitution must fail.
        assert!(validate_syn_cookie(
            now_ms + 1000,
            10,
            cookie,
            local_ip,
            80,
            remote_ip,
            50_000,
            client_isn.wrapping_add(1),
        )
        .is_none());
    }

    #[test]
    fn ooo_contiguous_tail_append_copies_linearly_and_preserves_timestamps() {
        let _payload_guard = crate::SOCKET_PAYLOAD_HEAVY_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let run_case = |count: usize, seg_len: usize| -> usize {
            let mut tcb = TcpControlBlock::new_client(
                Ipv4Addr([10, 0, 0, 1]),
                40_000,
                Ipv4Addr([10, 0, 0, 2]),
                80,
                1,
            );
            tcb.state = TcpState::Established;
            tcb.rcv_nxt = 1000;
            tcb.rcv_wnd = (count * seg_len + 4096) as u32;
            tcb.rx_ts_tracking = true;

            reset_ooo_copy_bytes_for_test();
            // Leave a 1024-byte hole at [1000..2024), then insert `count` contiguous segments.
            let base_seq = 1000u32 + seg_len as u32;
            let mut payload = vec![0u8; seg_len];
            for i in 0..count {
                payload.fill((i & 0xff) as u8);
                let seq = base_seq.wrapping_add((i * seg_len) as u32);
                let ts_ns = 1_000_000u64 + (i as u64) * 1_000;
                let merged_len = tcb.ooo_insert_at(seq, &payload, false, ts_ns);
                assert_eq!(merged_len as usize, (i + 1) * seg_len);
            }
            let copied = ooo_copy_bytes_for_test();
            assert_eq!(tcb.ooo_queue.len(), 1);
            assert_eq!(tcb.ooo_bytes as usize, count * seg_len);

            // Verify byte contents and per-segment timestamp boundaries stayed intact.
            let front = tcb.ooo_queue.front().expect("single merged OOO run");
            assert_eq!(front.data.len(), count * seg_len);
            assert_eq!(front.ts_spans.len(), count);
            for i in 0..count {
                let start = i * seg_len;
                let end = start + seg_len;
                assert!(front.data.as_slice()[start..end]
                    .iter()
                    .all(|&b| b == (i & 0xff) as u8));
                assert_eq!(front.ts_spans[i], (end, 1_000_000u64 + (i as u64) * 1_000));
            }
            copied
        };

        let seg_len = 1024usize;
        let copied_64 = run_case(64, seg_len);
        let copied_128 = run_case(128, seg_len);

        // Amortized geometric growth copies < 4x total payload bytes (vs ~32x/64x quadratic).
        assert!(
            copied_64 <= 4 * 64 * seg_len,
            "64 segments copied {} bytes (expected linear <= {})",
            copied_64,
            4 * 64 * seg_len
        );
        assert!(
            copied_128 <= 4 * 128 * seg_len,
            "128 segments copied {} bytes (expected linear <= {})",
            copied_128,
            4 * 128 * seg_len
        );
        assert!(
            copied_128 * 10 <= copied_64 * 25,
            "copy growth from 64 ({}) to 128 ({}) must be linear, not quadratic",
            copied_64,
            copied_128
        );
    }

    #[test]
    fn ack_and_rack_visit_constant_segments_regardless_of_send_buffer_depth() {
        let _payload_guard = crate::SOCKET_PAYLOAD_HEAVY_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let measure = |queue_len: usize| -> (usize, usize) {
            let mut tcb = TcpControlBlock::new_client(
                Ipv4Addr([10, 0, 0, 1]),
                40_100,
                Ipv4Addr([10, 0, 0, 2]),
                443,
                2,
            );
            tcb.state = TcpState::Established;
            tcb.snd_una = 1000;
            tcb.snd_nxt = 1000u32.wrapping_add((queue_len * 1000) as u32);
            update_rtt(&mut tcb, 20_000);

            for i in 0..queue_len {
                let mut data = AdmittedVec::new(HeapClass::SocketPayload);
                data.try_extend_from_slice(&[0x33u8; 1000]).unwrap();
                let seq = 1000u32.wrapping_add((i * 1000) as u32);
                let sent_at = 100u64 + (i as u64 / 4);
                tcb.send_buffer
                    .try_push(TcpSegment::new(seq, data, sent_at, false))
                    .map_err(|_| ())
                    .unwrap();
            }
            tcb.send_buffer_bytes = queue_len * 1000;

            reset_ack_visit_counters_for_test();
            let ack_update = handle_ack(&mut tcb, 2000, 120);
            assert_eq!(ack_update.newly_acked, 1000);
            assert_eq!(tcb.send_buffer.len(), queue_len - 1);
            let (marked, _) = tcb.rack_detect_loss(120);
            assert_eq!(marked, 0);
            assert_eq!(tcb.send_buffer.find_retransmit_pending_due(120), None);
            (
                rack_segments_visited_for_test(),
                pending_scan_visited_for_test(),
            )
        };

        let (rack_16, pending_16) = measure(16);
        let (rack_512, pending_512) = measure(512);
        assert_eq!(rack_16, 1, "in-order ACK should inspect only front segment");
        assert_eq!(
            rack_512, 1,
            "RACK work on in-order ACK must stay O(1) at 512 segments"
        );
        assert_eq!(pending_16, 0);
        assert_eq!(pending_512, 0);
    }

    #[test]
    fn rack_detect_loss_handles_retransmitted_out_of_order_sent_at_and_stops_early() {
        mm::publish_heap_budgets();
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr([10, 0, 0, 1]),
            40_101,
            Ipv4Addr([10, 0, 0, 2]),
            443,
            3,
        );
        tcb.state = TcpState::Established;
        tcb.snd_una = 1000;
        tcb.snd_nxt = 1000 + 100 * 1000;
        update_rtt(&mut tcb, 20_000); // 20 ms RTT -> 5 ms reo_wnd

        for i in 0..100usize {
            let mut data = AdmittedVec::new(HeapClass::SocketPayload);
            data.try_extend_from_slice(&[0x44u8; 1000]).unwrap();
            let seq = 1000u32 + (i as u32) * 1000;
            let sent_at = 100u64 + (i as u64) * 5;
            tcb.send_buffer
                .try_push(TcpSegment::new(seq, data, sent_at, false))
                .map_err(|_| ())
                .unwrap();
        }
        tcb.send_buffer_bytes = 100 * 1000;

        // Retransmit seg[0] at t=200 so seg[0].sent_at > seg[1].sent_at (105).
        tcb.send_buffer[0].retrans_count = 1;
        tcb.send_buffer.update_sent_at(0, 200);

        // SACK seg[2] (sent at t=110) at t=135 so RACK reference becomes (110, 4000).
        tcb.rack_update_on_delivery(110, 4000, false, 135);
        tcb.send_buffer[2].sacked = true;

        reset_ack_visit_counters_for_test();
        let (marked, next_timer) = tcb.rack_detect_loss(135);
        assert_eq!(
            marked, 1,
            "seg[1] behind retransmitted seg[0] must be detected"
        );
        assert!(!tcb.send_buffer[0].lost);
        assert!(tcb.send_buffer[1].lost);
        assert!(!tcb.send_buffer[2].lost);
        assert_eq!(next_timer, 0);
        // Must visit only seg[0] (reordered), seg[1] (lost), and seg[2] (early break).
        assert_eq!(rack_segments_visited_for_test(), 3);
    }

    #[test]
    fn send_queue_retransmit_pending_count_tracks_all_transitions() {
        mm::publish_heap_budgets();
        let mut queue = TcpSendQueue::new(HeapClass::SocketPayload);
        let mk = |seq: u32, sent_at: u64, pending: bool| {
            let mut data = AdmittedVec::new(HeapClass::SocketPayload);
            data.try_extend_from_slice(b"abcd").unwrap();
            TcpSegment::new(seq, data, sent_at, pending)
        };

        queue.ensure_capacity_for(4).unwrap();
        queue.push_reserved(mk(100, 10, false)).unwrap();
        queue.push_reserved(mk(104, 11, true)).unwrap();
        assert_eq!(queue.retransmit_pending_count(), 1);
        assert_eq!(queue.find_retransmit_pending_due(20), Some(1));

        queue.push_front_reserved(mk(96, 9, true)).unwrap();
        assert_eq!(queue.retransmit_pending_count(), 2);
        assert_eq!(queue.find_retransmit_pending_due(20), Some(0));

        // Idempotent true/false updates do not double-count.
        queue.set_retransmit_pending(0, true);
        assert_eq!(queue.retransmit_pending_count(), 2);
        queue.set_retransmit_pending(0, false);
        assert_eq!(queue.retransmit_pending_count(), 1);
        queue.set_retransmit_pending(0, false);
        assert_eq!(queue.retransmit_pending_count(), 1);

        let _ = queue.pop_front(); // pops seq 96 (pending=false)
        assert_eq!(queue.retransmit_pending_count(), 1);
        let _ = queue.pop_front(); // pops seq 100 (pending=false)
        assert_eq!(queue.retransmit_pending_count(), 1);
        let _ = queue.pop_front(); // pops seq 104 (pending=true)
        assert_eq!(queue.retransmit_pending_count(), 0);

        reset_ack_visit_counters_for_test();
        assert_eq!(queue.find_retransmit_pending_due(20), None);
        assert_eq!(pending_scan_visited_for_test(), 0);

        queue.try_push(mk(200, 20, true)).map_err(|_| ()).unwrap();
        assert_eq!(queue.retransmit_pending_count(), 1);
        queue.clear();
        assert_eq!(queue.retransmit_pending_count(), 0);
    }

    #[test]
    fn fin_retry_failure_counting_bounds_attempts_and_tracks_retry_start() {
        let mut tcb = TcpControlBlock::new_client(
            Ipv4Addr([10, 0, 2, 15]),
            44_000,
            Ipv4Addr([10, 0, 2, 2]),
            443,
            1000,
        );
        tcb.state = TcpState::FinWait1;
        tcb.fin_sent_time = 100;
        tcb.fin_retries = 1;
        tcb.fin_retransmit_in_flight = true;

        assert_eq!(tcb.fin_attempts(), 1);
        assert_eq!(tcb.fin_retry_start(), 100);

        // Rejected FIN retransmits must increment fin_attempts and advance fin_retry_start
        // so failing transmissions still make forward progress toward orphan teardown.
        tcb.record_fin_failure(150);
        assert_eq!(tcb.fin_attempts(), 2);
        assert_eq!(tcb.fin_retry_start(), 150);

        tcb.record_fin_failure(220);
        assert_eq!(tcb.fin_attempts(), 3);
        assert_eq!(tcb.fin_retry_start(), 220);

        tcb.fin_sent_time = 300;
        assert_eq!(tcb.fin_retry_start(), 300);

        // Saturates cleanly at u8::MAX instead of wrapping back to zero.
        tcb.fin_retry_failures = u8::MAX - 1;
        tcb.record_fin_failure(350);
        assert_eq!(tcb.fin_retry_failures, u8::MAX);
        assert_eq!(tcb.fin_attempts(), u8::MAX);

        // Reset clears both transmit retries and failed-send counters.
        tcb.reset_fin_retries();
        assert_eq!(tcb.fin_retries, 0);
        assert_eq!(tcb.fin_retry_failures, 0);
        assert_eq!(tcb.fin_attempts(), 0);
        assert_eq!(tcb.fin_failed_at, 0);
        assert!(!tcb.fin_retransmit_in_flight);
    }

    #[test]
    fn syn_cookie_ipv6_binds_netns_listener_tuple_and_expiry() {
        let local_ip6: [u8; 16] = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let remote_ip6: [u8; 16] = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
        let other_ip6: [u8; 16] = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9];
        let now_ms = 40_000u64;
        let client_isn = 0xfeed_beefu32;

        let valid_ctx =
            SynCookieV6::new(100, 7, (local_ip6, 443), (remote_ip6, 51_234), client_isn);
        let cookie = valid_ctx.issue(now_ms);
        let recovered = valid_ctx
            .validate(now_ms + 1_000, cookie)
            .expect("matching IPv6 namespace, listener, 4-tuple, and client ISN must validate");
        assert_eq!(recovered.iss, cookie);
        assert_eq!(recovered.mss, syn_cookie_select_mss(Some(1220)).1);

        // Cross-namespace forgery fails.
        let wrong_ns = SynCookieV6::new(101, 7, (local_ip6, 443), (remote_ip6, 51_234), client_isn);
        assert!(wrong_ns.validate(now_ms + 1_000, cookie).is_none());

        // Cross-listener forgery fails.
        let wrong_listener =
            SynCookieV6::new(100, 8, (local_ip6, 443), (remote_ip6, 51_234), client_isn);
        assert!(wrong_listener.validate(now_ms + 1_000, cookie).is_none());

        // Endpoint address / port / client ISN tampering fails.
        let wrong_local =
            SynCookieV6::new(100, 7, (other_ip6, 443), (remote_ip6, 51_234), client_isn);
        let wrong_remote =
            SynCookieV6::new(100, 7, (local_ip6, 443), (other_ip6, 51_234), client_isn);
        let wrong_port =
            SynCookieV6::new(100, 7, (local_ip6, 443), (remote_ip6, 51_235), client_isn);
        let wrong_isn = SynCookieV6::new(
            100,
            7,
            (local_ip6, 443),
            (remote_ip6, 51_234),
            client_isn.wrapping_add(1),
        );
        assert!(wrong_local.validate(now_ms + 1_000, cookie).is_none());
        assert!(wrong_remote.validate(now_ms + 1_000, cookie).is_none());
        assert!(wrong_port.validate(now_ms + 1_000, cookie).is_none());
        assert!(wrong_isn.validate(now_ms + 1_000, cookie).is_none());

        // Expired and wrapped time-slot cookies are rejected.
        let expired_ms =
            now_ms + (TCP_SYN_COOKIE_MAX_AGE_SLOTS as u64 + 2) * TCP_SYN_COOKIE_TIME_GRANULARITY_MS;
        let wrapped_ms = now_ms + 40 * TCP_SYN_COOKIE_TIME_GRANULARITY_MS;
        assert!(valid_ctx.validate(expired_ms, cookie).is_none());
        assert!(valid_ctx.validate(wrapped_ms, cookie).is_none());
    }
}
