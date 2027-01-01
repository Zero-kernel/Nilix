//! `AF_PACKET` (`SOCK_RAW` / `SOCK_DGRAM`) and `AF_INET` `SOCK_RAW` Packet Capture & Injection
//!
//! Provides Linux-compatible packet sockets (family `AF_PACKET = 17`) and IPv4
//! raw sockets (`AF_INET`, `SOCK_RAW`, `IPPROTO_ICMP` / `IPPROTO_RAW` / etc.),
//! strictly scoped per network namespace and bounded under `HeapClass::SocketObject`
//! and `HeapClass::SocketPayload`.
//!
//! # Fast-Path Overhead
//! When no packet or raw sockets are open (`ACTIVE_PACKET_SOCKS == 0` /
//! `ACTIVE_RAW_IPV4_SOCKS == 0`), [`tap_packet_frame`] and [`tap_raw_ipv4`]
//! return immediately after a single `Relaxed` atomic load with zero locking or
//! allocation.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use mm::{AdmittedDeque, AdmittedMap, AdmittedVec, HeapClass};
use spin::{Once, RwLock};

use crate::ethernet::{EthAddr, ETH_HEADER_LEN as ETH_HEADER_SIZE};
use crate::ipv4::Ipv4Addr;

/// Linux `AF_PACKET` address family.
pub const AF_PACKET: u16 = 17;
/// Linux `ETH_P_ALL` (capture all protocols, host byte order).
pub const ETH_P_ALL: u16 = 0x0003;
/// Linux `ARPHRD_ETHER` hardware type.
pub const ARPHRD_ETHER: u16 = 1;
/// Linux `ARPHRD_LOOPBACK` hardware type.
pub const ARPHRD_LOOPBACK: u16 = 772;
/// Linux `ARPHRD_NONE` hardware type (Layer-3 TUN).
pub const ARPHRD_NONE: u16 = 0xFFFE;

/// Linux `sll_pkttype` constants.
pub const PACKET_HOST: u8 = 0;
pub const PACKET_BROADCAST: u8 = 1;
pub const PACKET_MULTICAST: u8 = 2;
pub const PACKET_OTHERHOST: u8 = 3;
pub const PACKET_OUTGOING: u8 = 4;

/// Linux `IP_HDRINCL` socket option under `IPPROTO_IP`.
pub const IP_HDRINCL: i32 = 3;
/// Linux `IPPROTO_ICMP` / `IPPROTO_RAW`.
pub const IPPROTO_ICMP: u8 = 1;
pub const IPPROTO_RAW: u8 = 255;

/// Maximum live packet + raw IPv4 sockets globally.
pub const MAX_PACKET_SOCKETS: usize = 64;
/// Maximum live packet + raw IPv4 sockets for any single non-root namespace.
pub const MAX_PACKET_SOCKETS_PER_NS: usize = MAX_PACKET_SOCKETS / 4; // 16
/// Global packet/raw socket slots reserved for the root namespace (`net_ns_id == 0`).
pub const PACKET_SOCK_ROOT_RESERVE: usize = MAX_PACKET_SOCKETS / 4; // 16
/// Maximum queued received frames per packet/raw socket.
pub const MAX_PACKET_RX_FRAMES: usize = 64;
/// Maximum queued received bytes per packet/raw socket (128 KiB).
pub const MAX_PACKET_RX_BYTES: usize = 128 * 1024;
/// Maximum single captured/transmitted frame size.
pub const MAX_PACKET_FRAME_BYTES: usize = 65536;

/// Linux `struct sockaddr_ll` ABI (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SockAddrLl {
    pub sll_family: u16,
    /// Network-byte-order EtherType (`htons(ETH_P_*)`).
    pub sll_protocol: u16,
    pub sll_ifindex: i32,
    pub sll_hatype: u16,
    pub sll_pkttype: u8,
    pub sll_halen: u8,
    pub sll_addr: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<SockAddrLl>() == 20);

/// Socket flavor stored in the packet/raw registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketSockKind {
    /// `AF_PACKET` with `SOCK_RAW` (full L2 Ethernet frame).
    PacketRaw,
    /// `AF_PACKET` with `SOCK_DGRAM` (cooked L3 payload, L2 header stripped).
    PacketDgram,
    /// `AF_INET` with `SOCK_RAW` (IPv4 packets matching `proto`, or `IPPROTO_RAW`).
    InetRaw { proto: u8, hdrincl: bool },
}

/// Errors returned by packet/raw socket operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketSockError {
    NotFound,
    NoDevice,
    InvalidArg,
    WouldBlock,
    TableFull,
    NoMemory,
}

/// Metadata accompanying one captured frame/packet for `recvfrom()`.
#[derive(Debug, Clone, Copy)]
pub struct CapturedMeta {
    pub protocol_be: u16,
    pub ifindex: u32,
    pub hatype: u16,
    pub pkttype: u8,
    pub src_mac: EthAddr,
    pub src_ipv4: Ipv4Addr,
}

struct QueuedPacket {
    meta: CapturedMeta,
    payload: AdmittedVec<u8>,
}

struct PacketSocketEntry {
    id: u64,
    net_ns_id: u64,
    kind: PacketSockKind,
    /// Host-byte-order protocol filter (`ETH_P_ALL` or specific EtherType for `AF_PACKET`).
    eth_protocol: u16,
    /// Bound `ifindex` (`0` = any interface in `net_ns_id`).
    bound_ifindex: u32,
    /// Bound local IPv4 address for `AF_INET` `SOCK_RAW` (`UNSPECIFIED` = any).
    bound_ipv4: Ipv4Addr,
    rx_queue: AdmittedDeque<QueuedPacket>,
    rx_queued_bytes: usize,
    /// Number of popped packets currently in-flight outside `PACKET_SOCK_REGISTRY`
    /// awaiting userspace copy-out commit (protects rollback capacity & bounds).
    in_flight_reads: usize,
    in_flight_bytes: usize,
    bpf_filter: Option<alloc::sync::Arc<dyn crate::socket::SocketBpfFilter>>,
}

struct PacketSockRegistry {
    sockets: AdmittedMap<u64, PacketSocketEntry>,
}

impl PacketSockRegistry {
    const fn new() -> Self {
        Self {
            sockets: AdmittedMap::new(HeapClass::SocketObject),
        }
    }
}

static NEXT_PACKET_SOCK_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_PACKET_SOCKS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_RAW_IPV4_SOCKS: AtomicUsize = AtomicUsize::new(0);
static PACKET_SOCK_REGISTRY: RwLock<PacketSockRegistry> = RwLock::new(PacketSockRegistry::new());

/// Serializes hosted tests that open global `AF_PACKET` sockets or observe
/// `has_active_taps()` so concurrent test threads never perturb each other.
#[cfg(test)]
pub(crate) static PACKET_SOCK_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());
static PACKET_WAKE_HOOK: Once<fn(u64)> = Once::new();

/// Register the kernel wait-key wakeup callback for packet/raw sockets (called at boot).
pub fn register_packet_wake_hook(hook: fn(u64)) {
    PACKET_WAKE_HOOK.call_once(|| hook);
}

#[inline]
fn wake_packet_waiters(sock_id: u64) {
    if let Some(hook) = PACKET_WAKE_HOOK.get() {
        hook(sock_id);
    }
}

fn alloc_packet_sock_id() -> Result<u64, PacketSockError> {
    NEXT_PACKET_SOCK_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| PacketSockError::TableFull)
}

/// Create a new `AF_PACKET` or `AF_INET` `SOCK_RAW` entry pinned to `net_ns_id`.
pub fn create_packet_socket(
    net_ns_id: u64,
    kind: PacketSockKind,
    eth_protocol_host: u16,
) -> Result<u64, PacketSockError> {
    let mut reg = PACKET_SOCK_REGISTRY.write();
    if reg.sockets.len() >= MAX_PACKET_SOCKETS {
        return Err(PacketSockError::TableFull);
    }
    if net_ns_id != 0 {
        let mut ns_count = 0usize;
        let mut non_root_total = 0usize;
        for entry in reg.sockets.values() {
            if entry.net_ns_id != 0 {
                non_root_total += 1;
                if entry.net_ns_id == net_ns_id {
                    ns_count += 1;
                }
            }
        }
        if ns_count >= MAX_PACKET_SOCKETS_PER_NS
            || non_root_total >= MAX_PACKET_SOCKETS.saturating_sub(PACKET_SOCK_ROOT_RESERVE)
        {
            return Err(PacketSockError::TableFull);
        }
    }
    reg.sockets
        .try_reserve(1)
        .map_err(|_| PacketSockError::NoMemory)?;

    let id = alloc_packet_sock_id()?;
    let entry = PacketSocketEntry {
        id,
        net_ns_id,
        kind,
        eth_protocol: eth_protocol_host,
        bound_ifindex: 0,
        bound_ipv4: Ipv4Addr::UNSPECIFIED,
        rx_queue: AdmittedDeque::new(HeapClass::SocketPayload),
        rx_queued_bytes: 0,
        in_flight_reads: 0,
        in_flight_bytes: 0,
        bpf_filter: None,
    };
    reg.sockets
        .try_insert(id, entry)
        .map_err(|_| PacketSockError::NoMemory)?;

    match kind {
        PacketSockKind::PacketRaw | PacketSockKind::PacketDgram => {
            ACTIVE_PACKET_SOCKS.fetch_add(1, Ordering::Release);
        }
        PacketSockKind::InetRaw { .. } => {
            ACTIVE_RAW_IPV4_SOCKS.fetch_add(1, Ordering::Release);
        }
    }
    Ok(id)
}

/// Close and remove a packet/raw socket from the registry.
pub fn close_packet_socket(sock_id: u64) {
    let removed = PACKET_SOCK_REGISTRY.write().sockets.remove(&sock_id);
    if let Some(entry) = removed {
        match entry.kind {
            PacketSockKind::PacketRaw | PacketSockKind::PacketDgram => {
                ACTIVE_PACKET_SOCKS.fetch_sub(1, Ordering::Release);
            }
            PacketSockKind::InetRaw { .. } => {
                ACTIVE_RAW_IPV4_SOCKS.fetch_sub(1, Ordering::Release);
            }
        }
        wake_packet_waiters(sock_id);
    }
}

/// Drain and close all packet/raw sockets owned by a dying namespace `ns_id`.
pub fn packet_sock_drain_ns(ns_id: u64) {
    loop {
        let mut wake_ids = [0u64; 32];
        let mut wake_len = 0usize;
        // Extract attached BPF filters under lock and drop them strictly AFTER releasing
        // `PACKET_SOCK_REGISTRY.write()` so `KernelJitExecRegion::drop` never acquires
        // Level-2 page-table locks / TLB shootdown under Level-8 network locks.
        let mut dropped_filters: [Option<alloc::sync::Arc<dyn crate::socket::SocketBpfFilter>>;
            32] = [const { None }; 32];
        let mut dropped_len = 0usize;
        {
            let mut reg = PACKET_SOCK_REGISTRY.write();
            for (&id, entry) in reg.sockets.iter() {
                if entry.net_ns_id == ns_id {
                    wake_ids[wake_len] = id;
                    wake_len += 1;
                    if wake_len == wake_ids.len() {
                        break;
                    }
                }
            }
            for &id in &wake_ids[..wake_len] {
                if let Some(mut entry) = reg.sockets.remove(&id) {
                    if let Some(filter) = entry.bpf_filter.take() {
                        if dropped_len < dropped_filters.len() {
                            dropped_filters[dropped_len] = Some(filter);
                            dropped_len += 1;
                        }
                    }
                    match entry.kind {
                        PacketSockKind::PacketRaw | PacketSockKind::PacketDgram => {
                            ACTIVE_PACKET_SOCKS.fetch_sub(1, Ordering::Release);
                        }
                        PacketSockKind::InetRaw { .. } => {
                            ACTIVE_RAW_IPV4_SOCKS.fetch_sub(1, Ordering::Release);
                        }
                    }
                }
            }
        }
        drop(dropped_filters);
        if wake_len == 0 {
            break;
        }
        for &id in &wake_ids[..wake_len] {
            wake_packet_waiters(id);
        }
    }
}

/// Sentinel `bound_ifindex` value assigned when a bound interface is deleted or
/// moved out of the socket's network namespace. Never matches any live
/// interface (unlike `0`, which matches any interface), ensuring a recycled
/// `ifindex` cannot silently inherit an old `AF_PACKET` socket binding.
pub const DEAD_IFINDEX: u32 = u32::MAX;

/// Bind an `AF_PACKET` socket to `(ifindex, protocol_host)` (0 keeps/matches any).
///
/// When binding to a virtual `ifindex`, serializes validation and publication
/// under `VIRTUAL_IFACE_ADMIN_LOCK` so a concurrent delete/move cannot race
/// between interface lookup and binding commit.
pub fn bind_packet_ll(
    sock_id: u64,
    ifindex: u32,
    protocol_host: u16,
) -> Result<(), PacketSockError> {
    if ifindex == DEAD_IFINDEX {
        return Err(PacketSockError::InvalidArg);
    }
    let commit = || {
        let mut reg = PACKET_SOCK_REGISTRY.write();
        let entry = reg
            .sockets
            .get_mut(&sock_id)
            .ok_or(PacketSockError::NotFound)?;
        if !matches!(
            entry.kind,
            PacketSockKind::PacketRaw | PacketSockKind::PacketDgram
        ) {
            return Err(PacketSockError::InvalidArg);
        }
        entry.bound_ifindex = ifindex;
        if protocol_host != 0 {
            entry.eth_protocol = protocol_host;
        }
        Ok(())
    };
    if ifindex != 0 && crate::is_virtual_ifindex(ifindex) {
        let _admin = crate::VIRTUAL_IFACE_ADMIN_LOCK.lock();
        let ns_id = {
            let reg = PACKET_SOCK_REGISTRY.read();
            let entry = reg.sockets.get(&sock_id).ok_or(PacketSockError::NotFound)?;
            if !matches!(
                entry.kind,
                PacketSockKind::PacketRaw | PacketSockKind::PacketDgram
            ) {
                return Err(PacketSockError::InvalidArg);
            }
            entry.net_ns_id
        };
        if !crate::virtual_ifindex_exists_in_ns(ns_id, ifindex) {
            return Err(PacketSockError::NoDevice);
        }
        commit()
    } else {
        commit()
    }
}

/// Invalidate any `AF_PACKET` socket bound to `(net_ns_id, ifindex)` when that
/// interface is deleted or leaves `net_ns_id`.
pub fn purge_ifindex(net_ns_id: u64, ifindex: u32) {
    if ifindex == 0 || ifindex == DEAD_IFINDEX {
        return;
    }
    let mut reg = PACKET_SOCK_REGISTRY.write();
    for entry in reg.sockets.values_mut() {
        if entry.net_ns_id == net_ns_id && entry.bound_ifindex == ifindex {
            entry.bound_ifindex = DEAD_IFINDEX;
        }
    }
}

/// Bind an `AF_INET` `SOCK_RAW` socket to a local IPv4 address.
pub fn bind_raw_ipv4(sock_id: u64, addr: Ipv4Addr) -> Result<(), PacketSockError> {
    let mut reg = PACKET_SOCK_REGISTRY.write();
    let entry = reg
        .sockets
        .get_mut(&sock_id)
        .ok_or(PacketSockError::NotFound)?;
    if !matches!(entry.kind, PacketSockKind::InetRaw { .. }) {
        return Err(PacketSockError::InvalidArg);
    }
    entry.bound_ipv4 = addr;
    Ok(())
}

/// Toggle `IP_HDRINCL` on an `AF_INET` `SOCK_RAW` socket.
pub fn set_raw_hdrincl(sock_id: u64, enable: bool) -> Result<(), PacketSockError> {
    let mut reg = PACKET_SOCK_REGISTRY.write();
    let entry = reg
        .sockets
        .get_mut(&sock_id)
        .ok_or(PacketSockError::NotFound)?;
    match &mut entry.kind {
        PacketSockKind::InetRaw { proto, hdrincl } => {
            // Linux enforces `IP_HDRINCL == 1` for `IPPROTO_RAW`.
            if *proto == IPPROTO_RAW && !enable {
                return Err(PacketSockError::InvalidArg);
            }
            *hdrincl = enable;
            Ok(())
        }
        _ => Err(PacketSockError::InvalidArg),
    }
}

/// Snapshot socket configuration `(net_ns_id, kind, eth_protocol, bound_ifindex, bound_ipv4)`.
pub fn get_packet_socket_info(sock_id: u64) -> Option<(u64, PacketSockKind, u16, u32, Ipv4Addr)> {
    let reg = PACKET_SOCK_REGISTRY.read();
    let e = reg.sockets.get(&sock_id)?;
    Some((
        e.net_ns_id,
        e.kind,
        e.eth_protocol,
        e.bound_ifindex,
        e.bound_ipv4,
    ))
}

/// Returns `true` iff the packet/raw socket has at least one queued frame/packet.
pub fn packet_socket_has_rx(sock_id: u64) -> bool {
    PACKET_SOCK_REGISTRY
        .read()
        .sockets
        .get(&sock_id)
        .is_some_and(|e| !e.rx_queue.is_empty())
}

/// Returns the first queued packet's payload length for an `AF_INET` `SOCK_RAW`
/// (`PacketSockKind::InetRaw`) socket (`Ok(Some(0))` if empty), `Ok(None)` for
/// `AF_PACKET` sockets, or `Err(())` if `sock_id` is not registered.
pub fn inet_raw_fionread_bytes(sock_id: u64) -> Result<Option<usize>, ()> {
    let reg = PACKET_SOCK_REGISTRY.read();
    let entry = reg.sockets.get(&sock_id).ok_or(())?;
    match entry.kind {
        PacketSockKind::InetRaw { .. } => Ok(Some(
            entry.rx_queue.front().map_or(0, |pkt| pkt.payload.len()),
        )),
        PacketSockKind::PacketRaw | PacketSockKind::PacketDgram => Ok(None),
    }
}

/// Dequeue (or peek) the next captured frame/packet into `dst`.
/// Returns `(copied_bytes, original_len, meta)`.
pub fn recv_packet_socket(
    sock_id: u64,
    dst: &mut [u8],
    peek: bool,
) -> Result<(usize, usize, CapturedMeta), PacketSockError> {
    recv_packet_socket_with_commit(sock_id, dst, peek, |slice, orig, meta| {
        Ok::<_, ()>((slice.len(), orig, meta))
    })
    .map_err(|r| match r {
        Ok(e) => e,
        Err(()) => PacketSockError::InvalidArg,
    })
}

/// Transactional dequeue/peek: copies the front frame/packet into `dst`, drops
/// `PACKET_SOCK_REGISTRY` before running `commit(&dst[..copy_len], orig_len, meta)`,
/// and restores the packet to the front of the RX queue (waking waiters) if
/// `commit` fails (e.g., `EFAULT` during `copy_to_user` or `splice` backpressure).
pub fn recv_packet_socket_with_commit<T, E, F>(
    sock_id: u64,
    dst: &mut [u8],
    peek: bool,
    commit: F,
) -> Result<T, Result<PacketSockError, E>>
where
    F: FnOnce(&[u8], usize, CapturedMeta) -> Result<T, E>,
{
    if peek {
        let (copy_len, orig_len, meta) = {
            let reg = PACKET_SOCK_REGISTRY.read();
            let entry = reg
                .sockets
                .get(&sock_id)
                .ok_or(Ok(PacketSockError::NotFound))?;
            let front = entry
                .rx_queue
                .front()
                .ok_or(Ok(PacketSockError::WouldBlock))?;
            let orig_len = front.payload.len();
            let copy_len = orig_len.min(dst.len());
            dst[..copy_len].copy_from_slice(&front.payload.as_slice()[..copy_len]);
            (copy_len, orig_len, front.meta)
        };
        return commit(&dst[..copy_len], orig_len, meta).map_err(Err);
    }

    let (pkt, orig_len) = {
        let mut reg = PACKET_SOCK_REGISTRY.write();
        let entry = reg
            .sockets
            .get_mut(&sock_id)
            .ok_or(Ok(PacketSockError::NotFound))?;
        let pkt = entry
            .rx_queue
            .pop_front_retaining_capacity()
            .ok_or(Ok(PacketSockError::WouldBlock))?;
        let orig_len = pkt.payload.len();
        entry.rx_queued_bytes = entry.rx_queued_bytes.saturating_sub(orig_len);
        entry.in_flight_reads = entry.in_flight_reads.saturating_add(1);
        entry.in_flight_bytes = entry.in_flight_bytes.saturating_add(orig_len);
        (pkt, orig_len)
    };

    // Copy payload outside the global registry write lock.
    let copy_len = orig_len.min(dst.len());
    dst[..copy_len].copy_from_slice(&pkt.payload.as_slice()[..copy_len]);
    let meta = pkt.meta;

    match commit(&dst[..copy_len], orig_len, meta) {
        Ok(val) => {
            let mut reg = PACKET_SOCK_REGISTRY.write();
            if let Some(entry) = reg.sockets.get_mut(&sock_id) {
                entry.in_flight_reads = entry.in_flight_reads.saturating_sub(1);
                entry.in_flight_bytes = entry.in_flight_bytes.saturating_sub(orig_len);
                if entry.rx_queue.is_empty() && entry.in_flight_reads == 0 {
                    entry.rx_queue.reclaim_empty_capacity();
                }
            }
            Ok(val)
        }
        Err(err) => {
            let restored = {
                let mut reg = PACKET_SOCK_REGISTRY.write();
                if let Some(entry) = reg.sockets.get_mut(&sock_id) {
                    entry.in_flight_reads = entry.in_flight_reads.saturating_sub(1);
                    entry.in_flight_bytes = entry.in_flight_bytes.saturating_sub(orig_len);
                    let ok = entry
                        .rx_queue
                        .push_front_reserved(pkt)
                        .or_else(|p| entry.rx_queue.try_push_front(p).map_err(|(_, p)| p))
                        .is_ok();
                    if ok {
                        entry.rx_queued_bytes = entry.rx_queued_bytes.saturating_add(orig_len);
                    }
                    ok
                } else {
                    false
                }
            };
            if restored {
                wake_packet_waiters(sock_id);
            }
            Err(Err(err))
        }
    }
}

/// Returns `true` iff any `AF_PACKET` or `AF_INET` `SOCK_RAW` socket is currently open.
#[inline]
pub fn has_active_capture_sockets() -> bool {
    ACTIVE_PACKET_SOCKS.load(Ordering::Acquire) != 0
        || ACTIVE_RAW_IPV4_SOCKS.load(Ordering::Acquire) != 0
}

/// Returns `true` iff any `AF_PACKET` socket is currently open.
#[inline]
pub fn has_active_packet_sockets() -> bool {
    ACTIVE_PACKET_SOCKS.load(Ordering::Acquire) != 0
}

/// Returns `true` iff any `AF_INET` `SOCK_RAW` socket is currently open.
#[inline]
pub fn has_active_raw_ipv4_sockets() -> bool {
    ACTIVE_RAW_IPV4_SOCKS.load(Ordering::Acquire) != 0
}

/// Attach or detach a `SO_ATTACH_BPF` / `SO_ATTACH_FILTER` / `SO_DETACH_BPF`
/// packet filter on an `AF_PACKET` or `AF_INET` `SOCK_RAW` socket.
pub fn set_packet_socket_bpf_filter(
    sock_id: u64,
    filter: Option<alloc::sync::Arc<dyn crate::socket::SocketBpfFilter>>,
) -> Result<(), PacketSockError> {
    // Drop any displaced BPF filter strictly outside `PACKET_SOCK_REGISTRY.write()`
    // so `KernelJitExecRegion::drop` never runs PT lock / TLB shootdown under L8 locks.
    let old = {
        let mut reg = PACKET_SOCK_REGISTRY.write();
        let entry = reg
            .sockets
            .get_mut(&sock_id)
            .ok_or(PacketSockError::NotFound)?;
        if filter.is_none() && entry.bpf_filter.is_none() {
            return Err(PacketSockError::NotFound);
        }
        core::mem::replace(&mut entry.bpf_filter, filter)
    };
    drop(old);
    Ok(())
}

/// True when at least one `AF_PACKET` socket is active and outgoing frames
/// must present finalized wire checksums before tapping.
#[inline]
pub fn has_active_taps() -> bool {
    ACTIVE_PACKET_SOCKS.load(Ordering::Acquire) != 0
}

/// Tap an L2 Ethernet frame for matching `AF_PACKET` sockets in `net_ns_id`.
///
/// Zero-cost when no `AF_PACKET` sockets exist; slow path is `#[inline(never)]`
/// so callers on the 16 KiB guarded kernel stack never pay for its wake array.
#[inline]
pub fn tap_packet_frame(net_ns_id: u64, ifindex: u32, hatype: u16, pkttype: u8, frame: &[u8]) {
    if ACTIVE_PACKET_SOCKS.load(Ordering::Acquire) == 0 {
        return;
    }
    tap_packet_frame_slow(net_ns_id, ifindex, hatype, pkttype, frame);
}

#[inline(never)]
fn tap_packet_frame_slow(net_ns_id: u64, ifindex: u32, hatype: u16, pkttype: u8, frame: &[u8]) {
    if frame.len() < ETH_HEADER_SIZE || frame.len() > MAX_PACKET_FRAME_BYTES {
        return;
    }

    let src_mac = EthAddr([frame[6], frame[7], frame[8], frame[9], frame[10], frame[11]]);
    let ethertype_host = u16::from_be_bytes([frame[12], frame[13]]);
    let protocol_be = u16::from_ne_bytes([frame[12], frame[13]]);

    // Phase 1: Snapshot candidate sockets + BPF filters under read lock, then release
    // `PACKET_SOCK_REGISTRY` BEFORE executing eBPF programs or allocating payloads.
    let mut candidates: AdmittedVec<(
        u64,
        bool,
        Option<alloc::sync::Arc<dyn crate::socket::SocketBpfFilter>>,
    )> = AdmittedVec::new(HeapClass::SocketObject);
    {
        let reg = PACKET_SOCK_REGISTRY.read();
        for (&id, entry) in reg.sockets.iter() {
            if entry.net_ns_id != net_ns_id {
                continue;
            }
            let is_raw = match entry.kind {
                PacketSockKind::PacketRaw => true,
                PacketSockKind::PacketDgram => false,
                PacketSockKind::InetRaw { .. } => continue,
            };
            if entry.bound_ifindex != 0 && entry.bound_ifindex != ifindex {
                continue;
            }
            if entry.eth_protocol == 0
                || (entry.eth_protocol != ETH_P_ALL && entry.eth_protocol != ethertype_host)
            {
                continue;
            }
            if candidates
                .try_push((id, is_raw, entry.bpf_filter.clone()))
                .is_err()
            {
                break;
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    // Phase 2: Evaluate filters and stage payloads strictly outside `PACKET_SOCK_REGISTRY`.
    let bpf_meta = crate::socket::BpfPktMeta {
        pkt_type: pkttype as u32,
        protocol: ethertype_host as u32,
        ifindex,
    };
    let mut staged: AdmittedVec<(u64, QueuedPacket)> = AdmittedVec::new(HeapClass::SocketObject);
    for (id, is_raw, filter_opt) in candidates.as_slice() {
        let mut slice = if *is_raw {
            frame
        } else {
            &frame[ETH_HEADER_SIZE..]
        };
        if let Some(ref filter) = filter_opt {
            let keep = filter.filter_packet(slice, &bpf_meta);
            if keep == 0 {
                continue;
            }
            slice = &slice[..keep.min(slice.len())];
        }
        let mut payload = AdmittedVec::new(HeapClass::SocketPayload);
        if payload.try_reserve_exact(slice.len()).is_err()
            || payload.try_extend_from_slice(slice).is_err()
        {
            continue;
        }
        let meta = CapturedMeta {
            protocol_be,
            ifindex,
            hatype,
            pkttype,
            src_mac,
            src_ipv4: Ipv4Addr::UNSPECIFIED,
        };
        let _ = staged.try_push((*id, QueuedPacket { meta, payload }));
    }
    drop(candidates);
    if staged.is_empty() {
        return;
    }

    // Phase 3: Enqueue surviving staged packets under write lock.
    let mut wake_ids = [0u64; MAX_PACKET_SOCKETS];
    let mut wake_len = 0usize;
    {
        let mut reg = PACKET_SOCK_REGISTRY.write();
        while let Some((id, pkt)) = staged.pop() {
            let Some(entry) = reg.sockets.get_mut(&id) else {
                continue;
            };
            let pkt_len = pkt.payload.len();
            if entry.rx_queue.len().saturating_add(entry.in_flight_reads) >= MAX_PACKET_RX_FRAMES
                || entry
                    .rx_queued_bytes
                    .saturating_add(entry.in_flight_bytes)
                    .saturating_add(pkt_len)
                    > MAX_PACKET_RX_BYTES
            {
                continue;
            }
            if entry.rx_queue.try_push_back(pkt).is_ok() {
                entry.rx_queued_bytes = entry.rx_queued_bytes.saturating_add(pkt_len);
                if wake_len < wake_ids.len() {
                    wake_ids[wake_len] = id;
                    wake_len += 1;
                }
            }
        }
    }

    for &id in &wake_ids[..wake_len] {
        wake_packet_waiters(id);
    }
}

/// Tap an L3 IPv4 packet (e.g. from TUN or loopback/veth) for `AF_PACKET`
/// sockets by synthesizing a minimal L2 header when needed.
#[inline]
pub fn tap_packet_ipv4(
    net_ns_id: u64,
    ifindex: u32,
    hatype: u16,
    pkttype: u8,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    ip_pkt: &[u8],
) {
    if ACTIVE_PACKET_SOCKS.load(Ordering::Acquire) == 0 {
        return;
    }
    tap_packet_ipv4_slow(
        net_ns_id, ifindex, hatype, pkttype, src_mac, dst_mac, ip_pkt,
    );
}

#[inline(never)]
fn tap_packet_ipv4_slow(
    net_ns_id: u64,
    ifindex: u32,
    hatype: u16,
    pkttype: u8,
    src_mac: EthAddr,
    dst_mac: EthAddr,
    ip_pkt: &[u8],
) {
    if ip_pkt.len() < 20 || ip_pkt.len() + ETH_HEADER_SIZE > MAX_PACKET_FRAME_BYTES {
        return;
    }

    let ethertype_host = crate::ethernet::ETHERTYPE_IPV4;
    let protocol_be = ethertype_host.to_be();

    let mut candidates: AdmittedVec<(
        u64,
        bool,
        Option<alloc::sync::Arc<dyn crate::socket::SocketBpfFilter>>,
    )> = AdmittedVec::new(HeapClass::SocketObject);
    {
        let reg = PACKET_SOCK_REGISTRY.read();
        for (&id, entry) in reg.sockets.iter() {
            if entry.net_ns_id != net_ns_id {
                continue;
            }
            let include_l2 = match entry.kind {
                PacketSockKind::PacketRaw => hatype != ARPHRD_NONE,
                PacketSockKind::PacketDgram => false,
                PacketSockKind::InetRaw { .. } => continue,
            };
            if entry.bound_ifindex != 0 && entry.bound_ifindex != ifindex {
                continue;
            }
            if entry.eth_protocol == 0
                || (entry.eth_protocol != ETH_P_ALL && entry.eth_protocol != ethertype_host)
            {
                continue;
            }
            if candidates
                .try_push((id, include_l2, entry.bpf_filter.clone()))
                .is_err()
            {
                break;
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    let bpf_meta = crate::socket::BpfPktMeta {
        pkt_type: pkttype as u32,
        protocol: ethertype_host as u32,
        ifindex,
    };
    let mut l2_hdr = [0u8; ETH_HEADER_SIZE];
    l2_hdr[0..6].copy_from_slice(&dst_mac.0);
    l2_hdr[6..12].copy_from_slice(&src_mac.0);
    l2_hdr[12..14].copy_from_slice(&ethertype_host.to_be_bytes());

    let mut staged: AdmittedVec<(u64, QueuedPacket)> = AdmittedVec::new(HeapClass::SocketObject);
    for (id, include_l2, filter_opt) in candidates.as_slice() {
        let full_len = ip_pkt.len() + if *include_l2 { ETH_HEADER_SIZE } else { 0 };
        let mut payload = AdmittedVec::new(HeapClass::SocketPayload);
        if payload.try_reserve_exact(full_len).is_err() {
            continue;
        }
        if *include_l2 && payload.try_extend_from_slice(&l2_hdr).is_err() {
            continue;
        }
        if payload.try_extend_from_slice(ip_pkt).is_err() {
            continue;
        }
        // Evaluate BPF filter on the exact wire view (`L2+IP` for SOCK_RAW, `IP` for SOCK_DGRAM)
        // completely outside `PACKET_SOCK_REGISTRY`.
        if let Some(ref filter) = filter_opt {
            let keep = filter.filter_packet(payload.as_slice(), &bpf_meta);
            if keep == 0 {
                continue;
            }
            let keep_len = keep.min(payload.len());
            while payload.len() > keep_len {
                let _ = payload.pop();
            }
        }
        let meta = CapturedMeta {
            protocol_be,
            ifindex,
            hatype,
            pkttype,
            src_mac,
            src_ipv4: Ipv4Addr::UNSPECIFIED,
        };
        let _ = staged.try_push((*id, QueuedPacket { meta, payload }));
    }
    drop(candidates);
    if staged.is_empty() {
        return;
    }

    let mut wake_ids = [0u64; MAX_PACKET_SOCKETS];
    let mut wake_len = 0usize;
    {
        let mut reg = PACKET_SOCK_REGISTRY.write();
        while let Some((id, pkt)) = staged.pop() {
            let Some(entry) = reg.sockets.get_mut(&id) else {
                continue;
            };
            let pkt_len = pkt.payload.len();
            if entry.rx_queue.len().saturating_add(entry.in_flight_reads) >= MAX_PACKET_RX_FRAMES
                || entry
                    .rx_queued_bytes
                    .saturating_add(entry.in_flight_bytes)
                    .saturating_add(pkt_len)
                    > MAX_PACKET_RX_BYTES
            {
                continue;
            }
            if entry.rx_queue.try_push_back(pkt).is_ok() {
                entry.rx_queued_bytes = entry.rx_queued_bytes.saturating_add(pkt_len);
                if wake_len < wake_ids.len() {
                    wake_ids[wake_len] = id;
                    wake_len += 1;
                }
            }
        }
    }

    for &id in &wake_ids[..wake_len] {
        wake_packet_waiters(id);
    }
}

/// Tap an incoming IPv4 packet for matching `AF_INET` `SOCK_RAW` sockets in `net_ns_id`.
///
/// Delivers the complete IPv4 packet (header + payload), matching Linux `raw(7)`.
#[inline]
pub fn tap_raw_ipv4(net_ns_id: u64, ip_pkt: &[u8]) {
    if ACTIVE_RAW_IPV4_SOCKS.load(Ordering::Acquire) == 0 {
        return;
    }
    tap_raw_ipv4_slow(net_ns_id, ip_pkt);
}

#[inline(never)]
fn tap_raw_ipv4_slow(net_ns_id: u64, ip_pkt: &[u8]) {
    if ip_pkt.len() < 20 || ip_pkt.len() > MAX_PACKET_FRAME_BYTES {
        return;
    }
    let ip_proto = ip_pkt[9];
    let src_ipv4 = Ipv4Addr([ip_pkt[12], ip_pkt[13], ip_pkt[14], ip_pkt[15]]);
    let dst_ipv4 = Ipv4Addr([ip_pkt[16], ip_pkt[17], ip_pkt[18], ip_pkt[19]]);

    let mut candidates: AdmittedVec<(
        u64,
        Option<alloc::sync::Arc<dyn crate::socket::SocketBpfFilter>>,
    )> = AdmittedVec::new(HeapClass::SocketObject);
    {
        let reg = PACKET_SOCK_REGISTRY.read();
        for (&id, entry) in reg.sockets.iter() {
            if entry.net_ns_id != net_ns_id {
                continue;
            }
            let PacketSockKind::InetRaw { proto, .. } = entry.kind else {
                continue;
            };
            // Linux: `IPPROTO_RAW` sockets are send-only (never receive packets).
            if proto == IPPROTO_RAW || proto != ip_proto {
                continue;
            }
            if !entry.bound_ipv4.is_unspecified() && entry.bound_ipv4 != dst_ipv4 {
                continue;
            }
            if candidates.try_push((id, entry.bpf_filter.clone())).is_err() {
                break;
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    let bpf_meta = crate::socket::BpfPktMeta {
        pkt_type: PACKET_HOST as u32,
        protocol: ip_proto as u32,
        ifindex: 0,
    };
    let mut staged: AdmittedVec<(u64, QueuedPacket)> = AdmittedVec::new(HeapClass::SocketObject);
    for (id, filter_opt) in candidates.as_slice() {
        let mut raw_slice = ip_pkt;
        if let Some(ref filter) = filter_opt {
            let keep = filter.filter_packet(raw_slice, &bpf_meta);
            if keep == 0 {
                continue;
            }
            raw_slice = &raw_slice[..keep.min(raw_slice.len())];
        }
        let mut payload = AdmittedVec::new(HeapClass::SocketPayload);
        if payload.try_reserve_exact(raw_slice.len()).is_err()
            || payload.try_extend_from_slice(raw_slice).is_err()
        {
            continue;
        }
        let meta = CapturedMeta {
            protocol_be: (ip_proto as u16).to_be(),
            ifindex: 0,
            hatype: 0,
            pkttype: PACKET_HOST,
            src_mac: EthAddr::ZERO,
            src_ipv4,
        };
        let _ = staged.try_push((*id, QueuedPacket { meta, payload }));
    }
    drop(candidates);
    if staged.is_empty() {
        return;
    }

    let mut wake_ids = [0u64; MAX_PACKET_SOCKETS];
    let mut wake_len = 0usize;
    {
        let mut reg = PACKET_SOCK_REGISTRY.write();
        while let Some((id, pkt)) = staged.pop() {
            let Some(entry) = reg.sockets.get_mut(&id) else {
                continue;
            };
            let pkt_len = pkt.payload.len();
            if entry.rx_queue.len().saturating_add(entry.in_flight_reads) >= MAX_PACKET_RX_FRAMES
                || entry
                    .rx_queued_bytes
                    .saturating_add(entry.in_flight_bytes)
                    .saturating_add(pkt_len)
                    > MAX_PACKET_RX_BYTES
            {
                continue;
            }
            if entry.rx_queue.try_push_back(pkt).is_ok() {
                entry.rx_queued_bytes = entry.rx_queued_bytes.saturating_add(pkt_len);
                if wake_len < wake_ids.len() {
                    wake_ids[wake_len] = id;
                    wake_len += 1;
                }
            }
        }
    }

    for &id in &wake_ids[..wake_len] {
        wake_packet_waiters(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_and_raw_ipv4_capture_respects_ns_and_filters() {
        let _tap_serial = PACKET_SOCK_TEST_LOCK.lock();
        let ns_a = 8401;
        let ns_b = 8402;
        let raw_pkt_id = create_packet_socket(ns_a, PacketSockKind::PacketRaw, ETH_P_ALL)
            .expect("create AF_PACKET RAW");
        let dgram_pkt_id = create_packet_socket(
            ns_a,
            PacketSockKind::PacketDgram,
            crate::ethernet::ETHERTYPE_IPV4,
        )
        .expect("create AF_PACKET DGRAM");
        let other_ns_id = create_packet_socket(ns_b, PacketSockKind::PacketRaw, ETH_P_ALL)
            .expect("create AF_PACKET in ns_b");
        let icmp_raw_id = create_packet_socket(
            ns_a,
            PacketSockKind::InetRaw {
                proto: IPPROTO_ICMP,
                hdrincl: false,
            },
            0,
        )
        .expect("create AF_INET SOCK_RAW ICMP");

        // Build a synthetic Ethernet + IPv4/ICMP frame in ns_a.
        let mut frame = [0u8; 34];
        frame[0..6].copy_from_slice(&[0x02, 0x00, 0x5e, 0, 0, 1]);
        frame[6..12].copy_from_slice(&[0x02, 0x00, 0x5e, 0, 0, 2]);
        frame[12..14].copy_from_slice(&crate::ethernet::ETHERTYPE_IPV4.to_be_bytes());
        frame[14] = 0x45;
        frame[17] = 20;
        frame[22] = 64;
        frame[23] = IPPROTO_ICMP;
        frame[26..30].copy_from_slice(&[10, 0, 0, 2]);
        frame[30..34].copy_from_slice(&[10, 0, 0, 1]);

        tap_packet_frame(ns_a, 3, ARPHRD_ETHER, PACKET_HOST, &frame);
        tap_raw_ipv4(ns_a, &frame[14..]);

        let mut buf = [0u8; 64];
        let (n1, orig1, meta1) = recv_packet_socket(raw_pkt_id, &mut buf, false).expect("raw recv");
        assert_eq!(n1, 34);
        assert_eq!(orig1, 34);
        assert_eq!(meta1.ifindex, 3);
        assert_eq!(&buf[..n1], &frame);

        let (n2, _, _) = recv_packet_socket(dgram_pkt_id, &mut buf, false).expect("dgram recv");
        assert_eq!(n2, 20);
        assert_eq!(&buf[..n2], &frame[14..]);

        // Cross-namespace isolation: ns_b must NOT receive ns_a's frame.
        assert!(!packet_socket_has_rx(other_ns_id));

        // AF_INET SOCK_RAW ICMP receives full IPv4 packet.
        let (n3, _, meta3) = recv_packet_socket(icmp_raw_id, &mut buf, false).expect("icmp recv");
        assert_eq!(n3, 20);
        assert_eq!(meta3.src_ipv4, Ipv4Addr([10, 0, 0, 2]));

        close_packet_socket(raw_pkt_id);
        close_packet_socket(dgram_pkt_id);
        close_packet_socket(other_ns_id);
        close_packet_socket(icmp_raw_id);
    }

    #[test]
    fn inet_raw_fionread_reports_next_packet_and_ignores_af_packet() {
        let _tap_serial = PACKET_SOCK_TEST_LOCK.lock();
        let ns = 0x51a0u64;
        let raw_pkt_id = create_packet_socket(ns, PacketSockKind::PacketRaw, ETH_P_ALL)
            .expect("create AF_PACKET RAW");
        let icmp_raw_id = create_packet_socket(
            ns,
            PacketSockKind::InetRaw {
                proto: IPPROTO_ICMP,
                hdrincl: false,
            },
            0,
        )
        .expect("create AF_INET SOCK_RAW ICMP");

        assert_eq!(inet_raw_fionread_bytes(raw_pkt_id), Ok(None));
        assert_eq!(inet_raw_fionread_bytes(icmp_raw_id), Ok(Some(0)));

        let mut pkt1 = [0u8; 28];
        pkt1[0] = 0x45;
        pkt1[3] = 28;
        pkt1[8] = 64;
        pkt1[9] = IPPROTO_ICMP;
        pkt1[12..16].copy_from_slice(&[10, 0, 0, 2]);
        pkt1[16..20].copy_from_slice(&[10, 0, 0, 1]);

        let mut pkt2 = [0u8; 40];
        pkt2[0] = 0x45;
        pkt2[3] = 40;
        pkt2[8] = 64;
        pkt2[9] = IPPROTO_ICMP;
        pkt2[12..16].copy_from_slice(&[10, 0, 0, 2]);
        pkt2[16..20].copy_from_slice(&[10, 0, 0, 1]);

        tap_raw_ipv4(ns, &pkt1);
        tap_raw_ipv4(ns, &pkt2);
        assert_eq!(inet_raw_fionread_bytes(icmp_raw_id), Ok(Some(28)));

        let mut buf = [0u8; 64];
        let (n1, _, _) = recv_packet_socket(icmp_raw_id, &mut buf, false).expect("recv pkt1");
        assert_eq!(n1, 28);
        assert_eq!(inet_raw_fionread_bytes(icmp_raw_id), Ok(Some(40)));

        let (n2, _, _) = recv_packet_socket(icmp_raw_id, &mut buf, false).expect("recv pkt2");
        assert_eq!(n2, 40);
        assert_eq!(inet_raw_fionread_bytes(icmp_raw_id), Ok(Some(0)));

        close_packet_socket(raw_pkt_id);
        close_packet_socket(icmp_raw_id);
        assert_eq!(inet_raw_fionread_bytes(icmp_raw_id), Err(()));
    }
}
