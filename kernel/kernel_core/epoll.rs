//! Linux-compatible `epoll(7)` core engine backed by unified `WaitKey`.
//!
//! # Architecture & Safety Invariants
//!
//! - **Zero boot-time heap**: `EPOLL_TABLE` is `const`-initialized with
//!   `mm::AdmittedMap::new(HeapClass::SocketObject)`.
//! - **Zero `Arc` cycles**: nested epoll instances reference each other solely
//!   by plain `u64` IDs (`EpollTarget::Epoll { epoll_id }`), and `EPOLL_CTL_ADD`
//!   serializes cycle + max-depth (`EPOLL_MAX_DEPTH = 5`) verification with
//!   watch insertion under `EPOLL_GRAPH_LOCK` (returning `ELOOP` on cycle or
//!   excessive nesting).
//! - **Strict lock hierarchy**:
//!   `EPOLL_GRAPH_LOCK` -> `EPOLL_TABLE` -> single `EpollInstance::inner` ->
//!   `WAIT_KEY_HUB`.
//!   NEVER hold `EpollInstance::inner` while probing a watched target (`Pipe`,
//!   `SocketState`, `UnixSocketState`, or nested `EpollInstance`) or while
//!   dropping any `EpollTarget` (`OwnedPollProbe`).
//! - **Lost-wakeup-free `EPOLLET`**: each probe samples the watch's exact
//!   monotonic generation (`OwnedPollProbe::poll_status_read_with_epoch()` for
//!   perf events, `EpollInstance::watch_epoch` for nested epoll instances, or
//!   `wait_key::current_epoch(watch.wait_key)` for other targets) strictly
//!   *before* (or atomically with) probing the target; delivery records that
//!   epoch (never regressing monotonic generations across concurrent scans).
//!   Any concurrent event that lands during or after the probe advances the
//!   generation above the recorded value, guaranteeing the next `epoll_wait`
//!   observes it.
//! - **Zero overhead when unused**: `ACTIVE_EPOLL_INSTANCES` allows `close(fd)`
//!   to skip epoll watch detachment with a single `Acquire` load when no epoll
//!   instances exist.

mod watch_set;

use self::watch_set::{WatchId, WatchKey, WatchSet};
use crate::resource_owner::{current_effective_host_principal, resolve_process_host_euid};
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use mm::resource_ledger::{
    LedgerError, LedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger,
    ResourcePrincipal, UNMAPPED_HOST_UID,
};
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedMap, AdmittedVec, HeapCharge, HeapClass};
use spin::{Mutex, RwLock};

use crate::poll::{
    status_to_bits, OwnedPollProbe, PollStatus, POLLERR, POLLHUP, POLLIN, POLLOUT, POLLPRI,
    POLLRDHUP, POLLRDNORM, POLLWRNORM,
};
use crate::process::ProcessId;
use crate::syscall::SyscallError;
use crate::wait_key::{self, WaitKey};

// ============================================================================
// Constants & Linux x86_64 ABI Flags
// ============================================================================

/// Maximum simultaneously live `epoll` instances globally.
pub const EPOLL_MAX_INSTANCES: usize = 4096;
/// Maximum simultaneously live `epoll` instances per unprivileged host UID (1/4 share).
pub const EPOLL_MAX_INSTANCES_PER_UID: usize = EPOLL_MAX_INSTANCES / 4;
/// Global slots reserved for host root (UID 0) so colluding unprivileged UIDs cannot starve root.
pub const EPOLL_ROOT_RESERVE_INSTANCES: usize = 256;
/// Baseline maximum watched FDs per `epoll` instance on 1x (2 MiB) static heaps.
pub const EPOLL_MAX_WATCHES: usize = 256;
/// Scaled per-instance watch ceiling aligned with Linux `fs.epoll.max_user_watches`.
pub const EPOLL_MAX_WATCHES_CEILING: usize = 65_536;

/// Runtime RAM-scaled per-instance watch cap (`256` at 1x, scaling up to
/// `65,536` on multi-GiB guests).
#[inline]
pub fn runtime_epoll_max_watches() -> usize {
    let scale = mm::heap_admission::admission_scale();
    if scale <= 1 {
        EPOLL_MAX_WATCHES
    } else {
        EPOLL_MAX_WATCHES
            .saturating_mul(scale)
            .saturating_mul(8)
            .min(EPOLL_MAX_WATCHES_CEILING)
    }
}
/// Maximum nested `epoll` depth (matches Linux `EP_MAX_NESTS`).
pub const EPOLL_MAX_DEPTH: usize = 5;
/// Maximum events returned by a single `epoll_wait` / `epoll_pwait` call.
pub const EPOLL_MAX_RETURN_EVENTS: usize = 256;

/// `epoll_create1(2)` flag.
pub const EPOLL_CLOEXEC: u32 = 0o200_0000;

/// `epoll_ctl(2)` opcodes.
pub const EPOLL_CTL_ADD: i32 = 1;
pub const EPOLL_CTL_DEL: i32 = 2;
pub const EPOLL_CTL_MOD: i32 = 3;

/// `epoll_event.events` bitmasks (Linux x86_64 ABI).
pub const EPOLLIN: u32 = 0x0000_0001;
pub const EPOLLPRI: u32 = 0x0000_0002;
pub const EPOLLOUT: u32 = 0x0000_0004;
pub const EPOLLERR: u32 = 0x0000_0008;
pub const EPOLLHUP: u32 = 0x0000_0010;
pub const EPOLLRDNORM: u32 = 0x0000_0040;
pub const EPOLLRDBAND: u32 = 0x0000_0080;
pub const EPOLLWRNORM: u32 = 0x0000_0100;
pub const EPOLLWRBAND: u32 = 0x0000_0200;
pub const EPOLLMSG: u32 = 0x0000_0400;
pub const EPOLLRDHUP: u32 = 0x0000_2000;
pub const EPOLLEXCLUSIVE: u32 = 1u32 << 28;
pub const EPOLLWAKEUP: u32 = 1u32 << 29;
pub const EPOLLONESHOT: u32 = 1u32 << 30;
pub const EPOLLET: u32 = 1u32 << 31;

/// Output event bits that are ALWAYS reported regardless of interest mask.
pub const EPOLL_ALWAYS_BITS: u32 = EPOLLERR | EPOLLHUP;

/// Mask of reportable event bits (excludes input-only modifier flags).
pub const EPOLL_REPORTABLE_MASK: u32 = EPOLLIN
    | EPOLLPRI
    | EPOLLOUT
    | EPOLLERR
    | EPOLLHUP
    | EPOLLRDNORM
    | EPOLLRDBAND
    | EPOLLWRNORM
    | EPOLLWRBAND
    | EPOLLMSG
    | EPOLLRDHUP;

/// Allowed event mask bits when `EPOLLEXCLUSIVE` is specified (matches Linux).
const EPOLLEXCLUSIVE_ALLOWED_BITS: u32 = EPOLLIN
    | EPOLLOUT
    | EPOLLRDHUP
    | EPOLLPRI
    | EPOLLERR
    | EPOLLHUP
    | EPOLLET
    | EPOLLWAKEUP
    | EPOLLEXCLUSIVE;

// ============================================================================
// Target Classification & Readiness Probing
// ============================================================================

/// Watchable target stored inside an [`EpollWatch`].
#[derive(Clone)]
pub enum EpollTarget {
    Console {
        readable: bool,
        writable: bool,
    },
    Dyn {
        probe: OwnedPollProbe,
        write_end: bool,
    },
    // A weak map supplies readiness without pinning the file description
    // or growing every watch by storing an open ID alongside OwnedPollProbe.
    BpfRingBuf {
        map: alloc::sync::Weak<crate::syscall::uring_security::BpfMapState>,
        open_id: u64,
    },
    InetSocket {
        socket_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    UnixSocket {
        unix_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    NetlinkSocket {
        netlink_id: u64,
    },
    PacketSocket {
        packet_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    TunTap {
        dev_id: u64,
        ns_id: u64,
        ifindex: u32,
    },
    FuseDev {
        conn_id: u64,
    },
    Evdev {
        client_id: u64,
    },
    CgroupPsi {
        cgroup_id: u64,
        resource: crate::cgroup::PsiResource,
        trigger_id: u64,
    },
    Epoll {
        epoll_id: u64,
    },
    EventFd {
        eventfd_id: u64,
    },
    TimerFd {
        timerfd_id: u64,
    },
    SignalFd {
        signalfd_id: u64,
    },
    PidFd {
        pidfd_id: u64,
    },
    Pty(crate::pty::PtyEndpointRef),
    /// A POSIX message queue open file description (`mq_open(2)`).
    PosixMq {
        probe: crate::poll::OwnedPollProbe,
        open_id: u64,
    },
}

impl EpollTarget {
    /// True iff this target is the write-end of a split-end pipe/FIFO, or an
    /// `O_RDWR` console descriptor (distinguished from `O_RDONLY` console
    /// descriptors that share `WaitKey::ConsoleStdin`).
    #[inline]
    pub const fn is_write_end(&self) -> bool {
        matches!(
            self,
            Self::Dyn {
                write_end: true,
                ..
            } | Self::Console {
                readable: true,
                writable: true,
            }
        )
    }

    /// Return the per-open-file-description instance ID for targets that share
    /// a `WaitKey` across distinct open file descriptions (`Evdev` clients share
    /// `WaitKey::Evdev(0)`; independent `PidFd`s for the same process share
    /// `WaitKey::PidFd(target_tgid)`; PTY/POSIX MQ/BPF ringbuf opens share a
    /// target wait key across distinct open descriptions).
    #[inline]
    pub const fn watch_instance_id(&self) -> Option<u64> {
        match self {
            Self::Evdev { client_id } => Some(*client_id),
            Self::PidFd { pidfd_id } => Some(*pidfd_id),
            Self::Pty(ep) => Some(ep.open_id),
            Self::PosixMq { open_id, .. } => Some(*open_id),
            Self::BpfRingBuf { open_id, .. } => Some(*open_id),
            _ => None,
        }
    }

    /// Secondary wait key for bidirectional targets whose input and output
    /// readiness notifications arrive on distinct keys (`O_RDWR` consoles use
    /// `ConsoleStdin` for RX and `ConsoleOut` for TX drains when `EPOLLOUT` /
    /// `EPOLLWRNORM` is in the watch interest mask).
    #[inline]
    pub const fn secondary_wait_key(&self, events: u32) -> Option<WaitKey> {
        match self {
            Self::Console {
                readable: true,
                writable: true,
            } if (events & (EPOLLOUT | EPOLLWRNORM)) != 0 => Some(WaitKey::ConsoleOut),
            _ => None,
        }
    }
}

/// Convert `PollStatus` into Linux `EPOLL*` event bits.
#[inline]
pub fn poll_status_to_epoll_bits(st: &PollStatus) -> u32 {
    let raw = status_to_bits(st);
    let mut out = 0u32;
    if (raw & POLLIN) != 0 {
        out |= EPOLLIN;
    }
    if (raw & POLLPRI) != 0 {
        out |= EPOLLPRI;
    }
    if (raw & POLLOUT) != 0 {
        out |= EPOLLOUT;
    }
    if (raw & POLLERR) != 0 {
        out |= EPOLLERR;
    }
    if (raw & POLLHUP) != 0 {
        out |= EPOLLHUP;
    }
    if (raw & POLLRDNORM) != 0 {
        out |= EPOLLRDNORM;
    }
    if (raw & POLLWRNORM) != 0 {
        out |= EPOLLWRNORM;
    }
    if (raw & POLLRDHUP) != 0 {
        out |= EPOLLRDHUP;
    }
    out
}

/// A fresh memo per readiness pass. Aliases at the same remaining depth
/// share both readiness and the epoch sampled before the first probe. Later
/// notifications belong to the next scan and cannot consume an unseen edge.
pub(crate) struct EpollProbeScan {
    inline: [Option<((u64, usize), (u64, bool, (u8, u64), u64))>; 8],
    overflow: AdmittedMap<(u64, usize), (u64, bool, (u8, u64), u64)>,
    pid: Option<ProcessId>,
    caller_pid_gen: Option<(ProcessId, u64)>,
    report_oom: bool,
    probes: usize,
    error: Option<SyscallError>,
}

impl EpollProbeScan {
    pub(crate) fn new(pid: Option<ProcessId>) -> Self {
        Self {
            inline: [None; 8],
            overflow: AdmittedMap::new(HeapClass::BlockingIo),
            pid,
            caller_pid_gen: None,
            report_oom: pid.is_some(),
            probes: 0,
            error: None,
        }
    }

    pub(crate) fn new_fallible_for_caller(caller_pid_gen: Option<(ProcessId, u64)>) -> Self {
        Self {
            inline: [None; 8],
            overflow: AdmittedMap::new(HeapClass::BlockingIo),
            pid: None,
            caller_pid_gen,
            report_oom: true,
            probes: 0,
            error: None,
        }
    }

    /// Called only in the lock-free part of a scan. Standalone probes from
    /// non-syscall contexts leave pid unset and never schedule.
    pub(crate) fn step(&mut self) -> Result<(), SyscallError> {
        self.probes = self.probes.wrapping_add(1);
        if self.probes % 64 == 0 {
            if let Some(pid) = self.pid {
                crate::cond_resched();
                if crate::process::wait_should_abort(pid) {
                    self.error = Some(SyscallError::EINTR);
                }
            }
        }
        self.error.map_or(Ok(()), Err)
    }

    fn observation(&self, key: (u64, usize)) -> Option<(u64, bool, (u8, u64), u64)> {
        self.inline
            .iter()
            .flatten()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .or_else(|| self.overflow.get(&key).copied())
    }

    fn watch_epoch(&self, target: &EpollTarget, depth: usize, wait: WaitKey) -> u64 {
        if let EpollTarget::Epoll { epoll_id } = target {
            if let Some(child_depth) = depth.checked_sub(1) {
                if let Some((epoch, _, _, _)) = self.observation((*epoll_id, child_depth)) {
                    return epoch;
                }
            }
            return epoll_instance_watch_epoch(*epoll_id);
        }
        if let EpollTarget::Dyn { probe, .. } = target {
            if let Some(gen) = probe.readiness_epoch() {
                return gen;
            }
        }
        wait_key::current_epoch(wait)
    }

    fn watch_epoch_for_events(
        &self,
        target: &EpollTarget,
        depth: usize,
        wait: WaitKey,
        events: u32,
    ) -> u64 {
        if matches!(
            target,
            EpollTarget::Console {
                readable: true,
                writable: true
            }
        ) {
            let want_in = (events & (EPOLLIN | EPOLLRDNORM)) != 0;
            let want_out = (events & (EPOLLOUT | EPOLLWRNORM)) != 0;
            let in_ep = if want_in {
                wait_key::current_epoch(WaitKey::ConsoleStdin)
            } else {
                0
            };
            let out_ep = if want_out {
                wait_key::current_epoch(WaitKey::ConsoleOut)
            } else {
                0
            };
            return in_ep.wrapping_add(out_ep);
        }
        self.watch_epoch(target, depth, wait)
    }

    fn ready(&mut self, ep: &EpollInstance, depth: usize, epoch: u64) -> bool {
        let key = (ep.id, depth);
        if let Some((_, ready, _, _)) = self.observation(key) {
            return ready;
        }
        let (ready, synced_epoch, obs_source, obs_notif) = ep.has_ready_events_visited(depth, self);
        let effective_epoch = synced_epoch.map_or(epoch, |b| epoch.max(b));
        if self.error.is_none() {
            let value = (effective_epoch, ready, obs_source, obs_notif);
            if let Some(slot) = self
                .inline
                .iter_mut()
                .find(|slot| slot.is_none_or(|(k, _)| k == key))
            {
                *slot = Some((key, value));
            } else if self.overflow.try_insert(key, value).is_err() && self.report_oom {
                self.error = Some(SyscallError::ENOMEM);
            }
        }
        ready
    }

    fn probe(&mut self, target: &EpollTarget, epoch: u64) -> Result<u32, SyscallError> {
        let bits = probe_epoll_target_visited(target, EPOLL_MAX_DEPTH, Some((self, epoch)));
        self.error.map_or(Ok(bits), Err)
    }

    pub(crate) fn poll(&mut self, ep: &EpollInstance) -> Result<PollStatus, SyscallError> {
        let closed = ep.inner.lock().closed;
        let epoch = ep.watch_epoch.load(Ordering::SeqCst);
        let readable = closed || self.ready(ep, EPOLL_MAX_DEPTH, epoch);
        self.error.map_or(
            Ok(PollStatus {
                readable,
                writable: false,
                hup: closed,
                err: false,
                rdhup: false,
            }),
            Err,
        )
    }
}

/// Probe a single [`EpollTarget`] with NO `EpollInstance` or `Process` lock held.
pub fn probe_epoll_target(target: &EpollTarget, depth_remaining: usize) -> u32 {
    probe_epoll_target_visited(target, depth_remaining, None)
}

fn probe_epoll_target_visited(
    target: &EpollTarget,
    depth_remaining: usize,
    scan: Option<(&mut EpollProbeScan, u64)>,
) -> u32 {
    match target {
        EpollTarget::Console { readable, writable } => {
            let mut bits = 0u32;
            if *writable && drivers::vga_buffer::serial_tx_user_space_available() {
                bits |= EPOLLOUT | EPOLLWRNORM;
            }
            if *readable {
                let allowed = match scan.as_ref().and_then(|(s, _)| s.caller_pid_gen) {
                    Some((pid, gen)) => crate::process::console_input_allowed_for_pid_gen(pid, gen),
                    None => crate::process::console_input_allowed(),
                };
                if !allowed {
                    bits |= EPOLLERR;
                } else if crate::tty::console_input_ready() {
                    bits |= EPOLLIN | EPOLLRDNORM;
                }
            }
            bits
        }
        EpollTarget::BpfRingBuf { map, .. } => poll_status_to_epoll_bits(
            &crate::syscall::uring_security::BpfMapState::ringbuf_poll_status(map),
        ),
        EpollTarget::Dyn { probe, write_end } => {
            let st = if *write_end {
                probe.poll_status_write()
            } else {
                probe.poll_status_read()
            };
            poll_status_to_epoll_bits(&st)
        }
        EpollTarget::InetSocket {
            socket_id,
            caller_ns_id,
        } => match net::socket_table().get(*socket_id) {
            None => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(s) => {
                if s.net_ns_id != *caller_ns_id {
                    EPOLLIN | EPOLLERR | EPOLLHUP
                } else {
                    let r = s.poll_readiness();
                    poll_status_to_epoll_bits(&PollStatus {
                        readable: r.readable,
                        writable: r.writable,
                        hup: r.hup,
                        err: r.err,
                        rdhup: r.rdhup,
                    })
                }
            }
        },
        EpollTarget::UnixSocket {
            unix_id,
            caller_ns_id,
        } => match crate::unix_socket::get_unix_socket(*unix_id) {
            None => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(s) => {
                if s.net_ns_id != *caller_ns_id {
                    EPOLLIN | EPOLLERR | EPOLLHUP
                } else {
                    poll_status_to_epoll_bits(&s.poll_readiness())
                }
            }
        },
        EpollTarget::NetlinkSocket { netlink_id } => {
            match crate::netlink::get_netlink_socket(*netlink_id) {
                None => EPOLLIN | EPOLLERR | EPOLLHUP,
                Some(s) => {
                    let (readable, writable) = s.poll_readiness();
                    poll_status_to_epoll_bits(&PollStatus {
                        readable,
                        writable,
                        hup: false,
                        err: false,
                        rdhup: false,
                    })
                }
            }
        }
        EpollTarget::PacketSocket {
            packet_id,
            caller_ns_id,
        } => match crate::packet_sock::get_packet_socket(*packet_id) {
            None => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(s) if s.net_ns_id() != *caller_ns_id => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(s) => poll_status_to_epoll_bits(&s.poll_readiness()),
        },
        EpollTarget::TunTap { ns_id, ifindex, .. } => {
            poll_status_to_epoll_bits(&crate::tuntap::poll_status_for_ifindex(*ns_id, *ifindex))
        }
        EpollTarget::FuseDev { conn_id } => {
            poll_status_to_epoll_bits(&crate::fuse_channel::poll_fuse_dev(*conn_id))
        }
        EpollTarget::Evdev { client_id } => {
            poll_status_to_epoll_bits(&crate::evdev::poll_evdev_client(*client_id))
        }
        EpollTarget::CgroupPsi {
            cgroup_id,
            resource,
            trigger_id,
        } => {
            // Linux `psi_trigger_poll()` semantics:
            // - Unconfigured monitor (no trigger registered on this open FD):
            //   `DEFAULT_POLLMASK | EPOLLERR | EPOLLPRI`
            // - Configured monitor: `DEFAULT_POLLMASK` plus `EPOLLPRI` when fired.
            let default_mask = EPOLLIN | EPOLLRDNORM | EPOLLOUT | EPOLLWRNORM;
            match crate::cgroup::lookup_cgroup(*cgroup_id)
                .and_then(|cg| cg.probe_psi_trigger_gen(*resource, *trigger_id))
            {
                None => default_mask | EPOLLERR | EPOLLPRI,
                Some(Some(_)) => default_mask | EPOLLPRI,
                Some(None) => default_mask,
            }
        }
        EpollTarget::Pty(ep) => poll_status_to_epoll_bits(&ep.poll_status()),
        EpollTarget::PosixMq { probe, .. } => poll_status_to_epoll_bits(&probe.poll_status_read()),
        EpollTarget::Epoll { epoll_id } => {
            if depth_remaining == 0 {
                return 0;
            }
            match get_epoll_instance(*epoll_id) {
                None => EPOLLERR | EPOLLHUP,
                Some(child) => {
                    let ready = match scan {
                        Some((scan, epoch)) => scan.ready(&child, depth_remaining - 1, epoch),
                        None => child.has_ready_events(depth_remaining - 1),
                    };
                    if ready {
                        EPOLLIN | EPOLLRDNORM
                    } else {
                        0
                    }
                }
            }
        }
        EpollTarget::EventFd { eventfd_id } => match crate::event_fd::get_eventfd(*eventfd_id) {
            None => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(efd) => poll_status_to_epoll_bits(&efd.poll_readiness()),
        },
        EpollTarget::TimerFd { timerfd_id } => match crate::event_fd::get_timerfd(*timerfd_id) {
            None => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(tfd) => poll_status_to_epoll_bits(&tfd.poll_readiness()),
        },
        EpollTarget::SignalFd { signalfd_id } => {
            match crate::event_fd::get_signalfd(*signalfd_id) {
                None => EPOLLIN | EPOLLERR | EPOLLHUP,
                Some(sfd) => poll_status_to_epoll_bits(&sfd.poll_readiness()),
            }
        }
        EpollTarget::PidFd { pidfd_id } => match crate::event_fd::get_pidfd(*pidfd_id) {
            None => EPOLLIN | EPOLLERR | EPOLLHUP,
            Some(pfd) => poll_status_to_epoll_bits(&pfd.poll_readiness()),
        },
    }
}

/// Mask computed event bits against a watch's requested interest mask
/// (preserving always-reported `EPOLLERR | EPOLLHUP`).
#[inline]
pub const fn mask_epoll_events(interest: u32, computed: u32) -> u32 {
    computed & ((interest & EPOLL_REPORTABLE_MASK) | EPOLL_ALWAYS_BITS)
}

// ============================================================================
// Watch Entry & EpollInstance
// ============================================================================

/// Delivered `(events, data)` pair returned to `epoll_wait` / `epoll_pwait`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadyEpollEvent {
    pub events: u32,
    pub data: u64,
}

struct EpollWatch {
    /// Monotonic watch ID unique within this `EpollInstance` (prevents stale
    /// update confusion if a sibling thread removes and re-adds the same key
    /// while a lock-free probe pass is in flight).
    watch_id: WatchId,
    /// Monotonic generation bumped on every `EPOLL_CTL_MOD` so an `EFAULT`
    /// rollback never overwrites a concurrent re-arm by a sibling thread.
    mod_gen: u64,
    fd: i32,
    wait_key: WaitKey,
    owner_tgid: ProcessId,
    target: EpollTarget,
    /// Full events field including modifier flags (`EPOLLET`, `EPOLLONESHOT`,
    /// `EPOLLEXCLUSIVE`) and always-set `EPOLLERR | EPOLLHUP`.
    events: u32,
    data: u64,
    oneshot_disabled: bool,
    et_armed: bool,
    et_delivered_epoch: u64,
    last_ready_bits: u32,
    /// Exact retirement generation already notified by retirement overflow
    /// recovery (prevents replay on subsequent overflow passes even when the
    /// epoll instance is only probed non-consumingly by `io_uring`).
    last_retire_notified_gen: u64,
    /// True iff this watch was admitted (`EPOLL_CTL_ADD`) AFTER the underlying
    /// `perf_event` had already reached terminal retirement (`PERF_READINESS_DEAD_BIT`).
    /// Prevents stale event-level retirement overflow markers (left behind if
    /// earlier watches were removed before Phase 2) from replaying onto newly
    /// registered watches during unrelated future overflow sweeps.
    admitted_already_retired: bool,
    /// Monotonic per-watch claim revision incremented on every Phase-2 event
    /// claim and rollback so a failed userspace copyout (`EFAULT`) rollback
    /// can NEVER overwrite a newer sibling waiter's successful `EPOLLET` claim.
    et_claim_seq: u64,
}

struct EpollInner {
    closed: bool,
    next_watch_id: u64,
    rr_cursor: usize,
    watches: WatchSet,
}

impl EpollInner {
    fn new() -> Self {
        Self {
            closed: false,
            next_watch_id: 1,
            rr_cursor: 0,
            watches: WatchSet::new(),
        }
    }
}

#[inline]
const fn tracks_dedup_key(key: WaitKey) -> bool {
    matches!(
        key,
        WaitKey::PerfEvent(_) | WaitKey::Evdev(_) | WaitKey::ConsoleStdin
    )
}

#[derive(Clone, Copy, Default)]
struct SourceDedupEntry {
    /// Canonical `(tag, id)` from `WaitKey::encode_tag_id()` (`(0, 0)` = empty).
    source_key: (u8, u64),
    /// Exact multiplicity of active direct + transitive watch paths from this
    /// `EpollInstance` to `source_key` maintained under `EPOLL_GRAPH_LOCK`.
    /// Reclaimed immediately when `refcount` reaches 0.
    refcount: u32,
    /// Immutable terminal retirement `notif_id` recorded when this source was
    /// admitted after terminal retirement so newly attached epoll instances and
    /// nested parents initialize their watermarks cleanly and never replay
    /// pre-retirement overflow wakes.
    terminal_notif: u64,
    epoch_notif: u64,
    committed_watch_epoch: u64,
    notify_notif: u64,
    uring_notif: u64,
}

/// Exact, zero-eviction per-source notification deduplication table guarded by
/// `EpollInstance::dedup` (pure leaf lock).
///
/// Entries are admitted fallibly during `epoll_ctl_add` (propagated across all
/// ancestor epolls under `EPOLL_GRAPH_LOCK` with full `ENOMEM` rollback) and
/// reclaimed immediately on `epoll_ctl_del`, watch detachment, and `close`.
/// Softirq/notify paths perform zero heap allocations and never evict active
/// source watermarks.
struct EpollDedupCache {
    inline: [SourceDedupEntry; 8],
    overflow: AdmittedVec<SourceDedupEntry>,
}

impl EpollDedupCache {
    fn new() -> Self {
        Self {
            inline: [SourceDedupEntry::default(); 8],
            overflow: AdmittedVec::new(HeapClass::SocketObject),
        }
    }

    fn reset(&mut self) {
        self.inline = [SourceDedupEntry::default(); 8];
        self.overflow = AdmittedVec::new(HeapClass::SocketObject);
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.overflow.is_empty() && self.inline.iter().all(|e| e.source_key.0 == 0)
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, usize) {
        let inline_used = self.inline.iter().filter(|e| e.source_key.0 != 0).count();
        (inline_used + self.overflow.len(), self.overflow.capacity())
    }

    fn try_inc_ref_with_terminal(
        &mut self,
        source_key: (u8, u64),
        delta: u32,
        terminal_notif: u64,
    ) -> Result<(), SyscallError> {
        if source_key.0 == 0 || delta == 0 {
            return Ok(());
        }
        if let Some(entry) = self.inline.iter_mut().find(|e| e.source_key == source_key) {
            entry.refcount = entry
                .refcount
                .checked_add(delta)
                .ok_or(SyscallError::ENOMEM)?;
            if terminal_notif > entry.terminal_notif {
                entry.terminal_notif = terminal_notif;
            }
            return Ok(());
        }
        if let Some(entry) = self
            .overflow
            .as_mut_slice()
            .iter_mut()
            .find(|e| e.source_key == source_key)
        {
            entry.refcount = entry
                .refcount
                .checked_add(delta)
                .ok_or(SyscallError::ENOMEM)?;
            if terminal_notif > entry.terminal_notif {
                entry.terminal_notif = terminal_notif;
            }
            return Ok(());
        }
        let fresh = SourceDedupEntry {
            source_key,
            refcount: delta,
            terminal_notif,
            epoch_notif: terminal_notif,
            committed_watch_epoch: 0,
            notify_notif: terminal_notif,
            uring_notif: terminal_notif,
        };
        if let Some(slot) = self.inline.iter_mut().find(|e| e.source_key.0 == 0) {
            *slot = fresh;
            return Ok(());
        }
        self.overflow
            .try_push(fresh)
            .map_err(|_| SyscallError::ENOMEM)
    }

    fn set_committed_epoch_if_zero(
        &mut self,
        source_key: (u8, u64),
        expected_notif: u64,
        watch_epoch: u64,
    ) {
        if source_key.0 == 0 || expected_notif == 0 {
            return;
        }
        if let Some(entry) = self.find_slot(source_key) {
            if entry.epoch_notif == expected_notif && entry.committed_watch_epoch == 0 {
                entry.committed_watch_epoch = watch_epoch;
            }
        }
    }

    fn maybe_reclaim_overflow(&mut self, allow_shrink: bool) {
        if self.overflow.is_empty() {
            // Zero allocations: drops the empty overflow buffer immediately.
            self.overflow = AdmittedVec::new(HeapClass::SocketObject);
            return;
        }
        if !allow_shrink {
            return;
        }
        let len = self.overflow.len();
        let cap = self.overflow.capacity();
        if cap > 16 && len.saturating_mul(4) <= cap {
            let target_cap = len.next_power_of_two().max(8);
            let mut shrunk = AdmittedVec::new(HeapClass::SocketObject);
            if shrunk.try_reserve_exact(target_cap).is_ok() {
                let mut ok = true;
                for &entry in self.overflow.as_slice() {
                    if shrunk.push_reserved(entry).is_err() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.overflow = shrunk;
                }
            }
        }
    }

    /// Best-effort shrink of `self.overflow` after an `epoll_ctl_add` rollback
    /// so a failed add cannot permanently retain enlarged `HeapClass::SocketObject`
    /// capacity when an ancestor already held >8 tracked sources.
    fn shrink_overflow_to_fit_best_effort(&mut self) {
        if self.overflow.is_empty() {
            self.overflow = AdmittedVec::new(HeapClass::SocketObject);
            return;
        }
        let len = self.overflow.len();
        let cap = self.overflow.capacity();
        let target_cap = len.next_power_of_two();
        if cap > target_cap {
            let mut shrunk = AdmittedVec::new(HeapClass::SocketObject);
            if shrunk.try_reserve_exact(target_cap).is_ok() {
                let mut ok = true;
                for &entry in self.overflow.as_slice() {
                    if shrunk.push_reserved(entry).is_err() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.overflow = shrunk;
                }
            }
        }
    }

    fn dec_ref(&mut self, source_key: (u8, u64), delta: u32, allow_shrink: bool) {
        if source_key.0 == 0 || delta == 0 {
            return;
        }
        if let Some(pos) = self.inline.iter().position(|e| e.source_key == source_key) {
            self.inline[pos].refcount = self.inline[pos].refcount.saturating_sub(delta);
            if self.inline[pos].refcount == 0 {
                if let Some(moved) = self.overflow.pop() {
                    self.inline[pos] = moved;
                } else {
                    self.inline[pos] = SourceDedupEntry::default();
                }
                self.maybe_reclaim_overflow(allow_shrink);
            }
            return;
        }
        if let Some(pos) = self
            .overflow
            .as_slice()
            .iter()
            .position(|e| e.source_key == source_key)
        {
            let slice = self.overflow.as_mut_slice();
            slice[pos].refcount = slice[pos].refcount.saturating_sub(delta);
            if slice[pos].refcount == 0 {
                let last = slice.len() - 1;
                if pos != last {
                    slice.swap(pos, last);
                }
                let _ = self.overflow.pop();
                self.maybe_reclaim_overflow(allow_shrink);
            }
        }
    }

    /// Snapshot up to `out.len()` active `(source_key, refcount)` pairs starting
    /// at logical index `idx` (`0..8` inline, `8..` overflow). Returns
    /// `(written, next_idx)` with zero heap allocation.
    fn snapshot_sources_chunk(
        &self,
        mut idx: usize,
        out: &mut [((u8, u64), u32)],
    ) -> (usize, usize) {
        let mut written = 0usize;
        let total = self.inline.len() + self.overflow.len();
        while idx < total && written < out.len() {
            let entry = if idx < self.inline.len() {
                self.inline[idx]
            } else {
                self.overflow.as_slice()[idx - self.inline.len()]
            };
            idx += 1;
            if entry.source_key.0 != 0 && entry.refcount != 0 {
                out[written] = (entry.source_key, entry.refcount);
                written += 1;
            }
        }
        (written, idx)
    }

    fn snapshot_sources_fallible(
        &self,
    ) -> Result<AdmittedVec<((u8, u64), u32, u64)>, SyscallError> {
        let count =
            self.inline.iter().filter(|e| e.source_key.0 != 0).count() + self.overflow.len();
        let mut out = AdmittedVec::new(HeapClass::BlockingIo);
        if count == 0 {
            return Ok(out);
        }
        out.try_reserve_exact(count)
            .map_err(|_| SyscallError::ENOMEM)?;
        for &e in &self.inline {
            if e.source_key.0 != 0 && e.refcount != 0 {
                out.push_reserved((e.source_key, e.refcount, e.terminal_notif))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        for &e in self.overflow.as_slice() {
            if e.source_key.0 != 0 && e.refcount != 0 {
                out.push_reserved((e.source_key, e.refcount, e.terminal_notif))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        Ok(out)
    }

    #[inline]
    fn find_slot(&mut self, source_key: (u8, u64)) -> Option<&mut SourceDedupEntry> {
        if let Some(pos) = self.inline.iter().position(|e| e.source_key == source_key) {
            return Some(&mut self.inline[pos]);
        }
        if let Some(pos) = self
            .overflow
            .as_slice()
            .iter()
            .position(|e| e.source_key == source_key)
        {
            return Some(&mut self.overflow.as_mut_slice()[pos]);
        }
        None
    }
}

/// Core kernel object for one `epoll(7)` instance.
pub struct EpollInstance {
    pub id: u64,
    quota_host_uid: u32,
    refcount: AtomicUsize,
    /// Number of threads currently blocked inside `epoll_wait` on this instance
    /// (used by `EPOLLEXCLUSIVE` wake arbitration).
    waiters_count: AtomicUsize,
    /// Monotonic notification sequence bumped by every readiness notification,
    /// `epoll_ctl(ADD/MOD)`, rollback, or close. Waiters snapshot `notify_seq`
    /// strictly before scanning (`begin_scan`) without mutating shared state,
    /// eliminating lost-wakeup races between sibling `epoll_wait` threads.
    notify_seq: AtomicU64,
    /// Exact, collision-free per-instance monotonic epoch for nested `EPOLLET`
    /// watches (`wait_key::current_epoch(WaitKey::Epoll(self.id))`), isolated
    /// from the shared 256-slot `WAIT_KEY_EPOCHS` array.
    watch_epoch: AtomicU64,
    /// Alternating per-depth generation marks used only during nested-epoll
    /// frontier overflow so fallback propagation visits strictly reachable
    /// descendants level-by-level in child-before-parent order with zero heap.
    nested_wake_gen: [AtomicU64; 2],
    /// Pure-leaf per-source deduplication table atomically serializing
    /// `(source_key, epoch_notif, committed_watch_epoch, notify_notif, uring_notif)`
    /// with `watch_epoch` increments.
    dedup: Mutex<EpollDedupCache>,
    /// Scratch fields owned exclusively by `EPOLL_GRAPH_LOCK` for bounded,
    /// non-recursive, zero-allocation OOM-safe level-by-level DAG multiplicity
    /// aggregation during `dec_dedup_ancestors_zero_alloc_fallback`.
    dedup_walk_gen: AtomicU64,
    dedup_walk_cur_mult: core::sync::atomic::AtomicU32,
    dedup_walk_next_mult: core::sync::atomic::AtomicU32,
    dedup_walk_total_mult: core::sync::atomic::AtomicU32,
    /// Per-instance publication-time `URING_POLL_SUB_GEN_SEQ` cutoff (`0` =
    /// none pending; `> 0` = max eligible cutoff) set when a deferred softirq
    /// wake targets this epoll while `io_uring` polls are active.
    uring_deferred_cutoff: AtomicU64,
    wait_q: net::WaitQueue,
    inner: Mutex<EpollInner>,
    _arc_charge: HeapCharge,
}

impl EpollInstance {
    fn try_new_arc(id: u64, quota_host_uid: u32) -> Result<Arc<Self>, SyscallError> {
        let bytes = arc_charge_bytes::<Self>().map_err(|_| SyscallError::ENOMEM)?;
        let reservation =
            try_reserve_heap(HeapClass::SocketObject, bytes).map_err(|_| SyscallError::ENOMEM)?;
        let charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(Self {
            id,
            quota_host_uid,
            refcount: AtomicUsize::new(1),
            waiters_count: AtomicUsize::new(0),
            notify_seq: AtomicU64::new(0),
            watch_epoch: AtomicU64::new(0),
            nested_wake_gen: [AtomicU64::new(0), AtomicU64::new(0)],
            dedup: Mutex::new(EpollDedupCache::new()),
            dedup_walk_gen: AtomicU64::new(0),
            dedup_walk_cur_mult: core::sync::atomic::AtomicU32::new(0),
            dedup_walk_next_mult: core::sync::atomic::AtomicU32::new(0),
            dedup_walk_total_mult: core::sync::atomic::AtomicU32::new(0),
            uring_deferred_cutoff: AtomicU64::new(0),
            wait_q: net::WaitQueue::new(HeapClass::SocketObject),
            inner: Mutex::new(EpollInner::new()),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    fn bump_notify_seq(&self) {
        let _ = self
            .notify_seq
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.wrapping_add(1))
            });
    }

    #[inline]
    fn bump_watch_epoch(&self) -> u64 {
        let prev = self
            .watch_epoch
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                Some(v.wrapping_add(1))
            })
            .unwrap_or(0);
        prev.wrapping_add(1)
    }

    #[inline]
    pub(crate) fn mark_uring_deferred_pending(&self, pub_cutoff: u64) {
        self.uring_deferred_cutoff
            .fetch_max(pub_cutoff.max(1), Ordering::AcqRel);
    }

    /// Atomically claim derived `io_uring` notification delivery for
    /// `(source_key, notif_id)` on this pinned `EpollInstance`. Returns
    /// `Some(true)` iff this caller is the sole claimant (or untagged),
    /// `Some(false)` if already claimed or source no longer watched, or `None`
    /// on `TRY` lock contention.
    #[inline]
    pub(crate) fn claim_uring_dedup_inner<const TRY: bool>(
        &self,
        source_key: (u8, u64),
        notif_id: u64,
    ) -> Option<bool> {
        if notif_id == 0 || source_key.0 == 0 {
            return Some(true);
        }
        let mut cache = if TRY {
            self.dedup.try_lock()?
        } else {
            self.dedup.lock()
        };
        let Some(entry) = cache.find_slot(source_key) else {
            return Some(false);
        };
        if entry.uring_notif < notif_id {
            entry.uring_notif = notif_id;
            Some(true)
        } else {
            Some(false)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn claim_uring_dedup(&self, source_key: (u8, u64), notif_id: u64) -> bool {
        self.claim_uring_dedup_inner::<false>(source_key, notif_id)
            .unwrap_or(false)
    }

    #[cfg(test)]
    pub(crate) fn register_dedup_source_for_test(&self, wait_key: WaitKey) {
        self.dedup
            .lock()
            .try_inc_ref_with_terminal(wait_key.encode_tag_id(), 1, 0)
            .expect("register dedup source for test");
    }

    #[cfg(test)]
    pub(crate) fn dedup_stats_for_test(&self) -> (usize, usize) {
        self.dedup.lock().stats()
    }

    /// Atomically synchronize `self.watch_epoch` with an eagerly observed
    /// `(source_key, obs_notif)` readiness snapshot under `self.dedup`:
    /// - If `obs_notif > entry.epoch_notif`: claims `obs_notif`, advances
    ///   `watch_epoch`, records `committed_watch_epoch`, and returns it.
    /// - If `obs_notif == entry.epoch_notif`: a concurrent notifier already
    ///   claimed this exact `(source_key, obs_notif)` and recorded its exact
    ///   `committed_watch_epoch` under this same lock; return that exact epoch
    ///   so the parent commits it without adopting any unrelated newer epoch.
    /// - If `obs_notif < entry.epoch_notif`: a strictly newer notification for
    ///   the SAME source already advanced `watch_epoch`; return `None` so the
    ///   parent does not consume the newer unobserved transition.
    #[inline]
    fn sync_dedup_watch_epoch(&self, source_key: (u8, u64), obs_notif: u64) -> Option<u64> {
        if source_key.0 == 0 || obs_notif == 0 {
            return None;
        }
        let mut cache = self.dedup.lock();
        let entry = cache.find_slot(source_key)?;
        if entry.epoch_notif < obs_notif {
            entry.epoch_notif = obs_notif;
            let new_ep = self.bump_watch_epoch();
            entry.committed_watch_epoch = new_ep;
            Some(new_ep)
        } else if entry.epoch_notif == obs_notif {
            Some(entry.committed_watch_epoch)
        } else {
            None
        }
    }

    #[cfg(test)]
    pub(crate) fn with_inner_locked_for_test<R>(&self, f: impl FnOnce() -> R) -> R {
        let _g = self.inner.lock();
        f()
    }

    #[cfg(test)]
    pub(crate) fn with_dedup_locked_for_test<R>(&self, f: impl FnOnce() -> R) -> R {
        let _g = self.dedup.lock();
        f()
    }

    #[inline]
    pub fn increment_refcount(&self) {
        let _ = self
            .refcount
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }

    #[inline]
    pub fn decrement_refcount(&self) -> usize {
        let prev = self.refcount.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "EpollInstance refcount underflow");
        prev.saturating_sub(1)
    }

    /// Snapshot all watches under ONE `self.inner` lock, drop the lock, probe
    /// each watch without holding any epoll lock, and return true iff at least
    /// one active watch is currently ready (non-consuming, used by `poll`/`select`
    /// and outer nested `epoll`).
    pub fn has_ready_events(&self, depth_remaining: usize) -> bool {
        let mut visited = EpollProbeScan::new(None);
        self.has_ready_events_visited(depth_remaining, &mut visited)
            .0
    }

    fn has_ready_events_visited(
        &self,
        depth_remaining: usize,
        scan: &mut EpollProbeScan,
    ) -> (bool, Option<u64>, (u8, u64), u64) {
        struct ProbeItem {
            wait_key: WaitKey,
            target: EpollTarget,
            events: u32,
            oneshot_disabled: bool,
            et_armed: bool,
            et_delivered_epoch: u64,
            last_ready_bits: u32,
        }

        let mut items = AdmittedVec::<ProbeItem>::new(HeapClass::BlockingIo);
        {
            let inner = self.inner.lock();
            if inner.closed || inner.watches.is_empty() {
                return (false, None, (0, 0), 0);
            }
            if items.try_reserve_exact(inner.watches.len()).is_err() {
                if scan.report_oom {
                    scan.error = Some(SyscallError::ENOMEM);
                }
                return (false, None, (0, 0), 0);
            }
            #[cfg(test)]
            if scan.report_oom
                && FORCE_EPOLL_PROBE_ENOMEM
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
                    .is_ok()
            {
                scan.error = Some(SyscallError::ENOMEM);
                return (false, None, (0, 0), 0);
            }
            for w in inner.watches.iter() {
                let _ = items.try_push(ProbeItem {
                    wait_key: w.wait_key,
                    target: w.target.clone(),
                    events: w.events,
                    oneshot_disabled: w.oneshot_disabled,
                    et_armed: w.et_armed,
                    et_delivered_epoch: w.et_delivered_epoch,
                    last_ready_bits: w.last_ready_bits,
                });
            }
        }

        for item in items.as_slice() {
            if scan.step().is_err() {
                return (false, None, (0, 0), 0);
            }
            if item.oneshot_disabled {
                continue;
            }
            let (cur_epoch, computed, obs_source, obs_notif) = match &item.target {
                EpollTarget::Dyn {
                    probe,
                    write_end: false,
                } => {
                    if let Some((status, exact_epoch, notif_id)) =
                        probe.poll_status_read_with_epoch_and_notif()
                    {
                        let src = if notif_id != 0 {
                            item.wait_key.encode_tag_id()
                        } else {
                            (0, 0)
                        };
                        (
                            exact_epoch,
                            poll_status_to_epoll_bits(&status),
                            src,
                            notif_id,
                        )
                    } else {
                        let ep = scan.watch_epoch_for_events(
                            &item.target,
                            depth_remaining,
                            item.wait_key,
                            item.events,
                        );
                        let bits = probe_epoll_target_visited(
                            &item.target,
                            depth_remaining,
                            Some((scan, ep)),
                        );
                        (ep, bits, (0, 0), 0)
                    }
                }
                EpollTarget::Epoll { epoll_id } => {
                    let ep = scan.watch_epoch_for_events(
                        &item.target,
                        depth_remaining,
                        item.wait_key,
                        item.events,
                    );
                    let bits =
                        probe_epoll_target_visited(&item.target, depth_remaining, Some((scan, ep)));
                    let (obs_ep, child_src, child_notif) = depth_remaining
                        .checked_sub(1)
                        .and_then(|d| scan.observation((*epoll_id, d)))
                        .map_or((ep, (0, 0), 0), |(e, _, s, n)| (ep.max(e), s, n));
                    (obs_ep, bits, child_src, child_notif)
                }
                _ => {
                    let ep = scan.watch_epoch_for_events(
                        &item.target,
                        depth_remaining,
                        item.wait_key,
                        item.events,
                    );
                    let bits =
                        probe_epoll_target_visited(&item.target, depth_remaining, Some((scan, ep)));
                    (ep, bits, (0, 0), 0)
                }
            };
            let masked = mask_epoll_events(item.events, computed);
            if masked == 0 {
                continue;
            }
            if (item.events & EPOLLET) != 0 {
                let is_exact_monotonic = matches!(item.target, EpollTarget::Epoll { .. })
                    || matches!(
                        item.target,
                        EpollTarget::Dyn { ref probe, .. } if probe.has_exact_monotonic_epoch()
                    );
                let edge_triggered = if is_exact_monotonic {
                    item.et_armed
                        || cur_epoch > item.et_delivered_epoch
                        || (cur_epoch == item.et_delivered_epoch
                            && (masked & !item.last_ready_bits) != 0)
                } else {
                    item.et_armed
                        || cur_epoch != item.et_delivered_epoch
                        || (masked & !item.last_ready_bits) != 0
                };
                if !edge_triggered {
                    continue;
                }
            }
            // Coherently synchronize this child epoll's `watch_epoch` against
            // the exact observed `(obs_source, obs_notif)` under `self.dedup`.
            let synced_epoch = self.sync_dedup_watch_epoch(obs_source, obs_notif);
            return (true, synced_epoch, obs_source, obs_notif);
        }
        (false, None, (0, 0), 0)
    }

    /// Poll status for `poll(2)` / `select(2)` when called directly on an epoll fd.
    pub fn poll_readiness(&self) -> PollStatus {
        EpollProbeScan::new(None)
            .poll(self)
            .expect("standalone readiness cannot abort")
    }

    /// Submitter-aware fallible readiness probe for background `io_uring`
    /// async poll workers (`caller_pid_gen` validates console ownership for
    /// nested `EpollTarget::Console` watches).
    pub(crate) fn try_poll_readiness_for_caller(
        &self,
        caller_pid_gen: Option<(ProcessId, u64)>,
    ) -> Result<PollStatus, SyscallError> {
        EpollProbeScan::new_fallible_for_caller(caller_pid_gen).poll(self)
    }

    /// Collect up to `max_events` ready events, atomically claiming `EPOLLONESHOT`
    /// and `EPOLLET` edges under `self.inner` BEFORE invoking `commit_fn`
    /// strictly OUTSIDE all locks.
    ///
    /// - Prevents duplicate `EPOLLONESHOT` / `EPOLLET` delivery across concurrent
    ///   `epoll_wait` threads sharing the same `EpollInstance`.
    /// - Holds zero locks during target probes AND during `commit_fn` (`copy_to_user`).
    /// - If `commit_fn` returns `Err(e)` (e.g., `EFAULT`), rolls back every claimed
    ///   watch whose `(watch_id, mod_gen)` was not concurrently re-armed by
    ///   `EPOLL_CTL_MOD`, ensuring zero lost events.
    pub fn collect_ready_events_with_commit<F>(
        &self,
        max_events: usize,
        out: &mut [ReadyEpollEvent],
        commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnOnce(&[ReadyEpollEvent]) -> Result<(), SyscallError>,
    {
        self.collect_ready_events_mode(max_events, out, false, commit_fn)
    }

    pub(crate) fn collect_ready_events_mode<F>(
        &self,
        max_events: usize,
        out: &mut [ReadyEpollEvent],
        leaf: bool,
        commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnOnce(&[ReadyEpollEvent]) -> Result<(), SyscallError>,
    {
        let cap = max_events.min(out.len());
        if cap == 0 {
            return Ok(0);
        }

        // Single-watch level-triggered fast path: check BEFORE entering the
        // multi-watch slow path (which reserves ~2 KiB of stack arrays). No
        // `EPOLLET` edge state, no `EPOLLONESHOT` disarm/rollback, and
        // `rr_cursor` is trivially 0 for a single watch. For lock-free probes
        // (e.g., `Pipe`), probe directly in place under `self.inner.lock()`
        // with zero `Arc::clone`/`Arc::drop`.
        enum FastOrGeneral {
            Empty,
            SingleLtReady {
                events: u32,
                data: u64,
            },
            SingleLtProbe {
                target: EpollTarget,
                events: u32,
                data: u64,
            },
            General,
        }
        let fast_check = {
            let inner = self.inner.lock();
            if inner.closed {
                return Err(SyscallError::EBADF);
            }
            let n = inner.watches.len();
            if n == 0 {
                FastOrGeneral::Empty
            } else if n == 1 {
                let w = inner.watches.iter().next().expect("one watch");
                if !w.oneshot_disabled
                    && (w.events & (EPOLLET | EPOLLONESHOT)) == 0
                    && w.last_ready_bits == 0
                {
                    if let EpollTarget::Dyn { probe, write_end } = &w.target {
                        if probe.is_lockfree() {
                            let status = if *write_end {
                                probe.poll_status_write()
                            } else {
                                probe.poll_status_read()
                            };
                            let computed = poll_status_to_epoll_bits(&status);
                            let masked = mask_epoll_events(w.events, computed);
                            if masked == 0 {
                                FastOrGeneral::Empty
                            } else {
                                FastOrGeneral::SingleLtReady {
                                    events: masked,
                                    data: w.data,
                                }
                            }
                        } else {
                            FastOrGeneral::SingleLtProbe {
                                target: w.target.clone(),
                                events: w.events,
                                data: w.data,
                            }
                        }
                    } else {
                        FastOrGeneral::SingleLtProbe {
                            target: w.target.clone(),
                            events: w.events,
                            data: w.data,
                        }
                    }
                } else {
                    FastOrGeneral::General
                }
            } else {
                FastOrGeneral::General
            }
        };
        match fast_check {
            FastOrGeneral::Empty => return Ok(0),
            FastOrGeneral::SingleLtReady { events, data } => {
                out[0] = ReadyEpollEvent { events, data };
                commit_fn(&out[..1])?;
                return Ok(1);
            }
            FastOrGeneral::SingleLtProbe {
                target,
                events,
                data,
            } => {
                if leaf && matches!(target, EpollTarget::Epoll { .. }) {
                    return Err(SyscallError::EAGAIN);
                }
                let (computed, psi_event_gen) = match &target {
                    EpollTarget::CgroupPsi {
                        cgroup_id,
                        resource,
                        trigger_id,
                    } => {
                        let default_mask = EPOLLIN | EPOLLRDNORM | EPOLLOUT | EPOLLWRNORM;
                        match crate::cgroup::lookup_cgroup(*cgroup_id)
                            .and_then(|cg| cg.probe_psi_trigger_gen(*resource, *trigger_id))
                        {
                            None => (default_mask | EPOLLERR | EPOLLPRI, 0),
                            Some(Some(ev_gen)) => (default_mask | EPOLLPRI, ev_gen),
                            Some(None) => (default_mask, 0),
                        }
                    }
                    _ => (
                        EpollProbeScan::new(crate::current_pid()).probe(&target, 0)?,
                        0,
                    ),
                };
                let masked = mask_epoll_events(events, computed);
                if masked == 0 {
                    return Ok(0);
                }
                out[0] = ReadyEpollEvent {
                    events: masked,
                    data,
                };
                commit_fn(&out[..1])?;
                if (masked & EPOLLPRI) != 0 && psi_event_gen != 0 {
                    if let EpollTarget::CgroupPsi {
                        cgroup_id,
                        resource,
                        trigger_id,
                    } = target
                    {
                        if let Some(cg) = crate::cgroup::lookup_cgroup(cgroup_id) {
                            let _ =
                                cg.consume_psi_trigger_if_gen(resource, trigger_id, psi_event_gen);
                        }
                    }
                }
                return Ok(1);
            }
            // Fall back before claiming any event or copying to user memory.
            FastOrGeneral::General if leaf => Err(SyscallError::EAGAIN),
            FastOrGeneral::General => self.collect_ready_events_slow(cap, out, commit_fn),
        }
    }

    #[inline(never)]
    fn collect_ready_events_slow<F>(
        &self,
        cap: usize,
        out: &mut [ReadyEpollEvent],
        commit_fn: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnOnce(&[ReadyEpollEvent]) -> Result<(), SyscallError>,
    {
        struct SnapItem {
            watch_id: WatchId,
            mod_gen: u64,
            wait_key: WaitKey,
            target: EpollTarget,
            events: u32,
            data: u64,
            oneshot_disabled: bool,
            et_armed: bool,
            et_delivered_epoch: u64,
            last_ready_bits: u32,
        }

        #[derive(Clone, Copy)]
        struct ProbeResult {
            idx: usize,
            watch_id: WatchId,
            mod_gen: u64,
            pre_epoch: u64,
            console_in_epoch: u64,
            console_out_epoch: u64,
            masked: u32,
            psi_event_gen: u64,
        }

        #[derive(Clone, Copy)]
        struct RollbackEntry {
            watch_id: WatchId,
            mod_gen: u64,
            claim_seq: u64,
            prev_oneshot_disabled: bool,
            prev_et_armed: bool,
            prev_et_epoch: u64,
            prev_last_ready: u32,
        }

        const EPOLL_STACK_WATCHES: usize = 4;

        enum SnapBuf {
            Stack {
                items: [Option<SnapItem>; EPOLL_STACK_WATCHES],
                len: usize,
            },
            Heap(AdmittedVec<SnapItem>),
        }

        impl SnapBuf {
            #[inline]
            fn len(&self) -> usize {
                match self {
                    Self::Stack { len, .. } => *len,
                    Self::Heap(v) => v.len(),
                }
            }

            #[inline]
            fn get(&self, idx: usize) -> &SnapItem {
                match self {
                    Self::Stack { items, .. } => items[idx].as_ref().expect("valid stack snap"),
                    Self::Heap(v) => &v.as_slice()[idx],
                }
            }
        }

        let (snaps, start_cursor) = {
            let inner = self.inner.lock();
            if inner.closed {
                return Err(SyscallError::EBADF);
            }
            let n = inner.watches.len();
            if n == 0 {
                return Ok(0);
            }
            let cursor = inner.rr_cursor % n;
            let snaps = if n <= EPOLL_STACK_WATCHES {
                let mut items: [Option<SnapItem>; EPOLL_STACK_WATCHES] =
                    [const { None }; EPOLL_STACK_WATCHES];
                for (i, w) in inner.watches.iter().enumerate() {
                    items[i] = Some(SnapItem {
                        watch_id: w.watch_id,
                        mod_gen: w.mod_gen,
                        wait_key: w.wait_key,
                        target: w.target.clone(),
                        events: w.events,
                        data: w.data,
                        oneshot_disabled: w.oneshot_disabled,
                        et_armed: w.et_armed,
                        et_delivered_epoch: w.et_delivered_epoch,
                        last_ready_bits: w.last_ready_bits,
                    });
                }
                SnapBuf::Stack { items, len: n }
            } else {
                let mut snaps = AdmittedVec::<SnapItem>::new(HeapClass::BlockingIo);
                snaps
                    .try_reserve_exact(n)
                    .map_err(|_| SyscallError::ENOMEM)?;
                for w in inner.watches.iter() {
                    snaps
                        .try_push(SnapItem {
                            watch_id: w.watch_id,
                            mod_gen: w.mod_gen,
                            wait_key: w.wait_key,
                            target: w.target.clone(),
                            events: w.events,
                            data: w.data,
                            oneshot_disabled: w.oneshot_disabled,
                            et_armed: w.et_armed,
                            et_delivered_epoch: w.et_delivered_epoch,
                            last_ready_bits: w.last_ready_bits,
                        })
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                SnapBuf::Heap(snaps)
            };
            (snaps, cursor)
        };

        // Lock-free probe pass starting at round-robin cursor.
        let total = snaps.len();
        let mut scan = EpollProbeScan::new(crate::current_pid());

        // Single-watch level-triggered fast path: no `EPOLLET` edge state, no
        // `EPOLLONESHOT` disarm/rollback, and `rr_cursor` is trivially 0 for a
        // single watch. Skip the second `self.inner.lock()` completely.
        if total == 1 {
            let s = snaps.get(0);
            if !s.oneshot_disabled
                && (s.events & (EPOLLET | EPOLLONESHOT)) == 0
                && s.last_ready_bits == 0
            {
                let (computed, psi_gen) = match s.target {
                    EpollTarget::CgroupPsi {
                        cgroup_id,
                        resource,
                        trigger_id,
                    } => {
                        let default_mask = EPOLLIN | EPOLLRDNORM | EPOLLOUT | EPOLLWRNORM;
                        match crate::cgroup::lookup_cgroup(cgroup_id)
                            .and_then(|cg| cg.probe_psi_trigger_gen(resource, trigger_id))
                        {
                            None => (default_mask | EPOLLERR | EPOLLPRI, 0u64),
                            Some(Some(gen)) => (default_mask | EPOLLPRI, gen),
                            Some(None) => (default_mask, 0u64),
                        }
                    }
                    _ => (scan.probe(&s.target, 0)?, 0u64),
                };
                let masked = mask_epoll_events(s.events, computed);
                let data = s.data;
                let psi_target = if (masked & EPOLLPRI) != 0 && psi_gen != 0 {
                    match s.target {
                        EpollTarget::CgroupPsi {
                            cgroup_id,
                            resource,
                            trigger_id,
                        } if trigger_id != 0 => Some((cgroup_id, resource, trigger_id, psi_gen)),
                        _ => None,
                    }
                } else {
                    None
                };
                drop(snaps);
                if masked == 0 {
                    return Ok(0);
                }
                out[0] = ReadyEpollEvent {
                    events: masked,
                    data,
                };
                commit_fn(&out[..1])?;
                if let Some((cgroup_id, resource, trigger_id, expected_gen)) = psi_target {
                    if let Some(cg) = crate::cgroup::lookup_cgroup(cgroup_id) {
                        let _ = cg.consume_psi_trigger_if_gen(resource, trigger_id, expected_gen);
                    }
                }
                return Ok(1);
            }
        }
        let zero_probe = ProbeResult {
            idx: 0,
            watch_id: WatchId::default(),
            mod_gen: 0,
            pre_epoch: 0,
            console_in_epoch: 0,
            console_out_epoch: 0,
            masked: 0,
            psi_event_gen: 0,
        };
        let mut stack_probed = [zero_probe; EPOLL_STACK_WATCHES];
        let mut stack_probed_len = 0usize;
        let mut heap_probed: Option<AdmittedVec<ProbeResult>> = if total > EPOLL_STACK_WATCHES {
            let mut v = AdmittedVec::<ProbeResult>::new(HeapClass::BlockingIo);
            v.try_reserve_exact(total)
                .map_err(|_| SyscallError::ENOMEM)?;
            Some(v)
        } else {
            None
        };

        for step in 0..total {
            scan.step()?;
            let idx = (start_cursor + step) % total;
            let s = snaps.get(idx);
            if s.oneshot_disabled {
                continue;
            }

            // Sample epoch STRICTLY BEFORE probing target (Dekker-ordered
            // against notify_wait_key's epoch bump so concurrent events are
            // never masked as stale). For `O_RDWR` consoles, sample both
            // directional epochs before probing so a concurrent `MOD` that
            // changes interest bits still commits the exact pre-probe epoch for
            // the live mask without discarding ready probes.
            let (pre_epoch, console_in_epoch, console_out_epoch, computed, psi_event_gen) =
                match &s.target {
                    EpollTarget::Console {
                        readable: true,
                        writable: true,
                    } => {
                        let in_ep = wait_key::current_epoch(WaitKey::ConsoleStdin);
                        let out_ep = wait_key::current_epoch(WaitKey::ConsoleOut);
                        let combined = (if (s.events & (EPOLLIN | EPOLLRDNORM)) != 0 {
                            in_ep
                        } else {
                            0
                        })
                        .wrapping_add(
                            if (s.events & (EPOLLOUT | EPOLLWRNORM)) != 0 {
                                out_ep
                            } else {
                                0
                            },
                        );
                        let bits = scan.probe(&s.target, combined)?;
                        (combined, in_ep, out_ep, bits, 0u64)
                    }
                    EpollTarget::Dyn {
                        probe,
                        write_end: false,
                    } => {
                        if let Some((status, exact_epoch)) = probe.poll_status_read_with_epoch() {
                            (exact_epoch, 0, 0, poll_status_to_epoll_bits(&status), 0u64)
                        } else {
                            let ep = scan.watch_epoch(&s.target, EPOLL_MAX_DEPTH, s.wait_key);
                            let bits = scan.probe(&s.target, ep)?;
                            (ep, 0, 0, bits, 0u64)
                        }
                    }
                    EpollTarget::Epoll { epoll_id } => {
                        let ep = scan.watch_epoch(&s.target, EPOLL_MAX_DEPTH, s.wait_key);
                        #[cfg(test)]
                        {
                            let hook = *TEST_NESTED_EPOLL_BEFORE_PROBE_HOOK.lock();
                            if let Some(f) = hook {
                                f(*epoll_id);
                            }
                        }
                        let bits = scan.probe(&s.target, ep)?;
                        let committed = scan
                            .observation((*epoll_id, EPOLL_MAX_DEPTH - 1))
                            .map_or(ep, |(obs_ep, _, _, _)| ep.max(obs_ep));
                        (committed, 0, 0, bits, 0u64)
                    }
                    EpollTarget::CgroupPsi {
                        cgroup_id,
                        resource,
                        trigger_id,
                    } => {
                        let ep = scan.watch_epoch(&s.target, EPOLL_MAX_DEPTH, s.wait_key);
                        let default_mask = EPOLLIN | EPOLLRDNORM | EPOLLOUT | EPOLLWRNORM;
                        let (bits, gen) = match crate::cgroup::lookup_cgroup(*cgroup_id)
                            .and_then(|cg| cg.probe_psi_trigger_gen(*resource, *trigger_id))
                        {
                            None => (default_mask | EPOLLERR | EPOLLPRI, 0u64),
                            Some(Some(gen)) => (default_mask | EPOLLPRI, gen),
                            Some(None) => (default_mask, 0u64),
                        };
                        (ep, 0, 0, bits, gen)
                    }
                    _ => {
                        let ep = scan.watch_epoch(&s.target, EPOLL_MAX_DEPTH, s.wait_key);
                        let bits = scan.probe(&s.target, ep)?;
                        (ep, 0, 0, bits, 0u64)
                    }
                };
            let masked = mask_epoll_events(s.events, computed);

            if masked == 0 {
                if s.last_ready_bits != 0 {
                    let res = ProbeResult {
                        idx,
                        watch_id: s.watch_id,
                        mod_gen: s.mod_gen,
                        pre_epoch,
                        console_in_epoch,
                        console_out_epoch,
                        masked: 0,
                        psi_event_gen: 0,
                    };
                    if let Some(ref mut v) = heap_probed {
                        let _ = v.try_push(res);
                    } else {
                        stack_probed[stack_probed_len] = res;
                        stack_probed_len += 1;
                    }
                }
                continue;
            }

            let is_et = (s.events & EPOLLET) != 0;
            if is_et {
                let is_exact_monotonic = matches!(s.target, EpollTarget::Epoll { .. })
                    || matches!(
                        s.target,
                        EpollTarget::Dyn { ref probe, .. } if probe.has_exact_monotonic_epoch()
                    );
                let edge_ready = if is_exact_monotonic {
                    s.et_armed
                        || pre_epoch > s.et_delivered_epoch
                        || (pre_epoch == s.et_delivered_epoch && (masked & !s.last_ready_bits) != 0)
                } else {
                    s.et_armed
                        || pre_epoch != s.et_delivered_epoch
                        || (masked & !s.last_ready_bits) != 0
                };
                if !edge_ready {
                    continue;
                }
            }

            let res = ProbeResult {
                idx,
                watch_id: s.watch_id,
                mod_gen: s.mod_gen,
                pre_epoch,
                console_in_epoch,
                console_out_epoch,
                masked,
                psi_event_gen: if (masked & EPOLLPRI) != 0 {
                    psi_event_gen
                } else {
                    0
                },
            };
            if let Some(ref mut v) = heap_probed {
                let _ = v.try_push(res);
            } else {
                stack_probed[stack_probed_len] = res;
                stack_probed_len += 1;
            }
        }

        // Drop cloned probe handles BEFORE acquiring inner lock or running usercopy.
        drop(snaps);

        let probed_slice: &[ProbeResult] = match heap_probed.as_ref() {
            Some(v) => v.as_slice(),
            None => &stack_probed[..stack_probed_len],
        };

        if probed_slice.is_empty() {
            return Ok(0);
        }

        // Phase 2: Atomically claim ready events under ONE short inner lock so
        // concurrent `epoll_wait` threads can never double-deliver `EPOLLONESHOT`
        // or the same `EPOLLET` edge. Save prior state for rollback on `EFAULT`.
        let zero_rb = RollbackEntry {
            watch_id: WatchId::default(),
            mod_gen: 0,
            claim_seq: 0,
            prev_oneshot_disabled: false,
            prev_et_armed: false,
            prev_et_epoch: 0,
            prev_last_ready: 0,
        };
        let mut stack_rb = [zero_rb; EPOLL_STACK_WATCHES];
        let mut stack_rb_len = 0usize;
        let mut heap_rb: Option<AdmittedVec<RollbackEntry>> = if cap > EPOLL_STACK_WATCHES {
            let mut v = AdmittedVec::<RollbackEntry>::new(HeapClass::BlockingIo);
            v.try_reserve_exact(cap).map_err(|_| SyscallError::ENOMEM)?;
            Some(v)
        } else {
            None
        };

        let mut delivered_count = 0usize;
        let mut next_cursor = start_cursor;
        let mut stack_psi = [None; EPOLL_STACK_WATCHES];
        let mut stack_psi_len = 0usize;
        // Pre-reserve PSI consumption tracking capacity BEFORE modifying watch
        // delivery state so memory pressure can never deliver a PSI event
        // without consuming its event generation afterward.
        let mut heap_psi: Option<AdmittedVec<(u64, crate::cgroup::PsiResource, u64, u64)>> =
            if cap > EPOLL_STACK_WATCHES {
                let mut v = AdmittedVec::new(HeapClass::BlockingIo);
                v.try_reserve_exact(cap).map_err(|_| SyscallError::ENOMEM)?;
                Some(v)
            } else {
                None
            };

        {
            let mut inner = self.inner.lock();
            if inner.closed {
                return Err(SyscallError::EBADF);
            }
            for p in probed_slice {
                // Skip ready entries past `maxevents` BEFORE looking up the
                // watch so `maxevents = 1` over N ready watches is O(1) (#442).
                if p.masked != 0 && delivered_count >= cap {
                    continue;
                }

                let Some(w) = inner.watches.get_mut(p.watch_id) else {
                    continue;
                };

                let is_console_rdwr = matches!(
                    w.target,
                    EpollTarget::Console {
                        readable: true,
                        writable: true
                    }
                );
                let commit_epoch = if is_console_rdwr {
                    (if (w.events & (EPOLLIN | EPOLLRDNORM)) != 0 {
                        p.console_in_epoch
                    } else {
                        0
                    })
                    .wrapping_add(
                        if (w.events & (EPOLLOUT | EPOLLWRNORM)) != 0 {
                            p.console_out_epoch
                        } else {
                            0
                        },
                    )
                } else {
                    p.pre_epoch
                };
                let is_exact_monotonic = matches!(w.target, EpollTarget::Epoll { .. })
                    || matches!(
                        w.target,
                        EpollTarget::Dyn { ref probe, .. } if probe.has_exact_monotonic_epoch()
                    );
                let is_et = (w.events & EPOLLET) != 0;

                if p.masked == 0 {
                    // Reject stale zero-readiness snapshots taken before a
                    // concurrent `EPOLL_CTL_MOD` or before a newer sibling
                    // waiter already committed a later monotonic epoch (so an
                    // older empty scan can NEVER clear `last_ready_bits` and
                    // cause a duplicate edge on the already-delivered sample
                    // or terminal `POLLHUP`).
                    if w.mod_gen != p.mod_gen {
                        continue;
                    }
                    if is_et {
                        if is_exact_monotonic && !w.et_armed && commit_epoch < w.et_delivered_epoch
                        {
                            continue;
                        }
                        if is_console_rdwr
                            && !w.et_armed
                            && (commit_epoch.wrapping_sub(w.et_delivered_epoch) as i64) < 0
                        {
                            continue;
                        }
                    }
                    if w.last_ready_bits != 0 {
                        w.last_ready_bits = 0;
                    }
                    continue;
                }

                // Re-validate against live state (a sibling thread may have
                // already claimed ONESHOT or this ET edge, or changed events).
                if w.oneshot_disabled {
                    continue;
                }
                let live_masked = mask_epoll_events(w.events, p.masked);
                if live_masked == 0 {
                    continue;
                }
                if is_et {
                    if is_console_rdwr && w.mod_gen != p.mod_gen && !w.et_armed {
                        // Another waiter already claimed the concurrent `MOD`
                        // re-arm; reject this stale-generation probe completely
                        // so it cannot commit stale ready bits or regress the
                        // committed epoch.
                        continue;
                    }
                    if is_exact_monotonic && !w.et_armed && commit_epoch < w.et_delivered_epoch {
                        // A newer exact monotonic snapshot (e.g. a subsequent
                        // sample or terminal `POLLHUP`) was already committed
                        // by a sibling waiter; drop this stale scan cleanly.
                        continue;
                    }
                    let epoch_newer = if is_exact_monotonic {
                        commit_epoch > w.et_delivered_epoch
                    } else if is_console_rdwr {
                        (commit_epoch.wrapping_sub(w.et_delivered_epoch) as i64) > 0
                    } else {
                        commit_epoch != w.et_delivered_epoch
                    };
                    let edge_ready =
                        w.et_armed || epoch_newer || (live_masked & !w.last_ready_bits) != 0;
                    if !edge_ready {
                        continue;
                    }
                }

                w.et_claim_seq = w.et_claim_seq.wrapping_add(1);
                let claim_seq = w.et_claim_seq;
                let rb = RollbackEntry {
                    watch_id: w.watch_id,
                    mod_gen: w.mod_gen,
                    claim_seq,
                    prev_oneshot_disabled: w.oneshot_disabled,
                    prev_et_armed: w.et_armed,
                    prev_et_epoch: w.et_delivered_epoch,
                    prev_last_ready: w.last_ready_bits,
                };
                if let Some(ref mut v) = heap_rb {
                    let _ = v.try_push(rb);
                } else {
                    stack_rb[stack_rb_len] = rb;
                    stack_rb_len += 1;
                }

                if (w.events & EPOLLONESHOT) != 0 {
                    w.oneshot_disabled = true;
                }
                if is_et {
                    let was_armed = w.et_armed;
                    w.et_armed = false;
                    let advance_epoch = if is_exact_monotonic {
                        was_armed || commit_epoch > w.et_delivered_epoch
                    } else if is_console_rdwr {
                        was_armed || (commit_epoch.wrapping_sub(w.et_delivered_epoch) as i64) > 0
                    } else {
                        true
                    };
                    if advance_epoch {
                        w.et_delivered_epoch = commit_epoch;
                    }
                }
                w.last_ready_bits = live_masked;

                out[delivered_count] = ReadyEpollEvent {
                    events: live_masked,
                    data: w.data,
                };
                if (live_masked & EPOLLPRI) != 0 && p.psi_event_gen != 0 {
                    if let EpollTarget::CgroupPsi {
                        cgroup_id,
                        resource,
                        trigger_id,
                    } = w.target
                    {
                        if trigger_id != 0 {
                            if stack_psi_len < stack_psi.len() {
                                stack_psi[stack_psi_len] =
                                    Some((cgroup_id, resource, trigger_id, p.psi_event_gen));
                                stack_psi_len += 1;
                            } else if let Some(ref mut v) = heap_psi {
                                let _ =
                                    v.try_push((cgroup_id, resource, trigger_id, p.psi_event_gen));
                            }
                        }
                    }
                }
                delivered_count += 1;
                next_cursor = (p.idx + 1) % total;
            }

            if delivered_count > 0 && !inner.watches.is_empty() {
                inner.rr_cursor = next_cursor % inner.watches.len();
            }
        }

        if delivered_count == 0 {
            return Ok(0);
        }

        // Phase 3: Run usercopy / commit callback strictly OUTSIDE all locks.
        // On error (e.g., EFAULT), roll back claimed ET/ONESHOT state unless
        // a concurrent `EPOLL_CTL_MOD` already re-armed the watch.
        if let Err(err) = commit_fn(&out[..delivered_count]) {
            let rb_slice: &[RollbackEntry] = match heap_rb.as_ref() {
                Some(v) => v.as_slice(),
                None => &stack_rb[..stack_rb_len],
            };
            let mut restored_any = false;
            {
                let mut inner = self.inner.lock();
                if !inner.closed {
                    for rb in rb_slice {
                        if let Some(w) = inner.watches.get_mut(rb.watch_id) {
                            if w.mod_gen == rb.mod_gen && w.et_claim_seq == rb.claim_seq {
                                w.oneshot_disabled = rb.prev_oneshot_disabled;
                                w.et_armed = rb.prev_et_armed;
                                w.et_delivered_epoch = rb.prev_et_epoch;
                                w.last_ready_bits = rb.prev_last_ready;
                                w.et_claim_seq = w.et_claim_seq.wrapping_add(1);
                                restored_any = true;
                            }
                        }
                    }
                }
            }
            if restored_any {
                self.bump_notify_seq();
                self.wait_q.wake_all();
            }
            return Err(err);
        }

        for (cgroup_id, resource, trigger_id, expected_gen) in
            stack_psi[..stack_psi_len].iter().flatten().copied()
        {
            if let Some(cg) = crate::cgroup::lookup_cgroup(cgroup_id) {
                let _ = cg.consume_psi_trigger_if_gen(resource, trigger_id, expected_gen);
            }
        }
        if let Some(ref extra) = heap_psi {
            for &(cgroup_id, resource, trigger_id, expected_gen) in extra.as_slice() {
                if let Some(cg) = crate::cgroup::lookup_cgroup(cgroup_id) {
                    let _ = cg.consume_psi_trigger_if_gen(resource, trigger_id, expected_gen);
                }
            }
        }

        Ok(delivered_count)
    }

    /// Convenience non-usercopy wrapper used by hosted unit tests.
    pub fn collect_ready_events(
        &self,
        max_events: usize,
        out: &mut [ReadyEpollEvent],
    ) -> Result<usize, SyscallError> {
        self.collect_ready_events_with_commit(max_events, out, |_| Ok(()))
    }

    /// Snapshot the monotonic notification sequence strictly BEFORE scanning
    /// readiness (read-only, never clobbers sibling `epoll_wait` threads).
    /// Direct callers without an [`crate::wait_key::EpollWaiterGuard`] arm the
    /// fail-closed unscoped latch so `notify_wait_key` always advances `notify_seq`.
    #[inline]
    pub fn begin_scan(&self) -> u64 {
        crate::wait_key::note_unscoped_epoll_scan();
        self.notify_seq.load(Ordering::SeqCst)
    }

    /// Snapshot `notify_seq` while the caller holds an active
    /// [`crate::wait_key::EpollWaiterGuard`].
    #[inline]
    pub fn begin_scan_armed(&self, _guard: &crate::wait_key::EpollWaiterGuard) -> u64 {
        self.notify_seq.load(Ordering::SeqCst)
    }

    /// Block waiting for any watched FD to become ready, up to `timeout_ns`.
    /// Pairs with [`begin_scan`] and [`notify_epoll_instance`] via SeqCst
    /// Dekker ordering so neither normal nor `EPOLLEXCLUSIVE` wakes can be lost
    /// even with multiple concurrent `epoll_wait` threads.
    pub fn wait_for_events(&self, scan_seq: u64, timeout_ns: Option<u64>) -> net::WaitOutcome {
        struct WaiterCountGuard<'a>(&'a EpollInstance);
        impl Drop for WaiterCountGuard<'_> {
            fn drop(&mut self) {
                let prev = self.0.waiters_count.fetch_sub(1, Ordering::SeqCst);
                debug_assert!(prev > 0, "EpollInstance waiters_count underflow");
            }
        }

        let _ = self
            .waiters_count
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| c.checked_add(1));
        let _guard = WaiterCountGuard(self);
        // Snapshot the WaitQueue epoch BEFORE the Dekker `notify_seq` check so
        // concurrent `wake_all()` from another CPU cannot be consumed by a
        // sibling waiter before this thread parks in `wait_since`.
        let wait_q_epoch = self.wait_q.wake_epoch();
        // Dekker pair with notify_epoll_instance: if any notification arrived
        // between begin_scan() and waiters_count += 1, return Woken at once.
        if self.notify_seq.load(Ordering::SeqCst) != scan_seq {
            return net::WaitOutcome::Woken;
        }
        self.wait_q.wait_since(wait_q_epoch, timeout_ns)
    }
}

// ============================================================================
// Global Epoll Registry & Graph Validation
// ============================================================================

/// Shared S7 ledger for `epoll` instance quotas (effective host UID,
/// `EPOLL_ROOT_RESERVE_INSTANCES` reserved for initial-`user_ns` host root).
static EPOLL_INSTANCE_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::EpollInstance, HeapClass::SocketObject);

const EPOLL_QUOTA_POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
    EPOLL_MAX_INSTANCES as u64,
    EPOLL_ROOT_RESERVE_INSTANCES as u64,
    EPOLL_MAX_INSTANCES_PER_UID as u64,
);

#[inline]
fn map_epoll_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::EMFILE,
    }
}

#[inline]
fn check_epoll_instance_quota(
    total: usize,
    uid_count: usize,
    host_uid: u32,
) -> Result<(), SyscallError> {
    let principal = ResourcePrincipal::effective_host_uid(host_uid, true);
    ResourceLedger::check_policy_only(
        total as u64,
        uid_count as u64,
        principal,
        1,
        EPOLL_QUOTA_POLICY,
    )
    .map_err(map_epoll_ledger_err)
}

struct RegisteredEpoll {
    inst: Arc<EpollInstance>,
    _quota: LedgerGuard<'static>,
}

struct EpollTable {
    instances: AdmittedMap<u64, RegisteredEpoll>,
}

impl EpollTable {
    const fn new() -> Self {
        Self {
            instances: AdmittedMap::new(HeapClass::SocketObject),
        }
    }

    #[cfg(test)]
    fn uid_count(&self, host_uid: u32) -> usize {
        EPOLL_INSTANCE_LEDGER.owner_used(OwnerKey::EffectiveHostUid(host_uid)) as usize
    }

    fn try_register(
        &mut self,
        id: u64,
        ep: Arc<EpollInstance>,
        principal: ResourcePrincipal,
    ) -> Result<Option<mm::admitted::RetiredAdmittedMapCapacity<u64, RegisteredEpoll>>, SyscallError>
    {
        let prepared = self
            .instances
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let quota = EPOLL_INSTANCE_LEDGER
            .try_reserve(principal, 1, EPOLL_QUOTA_POLICY)
            .map_err(map_epoll_ledger_err)?;
        let retired = if let Some(p) = prepared {
            Some(
                self.instances
                    .install_prepared_deferred(p)
                    .map_err(|_| SyscallError::ENOMEM)?,
            )
        } else {
            None
        };
        self.instances
            .insert_unique_reserved(
                id,
                RegisteredEpoll {
                    inst: ep,
                    _quota: quota,
                },
            )
            .map_err(|_| SyscallError::ENOMEM)?;
        Ok(retired)
    }

    fn unregister(&mut self, id: u64) -> Option<Arc<EpollInstance>> {
        self.instances
            .remove_retaining_capacity(&id)
            .map(|entry| entry.inst)
    }
}

static EPOLL_TABLE: RwLock<EpollTable> = RwLock::new(EpollTable::new());

/// Lock token serializing nested-epoll `EPOLL_CTL_ADD` acyclicity + depth
/// checks with watch insertion so concurrent adds cannot race into a cycle or
/// depth > `EPOLL_MAX_DEPTH`. Scratch vectors are allocated fallibly on demand
/// only for nested-epoll adds, keeping `.bss` at zero bytes even with 4,096
/// live epoll instances.
struct EpollGraphScratch;

impl EpollGraphScratch {
    const fn new() -> Self {
        Self
    }
}

/// Serializes nested-epoll `EPOLL_CTL_ADD` acyclicity + depth checks with
/// watch insertion so concurrent adds cannot race into a cycle or depth > 5.
/// Lock order: `EPOLL_GRAPH_LOCK` -> `EPOLL_TABLE` -> single `EpollInstance::inner`.
static EPOLL_GRAPH_LOCK: Mutex<EpollGraphScratch> = Mutex::new(EpollGraphScratch::new());

static NEXT_EPOLL_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_EPOLL_INSTANCES: AtomicUsize = AtomicUsize::new(0);
static TOTAL_EPOLL_WATCHES: AtomicUsize = AtomicUsize::new(0);
/// Count of active epoll watches targeting a `WaitKey::IoUring(_)`. Allows
/// pure nested-epoll DAG checks to skip the bounded mixed `epoll <-> io_uring`
/// cycle BFS when no epoll instance watches any `io_uring` ring.
static ACTIVE_EPOLL_URING_WATCHES: AtomicUsize = AtomicUsize::new(0);

const EPOLL_RECYCLE_CAP: usize = 4;
static EPOLL_RECYCLE_POOL: Mutex<[Option<(usize, Arc<EpollInstance>)>; EPOLL_RECYCLE_CAP]> =
    Mutex::new([const { None }; EPOLL_RECYCLE_CAP]);
static EPOLL_RECYCLE_RECLAIM_REG: spin::Once<()> = spin::Once::new();

fn drain_all_recycled_epolls() -> usize {
    let mut dropped = [const { None }; EPOLL_RECYCLE_CAP];
    let mut n = 0usize;
    if let Some(mut pool) = EPOLL_RECYCLE_POOL.try_lock() {
        for slot in pool.iter_mut() {
            if let Some((_, a)) = slot.take() {
                dropped[n] = Some(a);
                n += 1;
            }
        }
    }
    drop(dropped);
    n
}

fn drain_recycled_epolls_for_owner(owner_key: usize) -> usize {
    let mut dropped = [const { None }; EPOLL_RECYCLE_CAP];
    let mut n = 0usize;
    let mut pool = EPOLL_RECYCLE_POOL.lock();
    for slot in pool.iter_mut() {
        if slot.as_ref().is_some_and(|(k, _)| *k == owner_key) {
            if let Some((_, a)) = slot.take() {
                dropped[n] = Some(a);
                n += 1;
            }
        }
    }
    drop(pool);
    drop(dropped);
    n
}

#[inline]
fn try_pop_recycled_epoll(id: u64, host_uid: u32) -> Option<Arc<EpollInstance>> {
    let owner_key = mm::heap_admission::current_owner_key();
    if owner_key == 0 {
        return None;
    }
    let mut ep = {
        let mut pool = EPOLL_RECYCLE_POOL.try_lock()?;
        let mut found = None;
        for slot in pool.iter_mut() {
            if slot.as_ref().is_some_and(|(k, _)| *k == owner_key) {
                found = slot.take().map(|(_, a)| a);
                break;
            }
        }
        found?
    };
    if let Some(inst) = Arc::get_mut(&mut ep) {
        inst.id = id;
        inst.quota_host_uid = host_uid;
        *inst.refcount.get_mut() = 1;
        *inst.waiters_count.get_mut() = 0;
        *inst.notify_seq.get_mut() = 0;
        *inst.watch_epoch.get_mut() = 0;
        *inst.nested_wake_gen[0].get_mut() = 0;
        *inst.nested_wake_gen[1].get_mut() = 0;
        inst.dedup.get_mut().reset();
        *inst.dedup_walk_gen.get_mut() = 0;
        *inst.dedup_walk_cur_mult.get_mut() = 0;
        *inst.dedup_walk_next_mult.get_mut() = 0;
        *inst.dedup_walk_total_mult.get_mut() = 0;
        *inst.uring_deferred_cutoff.get_mut() = 0;
        let inner = inst.inner.get_mut();
        inner.closed = false;
        return Some(ep);
    }
    drop(ep);
    None
}

#[inline]
fn recycle_or_drop_epoll(ep: Arc<EpollInstance>) {
    let owner_key = ep._arc_charge.owner_key();
    if owner_key == 0 || Arc::strong_count(&ep) != 1 {
        drop(ep);
        return;
    }
    EPOLL_RECYCLE_RECLAIM_REG.call_once(|| {
        mm::heap_admission::register_cache_reclaim_callback(drain_all_recycled_epolls);
        mm::heap_admission::register_owner_cache_drain_callback(drain_recycled_epolls_for_owner);
    });
    let mut leftover = Some(ep);
    if let Some(mut pool) = EPOLL_RECYCLE_POOL.try_lock() {
        for slot in pool.iter_mut() {
            if slot.is_none() {
                *slot = leftover.take().map(|a| (owner_key, a));
                break;
            }
        }
    }
    drop(leftover);
}

#[cfg(test)]
pub(crate) fn active_epoll_instances_for_test() -> usize {
    ACTIVE_EPOLL_INSTANCES.load(Ordering::Acquire)
}

#[inline]
pub fn has_active_instances() -> bool {
    ACTIVE_EPOLL_INSTANCES.load(Ordering::Acquire) != 0
}

#[inline]
pub fn has_active_watches() -> bool {
    TOTAL_EPOLL_WATCHES.load(Ordering::Acquire) != 0
}

fn alloc_epoll_id() -> Result<u64, SyscallError> {
    NEXT_EPOLL_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::EMFILE)
}

/// Look up a live `EpollInstance` by ID.
pub fn get_epoll_instance(id: u64) -> Option<Arc<EpollInstance>> {
    EPOLL_TABLE
        .read()
        .instances
        .get(&id)
        .map(|entry| Arc::clone(&entry.inst))
}

/// Create and register a new `EpollInstance`, charged against the caller's
/// canonical effective host-UID principal (excluding nested `user_ns` root
/// from `EPOLL_ROOT_RESERVE_INSTANCES`).
pub fn create_epoll_instance() -> Result<Arc<EpollInstance>, SyscallError> {
    create_epoll_instance_for_principal(current_effective_host_principal())
}

/// Create and register a new `EpollInstance` charged against `host_uid`
/// (initial user namespace).
pub(crate) fn create_epoll_instance_for_host_uid(
    host_uid: u32,
) -> Result<Arc<EpollInstance>, SyscallError> {
    create_epoll_instance_for_principal(ResourcePrincipal::effective_host_uid(host_uid, true))
}

/// Create and register a new `EpollInstance` charged against `principal`.
pub(crate) fn create_epoll_instance_for_principal(
    principal: ResourcePrincipal,
) -> Result<Arc<EpollInstance>, SyscallError> {
    let host_uid = principal.host_uid().unwrap_or(UNMAPPED_HOST_UID);
    EPOLL_INSTANCE_LEDGER
        .check_reserve(principal, 1, EPOLL_QUOTA_POLICY)
        .map_err(map_epoll_ledger_err)?;
    let id = alloc_epoll_id()?;
    let ep = match try_pop_recycled_epoll(id, host_uid) {
        Some(recycled) => recycled,
        None => EpollInstance::try_new_arc(id, host_uid)?,
    };

    let retired = {
        let mut table = EPOLL_TABLE.write();
        match table.try_register(id, ep.clone(), principal) {
            Ok(retired) => retired,
            Err(err) => {
                drop(table);
                drop(ep);
                return Err(err);
            }
        }
    };
    drop(retired);
    let _ = ACTIVE_EPOLL_INSTANCES
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    Ok(ep)
}

/// Close and unregister an `EpollInstance` once its FD refcount reaches 0.
pub fn close_epoll_instance(id: u64) {
    // Hold `EPOLL_GRAPH_LOCK` strictly outside `EPOLL_TABLE`, `ep.inner`,
    // `WAIT_KEY_HUB`, and `ep.dedup` so removing `id` from `EPOLL_TABLE`,
    // draining its watches, and subtracting its exact dedup source multiset
    // from all strict ancestor epolls is atomic against concurrent
    // `epoll_ctl_add` / `epoll_ctl_del` / `detach`. Drop `drained_watches`
    // strictly AFTER releasing `EPOLL_GRAPH_LOCK` (to avoid dropping
    // `Arc<IoUringState>` under `EPOLL_GRAPH_LOCK`).
    let drained_watches: Option<WatchSet>;
    let ep = {
        let _graph_guard = EPOLL_GRAPH_LOCK.lock();
        let Some(ep) = ({
            let mut table = EPOLL_TABLE.write();
            let removed = table.unregister(id);
            if removed.is_some() {
                let prev = ACTIVE_EPOLL_INSTANCES.fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev > 0, "ACTIVE_EPOLL_INSTANCES underflow");
            }
            removed
        }) else {
            return;
        };

        if Arc::strong_count(&ep) == 1 && !crate::wait_key::has_active_waiters() {
            let empty_unallocated = {
                let mut inner = ep.inner.lock();
                inner.closed = true;
                inner.watches.is_empty() && inner.watches.capacity() == 0
            };
            if empty_unallocated && !has_active_watches() && ep.dedup.lock().is_empty() {
                drop(_graph_guard);
                recycle_or_drop_epoll(ep);
                return;
            }
        }

        let drained = {
            let mut inner = ep.inner.lock();
            inner.closed = true;
            core::mem::replace(&mut inner.watches, WatchSet::new())
        };
        if !drained.is_empty() {
            TOTAL_EPOLL_WATCHES.fetch_sub(drained.len(), Ordering::AcqRel);
            let uring_removed = drained
                .iter()
                .filter(|w| matches!(w.wait_key, WaitKey::IoUring(_)))
                .count();
            if uring_removed > 0 {
                ACTIVE_EPOLL_URING_WATCHES.fetch_sub(uring_removed, Ordering::AcqRel);
            }
        }

        // Unsubscribe all wait-key entries strictly outside ep.inner lock.
        for w in drained.iter() {
            let exclusive = (w.events & EPOLLEXCLUSIVE) != 0;
            wait_key::unsubscribe_epoll(w.wait_key, id, exclusive);
            if let Some(extra_key) = w.target.secondary_wait_key(w.events) {
                wait_key::unsubscribe_epoll(extra_key, id, exclusive);
            }
        }

        // Subtract all direct + transitive tracked dedup sources held by `ep`
        // from every strict ancestor epoll in a single ancestor graph traversal
        // (even under OOM with multiple source chunks), then reset `ep.dedup`
        // to release any overflow allocation immediately.
        if !ep.dedup.lock().is_empty() {
            dec_dedup_cache_on_graph_locked(&ep, &ep, false);
            ep.dedup.lock().reset();
        }

        drained_watches = Some(drained);
        ep
    };
    drop(drained_watches);

    ep.bump_notify_seq();
    let _ = ep.bump_watch_epoch();
    ep.wait_q.close();
    ep.wait_q.wake_all();
    wait_key::notify_wait_key(WaitKey::Epoll(id));
    detach_watches_for_wait_key(WaitKey::Epoll(id));
    drop(ep);
}

/// Direct reference variant of [`notify_epoll_instance`] used when
/// `wait_key::notify_wait_key` already upgraded a cached `Weak<EpollInstance>`.
///
/// Dekker-paired with [`EpollInstance::wait_for_events`]: `bump_notify_seq()`
/// executes a `SeqCst` RMW BEFORE loading `waiters_count` (`SeqCst`), and
/// `wait_for_events` increments `waiters_count` (`SeqCst`) BEFORE re-checking
/// `notify_seq` (`SeqCst`). Thus when `had_waiter == false`, no thread can be
/// sleeping or about to sleep in `wait_q` without observing the bumped
/// `notify_seq`, so skipping `wait_q.wake_all()` is 100% lost-wakeup-free.
#[cfg(test)]
pub(crate) static TEST_NESTED_EPOLL_BEFORE_PROBE_HOOK: Mutex<Option<fn(u64)>> = Mutex::new(None);

#[inline]
pub(crate) fn notify_epoll_instance_ref_dedup_inner<const TRY: bool>(
    ep: &EpollInstance,
    exclusive: bool,
    source_key: (u8, u64),
    notif_id: u64,
) -> Option<(bool, bool)> {
    let (first_epoch_delivery, first_notify_delivery) = if notif_id == 0 || source_key.0 == 0 {
        let _ = ep.bump_watch_epoch();
        (true, true)
    } else {
        let mut cache = if TRY {
            ep.dedup.try_lock()?
        } else {
            ep.dedup.lock()
        };
        let Some(entry) = cache.find_slot(source_key) else {
            return Some((false, false));
        };
        let first_epoch = entry.epoch_notif < notif_id;
        if first_epoch {
            entry.epoch_notif = notif_id;
            let new_ep = ep.bump_watch_epoch();
            entry.committed_watch_epoch = new_ep;
        }
        let first_notify = entry.notify_notif < notif_id;
        if first_notify {
            entry.notify_notif = notif_id;
        }
        (first_epoch, first_notify)
    };
    let woke = if first_notify_delivery {
        ep.bump_notify_seq();
        let had_waiter = ep.waiters_count.load(Ordering::SeqCst) > 0;
        if had_waiter {
            if exclusive {
                ep.wait_q.wake_one();
            } else {
                ep.wait_q.wake_all();
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    Some((woke, first_epoch_delivery))
}

/// Wake any blocked `epoll_wait` sleepers on `ep` AFTER `ep.watch_epoch` was
/// already bumped atomically with watch publication (never double-bumping
/// `ep.watch_epoch`).
#[inline]
fn notify_epoll_waiters_after_epoch(ep: &EpollInstance, exclusive: bool) {
    ep.bump_notify_seq();
    let had_waiter = ep.waiters_count.load(Ordering::SeqCst) > 0;
    if had_waiter {
        if exclusive {
            ep.wait_q.wake_one();
        } else {
            ep.wait_q.wake_all();
        }
    }
}

#[inline]
pub(crate) fn notify_epoll_instance_ref_dedup(
    ep: &EpollInstance,
    exclusive: bool,
    source_key: (u8, u64),
    notif_id: u64,
) -> (bool, bool) {
    notify_epoll_instance_ref_dedup_inner::<false>(ep, exclusive, source_key, notif_id)
        .unwrap_or((false, false))
}

#[inline]
pub fn notify_epoll_instance_ref(ep: &EpollInstance, exclusive: bool) -> bool {
    notify_epoll_instance_ref_dedup(ep, exclusive, (0, 0), 0).0
}

/// Called by `wait_key::notify_wait_key` to advance `epoll_id`'s monotonic
/// notification sequence and wake its waiters. Returns `true` iff at least one
/// thread was actively waiting on this instance (used by `EPOLLEXCLUSIVE`
/// single-wake arbitration).
pub fn notify_epoll_instance(epoll_id: u64, exclusive: bool) -> bool {
    notify_epoll_instance_with_ref(epoll_id, exclusive).0
}

/// Variant of [`notify_epoll_instance`] that returns the pinned
/// `Arc<EpollInstance>` so callers can atomically publish `uring_deferred_cutoff`
/// without a second fallible `EPOLL_TABLE` lookup.
pub(crate) fn notify_epoll_instance_with_ref(
    epoll_id: u64,
    exclusive: bool,
) -> (bool, Option<Arc<EpollInstance>>) {
    let (ep_opt, woke, _) = notify_epoll_instance_dedup_with_ref(epoll_id, exclusive, (0, 0), 0);
    (woke, ep_opt)
}

/// Blocking epoll notification with per-source `(source_key, notif_id)`
/// deduplication (matching [`try_notify_epoll_instance_dedup`]). Bumps
/// `watch_epoch` atomically under `ep.dedup` when `source_key` has not yet
/// observed `notif_id`, and bumps `notify_seq` before loading `waiters_count`
/// (preserving Dekker wakeup soundness) on the first notification delivery for
/// `(source_key, notif_id)` while suppressing duplicate retries.
pub(crate) fn notify_epoll_instance_dedup_with_ref(
    epoll_id: u64,
    exclusive: bool,
    source_key: (u8, u64),
    notif_id: u64,
) -> (Option<Arc<EpollInstance>>, bool, bool) {
    let Some(ep) = get_epoll_instance(epoll_id) else {
        return (None, false, false);
    };
    let (woke, first_epoch_delivery) =
        notify_epoll_instance_ref_dedup(&ep, exclusive, source_key, notif_id);
    (Some(ep), woke, first_epoch_delivery)
}

/// Return the exact per-instance monotonic watch epoch of `epoll_id`
/// (`u64::MAX` if closed), used by `wait_key::current_epoch(WaitKey::Epoll(_))`
/// and nested `EPOLLET` watches instead of the shared hashed `WAIT_KEY_EPOCHS`
/// array.
#[inline]
pub(crate) fn epoll_instance_watch_epoch(epoll_id: u64) -> u64 {
    get_epoll_instance(epoll_id)
        .map(|ep| ep.watch_epoch.load(Ordering::SeqCst))
        .unwrap_or(u64::MAX)
}

/// Blocking advance of `epoll_id`'s exact per-instance watch epoch (called by
/// `wait_key::notify_wait_key(WaitKey::Epoll(epoll_id))`).
#[inline]
pub(crate) fn bump_epoll_watch_epoch(epoll_id: u64) -> u64 {
    get_epoll_instance(epoll_id)
        .map(|ep| ep.bump_watch_epoch())
        .unwrap_or(u64::MAX)
}

/// Non-blocking advance of `epoll_id`'s exact per-instance watch epoch (called
/// from `try_notify_wait_key` / IRQ-safe paths).
#[inline]
pub(crate) fn try_bump_epoll_watch_epoch(epoll_id: u64) -> Option<u64> {
    let table = EPOLL_TABLE.try_read()?;
    Some(
        table
            .instances
            .get(&epoll_id)
            .map(|e| e.inst.bump_watch_epoch())
            .unwrap_or(u64::MAX),
    )
}

/// Return the exact per-instance monotonic notification sequence of `epoll_id`
/// (`u64::MAX` if closed).
#[inline]
pub(crate) fn epoll_instance_notify_seq(epoll_id: u64) -> u64 {
    get_epoll_instance(epoll_id)
        .map(|ep| ep.notify_seq.load(Ordering::SeqCst))
        .unwrap_or(u64::MAX)
}

/// Non-blocking, zero-allocation counterpart to [`notify_epoll_instance_ref`].
///
/// Returns `None` if waking any waiter on `ep.wait_q` contended on
/// `SOCKET_WAITERS`, `PROCESS_TABLE`, or a waiter PCB so callers preserve
/// their deferred retry obligation.
#[inline]
pub fn try_notify_epoll_instance_ref(ep: &EpollInstance, exclusive: bool) -> Option<bool> {
    ep.bump_notify_seq();
    let had_waiter = ep.waiters_count.load(Ordering::SeqCst) > 0;
    if had_waiter {
        let ok = if exclusive {
            crate::syscall::try_wake_one_socket_waiter(&ep.wait_q)
        } else {
            crate::syscall::try_wake_all_socket_waiters(&ep.wait_q)
        };
        if !ok {
            return None;
        }
        Some(true)
    } else {
        Some(false)
    }
}

/// Non-blocking IRQ-safe variant of [`notify_epoll_instance`] used by
/// `wait_key::try_notify_wait_key`.
///
/// Returns `None` when `EPOLL_TABLE` or any waiter wake lock is contended so
/// callers can re-arm their deferred wake flag instead of spinning or dropping.
pub fn try_notify_epoll_instance(epoll_id: u64, exclusive: bool) -> Option<bool> {
    try_notify_epoll_instance_dedup(epoll_id, exclusive, (0, 0), 0).map(|(_, woke, _)| woke)
}

/// Non-blocking IRQ-safe epoll notification with per-source `(source_key, notif_id)`
/// epoch/waiter deduplication, returning the pinned `Arc<EpollInstance>` so
/// the caller can atomically claim `ep.claim_uring_dedup_inner::<true>(source_key, notif_id)`
/// and set `ep.mark_uring_deferred_pending(pub_cutoff)` directly on `ep` without
/// any second fallible `EPOLL_TABLE.try_read()` lookup.
///
/// Returns `None` on `EPOLL_TABLE` or `ep.dedup` contention; otherwise returns
/// `Some((ep_opt, woke_waiter, first_epoch_delivery))`.
pub(crate) fn try_notify_epoll_instance_dedup(
    epoll_id: u64,
    exclusive: bool,
    source_key: (u8, u64),
    notif_id: u64,
) -> Option<(Option<Arc<EpollInstance>>, bool, bool)> {
    let table = EPOLL_TABLE.try_read()?;
    let Some(ep) = table
        .instances
        .get(&epoll_id)
        .map(|entry| Arc::clone(&entry.inst))
    else {
        return Some((None, false, false));
    };
    drop(table);
    let (woke, first_epoch_delivery) =
        notify_epoll_instance_ref_dedup_inner::<true>(&ep, exclusive, source_key, notif_id)?;
    Some((Some(ep), woke, first_epoch_delivery))
}

/// Record `pub_cutoff` on `EpollInstance::uring_deferred_cutoff` without
/// blocking (used when a softirq/BH notification routes a derived
/// `WaitKey::Epoll` to the deferred `io_uring` hook).
pub(crate) fn try_mark_epoll_uring_deferred_pending(epoll_id: u64, pub_cutoff: u64) -> bool {
    let Some(table) = EPOLL_TABLE.try_read() else {
        return false;
    };
    if let Some(entry) = table.instances.get(&epoll_id) {
        entry.inst.mark_uring_deferred_pending(pub_cutoff);
    }
    true
}

/// Atomically consume the pending deferred `io_uring` derived-wake cutoff on
/// `epoll_id`, returning `0` if none is pending or the max publication-time
/// `URING_POLL_SUB_GEN_SEQ` cutoff published for this epoll.
pub(crate) fn take_epoll_uring_deferred_cutoff(epoll_id: u64) -> u64 {
    let table = EPOLL_TABLE.read();
    let Some(entry) = table.instances.get(&epoll_id) else {
        return 0;
    };
    entry.inst.uring_deferred_cutoff.swap(0, Ordering::AcqRel)
}

/// Mark `epoll_id` as reachable at overflow level parity `parity` for `gen`.
/// Returns `None` only on `TRY` lock contention against `EPOLL_TABLE`,
/// `Some(true)` if the live instance was marked, or `Some(false)` if closed.
pub(crate) fn mark_epoll_nested_wake_gen<const TRY: bool>(
    epoll_id: u64,
    parity: usize,
    gen: u64,
) -> Option<bool> {
    let table = if TRY {
        EPOLL_TABLE.try_read()?
    } else {
        EPOLL_TABLE.read()
    };
    let Some(entry) = table.instances.get(&epoll_id) else {
        return Some(false);
    };
    entry.inst.nested_wake_gen[parity & 1].store(gen, Ordering::Release);
    Some(true)
}

/// Check whether `epoll_id` was marked reachable for overflow level parity
/// `parity` and generation `gen`. Returns `None` only on `TRY` contention.
pub(crate) fn epoll_has_nested_wake_gen<const TRY: bool>(
    epoll_id: u64,
    parity: usize,
    gen: u64,
) -> Option<bool> {
    let table = if TRY {
        EPOLL_TABLE.try_read()?
    } else {
        EPOLL_TABLE.read()
    };
    let Some(entry) = table.instances.get(&epoll_id) else {
        return Some(false);
    };
    Some(entry.inst.nested_wake_gen[parity & 1].load(Ordering::Acquire) == gen)
}

/// Hard bound on reachable nested-epoll edges inspected during a single
/// cycle/depth check, preventing dense bipartite subgraphs reachable from the
/// involved instances from consuming unbounded scratch memory. Unrelated
/// tenants' epoll instances are never visited or counted (#442 `kc-events-tty-5`).
const EPOLL_GRAPH_MAX_EDGES: usize = 16_384;

#[cfg(test)]
static EPOLL_GRAPH_CHECK_VISITS: AtomicUsize = AtomicUsize::new(0);

/// Verify that adding `parent_id -> child_id` creates neither a cycle nor a
/// chain deeper than [`EPOLL_MAX_DEPTH`] (caller holds `EPOLL_GRAPH_LOCK`).
///
/// Walks ONLY the subgraph reachable downward from `child_id` (via outgoing
/// `EpollTarget::Epoll` watches in stack batches) and upward from `parent_id`
/// (via `WAIT_KEY_HUB` reverse subscribers for `WaitKey::Epoll(_)`), never
/// scanning unrelated epoll instances or allocating while holding any
/// `EpollInstance::inner` lock (#442 `kc-events-tty-5`).
#[inline(never)]
fn check_nested_epoll_acyclic_and_depth(
    _scratch: &mut EpollGraphScratch,
    parent_id: u64,
    child_id: u64,
) -> Result<(), SyscallError> {
    if parent_id == child_id {
        return Err(SyscallError::EINVAL);
    }

    let mut visited_edges = 0usize;

    // 1. Exact longest downward edge distance from `child_id`, walking ONLY
    //    descendants reachable from `child_id` and rejecting any path back to
    //    `parent_id` (cycle) or exceeding `EPOLL_MAX_DEPTH` edges once
    //    `parent_id -> child_id` is added.
    let mut max_down_edges = 0usize;
    {
        // Map epoll_id -> (best_edge_dist, last_queued_round).
        let mut down_dist: AdmittedMap<u64, (u8, u8)> = AdmittedMap::new(HeapClass::BlockingIo);
        down_dist
            .try_insert(child_id, (0, 0))
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut frontier: AdmittedVec<u64> = AdmittedVec::new(HeapClass::BlockingIo);
        frontier
            .try_push(child_id)
            .map_err(|_| SyscallError::ENOMEM)?;

        for round in 0..=EPOLL_MAX_DEPTH {
            let next_round_tag = (round as u8).saturating_add(1);
            let mut next_frontier: AdmittedVec<u64> = AdmittedVec::new(HeapClass::BlockingIo);

            for &cur_id in frontier.as_slice() {
                let cur_d = down_dist.get(&cur_id).map(|&(d, _)| d).unwrap_or(0);
                let Some(cur_ep) = get_epoll_instance(cur_id) else {
                    continue;
                };
                #[cfg(test)]
                // lint-fetch-add: allow (test-only graph-check visit counter)
                EPOLL_GRAPH_CHECK_VISITS.fetch_add(1, Ordering::Relaxed);

                // Scan outgoing nested-epoll watches in fixed stack batches so
                // we never allocate while holding `cur_ep.inner.lock()`.
                let mut last_watch_id: Option<WatchId> = None;
                loop {
                    let mut child_ids = [0u64; 32];
                    let mut child_cnt = 0usize;
                    let mut more = false;
                    {
                        let inner = cur_ep.inner.lock();
                        if inner.closed {
                            break;
                        }
                        for w in inner.watches.iter_after(last_watch_id) {
                            if let EpollTarget::Epoll { epoll_id: sub_id } = w.target {
                                if child_cnt == child_ids.len() {
                                    more = true;
                                    break;
                                }
                                last_watch_id = Some(w.watch_id);
                                if !child_ids[..child_cnt].contains(&sub_id) {
                                    child_ids[child_cnt] = sub_id;
                                    child_cnt += 1;
                                }
                            } else {
                                last_watch_id = Some(w.watch_id);
                            }
                        }
                    }

                    for &sub_id in &child_ids[..child_cnt] {
                        visited_edges += 1;
                        if visited_edges > EPOLL_GRAPH_MAX_EDGES {
                            return Err(SyscallError::ENOMEM);
                        }
                        if sub_id == parent_id {
                            return Err(SyscallError::ELOOP);
                        }
                        let cand = cur_d.saturating_add(1);
                        if (cand as usize) + 1 > EPOLL_MAX_DEPTH {
                            return Err(SyscallError::ELOOP);
                        }
                        if let Some((best, q_round)) = down_dist.get_mut(&sub_id) {
                            if cand > *best {
                                *best = cand;
                                if (cand as usize) > max_down_edges {
                                    max_down_edges = cand as usize;
                                }
                                if *q_round != next_round_tag {
                                    *q_round = next_round_tag;
                                    next_frontier
                                        .try_push(sub_id)
                                        .map_err(|_| SyscallError::ENOMEM)?;
                                }
                            }
                        } else {
                            if (cand as usize) > max_down_edges {
                                max_down_edges = cand as usize;
                            }
                            down_dist
                                .try_insert(sub_id, (cand, next_round_tag))
                                .map_err(|_| SyscallError::ENOMEM)?;
                            next_frontier
                                .try_push(sub_id)
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                    }

                    if !more {
                        break;
                    }
                }
            }

            if next_frontier.is_empty() {
                break;
            }
            if round == EPOLL_MAX_DEPTH {
                return Err(SyscallError::ELOOP);
            }
            frontier = next_frontier;
        }
    }

    // 2. Exact longest upward edge distance from `parent_id`, walking ONLY
    //    live ancestors subscribed to `WaitKey::Epoll(_)` so
    //    `up_edges + 1 + max_down_edges <= EPOLL_MAX_DEPTH`.
    if !NESTED_EPOLL_USED.load(Ordering::Acquire) {
        return Ok(());
    }
    {
        let mut up_dist: AdmittedMap<u64, (u8, u8)> = AdmittedMap::new(HeapClass::BlockingIo);
        up_dist
            .try_insert(parent_id, (0, 0))
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut frontier: AdmittedVec<u64> = AdmittedVec::new(HeapClass::BlockingIo);
        frontier
            .try_push(parent_id)
            .map_err(|_| SyscallError::ENOMEM)?;

        for round in 0..=EPOLL_MAX_DEPTH {
            let next_round_tag = (round as u8).saturating_add(1);
            let mut next_frontier: AdmittedVec<u64> = AdmittedVec::new(HeapClass::BlockingIo);

            for &cur_id in frontier.as_slice() {
                let cur_d = up_dist.get(&cur_id).map(|&(d, _)| d).unwrap_or(0);
                #[cfg(test)]
                // lint-fetch-add: allow (test-only graph-check visit counter)
                EPOLL_GRAPH_CHECK_VISITS.fetch_add(1, Ordering::Relaxed);

                let mut cb_err: Option<SyscallError> = None;
                wait_key::for_each_subscribed_epoll(WaitKey::Epoll(cur_id), |anc_id, anc_opt| {
                    if cb_err.is_some() || anc_id == cur_id {
                        return;
                    }
                    let Some(anc_ep) = anc_opt.or_else(|| get_epoll_instance(anc_id)) else {
                        return;
                    };
                    let has_edge = {
                        let inner = anc_ep.inner.lock();
                        !inner.closed
                            && inner.watches.iter().any(|w| {
                                matches!(
                                    w.target,
                                    EpollTarget::Epoll { epoll_id } if epoll_id == cur_id
                                )
                            })
                    };
                    if !has_edge {
                        return;
                    }
                    visited_edges += 1;
                    if visited_edges > EPOLL_GRAPH_MAX_EDGES {
                        cb_err = Some(SyscallError::ENOMEM);
                        return;
                    }
                    if anc_id == child_id {
                        cb_err = Some(SyscallError::ELOOP);
                        return;
                    }
                    let cand = cur_d.saturating_add(1);
                    if (cand as usize) + 1 + max_down_edges > EPOLL_MAX_DEPTH {
                        cb_err = Some(SyscallError::ELOOP);
                        return;
                    }
                    if let Some((best, q_round)) = up_dist.get_mut(&anc_id) {
                        if cand > *best {
                            *best = cand;
                            if *q_round != next_round_tag {
                                *q_round = next_round_tag;
                                if next_frontier.try_push(anc_id).is_err() {
                                    cb_err = Some(SyscallError::ENOMEM);
                                }
                            }
                        }
                    } else if up_dist.try_insert(anc_id, (cand, next_round_tag)).is_err()
                        || next_frontier.try_push(anc_id).is_err()
                    {
                        cb_err = Some(SyscallError::ENOMEM);
                    }
                });
                if let Some(err) = cb_err {
                    return Err(err);
                }
            }

            if next_frontier.is_empty() {
                break;
            }
            if round == EPOLL_MAX_DEPTH {
                return Err(SyscallError::ELOOP);
            }
            frontier = next_frontier;
        }
    }

    Ok(())
}

#[cfg(test)]
pub(crate) static FORCE_EPOLL_PROBE_ENOMEM: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Monotonic latch set once any nested `epoll` watch (`EpollTarget::Epoll`) is
/// ever added, letting non-nested `epoll_ctl(ADD/MOD)` skip global `WAIT_KEY_HUB`
/// notifications for `WaitKey::Epoll(ep.id)`.
static NESTED_EPOLL_USED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Serialize mixed `epoll` <-> `io_uring` poll-graph edge additions under the
/// canonical `EPOLL_GRAPH_LOCK` (strictly outside `EpollInstance::inner`,
/// `IO_URING_RING_POLL_LOCK`, and `IoUringState::async_reqs`).
pub(crate) fn with_epoll_graph_lock<R>(f: impl FnOnce() -> R) -> R {
    let _g = EPOLL_GRAPH_LOCK.lock();
    f()
}

/// Collect direct nested `WaitKey::Epoll` and `WaitKey::IoUring` neighbors
/// watched by `epoll_id` into `out` (zero heap allocation). Returns
/// `Ok(count)` on success or `Err(())` (fail-closed) if `out` saturates.
pub(crate) fn collect_epoll_graph_neighbors(
    epoll_id: u64,
    out: &mut [WaitKey],
) -> Result<usize, ()> {
    let Some(ep) = get_epoll_instance(epoll_id) else {
        return Ok(0);
    };
    let inner = ep.inner.lock();
    let mut n = 0usize;
    for w in inner.watches.iter() {
        let edge = match w.target {
            EpollTarget::Epoll { epoll_id: child } => Some(WaitKey::Epoll(child)),
            _ => match w.wait_key {
                WaitKey::IoUring(rid) => Some(WaitKey::IoUring(rid)),
                _ => None,
            },
        };
        if let Some(wk) = edge {
            if out[..n].contains(&wk) {
                continue;
            }
            if n >= out.len() {
                return Err(());
            }
            out[n] = wk;
            n += 1;
        }
    }
    Ok(n)
}

/// Collect all live ancestor epolls of `root_ep` together with their exact
/// directed path multiplicity to `root_ep` (caller holds `EPOLL_GRAPH_LOCK`).
fn collect_epoll_ancestors_with_mult_locked(
    root_ep: &Arc<EpollInstance>,
    include_self: bool,
) -> Result<AdmittedVec<(Arc<EpollInstance>, u32)>, SyscallError> {
    let mut total: AdmittedVec<(Arc<EpollInstance>, u32)> = AdmittedVec::new(HeapClass::BlockingIo);
    if include_self {
        total
            .try_push((Arc::clone(root_ep), 1))
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    if !NESTED_EPOLL_USED.load(Ordering::Acquire) {
        return Ok(total);
    }
    let mut frontier: AdmittedVec<(u64, u32)> = AdmittedVec::new(HeapClass::BlockingIo);
    frontier
        .try_push((root_ep.id, 1))
        .map_err(|_| SyscallError::ENOMEM)?;
    for _round in 0..EPOLL_MAX_DEPTH {
        let mut next_frontier: AdmittedVec<(u64, u32)> = AdmittedVec::new(HeapClass::BlockingIo);
        let mut oom = false;
        for &(cur_id, cur_mult) in frontier.as_slice() {
            let cur_key = WaitKey::Epoll(cur_id);
            wait_key::for_each_subscribed_epoll(cur_key, |parent_id, parent_opt| {
                if oom || parent_id == cur_id {
                    return;
                }
                let Some(parent_ep) = parent_opt.or_else(|| get_epoll_instance(parent_id)) else {
                    return;
                };
                let edge_mult = {
                    let inner = parent_ep.inner.lock();
                    if inner.closed {
                        0u32
                    } else {
                        inner
                            .watches
                            .iter()
                            .filter(|w| w.wait_key == cur_key)
                            .count()
                            .min(u32::MAX as usize) as u32
                    }
                };
                if edge_mult == 0 {
                    return;
                }
                let Some(added_mult) = cur_mult.checked_mul(edge_mult) else {
                    oom = true;
                    return;
                };
                if let Some(slot) = next_frontier
                    .as_mut_slice()
                    .iter_mut()
                    .find(|(id, _)| *id == parent_id)
                {
                    match slot.1.checked_add(added_mult) {
                        Some(v) => slot.1 = v,
                        None => {
                            oom = true;
                            return;
                        }
                    }
                } else if next_frontier.try_push((parent_id, added_mult)).is_err() {
                    oom = true;
                    return;
                }
                if let Some(slot) = total
                    .as_mut_slice()
                    .iter_mut()
                    .find(|(ep, _)| ep.id == parent_id)
                {
                    match slot.1.checked_add(added_mult) {
                        Some(v) => slot.1 = v,
                        None => {
                            oom = true;
                        }
                    }
                } else if total.try_push((parent_ep, added_mult)).is_err() {
                    oom = true;
                }
            });
            if oom {
                return Err(SyscallError::ENOMEM);
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        frontier = next_frontier;
    }
    Ok(total)
}

static EPOLL_DEDUP_WALK_GEN: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
pub(crate) static FORCE_DEDUP_ANCESTOR_OOM: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static DEDUP_OOM_FALLBACK_VISITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DEDUP_OOM_FALLBACK_EDGE_LOOKUPS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DEDUP_ADD_SUBTREE_VISITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DEDUP_ADD_SUBTREE_EDGE_LOOKUPS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DEDUP_ADD_SUBTREE_WATCH_SCANS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static TEST_EPOLL_CTL_ADD_AFTER_INSERT_HOOK: Mutex<Option<fn(u64)>> = Mutex::new(None);

/// Bounded, non-recursive, strictly zero-allocation level-by-level DAG
/// multiplicity aggregation fallback used ONLY if heap admission fails during
/// watch deletion / detachment / close (caller holds `EPOLL_GRAPH_LOCK`).
///
/// Performs ONE graph walk across all `EPOLL_MAX_DEPTH` levels accumulating
/// exact total path multiplicity into `dedup_walk_total_mult`, then invokes
/// `apply(ancestor, total_mult)` strictly once per reachable ancestor (even
/// when a closed/removed child holds many source chunks).
///
/// Exact complexity:
/// - Ancestor multiplicity walk: `O(EPOLL_MAX_DEPTH * (V + E * log V))`
///   (ordered-map `AdmittedMap::get` child lookup per nested edge, strictly one
///   walk regardless of the removed source count `S`).
/// - Per-ancestor decrement pass: `O(A * S * D)` where `A <= V` is the count
///   of reachable ancestors, `S` is the number of removed tracked sources, and
///   `D` is the ancestor's active dedup entry count, with `allow_shrink = false`
///   so literally zero heap allocations occur under `EPOLL_GRAPH_LOCK`.
fn dec_dedup_ancestors_zero_alloc_fallback(
    root_ep: &Arc<EpollInstance>,
    mut apply: impl FnMut(&EpollInstance, u32),
) {
    use core::ops::Bound;

    let gen = EPOLL_DEDUP_WALK_GEN
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.wrapping_add(1).max(1))
        })
        .unwrap_or(1);

    root_ep.dedup_walk_gen.store(gen, Ordering::Relaxed);
    root_ep.dedup_walk_cur_mult.store(1, Ordering::Relaxed);
    root_ep.dedup_walk_next_mult.store(0, Ordering::Relaxed);
    root_ep.dedup_walk_total_mult.store(0, Ordering::Relaxed);

    // Phase 1: Single level-by-level DAG walk computing exact total path
    // multiplicity into each reachable strict ancestor's `dedup_walk_total_mult`.
    for _round in 0..EPOLL_MAX_DEPTH {
        let mut any_next = false;
        let table = EPOLL_TABLE.read();
        for (_, entry) in table.instances.iter() {
            #[cfg(test)]
            // lint-fetch-add: allow (test-only visit counter)
            DEDUP_OOM_FALLBACK_VISITS.fetch_add(1, Ordering::Relaxed);
            let parent_ep = &entry.inst;
            let added_mult = {
                let inner = parent_ep.inner.lock();
                if inner.closed {
                    0u32
                } else {
                    let mut sum = 0u32;
                    for w in inner.watches.iter() {
                        if let EpollTarget::Epoll { epoll_id: child_id } = w.target {
                            #[cfg(test)]
                            // lint-fetch-add: allow (test-only edge-lookup counter)
                            DEDUP_OOM_FALLBACK_EDGE_LOOKUPS.fetch_add(1, Ordering::Relaxed);
                            let child_mult = if child_id == root_ep.id {
                                if root_ep.dedup_walk_gen.load(Ordering::Relaxed) == gen {
                                    root_ep.dedup_walk_cur_mult.load(Ordering::Relaxed)
                                } else {
                                    0
                                }
                            } else if let Some(child_entry) = table.instances.get(&child_id) {
                                if child_entry.inst.dedup_walk_gen.load(Ordering::Relaxed) == gen {
                                    child_entry.inst.dedup_walk_cur_mult.load(Ordering::Relaxed)
                                } else {
                                    0
                                }
                            } else {
                                0
                            };
                            sum = sum.saturating_add(child_mult);
                        }
                    }
                    sum
                }
            };
            if added_mult > 0 {
                if parent_ep.dedup_walk_gen.load(Ordering::Relaxed) != gen {
                    parent_ep.dedup_walk_cur_mult.store(0, Ordering::Relaxed);
                    parent_ep
                        .dedup_walk_next_mult
                        .store(added_mult, Ordering::Relaxed);
                    parent_ep
                        .dedup_walk_total_mult
                        .store(added_mult, Ordering::Relaxed);
                    parent_ep.dedup_walk_gen.store(gen, Ordering::Relaxed);
                } else {
                    let prev_next = parent_ep.dedup_walk_next_mult.load(Ordering::Relaxed);
                    parent_ep
                        .dedup_walk_next_mult
                        .store(prev_next.saturating_add(added_mult), Ordering::Relaxed);
                    let prev_tot = parent_ep.dedup_walk_total_mult.load(Ordering::Relaxed);
                    parent_ep
                        .dedup_walk_total_mult
                        .store(prev_tot.saturating_add(added_mult), Ordering::Relaxed);
                }
                any_next = true;
            }
        }
        if !any_next {
            break;
        }
        // Promote `next_mult -> cur_mult` for all marked instances (zero alloc).
        if root_ep.dedup_walk_gen.load(Ordering::Relaxed) == gen {
            let next = root_ep.dedup_walk_next_mult.swap(0, Ordering::Relaxed);
            root_ep.dedup_walk_cur_mult.store(next, Ordering::Relaxed);
        }
        for (_, entry) in table.instances.iter() {
            let inst = &entry.inst;
            if inst.dedup_walk_gen.load(Ordering::Relaxed) == gen {
                let next = inst.dedup_walk_next_mult.swap(0, Ordering::Relaxed);
                inst.dedup_walk_cur_mult.store(next, Ordering::Relaxed);
            }
        }
    }

    // Phase 2: Invoke `apply` strictly once per reachable strict ancestor in
    // fixed-size stack batches (outside `EPOLL_TABLE.read()`).
    const BATCH: usize = 32;
    let mut cursor: Option<u64> = None;
    loop {
        let mut batch: [Option<(u64, Arc<EpollInstance>, u32)>; BATCH] = [const { None }; BATCH];
        let mut n = 0usize;
        {
            let table = EPOLL_TABLE.read();
            let start = match cursor {
                None => Bound::Unbounded,
                Some(prev) => Bound::Excluded(prev),
            };
            for (&parent_id, entry) in table.instances.range((start, Bound::Unbounded)) {
                cursor = Some(parent_id);
                let parent_ep = &entry.inst;
                if parent_ep.dedup_walk_gen.load(Ordering::Relaxed) == gen {
                    let total_mult = parent_ep.dedup_walk_total_mult.load(Ordering::Relaxed);
                    if total_mult > 0 {
                        batch[n] = Some((parent_id, Arc::clone(parent_ep), total_mult));
                        n += 1;
                        if n == BATCH {
                            break;
                        }
                    }
                }
            }
        }
        for slot in batch.iter_mut().take(n) {
            if let Some((_, parent_ep, total_mult)) = slot.take() {
                apply(&parent_ep, total_mult);
            }
        }
        if n < BATCH {
            break;
        }
    }
}

/// Decrement all sources from `src_owner.dedup` on `target_ep.dedup` scaled by
/// `mult`, copying in 16-entry stack chunks so two `dedup` locks are never held
/// simultaneously and zero heap allocation occurs.
fn dec_dedup_from_owner_into_target(
    src_owner: &EpollInstance,
    target_ep: &EpollInstance,
    mult: u32,
    allow_shrink: bool,
) {
    let mut idx = 0usize;
    let mut chunk = [((0u8, 0u64), 0u32); 16];
    loop {
        let (written, next_idx) = src_owner
            .dedup
            .lock()
            .snapshot_sources_chunk(idx, &mut chunk);
        if written == 0 {
            break;
        }
        {
            let mut cache = target_ep.dedup.lock();
            for &(src_key, src_rc) in &chunk[..written] {
                cache.dec_ref(src_key, src_rc.saturating_mul(mult), allow_shrink);
            }
        }
        idx = next_idx;
    }
}

/// Infallibly decrement every source currently held in `src_owner.dedup` across
/// `root_ep` (if `include_self`) and all its live strict ancestor epolls using
/// strictly ONE ancestor graph traversal even under OOM (caller holds
/// `EPOLL_GRAPH_LOCK`).
fn dec_dedup_cache_on_graph_locked(
    root_ep: &Arc<EpollInstance>,
    src_owner: &EpollInstance,
    include_self: bool,
) {
    if !NESTED_EPOLL_USED.load(Ordering::Acquire) {
        if include_self {
            dec_dedup_from_owner_into_target(src_owner, root_ep, 1, true);
        }
        return;
    }
    #[cfg(test)]
    let force_oom = FORCE_DEDUP_ANCESTOR_OOM.load(Ordering::Acquire);
    #[cfg(not(test))]
    let force_oom = false;

    let anc_res = if force_oom {
        Err(SyscallError::ENOMEM)
    } else {
        collect_epoll_ancestors_with_mult_locked(root_ep, include_self)
    };
    match anc_res {
        Ok(ancestors) => {
            for (anc_ep, mult) in ancestors.as_slice() {
                dec_dedup_from_owner_into_target(src_owner, anc_ep, *mult, true);
            }
        }
        Err(_) => {
            if include_self {
                dec_dedup_from_owner_into_target(src_owner, root_ep, 1, false);
            }
            dec_dedup_ancestors_zero_alloc_fallback(root_ep, |anc_ep, mult| {
                dec_dedup_from_owner_into_target(src_owner, anc_ep, mult, false);
            });
        }
    }
}

/// Infallibly decrement `sources` across `root_ep` (if `include_self`) and all
/// its live ancestor epolls (caller holds `EPOLL_GRAPH_LOCK`).
fn dec_dedup_sources_on_graph_locked(
    root_ep: &Arc<EpollInstance>,
    include_self: bool,
    sources: &[((u8, u64), u32)],
) {
    if sources.is_empty() {
        return;
    }
    if !NESTED_EPOLL_USED.load(Ordering::Acquire) {
        if include_self {
            let mut cache = root_ep.dedup.lock();
            for &(src_key, src_rc) in sources {
                cache.dec_ref(src_key, src_rc, true);
            }
        }
        return;
    }
    #[cfg(test)]
    let force_oom = FORCE_DEDUP_ANCESTOR_OOM.load(Ordering::Acquire);
    #[cfg(not(test))]
    let force_oom = false;

    let anc_res = if force_oom {
        Err(SyscallError::ENOMEM)
    } else {
        collect_epoll_ancestors_with_mult_locked(root_ep, include_self)
    };
    match anc_res {
        Ok(ancestors) => {
            for (anc_ep, mult) in ancestors.as_slice() {
                let mut cache = anc_ep.dedup.lock();
                for &(src_key, src_rc) in sources {
                    cache.dec_ref(src_key, src_rc.saturating_mul(*mult), true);
                }
            }
        }
        Err(_) => {
            if include_self {
                let mut cache = root_ep.dedup.lock();
                for &(src_key, src_rc) in sources {
                    cache.dec_ref(src_key, src_rc, false);
                }
            }
            dec_dedup_ancestors_zero_alloc_fallback(root_ep, |anc_ep, mult| {
                let mut cache = anc_ep.dedup.lock();
                for &(src_key, src_rc) in sources {
                    cache.dec_ref(src_key, src_rc.saturating_mul(mult), false);
                }
            });
        }
    }
}

/// Decrement dedup refcounts for a single removed tracked source or nested
/// `Epoll` watch on `ep` and all its ancestors (caller holds `EPOLL_GRAPH_LOCK`).
fn dec_dedup_for_removed_watch_locked(ep: &Arc<EpollInstance>, wait_key: WaitKey) {
    if tracks_dedup_key(wait_key) {
        dec_dedup_sources_on_graph_locked(ep, true, &[(wait_key.encode_tag_id(), 1)]);
    } else if let WaitKey::Epoll(child_id) = wait_key {
        if let Some(child_ep) = get_epoll_instance(child_id) {
            if !child_ep.dedup.lock().is_empty() {
                dec_dedup_cache_on_graph_locked(ep, &child_ep, true);
            }
        }
    }
}

/// Resolve authoritative seqlock-coherent terminal retirement watermarks
/// (`term_notif != 0`) for ALL unresolved `WaitKey::PerfEvent(_)` entries in
/// `child_sources` using ONE visited-deduplicated BFS over `child_ep`'s
/// reachable epoll DAG (caller holds `EPOLL_GRAPH_LOCK`; locks at most one
/// `inner` at a time and never acquires `EPOLL_TABLE` while holding `inner`).
///
/// Exact complexity:
/// `O(S log S + V_sub + W_sub + W_perf * log S + E_sub * log V)`
/// where `S` is `child_sources.len()`, `V_sub` / `E_sub` are unique reachable
/// epoll vertices and nested edges, `W_sub` is total watches across `V_sub`,
/// `W_perf` is perf watches across `V_sub`. A full batch resumes after a
/// nested watch, which cannot be removed while `EPOLL_GRAPH_LOCK` is held.
/// No earlier watches are rescanned, even if unrelated slots are reused.
fn resolve_subtree_perf_terminal_notifs(
    child_ep: &Arc<EpollInstance>,
    child_sources: &mut [((u8, u64), u32, u64)],
) -> Result<(), SyscallError> {
    let perf_tag = WaitKey::PerfEvent(0).encode_tag_id().0;
    let mut unresolved = child_sources
        .iter()
        .filter(|&&(src_key, _, term_notif)| src_key.0 == perf_tag && term_notif == 0)
        .count();
    if unresolved == 0 {
        return Ok(());
    }

    child_sources.sort_unstable_by_key(|e| e.0);

    let gen = EPOLL_DEDUP_WALK_GEN
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.wrapping_add(1).max(1))
        })
        .unwrap_or(1);

    let mut queue: AdmittedVec<Arc<EpollInstance>> = AdmittedVec::new(HeapClass::BlockingIo);
    child_ep.dedup_walk_gen.store(gen, Ordering::Relaxed);
    queue
        .try_push(Arc::clone(child_ep))
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut head = 0usize;
    while head < queue.len() && unresolved > 0 {
        let cur_ep = Arc::clone(&queue.as_slice()[head]);
        head += 1;

        #[cfg(test)]
        // lint-fetch-add: allow (test-only visited-node counter)
        DEDUP_ADD_SUBTREE_VISITS.fetch_add(1, Ordering::Relaxed);

        let mut last_watch_id = None;
        loop {
            let mut child_ids = [0u64; 32];
            let mut child_cnt = 0usize;
            let mut more = false;
            {
                let inner = cur_ep.inner.lock();
                if inner.closed {
                    break;
                }
                for w in inner.watches.iter_after(last_watch_id) {
                    #[cfg(test)]
                    // lint-fetch-add: allow (test-only total watch scan counter)
                    DEDUP_ADD_SUBTREE_WATCH_SCANS.fetch_add(1, Ordering::Relaxed);
                    last_watch_id = Some(w.watch_id);
                    if let WaitKey::PerfEvent(event_id) = w.wait_key {
                        if let Ok(pos) =
                            child_sources.binary_search_by_key(&(perf_tag, event_id), |e| e.0)
                        {
                            if child_sources[pos].2 == 0 {
                                if let EpollTarget::Dyn { ref probe, .. } = w.target {
                                    if let Some((_, term_notif)) = probe.terminal_retire_snapshot()
                                    {
                                        if term_notif != 0 {
                                            child_sources[pos].2 = term_notif;
                                            unresolved -= 1;
                                            if unresolved == 0 {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if let EpollTarget::Epoll { epoll_id: cid } = w.target {
                        #[cfg(test)]
                        // lint-fetch-add: allow (test-only edge-lookup counter)
                        DEDUP_ADD_SUBTREE_EDGE_LOOKUPS.fetch_add(1, Ordering::Relaxed);
                        child_ids[child_cnt] = cid;
                        child_cnt += 1;
                        if child_cnt == child_ids.len() {
                            more = true;
                            break;
                        }
                    }
                }
            }
            if unresolved == 0 {
                break;
            }
            for &cid in &child_ids[..child_cnt] {
                if let Some(next_ep) = get_epoll_instance(cid) {
                    if next_ep.dedup_walk_gen.load(Ordering::Relaxed) != gen {
                        next_ep.dedup_walk_gen.store(gen, Ordering::Relaxed);
                        queue.try_push(next_ep).map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
            }
            if !more {
                break;
            }
        }
    }
    Ok(())
}

/// Add a new watch `(fd, wait_key)` to `ep` (`EPOLL_CTL_ADD`).
pub fn epoll_ctl_add(
    ep: &Arc<EpollInstance>,
    fd: i32,
    wait_key: WaitKey,
    owner_tgid: ProcessId,
    target: EpollTarget,
    raw_events: u32,
    data: u64,
) -> Result<(), SyscallError> {
    let exclusive = (raw_events & EPOLLEXCLUSIVE) != 0;
    let is_nested_epoll = matches!(target, EpollTarget::Epoll { .. });
    let is_uring_target = matches!(wait_key, WaitKey::IoUring(_));
    let is_perf_target = matches!(wait_key, WaitKey::PerfEvent(_));
    let is_dedup_target = tracks_dedup_key(wait_key);

    if exclusive {
        if is_nested_epoll
            || (raw_events & EPOLLONESHOT) != 0
            || (raw_events & !EPOLLEXCLUSIVE_ALLOWED_BITS) != 0
        {
            return Err(SyscallError::EINVAL);
        }
    }

    // Declare ring pins and failed-insert watch drop slots STRICTLY BEFORE
    // acquiring `EPOLL_GRAPH_LOCK` so Rust's reverse drop order ALWAYS releases
    // `EPOLL_GRAPH_LOCK` before any `Arc<IoUringState>` (whose `Drop` can call
    // `kthread_stop()` / `cancel_work_sync()`) is dropped, including on early
    // error returns (`ELOOP`, `ENOMEM`, `EEXIST`, `EBADF`).
    let mut ring_pins = crate::syscall::uring_security::MixedGraphRingPins::new();
    let mut dropped_watch: Option<EpollWatch> = None;

    let mut graph_guard = if is_nested_epoll || is_uring_target || is_dedup_target {
        Some(EPOLL_GRAPH_LOCK.lock())
    } else {
        None
    };

    let mut pinned_child_ep: Option<Arc<EpollInstance>> = None;
    if let EpollTarget::Epoll { epoll_id: child_id } = target {
        // Validate and pin the child epoll STRICTLY while holding
        // `EPOLL_GRAPH_LOCK` so a concurrent `close_epoll_instance(child_id)`
        // cannot race past admission and leave a dead watch in `ep`.
        let child_ep = get_epoll_instance(child_id).ok_or(SyscallError::EBADF)?;
        if child_ep.inner.lock().closed {
            return Err(SyscallError::EBADF);
        }
        let scratch = graph_guard
            .as_deref_mut()
            .expect("EPOLL_GRAPH_LOCK held for nested epoll");
        check_nested_epoll_acyclic_and_depth(scratch, ep.id, child_id)?;
        if ACTIVE_EPOLL_URING_WATCHES.load(Ordering::Acquire) != 0
            && wait_key::has_active_io_uring_polls()
            && crate::syscall::uring_security::mixed_graph_reaches(
                WaitKey::Epoll(child_id),
                WaitKey::Epoll(ep.id),
                &mut ring_pins,
            )
        {
            return Err(SyscallError::ELOOP);
        }
        NESTED_EPOLL_USED.store(true, Ordering::Release);
        pinned_child_ep = Some(child_ep);
    } else if let WaitKey::IoUring(ring_id) = wait_key {
        if wait_key::has_active_io_uring_polls()
            && crate::syscall::uring_security::mixed_graph_reaches(
                WaitKey::IoUring(ring_id),
                WaitKey::Epoll(ep.id),
                &mut ring_pins,
            )
        {
            return Err(SyscallError::ELOOP);
        }
    }

    let (admitted_already_retired, admitted_terminal_notif) = if is_perf_target {
        if let EpollTarget::Dyn { ref probe, .. } = target {
            if let Some((_, term_notif)) = probe.terminal_retire_snapshot() {
                (true, term_notif)
            } else {
                (false, 0)
            }
        } else {
            (false, 0)
        }
    } else {
        (false, 0)
    };

    // Reserve exact per-source dedup storage on `ep` and EVERY live ancestor
    // epoll under `EPOLL_GRAPH_LOCK` BEFORE subscribing in `WAIT_KEY_HUB`, with
    // full `ENOMEM` and error rollback so softirq/TRY paths never allocate or
    // evict active source watermarks.
    let mut dedup_ancestors: Option<AdmittedVec<(Arc<EpollInstance>, u32)>> = None;
    let mut dedup_sources: Option<AdmittedVec<((u8, u64), u32, u64)>> = None;
    let mut dedup_single_source: (u8, u64) = (0, 0);

    if is_dedup_target {
        let src_key = wait_key.encode_tag_id();
        if !NESTED_EPOLL_USED.load(Ordering::Acquire) {
            ep.dedup
                .lock()
                .try_inc_ref_with_terminal(src_key, 1, admitted_terminal_notif)?;
            dedup_single_source = src_key;
        } else {
            let ancestors = collect_epoll_ancestors_with_mult_locked(ep, true)?;
            let mut committed = 0usize;
            for (anc_ep, mult) in ancestors.as_slice() {
                if let Err(err) = anc_ep.dedup.lock().try_inc_ref_with_terminal(
                    src_key,
                    *mult,
                    admitted_terminal_notif,
                ) {
                    for (rb_ep, rb_mult) in &ancestors.as_slice()[..committed] {
                        let mut cache = rb_ep.dedup.lock();
                        cache.dec_ref(src_key, *rb_mult, false);
                        cache.shrink_overflow_to_fit_best_effort();
                    }
                    return Err(err);
                }
                committed += 1;
            }
            dedup_single_source = src_key;
            dedup_ancestors = Some(ancestors);
        }
    } else if let Some(ref child_ep) = pinned_child_ep {
        let mut child_sources = child_ep.dedup.lock().snapshot_sources_fallible()?;
        if !child_sources.is_empty() {
            // Resolve authoritative seqlock-coherent terminal retirement
            // watermarks for any perf source in `child_ep`'s subtree that was
            // originally admitted while live (`terminal_notif == 0`) via ONE
            // visited-deduplicated BFS so newly-receiving parents/ancestors
            // initialize their watermarks coherently without exponential path
            // amplification.
            resolve_subtree_perf_terminal_notifs(child_ep, child_sources.as_mut_slice())?;
            let ancestors = collect_epoll_ancestors_with_mult_locked(ep, true)?;
            let mut done_anc = 0usize;
            for (anc_ep, mult) in ancestors.as_slice() {
                let mut done_src = 0usize;
                let mut fail_err = None;
                {
                    let mut cache = anc_ep.dedup.lock();
                    for &(src_key, src_rc, term_notif) in child_sources.as_slice() {
                        let Some(delta) = src_rc.checked_mul(*mult) else {
                            fail_err = Some(SyscallError::ENOMEM);
                            break;
                        };
                        if let Err(err) =
                            cache.try_inc_ref_with_terminal(src_key, delta, term_notif)
                        {
                            fail_err = Some(err);
                            break;
                        }
                        done_src += 1;
                    }
                    if fail_err.is_some() {
                        for &(src_key, src_rc, _) in &child_sources.as_slice()[..done_src] {
                            cache.dec_ref(src_key, src_rc.saturating_mul(*mult), false);
                        }
                        cache.shrink_overflow_to_fit_best_effort();
                    }
                }
                if let Some(err) = fail_err {
                    for (rb_ep, rb_mult) in &ancestors.as_slice()[..done_anc] {
                        let mut cache = rb_ep.dedup.lock();
                        for &(src_key, src_rc, _) in child_sources.as_slice() {
                            cache.dec_ref(src_key, src_rc.saturating_mul(*rb_mult), false);
                        }
                        cache.shrink_overflow_to_fit_best_effort();
                    }
                    return Err(err);
                }
                done_anc += 1;
            }
            dedup_ancestors = Some(ancestors);
            dedup_sources = Some(child_sources);
        }
    }

    let rollback_dedup = |anc_opt: &Option<AdmittedVec<(Arc<EpollInstance>, u32)>>,
                          src_opt: &Option<AdmittedVec<((u8, u64), u32, u64)>>,
                          single_src: (u8, u64)| {
        if let Some(ancestors) = anc_opt {
            if let Some(sources) = src_opt {
                for (anc_ep, mult) in ancestors.as_slice() {
                    let mut cache = anc_ep.dedup.lock();
                    for &(src_key, src_rc, _) in sources.as_slice() {
                        cache.dec_ref(src_key, src_rc.saturating_mul(*mult), false);
                    }
                    cache.shrink_overflow_to_fit_best_effort();
                }
            } else if single_src.0 != 0 {
                for (anc_ep, mult) in ancestors.as_slice() {
                    let mut cache = anc_ep.dedup.lock();
                    cache.dec_ref(single_src, *mult, false);
                    cache.shrink_overflow_to_fit_best_effort();
                }
            }
        } else if single_src.0 != 0 {
            let mut cache = ep.dedup.lock();
            cache.dec_ref(single_src, 1, false);
            cache.shrink_overflow_to_fit_best_effort();
        }
    };

    // Subscribe in WAIT_KEY_HUB before pushing into ep.watches so no event can
    // slip between add and wait. Roll back subscription and dedup refs if
    // insertion fails.
    let extra_key = target.secondary_wait_key(raw_events | EPOLL_ALWAYS_BITS);
    if let Err(e) =
        wait_key::subscribe_epoll_with_weak(wait_key, ep.id, exclusive, Arc::downgrade(ep), true)
    {
        rollback_dedup(&dedup_ancestors, &dedup_sources, dedup_single_source);
        return Err(e);
    }
    if let Some(sec_key) = extra_key {
        if let Err(e) =
            wait_key::subscribe_epoll_with_weak(sec_key, ep.id, exclusive, Arc::downgrade(ep), true)
        {
            wait_key::unsubscribe_epoll(wait_key, ep.id, exclusive);
            rollback_dedup(&dedup_ancestors, &dedup_sources, dedup_single_source);
            return Err(e);
        }
    }

    let insert_res = {
        let mut inner = ep.inner.lock();
        if inner.closed {
            Err(SyscallError::EBADF)
        } else {
            let watch = EpollWatch {
                watch_id: WatchId::new(inner.next_watch_id),
                mod_gen: 0,
                fd,
                wait_key,
                owner_tgid,
                target,
                events: raw_events | EPOLL_ALWAYS_BITS,
                data,
                oneshot_disabled: false,
                et_armed: true,
                et_delivered_epoch: 0,
                last_ready_bits: 0,
                last_retire_notified_gen: 0,
                admitted_already_retired,
                et_claim_seq: 0,
            };
            match inner.watches.try_insert(watch, runtime_epoll_max_watches()) {
                Ok(()) => {
                    inner.next_watch_id = inner.next_watch_id.wrapping_add(1).max(1);
                    // lint-fetch-add: allow (bounded active epoll watch count)
                    TOTAL_EPOLL_WATCHES.fetch_add(1, Ordering::AcqRel);
                    if is_uring_target {
                        // lint-fetch-add: allow (bounded active epoll->io_uring watch count)
                        ACTIVE_EPOLL_URING_WATCHES.fetch_add(1, Ordering::AcqRel);
                    }
                    // Commit the ADD `watch_epoch` and stamp any brand-new
                    // terminal dedup entries atomically BEFORE releasing
                    // `ep.inner` so a concurrent parent `EPOLLET` scan can
                    // never observe the newly published already-retired watch
                    // with `committed_watch_epoch == 0` and then see a second
                    // edge when `add_epoch` is published.
                    let add_epoch = ep.bump_watch_epoch();
                    if admitted_terminal_notif != 0 && dedup_single_source.0 != 0 {
                        ep.dedup.lock().set_committed_epoch_if_zero(
                            dedup_single_source,
                            admitted_terminal_notif,
                            add_epoch,
                        );
                    } else if let Some(ref sources) = dedup_sources {
                        let mut cache = ep.dedup.lock();
                        for &(src_key, _, term_notif) in sources.as_slice() {
                            if term_notif != 0 {
                                cache.set_committed_epoch_if_zero(src_key, term_notif, add_epoch);
                            }
                        }
                    }
                    Ok(())
                }
                Err((err, returned)) => {
                    dropped_watch = Some(returned);
                    Err(err)
                }
            }
        }
    };

    if insert_res.is_err() {
        wait_key::unsubscribe_epoll(wait_key, ep.id, exclusive);
        if let Some(sec_key) = extra_key {
            wait_key::unsubscribe_epoll(sec_key, ep.id, exclusive);
        }
        rollback_dedup(&dedup_ancestors, &dedup_sources, dedup_single_source);
    }

    drop(pinned_child_ep);
    drop(dedup_ancestors);
    drop(graph_guard);
    drop(dropped_watch);
    drop(ring_pins);
    drop(dedup_sources);

    if let Err(e) = insert_res {
        return Err(e);
    }

    #[cfg(test)]
    {
        let hook = *TEST_EPOLL_CTL_ADD_AFTER_INSERT_HOOK.lock();
        if let Some(f) = hook {
            f(ep.id);
        }
    }

    // Wake any blocked `epoll_wait` sleepers strictly outside `ep.inner` and
    // `EPOLL_GRAPH_LOCK` (the ADD `watch_epoch` and terminal dedup watermarks
    // were already committed atomically with watch insertion above).
    notify_epoll_waiters_after_epoch(ep, false);
    if NESTED_EPOLL_USED.load(Ordering::Acquire) || wait_key::has_active_poll_or_uring_waiters() {
        wait_key::notify_wait_key_no_epoch(WaitKey::Epoll(ep.id));
    }
    Ok(())
}

/// Modify an existing watch `(fd, wait_key)` in `ep` (`EPOLL_CTL_MOD`).
pub fn epoll_ctl_mod(
    ep: &Arc<EpollInstance>,
    fd: i32,
    wait_key: WaitKey,
    write_end: bool,
    raw_events: u32,
    data: u64,
) -> Result<(), SyscallError> {
    epoll_ctl_mod_for_target(ep, fd, wait_key, write_end, None, raw_events, data)
}

/// Modify an existing watch matching `(fd, wait_key, write_end, instance_id)`.
pub fn epoll_ctl_mod_for_target(
    ep: &Arc<EpollInstance>,
    fd: i32,
    wait_key: WaitKey,
    write_end: bool,
    instance_id: Option<u64>,
    raw_events: u32,
    data: u64,
) -> Result<(), SyscallError> {
    if (raw_events & EPOLLEXCLUSIVE) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let new_events = raw_events | EPOLL_ALWAYS_BITS;

    // Determine whether modifying this watch adds or removes a secondary wait-key
    // subscription (e.g. `O_RDWR` console toggling `EPOLLOUT | EPOLLWRNORM`).
    // All `WAIT_KEY_HUB` subscribe/unsubscribe calls run strictly outside `ep.inner`.
    let mut pre_subscribed: Option<WaitKey> = None;
    let mut post_unsubscribe: Option<WaitKey> = None;
    loop {
        let need_sub = {
            let mut inner = ep.inner.lock();
            if inner.closed {
                if let Some(sec_key) = pre_subscribed {
                    drop(inner);
                    wait_key::unsubscribe_epoll(sec_key, ep.id, false);
                }
                return Err(SyscallError::EBADF);
            }
            let Some(watch) = inner.watches.find_mut(WatchKey {
                fd,
                wait_key,
                write_end,
                instance_id,
            }) else {
                if let Some(sec_key) = pre_subscribed {
                    drop(inner);
                    wait_key::unsubscribe_epoll(sec_key, ep.id, false);
                }
                return Err(SyscallError::ENOENT);
            };
            if (watch.events & EPOLLEXCLUSIVE) != 0 {
                if let Some(sec_key) = pre_subscribed {
                    drop(inner);
                    wait_key::unsubscribe_epoll(sec_key, ep.id, false);
                }
                return Err(SyscallError::EINVAL);
            }
            let old_sec = watch.target.secondary_wait_key(watch.events);
            let new_sec = watch.target.secondary_wait_key(new_events);
            if old_sec.is_none() && new_sec.is_some() && pre_subscribed != new_sec {
                new_sec
            } else {
                if let Some(sec_key) = pre_subscribed {
                    if old_sec == Some(sec_key) || new_sec != Some(sec_key) {
                        // Another thread already subscribed or mask no longer needs it.
                        post_unsubscribe = Some(sec_key);
                    }
                }
                if old_sec.is_some() && new_sec.is_none() {
                    post_unsubscribe = old_sec;
                }
                watch.mod_gen = watch.mod_gen.wrapping_add(1);
                watch.events = new_events;
                watch.data = data;
                // Re-arm EPOLLONESHOT and EPOLLET per Linux epoll_ctl(MOD) semantics.
                watch.oneshot_disabled = false;
                watch.et_armed = true;
                watch.last_ready_bits = 0;
                None
            }
        };
        if let Some(sec_key) = need_sub {
            wait_key::subscribe_epoll_with_weak(sec_key, ep.id, false, Arc::downgrade(ep), true)?;
            pre_subscribed = Some(sec_key);
            continue;
        }
        break;
    }
    if let Some(sec_key) = post_unsubscribe {
        wait_key::unsubscribe_epoll(sec_key, ep.id, false);
    }

    let _ = notify_epoll_instance_ref(ep, false);
    if NESTED_EPOLL_USED.load(Ordering::Acquire) || wait_key::has_active_poll_or_uring_waiters() {
        wait_key::notify_wait_key_no_epoch(WaitKey::Epoll(ep.id));
    }
    Ok(())
}

/// Delete a watch `(fd, wait_key)` from `ep` (`EPOLL_CTL_DEL`).
pub fn epoll_ctl_del(
    ep: &Arc<EpollInstance>,
    fd: i32,
    wait_key: WaitKey,
    write_end: bool,
) -> Result<(), SyscallError> {
    epoll_ctl_del_for_target(ep, fd, wait_key, write_end, None)
}

/// Delete a watch matching `(fd, wait_key, write_end, instance_id)`.
pub fn epoll_ctl_del_for_target(
    ep: &Arc<EpollInstance>,
    fd: i32,
    wait_key: WaitKey,
    write_end: bool,
    instance_id: Option<u64>,
) -> Result<(), SyscallError> {
    let track_dedup = tracks_dedup_key(wait_key) || matches!(wait_key, WaitKey::Epoll(_));
    let removed = {
        let _graph_guard = if track_dedup {
            Some(EPOLL_GRAPH_LOCK.lock())
        } else {
            None
        };
        let removed = {
            let mut inner = ep.inner.lock();
            if inner.closed {
                return Err(SyscallError::EBADF);
            }
            inner
                .watches
                .remove(WatchKey {
                    fd,
                    wait_key,
                    write_end,
                    instance_id,
                })
                .ok_or(SyscallError::ENOENT)?
        };
        TOTAL_EPOLL_WATCHES.fetch_sub(1, Ordering::AcqRel);
        if matches!(removed.wait_key, WaitKey::IoUring(_)) {
            ACTIVE_EPOLL_URING_WATCHES.fetch_sub(1, Ordering::AcqRel);
        }
        let exclusive = (removed.events & EPOLLEXCLUSIVE) != 0;
        wait_key::unsubscribe_epoll(wait_key, ep.id, exclusive);
        if let Some(sec_key) = removed.target.secondary_wait_key(removed.events) {
            wait_key::unsubscribe_epoll(sec_key, ep.id, exclusive);
        }
        if track_dedup {
            dec_dedup_for_removed_watch_locked(ep, wait_key);
        }
        removed
    };
    drop(removed);
    Ok(())
}

/// Drain all watches matching `predicate` from `ep` in O(watches) single-pass
/// order-preserving batches (preserving `watch_id`-sorted order and dropping
/// removed watches + unsubscribing strictly OUTSIDE `ep.inner` lock) (#442).
#[inline(never)]
fn detach_matching_watches_in_instance(
    ep: &Arc<EpollInstance>,
    track_dedup: bool,
    mut predicate: &mut dyn FnMut(&EpollWatch) -> bool,
) {
    const DRAIN_BATCH: usize = 4;
    let mut keep_cursor = None;
    loop {
        let mut drained: [Option<EpollWatch>; DRAIN_BATCH] = [const { None }; DRAIN_BATCH];
        let matched;
        {
            let _graph_guard = if track_dedup {
                Some(EPOLL_GRAPH_LOCK.lock())
            } else {
                None
            };
            matched = ep.inner.lock().watches.drain_matching(
                &mut keep_cursor,
                &mut predicate,
                &mut drained,
            );
            if matched == 0 {
                break;
            }
            TOTAL_EPOLL_WATCHES.fetch_sub(matched, Ordering::AcqRel);
            for slot in &drained[..matched] {
                if let Some(w) = slot.as_ref() {
                    if matches!(w.wait_key, WaitKey::IoUring(_)) {
                        ACTIVE_EPOLL_URING_WATCHES.fetch_sub(1, Ordering::AcqRel);
                    }
                    let exclusive = (w.events & EPOLLEXCLUSIVE) != 0;
                    wait_key::unsubscribe_epoll(w.wait_key, ep.id, exclusive);
                    if let Some(sec_key) = w.target.secondary_wait_key(w.events) {
                        wait_key::unsubscribe_epoll(sec_key, ep.id, exclusive);
                    }
                    if track_dedup {
                        dec_dedup_for_removed_watch_locked(ep, w.wait_key);
                    }
                }
            }
        }
        // Drop drained watches strictly OUTSIDE `EPOLL_GRAPH_LOCK` and `ep.inner`.
        for slot in &mut drained[..matched] {
            drop(slot.take());
        }
        if matched < DRAIN_BATCH {
            break;
        }
    }
}

/// Detach watches matching `predicate` across ONLY the epoll instances
/// currently subscribed to `wait_key` in `WAIT_KEY_HUB`, avoiding any
/// system-wide scan over unrelated epoll instances (#442 `kc-events-tty-4`).
#[inline(never)]
fn detach_watches_for_key_matching(
    wait_key: WaitKey,
    predicate: &mut dyn FnMut(&EpollWatch) -> bool,
) {
    let track_dedup = tracks_dedup_key(wait_key) || matches!(wait_key, WaitKey::Epoll(_));
    wait_key::for_each_subscribed_epoll(wait_key, |ep_id, ep_opt| {
        let Some(ep) = ep_opt.or_else(|| get_epoll_instance(ep_id)) else {
            return;
        };
        detach_matching_watches_in_instance(&ep, track_dedup, predicate);
    });
}

/// Detach all epoll watches bound to a specific `/dev/input/event0` open file
/// description (`client_id`) when its final handle drops.
///
/// MUST be called strictly outside `Process` and `EVDEV_CLIENTS` locks.
pub fn detach_watches_for_evdev_client(client_id: u64) {
    if !has_active_watches() {
        return;
    }

    detach_watches_for_key_matching(
        WaitKey::Evdev(0),
        &mut |w| matches!(w.target, EpollTarget::Evdev { client_id: cid } if cid == client_id),
    );
}

/// PTY opens share side-specific wakeups but have independent lifetimes.
pub(crate) fn detach_watches_for_pty(ep: crate::pty::PtyEndpointRef) {
    if has_active_watches() {
        detach_watches_for_key_matching(
            ep.wait_key(),
            &mut |w| matches!(w.target, EpollTarget::Pty(target) if target == ep),
        );
    }
}

/// Detach all epoll watches bound to a specific POSIX message queue open file
/// description (`open_id`) when its last handle closes, even if the queue
/// remains linked or another independent `mq_open` handle stays open.
pub(crate) fn detach_watches_for_posix_mq(mq_id: u64, open_id: u64) {
    if has_active_watches() {
        detach_watches_for_key_matching(
            WaitKey::PosixMq(mq_id),
            &mut |w| matches!(w.target, EpollTarget::PosixMq { open_id: id, .. } if id == open_id),
        );
    }
}

/// Detach all epoll watches bound to a specific `pidfd` open file description
/// (`pidfd_id`) when its final handle closes (#442 `kc-events-tty-11`).
///
/// All pidfds targeting the same thread group share `WaitKey::PidFd(target_tgid)`,
/// so generic per-wait-key detach cannot distinguish two independent pidfds for
/// the same process.
///
/// MUST be called strictly outside `Process` and `PIDFD_TABLE` locks.
pub fn detach_watches_for_pidfd(pidfd_id: u64, target_tgid: ProcessId) {
    if !has_active_watches() {
        return;
    }

    detach_watches_for_key_matching(
        WaitKey::PidFd(target_tgid as u64),
        &mut |w| matches!(w.target, EpollTarget::PidFd { pidfd_id: id } if id == pidfd_id),
    );
}

/// Independent opens of a pinned ring share a wake key. Only the final
/// dup/fork alias of this open description owns its watch detachment.
pub(crate) fn detach_watches_for_bpf_ringbuf(map_id: u32, open_id: u64) {
    if has_active_watches() {
        let key = WaitKey::BpfRingBuf(u64::from(map_id));
        detach_watches_for_key_matching(key, &mut |w| {
            w.wait_key == key && w.target.watch_instance_id() == Some(open_id)
        });
    }
}

/// Only stateless console descriptors lack an open-description destructor.
/// A process-local last close (including CLOEXEC) says nothing about handles
/// inherited by another process or queued in SCM_RIGHTS. Those watches are
/// detached by the object's final close hook, outside the Process lock.
pub fn detach_watches_for_closed_fd(owner_tgid: ProcessId, wait_key: WaitKey, write_end: bool) {
    if !matches!(wait_key, WaitKey::ConsoleStdin | WaitKey::ConsoleOut) || !has_active_watches() {
        return;
    }

    detach_watches_for_key_matching(wait_key, &mut |w| {
        w.owner_tgid == owner_tgid && w.wait_key == wait_key && w.target.is_write_end() == write_end
    });
}

/// Detach all epoll watches referencing a per-open PSI `trigger_id` globally
/// when the last open file description owning that PSI trigger closes.
///
/// MUST be called strictly outside `Process` and cgroup PSI locks.
pub fn detach_watches_for_psi_trigger(trigger_id: u64) {
    if trigger_id == 0 || !has_active_watches() {
        return;
    }
    let key = WaitKey::CgroupPsi(trigger_id);
    detach_watches_for_key_matching(key, &mut |w| {
        matches!(
            w.target,
            EpollTarget::CgroupPsi {
                trigger_id: tid,
                ..
            } if tid == trigger_id
        )
    });
}

/// Detach all epoll watches referencing `(wait_key, write_end)` globally when
/// the last open handle to that pipe/FIFO end closes (Linux
/// `eventpoll_release_file()` semantics across `fork`, `execve`, and
/// `SCM_RIGHTS`).
///
/// MUST be called strictly outside `Process` and object locks.
pub fn detach_watches_for_wait_key_end(wait_key: WaitKey, write_end: bool) {
    if !has_active_watches() {
        return;
    }

    detach_watches_for_key_matching(wait_key, &mut |w| {
        w.wait_key == wait_key && w.target.is_write_end() == write_end
    });
}

/// Detach all epoll watches referencing `wait_key` globally when the underlying
/// kernel object is permanently destroyed (Linux `eventpoll_release_file()`
/// semantics across `fork` and `SCM_RIGHTS`).
///
/// MUST be called strictly outside `Process` and object locks.
pub fn detach_watches_for_wait_key(wait_key: WaitKey) {
    if !has_active_watches() {
        return;
    }

    detach_watches_for_key_matching(wait_key, &mut |w| w.wait_key == wait_key);
}

/// Non-blocking softirq-safe recovery entry point delegating to
/// [`try_notify_retired_perf_watches_with_flag`].
pub fn try_notify_retired_perf_watches() -> bool {
    let flag = core::sync::atomic::AtomicBool::new(true);
    try_notify_retired_perf_watches_with_flag(&flag)
}

/// Non-blocking `try_lock` serialization guard for retirement poll overflow
/// sweeps so two concurrent softirq drains never assign overlapping `pass_id`s.
static RETIRE_OVERFLOW_SWEEP_LOCK: Mutex<()> = Mutex::new(());
static PERF_RETIRE_OVERFLOW_PASS_SEQ: AtomicU64 = AtomicU64::new(2);

#[cfg(test)]
pub(crate) static TEST_RETIRE_OVERFLOW_BETWEEN_PHASE1_AND_PHASE2_HOOK: Mutex<Option<fn()>> =
    Mutex::new(None);

/// Three-phase serialized non-blocking retirement overflow recovery:
/// - Acquires `RETIRE_OVERFLOW_SWEEP_LOCK.try_lock()` and atomically claims
///   `overflow_flag.swap(false, SeqCst)` before Phase 0 starts.
/// - **Phase 0 (Arm)**: Walks every live `EpollInstance` and promotes every
///   pending retirement overflow (`state == 1` or an older aborted `pass_id >= 2`)
///   on watches admitted BEFORE retirement (`!w.admitted_already_retired`) to
///   this sweep's unique `pass_id >= 2`.
/// - **Phase 1 (Notify)**: Walks every live `EpollInstance` and delivers every
///   watch matching `pass_id` using that event's own immutable `latest_notif_id()`,
///   stamping `w.last_retire_notified_gen = retire_gen` strictly after delivery.
///   Because every `pass_id` event was armed BEFORE Phase 1 started, EVERY epoll
///   instance watching that event is guaranteed to be notified.
/// - **Phase 2 (Clear)**: Runs ONLY after both Phase 0 and Phase 1 complete
///   with zero contention, clearing ONLY events still equal to `pass_id` via
///   `CAS(pass_id -> 0)`. Any event publishing `state = 1` concurrently after
///   Phase 0 cannot match `pass_id`, is never cleared prematurely, and leaves
///   `overflow_flag = true` for the next sweep.
pub(crate) fn try_notify_retired_perf_watches_with_flag(
    overflow_flag: &core::sync::atomic::AtomicBool,
) -> bool {
    let Some(_sweep_guard) = RETIRE_OVERFLOW_SWEEP_LOCK.try_lock() else {
        return false;
    };
    if !overflow_flag.swap(false, Ordering::SeqCst) {
        return true;
    }
    let poll_ok = wait_key::try_wake_all_perf_poll_slots();
    if !has_active_watches() {
        if !poll_ok {
            overflow_flag.store(true, Ordering::SeqCst);
            return false;
        }
        return true;
    }

    const CHUNK: usize = 32;
    let pass_id = PERF_RETIRE_OVERFLOW_PASS_SEQ
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.wrapping_add(1).max(2))
        })
        .unwrap_or(2);

    // Phase 0: Arm all currently published retirement overflows with `pass_id`.
    let mut cursor: Option<u64> = None;
    loop {
        let mut ids = [0u64; CHUNK];
        let mut n = 0usize;
        {
            let Some(table) = EPOLL_TABLE.try_read() else {
                overflow_flag.store(true, Ordering::SeqCst);
                return false;
            };
            for &id in table.instances.keys() {
                if let Some(prev) = cursor {
                    if id <= prev {
                        continue;
                    }
                }
                ids[n] = id;
                n += 1;
                if n == CHUNK {
                    break;
                }
            }
        }
        if n == 0 {
            break;
        }
        for &ep_id in &ids[..n] {
            let ep = {
                let Some(table) = EPOLL_TABLE.try_read() else {
                    overflow_flag.store(true, Ordering::SeqCst);
                    return false;
                };
                table.instances.get(&ep_id).map(|e| Arc::clone(&e.inst))
            };
            let Some(ep) = ep else {
                continue;
            };
            let Some(inner) = ep.inner.try_lock() else {
                overflow_flag.store(true, Ordering::SeqCst);
                return false;
            };
            for w in inner.watches.iter() {
                if !w.admitted_already_retired && matches!(w.wait_key, WaitKey::PerfEvent(_)) {
                    if let EpollTarget::Dyn { ref probe, .. } = w.target {
                        let _ = probe.arm_retire_poll_overflow_pass(pass_id);
                    }
                }
            }
        }
        cursor = Some(ids[n - 1]);
        if n < CHUNK {
            break;
        }
    }

    // Phase 1: Deliver every unacknowledged watch whose event was armed for `pass_id`.
    cursor = None;
    loop {
        let mut ids = [0u64; CHUNK];
        let mut n = 0usize;
        {
            let Some(table) = EPOLL_TABLE.try_read() else {
                overflow_flag.store(true, Ordering::SeqCst);
                return false;
            };
            for &id in table.instances.keys() {
                if let Some(prev) = cursor {
                    if id <= prev {
                        continue;
                    }
                }
                ids[n] = id;
                n += 1;
                if n == CHUNK {
                    break;
                }
            }
        }
        if n == 0 {
            break;
        }
        for &ep_id in &ids[..n] {
            let ep = {
                let Some(table) = EPOLL_TABLE.try_read() else {
                    overflow_flag.store(true, Ordering::SeqCst);
                    return false;
                };
                table.instances.get(&ep_id).map(|e| Arc::clone(&e.inst))
            };
            let Some(ep) = ep else {
                continue;
            };
            let mut last_watch_id = None;
            loop {
                let mut entries: [Option<(WatchId, WaitKey, u64, u64)>; 16] = [const { None }; 16];
                let mut kn = 0usize;
                let mut more = false;
                {
                    let Some(inner) = ep.inner.try_lock() else {
                        overflow_flag.store(true, Ordering::SeqCst);
                        return false;
                    };
                    for w in inner.watches.iter_after(last_watch_id) {
                        last_watch_id = Some(w.watch_id);
                        if !w.admitted_already_retired
                            && matches!(w.wait_key, WaitKey::PerfEvent(_))
                        {
                            if let EpollTarget::Dyn { ref probe, .. } = w.target {
                                if let Some(retire_gen) =
                                    probe.retire_poll_overflow_matches_pass(pass_id)
                                {
                                    if w.last_retire_notified_gen != retire_gen {
                                        let ev_notif = probe.latest_notif_id();
                                        entries[kn] =
                                            Some((w.watch_id, w.wait_key, retire_gen, ev_notif));
                                        kn += 1;
                                        if kn == entries.len() {
                                            more = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for slot in entries.iter_mut().take(kn) {
                    let Some((watch_id, wk, retire_gen, ev_notif)) = slot.take() else {
                        continue;
                    };
                    if !wait_key::try_notify_wait_key_no_epoch_dedup(wk, ev_notif) {
                        overflow_flag.store(true, Ordering::SeqCst);
                        return false;
                    }
                    let Some(mut inner) = ep.inner.try_lock() else {
                        overflow_flag.store(true, Ordering::SeqCst);
                        return false;
                    };
                    if let Some(w) = inner.watches.get_mut(watch_id) {
                        w.last_retire_notified_gen = retire_gen;
                    }
                }
                if !more {
                    break;
                }
            }
        }
        cursor = Some(ids[n - 1]);
        if n < CHUNK {
            break;
        }
    }

    #[cfg(test)]
    {
        let hook = *TEST_RETIRE_OVERFLOW_BETWEEN_PHASE1_AND_PHASE2_HOOK.lock();
        if let Some(f) = hook {
            f();
        }
    }

    // Phase 2: All live epoll instances were armed and notified without
    // contention. Clear ONLY events still carrying `pass_id` via CAS(pass_id -> 0)
    // so any event publishing `state = 1` concurrently after Phase 0 is preserved.
    cursor = None;
    loop {
        let mut ids = [0u64; CHUNK];
        let mut n = 0usize;
        {
            let Some(table) = EPOLL_TABLE.try_read() else {
                overflow_flag.store(true, Ordering::SeqCst);
                return false;
            };
            for &id in table.instances.keys() {
                if let Some(prev) = cursor {
                    if id <= prev {
                        continue;
                    }
                }
                ids[n] = id;
                n += 1;
                if n == CHUNK {
                    break;
                }
            }
        }
        if n == 0 {
            break;
        }
        for &ep_id in &ids[..n] {
            let ep = {
                let Some(table) = EPOLL_TABLE.try_read() else {
                    overflow_flag.store(true, Ordering::SeqCst);
                    return false;
                };
                table.instances.get(&ep_id).map(|e| Arc::clone(&e.inst))
            };
            let Some(ep) = ep else {
                continue;
            };
            let Some(inner) = ep.inner.try_lock() else {
                overflow_flag.store(true, Ordering::SeqCst);
                return false;
            };
            for w in inner.watches.iter() {
                if matches!(w.wait_key, WaitKey::PerfEvent(_)) {
                    if let EpollTarget::Dyn { ref probe, .. } = w.target {
                        probe.clear_retire_poll_overflow_pass(pass_id);
                    }
                }
            }
        }
        cursor = Some(ids[n - 1]);
        if n < CHUNK {
            break;
        }
    }

    if !poll_ok {
        overflow_flag.store(true, Ordering::SeqCst);
        return false;
    }
    true
}

// ============================================================================
// Hosted Unit Tests
// ============================================================================

/// Exercise a dynamic watch across the registering process's last close
/// and a different owner's final release. Caller holds the hosted epoll lock.
#[cfg(test)]
pub(crate) fn assert_dynamic_watch_lifetime(file: impl crate::process::FileOps, key: WaitKey) {
    let ep = create_epoll_instance().unwrap();
    let inherited = file.try_clone_box().unwrap();
    let crate::poll::PollArm::Dyn {
        probe,
        write_end,
        wait_key,
    } = file.poll_arm()
    else {
        panic!("expected a dynamic poll arm");
    };
    assert_eq!(wait_key, Some(key));
    let snapshot = probe.clone();
    epoll_ctl_add(
        &ep,
        5,
        key,
        908,
        EpollTarget::Dyn { probe, write_end },
        EPOLLIN,
        1,
    )
    .unwrap();
    detach_watches_for_closed_fd(908, key, write_end);
    drop(file);
    assert_eq!(ep.inner.lock().watches.len(), 1);
    drop(inherited);
    assert!(ep.inner.lock().watches.is_empty());
    assert!(snapshot.poll_status_read().hup);
    close_epoll_instance(ep.id);
}

#[cfg(test)]
#[test]
fn posix_mq_epoll_watches_follow_per_open_description_lifetime() {
    use crate::process::FileOps;

    let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    let ipc_ns_id = 0x9440_0001u64;
    let (mq_id, mq_arc1) = crate::ipc_sysv::mq_open_arc(
        ipc_ns_id,
        "/issue944_mq_epoll",
        crate::ipc_sysv::O_CREAT_MQ | crate::ipc_sysv::O_RDWR_MQ,
        0o600,
        0,
        None,
        0,
        0,
        true,
    )
    .expect("first mq_open");
    let (mq_id2, mq_arc2) = crate::ipc_sysv::mq_open_arc(
        ipc_ns_id,
        "/issue944_mq_epoll",
        crate::ipc_sysv::O_RDWR_MQ,
        0o600,
        0,
        None,
        0,
        0,
        true,
    )
    .expect("second mq_open");
    assert_eq!(mq_id, mq_id2);

    let desc1 = crate::syscall::MqOpenDesc::try_prepare().unwrap();
    let desc2 = crate::syscall::MqOpenDesc::try_prepare().unwrap();
    let file1 =
        crate::syscall::MqFile::from_arc_with_desc(mq_id, mq_arc1, desc1, true, true, false);
    let file1_dup = file1.try_clone_box().expect("dup/clone_box");
    let file2 =
        crate::syscall::MqFile::from_arc_with_desc(mq_id, mq_arc2, desc2, true, true, false);

    let ep = create_epoll_instance().unwrap();
    let add_mq = |f: &dyn FileOps, fd: i32, data: u64| {
        let crate::poll::PollArm::PosixMq {
            probe,
            mq_id: mid,
            open_id,
        } = f.poll_arm()
        else {
            panic!("expected PollArm::PosixMq");
        };
        assert_eq!(mid, mq_id);
        epoll_ctl_add(
            &ep,
            fd,
            WaitKey::PosixMq(mid),
            944,
            EpollTarget::PosixMq { probe, open_id },
            EPOLLIN | EPOLLOUT,
            data,
        )
        .unwrap();
        open_id
    };

    let open1 = add_mq(&file1, 5, 11);
    let open2 = add_mq(&file2, 6, 22);
    assert_ne!(open1, open2);
    assert_eq!(ep.inner.lock().watches.len(), 2);

    // Closing one dup of open1 must keep open1's watch alive.
    drop(file1);
    assert_eq!(ep.inner.lock().watches.len(), 2);

    // Closing the final reference to open1 must detach open1's watch even
    // though the queue is still linked AND open2 is still open.
    drop(file1_dup);
    assert_eq!(ep.inner.lock().watches.len(), 1);
    assert_eq!(ep.inner.lock().watches.iter().next().unwrap().data, 22);

    // Re-adding on the same numeric fd (5) for open2 succeeds (no stale EEXIST),
    // and closing open2 detaches its watches even while the queue stays linked.
    drop(file2);
    assert!(
        ep.inner.lock().watches.is_empty(),
        "closing final handle of a linked POSIX MQ must detach all epoll watches"
    );

    close_epoll_instance(ep.id);
    let _ = crate::ipc_sysv::mq_unlink(ipc_ns_id, "/issue944_mq_epoll", 0, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unix_socket::{
        begin_unix_recv, close_unix_socket, commit_unix_recv, create_unix_socketpair,
        send_unix_message, shutdown_unix, UnixPeerCred, UnixSockType,
    };

    fn test_ctx(pid: usize) -> lsm::ProcessCtx {
        lsm::ProcessCtx::new(pid, pid, 1000, 1000, 1000, 1000)
    }

    fn test_cred(pid: usize) -> UnixPeerCred {
        UnixPeerCred {
            host_tgid: pid,
            host_uid: Some(1000),
            host_gid: Some(1000),
        }
    }

    #[test]
    fn epoll_lt_et_oneshot_rdhup_on_unix_socketpair() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(0);
        let (a, b) = create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(50), test_cred(50))
            .expect("pair");
        let ep = create_epoll_instance().expect("epoll");
        let key_b = WaitKey::UnixSocket(b.id);

        // 1. Level-triggered watch for EPOLLIN | EPOLLRDHUP.
        epoll_ctl_add(
            &ep,
            10,
            key_b,
            50,
            EpollTarget::UnixSocket {
                unix_id: b.id,
                caller_ns_id: ns,
            },
            EPOLLIN | EPOLLRDHUP,
            0x1111,
        )
        .expect("add LT");

        // Duplicate ADD -> EEXIST.
        assert_eq!(
            epoll_ctl_add(
                &ep,
                10,
                key_b,
                50,
                EpollTarget::UnixSocket {
                    unix_id: b.id,
                    caller_ns_id: ns,
                },
                EPOLLIN,
                0x2222,
            ),
            Err(SyscallError::EEXIST)
        );

        let mut ev = [ReadyEpollEvent::default(); 4];
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        // Send data on A -> B becomes readable (LT fires repeatedly until drained).
        let msg = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, b"hello").unwrap();
        send_unix_message(
            &a,
            None,
            msg,
            AdmittedVec::new(HeapClass::SocketPayload),
            test_cred(50),
            Some(0),
        )
        .expect("send");

        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 1);
        assert_eq!(ev[0].data, 0x1111);
        assert_ne!(ev[0].events & EPOLLIN, 0);
        // LT: fires again without draining.
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 1);

        // 2. Switch to EPOLLET: fires ONCE for existing data, then stays quiet
        //    until a new write arrives!
        epoll_ctl_mod(&ep, 10, key_b, false, EPOLLIN | EPOLLET, 0x2222).expect("mod ET");
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 1);
        assert_eq!(ev[0].data, 0x2222);
        // Quiet on second poll while no new edge arrived.
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        // New write arrives -> epoch advances -> ET fires again!
        let msg2 = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, b"!").unwrap();
        send_unix_message(
            &a,
            None,
            msg2,
            AdmittedVec::new(HeapClass::SocketPayload),
            test_cred(50),
            Some(0),
        )
        .expect("send2");
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 1);
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        // Drain all data from B.
        let staged = begin_unix_recv(&b, 64, false, Some(0)).expect("recv");
        assert_eq!(staged.chunk().data.as_slice(), b"hello!");
        commit_unix_recv(&b, staged);

        // 3. EPOLLONESHOT + EPOLLRDHUP: shutdown_unix(a, SHUT_WR) -> fires once,
        //    then disabled until EPOLL_CTL_MOD re-arms it.
        epoll_ctl_mod(
            &ep,
            10,
            key_b,
            false,
            EPOLLIN | EPOLLRDHUP | EPOLLONESHOT,
            0x3333,
        )
        .expect("mod oneshot");
        shutdown_unix(&a, 1).expect("shut_wr");
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 1);
        assert_eq!(ev[0].data, 0x3333);
        assert_ne!(ev[0].events & EPOLLRDHUP, 0);
        // Disabled by ONESHOT:
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);
        // Re-arm via MOD -> fires again:
        epoll_ctl_mod(
            &ep,
            10,
            key_b,
            false,
            EPOLLIN | EPOLLRDHUP | EPOLLONESHOT,
            0x4444,
        )
        .expect("re-arm");
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 1);
        assert_eq!(ev[0].data, 0x4444);

        // DEL + duplicate DEL -> ENOENT.
        epoll_ctl_del(&ep, 10, key_b, false).expect("del");
        assert_eq!(
            epoll_ctl_del(&ep, 10, key_b, false),
            Err(SyscallError::ENOENT)
        );

        close_epoll_instance(ep.id);
        close_unix_socket(a.id);
        close_unix_socket(b.id);
    }

    #[test]
    fn epoll_nested_cycle_depth_and_exclusive_validation() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(0);
        let (a, b) = create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(60), test_cred(60))
            .expect("pair");
        let ep1 = create_epoll_instance().expect("ep1");
        let ep2 = create_epoll_instance().expect("ep2");

        // Self-add -> EINVAL.
        assert_eq!(
            epoll_ctl_add(
                &ep1,
                1,
                WaitKey::Epoll(ep1.id),
                60,
                EpollTarget::Epoll { epoll_id: ep1.id },
                EPOLLIN,
                1,
            ),
            Err(SyscallError::EINVAL)
        );

        // EPOLLEXCLUSIVE on nested epoll -> EINVAL.
        assert_eq!(
            epoll_ctl_add(
                &ep1,
                2,
                WaitKey::Epoll(ep2.id),
                60,
                EpollTarget::Epoll { epoll_id: ep2.id },
                EPOLLIN | EPOLLEXCLUSIVE,
                2,
            ),
            Err(SyscallError::EINVAL)
        );

        // ep1 watches ep2, ep2 watches B -> cycle ep2 -> ep1 must return ELOOP!
        epoll_ctl_add(
            &ep1,
            2,
            WaitKey::Epoll(ep2.id),
            60,
            EpollTarget::Epoll { epoll_id: ep2.id },
            EPOLLIN,
            0xAA,
        )
        .expect("ep1->ep2");
        assert_eq!(
            epoll_ctl_add(
                &ep2,
                1,
                WaitKey::Epoll(ep1.id),
                60,
                EpollTarget::Epoll { epoll_id: ep1.id },
                EPOLLIN,
                0xBB,
            ),
            Err(SyscallError::ELOOP)
        );

        epoll_ctl_add(
            &ep2,
            3,
            WaitKey::UnixSocket(b.id),
            60,
            EpollTarget::UnixSocket {
                unix_id: b.id,
                caller_ns_id: ns,
            },
            EPOLLIN,
            0xCC,
        )
        .expect("ep2->b");

        let mut ev = [ReadyEpollEvent::default(); 2];
        assert_eq!(ep1.collect_ready_events(2, &mut ev).unwrap(), 0);

        let msg = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, b"nest").unwrap();
        send_unix_message(
            &a,
            None,
            msg,
            AdmittedVec::new(HeapClass::SocketPayload),
            test_cred(60),
            Some(0),
        )
        .expect("send");

        // Outer ep1 sees ep2 become readable!
        assert_eq!(ep1.collect_ready_events(2, &mut ev).unwrap(), 1);
        assert_eq!(ev[0].data, 0xAA);
        assert_ne!(ev[0].events & EPOLLIN, 0);

        // Depth > EPOLL_MAX_DEPTH (5) rejected with ELOOP.
        let mut chain = [0u64; 7];
        for slot in &mut chain {
            *slot = create_epoll_instance().expect("chain ep").id;
        }
        // Build chain[0] -> chain[1] -> ... -> chain[5] (5 edges = depth 5 OK)
        for i in 0..EPOLL_MAX_DEPTH {
            let parent = get_epoll_instance(chain[i]).unwrap();
            let child_id = chain[i + 1];
            epoll_ctl_add(
                &parent,
                20 + i as i32,
                WaitKey::Epoll(child_id),
                60,
                EpollTarget::Epoll { epoll_id: child_id },
                EPOLLIN,
                i as u64,
            )
            .expect("depth within 5");
        }
        // 6th edge (chain[5] -> chain[6]) exceeds EPOLL_MAX_DEPTH -> ELOOP!
        let last_parent = get_epoll_instance(chain[EPOLL_MAX_DEPTH]).unwrap();
        let extra_child = chain[EPOLL_MAX_DEPTH + 1];
        assert_eq!(
            epoll_ctl_add(
                &last_parent,
                99,
                WaitKey::Epoll(extra_child),
                60,
                EpollTarget::Epoll {
                    epoll_id: extra_child
                },
                EPOLLIN,
                99,
            ),
            Err(SyscallError::ELOOP)
        );

        for id in chain {
            close_epoll_instance(id);
        }
        close_epoll_instance(ep1.id);
        close_epoll_instance(ep2.id);
        close_unix_socket(a.id);
        close_unix_socket(b.id);
    }

    #[test]
    fn epoll_atomic_oneshot_claim_efault_rollback_and_notify_seq() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = cap::NamespaceId(0);
        let (a, b) = create_unix_socketpair(UnixSockType::Stream, ns, test_ctx(70), test_cred(70))
            .expect("pair");
        let ep = create_epoll_instance().expect("ep");
        let key_b = WaitKey::UnixSocket(b.id);

        epoll_ctl_add(
            &ep,
            11,
            key_b,
            70,
            EpollTarget::UnixSocket {
                unix_id: b.id,
                caller_ns_id: ns,
            },
            EPOLLIN | EPOLLET | EPOLLONESHOT,
            0xBEEF,
        )
        .expect("add");

        // Monotonic notify_seq: two sibling waiters snapshot seq independently
        // without clobbering each other's wakeups.
        let seq1 = ep.begin_scan();
        let seq2 = ep.begin_scan();
        assert_eq!(seq1, seq2);

        let msg = AdmittedVec::try_copy_from_slice(HeapClass::SocketPayload, b"x").unwrap();
        send_unix_message(
            &a,
            None,
            msg,
            AdmittedVec::new(HeapClass::SocketPayload),
            test_cred(70),
            Some(0),
        )
        .expect("send");

        // Both waiters observe Woken even if a third waiter calls begin_scan()!
        let _seq3 = ep.begin_scan();
        assert_eq!(ep.wait_for_events(seq1, Some(1)), net::WaitOutcome::Woken);
        assert_eq!(ep.wait_for_events(seq2, Some(1)), net::WaitOutcome::Woken);

        // Simulated EFAULT inside commit_fn: claimed ONESHOT+ET must roll back
        // completely so the very next valid caller still receives the event,
        // and during commit_fn a racing caller must NOT see a duplicate event!
        let mut ev = [ReadyEpollEvent::default(); 2];
        let ep_clone = ep.clone();
        let res = ep.collect_ready_events_with_commit(2, &mut ev, |ready| {
            assert_eq!(ready.len(), 1);
            assert_eq!(ready[0].data, 0xBEEF);
            // Concurrent caller while first caller is inside usercopy sees 0
            // (atomic claim prevents duplicate ONESHOT delivery!).
            let mut ev_race = [ReadyEpollEvent::default(); 2];
            assert_eq!(ep_clone.collect_ready_events(2, &mut ev_race).unwrap(), 0);
            Err(SyscallError::EFAULT)
        });
        assert_eq!(res, Err(SyscallError::EFAULT));

        // After EFAULT rollback, next caller receives the preserved ONESHOT event once.
        assert_eq!(ep.collect_ready_events(2, &mut ev).unwrap(), 1);
        assert_eq!(ev[0].data, 0xBEEF);
        // Now genuinely disabled by ONESHOT:
        assert_eq!(ep.collect_ready_events(2, &mut ev).unwrap(), 0);

        close_epoll_instance(ep.id);
        close_unix_socket(a.id);
        close_unix_socket(b.id);
    }

    #[test]
    fn batch11a_nested_epoll_bipartite_dag_linear_depth_and_cycle_rejection() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        // Build a 5-layer bipartite DAG (6 nodes per layer = 30 epolls, depth 4):
        // without memoization this has 6^4 = 1,296 paths; with our O(V+E) u128
        // bitmask DP and visited-set probing it completes instantaneously.
        const LAYERS: usize = 5;
        const WIDTH: usize = 6;
        let mut grid: [[Option<Arc<EpollInstance>>; WIDTH]; LAYERS] =
            core::array::from_fn(|_| core::array::from_fn(|_| None));
        for layer in &mut grid {
            for slot in layer.iter_mut() {
                *slot = Some(create_epoll_instance().expect("create epoll"));
            }
        }
        for l in 0..(LAYERS - 1) {
            for i in 0..WIDTH {
                let parent = grid[l][i].as_ref().unwrap();
                for j in 0..WIDTH {
                    let child = grid[l + 1][j].as_ref().unwrap();
                    epoll_ctl_add(
                        parent,
                        (100 + j) as i32,
                        WaitKey::Epoll(child.id),
                        1,
                        EpollTarget::Epoll { epoll_id: child.id },
                        EPOLLIN,
                        child.id,
                    )
                    .expect("link bipartite DAG layer");
                }
            }
        }

        // Probing top node with no ready leaf returns false cleanly via visited dedup.
        assert!(!grid[0][0]
            .as_ref()
            .unwrap()
            .has_ready_events(EPOLL_MAX_DEPTH));

        // Repeated aliases share the observation for this pass. A new scan
        // must probe again, and a different depth has an independent entry.
        let root = grid[0][0].as_ref().unwrap();
        let mut scan = EpollProbeScan::new(None);
        assert!(!scan.poll(root).unwrap().readable);
        let probes = scan.probes;
        assert!(probes > 0);
        let key = WaitKey::Epoll(root.id);
        let target = EpollTarget::Epoll { epoll_id: root.id };
        let first = wait_key::current_epoch(key);
        wait_key::notify_wait_key_direct(key);
        assert_ne!(wait_key::current_epoch(key), first);
        assert_eq!(scan.watch_epoch(&target, EPOLL_MAX_DEPTH + 1, key), first);
        assert!(!scan.poll(root).unwrap().readable);
        assert_eq!(scan.probes, probes);
        assert!(!scan.ready(root, EPOLL_MAX_DEPTH - 1, wait_key::current_epoch(key)));
        assert!(scan.probes > probes);
        let mut again = EpollProbeScan::new(None);
        assert!(!again.poll(root).unwrap().readable);
        assert!(again.probes > 0);
        assert_ne!(again.watch_epoch(&target, EPOLL_MAX_DEPTH + 1, key), first);
        // Adding a 6th layer (depth 6 > EPOLL_MAX_DEPTH = 5) must return ELOOP.
        let extra_top = create_epoll_instance().expect("extra_top");
        let extra_bot = create_epoll_instance().expect("extra_bot");
        let l0 = grid[0][0].as_ref().unwrap();
        let l4 = grid[LAYERS - 1][0].as_ref().unwrap();
        // Linking extra_top -> l0 reaches depth 5 (allowed: extra_top -> l0 -> l1 -> l2 -> l3 -> l4 has 5 edges).
        epoll_ctl_add(
            &extra_top,
            200,
            WaitKey::Epoll(l0.id),
            1,
            EpollTarget::Epoll { epoll_id: l0.id },
            EPOLLIN,
            l0.id,
        )
        .expect("depth 5 allowed");
        // Linking l4 -> extra_bot would create depth 6 -> ELOOP!
        assert_eq!(
            epoll_ctl_add(
                l4,
                201,
                WaitKey::Epoll(extra_bot.id),
                1,
                EpollTarget::Epoll {
                    epoll_id: extra_bot.id
                },
                EPOLLIN,
                extra_bot.id,
            ),
            Err(SyscallError::ELOOP)
        );
        // Back-edge l4 -> l0 would create a cycle -> ELOOP!
        assert_eq!(
            epoll_ctl_add(
                l4,
                202,
                WaitKey::Epoll(l0.id),
                1,
                EpollTarget::Epoll { epoll_id: l0.id },
                EPOLLIN,
                l0.id,
            ),
            Err(SyscallError::ELOOP)
        );

        close_epoll_instance(extra_top.id);
        close_epoll_instance(extra_bot.id);
        for layer in &grid {
            for slot in layer {
                close_epoll_instance(slot.as_ref().unwrap().id);
            }
        }
    }

    #[test]
    fn poll_watching_epoll_woken_by_epoll_ctl_and_table_contention_returns_none() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = create_epoll_instance().expect("create epoll");
        let ep_key = WaitKey::Epoll(ep.id);
        let guard =
            wait_key::PollWaitGuard::try_acquire(&[ep_key]).expect("acquire poll guard for epfd");

        // Even with NESTED_EPOLL_USED == false (typical GLib poll(epfd) setup),
        // epoll_ctl(ADD) and epoll_ctl(MOD) must wake PollWaitGuard watching epfd.
        let saved_nested = NESTED_EPOLL_USED.swap(false, Ordering::SeqCst);
        guard.prepare_scan();
        let fd_key = WaitKey::EventFd(0x7777_0001);
        epoll_ctl_add(
            &ep,
            10,
            fd_key,
            1,
            EpollTarget::EventFd {
                eventfd_id: 0x7777_0001,
            },
            EPOLLIN,
            10,
        )
        .expect("epoll_ctl_add");
        assert_eq!(
            guard.wait_with_timeout(Some(1_000_000)),
            net::WaitOutcome::Woken
        );

        guard.prepare_scan();
        epoll_ctl_mod(&ep, 10, fd_key, false, EPOLLIN | EPOLLOUT, 11).expect("epoll_ctl_mod");
        assert_eq!(
            guard.wait_with_timeout(Some(1_000_000)),
            net::WaitOutcome::Woken
        );
        if saved_nested {
            NESTED_EPOLL_USED.store(true, Ordering::SeqCst);
        }

        // Write-lock contention on EPOLL_TABLE must return None (so try_notify_wait_key
        // signals callers like evdev to retry rather than silently dropping the wakeup).
        {
            let _write = EPOLL_TABLE.write();
            assert_eq!(try_notify_epoll_instance(ep.id, false), None);
        }
        assert!(try_notify_epoll_instance(ep.id, false).is_some());

        drop(guard);
        close_epoll_instance(ep.id);
    }

    #[test]
    fn epoll_ctl_index_work_is_separate_from_wait_snapshot() {
        extern crate std;
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = create_epoll_instance().unwrap();
        let efd = crate::event_fd::create_eventfd(1, false, false).unwrap();
        let key = WaitKey::EventFd(efd.id);
        let take_visits = || {
            let mut inner = ep.inner.lock();
            (
                core::mem::take(&mut inner.watches.index_visits),
                inner.watches.order_visits.take(),
            )
        };

        // Use aliases of one live source to isolate registration work from
        // wait-key fanout. The old vector performed n*(n-1)/2 comparisons on
        // ADD, n*(n+1)/2 on MOD, and n*(n-1)/2 shifts on FIFO DEL.
        const N: usize = EPOLL_MAX_WATCHES;
        for fd in 0..N as i32 {
            epoll_ctl_add(
                &ep,
                fd,
                key,
                42,
                EpollTarget::EventFd { eventfd_id: efd.id },
                EPOLLIN,
                0,
            )
            .unwrap();
        }
        let (add, scans) = take_visits();
        assert_eq!(scans, 0);
        for fd in (0..N as i32).rev() {
            epoll_ctl_mod(
                &ep,
                fd,
                key,
                false,
                EPOLLIN | EPOLLET | EPOLLONESHOT,
                fd as u64,
            )
            .unwrap();
        }
        let (modify, scans) = take_visits();
        assert_eq!(scans, 0);

        let mut events = [ReadyEpollEvent::default(); N];
        assert_eq!(ep.collect_ready_events(N, &mut events), Ok(N));
        assert!(events.iter().enumerate().all(|(i, ev)| ev.data == i as u64));
        let (wait_index, wait_scan) = take_visits();
        assert_eq!((wait_index, wait_scan), (0, N));

        for fd in 0..N as i32 {
            epoll_ctl_del(&ep, fd, key, false).unwrap();
        }
        let (delete, scans) = take_visits();
        assert_eq!(scans, 0);
        assert_eq!(ep.inner.lock().watches.capacity(), 0);
        std::println!("epoll registrations n={N}: ADD={add}, MOD={modify}, DEL={delete} index visits, wait={wait_scan} snapshot visits");
        for visits in [add, modify, delete] {
            assert!(
                (N..=N * 10).contains(&visits),
                "unexpected index work {visits}"
            );
        }
        close_epoll_instance(ep.id);
        crate::event_fd::close_eventfd(efd.id);
    }

    #[test]
    fn epoll_ctl_reused_slot_rejects_stale_oneshot_rollback() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = create_epoll_instance().unwrap();
        let old = crate::event_fd::create_eventfd(1, false, false).unwrap();
        let new = crate::event_fd::create_eventfd(1, false, false).unwrap();
        let interest = EPOLLIN | EPOLLET | EPOLLONESHOT;
        let add = |fd, id, data| {
            epoll_ctl_add(
                &ep,
                fd,
                WaitKey::EventFd(id),
                42,
                EpollTarget::EventFd { eventfd_id: id },
                interest,
                data,
            )
            .unwrap();
        };
        add(10, old.id, 10);
        add(11, old.id, 11);
        let mut out = [ReadyEpollEvent::default(); 2];
        let err = ep.collect_ready_events_with_commit(1, &mut out, |claimed| {
            assert_eq!(claimed[0].data, 10);
            epoll_ctl_del(&ep, 10, WaitKey::EventFd(old.id), false).unwrap();
            // Force vacant-slot reuse. Both the stale and replacement claims
            // have mod_gen=0 and claim_seq=1, only their watch IDs differ.
            ep.inner.lock().watches.fail_growth = true;
            add(10, new.id, 20);
            assert_eq!(
                epoll_ctl_mod(&ep, 10, WaitKey::EventFd(old.id), false, interest, 0),
                Err(SyscallError::ENOENT)
            );
            let mut newer = [ReadyEpollEvent::default(); 2];
            assert_eq!(ep.collect_ready_events(2, &mut newer), Ok(2));
            assert_eq!(newer.map(|e| e.data), [20, 11]);
            Err(SyscallError::EFAULT)
        });
        assert_eq!(err, Err(SyscallError::EFAULT));
        assert_eq!(ep.collect_ready_events(2, &mut out), Ok(0));
        epoll_ctl_mod(&ep, 10, WaitKey::EventFd(new.id), false, interest, 30).unwrap();
        assert_eq!(ep.collect_ready_events(2, &mut out), Ok(1));
        assert_eq!(out[0].data, 30);
        assert_eq!(ep.collect_ready_events(2, &mut out), Ok(0));
        close_epoll_instance(ep.id);
        crate::event_fd::close_eventfd(old.id);
        crate::event_fd::close_eventfd(new.id);
    }

    #[test]
    fn epoll_ctl_index_failure_identity_and_long_common_prefix() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        struct CloseEpollGuard(u64);
        impl Drop for CloseEpollGuard {
            fn drop(&mut self) {
                close_epoll_instance(self.0);
            }
        }
        let ep = create_epoll_instance().unwrap();
        let ep_guard = CloseEpollGuard(ep.id);
        let active = TOTAL_EPOLL_WATCHES.load(Ordering::Acquire);
        let subs = wait_key::active_epoll_subs_for_test();
        // Real evdev clients can close concurrently and detach their own watches.
        // Use high synthetic Evdev client IDs so concurrent `evdev` tests
        // dropping real low-numbered clients (1, 2, ...) cannot detach these
        // watches via `EvdevClientInner::drop -> detach_watches_for_evdev_client`.
        let evdev = WaitKey::Evdev(0);
        const SYNTH_EVDEV_CLIENT_1: u64 = 0x1000_0001;
        const SYNTH_EVDEV_CLIENT_2: u64 = 0x1000_0002;
        let add_client = |client_id| {
            epoll_ctl_add(
                &ep,
                9,
                evdev,
                42,
                EpollTarget::Evdev { client_id },
                EPOLLIN,
                client_id,
            )
        };
        ep.inner.lock().watches.fail_growth = true;
        assert_eq!(add_client(SYNTH_EVDEV_CLIENT_1), Err(SyscallError::ENOMEM));
        assert_eq!(ep.dedup_stats_for_test(), (0, 0));
        assert_eq!(TOTAL_EPOLL_WATCHES.load(Ordering::Acquire), active);
        assert_eq!(wait_key::active_epoll_subs_for_test(), subs);
        ep.inner.lock().watches.fail_growth = false;

        add_client(SYNTH_EVDEV_CLIENT_1).unwrap();
        add_client(SYNTH_EVDEV_CLIENT_2).unwrap();
        assert_eq!(add_client(SYNTH_EVDEV_CLIENT_2), Err(SyscallError::EEXIST));
        epoll_ctl_mod_for_target(
            &ep,
            9,
            evdev,
            false,
            Some(SYNTH_EVDEV_CLIENT_2),
            EPOLLIN,
            22,
        )
        .unwrap();
        epoll_ctl_del_for_target(&ep, 9, evdev, false, Some(SYNTH_EVDEV_CLIENT_1)).unwrap();
        assert_eq!(
            epoll_ctl_del_for_target(&ep, 9, evdev, false, Some(SYNTH_EVDEV_CLIENT_1)),
            Err(SyscallError::ENOENT)
        );
        assert_eq!(ep.inner.lock().watches.iter().next().unwrap().data, 22);
        detach_watches_for_evdev_client(SYNTH_EVDEV_CLIENT_2);
        assert_eq!(ep.dedup_stats_for_test(), (0, 0));
        assert_eq!(wait_key::active_epoll_subs_for_test(), subs);

        // The fd cancels the rotated object ID in the first routing word.
        // Use a high synthetic EventFd ID base so concurrent `event_fd` tests
        // closing real low-numbered EventFds cannot detach our watches.
        // Cross the word boundary, promote internal nodes in a permutation,
        // and reuse every vacated slot without conflating any identities.
        const SYNTH_EVENTFD_BASE: u64 = 0x1000_0000;
        let add = |i: u64| {
            let eid = SYNTH_EVENTFD_BASE + i;
            epoll_ctl_add(
                &ep,
                (eid * 2) as i32,
                WaitKey::EventFd(eid),
                42,
                EpollTarget::EventFd { eventfd_id: eid },
                EPOLLIN,
                i,
            )
        };
        for i in 0..96 {
            add(i).unwrap();
        }
        for j in 0..96 {
            let i = j * 37 % 96;
            let eid = SYNTH_EVENTFD_BASE + i;
            epoll_ctl_del(&ep, (eid * 2) as i32, WaitKey::EventFd(eid), false).unwrap();
            add(i).unwrap();
        }
        for i in 0..96 {
            let eid = SYNTH_EVENTFD_BASE + i;
            assert_eq!(add(i), Err(SyscallError::EEXIST));
            epoll_ctl_mod(
                &ep,
                (eid * 2) as i32,
                WaitKey::EventFd(eid),
                false,
                EPOLLOUT,
                i + 1,
            )
            .unwrap();
        }
        assert!(ep
            .inner
            .lock()
            .watches
            .iter()
            .enumerate()
            .all(|(j, w)| w.data == (j * 37 % 96 + 1) as u64));
        drop(ep_guard);
        assert_eq!(TOTAL_EPOLL_WATCHES.load(Ordering::Acquire), active);
        assert_eq!(wait_key::active_epoll_subs_for_test(), subs);
    }

    #[test]
    fn issue_908_console_close_remains_process_local() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ep = create_epoll_instance().unwrap();
        for (fd, key) in [(0, WaitKey::ConsoleStdin), (1, WaitKey::ConsoleOut)] {
            epoll_ctl_add(
                &ep,
                fd,
                key,
                908,
                EpollTarget::Console {
                    readable: fd == 0,
                    writable: fd == 1,
                },
                EPOLLIN,
                1,
            )
            .unwrap();
            detach_watches_for_closed_fd(909, key, false);
            assert_eq!(ep.inner.lock().watches.len(), 1);
            detach_watches_for_closed_fd(908, key, false);
            assert!(ep.inner.lock().watches.is_empty());
        }
        close_epoll_instance(ep.id);
    }

    #[test]
    fn epoll_indexed_claim_rollback_and_targeted_close_detach() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1) Create an unrelated epoll instance and an active watched epoll instance.
        let ep_unrelated = create_epoll_instance().expect("create unrelated epoll");
        let ep_watched = create_epoll_instance().expect("create watched epoll");

        let unrelated_key = WaitKey::EventFd(0x8888_0001);
        let watched_key = WaitKey::EventFd(0x8888_0002);
        let unwatched_key = WaitKey::EventFd(0x8888_0003);

        epoll_ctl_add(
            &ep_unrelated,
            5,
            unrelated_key,
            10,
            EpollTarget::EventFd {
                eventfd_id: 0x8888_0001,
            },
            EPOLLIN,
            5,
        )
        .expect("add unrelated watch");

        // Add 40 watches (exceeding DRAIN_BATCH = 32) on `watched_key` interleaved
        // with 4 keeper watches on a distinct key to verify multi-batch O(n) drain
        // preserves exact watch_id-sorted order.
        let keeper_key = WaitKey::EventFd(0x8888_0004);
        for i in 0..40i32 {
            epoll_ctl_add(
                &ep_watched,
                100 + i,
                watched_key,
                42,
                EpollTarget::EventFd {
                    eventfd_id: 0x8888_0002,
                },
                EPOLLIN | EPOLLONESHOT,
                (100 + i) as u64,
            )
            .expect("add watched");
            if i % 10 == 0 {
                epoll_ctl_add(
                    &ep_watched,
                    200 + i,
                    keeper_key,
                    42,
                    EpollTarget::EventFd {
                        eventfd_id: 0x8888_0004,
                    },
                    EPOLLIN,
                    (200 + i) as u64,
                )
                .expect("add keeper");
            }
        }

        // Verify watch_ids are strictly increasing.
        {
            let inner = ep_watched.inner.lock();
            assert!(inner
                .watches
                .iter()
                .map(|w| w.watch_id)
                .is_sorted_by(|a, b| a < b));
        }

        // 2) Hold `ep_unrelated.inner.lock()` on the CURRENT thread while calling
        //    detach for BOTH an unwatched FD and `watched_key`. If detach still
        //    scanned all epoll instances, acquiring `ep_unrelated.inner.lock()`
        //    recursively here would deadlock immediately; returning cleanly proves
        //    unrelated epoll instances are never touched.
        {
            let _unrelated_held = ep_unrelated.inner.lock();
            detach_watches_for_closed_fd(42, unwatched_key, false);
            detach_watches_for_closed_fd(42, watched_key, false);
            assert_eq!(ep_watched.inner.lock().watches.len(), 44);
            detach_watches_for_wait_key(unwatched_key);
            detach_watches_for_wait_key(watched_key);
        }

        // Only the 4 keeper watches remain on `ep_watched`, still strictly sorted
        // by `watch_id`.
        {
            let inner = ep_watched.inner.lock();
            assert_eq!(inner.watches.len(), 4);
            assert!(inner
                .watches
                .iter()
                .map(|w| w.watch_id)
                .is_sorted_by(|a, b| a < b));
            assert!(inner.watches.iter().all(|w| w.wait_key == keeper_key));
        }

        // 3) Verify claim with maxevents = 1 and EFAULT rollback over many ready
        //    watches (using real eventfds so readiness probes return EPOLLIN).
        let efd = crate::event_fd::create_eventfd(1, false, false).expect("create ready eventfd");
        let efd_id = efd.id;
        let efd_key = WaitKey::EventFd(efd_id);
        let ep_ready = create_epoll_instance().expect("create ready epoll");
        for i in 0..40i32 {
            epoll_ctl_add(
                &ep_ready,
                300 + i,
                efd_key,
                99,
                EpollTarget::EventFd { eventfd_id: efd_id },
                EPOLLIN | EPOLLONESHOT,
                (300 + i) as u64,
            )
            .expect("add ready watch");
        }

        // maxevents = 1 delivers exactly 1 event and arms ONESHOT on only 1 watch.
        let mut one = [ReadyEpollEvent { events: 0, data: 0 }; 1];
        let n1 = ep_ready
            .collect_ready_events(1, &mut one)
            .expect("collect maxevents=1");
        assert_eq!(n1, 1);
        assert_eq!(one[0].data, 300);

        // Simulated EFAULT during commit rolls back ONESHOT on all claimed watches.
        let mut many = [ReadyEpollEvent { events: 0, data: 0 }; 16];
        let err =
            ep_ready.collect_ready_events_with_commit(16, &mut many, |_| Err(SyscallError::EFAULT));
        assert_eq!(err, Err(SyscallError::EFAULT));

        // After rollback, all remaining 39 watches (301..339) are still deliverable.
        let mut all = [ReadyEpollEvent { events: 0, data: 0 }; 40];
        let n_rest = ep_ready
            .collect_ready_events(40, &mut all)
            .expect("collect after rollback");
        assert_eq!(n_rest, 39);

        close_epoll_instance(ep_ready.id);
        close_epoll_instance(ep_watched.id);
        close_epoll_instance(ep_unrelated.id);
        crate::event_fd::close_eventfd(efd_id);
        drop(efd);
    }

    /// Regression test for #442 (`kc-events-tty-5`): per-host-UID epoll
    /// instance quotas prevent one unprivileged UID (or unmapped userns UID)
    /// from exhausting the global table, reserve headroom for host root, and
    /// preserve accurate UID accounting across recycle-pool reuse and close.
    #[test]
    fn epoll_per_uid_instance_quota_and_root_reserve() {
        let _wait_key = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        // 1) Pure quota boundary checks (no mass SocketObject allocations).
        assert_eq!(
            check_epoll_instance_quota(
                EPOLL_MAX_INSTANCES_PER_UID - 1,
                EPOLL_MAX_INSTANCES_PER_UID - 1,
                1000,
            ),
            Ok(())
        );
        assert_eq!(
            check_epoll_instance_quota(
                EPOLL_MAX_INSTANCES_PER_UID,
                EPOLL_MAX_INSTANCES_PER_UID,
                1000,
            ),
            Err(SyscallError::EMFILE)
        );
        // Unmapped userns sentinel UID (`u32::MAX`) is treated as non-root.
        assert_eq!(
            check_epoll_instance_quota(
                EPOLL_MAX_INSTANCES_PER_UID,
                EPOLL_MAX_INSTANCES_PER_UID,
                u32::MAX,
            ),
            Err(SyscallError::EMFILE)
        );
        // Another unprivileged UID can still allocate when UID 1000 is at cap.
        assert_eq!(
            check_epoll_instance_quota(EPOLL_MAX_INSTANCES_PER_UID, 0, 1001),
            Ok(())
        );
        // Root reserve blocks unprivileged UIDs once only root headroom remains,
        // while host root (UID 0) can allocate up to EPOLL_MAX_INSTANCES - 1.
        let unpriv_ceiling = EPOLL_MAX_INSTANCES - EPOLL_ROOT_RESERVE_INSTANCES;
        assert_eq!(
            check_epoll_instance_quota(unpriv_ceiling - 1, 0, 1002),
            Ok(())
        );
        assert_eq!(
            check_epoll_instance_quota(unpriv_ceiling, 0, 1002),
            Err(SyscallError::EMFILE)
        );
        assert_eq!(check_epoll_instance_quota(unpriv_ceiling, 0, 0), Ok(()));
        assert_eq!(
            check_epoll_instance_quota(EPOLL_MAX_INSTANCES - 1, EPOLL_MAX_INSTANCES - 1, 0),
            Ok(())
        );
        assert_eq!(
            check_epoll_instance_quota(EPOLL_MAX_INSTANCES, EPOLL_MAX_INSTANCES, 0),
            Err(SyscallError::EMFILE)
        );

        // 2) Live end-to-end accounting across distinct UIDs + recycle reuse.
        let uid_a = 42_001;
        let uid_b = 42_002;
        let ep_a1 = create_epoll_instance_for_host_uid(uid_a).expect("create ep_a1");
        let ep_a2 = create_epoll_instance_for_host_uid(uid_a).expect("create ep_a2");
        let ep_b1 = create_epoll_instance_for_host_uid(uid_b).expect("create ep_b1");
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_a), 2);
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_b), 1);

        // Close ep_a1 (may enter recycle pool) and create a new instance for uid_b.
        let a1_id = ep_a1.id;
        drop(ep_a1);
        close_epoll_instance(a1_id);
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_a), 1);

        let ep_b2 = create_epoll_instance_for_host_uid(uid_b).expect("create ep_b2");
        assert_eq!(ep_b2.quota_host_uid, uid_b);
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_a), 1);
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_b), 2);

        let a2_id = ep_a2.id;
        let b1_id = ep_b1.id;
        let b2_id = ep_b2.id;
        drop(ep_a2);
        drop(ep_b1);
        drop(ep_b2);
        close_epoll_instance(a2_id);
        close_epoll_instance(b1_id);
        close_epoll_instance(b2_id);
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_a), 0);
        assert_eq!(EPOLL_TABLE.read().uid_count(uid_b), 0);
    }

    #[test]
    fn nested_epoll_graph_check_visits_only_reachable_subgraph() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Tenant A builds 48 unrelated epoll instances with nested edges.
        let uid_a = 43_001;
        let uid_b = 43_002;
        let mut tenant_a_ids = alloc::vec::Vec::new();
        for _ in 0..24 {
            let p = create_epoll_instance_for_host_uid(uid_a).expect("tenant A parent");
            let c = create_epoll_instance_for_host_uid(uid_a).expect("tenant A child");
            epoll_ctl_add(
                &p,
                10,
                WaitKey::Epoll(c.id),
                1,
                EpollTarget::Epoll { epoll_id: c.id },
                EPOLLIN,
                c.id,
            )
            .expect("tenant A nested link");
            tenant_a_ids.push(p.id);
            tenant_a_ids.push(c.id);
        }

        // Tenant B links two fresh epoll instances; graph validation must visit
        // ONLY B's two reachable nodes and touch ZERO of Tenant A's instances.
        let b_parent = create_epoll_instance_for_host_uid(uid_b).expect("tenant B parent");
        let b_child = create_epoll_instance_for_host_uid(uid_b).expect("tenant B child");
        EPOLL_GRAPH_CHECK_VISITS.store(0, Ordering::SeqCst);
        epoll_ctl_add(
            &b_parent,
            20,
            WaitKey::Epoll(b_child.id),
            2,
            EpollTarget::Epoll {
                epoll_id: b_child.id,
            },
            EPOLLIN,
            0xB2,
        )
        .expect("tenant B nested link");
        let visits = EPOLL_GRAPH_CHECK_VISITS.load(Ordering::SeqCst);
        assert!(
            visits <= 2,
            "nested epoll check scanned unrelated instances: visited {visits} nodes"
        );

        close_epoll_instance(b_parent.id);
        close_epoll_instance(b_child.id);
        for id in tenant_a_ids {
            close_epoll_instance(id);
        }
    }

    #[test]
    fn closing_one_of_two_pidfds_detaches_only_closed_watch() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Register a live target PCB in PROCESS_TABLE so both pidfds start non-ready.
        let [target_pid] = crate::process::reserve_test_pids::<1>();
        let target_pcb = crate::process::Process::try_new_pcb(
            target_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("pidfd_ep_target", ""),
            1,
        )
        .expect("create target pcb");
        let (target_gen, target_group) = {
            let task = target_pcb.lock();
            (task.generation, Arc::downgrade(&task.thread_group))
        };
        crate::process::insert_process_for_test(target_pid, Arc::clone(&target_pcb));

        let pfd_a =
            crate::event_fd::create_pidfd(target_pid, target_gen, target_group.clone(), false)
                .expect("create pidfd A");
        let pfd_b =
            crate::event_fd::create_pidfd(target_pid, target_gen, target_group.clone(), false)
                .expect("create pidfd B");
        let ep = create_epoll_instance().expect("create epoll");

        epoll_ctl_add(
            &ep,
            10,
            WaitKey::PidFd(target_pid as u64),
            1,
            EpollTarget::PidFd { pidfd_id: pfd_a.id },
            EPOLLIN,
            0xA001,
        )
        .expect("add pidfd A");
        epoll_ctl_add(
            &ep,
            11,
            WaitKey::PidFd(target_pid as u64),
            1,
            EpollTarget::PidFd { pidfd_id: pfd_b.id },
            EPOLLIN,
            0xB002,
        )
        .expect("add pidfd B");

        let mut ev = [ReadyEpollEvent::default(); 4];
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        // Close pidfd A while pidfd B stays open: watch for A must detach so
        // epoll_wait returns 0 events (no permanent stale EPOLLIN|EPOLLERR|EPOLLHUP).
        crate::event_fd::close_pidfd(pfd_a.id);
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        // Mark target exited: remaining watch for pidfd B must still fire!
        target_pcb.lock().state = crate::process::ProcessState::Terminated;
        let n = ep.collect_ready_events(4, &mut ev).unwrap();
        assert_eq!(n, 1);
        assert_eq!(ev[0].data, 0xB002);
        assert_ne!(ev[0].events & EPOLLIN, 0);

        crate::event_fd::close_pidfd(pfd_b.id);
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        // Two distinct pidfds for the same target reused on the SAME fd number
        // must have distinct WatchKeys (no spurious EEXIST, MOD/DEL target only
        // the matching pidfd_id), and `try_pin_pidfd` must defer final detach
        // across a concurrent close until the pin drops.
        let pfd_c =
            crate::event_fd::create_pidfd(target_pid, target_gen, target_group.clone(), false)
                .expect("create pidfd C");
        let pfd_d =
            crate::event_fd::create_pidfd(target_pid, target_gen, target_group.clone(), false)
                .expect("create pidfd D");
        epoll_ctl_add(
            &ep,
            10,
            WaitKey::PidFd(target_pid as u64),
            1,
            EpollTarget::PidFd { pidfd_id: pfd_c.id },
            EPOLLIN,
            0xC003,
        )
        .expect("add pidfd C on fd 10");
        epoll_ctl_add(
            &ep,
            10,
            WaitKey::PidFd(target_pid as u64),
            1,
            EpollTarget::PidFd { pidfd_id: pfd_d.id },
            EPOLLIN,
            0xD004,
        )
        .expect("add pidfd D on recycled fd 10 without EEXIST");
        epoll_ctl_mod_for_target(
            &ep,
            10,
            WaitKey::PidFd(target_pid as u64),
            false,
            Some(pfd_d.id),
            EPOLLIN,
            0xD044,
        )
        .expect("mod pidfd D only");
        epoll_ctl_del_for_target(
            &ep,
            10,
            WaitKey::PidFd(target_pid as u64),
            false,
            Some(pfd_c.id),
        )
        .expect("del pidfd C only");
        let n2 = ep.collect_ready_events(4, &mut ev).unwrap();
        assert_eq!(n2, 1);
        assert_eq!(ev[0].data, 0xD044);

        // Simulate `EPOLL_CTL_ADD` pin racing final `close(pidfd)`: decrementing
        // the FD refcount while pinned leaves the pidfd registered until pin drop,
        // which then runs `close_pidfd` + `detach_watches_for_pidfd`.
        let pin = crate::event_fd::try_pin_pidfd(pfd_d.id).expect("pin live pidfd D");
        assert_eq!(pfd_d.decrement_refcount(), 1);
        assert!(crate::event_fd::get_pidfd(pfd_d.id).is_some());
        drop(pin);
        assert!(crate::event_fd::get_pidfd(pfd_d.id).is_none());
        assert!(crate::event_fd::try_pin_pidfd(pfd_d.id).is_none());
        assert_eq!(ep.collect_ready_events(4, &mut ev).unwrap(), 0);

        crate::event_fd::close_pidfd(pfd_c.id);
        close_epoll_instance(ep.id);
        crate::process::remove_process_for_test(target_pid, &target_pcb);
    }

    /// Regression test for PR #498: `collect_ready_events_mode(..., leaf = true)`
    /// must return `Err(SyscallError::EAGAIN)` without invoking the commit closure
    /// for nested epoll targets and for `FastOrGeneral::General` cases (multiple
    /// watches or `EPOLLET`).
    #[test]
    fn epoll_leaf_fast_path_defers_nested_epoll_and_general_cases() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // 1. Single nested epoll watch -> `leaf = true` defers with EAGAIN.
        let outer = create_epoll_instance().expect("outer epoll");
        let inner = create_epoll_instance().expect("inner epoll");
        epoll_ctl_add(
            &outer,
            10,
            WaitKey::Epoll(inner.id),
            1,
            EpollTarget::Epoll { epoll_id: inner.id },
            EPOLLIN,
            inner.id,
        )
        .expect("add nested epoll");
        let mut out = [ReadyEpollEvent::default(); 4];
        assert_eq!(
            outer.collect_ready_events_mode(1, &mut out, true, |_| {
                panic!("leaf fast path must not commit nested epoll")
            }),
            Err(SyscallError::EAGAIN)
        );
        close_epoll_instance(outer.id);
        close_epoll_instance(inner.id);

        // 2. Two watches (`FastOrGeneral::General`) -> `leaf = true` defers with EAGAIN.
        let multi = create_epoll_instance().expect("multi epoll");
        epoll_ctl_add(
            &multi,
            20,
            WaitKey::ConsoleStdin,
            1,
            EpollTarget::Console {
                readable: true,
                writable: false,
            },
            EPOLLIN,
            20,
        )
        .expect("add watch 1");
        epoll_ctl_add(
            &multi,
            21,
            WaitKey::ConsoleOut,
            1,
            EpollTarget::Console {
                readable: false,
                writable: true,
            },
            EPOLLOUT,
            21,
        )
        .expect("add watch 2");
        assert_eq!(
            multi.collect_ready_events_mode(2, &mut out, true, |_| {
                panic!("leaf fast path must not commit multi-watch General case")
            }),
            Err(SyscallError::EAGAIN)
        );
        close_epoll_instance(multi.id);

        // 3. Single `EPOLLET` watch (`FastOrGeneral::General`) -> `leaf = true` defers with EAGAIN.
        let et_ep = create_epoll_instance().expect("et epoll");
        epoll_ctl_add(
            &et_ep,
            30,
            WaitKey::ConsoleOut,
            1,
            EpollTarget::Console {
                readable: false,
                writable: true,
            },
            EPOLLOUT | EPOLLET,
            30,
        )
        .expect("add EPOLLET watch");
        assert_eq!(
            et_ep.collect_ready_events_mode(1, &mut out, true, |_| {
                panic!("leaf fast path must not commit EPOLLET General case")
            }),
            Err(SyscallError::EAGAIN)
        );
        close_epoll_instance(et_ep.id);
    }

    /// Regression test for PR #498: `EpollProbeScan::step()` checks
    /// `wait_should_abort(pid)` every 64 probes (returning latched `EINTR`),
    /// and `EpollProbeScan::poll()` reports `ENOMEM` when memo overflow
    /// allocation fails with `report_oom == true`.
    #[test]
    fn epoll_probe_scan_aborts_on_signal_at_64_probes_and_reports_oom() {
        use mm::heap_admission::{set_current_owner, try_reserve_owned, HeapOwner};

        let _epoll_lock = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        struct OwnerGuard;
        impl Drop for OwnerGuard {
            fn drop(&mut self) {
                set_current_owner(None);
            }
        }
        let [pid] = crate::process::reserve_test_pids::<1>();
        let pcb = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("ep-scan", ""),
            120,
        )
        .expect("ep-scan pcb");
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let prev = table[pid].replace(Arc::clone(&pcb));
            drop(prev);
        }
        struct ProcCleanup(crate::process::ProcessId, crate::process::ProcessArc);
        impl Drop for ProcCleanup {
            fn drop(&mut self) {
                crate::process::remove_process_for_test(self.0, &self.1);
            }
        }
        let _proc_cleanup = ProcCleanup(pid, Arc::clone(&pcb));

        // 1. Pending kill -> step() succeeds for probes 1..=63 and returns
        //    latched EINTR at probe 64 and thereafter.
        pcb.lock().pending_kill.store(true, Ordering::Release);
        assert!(crate::process::wait_should_abort(pid));
        let mut scan = EpollProbeScan::new(Some(pid));
        for i in 0..63 {
            assert_eq!(
                scan.step(),
                Ok(()),
                "probe {} must not abort before 64",
                i + 1
            );
        }
        assert_eq!(
            scan.step(),
            Err(SyscallError::EINTR),
            "64th probe must check wait_should_abort and return EINTR"
        );
        assert_eq!(
            scan.step(),
            Err(SyscallError::EINTR),
            "EINTR error must stay latched on subsequent step() calls"
        );
        pcb.lock().pending_kill.store(false, Ordering::Release);
        assert!(!crate::process::wait_should_abort(pid));

        // 2. Overflow memo insertion OOM with `report_oom == true` returns ENOMEM.
        struct CloseEpollGuard(alloc::vec::Vec<u64>);
        impl Drop for CloseEpollGuard {
            fn drop(&mut self) {
                for id in self.0.drain(..) {
                    close_epoll_instance(id);
                }
            }
        }
        let mut epoll_cleanup = CloseEpollGuard(alloc::vec::Vec::new());
        let root = create_epoll_instance().expect("root epoll");
        epoll_cleanup.0.push(root.id);
        let mut children = alloc::vec::Vec::new();
        for i in 0..10usize {
            let child = create_epoll_instance().expect("child epoll");
            epoll_cleanup.0.push(child.id);
            epoll_ctl_add(
                &root,
                (100 + i) as i32,
                WaitKey::Epoll(child.id),
                1,
                EpollTarget::Epoll { epoll_id: child.id },
                EPOLLIN,
                child.id,
            )
            .expect("add child epoll");
            children.push(child);
        }

        // Pre-populate all 8 inline memo slots with empty children BEFORE
        // exhausting `owner` so the 9th child bypasses `items.try_reserve_exact`
        // (empty watch set) and fails strictly inside `self.overflow.try_insert`.
        let mut oom_scan = EpollProbeScan::new(Some(pid));
        for child in &children[..8] {
            assert!(!oom_scan.poll(child).expect("inline memo populate").readable);
        }
        assert!(
            oom_scan.inline.iter().all(Option::is_some),
            "all 8 inline memo slots must be populated before overflow OOM probe"
        );

        let owner = HeapOwner::try_new_for_uid(59_497).expect("private owner");
        set_current_owner(Some(Arc::clone(&owner)));
        let _owner_guard = OwnerGuard;
        // Exhaust this private owner's non_exec ceiling via Pipe/RamFs/Coverage
        // so global BlockingIo/CoreProcess budgets stay intact for parallel tests.
        let fill_total = mm::heap_admission::runtime_owner_non_exec_bytes()
            .saturating_sub(owner.snapshot().used_bytes);
        let p_part = (fill_total / 2).min(256 * 1024);
        let r_part = (fill_total - p_part) / 2;
        let c_part = fill_total - p_part - r_part;
        let ballast = (
            try_reserve_owned(HeapClass::Pipe, p_part, Some(Arc::clone(&owner)))
                .expect("pipe filler"),
            try_reserve_owned(HeapClass::RamFs, r_part, Some(Arc::clone(&owner)))
                .expect("ramfs filler"),
            try_reserve_owned(HeapClass::Coverage, c_part, Some(Arc::clone(&owner)))
                .expect("cov filler"),
        );
        assert!(
            try_reserve_owned(HeapClass::BlockingIo, 1, Some(Arc::clone(&owner))).is_err(),
            "BlockingIo owner budget must be exhausted"
        );

        assert_eq!(
            oom_scan.poll(&children[8]),
            Err(SyscallError::ENOMEM),
            "spilling past 8 inline memo slots under BlockingIo OOM must report ENOMEM"
        );
        assert!(
            oom_scan.overflow.is_empty(),
            "failed overflow memo insert must leave overflow map empty"
        );

        drop(ballast);
        drop(_owner_guard);
        drop(epoll_cleanup);
    }

    #[test]
    fn nested_epoll_graph_check_advances_cursor_across_non_epoll_watches_and_detects_cycles() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu_serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        // Build `ep_grandparent -> ep_parent -> ep_leaf` where `ep_parent` holds
        // >16 (17 before + 4 after = 21) non-epoll watches alongside its nested
        // epoll watch. All filler watches share one `WaitKey::EventFd` via
        // distinct FD numbers (like `dup()`), exercising `inner.watches` cursor
        // advancement across >16 non-epoll watches without permanently expanding
        // `WAIT_KEY_HUB`'s `SocketObject` map.
        const FILLER_EFD_ID: u64 = 882_100;
        let ep_grandparent = create_epoll_instance().expect("ep_grandparent");
        let ep_parent = create_epoll_instance().expect("ep_parent");
        let ep_leaf = create_epoll_instance().expect("ep_leaf");

        // Add 17 non-epoll watches (> 16) before adding the nested epoll watch.
        for i in 0..17i32 {
            epoll_ctl_add(
                &ep_parent,
                100 + i,
                WaitKey::EventFd(FILLER_EFD_ID),
                1,
                EpollTarget::EventFd {
                    eventfd_id: FILLER_EFD_ID,
                },
                EPOLLIN,
                (100 + i) as u64,
            )
            .expect("add non-epoll pre watch");
        }

        // Add nested epoll watch `ep_parent -> ep_leaf`.
        epoll_ctl_add(
            &ep_parent,
            500,
            WaitKey::Epoll(ep_leaf.id),
            1,
            EpollTarget::Epoll {
                epoll_id: ep_leaf.id,
            },
            EPOLLIN,
            500,
        )
        .expect("link ep_parent -> ep_leaf");

        // Add 4 more non-epoll watches after the nested epoll watch.
        for i in 0..4i32 {
            epoll_ctl_add(
                &ep_parent,
                200 + i,
                WaitKey::EventFd(FILLER_EFD_ID),
                1,
                EpollTarget::EventFd {
                    eventfd_id: FILLER_EFD_ID,
                },
                EPOLLIN,
                (200 + i) as u64,
            )
            .expect("add non-epoll post watch");
        }

        // 1. Linking `ep_grandparent -> ep_parent` exercises
        //    `check_nested_epoll_acyclic_and_depth` scanning `ep_parent` past all
        //    44 non-epoll watches to discover `ep_leaf` (depth 2 <= EPOLL_MAX_DEPTH).
        assert_eq!(
            epoll_ctl_add(
                &ep_grandparent,
                600,
                WaitKey::Epoll(ep_parent.id),
                1,
                EpollTarget::Epoll {
                    epoll_id: ep_parent.id,
                },
                EPOLLIN,
                600,
            ),
            Ok(())
        );

        // 2. Attempting a cycle back through `ep_parent` (`ep_leaf -> ep_grandparent`
        //    and `ep_leaf -> ep_parent`) MUST be detected and rejected with ELOOP.
        assert_eq!(
            epoll_ctl_add(
                &ep_leaf,
                601,
                WaitKey::Epoll(ep_grandparent.id),
                1,
                EpollTarget::Epoll {
                    epoll_id: ep_grandparent.id,
                },
                EPOLLIN,
                601,
            ),
            Err(SyscallError::ELOOP),
            "cycle ep_leaf -> ep_grandparent -> ep_parent -> ep_leaf must return ELOOP"
        );
        assert_eq!(
            epoll_ctl_add(
                &ep_leaf,
                602,
                WaitKey::Epoll(ep_parent.id),
                1,
                EpollTarget::Epoll {
                    epoll_id: ep_parent.id,
                },
                EPOLLIN,
                602,
            ),
            Err(SyscallError::ELOOP),
            "cycle ep_leaf -> ep_parent -> ep_leaf must return ELOOP"
        );

        // 3. Depth bound check across `ep_parent` (with its 44 non-epoll watches):
        //    current chain is ep_grandparent -> ep_parent -> ep_leaf (depth 2).
        //    Extend upward to depth 5 (`EPOLL_MAX_DEPTH`) -> Ok, then depth 6 -> ELOOP!
        let ep_d3 = create_epoll_instance().expect("ep_d3");
        let ep_d4 = create_epoll_instance().expect("ep_d4");
        let ep_d5 = create_epoll_instance().expect("ep_d5");
        let ep_d6 = create_epoll_instance().expect("ep_d6");
        for (parent, child, fd) in [
            (&ep_d3, &ep_grandparent, 701),
            (&ep_d4, &ep_d3, 702),
            (&ep_d5, &ep_d4, 703),
        ] {
            assert_eq!(
                epoll_ctl_add(
                    parent,
                    fd,
                    WaitKey::Epoll(child.id),
                    1,
                    EpollTarget::Epoll { epoll_id: child.id },
                    EPOLLIN,
                    fd as u64,
                ),
                Ok(())
            );
        }
        assert_eq!(
            epoll_ctl_add(
                &ep_d6,
                704,
                WaitKey::Epoll(ep_d5.id),
                1,
                EpollTarget::Epoll { epoll_id: ep_d5.id },
                EPOLLIN,
                704,
            ),
            Err(SyscallError::ELOOP),
            "chain exceeding EPOLL_MAX_DEPTH through non-epoll-heavy ep_parent must return ELOOP"
        );

        for id in [
            ep_d6.id,
            ep_d5.id,
            ep_d4.id,
            ep_d3.id,
            ep_grandparent.id,
            ep_parent.id,
            ep_leaf.id,
        ] {
            close_epoll_instance(id);
        }
    }
}

#[cfg(all(test, feature = "host_harness"))]
#[path = "regression_tests/epoll_uid_quota.rs"]
mod uid_quota_regression_tests;
