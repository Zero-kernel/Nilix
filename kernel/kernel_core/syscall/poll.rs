//! Syscall family module: `poll` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// poll/select: poll(7) / select(23) / pselect6(270) / ppoll(271)
//
// Level-triggered readiness SCAN + a bounded tick-granularity wait loop (the
// proven sys_nanosleep shape). No wake-infrastructure changes: latency is
// ~1ms-tick granularity (an efficiency cost only — Safety > Efficiency > Speed).
// The pure ABI/codec/timeout math lives in crate::poll; the stateful machinery
// (classify under the Process lock, probe without it, wait, ABI handlers) is
// here where the Process lock and per-kind probes are reachable.
//
// Design + 7-lens adversarial verify: docs/next-phase-plan.md (M0-6 poll/select).
// ============================================================================

/// Per-fd classification, produced under the Process lock (I1) and probed
/// WITHOUT it. `Socket` carries ONLY Copy ids — NEVER an `Arc<SocketState>`: its
/// `Drop` runs per-namespace uncharge, so parking one here would let that Drop
/// fire under the Process lock and would break the re-resolution-per-tick
/// lifetime rule (see the TEARDOWN/LIFETIME lens + lock_ordering strong-owner
/// enumeration). Re-resolution per tick is therefore mandatory, not a staleness
/// choice.
pub(super) enum FdKind {
    ConsoleDevice {
        readable: bool,
        writable: bool,
    },
    /// fd 0 — stdin (keyboard). Readiness = non-consuming keyboard byte count.
    Stdin,
    /// fd 1/2 — console. Always writable (matches sys_write routing).
    ConsoleOut,
    /// A cross-crate probe (pipe). `write_end` selects which end's status.
    Dyn {
        probe: crate::poll::OwnedPollProbe,
        write_end: bool,
        wait_key: Option<crate::wait_key::WaitKey>,
    },
    /// A live socket fd (cap validated, ns snapshotted under the Process lock).
    Socket {
        socket_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    /// A live AF_UNIX socket fd (cap validated, ns snapshotted under the Process lock).
    UnixSocket {
        unix_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    /// A live AF_NETLINK socket fd (cap validated under the Process lock).
    NetlinkSocket {
        netlink_id: u64,
    },
    /// A live AF_PACKET or AF_INET SOCK_RAW socket fd (cap validated, ns snapshotted under Process lock).
    PacketSocket {
        packet_id: u64,
        caller_ns_id: cap::NamespaceId,
    },
    /// A `/dev/net/tun` fd (Copy-only identifiers).
    TunTap {
        dev_id: u64,
        ns_id: u64,
        ifindex: u32,
    },
    /// A `/dev/fuse` fd (Copy-only connection ID).
    FuseDev {
        conn_id: u64,
    },
    /// A `/dev/input/event0` fd (Copy-only client ID).
    Evdev {
        client_id: u64,
    },
    /// A cgroup v2 PSI pressure control file (`POLLPRI` when its per-open trigger fires).
    CgroupPsi {
        cgroup_id: u64,
        resource: crate::cgroup::PsiResource,
        trigger_id: u64,
    },
    /// A live epoll fd (cap validated under the Process lock).
    Epoll {
        epoll_id: u64,
    },
    /// A live eventfd (cap validated under the Process lock).
    EventFd {
        eventfd_id: u64,
    },
    /// A live timerfd (cap validated under the Process lock).
    TimerFd {
        timerfd_id: u64,
    },
    /// A live signalfd (cap validated under the Process lock).
    SignalFd {
        signalfd_id: u64,
    },
    /// A live pidfd (cap validated under the Process lock).
    PidFd {
        pidfd_id: u64,
        target_tgid: ProcessId,
    },
    /// A PTY open description, including its hangup epoch.
    Pty(crate::pty::PtyEndpointRef),
    /// A socket fd whose capability no longer validates → report IN|ERR|HUP.
    SocketStale,
    /// Linux DEFAULT_POLLMASK (regular files, ns fds, unknown): always ready.
    AlwaysReady,
    /// No fd_table entry → POLLNVAL (poll) / whole-call EBADF (select).
    Nval,
    /// fd < 0 → skipped (revents 0, never counted).
    Skip,
}

impl FdKind {
    #[inline]
    pub(super) fn wait_key(&self) -> Option<crate::wait_key::WaitKey> {
        use crate::wait_key::WaitKey;
        match self {
            Self::ConsoleDevice { readable: true, .. } | Self::Stdin => Some(WaitKey::ConsoleStdin),
            Self::ConsoleDevice { .. } | Self::ConsoleOut => Some(WaitKey::ConsoleOut),
            Self::Dyn { wait_key, .. } => *wait_key,
            Self::Socket { socket_id, .. } => Some(WaitKey::InetSocket(*socket_id)),
            Self::UnixSocket { unix_id, .. } => Some(WaitKey::UnixSocket(*unix_id)),
            Self::NetlinkSocket { netlink_id } => Some(WaitKey::NetlinkSocket(*netlink_id)),
            Self::PacketSocket { packet_id, .. } => Some(WaitKey::PacketSocket(*packet_id)),
            Self::TunTap { dev_id, .. } => (*dev_id != 0).then_some(WaitKey::TunTap(*dev_id)),
            Self::FuseDev { conn_id } => Some(WaitKey::FuseDev(*conn_id)),
            Self::Evdev { .. } => Some(WaitKey::Evdev(0)),
            Self::CgroupPsi { trigger_id, .. } => {
                (*trigger_id != 0).then_some(WaitKey::CgroupPsi(*trigger_id))
            }
            Self::Epoll { epoll_id } => Some(WaitKey::Epoll(*epoll_id)),
            Self::EventFd { eventfd_id } => Some(WaitKey::EventFd(*eventfd_id)),
            Self::TimerFd { timerfd_id } => Some(WaitKey::TimerFd(*timerfd_id)),
            Self::SignalFd { signalfd_id } => Some(WaitKey::SignalFd(*signalfd_id)),
            Self::PidFd { target_tgid, .. } => Some(WaitKey::PidFd(*target_tgid as u64)),
            Self::Pty(ep) => Some(ep.wait_key()),
            Self::SocketStale | Self::AlwaysReady | Self::Nval | Self::Skip => None,
        }
    }
}

/// One polled fd + its resolved readiness for the current scan tick.
pub(super) struct PollEntry {
    pub(super) fd: i32,
    pub(super) events: i16,
    pub(super) revents: i16,
    pub(super) kind: FdKind,
    /// Captured PSI trigger event generation when `revents & POLLPRI != 0`
    /// so consumption happens strictly AFTER successful writeback to userspace.
    pub(super) psi_event_gen: u64,
}

pub(super) fn poll_classify(process: &crate::process::Process, fd: i32) -> FdKind {
    if fd < 0 {
        return FdKind::Skip;
    }
    match process.get_fd(fd) {
        None => FdKind::Nval,
        Some(ops) => poll_classify_ops(process, &**ops),
    }
}

pub(super) fn poll_classify_ops(
    process: &crate::process::Process,
    ops: &dyn crate::process::FileOps,
) -> FdKind {
    if let Some(console) = ops
        .as_any()
        .downcast_ref::<crate::process::ConsoleFile>()
        .copied()
    {
        return if console.readable {
            FdKind::Stdin
        } else {
            FdKind::ConsoleOut
        };
    }
    match ops.poll_arm() {
        crate::poll::PollArm::Console { readable, writable } => {
            FdKind::ConsoleDevice { readable, writable }
        }
        crate::poll::PollArm::AlwaysReady => FdKind::AlwaysReady,
        crate::poll::PollArm::Dyn {
            probe,
            write_end,
            wait_key,
        } => FdKind::Dyn {
            probe,
            write_end,
            wait_key,
        },
        crate::poll::PollArm::Socket { cap_id, socket_id } => {
            // Validate the capability references this socket AND snapshot the
            // caller's net-ns id, all under this ONE Process lock — the probe
            // pass must never re-take the Process lock per socket fd.
            match process.capability_lookup(cap_id) {
                Ok(entry) => match &entry.object {
                    cap::CapObject::Socket(ref h) if h.socket_id == socket_id => FdKind::Socket {
                        socket_id,
                        caller_ns_id: process.net_ns.id(),
                    },
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::UnixSocket { cap_id, unix_id } => {
            match process.capability_lookup(cap_id) {
                Ok(entry) => match &entry.object {
                    cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {
                        FdKind::UnixSocket {
                            unix_id,
                            caller_ns_id: process.net_ns.id(),
                        }
                    }
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::NetlinkSocket { cap_id, netlink_id } => {
            match process.capability_lookup(cap_id) {
                Ok(entry) => match &entry.object {
                    cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {
                        FdKind::NetlinkSocket { netlink_id }
                    }
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::PacketSocket { cap_id, packet_id } => {
            match process.capability_lookup(cap_id) {
                Ok(entry) => match &entry.object {
                    cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {
                        FdKind::PacketSocket {
                            packet_id,
                            caller_ns_id: process.net_ns.id(),
                        }
                    }
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::TunTap {
            dev_id,
            ns_id,
            ifindex,
        } => FdKind::TunTap {
            dev_id,
            ns_id,
            ifindex,
        },
        crate::poll::PollArm::FuseDev { conn_id } => FdKind::FuseDev { conn_id },
        crate::poll::PollArm::Evdev { client_id } => FdKind::Evdev { client_id },
        crate::poll::PollArm::CgroupPsi {
            cgroup_id,
            resource,
            trigger_id,
        } => FdKind::CgroupPsi {
            cgroup_id,
            resource,
            trigger_id,
        },
        crate::poll::PollArm::Pty(ep) => FdKind::Pty(ep),
        crate::poll::PollArm::PosixMq { probe, mq_id, .. } => FdKind::Dyn {
            probe,
            write_end: false,
            wait_key: Some(crate::wait_key::WaitKey::PosixMq(mq_id)),
        },
        crate::poll::PollArm::Epoll { cap_id, epoll_id } => {
            match process.capability_lookup(cap_id) {
                Ok(entry) => match entry.object {
                    cap::CapObject::Epoll(id) if id == epoll_id => FdKind::Epoll { epoll_id },
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::EventFd { cap_id, eventfd_id } => {
            match process.capability_lookup(cap_id) {
                Ok(entry) => match entry.object {
                    cap::CapObject::EventFd(id) if id == eventfd_id => {
                        FdKind::EventFd { eventfd_id }
                    }
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::TimerFd { cap_id, timerfd_id } => {
            match process.capability_lookup(cap_id) {
                Ok(entry) => match entry.object {
                    cap::CapObject::TimerFd(id) if id == timerfd_id => {
                        FdKind::TimerFd { timerfd_id }
                    }
                    _ => FdKind::SocketStale,
                },
                Err(_) => FdKind::SocketStale,
            }
        }
        crate::poll::PollArm::SignalFd {
            cap_id,
            signalfd_id,
        } => match process.capability_lookup(cap_id) {
            Ok(entry) => match entry.object {
                cap::CapObject::SignalFd(id) if id == signalfd_id => {
                    FdKind::SignalFd { signalfd_id }
                }
                _ => FdKind::SocketStale,
            },
            Err(_) => FdKind::SocketStale,
        },
        crate::poll::PollArm::PidFd {
            cap_id,
            pidfd_id,
            target_tgid,
        } => match process.capability_lookup(cap_id) {
            Ok(entry) => match entry.object {
                cap::CapObject::PidFd(id) if id == pidfd_id => FdKind::PidFd {
                    pidfd_id,
                    target_tgid,
                },
                _ => FdKind::SocketStale,
            },
            Err(_) => FdKind::SocketStale,
        },
    }
}

/// Re-snapshot every entry's kind for one scan tick. Step 1 (NO LOCK) resets all
/// kinds to `Nval`, dropping any stale `Arc` probes lock-free. INVARIANT (I3):
/// this drop MUST complete before `get_process`/`proc.lock()` — do NOT merge into
/// the locked fill. It is safe today only because `Pipe` has NO `Drop` impl (a
/// last-`Arc<Pipe>` drop is a pure heap free); if `Pipe` ever gains a `Drop`,
/// revisit this site or a free could run under the Process lock.
pub(super) fn poll_snapshot_kinds(
    pid: ProcessId,
    entries: &mut [PollEntry],
) -> Result<(), SyscallError> {
    poll_snapshot_kinds_with_proc(pid, None, entries)
}

pub(super) fn poll_snapshot_kinds_with_proc(
    pid: ProcessId,
    entry_proc: Option<&ProcessArc>,
    entries: &mut [PollEntry],
) -> Result<(), SyscallError> {
    for e in entries.iter_mut() {
        e.kind = FdKind::Nval;
    }
    // Bound each PCB lock hold and refresh CPU-local lookup after a yield.
    for (batch, chunk) in entries.chunks_mut(64).enumerate() {
        if batch != 0 {
            crate::cond_resched();
            if wait_should_abort(pid) {
                return Err(SyscallError::EINTR);
            }
        }
        let classify = |p: &crate::process::Process| {
            for e in chunk {
                e.kind = poll_classify(p, e.fd);
            }
        };
        if let Some(proc_arc) = entry_proc {
            classify(&proc_arc.lock());
        } else {
            let cpu = cpu_local::current_cpu_id();
            crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| classify(p))
                .ok_or(SyscallError::ESRCH)?;
        }
    }
    Ok(())
}

/// Map a socket's readiness snapshot to pre-mask revents bits.
pub(super) fn sock_readiness_to_bits(readiness: net::SockPollReadiness) -> i16 {
    crate::poll::status_to_bits(&crate::poll::PollStatus {
        readable: readiness.readable,
        writable: readiness.writable,
        hup: readiness.hup,
        err: readiness.err,
        rdhup: readiness.rdhup,
    })
}

/// Compute pre-mask revents for one fd. Holds NO Process lock; at most ONE leaf
/// lock at any instant. For `Socket`, the `Arc<SocketState>` obtained here dies at
/// this call's scope end with no lock held (I2) — `SocketState::drop` runs per-ns
/// uncharge if this was the last ref, which is safe only because it takes leaf
/// locks and we hold none. Interest-masking is applied by the caller (poll_scan
/// via `mask_revents`), so this returns the full computed bits.
pub(super) fn poll_probe(kind: &FdKind) -> i16 {
    use crate::poll::*;
    match kind {
        FdKind::ConsoleDevice { readable, writable } => {
            let output = if *writable && drivers::vga_buffer::serial_tx_user_space_available() {
                POLLOUT | POLLWRNORM
            } else {
                0
            };
            output
                | if *readable {
                    poll_probe(&FdKind::Stdin)
                } else {
                    0
                }
        }
        FdKind::Stdin => {
            if !crate::process::console_input_allowed() {
                POLLERR
            } else if crate::tty::console_input_ready() {
                POLLIN | POLLRDNORM
            } else {
                0
            }
        }
        FdKind::ConsoleOut => {
            if drivers::vga_buffer::serial_tx_user_space_available() {
                POLLOUT | POLLWRNORM
            } else {
                0
            }
        }
        FdKind::Dyn {
            probe, write_end, ..
        } => {
            let st = if *write_end {
                probe.poll_status_write()
            } else {
                probe.poll_status_read()
            };
            status_to_bits(&st)
        }
        FdKind::Socket {
            socket_id,
            caller_ns_id,
        } => match net::socket_table().get(*socket_id) {
            // Gone (closed/recycled): report IN|ERR|HUP so the op fails fast.
            None => POLLIN | POLLERR | POLLHUP,
            Some(s) => {
                if s.net_ns_id != *caller_ns_id {
                    // ns mismatch (a sibling entered a new net ns): fail fast.
                    POLLIN | POLLERR | POLLHUP
                } else {
                    sock_readiness_to_bits(s.poll_readiness())
                }
            }
        },
        FdKind::UnixSocket {
            unix_id,
            caller_ns_id,
        } => match crate::unix_socket::get_unix_socket(*unix_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(s) => {
                if s.net_ns_id != *caller_ns_id {
                    POLLIN | POLLERR | POLLHUP
                } else {
                    status_to_bits(&s.poll_readiness())
                }
            }
        },
        FdKind::NetlinkSocket { netlink_id } => {
            match crate::netlink::get_netlink_socket(*netlink_id) {
                None => POLLIN | POLLERR | POLLHUP,
                Some(s) => {
                    let (readable, writable) = s.poll_readiness();
                    status_to_bits(&crate::poll::PollStatus {
                        readable,
                        writable,
                        hup: false,
                        err: false,
                        rdhup: false,
                    })
                }
            }
        }
        FdKind::PacketSocket {
            packet_id,
            caller_ns_id,
        } => match crate::packet_sock::get_packet_socket(*packet_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(s) if s.net_ns_id() != *caller_ns_id => POLLIN | POLLERR | POLLHUP,
            Some(s) => status_to_bits(&s.poll_readiness()),
        },
        FdKind::TunTap { ns_id, ifindex, .. } => {
            status_to_bits(&crate::tuntap::poll_status_for_ifindex(*ns_id, *ifindex))
        }
        FdKind::FuseDev { conn_id } => {
            status_to_bits(&crate::fuse_channel::poll_fuse_dev(*conn_id))
        }
        FdKind::Evdev { client_id } => status_to_bits(&crate::evdev::poll_evdev_client(*client_id)),
        FdKind::CgroupPsi {
            cgroup_id,
            resource,
            trigger_id,
        } => {
            let (bits, _) = poll_probe_cgroup_psi(*cgroup_id, *resource, *trigger_id);
            bits
        }
        FdKind::Pty(ep) => status_to_bits(&ep.poll_status()),
        FdKind::Epoll { epoll_id } => match crate::epoll::get_epoll_instance(*epoll_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(ep) => status_to_bits(&ep.poll_readiness()),
        },
        FdKind::EventFd { eventfd_id } => match crate::event_fd::get_eventfd(*eventfd_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(efd) => status_to_bits(&efd.poll_readiness()),
        },
        FdKind::TimerFd { timerfd_id } => match crate::event_fd::get_timerfd(*timerfd_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(tfd) => status_to_bits(&tfd.poll_readiness()),
        },
        FdKind::SignalFd { signalfd_id } => match crate::event_fd::get_signalfd(*signalfd_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(sfd) => status_to_bits(&sfd.poll_readiness()),
        },
        FdKind::PidFd { pidfd_id, .. } => match crate::event_fd::get_pidfd(*pidfd_id) {
            None => POLLIN | POLLERR | POLLHUP,
            Some(pfd) => status_to_bits(&pfd.poll_readiness()),
        },
        FdKind::SocketStale => POLLIN | POLLERR | POLLHUP,
        FdKind::AlwaysReady => POLLIN | POLLRDNORM | POLLOUT | POLLWRNORM,
        FdKind::Nval => POLLNVAL,
        FdKind::Skip => 0,
    }
}

/// Submitter-aware fallible readiness probe for asynchronous consumers
/// (`io_uring` `POLL_ADD`): propagates `Err(SyscallError::ENOMEM)` when an
/// `FdKind::Epoll` readiness snapshot allocation fails under memory pressure,
/// and evaluates controlling-terminal console ownership against the
/// generation-validated `(pid, generation)` of the submitting task rather than
/// a background workqueue thread (including through nested `EpollTarget::Console`
/// watches).
pub(crate) fn try_poll_probe_for_caller(
    kind: &FdKind,
    caller_pid_gen: Option<(ProcessId, u64)>,
) -> Result<i16, SyscallError> {
    use crate::poll::*;
    match kind {
        FdKind::Epoll { epoll_id } => match crate::epoll::get_epoll_instance(*epoll_id) {
            None => Ok(POLLIN | POLLERR | POLLHUP),
            Some(ep) => Ok(status_to_bits(
                &ep.try_poll_readiness_for_caller(caller_pid_gen)?,
            )),
        },
        FdKind::Stdin => {
            let allowed = match caller_pid_gen {
                Some((pid, gen)) => crate::process::console_input_allowed_for_pid_gen(pid, gen),
                None => crate::process::console_input_allowed(),
            };
            if !allowed {
                Ok(POLLERR)
            } else if crate::tty::console_input_ready() {
                Ok(POLLIN | POLLRDNORM)
            } else {
                Ok(0)
            }
        }
        FdKind::ConsoleDevice { readable, writable } => {
            let output = if *writable && drivers::vga_buffer::serial_tx_user_space_available() {
                POLLOUT | POLLWRNORM
            } else {
                0
            };
            let input = if *readable {
                try_poll_probe_for_caller(&FdKind::Stdin, caller_pid_gen)?
            } else {
                0
            };
            Ok(output | input)
        }
        _ => Ok(poll_probe(kind)),
    }
}

/// One readiness scan: re-snapshot kinds, probe each, mask against interest.
/// Returns the count of fds with non-zero revents.
pub(super) fn poll_scan(pid: ProcessId, entries: &mut [PollEntry]) -> Result<usize, SyscallError> {
    poll_scan_with_proc(pid, None, entries)
}

pub(super) fn poll_scan_with_proc(
    pid: ProcessId,
    entry_proc: Option<&ProcessArc>,
    entries: &mut [PollEntry],
) -> Result<usize, SyscallError> {
    poll_snapshot_kinds_with_proc(pid, entry_proc, entries)?;
    let mut n = 0usize;
    let mut scan = crate::epoll::EpollProbeScan::new(Some(pid));
    for e in entries.iter_mut() {
        scan.step()?;
        let (computed, psi_gen) = match &e.kind {
            FdKind::Epoll { epoll_id } => match crate::epoll::get_epoll_instance(*epoll_id) {
                Some(ep) => (crate::poll::status_to_bits(&scan.poll(&ep)?), 0u64),
                None => (
                    crate::poll::POLLIN | crate::poll::POLLERR | crate::poll::POLLHUP,
                    0u64,
                ),
            },
            FdKind::CgroupPsi {
                cgroup_id,
                resource,
                trigger_id,
            } => poll_probe_cgroup_psi(*cgroup_id, *resource, *trigger_id),
            kind => (poll_probe(kind), 0u64),
        };
        e.revents = crate::poll::mask_revents(e.events, computed);
        e.psi_event_gen = if (e.revents & crate::poll::POLLPRI) != 0 {
            psi_gen
        } else {
            0
        };
        if e.revents != 0 {
            n += 1;
        }
    }
    Ok(n)
}

/// Probe a cgroup PSI descriptor according to Linux `psi_trigger_poll()` semantics
/// without consuming any pending event. Returns `(poll_bits, event_gen)`.
pub(super) fn poll_probe_cgroup_psi(
    cgroup_id: u64,
    resource: crate::cgroup::PsiResource,
    trigger_id: u64,
) -> (i16, u64) {
    let default_mask = crate::poll::POLLIN
        | crate::poll::POLLRDNORM
        | crate::poll::POLLOUT
        | crate::poll::POLLWRNORM;
    match crate::cgroup::lookup_cgroup(cgroup_id)
        .and_then(|cg| cg.probe_psi_trigger_gen(resource, trigger_id))
    {
        None => (
            default_mask | crate::poll::POLLERR | crate::poll::POLLPRI,
            0,
        ),
        Some(Some(gen)) => (default_mask | crate::poll::POLLPRI, gen),
        Some(None) => (default_mask, 0),
    }
}

/// Consume delivered PSI trigger event generations strictly AFTER successful
/// userspace writeback (preserving events on `EFAULT` and keeping duplicate
/// `pollfd` entries consistent across a single scan).
pub(super) fn poll_consume_delivered_psi(entries: &[PollEntry]) {
    for e in entries {
        if e.psi_event_gen != 0 {
            if let FdKind::CgroupPsi {
                cgroup_id,
                resource,
                trigger_id,
            } = e.kind
            {
                if let Some(cg) = crate::cgroup::lookup_cgroup(cgroup_id) {
                    let _ = cg.consume_psi_trigger_if_gen(resource, trigger_id, e.psi_event_gen);
                }
            }
        }
    }
}

/// Collect up to `POLL_SLOT_MAX_KEYS + 1` unique wait-keys from the current
/// classified `entries` without heap allocation.
fn collect_poll_wait_keys(
    entries: &[PollEntry],
    out: &mut [crate::wait_key::WaitKey; crate::wait_key::POLL_SLOT_MAX_KEYS + 1],
) -> usize {
    let mut n = 0usize;
    let max_len = out.len();
    for e in entries {
        match e.kind {
            FdKind::ConsoleDevice { readable, writable } => {
                if readable {
                    let k = crate::wait_key::WaitKey::ConsoleStdin;
                    if n < max_len && !out[..n].contains(&k) {
                        out[n] = k;
                        n += 1;
                    }
                }
                if writable {
                    let k = crate::wait_key::WaitKey::ConsoleOut;
                    if n < max_len && !out[..n].contains(&k) {
                        out[n] = k;
                        n += 1;
                    }
                }
            }
            _ => {
                if let Some(k) = e.kind.wait_key() {
                    if n < max_len && !out[..n].contains(&k) {
                        out[n] = k;
                        n += 1;
                    }
                }
            }
        }
        if n == max_len {
            break;
        }
    }
    n
}

/// Deferred writability preflight executed in `poll_wait_loop` ONLY before
/// blocking (skipped completely on immediate-ready and non-blocking returns,
/// where the write-back `copy_to_user` validates writability via hardware TLB).
#[derive(Clone, Copy)]
pub(super) enum PollWritePreflight {
    Poll {
        fds: u64,
        bytes: usize,
    },
    Select {
        readfds: *mut u8,
        writefds: *mut u8,
        exceptfds: *mut u8,
        bytes: usize,
    },
}

/// Event-driven shared wait loop for `poll`/`ppoll`/`select`/`pselect6`.
///
/// Subscribes a fixed `.bss` [`crate::wait_key::PollWaitGuard`] to all watched
/// `WaitKey`s BEFORE scanning readiness so any pipe, `AF_INET`, `AF_UNIX`,
/// nested `epoll`, or console stdin transition wakes the task immediately via
/// `wait_key::notify_wait_key` (sub-ms latency, zero 1ms tick polling).
/// Preserves exact Linux ordering: EINTR gate fires BEFORE timeout expiry;
/// `select_mode` maps `POLLNVAL` to whole-call `EBADF`. Falls back safely to
/// bounded tick-wait only if all 64 `.bss` poll-wait slots are simultaneously
/// occupied.
pub(super) fn poll_wait_loop(
    pid: ProcessId,
    entries: &mut [PollEntry],
    timeout_ns: Option<u64>,
    select_mode: bool,
    preflight_writable: Option<PollWritePreflight>,
) -> Result<usize, SyscallError> {
    // Fast path for non-blocking poll (timeout == 0): skip waiter registration
    // and skip `monotonic_ns()` / page-table preflight (`poll_writeback_revents`
    // immediately validates writability on return).
    if timeout_ns == Some(0) {
        let n = poll_scan(pid, entries)?;
        if select_mode
            && entries
                .iter()
                .any(|e| e.revents & crate::poll::POLLNVAL != 0)
        {
            return Err(SyscallError::EBADF);
        }
        return Ok(n);
    }

    let deadline_mono: Option<u64> = timeout_ns.map(|ns| {
        if ns == 0 {
            0
        } else {
            let fresh = crate::time::monotonic_ns().saturating_add(ns);
            super::ptrace::take_ptrace_restart_deadline(pid, 7)
                .map_or(fresh, |saved| saved.min(fresh))
        }
    });

    // Initial snapshot + scan before registering a blocking wait slot so
    // already-ready FDs return immediately with zero hub contention.
    let n0 = poll_scan(pid, entries)?;
    if select_mode
        && entries
            .iter()
            .any(|e| e.revents & crate::poll::POLLNVAL != 0)
    {
        return Err(SyscallError::EBADF);
    }
    if n0 > 0 {
        return Ok(n0);
    }
    // Preflight writability BEFORE blocking so a read-only/unmapped user
    // pollfd/fd_set buffer surfaces EFAULT immediately instead of sleeping forever.
    if let Some(preflight) = preflight_writable {
        match preflight {
            PollWritePreflight::Poll { fds, bytes } => {
                if bytes > 0 {
                    verify_user_memory(fds as *const u8, bytes, true)?;
                }
            }
            PollWritePreflight::Select {
                readfds,
                writefds,
                exceptfds,
                bytes,
            } => {
                if bytes > 0 {
                    for ptr in [readfds, writefds, exceptfds] {
                        if !ptr.is_null() {
                            verify_user_memory(ptr as *const u8, bytes, true)?;
                        }
                    }
                }
            }
        }
    }
    // Ptrace-aware early signal gate: if a traced task has a pending signal
    // (including an ignored one), deliver the ptrace signal-delivery stop here
    // so tracer suppression continues the original poll/select with its deadline.
    loop {
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
            super::ptrace::WaitPtraceAction::None => break,
            super::ptrace::WaitPtraceAction::ContinueWait => continue,
            super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                if let Some(dl) = deadline_mono.filter(|&d| d > 0) {
                    super::ptrace::save_ptrace_restart_deadline(pid, 7, dl);
                }
                return Err(SyscallError::EINTR);
            }
        }
    }
    if crate::signal::has_deliverable_signal(pid) {
        return Err(SyscallError::EINTR);
    }

    let mut keys = [crate::wait_key::WaitKey::ConsoleOut; crate::wait_key::POLL_SLOT_MAX_KEYS + 1];
    let mut key_len = collect_poll_wait_keys(entries, &mut keys);
    let mut wait_guard = if key_len > 0 {
        crate::wait_key::PollWaitGuard::try_acquire(&keys[..key_len])
    } else {
        None
    };

    loop {
        if wait_guard.is_none() && key_len > 0 {
            wait_guard = crate::wait_key::PollWaitGuard::try_acquire(&keys[..key_len]);
        }
        if let Some(ref guard) = wait_guard {
            // Drain stale wakeups BEFORE scanning so any event arriving during
            // or after poll_scan leaves a pending wake token for wait_with_timeout.
            guard.prepare_scan();
        }

        let n = poll_scan(pid, entries)?;
        if select_mode
            && entries
                .iter()
                .any(|e| e.revents & crate::poll::POLLNVAL != 0)
        {
            return Err(SyscallError::EBADF);
        }
        if n > 0 {
            return Ok(n);
        }
        // EINTR gate BEFORE the expiry check (Linux order): honor a pending kill
        // or a deliverable handler signal — the handler delivers at the
        // syscall-return tail (ppoll/pselect6 leave the temp mask live for it).
        if wait_should_abort(pid) {
            return Err(SyscallError::EINTR);
        }
        match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
            super::ptrace::WaitPtraceAction::None => {}
            super::ptrace::WaitPtraceAction::ContinueWait => continue,
            super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                if let Some(dl) = deadline_mono.filter(|&d| d > 0) {
                    super::ptrace::save_ptrace_restart_deadline(pid, 7, dl);
                }
                return Err(SyscallError::EINTR);
            }
        }
        if crate::signal::has_deliverable_signal(pid) {
            return Err(SyscallError::EINTR);
        }
        let remaining_ns: Option<u64> = match deadline_mono {
            Some(0) => return Ok(0),
            Some(dl) => {
                let now = crate::time::monotonic_ns();
                if now >= dl {
                    return Ok(0);
                }
                Some(dl - now)
            }
            None => None,
        };

        // Keep watched keys fresh if a sibling thread replaced an FD in fd_table.
        // If the watched key set changed during `poll_scan`, update the guard
        // and re-scan BEFORE blocking so a readiness event arriving on the new
        // FD between `poll_scan` and `update_keys` cannot be lost.
        let mut updated_keys =
            [crate::wait_key::WaitKey::ConsoleOut; crate::wait_key::POLL_SLOT_MAX_KEYS + 1];
        let updated_len = collect_poll_wait_keys(entries, &mut updated_keys);
        if updated_len != key_len || updated_keys[..updated_len] != keys[..key_len] {
            keys = updated_keys;
            key_len = updated_len;
            if key_len == 0 {
                wait_guard = None;
            } else if let Some(ref guard) = wait_guard {
                guard.update_keys(&keys[..key_len]);
                crate::cond_resched();
                continue;
            } else {
                wait_guard = crate::wait_key::PollWaitGuard::try_acquire(&keys[..key_len]);
                if wait_guard.is_some() {
                    crate::cond_resched();
                    continue;
                }
            }
        }

        // Drain deferred work (TCP timers, deferred stdin wakes) before blocking.
        crate::reschedule_if_needed();

        if let Some(ref guard) = wait_guard {
            match guard.wait_with_timeout(remaining_ns) {
                net::WaitOutcome::Woken | net::WaitOutcome::Closed => continue,
                net::WaitOutcome::TimedOut => {
                    // Re-scan once on timeout in case readiness flipped at expiry.
                    let nf = poll_scan(pid, entries)?;
                    if select_mode
                        && entries
                            .iter()
                            .any(|e| e.revents & crate::poll::POLLNVAL != 0)
                    {
                        return Err(SyscallError::EBADF);
                    }
                    if nf > 0 {
                        return Ok(nf);
                    }
                    if wait_should_abort(pid) {
                        return Err(SyscallError::EINTR);
                    }
                    match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                        super::ptrace::WaitPtraceAction::None => {}
                        super::ptrace::WaitPtraceAction::ContinueWait => continue,
                        super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                            if let Some(dl) = deadline_mono.filter(|&d| d > 0) {
                                super::ptrace::save_ptrace_restart_deadline(pid, 7, dl);
                            }
                            return Err(SyscallError::EINTR);
                        }
                    }
                    if crate::signal::has_deliverable_signal(pid) {
                        return Err(SyscallError::EINTR);
                    }
                    if let Some(dl) = deadline_mono {
                        if dl == 0 || crate::time::monotonic_ns() >= dl {
                            return Ok(0);
                        }
                    }
                    continue;
                }
                net::WaitOutcome::Interrupted => {
                    let act = super::ptrace::maybe_handle_ptrace_stop_in_wait(pid);
                    if matches!(act, super::ptrace::WaitPtraceAction::ContinueWait)
                        && !wait_should_abort(pid)
                        && !crate::signal::has_deliverable_signal(pid)
                    {
                        continue;
                    }
                    if matches!(act, super::ptrace::WaitPtraceAction::AbortToSyscallExit) {
                        if let Some(dl) = deadline_mono.filter(|&d| d > 0) {
                            super::ptrace::save_ptrace_restart_deadline(pid, 7, dl);
                        }
                    }
                    return Err(SyscallError::EINTR);
                }
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        } else {
            // Two distinct cases enter this fallback:
            // 1. Empty fd set (`key_len == 0`, sleep-via-poll/select): sleep
            //    accurately until `deadline_mono` (or bounded 10ms steps on
            //    infinite pause-via-poll so the task parks cleanly in Blocked
            //    state rather than spinning Running in bare `hlt`).
            // 2. Pool-saturated live-fd wait (`key_len > 0`, all `.bss` slots
            //    temporarily busy): cap each hrtimer sleep step to 1ms so fd
            //    readiness is observed within <=1ms (never stalling for the full
            //    multi-second timeout, fixing #395), and retry `PollWaitGuard`
            //    acquisition on the next iteration.
            debug_assert!(
                x86_64::instructions::interrupts::are_enabled(),
                "poll wait loop must hlt with IRQs enabled"
            );
            const FALLBACK_POLL_STEP_NS: u64 = 1_000_000;
            const EMPTY_INFINITE_STEP_NS: u64 = 10_000_000;
            if crate::hrtimer::is_highres_active() {
                let now = crate::time::monotonic_ns();
                let (step_dl, slack_ns) = if key_len > 0 {
                    let step = now.saturating_add(FALLBACK_POLL_STEP_NS);
                    let dl = deadline_mono.map_or(step, |d| d.min(step));
                    (dl, 0)
                } else if let (Some(dl), Some(rem_ns)) = (deadline_mono, remaining_ns) {
                    let slack = (rem_ns / 10).min(crate::hrtimer::DEFAULT_TIMER_SLACK_NS);
                    (dl, slack)
                } else {
                    (now.saturating_add(EMPTY_INFINITE_STEP_NS), 0)
                };
                let mut hr_guard = crate::hrtimer::HrTimerSleepGuard::new(Some(pid));
                hr_guard.arm_before_yield(step_dl, slack_ns);
                crate::scheduler_hook::force_reschedule();
                if crate::time::monotonic_ns() < step_dl
                    && !wait_should_abort(pid)
                    && !crate::signal::has_deliverable_signal(pid)
                {
                    crate::process::settle_current_exec_for_park_process_ctx();
                    x86_64::instructions::interrupts::disable();
                    if crate::time::monotonic_ns() < step_dl {
                        hr_guard.ensure_armed_on_current_cpu_irq_disabled(step_dl, slack_ns);
                        unsafe {
                            core::arch::asm!(
                                "sti",
                                "hlt",
                                options(nomem, nostack, preserves_flags)
                            );
                        }
                    } else {
                        x86_64::instructions::interrupts::enable();
                    }
                    crate::process::resume_current_exec_after_halt_process_ctx();
                }
                drop(hr_guard);
                continue;
            }
            struct PollFallbackSleepGuard(ProcessId);
            impl Drop for PollFallbackSleepGuard {
                fn drop(&mut self) {
                    let is_current = current_pid() == Some(self.0);
                    let _ = crate::process::with_process_ref(self.0, |proc_arc| {
                        let mut proc = proc_arc.lock();
                        proc.sleep_until_tick
                            .store(0, core::sync::atomic::Ordering::Release);
                        if is_current
                            && proc.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                            && !proc.is_sleep_armed()
                            && matches!(
                                proc.state,
                                crate::process::ProcessState::Running
                                    | crate::process::ProcessState::Ready
                            )
                            && !proc.eevdf.is_exec_active()
                        {
                            proc.arm_exec_clock_now();
                        }
                    });
                }
            }
            let wake_tick = if key_len > 0 {
                crate::time::get_ticks().saturating_add(1)
            } else if let Some(rem_ns) = remaining_ns {
                let rem_ticks = (rem_ns / 1_000_000)
                    .saturating_add(u64::from(rem_ns % 1_000_000 != 0))
                    .max(1);
                crate::time::get_ticks().saturating_add(rem_ticks)
            } else {
                crate::time::get_ticks().saturating_add(10)
            };
            let _sleep_guard = PollFallbackSleepGuard(pid);
            let _ = crate::process::with_process_ref(pid, |proc_arc| {
                proc_arc
                    .lock()
                    .sleep_until_tick
                    .store(wake_tick, core::sync::atomic::Ordering::Release);
            });
            crate::process::note_sleep_wake_tick(cpu_local::current_cpu_id(), wake_tick);
            crate::scheduler_hook::force_reschedule();
            if crate::time::get_ticks() < wake_tick
                && deadline_mono.is_none_or(|dl| crate::time::monotonic_ns() < dl)
                && !wait_should_abort(pid)
                && !crate::signal::has_deliverable_signal(pid)
            {
                crate::process::halt_in_place_parked_process_ctx(|| {
                    if crate::time::get_ticks() < wake_tick
                        && deadline_mono.is_none_or(|dl| crate::time::monotonic_ns() < dl)
                    {
                        unsafe {
                            core::arch::asm!("hlt", options(nomem, nostack, preserves_flags));
                        }
                    }
                });
            }
        }
    }
}

/// Maximum pollfd count kept inline on the kernel stack without allocating
/// admitted `BlockingIo` heap vectors.
const SMALL_POLL_INLINE: usize = 8;

/// Stack-or-heap `PollEntry` collection for `poll`/`ppoll`.
pub(super) enum SmallPollEntries {
    Inline {
        buf: [PollEntry; SMALL_POLL_INLINE],
        len: usize,
    },
    Heap(AdmittedVec<PollEntry>),
}

impl core::ops::Deref for SmallPollEntries {
    type Target = [PollEntry];

    #[inline]
    fn deref(&self) -> &[PollEntry] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

impl core::ops::DerefMut for SmallPollEntries {
    #[inline]
    fn deref_mut(&mut self) -> &mut [PollEntry] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Copy in `nfds` pollfd structs and build the entry buffer (fallible).
/// For `nfds <= 8`, uses zero heap allocations; for blocking calls, writability
/// is preflighted before sleeping in [`poll_wait_loop`] (and non-blocking/ready
/// returns validate via `poll_writeback_revents`).
pub(super) fn poll_copyin_pollfds(
    fds: u64,
    nfds: usize,
    bytes: usize,
) -> Result<SmallPollEntries, SyscallError> {
    if nfds == 0 {
        return Ok(SmallPollEntries::Inline {
            buf: core::array::from_fn(|_| PollEntry {
                fd: -1,
                events: 0,
                revents: 0,
                kind: FdKind::Skip,
                psi_event_gen: 0,
            }),
            len: 0,
        });
    }
    validate_user_ptr(fds as *const u8, bytes)?;
    if nfds <= SMALL_POLL_INLINE {
        let mut pfds = [crate::poll::PollFd::default(); SMALL_POLL_INLINE];
        // lint-repr-c-copy: allow (PollFd[] {i32,i16,i16} = 8 bytes, no padding; user→kernel)
        let dst = unsafe { core::slice::from_raw_parts_mut(pfds.as_mut_ptr() as *mut u8, bytes) };
        copy_from_user(dst, fds as *const u8)?;
        let buf = core::array::from_fn(|i| {
            if i < nfds {
                PollEntry {
                    fd: pfds[i].fd,
                    events: pfds[i].events,
                    revents: 0,
                    kind: FdKind::Skip,
                    psi_event_gen: 0,
                }
            } else {
                PollEntry {
                    fd: -1,
                    events: 0,
                    revents: 0,
                    kind: FdKind::Skip,
                    psi_event_gen: 0,
                }
            }
        });
        return Ok(SmallPollEntries::Inline { buf, len: nfds });
    }
    // Both the retained PollEntry vector and the temporary wire-image vector
    // participate in the same aggregate class. The entry owner is returned and
    // remains charged through wait cancellation and final copyout.
    let mut entries = try_admitted_vec(mm::HeapClass::BlockingIo, nfds)?;
    verify_user_memory(fds as *const u8, bytes, true)?;
    let mut pfds = try_admitted_vec::<crate::poll::PollFd>(mm::HeapClass::BlockingIo, nfds)?;
    pfds.resize(nfds, crate::poll::PollFd::default());
    // lint-repr-c-copy: allow (PollFd[] {i32,i16,i16} = 8 bytes, no padding; user→kernel)
    let dst = unsafe { core::slice::from_raw_parts_mut(pfds.as_mut_ptr() as *mut u8, bytes) };
    copy_from_user(dst, fds as *const u8)?;
    for pf in pfds.iter() {
        entries.push(PollEntry {
            fd: pf.fd,
            events: pf.events,
            revents: 0,
            kind: FdKind::Skip,
            psi_event_gen: 0,
        });
    }
    Ok(SmallPollEntries::Heap(entries))
}

/// Write each entry's `revents` back to the user pollfd array (Linux writes ONLY
/// the 2-byte revents field, never fd/events which a sibling thread may re-arm).
pub(super) fn poll_writeback_revents(fds: u64, entries: &[PollEntry]) -> Result<(), SyscallError> {
    for (i, e) in entries.iter().enumerate() {
        let dst = (fds as usize + i * 8 + 6) as *mut u8;
        // lint-repr-c-copy: allow (2-byte pollfd.revents write; kernel→user)
        copy_to_user(dst, &e.revents.to_ne_bytes())?;
    }
    poll_consume_delivered_psi(entries);
    Ok(())
}

/// Dispatcher-tail sigmask restore for ppoll/pselect6 (TIF_RESTORE_SIGMASK
/// analog). Covers every no-delivery path: when the temp mask was left live for a
/// signal that `maybe_deliver_signal` then did NOT deliver (disposition changed,
/// Ignored/Default disposition race, stale-frame defer), the original mask stashed
/// in `poll_restore_blocked` is restored here, including a pending default
/// signal in a process that has never installed a handler.
pub(super) fn poll_restore_sigmask_tail(pid: ProcessId) {
    if let Some(proc_arc) = get_process(pid) {
        let mut p = proc_arc.lock();
        if let Some(old) = p.poll_restore_blocked.take() {
            p.blocked = old & !crate::signal::uncatchable_mask();
            p.bump_task_slow_event_seq();
        }
    }
}

/// poll timeout arg (ms, i32): negative = infinite, 0 = return immediately.
#[inline]
pub(super) fn poll_timeout_from_ms_arg(timeout: i32) -> Option<u64> {
    if timeout < 0 {
        None
    } else {
        Some(timeout as u64)
    }
}

/// Copy in a `struct timespec { i64 tv_sec; i64 tv_nsec }` from user (16 bytes).
pub(super) fn poll_copyin_timespec(ptr: *const u8) -> Result<(i64, i64), SyscallError> {
    let mut b = [0u8; 16];
    // lint-repr-c-copy: allow (timespec {i64,i64} = 16 bytes, no padding; user→kernel)
    copy_from_user(&mut b, ptr)?;
    let sec = i64::from_ne_bytes(b[0..8].try_into().unwrap());
    let nsec = i64::from_ne_bytes(b[8..16].try_into().unwrap());
    Ok((sec, nsec))
}

/// Copy in a `struct timeval { i64 tv_sec; i64 tv_usec }` from user (16 bytes).
pub(super) fn poll_copyin_timeval(ptr: *const u8) -> Result<(i64, i64), SyscallError> {
    let mut b = [0u8; 16];
    // lint-repr-c-copy: allow (timeval {i64,i64} = 16 bytes, no padding; user→kernel)
    copy_from_user(&mut b, ptr)?;
    let sec = i64::from_ne_bytes(b[0..8].try_into().unwrap());
    let usec = i64::from_ne_bytes(b[8..16].try_into().unwrap());
    Ok((sec, usec))
}

/// Write a `struct timespec` back to user (remaining-time write-back). Fault is
/// ignored by the caller (raw-Linux ppoll semantics).
pub(super) fn poll_writeback_timespec(
    ptr: *mut u8,
    sec: i64,
    nsec: i64,
) -> Result<(), SyscallError> {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&sec.to_ne_bytes());
    b[8..16].copy_from_slice(&nsec.to_ne_bytes());
    // lint-repr-c-copy: allow (timespec {i64,i64} = 16 bytes, no padding; kernel→user)
    copy_to_user(ptr, &b)
}

/// poll/select: regression guard for the SocketFile poll classification.
///
/// A missing `SocketFile::poll_arm` override silently falls through to the FileOps
/// default (`AlwaysReady`), making every socket fd report spurious POLLIN/POLLOUT
/// and turning `SocketState::poll_readiness` into dead code — a bug a green boot
/// (which polls only stdin/pipe fds) cannot catch. This asserts the override is
/// present and carries the socket id, structurally, with no socket table needed.
pub fn run_poll_socket_arm_self_test() {
    use crate::process::FileOps;
    let sf = SocketFile::new(cap::CapId::INVALID, 0xC0FFEE);
    match sf.poll_arm() {
        crate::poll::PollArm::Socket { socket_id, .. } => {
            assert_eq!(
                socket_id, 0xC0FFEE,
                "SocketFile::poll_arm must carry its socket_id"
            );
        }
        _ => panic!(
            "SocketFile must classify as PollArm::Socket — a missing poll_arm override \
             falls through to AlwaysReady and reports spurious readiness every tick"
        ),
    }
}

/// Write a `struct timeval` back to user (remaining-time write-back).
pub(super) fn poll_writeback_timeval(
    ptr: *mut u8,
    sec: i64,
    usec: i64,
) -> Result<(), SyscallError> {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&sec.to_ne_bytes());
    b[8..16].copy_from_slice(&usec.to_ne_bytes());
    // lint-repr-c-copy: allow (timeval {i64,i64} = 16 bytes, no padding; kernel→user)
    copy_to_user(ptr, &b)
}

fn check_poll_nfds(nfds: u64, entry_proc: Option<&ProcessArc>) -> Result<(), SyscallError> {
    if nfds > crate::poll::POLL_MAX_NFDS as u64 {
        return Err(SyscallError::EINVAL);
    }
    if nfds == 0 {
        return Ok(());
    }
    let limit = match entry_proc {
        Some(p) => {
            p.lock()
                .effective_rlimit(crate::process::RLIMIT_NOFILE)
                .rlim_cur
        }
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, |p| {
                p.lock()
                    .effective_rlimit(crate::process::RLIMIT_NOFILE)
                    .rlim_cur
            })
            .ok_or(SyscallError::ESRCH)?
        }
    };
    if nfds > limit {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// poll(2) — wait for events on a set of file descriptors.
pub(super) fn sys_poll(
    fds: u64,
    nfds: u64,
    timeout: u64,
    entry_proc: Option<&ProcessArc>,
) -> Result<usize, SyscallError> {
    // I5: bound the RAW nfds before any cast / alloc / user-memory validation.
    check_poll_nfds(nfds, entry_proc)?;
    let nfds = nfds as usize;
    if nfds > 0 && fds == 0 {
        return Err(SyscallError::EFAULT);
    }
    let timeout_ms = poll_timeout_from_ms_arg(timeout as i32);
    let bytes = nfds.checked_mul(8).ok_or(SyscallError::EINVAL)?;

    // Fast single-fd path: avoids initializing/dropping 640 bytes of `[PollEntry; 8]`
    // on the common 1-fd immediate-ready / zero-timeout `poll(2)` case.
    if nfds == 1 {
        let mut raw = [0u8; 8];
        copy_from_user(&mut raw, fds as *const u8)?;
        let fd = i32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let events = i16::from_ne_bytes([raw[4], raw[5]]);
        let mut single = [PollEntry {
            fd,
            events,
            revents: 0,
            kind: FdKind::Skip,
            psi_event_gen: 0,
        }];
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let n0 = poll_scan_with_proc(pid, entry_proc, &mut single)?;
        if n0 > 0 || timeout_ms == Some(0) {
            let rev = single[0].revents.to_ne_bytes();
            copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev)?;
            poll_consume_delivered_psi(&single);
            return Ok(n0);
        }
        let preflight = Some(PollWritePreflight::Poll { fds, bytes });
        let r = poll_wait_loop(
            pid,
            &mut single,
            timeout_ms.map(|ms| ms.saturating_mul(1_000_000)),
            false,
            preflight,
        );
        return match r {
            Ok(n) => {
                let rev = single[0].revents.to_ne_bytes();
                copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev)?;
                poll_consume_delivered_psi(&single);
                Ok(n)
            }
            Err(SyscallError::EINTR) => {
                let rev = single[0].revents.to_ne_bytes();
                copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev)?;
                Err(SyscallError::EINTR)
            }
            Err(e) => Err(e),
        };
    }

    let mut entries = poll_copyin_pollfds(fds, nfds, bytes)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    // Fast immediate scan using `entry_proc` when available: covers ready and
    // zero-timeout polls without re-entering `poll_wait_loop` or `PROCESS_TABLE`.
    let n0 = poll_scan_with_proc(pid, entry_proc, &mut entries)?;
    if n0 > 0 || timeout_ms == Some(0) {
        poll_writeback_revents(fds, &entries)?;
        return Ok(n0);
    }
    let preflight =
        (nfds > 0 && nfds <= SMALL_POLL_INLINE).then_some(PollWritePreflight::Poll { fds, bytes });
    let r = poll_wait_loop(
        pid,
        &mut entries,
        timeout_ms.map(|ms| ms.saturating_mul(1_000_000)),
        false,
        preflight,
    );
    match r {
        Ok(n) => {
            poll_writeback_revents(fds, &entries)?;
            Ok(n)
        }
        Err(SyscallError::EINTR) => {
            // Linux writes the (all-zero) revents back on EINTR.
            poll_writeback_revents(fds, &entries)?;
            Err(SyscallError::EINTR)
        }
        Err(e) => Err(e),
    }
}

/// ppoll(2) — poll with a temporary signal mask + timespec timeout.
pub(super) fn sys_ppoll(
    fds: u64,
    nfds: u64,
    tmo: *mut u8,
    sigmask: u64,
    sigsetsize: u64,
    entry_proc: Option<&ProcessArc>,
) -> Result<usize, SyscallError> {
    check_poll_nfds(nfds, entry_proc)?;
    let nfds = nfds as usize;
    if nfds > 0 && fds == 0 {
        return Err(SyscallError::EFAULT);
    }
    let bytes = nfds.checked_mul(8).ok_or(SyscallError::EINVAL)?;

    // All fallible copy-ins BEFORE the mask swap (I6): EINVAL/EFAULT/ENOMEM on
    // arguments never need a restore.
    let (timeout_ms, timeout_ns, tmo_was_zero) = if tmo.is_null() {
        (None, None, true)
    } else {
        let (sec, nsec) = poll_copyin_timespec(tmo as *const u8)?;
        let ms = crate::poll::timespec_to_ms(sec, nsec).map_err(|_| SyscallError::EINVAL)?;
        let ns = (sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(nsec as u64);
        (ms, Some(ns), sec == 0 && nsec == 0)
    };
    let new_mask: Option<u64> = if sigmask != 0 {
        if sigsetsize as usize != LINUX_KERNEL_SIGSET_SIZE {
            return Err(SyscallError::EINVAL);
        }
        let mut b = [0u8; LINUX_KERNEL_SIGSET_SIZE];
        copy_from_user(&mut b, sigmask as *const u8)?;
        Some(u64::from_ne_bytes(b))
    } else {
        None
    };
    if nfds == 1 && new_mask.is_none() {
        let mut raw = [0u8; 8];
        copy_from_user(&mut raw, fds as *const u8)?;
        let fd = i32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let events = i16::from_ne_bytes([raw[4], raw[5]]);
        let mut single = [PollEntry {
            fd,
            events,
            revents: 0,
            kind: FdKind::Skip,
            psi_event_gen: 0,
        }];
        let pid = current_pid().ok_or(SyscallError::ESRCH)?;
        let n0 = poll_scan_with_proc(pid, entry_proc, &mut single)?;
        if n0 > 0 || timeout_ms == Some(0) {
            if !tmo.is_null() && !tmo_was_zero {
                if let Some(total) = timeout_ms {
                    let (sec, nsec) = crate::poll::ms_to_timespec(total);
                    let _ = poll_writeback_timespec(tmo, sec, nsec);
                }
            }
            let rev = single[0].revents.to_ne_bytes();
            copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev)?;
            poll_consume_delivered_psi(&single);
            return Ok(n0);
        }
        let start = if !tmo.is_null() && timeout_ms.is_some() {
            crate::time::get_ticks()
        } else {
            0
        };
        let preflight = Some(PollWritePreflight::Poll { fds, bytes });
        let r = poll_wait_loop(pid, &mut single, timeout_ns, false, preflight);
        if !tmo.is_null() && !tmo_was_zero {
            if let Some(total) = timeout_ms {
                let elapsed = crate::time::get_ticks().saturating_sub(start);
                let (sec, nsec) = crate::poll::ms_to_timespec(total.saturating_sub(elapsed));
                let _ = poll_writeback_timespec(tmo, sec, nsec);
            }
        }
        return match r {
            Ok(n) => {
                let rev = single[0].revents.to_ne_bytes();
                copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev)?;
                poll_consume_delivered_psi(&single);
                Ok(n)
            }
            Err(SyscallError::EINTR) => {
                let rev = single[0].revents.to_ne_bytes();
                copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev)?;
                Err(SyscallError::EINTR)
            }
            Err(e) => Err(e),
        };
    }
    let mut entries = poll_copyin_pollfds(fds, nfds, bytes)?;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // Fast immediate scan when no temporary sigmask swap was requested.
    if new_mask.is_none() {
        let n0 = poll_scan_with_proc(pid, entry_proc, &mut entries)?;
        if n0 > 0 || timeout_ms == Some(0) {
            if !tmo.is_null() && !tmo_was_zero {
                if let Some(total) = timeout_ms {
                    let (sec, nsec) = crate::poll::ms_to_timespec(total);
                    let _ = poll_writeback_timespec(tmo, sec, nsec);
                }
            }
            poll_writeback_revents(fds, &entries)?;
            return Ok(n0);
        }
    }

    // Mask swap = the LAST op before the wait; only acquire `proc_arc` when a
    // temporary sigmask was supplied (avoids PROCESS_TABLE lock + Arc clone on
    // common `ppoll(..., NULL, 8)` calls).
    let mask_state: Option<(ProcessArc, u64)> = if let Some(m) = new_mask {
        let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
        let (old, retarget) = {
            let mut p = proc_arc.lock();
            let old = p.blocked;
            p.blocked = crate::signal::apply_sigprocmask(old, SIG_SETMASK, m);
            p.bump_task_slow_event_seq();
            let released = p.recalc_shared_signals_mask(true);
            let retarget = (released != 0).then(|| (Arc::clone(&p.thread_group), released));
            (old, retarget)
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
        Some((proc_arc, old))
    } else {
        None
    };

    let start = if !tmo.is_null() && timeout_ms.is_some() {
        crate::time::get_ticks()
    } else {
        0
    };
    let preflight =
        (nfds > 0 && nfds <= SMALL_POLL_INLINE).then_some(PollWritePreflight::Poll { fds, bytes });
    let r = poll_wait_loop(pid, &mut entries, timeout_ns, false, preflight);

    // Restore-or-stash the original mask, BEFORE any write-back.
    if let Some((proc_arc, old)) = mask_state {
        let retarget = {
            let mut p = proc_arc.lock();
            if matches!(r, Err(SyscallError::EINTR))
                && crate::signal::has_deliverable_signal_locked(&p)
            {
                p.poll_restore_blocked = Some(old);
                p.bump_task_slow_event_seq();
                None
            } else {
                p.blocked = old;
                p.bump_task_slow_event_seq();
                let released = p.recalc_shared_signals_mask(false);
                (released != 0).then(|| (Arc::clone(&p.thread_group), released))
            }
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
    }

    // Remaining-time write-back on EVERY return path (raw-Linux ppoll; ignore fault).
    if !tmo.is_null() && !tmo_was_zero {
        if let Some(total) = timeout_ms {
            let elapsed = crate::time::get_ticks().saturating_sub(start);
            let (sec, nsec) = crate::poll::ms_to_timespec(total.saturating_sub(elapsed));
            let _ = poll_writeback_timespec(tmo, sec, nsec);
        }
    }

    match r {
        Ok(n) => {
            poll_writeback_revents(fds, &entries)?;
            Ok(n)
        }
        Err(SyscallError::EINTR) => {
            poll_writeback_revents(fds, &entries)?;
            Err(SyscallError::EINTR)
        }
        Err(e) => Err(e),
    }
}

/// Inline `u64` words for standard `FD_SETSIZE = 1024` `select(2)` calls
/// (16 words = 128 B on stack; larger `nfds` up to `MAX_FD = 65,536` spill
/// fallibly to heap-admitted storage under `HeapClass::BlockingIo`).
const SELECT_INLINE_WORDS: usize = 16;

pub(super) enum SmallFdSet {
    Inline {
        buf: [u64; SELECT_INLINE_WORDS],
        words: usize,
    },
    Heap(mm::AdmittedVec<u64>),
}

impl SmallFdSet {
    fn try_zeroed(words: usize) -> Result<Self, SyscallError> {
        if words <= SELECT_INLINE_WORDS {
            Ok(Self::Inline {
                buf: [0u64; SELECT_INLINE_WORDS],
                words,
            })
        } else {
            let mut v = mm::AdmittedVec::new(mm::HeapClass::BlockingIo);
            v.try_reserve_exact(words)
                .map_err(|_| SyscallError::ENOMEM)?;
            for _ in 0..words {
                v.push_reserved(0).map_err(|_| SyscallError::ENOMEM)?;
            }
            Ok(Self::Heap(v))
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { buf, words } => &buf[..*words],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Self::Inline { buf, words } => &mut buf[..*words],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

impl core::ops::Deref for SmallFdSet {
    type Target = [u64];

    #[inline]
    fn deref(&self) -> &[u64] {
        self.as_slice()
    }
}

/// Copy in the three select fd_sets into stack-inline (`<= 1024` FDs) or
/// fallibly heap-admitted (`1025..=MAX_FD`) buffers, trimming stale bits ≥ nb.
/// Preflights each non-NULL set WRITABLE (they are written back). Returns
/// `(words, rset, wset, eset, has_r, has_w, has_e)`.
#[allow(clippy::type_complexity)]
pub(super) fn select_copyin_sets(
    readfds: *mut u8,
    writefds: *mut u8,
    exceptfds: *mut u8,
    nb: usize,
) -> Result<(usize, SmallFdSet, SmallFdSet, SmallFdSet, bool, bool, bool), SyscallError> {
    let words = crate::poll::fd_set_words(nb);
    let mut rset = SmallFdSet::try_zeroed(if readfds.is_null() { 0 } else { words })?;
    let mut wset = SmallFdSet::try_zeroed(if writefds.is_null() { 0 } else { words })?;
    let mut eset = SmallFdSet::try_zeroed(if exceptfds.is_null() { 0 } else { words })?;
    let bytes = words * 8;
    let mut copy_one = |ptr: *mut u8, dst: &mut SmallFdSet| -> Result<bool, SyscallError> {
        if ptr.is_null() {
            return Ok(false);
        }
        if words == 0 {
            return Ok(true);
        }
        validate_user_ptr(ptr as *const u8, bytes)?;
        let slice = dst.as_mut_slice();
        // lint-repr-c-copy: allow (fd_set u64[words] copy; user→kernel)
        let db = unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, bytes) };
        copy_from_user(db, ptr as *const u8)?;
        crate::poll::fd_set_trim(&mut slice[..words], nb);
        Ok(true)
    };
    let has_r = copy_one(readfds, &mut rset)?;
    let has_w = copy_one(writefds, &mut wset)?;
    let has_e = copy_one(exceptfds, &mut eset)?;
    Ok((words, rset, wset, eset, has_r, has_w, has_e))
}

/// Build one PollEntry per fd in `[0, nb)` that has any bit set across the three
/// input sets (events = union of requested directions). Uses stack-inline
/// `SmallPollEntries` (zero heap allocation for `<= SMALL_POLL_INLINE` active FDs)
/// and word-level `trailing_zeros()` scanning instead of bit-by-bit loops.
pub(super) fn select_build_entries(
    words: usize,
    rset: &[u64],
    wset: &[u64],
    eset: &[u64],
    nb: usize,
) -> Result<SmallPollEntries, SyscallError> {
    let mut active = 0usize;
    for w in 0..words {
        let rw = rset.get(w).copied().unwrap_or(0);
        let ww = wset.get(w).copied().unwrap_or(0);
        let ew = eset.get(w).copied().unwrap_or(0);
        active += (rw | ww | ew).count_ones() as usize;
    }
    let active = core::cmp::min(active, nb);
    if active <= SMALL_POLL_INLINE {
        let mut buf = core::array::from_fn(|_| PollEntry {
            fd: -1,
            events: 0,
            revents: 0,
            kind: FdKind::Skip,
            psi_event_gen: 0,
        });
        let mut len = 0usize;
        for w in 0..words {
            let rw = rset.get(w).copied().unwrap_or(0);
            let ww = wset.get(w).copied().unwrap_or(0);
            let ew = eset.get(w).copied().unwrap_or(0);
            let mut combined = rw | ww | ew;
            while combined != 0 {
                let bit = combined.trailing_zeros() as usize;
                combined &= combined - 1;
                let fd = (w << 6) + bit;
                if fd >= nb {
                    break;
                }
                let mask = 1u64 << bit;
                let mut events = 0i16;
                if (rw & mask) != 0 {
                    events |= crate::poll::POLLIN;
                }
                if (ww & mask) != 0 {
                    events |= crate::poll::POLLOUT;
                }
                if (ew & mask) != 0 {
                    events |= crate::poll::POLLPRI;
                }
                buf[len] = PollEntry {
                    fd: fd as i32,
                    events,
                    revents: 0,
                    kind: FdKind::Skip,
                    psi_event_gen: 0,
                };
                len += 1;
            }
        }
        return Ok(SmallPollEntries::Inline { buf, len });
    }

    let mut entries = try_admitted_vec(mm::HeapClass::BlockingIo, active)?;
    for w in 0..words {
        let rw = rset.get(w).copied().unwrap_or(0);
        let ww = wset.get(w).copied().unwrap_or(0);
        let ew = eset.get(w).copied().unwrap_or(0);
        let mut combined = rw | ww | ew;
        while combined != 0 {
            let bit = combined.trailing_zeros() as usize;
            combined &= combined - 1;
            let fd = (w << 6) + bit;
            if fd >= nb {
                break;
            }
            let mask = 1u64 << bit;
            let mut events = 0i16;
            if (rw & mask) != 0 {
                events |= crate::poll::POLLIN;
            }
            if (ww & mask) != 0 {
                events |= crate::poll::POLLOUT;
            }
            if (ew & mask) != 0 {
                events |= crate::poll::POLLPRI;
            }
            entries.push(PollEntry {
                fd: fd as i32,
                events,
                revents: 0,
                kind: FdKind::Skip,
                psi_event_gen: 0,
            });
        }
    }
    Ok(SmallPollEntries::Heap(entries))
}

/// Build + copy out the three result fd_sets from the scanned entries. A bit is
/// set only if the direction is ready AND its fd was in that INPUT set. Returns
/// the total number of set bits (an fd ready for read+write counts twice, per
/// Linux). Copy-out order is fixed read, write, except; a fault returns EFAULT
/// immediately with earlier sets already written (no rollback — POSIX-undefined
/// on error, matching Linux).
#[allow(clippy::too_many_arguments)]
pub(super) fn select_writeback_sets(
    entries: &[PollEntry],
    words: usize,
    rset: &[u64],
    wset: &[u64],
    eset: &[u64],
    has_r: bool,
    has_w: bool,
    has_e: bool,
    readfds: *mut u8,
    writefds: *mut u8,
    exceptfds: *mut u8,
) -> Result<usize, SyscallError> {
    let mut orset = SmallFdSet::try_zeroed(if has_r { words } else { 0 })?;
    let mut owset = SmallFdSet::try_zeroed(if has_w { words } else { 0 })?;
    let mut oeset = SmallFdSet::try_zeroed(if has_e { words } else { 0 })?;
    let mut total = 0usize;
    for e in entries {
        let (rd, wr, ex) = crate::poll::select_bits(e.revents);
        let fd = e.fd as usize;
        if rd && has_r && crate::poll::fd_set_test(&rset[..words], fd) {
            crate::poll::fd_set_mark(orset.as_mut_slice(), fd);
            total += 1;
        }
        if wr && has_w && crate::poll::fd_set_test(&wset[..words], fd) {
            crate::poll::fd_set_mark(owset.as_mut_slice(), fd);
            total += 1;
        }
        if ex && has_e && crate::poll::fd_set_test(&eset[..words], fd) {
            crate::poll::fd_set_mark(oeset.as_mut_slice(), fd);
            total += 1;
        }
    }
    let bytes = words * 8;
    let mut copy_out = |ptr: *mut u8, src: &[u64]| -> Result<(), SyscallError> {
        if bytes == 0 {
            return Ok(());
        }
        // lint-repr-c-copy: allow (fd_set u64[words] copy; kernel→user)
        let sb = unsafe { core::slice::from_raw_parts(src.as_ptr() as *const u8, bytes) };
        copy_to_user(ptr, sb)
    };
    if has_r {
        copy_out(readfds, orset.as_slice())?;
    }
    if has_w {
        copy_out(writefds, owset.as_slice())?;
    }
    if has_e {
        copy_out(exceptfds, oeset.as_slice())?;
    }
    poll_consume_delivered_psi(entries);
    Ok(total)
}

/// Fast single-word (`1 <= nb <= 64`) non-blocking / immediate-ready path for
/// `select(2)` and `pselect6(2)` (when no temporary sigmask is supplied).
///
/// Uses a single `UserAccessGuard` for copy-in (`copy_from_user_u64_opt_triple`)
/// and a single `UserAccessGuard` for write-back (`copy_to_user_u64_opt_triple`),
/// avoiding 768 bytes of `[u64; 16]` array zeroing and 16-entry `PollEntry` init.
/// Returns `Ok(Some(total))` when completed immediately (or `Err`), and
/// `Ok(None)` when blocking in `poll_wait_loop` is required.
#[allow(clippy::too_many_arguments)]
fn try_select_single_word_fast(
    nb: usize,
    readfds: *mut u8,
    writefds: *mut u8,
    exceptfds: *mut u8,
    timeout_ms: Option<u64>,
    pid: ProcessId,
    entry_proc: Option<&ProcessArc>,
) -> Result<Option<(usize, bool)>, SyscallError> {
    if nb == 0 || nb > 64 {
        return Ok(None);
    }
    let (mut rw, mut ww, mut ew) = crate::usercopy::copy_from_user_u64_opt_triple(
        readfds as *const u8,
        writefds as *const u8,
        exceptfds as *const u8,
    )
    .map_err(|_| SyscallError::EFAULT)?;
    let trim = if nb == 64 { u64::MAX } else { (1u64 << nb) - 1 };
    rw &= trim;
    ww &= trim;
    ew &= trim;

    let mut combined = rw | ww | ew;
    let active = combined.count_ones() as usize;
    const FAST_SLOTS: usize = 8;
    if active > FAST_SLOTS {
        return Ok(None);
    }

    if active == 0 {
        if timeout_ms != Some(0) {
            return Ok(None);
        }
        crate::usercopy::copy_to_user_u64_opt_triple(readfds, 0, writefds, 0, exceptfds, 0)
            .map_err(|_| SyscallError::EFAULT)?;
        return Ok(Some((0, true)));
    }

    if active == 1 {
        let bit = combined.trailing_zeros() as usize;
        let mask = 1u64 << bit;
        let mut events = 0i16;
        if (rw & mask) != 0 {
            events |= crate::poll::POLLIN;
        }
        if (ww & mask) != 0 {
            events |= crate::poll::POLLOUT;
        }
        if (ew & mask) != 0 {
            events |= crate::poll::POLLPRI;
        }
        let mut single = [PollEntry {
            fd: bit as i32,
            events,
            revents: 0,
            kind: FdKind::Skip,
            psi_event_gen: 0,
        }];
        let ready = poll_scan_with_proc(pid, entry_proc, &mut single)?;
        if single[0].revents & crate::poll::POLLNVAL != 0 {
            return Err(SyscallError::EBADF);
        }
        if ready == 0 && timeout_ms != Some(0) {
            return Ok(None);
        }
        let (rd, wr, ex) = crate::poll::select_bits(single[0].revents);
        let mut orw = 0u64;
        let mut oww = 0u64;
        let mut oew = 0u64;
        let mut total = 0usize;
        if rd && (rw & mask) != 0 {
            orw = mask;
            total += 1;
        }
        if wr && (ww & mask) != 0 {
            oww = mask;
            total += 1;
        }
        if ex && (ew & mask) != 0 {
            oew = mask;
            total += 1;
        }
        crate::usercopy::copy_to_user_u64_opt_triple(readfds, orw, writefds, oww, exceptfds, oew)
            .map_err(|_| SyscallError::EFAULT)?;
        poll_consume_delivered_psi(&single);
        return Ok(Some((total, true)));
    }

    let mut buf = core::array::from_fn::<PollEntry, FAST_SLOTS, _>(|_| PollEntry {
        fd: -1,
        events: 0,
        revents: 0,
        kind: FdKind::Skip,
        psi_event_gen: 0,
    });
    let mut len = 0usize;
    while combined != 0 {
        let bit = combined.trailing_zeros() as usize;
        combined &= combined - 1;
        let mask = 1u64 << bit;
        let mut events = 0i16;
        if (rw & mask) != 0 {
            events |= crate::poll::POLLIN;
        }
        if (ww & mask) != 0 {
            events |= crate::poll::POLLOUT;
        }
        if (ew & mask) != 0 {
            events |= crate::poll::POLLPRI;
        }
        buf[len] = PollEntry {
            fd: bit as i32,
            events,
            revents: 0,
            kind: FdKind::Skip,
            psi_event_gen: 0,
        };
        len += 1;
    }

    let ready = poll_scan_with_proc(pid, entry_proc, &mut buf[..len])?;
    if buf[..len]
        .iter()
        .any(|e| e.revents & crate::poll::POLLNVAL != 0)
    {
        return Err(SyscallError::EBADF);
    }
    if ready == 0 && timeout_ms != Some(0) {
        return Ok(None);
    }

    let mut orw = 0u64;
    let mut oww = 0u64;
    let mut oew = 0u64;
    let mut total = 0usize;
    for e in &buf[..len] {
        let (rd, wr, ex) = crate::poll::select_bits(e.revents);
        let mask = 1u64 << (e.fd as usize);
        if rd && (rw & mask) != 0 {
            orw |= mask;
            total += 1;
        }
        if wr && (ww & mask) != 0 {
            oww |= mask;
            total += 1;
        }
        if ex && (ew & mask) != 0 {
            oew |= mask;
            total += 1;
        }
    }
    crate::usercopy::copy_to_user_u64_opt_triple(readfds, orw, writefds, oww, exceptfds, oew)
        .map_err(|_| SyscallError::EFAULT)?;
    poll_consume_delivered_psi(&buf[..len]);
    Ok(Some((total, true)))
}

/// select(2) — synchronous I/O multiplexing over fd_set bitmaps.
pub(super) fn sys_select(
    nfds_raw: i32,
    readfds: *mut u8,
    writefds: *mut u8,
    exceptfds: *mut u8,
    tv: *mut u8,
    entry_proc: Option<&ProcessArc>,
) -> Result<usize, SyscallError> {
    if nfds_raw < 0 {
        return Err(SyscallError::EINVAL);
    }
    // Clamp to MAX_FD (Linux clamps nfds to the fdtable size BEFORE sizing) — bits
    // in [MAX_FD, nfds) are never read or written (structural), matching Linux.
    let nb = core::cmp::min(nfds_raw as usize, crate::process::MAX_FD as usize);
    let (timeout_ms, timeout_ns, tv_was_zero) = if tv.is_null() {
        (None, None, true)
    } else {
        let (sec, usec) = poll_copyin_timeval(tv as *const u8)?;
        let ms = crate::poll::timeval_to_ms(sec, usec).map_err(|_| SyscallError::EINVAL)?;
        let ns = (sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add((usec as u64).saturating_mul(1_000));
        (ms, Some(ns), sec == 0 && usec == 0)
    };

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    if let Some((total, _)) = try_select_single_word_fast(
        nb, readfds, writefds, exceptfds, timeout_ms, pid, entry_proc,
    )? {
        if !tv.is_null() && !tv_was_zero {
            if let Some(t) = timeout_ms {
                let (sec, usec) = crate::poll::ms_to_timeval(t);
                let _ = poll_writeback_timeval(tv, sec, usec);
            }
        }
        return Ok(total);
    }

    let (words, rset, wset, eset, has_r, has_w, has_e) =
        select_copyin_sets(readfds, writefds, exceptfds, nb)?;
    let mut entries = select_build_entries(words, &rset, &wset, &eset, nb)?;

    let start = if !tv.is_null() && timeout_ms.is_some() {
        crate::time::get_ticks()
    } else {
        0
    };
    let select_preflight = (words > 0).then_some(PollWritePreflight::Select {
        readfds,
        writefds,
        exceptfds,
        bytes: words * 8,
    });
    let r = poll_wait_loop(pid, &mut entries, timeout_ns, true, select_preflight);

    // Remaining-time write-back on EVERY return path (raw-Linux; ignore fault).
    if !tv.is_null() && !tv_was_zero {
        if let Some(total) = timeout_ms {
            let elapsed = crate::time::get_ticks().saturating_sub(start);
            let (sec, usec) = crate::poll::ms_to_timeval(total.saturating_sub(elapsed));
            let _ = poll_writeback_timeval(tv, sec, usec);
        }
    }

    match r {
        Ok(_) => select_writeback_sets(
            &entries, words, &rset, &wset, &eset, has_r, has_w, has_e, readfds, writefds, exceptfds,
        ),
        // EINTR / EBADF: NO set write-back (Linux).
        Err(e) => Err(e),
    }
}

/// pselect6(2) — select with a timespec timeout + a temporary signal mask.
///
/// The 6th argument is a pointer to `{ const sigset_t* ss; size_t ss_len }`.
pub(super) fn sys_pselect6(
    nfds_raw: i32,
    readfds: *mut u8,
    writefds: *mut u8,
    exceptfds: *mut u8,
    ts: *mut u8,
    sigpack: u64,
    entry_proc: Option<&ProcessArc>,
) -> Result<usize, SyscallError> {
    if nfds_raw < 0 {
        return Err(SyscallError::EINVAL);
    }
    let nb = core::cmp::min(nfds_raw as usize, crate::process::MAX_FD as usize);

    // All fallible copy-ins BEFORE the mask swap (I6).
    let (timeout_ms, timeout_ns, ts_was_zero) = if ts.is_null() {
        (None, None, true)
    } else {
        let (sec, nsec) = poll_copyin_timespec(ts as *const u8)?;
        let ms = crate::poll::timespec_to_ms(sec, nsec).map_err(|_| SyscallError::EINVAL)?;
        let ns = (sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(nsec as u64);
        (ms, Some(ns), sec == 0 && nsec == 0)
    };
    // sigpack: { ss: u64 ptr, ss_len: u64 }.
    let new_mask: Option<u64> = if sigpack != 0 {
        let mut pack = [0u8; 16];
        copy_from_user(&mut pack, sigpack as *const u8)?;
        let ss = u64::from_ne_bytes(pack[0..8].try_into().unwrap());
        let ss_len = u64::from_ne_bytes(pack[8..16].try_into().unwrap());
        if ss == 0 {
            None
        } else {
            if ss_len as usize != LINUX_KERNEL_SIGSET_SIZE {
                return Err(SyscallError::EINVAL);
            }
            let mut b = [0u8; LINUX_KERNEL_SIGSET_SIZE];
            copy_from_user(&mut b, ss as *const u8)?;
            Some(u64::from_ne_bytes(b))
        }
    } else {
        None
    };

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    if new_mask.is_none() {
        if let Some((total, _)) = try_select_single_word_fast(
            nb, readfds, writefds, exceptfds, timeout_ms, pid, entry_proc,
        )? {
            if !ts.is_null() && !ts_was_zero {
                if let Some(t) = timeout_ms {
                    let (sec, nsec) = crate::poll::ms_to_timespec(t);
                    let _ = poll_writeback_timespec(ts, sec, nsec);
                }
            }
            return Ok(total);
        }
    }

    let (words, rset, wset, eset, has_r, has_w, has_e) =
        select_copyin_sets(readfds, writefds, exceptfds, nb)?;
    let mut entries = select_build_entries(words, &rset, &wset, &eset, nb)?;

    let mask_state: Option<(ProcessArc, u64)> = if let Some(m) = new_mask {
        let proc_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
        let (old, retarget) = {
            let mut p = proc_arc.lock();
            let old = p.blocked;
            p.blocked = crate::signal::apply_sigprocmask(old, SIG_SETMASK, m);
            p.bump_task_slow_event_seq();
            let released = p.recalc_shared_signals_mask(true);
            let retarget = (released != 0).then(|| (Arc::clone(&p.thread_group), released));
            (old, retarget)
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
        Some((proc_arc, old))
    } else {
        None
    };

    let start = if !ts.is_null() && timeout_ms.is_some() {
        crate::time::get_ticks()
    } else {
        0
    };
    let select_preflight = (words > 0).then_some(PollWritePreflight::Select {
        readfds,
        writefds,
        exceptfds,
        bytes: words * 8,
    });
    let r = poll_wait_loop(pid, &mut entries, timeout_ns, true, select_preflight);

    // Restore-or-stash the original mask (see sys_ppoll).
    if let Some((proc_arc, old)) = mask_state {
        let retarget = {
            let mut p = proc_arc.lock();
            if matches!(r, Err(SyscallError::EINTR))
                && crate::signal::has_deliverable_signal_locked(&p)
            {
                p.poll_restore_blocked = Some(old);
                p.bump_task_slow_event_seq();
                None
            } else {
                p.blocked = old;
                p.bump_task_slow_event_seq();
                let released = p.recalc_shared_signals_mask(false);
                (released != 0).then(|| (Arc::clone(&p.thread_group), released))
            }
        };
        if let Some((group, released)) = retarget {
            crate::process::retarget_shared_signals_mask(pid, &group, released);
        }
    }

    // Remaining-time write-back on EVERY path, AFTER the mask restore.
    if !ts.is_null() && !ts_was_zero {
        if let Some(total) = timeout_ms {
            let elapsed = crate::time::get_ticks().saturating_sub(start);
            let (sec, nsec) = crate::poll::ms_to_timespec(total.saturating_sub(elapsed));
            let _ = poll_writeback_timespec(ts, sec, nsec);
        }
    }

    match r {
        Ok(_) => select_writeback_sets(
            &entries, words, &rset, &wset, &eset, has_r, has_w, has_e, readfds, writefds, exceptfds,
        ),
        Err(e) => Err(e),
    }
}

/// Fast-leaf single-fd `poll(2)` / `ppoll(2)` (no temporary sigmask) using the
/// per-CPU `FilesTable` pointer and zero-`Arc`-clone `try_poll_ready_fast`.
/// Returns `None` when blocking, multi-fd, sigmask, or a non-fast fd is involved.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_poll_1fd_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    fds: u64,
    nfds: u64,
    timeout_arg: u64,
    is_ppoll: bool,
    sigmask: u64,
) -> Option<SyscallResult> {
    if nfds != 1 || fds == 0 || (is_ppoll && sigmask != 0) {
        return None;
    }
    let limit = crate::process::with_current_process_locked_on_cpu(cpu, pid, |p| {
        p.effective_rlimit(crate::process::RLIMIT_NOFILE).rlim_cur
    })?;
    if nfds > limit {
        return Some(Err(SyscallError::EINVAL));
    }
    let tmo_ptr = if is_ppoll {
        timeout_arg as *mut u8
    } else {
        core::ptr::null_mut()
    };
    let (timeout_ms, tmo_was_zero) = if is_ppoll {
        if tmo_ptr.is_null() {
            (None, true)
        } else {
            let (sec, nsec) = match poll_copyin_timespec(tmo_ptr as *const u8) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let ms = match crate::poll::timespec_to_ms(sec, nsec) {
                Ok(v) => v,
                Err(_) => return Some(Err(SyscallError::EINVAL)),
            };
            (ms, sec == 0 && nsec == 0)
        }
    } else {
        (poll_timeout_from_ms_arg(timeout_arg as i32), true)
    };

    let mut raw = [0u8; 8];
    if let Err(e) = copy_from_user(&mut raw, fds as *const u8) {
        return Some(Err(e));
    }
    let fd = i32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let events = i16::from_ne_bytes([raw[4], raw[5]]);

    let revents: i16 = if fd < 0 {
        0
    } else {
        crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
            let Some(desc) = files.get_fd_direct(fd) else {
                return Some(crate::poll::POLLNVAL);
            };
            desc.try_poll_ready_fast(events as u16).map(|r| r as i16)
        })??
    };

    if revents == 0 && timeout_ms != Some(0) {
        return None;
    }

    if is_ppoll && !tmo_ptr.is_null() && !tmo_was_zero {
        if let Some(total) = timeout_ms {
            let (sec, nsec) = crate::poll::ms_to_timespec(total);
            let _ = poll_writeback_timespec(tmo_ptr, sec, nsec);
        }
    }
    let rev = revents.to_ne_bytes();
    if let Err(e) = copy_to_user((fds as usize).wrapping_add(6) as *mut u8, &rev) {
        return Some(Err(e));
    }
    Some(Ok(usize::from(revents != 0)))
}

/// Fast-leaf single-word (`1 <= nfds <= 64`) `select(2)` / `pselect6(2)` using
/// the per-CPU `FilesTable` pointer and zero-`Arc`-clone `try_poll_ready_fast`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_select_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    nfds_raw: i32,
    readfds: *mut u8,
    writefds: *mut u8,
    exceptfds: *mut u8,
    timeout_ptr: *mut u8,
    sigpack: u64,
    is_pselect6: bool,
) -> Option<SyscallResult> {
    if nfds_raw < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let nb = core::cmp::min(nfds_raw as usize, crate::process::MAX_FD as usize);
    if nb == 0 || nb > 64 {
        return None;
    }
    let (timeout_ms, was_zero) = if timeout_ptr.is_null() {
        (None, true)
    } else if is_pselect6 {
        let (sec, nsec) = match poll_copyin_timespec(timeout_ptr as *const u8) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let ms = match crate::poll::timespec_to_ms(sec, nsec) {
            Ok(v) => v,
            Err(_) => return Some(Err(SyscallError::EINVAL)),
        };
        (ms, sec == 0 && nsec == 0)
    } else {
        let (sec, usec) = match poll_copyin_timeval(timeout_ptr as *const u8) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let ms = match crate::poll::timeval_to_ms(sec, usec) {
            Ok(v) => v,
            Err(_) => return Some(Err(SyscallError::EINVAL)),
        };
        (ms, sec == 0 && usec == 0)
    };
    if is_pselect6 && sigpack != 0 {
        let mut pack = [0u8; 16];
        if let Err(e) = copy_from_user(&mut pack, sigpack as *const u8) {
            return Some(Err(e));
        }
        let ss = u64::from_ne_bytes(pack[0..8].try_into().unwrap());
        if ss != 0 {
            return None;
        }
    }

    let (mut rw, mut ww, mut ew) = match crate::usercopy::copy_from_user_u64_opt_triple(
        readfds as *const u8,
        writefds as *const u8,
        exceptfds as *const u8,
    ) {
        Ok(v) => v,
        Err(_) => return Some(Err(SyscallError::EFAULT)),
    };
    let trim = if nb == 64 { u64::MAX } else { (1u64 << nb) - 1 };
    rw &= trim;
    ww &= trim;
    ew &= trim;
    let combined = rw | ww | ew;
    if combined == 0 {
        if timeout_ms != Some(0) {
            return None;
        }
        if crate::usercopy::copy_to_user_u64_opt_triple(readfds, 0, writefds, 0, exceptfds, 0)
            .is_err()
        {
            return Some(Err(SyscallError::EFAULT));
        }
        if !timeout_ptr.is_null() && !was_zero {
            if let Some(t) = timeout_ms {
                if is_pselect6 {
                    let (sec, nsec) = crate::poll::ms_to_timespec(t);
                    let _ = poll_writeback_timespec(timeout_ptr, sec, nsec);
                } else {
                    let (sec, usec) = crate::poll::ms_to_timeval(t);
                    let _ = poll_writeback_timeval(timeout_ptr, sec, usec);
                }
            }
        }
        return Some(Ok(0));
    }

    let scan = crate::process::with_current_files_locked_on_cpu(cpu, pid, |files| {
        let mut rem = combined;
        let mut orw = 0u64;
        let mut oww = 0u64;
        let mut oew = 0u64;
        let mut total = 0usize;
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let mask = 1u64 << bit;
            let Some(desc) = files.get_fd_direct(bit as i32) else {
                return Some(Err(SyscallError::EBADF));
            };
            let mut events = 0u16;
            if (rw & mask) != 0 {
                events |= crate::poll::POLLIN as u16;
            }
            if (ww & mask) != 0 {
                events |= crate::poll::POLLOUT as u16;
            }
            if (ew & mask) != 0 {
                events |= crate::poll::POLLPRI as u16;
            }
            let rev = desc.try_poll_ready_fast(events)? as i16;
            let (rd, wr, ex) = crate::poll::select_bits(rev);
            if rd && (rw & mask) != 0 {
                orw |= mask;
                total += 1;
            }
            if wr && (ww & mask) != 0 {
                oww |= mask;
                total += 1;
            }
            if ex && (ew & mask) != 0 {
                oew |= mask;
                total += 1;
            }
        }
        Some(Ok((orw, oww, oew, total)))
    })??;

    let (orw, oww, oew, total) = match scan {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    if total == 0 && timeout_ms != Some(0) {
        return None;
    }
    if crate::usercopy::copy_to_user_u64_opt_triple(readfds, orw, writefds, oww, exceptfds, oew)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    if !timeout_ptr.is_null() && !was_zero {
        if let Some(t) = timeout_ms {
            if is_pselect6 {
                let (sec, nsec) = crate::poll::ms_to_timespec(t);
                let _ = poll_writeback_timespec(timeout_ptr, sec, nsec);
            } else {
                let (sec, usec) = crate::poll::ms_to_timeval(t);
                let _ = poll_writeback_timeval(timeout_ptr, sec, usec);
            }
        }
    }
    Some(Ok(total))
}

#[cfg(test)]
mod select_fdset_tests {
    use super::*;

    #[test]
    fn small_fd_set_handles_inline_and_high_fd_above_1024() {
        // The high FD set charges BlockingIo. Keep that charge outside the
        // global before/after snapshots in helpers::io_scratch_buffer_tests.
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        assert_eq!(check_poll_nfds(0, None), Ok(()));
        assert_eq!(check_poll_nfds(u64::MAX, None), Err(SyscallError::EINVAL));
        // <= 1024 FDs stay strictly inline.
        let mut inline_set = SmallFdSet::try_zeroed(16).expect("inline 1024-fd set");
        assert!(matches!(inline_set, SmallFdSet::Inline { .. }));
        assert_eq!(inline_set.as_slice().len(), 16);
        inline_set.as_mut_slice()[15] = 1u64 << 63;
        assert_eq!(inline_set[15], 1u64 << 63);

        // > 1024 FDs (up to 65_536 -> 1024 u64 words) spill to admitted BlockingIo heap.
        let mut high_set = SmallFdSet::try_zeroed(1024).expect("heap 65536-fd set");
        assert!(matches!(high_set, SmallFdSet::Heap(_)));
        assert_eq!(high_set.as_slice().len(), 1024);
        high_set.as_mut_slice()[1023] = 1u64 << 63; // FD 65535
        assert_eq!(high_set[1023], 1u64 << 63);
    }

    /// Regression test for PR #498: `check_poll_nfds` enforces `RLIMIT_NOFILE`
    /// on a `ProcessArc`, and `poll_snapshot_kinds_with_proc` checks
    /// `wait_should_abort` between 64-entry chunks and returns `EINTR`.
    #[test]
    fn poll_check_nfds_enforces_rlimit_nofile_and_snapshot_aborts_every_64() {
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = crate::process::reserve_test_pids::<1>();
        let pcb = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("poll-nfds", ""),
            120,
        )
        .expect("poll-nfds pcb");
        {
            let mut p = pcb.lock();
            let mut nofile_lim = p.effective_rlimit(crate::process::RLIMIT_NOFILE);
            nofile_lim.rlim_cur = 8;
            p.set_rlimit(crate::process::RLIMIT_NOFILE, nofile_lim);
        }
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
        let _cleanup = ProcCleanup(pid, Arc::clone(&pcb));

        // 1. `check_poll_nfds` honors `RLIMIT_NOFILE` on `Some(&proc)`.
        assert_eq!(check_poll_nfds(0, Some(&pcb)), Ok(()));
        assert_eq!(check_poll_nfds(8, Some(&pcb)), Ok(()));
        assert_eq!(check_poll_nfds(9, Some(&pcb)), Err(SyscallError::EINVAL));

        // 2. 65-entry `poll_snapshot_kinds_with_proc` aborts with EINTR on chunk 1
        //    when an aborting signal is pending, and succeeds once cleared.
        let mut entries: alloc::vec::Vec<PollEntry> = (0..65)
            .map(|_| PollEntry {
                fd: -1,
                events: 0,
                revents: 0,
                kind: FdKind::Nval,
                psi_event_gen: 0,
            })
            .collect();

        pcb.lock()
            .pending_kill
            .store(true, core::sync::atomic::Ordering::Release);
        // 64-entry negative control: a single chunk completes without hitting
        // the inter-chunk cancellation point.
        assert_eq!(
            poll_snapshot_kinds_with_proc(pid, Some(&pcb), &mut entries[..64]),
            Ok(()),
            "64-entry poll snapshot must complete within one chunk before checking signal"
        );
        assert_eq!(
            poll_snapshot_kinds_with_proc(pid, Some(&pcb), &mut entries),
            Err(SyscallError::EINTR),
            "65-entry poll snapshot must abort with EINTR at 64-entry chunk boundary"
        );

        pcb.lock()
            .pending_kill
            .store(false, core::sync::atomic::Ordering::Release);
        assert_eq!(
            poll_snapshot_kinds_with_proc(pid, Some(&pcb), &mut entries),
            Ok(())
        );
    }
}
