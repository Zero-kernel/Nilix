//! `/dev/net/tun` Open File Description State & Data Plane
//!
//! Bridges VFS open file descriptions for `/dev/net/tun` to [`net::tuntap`] and
//! [`net::stack`], providing `TUNSETIFF`, `TUNGETIFF`, `TUNSETPERSIST`,
//! `TUNGETFEATURES`, blocking/non-blocking `read`/`write`, and `poll`/`epoll`
//! readiness integration.
//!
//! # Security & Locking
//! - Each opened `/dev/net/tun` handle pins the caller's `NetNamespace` at
//!   `open(2)` time so container runtimes/VPN daemons hold namespace-isolated
//!   FDs across `setns(CLONE_NEWNET)`.
//! - `TUNSETIFF` and `TUNSETPERSIST` enforce `CAP_NET_ADMIN` in the root user
//!   namespace (`current_has_net_admin()`).
//! - `TunTapHandle::attached` mutex is NEVER held while invoking `net::stack`,
//!   `PollWaitGuard`, `epoll`, or `usercopy`.

use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use mm::{arc_charge_bytes, try_reserve_heap, HeapCharge, HeapClass};
use spin::Mutex;

use crate::net_namespace::{current_has_net_admin, NetNamespace};
use crate::poll::PollStatus;
use crate::syscall::SyscallError;
use crate::wait_key::{self, PollWaitGuard, WaitKey};

/// Linux `/dev/net/tun` misc character device major/minor (`10:200`).
pub const TUN_DEV_MAJOR: u32 = 10;
pub const TUN_DEV_MINOR: u32 = 200;

/// Supported `TUNGETFEATURES` bitmask (`IFF_TUN | IFF_TAP | IFF_NO_PI`).
pub const TUNTAP_SUPPORTED_FEATURES: u32 =
    (net::tuntap::IFF_TUN | net::tuntap::IFF_TAP | net::tuntap::IFF_NO_PI) as u32;

#[derive(Clone, Copy)]
struct AttachedState {
    dev_id: u64,
    ifindex: u32,
    mode: net::tuntap::TunTapMode,
    no_pi: bool,
}

struct TunTapHandle {
    net_ns: Arc<NetNamespace>,
    attached: Mutex<Option<AttachedState>>,
    /// Lock-free snapshots for `poll`/`epoll` readiness without taking `attached`.
    dev_id_fast: AtomicU64,
    ifindex_fast: AtomicU32,
    _heap_charge: HeapCharge,
}

impl Drop for TunTapHandle {
    fn drop(&mut self) {
        let state = *self.attached.lock();
        if let Some(st) = state {
            let ns_id = self.net_ns.id().0;
            let (deleted, dev_id, cascade_vlans, _retire_guard) =
                net::tuntap::detach_tuntap(ns_id, st.ifindex);
            if deleted {
                self.net_ns.cleanup_deleted_ifindex(st.ifindex);
                for &vidx in cascade_vlans.as_slice() {
                    self.net_ns.cleanup_deleted_ifindex(vidx);
                    crate::netlink::emit_netdev_uevent(ns_id, "remove", "", vidx);
                }
            }
            if let Some(id) = dev_id {
                crate::epoll::detach_watches_for_wait_key(WaitKey::TunTap(id));
                wait_key::notify_wait_key(WaitKey::TunTap(id));
            }
        }
    }
}

/// Shareable open-file-description handle for `/dev/net/tun` (cloned on `dup`/`fork`).
#[derive(Clone)]
pub struct TunTapEndpoint {
    handle: Arc<TunTapHandle>,
}

fn map_tuntap_error(err: net::tuntap::TunTapError) -> SyscallError {
    match err {
        net::tuntap::TunTapError::InvalidName
        | net::tuntap::TunTapError::InvalidFlags
        | net::tuntap::TunTapError::InvalidAddress
        | net::tuntap::TunTapError::InvalidPrefix
        | net::tuntap::TunTapError::InvalidMtu
        | net::tuntap::TunTapError::InvalidPacket => SyscallError::EINVAL,
        net::tuntap::TunTapError::NameExists | net::tuntap::TunTapError::AddrExists => {
            SyscallError::EEXIST
        }
        net::tuntap::TunTapError::Busy => SyscallError::EBUSY,
        net::tuntap::TunTapError::NotFound => SyscallError::ENODEV,
        net::tuntap::TunTapError::WouldBlock => SyscallError::EAGAIN,
        net::tuntap::TunTapError::LinkDown => SyscallError::ENETDOWN,
        net::tuntap::TunTapError::TableFull | net::tuntap::TunTapError::NoMemory => {
            SyscallError::ENOMEM
        }
    }
}

/// Open a new unattached `/dev/net/tun` endpoint pinned to the current process's
/// network namespace.
pub fn open_tuntap_endpoint() -> Result<TunTapEndpoint, SyscallError> {
    let pid = crate::process::current_pid().ok_or(SyscallError::ESRCH)?;
    let proc_arc = crate::process::get_process(pid).ok_or(SyscallError::ESRCH)?;
    let net_ns = {
        let proc = proc_arc.lock();
        Arc::clone(&proc.net_ns)
    };
    let charge_bytes = arc_charge_bytes::<TunTapHandle>().map_err(|_| SyscallError::ENOMEM)?;
    let reservation =
        try_reserve_heap(HeapClass::Device, charge_bytes).map_err(|_| SyscallError::ENOMEM)?;
    let heap_charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;
    let handle = Arc::try_new(TunTapHandle {
        net_ns,
        attached: Mutex::new(None),
        dev_id_fast: AtomicU64::new(0),
        ifindex_fast: AtomicU32::new(0),
        _heap_charge: heap_charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;
    Ok(TunTapEndpoint { handle })
}

impl TunTapEndpoint {
    /// Owning network namespace ID.
    #[inline]
    pub fn net_ns_id(&self) -> u64 {
        self.handle.net_ns.id().0
    }

    /// Lock-free `(dev_id, ifindex)` pair (`(0, 0)` while unattached).
    #[inline]
    pub fn attached_ids(&self) -> (u64, u32) {
        (
            self.handle.dev_id_fast.load(Ordering::Acquire),
            self.handle.ifindex_fast.load(Ordering::Acquire),
        )
    }

    /// `ioctl(fd, TUNSETIFF, &ifr)` — attach or create a TUN/TAP device.
    pub fn set_iff(&self, requested_name: &str, flags: u16) -> Result<String, SyscallError> {
        if !current_has_net_admin() {
            return Err(SyscallError::EPERM);
        }
        // Reject unknown flag bits outside supported Linux TUN/TAP flags.
        let allowed_mask = net::tuntap::IFF_TUN
            | net::tuntap::IFF_TAP
            | net::tuntap::IFF_NO_PI
            | net::tuntap::IFF_TUN_EXCL;
        if (flags & !allowed_mask) != 0 {
            return Err(SyscallError::EINVAL);
        }

        let mut guard = self.handle.attached.lock();
        if guard.is_some() {
            return Err(SyscallError::EINVAL);
        }

        let ns_id = self.handle.net_ns.id().0;
        let info = net::tuntap::attach_or_create_tuntap(ns_id, requested_name, flags)
            .map_err(map_tuntap_error)?;
        *guard = Some(AttachedState {
            dev_id: info.dev_id,
            ifindex: info.ifindex,
            mode: info.mode,
            no_pi: info.no_pi,
        });
        self.handle
            .ifindex_fast
            .store(info.ifindex, Ordering::Release);
        self.handle
            .dev_id_fast
            .store(info.dev_id, Ordering::Release);
        Ok(info.name)
    }

    /// Roll back a just-completed `set_iff` attachment if copying `ifreq` back to
    /// userspace faults (prevents leaving the FD permanently attached on `EFAULT`).
    pub fn rollback_set_iff(&self) {
        let state = {
            let mut guard = self.handle.attached.lock();
            self.handle.ifindex_fast.store(0, Ordering::Release);
            self.handle.dev_id_fast.store(0, Ordering::Release);
            guard.take()
        };
        if let Some(st) = state {
            let ns_id = self.handle.net_ns.id().0;
            let (deleted, dev_id, cascade_vlans, _retire_guard) =
                net::tuntap::detach_tuntap(ns_id, st.ifindex);
            if deleted {
                self.handle.net_ns.cleanup_deleted_ifindex(st.ifindex);
                for &vidx in cascade_vlans.as_slice() {
                    self.handle.net_ns.cleanup_deleted_ifindex(vidx);
                }
            }
            if let Some(id) = dev_id {
                crate::epoll::detach_watches_for_wait_key(WaitKey::TunTap(id));
                wait_key::notify_wait_key(WaitKey::TunTap(id));
            }
        }
    }

    /// `ioctl(fd, TUNGETIFF, &ifr)` — query attached device name and flags.
    pub fn get_iff(&self) -> Result<(String, u16), SyscallError> {
        let st = (*self.handle.attached.lock()).ok_or(SyscallError::EBADF)?;
        let snap = net::tuntap::lookup_tuntap_by_index(self.handle.net_ns.id().0, st.ifindex)
            .map_err(map_tuntap_error)?;
        let mut flags = match snap.mode {
            net::tuntap::TunTapMode::Tun => net::tuntap::IFF_TUN,
            net::tuntap::TunTapMode::Tap => net::tuntap::IFF_TAP,
        };
        if snap.no_pi {
            flags |= net::tuntap::IFF_NO_PI;
        }
        Ok((snap.name, flags))
    }

    /// `ioctl(fd, TUNSETPERSIST, enable)` — mark the attached interface persistent/ephemeral.
    pub fn set_persist(&self, persist: bool) -> Result<(), SyscallError> {
        if !current_has_net_admin() {
            return Err(SyscallError::EPERM);
        }
        let st = (*self.handle.attached.lock()).ok_or(SyscallError::EBADF)?;
        net::tuntap::set_tuntap_persist(self.handle.net_ns.id().0, st.ifindex, persist)
            .map_err(map_tuntap_error)
    }

    /// Read one packet from the attached TUN/TAP RX queue into `dst`.
    pub fn read(&self, dst: &mut [u8], nonblock: bool) -> Result<usize, SyscallError> {
        let mut nop = |_: &[u8]| Ok(());
        self.read_with_commit(dst, nonblock, &mut nop)
    }

    /// Transactional read from `/dev/net/tun` (re-queues packet on `commit` error).
    pub fn read_with_commit(
        &self,
        dst: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let st = (*self.handle.attached.lock()).ok_or(SyscallError::EBADF)?;
        let ns_id = self.handle.net_ns.id().0;
        let key = WaitKey::TunTap(st.dev_id);

        loop {
            match net::tuntap::dequeue_tuntap_rx_with_commit(ns_id, st.ifindex, dst, |slice| {
                commit(slice)
            }) {
                Ok(n) => return Ok(n),
                Err(Err(commit_err)) => return Err(commit_err),
                Err(Ok(net::tuntap::TunTapError::WouldBlock)) => {
                    if nonblock {
                        return Err(SyscallError::EAGAIN);
                    }
                    if crate::process::current_pid().is_some_and(crate::signal::has_pending_signals)
                    {
                        return Err(SyscallError::EINTR);
                    }
                    if let Some(wait_guard) = PollWaitGuard::try_acquire(&[key]) {
                        wait_guard.prepare_scan();
                        if net::tuntap::tuntap_has_rx(ns_id, st.ifindex) {
                            continue;
                        }
                        if crate::process::current_pid()
                            .is_some_and(crate::signal::has_pending_signals)
                        {
                            return Err(SyscallError::EINTR);
                        }
                        let outcome = wait_guard.wait_with_timeout(None);
                        if matches!(outcome, net::WaitOutcome::Interrupted) {
                            return Err(SyscallError::EINTR);
                        }
                    } else {
                        crate::scheduler_hook::force_reschedule();
                    }
                }
                Err(Ok(err)) => return Err(map_tuntap_error(err)),
            }
        }
    }

    /// Write one packet from userspace into the kernel network stack via TUN/TAP.
    pub fn write(&self, data: &[u8]) -> Result<usize, SyscallError> {
        let st = (*self.handle.attached.lock()).ok_or(SyscallError::EBADF)?;
        let ns_id = self.handle.net_ns.id().0;
        let (mode, no_pi, mtu, _mac) =
            net::tuntap::prepare_tuntap_user_write(ns_id, st.ifindex, data)
                .map_err(map_tuntap_error)?;

        let payload = if no_pi {
            data
        } else {
            if data.len() <= net::tuntap::TUN_PI_LEN {
                return Err(SyscallError::EINVAL);
            }
            &data[net::tuntap::TUN_PI_LEN..]
        };

        let inject_res = match mode {
            net::tuntap::TunTapMode::Tun => {
                if payload.len() > mtu as usize {
                    return Err(SyscallError::EMSGSIZE);
                }
                net::stack::inject_tuntap_ipv4(ns_id, st.ifindex, payload)
            }
            net::tuntap::TunTapMode::Tap => {
                let vlan_overhead = if payload.len() >= net::ethernet::ETH_HEADER_LEN
                    && u16::from_be_bytes([payload[12], payload[13]])
                        == net::ethernet::ETHERTYPE_VLAN
                {
                    net::ethernet::ETH_VLAN_TAG_LEN
                } else {
                    0
                };
                if payload.len() > net::ethernet::ETH_HEADER_LEN + vlan_overhead + mtu as usize {
                    return Err(SyscallError::EMSGSIZE);
                }
                net::stack::inject_tuntap_ethernet(ns_id, st.ifindex, payload)
            }
        };

        inject_res.map_err(|e| match e {
            net::TxError::InvalidBuffer => SyscallError::EINVAL,
            net::TxError::MessageTooLarge => SyscallError::EMSGSIZE,
            net::TxError::QueueFull => SyscallError::EAGAIN,
            net::TxError::NoMemory | net::TxError::NoBuffers => SyscallError::ENOMEM,
            net::TxError::LinkDown => SyscallError::ENETDOWN,
            _ => SyscallError::EIO,
        })?;
        net::tuntap::record_tuntap_rx_accepted(ns_id, st.ifindex, payload.len());
        Ok(data.len())
    }

    /// Compute `poll`/`epoll` readiness status for this `/dev/net/tun` handle.
    pub fn poll_status(&self) -> PollStatus {
        let (_, ifindex) = self.attached_ids();
        poll_status_for_ifindex(self.net_ns_id(), ifindex)
    }
}

/// Compute `poll`/`epoll` readiness for a TUN/TAP device `(ns_id, ifindex)`.
pub fn poll_status_for_ifindex(ns_id: u64, ifindex: u32) -> PollStatus {
    if ifindex == 0 {
        return PollStatus {
            readable: false,
            writable: false,
            hup: false,
            err: true,
            rdhup: false,
        };
    }
    let readable = net::tuntap::tuntap_has_rx(ns_id, ifindex);
    let writable = net::tuntap::lookup_tuntap_by_index(ns_id, ifindex).is_ok();
    PollStatus {
        readable,
        writable,
        hup: !writable,
        err: false,
        rdhup: false,
    }
}
