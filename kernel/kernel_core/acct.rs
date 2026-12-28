//! BSD Process Accounting (`acct(163)` — Linux `struct acct_v3`, 64 bytes)
//!
//! Implements Linux `acct_v3` process accounting records written on thread-group
//! exit when enabled via `acct(const char *filename)`.
//!
//! # Performance & Lock Discipline
//! - `ACCT_ACTIVE` atomic fast-path guarantees zero lock acquisition and zero
//!   overhead on process exit when accounting is disabled.
//! - `ACCT_STATE` is never held across VFS I/O: callers clone the `Arc` target
//!   descriptor under `ACCT_STATE`, drop the lock, and append via the VFS
//!   callback outside all spinlocks.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

use crate::process::{FileDescriptor, ProcessId};
use crate::syscall::SyscallError;

/// Linux `ACCT_VERSION` for `struct acct_v3` (64 bytes).
pub const ACCT_VERSION_V3: u8 = 3;

/// `ac_flag`: process forked but did not `exec`.
pub const AFORK: u8 = 0x01;
/// `ac_flag`: used super-user privileges.
pub const ASU: u8 = 0x02;
/// `ac_flag`: dumped core.
pub const ACORE: u8 = 0x08;
/// `ac_flag`: killed by a signal.
pub const AXSIG: u8 = 0x10;

/// Linux `AHZ` accounting clock frequency (100 Hz = 10 ms ticks).
pub const AHZ: u64 = 100;

/// VFS callbacks registered by `vfs` for opening and appending to the
/// process accounting backing file without touching process FD tables.
#[derive(Clone, Copy)]
pub struct VfsAcctCallbacks {
    /// Open `path` as a writable regular file (must already exist, matching
    /// Linux `acct(2)` semantics: returns `ENOENT` if missing, `EACCES`/`EISDIR`
    /// if not a writable regular file).
    pub open_existing_regular: fn(&str) -> Result<FileDescriptor, SyscallError>,
    /// Append `data` to the end of the accounting file.
    pub append: fn(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
}

static VFS_ACCT_CALLBACKS: spin::Once<VfsAcctCallbacks> = spin::Once::new();
static ACCT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACCT_TARGET: Mutex<Option<Arc<FileDescriptor>>> = Mutex::new(None);
/// Sleepable atomic lock serializing appends to the active accounting file so
/// concurrent exiting processes never interleave partial 64-byte records and
/// blocking filesystems (e.g. FUSE) never sleep while holding a `spin::Mutex`.
static ACCT_WRITE_BUSY: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static ACCT_WRITE_CONTENTION_EVENTS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

struct AcctWriteGuard;

impl AcctWriteGuard {
    fn acquire_with(mut on_contend: impl FnMut() -> bool) -> Option<Self> {
        while ACCT_WRITE_BUSY
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            if !on_contend() {
                return None;
            }
        }
        Some(Self)
    }

    fn acquire() -> Self {
        Self::acquire_with(|| {
            #[cfg(test)]
            {
                // Test contention counter. lint-fetch-add: allow
                ACCT_WRITE_CONTENTION_EVENTS.fetch_add(1, Ordering::AcqRel);
                extern crate std;
                std::thread::yield_now();
            }
            #[cfg(not(test))]
            if crate::process::current_task_is_runnable_for_sleepable_drain() {
                crate::drain_and_force_reschedule();
            } else {
                core::hint::spin_loop();
            }
            true
        })
        .unwrap_or_else(|| unreachable!("unbounded AcctWriteGuard::acquire_with never times out"))
    }

    #[cfg(test)]
    fn try_acquire_until(deadline: crate::acct::tests::InstantAlias) -> Option<Self> {
        extern crate std;
        Self::acquire_with(|| {
            // Test contention counter. lint-fetch-add: allow
            ACCT_WRITE_CONTENTION_EVENTS.fetch_add(1, Ordering::AcqRel);
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::yield_now();
            true
        })
    }
}

impl Drop for AcctWriteGuard {
    fn drop(&mut self) {
        ACCT_WRITE_BUSY.store(false, Ordering::Release);
    }
}

/// Register VFS callbacks for BSD process accounting during VFS initialization.
pub fn register_vfs_acct_callbacks(callbacks: VfsAcctCallbacks) {
    VFS_ACCT_CALLBACKS.call_once(|| callbacks);
}

#[inline]
pub fn is_active() -> bool {
    ACCT_ACTIVE.load(Ordering::Acquire)
}

/// Linux `comp_t` 16-bit base-8 floating-point encoder (3-bit exponent, 13-bit mantissa).
/// Matches Linux `kernel/acct.c::encode_comp_t`.
#[inline]
pub fn encode_comp_t(mut value: u64) -> u16 {
    const MANTSIZE: u32 = 13;
    const MAXFRACT: u64 = (1 << MANTSIZE) - 1;
    let mut exp: u16 = 0;
    let mut rnd: u64 = 0;

    while value > MAXFRACT {
        rnd = value & (1 << 2);
        value >>= 3;
        exp += 1;
    }
    if rnd != 0 && {
        value += 1;
        value > MAXFRACT
    } {
        value >>= 3;
        exp += 1;
    }
    if exp > 7 {
        return 0xffff;
    }
    (exp << MANTSIZE) | (value as u16)
}

/// Linux `struct acct_v3` (exact 64-byte ABI layout on x86-64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AcctV3 {
    pub ac_flag: u8,
    pub ac_version: u8,
    pub ac_tty: u16,
    pub ac_exitcode: u32,
    pub ac_uid: u32,
    pub ac_gid: u32,
    pub ac_pid: u32,
    pub ac_ppid: u32,
    pub ac_btime: u32,
    pub ac_etime: f32,
    pub ac_utime: u16,
    pub ac_stime: u16,
    pub ac_mem: u16,
    pub ac_io: u16,
    pub ac_rw: u16,
    pub ac_minflt: u16,
    pub ac_majflt: u16,
    pub ac_swaps: u16,
    pub ac_comm: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<AcctV3>() == 64);

impl AcctV3 {
    /// Serialize this 64-byte `acct_v3` record into little-endian bytes.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0] = self.ac_flag;
        out[1] = self.ac_version;
        out[2..4].copy_from_slice(&self.ac_tty.to_le_bytes());
        out[4..8].copy_from_slice(&self.ac_exitcode.to_le_bytes());
        out[8..12].copy_from_slice(&self.ac_uid.to_le_bytes());
        out[12..16].copy_from_slice(&self.ac_gid.to_le_bytes());
        out[16..20].copy_from_slice(&self.ac_pid.to_le_bytes());
        out[20..24].copy_from_slice(&self.ac_ppid.to_le_bytes());
        out[24..28].copy_from_slice(&self.ac_btime.to_le_bytes());
        out[28..32].copy_from_slice(&self.ac_etime.to_bits().to_le_bytes());
        out[32..34].copy_from_slice(&self.ac_utime.to_le_bytes());
        out[34..36].copy_from_slice(&self.ac_stime.to_le_bytes());
        out[36..38].copy_from_slice(&self.ac_mem.to_le_bytes());
        out[38..40].copy_from_slice(&self.ac_io.to_le_bytes());
        out[40..42].copy_from_slice(&self.ac_rw.to_le_bytes());
        out[42..44].copy_from_slice(&self.ac_minflt.to_le_bytes());
        out[44..46].copy_from_slice(&self.ac_majflt.to_le_bytes());
        out[46..48].copy_from_slice(&self.ac_swaps.to_le_bytes());
        out[48..64].copy_from_slice(&self.ac_comm);
        out
    }
}

/// Enable BSD process accounting writing to an existing regular file at `path`.
pub fn enable_acct(path: &str) -> Result<(), SyscallError> {
    if path.is_empty() {
        return Err(SyscallError::ENOENT);
    }
    let cbs = VFS_ACCT_CALLBACKS.get().ok_or(SyscallError::EOPNOTSUPP)?;
    let fd = (cbs.open_existing_regular)(path)?;
    let arc_fd = Arc::try_new(fd).map_err(|_| SyscallError::ENOMEM)?;
    let old = {
        let mut slot = ACCT_TARGET.lock();
        let prev = slot.replace(arc_fd);
        ACCT_ACTIVE.store(true, Ordering::Release);
        prev
    };
    drop(old);
    Ok(())
}

/// Disable BSD process accounting and release any active accounting file.
pub fn disable_acct() {
    ACCT_ACTIVE.store(false, Ordering::Release);
    let old = ACCT_TARGET.lock().take();
    drop(old);
}

/// Snapshot metadata needed to emit a 64-byte `acct_v3` record on process exit.
pub struct AcctExitInfo {
    pub pid: ProcessId,
    pub ppid: ProcessId,
    pub uid: u32,
    pub gid: u32,
    pub exit_code: i32,
    pub flags: u8,
    pub start_time_ns: u64,
    pub user_time_ns: u64,
    pub sys_time_ns: u64,
    pub comm: [u8; 16],
}

/// Append an `acct_v3` record to the active accounting file when accounting is
/// enabled. Runs strictly outside process/table spinlocks.
pub fn record_process_exit(info: &AcctExitInfo) {
    if !is_active() {
        return;
    }
    let Some(cbs) = VFS_ACCT_CALLBACKS.get() else {
        return;
    };
    let target = {
        let slot = ACCT_TARGET.lock();
        slot.as_ref().cloned()
    };
    let Some(target) = target else {
        return;
    };

    let now_ns = crate::time::realtime_ns();
    let elapsed_ns = now_ns.saturating_sub(info.start_time_ns);
    let btime_sec = (info.start_time_ns / 1_000_000_000) as u32;
    let etime_ticks = ((elapsed_ns / 10_000_000) as u64) as f32; // AHZ = 100 Hz
    let utime_ticks = info.user_time_ns / 10_000_000;
    let stime_ticks = info.sys_time_ns / 10_000_000;

    let record = AcctV3 {
        ac_flag: info.flags,
        ac_version: ACCT_VERSION_V3,
        ac_tty: 0,
        ac_exitcode: info.exit_code as u32,
        ac_uid: info.uid,
        ac_gid: info.gid,
        ac_pid: info.pid as u32,
        ac_ppid: info.ppid as u32,
        ac_btime: btime_sec,
        ac_etime: etime_ticks,
        ac_utime: encode_comp_t(utime_ticks),
        ac_stime: encode_comp_t(stime_ticks),
        ac_mem: 0,
        ac_io: 0,
        ac_rw: 0,
        ac_minflt: 0,
        ac_majflt: 0,
        ac_swaps: 0,
        ac_comm: info.comm,
    };
    let raw = record.to_bytes();
    let _write_guard = AcctWriteGuard::acquire();
    let _ = (cbs.append)(&target, &raw);
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    pub(super) type InstantAlias = std::time::Instant;

    #[test]
    fn comp_t_and_acct_v3_layout() {
        assert_eq!(core::mem::size_of::<AcctV3>(), 64);
        assert_eq!(encode_comp_t(0), 0);
        assert_eq!(encode_comp_t(8191), 8191);
        // 8192 = 1024 * 8^1 -> exp=1, mant=1024 -> (1 << 13) | 1024 = 9216
        assert_eq!(encode_comp_t(8192), (1 << 13) | 1024);
        assert_eq!(encode_comp_t(u64::MAX), 0xffff);

        let mut comm = [0u8; 16];
        comm[..4].copy_from_slice(b"init");
        let rec = AcctV3 {
            ac_flag: ASU,
            ac_version: ACCT_VERSION_V3,
            ac_tty: 0,
            ac_exitcode: 0x0100,
            ac_uid: 0,
            ac_gid: 0,
            ac_pid: 42,
            ac_ppid: 1,
            ac_btime: 1_700_000_000,
            ac_etime: 12.0,
            ac_utime: encode_comp_t(5),
            ac_stime: encode_comp_t(3),
            ac_mem: 0,
            ac_io: 0,
            ac_rw: 0,
            ac_minflt: 0,
            ac_majflt: 0,
            ac_swaps: 0,
            ac_comm: comm,
        };
        let bytes = rec.to_bytes();
        assert_eq!(bytes[0], ASU);
        assert_eq!(bytes[1], 3);
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 42);
        assert_eq!(&bytes[48..52], b"init");
    }

    #[test]
    fn acct_write_guard_serializes_concurrent_blocking_appends_without_spinlock() {
        extern crate std;
        use core::sync::atomic::AtomicUsize;

        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let worker2_completed = Arc::new(AtomicBool::new(false));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);

        let contention_before = ACCT_WRITE_CONTENTION_EVENTS.load(Ordering::Acquire);

        let a1 = Arc::clone(&active);
        let m1 = Arc::clone(&max_active);
        let e1 = Arc::clone(&entered);
        let r1 = Arc::clone(&release);
        let t1 = std::thread::spawn(move || {
            let Some(_g) = AcctWriteGuard::try_acquire_until(deadline) else {
                return false;
            };
            // lint-fetch-add: allow
            let cur = a1.fetch_add(1, Ordering::AcqRel) + 1;
            m1.fetch_max(cur, Ordering::AcqRel);
            e1.store(true, Ordering::Release);
            while !r1.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            a1.fetch_sub(1, Ordering::AcqRel);
            r1.load(Ordering::Acquire)
        });

        while !entered.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let saw_entered = entered.load(Ordering::Acquire);

        let a2 = Arc::clone(&active);
        let m2 = Arc::clone(&max_active);
        let w2 = Arc::clone(&worker2_completed);
        let t2 = std::thread::spawn(move || {
            let Some(_g) = AcctWriteGuard::try_acquire_until(deadline) else {
                return false;
            };
            // lint-fetch-add: allow
            let cur = a2.fetch_add(1, Ordering::AcqRel) + 1;
            m2.fetch_max(cur, Ordering::AcqRel);
            a2.fetch_sub(1, Ordering::AcqRel);
            w2.store(true, Ordering::Release);
            true
        });

        while ACCT_WRITE_CONTENTION_EVENTS.load(Ordering::Acquire) == contention_before
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        let saw_contention =
            ACCT_WRITE_CONTENTION_EVENTS.load(Ordering::Acquire) > contention_before;
        let max_while_held = max_active.load(Ordering::Acquire);
        let w2_early = worker2_completed.load(Ordering::Acquire);

        // Unconditionally release worker 1 and join both threads BEFORE any assertions
        // so an assertion failure can never strand a background worker.
        release.store(true, Ordering::Release);
        let t1_res = t1.join();
        let t2_res = t2.join();

        assert!(saw_entered, "worker 1 failed to enter AcctWriteGuard");
        assert!(
            saw_contention,
            "worker 2 must deterministically contend on AcctWriteGuard while worker 1 holds it"
        );
        assert_eq!(
            max_while_held, 1,
            "second writer must wait while first writer holds sleepable AcctWriteGuard"
        );
        assert!(
            !w2_early,
            "worker 2 must not finish before worker 1 releases AcctWriteGuard"
        );
        assert_eq!(t1_res.expect("join acct writer 1"), true);
        assert_eq!(t2_res.expect("join acct writer 2"), true);
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert_eq!(max_active.load(Ordering::Acquire), 1);
    }
}
