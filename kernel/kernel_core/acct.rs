//! BSD Process Accounting (`acct(163)` — Linux `struct acct_v3`, 64 bytes)
//!
//! Implements Linux `acct_v3` process accounting records written on thread-group
//! exit when enabled via `acct(const char *filename)`.
//!
//! # Performance & Lock Discipline
//! - `ACCT_ACTIVE` atomic fast-path guarantees zero lock acquisition and zero
//!   overhead on process exit when accounting is disabled.
//! - Process exit (`record_process_exit`) never performs VFS I/O and never
//!   sleeps while the caller is already in `Zombie` state: it enqueues the
//!   64-byte record into a fixed-size ring buffer (`ACCT_QUEUE`) and schedules
//!   a single asynchronous workqueue drainer (`acct_drain_work`).
//! - At most one drainer owns `drainer_active` at a time, serializing 64-byte
//!   appends without holding ANY spinlock across VFS I/O.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

use crate::process::{FileDescriptor, ProcessId};
use crate::syscall::SyscallError;

/// Maximum number of 64-byte `acct_v3` records buffered between process exit
/// and asynchronous workqueue writeback. Fixed capacity avoids allocation on
/// the exit path and bounds memory even under rapid exit storms.
pub const ACCT_RING_CAP: usize = 256;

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

struct AcctPendingEntry {
    target: Arc<FileDescriptor>,
    record: [u8; 64],
}

struct AcctQueue {
    entries: [Option<AcctPendingEntry>; ACCT_RING_CAP],
    head: usize,
    len: usize,
    /// True while one workqueue item or explicit flusher owns draining the
    /// ring. Guarantees at most one concurrent writer so 64-byte records never
    /// interleave, without holding any spinlock across VFS I/O.
    drainer_active: bool,
    /// Number of exit records dropped because the bounded ring was full.
    dropped: u64,
}

impl AcctQueue {
    const fn new() -> Self {
        Self {
            entries: [const { None }; ACCT_RING_CAP],
            head: 0,
            len: 0,
            drainer_active: false,
            dropped: 0,
        }
    }

    /// Push one entry into the bounded ring, returning `Err(target)` if full
    /// so the caller drops the `Arc<FileDescriptor>` outside `ACCT_QUEUE`.
    fn push(
        &mut self,
        target: Arc<FileDescriptor>,
        record: [u8; 64],
    ) -> Result<(), Arc<FileDescriptor>> {
        if self.len >= ACCT_RING_CAP {
            self.dropped = self.dropped.saturating_add(1);
            return Err(target);
        }
        let tail = (self.head + self.len) % ACCT_RING_CAP;
        self.entries[tail] = Some(AcctPendingEntry { target, record });
        self.len += 1;
        Ok(())
    }

    fn pop(&mut self) -> Option<AcctPendingEntry> {
        if self.len == 0 {
            return None;
        }
        let entry = self.entries[self.head].take();
        self.head = (self.head + 1) % ACCT_RING_CAP;
        self.len -= 1;
        entry
    }
}

static VFS_ACCT_CALLBACKS: spin::Once<VfsAcctCallbacks> = spin::Once::new();
static ACCT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACCT_TARGET: Mutex<Option<Arc<FileDescriptor>>> = Mutex::new(None);
static ACCT_QUEUE: Mutex<AcctQueue> = Mutex::new(AcctQueue::new());

/// Register VFS callbacks for BSD process accounting during VFS initialization.
pub fn register_vfs_acct_callbacks(callbacks: VfsAcctCallbacks) {
    VFS_ACCT_CALLBACKS.call_once(|| callbacks);
}

#[inline]
pub fn is_active() -> bool {
    ACCT_ACTIVE.load(Ordering::Acquire)
}

/// Number of accounting records dropped due to ring saturation.
#[inline]
pub fn dropped_records() -> u64 {
    ACCT_QUEUE.lock().dropped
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

/// Disable BSD process accounting, flush queued records from process context,
/// and release any active accounting file.
pub fn disable_acct() {
    ACCT_ACTIVE.store(false, Ordering::Release);
    let old = ACCT_TARGET.lock().take();
    drop(old);
    flush_pending();
}

/// Drain all queued accounting records while the caller already holds logical
/// ownership of `drainer_active == true`. No accounting spinlock is held while
/// invoking `append_fn`.
fn drain_ring_as_owner_with<F>(mut append_fn: F)
where
    F: FnMut(&FileDescriptor, &[u8]),
{
    loop {
        let entry = {
            let mut q = ACCT_QUEUE.lock();
            match q.pop() {
                Some(entry) => entry,
                None => {
                    q.drainer_active = false;
                    return;
                }
            }
        };
        // Strictly outside ACCT_QUEUE and ACCT_TARGET.
        append_fn(&entry.target, &entry.record);
        drop(entry);
    }
}

/// Workqueue callback that drains queued `acct_v3` records from a sleepable
/// kernel worker thread.
fn acct_drain_work(_arg: usize) {
    drain_ring_as_owner_with(|target, raw| {
        if let Some(cbs) = VFS_ACCT_CALLBACKS.get() {
            let _ = (cbs.append)(target, raw);
        }
    });
}

/// Enqueue one record and return whether the caller claimed `drainer_active`
/// and must schedule `acct_drain_work`.
fn enqueue_record(target: Arc<FileDescriptor>, raw: [u8; 64]) -> bool {
    let (overflow_target, need_schedule) = {
        let mut q = ACCT_QUEUE.lock();
        let overflow_target = q.push(target, raw).err();
        let need_schedule = if !q.drainer_active && q.len > 0 {
            q.drainer_active = true;
            true
        } else {
            false
        };
        (overflow_target, need_schedule)
    };
    // Drop any rejected target Arc strictly outside ACCT_QUEUE.
    drop(overflow_target);
    need_schedule
}

/// Flush any queued accounting records synchronously from normal sleepable
/// process context (never called from the Zombie exit path).
pub fn flush_pending() {
    loop {
        let claimed = {
            let mut q = ACCT_QUEUE.lock();
            if q.len == 0 && !q.drainer_active {
                return;
            }
            if !q.drainer_active {
                q.drainer_active = true;
                true
            } else {
                false
            }
        };
        if claimed {
            acct_drain_work(0);
            return;
        }
        if crate::process::current_pid()
            .and_then(crate::process::get_process)
            .is_some_and(|p| p.lock().pending_kill.load(Ordering::Acquire))
        {
            return;
        }
        crate::scheduler_hook::cond_resched();
    }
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

/// Queue an `acct_v3` record for asynchronous writeback when accounting is
/// enabled. Never performs VFS I/O, never allocates, and never sleeps on the
/// Zombie exit path.
pub fn record_process_exit(info: &AcctExitInfo) {
    if !is_active() {
        return;
    }
    if VFS_ACCT_CALLBACKS.get().is_none() {
        return;
    }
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
    if enqueue_record(target, raw) {
        let scheduled = crate::workqueue::system_unbound_wq()
            .or_else(crate::workqueue::system_wq)
            .is_some_and(|wq| wq.queue_work(acct_drain_work, 0).is_ok());
        if !scheduled {
            // Release drainer ownership so a later exit or `flush_pending()`
            // can retry without ever running VFS I/O inline on Zombie exit.
            ACCT_QUEUE.lock().drainer_active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::any::Any;

    static ACCT_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct DummyAcctFile;

    impl crate::process::FileOps for DummyAcctFile {
        fn clone_box(&self) -> Result<FileDescriptor, ()> {
            FileDescriptor::try_new(DummyAcctFile, mm::HeapClass::Vfs)
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn type_name(&self) -> &'static str {
            "DummyAcctFile"
        }
    }

    fn make_dummy_target() -> Arc<FileDescriptor> {
        let fd = FileDescriptor::try_new(DummyAcctFile, mm::HeapClass::Vfs).expect("dummy fd");
        Arc::new(fd)
    }

    fn reset_test_queue() {
        let mut q = ACCT_QUEUE.lock();
        while q.pop().is_some() {}
        q.head = 0;
        q.len = 0;
        q.drainer_active = false;
        q.dropped = 0;
    }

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
    fn acct_queue_drains_without_holding_locks_and_allows_concurrent_enqueue() {
        let _guard = ACCT_TEST_LOCK.lock();
        reset_test_queue();

        let target = make_dummy_target();
        let mut r1 = [0u8; 64];
        r1[16..20].copy_from_slice(&101u32.to_le_bytes());
        let mut r2 = [0u8; 64];
        r2[16..20].copy_from_slice(&202u32.to_le_bytes());

        // First enqueue claims the single drainer slot.
        assert!(enqueue_record(Arc::clone(&target), r1));

        let mut seen_pids = Vec::new();
        let target_for_cb = Arc::clone(&target);
        drain_ring_as_owner_with(|_fd, raw| {
            // Regression check: NO accounting lock may be held during VFS append.
            assert!(!ACCT_TARGET.is_locked());
            assert!(!ACCT_QUEUE.is_locked());

            let pid = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            seen_pids.push(pid);

            // Simulate another process exiting concurrently while the first
            // append is in flight: must enqueue without spinning or scheduling
            // a duplicate drainer.
            if pid == 101 {
                assert!(!enqueue_record(Arc::clone(&target_for_cb), r2));
            }
        });

        assert_eq!(seen_pids, [101, 202]);
        let q = ACCT_QUEUE.lock();
        assert_eq!(q.len, 0);
        assert!(!q.drainer_active);
        assert_eq!(q.dropped, 0);
    }

    #[test]
    fn acct_queue_enforces_fixed_ring_bound_and_counts_drops() {
        let _guard = ACCT_TEST_LOCK.lock();
        reset_test_queue();

        let target = make_dummy_target();
        let overflow = 5usize;
        for i in 0..(ACCT_RING_CAP + overflow) {
            let mut rec = [0u8; 64];
            rec[16..20].copy_from_slice(&(i as u32).to_le_bytes());
            let claimed = enqueue_record(Arc::clone(&target), rec);
            assert_eq!(claimed, i == 0);
        }

        assert_eq!(dropped_records(), overflow as u64);
        let mut drained = Vec::new();
        drain_ring_as_owner_with(|_fd, raw| {
            assert!(!ACCT_QUEUE.is_locked());
            drained.push(u32::from_le_bytes(raw[16..20].try_into().unwrap()));
        });

        assert_eq!(drained.len(), ACCT_RING_CAP);
        assert_eq!(drained[0], 0);
        assert_eq!(drained[ACCT_RING_CAP - 1], (ACCT_RING_CAP - 1) as u32);
        assert!(!ACCT_QUEUE.lock().drainer_active);
    }
}
