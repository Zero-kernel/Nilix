//! BSD Process Accounting (`acct(163)` — Linux `struct acct_v3`, 64 bytes)
//!
//! Implements Linux `acct_v3` process accounting records written on thread-group
//! exit when enabled via `acct(const char *filename)`.
//!
//! # Performance & Lock Discipline
//! - `ACCT_ACTIVE` atomic fast-path guarantees zero lock acquisition and zero
//!   overhead on process exit when accounting is disabled.
//! - `record_process_exit()` is strictly non-blocking, zero-allocation, and
//!   destructor-free: queued records are pure `Copy` POD (`gen`, `stream_key`,
//!   64-byte payload) with NO `Arc<FileDescriptor>` ownership transferred to
//!   zombie teardown, so neither queue backpressure nor scheduling failure can
//!   ever drop a `FileDescriptor` under a spinlock or on a dying task stack.
//! - `drain_acct_queue_work()` serializes appends solely via `AcctQueue::drain_scheduled`
//!   (no spinlock is ever held across blocking VFS I/O), and poisons stream
//!   identity `(dev, ino)` persistently on partial-record write corruption so
//!   64-byte record alignment is never broken even across target reopens.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// Maximum short-write retry attempts for a single 64-byte `acct_v3` record.
const MAX_ACCT_SHORT_WRITE_RETRIES: usize = 8;

/// Maximum distinct underlying stream identities `(dev, ino)` tracked as poisoned
/// after a partial 64-byte record write.
const ACCT_POISON_CAP: usize = 16;

/// Maximum retained target descriptors (1 active + up to 3 recently superseded
/// targets awaiting queued record drain before destruction in sleepable context).
const ACCT_TARGET_SLOT_CAP: usize = 4;

/// Stable underlying file stream identity `(dev, ino)` used to persist
/// partial-write corruption poisoning across reopens and generation changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcctStreamKey(pub u64, pub u64);

/// VFS callbacks registered by `vfs` for opening and appending to the
/// process accounting backing file without touching process FD tables.
#[derive(Clone, Copy)]
pub struct VfsAcctCallbacks {
    /// Open `path` as a writable regular file (must already exist, matching
    /// Linux `acct(2)` semantics: returns `ENOENT` if missing, `EACCES`/`EISDIR`
    /// if not a writable regular file) and return its authoritative stable
    /// `(dev, ino)` stream identity.
    pub open_existing_regular: fn(&str) -> Result<(FileDescriptor, AcctStreamKey), SyscallError>,
    /// Append `data` to the end of the accounting file.
    pub append: fn(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
}

static VFS_ACCT_CALLBACKS: spin::Once<VfsAcctCallbacks> = spin::Once::new();
static ACCT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACCT_GEN: AtomicU64 = AtomicU64::new(0);

struct AcctTargetEntry {
    gen: u64,
    stream_key: AcctStreamKey,
    fd: FileDescriptor,
}

struct AcctTargetRegistry {
    active_gen: u64,
    active_stream: Option<AcctStreamKey>,
    /// Strong target references owned strictly by sleepable syscall/worker
    /// contexts (never cloned or dropped by zombie teardown).
    slots: [Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP],
}

impl AcctTargetRegistry {
    const fn new() -> Self {
        Self {
            active_gen: 0,
            active_stream: None,
            slots: [const { None }; ACCT_TARGET_SLOT_CAP],
        }
    }

    fn find_by_gen(&self, gen: u64) -> Option<Arc<AcctTargetEntry>> {
        self.slots
            .iter()
            .flatten()
            .find(|entry| entry.gen == gen)
            .cloned()
    }

    fn has_inactive_slots(&self) -> bool {
        self.slots
            .iter()
            .flatten()
            .any(|entry| entry.gen != self.active_gen)
    }

    fn install_active(
        &mut self,
        entry: Arc<AcctTargetEntry>,
        has_queued_for_gen: impl Fn(u64) -> bool,
    ) -> Result<[Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP], Arc<AcctTargetEntry>> {
        // Atomically check capacity before mutating: every existing slot becomes
        // inactive once `entry` replaces `active_gen`, so any slot with no queued
        // records is reclaimable. If ALL slots genuinely have queued records, fail
        // with backpressure rather than evicting a still-referenced target.
        let has_slot = self
            .slots
            .iter()
            .any(|s| s.as_ref().is_none_or(|e| !has_queued_for_gen(e.gen)));
        if !has_slot {
            return Err(entry);
        }
        let mut evicted: [Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP] =
            [const { None }; ACCT_TARGET_SLOT_CAP];
        let mut ev_len = 0usize;
        for slot in &mut self.slots {
            if let Some(existing) = slot {
                if !has_queued_for_gen(existing.gen) {
                    evicted[ev_len] = slot.take();
                    ev_len += 1;
                }
            }
        }
        self.active_gen = entry.gen;
        self.active_stream = Some(entry.stream_key);
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some(entry);
                return Ok(evicted);
            }
        }
        unreachable!("checked at least one free or reclaimable slot above")
    }

    fn deactivate_all(
        &mut self,
        has_queued_for_gen: impl Fn(u64) -> bool,
    ) -> [Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP] {
        self.active_gen = 0;
        self.active_stream = None;
        self.prune_inactive(has_queued_for_gen)
    }

    fn deactivate_stream(
        &mut self,
        stream_key: AcctStreamKey,
        has_queued_for_gen: impl Fn(u64) -> bool,
    ) -> [Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP] {
        if self.active_stream == Some(stream_key) {
            self.active_gen = 0;
            self.active_stream = None;
        }
        self.prune_inactive(has_queued_for_gen)
    }

    fn prune_inactive(
        &mut self,
        has_queued_for_gen: impl Fn(u64) -> bool,
    ) -> [Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP] {
        let mut evicted: [Option<Arc<AcctTargetEntry>>; ACCT_TARGET_SLOT_CAP] =
            [const { None }; ACCT_TARGET_SLOT_CAP];
        let mut ev_len = 0usize;
        for slot in &mut self.slots {
            if let Some(existing) = slot {
                if existing.gen != self.active_gen && !has_queued_for_gen(existing.gen) {
                    evicted[ev_len] = slot.take();
                    ev_len += 1;
                }
            }
        }
        evicted
    }
}

static ACCT_TARGETS: Mutex<AcctTargetRegistry> = Mutex::new(AcctTargetRegistry::new());

/// Set when non-blocking scheduling fails after discarding queued POD records
/// while retired targets remain in [`ACCT_TARGETS`]; cleared once a sleepable
/// context (fallback unbound workqueue worker, `system_wq` worker idle check,
/// or subsequent `enable_acct`/`disable_acct`) prunes them.
static ACCT_RETIRED_PRUNE_PENDING: AtomicBool = AtomicBool::new(false);

/// Bounded preallocated queue of pending accounting records so `record_process_exit()`
/// never performs blocking VFS/device I/O, allocates heap memory, or drops
/// `FileDescriptor`s from non-schedulable zombie teardown context.
const ACCT_QUEUE_CAP: usize = 64;

#[derive(Clone, Copy)]
struct AcctPendingRecord {
    gen: u64,
    stream_key: AcctStreamKey,
    raw: [u8; 64],
}

struct AcctQueue {
    slots: [Option<AcctPendingRecord>; ACCT_QUEUE_CAP],
    head: usize,
    len: usize,
    /// Single-drainer ownership flag protected by `ACCT_QUEUE` lock.
    /// Guarantees at most one `drain_acct_queue_work` runs at any time without
    /// holding any spinlock across blocking VFS appends.
    drain_scheduled: bool,
    /// Persistent set of poisoned stream identities `(dev, ino)` that suffered
    /// a partial 64-byte write; records for any poisoned stream are rejected
    /// across all generations and reopen attempts. If capacity is exhausted,
    /// `poison_overflowed` latches fail-closed so no previously poisoned stream
    /// is ever silently forgotten.
    poisoned_streams: [Option<AcctStreamKey>; ACCT_POISON_CAP],
    poison_overflowed: bool,
    dropped: u64,
    write_errors: u64,
}

impl AcctQueue {
    const fn new() -> Self {
        Self {
            slots: [const { None }; ACCT_QUEUE_CAP],
            head: 0,
            len: 0,
            drain_scheduled: false,
            poisoned_streams: [const { None }; ACCT_POISON_CAP],
            poison_overflowed: false,
            dropped: 0,
            write_errors: 0,
        }
    }

    fn is_stream_poisoned(&self, key: AcctStreamKey) -> bool {
        self.poison_overflowed || self.poisoned_streams.contains(&Some(key))
    }

    fn poison_stream(&mut self, key: AcctStreamKey) {
        if self.poisoned_streams.contains(&Some(key)) {
            return;
        }
        for slot in &mut self.poisoned_streams {
            if slot.is_none() {
                *slot = Some(key);
                return;
            }
        }
        // Fail closed rather than silently evicting a previously poisoned stream.
        self.poison_overflowed = true;
    }

    fn has_queued_for_gen(&self, gen: u64) -> bool {
        for i in 0..self.len {
            let idx = (self.head + i) % ACCT_QUEUE_CAP;
            if self.slots[idx].is_some_and(|r| r.gen == gen) {
                return true;
            }
        }
        false
    }

    fn push(&mut self, rec: AcctPendingRecord) -> Result<(), AcctPendingRecord> {
        if self.len == ACCT_QUEUE_CAP {
            self.dropped = self.dropped.saturating_add(1);
            return Err(rec);
        }
        let tail = (self.head + self.len) % ACCT_QUEUE_CAP;
        self.slots[tail] = Some(rec);
        self.len += 1;
        Ok(())
    }

    fn pop(&mut self) -> Option<AcctPendingRecord> {
        if self.len == 0 {
            return None;
        }
        let item = self.slots[self.head].take();
        self.head = (self.head + 1) % ACCT_QUEUE_CAP;
        self.len -= 1;
        item
    }
}

static ACCT_QUEUE: Mutex<AcctQueue> = Mutex::new(AcctQueue::new());

/// Observable accounting drop and write-error counters `(dropped, write_errors)`.
#[inline]
pub fn acct_error_counters() -> (u64, u64) {
    let q = ACCT_QUEUE.lock();
    (q.dropped, q.write_errors)
}

fn validate_stream_key(key: AcctStreamKey) -> Result<AcctStreamKey, SyscallError> {
    if key.1 == 0 {
        return Err(SyscallError::EIO);
    }
    Ok(key)
}

fn disable_corrupted_stream(bad_stream: AcctStreamKey) {
    let evicted = {
        let mut reg = ACCT_TARGETS.lock();
        let q = ACCT_QUEUE.lock();
        if reg.active_stream == Some(bad_stream) {
            ACCT_ACTIVE.store(false, Ordering::Release);
        }
        reg.deactivate_stream(bad_stream, |g| q.has_queued_for_gen(g))
    };
    drop(evicted);
}

/// Reclaim all currently-reclaimable inactive accounting targets (those with
/// zero queued records) and unconditionally consume `ACCT_RETIRED_PRUNE_PENDING`
/// under `ACCT_TARGETS -> ACCT_QUEUE`. Any inactive target still protected by
/// queued records will be pruned by normal drain completion, preventing idle
/// workqueue workers from busy-spinning while a drain is in flight.
fn prune_retired_targets_outside_locks() -> bool {
    let evicted = {
        let mut reg = ACCT_TARGETS.lock();
        let q = ACCT_QUEUE.lock();
        let ev = reg.prune_inactive(|g| q.has_queued_for_gen(g));
        ACCT_RETIRED_PRUNE_PENDING.store(false, Ordering::SeqCst);
        ev
    };
    let reclaimed = evicted.iter().any(Option::is_some);
    drop(evicted);
    reclaimed
}

fn prune_retired_targets_work(_arg: usize) {
    let _ = prune_retired_targets_outside_locks();
}

/// Fast-path pre-park predicate checked by sleepable workqueue workers.
#[inline]
pub(crate) fn has_retired_prune_pending() -> bool {
    ACCT_RETIRED_PRUNE_PENDING.load(Ordering::SeqCst)
}

/// Fast-path sleepable cleanup hook invoked by workqueue workers on idle or
/// after work items so retired accounting descriptors left behind by a dual
/// scheduling failure are promptly released without dropping FDs in teardown.
/// Returns `true` only if at least one retired descriptor was actually reclaimed.
#[inline]
pub(crate) fn prune_retired_targets_if_pending() -> bool {
    if ACCT_RETIRED_PRUNE_PENDING.load(Ordering::SeqCst) {
        return prune_retired_targets_outside_locks();
    }
    false
}

fn write_acct_record_complete(
    append: fn(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>,
    rec: AcctPendingRecord,
    target: Arc<AcctTargetEntry>,
) -> bool {
    // Double-check alignment on the underlying file before appending if stat is available.
    if let Ok(st) = target.fd.stat() {
        if st.size >= 0 && !(st.size as u64).is_multiple_of(64) {
            {
                let mut q = ACCT_QUEUE.lock();
                q.write_errors = q.write_errors.saturating_add(1);
                q.poison_stream(rec.stream_key);
            }
            drop(target);
            disable_corrupted_stream(rec.stream_key);
            return false;
        }
    }

    let mut written = 0usize;
    let mut attempts = 0usize;
    while written < rec.raw.len() && attempts < MAX_ACCT_SHORT_WRITE_RETRIES {
        attempts += 1;
        match append(&target.fd, &rec.raw[written..]) {
            Ok(0) => break,
            Ok(n) => {
                written = written.saturating_add(n).min(rec.raw.len());
            }
            Err(_) => break,
        }
    }
    drop(target);

    if written == rec.raw.len() {
        return true;
    }

    // Record failed to write completely. If a partial prefix (0 < written < 64)
    // landed on disk, the 64-byte stream alignment is broken — poison this
    // underlying stream identity persistently across generations/reopens and
    // disable accounting if it matches the active target.
    {
        let mut q = ACCT_QUEUE.lock();
        q.write_errors = q.write_errors.saturating_add(1);
        if written > 0 {
            q.poison_stream(rec.stream_key);
        }
    }
    if written > 0 {
        disable_corrupted_stream(rec.stream_key);
    }
    false
}

fn drain_acct_queue_with(append: fn(&FileDescriptor, &[u8]) -> Result<usize, SyscallError>) {
    loop {
        // Canonical lock order `ACCT_TARGETS -> ACCT_QUEUE`: pop the next record
        // and pin its `Arc<AcctTargetEntry>` atomically so concurrent disable/replace
        // cannot evict the target between pop and lookup.
        let next = {
            let reg = ACCT_TARGETS.lock();
            let mut q = ACCT_QUEUE.lock();
            let mut found = None;
            while let Some(rec) = q.pop() {
                if q.is_stream_poisoned(rec.stream_key) {
                    q.write_errors = q.write_errors.saturating_add(1);
                    continue;
                }
                let Some(target) = reg.find_by_gen(rec.gen) else {
                    q.write_errors = q.write_errors.saturating_add(1);
                    continue;
                };
                found = Some((rec, target));
                break;
            }
            if found.is_none() {
                q.drain_scheduled = false;
            }
            found
        };
        let Some((rec, target)) = next else {
            break;
        };
        // No spinlock is held across blocking VFS append or FD drop; single-drainer
        // serialization is enforced by `AcctQueue::drain_scheduled`.
        let _ = write_acct_record_complete(append, rec, target);
    }
    // Reclaim any superseded/disabled targets cleanly in sleepable worker context.
    prune_retired_targets_outside_locks();
}

fn drain_acct_queue_work(_arg: usize) {
    let Some(cbs) = VFS_ACCT_CALLBACKS.get() else {
        {
            let mut q = ACCT_QUEUE.lock();
            q.drain_scheduled = false;
            while q.pop().is_some() {
                q.dropped = q.dropped.saturating_add(1);
            }
        }
        prune_retired_targets_outside_locks();
        return;
    };
    drain_acct_queue_with(cbs.append);
}

fn submit_acct_record_with<FSchedule, FPrune>(
    raw: [u8; 64],
    schedule: FSchedule,
    schedule_prune: FPrune,
) -> bool
where
    FSchedule: FnOnce() -> Result<(), ()>,
    FPrune: FnOnce(),
{
    // Canonical lock order `ACCT_TARGETS -> ACCT_QUEUE`: snapshot active
    // `(gen, stream_key)` and enqueue atomically so concurrent `disable_acct()`
    // cannot observe `!has_queued_for_gen(gen)` and drop the target in between.
    let (enqueued, should_schedule) = {
        let reg = ACCT_TARGETS.lock();
        let Some(stream_key) = reg.active_stream else {
            return false;
        };
        let gen = reg.active_gen;
        let mut q = ACCT_QUEUE.lock();
        if q.is_stream_poisoned(stream_key) {
            q.write_errors = q.write_errors.saturating_add(1);
            return false;
        }
        match q.push(AcctPendingRecord {
            gen,
            stream_key,
            raw,
        }) {
            Ok(()) => {
                if !q.drain_scheduled {
                    q.drain_scheduled = true;
                    (true, true)
                } else {
                    (true, false)
                }
            }
            Err(_) => (false, false),
        }
    };
    if !enqueued {
        return false;
    }
    if should_schedule && schedule().is_err() {
        // Scheduling failed (e.g. workqueue full or workers not started):
        // atomically clear `drain_scheduled` and discard all queued POD records.
        // Because records carry no `Arc<FileDescriptor>`, zero destructors run
        // on the teardown thread or under any spinlock. If retired targets now
        // have zero queued records, arrange sleepable cleanup via the independent
        // unbound workqueue and/or worker idle hook.
        let needs_prune = {
            let reg = ACCT_TARGETS.lock();
            let mut q = ACCT_QUEUE.lock();
            q.drain_scheduled = false;
            while q.pop().is_some() {
                q.dropped = q.dropped.saturating_add(1);
            }
            reg.has_inactive_slots()
        };
        if needs_prune {
            ACCT_RETIRED_PRUNE_PENDING.store(true, Ordering::SeqCst);
            schedule_prune();
        }
        return false;
    }
    true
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
    // Prepare the system workqueue in normal sleepable syscall context so
    // zombie teardown can later enqueue strictly non-blocking without worker
    // startup or heap allocation.
    crate::workqueue::prepare_system_wq_nonblocking().map_err(|_| SyscallError::EAGAIN)?;
    let (fd, raw_stream_key) = (cbs.open_existing_regular)(path)?;
    let stream_key = validate_stream_key(raw_stream_key)?;
    if let Ok(st) = fd.stat() {
        if st.size >= 0 && !(st.size as u64).is_multiple_of(64) {
            return Err(SyscallError::EINVAL);
        }
    }
    let gen = ACCT_GEN
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map(|prev| prev + 1)
        .unwrap_or(1);
    if ACCT_QUEUE.lock().is_stream_poisoned(stream_key) {
        return Err(SyscallError::EIO);
    }
    let entry = Arc::try_new(AcctTargetEntry {
        gen,
        stream_key,
        fd,
    })
    .map_err(|_| SyscallError::ENOMEM)?;
    let install_res = {
        let mut reg = ACCT_TARGETS.lock();
        let q = ACCT_QUEUE.lock();
        if q.is_stream_poisoned(stream_key) {
            Err((SyscallError::EIO, Some(entry)))
        } else {
            match reg.install_active(entry, |g| q.has_queued_for_gen(g)) {
                Ok(ev) => {
                    ACCT_ACTIVE.store(true, Ordering::Release);
                    if !reg.has_inactive_slots() {
                        ACCT_RETIRED_PRUNE_PENDING.store(false, Ordering::Release);
                    }
                    Ok(ev)
                }
                Err(returned_entry) => Err((SyscallError::EBUSY, Some(returned_entry))),
            }
        }
    };
    match install_res {
        Ok(evicted) => {
            drop(evicted);
            Ok(())
        }
        Err((err, returned_entry)) => {
            drop(returned_entry);
            Err(err)
        }
    }
}

/// Disable BSD process accounting and release any active accounting file whose
/// queued records have already drained (any still-queued target is released by
/// the sleepable workqueue worker once its records drain).
pub fn disable_acct() {
    let evicted = {
        let mut reg = ACCT_TARGETS.lock();
        let q = ACCT_QUEUE.lock();
        ACCT_ACTIVE.store(false, Ordering::Release);
        let ev = reg.deactivate_all(|g| q.has_queued_for_gen(g));
        if !reg.has_inactive_slots() {
            ACCT_RETIRED_PRUNE_PENDING.store(false, Ordering::Release);
        }
        ev
    };
    drop(evicted);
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

/// Enqueue an `acct_v3` record for asynchronous writeback on process exit.
///
/// Strictly non-blocking, zero-allocation, and destructor-free: never executes
/// synchronous VFS I/O, starts workqueue workers, calls `force_reschedule()`,
/// or clones/drops `Arc<FileDescriptor>` from teardown context.
pub fn record_process_exit(info: &AcctExitInfo) {
    if !is_active() {
        return;
    }
    if VFS_ACCT_CALLBACKS.get().is_none() {
        return;
    }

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
    let _ = submit_acct_record_with(
        raw,
        || {
            crate::workqueue::try_schedule_work_nonblocking(drain_acct_queue_work, 0)
                .map(|_| ())
                .map_err(|_| ())
        },
        || {
            if crate::workqueue::try_schedule_unbound_work_nonblocking(
                prune_retired_targets_work,
                0,
            )
            .is_err()
            {
                crate::workqueue::wake_system_workers_nonblocking();
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicUsize;

    static ACCT_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct CountingAcctFile {
        ino: u64,
        drops: Arc<AtomicUsize>,
    }
    impl crate::process::FileOps for CountingAcctFile {
        fn clone_box(&self) -> Result<FileDescriptor, ()> {
            FileDescriptor::try_new(
                CountingAcctFile {
                    ino: self.ino,
                    drops: Arc::clone(&self.drops),
                },
                mm::HeapClass::CoreProcess,
            )
            .map_err(|_| ())
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
        fn type_name(&self) -> &'static str {
            "CountingAcctFile"
        }
        fn stat(&self) -> Result<crate::syscall::VfsStat, SyscallError> {
            Ok(crate::syscall::VfsStat {
                dev: 7,
                ino: self.ino,
                nlink: 1,
                mode: 0o100644,
                uid: 0,
                gid: 0,
                pad0: 0,
                rdev: 0,
                size: 0,
                blksize: 4096,
                blocks: 0,
                atime_sec: 0,
                atime_nsec: 0,
                mtime_sec: 0,
                mtime_nsec: 0,
                ctime_sec: 0,
                ctime_nsec: 0,
                unused0: 0,
                unused1: 0,
                unused2: 0,
            })
        }
    }
    impl Drop for CountingAcctFile {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (test counter)
        }
    }

    fn reset_acct_test_state() {
        ACCT_ACTIVE.store(false, Ordering::Release);
        ACCT_RETIRED_PRUNE_PENDING.store(false, Ordering::Release);
        {
            let mut q = ACCT_QUEUE.lock();
            while q.pop().is_some() {}
            q.drain_scheduled = false;
            q.poisoned_streams = [const { None }; ACCT_POISON_CAP];
            q.poison_overflowed = false;
        }
        let evicted = {
            let mut reg = ACCT_TARGETS.lock();
            reg.active_gen = 0;
            reg.active_stream = None;
            core::mem::replace(&mut reg.slots, [const { None }; ACCT_TARGET_SLOT_CAP])
        };
        drop(evicted);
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
    fn acct_nonblocking_workqueue_zombie_submission_and_backpressure_cleanup() {
        let _serial = ACCT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        reset_acct_test_state();

        // 1. Simulate another CPU owning `starting_workers` on a workqueue with
        //    pre-reserved capacity (no live workers yet, after retirement):
        //    `queue_work_nonblocking()` MUST return immediately without sleeping
        //    on the startup gate or calling `force_reschedule()`.
        let cfg = crate::workqueue::WorkqueueConfig {
            name: "acct-test",
            flags: crate::workqueue::WorkqueueFlags::UNBOUND
                .union(crate::workqueue::WorkqueueFlags::MEM_RECLAIM),
            max_workers: 1,
            max_pending: 2,
            max_delayed: 1,
            pinned_cpu: None,
        };
        let wq = crate::workqueue::Workqueue::try_new(cfg).expect("create wq");
        wq.prepare_nonblocking(2).expect("prepare");
        wq.mark_ever_started_for_test();
        wq.set_starting_workers_for_test(true);

        fn noop_work(_arg: usize) {}

        // Must succeed immediately without touching `starting_workers` gate.
        assert!(wq.queue_work_nonblocking(noop_work, 0).is_ok());
        assert!(wq.queue_work_nonblocking(noop_work, 0).is_ok());
        // Queue full -> fails immediately with QueueFull without allocating or sleeping.
        assert_eq!(
            wq.queue_work_nonblocking(noop_work, 0),
            Err(crate::workqueue::WorkqueueError::QueueFull)
        );
        wq.set_starting_workers_for_test(false);

        // 2. Final submission encountering scheduling failure with no subsequent
        //    producer must atomically clear `drain_scheduled`, discard queued POD
        //    records without running any `FileDescriptor` drop on the submitter,
        //    and bump the dropped counter.
        let drops = Arc::try_new(AtomicUsize::new(0)).expect("drops");
        let fd = FileDescriptor::try_new(
            CountingAcctFile {
                ino: 101,
                drops: Arc::clone(&drops),
            },
            mm::HeapClass::CoreProcess,
        )
        .expect("dummy fd");
        let sk = AcctStreamKey(7, 101);
        let entry = Arc::try_new(AcctTargetEntry {
            gen: 1,
            stream_key: sk,
            fd,
        })
        .expect("entry");
        let _ = ACCT_TARGETS.lock().install_active(entry, |_| false);
        let (dropped_before, _) = acct_error_counters();

        let ok = submit_acct_record_with([0xAA; 64], || Err(()), || {});
        assert!(!ok);
        let (dropped_after, _) = acct_error_counters();
        assert_eq!(dropped_after, dropped_before + 1);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "failed submission on teardown must never drop FileDescriptor"
        );
        {
            let q = ACCT_QUEUE.lock();
            assert_eq!(q.len, 0);
            assert!(!q.drain_scheduled);
        }

        // 3. Queue full + concurrent target replacement + scheduling-failure retired pruning:
        for _ in 0..ACCT_QUEUE_CAP {
            assert!(submit_acct_record_with([0xBB; 64], || Ok(()), || {}));
        }
        // Disable accounting while queue is full: old target is retained until drained.
        disable_acct();
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        // After disable_acct(), atomic producer submission observes inactive target and does not enqueue.
        assert!(!submit_acct_record_with([0xCC; 64], || Ok(()), || {}));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        fn ok_append(_fd: &FileDescriptor, buf: &[u8]) -> Result<usize, SyscallError> {
            Ok(buf.len())
        }
        drain_acct_queue_with(ok_append);
        assert_eq!(
            drops.load(Ordering::SeqCst),
            1,
            "retired FileDescriptor must drop cleanly in sleepable drain context"
        );

        // 4. Four-slot backpressure: if all 4 slots hold targets with queued records,
        //    installing a 5th fails cleanly with Err (EBUSY) without evicting queued targets!
        let mut slot_drops = [
            Arc::try_new(AtomicUsize::new(0)).expect("d0"),
            Arc::try_new(AtomicUsize::new(0)).expect("d1"),
            Arc::try_new(AtomicUsize::new(0)).expect("d2"),
            Arc::try_new(AtomicUsize::new(0)).expect("d3"),
        ];
        for i in 0..ACCT_TARGET_SLOT_CAP {
            let g = 10 + i as u64;
            let fdi = FileDescriptor::try_new(
                CountingAcctFile {
                    ino: 300 + g,
                    drops: Arc::clone(&slot_drops[i]),
                },
                mm::HeapClass::CoreProcess,
            )
            .expect("fdi");
            let ski = AcctStreamKey(7, 300 + g);
            let ei = Arc::try_new(AcctTargetEntry {
                gen: g,
                stream_key: ski,
                fd: fdi,
            })
            .expect("ei");
            let ev = {
                let mut reg = ACCT_TARGETS.lock();
                let q = ACCT_QUEUE.lock();
                reg.install_active(ei, |gen| q.has_queued_for_gen(gen))
            }
            .ok()
            .expect("first 4 slots must install");
            drop(ev);
            assert!(submit_acct_record_with(
                [0xD0 + i as u8; 64],
                || Ok(()),
                || {}
            ));
        }
        // 5th target while all 4 have queued records MUST return Err (backpressure)!
        let d5 = Arc::try_new(AtomicUsize::new(0)).expect("d5");
        let fd5 = FileDescriptor::try_new(
            CountingAcctFile {
                ino: 399,
                drops: Arc::clone(&d5),
            },
            mm::HeapClass::CoreProcess,
        )
        .expect("fd5");
        let e5 = Arc::try_new(AcctTargetEntry {
            gen: 99,
            stream_key: AcctStreamKey(7, 399),
            fd: fd5,
        })
        .expect("e5");
        let fifth_res = {
            let mut reg = ACCT_TARGETS.lock();
            let q = ACCT_QUEUE.lock();
            reg.install_active(e5, |gen| q.has_queued_for_gen(gen))
        };
        assert!(fifth_res.is_err(), "5th target must fail with backpressure");
        drop(fifth_res);
        assert_eq!(d5.load(Ordering::SeqCst), 1);

        // 5. Dual scheduling failure (BOTH primary and unbound submissions fail) with
        //    retired inactive targets and NO further callbacks queued: publishing
        //    `ACCT_RETIRED_PRUNE_PENDING` + waking the workqueue worker advances its
        //    wait epoch and drives the worker's idle pre-park maintenance loop to free
        //    all 3 retired FDs without manually calling `prune_retired_targets_if_pending`!
        let _ = wq.run_pending_inline(8); // ensure wq is completely empty before subtest 5
        {
            let mut q = ACCT_QUEUE.lock();
            q.drain_scheduled = false;
        }
        let epoch_before = wq.wake_epoch_for_test();
        assert!(!submit_acct_record_with(
            [0xEE; 64],
            || Err(()),
            || wq.notify_waiters_for_test(),
        ));
        assert!(ACCT_RETIRED_PRUNE_PENDING.load(Ordering::SeqCst));
        assert!(
            wq.wake_epoch_for_test() != epoch_before,
            "dual scheduling failure must advance worker wait epoch so sleeping workers wake"
        );
        assert!(slot_drops.iter().all(|d| d.load(Ordering::SeqCst) == 0));
        // Worker enters idle cycle with 0 pending callbacks -> pre-park maintenance prunes!
        assert_eq!(wq.run_pending_inline(8), 0);
        assert!(wq.run_worker_idle_cycle_for_test());
        assert!(!ACCT_RETIRED_PRUNE_PENDING.load(Ordering::SeqCst));
        assert_eq!(slot_drops[0].load(Ordering::SeqCst), 1);
        assert_eq!(slot_drops[1].load(Ordering::SeqCst), 1);
        assert_eq!(slot_drops[2].load(Ordering::SeqCst), 1);
        assert_eq!(slot_drops[3].load(Ordering::SeqCst), 0);
        disable_acct();
        assert_eq!(slot_drops[3].load(Ordering::SeqCst), 1);

        // 6. Idle worker maintenance with an inactive slot that STILL has queued records
        //    MUST consume `ACCT_RETIRED_PRUNE_PENDING` cleanly (return false, zero busy-spin!)
        //    and leave the queued target intact until normal drain frees it!
        let d_queued = Arc::try_new(AtomicUsize::new(0)).expect("dq");
        let fd_queued = FileDescriptor::try_new(
            CountingAcctFile {
                ino: 401,
                drops: Arc::clone(&d_queued),
            },
            mm::HeapClass::CoreProcess,
        )
        .expect("fd_q");
        let eq = Arc::try_new(AcctTargetEntry {
            gen: 120,
            stream_key: AcctStreamKey(7, 401),
            fd: fd_queued,
        })
        .expect("eq");
        let _ = ACCT_TARGETS
            .lock()
            .install_active(eq, |_| false)
            .ok()
            .expect("install eq");
        assert!(submit_acct_record_with([0xEF; 64], || Ok(()), || {}));
        disable_acct();
        assert_eq!(d_queued.load(Ordering::SeqCst), 0);
        // Simulate a stale pending prune flag while gen 120 legitimately still has a queued record.
        ACCT_RETIRED_PRUNE_PENDING.store(true, Ordering::SeqCst);
        assert!(
            !wq.run_worker_idle_cycle_for_test(),
            "maintenance with no reclaimable target must return false (no busy-spin)"
        );
        assert!(
            !has_retired_prune_pending(),
            "maintenance must consume ACCT_RETIRED_PRUNE_PENDING so workers park cleanly"
        );
        assert_eq!(
            d_queued.load(Ordering::SeqCst),
            0,
            "target with queued records must remain pinned until drain completes"
        );
        drain_acct_queue_with(ok_append);
        assert_eq!(d_queued.load(Ordering::SeqCst), 1);
        let _ = &mut slot_drops;

        wq.drain_and_destroy();
        reset_acct_test_state();
    }

    #[test]
    fn acct_partial_write_poisons_stream_across_reopen_and_disables_target() {
        use core::sync::atomic::Ordering as AOrd;

        let _serial = ACCT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        reset_acct_test_state();

        static APPEND_CALLS: AtomicUsize = AtomicUsize::new(0);
        static BYTES_WRITTEN: AtomicUsize = AtomicUsize::new(0);
        APPEND_CALLS.store(0, AOrd::SeqCst);
        BYTES_WRITTEN.store(0, AOrd::SeqCst);

        fn partial_then_eof_append(
            _fd: &FileDescriptor,
            buf: &[u8],
        ) -> Result<usize, SyscallError> {
            let call = APPEND_CALLS.fetch_add(1, AOrd::SeqCst); // lint-fetch-add: allow (test counter)
            if call == 0 {
                let n = buf.len().min(20);
                BYTES_WRITTEN.fetch_add(n, AOrd::SeqCst); // lint-fetch-add: allow (test counter)
                Ok(n)
            } else {
                Ok(0)
            }
        }

        let drops1 = Arc::try_new(AtomicUsize::new(0)).expect("drops1");
        let drops2 = Arc::try_new(AtomicUsize::new(0)).expect("drops2");
        let fd_g1 = FileDescriptor::try_new(
            CountingAcctFile {
                ino: 202,
                drops: Arc::clone(&drops1),
            },
            mm::HeapClass::CoreProcess,
        )
        .expect("fd g1");
        let sk = AcctStreamKey(7, 202);
        let entry1 = Arc::try_new(AcctTargetEntry {
            gen: 77,
            stream_key: sk,
            fd: fd_g1,
        })
        .expect("e1");
        let _ = ACCT_TARGETS.lock().install_active(entry1, |_| false);
        ACCT_ACTIVE.store(true, Ordering::Release);

        let (_, errs_before) = acct_error_counters();
        // Queue one record under generation 77.
        assert!(submit_acct_record_with([0x11; 64], || Ok(()), || {}));

        // Reopen the SAME underlying file (ino=202) under generation 78 BEFORE
        // generation 77's queued record finishes draining!
        let fd_g2 = FileDescriptor::try_new(
            CountingAcctFile {
                ino: 202,
                drops: Arc::clone(&drops2),
            },
            mm::HeapClass::CoreProcess,
        )
        .expect("fd g2");
        let entry2 = Arc::try_new(AcctTargetEntry {
            gen: 78,
            stream_key: sk,
            fd: fd_g2,
        })
        .expect("e2");
        let _ = {
            let mut reg = ACCT_TARGETS.lock();
            let q = ACCT_QUEUE.lock();
            reg.install_active(entry2, |g| q.has_queued_for_gen(g))
        }
        .ok()
        .expect("install e2");
        assert!(submit_acct_record_with([0x22; 64], || Ok(()), || {}));

        drain_acct_queue_with(partial_then_eof_append);

        // Generation 77 wrote 20 bytes then hit Ok(0) -> stream `(7, 202)` is
        // poisoned persistently; generation 78's record on the reopened file
        // MUST NOT append AND active accounting on `(7, 202)` MUST be disabled!
        assert_eq!(BYTES_WRITTEN.load(AOrd::SeqCst), 20);
        assert_eq!(APPEND_CALLS.load(AOrd::SeqCst), 2);
        assert!(
            !is_active(),
            "partial-write corruption on older generation must disable reopened target on same stream"
        );
        let (_, errs_after) = acct_error_counters();
        assert_eq!(errs_after, errs_before + 2);
        assert!(ACCT_QUEUE.lock().is_stream_poisoned(sk));
        // Subsequent submission on the poisoned stream fails closed immediately.
        assert!(!submit_acct_record_with([0x33; 64], || Ok(()), || {}));

        // Stream identity validation rejects missing inode numbers (ino == 0).
        assert_eq!(
            validate_stream_key(AcctStreamKey(7, 0)),
            Err(SyscallError::EIO)
        );
        // Poisoning > ACCT_POISON_CAP distinct streams MUST NOT silently evict earlier
        // poisoned entries (latches fail-closed via `poison_overflowed`).
        {
            let mut q = ACCT_QUEUE.lock();
            for idx in 1..=(ACCT_POISON_CAP as u64 + 2) {
                q.poison_stream(AcctStreamKey(9, 1000 + idx));
            }
            assert!(
                q.is_stream_poisoned(sk),
                "original poisoned stream must remain poisoned after 17+ distinct poisoned streams"
            );
            assert!(q.is_stream_poisoned(AcctStreamKey(9, 1001)));
        }

        reset_acct_test_state();
        assert_eq!(drops1.load(Ordering::SeqCst), 1);
        assert_eq!(drops2.load(Ordering::SeqCst), 1);
    }
}
