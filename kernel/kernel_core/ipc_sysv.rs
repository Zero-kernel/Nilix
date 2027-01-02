//! SysV IPC (`shm*`, `sem*`, `msg*`) and POSIX Message Queues (`mq_*`) core engines.
//!
//! All data structures use fallible heap admission (`AdmittedMap`, `AdmittedVec`,
//! `AdmittedDeque`, `AdmittedString`, `try_reserve_heap`, `Arc::try_new`) with
//! strict DoS caps, IPC-namespace scoping, DAC permission checks, and lock-free
//! idle fast paths.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Ordering as CmpOrdering;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use mm::resource_ledger::{
    LedgerError, LedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger,
    ResourcePrincipal,
};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedDeque, AdmittedMap, AdmittedString, AdmittedVec,
    HeapCharge, HeapClass,
};
use spin::{Mutex, RwLock};

use crate::fork::SharedAnonPages;
use crate::poll::PollStatus;
use crate::syscall::SyscallError;
use crate::wait_key::{self, WaitKey};

// ============================================================================
// Linux x86-64 SysV IPC & POSIX MQ ABI Constants
// ============================================================================

pub const IPC_PRIVATE: i32 = 0;
pub const IPC_CREAT: i32 = 0x200;
pub const IPC_EXCL: i32 = 0x400;
pub const IPC_NOWAIT: i32 = 0x800;

pub const IPC_RMID: i32 = 0;
pub const IPC_SET: i32 = 1;
pub const IPC_STAT: i32 = 2;
pub const IPC_INFO: i32 = 3;

pub const SHM_RDONLY: i32 = 0x1000;
pub const SHM_RND: i32 = 0x2000;
pub const SHM_REMAP: i32 = 0x4000;
pub const SHM_EXEC: i32 = 0x8000;
pub const SHM_STAT: i32 = 13;
pub const SHM_INFO: i32 = 14;
pub const SHM_STAT_ANY: i32 = 15;
pub const SHM_LOCK: i32 = 11;
pub const SHM_UNLOCK: i32 = 12;

pub const SEM_UNDO: i16 = 0x1000;
pub const GETPID: i32 = 11;
pub const GETVAL: i32 = 12;
pub const GETALL: i32 = 13;
pub const GETNCNT: i32 = 14;
pub const GETZCNT: i32 = 15;
pub const SETVAL: i32 = 16;
pub const SETALL: i32 = 17;
pub const SEM_STAT: i32 = 18;
pub const SEM_INFO: i32 = 19;
pub const SEM_STAT_ANY: i32 = 20;

pub const MSG_NOERROR: i32 = 0x1000;
pub const MSG_EXCEPT: i32 = 0x2000;
pub const MSG_COPY: i32 = 0x4000;
pub const MSG_STAT: i32 = 11;
pub const MSG_INFO: i32 = 12;
pub const MSG_STAT_ANY: i32 = 13;

pub const O_RDONLY_MQ: u32 = 0;
pub const O_WRONLY_MQ: u32 = 1;
pub const O_RDWR_MQ: u32 = 2;
pub const O_ACCMODE_MQ: u32 = 3;
pub const O_CREAT_MQ: u32 = 0o100;
pub const O_EXCL_MQ: u32 = 0o200;
pub const O_NONBLOCK_MQ: u32 = 0o4000;
pub const O_CLOEXEC_MQ: u32 = 0o200_0000;

pub const SIGEV_SIGNAL: i32 = 0;
pub const SIGEV_NONE: i32 = 1;

// System-wide bounded limits (aligned with Linux 7.x defaults)
pub const SHM_MAX_SEGMENTS: usize = 4096;
pub const SHM_MAX_SIZE: usize = 4 * 1024 * 1024 * 1024; // 4 GiB per segment (matches SharedAnonPages 1<<20 pages)
pub const SEM_MAX_ARRAYS: usize = 32_000;
pub const SEM_MAX_NSEMS: usize = 32_000;
pub const SEM_MAX_OPS: usize = 500;
pub const SEM_VMX: i32 = 32767;
pub const MSG_MAX_QUEUES: usize = 32_000;
pub const MSG_MAX_SIZE: usize = 8192;
pub const MSG_DEFAULT_QBYTES: usize = 16384;
pub const MSG_HARD_QBYTES: usize = 16 * 1024 * 1024;
pub const MQ_MAX_QUEUES: usize = 256;
/// Hard ceiling for POSIX message queues per IPC namespace when the caller holds
/// `CAP_SYS_RESOURCE` (matches Linux `HARD_QUEUESMAX = 1024`).
pub const MQ_HARD_MAX_QUEUES: usize = 1024;
pub const MQ_DEFAULT_MAXMSG: usize = 10;
pub const MQ_DEFAULT_MSGSIZE: usize = 8192;
pub const MQ_HARD_MAXMSG: usize = 65_536;
pub const MQ_HARD_MSGSIZE: usize = 16 * 1024 * 1024;
pub const MQ_PRIO_MAX: u32 = 32768;

// ============================================================================
// Exact Linux x86-64 ABI Structs (verified against host glibc/kernel headers)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IpcPerm {
    pub key: i32,
    pub uid: u32,
    pub gid: u32,
    pub cuid: u32,
    pub cgid: u32,
    pub mode: u32,
    pub seq: u16,
    pub _pad2: u16,
    pub _pad3: u32,
    pub _unused1: u64,
    pub _unused2: u64,
}

const _: () = assert!(core::mem::size_of::<IpcPerm>() == 48);

// Linux reserves (uid_t)-1 and (gid_t)-1. Keep that invalid state in the
// fixed-width permission fields until ABI copyout. It never matches itself.
pub(crate) const UNMAPPED_IPC_ID: u32 = u32::MAX;

#[inline]
fn ipc_id_matches(caller: u32, owner: u32) -> bool {
    caller != UNMAPPED_IPC_ID && caller == owner
}

impl IpcPerm {
    fn is_owner(&self, euid: u32) -> bool {
        ipc_id_matches(euid, self.uid) || ipc_id_matches(euid, self.cuid)
    }

    fn in_group(&self, egid: u32) -> bool {
        ipc_id_matches(egid, self.gid) || ipc_id_matches(egid, self.cgid)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ShmidDs {
    pub shm_perm: IpcPerm,
    pub shm_segsz: usize,
    pub shm_atime: i64,
    pub shm_dtime: i64,
    pub shm_ctime: i64,
    pub shm_cpid: i32,
    pub shm_lpid: i32,
    pub shm_nattch: u64,
    pub _unused4: u64,
    pub _unused5: u64,
}

const _: () = assert!(core::mem::size_of::<ShmidDs>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ShmInfoLimits {
    pub shmmax: u64,
    pub shmmin: u64,
    pub shmmni: u64,
    pub shmseg: u64,
    pub shmall: u64,
    pub _unused: [u64; 4],
}

const _: () = assert!(core::mem::size_of::<ShmInfoLimits>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ShmInfoStats {
    pub used_ids: i32,
    pub _pad: i32,
    pub shm_tot: u64,
    pub shm_rss: u64,
    pub shm_swp: u64,
    pub swap_attempts: u64,
    pub swap_successes: u64,
}

const _: () = assert!(core::mem::size_of::<ShmInfoStats>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemidDs {
    pub sem_perm: IpcPerm,
    pub sem_otime: i64,
    pub _unused1: u64,
    pub sem_ctime: i64,
    pub _unused2: u64,
    pub sem_nsems: u64,
    pub _unused3: u64,
    pub _unused4: u64,
}

const _: () = assert!(core::mem::size_of::<SemidDs>() == 104);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Sembuf {
    pub sem_num: u16,
    pub sem_op: i16,
    pub sem_flg: i16,
}

const _: () = assert!(core::mem::size_of::<Sembuf>() == 6);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SemInfo {
    pub semmap: i32,
    pub semmni: i32,
    pub semmns: i32,
    pub semmnu: i32,
    pub semmsl: i32,
    pub semopm: i32,
    pub semume: i32,
    pub semusz: i32,
    pub semvmx: i32,
    pub semaem: i32,
}

const _: () = assert!(core::mem::size_of::<SemInfo>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MsqidDs {
    pub msg_perm: IpcPerm,
    pub msg_stime: i64,
    pub msg_rtime: i64,
    pub msg_ctime: i64,
    pub msg_cbytes: u64,
    pub msg_qnum: u64,
    pub msg_qbytes: u64,
    pub msg_lspid: i32,
    pub msg_lrpid: i32,
    pub _unused4: u64,
    pub _unused5: u64,
}

const _: () = assert!(core::mem::size_of::<MsqidDs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MsgInfo {
    pub msgpool: i32,
    pub msgmap: i32,
    pub msgmax: i32,
    pub msgmnb: i32,
    pub msgmni: i32,
    pub msgssz: i32,
    pub msgtql: i32,
    pub msgseg: u16,
    pub _pad: u16,
}

const _: () = assert!(core::mem::size_of::<MsgInfo>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MqAttr {
    pub mq_flags: i64,
    pub mq_maxmsg: i64,
    pub mq_msgsize: i64,
    pub mq_curmsgs: i64,
    pub _pad: [i64; 4],
}

const _: () = assert!(core::mem::size_of::<MqAttr>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SigEvent {
    pub sigev_value: u64,
    pub sigev_signo: i32,
    pub sigev_notify: i32,
    pub _pad: [u64; 6],
}

const _: () = assert!(core::mem::size_of::<SigEvent>() == 64);

// ============================================================================
// Common Helpers: Timestamps, DAC Checks, Monotonic IDs
// ============================================================================

#[inline]
fn now_unix_sec() -> i64 {
    (crate::time::realtime_ns() / 1_000_000_000) as i64
}

/// Allocate the lowest unused positive SysV IPC identifier (`1..=i32::MAX`)
/// starting at `hint`, wrapping around cleanly under `table`'s write lock so
/// create/remove loops recycle deleted IDs and failed cap/existence checks
/// never consume an ID.
fn alloc_sysv_id<V>(hint: &AtomicU64, table: &AdmittedMap<i32, V>) -> Result<i32, SyscallError> {
    const MAX_ID: u64 = i32::MAX as u64;
    let start = hint.load(Ordering::Relaxed).clamp(1, MAX_ID);
    let mut cand = start;
    // Live table size is bounded (`<= 32_000 << i32::MAX`), so at most
    // `table.len() + 1` probes always find an unused ID.
    for _ in 0..=table.len() {
        let id = cand as i32;
        if !table.contains_key(&id) {
            let next = if cand < MAX_ID { cand + 1 } else { 1 };
            hint.store(next, Ordering::Relaxed);
            return Ok(id);
        }
        cand = if cand < MAX_ID { cand + 1 } else { 1 };
    }
    Err(SyscallError::ENOSPC)
}

#[inline]
fn next_u64_id(counter: &AtomicU64) -> Result<u64, SyscallError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| SyscallError::ENOSPC)
}

#[inline]
fn check_ipc_dac(
    perm: &IpcPerm,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    want_read: bool,
    want_write: bool,
    want_exec: bool,
) -> Result<(), SyscallError> {
    if has_cap_ipc_owner {
        return Ok(());
    }
    let shift = if perm.is_owner(euid) {
        6
    } else if perm.in_group(egid) {
        3
    } else {
        0
    };
    let bits = (perm.mode >> shift) & 0o7;
    if want_read && (bits & 0o4) == 0 {
        return Err(SyscallError::EACCES);
    }
    if want_write && (bits & 0o2) == 0 {
        return Err(SyscallError::EACCES);
    }
    if want_exec && (bits & 0o1) == 0 {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

#[inline]
fn check_ipc_owner(perm: &IpcPerm, euid: u32, has_cap_sys_admin: bool) -> Result<(), SyscallError> {
    if has_cap_sys_admin || perm.is_owner(euid) {
        Ok(())
    } else {
        Err(SyscallError::EPERM)
    }
}

/// Slots are local to an IPC namespace and live exactly as long as the ID
/// entry. Removing a lower slot must not renumber a concurrent enumeration.
struct SysvEntry<T> {
    ns: u64,
    slot: usize,
    object: Arc<T>,
}

struct PreparedSysvInsert<T> {
    entries: Option<mm::PreparedAdmittedMapCapacity<i32, SysvEntry<T>>>,
    slot_index: Option<mm::PreparedAdmittedMapCapacity<(u64, usize), i32>>,
    occupied_words: Option<mm::PreparedAdmittedMapCapacity<(u64, usize), u64>>,
    ns_free_hint: Option<mm::PreparedAdmittedMapCapacity<u64, usize>>,
}

struct SysvTable<T, const WORDS: usize> {
    entries: AdmittedMap<i32, SysvEntry<T>>,
    /// Namespace-local `(ns, slot) -> id` index for O(log N) `id_at` and `max_index`.
    slot_index: AdmittedMap<(u64, usize), i32>,
    /// Non-zero 64-bit slot occupancy masks per `(ns, word_idx)`.
    occupied_words: AdmittedMap<(u64, usize), u64>,
    /// Lower-bound word index for the first free slot in each namespace.
    ns_free_hint: AdmittedMap<u64, usize>,
}

impl<T, const WORDS: usize> SysvTable<T, WORDS> {
    const fn new() -> Self {
        Self {
            entries: AdmittedMap::new(HeapClass::CoreProcess),
            slot_index: AdmittedMap::new(HeapClass::CoreProcess),
            occupied_words: AdmittedMap::new(HeapClass::CoreProcess),
            ns_free_hint: AdmittedMap::new(HeapClass::CoreProcess),
        }
    }

    fn get(&self, id: &i32) -> Option<&Arc<T>> {
        self.entries.get(id).map(|entry| &entry.object)
    }

    // Choose a slot before committing the quota or publishing a key.
    // The same write lock protects the table until install_and_insert_reserved.
    fn free_slot(&self, ns: u64) -> Result<usize, SyscallError> {
        let start_word = self.ns_free_hint.get(&ns).copied().unwrap_or(0).min(WORDS);
        for word_idx in start_word..WORDS {
            let mask = self
                .occupied_words
                .get(&(ns, word_idx))
                .copied()
                .unwrap_or(0);
            if mask != u64::MAX {
                return Ok(word_idx * 64 + mask.trailing_ones() as usize);
            }
        }
        Err(SyscallError::ENOSPC)
    }

    fn prepare_insert(&self, ns: u64, slot: usize) -> Result<PreparedSysvInsert<T>, SyscallError> {
        let word_idx = slot / 64;
        let entries = self
            .entries
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let slot_index = self
            .slot_index
            .prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        let occupied_words = if self.occupied_words.contains_key(&(ns, word_idx)) {
            None
        } else {
            self.occupied_words
                .prepare_capacity_for(1)
                .map_err(|_| SyscallError::ENOMEM)?
        };
        let ns_free_hint = if self.ns_free_hint.contains_key(&ns) {
            None
        } else {
            self.ns_free_hint
                .prepare_capacity_for(1)
                .map_err(|_| SyscallError::ENOMEM)?
        };
        Ok(PreparedSysvInsert {
            entries,
            slot_index,
            occupied_words,
            ns_free_hint,
        })
    }

    fn install_and_insert_reserved(
        &mut self,
        prepared: PreparedSysvInsert<T>,
        ns: u64,
        slot: usize,
        id: i32,
        object: Arc<T>,
    ) {
        if let Some(p) = prepared.entries {
            let _ = self.entries.install_prepared_deferred(p);
        }
        if let Some(p) = prepared.slot_index {
            let _ = self.slot_index.install_prepared_deferred(p);
        }
        if let Some(p) = prepared.occupied_words {
            let _ = self.occupied_words.install_prepared_deferred(p);
        }
        if let Some(p) = prepared.ns_free_hint {
            let _ = self.ns_free_hint.install_prepared_deferred(p);
        }
        let _ = self
            .entries
            .insert_unique_reserved(id, SysvEntry { ns, slot, object });
        let _ = self.slot_index.insert_unique_reserved((ns, slot), id);
        let word_idx = slot / 64;
        let bit = 1u64 << (slot % 64);
        let next_mask = if let Some(mask) = self.occupied_words.get_mut(&(ns, word_idx)) {
            *mask |= bit;
            *mask
        } else {
            let _ = self
                .occupied_words
                .insert_unique_reserved((ns, word_idx), bit);
            bit
        };
        let mut next_hint = self.ns_free_hint.get(&ns).copied().unwrap_or(0);
        if word_idx == next_hint && next_mask == u64::MAX {
            while next_hint < WORDS
                && self
                    .occupied_words
                    .get(&(ns, next_hint))
                    .copied()
                    .unwrap_or(0)
                    == u64::MAX
            {
                next_hint += 1;
            }
        }
        if let Some(hint) = self.ns_free_hint.get_mut(&ns) {
            *hint = next_hint;
        } else {
            let _ = self.ns_free_hint.insert_unique_reserved(ns, next_hint);
        }
    }

    fn detach_slot_bookkeeping(&mut self, ns: u64, slot: usize, retain_capacity: bool) {
        if retain_capacity {
            let _ = self.slot_index.remove_retaining_capacity(&(ns, slot));
        } else {
            let _ = self.slot_index.remove(&(ns, slot));
        }
        let word_idx = slot / 64;
        let bit = 1u64 << (slot % 64);
        let mut clear_word = false;
        if let Some(mask) = self.occupied_words.get_mut(&(ns, word_idx)) {
            *mask &= !bit;
            clear_word = *mask == 0;
        }
        if clear_word {
            if retain_capacity {
                let _ = self
                    .occupied_words
                    .remove_retaining_capacity(&(ns, word_idx));
            } else {
                let _ = self.occupied_words.remove(&(ns, word_idx));
            }
        }
        let ns_empty = self
            .slot_index
            .range((ns, 0)..=(ns, usize::MAX))
            .next()
            .is_none();
        if ns_empty {
            if retain_capacity {
                let _ = self.ns_free_hint.remove_retaining_capacity(&ns);
            } else {
                let _ = self.ns_free_hint.remove(&ns);
            }
        } else if let Some(hint) = self.ns_free_hint.get_mut(&ns) {
            if word_idx < *hint {
                *hint = word_idx;
            }
        }
    }

    fn remove(&mut self, id: &i32) -> Option<Arc<T>> {
        let entry = self.entries.remove(id)?;
        self.detach_slot_bookkeeping(entry.ns, entry.slot, false);
        Some(entry.object)
    }

    fn remove_retaining_capacity(&mut self, id: &i32) -> Option<Arc<T>> {
        let entry = self.entries.remove_retaining_capacity(id)?;
        self.detach_slot_bookkeeping(entry.ns, entry.slot, true);
        Some(entry.object)
    }

    fn in_namespace(&self, ns: u64) -> impl Iterator<Item = &SysvEntry<T>> {
        self.slot_index
            .range((ns, 0)..=(ns, usize::MAX))
            .filter_map(|(_, id)| self.entries.get(id))
    }

    fn max_index(&self, ns: u64) -> usize {
        self.slot_index
            .range((ns, 0)..=(ns, usize::MAX))
            .next_back()
            .map(|(&(_, slot), _)| slot)
            .unwrap_or(0)
    }

    fn id_at(&self, ns: u64, index: i32) -> Result<i32, SyscallError> {
        let slot = usize::try_from(index).map_err(|_| SyscallError::EINVAL)?;
        if slot >= WORDS * 64 {
            return Err(SyscallError::EINVAL);
        }
        self.slot_index
            .get(&(ns, slot))
            .copied()
            .ok_or(SyscallError::EINVAL)
    }
}

/// RAII token representing one incremented `shm_nattch` reference from
/// `shm_prepare_attach`. Call [`Self::disarm`] strictly when transferring
/// ownership to a `SharedAnonRegion` (whose `Drop` calls `shm_on_detach`).
pub struct ShmAttachToken {
    shm_id: Option<i32>,
}

impl ShmAttachToken {
    #[inline]
    pub fn shm_id(&self) -> Option<i32> {
        self.shm_id
    }

    #[inline]
    pub fn disarm(mut self) -> Option<i32> {
        self.shm_id.take()
    }
}

impl Drop for ShmAttachToken {
    fn drop(&mut self) {
        if let Some(id) = self.shm_id.take() {
            shm_on_detach(id);
        }
    }
}

// ============================================================================
// 1. SysV Shared Memory (`shmget`, `shmat`, `shmctl`, `shmdt`)
// ============================================================================

struct ShmInner {
    ipc_ns_id: u64,
    perm: IpcPerm,
    segsz: usize,
    atime: i64,
    dtime: i64,
    ctime: i64,
    cpid: i32,
    lpid: i32,
    nattch: u64,
    marked_rmid: bool,
    backing: Arc<SharedAnonPages>,
    ns_quota: Option<LedgerGuard<'static>>,
}

#[cfg(test)]
static SHM_SEGMENT_DROP_HOOK: Mutex<Option<(i32, fn())>> = Mutex::new(None);

pub struct ShmSegment {
    pub id: i32,
    inner: Mutex<ShmInner>,
    _arc_charge: HeapCharge,
}

#[cfg(test)]
impl Drop for ShmSegment {
    fn drop(&mut self) {
        let hook = {
            let guard = SHM_SEGMENT_DROP_HOOK.lock();
            guard.and_then(|(target_id, f)| (target_id == self.id).then_some(f))
        };
        if let Some(f) = hook {
            f();
        }
    }
}

#[inline]
fn map_ipc_ns_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ENOSPC,
    }
}

#[inline]
fn map_mq_rlimit_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::EMFILE,
    }
}

/// Shared S7 per-IPC-namespace ledgers enforcing Linux per-namespace
/// `shmmni` / `semmni` / `msgmni` / `queues_max` limits (#439, #685).
static SHM_NS_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::SysvShmNs, HeapClass::CoreProcess);
static SEM_NS_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::SysvSemNs, HeapClass::CoreProcess);
static MSG_NS_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::SysvMsgNs, HeapClass::CoreProcess);
static MQ_NS_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::PosixMqNs, HeapClass::CoreProcess);

/// Shared S7 per-real-host-UID POSIX message queue byte ledger enforcing
/// `RLIMIT_MSGQUEUE` across all live queues owned by a user (#439, #685).
static MQ_USER_BYTES_LEDGER: ResourceLedger =
    ResourceLedger::new(ResourceClass::PosixMqBytes, HeapClass::CoreProcess);

#[cfg(test)]
fn mq_user_used_bytes(host_uid: u32) -> u64 {
    MQ_USER_BYTES_LEDGER.owner_used(OwnerKey::RealHostUid(host_uid))
}

#[cfg(test)]
fn mq_ns_count(ipc_ns_id: u64) -> usize {
    MQ_NS_LEDGER.owner_used(OwnerKey::IpcNamespace(ipc_ns_id)) as usize
}

/// Compute the Linux-aligned `RLIMIT_MSGQUEUE` byte charge for one POSIX MQ,
/// including per-message payload overhead and per-priority bucket/node overhead
/// (`min(maxmsg, MQ_PRIO_MAX) * sizeof(AdmittedDeque<MessageSlot>)`).
#[inline]
fn mq_queue_charge_bytes(maxmsg: usize, msgsize: usize) -> Result<u64, SyscallError> {
    let per_msg = (msgsize as u64)
        .checked_add(core::mem::size_of::<MessageSlot>() as u64)
        .ok_or(SyscallError::ENOMEM)?;
    let msg_bytes = (maxmsg as u64)
        .checked_mul(per_msg)
        .ok_or(SyscallError::ENOMEM)?;
    let prio_nodes = (maxmsg.min(MQ_PRIO_MAX as usize) as u64)
        .checked_mul(core::mem::size_of::<AdmittedDeque<MessageSlot>>() as u64)
        .ok_or(SyscallError::ENOMEM)?;
    msg_bytes
        .checked_add(prio_nodes)
        .ok_or(SyscallError::ENOMEM)
}

static NEXT_SHM_ID: AtomicU64 = AtomicU64::new(1);
static SHM_TABLE: RwLock<SysvTable<ShmSegment, { SHM_MAX_SEGMENTS.div_ceil(64) }>> =
    RwLock::new(SysvTable::new());
static SHM_KEYS: RwLock<AdmittedMap<(u64, i32), i32>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

pub(crate) fn shm_id_at(ipc_ns_id: u64, index: i32) -> Result<i32, SyscallError> {
    SHM_TABLE.read().id_at(ipc_ns_id, index)
}

pub fn shm_get(
    ipc_ns_id: u64,
    key: i32,
    size: usize,
    shmflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<i32, SyscallError> {
    let create = (shmflg & IPC_CREAT) != 0;
    let excl = (shmflg & IPC_EXCL) != 0;
    let mode_bits = (shmflg as u32) & 0o777;

    if key != IPC_PRIVATE {
        let table = SHM_TABLE.read();
        let keys = SHM_KEYS.read();
        if let Some(&id) = keys.get(&(ipc_ns_id, key)) {
            if create && excl {
                return Err(SyscallError::EEXIST);
            }
            let seg = table.get(&id).cloned().ok_or(SyscallError::ENOENT)?;
            let inner = seg.inner.lock();
            if size > inner.segsz {
                return Err(SyscallError::EINVAL);
            }
            let want_r = (mode_bits & 0o444) != 0;
            let want_w = (mode_bits & 0o222) != 0;
            check_ipc_dac(
                &inner.perm,
                euid,
                egid,
                has_cap_ipc_owner,
                want_r,
                want_w,
                false,
            )?;
            return Ok(id);
        }
        if !create {
            return Err(SyscallError::ENOENT);
        }
    }

    if size == 0 || size > SHM_MAX_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let aligned_len = size
        .checked_add(0xfff)
        .map(|v| v & !0xfff)
        .ok_or(SyscallError::EINVAL)?;
    let backing = SharedAnonPages::try_new(aligned_len).map_err(|_| SyscallError::ENOMEM)?;
    let bytes = arc_charge_bytes::<ShmSegment>().map_err(|_| SyscallError::ENOMEM)?;
    let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
        .map_err(|_| SyscallError::ENOMEM)?
        .commit()
        .map_err(|_| SyscallError::ENOMEM)?;

    let now = now_unix_sec();
    let perm = IpcPerm {
        key,
        uid: euid,
        gid: egid,
        cuid: euid,
        cgid: egid,
        mode: mode_bits,
        seq: 0,
        ..Default::default()
    };
    let mut seg = Arc::try_new(ShmSegment {
        id: 0,
        inner: Mutex::new(ShmInner {
            ipc_ns_id,
            perm,
            segsz: size,
            atime: 0,
            dtime: 0,
            ctime: now,
            cpid: pid,
            lpid: 0,
            nattch: 0,
            marked_rmid: false,
            backing,
            ns_quota: None,
        }),
        _arc_charge: charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    let mut table = SHM_TABLE.write();
    let mut keys = SHM_KEYS.write();
    if key != IPC_PRIVATE {
        if let Some(&existing_id) = keys.get(&(ipc_ns_id, key)) {
            if create && excl {
                return Err(SyscallError::EEXIST);
            }
            if let Some(existing_seg) = table.get(&existing_id) {
                let inner = existing_seg.inner.lock();
                if size > inner.segsz {
                    return Err(SyscallError::EINVAL);
                }
                let want_r = (mode_bits & 0o444) != 0;
                let want_w = (mode_bits & 0o222) != 0;
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    want_r,
                    want_w,
                    false,
                )?;
                return Ok(existing_id);
            }
        }
    }
    let ns_principal = ResourcePrincipal::ipc_namespace(ipc_ns_id);
    let ns_policy = QuotaPolicy::per_owner_only(SHM_MAX_SEGMENTS as u64, false);
    SHM_NS_LEDGER
        .check_reserve(ns_principal, 1, ns_policy)
        .map_err(map_ipc_ns_ledger_err)?;
    let slot = table.free_slot(ipc_ns_id)?;
    let id = alloc_sysv_id(&NEXT_SHM_ID, &table.entries)?;
    let prepared_table = match table.prepare_insert(ipc_ns_id, slot) {
        Ok(p) => p,
        Err(err) => {
            drop(keys);
            drop(table);
            drop(seg);
            return Err(err);
        }
    };
    let prepared_keys = if key != IPC_PRIVATE {
        match keys.prepare_capacity_for(1) {
            Ok(p) => p,
            Err(_) => {
                drop(prepared_table);
                drop(keys);
                drop(table);
                drop(seg);
                return Err(SyscallError::ENOMEM);
            }
        }
    } else {
        None
    };
    let ns_quota = SHM_NS_LEDGER
        .try_reserve(ns_principal, 1, ns_policy)
        .map_err(map_ipc_ns_ledger_err)?;
    if let Some(p) = prepared_keys {
        let _ = keys.install_prepared_deferred(p);
    }
    if key != IPC_PRIVATE {
        let _ = keys.insert_unique_reserved((ipc_ns_id, key), id);
    }
    if let Some(inst) = Arc::get_mut(&mut seg) {
        inst.id = id;
        let inner = inst.inner.get_mut();
        inner.perm.seq = id as u16;
        inner.ns_quota = Some(ns_quota);
    }
    table.install_and_insert_reserved(prepared_table, ipc_ns_id, slot, id, seg);
    Ok(id)
}

/// Validate DAC permissions and return `(aligned_len, backing, attach_token)` for `shmat(2)`.
/// The returned [`ShmAttachToken`] owns the single `nattch` increment and
/// transfers it to `SharedAnonRegion` on mapping commit, guaranteeing exactly
/// one decrement on any error or detach path.
#[allow(clippy::too_many_arguments)]
pub fn shm_prepare_attach(
    ipc_ns_id: u64,
    shmid: i32,
    rdonly: bool,
    want_exec: bool,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<(usize, Arc<SharedAnonPages>, ShmAttachToken), SyscallError> {
    if want_exec && !rdonly {
        return Err(SyscallError::EACCES);
    }
    // Hold `SHM_TABLE.read()` across locking `seg.inner` and incrementing
    // `nattch` so a concurrent `shm_rmid()` (`SHM_TABLE.write()`) cannot reap
    // and recycle `shmid` while this attachment is being established.
    let table = SHM_TABLE.read();
    let seg = table.get(&shmid).cloned().ok_or(SyscallError::EINVAL)?;
    let mut inner = seg.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        true,
        !rdonly,
        want_exec,
    )?;
    let aligned_len = (inner.segsz + 0xfff) & !0xfff;
    inner.nattch = inner.nattch.saturating_add(1);
    inner.atime = now_unix_sec();
    inner.lpid = pid;
    let backing = Arc::clone(&inner.backing);
    drop(inner);
    drop(table);
    Ok((
        aligned_len,
        backing,
        ShmAttachToken {
            shm_id: Some(shmid),
        },
    ))
}

/// Called from `fork()` when a child inherits an attached SysV SHM mapping.
pub fn shm_on_fork_attach(shmid: i32) {
    let table = SHM_TABLE.read();
    if let Some(seg) = table.get(&shmid) {
        let mut inner = seg.inner.lock();
        inner.nattch = inner.nattch.saturating_add(1);
    }
}

/// Called from `Drop for SharedAnonRegion` (on `shmdt`, `munmap`, `exec`, `exit`)
/// or when `shmat` fails after `shm_prepare_attach`.
pub fn shm_on_detach(shmid: i32) {
    let should_reap = {
        let Some(seg) = SHM_TABLE.read().get(&shmid).cloned() else {
            return;
        };
        let mut inner = seg.inner.lock();
        inner.nattch = inner.nattch.saturating_sub(1);
        inner.dtime = now_unix_sec();
        if let Some(pid) = crate::process::current_pid() {
            inner.lpid = pid as i32;
        }
        inner.marked_rmid && inner.nattch == 0
    };
    if should_reap {
        let removed = {
            let mut table = SHM_TABLE.write();
            let reap = table.get(&shmid).is_some_and(|seg| {
                let inner = seg.inner.lock();
                inner.marked_rmid && inner.nattch == 0
            });
            if reap {
                let removed = table.remove(&shmid);
                if let Some(ref seg) = removed {
                    let _ = seg.inner.lock().ns_quota.take();
                }
                removed
            } else {
                None
            }
        };
        // Drop the segment (and release all backing pages) strictly OUTSIDE `SHM_TABLE.write()`.
        drop(removed);
    }
}

pub fn shm_stat(
    ipc_ns_id: u64,
    shmid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<ShmidDs, SyscallError> {
    let seg = SHM_TABLE
        .read()
        .get(&shmid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let inner = seg.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        true,
        false,
        false,
    )?;
    Ok(ShmidDs {
        shm_perm: inner.perm,
        shm_segsz: inner.segsz,
        shm_atime: inner.atime,
        shm_dtime: inner.dtime,
        shm_ctime: inner.ctime,
        shm_cpid: inner.cpid,
        shm_lpid: inner.lpid,
        shm_nattch: inner.nattch,
        _unused4: 0,
        _unused5: 0,
    })
}

pub fn shm_set(
    ipc_ns_id: u64,
    shmid: i32,
    new_ds: &ShmidDs,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let seg = SHM_TABLE
        .read()
        .get(&shmid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let mut inner = seg.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_owner(&inner.perm, euid, has_cap_sys_admin)?;
    inner.perm.uid = new_ds.shm_perm.uid;
    inner.perm.gid = new_ds.shm_perm.gid;
    inner.perm.mode = (inner.perm.mode & !0o777) | (new_ds.shm_perm.mode & 0o777);
    inner.ctime = now_unix_sec();
    Ok(())
}

pub fn shm_rmid(
    ipc_ns_id: u64,
    shmid: i32,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let (seg, removed) = {
        let mut table = SHM_TABLE.write();
        let mut keys = SHM_KEYS.write();
        let seg = table.get(&shmid).cloned().ok_or(SyscallError::EINVAL)?;
        let mut inner = seg.inner.lock();
        if inner.ipc_ns_id != ipc_ns_id {
            return Err(SyscallError::EINVAL);
        }
        check_ipc_owner(&inner.perm, euid, has_cap_sys_admin)?;
        if inner.perm.key != IPC_PRIVATE {
            if keys.get(&(ipc_ns_id, inner.perm.key)) == Some(&shmid) {
                keys.remove(&(ipc_ns_id, inner.perm.key));
            }
            inner.perm.key = IPC_PRIVATE;
        }
        inner.marked_rmid = true;
        inner.perm.mode |= 0o1000; // SHM_DEST
        let reap_now = inner.nattch == 0;
        drop(inner);
        let removed = if reap_now {
            let rem = table.remove(&shmid);
            if let Some(ref s) = rem {
                let _ = s.inner.lock().ns_quota.take();
            }
            rem
        } else {
            None
        };
        (seg, removed)
    };
    // Drop both Arc handles strictly AFTER releasing `SHM_KEYS.write()` and
    // `SHM_TABLE.write()` so freeing backing pages never holds global SHM locks.
    drop(seg);
    drop(removed);
    Ok(())
}

pub fn shm_info_limits(ipc_ns_id: u64) -> (usize, ShmInfoLimits) {
    let limits = ShmInfoLimits {
        shmmax: SHM_MAX_SIZE as u64,
        shmmin: 1,
        shmmni: SHM_MAX_SEGMENTS as u64,
        shmseg: SHM_MAX_SEGMENTS as u64,
        shmall: (SHM_MAX_SEGMENTS as u64).saturating_mul(SHM_MAX_SIZE as u64) / 4096,
        _unused: [0; 4],
    };
    (SHM_TABLE.read().max_index(ipc_ns_id), limits)
}

pub fn shm_info_stats(ipc_ns_id: u64) -> (usize, ShmInfoStats) {
    let table = SHM_TABLE.read();
    let mut max_index = 0;
    let mut used = 0i32;
    let mut tot_pages = 0u64;
    let mut rss_pages = 0u64;
    for entry in table.in_namespace(ipc_ns_id) {
        let inner = entry.object.inner.lock();
        max_index = max_index.max(entry.slot);
        used = used.saturating_add(1);
        tot_pages = tot_pages.saturating_add(((inner.segsz + 0xfff) / 0x1000) as u64);
        rss_pages = rss_pages.saturating_add(inner.backing.resident_pages() as u64);
    }
    let info = ShmInfoStats {
        used_ids: used,
        _pad: 0,
        shm_tot: tot_pages,
        shm_rss: rss_pages,
        shm_swp: 0,
        swap_attempts: 0,
        swap_successes: 0,
    };
    (max_index, info)
}

// ============================================================================
// 2. SysV Semaphores (`semget`, `semop`, `semtimedop`, `semctl`) + `SEM_UNDO`
// ============================================================================

#[derive(Clone, Copy, Default)]
struct SemEntry {
    val: i32,
    pid: i32,
    ncnt: u32,
    zcnt: u32,
}

struct SemInner {
    ipc_ns_id: u64,
    generation: u64,
    perm: IpcPerm,
    otime: i64,
    ctime: i64,
    sems: AdmittedVec<SemEntry>,
    removed: bool,
    ns_quota: Option<LedgerGuard<'static>>,
}

pub struct SemArray {
    pub id: i32,
    wait_q: net::WaitQueue,
    inner: Mutex<SemInner>,
    _arc_charge: HeapCharge,
}

static NEXT_SEM_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SEM_GEN: AtomicU64 = AtomicU64::new(1);
static SEM_TABLE: RwLock<SysvTable<SemArray, { SEM_MAX_ARRAYS.div_ceil(64) }>> =
    RwLock::new(SysvTable::new());
static SEM_KEYS: RwLock<AdmittedMap<(u64, i32), i32>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

const SYSV_RECYCLE_CAP: usize = 4;
static SEM_RECYCLE_POOL: Mutex<[Option<(usize, Arc<SemArray>)>; SYSV_RECYCLE_CAP]> =
    Mutex::new([const { None }; SYSV_RECYCLE_CAP]);
static MSG_RECYCLE_POOL: Mutex<[Option<(usize, Arc<SysvMsgQueue>)>; SYSV_RECYCLE_CAP]> =
    Mutex::new([const { None }; SYSV_RECYCLE_CAP]);
static MQ_RECYCLE_POOL: Mutex<[Option<(usize, Arc<PosixMq>)>; SYSV_RECYCLE_CAP]> =
    Mutex::new([const { None }; SYSV_RECYCLE_CAP]);
static SYSV_RECYCLE_RECLAIM_REG: spin::Once<()> = spin::Once::new();

trait SysvRecyclable {
    /// Return the `HeapCharge` owner key that paid for this allocation (and all
    /// retained inner buffers), or `0` if unowned / mixed-owner (do not recycle).
    fn recycle_owner_key(&self) -> usize;
}

impl SysvRecyclable for SemArray {
    fn recycle_owner_key(&self) -> usize {
        let owner = self._arc_charge.owner_key();
        if owner == 0 {
            return 0;
        }
        let sems_owner = self.inner.lock().sems.charge_owner_key();
        if sems_owner != 0 && sems_owner != owner {
            return 0;
        }
        owner
    }
}

impl SysvRecyclable for SysvMsgQueue {
    fn recycle_owner_key(&self) -> usize {
        let owner = self._arc_charge.owner_key();
        if owner == 0 {
            return 0;
        }
        let inner = self.inner.lock();
        if !inner.msgs.is_empty() {
            return 0;
        }
        let msgs_owner = inner.msgs.charge_owner_key();
        if msgs_owner != 0 && msgs_owner != owner {
            return 0;
        }
        owner
    }
}

impl SysvRecyclable for PosixMq {
    fn recycle_owner_key(&self) -> usize {
        let owner = self._arc_charge.owner_key();
        if owner == 0 {
            return 0;
        }
        let mut inner = self.inner.lock();
        if !inner.msgs.is_empty() {
            inner.msgs.clear_retaining_capacity();
        }
        let msgs_owner = inner.msgs.charge_owner_key();
        if msgs_owner != 0 && msgs_owner != owner {
            return 0;
        }
        owner
    }
}

fn drain_pool_all<T>(pool: &Mutex<[Option<(usize, Arc<T>)>; SYSV_RECYCLE_CAP]>) -> usize {
    let mut dropped = [const { None }; SYSV_RECYCLE_CAP];
    let mut n = 0usize;
    if let Some(mut g) = pool.try_lock() {
        for slot in g.iter_mut() {
            if let Some((_, a)) = slot.take() {
                dropped[n] = Some(a);
                n += 1;
            }
        }
    }
    drop(dropped);
    n
}

fn drain_pool_for_owner<T>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; SYSV_RECYCLE_CAP]>,
    owner_key: usize,
) -> usize {
    let mut dropped = [const { None }; SYSV_RECYCLE_CAP];
    let mut n = 0usize;
    let mut g = pool.lock();
    for slot in g.iter_mut() {
        if slot.as_ref().is_some_and(|(k, _)| *k == owner_key) {
            if let Some((_, a)) = slot.take() {
                dropped[n] = Some(a);
                n += 1;
            }
        }
    }
    drop(g);
    drop(dropped);
    n
}

fn drain_all_sysv_recycle_pools() -> usize {
    drain_pool_all(&SEM_RECYCLE_POOL)
        + drain_pool_all(&MSG_RECYCLE_POOL)
        + drain_pool_all(&MQ_RECYCLE_POOL)
}

fn drain_sysv_recycle_pools_for_owner(owner_key: usize) -> usize {
    drain_pool_for_owner(&SEM_RECYCLE_POOL, owner_key)
        + drain_pool_for_owner(&MSG_RECYCLE_POOL, owner_key)
        + drain_pool_for_owner(&MQ_RECYCLE_POOL, owner_key)
}

#[inline]
fn try_pop_recycled_sysv<T>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; SYSV_RECYCLE_CAP]>,
) -> Option<Arc<T>> {
    let owner_key = mm::heap_admission::current_owner_key();
    if owner_key == 0 {
        return None;
    }
    let mut g = pool.try_lock()?;
    for slot in g.iter_mut() {
        if slot.as_ref().is_some_and(|(k, _)| *k == owner_key) {
            return slot.take().map(|(_, a)| a);
        }
    }
    None
}

#[inline]
fn recycle_or_drop_sysv<T: SysvRecyclable>(
    pool: &Mutex<[Option<(usize, Arc<T>)>; SYSV_RECYCLE_CAP]>,
    inst: Arc<T>,
) {
    if Arc::strong_count(&inst) != 1 {
        drop(inst);
        return;
    }
    let owner_key = inst.recycle_owner_key();
    if owner_key == 0 {
        drop(inst);
        return;
    }
    SYSV_RECYCLE_RECLAIM_REG.call_once(|| {
        mm::heap_admission::register_cache_reclaim_callback(drain_all_sysv_recycle_pools);
        mm::heap_admission::register_owner_cache_drain_callback(drain_sysv_recycle_pools_for_owner);
    });
    let mut leftover = Some(inst);
    if let Some(mut g) = pool.try_lock() {
        for slot in g.iter_mut() {
            if slot.is_none() {
                *slot = leftover.take().map(|a| (owner_key, a));
                break;
            }
        }
    }
    drop(leftover);
}

/// One detachable ledger per thread group keyed by `(semid, generation, sem_num)`
/// so recycled semaphore IDs never inherit stale `SEM_UNDO` adjustments across
/// `IPC_RMID` or across IPC namespaces. Exit takes ownership without reserving
/// memory or shifting the global sorted array once per adjustment.
type SemUndoLedger = AdmittedMap<(i32, u64, u16), i32>;
/// Only a fast-path hint. Writers publish it under the table lock.
static SEM_UNDO_ACTIVE: AtomicBool = AtomicBool::new(false);
static SEM_UNDO_TABLE: Mutex<AdmittedMap<usize, SemUndoLedger>> =
    Mutex::new(AdmittedMap::new(HeapClass::CoreProcess));

pub(crate) fn sem_id_at(ipc_ns_id: u64, index: i32) -> Result<i32, SyscallError> {
    SEM_TABLE.read().id_at(ipc_ns_id, index)
}

pub fn sem_get(
    ipc_ns_id: u64,
    key: i32,
    nsems: i32,
    semflg: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<i32, SyscallError> {
    if nsems < 0 || (nsems as usize) > SEM_MAX_NSEMS {
        return Err(SyscallError::EINVAL);
    }
    let create = (semflg & IPC_CREAT) != 0;
    let excl = (semflg & IPC_EXCL) != 0;
    let mode_bits = (semflg as u32) & 0o777;

    if key != IPC_PRIVATE {
        let table = SEM_TABLE.read();
        let keys = SEM_KEYS.read();
        if let Some(&id) = keys.get(&(ipc_ns_id, key)) {
            if create && excl {
                return Err(SyscallError::EEXIST);
            }
            let arr = table.get(&id).cloned().ok_or(SyscallError::ENOENT)?;
            let inner = arr.inner.lock();
            if nsems > 0 && (nsems as usize) > inner.sems.len() {
                return Err(SyscallError::EINVAL);
            }
            let want_r = (mode_bits & 0o444) != 0;
            let want_w = (mode_bits & 0o222) != 0;
            check_ipc_dac(
                &inner.perm,
                euid,
                egid,
                has_cap_ipc_owner,
                want_r,
                want_w,
                false,
            )?;
            return Ok(id);
        }
        if !create {
            return Err(SyscallError::ENOENT);
        }
    }

    if nsems <= 0 {
        return Err(SyscallError::EINVAL);
    }
    let now = now_unix_sec();
    let new_perm = IpcPerm {
        key,
        uid: euid,
        gid: egid,
        cuid: euid,
        cgid: egid,
        mode: mode_bits,
        seq: 0,
        ..Default::default()
    };
    let mut arr = if let Some(mut reused) = try_pop_recycled_sysv(&SEM_RECYCLE_POOL) {
        if let Some(inst) = Arc::get_mut(&mut reused) {
            inst.id = 0;
            let inner = inst.inner.get_mut();
            inner.ipc_ns_id = ipc_ns_id;
            inner.generation = 0;
            inner.perm = new_perm;
            inner.otime = 0;
            inner.ctime = now;
            inner.removed = false;
            inner.ns_quota = None;
            inner.sems.clear_retaining_capacity();
            let mut ok = inner.sems.try_reserve(nsems as usize).is_ok();
            if ok {
                for _ in 0..nsems {
                    if inner.sems.try_push(SemEntry::default()).is_err() {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                reused
            } else {
                drop(reused);
                return Err(SyscallError::ENOMEM);
            }
        } else {
            drop(reused);
            return Err(SyscallError::ENOMEM);
        }
    } else {
        let mut sems: AdmittedVec<SemEntry> = AdmittedVec::new(HeapClass::CoreProcess);
        sems.try_reserve(nsems as usize)
            .map_err(|_| SyscallError::ENOMEM)?;
        for _ in 0..nsems {
            sems.try_push(SemEntry::default())
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let bytes = arc_charge_bytes::<SemArray>().map_err(|_| SyscallError::ENOMEM)?;
        let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
            .map_err(|_| SyscallError::ENOMEM)?
            .commit()
            .map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(SemArray {
            id: 0,
            wait_q: net::WaitQueue::new(HeapClass::CoreProcess),
            inner: Mutex::new(SemInner {
                ipc_ns_id,
                generation: 0,
                perm: new_perm,
                otime: 0,
                ctime: now,
                sems,
                removed: false,
                ns_quota: None,
            }),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?
    };

    if key == IPC_PRIVATE {
        let mut table = SEM_TABLE.write();
        let ns_principal = ResourcePrincipal::ipc_namespace(ipc_ns_id);
        let ns_policy = QuotaPolicy::per_owner_only(SEM_MAX_ARRAYS as u64, false);
        SEM_NS_LEDGER
            .check_reserve(ns_principal, 1, ns_policy)
            .map_err(map_ipc_ns_ledger_err)?;
        let slot = table.free_slot(ipc_ns_id)?;
        let id = alloc_sysv_id(&NEXT_SEM_ID, &table.entries)?;
        let generation = NEXT_SEM_GEN
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| SyscallError::ENOSPC)?;
        let prepared_table = table.prepare_insert(ipc_ns_id, slot)?;
        let ns_quota = SEM_NS_LEDGER
            .try_reserve(ns_principal, 1, ns_policy)
            .map_err(map_ipc_ns_ledger_err)?;
        if let Some(inst) = Arc::get_mut(&mut arr) {
            inst.id = id;
            let inner = inst.inner.get_mut();
            inner.generation = generation;
            inner.perm.seq = id as u16;
            inner.ns_quota = Some(ns_quota);
        }
        table.install_and_insert_reserved(prepared_table, ipc_ns_id, slot, id, arr);
        return Ok(id);
    }

    let mut table = SEM_TABLE.write();
    let mut keys = SEM_KEYS.write();
    if key != IPC_PRIVATE {
        if let Some(&existing_id) = keys.get(&(ipc_ns_id, key)) {
            if create && excl {
                return Err(SyscallError::EEXIST);
            }
            if let Some(arr) = table.get(&existing_id) {
                let inner = arr.inner.lock();
                if nsems > 0 && (nsems as usize) > inner.sems.len() {
                    return Err(SyscallError::EINVAL);
                }
                let want_r = (mode_bits & 0o444) != 0;
                let want_w = (mode_bits & 0o222) != 0;
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    want_r,
                    want_w,
                    false,
                )?;
                return Ok(existing_id);
            }
        }
    }
    let ns_principal = ResourcePrincipal::ipc_namespace(ipc_ns_id);
    let ns_policy = QuotaPolicy::per_owner_only(SEM_MAX_ARRAYS as u64, false);
    SEM_NS_LEDGER
        .check_reserve(ns_principal, 1, ns_policy)
        .map_err(map_ipc_ns_ledger_err)?;
    let slot = table.free_slot(ipc_ns_id)?;
    let id = alloc_sysv_id(&NEXT_SEM_ID, &table.entries)?;
    let generation = NEXT_SEM_GEN
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| SyscallError::ENOSPC)?;
    let prepared_table = table.prepare_insert(ipc_ns_id, slot)?;
    let prepared_keys = if key != IPC_PRIVATE {
        keys.prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?
    } else {
        None
    };
    let ns_quota = SEM_NS_LEDGER
        .try_reserve(ns_principal, 1, ns_policy)
        .map_err(map_ipc_ns_ledger_err)?;
    if let Some(p) = prepared_keys {
        let _ = keys.install_prepared_deferred(p);
    }
    if key != IPC_PRIVATE {
        let _ = keys.insert_unique_reserved((ipc_ns_id, key), id);
    }
    if let Some(inst) = Arc::get_mut(&mut arr) {
        inst.id = id;
        let inner = inst.inner.get_mut();
        inner.generation = generation;
        inner.perm.seq = id as u16;
        inner.ns_quota = Some(ns_quota);
    }
    table.install_and_insert_reserved(prepared_table, ipc_ns_id, slot, id, arr);
    Ok(id)
}

/// Maximum number of `Sembuf` operations handled on the zero-alloc Tier-1
/// non-blocking fast path (`try_sem_op_batch_nonblock`).
pub const FAST_SEM_MAX_OPS: usize = 8;

/// Multi-operation (`1..=FAST_SEM_MAX_OPS`) uncontended fast path for
/// `semop`/`semtimedop` (zero heap allocation, atomic all-or-nothing simulation,
/// safe for Tier-1 dispatch).
/// Returns `None` if any operation would block, carries `SEM_UNDO`, or exceeds
/// `FAST_SEM_MAX_OPS`.
#[allow(clippy::too_many_arguments)]
pub fn try_sem_op_batch_nonblock(
    ipc_ns_id: u64,
    semid: i32,
    ops: &[Sembuf],
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Option<Result<(), SyscallError>> {
    if ops.is_empty() || ops.len() > FAST_SEM_MAX_OPS {
        return None;
    }
    let mut need_write = false;
    let mut need_read = false;
    for op in ops {
        if (op.sem_flg & (SEM_UNDO as i16)) != 0 {
            return None;
        }
        if op.sem_op == 0 {
            need_read = true;
        } else {
            need_write = true;
        }
    }
    let arr = match SEM_TABLE.read().get(&semid).cloned() {
        Some(a) => a,
        None => return Some(Err(SyscallError::EINVAL)),
    };
    let mut inner = arr.inner.lock();
    if inner.removed {
        return Some(Err(SyscallError::EIDRM));
    }
    if inner.ipc_ns_id != ipc_ns_id {
        return Some(Err(SyscallError::EINVAL));
    }
    if let Err(e) = check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        need_read,
        need_write,
        false,
    ) {
        return Some(Err(e));
    }
    let nsems = inner.sems.len();
    // Simulate all operations atomically on compact stack staging arrays so
    // duplicate `sem_num` entries see earlier deltas and a later failure/block
    // never mutates semaphore state.
    let mut staged_num = [0u16; FAST_SEM_MAX_OPS];
    let mut staged_val = [0i32; FAST_SEM_MAX_OPS];
    let mut staged_len = 0usize;
    for op in ops {
        let idx = op.sem_num as usize;
        if idx >= nsems {
            return Some(Err(SyscallError::EFBIG));
        }
        let slot_idx = staged_num[..staged_len]
            .iter()
            .position(|&n| n == op.sem_num);
        let cur = match slot_idx {
            Some(s) => staged_val[s],
            None => inner.sems.as_slice()[idx].val,
        };
        if op.sem_op == 0 {
            if cur != 0 {
                return if (op.sem_flg & (IPC_NOWAIT as i16)) != 0 {
                    Some(Err(SyscallError::EAGAIN))
                } else {
                    None
                };
            }
        } else {
            let next = cur.saturating_add(op.sem_op as i32);
            if next < 0 {
                return if (op.sem_flg & (IPC_NOWAIT as i16)) != 0 {
                    Some(Err(SyscallError::EAGAIN))
                } else {
                    None
                };
            }
            if next > SEM_VMX {
                return Some(Err(SyscallError::ERANGE));
            }
            match slot_idx {
                Some(s) => staged_val[s] = next,
                None => {
                    staged_num[staged_len] = op.sem_num;
                    staged_val[staged_len] = next;
                    staged_len += 1;
                }
            }
        }
    }
    for i in 0..staged_len {
        let s = &mut inner.sems.as_mut_slice()[staged_num[i] as usize];
        s.val = staged_val[i];
        s.pid = tgid as i32;
    }
    inner.otime = now_unix_sec();
    drop(inner);
    // Advance wake epoch unconditionally so a waiter racing between releasing
    // `arr.inner` and entering `wait_since` cannot miss a wakeup (`wake_all`
    // skips registry lookup when no waiters are registered).
    arr.wait_q.wake_all();
    Some(Ok(()))
}

/// Single-operation uncontended fast path for `semop`/`semtimedop` (zero 1 KiB
/// stack array init, zero blocking, safe for Tier-1 dispatch).
/// Returns `None` if the operation would block or requires `SEM_UNDO` handling.
#[allow(clippy::too_many_arguments)]
pub fn try_sem_op_single_nonblock(
    ipc_ns_id: u64,
    semid: i32,
    op: Sembuf,
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Option<Result<(), SyscallError>> {
    try_sem_op_batch_nonblock(
        ipc_ns_id,
        semid,
        core::slice::from_ref(&op),
        tgid,
        euid,
        egid,
        has_cap_ipc_owner,
    )
}

/// Called under the array lock. `staged` contains one net delta per
/// semaphore. Finish all fallible work before publishing any adjustment.
fn commit_sem_undo(
    tgid: usize,
    semid: i32,
    generation: u64,
    staged: &mut [(u16, i32)],
) -> Result<(), SyscallError> {
    let mut table = SEM_UNDO_TABLE.lock();
    let existing = table.get(&tgid);
    let mut new_keys = 0;
    for (num, delta) in staged.iter_mut() {
        let old = existing.and_then(|ledger| ledger.get(&(semid, generation, *num)));
        let next = old.copied().unwrap_or(0).saturating_add(*delta);
        if !(-SEM_VMX..=SEM_VMX).contains(&next) {
            return Err(SyscallError::ERANGE);
        }
        new_keys += usize::from(next != 0 && old.is_none());
        *delta = next;
    }

    if existing.is_none() {
        if new_keys == 0 {
            return Ok(());
        }
        let mut ledger = SemUndoLedger::new(HeapClass::CoreProcess);
        ledger
            .try_reserve(new_keys)
            .map_err(|_| SyscallError::ENOMEM)?;
        table.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        table
            .insert_unique_reserved(tgid, ledger)
            .map_err(|_| SyscallError::ENOMEM)?;
    } else if new_keys != 0 {
        table
            .get_mut(&tgid)
            .expect("existing ledger")
            .try_reserve(new_keys)
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    let ledger = table.get_mut(&tgid).expect("reserved ledger");
    for &(num, next) in staged.iter() {
        let key = (semid, generation, num);
        if next == 0 {
            // A later addition in this batch still needs the reservation.
            ledger.remove_retaining_capacity(&key);
        } else if let Some(value) = ledger.get_mut(&key) {
            *value = next;
        } else {
            ledger
                .insert_unique_reserved(key, next)
                .expect("reserved distinct undo key");
        }
    }
    if ledger.is_empty() {
        table.remove(&tgid);
    }
    SEM_UNDO_ACTIVE.store(!table.is_empty(), Ordering::Release);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn sem_timedop(
    ipc_ns_id: u64,
    semid: i32,
    ops: &[Sembuf],
    timeout_rel_ns: Option<u64>,
    tgid: usize,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<(), SyscallError> {
    if ops.is_empty() {
        return Err(SyscallError::EINVAL);
    }
    if ops.len() > SEM_MAX_OPS {
        return Err(SyscallError::E2BIG);
    }
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;

    let need_write = ops.iter().any(|op| op.sem_op != 0);
    let need_read = ops.iter().any(|op| op.sem_op == 0);
    let deadline_ns = timeout_rel_ns.map(|d| crate::time::monotonic_ns().saturating_add(d));

    const INLINE_OPS: usize = 32;
    let mut heap_touched: mm::AdmittedVec<(u16, i32)> =
        mm::AdmittedVec::new(mm::HeapClass::BlockingIo);
    let mut heap_staged_undo: mm::AdmittedVec<(u16, i32)> =
        mm::AdmittedVec::new(mm::HeapClass::BlockingIo);
    if ops.len() > INLINE_OPS {
        heap_touched
            .try_reserve_exact(ops.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        heap_staged_undo
            .try_reserve_exact(ops.len())
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    loop {
        let wait_epoch = arr.wait_q.wake_epoch();
        let mut block_info: Option<(usize, bool)> = None; // (sem_num, is_zero_wait)
        {
            let mut inner = arr.inner.lock();
            if inner.removed {
                return Err(SyscallError::EIDRM);
            }
            if inner.ipc_ns_id != ipc_ns_id {
                return Err(SyscallError::EINVAL);
            }
            check_ipc_dac(
                &inner.perm,
                euid,
                egid,
                has_cap_ipc_owner,
                need_read,
                need_write,
                false,
            )?;

            let nsems = inner.sems.len();
            // Simulate all operations atomically using ONLY touched semaphore
            // slots (bounded by `ops.len() <= SEM_MAX_OPS = 500`, never
            // allocating an `nsems`-sized 128 KiB buffer across blocking waits).
            let mut inline_touched: [(u16, i32); INLINE_OPS] = [(0, 0); INLINE_OPS];
            let mut touched_len = 0usize;
            heap_touched.clear_retaining_capacity();
            let mut can_apply = true;
            for op in ops {
                let idx = op.sem_num as usize;
                if idx >= nsems {
                    return Err(SyscallError::EFBIG);
                }
                let cur_val = if ops.len() <= INLINE_OPS {
                    if let Some(&(_, v)) = inline_touched[..touched_len]
                        .iter()
                        .find(|(num, _)| *num == op.sem_num)
                    {
                        v
                    } else {
                        let v = inner.sems.as_slice()[idx].val;
                        inline_touched[touched_len] = (op.sem_num, v);
                        touched_len += 1;
                        v
                    }
                } else if let Some(&(_, v)) = heap_touched
                    .as_slice()
                    .iter()
                    .find(|(num, _)| *num == op.sem_num)
                {
                    v
                } else {
                    let v = inner.sems.as_slice()[idx].val;
                    let _ = heap_touched.push_reserved((op.sem_num, v));
                    touched_len += 1;
                    v
                };

                if op.sem_op == 0 {
                    if cur_val != 0 {
                        if (op.sem_flg & (IPC_NOWAIT as i16)) != 0 {
                            return Err(SyscallError::EAGAIN);
                        }
                        can_apply = false;
                        block_info = Some((idx, true));
                        break;
                    }
                } else {
                    let next = cur_val.saturating_add(op.sem_op as i32);
                    if next < 0 {
                        if (op.sem_flg & (IPC_NOWAIT as i16)) != 0 {
                            return Err(SyscallError::EAGAIN);
                        }
                        can_apply = false;
                        block_info = Some((idx, false));
                        break;
                    }
                    if next > SEM_VMX {
                        return Err(SyscallError::ERANGE);
                    }
                    if ops.len() <= INLINE_OPS {
                        if let Some(slot) = inline_touched[..touched_len]
                            .iter_mut()
                            .find(|(num, _)| *num == op.sem_num)
                        {
                            slot.1 = next;
                        }
                    } else if let Some(slot) = heap_touched
                        .as_mut_slice()
                        .iter_mut()
                        .find(|(num, _)| *num == op.sem_num)
                    {
                        slot.1 = next;
                    }
                }
            }

            if can_apply {
                // Stage and validate ALL SEM_UNDO deltas atomically BEFORE
                // mutating SEM_UNDO_TABLE or semaphore values.
                let mut inline_undo: [(u16, i32); INLINE_OPS] = [(0, 0); INLINE_OPS];
                heap_staged_undo.clear_retaining_capacity();
                let mut staged_len = 0usize;
                for op in ops {
                    if (op.sem_flg & SEM_UNDO) != 0 && op.sem_op != 0 {
                        if ops.len() <= INLINE_OPS {
                            if let Some(slot) = inline_undo[..staged_len]
                                .iter_mut()
                                .find(|(num, _)| *num == op.sem_num)
                            {
                                slot.1 = slot.1.saturating_sub(op.sem_op as i32);
                            } else {
                                inline_undo[staged_len] = (op.sem_num, -(op.sem_op as i32));
                                staged_len += 1;
                            }
                        } else if let Some(slot) = heap_staged_undo
                            .as_mut_slice()
                            .iter_mut()
                            .find(|(num, _)| *num == op.sem_num)
                        {
                            slot.1 = slot.1.saturating_sub(op.sem_op as i32);
                        } else {
                            let _ =
                                heap_staged_undo.push_reserved((op.sem_num, -(op.sem_op as i32)));
                            staged_len += 1;
                        }
                    }
                }
                if staged_len > 0 {
                    let staged = if ops.len() <= INLINE_OPS {
                        &mut inline_undo[..staged_len]
                    } else {
                        heap_staged_undo.as_mut_slice()
                    };
                    commit_sem_undo(tgid, semid, inner.generation, staged)?;
                }

                let touched_slice: &[(u16, i32)] = if ops.len() <= INLINE_OPS {
                    &inline_touched[..touched_len]
                } else {
                    heap_touched.as_slice()
                };
                for &(sem_num, new_val) in touched_slice {
                    inner.sems.as_mut_slice()[sem_num as usize].val = new_val;
                }
                for op in ops {
                    if op.sem_op != 0 {
                        inner.sems.as_mut_slice()[op.sem_num as usize].pid = tgid as i32;
                    }
                }
                inner.otime = now_unix_sec();
                drop(inner);
                arr.wait_q.wake_all();
                return Ok(());
            }

            if let Some((idx, is_zero)) = block_info {
                if is_zero {
                    inner.sems.as_mut_slice()[idx].zcnt =
                        inner.sems.as_slice()[idx].zcnt.saturating_add(1);
                } else {
                    inner.sems.as_mut_slice()[idx].ncnt =
                        inner.sems.as_slice()[idx].ncnt.saturating_add(1);
                }
            }
        }

        // Compute remaining wait timeout
        let wait_timeout = if let Some(dl) = deadline_ns {
            let now = crate::time::monotonic_ns();
            if now >= dl {
                if let Some((idx, is_zero)) = block_info {
                    let mut inner = arr.inner.lock();
                    if idx < inner.sems.len() {
                        if is_zero {
                            inner.sems.as_mut_slice()[idx].zcnt =
                                inner.sems.as_slice()[idx].zcnt.saturating_sub(1);
                        } else {
                            inner.sems.as_mut_slice()[idx].ncnt =
                                inner.sems.as_slice()[idx].ncnt.saturating_sub(1);
                        }
                    }
                }
                return Err(SyscallError::EAGAIN);
            }
            Some(dl - now)
        } else {
            None
        };

        if let Some(pid) = crate::process::current_pid() {
            if crate::process::wait_should_abort(pid) || crate::signal::has_deliverable_signal(pid)
            {
                if let Some((idx, is_zero)) = block_info {
                    let mut inner = arr.inner.lock();
                    if idx < inner.sems.len() {
                        if is_zero {
                            inner.sems.as_mut_slice()[idx].zcnt =
                                inner.sems.as_slice()[idx].zcnt.saturating_sub(1);
                        } else {
                            inner.sems.as_mut_slice()[idx].ncnt =
                                inner.sems.as_slice()[idx].ncnt.saturating_sub(1);
                        }
                    }
                }
                return Err(SyscallError::EINTR);
            }
        }

        let _ = arr.wait_q.wait_since(wait_epoch, wait_timeout);

        if let Some((idx, is_zero)) = block_info {
            let mut inner = arr.inner.lock();
            if idx < inner.sems.len() {
                if is_zero {
                    inner.sems.as_mut_slice()[idx].zcnt =
                        inner.sems.as_slice()[idx].zcnt.saturating_sub(1);
                } else {
                    inner.sems.as_mut_slice()[idx].ncnt =
                        inner.sems.as_slice()[idx].ncnt.saturating_sub(1);
                }
            }
        }
    }
}

/// Apply and clear all `SEM_UNDO` adjustments when a thread group exits.
#[inline]
pub fn exit_sem_undo(tgid: usize) {
    if !SEM_UNDO_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    exit_sem_undo_slow(tgid);
}

#[inline(never)]
fn exit_sem_undo_slow(tgid: usize) {
    let entries = {
        let mut table = SEM_UNDO_TABLE.lock();
        let Some(entries) = table.remove(&tgid) else {
            return;
        };
        SEM_UNDO_ACTIVE.store(!table.is_empty(), Ordering::Release);
        entries
    };
    // No ledger lock while acquiring array locks or waking waiters.
    for (&(semid, generation, sem_num), &adj) in entries.iter() {
        let array = SEM_TABLE.read().get(&semid).cloned();
        if let Some(arr) = array {
            let woke = {
                let mut inner = arr.inner.lock();
                if !inner.removed
                    && inner.generation == generation
                    && (sem_num as usize) < inner.sems.len()
                {
                    let s = &mut inner.sems.as_mut_slice()[sem_num as usize];
                    s.val = s.val.saturating_add(adj).clamp(0, SEM_VMX);
                    true
                } else {
                    false
                }
            };
            if woke {
                arr.wait_q.wake_all();
            }
        }
    }
}

fn clear_sem_undo_entries(semid: i32, generation: u64, sem_num_filter: Option<u16>) {
    if !SEM_UNDO_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut table = SEM_UNDO_TABLE.lock();
    for ledger in table.values_mut() {
        ledger.retain(|&(sid, gen, num), _| {
            sid != semid || gen != generation || sem_num_filter.is_some_and(|f| f != num)
        });
    }
    table.retain(|_, ledger| !ledger.is_empty());
    SEM_UNDO_ACTIVE.store(!table.is_empty(), Ordering::Release);
}

pub fn sem_ctl_stat(
    ipc_ns_id: u64,
    semid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<SemidDs, SyscallError> {
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let inner = arr.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id || inner.removed {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        true,
        false,
        false,
    )?;
    Ok(SemidDs {
        sem_perm: inner.perm,
        sem_otime: inner.otime,
        _unused1: 0,
        sem_ctime: inner.ctime,
        _unused2: 0,
        sem_nsems: inner.sems.len() as u64,
        _unused3: 0,
        _unused4: 0,
    })
}

pub fn sem_ctl_set(
    ipc_ns_id: u64,
    semid: i32,
    ds: &SemidDs,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let mut inner = arr.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id || inner.removed {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_owner(&inner.perm, euid, has_cap_sys_admin)?;
    inner.perm.uid = ds.sem_perm.uid;
    inner.perm.gid = ds.sem_perm.gid;
    inner.perm.mode = (inner.perm.mode & !0o777) | (ds.sem_perm.mode & 0o777);
    inner.ctime = now_unix_sec();
    Ok(())
}

pub fn sem_ctl_rmid(
    ipc_ns_id: u64,
    semid: i32,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let (arr, arr_gen, recycle_ok) = {
        let mut table = SEM_TABLE.write();
        let (arr_key, arr_gen, cap_ok) = {
            let arr_ref = table.get(&semid).ok_or(SyscallError::EINVAL)?;
            let mut inner = arr_ref.inner.lock();
            if inner.ipc_ns_id != ipc_ns_id {
                return Err(SyscallError::EINVAL);
            }
            check_ipc_owner(&inner.perm, euid, has_cap_sys_admin)?;
            let k = inner.perm.key;
            let gen = inner.generation;
            inner.removed = true;
            let small_cap = inner.sems.capacity() <= 8;
            (k, gen, small_cap)
        };
        if arr_key != IPC_PRIVATE {
            let mut keys = SEM_KEYS.write();
            if keys.get(&(ipc_ns_id, arr_key)) == Some(&semid) {
                keys.remove_retaining_capacity(&(ipc_ns_id, arr_key));
            }
        }
        let arr = table
            .remove_retaining_capacity(&semid)
            .ok_or(SyscallError::EINVAL)?;
        let _ = arr.inner.lock().ns_quota.take();
        (arr, arr_gen, cap_ok)
    };
    if Arc::strong_count(&arr) > 1 {
        arr.wait_q.wake_all();
    } else if recycle_ok && !SEM_UNDO_ACTIVE.load(Ordering::Acquire) {
        recycle_or_drop_sysv(&SEM_RECYCLE_POOL, arr);
        return Ok(());
    }
    clear_sem_undo_entries(semid, arr_gen, None);
    Ok(())
}

pub fn sem_ctl_single(
    ipc_ns_id: u64,
    semid: i32,
    semnum: i32,
    cmd: i32,
    setval: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<usize, SyscallError> {
    if semnum < 0 {
        return Err(SyscallError::EINVAL);
    }
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let (res, wake) = {
        let mut inner = arr.inner.lock();
        if inner.ipc_ns_id != ipc_ns_id || inner.removed {
            return Err(SyscallError::EINVAL);
        }
        let idx = semnum as usize;
        if idx >= inner.sems.len() {
            return Err(SyscallError::EINVAL);
        }
        match cmd {
            GETVAL => {
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    true,
                    false,
                    false,
                )?;
                (inner.sems.as_slice()[idx].val as usize, false)
            }
            GETPID => {
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    true,
                    false,
                    false,
                )?;
                (inner.sems.as_slice()[idx].pid as usize, false)
            }
            GETNCNT => {
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    true,
                    false,
                    false,
                )?;
                (inner.sems.as_slice()[idx].ncnt as usize, false)
            }
            GETZCNT => {
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    true,
                    false,
                    false,
                )?;
                (inner.sems.as_slice()[idx].zcnt as usize, false)
            }
            SETVAL => {
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    false,
                    true,
                    false,
                )?;
                if !(0..=SEM_VMX).contains(&setval) {
                    return Err(SyscallError::ERANGE);
                }
                clear_sem_undo_entries(semid, inner.generation, Some(semnum as u16));
                inner.sems.as_mut_slice()[idx].val = setval;
                inner.sems.as_mut_slice()[idx].pid = pid;
                inner.ctime = now_unix_sec();
                (0, true)
            }
            _ => return Err(SyscallError::EINVAL),
        }
    };
    if wake {
        arr.wait_q.wake_all();
    }
    Ok(res)
}

pub fn sem_ctl_getall(
    ipc_ns_id: u64,
    semid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<AdmittedVec<u16>, SyscallError> {
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let inner = arr.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id || inner.removed {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        true,
        false,
        false,
    )?;
    let mut out: AdmittedVec<u16> = AdmittedVec::new(HeapClass::CoreProcess);
    out.try_reserve(inner.sems.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for s in inner.sems.as_slice() {
        out.try_push(s.val as u16)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(out)
}

pub fn sem_ctl_setall(
    ipc_ns_id: u64,
    semid: i32,
    vals: &[u16],
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<(), SyscallError> {
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    {
        let mut inner = arr.inner.lock();
        if inner.ipc_ns_id != ipc_ns_id || inner.removed {
            return Err(SyscallError::EINVAL);
        }
        check_ipc_dac(
            &inner.perm,
            euid,
            egid,
            has_cap_ipc_owner,
            false,
            true,
            false,
        )?;
        if vals.len() != inner.sems.len() {
            return Err(SyscallError::EINVAL);
        }
        for &v in vals {
            if (v as i32) > SEM_VMX {
                return Err(SyscallError::ERANGE);
            }
        }
        clear_sem_undo_entries(semid, inner.generation, None);
        for (s, &v) in inner.sems.as_mut_slice().iter_mut().zip(vals.iter()) {
            s.val = v as i32;
            s.pid = pid;
        }
        inner.ctime = now_unix_sec();
    }
    arr.wait_q.wake_all();
    Ok(())
}

pub fn sem_nsems(ipc_ns_id: u64, semid: i32) -> Result<usize, SyscallError> {
    let arr = SEM_TABLE
        .read()
        .get(&semid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let inner = arr.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id || inner.removed {
        return Err(SyscallError::EINVAL);
    }
    Ok(inner.sems.len())
}

pub fn sem_info(ipc_ns_id: u64, stats: bool) -> (usize, SemInfo) {
    let table = SEM_TABLE.read();
    let mut max_index = 0;
    let (used_arrays, total_sems) = if stats {
        let mut arrays = 0i32;
        let mut sems = 0i32;
        for entry in table.in_namespace(ipc_ns_id) {
            let inner = entry.object.inner.lock();
            if !inner.removed {
                max_index = max_index.max(entry.slot);
                arrays = arrays.saturating_add(1);
                sems = sems.saturating_add(inner.sems.len() as i32);
            }
        }
        (arrays, sems)
    } else {
        max_index = table.max_index(ipc_ns_id);
        (
            SEM_MAX_ARRAYS as i32,
            (SEM_MAX_ARRAYS * SEM_MAX_NSEMS) as i32,
        )
    };
    const SEM_USZ: i32 = 20;
    let info = SemInfo {
        semmap: SEM_MAX_NSEMS as i32,
        semmni: SEM_MAX_ARRAYS as i32,
        semmns: (SEM_MAX_ARRAYS * SEM_MAX_NSEMS) as i32,
        semmnu: used_arrays,
        semmsl: SEM_MAX_NSEMS as i32,
        semopm: SEM_MAX_OPS as i32,
        semume: SEM_MAX_OPS as i32,
        semusz: if stats { used_arrays } else { SEM_USZ },
        semvmx: SEM_VMX,
        semaem: if stats { total_sems } else { SEM_VMX },
    };
    (max_index, info)
}

// ============================================================================
// 3. SysV Message Queues (`msgget`, `msgsnd`, `msgrcv`, `msgctl`)
// ============================================================================

/// Inline small payload buffer (`<= 128` bytes) avoiding heap allocations and
/// tail zeroing on hot SysV `msgsnd`/`msgrcv` and POSIX `mq_timedsend`/`mq_timedreceive`.
pub const INLINE_IPC_PAYLOAD_CAP: usize = 128;

pub enum SmallIpcPayload {
    Inline {
        len: u16,
        buf: [core::mem::MaybeUninit<u8>; INLINE_IPC_PAYLOAD_CAP],
    },
    Heap(AdmittedVec<u8>),
}

impl SmallIpcPayload {
    #[inline]
    pub fn try_from_slice(src: &[u8]) -> Result<Self, SyscallError> {
        if src.len() <= INLINE_IPC_PAYLOAD_CAP {
            let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); INLINE_IPC_PAYLOAD_CAP];
            // SAFETY: copying `src.len() <= INLINE_IPC_PAYLOAD_CAP` initialized bytes into `buf`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    buf.as_mut_ptr().cast::<u8>(),
                    src.len(),
                );
            }
            Ok(Self::Inline {
                len: src.len() as u16,
                buf,
            })
        } else {
            let mut data = AdmittedVec::try_zeroed(HeapClass::CoreProcess, src.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            data.as_mut_slice().copy_from_slice(src);
            Ok(Self::Heap(data))
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => {
                // SAFETY: `try_from_slice` initialized the first `*len` bytes.
                unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), *len as usize) }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }
}

// Leave the original slot in the queue while usercopy runs unlocked. Other
// receivers skip claims, and a concurrent send or receive can move the slot
// without invalidating its token. Rollback never allocates or reorders data.
enum MessageSlot {
    Ready(SmallIpcPayload),
    Claimed(u64),
}

impl MessageSlot {
    fn ready(&self) -> Option<&SmallIpcPayload> {
        match self {
            Self::Ready(data) => Some(data),
            Self::Claimed(_) => None,
        }
    }

    fn claim(&mut self, token: u64) -> SmallIpcPayload {
        match core::mem::replace(self, Self::Claimed(token)) {
            Self::Ready(data) => data,
            Self::Claimed(_) => unreachable!("claim selected under the queue lock"),
        }
    }

    fn is_claim(&self, token: u64) -> bool {
        matches!(self, Self::Claimed(id) if *id == token)
    }
}

struct SysvMsg {
    mtype: i64,
    data: MessageSlot,
}

struct MsgQueueInner {
    ipc_ns_id: u64,
    perm: IpcPerm,
    stime: i64,
    rtime: i64,
    ctime: i64,
    cbytes: usize,
    qbytes: usize,
    lspid: i32,
    lrpid: i32,
    msgs: AdmittedVec<SysvMsg>,
    claim_seq: u64,
    removed: bool,
    ns_quota: Option<LedgerGuard<'static>>,
}

pub struct SysvMsgQueue {
    pub id: i32,
    rx_wait: net::WaitQueue,
    tx_wait: net::WaitQueue,
    inner: Mutex<MsgQueueInner>,
    _arc_charge: HeapCharge,
}

static NEXT_MSG_ID: AtomicU64 = AtomicU64::new(1);
static MSG_TABLE: RwLock<SysvTable<SysvMsgQueue, { MSG_MAX_QUEUES.div_ceil(64) }>> =
    RwLock::new(SysvTable::new());
static MSG_KEYS: RwLock<AdmittedMap<(u64, i32), i32>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

pub(crate) fn msg_id_at(ipc_ns_id: u64, index: i32) -> Result<i32, SyscallError> {
    MSG_TABLE.read().id_at(ipc_ns_id, index)
}

pub fn msg_get(
    ipc_ns_id: u64,
    key: i32,
    msgflg: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<i32, SyscallError> {
    let create = (msgflg & IPC_CREAT) != 0;
    let excl = (msgflg & IPC_EXCL) != 0;
    let mode_bits = (msgflg as u32) & 0o777;

    if key != IPC_PRIVATE {
        let table = MSG_TABLE.read();
        let keys = MSG_KEYS.read();
        if let Some(&id) = keys.get(&(ipc_ns_id, key)) {
            if create && excl {
                return Err(SyscallError::EEXIST);
            }
            let q = table.get(&id).cloned().ok_or(SyscallError::ENOENT)?;
            let inner = q.inner.lock();
            let want_r = (mode_bits & 0o444) != 0;
            let want_w = (mode_bits & 0o222) != 0;
            check_ipc_dac(
                &inner.perm,
                euid,
                egid,
                has_cap_ipc_owner,
                want_r,
                want_w,
                false,
            )?;
            return Ok(id);
        }
        if !create {
            return Err(SyscallError::ENOENT);
        }
    }

    let now = now_unix_sec();
    let new_perm = IpcPerm {
        key,
        uid: euid,
        gid: egid,
        cuid: euid,
        cgid: egid,
        mode: mode_bits,
        seq: 0,
        ..Default::default()
    };
    let mut q = if let Some(mut reused) = try_pop_recycled_sysv(&MSG_RECYCLE_POOL) {
        if let Some(inst) = Arc::get_mut(&mut reused) {
            inst.id = 0;
            let inner = inst.inner.get_mut();
            inner.ipc_ns_id = ipc_ns_id;
            inner.perm = new_perm;
            inner.stime = 0;
            inner.rtime = 0;
            inner.ctime = now;
            inner.cbytes = 0;
            inner.qbytes = MSG_DEFAULT_QBYTES;
            inner.lspid = 0;
            inner.lrpid = 0;
            inner.claim_seq = 0;
            inner.removed = false;
            inner.ns_quota = None;
            reused
        } else {
            drop(reused);
            return Err(SyscallError::ENOMEM);
        }
    } else {
        let bytes = arc_charge_bytes::<SysvMsgQueue>().map_err(|_| SyscallError::ENOMEM)?;
        let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
            .map_err(|_| SyscallError::ENOMEM)?
            .commit()
            .map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(SysvMsgQueue {
            id: 0,
            rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
            tx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
            inner: Mutex::new(MsgQueueInner {
                ipc_ns_id,
                perm: new_perm,
                stime: 0,
                rtime: 0,
                ctime: now,
                cbytes: 0,
                qbytes: MSG_DEFAULT_QBYTES,
                lspid: 0,
                lrpid: 0,
                msgs: AdmittedVec::new(HeapClass::CoreProcess),
                claim_seq: 0,
                removed: false,
                ns_quota: None,
            }),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?
    };

    if key == IPC_PRIVATE {
        let mut table = MSG_TABLE.write();
        let ns_principal = ResourcePrincipal::ipc_namespace(ipc_ns_id);
        let ns_policy = QuotaPolicy::per_owner_only(MSG_MAX_QUEUES as u64, false);
        MSG_NS_LEDGER
            .check_reserve(ns_principal, 1, ns_policy)
            .map_err(map_ipc_ns_ledger_err)?;
        let slot = table.free_slot(ipc_ns_id)?;
        let id = alloc_sysv_id(&NEXT_MSG_ID, &table.entries)?;
        let prepared_table = table.prepare_insert(ipc_ns_id, slot)?;
        let ns_quota = MSG_NS_LEDGER
            .try_reserve(ns_principal, 1, ns_policy)
            .map_err(map_ipc_ns_ledger_err)?;
        if let Some(inst) = Arc::get_mut(&mut q) {
            inst.id = id;
            let inner = inst.inner.get_mut();
            inner.perm.seq = id as u16;
            inner.ns_quota = Some(ns_quota);
        }
        table.install_and_insert_reserved(prepared_table, ipc_ns_id, slot, id, q);
        return Ok(id);
    }

    let mut table = MSG_TABLE.write();
    let mut keys = MSG_KEYS.write();
    if key != IPC_PRIVATE {
        if let Some(&existing_id) = keys.get(&(ipc_ns_id, key)) {
            if create && excl {
                return Err(SyscallError::EEXIST);
            }
            if let Some(existing_q) = table.get(&existing_id) {
                let inner = existing_q.inner.lock();
                let want_r = (mode_bits & 0o444) != 0;
                let want_w = (mode_bits & 0o222) != 0;
                check_ipc_dac(
                    &inner.perm,
                    euid,
                    egid,
                    has_cap_ipc_owner,
                    want_r,
                    want_w,
                    false,
                )?;
                return Ok(existing_id);
            }
        }
    }
    let ns_principal = ResourcePrincipal::ipc_namespace(ipc_ns_id);
    let ns_policy = QuotaPolicy::per_owner_only(MSG_MAX_QUEUES as u64, false);
    MSG_NS_LEDGER
        .check_reserve(ns_principal, 1, ns_policy)
        .map_err(map_ipc_ns_ledger_err)?;
    let slot = table.free_slot(ipc_ns_id)?;
    let id = alloc_sysv_id(&NEXT_MSG_ID, &table.entries)?;
    let prepared_table = table.prepare_insert(ipc_ns_id, slot)?;
    let prepared_keys = if key != IPC_PRIVATE {
        keys.prepare_capacity_for(1)
            .map_err(|_| SyscallError::ENOMEM)?
    } else {
        None
    };
    let ns_quota = MSG_NS_LEDGER
        .try_reserve(ns_principal, 1, ns_policy)
        .map_err(map_ipc_ns_ledger_err)?;
    if let Some(p) = prepared_keys {
        let _ = keys.install_prepared_deferred(p);
    }
    if key != IPC_PRIVATE {
        let _ = keys.insert_unique_reserved((ipc_ns_id, key), id);
    }
    if let Some(inst) = Arc::get_mut(&mut q) {
        inst.id = id;
        let inner = inst.inner.get_mut();
        inner.perm.seq = id as u16;
        inner.ns_quota = Some(ns_quota);
    }
    table.install_and_insert_reserved(prepared_table, ipc_ns_id, slot, id, q);
    Ok(id)
}

/// Non-blocking fast path for `msgsnd(69)` (returns `None` if queue is full and blocking).
#[allow(clippy::too_many_arguments)]
pub fn try_msg_send_nonblock(
    ipc_ns_id: u64,
    msqid: i32,
    mtype: i64,
    payload: &[u8],
    msgflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Option<Result<(), SyscallError>> {
    if mtype <= 0 || payload.len() > MSG_MAX_SIZE {
        return Some(Err(SyscallError::EINVAL));
    }
    let q = match MSG_TABLE.read().get(&msqid).cloned() {
        Some(q) => q,
        None => return Some(Err(SyscallError::EINVAL)),
    };
    let nowait = (msgflg & IPC_NOWAIT) != 0;
    let data = match SmallIpcPayload::try_from_slice(payload) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    let mut inner = q.inner.lock();
    if inner.removed {
        return Some(Err(SyscallError::EIDRM));
    }
    if inner.ipc_ns_id != ipc_ns_id {
        return Some(Err(SyscallError::EINVAL));
    }
    if let Err(e) = check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        false,
        true,
        false,
    ) {
        return Some(Err(e));
    }
    let fits =
        inner.cbytes.saturating_add(payload.len()) <= inner.qbytes && inner.msgs.len() < 1024;
    if !fits {
        return if nowait {
            Some(Err(SyscallError::EAGAIN))
        } else {
            None
        };
    }
    if inner
        .msgs
        .try_push(SysvMsg {
            mtype,
            data: MessageSlot::Ready(data),
        })
        .is_err()
    {
        return Some(Err(SyscallError::ENOMEM));
    }
    inner.cbytes = inner.cbytes.saturating_add(payload.len());
    inner.stime = now_unix_sec();
    inner.lspid = pid;
    drop(inner);
    // A peer may have checked the predicate but not yet registered.
    // Always advance the epoch. The hook checks for registered waiters.
    q.rx_wait.wake_all();
    Some(Ok(()))
}

#[allow(clippy::too_many_arguments)]
pub fn msg_send(
    ipc_ns_id: u64,
    msqid: i32,
    mtype: i64,
    payload: &[u8],
    msgflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<(), SyscallError> {
    if mtype <= 0 || payload.len() > MSG_MAX_SIZE {
        return Err(SyscallError::EINVAL);
    }
    let q = MSG_TABLE
        .read()
        .get(&msqid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let nowait = (msgflg & IPC_NOWAIT) != 0;

    let data = SmallIpcPayload::try_from_slice(payload)?;
    let mut pending_msg = Some(SysvMsg {
        mtype,
        data: MessageSlot::Ready(data),
    });

    loop {
        let wait_epoch = q.tx_wait.wake_epoch();
        {
            let mut inner = q.inner.lock();
            if inner.removed {
                return Err(SyscallError::EIDRM);
            }
            if inner.ipc_ns_id != ipc_ns_id {
                return Err(SyscallError::EINVAL);
            }
            check_ipc_dac(
                &inner.perm,
                euid,
                egid,
                has_cap_ipc_owner,
                false,
                true,
                false,
            )?;
            let fits = inner.cbytes.saturating_add(payload.len()) <= inner.qbytes
                && inner.msgs.len() < 1024;
            if fits {
                let msg = pending_msg.take().ok_or(SyscallError::EINVAL)?;
                inner.msgs.try_push(msg).map_err(|_| SyscallError::ENOMEM)?;
                inner.cbytes = inner.cbytes.saturating_add(payload.len());
                inner.stime = now_unix_sec();
                inner.lspid = pid;
                drop(inner);
                q.rx_wait.wake_all();
                return Ok(());
            }
        }
        if nowait {
            return Err(SyscallError::EAGAIN);
        }
        if let Some(cur_pid) = crate::process::current_pid() {
            if crate::process::wait_should_abort(cur_pid)
                || crate::signal::has_deliverable_signal(cur_pid)
            {
                return Err(SyscallError::EINTR);
            }
        }
        let _ = q.tx_wait.wait_since(wait_epoch, None);
    }
}

impl MsgQueueInner {
    fn select(&self, msgtyp: i64, flags: i32) -> Option<usize> {
        let mut ready = self
            .msgs
            .iter()
            .enumerate()
            .filter(|(_, msg)| msg.data.ready().is_some());
        let selected = if flags & MSG_COPY != 0 {
            ready.nth(msgtyp as usize)
        } else if msgtyp == 0 {
            ready.next()
        } else if msgtyp > 0 {
            let except = flags & MSG_EXCEPT != 0;
            ready.find(|(_, m)| (m.mtype == msgtyp) != except)
        } else {
            ready
                .filter(|(_, m)| m.mtype <= msgtyp.saturating_neg())
                .min_by_key(|(_, m)| m.mtype)
        };
        selected.map(|(idx, _)| idx)
    }
}

/// The full payload stays owned by this claim even for a truncated MSG_NOERROR
/// copy. An unsuccessful copy restores the original message, including its tail.
pub(crate) struct SysvReceive {
    queue: Arc<SysvMsgQueue>,
    token: Option<u64>,
    pid: i32,
    pub(crate) mtype: i64,
    data: Option<SmallIpcPayload>,
    copy_len: usize,
}

impl SysvReceive {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.data.as_ref().unwrap().as_slice()[..self.copy_len]
    }

    pub(crate) fn commit(mut self) -> SmallIpcPayload {
        let data = self.data.take().unwrap();
        if let Some(token) = self.token {
            let mut inner = self.queue.inner.lock();
            let idx = inner
                .msgs
                .iter()
                .position(|msg| msg.data.is_claim(token))
                .expect("pinned SysV queue lost a receive claim");
            inner.msgs.remove_retaining_capacity(idx);
            inner.cbytes -= data.len();
            inner.rtime = now_unix_sec();
            inner.lrpid = self.pid;
            drop(inner);
            self.queue.tx_wait.wake_all();
        }
        data
    }

    fn into_payload(self) -> Result<(i64, SmallIpcPayload), SyscallError> {
        let mtype = self.mtype;
        let truncated = if self.copy_len < self.data.as_ref().unwrap().len() {
            Some(SmallIpcPayload::try_from_slice(self.bytes())?)
        } else {
            None
        };
        let full = self.commit();
        Ok((mtype, truncated.unwrap_or(full)))
    }
}

impl Drop for SysvReceive {
    fn drop(&mut self) {
        let (Some(token), Some(data)) = (self.token, self.data.take()) else {
            return;
        };
        let mut inner = self.queue.inner.lock();
        let msg = inner
            .msgs
            .iter_mut()
            .find(|msg| msg.data.is_claim(token))
            .expect("pinned SysV queue lost a receive claim");
        msg.data = MessageSlot::Ready(data);
        drop(inner);
        self.queue.rx_wait.wake_all();
    }
}

/// None asks a fast caller to retry on the blocking path. MSG_COPY only
/// snapshots data and never changes the queue or either wait epoch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn claim_msg(
    ipc_ns_id: u64,
    msqid: i32,
    max_sz: usize,
    msgtyp: i64,
    msgflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
    wait: bool,
) -> Result<Option<SysvReceive>, SyscallError> {
    let q = MSG_TABLE
        .read()
        .get(&msqid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let nowait = msgflg & IPC_NOWAIT != 0;
    let copy = msgflg & MSG_COPY != 0;
    if copy && (!nowait || msgflg & MSG_EXCEPT != 0 || msgtyp < 0) {
        return Err(SyscallError::EINVAL);
    }
    loop {
        let epoch = q.rx_wait.wake_epoch();
        {
            let mut inner = q.inner.lock();
            if inner.removed {
                return Err(SyscallError::EIDRM);
            }
            if inner.ipc_ns_id != ipc_ns_id {
                return Err(SyscallError::EINVAL);
            }
            check_ipc_dac(
                &inner.perm,
                euid,
                egid,
                has_cap_ipc_owner,
                true,
                false,
                false,
            )?;
            if let Some(idx) = inner.select(msgtyp, msgflg) {
                let msg = &inner.msgs.as_slice()[idx];
                let mtype = msg.mtype;
                let src = msg.data.ready().unwrap().as_slice();
                if src.len() > max_sz && msgflg & MSG_NOERROR == 0 {
                    return Err(SyscallError::E2BIG);
                }
                let copy_len = src.len().min(max_sz);
                let (token, data) = if copy {
                    (None, SmallIpcPayload::try_from_slice(&src[..copy_len])?)
                } else {
                    let token = inner.claim_seq.checked_add(1).ok_or(SyscallError::EAGAIN)?;
                    inner.claim_seq = token;
                    (
                        Some(token),
                        inner.msgs.as_mut_slice()[idx].data.claim(token),
                    )
                };
                drop(inner);
                return Ok(Some(SysvReceive {
                    queue: q,
                    token,
                    pid,
                    mtype,
                    data: Some(data),
                    copy_len,
                }));
            }
        }
        if nowait {
            return Err(SyscallError::ENOMSG);
        }
        if !wait {
            return Ok(None);
        }
        if let Some(cur_pid) = crate::process::current_pid() {
            if crate::process::wait_should_abort(cur_pid)
                || crate::signal::has_deliverable_signal(cur_pid)
            {
                return Err(SyscallError::EINTR);
            }
        }
        let _ = q.rx_wait.wait_since(epoch, None);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn try_msg_recv_nonblock_into(
    ipc_ns_id: u64,
    msqid: i32,
    dst: &mut [core::mem::MaybeUninit<u8>],
    max_sz: usize,
    msgtyp: i64,
    msgflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Option<Result<(i64, usize), SyscallError>> {
    let claim = match claim_msg(
        ipc_ns_id,
        msqid,
        max_sz,
        msgtyp,
        msgflg,
        pid,
        euid,
        egid,
        has_cap_ipc_owner,
        false,
    )
    .transpose()?
    {
        Ok(c) => c,
        Err(e) => return Some(Err(e)),
    };
    let n = claim.bytes().len();
    if n > dst.len() {
        return None;
    }
    for (out, byte) in dst.iter_mut().zip(claim.bytes()) {
        out.write(*byte);
    }
    let mtype = claim.mtype;
    claim.commit();
    Some(Ok((mtype, n)))
}

#[allow(clippy::too_many_arguments)]
pub fn try_msg_recv_nonblock(
    ipc_ns_id: u64,
    msqid: i32,
    max_sz: usize,
    msgtyp: i64,
    msgflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Option<Result<(i64, SmallIpcPayload), SyscallError>> {
    claim_msg(
        ipc_ns_id,
        msqid,
        max_sz,
        msgtyp,
        msgflg,
        pid,
        euid,
        egid,
        has_cap_ipc_owner,
        false,
    )
    .transpose()
    .map(|result| result.and_then(SysvReceive::into_payload))
}

#[allow(clippy::too_many_arguments)]
pub fn msg_recv(
    ipc_ns_id: u64,
    msqid: i32,
    max_sz: usize,
    msgtyp: i64,
    msgflg: i32,
    pid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<(i64, SmallIpcPayload), SyscallError> {
    claim_msg(
        ipc_ns_id,
        msqid,
        max_sz,
        msgtyp,
        msgflg,
        pid,
        euid,
        egid,
        has_cap_ipc_owner,
        true,
    )?
    .expect("blocking receive does not defer")
    .into_payload()
}

pub fn msg_ctl_stat(
    ipc_ns_id: u64,
    msqid: i32,
    euid: u32,
    egid: u32,
    has_cap_ipc_owner: bool,
) -> Result<MsqidDs, SyscallError> {
    let table = MSG_TABLE.read();
    let q = table.get(&msqid).ok_or(SyscallError::EINVAL)?;
    let inner = q.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id || inner.removed {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_dac(
        &inner.perm,
        euid,
        egid,
        has_cap_ipc_owner,
        true,
        false,
        false,
    )?;
    Ok(MsqidDs {
        msg_perm: inner.perm,
        msg_stime: inner.stime,
        msg_rtime: inner.rtime,
        msg_ctime: inner.ctime,
        msg_cbytes: inner.cbytes as u64,
        msg_qnum: inner.msgs.len() as u64,
        msg_qbytes: inner.qbytes as u64,
        msg_lspid: inner.lspid,
        msg_lrpid: inner.lrpid,
        _unused4: 0,
        _unused5: 0,
    })
}

pub fn msg_ctl_set(
    ipc_ns_id: u64,
    msqid: i32,
    ds: &MsqidDs,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let q = MSG_TABLE
        .read()
        .get(&msqid)
        .cloned()
        .ok_or(SyscallError::EINVAL)?;
    let mut inner = q.inner.lock();
    if inner.ipc_ns_id != ipc_ns_id || inner.removed {
        return Err(SyscallError::EINVAL);
    }
    check_ipc_owner(&inner.perm, euid, has_cap_sys_admin)?;
    let new_qbytes = ds.msg_qbytes as usize;
    if new_qbytes > MSG_DEFAULT_QBYTES && !has_cap_sys_admin {
        return Err(SyscallError::EPERM);
    }
    if new_qbytes > MSG_HARD_QBYTES {
        return Err(SyscallError::EINVAL);
    }
    inner.perm.uid = ds.msg_perm.uid;
    inner.perm.gid = ds.msg_perm.gid;
    inner.perm.mode = (inner.perm.mode & !0o777) | (ds.msg_perm.mode & 0o777);
    inner.qbytes = new_qbytes;
    inner.ctime = now_unix_sec();
    drop(inner);
    q.tx_wait.wake_all();
    Ok(())
}

pub fn msg_ctl_rmid(
    ipc_ns_id: u64,
    msqid: i32,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let (q, recycle_ok) = {
        let mut table = MSG_TABLE.write();
        let (q_key, empty_ok) = {
            let q_ref = table.get(&msqid).ok_or(SyscallError::EINVAL)?;
            let mut inner = q_ref.inner.lock();
            if inner.ipc_ns_id != ipc_ns_id {
                return Err(SyscallError::EINVAL);
            }
            check_ipc_owner(&inner.perm, euid, has_cap_sys_admin)?;
            let k = inner.perm.key;
            inner.removed = true;
            let ok = inner.msgs.is_empty() && inner.msgs.capacity() == 0;
            (k, ok)
        };
        if q_key != IPC_PRIVATE {
            let mut keys = MSG_KEYS.write();
            if keys.get(&(ipc_ns_id, q_key)) == Some(&msqid) {
                keys.remove_retaining_capacity(&(ipc_ns_id, q_key));
            }
        }
        let q = table
            .remove_retaining_capacity(&msqid)
            .ok_or(SyscallError::EINVAL)?;
        let _ = q.inner.lock().ns_quota.take();
        (q, empty_ok)
    };
    if Arc::strong_count(&q) > 1 {
        q.rx_wait.wake_all();
        q.tx_wait.wake_all();
    } else if recycle_ok {
        recycle_or_drop_sysv(&MSG_RECYCLE_POOL, q);
    }
    Ok(())
}

pub fn msg_info(ipc_ns_id: u64, stats: bool) -> (usize, MsgInfo) {
    let table = MSG_TABLE.read();
    let mut max_index = 0;
    let (used_q, total_msgs, total_bytes) = if stats {
        let mut qn = 0i32;
        let mut mn = 0i32;
        let mut bn = 0i32;
        for entry in table.in_namespace(ipc_ns_id) {
            let inner = entry.object.inner.lock();
            if !inner.removed {
                max_index = max_index.max(entry.slot);
                qn = qn.saturating_add(1);
                mn = mn.saturating_add(inner.msgs.len() as i32);
                bn = bn.saturating_add(inner.cbytes as i32);
            }
        }
        (qn, mn, bn)
    } else {
        max_index = table.max_index(ipc_ns_id);
        (
            MSG_MAX_QUEUES as i32,
            1024,
            (MSG_DEFAULT_QBYTES / 1024) as i32,
        )
    };
    let info = MsgInfo {
        msgpool: used_q,
        msgmap: total_msgs,
        msgmax: MSG_MAX_SIZE as i32,
        msgmnb: MSG_DEFAULT_QBYTES as i32,
        msgmni: MSG_MAX_QUEUES as i32,
        msgssz: 16,
        msgtql: total_bytes,
        msgseg: 0xffff,
        _pad: 0,
    };
    (max_index, info)
}

// ============================================================================
// 4. POSIX Message Queues (`mq_open`, `mq_unlink`, `mq_timedsend`,
//    `mq_timedreceive`, `mq_notify`, `mq_getsetattr`)
// ============================================================================

struct MqNameKey(AdmittedString);

impl PartialEq for MqNameKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_str() == other.0.as_str()
    }
}
impl Eq for MqNameKey {}
impl PartialOrd for MqNameKey {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}
impl Ord for MqNameKey {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.0.as_str().cmp(other.0.as_str())
    }
}

/// Per-priority FIFO message storage for POSIX message queues (#439 `ipc-7`).
///
/// Maps each active priority `0..MQ_PRIO_MAX` to an `AdmittedDeque` FIFO list so
/// the uncontended receive takes the front of the highest bucket. During
/// concurrent usercopies, skip only the outstanding claims before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MqNotifySender {
    pub(crate) tgid: usize,
    pub(crate) host_uid: u32,
}

impl MqNotifySender {
    #[inline]
    pub(crate) const fn new(tgid: usize, host_uid: u32) -> Self {
        Self { tgid, host_uid }
    }
}

fn capture_mq_notify_sender() -> Option<MqNotifySender> {
    crate::process::current_pid()
        .and_then(crate::process::get_process)
        .map(|sarc| {
            let s = sarc.lock();
            MqNotifySender {
                tgid: s.tgid,
                host_uid: s.sigpending_host_uid(),
            }
        })
}

struct MqSlot {
    slot: MessageSlot,
    sender: Option<MqNotifySender>,
}

struct PosixMqQueue {
    buckets: AdmittedMap<u32, AdmittedDeque<MqSlot>>,
    // Occupancy includes claims, so neither mq_maxmsg nor writable readiness
    // can transiently admit a sender before a successful copyout.
    len: usize,
    // Count of currently receivable (`MessageSlot::Ready`) messages, excluding
    // in-flight `MessageSlot::Claimed` receives. Drives readable readiness and
    // POSIX `mq_notify` empty->non-empty transitions.
    ready_len: usize,
    // Monotonic epoch incremented on every `ready_len: 0 -> 1` transition so
    // older provisional claims cannot clear a newer deferred notification.
    ready_epoch: u64,
    claim_seq: u64,
}

impl PosixMqQueue {
    fn new() -> Self {
        Self {
            buckets: AdmittedMap::new(HeapClass::CoreProcess),
            len: 0,
            ready_len: 0,
            ready_epoch: 0,
            claim_seq: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn has_ready(&self) -> bool {
        self.ready_len > 0
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.len = 0;
        self.ready_len = 0;
    }

    fn clear_retaining_capacity(&mut self) {
        self.buckets.clear_retaining_capacity();
        self.len = 0;
        self.ready_len = 0;
    }

    #[inline]
    fn charge_owner_key(&self) -> usize {
        self.buckets.charge_owner_key()
    }

    /// Push a ready message and return `true` if `ready_len` transitioned `0 -> 1`
    /// (bumping `ready_epoch`).
    fn push(
        &mut self,
        prio: u32,
        data: SmallIpcPayload,
        sender: Option<MqNotifySender>,
    ) -> Result<bool, SyscallError> {
        let entry = MqSlot {
            slot: MessageSlot::Ready(data),
            sender,
        };
        if let Some(deque) = self.buckets.get_mut(&prio) {
            deque
                .try_push_back(entry)
                .map_err(|_| SyscallError::ENOMEM)?;
        } else {
            let mut deque = AdmittedDeque::new(HeapClass::CoreProcess);
            deque
                .try_push_back(entry)
                .map_err(|_| SyscallError::ENOMEM)?;
            self.buckets
                .try_insert(prio, deque)
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let was_empty_ready = self.ready_len == 0;
        self.len += 1;
        self.ready_len += 1;
        if was_empty_ready {
            self.ready_epoch = self.ready_epoch.wrapping_add(1);
        }
        Ok(was_empty_ready)
    }

    fn highest_ready(&self) -> Option<(u32, usize, &SmallIpcPayload)> {
        self.buckets.iter().rev().find_map(|(&prio, bucket)| {
            bucket
                .iter()
                .enumerate()
                .find_map(|(idx, entry)| entry.slot.ready().map(|data| (prio, idx, data)))
        })
    }

    fn remove_ready_at(&mut self, prio: u32, idx: usize) {
        let bucket = self.buckets.get_mut(&prio).unwrap();
        let removed = bucket.remove_retaining_capacity(idx).unwrap();
        debug_assert!(matches!(removed.slot, MessageSlot::Ready(_)));
        if bucket.is_empty() {
            self.buckets.remove(&prio);
        }
        self.len -= 1;
        self.ready_len -= 1;
    }

    fn commit_claim_at(&mut self, prio: u32, idx: usize) {
        let bucket = self.buckets.get_mut(&prio).unwrap();
        let removed = bucket.remove_retaining_capacity(idx).unwrap();
        debug_assert!(matches!(removed.slot, MessageSlot::Claimed(_)));
        if bucket.is_empty() {
            self.buckets.remove(&prio);
        }
        self.len -= 1;
    }

    /// Restore a claimed slot back to `Ready` in place and return `true` if
    /// `ready_len` transitioned `0 -> 1` (bumping `ready_epoch`).
    fn rollback_claim_at(&mut self, prio: u32, idx: usize, data: SmallIpcPayload) -> bool {
        let was_empty_ready = self.ready_len == 0;
        let entry = self.buckets.get_mut(&prio).unwrap().get_mut(idx).unwrap();
        debug_assert!(matches!(entry.slot, MessageSlot::Claimed(_)));
        entry.slot = MessageSlot::Ready(data);
        self.ready_len += 1;
        if was_empty_ready {
            self.ready_epoch = self.ready_epoch.wrapping_add(1);
        }
        was_empty_ready
    }

    fn claim_highest(
        &mut self,
    ) -> Result<Option<(u32, u64, SmallIpcPayload, Option<MqNotifySender>, u64)>, SyscallError>
    {
        let Some((prio, idx, _)) = self.highest_ready() else {
            return Ok(None);
        };
        let token = self.claim_seq.checked_add(1).ok_or(SyscallError::EAGAIN)?;
        self.claim_seq = token;
        let entry = self.buckets.get_mut(&prio).unwrap().get_mut(idx).unwrap();
        let data = entry.slot.claim(token);
        let sender = entry.sender;
        let claim_epoch = self.ready_epoch;
        self.ready_len -= 1;
        Ok(Some((prio, token, data, sender, claim_epoch)))
    }
}

/// Handle a fresh `ready_len: 0 -> 1` transition (at the newly bumped
/// `inner.msgs.ready_epoch`) attributed to `fresh_sender`.
fn deliver_fresh_ready_notify(
    inner: &mut PosixMqInner,
    fresh_sender: Option<MqNotifySender>,
) -> Option<(MqNotifyReg, Option<MqNotifySender>)> {
    if inner.notify.is_none() {
        inner.notify_deferred = None;
        return None;
    }
    if inner.waiting_receivers != 0 {
        inner.notify_deferred = Some((inner.msgs.ready_epoch, fresh_sender));
        return None;
    }
    inner.notify_deferred = None;
    let reg = inner.notify.take()?;
    let _ = ACTIVE_MQ_NOTIFICATIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
        Some(v.saturating_sub(1))
    });
    (reg.notify_type == SIGEV_SIGNAL && reg.signo > 0).then_some((reg, fresh_sender))
}

/// Deliver an existing deferred notification when no blocking receiver remains
/// and ready messages from that epoch are still present.
fn deliver_deferred_notify_if_unblocked(
    inner: &mut PosixMqInner,
) -> Option<(MqNotifyReg, Option<MqNotifySender>)> {
    if inner.notify.is_none() {
        inner.notify_deferred = None;
        return None;
    }
    if inner.waiting_receivers != 0 || !inner.msgs.has_ready() {
        return None;
    }
    let (epoch, deferred_sender) = inner.notify_deferred?;
    if epoch != inner.msgs.ready_epoch {
        inner.notify_deferred = None;
        return None;
    }
    inner.notify_deferred = None;
    let reg = inner.notify.take()?;
    let _ = ACTIVE_MQ_NOTIFICATIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
        Some(v.saturating_sub(1))
    });
    (reg.notify_type == SIGEV_SIGNAL && reg.signo > 0).then_some((reg, deferred_sender))
}

/// The borrowed queue stays pinned by the receiver's Arc even across a
/// concurrent close or unlink. Drop restores an uncommitted receive in place.
pub(crate) struct MqReceive<'a> {
    queue: &'a PosixMq,
    pub(crate) prio: u32,
    token: u64,
    sender: Option<MqNotifySender>,
    ready_epoch: u64,
    data: Option<SmallIpcPayload>,
}

impl MqReceive<'_> {
    pub(crate) fn bytes(&self) -> &[u8] {
        self.data.as_ref().unwrap().as_slice()
    }

    fn finish(&self, rollback: Option<SmallIpcPayload>) {
        let mut notify_sig: Option<(MqNotifyReg, Option<MqNotifySender>)> = None;
        let wake = {
            let mut inner = self.queue.inner.lock();
            let idx = inner
                .msgs
                .buckets
                .get(&self.prio)
                .unwrap()
                .iter()
                .position(|entry| entry.slot.is_claim(self.token))
                .expect("pinned POSIX queue lost a receive claim");
            if let Some(data) = rollback {
                if inner.msgs.rollback_claim_at(self.prio, idx, data) {
                    notify_sig = deliver_fresh_ready_notify(&mut inner, self.sender);
                } else {
                    notify_sig = deliver_deferred_notify_if_unblocked(&mut inner);
                }
                &self.queue.rx_wait
            } else {
                inner.msgs.commit_claim_at(self.prio, idx);
                if inner
                    .notify_deferred
                    .is_some_and(|(ep, _)| ep == self.ready_epoch)
                {
                    inner.notify_deferred = None;
                }
                &self.queue.tx_wait
            }
        };
        // lint-fetch-add: allow (monotonic wakeup sequence, never an identity)
        self.queue.rx_seq.fetch_add(1, Ordering::Release);
        wake.wake_one();
        if wait_key::has_active_waiters() {
            wait_key::notify_wait_key(WaitKey::PosixMq(self.queue.id()));
        }
        if let Some((reg, sender)) = notify_sig {
            fire_mq_notify_signal(reg, sender);
        }
    }

    pub(crate) fn commit(mut self) -> (u32, SmallIpcPayload) {
        let data = self.data.take().unwrap();
        self.finish(None);
        (self.prio, data)
    }
}

impl Drop for MqReceive<'_> {
    fn drop(&mut self) {
        if let Some(data) = self.data.take() {
            self.finish(Some(data));
        }
    }
}

#[derive(Clone, Copy)]
struct MqNotifyReg {
    tgid: usize,
    group_id: u64,
    mm_exec_gen: u64,
    notify_type: i32,
    signo: i32,
    sival: u64,
}

/// Deliver a one-shot `mq_notify(SIGEV_SIGNAL)` notification carrying
/// `SI_MESGQ`, `sigev_value`, and namespace-translated sender PID/UID while
/// enforcing the recipient's `RLIMIT_SIGPENDING`.
fn fire_mq_notify_signal(reg: MqNotifyReg, sender: Option<MqNotifySender>) {
    let Ok(sig) = crate::signal::Signal::from_raw(reg.signo) else {
        return;
    };
    if reg.group_id == 0 {
        return;
    }
    let sender_info = sender.map(|s| (s.tgid, s.host_uid));
    let (visible_pid, visible_uid) = match (sender_info, crate::process::get_process(reg.tgid)) {
        (Some((sender_tgid, sender_host_uid)), Some(tarc)) => {
            let t = tarc.lock();
            if t.thread_group.id() != reg.group_id {
                return;
            }
            let pid = crate::pid_namespace::owning_namespace(&t.pid_ns_chain)
                .map_or(sender_tgid, |ns| {
                    crate::pid_namespace::pid_in_namespace(&ns, sender_tgid).unwrap_or(0)
                });
            let uid = t.user_ns.map_uid_to_ns(sender_host_uid).unwrap_or(65534);
            (pid as i32, uid)
        }
        _ => (0, 0),
    };
    let info = crate::signal::SigInfo {
        signo: sig.as_i32(),
        errno: 0,
        code: crate::signal::SI_MESGQ,
        pid: visible_pid,
        uid: visible_uid,
        value: reg.sival,
        addr: 0,
    };
    let _ = crate::signal::send_signal_kernel_with_info_for_identity_rlimit(
        reg.tgid,
        sig,
        info,
        reg.group_id,
        Some(reg.mm_exec_gen),
    );
}

struct PosixMqInner {
    ipc_ns_id: u64,
    uid: u32,
    gid: u32,
    mode: u32,
    maxmsg: usize,
    msgsize: usize,
    charged_uid: u32,
    charged_bytes: u64,
    ns_quota: Option<LedgerGuard<'static>>,
    bytes_quota: Option<LedgerGuard<'static>>,
    msgs: PosixMqQueue,
    notify: Option<MqNotifyReg>,
    notify_deferred: Option<(u64, Option<MqNotifySender>)>,
    waiting_receivers: usize,
    unlinked: bool,
}

pub struct PosixMq {
    id: AtomicU64,
    rx_wait: net::WaitQueue,
    tx_wait: net::WaitQueue,
    rx_seq: AtomicU64,
    open_handles: AtomicUsize,
    inner: Mutex<PosixMqInner>,
    _arc_charge: HeapCharge,
}

impl PosixMq {
    #[inline(always)]
    pub fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }
}

impl Drop for PosixMq {
    fn drop(&mut self) {
        if self.inner.get_mut().notify.take().is_some() {
            let _ =
                ACTIVE_MQ_NOTIFICATIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    Some(v.saturating_sub(1))
                });
        }
    }
}

static NEXT_MQ_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_MQ_NOTIFICATIONS: AtomicUsize = AtomicUsize::new(0);
static MQ_TABLE: RwLock<AdmittedMap<u64, Arc<PosixMq>>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

/// Remove an unlinked, handle-less `PosixMq` from `MQ_TABLE` and atomically
/// release its RAII per-namespace queue slot and per-user `RLIMIT_MSGQUEUE` byte guards.
fn reap_mq_entry_locked(
    table: &mut AdmittedMap<u64, Arc<PosixMq>>,
    id: u64,
) -> Option<Arc<PosixMq>> {
    let mq = table.remove_retaining_capacity(&id)?;
    {
        let mut inner = mq.inner.lock();
        inner.charged_bytes = 0;
        let _ = inner.bytes_quota.take();
        let _ = inner.ns_quota.take();
    }
    Some(mq)
}

/// Disarm any POSIX `mq_notify` registrations owned by `(tgid, group_id)`.
///
/// Called on `execve(2)` and process exit (outside PCB lock) so a stale
/// notification cannot fire signals across privilege/exec boundaries or
/// into a recycled PID.
pub fn cleanup_mq_notify_for_process(tgid: usize, group_id: u64) {
    if ACTIVE_MQ_NOTIFICATIONS.load(Ordering::Acquire) == 0 || tgid == 0 {
        return;
    }
    let table = MQ_TABLE.read();
    let mut cleared = 0usize;
    for mq in table.values() {
        let mut inner = mq.inner.lock();
        if inner
            .notify
            .is_some_and(|reg| reg.tgid == tgid && (group_id == 0 || reg.group_id == group_id))
        {
            inner.notify = None;
            inner.notify_deferred = None;
            cleared += 1;
        }
    }
    if cleared > 0 {
        let _ = ACTIVE_MQ_NOTIFICATIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.saturating_sub(cleared))
        });
    }
}
static MQ_NAMES: RwLock<AdmittedMap<(u64, MqNameKey), u64>> =
    RwLock::new(AdmittedMap::new(HeapClass::CoreProcess));

pub fn validate_mq_name(raw: &str) -> Result<&str, SyscallError> {
    // Linux mq_open(2) accepts either "/name" (POSIX) or "name" (kernel syscall
    // strips leading slash in glibc wrapper). Reject empty, ".", "..", >255, or embedded '/'.
    let stripped = raw.strip_prefix('/').unwrap_or(raw);
    if stripped.is_empty()
        || stripped.len() > 255
        || stripped == "."
        || stripped == ".."
        || stripped.contains('/')
        || stripped.contains('\0')
    {
        return Err(SyscallError::EINVAL);
    }
    Ok(stripped)
}

#[inline]
fn check_mq_dac(
    uid: u32,
    gid: u32,
    mode: u32,
    euid: u32,
    egid: u32,
    has_cap_dac_override: bool,
    want_read: bool,
    want_write: bool,
) -> Result<(), SyscallError> {
    if has_cap_dac_override {
        return Ok(());
    }
    let shift = if ipc_id_matches(euid, uid) {
        6
    } else if ipc_id_matches(egid, gid) {
        3
    } else {
        0
    };
    let bits = (mode >> shift) & 0o7;
    if want_read && (bits & 0o4) == 0 {
        return Err(SyscallError::EACCES);
    }
    if want_write && (bits & 0o2) == 0 {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

fn open_existing_mq_locked(
    table: &AdmittedMap<u64, Arc<PosixMq>>,
    existing_id: u64,
    create: bool,
    excl: bool,
    euid: u32,
    egid: u32,
    has_cap_dac_override: bool,
    want_read: bool,
    want_write: bool,
) -> Result<(u64, Arc<PosixMq>), SyscallError> {
    if create && excl {
        return Err(SyscallError::EEXIST);
    }
    let mq = table.get(&existing_id).ok_or(SyscallError::ENOENT)?;
    let inner = mq.inner.lock();
    check_mq_dac(
        inner.uid,
        inner.gid,
        inner.mode,
        euid,
        egid,
        has_cap_dac_override,
        want_read,
        want_write,
    )?;
    let _ = mq
        .open_handles
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    Ok((existing_id, Arc::clone(mq)))
}

#[allow(clippy::too_many_arguments)]
pub fn mq_open(
    ipc_ns_id: u64,
    name: &str,
    oflag: u32,
    mode: u32,
    umask: u32,
    attr: Option<MqAttr>,
    euid: u32,
    egid: u32,
    has_cap_dac_override: bool,
) -> Result<u64, SyscallError> {
    mq_open_arc(
        ipc_ns_id,
        name,
        oflag,
        mode,
        umask,
        attr,
        euid,
        egid,
        has_cap_dac_override,
    )
    .map(|(id, _)| id)
}

#[allow(clippy::too_many_arguments)]
pub fn mq_open_arc(
    ipc_ns_id: u64,
    name: &str,
    oflag: u32,
    mode: u32,
    umask: u32,
    attr: Option<MqAttr>,
    euid: u32,
    egid: u32,
    has_cap_dac_override: bool,
) -> Result<(u64, Arc<PosixMq>), SyscallError> {
    mq_open_arc_with_limits(
        ipc_ns_id,
        name,
        oflag,
        mode,
        umask,
        attr,
        euid,
        euid,
        egid,
        has_cap_dac_override,
        euid == 0,
        crate::process::DEFAULT_RLIMIT_MSGQUEUE_BYTES,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn mq_open_arc_with_limits(
    ipc_ns_id: u64,
    name: &str,
    oflag: u32,
    mode: u32,
    umask: u32,
    attr: Option<MqAttr>,
    ruid: u32,
    euid: u32,
    egid: u32,
    has_cap_dac_override: bool,
    has_cap_sys_resource: bool,
    rlimit_msgqueue: u64,
) -> Result<(u64, Arc<PosixMq>), SyscallError> {
    let clean = validate_mq_name(name)?;
    let accmode = oflag & O_ACCMODE_MQ;
    if accmode > O_RDWR_MQ {
        return Err(SyscallError::EINVAL);
    }
    let want_read = accmode == O_RDONLY_MQ || accmode == O_RDWR_MQ;
    let want_write = accmode == O_WRONLY_MQ || accmode == O_RDWR_MQ;
    let create = (oflag & O_CREAT_MQ) != 0;
    let excl = (oflag & O_EXCL_MQ) != 0;

    let name_key = MqNameKey(
        AdmittedString::try_from_str(HeapClass::CoreProcess, clean)
            .map_err(|_| SyscallError::ENOMEM)?,
    );
    let lookup_key = (ipc_ns_id, name_key);

    // Canonical registry lock order everywhere: MQ_TABLE -> MQ_NAMES.
    // Skip the read-lock probe on `O_CREAT | O_EXCL` since creation is expected.
    if !(create && excl) {
        let table = MQ_TABLE.read();
        let names = MQ_NAMES.read();
        if let Some(&existing_id) = names.get(&lookup_key) {
            return open_existing_mq_locked(
                &table,
                existing_id,
                create,
                excl,
                euid,
                egid,
                has_cap_dac_override,
                want_read,
                want_write,
            );
        }
    }

    if !create {
        return Err(SyscallError::ENOENT);
    }

    let (maxmsg, msgsize) = if let Some(a) = attr {
        let max_allowed_msg = if has_cap_sys_resource {
            MQ_HARD_MAXMSG
        } else {
            MQ_DEFAULT_MAXMSG
        };
        let max_allowed_size = if has_cap_sys_resource {
            MQ_HARD_MSGSIZE
        } else {
            MQ_DEFAULT_MSGSIZE
        };
        if a.mq_maxmsg <= 0
            || a.mq_msgsize <= 0
            || (a.mq_maxmsg as usize) > max_allowed_msg
            || (a.mq_msgsize as usize) > max_allowed_size
        {
            return Err(SyscallError::EINVAL);
        }
        (a.mq_maxmsg as usize, a.mq_msgsize as usize)
    } else {
        (MQ_DEFAULT_MAXMSG, MQ_DEFAULT_MSGSIZE)
    };
    let charge_bytes = mq_queue_charge_bytes(maxmsg, msgsize)?;

    let id = next_u64_id(&NEXT_MQ_ID)?;
    let effective_mode = (mode & !umask) & 0o777;
    let mut mq = if let Some(mut reused) = try_pop_recycled_sysv(&MQ_RECYCLE_POOL) {
        if let Some(inst) = Arc::get_mut(&mut reused) {
            inst.id.store(id, Ordering::Relaxed);
            inst.rx_seq.store(0, Ordering::Relaxed);
            inst.open_handles.store(1, Ordering::Relaxed);
            let inner = inst.inner.get_mut();
            inner.ipc_ns_id = ipc_ns_id;
            inner.uid = euid;
            inner.gid = egid;
            inner.mode = effective_mode;
            inner.maxmsg = maxmsg;
            inner.msgsize = msgsize;
            inner.charged_uid = ruid;
            inner.charged_bytes = charge_bytes;
            inner.ns_quota = None;
            inner.bytes_quota = None;
            inner.msgs.clear();
            inner.notify = None;
            inner.notify_deferred = None;
            inner.waiting_receivers = 0;
            inner.unlinked = false;
            reused
        } else {
            let bytes = arc_charge_bytes::<PosixMq>().map_err(|_| SyscallError::ENOMEM)?;
            let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
                .map_err(|_| SyscallError::ENOMEM)?
                .commit()
                .map_err(|_| SyscallError::ENOMEM)?;
            Arc::try_new(PosixMq {
                id: AtomicU64::new(id),
                rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
                tx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
                rx_seq: AtomicU64::new(0),
                open_handles: AtomicUsize::new(1),
                inner: Mutex::new(PosixMqInner {
                    ipc_ns_id,
                    uid: euid,
                    gid: egid,
                    mode: effective_mode,
                    maxmsg,
                    msgsize,
                    charged_uid: ruid,
                    charged_bytes: charge_bytes,
                    ns_quota: None,
                    bytes_quota: None,
                    msgs: PosixMqQueue::new(),
                    notify: None,
                    notify_deferred: None,
                    waiting_receivers: 0,
                    unlinked: false,
                }),
                _arc_charge: charge,
            })
            .map_err(|_| SyscallError::ENOMEM)?
        }
    } else {
        let bytes = arc_charge_bytes::<PosixMq>().map_err(|_| SyscallError::ENOMEM)?;
        let charge = try_reserve_heap(HeapClass::CoreProcess, bytes)
            .map_err(|_| SyscallError::ENOMEM)?
            .commit()
            .map_err(|_| SyscallError::ENOMEM)?;
        Arc::try_new(PosixMq {
            id: AtomicU64::new(id),
            rx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
            tx_wait: net::WaitQueue::new(HeapClass::CoreProcess),
            rx_seq: AtomicU64::new(0),
            open_handles: AtomicUsize::new(1),
            inner: Mutex::new(PosixMqInner {
                ipc_ns_id,
                uid: euid,
                gid: egid,
                mode: effective_mode,
                maxmsg,
                msgsize,
                charged_uid: ruid,
                charged_bytes: charge_bytes,
                ns_quota: None,
                bytes_quota: None,
                msgs: PosixMqQueue::new(),
                notify: None,
                notify_deferred: None,
                waiting_receivers: 0,
                unlinked: false,
            }),
            _arc_charge: charge,
        })
        .map_err(|_| SyscallError::ENOMEM)?
    };

    let mut table = MQ_TABLE.write();
    let mut names = MQ_NAMES.write();
    if let Some(&existing_id) = names.get(&lookup_key) {
        let res = open_existing_mq_locked(
            &table,
            existing_id,
            create,
            excl,
            euid,
            egid,
            has_cap_dac_override,
            want_read,
            want_write,
        );
        drop(names);
        drop(table);
        recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
        return res;
    }
    let queue_cap = if has_cap_sys_resource {
        MQ_HARD_MAX_QUEUES
    } else {
        MQ_MAX_QUEUES
    };
    let ns_principal = ResourcePrincipal::ipc_namespace(ipc_ns_id);
    let ns_policy = QuotaPolicy::per_owner_only(queue_cap as u64, false);
    let bytes_principal = ResourcePrincipal::real_host_uid(ruid, true);
    let bytes_policy = QuotaPolicy::per_owner_only(rlimit_msgqueue, false);
    if let Err(err) = MQ_NS_LEDGER.check_reserve(ns_principal, 1, ns_policy) {
        drop(names);
        drop(table);
        recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
        return Err(map_ipc_ns_ledger_err(err));
    }
    if let Err(err) =
        MQ_USER_BYTES_LEDGER.check_reserve(bytes_principal, charge_bytes, bytes_policy)
    {
        drop(names);
        drop(table);
        recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
        return Err(map_mq_rlimit_ledger_err(err));
    }
    let prepared_table = match table.prepare_capacity_for(1) {
        Ok(p) => p,
        Err(_) => {
            drop(names);
            drop(table);
            recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
            return Err(SyscallError::ENOMEM);
        }
    };
    let prepared_names = match names.prepare_capacity_for(1) {
        Ok(p) => p,
        Err(_) => {
            drop(prepared_table);
            drop(names);
            drop(table);
            recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
            return Err(SyscallError::ENOMEM);
        }
    };
    let ns_quota = match MQ_NS_LEDGER.try_reserve(ns_principal, 1, ns_policy) {
        Ok(guard) => guard,
        Err(err) => {
            drop(prepared_names);
            drop(prepared_table);
            drop(names);
            drop(table);
            recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
            return Err(map_ipc_ns_ledger_err(err));
        }
    };
    let bytes_quota =
        match MQ_USER_BYTES_LEDGER.try_reserve(bytes_principal, charge_bytes, bytes_policy) {
            Ok(guard) => guard,
            Err(err) => {
                drop(ns_quota);
                drop(prepared_names);
                drop(prepared_table);
                drop(names);
                drop(table);
                recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
                return Err(map_mq_rlimit_ledger_err(err));
            }
        };
    if let Some(inst) = Arc::get_mut(&mut mq) {
        let inner = inst.inner.get_mut();
        inner.ns_quota = Some(ns_quota);
        inner.bytes_quota = Some(bytes_quota);
    }
    let ret_mq = Arc::clone(&mq);
    if let Some(p) = prepared_table {
        let _ = table.install_prepared_deferred(p);
    }
    if let Some(p) = prepared_names {
        let _ = names.install_prepared_deferred(p);
    }
    let _ = table.insert_unique_reserved(id, mq);
    let _ = names.insert_unique_reserved(lookup_key, id);
    Ok((id, ret_mq))
}

pub fn mq_unlink(
    ipc_ns_id: u64,
    name: &str,
    euid: u32,
    has_cap_sys_admin: bool,
) -> Result<(), SyscallError> {
    let clean = validate_mq_name(name)?;
    let lookup_key = (
        ipc_ns_id,
        MqNameKey(
            AdmittedString::try_from_str(HeapClass::CoreProcess, clean)
                .map_err(|_| SyscallError::ENOMEM)?,
        ),
    );
    let mut reaped_mq: Option<Arc<PosixMq>> = None;
    let mut detach_id: Option<u64> = None;
    {
        let mut table = MQ_TABLE.write();
        let mut names = MQ_NAMES.write();
        let id = names
            .get(&lookup_key)
            .copied()
            .ok_or(SyscallError::ENOENT)?;
        // Enforce mqueue sticky-bit ownership authorization BEFORE unlinking the name.
        if let Some(mq) = table.get(&id) {
            let inner = mq.inner.lock();
            if !has_cap_sys_admin && !ipc_id_matches(euid, inner.uid) {
                return Err(SyscallError::EPERM);
            }
        }
        names.remove_retaining_capacity(&lookup_key);
        if let Some(mq) = table.get(&id) {
            let mut inner = mq.inner.lock();
            inner.unlinked = true;
            let reap_now = mq.open_handles.load(Ordering::Acquire) == 0;
            drop(inner);
            if reap_now {
                reaped_mq = reap_mq_entry_locked(&mut table, id);
                if crate::epoll::has_active_watches() {
                    detach_id = Some(id);
                }
            }
        }
    }
    if let Some(id) = detach_id {
        crate::epoll::detach_watches_for_wait_key(WaitKey::PosixMq(id));
    }
    if let Some(mq) = reaped_mq {
        recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
    }
    Ok(())
}

#[inline]
pub fn get_mq(id: u64) -> Option<Arc<PosixMq>> {
    MQ_TABLE.read().get(&id).cloned()
}

pub fn mq_retain_handle(id: u64) {
    if let Some(mq) = get_mq(id) {
        let _ = mq
            .open_handles
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_add(1));
    }
}

pub fn mq_release_handle(id: u64) {
    mq_release_handle_arc(id, None);
}

pub fn mq_release_handle_arc(id: u64, mq_opt: Option<Arc<PosixMq>>) {
    let should_reap = {
        let Some(mq) = mq_opt.or_else(|| get_mq(id)) else {
            return;
        };
        let remaining = mq
            .open_handles
            .fetch_sub(1, Ordering::AcqRel)
            .saturating_sub(1);
        remaining == 0 && mq.inner.lock().unlinked
    };
    if should_reap {
        let mut reaped: Option<Arc<PosixMq>> = None;
        let mut detach = false;
        {
            let mut table = MQ_TABLE.write();
            let can_reap = table.get(&id).is_some_and(|mq| {
                mq.open_handles.load(Ordering::Acquire) == 0 && mq.inner.lock().unlinked
            });
            if can_reap {
                reaped = reap_mq_entry_locked(&mut table, id);
                detach = crate::epoll::has_active_watches();
            }
        }
        if detach {
            crate::epoll::detach_watches_for_wait_key(WaitKey::PosixMq(id));
        }
        if let Some(mq) = reaped {
            recycle_or_drop_sysv(&MQ_RECYCLE_POOL, mq);
        }
    }
}

impl PosixMq {
    pub fn poll_status(&self, readable_handle: bool, writable_handle: bool) -> PollStatus {
        let inner = self.inner.lock();
        PollStatus {
            readable: readable_handle && inner.msgs.has_ready(),
            writable: writable_handle && inner.msgs.len() < inner.maxmsg,
            hup: false,
            err: false,
            rdhup: false,
        }
    }

    pub fn getattr(&self, nonblock: bool) -> MqAttr {
        let inner = self.inner.lock();
        MqAttr {
            mq_flags: if nonblock { O_NONBLOCK_MQ as i64 } else { 0 },
            mq_maxmsg: inner.maxmsg as i64,
            mq_msgsize: inner.msgsize as i64,
            mq_curmsgs: inner.msgs.len() as i64,
            _pad: [0; 4],
        }
    }

    // Called under both the fd lock and inner, immediately before mutation.
    // Announce the change before testing the waiter count. A late registration
    // sees the new epoch, and a new predicate check must wait for inner. If a
    // peer may already be asleep, leave the queue unchanged and retry outside
    // the fd lock, where scheduler callbacks are safe. A failed push may cause
    // a harmless extra predicate check.
    fn can_commit_inline(peer: &net::WaitQueue) -> bool {
        peer.bump_wake_epoch();
        !peer.has_waiters() && !wait_key::has_active_waiters()
    }

    /// Zero-Arc-clone fast path callable while holding `files_ptr` when there are
    /// no waiters, no active epoll watches, and no registered `mq_notify` signal.
    pub fn try_send_fast_in_fd_lock(
        &self,
        payload: &[u8],
        prio: u32,
        nonblock: bool,
    ) -> Option<Result<(), SyscallError>> {
        self.try_send_fast_in_fd_lock_with_sender(payload, prio, nonblock, None)
    }

    pub(crate) fn try_send_fast_in_fd_lock_with_sender(
        &self,
        payload: &[u8],
        prio: u32,
        nonblock: bool,
        sender: Option<MqNotifySender>,
    ) -> Option<Result<(), SyscallError>> {
        if prio >= MQ_PRIO_MAX {
            return Some(Err(SyscallError::EINVAL));
        }
        let mut inner = self.inner.lock();
        if payload.len() > inner.msgsize {
            return Some(Err(SyscallError::EMSGSIZE));
        }
        if inner.msgs.len() >= inner.maxmsg {
            return if nonblock {
                Some(Err(SyscallError::EAGAIN))
            } else {
                None
            };
        }
        if inner.notify.is_some() || inner.waiting_receivers != 0 {
            return None;
        }
        if !Self::can_commit_inline(&self.rx_wait) {
            return None;
        }
        let data = match SmallIpcPayload::try_from_slice(payload) {
            Ok(d) => d,
            Err(e) => return Some(Err(e)),
        };
        if let Err(err) = inner.msgs.push(prio, data, sender) {
            return Some(Err(err));
        }
        drop(inner);
        // lint-fetch-add: allow (monotonic wakeup sequence, never an identity)
        self.rx_seq.fetch_add(1, Ordering::Release);
        Some(Ok(()))
    }

    /// Zero-272B-copy, zero-Arc-clone fast path callable while holding `files_ptr`
    /// when there are no `tx_wait` waiters and no active epoll watches.
    pub fn try_receive_fast_into_in_fd_lock(
        &self,
        dst: &mut [core::mem::MaybeUninit<u8>],
        buf_len: usize,
        nonblock: bool,
    ) -> Option<Result<(u32, usize), SyscallError>> {
        let mut inner = self.inner.lock();
        if buf_len < inner.msgsize {
            return Some(Err(SyscallError::EMSGSIZE));
        }
        let Some((prio, idx, msg_data)) = inner.msgs.highest_ready() else {
            return if nonblock {
                Some(Err(SyscallError::EAGAIN))
            } else {
                None
            };
        };
        let n = msg_data.len();
        if n > dst.len() || !Self::can_commit_inline(&self.tx_wait) {
            return None;
        }
        if n > 0 {
            let src = msg_data.as_slice();
            // SAFETY: `n <= dst.len()` and `n <= src.len()`.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), n);
            }
        }
        inner.msgs.remove_ready_at(prio, idx);
        let cur_epoch = inner.msgs.ready_epoch;
        if inner.notify_deferred.is_some_and(|(ep, _)| ep == cur_epoch) {
            inner.notify_deferred = None;
        }
        drop(inner);
        // lint-fetch-add: allow (monotonic wakeup sequence, never an identity)
        self.rx_seq.fetch_add(1, Ordering::Release);
        Some(Ok((prio, n)))
    }

    /// Non-blocking fast path for `mq_timedsend(242)` (returns `None` only when
    /// queue is full and blocking is required).
    pub fn try_send_nonblock(
        &self,
        payload: &[u8],
        prio: u32,
        nonblock: bool,
    ) -> Option<Result<(), SyscallError>> {
        if prio >= MQ_PRIO_MAX {
            return Some(Err(SyscallError::EINVAL));
        }
        let sender = capture_mq_notify_sender();
        let mut notify_sig: Option<(MqNotifyReg, Option<MqNotifySender>)> = None;
        {
            let mut inner = self.inner.lock();
            if payload.len() > inner.msgsize {
                return Some(Err(SyscallError::EMSGSIZE));
            }
            if inner.msgs.len() >= inner.maxmsg {
                return if nonblock {
                    Some(Err(SyscallError::EAGAIN))
                } else {
                    None
                };
            }
            let data = match SmallIpcPayload::try_from_slice(payload) {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            let was_empty = match inner.msgs.push(prio, data, sender) {
                Ok(w) => w,
                Err(err) => return Some(Err(err)),
            };
            if was_empty {
                notify_sig = deliver_fresh_ready_notify(&mut inner, sender);
            }
        }
        // lint-fetch-add: allow (monotonic wakeup sequence, never an identity)
        self.rx_seq.fetch_add(1, Ordering::Release);
        self.rx_wait.wake_one();
        if wait_key::has_active_waiters() {
            wait_key::notify_wait_key(WaitKey::PosixMq(self.id()));
        }
        if let Some((reg, delivery_sender)) = notify_sig {
            fire_mq_notify_signal(reg, delivery_sender);
        }
        Some(Ok(()))
    }

    pub fn timedsend(
        &self,
        payload: &[u8],
        prio: u32,
        nonblock: bool,
        abs_realtime_deadline_ns: Option<u64>,
    ) -> Result<(), SyscallError> {
        if prio >= MQ_PRIO_MAX {
            return Err(SyscallError::EINVAL);
        }
        let sender = capture_mq_notify_sender();
        let data = SmallIpcPayload::try_from_slice(payload)?;
        let mut pending = Some(data);

        loop {
            let wait_epoch = self.tx_wait.wake_epoch();
            let mut notify_sig: Option<(MqNotifyReg, Option<MqNotifySender>)> = None;
            {
                let mut inner = self.inner.lock();
                if payload.len() > inner.msgsize {
                    return Err(SyscallError::EMSGSIZE);
                }
                if inner.msgs.len() < inner.maxmsg {
                    let data = pending.take().ok_or(SyscallError::EINVAL)?;
                    let was_empty = inner.msgs.push(prio, data, sender)?;
                    if was_empty {
                        notify_sig = deliver_fresh_ready_notify(&mut inner, sender);
                    }
                    drop(inner);
                    // lint-fetch-add: allow (monotonic wakeup sequence, never an identity)
                    self.rx_seq.fetch_add(1, Ordering::Release);
                    self.rx_wait.wake_one();
                    if wait_key::has_active_waiters() {
                        wait_key::notify_wait_key(WaitKey::PosixMq(self.id()));
                    }
                    if let Some((reg, delivery_sender)) = notify_sig {
                        fire_mq_notify_signal(reg, delivery_sender);
                    }
                    return Ok(());
                }
            }
            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            let wait_timeout = if let Some(abs_dl) = abs_realtime_deadline_ns {
                let now = crate::time::realtime_ns();
                if now >= abs_dl {
                    return Err(SyscallError::ETIMEDOUT);
                }
                Some(abs_dl - now)
            } else {
                None
            };
            if let Some(cur_pid) = crate::process::current_pid() {
                if crate::process::wait_should_abort(cur_pid)
                    || crate::signal::has_deliverable_signal(cur_pid)
                {
                    return Err(SyscallError::EINTR);
                }
            }
            let _ = self.tx_wait.wait_since(wait_epoch, wait_timeout);
        }
    }

    /// Non-blocking fast path for `mq_timedreceive(243)` (returns `None` only when
    /// queue is empty and blocking is required).
    pub fn try_receive_nonblock(
        &self,
        buf_len: usize,
        nonblock: bool,
    ) -> Option<Result<(u32, SmallIpcPayload), SyscallError>> {
        self.claim_receive(buf_len, nonblock, None, false)
            .transpose()
            .map(|result| result.map(MqReceive::commit))
    }

    pub fn timedreceive(
        &self,
        buf_len: usize,
        nonblock: bool,
        abs_realtime_deadline_ns: Option<u64>,
    ) -> Result<(u32, SmallIpcPayload), SyscallError> {
        Ok(self
            .claim_receive(buf_len, nonblock, abs_realtime_deadline_ns, true)?
            .expect("blocking receive does not defer")
            .commit())
    }

    fn withdraw_waiting_receiver(&self) {
        let (wake_peer, notify_sig) = {
            let mut inner = self.inner.lock();
            inner.waiting_receivers = inner.waiting_receivers.saturating_sub(1);
            if inner.msgs.has_ready() {
                if inner.waiting_receivers == 0 {
                    (false, deliver_deferred_notify_if_unblocked(&mut inner))
                } else {
                    (true, None)
                }
            } else {
                if inner.msgs.is_empty() {
                    inner.notify_deferred = None;
                }
                (false, None)
            }
        };
        if wake_peer {
            self.rx_wait.wake_one();
        }
        if let Some((reg, sender)) = notify_sig {
            fire_mq_notify_signal(reg, sender);
        }
    }

    pub(crate) fn claim_receive(
        &self,
        buf_len: usize,
        nonblock: bool,
        abs_realtime_deadline_ns: Option<u64>,
        wait: bool,
    ) -> Result<Option<MqReceive<'_>>, SyscallError> {
        let mut registered_waiter = false;
        loop {
            let wait_epoch = self.rx_wait.wake_epoch();
            let mut deferred_notify: Option<(MqNotifyReg, Option<MqNotifySender>)> = None;
            let mut deferred_wake_peer = false;
            let mut claim_err: Option<SyscallError> = None;
            {
                let mut inner = self.inner.lock();
                if registered_waiter {
                    inner.waiting_receivers = inner.waiting_receivers.saturating_sub(1);
                    registered_waiter = false;
                }
                if buf_len < inner.msgsize {
                    return Err(SyscallError::EMSGSIZE);
                }
                match inner.msgs.claim_highest() {
                    Ok(Some((prio, token, data, sender, ready_epoch))) => {
                        // Do NOT clear `inner.notify_deferred` here: the claim is
                        // provisional until copyout commits in `MqReceive::finish(None)`.
                        return Ok(Some(MqReceive {
                            queue: self,
                            prio,
                            token,
                            sender,
                            ready_epoch,
                            data: Some(data),
                        }));
                    }
                    Ok(None) => {
                        if inner.msgs.is_empty() {
                            inner.notify_deferred = None;
                        }
                        if nonblock {
                            return Err(SyscallError::EAGAIN);
                        }
                        if !wait {
                            return Ok(None);
                        }
                        inner.waiting_receivers = inner.waiting_receivers.saturating_add(1);
                        registered_waiter = true;
                    }
                    Err(err) => {
                        if inner.msgs.has_ready() {
                            if inner.waiting_receivers == 0 {
                                deferred_notify = deliver_deferred_notify_if_unblocked(&mut inner);
                            } else {
                                deferred_wake_peer = true;
                            }
                        }
                        claim_err = Some(err);
                    }
                }
            }
            if let Some(err) = claim_err {
                if deferred_wake_peer {
                    self.rx_wait.wake_one();
                }
                if let Some((reg, sender)) = deferred_notify {
                    fire_mq_notify_signal(reg, sender);
                }
                return Err(err);
            }

            let wait_timeout = if let Some(abs_dl) = abs_realtime_deadline_ns {
                let now = crate::time::realtime_ns();
                if now >= abs_dl {
                    self.withdraw_waiting_receiver();
                    return Err(SyscallError::ETIMEDOUT);
                }
                Some(abs_dl - now)
            } else {
                None
            };

            if let Some(cur_pid) = crate::process::current_pid() {
                if crate::process::wait_should_abort(cur_pid)
                    || crate::signal::has_deliverable_signal(cur_pid)
                {
                    self.withdraw_waiting_receiver();
                    return Err(SyscallError::EINTR);
                }
            }

            let _ = self.rx_wait.wait_since(wait_epoch, wait_timeout);
        }
    }

    pub fn set_notify(
        &self,
        tgid: usize,
        group_id: u64,
        mm_exec_gen: u64,
        sevp: Option<SigEvent>,
    ) -> Result<(), SyscallError> {
        if sevp.is_none() && ACTIVE_MQ_NOTIFICATIONS.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut inner = self.inner.lock();
        match sevp {
            None => {
                if let Some(reg) = inner.notify {
                    if reg.tgid == tgid && (group_id == 0 || reg.group_id == group_id) {
                        inner.notify = None;
                        inner.notify_deferred = None;
                        let _ = ACTIVE_MQ_NOTIFICATIONS.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Acquire,
                            |v| Some(v.saturating_sub(1)),
                        );
                    }
                }
                Ok(())
            }
            Some(ev) => {
                if ev.sigev_notify != SIGEV_NONE && ev.sigev_notify != SIGEV_SIGNAL {
                    return Err(SyscallError::EINVAL);
                }
                if ev.sigev_notify == SIGEV_SIGNAL && (ev.sigev_signo <= 0 || ev.sigev_signo > 64) {
                    return Err(SyscallError::EINVAL);
                }
                if inner.notify.is_some() {
                    return Err(SyscallError::EBUSY);
                }
                inner.notify = Some(MqNotifyReg {
                    tgid,
                    group_id,
                    mm_exec_gen,
                    notify_type: ev.sigev_notify,
                    signo: ev.sigev_signo,
                    sival: ev.sigev_value,
                });
                inner.notify_deferred = None;
                let _ = ACTIVE_MQ_NOTIFICATIONS.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |v| v.checked_add(1),
                );
                Ok(())
            }
        }
    }
}

/// Cleanup of one namespace after its last strong reference. Keep only
/// numeric cursors across scheduler turns. Scanning in descending ID order
/// opposes `alloc_sysv_id`'s ascending sweep (preventing post-wrap lower-ID
/// churn from refilling the scan window) while bounding both visited entries
/// (`VISIT_BUDGET`) and matched removals (`CLEANUP_BATCH`) per turn under the
/// registry read lock.
pub(crate) struct NamespaceCleanup {
    ns: u64,
    phase: CleanupPhase,
    before: Option<i32>,
}

#[derive(Clone, Copy)]
enum CleanupPhase {
    Shm,
    Sem,
    Msg,
    Mq,
}

const CLEANUP_BATCH: usize = 16;
const CLEANUP_VISIT_BUDGET: usize = 64;

impl NamespaceCleanup {
    pub(crate) fn new(ns: u64) -> Self {
        debug_assert_ne!(ns, 0);
        Self {
            ns,
            phase: CleanupPhase::Shm,
            before: None,
        }
    }

    fn sysv_batch<T, const WORDS: usize>(
        &mut self,
        registry: &RwLock<SysvTable<T, WORDS>>,
        remove: impl Fn(i32),
    ) -> bool {
        use core::ops::Bound::{Excluded, Unbounded};
        let mut batch = [const { None }; CLEANUP_BATCH];
        let mut matched = 0;
        let mut visited = 0;
        let mut more = false;
        let table = registry.read();
        let upper = match self.before {
            Some(b) => Excluded(b),
            None => Unbounded,
        };
        for (&id, entry) in table.entries.range((Unbounded, upper)).rev() {
            if visited >= CLEANUP_VISIT_BUDGET {
                more = true;
                break;
            }
            if entry.ns == self.ns {
                if matched == CLEANUP_BATCH {
                    more = true;
                    break;
                }
                // Keep the object alive until after RMID has released the
                // registry and key locks. Existing waiters see removal.
                batch[matched] = Some((id, Arc::clone(&entry.object)));
                matched += 1;
            }
            self.before = Some(id);
            visited += 1;
        }
        drop(table);
        for (id, pin) in batch.into_iter().flatten() {
            remove(id);
            drop(pin);
        }
        !more
    }

    /// Return true only when every table has completed. RMID revalidates
    /// both the ID and namespace, including concurrent last SHM detach.
    pub(crate) fn step(&mut self) -> bool {
        let ns = self.ns;
        let (done, next) = match self.phase {
            CleanupPhase::Shm => (
                self.sysv_batch(&SHM_TABLE, |id| {
                    let _ = shm_rmid(ns, id, 0, true);
                }),
                CleanupPhase::Sem,
            ),
            CleanupPhase::Sem => (
                self.sysv_batch(&SEM_TABLE, |id| {
                    let _ = sem_ctl_rmid(ns, id, 0, true);
                }),
                CleanupPhase::Msg,
            ),
            CleanupPhase::Msg => (
                self.sysv_batch(&MSG_TABLE, |id| {
                    let _ = msg_ctl_rmid(ns, id, 0, true);
                }),
                CleanupPhase::Mq,
            ),
            CleanupPhase::Mq => return unlink_namespace_mqs(ns),
        };
        if done {
            self.phase = next;
            self.before = None;
        }
        false
    }
}

/// Names are bounded by MQ_MAX_QUEUES. Remove at most one batch of
/// names, retaining the ID for any inherited or transferred handles.
/// Last close follows the existing unlinked queue release path.
fn unlink_namespace_mqs(ns: u64) -> bool {
    let mut retired = [const { None }; CLEANUP_BATCH];
    let mut count = 0;
    let mut more = false;
    {
        let mut table = MQ_TABLE.write();
        let mut names = MQ_NAMES.write();
        names.retain(|(owner, _), &id| {
            if *owner != ns {
                return true;
            }
            if count == CLEANUP_BATCH {
                more = true;
                return true;
            }
            if let Some(mq) = table.get(&id) {
                let mut inner = mq.inner.lock();
                debug_assert_eq!(inner.ipc_ns_id, ns);
                inner.unlinked = true;
                let reap = mq.open_handles.load(Ordering::Acquire) == 0;
                drop(inner);
                if reap {
                    retired[count] = reap_mq_entry_locked(&mut table, id);
                }
            }
            count += 1;
            false
        });
    }
    for mq in retired.into_iter().flatten() {
        if crate::epoll::has_active_watches() {
            crate::epoll::detach_watches_for_wait_key(WaitKey::PosixMq(mq.id()));
        }
        drop(mq);
    }
    !more
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysv_info_indices_match_namespace_objects() {
        mm::publish_heap_budgets();
        let ns = 0x5e05;
        let other = 0x5e06;
        let flags = IPC_CREAT | 0o600;
        let create = |ns, key, n| {
            let msg = msg_get(ns, key, flags, 1000, 1000, false).unwrap();
            let sem = sem_get(ns, key, n, flags, 1000, 1000, false).unwrap();
            let shm = shm_get(ns, key, n as usize * 4096, flags, 20, 1000, 1000, false).unwrap();
            (msg, sem, shm)
        };
        let remove = |ns, (msg, sem, shm)| {
            msg_ctl_rmid(ns, msg, 1000, false).unwrap();
            sem_ctl_rmid(ns, sem, 1000, false).unwrap();
            shm_rmid(ns, shm, 1000, false).unwrap();
        };
        let check_slot = |ns, index, (msg, sem, shm)| {
            assert_eq!(msg_id_at(ns, index), Ok(msg));
            assert_eq!(sem_id_at(ns, index), Ok(sem));
            assert_eq!(shm_id_at(ns, index), Ok(shm));
        };
        let check_empty = |ns, index| {
            assert_eq!(msg_id_at(ns, index), Err(SyscallError::EINVAL));
            assert_eq!(sem_id_at(ns, index), Err(SyscallError::EINVAL));
            assert_eq!(shm_id_at(ns, index), Err(SyscallError::EINVAL));
        };
        let check_info = |ns, max_index: usize, count: i32, total: i32| {
            let (msg_max, msg) = msg_info(ns, true);
            let (sem_max, sem) = sem_info(ns, true);
            let (shm_max, shm) = shm_info_stats(ns);
            assert_eq!(msg_max, max_index);
            assert_eq!(sem_max, max_index);
            assert_eq!(shm_max, max_index);
            assert_eq!(msg_info(ns, false).0, max_index);
            let (sem_limits_max, sem_limits) = sem_info(ns, false);
            assert_eq!(sem_limits_max, max_index);
            assert_eq!(sem_limits.semusz, 20);
            assert_eq!(sem_limits.semaem, SEM_VMX);
            assert_eq!(shm_info_limits(ns).0, max_index);
            assert_eq!(msg.msgpool, count);
            assert_eq!(sem.semusz, count);
            assert_eq!(shm.used_ids, count);
            assert_eq!(sem.semaem, total);
            assert_eq!(shm.shm_tot, total as u64);
            for ledger in [&MSG_NS_LEDGER, &SEM_NS_LEDGER, &SHM_NS_LEDGER] {
                assert_eq!(ledger.owner_used(OwnerKey::IpcNamespace(ns)), count as u64);
            }
        };

        let first = create(ns, IPC_PRIVATE, 1);
        let sibling = create(other, 17005, 3);
        let second = create(ns, 17005, 2);
        check_info(ns, 1, 2, 3);
        check_info(other, 0, 1, 3);
        check_slot(ns, 0, first);
        check_slot(ns, 1, second);
        check_slot(other, 0, sibling);
        check_empty(other, 1);
        check_empty(ns, -1);
        check_empty(ns, i32::MAX);

        // Indexed STAT uses the resolved ID, then the normal DAC check.
        let id = msg_id_at(ns, 1).unwrap();
        assert_eq!(
            msg_ctl_stat(ns, id, 2000, 2000, false).unwrap_err(),
            SyscallError::EACCES
        );
        assert_eq!(
            msg_ctl_stat(ns, id, 2000, 2000, true).unwrap().msg_perm.key,
            17005
        );
        assert_eq!(
            msg_ctl_stat(other, id, 2000, 2000, true).unwrap_err(),
            SyscallError::EINVAL
        );

        remove(ns, first);
        check_empty(ns, 0);
        check_slot(ns, 1, second);
        check_info(ns, 1, 1, 2);
        let replacement = create(ns, IPC_PRIVATE, 1);
        check_slot(ns, 0, replacement);
        check_slot(ns, 1, second);
        remove(ns, second);
        check_info(ns, 0, 1, 1);
        remove(ns, replacement);
        check_info(ns, 0, 0, 0);
        check_empty(ns, 0);
        check_slot(other, 0, sibling);
        remove(other, sibling);
    }

    #[test]
    fn sysv_high_ids_and_sparse_slots_are_independent() {
        mm::publish_heap_budgets();
        let mut table = SysvTable::<(), 2>::new();
        let object = Arc::try_new(()).unwrap();
        let insert = |table: &mut SysvTable<(), 2>, id| {
            let slot = table.free_slot(7).unwrap();
            let prepared = table.prepare_insert(7, slot).unwrap();
            table.install_and_insert_reserved(prepared, 7, slot, id, Arc::clone(&object));
        };
        for index in 0..=64 {
            insert(&mut table, i32::MAX - index);
        }
        for index in 0..64 {
            table.remove(&(i32::MAX - index));
        }
        assert_eq!(table.max_index(7), 64);
        assert_eq!(table.id_at(7, 64), Ok(i32::MAX - 64));
        assert_eq!(table.id_at(7, 0), Err(SyscallError::EINVAL));
        insert(&mut table, 100_000);
        assert_eq!(table.id_at(7, 0), Ok(100_000));
        assert_eq!(table.id_at(7, 64), Ok(i32::MAX - 64));
    }

    #[test]
    fn namespace_final_drop_retires_objects_and_preserves_active_handles() {
        use crate::ipc_namespace::{drain_ipc_retirements, IpcNamespace, ROOT_IPC_NAMESPACE};
        let child = IpcNamespace::new_child(Arc::clone(&ROOT_IPC_NAMESPACE)).unwrap();
        child.prepare_ipc_objects().unwrap();
        child.prepare_ipc_objects().unwrap();
        let pin = Arc::clone(&child);
        let ns = child.id().raw();
        let other = 0x5e03;
        let key = 17004;
        let flags = IPC_CREAT | 0o600;
        let shm = shm_get(ns, key, 4096, flags, 20, 1000, 1000, false).unwrap();
        let unused = shm_get(ns, IPC_PRIVATE, 4096, flags, 20, 1000, 1000, false).unwrap();
        let (_, pages, attached) =
            shm_prepare_attach(ns, shm, true, false, 20, 1000, 1000, false).unwrap();
        let sem = sem_get(ns, key, 1, flags, 1000, 1000, false).unwrap();
        let msg = msg_get(ns, key, flags, 1000, 1000, false).unwrap();
        let sibling = msg_get(other, key, flags, 1000, 1000, false).unwrap();
        let open = |name| {
            mq_open_arc(
                ns,
                name,
                O_CREAT_MQ | O_RDWR_MQ,
                0o600,
                0,
                None,
                1000,
                1000,
                false,
            )
            .unwrap()
        };
        let (held, mq) = open("namespace_held");
        let (closed, closed_mq) = open("namespace_closed");
        mq_release_handle_arc(closed, Some(closed_mq));
        drop(child);
        // A namespace FD, child or ongoing syscall can still hold the Arc.
        let bit = crate::scheduler_hook::DEFERRED_BIT_IPC_RETIREMENT;
        assert_eq!(cpu_local::deferred_work_bits_raw() & bit, 0);
        assert!(SEM_TABLE.read().entries.contains_key(&sem));
        assert!(get_mq(closed).is_some());
        drop(pin);
        // No table lock or teardown in the last Arc's destructor.
        assert!(MSG_TABLE.read().entries.contains_key(&msg));
        let mut steps = 0;
        while cpu_local::claim_deferred_work_bits(bit) & bit != 0 {
            assert!(drain_ipc_retirements());
            steps += 1;
            assert!(steps < 5000);
        }
        assert!(steps >= 4);
        assert!(!SHM_KEYS.read().contains_key(&(ns, key)));
        assert!(!SHM_TABLE.read().entries.contains_key(&unused));
        assert!(SHM_TABLE.read().get(&shm).unwrap().inner.lock().marked_rmid);
        assert_eq!(shm_id_at(ns, 0), Ok(shm));
        assert_eq!(shm_id_at(ns, 1), Err(SyscallError::EINVAL));
        assert_eq!(SHM_NS_LEDGER.owner_used(OwnerKey::IpcNamespace(ns)), 1);
        drop(attached);
        drop(pages);
        assert!(!SHM_TABLE.read().entries.contains_key(&shm));
        assert_eq!(shm_id_at(ns, 0), Err(SyscallError::EINVAL));
        assert_eq!(SHM_NS_LEDGER.owner_used(OwnerKey::IpcNamespace(ns)), 0);
        assert!(!SEM_TABLE.read().entries.contains_key(&sem));
        assert!(!SEM_KEYS.read().contains_key(&(ns, key)));
        assert!(!MSG_TABLE.read().entries.contains_key(&msg));
        assert!(!MSG_KEYS.read().contains_key(&(ns, key)));
        assert_eq!(MSG_KEYS.read().get(&(other, key)), Some(&sibling));
        msg_ctl_rmid(other, sibling, 1000, false).unwrap();
        assert!(MQ_NAMES.read().keys().all(|(owner, _)| *owner != ns));
        assert!(get_mq(closed).is_none());
        assert!(mq.inner.lock().unlinked);
        assert!(get_mq(held).is_some());
        mq_release_handle_arc(held, Some(mq));
        assert!(get_mq(held).is_none());
    }

    #[test]
    fn sem_op_batch_nonblock_atomic_commit_and_rollback() {
        let ns = 0x5e01u64;
        let semid =
            sem_get(ns, IPC_PRIVATE, 2, IPC_CREAT | 0o600, 1000, 1000, false).expect("sem_get");

        // Multi-op batch on the same semaphore (+2, -1) and second semaphore (+3) commits atomically.
        let batch_ok = [
            Sembuf {
                sem_num: 0,
                sem_op: 2,
                sem_flg: 0,
            },
            Sembuf {
                sem_num: 0,
                sem_op: -1,
                sem_flg: 0,
            },
            Sembuf {
                sem_num: 1,
                sem_op: 3,
                sem_flg: 0,
            },
        ];
        let arr = SEM_TABLE
            .read()
            .get(&semid)
            .cloned()
            .expect("sem array registered");
        let epoch_before = arr.wait_q.wake_epoch();
        assert_eq!(
            try_sem_op_batch_nonblock(ns, semid, &batch_ok, 42, 1000, 1000, false),
            Some(Ok(()))
        );
        assert!(
            arr.wait_q.wake_epoch() > epoch_before,
            "semop batch commit must advance wait_q wake_epoch unconditionally"
        );
        let vals = sem_ctl_getall(ns, semid, 1000, 1000, false).expect("getall after commit");
        assert_eq!(vals.as_slice(), &[1u16, 3u16]);

        // Failing second op (IPC_NOWAIT underflow) must leave sem 0 untouched.
        let batch_fail = [
            Sembuf {
                sem_num: 0,
                sem_op: 5,
                sem_flg: 0,
            },
            Sembuf {
                sem_num: 1,
                sem_op: -10,
                sem_flg: IPC_NOWAIT as i16,
            },
        ];
        assert_eq!(
            try_sem_op_batch_nonblock(ns, semid, &batch_fail, 42, 1000, 1000, false),
            Some(Err(SyscallError::EAGAIN))
        );
        let vals2 = sem_ctl_getall(ns, semid, 1000, 1000, false).expect("getall after rollback");
        assert_eq!(vals2.as_slice(), &[1u16, 3u16]);

        // Blocking op without IPC_NOWAIT returns None (fallback to blocking sem_timedop).
        let batch_block = [Sembuf {
            sem_num: 0,
            sem_op: -5,
            sem_flg: 0,
        }];
        assert_eq!(
            try_sem_op_batch_nonblock(ns, semid, &batch_block, 42, 1000, 1000, false),
            None
        );

        // SEM_UNDO returns None (fallback to undo-aware sem_timedop).
        let batch_undo = [Sembuf {
            sem_num: 0,
            sem_op: 1,
            sem_flg: SEM_UNDO,
        }];
        assert_eq!(
            try_sem_op_batch_nonblock(ns, semid, &batch_undo, 42, 1000, 1000, false),
            None
        );

        // The first owner cancels its only key before adding a different
        // one in the same transaction. The second owner's ledger survives.
        let apply =
            |owner, ops: &[Sembuf]| sem_timedop(ns, semid, ops, None, owner, 1000, 1000, false);
        apply(42, &batch_undo).unwrap();
        apply(43, &batch_undo).unwrap();
        apply(
            42,
            &[
                Sembuf {
                    sem_num: 0,
                    sem_op: -1,
                    sem_flg: SEM_UNDO,
                },
                Sembuf {
                    sem_num: 1,
                    sem_op: 2,
                    sem_flg: SEM_UNDO,
                },
            ],
        )
        .unwrap();
        let values = || sem_ctl_getall(ns, semid, 1000, 1000, false).unwrap();
        assert_eq!(values().as_slice(), &[2, 5]);
        let sem_gen = SEM_TABLE
            .read()
            .get(&semid)
            .unwrap()
            .inner
            .lock()
            .generation;
        assert_eq!(
            commit_sem_undo(42, semid, sem_gen, &mut [(0, 1), (1, -SEM_VMX)]),
            Err(SyscallError::ERANGE)
        );
        exit_sem_undo(42);
        exit_sem_undo(42);
        assert_eq!(values().as_slice(), &[2, 3]);
        exit_sem_undo(43);
        assert_eq!(values().as_slice(), &[1, 3]);

        apply(42, &batch_undo).unwrap();
        apply(43, &batch_undo).unwrap();
        sem_ctl_single(ns, semid, 0, SETVAL, 7, 42, 1000, 1000, false).unwrap();
        exit_sem_undo(42);
        assert_eq!(values().as_slice(), &[7, 3]);
        apply(43, &batch_undo).unwrap();
        sem_ctl_rmid(ns, semid, 1000, false).expect("rmid");
        assert!(!SEM_UNDO_TABLE.lock().contains_key(&43));
    }

    #[test]
    fn mq_notify_pins_identity_and_cleans_up_on_exec_exit_and_drop() {
        let ns = 0x5e02u64;
        let (id, mq) = mq_open_arc(
            ns,
            "peer_audit_mq_notify_test",
            O_CREAT_MQ | O_RDWR_MQ,
            0o600,
            0,
            None,
            1000,
            1000,
            false,
        )
        .expect("mq_open_arc");

        let ev = SigEvent {
            sigev_value: 0,
            sigev_signo: 10, // SIGUSR1
            sigev_notify: SIGEV_SIGNAL,
            _pad: [0; 6],
        };
        mq.set_notify(4242, 777, 11, Some(ev))
            .expect("register mq_notify");
        assert!(ACTIVE_MQ_NOTIFICATIONS.load(Ordering::Acquire) >= 1);

        // Wrong group_id must NOT clear another process's registration.
        cleanup_mq_notify_for_process(4242, 999);
        assert!(mq.inner.lock().notify.is_some());

        // Matching (tgid, group_id) clears registration cleanly.
        cleanup_mq_notify_for_process(4242, 777);
        assert!(mq.inner.lock().notify.is_none());

        // Re-registering after cleanup succeeds (not stuck in EBUSY) and
        // unlinking + dropping balances ACTIVE_MQ_NOTIFICATIONS cleanly.
        mq.set_notify(4242, 778, 12, Some(ev))
            .expect("re-register mq_notify");
        assert!(mq.inner.lock().notify.is_some());
        mq_unlink(ns, "peer_audit_mq_notify_test", 1000, false).expect("mq_unlink");
        drop(mq);
        mq_release_handle(id);
    }

    #[test]
    fn issue_906_sysv_interleaved_claims_keep_quota_and_position() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = 0x9061;
        let id = msg_get(ns, IPC_PRIVATE, 0o600, 1000, 1000, false).unwrap();
        let q = MSG_TABLE.read().get(&id).unwrap().clone();
        q.inner.lock().qbytes = 3;
        let send =
            |kind, data: &[u8]| msg_send(ns, id, kind, data, IPC_NOWAIT, 41, 1000, 1000, false);
        let take = |kind, size, pid| {
            claim_msg(
                ns,
                id,
                size,
                kind,
                MSG_NOERROR | IPC_NOWAIT,
                pid,
                1000,
                1000,
                false,
                false,
            )
            .unwrap()
            .unwrap()
        };
        send(1, b"A").unwrap();
        send(2, b"B").unwrap();
        send(3, b"C").unwrap();

        let tx = q.tx_wait.wake_epoch();
        let pending = take(2, 0, 42);
        assert!(pending.bytes().is_empty());
        assert_eq!(send(4, b"D"), Err(SyscallError::EAGAIN));
        assert_eq!(q.tx_wait.wake_epoch(), tx);

        // Removing A shifts B's slot. The failed copy of B must not undo
        // the successful receive of A or disturb a subsequent send.
        assert_eq!(take(0, 1, 43).commit().as_slice(), b"A");
        assert_ne!(q.tx_wait.wake_epoch(), tx);
        send(4, b"D").unwrap();
        let tx = q.tx_wait.wake_epoch();
        let rtime = q.inner.lock().rtime;
        drop(pending);
        assert_eq!(q.tx_wait.wake_epoch(), tx);
        {
            let inner = q.inner.lock();
            assert_eq!((inner.cbytes, inner.lrpid, inner.rtime), (3, 43, rtime));
        }
        for expected in [b"B", b"C", b"D"] {
            assert_eq!(take(0, 1, 44).commit().as_slice(), expected);
        }
        drop(q);
        msg_ctl_rmid(ns, id, 1000, false).unwrap();
    }

    #[test]
    fn issue_906_mq_interleaved_claims_keep_priority_and_quota() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = 0x9062;
        let name = "issue_906_claims";
        let attr = MqAttr {
            mq_maxmsg: 3,
            mq_msgsize: 1,
            ..Default::default()
        };
        let (id, mq) = mq_open_arc(
            ns,
            name,
            O_CREAT_MQ | O_RDWR_MQ,
            0o660,
            0,
            Some(attr),
            65534,
            65534,
            false,
        )
        .unwrap();
        for owner in [65534, UNMAPPED_IPC_ID] {
            assert_eq!(
                check_mq_dac(
                    owner,
                    owner,
                    0o660,
                    UNMAPPED_IPC_ID,
                    UNMAPPED_IPC_ID,
                    false,
                    true,
                    true
                ),
                Err(SyscallError::EACCES)
            );
        }
        assert_eq!(
            mq_unlink(ns, name, UNMAPPED_IPC_ID, false),
            Err(SyscallError::EPERM)
        );
        mq.timedsend(b"A", 2, true, None).unwrap();
        mq.timedsend(b"B", 2, true, None).unwrap();
        mq.timedsend(b"C", 1, true, None).unwrap();

        let tx = mq.tx_wait.wake_epoch();
        let take = || mq.claim_receive(1, true, None, false).unwrap().unwrap();
        let first = take();
        let second = take();
        let low = take();
        assert_eq!(mq.getattr(false).mq_curmsgs, 3);
        let poll = mq.poll_status(true, true);
        assert!(!poll.readable && !poll.writable);
        assert_eq!(mq.timedsend(b"D", 2, true, None), Err(SyscallError::EAGAIN));
        assert_eq!(mq.tx_wait.wake_epoch(), tx);

        assert_eq!(first.commit().1.as_slice(), b"A");
        assert_ne!(mq.tx_wait.wake_epoch(), tx);
        mq.timedsend(b"D", 2, true, None).unwrap();
        let tx = mq.tx_wait.wake_epoch();
        drop(low);
        drop(second);
        assert_eq!(mq.tx_wait.wake_epoch(), tx);
        assert!(mq.poll_status(true, true).readable);
        for (prio, expected) in [(2, b"B"), (2, b"D"), (1, b"C")] {
            let (actual, data) = mq.timedreceive(1, true, None).unwrap();
            assert_eq!((actual, data.as_slice()), (prio, expected.as_slice()));
        }
        mq_unlink(ns, name, 65534, false).unwrap();
        mq_release_handle_arc(id, Some(mq));
    }

    // Simulate registration after the predicate check and the peer's
    // operation. No scheduler hooks or wake tokens should be needed.
    fn check_mq_wait_epochs() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let ns = 0x5e04;
        let id = msg_get(ns, IPC_PRIVATE, 0o600 | IPC_CREAT, 1000, 1000, false).unwrap();
        let q = MSG_TABLE.read().get(&id).unwrap().clone();
        let mut dst = [core::mem::MaybeUninit::uninit(); 8];
        let check = |queue: &net::WaitQueue, epoch| {
            assert_ne!(queue.wake_epoch(), epoch);
            assert_eq!(queue.wait_since(epoch, Some(1)), net::WaitOutcome::Woken);
        };
        for path in 0..5 {
            let rx = q.rx_wait.wake_epoch();
            assert!(q.inner.lock().msgs.is_empty());
            if path % 2 == 0 {
                try_msg_send_nonblock(ns, id, 1, b"abc", 0, 42, 1000, 1000, false)
                    .unwrap()
                    .unwrap();
            } else {
                msg_send(ns, id, 1, b"abc", 0, 42, 1000, 1000, false).unwrap();
            }
            check(&q.rx_wait, rx);
            let tx = q.tx_wait.wake_epoch();
            try_msg_recv_nonblock_into(
                ns,
                id,
                &mut dst,
                8,
                0,
                MSG_COPY | IPC_NOWAIT,
                42,
                1000,
                1000,
                false,
            )
            .unwrap()
            .unwrap();
            assert_eq!(q.tx_wait.wake_epoch(), tx);
            let max = if path == 2 || path == 4 { 1 } else { 8 };
            match path {
                0 => {
                    try_msg_recv_nonblock_into(ns, id, &mut dst, max, 0, 0, 42, 1000, 1000, false)
                        .unwrap()
                        .unwrap();
                }
                1 | 2 => {
                    try_msg_recv_nonblock(ns, id, max, 0, MSG_NOERROR, 42, 1000, 1000, false)
                        .unwrap()
                        .unwrap();
                }
                _ => {
                    msg_recv(ns, id, max, 0, MSG_NOERROR, 42, 1000, 1000, false).unwrap();
                }
            }
            check(&q.tx_wait, tx);
        }
        drop(q);
        msg_ctl_rmid(ns, id, 1000, false).unwrap();

        let name = "wait_epoch_test";
        let (id, mq) = mq_open_arc(
            ns,
            name,
            O_CREAT_MQ | O_RDWR_MQ,
            0o600,
            0,
            None,
            1000,
            1000,
            false,
        )
        .unwrap();
        let size = mq.inner.lock().msgsize;
        for path in 0..3 {
            let rx = mq.rx_wait.wake_epoch();
            assert!(mq.inner.lock().msgs.is_empty());
            match path {
                0 => mq
                    .try_send_fast_in_fd_lock(b"x", 1, false)
                    .unwrap()
                    .unwrap(),
                1 => mq.try_send_nonblock(b"x", 1, false).unwrap().unwrap(),
                _ => mq.timedsend(b"x", 1, false, None).unwrap(),
            }
            check(&mq.rx_wait, rx);
            let tx = mq.tx_wait.wake_epoch();
            match path {
                0 => {
                    let received = mq.try_receive_fast_into_in_fd_lock(&mut dst, size, false);
                    assert_eq!(received, Some(Ok((1, 1))));
                }
                1 => {
                    mq.try_receive_nonblock(size, false).unwrap().unwrap();
                }
                _ => {
                    mq.timedreceive(size, false, None).unwrap();
                }
            }
            check(&mq.tx_wait, tx);
        }
        // Registered waiters require a wake callback after fd unlock.
        mq.rx_wait.inc_waiters();
        assert!(mq.try_send_fast_in_fd_lock(b"x", 1, false).is_none());
        mq.rx_wait.dec_waiters();
        assert!(mq.inner.lock().msgs.is_empty());
        mq.try_send_nonblock(b"x", 1, false).unwrap().unwrap();
        mq.tx_wait.inc_waiters();
        assert!(mq
            .try_receive_fast_into_in_fd_lock(&mut dst, size, false)
            .is_none());
        mq.tx_wait.dec_waiters();
        assert_eq!(mq.inner.lock().msgs.len(), 1);
        mq.try_receive_nonblock(size, false).unwrap().unwrap();
        mq_unlink(ns, name, 1000, false).unwrap();
        mq_release_handle_arc(id, Some(mq));
    }

    #[test]
    fn sysv_and_posix_mq_limits_and_wait_contract() {
        check_mq_wait_epochs();
        assert_eq!(SHM_MAX_SEGMENTS, 4096);
        assert_eq!(SHM_MAX_SIZE, 4 * 1024 * 1024 * 1024);
        assert_eq!(SEM_MAX_ARRAYS, 32_000);
        assert_eq!(SEM_MAX_NSEMS, 32_000);
        assert_eq!(SEM_MAX_OPS, 500);
        assert_eq!(MSG_MAX_QUEUES, 32_000);
        assert_eq!(MSG_HARD_QBYTES, 16 * 1024 * 1024);
        assert_eq!(MQ_MAX_QUEUES, 256);
        assert_eq!(MQ_HARD_MAXMSG, 65_536);
        assert_eq!(MQ_HARD_MSGSIZE, 16 * 1024 * 1024);
    }

    #[test]
    fn sysv_ids_wrap_recycle_and_skip_live_ids() {
        mm::publish_heap_budgets();
        let hint = AtomicU64::new(i32::MAX as u64 - 2);
        let mut table: AdmittedMap<i32, u8> = AdmittedMap::new(HeapClass::CoreProcess);

        // Pin ID 1 as a live entry so wrap-around must skip it.
        table.try_insert(1, 0).unwrap();

        let id0 = alloc_sysv_id(&hint, &table).unwrap();
        let id1 = alloc_sysv_id(&hint, &table).unwrap();
        let id2 = alloc_sysv_id(&hint, &table).unwrap();
        assert_eq!(id0, i32::MAX - 2);
        assert_eq!(id1, i32::MAX - 1);
        assert_eq!(id2, i32::MAX);

        // Next allocation wraps past i32::MAX -> 1 (occupied) -> 2.
        let wrapped = alloc_sysv_id(&hint, &table).unwrap();
        assert_eq!(wrapped, 2);

        // Create/remove 100 iterations past wrap-around never exhaust the ID space.
        for _ in 0..100 {
            let id = alloc_sysv_id(&hint, &table).unwrap();
            assert_ne!(id, 1);
            table.try_insert(id, 0).unwrap();
            table.remove(&id);
        }
    }

    #[test]
    fn shm_rmid_drops_segment_outside_shm_table_and_keys_locks() {
        use core::sync::atomic::AtomicBool;

        static DROP_SAW_BOTH_UNLOCKED: AtomicBool = AtomicBool::new(false);
        static DROP_HOOK_RAN: AtomicBool = AtomicBool::new(false);

        struct DropHookGuard;
        impl Drop for DropHookGuard {
            fn drop(&mut self) {
                *SHM_SEGMENT_DROP_HOOK.lock() = None;
            }
        }

        fn drop_probe() {
            DROP_HOOK_RAN.store(true, Ordering::Release);
            let mut ok = false;
            // Generous spin budget outlasts any unrelated parallel test's
            // microsecond read lock while still failing cleanly (no hang) if
            // `shm_rmid` itself retained either write lock on this thread.
            for _ in 0..1_000_000 {
                if let Some(_t) = SHM_TABLE.try_write() {
                    if let Some(_k) = SHM_KEYS.try_write() {
                        ok = true;
                        break;
                    }
                }
                core::hint::spin_loop();
            }
            if ok {
                DROP_SAW_BOTH_UNLOCKED.store(true, Ordering::Release);
            }
        }

        mm::publish_heap_budgets();
        let ns = 88_439_12;
        let id = shm_get(
            ns,
            IPC_PRIVATE,
            4096,
            IPC_CREAT | 0o600,
            1,
            1000,
            1000,
            false,
        )
        .expect("create shm segment");

        DROP_HOOK_RAN.store(false, Ordering::Release);
        DROP_SAW_BOTH_UNLOCKED.store(false, Ordering::Release);
        *SHM_SEGMENT_DROP_HOOK.lock() = Some((id, drop_probe));
        let _guard = DropHookGuard;

        shm_rmid(ns, id, 1000, false).expect("shm_rmid");

        drop(_guard);
        assert!(
            DROP_HOOK_RAN.load(Ordering::Acquire),
            "ShmSegment::drop must run on final shm_rmid"
        );
        assert!(
            DROP_SAW_BOTH_UNLOCKED.load(Ordering::Acquire),
            "ShmSegment::drop must run strictly AFTER releasing SHM_TABLE.write() and SHM_KEYS.write()"
        );
    }

    #[test]
    fn reused_sem_id_ignores_stale_sem_undo_generation() {
        mm::publish_heap_budgets();
        let ns1 = 88_439_21;
        let ns2 = 88_439_22;
        let tgid = 88_439_99usize;
        let sem1 = sem_get(ns1, IPC_PRIVATE, 1, IPC_CREAT | 0o600, 1000, 1000, false).unwrap();
        let gen1 = SEM_TABLE.read().get(&sem1).unwrap().inner.lock().generation;
        sem_ctl_single(ns1, sem1, 0, SETVAL, 5, 1, 1000, 1000, false).unwrap();
        let op = [Sembuf {
            sem_num: 0,
            sem_op: -2,
            sem_flg: SEM_UNDO | (IPC_NOWAIT as i16),
        }];
        sem_timedop(ns1, sem1, &op, None, tgid, 1000, 1000, false).unwrap();

        // Snapshot `tgid`'s undo ledger BEFORE `IPC_RMID` and confirm it carries `gen1`.
        let stolen_ledger = {
            let mut tbl = SEM_UNDO_TABLE.lock();
            tbl.remove(&tgid).expect("staged SEM_UNDO ledger")
        };
        assert_eq!(stolen_ledger.get(&(sem1, gen1, 0)), Some(&2));
        sem_ctl_rmid(ns1, sem1, 1000, false).unwrap();

        // Allocate a replacement semaphore in another namespace (may even recycle
        // the `Arc<SemArray>` from `SEM_RECYCLE_POOL`) and verify its generation
        // strictly advances.
        let sem2 = sem_get(ns2, IPC_PRIVATE, 1, IPC_CREAT | 0o600, 1000, 1000, false).unwrap();
        let gen2 = SEM_TABLE.read().get(&sem2).unwrap().inner.lock().generation;
        assert_ne!(gen2, gen1);
        sem_ctl_single(ns2, sem2, 0, SETVAL, 1, 1, 1000, 1000, false).unwrap();

        // Simulate an exiting thread whose pre-RMID undo entry targets `sem2`'s
        // numeric ID with the stale `gen1` generation: `exit_sem_undo_slow` must
        // ignore it rather than mutating the replacement semaphore.
        let mut stale_ledger = SemUndoLedger::new(HeapClass::CoreProcess);
        stale_ledger.try_insert((sem2, gen1, 0), 2).unwrap();
        {
            let mut tbl = SEM_UNDO_TABLE.lock();
            tbl.try_insert(tgid, stale_ledger).unwrap();
            SEM_UNDO_ACTIVE.store(true, Ordering::Release);
        }
        exit_sem_undo_slow(tgid);
        let val = sem_ctl_single(ns2, sem2, 0, GETVAL, 0, 1, 1000, 1000, false).unwrap();
        assert_eq!(val, 1, "stale SEM_UNDO must not mutate recycled semid");
        sem_ctl_rmid(ns2, sem2, 1000, false).unwrap();
    }

    #[test]
    fn shared_anon_resident_pages_tracks_slots_in_o1() {
        mm::publish_heap_budgets();
        let region = crate::fork::SharedAnonRegion::try_new(0x2000_0000, 3 * 0x1000, 3)
            .expect("shared anon region");
        assert_eq!(region.resident_pages(), 0);
        region.with_slot_mut(0, |slot| {
            *slot = Some(crate::fork::SharedPage {
                phys_addr: 0,
                owner: 0,
                secret_aliases: 0,
                is_alias: false,
            });
        });
        assert_eq!(region.resident_pages(), 1);
        region.with_slot_mut(2, |slot| {
            *slot = Some(crate::fork::SharedPage {
                phys_addr: 0,
                owner: 0,
                secret_aliases: 0,
                is_alias: false,
            });
        });
        assert_eq!(region.resident_pages(), 2);
        // Clear slots before drop so synthetic phys_addr 0 is never passed to FrameAllocator.
        region.with_slot_mut(0, |slot| *slot = None);
        region.with_slot_mut(2, |slot| *slot = None);
        assert_eq!(region.resident_pages(), 0);
    }

    /// Regression test for #439 (`ipc-7`): SysV and POSIX MQ object limits are
    /// scoped per IPC namespace, `mq_open` enforces `CAP_SYS_RESOURCE` above
    /// default limits and per-user `RLIMIT_MSGQUEUE`, and `PosixMqQueue`
    /// delivers highest-priority FIFO messages in O(log P).
    #[test]
    fn ipc_7_per_ns_limits_rlimit_msgqueue_cap_sys_resource_and_prio_fifo() {
        // 1) Per-namespace counter isolation: filling ns_a does not block ns_b.
        let ns_ledger = ResourceLedger::new(ResourceClass::PosixMqNs, HeapClass::CoreProcess);
        let mq_policy = QuotaPolicy::per_owner_only(MQ_MAX_QUEUES as u64, false);
        let mut ns_guards = alloc::vec::Vec::with_capacity(MQ_MAX_QUEUES);
        for _ in 0..MQ_MAX_QUEUES {
            ns_guards.push(
                ns_ledger
                    .try_reserve(ResourcePrincipal::ipc_namespace(101), 1, mq_policy)
                    .map_err(map_ipc_ns_ledger_err)
                    .expect("charge ns_a"),
            );
        }
        assert_eq!(
            ns_ledger
                .try_reserve(ResourcePrincipal::ipc_namespace(101), 1, mq_policy)
                .map_err(map_ipc_ns_ledger_err)
                .err(),
            Some(SyscallError::ENOSPC)
        );
        let _ns_b_guard = ns_ledger
            .try_reserve(ResourcePrincipal::ipc_namespace(102), 1, mq_policy)
            .map_err(map_ipc_ns_ledger_err)
            .expect("sibling namespace must remain unaffected");
        assert_eq!(
            ns_ledger.owner_used(OwnerKey::IpcNamespace(101)) as usize,
            MQ_MAX_QUEUES
        );
        assert_eq!(ns_ledger.owner_used(OwnerKey::IpcNamespace(102)), 1);
        drop(_ns_b_guard);
        drop(ns_guards);
        assert_eq!(ns_ledger.owner_used(OwnerKey::IpcNamespace(101)), 0);

        // Same isolation for SHM_MAX_SEGMENTS without allocating 4096 live segments.
        let shm_ledger = ResourceLedger::new(ResourceClass::SysvShmNs, HeapClass::CoreProcess);
        let shm_policy = QuotaPolicy::per_owner_only(SHM_MAX_SEGMENTS as u64, false);
        let _shm_full = shm_ledger
            .try_reserve(
                ResourcePrincipal::ipc_namespace(201),
                SHM_MAX_SEGMENTS as u64,
                shm_policy,
            )
            .map_err(map_ipc_ns_ledger_err)
            .expect("charge shm ns_a");
        assert_eq!(
            shm_ledger
                .try_reserve(ResourcePrincipal::ipc_namespace(201), 1, shm_policy)
                .map_err(map_ipc_ns_ledger_err)
                .err(),
            Some(SyscallError::ENOSPC)
        );
        let _shm_sibling = shm_ledger
            .try_reserve(ResourcePrincipal::ipc_namespace(202), 1, shm_policy)
            .map_err(map_ipc_ns_ledger_err)
            .expect("sibling shm namespace must succeed");

        // 2) Live mq_open: unprivileged caller cannot exceed MQ_DEFAULT_MAXMSG
        //    or MQ_DEFAULT_MSGSIZE without CAP_SYS_RESOURCE, and RLIMIT_MSGQUEUE
        //    blocks over-budget creation with EMFILE and uncharges on unlink/close.
        let ns_a = 0x7101u64;
        let ns_b = 0x7102u64;
        let uid = 61_007u32;
        let oversized_attr = MqAttr {
            mq_flags: 0,
            mq_maxmsg: (MQ_DEFAULT_MAXMSG + 1) as i64,
            mq_msgsize: 64,
            mq_curmsgs: 0,
            _pad: [0; 4],
        };
        assert_eq!(
            mq_open_arc_with_limits(
                ns_a,
                "ipc7_unpriv_oversized",
                O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
                0o600,
                0,
                Some(oversized_attr),
                uid,
                uid,
                uid,
                false,
                false,
                crate::process::DEFAULT_RLIMIT_MSGQUEUE_BYTES,
            )
            .err(),
            Some(SyscallError::EINVAL)
        );

        let small_attr = MqAttr {
            mq_flags: 0,
            mq_maxmsg: 4,
            mq_msgsize: 64,
            mq_curmsgs: 0,
            _pad: [0; 4],
        };
        let single_charge = mq_queue_charge_bytes(4, 64).expect("charge bytes");
        // Budget fits exactly one queue; second must fail with EMFILE.
        let (id1, mq1) = mq_open_arc_with_limits(
            ns_a,
            "ipc7_rlim_1",
            O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
            0o600,
            0,
            Some(small_attr),
            uid,
            uid,
            uid,
            false,
            false,
            single_charge,
        )
        .expect("first mq within RLIMIT_MSGQUEUE");
        assert_eq!(mq_user_used_bytes(uid), single_charge);
        assert_eq!(mq_ns_count(ns_a), 1);
        assert_eq!(
            mq_open_arc_with_limits(
                ns_b,
                "ipc7_rlim_2",
                O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
                0o600,
                0,
                Some(small_attr),
                uid,
                uid,
                uid,
                false,
                false,
                single_charge,
            )
            .err(),
            Some(SyscallError::EMFILE)
        );

        // Privileged CAP_SYS_RESOURCE succeeds with maxmsg > MQ_DEFAULT_MAXMSG.
        let priv_attr = MqAttr {
            mq_flags: 0,
            mq_maxmsg: 16,
            mq_msgsize: 64,
            mq_curmsgs: 0,
            _pad: [0; 4],
        };
        let (id_priv, mq_priv) = mq_open_arc_with_limits(
            ns_b,
            "ipc7_priv_queue",
            O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
            0o600,
            0,
            Some(priv_attr),
            uid + 1,
            uid + 1,
            uid + 1,
            false,
            true,
            crate::process::DEFAULT_RLIMIT_MSGQUEUE_BYTES,
        )
        .expect("CAP_SYS_RESOURCE allows > MQ_DEFAULT_MAXMSG");

        // 3) Per-priority FIFO ordering across mixed priorities on PosixMqQueue.
        mq_priv.timedsend(b"p1_a", 1, true, None).unwrap();
        mq_priv.timedsend(b"p5_a", 5, true, None).unwrap();
        mq_priv.timedsend(b"p5_b", 5, true, None).unwrap();
        mq_priv.timedsend(b"p9_a", 9, true, None).unwrap();
        mq_priv.timedsend(b"p1_b", 1, true, None).unwrap();
        let expected: &[(u32, &[u8])] = &[
            (9, b"p9_a"),
            (5, b"p5_a"),
            (5, b"p5_b"),
            (1, b"p1_a"),
            (1, b"p1_b"),
        ];
        for &(exp_prio, exp_bytes) in expected {
            let (prio, data) = mq_priv.timedreceive(64, true, None).unwrap();
            assert_eq!((prio, data.as_slice()), (exp_prio, exp_bytes));
        }
        assert!(mq_priv.inner.lock().msgs.is_empty());

        // Cleanup uncharges both MQ_NS_LEDGER and MQ_USER_BYTES_LEDGER to 0.
        mq_unlink(ns_a, "ipc7_rlim_1", uid, false).unwrap();
        mq_release_handle_arc(id1, Some(mq1));
        mq_unlink(ns_b, "ipc7_priv_queue", uid + 1, false).unwrap();
        mq_release_handle_arc(id_priv, Some(mq_priv));
        assert_eq!(mq_user_used_bytes(uid), 0);
        assert_eq!(mq_user_used_bytes(uid + 1), 0);
        assert_eq!(mq_ns_count(ns_a), 0);
        assert_eq!(mq_ns_count(ns_b), 0);
    }

    #[test]
    fn issue_906_mq_notify_delivered_when_waiting_receiver_withdraws_after_rollback() {
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let ns = 0x9060_4481u64;
        let attr = MqAttr {
            mq_maxmsg: 4,
            mq_msgsize: 64,
            ..Default::default()
        };
        let (id, mq) = mq_open_arc(
            ns,
            "issue_906_withdraw_notify",
            O_CREAT_MQ | O_EXCL_MQ | O_RDWR_MQ,
            0o600,
            0,
            Some(attr),
            9061,
            9061,
            false,
        )
        .expect("create test queue");
        let ev = SigEvent {
            sigev_value: 0x906,
            sigev_signo: 0,
            sigev_notify: SIGEV_NONE,
            _pad: [0; 6],
        };

        // Case 1: sole message claimed, notify armed, 1 waiting receiver present.
        // Rollback transitions ready_len 0 -> 1 while waiting_receivers == 1;
        // notify is deferred until the waiting receiver withdraws (ETIMEDOUT/EINTR).
        mq.timedsend(b"msg1", 5, true, None).unwrap();
        let claim = mq.claim_receive(64, true, None, false).unwrap().unwrap();
        mq.set_notify(9061, 777, 1, Some(ev)).unwrap();
        mq.inner.lock().waiting_receivers = 1;
        assert!(mq.try_send_fast_in_fd_lock(b"skip", 1, true).is_none());
        drop(claim);
        {
            let inner = mq.inner.lock();
            assert!(inner.msgs.has_ready());
            assert!(inner.notify.is_some());
            assert!(inner.notify_deferred.is_some());
        }
        mq.withdraw_waiting_receiver();
        {
            let inner = mq.inner.lock();
            assert_eq!(inner.waiting_receivers, 0);
            assert!(
                inner.notify.is_none(),
                "withdrawing last waiter must fire deferred notify"
            );
            assert!(inner.notify_deferred.is_none());
        }
        let _ = mq.timedreceive(64, true, None).unwrap();

        // Case 2: 2 waiting receivers present; rollback defers notify; first waiter
        // withdraws (notify stays armed for remaining waiter); remaining waiter
        // consumes the message (clears notify_deferred, keeps notify armed per POSIX).
        mq.timedsend(b"msg2", 5, true, None).unwrap();
        let claim2 = mq.claim_receive(64, true, None, false).unwrap().unwrap();
        mq.set_notify(9061, 777, 1, Some(ev)).unwrap();
        mq.inner.lock().waiting_receivers = 2;
        drop(claim2);
        mq.withdraw_waiting_receiver();
        {
            let inner = mq.inner.lock();
            assert_eq!(inner.waiting_receivers, 1);
            assert!(inner.notify.is_some());
            assert!(inner.notify_deferred.is_some());
        }
        // Remaining waiter claims and commits the message.
        mq.inner.lock().waiting_receivers = 0;
        let _ = mq.timedreceive(64, true, None).unwrap();
        {
            let inner = mq.inner.lock();
            assert!(
                inner.notify.is_some(),
                "consuming message keeps notify armed"
            );
            assert!(inner.notify_deferred.is_none());
        }

        // Case 3: Cross-process SIGEV_SIGNAL preserves original sender credentials
        // across both multi-message provisional-claim rollback and waiter withdrawal.
        mq.set_notify(9061, 777, 1, None).unwrap();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let prev_pid = crate::process::current_pid();
        let [sender_pid, receiver_pid, target_pid] = crate::process::reserve_test_pids();
        let sender_arc = crate::process::Process::try_new_pcb(
            sender_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("mq-sender", ""),
            120,
        )
        .unwrap();
        let receiver_arc = crate::process::Process::try_new_pcb(
            receiver_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("mq-recv", ""),
            120,
        )
        .unwrap();
        let target_arc = crate::process::Process::try_new_pcb(
            target_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("mq-target", ""),
            120,
        )
        .unwrap();
        sender_arc.lock().state = crate::process::ProcessState::Running;
        receiver_arc.lock().state = crate::process::ProcessState::Running;
        {
            let mut t = target_arc.lock();
            t.state = crate::process::ProcessState::Running;
            t.blocked |= crate::signal::Signal::SIGUSR1.bit();
        }
        sender_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| c.uid = 2001);
        receiver_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| c.uid = 3002);
        crate::process::insert_process_for_test(sender_pid, Arc::clone(&sender_arc));
        crate::process::insert_process_for_test(receiver_pid, Arc::clone(&receiver_arc));
        crate::process::insert_process_for_test(target_pid, Arc::clone(&target_arc));
        let (target_group, target_exec_gen) = {
            let t = target_arc.lock();
            (t.thread_group.id(), t.mm.exec_gen())
        };
        let sig_ev = SigEvent {
            sigev_value: 0x1234_9060,
            sigev_signo: crate::signal::Signal::SIGUSR1.as_i32(),
            sigev_notify: SIGEV_SIGNAL,
            _pad: [0; 6],
        };

        // 3a: 2 messages sent by sender_pid while receiver_pid is waiting.
        // receiver_pid wakes, provisionally claims msg 1, and rolls back (EFAULT)
        // while msg 2 is still ready -> deferred notify fires with sender_pid/2001.
        mq.set_notify(target_pid, target_group, target_exec_gen, Some(sig_ev))
            .unwrap();
        mq.inner.lock().waiting_receivers = 1;
        crate::process::set_current_pid(Some(sender_pid));
        mq.timedsend(b"m1", 5, true, None).unwrap();
        mq.timedsend(b"m2", 5, true, None).unwrap();
        crate::process::set_current_pid(Some(receiver_pid));
        mq.inner.lock().waiting_receivers = 0;
        let claim_fault = mq.claim_receive(64, true, None, false).unwrap().unwrap();
        assert!(mq.inner.lock().notify_deferred.is_some());
        drop(claim_fault);
        assert!(mq.inner.lock().notify.is_none());
        {
            let mut t = target_arc.lock();
            let (sig, info) = t
                .take_pending_for_sigwait(crate::signal::Signal::SIGUSR1.bit())
                .expect("SIGUSR1 siginfo queued on rollback");
            assert_eq!(sig, crate::signal::Signal::SIGUSR1);
            assert_eq!(info.code, crate::signal::SI_MESGQ);
            assert_eq!(info.pid, sender_pid as i32);
            assert_eq!(info.uid, 2001);
            assert_eq!(info.value, 0x1234_9060);
        }
        let _ = mq.timedreceive(64, true, None).unwrap();
        let _ = mq.timedreceive(64, true, None).unwrap();

        // 3b: 1 message sent by sender_pid while receiver_pid is waiting;
        // receiver_pid withdraws -> SIGUSR1 reports sender_pid/2001, not receiver_pid/3002.
        mq.set_notify(target_pid, target_group, target_exec_gen, Some(sig_ev))
            .unwrap();
        mq.inner.lock().waiting_receivers = 1;
        crate::process::set_current_pid(Some(sender_pid));
        mq.timedsend(b"m3", 5, true, None).unwrap();
        crate::process::set_current_pid(Some(receiver_pid));
        mq.withdraw_waiting_receiver();
        {
            let mut t = target_arc.lock();
            let (sig, info) = t
                .take_pending_for_sigwait(crate::signal::Signal::SIGUSR1.bit())
                .expect("SIGUSR1 siginfo queued on withdrawal");
            assert_eq!(sig, crate::signal::Signal::SIGUSR1);
            assert_eq!(info.code, crate::signal::SI_MESGQ);
            assert_eq!(info.pid, sender_pid as i32);
            assert_eq!(info.uid, 2001);
        }
        let _ = mq.timedreceive(64, true, None).unwrap();

        crate::process::set_current_pid(prev_pid);
        // 3c: Older claim commit must NOT clear a newer epoch's deferred notify.
        let [sender2_pid] = crate::process::reserve_test_pids();
        let sender2_arc = crate::process::Process::try_new_pcb(
            sender2_pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("mq-sender2", ""),
            120,
        )
        .unwrap();
        sender2_arc.lock().state = crate::process::ProcessState::Running;
        sender2_arc
            .lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| c.uid = 2002);
        crate::process::insert_process_for_test(sender2_pid, Arc::clone(&sender2_arc));

        crate::process::set_current_pid(Some(sender_pid));
        mq.timedsend(b"old", 5, true, None).unwrap();
        let old_claim = mq.claim_receive(64, true, None, false).unwrap().unwrap();
        mq.set_notify(target_pid, target_group, target_exec_gen, Some(sig_ev))
            .unwrap();
        mq.inner.lock().waiting_receivers = 1;
        crate::process::set_current_pid(Some(sender2_pid));
        mq.timedsend(b"new", 5, true, None).unwrap();
        // Committing old_claim (epoch N) must not clear epoch N+1's deferred notify.
        let _ = old_claim.commit();
        assert!(mq.inner.lock().notify_deferred.is_some());
        crate::process::set_current_pid(Some(receiver_pid));
        mq.withdraw_waiting_receiver();
        {
            let mut t = target_arc.lock();
            let (sig, info) = t
                .take_pending_for_sigwait(crate::signal::Signal::SIGUSR1.bit())
                .expect("newer deferred notify must survive older claim commit");
            assert_eq!(sig, crate::signal::Signal::SIGUSR1);
            assert_eq!(info.pid, sender2_pid as i32);
            assert_eq!(info.uid, 2002);
        }
        let _ = mq.timedreceive(64, true, None).unwrap();

        // 3d: Fresh 0 -> 1 transition by sender2 while sender1's message is provisionally
        // claimed must attribute SIGUSR1 to sender2, NOT sender1's older deferred state.
        mq.set_notify(target_pid, target_group, target_exec_gen, Some(sig_ev))
            .unwrap();
        mq.inner.lock().waiting_receivers = 1;
        crate::process::set_current_pid(Some(sender_pid));
        mq.timedsend(b"s1", 5, true, None).unwrap();
        crate::process::set_current_pid(Some(receiver_pid));
        mq.inner.lock().waiting_receivers = 0;
        let claim_s1 = mq.claim_receive(64, true, None, false).unwrap().unwrap();
        crate::process::set_current_pid(Some(sender2_pid));
        mq.timedsend(b"s2", 5, true, None).unwrap();
        {
            let mut t = target_arc.lock();
            let (sig, info) = t
                .take_pending_for_sigwait(crate::signal::Signal::SIGUSR1.bit())
                .expect("fresh 0->1 transition must fire SIGUSR1");
            assert_eq!(sig, crate::signal::Signal::SIGUSR1);
            assert_eq!(info.pid, sender2_pid as i32);
            assert_eq!(info.uid, 2002);
        }
        let _ = claim_s1.commit();
        let _ = mq.timedreceive(64, true, None).unwrap();

        // 3e: Fast-send preserves sender credentials across later notify registration + rollback.
        assert_eq!(
            mq.try_send_fast_in_fd_lock_with_sender(
                b"fast",
                5,
                true,
                Some(MqNotifySender::new(sender2_pid, 2002)),
            ),
            Some(Ok(()))
        );
        let claim_fast = mq.claim_receive(64, true, None, false).unwrap().unwrap();
        mq.set_notify(target_pid, target_group, target_exec_gen, Some(sig_ev))
            .unwrap();
        crate::process::set_current_pid(Some(receiver_pid));
        drop(claim_fast);
        {
            let mut t = target_arc.lock();
            let (sig, info) = t
                .take_pending_for_sigwait(crate::signal::Signal::SIGUSR1.bit())
                .expect("fast-send rollback must report original sender");
            assert_eq!(sig, crate::signal::Signal::SIGUSR1);
            assert_eq!(info.pid, sender2_pid as i32);
            assert_eq!(info.uid, 2002);
        }
        let _ = mq.timedreceive(64, true, None).unwrap();

        crate::process::set_current_pid(prev_pid);
        crate::process::remove_process_for_test(sender2_pid, &sender2_arc);
        crate::process::remove_process_for_test(sender_pid, &sender_arc);
        crate::process::remove_process_for_test(receiver_pid, &receiver_arc);
        crate::process::remove_process_for_test(target_pid, &target_arc);

        // Expired-deadline claim_receive cleanly withdraws without stranding waiting_receivers.
        assert_eq!(
            mq.claim_receive(64, false, Some(0), true).map(|_| ()),
            Err(SyscallError::ETIMEDOUT)
        );
        assert_eq!(mq.inner.lock().waiting_receivers, 0);

        mq_unlink(ns, "issue_906_withdraw_notify", 9061, false).unwrap();
        mq_release_handle_arc(id, Some(mq));
    }
}

#[cfg(test)]
#[path = "regression_tests/ipc_mq_rlimit_uid.rs"]
mod mq_rlimit_uid_regression_tests;
