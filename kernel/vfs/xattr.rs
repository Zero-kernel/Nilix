//! VFS extended attributes (`xattr(7)`) store.
//!
//! Provides Linux-compatible `user.*`, `trusted.*`, `security.*`, and `system.*`
//! extended attributes keyed by canonical `(fs_id, ino)` across VFS filesystems,
//! using fallible `mm::AdmittedMap` / `mm::AdmittedVec` storage under
//! `HeapClass::Vfs` with strict per-inode and global byte limits.

use core::sync::atomic::{AtomicUsize, Ordering};
use kernel_core::syscall::SyscallError;
use mm::{AdmittedMap, AdmittedString, AdmittedVec, HeapClass};
use spin::RwLock;

/// Linux `XATTR_CREATE` / `XATTR_REPLACE` flags.
pub const XATTR_CREATE: u32 = 0x1;
pub const XATTR_REPLACE: u32 = 0x2;

/// Linux `XATTR_NAME_MAX` (255 bytes excluding NUL).
pub const XATTR_NAME_MAX: usize = 255;
/// Linux `XATTR_SIZE_MAX` (64 KiB per attribute value).
pub const XATTR_SIZE_MAX: usize = 65_536;
/// Linux `XATTR_LIST_MAX` (64 KiB total list buffer).
pub const XATTR_LIST_MAX: usize = 65_536;
/// Maximum distinct xattrs per inode (Linux 7.x-aligned DoS cap).
const MAX_XATTRS_PER_INODE: usize = 512;
/// Global xattr payload budget baseline at 1x scale (2 MiB, scales up to 32 MiB with RAM).
const MAX_TOTAL_XATTR_BYTES: usize = 2 * 1024 * 1024;
const MAX_TOTAL_XATTR_BYTES_CEILING: usize = 32 * 1024 * 1024;
/// Maximum share of the global xattr budget any single host UID may occupy (1/4).
/// Prevents one unprivileged user from exhausting the global budget and causing
/// `ENOSPC` for other users or containers.
const MAX_PER_UID_XATTR_DIVISOR: usize = 4;

#[inline]
fn runtime_max_total_xattr_bytes() -> usize {
    MAX_TOTAL_XATTR_BYTES
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_TOTAL_XATTR_BYTES_CEILING)
}

#[inline]
fn runtime_max_uid_xattr_bytes() -> usize {
    (runtime_max_total_xattr_bytes() / MAX_PER_UID_XATTR_DIVISOR).max(XATTR_SIZE_MAX)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XattrNamespace {
    User,
    Trusted,
    Security,
    System,
}

// The ACL codec is available but DAC still uses mode bits. Until access
// checks, chmod synchronization and default inheritance are wired together,
// neither ACL may be stored or reported as an effective policy. This guard
// also applies to internal callers that bypass syscall classification.
fn require_supported_xattr(name: &str) -> Result<(), SyscallError> {
    if crate::posix_acl::is_posix_acl_xattr(name) {
        return Err(SyscallError::EOPNOTSUPP);
    }
    Ok(())
}

/// Validate and classify an extended attribute name per Linux `xattr(7)`.
pub fn classify_xattr_name(name: &str) -> Result<XattrNamespace, SyscallError> {
    if name.is_empty() || name.len() > XATTR_NAME_MAX || name.as_bytes().contains(&0) {
        return Err(SyscallError::ERANGE);
    }
    let Some((prefix, suffix)) = name.split_once('.') else {
        return Err(SyscallError::EOPNOTSUPP);
    };
    if suffix.is_empty() {
        return Err(SyscallError::EINVAL);
    }
    require_supported_xattr(name)?;
    match prefix {
        "user" => Ok(XattrNamespace::User),
        "trusted" => Ok(XattrNamespace::Trusted),
        "security" => Ok(XattrNamespace::Security),
        "system" => Ok(XattrNamespace::System),
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

#[derive(Debug)]
struct XattrKey(AdmittedString);

impl XattrKey {
    #[inline]
    fn try_from_str(s: &str) -> Result<Self, SyscallError> {
        AdmittedString::try_from_str(HeapClass::Vfs, s)
            .map(Self)
            .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    fn as_str(&self) -> &str {
        self.0.as_str()
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
}

impl core::borrow::Borrow<str> for XattrKey {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for XattrKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for XattrKey {}

impl PartialOrd for XattrKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for XattrKey {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

struct XattrEntry {
    /// Host UID charged for user-initiated `setxattr(2)` / `io_uring` writes,
    /// or `None` for kernel-internal filesystem metadata (e.g. OverlayFS
    /// opaque/metacopy/redirect markers), which must not nest credential
    /// authorization locks or fail due to a user's per-UID xattr quota.
    owner_uid: Option<u32>,
    value: AdmittedVec<u8>,
}

struct XattrStore {
    inodes: AdmittedMap<(u64, u64), AdmittedMap<XattrKey, XattrEntry>>,
    uid_bytes: AdmittedMap<u32, usize>,
    total_bytes: usize,
}

impl XattrStore {
    const fn new() -> Self {
        Self {
            inodes: AdmittedMap::new(HeapClass::Vfs),
            uid_bytes: AdmittedMap::new(HeapClass::Vfs),
            total_bytes: 0,
        }
    }

    #[inline]
    fn uid_used(&self, uid: u32) -> usize {
        self.uid_bytes.get(&uid).copied().unwrap_or(0)
    }
}

#[inline]
fn sub_uid_bytes_map(uid_bytes: &mut AdmittedMap<u32, usize>, uid: u32, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let remove_uid = if let Some(used) = uid_bytes.get_mut(&uid) {
        *used = used.saturating_sub(bytes);
        *used == 0
    } else {
        false
    };
    if remove_uid {
        let _ = uid_bytes.remove(&uid);
    }
}

static XATTR_STORE: RwLock<XattrStore> = RwLock::new(XattrStore::new());
/// Fast-path count of inodes currently carrying at least one xattr so normal
/// unlink/drop paths skip acquiring `XATTR_STORE` when zero xattrs exist.
static XATTR_ACTIVE_INODES: AtomicUsize = AtomicUsize::new(0);

/// Bounded per-inode `file_getattr(468)` / `file_setattr(469)` extended
/// fsxattr store (cleared automatically alongside xattrs on inode reclamation).
const FILE_ATTR_MAX_INODES: usize = 4096;
static FILE_ATTR_STORE: RwLock<AdmittedMap<(u64, u64), kernel_core::syscall::VfsFileAttr>> =
    RwLock::new(AdmittedMap::new(HeapClass::Vfs));
static FILE_ATTR_ACTIVE_INODES: AtomicUsize = AtomicUsize::new(0);

/// Read per-inode extended file attributes (`file_getattr`).
pub fn store_file_getattr(fs_id: u64, ino: u64) -> kernel_core::syscall::VfsFileAttr {
    if FILE_ATTR_ACTIVE_INODES.load(Ordering::Relaxed) == 0 {
        return kernel_core::syscall::VfsFileAttr::default();
    }
    FILE_ATTR_STORE
        .read()
        .get(&(fs_id, ino))
        .copied()
        .unwrap_or_default()
}

/// Update per-inode extended file attributes (`file_setattr`).
pub fn store_file_setattr(
    fs_id: u64,
    ino: u64,
    attr: kernel_core::syscall::VfsFileAttr,
) -> Result<(), SyscallError> {
    let mut store = FILE_ATTR_STORE.write();
    if attr.fa_xflags == 0 && attr.fa_extsize == 0 && attr.fa_projid == 0 && attr.fa_cowextsize == 0
    {
        if store.remove(&(fs_id, ino)).is_some() {
            FILE_ATTR_ACTIVE_INODES.store(store.len(), Ordering::Release);
        }
        return Ok(());
    }
    if store.get(&(fs_id, ino)).is_none() && store.len() >= FILE_ATTR_MAX_INODES {
        return Err(SyscallError::ENOSPC);
    }
    store
        .try_insert((fs_id, ino), attr)
        .map_err(|_| SyscallError::ENOMEM)?;
    FILE_ATTR_ACTIVE_INODES.store(store.len(), Ordering::Release);
    Ok(())
}

/// Remove all extended attributes and extended file attributes associated with `(fs_id, ino)`.
#[inline]
pub fn purge_inode_xattrs(fs_id: u64, ino: u64) {
    if FILE_ATTR_ACTIVE_INODES.load(Ordering::Relaxed) != 0 {
        let mut attrs = FILE_ATTR_STORE.write();
        if attrs.remove(&(fs_id, ino)).is_some() {
            FILE_ATTR_ACTIVE_INODES.store(attrs.len(), Ordering::Release);
        }
    }
    if XATTR_ACTIVE_INODES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut store = XATTR_STORE.write();
    if let Some(removed) = store.inodes.remove(&(fs_id, ino)) {
        let mut freed = 0usize;
        for (k, entry) in removed.iter() {
            let entry_bytes = k.len().saturating_add(entry.value.len());
            freed = freed.saturating_add(entry_bytes);
            if let Some(uid) = entry.owner_uid {
                sub_uid_bytes_map(&mut store.uid_bytes, uid, entry_bytes);
            }
        }
        store.total_bytes = store.total_bytes.saturating_sub(freed);
        XATTR_ACTIVE_INODES.store(store.inodes.len(), Ordering::Release);
    }
}

/// Remove all extended attributes and extended file attributes associated with
/// an entire unmounted filesystem (`fs_id`). Allocation-free.
pub fn purge_fs_xattrs(fs_id: u64) {
    if FILE_ATTR_ACTIVE_INODES.load(Ordering::Relaxed) != 0 {
        let mut attrs = FILE_ATTR_STORE.write();
        attrs.retain(|(fid, _), _| *fid != fs_id);
        FILE_ATTR_ACTIVE_INODES.store(attrs.len(), Ordering::Release);
    }
    if XATTR_ACTIVE_INODES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut store = XATTR_STORE.write();
    let XattrStore {
        inodes,
        uid_bytes,
        total_bytes,
    } = &mut *store;
    let mut freed = 0usize;
    inodes.retain(|(fid, _), map| {
        if *fid == fs_id {
            for (k, entry) in map.iter() {
                let entry_bytes = k.len().saturating_add(entry.value.len());
                freed = freed.saturating_add(entry_bytes);
                if let Some(uid) = entry.owner_uid {
                    sub_uid_bytes_map(uid_bytes, uid, entry_bytes);
                }
            }
            false
        } else {
            true
        }
    });
    *total_bytes = total_bytes.saturating_sub(freed);
    XATTR_ACTIVE_INODES.store(inodes.len(), Ordering::Release);
}

/// Set or replace a kernel-internal extended attribute on `(fs_id, ino)`
/// (e.g. OverlayFS opaque/metacopy/redirect metadata).
///
/// Exempt from per-UID user quotas and avoids acquiring credential locks inside
/// active VFS operations (preventing nested `begin_authorization()` deadlocks
/// and OverlayFS rename rollback metadata loss), while still enforcing global
/// byte, per-inode count, and heap-admission limits.
pub fn store_setxattr(
    fs_id: u64,
    ino: u64,
    name: &str,
    value: &[u8],
    flags: u32,
) -> Result<(), SyscallError> {
    store_setxattr_inner(fs_id, ino, name, value, flags, None)
}

/// Set or replace a user-initiated extended attribute on `(fs_id, ino)`,
/// charging the explicitly authorized host UID `owner_uid` (e.g. from
/// `OperationContext` for both synchronous syscalls and deferred `io_uring`
/// operations).
pub fn store_setxattr_for_uid(
    fs_id: u64,
    ino: u64,
    name: &str,
    value: &[u8],
    flags: u32,
    owner_uid: u32,
) -> Result<(), SyscallError> {
    store_setxattr_inner(fs_id, ino, name, value, flags, Some(owner_uid))
}

fn store_setxattr_inner(
    fs_id: u64,
    ino: u64,
    name: &str,
    value: &[u8],
    flags: u32,
    owner_uid: Option<u32>,
) -> Result<(), SyscallError> {
    if (flags & !(XATTR_CREATE | XATTR_REPLACE)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if value.len() > XATTR_SIZE_MAX {
        return Err(SyscallError::E2BIG);
    }
    require_supported_xattr(name)?;

    let max_total = runtime_max_total_xattr_bytes();
    let max_uid = runtime_max_uid_xattr_bytes();

    // Deferred drops released strictly outside `XATTR_STORE.write()`.
    let mut retired_uid = None;
    let mut retired_inode = None;
    let mut retired_inodes = None;
    let mut displaced_val = None;

    let res: Result<(), SyscallError> = (|| {
        let mut store = XATTR_STORE.write();
        let existing_meta = store
            .inodes
            .get(&(fs_id, ino))
            .and_then(|inode_map| inode_map.get(name))
            .map(|entry| (entry.owner_uid, entry.value.len()));
        if let Some((old_uid, old_len)) = existing_meta {
            if (flags & XATTR_CREATE) != 0 {
                return Err(SyscallError::EEXIST);
            }
            let new_total = store
                .total_bytes
                .saturating_sub(old_len)
                .saturating_add(value.len());
            if new_total > max_total {
                return Err(SyscallError::ENOSPC);
            }
            let old_entry_bytes = name.len().saturating_add(old_len);
            let new_entry_bytes = name.len().saturating_add(value.len());
            if let Some(new_uid) = owner_uid {
                let new_uid_used = if old_uid == Some(new_uid) {
                    store
                        .uid_used(new_uid)
                        .saturating_sub(old_len)
                        .saturating_add(value.len())
                } else {
                    store.uid_used(new_uid).saturating_add(new_entry_bytes)
                };
                if new_uid_used > max_uid {
                    return Err(SyscallError::ENOSPC);
                }
            }

            let replacement_vec = if old_len == value.len() {
                None
            } else {
                Some(
                    AdmittedVec::try_copy_from_slice(HeapClass::Vfs, value)
                        .map_err(|_| SyscallError::ENOMEM)?,
                )
            };

            let prepared_uid = if let Some(new_uid) = owner_uid {
                let uid_delta = if old_uid != Some(new_uid) {
                    new_entry_bytes
                } else {
                    value.len().saturating_sub(old_len)
                };
                if uid_delta > 0 && !store.uid_bytes.contains_key(&new_uid) {
                    store
                        .uid_bytes
                        .prepare_capacity_for(1)
                        .map_err(|_| SyscallError::ENOMEM)?
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(prepared) = prepared_uid {
                retired_uid = Some(
                    store
                        .uid_bytes
                        .install_prepared_deferred(prepared)
                        .map_err(|_| SyscallError::ENOMEM)?,
                );
            }

            if old_uid != owner_uid {
                if let Some(new_uid) = owner_uid {
                    if new_entry_bytes > 0 {
                        if let Some(used) = store.uid_bytes.get_mut(&new_uid) {
                            *used = used.saturating_add(new_entry_bytes);
                        } else {
                            let _ = store
                                .uid_bytes
                                .insert_unique_reserved(new_uid, new_entry_bytes);
                        }
                    }
                }
                if let Some(prev_uid) = old_uid {
                    sub_uid_bytes_map(&mut store.uid_bytes, prev_uid, old_entry_bytes);
                }
            } else if let Some(uid) = owner_uid {
                if value.len() > old_len {
                    let inc = value.len() - old_len;
                    if let Some(used) = store.uid_bytes.get_mut(&uid) {
                        *used = used.saturating_add(inc);
                    } else {
                        let _ = store.uid_bytes.insert_unique_reserved(uid, inc);
                    }
                } else if old_len > value.len() {
                    sub_uid_bytes_map(&mut store.uid_bytes, uid, old_len - value.len());
                }
            }

            if let Some(existing) = store
                .inodes
                .get_mut(&(fs_id, ino))
                .and_then(|inode_map| inode_map.get_mut(name))
            {
                existing.owner_uid = owner_uid;
                if let Some(val_vec) = replacement_vec {
                    displaced_val = Some(core::mem::replace(&mut existing.value, val_vec));
                } else {
                    existing.value.as_mut_slice().copy_from_slice(value);
                }
            }
            store.total_bytes = new_total;
        } else {
            if (flags & XATTR_REPLACE) != 0 {
                return Err(SyscallError::ENODATA);
            }
            let add_bytes = name.len().saturating_add(value.len());
            if store.total_bytes.saturating_add(add_bytes) > max_total {
                return Err(SyscallError::ENOSPC);
            }
            if let Some(uid) = owner_uid {
                if store.uid_used(uid).saturating_add(add_bytes) > max_uid {
                    return Err(SyscallError::ENOSPC);
                }
            }
            if let Some(inode_map) = store.inodes.get(&(fs_id, ino)) {
                if inode_map.len() >= MAX_XATTRS_PER_INODE {
                    return Err(SyscallError::ENOSPC);
                }
            }
            let key_str = XattrKey::try_from_str(name)?;
            let val_vec = AdmittedVec::try_copy_from_slice(HeapClass::Vfs, value)
                .map_err(|_| SyscallError::ENOMEM)?;
            let entry = XattrEntry {
                owner_uid,
                value: val_vec,
            };

            // Phase 1: Prepare ALL fallible backing allocations BEFORE mutating
            // either `store.uid_bytes` or `store.inodes`. On any OOM, all
            // prepared reservations drop cleanly without leaving enlarged
            // backing capacity or leaked heap charges behind.
            let prepared_uid = match owner_uid {
                Some(uid) if add_bytes > 0 && !store.uid_bytes.contains_key(&uid) => store
                    .uid_bytes
                    .prepare_capacity_for(1)
                    .map_err(|_| SyscallError::ENOMEM)?,
                _ => None,
            };

            if let Some(inode_map_ref) = store.inodes.get(&(fs_id, ino)) {
                let prepared_inode = inode_map_ref
                    .prepare_capacity_for(1)
                    .map_err(|_| SyscallError::ENOMEM)?;

                // Phase 2: Publish prepared backings and insert reserved entries.
                let installed_inode = if let Some(prepared) = prepared_inode {
                    Some(
                        store
                            .inodes
                            .get_mut(&(fs_id, ino))
                            .ok_or(SyscallError::ENOMEM)?
                            .install_prepared_deferred(prepared)
                            .map_err(|_| SyscallError::ENOMEM)?,
                    )
                } else {
                    None
                };
                let installed_uid = if let Some(prepared) = prepared_uid {
                    match store.uid_bytes.install_prepared_deferred(prepared) {
                        Ok(ret) => Some(ret),
                        Err(_) => {
                            if let Some(ret) = installed_inode {
                                if let Some(inode_map) = store.inodes.get_mut(&(fs_id, ino)) {
                                    retired_inode = Some(
                                        inode_map
                                            .restore_retired_deferred(ret)
                                            .unwrap_or_else(|r| r),
                                    );
                                }
                            }
                            return Err(SyscallError::ENOMEM);
                        }
                    }
                } else {
                    None
                };
                retired_inode = installed_inode;
                retired_uid = installed_uid;

                let inode_map = store
                    .inodes
                    .get_mut(&(fs_id, ino))
                    .ok_or(SyscallError::ENOMEM)?;
                if inode_map.insert_unique_reserved(key_str, entry).is_err() {
                    return Err(SyscallError::ENOMEM);
                }
            } else {
                let mut new_inode_map = AdmittedMap::new(HeapClass::Vfs);
                new_inode_map
                    .try_insert(key_str, entry)
                    .map_err(|_| SyscallError::ENOMEM)?;
                let prepared_inodes = store
                    .inodes
                    .prepare_capacity_for(1)
                    .map_err(|_| SyscallError::ENOMEM)?;

                // Phase 2: Publish prepared backings and insert reserved entries.
                let installed_inodes = if let Some(prepared) = prepared_inodes {
                    Some(
                        store
                            .inodes
                            .install_prepared_deferred(prepared)
                            .map_err(|_| SyscallError::ENOMEM)?,
                    )
                } else {
                    None
                };
                let installed_uid = if let Some(prepared) = prepared_uid {
                    match store.uid_bytes.install_prepared_deferred(prepared) {
                        Ok(ret) => Some(ret),
                        Err(_) => {
                            if let Some(ret) = installed_inodes {
                                retired_inodes = Some(
                                    store
                                        .inodes
                                        .restore_retired_deferred(ret)
                                        .unwrap_or_else(|r| r),
                                );
                            }
                            return Err(SyscallError::ENOMEM);
                        }
                    }
                } else {
                    None
                };
                retired_inodes = installed_inodes;
                retired_uid = installed_uid;

                if store
                    .inodes
                    .insert_unique_reserved((fs_id, ino), new_inode_map)
                    .is_err()
                {
                    return Err(SyscallError::ENOMEM);
                }
            }

            if let Some(uid) = owner_uid {
                if add_bytes > 0 {
                    if let Some(used) = store.uid_bytes.get_mut(&uid) {
                        *used = used.saturating_add(add_bytes);
                    } else {
                        let _ = store.uid_bytes.insert_unique_reserved(uid, add_bytes);
                    }
                }
            }
            XATTR_ACTIVE_INODES.store(store.inodes.len(), Ordering::Release);
            store.total_bytes = store.total_bytes.saturating_add(add_bytes);
        }
        Ok(())
    })();
    drop(displaced_val);
    drop(retired_uid);
    drop(retired_inode);
    drop(retired_inodes);
    res
}

/// Read an extended attribute from `(fs_id, ino)`.
///
/// When `dst` is `None`, returns the required byte length without copying.
/// When `dst` is `Some(buf)` and `buf.len() < value.len()`, returns `ERANGE`.
pub fn store_getxattr(
    fs_id: u64,
    ino: u64,
    name: &str,
    dst: Option<&mut [u8]>,
) -> Result<usize, SyscallError> {
    require_supported_xattr(name)?;
    if XATTR_ACTIVE_INODES.load(Ordering::Acquire) == 0 {
        return Err(SyscallError::ENODATA);
    }
    let store = XATTR_STORE.read();
    let entry = store
        .inodes
        .get(&(fs_id, ino))
        .and_then(|m| m.get(name))
        .ok_or(SyscallError::ENODATA)?;
    let needed = entry.value.len();
    if let Some(buf) = dst {
        if buf.len() < needed {
            return Err(SyscallError::ERANGE);
        }
        buf[..needed].copy_from_slice(entry.value.as_slice());
    }
    Ok(needed)
}

/// List NUL-terminated extended attribute names on `(fs_id, ino)`.
///
/// `include_trusted` controls whether `trusted.*` entries are visible (only
/// callers with `CAP_SYS_ADMIN` in root `user_ns` see `trusted.*` per Linux).
pub fn store_listxattr(
    fs_id: u64,
    ino: u64,
    include_trusted: bool,
    dst: Option<&mut [u8]>,
) -> Result<usize, SyscallError> {
    if XATTR_ACTIVE_INODES.load(Ordering::Acquire) == 0 {
        return Ok(0);
    }
    let store = XATTR_STORE.read();
    let Some(inode_map) = store.inodes.get(&(fs_id, ino)) else {
        return Ok(0);
    };
    let mut total = 0usize;
    for (k, _) in inode_map.iter() {
        if !include_trusted && k.as_str().starts_with("trusted.") {
            continue;
        }
        total = total.saturating_add(k.len()).saturating_add(1);
    }
    if total > XATTR_LIST_MAX {
        return Err(SyscallError::E2BIG);
    }
    if let Some(buf) = dst {
        if buf.len() < total {
            return Err(SyscallError::ERANGE);
        }
        let mut off = 0usize;
        for (k, _) in inode_map.iter() {
            if !include_trusted && k.as_str().starts_with("trusted.") {
                continue;
            }
            let b = k.as_str().as_bytes();
            buf[off..off + b.len()].copy_from_slice(b);
            off += b.len();
            buf[off] = 0;
            off += 1;
        }
    }
    Ok(total)
}

/// Remove an extended attribute from `(fs_id, ino)`.
pub fn store_removexattr(fs_id: u64, ino: u64, name: &str) -> Result<(), SyscallError> {
    require_supported_xattr(name)?;
    if XATTR_ACTIVE_INODES.load(Ordering::Acquire) == 0 {
        return Err(SyscallError::ENODATA);
    }
    let mut store = XATTR_STORE.write();
    let mut remove_inode_bucket = false;
    let (owner_uid, freed) = {
        let Some(inode_map) = store.inodes.get_mut(&(fs_id, ino)) else {
            return Err(SyscallError::ENODATA);
        };
        let removed = inode_map.remove(name).ok_or(SyscallError::ENODATA)?;
        if inode_map.is_empty() {
            remove_inode_bucket = true;
        }
        (
            removed.owner_uid,
            name.len().saturating_add(removed.value.len()),
        )
    };
    if remove_inode_bucket {
        let _ = store.inodes.remove(&(fs_id, ino));
        XATTR_ACTIVE_INODES.store(store.inodes.len(), Ordering::Release);
    }
    if let Some(uid) = owner_uid {
        sub_uid_bytes_map(&mut store.uid_bytes, uid, freed);
    }
    store.total_bytes = store.total_bytes.saturating_sub(freed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xattr_namespace_classification() {
        assert_eq!(classify_xattr_name("user.foo"), Ok(XattrNamespace::User));
        assert_eq!(
            classify_xattr_name("trusted.bar"),
            Ok(XattrNamespace::Trusted)
        );
        assert_eq!(
            classify_xattr_name("security.selinux"),
            Ok(XattrNamespace::Security)
        );
        assert_eq!(
            classify_xattr_name("system.other"),
            Ok(XattrNamespace::System)
        );
        assert_eq!(
            classify_xattr_name("user.posix_acl_access"),
            Ok(XattrNamespace::User)
        );
        assert_eq!(
            classify_xattr_name("system.posix_acl_default.extra"),
            Ok(XattrNamespace::System)
        );
        assert_eq!(classify_xattr_name(""), Err(SyscallError::ERANGE));
        assert_eq!(classify_xattr_name("user."), Err(SyscallError::EINVAL));
        assert_eq!(classify_xattr_name("nope"), Err(SyscallError::EOPNOTSUPP));
        assert_eq!(
            classify_xattr_name("unknown.key"),
            Err(SyscallError::EOPNOTSUPP)
        );
    }

    #[test]
    fn xattr_store_crud_flags_and_trusted_filter() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let fs_id = 0xfeed_0001;
        let ino = 42;
        purge_inode_xattrs(fs_id, ino);

        assert_eq!(
            store_setxattr(fs_id, ino, "user.a", b"v1", XATTR_REPLACE),
            Err(SyscallError::ENODATA)
        );
        store_setxattr(fs_id, ino, "user.a", b"v1", XATTR_CREATE).expect("create user.a");
        assert_eq!(
            store_setxattr(fs_id, ino, "user.a", b"v2", XATTR_CREATE),
            Err(SyscallError::EEXIST)
        );
        store_setxattr(fs_id, ino, "user.a", b"hello", XATTR_REPLACE).expect("replace user.a");
        store_setxattr(fs_id, ino, "trusted.sec", b"top", 0).expect("set trusted.sec");

        assert_eq!(store_getxattr(fs_id, ino, "user.a", None), Ok(5));
        let mut small = [0u8; 2];
        assert_eq!(
            store_getxattr(fs_id, ino, "user.a", Some(&mut small)),
            Err(SyscallError::ERANGE)
        );
        let mut buf = [0u8; 16];
        assert_eq!(store_getxattr(fs_id, ino, "user.a", Some(&mut buf)), Ok(5));
        assert_eq!(&buf[..5], b"hello");

        let mut list = [0u8; 64];
        let n_unpriv = store_listxattr(fs_id, ino, false, Some(&mut list)).expect("list unpriv");
        assert_eq!(&list[..n_unpriv], b"user.a\0");
        let n_priv = store_listxattr(fs_id, ino, true, Some(&mut list)).expect("list priv");
        assert_eq!(n_priv, b"trusted.sec\0user.a\0".len());

        store_removexattr(fs_id, ino, "user.a").expect("remove user.a");
        assert_eq!(
            store_getxattr(fs_id, ino, "user.a", None),
            Err(SyscallError::ENODATA)
        );
        purge_inode_xattrs(fs_id, ino);
        assert_eq!(store_listxattr(fs_id, ino, true, None), Ok(0));
    }

    #[test]
    fn xattr_per_uid_budget_isolates_tenants_and_reclaims_on_remove_and_purge() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let fs_a = 0xfeed_1000;
        let fs_b = 0xfeed_1001;
        purge_fs_xattrs(fs_a);
        purge_fs_xattrs(fs_b);

        let uid_a = 1000u32;
        let uid_b = 1001u32;
        let max_uid = runtime_max_uid_xattr_bytes();
        let max_total = runtime_max_total_xattr_bytes();
        assert!(max_uid < max_total);

        // Fill UID 1000's per-UID xattr share until it hits ENOSPC.
        let payload = alloc::vec![0xABu8; 32 * 1024];
        let mut placed = 0usize;
        loop {
            let name = alloc::format!("user.k{placed}");
            match store_setxattr_for_uid(fs_a, placed as u64 + 1, &name, &payload, 0, uid_a) {
                Ok(()) => placed += 1,
                Err(SyscallError::ENOSPC) => break,
                Err(other) => panic!("unexpected error filling uid 1000 budget: {:?}", other),
            }
        }
        assert!(
            placed > 0,
            "uid 1000 must be able to store attributes up to its share"
        );
        {
            let store = XATTR_STORE.read();
            let used_a = store.uid_used(uid_a);
            assert!(used_a <= max_uid);
            assert!(used_a + 32 * 1024 > max_uid);
            assert!(store.total_bytes < max_total);
        }

        // UID 1001 must STILL be able to set attributes without hitting ENOSPC.
        store_setxattr_for_uid(fs_b, 1, "user.small", b"ok-tenant-b", 0, uid_b)
            .expect("uid 1001 must not be blocked by uid 1000 budget exhaustion");
        let mut out = [0u8; 32];
        let n = store_getxattr(fs_b, 1, "user.small", Some(&mut out)).expect("get uid_b xattr");
        assert_eq!(&out[..n], b"ok-tenant-b");

        // Replacing an attribute by another UID transfers per-UID accounting cleanly.
        let before_a = XATTR_STORE.read().uid_used(uid_a);
        let before_b = XATTR_STORE.read().uid_used(uid_b);
        store_setxattr_for_uid(fs_a, 1, "user.k0", b"replaced", XATTR_REPLACE, uid_b)
            .expect("uid 1001 replaces uid 1000 entry");
        {
            let store = XATTR_STORE.read();
            assert_eq!(
                store.uid_used(uid_a),
                before_a - ("user.k0".len() + payload.len())
            );
            assert_eq!(
                store.uid_used(uid_b),
                before_b + ("user.k0".len() + b"replaced".len())
            );
        }

        // Remove & purge must reclaim both global and per-UID budgets back to zero.
        store_removexattr(fs_b, 1, "user.small").expect("remove uid_b xattr");
        purge_fs_xattrs(fs_a);
        purge_fs_xattrs(fs_b);
        {
            let store = XATTR_STORE.read();
            assert_eq!(store.uid_used(uid_a), 0);
            assert_eq!(store.uid_used(uid_b), 0);
            assert!(!store.uid_bytes.contains_key(&uid_a));
            assert!(!store.uid_bytes.contains_key(&uid_b));
        }
    }
}
