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

#[inline]
fn runtime_max_total_xattr_bytes() -> usize {
    MAX_TOTAL_XATTR_BYTES
        .saturating_mul(mm::heap_admission::admission_scale())
        .min(MAX_TOTAL_XATTR_BYTES_CEILING)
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

struct XattrStore {
    inodes: AdmittedMap<(u64, u64), AdmittedMap<XattrKey, AdmittedVec<u8>>>,
    total_bytes: usize,
}

impl XattrStore {
    const fn new() -> Self {
        Self {
            inodes: AdmittedMap::new(HeapClass::Vfs),
            total_bytes: 0,
        }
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
        for (k, v) in removed.iter() {
            freed = freed.saturating_add(k.len()).saturating_add(v.len());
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
    let mut freed = 0usize;
    store.inodes.retain(|(fid, _), map| {
        if *fid == fs_id {
            for (k, v) in map.iter() {
                freed = freed.saturating_add(k.len()).saturating_add(v.len());
            }
            false
        } else {
            true
        }
    });
    store.total_bytes = store.total_bytes.saturating_sub(freed);
    XATTR_ACTIVE_INODES.store(store.inodes.len(), Ordering::Release);
}

/// Set or replace an extended attribute on `(fs_id, ino)`.
pub fn store_setxattr(
    fs_id: u64,
    ino: u64,
    name: &str,
    value: &[u8],
    flags: u32,
) -> Result<(), SyscallError> {
    if (flags & !(XATTR_CREATE | XATTR_REPLACE)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if value.len() > XATTR_SIZE_MAX {
        return Err(SyscallError::E2BIG);
    }
    require_supported_xattr(name)?;

    // Fast path: update an existing key in place without allocating a new key
    // or value buffer when the existing allocation already has enough capacity.
    {
        let mut store = XATTR_STORE.write();
        let total_bytes = store.total_bytes;
        if let Some(inode_map) = store.inodes.get_mut(&(fs_id, ino)) {
            if let Some(existing) = inode_map.get_mut(name) {
                if (flags & XATTR_CREATE) != 0 {
                    return Err(SyscallError::EEXIST);
                }
                let old_len = existing.len();
                let delta = value.len().saturating_sub(old_len);
                if total_bytes.saturating_add(delta) > runtime_max_total_xattr_bytes() {
                    return Err(SyscallError::ENOSPC);
                }
                if old_len == value.len() {
                    existing.as_mut_slice().copy_from_slice(value);
                } else {
                    let val_vec = AdmittedVec::try_copy_from_slice(HeapClass::Vfs, value)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    *existing = val_vec;
                }
                store.total_bytes = total_bytes
                    .saturating_sub(old_len)
                    .saturating_add(value.len());
                return Ok(());
            }
        }
        if (flags & XATTR_REPLACE) != 0 {
            return Err(SyscallError::ENODATA);
        }
        let add_bytes = name.len().saturating_add(value.len());
        if store.total_bytes.saturating_add(add_bytes) > runtime_max_total_xattr_bytes() {
            return Err(SyscallError::ENOSPC);
        }
        if let Some(inode_map) = store.inodes.get(&(fs_id, ino)) {
            if inode_map.len() >= MAX_XATTRS_PER_INODE {
                return Err(SyscallError::ENOSPC);
            }
        }
        let key_str = XattrKey::try_from_str(name)?;
        let val_vec = AdmittedVec::try_copy_from_slice(HeapClass::Vfs, value)
            .map_err(|_| SyscallError::ENOMEM)?;
        if let Some(inode_map) = store.inodes.get_mut(&(fs_id, ino)) {
            inode_map
                .try_insert(key_str, val_vec)
                .map_err(|_| SyscallError::ENOMEM)?;
        } else {
            let mut inode_map = AdmittedMap::new(HeapClass::Vfs);
            inode_map
                .try_insert(key_str, val_vec)
                .map_err(|_| SyscallError::ENOMEM)?;
            store
                .inodes
                .try_insert((fs_id, ino), inode_map)
                .map_err(|_| SyscallError::ENOMEM)?;
            XATTR_ACTIVE_INODES.store(store.inodes.len(), Ordering::Release);
        }
        store.total_bytes = store.total_bytes.saturating_add(add_bytes);
    }
    Ok(())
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
    let val = store
        .inodes
        .get(&(fs_id, ino))
        .and_then(|m| m.get(name))
        .ok_or(SyscallError::ENODATA)?;
    let needed = val.len();
    if let Some(buf) = dst {
        if buf.len() < needed {
            return Err(SyscallError::ERANGE);
        }
        buf[..needed].copy_from_slice(val.as_slice());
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
    let freed = {
        let Some(inode_map) = store.inodes.get_mut(&(fs_id, ino)) else {
            return Err(SyscallError::ENODATA);
        };
        let removed = inode_map.remove(name).ok_or(SyscallError::ENODATA)?;
        if inode_map.is_empty() {
            remove_inode_bucket = true;
        }
        name.len().saturating_add(removed.len())
    };
    if remove_inode_bucket {
        let _ = store.inodes.remove(&(fs_id, ino));
        XATTR_ACTIVE_INODES.store(store.inodes.len(), Ordering::Release);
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
}
