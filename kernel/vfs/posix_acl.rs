//! Linux POSIX.1e Access Control Lists (`system.posix_acl_access` & `system.posix_acl_default`)
//!
//! Codec and evaluator only. The VFS refuses ACL xattrs until these rules
//! are enforced by permission checks, chmod and creation.
//!
//! Parses, validates, and evaluates Linux `posix_acl_xattr_header` +
//! `posix_acl_xattr_entry` binary xattr blobs per `include/uapi/linux/posix_acl_xattr.h`:
//! - Header: `{ a_version: u32 }` (`POSIX_ACL_XATTR_VERSION = 0x0002`)
//! - Entries (8 bytes each): `{ e_tag: u16, e_perm: u16, e_id: u32 }`
//! - Strict validation: valid tags, `e_perm <= 0o7`, unique sorted named UID/GID
//!   entries, mandatory `ACL_USER_OBJ` / `ACL_GROUP_OBJ` / `ACL_OTHER`, and
//!   mandatory `ACL_MASK` whenever any `ACL_USER` or `ACL_GROUP` entry is present.
//! - Exact POSIX.1e permission evaluation (`check_posix_acl_access`).

use kernel_core::syscall::SyscallError;
use mm::{AdmittedVec, HeapClass};

/// Linux xattr names for POSIX access and default ACLs.
pub const XATTR_NAME_POSIX_ACL_ACCESS: &str = "system.posix_acl_access";
pub const XATTR_NAME_POSIX_ACL_DEFAULT: &str = "system.posix_acl_default";

/// Linux `POSIX_ACL_XATTR_VERSION`.
pub const POSIX_ACL_XATTR_VERSION: u32 = 0x0002;
/// Maximum entries allowed in a single ACL blob (Linux 7.x-aligned cap).
pub const POSIX_ACL_MAX_ENTRIES: usize = 512;

/// POSIX ACL entry tag values (`include/uapi/linux/posix_acl.h`).
pub const ACL_USER_OBJ: u16 = 0x01;
pub const ACL_USER: u16 = 0x02;
pub const ACL_GROUP_OBJ: u16 = 0x04;
pub const ACL_GROUP: u16 = 0x08;
pub const ACL_MASK: u16 = 0x10;
pub const ACL_OTHER: u16 = 0x20;

/// Sentinel `e_id` for entries that do not name a specific UID/GID.
pub const ACL_UNDEFINED_ID: u32 = u32::MAX;

/// Single validated POSIX ACL entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PosixAclEntry {
    pub tag: u16,
    pub perm: u16,
    pub id: u32,
}

/// Returns `true` if `name` is one of the two POSIX ACL xattr keys.
#[inline]
pub fn is_posix_acl_xattr(name: &str) -> bool {
    name == XATTR_NAME_POSIX_ACL_ACCESS || name == XATTR_NAME_POSIX_ACL_DEFAULT
}

/// Parse and strictly validate a Linux binary POSIX ACL xattr payload.
pub fn parse_posix_acl_xattr(raw: &[u8]) -> Result<AdmittedVec<PosixAclEntry>, SyscallError> {
    if raw.len() < 4 || ((raw.len() - 4) % 8) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if version != POSIX_ACL_XATTR_VERSION {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let count = (raw.len() - 4) / 8;
    if count == 0 || count > POSIX_ACL_MAX_ENTRIES {
        return Err(SyscallError::EINVAL);
    }

    let mut entries = AdmittedVec::new(HeapClass::Vfs);
    entries
        .try_reserve_exact(count)
        .map_err(|_| SyscallError::ENOMEM)?;

    let mut seen_user_obj = false;
    let mut seen_group_obj = false;
    let mut seen_mask = false;
    let mut seen_other = false;
    let mut needs_mask = false;
    let mut prev_tag: u16 = 0;
    let mut prev_user_id: Option<u32> = None;
    let mut prev_group_id: Option<u32> = None;

    for chunk in raw[4..].chunks_exact(8) {
        let tag = u16::from_le_bytes([chunk[0], chunk[1]]);
        let perm = u16::from_le_bytes([chunk[2], chunk[3]]);
        let id = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);

        if (perm & !0o7) != 0 {
            return Err(SyscallError::EINVAL);
        }
        if tag < prev_tag {
            return Err(SyscallError::EINVAL);
        }
        prev_tag = tag;

        match tag {
            ACL_USER_OBJ => {
                if seen_user_obj {
                    return Err(SyscallError::EINVAL);
                }
                seen_user_obj = true;
            }
            ACL_USER => {
                if id == ACL_UNDEFINED_ID {
                    return Err(SyscallError::EINVAL);
                }
                if prev_user_id.is_some_and(|p| id <= p) {
                    return Err(SyscallError::EINVAL);
                }
                prev_user_id = Some(id);
                needs_mask = true;
            }
            ACL_GROUP_OBJ => {
                if seen_group_obj {
                    return Err(SyscallError::EINVAL);
                }
                seen_group_obj = true;
            }
            ACL_GROUP => {
                if id == ACL_UNDEFINED_ID {
                    return Err(SyscallError::EINVAL);
                }
                if prev_group_id.is_some_and(|p| id <= p) {
                    return Err(SyscallError::EINVAL);
                }
                prev_group_id = Some(id);
                needs_mask = true;
            }
            ACL_MASK => {
                if seen_mask {
                    return Err(SyscallError::EINVAL);
                }
                seen_mask = true;
            }
            ACL_OTHER => {
                if seen_other {
                    return Err(SyscallError::EINVAL);
                }
                seen_other = true;
            }
            _ => return Err(SyscallError::EINVAL),
        }

        entries
            .try_push(PosixAclEntry { tag, perm, id })
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    if !seen_user_obj || !seen_group_obj || !seen_other || (needs_mask && !seen_mask) {
        return Err(SyscallError::EINVAL);
    }
    Ok(entries)
}

/// Validate a POSIX ACL xattr value on `setxattr(2)`.
#[inline]
pub fn validate_posix_acl_xattr(raw: &[u8]) -> Result<(), SyscallError> {
    let _ = parse_posix_acl_xattr(raw)?;
    Ok(())
}

/// Evaluate POSIX.1e access permissions (`want_mask` in `0..=0o7`: `R=4, W=2, X=1`)
/// for `(caller_uid, caller_gid, supplementary_gids)` against an inode owned by
/// `(inode_uid, inode_gid)` carrying parsed `entries`.
pub fn check_posix_acl_access(
    entries: &[PosixAclEntry],
    inode_uid: u32,
    inode_gid: u32,
    caller_uid: u32,
    caller_gid: u32,
    supp_gids: &[u32],
    want_mask: u16,
) -> bool {
    let want = want_mask & 0o7;
    if want == 0 {
        return true;
    }

    let mask_perm = entries
        .iter()
        .find(|e| e.tag == ACL_MASK)
        .map(|e| e.perm)
        .unwrap_or(0o7);

    // 1. File owner (`ACL_USER_OBJ`) — NOT masked by `ACL_MASK`.
    if caller_uid == inode_uid {
        if let Some(e) = entries.iter().find(|e| e.tag == ACL_USER_OBJ) {
            return (e.perm & want) == want;
        }
    }

    // 2. Named user (`ACL_USER`) — masked by `ACL_MASK`.
    if let Some(e) = entries
        .iter()
        .find(|e| e.tag == ACL_USER && e.id == caller_uid)
    {
        return ((e.perm & mask_perm) & want) == want;
    }

    // 3. Owning group (`ACL_GROUP_OBJ`) + named groups (`ACL_GROUP`) — masked by `ACL_MASK`.
    //    POSIX.1e: if caller matches any group entry, access succeeds if ANY matching
    //    group entry (masked) grants all requested bits; otherwise denied (do not fall through to OTHER).
    let in_group = |gid: u32| caller_gid == gid || supp_gids.contains(&gid);
    let mut matched_any_group = false;
    if in_group(inode_gid) {
        if let Some(e) = entries.iter().find(|e| e.tag == ACL_GROUP_OBJ) {
            matched_any_group = true;
            if ((e.perm & mask_perm) & want) == want {
                return true;
            }
        }
    }
    for e in entries.iter().filter(|e| e.tag == ACL_GROUP) {
        if in_group(e.id) {
            matched_any_group = true;
            if ((e.perm & mask_perm) & want) == want {
                return true;
            }
        }
    }
    if matched_any_group {
        return false;
    }

    // 4. Other (`ACL_OTHER`) — NOT masked by `ACL_MASK`.
    entries
        .iter()
        .find(|e| e.tag == ACL_OTHER)
        .is_some_and(|e| (e.perm & want) == want)
}

#[cfg(test)]
mod tests {
    use super::*;

    // lint-fallible-fn: INFALLIBLE-OK(hosted unit-test encoder helper)
    fn encode_acl(entries: &[(u16, u16, u32)]) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec::Vec::with_capacity(4 + entries.len() * 8);
        out.extend_from_slice(&POSIX_ACL_XATTR_VERSION.to_le_bytes());
        for &(tag, perm, id) in entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&perm.to_le_bytes());
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    #[test]
    fn posix_acl_parse_validate_and_evaluate() {
        let _serial = crate::HEAP_TEST_LOCK.lock();

        // The codec can represent a named-user denial that mode bits alone
        // cannot enforce. Do not publish this policy as an ordinary xattr.
        let deny = encode_acl(&[
            (ACL_USER_OBJ, 0o6, ACL_UNDEFINED_ID),
            (ACL_USER, 0, 1000),
            (ACL_GROUP_OBJ, 0o4, ACL_UNDEFINED_ID),
            (ACL_MASK, 0o4, ACL_UNDEFINED_ID),
            (ACL_OTHER, 0o4, ACL_UNDEFINED_ID),
        ]);
        let denied = parse_posix_acl_xattr(&deny).expect("valid named-user denial");
        assert!(!check_posix_acl_access(
            denied.as_slice(),
            500,
            500,
            1000,
            1000,
            &[],
            0o4
        ));
        let fs_id = 0xfeed_aced;
        let ino = 787;
        for name in [XATTR_NAME_POSIX_ACL_ACCESS, XATTR_NAME_POSIX_ACL_DEFAULT] {
            use crate::xattr::*;
            for flags in [0, XATTR_CREATE, XATTR_REPLACE] {
                assert_eq!(
                    store_setxattr(fs_id, ino, name, &deny, flags),
                    Err(SyscallError::EOPNOTSUPP)
                );
            }
            assert_eq!(classify_xattr_name(name), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(
                store_getxattr(fs_id, ino, name, None),
                Err(SyscallError::EOPNOTSUPP)
            );
            assert_eq!(
                store_removexattr(fs_id, ino, name),
                Err(SyscallError::EOPNOTSUPP)
            );
            assert_eq!(store_listxattr(fs_id, ino, true, None), Ok(0));
        }

        // Missing ACL_MASK when ACL_USER is present must be rejected with EINVAL.
        let bad = encode_acl(&[
            (ACL_USER_OBJ, 0o7, ACL_UNDEFINED_ID),
            (ACL_USER, 0o6, 1000),
            (ACL_GROUP_OBJ, 0o5, ACL_UNDEFINED_ID),
            (ACL_OTHER, 0o0, ACL_UNDEFINED_ID),
        ]);
        assert_eq!(
            parse_posix_acl_xattr(&bad).err(),
            Some(SyscallError::EINVAL)
        );

        // Valid ACL with named user (perm 0o6) capped by ACL_MASK (0o4 => effective read-only).
        let raw = encode_acl(&[
            (ACL_USER_OBJ, 0o7, ACL_UNDEFINED_ID),
            (ACL_USER, 0o6, 1000),
            (ACL_GROUP_OBJ, 0o0, ACL_UNDEFINED_ID),
            (ACL_GROUP, 0o7, 2000),
            (ACL_MASK, 0o4, ACL_UNDEFINED_ID),
            (ACL_OTHER, 0o1, ACL_UNDEFINED_ID),
        ]);
        let acl = parse_posix_acl_xattr(&raw).expect("valid POSIX ACL");
        let s = acl.as_slice();

        // Owner (uid 500) bypasses mask -> rwx allowed.
        assert!(check_posix_acl_access(s, 500, 500, 500, 500, &[], 0o7));
        // Named user 1000 has perm 0o6 & mask 0o4 = 0o4 -> read allowed, write denied.
        assert!(check_posix_acl_access(s, 500, 500, 1000, 1000, &[], 0o4));
        assert!(!check_posix_acl_access(s, 500, 500, 1000, 1000, &[], 0o2));
        // Named supplementary group 2000 has perm 0o7 & mask 0o4 = 0o4 -> read allowed, exec denied.
        assert!(check_posix_acl_access(
            s,
            500,
            500,
            1001,
            1001,
            &[2000],
            0o4
        ));
        assert!(!check_posix_acl_access(
            s,
            500,
            500,
            1001,
            1001,
            &[2000],
            0o1
        ));
        // Other (uid 9999) gets ACL_OTHER (0o1).
        assert!(check_posix_acl_access(s, 500, 500, 9999, 9999, &[], 0o1));
        assert!(!check_posix_acl_access(s, 500, 500, 9999, 9999, &[], 0o4));
    }
}
