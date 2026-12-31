//! Linux Disk Quotas (`quotactl(179)` & `quotactl_fd(443)`)
//!
//! Defines Linux `Q_*` quota subcommands (`Q_QUOTAON`, `Q_QUOTAOFF`,
//! `Q_GETFMT`, `Q_GETINFO`, `Q_SETINFO`, `Q_GETQUOTA`, `Q_SETQUOTA`,
//! `Q_GETNEXTQUOTA`, `Q_SYNC`) and the exact x86-64 ABI structures:
//! - `struct if_dqblk` (72 bytes)
//! - `struct if_dqinfo` (24 bytes)
//! - `struct if_nextdqblk` (76 bytes, padded to 80 bytes)
//!
//! No mounted filesystem currently implements VFS disk-quota enforcement or
//! block/inode accounting, so all quota management/query operations fail closed
//! with `EOPNOTSUPP` (honest Linux behavior when quota enforcement is absent)
//! rather than storing unenforced state in a detached in-memory table.

use crate::syscall::SyscallError;

/// Quota types (`USRQUOTA`, `GRPQUOTA`, `PRJQUOTA`).
pub const USRQUOTA: u32 = 0;
pub const GRPQUOTA: u32 = 1;
pub const PRJQUOTA: u32 = 2;

/// Quota format ID (`QFMT_VFS_V1` = 4, 64-bit limits).
pub const QFMT_VFS_V1: u32 = 4;

/// Linux `quotactl(2)` subcommands (`cmd >> 8`).
pub const Q_SYNC: u32 = 0x800001;
pub const Q_QUOTAON: u32 = 0x800002;
pub const Q_QUOTAOFF: u32 = 0x800003;
pub const Q_GETFMT: u32 = 0x800004;
pub const Q_GETINFO: u32 = 0x800005;
pub const Q_SETINFO: u32 = 0x800006;
pub const Q_GETQUOTA: u32 = 0x800007;
pub const Q_SETQUOTA: u32 = 0x800008;
pub const Q_GETNEXTQUOTA: u32 = 0x800009;

/// `dqb_valid` bitmask flags (`QIF_*`).
pub const QIF_BLIMITS: u32 = 1 << 0;
pub const QIF_SPACE: u32 = 1 << 1;
pub const QIF_ILIMITS: u32 = 1 << 2;
pub const QIF_INODES: u32 = 1 << 3;
pub const QIF_BTIME: u32 = 1 << 4;
pub const QIF_ITIME: u32 = 1 << 5;
pub const QIF_ALL: u32 = QIF_BLIMITS | QIF_SPACE | QIF_ILIMITS | QIF_INODES | QIF_BTIME | QIF_ITIME;

/// `dqi_valid` bitmask flags (`IIF_*`).
pub const IIF_BGRACE: u32 = 1 << 0;
pub const IIF_IGRACE: u32 = 1 << 1;
pub const IIF_FLAGS: u32 = 1 << 2;

/// Default grace period (7 days in seconds, matching Linux `MAX_DQ_TIME`).
pub const DEFAULT_GRACE_SECS: u64 = 7 * 24 * 60 * 60;

/// Linux x86-64 `struct if_dqblk` (72 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IfDqblk {
    pub dqb_bhardlimit: u64,
    pub dqb_bsoftlimit: u64,
    pub dqb_curspace: u64,
    pub dqb_ihardlimit: u64,
    pub dqb_isoftlimit: u64,
    pub dqb_curinodes: u64,
    pub dqb_btime: u64,
    pub dqb_itime: u64,
    pub dqb_valid: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<IfDqblk>() == 72);

impl IfDqblk {
    pub fn from_bytes(raw: &[u8; 72]) -> Self {
        Self {
            dqb_bhardlimit: u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
            dqb_bsoftlimit: u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
            dqb_curspace: u64::from_ne_bytes(raw[16..24].try_into().unwrap()),
            dqb_ihardlimit: u64::from_ne_bytes(raw[24..32].try_into().unwrap()),
            dqb_isoftlimit: u64::from_ne_bytes(raw[32..40].try_into().unwrap()),
            dqb_curinodes: u64::from_ne_bytes(raw[40..48].try_into().unwrap()),
            dqb_btime: u64::from_ne_bytes(raw[48..56].try_into().unwrap()),
            dqb_itime: u64::from_ne_bytes(raw[56..64].try_into().unwrap()),
            dqb_valid: u32::from_ne_bytes(raw[64..68].try_into().unwrap()),
            _pad: 0,
        }
    }

    pub fn to_bytes(&self) -> [u8; 72] {
        let mut out = [0u8; 72];
        out[0..8].copy_from_slice(&self.dqb_bhardlimit.to_ne_bytes());
        out[8..16].copy_from_slice(&self.dqb_bsoftlimit.to_ne_bytes());
        out[16..24].copy_from_slice(&self.dqb_curspace.to_ne_bytes());
        out[24..32].copy_from_slice(&self.dqb_ihardlimit.to_ne_bytes());
        out[32..40].copy_from_slice(&self.dqb_isoftlimit.to_ne_bytes());
        out[40..48].copy_from_slice(&self.dqb_curinodes.to_ne_bytes());
        out[48..56].copy_from_slice(&self.dqb_btime.to_ne_bytes());
        out[56..64].copy_from_slice(&self.dqb_itime.to_ne_bytes());
        out[64..68].copy_from_slice(&self.dqb_valid.to_ne_bytes());
        out
    }
}

/// Linux x86-64 `struct if_dqinfo` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfDqinfo {
    pub dqi_bgrace: u64,
    pub dqi_igrace: u64,
    pub dqi_flags: u32,
    pub dqi_valid: u32,
}

const _: () = assert!(core::mem::size_of::<IfDqinfo>() == 24);

impl Default for IfDqinfo {
    fn default() -> Self {
        Self {
            dqi_bgrace: DEFAULT_GRACE_SECS,
            dqi_igrace: DEFAULT_GRACE_SECS,
            dqi_flags: 0,
            dqi_valid: IIF_BGRACE | IIF_IGRACE | IIF_FLAGS,
        }
    }
}

impl IfDqinfo {
    pub fn from_bytes(raw: &[u8; 24]) -> Self {
        Self {
            dqi_bgrace: u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
            dqi_igrace: u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
            dqi_flags: u32::from_ne_bytes(raw[16..20].try_into().unwrap()),
            dqi_valid: u32::from_ne_bytes(raw[20..24].try_into().unwrap()),
        }
    }

    pub fn to_bytes(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.dqi_bgrace.to_ne_bytes());
        out[8..16].copy_from_slice(&self.dqi_igrace.to_ne_bytes());
        out[16..20].copy_from_slice(&self.dqi_flags.to_ne_bytes());
        out[20..24].copy_from_slice(&self.dqi_valid.to_ne_bytes());
        out
    }
}

#[inline]
pub fn validate_qtype(qtype: u32) -> Result<(), SyscallError> {
    if qtype <= PRJQUOTA {
        Ok(())
    } else {
        Err(SyscallError::EINVAL)
    }
}

/// Fail-closed quota helpers: no filesystem currently enforces or accounts disk
/// quotas, so enabling, setting, or querying quotas returns `EOPNOTSUPP`
/// (after validating `qtype`).
#[inline]
pub fn quota_on(_fs_key: u64, qtype: u32, _fmt: u32) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_off(_fs_key: u64, qtype: u32) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_getfmt(_fs_key: u64, qtype: u32) -> Result<u32, SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_getinfo(_fs_key: u64, qtype: u32) -> Result<IfDqinfo, SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_setinfo(_fs_key: u64, qtype: u32, _update: IfDqinfo) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_get(_fs_key: u64, qtype: u32, _id: u32) -> Result<IfDqblk, SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_get_next(
    _fs_key: u64,
    qtype: u32,
    _start_id: u32,
) -> Result<(u32, IfDqblk), SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[inline]
pub fn quota_set(_fs_key: u64, qtype: u32, _id: u32, _update: IfDqblk) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    Err(SyscallError::EOPNOTSUPP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_fail_closed_and_abi_roundtrip() {
        let mut blk = IfDqblk::default();
        blk.dqb_bhardlimit = 1024;
        blk.dqb_bsoftlimit = 512;
        blk.dqb_curspace = 4096;
        blk.dqb_ihardlimit = 100;
        blk.dqb_isoftlimit = 50;
        blk.dqb_curinodes = 7;
        blk.dqb_btime = 1234;
        blk.dqb_itime = 5678;
        blk.dqb_valid = QIF_ALL;
        assert_eq!(IfDqblk::from_bytes(&blk.to_bytes()), blk);

        let mut info = IfDqinfo::default();
        info.dqi_bgrace = 3600;
        info.dqi_igrace = 7200;
        info.dqi_flags = 1;
        assert_eq!(IfDqinfo::from_bytes(&info.to_bytes()), info);

        // Without VFS enforcement, every quota op fails closed with EOPNOTSUPP.
        for qtype in USRQUOTA..=PRJQUOTA {
            assert_eq!(
                quota_on(1, qtype, QFMT_VFS_V1),
                Err(SyscallError::EOPNOTSUPP)
            );
            assert_eq!(quota_off(1, qtype), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(quota_getfmt(1, qtype), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(quota_getinfo(1, qtype), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(quota_setinfo(1, qtype, info), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(quota_get(1, qtype, 1000), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(quota_get_next(1, qtype, 0), Err(SyscallError::EOPNOTSUPP));
            assert_eq!(
                quota_set(1, qtype, 1000, blk),
                Err(SyscallError::EOPNOTSUPP)
            );
        }

        // Invalid quota types still fail with EINVAL.
        assert_eq!(
            quota_on(1, PRJQUOTA + 1, QFMT_VFS_V1),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(quota_set(1, 255, 1000, blk), Err(SyscallError::EINVAL));
    }
}
