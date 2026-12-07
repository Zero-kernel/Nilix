//! Linux Disk Quotas (`quotactl(179)` & `quotactl_fd(443)`)
//!
//! Implements Linux `Q_*` quota subcommands (`Q_QUOTAON`, `Q_QUOTAOFF`,
//! `Q_GETFMT`, `Q_GETINFO`, `Q_SETINFO`, `Q_GETQUOTA`, `Q_SETQUOTA`,
//! `Q_GETNEXTQUOTA`, `Q_SYNC`) and the exact x86-64 ABI structures:
//! - `struct if_dqblk` (72 bytes)
//! - `struct if_dqinfo` (24 bytes)
//! - `struct if_nextdqblk` (76 bytes, padded to 80 bytes)
//!
//! Keyed by `(fs_key, qtype, id)` where `qtype` is `USRQUOTA=0`, `GRPQUOTA=1`,
//! or `PRJQUOTA=2`, bounded cleanly against unbounded memory growth.

use alloc::collections::BTreeMap;
use spin::Mutex;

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

const MAX_QUOTA_ENTRIES: usize = 512;
const MAX_QUOTA_FS: usize = 64;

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

struct FsQuotaState {
    enabled: bool,
    fmt: u32,
    info: IfDqinfo,
    entries: BTreeMap<u32, IfDqblk>,
}

static QUOTA_TABLE: Mutex<BTreeMap<(u64, u32), FsQuotaState>> = Mutex::new(BTreeMap::new());

/// Compute a deterministic 64-bit filesystem quota key from a device/mount path.
pub fn fs_key_from_path(path: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in path.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
pub fn validate_qtype(qtype: u32) -> Result<(), SyscallError> {
    if qtype <= PRJQUOTA {
        Ok(())
    } else {
        Err(SyscallError::EINVAL)
    }
}

pub fn quota_on(fs_key: u64, qtype: u32, fmt: u32) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    let mut tbl = QUOTA_TABLE.lock();
    if !tbl.contains_key(&(fs_key, qtype)) && tbl.len() >= MAX_QUOTA_FS {
        return Err(SyscallError::ENOSPC);
    }
    let state = tbl.entry((fs_key, qtype)).or_insert_with(|| FsQuotaState {
        enabled: true,
        fmt: if fmt == 0 { QFMT_VFS_V1 } else { fmt },
        info: IfDqinfo::default(),
        entries: BTreeMap::new(),
    });
    if state.enabled && state.fmt != 0 && fmt != 0 && state.fmt != fmt {
        return Err(SyscallError::EBUSY);
    }
    state.enabled = true;
    state.fmt = if fmt == 0 { QFMT_VFS_V1 } else { fmt };
    Ok(())
}

pub fn quota_off(fs_key: u64, qtype: u32) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    let mut tbl = QUOTA_TABLE.lock();
    if let Some(st) = tbl.get_mut(&(fs_key, qtype)) {
        st.enabled = false;
    }
    Ok(())
}

pub fn quota_getfmt(fs_key: u64, qtype: u32) -> Result<u32, SyscallError> {
    validate_qtype(qtype)?;
    let tbl = QUOTA_TABLE.lock();
    let Some(st) = tbl.get(&(fs_key, qtype)) else {
        return Err(SyscallError::ESRCH);
    };
    if !st.enabled {
        return Err(SyscallError::ESRCH);
    }
    Ok(st.fmt)
}

pub fn quota_getinfo(fs_key: u64, qtype: u32) -> Result<IfDqinfo, SyscallError> {
    validate_qtype(qtype)?;
    let tbl = QUOTA_TABLE.lock();
    let Some(st) = tbl.get(&(fs_key, qtype)) else {
        return Err(SyscallError::ESRCH);
    };
    if !st.enabled {
        return Err(SyscallError::ESRCH);
    }
    Ok(st.info)
}

pub fn quota_setinfo(fs_key: u64, qtype: u32, update: IfDqinfo) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    let mut tbl = QUOTA_TABLE.lock();
    let Some(st) = tbl.get_mut(&(fs_key, qtype)) else {
        return Err(SyscallError::ESRCH);
    };
    if !st.enabled {
        return Err(SyscallError::ESRCH);
    }
    if (update.dqi_valid & IIF_BGRACE) != 0 {
        st.info.dqi_bgrace = update.dqi_bgrace;
    }
    if (update.dqi_valid & IIF_IGRACE) != 0 {
        st.info.dqi_igrace = update.dqi_igrace;
    }
    if (update.dqi_valid & IIF_FLAGS) != 0 {
        st.info.dqi_flags = update.dqi_flags;
    }
    Ok(())
}

pub fn quota_get(fs_key: u64, qtype: u32, id: u32) -> Result<IfDqblk, SyscallError> {
    validate_qtype(qtype)?;
    let tbl = QUOTA_TABLE.lock();
    let Some(st) = tbl.get(&(fs_key, qtype)) else {
        return Err(SyscallError::ESRCH);
    };
    if !st.enabled {
        return Err(SyscallError::ESRCH);
    }
    let mut blk = st.entries.get(&id).copied().unwrap_or_default();
    blk.dqb_valid = QIF_ALL;
    Ok(blk)
}

pub fn quota_get_next(
    fs_key: u64,
    qtype: u32,
    start_id: u32,
) -> Result<(u32, IfDqblk), SyscallError> {
    validate_qtype(qtype)?;
    let tbl = QUOTA_TABLE.lock();
    let Some(st) = tbl.get(&(fs_key, qtype)) else {
        return Err(SyscallError::ESRCH);
    };
    if !st.enabled {
        return Err(SyscallError::ESRCH);
    }
    let Some((&id, &blk)) = st.entries.range(start_id..).next() else {
        return Err(SyscallError::ENOENT);
    };
    let mut out = blk;
    out.dqb_valid = QIF_ALL;
    Ok((id, out))
}

pub fn quota_set(fs_key: u64, qtype: u32, id: u32, update: IfDqblk) -> Result<(), SyscallError> {
    validate_qtype(qtype)?;
    let mut tbl = QUOTA_TABLE.lock();
    let Some(st) = tbl.get_mut(&(fs_key, qtype)) else {
        return Err(SyscallError::ESRCH);
    };
    if !st.enabled {
        return Err(SyscallError::ESRCH);
    }
    if !st.entries.contains_key(&id) && st.entries.len() >= MAX_QUOTA_ENTRIES {
        return Err(SyscallError::ENOSPC);
    }
    let entry = st.entries.entry(id).or_default();
    if (update.dqb_valid & QIF_BLIMITS) != 0 {
        entry.dqb_bhardlimit = update.dqb_bhardlimit;
        entry.dqb_bsoftlimit = update.dqb_bsoftlimit;
    }
    if (update.dqb_valid & QIF_SPACE) != 0 {
        entry.dqb_curspace = update.dqb_curspace;
    }
    if (update.dqb_valid & QIF_ILIMITS) != 0 {
        entry.dqb_ihardlimit = update.dqb_ihardlimit;
        entry.dqb_isoftlimit = update.dqb_isoftlimit;
    }
    if (update.dqb_valid & QIF_INODES) != 0 {
        entry.dqb_curinodes = update.dqb_curinodes;
    }
    if (update.dqb_valid & QIF_BTIME) != 0 {
        entry.dqb_btime = update.dqb_btime;
    }
    if (update.dqb_valid & QIF_ITIME) != 0 {
        entry.dqb_itime = update.dqb_itime;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_lifecycle_and_abi_roundtrip() {
        let key = fs_key_from_path("/dev/vda1_quota_test");
        let _ = quota_off(key, USRQUOTA);
        assert_eq!(quota_getfmt(key, USRQUOTA), Err(SyscallError::ESRCH));

        quota_on(key, USRQUOTA, QFMT_VFS_V1).expect("quota on");
        assert_eq!(quota_getfmt(key, USRQUOTA), Ok(QFMT_VFS_V1));

        let mut blk = IfDqblk::default();
        blk.dqb_bhardlimit = 1024;
        blk.dqb_bsoftlimit = 512;
        blk.dqb_valid = QIF_BLIMITS;
        quota_set(key, USRQUOTA, 1000, blk).expect("set quota");

        let got = quota_get(key, USRQUOTA, 1000).expect("get quota");
        assert_eq!(got.dqb_bhardlimit, 1024);
        assert_eq!(got.dqb_bsoftlimit, 512);
        assert_eq!(IfDqblk::from_bytes(&got.to_bytes()), got);

        let (next_id, next_blk) = quota_get_next(key, USRQUOTA, 500).expect("get next");
        assert_eq!(next_id, 1000);
        assert_eq!(next_blk.dqb_bhardlimit, 1024);

        let mut info = quota_getinfo(key, USRQUOTA).expect("get info");
        info.dqi_bgrace = 3600;
        info.dqi_valid = IIF_BGRACE;
        quota_setinfo(key, USRQUOTA, info).expect("set info");
        assert_eq!(quota_getinfo(key, USRQUOTA).unwrap().dqi_bgrace, 3600);

        quota_off(key, USRQUOTA).expect("quota off");
        assert_eq!(quota_get(key, USRQUOTA, 1000), Err(SyscallError::ESRCH));
    }
}
