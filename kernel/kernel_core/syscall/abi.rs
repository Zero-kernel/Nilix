//! Syscall family module: `abi` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// Seccomp/Prctl Constants (Linux x86_64 ABI)
// ============================================================================

/// Seccomp operation modes
pub(super) const SECCOMP_SET_MODE_STRICT: u32 = 0;
pub(super) const SECCOMP_SET_MODE_FILTER: u32 = 1;
pub(super) const SECCOMP_GET_ACTION_AVAIL: u32 = 2;

/// Seccomp mode return values for prctl(PR_GET_SECCOMP)
pub(super) const SECCOMP_MODE_DISABLED: usize = 0;
pub(super) const SECCOMP_MODE_STRICT: usize = 1;
pub(super) const SECCOMP_MODE_FILTER: usize = 2;

/// prctl option codes (Linux x86_64 ABI)
pub(super) const PR_SET_PDEATHSIG: i32 = 1;
pub(super) const PR_GET_PDEATHSIG: i32 = 2;
pub(super) const PR_GET_DUMPABLE: i32 = 3;
pub(super) const PR_SET_DUMPABLE: i32 = 4;
pub(super) const PR_GET_KEEPCAPS: i32 = 7;
pub(super) const PR_SET_KEEPCAPS: i32 = 8;
pub(super) const PR_SET_NAME: i32 = 15;
pub(super) const PR_GET_NAME: i32 = 16;
pub(super) const PR_GET_SECCOMP: i32 = 21;
pub(super) const PR_SET_SECCOMP: i32 = 22;
pub(super) const PR_CAPBSET_READ: i32 = 23;
pub(super) const PR_CAPBSET_DROP: i32 = 24;
pub(super) const PR_SET_CHILD_SUBREAPER: i32 = 36;
pub(super) const PR_GET_CHILD_SUBREAPER: i32 = 37;
pub(super) const PR_SET_NO_NEW_PRIVS: i32 = 38;
pub(super) const PR_GET_NO_NEW_PRIVS: i32 = 39;
pub(super) const PR_CAP_AMBIENT: i32 = 47;
pub(super) const PR_CAP_AMBIENT_IS_SET: u64 = 1;
pub(super) const PR_CAP_AMBIENT_RAISE: u64 = 2;
pub(super) const PR_CAP_AMBIENT_LOWER: u64 = 3;
pub(super) const PR_CAP_AMBIENT_CLEAR_ALL: u64 = 4;
pub(super) const PR_GET_SPECULATION_CTRL: i32 = 52;
pub(super) const PR_SET_SPECULATION_CTRL: i32 = 53;
pub(super) const PR_SET_MDWE: i32 = 65;
pub(super) const PR_GET_MDWE: i32 = 66;
pub(super) const PR_SET_VMA: i32 = 0x5356_4d41;
pub(super) const PR_SET_VMA_ANON_NAME: u64 = 0;

/// Linux prctl(PR_SET_MDWE / PR_GET_MDWE) flags (uapi/linux/prctl.h, Linux 6.3+/6.6+)
pub(super) const PR_MDWE_REFUSE_EXEC_GAIN: u64 = crate::process::PR_MDWE_REFUSE_EXEC_GAIN;
pub(super) const PR_MDWE_NO_INHERIT: u64 = crate::process::PR_MDWE_NO_INHERIT;
pub(super) const PR_MDWE_KNOWN_MASK: u64 = PR_MDWE_REFUSE_EXEC_GAIN | PR_MDWE_NO_INHERIT;

/// Linux prctl(PR_GET/SET_SPECULATION_CTRL) sub-operations and flags (uapi/linux/prctl.h)
pub(super) const PR_SPEC_STORE_BYPASS: u64 = 0;
pub(super) const PR_SPEC_INDIRECT_BRANCH: u64 = 1;
pub(super) const PR_SPEC_NOT_AFFECTED: usize = 0;
pub(super) const PR_SPEC_PRCTL: usize = 1 << 0;
pub(super) const PR_SPEC_ENABLE: usize = 1 << 1;
pub(super) const PR_SPEC_DISABLE: usize = 1 << 2;
pub(super) const PR_SPEC_FORCE_DISABLE: usize = 1 << 3;

/// Per-I/O flags for preadv2(2) / pwritev2(2) (uapi/linux/fs.h)
#[allow(dead_code)]
pub(super) const RWF_HIPRI: u32 = 0x0000_0001;
pub(super) const RWF_DSYNC: u32 = 0x0000_0002;
pub(super) const RWF_SYNC: u32 = 0x0000_0004;
#[allow(dead_code)]
pub(super) const RWF_NOWAIT: u32 = 0x0000_0008;
pub(super) const RWF_APPEND: u32 = 0x0000_0010;
pub(super) const RWF_NOAPPEND: u32 = 0x0000_0020;
/// Only flags with real kernel enforcement are accepted; `RWF_NOWAIT` (no
/// cache-only non-blocking read/write path) and `RWF_HIPRI` (no polled block
/// I/O path) fail closed with `EOPNOTSUPP` (matching Linux `kiocb_set_rw_flags`
/// on filesystems without `FMODE_NOWAIT` / `iopoll`).
pub(super) const RWF_SUPPORTED: u32 = RWF_DSYNC | RWF_SYNC | RWF_APPEND | RWF_NOAPPEND;

/// User-space BPF instruction opcodes (simplified encoding)
/// These define the wire format for filters passed from userspace
pub(super) const SECCOMP_USER_OP_LD_NR: u8 = 0;
pub(super) const SECCOMP_USER_OP_LD_ARG: u8 = 1;
pub(super) const SECCOMP_USER_OP_LD_CONST: u8 = 2;
pub(super) const SECCOMP_USER_OP_AND: u8 = 3;
pub(super) const SECCOMP_USER_OP_OR: u8 = 4;
pub(super) const SECCOMP_USER_OP_SHR: u8 = 5;
pub(super) const SECCOMP_USER_OP_JMP_EQ: u8 = 6;
pub(super) const SECCOMP_USER_OP_JMP_NE: u8 = 7;
pub(super) const SECCOMP_USER_OP_JMP_LT: u8 = 8;
pub(super) const SECCOMP_USER_OP_JMP_LE: u8 = 9;
pub(super) const SECCOMP_USER_OP_JMP_GT: u8 = 10;
pub(super) const SECCOMP_USER_OP_JMP_GE: u8 = 11;
pub(super) const SECCOMP_USER_OP_JMP: u8 = 12;
pub(super) const SECCOMP_USER_OP_RET: u8 = 13;

/// Seccomp action codes for RET instruction
pub(super) const SECCOMP_USER_ACTION_ALLOW: u32 = 0;
pub(super) const SECCOMP_USER_ACTION_LOG: u32 = 1;
pub(super) const SECCOMP_USER_ACTION_ERRNO: u32 = 2;
pub(super) const SECCOMP_USER_ACTION_TRAP: u32 = 3;
pub(super) const SECCOMP_USER_ACTION_KILL: u32 = 4;

/// User-space seccomp instruction structure
/// Matches the format passed from userspace via sys_seccomp(FILTER)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct UserSeccompInsn {
    /// Opcode (SECCOMP_USER_OP_*)
    pub(super) op: u8,
    pub(super) _padding: [u8; 7],
    /// First operand (varies by opcode)
    pub(super) arg0: u64,
    /// Second operand (jump targets for conditional jumps)
    pub(super) arg1: u64,
    /// Third operand (false branch offset for conditional jumps)
    pub(super) arg2: u64,
}

// Compile-time ABI size assertion.
const _: [(); 32] = [(); core::mem::size_of::<UserSeccompInsn>()];

/// User-space seccomp program header
/// Describes the filter to be installed
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct UserSeccompProg {
    /// Number of instructions
    pub(super) len: u32,
    /// Default action (applied when no instruction returns)
    pub(super) default_action: u32,
    /// Pointer to instruction array
    pub(super) filter: u64, // Using u64 instead of *const for safe Copy
}

// Compile-time ABI size assertion.
const _: [(); 16] = [(); core::mem::size_of::<UserSeccompProg>()];

// ============================================================================
// Linux ABI struct definitions for new syscalls
// ============================================================================

/// AT_FDCWD sentinel for *at() syscalls (openat, fstatat, etc.)
pub(super) const AT_FDCWD: i32 = -100;

/// struct open_how (Linux openat2 ABI)
///
/// Used by the openat2(2) syscall to specify open flags, mode, and resolve flags.
/// Compatible with Linux 5.6+ ABI.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct OpenHow {
    /// Open flags (O_RDONLY, O_WRONLY, O_CREAT, O_NOFOLLOW, etc.)
    pub(super) flags: u64,
    /// File creation mode (only used with O_CREAT)
    pub(super) mode: u64,
    /// Path resolution flags (RESOLVE_NO_SYMLINKS, RESOLVE_BENEATH, etc.)
    pub(super) resolve: u64,
}

// Compile-time ABI size assertion.
const _: [(); 24] = [(); core::mem::size_of::<OpenHow>()];
// SAFETY: three u64 fields occupy all 24 bytes. openat2 validates their
// semantic constraints separately after the copy.
unsafe impl crate::usercopy::UserCopyFrom for OpenHow {}

/// struct timeval (Linux ABI)
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TimeVal {
    pub(super) tv_sec: i64,
    pub(super) tv_usec: i64,
}

// Compile-time ABI size assertion.
const _: [(); 16] = [(); core::mem::size_of::<TimeVal>()];

/// struct timespec (Linux ABI)
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct TimeSpec {
    pub(super) tv_sec: i64,
    pub(super) tv_nsec: i64,
}

// Compile-time ABI size assertion.
const _: [(); 16] = [(); core::mem::size_of::<TimeSpec>()];

/// struct itimerval (Linux x86_64 ABI, 32 bytes, N2.6b)
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ITimerVal {
    pub(super) it_interval_sec: i64,
    pub(super) it_interval_usec: i64,
    pub(super) it_value_sec: i64,
    pub(super) it_value_usec: i64,
}

const _: [(); 32] = [(); core::mem::size_of::<ITimerVal>()];
const _: [(); 8] = [(); core::mem::align_of::<ITimerVal>()];
const _: [(); 0] = [(); core::mem::offset_of!(ITimerVal, it_interval_sec)];
const _: [(); 16] = [(); core::mem::offset_of!(ITimerVal, it_value_sec)];

/// struct itimerspec (Linux x86_64 ABI, 32 bytes, N2.6b)
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ITimerSpec {
    pub(super) it_interval_sec: i64,
    pub(super) it_interval_nsec: i64,
    pub(super) it_value_sec: i64,
    pub(super) it_value_nsec: i64,
}

const _: [(); 32] = [(); core::mem::size_of::<ITimerSpec>()];
const _: [(); 8] = [(); core::mem::align_of::<ITimerSpec>()];
const _: [(); 0] = [(); core::mem::offset_of!(ITimerSpec, it_interval_sec)];
const _: [(); 16] = [(); core::mem::offset_of!(ITimerSpec, it_value_sec)];

/// struct sigevent (Linux x86_64 ABI, 64 bytes, N2.6b)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SigEvent {
    pub(super) sigev_value: u64,
    pub(super) sigev_signo: i32,
    pub(super) sigev_notify: i32,
    pub(super) sigev_notify_tid: i32,
    pub(super) _pad: [u8; 44],
}

impl Default for SigEvent {
    fn default() -> Self {
        Self {
            sigev_value: 0,
            sigev_signo: 0,
            sigev_notify: 0,
            sigev_notify_tid: 0,
            _pad: [0; 44],
        }
    }
}

const _: [(); 64] = [(); core::mem::size_of::<SigEvent>()];
const _: [(); 8] = [(); core::mem::align_of::<SigEvent>()];
const _: [(); 0] = [(); core::mem::offset_of!(SigEvent, sigev_value)];
const _: [(); 8] = [(); core::mem::offset_of!(SigEvent, sigev_signo)];
const _: [(); 12] = [(); core::mem::offset_of!(SigEvent, sigev_notify)];
const _: [(); 16] = [(); core::mem::offset_of!(SigEvent, sigev_notify_tid)];

/// struct utsname (Linux ABI, fixed-size strings)
///
/// (LOW leg): Linux `new_utsname` is 6 x [u8;65] = 390
/// bytes INCLUDING `domainname`. The former 5-field 325-byte layout left the
/// caller's last 65 bytes unwritten (musl/glibc buffers are 390B), i.e.
/// domainname read back as uninitialized user stack. Enforced by abi-check.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct UtsName {
    pub(super) sysname: [u8; 65],
    pub(super) nodename: [u8; 65],
    pub(super) release: [u8; 65],
    pub(super) version: [u8; 65],
    pub(super) machine: [u8; 65],
    pub(super) domainname: [u8; 65],
}

impl Default for UtsName {
    fn default() -> Self {
        Self {
            sysname: [0; 65],
            nodename: [0; 65],
            release: [0; 65],
            version: [0; 65],
            machine: [0; 65],
            domainname: [0; 65],
        }
    }
}

// Compile-time ABI size assertion (Linux new_utsname).
const _: [(); 390] = [(); core::mem::size_of::<UtsName>()];

/// Linux dirent64 layout for getdents64 syscall
#[repr(C)]
pub(super) struct LinuxDirent64 {
    pub(super) d_ino: u64,
    pub(super) d_off: i64,
    pub(super) d_reclen: u16,
    pub(super) d_type: u8,
    // followed by name bytes + '\0'
}

// The Rust object includes five bytes of tail padding, but Linux places the
// flexible `d_name[]` tail immediately after `d_type` at byte offset 19.
// Never use size_of::<LinuxDirent64>() as the wire tail offset.
const _: [(); 24] = [(); core::mem::size_of::<LinuxDirent64>()];
pub const LINUX_DIRENT64_NAME_OFFSET: usize = core::mem::offset_of!(LinuxDirent64, d_type) + 1;
const _: [(); 19] = [(); LINUX_DIRENT64_NAME_OFFSET];

// ============================================================================
// Signal Stack ABI (Linux x86_64 stack_t, N2.6a)
// ============================================================================

/// Linux x86_64 `stack_t` wire layout for `sigaltstack(2)` (24 bytes, explicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StackT {
    pub(super) ss_sp: u64,
    pub(super) ss_flags: i32,
    pub(super) _pad: i32,
    pub(super) ss_size: usize,
}

const _: [(); 24] = [(); core::mem::size_of::<StackT>()];
const _: [(); 8] = [(); core::mem::align_of::<StackT>()];
const _: [(); 0] = [(); core::mem::offset_of!(StackT, ss_sp)];
const _: [(); 8] = [(); core::mem::offset_of!(StackT, ss_flags)];
const _: [(); 16] = [(); core::mem::offset_of!(StackT, ss_size)];

// ============================================================================
// Socket ABI (Linux x86_64)
// ============================================================================

/// Socket type flags (Linux ABI)
pub(super) const SOCK_NONBLOCK: u32 = 0o4000; // O_NONBLOCK
pub(super) const SOCK_CLOEXEC: u32 = 0o2000000; // O_CLOEXEC

/// sendto/recvfrom/sendmsg/recvmsg flags we support
pub(super) const MSG_PEEK: u32 = 0x02;
pub(super) const MSG_CTRUNC: u32 = 0x08;
pub(super) const MSG_TRUNC: u32 = 0x20;
pub(super) const MSG_DONTWAIT: u32 = 0x40;
pub(super) const MSG_EOR: u32 = 0x80;
pub(super) const MSG_ERRQUEUE: u32 = 0x2000;
pub(super) const MSG_NOSIGNAL: u32 = 0x4000;
pub(super) const MSG_WAITFORONE: u32 = 0x1_0000;
pub(super) const MSG_ZEROCOPY: u32 = 0x0400_0000;
pub(super) const MSG_FASTOPEN: u32 = 0x2000_0000;
pub(super) const MSG_CMSG_CLOEXEC: u32 = 0x4000_0000;

/// Control message types (`SOL_SOCKET` ancillary data, Linux x86_64 ABI)
pub(super) const SCM_RIGHTS: i32 = 1;
pub(super) const SCM_CREDENTIALS: i32 = 2;

/// Socket option levels (Linux x86_64 ABI)
pub(super) const IPPROTO_IP: i32 = 0;
pub(super) const SOL_SOCKET: i32 = 1;
pub(super) const IPPROTO_TCP: i32 = 6;
pub(super) const IPPROTO_IPV6: i32 = 41;

/// SOL_SOCKET option names (Linux x86_64 ABI)
pub(super) const SO_REUSEADDR: i32 = 2;
pub(super) const SO_TYPE: i32 = 3;
pub(super) const SO_ERROR: i32 = 4;
pub(super) const SO_DONTROUTE: i32 = 5;
pub(super) const SO_BROADCAST: i32 = 6;
pub(super) const SO_SNDBUF: i32 = 7;
pub(super) const SO_RCVBUF: i32 = 8;
pub(super) const SO_KEEPALIVE: i32 = 9;
pub(super) const SO_NO_CHECK: i32 = 11;
pub(super) const SO_PRIORITY: i32 = 12;
pub(super) const SO_LINGER: i32 = 13;
pub(super) const SO_REUSEPORT: i32 = 15;
pub(super) const SO_ATTACH_FILTER: i32 = 26;
pub(super) const SO_DETACH_BPF: i32 = 27;
pub(super) const SO_ATTACH_BPF: i32 = 50;
pub(super) const SO_PASSCRED: i32 = 16;
pub(super) const SO_PEERCRED: i32 = 17;
pub(super) const SO_RCVLOWAT: i32 = 18;
pub(super) const SO_SNDLOWAT: i32 = 19;
pub(super) const SO_RCVTIMEO: i32 = 20;
pub(super) const SO_SNDTIMEO: i32 = 21;
pub(super) const SO_BINDTODEVICE: i32 = 25;
pub(super) const SO_TIMESTAMP: i32 = 29;
pub(super) const SO_ACCEPTCONN: i32 = 30;
pub(super) const SO_TIMESTAMPNS: i32 = 35;
pub(super) const SO_MARK: i32 = 36;
pub(super) const SO_PROTOCOL: i32 = 38;
pub(super) const SO_DOMAIN: i32 = 39;
pub(super) const SO_BUSY_POLL: i32 = 46;
pub(super) const SO_ZEROCOPY: i32 = 60;

/// SOL_UDP protocol level & options (Linux x86_64 ABI)
pub(super) const SOL_UDP: i32 = 17;
pub(super) const UDP_SEGMENT: i32 = 103;

/// Linux `<linux/errqueue.h>` `sock_extended_err` constants for `MSG_ZEROCOPY`.
pub(super) const SO_EE_ORIGIN_ZEROCOPY: u8 = 5;
pub(super) const SO_EE_CODE_ZEROCOPY_COPIED: u8 = 1;

/// IPPROTO_TCP option names (Linux x86_64 ABI)
pub(super) const TCP_NODELAY: i32 = 1;
pub(super) const TCP_MAXSEG: i32 = 2;
pub(super) const TCP_CORK: i32 = 3;
pub(super) const TCP_KEEPIDLE: i32 = 4;
pub(super) const TCP_KEEPINTVL: i32 = 5;
pub(super) const TCP_KEEPCNT: i32 = 6;
pub(super) const TCP_SYNCNT: i32 = 7;
pub(super) const TCP_LINGER2: i32 = 8;
pub(super) const TCP_DEFER_ACCEPT: i32 = 9;
pub(super) const TCP_WINDOW_CLAMP: i32 = 10;
pub(super) const TCP_INFO: i32 = 11;
pub(super) const TCP_QUICKACK: i32 = 12;
pub(super) const TCP_CONGESTION: i32 = 13;
pub(super) const TCP_USER_TIMEOUT: i32 = 18;
pub(super) const TCP_FASTOPEN: i32 = 23;
pub(super) const TCP_FASTOPEN_CONNECT: i32 = 30;

/// IPPROTO_IP option names (Linux x86_64 ABI)
pub(super) const IP_TOS: i32 = 1;
pub(super) const IP_TTL: i32 = 2;
pub(super) const IP_PKTINFO: i32 = 8;
pub(super) const IP_RECVERR: i32 = 11;
pub(super) const IP_RECVTTL: i32 = 12;
pub(super) const IP_RECVTOS: i32 = 13;
pub(super) const IP_FREEBIND: i32 = 15;
pub(super) const IP_TRANSPARENT: i32 = 19;
pub(super) const IP_MULTICAST_IF: i32 = 32;
pub(super) const IP_MULTICAST_TTL: i32 = 33;
pub(super) const IP_MULTICAST_LOOP: i32 = 34;
pub(super) const IP_ADD_MEMBERSHIP: i32 = 35;
pub(super) const IP_DROP_MEMBERSHIP: i32 = 36;
/// Unsupported legacy `ip_tables` `SOL_IP` socket options (Linux x86_64 ABI).
/// Nilix has no legacy iptables backend and rejects these with `ENOPROTOOPT`.
pub(super) const IPT_SO_SET_REPLACE: i32 = 64;
pub(super) const IPT_SO_SET_ADD_COUNTERS: i32 = 65;
pub(super) const IPT_SO_GET_INFO: i32 = 64;
pub(super) const IPT_SO_GET_ENTRIES: i32 = 65;
pub(super) const IPT_SO_GET_REVISION_MATCH: i32 = 66;
pub(super) const IPT_SO_GET_REVISION_TARGET: i32 = 67;
/// Netfilter conntrack / NAT original-destination `SOL_IP` socket option (Linux x86_64 ABI).
pub(super) const SO_ORIGINAL_DST: i32 = 80;

/// IPPROTO_IPV6 option names (Linux x86_64 ABI, N4.5)
pub(super) const IPV6_UNICAST_HOPS: i32 = 16;
pub(super) const IPV6_MULTICAST_IF: i32 = 17;
pub(super) const IPV6_MULTICAST_HOPS: i32 = 18;
pub(super) const IPV6_MULTICAST_LOOP: i32 = 19;
pub(super) const IPV6_ADD_MEMBERSHIP: i32 = 20;
pub(super) const IPV6_DROP_MEMBERSHIP: i32 = 21;
pub(super) const IPV6_RECVERR: i32 = 25;
pub(super) const IPV6_V6ONLY: i32 = 26;
pub(super) const IPV6_RECVPKTINFO: i32 = 49;
pub(super) const IPV6_PKTINFO: i32 = 50;
pub(super) const IPV6_RECVHOPLIMIT: i32 = 51;
pub(super) const IPV6_HOPLIMIT: i32 = 52;
pub(super) const IPV6_RECVTCLASS: i32 = 66;
pub(super) const IPV6_TCLASS: i32 = 67;

/// Socket/interface/route ioctl commands (Linux x86_64 ABI, N4.5)
pub(super) const SIOCADDRT: u64 = 0x890b;
pub(super) const SIOCDELRT: u64 = 0x890c;
pub(super) const SIOCGIFNAME: u64 = 0x8910;
pub(super) const SIOCGIFCONF: u64 = 0x8912;
pub(super) const SIOCGIFFLAGS: u64 = 0x8913;
pub(super) const SIOCSIFFLAGS: u64 = 0x8914;
pub(super) const SIOCGIFADDR: u64 = 0x8915;
pub(super) const SIOCSIFADDR: u64 = 0x8916;
pub(super) const SIOCGIFBRDADDR: u64 = 0x8919;
pub(super) const SIOCGIFNETMASK: u64 = 0x891b;
pub(super) const SIOCSIFNETMASK: u64 = 0x891c;
pub(super) const SIOCGIFMTU: u64 = 0x8921;
pub(super) const SIOCSIFMTU: u64 = 0x8922;
pub(super) const SIOCGIFHWADDR: u64 = 0x8927;
pub(super) const SIOCGIFINDEX: u64 = 0x8933;
pub(super) const SIOCGIFTXQLEN: u64 = 0x8942;
pub(super) const SIOCSIFTXQLEN: u64 = 0x8943;
pub(super) const SIOCGIFVLAN: u64 = 0x8982;
pub(super) const SIOCSIFVLAN: u64 = 0x8983;
pub(super) const ARPHRD_ETHER: u16 = 1;
pub(super) const ARPHRD_LOOPBACK: u16 = 772;

/// Maximum UDP payload size
pub(super) const UDP_MAX_PAYLOAD: usize = 65507;

/// struct msghdr (Linux x86_64 ABI compatible, 56 bytes, explicit padding)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct MsgHdr {
    pub(super) msg_name: *mut u8,
    pub(super) msg_namelen: u32,
    pub(super) _pad0: u32,
    pub(super) msg_iov: *const Iovec,
    pub(super) msg_iovlen: usize,
    pub(super) msg_control: *mut u8,
    pub(super) msg_controllen: usize,
    pub(super) msg_flags: i32,
    pub(super) _pad1: u32,
}

const _: [(); 56] = [(); core::mem::size_of::<MsgHdr>()];
const _: [(); 8] = [(); core::mem::align_of::<MsgHdr>()];
const _: [(); 0] = [(); core::mem::offset_of!(MsgHdr, msg_name)];
const _: [(); 8] = [(); core::mem::offset_of!(MsgHdr, msg_namelen)];
const _: [(); 16] = [(); core::mem::offset_of!(MsgHdr, msg_iov)];
const _: [(); 24] = [(); core::mem::offset_of!(MsgHdr, msg_iovlen)];
const _: [(); 32] = [(); core::mem::offset_of!(MsgHdr, msg_control)];
const _: [(); 40] = [(); core::mem::offset_of!(MsgHdr, msg_controllen)];
const _: [(); 48] = [(); core::mem::offset_of!(MsgHdr, msg_flags)];

/// struct mmsghdr (Linux x86_64 ABI compatible, 64 bytes, explicit padding)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct MMsgHdr {
    pub(super) msg_hdr: MsgHdr,
    pub(super) msg_len: u32,
    pub(super) _pad: u32,
}

const _: [(); 64] = [(); core::mem::size_of::<MMsgHdr>()];
const _: [(); 8] = [(); core::mem::align_of::<MMsgHdr>()];
const _: [(); 0] = [(); core::mem::offset_of!(MMsgHdr, msg_hdr)];
const _: [(); 56] = [(); core::mem::offset_of!(MMsgHdr, msg_len)];

/// struct sockaddr_in (Linux x86_64 ABI compatible)
///
/// Used by socket syscalls for IPv4 address specification.
/// All multi-byte fields are in network byte order.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SockAddrIn {
    /// Address family (AF_INET = 2)
    pub(super) sin_family: u16,
    /// Port number (network byte order)
    pub(super) sin_port: u16,
    /// IPv4 address as the exact four network-order bytes from `struct in_addr`.
    pub(super) sin_addr: [u8; 4],
    /// Padding to 16 bytes (Linux ABI)
    pub(super) sin_zero: [u8; 8],
}

// Compile-time ABI size assertion.
const _: [(); 16] = [(); core::mem::size_of::<SockAddrIn>()];
const _: [(); 4] = [(); core::mem::offset_of!(SockAddrIn, sin_addr)];
const _: [(); 4] = [(); core::mem::align_of::<SockAddrIn>()];

impl SockAddrIn {
    /// Create from Ipv4Addr and port (host byte order).
    pub(super) fn from_addr(ip: [u8; 4], port: u16) -> Self {
        Self {
            sin_family: AF_INET as u16,
            sin_port: port.to_be(),
            sin_addr: ip,
            sin_zero: [0; 8],
        }
    }

    /// Extract IP address as [u8; 4] in network byte order.
    pub(super) fn ip_bytes(&self) -> [u8; 4] {
        self.sin_addr
    }

    /// Extract port in host byte order.
    pub(super) fn port(&self) -> u16 {
        u16::from_be(self.sin_port)
    }
}

/// byte-level Linux ABI oracle.
///
/// This is intentionally independent of the bundled userspace wrappers. It
/// pins the native x86_64 `sa_family_t` bytes, network-order port/address bytes,
/// and the flexible-tail offset used by a host C `linux_dirent64` consumer.
pub fn run_linux_wire_abi_self_test() {
    let addr = SockAddrIn::from_addr([127, 0, 0, 1], 8080);
    let bytes = unsafe {
        // lint-repr-c-copy: allow (SockAddrIn is compile-time 16-byte, padding-free, and fully initialized)
        core::slice::from_raw_parts(
            &addr as *const SockAddrIn as *const u8,
            core::mem::size_of::<SockAddrIn>(),
        )
    };
    assert_eq!(
        bytes,
        &[2, 0, 0x1f, 0x90, 127, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        "sockaddr_in wire bytes differ from Linux x86_64 ABI"
    );
    assert_eq!(addr.ip_bytes(), [127, 0, 0, 1]);
    assert_eq!(addr.port(), 8080);
    assert_eq!(core::mem::align_of::<SockAddrIn>(), 4);
    assert_eq!(LINUX_DIRENT64_NAME_OFFSET, 19);
}

/// struct sockaddr_in6 (Linux x86_64 ABI, 28 bytes, N4.5)
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SockAddrIn6 {
    /// Address family (`AF_INET6 = 10`)
    pub(super) sin6_family: u16,
    /// Port number (network byte order)
    pub(super) sin6_port: u16,
    /// IPv6 flow information (network byte order)
    pub(super) sin6_flowinfo: u32,
    /// IPv6 address (16 bytes, network byte order)
    pub(super) sin6_addr: [u8; 16],
    /// Scope ID (interface index for link-local)
    pub(super) sin6_scope_id: u32,
}

const _: [(); 28] = [(); core::mem::size_of::<SockAddrIn6>()];
const _: [(); 4] = [(); core::mem::align_of::<SockAddrIn6>()];
const _: [(); 0] = [(); core::mem::offset_of!(SockAddrIn6, sin6_family)];
const _: [(); 2] = [(); core::mem::offset_of!(SockAddrIn6, sin6_port)];
const _: [(); 4] = [(); core::mem::offset_of!(SockAddrIn6, sin6_flowinfo)];
const _: [(); 8] = [(); core::mem::offset_of!(SockAddrIn6, sin6_addr)];
const _: [(); 24] = [(); core::mem::offset_of!(SockAddrIn6, sin6_scope_id)];

impl SockAddrIn6 {
    pub(super) fn from_addr(ip6: [u8; 16], port: u16, scope_id: u32) -> Self {
        Self {
            sin6_family: AF_INET6 as u16,
            sin6_port: port.to_be(),
            sin6_flowinfo: 0,
            sin6_addr: ip6,
            sin6_scope_id: scope_id,
        }
    }

    #[inline]
    pub(super) fn port(&self) -> u16 {
        u16::from_be(self.sin6_port)
    }
}

/// struct ifreq (Linux x86_64 ABI, 40 bytes, N4.5)
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
pub(super) struct IfReq {
    /// Null-terminated interface name (`IFNAMSIZ = 16`)
    pub(super) ifr_name: [u8; 16],
    /// Union payload (`ifr_addr`/`ifr_flags`/`ifr_mtu`/`ifr_ifindex`/`ifr_hwaddr`, 24 bytes)
    pub(super) ifr_data: [u8; 24],
}

const _: [(); 40] = [(); core::mem::size_of::<IfReq>()];
const _: [(); 8] = [(); core::mem::align_of::<IfReq>()];
const _: [(); 0] = [(); core::mem::offset_of!(IfReq, ifr_name)];
const _: [(); 16] = [(); core::mem::offset_of!(IfReq, ifr_data)];

impl Default for IfReq {
    fn default() -> Self {
        Self {
            ifr_name: [0; 16],
            ifr_data: [0; 24],
        }
    }
}

/// struct ifconf (Linux x86_64 ABI, 16 bytes, N4.5)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct IfConf {
    /// Buffer byte length (in/out)
    pub(super) ifc_len: i32,
    pub(super) _pad: u32,
    /// User buffer pointer (`struct ifreq *`)
    pub(super) ifc_buf: u64,
}

const _: [(); 16] = [(); core::mem::size_of::<IfConf>()];
const _: [(); 8] = [(); core::mem::align_of::<IfConf>()];
const _: [(); 0] = [(); core::mem::offset_of!(IfConf, ifc_len)];
const _: [(); 8] = [(); core::mem::offset_of!(IfConf, ifc_buf)];

/// struct rtentry (Linux x86_64 ABI, 120 bytes, N4.5 `SIOCADDRT`/`SIOCDELRT`)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct RtEntry {
    pub(super) rt_pad1: u64,
    pub(super) rt_dst: [u8; 16],
    pub(super) rt_gateway: [u8; 16],
    pub(super) rt_genmask: [u8; 16],
    pub(super) rt_flags: u16,
    pub(super) rt_pad2: i16,
    pub(super) _pad2_align: u32,
    pub(super) rt_pad3: u64,
    pub(super) rt_tos: u8,
    pub(super) rt_class: u8,
    pub(super) rt_pad4: [u8; 6],
    pub(super) rt_metric: i16,
    pub(super) _pad_dev: [u8; 6],
    pub(super) rt_dev: u64,
    pub(super) rt_mtu: u64,
    pub(super) rt_window: u64,
    pub(super) rt_irtt: u16,
    pub(super) _pad_tail: [u8; 6],
}

const _: [(); 120] = [(); core::mem::size_of::<RtEntry>()];
const _: [(); 8] = [(); core::mem::align_of::<RtEntry>()];
const _: [(); 0] = [(); core::mem::offset_of!(RtEntry, rt_pad1)];
const _: [(); 8] = [(); core::mem::offset_of!(RtEntry, rt_dst)];
const _: [(); 24] = [(); core::mem::offset_of!(RtEntry, rt_gateway)];
const _: [(); 40] = [(); core::mem::offset_of!(RtEntry, rt_genmask)];
const _: [(); 56] = [(); core::mem::offset_of!(RtEntry, rt_flags)];
const _: [(); 64] = [(); core::mem::offset_of!(RtEntry, rt_pad3)];
const _: [(); 72] = [(); core::mem::offset_of!(RtEntry, rt_tos)];
const _: [(); 73] = [(); core::mem::offset_of!(RtEntry, rt_class)];
const _: [(); 80] = [(); core::mem::offset_of!(RtEntry, rt_metric)];
const _: [(); 88] = [(); core::mem::offset_of!(RtEntry, rt_dev)];
const _: [(); 96] = [(); core::mem::offset_of!(RtEntry, rt_mtu)];
const _: [(); 104] = [(); core::mem::offset_of!(RtEntry, rt_window)];
const _: [(); 112] = [(); core::mem::offset_of!(RtEntry, rt_irtt)];

/// struct sockaddr_un (Linux x86_64 ABI, 110 bytes, N4.1)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct SockAddrUn {
    pub(super) sun_family: u16,
    pub(super) sun_path: [u8; 108],
}

const _: [(); 110] = [(); core::mem::size_of::<SockAddrUn>()];
const _: [(); 2] = [(); core::mem::align_of::<SockAddrUn>()];
const _: [(); 0] = [(); core::mem::offset_of!(SockAddrUn, sun_family)];
const _: [(); 2] = [(); core::mem::offset_of!(SockAddrUn, sun_path)];

/// struct cmsghdr (Linux x86_64 ABI, 16 bytes, N4.1)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CMsgHdr {
    pub(super) cmsg_len: usize,
    pub(super) cmsg_level: i32,
    pub(super) cmsg_type: i32,
}

const _: [(); 16] = [(); core::mem::size_of::<CMsgHdr>()];
const _: [(); 8] = [(); core::mem::align_of::<CMsgHdr>()];
const _: [(); 0] = [(); core::mem::offset_of!(CMsgHdr, cmsg_len)];
const _: [(); 8] = [(); core::mem::offset_of!(CMsgHdr, cmsg_level)];
const _: [(); 12] = [(); core::mem::offset_of!(CMsgHdr, cmsg_type)];

/// struct sock_extended_err (Linux `<linux/errqueue.h>` x86_64 ABI, 16 bytes)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SockExtendedErr {
    pub(super) ee_errno: u32,
    pub(super) ee_origin: u8,
    pub(super) ee_type: u8,
    pub(super) ee_code: u8,
    pub(super) ee_pad: u8,
    pub(super) ee_info: u32,
    pub(super) ee_data: u32,
}

const _: [(); 16] = [(); core::mem::size_of::<SockExtendedErr>()];
const _: [(); 4] = [(); core::mem::align_of::<SockExtendedErr>()];
const _: [(); 0] = [(); core::mem::offset_of!(SockExtendedErr, ee_errno)];
const _: [(); 4] = [(); core::mem::offset_of!(SockExtendedErr, ee_origin)];
const _: [(); 5] = [(); core::mem::offset_of!(SockExtendedErr, ee_type)];
const _: [(); 6] = [(); core::mem::offset_of!(SockExtendedErr, ee_code)];
const _: [(); 7] = [(); core::mem::offset_of!(SockExtendedErr, ee_pad)];
const _: [(); 8] = [(); core::mem::offset_of!(SockExtendedErr, ee_info)];
const _: [(); 12] = [(); core::mem::offset_of!(SockExtendedErr, ee_data)];

/// struct ucred (Linux x86_64 ABI, 12 bytes, N4.1 `SO_PEERCRED`)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct UCred {
    pub(super) pid: i32,
    pub(super) uid: u32,
    pub(super) gid: u32,
}

const _: [(); 12] = [(); core::mem::size_of::<UCred>()];
const _: [(); 4] = [(); core::mem::align_of::<UCred>()];
const _: [(); 0] = [(); core::mem::offset_of!(UCred, pid)];
const _: [(); 4] = [(); core::mem::offset_of!(UCred, uid)];
const _: [(); 8] = [(); core::mem::offset_of!(UCred, gid)];

/// struct epoll_event (Linux x86_64 ABI, 12 bytes packed, N4.2 `epoll*`)
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EpollEvent {
    pub(super) events: u32,
    pub(super) data: u64,
}

const _: [(); 12] = [(); core::mem::size_of::<EpollEvent>()];
const _: [(); 1] = [(); core::mem::align_of::<EpollEvent>()];
const _: [(); 0] = [(); core::mem::offset_of!(EpollEvent, events)];
const _: [(); 4] = [(); core::mem::offset_of!(EpollEvent, data)];

/// struct itimerspec (Linux x86_64 ABI, 32 bytes, N4.3 `timerfd_*`)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ItimerSpec {
    pub(super) it_interval: TimeSpec,
    pub(super) it_value: TimeSpec,
}

const _: [(); 32] = [(); core::mem::size_of::<ItimerSpec>()];
const _: [(); 8] = [(); core::mem::align_of::<ItimerSpec>()];
const _: [(); 0] = [(); core::mem::offset_of!(ItimerSpec, it_interval)];
const _: [(); 16] = [(); core::mem::offset_of!(ItimerSpec, it_value)];

/// struct signalfd_siginfo (Linux x86_64 ABI, 128 bytes, N4.3 `signalfd*`)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct SignalfdSiginfo {
    pub(super) ssi_signo: u32,
    pub(super) ssi_errno: i32,
    pub(super) ssi_code: i32,
    pub(super) ssi_pid: u32,
    pub(super) ssi_uid: u32,
    pub(super) ssi_fd: i32,
    pub(super) ssi_tid: u32,
    pub(super) ssi_band: u32,
    pub(super) ssi_overrun: u32,
    pub(super) ssi_trapno: u32,
    pub(super) ssi_status: i32,
    pub(super) ssi_int: i32,
    pub(super) ssi_ptr: u64,
    pub(super) ssi_utime: u64,
    pub(super) ssi_stime: u64,
    pub(super) ssi_addr: u64,
    pub(super) ssi_addr_lsb: u16,
    pub(super) __pad2: u16,
    pub(super) ssi_syscall: i32,
    pub(super) ssi_call_addr: u64,
    pub(super) ssi_arch: u32,
    pub(super) __pad: [u8; 28],
}

const _: [(); 128] = [(); core::mem::size_of::<SignalfdSiginfo>()];
const _: [(); 8] = [(); core::mem::align_of::<SignalfdSiginfo>()];
const _: [(); 0] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_signo)];
const _: [(); 4] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_errno)];
const _: [(); 8] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_code)];
const _: [(); 12] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_pid)];
const _: [(); 16] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_uid)];
const _: [(); 44] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_int)];
const _: [(); 48] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_ptr)];
const _: [(); 80] = [(); core::mem::offset_of!(SignalfdSiginfo, ssi_addr_lsb)];

/// AF_UNSPEC / AF_UNIX / AF_INET / AF_INET6 / AF_NETLINK constants (Linux x86_64 ABI)
pub(super) const AF_UNSPEC: u32 = 0;
pub(super) const AF_UNIX: u32 = 1;
pub(super) const AF_INET: u32 = 2;
pub(super) const AF_INET6: u32 = 10;
pub(super) const AF_NETLINK: u32 = 16;

/// Linux `struct sockaddr_nl` (`<linux/netlink.h>`, 12 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SockAddrNl {
    pub nl_family: u16,
    pub nl_pad: u16,
    pub nl_pid: u32,
    pub nl_groups: u32,
}

const _: () = assert!(core::mem::size_of::<SockAddrNl>() == 12);
const _: [(); 0] = [(); core::mem::offset_of!(SockAddrNl, nl_family)];
const _: [(); 4] = [(); core::mem::offset_of!(SockAddrNl, nl_pid)];
const _: [(); 8] = [(); core::mem::offset_of!(SockAddrNl, nl_groups)];

/// Socket file descriptor wrapper for fd_table.
///
/// Stores the CapId (interior-mutable for detached `SCM_RIGHTS` re-binding)
/// and socket_id together in 16 bytes (inline inside `FileDescriptor` SBO).
pub(crate) struct SocketFile {
    /// Capability ID referencing this socket in cap_table (0 = detached in-flight)
    cap_id: core::sync::atomic::AtomicU64,
    /// Socket ID in socket_table()
    pub(super) socket_id: u64,
}

const _: () = assert!(core::mem::size_of::<SocketFile>() == 16);

impl Clone for SocketFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            socket_id: self.socket_id,
        }
    }
}

impl SocketFile {
    pub(super) fn new(cap_id: cap::CapId, socket_id: u64) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            socket_id,
        }
    }

    pub(super) fn new_detached(socket_id: u64) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            socket_id,
        }
    }

    #[inline]
    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

/// S_IFSOCK constant - socket file type marker
pub(super) const S_IFSOCK: u32 = 0o140000;

impl crate::process::FileOps for SocketFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let socket = net::socket_table()
            .get(self.socket_id)
            .ok_or(SyscallError::EBADF)?;
        Ok(2 | socket.file_status_flags()) // O_RDWR, shared across dup/fork
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let flags = crate::process::mutable_file_status_bits(flags)?;
        let socket = net::socket_table()
            .get(self.socket_id)
            .ok_or(SyscallError::EBADF)?;
        socket.set_file_status_flags(flags);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        // Increment the SOCKET refcount on clone (for dup/fork POSIX semantics).
        //
        // NOTE: If the socket was already closed/removed from the table,
        // get() returns None and we create a SocketFile pointing to a dead
        // socket. This is acceptable because:
        // 1. Any operation on the dead socket will fail gracefully (EBADF)
        // 2. Drop will do nothing (get() returns None again)
        // 3. The FileOps trait doesn't allow returning errors from clone_box
        //
        // This edge case can occur if the socket is closed between dup/fork
        // initiation and completion - a valid race condition in concurrent
        // environments.
        // U.S3-A2 FIX (CRITICAL self-deadlock): clone_box is PURE with respect to
        // the cap_table — it does NOT take the Process lock or bump the CapEntry
        // refcount. The prior U.S2-SLICE-2 code did `try_get_process(pid).lock()`
        // + `cap_table.increment_refcount()` HERE, but EVERY clone_box caller
        // (sys_dup/dup2/dup3, fcntl F_DUPFD, fork.rs:443, the CLONE_FILES snapshot
        // at :3833) already holds THAT SAME Process spin::Mutex — a non-reentrant
        // lock — so any dup/fork of a socket fd was a same-CPU self-deadlock,
        // masked only because no boot/musl path dups a live socket. The cap
        // refcount is now bumped EXPLICITLY at each call site under the
        // already-held guard AFTER the fd install succeeds (U.S3-A3), and copied
        // verbatim (not incremented) into the fork child table (U.S3-A1
        // CapSlot::clone). See `remove_fd` (process.rs) for the matching decrement
        // via the generic `FileOps::cap_id()` accessor.
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        // allocate/admit the exact-lifetime outer owner before
        // incrementing socket ownership. Finalization is infallible, so no
        // compensating refcount rollback is needed under Process.
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        let socket = net::socket_table().get(self.socket_id);
        if let Some(socket) = socket.as_ref() {
            socket.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        let socket = net::socket_table().get(self.socket_id);
        if let Some(socket) = socket.as_ref() {
            socket.increment_refcount();
        }
        Ok(prepared.finalize(SocketFile::new_detached(self.socket_id)))
    }

    /// U.S3-B FIX: expose this fd's CapId so the generic `remove_fd` /
    /// dup / exec-cloexec / exit paths can decrement its refcount without
    /// downcasting to the concrete `SocketFile` type. Returns `None` only when
    /// detached in-flight before `set_cap_id` binds the receiver's capability.
    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "SocketFile"
    }

    // poll/select: classify a socket fd for the readiness probe. Carries ONLY
    // the Copy ids (cap_id, socket_id) — NEVER an Arc<SocketState> — so the probe
    // pass re-resolves the socket fresh each tick under no lock and a Drop-bearing
    // TCB is never parked here. Without this override the fd would fall through to
    // the FileOps default (AlwaysReady) and report spurious POLLIN/POLLOUT every
    // tick, and SocketState::poll_readiness would be dead code.
    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::Socket {
            cap_id: self.cap_id_val(),
            socket_id: self.socket_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.socket_id,
            nlink: 1,
            mode: S_IFSOCK | 0o666, // Socket with rw-rw-rw- permissions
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

/// Socket cleanup on Drop with reference counting.
///
/// When a SocketFile is dropped (via sys_close or process exit), we decrement
/// the socket's reference count. Only when the refcount reaches 0 do we fully
/// close the socket, releasing the port binding and waking any waiters.
///
/// This preserves POSIX semantics for:
/// - dup()/dup2()/dup3(): Multiple FDs can share one socket
/// - fork(): Child inherits socket FDs with proper refcounting
///
/// The reference count is:
/// - Initialized to 1 at socket creation
/// - Incremented in clone_box() (called by dup/fork)
/// - Decremented here on drop
impl Drop for SocketFile {
    fn drop(&mut self) {
        // Decrement refcount; only close when reaching 0
        if let Some(sock) = net::socket_table().get(self.socket_id) {
            if sock.decrement_refcount() == 0 {
                net::socket_table().close(self.socket_id);
                crate::epoll::detach_watches_for_wait_key(crate::wait_key::WaitKey::InetSocket(
                    self.socket_id,
                ));
            }
        }
    }
}

/// `AF_UNIX` socket file descriptor wrapper for `fd_table`.
///
/// 24 bytes (`align 8`), stored 100% inline inside `FileDescriptor`'s 40-byte SBO.
/// Caches a `Weak<UnixSocketState>` so hot `read`/`write`/`sendto`/`recvfrom`
/// calls resolve the socket without locking the global `UNIX_TABLE`.
pub(crate) struct UnixSocketFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub(super) unix_id: u64,
    cached_sock: alloc::sync::Weak<crate::unix_socket::UnixSocketState>,
}

const _: () = assert!(core::mem::size_of::<UnixSocketFile>() == 24);

impl Clone for UnixSocketFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            unix_id: self.unix_id,
            cached_sock: self.cached_sock.clone(),
        }
    }
}

impl UnixSocketFile {
    pub(super) fn new(cap_id: cap::CapId, unix_id: u64) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            unix_id,
            cached_sock: alloc::sync::Weak::new(),
        }
    }

    pub(super) fn new_with_sock(
        cap_id: cap::CapId,
        sock: &alloc::sync::Arc<crate::unix_socket::UnixSocketState>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            unix_id: sock.id,
            cached_sock: alloc::sync::Arc::downgrade(sock),
        }
    }

    pub(crate) fn new_detached_with_sock(
        unix_id: u64,
        cached_sock: alloc::sync::Weak<crate::unix_socket::UnixSocketState>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            unix_id,
            cached_sock,
        }
    }

    #[inline]
    pub(super) fn cached_sock_upgrade(
        &self,
    ) -> Option<alloc::sync::Arc<crate::unix_socket::UnixSocketState>> {
        self.cached_sock
            .upgrade()
            .filter(|sock| sock.id == self.unix_id)
    }

    #[inline]
    pub(super) fn resolve_sock(
        &self,
    ) -> Option<alloc::sync::Arc<crate::unix_socket::UnixSocketState>> {
        if let Some(sock) = self.cached_sock_upgrade() {
            return Some(sock);
        }
        crate::unix_socket::get_unix_socket(self.unix_id)
    }

    #[inline]
    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for UnixSocketFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let sock = self.resolve_sock().ok_or(SyscallError::EBADF)?;
        Ok(2 | sock.file_status_flags()) // O_RDWR | mutable flags
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let flags = crate::process::mutable_file_status_bits(flags)?;
        let sock = self.resolve_sock().ok_or(SyscallError::EBADF)?;
        sock.set_file_status_flags(flags);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sock) = self.resolve_sock() {
            sock.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sock) = self.resolve_sock() {
            sock.increment_refcount();
        }
        Ok(prepared.finalize(UnixSocketFile::new_detached_with_sock(
            self.unix_id,
            self.cached_sock.clone(),
        )))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "UnixSocketFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::UnixSocket {
            cap_id: self.cap_id_val(),
            unix_id: self.unix_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.unix_id,
            nlink: 1,
            mode: S_IFSOCK | 0o666,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl UnixSocketFile {
    /// Consume this descriptor's logical reference once. IDs start at 1
    /// and never wrap, so Drop is inert after an iterative SCM_RIGHTS drain.
    pub(crate) fn release_for_close(&mut self) -> Option<u64> {
        let id = core::mem::take(&mut self.unix_id);
        if id == 0 {
            return None;
        }
        let sock = crate::unix_socket::get_unix_socket(id)?;
        (sock.decrement_refcount() == 0).then_some(id)
    }
}

impl Drop for UnixSocketFile {
    fn drop(&mut self) {
        if let Some(id) = self.release_for_close() {
            crate::unix_socket::close_unix_socket(id);
        }
    }
}

/// `AF_NETLINK` control-plane socket file descriptor wrapper for `fd_table`.
///
/// 32 bytes (`align 8`), stored inline inside `FileDescriptor`'s 40-byte SBO.
/// Shares `file_status_flags` via `Arc<AtomicU32>` so `fcntl(F_GETFL/F_SETFL)`
/// and `is_nonblocking()` never acquire `NETLINK_TABLE` or drop `Arc<NetlinkSocketState>`
/// while holding `Process` or `FilesTable` spinlocks.
pub(crate) struct NetlinkSocketFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub(super) netlink_id: u64,
    cached_sock: alloc::sync::Weak<crate::netlink::NetlinkSocketState>,
    status_flags: alloc::sync::Arc<core::sync::atomic::AtomicU32>,
}

const _: () = assert!(core::mem::size_of::<NetlinkSocketFile>() == 32);

impl Clone for NetlinkSocketFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            netlink_id: self.netlink_id,
            cached_sock: self.cached_sock.clone(),
            status_flags: alloc::sync::Arc::clone(&self.status_flags),
        }
    }
}

impl NetlinkSocketFile {
    pub(super) fn new_with_sock(
        cap_id: cap::CapId,
        sock: &alloc::sync::Arc<crate::netlink::NetlinkSocketState>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            netlink_id: sock.id,
            cached_sock: alloc::sync::Arc::downgrade(sock),
            status_flags: sock.file_status_flags_arc(),
        }
    }

    pub(super) fn new_detached_with_sock(
        netlink_id: u64,
        cached_sock: alloc::sync::Weak<crate::netlink::NetlinkSocketState>,
        status_flags: alloc::sync::Arc<core::sync::atomic::AtomicU32>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            netlink_id,
            cached_sock,
            status_flags,
        }
    }

    /// Lock-free `Weak::upgrade` suitable for callers holding `Process` spinlock
    /// (caller MUST drop the returned `Arc` strictly outside `Process` lock).
    #[inline]
    pub(super) fn cached_sock_upgrade(
        &self,
    ) -> Option<alloc::sync::Arc<crate::netlink::NetlinkSocketState>> {
        self.cached_sock
            .upgrade()
            .filter(|s| s.id == self.netlink_id)
    }

    #[inline]
    pub(super) fn resolve_sock(
        &self,
    ) -> Option<alloc::sync::Arc<crate::netlink::NetlinkSocketState>> {
        if let Some(sock) = self.cached_sock_upgrade() {
            return Some(sock);
        }
        crate::netlink::get_netlink_socket(self.netlink_id)
    }

    #[inline]
    pub(super) fn is_nonblocking_fast(&self) -> bool {
        (self
            .status_flags
            .load(core::sync::atomic::Ordering::Acquire)
            & crate::process::FILE_STATUS_NONBLOCK)
            != 0
    }

    #[inline]
    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for NetlinkSocketFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let flags = self
            .status_flags
            .load(core::sync::atomic::Ordering::Acquire);
        Ok(2 | flags)
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let flags = crate::process::mutable_file_status_bits(flags)?;
        self.status_flags
            .store(flags, core::sync::atomic::Ordering::Release);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sock) = self.resolve_sock() {
            if !sock.increment_refcount() {
                return Err(());
            }
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sock) = self.resolve_sock() {
            if !sock.increment_refcount() {
                return Err(());
            }
        }
        Ok(prepared.finalize(NetlinkSocketFile::new_detached_with_sock(
            self.netlink_id,
            self.cached_sock.clone(),
            alloc::sync::Arc::clone(&self.status_flags),
        )))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "NetlinkSocketFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::NetlinkSocket {
            cap_id: self.cap_id_val(),
            netlink_id: self.netlink_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.netlink_id,
            nlink: 1,
            mode: S_IFSOCK | 0o666,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for NetlinkSocketFile {
    fn drop(&mut self) {
        if let Some(sock) = crate::netlink::get_netlink_socket(self.netlink_id) {
            if sock.decrement_refcount() == 0 {
                crate::netlink::close_netlink_socket(self.netlink_id);
            }
        }
    }
}

/// File descriptor wrapper for `AF_PACKET` (`SOCK_RAW` / `SOCK_DGRAM`) and
/// `AF_INET` `SOCK_RAW` sockets (32 bytes, stored inline inside `FileDescriptor` SBO).
pub(crate) struct PacketSocketFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub(super) packet_id: u64,
    cached_sock: alloc::sync::Weak<crate::packet_sock::PacketSocketState>,
    status_flags: alloc::sync::Arc<core::sync::atomic::AtomicU32>,
}

const _: () = assert!(core::mem::size_of::<PacketSocketFile>() == 32);

impl Clone for PacketSocketFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            packet_id: self.packet_id,
            cached_sock: self.cached_sock.clone(),
            status_flags: alloc::sync::Arc::clone(&self.status_flags),
        }
    }
}

impl PacketSocketFile {
    pub(super) fn new_with_sock(
        cap_id: cap::CapId,
        sock: &alloc::sync::Arc<crate::packet_sock::PacketSocketState>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            packet_id: sock.id,
            cached_sock: alloc::sync::Arc::downgrade(sock),
            status_flags: sock.file_status_flags_arc(),
        }
    }

    pub(super) fn new_detached_with_sock(
        packet_id: u64,
        cached_sock: alloc::sync::Weak<crate::packet_sock::PacketSocketState>,
        status_flags: alloc::sync::Arc<core::sync::atomic::AtomicU32>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            packet_id,
            cached_sock,
            status_flags,
        }
    }

    #[inline]
    pub(super) fn cached_sock_upgrade(
        &self,
    ) -> Option<alloc::sync::Arc<crate::packet_sock::PacketSocketState>> {
        self.cached_sock
            .upgrade()
            .filter(|s| s.id == self.packet_id)
    }

    #[inline]
    pub(super) fn resolve_sock(
        &self,
    ) -> Option<alloc::sync::Arc<crate::packet_sock::PacketSocketState>> {
        if let Some(sock) = self.cached_sock_upgrade() {
            return Some(sock);
        }
        crate::packet_sock::get_packet_socket(self.packet_id)
    }

    #[inline]
    pub(super) fn is_nonblocking_fast(&self) -> bool {
        (self
            .status_flags
            .load(core::sync::atomic::Ordering::Acquire)
            & crate::process::FILE_STATUS_NONBLOCK)
            != 0
    }

    #[inline]
    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for PacketSocketFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let flags = self
            .status_flags
            .load(core::sync::atomic::Ordering::Acquire);
        Ok(2 | flags)
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let flags = crate::process::mutable_file_status_bits(flags)?;
        self.status_flags
            .store(flags, core::sync::atomic::Ordering::Release);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sock) = self.resolve_sock() {
            if !sock.increment_refcount() {
                return Err(());
            }
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sock) = self.resolve_sock() {
            if !sock.increment_refcount() {
                return Err(());
            }
        }
        Ok(prepared.finalize(PacketSocketFile::new_detached_with_sock(
            self.packet_id,
            self.cached_sock.clone(),
            alloc::sync::Arc::clone(&self.status_flags),
        )))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "PacketSocketFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::PacketSocket {
            cap_id: self.cap_id_val(),
            packet_id: self.packet_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.packet_id,
            nlink: 1,
            mode: S_IFSOCK | 0o666,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for PacketSocketFile {
    fn drop(&mut self) {
        if let Some(sock) = crate::packet_sock::get_packet_socket(self.packet_id) {
            if sock.decrement_refcount() == 0 {
                crate::packet_sock::remove_packet_socket(self.packet_id);
            }
        }
    }
}

/// `epoll(7)` file descriptor wrapper for `fd_table`.
///
/// 24 bytes (`align 8`), stored 100% inline inside `FileDescriptor`'s 40-byte SBO.
/// Carries a cached `Option<Arc<EpollInstance>>` so `epoll_wait`/`epoll_ctl`
/// skip global `EPOLL_TABLE.read()` and `Weak::upgrade` CAS loops after full
/// capability verification.
pub(crate) struct EpollFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub(super) epoll_id: u64,
    cached: Option<Arc<crate::epoll::EpollInstance>>,
}

const _: () = assert!(core::mem::size_of::<EpollFile>() == 24);

impl Clone for EpollFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            epoll_id: self.epoll_id,
            cached: self.cached.clone(),
        }
    }
}

impl EpollFile {
    pub(super) fn new(cap_id: cap::CapId, epoll_id: u64) -> Self {
        Self::new_with_cached(cap_id, epoll_id, None)
    }

    pub(super) fn new_with_cached(
        cap_id: cap::CapId,
        epoll_id: u64,
        cached: Option<Arc<crate::epoll::EpollInstance>>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            epoll_id,
            cached,
        }
    }

    pub(super) fn new_detached(
        epoll_id: u64,
        cached: Option<Arc<crate::epoll::EpollInstance>>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            epoll_id,
            cached,
        }
    }

    #[inline]
    pub(super) fn upgrade_cached(&self) -> Option<Arc<crate::epoll::EpollInstance>> {
        self.cached.clone()
    }

    #[inline]
    pub(super) fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for EpollFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(2) // O_RDWR
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let _ = crate::process::mutable_file_status_bits(flags)?;
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(ref ep) = self.cached {
            ep.increment_refcount();
        } else if let Some(ep) = crate::epoll::get_epoll_instance(self.epoll_id) {
            ep.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(ref ep) = self.cached {
            ep.increment_refcount();
        } else if let Some(ep) = crate::epoll::get_epoll_instance(self.epoll_id) {
            ep.increment_refcount();
        }
        Ok(prepared.finalize(EpollFile::new_detached(self.epoll_id, self.cached.clone())))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "EpollFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::Epoll {
            cap_id: self.cap_id_val(),
            epoll_id: self.epoll_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.epoll_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for EpollFile {
    fn drop(&mut self) {
        let close = if let Some(ep) = self.cached.take() {
            let last = ep.decrement_refcount() == 0;
            drop(ep);
            last
        } else if let Some(ep) = crate::epoll::get_epoll_instance(self.epoll_id) {
            let last = ep.decrement_refcount() == 0;
            drop(ep);
            last
        } else {
            false
        };
        if close {
            crate::epoll::close_epoll_instance(self.epoll_id);
        }
    }
}

/// `eventfd(2)` file descriptor wrapper for `fd_table` (24B inline SBO).
pub struct EventFdFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub eventfd_id: u64,
    cached: Option<alloc::sync::Arc<crate::event_fd::EventFdInstance>>,
}

const _: () = assert!(core::mem::size_of::<EventFdFile>() == 24);

impl Clone for EventFdFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            eventfd_id: self.eventfd_id,
            cached: self.cached.clone(),
        }
    }
}

impl EventFdFile {
    pub fn new(cap_id: cap::CapId, eventfd_id: u64) -> Self {
        Self::new_with_cached(cap_id, eventfd_id, None)
    }

    pub fn new_with_cached(
        cap_id: cap::CapId,
        eventfd_id: u64,
        cached: Option<alloc::sync::Arc<crate::event_fd::EventFdInstance>>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            eventfd_id,
            cached,
        }
    }

    #[inline]
    pub fn cached_ref(&self) -> Option<&crate::event_fd::EventFdInstance> {
        self.cached.as_deref()
    }

    #[inline]
    pub fn upgrade_cached(&self) -> Option<alloc::sync::Arc<crate::event_fd::EventFdInstance>> {
        self.cached.clone()
    }

    pub fn new_detached(eventfd_id: u64) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            eventfd_id,
            cached: None,
        }
    }

    #[inline]
    pub fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for EventFdFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let nb = crate::event_fd::get_eventfd(self.eventfd_id)
            .map(|e| e.is_nonblock())
            .unwrap_or(false);
        Ok(crate::event_fd::nonblock_to_o_flags(nb))
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let efd = crate::event_fd::get_eventfd(self.eventfd_id).ok_or(SyscallError::EBADF)?;
        efd.set_nonblock((flags & 0o4000) != 0);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(efd) = self.cached.as_deref() {
            efd.increment_refcount();
        } else if let Some(efd) = crate::event_fd::get_eventfd(self.eventfd_id) {
            efd.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(efd) = self.cached.as_deref() {
            efd.increment_refcount();
        } else if let Some(efd) = crate::event_fd::get_eventfd(self.eventfd_id) {
            efd.increment_refcount();
        }
        Ok(prepared.finalize(EventFdFile::new_detached(self.eventfd_id)))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "EventFdFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::EventFd {
            cap_id: self.cap_id_val(),
            eventfd_id: self.eventfd_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.eventfd_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for EventFdFile {
    fn drop(&mut self) {
        let close = if let Some(efd) = self.cached.take() {
            let last = efd.decrement_refcount() == 0;
            drop(efd);
            last
        } else if let Some(efd) = crate::event_fd::get_eventfd(self.eventfd_id) {
            let last = efd.decrement_refcount() == 0;
            drop(efd);
            last
        } else {
            false
        };
        if close {
            crate::event_fd::close_eventfd(self.eventfd_id);
        }
    }
}

/// `timerfd(2)` file descriptor wrapper for `fd_table` (16B inline SBO).
pub struct TimerFdFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub timerfd_id: u64,
    cached: alloc::sync::Weak<crate::event_fd::TimerFdInstance>,
}

const _: () = assert!(core::mem::size_of::<TimerFdFile>() == 24);

impl Clone for TimerFdFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            timerfd_id: self.timerfd_id,
            cached: self.cached.clone(),
        }
    }
}

impl TimerFdFile {
    pub fn new(cap_id: cap::CapId, timerfd_id: u64) -> Self {
        Self::new_with_cached(cap_id, timerfd_id, alloc::sync::Weak::new())
    }

    pub fn new_with_cached(
        cap_id: cap::CapId,
        timerfd_id: u64,
        cached: alloc::sync::Weak<crate::event_fd::TimerFdInstance>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            timerfd_id,
            cached,
        }
    }

    #[inline]
    pub fn upgrade_cached(&self) -> Option<alloc::sync::Arc<crate::event_fd::TimerFdInstance>> {
        self.cached.upgrade()
    }

    pub fn new_detached(timerfd_id: u64) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            timerfd_id,
            cached: alloc::sync::Weak::new(),
        }
    }

    #[inline]
    pub fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for TimerFdFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let nb = crate::event_fd::get_timerfd(self.timerfd_id)
            .map(|t| t.is_nonblock())
            .unwrap_or(false);
        Ok(crate::event_fd::nonblock_to_o_flags(nb))
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let tfd = crate::event_fd::get_timerfd(self.timerfd_id).ok_or(SyscallError::EBADF)?;
        tfd.set_nonblock((flags & 0o4000) != 0);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(tfd) = crate::event_fd::get_timerfd(self.timerfd_id) {
            tfd.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(tfd) = crate::event_fd::get_timerfd(self.timerfd_id) {
            tfd.increment_refcount();
        }
        Ok(prepared.finalize(TimerFdFile::new_detached(self.timerfd_id)))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "TimerFdFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::TimerFd {
            cap_id: self.cap_id_val(),
            timerfd_id: self.timerfd_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.timerfd_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for TimerFdFile {
    fn drop(&mut self) {
        let close = if let Some(tfd) = self.cached.upgrade() {
            let last = tfd.decrement_refcount() == 0;
            drop(tfd);
            last
        } else if let Some(tfd) = crate::event_fd::get_timerfd(self.timerfd_id) {
            let last = tfd.decrement_refcount() == 0;
            drop(tfd);
            last
        } else {
            false
        };
        if close {
            crate::event_fd::close_timerfd(self.timerfd_id);
        }
    }
}

/// `signalfd(2)` file descriptor wrapper for `fd_table` (24B inline SBO).
pub struct SignalFdFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub signalfd_id: u64,
    cached: Option<alloc::sync::Arc<crate::event_fd::SignalFdInstance>>,
}

const _: () = assert!(core::mem::size_of::<SignalFdFile>() == 24);

impl Clone for SignalFdFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            signalfd_id: self.signalfd_id,
            cached: self.cached.clone(),
        }
    }
}

impl SignalFdFile {
    pub fn new(cap_id: cap::CapId, signalfd_id: u64) -> Self {
        Self::new_with_cached(cap_id, signalfd_id, None)
    }

    pub fn new_with_cached(
        cap_id: cap::CapId,
        signalfd_id: u64,
        cached: Option<alloc::sync::Arc<crate::event_fd::SignalFdInstance>>,
    ) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            signalfd_id,
            cached,
        }
    }

    #[inline]
    pub fn cached_ref(&self) -> Option<&crate::event_fd::SignalFdInstance> {
        self.cached.as_deref()
    }

    #[inline]
    pub fn upgrade_cached(&self) -> Option<alloc::sync::Arc<crate::event_fd::SignalFdInstance>> {
        self.cached.clone()
    }

    pub fn new_detached(signalfd_id: u64) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            signalfd_id,
            cached: None,
        }
    }

    #[inline]
    pub fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for SignalFdFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let nb = crate::event_fd::get_signalfd(self.signalfd_id)
            .map(|s| s.is_nonblock())
            .unwrap_or(false);
        Ok(crate::event_fd::nonblock_to_o_flags(nb))
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let sfd = crate::event_fd::get_signalfd(self.signalfd_id).ok_or(SyscallError::EBADF)?;
        sfd.set_nonblock((flags & 0o4000) != 0);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sfd) = self.cached.as_deref() {
            sfd.increment_refcount();
        } else if let Some(sfd) = crate::event_fd::get_signalfd(self.signalfd_id) {
            sfd.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(sfd) = self.cached.as_deref() {
            sfd.increment_refcount();
        } else if let Some(sfd) = crate::event_fd::get_signalfd(self.signalfd_id) {
            sfd.increment_refcount();
        }
        Ok(prepared.finalize(SignalFdFile::new_detached(self.signalfd_id)))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "SignalFdFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::SignalFd {
            cap_id: self.cap_id_val(),
            signalfd_id: self.signalfd_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.signalfd_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for SignalFdFile {
    fn drop(&mut self) {
        let close = if let Some(sfd) = self.cached.take() {
            let last = sfd.decrement_refcount() == 0;
            drop(sfd);
            last
        } else if let Some(sfd) = crate::event_fd::get_signalfd(self.signalfd_id) {
            let last = sfd.decrement_refcount() == 0;
            drop(sfd);
            last
        } else {
            false
        };
        if close {
            crate::event_fd::close_signalfd(self.signalfd_id);
        }
    }
}

/// File descriptor wrapper for `pidfd_open(2)` instances.
pub struct PidFdFile {
    cap_id: core::sync::atomic::AtomicU64,
    pub pidfd_id: u64,
    pub target_tgid: crate::process::ProcessId,
}

impl Clone for PidFdFile {
    fn clone(&self) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(
                self.cap_id.load(core::sync::atomic::Ordering::Acquire),
            ),
            pidfd_id: self.pidfd_id,
            target_tgid: self.target_tgid,
        }
    }
}

impl PidFdFile {
    pub fn new(cap_id: cap::CapId, pidfd_id: u64, target_tgid: crate::process::ProcessId) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap_id.raw()),
            pidfd_id,
            target_tgid,
        }
    }

    pub fn new_detached(pidfd_id: u64, target_tgid: crate::process::ProcessId) -> Self {
        Self {
            cap_id: core::sync::atomic::AtomicU64::new(cap::CapId::INVALID.raw()),
            pidfd_id,
            target_tgid,
        }
    }

    #[inline]
    pub fn cap_id_val(&self) -> cap::CapId {
        cap::CapId(self.cap_id.load(core::sync::atomic::Ordering::Acquire))
    }
}

impl crate::process::FileOps for PidFdFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let nb = crate::event_fd::get_pidfd(self.pidfd_id)
            .map(|p| p.is_nonblock())
            .unwrap_or(false);
        Ok(crate::event_fd::nonblock_to_o_flags(nb))
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let pfd = crate::event_fd::get_pidfd(self.pidfd_id).ok_or(SyscallError::EBADF)?;
        pfd.set_nonblock((flags & 0o4000) != 0);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(pfd) = crate::event_fd::get_pidfd(self.pidfd_id) {
            pfd.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)?;
        if let Some(pfd) = crate::event_fd::get_pidfd(self.pidfd_id) {
            pfd.increment_refcount();
        }
        Ok(prepared.finalize(PidFdFile::new_detached(self.pidfd_id, self.target_tgid)))
    }

    fn cap_id(&self) -> Option<cap::CapId> {
        let raw = self.cap_id.load(core::sync::atomic::Ordering::Acquire);
        (raw != 0).then_some(cap::CapId(raw))
    }

    fn set_cap_id(&self, id: cap::CapId) {
        let _ = self.cap_id.compare_exchange(
            0,
            id.raw(),
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        );
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "PidFdFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::PidFd {
            cap_id: self.cap_id_val(),
            pidfd_id: self.pidfd_id,
            target_tgid: self.target_tgid,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.pidfd_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for PidFdFile {
    fn drop(&mut self) {
        if let Some(pfd) = crate::event_fd::get_pidfd(self.pidfd_id) {
            if pfd.decrement_refcount() == 0 {
                crate::event_fd::close_pidfd(self.pidfd_id);
            }
        }
    }
}

/// Linux `struct rseq` 32-byte fixed header prefix (`ORIG_RSEQ_SIZE = 32`,
/// 32-byte aligned, `<linux/rseq.h>`).
///
/// Field offsets match Linux x86-64 ABI (`cpu_id_start@0`, `cpu_id@4`,
/// `rseq_cs@8`, `flags@16`, `node_id@20`, `mm_cid@24`).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default)]
pub struct RseqAbi {
    pub cpu_id_start: u32,
    pub cpu_id: u32,
    pub rseq_cs: u64,
    pub flags: u32,
    pub node_id: u32,
    pub mm_cid: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<RseqAbi>() == 32);
const _: () = assert!(core::mem::align_of::<RseqAbi>() == 32);

/// Linux `struct rseq_cs` (32 bytes, 32-byte aligned, `<linux/rseq.h>`).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default)]
pub struct RseqCs {
    pub version: u32,
    pub flags: u32,
    pub start_ip: u64,
    pub post_commit_offset: u64,
    pub abort_ip: u64,
}

const _: () = assert!(core::mem::size_of::<RseqCs>() == 32);
const _: () = assert!(core::mem::align_of::<RseqCs>() == 32);

/// Linux `struct clone_args` for `clone3(2)` (88 bytes, align 8, `<linux/sched.h>`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CloneArgs {
    pub flags: u64,
    pub pidfd: u64,
    pub child_tid: u64,
    pub parent_tid: u64,
    pub exit_signal: u64,
    pub stack: u64,
    pub stack_size: u64,
    pub tls: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
}

const _: () = assert!(core::mem::size_of::<CloneArgs>() == 88);
const _: () = assert!(core::mem::align_of::<CloneArgs>() == 8);

// ============================================================================
// InotifyFile & FanotifyFile (FileOps + OwnedPollProbe + OwnedDirectRw)
// ============================================================================

/// File descriptor wrapper for an `inotify(7)` instance.
pub struct InotifyFile {
    pub inotify_id: u64,
}

impl Clone for InotifyFile {
    fn clone(&self) -> Self {
        Self {
            inotify_id: self.inotify_id,
        }
    }
}

impl InotifyFile {
    pub fn new_detached(inotify_id: u64) -> Self {
        Self { inotify_id }
    }
}

impl crate::process::FileOps for InotifyFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let inst = crate::fs_notify::get_inotify(self.inotify_id).ok_or(SyscallError::EBADF)?;
        Ok(inst.status_flags())
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let inst = crate::fs_notify::get_inotify(self.inotify_id).ok_or(SyscallError::EBADF)?;
        inst.set_nonblock((flags & 0o4000) != 0);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        if let Some(inst) = crate::fs_notify::get_inotify(self.inotify_id) {
            inst.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "InotifyFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        use crate::fs_notify::InotifyInstance;
        let Some(inst) = crate::fs_notify::get_inotify(self.inotify_id) else {
            return crate::poll::PollArm::AlwaysReady;
        };
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            (*(ptr as *const InotifyInstance)).poll_status()
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let p = ptr as *const InotifyInstance;
            alloc::sync::Arc::increment_strong_count(p);
            ptr
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(alloc::sync::Arc::from_raw(ptr as *const InotifyInstance));
        }
        let raw = alloc::sync::Arc::into_raw(inst) as *const ();
        let probe = unsafe {
            crate::poll::OwnedPollProbe::from_raw_owned(
                raw,
                poll_read,
                poll_write,
                clone_owner,
                drop_owner,
            )
        };
        crate::poll::PollArm::Dyn {
            probe,
            write_end: false,
            wait_key: Some(crate::wait_key::WaitKey::Inotify(self.inotify_id)),
        }
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        use crate::fs_notify::InotifyInstance;
        let inst = crate::fs_notify::get_inotify(self.inotify_id)?;
        unsafe fn read_commit(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [u8],
            commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            (*(ptr as *const InotifyInstance)).read_with_commit(buf.len(), commit)
        }
        unsafe fn write_fn(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Result<usize, SyscallError> {
            Err(SyscallError::EINVAL)
        }
        unsafe fn try_read_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &mut [core::mem::MaybeUninit<u8>],
            _commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Option<Result<usize, SyscallError>> {
            None
        }
        unsafe fn try_write_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Option<Result<usize, SyscallError>> {
            Some(Err(SyscallError::EINVAL))
        }
        unsafe fn drop_owner(ptr: *const (), _is_write: bool) {
            drop(alloc::sync::Arc::from_raw(ptr as *const InotifyInstance));
        }
        let raw = alloc::sync::Arc::into_raw(inst) as *const ();
        Some(unsafe {
            crate::poll::OwnedDirectRw::from_raw_owned(
                raw,
                false,
                read_commit,
                write_fn,
                try_read_nb,
                try_write_nb,
                drop_owner,
            )
        })
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.inotify_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for InotifyFile {
    fn drop(&mut self) {
        if let Some(inst) = crate::fs_notify::get_inotify(self.inotify_id) {
            if inst.decrement_refcount() == 0 {
                crate::fs_notify::close_inotify(self.inotify_id);
            }
        }
    }
}

/// File descriptor wrapper for a `fanotify(7)` group.
pub struct FanotifyFile {
    pub fanotify_id: u64,
}

impl Clone for FanotifyFile {
    fn clone(&self) -> Self {
        Self {
            fanotify_id: self.fanotify_id,
        }
    }
}

impl FanotifyFile {
    pub fn new_detached(fanotify_id: u64) -> Self {
        Self { fanotify_id }
    }
}

impl crate::process::FileOps for FanotifyFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        let inst = crate::fs_notify::get_fanotify(self.fanotify_id).ok_or(SyscallError::EBADF)?;
        Ok(inst.status_flags())
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        let inst = crate::fs_notify::get_fanotify(self.fanotify_id).ok_or(SyscallError::EBADF)?;
        inst.set_nonblock((flags & 0o4000) != 0);
        Ok(())
    }

    fn clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn try_clone_box(&self) -> Result<crate::process::FileDescriptor, ()> {
        let prepared = crate::process::FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        if let Some(inst) = crate::fs_notify::get_fanotify(self.fanotify_id) {
            inst.increment_refcount();
        }
        Ok(prepared.finalize(self.clone()))
    }

    fn try_clone_detached_for_transfer(&self) -> Result<crate::process::FileDescriptor, ()> {
        self.try_clone_box()
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "FanotifyFile"
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        use crate::fs_notify::FanotifyInstance;
        let Some(inst) = crate::fs_notify::get_fanotify(self.fanotify_id) else {
            return crate::poll::PollArm::AlwaysReady;
        };
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            (*(ptr as *const FanotifyInstance)).poll_status()
        }
        unsafe fn poll_write(_ptr: *const ()) -> crate::poll::PollStatus {
            crate::poll::PollStatus::default()
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let p = ptr as *const FanotifyInstance;
            alloc::sync::Arc::increment_strong_count(p);
            ptr
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(alloc::sync::Arc::from_raw(ptr as *const FanotifyInstance));
        }
        let raw = alloc::sync::Arc::into_raw(inst) as *const ();
        let probe = unsafe {
            crate::poll::OwnedPollProbe::from_raw_owned(
                raw,
                poll_read,
                poll_write,
                clone_owner,
                drop_owner,
            )
        };
        crate::poll::PollArm::Dyn {
            probe,
            write_end: false,
            wait_key: Some(crate::wait_key::WaitKey::Fanotify(self.fanotify_id)),
        }
    }

    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        use crate::fs_notify::FanotifyInstance;
        let inst = crate::fs_notify::get_fanotify(self.fanotify_id)?;
        unsafe fn read_commit(
            ptr: *const (),
            _is_write: bool,
            buf: &mut [u8],
            commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Result<usize, SyscallError> {
            (*(ptr as *const FanotifyInstance)).read_with_commit(buf.len(), commit)
        }
        unsafe fn write_fn(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Result<usize, SyscallError> {
            Err(SyscallError::EINVAL)
        }
        unsafe fn try_read_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &mut [core::mem::MaybeUninit<u8>],
            _commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
        ) -> Option<Result<usize, SyscallError>> {
            None
        }
        unsafe fn try_write_nb(
            _ptr: *const (),
            _is_write: bool,
            _buf: &[u8],
        ) -> Option<Result<usize, SyscallError>> {
            Some(Err(SyscallError::EINVAL))
        }
        unsafe fn drop_owner(ptr: *const (), _is_write: bool) {
            drop(alloc::sync::Arc::from_raw(ptr as *const FanotifyInstance));
        }
        let raw = alloc::sync::Arc::into_raw(inst) as *const ();
        Some(unsafe {
            crate::poll::OwnedDirectRw::from_raw_owned(
                raw,
                false,
                read_commit,
                write_fn,
                try_read_nb,
                try_write_nb,
                drop_owner,
            )
        })
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.fanotify_id,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for FanotifyFile {
    fn drop(&mut self) {
        if let Some(inst) = crate::fs_notify::get_fanotify(self.fanotify_id) {
            if inst.decrement_refcount() == 0 {
                crate::fs_notify::close_fanotify(self.fanotify_id);
            }
        }
    }
}

// ============================================================================
// MqFile (POSIX Message Queue FD with FileOps + OwnedPollProbe)
// ============================================================================

static NEXT_MQ_OPEN_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

/// Shared per-open-file-description identity for a POSIX message queue
/// (`mq_open(2)`). Cloned across `dup`, `fork`, and `FileOps::clone_box` so
/// epoll watches detach unconditionally when the last reference to this open
/// description closes, regardless of whether the queue has been `mq_unlink`ed.
pub struct MqOpenDesc {
    mq_id: core::sync::atomic::AtomicU64,
    pub open_id: u64,
}

impl MqOpenDesc {
    pub fn try_prepare() -> Result<alloc::sync::Arc<Self>, SyscallError> {
        // lint-fetch-add: allow (64-bit monotone POSIX MQ open-description ID)
        let open_id = NEXT_MQ_OPEN_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        alloc::sync::Arc::try_new(Self {
            mq_id: core::sync::atomic::AtomicU64::new(0),
            open_id,
        })
        .map_err(|_| SyscallError::ENOMEM)
    }

    #[inline]
    pub fn arm(&self, mq_id: u64) {
        self.mq_id
            .store(mq_id, core::sync::atomic::Ordering::Release);
    }
}

impl Drop for MqOpenDesc {
    fn drop(&mut self) {
        let mq_id = self.mq_id.load(core::sync::atomic::Ordering::Acquire);
        if mq_id != 0 {
            crate::epoll::detach_watches_for_posix_mq(mq_id, self.open_id);
        }
    }
}

/// Open file description for a POSIX message queue (`mq_open(2)`).
pub struct MqFile {
    pub mq_id: u64,
    pub mq: Option<alloc::sync::Arc<crate::ipc_sysv::PosixMq>>,
    open_desc: alloc::sync::Arc<MqOpenDesc>,
    pub readable: bool,
    pub writable: bool,
    nonblock: core::sync::atomic::AtomicBool,
}

impl MqFile {
    pub fn from_arc_with_desc(
        mq_id: u64,
        mq: alloc::sync::Arc<crate::ipc_sysv::PosixMq>,
        open_desc: alloc::sync::Arc<MqOpenDesc>,
        readable: bool,
        writable: bool,
        nonblock: bool,
    ) -> Self {
        open_desc.arm(mq_id);
        Self {
            mq_id,
            mq: Some(mq),
            open_desc,
            readable,
            writable,
            nonblock: core::sync::atomic::AtomicBool::new(nonblock),
        }
    }

    #[inline]
    pub fn open_id(&self) -> u64 {
        self.open_desc.open_id
    }

    #[inline]
    pub fn is_nonblock(&self) -> bool {
        self.nonblock.load(core::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub fn set_nonblock(&self, nb: bool) {
        self.nonblock
            .store(nb, core::sync::atomic::Ordering::Release);
    }
}

struct MqPollOwner {
    mq: alloc::sync::Arc<crate::ipc_sysv::PosixMq>,
    readable: bool,
    writable: bool,
}

impl crate::process::FileOps for MqFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        crate::ipc_sysv::mq_retain_handle(self.mq_id);
        Ok(prepared.finalize(Self {
            mq_id: self.mq_id,
            mq: self.mq.clone(),
            open_desc: alloc::sync::Arc::clone(&self.open_desc),
            readable: self.readable,
            writable: self.writable,
            nonblock: core::sync::atomic::AtomicBool::new(self.is_nonblock()),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "posix_mq"
    }

    fn status_flags(&self) -> Result<u32, SyscallError> {
        let mut f = if self.readable && self.writable {
            crate::ipc_sysv::O_RDWR_MQ
        } else if self.writable {
            crate::ipc_sysv::O_WRONLY_MQ
        } else {
            crate::ipc_sysv::O_RDONLY_MQ
        };
        if self.is_nonblock() {
            f |= crate::ipc_sysv::O_NONBLOCK_MQ;
        }
        Ok(f)
    }

    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        self.set_nonblock((flags & crate::ipc_sysv::O_NONBLOCK_MQ) != 0);
        Ok(())
    }

    fn poll_arm(&self) -> crate::poll::PollArm {
        let Some(mq) = self
            .mq
            .clone()
            .or_else(|| crate::ipc_sysv::get_mq(self.mq_id))
        else {
            return crate::poll::PollArm::AlwaysReady;
        };
        let Ok(owner) = alloc::sync::Arc::try_new(MqPollOwner {
            mq,
            readable: self.readable,
            writable: self.writable,
        }) else {
            return crate::poll::PollArm::AlwaysReady;
        };
        unsafe fn poll_read(ptr: *const ()) -> crate::poll::PollStatus {
            let o = &*(ptr as *const MqPollOwner);
            o.mq.poll_status(o.readable, o.writable)
        }
        unsafe fn poll_write(ptr: *const ()) -> crate::poll::PollStatus {
            let o = &*(ptr as *const MqPollOwner);
            o.mq.poll_status(o.readable, o.writable)
        }
        unsafe fn clone_owner(ptr: *const ()) -> *const () {
            let p = ptr as *const MqPollOwner;
            alloc::sync::Arc::increment_strong_count(p);
            ptr
        }
        unsafe fn drop_owner(ptr: *const ()) {
            drop(alloc::sync::Arc::from_raw(ptr as *const MqPollOwner));
        }
        let raw = alloc::sync::Arc::into_raw(owner) as *const ();
        let probe = unsafe {
            crate::poll::OwnedPollProbe::from_raw_owned(
                raw,
                poll_read,
                poll_write,
                clone_owner,
                drop_owner,
            )
        };
        crate::poll::PollArm::PosixMq {
            probe,
            mq_id: self.mq_id,
            open_id: self.open_desc.open_id,
        }
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: self.mq_id,
            nlink: 1,
            mode: 0o100600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

impl Drop for MqFile {
    fn drop(&mut self) {
        crate::ipc_sysv::mq_release_handle_arc(self.mq_id, self.mq.take());
    }
}

// ============================================================================
// New Mount API File Descriptors (`FsContextFile`, `MountTreeFile`)
// ============================================================================

/// Mutable configuration state behind an `fsopen(430)` / `fspick(433)` FD.
pub struct FsContextState {
    pub fs_type: mm::AdmittedString,
    pub source: Option<mm::AdmittedString>,
    pub options: mm::AdmittedString,
    pub picked_target: Option<mm::AdmittedString>,
    pub ms_flags: u64,
    pub created: bool,
    pub reconfigured: bool,
}

/// File descriptor returned by `fsopen(2)` and `fspick(2)`.
pub struct FsContextFile {
    pub state: alloc::sync::Arc<spin::Mutex<FsContextState>>,
}

impl FsContextFile {
    pub fn try_new(fs_type: &str, picked_target: Option<&str>) -> Result<Self, SyscallError> {
        let fs_s = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, fs_type)
            .map_err(|_| SyscallError::ENOMEM)?;
        let target_s = match picked_target {
            Some(t) => Some(
                mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, t)
                    .map_err(|_| SyscallError::ENOMEM)?,
            ),
            None => None,
        };
        let state = alloc::sync::Arc::try_new(spin::Mutex::new(FsContextState {
            fs_type: fs_s,
            source: None,
            options: mm::AdmittedString::new(mm::HeapClass::CoreProcess),
            picked_target: target_s,
            ms_flags: 0,
            created: false,
            reconfigured: false,
        }))
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self { state })
    }
}

impl crate::process::FileOps for FsContextFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: alloc::sync::Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "fs_context"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: alloc::sync::Arc::as_ptr(&self.state) as u64,
            nlink: 1,
            mode: 0o0600,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}

/// Mutable state behind a detached mount descriptor returned by `fsmount(432)`,
/// `open_tree(428)` (`OPEN_TREE_CLONE`), or `open_tree_attr(467)`.
pub struct MountTreeState {
    pub fs_type: mm::AdmittedString,
    pub source: mm::AdmittedString,
    pub options: mm::AdmittedString,
    pub ms_flags: u64,
    pub is_bind: bool,
    pub attached: bool,
    /// True while a `move_mount(429)` call is actively attaching this descriptor,
    /// preventing concurrent double-attach, lost `mount_setattr` races, or
    /// split-brain `fsmount` instantiation from `openat`.
    pub attaching: bool,
    /// Pinned VFS mount tree snapshot captured at `open_tree(OPEN_TREE_CLONE)` time.
    pub pinned_tree: Option<alloc::sync::Arc<dyn core::any::Any + Send + Sync>>,
    /// Optional `(ms_clr, ms_set)` mount-attribute override from `open_tree_attr(467)`.
    pub attr_override: Option<(u64, u64)>,
    /// Creator's owning PID namespace captured at `fsmount(432)` time so
    /// deferred `proc` instantiation binds to the creator's PID namespace rather
    /// than whoever later opens or inherits the mount FD.
    pub creator_pid_ns: Option<crate::pid_namespace::PidNamespaceArc>,
    /// Optional propagation override applied on a detached mount via `mount_setattr(442)`.
    pub propagation: Option<u32>,
    /// Optional mount ID mapping attached via `mount_setattr(MOUNT_ATTR_IDMAP)`
    /// or `open_tree_attr(MOUNT_ATTR_IDMAP)`.
    pub idmap: Option<alloc::sync::Arc<crate::user_namespace::MountIdmap>>,
}

/// Detached mount FD consumed by `move_mount(429)`.
pub struct MountTreeFile {
    pub state: alloc::sync::Arc<spin::Mutex<MountTreeState>>,
}

impl MountTreeFile {
    pub fn try_new(
        fs_type: &str,
        source: &str,
        options: &str,
        ms_flags: u64,
        is_bind: bool,
    ) -> Result<Self, SyscallError> {
        Self::try_new_with_pinned_and_pid_ns(
            fs_type, source, options, ms_flags, is_bind, None, None,
        )
    }

    pub fn try_new_with_pid_ns(
        fs_type: &str,
        source: &str,
        options: &str,
        ms_flags: u64,
        is_bind: bool,
        creator_pid_ns: Option<crate::pid_namespace::PidNamespaceArc>,
    ) -> Result<Self, SyscallError> {
        Self::try_new_with_pinned_and_pid_ns(
            fs_type,
            source,
            options,
            ms_flags,
            is_bind,
            None,
            creator_pid_ns,
        )
    }

    pub fn try_new_with_pinned(
        fs_type: &str,
        source: &str,
        options: &str,
        ms_flags: u64,
        is_bind: bool,
        pinned_tree: Option<alloc::sync::Arc<dyn core::any::Any + Send + Sync>>,
    ) -> Result<Self, SyscallError> {
        Self::try_new_with_pinned_and_pid_ns(
            fs_type,
            source,
            options,
            ms_flags,
            is_bind,
            pinned_tree,
            None,
        )
    }

    fn try_new_with_pinned_and_pid_ns(
        fs_type: &str,
        source: &str,
        options: &str,
        ms_flags: u64,
        is_bind: bool,
        pinned_tree: Option<alloc::sync::Arc<dyn core::any::Any + Send + Sync>>,
        creator_pid_ns: Option<crate::pid_namespace::PidNamespaceArc>,
    ) -> Result<Self, SyscallError> {
        let fs_s = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, fs_type)
            .map_err(|_| SyscallError::ENOMEM)?;
        let src_s = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, source)
            .map_err(|_| SyscallError::ENOMEM)?;
        let opt_s = mm::AdmittedString::try_from_str(mm::HeapClass::CoreProcess, options)
            .map_err(|_| SyscallError::ENOMEM)?;
        let state = alloc::sync::Arc::try_new(spin::Mutex::new(MountTreeState {
            fs_type: fs_s,
            source: src_s,
            options: opt_s,
            ms_flags,
            is_bind,
            attached: false,
            attaching: false,
            pinned_tree,
            attr_override: None,
            creator_pid_ns,
            propagation: None,
            idmap: None,
        }))
        .map_err(|_| SyscallError::ENOMEM)?;
        Ok(Self { state })
    }
}

impl crate::process::FileOps for MountTreeFile {
    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        let prepared = FileDescriptor::try_prepare(mm::HeapClass::CoreProcess)?;
        Ok(prepared.finalize(Self {
            state: alloc::sync::Arc::clone(&self.state),
        }))
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "mount_tree"
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: alloc::sync::Arc::as_ptr(&self.state) as u64,
            nlink: 1,
            mode: 0o040755,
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

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }
}
