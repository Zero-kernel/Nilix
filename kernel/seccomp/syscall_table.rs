//! N2.0b: Single Authoritative Syscall Table.
//!
//! Every Linux x86_64 and Zero-OS native syscall known to the kernel is declared
//! **once** in this module. All four historical sources of drift are generated
//! directly from this single table:
//!
//! 1. **Kernel dispatch** (`DispatchedSyscall` enum + `from_nr()`): exhaustive
//!    `match` in `kernel_core::syscall::syscall_dispatcher` makes any table /
//!    dispatcher mismatch a compile error, and `drops_entry_proc()` drives
//!    cached `ProcessArc` release before fatal/non-unwinding handlers.
//! 2. **Seccomp strict filter** (`STRICT_ALLOWED` / `build_strict_program()`):
//!    compiled at `const` time from entries with `strict_allowed == true`.
//! 3. **Seccomp pledge BPF whitelist** (`seccomp::pledge_syscall_list()` and
//!    `pledge_to_filter()`): filtered directly from `SYSCALL_TABLE`.
//! 4. **Seccomp pledge semantic evaluator** (`promise_allows_syscall()`):
//!    looks up `SYSCALL_TABLE` via `lookup()` so BPF and semantic pledge gates
//!    are structurally identical on syscall membership.

use crate::types::PledgePromises;

/// How a syscall entry is wired in `kernel_core::syscall::syscall_dispatcher`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchStatus {
    /// Functional dispatcher arm (not a fixed ENOSYS stub).
    Dispatched,
    /// Intentionally has no dispatcher arm (falls through to ENOSYS).
    /// Excluded from `DispatchedSyscall` so a stray arm cannot even compile.
    IntentionalNoArm,
    /// Intentionally wired to a fixed ENOSYS stub arm.
    IntentionalEnosysStub,
}

/// Seccomp/pledge filtering policy for a syscall in the single table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PledgePolicy {
    /// Always allowed under every pledge promise set (`exit`, `exit_group`).
    Always,
    /// Allowed unconditionally when ANY bit in the mask is held.
    Promises(PledgePromises),
    /// Allowed when ANY bit in the mask is held AND argument-sensitive semantic
    /// gating passes (`open`/`openat` flags, `mmap`/`mprotect` `PROT_EXEC`,
    /// `clone` flags).
    Guarded(PledgePromises),
    /// Default-denied for pledged processes (callable when unpledged).
    Unpledged,
    /// R172-P6-F3: Private/native/sibling arm explicitly fenced out of pledge.
    /// Structurally disjoint from every pledge-allow variant.
    PrivateNeverPledged,
}

impl PledgePolicy {
    /// True if this syscall can be granted by at least one pledge promise set.
    #[inline]
    pub const fn is_pledged(self) -> bool {
        matches!(self, Self::Always | Self::Promises(_) | Self::Guarded(_))
    }

    /// True if this syscall is permitted (at the syscall-number level) by `promises`.
    #[inline]
    pub const fn allows_nr(self, promises: PledgePromises) -> bool {
        match self {
            Self::Always => true,
            Self::Promises(bits) | Self::Guarded(bits) => promises.intersects(bits),
            Self::Unpledged | Self::PrivateNeverPledged => false,
        }
    }
}

/// Complete single-source metadata for one syscall.
#[derive(Debug, Clone, Copy)]
pub struct SyscallSpec {
    /// Linux x86_64 or Zero-OS native syscall number.
    pub nr: u64,
    /// Canonical lowercase syscall name.
    pub name: &'static str,
    /// Exact `DispatchedSyscall` variant name (empty for `IntentionalNoArm`).
    pub variant_name: &'static str,
    /// Allowed in `SECCOMP_MODE_STRICT`.
    pub strict_allowed: bool,
    /// Must drop cached `entry_proc` before calling handler (fatal/sigreturn/exec).
    pub drops_entry_proc: bool,
    /// Dispatch wiring status.
    pub dispatch: DispatchStatus,
    /// Seccomp/pledge membership policy.
    pub pledge: PledgePolicy,
    /// Rationale for `IntentionalNoArm` / `IntentionalEnosysStub` exemptions.
    pub exemption_reason: &'static str,
}

impl SyscallSpec {
    /// True if this entry is a pledge-promised syscall that is intentionally
    /// undispatched (either `NoArm` or `EnosysStub`).
    #[inline]
    pub const fn is_pledge_exemption(&self) -> bool {
        self.pledge.is_pledged() && !matches!(self.dispatch, DispatchStatus::Dispatched)
    }

    /// True if this entry is a pledge-promised syscall with a live functional arm.
    #[inline]
    pub const fn is_dispatched_promised(&self) -> bool {
        self.pledge.is_pledged() && matches!(self.dispatch, DispatchStatus::Dispatched)
    }

    /// True if this entry is fenced out of pledge by R172-P6-F3.
    #[inline]
    pub const fn is_private_never_pledged(&self) -> bool {
        matches!(self.pledge, PledgePolicy::PrivateNeverPledged)
    }
}

// Promise shorthand constants for readable single-table rows.
const P_STDIO: PledgePromises = PledgePromises::STDIO;
const P_RPATH: PledgePromises = PledgePromises::RPATH;
const P_WPATH: PledgePromises = PledgePromises::WPATH;
const P_CPATH: PledgePromises = PledgePromises::CPATH;
const P_TMPPATH: PledgePromises = PledgePromises::TMPPATH;
const P_PATH_ANY: PledgePromises = PledgePromises::from_bits_truncate(
    P_RPATH.bits() | P_WPATH.bits() | P_CPATH.bits() | P_TMPPATH.bits(),
);
const P_VM: PledgePromises = PledgePromises::VM;
const P_PROC: PledgePromises = PledgePromises::PROC;
const P_EXEC: PledgePromises = PledgePromises::EXEC;
const P_THREAD: PledgePromises = PledgePromises::THREAD;
const P_PROC_OR_THREAD: PledgePromises =
    PledgePromises::from_bits_truncate(P_PROC.bits() | P_THREAD.bits());
const P_TIME: PledgePromises = PledgePromises::TIME;
const P_SENDSIG: PledgePromises = PledgePromises::SENDSIG;
const P_PROC_OR_SENDSIG: PledgePromises =
    PledgePromises::from_bits_truncate(P_PROC.bits() | P_SENDSIG.bits());
const P_FATTR: PledgePromises = PledgePromises::FATTR;
const P_RLIMIT: PledgePromises = PledgePromises::RLIMIT;

macro_rules! define_syscall_table {
    (
        dispatched: [
            $(
                ($d_nr:literal, $d_const:ident, $d_variant:ident, $d_name:literal,
                 strict: $d_strict:expr, drop_proc: $d_drop:expr,
                 status: $d_status:ident, pledge: $d_pledge:expr, reason: $d_reason:literal),
            )*
        ],
        no_arm: [
            $(
                ($n_nr:literal, $n_const:ident, $n_name:literal,
                 pledge: $n_pledge:expr, reason: $n_reason:literal),
            )*
        ],
    ) => {
        // 1. Canonical syscall number constants (single source of truth).
        $( pub const $d_const: u64 = $d_nr; )*
        $( pub const $n_const: u64 = $n_nr; )*

        // 2. Exhaustive enum of all syscalls that have a dispatcher arm.
        //    `no_arm` entries (e.g. `vfork(58)`) are deliberately excluded so
        //    an accidental dispatcher arm fails to compile.
        #[repr(u64)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum DispatchedSyscall {
            $( $d_variant = $d_nr, )*
        }

        impl DispatchedSyscall {
            /// Map a raw syscall number to its dispatched variant, or `None` if
            /// undispatched (ENOSYS).
            #[inline]
            pub const fn from_nr(nr: u64) -> Option<Self> {
                match nr {
                    $( $d_nr => Some(Self::$d_variant), )*
                    _ => None,
                }
            }

            /// Return the raw Linux/Zero-OS syscall number.
            #[inline]
            pub const fn as_u64(self) -> u64 {
                self as u64
            }

            /// Look up the variant from its exact Rust identifier name (for
            /// hosted parity tests).
            pub fn from_variant_name(name: &str) -> Option<Self> {
                match name {
                    $( stringify!($d_variant) => Some(Self::$d_variant), )*
                    _ => None,
                }
            }
        }

        /// Unsorted raw entry list used to construct the sorted canonical table
        /// at compile time.
        const RAW_TABLE: &[SyscallSpec] = &[
            $(
                SyscallSpec {
                    nr: $d_nr,
                    name: $d_name,
                    variant_name: stringify!($d_variant),
                    strict_allowed: $d_strict,
                    drops_entry_proc: $d_drop,
                    dispatch: DispatchStatus::$d_status,
                    pledge: $d_pledge,
                    exemption_reason: $d_reason,
                },
            )*
            $(
                SyscallSpec {
                    nr: $n_nr,
                    name: $n_name,
                    variant_name: "",
                    strict_allowed: false,
                    drops_entry_proc: false,
                    dispatch: DispatchStatus::IntentionalNoArm,
                    pledge: $n_pledge,
                    exemption_reason: $n_reason,
                },
            )*
        ];

        /// Total number of syscalls declared in the single table.
        pub const SYSCALL_TABLE_LEN: usize = RAW_TABLE.len();

        const fn build_sorted_table() -> [SyscallSpec; SYSCALL_TABLE_LEN] {
            let mut arr = [RAW_TABLE[0]; SYSCALL_TABLE_LEN];
            let mut i = 0;
            while i < SYSCALL_TABLE_LEN {
                arr[i] = RAW_TABLE[i];
                i += 1;
            }
            // Insertion sort by `nr` at compile time (table is ~138 entries).
            let mut j = 1;
            while j < SYSCALL_TABLE_LEN {
                let key = arr[j];
                let mut k = j;
                while k > 0 && arr[k - 1].nr > key.nr {
                    arr[k] = arr[k - 1];
                    k -= 1;
                }
                arr[k] = key;
                j += 1;
            }
            arr
        }

        /// Canonical syscall table, strictly sorted by ascending syscall number.
        pub const SYSCALL_TABLE: &[SyscallSpec] = &build_sorted_table();
    };
}

define_syscall_table! {
    dispatched: [
        // File I/O & core POSIX
        (0,   SYS_READ,               Read,              "read",               strict: true,  drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (1,   SYS_WRITE,              Write,             "write",              strict: true,  drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (2,   SYS_OPEN,               Open,              "open",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Guarded(P_PATH_ANY),       reason: ""),
        (3,   SYS_CLOSE,              Close,             "close",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (4,   SYS_STAT,               Stat,              "stat",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RPATH),         reason: ""),
        (5,   SYS_FSTAT,              Fstat,             "fstat",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (6,   SYS_LSTAT,              Lstat,             "lstat",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RPATH),         reason: ""),
        (7,   SYS_POLL,               Poll,              "poll",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (8,   SYS_LSEEK,              Lseek,             "lseek",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        // Memory management
        (9,   SYS_MMAP,               Mmap,              "mmap",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Guarded(P_VM),             reason: ""),
        (10,  SYS_MPROTECT,           Mprotect,          "mprotect",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Guarded(P_VM),             reason: ""),
        (11,  SYS_MUNMAP,             Munmap,            "munmap",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_VM),            reason: ""),
        (12,  SYS_BRK,                Brk,               "brk",                strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_VM),            reason: ""),
        // Signals
        (13,  SYS_RT_SIGACTION,       RtSigaction,       "rt_sigaction",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (14,  SYS_RT_SIGPROCMASK,     RtSigprocmask,     "rt_sigprocmask",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (15,  SYS_RT_SIGRETURN,       RtSigreturn,       "rt_sigreturn",       strict: true,  drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Extended I/O & multiplexing
        (16,  SYS_IOCTL,              Ioctl,             "ioctl",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (17,  SYS_PREAD64,            Pread64,           "pread64",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (18,  SYS_PWRITE64,           Pwrite64,          "pwrite64",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (19,  SYS_READV,              Readv,             "readv",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (20,  SYS_WRITEV,             Writev,            "writev",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (21,  SYS_ACCESS,             Access,            "access",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (22,  SYS_PIPE,               Pipe,              "pipe",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (23,  SYS_SELECT,             Select,            "select",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (24,  SYS_SCHED_YIELD,        SchedYield,        "sched_yield",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (25,  SYS_MREMAP,             Mremap,            "mremap",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_VM),            reason: ""),
        (26,  SYS_MSYNC,              Msync,             "msync",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (27,  SYS_MINCORE,            Mincore,           "mincore",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (28,  SYS_MADVISE,            Madvise,           "madvise",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_VM),            reason: ""),
        // Wave 7: SysV Shared Memory (29-31)
        (29,  SYS_SHMGET,             Shmget,            "shmget",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (30,  SYS_SHMAT,              Shmat,             "shmat",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (31,  SYS_SHMCTL,             Shmctl,            "shmctl",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (32,  SYS_DUP,                Dup,               "dup",                strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (33,  SYS_DUP2,               Dup2,              "dup2",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (34,  SYS_PAUSE,              Pause,             "pause",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (35,  SYS_NANOSLEEP,          Nanosleep,         "nanosleep",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Interval timers & alarm (N2.6b)
        (36,  SYS_GETITIMER,          Getitimer,         "getitimer",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (37,  SYS_ALARM,              Alarm,             "alarm",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (38,  SYS_SETITIMER,          Setitimer,         "setitimer",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (39,  SYS_GETPID,             Getpid,            "getpid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (40,  SYS_SENDFILE,           Sendfile,          "sendfile",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Sockets (Linux x86_64 ABI)
        (41,  SYS_SOCKET,             Socket,            "socket",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (42,  SYS_CONNECT,            Connect,           "connect",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (43,  SYS_ACCEPT,             Accept,            "accept",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (44,  SYS_SENDTO,             Sendto,            "sendto",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (45,  SYS_RECVFROM,           Recvfrom,          "recvfrom",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (46,  SYS_SENDMSG,            Sendmsg,           "sendmsg",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (47,  SYS_RECVMSG,            Recvmsg,           "recvmsg",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (48,  SYS_SHUTDOWN,           Shutdown,          "shutdown",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (49,  SYS_BIND,               Bind,              "bind",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (50,  SYS_LISTEN,             Listen,            "listen",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (51,  SYS_GETSOCKNAME,        Getsockname,       "getsockname",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (52,  SYS_GETPEERNAME,        Getpeername,       "getpeername",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (53,  SYS_SOCKETPAIR,         Socketpair,        "socketpair",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (54,  SYS_SETSOCKOPT,         Setsockopt,        "setsockopt",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (55,  SYS_GETSOCKOPT,         Getsockopt,        "getsockopt",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Process lifecycle
        (56,  SYS_CLONE,              Clone,             "clone",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Guarded(P_PROC_OR_THREAD), reason: ""),
        (57,  SYS_FORK,               Fork,              "fork",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_PROC),          reason: ""),
        (58,  SYS_VFORK,              Vfork,             "vfork",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_PROC),          reason: ""),
        (59,  SYS_EXECVE,             Execve,            "execve",             strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Promises(P_EXEC),          reason: ""),
        (60,  SYS_EXIT,               Exit,              "exit",               strict: true,  drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Always,                    reason: ""),
        (61,  SYS_WAIT4,              Wait4,             "wait4",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_PROC),          reason: ""),
        (62,  SYS_KILL,               Kill,              "kill",               strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Promises(P_PROC_OR_SENDSIG), reason: ""),
        (63,  SYS_UNAME,              Uname,             "uname",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 7: SysV Semaphores, SHM detach, Message Queues (64-71)
        (64,  SYS_SEMGET,             Semget,            "semget",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (65,  SYS_SEMOP,              Semop,             "semop",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (66,  SYS_SEMCTL,             Semctl,            "semctl",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (67,  SYS_SHMDT,              Shmdt,             "shmdt",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (68,  SYS_MSGGET,             Msgget,            "msgget",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (69,  SYS_MSGSND,             Msgsnd,            "msgsnd",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (70,  SYS_MSGRCV,             Msgrcv,            "msgrcv",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (71,  SYS_MSGCTL,             Msgctl,            "msgctl",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // File descriptors, durability, filesystem operations
        (72,  SYS_FCNTL,              Fcntl,             "fcntl",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (73,  SYS_FLOCK,              Flock,             "flock",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (74,  SYS_FSYNC,              Fsync,             "fsync",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (75,  SYS_FDATASYNC,          Fdatasync,         "fdatasync",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (76,  SYS_TRUNCATE,           Truncate,          "truncate",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_WPATH),         reason: ""),
        (77,  SYS_FTRUNCATE,          Ftruncate,         "ftruncate",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: Legacy getdents (78)
        (78,  SYS_GETDENTS,           Getdents,          "getdents",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (79,  SYS_GETCWD,             Getcwd,            "getcwd",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (80,  SYS_CHDIR,              Chdir,             "chdir",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (81,  SYS_FCHDIR,             Fchdir,            "fchdir",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (82,  SYS_RENAME,             Rename,            "rename",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_WPATH),         reason: ""),
        (83,  SYS_MKDIR,              Mkdir,             "mkdir",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_CPATH),         reason: ""),
        (84,  SYS_RMDIR,              Rmdir,             "rmdir",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_CPATH),         reason: ""),
        (85,  SYS_CREAT,              Creat,             "creat",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (86,  SYS_LINK,               Link,              "link",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_CPATH),         reason: ""),
        (87,  SYS_UNLINK,             Unlink,            "unlink",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_WPATH),         reason: ""),
        (88,  SYS_SYMLINK,            Symlink,           "symlink",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_WPATH),         reason: ""),
        (89,  SYS_READLINK,           Readlink,          "readlink",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RPATH),         reason: ""),
        // File attributes (N2.3: full VFS setattr + LSM hook_file_chmod/hook_file_chown)
        (90,  SYS_CHMOD,              Chmod,             "chmod",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_FATTR),         reason: ""),
        (91,  SYS_FCHMOD,             Fchmod,            "fchmod",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_FATTR),         reason: ""),
        (92,  SYS_CHOWN,              Chown,             "chown",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_FATTR),         reason: ""),
        (93,  SYS_FCHOWN,             Fchown,            "fchown",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_FATTR),         reason: ""),
        (94,  SYS_LCHOWN,             Lchown,            "lchown",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (95,  SYS_UMASK,              Umask,             "umask",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (96,  SYS_GETTIMEOFDAY,       Gettimeofday,      "gettimeofday",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (97,  SYS_GETRLIMIT,          Getrlimit,         "getrlimit",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RLIMIT),        reason: ""),
        // System info, resource usage & process times (N2.7)
        (98,  SYS_GETRUSAGE,          Getrusage,         "getrusage",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (99,  SYS_SYSINFO,            Sysinfo,           "sysinfo",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (100, SYS_TIMES,              Times,             "times",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        // Wave 4: Process tracing (P0)
        (101, SYS_PTRACE,             Ptrace,            "ptrace",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Credentials & capabilities (N2.4)
        (102, SYS_GETUID,             Getuid,            "getuid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (103, SYS_SYSLOG,             Syslog,            "syslog",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (104, SYS_GETGID,             Getgid,            "getgid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (105, SYS_SETUID,             Setuid,            "setuid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (106, SYS_SETGID,             Setgid,            "setgid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (107, SYS_GETEUID,            Geteuid,           "geteuid",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (108, SYS_GETEGID,            Getegid,           "getegid",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        // Process groups & sessions (N2.5)
        (109, SYS_SETPGID,            Setpgid,           "setpgid",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (110, SYS_GETPPID,            Getppid,           "getppid",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (111, SYS_GETPGRP,            Getpgrp,           "getpgrp",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (112, SYS_SETSID,             Setsid,            "setsid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Extended credentials, supplementary groups & capabilities (N2.4)
        (113, SYS_SETREUID,           Setreuid,          "setreuid",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (114, SYS_SETREGID,           Setregid,          "setregid",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (115, SYS_GETGROUPS,          Getgroups,         "getgroups",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (116, SYS_SETGROUPS,          Setgroups,         "setgroups",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (117, SYS_SETRESUID,          Setresuid,         "setresuid",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (118, SYS_GETRESUID,          Getresuid,         "getresuid",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (119, SYS_SETRESGID,          Setresgid,         "setresgid",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (120, SYS_GETRESGID,          Getresgid,         "getresgid",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (121, SYS_GETPGID,            Getpgid,           "getpgid",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (122, SYS_SETFSUID,           Setfsuid,          "setfsuid",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (123, SYS_SETFSGID,           Setfsgid,          "setfsgid",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (124, SYS_GETSID,             Getsid,            "getsid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (125, SYS_CAPGET,             Capget,            "capget",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (126, SYS_CAPSET,             Capset,            "capset",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Extended RT signals & alternate signal stack (N2.6a)
        (127, SYS_RT_SIGPENDING,      RtSigpending,      "rt_sigpending",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (128, SYS_RT_SIGTIMEDWAIT,    RtSigtimedwait,    "rt_sigtimedwait",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (129, SYS_RT_SIGQUEUEINFO,    RtSigqueueinfo,    "rt_sigqueueinfo",    strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (130, SYS_RT_SIGSUSPEND,      RtSigsuspend,      "rt_sigsuspend",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (131, SYS_SIGALTSTACK,        Sigaltstack,       "sigaltstack",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (132, SYS_UTIME,              Utime,             "utime",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Special files & filesystem stats (N2.3)
        (133, SYS_MKNOD,              Mknod,             "mknod",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: uselib (134)
        (134, SYS_USELIB,             Uselib,            "uselib",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: personality (135), ustat (136), sysfs (139)
        (135, SYS_PERSONALITY,        Personality,       "personality",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (136, SYS_USTAT,              Ustat,             "ustat",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (137, SYS_STATFS,             Statfs,            "statfs",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (138, SYS_FSTATFS,            Fstatfs,           "fstatfs",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (139, SYS_SYSFS,              Sysfs,             "sysfs",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Process scheduling priority & policy (N2.7 + Wave 3)
        (140, SYS_GETPRIORITY,        Getpriority,       "getpriority",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (141, SYS_SETPRIORITY,        Setpriority,       "setpriority",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (142, SYS_SCHED_SETPARAM,     SchedSetparam,     "sched_setparam",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (143, SYS_SCHED_GETPARAM,     SchedGetparam,     "sched_getparam",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (144, SYS_SCHED_SETSCHEDULER, SchedSetscheduler, "sched_setscheduler", strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (145, SYS_SCHED_GETSCHEDULER, SchedGetscheduler, "sched_getscheduler", strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (146, SYS_SCHED_GET_PRIORITY_MAX, SchedGetPriorityMax, "sched_get_priority_max", strict: false, drop_proc: false, status: Dispatched, pledge: PledgePolicy::Unpledged,                 reason: ""),
        (147, SYS_SCHED_GET_PRIORITY_MIN, SchedGetPriorityMin, "sched_get_priority_min", strict: false, drop_proc: false, status: Dispatched, pledge: PledgePolicy::Unpledged,                 reason: ""),
        (148, SYS_SCHED_RR_GET_INTERVAL,  SchedRrGetInterval,  "sched_rr_get_interval",  strict: false, drop_proc: false, status: Dispatched, pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Memory locking (N3.2a)
        (149, SYS_MLOCK,              Mlock,             "mlock",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (150, SYS_MUNLOCK,            Munlock,           "munlock",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (151, SYS_MLOCKALL,           Mlockall,          "mlockall",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (152, SYS_MUNLOCKALL,         Munlockall,        "munlockall",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: vhangup (153)
        (153, SYS_VHANGUP,            Vhangup,           "vhangup",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: modify_ldt (154), _sysctl (156)
        (154, SYS_MODIFY_LDT,         ModifyLdt,         "modify_ldt",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Root/prctl/arch/rlimit/sync
        (155, SYS_PIVOT_ROOT,         PivotRoot,         "pivot_root",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (156, SYS_SYSCTL,             Sysctl,            "_sysctl",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (157, SYS_PRCTL,              Prctl,             "prctl",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (158, SYS_ARCH_PRCTL,         ArchPrctl,         "arch_prctl",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: adjtimex (159), acct (163), swapon (167), swapoff (168), iopl (172), ioperm (173)
        (159, SYS_ADJTIMEX,           Adjtimex,          "adjtimex",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (160, SYS_SETRLIMIT,          Setrlimit,         "setrlimit",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RLIMIT),        reason: ""),
        (161, SYS_CHROOT,             Chroot,            "chroot",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (162, SYS_SYNC,               Sync,              "sync",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (163, SYS_ACCT,               Acct,              "acct",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (164, SYS_SETTIMEOFDAY,       Settimeofday,      "settimeofday",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 4: Mount / unmount (P0)
        (165, SYS_MOUNT,              Mount,             "mount",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (166, SYS_UMOUNT2,            Umount2,           "umount2",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (167, SYS_SWAPON,             Swapon,            "swapon",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (168, SYS_SWAPOFF,            Swapoff,           "swapoff",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (169, SYS_REBOOT,             Reboot,            "reboot",             strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (170, SYS_SETHOSTNAME,        Sethostname,       "sethostname",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (171, SYS_SETDOMAINNAME,      Setdomainname,     "setdomainname",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (172, SYS_IOPL,               Iopl,              "iopl",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (173, SYS_IOPERM,             Ioperm,            "ioperm",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: Modules, quota, legacy/obsolete Linux 2.x (174-185)
        (174, SYS_CREATE_MODULE,      CreateModule,      "create_module",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (175, SYS_INIT_MODULE,        InitModule,        "init_module",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (176, SYS_DELETE_MODULE,      DeleteModule,      "delete_module",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (177, SYS_GET_KERNEL_SYMS,    GetKernelSyms,     "get_kernel_syms",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (178, SYS_QUERY_MODULE,       QueryModule,       "query_module",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (179, SYS_QUOTACTL,           Quotactl,          "quotactl",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (180, SYS_NFSSERVCTL,         Nfsservctl,        "nfsservctl",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (181, SYS_GETPMSG,            Getpmsg,           "getpmsg",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (182, SYS_PUTPMSG,            Putpmsg,           "putpmsg",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (183, SYS_AFS_SYSCALL,        AfsSyscall,        "afs_syscall",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (184, SYS_TUXCALL,            Tuxcall,           "tuxcall",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (185, SYS_SECURITY,           Security,          "security",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Threading, scheduling, directories, time
        (186, SYS_GETTID,             Gettid,            "gettid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (187, SYS_READAHEAD,          Readahead,         "readahead",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 6: Extended attributes (188-199)
        (188, SYS_SETXATTR,           Setxattr,          "setxattr",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (189, SYS_LSETXATTR,          Lsetxattr,         "lsetxattr",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (190, SYS_FSETXATTR,          Fsetxattr,         "fsetxattr",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (191, SYS_GETXATTR,           Getxattr,          "getxattr",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (192, SYS_LGETXATTR,          Lgetxattr,         "lgetxattr",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (193, SYS_FGETXATTR,          Fgetxattr,         "fgetxattr",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (194, SYS_LISTXATTR,          Listxattr,         "listxattr",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (195, SYS_LLISTXATTR,         Llistxattr,        "llistxattr",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (196, SYS_FLISTXATTR,         Flistxattr,        "flistxattr",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (197, SYS_REMOVEXATTR,        Removexattr,       "removexattr",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (198, SYS_LREMOVEXATTR,       Lremovexattr,      "lremovexattr",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (199, SYS_FREMOVEXATTR,       Fremovexattr,      "fremovexattr",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (200, SYS_TKILL,              Tkill,             "tkill",              strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (201, SYS_TIME,               Time,              "time",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (202, SYS_FUTEX,              Futex,             "futex",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_THREAD),        reason: ""),
        (203, SYS_SCHED_SETAFFINITY,  SchedSetaffinity,  "sched_setaffinity",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (204, SYS_SCHED_GETAFFINITY,  SchedGetaffinity,  "sched_getaffinity",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: 32-bit TLS (205, 211), Linux AIO (206-210), lookup_dcookie (212)
        (205, SYS_SET_THREAD_AREA,    SetThreadArea,     "set_thread_area",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (206, SYS_IO_SETUP,           IoSetup,           "io_setup",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (207, SYS_IO_DESTROY,         IoDestroy,         "io_destroy",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (208, SYS_IO_GETEVENTS,       IoGetevents,       "io_getevents",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (209, SYS_IO_SUBMIT,          IoSubmit,          "io_submit",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (210, SYS_IO_CANCEL,          IoCancel,          "io_cancel",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (211, SYS_GET_THREAD_AREA,    GetThreadArea,     "get_thread_area",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (212, SYS_LOOKUP_DCOOKIE,     LookupDcookie,     "lookup_dcookie",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (213, SYS_EPOLL_CREATE,       EpollCreate,       "epoll_create",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: epoll_ctl_old (214), epoll_wait_old (215), remap_file_pages (216), restart_syscall (219)
        (214, SYS_EPOLL_CTL_OLD,      EpollCtlOld,       "epoll_ctl_old",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (215, SYS_EPOLL_WAIT_OLD,     EpollWaitOld,      "epoll_wait_old",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (216, SYS_REMAP_FILE_PAGES,   RemapFilePages,    "remap_file_pages",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (217, SYS_GETDENTS64,         Getdents64,        "getdents64",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RPATH),         reason: ""),
        (218, SYS_SET_TID_ADDRESS,    SetTidAddress,     "set_tid_address",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_THREAD),        reason: ""),
        (219, SYS_RESTART_SYSCALL,    RestartSyscall,    "restart_syscall",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (220, SYS_SEMTIMEDOP,         Semtimedop,        "semtimedop",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (221, SYS_FADVISE64,          Fadvise64,         "fadvise64",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // POSIX timers & clocks (N2.6b)
        (222, SYS_TIMER_CREATE,       TimerCreate,       "timer_create",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (223, SYS_TIMER_SETTIME,      TimerSettime,      "timer_settime",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (224, SYS_TIMER_GETTIME,      TimerGettime,      "timer_gettime",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (225, SYS_TIMER_GETOVERRUN,   TimerGetoverrun,   "timer_getoverrun",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (226, SYS_TIMER_DELETE,       TimerDelete,       "timer_delete",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (227, SYS_CLOCK_SETTIME,      ClockSettime,      "clock_settime",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (228, SYS_CLOCK_GETTIME,      ClockGettime,      "clock_gettime",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_TIME),          reason: ""),
        (229, SYS_CLOCK_GETRES,       ClockGetres,       "clock_getres",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_TIME),          reason: ""),
        (230, SYS_CLOCK_NANOSLEEP,    ClockNanosleep,    "clock_nanosleep",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (231, SYS_EXIT_GROUP,         ExitGroup,         "exit_group",         strict: true,  drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Always,                    reason: ""),
        (232, SYS_EPOLL_WAIT,         EpollWait,         "epoll_wait",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (233, SYS_EPOLL_CTL,          EpollCtl,          "epoll_ctl",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (234, SYS_TGKILL,             Tgkill,            "tgkill",             strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (235, SYS_UTIMES,             Utimes,            "utimes",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: vserver (236)
        (236, SYS_VSERVER,            Vserver,           "vserver",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: NUMA memory policy (237-239)
        (237, SYS_MBIND,              Mbind,             "mbind",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (238, SYS_SET_MEMPOLICY,      SetMempolicy,      "set_mempolicy",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (239, SYS_GET_MEMPOLICY,      GetMempolicy,      "get_mempolicy",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 7: POSIX Message Queues (240-245)
        (240, SYS_MQ_OPEN,            MqOpen,            "mq_open",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (241, SYS_MQ_UNLINK,          MqUnlink,          "mq_unlink",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (242, SYS_MQ_TIMEDSEND,       MqTimedsend,       "mq_timedsend",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (243, SYS_MQ_TIMEDRECEIVE,    MqTimedreceive,    "mq_timedreceive",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (244, SYS_MQ_NOTIFY,          MqNotify,          "mq_notify",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (245, SYS_MQ_GETSETATTR,      MqGetsetattr,      "mq_getsetattr",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: kexec_load (246)
        (246, SYS_KEXEC_LOAD,         KexecLoad,         "kexec_load",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (247, SYS_WAITID,             Waitid,            "waitid",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_PROC),          reason: ""),
        // Wave 10: Keyring (248-250), ioprio (251-252), migrate_pages (256)
        (248, SYS_ADD_KEY,            AddKey,            "add_key",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (249, SYS_REQUEST_KEY,        RequestKey,        "request_key",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (250, SYS_KEYCTL,             Keyctl,            "keyctl",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (251, SYS_IOPRIO_SET,         IoprioSet,         "ioprio_set",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (252, SYS_IOPRIO_GET,         IoprioGet,         "ioprio_get",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 6: inotify (253-255)
        (253, SYS_INOTIFY_INIT,       InotifyInit,       "inotify_init",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (254, SYS_INOTIFY_ADD_WATCH,  InotifyAddWatch,   "inotify_add_watch",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (255, SYS_INOTIFY_RM_WATCH,   InotifyRmWatch,    "inotify_rm_watch",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (256, SYS_MIGRATE_PAGES,      MigratePages,      "migrate_pages",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // *at(), namespaces, robust list, modern POSIX
        (257, SYS_OPENAT,             Openat,            "openat",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Guarded(P_PATH_ANY),       reason: ""),
        // General *at() VFS family (N2.3)
        (258, SYS_MKDIRAT,            Mkdirat,           "mkdirat",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (259, SYS_MKNODAT,            Mknodat,           "mknodat",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (260, SYS_FCHOWNAT,           Fchownat,          "fchownat",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (261, SYS_FUTIMESAT,          Futimesat,         "futimesat",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (262, SYS_FSTATAT,            Fstatat,           "newfstatat",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::PrivateNeverPledged,       reason: ""),
        (263, SYS_UNLINKAT,           Unlinkat,          "unlinkat",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (264, SYS_RENAMEAT,           Renameat,          "renameat",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::PrivateNeverPledged,       reason: ""),
        (265, SYS_LINKAT,             Linkat,            "linkat",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (266, SYS_SYMLINKAT,          Symlinkat,         "symlinkat",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (267, SYS_READLINKAT,         Readlinkat,        "readlinkat",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (268, SYS_FCHMODAT,           Fchmodat,          "fchmodat",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (269, SYS_FACCESSAT,          Faccessat,         "faccessat",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (270, SYS_PSELECT6,           Pselect6,          "pselect6",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (271, SYS_PPOLL,              Ppoll,             "ppoll",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (272, SYS_UNSHARE,            Unshare,           "unshare",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (273, SYS_SET_ROBUST_LIST,    SetRobustList,     "set_robust_list",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (274, SYS_GET_ROBUST_LIST,    GetRobustList,     "get_robust_list",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (275, SYS_SPLICE,             Splice,            "splice",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (276, SYS_TEE,                Tee,               "tee",                strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (277, SYS_SYNC_FILE_RANGE,    SyncFileRange,     "sync_file_range",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (278, SYS_VMSPLICE,           Vmsplice,          "vmsplice",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: move_pages (279)
        (279, SYS_MOVE_PAGES,         MovePages,         "move_pages",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (280, SYS_UTIMENSAT,          Utimensat,         "utimensat",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (281, SYS_EPOLL_PWAIT,        EpollPwait,        "epoll_pwait",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Event/timer/signal FDs (N4.3)
        (282, SYS_SIGNALFD,           Signalfd,          "signalfd",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (283, SYS_TIMERFD_CREATE,     TimerfdCreate,     "timerfd_create",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (284, SYS_EVENTFD,            Eventfd,           "eventfd",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (285, SYS_FALLOCATE,          Fallocate,         "fallocate",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (286, SYS_TIMERFD_SETTIME,    TimerfdSettime,    "timerfd_settime",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (287, SYS_TIMERFD_GETTIME,    TimerfdGettime,    "timerfd_gettime",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (288, SYS_ACCEPT4,            Accept4,           "accept4",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (289, SYS_SIGNALFD4,          Signalfd4,         "signalfd4",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (290, SYS_EVENTFD2,           Eventfd2,          "eventfd2",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (291, SYS_EPOLL_CREATE1,      EpollCreate1,      "epoll_create1",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (292, SYS_DUP3,               Dup3,              "dup3",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (293, SYS_PIPE2,              Pipe2,             "pipe2",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (294, SYS_INOTIFY_INIT1,      InotifyInit1,      "inotify_init1",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (295, SYS_PREADV,             Preadv,            "preadv",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (296, SYS_PWRITEV,            Pwritev,           "pwritev",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (297, SYS_RT_TGSIGQUEUEINFO,  RtTgsigqueueinfo,  "rt_tgsigqueueinfo",  strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 9: Performance monitoring (298)
        (298, SYS_PERF_EVENT_OPEN,    PerfEventOpen,     "perf_event_open",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (299, SYS_RECVMMSG,           Recvmmsg,          "recvmmsg",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (300, SYS_FANOTIFY_INIT,      FanotifyInit,      "fanotify_init",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (301, SYS_FANOTIFY_MARK,      FanotifyMark,      "fanotify_mark",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (302, SYS_PRLIMIT64,          Prlimit64,         "prlimit64",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_RLIMIT),        reason: ""),
        // Wave 10: file handles (303-304), clock_adjtime (305), kcmp (312)
        (303, SYS_NAME_TO_HANDLE_AT,  NameToHandleAt,    "name_to_handle_at",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (304, SYS_OPEN_BY_HANDLE_AT,  OpenByHandleAt,    "open_by_handle_at",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (305, SYS_CLOCK_ADJTIME,      ClockAdjtime,      "clock_adjtime",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (306, SYS_SYNCFS,             Syncfs,            "syncfs",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (307, SYS_SENDMMSG,           Sendmmsg,          "sendmmsg",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (308, SYS_SETNS,              Setns,             "setns",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (309, SYS_GETCPU,             Getcpu,            "getcpu",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_STDIO),         reason: ""),
        (310, SYS_PROCESS_VM_READV,   ProcessVmReadv,    "process_vm_readv",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (311, SYS_PROCESS_VM_WRITEV,  ProcessVmWritev,   "process_vm_writev",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (312, SYS_KCMP,               Kcmp,              "kcmp",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: finit_module (313)
        (313, SYS_FINIT_MODULE,       FinitModule,       "finit_module",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (314, SYS_SCHED_SETATTR,      SchedSetattr,      "sched_setattr",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (315, SYS_SCHED_GETATTR,      SchedGetattr,      "sched_getattr",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (316, SYS_RENAMEAT2,          Renameat2,         "renameat2",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::PrivateNeverPledged,       reason: ""),
        (317, SYS_SECCOMP,            Seccomp,           "seccomp",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (318, SYS_GETRANDOM,          Getrandom,         "getrandom",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Promises(P_TIME),          reason: ""),
        // N4.4: modern Linux primitives (memfd_create, membarrier, rseq, clone3)
        (319, SYS_MEMFD_CREATE,       MemfdCreate,       "memfd_create",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: kexec_file_load (320)
        (320, SYS_KEXEC_FILE_LOAD,    KexecFileLoad,     "kexec_file_load",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 9: eBPF (321) and userfaultfd (323)
        (321, SYS_BPF,                Bpf,               "bpf",                strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (322, SYS_EXECVEAT,           Execveat,          "execveat",           strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::PrivateNeverPledged,       reason: ""),
        (323, SYS_USERFAULTFD,        Userfaultfd,       "userfaultfd",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (324, SYS_MEMBARRIER,         Membarrier,        "membarrier",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (325, SYS_MLOCK2,             Mlock2,            "mlock2",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (326, SYS_COPY_FILE_RANGE,    CopyFileRange,     "copy_file_range",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (327, SYS_PREADV2,            Preadv2,           "preadv2",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (328, SYS_PWRITEV2,           Pwritev2,          "pwritev2",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: Protection Keys (329-331)
        (329, SYS_PKEY_MPROTECT,      PkeyMprotect,      "pkey_mprotect",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (330, SYS_PKEY_ALLOC,         PkeyAlloc,         "pkey_alloc",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (331, SYS_PKEY_FREE,          PkeyFree,          "pkey_free",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (332, SYS_STATX,              Statx,             "statx",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: io_pgetevents (333), uretprobe (335), uprobe (336)
        (333, SYS_IO_PGETEVENTS,      IoPgetevents,      "io_pgetevents",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (334, SYS_RSEQ,               Rseq,              "rseq",               strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (335, SYS_URETPROBE,          Uretprobe,         "uretprobe",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (336, SYS_UPROBE,             Uprobe,            "uprobe",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (424, SYS_PIDFD_SEND_SIGNAL,  PidfdSendSignal,   "pidfd_send_signal",  strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 9: io_uring (425-427)
        (425, SYS_IO_URING_SETUP,     IoUringSetup,      "io_uring_setup",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (426, SYS_IO_URING_ENTER,     IoUringEnter,      "io_uring_enter",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (427, SYS_IO_URING_REGISTER,  IoUringRegister,   "io_uring_register",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 8: New Mount API (428-433)
        (428, SYS_OPEN_TREE,          OpenTree,          "open_tree",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (429, SYS_MOVE_MOUNT,         MoveMount,         "move_mount",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (430, SYS_FSOPEN,             Fsopen,            "fsopen",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (431, SYS_FSCONFIG,           Fsconfig,          "fsconfig",           strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (432, SYS_FSMOUNT,            Fsmount,           "fsmount",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (433, SYS_FSPICK,             Fspick,            "fspick",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (434, SYS_PIDFD_OPEN,         PidfdOpen,         "pidfd_open",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (435, SYS_CLONE3,             Clone3,            "clone3",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (436, SYS_CLOSE_RANGE,        CloseRange,        "close_range",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (437, SYS_OPENAT2,            Openat2,           "openat2",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::PrivateNeverPledged,       reason: ""),
        (438, SYS_PIDFD_GETFD,        PidfdGetfd,        "pidfd_getfd",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (439, SYS_FACCESSAT2,         Faccessat2,        "faccessat2",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 8: Modern MM/Mount/Futex2 (440, 442, 448, 449, 451, 454-458)
        (440, SYS_PROCESS_MADVISE,    ProcessMadvise,    "process_madvise",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (441, SYS_EPOLL_PWAIT2,       EpollPwait2,       "epoll_pwait2",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (442, SYS_MOUNT_SETATTR,      MountSetattr,      "mount_setattr",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 11: quotactl_fd (443)
        (443, SYS_QUOTACTL_FD,        QuotactlFd,        "quotactl_fd",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 9: Landlock (444-446), memfd_secret (447), map_shadow_stack (453), LSM (459-461), mseal (462)
        (444, SYS_LANDLOCK_CREATE_RULESET, LandlockCreateRuleset, "landlock_create_ruleset", strict: false, drop_proc: false, status: Dispatched, pledge: PledgePolicy::Unpledged, reason: ""),
        (445, SYS_LANDLOCK_ADD_RULE,  LandlockAddRule,   "landlock_add_rule",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (446, SYS_LANDLOCK_RESTRICT_SELF, LandlockRestrictSelf, "landlock_restrict_self", strict: false, drop_proc: false, status: Dispatched, pledge: PledgePolicy::Unpledged, reason: ""),
        (447, SYS_MEMFD_SECRET,       MemfdSecret,       "memfd_secret",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (448, SYS_PROCESS_MRELEASE,   ProcessMrelease,   "process_mrelease",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (449, SYS_FUTEX_WAITV,        FutexWaitv,        "futex_waitv",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 10: set_mempolicy_home_node (450)
        (450, SYS_SET_MEMPOLICY_HOME_NODE, SetMempolicyHomeNode, "set_mempolicy_home_node", strict: false, drop_proc: false, status: Dispatched, pledge: PledgePolicy::Unpledged, reason: ""),
        (451, SYS_CACHESTAT,          Cachestat,         "cachestat",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (452, SYS_FCHMODAT2,          Fchmodat2,         "fchmodat2",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (453, SYS_MAP_SHADOW_STACK,   MapShadowStack,    "map_shadow_stack",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (454, SYS_FUTEX_WAKE,         FutexWake,         "futex_wake",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (455, SYS_FUTEX_WAIT,         FutexWait,         "futex_wait",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (456, SYS_FUTEX_REQUEUE,      FutexRequeue,      "futex_requeue",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (457, SYS_STATMOUNT,          Statmount,         "statmount",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (458, SYS_LISTMOUNT,          Listmount,         "listmount",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (459, SYS_LSM_GET_SELF_ATTR,  LsmGetSelfAttr,    "lsm_get_self_attr",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (460, SYS_LSM_SET_SELF_ATTR,  LsmSetSelfAttr,    "lsm_set_self_attr",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (461, SYS_LSM_LIST_MODULES,   LsmListModules,    "lsm_list_modules",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (462, SYS_MSEAL,              Mseal,             "mseal",              strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 6: Linux 6.13 *xattrat (463-466)
        (463, SYS_SETXATTRAT,         Setxattrat,        "setxattrat",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (464, SYS_GETXATTRAT,         Getxattrat,        "getxattrat",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (465, SYS_LISTXATTRAT,        Listxattrat,       "listxattrat",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (466, SYS_REMOVEXATTRAT,      Removexattrat,     "removexattrat",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Wave 8: Linux 6.15-6.19 VFS/NS/Sched (467-472)
        (467, SYS_OPEN_TREE_ATTR,     OpenTreeAttr,      "open_tree_attr",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (468, SYS_FILE_GETATTR,       FileGetattr,       "file_getattr",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (469, SYS_FILE_SETATTR,       FileSetattr,       "file_setattr",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (470, SYS_LISTNS,             Listns,            "listns",             strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (471, SYS_RSEQ_SLICE_YIELD,   RseqSliceYield,    "rseq_slice_yield",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (472, SYS_FCHROOT,            Fchroot,           "fchroot",            strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        // Zero-OS native syscalls (500-524)
        (500, SYS_CGROUP_CREATE,      CgroupCreate,      "cgroup_create",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (501, SYS_CGROUP_DESTROY,     CgroupDestroy,     "cgroup_destroy",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (502, SYS_CGROUP_ATTACH,      CgroupAttach,      "cgroup_attach",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (503, SYS_CGROUP_SET_LIMIT,   CgroupSetLimit,    "cgroup_set_limit",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (504, SYS_CGROUP_GET_STATS,   CgroupGetStats,    "cgroup_get_stats",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (505, SYS_COMPLIANCE_STATUS,  ComplianceStatus,  "compliance_status",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (506, SYS_FIPS_ENABLE,        FipsEnable,        "fips_enable",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (507, SYS_COMPLIANCE_QUERY,   ComplianceQuery,   "compliance_query",   strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (508, SYS_AUDIT_EXPORT,       AuditExport,       "audit_export",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (509, SYS_KPATCH_LOAD,        KpatchLoad,        "kpatch_load",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (510, SYS_KPATCH_ENABLE,      KpatchEnable,      "kpatch_enable",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (511, SYS_KPATCH_DISABLE,     KpatchDisable,     "kpatch_disable",     strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (512, SYS_KPATCH_UNLOAD,      KpatchUnload,      "kpatch_unload",      strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (513, SYS_CGROUP_DELEGATE,    CgroupDelegate,    "cgroup_delegate",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (514, SYS_KPATCH_ENABLE_ALL,  KpatchEnableAll,   "kpatch_enable_all",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (515, SYS_KPATCH_DISABLE_ALL, KpatchDisableAll,  "kpatch_disable_all", strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (516, SYS_CGROUP_GET_STATS2,  CgroupGetStats2,   "cgroup_get_stats2",  strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (517, SYS_SPAWN_IMAGE,        SpawnImage,        "spawn_image",        strict: false, drop_proc: true,  status: Dispatched,            pledge: PledgePolicy::PrivateNeverPledged,       reason: ""),
        (518, SYS_MOVE_NET_DEVICE,    MoveNetDevice,     "move_net_device",    strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (520, SYS_KCOV_INIT,          KcovInit,          "kcov_init",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (521, SYS_KCOV_ENABLE,        KcovEnable,        "kcov_enable",        strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (522, SYS_KCOV_DISABLE,       KcovDisable,       "kcov_disable",       strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (523, SYS_KCOV_DUMP,          KcovDump,          "kcov_dump",          strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
        (524, SYS_KCOV_RESET,         KcovReset,         "kcov_reset",         strict: false, drop_proc: false, status: Dispatched,            pledge: PledgePolicy::Unpledged,                 reason: ""),
    ],
    no_arm: [],
}

/// Binary-search `SYSCALL_TABLE` by syscall number (`const fn`, allocation-free).
#[inline]
pub const fn lookup(nr: u64) -> Option<&'static SyscallSpec> {
    let mut lo = 0usize;
    let mut hi = SYSCALL_TABLE.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mid_nr = SYSCALL_TABLE[mid].nr;
        if mid_nr == nr {
            return Some(&SYSCALL_TABLE[mid]);
        } else if mid_nr < nr {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// True if `syscall_dispatcher` must release cached `entry_proc` before
/// invoking this syscall's handler (fatal / non-unwinding / sigreturn / exec).
#[inline]
pub const fn drops_entry_proc(nr: u64) -> bool {
    match lookup(nr) {
        Some(spec) => spec.drops_entry_proc,
        None => false,
    }
}

/// Count of syscalls marked `strict_allowed == true` in `SYSCALL_TABLE`.
pub const STRICT_ALLOWED_COUNT: usize = {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < SYSCALL_TABLE.len() {
        if SYSCALL_TABLE[i].strict_allowed {
            count += 1;
        }
        i += 1;
    }
    count
};

/// Sorted array of syscall numbers permitted in `SECCOMP_MODE_STRICT`,
/// derived at compile time from `SYSCALL_TABLE`.
pub const STRICT_ALLOWED: [u64; STRICT_ALLOWED_COUNT] = {
    let mut out = [0u64; STRICT_ALLOWED_COUNT];
    let mut i = 0usize;
    let mut w = 0usize;
    while i < SYSCALL_TABLE.len() {
        if SYSCALL_TABLE[i].strict_allowed {
            out[w] = SYSCALL_TABLE[i].nr;
            w += 1;
        }
        i += 1;
    }
    out
};

/// Total distinct syscalls grantable by `PledgePromises::all()`, derived from
/// `SYSCALL_TABLE` at compile time.
pub const PLEDGE_UNION_COUNT: usize = {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < SYSCALL_TABLE.len() {
        if SYSCALL_TABLE[i].pledge.is_pledged() {
            count += 1;
        }
        i += 1;
    }
    count
};

/// Total pledge-promised syscalls that are intentionally undispatched.
pub const PLEDGE_EXEMPTION_COUNT: usize = {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < SYSCALL_TABLE.len() {
        if SYSCALL_TABLE[i].is_pledge_exemption() {
            count += 1;
        }
        i += 1;
    }
    count
};

// ============================================================================
// Compile-time table invariants (zero-runtime-cost drift fences)
// ============================================================================

const _: () = {
    // 1. Strictly increasing syscall numbers (zero duplicates, valid binary search).
    let mut i = 1usize;
    while i < SYSCALL_TABLE.len() {
        assert!(SYSCALL_TABLE[i - 1].nr < SYSCALL_TABLE[i].nr);
        i += 1;
    }

    // 2. Every pledged syscall fits inside the 512-bit FastAllowSet boundary,
    //    and every Promises/Guarded entry specifies non-empty promise bits.
    let mut j = 0usize;
    while j < SYSCALL_TABLE.len() {
        let spec = SYSCALL_TABLE[j];
        if spec.pledge.is_pledged() {
            assert!(spec.nr < 512);
        }
        match spec.pledge {
            PledgePolicy::Promises(bits) | PledgePolicy::Guarded(bits) => {
                assert!(!bits.is_empty());
            }
            _ => {}
        }
        if spec.strict_allowed {
            assert!(matches!(spec.dispatch, DispatchStatus::Dispatched));
        }
        j += 1;
    }

    // 3. Exact strict-mode syscall count (read, write, rt_sigreturn, exit, exit_group).
    assert!(STRICT_ALLOWED_COUNT == 5);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{pledge_syscall_list, strict_filter, types};

    #[test]
    fn table_lookup_matches_every_entry_and_dispatched_enum() {
        for spec in SYSCALL_TABLE {
            let found = lookup(spec.nr).expect("every table entry must resolve via lookup");
            assert_eq!(found.nr, spec.nr);
            assert_eq!(found.name, spec.name);

            let dispatched = DispatchedSyscall::from_nr(spec.nr);
            match spec.dispatch {
                DispatchStatus::IntentionalNoArm => {
                    assert!(
                        dispatched.is_none(),
                        "IntentionalNoArm {} ({}) must not be in DispatchedSyscall",
                        spec.nr,
                        spec.name
                    );
                }
                DispatchStatus::Dispatched | DispatchStatus::IntentionalEnosysStub => {
                    let variant =
                        dispatched.expect("dispatched entry must resolve in DispatchedSyscall");
                    assert_eq!(variant.as_u64(), spec.nr);
                    assert_eq!(
                        DispatchedSyscall::from_variant_name(spec.variant_name),
                        Some(variant)
                    );
                }
            }
        }
        assert!(DispatchedSyscall::from_nr(SYS_VFORK).is_some());
        assert!(DispatchedSyscall::from_nr(9999).is_none());
    }

    #[test]
    fn strict_filter_generated_from_table_matches_exact_set() {
        assert_eq!(
            STRICT_ALLOWED,
            [
                SYS_READ,
                SYS_WRITE,
                SYS_RT_SIGRETURN,
                SYS_EXIT,
                SYS_EXIT_GROUP
            ]
        );
        let filter = strict_filter();
        let args = [0u64; 6];
        for nr in 0..=600u64 {
            let expected = if STRICT_ALLOWED.contains(&nr) {
                types::SeccompAction::Allow
            } else {
                types::SeccompAction::Kill
            };
            assert_eq!(
                filter.evaluate(nr, &args),
                expected,
                "strict filter mismatch for syscall {nr}"
            );
        }
    }

    #[test]
    fn pledge_bpf_list_and_semantic_gate_are_bijective_for_all_promises() {
        let single_bits = [
            PledgePromises::STDIO,
            PledgePromises::RPATH,
            PledgePromises::WPATH,
            PledgePromises::CPATH,
            PledgePromises::TMPPATH,
            PledgePromises::VM,
            PledgePromises::PROC,
            PledgePromises::EXEC,
            PledgePromises::THREAD,
            PledgePromises::TIME,
            PledgePromises::SENDSIG,
            PledgePromises::FATTR,
            PledgePromises::RLIMIT,
            PledgePromises::all(),
        ];

        for promises in single_bits {
            let bpf_list = pledge_syscall_list(promises);
            for nr in 0..=600u64 {
                let in_bpf = bpf_list.contains(&nr);
                let spec = lookup(nr);
                let is_guarded = matches!(spec.map(|s| s.pledge), Some(PledgePolicy::Guarded(_)));
                if !is_guarded {
                    assert_eq!(
                        in_bpf,
                        types::promise_allows_syscall_probe(promises, nr),
                        "BPF/semantic mismatch for promises={promises:?} nr={nr}"
                    );
                } else if !in_bpf {
                    assert!(
                        !types::promise_allows_syscall_probe(promises, nr),
                        "semantic gate allowed guarded nr={nr} not in BPF list for {promises:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn guarded_syscalls_enforce_argument_semantics() {
        let mut guarded_nrs = alloc::vec::Vec::new();
        for spec in SYSCALL_TABLE {
            if matches!(spec.pledge, PledgePolicy::Guarded(_)) {
                guarded_nrs.push(spec.nr);
            }
        }
        assert_eq!(
            guarded_nrs,
            alloc::vec![SYS_OPEN, SYS_MMAP, SYS_MPROTECT, SYS_CLONE, SYS_OPENAT]
        );

        // open: O_RDONLY ok under RPATH, O_WRONLY denied under RPATH
        assert!(types::promise_allows_syscall_with_args(
            PledgePromises::RPATH,
            SYS_OPEN,
            &[0, 0, 0, 0, 0, 0]
        ));
        assert!(!types::promise_allows_syscall_with_args(
            PledgePromises::RPATH,
            SYS_OPEN,
            &[0, 1, 0, 0, 0, 0]
        ));

        // mmap/mprotect: PROT_EXEC denied under VM alone, allowed with VM|PROT_EXEC
        assert!(types::promise_allows_syscall_with_args(
            PledgePromises::VM,
            SYS_MMAP,
            &[0, 0, 3, 0, 0, 0]
        ));
        assert!(!types::promise_allows_syscall_with_args(
            PledgePromises::VM,
            SYS_MMAP,
            &[0, 0, 5, 0, 0, 0]
        ));
        assert!(types::promise_allows_syscall_with_args(
            PledgePromises::VM | PledgePromises::PROT_EXEC,
            SYS_MPROTECT,
            &[0, 0, 5, 0, 0, 0]
        ));

        // clone: THREAD alone rejects fork-like flags=0, accepts CLONE_VM|CLONE_SIGHAND|CLONE_THREAD
        assert!(!types::promise_allows_syscall_with_args(
            PledgePromises::THREAD,
            SYS_CLONE,
            &[0; 6]
        ));
        assert!(types::promise_allows_syscall_with_args(
            PledgePromises::THREAD,
            SYS_CLONE,
            &[0x0001_0900, 0, 0, 0, 0, 0]
        ));
        // clone: PROC rejects CLONE_NEWPID (0x2000_0000)
        assert!(!types::promise_allows_syscall_with_args(
            PledgePromises::PROC,
            SYS_CLONE,
            &[0x2000_0000, 0, 0, 0, 0, 0]
        ));
    }
}
