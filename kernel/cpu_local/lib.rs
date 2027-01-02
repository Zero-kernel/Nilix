//! Minimal per-CPU storage for SMP support
//!
//! Provides a bounded per-CPU storage abstraction indexed by logical CPU IDs.
//! Early bootstrap retains a narrow CPU-0 fallback, but normal SMP operation
//! resolves registered LAPIC identities and fails closed for unknown topology.
//! Topology-sensitive users should use the strict registered-and-online APIs.
//!
//! # Usage
//!
//! ```rust,ignore
//! use cpu_local::CpuLocal;
//! use core::sync::atomic::AtomicUsize;
//!
//! static MY_DATA: CpuLocal<AtomicUsize> = CpuLocal::new(|| AtomicUsize::new(0));
//!
//! MY_DATA.with(|d| d.fetch_add(1, Ordering::SeqCst));
//! ```

#![no_std]

#[cfg(all(feature = "host_harness", target_os = "none"))]
compile_error!(
    "cpu_local/host_harness is test-only and must never be enabled for a bare-metal kernel build"
);

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ptr::null_mut;
use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use spin::{Mutex, Once};

/// Maximum number of CPUs supported
pub const MAX_CPUS: usize = 64;

// The online-CPU topology is represented by one u64. Keep the capacity and
// its bitmap representation coupled at compile time so a future capacity bump
// cannot turn a shift below into undefined topology admission.
const _: () = assert!(MAX_CPUS <= u64::BITS as usize);

/// Invalid LAPIC ID marker
const INVALID_LAPIC_ID: u32 = u32::MAX;

/// Invalid CPU ID marker for reverse mapping
const INVALID_CPU_ID: usize = usize::MAX;

/// The all-ones physical destination is broadcast at the active ICR width.
/// x2APIC ID 255 is unicast, even though xAPIC reserves that byte.
#[inline]
pub const fn is_unicast_lapic_id(id: u32, x2apic: bool) -> bool {
    if x2apic {
        id != u32::MAX
    } else {
        id < 0xff
    }
}

/// Size of LAPIC ID reverse mapping table (covers all 8-bit LAPIC IDs)
pub const LAPIC_ID_REVERSE_MAP_SIZE: usize = 256;

/// Architected xAPIC MMIO base address (Intel SDM reset default).
///
/// The single named source for the LAPIC MMIO base. The kernel runs
/// the local APIC in xAPIC mode at this base, and the identity-map hardening
/// carve-out preserves exactly this page, so `current_cpu_id()` and `arch::apic`
/// must agree on it. `arch::apic::LAPIC_DEFAULT_BASE` and `arch::ipi::LAPIC_BASE`
/// are derived from this constant rather than re-declaring the literal.
pub const LAPIC_MMIO_DEFAULT_BASE: u32 = 0xFEE0_0000;

/// Flag set when SMP bring-up is complete.
///
/// After this point, `current_cpu_id()` must not silently fall back to CPU 0
/// because doing so aliases per-CPU slots and corrupts TLB shootdown mailboxes,
/// IRQ nesting counters, FPU save areas, and scheduler state.
static CPU_LOCAL_SMP_DONE: AtomicBool = AtomicBool::new(false);

/// Global NMI nesting depth used by no-allocation asynchronous-context gates.
///
/// This is intentionally global rather than CPU-local: an NMI can arrive
/// before the heap-backed `CpuLocal` storage is initialized, when consulting a
/// per-CPU slot would itself be unsafe. Best-effort facilities conservatively
/// drop work on every CPU while any NMI is active; that trades a negligible
/// sampling gap for an early-boot-safe, allocation-free fail-closed policy.
static NMI_CONTEXT_COUNT: AtomicU32 = AtomicU32::new(0);

/// Mark SMP initialization complete for the cpu_local subsystem.
///
/// Called by arch SMP bring-up code once all CPU registrations are finished.
/// After this call, `current_cpu_id()` will panic instead of returning 0 for
/// unregistered LAPIC IDs.
#[inline]
pub fn set_smp_init_done() {
    CPU_LOCAL_SMP_DONE.store(true, Ordering::Release);
}

/// Enter an NMI context without consulting heap-backed CPU-local storage.
///
/// The architecture entry stub calls this before any work that may reach an
/// allocator, lock, or KCOV tracepoint. Nested NMIs are supported.
#[inline]
pub fn nmi_enter() {
    NMI_CONTEXT_COUNT
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
            count.checked_add(1)
        })
        .expect("NMI nesting counter overflow");
}

/// Leave an NMI context entered through [`nmi_enter`].
#[inline]
pub fn nmi_exit() {
    let result = NMI_CONTEXT_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
        count.checked_sub(1)
    });
    assert!(result.is_ok(), "nmi_exit called with count already 0");
}

/// Return whether any CPU is currently executing an NMI handler.
///
/// This global answer deliberately makes best-effort tracing conservative on
/// another CPU as well, which is necessary before per-CPU storage exists.
#[inline]
pub fn nmi_active() -> bool {
    NMI_CONTEXT_COUNT.load(Ordering::Acquire) > 0
}

/// Authoritative LAPIC MMIO base shared by `current_cpu_id()` and `arch::apic`.
///
/// Single runtime source of truth for the LAPIC MMIO base. Both the
/// per-CPU-id lookup in `current_cpu_id()` and `arch::apic::{lapic_read,
/// lapic_write}` read this one atomic, replacing the three previously-duplicated
/// hard-coded `0xFEE0_0000` copies (the old `apic::LAPIC_BASE` static, the
/// `current_cpu_id()` literal, and the dead `ipi::LAPIC_BASE` const). `arch::apic`
/// validates the physical aperture against IA32_APIC_BASE, then publishes its
/// permanent high-half mapping after memory initialization. Before publication,
/// early boot alone uses the identity address.
static LAPIC_MMIO_BASE: AtomicU64 = AtomicU64::new(LAPIC_MMIO_DEFAULT_BASE as u64);

/// True once the platform is operating the local APIC in x2APIC mode.
///
/// Published by `arch::apic` at LAPIC init. When set, hardware LAPIC ID reads
/// use MSR `0x802` (`IA32_X2APIC_APICID`, full 32-bit ID) instead of the xAPIC
/// MMIO window (`base + 0x20`).
static X2APIC_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Read the authoritative LAPIC MMIO base (see [`LAPIC_MMIO_BASE`]).
#[inline]
pub fn lapic_mmio_base() -> u64 {
    LAPIC_MMIO_BASE.load(Ordering::Acquire)
}

/// Publish the LAPIC MMIO base. Called by `arch::apic` at LAPIC init.
///
/// # Panics
///
/// Panics if `base` is not 4 KiB aligned (a malformed APIC base would desync the
/// register reads from the page tables).
///
/// # Safety
///
/// The complete register page must be mapped as supervisor MMIO in every kernel
/// address space that can execute a consumer. Publish before starting other CPUs.
#[inline]
pub unsafe fn set_lapic_mmio_base(base: u64) {
    assert_eq!(
        base & 0xFFF,
        0,
        "LAPIC MMIO base {:#x} must be 4 KiB aligned",
        base
    );
    LAPIC_MMIO_BASE.store(base, Ordering::Release);
}

/// Report whether the local APIC is operating in x2APIC mode.
#[inline]
pub fn x2apic_active() -> bool {
    X2APIC_ACTIVE.load(Ordering::Acquire)
}

/// Publish the x2APIC-mode flag. Called by `arch::apic` at LAPIC init.
#[inline]
pub fn set_x2apic_active(active: bool) {
    X2APIC_ACTIVE.store(active, Ordering::Release);
}

/// Marker for "no FPU owner" in per-CPU lazy FPU tracking
pub const NO_FPU_OWNER: usize = usize::MAX;

/// Coalesced per-CPU pending reschedule/housekeeping flags stored on the same
/// cache line as `PerCpuData::need_resched` so syscall return skips the indirect
/// scheduler callback with a single cache-line read when clean.
pub const SCHED_FLAG_IRQ_RESCHED: u8 = 1 << 0;
pub const SCHED_FLAG_AFFINITY_MIGRATE: u8 = 1 << 1;
pub const SCHED_FLAG_TICK_DEBT: u8 = 1 << 2;
pub const SCHED_FLAG_PENDING_PREV: u8 = 1 << 3;
pub const SCHED_FLAG_WAKE_KICK: u8 = 1 << 4;
/// Linux 6.12-style `PREEMPT_LAZY`: fair task yielded/exceeded virtual deadline
/// mid-slice; consumed promptly by voluntary `cond_resched()` safepoints and
/// syscall returns without triggering spurious eager IRQ preemption.
pub const SCHED_FLAG_LAZY_RESCHED: u8 = 1 << 5;
/// Per-CPU pending softirq bit on the same cache line as `need_resched` so
/// `syscall_return_is_idle()` detects pending softirqs on THIS CPU without
/// cross-CPU false clears or an extra cache-line load.
pub const SCHED_FLAG_SOFTIRQ_PENDING: u8 = 1 << 6;
/// Linux-style wakeup preemption pending: at least one blocked task transitioned
/// `Blocked -> Ready` on an IPC/wait-queue wakeup and should trigger targeted
/// `wait_kick::kick_published()` (local `need_resched` + remote `Reschedule` IPI)
/// at the next lock-free scheduling boundary (syscall return / deferred drain).
pub const SCHED_FLAG_WAKE_PREEMPT: u8 = 1 << 7;

/// LAPIC ID to CPU index mapping table.
///
/// Index = CPU logical index, Value = hardware LAPIC ID.
/// Used by `current_cpu_id()` to map LAPIC ID to CPU index.
#[allow(clippy::declare_interior_mutable_const)]
static LAPIC_ID_MAP: [AtomicU32; MAX_CPUS] = {
    const INIT: AtomicU32 = AtomicU32::new(0xFFFF_FFFF);
    [INIT; MAX_CPUS]
};

/// Reverse mapping for O(1) LAPIC ID to CPU index lookup.
///
/// Index = hardware LAPIC ID (0..255), Value = CPU logical index.
/// This enables fast CPU ID lookup in syscall entry without linear search.
#[allow(clippy::declare_interior_mutable_const)]
static LAPIC_ID_REVERSE_MAP: [AtomicUsize; LAPIC_ID_REVERSE_MAP_SIZE] = {
    const INIT: AtomicUsize = AtomicUsize::new(usize::MAX);
    [INIT; LAPIC_ID_REVERSE_MAP_SIZE]
};

/// Sparse reverse entries for x2APIC IDs above the byte-indexed table.
/// Each CPU can own one ID. Scanning only these IDs on a hardware lookup
/// bounds the work by MAX_CPUS without allocating from a firmware ID.
static WIDE_LAPIC_IDS: [AtomicU32; MAX_CPUS] =
    [const { AtomicU32::new(INVALID_LAPIC_ID) }; MAX_CPUS];

#[inline]
fn lapic_owner(lapic_id: u32) -> usize {
    if let Some(slot) = LAPIC_ID_REVERSE_MAP.get(lapic_id as usize) {
        return slot.load(Ordering::Acquire);
    }
    if lapic_id == INVALID_LAPIC_ID {
        return INVALID_CPU_ID;
    }
    WIDE_LAPIC_IDS
        .iter()
        .position(|id| id.load(Ordering::Acquire) == lapic_id)
        .unwrap_or(INVALID_CPU_ID)
}

/// Serializes LAPIC-ID registration so the forward and reverse maps remain a
/// bijection while AP topology is being admitted. Registration runs only
/// during BSP/AP bring-up, before ordinary interrupt traffic begins.
static CPU_ID_REGISTRATION_LOCK: Mutex<()> = Mutex::new(());

// ============================================================================
// C3 repair 2 (#90): the current CPU's id from IA32_TSC_AUX
// ============================================================================
//
// Under TCG every MMIO read takes QEMU's global lock, and the LAPIC ID read
// was the kernel's most frequent one: every per-CPU access made it. Each CPU
// now writes its logical id plus one to IA32_TSC_AUX once (`publish_identity`),
// and once every online CPU has, the lookup executes RDPID or RDTSCP instead
// (`select_identity_method`). CPUID alone decides whether the MSR is touched:
// no probe may fault. The LAPIC stays the authority: each CPU checks its value
// against the LAPIC when it publishes and on every timer tick
// (`check_identity_tick`), and a value that names no registered CPU falls back
// to the LAPIC read.

/// IA32_TSC_AUX. RDTSCP returns it in ECX, RDPID in its operand.
#[cfg(not(feature = "host_harness"))]
const IA32_TSC_AUX: u32 = 0xC000_0103;

/// Issue #109 §2.1: Fixed byte offset inside the Ring-0 `IA32_GS_BASE` per-CPU
/// record (`arch::syscall::SyscallPerCpu`) where each CPU stores its encoded
/// logical CPU ID (`cpu_id + 1`, so `0` is always invalid/fail-closed).
pub const GS_CPU_ID_OFFSET: usize = 80;

/// Issue #109 §2.1: Fixed byte offset inside the Ring-0 `IA32_GS_BASE` per-CPU
/// record where each CPU stores a direct pointer to its `&'static PerCpuData`
/// slot (`PER_CPU_DATA[cpu_id]`), enabling single-instruction `current_cpu()`.
pub const GS_PER_CPU_DATA_PTR_OFFSET: usize = 88;

/// How [`current_cpu_id`] finds the current CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum IdentityMethod {
    /// Read the LAPIC ID register and map it. The only method until
    /// [`select_identity_method`], and the fallback of the other methods.
    Lapic = 0,
    /// RDTSCP, which also reads the time-stamp counter.
    Rdtscp = 1,
    /// RDPID.
    Rdpid = 2,
    /// Issue #109 §2.1: Ring-0 `IA32_GS_BASE` direct per-CPU read (`mov gs:[80]`).
    GsBase = 3,
}

impl IdentityMethod {
    /// The name the boot line and `/proc/schedstat` print.
    pub const fn name(self) -> &'static str {
        match self {
            IdentityMethod::Lapic => "lapic",
            IdentityMethod::Rdtscp => "rdtscp",
            IdentityMethod::Rdpid => "rdpid",
            IdentityMethod::GsBase => "gsbase",
        }
    }

    const fn from_u8(value: u8) -> Self {
        match value {
            1 => IdentityMethod::Rdtscp,
            2 => IdentityMethod::Rdpid,
            3 => IdentityMethod::GsBase,
            _ => IdentityMethod::Lapic,
        }
    }
}

/// CPUID reports RDTSCP (CPUID.80000001H:EDX[27]).
const REPORTS_RDTSCP: u8 = 1 << 0;
/// CPUID reports RDPID (CPUID.(EAX=7,ECX=0):ECX[22]).
const REPORTS_RDPID: u8 = 1 << 1;

/// The method in use. It changes at most once, from `Lapic`, in
/// [`select_identity_method`], after every online CPU published and verified
/// its id. There is no CPU hotplug and no resume path; a CPU that came online
/// after the selection would have to publish before its first lookup.
static IDENTITY_METHOD: AtomicU8 = AtomicU8::new(IdentityMethod::Lapic as u8);

/// What every CPU that has published so far reports. Each CPU clears the bits
/// it lacks.
static IDENTITY_COMMON: AtomicU8 = AtomicU8::new(REPORTS_RDTSCP | REPORTS_RDPID);

/// One bit per CPU that wrote and verified its IA32_TSC_AUX.
static IDENTITY_PUBLISHED: AtomicU64 = AtomicU64::new(0);

/// Issue #109 §2.1: One bit per CPU that populated and verified its Ring-0
/// `IA32_GS_BASE` per-CPU `encoded_cpu_id` (`gs:[80]`) and `per_cpu_data_ptr`
/// (`gs:[88]`) against hardware LAPIC identity.
static GS_IDENTITY_PUBLISHED: AtomicU64 = AtomicU64::new(0);

/// Tick cross-checks made by one CPU, on a cache line of its own.
#[repr(align(64))]
struct IdentityChecks(AtomicU64);

static IDENTITY_CHECKS: [IdentityChecks; MAX_CPUS] =
    [const { IdentityChecks(AtomicU64::new(0)) }; MAX_CPUS];

/// The logical CPU an IA32_TSC_AUX value names: the value minus one. Zero,
/// and a value past `MAX_CPUS`, name none.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
const fn identity_value_cpu(value: u64) -> Option<usize> {
    if value == 0 || value > MAX_CPUS as u64 {
        None
    } else {
        Some(value as usize - 1)
    }
}

/// The CPU an IA32_TSC_AUX value names, if that CPU is registered: its two
/// LAPIC maps agree.
#[cfg_attr(feature = "host_harness", allow(dead_code))]
fn identity_value_registered_cpu(value: u64) -> Option<usize> {
    let cpu_id = identity_value_cpu(value)?;
    lapic_id_for_cpu(cpu_id).map(|_| cpu_id)
}

/// The method the CPUs allow. RDPID if every CPU reported it, else RDTSCP if
/// every CPU reported that, else the LAPIC read; and the LAPIC read unless
/// every online CPU has published.
const fn identity_method_for(common: u8, published: u64, online: u64) -> IdentityMethod {
    if online == 0 || published & online != online {
        IdentityMethod::Lapic
    } else if common & REPORTS_RDPID != 0 {
        IdentityMethod::Rdpid
    } else if common & REPORTS_RDTSCP != 0 {
        IdentityMethod::Rdtscp
    } else {
        IdentityMethod::Lapic
    }
}

/// Issue #109 §2.1: Prefer Ring-0 `GsBase` once every online CPU has published
/// and LAPIC-verified its `gs:[GS_CPU_ID_OFFSET]` and `gs:[GS_PER_CPU_DATA_PTR_OFFSET]`;
/// otherwise fall back cleanly to `RDPID` -> `RDTSCP` -> `LAPIC`.
const fn identity_method_with_gs(
    gs_published: u64,
    common: u8,
    published: u64,
    online: u64,
) -> IdentityMethod {
    if online != 0 && gs_published & online == online {
        IdentityMethod::GsBase
    } else {
        identity_method_for(common, published, online)
    }
}

/// The method [`current_cpu_id`] uses now.
#[inline]
pub fn identity_method() -> IdentityMethod {
    IdentityMethod::from_u8(IDENTITY_METHOD.load(Ordering::Acquire))
}

/// The CPUs that published their active fast-path identity (bit N = CPU N).
#[inline]
pub fn identity_published_mask() -> u64 {
    match identity_method() {
        IdentityMethod::GsBase => GS_IDENTITY_PUBLISHED.load(Ordering::Acquire),
        _ => IDENTITY_PUBLISHED.load(Ordering::Acquire),
    }
}

/// Tick cross-checks made by `cpu_id`.
#[inline]
pub fn identity_checks(cpu_id: usize) -> u64 {
    IDENTITY_CHECKS
        .get(cpu_id)
        .map_or(0, |checks| checks.0.load(Ordering::Relaxed))
}

/// Tick cross-checks made by all CPUs.
pub fn identity_checks_total() -> u64 {
    IDENTITY_CHECKS.iter().fold(0u64, |sum, checks| {
        sum.wrapping_add(checks.0.load(Ordering::Relaxed))
    })
}

/// What CPUID on this CPU reports of RDTSCP and RDPID.
#[cfg(not(feature = "host_harness"))]
#[allow(unused_unsafe)]
fn cpuid_identity_reports() -> u8 {
    use core::arch::x86_64::{__cpuid, __cpuid_count};

    let mut reports = 0;
    // SAFETY: CPUID exists on every x86-64 CPU; each leaf is read only after
    // its maximum-leaf check.
    unsafe {
        if __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ecx & (1 << 22) != 0 {
            reports |= REPORTS_RDPID;
        }
        if __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).edx & (1 << 27) != 0 {
            reports |= REPORTS_RDTSCP;
        }
    }
    reports
}

/// IA32_TSC_AUX through RDTSCP. Not `pure`: every call reads hardware (I7).
#[cfg(not(feature = "host_harness"))]
#[inline(always)]
fn read_tsc_aux_rdtscp() -> u64 {
    let aux: u32;
    // SAFETY: executed only when CPUID reported RDTSCP on this CPU
    // (`publish_identity`) or on every CPU (`select_identity_method`). It
    // writes EAX, EDX and ECX and touches no memory.
    unsafe {
        core::arch::asm!(
            "rdtscp",
            out("eax") _,
            out("edx") _,
            out("ecx") aux,
            options(nomem, nostack, preserves_flags)
        );
    }
    u64::from(aux)
}

/// IA32_TSC_AUX through RDPID. Not `pure`: every call reads hardware (I7).
#[cfg(not(feature = "host_harness"))]
#[inline(always)]
fn read_tsc_aux_rdpid() -> u64 {
    let value: u64;
    // SAFETY: executed only when CPUID reported RDPID on this CPU
    // (`publish_identity`) or on every CPU (`select_identity_method`). It
    // writes one register and touches no memory.
    unsafe {
        core::arch::asm!(
            "rdpid {}",
            out(reg) value,
            options(nomem, nostack, preserves_flags)
        );
    }
    value
}

/// Write IA32_TSC_AUX on this CPU.
///
/// # Safety
///
/// CPUID on this CPU must report RDTSCP or RDPID, so that the MSR exists.
#[cfg(not(feature = "host_harness"))]
unsafe fn write_tsc_aux(value: u64) {
    // SAFETY: the caller established that the MSR exists. WRMSR touches no
    // memory and leaves the flags alone.
    unsafe {
        core::arch::asm!(
            "wrmsr",
            in("ecx") IA32_TSC_AUX,
            in("eax") value as u32,
            in("edx") (value >> 32) as u32,
            options(nostack, preserves_flags)
        );
    }
}

/// Publish this CPU's id in IA32_TSC_AUX.
///
/// Runs on the CPU itself, after its `register_cpu_id` and with its IDT
/// loaded: on the BSP after `init_bsp`, on an AP before it reports READY.
/// A CPU whose CPUID reports neither RDTSCP nor RDPID executes no MSR
/// instruction and keeps every CPU on the LAPIC read.
///
/// # Panics
///
/// If the value does not read back through each instruction CPUID reports, or
/// if it names another CPU than this CPU's LAPIC does.
#[cfg(not(feature = "host_harness"))]
pub fn publish_identity(cpu_id: usize) {
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);
    let reports = cpuid_identity_reports();
    IDENTITY_COMMON.fetch_and(reports, Ordering::AcqRel);
    if reports == 0 {
        return;
    }

    let value = cpu_id as u64 + 1;
    // SAFETY: CPUID on this CPU reports RDTSCP or RDPID.
    unsafe { write_tsc_aux(value) };
    if reports & REPORTS_RDTSCP != 0 {
        let read = read_tsc_aux_rdtscp();
        assert_eq!(
            read, value,
            "C3 CPU identity: RDTSCP on CPU {} read {:#x} after writing {:#x}",
            cpu_id, read, value
        );
    }
    if reports & REPORTS_RDPID != 0 {
        let read = read_tsc_aux_rdpid();
        assert_eq!(
            read, value,
            "C3 CPU identity: RDPID on CPU {} read {:#x} after writing {:#x}",
            cpu_id, read, value
        );
    }

    // The LAPIC stays the authority (I8): the value must name the CPU this
    // CPU's LAPIC names.
    let by_value = identity_value_registered_cpu(value);
    let by_lapic = match lapic_cpu_lookup() {
        CurrentCpuLookup::Registered(lapic_cpu) => Some(lapic_cpu),
        CurrentCpuLookup::Unregistered(_) => None,
    };
    assert!(
        by_value.is_some() && by_value == by_lapic,
        "C3 CPU identity: CPU {} published {:#x}, which names CPU {:?}; its LAPIC names CPU {:?}",
        cpu_id,
        value,
        by_value,
        by_lapic
    );
    IDENTITY_PUBLISHED.fetch_or(1u64 << cpu_id, Ordering::AcqRel);
}

/// Issue #109 §2.1: Read this CPU's encoded logical ID (`cpu_id + 1`) directly
/// from Ring-0 `IA32_GS_BASE` (`gs:[GS_CPU_ID_OFFSET]`).
///
/// Not `pure`: the executing CPU can change if preemption occurs across calls.
#[cfg(not(feature = "host_harness"))]
#[inline(always)]
fn read_gs_encoded_cpu_id() -> u64 {
    let value: u64;
    // SAFETY: invoked only after `publish_gs_identity` verified this CPU's
    // `IA32_GS_BASE` points to `SYSCALL_PERCPU[cpu_id]` and every Ring-3->Ring-0
    // entry (SYSCALL, all normal IDT stubs, and all paranoid IST stubs) enforces
    // kernel `IA32_GS_BASE`.
    unsafe {
        core::arch::asm!(
            "mov {}, qword ptr gs:[{off}]",
            out(reg) value,
            off = const GS_CPU_ID_OFFSET,
            options(nostack, readonly, preserves_flags)
        );
    }
    value
}

/// Issue #109 §2.1: Read this CPU's cached `&'static PerCpuData` pointer directly
/// from Ring-0 `IA32_GS_BASE` (`gs:[GS_PER_CPU_DATA_PTR_OFFSET]`).
#[cfg(not(feature = "host_harness"))]
#[inline(always)]
fn read_gs_per_cpu_data_ptr() -> *const PerCpuData {
    let ptr: u64;
    // SAFETY: same GS-base invariant as `read_gs_encoded_cpu_id`; pointer was
    // written from `PER_CPU_DATA.get_cpu(cpu_id)` (immortal heap slice) and
    // verified non-null during `publish_gs_identity`.
    unsafe {
        core::arch::asm!(
            "mov {}, qword ptr gs:[{off}]",
            out(reg) ptr,
            off = const GS_PER_CPU_DATA_PTR_OFFSET,
            options(nostack, readonly, preserves_flags)
        );
    }
    ptr as *const PerCpuData
}

/// Issue #109 §2.1: Verify this CPU's Ring-0 GS-base per-CPU identity fields
/// (`gs:[GS_CPU_ID_OFFSET]` and `gs:[GS_PER_CPU_DATA_PTR_OFFSET]`) against the
/// authoritative LAPIC registration and publish this CPU as GS-ready.
///
/// Must be called on the target CPU after `register_cpu_id`, `PER_CPU_DATA`
/// initialization, and `arch::syscall::init_syscall_percpu(cpu_id)`.
#[cfg(not(feature = "host_harness"))]
pub fn publish_gs_identity(cpu_id: usize) {
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);
    let expected_val = cpu_id as u64 + 1;
    let gs_val = read_gs_encoded_cpu_id();
    assert_eq!(
        gs_val, expected_val,
        "Issue #109 §2.1: CPU {} gs:[{}] read {:#x}, expected {:#x}",
        cpu_id, GS_CPU_ID_OFFSET, gs_val, expected_val
    );

    let expected_ptr = PER_CPU_DATA
        .get_cpu(cpu_id)
        .expect("PerCpuData slot missing during GS identity publish")
        as *const PerCpuData;
    let gs_ptr = read_gs_per_cpu_data_ptr();
    assert_eq!(
        gs_ptr, expected_ptr,
        "Issue #109 §2.1: CPU {} gs:[{}] ptr {:p} != PER_CPU_DATA[{cpu_id}] {:p}",
        cpu_id, GS_PER_CPU_DATA_PTR_OFFSET, gs_ptr, expected_ptr
    );

    let by_value = identity_value_registered_cpu(gs_val);
    let by_lapic = match lapic_cpu_lookup() {
        CurrentCpuLookup::Registered(lapic_cpu) => Some(lapic_cpu),
        CurrentCpuLookup::Unregistered(_) => None,
    };
    assert!(
        by_value.is_some() && by_value == by_lapic,
        "Issue #109 §2.1: CPU {} GS identity names {:?}, LAPIC names {:?}",
        cpu_id,
        by_value,
        by_lapic
    );

    GS_IDENTITY_PUBLISHED.fetch_or(1u64 << cpu_id, Ordering::AcqRel);
}

#[cfg(feature = "host_harness")]
pub fn publish_gs_identity(cpu_id: usize) {
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);
}

/// Hosted tests have no IA32_TSC_AUX: nothing is published, so the method
/// stays `Lapic`.
#[cfg(feature = "host_harness")]
pub fn publish_identity(cpu_id: usize) {
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);
}

/// Choose how every CPU finds its id from now on, once, before SMP bring-up is
/// declared complete. Returns the method in use.
///
/// Only CPUs in the online mask count: a CPU that was rejected during
/// bring-up halts and never looks itself up. Hosted builds publish nothing,
/// so there it stays `Lapic`.
pub fn select_identity_method() -> IdentityMethod {
    let method = identity_method_with_gs(
        GS_IDENTITY_PUBLISHED.load(Ordering::Acquire),
        IDENTITY_COMMON.load(Ordering::Acquire),
        IDENTITY_PUBLISHED.load(Ordering::Acquire),
        online_cpu_mask(),
    );
    let _ = IDENTITY_METHOD.compare_exchange(
        IdentityMethod::Lapic as u8,
        method as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    let chosen = identity_method();
    if chosen == IdentityMethod::GsBase {
        clear_syscall_fast_blocker(SYSCALL_BLOCKER_NOT_GS_IDENTITY);
    }
    chosen
}

/// The timer tick's cross-check: the id the lookup gives must be the CPU the
/// LAPIC names. Counts the check.
///
/// It runs first in the timer handler, before any per-CPU access, so a wrong
/// id is found within one tick. It is not part of the lookup itself, because
/// the panic handler looks the CPU up.
///
/// # Panics
///
/// On a mismatch.
#[cfg(not(feature = "host_harness"))]
pub fn check_identity_tick() {
    if identity_method() == IdentityMethod::Lapic {
        return;
    }
    let cpu_id = current_cpu_id();
    let lapic_id = read_lapic_id_register();
    let expected = lapic_id_for_cpu(cpu_id);
    assert!(
        expected == Some(lapic_id),
        "C3 CPU identity: the lookup names CPU {} (LAPIC ID {:?}), but this CPU's LAPIC ID is {}",
        cpu_id,
        expected,
        lapic_id
    );
    IDENTITY_CHECKS[cpu_id].0.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow
}

/// Hosted tests have no LAPIC and never leave the `Lapic` method.
#[cfg(feature = "host_harness")]
pub fn check_identity_tick() {}

/// The current CPU as the LAPIC read and the registration maps give it,
/// whatever the method. `None` when it is not registered.
#[cfg(not(feature = "host_harness"))]
pub fn lapic_registered_cpu_id() -> Option<usize> {
    match lapic_cpu_lookup() {
        CurrentCpuLookup::Registered(cpu_id) => Some(cpu_id),
        CurrentCpuLookup::Unregistered(_) => None,
    }
}

/// Hosted tests have one deterministic logical CPU.
#[cfg(feature = "host_harness")]
pub fn lapic_registered_cpu_id() -> Option<usize> {
    Some(0)
}

// ============================================================================
// Per-CPU Data Structure for SMP Support (Phase E)
// ============================================================================

/// Raw task pointer used to avoid circular dependencies with the scheduler.
pub type RawTaskPtr = *mut ();

/// Depth of the per-CPU TLB shootdown queue.
///
/// This allows batching multiple TLB shootdown requests without
/// serializing on a single slot. A depth of 4 is sufficient for
/// most workloads while keeping memory overhead low.
pub const TLB_SHOOTDOWN_QUEUE_LEN: usize = 4;

/// A single TLB shootdown request stored in the per-CPU queue.
///
/// Each entry represents a pending TLB invalidation request that
/// the IPI handler will process in FIFO order.
#[repr(C)]
pub struct TlbShootdownEntry {
    /// Request generation (0 = empty/processed slot)
    pub generation: AtomicU64,
    /// Target CR3 (0 means flush regardless of CR3)
    pub cr3: AtomicU64,
    /// Page-aligned virtual start address (0 for full flush)
    pub start: AtomicU64,
    /// Length in bytes, page-aligned (0 for full flush)
    pub len: AtomicU64,
}

impl TlbShootdownEntry {
    pub const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            cr3: AtomicU64::new(0),
            start: AtomicU64::new(0),
            len: AtomicU64::new(0),
        }
    }
}

impl Default for TlbShootdownEntry {
    fn default() -> Self {
        Self::new()
    }
}

// Manual Clone impl since AtomicU64 doesn't implement Clone
impl Clone for TlbShootdownEntry {
    fn clone(&self) -> Self {
        Self {
            generation: AtomicU64::new(self.generation.load(Ordering::Relaxed)),
            cr3: AtomicU64::new(self.cr3.load(Ordering::Relaxed)),
            start: AtomicU64::new(self.start.load(Ordering::Relaxed)),
            len: AtomicU64::new(self.len.load(Ordering::Relaxed)),
        }
    }
}

/// Per-CPU mailbox for TLB shootdown IPIs (small FIFO queue).
///
/// # R72: Queue-Based Design
///
/// Instead of a single-slot mailbox that requires serialization before posting,
/// this uses a bounded ring buffer (depth 4) allowing multiple requests to be
/// queued. This reduces contention and IPI overhead for high-frequency shootdowns.
///
/// # Memory Ordering
///
/// - Requester: writes entry fields Relaxed, then publishes entry.generation with Release,
///   then updates request_gen with Release
/// - Handler: loads entry.generation with Acquire, reads fields Relaxed, acks via ack_gen Release,
///   then clears entry.generation with Release and advances head
/// - Waiter: loads ack_gen with Acquire to ensure flush completion is visible
/// Issue #109 §5: 64-byte aligned so cross-CPU TLB shootdown mailbox writes
/// (`request_gen`/`tail`/`entries`) never false-share a cache line with the
/// owning CPU's local `rcu_epoch` or `kpti_*` fields in `PerCpuData`.
#[repr(C, align(64))]
pub struct TlbShootdownMailbox {
    /// Monotonic generation number for the most recent request (for compat/fast path)
    pub request_gen: AtomicU64,
    /// Last generation this CPU has processed
    pub ack_gen: AtomicU64,
    /// Queue head (next entry to consume), wraps via modulo
    pub head: AtomicU64,
    /// Queue tail (next slot to publish), wraps via modulo
    pub tail: AtomicU64,
    /// Fixed-size ring buffer of pending shootdown requests
    pub entries: [TlbShootdownEntry; TLB_SHOOTDOWN_QUEUE_LEN],
}

impl TlbShootdownMailbox {
    pub const fn new() -> Self {
        Self {
            request_gen: AtomicU64::new(0),
            ack_gen: AtomicU64::new(0),
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            entries: [
                TlbShootdownEntry::new(),
                TlbShootdownEntry::new(),
                TlbShootdownEntry::new(),
                TlbShootdownEntry::new(),
            ],
        }
    }
}

impl Default for TlbShootdownMailbox {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-CPU data required for SMP operation.
///
/// This structure contains all per-CPU metadata needed by the scheduler,
/// interrupt handlers, and RCU subsystem. All fields use atomics for
/// safe access from interrupt handlers and cross-CPU visibility.
///
/// # Memory Layout
///
/// Fields are ordered to minimize padding and optimize cache line usage.
/// The structure is designed to fit within a single cache line (64 bytes)
/// for the core fields.
#[repr(C, align(64))]
pub struct PerCpuData {
    /// Logical CPU index in the OS scheduler (0-based)
    pub cpu_id: AtomicUsize,
    /// Local APIC ID read from hardware
    pub lapic_id: AtomicU32,
    /// Preemption disable nesting counter (non-zero = preemption disabled)
    pub preempt_count: AtomicU32,
    /// Interrupt disable nesting counter
    pub irq_count: AtomicU32,
    /// True while a bounded callback drain runs on the IRQ-return path.
    ///
    /// IRQ return temporarily enables IF after `irq_exit()` so deferred work
    /// can use its process-context locks.  It is still not an ordinary task
    /// execution point: KCOV must not attribute callback tracepoints to the
    /// interrupted task.  Keeping this bit in already-initialized per-CPU
    /// storage avoids a lazy allocation in the very path it protects.
    pub soft_progress_active: AtomicBool,
    /// Last task (PID) that owns the FPU on this CPU (NO_FPU_OWNER if none).
    ///
    /// Used for lazy FPU save/restore: when a #NM exception fires, we save
    /// the previous owner's state before restoring the new owner's state.
    pub fpu_owner: AtomicUsize,
    /// Set by scheduler/interrupts to trigger a reschedule
    pub need_resched: AtomicBool,
    /// Coalesced per-CPU pending reschedule/housekeeping flags (same cache line
    /// as `need_resched`) so syscall return skips `RESCHED_CB` when zero.
    pub sched_pending_flags: AtomicU8,
    /// Per-CPU periodic timer tick deferred-work flag (replaces the global
    /// `DEFERRED_BIT_PERIODIC_TICK` write in `on_scheduler_tick()` so 1 kHz
    /// ticks never bounce a global cache line across CPUs).
    pub periodic_tick_pending: AtomicBool,
    /// Per-CPU flag indicating that the task currently running on THIS CPU
    /// carries a `PtraceRipRflags::Syscall` overlay requiring `IRETQ` instead
    /// of `SYSRETQ` on syscall exit (replaces the global IRETQ blocker counter
    /// so ptrace/sigreturn on one CPU never slows down other CPUs).
    pub syscall_iretq_pending: AtomicBool,
    /// Per-CPU thread-group slow-event sequence bucket (`0..TG_SLOW_EVENT_SLOTS`,
    /// or `TG_SLOW_EVENT_SLOT_NONE` when idle/unbound), updated on context switch
    /// so task/group-local mutations only invalidate this thread group's slot.
    pub tg_slow_event_slot: AtomicU16,
    /// Explicit padding before 8-byte aligned `current_task` (0 bytes added to
    /// `PerCpuData`: fits entirely in the prior implicit padding before offset 40).
    _pad: [u8; 2],
    /// Currently running task (raw pointer to avoid scheduler dependency)
    pub current_task: AtomicPtr<()>,
    /// Top of the privilege 0 kernel stack
    pub kernel_stack_top: AtomicUsize,
    /// Top of the interrupt stack (IST1)
    pub irq_stack_top: AtomicUsize,
    /// Top of the syscall entry stack
    pub syscall_stack_top: AtomicUsize,
    /// Epoch counter for RCU/quiescent state tracking
    pub rcu_epoch: AtomicU64,
    /// Per-CPU TLB shootdown mailbox for cross-CPU invalidation
    pub tlb_mailbox: TlbShootdownMailbox,
    // ---- KPTI per-CPU context ----
    /// Seqlock sequence counter for KPTI context consistency.
    /// Even = no write in progress; odd = write in progress.
    pub kpti_seq: AtomicU64,
    /// KPTI user-mode CR3 value for this CPU's current process.
    pub kpti_user_cr3: AtomicU64,
    /// KPTI kernel-mode CR3 value for this CPU's current process.
    pub kpti_kernel_cr3: AtomicU64,
    /// KPTI PCID value for this CPU's current process.
    pub kpti_pcid: AtomicU64,
}

// Safety: PerCpuData uses only atomics, so it's Send+Sync
unsafe impl Send for PerCpuData {}
unsafe impl Sync for PerCpuData {}

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(TG_SLOW_EVENT_SLOTS.is_power_of_two());
    assert!(core::mem::size_of::<PerCpuData>() == 384);
    assert!(core::mem::align_of::<PerCpuData>() == 64);
    assert!(core::mem::offset_of!(PerCpuData, need_resched) == 32);
    assert!(core::mem::offset_of!(PerCpuData, sched_pending_flags) == 33);
    assert!(core::mem::offset_of!(PerCpuData, periodic_tick_pending) == 34);
    assert!(core::mem::offset_of!(PerCpuData, syscall_iretq_pending) == 35);
    assert!(core::mem::offset_of!(PerCpuData, tg_slow_event_slot) == 36);
    assert!(core::mem::offset_of!(PerCpuData, current_task) == 40);
};

impl Default for PerCpuData {
    fn default() -> Self {
        Self::new()
    }
}

impl PerCpuData {
    /// Construct a zeroed per-CPU record.
    pub const fn new() -> Self {
        Self {
            cpu_id: AtomicUsize::new(0),
            lapic_id: AtomicU32::new(0),
            preempt_count: AtomicU32::new(0),
            irq_count: AtomicU32::new(0),
            soft_progress_active: AtomicBool::new(false),
            fpu_owner: AtomicUsize::new(NO_FPU_OWNER),
            need_resched: AtomicBool::new(false),
            sched_pending_flags: AtomicU8::new(0),
            periodic_tick_pending: AtomicBool::new(false),
            syscall_iretq_pending: AtomicBool::new(false),
            tg_slow_event_slot: AtomicU16::new(TG_SLOW_EVENT_SLOT_NONE),
            _pad: [0; 2],
            current_task: AtomicPtr::new(null_mut()),
            kernel_stack_top: AtomicUsize::new(0),
            irq_stack_top: AtomicUsize::new(0),
            syscall_stack_top: AtomicUsize::new(0),
            rcu_epoch: AtomicU64::new(0),
            tlb_mailbox: TlbShootdownMailbox::new(),
            kpti_seq: AtomicU64::new(0),
            kpti_user_cr3: AtomicU64::new(0),
            kpti_kernel_cr3: AtomicU64::new(0),
            kpti_pcid: AtomicU64::new(0),
        }
    }

    /// Initialize this CPU slot with identity and stack metadata.
    ///
    /// # Arguments
    ///
    /// * `cpu_id` - Logical CPU index (0 = BSP, 1+ = APs)
    /// * `lapic_id` - Hardware Local APIC ID
    /// * `kernel_stack_top` - Top of kernel privilege stack
    /// * `irq_stack_top` - Top of interrupt stack (IST1)
    /// * `syscall_stack_top` - Top of syscall entry stack
    pub fn init(
        &self,
        cpu_id: usize,
        lapic_id: u32,
        kernel_stack_top: usize,
        irq_stack_top: usize,
        syscall_stack_top: usize,
    ) {
        self.cpu_id.store(cpu_id, Ordering::Relaxed);
        self.lapic_id.store(lapic_id, Ordering::Relaxed);
        self.current_task.store(null_mut(), Ordering::Relaxed);
        self.need_resched.store(false, Ordering::Relaxed);
        self.periodic_tick_pending.store(false, Ordering::Relaxed);
        self.syscall_iretq_pending.store(false, Ordering::Relaxed);
        self.tg_slow_event_slot
            .store(TG_SLOW_EVENT_SLOT_NONE, Ordering::Relaxed);
        self.kernel_stack_top
            .store(kernel_stack_top, Ordering::Relaxed);
        self.irq_stack_top.store(irq_stack_top, Ordering::Relaxed);
        self.syscall_stack_top
            .store(syscall_stack_top, Ordering::Relaxed);
        self.preempt_count.store(0, Ordering::Relaxed);
        self.irq_count.store(0, Ordering::Relaxed);
        self.soft_progress_active.store(false, Ordering::Relaxed);
        self.fpu_owner.store(NO_FPU_OWNER, Ordering::Relaxed);
        self.rcu_epoch.store(0, Ordering::Relaxed);
    }

    /// Increment a strictly CPU-private `AtomicU32` counter without a `lock`
    /// prefix on bare-metal x86_64.
    ///
    /// A single non-locked `add dword ptr [ptr], 1` instruction is indivisible
    /// with respect to interrupts on the same CPU. Nilix never preemptively
    /// migrates a task mid-instruction from an IRQ, and any intervening IRQ
    /// balances its own updates before `IRETQ`, so reading the counter
    /// immediately afterward yields the exact post-increment value.
    #[inline]
    fn local_inc_u32(counter: &AtomicU32) -> u32 {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "none",
            not(feature = "host_harness")
        ))]
        {
            // SAFETY: `counter` points to this CPU's own `PerCpuData` slot,
            // which has no remote writers after bring-up; a single non-locked
            // memory-add instruction is atomic wrt same-CPU interrupts while
            // remaining visible to remote atomic loads on x86_64 TSO.
            unsafe {
                core::arch::asm!(
                    "add dword ptr [{ptr}], 1",
                    ptr = in(reg) counter.as_ptr(),
                    options(nostack),
                );
            }
            counter.load(Ordering::Relaxed)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "none",
            not(feature = "host_harness")
        )))]
        {
            // lint-fetch-add: allow (hosted fallback for CPU-private counter)
            counter.fetch_add(1, Ordering::Release) + 1
        }
    }

    /// Decrement a strictly CPU-private `AtomicU32` counter without a `lock`
    /// prefix on bare-metal x86_64, panicking if the counter was already 0.
    #[inline]
    fn local_dec_u32(counter: &AtomicU32, underflow_msg: &'static str) -> u32 {
        #[cfg(all(
            target_arch = "x86_64",
            target_os = "none",
            not(feature = "host_harness")
        ))]
        {
            let old = counter.load(Ordering::Relaxed);
            assert!(old > 0, "{}", underflow_msg);
            // SAFETY: See `local_inc_u32`. Any intervening IRQ balances its
            // own updates before IRETQ, so the slot still equals `old` when
            // `sub dword ptr [ptr], 1` executes atomically wrt same-CPU IRQs.
            unsafe {
                core::arch::asm!(
                    "sub dword ptr [{ptr}], 1",
                    ptr = in(reg) counter.as_ptr(),
                    options(nostack),
                );
            }
            old - 1
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_os = "none",
            not(feature = "host_harness")
        )))]
        {
            let old = counter.fetch_sub(1, Ordering::AcqRel);
            assert!(old > 0, "{}", underflow_msg);
            old - 1
        }
    }

    /// Disable preemption on this CPU.
    ///
    /// Returns the new preemption count. Preemption is disabled when count > 0.
    #[inline]
    pub fn preempt_disable(&self) -> u32 {
        let count = Self::local_inc_u32(&self.preempt_count);
        // Prevent the compiler from hoisting per-CPU critical-section accesses
        // above the preemption-disable increment.
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        count
    }

    /// Enable preemption on this CPU.
    ///
    /// Returns the new preemption count. Panics if count would go negative.
    #[inline]
    pub fn preempt_enable(&self) -> u32 {
        // Prevent the compiler from sinking per-CPU critical-section accesses
        // below the preemption-enable decrement.
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        Self::local_dec_u32(
            &self.preempt_count,
            "preempt_enable called with count already 0",
        )
    }

    /// Check if preemption is enabled on this CPU.
    #[inline]
    pub fn preemptible(&self) -> bool {
        self.preempt_count.load(Ordering::Relaxed) == 0
            && self.irq_count.load(Ordering::Relaxed) == 0
    }

    /// Enter an IRQ handler context.
    #[inline]
    pub fn irq_enter(&self) {
        let _ = Self::local_inc_u32(&self.irq_count);
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }

    /// Exit an IRQ handler context.
    #[inline]
    pub fn irq_exit(&self) {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        let _ = Self::local_dec_u32(&self.irq_count, "irq_exit called with count already 0");
    }

    /// Check if we're currently in an IRQ handler.
    #[inline]
    pub fn in_irq(&self) -> bool {
        self.irq_count.load(Ordering::Relaxed) > 0
    }

    /// Return whether this CPU is executing the bounded IRQ-return soft drain.
    #[inline]
    pub fn in_soft_progress(&self) -> bool {
        self.soft_progress_active.load(Ordering::Acquire)
    }

    /// Enter the IRQ-return soft-progress context exactly once while pinning
    /// preemption to `self` so the task cannot migrate off this CPU while
    /// `soft_progress_active` is armed.
    ///
    /// The guard is non-blocking and allocation-free.  A nested attempt is
    /// rejected so a callback cannot recursively re-enter the drain while its
    /// caller's task attribution is still ambiguous.
    #[inline]
    pub fn try_enter_soft_progress(&'static self) -> Option<SoftProgressGuard> {
        self.preempt_disable();
        if !PER_CPU_DATA
            .get_cpu(current_cpu_id())
            .is_some_and(|cur| core::ptr::eq(cur, self))
        {
            self.preempt_enable();
            return None;
        }
        if self
            .soft_progress_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.preempt_enable();
            return None;
        }
        Some(SoftProgressGuard {
            per_cpu: self,
            _not_send: core::marker::PhantomData,
        })
    }

    /// Mark that a reschedule is needed on this CPU.
    #[inline]
    pub fn set_need_resched(&self) {
        self.need_resched.store(true, Ordering::Release);
    }

    /// Clear and return the need_resched flag.
    #[inline]
    pub fn clear_need_resched(&self) -> bool {
        self.need_resched.swap(false, Ordering::AcqRel)
    }

    /// Arm lazy preemption (`PREEMPT_LAZY`) on this CPU without asserting eager
    /// IRQ preemption; consumed at voluntary `cond_resched()` safepoints and
    /// syscall returns.
    #[inline]
    pub fn set_need_resched_lazy(&self) {
        self.set_sched_pending_flag(SCHED_FLAG_LAZY_RESCHED);
    }

    /// Check whether lazy preemption (`PREEMPT_LAZY`) is pending on this CPU.
    #[inline]
    pub fn need_resched_lazy(&self) -> bool {
        (self.sched_pending_flags.load(Ordering::Relaxed) & SCHED_FLAG_LAZY_RESCHED) != 0
    }

    /// Clear and return whether lazy preemption (`PREEMPT_LAZY`) was pending.
    #[inline]
    pub fn clear_need_resched_lazy(&self) -> bool {
        (self
            .sched_pending_flags
            .fetch_and(!SCHED_FLAG_LAZY_RESCHED, Ordering::AcqRel)
            & SCHED_FLAG_LAZY_RESCHED)
            != 0
    }

    /// Mark one coalesced per-CPU pending reschedule/housekeeping bit.
    #[inline]
    pub fn set_sched_pending_flag(&self, bit: u8) {
        self.sched_pending_flags.fetch_or(bit, Ordering::SeqCst);
    }

    /// Clear one coalesced per-CPU pending reschedule/housekeeping bit.
    #[inline]
    pub fn clear_sched_pending_flag(&self, bit: u8) {
        self.sched_pending_flags.fetch_and(!bit, Ordering::SeqCst);
    }

    /// Arm this CPU's periodic timer tick deferred-work flag without touching
    /// global `GLOBAL_SYSCALL_BLOCKERS`.
    #[inline(always)]
    pub fn set_periodic_tick_pending(&self) {
        if !self.periodic_tick_pending.load(Ordering::Relaxed) {
            self.periodic_tick_pending.store(true, Ordering::Release);
        }
    }

    /// Check whether this CPU has a pending periodic timer tick drain.
    #[inline(always)]
    pub fn has_periodic_tick_pending(&self) -> bool {
        self.periodic_tick_pending.load(Ordering::Acquire)
    }

    /// Atomically consume this CPU's pending periodic timer tick flag.
    #[inline(always)]
    pub fn take_periodic_tick_pending(&self) -> bool {
        if !self.periodic_tick_pending.load(Ordering::Acquire) {
            return false;
        }
        self.periodic_tick_pending.swap(false, Ordering::AcqRel)
    }

    /// Update whether the task currently executing on this CPU requires an
    /// `IRETQ` syscall exit overlay.
    #[inline(always)]
    pub fn set_syscall_iretq_pending(&self, pending: bool) {
        if self.syscall_iretq_pending.load(Ordering::Relaxed) != pending {
            self.syscall_iretq_pending.store(pending, Ordering::Release);
        }
    }

    /// Check whether the task currently executing on this CPU requires an
    /// `IRETQ` syscall exit overlay.
    #[inline(always)]
    pub fn has_syscall_iretq_pending(&self) -> bool {
        self.syscall_iretq_pending.load(Ordering::Acquire)
    }

    /// Bind this CPU's active thread-group slow-event sequence slot.
    #[inline(always)]
    pub fn set_tg_slow_event_slot(&self, slot: u16) {
        if self.tg_slow_event_slot.load(Ordering::Relaxed) != slot {
            self.tg_slow_event_slot.store(slot, Ordering::Release);
        }
    }

    /// Return this CPU's bound thread-group slow-event sequence slot (or
    /// `TG_SLOW_EVENT_SLOT_NONE` when idle/unbound).
    #[inline(always)]
    pub fn tg_slow_event_slot(&self) -> u16 {
        self.tg_slow_event_slot.load(Ordering::Acquire)
    }

    /// Get the current task pointer.
    #[inline]
    pub fn get_current_task(&self) -> RawTaskPtr {
        self.current_task.load(Ordering::Acquire)
    }

    /// Set the current task pointer.
    ///
    /// # Safety
    ///
    /// Caller must ensure the task pointer is valid for the duration it's set.
    #[inline]
    pub unsafe fn set_current_task(&self, task: RawTaskPtr) {
        self.current_task.store(task, Ordering::Release);
    }

    /// Get the FPU owner (PID) on this CPU.
    ///
    /// Returns NO_FPU_OWNER if no process owns the FPU state on this CPU.
    #[inline]
    pub fn get_fpu_owner(&self) -> usize {
        self.fpu_owner.load(Ordering::Acquire)
    }

    /// Set the FPU owner on this CPU.
    ///
    /// Called by the #NM handler after restoring a process's FPU state.
    #[inline]
    pub fn set_fpu_owner(&self, pid: usize) {
        self.fpu_owner.store(pid, Ordering::Release);
    }

    /// Clear the FPU owner if it matches the given PID.
    ///
    /// Called when a process exits to prevent #NM from trying to save
    /// state to freed memory. Uses compare-exchange to handle races.
    ///
    /// # Returns
    ///
    /// `true` if the owner was cleared, `false` if it was already different.
    #[inline]
    pub fn clear_fpu_owner_if(&self, pid: usize) -> bool {
        if self.fpu_owner.load(Ordering::Acquire) != pid {
            return false;
        }
        self.fpu_owner
            .compare_exchange(pid, NO_FPU_OWNER, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }

    /// Access this CPU's TLB shootdown mailbox.
    ///
    /// Used by both the requesting CPU (to set up shootdown request) and
    /// the IPI handler (to read request and write ACK).
    #[inline]
    pub fn tlb_mailbox(&self) -> &TlbShootdownMailbox {
        &self.tlb_mailbox
    }
}

/// Issue #109 §5: 64-byte cache-line wrapper for per-CPU slots.
///
/// Keeps adjacent CPUs' `CpuLocal<T>` slots, such as the RCU reader counts,
/// on separate cache lines to avoid false sharing.
#[repr(align(64))]
struct CacheAligned<T>(T);

/// Per-CPU storage wrapper
///
/// Stores one instance of T per CPU, lazily initialized on first access.
/// Interrupt users must force initialization before enabling interrupts and use
/// T's normal synchronization for shared mutable state.
///
/// First access allocates all `MAX_CPUS` slots infallibly. Each initializer
/// still returns one `T` by value, which must fit on the caller's stack.
/// Prefer a const-initialized static array for large, fixed-size IRQ buffers.
pub struct CpuLocal<T> {
    /// Initialization function for each CPU's slot
    init: fn() -> T,
    /// Per-CPU slots, cache-line isolated, heap-allocated and initialized lazily via Once
    slots: Once<Box<[CacheAligned<T>]>>,
}

impl<T> CpuLocal<T> {
    /// Create a new per-CPU storage with the given initializer
    ///
    /// The initializer is called once per CPU slot on first access.
    pub const fn new(init: fn() -> T) -> Self {
        Self {
            init,
            slots: Once::new(),
        }
    }

    /// Get or initialize the slots array.
    ///
    /// Initialize one slot at a time to avoid a stack temporary of `[T; MAX_CPUS]`.
    fn get_slots(&self) -> &[CacheAligned<T>] {
        self.slots.call_once(|| {
            // Vec owns every initialized T, including during a panic.
            // Once publishes only the completed slice. Automatic Send/Sync bounds
            // and owner-scoped borrows enforce ordinary shared-reference rules.
            let mut slots = Vec::with_capacity(MAX_CPUS);
            for _ in 0..MAX_CPUS {
                slots.push(CacheAligned((self.init)()));
            }
            slots.into_boxed_slice()
        })
    }

    /// Force-initialize the backing heap allocation in non-IRQ context.
    ///
    /// `CpuLocal` lazily heap-allocates via `Once::call_once()`.
    /// If the first access occurs in IRQ context while another code path holds
    /// the heap allocator lock, the IRQ handler deadlocks. Call this during
    /// BSP/AP init before enabling interrupts.
    #[inline]
    pub fn force_init(&self) {
        let _ = self.get_slots();
    }

    /// Access the current CPU's slot immutably
    ///
    /// This selects a slot, without pinning execution or granting exclusivity.
    /// Mutations through shared references use T's atomics or locks.
    #[inline]
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        let id = current_cpu_id();
        // Hard bound check to prevent UB with non-zero-based APIC IDs
        assert!(
            id < MAX_CPUS,
            "CPU ID {} out of range (max {})",
            id,
            MAX_CPUS
        );
        let slot = self
            .get_cpu(id)
            .expect("CPU slot missing after bounds check");
        f(slot)
    }

    /// Access a specific CPU's slot immutably.
    ///
    /// Used for cross-CPU operations like TLB shootdown where we need to
    /// access another CPU's mailbox.
    ///
    /// Cross-thread access follows T's automatic Send/Sync requirements.
    ///
    /// # Returns
    ///
    /// None if cpu_id is out of range (>= MAX_CPUS).
    #[inline]
    pub fn with_cpu<R>(&self, cpu_id: usize, f: impl FnOnce(&T) -> R) -> Option<R> {
        if cpu_id >= MAX_CPUS {
            return None;
        }

        self.get_cpu(cpu_id).map(f)
    }

    /// Borrow a specific CPU's slot for no longer than this storage owner lives.
    /// Static owners naturally provide static borrows; local owners cannot escape.
    ///
    /// ```compile_fail
    /// use cpu_local::CpuLocal;
    /// let dangling = {
    ///     let local = CpuLocal::new(|| 42usize);
    ///     local.get_cpu(0).unwrap()
    /// };
    /// assert_eq!(*dangling, 42);
    /// ```
    ///
    /// Cross-thread access follows T's automatic Send/Sync requirements.
    ///
    /// # Returns
    ///
    /// None if cpu_id is out of range (>= MAX_CPUS).
    #[inline]
    pub fn get_cpu(&self, cpu_id: usize) -> Option<&T> {
        if cpu_id >= MAX_CPUS {
            return None;
        }

        self.get_slots().get(cpu_id).map(|slot| &slot.0)
    }
}

/// Get the current CPU ID
///
/// # R67-8 FIX: O(1) Lookup
///
/// Uses a reverse mapping table (LAPIC ID → CPU index) for constant-time lookup.
/// This is critical for syscall entry performance where the CPU ID must be
/// determined very early without a stack.
///
/// # Implementation
///
/// 1. After SMP bring-up, if every CPU published its id (C3 repair 2): read
///    IA32_TSC_AUX with RDPID or RDTSCP, and accept the CPU it names if that
///    CPU is registered. No MMIO.
/// 2. Otherwise read the hardware LAPIC ID using MMIO or the x2APIC MSR.
/// 3. Direct reverse lookup for byte IDs, bounded scan for wider x2APIC IDs.
/// 4. Fallback to CPU 0 only during early boot (before registration)
///
/// # Panics
///
/// Once SMP bring-up is complete, an unregistered CPU panics in every build:
/// falling back to CPU 0 would alias its per-CPU slots.
#[inline]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
pub fn current_cpu_id() -> usize {
    current_cpu_id_impl()
}

/// Resolve the current CPU only when its LAPIC ID has an explicit logical-CPU
/// registration.
///
/// Unlike [`current_cpu_id`], this never applies the early-boot CPU-0 fallback.
/// Best-effort facilities such as KCOV use it to fail closed rather than
/// attributing work from a not-yet-admitted AP to the BSP's per-CPU state.
#[inline]
pub fn try_current_registered_cpu_id() -> Option<usize> {
    #[cfg(feature = "host_harness")]
    {
        Some(0)
    }

    #[cfg(not(feature = "host_harness"))]
    {
        match current_cpu_lookup() {
            CurrentCpuLookup::Registered(cpu_id) => Some(cpu_id),
            CurrentCpuLookup::Unregistered(_) => None,
        }
    }
}

/// Hosted tests have one deterministic logical CPU and no LAPIC MMIO mapping.
///
/// hosted-verification fix: keep hardware discovery entirely out of the
/// hosted execution path. This is feature-gated rather than target-gated so an
/// accidental non-kernel target never silently changes production semantics.
#[cfg(feature = "host_harness")]
#[inline]
fn current_cpu_id_impl() -> usize {
    0
}

/// Result of a hardware LAPIC-to-logical-CPU lookup.
#[cfg(not(feature = "host_harness"))]
enum CurrentCpuLookup {
    Registered(usize),
    Unregistered(u32),
}

/// Verify that a reverse-map candidate still agrees with the authoritative
/// logical-CPU-to-LAPIC map.
///
/// A reverse entry alone is not a registration proof: firmware or a buggy
/// re-registration could otherwise leave a stale entry that aliases KCOV (and
/// other per-CPU state) to an unrelated online CPU.
#[cfg_attr(all(feature = "host_harness", not(test)), allow(dead_code))]
#[inline]
fn registered_cpu_mapping_matches(cpu_id: usize, lapic_id: u32) -> bool {
    cpu_id < MAX_CPUS && LAPIC_ID_MAP[cpu_id].load(Ordering::Acquire) == lapic_id
}

/// Production CPU identification through the registered LAPIC-to-logical map.
#[cfg(not(feature = "host_harness"))]
#[inline]
fn current_cpu_lookup() -> CurrentCpuLookup {
    // Issue #109 §2.1: single-instruction Ring-0 GS-base fast path once every
    // online CPU has published and LAPIC-verified its GS per-CPU record.
    // Falls through to LAPIC on an invalid/zero encoding (fail-closed).
    match identity_method() {
        IdentityMethod::GsBase => {
            if let Some(cpu_id) = identity_value_cpu(read_gs_encoded_cpu_id()) {
                return CurrentCpuLookup::Registered(cpu_id);
            }
        }
        IdentityMethod::Rdpid => {
            if let Some(cpu_id) = identity_value_registered_cpu(read_tsc_aux_rdpid()) {
                return CurrentCpuLookup::Registered(cpu_id);
            }
        }
        IdentityMethod::Rdtscp => {
            if let Some(cpu_id) = identity_value_registered_cpu(read_tsc_aux_rdtscp()) {
                return CurrentCpuLookup::Registered(cpu_id);
            }
        }
        IdentityMethod::Lapic => {}
    }

    lapic_cpu_lookup()
}

/// The LAPIC ID register of this CPU.
#[cfg(not(feature = "host_harness"))]
#[inline]
fn read_lapic_id_register() -> u32 {
    if X2APIC_ACTIVE.load(Ordering::Acquire) {
        // x2APIC mode: IA32_X2APIC_APICID (MSR 0x802) returns the full 32-bit
        // APIC ID directly in EAX (no shift). Avoids xAPIC MMIO completely and
        // is hardware-accelerated by KVM APICv.
        let low: u32;
        let _high: u32;
        unsafe {
            core::arch::asm!(
                "rdmsr",
                in("ecx") 0x802u32,
                out("eax") low,
                out("edx") _high,
                options(nomem, nostack, preserves_flags)
            );
        }
        return low;
    }

    // read the LAPIC ID register (offset 0x20, bits 31:24) through the
    // single authoritative MMIO base shared with `arch::apic::lapic_read`, not a
    // hard-coded `0xFEE0_0020` literal. After memory initialization this is a
    // supervisor high-half alias inherited by every process's kernel CR3.
    unsafe {
        let id_reg = (lapic_mmio_base() as usize + 0x20) as *const u32;
        core::ptr::read_volatile(id_reg) >> 24
    }
}

/// CPU identification through the LAPIC ID register and the registered
/// LAPIC-to-logical map, whatever the identity method.
#[cfg(not(feature = "host_harness"))]
#[inline]
fn lapic_cpu_lookup() -> CurrentCpuLookup {
    let apic_id = read_lapic_id_register();

    let cpu_idx = lapic_owner(apic_id);

    // A valid reverse entry must also agree with the forward map.
    // This rejects stale/reassigned LAPIC mappings instead of aliasing their
    // per-CPU KCOV state to a currently online logical slot.
    if registered_cpu_mapping_matches(cpu_idx, apic_id) {
        return CurrentCpuLookup::Registered(cpu_idx);
    }

    CurrentCpuLookup::Unregistered(apic_id)
}

/// Cold fallback for `current_cpu_id()` before `GsBase` identity is active or
/// when `gs:[GS_CPU_ID_OFFSET]` fails closed. Outlined so hot callers only
/// inline the 4-instruction `GsBase` fast path without spilling registers for
/// `rdpid`/`rdtscp`/`rdmsr`/panic formatting.
#[cfg(not(feature = "host_harness"))]
#[cold]
#[inline(never)]
#[cfg_attr(target_os = "none", link_section = ".noprobe.text")]
fn current_cpu_id_slow() -> usize {
    match current_cpu_lookup() {
        CurrentCpuLookup::Registered(cpu_id) => cpu_id,
        CurrentCpuLookup::Unregistered(apic_id) => {
            // After SMP init, an unregistered LAPIC ID is a critical bug
            // that would silently alias CPU 0's per-CPU data. Panic immediately.
            if CPU_LOCAL_SMP_DONE.load(Ordering::Acquire) {
                panic!(
                    "current_cpu_id: LAPIC ID {} not registered after SMP init complete",
                    apic_id
                );
            }

            // Fallback to CPU 0 - only safe during early boot before registration.
            0
        }
    }
}

/// Pure inline `GsBase` CPU-ID lookup with ZERO cold function calls.
///
/// Used by Tier-0 syscall dispatch so LLVM can emit a zero-spill, zero-frame
/// leaf fast path and tail-call into Tier-1/full dispatch on any miss.
#[inline(always)]
pub fn try_current_cpu_id_gs_fast() -> Option<usize> {
    #[cfg(not(feature = "host_harness"))]
    {
        if identity_method() == IdentityMethod::GsBase {
            return identity_value_cpu(read_gs_encoded_cpu_id());
        }
        None
    }
    #[cfg(feature = "host_harness")]
    {
        Some(0)
    }
}

/// Pure inline `GsBase` `&'static PerCpuData` lookup with ZERO cold function calls.
#[inline(always)]
pub fn try_current_cpu_gs_fast() -> Option<&'static PerCpuData> {
    #[cfg(not(feature = "host_harness"))]
    {
        if identity_method() == IdentityMethod::GsBase {
            let ptr = read_gs_per_cpu_data_ptr();
            if !ptr.is_null() {
                // SAFETY: `publish_gs_identity` verified `gs:[GS_PER_CPU_DATA_PTR_OFFSET]`
                // equals `PER_CPU_DATA.get_cpu(cpu_id)` (immortal heap-allocated slot).
                return Some(unsafe { &*ptr });
            }
        }
        None
    }
    #[cfg(feature = "host_harness")]
    {
        PER_CPU_DATA.get_cpu(0)
    }
}

/// Pure inline `GsBase` `(cpu_id, &'static PerCpuData)` lookup for callers that
/// have already verified `SYSCALL_BLOCKER_NOT_GS_IDENTITY == 0` (so `GsBase`
/// identity is guaranteed active without re-loading `IDENTITY_METHOD`).
///
/// # Safety
///
/// The caller must ensure `IdentityMethod::GsBase` is already active on this
/// CPU (e.g. `SYSCALL_BLOCKER_NOT_GS_IDENTITY == 0`), so `gs:[GS_PER_CPU_DATA_PTR_OFFSET]`
/// holds a valid immortal `&'static PerCpuData` pointer (or null).
///
/// Derives `cpu_id` from the single loaded `PerCpuData` slot so the returned
/// `(cpu_id, per_cpu)` pair can never tear across preemption/migration.
#[inline(always)]
pub unsafe fn try_current_cpu_id_and_data_gs_unchecked() -> Option<(usize, &'static PerCpuData)> {
    #[cfg(not(feature = "host_harness"))]
    {
        let ptr = read_gs_per_cpu_data_ptr();
        if !ptr.is_null() {
            // SAFETY: Caller guarantees `IdentityMethod::GsBase` is active and
            // `publish_gs_identity` published a valid immortal `PER_CPU_DATA` pointer.
            let per_cpu = unsafe { &*ptr };
            let cpu = per_cpu.cpu_id.load(Ordering::Relaxed);
            if cpu < MAX_CPUS {
                return Some((cpu, per_cpu));
            }
        }
        None
    }
    #[cfg(feature = "host_harness")]
    {
        Some((0, PER_CPU_DATA.get_cpu(0)?))
    }
}

/// Bitmask constants packed into `GLOBAL_SYSCALL_BLOCKERS`:
/// - Bits `0..31`: `DEFERRED_WORK_BITS` (bit 31 = `DEFERRED_BIT_NOT_READY`)
/// - Bit `32`: `SYSCALL_BLOCKER_NOT_GS_IDENTITY` (1 until `IdentityMethod::GsBase` active)
/// - Bit `33`: `SYSCALL_BLOCKER_LSM_NON_PERMISSIVE` (1 unless LSM is `PermissivePolicy`)
/// - Bit `34`: `SYSCALL_BLOCKER_AUDIT_ALL` (1 when `SyscallAuditMode::All`)
/// - Bit `35`: `SYSCALL_BLOCKER_PORT_UNCHARGE` (1 when deferred port uncharges pending)
///
/// Periodic timer ticks and `PtraceRipRflags::Syscall` IRETQ overlays live in
/// per-CPU `PerCpuData` fields on each CPU's own cache line so neither 1 kHz
/// ticks nor ptrace/sigreturn on one CPU can dirty this global line.
pub const SYSCALL_BLOCKER_DEFERRED_MASK: u64 = 0xFFFF_FFFF;
pub const SYSCALL_BLOCKER_DEFERRED_NOT_READY: u64 = 1u64 << 31;
pub const SYSCALL_BLOCKER_NOT_GS_IDENTITY: u64 = 1u64 << 32;
pub const SYSCALL_BLOCKER_LSM_NON_PERMISSIVE: u64 = 1u64 << 33;
pub const SYSCALL_BLOCKER_AUDIT_ALL: u64 = 1u64 << 34;
pub const SYSCALL_BLOCKER_PORT_UNCHARGE: u64 = 1u64 << 35;
pub const SYSCALL_BLOCKER_ENTRY_MASK: u64 = SYSCALL_BLOCKER_NOT_GS_IDENTITY
    | SYSCALL_BLOCKER_LSM_NON_PERMISSIVE
    | SYSCALL_BLOCKER_AUDIT_ALL;

/// Sentinel value for `PerCpuData::tg_slow_event_slot` when idle or unbound.
pub const TG_SLOW_EVENT_SLOT_NONE: u16 = u16::MAX;

/// Number of cache-line-isolated per-thread-group slow-event sequence buckets.
/// Each thread group hashes `(tg_id & (TG_SLOW_EVENT_SLOTS - 1))` to one of
/// 1024 64-byte cache lines so high-frequency tenant-local mutations (`brk`,
/// `sigprocmask`, `ppoll`, `setrlimit`, signals, job control) avoid
/// invalidating foreign tenants except on rare modulo-1024 bucket collisions
/// (which conservatively cause extra invalidations without losing correctness).
/// Less frequent global transitions (such as shared credential mutations,
/// ptrace attach/detach, and namespace/policy updates) continue to advance
/// `GLOBAL_SYSCALL_SLOW_EVENT_SEQ`.
pub const TG_SLOW_EVENT_SLOTS: usize = 1024;

#[cfg(not(feature = "host_harness"))]
const INITIAL_SYSCALL_BLOCKERS: u64 = SYSCALL_BLOCKER_DEFERRED_NOT_READY
    | SYSCALL_BLOCKER_NOT_GS_IDENTITY
    | SYSCALL_BLOCKER_LSM_NON_PERMISSIVE;

#[cfg(feature = "host_harness")]
const INITIAL_SYSCALL_BLOCKERS: u64 = SYSCALL_BLOCKER_DEFERRED_NOT_READY;

/// Cache-line-isolated wrapper for hot cross-CPU atomics.
#[repr(align(64))]
struct CachePaddedAtomicU64(AtomicU64);

/// Global slow-path gate bitmask on its own dedicated 64-byte cache line,
/// physically isolated from `GLOBAL_SYSCALL_SLOW_EVENT_SEQ` so rare global
/// invalidations cannot false-share with deferred-work bit updates.
static GLOBAL_SYSCALL_BLOCKERS: CachePaddedAtomicU64 =
    CachePaddedAtomicU64(AtomicU64::new(INITIAL_SYSCALL_BLOCKERS));

/// Global syscall slow-event epoch on its own dedicated 64-byte cache line,
/// reserved for truly cross-process invalidations (process table teardown,
/// global namespace/credential mutations).
static GLOBAL_SYSCALL_SLOW_EVENT_SEQ: CachePaddedAtomicU64 =
    CachePaddedAtomicU64(AtomicU64::new(1));

/// Per-thread-group slow-event sequence table (zero-initialized `.bss`, one
/// 64-byte cache line per bucket). Combined with `GLOBAL_SYSCALL_SLOW_EVENT_SEQ`
/// via `wrapping_add` so existing single-`u64` epoch comparisons automatically
/// observe both global and same-group mutations while ignoring foreign groups.
static TG_SLOW_EVENT_SEQ: [CachePaddedAtomicU64; TG_SLOW_EVENT_SLOTS] =
    [const { CachePaddedAtomicU64(AtomicU64::new(0)) }; TG_SLOW_EVENT_SLOTS];

#[inline(always)]
pub fn syscall_fast_blockers() -> u64 {
    GLOBAL_SYSCALL_BLOCKERS.0.load(Ordering::Acquire)
}

#[inline(always)]
pub fn set_syscall_fast_blocker(bits: u64) {
    // Unconditional SeqCst RMW preserves the release-sequence publication edge
    // between subsystem producers (`notify_deferred_work`, port uncharges) and
    // concurrent `claim_deferred_work_bits` / `clear_syscall_fast_blocker`
    // consumers even when `bits` is already armed from an earlier event.
    GLOBAL_SYSCALL_BLOCKERS.0.fetch_or(bits, Ordering::SeqCst);
}

#[inline(always)]
pub fn clear_syscall_fast_blocker(bits: u64) {
    // Test-before-RMW: avoid upgrading the cache line to Exclusive on no-op clears.
    if (GLOBAL_SYSCALL_BLOCKERS.0.load(Ordering::Acquire) & bits) != 0 {
        GLOBAL_SYSCALL_BLOCKERS.0.fetch_and(!bits, Ordering::SeqCst);
    }
}

#[inline(always)]
pub fn deferred_work_bits_raw() -> u32 {
    (GLOBAL_SYSCALL_BLOCKERS.0.load(Ordering::Acquire) & SYSCALL_BLOCKER_DEFERRED_MASK) as u32
}

#[inline(always)]
pub fn claim_deferred_work_bits(clear_mask: u32) -> u32 {
    let cur = GLOBAL_SYSCALL_BLOCKERS.0.load(Ordering::Acquire);
    if (cur & (clear_mask as u64)) == 0 {
        return (cur & SYSCALL_BLOCKER_DEFERRED_MASK) as u32;
    }
    (GLOBAL_SYSCALL_BLOCKERS
        .0
        .fetch_and(!(clear_mask as u64), Ordering::SeqCst)
        & SYSCALL_BLOCKER_DEFERRED_MASK) as u32
}

#[inline(always)]
pub fn has_pending_syscall_iretq() -> bool {
    current_cpu().has_syscall_iretq_pending()
}

#[inline(always)]
pub fn global_syscall_slow_event_seq() -> u64 {
    GLOBAL_SYSCALL_SLOW_EVENT_SEQ.0.load(Ordering::Acquire)
}

#[inline(always)]
pub fn syscall_slow_event_seq_on_cpu(per_cpu: &PerCpuData) -> u64 {
    let global = GLOBAL_SYSCALL_SLOW_EVENT_SEQ.0.load(Ordering::Acquire);
    let slot = per_cpu.tg_slow_event_slot.load(Ordering::Acquire) as usize;
    if slot < TG_SLOW_EVENT_SLOTS {
        global.wrapping_add(TG_SLOW_EVENT_SEQ[slot].0.load(Ordering::Acquire))
    } else {
        global
    }
}

#[inline(always)]
pub fn syscall_slow_event_seq() -> u64 {
    syscall_slow_event_seq_on_cpu(current_cpu())
}

#[inline]
pub fn bump_syscall_slow_event_seq() {
    // Monotonic invalidation sequence for lock-free syscall fast paths, never an identity. lint-fetch-add: allow
    GLOBAL_SYSCALL_SLOW_EVENT_SEQ
        .0
        .fetch_add(1, Ordering::SeqCst);
}

#[inline(always)]
pub fn tg_syscall_slow_event_seq(slot: u16) -> u64 {
    let idx = (slot as usize) & (TG_SLOW_EVENT_SLOTS - 1);
    TG_SLOW_EVENT_SEQ[idx].0.load(Ordering::Acquire)
}

#[inline]
pub fn bump_tg_syscall_slow_event_seq(slot: u16) {
    let idx = (slot as usize) & (TG_SLOW_EVENT_SLOTS - 1);
    // Monotonic per-thread-group invalidation sequence for lock-free syscall fast paths, never an identity. lint-fetch-add: allow
    TG_SLOW_EVENT_SEQ[idx].0.fetch_add(1, Ordering::SeqCst);
}

/// Bitmask of CPUs currently parked in their idle loop (`HaltSite::Idle`).
/// Used by background offload producers (such as per-CPU audit batch drains)
/// to target a genuinely idle peer CPU without stealing time from busy CPUs.
static IDLE_HELPER_CPU_MASK: CachePaddedAtomicU64 = CachePaddedAtomicU64(AtomicU64::new(0));

#[inline(always)]
pub fn mark_cpu_idle_helper(cpu_id: usize) {
    if cpu_id < 64 {
        IDLE_HELPER_CPU_MASK
            .0
            .fetch_or(1u64 << cpu_id, Ordering::Release);
    }
}

#[inline(always)]
pub fn clear_cpu_idle_helper(cpu_id: usize) {
    if cpu_id < 64 {
        IDLE_HELPER_CPU_MASK
            .0
            .fetch_and(!(1u64 << cpu_id), Ordering::Release);
    }
}

#[inline(always)]
pub fn pick_idle_helper_peer(self_cpu: usize) -> Option<usize> {
    let exclude = if self_cpu < 64 { 1u64 << self_cpu } else { 0 };
    let mask = IDLE_HELPER_CPU_MASK.0.load(Ordering::Acquire) & !exclude;
    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as usize)
    }
}

/// Production CPU identification through the registered LAPIC-to-logical map.
#[cfg(not(feature = "host_harness"))]
#[inline]
fn current_cpu_id_impl() -> usize {
    if identity_method() == IdentityMethod::GsBase {
        if let Some(cpu_id) = identity_value_cpu(read_gs_encoded_cpu_id()) {
            return cpu_id;
        }
    }
    current_cpu_id_slow()
}

/// Register the LAPIC ID to CPU index mapping.
///
/// This must be called for each CPU during bring-up to enable
/// proper `current_cpu_id()` operation.
///
/// # R67-8 FIX
///
/// Also publishes the reverse mapping used to verify the CPU identity.
///
/// # Arguments
///
/// * `cpu_id` - Logical CPU index (0 = BSP, 1+ = APs)
/// * `lapic_id` - Hardware LAPIC ID
///
/// # Panics
///
/// Panics for an invalid CPU index, a broadcast or unrepresentable LAPIC ID,
/// or a conflicting registration.
pub fn register_cpu_id(cpu_id: usize, lapic_id: u32) {
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);
    assert!(
        is_unicast_lapic_id(lapic_id, x2apic_active()),
        "invalid physical LAPIC unicast ID {}",
        lapic_id
    );

    let _registration = CPU_ID_REGISTRATION_LOCK.lock();
    let previous_lapic = LAPIC_ID_MAP[cpu_id].load(Ordering::Acquire);
    assert!(
        previous_lapic == INVALID_LAPIC_ID || previous_lapic == lapic_id || !is_cpu_online(cpu_id),
        "CPU {} is online and cannot change LAPIC ID {} to {}",
        cpu_id,
        previous_lapic,
        lapic_id
    );
    let claimed_by = lapic_owner(lapic_id);
    assert!(
        claimed_by == INVALID_CPU_ID || claimed_by == cpu_id,
        "LAPIC ID {} is already registered to CPU {}",
        lapic_id,
        claimed_by
    );
    assert!(
        claimed_by == INVALID_CPU_ID || previous_lapic == lapic_id,
        "LAPIC ID {} has a stale reverse mapping for CPU {}",
        lapic_id,
        cpu_id
    );

    if previous_lapic != INVALID_LAPIC_ID && previous_lapic != lapic_id {
        let old_owner = lapic_owner(previous_lapic);
        assert_eq!(
            old_owner, cpu_id,
            "CPU {} had a non-bijective LAPIC mapping for ID {}",
            cpu_id, previous_lapic
        );
        if let Some(slot) = LAPIC_ID_REVERSE_MAP.get(previous_lapic as usize) {
            slot.store(INVALID_CPU_ID, Ordering::Release);
        } else {
            WIDE_LAPIC_IDS[cpu_id].store(INVALID_LAPIC_ID, Ordering::Release);
        }
    }

    // Publish forward first, reverse second, and presence bit last while still
    // holding `CPU_ID_REGISTRATION_LOCK` so readers never observe a present CPU
    // with an incomplete or rejected registration.
    LAPIC_ID_MAP[cpu_id].store(lapic_id, Ordering::Release);
    if let Some(slot) = LAPIC_ID_REVERSE_MAP.get(lapic_id as usize) {
        slot.store(cpu_id, Ordering::Release);
    } else {
        WIDE_LAPIC_IDS[cpu_id].store(lapic_id, Ordering::Release);
    }
    PRESENT_CPU_MASK.fetch_or(1u64 << cpu_id, Ordering::Release);
}

/// Get the maximum number of supported CPUs
pub const fn max_cpus() -> usize {
    MAX_CPUS
}

/// Get the LAPIC ID for a CPU index if it has been registered.
///
/// Returns None if:
/// - cpu_id is out of range (>= MAX_CPUS)
/// - cpu_id has not been registered yet (LAPIC ID is INVALID_LAPIC_ID)
///
/// # Usage
///
/// Used by IPI sending code to map logical CPU index to hardware LAPIC ID.
#[inline]
pub fn lapic_id_for_cpu(cpu_id: usize) -> Option<u32> {
    if cpu_id >= MAX_CPUS {
        return None;
    }
    let lapic_id = LAPIC_ID_MAP[cpu_id].load(Ordering::Acquire);
    // Verify the reciprocal entry in O(1) even for wide IDs. A forward
    // entry alone could target a reassigned LAPIC during topology changes.
    let reciprocal = if let Some(slot) = LAPIC_ID_REVERSE_MAP.get(lapic_id as usize) {
        slot.load(Ordering::Acquire) == cpu_id
    } else {
        lapic_id != INVALID_LAPIC_ID && WIDE_LAPIC_IDS[cpu_id].load(Ordering::Acquire) == lapic_id
    };
    reciprocal.then_some(lapic_id)
}

// ============================================================================
// Global Per-CPU Data Access
// ============================================================================

/// Global per-CPU data block for scheduler and IRQ metadata.
///
/// This is the primary per-CPU data structure used by the kernel.
/// Access it via `current_cpu()` or `PER_CPU_DATA.with()`.
pub static PER_CPU_DATA: CpuLocal<PerCpuData> = CpuLocal::new(PerCpuData::new);

/// Set one coalesced per-CPU pending reschedule/housekeeping bit on `cpu_id`.
#[inline]
pub fn set_cpu_sched_pending_flag(cpu_id: usize, bit: u8) {
    if let Some(cpu) = PER_CPU_DATA.get_cpu(cpu_id) {
        cpu.set_sched_pending_flag(bit);
    }
}

/// Clear one coalesced per-CPU pending reschedule/housekeeping bit on `cpu_id`.
#[inline]
pub fn clear_cpu_sched_pending_flag(cpu_id: usize, bit: u8) {
    if let Some(cpu) = PER_CPU_DATA.get_cpu(cpu_id) {
        cpu.clear_sched_pending_flag(bit);
    }
}

/// Access the current CPU's `PerCpuData`.
///
/// This is the primary way to access per-CPU state. The returned reference
/// remains valid for the static storage lifetime. A later CPU migration does
/// not change which CPU this reference identifies; CPU-local operations must pin.
///
/// # Example
///
/// ```rust,ignore
/// use cpu_local::current_cpu;
///
/// current_cpu().set_need_resched();
/// if current_cpu().preemptible() {
///     // Safe to reschedule
/// }
/// ```
#[cold]
#[inline(never)]
fn current_cpu_slow() -> &'static PerCpuData {
    PER_CPU_DATA
        .get_cpu(current_cpu_id())
        .expect("current CPU slot out of range")
}

#[inline]
pub fn current_cpu() -> &'static PerCpuData {
    #[cfg(not(feature = "host_harness"))]
    if identity_method() == IdentityMethod::GsBase {
        let ptr = read_gs_per_cpu_data_ptr();
        if !ptr.is_null() {
            // SAFETY: `publish_gs_identity` verified `gs:[GS_PER_CPU_DATA_PTR_OFFSET]`
            // equals `PER_CPU_DATA.get_cpu(cpu_id)` (immortal heap-allocated slot).
            return unsafe { &*ptr };
        }
    }
    current_cpu_slow()
}

/// Allocation-free, non-`Send`, preemption-pinning guard for the IRQ-return
/// deferred callback drain.
pub struct SoftProgressGuard {
    per_cpu: &'static PerCpuData,
    _not_send: core::marker::PhantomData<*const ()>,
}

impl Drop for SoftProgressGuard {
    #[inline]
    fn drop(&mut self) {
        let was_active = self
            .per_cpu
            .soft_progress_active
            .swap(false, Ordering::Release);
        self.per_cpu.preempt_enable();
        assert!(was_active, "soft-progress guard was not active");
    }
}

/// Try to enter the current CPU's IRQ-return soft-progress context, pinning
/// preemption to the stable CPU slot before arming `soft_progress_active`.
#[inline]
pub fn try_enter_soft_progress() -> Option<SoftProgressGuard> {
    loop {
        let cpu_id = current_cpu_id();
        let per_cpu = PER_CPU_DATA.get_cpu(cpu_id)?;
        per_cpu.preempt_disable();
        if current_cpu_id() == cpu_id {
            if per_cpu
                .soft_progress_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(SoftProgressGuard {
                    per_cpu,
                    _not_send: core::marker::PhantomData,
                });
            }
            per_cpu.preempt_enable();
            return None;
        }
        per_cpu.preempt_enable();
        core::hint::spin_loop();
    }
}

/// Initialize the bootstrap processor's per-CPU slot.
///
/// Must be invoked during early boot before interrupts are enabled.
/// The BSP (CPU 0) is initialized with the provided stack addresses.
///
/// # Arguments
///
/// * `lapic_id` - Hardware Local APIC ID of the BSP
/// * `kernel_stack_top` - Top of the kernel privilege stack
/// * `irq_stack_top` - Top of the interrupt stack (IST1)
/// * `syscall_stack_top` - Top of the syscall entry stack
///
/// # Panics
///
/// Panics if called when not on CPU 0.
pub fn init_bsp(
    lapic_id: u32,
    kernel_stack_top: usize,
    irq_stack_top: usize,
    syscall_stack_top: usize,
) {
    // Register BSP's LAPIC ID mapping first
    register_cpu_id(0, lapic_id);

    // Access slot 0 explicitly rather than going through `current_cpu()` so
    // early-boot init never depends on `IDENTITY_METHOD` / `IA32_GS_BASE`.
    PER_CPU_DATA
        .get_cpu(0)
        .expect("BSP per-CPU slot missing")
        .init(
            0,
            lapic_id,
            kernel_stack_top,
            irq_stack_top,
            syscall_stack_top,
        );
}

/// Initialize an application processor's per-CPU slot.
///
/// Called by AP bootstrap code after the AP has started executing.
///
/// # Arguments
///
/// * `cpu_id` - Logical CPU index (1+ for APs)
/// * `lapic_id` - Hardware Local APIC ID of this AP
/// * `kernel_stack_top` - Top of the kernel privilege stack
/// * `irq_stack_top` - Top of the interrupt stack (IST1)
/// * `syscall_stack_top` - Top of the syscall entry stack
///
/// # Panics
///
/// Panics if cpu_id is 0 (BSP) or out of range.
pub fn init_ap(
    cpu_id: usize,
    lapic_id: u32,
    kernel_stack_top: usize,
    irq_stack_top: usize,
    syscall_stack_top: usize,
) {
    assert!(cpu_id > 0, "init_ap must not be called for BSP (CPU 0)");
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);

    // Register AP's LAPIC ID mapping
    register_cpu_id(cpu_id, lapic_id);

    // Initialize the explicit `cpu_id` slot directly rather than calling
    // `PER_CPU_DATA.with` (`current_cpu_id()`). If this is a late/timed-out AP
    // arriving after BSP already activated `IdentityMethod::GsBase`, this AP's
    // `IA32_GS_BASE` is still 0 and reading `gs:[80]` would Ring-0 `#PF`/`#DF`.
    PER_CPU_DATA
        .get_cpu(cpu_id)
        .expect("AP per-CPU slot missing")
        .init(
            cpu_id,
            lapic_id,
            kernel_stack_top,
            irq_stack_top,
            syscall_stack_top,
        );
}

/// Bitmap of present CPU IDs (bit N = CPU N is present in the platform,
/// even if currently offline via hotplug).
static PRESENT_CPU_MASK: AtomicU64 = AtomicU64::new(1); // Bit 0 set for BSP

/// Bitmap of online CPU IDs (bit N = CPU N is online).
///
/// Authoritative mask for scheduler affinity and cpuset validation. Only bits
/// corresponding to registered CPUs (via `register_cpu_id`) that have called
/// `mark_cpu_online` are set. BSP (CPU 0) is marked online at init.
static ONLINE_CPU_MASK: AtomicU64 = AtomicU64::new(1); // Bit 0 set for BSP

/// Get the present CPU mask (bit N = CPU N is present in the system).
///
/// Always includes every online CPU and retains present CPUs that have been
/// taken offline so sysfs hotplug controls (`/sys/devices/system/cpu/cpuN/online`)
/// remain reachable to bring them back online.
#[inline]
pub fn present_cpu_mask() -> u64 {
    PRESENT_CPU_MASK.load(Ordering::Acquire) | ONLINE_CPU_MASK.load(Ordering::Acquire)
}

/// Get the number of online CPUs.
///
/// # R69-1 FIX: Accurate Online CPU Count
///
/// Derives the count from the authoritative ID bitmap so count and mask cannot
/// diverge when logical IDs are sparse.
#[inline]
pub fn num_online_cpus() -> usize {
    ONLINE_CPU_MASK.load(Ordering::Acquire).count_ones() as usize
}

/// Get the online CPU mask (bit N = CPU N is online).
///
/// Returns a bitmap of online CPU IDs. Used by scheduler affinity and cpuset
/// code to validate that requested CPUs are actually online. Only CPUs that
/// have both registered their LAPIC ID and completed AP initialization are set.
#[inline]
pub fn online_cpu_mask() -> u64 {
    ONLINE_CPU_MASK.load(Ordering::Acquire)
}

/// Test one logical CPU ID against the same authoritative bitmap.
#[inline]
pub fn is_cpu_online(cpu_id: usize) -> bool {
    cpu_id < MAX_CPUS && (online_cpu_mask() & (1u64 << cpu_id)) != 0
}

/// Return whether `cpu_id` is currently executing inside a hard-IRQ handler
/// (`irq_enter()` without a matching `irq_exit()`). Used by neighbour CPU
/// lockup detection to distinguish genuine tickless `hlt` idle from a CPU
/// woken by a non-timer IRQ that then wedged with `IF=0`.
#[inline]
pub fn is_cpu_in_irq(cpu_id: usize) -> bool {
    PER_CPU_DATA
        .get_cpu(cpu_id)
        .is_some_and(|cpu| cpu.irq_count.load(Ordering::Acquire) > 0)
}

/// Compute the online mask after admitting one logical CPU.
///
/// The transition is intentionally idempotent: repeated lifecycle callbacks
/// cannot inflate a separate count because the count is always derived from
/// the resulting bitmap. Keeping this small transition pure also lets the host
/// topology harness exercise duplicate-publication behavior without mutating
/// the global boot topology.
#[inline]
fn online_mask_after_publish(current_mask: u64, cpu_id: usize) -> Option<u64> {
    if cpu_id >= MAX_CPUS {
        return None;
    }
    Some(current_mask | (1u64 << cpu_id))
}

/// Admit a logical CPU only when a prior LAPIC lookup produced a valid ID and
/// that ID is currently online.
///
/// Keeping the capacity check ahead of the shift makes this helper safe for
/// every caller, including best-effort KCOV paths that must fail closed rather
/// than turn an unknown topology result into a static-array index.
#[inline]
fn registered_online_cpu_id(registered_cpu_id: Option<usize>, online_mask: u64) -> Option<usize> {
    let cpu_id = registered_cpu_id?;
    if cpu_id >= MAX_CPUS || (online_mask & (1u64 << cpu_id)) == 0 {
        return None;
    }
    Some(cpu_id)
}

/// Resolve the current CPU only when it is both LAPIC-registered and online.
///
/// This is the strict admission boundary for fixed-capacity per-CPU state.
/// Unlike [`current_cpu_id`], it never applies the early-boot CPU-0 fallback.
#[inline]
pub fn try_current_registered_online_cpu_id() -> Option<usize> {
    registered_online_cpu_id(try_current_registered_cpu_id(), online_cpu_mask())
}

/// Read the architectural interrupt-enable flag without depending on the arch
/// crate (which itself depends on `cpu_local`).
///
/// KCOV treats every IF-masked context conservatively as non-task context. On
/// x86-64 this covers interrupt-gate entries and ordinary task critical
/// sections; NMI is additionally accounted explicitly because its entry does
/// not reliably clear IF. Other architectures currently retain the existing
/// IRQ/NMI accounting until they provide an equivalent flag reader.
#[inline]
fn interrupts_enabled() -> bool {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        let rflags: usize;
        // SAFETY: PUSHFQ/POP only read the current CPU's RFLAGS and restore the
        // stack pointer before returning. Bare-metal kernel builds disable the
        // System V red zone, and `host_harness` is excluded above so hosted
        // tests on Linux cannot clobber `[rsp - 8]`.
        unsafe {
            core::arch::asm!("pushfq", "pop {}", out(reg) rflags, options(preserves_flags));
        }
        (rflags & (1 << 9)) != 0
    }

    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        true
    }
}

#[inline]
fn is_non_task_context(in_irq: bool, in_nmi: bool, interrupts_enabled: bool) -> bool {
    in_irq || in_nmi || !interrupts_enabled
}

/// Return whether the current, registered, online CPU is in non-task context.
///
/// `None` is deliberately fail-closed: callers must not attribute work to an
/// unregistered or offline CPU. This is a pre-admission filter only; a caller
/// that needs a stable CPU must re-check through [`CurrentCpuPin`] after pinning.
#[inline]
pub fn try_current_online_cpu_in_non_task_context() -> Option<bool> {
    // Check the allocation-free global NMI gate first. An NMI can arrive
    // before CPU-local storage and LAPIC registration are initialized, so no
    // CPU-local lookup is safe on that path.
    if nmi_active() {
        return Some(true);
    }

    let cpu_id = try_current_registered_online_cpu_id()?;
    // Hardware interrupt gates clear IF. Check it before consulting the
    // heap-backed per-CPU slab so the common asynchronous path cannot make
    // its first allocation while rejecting KCOV work.
    let interrupts_enabled = interrupts_enabled();
    if !interrupts_enabled {
        return Some(true);
    }
    let per_cpu = PER_CPU_DATA.get_cpu(cpu_id)?;
    Some(
        per_cpu.in_soft_progress()
            || is_non_task_context(per_cpu.in_irq(), nmi_active(), interrupts_enabled),
    )
}

/// Return whether the current, registered, online CPU is servicing an
/// accounted hard IRQ.
///
/// This deliberately does not inspect IF. Scheduler switch code publishes a
/// task token with IF masked, which is ordinary scheduler context rather than
/// an IRQ handler. Callers that must reject every asynchronous context should
/// use [`try_current_online_cpu_in_non_task_context`] instead.
#[inline]
pub fn try_current_online_cpu_in_irq_context() -> Option<bool> {
    let cpu_id = try_current_registered_online_cpu_id()?;
    Some(PER_CPU_DATA.get_cpu(cpu_id)?.in_irq())
}

/// Return whether the current CPU is in a preemptible, interrupts-enabled task
/// context suitable for blocking enforcement (strictly local-CPU: does NOT read
/// the global cross-CPU `nmi_active()` counter, so an unrelated CPU's NMI
/// cannot falsely reject a live task on this CPU).
#[inline]
pub fn current_cpu_is_preemptible_task_context() -> bool {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        if !interrupts_enabled() {
            return false;
        }
        let Some(cpu_id) = try_current_registered_online_cpu_id() else {
            return false;
        };
        let Some(per_cpu) = PER_CPU_DATA.get_cpu(cpu_id) else {
            return false;
        };
        !per_cpu.in_irq() && !per_cpu.in_soft_progress() && per_cpu.preemptible()
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        true
    }
}

/// Pure decision helper for [`current_cpu_is_non_irq_preemptible_bsp`].
#[cfg(any(test, all(target_arch = "x86_64", not(feature = "host_harness"))))]
#[inline]
const fn is_non_irq_preemptible_bsp(
    cpu_id: usize,
    in_irq: bool,
    in_soft_progress: bool,
    preemptible: bool,
) -> bool {
    cpu_id == 0 && !in_irq && !in_soft_progress && preemptible
}

/// Return whether the current CPU is the BSP (CPU 0) in a non-IRQ,
/// non-soft-progress, preemptible context without checking architectural `IF`.
///
/// Used ONLY for single-BSP early-boot kernel I/O before `sti` and before
/// `process_deferred_work_ready()` is published (e.g. loading Ring-3 init from
/// `/mnt` ext2 at boot stage `[9/9]`). Post-boot callers MUST use
/// [`current_cpu_is_preemptible_task_context`].
#[inline]
pub fn current_cpu_is_non_irq_preemptible_bsp() -> bool {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        let Some(cpu_id) = try_current_registered_online_cpu_id() else {
            return false;
        };
        let Some(per_cpu) = PER_CPU_DATA.get_cpu(cpu_id) else {
            return false;
        };
        is_non_irq_preemptible_bsp(
            cpu_id,
            per_cpu.in_irq(),
            per_cpu.in_soft_progress(),
            per_cpu.preemptible(),
        )
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        true
    }
}

/// A non-sendable preemption pin for a registered, online CPU.
///
/// The pin holds the validated per-CPU reference so dropping it never repeats
/// CPU lookup or indexes a caller-owned per-CPU array. KCOV uses this to keep
/// topology admission and preemption restoration fail-closed.
pub struct CurrentCpuPin {
    cpu_id: usize,
    per_cpu: &'static PerCpuData,
    _not_send: core::marker::PhantomData<*const ()>,
}

impl CurrentCpuPin {
    /// Return the validated logical CPU ID associated with this pin.
    #[inline]
    pub fn cpu_id(&self) -> usize {
        self.cpu_id
    }

    /// Return whether this pinned CPU is in a non-task context.
    #[inline]
    pub fn in_non_task_context(&self) -> bool {
        self.per_cpu.in_soft_progress()
            || is_non_task_context(self.per_cpu.in_irq(), nmi_active(), interrupts_enabled())
    }

    /// Return whether the pinned CPU is servicing an accounted hard IRQ.
    ///
    /// Unlike [`Self::in_non_task_context`], this intentionally permits a
    /// scheduler critical section with IF masked.
    #[inline]
    pub fn in_irq(&self) -> bool {
        self.per_cpu.in_irq()
    }
}

impl Drop for CurrentCpuPin {
    #[inline]
    fn drop(&mut self) {
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        self.per_cpu.preempt_enable();
    }
}

/// Try to pin the current CPU only after strict topology admission.
///
/// KCOV must never use the legacy pre-SMP CPU-0 fallback for
/// per-CPU tracing state. The retry closes the sample-before-disable migration
/// window, while every unavailable/offline topology state drops the caller's
/// best-effort operation without indexing a static array.
#[inline]
pub fn try_pin_current_online_cpu() -> Option<CurrentCpuPin> {
    loop {
        let cpu_id = try_current_registered_online_cpu_id()?;

        let per_cpu = PER_CPU_DATA.get_cpu(cpu_id)?;
        per_cpu.preempt_disable();
        core::sync::atomic::compiler_fence(Ordering::SeqCst);

        if try_current_registered_online_cpu_id() == Some(cpu_id) {
            return Some(CurrentCpuPin {
                cpu_id,
                per_cpu,
                _not_send: core::marker::PhantomData,
            });
        }

        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        per_cpu.preempt_enable();
        core::hint::spin_loop();
    }
}

/// Mark a CPU as online (call this from AP initialization).
///
/// Sets the corresponding bit in the online mask. Should be called once per AP
/// after it has completed initialization.
///
/// # Safety
///
/// Should only be called once per CPU during SMP initialization.
///
/// # R178-28 FIX
///
/// Now also updates the authoritative online-CPU mask so affinity/cpuset
/// validation can distinguish registered-but-offline from truly online CPUs.
#[inline]
pub fn mark_cpu_online() {
    let cpu_id = try_current_registered_cpu_id()
        .expect("cannot publish online topology for an unregistered LAPIC identity");
    mark_cpu_online_with_id(cpu_id);
}

/// Publish a registered logical CPU as online.
///
/// Registration and online publication share `CPU_ID_REGISTRATION_LOCK`, so a
/// re-registration cannot pass an offline check while this bit is being set.
/// The reciprocal LAPIC map is validated again under the same lock, and the
/// bitmap transition is idempotent for duplicate callbacks.
#[inline]
pub fn mark_cpu_online_with_id(cpu_id: usize) {
    assert!(cpu_id < MAX_CPUS, "CPU ID {} out of range", cpu_id);
    let _registration = CPU_ID_REGISTRATION_LOCK.lock();
    assert!(
        lapic_id_for_cpu(cpu_id).is_some(),
        "CPU {} cannot become online before reciprocal LAPIC registration",
        cpu_id
    );

    // The idempotent transition is serialized under the lifecycle lock.
    // Readers derive their count from this authoritative mask, so no second
    // counter can diverge.
    let current = ONLINE_CPU_MASK.load(Ordering::Relaxed);
    let next = online_mask_after_publish(current, cpu_id)
        .expect("validated CPU ID unexpectedly exceeded online-mask capacity");
    PRESENT_CPU_MASK.fetch_or(1u64 << cpu_id, Ordering::Release);
    ONLINE_CPU_MASK.store(next, Ordering::Release);
}

/// Clear FPU ownership for a process across all CPUs.
///
/// Called when a process exits to ensure no CPU holds a stale FPU owner
/// reference that would cause #NM to save state to freed memory.
///
/// This function iterates all CPU slots and uses compare-exchange to
/// atomically clear any slot that matches the given PID.
pub fn clear_fpu_owner_all_cpus(pid: usize) {
    let mut mask = online_cpu_mask();
    if mask == 0 {
        mask = 1;
    }
    while mask != 0 {
        let cpu_id = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if let Some(per_cpu) = PER_CPU_DATA.get_cpu(cpu_id) {
            per_cpu.clear_fpu_owner_if(pid);
        }
    }
}

#[cfg(all(test, feature = "host_harness"))]
mod host_harness_tests {
    extern crate std;
    use core::sync::atomic::Ordering;

    #[test]
    fn local_storage_drops_each_initialized_value() {
        static DROPPED: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
        struct Tracked;
        impl Drop for Tracked {
            fn drop(&mut self) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
        }
        let local = super::CpuLocal::new(|| Tracked);
        assert!(local.get_cpu(super::MAX_CPUS).is_none());
        assert_eq!(DROPPED.load(Ordering::Relaxed), 0);
        local.force_init();
        assert!(local.get_cpu(0).is_some());
        drop(local);
        assert_eq!(DROPPED.load(Ordering::Relaxed), super::MAX_CPUS);
    }

    #[test]
    fn concurrent_access_initializes_once_and_shares_atomic_state() {
        use core::sync::atomic::AtomicUsize;
        static INITIALIZED: AtomicUsize = AtomicUsize::new(0);
        let local = super::CpuLocal::new(|| {
            INITIALIZED.fetch_add(1, Ordering::Relaxed);
            AtomicUsize::new(0)
        });
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let local = &local;
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    for cpu in 0..super::MAX_CPUS {
                        local.get_cpu(cpu).unwrap().fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(INITIALIZED.load(Ordering::Relaxed), super::MAX_CPUS);
        for cpu in 0..super::MAX_CPUS {
            assert_eq!(
                local.with_cpu(cpu, |slot| slot.load(Ordering::Relaxed)),
                Some(4)
            );
        }
        assert!(local.with_cpu(usize::MAX, |_| ()).is_none());
    }

    #[test]
    fn panicking_initializer_drops_partial_slots_and_poison_prevents_access() {
        use core::sync::atomic::AtomicUsize;
        static CREATED: AtomicUsize = AtomicUsize::new(0);
        static DROPPED: AtomicUsize = AtomicUsize::new(0);
        struct Tracked;
        impl Drop for Tracked {
            fn drop(&mut self) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
        }
        let local = super::CpuLocal::new(|| {
            if CREATED.fetch_add(1, Ordering::Relaxed) == 3 {
                panic!("initializer failure");
            }
            Tracked
        });
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| local.force_init())).is_err()
        );
        assert_eq!(DROPPED.load(Ordering::Relaxed), 3);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| local.get_cpu(0))).is_err()
        );
        drop(local);
        assert_eq!(DROPPED.load(Ordering::Relaxed), 3);
        assert_eq!(CREATED.load(Ordering::Relaxed), 4);
    }

    static TOPOLOGY_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

    #[test]
    fn current_cpu_id_is_deterministic_without_lapic_mmio() {
        assert_eq!(super::current_cpu_id(), 0);
    }

    #[test]
    fn strict_cpu_pin_is_registered_online_and_restores_preemption() {
        // Reads the shared host CPU's IRQ/NMI context and preempt count, which
        // the classifier tests change; serialize with them.
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        assert_eq!(super::try_current_registered_cpu_id(), Some(0));
        assert_eq!(super::try_current_registered_online_cpu_id(), Some(0));
        assert_eq!(
            super::try_current_online_cpu_in_non_task_context(),
            Some(false)
        );
        assert_eq!(super::try_current_online_cpu_in_irq_context(), Some(false));
        assert!(super::is_cpu_online(0));
        assert!(!super::is_cpu_online(super::MAX_CPUS));
        assert!(!super::is_cpu_online(usize::MAX));

        let before = super::current_cpu().preempt_count.load(Ordering::Relaxed);
        let pin = super::try_pin_current_online_cpu().expect("host CPU 0 is admitted");
        assert_eq!(pin.cpu_id(), 0);
        assert!(!pin.in_non_task_context());
        assert_eq!(
            super::current_cpu().preempt_count.load(Ordering::Relaxed),
            before + 1
        );
        drop(pin);
        assert_eq!(
            super::current_cpu().preempt_count.load(Ordering::Relaxed),
            before
        );
    }

    #[test]
    fn strict_topology_admission_rejects_unregistered_offline_and_out_of_range_ids() {
        let highest = super::MAX_CPUS - 1;
        let online = (1u64 << 0) | (1u64 << highest);

        assert_eq!(super::registered_online_cpu_id(None, online), None);
        assert_eq!(super::registered_online_cpu_id(Some(1), online), None);
        assert_eq!(
            super::registered_online_cpu_id(Some(super::MAX_CPUS), online),
            None
        );
        assert_eq!(
            super::registered_online_cpu_id(Some(usize::MAX), online),
            None
        );
        assert_eq!(super::registered_online_cpu_id(Some(0), online), Some(0));
        assert_eq!(
            super::registered_online_cpu_id(Some(highest), online),
            Some(highest)
        );
    }

    #[test]
    fn non_task_context_classifier_rejects_irq_and_interrupt_masking() {
        // The IRQ/NMI legs below change the shared host CPU's context state,
        // which the soft-progress test observes; serialize with it.
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        assert!(!super::is_non_task_context(false, false, true));
        assert!(super::is_non_task_context(true, false, true));
        assert!(super::is_non_task_context(false, true, true));
        assert!(super::is_non_task_context(false, false, false));
        assert!(super::is_non_task_context(true, true, false));

        super::current_cpu().irq_enter();
        assert_eq!(super::try_current_online_cpu_in_irq_context(), Some(true));
        super::current_cpu().irq_exit();
        super::nmi_enter();
        assert_eq!(
            super::try_current_online_cpu_in_non_task_context(),
            Some(true)
        );
        super::nmi_exit();
    }

    #[test]
    fn soft_progress_context_is_fail_closed_and_non_reentrant() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();

        assert_eq!(
            super::try_current_online_cpu_in_non_task_context(),
            Some(false)
        );
        let guard = super::try_enter_soft_progress().expect("outer soft-progress entry");
        assert!(
            !super::current_cpu().preemptible(),
            "SoftProgressGuard must pin preemption while soft_progress_active is armed"
        );
        assert_eq!(
            super::try_current_online_cpu_in_non_task_context(),
            Some(true)
        );
        let pin = super::try_pin_current_online_cpu().expect("host CPU 0 is admitted");
        assert!(pin.in_non_task_context());
        assert!(super::try_enter_soft_progress().is_none());
        drop(pin);
        drop(guard);
        assert!(
            super::current_cpu().preemptible(),
            "dropping SoftProgressGuard must restore preempt_count"
        );
        assert_eq!(
            super::try_current_online_cpu_in_non_task_context(),
            Some(false)
        );
    }

    #[test]
    fn init_ap_populates_explicit_slot_without_aliasing_cpu0() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let ap_cpu = super::MAX_CPUS - 6;
        let ap_lapic = 247u32;
        super::init_ap(ap_cpu, ap_lapic, 0x1111_0000, 0x2222_0000, 0x3333_0000);
        let slot = super::PER_CPU_DATA
            .get_cpu(ap_cpu)
            .expect("AP slot present");
        assert_eq!(slot.cpu_id.load(Ordering::Acquire), ap_cpu);
        assert_eq!(slot.lapic_id.load(Ordering::Acquire), ap_lapic);
        assert_eq!(slot.kernel_stack_top.load(Ordering::Acquire), 0x1111_0000);
    }

    #[test]
    fn registration_reserves_ff_only_in_xapic_mode() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let cpu = super::MAX_CPUS - 7;
        assert!(!super::x2apic_active());
        super::register_cpu_id(cpu, 0xfe);
        for id in [0xff, 0x100] {
            assert!(std::panic::catch_unwind(|| super::register_cpu_id(cpu, id)).is_err());
            assert_eq!(super::lapic_id_for_cpu(cpu), Some(0xfe));
        }

        super::set_x2apic_active(true);
        let result = std::panic::catch_unwind(|| {
            for id in [0xff, 0x100, 0x1234_56ff, u32::MAX - 1] {
                super::register_cpu_id(cpu, id);
                assert_eq!(super::lapic_owner(id), cpu);
                assert_eq!(super::lapic_id_for_cpu(cpu), Some(id));
            }
            assert_eq!(super::lapic_owner(0xff), super::INVALID_CPU_ID);
            assert_eq!(super::lapic_owner(0x1234_56ff), super::INVALID_CPU_ID);
            for (slot, id) in [(cpu, u32::MAX), (cpu - 1, u32::MAX - 1)] {
                assert!(std::panic::catch_unwind(|| super::register_cpu_id(slot, id)).is_err());
            }
            assert_eq!(super::lapic_id_for_cpu(cpu), Some(u32::MAX - 1));
            super::register_cpu_id(cpu, 0xfe);
            assert_eq!(super::lapic_owner(u32::MAX - 1), super::INVALID_CPU_ID);
        });
        super::set_x2apic_active(false);
        result.unwrap();
    }

    #[test]
    fn registration_reassignment_clears_stale_reverse_entry() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let cpu_id = super::MAX_CPUS - 2;
        let first_lapic = 250;
        let second_lapic = 251;

        super::register_cpu_id(cpu_id, first_lapic);
        assert!(super::registered_cpu_mapping_matches(cpu_id, first_lapic));
        super::register_cpu_id(cpu_id, second_lapic);

        assert_eq!(super::lapic_id_for_cpu(cpu_id), Some(second_lapic));
        assert!(!super::registered_cpu_mapping_matches(cpu_id, first_lapic));
        assert!(super::registered_cpu_mapping_matches(cpu_id, second_lapic));
        assert_eq!(
            super::LAPIC_ID_REVERSE_MAP[first_lapic as usize].load(Ordering::Acquire),
            super::INVALID_CPU_ID
        );
        assert_eq!(
            super::LAPIC_ID_REVERSE_MAP[second_lapic as usize].load(Ordering::Acquire),
            cpu_id
        );

        // A forward entry alone is never enough to target a LAPIC. This
        // models an interrupted/externally-corrupted registration and proves
        // forward-map consumers fail closed until reciprocity is restored.
        super::LAPIC_ID_REVERSE_MAP[second_lapic as usize]
            .store(super::INVALID_CPU_ID, Ordering::Release);
        assert_eq!(super::lapic_id_for_cpu(cpu_id), None);
        super::LAPIC_ID_REVERSE_MAP[second_lapic as usize].store(cpu_id, Ordering::Release);
        assert_eq!(super::lapic_id_for_cpu(cpu_id), Some(second_lapic));
    }

    #[test]
    #[should_panic(expected = "already registered")]
    fn registration_rejects_duplicate_lapic_identity() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let lapic_id = 249;
        super::register_cpu_id(super::MAX_CPUS - 4, lapic_id);
        super::register_cpu_id(super::MAX_CPUS - 3, lapic_id);
    }

    #[test]
    fn identity_value_names_only_a_registered_cpu() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let cpu_id = super::MAX_CPUS - 5;
        assert_eq!(super::identity_value_cpu(0), None);
        assert_eq!(super::identity_value_cpu(1), Some(0));
        assert_eq!(
            super::identity_value_cpu(super::MAX_CPUS as u64),
            Some(super::MAX_CPUS - 1)
        );
        assert_eq!(super::identity_value_cpu(super::MAX_CPUS as u64 + 1), None);
        assert_eq!(super::identity_value_cpu(u64::MAX), None);

        // A CPU that is not registered is not accepted, whatever the value.
        assert_eq!(super::lapic_id_for_cpu(cpu_id), None);
        assert_eq!(
            super::identity_value_registered_cpu(cpu_id as u64 + 1),
            None
        );
        super::register_cpu_id(cpu_id, 248);
        assert_eq!(
            super::identity_value_registered_cpu(cpu_id as u64 + 1),
            Some(cpu_id)
        );
        assert_eq!(super::identity_value_registered_cpu(0), None);
    }

    #[test]
    fn identity_method_is_what_every_cpu_reports() {
        use super::{identity_method_for, IdentityMethod, REPORTS_RDPID, REPORTS_RDTSCP};
        let both = REPORTS_RDPID | REPORTS_RDTSCP;
        let online = 0b1011;
        assert_eq!(
            identity_method_for(both, online, online),
            IdentityMethod::Rdpid
        );
        assert_eq!(
            identity_method_for(REPORTS_RDPID, online, online),
            IdentityMethod::Rdpid
        );
        // One CPU without RDPID: the CPUs share what all of them report.
        assert_eq!(
            identity_method_for(REPORTS_RDTSCP, online, online),
            IdentityMethod::Rdtscp
        );
        // One CPU with neither.
        assert_eq!(
            identity_method_for(0, online, online),
            IdentityMethod::Lapic
        );
        assert_eq!(
            IdentityMethod::from_u8(IdentityMethod::Rdpid as u8),
            IdentityMethod::Rdpid
        );
        assert_eq!(
            IdentityMethod::from_u8(IdentityMethod::Rdtscp as u8),
            IdentityMethod::Rdtscp
        );
        assert_eq!(IdentityMethod::from_u8(7), IdentityMethod::Lapic);
        assert_eq!(IdentityMethod::Rdtscp.name(), "rdtscp");
    }

    #[test]
    fn identity_method_needs_every_online_cpu_published() {
        use super::{identity_method_for, IdentityMethod, REPORTS_RDPID, REPORTS_RDTSCP};
        let both = REPORTS_RDPID | REPORTS_RDTSCP;
        let online = 0b1011;
        assert_eq!(
            identity_method_for(both, 0b0011, online),
            IdentityMethod::Lapic
        );
        assert_eq!(identity_method_for(both, 0, online), IdentityMethod::Lapic);
        assert_eq!(identity_method_for(both, 0, 0), IdentityMethod::Lapic);
        // A published CPU that is not online (rejected in bring-up) does not matter.
        assert_eq!(
            identity_method_for(both, 0b1111, online),
            IdentityMethod::Rdpid
        );
    }

    #[test]
    fn duplicate_online_publication_is_idempotent() {
        let mask = 1u64 | (1u64 << (super::MAX_CPUS - 1));
        assert_eq!(
            super::online_mask_after_publish(mask, super::MAX_CPUS - 1),
            Some(mask)
        );
        assert_eq!(
            super::online_mask_after_publish(mask, super::MAX_CPUS),
            None
        );
    }

    #[test]
    fn cpu_local_slots_are_cache_line_isolated() {
        let local = super::CpuLocal::new(|| core::sync::atomic::AtomicUsize::new(0));
        let p0 = local.get_cpu(0).unwrap() as *const _ as usize;
        let p1 = local.get_cpu(1).unwrap() as *const _ as usize;
        assert_eq!(p0 % 64, 0, "CPU 0 slot must be 64-byte aligned");
        assert_eq!(p1 % 64, 0, "CPU 1 slot must be 64-byte aligned");
        assert!(
            p1.abs_diff(p0) >= 64,
            "adjacent CPU slots must not share a 64-byte cache line (delta={})",
            p1.abs_diff(p0)
        );
    }

    #[test]
    fn per_cpu_data_and_tlb_mailbox_are_cache_line_isolated() {
        assert!(core::mem::align_of::<super::PerCpuData>() >= 64);
        assert!(core::mem::align_of::<super::TlbShootdownMailbox>() >= 64);
        let mailbox_off = core::mem::offset_of!(super::PerCpuData, tlb_mailbox);
        let kpti_off = core::mem::offset_of!(super::PerCpuData, kpti_seq);
        assert_eq!(
            mailbox_off % 64,
            0,
            "tlb_mailbox must start on a 64-byte boundary"
        );
        assert_eq!(
            kpti_off % 64,
            0,
            "kpti_seq must start on a fresh 64-byte cache line after tlb_mailbox"
        );
        assert!(
            kpti_off >= mailbox_off + core::mem::size_of::<super::TlbShootdownMailbox>(),
            "kpti_seq must not overlap tlb_mailbox"
        );
    }

    #[test]
    fn gs_base_identity_precedence_and_gate() {
        use super::{
            identity_method_with_gs, IdentityMethod, GS_CPU_ID_OFFSET, GS_PER_CPU_DATA_PTR_OFFSET,
            REPORTS_RDPID, REPORTS_RDTSCP,
        };
        let both = REPORTS_RDPID | REPORTS_RDTSCP;
        let online = 0b1011;
        // GS-base takes precedence over RDPID/RDTSCP/LAPIC once every online CPU published.
        assert_eq!(
            identity_method_with_gs(online, both, online, online),
            IdentityMethod::GsBase
        );
        assert_eq!(
            identity_method_with_gs(online, 0, 0, online),
            IdentityMethod::GsBase
        );
        // Extra published bit for a rejected offline CPU is harmless.
        assert_eq!(
            identity_method_with_gs(0b1111, both, online, online),
            IdentityMethod::GsBase
        );
        // Missing even one online CPU falls back to RDPID/RDTSCP/LAPIC.
        assert_eq!(
            identity_method_with_gs(0b0011, both, online, online),
            IdentityMethod::Rdpid
        );
        assert_eq!(
            identity_method_with_gs(0, REPORTS_RDTSCP, online, online),
            IdentityMethod::Rdtscp
        );
        assert_eq!(
            identity_method_with_gs(online, both, online, 0),
            IdentityMethod::Lapic
        );
        assert_eq!(
            IdentityMethod::from_u8(IdentityMethod::GsBase as u8),
            IdentityMethod::GsBase
        );
        assert_eq!(IdentityMethod::GsBase.name(), "gsbase");
        assert_eq!(GS_CPU_ID_OFFSET, 80);
        assert_eq!(GS_PER_CPU_DATA_PTR_OFFSET, 88);

        // Issue #109 §2.1: mirror the 4-state paranoid MSR bit-63 SWAPGS predicate
        // used by NMI / #DB / #MC / #DF stubs:
        //   (gs_base < 0)                          => kernel GS already active (no swap)
        //   (gs_base >= 0 && kernel_gs_base < 0)   => user GS / swapgs-window (must swap)
        //   (gs_base >= 0 && kernel_gs_base >= 0)  => early boot before init (no swap)
        let paranoid_needs_swap = |gs_base: u64, kernel_gs_base: u64| -> bool {
            (gs_base as i64) >= 0 && (kernel_gs_base as i64) < 0
        };
        let user_zero = 0u64;
        let user_nonzero = 0x0000_7fff_1234_5000u64;
        let kernel_slot = 0xffff_ffff_8012_3400u64;
        assert!(!paranoid_needs_swap(user_zero, user_zero)); // early boot
        assert!(!paranoid_needs_swap(kernel_slot, user_zero)); // normal Ring-0, user GS=0
        assert!(!paranoid_needs_swap(kernel_slot, user_nonzero)); // normal Ring-0, user GS!=0
        assert!(paranoid_needs_swap(user_zero, kernel_slot)); // Ring-3 / swapgs window, user GS=0
        assert!(paranoid_needs_swap(user_nonzero, kernel_slot)); // Ring-3 / swapgs window, user GS!=0
    }

    #[test]
    fn syscall_fast_state_cache_lines_are_isolated() {
        let blockers_addr = &super::GLOBAL_SYSCALL_BLOCKERS as *const _ as usize;
        let seq_addr = &super::GLOBAL_SYSCALL_SLOW_EVENT_SEQ as *const _ as usize;
        let tg0_addr = &super::TG_SLOW_EVENT_SEQ[0] as *const _ as usize;
        let tg1_addr = &super::TG_SLOW_EVENT_SEQ[1] as *const _ as usize;
        assert_eq!(blockers_addr % 64, 0);
        assert_eq!(seq_addr % 64, 0);
        assert_eq!(tg0_addr % 64, 0);
        assert!(
            blockers_addr.abs_diff(seq_addr) >= 64,
            "GLOBAL_SYSCALL_BLOCKERS and GLOBAL_SYSCALL_SLOW_EVENT_SEQ must not share a cache line"
        );
        assert!(
            tg1_addr.abs_diff(tg0_addr) >= 64,
            "adjacent TG_SLOW_EVENT_SEQ buckets must be cache-line isolated"
        );
        // PerCpuData hot fields remain on cache line 0 (offset < 64).
        assert!(core::mem::offset_of!(super::PerCpuData, periodic_tick_pending) < 64);
        assert!(core::mem::offset_of!(super::PerCpuData, syscall_iretq_pending) < 64);
        assert!(core::mem::offset_of!(super::PerCpuData, tg_slow_event_slot) < 64);
    }

    #[test]
    fn per_cpu_tick_and_iretq_flags_do_not_dirty_global_blockers_or_peer_cpus() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let cpu0 = super::PER_CPU_DATA.get_cpu(0).unwrap();
        let cpu1 = super::PER_CPU_DATA.get_cpu(1).unwrap();
        let blockers_before = super::syscall_fast_blockers();

        cpu1.set_periodic_tick_pending();
        cpu1.set_syscall_iretq_pending(true);
        assert!(cpu1.has_periodic_tick_pending());
        assert!(cpu1.has_syscall_iretq_pending());
        assert!(
            !cpu0.has_periodic_tick_pending(),
            "CPU 1 periodic tick must not affect CPU 0"
        );
        assert!(
            !cpu0.has_syscall_iretq_pending(),
            "CPU 1 syscall IRETQ flag must not affect CPU 0"
        );
        assert_eq!(
            super::syscall_fast_blockers(),
            blockers_before,
            "per-CPU tick and IRETQ flags must not touch GLOBAL_SYSCALL_BLOCKERS"
        );
        assert!(cpu1.take_periodic_tick_pending());
        assert!(!cpu1.take_periodic_tick_pending());
        cpu1.set_syscall_iretq_pending(false);
        assert!(!cpu1.has_syscall_iretq_pending());
    }

    #[test]
    fn per_thread_group_slow_event_seq_isolates_foreign_tenants() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let cpu0 = super::PER_CPU_DATA.get_cpu(0).unwrap();
        let cpu1 = super::PER_CPU_DATA.get_cpu(1).unwrap();
        let prev0 = cpu0.tg_slow_event_slot();
        let prev1 = cpu1.tg_slow_event_slot();

        cpu0.set_tg_slow_event_slot(11);
        cpu1.set_tg_slow_event_slot(12);
        let seq0_before = super::syscall_slow_event_seq_on_cpu(cpu0);
        let seq1_before = super::syscall_slow_event_seq_on_cpu(cpu1);
        let global_before = super::global_syscall_slow_event_seq();

        // Tenant on CPU 1 mutates its own thread-group state 16 times.
        for _ in 0..16 {
            super::bump_tg_syscall_slow_event_seq(12);
        }
        assert_eq!(
            super::syscall_slow_event_seq_on_cpu(cpu0),
            seq0_before,
            "foreign thread-group bumps must not invalidate CPU 0's slow_event_seq"
        );
        assert_eq!(
            super::syscall_slow_event_seq_on_cpu(cpu1),
            seq1_before.wrapping_add(16),
            "same thread-group bumps must advance CPU 1's slow_event_seq"
        );
        assert_eq!(
            super::global_syscall_slow_event_seq(),
            global_before,
            "thread-group bumps must not dirty GLOBAL_SYSCALL_SLOW_EVENT_SEQ"
        );

        // Global invalidation still advances every CPU's observed sequence.
        super::bump_syscall_slow_event_seq();
        assert_eq!(
            super::syscall_slow_event_seq_on_cpu(cpu0),
            seq0_before.wrapping_add(1)
        );
        assert_eq!(
            super::syscall_slow_event_seq_on_cpu(cpu1),
            seq1_before.wrapping_add(17)
        );

        cpu0.set_tg_slow_event_slot(prev0);
        cpu1.set_tg_slow_event_slot(prev1);
    }

    #[test]
    fn deferred_blocker_publication_survives_already_armed_bit_claim_race() {
        extern crate std;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let _serial = TOPOLOGY_TEST_LOCK.lock();
        // Use a dedicated deferred bit outside boot NOT_READY (bit 31).
        const TEST_BIT: u32 = 1 << 20;
        let _ = super::claim_deferred_work_bits(TEST_BIT);

        let payload = Arc::new(AtomicUsize::new(0));
        let producer_done = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let iterations: usize = 20_000;

        let p_prod = Arc::clone(&payload);
        let done_prod = Arc::clone(&producer_done);
        let prod = std::thread::spawn(move || {
            struct DoneGuard(Arc<core::sync::atomic::AtomicBool>);
            impl Drop for DoneGuard {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                }
            }
            let _done_guard = DoneGuard(done_prod);
            for i in 1..=iterations {
                // Pre-arm `TEST_BIT` before publishing `i`, then re-publish
                // with `set_syscall_fast_blocker`: if re-arming an already-set
                // bit skipped the SeqCst RMW, a concurrent `claim_deferred_work_bits`
                // could clear `TEST_BIT` before observing `i`, stranding the
                // final update with no trailing producer to wake the consumer.
                super::set_syscall_fast_blocker(TEST_BIT as u64);
                p_prod.store(i, Ordering::Release);
                super::set_syscall_fast_blocker(TEST_BIT as u64);
            }
        });

        let mut observed = 0usize;
        let mut idle_polls_after_done = 0usize;
        while observed < iterations {
            let claimed = super::claim_deferred_work_bits(TEST_BIT);
            if (claimed & TEST_BIT) != 0 {
                idle_polls_after_done = 0;
                let v = payload.load(Ordering::Acquire);
                if v > observed {
                    observed = v;
                }
            } else if producer_done.load(Ordering::Acquire) || prod.is_finished() {
                idle_polls_after_done += 1;
                if idle_polls_after_done >= 64 {
                    break;
                }
                std::thread::yield_now();
            } else {
                std::thread::yield_now();
            }
        }
        prod.join().unwrap();
        let trailing_blockers = super::syscall_fast_blockers();
        let _ = super::claim_deferred_work_bits(TEST_BIT);
        assert_eq!(
            observed,
            iterations,
            "consumer stranded before final payload (payload={}, blockers={:#x})",
            payload.load(Ordering::Acquire),
            trailing_blockers,
        );
    }

    #[test]
    fn colliding_thread_group_buckets_invalidate_conservatively() {
        let _serial = TOPOLOGY_TEST_LOCK.lock();
        let cpu_a = super::PerCpuData::new();
        let cpu_b = super::PerCpuData::new();
        let slot = 37u16;
        let colliding = (slot as usize + super::TG_SLOW_EVENT_SLOTS) as u16;
        cpu_a.set_tg_slow_event_slot(slot);
        cpu_b.set_tg_slow_event_slot(slot);
        let tg_before = super::tg_syscall_slow_event_seq(slot);
        let seq_a_before = super::syscall_slow_event_seq_on_cpu(&cpu_a);
        let seq_b_before = super::syscall_slow_event_seq_on_cpu(&cpu_b);

        super::bump_tg_syscall_slow_event_seq(colliding);
        assert_eq!(
            super::tg_syscall_slow_event_seq(slot),
            tg_before.wrapping_add(1),
            "modulo-1024 colliding bucket must conservatively advance both observers"
        );
        assert_eq!(
            super::syscall_slow_event_seq_on_cpu(&cpu_a),
            seq_a_before.wrapping_add(1)
        );
        assert_eq!(
            super::syscall_slow_event_seq_on_cpu(&cpu_b),
            seq_b_before.wrapping_add(1)
        );
    }

    #[test]
    fn early_boot_bsp_preemptible_predicate_checks_all_flags() {
        assert!(super::is_non_irq_preemptible_bsp(0, false, false, true));
        assert!(!super::is_non_irq_preemptible_bsp(1, false, false, true));
        assert!(!super::is_non_irq_preemptible_bsp(0, true, false, true));
        assert!(!super::is_non_irq_preemptible_bsp(0, false, true, true));
        assert!(!super::is_non_irq_preemptible_bsp(0, false, false, false));
    }

    #[test]
    fn preempt_and_irq_nesting_balance_and_underflow_panics() {
        let cpu = super::PerCpuData::new();
        assert!(cpu.preemptible());
        assert!(!cpu.in_irq());

        assert_eq!(cpu.preempt_disable(), 1);
        assert!(!cpu.preemptible());
        assert_eq!(cpu.preempt_disable(), 2);
        cpu.irq_enter();
        assert!(cpu.in_irq());
        cpu.irq_enter();
        cpu.irq_exit();
        assert!(cpu.in_irq());
        cpu.irq_exit();
        assert!(!cpu.in_irq());
        assert!(!cpu.preemptible());
        assert_eq!(cpu.preempt_enable(), 1);
        assert!(!cpu.preemptible());
        assert_eq!(cpu.preempt_enable(), 0);
        assert!(cpu.preemptible());
    }

    #[test]
    #[should_panic(expected = "preempt_enable called with count already 0")]
    fn preempt_enable_panics_on_underflow_at_zero() {
        let cpu = super::PerCpuData::new();
        let _ = cpu.preempt_enable();
    }

    #[test]
    #[should_panic(expected = "irq_exit called with count already 0")]
    fn irq_exit_panics_on_underflow_at_zero() {
        let cpu = super::PerCpuData::new();
        cpu.irq_exit();
    }
}
