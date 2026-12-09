//! Dynamic `int3` (`0xCC`) kprobe / uprobe text-patching and single-step engine.
//!
//! Architecture:
//! - **W^X-preserving kernel `.text` patching**: kernel code pages remain `R-X`
//!   at all times; single-byte `0xCC` / `orig_byte` updates go through the RW+NX
//!   direct physical map alias resolved from the active CR3 page tables.
//! - **Private COW user `.text` patching**: uprobe installation breaks CoW on
//!   private executable user pages (matching `PTRACE_POKETEXT` invariants, never
//!   touching `[vvar]/[vdso]`, `memfd_secret`, or shared read-only mappings)
//!   while keeping the user PTE strictly `R-X`.
//! - **Lock-free / IST-safe `#BP` & `#DB` dispatch**: `#BP` and `#DB` run on
//!   paranoid IST stacks with `IF=0`. Probe slots use fixed-size static arrays
//!   with tiny IRQ-disabled per-slot `step_lock` critical sections (zero heap
//!   allocations, zero `Process`/`MmState` locks in `#BP`/`#DB`), and a per-slot
//!   `stepping_count` counter so multiple CPUs/threads hitting the same probe
//!   concurrently never corrupt instructions or deadlock across `IRETQ`.
//! - **Per-CPU recursion guard**: `enter_bpf_prog_guard(cpu)` prevents eBPF
//!   programs attached to kprobes, uprobes, or tracepoints from re-entering
//!   recursively on the same CPU.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use spin::Mutex;
use trace::probes::ProbeKind;

use crate::ebpf::BPF_STATIC_CTX_SIZE;
use crate::process::ProcessId;
use crate::syscall::SyscallError;

/// Maximum concurrently armed `int3` kernel probes.
pub const MAX_INT3_KPROBES: usize = 64;
/// Maximum concurrently armed `int3` userspace probes.
pub const MAX_INT3_UPROBES: usize = 64;
/// Maximum CPUs supported by per-CPU probe/eBPF state arrays.
const MAX_PROBE_CPUS: usize = 64;
/// Maximum concurrent Ring-3 single-step uprobe contexts.
const MAX_PENDING_UPROBE_STEPS: usize = 64;
/// Maximum blacklisted kernel address ranges (`#BP`/`#DB`/probe internals).
const MAX_BLACKLIST_RANGES: usize = 32;

/// x86_64 `int3` breakpoint opcode.
pub const INT3_OPCODE: u8 = 0xCC;
/// x86_64 `RFLAGS.TF` (Trap Flag — single-step `#DB`).
pub const RFLAGS_TF: u64 = 1 << 8;
/// x86_64 `RFLAGS.IF` (Interrupt Flag).
pub const RFLAGS_IF: u64 = 1 << 9;

const SLOT_EMPTY: u8 = 0;
const SLOT_ARMED: u8 = 1;
const SLOT_DISARMING: u8 = 2;

/// Register snapshot passed from `#BP` (`breakpoint_handler`) into kprobe/uprobe
/// and attached `BPF_PROG_TYPE_KPROBE` programs.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbePtRegs {
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub r8: u64,
    pub r9: u64,
    pub rax: u64,
    pub rip: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

impl ProbePtRegs {
    /// Pack primary x86_64 ABI registers `[rdi, rsi, rdx, rcx, r8, r9, rax, rip]`
    /// into the 64-byte `BPF_STATIC_CTX_SIZE` context buffer.
    pub fn to_bpf_ctx(&self) -> [u8; BPF_STATIC_CTX_SIZE] {
        let mut buf = [0u8; BPF_STATIC_CTX_SIZE];
        buf[0..8].copy_from_slice(&self.rdi.to_ne_bytes());
        buf[8..16].copy_from_slice(&self.rsi.to_ne_bytes());
        buf[16..24].copy_from_slice(&self.rdx.to_ne_bytes());
        buf[24..32].copy_from_slice(&self.rcx.to_ne_bytes());
        buf[32..40].copy_from_slice(&self.r8.to_ne_bytes());
        buf[40..48].copy_from_slice(&self.r9.to_ne_bytes());
        buf[48..56].copy_from_slice(&self.rax.to_ne_bytes());
        buf[56..64].copy_from_slice(&self.rip.to_ne_bytes());
        buf
    }
}

/// Outcome of `#DB` (`debug_handler`) Ring-3 uprobe single-step restoration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UprobeStepOutcome {
    /// `#DB` did not belong to an active uprobe single-step.
    NotHandled,
    /// `#DB` completed a uprobe single-step and restored `TF=0` (consume trap).
    Handled,
    /// `#DB` completed a uprobe single-step, but `TF=1` was already set (e.g.
    /// `PTRACE_SINGLESTEP`); forward to the ptrace `#DB` handler.
    HandledForwardToPtrace,
}

// ============================================================================
// Per-CPU eBPF Recursion Guard (`bpf_prog_active`)
// ============================================================================

static BPF_PROG_ACTIVE: [AtomicU32; MAX_PROBE_CPUS] = [const { AtomicU32::new(0) }; MAX_PROBE_CPUS];

/// RAII per-CPU recursion guard ensuring an eBPF program cannot recursively
/// re-enter another tracing/probe eBPF program on the same CPU.
pub struct BpfProgActiveGuard {
    cpu: usize,
}

impl Drop for BpfProgActiveGuard {
    #[inline]
    fn drop(&mut self) {
        BPF_PROG_ACTIVE[self.cpu].store(0, Ordering::Release);
    }
}

/// Attempt to enter an eBPF execution section on `cpu_id`.
/// Returns `None` if an eBPF program is already active on this CPU.
#[inline]
pub fn enter_bpf_prog_guard(cpu_id: usize) -> Option<BpfProgActiveGuard> {
    let idx = cpu_id.min(MAX_PROBE_CPUS - 1);
    if BPF_PROG_ACTIVE[idx]
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        Some(BpfProgActiveGuard { cpu: idx })
    } else {
        None
    }
}

// ============================================================================
// Kprobe Blacklist & Instruction Safety Validator
// ============================================================================

struct BlacklistRange {
    start: AtomicU64,
    end: AtomicU64,
}

impl BlacklistRange {
    const fn empty() -> Self {
        Self {
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
        }
    }
}

static KPROBE_BLACKLIST: [BlacklistRange; MAX_BLACKLIST_RANGES] =
    [const { BlacklistRange::empty() }; MAX_BLACKLIST_RANGES];
static KPROBE_BLACKLIST_LEN: AtomicUsize = AtomicUsize::new(0);

/// Register a kernel `.text` address range `[start, end)` that must never be
/// patched by kprobes (e.g., `#BP`/`#DB`/`#NMI`/`#PF` handlers and probe internals).
pub fn register_kprobe_blacklist_range(start: u64, end: u64) {
    if start == 0 || end <= start {
        return;
    }
    let idx = KPROBE_BLACKLIST_LEN.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        if cur < MAX_BLACKLIST_RANGES {
            Some(cur + 1)
        } else {
            None
        }
    });
    if let Ok(slot) = idx {
        KPROBE_BLACKLIST[slot].start.store(start, Ordering::Relaxed);
        KPROBE_BLACKLIST[slot].end.store(end, Ordering::Release);
    }
}

fn is_kprobe_blacklisted(addr: u64) -> bool {
    let count = KPROBE_BLACKLIST_LEN
        .load(Ordering::Acquire)
        .min(MAX_BLACKLIST_RANGES);
    for slot in &KPROBE_BLACKLIST[..count] {
        let end = slot.end.load(Ordering::Acquire);
        let start = slot.start.load(Ordering::Relaxed);
        if end > start && addr >= start && addr < end {
            return true;
        }
    }
    false
}

/// Validate that the initial opcode bytes at a probe target are safe to
/// patch with `0xCC` (`int3`) and single-step in-place under `RFLAGS.TF`.
#[inline]
pub fn is_probe_opcode_safe(b0: u8, b1: Option<u8>) -> bool {
    match b0 {
        INT3_OPCODE // already int3 / livepatch / debugger breakpoint
        | 0xCF // iret / iretq
        | 0x9C // pushf / pushfq
        | 0x9D // popf / popfq (would clobber TF/IF)
        | 0xFA // cli
        | 0xFB // sti
        | 0xCD // int imm8
        | 0xCE // into
        | 0xF1 // icebp / int1
        | 0xF4 // hlt
        => false,
        0x0F => !matches!(b1, Some(0x01 | 0x05 | 0x07 | 0x34 | 0x35)),
        _ => true,
    }
}

// ============================================================================
// Dedicated Safe Self-Test Target & Boot Symbol Registration
// ============================================================================

/// Safe, exported kernel `.text` function for runtime kprobe `int3` verification.
/// Its entry instruction is a regular arithmetic/register op safe to patch and single-step.
#[inline(never)]
#[no_mangle]
pub extern "C" fn kprobe_selftest_target(arg0: u64, arg1: u64) -> u64 {
    core::hint::black_box(arg0.wrapping_add(arg1))
}

/// Initialize the dynamic probe subsystem at boot:
/// - Register core kernel symbols in `trace::probes`.
/// - Blacklist probe-dispatch internals so they can never self-probe.
/// - Wire `trace::probes` `kprobe_events`/`uprobe_events` patch hooks.
pub fn init_probe_subsystem() {
    // Blacklist internal probe dispatch functions (conservatively 4 KiB window each
    // around entrypoints so no caller can plant `int3` inside `#BP`/`#DB` dispatch).
    let internal_fns: [u64; 6] = [
        handle_kprobe_breakpoint as *const () as usize as u64,
        handle_kprobe_singlestep as *const () as usize as u64,
        handle_uprobe_breakpoint as *const () as usize as u64,
        handle_uprobe_singlestep as *const () as usize as u64,
        patch_code_byte_atomic as *const () as usize as u64,
        enter_bpf_prog_guard as *const () as usize as u64,
    ];
    for fn_addr in internal_fns {
        if fn_addr != 0 {
            register_kprobe_blacklist_range(fn_addr, fn_addr.saturating_add(4096));
        }
    }

    // Export safe kernel symbols resolvable by `kprobe_events` and `perf_event_open(PERF_TYPE_KPROBE)`.
    trace::probes::register_kernel_symbol(
        "kprobe_selftest_target",
        kprobe_selftest_target as *const () as usize as u64,
    );
    crate::syscall::register_syscall_kprobe_symbols();

    // Connect `/sys/kernel/tracing/kprobe_events` & `uprobe_events` to live `int3` patching.
    trace::probes::set_kprobe_patch_hooks(on_tracefs_kprobe_install, on_tracefs_kprobe_remove);
    trace::probes::set_uprobe_patch_hooks(on_tracefs_uprobe_install, on_tracefs_uprobe_remove);
}

fn on_tracefs_kprobe_install(name: &str, symbol: &str, offset: u64, kind: ProbeKind) {
    if let Some(addr) = trace::probes::resolve_kprobe_target_addr(symbol, offset) {
        let _ = install_int3_kprobe(name, symbol, addr, kind, 0);
    }
}

fn on_tracefs_kprobe_remove(name: &str) {
    let _ = remove_int3_kprobe_by_name(name);
}

fn on_tracefs_uprobe_install(_name: &str, _binary_path: &str, _offset: u64, _kind: ProbeKind) {
    // Process-scoped uprobes are installed when opened via `perf_event_open(PERF_TYPE_UPROBE)`
    // or explicitly attached to a target PID; tracefs entries remain active for `dispatch_uprobe`.
}

fn on_tracefs_uprobe_remove(name: &str) {
    let _ = remove_int3_uprobe_by_name(name);
}

// ============================================================================
// Low-Level W^X-Safe Atomic Byte Patching & Hosted Test Harness
// ============================================================================

#[inline(never)]
unsafe fn patch_code_byte_atomic(alias_va: u64, byte: u8) {
    let p = alias_va as *const AtomicU8;
    (*p).store(byte, Ordering::SeqCst);
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        // Serializing fence after 1-byte code modification (Intel SDM §8.1.3).
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
}

#[inline]
fn next_probe_slot_id() -> Result<u64, SyscallError> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| SyscallError::EOVERFLOW)
}

#[cfg(not(target_os = "none"))]
static HOSTED_TEXT_RANGE: Mutex<Option<(u64, usize)>> = Mutex::new(None);

#[cfg(test)]
pub(crate) static HOSTED_PROBE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn set_hosted_text_range_for_test(range: Option<(u64, usize)>) {
    *HOSTED_TEXT_RANGE.lock() = range;
}

#[cfg(not(target_os = "none"))]
fn resolve_hosted_alias(addr: u64) -> Option<u64> {
    let guard = HOSTED_TEXT_RANGE.lock();
    let (base, len) = (*guard)?;
    if addr >= base && addr < base.saturating_add(len as u64) {
        Some(addr)
    } else {
        None
    }
}

/// Resolve a validated kernel `.text` virtual address into its RW+NX direct-map
/// alias address without ever marking kernel `.text` writable.
fn validate_and_resolve_kprobe_alias(addr: u64) -> Result<(u64, u8), SyscallError> {
    if is_kprobe_blacklisted(addr) {
        return Err(SyscallError::EACCES);
    }

    #[cfg(target_os = "none")]
    {
        use x86_64::structures::paging::PageTableFlags;
        use x86_64::{PhysAddr, VirtAddr};

        const PHYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
        let layout = security::get_kernel_layout();
        let text_end = layout.text_start.saturating_add(layout.text_size);
        if layout.text_size == 0 || addr < layout.text_start || addr >= text_end {
            return Err(SyscallError::EACCES);
        }

        let (cr3_frame, _) = x86_64::registers::control::Cr3::read();
        let cr3_phys = cr3_frame.start_address().as_u64();
        let read_pte = |table_phys: u64, idx: usize| -> Option<(PageTableFlags, u64)> {
            let phys = PhysAddr::try_new(table_phys).ok()?;
            let table_va = mm::page_table::try_phys_to_virt(phys, 4096)?.as_u64();
            let entry_va = table_va.checked_add((idx as u64) * 8)? as usize;
            let raw = crate::usercopy::probe_read_kernel_u64_ex(entry_va)?;
            Some((
                PageTableFlags::from_bits_truncate(raw),
                raw & PHYS_ADDR_MASK,
            ))
        };

        let v = VirtAddr::try_new(addr).map_err(|_| SyscallError::EINVAL)?;
        let (f4, p3_phys) =
            read_pte(cr3_phys, usize::from(v.p4_index())).ok_or(SyscallError::EFAULT)?;
        if !f4.contains(PageTableFlags::PRESENT) || f4.contains(PageTableFlags::HUGE_PAGE) {
            return Err(SyscallError::EFAULT);
        }
        let (f3, p2_phys) =
            read_pte(p3_phys, usize::from(v.p3_index())).ok_or(SyscallError::EFAULT)?;
        if !f3.contains(PageTableFlags::PRESENT) {
            return Err(SyscallError::EFAULT);
        }
        let leaf_phys = if f3.contains(PageTableFlags::HUGE_PAGE) {
            if f3.contains(PageTableFlags::NO_EXECUTE) || f3.contains(PageTableFlags::NO_CACHE) {
                return Err(SyscallError::EACCES);
            }
            (p2_phys & !0x3fff_ffff) | (addr & 0x3fff_ffff)
        } else {
            let (f2, p1_phys) =
                read_pte(p2_phys, usize::from(v.p2_index())).ok_or(SyscallError::EFAULT)?;
            if !f2.contains(PageTableFlags::PRESENT) {
                return Err(SyscallError::EFAULT);
            }
            if f2.contains(PageTableFlags::HUGE_PAGE) {
                if f2.contains(PageTableFlags::NO_EXECUTE) || f2.contains(PageTableFlags::NO_CACHE)
                {
                    return Err(SyscallError::EACCES);
                }
                (p1_phys & !0x1f_ffff) | (addr & 0x1f_ffff)
            } else {
                let (f1, page_phys) =
                    read_pte(p1_phys, usize::from(v.p1_index())).ok_or(SyscallError::EFAULT)?;
                if !f1.contains(PageTableFlags::PRESENT) {
                    return Err(SyscallError::EFAULT);
                }
                if f1.contains(PageTableFlags::NO_EXECUTE) || f1.contains(PageTableFlags::NO_CACHE)
                {
                    return Err(SyscallError::EACCES);
                }
                page_phys | (addr & 0xfff)
            }
        };

        let phys = PhysAddr::try_new(leaf_phys).map_err(|_| SyscallError::EFAULT)?;
        let alias_va = mm::page_table::try_phys_to_virt(phys, 1)
            .ok_or(SyscallError::EFAULT)?
            .as_u64();

        let b0 =
            crate::usercopy::probe_read_kernel_u8_ex(addr as usize).ok_or(SyscallError::EFAULT)?;
        let b1 = if addr.saturating_add(1) < text_end {
            crate::usercopy::probe_read_kernel_u8_ex((addr + 1) as usize)
        } else {
            None
        };
        if b0 == INT3_OPCODE {
            return Err(SyscallError::EBUSY);
        }
        if !is_probe_opcode_safe(b0, b1) {
            return Err(SyscallError::EINVAL);
        }
        Ok((alias_va, b0))
    }

    #[cfg(not(target_os = "none"))]
    {
        let alias_va = resolve_hosted_alias(addr).ok_or(SyscallError::EACCES)?;
        let b0 = unsafe { core::ptr::read_volatile(alias_va as *const u8) };
        let b1 = resolve_hosted_alias(addr.saturating_add(1))
            .map(|a| unsafe { core::ptr::read_volatile(a as *const u8) });
        if b0 == INT3_OPCODE {
            return Err(SyscallError::EBUSY);
        }
        if !is_probe_opcode_safe(b0, b1) {
            return Err(SyscallError::EINVAL);
        }
        Ok((alias_va, b0))
    }
}

/// Lock-free CR3 translation for Ring-3 uprobe `#BP`/`#DB` single-stepping.
/// Verifies that the active CR3 still maps `user_va` to `expected_phys` with
/// `PRESENT | USER_ACCESSIBLE | !NO_EXECUTE` before returning its direct-map alias.
fn resolve_active_user_uprobe_alias(user_va: u64, expected_phys: u64) -> Option<u64> {
    #[cfg(target_os = "none")]
    {
        use x86_64::structures::paging::PageTableFlags;
        use x86_64::{PhysAddr, VirtAddr};

        const PHYS_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
        if user_va >= 0x0000_8000_0000_0000 {
            return None;
        }
        let (cr3_frame, _) = x86_64::registers::control::Cr3::read();
        let cr3_phys = cr3_frame.start_address().as_u64();
        let read_pte = |table_phys: u64, idx: usize| -> Option<(PageTableFlags, u64)> {
            let phys = PhysAddr::try_new(table_phys).ok()?;
            let table_va = mm::page_table::try_phys_to_virt(phys, 4096)?.as_u64();
            let entry_va = table_va.checked_add((idx as u64) * 8)? as usize;
            let raw = crate::usercopy::probe_read_kernel_u64_ex(entry_va)?;
            Some((
                PageTableFlags::from_bits_truncate(raw),
                raw & PHYS_ADDR_MASK,
            ))
        };
        let v = VirtAddr::try_new(user_va).ok()?;
        let req = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        let (f4, p3_phys) = read_pte(cr3_phys, usize::from(v.p4_index()))?;
        if !f4.contains(req) || f4.contains(PageTableFlags::HUGE_PAGE) {
            return None;
        }
        let (f3, p2_phys) = read_pte(p3_phys, usize::from(v.p3_index()))?;
        if !f3.contains(req) || f3.contains(PageTableFlags::HUGE_PAGE) {
            return None;
        }
        let (f2, p1_phys) = read_pte(p2_phys, usize::from(v.p2_index()))?;
        if !f2.contains(req) || f2.contains(PageTableFlags::HUGE_PAGE) {
            return None;
        }
        let (f1, page_phys) = read_pte(p1_phys, usize::from(v.p1_index()))?;
        if !f1.contains(req) || f1.contains(PageTableFlags::NO_EXECUTE) {
            return None;
        }
        let full_phys = page_phys | (user_va & 0xfff);
        if full_phys != expected_phys {
            return None;
        }
        let phys = PhysAddr::try_new(full_phys).ok()?;
        Some(mm::page_table::try_phys_to_virt(phys, 1)?.as_u64())
    }

    #[cfg(not(target_os = "none"))]
    {
        if expected_phys != 0 && expected_phys == user_va {
            resolve_hosted_alias(user_va)
        } else {
            None
        }
    }
}

/// Disable local interrupts for a tiny non-allocating critical section and
/// return whether `IF` was previously set.
#[inline]
fn save_and_disable_irq() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        let enabled = x86_64::instructions::interrupts::are_enabled();
        if enabled {
            x86_64::instructions::interrupts::disable();
        }
        enabled
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        false
    }
}

#[inline]
fn restore_irq(was_enabled: bool) {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    if was_enabled {
        x86_64::instructions::interrupts::enable();
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    let _ = was_enabled;
}

// ============================================================================
// Kprobe `int3` Slots & Per-CPU Single-Step State
// ============================================================================

struct KprobeInt3Slot {
    /// Tiny IRQ-disabled spinlock protecting `state`, `stepping_cpus`, and the
    /// 1-byte `orig_byte`/`0xCC` writes. Never held across `IRETQ` or callbacks.
    step_lock: Mutex<()>,
    state: AtomicU8,
    id: AtomicU64,
    addr: AtomicU64,
    alias_va: AtomicU64,
    orig_byte: AtomicU8,
    kind: AtomicU8,
    stepping_cpus: AtomicU32,
    in_flight: AtomicU32,
    hits: AtomicU64,
    nmissed: AtomicU64,
    perf_event_id: AtomicU64,
    name_len: AtomicU8,
    symbol_len: AtomicU8,
    name: Mutex<[u8; 32]>,
    symbol: Mutex<[u8; 64]>,
}

impl KprobeInt3Slot {
    const fn empty() -> Self {
        Self {
            step_lock: Mutex::new(()),
            state: AtomicU8::new(SLOT_EMPTY),
            id: AtomicU64::new(0),
            addr: AtomicU64::new(0),
            alias_va: AtomicU64::new(0),
            orig_byte: AtomicU8::new(0),
            kind: AtomicU8::new(0),
            stepping_cpus: AtomicU32::new(0),
            in_flight: AtomicU32::new(0),
            hits: AtomicU64::new(0),
            nmissed: AtomicU64::new(0),
            perf_event_id: AtomicU64::new(0),
            name_len: AtomicU8::new(0),
            symbol_len: AtomicU8::new(0),
            name: Mutex::new([0u8; 32]),
            symbol: Mutex::new([0u8; 64]),
        }
    }
}

struct PendingKprobeStep {
    active: AtomicBool,
    slot_idx: AtomicUsize,
    addr: AtomicU64,
    saved_if: AtomicBool,
    saved_tf: AtomicBool,
}

impl PendingKprobeStep {
    const fn empty() -> Self {
        Self {
            active: AtomicBool::new(false),
            slot_idx: AtomicUsize::new(0),
            addr: AtomicU64::new(0),
            saved_if: AtomicBool::new(false),
            saved_tf: AtomicBool::new(false),
        }
    }
}

static KPROBE_ADMIN_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_INT3_KPROBES: AtomicUsize = AtomicUsize::new(0);
static KPROBE_SLOTS: [KprobeInt3Slot; MAX_INT3_KPROBES] =
    [const { KprobeInt3Slot::empty() }; MAX_INT3_KPROBES];
static PENDING_KPROBE_STEP: [PendingKprobeStep; MAX_PROBE_CPUS] =
    [const { PendingKprobeStep::empty() }; MAX_PROBE_CPUS];
static KPROBE_IN_HANDLER: [AtomicBool; MAX_PROBE_CPUS] =
    [const { AtomicBool::new(false) }; MAX_PROBE_CPUS];

/// Fast lock-free check for `#BP` Ring-0 entry.
#[inline]
pub fn has_active_int3_kprobes() -> bool {
    ACTIVE_INT3_KPROBES.load(Ordering::Relaxed) != 0
}

/// Install and arm a real `int3` (`0xCC`) kprobe at validated kernel `.text` address `addr`.
/// Returns the unique kprobe slot ID on success.
pub fn install_int3_kprobe(
    name: &str,
    symbol: &str,
    addr: u64,
    kind: ProbeKind,
    perf_event_id: u64,
) -> Result<u64, SyscallError> {
    let _admin = KPROBE_ADMIN_LOCK.lock();

    // Prevent duplicate `int3` installation on the exact same address.
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.addr.load(Ordering::Acquire) == addr
        {
            return Err(SyscallError::EBUSY);
        }
    }

    let (alias_va, orig_byte) = validate_and_resolve_kprobe_alias(addr)?;
    let slot_id = next_probe_slot_id()?;

    let slot = KPROBE_SLOTS
        .iter()
        .find(|s| s.state.load(Ordering::Acquire) == SLOT_EMPTY)
        .ok_or(SyscallError::ENOSPC)?;

    {
        let mut nbuf = slot.name.lock();
        nbuf.fill(0);
        let nlen = name.len().min(nbuf.len());
        nbuf[..nlen].copy_from_slice(&name.as_bytes()[..nlen]);
        slot.name_len.store(nlen as u8, Ordering::Relaxed);
    }
    {
        let mut sbuf = slot.symbol.lock();
        sbuf.fill(0);
        let slen = symbol.len().min(sbuf.len());
        sbuf[..slen].copy_from_slice(&symbol.as_bytes()[..slen]);
        slot.symbol_len.store(slen as u8, Ordering::Relaxed);
    }

    let was_irq = save_and_disable_irq();
    {
        let _step = slot.step_lock.lock();
        slot.id.store(slot_id, Ordering::Relaxed);
        slot.addr.store(addr, Ordering::Relaxed);
        slot.alias_va.store(alias_va, Ordering::Relaxed);
        slot.orig_byte.store(orig_byte, Ordering::Relaxed);
        slot.kind.store(
            match kind {
                ProbeKind::Entry => 0,
                ProbeKind::Return => 1,
            },
            Ordering::Relaxed,
        );
        slot.stepping_cpus.store(0, Ordering::Relaxed);
        slot.in_flight.store(0, Ordering::Relaxed);
        slot.hits.store(0, Ordering::Relaxed);
        slot.nmissed.store(0, Ordering::Relaxed);
        slot.perf_event_id.store(perf_event_id, Ordering::Relaxed);
        slot.state.store(SLOT_ARMED, Ordering::Release);
        // lint-fetch-add: allow (bounded by MAX_INT3_KPROBES = 64)
        ACTIVE_INT3_KPROBES.fetch_add(1, Ordering::AcqRel);
        unsafe {
            patch_code_byte_atomic(alias_va, INT3_OPCODE);
        }
    }
    restore_irq(was_irq);
    Ok(slot_id)
}

fn disarm_kprobe_slot(slot: &KprobeInt3Slot) -> Result<(), SyscallError> {
    let was_irq = save_and_disable_irq();
    let ok = {
        let _step = slot.step_lock.lock();
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED {
            false
        } else {
            slot.state.store(SLOT_DISARMING, Ordering::Release);
            // If no CPU is currently single-stepping (where `orig_byte` is already
            // restored in place), restore `orig_byte` now.
            if slot.stepping_cpus.load(Ordering::Acquire) == 0 {
                let alias_va = slot.alias_va.load(Ordering::Acquire);
                let orig = slot.orig_byte.load(Ordering::Acquire);
                unsafe {
                    patch_code_byte_atomic(alias_va, orig);
                }
            }
            true
        }
    };
    restore_irq(was_irq);
    if !ok {
        return Err(SyscallError::ENOENT);
    }

    // Drain any in-flight `#BP` handlers or single-stepping CPUs before freeing slot.
    for _ in 0..100_000 {
        if slot.in_flight.load(Ordering::Acquire) == 0
            && slot.stepping_cpus.load(Ordering::Acquire) == 0
        {
            break;
        }
        core::hint::spin_loop();
    }

    let was_irq2 = save_and_disable_irq();
    {
        let _step = slot.step_lock.lock();
        // Ensure `orig_byte` is definitely in place once all steppers drained.
        let alias_va = slot.alias_va.load(Ordering::Acquire);
        let orig = slot.orig_byte.load(Ordering::Acquire);
        if alias_va != 0 {
            unsafe {
                patch_code_byte_atomic(alias_va, orig);
            }
        }
        slot.addr.store(0, Ordering::Relaxed);
        slot.alias_va.store(0, Ordering::Relaxed);
        slot.id.store(0, Ordering::Relaxed);
        slot.perf_event_id.store(0, Ordering::Relaxed);
        slot.state.store(SLOT_EMPTY, Ordering::Release);
        let _ = ACTIVE_INT3_KPROBES
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
    }
    restore_irq(was_irq2);
    Ok(())
}

/// Remove and unpatch an armed `int3` kprobe by its slot ID.
pub fn remove_int3_kprobe(slot_id: u64) -> Result<(), SyscallError> {
    if slot_id == 0 {
        return Err(SyscallError::ENOENT);
    }
    let _admin = KPROBE_ADMIN_LOCK.lock();
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return disarm_kprobe_slot(slot);
        }
    }
    Err(SyscallError::ENOENT)
}

/// Remove and unpatch an armed `int3` kprobe by its `kprobe_events` name.
pub fn remove_int3_kprobe_by_name(name: &str) -> Result<(), SyscallError> {
    let _admin = KPROBE_ADMIN_LOCK.lock();
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED {
            continue;
        }
        let nlen = slot.name_len.load(Ordering::Relaxed) as usize;
        let matches = {
            let nbuf = slot.name.lock();
            nlen <= nbuf.len() && &nbuf[..nlen] == name.as_bytes()
        };
        if matches {
            return disarm_kprobe_slot(slot);
        }
    }
    Err(SyscallError::ENOENT)
}

/// Return hit count for an armed kprobe slot ID.
pub fn kprobe_slot_hits(slot_id: u64) -> u64 {
    for slot in KPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return slot.hits.load(Ordering::Acquire);
        }
    }
    0
}

/// Handle a Ring-0 `#BP` (`int3`) exception.
///
/// Called from `arch::interrupts::breakpoint_handler` with `IF=0` on the `#BP` IST stack.
/// If `rip_after_int3 - 1` matches an armed kprobe:
/// 1. Dispatches `trace::probes::dispatch_kprobe` and any attached eBPF program.
/// 2. Temporarily restores `orig_byte` (refcounted across concurrent CPUs).
/// 3. Arms `PendingKprobeStep[cpu]`, sets `TF=1`, clears `IF=0`, and returns `Some(probe_addr)`
///    so the caller rewinds `RIP` to execute the original instruction once.
#[inline(never)]
pub fn handle_kprobe_breakpoint(
    rip_after_int3: u64,
    regs: &ProbePtRegs,
    rflags: &mut u64,
) -> Option<u64> {
    if !has_active_int3_kprobes() {
        return None;
    }
    let probe_addr = rip_after_int3.wrapping_sub(1);
    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);

    let mut matched_idx = None;
    for (idx, slot) in KPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.addr.load(Ordering::Acquire) == probe_addr
        {
            matched_idx = Some(idx);
            break;
        }
    }
    let slot_idx = matched_idx?;
    let slot = &KPROBE_SLOTS[slot_idx];

    let (slot_id, perf_event_id, kind_raw) = {
        let _step = slot.step_lock.lock();
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED
            || slot.addr.load(Ordering::Acquire) != probe_addr
        {
            return None;
        }
        // lint-fetch-add: allow (bounded by CPU count <= 64)
        let prev_steppers = slot.stepping_cpus.fetch_add(1, Ordering::AcqRel);
        if prev_steppers == 0 {
            let alias_va = slot.alias_va.load(Ordering::Acquire);
            let orig = slot.orig_byte.load(Ordering::Acquire);
            unsafe {
                patch_code_byte_atomic(alias_va, orig);
            }
        }
        // lint-fetch-add: allow (bounded by CPU count <= 64)
        slot.in_flight.fetch_add(1, Ordering::AcqRel);
        // lint-fetch-add: allow (monotonic u64 hit counter)
        slot.hits.fetch_add(1, Ordering::Relaxed);
        (
            slot.id.load(Ordering::Acquire),
            slot.perf_event_id.load(Ordering::Acquire),
            slot.kind.load(Ordering::Relaxed),
        )
    };

    // Guard against nested kprobes on the same CPU.
    if KPROBE_IN_HANDLER[cpu]
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        let mut sym_copy = [0u8; 64];
        let mut sym_len = 0usize;
        if let Some(sbuf) = slot.symbol.try_lock() {
            sym_len = (slot.symbol_len.load(Ordering::Relaxed) as usize).min(sym_copy.len());
            sym_copy[..sym_len].copy_from_slice(&sbuf[..sym_len]);
        }
        let sym_str = core::str::from_utf8(&sym_copy[..sym_len]).unwrap_or("");
        let kind = if kind_raw == 0 {
            ProbeKind::Entry
        } else {
            ProbeKind::Return
        };
        let pid = crate::process::current_pid_on_cpu(cpu).unwrap_or(0) as u64;
        if !sym_str.is_empty() {
            let _ = trace::probes::dispatch_kprobe(sym_str, kind, pid, regs.rdi, regs.rsi);
        }
        let mut fixed_regs = *regs;
        fixed_regs.rip = probe_addr;
        crate::syscall::uring_security::dispatch_probe_bpf_and_perf(
            false,
            slot_id,
            perf_event_id,
            probe_addr,
            pid,
            cpu as u32,
            &fixed_regs,
        );
        KPROBE_IN_HANDLER[cpu].store(false, Ordering::Release);
    } else {
        // lint-fetch-add: allow (monotonic u64 nmissed counter)
        slot.nmissed.fetch_add(1, Ordering::Relaxed);
    }

    let _ = slot
        .in_flight
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));

    let pending = &PENDING_KPROBE_STEP[cpu];
    if pending.active.load(Ordering::Acquire) {
        // Already stepping on this CPU (nested fault): leave `orig_byte` restored
        // and decrement our extra stepper refcount to avoid overwriting outer step.
        let _step = slot.step_lock.lock();
        let _ = slot
            .stepping_cpus
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
        return Some(probe_addr);
    }

    let saved_if = (*rflags & RFLAGS_IF) != 0;
    let saved_tf = (*rflags & RFLAGS_TF) != 0;
    pending.slot_idx.store(slot_idx, Ordering::Relaxed);
    pending.addr.store(probe_addr, Ordering::Relaxed);
    pending.saved_if.store(saved_if, Ordering::Relaxed);
    pending.saved_tf.store(saved_tf, Ordering::Relaxed);
    pending.active.store(true, Ordering::Release);

    // Execute the original instruction atomically (IF=0, TF=1) -> `#DB`.
    *rflags = (*rflags | RFLAGS_TF) & !RFLAGS_IF;
    Some(probe_addr)
}

/// Complete a Ring-0 kprobe single-step `#DB` trap on the current CPU:
/// decrements `stepping_cpus`, re-arms `0xCC` if `1 -> 0` and still armed,
/// and restores `TF`/`IF` in `rflags`.
#[inline(never)]
pub fn handle_kprobe_singlestep(rflags: &mut u64) -> bool {
    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);
    let pending = &PENDING_KPROBE_STEP[cpu];
    if !pending.active.swap(false, Ordering::AcqRel) {
        return false;
    }

    let slot_idx = pending.slot_idx.load(Ordering::Relaxed);
    let saved_if = pending.saved_if.load(Ordering::Relaxed);
    let saved_tf = pending.saved_tf.load(Ordering::Relaxed);

    if let Some(slot) = KPROBE_SLOTS.get(slot_idx) {
        let _step = slot.step_lock.lock();
        let prev = slot
            .stepping_cpus
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1))
            .unwrap_or(0);
        if prev == 1 && slot.state.load(Ordering::Acquire) == SLOT_ARMED {
            let alias_va = slot.alias_va.load(Ordering::Acquire);
            if alias_va != 0 {
                unsafe {
                    patch_code_byte_atomic(alias_va, INT3_OPCODE);
                }
            }
        }
    }

    if saved_tf {
        *rflags |= RFLAGS_TF;
    } else {
        *rflags &= !RFLAGS_TF;
    }
    if saved_if {
        *rflags |= RFLAGS_IF;
    } else {
        *rflags &= !RFLAGS_IF;
    }
    true
}

// ============================================================================
// Uprobe `int3` Slots, COW Patching & Ring-3 Single-Step State
// ============================================================================

struct UprobeInt3Slot {
    step_lock: Mutex<()>,
    state: AtomicU8,
    id: AtomicU64,
    pid: AtomicU64,
    user_va: AtomicU64,
    pinned_phys: AtomicU64,
    file_offset: AtomicU64,
    orig_byte: AtomicU8,
    kind: AtomicU8,
    stepping_threads: AtomicU32,
    in_flight: AtomicU32,
    hits: AtomicU64,
    perf_event_id: AtomicU64,
    name_len: AtomicU8,
    path_len: AtomicU8,
    name: Mutex<[u8; 32]>,
    binary_path: Mutex<[u8; 128]>,
}

impl UprobeInt3Slot {
    const fn empty() -> Self {
        Self {
            step_lock: Mutex::new(()),
            state: AtomicU8::new(SLOT_EMPTY),
            id: AtomicU64::new(0),
            pid: AtomicU64::new(0),
            user_va: AtomicU64::new(0),
            pinned_phys: AtomicU64::new(0),
            file_offset: AtomicU64::new(0),
            orig_byte: AtomicU8::new(0),
            kind: AtomicU8::new(0),
            stepping_threads: AtomicU32::new(0),
            in_flight: AtomicU32::new(0),
            hits: AtomicU64::new(0),
            perf_event_id: AtomicU64::new(0),
            name_len: AtomicU8::new(0),
            path_len: AtomicU8::new(0),
            name: Mutex::new([0u8; 32]),
            binary_path: Mutex::new([0u8; 128]),
        }
    }
}

struct PendingUprobeStep {
    active: AtomicBool,
    pid: AtomicU64,
    slot_idx: AtomicUsize,
    user_va: AtomicU64,
    saved_tf: AtomicBool,
}

impl PendingUprobeStep {
    const fn empty() -> Self {
        Self {
            active: AtomicBool::new(false),
            pid: AtomicU64::new(0),
            slot_idx: AtomicUsize::new(0),
            user_va: AtomicU64::new(0),
            saved_tf: AtomicBool::new(false),
        }
    }
}

static UPROBE_ADMIN_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_INT3_UPROBES: AtomicUsize = AtomicUsize::new(0);
static PENDING_UPROBE_STEP_COUNT: AtomicUsize = AtomicUsize::new(0);
static UPROBE_SLOTS: [UprobeInt3Slot; MAX_INT3_UPROBES] =
    [const { UprobeInt3Slot::empty() }; MAX_INT3_UPROBES];
static PENDING_UPROBE_STEPS: [PendingUprobeStep; MAX_PENDING_UPROBE_STEPS] =
    [const { PendingUprobeStep::empty() }; MAX_PENDING_UPROBE_STEPS];
static PENDING_UPROBE_STEPS_LOCK: Mutex<()> = Mutex::new(());

/// Fast lock-free check for Ring-3 `#BP` / `munmap` / `exit` / `fork`.
#[inline]
pub fn has_active_int3_uprobes() -> bool {
    ACTIVE_INT3_UPROBES.load(Ordering::Relaxed) != 0
        || PENDING_UPROBE_STEP_COUNT.load(Ordering::Relaxed) != 0
}

/// Patch 1 byte in a target process's private executable user page via COW,
/// returning `(orig_byte, physical_byte_addr)`. Leaves user PTE strictly `R-X`.
fn patch_user_code_byte_for_pid(
    target_pid: ProcessId,
    user_va: u64,
    new_byte: u8,
    expected_existing_byte: Option<u8>,
) -> Result<(u8, u64), SyscallError> {
    #[cfg(target_os = "none")]
    {
        crate::syscall::ptrace::patch_user_uprobe_byte_cow(
            target_pid,
            user_va,
            new_byte,
            expected_existing_byte,
        )
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = target_pid;
        let alias = resolve_hosted_alias(user_va).ok_or(SyscallError::EFAULT)?;
        let cur = unsafe { core::ptr::read_volatile(alias as *const u8) };
        if let Some(exp) = expected_existing_byte {
            if cur != exp {
                return Err(SyscallError::EINVAL);
            }
        } else {
            if cur == INT3_OPCODE {
                return Err(SyscallError::EBUSY);
            }
            let b1 = resolve_hosted_alias(user_va.saturating_add(1))
                .map(|a| unsafe { core::ptr::read_volatile(a as *const u8) });
            if !is_probe_opcode_safe(cur, b1) {
                return Err(SyscallError::EINVAL);
            }
        }
        unsafe {
            patch_code_byte_atomic(alias, new_byte);
        }
        Ok((cur, user_va))
    }
}

/// Install and arm a real `int3` (`0xCC`) uprobe on `(target_pid, user_va)`.
pub fn install_int3_uprobe(
    name: &str,
    target_pid: ProcessId,
    user_va: u64,
    binary_path: &str,
    file_offset: u64,
    kind: ProbeKind,
    perf_event_id: u64,
) -> Result<u64, SyscallError> {
    if user_va < 0x1000 || user_va >= 0x0000_8000_0000_0000 {
        return Err(SyscallError::EINVAL);
    }
    let _admin = UPROBE_ADMIN_LOCK.lock();

    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.pid.load(Ordering::Acquire) == target_pid as u64
            && slot.user_va.load(Ordering::Acquire) == user_va
        {
            return Err(SyscallError::EBUSY);
        }
    }

    let slot_id = next_probe_slot_id()?;
    let slot = UPROBE_SLOTS
        .iter()
        .find(|s| s.state.load(Ordering::Acquire) == SLOT_EMPTY)
        .ok_or(SyscallError::ENOSPC)?;

    // Patch `0xCC` via private COW (breaks shared text CoW safely before arming).
    let (orig_byte, pinned_phys) =
        patch_user_code_byte_for_pid(target_pid, user_va, INT3_OPCODE, None)?;

    {
        let mut nbuf = slot.name.lock();
        nbuf.fill(0);
        let nlen = name.len().min(nbuf.len());
        nbuf[..nlen].copy_from_slice(&name.as_bytes()[..nlen]);
        slot.name_len.store(nlen as u8, Ordering::Relaxed);
    }
    {
        let mut pbuf = slot.binary_path.lock();
        pbuf.fill(0);
        let plen = binary_path.len().min(pbuf.len());
        pbuf[..plen].copy_from_slice(&binary_path.as_bytes()[..plen]);
        slot.path_len.store(plen as u8, Ordering::Relaxed);
    }

    let was_irq = save_and_disable_irq();
    {
        let _step = slot.step_lock.lock();
        slot.id.store(slot_id, Ordering::Relaxed);
        slot.pid.store(target_pid as u64, Ordering::Relaxed);
        slot.user_va.store(user_va, Ordering::Relaxed);
        slot.pinned_phys.store(pinned_phys, Ordering::Relaxed);
        slot.file_offset.store(file_offset, Ordering::Relaxed);
        slot.orig_byte.store(orig_byte, Ordering::Relaxed);
        slot.kind.store(
            match kind {
                ProbeKind::Entry => 0,
                ProbeKind::Return => 1,
            },
            Ordering::Relaxed,
        );
        slot.stepping_threads.store(0, Ordering::Relaxed);
        slot.in_flight.store(0, Ordering::Relaxed);
        slot.hits.store(0, Ordering::Relaxed);
        slot.perf_event_id.store(perf_event_id, Ordering::Relaxed);
        slot.state.store(SLOT_ARMED, Ordering::Release);
        // lint-fetch-add: allow (bounded by MAX_INT3_UPROBES = 64)
        ACTIVE_INT3_UPROBES.fetch_add(1, Ordering::AcqRel);
    }
    restore_irq(was_irq);
    Ok(slot_id)
}

fn disarm_uprobe_slot(
    slot: &UprobeInt3Slot,
    restore_in_target_mm: bool,
) -> Result<(), SyscallError> {
    let (target_pid, user_va, orig_byte) = {
        let was_irq = save_and_disable_irq();
        let res = {
            let _step = slot.step_lock.lock();
            if slot.state.load(Ordering::Acquire) != SLOT_ARMED {
                None
            } else {
                slot.state.store(SLOT_DISARMING, Ordering::Release);
                Some((
                    slot.pid.load(Ordering::Acquire) as ProcessId,
                    slot.user_va.load(Ordering::Acquire),
                    slot.orig_byte.load(Ordering::Acquire),
                ))
            }
        };
        restore_irq(was_irq);
        match res {
            Some(v) => v,
            None => return Err(SyscallError::ENOENT),
        }
    };

    // Wait briefly for any in-flight `#BP` dispatch to complete.
    for _ in 0..100_000 {
        if slot.in_flight.load(Ordering::Acquire) == 0 {
            break;
        }
        core::hint::spin_loop();
    }

    // Restore original user byte safely under `Process -> MmState -> AS_PT_LOCK`
    // (no-op if the process already exited or unmapped the page).
    if restore_in_target_mm {
        let _ = patch_user_code_byte_for_pid(target_pid, user_va, orig_byte, Some(INT3_OPCODE));
    }

    // Clear any pending single-step record pointing at this slot.
    let was_irq = save_and_disable_irq();
    {
        let _plock = PENDING_UPROBE_STEPS_LOCK.lock();
        let slot_ptr = slot as *const UprobeInt3Slot as usize;
        let base_ptr = UPROBE_SLOTS.as_ptr() as usize;
        let idx = (slot_ptr - base_ptr) / core::mem::size_of::<UprobeInt3Slot>();
        for ps in PENDING_UPROBE_STEPS.iter() {
            if ps.active.load(Ordering::Acquire) && ps.slot_idx.load(Ordering::Relaxed) == idx {
                ps.active.store(false, Ordering::Release);
                let _ = PENDING_UPROBE_STEP_COUNT.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |c| c.checked_sub(1),
                );
            }
        }
    }
    {
        let _step = slot.step_lock.lock();
        slot.id.store(0, Ordering::Relaxed);
        slot.pid.store(0, Ordering::Relaxed);
        slot.user_va.store(0, Ordering::Relaxed);
        slot.pinned_phys.store(0, Ordering::Relaxed);
        slot.stepping_threads.store(0, Ordering::Relaxed);
        slot.perf_event_id.store(0, Ordering::Relaxed);
        slot.state.store(SLOT_EMPTY, Ordering::Release);
        let _ = ACTIVE_INT3_UPROBES
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
    }
    restore_irq(was_irq);
    Ok(())
}

/// Remove and unpatch an armed `int3` uprobe by its slot ID.
pub fn remove_int3_uprobe(slot_id: u64) -> Result<(), SyscallError> {
    if slot_id == 0 {
        return Err(SyscallError::ENOENT);
    }
    let _admin = UPROBE_ADMIN_LOCK.lock();
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return disarm_uprobe_slot(slot, true);
        }
    }
    Err(SyscallError::ENOENT)
}

/// Remove and unpatch armed `int3` uprobes matching a `uprobe_events` name.
pub fn remove_int3_uprobe_by_name(name: &str) -> Result<(), SyscallError> {
    let _admin = UPROBE_ADMIN_LOCK.lock();
    let mut removed = false;
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED {
            continue;
        }
        let nlen = slot.name_len.load(Ordering::Relaxed) as usize;
        let matches = {
            let nbuf = slot.name.lock();
            nlen <= nbuf.len() && &nbuf[..nlen] == name.as_bytes()
        };
        if matches {
            let _ = disarm_uprobe_slot(slot, true);
            removed = true;
        }
    }
    if removed {
        Ok(())
    } else {
        Err(SyscallError::ENOENT)
    }
}

/// Return hit count for an armed uprobe slot ID.
pub fn uprobe_slot_hits(slot_id: u64) -> u64 {
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) != SLOT_EMPTY
            && slot.id.load(Ordering::Acquire) == slot_id
        {
            return slot.hits.load(Ordering::Acquire);
        }
    }
    0
}

/// Clean up all uprobes and pending single-step state owned by `pid` on `exit` or `execve`.
pub fn cleanup_uprobes_for_pid(pid: ProcessId) {
    if !has_active_int3_uprobes() {
        return;
    }
    let _admin = UPROBE_ADMIN_LOCK.lock();
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.pid.load(Ordering::Acquire) == pid as u64
        {
            let _ = disarm_uprobe_slot(slot, false);
        }
    }
    let was_irq = save_and_disable_irq();
    {
        let _plock = PENDING_UPROBE_STEPS_LOCK.lock();
        for ps in PENDING_UPROBE_STEPS.iter() {
            if ps.active.load(Ordering::Acquire) && ps.pid.load(Ordering::Relaxed) == pid as u64 {
                ps.active.store(false, Ordering::Release);
                let _ = PENDING_UPROBE_STEP_COUNT.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |c| c.checked_sub(1),
                );
            }
        }
    }
    restore_irq(was_irq);
}

/// Clean up any armed uprobes for `pid` whose `user_va` falls inside `[start, end)` on `munmap`.
pub fn cleanup_uprobes_for_range(pid: ProcessId, start: usize, end: usize) {
    if !has_active_int3_uprobes() || end <= start {
        return;
    }
    let _admin = UPROBE_ADMIN_LOCK.lock();
    for slot in UPROBE_SLOTS.iter() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.pid.load(Ordering::Acquire) == pid as u64
        {
            let va = slot.user_va.load(Ordering::Acquire) as usize;
            if va >= start && va < end {
                let _ = disarm_uprobe_slot(slot, false);
            }
        }
    }
}

/// Strip any inherited `0xCC` uprobe bytes from a newly forked `child_pid` via COW
/// so forked children never encounter orphaned `int3` traps belonging to `parent_pid`.
pub fn cleanup_uprobes_on_fork_child(parent_pid: ProcessId, child_pid: ProcessId) {
    if !has_active_int3_uprobes() {
        return;
    }
    let mut patches: [(u64, u8); MAX_INT3_UPROBES] = [(0, 0); MAX_INT3_UPROBES];
    let mut count = 0usize;
    {
        let _admin = UPROBE_ADMIN_LOCK.lock();
        for slot in UPROBE_SLOTS.iter() {
            if slot.state.load(Ordering::Acquire) == SLOT_ARMED
                && slot.pid.load(Ordering::Acquire) == parent_pid as u64
                && count < patches.len()
            {
                patches[count] = (
                    slot.user_va.load(Ordering::Acquire),
                    slot.orig_byte.load(Ordering::Acquire),
                );
                count += 1;
            }
        }
    }
    for &(va, orig_byte) in &patches[..count] {
        let _ = patch_user_code_byte_for_pid(child_pid, va, orig_byte, Some(INT3_OPCODE));
    }
}

/// Handle a Ring-3 `#BP` (`int3`) exception for an armed uprobe.
///
/// Called from `arch::interrupts::breakpoint_handler` BEFORE ptrace/SIGTRAP
/// with `IF=0`. Rewinds `RIP` to `probe_addr`, runs `dispatch_uprobe` + attached
/// eBPF programs, restores `orig_byte` via lock-free CR3 translation, and arms `TF=1`.
#[inline(never)]
pub fn handle_uprobe_breakpoint(
    pid: u64,
    rip_after_int3: u64,
    regs: &ProbePtRegs,
    rflags: &mut u64,
) -> Option<u64> {
    if !has_active_int3_uprobes() {
        return None;
    }
    let probe_addr = rip_after_int3.wrapping_sub(1);
    let mut matched_idx = None;
    for (idx, slot) in UPROBE_SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_ARMED
            && slot.pid.load(Ordering::Acquire) == pid
            && slot.user_va.load(Ordering::Acquire) == probe_addr
        {
            matched_idx = Some(idx);
            break;
        }
    }
    let slot_idx = matched_idx?;
    let slot = &UPROBE_SLOTS[slot_idx];

    let (slot_id, perf_event_id, file_offset, kind_raw) = {
        let _step = slot.step_lock.lock();
        if slot.state.load(Ordering::Acquire) != SLOT_ARMED
            || slot.pid.load(Ordering::Acquire) != pid
            || slot.user_va.load(Ordering::Acquire) != probe_addr
        {
            return None;
        }
        let expected_phys = slot.pinned_phys.load(Ordering::Acquire);
        let alias_va = resolve_active_user_uprobe_alias(probe_addr, expected_phys)?;
        // lint-fetch-add: allow (bounded by thread count)
        let prev = slot.stepping_threads.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            let orig = slot.orig_byte.load(Ordering::Acquire);
            unsafe {
                patch_code_byte_atomic(alias_va, orig);
            }
        }
        // lint-fetch-add: allow (bounded by thread count)
        slot.in_flight.fetch_add(1, Ordering::AcqRel);
        // lint-fetch-add: allow (monotonic u64 hit counter)
        slot.hits.fetch_add(1, Ordering::Relaxed);
        (
            slot.id.load(Ordering::Acquire),
            slot.perf_event_id.load(Ordering::Acquire),
            slot.file_offset.load(Ordering::Acquire),
            slot.kind.load(Ordering::Relaxed),
        )
    };

    let cpu = cpu_local::try_current_cpu_id_gs_fast()
        .unwrap_or_else(cpu_local::current_cpu_id)
        .min(MAX_PROBE_CPUS - 1);
    let mut path_copy = [0u8; 128];
    let mut path_len = 0usize;
    if let Some(pbuf) = slot.binary_path.try_lock() {
        path_len = (slot.path_len.load(Ordering::Relaxed) as usize).min(path_copy.len());
        path_copy[..path_len].copy_from_slice(&pbuf[..path_len]);
    }
    let path_str = core::str::from_utf8(&path_copy[..path_len]).unwrap_or("");
    let kind = if kind_raw == 0 {
        ProbeKind::Entry
    } else {
        ProbeKind::Return
    };
    if !path_str.is_empty() {
        let _ = trace::probes::dispatch_uprobe(path_str, file_offset, kind, pid, probe_addr);
    }
    let mut fixed_regs = *regs;
    fixed_regs.rip = probe_addr;
    crate::syscall::uring_security::dispatch_probe_bpf_and_perf(
        true,
        slot_id,
        perf_event_id,
        probe_addr,
        pid,
        cpu as u32,
        &fixed_regs,
    );

    let _ = slot
        .in_flight
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));

    let saved_tf = (*rflags & RFLAGS_TF) != 0;
    let recorded = {
        let _plock = PENDING_UPROBE_STEPS_LOCK.lock();
        if let Some(ps) = PENDING_UPROBE_STEPS
            .iter()
            .find(|p| !p.active.load(Ordering::Acquire))
        {
            ps.pid.store(pid, Ordering::Relaxed);
            ps.slot_idx.store(slot_idx, Ordering::Relaxed);
            ps.user_va.store(probe_addr, Ordering::Relaxed);
            ps.saved_tf.store(saved_tf, Ordering::Relaxed);
            ps.active.store(true, Ordering::Release);
            // lint-fetch-add: allow (bounded by MAX_PENDING_UPROBE_STEPS = 64)
            PENDING_UPROBE_STEP_COUNT.fetch_add(1, Ordering::AcqRel);
            true
        } else {
            false
        }
    };

    if recorded {
        *rflags |= RFLAGS_TF;
    } else {
        // Table saturated: leave `orig_byte` in place and release stepper ref.
        let _step = slot.step_lock.lock();
        let _ = slot
            .stepping_threads
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1));
    }
    Some(probe_addr)
}

/// Complete a Ring-3 uprobe single-step `#DB` trap for `pid`.
#[inline(never)]
pub fn handle_uprobe_singlestep(pid: u64, rflags: &mut u64) -> UprobeStepOutcome {
    if PENDING_UPROBE_STEP_COUNT.load(Ordering::Relaxed) == 0 {
        return UprobeStepOutcome::NotHandled;
    }
    let found = {
        let _plock = PENDING_UPROBE_STEPS_LOCK.lock();
        let mut res = None;
        for ps in PENDING_UPROBE_STEPS.iter() {
            if ps.active.load(Ordering::Acquire) && ps.pid.load(Ordering::Relaxed) == pid {
                let slot_idx = ps.slot_idx.load(Ordering::Relaxed);
                let user_va = ps.user_va.load(Ordering::Relaxed);
                let saved_tf = ps.saved_tf.load(Ordering::Relaxed);
                ps.active.store(false, Ordering::Release);
                let _ = PENDING_UPROBE_STEP_COUNT.fetch_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |c| c.checked_sub(1),
                );
                res = Some((slot_idx, user_va, saved_tf));
                break;
            }
        }
        res
    };

    let Some((slot_idx, user_va, saved_tf)) = found else {
        return UprobeStepOutcome::NotHandled;
    };

    if let Some(slot) = UPROBE_SLOTS.get(slot_idx) {
        let _step = slot.step_lock.lock();
        let prev = slot
            .stepping_threads
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| c.checked_sub(1))
            .unwrap_or(0);
        if prev == 1 && slot.state.load(Ordering::Acquire) == SLOT_ARMED {
            let expected_phys = slot.pinned_phys.load(Ordering::Acquire);
            if let Some(alias_va) = resolve_active_user_uprobe_alias(user_va, expected_phys) {
                unsafe {
                    patch_code_byte_atomic(alias_va, INT3_OPCODE);
                }
            }
        }
    }

    if saved_tf {
        *rflags |= RFLAGS_TF;
        UprobeStepOutcome::HandledForwardToPtrace
    } else {
        *rflags &= !RFLAGS_TF;
        UprobeStepOutcome::Handled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kprobe_and_uprobe_int3_patch_singlestep_restore_and_cleanup() {
        let _test_guard = HOSTED_PROBE_TEST_LOCK.lock();
        // Test-only simulated executable text buffer.
        let mut code_buf = [0x90u8; 32]; // NOP sled
        code_buf[4] = 0x55; // push rbp
        code_buf[8] = 0x48; // REX.W prefix
        code_buf[12] = 0xCF; // iret (must be rejected)
        code_buf[16] = 0x0F;
        code_buf[17] = 0x05; // syscall (must be rejected)
        let base = code_buf.as_mut_ptr() as usize as u64;
        *HOSTED_TEXT_RANGE.lock() = Some((base, code_buf.len()));

        // 1. Disallowed opcodes rejected.
        assert_eq!(
            install_int3_kprobe("bad_iret", "bad", base + 12, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            install_int3_kprobe("bad_sc", "bad", base + 16, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EINVAL)
        );

        // 2. Install kprobe at base + 4 (`0x55`) -> byte patched to `0xCC`.
        let kp_id = install_int3_kprobe("kp_test", "kp_sym", base + 4, ProbeKind::Entry, 0)
            .expect("install kprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        // Duplicate probe on same address rejected with EBUSY.
        assert_eq!(
            install_int3_kprobe("kp_dup", "kp_sym", base + 4, ProbeKind::Entry, 0).err(),
            Some(SyscallError::EBUSY)
        );

        // 3. Simulate `#BP` hit at `(base + 4) + 1`: rewinds RIP, restores `0x55`, sets TF=1, IF=0.
        let regs = ProbePtRegs {
            rdi: 0x11,
            rsi: 0x22,
            ..Default::default()
        };
        let mut rflags = RFLAGS_IF | 0x2;
        assert_eq!(
            handle_kprobe_breakpoint(base + 5, &regs, &mut rflags),
            Some(base + 4)
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            0x55
        );
        assert_ne!(rflags & RFLAGS_TF, 0);
        assert_eq!(rflags & RFLAGS_IF, 0);
        assert_eq!(kprobe_slot_hits(kp_id), 1);

        // 4. Simulate `#DB` single-step completion: re-patches `0xCC`, clears TF, restores IF=1.
        assert!(handle_kprobe_singlestep(&mut rflags));
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            INT3_OPCODE
        );
        assert_eq!(rflags & RFLAGS_TF, 0);
        assert_ne!(rflags & RFLAGS_IF, 0);

        // 5. Remove kprobe: restores original `0x55`.
        remove_int3_kprobe(kp_id).expect("remove kprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 4) as *const u8) },
            0x55
        );

        // 6. Install uprobe at base + 8 (`0x48`) for PID 4242 -> patches `0xCC`.
        let up_id = install_int3_uprobe(
            "up_test",
            4242,
            base + 8,
            "/bin/test",
            0x8,
            ProbeKind::Entry,
            0,
        )
        .expect("install uprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 8) as *const u8) },
            INT3_OPCODE
        );

        // Wrong PID ignores uprobe `#BP`.
        let mut urflags = RFLAGS_IF | 0x2;
        assert_eq!(
            handle_uprobe_breakpoint(9999, base + 9, &regs, &mut urflags),
            None
        );

        // Matching PID hits uprobe `#BP`: rewinds RIP, restores `0x48`, sets TF=1 (keeps IF=1).
        assert_eq!(
            handle_uprobe_breakpoint(4242, base + 9, &regs, &mut urflags),
            Some(base + 8)
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 8) as *const u8) },
            0x48
        );
        assert_ne!(urflags & RFLAGS_TF, 0);
        assert_ne!(urflags & RFLAGS_IF, 0);
        assert_eq!(uprobe_slot_hits(up_id), 1);

        // `#DB` restores `0xCC` and clears TF (consumed, not forwarded to ptrace).
        assert_eq!(
            handle_uprobe_singlestep(4242, &mut urflags),
            UprobeStepOutcome::Handled
        );
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 8) as *const u8) },
            INT3_OPCODE
        );
        assert_eq!(urflags & RFLAGS_TF, 0);

        // Unregister uprobe restores `0x48`.
        remove_int3_uprobe(up_id).expect("remove uprobe");
        assert_eq!(
            unsafe { core::ptr::read_volatile((base + 8) as *const u8) },
            0x48
        );

        // 7. Per-CPU eBPF recursion guard blocks nested entry on the same CPU.
        let g1 = enter_bpf_prog_guard(0).expect("first guard");
        assert!(enter_bpf_prog_guard(0).is_none());
        drop(g1);
        assert!(enter_bpf_prog_guard(0).is_some());

        *HOSTED_TEXT_RANGE.lock() = None;
    }
}
