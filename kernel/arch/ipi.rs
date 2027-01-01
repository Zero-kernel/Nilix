//! Inter-Processor Interrupt (IPI) Types and Infrastructure
//!
//! This module defines the IPI types used for cross-CPU communication in SMP systems.
//! Currently, Zero-OS runs in single-core mode, but this infrastructure is prepared
//! for Phase E (SMP) implementation.
//!
//! # IPI Types
//!
//! | Vector | Type | Purpose |
//! |--------|------|---------|
//! | 0xF8 | MEMBARRIER | Cross-CPU barrier-only IPI (no TLB flush) |
//! | 0xFA | PROFILE | Profiling interrupt for sampling |
//! | 0xFB | RESCHEDULE | Request CPU to run scheduler |
//! | 0xFC | HALT | Stop CPU (for shutdown/panic) |
//! | 0xFD | PANIC | Panic broadcast to all CPUs |
//! | 0xFE | TLB_SHOOTDOWN | Cross-CPU TLB invalidation |
//!
//! Note: Vector 0xFF is reserved for the LAPIC Spurious Interrupt Vector
//! Register (SIVR) and must NOT be used for any IPI.
//!
//! # Usage
//!
//! Currently stubs only. When SMP is implemented:
//!
//! ```rust,ignore
//! // Send reschedule IPI to CPU 2
//! send_ipi(2, IpiType::Reschedule);
//!
//! // Broadcast panic to all CPUs
//! broadcast_ipi(IpiType::Panic);
//! ```
//!
//! # SMP Upgrade Path
//!
//! 1. Implement LAPIC IPI sending in Phase E.1
//! 2. Register handlers for each IPI vector in IDT
//! 3. Replace stub functions with real implementations
//! 4. Add IPI acknowledgment mechanism

#![allow(dead_code)]

use crate::apic;
use core::sync::atomic::{AtomicU64, Ordering};
use cpu_local::{current_cpu_id, is_cpu_online, lapic_id_for_cpu, max_cpus, online_cpu_mask};

// ============================================================================
// IPI Vector Assignments
// ============================================================================

/// IPI vector for reschedule request
///
/// Sent when a CPU should run the scheduler, e.g., when a higher-priority
/// process becomes runnable on another CPU's queue.
pub const IPI_VECTOR_RESCHEDULE: u8 = 0xFB;

/// IPI vector for CPU halt
///
/// Sent to stop a CPU during shutdown or when transitioning to a lower
/// power state. The target CPU should enter a halt loop.
pub const IPI_VECTOR_HALT: u8 = 0xFC;

/// IPI vector for membarrier(2) barrier-only IPI (no TLB flush, no CR3 reload).
pub const IPI_VECTOR_MEMBARRIER: u8 = 0xF8;

/// IPI vector for profiling
///
/// Used by the profiler to sample CPU state. The target CPU should
/// record its current RIP and stack trace.
///
/// Moved from 0xFD to 0xFA to free 0xFD for PANIC (which
/// was previously 0xFF, conflicting with the LAPIC SIVR spurious vector).
pub const IPI_VECTOR_PROFILE: u8 = 0xFA;

/// IPI vector for TLB shootdown
///
/// Sent when page table entries are modified and other CPUs may have
/// stale TLB entries. The target CPU should flush the affected TLB entries.
pub const IPI_VECTOR_TLB_SHOOTDOWN: u8 = 0xFE;

/// IPI vector for panic broadcast
///
/// Sent when a CPU panics to notify all other CPUs. Target CPUs should
/// stop normal execution, save state, and wait in a safe halt loop.
///
/// Moved from 0xFF to 0xFD. Vector 0xFF is reserved for
/// the LAPIC SIVR (spurious interrupt vector) and must not be shared
/// with any IPI — the CPU cannot distinguish a spurious interrupt from
/// an IPI on the same vector, and spurious interrupts must not receive EOI.
pub const IPI_VECTOR_PANIC: u8 = 0xFD;

// ============================================================================
// IPI Type Enum
// ============================================================================

/// Inter-Processor Interrupt types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IpiType {
    /// Request target CPU to run scheduler
    Reschedule = IPI_VECTOR_RESCHEDULE,
    /// Request target CPU to halt
    Halt = IPI_VECTOR_HALT,
    /// Profiling sample request
    Profile = IPI_VECTOR_PROFILE,
    /// Barrier-only memory/core-serializing IPI for `membarrier(2)`
    Membarrier = IPI_VECTOR_MEMBARRIER,
    /// TLB shootdown request
    TlbShootdown = IPI_VECTOR_TLB_SHOOTDOWN,
    /// Panic notification
    Panic = IPI_VECTOR_PANIC,
}

impl IpiType {
    /// Get the interrupt vector for this IPI type
    #[inline]
    pub fn vector(self) -> u8 {
        self as u8
    }

    /// Convert from vector number to IPI type
    pub fn from_vector(vector: u8) -> Option<Self> {
        match vector {
            IPI_VECTOR_RESCHEDULE => Some(IpiType::Reschedule),
            IPI_VECTOR_HALT => Some(IpiType::Halt),
            IPI_VECTOR_PROFILE => Some(IpiType::Profile),
            IPI_VECTOR_MEMBARRIER => Some(IpiType::Membarrier),
            IPI_VECTOR_TLB_SHOOTDOWN => Some(IpiType::TlbShootdown),
            IPI_VECTOR_PANIC => Some(IpiType::Panic),
            _ => None,
        }
    }

    /// Get a human-readable name for this IPI type
    pub fn name(self) -> &'static str {
        match self {
            IpiType::Reschedule => "RESCHEDULE",
            IpiType::Halt => "HALT",
            IpiType::Profile => "PROFILE",
            IpiType::Membarrier => "MEMBARRIER",
            IpiType::TlbShootdown => "TLB_SHOOTDOWN",
            IpiType::Panic => "PANIC",
        }
    }
}

// ============================================================================
// IPI Statistics
// ============================================================================

/// Statistics for IPI operations
#[derive(Debug)]
pub struct IpiStats {
    /// Number of reschedule IPIs sent
    pub reschedule_sent: u64,
    /// Number of TLB shootdown IPIs sent
    pub tlb_shootdown_sent: u64,
    /// Number of halt IPIs sent
    pub halt_sent: u64,
    /// Number of profile IPIs sent
    pub profile_sent: u64,
    /// Number of panic IPIs sent
    pub panic_sent: u64,
    /// Number of barrier-only membarrier IPIs sent
    pub membarrier_sent: u64,
}

// Atomic counters for SMP-safe statistics
static STATS_RESCHEDULE: AtomicU64 = AtomicU64::new(0);
static STATS_TLB_SHOOTDOWN: AtomicU64 = AtomicU64::new(0);
static STATS_HALT: AtomicU64 = AtomicU64::new(0);
static STATS_PROFILE: AtomicU64 = AtomicU64::new(0);
static STATS_PANIC: AtomicU64 = AtomicU64::new(0);
static STATS_MEMBARRIER: AtomicU64 = AtomicU64::new(0);

/// Get current IPI statistics
pub fn get_stats() -> IpiStats {
    IpiStats {
        reschedule_sent: STATS_RESCHEDULE.load(Ordering::Relaxed),
        tlb_shootdown_sent: STATS_TLB_SHOOTDOWN.load(Ordering::Relaxed),
        halt_sent: STATS_HALT.load(Ordering::Relaxed),
        profile_sent: STATS_PROFILE.load(Ordering::Relaxed),
        panic_sent: STATS_PANIC.load(Ordering::Relaxed),
        membarrier_sent: STATS_MEMBARRIER.load(Ordering::Relaxed),
    }
}

// ============================================================================
// IPI Target Specification
// ============================================================================

/// Target specification for IPI delivery
#[derive(Debug, Clone, Copy)]
pub enum IpiTarget {
    /// Send to a specific CPU
    Cpu(usize),
    /// Send to all CPUs except self
    AllExceptSelf,
    /// Send to all CPUs including self
    All,
    /// Send to CPUs in a specific mask (bit N = CPU N)
    Mask(u64),
}

/// Bump statistics for an IPI type
#[inline]
fn bump_stat(ipi_type: IpiType, count: u64) {
    match ipi_type {
        IpiType::Reschedule => STATS_RESCHEDULE.fetch_add(count, Ordering::Relaxed),
        IpiType::TlbShootdown => STATS_TLB_SHOOTDOWN.fetch_add(count, Ordering::Relaxed),
        IpiType::Halt => STATS_HALT.fetch_add(count, Ordering::Relaxed),
        IpiType::Profile => STATS_PROFILE.fetch_add(count, Ordering::Relaxed),
        IpiType::Panic => STATS_PANIC.fetch_add(count, Ordering::Relaxed),
        IpiType::Membarrier => STATS_MEMBARRIER.fetch_add(count, Ordering::Relaxed),
    };
}

// ============================================================================
// IPI Send Functions
// ============================================================================

/// Send an IPI to a specific CPU
///
/// # Arguments
///
/// * `target_cpu` - CPU ID to send IPI to
/// * `ipi_type` - Type of IPI to send
///
/// # Implementation
///
/// Uses LAPIC ICR (Interrupt Command Register) to send the IPI:
/// 1. Check if target CPU is fully online
/// 2. Look up target CPU's LAPIC ID from cpu_local mapping
/// 3. Call apic::send_ipi_raw with the vector and FIXED delivery mode
/// 4. Update statistics
///
/// # R68-6 FIX: Online Check
///
/// Only sends IPI to CPUs that have completed initialization and are marked
/// online in cpu_local's authoritative topology mask. Sending to partially-
/// initialized CPUs (which
/// have LAPIC IDs but no IDT/handler) would cause lost IPIs.
#[inline]
pub fn send_ipi(target_cpu: usize, ipi_type: IpiType) {
    // Check online status before sending.
    // A CPU with a registered LAPIC ID but not yet marked online is still
    // in the initialization phase and cannot handle IPIs properly.
    if !is_cpu_online(target_cpu) {
        return;
    }
    if let Some(dest_lapic) = lapic_id_for_cpu(target_cpu) {
        unsafe {
            apic::send_ipi_raw(dest_lapic, ipi_type.vector(), apic::icr_delivery::FIXED);
        }
        bump_stat(ipi_type, 1);
        // C3 E1 (#90): per-target counts for /proc/schedstat.
        if matches!(
            ipi_type,
            IpiType::Reschedule | IpiType::TlbShootdown | IpiType::Membarrier
        ) {
            kernel_core::process::note_ipi_sent(target_cpu);
        }
    }
}

/// Send an IPI to multiple CPUs based on target specification
///
/// # Arguments
///
/// * `target` - Target specification
/// * `ipi_type` - Type of IPI to send
///
/// # Implementation
///
/// Iterates over target CPUs and sends individual IPIs using `send_ipi()`.
/// For AllExceptSelf, excludes the current CPU.
/// For Mask, only sends to CPUs with corresponding bit set.
#[inline]
pub fn send_ipi_target(target: IpiTarget, ipi_type: IpiType) {
    match target {
        IpiTarget::Cpu(cpu) => send_ipi(cpu, ipi_type),
        IpiTarget::AllExceptSelf => {
            let self_id = current_cpu_id();
            let self_bit = if self_id < 64 { 1u64 << self_id } else { 0 };
            let mut bits = online_cpu_mask() & !self_bit;
            while bits != 0 {
                let cpu = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                send_ipi(cpu, ipi_type);
            }
        }
        IpiTarget::All => {
            let mut bits = online_cpu_mask();
            while bits != 0 {
                let cpu = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                send_ipi(cpu, ipi_type);
            }
        }
        IpiTarget::Mask(mask) => {
            let mut bits = mask;
            while bits != 0 {
                let cpu = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                send_ipi(cpu, ipi_type);
            }
        }
    }
}

/// Broadcast an IPI to all CPUs except self
///
/// Convenience wrapper for `send_ipi_target(IpiTarget::AllExceptSelf, ...)`.
#[inline]
pub fn broadcast_ipi(ipi_type: IpiType) {
    send_ipi_target(IpiTarget::AllExceptSelf, ipi_type);
}

/// Broadcast a panic IPI to all CPUs
///
/// This is called during kernel panic to notify all CPUs.
/// CPUs receiving this should enter a safe halt loop.
#[inline]
pub fn broadcast_panic() {
    broadcast_ipi(IpiType::Panic);
}

// ============================================================================
// IPI Handler Registration
// ============================================================================
//
// MEDIUM-9 FIX: Removed unused unsafe IPI handler registration API.
//
// The previous implementation exposed `static mut IPI_HANDLERS` with
// unsynchronized write (register_ipi_handler) and read (get_ipi_handler),
// creating a data race if called after SMP initialization despite documentation
// stating "should only be called during single-threaded initialization".
//
// Codebase search confirmed zero usage of:
// - register_ipi_handler()
// - get_ipi_handler()
// - IPI_HANDLERS
//
// Safety-first approach: Delete dead unsafe code rather than maintain liability.
//
// When IPI handler dispatch is needed in the future, implement using:
// - AtomicPtr<()> array for lock-free handler storage
// - Ordering::Release (write) / Acquire (read) for synchronization
// - Explicit SMP initialization seal to reject late registration
// - Compare-exchange for duplicate registration detection

// ============================================================================
// LAPIC Interface (Stubs for SMP)
// ============================================================================

/// LAPIC memory-mapped register base address (default).
///
/// Derived from the single source of truth in `cpu_local` rather
/// than re-declaring the `0xFEE0_0000` literal. The runtime authority is
/// `cpu_local::LAPIC_MMIO_BASE`; IPIs are sent via `apic::send_ipi_raw`, which
/// reads that base through `apic::lapic_write`, so this constant is only the
/// architected default for reference.
pub const LAPIC_BASE: u64 = cpu_local::LAPIC_MMIO_DEFAULT_BASE as u64;

/// LAPIC register offsets
pub mod lapic_regs {
    /// LAPIC ID Register
    pub const ID: u32 = 0x020;
    /// LAPIC Version Register
    pub const VERSION: u32 = 0x030;
    /// Task Priority Register
    pub const TPR: u32 = 0x080;
    /// End of Interrupt Register
    pub const EOI: u32 = 0x0B0;
    /// Logical Destination Register
    pub const LDR: u32 = 0x0D0;
    /// Destination Format Register
    pub const DFR: u32 = 0x0E0;
    /// Spurious Interrupt Vector Register
    pub const SIVR: u32 = 0x0F0;
    /// Interrupt Command Register (low)
    pub const ICR_LOW: u32 = 0x300;
    /// Interrupt Command Register (high)
    pub const ICR_HIGH: u32 = 0x310;
    /// Timer Local Vector Table Entry
    pub const LVT_TIMER: u32 = 0x320;
    /// Timer Initial Count Register
    pub const TIMER_INIT: u32 = 0x380;
    /// Timer Current Count Register
    pub const TIMER_CURRENT: u32 = 0x390;
    /// Timer Divide Configuration Register
    pub const TIMER_DIVIDE: u32 = 0x3E0;
}

/// Initialize IPI subsystem
///
/// Registers the TLB shootdown IPI sender with the mm layer.
/// Must be called after LAPIC is initialized but before SMP bring-up.
pub fn init() {
    // Register the TLB shootdown and membarrier IPI senders to break circular
    // dependency between arch (ipi) and mm (tlb_shootdown) crates.
    mm::tlb_shootdown::register_ipi_sender(send_tlb_shootdown_ipi);
    mm::tlb_shootdown::register_membarrier_ipi_sender(send_membarrier_ipi);
}

/// Send a TLB shootdown IPI to a specific CPU
///
/// This is the callback registered with tlb_shootdown module.
fn send_tlb_shootdown_ipi(target_cpu: usize) {
    send_ipi(target_cpu, IpiType::TlbShootdown);
}

/// Send a barrier-only membarrier IPI to a specific CPU (no TLB flush).
fn send_membarrier_ipi(target_cpu: usize) {
    send_ipi(target_cpu, IpiType::Membarrier);
}
