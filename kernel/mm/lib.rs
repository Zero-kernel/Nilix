#![no_std]
#![feature(abi_x86_interrupt)]
#![feature(allocator_api)]
#![allow(clippy::assertions_on_constants)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::result_unit_err)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::manual_contains)]
#![allow(clippy::doc_lazy_continuation)]
extern crate alloc;
#[cfg(feature = "host_harness")]
extern crate std;

// 导入 drivers crate 的宏
extern crate drivers;
#[macro_use]
extern crate klog;

/// Fallible retained containers bound to the whole-heap byte ledger.
pub mod admitted;
pub mod buddy_allocator;
/// 3.3 bounded slab/NUMA/swap/THP capability primitives.
pub mod capabilities;
pub mod dma;
/// `FallibleOrderedMap` lives in `mm` (a leaf crate both `kernel_core`
/// and `net` depend on) so the `net` fragment reassembler can use it for an
/// allocation-fallible per-fragment map without a `net -> kernel_core` dependency
/// cycle. Re-exported from `kernel_core::fallible_map` for source compatibility.
pub mod fallible_map;
/// F9: firmware (ACPI) table reads outside the 1 GiB direct map.
pub mod firmware;
/// R180-7..13: whole-kernel heap reservation and lifetime accounting.
pub mod heap_admission;
/// Single registry of kernel-heap hard floors / transient peaks / headroom.
pub mod heap_budget;
pub mod hugetlb;
pub mod memory;
pub mod numa;
pub mod oom_killer;
pub mod page_cache;
pub mod page_table;
pub mod reclaim;
/// S7: Shared resource accounting ledger (per-UID / per-namespace / cgroup quotas).
pub mod resource_ledger;
/// Sharded O(1) physical reverse-mapping (`rmap`) table.
pub mod rmap;
/// buddy-backed slab + large-page kernel heap allocator.
pub mod slab;
/// Transparent Huge Page (THP) policy, `khugepaged` tunables, and telemetry.
pub mod thp;
pub mod tlb_shootdown;

pub use admitted::{
    AdmittedAllocError, AdmittedArcAllocator, AdmittedDeque, AdmittedMap, AdmittedMapBuildError,
    AdmittedSet, AdmittedString, AdmittedVec, AdmittedVecIntoIter, Aligned64Cells,
    PreparedAdmittedDequeCapacity, PreparedAdmittedMapCapacity, PreparedAdmittedSetCapacity,
    PreparedAdmittedVecCapacity, RetiredAdmittedDequeCapacity, RetiredAdmittedMapCapacity,
    RetiredAdmittedSetCapacity, RetiredAdmittedVecCapacity,
};
pub use buddy_allocator::{
    alloc_2m_huge_frame_as_order0, compute_low_watermark_pages, compute_min_watermark_pages,
    low_watermark_pages, low_watermark_reclaim_stats, min_watermark_pages,
    register_emergency_alloc_hook, register_low_watermark_reclaim_hook,
    try_alloc_2m_huge_frame_as_order0_nonblocking, try_alloc_physical_pages_with_class,
    try_alloc_zeroed_order0_nonblocking_with_class, AllocClass, EmergencyAllocHook,
    LowWatermarkReclaimHook, LowWatermarkReclaimOutcome, LowWatermarkReclaimStats,
    HUGE_PAGE_2M_ORDER, HUGE_PAGE_2M_PAGES, HUGE_PAGE_2M_SIZE,
};
pub use capabilities::{
    run_memory_capability_self_test, NumaAllocation, NumaAllocator, NumaError, SlabCache,
    SlabError, SwapEntry, SwapError, SwapSlotTable, ThpError, ThpMapping, MAX_NUMA_NODES,
    THP_PAGE_COUNT, THP_SIZE,
};
pub use firmware::{copy_firmware_bytes, read_firmware_bytes};
pub use heap_admission::{
    admission_scale, allocation_charge_bytes, arc_charge_bytes, check_coexistence,
    class_snapshot as heap_class_snapshot, run_heap_admission_boundary_self_test,
    run_heap_admission_self_test, runtime_admitted_heap_bytes, snapshot as heap_admission_snapshot,
    try_reserve as try_reserve_heap, vec_charge_bytes, vec_growth_charge_bytes, BssChargeSlot,
    CoexistenceVerdict, HeapAdmissionError, HeapAdmissionSnapshot, HeapCharge, HeapClass,
    HeapReservation, NsBudgetError, NsBudgetLease, NsBudgetSnapshot, NsByteBudget,
    ADMITTED_HEAP_BYTES, BOOT_PEAK_USED_MAX_BYTES, BOOT_UNLEDGERED_FOOTPRINT_MAX_BYTES,
    FUTEX_MAX_RUNTIME_SCALE, HEAP_CLASS_COUNT, LARGEST_SINGLE_ALLOCATION_BYTES,
    NORMAL_UNADMITTED_RESERVE_BYTES, REGISTERED_FIXED_RESERVE_BYTES,
};
pub use heap_budget::{
    audit_ring_bytes_for_scale, budget_bytes, general_residual_bytes, hard_floor_bytes,
    hard_floors_sum_bytes, is_published as heap_budgets_published,
    publish_and_assert as publish_heap_budgets, reserved_headroom_bytes, run_heap_budget_self_test,
    runtime_audit_ring_bytes, runtime_general_residual_bytes, runtime_hard_floors_sum_bytes,
    runtime_page_cache_meta_bytes, snapshot as heap_budget_snapshot, transient_peak_bytes,
    transient_peak_holders, HeapBudgetId, HeapBudgetSnapshot, TransientPeakGuard,
    AUDIT_RING_EXTRA_PER_SCALE_BYTES, AUDIT_RING_HARD_BYTES, AUDIT_RING_MAX_BYTES,
    CONNTRACK_HARD_BYTES, EXEC_IMAGE_PEAK_BYTES, EXEC_TRANSACTION_PEAK_BYTES, FUTEX_HARD_BYTES,
    HARD_FLOORS_SUM_BYTES, HARD_FLOOR_BYTES, HARD_FLOOR_COUNT, HARD_FLOOR_NAMES,
    PAGE_CACHE_META_HARD_BYTES, RESERVED_HEADROOM_BYTES, TRANSIENT_PEAK_BYTES,
};
pub use memory::{
    acpi_rsdp_address, boot_initramfs_region, compute_heap_scale_for_ram, copy_boot_e820_map,
    copy_usable_ram_spans, cow_refcount_slot_for_phys, drain_slab_per_cpu_caches,
    emergency_heap_base, emergency_heap_free_bytes, heap_free_bytes, heap_peak_used_bytes,
    heap_scale_factor, heap_used_bytes, is_range_covered_by_spans, is_usable_ram_range,
    managed_physical_total_pages, managed_physical_zone_count, reclaim_boot_initramfs,
    reclaim_slab_caches, reclaim_slab_caches_budgeted, run_emergency_heap_self_test,
    runtime_heap_size_bytes, runtime_normal_heap_size_bytes, slab_per_cpu_stats, slab_stats,
    validate_framebuffer_region, BootInfo, EmergencyAllocator, FrameAllocator, MemoryMapInfo,
    EMERGENCY_HEAP_SIZE_BYTES, MAX_HEAP_SCALE, MAX_RUNTIME_HEAP_SIZE_BYTES, NORMAL_HEAP_SIZE_BYTES,
};
pub use oom_killer::{
    get_stats as get_oom_stats, on_allocation_failure as oom_allocation_failed,
    register_audit_callback as register_oom_audit_callback,
    register_cache_reclaim_callback as register_oom_cache_reclaim_callback,
    register_callbacks as register_oom_callbacks, score_process as score_oom_process,
    OomProcessInfo, OomStats,
};
pub use page_cache::{
    alloc_page_cache_pfn, compute_page_cache_max_pages_for_ram,
    configure_for_ram as configure_page_cache_for_ram, find_or_create_page,
    init as init_page_cache, maybe_run_background_writeback, read_page, reclaim_pages,
    register_writeback_hook, run_page_cache_policy_self_test, runtime_page_cache_max_pages,
    writeback_dirty_pages, writeback_page, writeback_reclaim_stats, DirtyWritebackHook,
    GlobalPageCache, InodeId, MemoryPressureHandler, PageCacheEntry, PageCacheStats,
    PageCacheUnchargeFn, PageCacheWritebackStats, PageIndex, PageState, WritebackStats, PAGE_CACHE,
    PAGE_CACHE_CGROUP_CHARGE_BYTES, PAGE_CACHE_MAX_PAGES, PAGE_SIZE, PRESSURE_HANDLER,
};
pub use page_table::{
    alloc_kpatch_exec_rw, as_pt_lock_shard, checked_physical_range, direct_map_limit,
    free_kpatch_exec, map_bpf_jit_code, map_mmio, phys_to_virt, prepare_text_poke_window,
    pt_lock_owner_cpu, register_boot_root, seal_kpatch_exec_rx, try_phys_to_virt, unmap_mmio,
    virt_to_phys_direct, with_as_pt_lock, with_current_manager, with_kernel_manager,
    with_kernel_pt_lock, with_text_poke_page, BatchMapUserError, KernelJitExecRegion, MapError,
    PageTableManager, UnmapError, UpdateFlagsError, UserLeafEntry, AS_PT_LOCK_SHARDS,
    BPF_JIT_REGION_BASE, BPF_JIT_REGION_END, BPF_JIT_REGION_PAGES, DEFAULT_DIRECT_MAP_LIMIT,
    DIRECT_MAP_PML4_INDEX, KERNEL_VIRT_BASE, KPATCH_EXEC_REGION_BASE, KPATCH_EXEC_REGION_END,
    KPATCH_EXEC_REGION_PAGES, KSTACK_REGION_BASE, KSTACK_REGION_END, MAX_BPF_JIT_PAGES,
    MAX_DIRECT_MAP_LIMIT, MAX_KPATCH_EXEC_PAGES, PHYSICAL_MEMORY_OFFSET, TEXT_POKE_WINDOW_VA,
};
pub use resource_ledger::{
    ArcLedgerGuard, BoundedLedgerGuard, BoundedResourceLedger, LedgerError, LedgerGuard,
    MultiOwnerLedgerGuard, OwnerKey, QuotaPolicy, ResourceClass, ResourceLedger, ResourcePrincipal,
    StaticAtomicLedger, StaticLedgerGuard, TransferPolicy, STATIC_SLOT_UNCHARGED,
    UNMAPPED_HOST_UID,
};
pub use rmap::{
    rmap_add, rmap_clone_from_parent_batch, rmap_collect_for_frame, rmap_collect_for_frame_checked,
    rmap_lookup_flags, rmap_mapping_count, rmap_mapping_count_checked, rmap_remove,
    rmap_remove_all_for_frame, rmap_remove_batch_4k, rmap_remove_huge_2m, rmap_remove_pte,
    rmap_remove_pte_batch_4k, rmap_remove_pte_huge_2m, rmap_split_huge_2m, rmap_stats,
    RmapCloneItem, RmapCollectResult, RmapCountResult, RmapEntry, RmapStats, RmapTable,
    RMAP_FLAG_ANON, RMAP_FLAG_FILE, RMAP_FLAG_HUGE_2M, RMAP_FLAG_SHARED,
};
pub use slab::{SlabPerCpuStats, SlabStats};
pub use thp::{
    begin_thp_collapse_wp, end_thp_collapse_wp, has_active_thp_collapse_wp,
    khugepaged_alloc_sleep_ms, khugepaged_full_scans, khugepaged_max_ptes_none,
    khugepaged_pages_collapsed, khugepaged_pages_to_scan, khugepaged_scan_sleep_ms,
    record_khugepaged_alloc_failed, record_khugepaged_collapsed, record_khugepaged_full_scan,
    record_khugepaged_scan_run, set_khugepaged_alloc_sleep_ms, set_khugepaged_max_ptes_none,
    set_khugepaged_pages_to_scan, set_khugepaged_scan_sleep_ms, set_thp_defrag_mode,
    set_thp_enabled_mode, thp_defrag_mode, thp_enabled_mode, thp_stats, ThpDefragMode,
    ThpEnabledMode, ThpStats,
};
pub use tlb_shootdown::{
    flush_address_space_page, flush_address_space_range, flush_all_address_spaces,
    flush_current_as_all, flush_current_as_page, flush_current_as_pages, flush_current_as_range,
    force_init_tlb_shootdown_locals, get_stats as get_tlb_stats,
};
pub use x86_64::structures::paging::PhysFrame;

// Host harness for fuzzing - only available when host_harness feature is enabled
#[cfg(feature = "host_harness")]
pub mod test_harness;

/// RAII guard disabling voluntary kernel preemption (`cond_resched()`) while a
/// non-IRQ spinlock is held across paths that may reach backing filesystem I/O.
pub struct PreemptDisableGuard {
    _not_send: core::marker::PhantomData<*const ()>,
}

impl PreemptDisableGuard {
    #[inline]
    pub fn new() -> Self {
        cpu_local::current_cpu().preempt_disable();
        Self {
            _not_send: core::marker::PhantomData,
        }
    }
}

impl Default for PreemptDisableGuard {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PreemptDisableGuard {
    #[inline]
    fn drop(&mut self) {
        cpu_local::current_cpu().preempt_enable();
    }
}

pub fn init() {
    klog_always!("Memory management module initialized");
}
