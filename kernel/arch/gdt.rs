//! 全局描述符表 (GDT) 和任务状态段 (TSS) 初始化
//!
//! 提供用户态到内核态的安全切换，包括双重错误的 IST 栈支持。
//!
//! ## 功能
//! - GDT 包含内核/用户代码和数据段
//! - TSS 提供特权级栈切换 (Ring 3 -> Ring 0)
//! - IST (中断栈表) 为双重错误提供独立栈
//!
//! ## SMP Support
//! - Each CPU has its own TSS (required because TSS is marked "busy" after LTR)
//! - Each CPU has its own GDT (because TSS descriptor points to per-CPU TSS)
//! - Segment selectors are identical across all CPUs

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Once;
use x86_64::{
    instructions::tables::load_tss,
    registers::segmentation::{Segment, CS, DS, ES, FS, GS, SS},
    structures::{
        gdt::{Descriptor, GlobalDescriptorTable, SegmentSelector},
        paging::{FrameAllocator as PagingFrameAllocator, Page, Size4KiB},
        tss::TaskStateSegment,
    },
    VirtAddr,
};

/// Maximum supported CPUs
pub(crate) const MAX_CPUS: usize = 64;

/// IST 索引：双重错误处理程序使用的栈
pub const DOUBLE_FAULT_IST_INDEX: u16 = 0;

/// IST index for NMI handler.
/// NMI can fire at any point (including inside other exception handlers).
/// Without a dedicated stack, an NMI during a near-full kernel stack path
/// (e.g., page fault handler) could overflow and corrupt the interrupted
/// handler's stack frame.
pub const NMI_IST_INDEX: u16 = 1;

/// IST index for `#DB` (Debug Exception) handler.
///
/// Mitigates CVE-2018-8897 (`MOV SS`/`POP SS` + `SYSCALL`): a deferred `#DB`
/// delivered at the first instruction of `syscall_entry_stub` arrives in CPL0
/// with user `RSP`, user `GS`, and `kpti_user_cr3`. A dedicated `.bss.kpti`
/// IST stack prevents hardware from pushing the `#DB` frame onto attacker `RSP`.
pub const DEBUG_IST_INDEX: u16 = 2;

/// 特权级栈索引 (用于 Ring 3 -> Ring 0 切换)
const KERNEL_PRIVILEGE_STACK_INDEX: usize = 0;

/// 内核栈大小 (64 KB)
pub const KERNEL_STACK_SIZE: usize = 16 * 4096;

/// 双重错误 IST 栈大小 (32 KB)
pub const DOUBLE_FAULT_STACK_SIZE: usize = 8 * 4096;

/// NMI IST stack size (32 KB, matches double-fault for consistency)
pub const NMI_STACK_SIZE: usize = 8 * 4096;

/// `#DB` IST stack size (32 KB = 4 KiB guard page + 28 KiB usable stack)
pub const DEBUG_STACK_SIZE: usize = 8 * 4096;

/// Per-CPU hardware IRQ stack size (32 KiB = 4 KiB unmapped bottom guard page
/// + 28 KiB usable IRQ stack, matching DOUBLE_FAULT/NMI IST stacks and leaving
/// generous headroom for device MSI/virtio-net IRQ paths).
pub const HARDIRQ_STACK_SIZE: usize = 8 * 4096;

/// Per-CPU slot size inside each address space's private KPTI entry-stack window
/// (`security::KPTI_USER_ENTRY_STACK_VA_BASE`, mapped exclusively in that
/// address space's `user_pml4` so no other process can ever map another
/// process's saved register frames).
pub const KPTI_ENTRY_STACK_SLOT_SIZE: usize =
    kernel_core::KPTI_USER_ENTRY_STACK_SLOT_BYTES as usize;

/// Page-aligned kernel stack structure.
///
/// Changed from 16-byte to 4096-byte alignment so that the
/// bottom page of AP IST stacks can be unmapped as a guard page without
/// affecting adjacent .bss data.
#[repr(C, align(4096))]
struct AlignedStack<const SIZE: usize>([u8; SIZE]);

/// BSP 内核特权栈 (用于 syscall/中断时的栈切换)
static mut BSP_KERNEL_STACK: AlignedStack<KERNEL_STACK_SIZE> = AlignedStack([0; KERNEL_STACK_SIZE]);

/// BSP 双重错误独立栈 (防止栈溢出导致三重错误)
/// Placed in `.bss.kpti` so hardware IST0 delivery works under `kpti_user_cr3`.
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut BSP_DOUBLE_FAULT_STACK: AlignedStack<DOUBLE_FAULT_STACK_SIZE> =
    AlignedStack([0; DOUBLE_FAULT_STACK_SIZE]);

/// BSP NMI IST stack (in `.bss.kpti` so Ring-3 NMIs never triple-fault).
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut BSP_NMI_STACK: AlignedStack<NMI_STACK_SIZE> = AlignedStack([0; NMI_STACK_SIZE]);

/// BSP `#DB` IST stack (in `.bss.kpti` so Ring-3 or `MOV SS; SYSCALL` `#DB`
/// under `kpti_user_cr3` always lands on a trusted supervisor stack).
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut BSP_DEBUG_STACK: AlignedStack<DEBUG_STACK_SIZE> = AlignedStack([0; DEBUG_STACK_SIZE]);

/// Per-AP dedicated double-fault IST stacks.  Without these,
/// APs reuse their kernel stack for #DF handling, so a stack overflow
/// triggers #PF → #DF on the same corrupted stack → triple fault.
/// Uses AlignedStack to guarantee 16-byte alignment for x86-interrupt ABI.
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut AP_DOUBLE_FAULT_STACKS: [AlignedStack<DOUBLE_FAULT_STACK_SIZE>; MAX_CPUS] = {
    const INIT: AlignedStack<DOUBLE_FAULT_STACK_SIZE> = AlignedStack([0; DOUBLE_FAULT_STACK_SIZE]);
    [INIT; MAX_CPUS]
};

/// Per-AP dedicated NMI IST stacks (in `.bss.kpti`).
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut AP_NMI_STACKS: [AlignedStack<NMI_STACK_SIZE>; MAX_CPUS] = {
    const INIT: AlignedStack<NMI_STACK_SIZE> = AlignedStack([0; NMI_STACK_SIZE]);
    [INIT; MAX_CPUS]
};

/// Per-AP dedicated `#DB` IST stacks (in `.bss.kpti`).
#[cfg_attr(target_os = "none", link_section = ".bss.kpti")]
static mut AP_DEBUG_STACKS: [AlignedStack<DEBUG_STACK_SIZE>; MAX_CPUS] = {
    const INIT: AlignedStack<DEBUG_STACK_SIZE> = AlignedStack([0; DEBUG_STACK_SIZE]);
    [INIT; MAX_CPUS]
};

/// CPU-owned fallback for tasks without a private kernel stack. Only the BSP
/// replaces its initial static stack, once, when installing the guard page.
static PER_CPU_BOOT_STACK_TOP: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];

/// Per-CPU active task kernel stack top (`RSP0` logical value for syscalls and
/// Ring-3 exception frame relocation after switching to `kpti_kernel_cr3`).
///
/// When a KPTI user address space is active on this CPU, hardware
/// `PER_CPU_TSS[cpu].privilege_stack_table[0]` points at that address space's
/// private KPTI entry-stack slot (`kpti_user_entry_stack_top(cpu)`), while this
/// tracks the currently scheduled task's private kernel stack top in `KSTACK_REGION`.
static PER_CPU_TASK_RSP0: [AtomicU64; MAX_CPUS] = {
    const INIT: AtomicU64 = AtomicU64::new(0);
    [INIT; MAX_CPUS]
};

/// Per-CPU dedicated hardware IRQ stacks (CPU 0 = BSP, CPUs 1..MAX_CPUS = APs).
///
/// Mirrors Linux x86-64 `hardirq_stack_ptr` (`arch/x86/kernel/irq_64.c`):
/// hardware IRQ stubs switch `RSP` onto this per-CPU stack so timer ticks,
/// device MSI/PIC ISRs, and IPIs never consume the interrupted task's kernel
/// stack. The bottom 4 KiB page of every CPU's stack is unmapped as a guard
/// page by `install_ist_guard_pages_before_smp`.
static mut PER_CPU_HARDIRQ_STACKS: [AlignedStack<HARDIRQ_STACK_SIZE>; MAX_CPUS] = {
    const INIT: AlignedStack<HARDIRQ_STACK_SIZE> = AlignedStack([0; HARDIRQ_STACK_SIZE]);
    [INIT; MAX_CPUS]
};

/// 段选择子集合
#[derive(Debug, Clone, Copy)]
pub struct Selectors {
    /// 内核代码段选择子 (Ring 0)
    pub kernel_code: SegmentSelector,
    /// 内核数据段选择子 (Ring 0)
    pub kernel_data: SegmentSelector,
    /// 用户代码段选择子 (Ring 3)
    pub user_code: SegmentSelector,
    /// 用户数据段选择子 (Ring 3)
    pub user_data: SegmentSelector,
    /// TSS 段选择子
    pub tss: SegmentSelector,
}

// ============================================================================
// Per-CPU TSS and GDT Storage
// ============================================================================

/// Per-CPU TSS storage (in `.data.kpti` so hardware reads TSS.RSP0 / IST
/// while `CR3 == kpti_user_cr3`).
///
/// Each CPU must have its own TSS because:
/// 1. TSS is marked "busy" after LTR instruction
/// 2. Each CPU needs its own RSP0 (pinned to its KPTI entry stack)
/// 3. Each CPU needs its own IST stacks for exception handling
#[cfg_attr(target_os = "none", link_section = ".data.kpti")]
static mut PER_CPU_TSS: [TaskStateSegment; MAX_CPUS] = {
    const INIT: TaskStateSegment = TaskStateSegment::new();
    [INIT; MAX_CPUS]
};

/// Per-CPU GDT storage (in `.data.kpti` so hardware reads segment descriptors
/// on Ring-3 interrupt/exception/IRETQ while `CR3 == kpti_user_cr3`).
///
/// Each CPU needs its own GDT because the TSS descriptor points to
/// that CPU's specific TSS. All other segment descriptors are identical.
#[cfg_attr(target_os = "none", link_section = ".data.kpti")]
static mut PER_CPU_GDT: [Option<(GlobalDescriptorTable, Selectors)>; MAX_CPUS] = {
    const INIT: Option<(GlobalDescriptorTable, Selectors)> = None;
    [INIT; MAX_CPUS]
};

/// Initialization flags for per-CPU GDT
static PER_CPU_INIT: [AtomicBool; MAX_CPUS] = {
    const INIT: AtomicBool = AtomicBool::new(false);
    [INIT; MAX_CPUS]
};

/// Publication that every BSP/AP IST guard PTE was installed by
/// the BSP before any AP could inherit the shared kernel page tables.
static IST_GUARDS_PREPARED: AtomicBool = AtomicBool::new(false);

/// Global selectors cache (all CPUs use same selector values)
static SELECTORS_CACHE: Once<Selectors> = Once::new();

/// Initialize per-CPU TSS and GDT for a specific CPU.
///
/// # Safety
///
/// Must be called exactly once per CPU during initialization.
/// The `kernel_stack_top` must be a valid stack address.
unsafe fn init_per_cpu_gdt(
    cpu_id: usize,
    kernel_stack_top: u64,
    df_stack_top: u64,
    nmi_stack_top: u64,
    debug_stack_top: u64,
) {
    if cpu_id >= MAX_CPUS {
        panic!("CPU ID {} exceeds MAX_CPUS {}", cpu_id, MAX_CPUS);
    }

    // A later reload could overwrite the boot stack and clear the live GS base.
    assert!(
        !PER_CPU_INIT[cpu_id].load(Ordering::Acquire),
        "GDT already initialized for CPU {}",
        cpu_id
    );

    PER_CPU_BOOT_STACK_TOP[cpu_id].store(kernel_stack_top, Ordering::Release);
    PER_CPU_TASK_RSP0[cpu_id].store(kernel_stack_top, Ordering::Release);
    crate::syscall::set_percpu_kernel_rsp0(cpu_id, kernel_stack_top);

    // Initialize this CPU's TSS. Hardware RSP0 starts at `kernel_stack_top` for
    // kernel-only/non-KPTI execution and is switched to `kpti_user_entry_stack_top(cpu)`
    // by `arch_set_kpti_cr3s` whenever a KPTI user address space is active.
    let tss = &mut PER_CPU_TSS[cpu_id];
    tss.privilege_stack_table[KERNEL_PRIVILEGE_STACK_INDEX] = VirtAddr::new(kernel_stack_top);
    tss.interrupt_stack_table[DOUBLE_FAULT_IST_INDEX as usize] = VirtAddr::new(df_stack_top);
    // Configure dedicated NMI and #DB IST stacks
    tss.interrupt_stack_table[NMI_IST_INDEX as usize] = VirtAddr::new(nmi_stack_top);
    tss.interrupt_stack_table[DEBUG_IST_INDEX as usize] = VirtAddr::new(debug_stack_top);
    if cpu_id == 0 {
        kernel_core::record_bsp_ist_stack_top(DOUBLE_FAULT_IST_INDEX as usize, df_stack_top);
        kernel_core::record_bsp_ist_stack_top(NMI_IST_INDEX as usize, nmi_stack_top);
        kernel_core::record_bsp_ist_stack_top(DEBUG_IST_INDEX as usize, debug_stack_top);
    }

    // Create this CPU's GDT with its TSS
    let mut gdt = GlobalDescriptorTable::new();

    // Add kernel segments (identical across all CPUs)
    let kernel_code = gdt.append(Descriptor::kernel_code_segment());
    let kernel_data = gdt.append(Descriptor::kernel_data_segment());

    // Add user segments (identical across all CPUs)
    let user_data = gdt.append(Descriptor::user_data_segment());
    let user_code = gdt.append(Descriptor::user_code_segment());

    // Add this CPU's TSS descriptor (points to per-CPU TSS)
    let tss_selector = gdt.append(Descriptor::tss_segment(tss));

    let selectors = Selectors {
        kernel_code,
        kernel_data,
        user_code,
        user_data,
        tss: tss_selector,
    };

    // Store in per-CPU array
    PER_CPU_GDT[cpu_id] = Some((gdt, selectors));

    // Cache selectors on first init (all CPUs have same selector values)
    SELECTORS_CACHE.call_once(|| selectors);

    // Mark as initialized
    PER_CPU_INIT[cpu_id].store(true, Ordering::Release);
}

/// Load per-CPU GDT and TSS for the current CPU.
///
/// # Safety
///
/// Call once after `init_per_cpu_gdt`, before `init_syscall_percpu` programs
/// the GS base on this CPU. Loading a GS selector can clear that base.
unsafe fn load_per_cpu_gdt(cpu_id: usize) {
    if !PER_CPU_INIT[cpu_id].load(Ordering::Acquire) {
        panic!("Per-CPU GDT not initialized for CPU {}", cpu_id);
    }

    let (gdt, selectors) = PER_CPU_GDT[cpu_id].as_ref().unwrap();

    // Load GDT
    gdt.load();

    CS::set_reg(selectors.kernel_code);
    SS::set_reg(selectors.kernel_data);

    // Discard firmware/trampoline DPL-0 selectors now. Otherwise the first
    // IRETQ to Ring 3 can clear FS/GS and the newly installed user TLS bases.
    DS::set_reg(SegmentSelector(0));
    ES::set_reg(SegmentSelector(0));
    FS::set_reg(SegmentSelector(0));
    GS::set_reg(SegmentSelector(0));

    // Load TSS
    load_tss(selectors.tss);
}

// ============================================================================
// Public API
// ============================================================================

fn bsp_kernel_stack_top() -> u64 {
    let start = VirtAddr::from_ptr(&raw const BSP_KERNEL_STACK);
    (start + KERNEL_STACK_SIZE as u64).as_u64()
}

/// 初始化 GDT 和 TSS (BSP)
///
/// 必须在启用中断前调用。加载 GDT、设置段寄存器、加载 TSS。
pub fn init() {
    // BSP uses CPU ID 0
    let kernel_stack_top = bsp_kernel_stack_top();
    let df_stack_top = {
        let stack_start = VirtAddr::from_ptr(unsafe { &raw const BSP_DOUBLE_FAULT_STACK.0 });
        (stack_start + DOUBLE_FAULT_STACK_SIZE as u64).as_u64()
    };
    // BSP NMI IST stack
    let nmi_stack_top = {
        let stack_start = VirtAddr::from_ptr(unsafe { &raw const BSP_NMI_STACK.0 });
        (stack_start + NMI_STACK_SIZE as u64).as_u64()
    };
    // BSP #DB IST stack (CVE-2018-8897 mitigation)
    let debug_stack_top = {
        let stack_start = VirtAddr::from_ptr(unsafe { &raw const BSP_DEBUG_STACK.0 });
        (stack_start + DEBUG_STACK_SIZE as u64).as_u64()
    };

    unsafe {
        init_per_cpu_gdt(
            0,
            kernel_stack_top,
            df_stack_top,
            nmi_stack_top,
            debug_stack_top,
        );
        load_per_cpu_gdt(0);
    }

    let selectors = selectors();
    klog_always!("GDT initialized with per-CPU TSS support (R70-3)");
    klog_always!("  Kernel CS: {:?}", selectors.kernel_code);
    klog_always!("  Kernel SS: {:?}", selectors.kernel_data);
    klog_always!("  User CS:   {:?}", selectors.user_code);
    klog_always!("  User DS:   {:?}", selectors.user_data);
    klog_always!("  TSS:       {:?}", selectors.tss);
}

/// 获取段选择子
///
/// Returns cached selectors (identical across all CPUs).
pub fn selectors() -> &'static Selectors {
    SELECTORS_CACHE.get().expect("GDT not initialized")
}

/// Replace the BSP's static privilege stack with its permanent guarded stack.
///
/// # Safety
///
/// Call once on the BSP after GDT initialization and before interrupts or
/// scheduling. The aligned stack must remain mapped for the CPU's lifetime.
pub unsafe fn set_default_kernel_stack_top(stack_top: u64) {
    assert_eq!(
        cpu_local::current_cpu_id(),
        0,
        "only the BSP replaces its boot stack"
    );
    assert!(
        PER_CPU_BOOT_STACK_TOP[0]
            .compare_exchange(
                bsp_kernel_stack_top(),
                stack_top,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok(),
        "BSP static privilege stack is not active"
    );
    // SAFETY: the caller supplies the permanent stack before task switches.
    unsafe { set_kernel_stack(stack_top) };
}

/// 更新当前 CPU 的任务内核栈指针 (逻辑 RSP0)
///
/// 在切换到用户态进程前调用，设置从用户态进入内核态并切换到内核页表后使用的栈。
/// 当当前 CPU 处于 KPTI 双页表模式时，硬件 `TSS.RSP0` 保持指向当前进程私有
/// KPTI 入口栈槽位；否则同步更新硬件 `TSS.RSP0`。
///
/// # Safety
///
/// 调用者必须确保 `stack_top` 是有效的栈顶地址且正确对齐。
pub unsafe fn set_kernel_stack(stack_top: u64) {
    let cpu_id = cpu_local::current_cpu_id();
    if cpu_id < MAX_CPUS {
        PER_CPU_TASK_RSP0[cpu_id].store(stack_top, Ordering::Release);
        crate::syscall::set_percpu_kernel_rsp0(cpu_id, stack_top);
        if !crate::syscall::cpu_has_kpti_entry_stack(cpu_id) {
            PER_CPU_TSS[cpu_id].privilege_stack_table[KERNEL_PRIVILEGE_STACK_INDEX] =
                VirtAddr::new(stack_top);
        }
    }
}

/// Directly program hardware `TSS.RSP0` for `cpu_id` (used by `arch_set_kpti_cr3s`
/// to toggle between per-address-space KPTI entry stacks and task kernel stacks).
///
/// # Safety
///
/// Must be called on `cpu_id` with interrupts disabled and a valid stack top.
#[inline]
pub(crate) unsafe fn set_tss_rsp0_raw(cpu_id: usize, rsp0: u64) {
    if cpu_id < MAX_CPUS {
        PER_CPU_TSS[cpu_id].privilege_stack_table[KERNEL_PRIVILEGE_STACK_INDEX] =
            VirtAddr::new(rsp0);
    }
}

/// 获取当前 CPU 的任务内核栈指针 (逻辑 RSP0)
pub fn get_kernel_stack() -> VirtAddr {
    let cpu_id = cpu_local::current_cpu_id();
    if cpu_id < MAX_CPUS {
        VirtAddr::new(PER_CPU_TASK_RSP0[cpu_id].load(Ordering::Acquire))
    } else {
        VirtAddr::new(0)
    }
}

#[inline]
fn bsp_double_fault_guard_page() -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const BSP_DOUBLE_FAULT_STACK.0 });
    Page::containing_address(start)
}

#[inline]
fn bsp_nmi_guard_page() -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const BSP_NMI_STACK.0 });
    Page::containing_address(start)
}

#[inline]
fn bsp_debug_guard_page() -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const BSP_DEBUG_STACK.0 });
    Page::containing_address(start)
}

#[inline]
fn ap_double_fault_guard_page(cpu_id: usize) -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const AP_DOUBLE_FAULT_STACKS[cpu_id].0 });
    Page::containing_address(start)
}

#[inline]
fn ap_nmi_guard_page(cpu_id: usize) -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const AP_NMI_STACKS[cpu_id].0 });
    Page::containing_address(start)
}

#[inline]
fn ap_debug_guard_page(cpu_id: usize) -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const AP_DEBUG_STACKS[cpu_id].0 });
    Page::containing_address(start)
}

#[inline]
fn hardirq_guard_page(cpu_id: usize) -> Page<Size4KiB> {
    let start = VirtAddr::from_ptr(unsafe { &raw const PER_CPU_HARDIRQ_STACKS[cpu_id].0 });
    Page::containing_address(start)
}

/// Return `true` iff the 4 KiB page at `page_vaddr` is one of the designated
/// unmapped IST guard pages inside `.kpti.bss` (BSP #DF, BSP NMI, BSP #DB,
/// AP #DF[1..64], AP NMI[1..64], AP #DB[1..64]). Used by KPTI island
/// construction and `mitigation_probe` to reject any unexpected missing usable
/// `.kpti.bss` page while keeping guard pages unmapped.
pub fn is_kpti_bss_guard_page(page_vaddr: u64) -> bool {
    if (page_vaddr & 0xfff) != 0 {
        return false;
    }
    if page_vaddr == bsp_double_fault_guard_page().start_address().as_u64()
        || page_vaddr == bsp_nmi_guard_page().start_address().as_u64()
        || page_vaddr == bsp_debug_guard_page().start_address().as_u64()
    {
        return true;
    }
    let ap_df_base = unsafe { &raw const AP_DOUBLE_FAULT_STACKS[0].0 as u64 };
    let ap_df_stride = DOUBLE_FAULT_STACK_SIZE as u64;
    let ap_df_end = ap_df_base + (MAX_CPUS as u64) * ap_df_stride;
    if page_vaddr >= ap_df_base + ap_df_stride && page_vaddr < ap_df_end {
        let offset = page_vaddr - ap_df_base;
        if offset.is_multiple_of(ap_df_stride) {
            return true;
        }
    }
    let ap_nmi_base = unsafe { &raw const AP_NMI_STACKS[0].0 as u64 };
    let ap_nmi_stride = NMI_STACK_SIZE as u64;
    let ap_nmi_end = ap_nmi_base + (MAX_CPUS as u64) * ap_nmi_stride;
    if page_vaddr >= ap_nmi_base + ap_nmi_stride && page_vaddr < ap_nmi_end {
        let offset = page_vaddr - ap_nmi_base;
        if offset.is_multiple_of(ap_nmi_stride) {
            return true;
        }
    }
    let ap_debug_base = unsafe { &raw const AP_DEBUG_STACKS[0].0 as u64 };
    let ap_debug_stride = DEBUG_STACK_SIZE as u64;
    let ap_debug_end = ap_debug_base + (MAX_CPUS as u64) * ap_debug_stride;
    if page_vaddr >= ap_debug_base + ap_debug_stride && page_vaddr < ap_debug_end {
        let offset = page_vaddr - ap_debug_base;
        if offset.is_multiple_of(ap_debug_stride) {
            return true;
        }
    }
    false
}

/// Return the 16-byte-aligned top address of CPU `cpu_id`'s dedicated hardware
/// IRQ stack (0 if `cpu_id >= MAX_CPUS`).
#[inline]
pub fn hardirq_stack_top(cpu_id: usize) -> u64 {
    if cpu_id >= MAX_CPUS {
        return 0;
    }
    let start = VirtAddr::from_ptr(unsafe { &raw const PER_CPU_HARDIRQ_STACKS[cpu_id].0 });
    (start + HARDIRQ_STACK_SIZE as u64).as_u64()
}

/// Return the 16-byte-aligned top virtual address of CPU `cpu_id`'s slot inside
/// the per-address-space private KPTI entry-stack window (0 if `cpu_id >= MAX_CPUS`).
#[inline]
pub fn kpti_user_entry_stack_top(cpu_id: usize) -> u64 {
    if cpu_id >= MAX_CPUS {
        return 0;
    }
    kernel_core::KPTI_USER_ENTRY_STACK_VA_BASE
        + ((cpu_id as u64) + 1) * kernel_core::KPTI_USER_ENTRY_STACK_SLOT_BYTES
}

fn ensure_guard_pte(
    page: Page<Size4KiB>,
    frame_allocator: &mut impl PagingFrameAllocator<Size4KiB>,
) {
    unsafe {
        mm::page_table::ensure_pte_range(page.start_address(), 4096, frame_allocator)
            .unwrap_or_else(|error| {
                panic!(
                    "RF180-53: failed to demote IST guard page {:#x}: {:?}",
                    page.start_address().as_u64(),
                    error
                )
            });
    }
}

fn unmap_guard_page(
    manager: &mut mm::page_table::PageTableManager,
    page: Page<Size4KiB>,
    cpu_id: usize,
    kind: &'static str,
) {
    manager.unmap_page(page).unwrap_or_else(|error| {
        panic!(
            "RF180-53: CPU {} {} IST guard unmap failed at {:#x}: {:?}",
            cpu_id,
            kind,
            page.start_address().as_u64(),
            error
        )
    });
    if manager.translate_addr(page.start_address()).is_some() {
        panic!(
            "RF180-53: CPU {} {} IST guard remained present at {:#x}",
            cpu_id,
            kind,
            page.start_address().as_u64()
        );
    }
    let first_usable = page.start_address() + 4096u64;
    if manager.translate_addr(first_usable).is_none() {
        panic!(
            "RF180-53: CPU {} {} IST body is not mapped at {:#x}",
            cpu_id,
            kind,
            first_usable.as_u64()
        );
    }
}

fn verify_guard_page(
    manager: &mut mm::page_table::PageTableManager,
    page: Page<Size4KiB>,
    cpu_id: usize,
    kind: &'static str,
) {
    if manager.translate_addr(page.start_address()).is_some() {
        panic!(
            "RF180-53: CPU {} {} IST guard unexpectedly present at AP entry",
            cpu_id, kind
        );
    }
    if manager
        .translate_addr(page.start_address() + 4096u64)
        .is_none()
    {
        panic!(
            "RF180-53: CPU {} {} IST body unexpectedly absent at AP entry",
            cpu_id, kind
        );
    }
}

/// Install every BSP and AP IST guard before SMP publication.
///
/// The old BSP calls ran before W^X demotion and silently ignored
/// `ParentEntryHugePage`; the old AP path then mutated shared page tables after
/// AP startup without a global TLB shootdown. The BSP now first demotes every
/// target to a 4 KiB PTE, checks every unmap, verifies the adjacent stack body,
/// and publishes completion before INIT-SIPI-SIPI can run. No guard frame is
/// returned to the buddy allocator because these pages remain kernel-image
/// storage; only their virtual mappings are removed.
pub fn install_ist_guard_pages_before_smp(
    frame_allocator: &mut impl PagingFrameAllocator<Size4KiB>,
) {
    if IST_GUARDS_PREPARED.load(Ordering::Acquire) {
        panic!("RF180-53: IST guards installed more than once");
    }

    // Preflight all required huge-page demotions before removing the first
    // mapping. A demotion failure halts boot with every stack still mapped.
    ensure_guard_pte(bsp_double_fault_guard_page(), frame_allocator);
    ensure_guard_pte(bsp_nmi_guard_page(), frame_allocator);
    ensure_guard_pte(bsp_debug_guard_page(), frame_allocator);
    ensure_guard_pte(hardirq_guard_page(0), frame_allocator);
    for cpu_id in 1..MAX_CPUS {
        ensure_guard_pte(ap_double_fault_guard_page(cpu_id), frame_allocator);
        ensure_guard_pte(ap_nmi_guard_page(cpu_id), frame_allocator);
        ensure_guard_pte(ap_debug_guard_page(cpu_id), frame_allocator);
        ensure_guard_pte(hardirq_guard_page(cpu_id), frame_allocator);
    }

    unsafe {
        mm::page_table::with_kernel_manager(VirtAddr::new(0), |manager| {
            unmap_guard_page(manager, bsp_double_fault_guard_page(), 0, "double-fault");
            unmap_guard_page(manager, bsp_nmi_guard_page(), 0, "NMI");
            unmap_guard_page(manager, bsp_debug_guard_page(), 0, "debug");
            unmap_guard_page(manager, hardirq_guard_page(0), 0, "hardirq");
            for cpu_id in 1..MAX_CPUS {
                unmap_guard_page(
                    manager,
                    ap_double_fault_guard_page(cpu_id),
                    cpu_id,
                    "double-fault",
                );
                unmap_guard_page(manager, ap_nmi_guard_page(cpu_id), cpu_id, "NMI");
                unmap_guard_page(manager, ap_debug_guard_page(cpu_id), cpu_id, "debug");
                unmap_guard_page(manager, hardirq_guard_page(cpu_id), cpu_id, "hardirq");
            }
        });
    }
    kernel_core::register_kpti_bss_guard_predicate(is_kpti_bss_guard_page);
    IST_GUARDS_PREPARED.store(true, Ordering::Release);
}

/// 更新当前 CPU 指定 IST 栈顶
///
/// # Safety
///
/// 调用者必须确保 `stack_top` 是有效的栈顶地址且正确对齐。
pub unsafe fn set_ist_stack(index: usize, stack_top: VirtAddr) {
    let cpu_id = cpu_local::current_cpu_id();
    if cpu_id < MAX_CPUS && index < 7 {
        PER_CPU_TSS[cpu_id].interrupt_stack_table[index] = stack_top;
        if cpu_id == 0 {
            kernel_core::record_bsp_ist_stack_top(index, stack_top.as_u64());
        }
    }
}

/// 获取当前 CPU 的默认内核栈顶地址
///
/// Return the CPU-owned stack for tasks without a private kernel stack.
/// Context switches only update the active stack returned by `get_kernel_stack`.
pub fn default_kernel_stack_top() -> u64 {
    let cpu_id = cpu_local::current_cpu_id();
    if cpu_id < MAX_CPUS && PER_CPU_INIT[cpu_id].load(Ordering::Acquire) {
        PER_CPU_BOOT_STACK_TOP[cpu_id].load(Ordering::Acquire)
    } else {
        // Fallback for early boot (before per-CPU init)
        bsp_kernel_stack_top()
    }
}

/// Initialize GDT and TSS for an Application Processor (AP).
///
/// Each AP gets its own TSS and GDT to enable proper
/// privilege level transitions and interrupt handling.
///
/// # Arguments
///
/// * `cpu_id` - The logical CPU ID for this AP
/// * `kernel_stack_top` - The kernel stack top address for this AP
///
/// # Safety
///
/// Must only be called once per AP during SMP bring-up, after the AP
/// has switched to 64-bit mode but before any interrupt handling.
pub unsafe fn init_for_ap(cpu_id: usize, kernel_stack_top: u64) {
    if cpu_id == 0 {
        panic!("init_for_ap called for BSP (CPU 0)");
    }
    if cpu_id >= MAX_CPUS {
        panic!("CPU ID {} exceeds MAX_CPUS {}", cpu_id, MAX_CPUS);
    }
    if !IST_GUARDS_PREPARED.load(Ordering::Acquire) {
        panic!("RF180-53: AP entered before BSP IST guards were published");
    }

    // APs use a dedicated per-CPU IST stack for double-fault
    // handling so that a kernel stack overflow does not corrupt the #DF
    // handler's stack (which would escalate to a triple fault).
    let df_stack_start =
        x86_64::VirtAddr::from_ptr(unsafe { &raw const AP_DOUBLE_FAULT_STACKS[cpu_id].0 });
    let df_stack_top = (df_stack_start + DOUBLE_FAULT_STACK_SIZE as u64).as_u64();

    // Per-AP dedicated NMI IST stack.
    let nmi_stack_start = x86_64::VirtAddr::from_ptr(unsafe { &raw const AP_NMI_STACKS[cpu_id].0 });
    let nmi_stack_top = (nmi_stack_start + NMI_STACK_SIZE as u64).as_u64();

    // Per-AP dedicated #DB IST stack (CVE-2018-8897 mitigation).
    let debug_stack_start =
        x86_64::VirtAddr::from_ptr(unsafe { &raw const AP_DEBUG_STACKS[cpu_id].0 });
    let debug_stack_top = (debug_stack_start + DEBUG_STACK_SIZE as u64).as_u64();

    // APs never mutate the shared kernel page tables. Verify the
    // BSP-prepared guards before loading a TSS that depends on those stacks.
    unsafe {
        mm::page_table::with_kernel_manager(VirtAddr::new(0), |manager| {
            verify_guard_page(
                manager,
                ap_double_fault_guard_page(cpu_id),
                cpu_id,
                "double-fault",
            );
            verify_guard_page(manager, ap_nmi_guard_page(cpu_id), cpu_id, "NMI");
            verify_guard_page(manager, ap_debug_guard_page(cpu_id), cpu_id, "debug");
            verify_guard_page(manager, hardirq_guard_page(cpu_id), cpu_id, "hardirq");
        });
    }

    init_per_cpu_gdt(
        cpu_id,
        kernel_stack_top,
        df_stack_top,
        nmi_stack_top,
        debug_stack_top,
    );
    load_per_cpu_gdt(cpu_id);
}

/// Legacy init_for_ap without parameters (for backward compatibility).
///
/// # Safety
///
/// This function is deprecated. Use `init_for_ap(cpu_id, kernel_stack_top)` instead.
#[deprecated(note = "Use init_for_ap(cpu_id, kernel_stack_top) instead")]
pub unsafe fn init_for_ap_legacy() {
    // This should not be called - panic to catch usage
    panic!("init_for_ap_legacy is deprecated, use init_for_ap(cpu_id, kernel_stack_top)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_switches_preserve_the_guarded_boot_stack() {
        static mut GUARDED: AlignedStack<KERNEL_STACK_SIZE> = AlignedStack([0; KERNEL_STACK_SIZE]);
        static mut TASK: AlignedStack<KERNEL_STACK_SIZE> = AlignedStack([0; KERNEL_STACK_SIZE]);
        let boot = bsp_kernel_stack_top();
        let guarded = &raw const GUARDED as u64 + KERNEL_STACK_SIZE as u64;
        let task = &raw const TASK as u64 + KERNEL_STACK_SIZE as u64;

        // SAFETY: this is the sole hosted writer of CPU 0's GDT/TSS and
        // syscall stack state. All stacks have static storage. Do not LGDT/LTR.
        unsafe {
            init_per_cpu_gdt(
                0,
                boot,
                &raw const BSP_DOUBLE_FAULT_STACK as u64 + DOUBLE_FAULT_STACK_SIZE as u64,
                &raw const BSP_NMI_STACK as u64 + NMI_STACK_SIZE as u64,
                &raw const BSP_DEBUG_STACK as u64 + DEBUG_STACK_SIZE as u64,
            );
            assert_eq!(default_kernel_stack_top(), boot);
            assert_eq!(selectors().kernel_code.0, 0x08);
            assert_eq!(selectors().kernel_data.0, 0x10);

            set_default_kernel_stack_top(guarded);
            assert_eq!(get_kernel_stack().as_u64(), guarded);
            set_kernel_stack(task);
            assert_eq!(get_kernel_stack().as_u64(), task);
            assert_eq!(default_kernel_stack_top(), guarded);

            // With KPTI active, changing the logical stack leaves hardware
            // RSP0 pinned until the scheduler switches back to a kernel root.
            crate::syscall::arch_set_kpti_cr3s(0x1000, 0x2000, task);
            set_kernel_stack(default_kernel_stack_top());
            assert_eq!(get_kernel_stack().as_u64(), guarded);
            let entry = PER_CPU_TSS[0].privilege_stack_table[0];
            assert_eq!(entry.as_u64(), kpti_user_entry_stack_top(0));
            crate::syscall::arch_set_kpti_cr3s(0x2000, 0x2000, 0);
            let rsp0 = PER_CPU_TSS[0].privilege_stack_table[0];
            assert_eq!(rsp0.as_u64(), guarded);
        }
    }

    #[test]
    fn gdt_load_clears_data_selectors_and_keeps_kernel_ss() {
        // Loading a GDT and replacing the host TLS selectors cannot run at CPL3.
        let loader = include_str!("gdt.rs")
            .split_once("unsafe fn load_per_cpu_gdt(")
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        let writes: alloc::vec::Vec<_> = loader
            .lines()
            .map(str::trim)
            .filter(|line| {
                line.starts_with("gdt.load(")
                    || line.contains("::set_reg(")
                    || line.starts_with("load_tss(")
            })
            .collect();
        assert_eq!(
            writes,
            [
                "gdt.load();",
                "CS::set_reg(selectors.kernel_code);",
                "SS::set_reg(selectors.kernel_data);",
                "DS::set_reg(SegmentSelector(0));",
                "ES::set_reg(SegmentSelector(0));",
                "FS::set_reg(SegmentSelector(0));",
                "GS::set_reg(SegmentSelector(0));",
                "load_tss(selectors.tss);",
            ]
        );
    }

    #[test]
    fn debug_ist_index_and_guard_predicate() {
        assert_eq!(DEBUG_IST_INDEX, 2);
        assert_ne!(DEBUG_IST_INDEX, DOUBLE_FAULT_IST_INDEX);
        assert_ne!(DEBUG_IST_INDEX, NMI_IST_INDEX);
        assert!(DEBUG_STACK_SIZE >= 2 * 4096);

        let bsp_guard = bsp_debug_guard_page().start_address().as_u64();
        assert!(is_kpti_bss_guard_page(bsp_guard));
        assert!(!is_kpti_bss_guard_page(bsp_guard + 4096));

        let ap1_guard = ap_debug_guard_page(1).start_address().as_u64();
        assert!(is_kpti_bss_guard_page(ap1_guard));
        assert!(!is_kpti_bss_guard_page(ap1_guard + 4096));
    }
}
