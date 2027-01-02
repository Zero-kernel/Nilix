#![no_std]
#![cfg_attr(target_os = "none", no_main)]
#![feature(alloc_error_handler)]
#![allow(unused_imports)]
#![allow(unused_variables)]
#![allow(dead_code)]
#![allow(unused_assignments)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::ptr_arg)]
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::new_without_default)]
#![allow(clippy::while_let_loop)]
#![allow(clippy::ifs_same_cond)]
#![allow(clippy::question_mark)]
#![allow(clippy::manual_strip)]
#![allow(clippy::if_same_then_else)]
#![allow(clippy::redundant_pattern_matching)]
#![allow(clippy::assertions_on_constants)]
#![allow(clippy::explicit_counter_loop)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::redundant_closure)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::string_lit_as_bytes)]
#![allow(clippy::unnecessary_safety_doc)]
#![allow(clippy::doc_overindented_list_items)]
#![allow(clippy::doc_lazy_continuation)]
#![allow(clippy::declare_interior_mutable_const)]
#![allow(clippy::fn_to_numeric_cast)]
#![allow(clippy::type_complexity)]
#![allow(clippy::collapsible_if)]
#![allow(unused_doc_comments)]
#![allow(unused_macros)]
#![allow(unused_unsafe)]
#![allow(unused_mut)]

extern crate alloc;

// Cargo builds the binary alongside integration tests even without an
// explicit host_harness feature. Only the bare-metal target owns _start,
// panic and allocation failure. Host builds use the standard runtime.
#[cfg(not(target_os = "none"))]
extern crate std;
#[cfg(not(any(test, target_os = "none")))]
fn main() {}

use core::panic::PanicInfo;
use mm::memory::BootInfo;

// 引入模块化子系统，drivers需要在最前面以便使用其宏
#[macro_use]
extern crate drivers;
extern crate arch;
extern crate block;
extern crate cap;
extern crate ipc;
extern crate kernel_core;
extern crate livepatch;
extern crate mm;
extern crate net;
extern crate sched;
extern crate security;
extern crate vfs; // Boot-time ECDSA key validation
#[macro_use]
extern crate audit;
extern crate compliance;
extern crate trace;
#[macro_use]
extern crate klog;

// A.3 Audit capability gate imports
use kernel_core::process::{current_host_operation_allowed, HostOperation};
// Observability: Counter integration for allocation failures
use trace::counters::{increment_counter, TraceCounter};

/// Enable allocation-failure accounting once boot reaches trace initialization.
/// Counter storage itself is static and available to earlier IRQ handlers.
static COUNTERS_READY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Flag to distinguish early-boot context from post-boot kernel threads.
///
/// Set before enabling interrupts. Only early initialization without a
/// current task can access the audit and trace hooks without a grant.
static BOOT_PHASE_COMPLETE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn boot_or_host_grant(op: HostOperation) -> bool {
    (!BOOT_PHASE_COMPLETE.load(core::sync::atomic::Ordering::Acquire)
        && kernel_core::process::current_pid().is_none())
        || current_host_operation_allowed(op)
}

fn boot_or_audit_grant(op: HostOperation) -> Result<(), audit::AuditError> {
    if !BOOT_PHASE_COMPLETE.load(core::sync::atomic::Ordering::Acquire)
        && kernel_core::process::current_pid().is_none()
    {
        return Ok(());
    }
    kernel_core::process::current_audit_authorization(op)
}

// The SYSRET/IRET user RFLAGS clear set and the
// signal-return sanitizer must agree; neither crate depends on the other.
const _: () =
    assert!(arch::syscall::RFLAGS_USER_CLEAR == kernel_core::signal_frame::RFLAGS_USER_CLEAR);

// Bridge the net crate's allocation-free weak-ISN observation to
// the tamper-evident audit stream without introducing a dependency cycle.
fn audit_weak_isn_observation(count: u32) {
    let _ = audit::emit_weak_isn_observation(count, kernel_core::time::get_ticks());
}

/// Hardware MSI-X interrupt handler for `virtio-net` RX queue 0.
///
/// Runs in hardware IRQ context with IF=0 and performs zero allocations or
/// locks: arms the NAPI reschedule hint, raises `SoftirqVec::NetRx`, and
/// requests an immediate reschedule so incoming packets drain without waiting
/// for the fallback timer interval.
static BLOCK_IO_WAIT_QUEUES: [net::WaitQueue; 16] = [const { net::WaitQueue::new_const() }; 16];

fn block_io_can_sleep() -> bool {
    kernel_core::scheduler_hook::process_deferred_work_ready()
        && x86_64::instructions::interrupts::are_enabled()
        && arch::current_cpu().preemptible()
        && !arch::current_cpu().in_irq()
        && !arch::current_cpu().in_soft_progress()
        && !kernel_core::softirq::in_softirq()
        && kernel_core::current_pid().is_some()
}

fn block_io_wake_epoch(channel: u64) -> u64 {
    BLOCK_IO_WAIT_QUEUES[(channel as usize) & 15].wake_epoch()
}

fn block_io_wait_since(channel: u64, expected_epoch: u64, timeout_ns: u64) -> block::BlockWaitStep {
    if !block_io_can_sleep() {
        return block::BlockWaitStep::NotSleepable;
    }
    match kernel_core::syscall::wait_queue_since_with_tick_fallback(
        &BLOCK_IO_WAIT_QUEUES[(channel as usize) & 15],
        expected_epoch,
        timeout_ns,
    ) {
        net::WaitOutcome::Woken => block::BlockWaitStep::Woken,
        net::WaitOutcome::TimedOut => block::BlockWaitStep::TimedOut,
        net::WaitOutcome::Interrupted | net::WaitOutcome::NoProcess | net::WaitOutcome::Closed => {
            if block_io_can_sleep() {
                let _ = kernel_core::scheduler_hook::try_yield_if_preemptible();
                block::BlockWaitStep::TimedOut
            } else {
                block::BlockWaitStep::NotSleepable
            }
        }
    }
}

fn block_io_wake_all(channel: u64) {
    BLOCK_IO_WAIT_QUEUES[(channel as usize) & 15].wake_all();
}

fn virtio_net_msi_irq_handler(_vector: u8) {
    net::mark_rx_napi_resched_pending();
    kernel_core::softirq::raise_softirq_irqoff(kernel_core::softirq::SoftirqVec::NetRx);
    kernel_core::request_resched_from_irq();
}

struct NetMsiSlot {
    bdf: (u8, u8, u8),
    preprobed: Option<block::pcie::PreprobedMsixBar>,
    alloc: Option<block::pcie::MsiAllocation>,
}

static NET_PCI_MSI_SLOTS: spin::Mutex<[Option<NetMsiSlot>; 4]> =
    spin::Mutex::new([const { None }; 4]);

fn net_pci_msi_preprobe(bus: u8, dev: u8, func: u8) {
    let bdf = block::pcie::PciBdf::new(0, bus, dev, func);
    let preprobed = block::pcie::preprobe_msix_bar(bdf);
    let mut slots = NET_PCI_MSI_SLOTS.lock();
    if let Some(existing) = slots
        .iter_mut()
        .flatten()
        .find(|s| s.bdf == (bus, dev, func))
    {
        existing.preprobed = preprobed;
        return;
    }
    if let Some(empty) = slots.iter_mut().find(|s| s.is_none()) {
        *empty = Some(NetMsiSlot {
            bdf: (bus, dev, func),
            preprobed,
            alloc: None,
        });
    }
}

fn net_pci_msi_enable(bus: u8, dev: u8, func: u8) -> bool {
    let preprobed = {
        let mut slots = NET_PCI_MSI_SLOTS.lock();
        slots
            .iter_mut()
            .flatten()
            .find(|s| s.bdf == (bus, dev, func))
            .and_then(|s| s.preprobed.take())
    };
    let bdf = block::pcie::PciBdf::new(0, bus, dev, func);
    match block::pcie::enable_device_msi(bdf, Some(virtio_net_msi_irq_handler), None, preprobed) {
        Ok(alloc) => {
            if alloc.mode() != block::pcie::MsiMode::MsiX {
                // VirtIO-PCI modern queue vectors require MSI-X; disarm plain MSI cleanly.
                drop(alloc);
                return false;
            }
            let vec = alloc.vector();
            let mut slots = NET_PCI_MSI_SLOTS.lock();
            if let Some(slot) = slots
                .iter_mut()
                .flatten()
                .find(|s| s.bdf == (bus, dev, func))
            {
                slot.alloc = Some(alloc);
            } else if let Some(empty) = slots.iter_mut().find(|s| s.is_none()) {
                *empty = Some(NetMsiSlot {
                    bdf: (bus, dev, func),
                    preprobed: None,
                    alloc: Some(alloc),
                });
            } else {
                drop(alloc);
                return false;
            }
            klog_always!(
                "      ✓ virtio-net MSI-X armed @ {:02x}:{:02x}.{} (vector=0x{:02x})",
                bus,
                dev,
                func,
                vec
            );
            true
        }
        Err(_) => false,
    }
}

fn net_pci_msi_rollback(bus: u8, dev: u8, func: u8) {
    let mut slots = NET_PCI_MSI_SLOTS.lock();
    for slot in slots.iter_mut() {
        if slot.as_ref().is_some_and(|s| s.bdf == (bus, dev, func)) {
            *slot = None;
            break;
        }
    }
}

fn net_pci_msi_commit(bus: u8, dev: u8, func: u8) {
    let mut slots = NET_PCI_MSI_SLOTS.lock();
    if let Some(slot) = slots
        .iter_mut()
        .flatten()
        .find(|s| s.bdf == (bus, dev, func))
    {
        if let Some(ref mut alloc) = slot.alloc {
            alloc.commit_mmio();
        }
    }
}

fn register_virtio_net_msi_hooks() {
    net::register_pci_msi_hooks(net::NetPciMsiHooks {
        preprobe: net_pci_msi_preprobe,
        enable: net_pci_msi_enable,
        rollback: net_pci_msi_rollback,
        commit: net_pci_msi_commit,
    });
}

mod boot_program;

// 演示模块
mod demo;
mod integration_test;
mod interrupt_demo;
mod pci_hw;
mod runtime_tests;
mod shell;
mod stack_guard;
mod syscall_demo;
mod test_framework;
#[cfg(feature = "trace_phase_probe")]
mod trace_phase_probe;
mod usermode_test;

// 串口端口
const SERIAL_PORT: u16 = 0x3F8;

unsafe fn outb(port: u16, val: u8) {
    core::arch::asm!(
        "out dx, al",
        in("dx") port,
        in("al") val,
    );
}

unsafe fn serial_write_byte(byte: u8) {
    outb(SERIAL_PORT, byte);
}

unsafe fn serial_write_str(s: &str) {
    for byte in s.bytes() {
        serial_write_byte(byte);
    }
}

/// Parsed Linux-style boot command line options (`selftest=1`, `selftest_disk=vda`, `init=<path>`,
/// `init_arg=<arg>`, `root=<dev>`, `debug_shell=1`).
struct BootCmdlineOptions {
    selftest: bool,
    // A disposable whole device selected separately from runtime selftests.
    selftest_disk: Option<&'static str>,
    /// Explicit physical register page for a platform VirtIO-MMIO disk.
    virtio_blk_mmio: Option<u64>,
    init_path: Option<alloc::string::String>,
    init_args: alloc::vec::Vec<alloc::string::String>,
    root_dev: Option<alloc::string::String>,
    /// Enable full-syscall auditing (`SyscallAuditMode::All`) via `audit=all` / `audit_all=1`.
    audit_all: bool,
    /// Explicit boot-cmdline override for the Ring-0 serial debug shell
    /// (`debug_shell=0|1`, `ring0_shell=0|1`, `nodebug_shell`, `noring0_shell`).
    debug_shell: Option<bool>,
}

fn parse_boot_cmdline_options(boot_info: Option<&BootInfo>) -> BootCmdlineOptions {
    let mut opts = BootCmdlineOptions {
        selftest: false,
        selftest_disk: None,
        virtio_blk_mmio: None,
        init_path: None,
        init_args: alloc::vec::Vec::new(),
        root_dev: None,
        audit_all: false,
        debug_shell: None,
    };
    let Some(info) = boot_info else {
        return opts;
    };
    let Some(raw) = info.cmdline.get(..info.cmdline_len) else {
        return opts;
    };
    if raw.contains(&0) {
        return opts;
    }
    let Ok(text) = core::str::from_utf8(raw) else {
        return opts;
    };
    let mut scratch_seen = false;
    for tok in text.split_ascii_whitespace() {
        if tok.eq_ignore_ascii_case("selftest=0")
            || tok.eq_ignore_ascii_case("selftest=off")
            || tok.eq_ignore_ascii_case("noselftest")
        {
            opts.selftest = false;
        } else if tok.eq_ignore_ascii_case("selftest=1") || tok.eq_ignore_ascii_case("selftest=on")
        {
            opts.selftest = true;
        } else if let Some(val) = tok.strip_prefix("selftest_disk=") {
            // Never guess a disk from an ambiguous or unsupported request.
            opts.selftest_disk = match (scratch_seen, val) {
                (false, "vda" | "/dev/vda") => Some("vda"),
                (false, "nvme0n1" | "/dev/nvme0n1") => Some("nvme0n1"),
                _ => None,
            };
            scratch_seen = true;
        } else if let Some(val) = tok.strip_prefix("virtio_blk_mmio=") {
            opts.virtio_blk_mmio = val
                .strip_prefix("0x")
                .and_then(|hex| u64::from_str_radix(hex, 16).ok());
        } else if let Some(val) = tok.strip_prefix("init=") {
            if !val.is_empty() {
                opts.init_path = Some(alloc::string::String::from(val));
            }
        } else if let Some(val) = tok.strip_prefix("init_arg=") {
            if !val.is_empty() {
                opts.init_args.push(alloc::string::String::from(val));
            }
        } else if let Some(val) = tok.strip_prefix("root=") {
            let trimmed = val.strip_prefix("/dev/").unwrap_or(val);
            if !trimmed.is_empty() {
                opts.root_dev = Some(alloc::string::String::from(trimmed));
            }
        } else if audit::is_audit_all_cmdline_token(tok) {
            opts.audit_all = true;
        } else if let Some(val) = boot_program::parse_debug_shell_cmdline_token(tok) {
            opts.debug_shell = Some(val);
        }
    }
    opts
}

/// Parse the hardening profile from the UEFI boot command line.
///
/// Invalid explicit security policy is a boot error, never a default downgrade.
fn parse_hardening_profile_from_cmdline(
    boot_info: &BootInfo,
) -> Option<compliance::HardeningProfile> {
    compliance::parse_boot_profile(&boot_info.cmdline, boot_info.cmdline_len)
        .unwrap_or_else(|reason| panic!("invalid boot security policy: {reason}"))
}

/// Test one whole logical sector and restore its original contents.
fn test_block_write(device: &alloc::sync::Arc<dyn block::BlockDevice>) -> bool {
    if device.is_read_only() {
        klog!(Info, "        [SKIP] Device is read-only");
        return false;
    }
    let geometry = match device.geometry() {
        Ok(geometry) => geometry,
        Err(error) => {
            klog!(Error, "        [FAIL] Invalid block geometry: {:?}", error);
            return false;
        }
    };
    if geometry.capacity_sectors() < 4 {
        klog!(Info, "        [SKIP] Device too small for write test");
        return false;
    }
    let sector_size = geometry.sector_size() as usize;
    let test_sector = geometry.capacity_sectors() - 2;
    let mut original = alloc::vec::Vec::new();
    let mut pattern = alloc::vec::Vec::new();
    let mut actual = alloc::vec::Vec::new();
    for buffer in [&mut original, &mut pattern, &mut actual] {
        if buffer.try_reserve_exact(sector_size).is_err() {
            klog!(Error, "        [FAIL] Block probe buffer allocation");
            return false;
        }
        buffer.resize(sector_size, 0u8);
    }
    for (index, byte) in pattern.iter_mut().enumerate() {
        *byte = [0xde, 0xad, 0xbe, 0xef][index % 4] ^ index as u8;
    }
    if device.read_sync(test_sector, &mut original) != Ok(sector_size) {
        klog!(Error, "        [FAIL] Cannot preserve block probe sector");
        return false;
    }
    klog!(
        Info,
        "        Writing test pattern to logical sector {} ({} bytes)...",
        test_sector,
        sector_size
    );
    let passed = device.write_sync(test_sector, &pattern) == Ok(sector_size)
        && device.read_sync(test_sector, &mut actual) == Ok(sector_size)
        && actual == pattern;
    // Attempt restoration even after a partial/failed write. Never report pass
    // unless the complete original sector was restored and read back exactly.
    let restored = device.write_sync(test_sector, &original) == Ok(sector_size)
        && device.read_sync(test_sector, &mut actual) == Ok(sector_size)
        && actual == original;
    if passed && restored {
        klog_always!(
            "KSA-019-BLOCK PASS sector_bytes={} sector={} capacity_sectors={} restored=exact",
            sector_size,
            test_sector,
            geometry.capacity_sectors(),
        );
        klog!(
            Info,
            "        [PASS] Write/read verification successful (original restored)"
        );
        true
    } else {
        klog!(
            Error,
            "        [FAIL] Block round-trip={} restoration={}",
            passed,
            restored
        );
        false
    }
}

/// IRQ-safe polling fallback until a dedicated VT-d fault vector is wired.
/// Restricted to CPU 0 at 10 Hz (every 100 ticks) so APs do not perform
/// uncached `FSTS` MMIO reads or contend on `pipeline_claim` every tick (#438).
fn iommu_fault_capture_tick() {
    static NEXT_POLL_TICK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    if !iommu::should_poll_iommu_faults(
        kernel_core::current_cpu_id(),
        kernel_core::get_ticks,
        &NEXT_POLL_TICK,
    ) {
        return;
    }
    if iommu::capture_dma_faults_irq() {
        kernel_core::request_soft_progress_from_irq();
        kernel_core::request_resched_from_irq();
    }
}

/// Blocking/logging containment half, invoked only by the process-context
/// deferred-work hook in `reschedule_if_needed`.
fn iommu_fault_drain_deferred() {
    // Claim contention leaves hardware FRCD state untouched and sets the
    // recapture level. Re-scan first at every soft progress point, then perform
    // one bounded containment transaction.
    let _ = iommu::capture_dma_faults_irq();
    let _ = iommu::drain_dma_fault_work();
    if iommu::capture_dma_faults_irq() {
        kernel_core::request_soft_progress_from_irq();
    }
}

#[cfg_attr(target_os = "none", no_mangle)]
pub extern "C" fn _start(boot_info_ptr: u64) -> ! {
    // 禁用中断 - 必须首先做！
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
    }

    // 发送串口消息表示内核已启动
    unsafe {
        serial_write_str("Kernel _start entered\n");
    }

    // 解析 Bootloader 传递的 BootInfo 指针（必须在任何 println! 之前）
    // Bootloader 通过 rdi 寄存器传递 BootInfo 指针（System V AMD64 ABI）
    let boot_info = boot_info_from_ptr(boot_info_ptr);

    // 初始化 framebuffer 控制台（现代 GOP 方式，必须在第一个 println! 之前）
    if let Some(info) = boot_info {
        // C3 (#90): a firmware that hands over a GOP framebuffer — or leaves
        // the display adapter in a Blt-only GOP graphics mode (width/height > 0
        // with base == 0) — has left the display in graphics mode. The legacy
        // VGA text buffer is then not the display, so console output must not
        // be mirrored into 0xB8000.
        let framebuffer_offered = info.framebuffer.base != 0 && info.framebuffer.size != 0;
        let gop_graphics_mode =
            framebuffer_offered || info.framebuffer.width != 0 || info.framebuffer.height != 0;
        if gop_graphics_mode {
            drivers::vga_buffer::disable_text_display();
        }
        if !framebuffer_offered {
            if gop_graphics_mode {
                unsafe {
                    serial_write_str(
                        "Framebuffer unavailable: Blt-only GOP graphics mode; keeping serial console\n",
                    );
                }
            }
        } else if !mm::validate_framebuffer_region(&info.framebuffer, &info.memory_map) {
            // Do not trust a GOP pointer solely because its
            // dimensions fit.  The physical range must also be covered by an
            // allowed firmware memory descriptor before any pixel write.
            unsafe {
                serial_write_str("Framebuffer rejected: not covered by memory map\n");
            }
        } else {
            // 转换 mm::memory::FramebufferInfo 到 drivers::framebuffer::FramebufferInfo
            let fb_info = drivers::framebuffer::FramebufferInfo {
                base: info.framebuffer.base,
                size: info.framebuffer.size,
                width: info.framebuffer.width,
                height: info.framebuffer.height,
                stride: info.framebuffer.stride,
                pixel_format: match info.framebuffer.pixel_format {
                    mm::memory::PixelFormat::Rgb => drivers::framebuffer::PixelFormat::Rgb,
                    mm::memory::PixelFormat::Bgr => drivers::framebuffer::PixelFormat::Bgr,
                    mm::memory::PixelFormat::Unknown => drivers::framebuffer::PixelFormat::Unknown,
                },
            };
            drivers::framebuffer::init(&fb_info);
            // The driver checks what the memory map cannot: that the geometry
            // fits the region and whether the range is reachable through the
            // boot page tables. Above-4-GiB framebuffers stay deferred until
            // `relocate_framebuffer()` maps them into the high half.
            unsafe {
                if drivers::framebuffer::is_initialized() {
                    serial_write_str("Framebuffer console initialized\n");
                } else if drivers::framebuffer::is_deferred() {
                    serial_write_str(
                        "Framebuffer console deferred: above 4 GiB identity map; keeping serial until relocation\n",
                    );
                } else {
                    serial_write_str("Framebuffer rejected: geometry does not fit its region\n");
                }
            }
        }
        // C3 (#90): whichever check refused the framebuffer, this boot has no
        // display. Say so once (deferred framebuffers activate in relocate_framebuffer).
        if !drivers::vga_buffer::has_display() && !drivers::framebuffer::is_deferred() {
            unsafe {
                serial_write_str("No display: console output goes to the serial port only\n");
            }
        }
    }

    // 初始化VGA驱动（后备，framebuffer 初始化后 VGA 输出会被跳过）
    drivers::vga_buffer::init();

    // Wire klog profile as early as possible — before the first
    // klog_always! banner — so Secure profile suppresses all boot output.
    // This parse happens before the heap is ready, so it uses only stack
    // and BootInfo data.  The profile is set again after PolicySurface
    // initialization for defense-in-depth.
    if let Some(info) = boot_info {
        if let Some(early_profile) = parse_hardening_profile_from_cmdline(info) {
            let klog_profile = match early_profile {
                compliance::HardeningProfile::Secure => klog::KlogProfile::Secure,
                compliance::HardeningProfile::Balanced => klog::KlogProfile::Balanced,
                compliance::HardeningProfile::Performance => klog::KlogProfile::Performance,
            };
            klog::set_profile(klog_profile);
        } else {
            // Default: Balanced (show boot banners)
            klog::set_profile(klog::KlogProfile::Balanced);
        }
    } else {
        klog::set_profile(klog::KlogProfile::Balanced);
    }
    klog::register_monotonic_ms(kernel_core::time::current_timestamp_ms);

    klog_always!("==============================");
    klog_always!("  Nilix OS Kernel v1.6.0");
    klog_always!("==============================");
    klog_always!();

    // Latch the LAPIC MMIO base + APIC mode into cpu_local BEFORE the
    // IDT is installed. After the IDT loads, an early exception handler can reach
    // current_cpu_id()/current_pid() (per-CPU lookup), so publishing here makes the
    // x2APIC/relocated-base fail-closed guard cover the very first such access. The
    // call only reads IA32_APIC_BASE and stores atomics; it is re-run (idempotently)
    // at each LAPIC init.
    unsafe {
        arch::apic::publish_lapic_state();
    }

    // 阶段1：初始化中断处理
    klog_always!("[1/3] Initializing interrupts...");
    arch::interrupts::init();
    klog_always!("      ✓ IDT loaded with 20+ handlers");

    // 阶段2：初始化内存管理
    klog_always!("[2/3] Initializing memory management...");
    if let Some(info) = boot_info {
        mm::memory::init_with_bootinfo(info);
        klog_always!("      ✓ Heap and Buddy allocator ready (using BootInfo)");
    } else {
        klog_always!("      ! BootInfo missing, using fallback initialization");
        mm::memory::init();
        klog_always!("      ✓ Heap and Buddy allocator ready (fallback mode)");
    }

    // Publish the kernel-heap byte-budget arbiter immediately after the
    // heap is live and BEFORE any subsystem that sizes retained metadata from
    // these budgets allocates (page cache, conntrack, futex, audit, exec).
    // Fail-closed: over-committed hard floors panic here rather than OOM later.
    mm::publish_heap_budgets();
    klog_always!("      ✓ Heap budget arbiter published (hard floors coexistence proven)");
    // R2: pre-reserve the blocking-wait registries (STDIN_WAITERS) to
    // WAITER_REGISTRY_MAX_ENTRIES so per-blocked-task pushes are allocation-free
    // (closes the unledgered-drift + alloc-under-spinlock residual). Boot-time,
    // single-threaded, pre-scheduler; a failure is a broken-partition condition.
    kernel_core::syscall::init_blocking_waiter_registries()
        .expect("D1-RES: blocking-wait registry boot pre-reserve failed");

    // 初始化页表管理器
    // Bootloader 创建了恒等映射（物理地址 == 虚拟地址），所以物理偏移量为 0
    unsafe {
        mm::page_table::init(x86_64::VirtAddr::new(0));
    }
    klog_always!("      ✓ Page table manager initialized");

    // Forked kernel CR3s inherit high-half mappings, not the bootstrap identity
    // map. CPU lookup and IRQ acknowledgement must keep working after that switch.
    unsafe {
        arch::apic::map_lapic_mmio().expect("LAPIC high-half MMIO mapping failed");
    }
    relocate_framebuffer();

    // Prove all guarded-stack data and page-table frames roll back
    // under zero, upper-level, and partial-mapping allocation failures before
    // KPTI creates peer roots that would make upper-table detachment unsafe.
    unsafe {
        stack_guard::run_rollback_self_test();
    }
    #[cfg(feature = "iommu_init_probe")]
    unsafe {
        mm::page_table::run_mmio_rollback_self_test();
        iommu::run_register_mapping_probes();
    }

    // 安装内核栈守护页（必须在 mm 初始化后、启用中断前）
    klog_always!("[2.5/3] Installing kernel stack guard pages...");
    unsafe {
        match stack_guard::install() {
            Ok(()) => {
                klog_always!("      ✓ Guard pages installed for kernel stacks");
            }
            Err(e) => {
                klog!(Warn, "      ! Failed to install guard pages: {:?}", e);
                klog!(Warn, "      ! Continuing with static stacks (less safe)");
            }
        }
    }

    // Approach A: leave the firmware stack. It is an
    // identity-mapped address, and user address spaces carry no identity map,
    // so the BSP must not be on it when it first loads a process root.
    let bsp_stack_top = unsafe { stack_guard::install_bsp_stack() }
        .expect("D0-ISO-1: the BSP's high-half boot stack could not be mapped");
    klog_always!(
        "      ✓ BSP moved to its guarded high-half stack (top 0x{:x})",
        bsp_stack_top.as_u64()
    );
    // SAFETY: the stack is mapped, 16-byte aligned at its top, and owned by
    // this CPU; interrupts are off, and nothing on the firmware stack is
    // referenced after the switch (`kernel_main` re-derives `boot_info`).
    unsafe { continue_on_stack(bsp_stack_top.as_u64(), boot_info_ptr) }
}

/// U53-2b FIX: the BootInfo pointer is supplied by firmware-facing boot code
/// and must be validated before even an `as_ref` dereference. The bootloader
/// allocates one page below 4 GiB, which the boot page table identity-maps;
/// reject null, misaligned, wrapping, or out-of-window values.
fn boot_info_from_ptr(boot_info_ptr: u64) -> Option<&'static BootInfo> {
    if boot_info_ptr == 0 {
        return None;
    }
    let align = core::mem::align_of::<BootInfo>() as u64;
    let size = core::mem::size_of::<BootInfo>() as u64;
    let end = boot_info_ptr.checked_add(size);
    if boot_info_ptr % align != 0
        || boot_info_ptr < 0x1000
        || end.is_none_or(|value| value > 0x1_0000_0000)
    {
        None
    } else {
        unsafe { (boot_info_ptr as *const BootInfo).as_ref() }
    }
}

/// Approach A: the framebuffer's high-half window, in PDPT[509]
/// between the VT-d probe window and the BSP stack.
const FRAMEBUFFER_VIRT_BASE: u64 = 0xFFFF_FFFF_6400_0000;
// LEAD-KSTACK-WINDOW-1: fixed windows stay above the kernel-stack region.
const _: () = assert!(FRAMEBUFFER_VIRT_BASE >= mm::KSTACK_REGION_END);
const FRAMEBUFFER_VIRT_SIZE: usize = 0x0A00_0000;

/// Approach A: a framebuffer above the 1 GiB direct map
/// (OVMF puts it at 2 GiB) was drawn through the identity map, which user
/// address spaces no longer carry. Map it in the high half before the first
/// process root exists; without such a mapping the console is turned off.
fn relocate_framebuffer() {
    // Map what the console draws (stride x height), not the whole aperture GOP
    // reports, which can be all of VRAM.
    let Some((phys, drawn)) = drivers::framebuffer::get_drawn_region() else {
        return;
    };
    if !drivers::framebuffer::needs_relocation() {
        return; // drawn through the high-half direct map already
    }
    let mapped = drawn <= FRAMEBUFFER_VIRT_SIZE
        && x86_64::PhysAddr::try_new(phys)
            .ok()
            .is_some_and(|phys_addr| {
                unsafe {
                    mm::map_mmio(
                        x86_64::VirtAddr::new(FRAMEBUFFER_VIRT_BASE),
                        phys_addr,
                        drawn,
                        &mut mm::FrameAllocator::new(),
                    )
                }
                .is_ok()
            });
    if mapped {
        drivers::framebuffer::relocate(FRAMEBUFFER_VIRT_BASE, drawn);
        klog_always!("      ✓ Framebuffer mapped in the high half");
    } else {
        drivers::framebuffer::disable();
        klog_always!("      ! Framebuffer console off: no high-half mapping");
        if !drivers::vga_buffer::has_display() {
            klog_always!("      ! No display: console output goes to the serial port only");
        }
    }
}

/// Switch to `stack_top` and continue boot in [`kernel_main`].
///
/// # Safety
///
/// `stack_top` must be the 16-byte-aligned top of a mapped stack this CPU
/// owns, with interrupts off.
unsafe fn continue_on_stack(stack_top: u64, boot_info_ptr: u64) -> ! {
    core::arch::asm!(
        "mov rsp, {top}",
        "xor ebp, ebp",
        "call {main}",
        "ud2",
        top = in(reg) stack_top,
        main = sym kernel_main,
        in("rdi") boot_info_ptr,
        options(noreturn),
    );
}

/// The rest of boot, on the BSP's high-half stack; it never returns (the BSP
/// ends in the shell or idle loop).
extern "C" fn kernel_main(boot_info_ptr: u64) -> ! {
    let boot_info = boot_info_from_ptr(boot_info_ptr);

    // 安全加固（Phase 0: W^X, NX, Identity Map Cleanup, CSPRNG, kptr guard, Spectre）
    // Compliance: Use HardeningProfile to configure security settings
    klog_always!("[2.6/3] Applying security hardening...");
    let pending_security;
    let cpu_status;
    {
        let mut frame_allocator = mm::memory::FrameAllocator::new();

        // G.fin.1: Initialize boot-time locked PolicySurface as single source of truth.
        // Profile is now wired from the UEFI boot command line ("profile=secure").
        // Balanced is the default only when no profile= token was supplied.
        let (profile, profile_source) = boot_info
            .and_then(|info| parse_hardening_profile_from_cmdline(info))
            .map(|p| (p, compliance::ProfileSource::BootCmdline))
            .unwrap_or((
                compliance::HardeningProfile::Balanced,
                compliance::ProfileSource::Default,
            ));
        let policy = compliance::init_policy_surface(profile, profile_source);

        // Wire klog filter from hardening profile
        let klog_profile = match policy.profile {
            compliance::HardeningProfile::Secure => klog::KlogProfile::Secure,
            compliance::HardeningProfile::Balanced => klog::KlogProfile::Balanced,
            compliance::HardeningProfile::Performance => klog::KlogProfile::Performance,
        };
        klog::set_profile(klog_profile);

        // Generate SecurityConfig from the selected profile
        let phys_offset = mm::page_table::get_physical_memory_offset();
        let sec_config = policy.profile.security_config(phys_offset);

        klog_always!(
            "      Profile: {} (source: {:?}, audit_capacity: {})",
            policy.profile.name(),
            policy.source,
            policy.audit_ring_capacity
        );

        // Mix independent boot-time data (BootInfo layout, KASLR provenance,
        // RSDP, cmdline) into the CSPRNG seed pool before security::init()
        // so RNG seeding never relies solely on raw RDRAND/RDSEED output.
        if let Some(info) = boot_info {
            let mut boot_mix = [0u8; 72];
            boot_mix[0..8].copy_from_slice(&info.kaslr_slide.to_le_bytes());
            boot_mix[8..16].copy_from_slice(&info.kaslr_flags.to_le_bytes());
            boot_mix[16..24].copy_from_slice(&info.rsdp_address.to_le_bytes());
            boot_mix[24..32].copy_from_slice(&info.kernel_phys_base.to_le_bytes());
            boot_mix[32..40].copy_from_slice(&info.kernel_phys_size.to_le_bytes());
            boot_mix[40..48].copy_from_slice(&info.direct_map_base.to_le_bytes());
            boot_mix[48..56].copy_from_slice(&info.direct_map_limit.to_le_bytes());
            boot_mix[56..64].copy_from_slice(&info.initramfs_phys_base.to_le_bytes());
            boot_mix[64..72].copy_from_slice(&info.initramfs_phys_size.to_le_bytes());
            security::rng::mix_boot_entropy(&boot_mix);
            let cmd_len = info.cmdline_len.min(info.cmdline.len());
            if cmd_len > 0 {
                security::rng::mix_boot_entropy(&info.cmdline[..cmd_len]);
            }
        }

        // Secure boot tests CR4.SMEP and CR4.SMAP in security::init().
        // Enable and verify them before running those checks.
        cpu_status = arch::cpu_protection::enable_protections();
        arch::cpu_protection::require_supported_protections(cpu_status);
        match security::init(sec_config, &mut frame_allocator) {
            Ok(report) => {
                klog_always!("      ✓ Security hardening applied");
                klog!(
                    Info,
                    "        - Identity map: {:?}",
                    report.identity_cleanup
                );
                if let Some(nx) = &report.nx_summary {
                    klog!(
                        Info,
                        "        - NX enforced: {} pages protected",
                        nx.data_nx_pages
                    );
                }
                let mut rng_self_test_ok = false;
                if report.rng_ready {
                    klog_always!("        - CSPRNG ready (ChaCha20 + RDRAND/RDSEED)");
                    // Validate RNG without printing raw output.
                    // Printing raw entropy values is unnecessary and could be
                    // sensitive if RNG is not fully initialized.
                    // Use fill_random (FIPS boundary pub API).
                    let mut rng_test_buf = [0u8; 8];
                    match security::fill_random(&mut rng_test_buf) {
                        Ok(()) => {
                            rng_self_test_ok = true;
                            klog!(Info, "        - RNG self-test: passed");
                        }
                        Err(e) => klog!(Error, "        ! RNG self-test failed: {:?}", e),
                    }
                } else {
                    klog!(Warn, "        ! CSPRNG not ready");
                }
                // Compute the CSPRNG canary in a helper that returns BEFORE
                // `__stack_chk_guard` is overwritten (so its own stack-protector
                // epilogue checks against the unchanged bootstrap guard), then
                // publish the new guard directly from `kernel_main -> !` (which
                // never returns, before SMP APs or interrupts start).
                let (stack_canary_value, stack_canary_from_csprng) = compute_stack_canary();
                unsafe {
                    core::ptr::write_volatile(
                        core::ptr::addr_of_mut!(__stack_chk_guard),
                        stack_canary_value,
                    );
                }
                if report.kptr_guard_active {
                    klog!(Info, "        - kptr guard: active");
                }
                // Pin the kdump export redaction decision core (weak seed ⇒
                // constant sentinel; strong seed ⇒ kptr hash). Pure-predicate
                // test — passes deterministically whether or not the CSPRNG
                // reseed above succeeded.
                trace::kdump::run_kdump_redaction_self_test();
                klog!(Info, "        - kdump redaction self-test: passed (S-5)");
                if let Some(spectre) = &report.spectre_status {
                    klog!(Info, "        - Spectre mitigations: {}", spectre.summary());
                }

                // Secure redacts panic details. Diagnose a missing or unsafe
                // Spectre v2 path before the explicit profile lock, but defer
                // qualification until CR4 and KASLR are configured.
                if policy.profile == compliance::HardeningProfile::Secure
                    && !report.spectre_v2_protected()
                {
                    klog_force!(
                        "[POLICY] Secure requires hardware eIBRS/AutoIBRS when safe compiler retpoline is unavailable. No qualifying Spectre v2 mitigation is active."
                    );
                }

                // G.fin.1: Lock profile after security initialization.
                // PolicySurface already prevents set_profile() changes, but
                // lock_profile() provides defense-in-depth against direct calls.
                compliance::lock_profile();
                klog_always!("        - Profile locked (immutable until reboot)");
                // Install the LSM policy slot for ALL profiles
                // (kills the null-slot fallback branch), then install the
                // minimal enforcing secure-baseline policy under the Secure
                // profile — fail closed if the installation did not take.
                lsm::init();
                // The ring-3 oracle's test policy (denies six hooks for
                // a reserved real uid, otherwise permissive); syscall_test kernels
                // only, never under Secure.
                #[cfg(feature = "syscall_test")]
                if policy.profile != compliance::HardeningProfile::Secure {
                    lsm::set_policy(&lsm::SYSCALL_TEST_POLICY);
                }
                if policy.profile == compliance::HardeningProfile::Secure {
                    lsm::set_policy(&lsm::SECURE_BASELINE);
                    lsm::seal_policy();
                    if lsm::active_policy_name() != "secure-baseline" {
                        panic!(
                            "Secure profile requires the secure-baseline LSM policy (active: {})",
                            lsm::active_policy_name()
                        );
                    }
                }
                // Representative-denial self-test on the policy OBJECT —
                // profile-independent, no audit traffic, no global slot use.
                lsm::run_secure_baseline_self_test();
                klog_always!(
                    "        - LSM policy: {} (secure-baseline self-test passed)",
                    lsm::active_policy_name()
                );

                // Log PolicySurface enforcement summary so operators
                // can verify which security features are active at boot.
                let ps = compliance::policy();
                klog_always!("      PolicySurface enforcement:");
                klog_always!(
                    "        - panic_redact_details: {}",
                    ps.panic_redact_details
                );
                klog_always!("        - kaslr_fail_closed:    {}", ps.kaslr_fail_closed);
                klog_always!("        - kpti_fail_closed:     {}", ps.kpti_fail_closed);
                klog_always!("        - audit_fail_closed:    {}", ps.audit_fail_closed);
                klog_always!(
                    "        - debug_interfaces:     {}",
                    ps.debug_interfaces_enabled
                );
                klog_always!("        - spectre_mitigations:  {}", ps.spectre_mitigations);
                klog_always!("        - kptr_guard:           {}", ps.kptr_guard);
                klog_always!("        - strict_wxorx:         {}", ps.strict_wxorx);
                klog_always!("        - audit_ring_capacity:  {}", ps.audit_ring_capacity);
                pending_security = Some((report, rng_self_test_ok, stack_canary_from_csprng));
            }
            Err(e) => {
                // klog_force! — hardening failure must be visible in all profiles.
                klog_force!("      ! Security hardening failed: {:?}", e);
                // Secure profile must not boot without core mitigations.
                // A single hardware/config anomaly should not silently disable all
                // security hardening (W^X, NX, CSPRNG, Spectre mitigations).
                if policy.profile == compliance::HardeningProfile::Secure {
                    panic!(
                        "Security hardening failed in Secure profile: {:?} \
                         (use Balanced profile to allow degraded boot)",
                        e
                    );
                }
                klog_force!("      ! Continuing with reduced security");
                pending_security = None;
            }
        }

        // Install BSP and every possible AP IST guard only after
        // the kernel page tables are available and the normal hardening pass has
        // had the opportunity to demote section mappings. The guard installer
        // independently demotes any remaining huge parents (including the
        // Performance profile), checks every unmap, and publishes completion
        // before SMP startup.
        arch::gdt::install_ist_guard_pages_before_smp(&mut frame_allocator);
        klog_always!("      ✓ BSP/AP IST guard pages installed (double-fault + NMI)");

        // The page-table manager refuses the identity map (map,
        // unmap, reprotect), proven on the boot root before any user space.
        if unsafe { mm::page_table::run_kernel_owned_guard_self_test() } {
            klog_always!("      ✓ R192 page-table guards refuse the kernel-owned lower half");
        } else {
            klog_always!("      - R192 page-table guard self-test skipped: no boot identity map");
        }
    }

    // Report the capability actually available to callers.
    if !livepatch::SUPPORTED {
        klog_force!(
            "      Livepatch: fail-closed ({})",
            livepatch::UNSUPPORTED_REASON
        );
    } else if livepatch::has_placeholder_keys() {
        klog_force!("      ! WARNING: Livepatch ECDSA public keys are all-zero placeholders!");
        klog_force!("      ! Livepatch signature verification is non-functional.");
        klog_force!("      ! Provision production P-256 keys via NILIX_LIVEPATCH_PUBKEYS_FILE and NILIX_LIVEPATCH_BUILD_ID at build time.");
    } else {
        klog_always!(
            "      ✓ Livepatch trust root provisioned ({} P-256 key(s))",
            livepatch::trusted_key_count()
        );
    }

    // KASLR/KPTI/PCID initialization
    // Pass relocation separately from version-validated
    // randomization provenance. A deterministic non-zero slide is not KASLR.
    klog_always!("[2.65/3] Initializing KASLR/KPTI/PCID...");
    security::init_kaslr(boot_info.map(|info| security::BootKaslrState {
        slide: info.kaslr_slide,
        randomized: info.kaslr_randomized(),
    }));

    // PolicySurface-driven KASLR/KPTI fail-closed enforcement.
    // When kaslr_fail_closed is true (Secure profile), the kernel must not
    // boot with a fully deterministic layout. If full text KASLR is
    // unavailable, we allow boot only when Partial KASLR is active.
    let ps = compliance::policy();
    if ps.kaslr_fail_closed && !security::is_kaslr_enabled() {
        // Check partial KASLR as a fallback: if partial randomization is
        // active we log a warning but allow boot (defense-in-depth).
        if security::is_partial_kaslr_enabled() {
            // klog_force! — policy enforcement messages must be visible
            // even in Secure profile so operators can diagnose boot issues.
            klog_force!(
                "[POLICY] {} profile: full KASLR not active; partial KASLR in use",
                ps.profile.name()
            );
        } else {
            // Log before panic so operators see the reason even when
            // panic_redact_details is true (Secure profile).
            klog_force!(
                "[POLICY] {} profile: KASLR required but no randomization active — halting",
                ps.profile.name()
            );
            panic!(
                "KASLR is required in Secure profile but no randomization is active \
                 (boot with profile=balanced to allow degraded boot)"
            );
        }
    }
    if ps.kpti_fail_closed && !security::kaslr::FULL_KPTI_ISOLATION_SUPPORTED {
        klog_force!("[WARN] {} profile: full KPTI isolation unsupported; dual roots retain kernel data/heap/stacks and low aliases", ps.profile.name());
    }

    // Cache INVPCID capability for TLB shootdowns (uses CPUID + PCID state)
    mm::tlb_shootdown::init_invpcid_support();

    // CPU 硬件保护特性 (SMEP/SMAP/UMIP)
    klog_always!("[2.7/3] CPU protection features...");
    {
        // Issue #109 §4.2: publish the latched CR4.SMAP state once for
        // `UserAccessGuard` (verified on every AP before online publication).
        kernel_core::publish_smap_enabled(cpu_status.smap_enabled);
        if cpu_status.smep_enabled {
            klog_always!("        - SMEP: enabled (blocks kernel executing user pages)");
        } else if cpu_status.smep_supported {
            klog!(Warn, "        ! SMEP: supported but failed to enable");
        } else {
            klog_always!("        - SMEP: not supported by CPU");
        }
        if cpu_status.smap_enabled {
            klog_always!("        - SMAP: enabled (blocks kernel accessing user pages)");
        } else if cpu_status.smap_supported {
            klog!(Warn, "        ! SMAP: supported but failed to enable");
        } else {
            klog_always!("        - SMAP: not supported by CPU");
        }
        if cpu_status.umip_enabled {
            klog_always!("        - UMIP: enabled (blocks user SGDT/SIDT/SLDT)");
        } else if cpu_status.umip_supported {
            klog!(Warn, "        ! UMIP: supported but failed to enable");
        } else {
            klog_always!("        - UMIP: not supported by CPU");
        }
        if cpu_status.is_fully_protected() {
            klog_always!("      ✓ All CPU protections active");
        } else {
            klog_always!("      ! Partial CPU protection (some features unavailable)");
        }

        // Probe Intel CET (Shadow Stack + IBT) and activate CR4.CET when supported.
        #[cfg(target_os = "none")]
        {
            let cet_caps = arch::cet::enable_cet_if_supported();
            klog_always!(
                "        - CET/Retpoline: ss={}, ibt={}, cr4_cet={}, retpoline={}",
                cet_caps.shadow_stack,
                cet_caps.ibt,
                cet_caps.cr4_cet_enabled,
                cet_caps.retpoline_active
            );
        }

        // V-4 fix: No longer need to update SMAP status cache.
        // clac_if_smap() now reads CR4 directly for SMP safety.
    }

    // Enforce SMAP as a hard boot requirement.
    // The kernel unconditionally uses CLAC/STAC in syscall entry and usercopy paths.
    // Without SMAP these instructions may #UD, crashing every syscall.
    // NOTE: When building with --features kcov for fuzzing on QEMU (which lacks SMAP),
    // we skip this check. Production builds MUST have SMAP.
    #[cfg(not(feature = "kcov"))]
    arch::cpu_protection::require_smap_support();

    #[cfg(feature = "kcov")]
    klog_always!("      ! SMAP requirement SKIPPED (kcov fuzzing mode)");

    // The SMAP/SMEP tests read the live CR4. Run them only after KASLR
    // and CPU protection setup, before any syscall or AP can run.
    if let Some((mut report, rng_self_test_ok, stack_canary_from_csprng)) = pending_security {
        report.run_post_configuration_tests();
        if ps.profile == compliance::HardeningProfile::Secure
            && (!report.is_secure()
                || !rng_self_test_ok
                || !stack_canary_from_csprng
                || !security::kptr_strongly_seeded()
                || !security::rng_is_ready())
        {
            klog_force!(
                "[POLICY] Secure profile failed post-configuration security checks, halting"
            );
            panic!(
                "Secure profile requires all security protections active (is_secure={}, rng_self_test_ok={}, stack_canary_from_csprng={}, kptr_strongly_seeded={}, rng_ready={})",
                report.is_secure(),
                rng_self_test_ok,
                stack_canary_from_csprng,
                security::kptr_strongly_seeded(),
                security::rng_is_ready(),
            );
        }
    }

    // Phase 6: 初始化 SYSCALL/SYSRET 快速系统调用机制
    klog_always!("[2.8/3] Initializing SYSCALL/SYSRET...");
    {
        // GDT 必须在此之前初始化（由 arch::interrupts::init() 完成）
        // 获取系统调用入口点地址并配置 MSR
        let syscall_entry = arch::syscall::syscall_entry_stub as *const () as u64;
        unsafe {
            arch::init_syscall_msr(syscall_entry);
        }
        // 注册 syscall 帧回调，让 kernel_core 能访问当前 syscall 帧
        // 这对于 clone/fork 正确设置子进程上下文至关重要
        arch::register_frame_callback();
        // KPTI: Register arch-level per-CPU CR3 updater so kernel_core's
        // activate_memory_space() can keep the syscall assembly's GS-relative
        // CR3 pair in sync during context switches.
        kernel_core::register_kpti_cr3_callback(arch::arch_set_kpti_cr3s);

        // Enable KPTI now that the arch-level CR3 updater is registered.
        //
        // This makes fork/exec create dual page table roots and activates CR3
        // switching in syscall entry/exit and enter_usermode() IRETQ paths.
        // All pre-requisite bugs are fixed.
        //
        // Phase 2: Linux-aligned Meltdown mitigation gate.
        //
        // Enable KPTI on every CPU that does NOT explicitly advertise
        // IA32_ARCH_CAPABILITIES.RDCL_NO == 1 (fail-closed: always enabled on
        // qemu64, pre-Whiskey Lake Intel CPUs, and unknown CPUs; APs also
        // verify RDCL_NO in spectre::init_cpu() when KPTI is skipped).
        if !security::spectre::is_meltdown_immune() {
            security::kaslr::enable_kpti();
            klog_always!("      ✓ KPTI enabled (dual page-table roots active)");
        } else {
            klog_always!(
                "      ✓ KPTI skipped (CPU advertises IA32_ARCH_CAPABILITIES.RDCL_NO — Meltdown-immune)"
            );
        }

        klog_always!("      ✓ SYSCALL MSR configured");
        klog_always!("      ✓ Syscall frame callback registered");
        klog_always!("      ✓ KPTI CR3 callback registered");
        klog_always!("      ✓ Ring 3 transition support ready");
    }

    // 阶段3：测试基础功能
    klog_always!("[3/3] Running basic tests...");

    // 测试内存分配
    use alloc::vec::Vec;
    let mut test_vec = Vec::new();
    for i in 0..10 {
        test_vec.push(i);
    }
    klog_always!("      ✓ Heap allocation test passed");

    // 显示内存统计
    let mem_stats = mm::memory::FrameAllocator::new().stats();
    klog_always!("      ✓ Memory stats available");

    klog_always!();
    klog_always!("=== System Information ===");
    mem_stats.print();

    klog_always!();
    klog_always!("=== Verifying Core Subsystems ===");
    klog_always!();

    // 验证各个模块已编译
    klog_always!("[4/8] Verifying architecture support...");
    klog_always!("      ✓ arch crate loaded");
    klog_always!("      ✓ Context switch module available");

    klog_always!("[5/8] Initializing kernel core...");
    kernel_core::init(); // 初始化进程管理和 BOOT_CR3 缓存（必须在调度器前）

    // Issue #109 §1.2 (H2): publish the BSP's active BOOT_CR3 before bringing
    // APs online so targeted shootdowns never see CPU 0 as untracked (0).
    mm::tlb_shootdown::track_current_cr3();
    klog_always!("      ✓ Process management ready");
    klog_always!("      ✓ System calls framework ready");
    klog_always!("      ✓ Fork/COW implementation compiled");

    // Phase E: APIC and SMP Initialization
    klog_always!("[5.5/8] Initializing APIC and SMP...");
    {
        // Pass ACPI RSDP address from bootloader to SMP module (required for UEFI systems)
        if let Some(info) = boot_info {
            arch::set_rsdp_address(info.rsdp_address);
        }

        // Initialize BSP's Local APIC
        unsafe {
            arch::apic::init();
        }
        let bsp_lapic_id = arch::apic::bsp_lapic_id();
        let apic_mode = if arch::apic::x2apic_enabled() {
            "x2APIC"
        } else {
            "xAPIC"
        };
        klog_always!(
            "      ✓ BSP LAPIC initialized (ID: {}, mode: {})",
            bsp_lapic_id,
            apic_mode
        );

        // Initialize HPET (High Precision Event Timer) if available
        // HPET provides a high-resolution counter for precise timing and
        // can be used as an alternative reference for LAPIC calibration.
        match arch::hpet::init() {
            Ok(info) => {
                klog_always!(
                    "      ✓ HPET initialized (freq={} Hz, timers={}, 64-bit={})",
                    info.frequency_hz,
                    info.comparator_count,
                    info.counter_64bit
                );
                if let Some(res_ns) = arch::hpet::resolution_ns() {
                    kernel_core::time::register_monotonic_ns_provider(
                        arch::hpet::elapsed_ns,
                        res_ns,
                    );
                }
            }
            Err(e) => {
                klog_always!(
                    "      ! HPET unavailable: {:?} (using PIT for calibration)",
                    e
                );
            }
        }
        // Seed CLOCK_REALTIME wall-clock offset from MC146818 CMOS RTC.
        if let Some(epoch_secs) = arch::hpet::read_cmos_rtc_unix_secs() {
            kernel_core::time::set_wall_clock_epoch_secs(epoch_secs);
            klog_always!(
                "      ✓ CMOS RTC wall clock seeded (epoch={} s)",
                epoch_secs
            );
        }

        // Calibrate LAPIC timer using HPET (preferred) or PIT channel 2 as reference
        // This determines the correct initial count for ~1kHz ticks
        unsafe {
            match arch::apic::calibrate_lapic_timer() {
                Ok(init_count) => {
                    klog_always!(
                        "      ✓ LAPIC timer calibrated (init_count: {})",
                        init_count
                    );
                }
                Err(e) => {
                    klog_always!(
                        "      ! LAPIC timer calibration failed: {}, using default",
                        e
                    );
                }
            }
        }

        // Wire tickless NO_HZ_IDLE and hrtimer hooks before `start_aps()` so APs
        // can use them immediately. The BSP tick itself is armed right before `sti`
        // so BSP never runs boot and self-tests with a latched pending timer IRQ.
        kernel_core::wait_kick::register_tickless_idle_hooks(
            kernel_core::wait_kick::TicklessIdleHooks {
                can_enter_idle: arch::apic::cpu_supports_tickless_idle,
                enter_idle: arch::apic::enter_tickless_idle,
                exit_idle: arch::apic::exit_tickless_idle,
                is_tickless: arch::apic::is_cpu_in_tickless_idle,
            },
        );
        fn hrtimer_kick_remote_cpu(target_cpu: usize) {
            arch::ipi::send_ipi(target_cpu, arch::ipi::IpiType::Reschedule);
        }
        kernel_core::hrtimer::register_arch_hooks(kernel_core::hrtimer::HrTimerArchHooks {
            program_oneshot_ns: arch::apic::program_tsc_deadline_oneshot_ns,
            kick_remote_cpu: hrtimer_kick_remote_cpu,
            is_highres_cpu: arch::apic::cpu_uses_tsc_deadline,
        });

        // Initialize BSP's per-CPU data
        // Get kernel stack top from GDT (set during arch::interrupts::init)
        let kernel_stack_top = arch::default_kernel_stack_top() as usize;
        arch::init_bsp(
            bsp_lapic_id,
            kernel_stack_top,
            kernel_stack_top, // IRQ stack (same as kernel stack for now)
            kernel_stack_top, // Syscall stack (same for now)
        );
        // C3 repair 2 (#90): publish the BSP's id in IA32_TSC_AUX. Every lookup
        // still reads the LAPIC until start_aps selects the method.
        arch::publish_identity(0);
        // Allocate the scheduler and RCU CpuLocal slots before starting APs.
        // The first timer interrupt can already enter RCU on an AP.
        kernel_core::force_init_resched_locals();
        kernel_core::rcu::force_init_rcu_locals();
        #[cfg(feature = "kcov")]
        {
            // KCOV recursion state is a fixed allocation-free CPU array. Register
            // the task bridge here, after BSP per-CPU preemption metadata exists,
            // so the first tracepoint cannot trigger lazy allocation.
            coverage::init_coverage(kernel_core::process::record_kcov_edge_for_current);
            klog_always!("[KCOV] Coverage infrastructure initialized");
        }
        klog_always!("      ✓ BSP per-CPU data initialized");

        // Initialize per-CPU syscall metadata and GS base for BSP
        unsafe {
            arch::syscall::init_syscall_percpu(0);
        }
        // Confirm kernel GS is live after boot SWAPGS (Gate #5 self-test).
        arch::run_entry_state_gs_self_test();
        // Issue #109 §2.1: publish BSP's GS-base per-CPU identity (gs:[80] / gs:[88])
        // after both PER_CPU_DATA[0] and SYSCALL_PERCPU[0] are live.
        arch::publish_gs_percpu_identity(0);
        klog_always!("      ✓ BSP syscall per-CPU state initialized (P1-A GS self-test OK)");

        // Attempt to bring up Application Processors (APs)
        // This will enumerate CPUs via ACPI MADT and send INIT-SIPI-SIPI
        // Arch cannot depend on security. Register the AP-local
        // Spectre/MSR initializer before any AP is allowed to start, and
        // intersect SHA-NI capability across BSP and every admitted AP before
        // publishing hardware SHA-NI acceleration.
        fn ap_security_and_crypto_init() -> bool {
            if !security::spectre::init_cpu() {
                return false;
            }
            audit::record_cpu_sha_ni_support();
            let pcide = x86_64::registers::control::Cr4::read()
                .contains(x86_64::registers::control::Cr4Flags::PCID);
            if !mm::tlb_shootdown::record_cpu_kpti_pcid_support(pcide)
                && mm::tlb_shootdown::kpti_pcid_active()
            {
                // Late/timed-out AP arrived after BSP finalized fixed 2-PCID KPTI
                // without local PCID+INVPCID support: refuse admission and halt.
                return false;
            }
            true
        }
        audit::record_cpu_sha_ni_support();
        let bsp_pcide = x86_64::registers::control::Cr4::read()
            .contains(x86_64::registers::control::Cr4Flags::PCID);
        let _ = mm::tlb_shootdown::record_cpu_kpti_pcid_support(bsp_pcide);
        arch::register_ap_security_init(ap_security_and_crypto_init);
        let num_cpus = arch::start_aps();
        let _ = audit::finalize_boot_sha_ni();
        // Fixed 2-PCID KPTI is only needed when dual KPTI roots are active;
        // when RDCL_NO skips KPTI, leave KPTI-PCID inactive to avoid redundant
        // KPTI_USER_PCID invpcid flushes on TLB invalidations.
        if security::is_kpti_enabled() {
            let _ = mm::tlb_shootdown::finalize_boot_kpti_pcid();
        }
        if num_cpus > 1 {
            klog_always!("      ✓ SMP enabled: {} CPU(s) online", num_cpus);
        } else {
            klog_always!("      ✓ Single-core mode (no APs found or SMP disabled)");
        }
    }

    klog_always!("[6/8] Initializing scheduler...");
    kernel_core::process::register_spec_ctrl_hooks(
        security::spectre::sync_current_task_spec_ctrl,
        security::spectre::speculation_ctrl_caps,
    );
    sched::enhanced_scheduler::register_security_switch_hook(
        security::spectre::context_switch_barrier_ex,
    );
    sched::enhanced_scheduler::init(); // 注册定时器和重调度回调
    klog_always!("      ✓ Enhanced scheduler initialized");

    if let Err(err) = kernel_core::workqueue::init_system_workqueues() {
        klog!(
            Warn,
            "      ! System workqueue initialization failed: {:?}",
            err
        );
    } else {
        klog_always!("      ✓ Kernel workqueues initialized (system_wq, highpri, unbound)");
    }

    // Initialize cpuset subsystem after CPU enumeration
    sched::cpuset::init();
    klog_always!("      ✓ Cpuset CPU isolation initialized");

    klog_always!("[7/8] Initializing IPC...");
    ipc::init(); // 初始化IPC子系统并注册清理回调
    klog_always!("      ✓ Capability-based endpoints enabled");
    klog_always!("      ✓ Process cleanup callback registered");

    klog_always!("[7.5/8] Initializing VFS...");
    vfs::init(); // 初始化虚拟文件系统
    klog_always!("      ✓ devfs mounted at /dev");
    klog_always!("      ✓ Device files: null, zero, console");

    // Initialize page cache before block layer mounts filesystems
    klog_always!("[7.52/8] Initializing Page Cache...");
    mm::init_page_cache();
    klog_always!("      ✓ Global page cache initialized");

    // Publish actual UEFI/bootloader command line to `/proc/cmdline`.
    if let Some(info) = boot_info {
        if let Some(raw) = info.cmdline.get(..info.cmdline_len) {
            let raw = raw.split(|&b| b == 0).next().unwrap_or(&[]);
            if let Ok(text) = core::str::from_utf8(raw) {
                vfs::procfs::set_boot_cmdline(text);
            }
        }
    }

    // Unpack bootloader-loaded CPIO initramfs archive into writable rootfs (`/`).
    // Fail closed if a supplied archive cannot be mapped or extracted cleanly,
    // preventing PID 1 from starting against a partially populated rootfs.
    let initramfs_loaded = if let Some((phys_base, size)) = mm::boot_initramfs_region() {
        let dm_limit = mm::page_table::direct_map_limit();
        if !phys_base
            .checked_add(size as u64)
            .is_some_and(|end| end <= dm_limit)
        {
            panic!(
                "initramfs range 0x{:x}..+{} exceeds direct map limit 0x{:x}",
                phys_base, size, dm_limit
            );
        }
        let virt = mm::page_table::phys_to_virt(x86_64::PhysAddr::new(phys_base));
        let extract_result = {
            let archive = unsafe { core::slice::from_raw_parts(virt.as_ptr::<u8>(), size) };
            vfs::VFS.extract_initramfs_into_root(archive)
        };
        match extract_result {
            Ok(entries) => {
                let reclaimed_pages = mm::reclaim_boot_initramfs();
                klog_always!(
                    "      ✓ Extracted initramfs ({} bytes, {} entries) into rootfs (reclaimed {} KiB)",
                    size,
                    entries,
                    reclaimed_pages.saturating_mul(4)
                );
                true
            }
            Err(e) => {
                panic!(
                    "failed to extract bootloader-supplied initramfs ({} bytes): {:?}",
                    size, e
                );
            }
        }
    } else {
        false
    };

    // Finish VT-d discovery before any DMA-capable PCI probe. Devices
    // using attach_device follow the IOMMU domain policy. Drivers programming
    // guest physical addresses require a completed, hardware-absent probe
    // and a profile permitting legacy DMA.
    klog_always!("[7.53/8] Initializing IOMMU (DMA isolation)...");
    // Pass the bootloader-provided RSDP so iommu can actually
    // discover the ACPI DMAR table (same source the arch RSDP publish uses).
    let rsdp_phys = boot_info.map(|i| i.rsdp_address).unwrap_or(0);
    #[cfg(feature = "iommu_device_probe")]
    unsafe {
        // Terminal test profile: BSP, boot root, no published DMA drivers or
        // IOMMU callbacks; every scratch owner lives until the VM is discarded.
        iommu::vtd::device_probe::run(
            rsdp_phys,
            arch::interrupts::iommu_probe_irq_count,
            arch::apic::bsp_lapic_id(),
        );
    }
    #[cfg(feature = "iommu_init_probe")]
    iommu::run_init_failure_probe(rsdp_phys, pci_hw::raw_pci_dma_permitted);

    kernel_core::tty::register_console_tx_hooks();
    kernel_core::register_soft_progress_callback(kernel_core::tty::drain_pending_tty_signals)
        .expect("Console TTY deferred signal callback slots exhausted");
    kernel_core::register_soft_progress_callback(pci_hw::poll_pci_hw_deferred)
        .expect("PCI HW deferred progress callback slots exhausted");
    // Register the consumer drain before exposing the softirq producer hook.
    kernel_core::register_soft_progress_callback(net::drain_net_rx_softirq)
        .expect("NET_RX_SOFTIRQ deferred progress callback slots exhausted");
    kernel_core::register_soft_progress_callback(kernel_core::workqueue::poll_all_delayed_work)
        .expect("Workqueue deferred poll callback slots exhausted");
    kernel_core::register_timer_callback(kernel_core::workqueue::workqueue_timer_tick)
        .expect("Workqueue timer callback slots exhausted");
    kernel_core::scheduler_hook::register_orphan_dispatch(vfs::ext2::dispatch_released_orphans);
    kernel_core::scheduler_hook::register_loop_autoclear_dispatch(
        vfs::loopdev::dispatch_deferred_autoclears,
    );
    kernel_core::register_soft_progress_callback(vfs::devfs::drain_pending_drm_flip)
        .expect("DRM vblank deferred flip callback slots exhausted");
    kernel_core::register_timer_callback(vfs::devfs::drm_vblank_timer_tick_irq)
        .expect("DRM vblank timer callback slots exhausted");
    net::register_net_rx_softirq_hook(kernel_core::request_soft_progress_from_irq);
    net::register_net_rx_softirq_cpu_hook(|target_cpu| {
        kernel_core::softirq::raise_softirq_on_cpu(
            target_cpu,
            kernel_core::softirq::SoftirqVec::NetRx,
        );
    });
    net::register_net_tx_softirq_hook(|| {
        kernel_core::softirq::raise_softirq(kernel_core::softirq::SoftirqVec::NetTx);
    });

    match iommu::init(rsdp_phys) {
        Ok(units) => {
            // Register the process drain before exposing the IRQ producer.
            // Callback exhaustion is boot-fatal: an active IOMMU must always
            // have a reachable, durable fault-containment path.
            kernel_core::register_soft_progress_callback(iommu_fault_drain_deferred)
                .expect("IOMMU deferred fault callback slots exhausted");
            kernel_core::register_timer_callback(iommu_fault_capture_tick)
                .expect("IOMMU fault capture timer callback slots exhausted");
            klog_always!(
                "      ✓ IOMMU active: {} unit(s), DMA translation enabled",
                units
            );
        }
        Err(iommu::IommuError::NoDmarTable) => {
            klog_always!("      ! No ACPI DMAR table discovered — legacy (unisolated) DMA mode");
        }
        Err(err) => {
            // DMAR present but unit init failed; iommu::init() has set
            // IOMMU_INIT_FAILED, so the device probes below fail closed.
            // Use klog_force! (not klog!/klog_always!, which the Secure profile
            // suppresses) so this security-relevant failure is visible even under
            // the Secure-profile diagnostic blackout.
            klog_force!(
                "      ! IOMMU initialization FAILED ({:?}) — DMA-capable PCI devices fail closed this boot",
                err
            );
        }
    }
    klog_always!("      - IOMMU enabled: {}", iommu::is_enabled());

    // In the Secure profile, a DMA-capable device that cannot be
    // IOMMU-isolated must be REFUSED bus-mastering (fail closed) rather than run
    // legacy-unprotected. Compute the policy here (where `compliance` is a dep) and
    // thread it into the device probes (net/block stay compliance-agnostic).
    let iommu_required = matches!(
        compliance::policy().profile,
        compliance::HardeningProfile::Secure
    );

    // Register PCI MSI/MSI-X vector hooks before network & block probes so both
    // `virtio-net` and `block`/`xHCI` can arm low-latency MSI-X interrupts.
    block::pcie::register_msi_hooks(
        arch::msi::alloc_msi_vector,
        arch::msi::free_msi_vector,
        arch::msi::default_target_lapic_id,
        arch::msi::msi_irq_count,
    );

    // Phase D: Network Layer
    klog_always!("[7.54/8] Initializing Network Layer...");
    net::tcp::register_weak_isn_audit_hook(audit_weak_isn_observation);
    net::tuntap::register_tuntap_wake_hook(|dev_id| {
        kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::TunTap(dev_id));
    });
    net::packet_sock::register_packet_wake_hook(|sock_id| {
        kernel_core::wait_key::notify_wait_key(kernel_core::wait_key::WaitKey::PacketSocket(
            sock_id,
        ));
    });
    register_virtio_net_msi_hooks();
    let net_devices = net::init(iommu_required);
    if net_devices == 0 {
        klog_always!("      ! No network devices detected");
    }

    // Phase C: PCIe ECAM, MSI/MSI-X, and Block Layer
    klog_always!("[7.55/8] Initializing Block Layer...");
    let pci_quiesce_ready = match arch::smp::probe_acpi_table(b"MCFG") {
        arch::smp::AcpiTableProbe::Found(mcfg_bytes) => {
            match block::pcie::init_ecam_from_mcfg(mcfg_bytes) {
                Ok(seg_count) => {
                    klog_always!(
                        "      ✓ PCIe ECAM initialized from ACPI MCFG ({} segment(s))",
                        seg_count
                    );
                    block::pcie::ecam_windows_ready()
                }
                Err(err) => {
                    klog!(
                        Warn,
                        "      ! ACPI MCFG invalid ({:?}); using legacy PCI CF8/CFC",
                        err
                    );
                    false
                }
            }
        }
        arch::smp::AcpiTableProbe::Absent => true, // Verified absent MCFG: scan legacy segment zero.
        arch::smp::AcpiTableProbe::Invalid => {
            klog!(
                Warn,
                "      ! ACPI MCFG discovery or validation failed; disabling kexec"
            );
            false
        }
    };
    // Parse ACPI FADT + DSDT \_S5/_S3 AFTER HPET/MADT/DMAR/MCFG so critical boot
    // tables always get first claim on the firmware arena, then wire sys_reboot(2).
    let _ = arch::acpi::init();
    // Parse ACPI SRAT/SLIT NUMA topology if present and install into mm::numa.
    if let Some(srat_bytes) = arch::smp::find_acpi_table(b"SRAT") {
        if let Ok(mut numa_topo) = mm::numa::parse_acpi_srat(srat_bytes) {
            if let Some(slit_bytes) = arch::smp::find_acpi_table(b"SLIT") {
                let _ = mm::numa::parse_acpi_slit_into(slit_bytes, &mut numa_topo);
            }
            mm::numa::install_numa_topology(numa_topo);
            mm::buddy_allocator::refresh_zone_numa_nodes();
            let node_count = mm::numa::online_node_count();
            klog_always!(
                "      ✓ NUMA topology installed from ACPI SRAT/SLIT ({} node(s))",
                node_count
            );
        }
    }
    // Wire unified bus uevent forwarder -> NETLINK_KOBJECT_UEVENT and built-in platform devices.
    drivers::bus::register_uevent_forwarder(kernel_core::netlink::broadcast_raw_uevent);
    drivers::bus::register_platform_devices();
    // Wire arch::power / arch::hotplug / arch::cet hooks into kernel_core for sysfs.
    kernel_core::register_platform_sysfs_hooks(kernel_core::PlatformSysfsHooks {
        get_pstate_governor: arch::power::pstate_governor_name,
        set_pstate_governor: arch::power::set_pstate_governor_name,
        current_freq_khz: arch::power::current_freq_khz,
        s3_supported: || arch::power::s3_sleep_types().is_some(),
        cpu_is_online: |cpu| cpu == 0 || arch::is_cpu_online(cpu),
        // Runtime CPU hot-add/offline requires live scheduler runqueue and IRQ migration
        // callbacks; fail closed with EOPNOTSUPP instead of flipping disconnected state.
        cpu_up: |_cpu| Err(()),
        cpu_down: |_cpu| Err(()),
        cet_summary: || {
            let c = arch::cet::probe_cet_capabilities();
            (c.shadow_stack, c.ibt, c.cr4_cet_enabled)
        },
    });
    // Wire hardware watchdog timer tick (driven by real wall-clock elapsed ms,
    // triggering hardware reset on expiry) and xHCI event polling.
    static WATCHDOG_LAST_MS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    static WATCHDOG_REBOOTING: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);
    kernel_core::register_timer_callback(|| {
        let now_ms = kernel_core::time::current_timestamp_ms();
        let mut prev_ms = WATCHDOG_LAST_MS.load(core::sync::atomic::Ordering::Relaxed);
        let delta_ms = if now_ms <= prev_ms {
            0u32
        } else {
            loop {
                if prev_ms == 0 {
                    match WATCHDOG_LAST_MS.compare_exchange_weak(
                        0,
                        now_ms,
                        core::sync::atomic::Ordering::AcqRel,
                        core::sync::atomic::Ordering::Relaxed,
                    ) {
                        Ok(_) => break 0u32,
                        Err(actual) => {
                            prev_ms = actual;
                            continue;
                        }
                    }
                }
                if now_ms <= prev_ms {
                    break 0u32;
                }
                match WATCHDOG_LAST_MS.compare_exchange_weak(
                    prev_ms,
                    now_ms,
                    core::sync::atomic::Ordering::AcqRel,
                    core::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => break (now_ms - prev_ms).min(u32::MAX as u64) as u32,
                    Err(actual) => prev_ms = actual,
                }
            }
        };
        if delta_ms > 0
            && drivers::bus::watchdog_timer_tick_ms(delta_ms)
            && !WATCHDOG_REBOOTING.swap(true, core::sync::atomic::Ordering::AcqRel)
        {
            klog_force!("Watchdog timer expired; resetting system");
            arch::reboot();
        }
        pci_hw::poll_xhci_events_tick();
        pci_hw::signal_virtio_vsock_rx_irq_tick();
    })
    .expect("Failed to register watchdog and xHCI timer callback");
    kernel_core::syscall::register_power_control_hooks(kernel_core::syscall::PowerControlHooks {
        reboot: arch::reboot,
        power_off: arch::shutdown,
    });
    let kexec_dma_quiesce_ready = pci_quiesce_ready
        && iommu::kexec_prepare_ecam_segments(block::pcie::ecam_segment_fully_mapped);
    if kexec_dma_quiesce_ready {
        arch::kexec::register_pci_quiesce_hook(block::pcie::quiesce_pci_bus_masters);
        kernel_core::kexec::register_machine_kexec_hooks(arch::kexec::machine_kexec_hooks());
    } else {
        klog!(
            Warn,
            "      ! Incomplete PCI ECAM or IOMMU kexec quiescence coverage, disabling kexec"
        );
    }
    block::register_monotonic_ns_clock(kernel_core::time::monotonic_ns);
    block::register_cpu_topology_hooks(arch::num_online_cpus, arch::current_cpu_id);
    security::rng::register_monotonic_ns_clock(kernel_core::time::monotonic_ns);
    block::init();
    #[cfg(feature = "block_probe")]
    unsafe {
        block::run_mmio_access_self_test();
    }
    let boot_opts = parse_boot_cmdline_options(boot_info);
    let preferred_root = boot_opts.root_dev.as_deref();

    // Probe virtio-blk and NVMe sequentially so each device commits or rolls
    // back its MMIO VA reservation before the next probe acquires HIGH_MMIO_OFFSET.
    let mut mnt_mounted = false;
    let mut scratch_mounted = false;
    let mut publish_block_device = |probed: block::ProbedBlockDevice, mnt_mounted: &mut bool| {
        let name = probed.name();
        let device_for_registration = probed.device();

        // DRIVER_OK-to-publication is one rollbackable
        // transaction. Both registries allocate fallibly; the probe guard
        // resets (or quarantines) DMA ownership unless both commits succeed.
        let registry_result = block::register_device(device_for_registration.clone());
        let mut block_registered = false;
        let devfs_result = match registry_result {
            Ok(_) => {
                block_registered = true;
                vfs::register_block_device(name, device_for_registration)
            }
            Err(error) => {
                klog!(
                    Error,
                    "      ! Failed to publish block::{}: {:?}",
                    name,
                    error
                );
                Err(vfs::FsError::NoSpace)
            }
        };

        match devfs_result {
            Ok(()) => {
                // Disarm rollback immediately after the second registry
                // commit. This only transfers Arc ownership and cannot allocate.
                let (device, committed_name) = probed.commit();
                debug_assert_eq!(committed_name, name);
                klog_always!("      ✓ Registered /dev/{} in devfs", name);

                // Discover GPT/MBR partitions on the whole disk and expose them in `/dev`.
                // Optical drives (`/dev/sr*`, major 11) are whole-media devices in Linux
                // and do not create child partition nodes.
                // Discovery for normal mounting tolerates I/O errors and may
                // skip registrations. Only a successful strict scan can
                // authorize the write probe on a named disposable fixture.
                let scratch_selected = compliance::policy().debug_interfaces_enabled
                    && boot_opts.selftest
                    && boot_opts.selftest_disk == Some(name)
                    && preferred_root.is_none()
                    && boot_opts.init_path.is_none()
                    && !*mnt_mounted
                    && device.parent_name().is_none()
                    && device.dev_major() != block::SR_DEV_MAJOR
                    && !device.is_read_only()
                    && block::partition::is_unpartitioned_disk_strict(device.as_ref()) == Ok(true);
                let discovered_parts = if scratch_selected
                    || device.dev_major() == block::SR_DEV_MAJOR
                {
                    alloc::vec::Vec::new()
                } else {
                    match block::partition::discover_and_register_partitions(&device) {
                        Ok(parts) => {
                            let mut published = alloc::vec::Vec::new();
                            for (part_name, part_dev) in parts {
                                if let Err(e) =
                                    vfs::register_block_device(&part_name, part_dev.clone())
                                {
                                    let _ = block::unregister_device(&part_name);
                                    klog!(
                                        Warn,
                                        "      ! Partition {} devfs publish failed ({:?}); rolled back block registry",
                                        part_name,
                                        e
                                    );
                                } else {
                                    klog_always!("      ✓ Discovered partition /dev/{}", part_name);
                                    published.push((part_name, part_dev));
                                }
                            }
                            published
                        }
                        Err(e) => {
                            klog!(
                                Warn,
                                "      ! Partition scan on /dev/{} failed: {:?}",
                                name,
                                e
                            );
                            alloc::vec::Vec::new()
                        }
                    }
                };

                let skip_root_mount = matches!(
                    preferred_root,
                    Some(r) if r.eq_ignore_ascii_case("live") || r.eq_ignore_ascii_case("none")
                );

                // The last sectors can belong to a filesystem. Only exercise
                // a named disposable fixture, before any mount, after a
                // successful empty scan, never an explicitly requested root.
                let scratch_verified = if scratch_selected {
                    klog_always!("      [TEST] Block device write/read verification:");
                    if test_block_write(&device) {
                        klog_always!("      ✓ Block write path verified");
                        true
                    } else {
                        klog_always!("      [FAIL] Block write test failed");
                        false
                    }
                } else {
                    false
                };

                // Phase C: Mount the requested `root=<dev|PARTUUID=...|live>` (if specified
                // on cmdline) or otherwise the first ext2-formatted partition / whole block
                // device on /mnt.
                let requested_partuuid = preferred_root.and_then(|r| {
                    r.strip_prefix("PARTUUID=")
                        .or_else(|| r.strip_prefix("partuuid="))
                        .map(block::partition::parse_gpt_guid)
                });
                if !*mnt_mounted && !skip_root_mount {
                    let mut mounted_part = false;
                    for (part_name, part_dev) in &discovered_parts {
                        if let Some(target_guid_opt) = requested_partuuid {
                            let Some(target_guid) = target_guid_opt else {
                                continue;
                            };
                            if part_dev.partition_uuid() != Some(target_guid) {
                                continue;
                            }
                        } else if let Some(target_root) = preferred_root {
                            if part_name.as_str() != target_root {
                                continue;
                            }
                        }
                        let part_key = alloc::sync::Arc::as_ptr(part_dev) as *const () as usize;
                        let parent_key = alloc::sync::Arc::as_ptr(&device) as *const () as usize;
                        let ext_opts = vfs::ext2::Ext2MountOptions {
                            async_commit: true,
                            ..vfs::ext2::Ext2MountOptions::default()
                        };
                        let mount_res = match vfs::Ext2Fs::mount_with_options(
                            part_dev.clone(),
                            part_key,
                            parent_key,
                            ext_opts,
                        ) {
                            Err(vfs::FsError::Io | vfs::FsError::Again) => {
                                klog!(
                                    Warn,
                                    "      ! Transient ext2 mount failure on /dev/{}; retrying once",
                                    part_name
                                );
                                vfs::Ext2Fs::mount_with_options(
                                    part_dev.clone(),
                                    part_key,
                                    parent_key,
                                    ext_opts,
                                )
                            }
                            other => other,
                        };
                        match mount_res {
                            Ok(fs) => match vfs::VFS.mount_in_namespace(
                                &kernel_core::ROOT_MNT_NAMESPACE,
                                "/mnt",
                                fs,
                            ) {
                                Ok(()) => {
                                    *mnt_mounted = true;
                                    mounted_part = true;
                                    klog_always!(
                                        "      ✓ Mounted /dev/{} on /mnt as ext2",
                                        part_name
                                    );
                                    break;
                                }
                                Err(e) => klog!(
                                    Warn,
                                    "      ! Registered /dev/{} but failed to mount on /mnt: {:?}",
                                    part_name,
                                    e
                                ),
                            },
                            Err(e)
                                if requested_partuuid.is_some()
                                    || preferred_root.is_some()
                                    || matches!(e, vfs::FsError::Io | vfs::FsError::Again) =>
                            {
                                klog!(
                                    Warn,
                                    "      ! Failed to mount /dev/{} on /mnt as ext2: {:?}",
                                    part_name,
                                    e
                                );
                            }
                            Err(_) => {}
                        }
                    }
                    let whole_allowed = if requested_partuuid.is_some()
                        || device.dev_major() == block::SR_DEV_MAJOR
                    {
                        false
                    } else {
                        match preferred_root {
                            Some(target_root) => name == target_root,
                            None => discovered_parts.is_empty(),
                        }
                    };
                    if !mounted_part && whole_allowed {
                        let dev_key = alloc::sync::Arc::as_ptr(&device) as *const () as usize;
                        let ext_opts = vfs::ext2::Ext2MountOptions {
                            async_commit: true,
                            ..vfs::ext2::Ext2MountOptions::default()
                        };
                        let mount_res = match vfs::Ext2Fs::mount_with_options(
                            device.clone(),
                            dev_key,
                            0,
                            ext_opts,
                        ) {
                            Err(vfs::FsError::Io | vfs::FsError::Again) => {
                                klog!(
                                    Warn,
                                    "      ! Transient ext2 mount failure on /dev/{}; retrying once",
                                    name
                                );
                                vfs::Ext2Fs::mount_with_options(device, dev_key, 0, ext_opts)
                            }
                            other => other,
                        };
                        match mount_res {
                            Ok(fs) => match vfs::VFS.mount_in_namespace(
                                &kernel_core::ROOT_MNT_NAMESPACE,
                                "/mnt",
                                fs,
                            ) {
                                Ok(()) => {
                                    *mnt_mounted = true;
                                    scratch_mounted = scratch_verified;
                                    klog_always!("      ✓ Mounted /dev/{} on /mnt as ext2", name);
                                }
                                Err(e) => klog!(
                                    Warn,
                                    "      ! Registered /dev/{} but failed to mount on /mnt: {:?}",
                                    name,
                                    e
                                ),
                            },
                            Err(e) => {
                                klog!(
                                    Warn,
                                    "      ! Registered /dev/{} but failed to initialize ext2: {:?}",
                                    name,
                                    e
                                );
                            }
                        }
                    }
                }
            }
            Err(e) => {
                // If the block registry committed but devfs failed, undo that
                // first publication before `probed` resets the hardware.
                if block_registered {
                    if let Err(unregister_error) = block::unregister_device(name) {
                        klog_force!(
                            "R180-27: failed to roll back block registry entry {}: {:?}",
                            name,
                            unregister_error
                        );
                    }
                }
                klog!(Error, "      ! Failed to register /dev/{}: {:?}", name, e);
                // `probed` drops here. Reset acknowledgement is required before
                // DMA buffers are freed; otherwise its final Arc is quarantined.
            }
        }
    };
    // SAFETY: only an explicit virtio_blk_mmio=0x... boot option designates
    // a device page. The block layer checks RAM exclusion and isolation policy.
    let mmio_disk = unsafe { block::probe_virtio_mmio(iommu_required, boot_opts.virtio_blk_mmio) };
    if let Some(probed) = mmio_disk.or_else(|| block::probe_devices(iommu_required)) {
        publish_block_device(probed, &mut mnt_mounted);
    }
    if let Some(probed) = block::probe_nvme_devices(iommu_required) {
        publish_block_device(probed, &mut mnt_mounted);
    }
    for probed in block::probe_ahci_devices(iommu_required) {
        publish_block_device(probed, &mut mnt_mounted);
    }

    // Register order-0 physical frame allocator for DRM dumb/PRIME buffers before
    // initializing `/dev/dri/card0` & `/dev/dri/renderD128` so Mesa/compositor
    // multi-megabyte surfaces bypass the bounded kernel heap.
    // S7 (#685): enforce the per-host-UID 1/4 ceiling through a bounded
    // kernel-owned shared resource ledger (zero per-caller heap charge even if
    // subsequent DRM physical page allocation returns `ENOMEM`), while leaving
    // the global ceiling and 1/4 DRM master reserve to `DrmBackingQuota` (so a
    // non-root compositor holding DRM master retains its reserved last quarter
    // even when other UIDs occupy 3/4).
    static DRM_BACKING_LEDGER: mm::BoundedResourceLedger<
        { drivers::drm_virtio_gpu::DRM_MAX_LIVE_BACKINGS },
    > = mm::BoundedResourceLedger::new(mm::ResourceClass::DrmBackingBytes);
    drivers::drm_virtio_gpu::register_page_allocator(
        drivers::drm_virtio_gpu::DrmPageAllocatorHooks {
            try_charge: |bytes| {
                // Keep both the cgroup hard charge and S7 per-UID ledger guard
                // armed for the entire backing lifetime (including PRIME).
                // Preflight S7 quota and stage both the cgroup charge and box
                // storage BEFORE committing `DRM_BACKING_LEDGER.try_reserve` so
                // a failed cgroup check or OOM never grows the shared owner table.
                let id = kernel_core::process::current_cgroup_id()
                    .ok_or(drivers::drm_virtio_gpu::DrmChargeError::QuotaExceeded)?;
                let limit = drivers::drm_virtio_gpu::runtime_max_live_dumb_bytes();
                let policy = mm::QuotaPolicy::per_owner_only(limit / 4, true);
                let principal = kernel_core::resource_owner::current_effective_host_principal();
                DRM_BACKING_LEDGER
                    .check_reserve(principal, bytes, policy)
                    .map_err(|_| drivers::drm_virtio_gpu::DrmChargeError::QuotaExceeded)?;
                let charge_slot = drivers::drm_virtio_gpu::DrmMemoryCharge::try_reserve_slot()
                    .ok_or(drivers::drm_virtio_gpu::DrmChargeError::OutOfMemory)?;
                let receipt =
                    kernel_core::cgroup::FaultMemoryCharge::try_new(id, bytes).map_err(|err| {
                        match err {
                            kernel_core::cgroup::FaultChargeError::Contended => {
                                drivers::drm_virtio_gpu::DrmChargeError::Contended
                            }
                            _ => drivers::drm_virtio_gpu::DrmChargeError::QuotaExceeded,
                        }
                    })?;
                let ledger_guard = DRM_BACKING_LEDGER
                    .try_reserve(principal, bytes, policy)
                    .map_err(|err| match err {
                        mm::LedgerError::OutOfMemory => {
                            drivers::drm_virtio_gpu::DrmChargeError::OutOfMemory
                        }
                        _ => drivers::drm_virtio_gpu::DrmChargeError::QuotaExceeded,
                    })?;
                Ok(charge_slot.write((receipt, ledger_guard)))
            },
            alloc_zeroed_page: || {
                let frame = mm::buddy_allocator::alloc_physical_pages_no_oom(1)?;
                let phys = frame.start_address().as_u64();
                let va = mm::page_table::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
                // SAFETY: freshly allocated exclusive 4 KiB physical page in direct phys map.
                unsafe { core::ptr::write_bytes(va, 0, 4096) };
                Some(phys)
            },
            free_page: |phys| {
                let frame = x86_64::structures::paging::PhysFrame::containing_address(
                    x86_64::PhysAddr::new(phys),
                );
                mm::buddy_allocator::free_physical_pages(frame, 1);
            },
            phys_to_virt: |phys| {
                mm::page_table::phys_to_virt(x86_64::PhysAddr::new(phys)).as_mut_ptr::<u8>()
            },
        },
    );

    // Do not let the hosted default override a small guest's physical limit.
    let managed_bytes = mm::buddy_allocator::get_allocator_stats().map_or(0, |stats| {
        (stats.total_pages.saturating_sub(stats.reserved_pages) as u64).saturating_mul(4096)
    });
    drivers::drm_virtio_gpu::set_runtime_max_live_dumb_bytes(managed_bytes / 2);

    // Initialize graphics DRM/KMS & VirtIO-GPU subsystem (`/dev/fb0`, `/dev/dri/card0`).
    let drm_report = drivers::drm_virtio_gpu::init_drm_subsystem();
    if let Some((b, d, f)) = drm_report.pci_bdf {
        if let Some((hw_w, hw_h)) = pci_hw::init_virtio_gpu_hw((b, d, f), iommu_required) {
            klog_always!(
                "      ✓ DRM/VirtIO-GPU 2D controlq DMA active @ {:02x}:{:02x}.{} ({}x{}, /dev/dri/card0)",
                b,
                d,
                f,
                hw_w,
                hw_h
            );
        } else {
            klog_always!(
                "      ✓ DRM/VirtIO-GPU probed @ {:02x}:{:02x}.{} ({}x{}, /dev/dri/card0)",
                b,
                d,
                f,
                drm_report.width,
                drm_report.height
            );
        }
    } else {
        klog_always!(
            "      ✓ DRM/KMS ready via GOP scanout ({}x{}, /dev/fb0 & /dev/dri/card0)",
            drm_report.width,
            drm_report.height
        );
    }

    // Initialize PS/2 mouse (IRQ12 -> /dev/input/event1 & /dev/input/mice) and USB xHCI.
    drivers::keyboard::init_ps2_mouse();
    let xhci_count = drivers::usb_xhci::init_xhci_subsystem();
    if let Some(xs) = pci_hw::init_xhci_hw(iommu_required) {
        klog_always!(
            "      ✓ Input/USB ready: PS/2 mouse + xHCI v{:#x} ({} ports, {} connected, {} slot(s), {} HID ep(s))",
            xs.hci_version,
            xs.max_ports,
            xs.connected_ports,
            xs.slots_enabled,
            xs.hid_endpoints_configured
        );
    } else {
        klog_always!(
            "      ✓ Input/USB ready: PS/2 mouse (/dev/input/event1, /dev/input/mice), {} xHCI controller(s)",
            xhci_count
        );
    }

    // Initialize kernel audio subsystem (VirtIO-sound / Intel AC97 / HDA -> /dev/dsp & /dev/snd/*).
    let audio_backend = drivers::audio::init_audio_subsystem();
    let ac97_dma_active = pci_hw::init_ac97_dma_hw(iommu_required);
    klog_always!(
        "      ✓ Audio ready: {} (dma={}, /dev/dsp, /dev/snd/controlC0, /dev/snd/pcmC0D0p)",
        audio_backend.driver_name(),
        ac97_dma_active
    );
    if let Some(root_name) = preferred_root {
        if !mnt_mounted {
            if let Some(dev) = block::get_device(root_name) {
                let dev_key = alloc::sync::Arc::as_ptr(&dev) as *const () as usize;
                let ext_opts = vfs::ext2::Ext2MountOptions {
                    async_commit: true,
                    ..vfs::ext2::Ext2MountOptions::default()
                };
                if let Ok(fs) = vfs::Ext2Fs::mount_with_options(dev, dev_key, 0, ext_opts) {
                    if vfs::VFS
                        .mount_in_namespace(&kernel_core::ROOT_MNT_NAMESPACE, "/mnt", fs)
                        .is_ok()
                    {
                        mnt_mounted = true;
                        klog_always!("      ✓ Mounted cmdline root=/dev/{} on /mnt", root_name);
                    }
                }
            }
        }
    }

    // Initialize VirtIO-vsock (`AF_VSOCK` / `/dev/vsock`) and VirtIO-FS (`mount -t virtiofs`).
    let (vsock_pci, mut vsock_cid) = drivers::virtio_vsock::init_vsock_subsystem();
    if let Some(hw_cid) = pci_hw::init_virtio_vsock_hw(iommu_required) {
        vsock_cid = hw_cid;
    }
    let vfs_pci_cnt = drivers::virtio_fs::init_virtio_fs_subsystem();
    let vfs_live_cnt = pci_hw::init_virtio_fs_hw(iommu_required);
    klog_always!(
        "      ✓ VirtIO-vsock (cid={}, pci={}) & VirtIO-FS ({} PCI, {} live transport(s)) ready",
        vsock_cid,
        vsock_pci,
        vfs_pci_cnt,
        vfs_live_cnt
    );

    klog_always!("[7.6/8] Initializing audit subsystem...");
    // G.fin.1: Audit ring capacity is derived from the boot-time PolicySurface.
    // D-1 / D2-OPS-AUDIT-MANDATORY: Secure profile requires a working audit ring
    // AND a boot-time HMAC-SHA256 key (fail-closed). Balanced/Performance may
    // continue in an explicit degraded mode (logged warnings only).
    let audit_capacity = compliance::policy().audit_ring_capacity;
    let audit_fail_closed = compliance::policy().audit_fail_closed;
    match audit::init(audit_capacity) {
        Ok(()) => {
            klog_always!(
                "      ✓ Audit subsystem ready (capacity: {} events)",
                audit_capacity
            );
            klog_always!("      ✓ Hash-chained tamper evidence enabled");

            // Register kernel timestamp provider so audit events
            // get real timestamps instead of 0.
            audit::register_timestamp_callback(kernel_core::time::current_timestamp_ms);
            arch::smp::register_idle_background_work(
                audit::has_background_drain_requested,
                audit::try_background_drain,
            );
            audit::register_background_drain_kick(arch::smp::kick_idle_peer_for_background_work);

            audit::register_snapshot_authorizer(|| boot_or_audit_grant(HostOperation::ReadAudit));
            klog_always!("      ✓ Audit capability gate registered (CAP_AUDIT_READ)");

            audit::register_hmac_key_authorizer(|| {
                boot_or_audit_grant(HostOperation::ConfigureAudit)
            });
            klog_always!("      ✓ Audit configuration gate registered (CAP_AUDIT_CONTROL)");

            // Install HMAC key BEFORE any audit events are emitted.
            // This ensures a uniform HMAC-SHA256 chain from the very first event,
            // preventing mixed SHA-256/HMAC-SHA256 chains that are unverifiable.
            //
            // Previously, boot events were emitted with plain SHA-256, then the key
            // was installed, creating a mixed chain that neither verify_chain() nor
            // verify_chain_hmac() could validate.
            //
            // Generate and install audit HMAC key for integrity protection.
            // Uses CSPRNG to generate a 32-byte cryptographically secure key.
            // The key is zeroed from stack memory after use to minimize exposure.
            //
            // D-1: Track whether the key actually landed so Secure can fail-closed
            // if CSPRNG or set_hmac_key fails (otherwise "mandatory" was a lie).
            let mut hmac_installed = false;
            {
                let mut audit_hmac_key = [0u8; audit::MAX_HMAC_KEY_SIZE];
                match security::rng::fill_random(&mut audit_hmac_key) {
                    Ok(()) => match audit::set_hmac_key(&audit_hmac_key) {
                        Ok(()) => {
                            hmac_installed = true;
                            klog_always!("      ✓ Audit HMAC key installed (32 bytes, CSPRNG)");
                            klog_always!("        - All audit events now HMAC-SHA256 protected");
                        }
                        Err(e) => {
                            klog_force!("      ! Failed to set audit HMAC key: {:?}", e);
                        }
                    },
                    Err(e) => {
                        klog_force!("      ! Failed to generate audit HMAC key: {:?}", e);
                        klog_force!(
                            "        - Audit events using plain SHA-256 chain only (degraded)"
                        );
                    }
                }
                // Zero key material from stack to limit exposure window
                // Use volatile writes to prevent the compiler from eliding the wipe
                for byte in audit_hmac_key.iter_mut() {
                    unsafe { core::ptr::write_volatile(byte, 0) };
                }
                core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            }

            // D-1: Secure profile requires HMAC-protected audit chain.
            if audit_fail_closed && !hmac_installed {
                klog_force!(
                    "[POLICY] Secure profile: audit HMAC key required but not installed — halting"
                );
                panic!(
                    "Audit HMAC key installation failed in Secure profile \
                     (use Balanced profile to allow degraded boot with plain SHA-256)"
                );
            }
            debug_assert!(
                !hmac_installed || audit::has_hmac_key(),
                "HMAC install flag out of sync with audit::has_hmac_key()"
            );

            // Now that HMAC key is installed (or Secure halted), emit boot event.
            // This event will be HMAC-protected when the key is present.
            let _ = audit::emit(
                audit::AuditKind::Internal,
                audit::AuditOutcome::Info,
                audit::AuditSubject::kernel(),
                audit::AuditObject::None,
                &[0], // boot event
                0,
                0, // timestamp 0 = boot
            );

            // Re-emit the profile validation audit event now that audit is
            // initialised. The initial emission during init_policy_surface() was
            // silently dropped because audit::init() hadn't run yet.
            // This event is also HMAC-protected when key is installed.
            compliance::emit_deferred_policy_audit();
            klog_always!("      ✓ Deferred profile audit event recorded");

            // Register OOM killer audit callback for tamper-evident event recording.
            // OOM kill events are now fed into the hash-chained audit ring buffer.
            mm::register_oom_audit_callback(
                |pid, uid, gid, user_ns_id, needed, rss, adj, timestamp| {
                    let pid32 = pid.min(u32::MAX as u64) as u32;
                    let _ = audit::emit(
                        audit::AuditKind::Internal,
                        audit::AuditOutcome::Info,
                        audit::AuditSubject::new_in_user_ns(pid32, uid, gid, None, user_ns_id),
                        audit::AuditObject::Process {
                            pid: pid32,
                            signal: Some(9),
                        }, // SIGKILL
                        // Preserve the complete process identity in the payload;
                        // the fixed AuditSubject/Process ABI carries only u32.
                        &[needed, rss, adj as u64, pid],
                        0,
                        timestamp,
                    );
                },
            );
            klog_always!("      ✓ OOM killer audit callback registered (R106-8)");

            // Register livepatch audit callback for tamper-evident lifecycle recording.
            // Livepatch state transitions (load/enable/disable/unload) are now fed into
            // the hash-chained audit ring buffer alongside OOM events.
            livepatch::register_audit_callback(
                |action, patch_id, target_addr, extra, timestamp| {
                    let _ = audit::emit(
                        audit::AuditKind::Internal,
                        audit::AuditOutcome::Info,
                        audit::AuditSubject::new(0, 0, 0, None),
                        audit::AuditObject::None,
                        &[action, patch_id, target_addr, extra[0], extra[1], extra[2]],
                        0,
                        timestamp,
                    );
                },
            );
            klog_always!("      ✓ Livepatch audit callback registered (P1-4)");
            if boot_opts.audit_all {
                match audit::set_syscall_audit_mode(audit::SyscallAuditMode::All) {
                    Ok(()) => {
                        klog_always!("      ✓ Full syscall audit mode enabled (audit=all)");
                    }
                    Err(e) => {
                        klog_force!("      ! Failed to enable audit=all: {:?}", e);
                    }
                }
            }
            audit::durable_sink::enable_default_durable_sink();
            klog_always!(
                "      ✓ Staged audit sink pipeline enabled (256 KiB rotating memory ring, /sys/kernel/audit_sink_log)"
            );
        }
        Err(e) => {
            // D-1: Secure requires audit; Balanced/Performance degrade explicitly.
            klog_force!("      ! Audit initialization failed: {:?}", e);
            if audit_fail_closed {
                klog_force!(
                    "[POLICY] Secure profile: audit subsystem required but init failed — halting"
                );
                panic!(
                    "Audit initialization failed in Secure profile: {:?} \
                     (use Balanced profile to allow degraded boot without audit)",
                    e
                );
            }
            klog_force!("      ! Continuing without audit (degraded mode)");
        }
    }

    // Phase G.1: Observability subsystem (tracepoints, counters, watchdog)
    klog_always!("[7.7/8] Initializing observability subsystem...");
    trace::init();
    // Pre-derive ephemeral X25519 + HKDF-SHA256 kdump AEAD key at boot (not
    // during panic) whenever a recipient public key is provisioned via
    // `kdump_pubkey=<64-hex>` or build-time `NILIX_KDUMP_RECIPIENT_PUBKEY`.
    let kdump_cmdline = boot_info.and_then(|bi| {
        let len = bi.cmdline_len.min(bi.cmdline.len());
        core::str::from_utf8(&bi.cmdline[..len]).ok()
    });
    if trace::kdump::init_from_cmdline_or_build(kdump_cmdline) {
        klog_always!("      ✓ Encrypted kdump armed (ephemeral X25519 + ChaCha20-Poly1305)");
    } else {
        klog_always!("      - Encrypted kdump disabled (no recipient key provisioned)");
    }
    COUNTERS_READY.store(true, core::sync::atomic::Ordering::Release);
    // Metrics require a root-namespace trace or administration grant.
    // Export is fail-closed until this guard exists, and a guard
    // installed by anyone else first would be an unreviewed policy, so a
    // failed install halts boot instead of being ignored.
    let guard_install = trace::install_read_guard(|| boot_or_host_grant(HostOperation::ReadTrace));
    if guard_install.is_err() {
        panic!("R190-9: trace metrics read guard was already installed");
    }
    klog_always!("      ✓ Trace capability gate registered (CAP_TRACE_READ)");
    kernel_core::probes::init_probe_subsystem();
    arch::interrupts::register_arch_kprobe_blacklist();
    klog_always!("      ✓ Dynamic int3 kprobe/uprobe & eBPF trace hooks initialized");

    match kernel_core::livepatch_ops::init_livepatch_subsystem() {
        Ok(key_count) => {
            klog_always!(
                "      ✓ Production livepatch initialized ({} ECDSA P-256 trust key(s), W^X + LSM armed)",
                key_count
            );
        }
        Err(livepatch::Errno::ENOSYS) => {
            klog_always!("      - Livepatch remains fail-closed (no build-time P-256 trust keys)");
        }
        Err(err) => {
            klog_force!("      ! Livepatch initialization failed closed: {:?}", err);
        }
    }

    klog_always!("[8/8] Verifying memory management...");
    klog_always!("      ✓ Page table manager compiled");
    klog_always!("      ✓ mmap/munmap available");

    // A configured init is a normal boot program. Gate the diagnostics
    // and embedded test image separately from VFS-backed PID 1.
    let debug_enabled = compliance::policy().debug_interfaces_enabled;
    if debug_enabled {
        if boot_opts.selftest {
            // 运行集成测试
            integration_test::run_all_tests(scratch_mounted);

            // 运行运行时功能测试
            let test_report = runtime_tests::run_all_runtime_tests();
            if test_report.failed > 0 {
                klog!(
                    Warn,
                    "WARNING: {} runtime tests failed!",
                    test_report.failed
                );
            }
        } else {
            klog_always!("[8.5/9] Boot selftests disabled");
        }
    } else {
        klog_force!(
            "[POLICY] {} profile: debug/test interfaces disabled",
            compliance::policy().profile.name()
        );
    }

    use boot_program::{init_failure_action, BootProgram, InitFailureAction};
    let explicit_init_configured = boot_opts.init_path.is_some();
    let program = BootProgram::select(
        boot_opts.init_path.as_deref(),
        initramfs_loaded,
        debug_enabled,
        |path| match vfs::VFS.stat_trusted(path) {
            Ok(_) => Ok(true),
            Err(vfs::FsError::NotFound) => Ok(false),
            Err(err) => Err(err),
        },
    );
    klog_always!("[9/9] Preparing Ring 3 user process...");
    let pending_usermode_process = match program {
        Ok(BootProgram::Init(path)) => {
            let args: alloc::vec::Vec<&str> =
                boot_opts.init_args.iter().map(|s| s.as_str()).collect();
            let process = usermode_test::prepare_usermode_from_vfs(path, &args);
            if process.is_some() {
                kernel_core::process::set_ring3_init_active(true);
            } else {
                match init_failure_action(debug_enabled, explicit_init_configured) {
                    InitFailureAction::PanicRedacted => {
                        // Preserve Secure log redaction. Do not print paths or arguments.
                        klog_force!("[POLICY] Secure profile: cannot load init, halting");
                        panic!("Secure init load failed");
                    }
                    InitFailureAction::PanicVerbose => {
                        klog_force!(
                            "[BOOT] Configured init={} could not be loaded; refusing Ring-0 shell fallback",
                            path
                        );
                        panic!("Configured init load failed");
                    }
                    InitFailureAction::Continue => {}
                }
            }
            process
        }
        Ok(BootProgram::EmbeddedTest) => usermode_test::prepare_usermode_test(),
        Ok(BootProgram::Idle) => {
            klog_force!("[POLICY] Secure profile: no init configured or found, staying idle");
            None
        }
        Err(error) => match init_failure_action(debug_enabled, explicit_init_configured) {
            InitFailureAction::PanicRedacted => {
                // Preserve Secure log redaction. Do not print paths or error details.
                klog_force!("[POLICY] Secure profile: init discovery failed, halting");
                panic!("Secure init discovery failed");
            }
            InitFailureAction::PanicVerbose => {
                klog_force!(
                    "[BOOT] Configured init discovery failed ({:?}); refusing Ring-0 shell fallback",
                    error
                );
                panic!("Configured init discovery failed");
            }
            InitFailureAction::Continue => {
                klog!(Error, "      ! Ring 3 init discovery failed: {:?}", error);
                None
            }
        },
    };
    if pending_usermode_process.is_some() {
        klog_always!("      ✓ Ring 3 user process prepared successfully");
    } else if debug_enabled {
        klog!(Error, "      ! Ring 3 user process setup failed");
    }

    klog_always!("=== System Ready ===");
    klog_always!();
    klog_always!("🎉 Zero-OS Phase 1 Complete!");
    klog_always!("All subsystems verified and integrated successfully!");
    klog_always!();
    klog_always!("📊 Component Summary:");
    klog_always!("   • VGA Driver & Output");
    klog_always!("   • Interrupt Handling (20+ handlers)");
    klog_always!("   • Memory Management (Heap + Buddy allocator)");
    klog_always!("   • Page Table Manager");
    klog_always!("   • Kernel Stack Guard Pages");
    klog_always!("   • Security Hardening (W^X, NX, CSPRNG)");
    klog_always!("   • CPU Protection (SMEP/SMAP/UMIP)");
    klog_always!("   • SYSCALL/SYSRET (Ring 3 transition)");
    klog_always!("   • Process Control Block");
    klog_always!("   • Enhanced Scheduler (Multi-level feedback queue)");
    klog_always!("   • Context Switch (176-byte context + IRETQ)");
    klog_always!("   • System Calls (50+ defined)");
    klog_always!("   • Fork with COW");
    klog_always!("   • Memory Mapping (mmap/munmap)");
    klog_always!("   • Capability-based IPC");
    klog_always!("   • Virtual File System (VFS)");
    klog_always!("   • Device Files (/dev/null, /dev/zero, /dev/console)");
    // Component summary: audit line reflects actual init state (D-1 residual —
    // do not advertise hash-chained audit after a degraded no-audit boot).
    if audit::is_initialized() {
        if audit::has_hmac_key() {
            klog_always!("   • Security Audit (HMAC-SHA256 hash-chained events)");
        } else {
            klog_always!("   • Security Audit (hash-chained events, plain SHA-256 — degraded)");
        }
    } else {
        klog_always!("   • Security Audit (NOT INITIALIZED — degraded mode)");
    }
    klog_always!("   • Ring 3 User Mode (Phase 6 complete)");
    klog_always!();
    klog_always!("进入空闲循环...");
    klog_always!();

    // 启用中断（IDT 已初始化完成）
    // 注意：在启用中断前，确保所有中断处理程序已正确设置
    // 解除运行期 PIC IRQ 屏蔽，启动 BSP 定时器（TSC-deadline 或 PIT ch0 + IRQ0），
    // 并启用串口接收中断（紧邻 sti 前，避免在 IF=0 启动/自测阶段锁存挂起外部中断）
    unsafe {
        arch::interrupts::unmask_boot_pic_irqs();
        arch::apic::init_bsp_tick();
    }
    arch::interrupts::enable_serial_interrupts();

    // Mark boot phase as complete before enabling interrupts.
    // After this point, credential-less contexts (kernel threads, interrupt
    // handlers) must not bypass audit/trace capability gates.
    BOOT_PHASE_COMPLETE.store(true, core::sync::atomic::Ordering::Release);

    unsafe {
        // This is also the compiler barrier before the readiness
        // Release store below. Do not add `nomem`: LLVM must not move the
        // publication above the point where the BSP becomes IRQ-responsive.
        core::arch::asm!("sti", options(nostack));
    }

    // All scheduler, IPC, IOMMU soft-progress, network/socket,
    // cgroup, RCU, and boot-quiescent self-test dependencies used by the full
    // process-context deferred drain are now initialized, and the boot-only
    // credential bypass is closed. Publish only after the BSP can service
    // cross-CPU interrupts: a newly enabled drain may itself require an IPI.
    kernel_core::mark_process_deferred_work_ready();
    // Release-before-edge: the Acquire gate read observes all initialization,
    // while the reschedule IPI promptly wakes every online AP from HLT. The
    // periodic LAPIC timer remains a backstop, not the publication mechanism.
    arch::ipi::broadcast_ipi(arch::ipi::IpiType::Reschedule);
    // Do not expose runnable Ring-3 work until every online AP has
    // completed one full post-publication deferred drain. The bounded BSP wait
    // runs with interrupts enabled and fails closed on a missing/invalid ACK.
    #[cfg(feature = "trace_phase_probe")]
    trace_phase_probe::before_marker();
    arch::smp::wait_for_process_deferred_acknowledgements();
    // THREAD-HB C1: the probe image faults after the trace-switch marker above.
    #[cfg(feature = "trace_phase_probe")]
    trace_phase_probe::after_marker();

    // Measure with IRQs enabled and before any user task becomes runnable.
    // The mitigation image requires an independent clock-rate witness as well
    // as its four-CPU entry/return proof; debugger stop counts are not a clock.
    #[cfg(feature = "mitigation_probe")]
    integration_test::test_bsp_tick_rate();

    #[cfg(feature = "namespace_probe")]
    if debug_enabled {
        let mask = (0..64)
            .filter(|&cpu| mm::tlb_shootdown::is_cpu_online(cpu))
            .fold(0u64, |mask, cpu| mask | (1u64 << cpu));
        kernel_core::namespace_probe::run(mask, || {
            arch::ipi::broadcast_ipi(arch::ipi::IpiType::Reschedule);
        });
        let process = pending_usermode_process
            .as_ref()
            .expect("VFS resource probe requires a prepared Ring 3 task");
        // SAFETY: prepare_usermode_test returned this owned, unscheduled PCB.
        // No reserve/add/resume call has received it; the first scheduler
        // admission is the add_process block below, after this borrow returns.
        // AP selectors only consume their published scheduler queues.
        unsafe {
            vfs::manager::run_resource_probe(process);
        }
    }

    let debug_shell_opt_in = boot_program::resolve_debug_shell_opt_in(
        boot_opts.debug_shell,
        cfg!(feature = "debug_shell"),
    );
    // Publish Ring-0 debug shell console ownership BEFORE scheduling any
    // Ring-3 process so an AP running an embedded Ring-3 program cannot
    // race `console_input_allowed()` before BSP enters `shell::init_and_run`.
    kernel_core::process::set_ring0_debug_shell_active(
        boot_program::should_start_ring0_debug_shell(
            debug_enabled,
            debug_shell_opt_in,
            cfg!(feature = "busybox_gate"),
            kernel_core::process::ring3_init_active(),
        ),
    );

    if let Some(process) = pending_usermode_process {
        let pid = process.lock().pid;
        #[cfg(feature = "syscall_test")]
        if debug_enabled {
            kernel_core::fork::arm_shared_fault_busy_usercopy_probe();
            kernel_core::usercopy::verify_nofault_bindings();
            kernel_core::syscall::arm_populate_fault_probe();
        }
        // Attach PID 1 to the root cgroup unconditionally across all profiles
        // (including Secure) so init and its descendants have valid cgroup
        // membership and accounting from launch.
        let root = kernel_core::cgroup::root_cgroup();
        if let Err(error) = root.attach_task(pid as u64) {
            kernel_core::process::cleanup_unscheduled_process(pid);
            if !debug_enabled {
                klog_force!("[POLICY] Secure profile: cannot attach init to root cgroup, halting");
                panic!("Secure init cgroup admission failed");
            }
            panic!("Ring-3 root cgroup admission failed: {:?}", error);
        }
        match sched::enhanced_scheduler::Scheduler::add_process(process) {
            Ok(()) => {
                klog_always!("      ✓ Ring 3 test process added to scheduler ready queue");
            }
            Err(error) => {
                root.detach_task(pid as u64)
                    .expect("unscheduled Ring-3 root cgroup attachment must detach");
                kernel_core::process::cleanup_unscheduled_process(pid);
                if !debug_enabled {
                    klog_force!("[POLICY] Secure profile: cannot schedule init, halting");
                    panic!("Secure init admission failed");
                }
                klog!(
                    Error,
                    "      ! Ring 3 scheduler admission failed: {:?}",
                    error
                );
            }
        }
    }

    // Connect async BIO completion deferral to `SoftirqVec::Block` before
    // starting `ksoftirqd/N`.
    block::register_block_softirq_raiser(|| {
        kernel_core::softirq::raise_softirq(kernel_core::softirq::SoftirqVec::Block);
    });
    block::register_block_irq_softirq_raiser(|| {
        kernel_core::softirq::raise_softirq_irqoff(kernel_core::softirq::SoftirqVec::Block);
        kernel_core::request_resched_from_irq();
    });
    block::register_block_io_wait_hooks(block::BlockIoWaitHooks {
        can_sleep: block_io_can_sleep,
        wake_epoch: block_io_wake_epoch,
        wait_since: block_io_wait_since,
        wake_all: block_io_wake_all,
    });
    block::register_dm_wait_yield(|| {
        if !kernel_core::scheduler_hook::try_yield_if_preemptible() {
            core::hint::spin_loop();
        }
    });
    kernel_core::softirq::register_block_completion_drain(block::drain_async_bio_completions);

    // Start per-CPU ksoftirqd/N and background MM kernel threads now that
    // interrupts are enabled (`sti`), cpuset/VFS/page-cache are initialized,
    // and boot probes have completed.
    match kernel_core::softirq::init_ksoftirqd() {
        Ok(count) => {
            klog_always!(
                "      ✓ Per-CPU softirq daemon threads started (ksoftirqd/0..{}, {} CPUs)",
                count.saturating_sub(1),
                count
            );
        }
        Err(err) => {
            klog!(Warn, "      ! ksoftirqd initialization failed: {:?}", err);
        }
    }

    kernel_core::cgroup::register_page_cache_protection_hooks();
    if let Err(err) = kernel_core::kswapd::init_kswapd() {
        klog!(Warn, "      ! kswapd0 initialization failed: {:?}", err);
    } else {
        klog_always!("      ✓ Background page reclaim kthread started (kswapd0)");
    }

    if let Err(err) = kernel_core::khugepaged::init_khugepaged() {
        klog!(Warn, "      ! khugepaged initialization failed: {:?}", err);
    } else {
        klog_always!("      ✓ Background THP collapse kthread started (khugepaged)");
    }

    if let Err(err) = kernel_core::bdi_flush::init_bdi_flush() {
        klog!(Warn, "      ! bdi-flush initialization failed: {:?}", err);
    } else {
        klog_always!("      ✓ Background dirty writeback kthread started (bdi-flush)");
    }

    if let Err(err) = kernel_core::kcompactd::init_kcompactd() {
        klog!(Warn, "      ! kcompactd0 initialization failed: {:?}", err);
    } else {
        klog_always!("      ✓ Background memory compaction kthread started (kcompactd0)");
    }

    // Enter interactive shell after all tests complete
    // The shell runs on the BSP and provides a Linux-compatible command-line interface
    klog_always!();
    klog_always!("All runtime tests complete. Entering console/idle policy...");
    klog_always!();

    // Transfer control to the console/idle policy (Ring-0 shell requires
    // explicit opt-in via `debug_shell=1` / `ring0_shell=1` or `--features debug_shell`,
    // and cmdline `=0`/`off`/`no*` overrides the compile-time feature).
    shell::init_and_run(debug_shell_opt_in);
}

#[cfg(all(target_os = "none", not(test)))]
#[alloc_error_handler]
fn alloc_error_handler(layout: alloc::alloc::Layout) -> ! {
    if COUNTERS_READY.load(core::sync::atomic::Ordering::Relaxed) {
        increment_counter(TraceCounter::AllocFailures, 1);
    }

    // Keep other CPUs' console chunks out of the failure text.
    // The claim is never released, so mask IRQs first (this path always
    // panics): an IRQ handler here spinning on a lock whose owner waits for the
    // serial port would otherwise never let the panic run.
    unsafe { core::arch::asm!("cli", options(nostack)) };
    drivers::vga_buffer::claim_serial_for_panic();

    // Print heap statistics before panicking
    unsafe {
        serial_write_str("ALLOC FAILED: size=");
        let size = layout.size();
        let mut buf = [0u8; 20];
        let mut n = size;
        let mut i = 0;
        loop {
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
            i += 1;
            if n == 0 {
                break;
            }
        }
        while i > 0 {
            i -= 1;
            serial_write_byte(buf[i]);
        }
        serial_write_str("\n");
    }
    panic!("Allocation error: {:?}", layout);
}
#[cfg(all(target_os = "none", not(test)))]
#[cold]
#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    unsafe {
        // 立即禁用中断，防止 panic 期间中断重入
        core::arch::asm!("cli", options(nomem, nostack));

        // Halt peer CPUs via Panic IPI (vector 0xFD) when LAPIC & SMP are active
        // so peer cores stop mutating shared kernel state while kdump and serial
        // panic reporting execute.
        if arch::apic::lapic_initialized() && arch::num_online_cpus() > 1 {
            arch::ipi::broadcast_panic();
        }

        // kdump: Capture crash context immediately after cli.
        // This captures CPU registers, stack, and panic info before any
        // further state changes. Safe to call multiple times (atomic guard).
        let crash_dump = trace::kdump::capture_crash_context(info);

        // Claim the serial console for this CPU for good, so other
        // CPUs' console chunks cannot land inside the panic text or the kdump
        // (nothing stops them). Bounded; on failure the raw writes go unlocked.
        drivers::vga_buffer::claim_serial_for_panic();

        // Check PolicySurface for panic output redaction.
        // In Secure profile, suppress detailed panic output to avoid leaking
        // kernel pointers, file paths, and other sensitive information over serial.
        // Offline crash details are emitted only when an encrypted kdump recipient
        // public key was provisioned at build time or boot (`kdump_pubkey=...`);
        // otherwise kdump prints a disabled notice instead of unreadable output.
        // Uses is_policy_initialized() to handle panics during very early boot
        // before PolicySurface exists (fail-open: show details to aid debugging).
        let suppress_details = if compliance::is_policy_initialized() {
            compliance::policy().panic_redact_details
        } else {
            false
        };

        serial_write_str("KERNEL PANIC");

        if !suppress_details {
            // Non-secure profiles: show location for debugging
            serial_write_str(": ");
            if let Some(location) = info.location() {
                serial_write_str(location.file());
                serial_write_str(":");
                // 输出行号
                let line = location.line();
                let mut buf = [0u8; 10];
                let mut n = line;
                let mut i = 0;
                loop {
                    buf[i] = b'0' + (n % 10) as u8;
                    n /= 10;
                    i += 1;
                    if n == 0 {
                        break;
                    }
                }
                while i > 0 {
                    i -= 1;
                    serial_write_byte(buf[i]);
                }
            }
        } else {
            // Secure profile: minimal output to avoid info leakage
            serial_write_str(" [Secure mode: details redacted]");
        }
        serial_write_str("\n");

        // Only print full panic message in non-Secure profiles.
        // Panic messages can contain formatted kernel pointers, stack traces,
        // and other sensitive information that could aid exploitation.
        if !suppress_details {
            // 尝试打印panic消息
            // 使用 core::fmt::write 来格式化
            struct SerialFmt;
            impl core::fmt::Write for SerialFmt {
                fn write_str(&mut self, s: &str) -> core::fmt::Result {
                    for b in s.bytes() {
                        unsafe {
                            serial_write_byte(b);
                        }
                    }
                    Ok(())
                }
            }
            let _ = core::fmt::write(&mut SerialFmt, format_args!("{}\n", info));
        }

        // kdump: Emit encrypted crash dump over serial.
        // The dump includes:
        // - CPU registers (pointer-redacted via KptrGuard)
        // - Stack contents (pointer-redacted)
        // - Panic location and message
        // - ChaCha20 encryption with random nonce
        // - Base64 encoding for serial transport
        // Only emits once per boot (atomic guard prevents duplicate dumps).
        trace::kdump::emit_encrypted_dump(crash_dump);

        // If a crashkernel was pre-loaded via KEXEC_ON_CRASH / KEXEC_FILE_ON_CRASH,
        // transfer control using its pre-prepared allocation-free relocation plan.
        kernel_core::kexec::crash_kexec();

        // The reentry probe image ends QEMU here, so its gate can
        // tell this fail-stop from a hang (isa-debug-exit 0x11: status 35).
        #[cfg(feature = "shared_fault_reentry_probe")]
        x86_64::instructions::port::Port::<u32>::new(0xf4).write(0x11);
    }
    loop {
        unsafe {
            core::arch::asm!("hlt");
        }
    }
}

// ============================================================================
// Stack canary support (__stack_chk_fail / __stack_chk_guard)
//
// When the compiler is configured with -fstack-protector (or equivalent Rust
// flags), it inserts a canary value at function entry and checks it at exit.
// If the canary is corrupted (stack buffer overflow), the compiler calls
// __stack_chk_fail.  We provide a panic-based implementation so the kernel
// halts cleanly instead of producing a linker error or undefined behavior.
// ============================================================================

/// Stack canary guard value.  It starts with a non-zero bootstrap value so
/// compiler-instrumented early-boot code remains valid, then is overwritten
/// from the initialized CSPRNG before any Ring-3 entry.
#[no_mangle]
#[used]
pub static mut __stack_chk_guard: u64 = 0x595e_9fbd_94fd_a766;

/// Compute the CSPRNG-seeded stack canary without mutating `__stack_chk_guard`.
///
/// Must NEVER write `__stack_chk_guard` inside this function: under
/// `-Z stack-protector=strong`, `compute_stack_canary()` itself has a stack
/// byte array and verifies its epilogue canary against `__stack_chk_guard` on
/// return. `kernel_main() -> !` writes the returned value inline once this returns.
#[inline(never)]
fn compute_stack_canary() -> (u64, bool) {
    let mut bytes = [0u8; core::mem::size_of::<u64>()];
    let from_csprng = security::fill_random(&mut bytes).is_ok();
    let value = if from_csprng {
        u64::from_ne_bytes(bytes)
    } else {
        // Balanced/performance profiles may continue after a degraded RNG;
        // still avoid a boot-wide constant by mixing monotonic early entropy.
        kernel_core::time::get_ticks() ^ (compute_stack_canary as *const () as usize as u64)
    } | 1;
    (value, from_csprng)
}

/// Called by compiler-inserted stack canary checks when corruption is detected.
#[no_mangle]
pub extern "C" fn __stack_chk_fail() -> ! {
    panic!("stack smashing detected: stack canary corrupted");
}
