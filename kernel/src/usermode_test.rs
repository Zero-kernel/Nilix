//! User Mode (Ring 3) Test Module
//!
//! Tests the Ring 3 execution path by loading and running a simple user-space program.
//!
//! The test program:
//! 1. Writes "Hello from Ring 3!" to stdout
//! 2. Gets and prints its PID
//! 3. Exits with code 0
//!
//! ## Test Flow
//!
//! 1. Create a new process
//! 2. Create a fresh address space
//! 3. Load the embedded ELF binary
//! 4. Switch to user mode via IRETQ
//! 5. User program executes SYSCALL instructions
//! 6. Kernel handles syscalls and program exits

use alloc::string::ToString;
use kernel_core::elf_loader::load_elf;
use kernel_core::fork::{create_fresh_address_space, create_kpti_user_pml4, free_kpti_user_pml4};
use kernel_core::process::{
    cleanup_unscheduled_process, create_process, get_process, FxSaveArea, ProcessArc,
};
use x86_64::registers::control::Cr3;
use x86_64::structures::paging::{PageTable, PageTableFlags};

/// Debug: Dump page table entries for a virtual address
///
/// # R119-5 FIX
///
/// This function prints CR3 and page-table physical addresses which could
/// leak kernel memory layout information. Gated behind `debug_assertions`
/// for consistency with the kernel-side KASLR address redaction pattern
/// (kaslr.rs:1400-1490). In release builds with Balanced/Secure profiles,
/// `klog!(Info, ...)` is already suppressed, but gating the entire function
/// behind `debug_assertions` provides defense-in-depth.
#[cfg(debug_assertions)]
fn dump_page_table_for_addr(addr: u64) {
    klog!(Info, "\n[DEBUG] Page table dump for 0x{:x}:", addr);

    // Calculate indices
    let pml4_idx = ((addr >> 39) & 0x1FF) as usize;
    let pdpt_idx = ((addr >> 30) & 0x1FF) as usize;
    let pd_idx = ((addr >> 21) & 0x1FF) as usize;
    let pt_idx = ((addr >> 12) & 0x1FF) as usize;

    klog!(
        Info,
        "  Indices: PML4[{}] PDPT[{}] PD[{}] PT[{}]",
        pml4_idx,
        pdpt_idx,
        pd_idx,
        pt_idx
    );

    // Get current CR3
    let (cr3_frame, _) = Cr3::read();
    let pml4_phys = cr3_frame.start_address().as_u64();
    klog!(Info, "  CR3: 0x{:x}", pml4_phys);

    // Access page tables via physical memory offset
    let phys_offset = mm::page_table::get_physical_memory_offset().as_u64();

    unsafe {
        // PML4
        let pml4_virt = (phys_offset + pml4_phys) as *const PageTable;
        let pml4 = &*pml4_virt;
        let pml4_entry = &pml4[pml4_idx];
        klog!(
            Info,
            "  PML4[{}]: flags=0x{:x}, addr=0x{:x}, USER={}",
            pml4_idx,
            pml4_entry.flags().bits(),
            pml4_entry.addr().as_u64(),
            pml4_entry.flags().contains(PageTableFlags::USER_ACCESSIBLE)
        );

        if !pml4_entry.flags().contains(PageTableFlags::PRESENT) {
            klog!(Info, "  -> PML4 entry not present!");
            return;
        }

        // PDPT
        let pdpt_phys = pml4_entry.addr().as_u64();
        let pdpt_virt = (phys_offset + pdpt_phys) as *const PageTable;
        let pdpt = &*pdpt_virt;
        let pdpt_entry = &pdpt[pdpt_idx];
        klog!(
            Info,
            "  PDPT[{}]: flags=0x{:x}, addr=0x{:x}, USER={}",
            pdpt_idx,
            pdpt_entry.flags().bits(),
            pdpt_entry.addr().as_u64(),
            pdpt_entry.flags().contains(PageTableFlags::USER_ACCESSIBLE)
        );

        if !pdpt_entry.flags().contains(PageTableFlags::PRESENT) {
            klog!(Info, "  -> PDPT entry not present!");
            return;
        }

        if pdpt_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
            klog!(Info, "  -> PDPT entry is 1GB huge page");
            return;
        }

        // PD
        let pd_phys = pdpt_entry.addr().as_u64();
        let pd_virt = (phys_offset + pd_phys) as *const PageTable;
        let pd = &*pd_virt;
        let pd_entry = &pd[pd_idx];
        klog!(
            Info,
            "  PD[{}]: flags=0x{:x}, addr=0x{:x}, USER={}, HUGE={}",
            pd_idx,
            pd_entry.flags().bits(),
            pd_entry.addr().as_u64(),
            pd_entry.flags().contains(PageTableFlags::USER_ACCESSIBLE),
            pd_entry.flags().contains(PageTableFlags::HUGE_PAGE)
        );

        if !pd_entry.flags().contains(PageTableFlags::PRESENT) {
            klog!(Info, "  -> PD entry not present!");
            return;
        }

        if pd_entry.flags().contains(PageTableFlags::HUGE_PAGE) {
            klog!(Info, "  -> PD entry is 2MB huge page");
            return;
        }

        // PT
        let pt_phys = pd_entry.addr().as_u64();
        let pt_virt = (phys_offset + pt_phys) as *const PageTable;
        let pt = &*pt_virt;
        let pt_entry = &pt[pt_idx];
        klog!(
            Info,
            "  PT[{}]: flags=0x{:x}, addr=0x{:x}, USER={}, NX={}",
            pt_idx,
            pt_entry.flags().bits(),
            pt_entry.addr().as_u64(),
            pt_entry.flags().contains(PageTableFlags::USER_ACCESSIBLE),
            pt_entry.flags().contains(PageTableFlags::NO_EXECUTE)
        );

        if !pt_entry.flags().contains(PageTableFlags::PRESENT) {
            klog!(Info, "  -> PT entry not present!");
            return;
        }

        klog!(
            Info,
            "  -> Final physical page: 0x{:x}",
            pt_entry.addr().as_u64()
        );
    }
    klog!(Info, "");
}

/// Wrapper to ensure ELF data is properly aligned for parsing
///
/// xmas_elf uses the `zero` crate which requires alignment for zero-copy parsing.
/// `include_bytes!` doesn't guarantee alignment, so we wrap the data in an
/// aligned struct.
#[repr(C, align(8))]
struct AlignedElfData<const N: usize>([u8; N]);

/// Embedded Ring 3 test program (shell.elf) with proper alignment
///
/// This is a minimal interactive shell that demonstrates:
/// - Keyboard input via sys_read
/// - SYSCALL instruction from Ring 3
/// - sys_write (fd 1, stdout)
/// - sys_getpid, sys_getppid
/// - sys_exit
///
/// Built-in commands: help, echo, pid, ppid, clear, exit
#[cfg(feature = "shell")]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!(env!("NILIX_SHELL_ELF")).len() }> =
    AlignedElfData(*include_bytes!(env!("NILIX_SHELL_ELF")));

/// Embedded syscall test program with proper alignment
///
/// Tests new musl-required syscalls:
/// - gettid, set_tid_address, set_robust_list, getrandom
#[cfg(feature = "syscall_test")]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!(env!("NILIX_SYSCALL_TEST_ELF")).len() }> =
    AlignedElfData(*include_bytes!(env!("NILIX_SYSCALL_TEST_ELF")));

/// Embedded musl libc test program with proper alignment
///
/// Tests musl libc initialization and basic I/O:
/// - Full musl libc startup sequence
/// - stdio (printf, puts)
/// - syscalls (write, getpid, exit)
#[cfg(all(
    feature = "musl_test",
    not(any(
        feature = "open_fault_probe",
        feature = "mitigation_probe",
        feature = "shared_fault_reentry_probe"
    ))
))]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!("musl_test.elf").len() }> =
    AlignedElfData(*include_bytes!("musl_test.elf"));

/// The dedicated same-CPU reentry probe guest.
#[cfg(feature = "shared_fault_reentry_probe")]
static USER_ELF_ALIGNED: AlignedElfData<
    { include_bytes!(env!("ZERO_OS_SHARED_REENTRY_PROBE_ELF")).len() },
> = AlignedElfData(*include_bytes!(env!("ZERO_OS_SHARED_REENTRY_PROBE_ELF")));

#[cfg(all(
    feature = "shared_fault_reentry_probe",
    any(feature = "open_fault_probe", feature = "mitigation_probe")
))]
compile_error!("shared_fault_reentry_probe selects its own guest workload");

#[cfg(all(feature = "open_fault_probe", not(feature = "mitigation_probe")))]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!(env!("ZERO_OS_OPEN_PROBE_ELF")).len() }> =
    AlignedElfData(*include_bytes!(env!("ZERO_OS_OPEN_PROBE_ELF")));

#[cfg(all(feature = "mitigation_probe", feature = "open_fault_probe"))]
compile_error!("mitigation_probe and open_fault_probe select different guest workloads");

/// Dedicated dual-root evidence workload; normal musl fixture bytes stay intact.
#[cfg(feature = "mitigation_probe")]
static USER_ELF_ALIGNED: AlignedElfData<
    { include_bytes!(env!("ZERO_OS_MITIGATION_PROBE_ELF")).len() },
> = AlignedElfData(*include_bytes!(env!("ZERO_OS_MITIGATION_PROBE_ELF")));

/// Embedded clone syscall test program with proper alignment
///
/// Tests thread creation via clone syscall:
/// - CLONE_VM | CLONE_THREAD flags
/// - Shared address space between parent and child
/// - Thread-like execution
#[cfg(feature = "clone_test")]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!(env!("NILIX_CLONE_TEST_ELF")).len() }> =
    AlignedElfData(*include_bytes!(env!("NILIX_CLONE_TEST_ELF")));

/// Embedded KCOV fuzz runner test program with proper alignment
///
/// Tests kernel coverage infrastructure (Phase 2):
/// - KCOV syscalls (init, enable, disable, dump, reset)
/// - Coverage collection and reporting
/// - Multi-cycle coverage tests
#[cfg(feature = "fuzz_runner")]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!("fuzz_runner.elf").len() }> =
    AlignedElfData(*include_bytes!("fuzz_runner.elf"));

/// Embedded syzkaller-style guest executor with proper alignment
///
/// The syz executor (userspace/nilix_syz_executor.c) is the Ring-3 boot program
/// the host syz-fuzzer (userspace/nilix-syz-fuzzer) drives. It reads a fuzz
/// program from the mounted ext3 disk at /mnt/test/syz-program.bin, runs it
/// under per-task KCOV over a non-destructive syscall allowlist, emits
/// NILIX_SYZ_V2_BEGIN/PASS/FAIL serial markers, and atomically publishes an
/// authenticated result at /mnt/test/syz-result.bin. Mutually exclusive with
/// fuzz_runner (which embeds its own deterministic test program).
#[cfg(feature = "syz_executor")]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!("nilix_syz_executor.elf").len() }> =
    AlignedElfData(*include_bytes!("nilix_syz_executor.elf"));

/// Embedded bounded Ring-3 workload used by the monthly stress gate.
#[cfg(feature = "stress_runner")]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!("stress_runner.elf").len() }> =
    AlignedElfData(*include_bytes!("stress_runner.elf"));

/// Embedded Ring-3 external conformance runner (N2.2: libc-test / LTP).
#[cfg(feature = "conformance_runner")]
static USER_ELF_ALIGNED: AlignedElfData<
    { include_bytes!(env!("ZERO_OS_CONFORMANCE_RUNNER_ELF")).len() },
> = AlignedElfData(*include_bytes!(env!("ZERO_OS_CONFORMANCE_RUNNER_ELF")));

/// Embedded Ring-3 BusyBox boot gate init wrapper (N2, #66).
#[cfg(feature = "busybox_gate")]
static USER_ELF_ALIGNED: AlignedElfData<
    { include_bytes!(env!("ZERO_OS_BUSYBOX_INIT_ELF")).len() },
> = AlignedElfData(*include_bytes!(env!("ZERO_OS_BUSYBOX_INIT_ELF")));

/// Embedded Ring 3 test program (hello.elf) with proper alignment
///
/// This is a minimal user-space program that tests:
/// - SYSCALL instruction from Ring 3
/// - sys_write (fd 1, stdout)
/// - sys_getpid
/// - sys_exit
#[cfg(not(any(
    feature = "shell",
    feature = "syscall_test",
    feature = "musl_test",
    feature = "clone_test",
    feature = "stress_runner",
    feature = "conformance_runner",
    feature = "busybox_gate",
    feature = "fuzz_runner",
    feature = "syz_executor"
)))]
static USER_ELF_ALIGNED: AlignedElfData<{ include_bytes!("hello.elf").len() }> =
    AlignedElfData(*include_bytes!("hello.elf"));

/// Get aligned reference to the ELF data
fn user_elf() -> &'static [u8] {
    &USER_ELF_ALIGNED.0
}

/// Owns every resource published or allocated while preparing the boot user
/// process. Until `commit`, dropping the receipt restores the boot CR3, attaches
/// any prepared address-space roots and ELF charge to the PCB, and routes all
/// teardown through the normal unscheduled-process cleanup transaction.
struct UsermodeSetupReceipt {
    pid: kernel_core::ProcessId,
    process: ProcessArc,
    saved_cr3: usize,
    memory_space: usize,
    user_memory_space: usize,
    elf_charged_bytes: u64,
    committed: bool,
}

impl UsermodeSetupReceipt {
    fn new(pid: kernel_core::ProcessId, process: ProcessArc, saved_cr3: usize) -> Self {
        Self {
            pid,
            process,
            saved_cr3,
            memory_space: 0,
            user_memory_space: 0,
            elf_charged_bytes: 0,
            committed: false,
        }
    }

    fn commit(mut self) -> ProcessArc {
        kernel_core::process::activate_memory_space(self.saved_cr3, None);
        self.committed = true;
        self.process.clone()
    }
}

impl Drop for UsermodeSetupReceipt {
    fn drop(&mut self) {
        if self.committed {
            return;
        }

        // The prepared hierarchy may still be the active CR3. Restore the boot
        // root before making either root reclaimable.
        kernel_core::process::activate_memory_space(self.saved_cr3, None);

        {
            let mut proc = self.process.lock();
            proc.memory_space = self.memory_space;
            proc.user_memory_space = self.user_memory_space;
            proc.mm.lock().elf_charged_bytes = self.elf_charged_bytes;
        }

        cleanup_unscheduled_process(self.pid);
    }
}

#[cfg(feature = "shell")]
const PROCESS_NAME: &str = "shell";
#[cfg(feature = "syscall_test")]
const PROCESS_NAME: &str = "syscall_test";
#[cfg(feature = "musl_test")]
const PROCESS_NAME: &str = "musl_test";
#[cfg(feature = "clone_test")]
const PROCESS_NAME: &str = "clone_test";
#[cfg(feature = "stress_runner")]
const PROCESS_NAME: &str = "stress_runner";
#[cfg(feature = "conformance_runner")]
const PROCESS_NAME: &str = "conformance_runner";
#[cfg(feature = "busybox_gate")]
const PROCESS_NAME: &str = "busybox_init";
#[cfg(feature = "fuzz_runner")]
const PROCESS_NAME: &str = "fuzz_runner";
#[cfg(feature = "syz_executor")]
const PROCESS_NAME: &str = "syz_executor";
#[cfg(not(any(
    feature = "shell",
    feature = "syscall_test",
    feature = "musl_test",
    feature = "clone_test",
    feature = "stress_runner",
    feature = "conformance_runner",
    feature = "busybox_gate",
    feature = "fuzz_runner",
    feature = "syz_executor"
)))]
const PROCESS_NAME: &str = "hello";

/// Run the Ring 3 test
///
/// Creates a user-space process and executes the embedded hello program.
/// This test verifies:
/// - SYSCALL/SYSRET mechanism works
/// - User-space programs can make system calls
/// - Privilege level transitions (Ring 0 <-> Ring 3)
///
/// Returns the fully prepared, not-yet-scheduled PCB. Scheduler admission is
/// intentionally delayed until the BSP enables interrupts.
pub fn prepare_usermode_test() -> Option<ProcessArc> {
    klog!(Info, "\n=== Ring 3 Execution Test ===\n");
    klog!(Info, "Embedded ELF size: {} bytes", user_elf().len());

    // The musl guest re-execs the same image to exercise descriptor inheritance
    // through the real VFS/ELF/exec path. This fixture exists only in that profile.
    #[cfg(feature = "musl_test")]
    {
        let flags = vfs::OpenFlags::new(
            vfs::OpenFlags::O_CREAT | vfs::OpenFlags::O_WRONLY | vfs::OpenFlags::O_TRUNC,
        );
        let prepared = vfs::VFS.open_trusted("/musl-test", flags, 0o755);
        let written = prepared.and_then(|descriptor| {
            let file = descriptor
                .as_any()
                .downcast_ref::<vfs::FileHandle>()
                .ok_or(vfs::FsError::BadFd)?;
            file.write(user_elf())
        });
        if written != Ok(user_elf().len()) {
            klog_always!("MUSL-EXEC-FIXTURE-FAIL: {:?}", written);
            return None;
        }
    }

    let argv0 = [PROCESS_NAME];
    prepare_usermode_elf(PROCESS_NAME, user_elf(), &argv0, &[], "/")
}

/// Load and prepare an arbitrary Ring-3 ELF executable directly from VFS
/// (driven by kernel boot cmdline `init=<path>` and `init_arg=<arg>`).
pub fn prepare_usermode_from_vfs(init_path: &str, init_args: &[&str]) -> Option<ProcessArc> {
    klog_always!("      ✓ Loading Ring-3 init from VFS: {}", init_path);

    let flags = vfs::OpenFlags::new(vfs::OpenFlags::O_RDONLY);
    let descriptor = match vfs::VFS.open_trusted(init_path, flags, 0) {
        Ok(d) => d,
        Err(e) => {
            klog_always!("      ✗ Failed to open init '{}': {:?}", init_path, e);
            return None;
        }
    };
    let file = match descriptor.as_any().downcast_ref::<vfs::FileHandle>() {
        Some(f) => f,
        None => {
            klog_always!("      ✗ Init '{}' is not a regular VFS file", init_path);
            return None;
        }
    };
    let mut elf_bytes: alloc::vec::Vec<u8> = alloc::vec::Vec::new();
    let mut chunk = alloc::vec![0u8; 65536];
    const MAX_INIT_ELF_BYTES: usize = 32 * 1024 * 1024;
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if elf_bytes.len().saturating_add(n) > MAX_INIT_ELF_BYTES {
                    klog_always!("      ✗ Init '{}' exceeds 32 MiB limit", init_path);
                    return None;
                }
                if elf_bytes.try_reserve(n).is_err() {
                    klog_always!("      ✗ OOM reading init '{}'", init_path);
                    return None;
                }
                elf_bytes.extend_from_slice(&chunk[..n]);
            }
            Err(e) => {
                klog_always!("      ✗ Error reading init '{}': {:?}", init_path, e);
                return None;
            }
        }
    }
    if elf_bytes.is_empty() {
        klog_always!("      ✗ Init '{}' is empty", init_path);
        return None;
    }

    // Resolve optional `PT_INTERP` dynamic linker so dynamically linked `/sbin/init`
    // binaries boot through their interpreter with AT_BASE/AT_ENTRY/AT_PHDR set.
    let mut main_img = kernel_core::elf_loader::ExecImage::new();
    let _ = main_img.try_append(&elf_bytes, elf_bytes.len().max(1));
    let interp_bytes = match kernel_core::parse_elf_interp(&main_img) {
        Ok(None) => None,
        Ok(Some(interp_path)) => {
            let interp_desc = match vfs::VFS.open_trusted(
                &interp_path,
                vfs::OpenFlags::new(vfs::OpenFlags::O_RDONLY),
                0,
            ) {
                Ok(d) => d,
                Err(e) => {
                    klog_always!(
                        "      ✗ Init '{}' PT_INTERP '{}' not found: {:?}",
                        init_path,
                        interp_path,
                        e
                    );
                    return None;
                }
            };
            let interp_file = match interp_desc.as_any().downcast_ref::<vfs::FileHandle>() {
                Some(f) => f,
                None => {
                    klog_always!(
                        "      ✗ Init '{}' PT_INTERP '{}' is not a regular VFS file",
                        init_path,
                        interp_path
                    );
                    return None;
                }
            };
            const MAX_INTERP_ELF_BYTES: usize = 16 * 1024 * 1024;
            let mut ibuf = alloc::vec::Vec::new();
            let mut ichunk = [0u8; 4096];
            loop {
                match interp_file.read(&mut ichunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if ibuf.len().saturating_add(n) > MAX_INTERP_ELF_BYTES {
                            klog_always!(
                                "      ✗ Init '{}' PT_INTERP '{}' exceeds 16 MiB limit",
                                init_path,
                                interp_path
                            );
                            return None;
                        }
                        if ibuf.try_reserve(n).is_err() {
                            return None;
                        }
                        ibuf.extend_from_slice(&ichunk[..n]);
                    }
                    Err(e) => {
                        klog_always!("      ✗ Error reading PT_INTERP '{}': {:?}", interp_path, e);
                        return None;
                    }
                }
            }
            if ibuf.is_empty() {
                klog_always!(
                    "      ✗ Init '{}' PT_INTERP '{}' is empty",
                    init_path,
                    interp_path
                );
                return None;
            }
            Some(ibuf)
        }
        Err(_) => {
            klog_always!("      ✗ Invalid PT_INTERP header in '{}'", init_path);
            return None;
        }
    };

    let proc_name = init_path.rsplit('/').next().unwrap_or("init");
    let mut argv_refs: alloc::vec::Vec<&str> = alloc::vec::Vec::new();
    argv_refs.push(init_path);
    for &arg in init_args {
        argv_refs.push(arg);
    }
    let envp = [
        "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/mnt:/mnt/bin",
        "HOME=/tmp",
        "TMPDIR=/tmp",
        "TERM=vt100",
    ];
    let cwd = if init_path.starts_with("/mnt/") {
        "/mnt"
    } else {
        "/"
    };
    prepare_usermode_elf_with_interp(
        proc_name,
        &elf_bytes,
        interp_bytes.as_deref(),
        &argv_refs,
        &envp,
        cwd,
    )
}

fn prepare_usermode_elf(
    proc_name: &str,
    elf_data: &[u8],
    argv_strs: &[&str],
    envp_strs: &[&str],
    initial_cwd: &str,
) -> Option<ProcessArc> {
    prepare_usermode_elf_with_interp(proc_name, elf_data, None, argv_strs, envp_strs, initial_cwd)
}

fn prepare_usermode_elf_with_interp(
    proc_name: &str,
    elf_data: &[u8],
    interp_data: Option<&[u8]>,
    argv_strs: &[&str],
    envp_strs: &[&str],
    initial_cwd: &str,
) -> Option<ProcessArc> {
    // Save current CR3 so we can restore it after loading the ELF
    let (saved_cr3_frame, _) = Cr3::read();
    let saved_cr3 = saved_cr3_frame.start_address().as_u64() as usize;

    // Step 1: Create a new process
    klog!(Info, "[1/4] Creating user process...");
    // create_process(name: String, ppid: ProcessId, priority: Priority) -> Result<ProcessId, ProcessCreateError>
    // Start Ring-3 init with the canonical SCHED_OTHER priority for nice 0.
    let pid = match create_process(proc_name.to_string(), 0, 120) {
        Ok(pid) => pid,
        Err(e) => {
            klog!(Error, "      ✗ Failed to create process: {:?}", e);
            return None;
        }
    };
    klog!(Info, "      ✓ Process created with PID {}", pid);

    // create_process() success guarantees publication. Retain the Arc for the
    // whole preparation transaction so configuration and the final handoff never
    // depend on a second racy table lookup.
    let process = get_process(pid).unwrap_or_else(|| {
        panic!(
            "create_process returned PID {} without a published PCB",
            pid
        )
    });
    let mut setup = UsermodeSetupReceipt::new(pid, process, saved_cr3);

    // U.S2-SLICE-3 (CRITICAL-13): boot cap-budget instrumentation for the musl
    // gate. sys_pipe now allocates 2 cap slots; if the boot path ever consumed
    // most of the DEFAULT_CAP_SLOTS(64) preallocation, the first pipe would
    // silently take the table-grow path (heap alloc under the Process lock) —
    // surface the headroom in the serial log so a musl-check regression is
    // attributable instead of mysterious. Expected today: 0 used (fd 0/1/2 are
    // virtual and boot allocates no caps into the init process).
    #[cfg(feature = "musl_test")]
    {
        let used = setup.process.lock().capability_count();
        let slots = kernel_core::DEFAULT_CAP_SLOTS;
        klog_always!(
            "Boot cap budget: {}/{} slots used before musl test (headroom {})",
            used,
            slots,
            slots.saturating_sub(used)
        );
        if slots.saturating_sub(used) < 10 {
            klog_always!(
                "WARNING: boot consumed {} cap slots (<10 headroom); musl pipe(2 caps) \
                 may trigger cap-table grow — consider raising DEFAULT_CAP_SLOTS",
                used
            );
        }
    }

    // Step 2: Create fresh address space
    klog!(Info, "[2/4] Creating address space...");
    let (_pml4_frame, memory_space) = match create_fresh_address_space() {
        Ok(result) => {
            klog!(Info, "      ✓ Address space created");
            result
        }
        Err(e) => {
            klog!(Error, "      ✗ Failed to create address space: {:?}", e);
            return None;
        }
    };
    setup.memory_space = memory_space;

    // Step 3: Switch to new address space and load ELF
    klog!(Info, "[3/5] Loading ELF binary...");

    // Switch to user address space for ELF loading.
    // user_memory_space is not yet available (created after ELF load), so pass None.
    kernel_core::process::activate_memory_space(memory_space, None);

    let mut load_result = match if let Some(interp_bytes) = interp_data {
        let mut main_img = kernel_core::elf_loader::ExecImage::new();
        let mut interp_img = kernel_core::elf_loader::ExecImage::new();
        if main_img
            .try_append(elf_data, elf_data.len().max(1))
            .is_err()
            || interp_img
                .try_append(interp_bytes, interp_bytes.len().max(1))
                .is_err()
        {
            klog!(Error, "      ✗ Failed to stage ELF/interpreter images");
            return None;
        }
        kernel_core::load_elf_image_with_interp(&main_img, Some(&interp_img), 0)
    } else {
        load_elf(elf_data, 0)
    } {
        Ok(result) => {
            klog!(Info, "      ✓ ELF loaded at entry 0x{:x}", result.entry);
            klog!(
                Info,
                "      ✓ User stack top at 0x{:x}",
                result.user_stack_top
            );

            // Page table dumps print physical addresses; debug-only.
            #[cfg(debug_assertions)]
            {
                // Debug: Dump page table entries for the entry point and stack
                dump_page_table_for_addr(result.entry);
                // Dump stack page (one page below stack top)
                dump_page_table_for_addr(result.user_stack_top - 0x1000);
            }

            result
        }
        Err(e) => {
            klog!(Error, "      ✗ Failed to load ELF: {:?}", e);
            return None;
        }
    };
    setup.elf_charged_bytes = load_result.charged_bytes;

    // Step 3.5: Create KPTI user PML4 if KPTI is enabled.
    //
    // This MUST happen AFTER load_elf() completes, because create_kpti_user_pml4()
    // snapshots PML4[0..255] from the kernel PML4 — any user-space mappings created
    // after this point would be invisible under the user CR3.
    let user_memory_space = if security::is_kpti_enabled() {
        klog!(Info, "[3.5/5] Creating KPTI user PML4...");
        match create_kpti_user_pml4(memory_space) {
            Ok((_user_pml4_frame, user_phys)) => {
                // Re-sync per-CPU KPTI context with the newly created dual page table roots.
                // CR3 hasn't changed, but the per-CPU GS-relative fields need to know
                // about the user CR3 so that syscall entry/exit assembly switches correctly.
                kernel_core::process::activate_memory_space(memory_space, Some(user_phys));
                klog!(Info, "      ✓ KPTI user PML4 at phys 0x{:x}", user_phys);
                setup.user_memory_space = user_phys;
                user_phys
            }
            Err(e) => {
                klog!(Error, "      ✗ Failed to create KPTI user PML4: {:?}", e);
                return None;
            }
        }
    } else {
        0
    };

    // Step 3.6: M0 #1 — build the SysV AMD64 initial user stack (argc/argv/envp +
    // auxv) and copy it into the freshly-mapped user stack. MUST run on the target
    // CR3 (active above) and OUTSIDE the Process lock — the builder does copy_to_user
    // + security::fill_random; a fault under the Process lock would invert the lock
    // order against the page-fault handler. THIS boot path (not sys_exec) is what the
    // M0 musl gate runs through, so the auxv MUST be built here.
    klog!(
        Info,
        "[3.6/5] Building initial user stack (argc/argv/auxv)..."
    );
    let mut argv_vecs: alloc::vec::Vec<alloc::vec::Vec<u8>> = alloc::vec::Vec::new();
    for &s in argv_strs {
        argv_vecs.push(s.as_bytes().to_vec());
    }
    if argv_vecs.is_empty() {
        argv_vecs.push(proc_name.as_bytes().to_vec());
    }
    let mut envp_vecs: alloc::vec::Vec<alloc::vec::Vec<u8>> = alloc::vec::Vec::new();
    for &s in envp_strs {
        envp_vecs.push(s.as_bytes().to_vec());
    }
    let stack_layout = match kernel_core::build_initial_user_stack(
        &load_result,
        &argv_vecs,
        &envp_vecs,
        &kernel_core::StackCreds {
            uid: 0,
            euid: 0,
            gid: 0,
            egid: 0,
            at_secure: false,
        },
        proc_name.as_bytes(),
    ) {
        Ok(layout) => {
            klog!(
                Info,
                "      ✓ Initial user stack built (RSP=0x{:x})",
                layout.rsp
            );
            layout
        }
        Err(e) => {
            klog!(Error, "      ✗ Failed to build initial user stack: {:?}", e);
            return None;
        }
    };

    // Prepare immutable Arc-backed ELF segment metadata BEFORE committing
    // boot-image accounting so an OOM rolls back cleanly via `setup` instead
    // of silently dropping RELRO mprotect coverage.
    let boot_elf_segments =
        match kernel_core::process::Process::prepare_boot_elf_segments(&mut load_result) {
            Ok(segs) => segs,
            Err(()) => {
                klog!(Error, "      ✗ Failed to allocate ELF segment metadata");
                return None;
            }
        };

    // Step 4: Update process PCB with loaded state
    klog!(Info, "[4/5] Configuring process context...");
    {
        let mut proc = setup.process.lock();

        // Set memory space (kernel CR3 root)
        proc.memory_space = memory_space;
        // Set KPTI user CR3 root (0 if KPTI disabled)
        proc.user_memory_space = user_memory_space;
        // M0 #1: the entry RSP is the auxv-stack pointer from the builder, not the
        // loader's raw stack top (which carries no argc/argv/envp/auxv).
        proc.user_stack = Some(x86_64::VirtAddr::new(stack_layout.rsp));
        // item7 SLICE 4 (Codex review): seed the demand-grow watermark exactly like
        // the exec image-install commit (syscall.rs). The eager stack is mapped down to the
        // architectural mapped floor; without this the boot Ring-3 diagnostic / musl-gate
        // process keeps the MmState::new sentinel (0) and a future SLICE-5 grow would EINVAL.
        // Process -> MmState lock order (proc held).
        proc.commit_boot_loaded_image_accounting(&load_result, boot_elf_segments);

        // Set up context for Ring 3 execution
        proc.context.rip = load_result.entry;
        proc.context.rsp = stack_layout.rsp;
        proc.context.rbp = stack_layout.rsp;

        // User-mode segment selectors (Ring 3)
        // CS: 0x23 (user code selector with RPL=3)
        // SS: 0x1B (user data selector with RPL=3)
        proc.context.cs = arch::USER_CODE_SELECTOR as u64;
        proc.context.ss = arch::USER_DATA_SELECTOR as u64;

        // RFLAGS: Enable interrupts
        proc.context.rflags = 0x202;

        // Clear other registers
        proc.context.rax = 0;
        proc.context.rbx = 0;
        proc.context.rcx = 0;
        proc.context.rdx = 0;
        proc.context.rdi = 0;
        proc.context.rsi = 0;
        proc.context.r8 = 0;
        proc.context.r9 = 0;
        proc.context.r10 = 0;
        proc.context.r11 = 0;
        proc.context.r12 = 0;
        proc.context.r13 = 0;
        proc.context.r14 = 0;
        proc.context.r15 = 0;

        // Initialize FPU state with valid FCW/MXCSR values
        // This is critical - FXRSTOR with FCW=0 causes #UD
        proc.context.fx = FxSaveArea::default();

        // Mark as ready to run (PID 1 starts with cwd = "/").
        let _ = initial_cwd;
        proc.enter_ready_at(kernel_core::get_ticks());

        klog!(Info, "      ✓ Process context configured");
        klog!(Info, "        Entry: 0x{:x}", load_result.entry);
        klog!(Info, "        RSP:   0x{:x}", load_result.user_stack_top);
        klog!(Info, "        CS:    0x{:x} (Ring 3)", proc.context.cs);
        klog!(Info, "        SS:    0x{:x} (Ring 3)", proc.context.ss);
    }

    // Ownership has moved into the configured PCB. Restore the kernel address
    // space and disarm rollback before the BSP can enable interrupts.
    let process = setup.commit();

    klog!(Info, "\n✓ Ring 3 test process prepared!");
    klog!(
        Info,
        "  KPTI: {}",
        if user_memory_space != 0 {
            "dual roots prepared; full KPTI isolation enabled"
        } else {
            "single-root"
        }
    );
    klog!(
        Info,
        "  The process will execute after scheduler admission."
    );
    klog!(
        Info,
        "  Expected output: \"Hello from Ring 3!\" followed by PID\n"
    );

    Some(process)
}

/// Quick Ring 3 transition test (direct jump, blocking)
///
/// This is a more direct test that immediately jumps to user mode.
/// WARNING: This will not return if successful - the process exits via sys_exit.
///
/// Use this only for debugging the Ring 3 transition itself.
/// Supports KPTI dual page tables when KPTI is globally enabled.
#[allow(dead_code)]
pub unsafe fn test_direct_ring3_jump() -> ! {
    klog!(Info, "\n=== Direct Ring 3 Jump Test ===\n");
    klog!(Warn, "WARNING: This test will not return!\n");

    // Save current CR3 for error paths
    let (saved_cr3_frame, _) = Cr3::read();
    let saved_cr3 = saved_cr3_frame.start_address().as_u64() as usize;

    // Create address space
    let (_pml4_frame, memory_space) =
        create_fresh_address_space().expect("Failed to create address space");

    // Switch to new address space
    kernel_core::process::activate_memory_space(memory_space, None);

    // Load ELF
    let load_result = match load_elf(user_elf(), 0) {
        Ok(result) => result,
        Err(e) => {
            kernel_core::process::activate_memory_space(saved_cr3, None);
            panic!("Failed to load ELF: {:?}", e);
        }
    };

    // Create KPTI user PML4 after all user mappings are established
    if security::is_kpti_enabled() {
        match create_kpti_user_pml4(memory_space) {
            Ok((_user_pml4_frame, user_phys)) => {
                kernel_core::process::activate_memory_space(memory_space, Some(user_phys));
                klog!(Info, "KPTI user PML4 created at phys 0x{:x}", user_phys);
            }
            Err(e) => {
                kernel_core::process::activate_memory_space(saved_cr3, None);
                panic!("Failed to create KPTI user PML4: {:?}", e);
            }
        }
    }

    // M0 #1: build the SysV AMD64 initial user stack (argc/argv/envp + auxv) on the
    // target CR3 (active above), OUTSIDE any Process lock. This direct-jump test has
    // no PCB rollback; on failure restore CR3 and panic (the machine halts anyway).
    let argv0 = PROCESS_NAME.as_bytes().to_vec();
    let stack_layout = match kernel_core::build_initial_user_stack(
        &load_result,
        core::slice::from_ref(&argv0),
        &[],
        &kernel_core::StackCreds {
            uid: 0,
            euid: 0,
            gid: 0,
            egid: 0,
            at_secure: false,
        },
        PROCESS_NAME.as_bytes(),
    ) {
        Ok(layout) => layout,
        Err(e) => {
            // This is a dead-code (#[allow(dead_code)]) manual debug entry that builds
            // with panic=abort, so the panic below HALTS the machine — restoring CR3 is
            // enough to keep the panic handler sane; freeing the fresh KPTI/user AS is
            // intentionally omitted (no continuation can leak it).
            kernel_core::process::activate_memory_space(saved_cr3, None);
            panic!("Failed to build initial user stack: {:?}", e);
        }
    };

    klog!(Info, "Jumping to Ring 3...");
    klog!(Info, "  Entry: 0x{:x}", load_result.entry);
    klog!(Info, "  Stack: 0x{:x}", stack_layout.rsp);

    // Set TSS RSP0 for syscall return
    arch::set_kernel_stack(arch::default_kernel_stack_top());

    // Jump to user mode - this will not return
    arch::jump_to_usermode(load_result.entry, stack_layout.rsp);
}
