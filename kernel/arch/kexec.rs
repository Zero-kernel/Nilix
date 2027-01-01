//! x86-64 `machine_kexec` Identity-Mapped Relocation Trampoline
//!
//! Provides the architecture half of `kernel_core::kexec::machine_kexec`:
//! 1. `kexec_switch_and_jump`: minimal `.text` transition stub mapped at its
//!    live KASLR virtual address inside the kexec PML4; disables interrupts,
//!    loads the kexec identity PML4 into `CR3`, and jumps straight to the
//!    identity-mapped control page.
//! 2. `kexec_relocate_kernel_start .. kexec_relocate_kernel_end`: strictly
//!    position-independent x86-64 machine code copied into the allocated
//!    identity-mapped 4 KiB control page. Switches `RSP` to the top of the
//!    control page, clears `CR4.{PGE, PCIDE, SMEP, SMAP, CET}`, reloads `CR3`
//!    to flush global TLB entries, installs a null IDT and Linux boot GDT,
//!    walks the Linux-compatible indirection list
//!    (`IND_DESTINATION`, `IND_INDIRECTION`, `IND_SOURCE`, `IND_ZERO`,
//!    `IND_DONE`), sanitizes registers and flags, and jumps to the target
//!    kernel's physical entry point.

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".section .text.kexec_switch, \"ax\", @progbits",
    ".balign 16",
    ".globl kexec_switch_and_jump",
    "kexec_switch_and_jump:",
    // System V AMD64 ABI arguments:
    //   rdi = new_cr3 (identity-mapped PML4 physical address, PCID 0)
    //   rsi = control_page_phys (identity VA of copied relocate_kernel)
    //   rdx = indirection_head_phys (identity VA of first indirection page)
    //   rcx = entry_phys (identity VA of target kernel entry point)
    //   r8  = control_stack_top (control_page_phys + 4096)
    //   r9  = boot_params_phys (0 for raw ELF64, 4 KiB zero-page PA for Linux bzImage)
    "cli",
    "mov cr3, rdi",
    "jmp rsi",
    ".globl kexec_switch_and_jump_end",
    "kexec_switch_and_jump_end:",
    ".previous",
);

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".section .text.kexec_relocate, \"ax\", @progbits",
    ".balign 16",
    ".globl kexec_relocate_kernel_start",
    "kexec_relocate_kernel_start:",
    // Entered via `jmp rsi` from `kexec_switch_and_jump` at identity VA
    // `control_page_phys`. All jumps below are short PC-relative so this blob
    // is 100% position-independent when copied to any 4 KiB control page.
    //   rdi = new_cr3
    //   rdx = indirection_head_phys
    //   rcx = entry_phys
    //   r8  = control_stack_top
    //   r9  = boot_params_phys (delivered in rsi on target entry)
    "cli",
    "mov rsp, r8",
    // The first two reserved GDT entries also provide a 10-byte null IDTR.
    // No high-half table (including the old IST stacks) survives the switch.
    "lidt [rip + .Lkexec_gdt]",
    // Preserve Linux x86-64 boot_params physical pointer across relocation.
    "mov r12, r9",
    // Clear CR4.PGE (bit 7), CR4.PCIDE (bit 17), CR4.SMEP (bit 20),
    // CR4.SMAP (bit 21), and CR4.CET (bit 23). CR3 already holds PCID 0
    // (bits 11:0 == 0), so clearing CR4.PCIDE is architecturally safe.
    // Mask: ~((1<<7)|(1<<17)|(1<<20)|(1<<21)|(1<<23)) = ~0xB20080 = -0xB20081.
    "mov rax, cr4",
    "and rax, -0xB20081",
    "mov cr4, rax",
    // Reload CR3 with CR4.PGE=0 to guarantee all global TLB entries are flushed.
    "mov cr3, rdi",
    // Form the 10-byte GDTR on the identity stack. Both LEAs resolve inside
    // the copied blob, without any link-time or KASLR address fixups.
    "lea rax, [rip + .Lkexec_gdt]",
    "sub rsp, 16",
    "mov word ptr [rsp], 31",
    "mov qword ptr [rsp + 2], rax",
    "lgdt [rsp]",
    "add rsp, 16",
    // CET is now off. Reload CS via a 64-bit far return, then DS/ES/SS.
    "push 0x10",
    "lea rax, [rip + .Lkexec_boot_cs]",
    "push rax",
    "retfq",
    ".Lkexec_boot_cs:",
    "mov eax, 0x18",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "xor eax, eax",
    "mov fs, ax",
    "mov gs, ax",
    // Relocation state:
    //   r9  = indirection list pointer (physical == identity VA)
    //   r10 = current destination physical write cursor
    //   r11 = preserved target entry point
    "mov r9, rdx",
    "xor r10d, r10d",
    "mov r11, rcx",
    "cld",
    "1:",
    "mov rax, qword ptr [r9]",
    "add r9, 8",
    // IND_DESTINATION (0x1): set destination physical cursor.
    "test al, 0x01",
    "jz 2f",
    "and rax, -4096",
    "mov r10, rax",
    "jmp 1b",
    "2:",
    // IND_INDIRECTION (0x2): chain to next 4 KiB indirection page.
    "test al, 0x02",
    "jz 3f",
    "and rax, -4096",
    "mov r9, rax",
    "jmp 1b",
    "3:",
    // IND_DONE (0x4): relocation complete.
    "test al, 0x04",
    "jnz 5f",
    // IND_SOURCE (0x8): copy 4 KiB (512 qwords) from staged source frame to r10.
    "test al, 0x08",
    "jz 4f",
    "and rax, -4096",
    "mov rsi, rax",
    "mov rdi, r10",
    "mov ecx, 512",
    "rep movsq",
    "mov r10, rdi",
    "jmp 1b",
    "4:",
    // IND_ZERO (0x10): zero-fill 4 KiB BSS page at r10.
    "test al, 0x10",
    "jz 1b",
    "mov rdi, r10",
    "xor eax, eax",
    "mov ecx, 512",
    "rep stosq",
    "mov r10, rdi",
    "jmp 1b",
    "5:",
    // Clean Linux x86-64 64-bit boot protocol handoff: deliver
    // `rsi = boot_params_phys` (0 for raw ELF64 images), zero all other GPRs
    // except `r11` (target entry point), and jump.
    "mov rsi, r12",
    "xor eax, eax",
    "xor ebx, ebx",
    "xor ecx, ecx",
    "xor edx, edx",
    "xor edi, edi",
    "xor ebp, ebp",
    "xor r8d, r8d",
    "xor r9d, r9d",
    "xor r10d, r10d",
    "xor r12d, r12d",
    "xor r13d, r13d",
    "xor r14d, r14d",
    "xor r15d, r15d",
    // Restore only the architectural fixed bit, after the last flag writer.
    "push 0x2",
    "popfq",
    "jmp r11",
    ".balign 8",
    ".Lkexec_gdt:",
    ".quad 0, 0",
    ".quad 0x00af9b000000ffff", // __BOOT_CS = 0x10, long-mode code, accessed
    ".quad 0x00cf93000000ffff", // __BOOT_DS = 0x18, writable data, accessed
    ".globl kexec_relocate_kernel_end",
    "kexec_relocate_kernel_end:",
    ".previous",
);

#[cfg(target_arch = "x86_64")]
extern "C" {
    static kexec_switch_and_jump: u8;
    static kexec_switch_and_jump_end: u8;
    static kexec_relocate_kernel_start: u8;
    static kexec_relocate_kernel_end: u8;
}

/// Return the position-independent `relocate_kernel` machine-code bytes to be
/// copied into the identity-mapped kexec control page.
pub fn relocate_kernel_code() -> &'static [u8] {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let start = &raw const kexec_relocate_kernel_start;
        let end = &raw const kexec_relocate_kernel_end;
        let len = (end as usize).saturating_sub(start as usize);
        core::slice::from_raw_parts(start, len)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        &[]
    }
}

/// Return the live kernel virtual address range `[start, end)` of the short
/// `kexec_switch_and_jump` transition stub.
pub fn switch_stub_va_range() -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        let start = (&raw const kexec_switch_and_jump) as usize as u64;
        let end = (&raw const kexec_switch_and_jump_end) as usize as u64;
        (start, end)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (0, 0)
    }
}

/// Compute the bitmask of online peer CPUs (excluding `self_cpu`).
#[inline]
pub fn peer_online_mask(self_cpu: usize, online_mask: u64) -> u64 {
    if self_cpu < 64 {
        online_mask & !(1u64 << self_cpu)
    } else {
        online_mask
    }
}

/// Returns `true` iff every bit set in `peer_mask` is also acknowledged in
/// `halted_mask`.
#[inline]
pub fn all_peers_halted(peer_mask: u64, halted_mask: u64) -> bool {
    (halted_mask & peer_mask) == peer_mask
}

/// Stop every online peer CPU and wait for explicit halt acknowledgement in
/// `interrupts::HALTED_CPU_MASK`:
/// 1. Broadcast fixed-vector `IpiType::Panic` and poll for peer acknowledgements.
/// 2. If any peer remains running (e.g. stuck in an `IF = 0` section), publish
///    only the remaining peer bitmask in `KEXEC_HALT_NMI_MASK` (never self) and
///    send unmaskable NMIs to those peers.
/// 3. Return `Ok(())` only once every online peer has confirmed entering its
///    permanent halt loop; otherwise return `Err(())` so the caller refuses
///    relocation and never overwrites a live CPU's code or stack.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
fn stop_other_cpus_and_wait() -> Result<(), ()> {
    use core::sync::atomic::Ordering;

    let self_cpu = cpu_local::current_cpu_id();
    let max = cpu_local::max_cpus().min(64);
    let mut online_mask = 0u64;
    for cpu in 0..max {
        if cpu_local::is_cpu_online(cpu) {
            online_mask |= 1u64 << cpu;
        }
    }
    let peer_mask = peer_online_mask(self_cpu, online_mask);
    if peer_mask == 0 {
        return Ok(());
    }

    // If LAPIC is unavailable while peers are online, fail closed rather than
    // relocating over unquiesced CPUs.
    if !crate::apic::lapic_initialized() {
        return Err(());
    }

    const PHASE_WAIT_ITERS: u32 = 2_000_000;

    // Phase 1: Fixed-vector Panic IPI to every online peer.
    crate::ipi::broadcast_ipi(crate::ipi::IpiType::Panic);
    for _ in 0..PHASE_WAIT_ITERS {
        let halted = crate::interrupts::HALTED_CPU_MASK.load(Ordering::Acquire);
        if all_peers_halted(peer_mask, halted) {
            return Ok(());
        }
        core::hint::spin_loop();
    }

    // Phase 2: Escalate via unmaskable NMI strictly for remaining unhalted peers
    // (never sets `self_cpu` in `KEXEC_HALT_NMI_MASK`).
    let halted_before_nmi = crate::interrupts::HALTED_CPU_MASK.load(Ordering::Acquire);
    let remaining = peer_mask & !halted_before_nmi;
    crate::interrupts::KEXEC_HALT_NMI_MASK.store(remaining, Ordering::Release);
    for cpu in 0..max {
        if (remaining & (1u64 << cpu)) != 0 {
            if let Some(dest_lapic) = cpu_local::lapic_id_for_cpu(cpu) {
                unsafe {
                    crate::apic::send_ipi_raw(dest_lapic, 0, crate::apic::icr_delivery::NMI);
                }
            }
        }
    }
    for _ in 0..PHASE_WAIT_ITERS {
        let halted = crate::interrupts::HALTED_CPU_MASK.load(Ordering::Acquire);
        if all_peers_halted(peer_mask, halted) {
            return Ok(());
        }
        core::hint::spin_loop();
    }

    crate::interrupts::KEXEC_HALT_NMI_MASK.store(0, Ordering::Release);
    Err(())
}

/// Installed before exposing machine_kexec. A missing or still-initializing
/// hook cannot prove DMA has stopped, even if legacy PCI reads all ones.
static PCI_QUIESCE: spin::Once<unsafe fn() -> bool> = spin::Once::new();

/// Register the boot-time PCI owner. The callback must be allocation-free and
/// lock-free even if a halted peer was interrupted inside a config transaction.
pub fn register_pci_quiesce_hook(hook: unsafe fn() -> bool) {
    PCI_QUIESCE.call_once(|| hook);
}

/// # Safety
/// Peers must be stopped and local interrupts disabled. The hook must have
/// been registered by the PCI owner for this terminal handoff.
unsafe fn quiesce_dma(
    pci: Option<unsafe fn() -> bool>,
    shutdown_iommu: impl FnOnce() -> bool,
) -> bool {
    // SAFETY: the coordinator has exclusive PCI config access. Keep VT-d
    // translating unless every bus master has been verified stopped.
    pci.is_some_and(|quiesce| unsafe { quiesce() }) && shutdown_iommu()
}

/// Shared single-coordinator claim across BOTH normal kexec and panic
/// `crash_kexec` handoffs. Once one CPU claims this flag, any concurrent CPU
/// entering `execute_machine_kexec` (e.g. a simultaneous panic on a peer)
/// disables interrupts, marks itself halted in `HALTED_CPU_MASK`, and enters
/// `hlt` so the winning coordinator completes relocation cleanly.
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
static KEXEC_HANDOFF_CLAIMED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Stop peer CPUs with explicit halt acknowledgement, quiesce PCI DMA bus
/// masters, disarm local timers and interrupt controllers, switch to the kexec
/// identity PML4, and jump to the relocation trampoline on the control page.
///
/// Sending permanent Panic/NMI stops (after `pre_handoff` VFS shutdown) is a
/// point of no return: on timeout during normal kexec, this function fail-stops
/// cleanly in `cli; hlt` rather than returning to a partially stopped SMP
/// kernel or relocating over live peers. During `on_crash` (panic context), a
/// timeout returns `EBUSY` with interrupts disabled so `#[panic_handler]` enters
/// its own halt loop without relocating.
pub unsafe fn execute_machine_kexec(
    pml4_phys: u64,
    control_page_phys: u64,
    indirection_head_phys: u64,
    entry_phys: u64,
    boot_params_phys: u64,
    on_crash: bool,
) -> kernel_core::syscall::SyscallError {
    #[cfg(all(target_arch = "x86_64", target_os = "none"))]
    {
        use core::sync::atomic::Ordering;

        // 1. On normal kexec, drain buffered serial output BEFORE disabling
        //    interrupts and claiming the irreversible handoff so we never block
        //    on SERIAL_UART_OWNER owned by an NMI-halted peer.
        if !on_crash {
            drivers::vga_buffer::flush_serial_for_shutdown();
        }

        // 2. Disable interrupts on the executing CPU before coordinating stops.
        x86_64::instructions::interrupts::disable();

        // 3. Serialize the irreversible handoff across both normal and panic
        //    paths. If another CPU already won coordination, acknowledge our
        //    halt immediately so the winner finishes without deadlock.
        if KEXEC_HANDOFF_CLAIMED
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            crate::interrupts::mark_current_cpu_halted();
            loop {
                x86_64::instructions::hlt();
            }
        }

        // 4. Stop all online peer CPUs and wait for explicit halt acks (with
        //    peer-scoped NMI escalation for IF=0 peers). Never acquire any
        //    blocking console/UART lock after this point.
        if stop_other_cpus_and_wait().is_err() {
            if on_crash {
                // Panic path already has IF=0; return without relocating so
                // #[panic_handler] enters its halt loop cleanly.
                return kernel_core::syscall::SyscallError::EBUSY;
            }
            // Normal kexec has already executed VFS shutdown and sent permanent
            // stop IPIs: fail-stop safely without relocating or resuming SMP.
            loop {
                x86_64::instructions::hlt();
            }
        }

        // 5. The kernel links iommu::shutdown under this C symbol. Invoke
        // it only after PCI quiescence, and refuse relocation on either error.
        extern "C" {
            fn nilix_iommu_shutdown() -> bool;
        }
        // SAFETY: all peers have acknowledged halt and local IRQs are off.
        if !unsafe { quiesce_dma(PCI_QUIESCE.get().copied(), || nilix_iommu_shutdown()) } {
            if on_crash {
                return kernel_core::syscall::SyscallError::EBUSY;
            }
            loop {
                x86_64::instructions::hlt();
            }
        }

        // 6. Stop local debug traps and PMIs before losing the kernel IDT.
        // SAFETY: final ring-0 handoff, IF=0, on the owning CPU. No peer
        // can reprogram these registers. LINT1 retains its NMI routing.
        unsafe {
            core::arch::asm!("mov dr7, {}", in(reg) 0u64, options(nostack, preserves_flags));
            crate::pmu::disarm_current_cpu_pmu();
            if crate::apic::lapic_initialized() {
                use crate::apic::{lapic, lapic_write, lvt_bits, stop_lapic_timer};
                stop_lapic_timer();
                for reg in [
                    lapic::LVT_PERF,
                    lapic::LVT_THERMAL,
                    lapic::LVT_ERROR,
                    lapic::LVT_LINT0,
                ] {
                    lapic_write(reg, lvt_bits::MASKED);
                }
            }
        }
        // Mask legacy 8259 PIC IMRs.
        core::arch::asm!(
            "mov al, 0xFF",
            "out 0x21, al",
            "out 0xA1, al",
            out("al") _,
            options(nomem, nostack, preserves_flags)
        );

        // 7. Invoke the transition stub (mapped in both the active kernel CR3
        //    and `pml4_phys`) to switch CR3 and jump to `control_page_phys`.
        let switch_fn: extern "C" fn(u64, u64, u64, u64, u64, u64) -> ! =
            core::mem::transmute(&raw const kexec_switch_and_jump);
        let control_stack_top = control_page_phys + kernel_core::kexec::KEXEC_PAGE_SIZE as u64;
        switch_fn(
            pml4_phys,
            control_page_phys,
            indirection_head_phys,
            entry_phys,
            control_stack_top,
            boot_params_phys,
        )
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
    {
        let _ = (
            pml4_phys,
            control_page_phys,
            indirection_head_phys,
            entry_phys,
            boot_params_phys,
            on_crash,
        );
        kernel_core::syscall::SyscallError::ENOSYS
    }
}

/// Build the `kernel_core::kexec::MachineKexecHooks` descriptor for registration
/// during kernel initialization.
pub fn machine_kexec_hooks() -> kernel_core::kexec::MachineKexecHooks {
    kernel_core::kexec::MachineKexecHooks {
        relocate_code: relocate_kernel_code,
        switch_stub_va_range,
        execute: execute_machine_kexec,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kexec_keeps_translation_until_pci_quiescence_is_verified() {
        // SAFETY: no hardware access, only local test doubles.
        unsafe {
            assert!(!quiesce_dma(None, || panic!("missing PCI hook")));
            assert!(!quiesce_dma(Some(|| false), || panic!("active bus master")));
            assert!(!quiesce_dma(Some(|| true), || false));
            assert!(quiesce_dma(Some(|| true), || true));
        }
    }

    #[test]
    fn kexec_identity_descriptors_selectors_and_final_flags() {
        let code = relocate_kernel_code();
        // Resolve the actual RIP-relative operands as if copied to VA 0.
        let target = |opcode: &[u8]| {
            let disp = code
                .windows(opcode.len())
                .position(|w| w == opcode)
                .unwrap()
                + opcode.len();
            let delta = i32::from_le_bytes(code[disp..disp + 4].try_into().unwrap());
            (disp + 4).checked_add_signed(delta as isize).unwrap()
        };
        let idtr = target(&[0x0f, 0x01, 0x1d]); // lidt [rip + disp32]
        let gdt = target(&[0x48, 0x8d, 0x05]); // lea rax, [rip + disp32]
        assert_eq!(&code[idtr..idtr + 10], &[0; 10]);
        assert_eq!(gdt % 8, 0);
        assert_eq!(&code[gdt..gdt + 16], &[0; 16]);
        assert_eq!(
            &code[gdt + 16..gdt + 24],
            &0x00af9b000000ffffu64.to_le_bytes()
        );
        assert_eq!(
            &code[gdt + 24..gdt + 32],
            &0x00cf93000000ffffu64.to_le_bytes()
        );

        let gdtr = [
            0x66, 0xc7, 0x04, 0x24, 31, 0, // limit
            0x48, 0x89, 0x44, 0x24, 2, // base
            0x0f, 0x01, 0x14, 0x24, // lgdt [rsp]
            0x48, 0x83, 0xc4, 16, // restore stack
            0x6a, 0x10, // push __BOOT_CS
        ];
        let cs = target(&[&gdtr[..], &[0x48, 0x8d, 0x05]].concat());
        assert_eq!(&code[cs - 3..cs], &[0x50, 0x48, 0xcb]); // push rax; retfq
        let reload = [
            0xb8, 0x18, 0, 0, 0, // __BOOT_DS
            0x66, 0x8e, 0xd8, // mov ds, ax
            0x66, 0x8e, 0xc0, // mov es, ax
            0x66, 0x8e, 0xd0, // mov ss, ax
        ];
        assert_eq!(&code[cs..cs + reload.len()], &reload);
        let handoff = [0x6a, 0x02, 0x9d, 0x41, 0xff, 0xe3]; // push 2; popfq; jmp r11
        assert!(code[cs..gdt].windows(handoff.len()).any(|w| w == handoff));
    }

    #[test]
    fn kexec_trampoline_code_fits_control_page_and_switch_stub_is_compact() {
        let code = relocate_kernel_code();
        assert!(
            !code.is_empty(),
            "relocate_kernel trampoline must emit machine code"
        );
        assert!(
            code.len() <= kernel_core::kexec::KEXEC_CONTROL_CODE_MAX,
            "relocate_kernel trampoline ({} bytes) must fit within control-page code budget",
            code.len()
        );
        // Verify trailing indirect jump `jmp r11` (`41 ff e3`) is present.
        assert!(
            code.windows(3).any(|w| w == [0x41, 0xff, 0xe3]),
            "relocate_kernel must end with `jmp r11` (41 ff e3)"
        );
        // Verify `rep movsq` (`f3 48 a5`), `rep stosq` (`f3 48 ab`), and Linux
        // `boot_params` preservation (`mov r12, r9` = `4d 89 cc`, `mov rsi, r12` = `4c 89 e6`).
        assert!(
            code.windows(3).any(|w| w == [0xf3, 0x48, 0xa5]),
            "relocate_kernel must include `rep movsq` (f3 48 a5)"
        );
        assert!(
            code.windows(3).any(|w| w == [0xf3, 0x48, 0xab]),
            "relocate_kernel must include `rep stosq` (f3 48 ab)"
        );
        assert!(
            code.windows(3).any(|w| w == [0x4d, 0x89, 0xcc]),
            "relocate_kernel must preserve boot_params_phys via `mov r12, r9` (4d 89 cc)"
        );
        assert!(
            code.windows(3).any(|w| w == [0x4c, 0x89, 0xe6]),
            "relocate_kernel must load `rsi = boot_params_phys` via `mov rsi, r12` (4c 89 e6)"
        );

        let (sw_start, sw_end) = switch_stub_va_range();
        let sw_len = sw_end.saturating_sub(sw_start);
        assert!(
            sw_len > 0 && sw_len <= 32,
            "kexec_switch_and_jump stub ({} bytes) should remain tiny",
            sw_len
        );

        // Verify peer-CPU halt acknowledgement mask helpers.
        let peers = peer_online_mask(0, 0b1111);
        assert_eq!(peers, 0b1110);
        assert!(!all_peers_halted(peers, 0b0110));
        assert!(all_peers_halted(peers, 0b1110));
        assert!(all_peers_halted(peers, 0b1111));
        assert!(all_peers_halted(peer_online_mask(0, 0b0001), 0));
    }
}
