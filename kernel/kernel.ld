ENTRY(_start)

/* Text KASLR: Named constants for readability and to avoid magic numbers.
 * The kernel virtual base is the start of the high-half identity mapping.
 * The kernel text starts at a 1 MiB offset into that mapping, with the
 * physical load address at the matching 1 MiB physical offset.
 *
 * When the kernel is compiled as a static PIE (-C relocation-model=pie),
 * the linker emits .rela.dyn relocations referencing these link-time VAs.
 * The bootloader applies R_X86_64_RELATIVE relocations with kaslr_slide
 * as the load bias, so all absolute addresses point to the slid location. */
KERNEL_VIRT_BASE = 0xffffffff80000000;
KERNEL_PHYS_BASE = 0x100000;
KERNEL_ENTRY_OFFSET = 0x100000;
KERNEL_TEXT_BASE = KERNEL_VIRT_BASE + KERNEL_ENTRY_OFFSET;

SECTIONS {
    /* 虚拟地址从 KERNEL_TEXT_BASE 开始，映射到物理地址 KERNEL_PHYS_BASE */
    . = KERNEL_TEXT_BASE;

    PROVIDE(kernel_start = .);

    .text : AT(KERNEL_PHYS_BASE) {
        PROVIDE(text_start = .);
        *(.text._start)  /* 确保 _start 在最前面 */
        *(.text.kprobe_selftest)  /* 独立于 probe/arch/livepatch 黑名单区间 */
        . = ALIGN(16);
        PROVIDE(__noprobe_text_start = .);
        *(.noprobe.text .noprobe.text.*)
        PROVIDE(__noprobe_text_end = .);
        *(.text .text.*)
        . = ALIGN(4096);  /* 页对齐 */
        PROVIDE(text_end = .);
    } =0xCCCCCCCC

    /* Full KPTI entry-island code: syscall, IRETQ/user-entry, and IDT naked stubs.
     * Kept page-aligned and disjoint from `.text` so user PML4 maps ONLY these
     * R-X supervisor pages and unmaps the rest of kernel `.text`.
     * Do NOT use KEEP() here so --gc-sections continues to strip dormant symbols
     * (e.g. enter_usermode) verified absent by mitigation_check.py. */
    . = ALIGN(4096);
    .kpti.text : AT(KERNEL_PHYS_BASE + (ADDR(.kpti.text) - KERNEL_TEXT_BASE)) {
        PROVIDE(kpti_text_start = .);
        *(.kpti.text .kpti.text.*)
        . = ALIGN(4096);
        PROVIDE(kpti_text_end = .);
    } =0xCCCCCCCC

    . = ALIGN(4096);
    .rodata : AT(KERNEL_PHYS_BASE + (ADDR(.rodata) - KERNEL_TEXT_BASE)) {
        PROVIDE(rodata_start = .);
        *(.rodata .rodata.*)
        /* H-26: Exception table for usercopy fault recovery */
        . = ALIGN(16);
        __ex_table_start = .;
        KEEP(*(.ex_table .ex_table.*))
        __ex_table_end = .;
        . = ALIGN(4096);  /* 页对齐 */
        PROVIDE(rodata_end = .);
    }

    /* Static PIE: keep relocation targets in a writable PT_LOAD until the
     * bootloader has applied .rela.dyn. The kernel seals these pages RO+NX
     * before SMP. Capture all GNU_RELRO-eligible sections before `.kpti.data`
     * and the broad `.data.*` wildcard, preserving ELF section types. */
    . = ALIGN(4096);
    PROVIDE(data_rel_ro_start = .);
    .data.rel.ro : AT(KERNEL_PHYS_BASE + (ADDR(.data.rel.ro) - KERNEL_TEXT_BASE)) ALIGN(4096) {
        *(.data.rel.ro .data.rel.ro.*)
        *(.got .got.plt)
    }
    .init_array : AT(KERNEL_PHYS_BASE + (ADDR(.init_array) - KERNEL_TEXT_BASE)) {
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
        KEEP(*(.init_array))
    }
    .fini_array : AT(KERNEL_PHYS_BASE + (ADDR(.fini_array) - KERNEL_TEXT_BASE)) {
        KEEP(*(SORT_BY_INIT_PRIORITY(.fini_array.*) SORT_BY_INIT_PRIORITY(.dtors.*)))
        KEEP(*(.fini_array))
    }
    .ctors : AT(KERNEL_PHYS_BASE + (ADDR(.ctors) - KERNEL_TEXT_BASE)) {
        KEEP(*(.ctors))
    }
    .dtors : AT(KERNEL_PHYS_BASE + (ADDR(.dtors) - KERNEL_TEXT_BASE)) {
        KEEP(*(.dtors))
    }
    .dynamic : AT(KERNEL_PHYS_BASE + (ADDR(.dynamic) - KERNEL_TEXT_BASE)) {
        *(.dynamic)
    }
    . = ALIGN(4096);
    PROVIDE(data_rel_ro_end = .);

    ASSERT((data_rel_ro_start & 0xFFF) == 0, "data_rel_ro_start must be 4 KiB aligned")
    ASSERT((data_rel_ro_end & 0xFFF) == 0, "data_rel_ro_end must be 4 KiB aligned")
    ASSERT(data_rel_ro_start >= rodata_end, "RELRO must not overlap .rodata")

    /* Full KPTI entry-island initialized data (SYSCALL_PERCPU, PER_CPU_TSS,
     * PER_CPU_GDT, IDT_STORAGE). Placed before `.data` so `*(.data.kpti*)` is
     * captured before `*(.data .data.*)` and starts on its own 4 KiB page. */
    . = ALIGN(4096);
    .kpti.data : AT(KERNEL_PHYS_BASE + (ADDR(.kpti.data) - KERNEL_TEXT_BASE)) {
        PROVIDE(kpti_data_start = .);
        *(.data.kpti .data.kpti.*)
        . = ALIGN(4096);
        PROVIDE(kpti_data_end = .);
    }
    ASSERT(data_rel_ro_end <= kpti_data_start, "RELRO must not overlap .kpti.data")

    . = ALIGN(4096);
    .data : AT(KERNEL_PHYS_BASE + (ADDR(.data) - KERNEL_TEXT_BASE)) {
        PROVIDE(data_start = .);
        *(.data .data.*)
        . = ALIGN(4096);  /* 页对齐 */
        PROVIDE(data_end = .);
    }

    /* Full KPTI entry-island zero-initialized data (KPTI entry stacks, syscall
     * scratch stacks, IST stacks). Placed before `.bss` without (NOLOAD) so
     * LLD keeps it SHT_NOBITS inside the RW PT_LOAD segment (zero ELF bloat). */
    . = ALIGN(4096);
    .kpti.bss : AT(KERNEL_PHYS_BASE + (ADDR(.kpti.bss) - KERNEL_TEXT_BASE)) {
        PROVIDE(kpti_bss_start = .);
        *(.bss.kpti .bss.kpti.*)
        . = ALIGN(4096);
        PROVIDE(kpti_bss_end = .);
    }

    . = ALIGN(4096);
    .bss : AT(KERNEL_PHYS_BASE + (ADDR(.bss) - KERNEL_TEXT_BASE)) {
        PROVIDE(bss_start = .);
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4096);  /* 页对齐 */
        PROVIDE(bss_end = .);
    }

    PROVIDE(kernel_end = .);

    /* PIE Text KASLR: Retain dynamic relocation records (.rela.dyn) in the
     * output ELF so the bootloader can parse and apply R_X86_64_RELATIVE
     * relocations at load time. This section is NOT loaded into memory —
     * it is only read from the ELF file by the bootloader before jumping
     * to the kernel entry point.
     *
     * R119-3 FIX: Use (INFO) output section type to prevent the linker from
     * creating a PT_LOAD program header for this section. Previously, the
     * bare `0` address caused a spurious PT_LOAD at VirtAddr 0x0 which
     * confused external ELF analysis tools. The section header's sh_offset
     * still points to valid data in the ELF file on disk — the bootloader
     * accesses it via section headers (find_section_by_name), not program
     * headers. */
    .rela.dyn 0 (INFO) : {
        KEEP(*(.rela.dyn))
        KEEP(*(.rela.dyn.*))
    }

    /DISCARD/ : {
        *(.eh_frame)
        *(.note.*)
    }
}
