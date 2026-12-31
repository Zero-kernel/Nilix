#!/usr/bin/env python3
"""Unit tests for scripts/tools/stack_frame_elf_oracle.py."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from scripts.tools import stack_frame_elf_oracle as oracle


BASE_DIS = """
ffffffff80100000 <arch::interrupts::serial_write_str>:
ffffffff80100000: push rbx
ffffffff80100001: sub rsp, 0x20
ffffffff80100005: ret

ffffffff80100020 <arch::interrupts::double_fault_handler>:
ffffffff80100020: sub rsp, 0x40
ffffffff80100024: call 0xffffffff80100000 <arch::interrupts::serial_write_str>
ffffffff80100029: hlt

ffffffff80100040 <arch::interrupts::page_fault_handler>:
ffffffff80100040: sub rsp, 0x600
ffffffff80100047: ret

ffffffff80100060 <arch::interrupts::timer_irq_exit_user>:
ffffffff80100060: sub rsp, 0x580
ffffffff80100067: ret

ffffffff80100080 <kernel_core::syscall::syscall_dispatcher_full>:
ffffffff80100080: sub rsp, 0xd80
ffffffff80100087: ret

ffffffff801000a0 <kernel_core::evdev::drain_pending_pointer_state_locked>:
ffffffff801000a0: push rbp
ffffffff801000a1: push rbx
ffffffff801000a2: sub rsp, 0x100
ffffffff801000a9: ret

ffffffff801000c0 <kernel_core::evdev::push_mouse_packet_for_source_irq>:
ffffffff801000c0: push rbx
ffffffff801000c1: sub rsp, 0x50
ffffffff801000c5: call 0xffffffff801000a0 <kernel_core::evdev::drain_pending_pointer_state_locked>
ffffffff801000ca: ret

ffffffff801000e0 <kernel_core::epoll::detach_matching_watches_in_instance>:
ffffffff801000e0: sub rsp, 0x500
ffffffff801000e7: ret

ffffffff80100100 <<kernel_core::fuse_channel::FuseChannel>::abort>:
ffffffff80100100: sub rsp, 0x700
ffffffff80100107: ret

ffffffff80100120 <net::stack::drain_paced_tx_queue>:
ffffffff80100120: sub rsp, 0xf00
ffffffff80100127: ret

ffffffff80100140 <kernel_core::syscall::uring_security::check_async_polls>:
ffffffff80100140: sub rsp, 0x2c0
ffffffff80100147: ret

ffffffff80100160 <kernel_core::syscall::uring_security::check_async_multishot_ops>:
ffffffff80100160: sub rsp, 0x400
ffffffff80100167: ret

ffffffff80100180 <kernel_core::syscall::uring_security::cancel_async_reqs_with_credit_at>:
ffffffff80100180: sub rsp, 0xb00
ffffffff80100187: ret

ffffffff801001a0 <kernel_core::syscall::uring_security::execute_io_uring_sqe>:
ffffffff801001a0: sub rsp, 0x280
ffffffff801001a7: ret

ffffffff801001c0 <kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<true>>:
ffffffff801001c0: sub rsp, 0x3c0
ffffffff801001c7: ret

ffffffff801001e0 <kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<false>>:
ffffffff801001e0: sub rsp, 0x360
ffffffff801001e7: call 0xffffffff801001a0 <kernel_core::syscall::uring_security::execute_io_uring_sqe>
ffffffff801001ec: ret

ffffffff80100200 <kernel_core::syscall::socket::sys_sendto_resolved>:
ffffffff80100200: sub rsp, 0x800
ffffffff80100207: ret

ffffffff80100220 <kernel_core::syscall::fs::sys_splice_resolved>:
ffffffff80100220: sub rsp, 0xe00
ffffffff80100227: ret

ffffffff80100240 <kernel_core::unix_socket::begin_unix_recv>:
ffffffff80100240: sub rsp, 0x200
ffffffff80100247: ret

ffffffff80100260 <audit::drain_all_per_cpu_with_token_until_cutoff>:
ffffffff80100260: sub rsp, 0x3d0
ffffffff80100267: ret

ffffffff80100280 <kernel_core::scheduler_hook::reschedule_if_needed_inner>:
ffffffff80100280: sub rsp, 0x320
ffffffff80100287: ret

ffffffff801002a0 <kernel_core::pid_namespace::assign_pid_chain_with_requested>:
ffffffff801002a0: sub rsp, 0xa0
ffffffff801002a7: ret

ffffffff801002c0 <kernel_core::pid_namespace::assign_pid_chain_slow>:
ffffffff801002c0: sub rsp, 0x700
ffffffff801002c7: ret

ffffffff801002e0 <kernel_core::pid_namespace::detach_pid_chain>:
ffffffff801002e0: sub rsp, 0x100
ffffffff801002e7: ret

ffffffff80100300 <kernel_core::fork::copy_page_table_cow_with_shared_and_pool>:
ffffffff80100300: sub rsp, 0xa00
ffffffff80100307: ret

ffffffff80100320 <<vfs::ext2::Ext2Inode>::write_buffered_mutation_inner>:
ffffffff80100320: sub rsp, 0x1200
ffffffff80100327: ret

ffffffff80100340 <<vfs::ext2::Ext2Inode>::write_mutation_inner>:
ffffffff80100340: sub rsp, 0x280
ffffffff80100347: ret

ffffffff80100360 <<vfs::ext2::Ext2Fs>::commit_metadata_transaction_inner>:
ffffffff80100360: sub rsp, 0x700
ffffffff80100367: ret

ffffffff80100380 <<vfs::ext2::Ext2Fs>::create_regular>:
ffffffff80100380: sub rsp, 0x720
ffffffff80100387: ret

ffffffff801003a0 <<vfs::manager::Vfs>::open_at_prepared_with_stat>:
ffffffff801003a0: sub rsp, 0x3a0
ffffffff801003a7: ret

ffffffff801003c0 <<vfs::manager::Vfs>::try_open_existing_fast_path>:
ffffffff801003c0: sub rsp, 0x370
ffffffff801003c7: ret

ffffffff801003e0 <<vfs::manager::Vfs>::open_at_slow_path>:
ffffffff801003e0: sub rsp, 0x4a0
ffffffff801003e7: ret

ffffffff80100400 <<vfs::manager::Vfs>::open_slow_create_targeted>:
ffffffff80100400: sub rsp, 0x620
ffffffff80100407: ret

ffffffff80100420 <<vfs::manager::Vfs>::open_slow_create_userspace_blocking>:
ffffffff80100420: sub rsp, 0x7c0
ffffffff80100427: ret

ffffffff80100440 <<vfs::manager::Vfs>::finish_open_resolved>:
ffffffff80100440: sub rsp, 0x920
ffffffff80100447: ret
"""


def build_minimal_elf64(sections: list[tuple[str, int, int, bytes]]) -> bytes:
    """Build a minimal little-endian ELF64 image with the given sections."""
    shstr = bytearray(b"\x00")
    name_offsets = []
    for name, _, _, _ in sections:
        name_offsets.append(len(shstr))
        shstr.extend(name.encode("utf-8") + b"\x00")
    shstr_name_off = len(shstr)
    shstr.extend(b".shstrtab\x00")

    body = bytearray(64)
    shdrs = [b"\x00" * 64]
    for (_name, sh_type, sh_flags, content), name_off in zip(sections, name_offsets):
        file_off = len(body)
        body.extend(content)
        shdrs.append(
            struct.pack(
                "<IIQQQQIIQQ",
                name_off,
                sh_type,
                sh_flags,
                0xFFFFFFFF80100000,
                file_off,
                len(content),
                0,
                0,
                16,
                0,
            )
        )

    shstr_file_off = len(body)
    body.extend(shstr)
    shdrs.append(
        struct.pack(
            "<IIQQQQIIQQ",
            shstr_name_off,
            3,
            0,
            0,
            shstr_file_off,
            len(shstr),
            0,
            0,
            1,
            0,
        )
    )

    e_shoff = len(body)
    for sh in shdrs:
        body.extend(sh)

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        e_ident,
        3,
        62,
        1,
        0xFFFFFFFF80100000,
        0,
        e_shoff,
        0,
        64,
        0,
        0,
        64,
        len(shdrs),
        len(shdrs) - 1,
    )
    body[:64] = ehdr
    return bytes(body)


class StackFrameElfOracleTest(unittest.TestCase):
    def test_valid_disassembly_with_all_required_symbols_passes(self) -> None:
        records = oracle.parse_disassembly(BASE_DIS)
        report = oracle.analyze_records(records, require_critical_symbols=True)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(
            report["bounded_chains"]["arch::interrupts::double_fault_handler"]["chain_bytes"],
            (8 + 0x40) + (8 + 8 + 0x20),
        )
        self.assertEqual(
            report["bounded_chains"]["kernel_core::evdev::push_mouse_packet_for_source_irq"][
                "chain_bytes"
            ],
            (8 + 8 + 0x50) + (8 + 16 + 0x100),
        )

    def test_sums_unrolled_inline_stack_probes_and_rejects_oversized_frame(self) -> None:
        ok_probe = (
            BASE_DIS
            + """
ffffffff80100500 <kernel::probed_ok::h0123456789abcdef>:
ffffffff80100500: push rbp
ffffffff80100501: push rbx
ffffffff80100502: sub rsp, 0x1000
ffffffff80100509: mov qword ptr [rsp], 0x0
ffffffff80100511: sub rsp, 0x1000
ffffffff80100518: mov qword ptr [rsp], 0x0
ffffffff80100520: sub rsp, 0x400
ffffffff80100527: ret
"""
        )
        records = oracle.parse_disassembly(ok_probe)
        self.assertEqual(
            records["kernel::probed_ok::h0123456789abcdef"].frame_bytes,
            8 + 16 + 0x2400,
        )
        report = oracle.analyze_records(records, require_critical_symbols=True)
        self.assertEqual(report["status"], "pass")

        bad_probe = (
            BASE_DIS
            + """
ffffffff80100600 <kernel::probed_too_big>:
ffffffff80100600: sub rsp, 0x1000
ffffffff80100607: mov qword ptr [rsp], 0x0
ffffffff8010060f: sub rsp, 0x1000
ffffffff80100616: mov qword ptr [rsp], 0x0
ffffffff8010061e: sub rsp, 0x1000
ffffffff80100625: mov qword ptr [rsp], 0x0
ffffffff8010062d: sub rsp, 0x500
ffffffff80100634: ret
"""
        )
        with self.assertRaisesRegex(oracle.OracleError, "runtime frame exceeded global cap"):
            oracle.analyze_records(oracle.parse_disassembly(bad_probe), require_critical_symbols=True)

    def test_detects_add_rsp_negative_enter_and_lea_probe_loop(self) -> None:
        dis = (
            BASE_DIS
            + """
ffffffff80100700 <kernel::add_neg>:
ffffffff80100700: add rsp, -0x3800
ffffffff80100707: ret
"""
        )
        with self.assertRaisesRegex(oracle.OracleError, "runtime frame exceeded global cap"):
            oracle.analyze_records(oracle.parse_disassembly(dis), require_critical_symbols=True)

        dis_lea = (
            BASE_DIS
            + """
ffffffff80100720 <kernel::lea_probe>:
ffffffff80100720: lea r11, [rsp - 0x4000]
ffffffff80100728: sub rsp, 0x1000
ffffffff8010072f: cmp rsp, r11
ffffffff80100732: jne 0xffffffff80100728 <kernel::lea_probe+0x8>
ffffffff80100734: ret
"""
        )
        with self.assertRaisesRegex(oracle.OracleError, "runtime frame exceeded global cap"):
            oracle.analyze_records(
                oracle.parse_disassembly(dis_lea), require_critical_symbols=True
            )

        dis_enter = (
            BASE_DIS
            + """
ffffffff80100740 <kernel::enter_frame>:
ffffffff80100740: enter 0x3600, 0x0
ffffffff80100744: leave
ffffffff80100745: ret
"""
        )
        with self.assertRaisesRegex(oracle.OracleError, "runtime frame exceeded global cap"):
            oracle.analyze_records(
                oracle.parse_disassembly(dis_enter), require_critical_symbols=True
            )

    def test_boot_only_allowlist_permits_within_cap_and_rejects_growth(self) -> None:
        boot_ok = (
            BASE_DIS
            + """
ffffffff80100800 <<iommu::vtd::PendingFaultQueue>::try_new>:
ffffffff80100800: sub rsp, 0x4400
ffffffff80100807: ret
"""
        )
        report = oracle.analyze_records(
            oracle.parse_disassembly(boot_ok), require_critical_symbols=True
        )
        self.assertEqual(
            report["boot_allowlist_observed"]["<iommu::vtd::PendingFaultQueue>::try_new"],
            8 + 0x4400,
        )

        boot_bad = boot_ok.replace("sub rsp, 0x4400", "sub rsp, 0x5100")
        with self.assertRaisesRegex(oracle.OracleError, "boot-only frame exceeded cap"):
            oracle.analyze_records(
                oracle.parse_disassembly(boot_bad), require_critical_symbols=True
            )

    def test_rejects_critical_symbol_regression_and_missing_required_symbol(self) -> None:
        regressed = BASE_DIS.replace(
            "ffffffff801000e0: sub rsp, 0x500", "ffffffff801000e0: sub rsp, 0xb00"
        )
        with self.assertRaisesRegex(oracle.OracleError, "critical symbol frame exceeded cap"):
            oracle.analyze_records(
                oracle.parse_disassembly(regressed), require_critical_symbols=True
            )

        missing = BASE_DIS.replace(
            "kernel_core::unix_socket::begin_unix_recv",
            "kernel_core::unix_socket::renamed_recv",
        )
        with self.assertRaisesRegex(oracle.OracleError, "required critical symbol missing"):
            oracle.analyze_records(oracle.parse_disassembly(missing), require_critical_symbols=True)

    def test_rejects_forbidden_inline_edges_including_generic_demangled_symbols(self) -> None:
        bad_async = BASE_DIS.replace(
            "ffffffff801001c7: ret",
            "ffffffff801001c7: call 0xffffffff801001a0 "
            "<kernel_core::syscall::uring_security::execute_io_uring_sqe>\n"
            "ffffffff801001cc: ret",
        )
        with self.assertRaisesRegex(oracle.OracleError, "forbidden direct call edge"):
            oracle.analyze_records(
                oracle.parse_disassembly(bad_async), require_critical_symbols=True
            )

        bad_resched = BASE_DIS.replace(
            "ffffffff80100287: ret",
            "ffffffff80100287: jmp 0xffffffff80100140 "
            "<kernel_core::syscall::uring_security::check_async_polls>\n",
        )
        with self.assertRaisesRegex(oracle.OracleError, "forbidden direct call edge"):
            oracle.analyze_records(
                oracle.parse_disassembly(bad_resched), require_critical_symbols=True
            )

    def test_handles_tail_calls_cycles_and_bounded_chain_overflow(self) -> None:
        # Mutual recursion inside evdev IRQ helper terminates deterministically
        # and catches chain overflow (> 8192 B).
        cyclic_dis = (
            BASE_DIS
            + """
ffffffff80100900 <<kernel_core::evdev::Helper<u64>>::step_a>:
ffffffff80100900: sub rsp, 0x1200
ffffffff80100907: call 0xffffffff80100920 <<kernel_core::evdev::Helper<u64>>::step_b>
ffffffff8010090c: ret

ffffffff80100920 <<kernel_core::evdev::Helper<u64>>::step_b>:
ffffffff80100920: sub rsp, 0x1200
ffffffff80100927: call 0xffffffff80100900 <<kernel_core::evdev::Helper<u64>>::step_a>
ffffffff8010092c: ret
"""
        ).replace(
            "ffffffff801000a9: ret",
            "ffffffff801000a9: call 0xffffffff80100900 <<kernel_core::evdev::Helper<u64>>::step_a>\n"
            "ffffffff801000ae: ret",
        )
        with self.assertRaisesRegex(oracle.OracleError, "bounded call-chain exceeded cap"):
            oracle.analyze_records(
                oracle.parse_disassembly(cyclic_dis), require_critical_symbols=True
            )

        # Tail call (`jmp`) replaces caller's frame instead of stacking it.
        tail_dis = (
            BASE_DIS
            + """
ffffffff80100a00 <arch::interrupts::df_tail_helper>:
ffffffff80100a00: sub rsp, 0x800
ffffffff80100a07: ret
"""
        ).replace(
            "ffffffff80100024: call 0xffffffff80100000 <arch::interrupts::serial_write_str>",
            "ffffffff80100024: jmp 0xffffffff80100a00 <arch::interrupts::df_tail_helper>",
        )
        report = oracle.analyze_records(
            oracle.parse_disassembly(tail_dis), require_critical_symbols=True
        )
        self.assertEqual(
            report["bounded_chains"]["arch::interrupts::double_fault_handler"]["chain_bytes"],
            8 + 0x800,
        )

    def test_elf64_exec_section_enumeration(self) -> None:
        elf_bytes = build_minimal_elf64([
            (".text", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 16),
            (".kpti.text", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 8),
            (".rodata", 1, 0x2, b"\x00" * 32),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "kernel.elf"
            p.write_bytes(elf_bytes)
            secs = oracle.list_executable_sections(p)
            self.assertEqual([s[0] for s in secs], [".text", ".kpti.text"])

    def test_builtin_self_test_succeeds(self) -> None:
        oracle.run_self_test()


if __name__ == "__main__":
    unittest.main()
