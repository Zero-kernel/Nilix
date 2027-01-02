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
            records[0xFFFFFFFF80100500, "kernel::probed_ok::h0123456789abcdef"].frame_bytes,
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
        with self.assertRaisesRegex(oracle.OracleError, "recursive cycle"):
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

    def test_boot_probe_allowance_is_scoped_to_its_callers(self):
        dis = """
10 <kernel::kernel_main>:
10: call 20
11: ret
20 <net::init>:
20: sub rsp, 0x10000
21: ret
"""
        oracle.analyze_records(oracle.parse_disassembly(dis), require_critical_symbols=False)
        with self.assertRaisesRegex(oracle.OracleError, "unverified boot-only"):
            oracle.analyze_records(oracle.parse_disassembly(dis.replace("kernel_main", "task")),
                                   require_critical_symbols=False)

    def test_duplicate_definitions_keep_their_own_frames_and_edges(self):
        records = oracle.parse_disassembly("""
10 <root>:
10: call 30 <local>
11: ret
20 <local>:
20: sub rsp, 0x10
21: ret
30 <local>:
30: jne 39 <local+0x9>
31: push rbx
32: sub rsp, 0x1000
33: sub rsp, 0x1000
34: add rsp, 0x2000
35: pop rbx
39: ret
""")
        self.assertEqual(records[0x20, "local"].frame_bytes, 24)
        self.assertEqual(records[0x30, "local"].frame_bytes, 0x2010)
        self.assertEqual(records[0x10, "root"].call_targets, ((0x30, "local"),))
        with self.assertRaisesRegex(oracle.OracleError, "bounded call-chain exceeded cap"):
            oracle.analyze_records(records, bounded_chains=(("root", 0x2010, True),),
                                   require_critical_symbols=False)

    def test_branch_join_keeps_largest_depth_and_balanced_loops(self):
        records = oracle.parse_disassembly("""
10 <guarded>:
10: je 20
11: sub rsp, 0x40
12: jmp 30
20: sub rsp, 0x80
30: push rax
31: call rax
32: add rsp, -0x100
33: add rsp, 0x100
34: pop rax
35: jne 30
36: ret
""")
        self.assertEqual(records[0x10, "guarded"].frame_bytes, 8 + 0x80 + 8 + 0x100)
        with self.assertRaisesRegex(oracle.OracleError, "unbounded stack"):
            oracle.parse_disassembly("10 <bad>:\n10: push rax\n11: jne 10")

    def test_guarded_probe_loop_and_remainder(self):
        for setup in ("11: lea r11, [rsp - 0x3000]", "11: mov r11, rsp\n12: sub r11, 0x3000"):
            records = oracle.parse_disassembly(f"""
10 <probe>:
10: je 20
{setup}
13: sub rsp, 0x1000
14: mov qword ptr [rsp], 0x0
15: cmp rsp, r11
16: jne 13
17: sub rsp, 0x400
20: ret
""")
            self.assertEqual(records[0x10, "probe"].frame_bytes, 0x3408)

    def test_dynamic_adjustment_must_be_an_audited_stack_alias(self):
        body = "10: sub rsp, rcx\n11: add rsp, rax\n12: ret\n"
        for name in (
            "arch::interrupts::nmi_stub",
            "arch::interrupts::nmi_stub::h0123456789abcdef",
            "arch::interrupts::machine_check_stub",
        ):
            dis = f"10 <{name}>:\n" + body
            self.assertEqual(oracle.parse_disassembly(dis)[0x10, name].frame_bytes, 8)
            with self.assertRaisesRegex(oracle.OracleError, "unknown RSP"):
                oracle.parse_disassembly(dis.replace("rax", "rbx"))
        with self.assertRaisesRegex(oracle.OracleError, "unknown RSP"):
            oracle.parse_disassembly("10 <regular>:\n" + body)
        for bad_lea in ("lea rsp, [rsp + rax]", "lea rsp, [rsp - rax]", "lea rsp, [rcx]"):
            with self.assertRaisesRegex(oracle.OracleError, "unknown RSP"):
                oracle.parse_disassembly(f"10 <dyn_lea>:\n10: {bad_lea}\n11: ret\n")
        fp_epilogue = oracle.parse_disassembly(
            "10 <fp_fn>:\n10: push rbp\n11: mov rbp, rsp\n12: sub rsp, 0x40\n"
            "13: lea rsp, [rbp - 0x28]\n14: pop rbp\n15: ret\n"
        )
        self.assertEqual(fp_epilogue[0x10, "fp_fn"].frame_bytes, 8 + 8 + 0x40)
        fp_alloc = oracle.parse_disassembly(
            "10 <fp_alloc>:\n10: push rbp\n11: mov rbp, rsp\n"
            "12: lea rsp, [rbp - 0x4000]\n13: pop rbp\n14: ret\n"
        )
        self.assertEqual(fp_alloc[0x10, "fp_alloc"].frame_bytes, 8 + 8 + 0x4000)
        with self.assertRaisesRegex(oracle.OracleError, "unknown RSP"):
            oracle.parse_disassembly("10 <no_fp>:\n10: lea rsp, [rbp - 0x28]\n11: ret\n")
        # Unrecognized RBP write (including secondary-destination xadd) must invalidate fp_depth.
        for clobber in ("sub rbp, 0x4000", "xadd rax, rbp"):
            with self.assertRaisesRegex(oracle.OracleError, "unknown RSP"):
                oracle.parse_disassembly(
                    "10 <rbp_clobber>:\n10: push rbp\n11: mov rbp, rsp\n"
                    f"12: {clobber}\n13: lea rsp, [rbp]\n14: ret\n"
                )
        # CFG join at equal depth with distinct fp_depth must explore both paths.
        fp_join = oracle.parse_disassembly(
            "10 <fp_join>:\n"
            "10: je 20\n"
            "11: push rbp\n"
            "12: mov rbp, rsp\n"
            "13: sub rsp, 0x18\n"
            "14: jmp 30\n"
            "20: sub rsp, 0x18\n"
            "21: push rbp\n"
            "22: mov rbp, rsp\n"
            "30: lea rsp, [rbp - 0x4000]\n"
            "31: ret\n"
        )
        self.assertEqual(fp_join[0x10, "fp_join"].frame_bytes, 8 + 0x20 + 0x4000)
        # `leave` restores fp_depth - 8, preserving prior stack allocations.
        pre_alloc_leave = oracle.parse_disassembly(
            "10 <pre_alloc_leave>:\n"
            "10: sub rsp, 0x100\n"
            "11: push rbp\n"
            "12: mov rbp, rsp\n"
            "13: sub rsp, 0x20\n"
            "14: leave\n"
            "15: sub rsp, 0x80\n"
            "16: add rsp, 0x180\n"
            "17: ret\n"
        )
        self.assertEqual(pre_alloc_leave[0x10, "pre_alloc_leave"].frame_bytes, 8 + 0x100 + 0x80)

    def test_signed_hex_adjustment_and_compact_probe_operands(self):
        records = oracle.parse_disassembly(
            "10 <compact>:   \n10: add rsp,0xffffffffffffffe0\n11: mov r11,rsp\n"
            "12: sub r11,0x3000\n13: sub rsp,0x1000\n14: mov qword ptr [rsp],0\n"
            "15: cmp rsp,r11\n16: jne 13\n17: ret\n"
        )
        self.assertEqual(records[0x10, "compact"].frame_bytes, 8 + 32 + 0x3000)

    def test_even_tiny_reachable_cycles_are_unbounded(self):
        for edge in ("call 20", "jmp 20", "call 30"):
            dis = f"""
10 <root>:
10: call 20
11: ret
20 <a>:
20: {edge}
21: ret
30 <b>:
30: call 20
31: ret
"""
            opts = dict(bounded_chains=(("root", 999999, True),), require_critical_symbols=False)
            with self.assertRaisesRegex(oracle.OracleError, "recursive cycle"):
                oracle.analyze_records(oracle.parse_disassembly(dis), **opts)
            oracle.analyze_records(oracle.parse_disassembly(dis.replace("10: call 20", "10: ret")),
                                   **opts)

    def test_stack_protector_requires_distinct_paired_functions(self):
        def sample(i, guard=True, fail=True):
            return (f"{i:x} <local>:\n10: sub rsp, 0x20\n"
                    + ("11: mov rax, [rip + 5] # 0x1234\n" if guard else "")
                    + ("12: call 0xabcd <__stack_chk_fail>\n" if fail else ""))

        def verify(dis):
            return oracle.verify_stack_protector_disasm(
                dis, guard_addr=0x1234, fail_addr=0xabcd, guard_got_slots=set(), fail_got_slots=set()
            )

        floor = oracle.MIN_PROTECTED_FUNCTIONS
        for dis in (sample(1), sample(1) * floor,
                    "".join(sample(i, i % 2, not i % 2) for i in range(2 * floor))):
            with self.assertRaisesRegex(oracle.OracleError, "stack-protector"):
                verify(dis)
        good = "".join(sample(i) for i in range(floor))
        self.assertEqual(verify(good)["protected_functions"], floor)
        with self.assertRaisesRegex(oracle.OracleError, "stack-protector"):
            verify(good + "".join(sample(i, False, False) for i in range(floor, floor * 5)))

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
