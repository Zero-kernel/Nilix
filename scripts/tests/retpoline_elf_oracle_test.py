#!/usr/bin/env python3
"""Unit tests for scripts/tools/retpoline_elf_oracle.py."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from scripts.tools import retpoline_elf_oracle as oracle


GOOD_TEXT = """
ffffffff80100000 <__llvm_retpoline_r11>:
ffffffff80100000: call 0xffffffff8010000c <__llvm_retpoline_r11+0xc>
ffffffff80100005: pause
ffffffff80100007: lfence
ffffffff8010000a: jmp 0xffffffff80100005 <__llvm_retpoline_r11+0x5>
ffffffff8010000c: mov qword ptr [rsp], r11
ffffffff80100010: ret

ffffffff80100020 <kernel::vfs::dispatch::h0123456789abcdef>:
ffffffff80100020: mov r11, rdi
ffffffff80100023: call 0xffffffff80100000 <__llvm_retpoline_r11>
ffffffff80100028: call 0xffffffff8010d0f0 <mm::with_mgr::<u64, fn::{closure#0}>::{closure#0}>
ffffffff8010002d: ret

ffffffff80100040 <kexec_switch_and_jump>:
ffffffff80100040: cli
ffffffff80100041: jmp rsi

ffffffff80100050 <kexec_relocate_kernel_start>:
ffffffff80100050: mov cr3, rax
ffffffff80100053: jmp r11
"""

GOOD_KPTI = """
ffffffff80200000 <arch::syscall::syscall_entry_stub>:
ffffffff80200000: clac
ffffffff80200003: jmp rcx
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
            3,  # SHT_STRTAB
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
        3,  # ET_DYN
        62,  # EM_X86_64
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


class RetpolineElfOracleTest(unittest.TestCase):
    def test_valid_disassembly_with_allowlisted_sites_passes(self) -> None:
        report = oracle.analyze_instructions({
            ".text": oracle.parse_section_disassembly(".text", GOOD_TEXT),
            ".kpti.text": oracle.parse_section_disassembly(".kpti.text", GOOD_KPTI),
        })
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["verified_thunks"], ["__llvm_retpoline_r11"])
        self.assertEqual(report["thunk_call_sites"], 1)
        self.assertEqual(report["unexpected_indirect"], 0)
        self.assertEqual(sum(report["allowlisted_indirect"].values()), 3)

    def test_rejects_unmitigated_indirect_prefixed_and_sized_branches(self) -> None:
        for bad in (
            "ffffffff80100060: call rax",
            "ffffffff80100060: jmp r10",
            "ffffffff80100060: call qword ptr [rax + 0x10]",
            "ffffffff80100060: jmp qword ptr [rip + 0x100]",
            "ffffffff80100060: notrack jmp rax",
            "ffffffff80100060: addr32 call rax",
            "ffffffff80100060: rex.w jmp r11",
            "ffffffff80100060: callw ax",
            "ffffffff80100060: jmpl eax",
            "ffffffff80100060: ljmp qword ptr [rax]",
        ):
            with self.subTest(bad=bad):
                text = GOOD_TEXT + f"\n{bad}\n"
                with self.assertRaises(oracle.OracleError):
                    oracle.analyze_instructions({
                        ".text": oracle.parse_section_disassembly(".text", text),
                        ".kpti.text": oracle.parse_section_disassembly(".kpti.text", GOOD_KPTI),
                    })

    def test_rejects_corrupted_thunk_variants(self) -> None:
        bad_thunks = {
            "missing_thunk": "ffffffff80100020 <fn>:\nffffffff80100020: ret\n",
            "missing_lfence": GOOD_TEXT.replace("lfence", "nop"),
            "zero_call_sites": GOOD_TEXT.replace(
                "call 0xffffffff80100000 <__llvm_retpoline_r11>", "nop"
            ),
            "forward_capture_jmp": GOOD_TEXT.replace(
                "jmp 0xffffffff80100005", "jmp 0xffffffff80100010"
            ),
            "wrong_call_target": GOOD_TEXT.replace(
                "call 0xffffffff8010000c", "call 0xffffffff80100010"
            ),
            "ret_before_store": """
ffffffff80100000 <__llvm_retpoline_r11>:
ffffffff80100000: call 0xffffffff8010000c <__llvm_retpoline_r11+0xc>
ffffffff80100005: pause
ffffffff80100007: lfence
ffffffff8010000a: jmp 0xffffffff80100005 <__llvm_retpoline_r11+0x5>
ffffffff8010000b: ret
ffffffff8010000c: mov qword ptr [rsp], r11
ffffffff80100020 <kernel::dispatch>:
ffffffff80100020: call 0xffffffff80100000 <__llvm_retpoline_r11>
""",
            "duplicate_thunk_def": GOOD_TEXT
            + """
ffffffff80100100 <__llvm_retpoline_r11>:
ffffffff80100100: call 0xffffffff8010010c <__llvm_retpoline_r11+0xc>
ffffffff80100105: pause
ffffffff80100107: lfence
ffffffff8010010a: jmp 0xffffffff80100105 <__llvm_retpoline_r11+0x5>
ffffffff8010010c: mov qword ptr [rsp], r11
ffffffff80100110: ret
""",
        }
        for name, text in bad_thunks.items():
            with self.subTest(case=name):
                with self.assertRaises(oracle.OracleError):
                    oracle.analyze_instructions({
                        ".text": oracle.parse_section_disassembly(".text", text),
                        ".kpti.text": oracle.parse_section_disassembly(".kpti.text", GOOD_KPTI),
                    })

    def test_rejects_spoofed_and_duplicate_allowlist_symbols(self) -> None:
        spoofed_kpti = """
ffffffff80200000 <arch::syscall::syscall_entry_stub>:
ffffffff80200000: clac
ffffffff80200003: jmp rcx
ffffffff80200010 <evil::syscall_entry_stub>:
ffffffff80200010: jmp rcx
"""
        with self.assertRaises(oracle.OracleError):
            oracle.analyze_instructions({
                ".text": oracle.parse_section_disassembly(".text", GOOD_TEXT),
                ".kpti.text": oracle.parse_section_disassembly(".kpti.text", spoofed_kpti),
            })

        spoofed_kexec = GOOD_TEXT + "\nffffffff80100090 <foo::kexec_switch_and_jump>:\nffffffff80100090: jmp rsi\n"
        with self.assertRaises(oracle.OracleError):
            oracle.analyze_instructions({
                ".text": oracle.parse_section_disassembly(".text", spoofed_kexec),
                ".kpti.text": oracle.parse_section_disassembly(".kpti.text", GOOD_KPTI),
            })

        with self.assertRaises(oracle.OracleError):
            oracle.analyze_instructions({
                ".text": oracle.parse_section_disassembly(".text", GOOD_TEXT),
                ".kpti.text": oracle.parse_section_disassembly(
                    ".kpti.text", GOOD_KPTI + "ffffffff80200005: jmp rcx\n"
                ),
            })

    def test_elf64_exec_section_enumeration_and_duplicate_rejection(self) -> None:
        elf_bytes = build_minimal_elf64([
            (".text", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 16),
            (".kpti.text", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 8),
            (".rodata", 1, 0x2, b"\x00" * 32),
            (".bss", oracle.SHT_NOBITS, oracle.SHF_EXECINSTR | 0x2, b""),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "kernel.elf"
            p.write_bytes(elf_bytes)
            secs = oracle.list_executable_sections(p)
            self.assertEqual([s[0] for s in secs], [".text", ".kpti.text"])

            dup_elf = build_minimal_elf64([
                (".text", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 16),
                (".text", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 16),
            ])
            p_dup = Path(tmp) / "dup.elf"
            p_dup.write_bytes(dup_elf)
            with self.assertRaises(oracle.OracleError):
                oracle.list_executable_sections(p_dup)

            empty_elf = build_minimal_elf64([
                ("", 1, oracle.SHF_EXECINSTR | 0x2, b"\x90" * 16),
            ])
            p_empty = Path(tmp) / "empty.elf"
            p_empty.write_bytes(empty_elf)
            with self.assertRaises(oracle.OracleError):
                oracle.list_executable_sections(p_empty)

    def test_builtin_self_test_succeeds(self) -> None:
        oracle.run_self_test()


if __name__ == "__main__":
    unittest.main()
