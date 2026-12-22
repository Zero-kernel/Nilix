#!/usr/bin/env python3
"""Final-ELF Spectre v2 compiler retpoline indirect-branch coverage oracle.

Inspects every executable (SHF_EXECINSTR) section of a linked x86-64 ELF kernel
image via llvm-objdump and proves fail-closed that:
1. Compiler-generated retpoline thunk(s) (__llvm_retpoline_<reg>) are present
   without duplicate definitions and contain the exact capture-speculation
   retpoline gadget (verified instruction order + exact call/jmp target addresses).
2. At least one direct branch outside the thunks targets a verified retpoline
   thunk (proving -Z retpoline lowered indirect branches in the linked kernel).
3. Zero unmitigated indirect branches (call/jmp/lcall/ljmp, including prefixed
   and size-suffixed encodings) exist in any executable section outside the
   audited, strict exact-symbol allowlist.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

TOOLCHAIN = "nightly-2025-12-08"
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EM_X86_64 = 62
SHT_NOBITS = 8
SHF_EXECINSTR = 0x4

SYMBOL_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([a-zA-Z0-9_.]+)(?:\s+(.*?))?\s*$")
DIRECT_TARGET_RE = re.compile(r"^((?:0x)?[0-9a-fA-F]+)(?:\s+<(.+)>)?$")
COMMENT_RE = re.compile(r"\s+#\s.*$")
RUST_HASH_RE = re.compile(r"::h[0-9a-f]{16}$")
RETPOLINE_THUNK_RE = re.compile(r"^__llvm_retpoline_(r[a-z0-9]+|e[a-z0-9]+)$")

X86_PREFIXES = frozenset({
    "addr16",
    "addr32",
    "data16",
    "data32",
    "rex",
    "rex64",
    "rep",
    "repe",
    "repz",
    "repne",
    "repnz",
    "lock",
    "bnd",
    "notrack",
    "xacquire",
    "xrelease",
    "cs",
    "ds",
    "es",
    "fs",
    "gs",
    "ss",
})
BRANCH_BASES = frozenset({"call", "jmp", "lcall", "ljmp"})
DIRECT_ONLY_BASES = frozenset({"call", "jmp"})
SIZED_MNEMONICS = frozenset({"call", "jmp", "lcall", "ljmp", "ret"})

# Audited allowlist of terminal/trampoline indirect jumps in hand-written assembly:
#   (section, exact_symbol, base_mnemonic, normalized_operand) -> (min_count, max_count)
# - syscall_entry_stub (.kpti.text): kernel-origin SYSCALL trap trampoline pinned
#   by mitigation_check.py (cannot use ret/stack in KPTI entry before SWAPGS).
# - kexec_switch_and_jump / kexec_relocate_kernel_start (.text): terminal reboot
#   jumps into the identity-mapped kexec trampoline and newly loaded kernel.
ALLOWLIST: dict[tuple[str, str, str, str], tuple[int, int]] = {
    (".kpti.text", "arch::syscall::syscall_entry_stub", "jmp", "rcx"): (1, 1),
    (".text", "kexec_switch_and_jump", "jmp", "rsi"): (0, 1),
    (".text", "kexec_relocate_kernel_start", "jmp", "r11"): (0, 1),
}


class OracleError(RuntimeError):
    """Raised when the ELF fails retpoline coverage verification."""


@dataclass(frozen=True)
class Instruction:
    section: str
    symbol: str
    symbol_index: int
    address: int
    mnemonic: str
    operands: str

    def base_mnemonic_and_operands(self) -> tuple[str, str]:
        mnem = self.mnemonic.lower()
        ops = self.operands.strip()
        while (mnem in X86_PREFIXES or mnem.startswith("rex.")) and ops:
            parts = ops.split(None, 1)
            mnem = parts[0].lower()
            ops = parts[1].strip() if len(parts) > 1 else ""
        if len(mnem) >= 4 and mnem[-1] in ("w", "l", "q") and mnem[:-1] in SIZED_MNEMONICS:
            mnem = mnem[:-1]
        return mnem, ops


def strip_rust_hash(symbol: str) -> str:
    return RUST_HASH_RE.sub("", symbol)


def strip_comment(operands: str) -> str:
    return COMMENT_RE.sub("", operands).strip()


def normalize_operand(operands: str) -> str:
    clean = strip_comment(operands).lower()
    return re.sub(r"\s+", " ", clean)


def list_executable_sections(elf_path: Path) -> list[tuple[str, int, int]]:
    """Return [(name, sh_addr, sh_size)] for all non-empty SHF_EXECINSTR sections."""
    data = elf_path.read_bytes()
    if len(data) < 64:
        raise OracleError(f"{elf_path}: truncated ELF64 header ({len(data)} bytes)")
    if data[:4] != ELF_MAGIC or data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        raise OracleError(f"{elf_path}: requires a little-endian ELF64 binary")
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != EM_X86_64:
        raise OracleError(f"{elf_path}: expected EM_X86_64 ({EM_X86_64}), got {e_machine}")

    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        raise OracleError(f"{elf_path}: missing ELF section headers")
    table_end = e_shoff + e_shnum * e_shentsize
    if table_end > len(data):
        raise OracleError(f"{elf_path}: ELF section header table extends past EOF")
    if e_shstrndx >= e_shnum:
        raise OracleError(f"{elf_path}: invalid e_shstrndx {e_shstrndx} >= {e_shnum}")

    shstr_off = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, shstr_file_off, shstr_size = struct.unpack_from("<IIQQQQ", data, shstr_off)
    if shstr_file_off + shstr_size > len(data):
        raise OracleError(f"{elf_path}: .shstrtab extends past EOF")
    shstrtab = data[shstr_file_off : shstr_file_off + shstr_size]

    def read_cstr(offset: int) -> str:
        if offset >= len(shstrtab):
            return ""
        end = shstrtab.find(b"\x00", offset)
        if end == -1:
            end = len(shstrtab)
        return shstrtab[offset:end].decode("utf-8", errors="replace")

    sections: list[tuple[str, int, int]] = []
    seen_names: set[str] = set()
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, _sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off
        )
        if (sh_flags & SHF_EXECINSTR) != 0 and sh_type != SHT_NOBITS and sh_size > 0:
            name = read_cstr(sh_name)
            if not name:
                raise OracleError(f"{elf_path}: executable section index {idx} has an empty name")
            if name in seen_names:
                raise OracleError(f"{elf_path}: duplicate executable section name {name!r}")
            seen_names.add(name)
            sections.append((name, sh_addr, sh_size))
    if not sections:
        raise OracleError(f"{elf_path}: no executable (SHF_EXECINSTR) sections found")
    return sections


def resolve_llvm_objdump(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise OracleError(f"explicit --objdump is not executable: {explicit}")
    env_path = os.environ.get("LLVM_OBJDUMP")
    if env_path:
        path = Path(env_path)
        if path.is_file() and os.access(path, os.X_OK):
            return path

    # Prefer the pinned nightly rustup llvm-tools binary for deterministic disassembly.
    try:
        sysroot = subprocess.check_output(
            ["rustc", f"+{TOOLCHAIN}", "--print", "sysroot"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        candidate = Path(sysroot) / "lib/rustlib/x86_64-unknown-linux-gnu/bin/llvm-objdump"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    except (OSError, subprocess.SubprocessError):
        pass

    found = shutil.which("llvm-objdump")
    if found:
        return Path(found)
    raise OracleError("llvm-objdump not found (install llvm-tools-preview or llvm-objdump)")


def parse_section_disassembly(section: str, text: str) -> list[Instruction]:
    instructions: list[Instruction] = []
    current_symbol = "<unknown>"
    symbol_index = 0
    for raw_line in text.splitlines():
        sym_match = SYMBOL_RE.match(raw_line)
        if sym_match:
            current_symbol = sym_match.group(2)
            symbol_index += 1
            continue
        insn_match = INSN_RE.match(raw_line)
        if insn_match:
            addr = int(insn_match.group(1), 16)
            mnem = insn_match.group(2)
            ops = (insn_match.group(3) or "").strip()
            instructions.append(Instruction(section, current_symbol, symbol_index, addr, mnem, ops))
    return instructions


def parse_direct_target_address(ops: str) -> int | None:
    m = DIRECT_TARGET_RE.match(strip_comment(ops))
    if not m:
        return None
    return int(m.group(1), 16)


def verify_retpoline_thunk_body(reg: str, body: list[Instruction]) -> None:
    """Prove a compiler __llvm_retpoline_<reg> thunk implements the exact Spectre v2 gadget."""
    if len(body) < 6:
        raise OracleError(f"__llvm_retpoline_{reg}: truncated thunk ({len(body)} instructions)")
    pairs = [insn.base_mnemonic_and_operands() for insn in body]
    # Every instruction in the thunk must be free of indirect branches.
    for insn, (mnem, ops) in zip(body, pairs):
        if mnem in BRANCH_BASES and not (
            mnem in DIRECT_ONLY_BASES and DIRECT_TARGET_RE.match(strip_comment(ops))
        ):
            raise OracleError(
                f"__llvm_retpoline_{reg}: unexpected indirect branch at 0x{insn.address:x}: "
                f"{insn.mnemonic} {insn.operands}"
            )

    # Locate the canonical gadget sequence in strict order:
    #   call <set_target>          (targets mov qword ptr [rsp], <reg>)
    #   pause (and/or int3)
    #   lfence
    #   jmp <pause>                (loops backward into capture trap)
    #   mov qword ptr [rsp], <reg>
    #   ret
    expected_store = f"qword ptr [rsp], {reg.lower()}"
    call_idx = next((i for i, (m, _) in enumerate(pairs) if m == "call"), None)
    if call_idx is None:
        raise OracleError(f"__llvm_retpoline_{reg}: missing capture `call`")
    pause_idx = next((i for i, (m, _) in enumerate(pairs) if i > call_idx and m == "pause"), None)
    if pause_idx is None:
        raise OracleError(f"__llvm_retpoline_{reg}: missing capture `pause` after `call`")
    lfence_idx = next((i for i, (m, _) in enumerate(pairs) if i > pause_idx and m == "lfence"), None)
    if lfence_idx is None:
        raise OracleError(f"__llvm_retpoline_{reg}: missing capture `lfence` after `pause`")
    jmp_idx = next((i for i, (m, _) in enumerate(pairs) if i > lfence_idx and m == "jmp"), None)
    if jmp_idx is None:
        raise OracleError(f"__llvm_retpoline_{reg}: missing capture loop `jmp` after `lfence`")
    store_idx = next(
        (
            i
            for i, (m, o) in enumerate(pairs)
            if i > jmp_idx and m == "mov" and normalize_operand(o) == expected_store
        ),
        None,
    )
    if store_idx is None:
        raise OracleError(
            f"__llvm_retpoline_{reg}: missing `mov {expected_store}` after capture loop"
        )
    ret_idx = next((i for i, (m, _) in enumerate(pairs) if i > store_idx and m == "ret"), None)
    if ret_idx is None:
        raise OracleError(f"__llvm_retpoline_{reg}: missing `ret` after stack-slot overwrite")

    call_target = parse_direct_target_address(pairs[call_idx][1])
    if call_target != body[store_idx].address:
        raise OracleError(
            f"__llvm_retpoline_{reg}: `call` target {call_target} does not match "
            f"`mov {expected_store}` at 0x{body[store_idx].address:x}"
        )

    jmp_target = parse_direct_target_address(pairs[jmp_idx][1])
    trap_lo = body[call_idx + 1].address
    trap_hi = body[lfence_idx].address
    if jmp_target is None or not (trap_lo <= jmp_target <= trap_hi):
        raise OracleError(
            f"__llvm_retpoline_{reg}: capture `jmp` target {jmp_target} does not loop back "
            f"into [0x{trap_lo:x}, 0x{trap_hi:x}]"
        )


def match_allowlist(
    insn: Instruction,
    base_mnem: str,
    norm_op: str,
    allowlist: dict[tuple[str, str, str, str], tuple[int, int]],
) -> tuple[str, str, str, str] | None:
    clean_sym = strip_rust_hash(insn.symbol)
    key = (insn.section, clean_sym, base_mnem, norm_op)
    if key in allowlist:
        return key
    return None


def analyze_instructions(
    instructions_by_section: dict[str, list[Instruction]],
    allowlist: dict[tuple[str, str, str, str], tuple[int, int]] = ALLOWLIST,
) -> dict:
    if not instructions_by_section:
        raise OracleError("no executable sections supplied")

    # Group thunk instructions by (thunk_name, section, symbol_index) so duplicate
    # definitions cannot be silently concatenated into one combined body.
    thunk_occurrences: dict[str, dict[tuple[str, int], list[Instruction]]] = {}
    for sec, insns in instructions_by_section.items():
        if not insns:
            raise OracleError(f"executable section {sec!r} disassembled to 0 instructions")
        for insn in insns:
            m = RETPOLINE_THUNK_RE.match(strip_rust_hash(insn.symbol))
            if m:
                thunk_occurrences.setdefault(m.group(0), {}).setdefault(
                    (sec, insn.symbol_index), []
                ).append(insn)

    if not thunk_occurrences:
        raise OracleError("no compiler retpoline thunks (__llvm_retpoline_*) found in ELF")

    verified_thunks: list[str] = []
    for thunk_name in sorted(thunk_occurrences):
        defs = thunk_occurrences[thunk_name]
        if len(defs) != 1:
            raise OracleError(
                f"{thunk_name}: expected exactly 1 definition, found {len(defs)}"
            )
        reg = RETPOLINE_THUNK_RE.match(thunk_name).group(1)
        body = next(iter(defs.values()))
        verify_retpoline_thunk_body(reg, body)
        verified_thunks.append(thunk_name)

    verified_thunk_set = set(verified_thunks)
    thunk_call_sites = 0
    allowlist_counts: dict[tuple[str, str, str, str], int] = {k: 0 for k in allowlist}
    unexpected: list[dict] = []

    for sec, insns in instructions_by_section.items():
        for insn in insns:
            base_mnem, ops = insn.base_mnemonic_and_operands()
            if base_mnem not in BRANCH_BASES:
                continue
            op_no_comment = strip_comment(ops)
            direct = (
                DIRECT_TARGET_RE.match(op_no_comment) if base_mnem in DIRECT_ONLY_BASES else None
            )
            if direct:
                target_sym = direct.group(2)
                if target_sym and strip_rust_hash(insn.symbol) not in verified_thunk_set:
                    target_exact = strip_rust_hash(target_sym.strip())
                    if target_exact in verified_thunk_set:
                        thunk_call_sites += 1
                continue

            norm_op = normalize_operand(ops)
            key = match_allowlist(insn, base_mnem, norm_op, allowlist)
            if key is not None:
                allowlist_counts[key] += 1
            else:
                unexpected.append({
                    "section": sec,
                    "symbol": insn.symbol,
                    "address": hex(insn.address),
                    "mnemonic": insn.mnemonic,
                    "operands": insn.operands,
                })

    if thunk_call_sites < 1:
        raise OracleError(
            "retpoline thunks exist in ELF but 0 direct call/jmp sites target them"
        )

    if unexpected:
        sample = "; ".join(
            f"{u['section']}:{u['symbol']}@{u['address']} `{u['mnemonic']} {u['operands']}`"
            for u in unexpected[:10]
        )
        raise OracleError(
            f"found {len(unexpected)} unmitigated indirect branch(es): {sample}"
        )

    for key, (min_c, max_c) in allowlist.items():
        count = allowlist_counts[key]
        if count < min_c or count > max_c:
            raise OracleError(
                f"allowlisted indirect branch {key} observed {count} time(s), "
                f"expected [{min_c}, {max_c}]"
            )

    return {
        "status": "pass",
        "exec_sections": sorted(instructions_by_section.keys()),
        "verified_thunks": verified_thunks,
        "thunk_call_sites": thunk_call_sites,
        "allowlisted_indirect": {
            f"{k[0]}:{k[1]}:{k[2]} {k[3]}": allowlist_counts[k]
            for k in sorted(allowlist)
            if allowlist_counts[k] > 0
        },
        "unexpected_indirect": 0,
    }


def verify_elf(elf_path: Path, objdump: Path) -> dict:
    sections = list_executable_sections(elf_path)
    instructions_by_section: dict[str, list[Instruction]] = {}
    for sec_name, _addr, _size in sections:
        cmd = [
            str(objdump),
            "--disassemble",
            "--demangle",
            "--x86-asm-syntax=intel",
            "--no-show-raw-insn",
            f"--section={sec_name}",
            str(elf_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise OracleError(
                f"llvm-objdump failed on section {sec_name!r} (rc={proc.returncode}): "
                f"{proc.stderr.strip()}"
            )
        instructions_by_section[sec_name] = parse_section_disassembly(sec_name, proc.stdout)
    report = analyze_instructions(instructions_by_section)
    report["elf"] = str(elf_path)
    return report


def run_self_test() -> None:
    good_text = """
ffffffff80100000 <__llvm_retpoline_r11>:
ffffffff80100000: call 0xffffffff8010000c <__llvm_retpoline_r11+0xc>
ffffffff80100005: pause
ffffffff80100007: lfence
ffffffff8010000a: jmp 0xffffffff80100005 <__llvm_retpoline_r11+0x5>
ffffffff8010000c: mov qword ptr [rsp], r11
ffffffff80100010: ret

ffffffff80100020 <kernel::dispatch::h0123456789abcdef>:
ffffffff80100020: mov r11, rax
ffffffff80100023: call 0xffffffff80100000 <__llvm_retpoline_r11>
ffffffff80100028: ret
"""
    good_kpti = """
ffffffff80200000 <arch::syscall::syscall_entry_stub>:
ffffffff80200000: clac
ffffffff80200003: jmp rcx
"""
    res = analyze_instructions({
        ".text": parse_section_disassembly(".text", good_text),
        ".kpti.text": parse_section_disassembly(".kpti.text", good_kpti),
    })
    assert res["status"] == "pass" and res["thunk_call_sites"] == 1

    negatives = [
        ("unmitigated `call rax`", good_text + "\nffffffff80100030: call rax\n", good_kpti),
        (
            "unmitigated memory indirect `jmp`",
            good_text + "\nffffffff80100030: jmp qword ptr [rip + 0x1234]\n",
            good_kpti,
        ),
        ("prefixed `addr32 call rax`", good_text + "\nffffffff80100030: addr32 call rax\n", good_kpti),
        ("missing retpoline thunk", "ffffffff80100020 <kernel::dispatch>:\nffffffff80100020: ret\n", good_kpti),
        ("corrupted thunk (no lfence)", good_text.replace("lfence", "nop"), good_kpti),
        (
            "corrupted thunk (forward capture jmp)",
            good_text.replace("jmp 0xffffffff80100005", "jmp 0xffffffff80100010"),
            good_kpti,
        ),
        (
            "duplicate allowlisted jmp",
            good_text,
            good_kpti + "ffffffff80200005: jmp rcx\n",
        ),
    ]
    for label, text_src, kpti_src in negatives:
        try:
            analyze_instructions({
                ".text": parse_section_disassembly(".text", text_src),
                ".kpti.text": parse_section_disassembly(".kpti.text", kpti_src),
            })
            raise AssertionError(f"{label} was not rejected")
        except OracleError:
            pass

    print("RETPOLINE-ORACLE SELF-TEST PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_elf", nargs="?", type=Path, help="Path to linked x86-64 kernel ELF")
    parser.add_argument("--objdump", default=None, help="Explicit path to llvm-objdump")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--self-test", action="store_true", help="Run built-in oracle self-tests")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        if not args.kernel_elf:
            return 0

    if not args.kernel_elf:
        parser.error("kernel_elf is required unless --self-test is used")

    try:
        objdump = resolve_llvm_objdump(args.objdump)
        report = verify_elf(args.kernel_elf.resolve(), objdump)
    except (OracleError, OSError) as err:
        print(f"RETPOLINE-ORACLE FAIL: {err}", file=sys.stderr)
        return 1

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"RETPOLINE-ORACLE PASS elf={report['elf']} "
        f"exec_sections={len(report['exec_sections'])} "
        f"thunks={','.join(report['verified_thunks'])} "
        f"thunk_call_sites={report['thunk_call_sites']} "
        f"allowlisted_indirect={sum(report['allowlisted_indirect'].values())} "
        f"unexpected_indirect=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
