#!/usr/bin/env python3
"""Final-ELF kernel stack-frame and critical call-graph budget oracle.

Inspects every executable (SHF_EXECINSTR) section of a linked x86-64 ELF kernel
image via llvm-objdump and proves fail-closed that:
1. Every runtime kernel function stays within MAX_RUNTIME_FRAME_BYTES (13 KiB),
   accounting for callee-saved prologue pushes, unrolled inline stack probes
   (`sub rsp, 0x1000; ...`), `add rsp, -imm`, `enter`, and probed `lea [rsp-N]`.
2. Strictly audited boot-only functions (running once on the 64 KiB BSP stack)
   stay within their individual upper caps and can never grow silently.
3. Critical hot-path, syscall, HARDIRQ, and `#DF` IST symbols stay within tight
   per-symbol frame budgets so fat-LTO inlining cannot silently reintroduce
   multi-kilobyte frames on 32 KiB task stacks (`KSTACK_PAGES = 8`) or 28 KiB
   HARDIRQ stacks.
4. Forbidden bare-metal inline recursion/completion edges remain severed
   (e.g. `reschedule_if_needed_inner` never calls `io_uring` completion drains
   inline; async completion `submit_sqe_batch_inner_impl::<true>` never calls
   `execute_io_uring_sqe`).
5. Bounded leaf/IST entry points (`evdev` HARDIRQ and `double_fault_handler`)
   remain within strict full call-chain budgets.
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
import tempfile

TOOLCHAIN = "nightly-2025-12-08"
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EM_X86_64 = 62
SHT_SYMTAB = 2
SHT_RELA = 4
SHT_NOBITS = 8
SHN_UNDEF = 0
SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
STT_NOTYPE = 0
STT_OBJECT = 1
STT_FUNC = 2
R_X86_64_RELATIVE = 8

# Global runtime single-function frame cap (bytes). Nilix per-task kernel
# stacks are fixed 32 KiB (`KSTACK_PAGES = 8`) with an unmapped 4 KiB guard
# page, and HARDIRQ stacks are 28 KiB usable.
MAX_RUNTIME_FRAME_BYTES = 13 * 1024  # 13,312 B

# Strictly audited boot-only functions executing exclusively on the 64 KiB BSP
# boot stack before Ring-3 tasks run. Maps cleaned symbol -> tight upper cap.
BOOT_ONLY_FRAME_ALLOWLIST: dict[str, int] = {
    (
        "<spin::once::Once<mm::page_cache::GlobalPageCache>>::try_call_once_slow::"
        "<<spin::once::Once<mm::page_cache::GlobalPageCache>>::call_once<"
        "<mm::page_cache::PAGE_CACHE as core::ops::deref::Deref>::deref::"
        "__static_ref_initialize>::{closure#0}, core::convert::Infallible>"
    ): 34 * 1024,
    "<net::socket::SocketTable>::run_per_ns_budget_self_test": 24 * 1024,
    "<iommu::vtd::PendingFaultQueue>::try_new": 20 * 1024,
    "kernel::integration_test::run_all_tests": 16 * 1024,
}

# Tight single-frame caps for critical syscall/IRQ/IST/hot-path symbols so
# cross-crate fat-LTO inlining cannot quietly regress fixed stack budgets.
# Tuple format: (cleaned_symbol, max_frame_bytes, required_in_elf).
CRITICAL_SYMBOL_FRAME_CAPS: tuple[tuple[str, int, bool], ...] = (
    ("arch::interrupts::double_fault_handler", 2048, True),
    ("arch::interrupts::page_fault_handler", 3072, True),
    ("arch::interrupts::timer_irq_exit_user", 3072, True),
    ("kernel_core::syscall::syscall_dispatcher_full", 4608, True),
    ("kernel_core::evdev::push_mouse_packet_for_source_irq", 1024, True),
    ("kernel_core::evdev::drain_pending_pointer_state_locked", 1536, True),
    ("kernel_core::epoll::detach_matching_watches_in_instance", 2560, True),
    ("<kernel_core::fuse_channel::FuseChannel>::abort", 3072, True),
    ("net::stack::drain_paced_tx_queue", 5632, True),
    ("kernel_core::syscall::uring_security::check_async_polls", 2048, True),
    ("kernel_core::syscall::uring_security::check_async_multishot_ops", 2560, True),
    ("kernel_core::syscall::uring_security::cancel_async_reqs_with_credit_at", 4096, True),
    ("kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<true>", 2048, True),
    ("kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<false>", 2048, True),
    ("kernel_core::syscall::socket::sys_sendto_resolved", 3072, True),
    ("kernel_core::syscall::fs::sys_splice_resolved", 5120, True),
    ("kernel_core::unix_socket::begin_unix_recv", 2048, True),
    ("audit::drain_all_per_cpu_with_token_until_cutoff", 2048, True),
    ("kernel_core::pid_namespace::assign_pid_chain_with_requested", 1024, True),
    ("kernel_core::pid_namespace::assign_pid_chain_slow", 3072, True),
    ("kernel_core::pid_namespace::detach_pid_chain", 1024, True),
    ("kernel_core::fork::copy_page_table_cow_with_shared_and_pool", 4096, True),
    ("<vfs::ext2::Ext2Inode>::write_buffered_mutation_inner", 5632, True),
    ("<vfs::ext2::Ext2Inode>::write_mutation_inner", 2048, True),
    ("<vfs::ext2::Ext2Fs>::commit_metadata_transaction_inner", 3072, True),
    ("<vfs::ext2::Ext2Fs>::create_regular", 3072, True),
    ("<vfs::manager::Vfs>::open_at_prepared_with_stat", 2048, True),
    ("<vfs::manager::Vfs>::try_open_existing_fast_path", 2048, True),
    ("<vfs::manager::Vfs>::open_at_slow_path", 2560, True),
    ("<vfs::manager::Vfs>::open_slow_create_targeted", 3072, True),
    ("<vfs::manager::Vfs>::open_slow_create_userspace_blocking", 3584, True),
    ("<vfs::manager::Vfs>::finish_open_resolved", 3584, True),
)

# Forbidden direct call / tail-jump edges that previously caused catastrophic
# kernel stack amplification across unrelated subsystems.
FORBIDDEN_CALL_EDGES: tuple[tuple[str, str], ...] = (
    (
        "kernel_core::scheduler_hook::reschedule_if_needed_inner",
        "kernel_core::syscall::uring_security::drain_deferred_uring_perf_wakes_process_ctx",
    ),
    (
        "kernel_core::scheduler_hook::reschedule_if_needed_inner",
        "kernel_core::syscall::uring_security::drain_deferred_uring_enomem_retries_once",
    ),
    (
        "kernel_core::scheduler_hook::reschedule_if_needed_inner",
        "kernel_core::syscall::uring_security::check_async_polls",
    ),
    (
        "kernel_core::scheduler_hook::reschedule_if_needed_inner",
        "kernel_core::syscall::uring_security::drain_ring_completions",
    ),
    (
        "kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<true>",
        "kernel_core::syscall::uring_security::execute_io_uring_sqe",
    ),
)

# Bounded leaf / IST / HARDIRQ full call-chain budgets (address-resolved,
# excluding non-returning panic/unwind sinks and once-at-boot lazy_static init).
# Tuple format: (cleaned_symbol, max_chain_bytes, required_in_elf).
BOUNDED_CHAIN_CAPS: tuple[tuple[str, int, bool], ...] = (
    ("arch::interrupts::double_fault_handler", 4096, True),
    ("kernel_core::evdev::push_mouse_packet_for_source_irq", 8192, True),
    ("kernel_core::evdev::push_tablet_packet_for_source_irq", 8192, False),
    ("kernel_core::evdev::disconnect_mouse_slot_irq", 8192, False),
)

SYMBOL_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([a-zA-Z0-9_.]+)(?:\s+(.*?))?\s*$")
SUB_RSP_RE = re.compile(r"^rsp,\s*(0x[0-9a-fA-F]+|\d+)$", re.IGNORECASE)
ADD_RSP_NEG_RE = re.compile(r"^rsp,\s*-(0x[0-9a-fA-F]+|\d+)$", re.IGNORECASE)
LEA_RSP_NEG_RE = re.compile(
    r"^[a-z0-9]+,\s*\[rsp\s*-\s*(0x[0-9a-fA-F]+|\d+)\]$", re.IGNORECASE
)
ENTER_RE = re.compile(r"^(0x[0-9a-fA-F]+|\d+)\s*,", re.IGNORECASE)
DIRECT_ADDR_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]+)(?:\s+<.+>)?$")
RUST_HASH_RE = re.compile(r"::h[0-9a-f]{16}$")


class OracleError(RuntimeError):
    """Raised when the ELF fails stack-frame or call-graph verification."""


@dataclass
class FunctionRecord:
    raw_name: str
    clean_name: str
    frame_bytes: int
    prologue_pushes: int
    prologue_sub_bytes: int
    max_body_sub_bytes: int
    call_targets: tuple[str, ...]
    tail_targets: tuple[str, ...]


def strip_rust_hash(symbol: str) -> str:
    return RUST_HASH_RE.sub("", symbol)


def is_excluded_cold_sink(clean_name: str) -> bool:
    return (
        clean_name.startswith("core::panicking::")
        or clean_name.startswith("alloc::raw_vec::")
        or clean_name == "__rustc::rust_begin_unwind"
        or "::slice_index_fail" in clean_name
        or (clean_name.startswith("<spin::once::Once<") and "try_call_once_slow" in clean_name)
    )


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


def parse_disassembly(text: str) -> dict[str, FunctionRecord]:
    """Parse llvm-objdump Intel-syntax disassembly into per-symbol frame records."""
    # Per-definition state keyed by raw symbol name:
    # [pushes, prologue_sub, max_body_sub, probe_lea, call_addrs, jmp_addrs, saw_branch, first_sub]
    addr_to_sym: dict[int, str] = {}
    raw_funcs: dict[str, list] = {}
    cur_sym: str | None = None
    info: list | None = None

    for line in text.splitlines():
        if not line:
            continue
        if line[-1] == ":" and ">:" in line:
            sym_match = SYMBOL_RE.match(line)
            if sym_match:
                addr = int(sym_match.group(1), 16)
                cur_sym = sym_match.group(2)
                addr_to_sym[addr] = cur_sym
                info = raw_funcs.get(cur_sym)
                if info is None:
                    info = [0, 0, 0, 0, set(), set(), False, False]
                    raw_funcs[cur_sym] = info
                else:
                    # Reset prologue trackers if the same symbol appears in a
                    # second disassembly block while keeping maxes monotonic.
                    info[6] = True
                    info[7] = True
                continue
        if info is None:
            continue

        # Fast substring pre-filter avoids regex overhead on ~85% of lines.
        if (
            "call" not in line
            and "rsp" not in line
            and "jmp" not in line
            and "enter" not in line
            and (info[6] or ("\tj" not in line and " j" not in line and "push" not in line))
        ):
            continue

        im = INSN_RE.match(line)
        if not im:
            continue
        mnem = im.group(2).lower()
        ops = (im.group(3) or "").split("#", 1)[0].strip()

        if mnem == "push" and not info[6] and not info[7]:
            info[0] += 1
        elif mnem == "sub" and ops.lower().startswith("rsp,"):
            sm = SUB_RSP_RE.match(ops)
            if sm:
                val = int(sm.group(1), 0)
                if not info[6]:
                    info[1] += val
                if val > info[2]:
                    info[2] = val
                info[7] = True
        elif mnem == "add" and ops.lower().startswith("rsp, -"):
            am = ADD_RSP_NEG_RE.match(ops)
            if am:
                val = int(am.group(1), 0)
                if not info[6]:
                    info[1] += val
                if val > info[2]:
                    info[2] = val
                info[7] = True
        elif mnem == "lea" and not info[6] and "[rsp" in ops.lower():
            lm = LEA_RSP_NEG_RE.match(ops)
            if lm:
                val = int(lm.group(1), 0)
                if val > info[3]:
                    info[3] = val
        elif mnem == "enter":
            em = ENTER_RE.match(ops)
            if em:
                val = int(em.group(1), 0) + 8
                if not info[6]:
                    info[1] += val
                if val > info[2]:
                    info[2] = val
                info[7] = True
        elif mnem == "call":
            info[6] = True
            dm = DIRECT_ADDR_RE.match(ops)
            if dm:
                info[4].add(int(dm.group(1), 16))
        elif mnem == "jmp":
            info[6] = True
            dm = DIRECT_ADDR_RE.match(ops)
            if dm:
                info[5].add(int(dm.group(1), 16))
        elif mnem.startswith("j"):
            info[6] = True

    if not raw_funcs:
        raise OracleError("disassembly contained 0 function symbols")

    records: dict[str, FunctionRecord] = {}
    for raw_name, st in raw_funcs.items():
        pushes, prologue_sub, max_body_sub, probe_lea, call_addrs, jmp_addrs = (
            st[0],
            st[1],
            st[2],
            st[3],
            st[4],
            st[5],
        )
        effective_sub = max(prologue_sub, max_body_sub, probe_lea)
        frame_bytes = 8 + pushes * 8 + effective_sub
        call_targets = tuple(
            sorted(
                {
                    addr_to_sym[a]
                    for a in call_addrs
                    if a in addr_to_sym
                    and addr_to_sym[a] != raw_name
                    and not addr_to_sym[a].startswith("__llvm_retpoline_")
                }
            )
        )
        tail_targets = tuple(
            sorted(
                {
                    addr_to_sym[a]
                    for a in jmp_addrs
                    if a in addr_to_sym
                    and addr_to_sym[a] != raw_name
                    and not addr_to_sym[a].startswith("__llvm_retpoline_")
                }
            )
        )
        records[raw_name] = FunctionRecord(
            raw_name=raw_name,
            clean_name=strip_rust_hash(raw_name),
            frame_bytes=frame_bytes,
            prologue_pushes=pushes,
            prologue_sub_bytes=prologue_sub,
            max_body_sub_bytes=max_body_sub,
            call_targets=call_targets,
            tail_targets=tail_targets,
        )
    return records


def compute_worst_chains(
    records: dict[str, FunctionRecord],
    *,
    include_cold_sinks: bool = False,
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Deterministic Tarjan-SCC + reverse-topological DAG DP worst call chains."""
    nodes = sorted(
        n
        for n, rec in records.items()
        if not n.startswith("__llvm_retpoline_")
        and (include_cold_sinks or not is_excluded_cold_sink(rec.clean_name))
    )
    node_set = set(nodes)
    adj: dict[str, list[tuple[str, bool]]] = {}
    for n in nodes:
        rec = records[n]
        edges: list[tuple[str, bool]] = []
        for c in rec.call_targets:
            if c in node_set:
                edges.append((c, False))
        for t in rec.tail_targets:
            if t in node_set:
                edges.append((t, True))
        adj[n] = edges

    # Iterative Tarjan's SCC (emits SCCs in reverse topological order).
    index_counter = 0
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []
    scc_of: dict[str, int] = {}

    for start in nodes:
        if start in index:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        index[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        while call_stack:
            v, i = call_stack[-1]
            nbrs = adj[v]
            if i < len(nbrs):
                call_stack[-1] = (v, i + 1)
                w = nbrs[i][0]
                if w not in index:
                    index[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack and index[w] < lowlink[v]:
                    lowlink[v] = index[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == index[v]:
                    cid = len(sccs)
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        scc_of[w] = cid
                        comp.append(w)
                        if w == v:
                            break
                    comp.sort()
                    sccs.append(comp)

    dp_cost: dict[str, int] = {}
    dp_path: dict[str, list[str]] = {}
    for cid, comp in enumerate(sccs):
        comp_set = set(comp)
        in_scc_visited: dict[str, frozenset[str]] = {}
        for u in comp:
            u_frame = records[u].frame_bytes
            best_c = u_frame
            best_p = [u]
            for v, is_tail in adj[u]:
                if scc_of[v] == cid:
                    continue
                cand = dp_cost[v] if is_tail else u_frame + dp_cost[v]
                if cand > best_c:
                    best_c = cand
                    best_p = ([f"{u} [tail]"] if is_tail else [u]) + dp_path[v]
            dp_cost[u] = best_c
            dp_path[u] = best_p
            in_scc_visited[u] = frozenset((u,))

        if len(comp) > 1:
            # Bounded simple-path Bellman-Ford inside non-trivial SCCs.
            for _ in range(len(comp)):
                changed = False
                for u in comp:
                    u_frame = records[u].frame_bytes
                    for v, is_tail in adj[u]:
                        if v not in comp_set or u in in_scc_visited[v]:
                            continue
                        cand = dp_cost[v] if is_tail else u_frame + dp_cost[v]
                        if cand > dp_cost[u]:
                            dp_cost[u] = cand
                            dp_path[u] = ([f"{u} [tail]"] if is_tail else [u]) + dp_path[v]
                            in_scc_visited[u] = in_scc_visited[v] | {u}
                            changed = True
                if not changed:
                    break

    return dp_cost, dp_path


def analyze_records(
    records: dict[str, FunctionRecord],
    *,
    max_runtime_frame: int = MAX_RUNTIME_FRAME_BYTES,
    boot_allowlist: dict[str, int] = BOOT_ONLY_FRAME_ALLOWLIST,
    critical_caps: tuple[tuple[str, int, bool], ...] = CRITICAL_SYMBOL_FRAME_CAPS,
    forbidden_edges: tuple[tuple[str, str], ...] = FORBIDDEN_CALL_EDGES,
    bounded_chains: tuple[tuple[str, int, bool], ...] = BOUNDED_CHAIN_CAPS,
    require_critical_symbols: bool = True,
    top_n: int = 15,
) -> dict:
    if not records:
        raise OracleError("no functions supplied")

    by_clean: dict[str, list[FunctionRecord]] = {}
    for rec in records.values():
        by_clean.setdefault(rec.clean_name, []).append(rec)

    violations: list[str] = []

    # 1. Global runtime single-frame cap + audited boot-only allowlist caps.
    runtime_records: list[FunctionRecord] = []
    boot_observed: dict[str, int] = {}
    for rec in sorted(records.values(), key=lambda r: (-r.frame_bytes, r.clean_name)):
        if rec.clean_name in boot_allowlist:
            cap = boot_allowlist[rec.clean_name]
            boot_observed[rec.clean_name] = max(
                boot_observed.get(rec.clean_name, 0), rec.frame_bytes
            )
            if rec.frame_bytes > cap:
                violations.append(
                    f"boot-only frame exceeded cap: {rec.clean_name} "
                    f"frame={rec.frame_bytes}B > cap={cap}B"
                )
            continue
        runtime_records.append(rec)
        if rec.frame_bytes > max_runtime_frame:
            violations.append(
                f"runtime frame exceeded global cap: {rec.clean_name} "
                f"frame={rec.frame_bytes}B > cap={max_runtime_frame}B"
            )

    # 2. Pinned critical hot-path / syscall / IRQ / IST single-frame ceilings.
    critical_observed: dict[str, dict] = {}
    for sym, cap, required in critical_caps:
        matches = by_clean.get(sym, [])
        if not matches:
            if required and require_critical_symbols:
                violations.append(f"required critical symbol missing from ELF: {sym}")
            continue
        worst = max(m.frame_bytes for m in matches)
        critical_observed[sym] = {"frame_bytes": worst, "cap_bytes": cap}
        if worst > cap:
            violations.append(
                f"critical symbol frame exceeded cap: {sym} frame={worst}B > cap={cap}B"
            )

    # 3. Forbidden direct call / tail-jump edges.
    for caller_clean, callee_clean in forbidden_edges:
        for caller_rec in by_clean.get(caller_clean, []):
            direct_clean_targets = {
                records[t].clean_name
                for t in (*caller_rec.call_targets, *caller_rec.tail_targets)
                if t in records
            }
            if callee_clean in direct_clean_targets:
                violations.append(
                    f"forbidden direct call edge present: {caller_clean} -> {callee_clean}"
                )

    # 4. Bounded leaf / HARDIRQ / IST call-chain budgets.
    dp_cost, dp_path = compute_worst_chains(records, include_cold_sinks=False)
    chain_observed: dict[str, dict] = {}
    for sym, cap, required in bounded_chains:
        matches = [m for m in by_clean.get(sym, []) if m.raw_name in dp_cost]
        if not matches:
            if required and require_critical_symbols:
                violations.append(f"required chain-budget symbol missing from ELF: {sym}")
            continue
        best_match = max(matches, key=lambda m: dp_cost[m.raw_name])
        chain_bytes = dp_cost[best_match.raw_name]
        chain_steps = [
            {
                "symbol": strip_rust_hash(step.replace(" [tail]", "")),
                "frame_bytes": records[step.replace(" [tail]", "")].frame_bytes,
                "tail_call": step.endswith(" [tail]"),
            }
            for step in dp_path[best_match.raw_name]
        ]
        chain_observed[sym] = {
            "chain_bytes": chain_bytes,
            "cap_bytes": cap,
            "path": chain_steps,
        }
        if chain_bytes > cap:
            path_str = " -> ".join(
                f"{s['symbol'].split('::')[-1]}({s['frame_bytes']}B)"
                for s in chain_steps[:8]
            )
            violations.append(
                f"bounded call-chain exceeded cap: {sym} chain={chain_bytes}B > cap={cap}B "
                f"[{path_str}]"
            )

    if violations:
        summary = "; ".join(violations[:12])
        if len(violations) > 12:
            summary += f"; ... (+{len(violations) - 12} more)"
        raise OracleError(f"{len(violations)} stack-frame violation(s): {summary}")

    max_runtime_rec = runtime_records[0] if runtime_records else None
    return {
        "status": "pass",
        "function_count": len(records),
        "max_runtime_frame_cap": max_runtime_frame,
        "max_runtime_frame_bytes": max_runtime_rec.frame_bytes if max_runtime_rec else 0,
        "max_runtime_frame_symbol": max_runtime_rec.clean_name if max_runtime_rec else "",
        "boot_allowlist_observed": boot_observed,
        "critical_frames": critical_observed,
        "bounded_chains": chain_observed,
        "top_runtime_frames": [
            {"symbol": r.clean_name, "frame_bytes": r.frame_bytes}
            for r in runtime_records[:top_n]
        ],
    }


def verify_stack_protector_elf(elf_path: Path, disasm_text: str) -> dict:
    """Verify the final linked kernel ELF has active `-Z stack-protector` instrumentation.

    Confirms both `__stack_chk_guard` and `__stack_chk_fail` exist in `.symtab`
    and that executable code references `__stack_chk_fail` (either directly via
    `call`/`jmp` or indirectly via a PIE `.got` slot relocated by `.rela.dyn`).
    """
    data = elf_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shstr_off = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, shstr_file_off, shstr_size = struct.unpack_from("<IIQQQQ", data, shstr_off)
    shstrtab = data[shstr_file_off : shstr_file_off + shstr_size]

    def read_cstr(buf: bytes, offset: int) -> str:
        if offset >= len(buf):
            return ""
        end = buf.find(b"\x00", offset)
        return buf[offset : (len(buf) if end == -1 else end)].decode("utf-8", errors="replace")

    shdrs: list[tuple[str, int, int, int, int, int, int]] = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link = struct.unpack_from(
            "<IIQQQQI", data, off
        )
        shdrs.append((read_cstr(shstrtab, sh_name), sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link))

    guard_addr: int | None = None
    fail_addr: int | None = None
    for _name, sh_type, _flags, _addr, sh_offset, sh_size, sh_link in shdrs:
        if sh_type != SHT_SYMTAB or sh_link >= len(shdrs):
            continue
        _, _, _, _, str_off, str_size, _ = shdrs[sh_link]
        strtab = data[str_off : str_off + str_size]
        for off in range(sh_offset, sh_offset + sh_size, 24):
            if off + 24 > len(data):
                break
            st_name, st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, off
            )
            if st_shndx == SHN_UNDEF or st_shndx >= len(shdrs) or st_value == 0:
                continue
            sym = read_cstr(strtab, st_name)
            sym_type = st_info & 0xF
            _sec_name, _sec_type, sec_flags, _sec_addr, _sec_off, _sec_size, _sec_link = shdrs[
                st_shndx
            ]
            if sym == "__stack_chk_guard":
                if (
                    sym_type in (STT_NOTYPE, STT_OBJECT)
                    and st_size >= 8
                    and (sec_flags & SHF_ALLOC) != 0
                    and (sec_flags & SHF_WRITE) != 0
                    and (sec_flags & SHF_EXECINSTR) == 0
                ):
                    guard_addr = st_value
            elif sym == "__stack_chk_fail":
                if (
                    sym_type in (STT_NOTYPE, STT_FUNC)
                    and st_size > 0
                    and (sec_flags & SHF_ALLOC) != 0
                    and (sec_flags & SHF_EXECINSTR) != 0
                ):
                    fail_addr = st_value

    if guard_addr is None or fail_addr is None:
        raise OracleError(
            f"{elf_path}: missing valid stack-protector symbols "
            f"(guard={guard_addr is not None}, fail={fail_addr is not None})"
        )

    # Collect `.got` slot addresses relocated to `__stack_chk_fail` / `__stack_chk_guard`
    # in PIE builds (`R_X86_64_RELATIVE` addend == target symbol VA).
    fail_got_slots: set[int] = set()
    guard_got_slots: set[int] = set()
    for _name, sh_type, _flags, _addr, sh_offset, sh_size, _sh_link in shdrs:
        if sh_type != SHT_RELA:
            continue
        for off in range(sh_offset, sh_offset + sh_size, 24):
            if off + 24 > len(data):
                break
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", data, off)
            if (r_info & 0xFFFFFFFF) != R_X86_64_RELATIVE:
                continue
            target = r_addend & 0xFFFFFFFFFFFFFFFF
            if target == fail_addr:
                fail_got_slots.add(r_offset)
            elif target == guard_addr:
                guard_got_slots.add(r_offset)

    return verify_stack_protector_disasm(
        disasm_text,
        guard_addr=guard_addr,
        fail_addr=fail_addr,
        guard_got_slots=guard_got_slots,
        fail_got_slots=fail_got_slots,
    )


def _compile_hex_addr_re(addrs: set[int]) -> re.Pattern[str] | None:
    if not addrs:
        return None
    alts = "|".join(f"{a:x}" for a in sorted(addrs))
    return re.compile(rf"(?<![0-9a-f])(?:0x)?(?:{alts})(?![0-9a-f])", re.IGNORECASE)


def _is_stack_protector_excluded_symbol(clean_name: str) -> bool:
    if clean_name in (
        "__stack_chk_fail",
        "_start",
        "kernel_main",
        "kernel::kernel_main",
        "compute_stack_canary",
    ):
        return True
    return (
        clean_name.endswith("::__stack_chk_fail")
        or clean_name.endswith("::kernel_main")
        or clean_name.endswith("::compute_stack_canary")
    )


_GPR_CANON_MAP: dict[str, str] = {
    "rax": "rax", "eax": "rax", "ax": "rax", "al": "rax", "ah": "rax",
    "rbx": "rbx", "ebx": "rbx", "bx": "rbx", "bl": "rbx", "bh": "rbx",
    "rcx": "rcx", "ecx": "rcx", "cx": "rcx", "cl": "rcx", "ch": "rcx",
    "rdx": "rdx", "edx": "rdx", "dx": "rdx", "dl": "rdx", "dh": "rdx",
    "rsi": "rsi", "esi": "rsi", "si": "rsi", "sil": "rsi",
    "rdi": "rdi", "edi": "rdi", "di": "rdi", "dil": "rdi",
    "rbp": "rbp", "ebp": "rbp", "bp": "rbp", "bpl": "rbp",
    "rsp": "rsp", "esp": "rsp", "sp": "rsp", "spl": "rsp",
    "r8": "r8", "r8d": "r8", "r8w": "r8", "r8b": "r8",
    "r9": "r9", "r9d": "r9", "r9w": "r9", "r9b": "r9",
    "r10": "r10", "r10d": "r10", "r10w": "r10", "r10b": "r10",
    "r11": "r11", "r11d": "r11", "r11w": "r11", "r11b": "r11",
    "r12": "r12", "r12d": "r12", "r12w": "r12", "r12b": "r12",
    "r13": "r13", "r13d": "r13", "r13w": "r13", "r13b": "r13",
    "r14": "r14", "r14d": "r14", "r14w": "r14", "r14b": "r14",
    "r15": "r15", "r15d": "r15", "r15w": "r15", "r15b": "r15",
}


def _canon_gpr(operand: str) -> str | None:
    return _GPR_CANON_MAP.get(operand)


def _is_plain_register(operand: str) -> bool:
    return _canon_gpr(operand) is not None


def verify_stack_protector_disasm(
    disasm_text: str,
    *,
    guard_addr: int,
    fail_addr: int,
    guard_got_slots: set[int],
    fail_got_slots: set[int],
) -> dict:
    """Count active stack-protector guard loads and failure calls in disassembly."""
    fail_re = _compile_hex_addr_re({fail_addr, *fail_got_slots})
    guard_re = _compile_hex_addr_re({guard_addr, *guard_got_slots})
    fail_refs = 0
    guard_refs = 0
    current_excluded = False
    # Per-function canonical 64-bit register tracking:
    # - `fail_regs`: registers currently holding `__stack_chk_fail` address from
    #   RIP-relative GOT/LEA materialization, counted only when consumed by an
    #   indirect call/jmp or matching `__llvm_retpoline_<reg>` thunk.
    # - `guard_addr_regs`: registers currently holding `__stack_chk_guard` address
    #   from RIP-relative `lea`, counted only when read via `[reg]`.
    fail_regs: set[str] = set()
    guard_addr_regs: set[str] = set()

    for line in disasm_text.splitlines():
        sym_match = SYMBOL_RE.match(line)
        if sym_match is not None:
            clean_sym = strip_rust_hash(sym_match.group(2).strip())
            current_excluded = _is_stack_protector_excluded_symbol(clean_sym)
            fail_regs.clear()
            guard_addr_regs.clear()
            continue
        if current_excluded:
            continue

        insn_match = INSN_RE.match(line)
        if insn_match is None:
            continue
        mnemonic = insn_match.group(2).lower()
        rest = (insn_match.group(3) or "").strip()
        if "#" in rest:
            operands, comment = rest.split("#", 1)
        else:
            operands, comment = rest, ""
        operands_l = operands.strip().lower()
        comment_l = comment.strip().lower()
        has_comma = "," in operands_l
        dst_operand = operands_l.split(",", 1)[0].strip() if has_comma else operands_l
        src_operand = operands_l.split(",", 1)[1].strip() if has_comma else ""
        dst_canon = _canon_gpr(dst_operand)

        if mnemonic in ("call", "callq", "jmp", "jmpq"):
            if (
                "<__stack_chk_fail>" in operands_l
                or (fail_re is not None and fail_re.search(operands_l) is not None)
                or (fail_re is not None and fail_re.search(comment_l) is not None)
            ):
                fail_refs += 1
                fail_regs.clear()
                guard_addr_regs.clear()
                continue
            # Indirect call/jmp through a register holding `__stack_chk_fail`, or
            # compiler retpoline thunk `<__llvm_retpoline_<reg>>` / `<__x86_indirect_thunk_<reg>>`.
            if any(
                operands_l == reg
                or f"__llvm_retpoline_{reg}>" in operands_l
                or f"__x86_indirect_thunk_{reg}>" in operands_l
                for reg in fail_regs
            ):
                fail_refs += 1
            fail_regs.clear()
            guard_addr_regs.clear()
            continue

        # PIE + retpoline materializes `__stack_chk_fail` into a 64-bit register via
        # RIP-relative GOT load or LEA before invoking a retpoline thunk.
        if (
            has_comma
            and mnemonic in ("mov", "movq", "lea", "leaq")
            and dst_canon is not None
            and dst_operand == dst_canon
            and "[rip" in src_operand
            and fail_re is not None
            and fail_re.search(comment_l) is not None
        ):
            fail_regs.add(dst_canon)
            guard_addr_regs.discard(dst_canon)
            continue

        # Linker-relaxed PIE may materialize `&__stack_chk_guard` via `lea reg64, [rip+...]`
        # and then load the canary through `[reg64]`.
        if (
            has_comma
            and mnemonic in ("lea", "leaq")
            and dst_canon is not None
            and dst_operand == dst_canon
            and "[rip" in src_operand
            and guard_re is not None
            and guard_re.search(comment_l) is not None
        ):
            guard_addr_regs.add(dst_canon)
            fail_regs.discard(dst_canon)
            continue

        # Guard checks read/compare `__stack_chk_guard` (or its GOT slot) via a
        # RIP-relative read/compare operand, never a memory store/RMW to `[rip...]`.
        if (
            has_comma
            and mnemonic in ("mov", "movq", "cmp", "cmpq", "xor", "xorq", "sub", "subq")
            and "[rip" in operands_l
            and guard_re is not None
            and guard_re.search(comment_l) is not None
        ):
            if mnemonic in ("cmp", "cmpq") or "[rip" not in dst_operand:
                guard_refs += 1
            if dst_canon is not None and mnemonic not in ("cmp", "cmpq"):
                fail_regs.discard(dst_canon)
                guard_addr_regs.discard(dst_canon)
            continue

        # Indirect guard read/compare through a register materialized by `lea`.
        if (
            has_comma
            and guard_addr_regs
            and mnemonic in ("mov", "movq", "cmp", "cmpq", "xor", "xorq", "sub", "subq")
        ):
            is_read = (
                any(f"[{reg}]" in src_operand for reg in guard_addr_regs)
                or (
                    mnemonic in ("cmp", "cmpq")
                    and any(f"[{reg}]" in dst_operand for reg in guard_addr_regs)
                )
            )
            if is_read:
                guard_refs += 1

        # Clear canonical register tracking on any clobbering write (including
        # sub-register aliases like `xor r11d, r11d` and single-operand ops like `pop r11`).
        if dst_canon is not None and mnemonic not in ("cmp", "cmpq", "test", "testq", "push", "pushq"):
            fail_regs.discard(dst_canon)
            guard_addr_regs.discard(dst_canon)

    if fail_refs == 0 or guard_refs == 0:
        raise OracleError(
            "stack-protector instrumentation missing from kernel ELF "
            f"(guard_refs={guard_refs}, fail_refs={fail_refs}; build requires -Z stack-protector)"
        )
    return {
        "guard_addr": f"0x{guard_addr:x}",
        "fail_addr": f"0x{fail_addr:x}",
        "guard_refs": guard_refs,
        "fail_refs": fail_refs,
    }


def verify_elf(
    elf_path: Path,
    objdump: Path,
    *,
    max_runtime_frame: int = MAX_RUNTIME_FRAME_BYTES,
    top_n: int = 15,
) -> dict:
    sections = list_executable_sections(elf_path)
    cmd = [
        str(objdump),
        "--disassemble",
        "--demangle",
        "--x86-asm-syntax=intel",
        "--no-show-raw-insn",
    ]
    for sec_name, _addr, _size in sections:
        cmd.append(f"--section={sec_name}")
    cmd.append(str(elf_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise OracleError(
            f"llvm-objdump failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    records = parse_disassembly(proc.stdout)
    report = analyze_records(
        records,
        max_runtime_frame=max_runtime_frame,
        require_critical_symbols=True,
        top_n=top_n,
    )
    report["stack_protector"] = verify_stack_protector_elf(elf_path, proc.stdout)
    report["elf"] = str(elf_path)
    report["exec_sections"] = [s[0] for s in sections]
    return report


def run_self_test() -> None:
    good_dis = """
ffffffff80100000 <arch::interrupts::serial_write_str>:
ffffffff80100000: push rbx
ffffffff80100001: sub rsp, 0x20
ffffffff80100005: ret

ffffffff80100020 <arch::interrupts::double_fault_handler>:
ffffffff80100020: sub rsp, 0x40
ffffffff80100024: call 0xffffffff80100000 <arch::interrupts::serial_write_str>
ffffffff80100029: hlt

ffffffff80100040 <kernel_core::evdev::drain_pending_pointer_state_locked>:
ffffffff80100040: push rbp
ffffffff80100041: push rbx
ffffffff80100042: sub rsp, 0x100
ffffffff80100049: ret

ffffffff80100060 <kernel_core::evdev::push_mouse_packet_for_source_irq>:
ffffffff80100060: push rbx
ffffffff80100061: sub rsp, 0x50
ffffffff80100065: call 0xffffffff80100040 <kernel_core::evdev::drain_pending_pointer_state_locked>
ffffffff8010006a: ret

ffffffff80100080 <kernel_core::scheduler_hook::reschedule_if_needed_inner>:
ffffffff80100080: sub rsp, 0x300
ffffffff80100087: ret

ffffffff801000a0 <kernel_core::syscall::uring_security::execute_io_uring_sqe>:
ffffffff801000a0: sub rsp, 0x200
ffffffff801000a7: ret

ffffffff801000c0 <kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<true>>:
ffffffff801000c0: sub rsp, 0x380
ffffffff801000c7: ret

ffffffff801000e0 <kernel_core::syscall::uring_security::submit_sqe_batch_inner_impl::<false>>:
ffffffff801000e0: sub rsp, 0x340
ffffffff801000e7: call 0xffffffff801000a0 <kernel_core::syscall::uring_security::execute_io_uring_sqe>
ffffffff801000ec: ret

ffffffff80100100 <kernel::runtime_ok::h0123456789abcdef>:
ffffffff80100100: push rbp
ffffffff80100101: sub rsp, 0x1000
ffffffff80100108: mov qword ptr [rsp], 0x0
ffffffff80100110: sub rsp, 0x1000
ffffffff80100117: mov qword ptr [rsp], 0x0
ffffffff8010011f: sub rsp, 0x200
ffffffff80100126: ret
"""
    records = parse_disassembly(good_dis)
    report = analyze_records(records, require_critical_symbols=False)
    assert report["status"] == "pass"
    # Verify unrolled stack probe summed both 0x1000 probes + 0x200 + push + ret = 8720 B.
    assert report["max_runtime_frame_bytes"] == 8 + 8 + 0x2200

    # Negative 1: unrolled inline stack probe exceeding global runtime cap.
    bloated_probe = (
        good_dis
        + """
ffffffff80100200 <kernel::bloated_probe>:
ffffffff80100200: push rbp
ffffffff80100201: sub rsp, 0x1000
ffffffff80100208: mov qword ptr [rsp], 0x0
ffffffff80100210: sub rsp, 0x1000
ffffffff80100217: mov qword ptr [rsp], 0x0
ffffffff8010021f: sub rsp, 0x1000
ffffffff80100226: mov qword ptr [rsp], 0x0
ffffffff8010022e: sub rsp, 0x1000
ffffffff80100235: ret
"""
    )
    # Negative 2: forbidden direct call edge from async submit_sqe_batch_inner_impl::<true>.
    forbidden_edge = good_dis.replace(
        "ffffffff801000c7: ret",
        "ffffffff801000c7: call 0xffffffff801000a0 <kernel_core::syscall::uring_security::execute_io_uring_sqe>\n"
        "ffffffff801000cc: ret",
    )
    # Negative 3: HARDIRQ call-chain blowup under push_mouse_packet_for_source_irq.
    irq_blowup = good_dis.replace("ffffffff80100042: sub rsp, 0x100", "ffffffff80100042: sub rsp, 0x2100")

    for label, dis in (
        ("bloated unrolled probe", bloated_probe),
        ("forbidden async->execute edge", forbidden_edge),
        ("HARDIRQ chain blowup", irq_blowup),
    ):
        try:
            analyze_records(parse_disassembly(dis), require_critical_symbols=False)
            raise AssertionError(f"{label} was not rejected")
        except OracleError:
            pass

    # Positive + negative stack-protector disassembly oracle self-tests.
    sp_good = """
ffffffff80100300 <kernel::instrumented>:
ffffffff80100300: mov rax, qword ptr [rip + 0x1000] # 0xffffffff81001000
ffffffff80100307: mov r11, qword ptr [rip + 0x1008] # 0xffffffff81001008
ffffffff8010030e: call 0xffffffff80100000 <__llvm_retpoline_r11>
"""
    sp_report = verify_stack_protector_disasm(
        sp_good,
        guard_addr=0xFFFFFFFF81200000,
        fail_addr=0xFFFFFFFF80200000,
        guard_got_slots={0xFFFFFFFF81001000},
        fail_got_slots={0xFFFFFFFF81001008},
    )
    assert sp_report["guard_refs"] == 1 and sp_report["fail_refs"] == 1
    sp_direct = """
ffffffff80100340 <kernel::instrumented_direct>:
ffffffff80100340: mov rax, qword ptr [rip + 0x2000] # 0xffffffff81200000
ffffffff80100347: call 0xffffffff80200000 <__stack_chk_fail>
"""
    sp_direct_report = verify_stack_protector_disasm(
        sp_direct,
        guard_addr=0xFFFFFFFF81200000,
        fail_addr=0xFFFFFFFF80200000,
        guard_got_slots=set(),
        fail_got_slots=set(),
    )
    assert sp_direct_report["guard_refs"] == 1 and sp_direct_report["fail_refs"] == 1
    sp_lea_relaxed = """
ffffffff80100360 <kernel::instrumented_lea_relaxed>:
ffffffff80100360: lea rax, [rip + 0x2000] # 0xffffffff81200000
ffffffff80100367: mov rcx, qword ptr [rax]
ffffffff8010036a: call 0xffffffff80200000 <__stack_chk_fail>
"""
    sp_lea_report = verify_stack_protector_disasm(
        sp_lea_relaxed,
        guard_addr=0xFFFFFFFF81200000,
        fail_addr=0xFFFFFFFF80200000,
        guard_got_slots=set(),
        fail_got_slots=set(),
    )
    assert sp_lea_report["guard_refs"] == 1 and sp_lea_report["fail_refs"] == 1

    # Isolated negative 1: valid guard load exists, but fail_refs must remain 0
    # despite `__stack_chk_fail`'s own PC, a hex-substring `[rip]` load followed
    # by a consuming retpoline call, an uncalled fail-GOT load, and single-operand
    # / sub-register clobbers (`pop r11`, `xor r11d, r11d`) before retpoline call.
    sp_missing_fail_only = """
ffffffff80200000 <__stack_chk_fail>:
ffffffff80200000: push rbp
ffffffff80200001: ud2

ffffffff80100500 <kernel::only_guard_and_fail_traps>:
ffffffff80100500: mov rax, qword ptr [rip + 0x1000] # 0xffffffff81001000
ffffffff80100507: mov r11, qword ptr [rip + 0x1008] # 0x1ffffffff81001008
ffffffff8010050e: call 0xffffffff80100000 <__llvm_retpoline_r11>
ffffffff80100513: mov r11, qword ptr [rip + 0x1008] # 0xffffffff81001008
ffffffff8010051a: pop r11
ffffffff8010051c: call 0xffffffff80100000 <__llvm_retpoline_r11>
ffffffff80100521: mov r11, qword ptr [rip + 0x1008] # 0xffffffff81001008
ffffffff80100528: xor r11d, r11d
ffffffff8010052b: call 0xffffffff80100000 <__llvm_retpoline_r11>
ffffffff80100530: mov r11, qword ptr [rip + 0x1008] # 0xffffffff81001008
ffffffff80100537: ret
"""
    # Isolated negative 2: valid fail call exists, but guard_refs must remain 0
    # despite `kernel_main`/`compute_stack_canary` stores, RMW `xor [rip], rax`,
    # a hex-substring `[rip]` comment, a standalone unread `lea`, and a clobbered
    # `lea` register (`xor edx, edx` / `pop rdx`) before `[rdx]`.
    sp_missing_guard_only = """
ffffffff80100400 <kernel_main>:
ffffffff80100400: mov qword ptr [rip + 0x10ff000], rax # 0xffffffff81200000
ffffffff80100407: hlt

ffffffff80100440 <compute_stack_canary>:
ffffffff80100440: mov rax, qword ptr [rip + 0x10ff000] # 0xffffffff81200000
ffffffff80100447: ret

ffffffff80100540 <kernel::only_fail_and_guard_traps>:
ffffffff80100540: mov qword ptr [rip + 0x10ff000], rax # 0xffffffff81200000
ffffffff80100547: xor qword ptr [rip + 0x10ff000], rax # 0xffffffff81200000
ffffffff8010054e: mov rax, qword ptr [rip + 0x1000] # 0x1ffffffff81001000
ffffffff80100555: lea rdx, [rip + 0x10ff000] # 0xffffffff81200000
ffffffff8010055c: xor edx, edx
ffffffff8010055e: mov rax, qword ptr [rdx]
ffffffff80100561: lea rdx, [rip + 0x10ff000] # 0xffffffff81200000
ffffffff80100568: pop rdx
ffffffff80100569: mov rax, qword ptr [rdx]
ffffffff8010056c: call 0xffffffff80200000 <__stack_chk_fail>
"""
    for bad_dis in (good_dis, sp_missing_fail_only, sp_missing_guard_only):
        try:
            verify_stack_protector_disasm(
                bad_dis,
                guard_addr=0xFFFFFFFF81200000,
                fail_addr=0xFFFFFFFF80200000,
                guard_got_slots={0xFFFFFFFF81001000},
                fail_got_slots={0xFFFFFFFF81001008},
            )
            raise AssertionError("uninstrumented disassembly was not rejected")
        except OracleError:
            pass

    # End-to-end synthetic ELF64 tests for `verify_stack_protector_elf` covering
    # `.symtab` + `.rela.dyn` extraction and rejection of missing or wrong-flag
    # `__stack_chk_guard` / `__stack_chk_fail` symbols.
    def _build_synthetic_sp_elf(
        *,
        guard_flags: int = SHF_ALLOC | SHF_WRITE,
        fail_flags: int = SHF_ALLOC | SHF_EXECINSTR,
        include_guard: bool = True,
        include_fail: bool = True,
        include_rela: bool = True,
    ) -> bytes:
        guard_va = 0xFFFFFFFF81200000
        fail_va = 0xFFFFFFFF80200000
        guard_got_va = 0xFFFFFFFF81001000
        fail_got_va = 0xFFFFFFFF81001008

        def _s64(val: int) -> int:
            return struct.unpack("<q", struct.pack("<Q", val))[0]

        shstrtab = b"\x00.text\x00.data\x00.strtab\x00.symtab\x00.rela.dyn\x00.shstrtab\x00"
        sh_name_text = shstrtab.index(b".text\x00")
        sh_name_data = shstrtab.index(b".data\x00")
        sh_name_strtab = shstrtab.index(b".strtab\x00")
        sh_name_symtab = shstrtab.index(b".symtab\x00")
        sh_name_rela = shstrtab.index(b".rela.dyn\x00")
        sh_name_shstrtab = shstrtab.index(b".shstrtab\x00")

        strtab = b"\x00__stack_chk_guard\x00__stack_chk_fail\x00"
        sym_name_guard = strtab.index(b"__stack_chk_guard\x00")
        sym_name_fail = strtab.index(b"__stack_chk_fail\x00")

        symtab_entries = [struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)]
        if include_guard:
            symtab_entries.append(
                struct.pack("<IBBHQQ", sym_name_guard, (1 << 4) | STT_OBJECT, 0, 2, guard_va, 8)
            )
        if include_fail:
            symtab_entries.append(
                struct.pack("<IBBHQQ", sym_name_fail, (1 << 4) | STT_FUNC, 0, 1, fail_va, 16)
            )
        symtab = b"".join(symtab_entries)

        if include_rela:
            rela = b"".join(
                [
                    struct.pack("<QQq", guard_got_va, R_X86_64_RELATIVE, _s64(guard_va)),
                    struct.pack("<QQq", fail_got_va, R_X86_64_RELATIVE, _s64(fail_va)),
                ]
            )
        else:
            rela = b""

        text_bytes = b"\x90" * 16
        data_bytes = b"\x00" * 8

        # Layout: ELF64 header (64B) | section payloads | section header table (7 * 64B)
        off = 64
        text_off = off
        off += len(text_bytes)
        data_off = off
        off += len(data_bytes)
        strtab_off = off
        off += len(strtab)
        symtab_off = off
        off += len(symtab)
        rela_off = off
        off += len(rela)
        shstrtab_off = off
        off += len(shstrtab)
        shoff = off

        def _shdr(
            name: int,
            sh_type: int,
            flags: int,
            addr: int,
            file_off: int,
            size: int,
            link: int = 0,
            entsize: int = 0,
        ) -> bytes:
            return struct.pack(
                "<IIQQQQIIQQ",
                name,
                sh_type,
                flags,
                addr,
                file_off,
                size,
                link,
                0,
                8,
                entsize,
            )

        SHT_PROGBITS = 1
        SHT_STRTAB = 3
        shdrs = b"".join(
            [
                _shdr(0, 0, 0, 0, 0, 0),
                _shdr(sh_name_text, SHT_PROGBITS, fail_flags, fail_va, text_off, len(text_bytes)),
                _shdr(sh_name_data, SHT_PROGBITS, guard_flags, guard_va, data_off, len(data_bytes)),
                _shdr(sh_name_strtab, SHT_STRTAB, 0, 0, strtab_off, len(strtab)),
                _shdr(sh_name_symtab, SHT_SYMTAB, 0, 0, symtab_off, len(symtab), link=3, entsize=24),
                _shdr(sh_name_rela, SHT_RELA, 0, 0, rela_off, len(rela), entsize=24),
                _shdr(sh_name_shstrtab, SHT_STRTAB, 0, 0, shstrtab_off, len(shstrtab)),
            ]
        )

        e_ident = ELF_MAGIC + bytes([ELFCLASS64, ELFDATA2LSB, 1]) + (b"\x00" * 9)
        ehdr = struct.pack(
            "<16sHHIQQQIHHHHHH",
            e_ident,
            3,  # ET_DYN
            EM_X86_64,
            1,
            0,
            0,
            shoff,
            0,
            64,
            0,
            0,
            64,
            7,
            6,
        )
        return ehdr + text_bytes + data_bytes + strtab + symtab + rela + shstrtab + shdrs

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        valid_elf = tmp / "valid_sp.elf"
        valid_elf.write_bytes(_build_synthetic_sp_elf())
        elf_report = verify_stack_protector_elf(valid_elf, sp_good)
        assert elf_report["guard_addr"] == "0xffffffff81200000"
        assert elf_report["fail_addr"] == "0xffffffff80200000"
        assert elf_report["guard_refs"] == 1 and elf_report["fail_refs"] == 1

        negative_elf_cases = [
            ("missing __stack_chk_guard", dict(include_guard=False)),
            ("missing __stack_chk_fail", dict(include_fail=False)),
            ("non-writable __stack_chk_guard", dict(guard_flags=SHF_ALLOC)),
            (
                "executable __stack_chk_guard",
                dict(guard_flags=SHF_ALLOC | SHF_WRITE | SHF_EXECINSTR),
            ),
            ("non-executable __stack_chk_fail", dict(fail_flags=SHF_ALLOC | SHF_WRITE)),
            ("non-alloc __stack_chk_fail", dict(fail_flags=SHF_EXECINSTR)),
            ("missing .rela.dyn GOT slots", dict(include_rela=False)),
        ]
        for idx, (label, kwargs) in enumerate(negative_elf_cases):
            bad_elf = tmp / f"bad_sp_{idx}.elf"
            bad_elf.write_bytes(_build_synthetic_sp_elf(**kwargs))
            try:
                verify_stack_protector_elf(bad_elf, sp_good)
                raise AssertionError(f"synthetic ELF case was not rejected: {label}")
            except OracleError:
                pass

    print("STACK-FRAME-ORACLE SELF-TEST PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_elf", nargs="?", type=Path, help="Path to linked x86-64 kernel ELF")
    parser.add_argument("--objdump", default=None, help="Explicit path to llvm-objdump")
    parser.add_argument(
        "--max-runtime-frame",
        type=int,
        default=MAX_RUNTIME_FRAME_BYTES,
        help=f"Max single runtime function frame in bytes (default: {MAX_RUNTIME_FRAME_BYTES})",
    )
    parser.add_argument("--top", type=int, default=15, help="Number of top frames to record in JSON")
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
        report = verify_elf(
            args.kernel_elf.resolve(),
            objdump,
            max_runtime_frame=args.max_runtime_frame,
            top_n=args.top,
        )
    except (OracleError, OSError) as err:
        print(f"STACK-FRAME-ORACLE FAIL: {err}", file=sys.stderr)
        return 1

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    df_chain = report["bounded_chains"].get("arch::interrupts::double_fault_handler", {}).get(
        "chain_bytes", 0
    )
    irq_chain = report["bounded_chains"].get(
        "kernel_core::evdev::push_mouse_packet_for_source_irq", {}
    ).get("chain_bytes", 0)
    print(
        f"STACK-FRAME-ORACLE PASS elf={report['elf']} "
        f"funcs={report['function_count']} "
        f"max_runtime_frame={report['max_runtime_frame_bytes']}B/{report['max_runtime_frame_cap']}B "
        f"({report['max_runtime_frame_symbol']}) "
        f"df_chain={df_chain}B evdev_irq_chain={irq_chain}B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
