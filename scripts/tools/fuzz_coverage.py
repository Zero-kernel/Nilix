#!/usr/bin/env python3
"""Fail closed on unclassified targets, campaign drift and missing semantic tests.

This is an execution contract, not a claim of percentage/branch coverage.
Legacy mock tests may run but never satisfy a required production oracle.
"""
import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _consume_char_literal(source, start):
    """If source[start:] begins a Rust char/byte-char literal (not a lifetime), return end index."""
    n = len(source)
    i = start
    if source[i] == "b" and i + 1 < n and source[i + 1] == "'":
        i += 1
    if i >= n or source[i] != "'":
        return None
    if i + 2 < n and source[i + 1] == "\\":
        j = i + 2
        if source[j] in ("'", '"', "\\", "n", "r", "t", "0") and j + 1 < n and source[j + 1] == "'":
            return j + 2
        if source[j] == "x" and j + 3 < n and source[j + 3] == "'":
            return j + 4
        if source[j] == "u" and j + 1 < n and source[j + 1] == "{":
            close = source.find("}'", j + 2)
            if close != -1 and close - j <= 10:
                return close + 2
        return None
    if i + 2 < n and source[i + 1] not in ("'", "\\", "\n", "\r") and source[i + 2] == "'":
        return i + 3
    return None


def _read_rust_source_strict(path):
    """Read Rust source bytes, normalizing CRLF to LF while rejecting standalone CR characters."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValueError(f"{path} is not valid UTF-8: {err}") from err
    normalized = text.replace("\r\n", "\n")
    if "\r" in normalized:
        raise ValueError(
            f"{path} contains bare CR character (ambiguous Rust line-comment termination)"
        )
    return normalized


def strip_rust_comments_and_strings(source):
    """Strip Rust comments, string/raw-string literals, and char literals cleanly."""
    source = source.replace("\r\n", "\n")
    if "\r" in source:
        raise ValueError("Rust source contains bare CR character")
    out = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        if ch == "'" or (ch == "b" and nxt == "'"):
            end = _consume_char_literal(source, i)
            if end is not None:
                out.append(" ")
                i = end
                continue
        if ch == "r" or (ch == "b" and nxt == "r"):
            start = i + (2 if ch == "b" else 1)
            j = start
            while j < n and source[j] == "#":
                j += 1
            if j < n and source[j] == '"':
                hashes = j - start
                end_seq = '"' + "#" * hashes
                end_pos = source.find(end_seq, j + 1)
                if end_pos == -1:
                    break
                out.append("\n" * source[i:end_pos + len(end_seq)].count("\n") + " ")
                i = end_pos + len(end_seq)
                continue
        if ch == '"' or (ch == "b" and nxt == '"'):
            i += 2 if ch == "b" else 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    if source[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                elif source[i] == '"':
                    i += 1
                    break
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _scan_balanced(text, open_pos):
    """Scan balanced (), {}, or [] starting at open_pos; return end_pos_exclusive or None."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    open_ch = text[open_pos]
    close_ch = pairs[open_ch]
    depth = 1
    pos = open_pos + 1
    while pos < len(text) and depth > 0:
        if text[pos] == open_ch:
            depth += 1
        elif text[pos] == close_ch:
            depth -= 1
        pos += 1
    return pos if depth == 0 else None


def _split_top_level_statements(body):
    """Split a Rust block body into top-level statements/items at delimiter depth 0."""
    statements = []
    buf = []
    b_depth = p_depth = k_depth = 0
    for ch in body:
        if ch == "{":
            b_depth += 1
            buf.append(ch)
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
            buf.append(ch)
            if b_depth == 0 and p_depth == 0 and k_depth == 0:
                stmt = "".join(buf).strip()
                if stmt:
                    statements.append(stmt)
                buf = []
        elif ch == "(":
            p_depth += 1
            buf.append(ch)
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
            buf.append(ch)
        elif ch == "[":
            k_depth += 1
            buf.append(ch)
        elif ch == "]":
            k_depth = max(0, k_depth - 1)
            buf.append(ch)
        elif ch == ";" and b_depth == 0 and p_depth == 0 and k_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def _strip_leading_attrs(stmt):
    """Strip leading #[...] attributes from a statement; return (core_stmt, has_cfg)."""
    has_cfg = False
    pos = 0
    n = len(stmt)
    while True:
        while pos < n and stmt[pos].isspace():
            pos += 1
        if pos + 1 < n and stmt[pos] == "#" and stmt[pos + 1] == "[":
            end = _scan_balanced(stmt, pos + 1)
            if end is None:
                return "", True
            attr_body = stmt[pos + 2:end - 1].lstrip()
            if re.match(r"^(?:cfg|cfg_attr)\b", attr_body):
                has_cfg = True
            pos = end
            continue
        break
    return stmt[pos:].strip(), has_cfg


DIRECT_ORACLE_CALL_RE = re.compile(
    r"^(?:let\s+(?:mut\s+)?([A-Za-z_]\w*)(?:\s*:\s*[^=]+)?\s*=\s*)?"
    r"nilix_fuzz\s*::\s*stateful\s*::\s*([A-Za-z_]\w*)\s*\("
)
WHOLE_COMPONENT_FILE_RE = re.compile(
    r"^\s*#\s*!\s*\[\s*no_main\s*\]\s*"
    r"use\s+libfuzzer_sys\s*::\s*fuzz_target\s*;\s*"
    r"fuzz_target\s*!\s*\(\s*\|\s*(?:mut\s+)?([A-Za-z_]\w*)\s*:\s*([^|]+)\|\s*\{",
    re.S,
)


FORBIDDEN_ARG_TOKENS_RE = re.compile(r"\b(?:return|if|else|match|loop|while|for)\b|[|!]")


def _split_top_level_commas(text):
    """Split comma-separated Rust call arguments at balanced delimiter depth 0."""
    parts = []
    buf = []
    p_depth = b_depth = k_depth = 0
    for ch in text:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "[":
            k_depth += 1
        elif ch == "]":
            k_depth = max(0, k_depth - 1)
        if ch == "," and p_depth == 0 and b_depth == 0 and k_depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _normalize_ws(expr):
    return re.sub(r"\s+", "", expr)


PURE_INT_RE = re.compile(r"^\d+(?:_\d+)*(?:u8|u16|u32|u64|usize)?$")
RUST_KEYWORDS = frozenset(
    {
        "abstract", "as", "async", "await", "become", "box", "break", "const", "continue",
        "crate", "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for",
        "gen", "if", "impl", "in", "let", "loop", "macro", "match", "mod", "move", "mut",
        "override", "priv", "pub", "ref", "return", "self", "Self", "static", "struct",
        "super", "trait", "true", "try", "type", "typeof", "unsafe", "unsized", "use",
        "virtual", "where", "while", "yield",
    }
)


def _is_safe_first_byte_expr(raw_expr, param_name, require_u64_cast=False):
    base = (
        rf"\s*{re.escape(param_name)}\s*\.\s*first\s*\(\s*\)\s*"
        r"\.\s*copied\s*\(\s*\)\s*\.\s*unwrap_or\s*\(\s*\d+(?:_\d+)*\s*\)"
    )
    if require_u64_cast:
        return bool(re.fullmatch(base + r"\s+as\s+u64\s*", raw_expr))
    return bool(re.fullmatch(base + r"\s*", raw_expr))


EXPECTED_ORACLE_INPUT_TYPES = {
    "heap_owner_sequence": "&[u8]",
    "scheduler_sequence": "&[u8]",
    "signal_sequence": "&[u8]",
    "pipe_sequence": "&[u8]",
    "cgroup_sequence": "&[u8]",
    "futex_word": "(u32,u32)",
    "syscall_address": "(u64,u64)",
}


def _validate_oracle_call_args(oracle_name, args_text, param_name, norm_param_type):
    """Enforce per-oracle callback input type and argument shapes so no call can drop input."""
    expected_type = EXPECTED_ORACLE_INPUT_TYPES.get(oracle_name)
    if expected_type is not None and norm_param_type != expected_type:
        raise ValueError(
            f"oracle {oracle_name!r} requires callback input type {expected_type!r}, "
            f"got {norm_param_type!r}"
        )
    args = [a for a in _split_top_level_commas(args_text) if a]
    norm = [_normalize_ws(a) for a in args]
    if oracle_name in ("heap_owner_sequence", "scheduler_sequence", "signal_sequence"):
        if norm != [param_name]:
            raise ValueError(
                f"oracle {oracle_name!r} must pass fuzz input slice {param_name!r} directly, got {args!r}"
            )
    elif oracle_name == "pipe_sequence":
        if (
            len(norm) != 2
            or not _is_safe_first_byte_expr(args[0], param_name, require_u64_cast=False)
            or norm[1] != param_name
        ):
            raise ValueError(
                f"oracle 'pipe_sequence' must pass pure capacity expr and {param_name!r}, got {args!r}"
            )
    elif oracle_name == "cgroup_sequence":
        if (
            len(norm) != 3
            or not re.fullmatch(r"0(?:u64)?", norm[0])
            or not _is_safe_first_byte_expr(args[1], param_name, require_u64_cast=True)
            or norm[2] != param_name
        ):
            raise ValueError(
                f"oracle 'cgroup_sequence' must pass zero initial count, input-derived u64 limit, and {param_name!r}, got {args!r}"
            )
    elif oracle_name in ("futex_word", "syscall_address"):
        if norm != [f"{param_name}.0", f"{param_name}.1"]:
            raise ValueError(
                f"oracle {oracle_name!r} must pass ({param_name}.0, {param_name}.1), got {args!r}"
            )
    else:
        if not any(re.search(rf"\b{re.escape(param_name)}\b", a) for a in args):
            raise ValueError(
                f"oracle call {oracle_name!r} does not consume fuzz input parameter {param_name!r}"
            )


def _extract_direct_oracle_calls(code_text):
    """Return the set of `nilix_fuzz::stateful::<oracle>(...)` names invoked unconditionally.

    Enforces a strict whole-file grammar for `production-component` targets:
    the entire file must contain only `#![no_main]`,
    `use libfuzzer_sys::fuzz_target;`, and a single unconditional
    `fuzz_target!(|<param>: <expected_type>| { ... });` whose body consists
    exclusively of direct, unattributed `nilix_fuzz::stateful::<oracle>(...)`
    calls with the expected per-oracle fuzz input type and arguments. Rejects
    conditional callbacks, local `mod stateful` substitutions, alternate
    imports, oversized/extra tuple fields, and extra items.
    """
    head = WHOLE_COMPONENT_FILE_RE.match(code_text)
    if not head:
        raise ValueError(
            "production-component target must match strict whole-file grammar "
            "(#![no_main], use libfuzzer_sys::fuzz_target;, single unconditional typed fuzz_target!)"
        )
    param_name = head.group(1)
    if param_name in RUST_KEYWORDS:
        raise ValueError(
            f"production-component callback parameter must not be a Rust keyword: {param_name!r}"
        )
    norm_param_type = _normalize_ws(head.group(2))
    end_brace = _scan_balanced(code_text, head.end() - 1)
    if end_brace is None:
        raise ValueError("unbalanced braces in fuzz_target! block")
    trailing = code_text[end_brace:]
    if not re.fullmatch(r"\s*\)\s*;\s*", trailing):
        raise ValueError(
            f"unexpected trailing items after fuzz_target! in production-component target: {trailing.strip()!r}"
        )
    body = code_text[head.end():end_brace - 1]

    called = set()
    for stmt in _split_top_level_statements(body):
        core, has_cfg = _strip_leading_attrs(stmt)
        if has_cfg or core != stmt.strip():
            raise ValueError(f"attributed statement not allowed in production-component target: {stmt!r}")
        match = DIRECT_ORACLE_CALL_RE.match(core)
        if not match:
            raise ValueError(f"unsupported statement in production-component target: {core!r}")
        let_binding, oracle_name = match.group(1), match.group(2)
        if let_binding is not None and let_binding in RUST_KEYWORDS:
            raise ValueError(
                f"production-component result binding must not be a Rust keyword: {let_binding!r}"
            )
        open_paren = match.end() - 1
        close_end = _scan_balanced(core, open_paren)
        if close_end != len(core):
            raise ValueError(f"non-direct call statement in production-component target: {core!r}")
        args_text = core[open_paren + 1:close_end - 1]
        if FORBIDDEN_ARG_TOKENS_RE.search(args_text):
            raise ValueError(
                f"oracle call {oracle_name!r} contains forbidden control-flow/closure/macro token"
            )
        _validate_oracle_call_args(oracle_name, args_text, param_name, norm_param_type)
        called.add(oracle_name)
    return called


MANDATORY_PRODUCTION_ORACLES = {
    "fuzz_cgroup_ops": {"real:cgroup_sequence"},
    "fuzz_futex_ops": {"real:futex_word"},
    "fuzz_ipc_message": {"real:pipe_sequence", "real:heap_owner_sequence"},
    "fuzz_scheduler": {"real:scheduler_sequence"},
    "fuzz_signal_delivery": {"real:signal_sequence"},
    "fuzz_syscall": {"real:syscall_address"},
}

MANDATORY_PARSER_CALLS = {
    "fuzz_elf_loader": (
        "kernel_core::validate_elf_image",
    ),
    "fuzz_memory_ops": (
        "nilix_fuzz::properties::check_physical_range",
    ),
    "fuzz_network_packet": (
        "net::parse_ethernet",
        "net::parse_arp",
        "net::parse_ipv4",
        "net::parse_tcp_header",
        "net::parse_udp_header",
        "net::parse_icmp",
    ),
    "fuzz_vfs_path": (
        "nilix_fuzz::properties::check_path",
    ),
}

MANDATORY_GUEST_CALLS = {
    "fuzz_syscall_qemu": (
        "configured_executor",
        "parse_fuzzer_input",
        "executor.execute",
    ),
}

FORBIDDEN_MODEL_TOKENS = ("MockKernelContext", "BuddyAllocatorHarness", "PageTableHarness")


def _extract_unconditional_fuzz_target(code_text, target_name):
    """Ensure a target contains exactly one unconditional `fuzz_target!(|<p>: <ty>| { ... });`."""
    if re.search(r"\bmod\s+(?:stateful|properties|qemu_executor|kernel_core|net)\b", code_text):
        raise ValueError(f"local production module shadow not allowed in {target_name}")
    # Count EVERY `fuzz_target!` invocation in the file (including untyped or expression-form callbacks).
    all_ft = re.findall(r"\bfuzz_target\s*!", code_text)
    if len(all_ft) != 1:
        raise ValueError(
            f"{target_name} must contain exactly one fuzz_target! invocation, found {len(all_ft)}"
        )
    matches = list(
        re.finditer(
            r"\bfuzz_target\s*!\s*\(\s*\|\s*(?:mut\s+)?([A-Za-z_]\w*)\s*:\s*([^|]+)\|\s*\{",
            code_text,
        )
    )
    if len(matches) != 1:
        raise ValueError(
            f"{target_name} must contain a typed block-form fuzz_target! callback"
        )
    match = matches[0]
    prefix = code_text[:match.start()]
    if re.search(r"#\s*\[\s*(?:cfg|cfg_attr)\b", prefix):
        raise ValueError(f"conditional #[cfg] not allowed in {target_name}")
    end_brace = _scan_balanced(code_text, match.end() - 1)
    if end_brace is None:
        raise ValueError(f"unbalanced braces in fuzz_target! block of {target_name}")
    trailing = code_text[end_brace:]
    close_m = re.match(r"\s*\)\s*;", trailing)
    if not close_m:
        raise ValueError(f"malformed fuzz_target! terminator in {target_name}")
    after_ft = trailing[close_m.end():].strip()
    body = code_text[match.end():end_brace - 1]
    if re.search(r"\bstringify\s*!", body) or re.search(r"#\s*\[\s*(?:cfg|cfg_attr)\b", body):
        raise ValueError(f"cfg/stringify not allowed inside fuzz_target! body of {target_name}")
    if re.search(r"\bif\s+false\b", body):
        raise ValueError(f"dead `if false` branch not allowed in {target_name}")
    param_name = match.group(1)
    if param_name in RUST_KEYWORDS:
        raise ValueError(
            f"{target_name} callback parameter must not be a Rust keyword: {param_name!r}"
        )
    return prefix.strip(), param_name, _normalize_ws(match.group(2)), body, after_ft


def _validate_derive_arbitrary_struct(prefix, struct_name, expected_fields, target_name):
    """Validate whole-file header and unattributed `#[derive(Arbitrary, ...)] struct` fields."""
    header_re = re.compile(
        r"^#\s*!\s*\[\s*no_main\s*\]\s*"
        r"(?:use\s+arbitrary\s*::\s*Arbitrary\s*;\s*use\s+libfuzzer_sys\s*::\s*fuzz_target\s*;"
        r"|use\s+libfuzzer_sys\s*::\s*fuzz_target\s*;\s*use\s+arbitrary\s*::\s*Arbitrary\s*;)\s*"
        r"#\s*\[\s*derive\s*\(([^)]*)\)\s*\]\s*"
        rf"struct\s+{re.escape(struct_name)}\s*\{{",
        re.S,
    )
    hm = header_re.match(prefix)
    if not hm or not re.search(r"\bArbitrary\b", hm.group(1)):
        raise ValueError(f"{target_name} header must declare #[derive(Arbitrary, ...)] struct {struct_name}")
    end_struct = _scan_balanced(prefix, hm.end() - 1)
    if end_struct is None or prefix[end_struct:].strip():
        raise ValueError(f"{target_name} has unexpected items around struct {struct_name}")
    struct_body = prefix[hm.end():end_struct - 1]
    # Reject field-level attributes like `#[arbitrary(default)]` or `#[arbitrary(with = ...)]`.
    if "#" in struct_body:
        raise ValueError(
            f"{target_name} struct {struct_name} must not use field attributes (e.g. #[arbitrary(default)])"
        )
    fields = []
    for raw_field in _split_top_level_commas(struct_body):
        if not raw_field:
            continue
        fm = re.fullmatch(r"(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_]\w*)\s*:\s*(.+)", raw_field, re.S)
        if not fm:
            raise ValueError(f"{target_name} invalid struct field {raw_field!r}")
        fields.append((fm.group(1), _normalize_ws(fm.group(2))))
    if fields != expected_fields:
        raise ValueError(
            f"{target_name} struct {struct_name} fields {fields!r} != expected {expected_fields!r}"
        )


def _validate_parser_target(code_text, target_name):
    """Enforce whole-file callback structure and fuzz-input flow for production-parser targets."""
    prefix, param_name, norm_type, body, after_ft = _extract_unconditional_fuzz_target(
        code_text, target_name
    )
    if after_ft:
        raise ValueError(f"unexpected trailing items after fuzz_target! in {target_name}: {after_ft!r}")
    stmts = _split_top_level_statements(body)
    if not stmts:
        raise ValueError(f"{target_name} fuzz_target! body must not be empty")

    simple_header_re = re.compile(
        r"^#\s*!\s*\[\s*no_main\s*\]\s*use\s+libfuzzer_sys\s*::\s*fuzz_target\s*;$",
        re.S,
    )

    if target_name == "fuzz_elf_loader":
        if not simple_header_re.fullmatch(prefix):
            raise ValueError(f"{target_name} has unexpected top-level header items")
        if norm_type != "&[u8]":
            raise ValueError(f"{target_name} requires callback input type '&[u8]', got {norm_type!r}")
        expected = f"let_=kernel_core::validate_elf_image({param_name})"
        if len(stmts) != 1 or _normalize_ws(stmts[0]) != expected:
            raise ValueError(
                f"{target_name} must unconditionally call kernel_core::validate_elf_image({param_name}), got {stmts!r}"
            )
    elif target_name == "fuzz_memory_ops":
        if not simple_header_re.fullmatch(prefix):
            raise ValueError(f"{target_name} has unexpected top-level header items")
        if norm_type != "(u64,u64,u8)":
            raise ValueError(f"{target_name} requires callback input type '(u64,u64,u8)', got {norm_type!r}")
        if len(stmts) == 1:
            norm0 = _normalize_ws(stmts[0])
            expected = f"nilix_fuzz::properties::check_physical_range({param_name}.0,{param_name}.1,{param_name}.2)"
            if norm0 != expected:
                raise ValueError(f"{target_name} must pass all tuple fields to check_physical_range, got {stmts!r}")
        elif len(stmts) == 2:
            m_bind = re.fullmatch(
                rf"let\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)={re.escape(param_name)}",
                _normalize_ws(stmts[0]),
            )
            if not m_bind:
                raise ValueError(f"{target_name} unexpected tuple destructuring: {stmts[0]!r}")
            a, b, c = m_bind.groups()
            if any(var in RUST_KEYWORDS for var in (a, b, c)):
                raise ValueError(f"{target_name} tuple destructuring binds Rust keyword: {(a, b, c)!r}")
            expected = f"nilix_fuzz::properties::check_physical_range({a},{b},{c})"
            if _normalize_ws(stmts[1]) != expected:
                raise ValueError(f"{target_name} must call {expected}, got {stmts[1]!r}")
        else:
            raise ValueError(f"{target_name} has unexpected statements: {stmts!r}")
    elif target_name == "fuzz_vfs_path":
        _validate_derive_arbitrary_struct(
            prefix, norm_type, [("path", "String"), ("second", "String")], target_name
        )
        expected_stmts = [
            f"nilix_fuzz::properties::check_path(&{param_name}.path)",
            f"nilix_fuzz::properties::check_path(&{param_name}.second)",
        ]
        if [_normalize_ws(s) for s in stmts] != expected_stmts:
            raise ValueError(f"{target_name} must call check_path on both input strings, got {stmts!r}")
    elif target_name == "fuzz_network_packet":
        _validate_derive_arbitrary_struct(
            prefix, norm_type, [("protocol", "u8"), ("data", "Vec<u8>")], target_name
        )
        if re.search(r"\breturn\b|\|\|", body):
            raise ValueError(f"{target_name} must not contain early returns or closures")
        if len(stmts) != 5:
            raise ValueError(
                f"{target_name} must contain exactly 5 canonical parser statements, got {len(stmts)}"
            )
        norm_stmts = [_normalize_ws(s) for s in stmts]
        if not re.fullmatch(
            rf"let\s+data\s*=\s*&\s*{re.escape(param_name)}\s*\.\s*data\s*\[\s*\.\.\s*\]",
            stmts[0],
        ):
            raise ValueError(f"{target_name} statement 0 must bind `let data = &{param_name}.data[..];`")
        if norm_stmts[1] != "let_=net::parse_ethernet(data)":
            raise ValueError(f"{target_name} statement 1 must call net::parse_ethernet(data)")
        if norm_stmts[2] != "let_=net::parse_arp(data)":
            raise ValueError(f"{target_name} statement 2 must call net::parse_arp(data)")
        expected_ipv4 = (
            "ifletOk((_hdr,_opts,payload))=net::parse_ipv4(data){"
            "let_=net::parse_tcp_header(payload);"
            "let_=net::parse_udp_header(payload);"
            "let_=net::parse_icmp(payload);"
            "}"
        )
        if norm_stmts[3] != expected_ipv4:
            raise ValueError(f"{target_name} statement 3 IPv4 transport parse chain drifted: {stmts[3]!r}")
        expected_match = (
            f"match{param_name}.protocol{{"
            "6=>{ifletOk(hdr)=net::parse_tcp_header(data){let_=net::parse_tcp_options(data,&hdr);}}"
            "17=>{let_=net::parse_udp_header(data);}"
            "1=>{let_=net::parse_icmp(data);let_=net::icmp::parse_icmp_unchecked(data);}"
            "_=>{}"
            "}"
        )
        if norm_stmts[4] != expected_match:
            raise ValueError(f"{target_name} statement 4 protocol dispatch drifted: {stmts[4]!r}")
    else:
        raise ValueError(f"unregistered production-parser target: {target_name}")


def _validate_guest_target(code_text, target_name):
    """Enforce whole-file callback structure, imports, failure handling, and input flow for guest-e2e targets."""
    if target_name != "fuzz_syscall_qemu":
        raise ValueError(f"unregistered guest-e2e target: {target_name}")
    prefix, param_name, norm_type, body, after_ft = _extract_unconditional_fuzz_target(
        code_text, target_name
    )
    # Validate complete prefix: #![no_main], exact imports (including production parse_fuzzer_input),
    # and static EXECUTOR: OnceLock<QemuExecutor> = OnceLock::new(); with NO extra items.
    m_prefix = re.fullmatch(
        r"#\s*!\s*\[\s*no_main\s*\]\s*"
        r"use\s+libfuzzer_sys\s*::\s*fuzz_target\s*;\s*"
        r"use\s+nilix_fuzz\s*::\s*qemu_executor\s*::\s*\{([^}]+)\}\s*;\s*"
        r"use\s+std\s*::\s*sync\s*::\s*OnceLock\s*;\s*"
        r"static\s+EXECUTOR\s*:\s*OnceLock\s*<\s*QemuExecutor\s*>\s*=\s*OnceLock\s*::\s*new\s*\(\s*\)\s*;",
        prefix,
        re.S,
    )
    if not m_prefix:
        raise ValueError(f"{target_name} prefix items drifted from strict whole-file contract")
    imported = [item.strip() for item in m_prefix.group(1).split(",") if item.strip()]
    expected_imports = {"configured_executor", "parse_fuzzer_input", "ExecutionResult", "QemuExecutor"}
    if set(imported) != expected_imports or len(imported) != len(expected_imports):
        raise ValueError(
            f"{target_name} must import exact qemu_executor symbols {sorted(expected_imports)}, got {imported!r}"
        )
    if norm_type != "&[u8]":
        raise ValueError(f"{target_name} requires callback input type '&[u8]', got {norm_type!r}")
    # Validate complete trailing helper: ONLY `fn fail_boot(...) -> ! { ... }` with no extra items after it.
    m_fail = re.match(r"^fn\s+fail_boot\s*\(\s*([A-Za-z_]\w*)\s*:\s*&\s*str\s*\)\s*->\s*!\s*\{", after_ft)
    if not m_fail or m_fail.group(1) in RUST_KEYWORDS:
        raise ValueError(f"{target_name} must define only `fn fail_boot(reason: &str) -> !` after fuzz_target!")
    fail_end = _scan_balanced(after_ft, m_fail.end() - 1)
    if fail_end is None or after_ft[fail_end:].strip():
        raise ValueError(f"{target_name} has unexpected trailing items after fail_boot")
    fail_body = _normalize_ws(after_ft[m_fail.end():fail_end - 1])
    if not re.fullmatch(
        r"(?:eprintln!\(\);)?unsafe\{nix::libc::_exit\(2\)\}",
        fail_body,
    ):
        raise ValueError(
            f"{target_name} fail_boot must unconditionally log a literal message and terminate via unsafe {{ nix::libc::_exit(2) }}, got {fail_body!r}"
        )

    stmts = _split_top_level_statements(body)
    if len(stmts) != 3:
        raise ValueError(
            f"{target_name} must have exactly 3 top-level statements (init executor, parse input, match execute), got {len(stmts)}"
        )
    # Statement 0: strict OnceLock::get_or_init -> configured_executor() with NO early return,
    # NO input inspection, and ONLY literal/format! fail_boot arguments referencing the bound error variable.
    if re.search(r"\breturn\b", stmts[0]) or re.search(rf"\b{re.escape(param_name)}\b", stmts[0]):
        raise ValueError(f"{target_name} statement 0 must not return early or inspect {param_name!r}")
    m_exec = re.fullmatch(
        r"let\s+([A-Za-z_]\w*)\s*=\s*EXECUTOR\s*\.\s*get_or_init\s*\(\s*\|\|\s*\{\s*"
        r"configured_executor\s*\(\s*\)\s*\.\s*unwrap_or_else\s*\(\s*\|\s*([A-Za-z_]\w*)\s*\|\s*\{\s*"
        r"fail_boot\s*\(\s*(?:&\s*format!\s*\(([^)]*)\))?\s*\)\s*;?\s*\}\s*\)\s*\}\s*\)",
        stmts[0],
        re.S,
    )
    if not m_exec:
        raise ValueError(f"{target_name} statement 0 must strictly initialize EXECUTOR via configured_executor()")
    exec_var, init_err_var, init_fmt_args = m_exec.groups()
    if exec_var in RUST_KEYWORDS or init_err_var in RUST_KEYWORDS:
        raise ValueError(f"{target_name} statement 0 uses reserved keyword as binding")
    if init_fmt_args is not None:
        if not re.fullmatch(
            rf"(?:\s*,\s*{re.escape(init_err_var)}(?:\s*\.\s*[A-Za-z_]\w*)*)*\s*",
            init_fmt_args,
        ):
            raise ValueError(
                f"{target_name} statement 0 fail_boot format! arguments must only reference {init_err_var!r}, got {init_fmt_args!r}"
            )
    # Statement 1: decode fuzz input parameter directly (rejecting `&[]` or other constants)
    m_parse = re.fullmatch(
        rf"let\s+Ok\(\s*([A-Za-z_]\w*)\s*\)\s*=\s*parse_fuzzer_input\(\s*{re.escape(param_name)}\s*\)\s*else\s*\{{\s*return\s*;\s*\}}",
        stmts[1],
        re.S,
    )
    if not m_parse:
        raise ValueError(
            f"{target_name} statement 1 must decode {param_name!r} via `let Ok(program) = parse_fuzzer_input({param_name}) else {{ return; }};`"
        )
    prog_var = m_parse.group(1)
    if prog_var in RUST_KEYWORDS:
        raise ValueError(f"{target_name} statement 1 uses reserved keyword as binding")
    # Statement 2: match executor.execute(&program) and fail on Crash, BootFailure, Timeout, Hang, and Err.
    m_match = re.match(
        rf"match\s+{re.escape(exec_var)}\s*\.\s*execute\s*\(\s*&\s*{re.escape(prog_var)}\s*\)\s*\{{",
        stmts[2],
    )
    if not m_match:
        raise ValueError(
            f"{target_name} statement 2 must match `{exec_var}.execute(&{prog_var})`"
        )
    match_end = _scan_balanced(stmts[2], m_match.end() - 1)
    if match_end != len(stmts[2]):
        raise ValueError(f"{target_name} statement 2 has trailing tokens after match block")
    raw_match_body = stmts[2][m_match.end():match_end - 1]
    if re.search(r"\b(?:return|break|continue|loop|while|for|if|else|match|unsafe)\b", raw_match_body):
        raise ValueError(
            f"{target_name} match body must not contain control-flow or unsafe keywords: {raw_match_body!r}"
        )
    match_body = _normalize_ws(raw_match_body)
    # Enforce an exhaustive six-arm grammar with unconditional panic!/fail_boot actions
    # and logging arguments restricted strictly to each arm's bound non-keyword variable
    # (and its field accesses), blocking control-flow keywords like `panic!("{:?}", return);`.
    def _bound_args(group_ref):
        return rf"(?:,{group_ref}(?:\.[A-Za-z_]\w*)*)*"

    expected_match_re = re.compile(
        r"Ok\(ExecutionResult::Success\(([A-Za-z_]\w*)\)\)=>\{\},?"
        rf"Ok\(ExecutionResult::Crash\(([A-Za-z_]\w*)\)\)=>\{{(?:eprintln!\({_bound_args(r'\2')}\);)?panic!\({_bound_args(r'\2')}\);?\}},?"
        rf"Ok\(ExecutionResult::BootFailure\(([A-Za-z_]\w*)\)\)=>\{{(?:eprintln!\({_bound_args(r'\3')}\);)?fail_boot\(&\3\.classification\);?\}},?"
        r"Ok\(ExecutionResult::Timeout\)=>fail_boot\(\),?"
        r"Ok\(ExecutionResult::Hang\)=>panic!\(\),?"
        rf"Err\(([A-Za-z_]\w*)\)=>panic!\({_bound_args(r'\4')}\),?"
    )
    m_arms = expected_match_re.fullmatch(match_body)
    if not m_arms:
        raise ValueError(
            f"{target_name} match body must exhaustively fail on Crash/BootFailure/Timeout/Hang/Err without guards or extra arms: {match_body!r}"
        )
    if any(binding in RUST_KEYWORDS for binding in m_arms.groups()):
        raise ValueError(
            f"{target_name} match arms must not bind reserved Rust keywords: {m_arms.groups()!r}"
        )

MANDATORY_TARGET_REGRESSIONS = {
    "fuzz_cgroup_ops": {"stateful::tests::cgroup_state_machine"},
    "fuzz_futex_ops": {"stateful::tests::futex_arithmetic_differential"},
    "fuzz_ipc_message": {
        "stateful::tests::pipe_state_machine",
        "stateful::tests::heap_owner_state_machine",
    },
    "fuzz_memory_ops": {"properties::tests::physical_range_properties_regression"},
    "fuzz_scheduler": {"stateful::tests::scheduler_state_machine"},
    "fuzz_signal_delivery": {"stateful::tests::signal_state_machine"},
    "fuzz_syscall": {"stateful::tests::syscall_address_differential"},
    "fuzz_vfs_path": {"properties::tests::path_properties_regression"},
}

MANDATORY_ADDITIONAL_REQUIRED_TESTS = {
    "stateful::tests::cgroup_hierarchy_rejection_rolls_back",
    "stateful::tests::concurrent_pid_admission_never_exceeds_limit",
    "stateful::tests::failed_heap_growth_preserves_owner_ledger",
    "stateful::tests::hostile_signal_context_properties",
}


def validate_contract(root, contract):
    if contract.get("version") != 1:
        raise ValueError("unknown coverage contract version")
    targets = contract["targets"]
    cargo_bins = tomllib.loads((root / "fuzz/Cargo.toml").read_text())["bin"]
    registered_paths = {}
    for entry in cargo_bins:
        bin_name = entry.get("name")
        bin_path = entry.get("path")
        if not isinstance(bin_name, str) or not bin_name or not isinstance(bin_path, str) or not bin_path:
            raise ValueError("Cargo [[bin]] entry missing valid name or path")
        if bin_name in registered_paths:
            raise ValueError(f"duplicate Cargo [[bin]] entry: {bin_name}")
        registered_paths[bin_name] = bin_path
    registered = set(registered_paths)
    sources = {p.stem for p in (root / "fuzz/fuzz_targets").glob("*.rs")}
    if set(targets) != registered or registered != sources:
        raise ValueError("every Cargo target and target source needs a coverage classification")
    matrix = re.findall(r"^\s+target: \[([^\]]+)\]$", (root / ".github/workflows/fuzz.yml").read_text(), re.M)
    if len(matrix) != 1:
        raise ValueError("ambiguous or missing campaign matrix")
    scheduled = [name.strip() for name in matrix[0].split(",")]
    expected = {n for n, t in targets.items() if t["campaign"]}
    if len(scheduled) != len(set(scheduled)) or set(scheduled) != expected:
        raise ValueError("scheduled campaigns drifted from coverage contract")
    required = set(contract["additional_required_tests"])
    declared_component_oracles = {}
    for name, entry in targets.items():
        source = (root / entry["source"]).resolve()
        expected_source = (root / "fuzz/fuzz_targets" / (name + ".rs")).resolve()
        cargo_source = (root / "fuzz" / registered_paths[name]).resolve()
        if source != expected_source or cargo_source != expected_source or not source.is_file():
            raise ValueError("target source mismatch")
        if entry["level"] not in {"production-component", "production-parser", "guest-e2e", "model-only"}:
            raise ValueError("unknown coverage level")
        code_text = strip_rust_comments_and_strings(_read_rust_source_strict(source))
        if entry["campaign"] and (
            entry["level"] == "model-only"
            or any(token in code_text for token in FORBIDDEN_MODEL_TOKENS)
        ):
            raise ValueError("model-only target must not count as a production campaign")
        if entry["level"] == "production-component":
            raw_oracles = entry["oracle"]
            if isinstance(raw_oracles, str):
                oracles = [raw_oracles]
            elif isinstance(raw_oracles, list):
                oracles = raw_oracles
            else:
                raise ValueError("component target oracle must be a string or list of strings")
            if not oracles or not all(isinstance(item, str) for item in oracles):
                raise ValueError("component target oracle entries must be non-empty strings")
            if len(oracles) != len(set(oracles)) or not entry["regressions"]:
                raise ValueError("component target is disconnected from its regression oracle")
            direct_calls = _extract_direct_oracle_calls(code_text)
            for raw_oracle in oracles:
                if not raw_oracle.startswith("real:"):
                    raise ValueError("component target oracle must start with real:")
                oracle = raw_oracle.removeprefix("real:")
                if not re.fullmatch(r"[A-Za-z_]\w*", oracle):
                    raise ValueError(f"invalid oracle identifier: {oracle!r}")
                if oracle not in direct_calls:
                    raise ValueError("component target is disconnected from its regression oracle")
            declared_component_oracles[name] = set(oracles)
        elif entry["level"] == "production-parser":
            _validate_parser_target(code_text, name)
        elif entry["level"] == "guest-e2e":
            _validate_guest_target(code_text, name)
        required.update(entry["regressions"])
    for target_name in MANDATORY_PARSER_CALLS:
        entry = targets.get(target_name)
        if not entry or not entry.get("campaign") or entry.get("level") != "production-parser":
            raise ValueError(f"mandatory production-parser contract drifted for {target_name}")
    for target_name in MANDATORY_GUEST_CALLS:
        entry = targets.get(target_name)
        if not entry or not entry.get("campaign") or entry.get("level") != "guest-e2e":
            raise ValueError(f"mandatory guest-e2e contract drifted for {target_name}")
    for target_name, mandatory_oracles in MANDATORY_PRODUCTION_ORACLES.items():
        entry = targets.get(target_name)
        if (
            not entry
            or not entry.get("campaign")
            or entry.get("level") != "production-component"
            or not mandatory_oracles <= declared_component_oracles.get(target_name, set())
        ):
            raise ValueError(
                f"mandatory production target/oracle contract drifted for {target_name}: "
                f"expected {sorted(mandatory_oracles)}"
            )
    if not required or any(name.startswith("mock_kernel::") for name in required):
        raise ValueError("required tests must exercise production oracles")
    for target_name, mandatory_regs in MANDATORY_TARGET_REGRESSIONS.items():
        entry = targets.get(target_name)
        target_regs = set(entry["regressions"]) if entry else set()
        if not entry or not mandatory_regs <= target_regs:
            raise ValueError(
                f"mandatory target regressions drifted for {target_name}: "
                f"expected {sorted(mandatory_regs)}, got {sorted(target_regs)}"
            )
    additional_regs = set(contract["additional_required_tests"])
    missing_additional = MANDATORY_ADDITIONAL_REQUIRED_TESTS - additional_regs
    if missing_additional:
        raise ValueError(
            f"mandatory additional required tests missing from contract: {sorted(missing_additional)}"
        )
    return required


def verify_events(output, required):
    passed = set()
    suites = []
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") == "test" and event.get("event") == "ok":
            name = event["name"]
            if name in passed:
                raise ValueError(f"duplicate test result: {name}")
            passed.add(name)
        if event.get("type") == "test" and event.get("event") in {"failed", "ignored"}:
            raise ValueError(f"failed/ignored test: {event.get('name')}")
        if event.get("type") == "suite" and event.get("event") in {"ok", "failed"}:
            suites.append(event)
    if len(suites) != 1 or suites[0]["event"] != "ok" or suites[0].get("failed") != 0:
        raise ValueError("missing or failed terminal test suite")
    if not required <= passed or suites[0].get("passed") != len(passed):
        raise ValueError(f"missing/count-mismatched tests: {sorted(required - passed)}")
    return sorted(passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", action="store_true")
    args = parser.parse_args()
    contract = json.loads((ROOT / "fuzz/coverage.json").read_text())
    report = {"status": "failed", "targets": contract["targets"]}
    status = 1
    try:
        required = validate_contract(ROOT, contract)
        manifest = "fuzz/Cargo.toml"
        if args.models:
            manifest = "tools/concurrency_models/Cargo.toml"
            required = {"tests::publication_cannot_be_hidden_by_a_stale_conclusive_scan",
                        "tests::concurrent_publications_are_not_lost"}
            report = {"status": "failed", "scope": "production StealHint; Loom preemption bound 2"}
        result = subprocess.run([
            "cargo", "+nightly-2025-12-08", "test", "--locked", "--manifest-path", manifest,
            "--target", "x86_64-unknown-linux-gnu", "--lib", "--", "--format=json", "-Z", "unstable-options",
        ], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(result.stdout, end="")
        if result.returncode:
            raise ValueError(f"cargo tests failed: {result.returncode}")
        report["passed"] = verify_events(result.stdout, required)
        report["required"] = sorted(required)
        report["status"] = "passed"
        status = 0
    except (ValueError, KeyError, OSError) as error:
        report["error"] = str(error)
        print(f"coverage contract failed: {error}", file=sys.stderr)
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
