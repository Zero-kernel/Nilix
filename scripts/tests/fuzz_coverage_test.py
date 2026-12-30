import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from scripts.tools.fuzz_coverage import ROOT, validate_contract, verify_events

EXPECTED_REQUIRED_TESTS = {
    "properties::tests::path_properties_regression",
    "properties::tests::physical_range_properties_regression",
    "stateful::tests::cgroup_hierarchy_rejection_rolls_back",
    "stateful::tests::cgroup_state_machine",
    "stateful::tests::concurrent_pid_admission_never_exceeds_limit",
    "stateful::tests::failed_heap_growth_preserves_owner_ledger",
    "stateful::tests::futex_arithmetic_differential",
    "stateful::tests::heap_owner_state_machine",
    "stateful::tests::hostile_signal_context_properties",
    "stateful::tests::pipe_state_machine",
    "stateful::tests::scheduler_state_machine",
    "stateful::tests::signal_state_machine",
    "stateful::tests::syscall_address_differential",
}


class FuzzCoverageTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads((ROOT / "fuzz/coverage.json").read_text())

    def test_checked_in_contract(self):
        self.assertEqual(validate_contract(ROOT, self.contract), EXPECTED_REQUIRED_TESTS)

    def test_missing_classification_rejected(self):
        del self.contract["targets"]["fuzz_syscall"]
        with self.assertRaises(ValueError):
            validate_contract(ROOT, self.contract)

    def test_model_campaign_rejected(self):
        self.contract["targets"]["fuzz_syscall"]["level"] = "model-only"
        with self.assertRaises(ValueError):
            validate_contract(ROOT, self.contract)

    def test_matrix_drift_rejected(self):
        self.contract["targets"]["fuzz_syscall"]["campaign"] = False
        with self.assertRaises(ValueError):
            validate_contract(ROOT, self.contract)

    def test_disconnected_ipc_oracle_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp)
            (temp_root / "fuzz").mkdir(parents=True)
            shutil.copy2(ROOT / "fuzz/Cargo.toml", temp_root / "fuzz/Cargo.toml")
            shutil.copytree(ROOT / "fuzz/fuzz_targets", temp_root / "fuzz/fuzz_targets")
            (temp_root / ".github/workflows").mkdir(parents=True)
            shutil.copy2(
                ROOT / ".github/workflows/fuzz.yml",
                temp_root / ".github/workflows/fuzz.yml",
            )
            target_file = temp_root / "fuzz/fuzz_targets/fuzz_ipc_message.rs"
            original = target_file.read_text()
            for call in ("heap_owner_sequence", "pipe_sequence"):
                stripped = "\n".join(
                    line for line in original.splitlines() if call not in line
                ) + "\n"
                target_file.write_text(stripped)
                with self.subTest(mode="removed", call=call), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)

                line_commented = "\n".join(
                    f"// {line}" if call in line else line
                    for line in original.splitlines()
                ) + "\n"
                target_file.write_text(line_commented)
                with self.subTest(mode="line_comment", call=call), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)

                block_commented = "\n".join(
                    f"/* {line} */" if call in line else line
                    for line in original.splitlines()
                ) + "\n"
                target_file.write_text(block_commented)
                with self.subTest(mode="block_comment", call=call), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)

                in_string = "\n".join(
                    f'let _ = "{line.strip()}";' if call in line else line
                    for line in original.splitlines()
                ) + "\n"
                target_file.write_text(in_string)
                with self.subTest(mode="string_literal", call=call), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)

                for mode, replacement in (
                    ("cfg_test", f"#[cfg(test)]\n{original_line}" if (original_line := next(l for l in original.splitlines() if call in l)) else ""),
                    ("cfg_any", f"#[cfg(any())]\n{original_line}"),
                    ("unused_fn", f"fn _unused(data: &[u8]) {{ {original_line.strip()} }}"),
                    ("attributed_unused_fn", f"#[allow(dead_code)]\nfn helper(data: &[u8]) {{\n    {original_line.strip()}\n}}"),
                    ("if_false", f"if false {{\n    {original_line.strip()}\n}}"),
                    ("unused_closure", f"let _unused = || {original_line.strip().rstrip(';')};"),
                    ("stringify_paren", f"let _ = stringify!({original_line.strip()});"),
                    ("stringify_brace", f"let _ = stringify! {{\n    {original_line.strip()}\n}};"),
                    ("early_return", f"return;\n{original_line}"),
                    ("block_early_return", f"{{ return; }}\n{original_line}"),
                    ("guarded_early_return", f"if !data.is_empty() {{ return; }}\n{original_line}"),
                    ("cfg_not_test_return", f"#[cfg(not(test))]\nreturn;\n{original_line}"),
                    ("empty_slice_arg", "nilix_fuzz::stateful::heap_owner_sequence(&[]);" if call == "heap_owner_sequence" else "nilix_fuzz::stateful::pipe_sequence(0, &[]);"),
                    ("empty_op_stream_with_data_ref", "nilix_fuzz::stateful::heap_owner_sequence(&data[..0]);" if call == "heap_owner_sequence" else "nilix_fuzz::stateful::pipe_sequence(data.first().copied().unwrap_or(0), &[]);"),
                    ("diverging_aux_arg", "nilix_fuzz::stateful::heap_owner_sequence(std::process::exit(0));" if call == "heap_owner_sequence" else "nilix_fuzz::stateful::pipe_sequence(std::process::exit(0), data);"),
                    ("byte_quote_desync", f'let _ = b\'"\'; let _ = "{original_line.strip()}";'),
                ):
                    mutated_src = "\n".join(
                        replacement if call in line else line
                        for line in original.splitlines()
                    ) + "\n"
                    target_file.write_text(mutated_src)
                    with self.subTest(mode=mode, call=call), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)

            # Whole-file bypasses: conditional #[cfg(test)] callback + active #[cfg(not(test))] callback,
            # and local `mod stateful` shadowing real production oracle must both be rejected.
            for whole_mode, fake_src in (
                (
                    "cfg_dual_callback",
                    "#![no_main]\n"
                    "use libfuzzer_sys::fuzz_target;\n"
                    "#[cfg(test)]\n"
                    "fuzz_target!(|data: &[u8]| {\n"
                    "    nilix_fuzz::stateful::heap_owner_sequence(data);\n"
                    "    nilix_fuzz::stateful::pipe_sequence(data.first().copied().unwrap_or(0), data);\n"
                    "});\n"
                    "#[cfg(not(test))]\n"
                    "fuzz_target!(|data: &[u8]| nilix_fuzz::stateful::pipe_sequence(data.first().copied().unwrap_or(0), data));\n",
                ),
                (
                    "local_mod_stateful_shadow",
                    "#![no_main]\n"
                    "use libfuzzer_sys::fuzz_target;\n"
                    "mod stateful {\n"
                    "    pub use nilix_fuzz::stateful::pipe_sequence;\n"
                    "    pub fn heap_owner_sequence(_data: &[u8]) {}\n"
                    "}\n"
                    "fuzz_target!(|data: &[u8]| {\n"
                    "    stateful::heap_owner_sequence(data);\n"
                    "    stateful::pipe_sequence(data.first().copied().unwrap_or(0), data);\n"
                    "});\n",
                ),
                (
                    "oversized_slice_input_type",
                    "#![no_main]\n"
                    "use libfuzzer_sys::fuzz_target;\n"
                    "fuzz_target!(|data: [u8; 8192]| {\n"
                    "    nilix_fuzz::stateful::heap_owner_sequence(data);\n"
                    "    nilix_fuzz::stateful::pipe_sequence(data.first().copied().unwrap_or(0), data);\n"
                    "});\n",
                ),
                (
                    "untyped_callback_param",
                    "#![no_main]\n"
                    "use libfuzzer_sys::fuzz_target;\n"
                    "fuzz_target!(|data| {\n"
                    "    nilix_fuzz::stateful::heap_owner_sequence(data);\n"
                    "    nilix_fuzz::stateful::pipe_sequence(data.first().copied().unwrap_or(0), data);\n"
                    "});\n",
                ),
            ):
                target_file.write_text(fake_src)
                with self.subTest(mode=whole_mode), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)

            # Oversized or extra tuple fields on tuple-typed targets (e.g. fuzz_syscall, fuzz_futex_ops)
            # must be rejected so Arbitrary decoding cannot silently starve the production oracle.
            target_file.write_text(original)
            for tuple_target, bad_src in (
                (
                    "fuzz_syscall.rs",
                    "#![no_main]\n"
                    "use libfuzzer_sys::fuzz_target;\n"
                    "fuzz_target!(|input: (u64, u64, [u8; 8192])| {\n"
                    "    nilix_fuzz::stateful::syscall_address(input.0, input.1);\n"
                    "});\n",
                ),
                (
                    "fuzz_futex_ops.rs",
                    "#![no_main]\n"
                    "use libfuzzer_sys::fuzz_target;\n"
                    "fuzz_target!(|input: (u32, u32, u8)| {\n"
                    "    nilix_fuzz::stateful::futex_word(input.0, input.1);\n"
                    "});\n",
                ),
            ):
                tf = temp_root / "fuzz/fuzz_targets" / tuple_target
                orig_tf = tf.read_text()
                try:
                    tf.write_text(bad_src)
                    with self.subTest(tuple_target=tuple_target), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)
                finally:
                    tf.write_text(orig_tf)

            # Swapping regression lists between targets must be rejected even when global test set matches.
            swapped_regs = copy.deepcopy(self.contract)
            swapped_regs["targets"]["fuzz_ipc_message"]["regressions"], swapped_regs["targets"]["fuzz_syscall"]["regressions"] = (
                swapped_regs["targets"]["fuzz_syscall"]["regressions"],
                swapped_regs["targets"]["fuzz_ipc_message"]["regressions"],
            )
            with self.assertRaises(ValueError):
                validate_contract(temp_root, swapped_regs)

            # Replacing production-parser or guest-e2e targets with model-only implementations
            # (such as BuddyAllocatorHarness) or empty callbacks must be rejected.
            buddy_src = (temp_root / "fuzz/fuzz_targets/fuzz_buddy_allocator.rs").read_text()
            empty_cb = "#![no_main]\nuse libfuzzer_sys::fuzz_target;\nfuzz_target!(|_data: &[u8]| {});\n"
            for prod_target in (
                "fuzz_elf_loader.rs",
                "fuzz_memory_ops.rs",
                "fuzz_network_packet.rs",
                "fuzz_vfs_path.rs",
                "fuzz_syscall_qemu.rs",
            ):
                tf = temp_root / "fuzz/fuzz_targets" / prod_target
                orig_tf = tf.read_text()
                try:
                    for mode, replacement_src in (("buddy_model", buddy_src), ("empty_cb", empty_cb)):
                        tf.write_text(replacement_src)
                        with self.subTest(prod_target=prod_target, mode=mode), self.assertRaises(ValueError):
                            validate_contract(temp_root, self.contract)
                finally:
                    tf.write_text(orig_tf)

            # Disconnected parser and guest-e2e implementations (unused closure, empty input slice,
            # or unconditional early return before executor.execute) must be rejected.
            elf_path = temp_root / "fuzz/fuzz_targets/fuzz_elf_loader.rs"
            orig_elf = elf_path.read_text()
            try:
                for mode, bad_elf in (
                    (
                        "elf_unused_closure",
                        "#![no_main]\nuse libfuzzer_sys::fuzz_target;\n"
                        "fuzz_target!(|data: &[u8]| {\n"
                        "    let _ = || kernel_core::validate_elf_image(data);\n"
                        "});\n",
                    ),
                    (
                        "elf_empty_slice",
                        "#![no_main]\nuse libfuzzer_sys::fuzz_target;\n"
                        "fuzz_target!(|_data: &[u8]| {\n"
                        "    let _ = kernel_core::validate_elf_image(&[]);\n"
                        "});\n",
                    ),
                    (
                        "elf_inactive_plus_expr_callback",
                        "#![no_main]\nuse libfuzzer_sys::fuzz_target;\n"
                        "#[cfg(any())]\n"
                        "fuzz_target!(|data: &[u8]| {\n"
                        "    let _ = kernel_core::validate_elf_image(data);\n"
                        "});\n"
                        "#[cfg(not(any()))]\n"
                        "fuzz_target!(|_data| ());\n",
                    ),
                    (
                        "elf_keyword_callback_param",
                        orig_elf.replace("data", "return"),
                    ),
                ):
                    elf_path.write_text(bad_elf)
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)
                # Bare CR inside a Rust line comment creates a lexer divergence vs universal newlines.
                elf_path.write_bytes(
                    b"#![no_main]\nuse libfuzzer_sys::fuzz_target;\n"
                    b"fuzz_target!(|data: &[u8]| {\n"
                    b"// note\r    let _ = kernel_core::validate_elf_image(data);\n"
                    b"});\n"
                )
                with self.subTest(mode="elf_bare_cr_comment"), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)
            finally:
                elf_path.write_text(orig_elf)

            # Component target with Rust keyword as callback parameter or let-binding must be rejected.
            sig_path = temp_root / "fuzz/fuzz_targets/fuzz_signal_delivery.rs"
            orig_sig = sig_path.read_text()
            try:
                for mode, bad_sig in (
                    ("signal_keyword_param", orig_sig.replace("data", "fn")),
                    (
                        "signal_keyword_let_binding",
                        orig_sig.replace(
                            "nilix_fuzz::stateful::signal_sequence(data);",
                            "let fn = nilix_fuzz::stateful::signal_sequence(data);",
                        ),
                    ),
                ):
                    sig_path.write_text(bad_sig)
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)
            finally:
                sig_path.write_text(orig_sig)

            # cgroup_sequence must pass zero initial count and an input-derived u64 limit.
            cgroup_path = temp_root / "fuzz/fuzz_targets/fuzz_cgroup_ops.rs"
            orig_cgroup = cgroup_path.read_text()
            try:
                for mode, bad_cgroup in (
                    (
                        "cgroup_nonzero_initial_and_zero_limit",
                        orig_cgroup.replace(
                            "0, data.first().copied().unwrap_or(0) as u64, data",
                            "1000, 0, data",
                        ),
                    ),
                    (
                        "cgroup_constant_zero_limit",
                        orig_cgroup.replace(
                            "data.first().copied().unwrap_or(0) as u64",
                            "0",
                        ),
                    ),
                    (
                        "cgroup_missing_u64_cast",
                        orig_cgroup.replace(
                            "data.first().copied().unwrap_or(0) as u64",
                            "data.first().copied().unwrap_or(0)",
                        ),
                    ),
                    (
                        "cgroup_glued_asu64_cast",
                        orig_cgroup.replace(
                            "as u64",
                            "asu64",
                        ),
                    ),
                ):
                    cgroup_path.write_text(bad_cgroup)
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)
            finally:
                cgroup_path.write_text(orig_cgroup)

            net_path = temp_root / "fuzz/fuzz_targets/fuzz_network_packet.rs"
            orig_net = net_path.read_text()
            try:
                for mode, bad_net in (
                    (
                        "net_rebind_empty_slice",
                        orig_net.replace(
                            "let data = &input.data[..];",
                            "let data = &input.data[..];\n    let data: &[u8] = &[];",
                        ),
                    ),
                    (
                        "net_tcp_empty_slice",
                        orig_net.replace(
                            "net::parse_tcp_header(payload)",
                            "net::parse_tcp_header(&[])",
                        ).replace(
                            "net::parse_tcp_header(data)",
                            "net::parse_tcp_header(&[])",
                        ),
                    ),
                    (
                        "net_arbitrary_default_field",
                        orig_net.replace(
                            "data: Vec<u8>,",
                            "#[arbitrary(default)]\n    data: Vec<u8>,",
                        ),
                    ),
                ):
                    net_path.write_text(bad_net)
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)
            finally:
                net_path.write_text(orig_net)

            vfs_path = temp_root / "fuzz/fuzz_targets/fuzz_vfs_path.rs"
            orig_vfs = vfs_path.read_text()
            try:
                vfs_path.write_text(
                    orig_vfs.replace("path: String,", "#[arbitrary(default)]\n    path: String,")
                )
                with self.subTest(mode="vfs_arbitrary_default_field"), self.assertRaises(ValueError):
                    validate_contract(temp_root, self.contract)
            finally:
                vfs_path.write_text(orig_vfs)

            qemu_path = temp_root / "fuzz/fuzz_targets/fuzz_syscall_qemu.rs"
            orig_qemu = qemu_path.read_text()
            try:
                for mode, bad_qemu in (
                    (
                        "qemu_empty_slice",
                        orig_qemu.replace("parse_fuzzer_input(data)", "parse_fuzzer_input(&[])"),
                    ),
                    (
                        "qemu_early_return_before_execute",
                        orig_qemu.replace("match executor.execute(&program) {", "return;\n    match executor.execute(&program) {"),
                    ),
                    (
                        "qemu_early_return_in_init",
                        orig_qemu.replace(
                            "let executor = EXECUTOR.get_or_init(|| {",
                            "let executor = { if !data.is_empty() { return; } EXECUTOR.get_or_init(|| {",
                        ).replace(
                            "    });",
                            "    }) };",
                            1,
                        ),
                    ),
                    (
                        "qemu_local_decoder_after_fail_boot",
                        orig_qemu.replace("parse_fuzzer_input, ", "")
                        + "\nfn parse_fuzzer_input(_data: &[u8]) -> Result<(), ()> { Err(()) }\n",
                    ),
                    (
                        "qemu_discarded_execution_failures",
                        orig_qemu[:orig_qemu.index("match executor.execute(&program) {")]
                        + "match executor.execute(&program) {\n"
                        + "        Ok(ExecutionResult::Success(_)) => {}\n"
                        + "        _ => {}\n"
                        + "    }\n});\n"
                        + orig_qemu[orig_qemu.index("fn fail_boot"):],
                    ),
                    (
                        "qemu_guarded_wildcard_before_arms",
                        orig_qemu.replace(
                            "match executor.execute(&program) {",
                            "match executor.execute(&program) {\n        _ if !data.is_empty() => {}",
                        ),
                    ),
                    (
                        "qemu_crash_panic_in_unused_closure",
                        orig_qemu.replace(
                            'panic!("kernel/QEMU crash: {}", info.classification);',
                            'let _ = || panic!("kernel/QEMU crash: {}", info.classification);',
                        ),
                    ),
                    (
                        "qemu_crash_panic_only_in_debug_assertions",
                        orig_qemu.replace(
                            'panic!("kernel/QEMU crash: {}", info.classification);',
                            'if cfg!(debug_assertions) { panic!("kernel/QEMU crash: {}", info.classification); }',
                        ),
                    ),
                    (
                        "qemu_conditional_exit_2_fallback_exit_0",
                        orig_qemu.replace(
                            "unsafe { nix::libc::_exit(2) }",
                            "if cfg!(debug_assertions) { unsafe { nix::libc::_exit(2) } } else { unsafe { nix::libc::_exit(0) } }",
                        ),
                    ),
                    (
                        "qemu_guarded_arm_after_timeout",
                        orig_qemu.replace(
                            "Ok(ExecutionResult::Hang) =>",
                            "_ if !data.is_empty() => (),\n        Ok(ExecutionResult::Hang) =>",
                        ),
                    ),
                    (
                        "qemu_guarded_arm_after_hang",
                        orig_qemu.replace(
                            "Err(error) =>",
                            'Err(error) if !data.is_empty() => eprintln!("{error:#}"),\n        Err(error) =>',
                        ),
                    ),
                    (
                        "qemu_side_effect_in_fail_boot_logging",
                        orig_qemu.replace(
                            'eprintln!("QEMU boot failure; campaign incomplete: {reason}");',
                            'eprintln!("{reason} {}", !reason.is_empty() && std::process::exit(0));',
                        ),
                    ),
                    (
                        "qemu_setup_failure_conditional_exit",
                        orig_qemu.replace(
                            'fail_boot(&format!("executor setup failed: {error:#}"));',
                            'fail_boot(&if cfg!(debug_assertions) { format!("executor setup failed: {error:#}") } else { unsafe { nix::libc::_exit(0) } });',
                        ),
                    ),
                    (
                        "qemu_crash_panic_return_keyword",
                        orig_qemu.replace(
                            'panic!("kernel/QEMU crash: {}", info.classification);',
                            'panic!("{:?}", return);',
                        ),
                    ),
                    (
                        "qemu_crash_eprintln_return_keyword",
                        orig_qemu.replace(
                            'eprintln!("{}\\n{}", info.serial_log, info.qemu_stderr);',
                            'eprintln!("{:?}", return);',
                            1,
                        ),
                    ),
                    (
                        "qemu_keyword_callback_param",
                        orig_qemu.replace("|data: &[u8]|", "|return: &[u8]|").replace(
                            "parse_fuzzer_input(data)", "parse_fuzzer_input(return)"
                        ),
                    ),
                    (
                        "qemu_reserved_abstract_binding",
                        orig_qemu.replace("Success(_coverage)", "Success(abstract)"),
                    ),
                ):
                    qemu_path.write_text(bad_qemu)
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        validate_contract(temp_root, self.contract)
            finally:
                qemu_path.write_text(orig_qemu)

            # Swapping Cargo [[bin]] paths between production and model-only targets must be rejected.
            target_file.write_text(original)
            cargo_toml = temp_root / "fuzz/Cargo.toml"
            orig_cargo = cargo_toml.read_text()
            swapped_cargo = orig_cargo.replace(
                'path = "fuzz_targets/fuzz_ipc_message.rs"',
                'path = "__SWAP_IPC__"',
            ).replace(
                'path = "fuzz_targets/fuzz_page_table_ops.rs"',
                'path = "fuzz_targets/fuzz_ipc_message.rs"',
            ).replace(
                'path = "__SWAP_IPC__"',
                'path = "fuzz_targets/fuzz_page_table_ops.rs"',
            )
            cargo_toml.write_text(swapped_cargo)
            with self.assertRaises(ValueError):
                validate_contract(temp_root, self.contract)
            # Duplicate [[bin]] entry must also be rejected.
            cargo_toml.write_text(
                orig_cargo + '\n[[bin]]\nname = "fuzz_ipc_message"\npath = "fuzz_targets/fuzz_ipc_message.rs"\n'
            )
            with self.assertRaises(ValueError):
                validate_contract(temp_root, self.contract)
            cargo_toml.write_text(orig_cargo)

            # Simultaneous removal from BOTH target source and coverage.json must still be rejected.
            stripped_heap = "\n".join(
                line for line in original.splitlines() if "heap_owner_sequence" not in line
            ) + "\n"
            target_file.write_text(stripped_heap)
            dropped_oracle = copy.deepcopy(self.contract)
            dropped_oracle["targets"]["fuzz_ipc_message"]["oracle"] = ["real:pipe_sequence"]
            with self.assertRaises(ValueError):
                validate_contract(temp_root, dropped_oracle)
            dropped_both = copy.deepcopy(dropped_oracle)
            dropped_both["targets"]["fuzz_ipc_message"]["regressions"] = ["stateful::tests::pipe_state_machine"]
            with self.assertRaises(ValueError):
                validate_contract(temp_root, dropped_both)

        for bad_oracle in (
            ["real:pipe_sequence", "real:pipe_sequence"],
            {"real:pipe_sequence": True, "real:heap_owner_sequence": True},
            ["real:pipe_sequence", {}],
            ["real:pipe_sequence", []],
            [],
        ):
            mutated = copy.deepcopy(self.contract)
            mutated["targets"]["fuzz_ipc_message"]["oracle"] = bad_oracle
            with self.subTest(bad_oracle=bad_oracle), self.assertRaises(ValueError):
                validate_contract(ROOT, mutated)

    def test_real_pass_required(self):
        events = [{"type": "test", "event": "ok", "name": "required"},
                  {"type": "suite", "event": "ok", "passed": 1, "failed": 0}]
        encode = lambda seq: "\n".join(map(json.dumps, seq))
        self.assertEqual(verify_events(encode(events), {"required"}), ["required"])
        for bad in [[], events[:1], events[1:], events + events, events[:-1],
                    [{"type": "suite", "event": "ok", "passed": 0, "failed": 0}]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_events(encode(bad), {"required"})
        for verdict in ["ignored", "failed"]:
            bad = copy.deepcopy(events)
            bad[0]["event"] = verdict
            with self.assertRaises(ValueError):
                verify_events(encode(bad), {"required"})
