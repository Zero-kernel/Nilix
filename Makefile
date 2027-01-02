.PHONY: all build build-shell run run-shell run-shell-gui run-blk run-blk-serial run-smp run-smp-debug ensure-ext3-image clean lint-release lint-smap lint-klog-internals lint-fetch-add lint-repr-c-copy lint-fallible lint-fallible-selftest lint-quota-maps lint-quota-maps-selftest abi-check lint test test-hosted-subcrates test-ext3 test-ring3-mm test-strict test-strict-smp4 boot-check boot-rollback-gate kernel-rolling-gate distro-validate declarative-blocks-gate musl-check test-smp test-smp-4core test-smp-extended test-smp-32core stress-test-selftest stress-test stress-test-extended build-stress-runner build-stress run-stress build-conformance-runner build-conformance conformance-libc-test conformance-ltp build-busybox-init build-busybox build-dynamic-busybox busybox-gate dynamic-gate tcc-gate gcc-gate nginx-gate userspace-rootfs-gate userspace-selfhost-tcc-gate userspace-selfhost-gcc-gate userspace-selfhost-rust-gate perf-baseline test-perf test-megatest test-security-mitigations test-melting test-comprehensive test-quick fmt fmt-check clippy hooks afl-seeds afl-fuzz afl-fuzz-parallel afl-triage build-fuzz-runner run-fuzz-runner build-kcov-runner build-kcov run-kcov test-kcov build-syz-fuzzer build-syz-executor run-syz-fuzz test-syz

OVMF_PATH = $(shell \
	if [ -f /usr/share/qemu/OVMF.fd ]; then \
		echo /usr/share/qemu/OVMF.fd; \
	elif [ -f /usr/share/ovmf/OVMF.fd ]; then \
		echo /usr/share/ovmf/OVMF.fd; \
	elif [ -f /usr/share/OVMF/OVMF_CODE.fd ]; then \
		echo /usr/share/OVMF/OVMF_CODE.fd; \
	elif [ -f /usr/share/edk2/ovmf/OVMF_CODE.fd ]; then \
		echo /usr/share/edk2/ovmf/OVMF_CODE.fd; \
	else \
		find /usr/share/OVMF/ -type f -name "OVMF_CODE*.fd" 2>/dev/null | head -n 1; \
	fi)
QEMU = qemu-system-x86_64
QEMU_ESP ?= esp
# Resolve caller-supplied paths once, before changing into a Cargo workspace.
# Use `$(value ...)` and export resolved paths to recipes so literal `$` or `"`
# characters in `CARGO_TARGET_DIR` are preserved verbatim without shell expansion.
RAW_CARGO_TARGET_DIR := $(value CARGO_TARGET_DIR)
CARGO_OUTPUT := $(if $(RAW_CARGO_TARGET_DIR),$(if $(filter /%,$(firstword $(RAW_CARGO_TARGET_DIR))),,$(CURDIR)/)$(RAW_CARGO_TARGET_DIR))
NILIX_USERSPACE_TARGET := $(or $(CARGO_OUTPUT),$(CURDIR)/userspace/target)
NILIX_SYSTEM_TARGET := $(or $(CARGO_OUTPUT),$(CURDIR)/userspace/system/target)
export NILIX_USERSPACE_TARGET
export NILIX_SYSTEM_TARGET
ESP_DIR = $(shell pwd)/esp/EFI/BOOT
KERNEL_LD = $(shell pwd)/kernel/kernel.ld
KERNEL_FEATURES ?= retpoline
MUSL_TARGET_DIR := kernel-target/musl
MUSL_KERNEL := $(MUSL_TARGET_DIR)/x86_64-unknown-none/release/kernel
# RF180-59 FIX: the feature artifact's final package/boot input is isolated too.
MUSL_ESP := $(MUSL_TARGET_DIR)/esp
MUSL_ESP_DIR := $(CURDIR)/$(MUSL_ESP)/EFI/BOOT
MITIGATION_TARGET_DIR := kernel-target/mitigation
MITIGATION_BOOT_TARGET_DIR := bootloader-target/mitigation
MITIGATION_KERNEL := $(MITIGATION_TARGET_DIR)/x86_64-unknown-none/release/kernel
MITIGATION_ESP := $(MITIGATION_TARGET_DIR)/esp
MITIGATION_BUILD_JSON := $(MITIGATION_TARGET_DIR)/build-command.json
MITIGATION_INPUT_MANIFEST ?=
MITIGATION_REVISION ?=
MITIGATION_ARTIFACTS ?= .validation/mitigation
MITIGATION_TIMEOUT ?= 900
.PHONY: build-mitigation-probe
STRESS_TARGET_DIR := kernel-target/stress
STRESS_KERNEL := $(STRESS_TARGET_DIR)/x86_64-unknown-none/release/kernel
STRESS_ESP := esp-stress
STRESS_ESP_DIR := $(CURDIR)/$(STRESS_ESP)/EFI/BOOT
STRESS_RUNNER_USER := userspace/stress_runner.elf
STRESS_RUNNER_EMBEDDED := kernel/src/stress_runner.elf
CONFORMANCE_TARGET_DIR := kernel-target/conformance
CONFORMANCE_KERNEL := $(CONFORMANCE_TARGET_DIR)/x86_64-unknown-none/release/kernel
CONFORMANCE_ESP := esp-conformance
CONFORMANCE_ESP_DIR := $(CURDIR)/$(CONFORMANCE_ESP)/EFI/BOOT
CONFORMANCE_RUNNER_ELF := $(CURDIR)/target/conformance/conformance_runner.elf
BUSYBOX_TARGET_DIR := kernel-target/busybox
BUSYBOX_KERNEL := $(BUSYBOX_TARGET_DIR)/x86_64-unknown-none/release/kernel
BUSYBOX_ESP := esp-busybox
BUSYBOX_ESP_DIR := $(CURDIR)/$(BUSYBOX_ESP)/EFI/BOOT
BUSYBOX_INIT_ELF := $(CURDIR)/target/conformance/busybox_init.elf
KCOV_TARGET_DIR := kernel-target/kcov
KCOV_KERNEL := $(KCOV_TARGET_DIR)/x86_64-unknown-none/release/kernel
KCOV_ESP := esp-kcov
KCOV_ESP_DIR := $(CURDIR)/$(KCOV_ESP)/EFI/BOOT
KCOV_RUNNER_USER := userspace/fuzz_runner.elf
KCOV_RUNNER_EMBEDDED := kernel/src/fuzz_runner.elf

# Syzkaller-style executor kernel. Unlike build-kcov (which embeds the
# deterministic fuzz_runner.elf test program for make test-kcov), build-syz-kcov
# embeds nilix_syz_executor.elf — the Ring-3 program the host syz-fuzzer drives.
# The executor reads a fuzz program from the mounted ext3 disk and emits
# NILIX_SYZ_V2_* markers. Isolated target dir + ESP so a reused artifact can
# never boot the wrong guest program (same discipline as KCOV/stress/musl).
SYZ_TARGET_DIR := kernel-target/syz
SYZ_KERNEL := $(SYZ_TARGET_DIR)/x86_64-unknown-none/release/kernel
SYZ_ESP := esp-syz
SYZ_ESP_DIR := $(CURDIR)/$(SYZ_ESP)/EFI/BOOT
SYZ_EXEC_USER := userspace/nilix_syz_executor.elf
SYZ_EXEC_EMBEDDED := kernel/src/nilix_syz_executor.elf
SYZ_FUZZER_HOST_TARGET ?= x86_64-unknown-linux-gnu
SYZ_FUZZER_TARGET_DIR := $(or $(CARGO_OUTPUT),$(CURDIR)/target/nilix-syz-fuzzer)
SYZ_FUZZER_BIN := $(SYZ_FUZZER_TARGET_DIR)/$(SYZ_FUZZER_HOST_TARGET)/release/nilix-syz-fuzzer

all: build

build:
	@echo "=== 构建 Bootloader (UEFI) ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== 构建 Kernel (Bare Metal) ==="
	cd kernel && \
	CARGO_TARGET_DIR=../kernel-target RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features $(KERNEL_FEATURES)

	@echo "=== 准备 EFI ESP 目录 ==="
	mkdir -p $(ESP_DIR)

	@echo "复制 Bootloader 到 ESP/BOOTX64.EFI"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi $(ESP_DIR)/BOOTX64.EFI

	@echo "复制 Kernel 到 ESP/kernel.elf"
	cp kernel-target/x86_64-unknown-none/release/kernel esp/kernel.elf

	@echo "=== 验证 Retpoline ELF 覆盖率 ==="
	python3 scripts/tools/retpoline_elf_oracle.py esp/kernel.elf

	@echo "=== 验证 Kernel ELF 最大栈帧阈值 ==="
	python3 scripts/tools/stack_frame_elf_oracle.py esp/kernel.elf

	@echo "=== 内核信息 ==="
	@readelf -h esp/kernel.elf | grep "Entry\|Type"
	@echo "=== 构建完成 ==="

.PHONY: retpoline-check stack-frame-check
retpoline-check:
	python3 scripts/tools/retpoline_elf_oracle.py --self-test esp/kernel.elf

stack-frame-check:
	python3 scripts/tools/stack_frame_elf_oracle.py --self-test esp/kernel.elf

# Build with interactive shell instead of hello test
build-shell:
	@echo "=== 构建 Shell 用户程序 ==="
	cd userspace && \
	cargo build --release --target-dir "$$NILIX_USERSPACE_TARGET" --bin shell --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins
	cp "$$NILIX_USERSPACE_TARGET/x86_64-unknown-none/release/shell" kernel/src/shell.elf

	@echo "=== 构建 Bootloader (UEFI) ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== 构建 Kernel (Bare Metal) with Shell ==="
	cd kernel && \
	CARGO_TARGET_DIR=../kernel-target RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,shell

	@echo "=== 准备 EFI ESP 目录 ==="
	mkdir -p $(ESP_DIR)

	@echo "复制 Bootloader 到 ESP/BOOTX64.EFI"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi $(ESP_DIR)/BOOTX64.EFI

	@echo "复制 Kernel 到 ESP/kernel.elf"
	cp kernel-target/x86_64-unknown-none/release/kernel esp/kernel.elf

	@echo "=== 内核信息 ==="
	@readelf -h esp/kernel.elf | grep "Entry\|Type"
	@echo "=== 构建完成（Shell模式）==="

# Build with syscall test program
build-syscall-test:
	@echo "=== 构建 Syscall Test 用户程序 ==="
	cd userspace && \
	cargo build --release --target-dir "$$NILIX_USERSPACE_TARGET" --bin syscall_test --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins
	cp "$$NILIX_USERSPACE_TARGET/x86_64-unknown-none/release/syscall_test" kernel/src/syscall_test.elf

	@echo "=== 构建 Bootloader (UEFI) ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== 构建 Kernel (Bare Metal) with Syscall Test ==="
	cd kernel && \
	CARGO_TARGET_DIR=../kernel-target RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,syscall_test

	@echo "=== 准备 EFI ESP 目录 ==="
	mkdir -p $(ESP_DIR)

	@echo "复制 Bootloader 到 ESP/BOOTX64.EFI"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi $(ESP_DIR)/BOOTX64.EFI

	@echo "复制 Kernel 到 ESP/kernel.elf"
	cp kernel-target/x86_64-unknown-none/release/kernel esp/kernel.elf

	@echo "=== 内核信息 ==="
	@readelf -h esp/kernel.elf | grep "Entry\|Type"
	@echo "=== 构建完成（Syscall Test模式）==="

# Run syscall test (serial output)
run-syscall-test: build-syscall-test
	@echo "=== 启动内核（Syscall Test模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic

# Build with musl test program
build-musl-test:
	@echo "=== 编译 musl 测试程序 ==="
	@# Host musl archives may carry large debug/symbol sections. They are not
	@# needed by this runtime fixture and must not consume its bounded exec budget.
	cd userspace && musl-gcc -static -Wl,--strip-all -o hello_musl.elf hello_musl.c ../scripts/gates/boot/musl_cpu.c
	cp userspace/hello_musl.elf kernel/src/musl_test.elf

	@echo "=== 构建 Bootloader (UEFI) ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== 构建 Kernel (Bare Metal) with Musl Test ==="
	# RF180-55 FIX: isolate the feature build from the default kernel's top-level
	# output hardlink. Cargo may reuse a fresh feature artifact without replacing
	# a top-level binary most recently written by a different feature set.
	cd kernel && \
	CARGO_TARGET_DIR=../$(MUSL_TARGET_DIR) RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,musl_test

	@echo "=== 准备 EFI ESP 目录 ==="
	mkdir -p "$(MUSL_ESP_DIR)"

	@echo "复制 Bootloader 到 ESP/BOOTX64.EFI"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi "$(MUSL_ESP_DIR)/BOOTX64.EFI"

	@echo "复制 Kernel 到 ESP/kernel.elf"
	cp "$(MUSL_KERNEL)" "$(MUSL_ESP)/kernel.elf"
	# RF180-59 FIX: prove the exact Cargo artifact reaches the isolated boot ESP.
	@set -eu; \
	src_hash=$$(sha256sum "$(MUSL_KERNEL)" | awk '{print $$1}'); \
	dst_hash=$$(sha256sum "$(MUSL_ESP)/kernel.elf" | awk '{print $$1}'); \
	cmp -s "$(MUSL_KERNEL)" "$(MUSL_ESP)/kernel.elf" || { \
		echo "RF180-59 FAIL: packaged musl kernel differs from Cargo artifact" >&2; exit 1; \
	}; \
	test "$$src_hash" = "$$dst_hash" || { \
		echo "RF180-59 FAIL: packaged musl kernel SHA-256 mismatch" >&2; exit 1; \
	}; \
	echo "RF180-59: musl packaged kernel SHA-256 $$dst_hash"

	@echo "=== 内核信息 ==="
	@readelf -h "$(MUSL_ESP)/kernel.elf" | grep "Entry\|Type"
	@echo "=== musl ELF 信息 ==="
	@readelf -h kernel/src/musl_test.elf | grep "Entry\|Type"
	@echo "=== 构建完成（Musl Test模式）==="

# Run musl test (serial output)
# RF180-59: interactive and automated musl consumers boot the same isolated ESP.
run-musl-test: QEMU_ESP := $(MUSL_ESP)
run-musl-test: build-musl-test
	@echo "=== 启动内核（Musl Test模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic

# Build with clone test program
build-clone-test:
	@echo "=== 编译 clone 测试程序 ==="
	cd userspace && musl-gcc -static -o clone_test.elf clone_test.c
	cp userspace/clone_test.elf kernel/src/clone_test.elf

	@echo "=== 构建 Bootloader (UEFI) ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== 构建 Kernel (Bare Metal) with Clone Test ==="
	cd kernel && \
	CARGO_TARGET_DIR=../kernel-target RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,clone_test

	@echo "=== 准备 EFI ESP 目录 ==="
	mkdir -p $(ESP_DIR)

	@echo "复制 Bootloader 到 ESP/BOOTX64.EFI"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi $(ESP_DIR)/BOOTX64.EFI

	@echo "复制 Kernel 到 ESP/kernel.elf"
	cp kernel-target/x86_64-unknown-none/release/kernel esp/kernel.elf

	@echo "=== 内核信息 ==="
	@readelf -h esp/kernel.elf | grep "Entry\|Type"
	@echo "=== clone ELF 信息 ==="
	@readelf -h kernel/src/clone_test.elf | grep "Entry\|Type"
	@echo "=== 构建完成（Clone Test模式）==="

# Run clone test (serial output)
run-clone-test: build-clone-test
	@echo "=== 启动内核（Clone Test模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic

# Build the bounded static-musl workload embedded by the monthly stress kernel.
build-stress-runner:
	@echo "=== Building bounded Ring-3 stress workload ==="
	musl-gcc -std=c11 -static -O2 -Wall -Wextra -Werror \
		-o "$(STRESS_RUNNER_USER)" userspace/stress_runner.c
	cp "$(STRESS_RUNNER_USER)" "$(STRESS_RUNNER_EMBEDDED)"
	@cmp -s "$(STRESS_RUNNER_USER)" "$(STRESS_RUNNER_EMBEDDED)"
	@echo "Stress guest SHA-256: $$(sha256sum "$(STRESS_RUNNER_EMBEDDED)" | awk '{print $$1}')"
	@readelf -h "$(STRESS_RUNNER_EMBEDDED)" | grep "Entry\|Type"

# Keep feature-specific Cargo output and the packaged ESP isolated from normal
# and KCOV builds, so a reused artifact can never boot the wrong guest program.
build-stress: build-stress-runner
	@echo "=== Building bootloader for Ring-3 stress workload ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== Building isolated Ring-3 stress kernel ==="
	cd kernel && \
	CARGO_TARGET_DIR=../$(STRESS_TARGET_DIR) \
	RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,stress_runner

	@echo "=== Preparing isolated stress ESP ==="
	mkdir -p "$(STRESS_ESP_DIR)"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi "$(STRESS_ESP_DIR)/BOOTX64.EFI"
	cp "$(STRESS_KERNEL)" "$(STRESS_ESP)/kernel.elf"
	@cmp -s "$(STRESS_KERNEL)" "$(STRESS_ESP)/kernel.elf"
	@echo "Stress kernel SHA-256: $$(sha256sum "$(STRESS_ESP)/kernel.elf" | awk '{print $$1}')"
	@readelf -h "$(STRESS_ESP)/kernel.elf" | grep "Entry\|Type"

run-stress: QEMU_ESP := $(STRESS_ESP)
run-stress: build-stress ensure-ext3-image
	@echo "=== Starting configured combined Ring-3 stress profile ==="
	@STRESS_PROFILES=combined STRESS_PROFILE_LIMIT=1 bash scripts/gates/stress/stress_test.sh "$(STRESS_ESP)"

# N2.2 (#66): isolated external conformance runner (libc-test / LTP).
build-conformance-runner:
	@echo "=== Building static musl conformance runner ==="
	mkdir -p target/conformance
	musl-gcc -std=c11 -static -no-pie -O2 -Wall -Wextra -Werror \
		-o "$(CONFORMANCE_RUNNER_ELF)" userspace/conformance_runner.c
	@echo "Conformance runner SHA-256: $$(sha256sum "$(CONFORMANCE_RUNNER_ELF)" | awk '{print $$1}')"
	@readelf -h "$(CONFORMANCE_RUNNER_ELF)" | grep "Entry\|Type"

build-conformance: build-conformance-runner
	@echo "=== Building bootloader for conformance runner ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== Building isolated conformance kernel ==="
	cd kernel && \
	CARGO_TARGET_DIR=../$(CONFORMANCE_TARGET_DIR) \
	ZERO_OS_CONFORMANCE_RUNNER_ELF="$(CONFORMANCE_RUNNER_ELF)" \
	RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,conformance_runner

	@echo "=== Preparing isolated conformance ESP ==="
	mkdir -p "$(CONFORMANCE_ESP_DIR)"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi "$(CONFORMANCE_ESP_DIR)/BOOTX64.EFI"
	cp "$(CONFORMANCE_KERNEL)" "$(CONFORMANCE_ESP)/kernel.elf"
	@cmp -s "$(CONFORMANCE_KERNEL)" "$(CONFORMANCE_ESP)/kernel.elf"
	@echo "Conformance kernel SHA-256: $$(sha256sum "$(CONFORMANCE_ESP)/kernel.elf" | awk '{print $$1}')"

conformance-libc-test: build-conformance
	@echo "=== Building musl libc-test suite and ext3 disk image ==="
	bash scripts/conformance/build_libc_test.sh target/conformance
	bash scripts/conformance/make_image.sh \
		target/conformance/build/libc-test/bin \
		target/conformance/build/libc-test/manifest.txt \
		target/conformance/libc-test.img
	@echo "=== Running musl libc-test conformance gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/conformance_gate.py \
		--suite libc-test \
		--esp "$(CONFORMANCE_ESP)" \
		--disk target/conformance/libc-test.img \
		--manifest target/conformance/build/libc-test/manifest.txt \
		--passlist scripts/conformance/libc-test.pass

conformance-ltp: build-conformance
	@echo "=== Building LTP syscall conformance suite and ext3 disk image ==="
	bash scripts/conformance/build_ltp.sh target/conformance
	bash scripts/conformance/make_image.sh \
		target/conformance/build/ltp/bin \
		target/conformance/build/ltp/manifest.txt \
		target/conformance/ltp.img
	@echo "=== Running LTP conformance gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/conformance_gate.py \
		--suite ltp \
		--esp "$(CONFORMANCE_ESP)" \
		--disk target/conformance/ltp.img \
		--manifest target/conformance/build/ltp/manifest.txt \
		--passlist scripts/conformance/ltp.pass

# N2 (#66): isolated BusyBox boot gate (scripted + interactive serial ^Z/bg/fg/^C + reboot persistence).
build-busybox-init:
	@echo "=== Building static musl BusyBox init wrapper ==="
	mkdir -p target/conformance
	musl-gcc -std=c11 -static -no-pie -O2 -Wall -Wextra -Werror \
		-o "$(BUSYBOX_INIT_ELF)" userspace/busybox_init.c
	@echo "BusyBox init SHA-256: $$(sha256sum "$(BUSYBOX_INIT_ELF)" | awk '{print $$1}')"
	@readelf -h "$(BUSYBOX_INIT_ELF)" | grep "Entry\|Type"

build-busybox: build-busybox-init
	@echo "=== Building bootloader for BusyBox gate ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== Building isolated BusyBox gate kernel ==="
	cd kernel && \
	CARGO_TARGET_DIR=../$(BUSYBOX_TARGET_DIR) \
	ZERO_OS_BUSYBOX_INIT_ELF="$(BUSYBOX_INIT_ELF)" \
	RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,busybox_gate,ci_fault_diagnostics

	@echo "=== Preparing isolated BusyBox ESP ==="
	mkdir -p "$(BUSYBOX_ESP_DIR)"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi "$(BUSYBOX_ESP_DIR)/BOOTX64.EFI"
	cp "$(BUSYBOX_KERNEL)" "$(BUSYBOX_ESP)/kernel.elf"
	@cmp -s "$(BUSYBOX_KERNEL)" "$(BUSYBOX_ESP)/kernel.elf"
	@echo "BusyBox kernel SHA-256: $$(sha256sum "$(BUSYBOX_ESP)/kernel.elf" | awk '{print $$1}')"

busybox-gate: build-busybox
	@echo "=== Building pinned static musl BusyBox ==="
	bash scripts/conformance/build_busybox.sh target/conformance
	@echo "=== Running BusyBox boot gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/busybox_gate.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox/busybox

build-dynamic-busybox:
	@echo "=== Building pinned dynamic musl ET_DYN BusyBox ==="
	bash scripts/conformance/build_dynamic_busybox.sh target/conformance

# N3.7 (#67): dynamic musl BusyBox + unmodified host glibc coreutils boot gate.
DYNAMIC_GATE_ACCEL ?= tcg
DYNAMIC_GATE_CPUS ?= 2
DYNAMIC_GATE_MEM ?= 512M
dynamic-gate: build-busybox build-dynamic-busybox
	@echo "=== Running N3.7 dynamic BusyBox + unmodified glibc coreutils gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/dynamic_gate.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox-dyn/busybox \
		--cpus "$(DYNAMIC_GATE_CPUS)" \
		--mem "$(DYNAMIC_GATE_MEM)" \
		--accel "$(DYNAMIC_GATE_ACCEL)"

# Userspace C compiler (TCC + musl) compile-and-run boot gate prototype.
TCC_GATE_ACCEL ?= $(DYNAMIC_GATE_ACCEL)
TCC_GATE_CPUS ?= $(DYNAMIC_GATE_CPUS)
TCC_GATE_MEM ?= $(DYNAMIC_GATE_MEM)
tcc-gate: build-busybox build-dynamic-busybox
	@echo "=== Building pinned dynamic musl ET_DYN TinyCC ==="
	bash scripts/conformance/build_tcc.sh target/conformance
	@echo "=== Running TCC + musl userspace compile & run gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/tcc_gate.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox-dyn/busybox \
		--tcc-dir target/conformance/build/tcc \
		--cpus "$(TCC_GATE_CPUS)" \
		--mem "$(TCC_GATE_MEM)" \
		--accel "$(TCC_GATE_ACCEL)"

# Unmodified host GCC + GNU Binutils (cc1/as/ld) userspace compile & run gate.
GCC_GATE_ACCEL ?= $(DYNAMIC_GATE_ACCEL)
GCC_GATE_CPUS ?= $(DYNAMIC_GATE_CPUS)
GCC_GATE_MEM ?= 1024M
gcc-gate: build-busybox build-dynamic-busybox
	@echo "=== Running unmodified host GCC + GNU Binutils userspace gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/gcc_gate.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox-dyn/busybox \
		--cpus "$(GCC_GATE_CPUS)" \
		--mem "$(GCC_GATE_MEM)" \
		--accel "$(GCC_GATE_ACCEL)"

# N4.6 (#68): Unmodified nginx + host curl + independent PCAP wire oracle (NET-QUAL).
NGINX_GATE_ACCEL ?= $(DYNAMIC_GATE_ACCEL)
NGINX_GATE_CPUS ?= $(DYNAMIC_GATE_CPUS)
NGINX_GATE_MEM ?= 512M
nginx-gate: build-busybox
	@echo "=== Building pinned static musl BusyBox & unmodified nginx 1.26.3 ==="
	bash scripts/conformance/build_busybox.sh target/conformance
	bash scripts/conformance/build_nginx.sh target/conformance
	@echo "=== Running N4.6 unmodified nginx + curl + independent PCAP wire oracle gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/nginx_gate.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox/busybox \
		--nginx target/conformance/build/nginx/nginx \
		--cpus "$(NGINX_GATE_CPUS)" \
		--mem "$(NGINX_GATE_MEM)" \
		--accel "$(NGINX_GATE_ACCEL)"

# Hybrid Rust + musl FHS userspace end-to-end QEMU boot gate.
# Prerequisites: x86_64-unknown-linux-musl Rust target (via rust-toolchain.toml or
# `rustup target add x86_64-unknown-linux-musl`), musl-gcc, e2fsprogs, and OVMF.
userspace-rootfs-gate: build
	@echo "=== Running Nilix Hybrid Userspace FHS rootfs QEMU gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/userspace_rootfs_gate.py \
		--esp esp

userspace-selfhost-tcc-gate: build
	@echo "=== Running Nilix Self-Hosting Userspace QEMU gate (BusyBox + TCC + musl-dev + GNU Make) ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/userspace_rootfs_gate.py \
		--esp esp --profile tcc

userspace-selfhost-gcc-gate: build
	@echo "=== Running Nilix Self-Hosting Userspace QEMU gate (BusyBox + GCC 14 + Binutils + GNU Make) ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/userspace_rootfs_gate.py \
		--esp esp --profile gcc

userspace-selfhost-rust-gate: build
	@echo "=== Running Nilix Self-Hosting Userspace QEMU gate (BusyBox + GCC 14 + Rustc + Cargo) ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/userspace_rootfs_gate.py \
		--esp esp --profile rust

# Standalone bootable UEFI Live ISO image (`build/nilix-live-x86_64.iso`).
iso: build
	@echo "=== Building Nilix Bootable UEFI Live ISO ==="
	python3 scripts/iso/build_live_iso.py --esp esp --output build/nilix-live-x86_64.iso

NILIX_VERSION ?= 1.0.0

# Arch-style multi-edition UEFI bootable GPT/QCOW2/rootfs distributions:
#   - edition-base       : Minimal CLI (BusyBox + apk-tools + nilix-install)
#   - edition-x11        : X.Org 21 + Openbox (Onyx) + Tint2 + XTerm (musl)
#   - edition-wayland    : Weston 14 (DRM/Pixman) + seatd + weston-terminal + Foot (musl)
#   - edition-glibc-base    : Minimal GNU/glibc CLI (Debian Trixie glibc 2.41 + bash + coreutils)
#   - edition-glibc-x11     : GNU/glibc X11 Desktop (Xorg + Openbox + Tint2 + GTK3/Electron libs)
#   - edition-glibc-wayland : GNU/glibc Wayland Desktop (Weston 14 + seatd + Foot + GTK3/Electron libs)
#   - edition-glibc-gnome   : GNU/glibc Upstream GNOME Shell 48 Workstation (Mutter + OpenGL ES 3.2 + D-Bus)
#   - edition-glibc-kde     : GNU/glibc Upstream KDE Plasma 6 Desktop (KWin Wayland + Plasma + Konsole)
.PHONY: userspace-dist edition-base edition-x11 edition-wayland edition-glibc-base edition-glibc-x11 edition-glibc-wayland edition-glibc-workstation edition-glibc-gnome edition-glibc-kde editions-all run-desktop-x11 run-desktop-wayland run-desktop-glibc-x11 run-desktop-glibc-wayland run-desktop-glibc-workstation run-desktop-glibc-gnome run-desktop-glibc-kde

userspace-dist:
	@echo "=== Building Nilix Userspace Distribution ==="
	bash userspace/system/build-musl.sh target/userspace-dist

edition-base: build userspace-dist
	@echo "=== Building Nilix OS Base Edition (BusyBox + apk) ==="
	python3 scripts/iso/build_desktop_image.py --edition base --version "$(NILIX_VERSION)" --esp esp --dist target/userspace-dist --out-dir build/edition-base

edition-x11: build userspace-dist
	@echo "=== Building Nilix OS X11 Desktop Edition (Xorg 21 + Openbox + Tint2 + XTerm) ==="
	python3 scripts/iso/build_desktop_image.py --edition x11 --version "$(NILIX_VERSION)" --esp esp --dist target/userspace-dist --out-dir build/edition-x11

edition-wayland: build userspace-dist
	@echo "=== Building Nilix OS Wayland Desktop Edition (Weston 14 + seatd + Foot) ==="
	python3 scripts/iso/build_desktop_image.py --edition wayland --version "$(NILIX_VERSION)" --esp esp --dist target/userspace-dist --out-dir build/edition-wayland

edition-glibc-base: build userspace-dist
	@echo "=== Building Nilix OS GNU/glibc Base Edition (Debian Trixie glibc 2.41) ==="
	python3 scripts/iso/build_glibc_image.py --edition base --version "$(NILIX_VERSION)" --userspace-dir target/userspace-dist --out-dir build/edition-glibc-base

edition-glibc-x11: build userspace-dist
	@echo "=== Building Nilix OS GNU/glibc X11 Desktop Edition (Debian Trixie glibc 2.41 + Xorg + GTK3) ==="
	python3 scripts/iso/build_glibc_image.py --edition x11 --version "$(NILIX_VERSION)" --userspace-dir target/userspace-dist --out-dir build/edition-glibc-x11

edition-glibc-wayland: build userspace-dist
	@echo "=== Building Nilix OS GNU/glibc Wayland Desktop Edition (Debian Trixie glibc 2.41 + Weston 14 + Foot) ==="
	python3 scripts/iso/build_glibc_image.py --edition wayland --version "$(NILIX_VERSION)" --userspace-dir target/userspace-dist --out-dir build/edition-glibc-wayland

edition-glibc-workstation: build userspace-dist
	@echo "=== Building Nilix OS GNU/glibc Developer Workstation (Wayland + GCC/Rust/Python/Node/Go/Java) ==="
	python3 scripts/iso/build_glibc_image.py --edition workstation --version "$(NILIX_VERSION)" --userspace-dir target/userspace-dist --out-dir build/edition-glibc-workstation

edition-glibc-gnome: build userspace-dist
	@echo "=== Building Nilix OS GNU/glibc GNOME Shell 48 Workstation (Mutter + OpenGL ES 3.2 + D-Bus) ==="
	python3 scripts/iso/build_glibc_image.py --edition gnome --version "$(NILIX_VERSION)" --userspace-dir target/userspace-dist --out-dir build/edition-glibc-gnome

edition-glibc-kde: build userspace-dist
	@echo "=== Building Nilix OS GNU/glibc KDE Plasma 6 Desktop (KWin Wayland + Plasma + Konsole) ==="
	python3 scripts/iso/build_glibc_image.py --edition kde --version "$(NILIX_VERSION)" --userspace-dir target/userspace-dist --out-dir build/edition-glibc-kde

editions-all: edition-glibc-base edition-glibc-x11 edition-glibc-wayland edition-glibc-workstation edition-glibc-gnome edition-glibc-kde

run-desktop-x11: edition-x11
	@echo "=== Launching Nilix OS X11 Desktop Edition in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 2G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-x11/nilix-$(NILIX_VERSION)-x11-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -display gtk,zoom-to-fit=on -serial stdio

run-desktop-wayland: edition-wayland
	@echo "=== Launching Nilix OS Wayland Desktop Edition in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 2G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-wayland/nilix-$(NILIX_VERSION)-wayland-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -display gtk,zoom-to-fit=on -serial stdio

run-desktop-glibc-x11: edition-glibc-x11
	@echo "=== Launching Nilix OS GNU/glibc X11 Desktop Edition in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 4G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-glibc-x11/nilix-$(NILIX_VERSION)-glibc-x11-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
		-display gtk,zoom-to-fit=on -serial stdio

run-desktop-glibc-wayland: edition-glibc-wayland
	@echo "=== Launching Nilix OS GNU/glibc Wayland Desktop Edition in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 4G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-glibc-wayland/nilix-$(NILIX_VERSION)-glibc-wayland-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
		-display gtk,zoom-to-fit=on -serial stdio

run-desktop-glibc-workstation: edition-glibc-workstation
	@echo "=== Launching Nilix OS GNU/glibc Developer Workstation in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 4G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-glibc-workstation/nilix-$(NILIX_VERSION)-glibc-workstation-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
		-display gtk,zoom-to-fit=on -serial stdio

run-desktop-glibc-gnome: edition-glibc-gnome
	@echo "=== Launching Nilix OS GNU/glibc GNOME Shell 48 Workstation in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 4G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-glibc-gnome/nilix-$(NILIX_VERSION)-glibc-gnome-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
		-display gtk,zoom-to-fit=on -serial stdio

run-desktop-glibc-kde: edition-glibc-kde
	@echo "=== Launching Nilix OS GNU/glibc KDE Plasma 6 Desktop in KVM GTK ==="
	$(QEMU) -machine q35,accel=kvm -cpu host -smp 4 -m 4G -snapshot \
		-drive if=pflash,format=raw,readonly=on,file="$(OVMF_PATH)" \
		-drive file="build/edition-glibc-kde/nilix-$(NILIX_VERSION)-glibc-kde-x86_64.img",format=raw,if=virtio \
		-device qemu-xhci -device usb-tablet -vga std -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
		-display gtk,zoom-to-fit=on -serial stdio

# Full deterministic multi-format release artifact set (`dist/`):
# ISO, raw GPT live USB (.img.xz), pre-installed persistent QCOW2/VMDK/VHD VM disks,
# standalone UEFI ESP / virtual-FAT bundle, and FHS rootfs tarball.
release-images: build
	@echo "=== Building Nilix Multi-Format Release Images ==="
	python3 scripts/iso/build_release_images.py --esp esp --out-dir dist

# End-to-end UEFI El Torito CD-ROM Live ISO QEMU boot gate.
iso-live-gate: build
	@echo "=== Running Nilix UEFI Live ISO QEMU boot gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/iso_live_gate.py --esp esp

# End-to-end Live ISO -> Blank Disk UEFI GPT/FAT32/Ext2 Install -> Cold Reboot QEMU gate.
iso-install-gate: build
	@echo "=== Running Nilix Live ISO -> Disk Install -> Cold Reboot QEMU gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/iso_install_gate.py --esp esp

# End-to-end CD-ROM AHCI ATAPI (/dev/sr0) -> ISO9660 -> Loop SquashFS -> OverlayFS QEMU gate.
iso-cdrom-gate: build
	@echo "=== Running Nilix CD-ROM ISO9660 -> SquashFS + OverlayFS QEMU gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/conformance/iso_cdrom_gate.py --esp esp

# P0 Bootloader Schema v2, 16-entry menu, SHA-256 verification & fail-safe rollback QEMU/OVMF gate.
boot-rollback-gate:
	@echo "=== Building UEFI Bootloader (KASLR) ==="
	cd bootloader && CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr
	@echo "=== Running Nilix P0 Bootloader Rollback QEMU/OVMF Gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/boot/boot_rollback_gate.py

# P1 Rolling kernel .nkpkg.tar.zst, Ed25519 signing & nilixctl kernel QEMU/OVMF gate.
kernel-rolling-gate:
	@echo "=== Building UEFI Bootloader (KASLR) & Host nilixctl ==="
	cd bootloader && CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr
	cd userspace/system && cargo build --release --target-dir "$$NILIX_SYSTEM_TARGET" --target x86_64-unknown-linux-gnu --bin nilixctl
	@echo "=== Running Nilix P1 Rolling Kernel QEMU/OVMF Gate ==="
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/boot/kernel_rolling_gate.py --nilixctl "$$NILIX_SYSTEM_TARGET/x86_64-unknown-linux-gnu/release/nilixctl"

# P2 Declarative userspace block registry validation (substrates, blocks, overlays, presets).
distro-validate:
	@python3 scripts/distro/registry.py validate

# P3 Declarative userspace block convergence & profile rollback gate (host nilixctl + distro/).
declarative-blocks-gate:
	@echo "=== Building Host nilixctl ==="
	cd userspace/system && cargo build --release --target-dir "$$NILIX_SYSTEM_TARGET" --target x86_64-unknown-linux-gnu --bin nilixctl
	@echo "=== Running Nilix P3 Declarative Blocks & Profile Rollback Gate ==="
	python3 scripts/gates/boot/declarative_blocks_gate.py --nilixctl "$$NILIX_SYSTEM_TARGET/x86_64-unknown-linux-gnu/release/nilixctl"

# N4.6 (#68): Reproducible PERF-BASELINE microbenchmark suite & regression gate.
PERF_BASELINE_ACCEL ?= kvm
PERF_BASELINE_CPUS ?= 4
PERF_BASELINE_MEM ?= 512M
PERF_BASELINE_THRESHOLD ?= 35
PERF_BASELINE_OUT ?= target/ci/performance/baseline.json
PERF_BASELINE_ARGS ?=
perf-baseline: build-busybox
	@echo "=== Running N4.6 PERF-BASELINE microbenchmark gate ==="
	bash scripts/conformance/build_busybox.sh target/conformance
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/performance/perf_baseline.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox/busybox \
		--cpus "$(PERF_BASELINE_CPUS)" \
		--mem "$(PERF_BASELINE_MEM)" \
		--accel "$(PERF_BASELINE_ACCEL)" \
		--threshold-pct "$(PERF_BASELINE_THRESHOLD)" \
		--out "$(PERF_BASELINE_OUT)" \
		--compare-host $(PERF_BASELINE_ARGS)

perf-baseline-hw: build-busybox
	@echo "=== Running N4.6 PERF-BASELINE hardware-accelerated gate (PCID/INVPCID + SHA-NI + ERMS/FSRM) ==="
	bash scripts/conformance/build_busybox.sh target/conformance
	OVMF_PATH="$(OVMF_PATH)" python3 scripts/gates/performance/perf_baseline.py \
		--esp "$(BUSYBOX_ESP)" \
		--busybox target/conformance/build/busybox/busybox \
		--cpus "$(PERF_BASELINE_CPUS)" \
		--mem "$(PERF_BASELINE_MEM)" \
		--accel kvm \
		--hw-features \
		--threshold-pct "$(PERF_BASELINE_THRESHOLD)" \
		--out "$(PERF_BASELINE_OUT)" \
		--compare-host $(PERF_BASELINE_ARGS)

# Compatibility alias for the deterministic KCOV guest executor build.
build-fuzz-runner: build-kcov

# Run the deterministic KCOV guest executor interactively.
run-fuzz-runner: QEMU_ESP := $(KCOV_ESP)
run-fuzz-runner: build-fuzz-runner
	@echo "=== 启动内核（KCOV Fuzz Runner模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic

# === Phase 7: Syzkaller-Style Coverage-Guided Fuzzing ===

# Build the host-side syzkaller-style fuzzer (runs on Linux, not bare-metal)
build-syz-fuzzer:
	@echo "=== Building Syzkaller-Style Host Fuzzer ==="
	env -u CARGO_BUILD_STD -u CARGO_UNSTABLE_BUILD_STD -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS="" \
		cargo build --release --locked \
		--manifest-path userspace/nilix-syz-fuzzer/Cargo.toml \
		--target "$(SYZ_FUZZER_HOST_TARGET)" \
		--target-dir "$(SYZ_FUZZER_TARGET_DIR)"
	@echo "=== Host Fuzzer Built: $(SYZ_FUZZER_BIN) ==="

# Build the guest executor for syzkaller fuzzing
build-syz-executor:
	@echo "=== Building Syzkaller Guest Executor ==="
	cd userspace && \
	musl-gcc -std=c11 -static -O2 -Wall -Wextra -Werror \
		-o nilix_syz_executor.elf nilix_syz_executor.c
	@echo "=== Guest Executor Built: userspace/nilix_syz_executor.elf ==="

# Run syzkaller-style fuzzing campaign (requires V2 syz-executor KCOV kernel)
# Usage: make run-syz-fuzz [DURATION=3600] [WORKERS=4]
DURATION ?= 3600
WORKERS ?= 4
run-syz-fuzz: build-syz-kcov build-syz-fuzzer
	@echo "=== Starting Syzkaller-Style Fuzzing Campaign ==="
	@echo "Duration: $(DURATION)s | Workers: $(WORKERS)"
	@echo "Kernel: $(SYZ_ESP)/kernel.elf"
	"$(SYZ_FUZZER_BIN)" \
		--kernel "$(CURDIR)/$(SYZ_ESP)/kernel.elf" \
		--corpus-dir "$(CURDIR)/target/syz-corpus" \
		--crash-dir "$(CURDIR)/target/syz-crashes" \
		--timeout $(DURATION) \
		--workers $(WORKERS) \
		--program-timeout 30 \
		--ovmf "$(OVMF_PATH)"

# Quick smoke test for syzkaller infrastructure
test-syz: build-syz-kcov build-syz-fuzzer
	@echo "=== Running Syzkaller Infrastructure Smoke Test ==="
	timeout 900 "$(SYZ_FUZZER_BIN)" \
		--kernel "$(CURDIR)/$(SYZ_ESP)/kernel.elf" \
		--corpus-dir "$(CURDIR)/target/syz-test-corpus" \
		--crash-dir "$(CURDIR)/target/syz-test-crashes" \
		--timeout 900 \
		--workers 1 \
		--program-timeout 30 \
		--ovmf "$(OVMF_PATH)"
	@echo "=== Smoke Test Complete ==="
	@if [ -d "$(CURDIR)/target/syz-test-corpus" ]; then \
		echo "Corpus entries: $$(find "$(CURDIR)/target/syz-test-corpus" -name 'prog-*.bin' | wc -l)"; \
	fi
	@if [ -d "$(CURDIR)/target/syz-test-crashes" ]; then \
		echo "Crashes found: $$(find "$(CURDIR)/target/syz-test-crashes" -name 'crash-*.bin' | wc -l)"; \
	fi


# Host-built musl may require x86-64-v3. Keep a selectable non-AVX CPU for
# compatibility testing. "enforce" makes unsupported TCG features fatal.
QEMU_CPU_PROFILE ?= x86-64-v3
ifeq ($(QEMU_CPU_PROFILE),baseline)
QEMU_CPU_MODEL = qemu64,+smep,+smap,+umip,+rdrand,+rdtscp
else ifeq ($(QEMU_CPU_PROFILE),x86-64-v3)
QEMU_CPU_MODEL = $(shell cat scripts/ci/qemu-x86-64-v3.cpu)
else
$(error QEMU_CPU_PROFILE must be baseline or x86-64-v3)
endif

# Keep interactive and gated boots on the selected profile. Explicit kernel
# CPU models (e.g. CPU identity checks) still take precedence.
test test-strict test-strict-smp4 test-comprehensive: export KERNEL_TEST_CPU_MODEL ?= $(QEMU_CPU_PROFILE)
musl-check test-comprehensive: export MUSL_CHECK_CPU_PROFILE := $(QEMU_CPU_PROFILE)

# 通用QEMU参数
# -vga std: 强制使用标准VGA模式，确保0xB8000文本缓冲区可用
# 使用默认的i440FX机器类型，其PCI内存布局将BAR放在4GB以下
# (q35会将某些BAR放在高于4GB的地址，超出bootloader的identity mapping范围)
# R39-8 FIX: Add CPU model with SMEP/SMAP/UMIP/RDRAND support
QEMU_COMMON = -bios $(OVMF_PATH) \
	-drive "format=raw,file=fat:rw:$$(sh scripts/tools/esp_run_copy.sh $(QEMU_ESP))" \
	-m 256M \
	-vga std \
	-no-reboot -no-shutdown \
	-cpu "$(QEMU_CPU_MODEL)"

# virtio-blk 块设备配置 (Phase C: Storage Foundation)
# 默认使用PCI transport（x86 QEMU更可靠），可切换为MMIO
# 使用环境变量 VIRTIO_BLK_TRANSPORT=mmio 切换到MMIO transport
VIRTIO_BLK_TRANSPORT ?= pci
VIRTIO_MMIO_ADDR = 0x10001000

# PCI transport: 标准x86 QEMU配置
QEMU_BLK_PCI = -drive if=none,file=disk-ext2.img,format=raw,id=vdisk0,cache=writeback,discard=unmap \
	-device virtio-blk-pci,drive=vdisk0

# MMIO transport: 用于非PCI平台或特殊配置
QEMU_BLK_MMIO = -drive if=none,file=disk-ext2.img,format=raw,id=vdisk0,cache=writeback,discard=unmap \
	-device virtio-blk-device,drive=vdisk0

ifeq ($(VIRTIO_BLK_TRANSPORT),mmio)
QEMU_BLK = $(QEMU_BLK_MMIO)
else
QEMU_BLK = $(QEMU_BLK_PCI)
endif

# virtio-net 网络设备配置 (Phase D: Network Foundation)
# 使用user-mode网络和virtio-net-pci设备
# romfile= 禁用UEFI网络驱动，让内核处理设备初始化
QEMU_NET = -netdev user,id=net0 \
	-device virtio-net-pci,netdev=net0,romfile=

# Create the production Ext3 image with a standard internal JBD2 journal.
# The historical filename is retained so existing run scripts keep working.
disk-ext2.img:
	@echo "=== Creating 64MB Ext3/JBD2 filesystem image ==="
	dd if=/dev/zero of=$@ bs=1M count=64 2>/dev/null
	mkfs.ext3 -F -b 4096 -I 256 -J size=4 -L zeroos $@
	@echo "=== 写入测试文件 ==="
	@if command -v debugfs >/dev/null 2>&1; then \
		tmpfile=$$(mktemp); \
		emptyfile=$$(mktemp); \
		echo "Zero-OS virtio-blk test file" > $$tmpfile; \
		debugfs -w -R "mkdir /test" $@ 2>/dev/null || true; \
		debugfs -w -R "write $$tmpfile /test/hello.txt" $@ 2>/dev/null || true; \
		debugfs -w -R "write $$emptyfile /test/alloc.bin" $@ 2>/dev/null || true; \
		rm -f $$tmpfile $$emptyfile; \
		echo "测试文件已写入: /test/hello.txt, /test/alloc.bin"; \
	else \
		echo "警告: debugfs不可用，跳过测试文件创建"; \
	fi

# Existing developer images are upgraded offline before QEMU attachment. The
# kernel never performs an implicit on-disk format conversion during mount.
ensure-ext3-image: disk-ext2.img
	@for tool in tune2fs e2fsck debugfs; do \
		command -v $$tool >/dev/null 2>&1 || { echo "$$tool is required"; exit 1; }; \
	done
	@if ! LC_ALL=C tune2fs -l disk-ext2.img 2>/dev/null | grep -q 'has_journal'; then \
		echo "=== Upgrading existing disk-ext2.img with an internal journal ==="; \
		tune2fs -j -J size=4 disk-ext2.img; \
	fi
	@e2fsck -pf disk-ext2.img >/dev/null || status=$$?; \
		if [ "$${status:-0}" -gt 1 ]; then exit "$${status}"; fi
	@# RF180-48 FIX: debugfs returns success after leaking an orphan inode when
	@# mkdir targets an existing directory, and its command exit status does not
	@# distinguish lookup failure. Accept only an existing directory or the exact
	@# C-locale missing-path diagnostic; always fsck after any attempted mutation.
	@emptyfile=; status=0; \
		cleanup() { \
			trap - 0 1 2 3 15; \
			[ -z "$$emptyfile" ] || rm -f "$$emptyfile"; \
			fsck_status=0; e2fsck -pf disk-ext2.img >/dev/null || fsck_status=$$?; \
			if [ "$$fsck_status" -gt 1 ]; then exit "$$fsck_status"; fi; \
			exit "$$status"; \
		}; \
		trap 'status=$$?; cleanup' 0; \
		trap 'exit 129' 1; trap 'exit 130' 2; trap 'exit 131' 3; trap 'exit 143' 15; \
		test_stat=$$(LC_ALL=C debugfs -R "stat /test" disk-ext2.img 2>&1); \
		case "$$test_stat" in \
			*'Type: directory'*) ;; \
			*'/test: File not found by ext2_lookup'*) \
				debugfs -w -R "mkdir /test" disk-ext2.img >/dev/null 2>&1 || exit 1; \
				test_stat=$$(LC_ALL=C debugfs -R "stat /test" disk-ext2.img 2>&1); \
				printf '%s\n' "$$test_stat" | grep -q 'Type: directory' || exit 1 ;; \
			*) printf '%s\n' "$$test_stat" >&2; echo "failed to validate /test" >&2; exit 1 ;; \
		esac; \
		alloc_stat=$$(LC_ALL=C debugfs -R "stat /test/alloc.bin" disk-ext2.img 2>&1); \
		case "$$alloc_stat" in \
			*'Type: regular'*'Size: 0'*) ;; \
			*'/test/alloc.bin: File not found by ext2_lookup'*) \
				emptyfile=$$(mktemp) || exit 1; \
				debugfs -w -R "write $$emptyfile /test/alloc.bin" disk-ext2.img >/dev/null 2>&1 \
					|| exit 1; \
				alloc_stat=$$(LC_ALL=C debugfs -R "stat /test/alloc.bin" disk-ext2.img 2>&1); \
				printf '%s\n' "$$alloc_stat" | grep -q 'Type: regular' \
					&& printf '%s\n' "$$alloc_stat" | grep -q 'Size: 0' || exit 1 ;; \
			*) printf '%s\n' "$$alloc_stat" >&2; \
				echo "/test/alloc.bin is not an empty regular file" >&2; exit 1 ;; \
		esac

# 默认运行 - 图形窗口模式（可看到VGA输出）
run: build
	@echo "=== 启动内核（图形窗口模式）==="
	@echo "提示：使用Ctrl+Alt+G释放鼠标，Ctrl+Alt+2切换到QEMU监视器"
	$(QEMU) $(QEMU_COMMON) $(QEMU_NET)

# 串口输出模式 - 通过串口查看内核输出
run-serial: build
	@echo "=== 启动内核（串口输出模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) $(QEMU_NET) \
		-nographic

# virtio-blk 图形模式 - 附加ext2磁盘镜像
run-blk: build ensure-ext3-image
	@echo "=== 启动内核（virtio-blk 图形模式）==="
	@echo "磁盘: disk-ext2.img (64MB Ext3/JBD2)"
	@echo "提示：使用Ctrl+Alt+G释放鼠标，Ctrl+Alt+2切换到QEMU监视器"
	$(QEMU) $(QEMU_COMMON) $(QEMU_BLK) $(QEMU_NET)

# virtio-blk 串口模式 - 便于查看挂载日志
run-blk-serial: build ensure-ext3-image
	@echo "=== 启动内核（virtio-blk 串口模式）==="
	@echo "磁盘: disk-ext2.img (64MB Ext3/JBD2)"
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) $(QEMU_BLK) $(QEMU_NET) \
		-nographic

# Shell模式 - 运行交互式Shell（串口输出）
run-shell: build-shell
	@echo "=== 启动内核（Shell串口模式）==="
	@echo "提示：这是一个交互式Shell，输入 help 查看可用命令"
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic

# Shell图形模式 - 运行交互式Shell（VGA窗口 + PS/2键盘）
run-shell-gui: build-shell
	@echo "=== 启动内核（Shell图形模式）==="
	@echo "提示：这是一个交互式Shell，输入 help 查看可用命令"
	@echo "提示：使用Ctrl+Alt+G释放鼠标，Ctrl+Alt+2切换到QEMU监视器"
	$(QEMU) $(QEMU_COMMON)

# 调试模式 - 显示详细的CPU状态和中断信息
run-debug: build
	@echo "=== 启动内核（调试模式）==="
	@echo "提示：查看详细的CPU状态、中断和内存访问信息"
	$(QEMU) $(QEMU_COMMON) \
		-nographic \
		-serial mon:stdio \
		-d int,cpu_reset \
		-D qemu-debug.log

# 详细调试模式 - 记录更多信息到文件
run-verbose: build
	@echo "=== 启动内核（详细调试模式）==="
	@echo "提示：所有调试信息将记录到qemu-verbose.log"
	$(QEMU) $(QEMU_COMMON) \
		-nographic \
		-d int,cpu,mmu,guest_errors \
		-D qemu-verbose.log

# GDB调试模式 - 等待GDB连接
debug: build
	@echo "=== 启动内核（GDB调试模式）==="
	@echo "在另一个终端运行: gdb esp/kernel.elf"
	@echo "然后在GDB中执行: target remote :1234"
	$(QEMU) $(QEMU_COMMON) \
		-nographic \
		-s -S

# 组合模式 - 图形窗口 + 串口输出
run-both: build
	@echo "=== 启动内核（图形+串口模式）==="
	@echo "提示：VGA输出在图形窗口，串口输出在终端"
	$(QEMU) $(QEMU_COMMON) \
		-serial stdio

# Runtime suite gate (P1-C VT-2 / Gate #4) — exit code reflects REAL suite health.
# Historical form was `timeout 10 qemu ... || true` (always green + too short
# for the full runtime suite). Verdict is now serial Test Summary + panic/NX
# via scripts/gates/boot/kernel_test.sh (exit 0 PASS / 1 FAILED / 2 NOT-RUN).
test: build
	@echo "=== 启动内核（运行时测试套件门禁）==="
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/kernel_test.sh esp

# ST-K2-MREMAP / ST-K2-P2 ring-3 memory oracle. Boots the `syscall_test` guest
# (built by `build-syscall-test`) and checks the Ring-3 verdict for the
# anonymous-resize and shared-anonymous legs. Separate from `test` because that
# workload demand-faults by design, which `kernel_test.sh` bans outright.
.PHONY: test-shared-final-owner
test-shared-final-owner:
	NILIX_ST_K2_FINAL_OWNER_FOCUSED=1 $(MAKE) build-syscall-test
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/shared_final_owner.sh esp

test-ring3-mm: build-syscall-test
	@echo "=== Running Ring-3 memory-management oracle ==="
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/ring3_mm_oracle.sh esp

# STRICT-Q strict runtime gates. ZERO_OS_STRICT_TESTS=1 makes gate_log.py
# turn a qualified result (warnings, deferred tests or skips) into a failure,
# so these exit 0 only on STRICT PASS. They are diagnostic until the declared
# strict scope lands (#64); `make test` keeps the qualified verdict.
test-strict: build
	@echo "=== Running strict runtime gate (1 CPU) ==="
	@OVMF_PATH="$(OVMF_PATH)" ZERO_OS_STRICT_TESTS=1 bash scripts/gates/boot/kernel_test.sh esp

test-strict-smp4: build
	@echo "=== Running strict runtime gate (4 CPUs) ==="
	@OVMF_PATH="$(OVMF_PATH)" ZERO_OS_STRICT_TESTS=1 KERNEL_TEST_CPUS=4 bash scripts/gates/boot/kernel_test.sh esp

# R180-6 production filesystem gate: attach the reproducibly journaled image
# so the mounted-image probe exercises real JBD2 transactions.
# Both offline fsck and the guest's journal upgrade modify the image. Prepare
# and boot a private fixture, including when no source image exists yet.
# Non-recursive Make invocation helper so `make -n` dry-runs do not execute
# recipes that prepare temporary disk fixtures via `ensure-ext3-image`.
ENSURE_EXT3_MAKE := $(MAKE) --no-print-directory

define run_ext3_gate
test_dir=$$(mktemp -d "$(CURDIR)/.r180-ext3-test.XXXXXX") || exit 1; \
	test_image="$$test_dir/disk-ext2.img"; \
	trap 'rm -f "$$test_image"; rmdir "$$test_dir"' 0; \
	trap 'exit 129' 1; trap 'exit 130' 2; trap 'exit 131' 3; trap 'exit 143' 15; \
	$(ENSURE_EXT3_MAKE) -C "$$test_dir" -f "$(CURDIR)/Makefile" ensure-ext3-image || exit 1; \
	OVMF_PATH="$(OVMF_PATH)" KERNEL_TEST_DISK="$$test_image" bash scripts/gates/boot/kernel_test.sh esp
endef

test-ext3: build
	@echo "=== Running Ext3/JBD2 production-image gate ==="
	@$(run_ext3_gate)

# CI boot-health gate — exit code reflects REAL boot health. Boots under QEMU
# and asserts the kernel reaches userspace with zero NX-violation #PF. See
# scripts/gates/boot/boot_check.sh and the D1-BOOT-NX-KASLR-LAYOUT process lesson.
boot-check: build
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/boot_check.sh esp

# M0 conformance gate (item 3): prove a REAL static-musl binary runs end-to-end
# (crt+auxv -> musl stdio printf/writev -> clean exit). Exit code reflects real
# libc-conformance health (sibling of make test / boot-check). Builds with
# --features musl_test so the embedded userspace/hello_musl.elf is the Ring-3
# init program. See scripts/gates/boot/musl_check.sh.
musl-check: build-musl-test
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/musl_check.sh "$(MUSL_ESP)"

# SMP stress test gates - validate R175 D0 fixes under multi-core operation
# Exit code reflects real SMP stability (0 = pass, non-zero = fail).
# 2-core test validates basic SMP operation, 4-core validates scaling.
test-smp: build
	@echo "=== Running 2-Core SMP Stress Test ==="
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/smp_test.sh esp

test-smp-4core: build
	@echo "=== Running 4-Core SMP Stress Test ==="
	@OVMF_PATH="$(OVMF_PATH)" bash scripts/gates/boot/smp_test_4core.sh esp

# SMP测试模式 - 启用多核支持
# 使用 -smp 指定CPU数量（默认2个）
# ACPI MADT表会自动生成，使内核能够发现多核
SMP_CPUS ?= 2
run-smp: build ensure-ext3-image
	@echo "=== 启动内核（SMP模式 - $(SMP_CPUS)核）==="
	@echo "磁盘: disk-ext2.img (64MB Ext3/JBD2)"
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) $(QEMU_BLK) $(QEMU_NET) \
		-smp cpus=$(SMP_CPUS) \
		-nographic

# SMP调试模式 - 详细的APIC/IPI日志
run-smp-debug: build ensure-ext3-image
	@echo "=== 启动内核（SMP调试模式 - $(SMP_CPUS)核）==="
	@echo "磁盘: disk-ext2.img (64MB Ext3/JBD2)"
	@echo "提示：中断日志记录到 qemu-smp.log"
	$(QEMU) $(QEMU_COMMON) $(QEMU_BLK) $(QEMU_NET) \
		-smp cpus=$(SMP_CPUS) \
		-nographic \
		-d int,cpu_reset \
		-D qemu-smp.log

# H.2.2 CI gate: Reject ungated println! in kernel code.
# Allowed locations: kernel/drivers/ (macro definition), kernel/klog/ (implementation),
# build.rs (cargo build-script protocol REQUIRES println!("cargo:...")), and
# kernel/tests/ (host-side tests, not kernel runtime code).
# All other crates must use kprintln!, klog!, or klog_always!.
# Comments and doc strings containing println! are excluded.
lint-release:
	@echo "=== Lint: checking for ungated println! ==="
	@HITS=$$(grep -rn '\bprintln!' kernel/ \
		--include='*.rs' \
		--exclude-dir=drivers \
		--exclude-dir=klog \
		--exclude-dir=tests \
		--exclude=build.rs \
		| grep -v '^\s*//' \
		| grep -v '//.*println!' \
		| grep -v '///.*println!' \
		| grep -v '//!.*println!' \
		| grep -v '#\[cfg(feature' \
		| grep -v 'macro_rules!' \
		| grep '^\S*\.rs:[0-9]*:\s*println!' \
	) ; \
	if [ -n "$$HITS" ]; then \
		echo "ERROR: Ungated println! found in kernel code:"; \
		echo "$$HITS"; \
		echo ""; \
		echo "Use kprintln!, klog!(Level, ...), or klog_always! instead."; \
		exit 1; \
	else \
		echo "OK: No ungated println! found outside drivers/klog."; \
	fi

# P1-6: SMAP Window Minimization Policy lint.
# Only copy_from_user_safe / copy_to_user_safe (and their helpers inside
# usercopy.rs) may instantiate UserAccessGuard.  Any ad-hoc UserAccessGuard::new()
# in other files widens the SMAP window and bypasses the chunked-copy design.
lint-smap:
	@echo "=== Lint: checking for ad-hoc UserAccessGuard usage ==="
	@HITS=$$(grep -rn 'UserAccessGuard::new()' kernel/ \
		--include='*.rs' \
		| grep -v 'usercopy\.rs' \
		| grep -v '^\s*//' \
		| grep -v '//.*UserAccessGuard' \
	) ; \
	if [ -n "$$HITS" ]; then \
		echo "ERROR: Ad-hoc UserAccessGuard::new() found outside usercopy.rs:"; \
		echo "$$HITS"; \
		echo ""; \
		echo "SMAP policy: only copy_from_user_safe/copy_to_user_safe may lift SMAP."; \
		echo "Use copy_from_user_safe() or copy_to_user_safe() instead."; \
		exit 1; \
	else \
		echo "OK: No ad-hoc UserAccessGuard usage outside usercopy.rs."; \
	fi

# R112-2 / P3-5: Catch bare fetch_add(1 in kernel core / VFS / namespace code.
# ID counters and refcounts MUST use fetch_update + checked_add (R105-5 pattern).
# Legitimate counter-style uses (statistics, events, ticks) annotate with:
#   // lint-fetch-add: allow
# Scoped to high-risk paths; bulk statistics dirs (net/, arch/, sched/, etc.) excluded.
lint-fetch-add:
	@echo "=== Lint: checking for bare fetch_add(1) in core/VFS/namespace paths ==="
	@OUT=$$(for F in $$(grep -rl 'fetch_add(1' kernel/kernel_core kernel/vfs kernel/mm/page_cache.rs --include='*.rs'); do awk '{a[NR]=$$0} END{for(i=1;i<=NR;i++){l=a[i]; if(l~/fetch_add\(1/ && l!~/^[[:space:]]*\/\// && l!~/\/\/.*fetch_add/){ if(l~/lint-fetch-add: allow/||a[i-1]~/lint-fetch-add: allow/) continue; printf "%s:%d:%s\n",FILENAME,i,l}}}' "$$F"; done) ; \
	if [ -n "$$OUT" ]; then \
		echo "ERROR: Bare fetch_add(1) found in core/VFS/namespace code:"; \
		echo "$$OUT"; \
		echo ""; \
		echo "ID counters and refcounts MUST use fetch_update + checked_add (R105-5)."; \
		echo "If a legitimate counter, add '// lint-fetch-add: allow' on the fetch_add line OR the line directly above"; \
		echo "(the marker survives rustfmt either way)."; \
		exit 1; \
	else \
		echo "OK: No unguarded fetch_add(1 in core/VFS/namespace paths."; \
	fi

# R113-1 / P3-6 / H.0.1-3: Catch unannotated struct-to-bytes copies at the
# kernel-userspace boundary.
# Any from_raw_parts, copy_nonoverlapping, or transmute on #[repr(C)] structs
# MUST carry a lint-repr-c-copy annotation documenting why the copy is
# padding-safe (or be replaced with a zeroed-buffer copy).
# H.0.1-3: Expanded scan scope from syscall.rs-only to all boundary files.
lint-repr-c-copy:
	@echo "=== Lint: checking for unannotated repr(C) struct copies ==="
	@FILES="kernel/kernel_core/syscall/*.rs kernel/kernel_core/usercopy.rs kernel/audit/lib.rs"; \
	FAIL=""; \
	for FILE in $$FILES; do \
		HITS=$$(grep -n 'from_raw_parts\|copy_nonoverlapping\|mem::transmute' $$FILE \
			| grep -v '^\s*//' \
			| grep -v '//.*from_raw_parts\|//.*copy_nonoverlapping\|//.*transmute' \
			| grep -v 'as_mut_ptr() as \*mut u8, total' \
		) ; \
		for line in $$HITS; do \
			LINENO_PART=$$(echo "$$line" | cut -d: -f1); \
			if [ -n "$$LINENO_PART" ] && [ "$$LINENO_PART" -eq "$$LINENO_PART" ] 2>/dev/null; then \
				PREV=$$(sed -n "$$((LINENO_PART-3)),$$((LINENO_PART-1))p" $$FILE); \
				if ! echo "$$PREV" | grep -q 'lint-repr-c-copy: allow'; then \
					echo "  $$FILE:$$LINENO_PART"; \
					FAIL="1"; \
				fi; \
			fi; \
		done; \
	done; \
	if [ -n "$$FAIL" ]; then \
		echo ""; \
		echo "ERROR: Unannotated struct-to-bytes copy found."; \
		echo "Add '// lint-repr-c-copy: allow (<reason>)' within 2 lines above each site."; \
		echo "Or use a zeroed-buffer copy pattern (see copy_vfs_stat_to_user)."; \
		exit 1; \
	else \
		echo "OK: All repr(C) struct copies in audited files are annotated."; \
	fi

# D2-ERR-VFS-FALLIBILITY: mechanized VFS fallibility lint.
# Flags INFALLIBLE heap-growth on recoverable VFS paths (an OOM there panics the
# kernel instead of returning ENOMEM). Pure POSIX grep/awk (no ripgrep — the CI
# lint job provisions nothing). Suppression = comment / fn-scope try_reserve guard /
# DELIBERATE test exclusion (boot self-tests are boot-fatal-by-policy on OOM) /
# bounded string literal / annotation. See docs/design/PO-VFS-01 section 4.2.
lint-fallible: lint-fallible-selftest
	@echo "=== Lint: VFS fallibility (infallible alloc on recoverable paths) ==="
	@HITS=$$(bash scripts/tools/lint_fallible.sh kernel/vfs) ; \
	if [ -n "$$HITS" ]; then \
		echo "ERROR: unguarded infallible-allocation candidates in kernel/vfs:"; \
		echo "$$HITS"; \
		echo ""; \
		echo "Fix: reserve fallibly (try_reserve / FallibleOrderedMap) before growth,"; \
		echo "or annotate on the line or <=3 lines above:"; \
		echo "  // lint-fallible: PREALLOCATED(<evidence>) | BOUNDED(<bound>) | INFALLIBLE-OK(<reason>)"; \
		echo "  // lint-fallible-fn: <token>(<reason>)   (above a fn; blesses its body)"; \
		echo "Grammar: docs/design/PO-VFS-01-vfs-fallibility-contract.md section 4.2."; \
		exit 1; \
	else \
		echo "OK: kernel/vfs infallible-allocation candidates are all guarded/annotated."; \
	fi

# Both-directions self-test (PE-04): proves the lint still CATCHES (violation.rs, exactly
# 21 planted hits) and does not over-flag (annotated_pass.rs, 0 hits) BEFORE it gates the
# tree. A count drift means a regex alternation regressed or the fixture changed unpinned.
lint-fallible-selftest:
	@echo "=== Lint: VFS fallibility self-test (fixtures) ==="
	@N=$$(bash scripts/tools/lint_fallible.sh scripts/lint_fallible_fixtures/violation.rs | grep -c .) ; \
	if [ "$$N" -ne 22 ]; then \
		echo "ERROR: violation fixture caught $$N lines, expected 22."; \
		echo "  (scanner regressed, OR the fixture changed without updating this count)"; \
		exit 1; \
	fi ; \
	P=$$(bash scripts/tools/lint_fallible.sh scripts/lint_fallible_fixtures/annotated_pass.rs | grep -c .) ; \
	if [ "$$P" -ne 0 ]; then \
		echo "ERROR: annotated_pass fixture produced $$P false positive(s), expected 0."; \
		bash scripts/tools/lint_fallible.sh scripts/lint_fallible_fixtures/annotated_pass.rs; \
		exit 1; \
	fi ; \
	echo "OK: lint-fallible self-test (22 caught / 0 false positives)."

# D2-TST-ABI-BYTES: cross-language ABI layout gate.
# Leg A parses the kernel Rust sources (repr(C) layout engine + demand-driven const
# eval); Leg B is an explicit Linux x86-64 KERNEL-ABI reference table (uapi citations,
# NOT glibc variants); Leg C re-checks the reference table against gcc-native structs
# via offsetof/sizeof. Layout only — byte order/overflow/errno are behavioral and are
# covered by `make musl-check`. Exit 0=match, 1=layout mismatch, 2=source-drift/parse/
# toolchain failure (fail closed — no --skip-cc here, so a missing gcc fails the gate).
abi-check:
	@echo "=== ABI layout oracle: kernel Rust source vs Linux x86-64 reference ==="
	python3 scripts/tools/abi_layout_oracle.py --self-test
	python3 scripts/tools/abi_layout_oracle.py --check --work-dir target/abi-oracle

# S7 (#685): Reject new bespoke per-UID / per-namespace quota maps and
# duplicated host-UID resolver helpers outside `mm::resource_ledger` and
# `kernel_core::resource_owner`.
lint-quota-maps: lint-quota-maps-selftest
	@echo "=== Lint: S7 shared resource ledger (no bespoke quota maps) ==="
	@HITS=$$(bash scripts/tools/lint_quota_maps.sh kernel) ; \
	if [ -n "$$HITS" ]; then \
		echo "ERROR: bespoke quota map or duplicated host-UID resolver found:"; \
		echo "$$HITS"; \
		echo ""; \
		echo "Use mm::resource_ledger (ResourceLedger / StaticAtomicLedger) and"; \
		echo "kernel_core::resource_owner instead (see kernel/mm/resource_ledger.rs)."; \
		echo "If a legitimate non-quota map, annotate within 3 lines above:"; \
		echo "  // lint-quota-maps: allow (<reason>)"; \
		exit 1; \
	else \
		echo "OK: no bespoke per-UID / per-namespace quota maps found."; \
	fi

lint-quota-maps-selftest:
	@echo "=== Lint: S7 quota-map lint self-test (fixtures) ==="
	@N=$$(bash scripts/tools/lint_quota_maps.sh scripts/lint_quota_maps_fixtures/violation.rs | grep -c .) ; \
	if [ "$$N" -ne 7 ]; then \
		echo "ERROR: violation fixture caught $$N lines, expected 7."; \
		exit 1; \
	fi ; \
	P=$$(bash scripts/tools/lint_quota_maps.sh scripts/lint_quota_maps_fixtures/annotated_pass.rs | grep -c .) ; \
	if [ "$$P" -ne 0 ]; then \
		echo "ERROR: annotated_pass fixture produced $$P false positive(s), expected 0."; \
		bash scripts/tools/lint_quota_maps.sh scripts/lint_quota_maps_fixtures/annotated_pass.rs; \
		exit 1; \
	fi ; \
	echo "OK: lint-quota-maps self-test (7 caught / 0 false positives)."

# Prevent kernel crates from bypassing klog's public API and calling
# #[doc(hidden)] macro helpers whose signatures are internal to kernel/klog.
lint-klog-internals:
	@echo "=== Lint: checking for direct klog #[doc(hidden)] helper usage ==="
	@HITS=$$(grep -rnE '(^|[^A-Za-z0-9_])(_klog_(print|print_forced|print_ratelimited|output|always_enabled)|klog::OutputMode)([^A-Za-z0-9_]|$$)' kernel/ \
		--include='*.rs' \
		--exclude-dir=klog \
		| grep -vE '^[^:]+:[0-9]+:[[:space:]]*//' \
		| grep -vE '//.*(_klog_(print|print_forced|print_ratelimited|output|always_enabled)|klog::OutputMode)' \
		|| true) ; \
	if [ -n "$$HITS" ]; then \
		echo "ERROR: Direct use of klog #[doc(hidden)] internal helper outside kernel/klog/:"; \
		echo "$$HITS"; \
		echo ""; \
		echo "Use klog's public macros (klog!, klog_ratelimited!, klog_force!) or public"; \
		echo "writers (klog::ring_only_print, klog::nonblocking_print) instead."; \
		exit 1; \
	else \
		echo "OK: No direct klog internal helper usage outside kernel/klog/."; \
	fi

# Unified lint target: runs all CI lint checks.
lint: lint-release lint-smap lint-klog-internals lint-fetch-add lint-repr-c-copy lint-fallible lint-quota-maps abi-check

# ============================================================================
# Extended Test Suite - Stress, Performance, Security, SMP
# ============================================================================

# Stress protocol self-tests reject malformed configs/logs and fake recovery
# before an expensive QEMU run is allowed to start.
stress-test-selftest:
	@echo "=== Running Stress-v2 Host Protocol Self-Tests ==="
	@bash scripts/tests/stress_test_test.sh

# Stress test suite - catches resource leaks and stability issues
stress-test: build-stress ensure-ext3-image
	@echo "=== Running Stress Test Suite ==="
	@bash scripts/tests/stress_test_test.sh
	@STRESS_DURATION=900 STRESS_CPUS=4 bash scripts/gates/stress/stress_test.sh "$(STRESS_ESP)"

stress-test-extended: build-stress ensure-ext3-image
	@echo "=== Running Extended Stress Test Suite ==="
	@bash scripts/tests/stress_test_test.sh
	@STRESS_DURATION=900 STRESS_CPUS=4 bash scripts/gates/stress/stress_test.sh "$(STRESS_ESP)"

# Performance regression gate - prevents accidental slowdowns
test-perf: perf-baseline

# KVM megatest & regression gate (Dimensions 1-7: ABI/P0/P1 regressions,
# headless UEFI, fio/fsx/fsstress/OverlayFS, 2-round power-cut Ext3 recovery,
# micro-benchmarks, Trinity fuzzing, and optional upstream Linux kselftest).
MEGATEST_SUITES ?= regression,headless,storage,powercut,bench,trinity
MEGATEST_ARGS ?=
test-megatest: build
	@echo "=== Running Nilix OS KVM Megatest & Regression Gate ($(MEGATEST_SUITES)) ==="
	@test -x target/userspace-dist/sbin/nilix-init || bash userspace/system/build-musl.sh target/userspace-dist
	@python3 scripts/gates/conformance/megatest_gate.py \
		--suites "$(MEGATEST_SUITES)" \
		$(MEGATEST_ARGS)

# Build a dedicated workload, kernel and ESP. The recorded argv/env plan is the
# plan actually executed; status becomes 0 only after builds and packaging match.
build-mitigation-probe:
	@mkdir -p "$(MITIGATION_TARGET_DIR)"
	python3 -c 'import hashlib,json,os,pathlib,subprocess,sys; \
	root=pathlib.Path(sys.argv[1]); out=(root/sys.argv[2]).resolve(); boot=(root/sys.argv[3]).resolve(); record=root/sys.argv[4]; linker=sys.argv[5]; \
	guest=out/"mitigation_probe.elf"; kernel=out/"x86_64-unknown-none/release/kernel"; loader=boot/"x86_64-unknown-uefi/release/bootloader.efi"; esp=out/"esp"; \
	flags="-C link-arg=-T"+linker+" -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong"; \
	steps=[{"cwd":str(root),"argv":["musl-gcc","-std=c11","-static","-O2","-Wall","-Wextra","-Werror","-o",str(guest),"userspace/mitigation_probe.c"],"env":{}}, \
	{"cwd":str(root/"bootloader"),"argv":["cargo","+nightly-2025-12-08","build","--release","--target","x86_64-unknown-uefi","--features","kaslr","--locked"],"env":{"CARGO_TARGET_DIR":str(boot),"RUSTFLAGS":"","CARGO_ENCODED_RUSTFLAGS":""}}, \
	{"cwd":str(root/"kernel"),"argv":["cargo","+nightly-2025-12-08","build","--release","--target","x86_64-unknown-none","-Z","build-std=core,alloc,compiler_builtins","--features","mitigation_probe","--locked"],"env":{"CARGO_TARGET_DIR":str(out),"RUSTFLAGS":flags,"CARGO_ENCODED_RUSTFLAGS":"\x1f".join(flags.split()),"ZERO_OS_MITIGATION_PROBE_ELF":str(guest)}}, \
	{"cwd":str(root),"argv":["mkdir","-p",str(esp/"EFI/BOOT")],"env":{}}, \
	{"cwd":str(root),"argv":["cp",str(loader),str(esp/"EFI/BOOT/BOOTX64.EFI")],"env":{}}, \
	{"cwd":str(root),"argv":["cp",str(kernel),str(esp/"kernel.elf")],"env":{}}, \
	{"cwd":str(root),"argv":["cmp","-s",str(kernel),str(esp/"kernel.elf")],"env":{}}, \
	{"cwd":str(root),"argv":["cmp","-s",str(loader),str(esp/"EFI/BOOT/BOOTX64.EFI")],"env":{}}]; \
	evidence={"target":"build-mitigation-probe","status":None,"steps":steps,"outputs":{}}; record.write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8"); \
	[subprocess.run(step["argv"],cwd=step["cwd"],env={**os.environ,**step["env"]},check=True) for step in steps]; \
	evidence.update(status=0,outputs={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [guest,kernel,loader,esp/"kernel.elf",esp/"EFI/BOOT/BOOTX64.EFI"]}); record.write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8")' \
	"$(CURDIR)" "$(MITIGATION_TARGET_DIR)" "$(MITIGATION_BOOT_TARGET_DIR)" "$(MITIGATION_BUILD_JSON)" "$(KERNEL_LD)"

# Optional actual mechanism proof; it does not qualify full KPTI/retpoline.
test-security-mitigations:
	@test -n "$(MITIGATION_INPUT_MANIFEST)" && test -n "$(MITIGATION_REVISION)" || { \
		echo "Set MITIGATION_INPUT_MANIFEST and MITIGATION_REVISION for the exact validation tree." >&2; exit 2; }
	$(MAKE) build-mitigation-probe
	python3 scripts/gates/qemu/mitigation_check.py --runtime --smp 4 --timeout "$(MITIGATION_TIMEOUT)" \
		--kernel-elf "$(MITIGATION_KERNEL)" --esp "$(MITIGATION_ESP)" \
		--input-manifest "$(MITIGATION_INPUT_MANIFEST)" --revision "$(MITIGATION_REVISION)" \
		--build-command-json "$(MITIGATION_BUILD_JSON)" --artifacts "$(MITIGATION_ARTIFACTS)"

# Melting test - sustained maximum load (real hardware only)
test-melting:
	@echo "=== Running Melting Test Suite ==="
	@echo "WARNING: Melting tests should be run on real hardware"
	@MELT_DURATION=900 bash scripts/gates/performance/melting_test.sh

# Extended SMP validation - 8-core and 16-core stress
test-smp-extended: build
	@echo "=== Running Extended SMP Test Suite ==="
	@bash scripts/gates/boot/extended_smp_test.sh esp

# Independent 32-vCPU functional check; window mode retains the full soak.
test-smp-32core: build
	@EXTENDED_SMP_CPUS=32 bash scripts/gates/boot/extended_smp_test.sh esp

# Comprehensive test suite - all test categories
test-comprehensive: build build-musl-test build-stress
	@echo "=== Running Comprehensive Test Suite ==="
	@echo ""
	@echo "1. Boot health check..."
	@bash scripts/gates/boot/boot_check.sh esp || exit 1
	@echo ""
	@echo "2. Runtime test suite..."
	@bash scripts/gates/boot/kernel_test.sh esp || exit 1
	@echo ""
	@echo "3. Musl conformance..."
	@bash scripts/gates/boot/musl_check.sh "$(MUSL_ESP)" || exit 1
	@echo ""
	@echo "4. SMP 2-core validation..."
	@bash scripts/gates/boot/smp_test.sh esp || exit 1
	@echo ""
	@echo "5. SMP 4-core validation..."
	@bash scripts/gates/boot/smp_test_4core.sh esp || exit 1
	@echo ""
	@echo "6. Extended SMP validation..."
	@bash scripts/gates/boot/extended_smp_test.sh esp || exit 1
	@echo ""
	@comp_dir=$$(mktemp -d "$(CURDIR)/.r180-comprehensive-disk.XXXXXX") || exit 1; \
	base_image="$$comp_dir/disk-ext2.img"; \
	ext3_image="$$comp_dir/ext3-gate.img"; \
	trap 'rm -f "$$ext3_image" "$$base_image"; rmdir "$$comp_dir"' 0; \
	trap 'exit 129' 1; trap 'exit 130' 2; trap 'exit 131' 3; trap 'exit 143' 15; \
	$(ENSURE_EXT3_MAKE) -C "$$comp_dir" -f "$(CURDIR)/Makefile" ensure-ext3-image || exit 1; \
	cp "$$base_image" "$$ext3_image" || exit 1; \
	echo "7. Ext3/JBD2 production gate..."; \
	OVMF_PATH="$(OVMF_PATH)" KERNEL_TEST_DISK="$$ext3_image" bash scripts/gates/boot/kernel_test.sh esp || exit 1; \
	echo ""; \
	echo "8. Stress test suite..."; \
	bash scripts/tests/stress_test_test.sh || exit 1; \
	STRESS_DURATION=900 STRESS_DISK_IMAGE="$$base_image" bash scripts/gates/stress/stress_test.sh "$(STRESS_ESP)" || exit 1
	@echo ""
	@echo "9. Performance regression gate..."
	@$(MAKE) test-perf
	@echo ""
	@echo "=== ✅ Comprehensive Test Suite PASSED ==="

# Quick smoke test - essential gates only
test-quick: build
	@echo "=== Running Quick Smoke Test ==="
	@bash scripts/gates/boot/boot_check.sh esp || exit 1
	@bash scripts/gates/boot/kernel_test.sh esp || exit 1
	@echo "=== ✅ Quick Smoke Test PASSED ==="

# ──────────────────────────────────────────────────────────────────────────
# Code-style + clippy gates — plain local cargo, exactly what CI runs.
# `make fmt-check` / `make clippy` need a local Rust toolchain (see
# CONTRIBUTING.md). The .githooks/pre-push hook runs them automatically before
# each push: locally when a toolchain is present, or offloaded over SSH for a
# toolchain-less mirror. Enable it with `make hooks` (or the pre-commit
# framework via .pre-commit-config.yaml — pick ONE, see CONTRIBUTING.md).
# rustfmt.toml pins newline_style=Windows (the repo is CRLF) so fmt is stable.
# ──────────────────────────────────────────────────────────────────────────

# Hosted unit tests for the explicit kernel sub-crate allowlist. The runner
# preserves Rust's default-parallel scheduler, isolates Cargo target dirs, and
# count-pins every suite so a missing registration/filter cannot pass as 0 tests.
test-hosted-subcrates:
	@bash scripts/tools/hosted_subcrate_tests.sh

# Enable the repo's pre-push hook (runs fmt-check + clippy before each push).
hooks:
	git config --local core.hooksPath .githooks
	@echo "OK: pre-push hook enabled (core.hooksPath=.githooks). Bypass once with: SKIP_PREPUSH=1 git push"

# Auto-format every crate: the workspace (bootloader + kernel and its path-dep
# sub-crates) plus the workspace-excluded userspace crate.
fmt:
	cargo fmt --all
	cd userspace && cargo fmt --all

# Verify formatting without writing. Fails (exit 1) if anything is unformatted.
fmt-check:
	@echo "=== cargo fmt --check (workspace) ==="
	cargo fmt --all -- --check
	@echo "=== cargo fmt --check (userspace) ==="
	cd userspace && cargo fmt --all -- --check
	@echo "OK: all crates are rustfmt-clean."

# Clippy across all three build units (separate target dirs so they don't clash
# with `make build`). Fails on clippy ERRORS (deny-by-default correctness lints);
# warnings are reported but non-blocking.
clippy:
	@echo "=== clippy: bootloader (UEFI) ==="
	cd bootloader && CARGO_TARGET_DIR=../clippy-bootloader-target \
		cargo clippy --release --target x86_64-unknown-uefi --features kaslr
	@echo "=== clippy: kernel (bare-metal, build-std) ==="
	cd kernel && CARGO_TARGET_DIR=../clippy-kernel-target \
		cargo clippy --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins
	@echo "=== clippy: userspace (build-std) ==="
	cd userspace && CARGO_TARGET_DIR=clippy-userspace-target \
		cargo clippy --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins
	@echo "OK: clippy reports no errors."

clean:
	cargo clean
	rm -rf kernel-target
	rm -rf bootloader-target
	rm -rf hosted-subcrate-target
	rm -rf esp
	rm -rf esp-stress
	rm -f userspace/stress_runner.elf kernel/src/stress_runner.elf
	rm -f qemu-debug.log qemu-verbose.log qemu-smp.log

# AFL++ Fuzzing Targets
# NOTE: AFL++ QEMU mode cannot fuzz bare-metal x86_64-unknown-none kernel.
#       See docs/fuzz/AFL_STATUS.md for alternatives (userspace wrappers or libFuzzer).
afl-seeds:
	@echo "=== 生成AFL++种子语料库 ==="
	python3 scripts/fuzz/generate_afl_seeds.py

afl-fuzz: build afl-seeds
	@echo "=== 运行AFL++单实例模糊测试 ==="
	@echo "⚠️  WARNING: AFL++ QEMU mode cannot fuzz bare-metal x86_64-unknown-none kernel."
	@echo "    This will fail with 'Unable to request new process from fork server'."
	@echo "    See docs/fuzz/AFL_STATUS.md for alternatives (userspace wrappers or libFuzzer)."
	@echo ""
	chmod +x scripts/fuzz/afl_fuzz.sh
	./scripts/fuzz/afl_fuzz.sh --kernel kernel-target/x86_64-unknown-none/release/kernel

afl-fuzz-parallel: build afl-seeds
	@echo "=== 运行AFL++并行模糊测试 ==="
	@echo "⚠️  WARNING: AFL++ QEMU mode cannot fuzz bare-metal x86_64-unknown-none kernel."
	@echo "    See docs/fuzz/AFL_STATUS.md for alternatives."
	@echo ""
	chmod +x scripts/fuzz/afl_parallel.sh
	./scripts/fuzz/afl_parallel.sh \
		--kernel kernel-target/x86_64-unknown-none/release/kernel \
		--instances $(INSTANCES)

afl-triage:
	@echo "=== 分类AFL++崩溃发现 ==="
	chmod +x scripts/fuzz/afl_triage.sh
	@if [ -d fuzz/afl_findings ]; then \
		for fuzzer in fuzz/afl_findings/fuzzer*/crashes; do \
			if [ -d "$$fuzzer" ]; then \
				./scripts/fuzz/afl_triage.sh "$$fuzzer"; \
			fi; \
		done; \
	else \
		echo "错误: 未找到AFL++结果目录 fuzz/afl_findings"; \
		echo "请先运行 'make afl-fuzz' 或 'make afl-fuzz-parallel'"; \
	fi

# 用于连接到QEMU监视器
monitor:
	telnet localhost 45454

# 显示帮助信息
help:
	@echo "Zero-OS Makefile 使用说明"
	@echo "================================"
	@echo "构建命令:"
	@echo "  make build        - 编译bootloader和kernel（默认hello程序）"
	@echo "  make build-shell  - 编译bootloader和kernel（交互式shell）"
	@echo ""
	@echo "运行模式:"
	@echo "  make run          - 图形窗口模式（推荐，可看到VGA输出）"
	@echo "  make run-serial   - 串口输出模式（终端显示）"
	@echo "  make run-blk      - virtio-blk磁盘模式（图形）"
	@echo "  make run-blk-serial - virtio-blk磁盘模式（串口）"
	@echo "  make run-shell    - 串口模式运行交互式Shell（终端输入输出）"
	@echo "  make run-shell-gui - 图形模式运行交互式Shell（VGA+键盘）"
	@echo "  make run-debug    - 调试模式（显示中断和CPU状态）"
	@echo "  make run-verbose  - 详细调试（记录到文件）"
	@echo "  make run-both     - 图形+串口组合模式"
	@echo "  make debug        - GDB调试模式（等待GDB连接）"
	@echo "  make test         - 运行时套件门禁（Test Summary + panic/NX；exit 0/1/2）"
	@echo "  make test-strict  - 严格运行时门禁（ZERO_OS_STRICT_TESTS=1，QUALIFIED 记为失败）"
	@echo "  make test-strict-smp4 - 同上，4 个 vCPU（KERNEL_TEST_CPUS=4）"
	@echo "  make test-hosted-subcrates - 主机侧内核子 crate 测试（动态测试清单 + 3 compile checks，默认并行，精确身份门禁）"
	@echo ""
	@echo "SMP多核模式:"
	@echo "  make run-smp      - 启用SMP多核模式（默认2核）"
	@echo "  make run-smp SMP_CPUS=4 - 指定4核"
	@echo "  make run-smp-debug - SMP调试模式（记录中断到qemu-smp.log）"
	@echo ""
	@echo "Fuzzing (AFL++) [⚠️  Disabled - incompatible with bare-metal kernel]:"
	@echo "  make afl-seeds    - 生成AFL++种子语料库"
	@echo "  make afl-fuzz     - 运行单实例AFL++模糊测试（会失败，见AFL_STATUS.md）"
	@echo "  make afl-fuzz-parallel INSTANCES=4 - 并行运行多个AFL++实例（会失败）"
	@echo "  make afl-triage   - 分类AFL++崩溃发现"
	@echo "  NOTE: AFL++ cannot fuzz bare-metal kernel. Use libFuzzer instead (see docs/fuzz/)."
	@echo ""
	@echo "清理命令:"
	@echo "  make clean        - 清理所有构建文件"
	@echo ""
	@echo "提示:"
	@echo "  - 图形模式可以看到完整的VGA输出和集成测试结果"
	@echo "  - 串口模式适合通过脚本自动化测试"
	@echo "  - Shell串口模式：使用终端输入输出，按Ctrl+A X退出"
	@echo "  - Shell图形模式：使用PS/2键盘和VGA显示，Ctrl+Alt+G释放鼠标"
	@echo "  - 调试模式会在qemu-debug.log中记录详细信息"
	@echo "  - SMP模式会启动多个CPU核心，可用SMP_CPUS环境变量指定数量"
	@echo "  - AFL++模糊测试需要先安装AFL++工具链"
	@echo "  - 按Ctrl+C可以随时停止QEMU或AFL++"

# ============================================================================
# KCOV: Kernel Code Coverage for Fuzzing
# ============================================================================

# Rebuild the deterministic guest executor from source on every KCOV build.
build-kcov-runner:
	@echo "=== Building deterministic KCOV guest executor ==="
	musl-gcc -std=c11 -static -O2 -Wall -Wextra -Werror \
		-o "$(KCOV_RUNNER_USER)" userspace/fuzz_runner.c
	cp "$(KCOV_RUNNER_USER)" "$(KCOV_RUNNER_EMBEDDED)"
	@cmp -s "$(KCOV_RUNNER_USER)" "$(KCOV_RUNNER_EMBEDDED)"
	@echo "KCOV guest SHA-256: $$(sha256sum "$(KCOV_RUNNER_EMBEDDED)" | awk '{print $$1}')"
	@readelf -h "$(KCOV_RUNNER_EMBEDDED)" | grep "Entry\|Type"

# Build the isolated kernel artifact containing the freshly built guest.
build-kcov: build-kcov-runner
	@echo "=== 构建 Bootloader (UEFI) ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== 构建 Kernel (Bare Metal) with KCOV ==="
	cd kernel && \
	CARGO_TARGET_DIR=../$(KCOV_TARGET_DIR) \
	RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,kcov,fuzz_runner

	@echo "=== Preparing isolated KCOV ESP ==="
	mkdir -p "$(KCOV_ESP_DIR)"

	@echo "Copying bootloader to the KCOV ESP"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi "$(KCOV_ESP_DIR)/BOOTX64.EFI"

	@echo "Copying the isolated KCOV kernel to the KCOV ESP"
	cp "$(KCOV_KERNEL)" "$(KCOV_ESP)/kernel.elf"
	@cmp -s "$(KCOV_KERNEL)" "$(KCOV_ESP)/kernel.elf"
	@echo "KCOV kernel SHA-256: $$(sha256sum "$(KCOV_ESP)/kernel.elf" | awk '{print $$1}')"

	@echo "=== 内核信息 ==="
	@readelf -h "$(KCOV_ESP)/kernel.elf" | grep "Entry\|Type"
	@echo "=== 构建完成（KCOV模式）==="

# Run the KCOV kernel interactively from its single isolated ESP.
run-kcov: QEMU_ESP := $(KCOV_ESP)
run-kcov: build-kcov
	@echo "=== 启动内核（KCOV模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic

# Boot QEMU and validate the deterministic guest executor markers.
test-kcov: build-kcov
	bash scripts/gates/qemu/fuzz_runner_test.sh "$(KCOV_ESP)"


# === Syzkaller-Style Executor Kernel (embeds nilix_syz_executor.elf) ===

# Build the syz guest executor and copy it into the kernel source tree so the
# syz_executor feature can include_bytes! it. Mirrors build-kcov-runner.
build-syz-executor-embedded:
	@echo "=== Building syzkaller guest executor (embedded) ==="
	musl-gcc -std=c11 -static -O2 -Wall -Wextra -Werror \
		-o "$(SYZ_EXEC_USER)" userspace/nilix_syz_executor.c
	cp "$(SYZ_EXEC_USER)" "$(SYZ_EXEC_EMBEDDED)"
	@cmp -s "$(SYZ_EXEC_USER)" "$(SYZ_EXEC_EMBEDDED)"
	@echo "syz executor SHA-256: $$(sha256sum "$(SYZ_EXEC_EMBEDDED)" | awk '{print $$1}')"
	@readelf -h "$(SYZ_EXEC_EMBEDDED)" | grep "Entry\|Type"

# Build the isolated kernel that boots the syz guest executor (reads a fuzz
# program from the mounted ext3 disk, emits NILIX_SYZ_V2_* markers). Mirrors
# build-kcov but with --features kcov,syz_executor and its own ESP. build-kcov
# (esp-kcov, fuzz_runner.elf) stays the deterministic test-kcov path — untouched.
build-syz-kcov: build-syz-executor-embedded
	@echo "=== Building bootloader for syz executor kernel ==="
	cd bootloader && \
	CARGO_TARGET_DIR=../bootloader-target cargo build --release --target x86_64-unknown-uefi --features kaslr

	@echo "=== Building isolated syz-executor kernel ==="
	cd kernel && \
	CARGO_TARGET_DIR=../$(SYZ_TARGET_DIR) \
	RUSTFLAGS="-C link-arg=-T$(KERNEL_LD) -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-pie -C relocation-model=pie -C code-model=kernel -C panic=abort -Z retpoline --cfg nilix_retpoline -Z stack-protector=strong" \
	cargo build --release --target x86_64-unknown-none -Z build-std=core,alloc,compiler_builtins --features retpoline,kcov,syz_executor

	@echo "=== Preparing isolated syz-executor ESP ==="
	mkdir -p "$(SYZ_ESP_DIR)"
	cp bootloader-target/x86_64-unknown-uefi/release/bootloader.efi "$(SYZ_ESP_DIR)/BOOTX64.EFI"
	cp "$(SYZ_KERNEL)" "$(SYZ_ESP)/kernel.elf"
	@cmp -s "$(SYZ_KERNEL)" "$(SYZ_ESP)/kernel.elf"
	@echo "syz-executor kernel SHA-256: $$(sha256sum "$(SYZ_ESP)/kernel.elf" | awk '{print $$1}')"
	@readelf -h "$(SYZ_ESP)/kernel.elf" | grep "Entry\|Type"
	@echo "=== 构建完成（syz executor 模式）==="

# Run the syz-executor kernel interactively from its single isolated ESP.
run-syz-kcov: QEMU_ESP := $(SYZ_ESP)
run-syz-kcov: build-syz-kcov
	@echo "=== 启动内核（syz executor 模式）==="
	@echo "提示：按Ctrl+A然后按X退出QEMU"
	$(QEMU) $(QEMU_COMMON) \
		-nographic


# === Phase 8: Cargo-Fuzz Integration with QEMU Executor ===

# Build prerequisites for QEMU-based cargo-fuzz
build-fuzz-qemu-deps: build-syz-kcov
	@echo "=== QEMU Fuzzing Prerequisites Ready ==="

# A finite gate must execute known valid inputs and verify process/guest evidence.
fuzz-qemu-smoke: build-fuzz-qemu-deps
	python3 scripts/gates/qemu/qemu_fuzz_smoke.py --kernel "$(SYZ_ESP)/kernel.elf"

fuzz-qemu-seeds:
	cargo +nightly-2025-12-08 run --manifest-path fuzz/Cargo.toml \
		--target x86_64-unknown-linux-gnu --locked --features qemu-executor \
		--example qemu_smoke -- fuzz/corpus/fuzz_syscall_qemu

# Run extended QEMU fuzzing campaign (1 hour)
fuzz-qemu-campaign: build-fuzz-qemu-deps fuzz-qemu-seeds
	@echo "=== Running 1-Hour QEMU Fuzzing Campaign ==="
	cd fuzz && \
	cargo +nightly fuzz run fuzz_syscall_qemu --features qemu-executor -- \
		-max_total_time=3600 \
		-timeout=1200 \
		-rss_limit_mb=4096 \
		-print_final_stats=1

# Run overnight QEMU fuzzing (8 hours)
fuzz-qemu-overnight: build-fuzz-qemu-deps fuzz-qemu-seeds
	@echo "=== Running Overnight QEMU Fuzzing (8 hours) ==="
	cd fuzz && \
	cargo +nightly fuzz run fuzz_syscall_qemu --features qemu-executor -- \
		-max_total_time=28800 \
		-timeout=1200 \
		-rss_limit_mb=8192 \
		-print_final_stats=1

# Parallel QEMU fuzzing with 4 workers (requires 4x memory)
fuzz-qemu-parallel: build-fuzz-qemu-deps fuzz-qemu-seeds
	@echo "=== Running Parallel QEMU Fuzzing (4 workers) ==="
	cd fuzz && \
	cargo +nightly fuzz run fuzz_syscall_qemu --features qemu-executor --jobs=4 -- \
		-max_total_time=3600 \
		-timeout=1200 \
		-rss_limit_mb=4096 \
		-print_final_stats=1

# Kani proofs over production source (tools/kani_proofs/README.md).
# KANI_RULE selects the rules whose name contains the text.
.PHONY: kani kani-watch kani-mutations
kani:
	python3 tools/kani_proofs/run.py --rule "$(KANI_RULE)"

kani-watch:
	python3 tools/kani_proofs/run.py --watch --rule "$(KANI_RULE)"

kani-mutations:
	python3 tools/kani_proofs/run.py --mutations --rule "$(KANI_RULE)"

# List all available cargo-fuzz targets
fuzz-list:
	@echo "=== Available Cargo-Fuzz Targets ==="
	@cd fuzz && cargo +nightly fuzz list

# Clean cargo-fuzz artifacts and corpus
fuzz-clean:
	@echo "=== Cleaning Cargo-Fuzz Artifacts ==="
	rm -rf fuzz/corpus/* fuzz/artifacts/* fuzz/coverage/*
	rm -rf fuzz/target/
	@echo "=== Cleaned ==="

