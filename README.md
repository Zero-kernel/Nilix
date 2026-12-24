<div align="center">

<img src="assets/nilix.png" alt="Nilix" width="420">

# Nilix

### An experimental x86_64 kernel and OS, written from scratch in Rust

**N**ilix **I**s **L**inux **I**ndependent e**X**istence: a clean-room Rust x86_64 kernel
implementing a broad Linux-compatible syscall ABI, capability/LSM/Landlock/seccomp/eBPF
security architecture, and EEVDF SMP scheduling. It boots through UEFI and runs both static
musl binaries and dynamic **GNU/glibc 2.41** (`ET_DYN` + vDSO) workloads — including
Wayland desktops (**GNOME Shell 48**, **KDE Plasma 6**, **Weston 14**), Firefox ESR,
BusyBox OCI containers, Node.js, and Rust toolchains.

[![CI](https://img.shields.io/github/actions/workflow/status/Zero-kernel/Nilix/ci.yml?branch=main&style=flat&logo=githubactions&logoColor=white&label=CI)](https://github.com/Zero-kernel/Nilix/actions/workflows/ci.yml)
[![Megatest](https://img.shields.io/github/actions/workflow/status/Zero-kernel/Nilix/megatest.yml?branch=main&style=flat&logo=githubactions&logoColor=white&label=megatest)](https://github.com/Zero-kernel/Nilix/actions/workflows/megatest.yml)
[![Fuzzing](https://img.shields.io/github/actions/workflow/status/Zero-kernel/Nilix/fuzz.yml?branch=main&style=flat&logo=githubactions&logoColor=white&label=fuzzing)](https://github.com/Zero-kernel/Nilix/actions/workflows/fuzz.yml)
[![Rust](https://img.shields.io/badge/rust-nightly--2025--12--08-orange?style=flat&logo=rust)](rust-toolchain.toml)
[![Platform](https://img.shields.io/badge/platform-x86__64%20%7C%20UEFI-blue?style=flat)](#quick-start)
[![Release](https://img.shields.io/github/v/release/Zero-kernel/Nilix?include_prereleases&style=flat&label=release)](https://github.com/Zero-kernel/Nilix/releases)
[![License](https://img.shields.io/badge/license-Apache%20%7C%20GPL%20%7C%20AGPL%20%7C%20CC%20BY-blue?style=flat)](#license)
[![Stars](https://img.shields.io/github/stars/Zero-kernel/Nilix?style=flat&logo=github)](https://github.com/Zero-kernel/Nilix/stargazers)

**English** · [中文](README_zh.md)

**[Why Nilix](#why-nilix) · [Status](#status) · [Capabilities](#capabilities) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Tests and CI](#tests-and-ci) · [Roadmap](#roadmap) · [FAQ](#faq)**

</div>

---

## Why Nilix?

Nilix grows Linux compatibility one verified contract at a time, under one rule:
**Safety > Correctness > Efficiency > Performance**. It is not a Linux fork; every
subsystem is written from scratch in Rust, and compatibility claims are backed by
hosted tests, QEMU/KVM gates, and security audits rather than assumption.

- **From scratch in Rust**: **25 kernel library crates**, from the UEFI loader and
  page-table/VFS/block/network stacks to eBPF, `io_uring`, and DRM/KMS — none derived
  from Linux.
- **Broad verified Linux x86_64 ABI**: 280+ dispatched Linux syscalls supporting both
  static ELF/musl and dynamic `ET_DYN`/`PT_INTERP`/vDSO **glibc 2.41** binaries,
  thread groups, nested signals, full PTY/TTY job control, `ptrace` fork/vfork/clone/exit
  tracing, `futex`/`futex_waitv`/PI-futex, `epoll`/`poll`/`select`, and `io_uring`.
- **SMP EEVDF scheduling**: per-CPU EEVDF scheduler with wakeup preemption, `WF_SYNC`
  IPC affinity, work stealing, affinity/cpuset, APIC/IPI/TLB shootdown, RCU, and a
  32-vCPU SMP CI gate.
- **Rich storage, filesystems, and networking**: `ext2`/`ext3`/`ext4` (with JBD2,
  `PUNCH_HOLE`, `SEEK_DATA`/`SEEK_HOLE`, `O_DIRECT`, and durability barriers),
  sparse `ramfs`/`tmpfs` (`O_TMPFILE`, `RENAME_EXCHANGE`, `RENAME_WHITEOUT`), `OverlayFS`, `SquashFS`,
  `ISO9660`, `FAT32`, `FUSE`, `VirtIO-FS`, `hugetlbfs`, `procfs`/`sysfs`/`devfs`/`cgroupfs`/`bpffs`/`tracefs`;
  NVMe, AHCI/SATA, VirtIO-blk, USB xHCI Mass Storage, loop, and device-mapper;
  VirtIO-net & e1000 with IPv4/IPv6/TCP/UDP, `AF_UNIX`, `AF_NETLINK`, `AF_PACKET`,
  `AF_VSOCK`, conntrack/firewall, and per-netns routing.
- **Defense-in-depth security**: generation-checked capabilities, LSM hooks, Landlock,
  IMA, seccomp-BPF (`TSYNC`) & pledge, eBPF (`BPF_PROG_LOAD`/BTF/trampolines),
  all major Linux namespaces (including multi-extent `user_ns` & idmapped mounts) & cgroup v2,
  KPTI dual-root CR3 isolation, compiler Retpoline (`-Z retpoline` + ELF coverage oracle),
  NX/W^X, SMEP/SMAP/UMIP, KASLR, hash/HMAC audit, and an Intel VT-d path verified under QEMU Q35 + EDU.
- **Evidence over claims**: dynamically enumerated, identity-checked hosted unit tests per profile,
  85 discovered `RuntimeTest`s, a 7-dimension KVM Megatest against Debian 13 userspace,
  QEMU boot/SMP/32-vCPU/musl/mitigation/IOMMU/KCOV gates, 11 libFuzzer campaigns,
  and continuous adversarial P0/P1/P2 kernel audits.

## Status

> [!NOTE]
> Nilix OS is under active development (**v1.6.0** stable, official 4-ISO UEFI lineup,
> with rolling `nkpkg.tar.zst` updates). It boots and runs real Debian 13 (glibc 2.41)
> Wayland desktops, OCI containers, and developer workloads under QEMU/KVM, while
> bare-metal hardware qualification and production livepatch remain open work.

| Area | Where it stands (2026-12) |
| --- | --- |
| **Latest release** | **Nilix OS 1.6.0** (Stable / Latest): Fedora-style 4-ISO UEFI lineup (`all-in-one`, `workstation-gnome`, `kde-plasma`, `server-cli`) + signed rolling `nkpkg.tar.zst` kernel packages |
| **Recent kernel work** | `mremap(MREMAP_FIXED\|MREMAP_DONTUNMAP)` (#413); `RENAME_WHITEOUT` (#415); compiler Retpoline (`-Z retpoline`) + final-ELF indirect-branch coverage oracle (#416); `ptrace` hardware debug-register watchpoints (`DR0`–`DR3`/`DR6`/`DR7`) (#418); multi-extent `uid_map`/`gid_map` & `mount_setattr(MOUNT_ATTR_IDMAP)` idmapped mounts (#419); POSIX RT queued signals & per-UID `RLIMIT_SIGPENDING` accounting (#420); Linux 7.x defaults & limits alignment (#370–#373); >256 MiB demand-paged ELF exec & chunked page-cache LRU (#374, #376); nested signal delivery & PTY/TTY job control & CPU itimers (#375, #377); `io_uring` `EPOLL_CTL`/`MSG_RING`/xattr/`FTRUNCATE`/`BIND`/`LISTEN` (#402); `ptrace` `TRACEFORK`/`VFORK`/`CLONE`/`VFORKDONE`/`EXIT` (#404); `O_DIRECT`, `MAP_HUGETLB` `ENOMEM`, `RENAME_EXCHANGE`, `CLOCK_TAI` (#407); sparse `tmpfs` & ext2/ext4 `PUNCH_HOLE`/`SEEK_DATA`/`SEEK_HOLE` (#401); `O_TMPFILE` (#399); `openat2` & `CLOCK_REALTIME` VFS timestamps (#397–#398); cgroup `rmdir` reparenting (#400) |
| **Verification** | hosted unit tests with exact test-identity checks per debug/release profile; **85** `RuntimeTest`s; 15-job CI workflow (32-vCPU SMP, musl, mitigation, IOMMU, KCOV fuzz, Retpoline ELF oracle, ABI layout oracle, VFS fallibility lint) plus dedicated 7-dimension KVM Megatest workflow |
| **Not qualified yet** | Physical bare-metal & physical VT-d hardware qualification ([#261](https://github.com/Zero-kernel/Nilix/issues/261)), broad bare-metal Wi-Fi/GPU/ACPI power-management drivers, production livepatch, and deprivileging Ring-0 services |

Details: [security status](https://github.com/Zero-kernel/Nilix-docs/blob/main/security-audit-status.md) ·
[releases](https://github.com/Zero-kernel/Nilix/releases) ·
[commit history](https://github.com/Zero-kernel/Nilix/commits/main/).

## Capabilities

What works today, and what is still missing or unqualified. A subsystem is never called
complete just because its source files exist.

### Core kernel

| Component | What works | Still missing / not qualified |
| --- | --- | --- |
| UEFI and boot | PIE kernel loading/relocation, memory-map handoff, KASLR placement, ACPI >1 GiB, framebuffer/serial console, automatic installed-disk detection on reboot from Live ISO/USB | x86_64 only; broader bare-metal UEFI firmware & early-boot W+X qualification |
| Memory | Buddy + slab + NUMA + charged fallible containers, chunked page-cache LRU, `kswapd0` reclaim / `kcompactd0` compaction / `bdi-flush` writeback, anonymous & `MAP_SHARED` file mappings (with detached coherence), `MAP_FIXED`/`MAP_FIXED_NOREPLACE`, `mremap` (`MREMAP_MAYMOVE`, `MREMAP_FIXED`, `MREMAP_DONTUNMAP`), `userfaultfd`, `memfd_create` + seals, `MAP_HUGETLB` (2 MiB static pool with fail-closed `ENOMEM`) + `hugetlbfs` + THP (`khugepaged`), swap & OOM killer | 1 GiB physical hugepage backing, broader physical NUMA topology validation |
| Process lifecycle | Static & dynamic (`ET_DYN`/`PT_INTERP`/vDSO) ELF, >256 MiB demand-paged exec, `fork`/`vfork`/`clone`/`clone3`, `execve`/`execveat`, `wait4`/`waitid` (`P_ALL`/`P_PID`/`P_PGID`/`P_PIDFD`, `WNOHANG`/`WNOWAIT`/`WUNTRACED`/`WCONTINUED`, `rusage`), `SA_NOCLDWAIT`/`SIGCHLD` `siginfo_t`, `ptrace` (`TRACEME`/`ATTACH`/`SEIZE`, `O_TRACEFORK`/`VFORK`/`CLONE`/`VFORKDONE`/`EXIT` + child auto-attach, x86_64 hardware debug-register breakpoints & watchpoints `DR0`–`DR3`/`DR6`/`DR7`) | Obscure `clone3`/`ptrace`/`rusage` edge cases |
| Threads, signals and timers | Full thread groups (`CLONE_VM`/`SIGHAND`/`THREAD`/`FILES`/`FS`/`PARENT`), `tkill`/`tgkill`/`rt_sigqueueinfo`/`rt_tgsigqueueinfo`, POSIX real-time queued signals (`SIGRTMIN..SIGRTMAX` FIFO + `siginfo_t` payloads, `SI_MESGQ`, `signalfd` `SI_TIMER`/FIFO rollback) with per-UID `RLIMIT_SIGPENDING` accounting, nested signal delivery, `sigaltstack`, `rt_sigsuspend`/`sigwait`/`rt_sigtimedwait`, FS/GS TLS across SMP migration, `ITIMER_REAL`/`VIRTUAL`/`PROF`, POSIX timers & `clock_*` (`REALTIME`, `MONOTONIC`, `BOOTTIME`, `TAI`, `PROCESS`/`THREAD_CPUTIME_ID`) | Niche timer notification edge cases (e.g., `SIGEV_THREAD` userspace timer threads) |
| Scheduler and SMP | Per-CPU EEVDF scheduler, wakeup preemption, `WF_SYNC` IPC affinity, work stealing, affinity/cpuset, APIC/IPI/TLB shootdown, RCU, multi-CPU `/proc/stat` (`USER_HZ=100`) & `/proc/schedstat`, 4-vCPU & 32-vCPU SMP CI gates | Long-duration bare-metal high-core thermal/scalability qualification; 64-CPU boot remains a reject ceiling |

### IPC, files, storage and networking

| Component | What works | Still missing / not qualified |
| --- | --- | --- |
| IPC and async I/O | Capability-backed pipes, `epoll`/`poll`/`ppoll`/`select`/`pselect6`, `eventfd`/`timerfd`/`signalfd`/`pidfd`, SysV IPC (`shm`/`sem`/`msg`), POSIX message queues (`mq_open`/`mq_unlink`/`mq_timedsend`/`mq_timedreceive`/`mq_notify` with `SI_MESGQ`/`mq_getsetattr`), `flock`/`fcntl` locks/leases, `futex` (`WAIT`/`WAKE`/`REQUEUE`/`CMP_REQUEUE`/`WAKE_OP`/bitsets/PI-futex/`futex_waitv` + robust lists), `io_uring` (`SQPOLL`, `REGISTER_BUFFERS`/`READ_FIXED`/`WRITE_FIXED`, `REGISTER_FILES`/`IOSQE_FIXED_FILE`, multishot `ACCEPT`/`RECV` & provided buffer rings, `READ`/`WRITE`/`POLL`/`OPENAT`/`STATX`/`FSYNC`/`SOCKET`/`CONNECT`/`ACCEPT`/`SEND`/`RECV`/`EPOLL_CTL`/`MSG_RING`/xattr/`FTRUNCATE`/`BIND`/`LISTEN`) | Remaining `io_uring` opcodes (e.g., `SEND_ZC`, `URING_CMD`, `FUTEX_WAIT`) and niche IPC edge cases |
| VFS and filesystems | `ext2`/`ext3`/`ext4` (JBD2, dir rename, `S_IFSOCK`, `PUNCH_HOLE`, `SEEK_DATA`/`SEEK_HOLE`, `O_DIRECT`, `fsync`/`fdatasync`/`sync_file_range`), sparse `ramfs`/`tmpfs` (`O_TMPFILE`, `RENAME_EXCHANGE`, `RENAME_WHITEOUT`, `O_DIRECT`), `OverlayFS`, `SquashFS`, `ISO9660`, `FAT32`, `FUSE`, `VirtIO-FS`, `hugetlbfs`, `procfs`/`sysfs`/`devfs`/`devpts`/`cgroupfs`/`bpffs`/`tracefs`; `mount_setattr(MOUNT_ATTR_IDMAP)` idmapped mounts, `openat2` (`RESOLVE_BENEATH`/`IN_ROOT`/`NO_SYMLINKS`/`CACHED`), `inotify`/`fanotify`, xattrs, POSIX ACLs, full PTY/TTY job control (`SIGTTIN`/`SIGTTOU`/`TOSTOP`, `tcdrain`, `TIOCOUTQ`) | Btrfs/XFS/NFS/SMB, power-loss bare-metal filesystem crash certification |
| Storage and devices | Owned BIO/completion, `mq-deadline`, **NVMe**, **AHCI/SATA**, **VirtIO-blk**, **USB xHCI Mass Storage (BOT)**, loop devices, device-mapper (`dm`), GPT/MBR partition parsing; VirtIO-GPU & DRM/KMS (atomic flip events), UEFI framebuffer, USB xHCI HID & PS/2 `evdev`, audio | Broad bare-metal vendor GPU/Wi-Fi/NVMe-multipath/ACPI S3 suspend drivers |
| Networking | `virtio-net` & `e1000`, Ethernet/ARP/IPv4/IPv6/ICMP/UDP/TCP, `AF_UNIX` (`SCM_RIGHTS`/`SCM_CREDENTIALS`), `AF_NETLINK` (`ROUTE`/`AUDIT`/`KOBJECT_UEVENT`), `AF_PACKET`, `AF_VSOCK`, `sendmsg`/`recvmsg` cmsgs & `SO_TIMESTAMP*`, conntrack + default-DROP firewall, per-netns routing/veth/loopback & `sys_move_net_device` | Full `nftables`/Netfilter table parity, hardware NIC offloads, wireless stack |

### Isolation, security and observability

| Component | What works | Still missing / not qualified |
| --- | --- | --- |
| Namespaces and cgroups | `PID`/`mount`/`UTS`/`IPC`/`net`/`user` (multi-extent `uid_map`/`gid_map` up to 340 extents, unmapped child `/proc/self/*`, parent-ns `CAP_SETUID`/`CAP_SETGID` mapping, CVE-2014-8989 `setgroups=deny`, and `mount_setattr(MOUNT_ATTR_IDMAP)` idmapped mounts)/`cgroup`/`time` namespaces; **cgroup v2** hierarchy, delegation, CPU/memory/PIDs/I/O/files/ports controllers, `rmdir` charge reparenting; BusyBox OCI container gate | Broader rootless OCI runtime integration edge cases (e.g., nested overlay-on-idmap) |
| Capabilities, LSM, seccomp and eBPF | Generation-checked capabilities, LSM hooks, **Landlock**, **IMA**, **seccomp-BPF** (`SECCOMP_FILTER_FLAG_TSYNC`) & `pledge`, **eBPF** (`BPF_PROG_LOAD`, BTF load, maps, trampolines) | Full upstream eBPF verifier/JIT helper breadth |
| Memory hardening and VT-d | **KPTI dual-root user/kernel CR3 isolation** (verified by the QEMU `mitigation` gate), **compiler Retpoline** (`-Z retpoline` + final-ELF indirect-branch coverage oracle enforcing zero unexpected unmitigated indirect branches outside the audited assembly allowlist), NX/W^X/guard pages/SMEP/SMAP/UMIP, KASLR, RNG/CSPRNG/kptr, exact usercopy exception-table recovery; Intel VT-d DMAR boot wiring + Q35/EDU translated DMA/MSI/invalidation/quarantine/reuse tested under QEMU | Physical bare-metal VT-d ([#261](https://github.com/Zero-kernel/Nilix/issues/261)), MSI-X / multi-unit RMRR, and bare-metal CPU microarchitectural mitigation qualification |
| Livepatch and observability | Hash/HMAC audit, `tracefs` kprobes/function_graph, profiler/watchdog/serial kdump; livepatch experimental parser/signature/lifecycle code retained with fail-closed `ENOSYS` | Production livepatch hooks/keys/SMP rollback; durable remote audit backend |

### Userspace and tooling

| Component | What works | Still missing / not qualified |
| --- | --- | --- |
| Userspace and distribution | Static musl & dynamic **GNU/glibc 2.41** (Debian 13 Trixie `amd64`), Wayland desktops (**GNOME Shell 48**, **KDE Plasma 6**, **Weston 14**), Firefox ESR, BusyBox OCI containers, Node.js, Rust, declarative `nilixctl` & rolling `nkpkg` packages, 4-ISO official release lineup with built-in rescue disk | Broader desktop/server application matrix, bare-metal installer hardware coverage, deprivileged userspace personality |
| Tests and fuzzing | dynamically enumerated hosted unit tests (debug + release), 85 `RuntimeTest`s, 7-dimension KVM Megatest, QEMU boot/SMP/32-vCPU/musl/mitigation/IOMMU/KCOV gates, 11 libFuzzer campaigns, Retpoline ELF oracle, ABI layout oracle, VFS fallibility lint | Bare-metal hardware lab CI, 7-profile full stress-v2 acceptance, continuous thermal/performance baselines |

The [full roadmap](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap.md#4-kernel-composition) covers all **25 kernel library
crates**, threat boundaries, and design documentation. The [VT-d matrix](https://github.com/Zero-kernel/Nilix-docs/blob/main/vtd-support-matrix.md) and
[livepatch status](https://github.com/Zero-kernel/Nilix-docs/blob/main/livepatch-support.md) define their support limits.

## Architecture

Ring 3 → architecture entry/usercopy → policy gates → `kernel_core` → kernel services →
hardware. The 25-crate Cargo split enforces clear module boundaries; most services still
run in Ring 0 today.

<p align="center">
  <img src="assets/architecture-at-a-glance.svg" alt="Nilix kernel component and execution map" width="960">
</p>

| Path | Source entrypoints | Responsibility |
| --- | --- | --- |
| Boot | [UEFI loader](bootloader/src/main.rs), [kernel `_start`](kernel/src/main.rs) | Load/relocate ELF, publish BootInfo, detect installed disks, initialize services |
| Syscall | [SYSCALL entry](kernel/arch/syscall.rs), [dispatcher](kernel/kernel_core/syscall/mod.rs) | Register frame/usercopy, policy gates, 280+ Linux x86_64 syscalls |
| Process / MM | [fork/COW](kernel/kernel_core/fork.rs), [process/teardown](kernel/kernel_core/process.rs), [paging](kernel/mm/page_table.rs) | Process/thread groups, `ptrace`, address spaces, page cache, reclaim, hugepages |
| Scheduling | [EEVDF scheduler](kernel/sched/enhanced_scheduler.rs), [context switch](kernel/arch/context_switch.rs) | Per-CPU EEVDF runqueues, affinity/cpusets, TLS/FPU/entry-state handoff |
| Storage / VFS | [VFS manager](kernel/vfs/manager.rs), [Ext2/3/4](kernel/vfs/ext2.rs), [block](kernel/block/src/lib.rs) | Path resolution/authorization, filesystem transactions, NVMe/AHCI/VirtIO/USB I/O |
| Network | [stack](kernel/net/src/stack.rs), [socket](kernel/net/src/socket.rs) | IPv4/IPv6/TCP/UDP/Unix/Netlink/Vsock, conntrack, firewall, per-netns queues |
| Security / devices | [security](kernel/security/lib.rs), [LSM](kernel/lsm/lib.rs), [VT-d](kernel/iommu/lib.rs) | Capabilities, LSM/Landlock/IMA/seccomp/eBPF, memory hardening, IOMMU |

See [architecture.md](https://github.com/Zero-kernel/Nilix-docs/blob/main/architecture.md) for layering and boot flow.

## Quick Start

### Boot a released Nilix OS ISO or flash to USB

Prebuilt UEFI x86_64 ISOs (`all-in-one`, `workstation-gnome`, `kde-plasma`, `server-cli`)
and checksums are published on [GitHub Releases](https://github.com/Zero-kernel/Nilix/releases).

```sh
# 1. Verify downloaded artifacts
sha256sum --ignore-missing -c SHA256SUMS.txt

# 2. Boot a Live ISO in QEMU/KVM (with an 8 GiB target disk for offline install)
OVMF=$(ls /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/edk2/ovmf/OVMF_CODE.fd 2>/dev/null | head -n1)
qemu-img create -f qcow2 nilix-disk.qcow2 8G
qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp 4 -m 4G \
  -drive if=pflash,format=raw,readonly=on,file="$OVMF" \
  -device ich9-ahci,id=ahci \
  -drive id=cd0,file=nilix-1.6.0-all-in-one-x86_64.iso,format=raw,if=none,readonly=on \
  -device ide-cd,drive=cd0,bus=ahci.0 \
  -drive file=nilix-disk.qcow2,format=qcow2,if=virtio \
  -boot order=cd,menu=on \
  -device qemu-xhci -device usb-tablet -vga std \
  -netdev user,id=net0 -device e1000,netdev=net0 \
  -display gtk,gl=off -serial stdio
```

#### Flashing a Live ISO or raw GPT Live image to a USB drive

> [!CAUTION]
> Always identify and double-check the exact removable target block device with `lsblk`
> before running `dd` or `sgdisk`. Writing to the wrong device will destroy its data.

```sh
# Verify the removable USB block device (replace /dev/sdX with your actual USB drive)
lsblk -d -o NAME,SIZE,MODEL,TRAN,RM

# Option A: Flash a Hybrid UEFI ISO
sudo dd if=nilix-1.6.0-all-in-one-x86_64.iso of=/dev/sdX bs=4M status=progress conv=fsync

# Option B: Flash a compressed raw GPT Live image (e.g. nilix-*-x86_64-live.img.xz)
xzcat nilix-1.0.1-x86_64-live.img.xz | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
```

> [!IMPORTANT]
> **Relocate the backup GPT header when flashing to a larger USB drive.**
> When a raw GPT Live image (or hybrid GPT ISO) is written to a larger destination with
> 512-byte logical sectors, the write leaves the secondary (backup) GPT header at the end
> of the image instead of the device's last LBA. Per the UEFI GPT specification, firmware
> recovery expects the backup header at the last LBA if the primary GPT is corrupted.
> After the write succeeds, relocate the backup GPT header on the **same verified removable
> device** and verify the GPT header and partition-table CRCs:
>
> ```sh
> sudo sgdisk -e /dev/sdX
> sudo sgdisk -v /dev/sdX
> ```
>
> This only relocates the backup GPT header to the end of the disk; it leaves all partition
> entries unchanged and does **not** grow or resize any partition or filesystem.

### Build and run from source

The complete build and QEMU toolchain runs on Linux.

| Requirement | Notes |
| --- | --- |
| Rust **nightly-2025-12-08** | With `rust-src` and `llvm-tools-preview`, pinned in [rust-toolchain.toml](rust-toolchain.toml) |
| Targets | `x86_64-unknown-none` and `x86_64-unknown-uefi` |
| Build and emulation | GNU Make, QEMU (`qemu-system-x86_64`), OVMF, a C compiler, `e2fsprogs` |
| musl | `musl-tools` / `musl-gcc` for the musl and guest-workload images |
| Python | Test dependencies from [requirements-ci.txt](requirements-ci.txt) |

```sh
make build                  # UEFI bootloader and kernel image in esp/
make run-serial             # boot in QEMU with a serial console
make run-shell              # development shell
make run-blk                # disposable ESP plus the configured virtio disk
make run-smp SMP_CPUS=4     # four logical CPUs
make boot-check             # local QEMU runtime self-test gate
make test-strict            # single-CPU strict gate on x86-64-v3
make test-strict-smp4 QEMU_CPU_PROFILE=baseline  # four CPUs on the original model
make lint                   # source lints, VFS fallibility check, Linux ABI layout oracle
make test-hosted-subcrates  # all hosted-safe kernel sub-crate unit tests
make build-musl-test        # dedicated musl image
make musl-check             # x86-64-v3 and an AVX2 register check across a syscall
make musl-check QEMU_CPU_PROFILE=baseline  # requires baseline-built musl
```

`make run`, `make test`, the strict tests above and `make musl-check` default to `x86-64-v3`.
Use `QEMU_CPU_PROFILE=baseline` to boot the original non-AVX model. The v3
profile requires an emulator that provides every requested feature. Both
profiles can run the same baseline-built musl image. A static library built
for `amd64v3` can use instructions such as BMI1's `ANDN` before `main` and needs the v3 profile.

### Run the CI groups locally

```sh
bash scripts/ci/entrypoint.sh quality     # lint, ABI layout oracle, Python harness tests, Ext3 fixture
bash scripts/ci/entrypoint.sh hosted      # hosted kernel sub-crate test inventory
bash scripts/ci/entrypoint.sh build       # kernel image, Retpoline ELF oracle, and usercopy exception-table check
bash scripts/ci/entrypoint.sh runtime     # boot, runtime and 4-CPU SMP guests
bash scripts/ci/entrypoint.sh smp-32      # 32-vCPU SMP guest gate
bash scripts/ci/entrypoint.sh musl        # baseline on 1 and 4 CPUs, v3 on 4 CPUs
bash scripts/ci/entrypoint.sh mitigation  # KPTI/Retpoline/W^X mitigation probe gate
bash scripts/ci/entrypoint.sh iommu       # QEMU Q35 VT-d + EDU DMA/MSI gate
```

> [!NOTE]
> Guest gates observe each QEMU run for up to **900 seconds** by default (**3600 seconds**
> for `smp-32`; the `runtime` group runs multiple windows in sequence). A nonzero `make`
> exit can mean a *qualified* guest result (zero failures with remaining warnings/deferred
> checks): inspect the group report and original gate status.

## Tests and CI

| Measure | Count |
| --- | --- |
| Kernel library crates | **25** (`kernel/*/Cargo.toml`) plus UEFI `bootloader` and `kernel` binary |
| Hosted unit tests | exact-identity-checked tests per debug/release profile, plus `CpuLocal` doctests and 3 test-code compile checks |
| Runtime tests discovered | **85** `RuntimeTest` implementations (`NILIX_TEST_TOTAL=85`) |
| KVM Megatest | **7** dimensions on Debian 13 (glibc 2.41) userspace |
| Stress-v2 profiles | **7**, 900 seconds each |
| Fuzz campaigns | **11** scheduled libFuzzer targets, plus deterministic QEMU KCOV smoke |

| Workflow | When | Coverage |
| --- | --- | --- |
| `CI` | Push/PR to `main`; manual | REUSE license, quality (lint, VFS fallibility, ABI layout oracle, harness tests), rustfmt/clippy, hosted debug/release (dynamic test inventory), fuzz tools, kernel build (with Retpoline ELF oracle) & usercopy, QEMU boot/SMP, 32-vCPU SMP, musl, mitigation, IOMMU, KCOV fuzz smoke; change-based job selection with unified `CI result` |
| `Megatest & Regression Gate` | Push/PR to `main`; Sunday 05:00 UTC; manual | 7-dimension KVM Megatest (Dims 1–7) exercising real Debian 13 glibc 2.41 userspace, filesystems, networking, containers, and regressions |
| `Performance measurements` | PR (path-filtered); manual | Kernel microbenchmark tracking |
| `Extended tests` | Sunday 03:00 UTC; manual | Ubuntu 22.04/24.04, extended SMP, Ext3/JBD2, seven 900-second stress profiles, IOMMU compatibility |
| `Fuzzing` | Daily 02:00 UTC; manual | 11 private libFuzzer campaigns (`fuzz_syscall`, `fuzz_vfs_path`, `fuzz_signal_delivery`, `fuzz_memory_ops`, `fuzz_ipc_message`, `fuzz_scheduler`, `fuzz_network_packet`, `fuzz_cgroup_ops`, `fuzz_elf_loader`, `fuzz_futex_ops`, `fuzz_syscall_qemu`) |
| `Release ISO` | Tag / manual | Reproducible 4-ISO UEFI release lineup (`all-in-one`, `workstation-gnome`, `kde-plasma`, `server-cli`) and rolling `nkpkg.tar.zst` packages |

[CI guide](https://github.com/Zero-kernel/Nilix-docs/blob/main/ci-testing.md) · [Quality gates](https://github.com/Zero-kernel/Nilix-docs/blob/main/quality-gates.md) ·
[Script categories](scripts/README.md)

## Roadmap

1. **Nilix OS 1.6.x rolling updates & Linux ABI closure**: continue shipping signed rolling
   `nkpkg` kernel updates atop 1.6.0, close remaining glibc/desktop/developer workload edge
   cases, and expand `io_uring`/eBPF/container coverage.
2. **Physical bare-metal & VT-d qualification**: validate real x86_64 hardware boot, physical
   Intel VT-d ([#261](https://github.com/Zero-kernel/Nilix/issues/261)), NVMe/AHCI/USB storage,
   and bare-metal graphics/networking.
3. **Security hardening closure**: bare-metal KPTI/mitigation hardware qualification,
   production livepatch hooks/keys/SMP rollback, and fresh full-audit streaks.
4. **Long-term architecture**: broader driver ecosystem, full 7-profile stress-v2 acceptance,
   and deprivileged userspace service isolation.

Dependencies and acceptance: [roadmap](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap.md#10-forward-roadmap) ·
[next-phase plan](https://github.com/Zero-kernel/Nilix-docs/blob/main/next-phase-plan.md).

## FAQ

<details>
<summary><strong>Is Nilix a Linux fork?</strong></summary>

No. Nilix is written from scratch in Rust; no part of it is derived from Linux. It
implements a Linux-compatible x86_64 syscall ABI so Linux binaries run where contracts are
verified.

</details>

<details>
<summary><strong>What Linux applications can run on Nilix today?</strong></summary>

Both static musl binaries and dynamic GNU/glibc 2.41 (`ET_DYN` + vDSO) binaries run across
the verified syscall subset, including Wayland desktops (GNOME Shell 48, KDE Plasma 6,
Weston 14), Firefox ESR, BusyBox OCI containers, Node.js, Rust, and standard CLI tools in
QEMU/KVM. Arbitrary Linux applications that rely on unimplemented syscalls/ioctls or
bare-metal vendor drivers may still fail closed. See [Capabilities](#capabilities).

</details>

<details>
<summary><strong>Why do I need <code>sgdisk -e</code> after flashing a Live image to a larger USB drive?</strong></summary>

A raw GPT Live image (or hybrid GPT ISO) places its secondary (backup) GPT header at the
end of the image. When written directly to a larger USB stick, that backup header sits in
the middle of the disk instead of the last LBA required by UEFI GPT recovery. Running
<code>sudo sgdisk -e /dev/sdX</code> moves the backup header to the end of the device
without changing any partition sizes, and <code>sudo sgdisk -v /dev/sdX</code> verifies
the GPT CRCs.

</details>

<details>
<summary><strong>What does a "qualified" gate result mean?</strong></summary>

The guest ran to completion with zero failures, but some checks were deferred, skipped, or
emitted warnings. Qualified results are recorded separately from strict passes, and `make`
exits nonzero for them, so inspect the gate report rather than the exit code alone.

</details>

<details>
<summary><strong>How do I report a security issue?</strong></summary>

Privately, as described in [SECURITY](SECURITY.md). Please do not open a public issue.

</details>

## Documentation

| Goal | Reference |
| --- | --- |
| Capabilities, gaps and release conditions | [Roadmap](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap.md) |
| Prioritized work and plan | [Next-phase plan](https://github.com/Zero-kernel/Nilix-docs/blob/main/next-phase-plan.md) |
| Architecture and documentation index | [Architecture](https://github.com/Zero-kernel/Nilix-docs/blob/main/architecture.md) · [Docs](https://github.com/Zero-kernel/Nilix-docs/blob/main/README.md) |
| CI, tests and fuzzing | [CI](https://github.com/Zero-kernel/Nilix-docs/blob/main/ci-testing.md) · [Quality gates](https://github.com/Zero-kernel/Nilix-docs/blob/main/quality-gates.md) |
| Audit evidence and recent changes | [Security status](https://github.com/Zero-kernel/Nilix-docs/blob/main/security-audit-status.md) · [Commit history](https://github.com/Zero-kernel/Nilix/commits/main/) |

## Contributing

Read [CONTRIBUTING](CONTRIBUTING.md), [GOVERNANCE](GOVERNANCE.md) and the
[CODE_OF_CONDUCT](CODE_OF_CONDUCT.md) first. Changes should include meaningful
regressions and evidence that matches their risk. Report vulnerabilities privately through
[SECURITY](SECURITY.md), and use [SUPPORT](SUPPORT.md) for other questions.

## Commit History

[![GitStock chart for Zero-kernel/Nilix](https://gitstock.org/Zero-kernel/Nilix/stock.svg)](https://gitstock.org/Zero-kernel/Nilix)

## License

Nilix is licensed per component, in the style of the Rust project.
[COPYRIGHT](COPYRIGHT) explains which license covers which files, and
[REUSE.toml](REUSE.toml) is the machine-readable map that
[`reuse lint`](https://reuse.software) checks. The license texts are in
[LICENSES/](LICENSES), named by SPDX identifier.

| Component | License |
| --- | --- |
| Kernel, bootloader and the rest of the Rust code | [Apache-2.0](LICENSE-APACHE) |
| GNU-related code: C programs built with GCC/musl-gcc, and the Makefile | [GPL-3.0-or-later](LICENSE-GPL) |
| Test, stress, fuzz and CI scaffolding | [AGPL-3.0-or-later](LICENSE-AGPL) |
| Documentation and images | [CC-BY-4.0](LICENSE-CC-BY) |

A contribution is licensed under the license of the files it changes; see
[CONTRIBUTING](CONTRIBUTING.md#8-licensing).

## References

[OSDev](https://wiki.osdev.org) · [Writing an OS in Rust](https://os.phil-opp.com) ·
[Linux](https://kernel.org) · [seL4](https://sel4.systems)
