<div align="center">

<img src="assets/nilix.png" alt="Nilix" width="420">

# Nilix

### 以 Rust 从零编写的实验性 x86_64 内核与操作系统

**N**ilix **I**s **L**inux **I**ndependent e**X**istence：从零实现的 Rust x86_64 内核，
提供广泛的 Linux 兼容系统调用 ABI、capability/LSM/Landlock/seccomp/eBPF 安全架构与
EEVDF SMP 调度器。通过 UEFI 启动，可运行静态 musl 程序以及动态 **GNU/glibc 2.41**
（`ET_DYN` + vDSO）工作负载——包括 Wayland 桌面（**GNOME Shell 48**、**KDE Plasma 6**、
**Weston 14**）、Firefox ESR、BusyBox OCI 容器、Node.js 与 Rust 工具链。

[![CI](https://img.shields.io/github/actions/workflow/status/Zero-kernel/Nilix/ci.yml?branch=main&style=flat&logo=githubactions&logoColor=white&label=CI)](https://github.com/Zero-kernel/Nilix/actions/workflows/ci.yml)
[![Megatest](https://img.shields.io/github/actions/workflow/status/Zero-kernel/Nilix/megatest.yml?branch=main&style=flat&logo=githubactions&logoColor=white&label=megatest)](https://github.com/Zero-kernel/Nilix/actions/workflows/megatest.yml)
[![Fuzzing](https://img.shields.io/github/actions/workflow/status/Zero-kernel/Nilix/fuzz.yml?branch=main&style=flat&logo=githubactions&logoColor=white&label=fuzzing)](https://github.com/Zero-kernel/Nilix/actions/workflows/fuzz.yml)
[![Rust](https://img.shields.io/badge/rust-nightly--2025--12--08-orange?style=flat&logo=rust)](rust-toolchain.toml)
[![Platform](https://img.shields.io/badge/platform-x86__64%20%7C%20UEFI-blue?style=flat)](#快速开始)
[![Release](https://img.shields.io/github/v/release/Zero-kernel/Nilix?include_prereleases&style=flat&label=release)](https://github.com/Zero-kernel/Nilix/releases)
[![License](https://img.shields.io/badge/license-Apache%20%7C%20GPL%20%7C%20AGPL%20%7C%20CC%20BY-blue?style=flat)](#许可证)
[![Stars](https://img.shields.io/github/stars/Zero-kernel/Nilix?style=flat&logo=github)](https://github.com/Zero-kernel/Nilix/stargazers)

[English](README.md) · **中文**

**[为什么是 Nilix](#为什么是-nilix) · [当前状态](#当前状态) · [能力一览](#能力一览) · [架构](#架构) · [快速开始](#快速开始) · [测试与 CI](#测试与-ci) · [路线图](#路线图) · [常见问题](#常见问题)**

</div>

---

## 为什么是 Nilix？

Nilix 以“一次验证一个契约”的方式逐步推进 Linux 兼容，始终遵循同一原则：
**Safety > Correctness > Efficiency > Performance（安全 > 正确性 > 效率 > 性能）**。
它不是 Linux 的派生版本；所有子系统均以 Rust 从零实现，兼容能力以 hosted 单元测试、
QEMU/KVM 门禁和安全审计作为证据，而非口头宣称。

- **用 Rust 从零实现**：共 **25 个内核库 crate**，覆盖 UEFI 引导加载器、页表、VFS、
  块设备、网络栈、eBPF、`io_uring` 与 DRM/KMS，均非派生自 Linux。
- **广泛的已验证 Linux x86_64 ABI**：280+ 个已分发 Linux 系统调用，同时支持静态
  ELF/musl 与动态 `ET_DYN`/`PT_INTERP`/vDSO **glibc 2.41** 程序，涵盖线程组、
  嵌套信号投递、完整 PTY/TTY 作业控制、`ptrace` fork/vfork/clone/exit 追踪、
  `futex`/`futex_waitv`/PI-futex、`epoll`/`poll`/`select` 与 `io_uring`。
- **SMP EEVDF 调度**：每 CPU EEVDF 调度器，支持唤醒抢占、`WF_SYNC` IPC 亲和、
  工作窃取、亲和性与 cpuset、APIC/IPI/TLB 击落、RCU 以及 32 vCPU SMP CI 门禁。
- **丰富的存储、文件系统与网络栈**：`ext2`/`ext3`/`ext4`（含 JBD2、`PUNCH_HOLE`、
  `SEEK_DATA`/`SEEK_HOLE`、`O_DIRECT` 与持久化屏障）、稀疏 `ramfs`/`tmpfs`（`O_TMPFILE`、
  `RENAME_EXCHANGE`、`RENAME_WHITEOUT`）、`OverlayFS`、`SquashFS`、`ISO9660`、`FAT32`、`FUSE`、`VirtIO-FS`、
  `hugetlbfs`、`procfs`/`sysfs`/`devfs`/`cgroupfs`/`bpffs`/`tracefs`；支持 NVMe、
  AHCI/SATA、VirtIO-blk、USB xHCI 大容量存储、loop 与 device-mapper；支持 VirtIO-net 与
  e1000，内置 IPv4/IPv6/TCP/UDP、`AF_UNIX`、`AF_NETLINK`、`AF_PACKET`、`AF_VSOCK`、
  连接跟踪/默认 DROP 防火墙及每 netns 路由。
- **纵深安全架构**：带 generation 校验的 capability、LSM 钩子、Landlock、IMA、
  seccomp-BPF（含 `TSYNC`）与 pledge、eBPF（`BPF_PROG_LOAD`/BTF/trampoline）、
  主流 Linux namespace（含多段 `user_ns` 与 idmapped 挂载）与 cgroup v2、KPTI 双根 CR3 隔离、
  编译器 Retpoline（`-Z retpoline` 与最终 ELF 覆盖率门禁）、NX/W^X、SMEP/SMAP/UMIP、KASLR、
  hash/HMAC 审计，以及在 QEMU Q35 + EDU 上验证过的 Intel VT-d 路径。
- **以证据代替宣称**：每个 profile **1,653** 个计数锁定的 hosted 单元测试、85 个已发现
  `RuntimeTest`、基于 Debian 13 用户态的 7 维度 KVM Megatest、QEMU boot/SMP/32-vCPU/musl/mitigation/IOMMU/KCOV
  门禁、11 个 libFuzzer 目标以及持续进行的对抗性 P0/P1/P2 内核审计。

## 当前状态

> [!NOTE]
> Nilix OS 正处于活跃开发阶段（最新稳定版 **v1.4.0** / 最新预发布版 **v1.6.0-rc3+**，
> 提供官方 4-ISO UEFI 发行矩阵）。在 QEMU/KVM 下已可运行完整的 Debian 13（glibc 2.41）
> Wayland 桌面、OCI 容器及开发工具链；物理裸机硬件验收与生产级 livepatch 仍属后续工作。

| 方面 | 现状（2026-12） |
| --- | --- |
| **最新版本** | **Nilix OS 1.4.0**（Latest）与 **1.6.0-rc3**（Pre-release）：Fedora 风格 4-ISO UEFI 官方矩阵（`all-in-one`、`workstation-gnome`、`kde-plasma`、`server-cli`）与滚动 `nkpkg.tar.zst` 内核包 |
| **近期内核进展** | `mremap(MREMAP_FIXED\|MREMAP_DONTUNMAP)`（#413）；`RENAME_WHITEOUT`（#415）；编译器 Retpoline（`-Z retpoline`）与最终 ELF 间接分支覆盖率门禁（#416）；`ptrace` 硬件调试寄存器断点与观察点（`DR0`–`DR3`/`DR6`/`DR7`）（#418）；多段 `uid_map`/`gid_map` 与 `mount_setattr(MOUNT_ATTR_IDMAP)` idmapped 挂载（#419）；POSIX 实时队列信号与按 UID `RLIMIT_SIGPENDING` 记账（#420）；Linux 7.x 默认值与上限对齐（#370–#373）；>256 MiB 按需分页 ELF exec 与分块页缓存 LRU（#374、#376）；嵌套信号投递、PTY/TTY 作业控制与 CPU itimer（#375、#377）；`io_uring` `EPOLL_CTL`/`MSG_RING`/xattr/`FTRUNCATE`/`BIND`/`LISTEN`（#402）；`ptrace` `TRACEFORK`/`VFORK`/`CLONE`/`VFORKDONE`/`EXIT`（#404）；`O_DIRECT`、`MAP_HUGETLB` 零池 `ENOMEM`、`RENAME_EXCHANGE`、`CLOCK_TAI`（#407）；稀疏 `tmpfs` 与 ext2/ext4 `PUNCH_HOLE`/`SEEK_DATA`/`SEEK_HOLE`（#401）；`O_TMPFILE`（#399）；`openat2` 与 `CLOCK_REALTIME` VFS 时间戳（#397–#398）；cgroup `rmdir` 记账迁移（#400） |
| **验证矩阵** | debug/release 各 **1,653** 个计数锁定 hosted 单元测试；**85** 个 `RuntimeTest`；15 项 CI 工作流（含 32 vCPU SMP、musl、mitigation、IOMMU、KCOV fuzz、Retpoline ELF 覆盖率门禁、Linux ABI 布局 oracle 与 VFS 可失败分配静态检查）及独立的 7 维度 KVM Megatest 工作流 |
| **尚未验收** | 物理裸机与物理 VT-d 硬件验收（[#261](https://github.com/Zero-kernel/Nilix/issues/261)）、更广泛的裸机 Wi-Fi/独显/ACPI 电源管理驱动、生产级 livepatch，以及 Ring 0 服务去特权化 |

详情：[安全状态](https://github.com/Zero-kernel/Nilix-docs/blob/main/security-audit-status.md) ·
[发行版本](https://github.com/Zero-kernel/Nilix/releases) ·
[提交历史](https://github.com/Zero-kernel/Nilix/commits/main/)。

## 能力一览

下面区分当前已验证可用的能力与尚未完成/未验收的部分。源码存在不等于子系统已完成验收。

### 内核核心

| 组件 | 已可用 | 仍缺失 / 尚未验收 |
| --- | --- | --- |
| UEFI 与启动 | PIE 内核加载/重定位、内存图交接、KASLR 放置、>1 GiB ACPI 表、framebuffer/串口控制台、Live ISO/USB 重启自动探测并引导已安装本地磁盘 | 仅限 x86_64；更广泛的裸机 UEFI 固件与早期 W+X 转换验收 |
| 内存管理 | buddy + slab + NUMA + 准入计费容器、分块页缓存 LRU、`kswapd0` 回收 / `kcompactd0` 整理 / `bdi-flush` 脏页回写、匿名与 `MAP_SHARED` 文件映射（含 detached 一致性）、`MAP_FIXED`/`MAP_FIXED_NOREPLACE`、`mremap`（`MREMAP_MAYMOVE`、`MREMAP_FIXED`、`MREMAP_DONTUNMAP`）、`userfaultfd`、`memfd_create` 与 seals、`MAP_HUGETLB`（2 MiB 静态池零页 fail-closed 返回 `ENOMEM`）+ `hugetlbfs` + THP（`khugepaged`）、swap 与 OOM killer | 1 GiB 物理大页后端、物理 NUMA 拓扑实测 |
| 进程生命周期 | 静态与动态（`ET_DYN`/`PT_INTERP`/vDSO）ELF、>256 MiB 按需分页 exec、`fork`/`vfork`/`clone`/`clone3`、`execve`/`execveat`、`wait4`/`waitid`（`P_ALL`/`P_PID`/`P_PGID`/`P_PIDFD`、`WNOHANG`/`WNOWAIT`/`WUNTRACED`/`WCONTINUED`、`rusage`）、`SA_NOCLDWAIT`/`SIGCHLD` `siginfo_t`、`ptrace`（`TRACEME`/`ATTACH`/`SEIZE`、`O_TRACEFORK`/`VFORK`/`CLONE`/`VFORKDONE`/`EXIT` 与子进程自动挂载首停、x86_64 硬件调试寄存器断点与观察点 `DR0`–`DR3`/`DR6`/`DR7`） | 少量生僻 `clone3`/`ptrace`/`rusage` 边角语义 |
| 线程、信号与定时器 | 完整线程组（`CLONE_VM`/`SIGHAND`/`THREAD`/`FILES`/`FS`/`PARENT`）、`tkill`/`tgkill`/`rt_sigqueueinfo`/`rt_tgsigqueueinfo`、POSIX 实时队列信号（`SIGRTMIN..SIGRTMAX` FIFO 与 `siginfo_t` 载荷保留、`SI_MESGQ`、`signalfd` `SI_TIMER`/FIFO 回滚）与按 UID `RLIMIT_SIGPENDING` 限额记账、嵌套信号投递、`sigaltstack`、`rt_sigsuspend`/`sigwait`/`rt_sigtimedwait`、SMP 迁移 FS/GS TLS 恢复、`ITIMER_REAL`/`VIRTUAL`/`PROF`、POSIX 定时器与 `clock_*`（`REALTIME`、`MONOTONIC`、`BOOTTIME`、`TAI`、`PROCESS`/`THREAD_CPUTIME_ID`） | 少量生僻定时器通知边角语义（如 `SIGEV_THREAD` 用户态定时器线程） |
| 调度与 SMP | 每 CPU EEVDF 调度器、唤醒抢占、`WF_SYNC` IPC 亲和、工作窃取、亲和性/cpuset、APIC/IPI/TLB 击落、RCU、多核 `/proc/stat`（`USER_HZ=100`）与 `/proc/schedstat`、4 vCPU 与 32 vCPU SMP CI 门禁 | 物理高核数长时热稳定/扩展性实测；64 核启动仍为上限边界 |

### IPC、文件、存储与网络

| 组件 | 已可用 | 仍缺失 / 尚未验收 |
| --- | --- | --- |
| IPC 与异步 I/O | capability 管道、`epoll`/`poll`/`ppoll`/`select`/`pselect6`、`eventfd`/`timerfd`/`signalfd`/`pidfd`、SysV IPC（`shm`/`sem`/`msg`）、POSIX 消息队列（`mq_open`/`mq_unlink`/`mq_timedsend`/`mq_timedreceive`/`mq_notify` 含 `SI_MESGQ`/`mq_getsetattr`）、`flock`/`fcntl` 锁与 lease、`futex`（`WAIT`/`WAKE`/`REQUEUE`/`CMP_REQUEUE`/`WAKE_OP`/位掩码/PI-futex/`futex_waitv` 与 robust list）、`io_uring`（`SQPOLL`、`REGISTER_BUFFERS`/`READ_FIXED`/`WRITE_FIXED`、`REGISTER_FILES`/`IOSQE_FIXED_FILE`、multishot `ACCEPT`/`RECV` 与 provided buffer ring、`READ`/`WRITE`/`POLL`/`OPENAT`/`STATX`/`FSYNC`/`SOCKET`/`CONNECT`/`ACCEPT`/`SEND`/`RECV`/`EPOLL_CTL`/`MSG_RING`/xattr/`FTRUNCATE`/`BIND`/`LISTEN`） | 其余生僻 `io_uring` 操作码（如 `SEND_ZC`、`URING_CMD`、`FUTEX_WAIT`）及少量 IPC 边角语义 |
| VFS 与文件系统 | `ext2`/`ext3`/`ext4`（JBD2、目录重命名、`S_IFSOCK`、`PUNCH_HOLE`、`SEEK_DATA`/`SEEK_HOLE`、`O_DIRECT`、`fsync`/`fdatasync`/`sync_file_range`）、稀疏 `ramfs`/`tmpfs`（`O_TMPFILE`、`RENAME_EXCHANGE`、`RENAME_WHITEOUT`、`O_DIRECT`）、`OverlayFS`、`SquashFS`、`ISO9660`、`FAT32`、`FUSE`、`VirtIO-FS`、`hugetlbfs`、`procfs`/`sysfs`/`devfs`/`devpts`/`cgroupfs`/`bpffs`/`tracefs`；`mount_setattr(MOUNT_ATTR_IDMAP)` idmapped 挂载、`openat2`（`RESOLVE_BENEATH`/`IN_ROOT`/`NO_SYMLINKS`/`CACHED`）、`inotify`/`fanotify`、xattr、POSIX ACL、完整 PTY/TTY 作业控制（`SIGTTIN`/`SIGTTOU`/`TOSTOP`、`tcdrain`、`TIOCOUTQ`） | Btrfs/XFS/NFS/SMB、裸机真实掉电一致性认证 |
| 存储与设备 | 所有权化 BIO/完成队列、`mq-deadline`、**NVMe**、**AHCI/SATA**、**VirtIO-blk**、**USB xHCI 大容量存储（BOT）**、loop 设备、device-mapper（`dm`）、GPT/MBR 分区解析；VirtIO-GPU 与 DRM/KMS（原子 flip 事件）、UEFI framebuffer、USB xHCI HID 与 PS/2 `evdev`、音频子系统 | 广泛的裸机厂商独显/Wi-Fi/NVMe 多路径/ACPI S3 休眠驱动 |
| 网络 | `virtio-net` 与 `e1000`、Ethernet/ARP/IPv4/IPv6/ICMP/UDP/TCP、`AF_UNIX`（`SCM_RIGHTS`/`SCM_CREDENTIALS`）、`AF_NETLINK`（`ROUTE`/`AUDIT`/`KOBJECT_UEVENT`）、`AF_PACKET`、`AF_VSOCK`、`sendmsg`/`recvmsg` 控制消息与 `SO_TIMESTAMP*`、conntrack + 默认 DROP 防火墙、每 netns 路由/veth/loopback 与 `sys_move_net_device` | 完整 `nftables`/Netfilter 表语义、物理网卡硬件卸载、无线协议栈 |

### 隔离、安全与可观测性

| 组件 | 已可用 | 仍缺失 / 尚未验收 |
| --- | --- | --- |
| namespace 与 cgroup | `PID`/`mount`/`UTS`/`IPC`/`net`/`user`（多段 `uid_map`/`gid_map` 最高 340 段、未映射子 `user_ns` 访问 `/proc/self/*`、父命名空间 `CAP_SETUID`/`CAP_SETGID` 映射、CVE-2014-8989 `setgroups=deny` 及 `mount_setattr(MOUNT_ATTR_IDMAP)` idmapped 挂载）/`cgroup`/`time` 命名空间；**cgroup v2** 层级、委派、CPU/内存/PID/I/O/FD/端口控制器与 `rmdir` 记账迁移；BusyBox OCI 容器门禁 | 更广泛的 rootless OCI 容器集成边角场景（如嵌套 overlay-on-idmap） |
| capability、LSM、seccomp 与 eBPF | 带 generation 校验的 capability、LSM 钩子、**Landlock**、**IMA**、**seccomp-BPF**（`SECCOMP_FILTER_FLAG_TSYNC`）与 `pledge`、**eBPF**（`BPF_PROG_LOAD`、BTF 加载、maps、trampoline） | 完整上游 eBPF verifier/JIT helper 覆盖广度 |
| 内存加固与 VT-d | **KPTI 双根用户/内核 CR3 隔离**（经 QEMU `mitigation` 门禁验证）、**编译器 Retpoline**（`-Z retpoline` 与最终 ELF 间接分支覆盖率门禁，除已审计汇编白名单外零未缓解间接分支）、NX/W^X/保护页/SMEP/SMAP/UMIP、KASLR、RNG/CSPRNG/kptr、精确 usercopy 异常表恢复；Intel VT-d DMAR 启动接入与 QEMU Q35/EDU translated DMA/MSI/失效/隔离/复用测试 | 物理裸机 VT-d（[#261](https://github.com/Zero-kernel/Nilix/issues/261)）、MSI-X 与多 unit RMRR、物理 CPU 微架构缓解实测 |
| Livepatch 与可观测性 | hash/HMAC 审计、`tracefs` kprobes/function_graph、profiler/watchdog/串口 kdump；保留 livepatch 实验性解析/签名/生命周期代码并按 `ENOSYS` 失败关闭 | 生产级 livepatch hooks/密钥/SMP 回滚；持久远程审计后端 |

### 用户态与工具链

| 组件 | 已可用 | 仍缺失 / 尚未验收 |
| --- | --- | --- |
| 用户态与发行版 | 静态 musl 与动态 **GNU/glibc 2.41**（Debian 13 Trixie `amd64`）、Wayland 桌面（**GNOME Shell 48**、**KDE Plasma 6**、**Weston 14**）、Firefox ESR、BusyBox OCI 容器、Node.js、Rust、声明式 `nilixctl` 与滚动 `nkpkg` 包、内置急救盘的官方 4-ISO 发行矩阵 | 更广泛的应用与服务器生态、裸机安装器硬件覆盖、去特权化用户态人格服务 |
| 测试与 fuzz | debug/release 各 1,653 个 hosted 单元测试、85 个 `RuntimeTest`、7 维度 KVM Megatest、QEMU boot/SMP/32-vCPU/musl/mitigation/IOMMU/KCOV 门禁、11 个 libFuzzer 目标、Retpoline ELF 覆盖率门禁、ABI 布局 oracle、VFS 可失败分配 lint | 物理硬件实验室 CI、7 种 stress-v2 完整验收、持续物理性能/热基线 |

[完整 roadmap](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap.md#4-kernel-composition) 记录了 **25 个内核库 crate**
的职责与信任边界。[VT-d 支持矩阵](https://github.com/Zero-kernel/Nilix-docs/blob/main/vtd-support-matrix.md) 与
[livepatch 状态](https://github.com/Zero-kernel/Nilix-docs/blob/main/livepatch-support.md) 单独说明各自的支持范围。

## 架构

Ring 3 → 架构入口/usercopy → 策略门 → `kernel_core` → 内核服务 → 硬件。
25 个 Cargo crate 用于组织清晰职责边界；当前多数服务仍运行在 Ring 0。

<p align="center">
  <img src="assets/architecture-at-a-glance.svg" alt="Nilix 内核组件与执行路径" width="960">
</p>

| 路径 | 源码入口 | 职责 |
| --- | --- | --- |
| 启动 | [UEFI 加载器](bootloader/src/main.rs)、[内核 `_start`](kernel/src/main.rs) | 加载/重定位 ELF、发布 BootInfo、自动探测本地安装盘、初始化服务 |
| 系统调用 | [入口汇编](kernel/arch/syscall.rs)、[分发器](kernel/kernel_core/syscall/mod.rs) | 寄存器帧/usercopy、策略门禁、280+ Linux x86_64 系统调用 |
| 进程/内存 | [fork/COW](kernel/kernel_core/fork.rs)、[process](kernel/kernel_core/process.rs)、[paging](kernel/mm/page_table.rs) | 进程/线程组、`ptrace`、独立地址空间、页缓存、回收与大页 |
| 调度 | [EEVDF 调度器](kernel/sched/enhanced_scheduler.rs)、[上下文切换](kernel/arch/context_switch.rs) | 每 CPU EEVDF 运行队列、亲和性/cpuset、TLS/FPU/入口状态切换 |
| 存储/VFS | [VFS 管理器](kernel/vfs/manager.rs)、[Ext2/3/4](kernel/vfs/ext2.rs)、[块设备](kernel/block/src/lib.rs) | 路径解析/授权、文件系统事务、NVMe/AHCI/VirtIO/USB 块 I/O |
| 网络 | [协议栈](kernel/net/src/stack.rs)、[套接字](kernel/net/src/socket.rs) | IPv4/IPv6/TCP/UDP/Unix/Netlink/Vsock、conntrack、防火墙、每 netns 队列 |
| 安全/设备 | [security](kernel/security/lib.rs)、[LSM](kernel/lsm/lib.rs)、[VT-d](kernel/iommu/lib.rs) | Capability、LSM/Landlock/IMA/seccomp/eBPF、内存加固、IOMMU |

分层与启动流程详见 [architecture.md](https://github.com/Zero-kernel/Nilix-docs/blob/main/architecture.md)。

## 快速开始

### 启动官方发行 ISO 或烧录到 U 盘

预构建的 UEFI x86_64 ISO（`all-in-one`、`workstation-gnome`、`kde-plasma`、`server-cli`）
与校验文件发布于 [GitHub Releases](https://github.com/Zero-kernel/Nilix/releases)。

```sh
# 1. 校验已下载的发行文件
sha256sum --ignore-missing -c SHA256SUMS.txt

# 2. 在 QEMU/KVM 中启动 Live ISO（附带 8 GiB 目标磁盘用于离线安装）
OVMF=$(ls /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd /usr/share/edk2/ovmf/OVMF_CODE.fd 2>/dev/null | head -n1)
qemu-img create -f qcow2 nilix-disk.qcow2 8G
qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp 4 -m 4G \
  -drive if=pflash,format=raw,readonly=on,file="$OVMF" \
  -device ich9-ahci,id=ahci \
  -drive id=cd0,file=nilix-1.6.0-rc3-all-in-one-x86_64.iso,format=raw,if=none,readonly=on \
  -device ide-cd,drive=cd0,bus=ahci.0 \
  -drive file=nilix-disk.qcow2,format=qcow2,if=virtio \
  -boot order=cd,menu=on \
  -device qemu-xhci -device usb-tablet -vga std \
  -netdev user,id=net0 -device e1000,netdev=net0 \
  -display gtk,gl=off -serial stdio
```

#### 将 Live ISO 或原始 GPT Live 镜像写入 U 盘

> [!CAUTION]
> 在执行 `dd` 或 `sgdisk` 之前，务必先通过 `lsblk` 核对目标可移动块设备路径。
> 选错设备将直接覆盖并破坏原有数据。

```sh
# 核对目标可移动 U 盘设备名（将 /dev/sdX 替换为实际 U 盘设备）
lsblk -d -o NAME,SIZE,MODEL,TRAN,RM

# 方式 A：写入混合 UEFI ISO
sudo dd if=nilix-1.6.0-rc3-all-in-one-x86_64.iso of=/dev/sdX bs=4M status=progress conv=fsync

# 方式 B：写入压缩原始 GPT Live 镜像（例如 nilix-*-x86_64-live.img.xz）
xzcat nilix-1.0.1-x86_64-live.img.xz | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
```

> [!IMPORTANT]
> **写入更大容量的 U 盘后，请迁移备份 GPT 头。**
> 当把原始 GPT Live 镜像（或混合 GPT ISO）写入容量大于镜像本身的 512 字节逻辑扇区 U 盘时，
> 次级（备份）GPT 头会停留在镜像末尾而非磁盘最后一个 LBA。按照 UEFI GPT 规范，主 GPT
> 受损时恢复流程会从设备最后一个 LBA 查找备份头。写入成功后，请对**同一已核对的可移动设备**
> 迁移备份 GPT 头并校验 GPT 头与分区表 CRC：
>
> ```sh
> sudo sgdisk -e /dev/sdX
> sudo sgdisk -v /dev/sdX
> ```
>
> 该步骤仅将备份 GPT 头迁移至磁盘末尾，所有分区表项保持不变，**不会**扩大或调整任何分区或文件系统大小。

### 从源码构建与运行

完整的构建与 QEMU 工具链需在 Linux 上运行。

| 依赖 | 说明 |
| --- | --- |
| Rust **nightly-2025-12-08** | 含 `rust-src` 与 `llvm-tools-preview`，固定在 [rust-toolchain.toml](rust-toolchain.toml) |
| 目标 | `x86_64-unknown-none` 与 `x86_64-unknown-uefi` |
| 构建与仿真 | GNU Make、QEMU（`qemu-system-x86_64`）、OVMF、C 编译器、`e2fsprogs` |
| musl | `musl-tools` / `musl-gcc`，用于 musl 与 guest 负载镜像 |
| Python | 测试依赖见 [requirements-ci.txt](requirements-ci.txt) |

```sh
make build                  # esp/ 中的 UEFI bootloader 与内核镜像
make run-serial             # 以串口控制台在 QEMU 中启动
make run-shell              # 开发 shell
make run-blk                # 临时 ESP 与配置的 virtio 磁盘
make run-smp SMP_CPUS=4     # 4 个逻辑 CPU
make boot-check             # 本地 QEMU 运行时自测门禁
make test-strict            # 默认使用 x86-64-v3 做单核严格测试
make test-strict-smp4 QEMU_CPU_PROFILE=baseline  # 在原有 CPU 模型上做四核严格测试
make lint                   # 源码 lint、VFS 可失败分配检查与 Linux ABI 布局 oracle
make test-hosted-subcrates  # 全部 1,653 个 hosted 内核子 crate 单元测试
make build-musl-test        # 独立 musl 镜像
make musl-check             # 验证 x86-64-v3 和系统调用前后的 AVX2 寄存器值
make musl-check QEMU_CPU_PROFILE=baseline  # 需要基础指令集版本的 musl
```

`make run`、`make test`、上述严格测试和 `make musl-check` 默认使用 `x86-64-v3`。
指定 `QEMU_CPU_PROFILE=baseline` 可切回原来的无 AVX 模型。v3 模式要求模拟器提供
全部所需特性。两种模式都能运行同一份基础版 musl 镜像。静态链接 `amd64v3` 版 musl
的程序可能在进入 `main` 前就执行 BMI1 等指令，需要选择 v3 模式。

### 在本地运行 CI 分组

```sh
bash scripts/ci/entrypoint.sh quality     # lint、ABI 布局 oracle、Python 测试脚本、Ext3 测试镜像
bash scripts/ci/entrypoint.sh hosted      # 1,653 个 hosted 内核子 crate 单元测试
bash scripts/ci/entrypoint.sh build       # 内核镜像、Retpoline ELF 覆盖率门禁与 usercopy 异常表检查
bash scripts/ci/entrypoint.sh runtime     # boot、runtime 与 4 CPU SMP guest
bash scripts/ci/entrypoint.sh smp-32      # 32 vCPU SMP guest 门禁
bash scripts/ci/entrypoint.sh musl        # 基础 CPU 单核、四核和 v3 四核
bash scripts/ci/entrypoint.sh mitigation  # KPTI/Retpoline/W^X 缓解探针门禁
bash scripts/ci/entrypoint.sh iommu       # QEMU Q35 VT-d + EDU DMA/MSI 门禁
```

> [!NOTE]
> guest 门禁默认对每次 QEMU 运行最多观察 **900 秒**（`smp-32` 为 **3600 秒**；`runtime`
> 分组依次运行多个窗口）。`make` 非零退出也可能来自 *qualified* 结果（零失败但存在告警或推迟项），
> 应查看分组报告与原始门禁状态。

## 测试与 CI

| 指标 | 数量 |
| --- | --- |
| 内核库 crate | **25** 个（`kernel/*/Cargo.toml`），另含 UEFI `bootloader` 与 `kernel` 主二进制 |
| hosted 单元测试 | debug/release 各 **1,653** 个计数锁定测试，另有 `CpuLocal` doctest 与 3 组测试代码编译检查 |
| 发现的运行时测试 | **85** 个 `RuntimeTest` 实现（`NILIX_TEST_TOTAL=85`） |
| KVM Megatest | 基于 Debian 13（glibc 2.41）用户态的 **7** 维度回归测试 |
| stress-v2 场景 | **7** 种，每种 900 秒 |
| fuzz campaign | **11** 个定时 libFuzzer 目标，另有确定性 QEMU KCOV smoke |

| 工作流 | 触发 | 覆盖 |
| --- | --- | --- |
| `CI` | 推送或 PR 到 `main`；手动 | REUSE 许可证、quality（lint、VFS 可失败分配检查、ABI 布局 oracle、测试脚本）、rustfmt/clippy、hosted debug/release（各 1,653 项）、fuzz 工具、内核构建（含 Retpoline ELF 覆盖率门禁）与 usercopy、QEMU boot/SMP、32 vCPU SMP、musl、mitigation、IOMMU、KCOV fuzz smoke；按改动精准选择任务并汇总为 `CI result` |
| `Megatest & Regression Gate` | 推送或 PR 到 `main`；每周日 05:00 UTC；手动 | 7 维度 KVM Megatest（Dims 1–7），覆盖真实 Debian 13 glibc 2.41 用户态、文件系统、网络、容器与回归 |
| `Performance measurements` | PR（路径过滤）；手动 | 内核微基准性能跟踪 |
| `Extended tests` | 每周日 03:00 UTC；手动 | Ubuntu 22.04/24.04、扩展 SMP、Ext3/JBD2、七种 900 秒压力场景、IOMMU 兼容性 |
| `Fuzzing` | 每天 02:00 UTC；手动 | 11 个私有 libFuzzer campaign（`fuzz_syscall`、`fuzz_vfs_path`、`fuzz_signal_delivery`、`fuzz_memory_ops`、`fuzz_ipc_message`、`fuzz_scheduler`、`fuzz_network_packet`、`fuzz_cgroup_ops`、`fuzz_elf_loader`、`fuzz_futex_ops`、`fuzz_syscall_qemu`） |
| `Release ISO` | Tag / 手动 | 可复现的官方 4-ISO UEFI 发行矩阵（`all-in-one`、`workstation-gnome`、`kde-plasma`、`server-cli`）与滚动 `nkpkg.tar.zst` 包 |

[CI 说明](https://github.com/Zero-kernel/Nilix-docs/blob/main/ci-testing.md) · [门禁细节](https://github.com/Zero-kernel/Nilix-docs/blob/main/quality-gates.md) ·
[脚本目录](scripts/README.md)

## 路线图

1. **Nilix OS 1.6.0 GA 与 Linux ABI 收口**：继续补齐 glibc/桌面/开发工作负载边角兼容，
   扩展 `io_uring`/eBPF/容器覆盖，推动 1.6.0-rc 迈向正式版。
2. **物理裸机与 VT-d 硬件验收**：在真实 x86_64 硬件上完成启动、物理 Intel VT-d
   （[#261](https://github.com/Zero-kernel/Nilix/issues/261)）、NVMe/AHCI/USB 存储及裸机图形/网络验收。
3. **安全加固闭环**：完成物理裸机 KPTI/微架构缓解验收、生产级 livepatch
   hooks/密钥/SMP 回滚与新一轮全量审计。
4. **长期演进**：更广泛的驱动生态、完整 7 场景 stress-v2 验收以及去特权化用户态服务隔离。

依赖与验收：[roadmap](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap.md#10-forward-roadmap) ·
[下一阶段计划](https://github.com/Zero-kernel/Nilix-docs/blob/main/next-phase-plan.md)。

## 常见问题

<details>
<summary><strong>Nilix 是 Linux 的分支吗？</strong></summary>

不是。Nilix 以 Rust 从零编写，没有任何部分派生自 Linux。它实现 Linux 兼容的 x86_64
系统调用 ABI，使 Linux 程序在已验证契约范围内运行。

</details>

<details>
<summary><strong>现在能在 Nilix 上运行哪些 Linux 应用？</strong></summary>

静态 musl 与动态 GNU/glibc 2.41（`ET_DYN` + vDSO）程序均可在已验证子集内运行，
包括在 QEMU/KVM 下运行的 Wayland 桌面（GNOME Shell 48、KDE Plasma 6、Weston 14）、
Firefox ESR、BusyBox OCI 容器、Node.js、Rust 与常用 CLI 工具。依赖尚未实现系统调用/ioctl
或裸机专有驱动的应用仍会失败关闭，详见[能力一览](#能力一览)。

</details>

<details>
<summary><strong>为什么把 Live 镜像写入更大 U 盘后需要执行 <code>sgdisk -e</code>？</strong></summary>

原始 GPT Live 镜像（或混合 GPT ISO）会把备份 GPT 头放在镜像末尾。直接写入更大的 U 盘后，
备份头会停留在磁盘中间而非 UEFI GPT 规范要求的最后一个 LBA。执行
<code>sudo sgdisk -e /dev/sdX</code> 会将备份头迁移到设备末尾而不改变任何分区大小，
随后执行 <code>sudo sgdisk -v /dev/sdX</code> 可校验 GPT CRC 完整性。

</details>

<details>
<summary><strong>门禁结果“qualified”是什么意思？</strong></summary>

guest 已零失败地运行完毕，但仍有部分测试被推迟、跳过或输出了告警。qualified 结果与严格通过
分开记录，并且 `make` 会以非零状态退出，所以应查看门禁报告而不是只看退出码。

</details>

<details>
<summary><strong>如何报告安全问题？</strong></summary>

请按 [SECURITY](SECURITY.md) 的说明私下报告，不要公开提 issue。

</details>

## 文档

| 目标 | 入口 |
| --- | --- |
| 当前能力、缺口与发布条件 | [Roadmap](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap.md) · [中文路线图](https://github.com/Zero-kernel/Nilix-docs/blob/main/roadmap_zh.md) |
| 优先级与下一阶段计划 | [下一阶段计划](https://github.com/Zero-kernel/Nilix-docs/blob/main/next-phase-plan.md) |
| 架构与文档索引 | [Architecture](https://github.com/Zero-kernel/Nilix-docs/blob/main/architecture.md) · [Docs](https://github.com/Zero-kernel/Nilix-docs/blob/main/README.md) |
| CI、测试与 fuzz | [CI](https://github.com/Zero-kernel/Nilix-docs/blob/main/ci-testing.md) · [Quality gates](https://github.com/Zero-kernel/Nilix-docs/blob/main/quality-gates.md) |
| 审计证据与近期变更 | [安全状态](https://github.com/Zero-kernel/Nilix-docs/blob/main/security-audit-status.md) · [提交历史](https://github.com/Zero-kernel/Nilix/commits/main/) |

## 参与贡献

贡献前请阅读 [CONTRIBUTING](CONTRIBUTING.md)、[GOVERNANCE](GOVERNANCE.md) 和
[CODE_OF_CONDUCT](CODE_OF_CONDUCT.md)。改动应包含有效的回归测试和与风险相称的验证证据。
安全问题通过 [SECURITY](SECURITY.md) 私下报告，其他问题见 [SUPPORT](SUPPORT.md)。

## 提交历史

[![GitStock chart for Zero-kernel/Nilix](https://gitstock.org/Zero-kernel/Nilix/stock.svg)](https://gitstock.org/Zero-kernel/Nilix)

## 许可证

Nilix 参照 Rust 项目的方式按组件授权：[COPYRIGHT](COPYRIGHT) 说明每种许可证覆盖哪些文件，
[REUSE.toml](REUSE.toml) 是供 [`reuse lint`](https://reuse.software) 检查的机器可读映射，
许可证全文按 SPDX 标识放在 [LICENSES/](LICENSES)。

| 组件 | 许可证 |
| --- | --- |
| 内核、bootloader 及其余 Rust 代码 | [Apache-2.0](LICENSE-APACHE) |
| GNU 相关代码：用 GCC/musl-gcc 构建的 C 程序与 Makefile | [GPL-3.0-or-later](LICENSE-GPL) |
| 测试、压测、fuzz 与 CI 脚手架 | [AGPL-3.0-or-later](LICENSE-AGPL) |
| 文档与图片 | [CC-BY-4.0](LICENSE-CC-BY) |

贡献内容采用其所修改文件对应的许可证，详见 [CONTRIBUTING](CONTRIBUTING.md#8-licensing)。

## 参考

[OSDev](https://wiki.osdev.org) · [用 Rust 写操作系统](https://os.phil-opp.com) ·
[Linux](https://kernel.org) · [seL4](https://sel4.systems)
