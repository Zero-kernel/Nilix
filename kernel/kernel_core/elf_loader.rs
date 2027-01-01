//! ELF 装载器
//!
//! 负责解析并加载 ELF64 可执行文件到用户地址空间
//!
//! 功能：
//! - 验证 ELF64 格式（x86_64, Executable）
//! - 按 PT_LOAD 段映射用户地址空间
//! - 处理 BSS（memsz > filesz 部分清零）
//! - 返回入口点和用户栈顶

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::{cmp, ptr};
use mm::memory::FrameAllocator;
use mm::{page_table, phys_to_virt};
use x86_64::{
    structures::paging::{Page, PageTableFlags, PhysFrame, Size4KiB},
    VirtAddr,
};

// Import cgroup module for memory accounting
use crate::cgroup;
use crate::syscall::SyscallError;

/// 用户地址空间起始（4MB）
///
/// 用户程序加载在 4MB 处，这是经典的 Linux 用户空间起始地址。
/// 注意：bootloader 建立的恒等映射使用 2MB 大页，在映射用户空间前
/// 需要将冲突的大页拆分为 4KB 页（通过 ensure_pte_level）。
pub const USER_BASE: usize = 0x0040_0000;

/// 用户栈顶地址：用户栈区间的固定（非随机化）独占上界。M0 无栈 ASLR，该 VA 是
/// 确定的——正因可被预测，才需要低端守护页。真正的 4 KiB 守护页由
/// `allocate_user_stack_tracked` 在窗口低端 [stack_base, stack_base+USER_STACK_GUARD_SIZE)
/// 划出，永不映射。
pub const USER_STACK_TOP: u64 = 0x0000_7FFF_FFFF_E000;

/// Linux x86_64 default soft `RLIMIT_STACK` (exact 8 MiB = 8,388,608 bytes).
pub const DEFAULT_RLIMIT_STACK_BYTES: u64 = 8 * 1024 * 1024;

/// Architectural user stack reserved window size (64 MiB usable + 4 KiB low guard page).
///
/// Processes start with Linux's default `RLIMIT_STACK` soft limit of 8 MiB
/// (`DEFAULT_RLIMIT_STACK_BYTES`) and can raise `RLIMIT_STACK` via `setrlimit(2)`
/// to grow their main stack on demand up to 64 MiB without aliasing `brk`/`mmap`.
pub const USER_STACK_SIZE: usize = 64 * 1024 * 1024 + USER_STACK_GUARD_SIZE;

/// Eager-mapped top region size (16 KB = 4 pages).
///
/// The top of the user stack is eagerly mapped to back initial stack usage
/// (argc/argv/envp/auxv in build_initial_user_stack, signal frames in
/// maybe_deliver_signal, IRQ signal delivery). The rest of the stack window
/// grows on-demand via #PF.
///
/// Rationale for 16KB:
/// - Enough for typical initial stack usage (few KB)
/// - Small enough to make lazy region useful
/// - Page-aligned for clean geometry
pub const USER_STACK_EAGER_SIZE: usize = 16 * 1024; // 16 KB = 4 pages

/// 用户栈低端永久未映射的守护页大小（1×4 KiB）。
///
/// 栈向下溢出落入该页 → not-present 的用户态写缺页 → 经 `interrupts.rs` 既有的
/// 用户 SIGSEGV 路径终止进程，而非静默破坏其下的 brk/堆。守护页必须是「完全
/// 未使用」的 PTE（加载循环从不访问它，addr=0），绝不能是显式的 non-present
/// PTE——否则 `free_address_space` 的 R123-1 叶子回收会对幻象帧二次释放。
pub const USER_STACK_GUARD_SIZE: usize = 0x1000;

/// 页大小
const PAGE_SIZE: usize = 0x1000;

/// Maximum buffered executable image size accepted by `execve(59)` and `spawn_image(517)`.
///
/// Raised to 256 MiB (supporting full compiler/linker backends such as GCC `cc1`,
/// Clang, and `rust-lld`) by backing images larger than `EXEC_IMAGE_HEAP_FAST_BYTES`
/// with physical 4 KiB frames (`ExecImage::Paged`), keeping kernel heap usage bounded
/// to frame descriptors.
pub const MAX_EXEC_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// Maximum demand-paged file-backed executable image size accepted by `execve`/`execveat` (4 GiB).
///
/// `ExecImage::FileBacked` only reads a 4 KiB header prefix up front and faults
/// `PT_LOAD` pages on demand from the live VFS inode (`MmapFileBacking`), so large
/// standalone ELF executables (>256 MiB, e.g. Bun/Node/Codex bundles) execute with
/// O(1) upfront RAM instead of failing with `E2BIG`.
pub const MAX_FILE_BACKED_EXEC_IMAGE_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Small-image threshold that stays on the kernel heap before spilling to
/// physical 4 KiB frames (`ExecImage::Paged`). Fits easily inside the 2 MiB
/// kernel heap alongside argv/envp/stack staging.
pub const EXEC_IMAGE_HEAP_FAST_BYTES: usize = 64 * 1024;

/// Maximum virtual pages per single non-file-backed ELF `PT_LOAD` segment
/// (eager file pages plus any demand-zero BSS tail; 65536 pages = 256 MiB).
pub const MAX_ELF_SEGMENT_PAGES: usize = 65536;

/// Aggregate virtual-page ceiling across all non-file-backed `PT_LOAD` segments
/// within a single load operation (main executable plus optional `PT_INTERP`
/// interpreter; eager file pages plus demand-zero BSS tails; 131072 pages =
/// 512 MiB) so large toolchain binaries load cleanly while bounding per-load size.
pub const MAX_ELF_TOTAL_PAGES: usize = 131072;

/// Maximum virtual pages per single demand-paged `PT_LOAD` segment (4 GiB = 1,048,576 pages).
pub const MAX_DEMAND_ELF_SEGMENT_PAGES: usize = MAX_FILE_BACKED_EXEC_IMAGE_BYTES / PAGE_SIZE;

/// Aggregate virtual page ceiling across all demand-paged `PT_LOAD` segments in one
/// `execve` (8 GiB = 2,097,152 pages).
pub const MAX_DEMAND_ELF_TOTAL_PAGES: usize = MAX_DEMAND_ELF_SEGMENT_PAGES * 2;

/// Maximum `PT_LOAD` segments permitted in one ELF binary.
pub const MAX_ELF_LOAD_SEGMENTS: usize = 32;

/// Maximum byte size of an ELF64 program-header table (`e_phnum * 56`).
/// Matches Linux's 64 KiB ceiling (~1,170 entries at 56 bytes each), rejecting
/// 65,535-phdr DoS binaries with `ENOEXEC` before reading the table (#443).
pub const MAX_ELF_PHDR_TABLE_BYTES: usize = 64 * 1024;

/// Default load base for `ET_DYN` PIE main executables (1 GiB).
///
/// Placed well above `USER_BASE` (4 MiB) and well below `DEFAULT_MMAP_BASE`
/// (64 GiB), leaving ~63 GiB of contiguous `brk` headroom without colliding
/// with the upward-growing `mmap` allocator or the user stack window.
pub const PIE_LOAD_BASE: usize = 0x0000_0000_4000_0000;

/// Default load base for `ET_DYN` dynamic linker (`PT_INTERP`) images
/// (e.g. `/lib/ld-musl-x86_64.so.1`), placed in the standard high lower-half
/// range well above `DEFAULT_MMAP_BASE` and well below `USER_STACK_TOP`.
pub const INTERP_LOAD_BASE: usize = 0x0000_7F00_0000_0000;

/// Maximum length (including NUL terminator) of a `PT_INTERP` pathname.
pub const MAX_ELF_INTERP_PATH_LEN: usize = 256;

/// Reserved virtual-address window size for randomized `[vvar, vdso]`
/// mappings immediately below the user-stack guard page (2 MiB = 256 paired
/// 8 KiB slots = 8 bits of vDSO ASLR entropy).
pub const VDSO_REGION_SIZE: usize = 0x20_0000;

/// ELF64 ABI constants used by the panic-free direct header/phdr parser.
const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_CLASS_64: u8 = 2;
const ELF64_DATA_LSB: u8 = 1;
const ELF64_ET_EXEC: u16 = 2;
const ELF64_ET_DYN: u16 = 3;
const ELF64_EM_X86_64: u16 = 62;
const ELF64_PT_LOAD: u32 = 1;
const ELF64_PT_INTERP: u32 = 3;
const ELF64_PT_PHDR: u32 = 6;
const ELF64_PF_X: u32 = 1;
const ELF64_PF_W: u32 = 2;
const ELF64_PF_R: u32 = 4;

/// Z-10 / N2.1: O(segments) mapped-range record used for rollback on ELF load
/// failure. Each entry covers `[page_base, page_base + page_count * PAGE_SIZE)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MappedRange {
    page_base: usize,
    page_count: usize,
}

/// Optional setuid/setgid bits and readability metadata captured from the
/// executable's inode at `execve(59)` resolution time (host UID/GID; mapped
/// into the caller's user namespace and gated on `!no_new_privs` before commit).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecSetid {
    pub setuid: Option<u32>,
    pub setgid: Option<u32>,
    /// True when the executed binary (or any script/interpreter hop) was not
    /// readable by the caller (e.g. `0711` / `4711` execute-only binary),
    /// requiring the post-exec process to be marked non-dumpable (`dumpable = false`).
    pub non_readable: bool,
}

/// Immutable page-cache-backed executable frames shared across `execve(2)` calls.
///
/// Every physical frame in `frames` holds an owner pin (`PAGE_REF_COUNT >= 1`)
/// acquired via `PAGE_REF_COUNT.track_shared_frame` before publication. Read-only
/// ELF pages mapped from this image increment `PAGE_REF_COUNT` and carry
/// `cow_readonly_flag()` (`BIT_10`), so `fork`/`mprotect`/`ptrace`/`munmap`/exit
/// follow the exact same COW refcounting invariants as fork-shared text.
pub struct SharedExecFrames {
    frames: Vec<PhysFrame<Size4KiB>>,
    len: usize,
    prefix_hash: u64,
    /// Cached full-image SHA-256 digest for IMA appraisal. Since the shared
    /// frames are immutable for the lifetime of the `Arc`, the digest is
    /// computed at most once across all `execve` calls reusing this cache entry.
    ima_sha256: spin::Once<[u8; 32]>,
    #[cfg(any(test, feature = "host_harness"))]
    hosted_bytes: Vec<u8>,
}

/// Cumulative count of full-image SHA-256 computations performed by
/// `ExecImage::ima_sha256_with_yield` (cache hits do not increment this).
static IMA_FULL_HASH_COUNT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Return the number of full-image IMA SHA-256 computations performed so far.
#[inline]
pub fn ima_full_hash_count() -> u64 {
    IMA_FULL_HASH_COUNT.load(core::sync::atomic::Ordering::Relaxed)
}

impl Drop for SharedExecFrames {
    fn drop(&mut self) {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            let mut to_free = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 32];
            let mut n = 0usize;
            for &frame in &self.frames {
                let phys = frame.start_address().as_u64() as usize;
                match crate::fork::PAGE_REF_COUNT.release(phys) {
                    crate::fork::CowPageRelease::Last | crate::fork::CowPageRelease::Untracked => {
                        to_free[n] = frame;
                        n += 1;
                        if n == to_free.len() {
                            mm::buddy_allocator::free_physical_pages_batch(&to_free[..n]);
                            n = 0;
                        }
                    }
                    crate::fork::CowPageRelease::Remaining(_)
                    | crate::fork::CowPageRelease::Invalid => {}
                }
            }
            if n > 0 {
                mm::buddy_allocator::free_physical_pages_batch(&to_free[..n]);
            }
        }
        self.frames.clear();
    }
}

/// Global count of live demand-paged ELF `PT_LOAD` segments across all processes.
/// Checked with a single relaxed load on Ring-0 usercopy fault slow paths so
/// processes without demand-paged ELF binaries pay zero overhead.
static ACTIVE_DEMAND_ELF_SEGMENTS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Return true if at least one demand-paged ELF segment is currently live.
#[inline]
pub fn has_active_demand_elf() -> bool {
    ACTIVE_DEMAND_ELF_SEGMENTS.load(core::sync::atomic::Ordering::Relaxed) != 0
}

/// Metadata for a demand-paged ELF `PT_LOAD` segment or its anonymous BSS tail.
///
/// Installed into `MmState::elf_demand_segments` during `execve(2)` with zero
/// upfront data-frame allocation. Ring-3 or `usercopy` faults populate a zeroed
/// frame, reading only the bytes covered by the file.
pub struct DemandElfSegment {
    /// Page-aligned virtual start (`seg_vaddr & !0xfff`).
    pub page_base: usize,
    /// Page-aligned exclusive virtual end (`align_up(seg_vaddr + memsz, 4096)`).
    pub page_end: usize,
    /// Virtual start of the file data or the first anonymous BSS page.
    pub seg_vaddr: usize,
    /// Exact byte offset in `backing` corresponding to `seg_vaddr` (`p_offset`).
    pub file_offset: u64,
    /// Exact file-backed byte length (`p_filesz`); bytes beyond this are BSS zeros.
    pub filesz: usize,
    pub prot_read: bool,
    pub prot_write: bool,
    pub prot_exec: bool,
    /// Stable fault identity. File-backed segments also pin the inode across unlink.
    pub backing: Arc<dyn crate::process::MmapFileBacking>,
}

impl DemandElfSegment {
    /// The effective PT_LOAD permissions for pages without a live or swap PTE.
    /// mprotect materializes demand pages before changing their permissions.
    pub(crate) fn load_flags(&self) -> u32 {
        u32::from(self.prot_read) * ELF64_PF_R
            | u32::from(self.prot_write) * ELF64_PF_W
            | u32::from(self.prot_exec) * ELF64_PF_X
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        page_base: usize,
        page_end: usize,
        seg_vaddr: usize,
        file_offset: u64,
        filesz: usize,
        prot_read: bool,
        prot_write: bool,
        prot_exec: bool,
        backing: Arc<dyn crate::process::MmapFileBacking>,
    ) -> Self {
        let _ = ACTIVE_DEMAND_ELF_SEGMENTS.fetch_update(
            core::sync::atomic::Ordering::Relaxed,
            core::sync::atomic::Ordering::Relaxed,
            |n| n.checked_add(1),
        );
        Self {
            page_base,
            page_end,
            seg_vaddr,
            file_offset,
            filesz,
            prot_read,
            prot_write,
            prot_exec,
            backing,
        }
    }
}

impl Clone for DemandElfSegment {
    fn clone(&self) -> Self {
        Self::new(
            self.page_base,
            self.page_end,
            self.seg_vaddr,
            self.file_offset,
            self.filesz,
            self.prot_read,
            self.prot_write,
            self.prot_exec,
            Arc::clone(&self.backing),
        )
    }
}

impl Drop for DemandElfSegment {
    fn drop(&mut self) {
        let _ = ACTIVE_DEMAND_ELF_SEGMENTS.fetch_update(
            core::sync::atomic::Ordering::Relaxed,
            core::sync::atomic::Ordering::Relaxed,
            |n| Some(n.saturating_sub(1)),
        );
    }
}

impl core::fmt::Debug for DemandElfSegment {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (dev, ino) = self.backing.dev_ino();
        f.debug_struct("DemandElfSegment")
            .field("page_base", &self.page_base)
            .field("page_end", &self.page_end)
            .field("seg_vaddr", &self.seg_vaddr)
            .field("file_offset", &self.file_offset)
            .field("filesz", &self.filesz)
            .field("prot_write", &self.prot_write)
            .field("prot_exec", &self.prot_exec)
            .field("dev", &dev)
            .field("ino", &ino)
            .finish()
    }
}

/// Compute the exact file-backed byte slice `(dst_off_in_page, file_off, copy_len)`
/// for a single 4 KiB page `[page_base, page_base + PAGE_SIZE)` within a
/// `DemandElfSegment`.
///
/// Returns `None` for pure zero-filled BSS pages (no file I/O required).
#[inline]
pub fn compute_elf_page_slice(
    seg_vaddr: usize,
    file_offset: u64,
    filesz: usize,
    page_base: usize,
) -> Option<(usize, u64, usize)> {
    let page_end = page_base.checked_add(PAGE_SIZE)?;
    let file_va_end = seg_vaddr.checked_add(filesz)?;
    let overlap_start = cmp::max(page_base, seg_vaddr);
    let overlap_end = cmp::min(page_end, file_va_end);
    if overlap_start >= overlap_end {
        return None;
    }
    let dst_off = overlap_start - page_base;
    let file_off = file_offset.checked_add((overlap_start - seg_vaddr) as u64)?;
    let copy_len = overlap_end - overlap_start;
    Some((dst_off, file_off, copy_len))
}

enum ExecImageStorage {
    Heap(Vec<u8>),
    Paged {
        frames: Vec<PhysFrame<Size4KiB>>,
        len: usize,
    },
    SharedPaged(Arc<SharedExecFrames>),
    /// Demand-paged file-backed executable image: only the leading header/magic
    /// window (`prefix`, <= 4 KiB) is read up front; `PT_LOAD` segments fault in
    /// individual 4 KiB pages on demand from `backing`.
    FileBacked {
        backing: Arc<dyn crate::process::MmapFileBacking>,
        len: usize,
        prefix: Vec<u8>,
    },
}

/// Executable image buffer backing `execve(59)` and `spawn_image(517)`.
///
/// Images up to `EXEC_IMAGE_HEAP_FAST_BYTES` (64 KiB) use a regular heap `Vec<u8>`.
/// Larger images up to `MAX_EXEC_IMAGE_BYTES` (16 MiB) are backed by individual
/// 4 KiB physical frames (`Paged`), consuming only 8 bytes of kernel heap per
/// 4 KiB page and requiring zero contiguous physical memory.
pub struct ExecImage {
    storage: ExecImageStorage,
    setid: ExecSetid,
}

impl core::fmt::Debug for ExecImage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match &self.storage {
            ExecImageStorage::Heap(v) => f
                .debug_struct("ExecImage::Heap")
                .field("len", &v.len())
                .field("setid", &self.setid)
                .finish(),
            ExecImageStorage::Paged { frames, len } => f
                .debug_struct("ExecImage::Paged")
                .field("len", len)
                .field("frames", &frames.len())
                .field("setid", &self.setid)
                .finish(),
            ExecImageStorage::SharedPaged(shared) => f
                .debug_struct("ExecImage::SharedPaged")
                .field("len", &shared.len)
                .field("frames", &shared.frames.len())
                .field("setid", &self.setid)
                .finish(),
            ExecImageStorage::FileBacked {
                backing,
                len,
                prefix,
            } => {
                let (dev, ino) = backing.dev_ino();
                f.debug_struct("ExecImage::FileBacked")
                    .field("len", len)
                    .field("prefix_len", &prefix.len())
                    .field("dev", &dev)
                    .field("ino", &ino)
                    .field("setid", &self.setid)
                    .finish()
            }
        }
    }
}

impl Default for ExecImage {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecImage {
    /// Create an empty executable image buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            storage: ExecImageStorage::Heap(Vec::new()),
            setid: ExecSetid {
                setuid: None,
                setgid: None,
                non_readable: false,
            },
        }
    }

    /// Wrap an existing heap byte vector as an `ExecImage`.
    #[inline]
    pub const fn from_vec(bytes: Vec<u8>) -> Self {
        Self {
            storage: ExecImageStorage::Heap(bytes),
            setid: ExecSetid {
                setuid: None,
                setgid: None,
                non_readable: false,
            },
        }
    }

    /// Construct a demand-paged file-backed `ExecImage` anchored by `backing`.
    ///
    /// `prefix` holds the pre-read leading bytes (`<= 4096`, covering ELF header,
    /// shebang, and LSM prefix hash) so header/phdr validation avoids extra VFS
    /// calls while `PT_LOAD` data pages fault in lazily on first access.
    pub fn from_file_backing(
        backing: Arc<dyn crate::process::MmapFileBacking>,
        len: usize,
        prefix: Vec<u8>,
        setid: ExecSetid,
    ) -> Result<Self, SyscallError> {
        if len > MAX_FILE_BACKED_EXEC_IMAGE_BYTES {
            return Err(SyscallError::E2BIG);
        }
        Ok(Self {
            storage: ExecImageStorage::FileBacked {
                backing,
                len,
                prefix,
            },
            setid,
        })
    }

    /// True if this image is demand-paged from a live `MmapFileBacking`.
    #[inline]
    pub fn is_file_backed(&self) -> bool {
        matches!(self.storage, ExecImageStorage::FileBacked { .. })
    }

    /// Return any setuid/setgid host IDs carried by the backing file inode.
    #[inline]
    pub const fn setid(&self) -> ExecSetid {
        self.setid
    }

    /// Attach setuid/setgid host IDs captured from the resolved file inode.
    #[inline]
    pub fn set_setid(&mut self, setid: ExecSetid) {
        self.setid = setid;
    }

    /// Total byte length of the image.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.storage {
            ExecImageStorage::Heap(v) => v.len(),
            ExecImageStorage::Paged { len, .. } => *len,
            ExecImageStorage::SharedPaged(shared) => shared.len,
            ExecImageStorage::FileBacked { len, .. } => *len,
        }
    }

    /// True if the image contains zero bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True if backed by physical 4 KiB frames instead of the kernel heap.
    #[inline]
    pub fn is_paged(&self) -> bool {
        matches!(
            self.storage,
            ExecImageStorage::Paged { .. } | ExecImageStorage::SharedPaged(_)
        )
    }

    /// Return the precomputed hash of the leading `EXEC_HASH_WINDOW`
    /// bytes when backed by an immutable cached executable image.
    #[inline]
    pub fn cached_prefix_hash(&self) -> Option<u64> {
        match &self.storage {
            ExecImageStorage::SharedPaged(shared) => Some(shared.prefix_hash),
            _ => None,
        }
    }

    /// Promote a `Paged` image into an immutable `SharedPaged` image tracked in
    /// `PAGE_REF_COUNT` (initial refcount 1 per frame) so VFS can cache it and
    /// `elf_loader` can map read-only ELF segments zero-copy via `BIT_10`.
    ///
    /// Returns `Ok(shared)` on success, `Err(Some(self))` if the image was left
    /// unshared (e.g. small `Heap` image or refcount table busy), or `Err(None)`
    /// on fatal allocation failure after releasing frames.
    pub fn try_into_shared_cacheable(mut self) -> Result<Self, Option<Self>> {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            if matches!(self.storage, ExecImageStorage::SharedPaged(_)) {
                return Ok(self);
            }
            if !matches!(self.storage, ExecImageStorage::Paged { .. }) {
                return Err(Some(self));
            }
            let prefix_hash = audit::hash_binary_prefix(self.prefix_slice(PAGE_SIZE), PAGE_SIZE);
            let setid = self.setid;
            let (frames, len) =
                match core::mem::replace(&mut self.storage, ExecImageStorage::Heap(Vec::new())) {
                    ExecImageStorage::Paged { frames, len } => (frames, len),
                    _ => unreachable!(),
                };
            let mut tracked = 0usize;
            for &frame in &frames {
                let phys = frame.start_address().as_u64() as usize;
                if crate::fork::PAGE_REF_COUNT
                    .track_shared_frame(phys)
                    .is_err()
                {
                    for &prev in &frames[..tracked] {
                        let _ = crate::fork::PAGE_REF_COUNT
                            .release(prev.start_address().as_u64() as usize);
                    }
                    self.storage = ExecImageStorage::Paged { frames, len };
                    return Err(Some(self));
                }
                tracked += 1;
            }
            match Arc::try_new(SharedExecFrames {
                frames,
                len,
                prefix_hash,
                ima_sha256: spin::Once::new(),
            }) {
                Ok(arc) => Ok(Self {
                    storage: ExecImageStorage::SharedPaged(arc),
                    setid,
                }),
                Err(_) => {
                    // `SharedExecFrames` was dropped on `Arc::try_new` failure,
                    // releasing every tracked frame refcount cleanly.
                    Err(None)
                }
            }
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            Err(Some(self))
        }
    }

    /// Hosted-test helper to construct an immutable `SharedPaged` image backed
    /// by `bytes` so IMA digest caching and yield points can be verified under
    /// `cargo test --features host_harness`.
    #[cfg(any(test, feature = "host_harness"))]
    pub fn from_shared_bytes_for_test(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        let prefix_hash = audit::hash_binary_prefix(&bytes[..cmp::min(len, PAGE_SIZE)], PAGE_SIZE);
        let shared = Arc::new(SharedExecFrames {
            frames: Vec::new(),
            len,
            prefix_hash,
            ima_sha256: spin::Once::new(),
            hosted_bytes: bytes,
        });
        Self {
            storage: ExecImageStorage::SharedPaged(shared),
            setid: ExecSetid::default(),
        }
    }

    /// Compute or return the cached full-image SHA-256 digest for IMA appraisal.
    ///
    /// - Reuses `SharedExecFrames::ima_sha256` with zero hashing on subsequent
    ///   execs of an immutable cached shared image.
    /// - Hashes `SharedPaged` / `Paged` / `Heap` backing directly without copying
    ///   through an intermediate 4 KiB stack buffer.
    /// - Invokes `on_yield_point()` every 64 chunks (256 KiB) so callers can
    ///   run `cond_resched()` and abort on pending fatal signals without caching
    ///   an incomplete digest.
    pub fn ima_sha256_with_yield<F>(&self, mut on_yield_point: F) -> Result<[u8; 32], SyscallError>
    where
        F: FnMut() -> Result<(), SyscallError>,
    {
        const YIELD_CHUNK_STRIDE: usize = 64;

        if let ExecImageStorage::SharedPaged(shared) = &self.storage {
            if let Some(&cached) = shared.ima_sha256.get() {
                return Ok(cached);
            }
        }

        // lint-fetch-add: allow (monotonic diagnostic counter of full IMA hashes)
        IMA_FULL_HASH_COUNT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let mut hasher = audit::crypto::StreamingSha256::new();
        let mut chunks_since_yield = 0usize;

        match &self.storage {
            ExecImageStorage::Heap(v) => {
                let mut off = 0usize;
                while off < v.len() {
                    let n = (v.len() - off).min(PAGE_SIZE);
                    hasher.update(&v[off..off + n]);
                    off += n;
                    chunks_since_yield += 1;
                    if chunks_since_yield >= YIELD_CHUNK_STRIDE && off < v.len() {
                        chunks_since_yield = 0;
                        on_yield_point()?;
                    }
                }
            }
            ExecImageStorage::Paged { frames, len } => {
                let total = *len;
                let mut off = 0usize;
                for &frame in frames.iter() {
                    if off >= total {
                        break;
                    }
                    let n = (total - off).min(PAGE_SIZE);
                    // SAFETY: `frame` is owned by `self` and mapped in the direct map.
                    let slice = unsafe {
                        core::slice::from_raw_parts(
                            phys_to_virt(frame.start_address()).as_ptr::<u8>(),
                            n,
                        )
                    };
                    hasher.update(slice);
                    off += n;
                    chunks_since_yield += 1;
                    if chunks_since_yield >= YIELD_CHUNK_STRIDE && off < total {
                        chunks_since_yield = 0;
                        on_yield_point()?;
                    }
                }
            }
            ExecImageStorage::SharedPaged(shared) => {
                #[cfg(any(test, feature = "host_harness"))]
                {
                    let v = &shared.hosted_bytes;
                    let mut off = 0usize;
                    while off < v.len() {
                        let n = (v.len() - off).min(PAGE_SIZE);
                        hasher.update(&v[off..off + n]);
                        off += n;
                        chunks_since_yield += 1;
                        if chunks_since_yield >= YIELD_CHUNK_STRIDE && off < v.len() {
                            chunks_since_yield = 0;
                            on_yield_point()?;
                        }
                    }
                }
                #[cfg(not(any(test, feature = "host_harness")))]
                {
                    let total = shared.len;
                    let mut off = 0usize;
                    for &frame in shared.frames.iter() {
                        if off >= total {
                            break;
                        }
                        let n = (total - off).min(PAGE_SIZE);
                        // SAFETY: `frame` is pinned by `Arc<SharedExecFrames>` for `&self`.
                        let slice = unsafe {
                            core::slice::from_raw_parts(
                                phys_to_virt(frame.start_address()).as_ptr::<u8>(),
                                n,
                            )
                        };
                        hasher.update(slice);
                        off += n;
                        chunks_since_yield += 1;
                        if chunks_since_yield >= YIELD_CHUNK_STRIDE && off < total {
                            chunks_since_yield = 0;
                            on_yield_point()?;
                        }
                    }
                }
            }
            ExecImageStorage::FileBacked { .. } => {
                let mut chunk = [0u8; PAGE_SIZE];
                let total_len = self.len();
                let mut off = 0usize;
                while off < total_len {
                    let n = (total_len - off).min(chunk.len());
                    self.read_at(off, &mut chunk[..n])
                        .map_err(|_| SyscallError::EIO)?;
                    hasher.update(&chunk[..n]);
                    off += n;
                    chunks_since_yield += 1;
                    if chunks_since_yield >= YIELD_CHUNK_STRIDE && off < total_len {
                        chunks_since_yield = 0;
                        on_yield_point()?;
                    }
                }
            }
        }

        let digest = hasher.finalize();
        if let ExecImageStorage::SharedPaged(shared) = &self.storage {
            let _ = shared.ima_sha256.call_once(|| digest);
        }
        Ok(digest)
    }

    /// Cheaply clone an immutable `SharedPaged` image with a fresh `setid`
    /// snapshot (`Arc::clone`, zero frame copy). Returns `None` for non-shared images.
    #[inline]
    pub fn try_clone_shared_with_setid(&self, setid: ExecSetid) -> Option<Self> {
        match &self.storage {
            ExecImageStorage::SharedPaged(shared) => Some(Self {
                storage: ExecImageStorage::SharedPaged(Arc::clone(shared)),
                setid,
            }),
            _ => None,
        }
    }

    /// Borrow the immutable page-aligned frame covering `[offset, offset + PAGE_SIZE)`
    /// if this image is `SharedPaged` and `offset` is page-aligned within `self.len()`.
    #[inline]
    fn borrow_shared_page_frame(&self, offset: usize) -> Option<PhysFrame<Size4KiB>> {
        if (offset & (PAGE_SIZE - 1)) != 0 {
            return None;
        }
        match &self.storage {
            ExecImageStorage::SharedPaged(shared) => {
                if offset.checked_add(PAGE_SIZE)? > shared.len {
                    return None;
                }
                shared.frames.get(offset / PAGE_SIZE).copied()
            }
            _ => None,
        }
    }

    /// Zero-copy slice of up to `min(max_len, PAGE_SIZE, self.len())` leading bytes.
    ///
    /// Covers ELF magic (`\x7FELF`), shebang (`#!` up to 256 B), and the LSM
    /// `EXEC_HASH_WINDOW` (4096 B) without allocating or copying.
    pub fn prefix_slice(&self, max_len: usize) -> &[u8] {
        let want = cmp::min(self.len(), cmp::min(max_len, PAGE_SIZE));
        if want == 0 {
            return &[];
        }
        match &self.storage {
            ExecImageStorage::Heap(v) => &v[..want],
            ExecImageStorage::Paged { frames, .. } => {
                let first = frames[0];
                // SAFETY: frame 0 is owned by `self` for the lifetime of `&self`
                // and mapped through the direct physical map.
                unsafe {
                    core::slice::from_raw_parts(
                        phys_to_virt(first.start_address()).as_ptr::<u8>(),
                        want,
                    )
                }
            }
            ExecImageStorage::SharedPaged(shared) => {
                let first = shared.frames[0];
                // SAFETY: frame 0 is pinned by `Arc<SharedExecFrames>` for `&self`.
                unsafe {
                    core::slice::from_raw_parts(
                        phys_to_virt(first.start_address()).as_ptr::<u8>(),
                        want,
                    )
                }
            }
            ExecImageStorage::FileBacked { prefix, .. } => {
                let avail = cmp::min(want, prefix.len());
                &prefix[..avail]
            }
        }
    }

    /// Bounds-checked read of `dst.len()` bytes starting at `offset`.
    pub fn read_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ElfLoadError> {
        let end = offset
            .checked_add(dst.len())
            .ok_or(ElfLoadError::OutOfBounds)?;
        if end > self.len() {
            return Err(ElfLoadError::OutOfBounds);
        }
        if dst.is_empty() {
            return Ok(());
        }
        match &self.storage {
            ExecImageStorage::Heap(v) => {
                dst.copy_from_slice(&v[offset..end]);
                Ok(())
            }
            ExecImageStorage::Paged { .. } | ExecImageStorage::SharedPaged(_) => {
                let frames: &[PhysFrame<Size4KiB>] = match &self.storage {
                    ExecImageStorage::Paged { frames, .. } => frames.as_slice(),
                    ExecImageStorage::SharedPaged(shared) => shared.frames.as_slice(),
                    _ => unreachable!(),
                };
                let mut pos = offset;
                let mut written = 0usize;
                while written < dst.len() {
                    let page_idx = pos / PAGE_SIZE;
                    let page_off = pos % PAGE_SIZE;
                    let copy_len = cmp::min(PAGE_SIZE - page_off, dst.len() - written);
                    let frame = *frames.get(page_idx).ok_or(ElfLoadError::OutOfBounds)?;
                    // SAFETY: `frame` is owned/pinned by `self` and `page_off + copy_len <= PAGE_SIZE`.
                    unsafe {
                        let src = phys_to_virt(frame.start_address())
                            .as_ptr::<u8>()
                            .add(page_off);
                        ptr::copy_nonoverlapping(src, dst.as_mut_ptr().add(written), copy_len);
                    }
                    pos += copy_len;
                    written += copy_len;
                }
                Ok(())
            }
            ExecImageStorage::FileBacked {
                backing, prefix, ..
            } => {
                if end <= prefix.len() {
                    dst.copy_from_slice(&prefix[offset..end]);
                    return Ok(());
                }
                let mut pos = offset;
                let mut written = 0usize;
                if pos < prefix.len() {
                    let take = cmp::min(prefix.len() - pos, dst.len());
                    dst[..take].copy_from_slice(&prefix[pos..pos + take]);
                    pos += take;
                    written += take;
                }
                while written < dst.len() {
                    let n = backing
                        .read_at(pos as u64, &mut dst[written..])
                        .map_err(|_| ElfLoadError::OutOfBounds)?;
                    if n == 0 || n > dst.len() - written {
                        return Err(ElfLoadError::OutOfBounds);
                    }
                    pos += n;
                    written += n;
                }
                Ok(())
            }
        }
    }

    /// Append `chunk` to this image, enforcing `max_len` (`E2BIG`) and spilling
    /// transparently to physical 4 KiB frames above `EXEC_IMAGE_HEAP_FAST_BYTES`.
    pub fn try_append(&mut self, chunk: &[u8], max_len: usize) -> Result<(), SyscallError> {
        let cur_len = self.len();
        let new_len = cur_len
            .checked_add(chunk.len())
            .ok_or(SyscallError::E2BIG)?;
        if new_len > max_len {
            return Err(SyscallError::E2BIG);
        }
        if chunk.is_empty() {
            return Ok(());
        }

        #[cfg(any(test, feature = "host_harness"))]
        {
            match &mut self.storage {
                ExecImageStorage::Heap(v) => {
                    v.try_reserve(chunk.len())
                        .map_err(|_| SyscallError::ENOMEM)?;
                    v.extend_from_slice(chunk);
                    Ok(())
                }
                ExecImageStorage::Paged { .. }
                | ExecImageStorage::SharedPaged(_)
                | ExecImageStorage::FileBacked { .. } => Err(SyscallError::ENOMEM),
            }
        }

        #[cfg(not(any(test, feature = "host_harness")))]
        {
            if matches!(self.storage, ExecImageStorage::Heap(_))
                && new_len <= EXEC_IMAGE_HEAP_FAST_BYTES
            {
                if let ExecImageStorage::Heap(v) = &mut self.storage {
                    v.try_reserve(chunk.len())
                        .map_err(|_| SyscallError::ENOMEM)?;
                    v.extend_from_slice(chunk);
                    return Ok(());
                }
            }

            if let ExecImageStorage::Heap(v) = &mut self.storage {
                let mut paged = Self {
                    storage: ExecImageStorage::Paged {
                        frames: Vec::new(),
                        len: 0,
                    },
                    setid: self.setid,
                };
                if !v.is_empty() {
                    paged.append_to_paged(v)?;
                }
                *self = paged;
            }
            self.append_to_paged(chunk)
        }
    }

    /// Construct an `ExecImage` of exact size `len` by pulling chunks from
    /// `fill_chunk(offset, dst)`. Spills directly to physical frames above
    /// `EXEC_IMAGE_HEAP_FAST_BYTES` so large `spawn_image` calls never touch the
    /// 2 MiB kernel heap for payload bytes.
    pub fn try_from_reader<F>(
        len: usize,
        max_len: usize,
        mut fill_chunk: F,
    ) -> Result<Self, SyscallError>
    where
        F: FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
    {
        if len > max_len {
            return Err(SyscallError::E2BIG);
        }
        if len == 0 {
            return Ok(Self::new());
        }

        #[cfg(not(any(test, feature = "host_harness")))]
        if len > EXEC_IMAGE_HEAP_FAST_BYTES {
            let needed_frames = (len + PAGE_SIZE - 1) / PAGE_SIZE;
            let mut img = Self {
                storage: ExecImageStorage::Paged {
                    frames: Vec::new(),
                    len: 0,
                },
                setid: ExecSetid::default(),
            };
            img.reserve_paged_frames(needed_frames)?;
            if let ExecImageStorage::Paged {
                ref frames,
                len: ref mut img_len,
            } = img.storage
            {
                for (page_idx, frame) in frames.iter().enumerate() {
                    let off = page_idx * PAGE_SIZE;
                    let chunk_len = cmp::min(PAGE_SIZE, len - off);
                    // SAFETY: frame is freshly allocated and exclusively owned by `img`.
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            phys_to_virt(frame.start_address()).as_mut_ptr::<u8>(),
                            chunk_len,
                        )
                    };
                    fill_chunk(off, dst)?;
                    *img_len = off + chunk_len;
                }
            }
            return Ok(img);
        }

        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| SyscallError::ENOMEM)?;
        buf.resize(len, 0);
        fill_chunk(0, &mut buf)?;
        Ok(Self::from_vec(buf))
    }

    #[cfg(not(any(test, feature = "host_harness")))]
    fn reserve_paged_frames(&mut self, needed_frames: usize) -> Result<(), SyscallError> {
        let ExecImageStorage::Paged { frames, .. } = &mut self.storage else {
            return Err(SyscallError::EINVAL);
        };
        if frames.len() >= needed_frames {
            return Ok(());
        }
        frames
            .try_reserve(needed_frames - frames.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut batch = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 32];
        while frames.len() < needed_frames {
            let want = cmp::min(batch.len(), needed_frames - frames.len());
            let got = mm::buddy_allocator::alloc_physical_pages_batch(&mut batch[..want]);
            if got == 0 {
                return Err(SyscallError::ENOMEM);
            }
            frames.extend_from_slice(&batch[..got]);
        }
        Ok(())
    }

    #[cfg(not(any(test, feature = "host_harness")))]
    fn append_to_paged(&mut self, chunk: &[u8]) -> Result<(), SyscallError> {
        let cur_len = self.len();
        let new_len = cur_len
            .checked_add(chunk.len())
            .ok_or(SyscallError::E2BIG)?;
        let needed_frames = (new_len + PAGE_SIZE - 1) / PAGE_SIZE;
        self.reserve_paged_frames(needed_frames)?;
        if let ExecImageStorage::Paged { frames, len } = &mut self.storage {
            let mut pos = *len;
            let mut written = 0usize;
            while written < chunk.len() {
                let page_idx = pos / PAGE_SIZE;
                let page_off = pos % PAGE_SIZE;
                let copy_len = cmp::min(PAGE_SIZE - page_off, chunk.len() - written);
                let frame = frames[page_idx];
                // SAFETY: `frame` is owned by `self` and `page_off + copy_len <= PAGE_SIZE`.
                unsafe {
                    let dst = phys_to_virt(frame.start_address())
                        .as_mut_ptr::<u8>()
                        .add(page_off);
                    ptr::copy_nonoverlapping(chunk.as_ptr().add(written), dst, copy_len);
                }
                pos += copy_len;
                written += copy_len;
            }
            *len = new_len;
        }
        Ok(())
    }
}

impl Drop for ExecImage {
    fn drop(&mut self) {
        if let ExecImageStorage::Paged { frames, .. } = &mut self.storage {
            #[cfg(not(any(test, feature = "host_harness")))]
            if !frames.is_empty() {
                mm::buddy_allocator::free_physical_pages_batch(frames);
            }
            frames.clear();
        }
    }
}

/// Abstract read-only view over an ELF image (contiguous slice or frame-backed `ExecImage`).
trait ElfImageSource {
    fn len(&self) -> usize;
    fn read_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ElfLoadError>;
    /// Optional raw base address alignment check for contiguous byte slices (R172-02 parity).
    fn base_align_mod8(&self) -> usize {
        0
    }
    /// Optional zero-copy physical frame borrow for immutable page-cached RO ELF pages.
    fn borrow_shared_page_frame(&self, _offset: usize) -> Option<PhysFrame<Size4KiB>> {
        None
    }
    /// Optional live file backing for demand-paged ELF `PT_LOAD` segments.
    fn demand_file_backing(&self) -> Option<&Arc<dyn crate::process::MmapFileBacking>> {
        None
    }
}

impl ElfImageSource for [u8] {
    #[inline]
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }

    #[inline]
    fn read_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ElfLoadError> {
        let end = offset
            .checked_add(dst.len())
            .ok_or(ElfLoadError::OutOfBounds)?;
        let src = self.get(offset..end).ok_or(ElfLoadError::OutOfBounds)?;
        dst.copy_from_slice(src);
        Ok(())
    }

    #[inline]
    fn base_align_mod8(&self) -> usize {
        (self.as_ptr() as usize) & 7
    }
}

impl ElfImageSource for ExecImage {
    #[inline]
    fn len(&self) -> usize {
        ExecImage::len(self)
    }

    #[inline]
    fn read_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ElfLoadError> {
        ExecImage::read_at(self, offset, dst)
    }

    #[inline]
    fn borrow_shared_page_frame(&self, offset: usize) -> Option<PhysFrame<Size4KiB>> {
        ExecImage::borrow_shared_page_frame(self, offset)
    }

    #[inline]
    fn demand_file_backing(&self) -> Option<&Arc<dyn crate::process::MmapFileBacking>> {
        match &self.storage {
            ExecImageStorage::FileBacked { backing, .. } => Some(backing),
            _ => None,
        }
    }
}

/// Parsed fields of an ELF64 executable or shared-object header.
#[derive(Debug, Clone, Copy)]
struct Elf64Header {
    e_type: u16,
    entry: u64,
    phoff: u64,
    phentsize: u16,
    phnum: u16,
}

/// Compute load bias for an `ET_EXEC` or `ET_DYN` ELF image.
#[inline]
pub const fn compute_load_bias(e_type: u16, is_interp: bool) -> usize {
    match e_type {
        ELF64_ET_DYN => {
            if is_interp {
                INTERP_LOAD_BASE
            } else {
                PIE_LOAD_BASE
            }
        }
        _ => 0,
    }
}

/// Parsed fields of an ELF64 program header entry.
#[derive(Debug, Clone, Copy)]
struct Elf64Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

impl Elf64Phdr {
    #[inline]
    const fn is_write(self) -> bool {
        (self.p_flags & ELF64_PF_W) != 0
    }

    #[inline]
    const fn is_execute(self) -> bool {
        (self.p_flags & ELF64_PF_X) != 0
    }
}

fn parse_and_validate_elf64_header<S: ElfImageSource + ?Sized>(
    source: &S,
) -> Result<Elf64Header, ElfLoadError> {
    let mut hdr = [0u8; ELF64_EHDR_SIZE];
    source
        .read_at(0, &mut hdr)
        .map_err(|_| ElfLoadError::InvalidMagic)?;

    if hdr[0..4] != [0x7F, b'E', b'L', b'F'] {
        return Err(ElfLoadError::InvalidMagic);
    }
    if hdr[4] != ELF64_CLASS_64 {
        return Err(ElfLoadError::UnsupportedClass);
    }
    if hdr[5] != ELF64_DATA_LSB {
        return Err(ElfLoadError::NotLittleEndian);
    }
    if hdr[6] != 1
        || hdr[20..24] != 1u32.to_le_bytes()
        || u16::from_le_bytes([hdr[52], hdr[53]]) as usize != ELF64_EHDR_SIZE
    {
        return Err(ElfLoadError::InvalidSegment);
    }

    let e_type = u16::from_le_bytes([hdr[16], hdr[17]]);
    let e_machine = u16::from_le_bytes([hdr[18], hdr[19]]);
    if e_machine != ELF64_EM_X86_64 {
        return Err(ElfLoadError::UnsupportedMachine);
    }
    if e_type != ELF64_ET_EXEC && e_type != ELF64_ET_DYN {
        return Err(ElfLoadError::UnsupportedType);
    }

    let entry = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let phoff = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    let phentsize = u16::from_le_bytes([hdr[54], hdr[55]]);
    let phnum = u16::from_le_bytes([hdr[56], hdr[57]]);

    // Bound and 8-byte align the program-header table before
    // iterating program headers.
    if phnum != 0 {
        if phoff < ELF64_EHDR_SIZE as u64 || phentsize as usize != ELF64_PHDR_SIZE {
            return Err(ElfLoadError::OutOfBounds);
        }
        let table_bytes = (phnum as u64)
            .checked_mul(ELF64_PHDR_SIZE as u64)
            .ok_or(ElfLoadError::OutOfBounds)?;
        if table_bytes > MAX_ELF_PHDR_TABLE_BYTES as u64 {
            return Err(ElfLoadError::TooManySegments);
        }
        let table_end = phoff
            .checked_add(table_bytes)
            .ok_or(ElfLoadError::OutOfBounds)?;
        if table_end > source.len() as u64 {
            return Err(ElfLoadError::OutOfBounds);
        }
        if ((source.base_align_mod8()).wrapping_add(phoff as usize)) & 7 != 0 {
            return Err(ElfLoadError::OutOfBounds);
        }
    }

    Ok(Elf64Header {
        e_type,
        entry,
        phoff,
        phentsize,
        phnum,
    })
}

/// Extract the `PT_INTERP` interpreter path from an [`ExecImage`], if present.
pub fn parse_elf_interp(image: &ExecImage) -> Result<Option<alloc::string::String>, ElfLoadError> {
    parse_elf_interp_source(image)
}

/// Pure, source-generic `PT_INTERP` extractor (internal + host tests).
fn parse_elf_interp_source<S: ElfImageSource + ?Sized>(
    source: &S,
) -> Result<Option<alloc::string::String>, ElfLoadError> {
    let hdr = parse_and_validate_elf64_header(source)?;
    let phdrs = Elf64PhdrTable::read_from_source(source, &hdr)?;
    interp_from_phdrs(source, &phdrs)
}

fn interp_from_phdrs<S: ElfImageSource + ?Sized>(
    source: &S,
    phdrs: &Elf64PhdrTable,
) -> Result<Option<alloc::string::String>, ElfLoadError> {
    let mut found: Option<Elf64Phdr> = None;
    for ph in phdrs.iter() {
        if ph.p_type == ELF64_PT_INTERP {
            if found.is_some() {
                return Err(ElfLoadError::InvalidSegment);
            }
            found = Some(ph);
        }
    }
    let Some(ph) = found else {
        return Ok(None);
    };
    if ph.p_filesz == 0 || ph.p_filesz > MAX_ELF_INTERP_PATH_LEN as u64 {
        return Err(ElfLoadError::OutOfBounds);
    }
    let off = usize::try_from(ph.p_offset).map_err(|_| ElfLoadError::OutOfBounds)?;
    let len = ph.p_filesz as usize;
    let mut raw = [0u8; MAX_ELF_INTERP_PATH_LEN];
    source.read_at(off, &mut raw[..len])?;
    // Require exactly one trailing NUL, including for a file-backed image.
    let trimmed = raw[..len]
        .strip_suffix(&[0])
        .ok_or(ElfLoadError::InvalidSegment)?;
    if trimmed.is_empty() || trimmed.contains(&0) {
        return Err(ElfLoadError::InvalidSegment);
    }
    let s = core::str::from_utf8(trimmed).map_err(|_| ElfLoadError::InvalidSegment)?;
    let mut out = alloc::string::String::new();
    out.try_reserve_exact(s.len())
        .map_err(|_| ElfLoadError::OutOfMemory)?;
    out.push_str(s);
    Ok(Some(out))
}

/// Fallibly admitted, single-read copy of an ELF64 program-header table
/// (bounded to `<= MAX_ELF_PHDR_TABLE_BYTES` = 64 KiB) so validation,
/// `PT_INTERP` extraction, `AT_PHDR` resolution, and segment loading never
/// re-read individual 56-byte entries from the backing file (#443).
struct Elf64PhdrTable {
    raw: mm::AdmittedVec<u8>,
    count: usize,
}

impl Elf64PhdrTable {
    fn read_from_source<S: ElfImageSource + ?Sized>(
        source: &S,
        hdr: &Elf64Header,
    ) -> Result<Self, ElfLoadError> {
        let count = hdr.phnum as usize;
        if count == 0 {
            return Ok(Self {
                raw: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                count: 0,
            });
        }
        let table_bytes = count
            .checked_mul(ELF64_PHDR_SIZE)
            .ok_or(ElfLoadError::OutOfBounds)?;
        if table_bytes > MAX_ELF_PHDR_TABLE_BYTES {
            return Err(ElfLoadError::TooManySegments);
        }
        let phoff = usize::try_from(hdr.phoff).map_err(|_| ElfLoadError::OutOfBounds)?;
        let mut raw = mm::AdmittedVec::try_zeroed(mm::HeapClass::CoreProcess, table_bytes)
            .map_err(|_| ElfLoadError::OutOfMemory)?;
        source.read_at(phoff, raw.as_mut_slice())?;
        Ok(Self { raw, count })
    }

    #[inline]
    fn get(&self, index: usize) -> Elf64Phdr {
        let off = index * ELF64_PHDR_SIZE;
        let raw = &self.raw.as_slice()[off..off + ELF64_PHDR_SIZE];
        Elf64Phdr {
            p_type: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            p_flags: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            p_offset: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            p_vaddr: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
            p_filesz: u64::from_le_bytes([
                raw[32], raw[33], raw[34], raw[35], raw[36], raw[37], raw[38], raw[39],
            ]),
            p_memsz: u64::from_le_bytes([
                raw[40], raw[41], raw[42], raw[43], raw[44], raw[45], raw[46], raw[47],
            ]),
            p_align: u64::from_le_bytes([
                raw[48], raw[49], raw[50], raw[51], raw[52], raw[53], raw[54], raw[55],
            ]),
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = Elf64Phdr> + '_ {
        (0..self.count).map(|idx| self.get(idx))
    }
}

/// Pure segment-budget policy helper for eagerly-loaded segments
/// (unit-testable on host without page tables).
#[inline]
pub(crate) fn check_segment_page_budget(
    segment_pages: usize,
    accumulated_pages: usize,
) -> Result<usize, ElfLoadError> {
    if segment_pages > MAX_ELF_SEGMENT_PAGES {
        return Err(ElfLoadError::SegmentOutOfRange);
    }
    let next_total = accumulated_pages
        .checked_add(segment_pages)
        .ok_or(ElfLoadError::SegmentOutOfRange)?;
    if next_total > MAX_ELF_TOTAL_PAGES {
        return Err(ElfLoadError::SegmentOutOfRange);
    }
    Ok(next_total)
}

/// Pure segment-budget policy helper for demand-paged ELF segments (both
/// file-backed demand segments and anonymous demand-zero BSS tails;
/// unit-testable on host without page tables).
#[inline]
pub(crate) fn check_demand_segment_page_budget(
    segment_pages: usize,
    accumulated_demand_pages: usize,
) -> Result<usize, ElfLoadError> {
    if segment_pages > MAX_DEMAND_ELF_SEGMENT_PAGES {
        return Err(ElfLoadError::SegmentOutOfRange);
    }
    let next_total = accumulated_demand_pages
        .checked_add(segment_pages)
        .ok_or(ElfLoadError::SegmentOutOfRange)?;
    if next_total > MAX_DEMAND_ELF_TOTAL_PAGES {
        return Err(ElfLoadError::SegmentOutOfRange);
    }
    Ok(next_total)
}

/// ELF 加载错误
#[derive(Debug, Clone, Copy)]
pub enum ElfLoadError {
    /// ELF 魔数无效
    InvalidMagic,
    /// 不支持的 ELF 类型（非 64 位）
    UnsupportedClass,
    /// 不支持的机器架构（非 x86_64）
    UnsupportedMachine,
    /// 不支持的文件类型（非可执行文件）
    UnsupportedType,
    /// 非小端格式
    NotLittleEndian,
    /// 段地址超出允许范围
    SegmentOutOfRange,
    /// 同时可写可执行的段被拒绝（W^X 安全策略）
    WritableExecutableSegment,
    /// 段与栈区域重叠
    OverlapWithStack,
    /// 页映射失败
    MapFailed,
    /// 段数据越界
    OutOfBounds,
    /// 物理内存不足
    OutOfMemory,
    /// Cgroup memory limit exceeded
    CgroupLimitExceeded,
    /// Too many PT_LOAD segments (DoS prevention)
    TooManySegments,
    /// PT_LOAD segments have overlapping virtual address ranges
    OverlappingSegments,
    /// Segment vaddr+memsz arithmetic overflow
    InvalidSegment,
}

/// ELF 加载结果
pub struct ElfLoadResult {
    /// 主程序入口点地址（写入 auxv `AT_ENTRY`，PIE 已含 `PIE_LOAD_BASE` 偏移）
    pub entry: u64,
    /// 动态链接器 (`PT_INTERP`) 入口点地址；存在时作为 Ring-3 初始 `RIP`
    pub interp_entry: Option<u64>,
    /// 动态链接器装载基址（写入 auxv `AT_BASE`；静态可执行文件为 `0`）
    pub interp_base: u64,
    /// 用户栈初始写入上界（16B 对齐，N3.4 栈 ASLR 随机化后 `<= USER_STACK_TOP - 16`）
    pub user_stack_top: u64,
    /// 当前进程页对齐的用户栈逻辑上界（`<= USER_STACK_TOP`，供 `RLIMIT_STACK` 按需扩展计算）
    pub stack_top: u64,
    /// 当前进程启动时 eager 映射的用户栈最低 VA（初始化 `MmState::stack_floor_committed`）
    pub stack_floor: u64,
    /// 只读 `vvar` 时钟共享页用户 VA（`vdso_va - 0x1000`）
    pub vvar_va: usize,
    /// 只读可执行 vDSO ELF 用户 VA（写入 auxv `AT_SYSINFO_EHDR`）
    pub vdso_va: usize,
    /// 堆起始地址（主程序 BSS 末尾，页对齐 — 永远不取自解释器段）
    ///
    /// 这是 brk(0) 的初始返回值，也是 brk_start 的初始值。
    /// 计算为主程序所有 PT_LOAD 段中 (vaddr + memsz) 的最大值，向上对齐到页边界。
    pub brk_start: usize,
    /// Total bytes charged to the process's cgroup during ELF
    /// loading (main + interp segments + stack, page-aligned).
    pub charged_bytes: u64,
    /// Intermediate PT/PD/PDPT frame identities built for this AS.
    pub pt_frames: Vec<PhysFrame<Size4KiB>>,
    /// M0 #1 (auxv): user-space virtual address of the `Elf64_Phdr` array (AT_PHDR).
    pub phdr: u64,
    /// M0 #1 (auxv): `e_phentsize` (AT_PHENT) — size of one program-header entry.
    pub phent: u16,
    /// M0 #1 (auxv): `e_phnum` (AT_PHNUM) — number of program-header entries.
    pub phnum: u16,
    /// Page-aligned `[page_base, page_end)` spans of all loaded `PT_LOAD`
    /// segments (main + interpreter) so `sys_mprotect` can enforce `PT_GNU_RELRO`.
    pub loaded_segments: Vec<(usize, usize)>,
    /// File-backed segments and anonymous BSS tails to install into
    /// `MmState::elf_demand_segments`.
    pub demand_segments: Vec<DemandElfSegment>,
}

impl ElfLoadResult {
    /// Initial Ring-3 instruction pointer (`PT_INTERP` entry when dynamically
    /// linked, otherwise main executable `AT_ENTRY`).
    #[inline]
    pub const fn initial_rip(&self) -> u64 {
        match self.interp_entry {
            Some(rip) => rip,
            None => self.entry,
        }
    }

    /// Total unfaulted 4 KiB page count covered by `demand_segments` (file-backed
    /// demand ELF segments and demand-zero anonymous BSS tails).
    #[inline]
    pub fn demand_virtual_pages(&self) -> u32 {
        self.demand_segments.iter().fold(0u32, |acc, seg| {
            let pages = seg.page_end.saturating_sub(seg.page_base) / PAGE_SIZE;
            acc.saturating_add(u32::try_from(pages).unwrap_or(u32::MAX))
        })
    }
}

// Boot image accounting installs only loaded_segments. Only execve commits
// demand_segments to the new MmState, for both the main image and interpreter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BssMode {
    Eager,
    DemandZero,
}

const BOOT_BSS_MODE: BssMode = BssMode::Eager;
const EXECVE_BSS_MODE: BssMode = BssMode::DemandZero;

/// 为当前进程地址空间加载 ELF 映像
pub fn load_elf(image: &[u8], cgroup_id: cgroup::CgroupId) -> Result<ElfLoadResult, ElfLoadError> {
    load_elf_source_with_interp(
        image,
        None::<&[u8]>,
        cgroup_id,
        USER_STACK_EAGER_SIZE,
        BOOT_BSS_MODE,
    )
}

/// Load an ELF64 executable from an [`ExecImage`] (either heap-backed or
/// physical-frame-backed up to `MAX_EXEC_IMAGE_BYTES` = 16 MiB).
pub fn load_elf_image(
    image: &ExecImage,
    cgroup_id: cgroup::CgroupId,
) -> Result<ElfLoadResult, ElfLoadError> {
    load_elf_source_with_interp(
        image,
        None::<&ExecImage>,
        cgroup_id,
        USER_STACK_EAGER_SIZE,
        BOOT_BSS_MODE,
    )
}

/// Load an ELF64 executable (`ET_EXEC` or `ET_DYN` PIE) together with an
/// optional `PT_INTERP` dynamic linker image into the current address space.
pub fn load_elf_image_with_interp(
    image: &ExecImage,
    interp: Option<&ExecImage>,
    cgroup_id: cgroup::CgroupId,
) -> Result<ElfLoadResult, ElfLoadError> {
    load_elf_source_with_interp(
        image,
        interp,
        cgroup_id,
        USER_STACK_EAGER_SIZE,
        BOOT_BSS_MODE,
    )
}

/// N4: Load an ELF64 executable with optional `PT_INTERP` while sizing the
/// initial eager stack mapping to cover at least `min_initial_stack_bytes`
/// (floored at `USER_STACK_EAGER_SIZE`), so large `argv`/`envp` invocations fit.
pub fn load_elf_image_with_interp_and_stack_bytes(
    image: &ExecImage,
    interp: Option<&ExecImage>,
    cgroup_id: cgroup::CgroupId,
    min_initial_stack_bytes: usize,
) -> Result<ElfLoadResult, ElfLoadError> {
    load_elf_source_with_interp(
        image,
        interp,
        cgroup_id,
        min_initial_stack_bytes,
        EXECVE_BSS_MODE,
    )
}

fn compute_randomized_load_bias(e_type: u16, is_interp: bool) -> usize {
    if e_type != ELF64_ET_DYN {
        return 0;
    }
    if is_interp {
        security::randomized_interp_base(INTERP_LOAD_BASE)
    } else {
        security::randomized_pie_base(PIE_LOAD_BASE)
    }
}

/// Keep only the validated load headers. In particular, a file-backed image
/// is never asked for a fresh program-header table after the point of no return.
struct ImagePlan {
    header: Elf64Header,
    loads: mm::AdmittedVec<Elf64Phdr>,
    bias: usize,
    entry: u64,
    highest_end: usize,
    phdr_va: u64,
}

#[derive(Default)]
struct LoadLayout {
    ranges: Vec<(usize, usize)>,
    eager_pages: usize,
    demand_pages: usize,
}

/// Both images share the same address space and page budgets. Their load
/// biases are chosen once and travel with the snapshot across exec handoff.
pub(crate) struct ElfLoadPlan {
    main: ImagePlan,
    interp: Option<ImagePlan>,
    loaded_segments: Vec<(usize, usize)>,
    bss_mode: BssMode,
}

#[cfg(test)]
impl ElfLoadPlan {
    pub(crate) fn empty_for_test() -> Self {
        Self {
            main: ImagePlan {
                header: Elf64Header {
                    e_type: ELF64_ET_EXEC,
                    entry: 0,
                    phoff: 0,
                    phentsize: 0,
                    phnum: 0,
                },
                loads: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                bias: 0,
                entry: 0,
                highest_end: 0,
                phdr_va: 0,
            },
            interp: None,
            loaded_segments: Vec::new(),
            bss_mode: EXECVE_BSS_MODE,
        }
    }
}

fn validate_elf_source<S: ElfImageSource + ?Sized>(
    source: &S,
    is_interp: bool,
    choose_bias: fn(u16, bool) -> usize,
    bss_mode: BssMode,
    layout: &mut LoadLayout,
) -> Result<(ImagePlan, Option<alloc::string::String>), ElfLoadError> {
    let header = parse_and_validate_elf64_header(source)?;
    let phdrs = Elf64PhdrTable::read_from_source(source, &header)?;
    if is_interp && phdrs.iter().any(|ph| ph.p_type == ELF64_PT_INTERP) {
        return Err(ElfLoadError::InvalidSegment);
    }
    let bias = choose_bias(header.e_type, is_interp);
    let entry = (bias as u64)
        .checked_add(header.entry)
        .ok_or(ElfLoadError::SegmentOutOfRange)?;
    let mode = if source.demand_file_backing().is_some() {
        SegmentMode::File
    } else {
        SegmentMode::Memory(bss_mode)
    };
    let mut loads = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
    let mut highest_end = 0;
    let mut executable_entry = false;
    for (index, ph) in phdrs
        .iter()
        .filter(|ph| ph.p_type == ELF64_PT_LOAD)
        .enumerate()
    {
        if index >= MAX_ELF_LOAD_SEGMENTS {
            return Err(ElfLoadError::TooManySegments);
        }
        let segment = plan_segment(
            source,
            &ph,
            bias,
            layout.eager_pages,
            layout.demand_pages,
            mode,
        )?;
        if segment.segment_pages == 0 {
            continue;
        }
        let start = segment.page_base;
        let end = start + segment.segment_pages * PAGE_SIZE;
        if layout.ranges.iter().any(|&(lo, hi)| start < hi && lo < end) {
            return Err(ElfLoadError::OverlappingSegments);
        }
        layout
            .ranges
            .try_reserve(1)
            .map_err(|_| ElfLoadError::OutOfMemory)?;
        layout.ranges.push((start, end));
        match mode {
            SegmentMode::File => layout.demand_pages += segment.segment_pages,
            SegmentMode::Memory(_) => {
                layout.eager_pages += segment.segment_pages;
                layout.demand_pages += segment.demand_bss_pages;
            }
        }
        // Entry containment is byte-granular and local to this image. Neither
        // page padding nor the other image's executable ranges qualify.
        let vaddr = start + segment.page_offset;
        let mem_end = vaddr + ph.p_memsz as usize;
        executable_entry |= ph.is_execute() && (vaddr as u64..mem_end as u64).contains(&entry);
        highest_end = highest_end.max(mem_end);
        loads.try_push(ph).map_err(|_| ElfLoadError::OutOfMemory)?;
    }
    if !executable_entry {
        return Err(ElfLoadError::SegmentOutOfRange);
    }
    let phdr_va = compute_phdr_va_from_phdrs(&phdrs, &header, bias as u64);
    let path = interp_from_phdrs(source, &phdrs)?;
    Ok((
        ImagePlan {
            header,
            loads,
            bias,
            entry,
            highest_end,
            phdr_va,
        },
        path,
    ))
}

fn exec_format_error(error: ElfLoadError) -> SyscallError {
    match error {
        ElfLoadError::OutOfMemory | ElfLoadError::CgroupLimitExceeded => SyscallError::ENOMEM,
        _ => SyscallError::ENOEXEC,
    }
}

/// The resolver does the VFS and LSM work in the original caller. No
/// address-space or thread-group operation occurs until both plans succeed.
pub(crate) fn prepare_exec_source(
    image: &ExecImage,
    resolve: impl FnOnce(&str) -> Result<ExecImage, SyscallError>,
) -> Result<(ElfLoadPlan, Option<ExecImage>), SyscallError> {
    let mut layout = LoadLayout::default();
    let (main, path) = validate_elf_source(
        image,
        false,
        compute_randomized_load_bias,
        EXECVE_BSS_MODE,
        &mut layout,
    )
    .map_err(exec_format_error)?;
    let interp_image = path.as_deref().map(resolve).transpose()?;
    let plan = finish_load_plan(main, interp_image.as_ref(), layout, EXECVE_BSS_MODE)
        .map_err(exec_format_error)?;
    Ok((plan, interp_image))
}

fn finish_load_plan<S: ElfImageSource + ?Sized>(
    main: ImagePlan,
    interp: Option<&S>,
    mut layout: LoadLayout,
    bss_mode: BssMode,
) -> Result<ElfLoadPlan, ElfLoadError> {
    let interp = interp
        .map(|image| {
            validate_elf_source(
                image,
                true,
                compute_randomized_load_bias,
                bss_mode,
                &mut layout,
            )
            .map(|(plan, _)| plan)
        })
        .transpose()?;
    Ok(ElfLoadPlan {
        main,
        interp,
        loaded_segments: layout.ranges,
        bss_mode,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_single_elf_segments<S: ElfImageSource + ?Sized>(
    source: &S,
    plan: &ImagePlan,
    bss_mode: BssMode,
    eager_segment_pages: &mut usize,
    demand_segment_pages: &mut usize,
    all_mappings: &mut Vec<MappedRange>,
    demand_segments: &mut Vec<DemandElfSegment>,
    pt_frames_acc: &mut Vec<PhysFrame<Size4KiB>>,
    cgroup_id: cgroup::CgroupId,
) -> Result<u64, ElfLoadError> {
    let mut charged_bytes = 0u64;
    for ph in plan.loads.iter() {
        if let Some(backing) = source.demand_file_backing() {
            let seg_pages = register_demand_segment(
                source,
                backing,
                ph,
                plan.bias,
                *demand_segment_pages,
                demand_segments,
            )?;
            *demand_segment_pages += seg_pages;
        } else {
            let (seg_charged, seg_pages, bss_demand_pages, seg_pt) = load_segment_tracked(
                source,
                ph,
                plan.bias,
                *eager_segment_pages,
                *demand_segment_pages,
                match bss_mode {
                    BssMode::DemandZero => Some(demand_segments),
                    BssMode::Eager => None,
                },
                all_mappings,
                cgroup_id,
            )?;
            *eager_segment_pages += seg_pages;
            *demand_segment_pages += bss_demand_pages;
            charged_bytes = charged_bytes.saturating_add(seg_charged);
            pt_frames_acc
                .try_reserve(seg_pt.len())
                .map_err(|_| ElfLoadError::OutOfMemory)?;
            pt_frames_acc.extend(seg_pt);
        }
    }
    Ok(charged_bytes)
}

fn load_elf_source_with_interp<S1: ElfImageSource + ?Sized, S2: ElfImageSource + ?Sized>(
    source: &S1,
    interp: Option<&S2>,
    cgroup_id: cgroup::CgroupId,
    min_initial_stack_bytes: usize,
    bss_mode: BssMode,
) -> Result<ElfLoadResult, ElfLoadError> {
    let mut layout = LoadLayout::default();
    let (main, _) = validate_elf_source(
        source,
        false,
        compute_randomized_load_bias,
        bss_mode,
        &mut layout,
    )?;
    let plan = finish_load_plan(main, interp, layout, bss_mode)?;
    load_prepared_sources(source, interp, plan, cgroup_id, min_initial_stack_bytes)
}

pub(crate) fn load_prepared_exec(
    image: &ExecImage,
    interp: Option<&ExecImage>,
    plan: ElfLoadPlan,
    cgroup_id: cgroup::CgroupId,
    min_initial_stack_bytes: usize,
) -> Result<ElfLoadResult, ElfLoadError> {
    if interp.is_some() != plan.interp.is_some() {
        return Err(ElfLoadError::InvalidSegment);
    }
    load_prepared_sources(image, interp, plan, cgroup_id, min_initial_stack_bytes)
}

fn load_prepared_sources<S1: ElfImageSource + ?Sized, S2: ElfImageSource + ?Sized>(
    source: &S1,
    interp: Option<&S2>,
    plan: ElfLoadPlan,
    cgroup_id: cgroup::CgroupId,
    min_initial_stack_bytes: usize,
) -> Result<ElfLoadResult, ElfLoadError> {
    let ElfLoadPlan {
        main,
        interp: interp_plan,
        loaded_segments,
        bss_mode,
    } = plan;
    let mut all_mappings: Vec<MappedRange> = Vec::new();
    let mut demand_segments: Vec<DemandElfSegment> = Vec::new();
    let mut pt_frames_acc: Vec<PhysFrame<Size4KiB>> = Vec::new();
    let mut eager_segment_pages: usize = 0;
    let mut demand_segment_pages: usize = 0;
    let main_hdr = main.header;
    let main_entry = main.entry;
    let main_phdr_va = main.phdr_va;
    let main_highest_end = main.highest_end;
    let mut charged_bytes = match load_single_elf_segments(
        source,
        &main,
        bss_mode,
        &mut eager_segment_pages,
        &mut demand_segment_pages,
        &mut all_mappings,
        &mut demand_segments,
        &mut pt_frames_acc,
        cgroup_id,
    ) {
        Ok(v) => v,
        Err(e) => {
            rollback_all_mappings(&mut all_mappings, cgroup_id);
            return Err(e);
        }
    };

    let (interp_entry, interp_base) = if let Some((interp_src, plan)) = interp.zip(interp_plan) {
        let charge = match load_single_elf_segments(
            interp_src,
            &plan,
            bss_mode,
            &mut eager_segment_pages,
            &mut demand_segment_pages,
            &mut all_mappings,
            &mut demand_segments,
            &mut pt_frames_acc,
            cgroup_id,
        ) {
            Ok(v) => v,
            Err(e) => {
                rollback_all_mappings(&mut all_mappings, cgroup_id);
                return Err(e);
            }
        };
        charged_bytes = charged_bytes.saturating_add(charge);
        (Some(plan.entry), plan.bias as u64)
    } else {
        (None, 0)
    };

    let effective_stack_top = security::randomized_user_stack_top(USER_STACK_TOP);
    let (stack_charged, stack_pt, stack_floor, stack_top_aligned, initial_rsp) =
        match allocate_user_stack_tracked(
            effective_stack_top,
            min_initial_stack_bytes,
            &mut all_mappings,
            cgroup_id,
        ) {
            Ok(v) => v,
            Err(e) => {
                rollback_all_mappings(&mut all_mappings, cgroup_id);
                return Err(e);
            }
        };
    charged_bytes = charged_bytes.saturating_add(stack_charged);
    if pt_frames_acc.try_reserve(stack_pt.len()).is_err() {
        rollback_all_mappings(&mut all_mappings, cgroup_id);
        return Err(ElfLoadError::OutOfMemory);
    }
    pt_frames_acc.extend(stack_pt);

    // brk_start is ALWAYS derived from the main executable's highest PT_LOAD
    // segment, never from the dynamic linker loaded at INTERP_LOAD_BASE.
    let brk_start = (main_highest_end + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let reserved_floor = user_mapping_reserved_window().0;
    if brk_start > reserved_floor {
        klog!(
            Debug,
            "ELF loader: brk_start 0x{:x} overlaps reserved vDSO/stack window at 0x{:x}",
            brk_start,
            reserved_floor
        );
        rollback_all_mappings(&mut all_mappings, cgroup_id);
        return Err(ElfLoadError::OverlapWithStack);
    }

    // Reserve space for up to 4 intermediate PT frames, then map the
    // randomized read-only [vvar, vdso] pair as the final fallible step.
    if pt_frames_acc.try_reserve(4).is_err() {
        rollback_all_mappings(&mut all_mappings, cgroup_id);
        return Err(ElfLoadError::OutOfMemory);
    }
    let (vdso_win_start, vdso_win_end) = vdso_reserved_window();
    let vvar_va = security::randomized_vdso_vvar_base(vdso_win_start, vdso_win_end);
    let vdso_va = vvar_va + PAGE_SIZE;
    let vdso_pt = match crate::vdso::map_vdso_into_current_as(vvar_va, vdso_va) {
        Ok(frames) => frames,
        Err(_) => {
            rollback_all_mappings(&mut all_mappings, cgroup_id);
            return Err(ElfLoadError::MapFailed);
        }
    };
    pt_frames_acc.extend(vdso_pt);

    kprintln!(
        "ELF loaded: entry=0x{:x}, interp_entry={:?}, interp_base=0x{:x}, brk_start=0x{:x}",
        main_entry,
        interp_entry,
        interp_base,
        brk_start
    );

    let phdr = main_phdr_va;
    let phent = main_hdr.phentsize;
    let phnum = main_hdr.phnum;

    Ok(ElfLoadResult {
        entry: main_entry,
        interp_entry,
        interp_base,
        user_stack_top: initial_rsp,
        stack_top: stack_top_aligned,
        stack_floor,
        vvar_va,
        vdso_va,
        brk_start,
        charged_bytes,
        pt_frames: pt_frames_acc,
        phdr,
        phent,
        phnum,
        loaded_segments,
        demand_segments,
    })
}

/// M0 #1 (auxv): compute the user-space VA of the program-header table (AT_PHDR).
///
/// Returns `0` (the "omit AT_PHDR/AT_PHENT/AT_PHNUM" sentinel) whenever no *validated*
/// user-space mapping exists. The returned VA is ALWAYS a canonical user address whose
/// whole `[va, va + e_phentsize*e_phnum)` range is file-backed by a mapped `PT_LOAD`.
///
/// Step 1 — derive a candidate VA:
/// - **Tier 1** — an explicit `PT_PHDR` program header (its `p_vaddr`). `musl-gcc
///   -static` always emits `PT_PHDR`, so the M0 gate takes this path.
/// - **Tier 2** — the `PT_LOAD` whose FILE range *fully* contains the table
///   `[e_phoff, e_phoff + e_phnum*e_phentsize)`; then `va = p_vaddr + (e_phoff -
///   p_offset)`. The full-table coverage check (not just the start) avoids pointing at
///   unmapped/zero-filled bytes.
///
/// Step 2 — VALIDATE (Codex `019ee8d1` finding 2): a `PT_PHDR` `p_vaddr` is
/// attacker-controlled, so the candidate is accepted ONLY if its whole VA range lies
/// inside the file-backed VA range of some mapped `PT_LOAD` AND inside the user image
/// window `[USER_BASE, USER_STACK_TOP - USER_STACK_SIZE)`. Otherwise the triple is
/// omitted (return `0`) — a crafted ELF can never push a non-user/unmapped VA into
/// AT_PHDR. A well-formed static binary keeps its phdrs in the first `PT_LOAD`, so this
/// rejects only malformed images (musl then merely skips TLS-via-phdr).
///
/// PIE uses the same load bias as its validated `PT_LOAD` segments.
fn compute_phdr_va_from_phdrs(phdrs: &Elf64PhdrTable, hdr: &Elf64Header, load_bias: u64) -> u64 {
    let e_phoff = hdr.phoff;
    let table_bytes = match (hdr.phentsize as u64).checked_mul(hdr.phnum as u64) {
        Some(b) if b != 0 => b,
        _ => return 0,
    };

    let mut candidate: u64 = 0;
    for ph in phdrs.iter() {
        if ph.p_type == ELF64_PT_PHDR {
            candidate = match ph.p_vaddr.checked_add(load_bias) {
                Some(va) => va,
                None => return 0,
            };
            break;
        }
    }
    if candidate == 0 {
        if let Some(table_end) = e_phoff.checked_add(table_bytes) {
            for ph in phdrs.iter() {
                if ph.p_type != ELF64_PT_LOAD {
                    continue;
                }
                let seg_off = ph.p_offset;
                let seg_file_end = match seg_off.checked_add(ph.p_filesz) {
                    Some(e) => e,
                    None => continue,
                };
                if seg_off <= e_phoff && table_end <= seg_file_end {
                    candidate = ph
                        .p_vaddr
                        .checked_add(load_bias)
                        .and_then(|va| va.checked_add(e_phoff - seg_off))
                        .unwrap_or(0);
                    break;
                }
            }
        }
    }
    if candidate == 0 {
        return 0;
    }

    let cand_end = match candidate.checked_add(table_bytes) {
        Some(e) => e,
        None => return 0,
    };
    let user_floor = crate::usercopy::MMAP_MIN_ADDR as u64;
    let user_ceiling = user_mapping_reserved_window().0 as u64;
    if candidate < user_floor || cand_end > user_ceiling {
        return 0;
    }
    for ph in phdrs.iter() {
        if ph.p_type != ELF64_PT_LOAD {
            continue;
        }
        let Some(seg_va) = ph.p_vaddr.checked_add(load_bias) else {
            continue;
        };
        let seg_va_file_end = match seg_va.checked_add(ph.p_filesz) {
            Some(e) => e,
            None => continue,
        };
        if seg_va <= candidate && cand_end <= seg_va_file_end {
            return candidate;
        }
    }

    0
}

/// Pure, host-safe ELF pre-flight validation — the exact parse [`load_elf`] runs
/// on untrusted bytes BEFORE it maps anything, with NO page-table, frame-allocator,
/// or cgroup work.
pub fn validate_elf_image(image: &[u8]) -> Result<(), ElfLoadError> {
    validate_elf_source(
        image,
        false,
        compute_load_bias,
        EXECVE_BSS_MODE,
        &mut LoadLayout::default(),
    )
    .map(|_| ())
}

/// Pure pre-flight validation for an [`ExecImage`] (heap or frame-backed).
pub fn validate_exec_image(image: &ExecImage) -> Result<(), ElfLoadError> {
    validate_elf_source(
        image,
        false,
        compute_load_bias,
        EXECVE_BSS_MODE,
        &mut LoadLayout::default(),
    )
    .map(|_| ())
}

/// Z-10 / N2.1: Load a single `PT_LOAD` segment, zeroing and populating each
/// allocated frame directly before mapping so no per-page tracking vector is
/// allocated on the kernel heap.
/// Stack-local batch cache for pre-zeroed order-0 physical frames during ELF
/// segment and initial-stack loading.
///
/// Buddy Invariant S2 guarantees every order-0 frame returned by
/// `alloc_physical_pages_batch` is already 4 KiB zero-filled, eliminating both
/// per-page buddy lock acquisitions and redundant `memset(0, 4096)` on BSS and
/// initial stack pages. Unused spares return via `free_prezeroed_pages_batch`.
struct ElfDataFrameBatch {
    frames: [PhysFrame<Size4KiB>; 32],
    pos: usize,
    len: usize,
}

impl ElfDataFrameBatch {
    #[inline]
    fn new() -> Self {
        Self {
            frames: [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 32],
            pos: 0,
            len: 0,
        }
    }

    #[inline]
    fn pop_zeroed(&mut self, remaining_hint: usize) -> Option<PhysFrame<Size4KiB>> {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            if self.pos == self.len {
                let want = remaining_hint.clamp(1, self.frames.len());
                let got = mm::buddy_allocator::alloc_physical_pages_batch_best_effort(
                    &mut self.frames[..want],
                );
                if got == 0 {
                    return mm::buddy_allocator::alloc_physical_pages(1);
                }
                self.pos = 0;
                self.len = got;
            }
            let frame = self.frames[self.pos];
            self.pos += 1;
            Some(frame)
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            let _ = remaining_hint;
            let mut fallback = crate::syscall::RecordingFrameAllocator::new();
            let frame = fallback.allocate_data_frame()?;
            unsafe {
                let base = phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
                ptr::write_bytes(base, 0, PAGE_SIZE);
            }
            Some(frame)
        }
    }

    #[inline]
    fn free_data_frame(frame: PhysFrame<Size4KiB>) {
        #[cfg(not(any(test, feature = "host_harness")))]
        {
            mm::buddy_allocator::free_physical_pages_batch(&[frame]);
        }
        #[cfg(any(test, feature = "host_harness"))]
        {
            let mut fallback = crate::syscall::RecordingFrameAllocator::new();
            fallback.deallocate_frame(frame);
        }
    }
}

impl Drop for ElfDataFrameBatch {
    fn drop(&mut self) {
        #[cfg(not(any(test, feature = "host_harness")))]
        if self.pos < self.len {
            // SAFETY: unused spares from `alloc_physical_pages_batch` are
            // exclusively owned, unmapped, and still 100% zeroed (Invariant S2).
            unsafe {
                mm::buddy_allocator::free_prezeroed_pages_batch(&self.frames[self.pos..self.len]);
            }
            self.pos = self.len;
        }
    }
}

/// Validate a `PT_LOAD` segment and record it for demand-paged file-backed
/// loading (`execve` allocates zero physical data frames up front).
fn register_demand_segment<S: ElfImageSource + ?Sized>(
    source: &S,
    backing: &Arc<dyn crate::process::MmapFileBacking>,
    ph: &Elf64Phdr,
    load_bias: usize,
    accumulated_pages: usize,
    demand_segments: &mut Vec<DemandElfSegment>,
) -> Result<usize, ElfLoadError> {
    let plan = plan_segment(
        source,
        ph,
        load_bias,
        0,
        accumulated_pages,
        SegmentMode::File,
    )?;
    let page_count = plan.segment_pages;
    if page_count == 0 {
        return Ok(0);
    }
    let page_base = plan.page_base;
    let page_end = page_base + page_count * PAGE_SIZE;
    let vaddr = page_base + plan.page_offset;
    let filesz = plan.filesz;
    let memsz = ph.p_memsz;
    let writable = ph.is_write();
    let executable = ph.is_execute();
    demand_segments
        .try_reserve(1)
        .map_err(|_| ElfLoadError::OutOfMemory)?;
    demand_segments.push(DemandElfSegment::new(
        page_base,
        page_end,
        vaddr,
        ph.p_offset,
        filesz,
        true,
        writable,
        executable,
        Arc::clone(backing),
    ));
    kprintln!(
        "  demand_segment: vaddr=0x{:x}, memsz={}, filesz={}, pages={} (R=true W={} X={})",
        vaddr,
        memsz,
        filesz,
        page_count,
        writable,
        executable
    );
    Ok(page_count)
}

/// ELF faults require a stable backing identity for revalidation. A zero-length
/// backing gives anonymous BSS that identity without retaining the exec image.
/// With filesz == 0, compute_elf_page_slice never requests I/O.
struct AnonymousBss;

impl crate::process::MmapFileBacking for AnonymousBss {
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, SyscallError> {
        Ok(0)
    }

    fn file_size(&self) -> Result<u64, SyscallError> {
        Ok(0)
    }

    fn dev_ino(&self) -> (u64, u64) {
        (0, 0)
    }
}

struct EagerSegment {
    page_base: usize,
    segment_pages: usize,
    eager_pages: usize,
    demand_bss_pages: usize,
    page_offset: usize,
    offset: usize,
    filesz: usize,
}

struct PageCopy {
    start: usize,
    src_off: usize,
    len: usize,
}

impl PageCopy {
    fn copy_into<S: ElfImageSource + ?Sized>(
        &self,
        source: &S,
        zeroed_page: &mut [u8],
    ) -> Result<(), ElfLoadError> {
        if self.len != 0 {
            source.read_at(
                self.src_off,
                &mut zeroed_page[self.start..self.start + self.len],
            )?;
        }
        Ok(())
    }
}

impl EagerSegment {
    fn pages(&self) -> impl ExactSizeIterator<Item = PageCopy> + '_ {
        let mut remaining = self.filesz;
        let mut src_off = self.offset;
        (0..self.eager_pages).map(move |index| {
            let start = if index == 0 { self.page_offset } else { 0 };
            let len = cmp::min(PAGE_SIZE - start, remaining);
            let copy = PageCopy {
                start,
                src_off,
                len,
            };
            remaining -= len;
            src_off += len;
            copy
        })
    }
}

#[derive(Clone, Copy)]
enum SegmentMode {
    File,
    Memory(BssMode),
}

/// The policy shared by preflight and both mapping paths. This only performs
/// checked arithmetic on the ELF snapshot. No frame, backing or mapping is made.
fn plan_segment<S: ElfImageSource + ?Sized>(
    source: &S,
    ph: &Elf64Phdr,
    load_bias: usize,
    accumulated_pages: usize,
    accumulated_demand_pages: usize,
    mode: SegmentMode,
) -> Result<EagerSegment, ElfLoadError> {
    let raw_vaddr = usize::try_from(ph.p_vaddr).map_err(|_| ElfLoadError::InvalidSegment)?;
    let vaddr = load_bias
        .checked_add(raw_vaddr)
        .ok_or(ElfLoadError::InvalidSegment)?;
    let memsz = usize::try_from(ph.p_memsz).map_err(|_| ElfLoadError::InvalidSegment)?;
    let filesz = usize::try_from(ph.p_filesz).map_err(|_| ElfLoadError::InvalidSegment)?;
    let offset = usize::try_from(ph.p_offset).map_err(|_| ElfLoadError::OutOfBounds)?;

    if filesz > memsz {
        return Err(ElfLoadError::OutOfBounds);
    }

    if ph.p_align > 1
        && (!ph.p_align.is_power_of_two() || ph.p_vaddr % ph.p_align != ph.p_offset % ph.p_align)
    {
        return Err(ElfLoadError::InvalidSegment);
    }
    let end = vaddr.checked_add(memsz).ok_or(ElfLoadError::OutOfBounds)?;
    if vaddr < crate::usercopy::MMAP_MIN_ADDR {
        return Err(ElfLoadError::SegmentOutOfRange);
    }
    if end > user_mapping_reserved_window().0 {
        return Err(ElfLoadError::OverlapWithStack);
    }
    if offset.checked_add(filesz).is_none_or(|e| e > source.len()) {
        return Err(ElfLoadError::OutOfBounds);
    }

    let writable = ph.is_write();
    let executable = ph.is_execute();
    if writable && executable {
        return Err(ElfLoadError::WritableExecutableSegment);
    }

    let page_base = vaddr & !(PAGE_SIZE - 1);
    let page_offset = vaddr - page_base;
    let map_len = page_offset
        .checked_add(memsz)
        .ok_or(ElfLoadError::OutOfBounds)?;
    let page_count = if memsz == 0 {
        0
    } else {
        map_len
            .checked_add(PAGE_SIZE - 1)
            .ok_or(ElfLoadError::OutOfBounds)?
            / PAGE_SIZE
    };

    let (eager_pages, demand_bss_pages) = match mode {
        SegmentMode::File => {
            check_demand_segment_page_budget(page_count, accumulated_demand_pages)?;
            (0, 0)
        }
        SegmentMode::Memory(bss_mode) => {
            // Preserve the eager image limit on the full virtual span, even
            // when the BSS tail is populated on demand.
            check_segment_page_budget(page_count, accumulated_pages)?;
            let eager = match bss_mode {
                BssMode::Eager => page_count,
                BssMode::DemandZero if filesz == 0 => 0,
                BssMode::DemandZero => (page_offset + filesz).div_ceil(PAGE_SIZE),
            };
            let bss = page_count - eager;
            check_demand_segment_page_budget(bss, accumulated_demand_pages)?;
            (eager, bss)
        }
    };
    Ok(EagerSegment {
        page_base,
        segment_pages: page_count,
        eager_pages,
        demand_bss_pages,
        page_offset,
        offset,
        filesz,
    })
}

fn plan_eager_segment<S: ElfImageSource + ?Sized>(
    source: &S,
    ph: &Elf64Phdr,
    load_bias: usize,
    accumulated_pages: usize,
    accumulated_demand_pages: usize,
    demand_bss: Option<&mut Vec<DemandElfSegment>>,
) -> Result<EagerSegment, ElfLoadError> {
    let mode = if demand_bss.is_some() {
        BssMode::DemandZero
    } else {
        BssMode::Eager
    };
    let plan = plan_segment(
        source,
        ph,
        load_bias,
        accumulated_pages,
        accumulated_demand_pages,
        SegmentMode::Memory(mode),
    )?;
    if let Some(segments) = demand_bss.filter(|_| plan.demand_bss_pages != 0) {
        let start = plan.page_base + plan.eager_pages * PAGE_SIZE;
        let page_end = plan.page_base + plan.segment_pages * PAGE_SIZE;
        segments
            .try_reserve(1)
            .map_err(|_| ElfLoadError::OutOfMemory)?;
        let backing = Arc::try_new(AnonymousBss).map_err(|_| ElfLoadError::OutOfMemory)?;
        segments.push(DemandElfSegment::new(
            start,
            page_end,
            start,
            0,
            0,
            true,
            ph.is_write(),
            ph.is_execute(),
            backing,
        ));
    }
    Ok(plan)
}

#[allow(clippy::too_many_arguments)]
fn load_segment_tracked<S: ElfImageSource + ?Sized>(
    source: &S,
    ph: &Elf64Phdr,
    load_bias: usize,
    accumulated_pages: usize,
    accumulated_demand_pages: usize,
    mut demand_bss: Option<&mut Vec<DemandElfSegment>>,
    tracked: &mut Vec<MappedRange>,
    cgroup_id: cgroup::CgroupId,
) -> Result<(u64, usize, usize, Vec<PhysFrame<Size4KiB>>), ElfLoadError> {
    if ph.p_filesz > ph.p_memsz {
        return Err(ElfLoadError::OutOfBounds);
    }
    if ph.p_memsz == 0 {
        return Ok((0, 0, 0, Vec::new()));
    }
    let demand_before = demand_bss.as_ref().map_or(0, |v| v.len());
    let plan = plan_eager_segment(
        source,
        ph,
        load_bias,
        accumulated_pages,
        accumulated_demand_pages,
        demand_bss.as_deref_mut(),
    )?;
    let page_base = plan.page_base;
    let page_count = plan.eager_pages;
    if page_count == 0 {
        return Ok((0, plan.segment_pages, plan.demand_bss_pages, Vec::new()));
    }
    let writable = ph.is_write();
    let executable = ph.is_execute();

    // Reserve the single O(1) rollback slot before pre-charging or mapping.
    if tracked.try_reserve(1).is_err() {
        if let Some(d) = demand_bss {
            d.truncate(demand_before);
        }
        return Err(ElfLoadError::OutOfMemory);
    }

    let charge_bytes = (page_count * PAGE_SIZE) as u64;
    if cgroup::try_charge_memory(cgroup_id, charge_bytes).is_err() {
        if let Some(d) = demand_bss {
            d.truncate(demand_before);
        }
        klog_ratelimited!(
            Error,
            "ELF loader: cgroup memory limit exceeded for segment (need {} bytes)",
            charge_bytes
        );
        return Err(ElfLoadError::CgroupLimitExceeded);
    }

    let mut flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    if writable {
        flags |= PageTableFlags::WRITABLE;
    }
    if !executable {
        flags |= PageTableFlags::NO_EXECUTE;
    }

    let mut frame_alloc = crate::syscall::RecordingFrameAllocator::new();
    let mut data_batch = ElfDataFrameBatch::new();
    kprintln!(
        "  load_segment: vaddr=0x{:x}, memsz={}, filesz={}, pages={}",
        page_base + plan.page_offset,
        ph.p_memsz,
        plan.filesz,
        page_count
    );
    kprintln!(
        "    flags: R={} W={} X={} => PTFlags: 0x{:x}",
        true,
        writable,
        executable,
        flags.bits()
    );

    const ELF_MAP_CHUNK_PAGES: usize = 256;
    let chunk_cap = cmp::min(page_count, ELF_MAP_CHUNK_PAGES);
    let mut prepared: Vec<(PhysFrame<Size4KiB>, PageTableFlags, u8, bool)> = Vec::new();
    if prepared.try_reserve_exact(chunk_cap).is_err() {
        if let Some(d) = demand_bss {
            d.truncate(demand_before);
        }
        cgroup::uncharge_memory(cgroup_id, charge_bytes);
        return Err(ElfLoadError::OutOfMemory);
    }

    let release_prepared = |frame: PhysFrame<Size4KiB>, is_shared: bool| {
        if is_shared {
            let phys = frame.start_address().as_u64() as usize;
            match crate::fork::PAGE_REF_COUNT.release(phys) {
                crate::fork::CowPageRelease::Untracked | crate::fork::CowPageRelease::Last => {
                    ElfDataFrameBatch::free_data_frame(frame);
                }
                crate::fork::CowPageRelease::Remaining(_)
                | crate::fork::CowPageRelease::Invalid => {}
            }
        } else {
            ElfDataFrameBatch::free_data_frame(frame);
        }
    };

    let mut mapped_in_segment: usize = 0;
    let mut pages = plan.pages();
    let mut map_result: Result<(), ElfLoadError> = Ok(());

    // Prepare each bounded chunk of frames + file copies with interrupts enabled
    // (IF=1), then hold `with_current_manager` (IF=0) only to install <=256 PTEs
    // so remote CPUs can receive TLB shootdown ACKs promptly during large ELF loads.
    for chunk_start in (0..page_count).step_by(ELF_MAP_CHUNK_PAGES) {
        let chunk_len = cmp::min(ELF_MAP_CHUNK_PAGES, page_count - chunk_start);
        prepared.clear();

        let mut prep_err: Option<ElfLoadError> = None;
        for copy in pages.by_ref().take(chunk_len) {
            // Zero-copy shared read-only mapping for full page-aligned
            // interior frames backed by an immutable `SharedExecFrames`.
            #[cfg(not(any(test, feature = "host_harness")))]
            if !writable && copy.start == 0 && copy.len == PAGE_SIZE {
                if let Some(shared_frame) = source.borrow_shared_page_frame(copy.src_off) {
                    let phys = shared_frame.start_address().as_u64() as usize;
                    if crate::fork::PAGE_REF_COUNT
                        .acquire_shared_mapping(phys)
                        .is_ok()
                    {
                        let ro_shared_flags = flags | crate::fork::cow_readonly_flag();
                        prepared.push((shared_frame, ro_shared_flags, mm::RMAP_FLAG_FILE, true));
                        continue;
                    }
                }
            }

            // Buddy order-0 Invariant S2 guarantees pre-zeroed frames;
            // only file-backed bytes need to be copied in.
            let remaining_pages = page_count - chunk_start - prepared.len();
            let Some(frame) = data_batch.pop_zeroed(remaining_pages) else {
                prep_err = Some(ElfLoadError::OutOfMemory);
                break;
            };
            let base = phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
            // SAFETY: this fresh zeroed frame is exclusively owned until mapping.
            let dst = unsafe { core::slice::from_raw_parts_mut(base, PAGE_SIZE) };
            if let Err(e) = copy.copy_into(source, dst) {
                ElfDataFrameBatch::free_data_frame(frame);
                prep_err = Some(e);
                break;
            }
            prepared.push((frame, flags, mm::RMAP_FLAG_ANON, false));
        }

        if let Some(e) = prep_err {
            for (frame, _, _, is_shared) in prepared.drain(..) {
                release_prepared(frame, is_shared);
            }
            map_result = Err(e);
            break;
        }

        let chunk_start_page: Page<Size4KiB> =
            Page::containing_address(VirtAddr::new((page_base + chunk_start * PAGE_SIZE) as u64));
        let chunk_res = unsafe {
            page_table::with_current_manager(VirtAddr::new(0), |mgr| {
                mgr.map_user_pages_with_fn_rmap_no_flush(
                    chunk_start_page,
                    chunk_len,
                    &mut frame_alloc,
                    |j| -> Result<(PhysFrame<Size4KiB>, PageTableFlags, u8), ElfLoadError> {
                        let (frame, pte_flags, rmap_flags, _) = prepared[j];
                        Ok((frame, pte_flags, rmap_flags))
                    },
                )
            })
        };

        match chunk_res {
            Ok(()) => {
                mapped_in_segment += chunk_len;
            }
            Err((mapped_in_chunk, err)) => {
                mapped_in_segment += mapped_in_chunk;
                for &(frame, _, _, is_shared) in &prepared[mapped_in_chunk..] {
                    release_prepared(frame, is_shared);
                }
                prepared.clear();
                map_result = match err {
                    Ok(map_err) => {
                        klog!(
                            Debug,
                            "ELF loader: map_user_pages_no_flush FAILED at page {}: {:?}",
                            mapped_in_segment,
                            map_err
                        );
                        Err(ElfLoadError::MapFailed)
                    }
                    Err(load_err) => Err(load_err),
                };
                break;
            }
        }
    }
    drop(prepared);
    drop(data_batch);

    if mapped_in_segment > 0 {
        // Capacity was reserved above -> infallible.
        tracked.push(MappedRange {
            page_base,
            page_count: mapped_in_segment,
        });
    }

    if let Err(e) = map_result {
        if let Some(d) = demand_bss {
            d.truncate(demand_before);
        }
        let unmapped_bytes = charge_bytes.saturating_sub((mapped_in_segment * PAGE_SIZE) as u64);
        if unmapped_bytes > 0 {
            cgroup::uncharge_memory(cgroup_id, unmapped_bytes);
        }
        return Err(e);
    }

    Ok((
        charge_bytes,
        plan.segment_pages,
        plan.demand_bss_pages,
        frame_alloc.take_pt_frames(),
    ))
}

/// The user-stack map geometry — SINGLE source of truth for BOTH the
/// loader (`allocate_user_stack_tracked`) and tests.
///
/// Returns `(stack_base, usable_base, eager_floor, eager_page_count)`:
/// * `stack_base`        — architectural low boundary of the reserved window
///   (`USER_STACK_TOP - USER_STACK_SIZE`); brk/segments are barred below it.
/// * `usable_base`       — `stack_base + USER_STACK_GUARD_SIZE`, the lowest VA that
///   COULD be mapped (guard is unmapped); the lazy region base.
/// * `eager_floor`       — `USER_STACK_TOP - USER_STACK_EAGER_SIZE`, the lowest
///   EAGERLY-mapped VA; the eager region base.
/// * `eager_page_count`  — `USER_STACK_EAGER_SIZE / PAGE_SIZE` (4 pages = 16KB)
///   eagerly mapped downward from `USER_STACK_TOP`.
///
/// Geometry:
/// ```
/// [stack_base, usable_base)         — UNMAPPED guard page (4KB)
/// [usable_base, eager_floor)        — LAZY region (demand-grow on #PF)
/// [eager_floor, USER_STACK_TOP)     — EAGER region (mapped at exec)
/// ```
pub(crate) const fn user_stack_layout() -> (usize, usize, usize, usize) {
    let stack_base = USER_STACK_TOP as usize - USER_STACK_SIZE;
    let usable_base = stack_base + USER_STACK_GUARD_SIZE;
    let eager_floor = USER_STACK_TOP as usize - USER_STACK_EAGER_SIZE;
    let eager_page_count = USER_STACK_EAGER_SIZE / PAGE_SIZE;
    (stack_base, usable_base, eager_floor, eager_page_count)
}

/// (SLICE 1+2): the SINGLE SOURCE of the architectural user-stack window
/// `[stack_base, USER_STACK_TOP)` — **guard-INCLUSIVE** (`stack_base = USER_STACK_TOP -
/// USER_STACK_SIZE`, the SAME ceiling the `OverlapWithStack` segment guards at
/// `:323`/`:495`/`:597` already enforce, NOT the `guard_top`/`usable_base` floor).
///
/// Returned as the half-open `(window_start, window_end)`. Consumed by the runtime
/// stack-window exclusion in `sys_mmap` and `sys_brk` (the "third door": today both bound
/// only on `USER_SPACE_TOP`, which is `0x2000` ABOVE the window, so a hinted/MAP_FIXED
/// mmap or a brk grow can land INSIDE the reserved stack region and alias it). Routing both
/// through this one const fn keeps the exclusion bound from drifting to `guard_top` (which
/// would re-open `[stack_base, guard_top)` and the guard page itself to aliasing).
pub(crate) const fn user_stack_window() -> (usize, usize) {
    let stack_base = USER_STACK_TOP as usize - USER_STACK_SIZE;
    (stack_base, USER_STACK_TOP as usize)
}

/// The lowest ACTUALLY-MAPPED user-stack VA after exec.
///
/// Returns the eager region floor (`USER_STACK_TOP - USER_STACK_EAGER_SIZE`), which is
/// the lowest VA that `allocate_user_stack_tracked` actually maps. This is the correct
/// initial value for `MmState.stack_floor_committed` — setting it to the usable_base
/// (guard-exclusive but below the eager floor) would make the first lazy #PF fault
/// rejected at `try_grow_user_stack:10795` because `fault_page_base >= old_floor`.
///
/// The eager region is 16KB (4 pages) at the top of the stack window, mapped to back
/// initial stack usage (argc/argv/envp/auxv, signal frames). The rest of the usable
/// region `[usable_base, eager_floor)` grows on-demand via #PF, which lowers
/// `stack_floor_committed` incrementally.
///
/// Derived from `user_stack_layout().2` (eager_floor) — the SINGLE source for both
/// the loader's map loop and this committed-floor seed.
///
/// `pub` (not `pub(crate)`) so the boot `usermode_test` AS-install path (in the binary
/// crate) can seed `MmState.stack_floor_committed` to the same mapped floor the exec
/// image-install commit uses — M0-7 item7 SLICE 4.
pub const fn user_stack_mapped_floor() -> u64 {
    let (_stack_base, _usable_base, eager_floor, _eager_page_count) = user_stack_layout();
    eager_floor as u64
}

/// Reserved virtual-address window for randomized `[vvar, vdso]` mappings,
/// separated from the user-stack guard page by one unmapped 4 KiB guard page.
pub const fn vdso_reserved_window() -> (usize, usize) {
    let end = user_stack_window().0 - PAGE_SIZE;
    let start = end - VDSO_REGION_SIZE;
    (start, end)
}

/// exec step 2 + N3.4: the range user mappings (`mmap`, `mremap`, `brk`,
/// `mprotect`, `madvise`, `mlock`) must stay out of: the randomized vDSO/vvar
/// window, the 1-page gap, the user stack window, and the `EXEC_STUB_VA` page
/// just above `USER_STACK_TOP`.
pub const fn user_mapping_reserved_window() -> (usize, usize) {
    let (vdso_start, _vdso_end) = vdso_reserved_window();
    let (_stack_start, stack_end) = user_stack_window();
    (vdso_start, stack_end + PAGE_SIZE)
}

/// The lowest VA that COULD be mapped (guard-exclusive, the usable base).
///
/// This is the absolute lower bound for `try_grow_user_stack` — a fault below this
/// would alias the guard page or the brk heap. The grow logic at `syscall.rs:10800`
/// uses `stack_grow_floor(rlim_cur)` which is typically higher (respecting RLIMIT_STACK),
/// but this const provides the architectural hard floor for validation.
///
/// Equals `user_stack_window().0 + USER_STACK_GUARD_SIZE` (the usable_base from
/// `user_stack_layout().1`). This is NOT the same as `user_stack_mapped_floor()` —
/// the latter is the eager floor (actually mapped at exec), while this is the
/// architectural floor (the lowest VA that could EVER be mapped, including lazy region).
pub const fn user_stack_usable_floor() -> u64 {
    user_stack_window().0 as u64 + USER_STACK_GUARD_SIZE as u64
}

/// item7 SLICE 4 / R178-13 FIX: the lowest VA a user main-stack demand-grow may
/// descend to, derived from the soft `RLIMIT_STACK` `rlim_cur` (bytes). Used by
/// `try_grow_user_stack` to bound a grow request.
///
/// The growable extent is `min(rlim_cur, USER_STACK_SIZE - USER_STACK_GUARD_SIZE)`:
/// the `min()` clamp is LOAD-BEARING because `RLIMIT_STACK.rlim_max` is infinite, so a
/// process can `setrlimit` `rlim_cur` arbitrarily high — but the architectural window
/// only backs `SIZE - GUARD` bytes above the unmapped guard page, and a grow must NEVER
/// descend below `user_stack_usable_floor()` (that would alias the guard or the brk
/// heap below the window). The extent is page-aligned DOWN, which makes the returned
/// floor `== page_align_up(USER_STACK_TOP - min(...))` (the conservative direction: a
/// partial-page limit yields a SMALLER growable region) and page-aligned because
/// `USER_STACK_TOP` and the aligned extent are both page multiples.
///
/// Returned floor is in `[user_stack_usable_floor(), USER_STACK_TOP]` and is
/// clamped to never go below the architectural usable floor (guard-exclusive). With the
/// default `rlim_cur == SIZE - GUARD`, it equals `user_stack_usable_floor()` exactly.
pub(crate) fn stack_grow_floor(rlim_cur: u64) -> usize {
    stack_grow_floor_from(USER_STACK_TOP as usize, rlim_cur)
}

/// Stack-ASLR-aware variant of [`stack_grow_floor`] that measures
/// `RLIMIT_STACK` downward from the process's randomized page-aligned `stack_top`,
/// clamped to never go below `user_stack_usable_floor()` or above `stack_top`.
pub(crate) fn stack_grow_floor_from(stack_top: usize, rlim_cur: u64) -> usize {
    let clamped_top = (stack_top & !(PAGE_SIZE - 1))
        .clamp(user_stack_usable_floor() as usize, USER_STACK_TOP as usize);
    let max_extent = (USER_STACK_SIZE - USER_STACK_GUARD_SIZE) as u64;
    let extent = if rlim_cur < max_extent {
        rlim_cur
    } else {
        max_extent
    };
    let extent_pages = (extent & !((PAGE_SIZE as u64) - 1)) as usize;
    let computed_floor = clamped_top.saturating_sub(extent_pages);

    // Clamp to architectural hard floor (guard-exclusive usable base).
    // Prevents RLIMIT_STACK from pushing below the guard page or into brk heap.
    let hard_floor = user_stack_usable_floor() as usize;
    if computed_floor < hard_floor {
        hard_floor
    } else {
        computed_floor
    }
}

/// self-test: pin the eager user-stack map geometry so a regression to the `+1`
/// "anti-guard" (a page above `USER_STACK_TOP`) or a forgotten guard carve fails
/// `make test`. Pure — exercises the loader's own `user_stack_layout` helper.
pub fn run_user_stack_guard_range_self_test() {
    let (stack_base, usable_base, eager_floor, eager_page_count) = user_stack_layout();
    // The guard is exactly ONE page at the window's low end.
    assert_eq!(
        usable_base - stack_base,
        USER_STACK_GUARD_SIZE,
        "guard page must be exactly USER_STACK_GUARD_SIZE at the window low end"
    );
    // Exactly USER_STACK_EAGER_SIZE / PAGE_SIZE pages are eagerly mapped (4 pages = 16KB).
    assert_eq!(
        eager_page_count,
        USER_STACK_EAGER_SIZE / PAGE_SIZE,
        "eager page_count must be USER_STACK_EAGER_SIZE / PAGE_SIZE"
    );
    // The topmost eager page ends EXACTLY at USER_STACK_TOP.
    // The eager region is [eager_floor, USER_STACK_TOP).
    assert_eq!(
        eager_floor + eager_page_count * PAGE_SIZE,
        USER_STACK_TOP as usize,
        "top eager page must end exactly at USER_STACK_TOP (no page above the window)"
    );
    // The eager map stays strictly inside the reserved window.
    // The eager region [eager_floor, USER_STACK_TOP) is above the guard and below USER_STACK_TOP.
    assert!(
        usable_base == stack_base + USER_STACK_GUARD_SIZE
            && eager_floor >= usable_base
            && eager_floor + eager_page_count * PAGE_SIZE <= USER_STACK_TOP as usize,
        "eager stack map must lie within (stack_base+guard .. USER_STACK_TOP]"
    );
}

/// Z-10 fix: 分配用户栈并追踪映射，便于失败时全局回滚
///
/// # Arguments
///
/// * `tracked` - 全局映射追踪向量，成功映射的页会被追加到此向量
/// * `cgroup_id` - R93-6 FIX: Cgroup ID for memory accounting
///
/// # Returns
///
/// 成功返回 Ok(charged_bytes)，失败时调用方负责使用 tracked 进行全局回滚。
/// Returns the number of bytes charged to the cgroup for the
/// stack so the caller can accumulate the total for exec rollback.
/// N4: Compute `(eager_floor, eager_page_count, clamped_top, initial_rsp)` for
/// `allocate_user_stack_tracked`, growing the initial eager mapping beyond
/// `USER_STACK_EAGER_SIZE` (16 KiB) when `min_initial_bytes` (for large
/// `argv`/`envp`/`auxv` up to `MAX_ARG_TOTAL`) requires additional pages.
pub(crate) fn compute_eager_stack_window(
    effective_top: u64,
    min_initial_bytes: usize,
) -> Result<(usize, usize, usize, u64), ElfLoadError> {
    let (_, usable_base, _, _) = user_stack_layout();
    let required_bytes = min_initial_bytes
        .checked_add(PAGE_SIZE - 1)
        .map(|n| n & !(PAGE_SIZE - 1))
        .ok_or(ElfLoadError::OutOfMemory)?
        .max(USER_STACK_EAGER_SIZE);
    let max_usable = USER_STACK_TOP as usize - usable_base;
    if required_bytes.saturating_add(16) > max_usable {
        return Err(ElfLoadError::OutOfMemory);
    }

    // + N4: Clamp the 16-byte-aligned randomized top inside the usable
    // stack window, leaving at least `required_bytes + 16` above the guard page.
    let min_top = (usable_base + required_bytes + 16) as u64;
    let clamped_top = (effective_top & !0xFu64).clamp(min_top, USER_STACK_TOP);
    let top_page_end = ((clamped_top as usize).saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1))
        .min(USER_STACK_TOP as usize);
    let top_page_start = (clamped_top as usize) & !(PAGE_SIZE - 1);
    let eager_floor = top_page_start
        .saturating_sub(required_bytes)
        .max(usable_base);
    let eager_page_count = (top_page_end - eager_floor) / PAGE_SIZE;
    let initial_rsp = clamped_top - 16;
    Ok((eager_floor, eager_page_count, top_page_end, initial_rsp))
}

fn allocate_user_stack_tracked(
    effective_top: u64,
    min_initial_bytes: usize,
    tracked: &mut Vec<MappedRange>,
    cgroup_id: cgroup::CgroupId,
) -> Result<(u64, Vec<PhysFrame<Size4KiB>>, u64, u64, u64), ElfLoadError> {
    let (_, usable_base, _, _) = user_stack_layout();
    let (eager_floor, eager_page_count, top_page_end, initial_rsp) =
        compute_eager_stack_window(effective_top, min_initial_bytes)?;

    if tracked.try_reserve(1).is_err() {
        return Err(ElfLoadError::OutOfMemory);
    }

    let charge_bytes = (eager_page_count * PAGE_SIZE) as u64;
    if cgroup::try_charge_memory(cgroup_id, charge_bytes).is_err() {
        klog_ratelimited!(
            Error,
            "ELF loader: cgroup memory limit exceeded for stack (need {} bytes)",
            charge_bytes
        );
        return Err(ElfLoadError::CgroupLimitExceeded);
    }

    let flags = PageTableFlags::PRESENT
        | PageTableFlags::WRITABLE
        | PageTableFlags::USER_ACCESSIBLE
        | PageTableFlags::NO_EXECUTE;

    let mut frame_alloc = crate::syscall::RecordingFrameAllocator::new();
    let mut data_batch = ElfDataFrameBatch::new();
    let mut mapped_stack: usize = 0;

    let map_result = unsafe {
        page_table::with_current_manager(VirtAddr::new(0), |mgr| -> Result<(), ElfLoadError> {
            let start_page: Page<Size4KiB> =
                Page::containing_address(VirtAddr::new(eager_floor as u64));
            let res = mgr.map_user_pages_with_fn_no_flush(
                start_page,
                eager_page_count,
                &mut frame_alloc,
                |i| -> Result<(PhysFrame<Size4KiB>, PageTableFlags), ElfLoadError> {
                    let remaining_pages = eager_page_count.saturating_sub(i);
                    let frame = data_batch
                        .pop_zeroed(remaining_pages)
                        .ok_or(ElfLoadError::OutOfMemory)?;
                    Ok((frame, flags))
                },
            );
            match res {
                Ok(()) => {
                    mapped_stack = eager_page_count;
                }
                Err((mapped, err)) => {
                    mapped_stack = mapped;
                    return match err {
                        Ok(map_err) => {
                            klog!(
                                Debug,
                                "ELF loader: stack map_user_pages_no_flush FAILED at page {}: {:?}",
                                mapped,
                                map_err
                            );
                            Err(ElfLoadError::MapFailed)
                        }
                        Err(load_err) => Err(load_err),
                    };
                }
            }
            debug_assert!(
                mgr.translate_addr(VirtAddr::new((usable_base - USER_STACK_GUARD_SIZE) as u64))
                    .is_none(),
                "user-stack guard page must be unmapped"
            );
            Ok(())
        })
    };
    drop(data_batch);

    if mapped_stack > 0 {
        tracked.push(MappedRange {
            page_base: eager_floor,
            page_count: mapped_stack,
        });
    }

    if let Err(e) = map_result {
        let unmapped_bytes = charge_bytes.saturating_sub((mapped_stack * PAGE_SIZE) as u64);
        if unmapped_bytes > 0 {
            cgroup::uncharge_memory(cgroup_id, unmapped_bytes);
        }
        return Err(e);
    }

    debug_assert_eq!(
        mapped_stack, eager_page_count,
        "stack mapped-page count must equal page_count (charge/zero lockstep)"
    );

    Ok((
        charge_bytes,
        frame_alloc.take_pt_frames(),
        eager_floor as u64,
        top_page_end as u64,
        initial_rsp,
    ))
}

fn rollback_all_mappings(tracked: &mut Vec<MappedRange>, cgroup_id: cgroup::CgroupId) {
    if tracked.is_empty() {
        return;
    }

    let page_count: usize = tracked.iter().map(|r| r.page_count).sum();
    klog_ratelimited!(Warn, "ELF loader: rolling back {} mapped pages", page_count);

    let uncharge_bytes = (page_count * PAGE_SIZE) as u64;
    cgroup::uncharge_memory(cgroup_id, uncharge_bytes);

    const ELF_UNMAP_CHUNK_PAGES: usize = 256;
    let mut frame_alloc = FrameAllocator::new();

    while let Some(range) = tracked.pop() {
        let mut remaining = range.page_count;
        while remaining > 0 {
            let chunk = cmp::min(remaining, ELF_UNMAP_CHUNK_PAGES);
            let start_idx = remaining - chunk;
            let mut unmapped_frames: [Option<PhysFrame<Size4KiB>>; ELF_UNMAP_CHUNK_PAGES] =
                [None; ELF_UNMAP_CHUNK_PAGES];
            let mut unmapped_len = 0usize;

            unsafe {
                page_table::with_current_manager(VirtAddr::new(0), |mgr| {
                    for i in (start_idx..remaining).rev() {
                        let page: Page<Size4KiB> = Page::containing_address(VirtAddr::new(
                            (range.page_base + i * PAGE_SIZE) as u64,
                        ));
                        match mgr.unmap_page(page) {
                            Ok(unmapped_frame) => {
                                unmapped_frames[unmapped_len] = Some(unmapped_frame);
                                unmapped_len += 1;
                            }
                            Err(e) => {
                                klog!(
                                    Warn,
                                    "ELF rollback: unmap_page failed for va=0x{:x}: {:?}",
                                    page.start_address().as_u64(),
                                    e
                                );
                            }
                        }
                    }
                });
            }

            if unmapped_len > 0 {
                mm::flush_current_as_range(
                    VirtAddr::new((range.page_base + start_idx * PAGE_SIZE) as u64),
                    chunk * PAGE_SIZE,
                );
                for slot in &unmapped_frames[..unmapped_len] {
                    if let Some(unmapped_frame) = *slot {
                        let phys = unmapped_frame.start_address().as_u64() as usize;
                        match crate::fork::PAGE_REF_COUNT.release(phys) {
                            crate::fork::CowPageRelease::Untracked
                            | crate::fork::CowPageRelease::Last => {
                                frame_alloc.deallocate_frame(unmapped_frame);
                            }
                            crate::fork::CowPageRelease::Remaining(_)
                            | crate::fork::CowPageRelease::Invalid => {}
                        }
                    }
                }
            }

            remaining = start_idx;
        }
    }
}

/// 打印 ELF 文件信息（调试用）
// Use Debug level — Info-level VA disclosure aids ASLR bypass.
pub fn print_elf_info(image: &[u8]) {
    if let Ok(hdr) = parse_and_validate_elf64_header(image) {
        klog!(Debug, "=== ELF Info ===");
        klog!(Debug, "Entry point: 0x{:x}", hdr.entry);
        klog!(Debug, "Program headers: {}", hdr.phnum);

        if let Ok(phdrs) = Elf64PhdrTable::read_from_source(image, &hdr) {
            for (idx, ph) in phdrs.iter().enumerate() {
                if ph.p_type == ELF64_PT_LOAD {
                    klog!(
                        Debug,
                        "  Segment {}: vaddr=0x{:x}, memsz=0x{:x}, filesz=0x{:x}",
                        idx,
                        ph.p_vaddr,
                        ph.p_memsz,
                        ph.p_filesz
                    );
                }
            }
        }
    }
}

/// Serializes hosted tests across `kernel_core` that construct live
/// `DemandElfSegment` values against tests asserting exact
/// `ACTIVE_DEMAND_ELF_SEGMENTS` deltas under default parallel `cargo test`.
#[cfg(test)]
pub(crate) static DEMAND_ELF_COUNTER_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
pub(crate) fn test_exec_plan() -> ElfLoadPlan {
    let image = ExecImage::from_vec(tests::build_synthetic_elf64(
        512,
        USER_BASE as u64,
        512,
        4096,
    ));
    prepare_exec_source(&image, |_| unreachable!()).unwrap().0
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn build_synthetic_elf64(
        file_len: usize,
        p_vaddr: u64,
        p_filesz: u64,
        p_memsz: u64,
    ) -> Vec<u8> {
        let mut buf = alloc::vec![0u8; file_len];
        // ELF64 header
        buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        buf[4] = ELF64_CLASS_64;
        buf[5] = ELF64_DATA_LSB;
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&ELF64_ET_EXEC.to_le_bytes());
        buf[18..20].copy_from_slice(&ELF64_EM_X86_64.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        buf[24..32].copy_from_slice(&(p_vaddr + 0x100).to_le_bytes()); // e_entry
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        buf[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes());
        buf[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        // One PT_LOAD at offset 64
        let ph = &mut buf[64..64 + ELF64_PHDR_SIZE];
        ph[0..4].copy_from_slice(&ELF64_PT_LOAD.to_le_bytes());
        ph[4..8].copy_from_slice(&(4u32 | ELF64_PF_X).to_le_bytes()); // PF_R | PF_X
        ph[8..16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
        ph[16..24].copy_from_slice(&p_vaddr.to_le_bytes());
        ph[24..32].copy_from_slice(&p_vaddr.to_le_bytes());
        ph[32..40].copy_from_slice(&p_filesz.to_le_bytes());
        ph[40..48].copy_from_slice(&p_memsz.to_le_bytes());
        ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes());
        buf
    }

    #[test]
    fn exec_image_append_read_and_e2big_limits() {
        assert_eq!(MAX_EXEC_IMAGE_BYTES, 256 * 1024 * 1024);
        assert!(MAX_EXEC_IMAGE_BYTES > 256 * 1024);

        let mut img = ExecImage::new();
        assert!(img.is_empty());
        assert_eq!(img.prefix_slice(16), &[]);

        // Append 300 KiB (> legacy 256 KiB ceiling) across chunk boundaries.
        let chunk = [0xA5u8; 4096];
        for _ in 0..75 {
            img.try_append(&chunk, MAX_EXEC_IMAGE_BYTES)
                .expect("300 KiB image must fit within N2.1 ceiling");
        }
        assert_eq!(img.len(), 300 * 1024);
        assert_eq!(img.prefix_slice(4096).len(), 4096);
        assert_eq!(img.prefix_slice(8192).len(), 4096);

        let mut probe = [0u8; 64];
        img.read_at(300 * 1024 - 64, &mut probe)
            .expect("tail read succeeds");
        assert!(probe.iter().all(|&b| b == 0xA5));
        assert!(matches!(
            img.read_at(300 * 1024 - 32, &mut probe),
            Err(ElfLoadError::OutOfBounds)
        ));

        // Exceeding max_len returns E2BIG without mutating length.
        assert_eq!(img.try_append(&[1u8], 300 * 1024), Err(SyscallError::E2BIG));
        assert_eq!(img.len(), 300 * 1024);

        // try_from_reader enforces E2BIG before allocating.
        assert!(matches!(
            ExecImage::try_from_reader(MAX_EXEC_IMAGE_BYTES + 1, MAX_EXEC_IMAGE_BYTES, |_, _| Ok(
                ()
            )),
            Err(SyscallError::E2BIG)
        ));
    }

    #[test]
    fn exec_eager_pages_stop_at_file_end_and_leave_large_bss_demand_zero() {
        let _counter_guard = DEMAND_ELF_COUNTER_TEST_LOCK.lock();
        let memsz = 128 * 1024 * 1024 + 1;
        for filesz in [PAGE_SIZE, PAGE_SIZE + 37] {
            let mut image =
                build_synthetic_elf64(2 * PAGE_SIZE, USER_BASE as u64, filesz as u64, memsz);
            image[ELF64_EHDR_SIZE + 4..ELF64_EHDR_SIZE + 8]
                .copy_from_slice(&(4 | ELF64_PF_W).to_le_bytes());
            // Nonzero bytes after p_filesz must never reach the boundary page.
            image[ELF64_EHDR_SIZE + ELF64_PHDR_SIZE..].fill(0xa5);
            let source = image.as_slice();
            let hdr = parse_and_validate_elf64_header(source).unwrap();
            let ph = Elf64PhdrTable::read_from_source(source, &hdr)
                .unwrap()
                .get(0);
            let mut demand = Vec::new();
            let plan = plan_eager_segment(source, &ph, 0, 0, 0, Some(&mut demand)).unwrap();
            let eager = filesz.div_ceil(PAGE_SIZE);
            assert_eq!(plan.segment_pages, (memsz as usize).div_ceil(PAGE_SIZE));
            assert_eq!(plan.demand_bss_pages, plan.segment_pages - eager);
            assert_eq!(plan.pages().len(), eager);
            // Stand in for the buddy's pre-zeroed frames, one per eager page.
            let mut frames = Vec::new();
            for copy in plan.pages() {
                let mut frame = [0u8; PAGE_SIZE];
                copy.copy_into(source, &mut frame).unwrap();
                frames.extend_from_slice(&frame);
            }
            assert_eq!(frames.len(), eager * PAGE_SIZE);
            assert_eq!(&frames[..filesz], &source[..filesz]);
            assert!(frames[filesz..].iter().all(|&b| b == 0));

            assert_eq!(demand.len(), 1);
            let bss = &demand[0];
            assert_eq!(bss.page_base, USER_BASE + eager * PAGE_SIZE);
            assert_eq!(bss.page_end, USER_BASE + 128 * 1024 * 1024 + PAGE_SIZE);
            assert!(bss.prot_read && bss.prot_write && !bss.prot_exec);
            assert_eq!(bss.filesz, 0);
            for page in [bss.page_base, bss.page_end - PAGE_SIZE] {
                assert_eq!(
                    compute_elf_page_slice(bss.seg_vaddr, bss.file_offset, bss.filesz, page),
                    None
                );
            }
        }
    }

    #[test]
    fn exec_unaligned_pure_bss_has_no_eager_frames_or_charge() {
        let _counter_guard = DEMAND_ELF_COUNTER_TEST_LOCK.lock();
        let mut ph = Elf64Phdr {
            p_align: 0,
            p_type: ELF64_PT_LOAD,
            p_flags: 4 | ELF64_PF_X,
            p_offset: 0,
            p_vaddr: 123,
            p_filesz: 0,
            p_memsz: 64 * 1024 * 1024,
        };
        let mut demand = Vec::new();
        let mut tracked = Vec::new();
        let source: &[u8] = &[];
        let (charged, pages, bss_pages, pt) = load_segment_tracked(
            source,
            &ph,
            USER_BASE,
            0,
            0,
            Some(&mut demand),
            &mut tracked,
            0,
        )
        .unwrap();
        assert_eq!(charged, 0);
        assert_eq!(pages, 64 * 1024 * 1024 / PAGE_SIZE + 1);
        assert_eq!(bss_pages, pages);
        assert!(tracked.is_empty() && pt.is_empty());
        assert_eq!(demand.len(), 1);
        let bss = &demand[0];
        assert_eq!(bss.page_base, USER_BASE);
        assert_eq!(bss.page_end, USER_BASE + 64 * 1024 * 1024 + PAGE_SIZE);
        assert_eq!(bss.filesz, 0);
        assert!(bss.prot_read && !bss.prot_write && bss.prot_exec);

        // Boot does not install demand descriptors. Its entire span stays eager.
        let boot = plan_eager_segment(source, &ph, USER_BASE, 0, 0, None).unwrap();
        assert_eq!(boot.pages().len(), pages);
        assert_eq!(boot.demand_bss_pages, 0);
        assert!(matches!(
            plan_eager_segment(
                source,
                &ph,
                USER_BASE,
                MAX_ELF_TOTAL_PAGES,
                0,
                Some(&mut demand)
            ),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
        // Exhausted aggregate demand budget must reject additional anonymous BSS tails
        // without pushing a stale descriptor.
        assert!(matches!(
            plan_eager_segment(
                source,
                &ph,
                USER_BASE,
                0,
                MAX_DEMAND_ELF_TOTAL_PAGES,
                Some(&mut demand)
            ),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
        ph.p_flags |= ELF64_PF_W;
        assert!(matches!(
            plan_eager_segment(source, &ph, USER_BASE, 0, 0, Some(&mut demand)),
            Err(ElfLoadError::WritableExecutableSegment)
        ));
        assert_eq!(demand.len(), 1);
    }

    #[test]
    fn elf_bss_boundary_edge_cases_and_rlimit_as_invariance() {
        let _counter_guard = DEMAND_ELF_COUNTER_TEST_LOCK.lock();

        // 1. memsz == 0 with nonzero filesz must fail closed in both eager and demand paths.
        let bad_zero_memsz = Elf64Phdr {
            p_align: 0,
            p_type: ELF64_PT_LOAD,
            p_flags: 4,
            p_offset: 0,
            p_vaddr: USER_BASE as u64,
            p_filesz: 16,
            p_memsz: 0,
        };
        let mut demand = Vec::new();
        let mut tracked = Vec::new();
        let dummy_img = alloc::vec![0x5Au8; PAGE_SIZE];
        assert!(matches!(
            load_segment_tracked(
                dummy_img.as_slice(),
                &bad_zero_memsz,
                0,
                0,
                0,
                Some(&mut demand),
                &mut tracked,
                0,
            ),
            Err(ElfLoadError::OutOfBounds)
        ));
        let anon_backing: Arc<dyn crate::process::MmapFileBacking> = Arc::new(AnonymousBss);
        assert!(matches!(
            register_demand_segment(
                dummy_img.as_slice(),
                &anon_backing,
                &bad_zero_memsz,
                0,
                0,
                &mut demand,
            ),
            Err(ElfLoadError::OutOfBounds)
        ));
        assert!(demand.is_empty());

        // 2. Unaligned file-containing segment ending before, on, and after a page boundary.
        let p_vaddr = (USER_BASE + 0x321) as u64;
        let offset_in_page = 0x321usize;
        let memsz = 4 * PAGE_SIZE;
        let src: Vec<u8> = (0..(5 * PAGE_SIZE))
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();
        for filesz in [
            PAGE_SIZE - offset_in_page - 1,
            PAGE_SIZE - offset_in_page,
            PAGE_SIZE - offset_in_page + 1,
            memsz,
        ] {
            let ph = Elf64Phdr {
                p_align: 0,
                p_type: ELF64_PT_LOAD,
                p_flags: 4 | ELF64_PF_W,
                p_offset: 0x321,
                p_vaddr,
                p_filesz: filesz as u64,
                p_memsz: memsz as u64,
            };
            let mut seg_demand = Vec::new();
            let plan =
                plan_eager_segment(src.as_slice(), &ph, 0, 0, 0, Some(&mut seg_demand)).unwrap();
            let expected_total = (offset_in_page + memsz).div_ceil(PAGE_SIZE);
            let expected_eager = (offset_in_page + filesz).div_ceil(PAGE_SIZE);
            assert_eq!(plan.segment_pages, expected_total);
            assert_eq!(plan.eager_pages, expected_eager);
            assert_eq!(plan.demand_bss_pages, expected_total - expected_eager);

            let mut materialized = Vec::new();
            for copy in plan.pages() {
                let mut frame = [0u8; PAGE_SIZE];
                copy.copy_into(src.as_slice(), &mut frame).unwrap();
                materialized.extend_from_slice(&frame);
            }
            assert!(materialized[..offset_in_page].iter().all(|&b| b == 0));
            assert_eq!(
                &materialized[offset_in_page..offset_in_page + filesz],
                &src[0x321..0x321 + filesz]
            );
            assert!(materialized[offset_in_page + filesz..]
                .iter()
                .all(|&b| b == 0));

            if expected_eager < expected_total {
                assert_eq!(seg_demand.len(), 1);
                let bss = &seg_demand[0];
                assert_eq!(bss.page_base, USER_BASE + expected_eager * PAGE_SIZE);
                assert_eq!(bss.page_end, USER_BASE + expected_total * PAGE_SIZE);
            } else {
                assert!(seg_demand.is_empty());
            }
        }

        // 3. MmState RLIMIT_AS accounting stays invariant across untouched BSS -> fault-in,
        //    and has_elf_segment_overlap covers unfaulted interpreter BSS.
        let mut mm = crate::process::MmState::new(0x1000_0000);
        let eager_bytes = (2 * PAGE_SIZE) as u64;
        let bss_bytes = (16 * PAGE_SIZE) as u64;
        let bss_start = INTERP_LOAD_BASE + 2 * PAGE_SIZE;
        let bss_end = bss_start + bss_bytes as usize;
        mm.elf_charged_bytes = eager_bytes;
        mm.elf_unfaulted_pages = (bss_bytes / PAGE_SIZE as u64) as u32;
        mm.elf_demand_segments = Some(Arc::new(alloc::vec![DemandElfSegment::new(
            bss_start,
            bss_end,
            bss_start,
            0,
            0,
            true,
            true,
            false,
            Arc::new(AnonymousBss),
        )]));
        assert_eq!(mm.elf_as_bytes(), eager_bytes + bss_bytes);
        assert!(mm.has_elf_segment_overlap(bss_start, bss_start + PAGE_SIZE));
        assert!(!mm.has_elf_segment_overlap(bss_end, bss_end + PAGE_SIZE));
        // Simulate faulting in one demand BSS page through the production helper.
        mm.commit_elf_demand_page_charge(true);
        assert_eq!(mm.elf_charged_bytes, eager_bytes + PAGE_SIZE as u64);
        assert_eq!(mm.elf_unfaulted_pages, 15);
        assert_eq!(mm.elf_as_bytes(), eager_bytes + bss_bytes);
        // Non-ELF demand charge (e.g. shared file) grows elf_charged_bytes without
        // decrementing elf_unfaulted_pages.
        mm.commit_elf_demand_page_charge(false);
        assert_eq!(mm.elf_charged_bytes, eager_bytes + 2 * PAGE_SIZE as u64);
        assert_eq!(mm.elf_unfaulted_pages, 15);
    }

    #[test]
    fn demand_virtual_pages_and_boot_vs_exec_bss_mode_wiring() {
        let _counter_guard = DEMAND_ELF_COUNTER_TEST_LOCK.lock();

        // 1. Policy constants must keep boot eager and execve demand-zero.
        assert_eq!(BOOT_BSS_MODE, BssMode::Eager);
        assert_eq!(EXECVE_BSS_MODE, BssMode::DemandZero);

        // 2. Real `load_single_elf_segments` with EXECVE_BSS_MODE on pure-BSS
        //    main + interpreter images populates demand_segments with zero eager charge.
        let main_elf = build_synthetic_elf64(256, USER_BASE as u64, 0, (4 * PAGE_SIZE) as u64);
        let interp_elf =
            build_synthetic_elf64(256, INTERP_LOAD_BASE as u64, 0, (3 * PAGE_SIZE) as u64);
        let mut eager_pages = 0usize;
        let mut demand_pages = 0usize;
        let mut layout = LoadLayout::default();
        let (main, _) = validate_elf_source(
            main_elf.as_slice(),
            false,
            compute_load_bias,
            EXECVE_BSS_MODE,
            &mut layout,
        )
        .unwrap();
        let (interp, _) = validate_elf_source(
            interp_elf.as_slice(),
            true,
            compute_load_bias,
            EXECVE_BSS_MODE,
            &mut layout,
        )
        .unwrap();
        let mut all_mappings = Vec::new();
        let mut demand_segments = Vec::new();
        let mut pt_frames = Vec::new();

        let main_charged = load_single_elf_segments(
            main_elf.as_slice(),
            &main,
            EXECVE_BSS_MODE,
            &mut eager_pages,
            &mut demand_pages,
            &mut all_mappings,
            &mut demand_segments,
            &mut pt_frames,
            0,
        )
        .expect("pure-BSS main ELF should load demand-zero");
        let interp_charged = load_single_elf_segments(
            interp_elf.as_slice(),
            &interp,
            EXECVE_BSS_MODE,
            &mut eager_pages,
            &mut demand_pages,
            &mut all_mappings,
            &mut demand_segments,
            &mut pt_frames,
            0,
        )
        .expect("pure-BSS interpreter ELF should load demand-zero");

        assert_eq!(main_charged, 0);
        assert_eq!(interp_charged, 0);
        assert_eq!(demand_pages, 7);
        assert!(all_mappings.is_empty() && pt_frames.is_empty());
        assert_eq!(demand_segments.len(), 2);

        // 3. ElfLoadResult::demand_virtual_pages aggregates across all segments
        //    and feeds MmState RLIMIT_AS accounting cleanly across fault-in.
        let load_res = ElfLoadResult {
            entry: (USER_BASE + 0x100) as u64,
            interp_entry: Some((INTERP_LOAD_BASE + 0x100) as u64),
            interp_base: INTERP_LOAD_BASE as u64,
            user_stack_top: USER_STACK_TOP,
            stack_top: USER_STACK_TOP,
            stack_floor: USER_STACK_TOP - USER_STACK_EAGER_SIZE as u64,
            vvar_va: 0,
            vdso_va: 0,
            brk_start: USER_BASE + 4 * PAGE_SIZE,
            charged_bytes: USER_STACK_EAGER_SIZE as u64,
            pt_frames: Vec::new(),
            phdr: 0,
            phent: 56,
            phnum: 1,
            loaded_segments: layout.ranges,
            demand_segments,
        };
        assert_eq!(load_res.demand_virtual_pages(), 7);

        let mut mm = crate::process::MmState::new(0x1000_0000);
        mm.elf_charged_bytes = load_res.charged_bytes;
        mm.elf_unfaulted_pages = load_res.demand_virtual_pages();
        let initial_as = mm.elf_as_bytes();
        assert_eq!(initial_as, (USER_STACK_EAGER_SIZE + 7 * PAGE_SIZE) as u64);
        for _ in 0..7 {
            mm.commit_elf_demand_page_charge(true);
            assert_eq!(mm.elf_as_bytes(), initial_as);
        }
        assert_eq!(mm.elf_unfaulted_pages, 0);
        assert_eq!(mm.elf_charged_bytes, initial_as);
    }

    #[test]
    fn elf_segment_and_total_page_budgets() {
        assert_eq!(MAX_ELF_SEGMENT_PAGES, 65536);
        assert_eq!(MAX_ELF_TOTAL_PAGES, 131072);

        // 2 MiB (512 pages) and 256 MiB (65536 pages) segments are now accepted.
        assert_eq!(check_segment_page_budget(512, 0).unwrap(), 512);
        assert_eq!(
            check_segment_page_budget(MAX_ELF_SEGMENT_PAGES, 0).unwrap(),
            MAX_ELF_SEGMENT_PAGES
        );
        // Two 64 MiB segments fit within the 128 MiB aggregate cap.
        assert_eq!(
            check_segment_page_budget(MAX_ELF_SEGMENT_PAGES, MAX_ELF_SEGMENT_PAGES).unwrap(),
            MAX_ELF_TOTAL_PAGES
        );
        // Single segment > 64 MiB is rejected.
        assert!(matches!(
            check_segment_page_budget(MAX_ELF_SEGMENT_PAGES + 1, 0),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
        // Aggregate > 128 MiB is rejected.
        assert!(matches!(
            check_segment_page_budget(1, MAX_ELF_TOTAL_PAGES),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
    }

    #[test]
    fn validate_large_elf_and_phdr_bounds() {
        let len = 300 * 1024;
        let bytes = build_synthetic_elf64(len, USER_BASE as u64, len as u64, 2 * 1024 * 1024);
        let img = ExecImage::from_vec(bytes);
        validate_exec_image(&img).expect("300 KiB ELF with 2 MiB PT_LOAD must validate");

        let hdr = parse_and_validate_elf64_header(&img).expect("header parses");
        let phdrs = Elf64PhdrTable::read_from_source(&img, &hdr).expect("phdrs parse");
        let phdr_va = compute_phdr_va_from_phdrs(&phdrs, &hdr, 0);
        assert_eq!(phdr_va, USER_BASE as u64 + 64);

        // Bad e_phentsize and unaligned e_phoff still fail closed.
        let mut bad_entsize = build_synthetic_elf64(256, USER_BASE as u64, 256, 4096);
        bad_entsize[54..56].copy_from_slice(&52u16.to_le_bytes());
        assert!(matches!(
            validate_elf_image(&bad_entsize),
            Err(ElfLoadError::OutOfBounds)
        ));

        let mut bad_align = build_synthetic_elf64(256, USER_BASE as u64, 256, 4096);
        bad_align[32..40].copy_from_slice(&66u64.to_le_bytes());
        assert!(matches!(
            validate_elf_image(&bad_align),
            Err(ElfLoadError::OutOfBounds)
        ));
    }

    #[test]
    fn exec_preflight_rejects_bad_loads_and_entry_before_resolving_or_draining() {
        let valid = build_synthetic_elf64(PAGE_SIZE, USER_BASE as u64, 512, 1024);
        let reject = |bytes: Vec<u8>| {
            assert!(validate_elf_image(&bytes).is_err());
            let image = ExecImage::from_vec(bytes);
            assert!(matches!(
                prepare_exec_source(&image, |_| panic!(
                    "invalid executable reached interpreter lookup"
                )),
                Err(SyscallError::ENOEXEC)
            ));
        };
        let ph = ELF64_EHDR_SIZE;
        for (offset, value) in [
            (ph + 32, 1025),            // filesz > memsz
            (ph + 40, 0),               // nonzero filesz with empty memory
            (ph + 8, PAGE_SIZE as u64), // file end out of bounds
            (ph + 8, u64::MAX),         // file end overflow
            (ph + 16, 0),               // below mmap_min_addr
            (ph + 16, user_mapping_reserved_window().0 as u64),
            (ph + 16, u64::MAX - 511), // memory end overflow
            (ph + 40, (MAX_ELF_SEGMENT_PAGES * PAGE_SIZE + 1) as u64),
            (ph + 48, 3), // invalid p_align
            (ph + 8, 1),  // incongruent p_offset
            (24, (USER_BASE - 1) as u64),
            (24, (USER_BASE + 1024) as u64), // page padding
            (24, u64::MAX),
        ] {
            let mut bytes = valid.clone();
            bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            reject(bytes);
        }
        for flags in [4u32, 4 | ELF64_PF_X | ELF64_PF_W] {
            let mut bytes = valid.clone();
            bytes[ph + 4..ph + 8].copy_from_slice(&flags.to_le_bytes());
            reject(bytes);
        }
        let mut empty = valid.clone();
        empty[56..58].copy_from_slice(&0u16.to_le_bytes());
        reject(empty);

        // Disjoint byte spans still overlap at page granularity.
        let mut overlap = valid.clone();
        overlap[56..58].copy_from_slice(&2u16.to_le_bytes());
        let next = ph + ELF64_PHDR_SIZE;
        overlap.copy_within(ph..next, next);
        overlap[next + 16..next + 24].copy_from_slice(&((USER_BASE + 1024) as u64).to_le_bytes());
        overlap[next + 48..next + 56].copy_from_slice(&1u64.to_le_bytes());
        assert!(matches!(
            validate_elf_image(&overlap),
            Err(ElfLoadError::OverlappingSegments)
        ));
        reject(overlap);

        let mut many = valid;
        many[56..58].copy_from_slice(&((MAX_ELF_LOAD_SEGMENTS + 1) as u16).to_le_bytes());
        for i in 1..=MAX_ELF_LOAD_SEGMENTS {
            let start = ph + i * ELF64_PHDR_SIZE;
            many.copy_within(ph..next, start);
            many[start + 16..start + 24]
                .copy_from_slice(&((USER_BASE + i * PAGE_SIZE) as u64).to_le_bytes());
        }
        assert!(matches!(
            validate_elf_image(&many),
            Err(ElfLoadError::TooManySegments)
        ));
        reject(many);
    }

    #[test]
    fn exec_preflight_checks_resolved_interp_and_combined_layout() {
        let mut main = build_synthetic_elf64(512, USER_BASE as u64, 512, PAGE_SIZE as u64);
        main[56..58].copy_from_slice(&2u16.to_le_bytes());
        let i = ELF64_EHDR_SIZE + ELF64_PHDR_SIZE;
        main[i..i + 4].copy_from_slice(&ELF64_PT_INTERP.to_le_bytes());
        main[i + 8..i + 16].copy_from_slice(&256u64.to_le_bytes());
        main[i + 32..i + 40].copy_from_slice(&4u64.to_le_bytes());
        main[256..260].copy_from_slice(b"/ld\0");
        let image = ExecImage::from_vec(main.clone());
        let interp = build_synthetic_elf64(512, INTERP_LOAD_BASE as u64, 512, PAGE_SIZE as u64);
        let check = |bytes| {
            prepare_exec_source(&image, |path| {
                assert_eq!(path, "/ld");
                Ok(ExecImage::from_vec(bytes))
            })
        };
        let (plan, _) = check(interp.clone()).expect("disjoint main and interpreter");
        assert_eq!(plan.loaded_segments.len(), 2);
        assert_eq!(
            plan.interp.unwrap().entry,
            (INTERP_LOAD_BASE + 0x100) as u64
        );
        assert!(matches!(
            prepare_exec_source(&image, |_| Err(SyscallError::ENOENT)),
            Err(SyscallError::ENOENT)
        ));

        let mut bad = interp.clone();
        bad[ELF64_EHDR_SIZE + 40..ELF64_EHDR_SIZE + 48].copy_from_slice(&1u64.to_le_bytes());
        assert!(matches!(check(bad), Err(SyscallError::ENOEXEC)));
        let mut foreign_entry = interp;
        foreign_entry[24..32].copy_from_slice(&((USER_BASE + 0x100) as u64).to_le_bytes());
        assert!(matches!(check(foreign_entry), Err(SyscallError::ENOEXEC)));
        let colliding = build_synthetic_elf64(512, USER_BASE as u64, 512, PAGE_SIZE as u64);
        assert!(matches!(check(colliding), Err(SyscallError::ENOEXEC)));
        assert!(matches!(check(main.clone()), Err(SyscallError::ENOEXEC))); // nested PT_INTERP

        let mut duplicate = main.clone();
        duplicate[56..58].copy_from_slice(&3u16.to_le_bytes());
        duplicate.copy_within(i..i + ELF64_PHDR_SIZE, i + ELF64_PHDR_SIZE);
        assert!(matches!(
            validate_elf_image(&duplicate),
            Err(ElfLoadError::InvalidSegment)
        ));
        main[259] = b'x';
        assert!(matches!(
            validate_elf_image(&main),
            Err(ElfLoadError::InvalidSegment)
        ));
    }

    #[test]
    fn pie_et_dyn_and_pt_interp_parser_contract() {
        // Build an ET_DYN PIE image with PT_LOAD at vaddr=0 and PT_INTERP pointing
        // to `/lib/ld-musl-x86_64.so.1\0`.
        let interp = b"/lib/ld-musl-x86_64.so.1\0";
        let mut buf = alloc::vec![0u8; 512];
        buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        buf[4] = ELF64_CLASS_64;
        buf[5] = ELF64_DATA_LSB;
        buf[6] = 1;
        buf[16..18].copy_from_slice(&ELF64_ET_DYN.to_le_bytes());
        buf[18..20].copy_from_slice(&ELF64_EM_X86_64.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        buf[24..32].copy_from_slice(&0x180u64.to_le_bytes()); // e_entry (relative to 0)
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        buf[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes());
        buf[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes());
        buf[56..58].copy_from_slice(&2u16.to_le_bytes()); // 2 phdrs: PT_LOAD + PT_INTERP

        // phdr 0: PT_LOAD covering [0..512) at p_vaddr=0
        let ph0 = &mut buf[64..64 + ELF64_PHDR_SIZE];
        ph0[0..4].copy_from_slice(&ELF64_PT_LOAD.to_le_bytes());
        ph0[4..8].copy_from_slice(&(4u32 | ELF64_PF_X).to_le_bytes());
        ph0[8..16].copy_from_slice(&0u64.to_le_bytes());
        ph0[16..24].copy_from_slice(&0u64.to_le_bytes());
        ph0[32..40].copy_from_slice(&512u64.to_le_bytes());
        ph0[40..48].copy_from_slice(&4096u64.to_le_bytes());

        // phdr 1: PT_INTERP at offset 256
        let ph1 = &mut buf[64 + ELF64_PHDR_SIZE..64 + 2 * ELF64_PHDR_SIZE];
        ph1[0..4].copy_from_slice(&ELF64_PT_INTERP.to_le_bytes());
        ph1[4..8].copy_from_slice(&4u32.to_le_bytes());
        ph1[8..16].copy_from_slice(&256u64.to_le_bytes());
        ph1[16..24].copy_from_slice(&256u64.to_le_bytes());
        ph1[32..40].copy_from_slice(&(interp.len() as u64).to_le_bytes());
        ph1[40..48].copy_from_slice(&(interp.len() as u64).to_le_bytes());
        buf[256..256 + interp.len()].copy_from_slice(interp);

        let img = ExecImage::from_vec(buf.clone());
        validate_exec_image(&img).expect("ET_DYN PIE image must validate");
        assert_eq!(
            parse_elf_interp(&img).expect("PT_INTERP must parse"),
            Some(alloc::string::String::from("/lib/ld-musl-x86_64.so.1"))
        );

        let hdr = parse_and_validate_elf64_header(&img).unwrap();
        let pie_bias = compute_load_bias(hdr.e_type, false);
        let interp_bias = compute_load_bias(hdr.e_type, true);
        assert_eq!(pie_bias, PIE_LOAD_BASE);
        assert_eq!(interp_bias, INTERP_LOAD_BASE);
        assert_eq!(compute_load_bias(ELF64_ET_EXEC, false), 0);
        let phdrs = Elf64PhdrTable::read_from_source(&img, &hdr).unwrap();
        assert_eq!(
            compute_phdr_va_from_phdrs(&phdrs, &hdr, pie_bias as u64),
            PIE_LOAD_BASE as u64 + 64
        );

        // Embedded NUL inside PT_INTERP path must fail closed.
        let mut bad_nul = buf.clone();
        bad_nul[260] = 0;
        assert!(matches!(
            parse_elf_interp_source(&bad_nul[..]),
            Err(ElfLoadError::InvalidSegment)
        ));

        // Oversized PT_INTERP (> MAX_ELF_INTERP_PATH_LEN) must fail closed.
        let mut bad_len = buf;
        let ph1 = &mut bad_len[64 + ELF64_PHDR_SIZE..64 + 2 * ELF64_PHDR_SIZE];
        ph1[32..40].copy_from_slice(&((MAX_ELF_INTERP_PATH_LEN + 1) as u64).to_le_bytes());
        assert!(matches!(
            parse_elf_interp_source(&bad_len[..]),
            Err(ElfLoadError::OutOfBounds)
        ));
    }

    #[test]
    fn demand_elf_page_slice_and_file_backing_streaming() {
        // 1. Verify compute_elf_page_slice across all 4 boundary cases:
        //    seg_vaddr = 0x401234, file_offset = 0x234, filesz = 0x2200 (ends at 0x403434)
        let seg_vaddr = 0x40_1234usize;
        let file_off = 0x234u64;
        let filesz = 0x2200usize;

        // First page [0x401000, 0x402000): unaligned start at dst_off = 0x234
        assert_eq!(
            compute_elf_page_slice(seg_vaddr, file_off, filesz, 0x40_1000),
            Some((0x234, 0x234, 0x1000 - 0x234))
        );
        // Interior page [0x402000, 0x403000): full 4 KiB page
        assert_eq!(
            compute_elf_page_slice(seg_vaddr, file_off, filesz, 0x40_2000),
            Some((0, 0x1000, 0x1000))
        );
        // Tail page [0x403000, 0x404000): partial file bytes [0..0x434), rest BSS zero
        assert_eq!(
            compute_elf_page_slice(seg_vaddr, file_off, filesz, 0x40_3000),
            Some((0, 0x2000, 0x434))
        );
        // Pure BSS page [0x404000, 0x405000): no file I/O required
        assert_eq!(
            compute_elf_page_slice(seg_vaddr, file_off, filesz, 0x40_4000),
            None
        );

        // 2. Verify ExecImage::from_file_backing streaming + prefix + ELF validation
        struct MemBacking {
            data: Vec<u8>,
        }
        impl crate::process::MmapFileBacking for MemBacking {
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError> {
                let off = usize::try_from(offset).map_err(|_| SyscallError::EINVAL)?;
                if off >= self.data.len() {
                    return Ok(0);
                }
                let avail = (self.data.len() - off).min(buf.len());
                buf[..avail].copy_from_slice(&self.data[off..off + avail]);
                Ok(avail)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(self.data.len() as u64)
            }
            fn dev_ino(&self) -> (u64, u64) {
                (7, 42)
            }
            fn is_writable(&self) -> bool {
                false
            }
            fn allows_exec(&self) -> bool {
                true
            }
        }

        let total_len = 96 * 1024;
        let mut raw =
            build_synthetic_elf64(total_len, USER_BASE as u64, total_len as u64, 128 * 1024);
        // Stamp deterministic pattern across prefix boundary (4096) and tail (90 KiB)
        for (i, b) in raw.iter_mut().enumerate().skip(256) {
            *b = ((i * 31) ^ (i >> 8)) as u8;
        }
        let prefix = raw[..4096].to_vec();
        let backing: Arc<dyn crate::process::MmapFileBacking> =
            Arc::new(MemBacking { data: raw.clone() });
        let img = ExecImage::from_file_backing(
            Arc::clone(&backing),
            total_len,
            prefix,
            ExecSetid::default(),
        )
        .expect("from_file_backing must succeed");
        assert!(img.is_file_backed());
        assert_eq!(img.len(), total_len);
        assert_eq!(img.prefix_slice(16), &raw[..16]);
        assert!(img.demand_file_backing().is_some());

        // Validate ELF header & phdrs directly via streaming ElfImageSource
        validate_exec_image(&img).expect("file-backed ELF image must validate");

        // Read strictly inside prefix, straddling 4096, and deep in the tail
        let mut tmp = [0u8; 256];
        img.read_at(4000, &mut tmp).expect("straddling prefix read");
        assert_eq!(&tmp[..], &raw[4000..4256]);
        img.read_at(90 * 1024, &mut tmp).expect("tail read");
        assert_eq!(&tmp[..], &raw[90 * 1024..90 * 1024 + 256]);
        assert!(matches!(
            img.read_at(total_len - 16, &mut tmp),
            Err(ElfLoadError::OutOfBounds)
        ));

        // Verify DemandElfSegment active counter lifecycle
        let _counter_guard = DEMAND_ELF_COUNTER_TEST_LOCK.lock();
        let before = ACTIVE_DEMAND_ELF_SEGMENTS.load(core::sync::atomic::Ordering::Relaxed);
        {
            let seg = DemandElfSegment::new(
                USER_BASE,
                USER_BASE + 128 * 1024,
                USER_BASE,
                0,
                total_len,
                true,
                false,
                true,
                Arc::clone(&backing),
            );
            assert!(has_active_demand_elf());
            assert_eq!(
                ACTIVE_DEMAND_ELF_SEGMENTS.load(core::sync::atomic::Ordering::Relaxed),
                before + 1
            );
            let cloned = seg.clone();
            assert_eq!(
                ACTIVE_DEMAND_ELF_SEGMENTS.load(core::sync::atomic::Ordering::Relaxed),
                before + 2
            );
            drop(cloned);
            drop(seg);
        }
        assert_eq!(
            ACTIVE_DEMAND_ELF_SEGMENTS.load(core::sync::atomic::Ordering::Relaxed),
            before
        );
    }

    #[test]
    fn file_backed_exec_allows_large_demand_binaries_and_caps_eager() {
        struct DummyBacking {
            size: u64,
        }
        impl crate::process::MmapFileBacking for DummyBacking {
            fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, SyscallError> {
                Ok(0)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(self.size)
            }
            fn dev_ino(&self) -> (u64, u64) {
                (9, 99)
            }
            fn is_writable(&self) -> bool {
                false
            }
            fn allows_exec(&self) -> bool {
                true
            }
        }

        // 300 MiB (larger than 256 MiB eager limit, matching ~294 MiB @openai/codex)
        // and full 4 GiB demand-paged executables are accepted with O(1) prefix RAM.
        let size_300m = 300 * 1024 * 1024;
        let backing_300m: Arc<dyn crate::process::MmapFileBacking> = Arc::new(DummyBacking {
            size: size_300m as u64,
        });
        let img_300m = ExecImage::from_file_backing(
            backing_300m,
            size_300m,
            alloc::vec![0u8; 64],
            ExecSetid::default(),
        )
        .expect("300 MiB file-backed demand exec must succeed");
        assert_eq!(img_300m.len(), size_300m);

        let backing_4g: Arc<dyn crate::process::MmapFileBacking> = Arc::new(DummyBacking {
            size: MAX_FILE_BACKED_EXEC_IMAGE_BYTES as u64,
        });
        assert!(ExecImage::from_file_backing(
            Arc::clone(&backing_4g),
            MAX_FILE_BACKED_EXEC_IMAGE_BYTES,
            alloc::vec![0u8; 64],
            ExecSetid::default(),
        )
        .is_ok());
        assert_eq!(
            ExecImage::from_file_backing(
                backing_4g,
                MAX_FILE_BACKED_EXEC_IMAGE_BYTES + 1,
                alloc::vec![0u8; 64],
                ExecSetid::default(),
            )
            .unwrap_err(),
            SyscallError::E2BIG
        );

        // Demand segment budget allows 300 MiB (76800 pages) and up to 4 GiB / 8 GiB total,
        // while eager budget keeps the 256 MiB / 512 MiB physical-RAM caps intact.
        let pages_300m = size_300m / PAGE_SIZE;
        assert_eq!(
            check_demand_segment_page_budget(pages_300m, 0).unwrap(),
            pages_300m
        );
        assert_eq!(
            check_demand_segment_page_budget(
                MAX_DEMAND_ELF_SEGMENT_PAGES,
                MAX_DEMAND_ELF_SEGMENT_PAGES
            )
            .unwrap(),
            MAX_DEMAND_ELF_TOTAL_PAGES
        );
        assert!(matches!(
            check_demand_segment_page_budget(MAX_DEMAND_ELF_SEGMENT_PAGES + 1, 0),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
        assert!(matches!(
            check_demand_segment_page_budget(1, MAX_DEMAND_ELF_TOTAL_PAGES),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
        assert!(matches!(
            check_segment_page_budget(pages_300m, 0),
            Err(ElfLoadError::SegmentOutOfRange)
        ));
    }

    #[test]
    fn phdr_table_above_64kib_rejected_and_valid_table_read_once() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        mm::publish_heap_budgets();

        struct CountingBacking {
            data: Vec<u8>,
            reads: AtomicUsize,
        }
        impl crate::process::MmapFileBacking for CountingBacking {
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError> {
                // lint-fetch-add: allow (test read counter)
                self.reads.fetch_add(1, Ordering::Relaxed);
                let off = offset as usize;
                if off >= self.data.len() {
                    return Ok(0);
                }
                let avail = core::cmp::min(buf.len(), self.data.len() - off);
                buf[..avail].copy_from_slice(&self.data[off..off + avail]);
                Ok(avail)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(self.data.len() as u64)
            }
            fn dev_ino(&self) -> (u64, u64) {
                (7, 77)
            }
            fn is_writable(&self) -> bool {
                false
            }
            fn allows_exec(&self) -> bool {
                true
            }
        }

        fn build_elf_with_phdrs(phoff: usize, phnum: u16) -> Vec<u8> {
            let table_bytes = (phnum as usize) * ELF64_PHDR_SIZE;
            let total_len = (phoff + table_bytes + PAGE_SIZE).max(8192);
            let mut raw = alloc::vec![0u8; total_len];
            raw[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
            raw[4] = ELF64_CLASS_64;
            raw[5] = ELF64_DATA_LSB;
            raw[6] = 1;
            raw[16..18].copy_from_slice(&ELF64_ET_EXEC.to_le_bytes());
            raw[18..20].copy_from_slice(&ELF64_EM_X86_64.to_le_bytes());
            raw[20..24].copy_from_slice(&1u32.to_le_bytes());
            raw[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes());
            raw[24..32].copy_from_slice(&(USER_BASE as u64 + 0x1000).to_le_bytes());
            raw[32..40].copy_from_slice(&(phoff as u64).to_le_bytes());
            raw[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes());
            raw[56..58].copy_from_slice(&phnum.to_le_bytes());
            if phnum > 0 {
                // Place one valid PT_LOAD covering [0, total_len) in slot 0;
                // remaining slots stay PT_NULL (0).
                let p = &mut raw[phoff..phoff + ELF64_PHDR_SIZE];
                p[0..4].copy_from_slice(&ELF64_PT_LOAD.to_le_bytes());
                p[4..8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
                p[8..16].copy_from_slice(&0u64.to_le_bytes());
                p[16..24].copy_from_slice(&(USER_BASE as u64).to_le_bytes());
                p[32..40].copy_from_slice(&(total_len as u64).to_le_bytes());
                p[40..48].copy_from_slice(&(total_len as u64).to_le_bytes());
            }
            raw
        }

        // 1) A phdr table exceeding 64 KiB (1,171 * 56 = 65,576 B) must be
        //    rejected with TooManySegments before performing any backing reads.
        let over_phnum = ((MAX_ELF_PHDR_TABLE_BYTES / ELF64_PHDR_SIZE) + 1) as u16;
        let over_raw = build_elf_with_phdrs(PAGE_SIZE, over_phnum);
        let over_prefix = over_raw[..PAGE_SIZE].to_vec();
        let over_len = over_raw.len();
        let over_backing = Arc::new(CountingBacking {
            data: over_raw,
            reads: AtomicUsize::new(0),
        });
        let over_img = ExecImage::from_file_backing(
            Arc::clone(&over_backing) as Arc<dyn crate::process::MmapFileBacking>,
            over_len,
            over_prefix,
            ExecSetid::default(),
        )
        .expect("from_file_backing over_img");
        assert!(matches!(
            validate_exec_image(&over_img),
            Err(ElfLoadError::TooManySegments)
        ));
        assert!(matches!(
            parse_elf_interp(&over_img),
            Err(ElfLoadError::TooManySegments)
        ));
        assert_eq!(
            over_backing.reads.load(Ordering::Relaxed),
            0,
            "oversized phdr table must be rejected from header before any backing read"
        );

        // 2) A valid ELF with 1,000 phdrs (56,000 B <= 64 KiB) placed past the
        //    4 KiB prefix validates cleanly and reads the phdr table in ONE
        //    backing read (instead of 4 * 1,000 = 4,000 56-byte reads).
        let valid_raw = build_elf_with_phdrs(PAGE_SIZE, 1000);
        let valid_prefix = valid_raw[..PAGE_SIZE].to_vec();
        let valid_len = valid_raw.len();
        let valid_backing = Arc::new(CountingBacking {
            data: valid_raw,
            reads: AtomicUsize::new(0),
        });
        let valid_img = ExecImage::from_file_backing(
            Arc::clone(&valid_backing) as Arc<dyn crate::process::MmapFileBacking>,
            valid_len,
            valid_prefix,
            ExecSetid::default(),
        )
        .expect("from_file_backing valid_img");
        validate_exec_image(&valid_img).expect("1000-phdr ELF must validate");
        assert_eq!(
            valid_backing.reads.load(Ordering::Relaxed),
            1,
            "validate_exec_image must read the entire phdr table in a single backing read"
        );
        assert_eq!(
            parse_elf_interp(&valid_img).expect("parse_elf_interp"),
            None
        );
        assert_eq!(
            valid_backing.reads.load(Ordering::Relaxed),
            2,
            "parse_elf_interp must also read the entire phdr table in a single backing read"
        );

        // Verify AT_PHDR computation matches expected VA (USER_BASE + PAGE_SIZE).
        let hdr = parse_and_validate_elf64_header(&valid_img).expect("hdr");
        let phdrs = Elf64PhdrTable::read_from_source(&valid_img, &hdr).expect("phdrs");
        assert_eq!(
            compute_phdr_va_from_phdrs(&phdrs, &hdr, 0),
            USER_BASE as u64 + PAGE_SIZE as u64
        );
    }

    #[test]
    fn shared_exec_frames_caches_ima_sha256_and_yields_every_256k() {
        // 600 KiB = 150 pages -> yields after page 64 and page 128 (2 yield points).
        let payload = alloc::vec![0xA5u8; 150 * PAGE_SIZE];
        let expected = audit::crypto::sha256_digest(&payload);
        let img1 = ExecImage::from_shared_bytes_for_test(payload);
        let img2 = img1
            .try_clone_shared_with_setid(ExecSetid::default())
            .expect("clone shared image");

        let before = ima_full_hash_count();
        let mut yields_first = 0usize;
        let d1 = img1
            .ima_sha256_with_yield(|| {
                yields_first += 1;
                Ok(())
            })
            .expect("first IMA hash");
        assert_eq!(d1, expected);
        assert_eq!(yields_first, 2, "150 pages must yield at 64 and 128 chunks");
        assert_eq!(ima_full_hash_count(), before + 1);

        // Second exec sharing the exact same SharedExecFrames must hit the cached
        // digest with zero hashing and zero yield calls.
        let mut yields_second = 0usize;
        let d2 = img2
            .ima_sha256_with_yield(|| {
                yields_second += 1;
                Ok(())
            })
            .expect("cached IMA hash");
        assert_eq!(d2, expected);
        assert_eq!(yields_second, 0);
        assert_eq!(
            ima_full_hash_count(),
            before + 1,
            "second exec on cached SharedExecFrames must not re-hash"
        );

        // Aborting on a fatal signal at a yield point must NOT poison the cache.
        let img_abort = ExecImage::from_shared_bytes_for_test(alloc::vec![0x3Cu8; 100 * PAGE_SIZE]);
        assert_eq!(
            img_abort.ima_sha256_with_yield(|| Err(SyscallError::EINTR)),
            Err(SyscallError::EINTR)
        );
        let after_abort = ima_full_hash_count();
        let mut yields_retry = 0usize;
        let d_retry = img_abort
            .ima_sha256_with_yield(|| {
                yields_retry += 1;
                Ok(())
            })
            .expect("retry after abort");
        assert_eq!(
            d_retry,
            audit::crypto::sha256_digest(&alloc::vec![0x3Cu8; 100 * PAGE_SIZE])
        );
        assert_eq!(yields_retry, 1);
        assert_eq!(ima_full_hash_count(), after_abort + 1);
    }
}
