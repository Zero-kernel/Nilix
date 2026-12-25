// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Zero-kernel Contributors

//! Regression tests for OverlayFS standalone copy-up staging and merged
//! `readdir` / `getdents` snapshot consistency (PR #652 / Issue #466).

extern crate std;

use super::*;
use crate::ramfs::RamFs;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use spin::Mutex as SpinMutex;

// lint-fallible-fn: INFALLIBLE-OK(host test-only layer list builder)
fn test_layers(items: &[OverlayLayer]) -> AdmittedVec<OverlayLayer> {
    let mut out = AdmittedVec::new(HeapClass::Vfs);
    for item in items {
        out.try_push(item.clone())
            .map_err(|(err, _)| err)
            .expect("push layer");
    }
    out
}

// lint-fallible-fn: INFALLIBLE-OK(host test-only bounded synchronization wait helper)
fn wait_for_gate(flag: &AtomicBool, release: &AtomicBool, label: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !flag.load(Ordering::Acquire) {
        if std::time::Instant::now() >= deadline {
            release.store(true, Ordering::Release);
            panic!("timed out waiting for test gate: {}", label);
        }
        std::thread::yield_now();
    }
}

// lint-fallible-fn: INFALLIBLE-OK(host test-only RamFs dir helper)
fn make_dir(fs: &Arc<RamFs>, parent: &Arc<dyn Inode>, name: &str) -> Arc<dyn Inode> {
    let guard = crate::topology::write();
    let ctx = guard.setup(0, 0);
    fs.create(parent, name, FileMode::directory(0o755), &ctx)
        .expect("create dir")
}

/// Fault- and gate-injecting lower regular file used to deterministically pause
/// `copy_up_data_standalone` in Phase 2 (outside `topology::write()`).
struct ControllableLowerFile {
    fs_id: u64,
    ino: u64,
    payload: Vec<u8>,
    /// Pause ONLY the first `read_at` call when `gate_first_read` is true, so a
    /// concurrent `link()` calling `copy_up_full_with_context` under
    /// `topology::write()` does not block on the same gate.
    gate_first_read: AtomicBool,
    entered_gate: Arc<AtomicBool>,
    release_gate: Arc<AtomicBool>,
    fail_gated_read: Arc<AtomicBool>,
    read_calls: AtomicUsize,
}

impl Inode for ControllableLowerFile {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_file(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: self.payload.len() as u64,
            blksize: 4096,
            blocks: ((self.payload.len() as u64) + 511) / 512,
            atime: crate::types::TimeSpec::new(100, 0),
            mtime: crate::types::TimeSpec::new(200, 0),
            ctime: crate::types::TimeSpec::new(200, 0),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        // lint-fetch-add: allow (host test read call counter)
        self.read_calls.fetch_add(1, Ordering::AcqRel);
        if self.gate_first_read.swap(false, Ordering::AcqRel) {
            self.entered_gate.store(true, Ordering::Release);
            while !self.release_gate.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            if self.fail_gated_read.load(Ordering::Acquire) {
                return Err(FsError::Interrupted);
            }
        }
        let off = usize::try_from(offset).unwrap_or(self.payload.len());
        if off >= self.payload.len() {
            return Ok(0);
        }
        let take = buf.len().min(self.payload.len() - off);
        buf[..take].copy_from_slice(&self.payload[off..off + take]);
        Ok(take)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::ReadOnly)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct SingleFileLowerRoot {
    fs_id: u64,
    file_name: &'static str,
    file: Arc<ControllableLowerFile>,
}

impl Inode for SingleFileLowerRoot {
    fn ino(&self) -> u64 {
        1
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 1,
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: crate::types::TimeSpec::new(0, 0),
            mtime: crate::types::TimeSpec::new(0, 0),
            ctime: crate::types::TimeSpec::new(0, 0),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        match offset {
            0 => Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name(".")?,
                    ino: 1,
                    file_type: FileType::Directory,
                },
            ))),
            1 => Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("..")?,
                    ino: 1,
                    file_type: FileType::Directory,
                },
            ))),
            2 => Ok(Some((
                3,
                DirEntry {
                    name: crate::types::try_dirent_name(self.file_name)?,
                    ino: self.file.ino,
                    file_type: FileType::Regular,
                },
            ))),
            _ => Ok(None),
        }
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct SingleFileLowerFs {
    fs_id: u64,
    root: Arc<SingleFileLowerRoot>,
}

impl FileSystem for SingleFileLowerFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "controllable_lower"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if parent.ino() == 1 && name == self.root.file_name {
            return Ok(self.root.file.clone());
        }
        Err(FsError::NotFound)
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _ctx: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }
}

/// Dynamic lower directory simulating a pseudo-filesystem like `procfs` whose
/// entries change independently of any OverlayFS mutation generation.
struct DynamicLowerDir {
    fs_id: u64,
    entries: SpinMutex<Vec<(String, u64)>>,
}

impl Inode for DynamicLowerDir {
    fn ino(&self) -> u64 {
        1
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 1,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: crate::types::TimeSpec::new(0, 0),
            mtime: crate::types::TimeSpec::new(0, 0),
            ctime: crate::types::TimeSpec::new(0, 0),
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name(".")?,
                    ino: 1,
                    file_type: FileType::Directory,
                },
            )));
        }
        if offset == 1 {
            return Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("..")?,
                    ino: 1,
                    file_type: FileType::Directory,
                },
            )));
        }
        let entries = self.entries.lock();
        let idx = offset - 2;
        if let Some((name, ino)) = entries.get(idx) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name.as_str())?,
                    ino: *ino,
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }

    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct DynamicLowerFs {
    fs_id: u64,
    root: Arc<DynamicLowerDir>,
}

impl FileSystem for DynamicLowerFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "proc"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }

    fn lookup(&self, _parent: &Arc<dyn Inode>, _name: &str) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::NotFound)
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _ctx: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }
}

/// Wrapper around a RamFs root directory that pauses mid-`readdir` right after
/// emitting the first real entry so a concurrent overlay `unlink` shifts the
/// RamFS BTreeMap iterator before the next `readdir` call.
struct GatedReaddirWrapper {
    inner: Arc<dyn Inode>,
    arm_gate: AtomicBool,
    entered_mid_scan: Arc<AtomicBool>,
    release_mid_scan: Arc<AtomicBool>,
}

impl Inode for GatedReaddirWrapper {
    fn ino(&self) -> u64 {
        self.inner.ino()
    }

    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn is_dir(&self) -> bool {
        self.inner.is_dir()
    }

    fn stat(&self) -> Result<Stat, FsError> {
        self.inner.stat()
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        self.inner.clone().open(flags, prepared)
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let res = self.inner.readdir(offset)?;
        // Pause right after returning the first real entry (offset == 2).
        if offset == 2 && self.arm_gate.swap(false, Ordering::AcqRel) {
            self.entered_mid_scan.store(true, Ordering::Release);
            while !self.release_mid_scan.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        }
        Ok(res)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        self.inner.read_at(offset, buf)
    }

    fn write_at(&self, offset: u64, data: &[u8]) -> Result<usize, FsError> {
        self.inner.write_at(offset, data)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Delegating filesystem wrapper around `RamFs` that unwraps `GatedReaddirWrapper`
/// on `create`/`unlink`/`lookup`/`rename`/`link`/`symlink` while preserving
/// `RamFs`'s `fs_id()` and upper-layer capabilities.
struct GatedUpperFs {
    inner: Arc<RamFs>,
}

impl GatedUpperFs {
    fn unwrap_inode<'a>(inode: &'a Arc<dyn Inode>) -> &'a Arc<dyn Inode> {
        if let Some(w) = inode.as_any().downcast_ref::<GatedReaddirWrapper>() {
            &w.inner
        } else {
            inode
        }
    }
}

impl FileSystem for GatedUpperFs {
    fn fs_id(&self) -> u64 {
        self.inner.fs_id()
    }

    fn fs_type(&self) -> &'static str {
        self.inner.fs_type()
    }

    fn supports_in_memory_xattr(&self) -> bool {
        self.inner.supports_in_memory_xattr()
    }

    fn supports_overlay_upper(&self) -> bool {
        self.inner.supports_overlay_upper()
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        self.inner.root_inode()
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        self.inner.lookup(Self::unwrap_inode(parent), name)
    }

    fn create(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        mode: FileMode,
        ctx: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.inner
            .create(Self::unwrap_inode(parent), name, mode, ctx)
    }

    fn unlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        expected_ino: u64,
        must_be_dir: Option<bool>,
        ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.inner.unlink(
            Self::unwrap_inode(parent),
            name,
            expected_ino,
            must_be_dir,
            ctx,
        )
    }

    fn rename(
        &self,
        old_parent: &Arc<dyn Inode>,
        old_name: &str,
        new_parent: &Arc<dyn Inode>,
        new_name: &str,
        noreplace: bool,
        expected_src_ino: u64,
        expected_dest_ino: Option<u64>,
        ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.inner.rename(
            Self::unwrap_inode(old_parent),
            old_name,
            Self::unwrap_inode(new_parent),
            new_name,
            noreplace,
            expected_src_ino,
            expected_dest_ino,
            ctx,
        )
    }

    fn symlink(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &str,
        ctx: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        self.inner
            .symlink(Self::unwrap_inode(parent), name, target, ctx)
    }

    fn link(
        &self,
        parent: &Arc<dyn Inode>,
        name: &str,
        target: &Arc<dyn Inode>,
        ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        self.inner.link(
            Self::unwrap_inode(parent),
            name,
            Self::unwrap_inode(target),
            ctx,
        )
    }
}

// lint-fallible-fn: INFALLIBLE-OK(host test-only dirent64 decoder)
fn collect_open_dir_names(open_dir: &Arc<dyn Inode>) -> Vec<String> {
    let mut names = Vec::new();
    let mut offset = 0usize;
    let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    loop {
        let (written, next_off) = open_dir
            .readdir_dirent64_batch(offset, &mut buf)
            .expect("batch supported")
            .expect("batch ok");
        if written == 0 {
            break;
        }
        let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), written) };
        let mut cursor = 0usize;
        while cursor < written {
            let reclen =
                u16::from_ne_bytes(bytes[cursor + 16..cursor + 18].try_into().unwrap()) as usize;
            let name_area = &bytes[cursor + 19..cursor + reclen];
            let nul_pos = name_area.iter().position(|&b| b == 0).unwrap();
            let name = core::str::from_utf8(&name_area[..nul_pos]).unwrap();
            if name != "." && name != ".." {
                names.push(String::from(name));
            }
            cursor += reclen;
        }
        offset = next_off;
    }
    names
}

// lint-fallible-fn: INFALLIBLE-OK(host test-only helper to build controllable metacopy overlay)
fn setup_controllable_overlay(
    payload: &[u8],
    metacopy: bool,
) -> (
    Arc<OverlayFs>,
    Arc<dyn Inode>,
    Arc<dyn Inode>,
    Arc<ControllableLowerFile>,
    Arc<AtomicBool>,
    Arc<AtomicBool>,
    Arc<AtomicBool>,
) {
    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let fail_read = Arc::new(AtomicBool::new(false));
    let fs_id = crate::identity::allocate_fs_id().expect("fs_id");
    let lower_file = Arc::new(ControllableLowerFile {
        fs_id,
        ino: 2,
        payload: payload.to_vec(),
        gate_first_read: AtomicBool::new(true),
        entered_gate: entered.clone(),
        release_gate: release.clone(),
        fail_gated_read: fail_read.clone(),
        read_calls: AtomicUsize::new(0),
    });
    let lower_root = Arc::new(SingleFileLowerRoot {
        fs_id,
        file_name: "target.bin",
        file: lower_file.clone(),
    });
    let lower_fs: Arc<dyn FileSystem> = Arc::new(SingleFileLowerFs {
        fs_id,
        root: lower_root.clone(),
    });

    let upper_fs = RamFs::try_new().expect("upper");
    let upper_root = upper_fs.root_inode();
    let work_dir = make_dir(&upper_fs, &upper_root, "work");
    let upper_dir = make_dir(&upper_fs, &upper_root, "upper");

    let cfg = if metacopy {
        OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: true,
            userxattr: false,
        }
    } else {
        OverlayConfig::default()
    };
    let ovl = OverlayFs::try_new_with_config(
        test_layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
        Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
        Some(OverlayLayer::standalone(upper_fs, work_dir)),
        cfg,
    )
    .expect("mount overlay");
    let root = ovl.root_inode();
    let target = ovl.lookup(&root, "target.bin").expect("lookup target.bin");
    (ovl, root, target, lower_file, entered, release, fail_read)
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for concurrent copy-up singleflight & recovery)
fn overlay_copyup_lockfree_singleflight_and_failure_handover() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let (ovl, _root, target, lower_file, entered, release, fail_read) =
        setup_controllable_overlay(b"ORIGINAL_PAYLOAD", false);

    // First copier enters Phase 2 and pauses; second concurrent copier waits
    // without holding any spinlock and takes over when the first fails.
    fail_read.store(true, Ordering::Release);

    let ovl1 = ovl.clone();
    let t1 = target.clone();
    let h1 = std::thread::spawn(move || {
        let prep = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(ovl1);
        t1.open(OpenFlags(OpenFlags::O_RDWR), prep)
    });

    wait_for_gate(&entered, &release, "copyup_singleflight");

    let ovl2 = ovl.clone();
    let t2 = target.clone();
    let h2 = std::thread::spawn(move || {
        let prep = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(ovl2);
        t2.open(OpenFlags(OpenFlags::O_RDWR), prep)
    });

    // Give thread 2 time to hit the lock-free `copyup_active` wait path while
    // thread 1 is still paused.
    for _ in 0..16 {
        std::thread::yield_now();
    }
    assert_eq!(
        lower_file.read_calls.load(Ordering::Acquire),
        1,
        "contender must wait on copyup_active instead of starting a duplicate copy"
    );

    // Release thread 1 -> it returns Interrupted and drops CopyUpActiveGuard;
    // thread 2 wins the handover and completes copy-up cleanly.
    release.store(true, Ordering::Release);
    assert!(matches!(h1.join().unwrap(), Err(FsError::Interrupted)));
    let fd2 = h2.join().unwrap().expect("handover copier must succeed");
    drop(fd2);

    let mut out = [0u8; 32];
    let n = target.read_at(0, &mut out).expect("read copied file");
    assert_eq!(&out[..n], b"ORIGINAL_PAYLOAD");
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for concurrent link() racing metacopy copy-up)
fn overlay_concurrent_link_during_metacopy_copyup_preserves_new_writes_and_survives_interruption() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    // Case A: standalone copier succeeds after concurrent link() + write().
    {
        let (ovl, root, target, _lower_file, entered, release, _fail_read) =
            setup_controllable_overlay(b"OLD_LOWER_DATA", true);

        // Promote target to a metacopy upper via chmod.
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            target
                .setattr(
                    &SetAttr {
                        mode: Some(0o640),
                        uid: None,
                        gid: None,
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("metacopy chmod");
        }
        assert!(ovl.downcast_inode(&target).unwrap().inner.read().metacopy);

        let ovl1 = ovl.clone();
        let t1 = target.clone();
        let h1 = std::thread::spawn(move || {
            let prep = PreparedFileHandle::try_new()
                .expect("prep")
                .bind_filesystem(ovl1);
            t1.open(OpenFlags(OpenFlags::O_RDWR), prep)
        });

        wait_for_gate(&entered, &release, "copyup_gate");

        // Concurrent `link()` finalizes data copy-up under `topology::write()`,
        // and a writer immediately updates the published file.
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            ovl.link(&root, "linked.bin", &target, &ctx)
                .expect("concurrent link must succeed");
        }
        let linked = ovl.lookup(&root, "linked.bin").expect("lookup linked");
        assert_eq!(linked.write_at(0, b"FRESH_WRITES!!").unwrap(), 14);

        // Now resume the standalone copier: it MUST discard its staged file and
        // NOT overwrite `FRESH_WRITES!!`.
        release.store(true, Ordering::Release);
        let fd = h1.join().unwrap().expect("standalone open succeeds");
        drop(fd);

        let mut buf = [0u8; 32];
        let n = target.read_at(0, &mut buf).expect("read target");
        assert_eq!(&buf[..n], b"FRESH_WRITES!!");
        let n2 = linked.read_at(0, &mut buf).expect("read linked");
        assert_eq!(&buf[..n2], b"FRESH_WRITES!!");
    }

    // Case B: standalone copier is interrupted after concurrent link() + write().
    {
        let (ovl, root, target, _lower_file, entered, release, fail_read) =
            setup_controllable_overlay(b"OLD_LOWER_DATA", true);
        fail_read.store(true, Ordering::Release);

        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            target
                .setattr(
                    &SetAttr {
                        mode: Some(0o640),
                        uid: None,
                        gid: None,
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("metacopy chmod");
        }

        let ovl1 = ovl.clone();
        let t1 = target.clone();
        let h1 = std::thread::spawn(move || {
            let prep = PreparedFileHandle::try_new()
                .expect("prep")
                .bind_filesystem(ovl1);
            t1.open(OpenFlags(OpenFlags::O_RDWR), prep)
        });

        wait_for_gate(&entered, &release, "copyup_gate");

        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            ovl.link(&root, "linked2.bin", &target, &ctx)
                .expect("concurrent link");
        }
        let linked = ovl.lookup(&root, "linked2.bin").expect("lookup linked2");
        assert_eq!(linked.write_at(0, b"SURVIVES_ERR!!").unwrap(), 14);

        // Resume interrupted copier: it MUST only unlink its workdir staging
        // file and NEVER truncate the already-published file to 0!
        release.store(true, Ordering::Release);
        assert!(matches!(h1.join().unwrap(), Err(FsError::Interrupted)));

        let mut buf = [0u8; 32];
        let n = target.read_at(0, &mut buf).expect("read target after err");
        assert_eq!(&buf[..n], b"SURVIVES_ERR!!");
    }
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for concurrent chmod/chown during copy-up)
fn overlay_concurrent_chmod_chown_during_standalone_copyup_is_not_reverted() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    // Case A: file starts as pure-lower on a `metacopy=on` mount; concurrent
    // chmod/chown creates a metacopy upper while Phase 2 is in flight.
    {
        let (ovl, _root, target, _lower_file, entered, release, _fail_read) =
            setup_controllable_overlay(b"PURE_LOWER_META_RACE", true);

        let ovl1 = ovl.clone();
        let t1 = target.clone();
        let h1 = std::thread::spawn(move || {
            let prep = PreparedFileHandle::try_new()
                .expect("prep")
                .bind_filesystem(ovl1);
            t1.open(OpenFlags(OpenFlags::O_RDWR), prep)
        });

        wait_for_gate(&entered, &release, "copyup_gate");

        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            target
                .setattr(
                    &SetAttr {
                        mode: Some(0o600),
                        uid: Some(1234),
                        gid: Some(5678),
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("concurrent chmod/chown");
        }

        release.store(true, Ordering::Release);
        let fd = h1.join().unwrap().expect("standalone open succeeds");
        drop(fd);

        let st = target.stat().expect("stat after copyup");
        assert_eq!(st.mode.perm, 0o600, "concurrent chmod must not be reverted");
        assert_eq!(st.uid, 1234, "concurrent chown uid must not be reverted");
        assert_eq!(st.gid, 5678, "concurrent chown gid must not be reverted");
        assert!(!ovl.downcast_inode(&target).unwrap().inner.read().metacopy);
    }

    // Case B: file starts as an existing metacopy upper; concurrent chmod/chown
    // updates it while Phase 2 is in flight.
    {
        let (ovl, _root, target, _lower_file, entered, release, _fail_read) =
            setup_controllable_overlay(b"EXISTING_METACOPY_RACE", true);

        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            target
                .setattr(
                    &SetAttr {
                        mode: Some(0o644),
                        uid: Some(100),
                        gid: Some(200),
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("initial metacopy setattr");
        }
        assert!(ovl.downcast_inode(&target).unwrap().inner.read().metacopy);

        let ovl1 = ovl.clone();
        let t1 = target.clone();
        let h1 = std::thread::spawn(move || {
            let prep = PreparedFileHandle::try_new()
                .expect("prep")
                .bind_filesystem(ovl1);
            t1.open(OpenFlags(OpenFlags::O_RDWR), prep)
        });

        wait_for_gate(&entered, &release, "copyup_gate");

        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            target
                .setattr(
                    &SetAttr {
                        mode: Some(0o750),
                        uid: Some(4242),
                        gid: Some(8484),
                        atime: None,
                        mtime: None,
                        clear_setid: false,
                    },
                    &ctx,
                )
                .expect("concurrent metacopy chmod/chown");
        }

        release.store(true, Ordering::Release);
        let fd = h1.join().unwrap().expect("standalone open succeeds");
        drop(fd);

        let st = target.stat().expect("stat after metacopy copyup");
        assert_eq!(
            st.mode.perm, 0o750,
            "concurrent chmod on metacopy upper must not be reverted"
        );
        assert_eq!(
            st.uid, 4242,
            "concurrent chown uid on metacopy upper must not be reverted"
        );
        assert_eq!(
            st.gid, 8484,
            "concurrent chown gid on metacopy upper must not be reverted"
        );
        assert!(!ovl.downcast_inode(&target).unwrap().inner.read().metacopy);
    }
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for disabling FilesTable leaf-fast getdents)
fn overlay_disables_leaf_fast_getdents_and_unwraps_persistent_inode() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let dyn_fs_id = crate::identity::allocate_fs_id().expect("fs_id");
    let dyn_root = Arc::new(DynamicLowerDir {
        fs_id: dyn_fs_id,
        entries: SpinMutex::new(alloc::vec![(String::from("fd0"), 10)]),
    });
    let dyn_fs: Arc<dyn FileSystem> = Arc::new(DynamicLowerFs {
        fs_id: dyn_fs_id,
        root: dyn_root.clone(),
    });

    let ovl = OverlayFs::try_new(
        test_layers(&[OverlayLayer::standalone(dyn_fs, dyn_root)]),
        None,
        None,
    )
    .expect("mount overlay over dynamic lower");
    let root = ovl.root_inode();

    assert!(root.supports_dirent64_batch());
    assert!(
        !root.supports_dirent64_leaf_fast(),
        "OverlayInode must never run readdir under FilesTable spinlock"
    );

    let prep = PreparedFileHandle::try_new()
        .expect("prep")
        .bind_filesystem(ovl.clone());
    let fd = root
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep)
        .expect("open overlay dir");
    let fh = fd
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    let open_dir = fh.inode();

    assert!(open_dir.supports_dirent64_batch());
    assert!(
        !open_dir.supports_dirent64_leaf_fast(),
        "OverlayOpenDirInode must never run readdir under FilesTable spinlock"
    );
    let persistent = open_dir
        .persistent_inode()
        .expect("OverlayOpenDirInode must unwrap persistent_inode");
    assert_eq!(persistent.ino(), root.ino());
    assert!(persistent.as_any().is::<OverlayInode>());
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for concurrent dir mutation during snapshot scan)
fn overlay_concurrent_unlink_during_snapshot_scan_never_omits_surviving_entry() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let lower_fs = RamFs::try_new().expect("lower");
    let lower_root = lower_fs.root_inode();
    let upper_fs = RamFs::try_new().expect("upper");
    let upper_root = upper_fs.root_inode();
    let work_dir = make_dir(&upper_fs, &upper_root, "work");
    let upper_dir = make_dir(&upper_fs, &upper_root, "upper");

    let entered_mid = Arc::new(AtomicBool::new(false));
    let release_mid = Arc::new(AtomicBool::new(false));
    let gated_upper = Arc::new(GatedReaddirWrapper {
        inner: upper_dir.clone(),
        arm_gate: AtomicBool::new(false),
        entered_mid_scan: entered_mid.clone(),
        release_mid_scan: release_mid.clone(),
    });

    let gated_fs: Arc<dyn FileSystem> = Arc::new(GatedUpperFs {
        inner: upper_fs.clone(),
    });
    let ovl = OverlayFs::try_new(
        test_layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
        Some(OverlayLayer::standalone(
            gated_fs.clone(),
            gated_upper.clone(),
        )),
        Some(OverlayLayer::standalone(gated_fs, work_dir)),
    )
    .expect("mount overlay");
    let root = ovl.root_inode();

    let a_ino = {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let a = ovl
            .create(&root, "a", FileMode::regular(0o644), &ctx)
            .expect("create a");
        let _ = ovl
            .create(&root, "b", FileMode::regular(0o644), &ctx)
            .expect("create b");
        let _ = ovl
            .create(&root, "c", FileMode::regular(0o644), &ctx)
            .expect("create c");
        a.ino()
    };

    let prep = PreparedFileHandle::try_new()
        .expect("prep")
        .bind_filesystem(ovl.clone());
    let fd = root
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep)
        .expect("open root");
    let fh = fd
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    let open_dir = fh.inode().clone();

    // Arm the mid-scan pause right after RamFS emits `a`.
    gated_upper.arm_gate.store(true, Ordering::Release);

    let reader = std::thread::spawn(move || collect_open_dir_names(&open_dir));

    wait_for_gate(&entered_mid, &release_mid, "readdir_mid_scan");

    // Delete `a` while the scan is paused after reading `a` (shifting RamFS
    // positional offsets `[a, b, c]` -> `[b, c]`, which without retry skips `b`).
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        ovl.unlink(&root, "a", a_ino, Some(false), &ctx)
            .expect("unlink a");
    }

    release_mid.store(true, Ordering::Release);
    let names = reader.join().expect("reader thread");
    assert!(
        names.iter().any(|n| n == "b"),
        "surviving entry 'b' must never be omitted after concurrent unlink of 'a': got {:?}",
        names
    );
    assert!(
        names.iter().any(|n| n == "c"),
        "surviving entry 'c' must be present: got {:?}",
        names
    );
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for dynamic lower rewind & fresh open freshness)
fn overlay_dynamic_lower_rewind_and_fresh_open_observe_live_entries() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let dyn_fs_id = crate::identity::allocate_fs_id().expect("fs_id");
    let dyn_root = Arc::new(DynamicLowerDir {
        fs_id: dyn_fs_id,
        entries: SpinMutex::new(alloc::vec![
            (String::from("100"), 100),
            (String::from("200"), 200),
        ]),
    });
    let dyn_fs: Arc<dyn FileSystem> = Arc::new(DynamicLowerFs {
        fs_id: dyn_fs_id,
        root: dyn_root.clone(),
    });

    let ovl = OverlayFs::try_new(
        test_layers(&[OverlayLayer::standalone(dyn_fs, dyn_root.clone())]),
        None,
        None,
    )
    .expect("mount overlay over dynamic lower");
    let root = ovl.root_inode();

    // Open #1 sees initial entries [100, 200].
    let prep1 = PreparedFileHandle::try_new()
        .expect("prep1")
        .bind_filesystem(ovl.clone());
    let fd1 = root
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep1)
        .expect("open #1");
    let fh1 = fd1
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    let open1 = fh1.inode().clone();
    assert_eq!(collect_open_dir_names(&open1), alloc::vec!["100", "200"]);

    // Dynamic lower mutates independently (overlay `dir_gen` is unchanged).
    {
        let mut ents = dyn_root.entries.lock();
        ents.clear();
        ents.push((String::from("200"), 200));
        ents.push((String::from("300"), 300));
    }

    // Rewind on open #1 (`offset == 0`) MUST observe the live updated entries.
    assert_eq!(
        collect_open_dir_names(&open1),
        alloc::vec!["200", "300"],
        "rewind on open overlay dir must observe live dynamic lower entries"
    );

    // Mutate dynamic lower again and verify a fresh open observes it immediately.
    {
        let mut ents = dyn_root.entries.lock();
        ents.clear();
        ents.push((String::from("400"), 400));
    }
    let prep2 = PreparedFileHandle::try_new()
        .expect("prep2")
        .bind_filesystem(ovl.clone());
    let fd2 = root
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep2)
        .expect("open #2");
    let fh2 = fd2
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    let open2 = fh2.inode().clone();
    assert_eq!(
        collect_open_dir_names(&open2),
        alloc::vec!["400"],
        "fresh open of overlay dir must observe live dynamic lower entries"
    );
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for hardlinked metacopy upper aliases)
fn overlay_hardlinked_metacopy_alias_copyup_does_not_clobber_sibling_writes() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let lower_fs = RamFs::try_new().expect("lower");
    let lower_root = lower_fs.root_inode();
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let lf = lower_fs
            .create(&lower_root, "shared.bin", FileMode::regular(0o644), &ctx)
            .expect("create lower file");
        assert_eq!(lf.write_at(0, b"LOWER_ORIGINAL_BYTES").unwrap(), 20);
    }

    let upper_fs = RamFs::try_new().expect("upper");
    let upper_root = upper_fs.root_inode();
    let work_dir = make_dir(&upper_fs, &upper_root, "work");
    let upper_dir = make_dir(&upper_fs, &upper_root, "upper");

    let cfg = OverlayConfig {
        redirect_dir: RedirectDirMode::On,
        metacopy: true,
        userxattr: false,
    };
    let upper_dyn: Arc<dyn FileSystem> = upper_fs.clone();
    // Pre-populate a hardlinked 0-byte metacopy upper (`nlink == 2`) with two
    // names `alias1` and `alias2` pointing to lower `"/shared.bin"`.
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let up = upper_fs
            .create(&upper_dir, "alias1", FileMode::regular(0o640), &ctx)
            .expect("create upper metacopy");
        upper_fs
            .link(&upper_dir, "alias2", &up, &ctx)
            .expect("hardlink upper metacopy");
        mark_file_metacopy_cfg(&cfg, &upper_dyn, &up).expect("mark metacopy");
        set_redirect_xattr_cfg(&cfg, &upper_dyn, &up, "/shared.bin").expect("set redirect");
    }

    let ovl = OverlayFs::try_new_with_config(
        test_layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
        Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
        Some(OverlayLayer::standalone(upper_fs, work_dir)),
        cfg,
    )
    .expect("mount overlay");
    let root = ovl.root_inode();

    let alias1 = ovl.lookup(&root, "alias1").expect("lookup alias1");
    let alias2 = ovl.lookup(&root, "alias2").expect("lookup alias2");
    assert!(ovl.downcast_inode(&alias1).unwrap().inner.read().metacopy);
    assert!(ovl.downcast_inode(&alias2).unwrap().inner.read().metacopy);

    // Alias 1 completes data copy-up and writes new bytes to the shared upper inode.
    assert_eq!(alias1.write_at(0, b"ALIAS1_FRESH_CONTENT_EX").unwrap(), 23);
    assert!(!ovl.downcast_inode(&alias1).unwrap().inner.read().metacopy);

    // BEFORE alias 2 triggers any writable open/copy-up, read-only `read_at()`
    // and `stat()` through alias 2 MUST immediately observe alias 1's new bytes
    // and updated size (not stale lower data/size).
    let mut pre_buf = [0u8; 32];
    let pre_n = alias2
        .read_at(0, &mut pre_buf)
        .expect("readonly read through alias2");
    assert_eq!(&pre_buf[..pre_n], b"ALIAS1_FRESH_CONTENT_EX");
    assert_eq!(
        alias2.stat().expect("stat alias2").size,
        23,
        "stat through alias2 must reflect post-copyup upper size"
    );

    // Also verify writable open through alias 2 never truncates or overwrites.
    let prep = PreparedFileHandle::try_new()
        .expect("prep")
        .bind_filesystem(ovl.clone());
    let fd2 = alias2
        .clone()
        .open(OpenFlags(OpenFlags::O_RDWR), prep)
        .expect("open alias2 O_RDWR");
    drop(fd2);
    assert!(!ovl.downcast_inode(&alias2).unwrap().inner.read().metacopy);

    let mut buf = [0u8; 32];
    let n1 = alias1.read_at(0, &mut buf).expect("read alias1");
    assert_eq!(&buf[..n1], b"ALIAS1_FRESH_CONTENT_EX");
    let n2 = alias2.read_at(0, &mut buf).expect("read alias2");
    assert_eq!(&buf[..n2], b"ALIAS1_FRESH_CONTENT_EX");
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for concurrent rmdir not exposing whiteouts)
fn overlay_rmdir_guards_target_dir_gen_across_whiteout_purge() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let lower_fs = RamFs::try_new().expect("lower");
    let lower_root = lower_fs.root_inode();
    let lower_sub = make_dir(&lower_fs, &lower_root, "victim");
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        let f = lower_fs
            .create(&lower_sub, "hidden.txt", FileMode::regular(0o644), &ctx)
            .expect("create hidden");
        let _ = f.write_at(0, b"secret");
    }

    let upper_fs = RamFs::try_new().expect("upper");
    let upper_root = upper_fs.root_inode();
    let work_dir = make_dir(&upper_fs, &upper_root, "work");
    let upper_dir = make_dir(&upper_fs, &upper_root, "upper");

    let ovl = OverlayFs::try_new(
        test_layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
        Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
        Some(OverlayLayer::standalone(upper_fs, work_dir)),
    )
    .expect("mount overlay");
    let root = ovl.root_inode();
    let victim = ovl.lookup(&root, "victim").expect("lookup victim");
    let hidden = ovl.lookup(&victim, "hidden.txt").expect("lookup hidden");

    // Whiteout `hidden.txt` so `victim` is logically empty and removable.
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        ovl.unlink(&victim, "hidden.txt", hidden.ino(), Some(false), &ctx)
            .expect("whiteout hidden.txt");
    }

    let victim_node = ovl.downcast_inode(&victim).unwrap();
    let gen_before = victim_node.dir_gen.load(Ordering::Acquire);
    assert_eq!(gen_before & 1, 0, "quiescent dir_gen must be even");

    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        ovl.unlink(&root, "victim", victim.ino(), Some(true), &ctx)
            .expect("rmdir victim");
    }

    let gen_after = victim_node.dir_gen.load(Ordering::Acquire);
    assert_eq!(gen_after & 1, 0, "post-rmdir dir_gen must return even");
    assert!(
        gen_after > gen_before,
        "rmdir must advance target dir_gen across whiteout purge and removed=true"
    );
    assert!(victim_node.inner.read().removed);

    let prep = PreparedFileHandle::try_new()
        .expect("prep")
        .bind_filesystem(ovl.clone());
    let fd = victim
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep)
        .expect("open removed dir");
    let fh = fd
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    assert!(
        collect_open_dir_names(fh.inode()).is_empty(),
        "removed directory must never resurface whiteouted lower entries"
    );
}

struct GatedDynamicDir {
    fs_id: u64,
    entries: SpinMutex<Vec<(String, u64)>>,
    gate_first_scan: AtomicBool,
    entered_scan: Arc<AtomicBool>,
    release_scan: Arc<AtomicBool>,
}

impl Inode for GatedDynamicDir {
    fn ino(&self) -> u64 {
        1
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        true
    }
    fn stat(&self) -> Result<Stat, FsError> {
        Ok(Stat {
            dev: self.fs_id,
            ino: 1,
            mode: FileMode::directory(0o555),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: crate::types::TimeSpec::new(0, 0),
            mtime: crate::types::TimeSpec::new(0, 0),
            ctime: crate::types::TimeSpec::new(0, 0),
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name(".")?,
                    ino: 1,
                    file_type: FileType::Directory,
                },
            )));
        }
        if offset == 1 {
            return Ok(Some((
                2,
                DirEntry {
                    name: crate::types::try_dirent_name("..")?,
                    ino: 1,
                    file_type: FileType::Directory,
                },
            )));
        }
        if offset == 2 && self.gate_first_scan.swap(false, Ordering::AcqRel) {
            let first = {
                let entries = self.entries.lock();
                entries.first().cloned()
            };
            self.entered_scan.store(true, Ordering::Release);
            while !self.release_scan.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            if let Some((name, ino)) = first {
                return Ok(Some((
                    3,
                    DirEntry {
                        name: crate::types::try_dirent_name(name.as_str())?,
                        ino,
                        file_type: FileType::Regular,
                    },
                )));
            }
            return Ok(None);
        }
        let entries = self.entries.lock();
        let idx = offset - 2;
        if let Some((name, ino)) = entries.get(idx) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name.as_str())?,
                    ino: *ino,
                    file_type: FileType::Regular,
                },
            )));
        }
        Ok(None)
    }
    fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }
    fn write_at(&self, _offset: u64, _data: &[u8]) -> Result<usize, FsError> {
        Err(FsError::IsDir)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct GatedDynamicFs {
    fs_id: u64,
    root: Arc<GatedDynamicDir>,
}

impl FileSystem for GatedDynamicFs {
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn fs_type(&self) -> &'static str {
        "proc"
    }
    fn root_inode(&self) -> Arc<dyn Inode> {
        self.root.clone()
    }
    fn lookup(&self, _parent: &Arc<dyn Inode>, _name: &str) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::NotFound)
    }
    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _ctx: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }
    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }
    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _ctx: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for concurrent rewind vs in-flight snapshot scan)
fn overlay_open_dir_concurrent_rewind_is_not_overwritten_by_stale_scan() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let fs_id = crate::identity::allocate_fs_id().expect("fs_id");
    let root_dir = Arc::new(GatedDynamicDir {
        fs_id,
        entries: SpinMutex::new(alloc::vec![(String::from("old_entry"), 10)]),
        gate_first_scan: AtomicBool::new(true),
        entered_scan: entered.clone(),
        release_scan: release.clone(),
    });
    let fs: Arc<dyn FileSystem> = Arc::new(GatedDynamicFs {
        fs_id,
        root: root_dir.clone(),
    });

    let ovl = OverlayFs::try_new(
        test_layers(&[OverlayLayer::standalone(fs, root_dir.clone())]),
        None,
        None,
    )
    .expect("mount overlay");
    let root = ovl.root_inode();
    let prep = PreparedFileHandle::try_new()
        .expect("prep")
        .bind_filesystem(ovl.clone());
    let fd = root
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep)
        .expect("open dir");
    let fh = fd
        .as_any()
        .downcast_ref::<crate::traits::FileHandle>()
        .expect("FileHandle");
    let open_dir = fh.inode().clone();

    // Thread 1 starts an initial scan (`offset == 2`) that captures `old_entry`
    // and pauses before publishing into `open_dir.snapshot`.
    let open_t1 = open_dir.clone();
    let t1 = std::thread::spawn(move || open_t1.readdir(2));

    wait_for_gate(&entered, &release, "copyup_singleflight");

    // Mutate backing dynamic dir and issue a rewind (`offset == 0`) on the same
    // open directory handle, installing the fresh `new_entry` snapshot.
    {
        let mut ents = root_dir.entries.lock();
        ents.clear();
        ents.push((String::from("new_entry"), 20));
    }
    let _ = open_dir.readdir(0).expect("rewind").expect(".");
    let post_rewind = open_dir
        .readdir(2)
        .expect("post rewind")
        .expect("new_entry");
    assert_eq!(post_rewind.1.name.as_str(), "new_entry");

    // Release Thread 1's older scan: its `snap_gen` is stale so it MUST NOT
    // overwrite `open_dir.snapshot`.
    release.store(true, Ordering::Release);
    let _ = t1.join().expect("t1 join").expect("t1 ok");

    // Subsequent reads at offset >= 2 without another rewind MUST still see `new_entry`.
    let still_new = open_dir.readdir(2).expect("still new").expect("new_entry");
    assert_eq!(
        still_new.1.name.as_str(),
        "new_entry",
        "stale pre-rewind scan must not overwrite post-rewind snapshot"
    );
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for open metacopy file surviving unlink)
fn overlay_open_readonly_metacopy_file_keeps_lower_data_after_unlink() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    let (ovl, root, target, _lower_file, _entered, release, _fail_read) =
        setup_controllable_overlay(b"OPEN_FD_SURVIVES_UNLINK", true);
    release.store(true, Ordering::Release);

    // Promote to metacopy upper via chmod.
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        target
            .setattr(
                &SetAttr {
                    mode: Some(0o600),
                    ..Default::default()
                },
                &ctx,
            )
            .expect("chmod metacopy");
    }
    assert!(ovl.downcast_inode(&target).unwrap().inner.read().metacopy);

    // Open O_RDONLY before unlink.
    let prep = PreparedFileHandle::try_new()
        .expect("prep")
        .bind_filesystem(ovl.clone());
    let fd = target
        .clone()
        .open(OpenFlags(OpenFlags::O_RDONLY), prep)
        .expect("open readonly");

    // Unlink the metacopy file (drops last link and clears upper metacopy xattr).
    {
        let topo = crate::topology::write();
        let ctx = topo.setup(0, 0);
        ovl.unlink(&root, "target.bin", target.ino(), Some(false), &ctx)
            .expect("unlink metacopy file");
    }

    // Existing open descriptor MUST continue reading full lower bytes and size.
    let mut buf = [0u8; 32];
    let n = target.read_at(0, &mut buf).expect("read after unlink");
    assert_eq!(
        &buf[..n],
        b"OPEN_FD_SURVIVES_UNLINK",
        "open metacopy file must not switch to empty unlinked upper after unlink"
    );
    assert_eq!(target.stat().expect("stat after unlink").size, 23);
    drop(fd);
}

#[test]
// lint-fallible-fn: INFALLIBLE-OK(regression test for open metacopy hardlink surviving unlink + sibling write)
fn overlay_open_metacopy_hardlink_observes_sibling_writes_after_unlinks() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    mm::publish_heap_budgets();

    // Case A: open hardlink A read-only, unlink A (`nlink` -> 1), then write
    // through surviving hardlink B -> A's open FD must see B's writes!
    {
        let lower_fs = RamFs::try_new().expect("lower");
        let lower_root = lower_fs.root_inode();
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let lf = lower_fs
                .create(&lower_root, "origin.bin", FileMode::regular(0o644), &ctx)
                .expect("create lower");
            assert_eq!(lf.write_at(0, b"STALE_LOWER_BYTES").unwrap(), 17);
        }

        let upper_fs = RamFs::try_new().expect("upper");
        let upper_root = upper_fs.root_inode();
        let work_dir = make_dir(&upper_fs, &upper_root, "work");
        let upper_dir = make_dir(&upper_fs, &upper_root, "upper");

        let cfg = OverlayConfig {
            redirect_dir: RedirectDirMode::On,
            metacopy: true,
            userxattr: false,
        };
        let upper_dyn: Arc<dyn FileSystem> = upper_fs.clone();
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            let up = upper_fs
                .create(&upper_dir, "link_a", FileMode::regular(0o644), &ctx)
                .expect("create up");
            upper_fs
                .link(&upper_dir, "link_b", &up, &ctx)
                .expect("link_b");
            mark_file_metacopy_cfg(&cfg, &upper_dyn, &up).expect("mark metacopy");
            set_redirect_xattr_cfg(&cfg, &upper_dyn, &up, "/origin.bin").expect("redirect");
        }

        let ovl = OverlayFs::try_new_with_config(
            test_layers(&[OverlayLayer::standalone(lower_fs, lower_root)]),
            Some(OverlayLayer::standalone(upper_fs.clone(), upper_dir)),
            Some(OverlayLayer::standalone(upper_fs, work_dir)),
            cfg,
        )
        .expect("mount overlay");
        let root = ovl.root_inode();

        let a = ovl.lookup(&root, "link_a").expect("lookup a");
        let b = ovl.lookup(&root, "link_b").expect("lookup b");
        assert!(
            Arc::ptr_eq(&a, &b),
            "hardlink aliases must share one OverlayInode"
        );

        let prep = PreparedFileHandle::try_new()
            .expect("prep")
            .bind_filesystem(ovl.clone());
        let fd_a = a
            .clone()
            .open(OpenFlags(OpenFlags::O_RDONLY), prep)
            .expect("open a ro");

        // Unlink A while open; B survives (`nlink == 1`).
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            ovl.unlink(&root, "link_a", a.ino(), Some(false), &ctx)
                .expect("unlink a");
        }

        // Write through surviving hardlink B.
        assert_eq!(b.write_at(0, b"WRITTEN_VIA_LINK_B_NEW").unwrap(), 22);

        // Open FD on A MUST observe B's new bytes and size.
        let mut buf = [0u8; 32];
        let n = a.read_at(0, &mut buf).expect("read open a");
        assert_eq!(&buf[..n], b"WRITTEN_VIA_LINK_B_NEW");
        assert_eq!(a.stat().expect("stat a").size, 22);

        // Now unlink B too (`nlink == 0`): open FD on A MUST STILL observe B's
        // written bytes and size (never revert to stale lower data).
        {
            let topo = crate::topology::write();
            let ctx = topo.setup(0, 0);
            ovl.unlink(&root, "link_b", b.ino(), Some(false), &ctx)
                .expect("unlink b");
        }
        let n2 = a
            .read_at(0, &mut buf)
            .expect("read open a after both unlinked");
        assert_eq!(&buf[..n2], b"WRITTEN_VIA_LINK_B_NEW");
        assert_eq!(a.stat().expect("stat a after both unlinked").size, 22);
        drop(fd_a);
    }
}
