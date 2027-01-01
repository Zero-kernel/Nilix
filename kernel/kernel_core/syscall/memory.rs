//! Syscall family module: `mm` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

/// page-table state of one user page (retained for hosted preflight tests).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UserPageState {
    /// Present, user-accessible and, for a write, writable or copy-on-write.
    Ready,
    /// No present translation; a demand fault may still resolve it.
    NotPresent,
    /// Present but not usable as requested; no fault resolution changes that.
    Denied,
}

/// Classify one page from its leaf translation flags (`None`: not mapped).
#[cfg(test)]
pub(super) fn classify_user_page(
    flags: Option<PageTableFlags>,
    require_write: bool,
) -> UserPageState {
    let Some(flags) = flags else {
        return UserPageState::NotPresent;
    };
    if !flags.contains(PageTableFlags::PRESENT) {
        return UserPageState::NotPresent;
    }
    // 检查页是否用户可访问（低端恒等映射是 supervisor-only 的）
    if !flags.contains(PageTableFlags::USER_ACCESSIBLE) {
        return UserPageState::Denied;
    }
    // 如果需要写入权限，检查 WRITABLE 或 BIT_9 (COW) 标志
    // COW 页面标记为只读但有 BIT_9，写入时会触发 #PF 并由 COW 处理器创建可写副本
    // 真正的只读页面（如代码段）没有这两个标志，应该拒绝写入
    if require_write
        && !flags.contains(PageTableFlags::WRITABLE)
        && !flags.contains(PageTableFlags::BIT_9)
    {
        return UserPageState::Denied;
    }
    UserPageState::Ready
}

/// The bounded preflight loop over the pages of `[start, end)`.
#[cfg(test)]
pub(super) fn preflight_user_pages(
    start: usize,
    end: usize,
    require_write: bool,
    mut first_unready: impl FnMut(usize, bool) -> Result<Option<usize>, SyscallError>,
    mut fault_in: impl FnMut(usize, bool) -> Result<(), ()>,
) -> Result<(), SyscallError> {
    let mut page = start & !0xfff;
    let mut resolved = None;
    while let Some(missing) = first_unready(page, require_write)? {
        if missing < page || missing >= end || missing & 0xfff != 0 || resolved == Some(missing) {
            return Err(SyscallError::EFAULT);
        }
        fault_in(missing, require_write).map_err(|_| SyscallError::EFAULT)?;
        resolved = Some(missing);
        page = missing;
    }
    Ok(())
}

/// Issue #90 follow-up (P0): Iterate every 4 KiB page intersecting `[start, start + len)`
/// and invoke `probe(page_base)` fail-closed.
pub(super) fn probe_user_page_span(
    start: usize,
    len: usize,
    mut probe: impl FnMut(usize) -> Result<(), ()>,
) -> Result<(), SyscallError> {
    if len == 0 {
        return Err(SyscallError::EFAULT);
    }
    let end = start.checked_add(len).ok_or(SyscallError::EFAULT)?;
    let mut page = start & !0xfff;
    while page < end {
        probe(page).map_err(|()| SyscallError::EFAULT)?;
        match page.checked_add(0x1000) {
            Some(next) => page = next,
            None => break,
        }
    }
    Ok(())
}

/// 验证用户空间地址是否已映射且具备所需权限
///
/// Issue #90 follow-up (P0): Uses hardware SMAP + exception-table guarded probes
/// ([`crate::usercopy::fault_in_user_page`]) instead of acquiring exclusive
/// `AS_PT_LOCKS[shard]` (`with_current_manager`) for a software page-table walk.
///
/// Security invariants preserved:
/// - `validate_user_ptr` rejects zero/overflow/kernel-half (`>= USER_HALF_END`) ranges.
/// - `UserAccessGuard::try_new_for_usercopy()` fails closed on `BOOT_CR3`, and
///   guarantees user address spaces contain zero supervisor-only lower-half
///   mappings.
/// - `CR0.WP = 1` + `lock cmpxchg 0, 0` (when `require_write`) enforces write
///   permission, breaks CoW, demand-installs shared-anonymous pages, and returns
///   `EFAULT` on `PROT_READ` / `PROT_NONE` / unmapped pages without modifying data.
/// - Runs with zero page-table lock acquisitions and interrupts enabled, eliminating
///   16-vCPU same-AS `AS_PT_LOCKS` contention on `sys_futex` and thread-creation syscalls.
pub(crate) fn verify_user_memory(
    ptr: *const u8,
    len: usize,
    require_write: bool,
) -> Result<(), SyscallError> {
    validate_user_ptr(ptr, len)?;
    probe_user_page_span(ptr as usize, len, |page| {
        crate::usercopy::fault_in_user_page(crate::usercopy::UserAddr::new(page), require_write)
    })
}

/// LEAD-MREMAP-MIGRATE-1: while a growing mremap is in flight, the migration
/// snapshot (`compute_cgroup_charged_bytes`: every non-PROT_NONE entry minus the
/// uncharged lane) equals exactly what the call has charged.
#[cfg(test)]
mod res_2_mremap_tests {
    use super::{
        mremap_uncharged_reserve, relocation_table_bound, sparse_relocation_table_bound,
        StagedTables,
    };
    use alloc::vec::Vec;
    use x86_64::structures::paging::{FrameAllocator, PhysFrame};
    use x86_64::PhysAddr;

    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;

    #[test]
    fn res_2a_relocation_table_bound_covers_every_region() {
        assert_eq!(relocation_table_bound(0x10_0000_0000, 0), 0);
        // One page: its PT, PD and PDPT.
        assert_eq!(relocation_table_bound(0x10_0000_0000, 0x1000), 3);
        // An aligned 2 MiB region, then the same length straddling a 2 MiB line.
        assert_eq!(relocation_table_bound(0x10_0000_0000, 2 * MIB), 3);
        assert_eq!(relocation_table_bound(0x10_0010_0000, 2 * MIB), 4);
        // 1 GiB aligned: 512 PTs, one PD, one PDPT; off by a page: one more PT and PD.
        assert_eq!(relocation_table_bound(0x10_0000_0000, GIB), 514);
        assert_eq!(relocation_table_bound(0x10_0000_1000, GIB), 516);
        // Across a 512 GiB line as well: the worst case for 1 GiB.
        assert_eq!(relocation_table_bound(0x80_0000_0000 - 0x1000, GIB), 517);
        // 512 MiB at a page-aligned base inside one 1 GiB region (the large guest leg).
        assert_eq!(
            relocation_table_bound(0x10_0000_1000, 512 * MIB),
            257 + 1 + 1
        );
        // A single source PT can straddle a 512 GiB boundary after a move.
        // The sparse estimate must cover both full ancestor chains.
        let dst = (1usize << 39) - 4096;
        assert_eq!(sparse_relocation_table_bound(dst, 2 * MIB, 1), 6);
        assert_eq!(sparse_relocation_table_bound(dst, 1024 * GIB, 0), 0);
        assert_eq!(sparse_relocation_table_bound(dst, 1024 * GIB, 1), 6);
        assert_eq!(sparse_relocation_table_bound(dst, GIB, 513), 517);
    }

    #[test]
    fn res_2a_staged_tables_hand_out_each_frame_once_and_record_it() {
        let frame = |n: u64| PhysFrame::containing_address(PhysAddr::new(n * 0x1000));
        let mut pool = [Some(frame(1)), None, Some(frame(2)), Some(frame(3))];
        let mut recorded = Vec::with_capacity(2);
        let mut tables = StagedTables::new(&mut pool, &mut recorded);
        assert_eq!(tables.allocate_frame(), Some(frame(1)));
        assert_eq!(tables.allocate_frame(), Some(frame(2)));
        // The record is full: refuse rather than hand out an unrecorded table.
        assert_eq!(tables.allocate_frame(), None);
        assert_eq!(recorded, [frame(1), frame(2)]);
        assert_eq!(pool, [None, None, None, Some(frame(3))]);

        let mut recorded = Vec::with_capacity(4);
        let mut tables = StagedTables::new(&mut pool, &mut recorded);
        assert_eq!(tables.allocate_frame(), Some(frame(3)));
        // The pool is empty.
        assert_eq!(tables.allocate_frame(), None);
        assert_eq!(recorded, [frame(3)]);
    }

    #[test]
    fn lead_mremap_migrate_1_snapshot_counts_only_charged_bytes() {
        let (old_len, new_len) = (0x3000usize, 0x8000usize);
        let tail_len = new_len - old_len;
        for prot_none in [false, true] {
            for moved in [false, true] {
                let reserved_len = if moved { new_len } else { tail_len };
                // The claimed source counts unless it is a PROT_NONE entry; the
                // reservation is plain PENDING_MAP and always counts.
                let counted = if prot_none { 0 } else { old_len } + reserved_len;
                let charged = if prot_none { 0 } else { old_len + tail_len };
                assert_eq!(
                    counted - mremap_uncharged_reserve(reserved_len, tail_len, prot_none),
                    charged,
                    "moved={moved} prot_none={prot_none}"
                );
            }
        }
    }

    #[test]
    fn lazy_anon_mmap_entry_flag_invariants() {
        use super::{
            mmap_prot_to_flags, validate_mmap_flags, MmapEntry, MmapShape, MAP_ANONYMOUS,
            MAP_FIXED, MAP_FIXED_NOREPLACE, MAP_POPULATE, MAP_PRIVATE, MAP_SHARED,
            MMAP_REGION_FLAG_LAZY_ANON, MMAP_REGION_FLAG_MLOCKED, MMAP_REGION_FLAG_PENDING_MAP,
            MMAP_REGION_FLAG_UNFAULTED, PROT_READ, PROT_WRITE,
        };
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE),
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact: false,
                fixed: false,
                populate: true,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_POPULATE),
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact: true,
                fixed: false,
                populate: true,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED),
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact: false,
                fixed: true,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert!(validate_mmap_flags(MAP_SHARED | MAP_ANONYMOUS | MAP_POPULATE).is_err());

        let mut entry = MmapEntry::from_len_flags(
            0x20_0000,
            mmap_prot_to_flags(PROT_READ | PROT_WRITE)
                | MMAP_REGION_FLAG_LAZY_ANON
                | MMAP_REGION_FLAG_UNFAULTED,
        );
        assert!(entry.is_lazy_anon());
        assert!(entry.is_unfaulted());
        assert!(!entry.is_mlocked());
        assert!(entry.prot_read() && entry.prot_write() && !entry.prot_exec());
        assert_eq!(entry.perms(), *b"rw-p");

        // mprotect Path C display-bit update preserves LAZY_ANON | UNFAULTED.
        entry.rewrite_prot_bits(mmap_prot_to_flags(PROT_READ));
        assert!(entry.is_lazy_anon());
        assert!(entry.is_unfaulted());
        assert!(entry.prot_read() && !entry.prot_write());

        // fork_stripped preserves LAZY_ANON | UNFAULTED while clearing transients and MLOCKED.
        let locked_transient = MmapEntry::from_len_flags(
            entry.len(),
            entry.flags() | MMAP_REGION_FLAG_PENDING_MAP | MMAP_REGION_FLAG_MLOCKED,
        );
        assert!(locked_transient.is_mlocked());
        let stripped = locked_transient.fork_stripped();
        assert!(!stripped.has_transient());
        assert!(!stripped.is_mlocked());
        assert!(stripped.is_lazy_anon() && stripped.is_unfaulted());

        // First page fault clears UNFAULTED while keeping LAZY_ANON.
        entry.clear_unfaulted();
        assert!(entry.is_lazy_anon());
        assert!(!entry.is_unfaulted());

        // Demotion to PROT_NONE clears LAZY_ANON, UNFAULTED, and MLOCKED.
        let none = MmapEntry::prot_none(entry.len());
        assert!(none.is_prot_none());
        assert!(!none.is_lazy_anon() && !none.is_unfaulted() && !none.is_mlocked());
    }

    #[test]
    fn overcommit_policy_and_map_fixed_flag_contract() {
        use super::{
            check_overcommit_admission, mmap_range_errno, validate_mmap_flags, MmapArm,
            MmapRangeError, MmapShape, OvercommitPolicy, MAP_ANONYMOUS, MAP_FIXED,
            MAP_FIXED_NOREPLACE, MAP_POPULATE, MAP_PRIVATE, MAP_SHARED,
        };
        use crate::syscall::SyscallError;

        // MAP_FIXED works for private (+ optional POPULATE) and shared anonymous,
        // while combining MAP_FIXED | MAP_FIXED_NOREPLACE fails closed.
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_POPULATE),
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact: false,
                fixed: true,
                populate: true,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED),
            Ok(MmapShape {
                anonymous: true,
                shared: true,
                exact: false,
                fixed: true,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_FIXED_NOREPLACE),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            mmap_range_errno(MmapArm::Fixed, MmapRangeError::Unaligned),
            Some(SyscallError::EINVAL)
        );
        assert_eq!(
            mmap_range_errno(MmapArm::Fixed, MmapRangeError::BelowMin),
            Some(SyscallError::EPERM)
        );
        assert_eq!(
            mmap_range_errno(MmapArm::Fixed, MmapRangeError::PastTop),
            Some(SyscallError::ENOMEM)
        );
        assert_eq!(
            mmap_range_errno(MmapArm::Fixed, MmapRangeError::Occupied),
            Some(SyscallError::ENOMEM)
        );

        // Overcommit admission policy behavior across Never / Heuristic / Always.
        // 1000 free, 200 clean page-cache reclaimable, 4000 total managed pages.
        assert!(check_overcommit_admission(
            OvercommitPolicy::Never,
            1200,
            1000,
            200,
            4000
        ));
        assert!(!check_overcommit_admission(
            OvercommitPolicy::Never,
            1201,
            1000,
            200,
            4000
        ));
        // Heuristic admits free + reclaimable + total/2 = 3200 pages.
        assert!(check_overcommit_admission(
            OvercommitPolicy::Heuristic,
            3200,
            1000,
            200,
            4000
        ));
        assert!(!check_overcommit_admission(
            OvercommitPolicy::Heuristic,
            3201,
            1000,
            200,
            4000
        ));
        // Always admits sparse virtual arenas up to 16x RAM cap, rejects absurd wraps.
        assert!(check_overcommit_admission(
            OvercommitPolicy::Always,
            16_000,
            1000,
            200,
            4000
        ));
        assert!(!check_overcommit_admission(
            OvercommitPolicy::Always,
            usize::MAX / 4096,
            1000,
            200,
            4000
        ));
    }

    #[test]
    fn madvise_and_mlockall_validation_contract() {
        use super::{
            validate_madvise_advice, validate_mlockall_flags, MADV_COLD, MADV_DODUMP, MADV_DOFORK,
            MADV_DONTDUMP, MADV_DONTFORK, MADV_DONTNEED, MADV_DONTNEED_LOCKED, MADV_FREE,
            MADV_HUGEPAGE, MADV_KEEPONFORK, MADV_NOHUGEPAGE, MADV_NORMAL, MADV_PAGEOUT,
            MADV_POPULATE_READ, MADV_POPULATE_WRITE, MADV_RANDOM, MADV_REMOVE, MADV_SEQUENTIAL,
            MADV_WILLNEED, MADV_WIPEONFORK, MCL_CURRENT, MCL_FUTURE, MCL_ONFAULT,
        };
        use crate::syscall::SyscallError;

        for ok_adv in [
            MADV_NORMAL,
            MADV_RANDOM,
            MADV_SEQUENTIAL,
            MADV_WILLNEED,
            MADV_DONTNEED,
            MADV_FREE,
            MADV_REMOVE,
            MADV_DONTFORK,
            MADV_DOFORK,
            MADV_HUGEPAGE,
            MADV_NOHUGEPAGE,
            MADV_DONTDUMP,
            MADV_DODUMP,
            MADV_WIPEONFORK,
            MADV_KEEPONFORK,
            MADV_COLD,
            MADV_PAGEOUT,
            MADV_POPULATE_READ,
            MADV_POPULATE_WRITE,
            MADV_DONTNEED_LOCKED,
        ] {
            assert_eq!(validate_madvise_advice(ok_adv), Ok(()));
        }
        for bad_adv in [-1, 5, 6, 7, 12, 99] {
            assert_eq!(validate_madvise_advice(bad_adv), Err(SyscallError::EINVAL));
        }

        for ok_flags in [
            MCL_CURRENT,
            MCL_FUTURE,
            MCL_CURRENT | MCL_FUTURE,
            MCL_CURRENT | MCL_ONFAULT,
            MCL_FUTURE | MCL_ONFAULT,
            MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT,
        ] {
            assert_eq!(validate_mlockall_flags(ok_flags), Ok(()));
        }
        for bad_flags in [0, MCL_ONFAULT, 0x8, -1] {
            assert_eq!(
                validate_mlockall_flags(bad_flags),
                Err(SyscallError::EINVAL)
            );
        }

        // The same VMA claim and chunk accounting serve mlock and MCL_CURRENT.
        // Never re-enable the untouched shortcut when the next allocation fails.
        use super::{
            MlockPopulation, MmapEntry, MMAP_REGION_FLAG_LAZY_ANON, MMAP_REGION_FLAG_UNFAULTED,
        };
        use x86_64::{structures::paging::PhysFrame, PhysAddr};
        const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
        let mut entry = MmapEntry::from_len_flags(
            (CHUNK + 1) * 0x1000,
            MMAP_REGION_FLAG_LAZY_ANON | MMAP_REGION_FLAG_UNFAULTED,
        );
        entry.claim_for_mlock();
        assert!(entry.is_pending_mprotect() && !entry.is_unfaulted());
        let mut progress = MlockPopulation::default();
        let table = PhysFrame::containing_address(PhysAddr::new(0x4000));
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        progress
            .finish_anon_chunk(CHUNK, alloc::vec![table], Ok(()))
            .unwrap();
        // No successful completion for this VMA, but the first chunk is live.
        entry.clear_pending_mprotect();
        assert!(!entry.has_transient() && !entry.is_unfaulted() && !entry.is_mlocked());
        assert_eq!(progress.anon_pages, CHUNK);
        assert_eq!(progress.pt_frames.as_slice(), &[table]);
        // A page-table allocation may also fail after a partial second chunk.
        let next = PhysFrame::containing_address(PhysAddr::new(0x5000));
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        let rc = progress.finish_anon_chunk(1, alloc::vec![next], Err(SyscallError::ENOMEM));
        assert_eq!(rc, Err(SyscallError::ENOMEM));
        assert_eq!(progress.anon_pages, CHUNK + 1);
        assert_eq!(progress.pt_frames.as_slice(), &[table, next]);
    }

    #[test]
    fn madv_flags_interval_algebra_and_relocation() {
        use crate::process::{MmState, VMA_MADV_DONTDUMP, VMA_MADV_DONTFORK, VMA_MADV_WIPEONFORK};
        mm::publish_heap_budgets();
        let mut mm = MmState::new(0x1000_0000);

        // Set orthogonal flags across overlapping ranges and verify split + merge.
        mm.update_madv_flags(0x1000, 0x5000, VMA_MADV_WIPEONFORK, 0)
            .expect("set wipeonfork");
        mm.update_madv_flags(0x2000, 0x4000, VMA_MADV_DONTDUMP, 0)
            .expect("set dontdump");
        assert_eq!(mm.query_madv_flags(0x1000), VMA_MADV_WIPEONFORK);
        assert_eq!(
            mm.query_madv_flags(0x2000),
            VMA_MADV_WIPEONFORK | VMA_MADV_DONTDUMP
        );
        assert_eq!(mm.query_madv_flags(0x4000), VMA_MADV_WIPEONFORK);
        assert_eq!(mm.query_madv_flags(0x5000), 0);
        assert_eq!(mm.madv_flags.len(), 3);

        // Clear DONTDUMP in the middle -> all 3 segments coalesce back to 1!
        mm.update_madv_flags(0x2000, 0x4000, 0, VMA_MADV_DONTDUMP)
            .expect("clear dontdump");
        assert_eq!(mm.madv_flags.len(), 1);
        assert_eq!(mm.query_madv_flags(0x2000), VMA_MADV_WIPEONFORK);

        // Relocate with growth: tail inherits last-byte flags.
        mm.update_madv_flags(0x3000, 0x5000, VMA_MADV_DONTFORK, 0)
            .expect("set dontfork tail");
        mm.relocate_madv_flags(0x1000, 0x4000, 0x2000_0000, 0x6000)
            .expect("relocate madv flags");
        assert_eq!(mm.query_madv_flags(0x1000), 0);
        assert_eq!(mm.query_madv_flags(0x2000_0000), VMA_MADV_WIPEONFORK);
        assert_eq!(
            mm.query_madv_flags(0x2000_2000),
            VMA_MADV_WIPEONFORK | VMA_MADV_DONTFORK
        );
        assert_eq!(
            mm.query_madv_flags(0x2000_5000),
            VMA_MADV_WIPEONFORK | VMA_MADV_DONTFORK
        );

        // Clear interior range & verify `range_has_madv_flags`.
        mm.clear_madv_flags_range(0x2000_1000, 0x2000_3000);
        assert_eq!(mm.query_madv_flags(0x2000_1000), 0);
        assert!(mm.range_has_madv_flags(0x2000_0000, 0x2000_2000, VMA_MADV_WIPEONFORK));
        assert!(!mm.range_has_madv_flags(0x2000_1000, 0x2000_3000, VMA_MADV_DONTFORK));

        // Sealed-range trimming for DONTFORK child omission.
        mm.seal_range(0x10000, 0x40000).expect("seal");
        mm.trim_sealed_range(0x20000, 0x30000)
            .expect("trim sealed range");
        assert!(mm.is_range_sealed(0x10000, 0x20000));
        assert!(!mm.is_range_sealed(0x20000, 0x30000));
        assert!(mm.is_range_sealed(0x30000, 0x40000));
    }

    fn check_file_mapping_appraisal() {
        use super::{
            check_file_mapping, MappingAppraisals, MappingBacking, MmapEntry, MAP_PRIVATE,
            PROT_EXEC, PROT_READ,
        };
        use crate::process::{FileMmapRegion, MmLock, MmState, MmapFileBacking};
        use crate::syscall::SyscallError;
        use alloc::sync::Arc;

        struct Image(u64, u8);
        impl MmapFileBacking for Image {
            fn dev_ino(&self) -> (u64, u64) {
                (7, 9)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(4097)
            }
            fn ima_path_hash(&self) -> Option<u64> {
                Some(self.0)
            }
            fn ima_exec_pin(&self) -> Result<MappingBacking, SyscallError> {
                Ok(Arc::new(Image(self.0, self.1)))
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError> {
                if self.1 == 2 {
                    return Err(SyscallError::EIO);
                }
                // Short reads, with the distinguishing byte outside the first page.
                let n = buf
                    .len()
                    .min(513)
                    .min(4097usize.saturating_sub(offset as usize));
                buf[..n].fill(0);
                if n > 0 && offset as usize + n == 4097 {
                    buf[n - 1] = self.1;
                }
                Ok(n)
            }
        }
        struct Restore(lsm::ImaMode);
        impl Drop for Restore {
            fn drop(&mut self) {
                lsm::set_ima_mode(self.0);
            }
        }
        let _serial = crate::HOSTED_IMA_MODE_TEST_LOCK.lock();
        let _restore = Restore(lsm::ima_mode());
        let subject = || Some(lsm::ProcessCtx::new(7, 7, 0, 0, 0, 0));
        let id = lsm::hash_ima_path("/lib/appraisal-test.so");
        let image: MappingBacking = Arc::new(Image(id, 0));
        let changed: MappingBacking = Arc::new(Image(id, 1));
        let unreadable: MappingBacking = Arc::new(Image(id, 2));
        let mm = Arc::new(MmLock::new(MmState::new(0x1000_0000)));
        for addr in [0x1000, 0x2000] {
            assert!(mm
                .lock()
                .mmap_regions
                .try_insert(addr, MmapEntry::prot_none_file(4096))
                .is_ok());
            let fr = FileMmapRegion::new(image.clone(), 0, 4096, false, 4097, None, false);
            assert!(mm.lock().file_regions.try_insert(addr, fr).is_ok());
        }
        let prepare = || MappingAppraisals::prepare(|| mm.clone(), 0x1000, 0x3000, PROT_EXEC);
        lsm::set_ima_mode(lsm::ImaMode::Enforce);
        assert!(matches!(
            check_file_mapping(subject, &image, PROT_READ, MAP_PRIVATE),
            Ok(None)
        ));
        assert!(matches!(
            check_file_mapping(subject, &image, PROT_EXEC, MAP_PRIVATE),
            Err(SyscallError::EACCES)
        ));
        assert!(matches!(prepare(), Err(SyscallError::EACCES)));
        lsm::register_reference_hash(id, audit::crypto::sha256_digest(&[0; 4097])).unwrap();
        assert!(matches!(
            check_file_mapping(subject, &image, PROT_EXEC, MAP_PRIVATE),
            Ok(Some(_))
        ));
        assert!(matches!(
            check_file_mapping(subject, &changed, PROT_EXEC, MAP_PRIVATE),
            Err(SyscallError::EACCES)
        ));
        let checked = prepare().unwrap();
        assert_eq!(checked.entries.len(), 1);
        assert!(checked.allows(&image));
        assert!(!checked.allows(&changed));
        let resident = MmapEntry::from_len_flags(
            4096,
            super::MMAP_REGION_FLAG_FILE | super::mmap_prot_to_flags(PROT_READ),
        );
        {
            let mm = mm.lock();
            let fr = mm.file_regions.get(&0x1000).unwrap();
            assert!(!checked.permits_region(fr, resident));
            assert!(checked.permits_region(fr, MmapEntry::prot_none_file(4096)));
        }
        checked.commit(&mut mm.lock(), 0x1000, 0x3000, &[]);
        let child = mm
            .lock()
            .file_regions
            .get(&0x1000)
            .unwrap()
            .clone_for_fork();
        assert!(child.ima_pin.is_some());
        let retiring = [child.ima_pin.clone().unwrap()];
        checked.commit(&mut mm.lock(), 0x1000, 0x2000, &retiring);
        assert!(mm
            .lock()
            .file_regions
            .get(&0x1000)
            .unwrap()
            .ima_pin
            .is_none());
        assert!(mm
            .lock()
            .file_regions
            .get(&0x2000)
            .unwrap()
            .ima_pin
            .is_some());
        drop(checked);
        assert!(matches!(
            check_file_mapping(subject, &unreadable, PROT_EXEC, MAP_PRIVATE),
            Err(SyscallError::EIO)
        ));
        lsm::set_ima_mode(lsm::ImaMode::Audit);
        assert!(matches!(
            check_file_mapping(subject, &unreadable, PROT_EXEC, MAP_PRIVATE),
            Ok(None)
        ));
        assert!(matches!(
            check_file_mapping(subject, &changed, PROT_EXEC, MAP_PRIVATE),
            Ok(None)
        ));
    }

    #[test]
    fn file_mmap_flags_and_offset_validation_contract() {
        check_file_mapping_appraisal();
        use super::{
            validate_file_mmap_offset, validate_mmap_flags, MmapEntry, MmapShape, MAP_FIXED,
            MAP_FIXED_NOREPLACE, MAP_POPULATE, MAP_PRIVATE, MAP_SHARED, MMAP_REGION_FLAG_FILE,
        };
        use crate::syscall::SyscallError;

        // MAP_PRIVATE without MAP_ANONYMOUS is now accepted for file-backed mappings
        // across auto/hint, MAP_FIXED, MAP_FIXED_NOREPLACE, and MAP_POPULATE.
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE),
            Ok(MmapShape {
                anonymous: false,
                shared: false,
                exact: false,
                fixed: false,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_FIXED),
            Ok(MmapShape {
                anonymous: false,
                shared: false,
                exact: false,
                fixed: true,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_FIXED_NOREPLACE | MAP_POPULATE),
            Ok(MmapShape {
                anonymous: false,
                shared: false,
                exact: true,
                fixed: false,
                populate: true,
                hugetlb: false,
                growsdown: false,
            })
        );
        // File-backed MAP_SHARED is accepted across auto/hint, MAP_FIXED,
        // MAP_FIXED_NOREPLACE, and MAP_POPULATE.
        assert_eq!(
            validate_mmap_flags(MAP_SHARED),
            Ok(MmapShape {
                anonymous: false,
                shared: true,
                exact: false,
                fixed: false,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_SHARED | MAP_FIXED),
            Ok(MmapShape {
                anonymous: false,
                shared: true,
                exact: false,
                fixed: true,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_SHARED | MAP_FIXED_NOREPLACE | MAP_POPULATE),
            Ok(MmapShape {
                anonymous: false,
                shared: true,
                exact: true,
                fixed: false,
                populate: true,
                hugetlb: false,
                growsdown: false,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_FIXED | MAP_FIXED_NOREPLACE),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            validate_mmap_flags(MAP_SHARED | MAP_FIXED | MAP_FIXED_NOREPLACE),
            Err(SyscallError::EOPNOTSUPP)
        );

        // Offset alignment, negative rejection, and u64 overflow checks.
        assert_eq!(validate_file_mmap_offset(0, 0x1000), Ok(0));
        assert_eq!(validate_file_mmap_offset(0x2000, 0x3000), Ok(0x2000));
        assert_eq!(
            validate_file_mmap_offset(-0x1000, 0x1000),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_file_mmap_offset(1, 0x1000),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_file_mmap_offset(0x1001, 0x1000),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_file_mmap_offset(i64::MAX & !0xfff, 0x2000),
            Ok((i64::MAX & !0xfff) as u64)
        );

        // MMAP_REGION_FLAG_FILE bit survives PROT_NONE preservation and fork_stripped().
        let pnf = MmapEntry::prot_none_file(0x4000);
        assert!(pnf.is_prot_none() && pnf.is_file() && !pnf.is_shared());
        assert_eq!(pnf.len(), 0x4000);
        assert!(pnf.fork_stripped().is_file());
        assert_eq!(super::mmap_flags_to_perms(pnf.flags()), *b"---p");
        assert_eq!(MMAP_REGION_FLAG_FILE, 1 << 11);

        // Shared file PROT_NONE reservations preserve SHARED | FILE across fork and Path A upgrade.
        let pnsf = MmapEntry::prot_none_shared_file(0x8000);
        assert!(pnsf.is_prot_none() && pnsf.is_shared() && pnsf.is_file());
        assert_eq!(pnsf.len(), 0x8000);
        assert_eq!(super::mmap_flags_to_perms(pnsf.flags()), *b"---s");
        let forked = pnsf.fork_stripped();
        assert!(forked.is_prot_none() && forked.is_shared() && forked.is_file());
        let promoted = MmapEntry::from_len_flags(
            pnsf.len(),
            pnsf.committed_flags_excluding_prot()
                | super::mmap_prot_to_flags(super::PROT_READ | super::PROT_WRITE),
        );
        assert!(!promoted.is_prot_none() && promoted.is_shared() && promoted.is_file());
        assert_eq!(super::mmap_flags_to_perms(promoted.flags()), *b"rw-s");
    }

    #[test]
    fn file_mmap_eof_tail_zero_and_sigbus_classification() {
        use super::file_page_copy_len;

        // 5000-byte file mapped at offset 0 for 3 pages (12288 bytes):
        // - page 0 [0..4096): full 4096 bytes from file
        // - page 1 [4096..8192): 904 bytes from file + 3192 zero tail bytes
        // - page 2 [8192..12288): wholly beyond EOF -> None (SIGBUS)
        assert_eq!(file_page_copy_len(0, 0, 5000), Some(4096));
        assert_eq!(file_page_copy_len(0, 1, 5000), Some(904));
        assert_eq!(file_page_copy_len(0, 2, 5000), None);

        // Exact page-multiple EOF (4096 bytes): page 0 full, page 1 SIGBUS.
        assert_eq!(file_page_copy_len(0, 0, 4096), Some(4096));
        assert_eq!(file_page_copy_len(0, 1, 4096), None);

        // Empty (0-byte) file: even page 0 is wholly beyond EOF -> SIGBUS.
        assert_eq!(file_page_copy_len(0, 0, 0), None);

        // Non-zero file_offset (4096) on 5000-byte file: page 0 gets 904 bytes.
        assert_eq!(file_page_copy_len(4096, 0, 5000), Some(904));
        assert_eq!(file_page_copy_len(4096, 1, 5000), None);
    }

    #[test]
    fn msync_args_and_flags_validation_contract() {
        use super::{validate_msync_args, MS_ASYNC, MS_INVALIDATE, MS_SYNC, USER_SPACE_TOP};
        use crate::syscall::SyscallError;

        // Valid flag combinations and page-aligned ranges.
        assert_eq!(
            validate_msync_args(0x40_0000, 0x1000, 0),
            Ok(Some(0x40_1000))
        );
        assert_eq!(
            validate_msync_args(0x40_0000, 0x1234, MS_SYNC),
            Ok(Some(0x40_2000))
        );
        assert_eq!(
            validate_msync_args(0x40_0000, 0x1000, MS_ASYNC | MS_INVALIDATE),
            Ok(Some(0x40_1000))
        );
        assert_eq!(
            validate_msync_args(0x40_0000, 0x1000, MS_SYNC | MS_INVALIDATE),
            Ok(Some(0x40_1000))
        );
        // len == 0 returns Ok(None) after validating flags and alignment.
        assert_eq!(validate_msync_args(0x40_0000, 0, MS_SYNC), Ok(None));

        // Mutually exclusive MS_ASYNC | MS_SYNC or unknown bits -> EINVAL.
        assert_eq!(
            validate_msync_args(0x40_0000, 0x1000, MS_ASYNC | MS_SYNC),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_msync_args(0x40_0000, 0x1000, 0x80),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_msync_args(0x40_0000, 0, MS_ASYNC | MS_SYNC),
            Err(SyscallError::EINVAL)
        );
        // Unaligned addr -> EINVAL (even for len == 0).
        assert_eq!(
            validate_msync_args(0x40_0001, 0x1000, MS_SYNC),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_msync_args(0x40_0001, 0, MS_SYNC),
            Err(SyscallError::EINVAL)
        );
        // Overflow or past USER_SPACE_TOP -> ENOMEM (Linux mm/msync.c contract).
        assert_eq!(
            validate_msync_args(USER_SPACE_TOP, 0x1000, MS_SYNC),
            Err(SyscallError::ENOMEM)
        );
        assert_eq!(
            validate_msync_args(usize::MAX & !0xfff, 0x2000, MS_SYNC),
            Err(SyscallError::ENOMEM)
        );
    }
}

#[cfg(test)]
mod preflight_tests {
    use super::*;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    const PAGE: usize = 0x1000;
    const BASE: usize = 0x10_0000_0000;

    /// One page of a modeled address space and what resolving it does.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Page {
        Ready,
        /// Present but supervisor-only (the low identity map, before Approach A).
        Supervisor,
        /// Present, user, read-only and not copy-on-write.
        ReadOnly,
        /// Not present; resolving it installs a writable user page.
        Lazy,
        /// Not present; the access succeeds but a racing unmap removes it again.
        Vanishing,
        /// Not present; the access faults (nothing is mapped).
        Unmapped,
        /// Not present; resolving it installs a page the walk then denies.
        LazySupervisor,
        /// Not present, in a read-only region: resolving it installs a
        /// read-only page, and a write probe then faults on it.
        LazyReadOnly,
    }

    fn flags_of(page: Page) -> Option<PageTableFlags> {
        let user = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        match page {
            Page::Ready => Some(user | PageTableFlags::WRITABLE),
            Page::Supervisor => Some(PageTableFlags::PRESENT | PageTableFlags::WRITABLE),
            Page::ReadOnly => Some(user),
            _ => None,
        }
    }

    /// Run the preflight loop over `pages` (page 0 at `BASE`) with the real
    /// classifier. Both callbacks act on the intent the loop hands them, not
    /// on `write`. Returns the result, the probed addresses and the final pages.
    fn run(
        pages: &[Page],
        start: usize,
        len: usize,
        write: bool,
    ) -> (Result<(), SyscallError>, Vec<usize>, Vec<Page>) {
        let space = RefCell::new(pages.to_vec());
        let probes = RefCell::new(Vec::new());
        let end = start + len;
        let result = preflight_user_pages(
            start,
            end,
            write,
            |from, intent| {
                let space = space.borrow();
                let mut page = from;
                while page < end {
                    match classify_user_page(flags_of(space[(page - BASE) / PAGE]), intent) {
                        UserPageState::Ready => {}
                        UserPageState::NotPresent => return Ok(Some(page)),
                        UserPageState::Denied => return Err(SyscallError::EFAULT),
                    }
                    page += PAGE;
                }
                Ok(None)
            },
            |page, intent| {
                probes.borrow_mut().push(page);
                let mut space = space.borrow_mut();
                let slot = &mut space[(page - BASE) / PAGE];
                match *slot {
                    Page::Lazy => *slot = Page::Ready,
                    Page::LazySupervisor => *slot = Page::Supervisor,
                    Page::LazyReadOnly => {
                        *slot = Page::ReadOnly;
                        if intent {
                            return Err(());
                        }
                    }
                    Page::Vanishing => {}
                    Page::Unmapped => return Err(()),
                    present => panic!("probed a present page: {:?}", present),
                }
                Ok(())
            },
        );
        (result, probes.into_inner(), space.into_inner())
    }

    #[test]
    fn page_classification_matches_the_access_contract() {
        let user = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        for write in [false, true] {
            assert_eq!(classify_user_page(None, write), UserPageState::NotPresent);
            assert_eq!(
                classify_user_page(Some(PageTableFlags::USER_ACCESSIBLE), write),
                UserPageState::NotPresent
            );
            assert_eq!(
                classify_user_page(
                    Some(PageTableFlags::PRESENT | PageTableFlags::WRITABLE),
                    write
                ),
                UserPageState::Denied
            );
            assert_eq!(
                classify_user_page(Some(user | PageTableFlags::WRITABLE), write),
                UserPageState::Ready
            );
            assert_eq!(
                classify_user_page(Some(user | PageTableFlags::BIT_9), write),
                UserPageState::Ready
            );
        }
        assert_eq!(classify_user_page(Some(user), false), UserPageState::Ready);
        assert_eq!(classify_user_page(Some(user), true), UserPageState::Denied);
    }

    #[test]
    fn present_pages_are_never_probed() {
        let (result, probes, _) = run(&[Page::Ready; 3], BASE + 0x10, 2 * PAGE, true);
        assert_eq!(result, Ok(()));
        assert!(probes.is_empty());
        // A denied page fails before any later lazy page is touched.
        for denied in [Page::Supervisor, Page::ReadOnly] {
            let pages = [Page::Ready, denied, Page::Lazy];
            let (result, probes, _) = run(&pages, BASE, 3 * PAGE, true);
            assert_eq!(result, Err(SyscallError::EFAULT));
            assert!(probes.is_empty());
        }
    }

    #[test]
    fn lazy_pages_are_resolved_once_at_their_page_base() {
        let pages = [Page::Ready, Page::Lazy, Page::Lazy];
        let (result, probes, space) = run(&pages, BASE + PAGE - 8, PAGE + 16, true);
        assert_eq!(result, Ok(()));
        assert_eq!(probes, [BASE + PAGE, BASE + 2 * PAGE]);
        assert_eq!(space, [Page::Ready; 3]);
        // A buffer starting mid-page probes that page's base word.
        let (result, probes, _) = run(&[Page::Lazy], BASE + 0x123, 4, false);
        assert_eq!(result, Ok(()));
        assert_eq!(probes, [BASE]);
        // The probe count is bounded by the page count.
        let (result, probes, _) = run(&[Page::Lazy; 64], BASE, 64 * PAGE, false);
        assert_eq!(result, Ok(()));
        assert_eq!(probes.len(), 64);
    }

    #[test]
    fn pages_outside_the_range_are_never_probed() {
        let (result, probes, _) = run(&[Page::Ready, Page::Unmapped], BASE, PAGE, true);
        assert_eq!(result, Ok(()));
        assert!(probes.is_empty());
    }

    #[test]
    fn unresolved_or_denied_pages_fail_after_one_probe() {
        for (pages, expected_probes) in [
            ([Page::Lazy, Page::Vanishing, Page::Lazy], 2),
            ([Page::Unmapped, Page::Lazy, Page::Lazy], 1),
            ([Page::LazySupervisor, Page::Lazy, Page::Lazy], 1),
        ] {
            let (result, probes, _) = run(&pages, BASE, 3 * PAGE, true);
            assert_eq!(result, Err(SyscallError::EFAULT));
            assert_eq!(probes.len(), expected_probes);
        }
    }

    #[test]
    fn the_probe_carries_the_requested_access() {
        // A read-only region resolves for a read and stays EFAULT for a write.
        let (result, probes, space) = run(&[Page::LazyReadOnly, Page::Lazy], BASE, 2 * PAGE, false);
        assert_eq!(result, Ok(()));
        assert_eq!(probes, [BASE, BASE + PAGE]);
        assert_eq!(space, [Page::ReadOnly, Page::Ready]);
        let (result, probes, space) = run(&[Page::LazyReadOnly, Page::Lazy], BASE, 2 * PAGE, true);
        assert_eq!(result, Err(SyscallError::EFAULT));
        assert_eq!(probes, [BASE]);
        assert_eq!(space, [Page::ReadOnly, Page::Lazy]);
        // Both callbacks receive the caller's intent on every call.
        for write in [false, true] {
            let seen = RefCell::new(Vec::new());
            let lazy = core::cell::Cell::new(true);
            let result = preflight_user_pages(
                BASE,
                BASE + PAGE,
                write,
                |_, intent| {
                    seen.borrow_mut().push(intent);
                    Ok(lazy.get().then_some(BASE))
                },
                |_, intent| {
                    seen.borrow_mut().push(intent);
                    lazy.set(false);
                    Ok(())
                },
            );
            assert_eq!(result, Ok(()));
            assert_eq!(seen.into_inner(), [write; 3]);
        }
    }

    #[test]
    fn walker_answers_outside_the_range_fail_closed() {
        let end = BASE + 2 * PAGE;
        for bogus in [BASE - PAGE, end, BASE + 8] {
            let mut probes = 0;
            let result = preflight_user_pages(
                BASE,
                end,
                true,
                |_, _| Ok(Some(bogus)),
                |_, _| {
                    probes += 1;
                    Ok(())
                },
            );
            assert_eq!(result, Err(SyscallError::EFAULT));
            assert_eq!(probes, 0);
        }
    }

    #[test]
    fn probe_user_page_span_covers_exact_pages_and_fails_closed() {
        use super::probe_user_page_span;
        use alloc::vec::Vec;

        // Zero length and arithmetic overflow fail closed without probing.
        let mut count = 0;
        assert_eq!(
            probe_user_page_span(BASE, 0, |_| {
                count += 1;
                Ok(())
            }),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            probe_user_page_span(usize::MAX - 8, 16, |_| {
                count += 1;
                Ok(())
            }),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(count, 0);

        // Single-page aligned and unaligned spans probe exactly one page.
        let mut visited = Vec::new();
        assert_eq!(
            probe_user_page_span(BASE + 64, 4, |p| {
                visited.push(p);
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(visited, alloc::vec![BASE]);

        // Unaligned cross-page span probes every intersecting 4 KiB page.
        visited.clear();
        assert_eq!(
            probe_user_page_span(BASE + PAGE - 8, 16, |p| {
                visited.push(p);
                Ok(())
            }),
            Ok(())
        );
        assert_eq!(visited, alloc::vec![BASE, BASE + PAGE]);

        // Probe error aborts immediately and returns EFAULT.
        visited.clear();
        assert_eq!(
            probe_user_page_span(BASE, 3 * PAGE, |p| {
                visited.push(p);
                if p == BASE + PAGE {
                    Err(())
                } else {
                    Ok(())
                }
            }),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(visited, alloc::vec![BASE, BASE + PAGE]);
    }
}

/// 从用户态缓冲区安全复制数据到内核缓冲区
///
/// 使用容错拷贝机制：如果在拷贝过程中发生页错误，
/// 会返回 EFAULT 而非导致内核 panic（解决 TOCTOU 竞态条件）。
///
/// # Arguments
/// * `dest` - 内核缓冲区（目标）
/// * `user_src` - 用户空间缓冲区（源）
///
/// # Returns
/// 复制成功返回 Ok(()), 如果用户内存未映射返回 EFAULT
pub(super) fn copy_from_user(dest: &mut [u8], user_src: *const u8) -> Result<(), SyscallError> {
    if dest.is_empty() {
        return Ok(());
    }

    // 先进行基本的边界检查（地址范围验证）
    validate_user_ptr(user_src, dest.len())?;

    // 使用容错拷贝：逐字节复制，页错误时返回 EFAULT
    crate::usercopy::copy_from_user_safe(dest, user_src).map_err(|_| SyscallError::EFAULT)
}

/// 将内核缓冲区的数据安全复制到用户态缓冲区
///
/// 使用容错拷贝机制：如果在拷贝过程中发生页错误，
/// 会返回 EFAULT 而非导致内核 panic（解决 TOCTOU 竞态条件）。
///
/// 注意：COW 页面会在写入时触发页错误，由 COW 处理器创建可写副本。
///
/// # Arguments
/// * `user_dst` - 用户空间缓冲区（目标）
/// * `src` - 内核缓冲区（源）
///
/// # Returns
/// 复制成功返回 Ok(()), 如果用户内存未映射或不可写返回 EFAULT
// M0 #1 (auxv): widened to pub(crate) so the shared initial-user-stack builder
// (crate::user_stack::build_initial_user_stack) can perform its single bulk copy
// into the target address space. Still kernel_core-internal.
pub(crate) fn copy_to_user(user_dst: *mut u8, src: &[u8]) -> Result<(), SyscallError> {
    if src.is_empty() {
        return Ok(());
    }

    // 先进行基本的边界检查（地址范围验证）
    validate_user_ptr(user_dst as *const u8, src.len())?;

    // 使用容错拷贝：逐字节复制，页错误时返回 EFAULT
    // COW 页面会在 usercopy 过程中触发 #PF，由 COW 处理器处理
    crate::usercopy::copy_to_user_safe(user_dst, src).map_err(|_| SyscallError::EFAULT)
}

/// C3 (#90): write a TID to a user `pid_t` word (`CLONE_PARENT_SETTID`,
/// `CLONE_CHILD_SETTID`) as one store; see `process::store_user_tid_word`.
pub(super) fn store_user_tid(user_dst: *mut i32, tid: ProcessId) -> Result<(), SyscallError> {
    validate_user_ptr(user_dst as *const u8, mem::size_of::<i32>())?;
    crate::process::store_user_tid_word(user_dst as usize, tid as u32)
        .map_err(|()| SyscallError::EFAULT)
}

/// 从用户空间复制以 '\0' 结尾的 C 字符串到内核缓冲区
///
/// V-2 fix: 使用 usercopy 容错拷贝机制，防止 TOCTOU 攻击。
/// 如果用户在验证后取消映射内存，copy_from_user_safe 会安全返回错误
/// 而不是导致内核 panic。
///
// Fallible String construction from &str. The infallible
// .to_string() panics under OOM via alloc_error_handler. All path
// syscalls (open, stat, openat, fstatat) use this instead.
#[inline]
pub(super) fn try_str_to_string(s: &str) -> Result<String, SyscallError> {
    let mut owned = String::new();
    owned
        .try_reserve_exact(s.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    owned.push_str(s);
    Ok(owned)
}

/// 逐字节读取直到遇到 NUL 终止符，限制最大长度防止恶意无限字符串。
/// Copy a NUL-terminated userspace C-string up to `max_len` bytes (clamped to
/// `MAX_ARG_STRLEN`), staging short strings (`<= 256 B`) on the stack and
/// allocating exact capacity so empty/short strings never waste 256 B each.
pub(super) fn copy_user_cstring_bounded(
    ptr: *const u8,
    max_len: usize,
) -> Result<Vec<u8>, SyscallError> {
    if ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let limit = max_len.min(MAX_ARG_STRLEN);
    let mut stack_buf = [0u8; 256];
    let stack_cap = limit.min(stack_buf.len());
    let mut heap_buf: Option<Vec<u8>> = None;

    for i in 0..=limit {
        let mut byte = [0u8; 1];
        let src_addr = (ptr as usize).wrapping_add(i) as *const u8;
        crate::usercopy::copy_from_user_safe(&mut byte, src_addr)
            .map_err(|_| SyscallError::EFAULT)?;

        if byte[0] == 0 {
            return match heap_buf {
                Some(mut v) => {
                    v.shrink_to_fit();
                    Ok(v)
                }
                None => {
                    let mut v = Vec::new();
                    if i > 0 {
                        v.try_reserve_exact(i).map_err(|_| SyscallError::ENOMEM)?;
                        v.extend_from_slice(&stack_buf[..i]);
                    }
                    Ok(v)
                }
            };
        }

        if i < stack_cap {
            stack_buf[i] = byte[0];
        } else {
            let v = match heap_buf.as_mut() {
                Some(v) => v,
                None => {
                    let mut v = Vec::new();
                    v.try_reserve(stack_cap.saturating_add(256).min(limit))
                        .map_err(|_| SyscallError::ENOMEM)?;
                    v.extend_from_slice(&stack_buf[..stack_cap]);
                    heap_buf = Some(v);
                    heap_buf.as_mut().unwrap()
                }
            };
            if v.try_reserve(1).is_err() {
                return Err(SyscallError::ENOMEM);
            }
            v.push(byte[0]);
        }
    }

    // 字符串超过最大长度限制
    Err(SyscallError::E2BIG)
}

pub(super) fn copy_user_cstring(ptr: *const u8) -> Result<Vec<u8>, SyscallError> {
    copy_user_cstring_bounded(ptr, MAX_ARG_STRLEN)
}

/// Compute the conservative `HeapClass::Exec` transaction byte reservation needed
/// for `(total_str_bytes, total_entries)` so RAM-scaled `argv`/`envp` staging
/// (>256 KiB or >1,024 entries) is strictly admitted before allocation.
#[inline]
pub(super) fn required_exec_arg_peak_bytes(
    total_str_bytes: usize,
    total_entries: usize,
) -> Result<usize, SyscallError> {
    let extra_str = total_str_bytes.saturating_sub(MAX_ARG_TOTAL);
    let extra_entries = total_entries.saturating_sub(MAX_ARG_COUNT);
    if extra_str == 0 && extra_entries == 0 {
        return Ok(mm::EXEC_TRANSACTION_PEAK_BYTES);
    }
    // 4x string excess covers original Vec + Vec growth slack + shebang clone +
    // user_stack::assemble_buffer; 96 B/entry covers Vec<u8> header + doubling +
    // argv_ptrs/envp_ptrs + initial-stack pointer word + allocator slack.
    let str_charge = extra_str.checked_mul(4).ok_or(SyscallError::ENOMEM)?;
    let entry_charge = extra_entries.checked_mul(96).ok_or(SyscallError::ENOMEM)?;
    mm::EXEC_TRANSACTION_PEAK_BYTES
        .checked_add(str_charge)
        .and_then(|v| v.checked_add(entry_charge))
        .ok_or(SyscallError::ENOMEM)
}

/// 将用户空间的字符串指针数组（以 NULL 结尾）复制到内核
///
/// V-2 fix: 使用 usercopy 容错拷贝机制读取指针数组，防止 TOCTOU 攻击。
///
/// 用于 exec 的 argv 和 envp 参数
/// N4: Copy a NULL-terminated userspace string pointer array while debiting a
/// shared `total_bytes` budget (capped at `runtime_max_arg_total()` across
/// `argv` + `envp` combined, including every NUL terminator) and dynamically
/// expanding the caller's `TransientPeakGuard` whenever scaled arguments exceed
/// the 1x 256 KiB / 1,024-entry baseline.
pub(super) fn copy_user_str_array_budgeted(
    list_ptr: *const *const u8,
    total_bytes: &mut usize,
    total_entries: &mut usize,
    peak: &mut mm::TransientPeakGuard,
) -> Result<Vec<Vec<u8>>, SyscallError> {
    // NULL 指针表示空数组
    if list_ptr.is_null() {
        return Ok(Vec::new());
    }

    let word = mem::size_of::<usize>();
    let base = list_ptr as usize;
    let mut items: Vec<Vec<u8>> = Vec::new();

    let max_arg_total = runtime_max_arg_total();
    let max_arg_count = runtime_max_arg_count();
    for idx in 0..max_arg_count {
        let entry_addr = base.checked_add(idx * word).ok_or(SyscallError::EFAULT)?;

        let mut raw_ptr = [0u8; core::mem::size_of::<usize>()];
        crate::usercopy::copy_from_user_safe(&mut raw_ptr, entry_addr as *const u8)
            .map_err(|_| SyscallError::EFAULT)?;
        let entry = usize::from_ne_bytes(raw_ptr) as *const u8;

        if entry.is_null() {
            break;
        }

        // Admit the prospective entry slot before copying string bytes.
        let next_entries = total_entries.checked_add(1).ok_or(SyscallError::E2BIG)?;
        let remaining_bytes = max_arg_total.saturating_sub(*total_bytes);
        if remaining_bytes == 0 {
            return Err(SyscallError::E2BIG);
        }
        // Admit worst-case prospective byte reservation before growing past 1x.
        let pre_peak = required_exec_arg_peak_bytes(*total_bytes, next_entries)?;
        peak.ensure_at_least(pre_peak)
            .map_err(|_| SyscallError::ENOMEM)?;

        // Cap per-string copy to remaining budget (minus 1 B for NUL) so a
        // huge string cannot transiently over-allocate past `max_arg_total`.
        let max_str_len = remaining_bytes - 1;
        let s = copy_user_cstring_bounded(entry, max_str_len)?;
        let next_total = total_bytes
            .checked_add(s.len())
            .and_then(|n| n.checked_add(1))
            .ok_or(SyscallError::E2BIG)?;
        if next_total > max_arg_total {
            return Err(SyscallError::E2BIG);
        }
        let post_peak = required_exec_arg_peak_bytes(next_total, next_entries)?;
        peak.ensure_at_least(post_peak)
            .map_err(|_| SyscallError::ENOMEM)?;

        *total_bytes = next_total;
        *total_entries = next_entries;

        items.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        items.push(s);
    }

    // 检查是否超过最大参数数量（没有遇到 NULL 终止）
    if items.len() == max_arg_count {
        return Err(SyscallError::E2BIG);
    }

    Ok(items)
}

// ============================================================================
// 内存管理系统调用
// ============================================================================

/// 页大小
pub(super) const PAGE_SIZE: usize = 0x1000;

// mmap flag values and the supported private/shared-anonymous shapes.
// Keep these values in one place so the syscall, its oracle, and the userspace
// ABI agree on the fail-closed boundary.
// - `addr != 0` without `MAP_FIXED`/`MAP_FIXED_NOREPLACE`: hint with auto fallback.
// - `MAP_FIXED_NOREPLACE`: place exactly at `addr`, or fail with `EEXIST`.
// - `MAP_FIXED`: place exactly at `addr`, atomically replacing overlapping
//   `mmap_regions` while still protecting stack, active `brk`, and ELF mappings.
// - Combining `MAP_FIXED | MAP_FIXED_NOREPLACE` remains fail-closed (`EOPNOTSUPP`).
pub(super) const MAP_SHARED: i32 = 0x01;
pub(super) const MAP_PRIVATE: i32 = 0x02;
pub(super) const MAP_FIXED: i32 = 0x10;
pub(super) const MAP_ANONYMOUS: i32 = 0x20;
/// x86-64: keep the entire non-fixed mapping below 2 GiB.
pub(super) const MAP_32BIT: i32 = 0x40;
/// Linux x86-64: create a downward-growing stack-like VMA (#471).
pub(super) const MAP_GROWSDOWN: i32 = 0x0100;
const MAP_32BIT_END: usize = 1 << 31;
/// Linux ABI compatibility flags ignored by the kernel since Linux 2.0/2.6
/// (glibc `ld.so` passes `MAP_DENYWRITE` when mapping shared libraries;
/// `posix_spawn`/`pthread_create` pass `MAP_STACK`; `MAP_NORESERVE` is ignored
/// under `OvercommitPolicy::Never` matching Linux `vm.overcommit_memory=2`).
pub(super) const MAP_DENYWRITE: i32 = 0x0800;
pub(super) const MAP_EXECUTABLE: i32 = 0x1000;
pub(super) const MAP_NORESERVE: i32 = 0x4000;
pub(super) const MAP_POPULATE: i32 = 0x8000;
pub(super) const MAP_STACK: i32 = 0x2_0000;
pub(super) const MAP_HUGETLB: i32 = 0x4_0000;
pub(super) const MAP_HUGE_SHIFT: u32 = 26;
pub(super) const MAP_HUGE_MASK: u32 = 0x3f;
pub(super) const MAP_HUGE_2MB_LOG2: u32 = 21;
pub(super) const MAP_HUGE_2MB: i32 = (MAP_HUGE_2MB_LOG2 << MAP_HUGE_SHIFT) as i32;
pub(super) const MAP_FIXED_NOREPLACE: i32 = 0x10_0000;
pub(super) const MAP_SHARED_VALIDATE: i32 = 0x03;
pub(super) const SUPPORTED_MMAP_FLAGS: i32 = MAP_PRIVATE | MAP_ANONYMOUS;
pub(super) const SUPPORTED_SHARED_MMAP_FLAGS: i32 = MAP_SHARED | MAP_ANONYMOUS;

/// Linux x86-64 `madvise(2)` advice values.
pub(super) const MADV_NORMAL: i32 = 0;
pub(super) const MADV_RANDOM: i32 = 1;
pub(super) const MADV_SEQUENTIAL: i32 = 2;
pub(super) const MADV_WILLNEED: i32 = 3;
pub(super) const MADV_DONTNEED: i32 = 4;
pub(super) const MADV_FREE: i32 = 8;
pub(super) const MADV_REMOVE: i32 = 9;
pub(super) const MADV_DONTFORK: i32 = 10;
pub(super) const MADV_DOFORK: i32 = 11;
pub(super) const MADV_HUGEPAGE: i32 = 14;
pub(super) const MADV_NOHUGEPAGE: i32 = 15;
pub(super) const MADV_DONTDUMP: i32 = 16;
pub(super) const MADV_DODUMP: i32 = 17;
pub(super) const MADV_WIPEONFORK: i32 = 18;
pub(super) const MADV_KEEPONFORK: i32 = 19;
pub(super) const MADV_COLD: i32 = 20;
pub(super) const MADV_PAGEOUT: i32 = 21;
pub(super) const MADV_POPULATE_READ: i32 = 22;
pub(super) const MADV_POPULATE_WRITE: i32 = 23;
pub(super) const MADV_DONTNEED_LOCKED: i32 = 24;

/// Linux x86-64 `mlockall(2)` flag bits.
pub(super) const MCL_CURRENT: i32 = 1;
pub(super) const MCL_FUTURE: i32 = 2;
pub(super) const MCL_ONFAULT: i32 = 4;

/// Explicit overcommit admission policy for lazy private-anonymous mappings
/// (mirrors Linux `vm.overcommit_memory`: 0=Heuristic, 1=Always, 2=Never).
///
/// Because Nilix is a swapless kernel, the default stated policy is
/// `OvercommitPolicy::Never` (strict RAM + reclaimable clean page-cache admission):
/// - `PROT_NONE` virtual reservations remain free (no RAM or cgroup charge),
///   supporting dynamic-linker whole-object window reservation + `MAP_FIXED` segments.
/// - Lazy `MAP_PRIVATE | MAP_ANONYMOUS` mappings still defer physical frame
///   allocation to first `#PF`, while guaranteeing at `mmap()` time that the
///   request fits within `free_pages + reclaimable_clean_page_cache` (so N3.1c
///   page-cache residency never causes false `ENOMEM` and touching an admitted
///   mapping cannot deadlock a swapless process in OOM).
/// - Cgroup `memory.max` (`cgroup::try_charge_memory`) and `RLIMIT_AS` are ALWAYS
///   enforced regardless of policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OvercommitPolicy {
    /// Linux `vm.overcommit_memory = 0`: allow lazy reservations up to
    /// `free_pages + reclaimable_clean_page_cache + total_managed_pages / 2`.
    Heuristic = 0,
    /// Allow sparse virtual arenas up to `16 * total_managed_pages` (guards only
    /// against 64-bit wrap/absurd requests).
    Always = 1,
    /// Default on swapless Nilix (`vm.overcommit_memory = 2`, ratio 100%):
    /// require `requested_pages <= free_pages + reclaimable_clean_page_cache`.
    Never = 2,
}

static OVERCOMMIT_POLICY: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(OvercommitPolicy::Never as u8);

/// Return the active kernel overcommit admission policy.
#[inline]
pub fn current_overcommit_policy() -> OvercommitPolicy {
    match OVERCOMMIT_POLICY.load(core::sync::atomic::Ordering::Relaxed) {
        0 => OvercommitPolicy::Heuristic,
        1 => OvercommitPolicy::Always,
        _ => OvercommitPolicy::Never,
    }
}

/// Update the active kernel overcommit admission policy (`/proc/sys/vm/overcommit_memory`).
#[inline]
pub fn set_overcommit_policy(policy: OvercommitPolicy) {
    OVERCOMMIT_POLICY.store(policy as u8, core::sync::atomic::Ordering::Release);
}

/// Pure overcommit admission decision for lazy private-anonymous mappings.
#[inline]
pub fn check_overcommit_admission(
    policy: OvercommitPolicy,
    requested_pages: usize,
    free_pages: usize,
    reclaimable_pages: usize,
    total_pages: usize,
) -> bool {
    if requested_pages == 0 {
        return true;
    }
    match policy {
        OvercommitPolicy::Always => requested_pages <= total_pages.saturating_mul(16),
        OvercommitPolicy::Never => requested_pages <= free_pages.saturating_add(reclaimable_pages),
        OvercommitPolicy::Heuristic => {
            let ceiling = free_pages
                .saturating_add(reclaimable_pages)
                .saturating_add(total_pages / 2);
            requested_pages <= ceiling
        }
    }
}

/// Return `true` iff buddy reports at least `needed_pages` free frames (or
/// stats are unavailable), reclaiming empty per-CPU/cached slabs and
/// rechecking actual free frames once before refusing with `ENOMEM`.
#[inline]
fn has_enough_free_pages_after_slab_reclaim(needed_pages: usize) -> bool {
    if needed_pages == 0 {
        return true;
    }
    let Some(stats) = mm::buddy_allocator::get_allocator_stats() else {
        return true;
    };
    if stats.free_pages >= needed_pages {
        return true;
    }
    // Requests exceeding total managed RAM can never be satisfied by slab reclaim;
    // avoid evicting active per-CPU slabs across CPUs for an impossible mapping.
    if needed_pages > stats.total_pages {
        return false;
    }
    let _ = mm::reclaim_slab_caches();
    mm::buddy_allocator::get_allocator_stats()
        .is_none_or(|refreshed| refreshed.free_pages >= needed_pages)
}

/// Live physical-RAM overcommit check for lazy private-anonymous `mmap`/`mremap`.
fn admit_lazy_anon_overcommit(requested_pages: usize) -> bool {
    if requested_pages == 0 {
        return true;
    }
    let policy = current_overcommit_policy();
    // Fast path: when raw buddy free pages already satisfy the request, skip
    // scanning all 64 PCP slots and reading page-cache counters.
    if mm::buddy_allocator::has_at_least_free_pages(requested_pages) {
        return true;
    }
    let check_once = || -> (bool, usize) {
        let Some((free_pages, total_pages)) = mm::buddy_allocator::free_and_total_pages() else {
            return (true, usize::MAX);
        };
        let pc = mm::PAGE_CACHE.stats();
        let reclaimable = pc.nr_pages.saturating_sub(pc.nr_dirty) as usize;
        let ok = check_overcommit_admission(
            policy,
            requested_pages,
            free_pages,
            reclaimable,
            total_pages,
        );
        (ok, total_pages)
    };
    let (admitted, total_pages) = check_once();
    if admitted {
        return true;
    }
    // Skip global slab drain when no amount of reclaimed RAM could satisfy the
    // active overcommit policy (`Always` depends only on `total_pages`; `Never`
    // caps at `total_pages`; `Heuristic` caps at `total_pages + total_pages / 2`).
    if matches!(policy, OvercommitPolicy::Always)
        || !check_overcommit_admission(policy, requested_pages, total_pages, 0, total_pages)
    {
        return false;
    }
    let _ = mm::reclaim_slab_caches();
    check_once().0
}

/// Lock-free, allocation-free overcommit admission for `#PF` (`MAP_GROWSDOWN`).
///
/// Returns `Ok(())` when admitted, `Err(true)` when bounded reclaim with IRQs
/// enabled could satisfy the active overcommit policy, or `Err(false)` when
/// impossible even after full reclaim.
fn admit_lazy_anon_overcommit_nonblocking(requested_pages: usize) -> Result<(), bool> {
    if requested_pages == 0 {
        return Ok(());
    }
    let policy = current_overcommit_policy();
    // Strictly lock-free: never call `has_at_least_free_pages`, which falls
    // back to the blocking buddy lock under `#PF` when free pages < req + 512.
    let Some((free_pages, total_pages)) = mm::buddy_allocator::free_and_total_pages_fast() else {
        return Ok(());
    };
    if free_pages >= requested_pages {
        return Ok(());
    }
    let reclaimable = mm::PAGE_CACHE.reclaimable_pages_fast();
    if check_overcommit_admission(
        policy,
        requested_pages,
        free_pages,
        reclaimable,
        total_pages,
    ) {
        return Ok(());
    }
    let could_reclaim = !matches!(policy, OvercommitPolicy::Always)
        && check_overcommit_admission(policy, requested_pages, total_pages, 0, total_pages);
    Err(could_reclaim)
}

/// Extra `shared_fault_pt_frames` slots to pre-reserve during `sys_mmap(...,
/// MAP_GROWSDOWN)` and `fork()` so subsequent downward `#PF` expansions up to
/// `RLIMIT_STACK` (capped at 64 MiB) satisfy the allocation-free `#PF` contract.
///
/// When `coalesces` is `false` (eager `MAP_POPULATE` / `MCL_FUTURE` or
/// `MLOCKED` growsdown VMAs), downward growth creates a separate lazy VMA whose
/// full `shared_pt_bound(floor, extra_grow)` is added on top of
/// `lazy_pt_bound_slots` instead of replacing `base_bound`.
pub(crate) fn growsdown_extra_pt_slots(
    base: usize,
    length_aligned: usize,
    rlim_stack: u64,
    coalesces: bool,
) -> usize {
    const MAX_PRERESERVE_GROW_BYTES: usize = 64 * 1024 * 1024;
    let max_total = if rlim_stack == crate::process::RLIM_INFINITY {
        MAX_PRERESERVE_GROW_BYTES
    } else {
        usize::try_from(rlim_stack)
            .unwrap_or(MAX_PRERESERVE_GROW_BYTES)
            .min(MAX_PRERESERVE_GROW_BYTES)
    };
    let extra_grow = max_total
        .saturating_sub(length_aligned)
        .min(base.saturating_sub(crate::usercopy::MMAP_MIN_ADDR));
    if extra_grow == 0 {
        return 0;
    }
    let floor = base - extra_grow;
    if !coalesces {
        return crate::process::MmState::shared_pt_bound(floor, extra_grow).unwrap_or(0);
    }
    let full_len = length_aligned.saturating_add(extra_grow);
    let full_bound = crate::process::MmState::shared_pt_bound(floor, full_len).unwrap_or(0);
    let base_bound = crate::process::MmState::shared_pt_bound(base, length_aligned).unwrap_or(0);
    full_bound.saturating_sub(base_bound)
}

#[inline]
pub(super) fn validate_madvise_advice(advice: i32) -> Result<(), SyscallError> {
    match advice {
        MADV_NORMAL | MADV_RANDOM | MADV_SEQUENTIAL | MADV_WILLNEED | MADV_DONTNEED | MADV_FREE
        | MADV_REMOVE | MADV_DONTFORK | MADV_DOFORK | MADV_HUGEPAGE | MADV_NOHUGEPAGE
        | MADV_DONTDUMP | MADV_DODUMP | MADV_WIPEONFORK | MADV_KEEPONFORK | MADV_COLD
        | MADV_PAGEOUT | MADV_POPULATE_READ | MADV_POPULATE_WRITE | MADV_DONTNEED_LOCKED => Ok(()),
        _ => Err(SyscallError::EINVAL),
    }
}

#[inline]
pub(super) fn validate_mlockall_flags(flags: i32) -> Result<(), SyscallError> {
    let valid = MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT;
    if flags == 0 || (flags & !valid) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & (MCL_CURRENT | MCL_FUTURE)) == 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// The mapping a supported flag word asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MmapShape {
    /// `MAP_ANONYMOUS`: anonymous mapping (no backing file).
    pub(super) anonymous: bool,
    pub(super) shared: bool,
    /// `MAP_FIXED_NOREPLACE`: exactly at `addr`, or fail.
    pub(super) exact: bool,
    /// `MAP_FIXED`: exactly at `addr`, replacing overlapping `mmap_regions`.
    pub(super) fixed: bool,
    /// `MAP_POPULATE`: eagerly back private anonymous pages before returning.
    pub(super) populate: bool,
    /// `MAP_HUGETLB`: explicit 2 MiB huge-page mapping (`MAP_HUGE_2MB` or default).
    pub(super) hugetlb: bool,
    /// `MAP_GROWSDOWN`: downward auto-growing stack-like private VMA (#471).
    pub(super) growsdown: bool,
}

#[inline]
pub(super) fn validate_mmap_flags(flags: i32) -> Result<MmapShape, SyscallError> {
    let exact = flags & MAP_FIXED_NOREPLACE != 0;
    let fixed = flags & MAP_FIXED != 0;
    let populate = flags & MAP_POPULATE != 0;
    let hugetlb = flags & MAP_HUGETLB != 0;
    let growsdown = flags & MAP_GROWSDOWN != 0;
    if exact && fixed {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let huge_size_bits = ((flags as u32) >> MAP_HUGE_SHIFT) & MAP_HUGE_MASK;
    if huge_size_bits != 0 {
        if !hugetlb || huge_size_bits != MAP_HUGE_2MB_LOG2 {
            return Err(SyscallError::EOPNOTSUPP);
        }
    }
    let mut base_mask = MAP_FIXED_NOREPLACE
        | MAP_32BIT
        | MAP_GROWSDOWN
        | MAP_FIXED
        | MAP_POPULATE
        | MAP_DENYWRITE
        | MAP_EXECUTABLE
        | MAP_NORESERVE
        | MAP_STACK;
    if hugetlb {
        base_mask |= MAP_HUGETLB | ((MAP_HUGE_MASK << MAP_HUGE_SHIFT) as i32);
    }
    match flags & !base_mask {
        SUPPORTED_MMAP_FLAGS => {
            if hugetlb && growsdown {
                return Err(SyscallError::EINVAL);
            }
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact,
                fixed,
                populate,
                hugetlb,
                growsdown,
            })
        }
        SUPPORTED_SHARED_MMAP_FLAGS if !populate && !hugetlb => {
            if growsdown {
                return Err(SyscallError::EINVAL);
            }
            Ok(MmapShape {
                anonymous: true,
                shared: true,
                exact,
                fixed,
                populate: false,
                hugetlb: false,
                growsdown: false,
            })
        }
        // file-backed private mapping (`MAP_PRIVATE` without `MAP_ANONYMOUS`).
        MAP_PRIVATE if !hugetlb => {
            if growsdown {
                return Err(SyscallError::EINVAL);
            }
            Ok(MmapShape {
                anonymous: false,
                shared: false,
                exact,
                fixed,
                populate,
                hugetlb: false,
                growsdown: false,
            })
        }
        // file-backed shared mapping (`MAP_SHARED` without `MAP_ANONYMOUS`).
        MAP_SHARED if !hugetlb => {
            if growsdown {
                return Err(SyscallError::EINVAL);
            }
            Ok(MmapShape {
                anonymous: false,
                shared: true,
                exact,
                fixed,
                populate,
                hugetlb: false,
                growsdown: false,
            })
        }
        _ => Err(SyscallError::EOPNOTSUPP),
    }
}

/// Validate a file-backed `mmap(2)` byte offset: non-negative, page-aligned,
/// and non-overflowing across `length_aligned`.
#[inline]
pub(super) fn validate_file_mmap_offset(
    offset: i64,
    length_aligned: usize,
) -> Result<u64, SyscallError> {
    if offset < 0 {
        return Err(SyscallError::EINVAL);
    }
    let off = offset as u64;
    if (off & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let _ = off
        .checked_add(length_aligned as u64)
        .ok_or(SyscallError::EOVERFLOW)?;
    Ok(off)
}

/// Return how many bytes of `page_index` (relative to `file_offset`) lie
/// within `file_size`, or `None` if the entire 4 KiB page starts at/beyond EOF
/// (which POSIX `mmap(2)` leaves unmapped to deliver `SIGBUS`).
#[inline]
pub(super) fn file_page_copy_len(
    file_offset: u64,
    page_index: usize,
    file_size: u64,
) -> Option<usize> {
    let page_off = file_offset.checked_add((page_index as u64).checked_mul(0x1000)?)?;
    if page_off >= file_size {
        return None;
    }
    Some((file_size - page_off).min(0x1000) as usize)
}

/// + N3.2a/b: pure flag contract oracle used by the hosted/integration gates.
/// The production path invokes the same validator after the LSM hook, before
/// any address-space state is changed.
pub fn run_mmap_flags_self_test() {
    for (flags, anonymous, shared, exact, fixed, populate) in [
        (
            MAP_PRIVATE | MAP_ANONYMOUS,
            true,
            false,
            false,
            false,
            false,
        ),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE,
            true,
            false,
            false,
            false,
            true,
        ),
        (MAP_SHARED | MAP_ANONYMOUS, true, true, false, false, false),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
            true,
            false,
            true,
            false,
            false,
        ),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_POPULATE,
            true,
            false,
            true,
            false,
            true,
        ),
        (
            MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
            true,
            true,
            true,
            false,
            false,
        ),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
            true,
            false,
            false,
            true,
            false,
        ),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_POPULATE,
            true,
            false,
            false,
            true,
            true,
        ),
        (
            MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED,
            true,
            true,
            false,
            true,
            false,
        ),
        (MAP_PRIVATE, false, false, false, false, false),
        (MAP_PRIVATE | MAP_FIXED, false, false, false, true, false),
        (
            MAP_PRIVATE | MAP_FIXED_NOREPLACE,
            false,
            false,
            true,
            false,
            false,
        ),
        (MAP_PRIVATE | MAP_POPULATE, false, false, false, false, true),
        (MAP_SHARED, false, true, false, false, false),
        (MAP_SHARED | MAP_FIXED, false, true, false, true, false),
        (
            MAP_SHARED | MAP_FIXED_NOREPLACE,
            false,
            true,
            true,
            false,
            false,
        ),
        (MAP_SHARED | MAP_POPULATE, false, true, false, false, true),
        (
            MAP_PRIVATE | MAP_DENYWRITE,
            false,
            false,
            false,
            false,
            false,
        ),
        (
            MAP_PRIVATE | MAP_FIXED | MAP_DENYWRITE | MAP_EXECUTABLE,
            false,
            false,
            false,
            true,
            false,
        ),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK,
            true,
            false,
            false,
            false,
            false,
        ),
        (
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
            true,
            false,
            false,
            false,
            false,
        ),
    ] {
        assert_eq!(
            validate_mmap_flags(flags),
            Ok(MmapShape {
                anonymous,
                shared,
                exact,
                fixed,
                populate,
                hugetlb: false,
                growsdown: false,
            }),
            "supported mmap flags: {flags:#x}"
        );
    }
    assert_eq!(
        validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_GROWSDOWN),
        Ok(MmapShape {
            anonymous: true,
            shared: false,
            exact: false,
            fixed: false,
            populate: false,
            hugetlb: false,
            growsdown: true,
        })
    );
    assert_eq!(
        validate_mmap_flags(MAP_SHARED | MAP_ANONYMOUS | MAP_GROWSDOWN),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        validate_mmap_flags(MAP_SHARED | MAP_GROWSDOWN),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        validate_mmap_flags(MAP_PRIVATE | MAP_GROWSDOWN),
        Err(SyscallError::EINVAL)
    );
    assert_eq!(
        validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_GROWSDOWN),
        Err(SyscallError::EINVAL)
    );
    for flags in [
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB,
    ] {
        assert_eq!(
            validate_mmap_flags(flags),
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact: false,
                fixed: false,
                populate: false,
                hugetlb: true,
                growsdown: false,
            }),
            "supported hugetlb mmap flags: {flags:#x}"
        );
    }
    for flags in [
        0,
        MAP_SHARED_VALIDATE,
        MAP_FIXED_NOREPLACE,
        MAP_PRIVATE | MAP_FIXED | MAP_FIXED_NOREPLACE,
        MAP_SHARED | MAP_FIXED | MAP_FIXED_NOREPLACE,
        MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
        MAP_SHARED | MAP_FIXED | MAP_ANONYMOUS | MAP_POPULATE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | ((30u32 << MAP_HUGE_SHIFT) as i32), // MAP_HUGE_1GB
        MAP_SHARED | MAP_ANONYMOUS | MAP_HUGETLB,
        MAP_PRIVATE | MAP_HUGETLB,
        -1,
    ] {
        assert_eq!(
            validate_mmap_flags(flags),
            Err(SyscallError::EOPNOTSUPP),
            "unsupported mmap flags must fail closed: {flags:#x}"
        );
    }
    // What each placement arm does with a range it cannot use.
    use MmapRangeError::{BelowMin, Corrupt, Occupied, PastTop, Unaligned};
    for (arm, error, expected) in [
        (MmapArm::Auto, PastTop, Some(SyscallError::ENOMEM)),
        (MmapArm::Auto, Unaligned, Some(SyscallError::EINVAL)),
        (MmapArm::Auto, BelowMin, Some(SyscallError::EPERM)),
        (MmapArm::Auto, Occupied, Some(SyscallError::ENOMEM)),
        (MmapArm::Auto, Corrupt, Some(SyscallError::EFAULT)),
        (MmapArm::Hint, PastTop, None),
        (MmapArm::Hint, Unaligned, None),
        (MmapArm::Hint, BelowMin, None),
        (MmapArm::Hint, Occupied, None),
        (MmapArm::Hint, Corrupt, Some(SyscallError::EFAULT)),
        (MmapArm::Exact, PastTop, Some(SyscallError::ENOMEM)),
        (MmapArm::Exact, Unaligned, Some(SyscallError::EINVAL)),
        (MmapArm::Exact, BelowMin, Some(SyscallError::EPERM)),
        (MmapArm::Exact, Occupied, Some(SyscallError::EEXIST)),
        (MmapArm::Exact, Corrupt, Some(SyscallError::EFAULT)),
        (MmapArm::Fixed, PastTop, Some(SyscallError::ENOMEM)),
        (MmapArm::Fixed, Unaligned, Some(SyscallError::EINVAL)),
        (MmapArm::Fixed, BelowMin, Some(SyscallError::EPERM)),
        (MmapArm::Fixed, Occupied, Some(SyscallError::ENOMEM)),
        (MmapArm::Fixed, Corrupt, Some(SyscallError::EFAULT)),
    ] {
        assert_eq!(
            mmap_range_errno(arm, error),
            expected,
            "{arm:?} placement of a {error:?} range"
        );
    }
    assert_eq!(current_overcommit_policy(), OvercommitPolicy::Never);
    assert!(check_overcommit_admission(
        OvercommitPolicy::Heuristic,
        1500,
        1000,
        100,
        1000
    ));
    assert!(!check_overcommit_admission(
        OvercommitPolicy::Never,
        1500,
        1000,
        100,
        1000
    ));
    assert_ne!(MAP_FIXED, 0);
}

#[cfg(test)]
mod map_32bit_tests {
    use super::*;
    use crate::process::{MmState, DEFAULT_MMAP_BASE};
    use crate::usercopy::MMAP_MIN_ADDR;

    fn placement(flags: i32, addr: usize) -> MmapArm {
        MmapArm::for_mmap(validate_mmap_flags(flags).unwrap(), flags, addr)
    }

    #[test]
    fn map_32bit_flags_and_fixed_precedence() {
        // Spell out the x86-64 flag so the test also catches a wrong ABI value.
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | 0x40;
        let mm = MmState::new(DEFAULT_MMAP_BASE);
        for kind in [
            MAP_PRIVATE,
            MAP_SHARED,
            SUPPORTED_MMAP_FLAGS,
            SUPPORTED_SHARED_MMAP_FLAGS,
        ] {
            assert_eq!(placement(kind | 0x40, 0), MmapArm::Low32);
            assert_eq!(placement(kind | 0x40, DEFAULT_MMAP_BASE), MmapArm::Low32);
            assert_eq!(placement(kind, 0), MmapArm::Auto);
            assert_eq!(placement(kind, DEFAULT_MMAP_BASE), MmapArm::Hint);
        }
        for (mode, expected) in [
            (MAP_FIXED, MmapArm::Fixed),
            (MAP_FIXED_NOREPLACE, MmapArm::Exact),
        ] {
            let arm = placement(flags | mode, DEFAULT_MMAP_BASE);
            assert_eq!(arm, expected);
            assert_eq!(
                arm.candidate(&mm, DEFAULT_MMAP_BASE, PAGE_SIZE, PAGE_SIZE),
                Ok(DEFAULT_MMAP_BASE)
            );
        }
        assert_eq!(
            validate_mmap_flags(flags | MAP_FIXED | MAP_FIXED_NOREPLACE),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            validate_mmap_flags(flags | 0x200),
            Err(SyscallError::EOPNOTSUPP)
        );
        assert_eq!(
            mmap_range_errno(MmapArm::Low32, MmapRangeError::Occupied),
            Some(SyscallError::ENOMEM)
        );
        assert_eq!(
            mmap_range_errno(MmapArm::Low32, MmapRangeError::Corrupt),
            Some(SyscallError::EFAULT)
        );
    }

    #[test]
    fn growsdown_vma_expands_downward_and_respects_guard_gap_and_rlimit() {
        mm::publish_heap_budgets();
        crate::cgroup::init();
        let [pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = crate::process::Process::try_new_pcb(
            pid,
            pid,
            crate::process::ProcessNameSnapshot::from_parts("gd-vma", ""),
            120,
        )
        .expect("pcb");

        let vma_base = 0x0000_0040_0000usize;
        let guard_blocker_base = vma_base - 3 * PAGE_SIZE;
        {
            let p = proc_arc.lock();
            let mut stack_lim = p.effective_rlimit(crate::process::RLIMIT_STACK);
            stack_lim.rlim_cur = 4 * PAGE_SIZE as u64;
            p.set_rlimit(crate::process::RLIMIT_STACK, stack_lim);
            let mut mm = p.mm.lock();
            let entry = MmapEntry::from_len_flags(
                PAGE_SIZE,
                MMAP_REGION_FLAG_PROT_READ
                    | MMAP_REGION_FLAG_PROT_WRITE
                    | MMAP_REGION_FLAG_LAZY_ANON,
            );
            mm.mmap_regions
                .try_insert(vma_base, entry)
                .expect("insert growsdown vma");
            mm.note_lazy_anon_inserted(vma_base, PAGE_SIZE);
            mm.update_madv_flags(
                vma_base,
                vma_base + PAGE_SIZE,
                crate::process::VMA_FLAG_GROWSDOWN | crate::process::VMA_MADV_DONTFORK,
                0,
            )
            .expect("mark growsdown + dontfork");
            mm.vm_charged_bytes = PAGE_SIZE as u64;
            // Place an unrelated VMA 2 pages below `vma_base` so 1-page downward
            // growth succeeds (leaving 1-page guard gap) while 2-page growth fails.
            let blocker = MmapEntry::from_len_flags(
                PAGE_SIZE,
                MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_LAZY_ANON,
            );
            mm.mmap_regions
                .try_insert(guard_blocker_base, blocker)
                .expect("insert blocker");
            mm.note_lazy_anon_inserted(guard_blocker_base, PAGE_SIZE);
            let extra_pt = growsdown_extra_pt_slots(
                vma_base,
                PAGE_SIZE,
                p.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur,
                true,
            );
            mm.reserve_shared_fault_pt_extra(None, extra_pt)
                .expect("pre-reserve shared fault pt for growsdown");
        }

        // Fault 1 page below `vma_base`: succeeds, coalesces `[vma_base - 4K, vma_base + 4K)`,
        // preserves `lazy_anon_region_count` (no leak), inherits `VMA_MADV_DONTFORK`, and
        // republishes `VmaLockTable` (`mark_vma_dirty`).
        let one_below = vma_base - PAGE_SIZE;
        {
            let p = proc_arc.lock();
            assert_eq!(try_demand_grow_growsdown_vma(&p, one_below + 16), Ok(()));
            let mm = p.mm.lock();
            assert_eq!(
                mm.mmap_regions.get(&one_below).map(|e| mmap_region_len(*e)),
                Some(2 * PAGE_SIZE)
            );
            assert!(mm.mmap_regions.get(&vma_base).is_none());
            assert_eq!(
                mm.query_madv_flags(one_below),
                crate::process::VMA_FLAG_GROWSDOWN | crate::process::VMA_MADV_DONTFORK
            );
            assert_eq!(
                mm.lazy_anon_region_count, 2,
                "coalesced downward growth must not leak lazy_anon_region_count"
            );
            let vma_table = p.mm.vma_table().expect("vma_table published");
            assert!(
                matches!(
                    vma_table.try_lock_vma_read(one_below),
                    crate::vma_lock::VmaReadTry::Locked(g)
                        if g.snapshot().base == one_below
                            && g.snapshot().end == vma_base + PAGE_SIZE
                ),
                "VmaLockTable must be republished after growsdown mutation"
            );
        }

        // Fault directly into the 1-page guard gap above `guard_blocker_base`: must fail ENOMEM.
        let guard_page = guard_blocker_base + PAGE_SIZE;
        {
            let p = proc_arc.lock();
            assert_eq!(
                try_demand_grow_growsdown_vma(&p, guard_page),
                Err((SyscallError::ENOMEM, false))
            );
        }

        // RLIMIT_AS via `may_expand_as` includes PROT_NONE VMAs and brk.
        let vma2_base = 0x0000_0050_0000usize;
        {
            let p = proc_arc.lock();
            let mut mm = p.mm.lock();
            let entry2 = MmapEntry::from_len_flags(
                PAGE_SIZE,
                MMAP_REGION_FLAG_PROT_READ
                    | MMAP_REGION_FLAG_PROT_WRITE
                    | MMAP_REGION_FLAG_LAZY_ANON
                    | MMAP_REGION_FLAG_UNFAULTED
                    | MMAP_REGION_FLAG_MLOCKED,
            );
            mm.mmap_regions.try_reserve(3).expect("reserve mlocked");
            mm.mmap_regions
                .try_insert(vma2_base, entry2)
                .expect("insert mlocked growsdown");
            mm.note_lazy_anon_inserted(vma2_base, PAGE_SIZE);
            mm.update_madv_flags(
                vma2_base,
                vma2_base + PAGE_SIZE,
                crate::process::VMA_FLAG_GROWSDOWN,
                0,
            )
            .expect("mark vma2 growsdown");
            mm.vm_charged_bytes += PAGE_SIZE as u64;
            mm.locked_vm_bytes = PAGE_SIZE as u64;
            // Add a PROT_NONE reservation that is counted in `total_as_bytes()`
            // (and therefore `may_expand_as`), but NOT in `vm_charged_bytes`.
            let prot_none_base = 0x0000_0060_0000usize;
            mm.mmap_regions
                .try_insert(
                    prot_none_base,
                    MmapEntry::from_len_flags(4 * PAGE_SIZE, MMAP_REGION_FLAG_PROT_NONE),
                )
                .expect("insert prot_none");
            let cur_as = mm.total_as_bytes();
            let extra_pt = growsdown_extra_pt_slots(
                vma2_base,
                PAGE_SIZE,
                p.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur,
                false,
            );
            assert!(
                extra_pt >= 3,
                "non-coalescing MLOCKED growsdown must reserve full PT bound"
            );
            mm.reserve_shared_fault_pt_extra(None, extra_pt)
                .expect("reserve pt for vma2");
            drop(mm);
            let mut as_lim = p.effective_rlimit(crate::process::RLIMIT_AS);
            as_lim.rlim_cur = cur_as;
            p.set_rlimit(crate::process::RLIMIT_AS, as_lim);
            assert_eq!(
                try_demand_grow_growsdown_vma(&p, vma2_base - PAGE_SIZE),
                Err((SyscallError::ENOMEM, false)),
                "may_expand_as must reject growth exceeding RLIMIT_AS including PROT_NONE"
            );

            // Lifting RLIMIT_AS allows growth below an MLOCKED VMA without
            // coalescing into the MLOCKED entry or inflating `locked_vm_bytes`.
            let mut as_lim = p.effective_rlimit(crate::process::RLIMIT_AS);
            as_lim.rlim_cur = crate::process::RLIM_INFINITY;
            p.set_rlimit(crate::process::RLIMIT_AS, as_lim);
            assert_eq!(
                try_demand_grow_growsdown_vma(&p, vma2_base - PAGE_SIZE),
                Ok(())
            );
            let mm = p.mm.lock();
            let new_seg = mm
                .mmap_regions
                .get(&(vma2_base - PAGE_SIZE))
                .copied()
                .expect("new non-mlocked growsdown segment");
            assert_eq!(mmap_region_len(new_seg), PAGE_SIZE);
            assert!(!new_seg.is_mlocked());
            assert!(mm
                .mmap_regions
                .get(&vma2_base)
                .is_some_and(|e| e.is_mlocked() && mmap_region_len(*e) == PAGE_SIZE));
            assert_eq!(mm.locked_vm_bytes, PAGE_SIZE as u64);
        }
    }

    #[test]
    fn growsdown_flags_sys_mmap_rlimits_rejections_and_non_coalescing_growth() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        crate::cgroup::init();

        // 1. validate_mmap_flags accepts anonymous MAP_PRIVATE | MAP_ANONYMOUS |
        //    MAP_GROWSDOWN while rejecting file-backed and MAP_SHARED MAP_GROWSDOWN.
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_GROWSDOWN),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_mmap_flags(MAP_PRIVATE | MAP_ANONYMOUS | MAP_GROWSDOWN),
            Ok(MmapShape {
                anonymous: true,
                shared: false,
                exact: false,
                fixed: false,
                populate: false,
                hugetlb: false,
                growsdown: true,
            })
        );
        assert_eq!(
            validate_mmap_flags(MAP_SHARED | MAP_GROWSDOWN),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_mmap_flags(MAP_SHARED | MAP_ANONYMOUS | MAP_GROWSDOWN),
            Err(SyscallError::EINVAL)
        );

        let [pid] = crate::process::reserve_test_pids::<1>();
        let proc_arc = crate::process::Process::try_new_pcb(
            pid,
            pid,
            crate::process::ProcessNameSnapshot::from_parts("gd-full", ""),
            120,
        )
        .expect("pcb");
        struct Cleanup {
            pid: ProcessId,
            saved_pid: Option<ProcessId>,
            proc_arc: ProcessArc,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.saved_pid);
                crate::process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        crate::process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        let _cleanup = Cleanup {
            pid,
            saved_pid: current_pid(),
            proc_arc: Arc::clone(&proc_arc),
        };
        crate::process::set_current_pid(Some(pid));

        // 2. sys_mmap tags VMA_FLAG_GROWSDOWN in mm.madv_flags.
        let mapped_base = sys_mmap(
            0,
            PAGE_SIZE,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_GROWSDOWN,
            -1,
            0,
            Some(&proc_arc),
        )
        .expect("sys_mmap MAP_GROWSDOWN");
        {
            let p = proc_arc.lock();
            let mm = p.mm.lock();
            assert_ne!(
                mm.query_madv_flags(mapped_base) & crate::process::VMA_FLAG_GROWSDOWN,
                0,
                "sys_mmap(MAP_GROWSDOWN) must tag VMA_FLAG_GROWSDOWN in mm.madv_flags"
            );
        }

        // Helper to reset VMAs for controlled try_demand_grow_growsdown_vma checks.
        let reset_single_vma = |base: usize,
                                len: usize,
                                flags: usize,
                                mark_growsdown: bool,
                                rlim_stack: u64,
                                rlim_as: u64| {
            let p = proc_arc.lock();
            let mut stack_lim = p.effective_rlimit(crate::process::RLIMIT_STACK);
            stack_lim.rlim_cur = rlim_stack;
            p.set_rlimit(crate::process::RLIMIT_STACK, stack_lim);
            let mut as_lim = p.effective_rlimit(crate::process::RLIMIT_AS);
            as_lim.rlim_cur = rlim_as;
            p.set_rlimit(crate::process::RLIMIT_AS, as_lim);
            let mut mm = p.mm.lock();
            mm.mmap_regions.clear();
            mm.madv_flags.clear();
            mm.mmap_regions
                .try_insert(base, MmapEntry::from_len_flags(len, flags))
                .expect("insert vma");
            if mark_growsdown {
                mm.update_madv_flags(base, base + len, crate::process::VMA_FLAG_GROWSDOWN, 0)
                    .expect("mark growsdown");
            }
            mm.vm_charged_bytes = len as u64;
        };

        let base = 0x0000_0080_0000usize;
        let lazy_rw = MMAP_REGION_FLAG_PROT_READ
            | MMAP_REGION_FLAG_PROT_WRITE
            | MMAP_REGION_FLAG_LAZY_ANON
            | MMAP_REGION_FLAG_UNFAULTED;

        // 3. RLIMIT_STACK exceeded -> ENOMEM.
        reset_single_vma(
            base,
            PAGE_SIZE,
            lazy_rw,
            true,
            PAGE_SIZE as u64,
            crate::process::RLIM_INFINITY,
        );
        assert_eq!(
            try_demand_grow_growsdown_vma(&proc_arc.lock(), base - PAGE_SIZE),
            Err((SyscallError::ENOMEM, false))
        );

        // 4. RLIMIT_AS exceeded -> ENOMEM.
        reset_single_vma(
            base,
            PAGE_SIZE,
            lazy_rw,
            true,
            crate::process::RLIM_INFINITY,
            PAGE_SIZE as u64,
        );
        assert_eq!(
            try_demand_grow_growsdown_vma(&proc_arc.lock(), base - PAGE_SIZE),
            Err((SyscallError::ENOMEM, false))
        );

        // 5. Reject non-GROWSDOWN, PROT_NONE, MAP_SHARED, and file-backed VMAs with EINVAL.
        // 5a. Non-GROWSDOWN VMA (with another unrelated madv flag so madv_flags isn't empty).
        reset_single_vma(
            base,
            PAGE_SIZE,
            lazy_rw,
            false,
            crate::process::RLIM_INFINITY,
            crate::process::RLIM_INFINITY,
        );
        {
            let p = proc_arc.lock();
            p.mm.lock()
                .update_madv_flags(base, base + PAGE_SIZE, crate::process::VMA_MADV_DONTFORK, 0)
                .expect("set non-growsdown madv flag");
        }
        assert_eq!(
            try_demand_grow_growsdown_vma(&proc_arc.lock(), base - PAGE_SIZE),
            Err((SyscallError::EINVAL, false))
        );

        // 5b. PROT_NONE VMA -> EINVAL.
        reset_single_vma(
            base,
            PAGE_SIZE,
            MMAP_REGION_FLAG_PROT_NONE,
            true,
            crate::process::RLIM_INFINITY,
            crate::process::RLIM_INFINITY,
        );
        assert_eq!(
            try_demand_grow_growsdown_vma(&proc_arc.lock(), base - PAGE_SIZE),
            Err((SyscallError::EINVAL, false))
        );

        // 5c. MAP_SHARED VMA -> EINVAL.
        reset_single_vma(
            base,
            PAGE_SIZE,
            MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE | MMAP_REGION_FLAG_SHARED,
            true,
            crate::process::RLIM_INFINITY,
            crate::process::RLIM_INFINITY,
        );
        assert_eq!(
            try_demand_grow_growsdown_vma(&proc_arc.lock(), base - PAGE_SIZE),
            Err((SyscallError::EINVAL, false))
        );

        // 5d. File-backed VMA -> EINVAL.
        reset_single_vma(
            base,
            PAGE_SIZE,
            MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE | MMAP_REGION_FLAG_FILE,
            true,
            crate::process::RLIM_INFINITY,
            crate::process::RLIM_INFINITY,
        );
        assert_eq!(
            try_demand_grow_growsdown_vma(&proc_arc.lock(), base - PAGE_SIZE),
            Err((SyscallError::EINVAL, false))
        );

        // 6. Non-coalescing downward insertion when `!vma_entry.is_lazy_anon()`.
        let eager_rw = MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE;
        assert!(!MmapEntry::from_len_flags(PAGE_SIZE, eager_rw).is_lazy_anon());
        reset_single_vma(
            base,
            PAGE_SIZE,
            eager_rw,
            true,
            4 * PAGE_SIZE as u64,
            crate::process::RLIM_INFINITY,
        );
        let below = base - PAGE_SIZE;
        {
            let p = proc_arc.lock();
            assert_eq!(try_demand_grow_growsdown_vma(&p, below + 32), Ok(()));
            let mm = p.mm.lock();
            let orig = mm
                .mmap_regions
                .get(&base)
                .copied()
                .expect("original non-lazy VMA must remain intact");
            assert_eq!(mmap_region_len(orig), PAGE_SIZE);
            assert!(!orig.is_lazy_anon());
            let inserted = mm
                .mmap_regions
                .get(&below)
                .copied()
                .expect("new separate downward lazy-anon VMA must be inserted");
            assert_eq!(mmap_region_len(inserted), PAGE_SIZE);
            assert!(inserted.is_lazy_anon());
            assert_ne!(
                mm.query_madv_flags(below) & crate::process::VMA_FLAG_GROWSDOWN,
                0,
                "newly inserted downward VMA must carry VMA_FLAG_GROWSDOWN"
            );
        }
    }

    #[test]
    fn map_32bit_hints_bounds_and_huge_alignment() {
        let mm = MmState::new(DEFAULT_MMAP_BASE);
        let flags = SUPPORTED_MMAP_FLAGS | MAP_32BIT;
        let low = |addr, len| placement(flags, addr).candidate(&mm, addr, len, PAGE_SIZE);
        let last = (1 << 31) - PAGE_SIZE;
        assert_eq!(low(last + 17, PAGE_SIZE), Ok(last));
        for hint in [
            0,
            1,
            MMAP_MIN_ADDR - 1,
            last,
            1 << 31,
            DEFAULT_MMAP_BASE,
            usize::MAX,
        ] {
            let addr = low(hint, PAGE_SIZE * 2).unwrap();
            assert_eq!(addr % PAGE_SIZE, 0);
            assert!(addr >= MMAP_MIN_ADDR && addr + PAGE_SIZE * 2 <= 1 << 31);
        }
        let huge = mm::HUGE_PAGE_2M_SIZE;
        let arm = placement(flags | MAP_HUGETLB, last);
        assert_eq!(arm.candidate(&mm, last, huge, huge), Ok((1 << 31) - huge));
        assert_eq!(mm.next_mmap_addr, DEFAULT_MMAP_BASE);
        assert_eq!(
            MmapArm::Auto.candidate(&mm, 0, PAGE_SIZE, PAGE_SIZE),
            Ok(DEFAULT_MMAP_BASE)
        );
    }

    #[test]
    fn map_32bit_skips_vmas_and_reservations_and_exhausts_locally() {
        mm::publish_heap_budgets();
        let mut mm = MmState::new(DEFAULT_MMAP_BASE);
        let page = PAGE_SIZE;
        let start = 0x4000_0000;
        let arm = placement(SUPPORTED_MMAP_FLAGS | MAP_32BIT, start);
        mm.mmap_regions
            .try_insert(
                start,
                MmapEntry::from_len_flags(page, MMAP_REGION_FLAG_PENDING_MAP),
            )
            .unwrap();
        mm.brk_start = start + page;
        mm.brk = mm.brk_start + 1;
        mm.brk_grow_resv_lo = start + 2 * page;
        mm.brk_grow_resv_hi = start + 3 * page;
        mm.vvar_va = start + 3 * page;
        mm.vdso_va = start + 4 * page;
        // lint-fallible: INFALLIBLE-OK(hosted unit test)
        mm.elf_segments = Some(Arc::new(alloc::vec![(start + 5 * page, start + 6 * page)]));
        assert_eq!(arm.candidate(&mm, start, page, page), Ok(start + 6 * page));

        // Leave one page immediately adjacent to the exclusive upper bound.
        let mut full = MmState::new(DEFAULT_MMAP_BASE);
        let free = MAP_32BIT_END - page;
        full.mmap_regions
            .try_insert(
                MMAP_MIN_ADDR,
                MmapEntry::from_len_flags(free - MMAP_MIN_ADDR, 0),
            )
            .unwrap();
        assert_eq!(arm.candidate(&full, 0, page, page), Ok(free));
        assert_eq!(
            arm.candidate(&full, 0, 2 * page, page),
            Err(SyscallError::ENOMEM)
        );
        full.mmap_regions
            .try_insert(free, MmapEntry::from_len_flags(page, 0))
            .unwrap();
        assert_eq!(
            arm.candidate(&full, DEFAULT_MMAP_BASE, page, page),
            Err(SyscallError::ENOMEM)
        );
        assert_eq!(full.next_mmap_addr, DEFAULT_MMAP_BASE);
        assert_eq!(full.vm_charged_bytes, 0);
        full.mmap_regions.remove(&free);
        assert_eq!(arm.candidate(&full, 0, page, page), Ok(free));
    }
}

#[cfg(test)]
#[test]
fn check_mmap_range_rejects_top_canonical_guard_page() {
    let mm = crate::process::MmState::new(0);
    // The top canonical 4 KiB page `[USER_SPACE_TOP - 0x1000, USER_SPACE_TOP)`
    // must be rejected so Ring-3 can never place a 2-byte `syscall` at
    // `0x0000_7fff_ffff_fffe` whose return RIP wraps to `0x0000_8000_0000_0000`.
    assert_eq!(
        check_mmap_range(&mm, USER_SPACE_TOP - 0x1000, 0x1000),
        Err(MmapRangeError::PastTop)
    );
    assert_eq!(
        check_mmap_range(&mm, USER_SPACE_TOP - 0x2000, 0x2000),
        Err(MmapRangeError::PastTop)
    );
    // One page below the top guard page passes the `MMAP_USER_SPACE_MAX` ceiling
    // check (reaching the reserved stack/vDSO window check instead of `PastTop`).
    assert_eq!(
        check_mmap_range(&mm, USER_SPACE_TOP - 0x2000, 0x1000),
        Err(MmapRangeError::Occupied)
    );
}

/// Exclusive end for every new mapping, including remap destinations.
/// Reserve the last canonical page so an instruction cannot advance the
/// saved user RIP into the noncanonical hole on syscall or interrupt entry.
const MMAP_USER_SPACE_MAX: usize = USER_SPACE_TOP - 0x1000;

// mremap flag values (Linux x86_64 ABI).
pub(super) const MREMAP_MAYMOVE: i32 = 0x1;
pub(super) const MREMAP_FIXED: i32 = 0x2;
pub(super) const MREMAP_DONTUNMAP: i32 = 0x4;
const MREMAP_KNOWN_FLAGS: i32 = MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP;

/// Whole-flags contract for `sys_mremap`.
///
/// Mirrors Linux `mm/mremap.c`:
/// - Unknown bits or negative words return `EINVAL`.
/// - `MREMAP_FIXED` and `MREMAP_DONTUNMAP` each require `MREMAP_MAYMOVE`.
/// - Valid combinations are `0`, `MREMAP_MAYMOVE`, `MREMAP_MAYMOVE | MREMAP_FIXED`,
///   `MREMAP_MAYMOVE | MREMAP_DONTUNMAP`, and
///   `MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP`.
#[inline]
pub(super) fn validate_mremap_flags(flags: i32) -> Result<(), SyscallError> {
    if (flags & !MREMAP_KNOWN_FLAGS) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MREMAP_FIXED) != 0 && (flags & MREMAP_MAYMOVE) == 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MREMAP_DONTUNMAP) != 0 && (flags & MREMAP_MAYMOVE) == 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// Validate the caller-supplied destination `[new_addr, new_addr + new_len)`
/// for `MREMAP_FIXED` before any overlap eviction or VMA mutation begins.
#[inline]
pub(super) fn validate_mremap_fixed_range(
    old_base: usize,
    old_len: usize,
    new_addr: u64,
    new_len: usize,
) -> Result<usize, SyscallError> {
    let new_base = new_addr as usize;
    if new_base & 0xfff != 0 {
        return Err(SyscallError::EINVAL);
    }
    if new_base < crate::usercopy::MMAP_MIN_ADDR {
        return Err(SyscallError::EPERM);
    }
    let old_end = old_base.checked_add(old_len).ok_or(SyscallError::EINVAL)?;
    let new_end = new_base
        .checked_add(new_len)
        .filter(|&end| end <= MMAP_USER_SPACE_MAX)
        .ok_or(SyscallError::EINVAL)?;
    // Linux `mremap_to`: destination range must not overlap the source range.
    if old_base < new_end && new_base < old_end {
        return Err(SyscallError::EINVAL);
    }
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if new_base < win_end && new_end > win_start {
        return Err(SyscallError::ENOMEM);
    }
    Ok(new_base)
}

/// Pure flag contract oracle used by the integration gate.
/// The production path invokes the same validator before any address-space
/// state is read or changed.
pub fn run_mremap_flags_self_test() {
    for valid in [
        0,
        MREMAP_MAYMOVE,
        MREMAP_MAYMOVE | MREMAP_FIXED,
        MREMAP_MAYMOVE | MREMAP_DONTUNMAP,
        MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP,
    ] {
        assert!(
            validate_mremap_flags(valid).is_ok(),
            "valid mremap flags must be accepted: {valid:#x}"
        );
    }
    for invalid in [
        MREMAP_FIXED,
        MREMAP_DONTUNMAP,
        MREMAP_FIXED | MREMAP_DONTUNMAP,
        0x8,
        0x4000,
        MREMAP_MAYMOVE | 0x4000,
        -1,
    ] {
        assert_eq!(
            validate_mremap_flags(invalid),
            Err(SyscallError::EINVAL),
            "invalid mremap flags must fail closed with EINVAL: {invalid:#x}"
        );
    }
    assert_ne!(MREMAP_FIXED & MREMAP_MAYMOVE, MREMAP_FIXED);
    assert_ne!(MREMAP_DONTUNMAP & MREMAP_MAYMOVE, MREMAP_DONTUNMAP);
}

/// Where a growing mapping goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MremapPlacement {
    /// Grow at the existing base; the free-VA probe already succeeded.
    InPlace,
    /// Relocate to a newly chosen base (`MREMAP_MAYMOVE`).
    Relocate,
    /// No free space above the mapping and relocation is not permitted.
    Refuse,
}

/// Pure placement decision for a growing mapping.
///
/// Relocation is licensed only by `MREMAP_MAYMOVE`; without it an in-place
/// failure is `ENOMEM`, never a silent move.
#[inline]
pub(crate) fn decide_mremap_placement(in_place_free: bool, may_move: bool) -> MremapPlacement {
    if in_place_free {
        MremapPlacement::InPlace
    } else if may_move {
        MremapPlacement::Relocate
    } else {
        MremapPlacement::Refuse
    }
}

/// The byte delta a resize moves between two page-aligned
/// lengths — `Some((grows, bytes))`, or `None` for an equal-size (no-op)
/// resize.  This is the single source of the charge/uncharge magnitude, so a
/// shrink cannot uncharge fewer bytes than the grow charged.
#[inline]
pub(crate) fn mremap_byte_delta(old_len: usize, new_len: usize) -> Option<(bool, usize)> {
    if new_len == old_len {
        None
    } else if new_len > old_len {
        Some((true, new_len - old_len))
    } else {
        Some((false, old_len - new_len))
    }
}

/// The byte length this call must newly materialize, or `None`
/// when the resize has no growth tail.
///
/// A shrink has no tail.  Naively computing `new_len - old_len` there
/// underflows: in a release build it wraps to a colossal page count and drives
/// the fault allocator into OOM before the call fails.  That defect was found by
/// the Ring-3 guest oracle and is pinned here so it cannot return silently.
#[inline]
pub(crate) fn mremap_tail_len(old_len: usize, new_len: usize) -> Option<usize> {
    new_len.checked_sub(old_len).filter(|len| *len != 0)
}

/// LEAD-MREMAP-MIGRATE-1: bytes of a growing `mremap`'s in-flight
/// `mmap_regions` entries that carry no charge.  Phase 1 reserves
/// `reserved_len` (the tail in place, the whole new length for a move) while
/// the claimed source keeps counting its length, but charges only the tail,
/// and nothing for a PROT_NONE mapping (whose source does not count either).
#[inline]
pub(crate) fn mremap_uncharged_reserve(
    reserved_len: usize,
    tail_len: usize,
    prot_none: bool,
) -> usize {
    if prot_none {
        reserved_len
    } else {
        reserved_len.saturating_sub(tail_len)
    }
}

/// Pure oracle for the resize decision logic and the page-flag
/// reconstruction the live path uses.
///
/// The grow/shrink/relocate *page-table and refcount* legs need a live user
/// address space (a real CR3 plus `MmState`), which the boot integration gate
/// has no current process for; they are exercised by the guest runtime gate.
/// Everything here is the SAME code the syscall runs, not a restatement of it.
pub fn run_mremap_geometry_self_test() {
    use MremapPlacement::{InPlace, Refuse, Relocate};

    // Placement: in-place wins whenever the VA probe succeeded...
    assert_eq!(decide_mremap_placement(true, false), InPlace);
    assert_eq!(decide_mremap_placement(true, true), InPlace);
    // ...and relocation happens ONLY when the caller asked for it.
    assert_eq!(decide_mremap_placement(false, true), Relocate);
    assert_eq!(
        decide_mremap_placement(false, false),
        Refuse,
        "a grow with no free VA and no MREMAP_MAYMOVE must be refused, never moved"
    );

    // Byte delta: magnitude is symmetric, direction is not.
    assert_eq!(mremap_byte_delta(0x1000, 0x1000), None);
    assert_eq!(mremap_byte_delta(0x1000, 0x3000), Some((true, 0x2000)));
    assert_eq!(mremap_byte_delta(0x3000, 0x1000), Some((false, 0x2000)));

    // Materialization tail: ONLY a grow has one. This is the guard that keeps a
    // shrink from underflowing `new_len - old_len` into a colossal page count.
    assert_eq!(
        mremap_tail_len(0x4000, 0x1000),
        None,
        "a shrink must not report a growth tail"
    );
    assert_eq!(
        mremap_tail_len(0x1000, 0x1000),
        None,
        "an equal-size resize has no tail"
    );
    assert_eq!(mremap_tail_len(0x1000, 0x4000), Some(0x3000));
    assert_eq!(mremap_tail_len(0, 0x1000), Some(0x1000));
    // Round-tripping a resize must not create or destroy charge.
    for &(old_len, new_len) in &[
        (0x1000usize, 0x4000usize),
        (0x4000, 0x1000),
        (0x2000, 0x2000),
        (0x1000, 0x20_0000),
    ] {
        let up = mremap_byte_delta(old_len, new_len);
        let down = mremap_byte_delta(new_len, old_len);
        match (up, down) {
            (None, None) => assert_eq!(old_len, new_len),
            (Some((up_grows, up_bytes)), Some((down_grows, down_bytes))) => {
                assert_eq!(up_grows, !down_grows, "directions must be opposite");
                assert_eq!(
                    up_bytes, down_bytes,
                    "the grow and the matching shrink must move the SAME byte count"
                );
            }
            _ => panic!("asymmetric resize delta for {old_len:#x} -> {new_len:#x}"),
        }
    }

    // Page-flag reconstruction: a grown tail inherits the VMA's protection.
    for &(read, write, exec) in &[
        (true, false, false),
        (true, true, false),
        (true, false, true),
        (false, true, false),
    ] {
        let mut committed = 0usize;
        let mut prot = 0u32;
        if read {
            committed |= MMAP_REGION_FLAG_PROT_READ;
            prot |= PROT_READ as u32;
        }
        if write {
            committed |= MMAP_REGION_FLAG_PROT_WRITE;
            prot |= PROT_WRITE as u32;
        }
        if exec {
            committed |= MMAP_REGION_FLAG_PROT_EXEC;
            prot |= PROT_EXEC as u32;
        }

        // The LSM destination hook must see the mapping's real protection.
        assert_eq!(mmap_flags_to_prot(committed), prot);
        assert_eq!(mmap_flags_to_prot(mmap_prot_to_flags(prot as i32)), prot);

        let flags = mremap_page_flags(committed);
        use x86_64::structures::paging::PageTableFlags as F;
        assert!(flags.contains(F::PRESENT) && flags.contains(F::USER_ACCESSIBLE));
        assert_eq!(flags.contains(F::WRITABLE), write);
        assert_eq!(
            flags.contains(F::NO_EXECUTE),
            !exec,
            "a non-executable mapping must stay NX"
        );
        // W^X holds for every reconstructed tail.
        assert!(
            !(flags.contains(F::WRITABLE) && !flags.contains(F::NO_EXECUTE)),
            "a grown page must never be writable and executable: {flags:?}"
        );
    }

    // The live path never materializes a tail for a PROT_NONE reservation (it
    // grows the VA record only), so this pins the HELPER's robustness rather
    // than a reached path: for any input it must never yield W^X.
    let prot_none_tail = mremap_page_flags(MMAP_REGION_FLAG_PROT_NONE);
    assert!(prot_none_tail.contains(x86_64::structures::paging::PageTableFlags::NO_EXECUTE));
    assert!(!prot_none_tail.contains(x86_64::structures::paging::PageTableFlags::WRITABLE));
}

/// Hosted oracle: executes the production flag contract, the
/// placement decision and the byte-delta arithmetic on the host target.  The
/// page-table/refcount legs need a live user address space and run only in the
/// guest runtime gate.
#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod mremap_oracle_tests {
    use super::*;

    #[test]
    fn mremap_flags_fail_closed_outside_the_supported_shape() {
        run_mremap_flags_self_test();
    }

    #[test]
    fn mremap_fixed_range_and_uncharged_reserve_matrix() {
        let base = 0x2000_0000usize;
        let len = 0x4000usize;
        // Disjoint page-aligned user target succeeds.
        assert_eq!(
            validate_mremap_fixed_range(base, len, (base + 0x10000) as u64, len),
            Ok(base + 0x10000)
        );
        // Adjacent non-overlapping ranges (touching at boundary) succeed.
        assert_eq!(
            validate_mremap_fixed_range(base, len, (base + len) as u64, len),
            Ok(base + len)
        );
        // Unaligned target fails with EINVAL.
        assert_eq!(
            validate_mremap_fixed_range(base, len, (base + 0x10001) as u64, len),
            Err(SyscallError::EINVAL)
        );
        // Below MMAP_MIN_ADDR fails with EPERM.
        assert_eq!(
            validate_mremap_fixed_range(base, len, 0, len),
            Err(SyscallError::EPERM)
        );
        // Exact same address / partial overlap fails with EINVAL.
        assert_eq!(
            validate_mremap_fixed_range(base, len, base as u64, len),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_mremap_fixed_range(base, len, (base + 0x1000) as u64, len),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_mremap_fixed_range(base, len, (base - 0x2000) as u64, 0x3000),
            Err(SyscallError::EINVAL)
        );
        // The stack/stub exclusion ends exactly at the guard, so the
        // exclusive mapping ceiling itself must reject this destination.
        assert_eq!(
            validate_mremap_fixed_range(base, len, MMAP_USER_SPACE_MAX as u64, 0x1000),
            Err(SyscallError::EINVAL)
        );
        // Exceeding USER_SPACE_TOP or wrapping u64 fails with EINVAL.
        assert_eq!(
            validate_mremap_fixed_range(base, len, USER_SPACE_TOP as u64, len),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_mremap_fixed_range(base, len, u64::MAX - 0xfff, 0x2000),
            Err(SyscallError::EINVAL)
        );
        // Overlapping reserved user-stack window fails with ENOMEM.
        let (win_start, _) = crate::elf_loader::user_mapping_reserved_window();
        assert_eq!(
            validate_mremap_fixed_range(base, len, win_start as u64, 0x1000),
            Err(SyscallError::ENOMEM)
        );

        // Verify uncharged-reserve arithmetic across all 6 mremap shapes:
        // 1. in-place grow: reserved=tail, charged=tail -> uncharged=0
        assert_eq!(mremap_uncharged_reserve(0x3000, 0x3000, false), 0);
        // 2. relocate grow: reserved=new(0x5000), charged=tail(0x3000) -> uncharged=old(0x2000)
        assert_eq!(mremap_uncharged_reserve(0x5000, 0x3000, false), 0x2000);
        // 3. MREMAP_FIXED equal move: reserved=old(0x4000), charged=0 -> uncharged=0x4000
        assert_eq!(mremap_uncharged_reserve(0x4000, 0, false), 0x4000);
        // 4. MREMAP_FIXED shrink move: reserved=new(0x2000), charged=0 -> uncharged=0x2000
        assert_eq!(mremap_uncharged_reserve(0x2000, 0, false), 0x2000);
        // 5. MREMAP_DONTUNMAP: reserved=old(0x4000), charged=old(0x4000) -> uncharged=0
        assert_eq!(mremap_uncharged_reserve(0x4000, 0x4000, false), 0);
        // 6. PROT_NONE any move/grow: uncharged=reserved
        assert_eq!(mremap_uncharged_reserve(0x4000, 0, true), 0x4000);
    }

    #[test]
    fn wx_and_mdwe_policy_matrix_matches_linux_and_profile_contract() {
        let rwx = PROT_READ | PROT_WRITE | PROT_EXEC;
        let rx = PROT_READ | PROT_EXEC;
        let rw = PROT_READ | PROT_WRITE;

        // 1) Balanced/Performance without MDWE: private anonymous RWX allowed
        //    for JIT engines; file-backed/shared RWX still denied with EPERM.
        assert_eq!(check_mmap_wx_policy(false, 0, rwx, true), Ok(()));
        assert_eq!(
            check_mmap_wx_policy(false, 0, rwx, false),
            Err(SyscallError::EPERM)
        );
        assert_eq!(check_mprotect_wx_policy(false, 0, rwx, false, true), Ok(()));
        assert_eq!(
            check_mprotect_wx_policy(false, 0, rwx, false, false),
            Err(SyscallError::EPERM)
        );
        assert_eq!(check_mprotect_wx_policy(false, 0, rx, false, true), Ok(()));

        // 2) Linux PR_SET_MDWE(PR_MDWE_REFUSE_EXEC_GAIN): refuses both W+X and
        //    adding PROT_EXEC to any non-exec VMA with EACCES; keeping RX on
        //    an already-exec VMA or dropping exec to RW stays allowed.
        let mdwe = PR_MDWE_REFUSE_EXEC_GAIN;
        assert_eq!(
            check_mmap_wx_policy(false, mdwe, rwx, true),
            Err(SyscallError::EACCES)
        );
        assert_eq!(check_mmap_wx_policy(false, mdwe, rx, true), Ok(()));
        assert_eq!(
            check_mprotect_wx_policy(false, mdwe, rwx, false, true),
            Err(SyscallError::EACCES)
        );
        assert_eq!(
            check_mprotect_wx_policy(false, mdwe, rwx, true, true),
            Err(SyscallError::EACCES)
        );
        assert_eq!(
            check_mprotect_wx_policy(false, mdwe, rx, false, true),
            Err(SyscallError::EACCES)
        );
        assert_eq!(
            check_mprotect_wx_policy(false, mdwe, rx, true, true),
            Ok(())
        );
        assert_eq!(
            check_mprotect_wx_policy(false, mdwe, rw, true, true),
            Ok(())
        );

        // 3) HardeningProfile::Secure (`strict_wxorx == true`): globally denies
        //    W+X with EPERM even when MDWE is not set.
        assert_eq!(
            check_mmap_wx_policy(true, 0, rwx, true),
            Err(SyscallError::EPERM)
        );
        assert_eq!(
            check_mprotect_wx_policy(true, 0, rwx, false, true),
            Err(SyscallError::EPERM)
        );
        assert_eq!(check_mprotect_wx_policy(true, 0, rx, false, true), Ok(()));
    }

    #[test]
    fn mremap_placement_and_byte_delta_are_symmetric() {
        run_mremap_geometry_self_test();
    }
}

/// 页对齐向上取整
#[inline]
pub(super) fn page_align_up(addr: usize) -> usize {
    (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

// mmap_regions encodes transient state in the low bits of the
// stored length. All committed lengths are page-aligned (4 KiB), so the
// low 12 bits are available for flags.
//
// Transient (in-flight) flags — cleared when operation completes:
//   PENDING_MAP   — address range reserved, page table mapping in progress
//   PENDING_UNMAP — region marked for removal, page table unmap in progress
//
// Persistent (committed) flags — survive into committed entry:
//   PROT_NONE — pure address reservation, no physical frames allocated/charged
//
// Made pub(crate) so fork.rs can check for transient state.
pub(crate) const MMAP_REGION_FLAG_MASK: usize = 0xfff;
pub(crate) const MMAP_REGION_FLAG_PENDING_MAP: usize = 1 << 0;
pub(super) const MMAP_REGION_FLAG_PENDING_UNMAP: usize = 1 << 1;
// Committed flag indicating PROT_NONE reservation (no frames/charge).
// Made pub(crate) so process exit/exec cleanup can skip uncharge for PROT_NONE.
pub(crate) const MMAP_REGION_FLAG_PROT_NONE: usize = 1 << 2;

// Protection bit flags stored in mmap_regions entries so that
// /proc/[pid]/maps can display accurate permissions instead of hardcoded "rw-p".
// Public so that VFS procfs can decode permission strings via mmap_flags_to_perms().
pub const MMAP_REGION_FLAG_PROT_READ: usize = 1 << 3;
pub const MMAP_REGION_FLAG_PROT_WRITE: usize = 1 << 4;
pub const MMAP_REGION_FLAG_PROT_EXEC: usize = 1 << 5;
/// Committed shared-anonymous mapping.  Bit 7 is outside the
/// existing transient/protection flags and is preserved across fork.
pub(crate) const MMAP_REGION_FLAG_SHARED: usize = 1 << 7;
/// Lazy private-anonymous demand-paged mapping (`MAP_PRIVATE | MAP_ANONYMOUS`
/// without `MAP_POPULATE`). Absent leaf PTEs inside this VMA are materialized
/// on first access by `handle_private_anon_page_fault`. Preserved across fork
/// and `mprotect` Path C; cleared on `real -> PROT_NONE` demotion.
pub(crate) const MMAP_REGION_FLAG_LAZY_ANON: usize = 1 << 8;
/// Fast-path proof bit: set on a fresh lazy private-anonymous VMA before any
/// page has ever been faulted in or eagerly populated. Cleared under `MmState`
/// lock BEFORE inserting the first PTE (or before growing via `mremap`), so
/// `sys_munmap` can safely skip `PT_LOCK` / page-table walk / TLB shootdown
/// whenever this bit is still set.
pub(crate) const MMAP_REGION_FLAG_UNFAULTED: usize = 1 << 9;
/// VMA pages are pinned in RAM via `mlock()`/`mlockall()`.
/// Blocks `madvise(MADV_DONTNEED | MADV_FREE)` with `EINVAL` and is stripped
/// across `fork()` per POSIX `mlock(2)`.
pub(crate) const MMAP_REGION_FLAG_MLOCKED: usize = 1 << 10;
/// File-backed mapping whose backing inode and file offset live in
/// `MmState::file_regions`.
pub(crate) const MMAP_REGION_FLAG_FILE: usize = 1 << 11;
/// Transient ownership token for an mprotect operation
/// that drops the MmState lock for page-table work. Path A (PROT_NONE → real)
/// holds it while allocating + mapping frames; Path B (real → PROT_NONE) holds
/// it while unmapping + freeing frames. Set under the lock before the PT ops
/// and cleared on commit/rollback. Concurrent munmap / mprotect / fork observe
/// it via the transient mask and fail closed (EBUSY / skip / EAGAIN) instead of
/// racing cgroup bookkeeping against the in-flight page-table side effects —
/// preventing both the permanent charge leak (Path A) and the double-uncharge
/// isolation bypass (Path B).
pub(super) const MMAP_REGION_FLAG_PENDING_MPROTECT: usize = 1 << 6;

/// Mask of transient in-flight flags. Only these are stripped on fork/clone;
/// persistent committed flags (e.g. PROT_NONE) are preserved.
pub(crate) const MMAP_REGION_FLAG_TRANSIENT_MASK: usize = MMAP_REGION_FLAG_PENDING_MAP
    | MMAP_REGION_FLAG_PENDING_UNMAP
    | MMAP_REGION_FLAG_PENDING_MPROTECT;

/// Phase 2: typed newtype for `mmap_regions` VALUES.
///
/// A `#[repr(transparent)]` newtype over the packed `usize` (bits [63:12] =
/// page-aligned length, bits [11:0] = flags — see the encoding contract on
/// `MmState::mmap_regions`). `Copy` + `repr(transparent)` guarantees that the
/// `FallibleOrderedMap<usize, MmapEntry>` backing store (next-phase #11) holds
/// values VERBATIM — bit-identical to the previous packed `usize`. Every
/// method body is written in terms of the existing `MMAP_REGION_FLAG_*`
/// constants, so it is provably bit-equivalent to the prior inline bit-ops.
///
/// This formalizes the transient-state encoding contract (Phase 2): the magic
/// low-bit arithmetic is replaced by named, intention-revealing accessors and
/// constructors, while the on-the-wire representation is unchanged.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::len_without_is_empty)]
pub struct MmapEntry(usize);

#[allow(clippy::len_without_is_empty)]
impl MmapEntry {
    /// Wrap a raw packed word (migration / escape hatch). Identity, bit-identical.
    #[inline]
    pub const fn from_raw(raw: usize) -> Self {
        MmapEntry(raw)
    }

    /// Pack a page-aligned length with a precomputed flag word.
    /// Precondition (same as the prior code): `len` is page-aligned (low 12 bits
    /// zero) and `flags` ⊆ `MMAP_REGION_FLAG_MASK`, so the OR is non-overlapping.
    #[inline]
    pub const fn from_len_flags(len: usize, flags: usize) -> Self {
        MmapEntry(len | flags)
    }

    /// Pure PROT_NONE reservation — `len | PROT_NONE`, NO other flags retained.
    /// Caller MUST pass an already-extracted length (`entry.len()` / `region_len`),
    /// never a raw packed word, or stale flag/length bits would leak in.
    #[inline]
    pub const fn prot_none(len: usize) -> Self {
        MmapEntry(len | MMAP_REGION_FLAG_PROT_NONE)
    }

    /// Production-equivalent `MAP_SHARED | FILE` read/write VMA entry for
    /// hosted regression tests.
    #[cfg(feature = "host_harness")]
    #[inline]
    pub const fn shared_file_rw_for_test(len: usize) -> Self {
        MmapEntry(
            len | MMAP_REGION_FLAG_PROT_READ
                | MMAP_REGION_FLAG_PROT_WRITE
                | MMAP_REGION_FLAG_SHARED
                | MMAP_REGION_FLAG_FILE,
        )
    }

    /// File-backed PROT_NONE reservation — preserves `MMAP_REGION_FLAG_FILE`
    /// so a later `mprotect(PROT_READ)` repopulates from `MmState::file_regions`.
    #[inline]
    pub const fn prot_none_file(len: usize) -> Self {
        MmapEntry(len | MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_FILE)
    }

    /// Shared file-backed PROT_NONE reservation — preserves both
    /// `MMAP_REGION_FLAG_SHARED` and `MMAP_REGION_FLAG_FILE` so `/proc/[pid]/maps`
    /// reports `---s`, `fork` keeps shared semantics, and a later `mprotect`
    /// repopulates shared file pages without charging private VM bytes.
    #[inline]
    pub const fn prot_none_shared_file(len: usize) -> Self {
        MmapEntry(
            len | MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE,
        )
    }

    /// The raw packed word.
    #[inline]
    pub const fn raw(self) -> usize {
        self.0
    }

    /// Page-aligned length (all flag bits stripped). Equals the old `mmap_region_len`.
    #[inline]
    pub const fn len(self) -> usize {
        self.0 & !MMAP_REGION_FLAG_MASK
    }

    /// Low-12 flag bits — the FULL `& 0xfff` committed-flags capture (NOT a
    /// transient-stripped or persistent-only subset).
    #[inline]
    pub const fn flags(self) -> usize {
        self.0 & MMAP_REGION_FLAG_MASK
    }

    /// PROT_NONE (bit 2): pure reservation, no physical frames charged.
    #[inline]
    pub const fn is_prot_none(self) -> bool {
        self.0 & MMAP_REGION_FLAG_PROT_NONE != 0
    }

    /// Individual POSIX prot-bit accessors (bits 3/4/5).
    #[inline]
    pub const fn prot_read(self) -> bool {
        self.0 & MMAP_REGION_FLAG_PROT_READ != 0
    }
    #[inline]
    pub const fn prot_write(self) -> bool {
        self.0 & MMAP_REGION_FLAG_PROT_WRITE != 0
    }
    #[inline]
    pub const fn prot_exec(self) -> bool {
        self.0 & MMAP_REGION_FLAG_PROT_EXEC != 0
    }

    #[inline]
    pub const fn is_shared(self) -> bool {
        self.0 & MMAP_REGION_FLAG_SHARED != 0
    }

    #[inline]
    pub const fn is_lazy_anon(self) -> bool {
        self.0 & MMAP_REGION_FLAG_LAZY_ANON != 0
    }

    #[inline]
    pub const fn is_unfaulted(self) -> bool {
        self.0 & MMAP_REGION_FLAG_UNFAULTED != 0
    }

    #[inline]
    pub fn clear_unfaulted(&mut self) {
        self.0 &= !MMAP_REGION_FLAG_UNFAULTED;
    }

    #[inline]
    pub const fn is_mlocked(self) -> bool {
        self.0 & MMAP_REGION_FLAG_MLOCKED != 0
    }

    #[inline]
    pub const fn with_mlocked(self) -> Self {
        MmapEntry(self.0 | MMAP_REGION_FLAG_MLOCKED)
    }

    #[inline]
    pub const fn without_mlocked(self) -> Self {
        MmapEntry(self.0 & !MMAP_REGION_FLAG_MLOCKED)
    }

    #[inline]
    pub const fn is_file(self) -> bool {
        self.0 & MMAP_REGION_FLAG_FILE != 0
    }

    /// 4-char Linux-style "rwxp"/"rwxs" permission string for /proc/[pid]/maps.
    /// Shared-anonymous entries use `s`; private entries use `p`.
    #[inline]
    pub fn perms(self) -> [u8; 4] {
        [
            if self.prot_read() { b'r' } else { b'-' },
            if self.prot_write() { b'w' } else { b'-' },
            if self.prot_exec() { b'x' } else { b'-' },
            if self.is_shared() { b's' } else { b'p' },
        ]
    }

    /// Any transient in-flight flag (PENDING_MAP|PENDING_UNMAP|PENDING_MPROTECT) set.
    #[inline]
    pub const fn has_transient(self) -> bool {
        self.0 & MMAP_REGION_FLAG_TRANSIENT_MASK != 0
    }

    /// Raw transient subset (for debug validation).
    #[inline]
    pub const fn transient_flags(self) -> usize {
        self.0 & MMAP_REGION_FLAG_TRANSIENT_MASK
    }

    /// PENDING_MPROTECT (bit 6) ownership-token test (R149-6 / R164-2 race guard).
    #[inline]
    pub const fn is_pending_mprotect(self) -> bool {
        self.0 & MMAP_REGION_FLAG_PENDING_MPROTECT != 0
    }

    /// Set PENDING_MPROTECT in place. FAITHFUL to the prior bare
    /// `*entry |= MMAP_REGION_FLAG_PENDING_MPROTECT` (no pre-clear of other
    /// transient bits) — bit-identical regardless of preconditions.
    #[inline]
    pub fn set_pending_mprotect(&mut self) {
        self.0 |= MMAP_REGION_FLAG_PENDING_MPROTECT;
    }

    /// Retire the untouched fast path under the mm lock, before any
    /// population attempt. A later allocation failure can leave live PTEs.
    fn claim_for_mlock(&mut self) {
        self.set_pending_mprotect();
        if self.is_lazy_anon() {
            self.clear_unfaulted();
        }
    }

    /// Clear PENDING_MPROTECT in place, preserving every other bit.
    #[inline]
    pub fn clear_pending_mprotect(&mut self) {
        self.0 &= !MMAP_REGION_FLAG_PENDING_MPROTECT;
    }

    /// Arm PENDING_UNMAP (munmap Phase-1 marker). FAITHFUL literal OR — matches
    /// `recorded_length | committed_flags | PENDING_UNMAP` (committed_flags is
    /// transient-free at the only call site, guarded by `has_transient`).
    #[inline]
    pub const fn with_pending_unmap(self) -> Self {
        MmapEntry(self.0 | MMAP_REGION_FLAG_PENDING_UNMAP)
    }

    /// mprotect Path A "preserved" flags: committed flags minus
    /// PROT_NONE | PROT_RWX | PENDING_MPROTECT (mask `!0x7c`).
    #[inline]
    pub const fn committed_flags_excluding_prot(self) -> usize {
        (self.0 & MMAP_REGION_FLAG_MASK)
            & !(MMAP_REGION_FLAG_PROT_NONE
                | MMAP_REGION_FLAG_PROT_READ
                | MMAP_REGION_FLAG_PROT_WRITE
                | MMAP_REGION_FLAG_PROT_EXEC
                | MMAP_REGION_FLAG_PENDING_MPROTECT)
    }

    /// mprotect Path D in-place display-bit sync: clear exactly R|W|X (0x38),
    /// OR the new prot bits, leaving length + PROT_NONE + transient bits untouched.
    #[inline]
    pub fn rewrite_prot_bits(&mut self, new_prot_flags: usize) {
        let prot_mask =
            MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE | MMAP_REGION_FLAG_PROT_EXEC;
        self.0 = (self.0 & !prot_mask) | new_prot_flags;
    }

    /// Fork strip: clear PENDING_* (bits 0,1,6) and MLOCKED (bit 10, per POSIX
    /// `mlock(2)` non-inheritance), preserve PROT_* + LAZY_ANON/UNFAULTED + length.
    /// PRESERVING PROT_NONE (bit 2) is load-bearing for the child's cgroup-charge skip.
    #[inline]
    pub const fn fork_stripped(self) -> Self {
        MmapEntry(self.0 & !(MMAP_REGION_FLAG_TRANSIENT_MASK | MMAP_REGION_FLAG_MLOCKED))
    }

    /// Debug invariant check: page-aligned length + at most one transient flag.
    #[inline]
    pub fn debug_validate(self) {
        if cfg!(debug_assertions) {
            let length = self.len();
            debug_assert!(
                length & (PAGE_SIZE - 1) == 0,
                "mmap_regions: length {:#x} is not page-aligned",
                length,
            );
            let transient = self.transient_flags();
            debug_assert!(
                transient == 0
                    || transient == MMAP_REGION_FLAG_PENDING_MAP
                    || transient == MMAP_REGION_FLAG_PENDING_UNMAP
                    || transient == MMAP_REGION_FLAG_PENDING_MPROTECT,
                "mmap_regions: multiple transient flags set: {:#x}",
                transient,
            );
        }
    }
}

/// Extract the actual page-aligned length from an mmap_regions entry.
/// Thin shim over [`MmapEntry::len`] (retained so existing call sites that pass
/// the entry value compile unchanged after the newtype migration).
#[inline]
pub(crate) fn mmap_region_len(entry: MmapEntry) -> usize {
    entry.len()
}

// Validation helper for mmap_regions entries (debug builds).
// Thin shim over [`MmapEntry::debug_validate`].
#[inline]
pub(crate) fn debug_validate_mmap_entry(entry: MmapEntry) {
    entry.debug_validate();
}

/// Encode POSIX prot bits (PROT_READ/WRITE/EXEC) into mmap region
/// flags for storage in `mmap_regions`.  Used by `generate_maps()` in procfs
/// to display accurate permission strings.
#[inline]
pub(super) fn mmap_prot_to_flags(prot: i32) -> usize {
    let mut flags = 0usize;
    if prot & PROT_READ != 0 {
        flags |= MMAP_REGION_FLAG_PROT_READ;
    }
    if prot & PROT_WRITE != 0 {
        flags |= MMAP_REGION_FLAG_PROT_WRITE;
    }
    if prot & PROT_EXEC != 0 {
        flags |= MMAP_REGION_FLAG_PROT_EXEC;
    }
    flags
}

/// Decode mmap region flags back to a 4-char Linux-style permission
/// string ("rwxp"/"rwxs"/etc.).
pub fn mmap_flags_to_perms(flags: usize) -> [u8; 4] {
    [
        if flags & MMAP_REGION_FLAG_PROT_READ != 0 {
            b'r'
        } else {
            b'-'
        },
        if flags & MMAP_REGION_FLAG_PROT_WRITE != 0 {
            b'w'
        } else {
            b'-'
        },
        if flags & MMAP_REGION_FLAG_PROT_EXEC != 0 {
            b'x'
        } else {
            b'-'
        },
        if flags & MMAP_REGION_FLAG_SHARED != 0 {
            b's'
        } else {
            b'p'
        },
    ]
}

/// RAII reservation that serializes
/// concurrent `brk()` operations on a shared `MmState`.
///
/// `sys_brk` drops the `MmState` lock across irreversible page-table work
/// (frame alloc/free, map/unmap) because that work acquires the page-table
/// manager and frame-allocator locks — never `MmState` — so holding `MmState`
/// across it would invert the established lock order. The previous post-hoc
/// `mm.brk == old_brk` re-check could only *detect* a racing sibling `brk()`,
/// not undo the page-table side effects already committed. This guard instead
/// *prevents* the race: while held, `brk_in_progress` is set and every other
/// `brk()` on the shared address space returns the current break unchanged, so
/// `mm.brk` cannot move and the lock-dropped PT work stays consistent with the
/// eventual commit.
///
/// The flag is cleared on `Drop`, which covers every early-return / error path.
/// The normal commit path clears it under the same `MmState` lock it already
/// holds and then disarms the guard. `Drop` only ever runs at `sys_brk` scope
/// exit — after every inner `mm_arc.lock()` scope has ended — so re-locking
/// `MmState` here cannot self-deadlock.
pub(super) struct BrkReservation {
    pub(super) mm: Arc<crate::process::MmLock>,
    pub(super) armed: bool,
}

impl Drop for BrkReservation {
    fn drop(&mut self) {
        if self.armed {
            // Clear the brk-grow VA reservation together with brk_in_progress on
            // EVERY early-return / error path. (The clean commit disarms this guard and
            // clears both fields explicitly under its own MmState lock, so Drop is the
            // catch-all for the abort paths only.)
            let mut mm = self.mm.lock();
            mm.brk_in_progress = false;
            mm.brk_grow_resv_lo = 0;
            mm.brk_grow_resv_hi = 0;
        }
    }
}

/// item7 SLICE 4: RAII reservation serializing `try_grow_user_stack` against
/// sibling grows, fork, and cgroup migration — the stack-lane twin of
/// `BrkReservation`. While `armed`, `MmState.stack_grow_in_progress` is set; the
/// grow drops the Process lock across the irreversible page-table work, so this
/// guard guarantees the flag is cleared on EVERY abort / early-return path (a bad
/// floor, a cgroup-charge reject, a map-failure rollback). The clean commit clears
/// the flag under its own held `MmState` lock and disarms the guard, so `Drop` is
/// the catch-all for the abort paths only. `Drop` runs only at `try_grow_user_stack`
/// scope exit — after every inner `mm_arc.lock()` scope has ended — so re-locking
/// `MmState` here cannot self-deadlock (mirrors `BrkReservation`).
///
/// `stack_grow_pending_bytes` is intentionally NOT cleared here: it is armed and then
/// explicitly subtracted in the SAME arm (commit or rollback) with no early-return in
/// between, exactly like `brk_pending_growth` — so the guard never needs to undo it.
pub(super) struct StackGrowReservation {
    pub(super) mm: Arc<crate::process::MmLock>,
    pub(super) armed: bool,
}

impl Drop for StackGrowReservation {
    fn drop(&mut self) {
        if self.armed {
            self.mm.lock().stack_grow_in_progress = false;
        }
    }
}

/// sys_brk - 改变数据段大小（堆管理）
///
/// # Arguments
///
/// * `addr` - 新的 program break 地址，0 表示查询当前值
///
/// # Returns
///
/// 成功返回新的 brk 值，失败返回旧的 brk 值（符合 Linux 语义）
///
/// # Behavior
///
/// - brk(0) 返回当前 program break
/// - brk(addr < brk_start) 返回当前 brk（拒绝缩小到起始点以下）
/// - brk(addr > current) 扩展堆，分配匿名页
/// - brk(addr < current) 收缩堆，释放页面
/// Unified `RLIMIT_AS` admission check across `brk`, `mmap`, `mprotect`
/// (`PROT_NONE` -> real), `mremap`, and `shmat`.
///
/// Counts total virtual address-space bytes via `MmState::total_as_bytes()`
/// (all VMAs including `PROT_NONE` reservations and shared file mappings, plus
/// `brk` and ELF/stack bytes), matching Linux `may_expand_vm` / `total_vm`.
#[inline]
fn may_expand_as_with_limit(
    mm: &crate::process::MmState,
    rlim_as: u64,
    add_bytes: u64,
    sub_bytes: u64,
) -> bool {
    if rlim_as == crate::process::RLIM_INFINITY {
        return true;
    }
    mm.total_as_bytes()
        .saturating_sub(sub_bytes)
        .saturating_add(add_bytes)
        <= rlim_as
}

#[inline]
fn may_expand_as(
    proc: &crate::process::Process,
    mm: &crate::process::MmState,
    add_bytes: u64,
    sub_bytes: u64,
) -> bool {
    may_expand_as_with_limit(
        mm,
        proc.effective_rlimit(crate::process::RLIMIT_AS).rlim_cur,
        add_bytes,
        sub_bytes,
    )
}

/// `RLIMIT_DATA` check for `brk` heap expansion.
#[inline]
fn brk_within_rlimit_data(
    proc: &crate::process::Process,
    mm: &crate::process::MmState,
    new_top: usize,
) -> bool {
    let rlim_data = proc.effective_rlimit(crate::process::RLIMIT_DATA).rlim_cur;
    if rlim_data == crate::process::RLIM_INFINITY {
        return true;
    }
    (new_top.saturating_sub(mm.brk_start) as u64) <= rlim_data
}

pub(super) fn sys_brk(addr: usize) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1040); // sys_brk entry
    }

    use mm::memory::FrameAllocator;
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags};
    use x86_64::VirtAddr;

    // 获取当前进程
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // Fast zero-Arc-clone query path for `brk(0)` (avoids `PROCESS_TABLE` Arc::clone + MmState Arc::clone).
    if addr == 0 {
        #[cfg(feature = "kcov")]
        {
            coverage::trace_pc(1041); // sys_brk query path
        }
        return crate::process::with_process_ref(pid, |p| p.lock().mm.lock().brk)
            .ok_or(SyscallError::ESRCH);
    }

    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);

    let mut proc = process.lock();
    // Clone mm Arc before dropping process lock for PT ops.
    let mm_arc = Arc::clone(&proc.mm);

    // Cgroup: Cache cgroup_id for memory accounting
    let cgroup_id = proc.cgroup_id;

    // Use lsm_process_ctx_from() instead of ProcessCtx::from_current()
    // to avoid deadlock. from_current() calls current_credentials() which re-acquires
    // the same Process mutex we already hold → deterministic self-deadlock.
    let ctx = lsm_process_ctx_from(&proc)?;
    if lsm::hook_memory_brk(&ctx, addr as u64).is_err() {
        return Err(SyscallError::EPERM);
    }

    // Lock mm once for validation + setup phase.
    // Read old_brk AND acquire the brk reservation under the
    // SAME lock acquisition, so no sibling brk() can change mm.brk between the
    // read and the reservation. While `brk_resv` is held (brk_in_progress=true),
    // mm.brk is pinned to old_brk until this call commits, making the existing
    // post-PT re-checks provably true rather than best-effort recovery.
    //
    // Merge mmap overlap check and VA reservation arming into this
    // SAME lock acquisition. The previous code checked mmap overlap in a SECOND
    // lock (lines 9481-9503), creating a TOCTOU window where a CLONE_VM sibling's
    // sys_mmap could place a mapping after the first lock but before the reservation
    // was armed, leading to double VMA ownership (brk-grow adopts mmap's pages).
    // By doing check+arm atomically under ONE lock, sys_mmap's Phase-1 overlap
    // check (which also takes mm.lock()) is guaranteed to see EITHER the armed
    // reservation (rejects with EINVAL) OR an unarmed state (proceeds, then this
    // brk's overlap check below detects it and fails). No interleaving possible.
    let (old_brk, old_top, new_top, mut brk_resv) = {
        let mut mm = mm_arc.lock();
        // 拒绝缩小到 brk_start 以下
        if addr < mm.brk_start {
            return Ok(mm.brk);
        }
        // 检查用户空间边界
        if addr >= USER_SPACE_TOP {
            return Ok(mm.brk);
        }
        // (SLICE 1): a brk grow must never enter the reserved user-stack
        // window [stack_base, USER_STACK_TOP) (guard-INCLUSIVE). sys_brk previously bounded
        // ONLY on USER_SPACE_TOP (0x2000 ABOVE the window) — runtime-blind to the stack
        // ceiling the elf_loader OverlapWithStack segment guards already enforce. The
        // page-aligned new break (same `page_align_up(addr)` used to compute new_top below)
        // must not exceed the window base. Refusal contract: return the break UNCHANGED
        // (Linux brk-on-failure semantics), matching the USER_SPACE_TOP arm above.
        if page_align_up(addr) > crate::elf_loader::user_mapping_reserved_window().0 {
            return Ok(mm.brk);
        }
        // A fork owns the shared metadata→PTE snapshot transaction. Linux
        // brk() reports the unchanged break on this retryable exclusion.
        if mm.fork_in_progress {
            return Ok(mm.brk);
        }
        // A sibling brk() on this shared MmState is mid-flight. Linux brk()
        // returns the current break on failure, so report it unchanged and let
        // the caller retry instead of racing the page tables.
        if mm.brk_in_progress {
            return Ok(mm.brk);
        }

        let old_brk_val = mm.brk;
        let old_top_val = page_align_up(mm.brk);
        let new_top_val = page_align_up(addr);

        // If this is a grow operation, check mmap overlap and arm
        // the VA reservation ATOMICALLY under this SAME lock, before setting
        // brk_in_progress. This closes the TOCTOU window where a CLONE_VM sibling's
        // sys_mmap could race between the old two-lock sequence.
        if new_top_val > old_top_val {
            let grow_bytes = (new_top_val - old_top_val) as u64;
            if !may_expand_as(&proc, &mm, grow_bytes, 0)
                || !brk_within_rlimit_data(&proc, &mm, new_top_val)
            {
                return Ok(old_brk_val);
            }
            // Check for overlap with existing mmap regions or recorded ELF /
            // dynamic-linker PT_LOAD segments (including unfaulted demand BSS).
            if mm.has_vma_overlap(old_top_val, new_top_val)
                || mm.has_elf_segment_overlap(old_top_val, new_top_val)
            {
                // Overlap detected - return current brk unchanged (Linux semantics)
                return Ok(old_brk_val);
            }
            // The heap starts in the ELF window
            // (4-6 MiB) and the identity map's supervisor 2 MiB leaves begin
            // right above it. The grow loop used to skip their present pages as
            // "already mapped", adopting kernel leaves into the heap (a later
            // shrink unmapped them) and walking up to 4 GiB of identity pages
            // under PT_LOCK with interrupts off. Refuse a grow that reaches any
            // translation the VMA check above did not account for (kernel
            // leaves, ELF pages): unchanged break, as for an overlap.
            if mm::page_table::first_occupied_user_page(
                old_top_val as u64,
                (new_top_val - old_top_val) as u64,
            )
            .is_some()
            {
                return Ok(old_brk_val);
            }
            // No overlap detected; arm the VA reservation atomically.
            // sys_mmap's Phase-1 overlap check will reject any [base,end) intersecting
            // this reservation, preventing double VMA ownership.
            mm.brk_grow_resv_lo = old_top_val;
            mm.brk_grow_resv_hi = new_top_val;
        }

        mm.brk_in_progress = true;
        (
            old_brk_val,
            old_top_val,
            new_top_val,
            BrkReservation {
                mm: Arc::clone(&mm_arc),
                armed: true,
            },
        )
    };

    // 堆扩展
    if new_top > old_top {
        let grow_size = new_top - old_top;

        // The mmap overlap check and VA reservation arming have been
        // moved into the first lock acquisition above (lines 9431-9508) to make
        // check+arm atomic. This eliminates the TOCTOU window where a CLONE_VM
        // sibling's sys_mmap could place a mapping between the two locks.
        // The redundant second lock block has been removed.

        // Cgroup: Charge memory before heap expansion.
        // Reuse the `cgroup_id` cached at
        // the top of sys_brk instead of re-locking the Process mutex here. The
        // `proc` guard acquired at function entry is held CONTINUOUSLY until
        // `drop(proc)` below (only the separate `mm` lock is taken/released in
        // between — never the Process lock), and every cgroup-migration path
        // (sys_cgroup_attach and the cgroupfs task-move) takes that same Process
        // lock before it writes `proc.cgroup_id`. No migration can therefore
        // occur in this window, so the cached value is provably
        // current. The prior R162-12 `process.lock()` re-acquired the
        // already-held, non-reentrant `spin::Mutex` on the SAME CPU →
        // deterministic self-deadlock on every paging brk() growth (the common
        // glibc-malloc path). Any genuinely-fresh post-PT read must happen only
        // AFTER `drop(proc)`, mirroring the shrink (6791) and rollback (6682)
        // paths which re-read only once the guard is released.
        if cgroup::try_charge_memory(cgroup_id, grow_size as u64).is_err() {
            return Ok(old_brk); // Quota exceeded, return current brk
        }

        // Record the pending brk growth so that
        // compute_cgroup_charged_bytes() includes it even though brk
        // hasn't been updated yet. This closes the TOCTOU window where
        // cgroup migration could read stale brk during the lock drop.
        // Use saturating_add instead of overwrite to prevent
        // concurrent CLONE_VM sys_brk calls from clobbering each other's
        // pending growth (same pattern as R162-3 for mprotect_pending_bytes).
        {
            let mut mm = mm_arc.lock();
            mm.brk_pending_growth = mm.brk_pending_growth.saturating_add(grow_size as u64);
        }

        // 释放 Process 锁后进行映射操作
        drop(proc);

        // Populate the grow in bounded holds (frames allocated and
        // zeroed with no lock held, at most POPULATE_CHUNK_PAGES pages per
        // PT_LOCK hold, a fatal signal aborts between chunks). R192-3: every heap
        // page is backed eagerly, so the driver refuses a grow larger than the
        // free frames before the first allocation instead of draining the
        // allocator and rolling back. Phase 1 proved the window empty and the
        // reservation keeps it so: a page `map_page` finds occupied fails the
        // grow (unchanged break) instead of being adopted into the heap.
        // The populator records the intermediate PT/PD/PDPT frames
        // for the Step-3 charge + ledger fold; DATA frames are not recorded.
        let flags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE;
        let map_result =
            EagerPopulator::new("brk", &process, old_top, grow_size / PAGE_SIZE, flags).run();

        // Bind the recorded PT-frame identities on success.
        let pt_frames = match map_result {
            Err(failed) => {
                // 分配失败，返回旧值并回滚内存计费
                // Clear brk_pending_growth under lock BEFORE
                // uncharging, and use the *current* cgroup_id (migration may
                // have changed it while we held no lock).  Clearing pending
                // first prevents a concurrent sys_cgroup_attach from migrating
                // a charge that is about to be rolled back.
                let rollback_cgroup_id = {
                    let proc = process.lock();
                    // saturating_sub to preserve concurrent brk pending.
                    let mut mm = mm_arc.lock();
                    mm.brk_pending_growth = mm.brk_pending_growth.saturating_sub(grow_size as u64);
                    // Settle the rolled-back grow's tables under this
                    // same hold (free-after-remove; see FailedPopulate).
                    failed.settle(&mut mm, proc.cgroup_id);
                    proc.cgroup_id
                };
                cgroup::uncharge_memory(rollback_cgroup_id, grow_size as u64);
                drop(failed);
                // brk reports failure, a fatal signal included, as the old break.
                return Ok(old_brk);
            }
            Ok(frames) => frames,
        };
        // The PT-frame charge is exactly the recorded PT/PD/PDPT frame
        // count (DATA frames went through allocate_data_frame, unrecorded).
        let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);

        // Update brk and charge counters in shared MmState.
        // Re-verify mm.brk == old_brk at commit.
        // Hold BOTH the Process and MmState locks across the PT-frame
        // charge fold (canonical Process -> MmState order, exactly like sys_mmap Phase-3
        // and mprotect Path-A Step-3). cgroup migration snapshots
        // compute_cgroup_charged_bytes — which folds pt_charged_bytes — under the Process
        // lock, so charging under mm-only would race sys_cgroup_attach and
        // strand the PT charge on a stale cgroup. `proc` (the entry guard) was dropped
        // before the lock-free PT work; this re-acquires a fresh Process lock — no
        // self-deadlock (the PT work ran with no Process lock held).
        {
            let proc = process.lock();
            let mut mm = mm_arc.lock();
            if mm.brk != old_brk {
                // DEAD under the brk reservation: brk_in_progress pins mm.brk to old_brk
                // for the whole lock-dropped window (a sibling brk early-returns on the
                // brk_in_progress guard; exec rejects shared-VM; fork is EAGAIN mid-brk).
                // Retained as R162-2 defense-in-depth — charge NOTHING for PT (Template-C
                // ride-to-teardown, over-count-safe) and uncharge only the stale DATA
                // growth. Capture brk + cgroup_id BEFORE drop(mm) (no second MmState
                // lock); do NOT disarm brk_resv (let BrkReservation::Drop clear the flag).
                debug_assert!(
                    false,
                    "brk moved under reservation — impossible (brk_in_progress pins it)"
                );
                // saturating_sub to preserve concurrent brk pending.
                mm.brk_pending_growth = mm.brk_pending_growth.saturating_sub(grow_size as u64);
                let current_brk = mm.brk;
                let rollback_cgroup_id = proc.cgroup_id;
                drop(mm);
                cgroup::uncharge_memory(rollback_cgroup_id, grow_size as u64);
                return Ok(current_brk);
            }
            let _ = mm.sample_hiwater_rss();
            mm.brk = addr;
            proc.bump_task_slow_event_seq();
            // saturating_sub to preserve concurrent brk pending.
            mm.brk_pending_growth = mm.brk_pending_growth.saturating_sub(grow_size as u64);
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(grow_size as u64);
            // SOFT/forced PT-frame kmem charge, after-the-fact (the PT
            // count is knowable only after map_page ran — IM-15), migration-atomic under
            // this Process+MmState hold. record_pt_charge does the per-AS frame-identity
            // ledger insert + INVARIANT-I' bookkeeping (with OOM fallback to
            // pt_inherited_bytes). charge_memory_forced/uncharge_memory take only
            // CGROUP_REGISTRY + atomics (never Process/MmState), so this is deadlock-free
            // under the held locks (same as sys_mmap Phase-3). The live tables reclaim via
            // the 4c shrink prune+reconcile or last-exit teardown.
            if pt_bytes > 0 {
                cgroup::charge_memory_forced(proc.cgroup_id, pt_bytes);
                mm.record_pt_charge(&pt_frames);
            }
            // Release the brk reservation under the commit lock.
            // Also clear the brk-grow VA reservation here — the commit disarms
            // brk_resv, so its Drop will NOT run; clear both fields explicitly.
            mm.brk_in_progress = false;
            mm.brk_grow_resv_lo = 0;
            mm.brk_grow_resv_hi = 0;
            brk_resv.armed = false;
        }

        // sync_vm_siblings_brk is no longer needed — all
        // CLONE_VM siblings share the same MmState via Arc<Mutex<MmState>>.

        Ok(addr)
    }
    // 堆收缩
    else if new_top < old_top {
        let shrink_size = old_top - new_top;

        // 释放锁后进行解映射操作
        drop(proc);

        // 3-phase unmap matching sys_munmap() pattern for COW safety
        // The closure now ALSO yields the reclaimed empty PT/PD TABLE
        // frames (NOT freed here) so the folded commit below can remove them from the
        // per-AS ledger BEFORE they are published to the buddy (free-after-remove),
        // mirroring sys_munmap Phase-2/3. This pairs with SLICE-4b: a brk-grown ledgered
        // PT frame is now debited here on shrink instead of riding to teardown.
        // SAFETY: the brk reservation pins this range in the current address
        // space. with_current_manager holds PT_LOCK; removed leaves are flushed
        // on all participating CPUs before any last-reference frame is freed.
        // Bound each PT_LOCK (IF=0) hold to at most BRK_SHRINK_CHUNK_BYTES (1 MiB)
        // and release PAGE_REF_COUNT + batch-free data frames OUTSIDE PT_LOCK with
        // interrupts enabled, calling cond_resched() between chunks so shrinking a large
        // heap never starves runnable tasks or timers on this CPU.
        const BRK_SHRINK_CHUNK_BYTES: usize = 256 * PAGE_SIZE; // 1 MiB
        const BRK_FREE_BATCH: usize = crate::populate::POPULATE_CHUNK_PAGES;
        let table_frames: alloc::vec::Vec<x86_64::structures::paging::PhysFrame> = {
            use x86_64::structures::paging::PhysFrame;
            use x86_64::PhysAddr;

            let mut all_tables: alloc::vec::Vec<PhysFrame> = alloc::vec::Vec::new();
            let _ = all_tables.try_reserve((shrink_size / 0x20_0000) + 2);
            let mut chunk_off = 0usize;
            while chunk_off < shrink_size {
                let chunk_len = (shrink_size - chunk_off).min(BRK_SHRINK_CHUNK_BYTES);
                let chunk_start = new_top + chunk_off;

                let (unmapped_frames, chunk_tables) = unsafe {
                    with_current_manager(
                        VirtAddr::new(0),
                        |manager| -> (alloc::vec::Vec<PhysFrame>, alloc::vec::Vec<PhysFrame>) {
                            let mut frame_alloc = FrameAllocator::new();
                            let mut unmapped_frames = Vec::new();
                            let _ = unmapped_frames.try_reserve(chunk_len / PAGE_SIZE);

                            #[cfg(feature = "syscall_test")]
                            let flushes_before = mm::tlb_shootdown::get_stats();
                            let mut removed_leaf = false;
                            for offset in (0..chunk_len).step_by(PAGE_SIZE) {
                                let vaddr = VirtAddr::new((chunk_start + offset) as u64);
                                let page = Page::containing_address(vaddr);

                                // Mirror sys_munmap() fallback for non-present PTEs.
                                let frame_opt = match manager.unmap_page(page) {
                                    Ok(frame) => Some(frame),
                                    Err(mm::page_table::UnmapError::PageNotMapped) => {
                                        manager.take_nonpresent_leaf_frame(page)
                                    }
                                    Err(_) => None,
                                };

                                if let Some(frame) = frame_opt {
                                    removed_leaf = true;
                                    if unmapped_frames.try_reserve(1).is_ok() {
                                        unmapped_frames.push(frame);
                                    } else {
                                        // OOM fallback: flush this page FIRST, then release & free.
                                        mm::flush_current_as_page(page.start_address());
                                        let phys_addr = frame.start_address().as_u64() as usize;
                                        if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped()
                                        {
                                            frame_alloc.deallocate_frame(frame);
                                        }
                                    }
                                }
                            }

                            // Every removed translation must be invalidated before PAGE_REF_COUNT
                            // release, including COW leaves retained by another address space.
                            if removed_leaf && !unmapped_frames.is_empty() {
                                mm::flush_current_as_range(
                                    VirtAddr::new(chunk_start as u64),
                                    chunk_len,
                                );
                            }

                            #[cfg(feature = "syscall_test")]
                            if removed_leaf {
                                let after = mm::tlb_shootdown::get_stats();
                                assert!(
                                    after.pages_flushed > flushes_before.pages_flushed
                                        || after.range_flushes > flushes_before.range_flushes
                                        || after.full_flushes > flushes_before.full_flushes,
                                    "brk removed a leaf without completing a cross-CPU flush"
                                );
                            }

                            // Reclaim now-empty intermediate PT/PD tables without
                            // freeing them inside PT_LOCK (free-after-remove after folded commit).
                            let mut chunk_tables: alloc::vec::Vec<PhysFrame> =
                                alloc::vec::Vec::new();
                            let _ = chunk_tables.try_reserve((chunk_len / 0x20_0000) + 2);
                            manager.prune_empty_tables_in_range(
                                VirtAddr::new(chunk_start as u64),
                                chunk_len,
                                &mut chunk_tables,
                            );
                            (unmapped_frames, chunk_tables)
                        },
                    )
                };

                // Release PAGE_REF_COUNT and batch-free data frames OUTSIDE PT_LOCK (IF=1).
                let mut free_batch =
                    [PhysFrame::containing_address(PhysAddr::new(0)); BRK_FREE_BATCH];
                let mut free_len = 0usize;
                for frame in unmapped_frames {
                    let phys_addr = frame.start_address().as_u64() as usize;
                    if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                        free_batch[free_len] = frame;
                        free_len += 1;
                        if free_len == BRK_FREE_BATCH {
                            mm::buddy_allocator::free_physical_pages_batch(&free_batch);
                            free_len = 0;
                        }
                    }
                }
                if free_len > 0 {
                    mm::buddy_allocator::free_physical_pages_batch(&free_batch[..free_len]);
                }

                if !chunk_tables.is_empty() {
                    let _ = all_tables.try_reserve(chunk_tables.len());
                    all_tables.extend(chunk_tables);
                }

                chunk_off += chunk_len;
                if chunk_off < shrink_size {
                    crate::scheduler_hook::cond_resched();
                }
            }
            all_tables
        };

        // A leak-safe carrier for the reclaimed PT/PD table frames. They
        // are published to the buddy ONLY after the folded commit removes them from the
        // per-AS ledger (free-after-remove); on any early-return/panic before the explicit
        // drain, Drop frees them so a carried frame can never leak (mirrors sys_munmap).
        struct TableFrameReclaim {
            frames: alloc::vec::Vec<x86_64::structures::paging::PhysFrame>,
            drained: bool,
        }
        impl Drop for TableFrameReclaim {
            fn drop(&mut self) {
                if !self.drained && !self.frames.is_empty() {
                    let mut fa = mm::memory::FrameAllocator::new();
                    for f in self.frames.drain(..) {
                        fa.deallocate_frame(f);
                    }
                }
            }
        }
        let mut reclaim = TableFrameReclaim {
            frames: table_frames,
            drained: false,
        };

        // Re-verify mm.brk == old_brk at shrink commit, matching
        // the grow path.
        // Fold the DATA uncharge AND the per-AS PT-ledger reconcile into
        // ONE Process+MmState critical section (canonical Process -> MmState order, exactly
        // like sys_munmap Phase-3) so both land atomically w.r.t. cgroup migration (which
        // snapshots compute_cgroup_charged_bytes — including pt_charged_bytes — under the
        // Process lock, R155-5). The prior code uncharged DATA in a SEPARATE process.lock()
        // AFTER the mm-only commit, leaving a migration split; folding both closes it.
        // cgroup uncharge runs with PT_LOCK already dropped (sanctioned under the Process
        // lock; never under PT_LOCK).
        {
            let proc = process.lock();
            let mut mm = mm_arc.lock();
            let cgroup_id = proc.cgroup_id;
            // PT leg (computed once, applied in whichever arm runs): reconcile the ledger
            // with the frames prune reclaimed — debit a reclaimed frame IFF this AS charged
            // it (frame-identity provenance; an UNCHARGED inherited frame is correctly NOT
            // debited). Skipped while the ledger is non-authoritative (a forked child's
            // inherited basis rides to teardown). The ledger removal happens HERE, strictly
            // before the frames are published to the buddy below (free-after-remove).
            let pt_freed = if mm.pt_ledger_authoritative {
                let freed = mm
                    .reclaim_pt_charges(reclaim.frames.iter().map(|f| f.start_address().as_u64()));
                if freed > 0 {
                    mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(freed);
                }
                freed
            } else {
                0
            };
            if mm.brk != old_brk {
                // Concurrent brk changed mm.brk while we were unmapping. Our unmapped pages
                // were in [new_top, old_top) below old_brk, so they don't overlap concurrent
                // growth. The DATA charge for these freed pages must still be released (the
                // frames were already deallocated). reclaim stays armed; its Drop publishes
                // the table frames to the buddy AFTER this ledger removal (free-after-remove).
                mm.clear_madv_flags_range(new_top, old_top);
                mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(shrink_size as u64);
                let current_brk = mm.brk;
                cgroup::uncharge_memory(cgroup_id, shrink_size as u64);
                if pt_freed > 0 {
                    cgroup::uncharge_memory(cgroup_id, pt_freed);
                }
                return Ok(current_brk);
            }
            let _ = mm.sample_hiwater_rss();
            mm.clear_madv_flags_range(new_top, old_top);
            mm.brk = addr;
            proc.bump_task_slow_event_seq();
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(shrink_size as u64);
            cgroup::uncharge_memory(cgroup_id, shrink_size as u64);
            if pt_freed > 0 {
                cgroup::uncharge_memory(cgroup_id, pt_freed);
            }
            // Release the brk reservation under the commit lock.
            mm.brk_in_progress = false;
            brk_resv.armed = false;
        }

        // NOW publish the reclaimed table frames to the buddy — strictly
        // AFTER the ledger removal above (free-after-remove). In the window a frame becomes
        // buddy-reusable it is already gone from the ledger and pt_charged_bytes, so a
        // concurrent re-allocator that obtains it re-records it fresh.
        {
            let mut fa = FrameAllocator::new();
            for f in reclaim.frames.drain(..) {
                fa.deallocate_frame(f);
            }
            reclaim.drained = true;
        }

        Ok(addr)
    }
    // 同一页内调整，只更新 brk 值
    else {
        let mut mm = mm_arc.lock();
        mm.brk = addr;
        crate::process::bump_current_task_slow_event_seq();
        // Release the brk reservation under the same lock.
        mm.brk_in_progress = false;
        brk_resv.armed = false;
        Ok(addr)
    }
}

/// item7 SLICE 4: 3-phase rollback for a partially-mapped user-stack grow — a
/// mirror of the `sys_brk` grow rollback. Unmaps the pages mapped so far (reverse
/// order), issues the cross-CPU flush, frees the DATA frames, then prunes the
/// now-empty intermediate PT/PD tables of the whole request. `frame_alloc` is the SAME
/// `RecordingFrameAllocator` the grow used, so `deallocate_frame` returns DATA frames
/// to the buddy WITHOUT perturbing the recorded `pt_frames`. `[grow_lo,
/// grow_lo+grow_size)` spans the whole request; `mapped_pages` is SPARSE (already-mapped
/// pages skipped), and `prune_empty_tables_in_range`'s `table_empty()` guard leaves a
/// table still pinned by a skipped sibling leaf untouched.
///
/// LEAD-ROLLBACK-PRUNE-LEDGER-1 FIX: the pruned tables are returned, not freed. An empty
/// table under the stack window's 2 MiB span can be another mapping's ledgered table
/// (mprotect Path B leaves those), so it reaches the buddy only after the caller's
/// error arm removed it from the ledger (`FailedPopulate::settle`).
/// LEAD-ROLLBACK-PRUNE-LEDGER-1: the failure carrier of a rolled-back stack grow, so
/// its error arm settles the pruned tables like a failed population.
pub(super) fn stack_grow_failure(
    stage: crate::populate::PopulateStage,
    pruned: Vec<x86_64::structures::paging::PhysFrame>,
    frame_alloc: &mut RecordingFrameAllocator,
) -> FailedPopulate {
    FailedPopulate::new(
        crate::populate::PopulateError::NoMemory(stage),
        pruned,
        mem::take(&mut frame_alloc.pt_frames),
    )
}

/// item7 SLICE 4: the charge-correct user main-stack demand-grow PRIMITIVE.
///
/// Lowers the committed stack floor to `new_floor` (page-aligned), mapping
/// `[new_floor, stack_floor_committed)` with zeroed `USER|WRITABLE|NX` pages, HARD-
/// charging the DATA bytes to the process cgroup and SOFT-charging the page-table-frame
/// kmem — a faithful mirror of `sys_brk` grow (RAII reservation, `RecordingFrameAllocator`
/// DATA/PT split, 3-phase prune-on-rollback, migration-atomic `Process -> MmState`
/// commit) BUT with the **FA-04 fix**: the grow DATA commits to `elf_charged_bytes`
/// (the bucket teardown + `compute_cgroup_charged_bytes` + fork all read), NOT
/// `vm_charged_bytes` (read by neither → would strand `mem_pinned>0` at exit →
/// `delete_cgroup` fail-closed forever). See `MmState::commit_stack_grow`.
///
/// Process-context ONLY — it acquires blocking Process/MmState/PT/frame-allocator locks
/// and is NOT callable from a `#PF` / IRQ context (SLICE 5 adds a deferred-charge `#PF`
/// arm that calls this from a process-context safepoint). There is NO production caller
/// yet: today a user `#PF` is fatal (`interrupts.rs`), so on a default process
/// `stack_grow_floor() == stack_floor_committed` (the whole window-minus-guard is already
/// eager-mapped) and this returns ENOMEM — it is reachable only via the imperative
/// self-test until SLICE 5 splits the geometry.
///
/// Returns `Ok(())` on a committed grow; `EAGAIN` if a sibling grow holds the reservation;
/// `ENOMEM` on a cgroup-limit reject or an allocation failure (FULLY rolled back, no
/// charge / mapping leaked); `EINVAL` on a malformed floor (not page-aligned, not below
/// the current floor, or no user image installed).
/// Synchronous fail-closed demand-grow handler for #PF.
///
/// # Arguments
///
/// * `pid` - Faulting process
/// * `fault_addr` - Faulting address
///
/// # Returns
///
/// `Ok(())` if a complete top-down prefix was committed, `Err` otherwise.
///
/// # Design (synchronous hard charge, IRQs-off safe)
///
/// 1. Check if fault_addr is in lazy stack region [usable_base, eager_floor)
/// 2. Compute grow target: page-align-down fault_addr
/// 3. Hard-charge the complete DATA batch before mapping
/// 4. Precharge and pre-zero every intermediate PT frame before publication
/// 5. Commit the mapped top-down prefix and all published PT bytes before return
///
/// Any partial publication is charged and folded into `MmState` before `Err` is
/// returned; the sole architectural caller then terminates the current task.
/// The handler never allocates rollback metadata, unmaps a published frame, or
/// performs a cross-CPU shootdown. x86 needs no invalidation for P=0 -> P=1;
/// `map_page` retains its bounded local `invlpg`.
/// Outcome of a synchronous `#PF` user-stack demand grow attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemandStackGrowOutcome {
    /// Stack pages covering the fault were mapped and committed.
    Handled,
    /// Transient lock contention (`EAGAIN`); retry via `IRETQ`.
    Retry,
    /// Physical buddy frame exhaustion (never `RLIMIT_STACK` or cgroup `memory.max`);
    /// caller should run synchronous direct reclaim outside locks with `IF=1` and retry.
    NeedsReclaim,
    /// Non-recoverable failure (`EINVAL`, `RLIMIT_STACK`, cgroup `LimitExceeded`, etc.).
    Fatal(SyscallError),
}

pub fn try_demand_grow_user_stack(
    pid: crate::process::ProcessId,
    fault_addr: usize,
) -> Result<(), SyscallError> {
    match try_demand_grow_user_stack_outcome(pid, fault_addr) {
        DemandStackGrowOutcome::Handled => Ok(()),
        DemandStackGrowOutcome::Retry => Err(SyscallError::EAGAIN),
        DemandStackGrowOutcome::NeedsReclaim => Err(SyscallError::ENOMEM),
        DemandStackGrowOutcome::Fatal(err) => Err(err),
    }
}

pub fn try_demand_grow_user_stack_outcome(
    pid: crate::process::ProcessId,
    fault_addr: usize,
) -> DemandStackGrowOutcome {
    match try_demand_grow_user_stack_inner(pid, fault_addr) {
        Ok(()) => DemandStackGrowOutcome::Handled,
        Err((SyscallError::EAGAIN, _)) => DemandStackGrowOutcome::Retry,
        Err((_, true)) => DemandStackGrowOutcome::NeedsReclaim,
        Err((err, false)) => DemandStackGrowOutcome::Fatal(err),
    }
}

fn try_demand_grow_user_stack_inner(
    pid: crate::process::ProcessId,
    fault_addr: usize,
) -> Result<(), (SyscallError, bool)> {
    use crate::elf_loader::user_stack_layout;
    use cgroup::{FaultChargeError, FaultMemoryCharge};
    use mm::page_table::try_with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags};
    use x86_64::VirtAddr;

    const MAX_GROW_PAGES: usize = 8;
    const MAX_GROW_PT_PAGES: usize = MAX_GROW_PAGES * 3;
    let map_err = |err: SyscallError| (err, false);

    // PROCESS_TABLE, PCB, and MmState are all nonblocking on #PF.
    let process_arc = match crate::process::try_get_process(pid) {
        Some(Some(p)) => p,
        Some(None) => return Err(map_err(SyscallError::ESRCH)),
        None => return Err(map_err(SyscallError::EAGAIN)),
    };
    let proc = process_arc
        .try_lock()
        .ok_or_else(|| map_err(SyscallError::EAGAIN))?;
    if current_pid() != Some(proc.pid) || proc.pid != pid {
        return Err(map_err(SyscallError::EINVAL));
    }

    let (_, usable_base, eager_floor, _) = user_stack_layout();
    if fault_addr < usable_base || fault_addr >= eager_floor {
        return try_demand_grow_growsdown_vma(&proc, fault_addr);
    }
    let fault_page_base = fault_addr & !(PAGE_SIZE - 1);
    let (stack_window_base, stack_window_top) = crate::elf_loader::user_stack_window();
    if fault_page_base < stack_window_base || fault_page_base >= stack_window_top {
        return Err(map_err(SyscallError::EINVAL));
    }

    let cgroup_id = proc.cgroup_id;
    let rlim_cur = proc
        .try_effective_rlimit(crate::process::RLIMIT_STACK)
        .ok_or_else(|| map_err(SyscallError::EAGAIN))?
        .rlim_cur;
    let mm_arc = Arc::clone(&proc.mm);
    let mut mm = mm_arc
        .try_lock_mut_for_fault()
        .ok_or_else(|| map_err(SyscallError::EAGAIN))?;
    let old_floor = mm.stack_floor_committed;
    if old_floor == 0 || fault_page_base >= old_floor {
        return Err(map_err(SyscallError::EINVAL));
    }
    if fault_page_base < crate::elf_loader::stack_grow_floor_from(mm.stack_top, rlim_cur) {
        return Err(map_err(SyscallError::ENOMEM));
    }
    if mm.fork_in_progress || mm.stack_grow_in_progress {
        return Err(map_err(SyscallError::EAGAIN));
    }
    mm.stack_grow_in_progress = true;

    let pages_needed = (old_floor - fault_page_base + PAGE_SIZE - 1) / PAGE_SIZE;
    let pages_to_map = pages_needed.min(MAX_GROW_PAGES);
    let grow_size = pages_to_map * PAGE_SIZE;

    // Hard-charge the complete DATA reservation before any leaf or parent PTE
    // can become present. All guards are try-only; the fixed receipt allocates
    // nothing and carries the captured ancestry into the PT section.
    let mut charge = match FaultMemoryCharge::try_new(cgroup_id, grow_size as u64) {
        Ok(receipt) => receipt,
        Err(error) => {
            mm.stack_grow_in_progress = false;
            return Err(map_err(match error {
                FaultChargeError::Contended => SyscallError::EAGAIN,
                FaultChargeError::NotFound => SyscallError::ESRCH,
                FaultChargeError::Invalid => SyscallError::EINVAL,
                FaultChargeError::LimitExceeded
                | FaultChargeError::Overflow
                | FaultChargeError::Invariant => SyscallError::ENOMEM,
            }));
        }
    };

    // The PCB and MmState guards remain held through the bounded PT operation.
    // This is canonical Process -> MmState -> PT ordering and makes cgroup identity,
    // reservation, and floor a single transaction without any blocking re-lock.
    let mapped = unsafe {
        try_with_current_manager(VirtAddr::new(0), |manager| {
            mm::buddy_allocator::try_with_allocator_with_reserves(
                mm::buddy_allocator::AllocClass::User,
                |buddy, reserves| {
                    let mut frame_alloc = FaultStackFrameAllocator::new(
                        buddy,
                        &mut charge,
                        MAX_GROW_PT_PAGES,
                        reserves,
                    );
                    let mut outcome = FaultStackMapOutcome::new();
                    let flags = PageTableFlags::PRESENT
                        | PageTableFlags::WRITABLE
                        | PageTableFlags::USER_ACCESSIBLE
                        | PageTableFlags::NO_EXECUTE;

                    // Publish only a top-down prefix. A fatal partial mapping can
                    // therefore lower the committed floor by exactly k pages; it
                    // never leaves a mapped island below an unmapped hole.
                    for page_index in 0..pages_to_map {
                        let vaddr =
                            VirtAddr::new((old_floor - (page_index + 1) * PAGE_SIZE) as u64);
                        let page = Page::containing_address(vaddr);
                        if manager.translate_addr(vaddr).is_some() {
                            outcome.error = Some(SyscallError::EINVAL);
                            break;
                        }
                        let Some(frame) = frame_alloc.allocate_data_frame() else {
                            outcome.error = Some(SyscallError::ENOMEM);
                            outcome.exhausted_physical = true;
                            break;
                        };

                        // The direct map is required under SMAP and makes zero-before-
                        // publication explicit to both the compiler and x86 hardware.
                        let direct = mm::phys_to_virt(frame.start_address());
                        core::ptr::write_bytes(direct.as_mut_ptr::<u8>(), 0, PAGE_SIZE);
                        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);

                        if manager
                            .map_page(page, frame, flags, &mut frame_alloc)
                            .is_err()
                        {
                            frame_alloc.deallocate_frame(frame);
                            outcome.error = frame_alloc.take_error().or(Some(SyscallError::ENOMEM));
                            outcome.exhausted_physical |= frame_alloc.exhausted_physical;
                            break;
                        }
                        outcome.mapped_data_pages += 1;
                    }
                    outcome.charged_pt_pages = frame_alloc.charged_pt_pages();
                    outcome.exhausted_physical |= frame_alloc.exhausted_physical;
                    if outcome.error.is_none() {
                        outcome.error = frame_alloc.take_error();
                    }
                    outcome
                },
            )
        })
    };

    let mut outcome = match mapped {
        Some(Some(outcome)) => outcome,
        Some(None) | None => {
            mm.stack_grow_in_progress = false;
            return Err(map_err(SyscallError::EAGAIN));
        }
    };

    let data_bytes = (outcome.mapped_data_pages as u64) * PAGE_SIZE as u64;
    let pt_bytes = (outcome.charged_pt_pages as u64) * PAGE_SIZE as u64;
    if data_bytes == 0 && pt_bytes == 0 {
        mm.stack_grow_in_progress = false;
        return Err((
            outcome.error.unwrap_or(SyscallError::EIO),
            outcome.exhausted_physical,
        ));
    }

    // Return the unused DATA suffix. If the exact release invariant itself is
    // broken, retain and ledger the full DATA reservation (safe over-accounting)
    // and force the fatal path instead of creating an unowned cgroup charge.
    let unused_data = (grow_size as u64).saturating_sub(data_bytes);
    let committed_data = if charge.refund(unused_data).is_ok() {
        data_bytes
    } else {
        outcome.error = Some(SyscallError::EIO);
        outcome.exhausted_physical = false;
        grow_size as u64
    };
    let committed_floor = old_floor - outcome.mapped_data_pages * PAGE_SIZE;
    mm.commit_fault_stack_grow(committed_data, pt_bytes, committed_floor);
    debug_assert_eq!(
        charge.charged_bytes(),
        committed_data.saturating_add(pt_bytes),
        "fault receipt and MmState commit must transfer the same byte total"
    );
    charge.commit();

    match outcome.error {
        Some(error) => Err((error, outcome.exhausted_physical)),
        None if outcome.mapped_data_pages == pages_to_map => Ok(()),
        None => Err((SyscallError::EIO, false)),
    }
}

/// Expand a `MAP_GROWSDOWN` private-anonymous VMA downward to cover a
/// not-present user page fault at `fault_addr` (#471).
///
/// Runs strictly under the `#PF` try-only, allocation-free contract (no
/// blocking locks, no heap allocations/frees, no slab reclaim): validates
/// `RLIMIT_STACK`, `RLIMIT_AS` via `may_expand_as`, 1-page guard gap,
/// lock-free overcommit admission, pre-reserved PT capacity, and try-only
/// cgroup hard charge before extending the lazy-anon VMA and marking the
/// `VmaLockTable` dirty so instruction retry faults the page in cleanly.
#[inline(never)]
fn try_demand_grow_growsdown_vma(
    proc: &crate::process::Process,
    fault_addr: usize,
) -> Result<(), (SyscallError, bool)> {
    use cgroup::{FaultChargeError, FaultMemoryCharge};

    let map_err = |err: SyscallError| (err, false);
    let fault_page_base = fault_addr & !(PAGE_SIZE - 1);
    if fault_page_base < crate::usercopy::MMAP_MIN_ADDR.saturating_add(PAGE_SIZE) {
        return Err(map_err(SyscallError::EINVAL));
    }

    let cgroup_id = proc.cgroup_id;
    let rlim_stack = proc
        .try_effective_rlimit(crate::process::RLIMIT_STACK)
        .ok_or_else(|| map_err(SyscallError::EAGAIN))?
        .rlim_cur;
    let rlim_as = proc
        .try_effective_rlimit(crate::process::RLIMIT_AS)
        .ok_or_else(|| map_err(SyscallError::EAGAIN))?
        .rlim_cur;
    let mm_arc = Arc::clone(&proc.mm);
    let mut mm = mm_arc
        .try_lock_mut_for_fault()
        .ok_or_else(|| map_err(SyscallError::EAGAIN))?;

    if mm.fork_in_progress || mm.stack_grow_in_progress || mm.swap_out_in_progress {
        return Err(map_err(SyscallError::EAGAIN));
    }
    if mm.madv_flags.is_empty() {
        return Err(map_err(SyscallError::EINVAL));
    }

    // Locate the first VMA strictly above `fault_page_base`.
    let Some((&vma_base, &vma_entry)) = mm
        .mmap_regions
        .range(fault_page_base.saturating_add(PAGE_SIZE)..)
        .next()
    else {
        return Err(map_err(SyscallError::EINVAL));
    };
    if vma_entry.has_transient() {
        return Err(map_err(SyscallError::EAGAIN));
    }
    if vma_entry.is_shared()
        || vma_entry.is_file()
        || vma_entry.is_prot_none()
        || (mm.query_madv_flags(vma_base) & crate::process::VMA_FLAG_GROWSDOWN) == 0
    {
        return Err(map_err(SyscallError::EINVAL));
    }

    let vma_len = mmap_region_len(vma_entry);
    let vma_end = vma_base
        .checked_add(vma_len)
        .ok_or_else(|| map_err(SyscallError::ENOMEM))?;
    let grow_bytes = vma_base.saturating_sub(fault_page_base);
    if grow_bytes == 0 {
        return Err(map_err(SyscallError::EINVAL));
    }
    let new_total_len = vma_end.saturating_sub(fault_page_base);
    if rlim_stack != crate::process::RLIM_INFINITY && (new_total_len as u64) > rlim_stack {
        return Err(map_err(SyscallError::ENOMEM));
    }
    if !may_expand_as_with_limit(&mm, rlim_as, grow_bytes as u64, 0) {
        return Err(map_err(SyscallError::ENOMEM));
    }

    // Enforce a 1-page guard gap below `fault_page_base` and verify the new
    // span `[fault_page_base - PAGE_SIZE, vma_base)` is completely unoccupied
    // (no ELF, brk, reserved window, or adjacent VMA collision).
    let guard_base = fault_page_base - PAGE_SIZE;
    let guard_span = grow_bytes
        .checked_add(PAGE_SIZE)
        .ok_or_else(|| map_err(SyscallError::ENOMEM))?;
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    let brk_hi = page_align_up(mm.brk);
    if guard_base < crate::usercopy::MMAP_MIN_ADDR
        || vma_base > MMAP_USER_SPACE_MAX
        || (guard_base < win_end && vma_base > win_start)
        || mm.has_elf_segment_overlap(guard_base, vma_base)
        || mm
            .has_vma_overlap_checked(guard_base, vma_base)
            .unwrap_or(true)
        || (mm.brk_grow_resv_lo < mm.brk_grow_resv_hi
            && guard_base < mm.brk_grow_resv_hi
            && vma_base > mm.brk_grow_resv_lo)
        || (brk_hi > mm.brk_start && guard_base < brk_hi && vma_base > mm.brk_start)
    {
        return Err(map_err(SyscallError::ENOMEM));
    }
    #[cfg(not(feature = "host_harness"))]
    if mm::page_table::first_occupied_user_page(guard_base as u64, guard_span as u64).is_some() {
        return Err(map_err(SyscallError::ENOMEM));
    }
    #[cfg(feature = "host_harness")]
    let _ = guard_span;

    // Never coalesce into an `MLOCKED` VMA (would bypass `RLIMIT_MEMLOCK` and
    // underflow `locked_vm_bytes` on subsequent `munmap`).
    let coalesce = vma_entry.is_lazy_anon() && !vma_entry.is_mlocked();
    if !coalesce
        && (mm.mmap_regions.len() >= runtime_max_map_count()
            || mm.mmap_regions.len() >= mm.mmap_regions.capacity())
    {
        return Err(map_err(SyscallError::ENOMEM));
    }

    let grow_pages = grow_bytes / PAGE_SIZE;
    if let Err(reclaimable) = admit_lazy_anon_overcommit_nonblocking(grow_pages) {
        return Err((SyscallError::ENOMEM, reclaimable));
    }

    let new_pt_region = if coalesce {
        (fault_page_base, new_total_len)
    } else {
        (fault_page_base, grow_bytes)
    };
    if !mm
        .has_shared_fault_pt_capacity_for_growth(
            coalesce.then_some((vma_base, vma_len)),
            new_pt_region,
        )
        .unwrap_or(false)
    {
        return Err(map_err(SyscallError::ENOMEM));
    }

    let charge = match FaultMemoryCharge::try_new(cgroup_id, grow_bytes as u64) {
        Ok(receipt) => receipt,
        Err(error) => {
            return Err(map_err(match error {
                FaultChargeError::Contended => SyscallError::EAGAIN,
                FaultChargeError::NotFound => SyscallError::ESRCH,
                FaultChargeError::Invalid => SyscallError::EINVAL,
                FaultChargeError::LimitExceeded
                | FaultChargeError::Overflow
                | FaultChargeError::Invariant => SyscallError::ENOMEM,
            }));
        }
    };

    let prot_bits = vma_entry.flags()
        & (MMAP_REGION_FLAG_PROT_READ | MMAP_REGION_FLAG_PROT_WRITE | MMAP_REGION_FLAG_PROT_EXEC);
    if coalesce {
        let expanded_entry = MmapEntry::from_len_flags(new_total_len, vma_entry.flags());
        debug_validate_mmap_entry(expanded_entry);
        let removed = mm.mmap_regions.remove_retaining_capacity(&vma_base);
        debug_assert!(removed.is_some());
        if mm
            .mmap_regions
            .insert_unique_reserved(fault_page_base, expanded_entry)
            .is_err()
        {
            let _ = mm.mmap_regions.insert_unique_reserved(vma_base, vma_entry);
            return Err(map_err(SyscallError::ENOMEM));
        }
    } else {
        let new_entry = MmapEntry::from_len_flags(
            grow_bytes,
            prot_bits | MMAP_REGION_FLAG_LAZY_ANON | MMAP_REGION_FLAG_UNFAULTED,
        );
        debug_validate_mmap_entry(new_entry);
        if mm
            .mmap_regions
            .insert_unique_reserved(fault_page_base, new_entry)
            .is_err()
        {
            return Err(map_err(SyscallError::ENOMEM));
        }
    }

    if mm
        .extend_madv_flags_down_in_place(
            vma_base,
            fault_page_base,
            crate::process::VMA_FLAG_GROWSDOWN,
        )
        .is_err()
    {
        let _ = mm.mmap_regions.remove_retaining_capacity(&fault_page_base);
        if coalesce {
            let _ = mm.mmap_regions.insert_unique_reserved(vma_base, vma_entry);
        }
        return Err(map_err(SyscallError::ENOMEM));
    }
    if coalesce {
        mm.note_lazy_anon_removed(vma_base, vma_len);
        mm.note_lazy_anon_inserted(fault_page_base, new_total_len);
    } else {
        mm.note_lazy_anon_inserted(fault_page_base, grow_bytes);
    }
    mm.mark_vma_dirty();
    mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(grow_bytes as u64);
    charge.commit();
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct FaultStackMapOutcome {
    pub(super) mapped_data_pages: usize,
    pub(super) charged_pt_pages: usize,
    pub(super) error: Option<SyscallError>,
    pub(super) exhausted_physical: bool,
}

impl FaultStackMapOutcome {
    pub(super) const fn new() -> Self {
        Self {
            mapped_data_pages: 0,
            charged_pt_pages: 0,
            error: None,
            exhausted_physical: false,
        }
    }
}

/// stack-only allocator used exclusively by synchronous #PF growth.
/// Every PT frame is hard-charged and zeroed before `map_to` may publish it.
pub(super) struct FaultStackFrameAllocator<'a, 'charge> {
    pub(super) inner: &'a mut mm::buddy_allocator::BuddyAllocator,
    pub(super) charge: &'charge mut cgroup::FaultMemoryCharge,
    pub(super) reserves: mm::buddy_allocator::ZoneReserves,
    pub(super) charged_pt_pages: usize,
    pub(super) max_pt_pages: usize,
    pub(super) error: Option<SyscallError>,
    pub(super) exhausted_physical: bool,
}

impl<'a, 'charge> FaultStackFrameAllocator<'a, 'charge> {
    pub(super) fn new(
        inner: &'a mut mm::buddy_allocator::BuddyAllocator,
        charge: &'charge mut cgroup::FaultMemoryCharge,
        max_pt_pages: usize,
        reserves: mm::buddy_allocator::ZoneReserves,
    ) -> Self {
        Self {
            inner,
            charge,
            reserves,
            charged_pt_pages: 0,
            max_pt_pages,
            error: None,
            exhausted_physical: false,
        }
    }

    pub(super) fn allocate_data_frame(&mut self) -> Option<x86_64::structures::paging::PhysFrame> {
        self.inner.alloc_pages_with_reserve(0, self.reserves.user)
    }

    pub(super) fn deallocate_frame(&mut self, frame: x86_64::structures::paging::PhysFrame) {
        self.inner.free_pages(frame, 0);
    }

    pub(super) fn charged_pt_pages(&self) -> usize {
        self.charged_pt_pages
    }

    pub(super) fn take_error(&mut self) -> Option<SyscallError> {
        self.error.take()
    }
}

unsafe impl x86_64::structures::paging::FrameAllocator<x86_64::structures::paging::Size4KiB>
    for FaultStackFrameAllocator<'_, '_>
{
    fn allocate_frame(&mut self) -> Option<x86_64::structures::paging::PhysFrame> {
        if self.charged_pt_pages == self.max_pt_pages {
            self.error = Some(SyscallError::ENOMEM);
            return None;
        }

        if self.charge.try_add(PAGE_SIZE as u64).is_err() {
            self.error = Some(SyscallError::ENOMEM);
            return None;
        }
        self.charged_pt_pages += 1;

        let Some(frame) = self.inner.alloc_pages_with_reserve(0, self.reserves.kernel) else {
            if self.charge.refund(PAGE_SIZE as u64).is_ok() {
                self.charged_pt_pages -= 1;
            } else {
                self.error = Some(SyscallError::EIO);
                return None;
            }
            self.exhausted_physical = true;
            self.error = Some(SyscallError::ENOMEM);
            return None;
        };

        // x86_64's mapper links the returned parent before its own zero pass.
        // Pre-zeroing closes that transient page-table exposure.
        let direct = mm::phys_to_virt(frame.start_address());
        unsafe { core::ptr::write_bytes(direct.as_mut_ptr::<u8>(), 0, PAGE_SIZE) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);
        Some(frame)
    }
}

/// Pre-grow helper for Ring-0 user-stack writers
///
/// Ensures that [target_va, stack_floor_committed) is fully mapped before a
/// Ring-0 write (sigframe, initial stack, IRQ sigframe). If the target falls
/// in the lazy region, triggers demand-grow.
///
/// # Arguments
///
/// * `pid` - Target process
/// * `target_va` - Lowest VA that will be written
///
/// # Returns
///
/// Ok(()) if region is backed, Err if grow fails
pub(super) fn ensure_stack_backed(
    pid: crate::process::ProcessId,
    target_va: usize,
) -> Result<(), SyscallError> {
    let process_arc = match crate::process::get_process(pid) {
        Some(p) => p,
        None => return Err(SyscallError::ESRCH),
    };

    let proc = process_arc.lock();
    let mm = proc.mm.lock();
    let floor = mm.stack_floor_committed;
    drop(mm);
    drop(proc);

    // If target is at or above floor, already backed
    if target_va >= floor {
        return Ok(());
    }

    // Need to grow: page-align-down target
    let new_floor = target_va & !(PAGE_SIZE - 1);

    // Use the process-context try_grow_user_stack
    try_grow_user_stack(&process_arc, new_floor)
}

pub fn try_grow_user_stack(
    process: &crate::process::ProcessArc,
    new_floor: usize,
) -> Result<(), SyscallError> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame, Size4KiB};
    use x86_64::VirtAddr;

    // ── Phase 0: validate + acquire the reservation under the entry Process lock ──
    let proc = process.lock();
    // Codex SLICE-4 review (current-task-only contract): the page-table work below runs
    // through with_current_manager, which mutates the RUNNING CPU's CR3 — so a caller
    // passing a NON-current process would map pages into the WRONG address space while
    // charging THIS process's cgroup (a confused deputy). SLICE 5's #PF arm always passes
    // the faulting (current) task; this HARD guard kills the class for any future caller
    // (mirrors the exec_from_bytes current-task assertion, but fail-closed in release too).
    if current_pid() != Some(proc.pid) {
        return Err(SyscallError::EINVAL);
    }
    let cgroup_id = proc.cgroup_id;
    let mm_arc = Arc::clone(&proc.mm);
    let rlim_cur = proc.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur;

    let (old_floor, grow_size, mut grow_resv) = {
        let mut mm = mm_arc.lock();
        let old_floor = mm.stack_floor_committed;
        // Sentinel: no user image installed yet (MmState::new) — nothing to grow.
        if old_floor == 0 {
            return Err(SyscallError::EINVAL);
        }
        // Must descend (grow is downward) to a page boundary strictly below the floor.
        if new_floor >= old_floor || (new_floor & (PAGE_SIZE - 1)) != 0 {
            return Err(SyscallError::EINVAL);
        }
        // Bound by RLIMIT_STACK clamped to the architectural window (the load-bearing
        // min() lives in stack_grow_floor). A request past the limit is ENOMEM (Linux
        // delivers SIGSEGV for an over-limit auto-grow; the primitive's caller — SLICE 5
        // — maps ENOMEM to the fatal fault).
        let grow_floor = crate::elf_loader::stack_grow_floor_from(mm.stack_top, rlim_cur);
        if new_floor < grow_floor {
            return Err(SyscallError::ENOMEM);
        }
        // A sibling grow on this shared MmState is mid-flight — fail-closed EAGAIN
        // (mirror brk_in_progress; the caller retries). brk_in_progress / a mid-flight
        // brk does not block a stack grow and vice-versa: they touch disjoint VA ranges
        // and DISJOINT charge lanes (brk_pending_growth vs stack_grow_pending_bytes), so
        // a single shared MmState can have at most one of each in flight without aliasing.
        if mm.fork_in_progress || mm.stack_grow_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        mm.stack_grow_in_progress = true;
        (
            old_floor,
            old_floor - new_floor,
            StackGrowReservation {
                mm: Arc::clone(&mm_arc),
                armed: true,
            },
        )
    };

    // ── Phase 1: HARD-charge the grow DATA to the snapshot cgroup ──
    // try_charge_memory enforces memory.max (rejects → ENOMEM). cgroup_id is the value
    // snapshotted while holding `proc`; the commit re-reads proc.cgroup_id for the PT
    // charge, and the DATA (tracked below in stack_grow_pending_bytes) telescopes via a
    // migration's compute-transfer if one races (the sys_cgroup_attach EAGAIN gate makes
    // the syscall path mutually exclusive; the cgroupfs path relies on the pending lane).
    if cgroup::try_charge_memory(cgroup_id, grow_size as u64).is_err() {
        return Err(SyscallError::ENOMEM); // grow_resv Drop clears stack_grow_in_progress
    }
    // Record the in-flight DATA so compute_cgroup_charged_bytes counts it while the
    // Process lock is dropped for PT work (mirror brk_pending_growth, R144-1; saturating
    // for a defensively-concurrent CLONE_VM sibling, though the reservation serializes).
    {
        let mut mm = mm_arc.lock();
        mm.stack_grow_pending_bytes = mm.stack_grow_pending_bytes.saturating_add(grow_size as u64);
    }

    // Release the Process lock for the irreversible page-table work (lock order:
    // MmState/PT/frame-allocator locks sit BELOW Process; holding Process across them
    // would invert the established order — the brk-grow contract).
    drop(proc);

    // ── Phase 2: map [new_floor, old_floor) — zeroed USER|WRITABLE|NX pages ──
    // RecordingFrameAllocator: DATA frames via allocate_data_frame (UNrecorded — stack
    // data is not page-table kmem); intermediate PT/PD frames via the trait allocate_frame
    // (recorded by identity for record_pt_charge). Bounded 256-page IF=0 holds keep
    // TLB shootdown latency low even for multi-MiB stack grows.
    let map_result: Result<Vec<PhysFrame<Size4KiB>>, FailedPopulate> = (|| {
        const STACK_GROW_CHUNK_PAGES: usize = 256;
        let total_pages = grow_size / PAGE_SIZE;
        let mut frame_alloc = RecordingFrameAllocator::new();
        let flags = PageTableFlags::PRESENT
            | PageTableFlags::WRITABLE
            | PageTableFlags::USER_ACCESSIBLE
            | PageTableFlags::NO_EXECUTE;
        let mut mapped_pages: Vec<Page<Size4KiB>> = Vec::new();
        if mapped_pages.try_reserve(total_pages).is_err() {
            return Err(stack_grow_failure(
                crate::populate::PopulateStage::MapPage,
                Vec::new(),
                &mut frame_alloc,
            ));
        }

        let rollback_chunked = |frame_alloc: &mut RecordingFrameAllocator,
                                mapped_pages: &[Page<Size4KiB>],
                                scratch: &mut [Option<PhysFrame<Size4KiB>>;
                                         STACK_GROW_CHUNK_PAGES]|
         -> Vec<PhysFrame<Size4KiB>> {
            let mut idx = mapped_pages.len();
            while idx > 0 {
                let chunk = core::cmp::min(idx, STACK_GROW_CHUNK_PAGES);
                let start = idx - chunk;
                let mut unmapped_len = 0usize;
                unsafe {
                    with_current_manager(VirtAddr::new(0), |manager| {
                        for &rollback_page in mapped_pages[start..idx].iter().rev() {
                            if let Ok(freed_frame) = manager.unmap_page(rollback_page) {
                                scratch[unmapped_len] = Some(freed_frame);
                                unmapped_len += 1;
                            }
                        }
                    });
                }
                if unmapped_len > 0 {
                    mm::flush_current_as_range(VirtAddr::new(new_floor as u64), grow_size);
                    for slot in &mut scratch[..unmapped_len] {
                        if let Some(frame) = slot.take() {
                            frame_alloc.deallocate_frame(frame);
                        }
                    }
                }
                idx = start;
            }
            let mut tables: Vec<PhysFrame<Size4KiB>> = Vec::new();
            let _ = tables.try_reserve(grow_size / 0x20_0000 + 2);
            unsafe {
                with_current_manager(VirtAddr::new(0), |manager| {
                    manager.prune_empty_tables_in_range(
                        VirtAddr::new(new_floor as u64),
                        grow_size,
                        &mut tables,
                    );
                });
            }
            tables
        };

        let mut chunk_frames: [Option<PhysFrame<Size4KiB>>; STACK_GROW_CHUNK_PAGES] =
            [None; STACK_GROW_CHUNK_PAGES];
        for chunk_start in (0..total_pages).step_by(STACK_GROW_CHUNK_PAGES) {
            let chunk_pages = core::cmp::min(STACK_GROW_CHUNK_PAGES, total_pages - chunk_start);
            // Allocate pre-zeroed DATA frames outside IF=0 / PT_LOCK.
            for slot in &mut chunk_frames[..chunk_pages] {
                match frame_alloc.allocate_data_frame() {
                    Some(f) => *slot = Some(f),
                    None => {
                        for leftover in &mut chunk_frames[..chunk_pages] {
                            if let Some(f) = leftover.take() {
                                frame_alloc.deallocate_frame(f);
                            }
                        }
                        let pruned =
                            rollback_chunked(&mut frame_alloc, &mapped_pages, &mut chunk_frames);
                        return Err(stack_grow_failure(
                            crate::populate::PopulateStage::DataFrame,
                            pruned,
                            &mut frame_alloc,
                        ));
                    }
                }
            }

            // Issue #109 §1.3 (Invariant S2): `allocate_data_frame()` ->
            // `mm::buddy_allocator::alloc_physical_pages(1)` guarantees
            // a 4 KiB pre-zeroed frame before it can be mapped.
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);

            let chunk_ok = unsafe {
                with_current_manager(VirtAddr::new(0), |manager| -> Result<(), ()> {
                    for j in 0..chunk_pages {
                        let vaddr =
                            VirtAddr::new((new_floor + (chunk_start + j) * PAGE_SIZE) as u64);
                        let page = Page::containing_address(vaddr);

                        // Defensive skip (the lazy window should be unmapped); mirrors brk.
                        if manager.translate_addr(vaddr).is_some() {
                            continue;
                        }

                        let frame = chunk_frames[j].take().unwrap();
                        if manager
                            .map_page(page, frame, flags, &mut frame_alloc)
                            .is_err()
                        {
                            chunk_frames[j] = Some(frame);
                            return Err(());
                        }
                        mapped_pages.push(page);
                    }
                    Ok(())
                })
            };

            // Free any unused frames (skipped already-mapped pages or failed map_page) with IF=1.
            for leftover in &mut chunk_frames[..chunk_pages] {
                if let Some(f) = leftover.take() {
                    frame_alloc.deallocate_frame(f);
                }
            }

            if chunk_ok.is_err() {
                let pruned = rollback_chunked(&mut frame_alloc, &mapped_pages, &mut chunk_frames);
                return Err(stack_grow_failure(
                    crate::populate::PopulateStage::MapPage,
                    pruned,
                    &mut frame_alloc,
                ));
            }
        }

        // Yield the recorded PT-frame identities for the Step-3 charge fold.
        Ok(frame_alloc.take_pt_frames())
    })();

    // ── Phase 3: commit or roll back the cgroup accounting ──
    let pt_frames = match map_result {
        Err(failed) => {
            // Roll back the DATA charge + the pending lane. Clear pending FIRST (so a
            // concurrent migration cannot transfer a charge about to be rolled back),
            // then uncharge the CURRENT cgroup_id (migration may have re-homed it during
            // the lock-drop) — mirror brk's rollback. The PT work already freed its own
            // DATA leaves; LEAD-ROLLBACK-PRUNE-LEDGER-1: the tables it pruned are settled
            // here (one may be another mapping's ledgered table) and freed after.
            let rollback_cgroup_id = {
                let proc = process.lock();
                let mut mm = mm_arc.lock();
                mm.stack_grow_pending_bytes =
                    mm.stack_grow_pending_bytes.saturating_sub(grow_size as u64);
                failed.settle(&mut mm, proc.cgroup_id);
                proc.cgroup_id
            };
            cgroup::uncharge_memory(rollback_cgroup_id, grow_size as u64);
            drop(failed);
            return Err(SyscallError::ENOMEM); // grow_resv Drop clears stack_grow_in_progress
        }
        Ok(frames) => frames,
    };
    let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);

    // Migration-atomic commit fold under Process -> MmState (canonical order). cgroup
    // migration snapshots compute_cgroup_charged_bytes — which sums stack_grow_pending_bytes
    // AND pt_charged_bytes — under the Process lock, so charging under mm-only
    // would race sys_cgroup_attach and strand the charge on a stale cgroup. `proc` (the
    // entry guard) was dropped before the lock-free PT work; re-acquire a fresh Process
    // lock — no self-deadlock (the PT work held no Process lock).
    {
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        // Defense-in-depth tripwire (DEAD under the reservation): stack_grow_in_progress
        // pins stack_floor_committed for the whole lock-dropped window — a sibling grow
        // EAGAINs, fork EAGAINs, sys_cgroup_attach EAGAINs, exec rejects shared-VM and
        // cannot run concurrently single-threaded. If it somehow moved we STILL COMMIT
        // (NOT uncharge): the pages ARE mapped and the DATA IS charged, so committing keeps
        // memory_current consistent with the live frames — the conservative, never-
        // under-count direction (Codex SLICE-4 review: an uncharge-but-leave-mapped arm was
        // an UNDER-count / memory.max bypass, the WRONG direction). Only the watermark could
        // be stale, and it is consumed solely by this primitive. Mirrors brk's mm.brk==old_brk
        // tripwire but resolves to a balanced commit rather than a stale-DATA uncharge.
        debug_assert!(
            mm.stack_floor_committed == old_floor,
            "stack floor moved under reservation — impossible (stack_grow_in_progress pins it)"
        );
        // FA-04 commit: move the DATA from the pending lane into elf_charged_bytes +
        // advance the watermark + clear the reservation (pure, unit-tested helper).
        mm.commit_stack_grow(grow_size as u64, new_floor);
        // SOFT/forced PT-frame kmem charge (the count is knowable only after map_page ran
        // — IM-15), migration-atomic under this hold. record_pt_charge does the per-AS
        // frame-identity ledger insert + INVARIANT-I' bookkeeping (OOM-fallback to
        // pt_inherited_bytes). charge_memory_forced takes only CGROUP_REGISTRY + atomics
        // (never Process/MmState), so this is deadlock-free under the held locks.
        if pt_bytes > 0 {
            cgroup::charge_memory_forced(proc.cgroup_id, pt_bytes);
            mm.record_pt_charge(&pt_frames);
        }
        grow_resv.armed = false;
    }

    Ok(())
}

/// A frame-allocator shim that RECORDS THE IDENTITY of every intermediate
/// PT/PD/PDPT frame `map_to`/`map_page` pulls via `create_next_table`, so the
/// per-AS provenance ledger (`MmState.pt_charged_frames`) can later uncharge a
/// reclaimed page-table frame IFF the AS charged it (defeating the cross-origin
/// `memory.max` bypass).
///
/// Hoisted from a `sys_mmap`-local definition so every EAGER PT-building syscall
/// path (mmap; mprotect Path-A; later brk/exec) shares ONE audited shim. The
/// DATA/PT split is by CALL PATH, not a counter: the explicit per-page DATA frame
/// the caller pulls goes through the INHERENT `allocate_data_frame` (never
/// recorded — it is not page-table memory); the PT/PD/PDPT frames `map_to` pulls
/// go through the TRAIT `allocate_frame` (recorded by physical address). `map_to`
/// allocates an intermediate frame ONLY for an `is_unused()` level (the
/// `create_next_table` guard), so `pt_frames` is EXACTLY the newly-built
/// page-table frames — frame identity, not a fungible count. The trait body
/// RESERVES the ledger slot BEFORE pulling from the buddy: on `try_reserve`
/// failure it returns None WITHOUT allocating, so `map_to` fails and the caller's
/// existing rollback fires — there is never an unrecorded LIVE PT frame
/// (fail-closed). `deallocate_frame` never touches `pt_frames` (rollback frees
/// must not perturb the recorded set; `pt_frames` is consumed only on the Ok
/// path). Both allocate bodies delegate to `self.inner` (never
/// `Self::allocate_frame`) to avoid inherent/trait recursion. `inner` is spelled
/// fully-qualified `mm::memory::FrameAllocator` so it cannot silently resolve to
/// a different ambient type after the hoist.
pub(crate) struct RecordingFrameAllocator {
    pub(super) inner: mm::memory::FrameAllocator,
    pub(super) pt_frames: vec::Vec<x86_64::structures::paging::PhysFrame>,
}
impl RecordingFrameAllocator {
    /// Construct over a fresh buddy frame allocator with an empty PT-frame record.
    pub(crate) fn new() -> Self {
        Self {
            inner: mm::memory::FrameAllocator::new(),
            pt_frames: vec::Vec::new(),
        }
    }
    /// Explicit DATA-frame allocation (per-page in a map loop): NOT recorded —
    /// data frames are not page-table kmem and must not enter the ledger.
    /// pub(crate) so the ELF loader (a sibling module) can pull DATA
    /// frames through the SAME audited shim and keep the DATA/PT split intact.
    pub(crate) fn allocate_data_frame(&mut self) -> Option<x86_64::structures::paging::PhysFrame> {
        self.inner.allocate_frame()
    }
    /// pub(crate) so the ELF loader's map-fail rollback can free a DATA
    /// frame through the shim (never perturbs the recorded `pt_frames`).
    pub(crate) fn deallocate_frame(&mut self, frame: x86_64::structures::paging::PhysFrame) {
        self.inner.deallocate_frame(frame);
    }
    /// Consume the recorder and return the recorded PT/PD/PDPT frame
    /// identities. A cross-module accessor (the `pt_frames` field stays private) so the
    /// ELF loader can fold the recorded frames into ElfLoadResult without touching the
    /// field directly. Call ONLY on the Ok path — every helper frees its own DATA frames
    /// on error and, on exec failure, the whole new AS (incl. these tables) is torn down
    /// by free_address_space, so the dropped recorder leaks nothing.
    pub(crate) fn take_pt_frames(self) -> vec::Vec<x86_64::structures::paging::PhysFrame> {
        self.pt_frames
    }
}
unsafe impl x86_64::structures::paging::FrameAllocator<x86_64::structures::paging::Size4KiB>
    for RecordingFrameAllocator
{
    fn allocate_frame(
        &mut self,
    ) -> Option<x86_64::structures::paging::PhysFrame<x86_64::structures::paging::Size4KiB>> {
        // Reserve the ledger slot BEFORE pulling a frame from the buddy. On OOM
        // return None without allocating: `map_to` then fails and the caller's
        // existing rollback runs — no unrecorded live PT frame can exist (fail-closed).
        if self.pt_frames.try_reserve(1).is_err() {
            return None;
        }
        let f = self.inner.allocate_frame();
        if let Some(frame) = f {
            self.pt_frames.push(frame); // cannot fail: capacity reserved above
        }
        f
    }
}

/// Regression guard for the LOAD-BEARING DATA/PT split in
/// `RecordingFrameAllocator`. The inherent `allocate_data_frame` must NOT record (heap /
/// ELF-segment / stack DATA pages are not page-table kmem), while the trait
/// `allocate_frame` (the path `map_page` pulls for intermediate tables) MUST record by
/// frame identity. A mis-wire routing a DATA pull through the trait would record every
/// data page as a PT frame (~512x over-charge + a corrupt ledger whose data-frame keys a
/// later `pt_ledger_reconcile` would debit as PT). This guards the brk-grow / exec
/// DATA/PT swap — the single most error-prone seam of M2-1 SLICE-4. Lives in `syscall.rs`
/// because it touches the module-private `allocate_data_frame` / `pt_frames`.
pub fn run_recording_frame_allocator_split_self_test() {
    let mut fa = RecordingFrameAllocator::new();
    // DATA frame via the inherent method: must NOT be recorded.
    let d = fa
        .allocate_data_frame()
        .expect("buddy frame for DATA self-test");
    assert_eq!(
        fa.pt_frames.len(),
        0,
        "DATA frame must NOT enter the PT ledger"
    );
    // PT frame via the trait method `map_page` uses: must be recorded by identity.
    let p = <RecordingFrameAllocator as x86_64::structures::paging::FrameAllocator<
        x86_64::structures::paging::Size4KiB,
    >>::allocate_frame(&mut fa)
    .expect("buddy frame for PT self-test");
    assert_eq!(
        fa.pt_frames.len(),
        1,
        "trait allocate_frame MUST record the PT frame"
    );
    assert_eq!(
        fa.pt_frames[0], p,
        "recorded PT frame identity must match the allocation"
    );
    // Cleanup: return both frames to the buddy (deallocate_frame never perturbs pt_frames).
    fa.deallocate_frame(d);
    fa.deallocate_frame(p);
}

/// Populations of at least this many pages print one summary line
/// in `syscall_test` builds; the ring3-mm oracle reads it.
#[cfg(feature = "syscall_test")]
pub(super) const POPULATE_REPORT_PAGES: usize = 16384;

/// test knob: once armed, the next population of exactly this many
/// pages fails the data-frame allocation of its last page. That allocation
/// stages the last, three-page chunk, so the guest drives a rollback of the
/// 16384 pages mapped by the 256 chunks before it.
#[cfg(feature = "syscall_test")]
pub const POPULATE_FAULT_PROBE_PAGES: usize = 16384 + 3;

#[cfg(feature = "syscall_test")]
pub(super) static POPULATE_FAULT_PROBE_ARMED: AtomicBool = AtomicBool::new(false);

/// test knob: once armed, the first population of
/// [`POPULATE_FAULT_PROBE_PAGES`] pages after the fault probe fired stages no
/// spare page tables, so every table it needs goes through `map_hold`'s
/// starvation path.
#[cfg(feature = "syscall_test")]
pub(super) static POPULATE_STARVE_PROBE_ARMED: AtomicBool = AtomicBool::new(false);

/// Arm the one-shot population fault and starvation probes (`syscall_test`
/// builds only).
#[cfg(feature = "syscall_test")]
pub fn arm_populate_fault_probe() {
    POPULATE_FAULT_PROBE_ARMED.store(true, AtomicOrdering::Release);
    POPULATE_STARVE_PROBE_ARMED.store(true, AtomicOrdering::Release);
}

/// page-table frames staged for one chunk. Its 64 pages cross at
/// most one 2 MiB, one 1 GiB and one 512 GiB boundary, so `map_page` builds at
/// most two new PTs, two PDs and two PDPTs for it.
pub(super) const POPULATE_TABLE_POOL: usize = 6;

/// Room for the tables a rollback over `pages` pages can prune: one
/// PT per 2 MiB and one PD per 1 GiB, plus the edges. A short reserve only
/// makes `prune_empty_tables_in_range` grow the list under the lock.
pub(super) fn populate_prune_reserve(pages: usize) -> usize {
    pages / 512 + pages / (512 * 512) + 4
}

/// The syscall errno of a failed population.
pub(super) fn populate_errno(error: crate::populate::PopulateError) -> SyscallError {
    match error {
        crate::populate::PopulateError::NoMemory(_) => SyscallError::ENOMEM,
        crate::populate::PopulateError::Interrupted => SyscallError::EINTR,
    }
}

/// The kernel backend of [`crate::populate::populate`] for one
/// private, eagerly backed user range (`brk` grow, private `mmap`, `mprotect`
/// Path A, the `mremap` grow tail).
///
/// Every frame the population needs comes from the buddy with no lock held:
/// data frames are allocated and zeroed outside the hold, and the page-table
/// frames a chunk can need are staged before it (`tables`), so the allocator's
/// OOM handling never runs under `PT_LOCK`. Spare table frames are staged
/// without it; only a table a chunk actually needs is allocated with it. Every
/// hold is one
/// `with_current_manager` over at most one chunk. The page-table frames
/// `map_page` takes are recorded by identity for the commit's charge and ledger
/// fold, as before, and the tables a rollback prunes are carried to the
/// caller's error arm ([`FailedPopulate`]) instead of being freed under the
/// lock. The caller's reservation keeps the range exclusive while the lock is
/// dropped between holds, and fork refuses every such reservation, so the data
/// frames stay private and are freed without a refcount transition.
pub(crate) struct EagerPopulator {
    pub(super) process: crate::process::ProcessArc,
    pub(super) base: usize,
    pub(super) pages: usize,
    pub(super) flags: PageTableFlags,
    pub(super) recorder: RecordingFrameAllocator,
    pub(super) tables: [Option<x86_64::structures::paging::PhysFrame>; POPULATE_TABLE_POOL],
    pub(super) pruned: Vec<x86_64::structures::paging::PhysFrame>,
    #[cfg(feature = "syscall_test")]
    pub(super) site: &'static str,
    #[cfg(feature = "syscall_test")]
    pub(super) allocated: usize,
    #[cfg(feature = "syscall_test")]
    pub(super) fail_at: Option<usize>,
    /// The starvation probe: stage no spare page tables.
    #[cfg(feature = "syscall_test")]
    pub(super) starve_probe: bool,
    /// Holds that ended because a table was needed and none was staged.
    #[cfg(feature = "syscall_test")]
    pub(super) starved: usize,
    #[cfg(feature = "syscall_test")]
    pub(super) holds: usize,
    #[cfg(feature = "syscall_test")]
    pub(super) max_pages_per_hold: usize,
    /// Data frames allocated and not yet freed: every page on success, zero
    /// after a rollback.
    #[cfg(feature = "syscall_test")]
    pub(super) live: usize,
}

impl EagerPopulator {
    /// A population of `pages` pages at `base` with leaf `flags`, for the
    /// current task `process`. `site` names the syscall in test reports.
    pub(crate) fn new(
        site: &'static str,
        process: &crate::process::ProcessArc,
        base: usize,
        pages: usize,
        flags: PageTableFlags,
    ) -> Self {
        let mut pruned = Vec::new();
        if pages != 0 {
            let _ = pruned.try_reserve(populate_prune_reserve(pages));
        }
        // ST-K2-P2(d) adds a re-armable failure of an exact smaller size.
        #[cfg(feature = "syscall_test")]
        let fail_at = ((pages == POPULATE_FAULT_PROBE_PAGES
            && POPULATE_FAULT_PROBE_ARMED.swap(false, AtomicOrdering::AcqRel))
            || crate::fork::shared_fault_test::take_population_failure(pages))
        .then(|| pages - 1);
        Self {
            process: process.clone(),
            base,
            pages,
            flags,
            recorder: RecordingFrameAllocator::new(),
            tables: [None; POPULATE_TABLE_POOL],
            pruned,
            #[cfg(feature = "syscall_test")]
            site,
            #[cfg(feature = "syscall_test")]
            allocated: 0,
            #[cfg(feature = "syscall_test")]
            fail_at,
            #[cfg(feature = "syscall_test")]
            starve_probe: fail_at.is_none()
                && pages == POPULATE_FAULT_PROBE_PAGES
                && POPULATE_STARVE_PROBE_ARMED.swap(false, AtomicOrdering::AcqRel),
            #[cfg(feature = "syscall_test")]
            starved: 0,
            #[cfg(feature = "syscall_test")]
            holds: 0,
            #[cfg(feature = "syscall_test")]
            max_pages_per_hold: 0,
            #[cfg(feature = "syscall_test")]
            live: 0,
        }
    }

    /// Populate the whole range. `Ok` carries the recorded page-table frames
    /// for the commit; on `Err` nothing of the range is mapped any more.
    pub(crate) fn run(
        mut self,
    ) -> Result<Vec<x86_64::structures::paging::PhysFrame>, FailedPopulate> {
        match self.populate() {
            Ok(()) => Ok(self.into_commit()),
            Err(error) => Err(self.into_failure(error)),
        }
    }

    /// Populate the whole range, keeping the populator for a caller that maps
    /// more of the same operation in its own hold (mremap).
    pub(crate) fn populate(&mut self) -> Result<(), crate::populate::PopulateError> {
        let pages = self.pages;
        crate::populate::populate(self, pages)
    }

    /// Unmap the whole, fully populated range again in bounded holds.
    pub(crate) fn rollback_all(&mut self) {
        let pages = self.pages;
        crate::populate::rollback(self, pages);
    }

    /// The recorder and the pruned-table carrier, for a caller's own hold that
    /// maps or rolls back more of the same operation (mremap relocation).
    pub(crate) fn parts(
        &mut self,
    ) -> (
        &mut RecordingFrameAllocator,
        &mut Vec<x86_64::structures::paging::PhysFrame>,
    ) {
        (&mut self.recorder, &mut self.pruned)
    }

    /// The recorded page-table frames of a successful operation.
    pub(crate) fn into_commit(mut self) -> Vec<x86_64::structures::paging::PhysFrame> {
        #[cfg(feature = "syscall_test")]
        self.report("ok", 0, 0, self.live.abs_diff(self.pages));
        mem::take(&mut self.recorder.pt_frames)
    }

    /// Hand a rolled-back operation's tables to its caller's error arm.
    pub(crate) fn into_failure(mut self, error: crate::populate::PopulateError) -> FailedPopulate {
        let failed = FailedPopulate::new(
            error,
            mem::take(&mut self.pruned),
            mem::take(&mut self.recorder.pt_frames),
        );
        #[cfg(feature = "syscall_test")]
        self.report(
            match error {
                crate::populate::PopulateError::Interrupted => "eintr",
                crate::populate::PopulateError::NoMemory(_) => "enomem",
            },
            failed.pruned.len(),
            failed.survivors,
            self.live,
        );
        failed
    }

    /// Whether `map_hold` stages spare page tables before a hold.
    pub(super) fn stages_spares(&self) -> bool {
        #[cfg(feature = "syscall_test")]
        {
            !self.starve_probe
        }
        #[cfg(not(feature = "syscall_test"))]
        {
            true
        }
    }

    #[cfg(feature = "syscall_test")]
    pub(super) fn note_hold(&mut self, pages: usize) {
        self.holds += 1;
        self.max_pages_per_hold = self.max_pages_per_hold.max(pages);
    }

    #[cfg(feature = "syscall_test")]
    pub(super) fn report(&self, result: &str, pruned: usize, survivors: usize, leaked: usize) {
        if self.pages >= POPULATE_REPORT_PAGES {
            klog_always!(
                "R192-RES-2 populate site={} pages={} holds={} max_pages_per_hold={} result={} pruned={} survivors={} leaked={} starved={}",
                self.site,
                self.pages,
                self.holds,
                self.max_pages_per_hold,
                result,
                pruned,
                survivors,
                leaked,
                self.starved
            );
        }
    }
}

impl Drop for EagerPopulator {
    /// Return the staged page-table frames no chunk used; as a leak guard, also
    /// tables still carried when the populator is dropped without
    /// `into_failure`.
    fn drop(&mut self) {
        for frame in self.tables.iter_mut().filter_map(Option::take) {
            self.recorder.deallocate_frame(frame);
        }
        for frame in self.pruned.drain(..) {
            self.recorder.deallocate_frame(frame);
        }
    }
}

impl crate::populate::PopulateBackend for EagerPopulator {
    type Frame = x86_64::structures::paging::PhysFrame;

    fn free_pages(&mut self) -> Option<usize> {
        mm::buddy_allocator::get_allocator_stats().map(|stats| stats.free_pages)
    }

    fn reclaim_for_precheck(&mut self, pages: usize) -> bool {
        if mm::buddy_allocator::get_allocator_stats().is_some_and(|stats| pages > stats.total_pages)
        {
            return false;
        }
        let _ = mm::reclaim_slab_caches();
        true
    }

    fn fatal_signal_pending(&mut self) -> bool {
        // Every fatal source (SIGKILL or a fatal default action, exit_group,
        // the OOM killer, an exec drain) sets `pending_kill`. A plain load: the
        // syscall epilogue consumes the flag.
        self.process
            .lock()
            .pending_kill
            .load(AtomicOrdering::Acquire)
    }

    fn alloc_zeroed(&mut self) -> Option<Self::Frame> {
        #[cfg(feature = "syscall_test")]
        {
            if self.fail_at == Some(self.allocated) {
                // A re-armed failure may pause here first.
                crate::fork::shared_fault_test::before_population_failure();
                return None;
            }
            self.allocated += 1;
        }
        let frame = self.recorder.allocate_data_frame()?;
        #[cfg(feature = "syscall_test")]
        {
            self.live += 1;
        }
        // Issue #109 §1.3 (Invariant S2): `allocate_data_frame()` ->
        // `mm::buddy_allocator::alloc_physical_pages(1)` returns a frame that
        // was already scrubbed to all zeros on free or cold buddy refill, so
        // no second 4 KiB memset is needed before publishing to userspace.
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);
        Some(frame)
    }

    fn alloc_zeroed_batch(&mut self, out: &mut [Self::Frame]) -> usize {
        if out.is_empty() {
            return 0;
        }
        // Preserve exact per-frame fault injection ordering when a test probe
        // is armed.
        #[cfg(feature = "syscall_test")]
        if self.fail_at.is_some() {
            for (index, slot) in out.iter_mut().enumerate() {
                match self.alloc_zeroed() {
                    Some(frame) => *slot = frame,
                    None => return index,
                }
            }
            return out.len();
        }
        let filled = mm::buddy_allocator::alloc_physical_pages_batch(out);
        #[cfg(feature = "syscall_test")]
        {
            self.allocated += filled;
            self.live += filled;
        }
        // Issue #109 §1.3 (Invariant S2): all frames returned by the batch
        // allocator are already scrubbed to zero before publication.
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);
        filled
    }

    fn free_unmapped(&mut self, frame: Self::Frame) {
        #[cfg(feature = "syscall_test")]
        {
            self.live -= 1;
        }
        self.recorder.deallocate_frame(frame);
    }

    fn map_hold(&mut self, first: usize, frames: &[Self::Frame]) -> Result<(), usize> {
        use x86_64::structures::paging::Page;

        let start = self.base + first * PAGE_SIZE;
        let flags = self.flags;
        let use_batch = flags.contains(PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE)
            && !flags.contains(PageTableFlags::HUGE_PAGE);
        let mut done = 0;
        let failed = loop {
            // Stage spare page tables, and the record slots for them, before
            // the hold, so nothing inside it allocates. Spares come without the
            // buddy's OOM handling: most chunks need none, and reclaim (or a
            // kill) for a frame nobody uses would be worse than the old path.
            if self.stages_spares() {
                for slot in self.tables.iter_mut().filter(|slot| slot.is_none()) {
                    *slot = mm::buddy_allocator::try_with_allocator(|buddy| buddy.alloc_pages(0))
                        .flatten();
                }
            }
            let _ = self.recorder.pt_frames.try_reserve(POPULATE_TABLE_POOL);

            #[cfg(feature = "syscall_test")]
            self.note_hold(frames.len() - done);
            let mut tables = StagedTables::new(&mut self.tables, &mut self.recorder.pt_frames);
            let data = &mut self.recorder.inner;
            let pruned = &mut self.pruned;
            // SAFETY: the pages are this operation's reservation in the
            // current address space; the closure runs under PT_LOCK with
            // interrupts off.
            let outcome = unsafe {
                mm::page_table::with_current_manager(VirtAddr::new(0), |manager| {
                    if use_batch {
                        let staged = tables.pool.iter().flatten().count();
                        let start_page = Page::containing_address(VirtAddr::new(
                            (start + done * PAGE_SIZE) as u64,
                        ));
                        match manager.map_user_pages_no_flush(
                            start_page,
                            &frames[done..],
                            flags,
                            staged,
                            &mut tables,
                        ) {
                            Ok(()) => return MapHold::Done,
                            Err(mm::BatchMapUserError::Starved { mapped, shortfall }) => {
                                return MapHold::Starved(done + mapped, shortfall);
                            }
                            Err(mm::BatchMapUserError::Failed { mapped, .. }) => {
                                let index = done + mapped;
                                let freed = unmap_populated_pages(
                                    manager,
                                    data,
                                    start,
                                    index,
                                    index + 1,
                                    pruned,
                                );
                                return MapHold::Failed(index, freed);
                            }
                        }
                    }
                    for index in done..frames.len() {
                        let page = Page::containing_address(VirtAddr::new(
                            (start + index * PAGE_SIZE) as u64,
                        ));
                        // Never start a table chain the pool cannot finish:
                        // an empty table left linked while the lock is
                        // dropped could be pruned and freed by a sibling and
                        // then ledgered by our commit.
                        let staged = tables.pool.iter().flatten().count();
                        let missing = manager.missing_tables(page);
                        if missing > staged {
                            // Pages before `index` stay mapped; the
                            // reservation keeps them ours until we return.
                            return MapHold::Starved(index, missing - staged);
                        }
                        if manager
                            .map_page(page, frames[index], flags, &mut tables)
                            .is_err()
                        {
                            // Undo this chunk before the lock is released,
                            // pruning the failing page too: map_page may have
                            // built its tables.
                            let freed = unmap_populated_pages(
                                manager,
                                data,
                                start,
                                index,
                                index + 1,
                                pruned,
                            );
                            return MapHold::Failed(index, freed);
                        }
                    }
                    MapHold::Done
                })
            };
            match outcome {
                MapHold::Done => return Ok(()),
                MapHold::Failed(index, freed) => break (index, freed),
                MapHold::Starved(index, shortfall) => {
                    done = index;
                    #[cfg(feature = "syscall_test")]
                    {
                        self.starved += 1;
                    }
                    // The page needs tables that were not staged: take them
                    // with the buddy's OOM handling, still with no lock held,
                    // and map the rest of the chunk in another hold. A
                    // sibling may change the walk meanwhile; the next hold
                    // counts again, and the pool (6) covers any page (3).
                    let mut filled = 0;
                    for slot in self.tables.iter_mut().filter(|slot| slot.is_none()) {
                        if filled == shortfall {
                            break;
                        }
                        *slot = self.recorder.inner.allocate_frame();
                        if slot.is_none() {
                            break;
                        }
                        filled += 1;
                    }
                    if filled == shortfall {
                        continue;
                    }
                    #[cfg(feature = "syscall_test")]
                    self.note_hold(index);
                    let data = &mut self.recorder.inner;
                    let pruned = &mut self.pruned;
                    // SAFETY: as above; pages `..index` were mapped by this
                    // population.
                    let freed = unsafe {
                        mm::page_table::with_current_manager(VirtAddr::new(0), |manager| {
                            unmap_populated_pages(manager, data, start, index, index + 1, pruned)
                        })
                    };
                    break (index, freed);
                }
            }
        };
        let (index, _freed) = failed;
        #[cfg(feature = "syscall_test")]
        {
            self.live -= _freed;
        }
        Err(index)
    }

    fn unmap_hold(&mut self, first: usize, count: usize) {
        #[cfg(feature = "syscall_test")]
        self.note_hold(count);
        let start = self.base + first * PAGE_SIZE;
        let data = &mut self.recorder.inner;
        let pruned = &mut self.pruned;
        // SAFETY: as in `map_hold`; every page was mapped by this population.
        let _freed = unsafe {
            mm::page_table::with_current_manager(VirtAddr::new(0), |manager| {
                unmap_populated_pages(manager, data, start, count, count, pruned)
            })
        };
        #[cfg(feature = "syscall_test")]
        {
            self.live -= _freed;
        }
    }

    fn maybe_resched(&mut self) {
        crate::scheduler_hook::cond_resched();
    }
}

/// How one `map_hold` hold ended.
pub(super) enum MapHold {
    Done,
    /// `map_page` failed at this index and the chunk was rolled back; the
    /// number of data frames freed.
    Failed(usize, usize),
    /// The page at this index needs this many more tables than were staged;
    /// nothing was built for it.
    Starved(usize, usize),
}

/// The page-table frame source of one `map_hold`. It hands out the
/// frames staged before the hold and records each one it hands out, into
/// capacity reserved before the hold; it never allocates, so the buddy's OOM
/// handling cannot run under `PT_LOCK`. `map_page` zeroes each frame before
/// `map_to` links it (LEAD-PT-ZERO-LINK-1).
pub(super) struct StagedTables<'a> {
    pub(super) pool: &'a mut [Option<x86_64::structures::paging::PhysFrame>],
    /// Slots before this index are spent (R192-RES-2a: O(1) per frame for the
    /// relocation's pool of hundreds).
    pub(super) next: usize,
    pub(super) recorded: &'a mut Vec<x86_64::structures::paging::PhysFrame>,
}

impl<'a> StagedTables<'a> {
    pub(super) fn new(
        pool: &'a mut [Option<x86_64::structures::paging::PhysFrame>],
        recorded: &'a mut Vec<x86_64::structures::paging::PhysFrame>,
    ) -> Self {
        Self {
            pool,
            next: 0,
            recorded,
        }
    }
}

unsafe impl x86_64::structures::paging::FrameAllocator<x86_64::structures::paging::Size4KiB>
    for StagedTables<'_>
{
    fn allocate_frame(&mut self) -> Option<x86_64::structures::paging::PhysFrame> {
        // Record before the frame can become a live table, like
        // `RecordingFrameAllocator`: no unrecorded table may exist.
        if self.recorded.len() == self.recorded.capacity() {
            return None;
        }
        while let Some(slot) = self.pool.get_mut(self.next) {
            self.next += 1;
            if let Some(frame) = slot.take() {
                self.recorded.push(frame);
                return Some(frame);
            }
        }
        None
    }
}

/// Inside a hold, unmap the first `count` pages at `start`, all
/// mapped by this population, flush them on every CPU, free their data frames,
/// then prune the tables of the first `prune` pages into `pruned`. Returns the
/// number of data frames freed. Pruned tables are carried, not freed: one may
/// still be in the ledger (LEAD-ROLLBACK-PRUNE-LEDGER-1), so it reaches the
/// buddy only after the caller's settlement removed it.
///
/// # Safety
/// The caller holds PT_LOCK (inside `with_current_manager`), `count` is at most
/// one chunk and the pages belong to this population's reservation.
pub(super) unsafe fn unmap_populated_pages(
    manager: &mut mm::page_table::PageTableManager,
    _data: &mut mm::memory::FrameAllocator,
    start: usize,
    count: usize,
    prune: usize,
    pruned: &mut Vec<x86_64::structures::paging::PhysFrame>,
) -> usize {
    use x86_64::structures::paging::PhysFrame;
    use x86_64::PhysAddr;

    debug_assert!(count <= crate::populate::POPULATE_CHUNK_PAGES);
    let mut frames =
        [PhysFrame::containing_address(PhysAddr::new(0)); crate::populate::POPULATE_CHUNK_PAGES];
    let mut removed = 0usize;
    if count != 0 {
        manager.unmap_user_range_no_flush(
            VirtAddr::new(start as u64),
            count * PAGE_SIZE,
            |_page, frame| {
                if removed < frames.len() {
                    frames[removed] = frame;
                    removed += 1;
                }
            },
        );
    }
    let pruned_any = manager.prune_empty_tables_in_range_no_flush(
        VirtAddr::new(start as u64),
        prune * PAGE_SIZE,
        pruned,
    );
    if pruned_any {
        mm::flush_current_as_all();
    } else if removed != 0 {
        mm::flush_current_as_range(VirtAddr::new(start as u64), count * PAGE_SIZE);
    }
    if removed != 0 {
        mm::buddy_allocator::free_physical_pages_batch(&frames[..removed]);
    }
    removed
}

/// What a failed population leaves for its caller's error arm:
/// the error, the table frames its rollback detached (still out of the buddy)
/// and how many page-table frames it built and did not prune.
pub(crate) struct FailedPopulate {
    pub(crate) error: crate::populate::PopulateError,
    pub(super) pruned: Vec<x86_64::structures::paging::PhysFrame>,
    pub(super) survivors: usize,
}

impl FailedPopulate {
    /// Count the survivors here, outside the caller's locks (the stack grow,
    /// at most 512 pages, calls it inside its hold): sorting keeps it
    /// `O(n log n)` for a population of any size.
    pub(super) fn new(
        error: crate::populate::PopulateError,
        mut pruned: Vec<x86_64::structures::paging::PhysFrame>,
        mut recorded: Vec<x86_64::structures::paging::PhysFrame>,
    ) -> Self {
        let survivors = crate::populate::count_unpruned(&mut recorded, &mut pruned);
        Self {
            error,
            pruned,
            survivors,
        }
    }

    /// Account the population's page tables under the caller's
    /// `Process -> MmState` hold (`MmState::settle_failed_populate`): debit the
    /// ledgered tables it pruned, force-charge the ones it built and did not
    /// prune. The pruned frames are freed when `self` drops, which the caller
    /// does after releasing that hold (free-after-remove, as in munmap).
    pub(crate) fn settle(&self, mm: &mut crate::process::MmState, cgroup_id: cgroup::CgroupId) {
        let (debit, charge) = mm.settle_failed_populate(&self.pruned, self.survivors);
        if debit > 0 {
            cgroup::uncharge_memory(cgroup_id, debit);
        }
        if charge > 0 {
            cgroup::charge_memory_forced(cgroup_id, charge);
        }
    }
}

impl Drop for FailedPopulate {
    fn drop(&mut self) {
        let mut allocator = mm::memory::FrameAllocator::new();
        for frame in self.pruned.drain(..) {
            allocator.deallocate_frame(frame);
        }
    }
}

/// (SLICE 1): resolve an AUTO-selected (`addr==0`) mmap base so it SKIPS the
/// reserved stack window instead of failing inside it. If `[candidate, candidate+length)`
/// intersects `[win_start, win_end)`, advance to `win_end` (the tail gap above the window);
/// otherwise keep the candidate. Pure → the boot self-test pins it without a live process.
/// (Reachable via one large PROT_NONE reservation driving `next_mmap_addr` to the window —
/// Codex impl-diff.)
pub(super) fn resolve_auto_mmap_base(
    candidate: usize,
    length: usize,
    win_start: usize,
    win_end: usize,
) -> usize {
    if candidate < win_end && candidate.saturating_add(length) > win_start {
        win_end
    } else {
        candidate
    }
}

/// How `sys_mmap` chooses its address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MmapArm {
    /// `addr == 0`: the bump pointer `next_mmap_addr`.
    Auto,
    /// `addr != 0` without `MAP_FIXED`/`MAP_FIXED_NOREPLACE`: try the hint's page,
    /// else place automatically.
    Hint,
    /// A bounded gap search, even when an explicit hint cannot be honored.
    Low32,
    /// `MAP_FIXED_NOREPLACE`: exactly at `addr`, never replacing anything.
    Exact,
    /// `MAP_FIXED`: exactly at `addr`, replacing overlapping `mmap_regions`.
    Fixed,
}

impl MmapArm {
    fn for_mmap(shape: MmapShape, flags: i32, addr: usize) -> Self {
        if shape.fixed {
            Self::Fixed
        } else if shape.exact {
            Self::Exact
        } else if flags & MAP_32BIT != 0 {
            Self::Low32
        } else if addr == 0 {
            Self::Auto
        } else {
            Self::Hint
        }
    }

    pub(super) fn is_fixed(self) -> bool {
        matches!(self, Self::Fixed | Self::Exact)
    }

    /// Called under the same MmState lock as the final check_mmap_range and
    /// insertion. Ordinary and descriptor-backed mappings share this decision.
    fn candidate(
        self,
        mm: &crate::process::MmState,
        addr: usize,
        length: usize,
        align: usize,
    ) -> Result<usize, SyscallError> {
        match self {
            Self::Auto => auto_mmap_base_aligned(mm, length, align),
            Self::Hint => Ok(addr & !(align - 1)),
            Self::Exact | Self::Fixed => Ok(addr),
            Self::Low32 => {
                let hint = addr & !(align - 1);
                let start = if (crate::usercopy::MMAP_MIN_ADDR..MAP_32BIT_END).contains(&hint) {
                    hint
                } else {
                    // Begin above PIE and its initial heap. Resume from the
                    // last low VMA so repeated calls need no full prefix scan.
                    let preferred = 0x6000_0000 + (mm.mmap_base & 0x01ff_f000);
                    mm.mmap_regions
                        .range(preferred..MAP_32BIT_END)
                        .next_back()
                        .map_or(preferred, |(&base, _)| base)
                };
                // Wrap only inside these bounds. Exhaustion must never fall
                // through to the ordinary 64 GiB cursor.
                mm.find_free_vma_gap(
                    start,
                    length,
                    align,
                    crate::usercopy::MMAP_MIN_ADDR,
                    MAP_32BIT_END,
                    &mmap_exclusions(mm),
                )
                .ok_or(SyscallError::ENOMEM)
            }
        }
    }
}

/// Why `[base, base + len)` cannot take a new mapping, in the
/// order Linux checks a fixed address (`__get_unmapped_area`, then the
/// `MAP_FIXED_NOREPLACE` overlap in `do_mmap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MmapRangeError {
    /// The end overflows or passes `USER_SPACE_TOP`.
    PastTop,
    Unaligned,
    /// Below `MMAP_MIN_ADDR`.
    BelowMin,
    /// The stack window, a VMA (pending ones too), an in-flight `brk` grow
    /// or an untracked translation.
    Occupied,
    /// A VMA record whose end overflows: never a fallback.
    Corrupt,
}

/// The errno of an arm whose candidate failed, or `None` when a
/// hint falls back to automatic placement. Pure, so the boot oracle pins it.
pub(super) fn mmap_range_errno(arm: MmapArm, error: MmapRangeError) -> Option<SyscallError> {
    use MmapRangeError::{BelowMin, Corrupt, Occupied, PastTop, Unaligned};
    Some(match (arm, error) {
        (_, Corrupt) => SyscallError::EFAULT,
        (MmapArm::Hint, _) => return None,
        (MmapArm::Low32, _) => SyscallError::ENOMEM,
        (MmapArm::Auto, PastTop | Occupied) => SyscallError::ENOMEM,
        (MmapArm::Auto, BelowMin) => SyscallError::EPERM,
        (MmapArm::Auto, Unaligned) => SyscallError::EINVAL,
        (MmapArm::Exact, PastTop) => SyscallError::ENOMEM,
        (MmapArm::Exact, Unaligned) => SyscallError::EINVAL,
        (MmapArm::Exact, BelowMin) => SyscallError::EPERM,
        (MmapArm::Exact, Occupied) => SyscallError::EEXIST,
        (MmapArm::Fixed, PastTop) => SyscallError::ENOMEM,
        (MmapArm::Fixed, Unaligned) => SyscallError::EINVAL,
        (MmapArm::Fixed, BelowMin) => SyscallError::EPERM,
        (MmapArm::Fixed, Occupied) => SyscallError::ENOMEM,
    })
}

/// Non-VMA reservations shared by both automatic placement windows.
fn mmap_exclusions(mm: &crate::process::MmState) -> [(usize, usize); 5] {
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    let brk_end = page_align_up(mm.brk);
    let brk_ex = if mm.brk_start != 0 && brk_end > mm.brk_start {
        (mm.brk_start, brk_end)
    } else {
        (0, 0)
    };
    let vvar_ex = if mm.vvar_va != 0 {
        (mm.vvar_va, mm.vvar_va.saturating_add(0x1000))
    } else {
        (0, 0)
    };
    let vdso_ex = if mm.vdso_va != 0 {
        (mm.vdso_va, mm.vdso_va.saturating_add(0x1000))
    } else {
        (0, 0)
    };
    [
        (win_start, win_end),
        (mm.brk_grow_resv_lo, mm.brk_grow_resv_hi),
        brk_ex,
        vvar_ex,
        vdso_ex,
    ]
}

/// Select an automatic placement candidate aligned to `align` (power of two
/// `>= PAGE_SIZE`), starting from `mm.next_mmap_addr`, skipping occupied VMAs
/// and reserved kernel/user windows in O(log N) and wrapping around to reclaim
/// freed `munmap` holes before falling back to the raw bump candidate so
/// `check_mmap_range` preserves exact Linux/boot-oracle errnos.
pub(super) fn auto_mmap_base_aligned(
    mm: &crate::process::MmState,
    length: usize,
    align: usize,
) -> Result<usize, SyscallError> {
    let candidate = mm
        .next_mmap_addr
        .checked_add(0xfff)
        .ok_or(SyscallError::EINVAL)?
        & !0xfff;
    let candidate = candidate.max(crate::usercopy::MMAP_MIN_ADDR);
    let exclusions = mmap_exclusions(mm);
    let (win_start, win_end) = exclusions[0];
    let floor = if mm.mmap_base != 0 {
        mm.mmap_base
    } else {
        crate::process::DEFAULT_MMAP_BASE
    };
    let min_addr = floor.max(crate::usercopy::MMAP_MIN_ADDR);
    if let Some(found) = mm.find_free_vma_gap(
        candidate,
        length,
        align,
        min_addr,
        MMAP_USER_SPACE_MAX,
        &exclusions,
    ) {
        return Ok(found);
    }
    if align > 0x1000 {
        let mask = align - 1;
        let aligned = candidate.checked_add(mask).ok_or(SyscallError::ENOMEM)? & !mask;
        let resolved = resolve_auto_mmap_base(aligned, length, win_start, win_end);
        Ok(resolved.checked_add(mask).ok_or(SyscallError::ENOMEM)? & !mask)
    } else {
        Ok(resolve_auto_mmap_base(
            candidate, length, win_start, win_end,
        ))
    }
}

/// The automatic arm's 4 KiB-aligned placement candidate.
pub(super) fn auto_mmap_base(
    mm: &crate::process::MmState,
    length: usize,
) -> Result<usize, SyscallError> {
    auto_mmap_base_aligned(mm, length, 0x1000)
}

/// Whether `[base, base + len)` can take a new mapping; its end.
/// Called under the `MmState` lock of Phase 1, so the answer holds until the
/// caller's `PENDING_MAP` insert.
pub(super) fn check_mmap_range(
    mm: &crate::process::MmState,
    base: usize,
    len: usize,
) -> Result<usize, MmapRangeError> {
    let end = base
        .checked_add(len)
        .filter(|&end| end <= MMAP_USER_SPACE_MAX)
        .ok_or(MmapRangeError::PastTop)?;
    if base & 0xfff != 0 {
        return Err(MmapRangeError::Unaligned);
    }
    // No mapping below MMAP_MIN_ADDR (NULL dereference exploitation).
    if base < crate::usercopy::MMAP_MIN_ADDR {
        return Err(MmapRangeError::BelowMin);
    }

    // (SLICE 1): the reserved user-stack window [stack_base,
    // USER_STACK_TOP) (guard-INCLUSIVE) is the "third door": USER_SPACE_TOP lies
    // 0x2000 ABOVE it, and the stack is NEVER in `mmap_regions` (that would
    // make free_address_space/munmap double-free it, R123-1). A mapping there
    // would alias the stack. Half-open intersection with a fixed VA range
    // (TOCTOU-free); the automatic candidate has already skipped it.
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if base < win_end && end > win_start {
        return Err(MmapRangeError::Occupied);
    }

    // Reject mappings intersecting recorded ELF / dynamic-linker PT_LOAD segments
    // (including unfaulted demand-paged segments that have no present PTE yet).
    if mm.has_elf_segment_overlap(base, end) {
        return Err(MmapRangeError::Occupied);
    }

    // Existing mappings (non-overlapping half-open intervals sorted by base):
    // O(log N) predecessor + successor probes in the VMA tree replace an O(N)
    // full-map scan on every `mmap()`.
    if mm
        .has_vma_overlap_checked(base, end)
        .map_err(|()| MmapRangeError::Corrupt)?
    {
        return Err(MmapRangeError::Occupied);
    }

    // A sibling sys_brk grow on this shared MmState (CLONE_VM /
    // CLONE_THREAD) reserves its in-flight [old_top, new_top) heap-grow range
    // while it drops the MmState lock for page-table work; a mapping there
    // would be adopted into the heap. Inactive ⇔ lo == hi.
    if mm.brk_grow_resv_lo < mm.brk_grow_resv_hi
        && base < mm.brk_grow_resv_hi
        && end > mm.brk_grow_resv_lo
    {
        return Err(MmapRangeError::Occupied);
    }

    // Reject mappings intersecting the committed heap [brk_start, page_align_up(brk)).
    // During a concurrent CLONE_VM brk-shrink, leaf PTEs are unmapped before mm.brk
    // drops, so relying solely on `first_occupied_user_page` leaves a TOCTOU window.
    let brk_hi = page_align_up(mm.brk);
    if brk_hi > mm.brk_start && base < brk_hi && end > mm.brk_start {
        return Err(MmapRangeError::Occupied);
    }

    // + LEAD-MMAP-OWN-1: nothing in mmap_regions records
    // the ELF image or the committed heap. A VMA over either would let
    // munmap/mprotect/mremap/exit treat those pages as this mapping's (a
    // PROT_NONE reservation followed by munmap removed the task's own text). The
    // checks above passed, so any translation in the range belongs to one of
    // them. Lock-free walk (see `first_occupied_user_page`).
    #[cfg(not(feature = "host_harness"))]
    if mm::page_table::first_occupied_user_page(base as u64, len as u64).is_some() {
        return Err(MmapRangeError::Occupied);
    }
    Ok(end)
}

/// (SLICE 1) self-test: pin the third-door stack-window exclusion logic used
/// by `sys_mmap` (half-open `[base,end)` intersection) and `sys_brk` (`page_align_up(addr)
/// > window_start`). PURE — it exercises the SAME `user_stack_window()` const + the SAME
/// `page_align_up` the live paths use, so it cannot pass while the runtime checks drift
/// (e.g. to the guard_top floor) or get the half-open boundary off-by-one (which would
/// spuriously reject a legal mmap exactly at `USER_STACK_TOP`). It does NOT call sys_mmap /
/// sys_brk (those need a live process + MmState; a boot self-test has neither schedulably).
pub fn run_stack_window_exclusion_self_test() {
    let (win_start, win_end) = crate::elf_loader::user_stack_window();
    let page = 0x1000usize;

    // The window is the GUARD-INCLUSIVE architectural range, never the guard_top floor.
    let (stack_base, usable_base, eager_floor, _eager_page_count) =
        crate::elf_loader::user_stack_layout();
    assert_eq!(
        win_start, stack_base,
        "window base MUST be the guard-INCLUSIVE stack_base, not guard_top/usable_base"
    );
    assert!(
        win_start < usable_base,
        "the guard page [stack_base, usable_base) MUST be inside the excluded window"
    );
    assert_eq!(
        win_end,
        crate::elf_loader::USER_STACK_TOP as usize,
        "window end MUST be USER_STACK_TOP"
    );

    // sys_mmap half-open intersection: [base,end) is excluded iff base < win_end && end > win_start.
    let mmap_excluded = |base: usize, end: usize| base < win_end && end > win_start;
    // INSIDE the window: the guard page (stack_base), guard_top, and the topmost eager page.
    assert!(
        mmap_excluded(win_start, win_start + page),
        "mmap AT stack_base (window low edge / guard page) must be excluded"
    );
    assert!(
        mmap_excluded(usable_base, usable_base + page),
        "mmap at guard_top (first mapped eager page) must be excluded"
    );
    assert!(
        mmap_excluded(win_end - page, win_end),
        "mmap at the topmost eager page must be excluded"
    );
    // BOUNDARY half-open exactness: a mapping ENDING exactly at stack_base (entirely below)
    // and one STARTING exactly at USER_STACK_TOP (entirely above) are BOTH legal.
    assert!(
        !mmap_excluded(win_start - page, win_start),
        "mmap ending exactly at stack_base (below the window) must be allowed"
    );
    assert!(
        !mmap_excluded(win_end, win_end + page),
        "mmap starting exactly at USER_STACK_TOP (above the window) must be allowed"
    );

    // sys_mprotect is the third page-permission door; pin it to the SAME
    // single-sourced window const and the SAME half-open predicate as sys_mmap so it
    // cannot drift to guard_top or flip the boundary independently.
    let mprotect_rejects = |addr: usize, end: usize| addr < win_end && end > win_start;
    assert!(
        mprotect_rejects(win_start, win_start + page),
        "mprotect AT stack_base (guard page) must be rejected"
    );
    assert!(
        mprotect_rejects(usable_base, usable_base + page),
        "mprotect at guard_top (first mapped eager page) must be rejected"
    );
    assert!(
        mprotect_rejects(win_end - page, win_end),
        "mprotect at the topmost eager page must be rejected"
    );
    assert!(
        mprotect_rejects(win_start, win_end),
        "mprotect spanning the whole window must be rejected"
    );
    assert!(
        !mprotect_rejects(win_start - page, win_start),
        "mprotect ending exactly at stack_base (below the window) must be allowed"
    );
    assert!(
        !mprotect_rejects(win_end, win_end + page),
        "mprotect starting exactly at USER_STACK_TOP (above the window) must be allowed"
    );

    // sys_brk ceiling: page_align_up(new_break) > window_start is rejected; == is allowed.
    let brk_rejects = |addr: usize| page_align_up(addr) > win_start;
    assert!(
        !brk_rejects(win_start),
        "brk grow to exactly window_start (heap entirely below the window) must be allowed"
    );
    assert!(
        brk_rejects(win_start + 1),
        "brk grow that page-rounds INTO the window must be rejected"
    );
    assert!(
        brk_rejects(win_end - page),
        "brk grow deep into the window must be rejected"
    );

    // Auto-placement (addr==0) SKIPS the window to the tail gap rather than a false ENOMEM
    // inside it (the PROT_NONE-reservation reachability Codex flagged).
    assert_eq!(
        resolve_auto_mmap_base(win_start, page, win_start, win_end),
        win_end,
        "an auto base AT stack_base must skip to win_end (USER_STACK_TOP), not fail inside the window"
    );
    assert_eq!(
        resolve_auto_mmap_base(win_start - page, page, win_start, win_end),
        win_start - page,
        "an auto base whose range stays entirely below the window is unchanged"
    );
    assert_eq!(
        resolve_auto_mmap_base(win_end, page, win_start, win_end),
        win_end,
        "an auto base already AT the tail (== win_end) is unchanged (no double-skip)"
    );
    // A range starting below but CROSSING into the window also skips (large auto request).
    assert_eq!(
        resolve_auto_mmap_base(win_start - page, page * 4, win_start, win_end),
        win_end,
        "an auto range crossing into the window from below must skip to win_end"
    );

    // The brk-grow VA reservation uses the SAME half-open intersection predicate
    // as the mmap-overlap check, with `lo < hi` gating an ACTIVE reservation.
    let resv_intersects =
        |lo: usize, hi: usize, base: usize, end: usize| lo < hi && base < hi && end > lo;
    let (r_lo, r_hi) = (0x1000_0000usize, 0x1000_4000usize); // a 4-page in-flight grow window
    assert!(
        resv_intersects(r_lo, r_hi, r_lo, r_lo + page),
        "mmap at the reservation low edge must intersect (rejected)"
    );
    assert!(
        resv_intersects(r_lo, r_hi, r_hi - page, r_hi),
        "mmap at the reservation high edge must intersect (rejected)"
    );
    assert!(
        !resv_intersects(r_lo, r_hi, r_lo - page, r_lo),
        "mmap ending exactly at the reservation low edge is allowed"
    );
    assert!(
        !resv_intersects(r_lo, r_hi, r_hi, r_hi + page),
        "mmap starting exactly at the reservation high edge is allowed"
    );
    assert!(
        !resv_intersects(0, 0, r_lo, r_hi),
        "an inactive reservation (lo == hi) never intersects"
    );

    // Mapped and usable floors are distinct. The committed floor
    // starts at the eager mapping; RLIMIT_STACK spans down to guard_top.
    let floor = crate::elf_loader::user_stack_mapped_floor();
    assert_eq!(
        floor as usize, eager_floor,
        "mapped_floor() MUST equal user_stack_layout().2 (eager_floor)"
    );
    assert_eq!(
        crate::elf_loader::user_stack_usable_floor() as usize,
        win_start + crate::elf_loader::USER_STACK_GUARD_SIZE,
        "usable_floor() MUST equal window_start + USER_STACK_GUARD_SIZE"
    );
    // The RLIMIT_STACK magnitude is exactly TOP - usable_floor.
    assert_eq!(
        crate::elf_loader::USER_STACK_TOP - crate::elf_loader::user_stack_usable_floor(),
        (crate::elf_loader::USER_STACK_SIZE - crate::elf_loader::USER_STACK_GUARD_SIZE) as u64,
        "RLIMIT_STACK magnitude (TOP - usable_floor) MUST equal SIZE - GUARD"
    );
}

/// Attach a shared-memory backing (`SharedAnonPages`) into the
/// current process's virtual address space, reusing Nilix's demand-paged
/// `SharedAnonRegion` machinery.
pub(super) fn mmap_attach_shared_backing(
    addr_hint: usize,
    length_aligned: usize,
    prot: i32,
    arm: MmapArm,
    backing: Arc<crate::fork::SharedAnonPages>,
    attach_token: Option<crate::ipc_sysv::ShmAttachToken>,
) -> Result<usize, SyscallError> {
    mmap_attach_shared_backing_slice(
        addr_hint,
        length_aligned,
        prot,
        arm,
        backing,
        0,
        attach_token,
    )
}

/// Attach a page-aligned sub-slice of a `SharedAnonPages` backing into the
/// current process's virtual address space.
#[allow(clippy::too_many_arguments)]
pub(super) fn mmap_attach_shared_backing_slice(
    addr_hint: usize,
    length_aligned: usize,
    prot: i32,
    arm: MmapArm,
    backing: Arc<crate::fork::SharedAnonPages>,
    page_offset: usize,
    attach_token: Option<crate::ipc_sysv::ShmAttachToken>,
) -> Result<usize, SyscallError> {
    mmap_attach_shared_backing_slice_inner(
        addr_hint,
        length_aligned,
        prot,
        None,
        arm,
        backing,
        page_offset,
        attach_token,
        false,
    )
}

/// Attach a page-aligned sub-slice of a `SharedAnonPages` backing with an
/// immutable `mprotect` ceiling `max_prot` (`kc-memory-syscalls-3`).
#[allow(clippy::too_many_arguments)]
pub(super) fn mmap_attach_shared_backing_slice_with_max_prot(
    addr_hint: usize,
    length_aligned: usize,
    prot: i32,
    max_prot: i32,
    arm: MmapArm,
    backing: Arc<crate::fork::SharedAnonPages>,
    page_offset: usize,
    attach_token: Option<crate::ipc_sysv::ShmAttachToken>,
) -> Result<usize, SyscallError> {
    mmap_attach_shared_backing_slice_inner(
        addr_hint,
        length_aligned,
        prot,
        Some(max_prot),
        arm,
        backing,
        page_offset,
        attach_token,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mmap_attach_secret_backing_slice(
    addr_hint: usize,
    length_aligned: usize,
    prot: i32,
    arm: MmapArm,
    backing: Arc<crate::fork::SharedAnonPages>,
    page_offset: usize,
    verify_memlock_ceiling: bool,
) -> Result<usize, SyscallError> {
    mmap_attach_shared_backing_slice_inner(
        addr_hint,
        length_aligned,
        prot,
        Some(PROT_READ | PROT_WRITE),
        arm,
        backing,
        page_offset,
        None,
        verify_memlock_ceiling,
    )
}

#[allow(clippy::too_many_arguments)]
fn mmap_attach_shared_backing_slice_inner(
    addr_hint: usize,
    length_aligned: usize,
    prot: i32,
    max_prot: Option<i32>,
    arm: MmapArm,
    backing: Arc<crate::fork::SharedAnonPages>,
    page_offset: usize,
    attach_token: Option<crate::ipc_sysv::ShmAttachToken>,
    verify_memlock_ceiling: bool,
) -> Result<usize, SyscallError> {
    if (prot & PROT_WRITE) != 0 && (prot & PROT_EXEC) != 0 {
        return Err(SyscallError::EACCES);
    }
    if backing.is_secret() && (prot & (PROT_READ | PROT_WRITE | PROT_EXEC)) == 0 {
        return Err(SyscallError::EINVAL);
    }
    if length_aligned == 0 || (length_aligned & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if arm.is_fixed() && (addr_hint == 0 || (addr_hint & 0xfff) != 0) {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);

    if arm == MmapArm::Fixed {
        evict_map_fixed_overlaps(&process, pid, addr_hint, length_aligned)?;
    }

    // Keep any constructed `SharedAnonRegion` outside the `Process`/`MmState`
    // lock scope so an error path never drops the final `SharedAnonPages`
    // reference while spinlocks are held.
    let mut drop_region_outside_locks: Option<Arc<crate::fork::SharedAnonRegion>> = None;
    let attach_res = {
        let proc = process.lock();
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();
        if mm.fork_in_progress {
            Err(SyscallError::EAGAIN)
        } else {
            if verify_memlock_ceiling {
                verify_current_mlock_within_limit(&proc, &mm)?;
            }
            if !may_expand_as(&proc, &mm, length_aligned as u64, 0) {
                return Err(SyscallError::ENOMEM);
            }
            if mm.mmap_regions.len() >= runtime_max_map_count() {
                return Err(SyscallError::ENOMEM);
            }

            let first = arm.candidate(&mm, addr_hint, length_aligned, PAGE_SIZE)?;
            let (base, end, update_next) = match check_mmap_range(&mm, first, length_aligned) {
                Ok(end) => (first, end, arm == MmapArm::Auto),
                Err(error) => {
                    if let Some(errno) = mmap_range_errno(arm, error) {
                        return Err(errno);
                    }
                    let auto_base = auto_mmap_base(&mm, length_aligned)?;
                    let auto_end = check_mmap_range(&mm, auto_base, length_aligned)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    (auto_base, auto_end, true)
                }
            };

            let shm_id = match attach_token.as_ref() {
                Some(tok) => Some(tok.shm_id().ok_or(SyscallError::EINVAL)?),
                None => None,
            };

            // Pre-reserve all map/PT capacity BEFORE moving `backing` into `region`
            // so neither `mmap_regions` nor `shared_regions` insertion can fail on
            // OOM and drop `region` while holding `Process`/`MmState` locks.
            mm.reserve_shared_fault_pt(Some((base, length_aligned)))
                .map_err(|_| SyscallError::ENOMEM)?;
            if mm.mmap_regions.try_reserve(1).is_err() {
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
            if mm.shared_regions.try_reserve(1).is_err() {
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }

            let page_count = length_aligned / 0x1000;
            let region =
                match crate::fork::SharedAnonRegion::try_new_from_backing_slice_with_max_prot(
                    base,
                    page_offset,
                    page_count,
                    prot,
                    max_prot,
                    backing,
                    shm_id,
                ) {
                    Ok(r) => r,
                    Err(_) => {
                        mm.reclaim_empty_shared_fault_pt_capacity();
                        return Err(SyscallError::ENOMEM);
                    }
                };
            // Transfer single nattch ownership from `attach_token` to `region`: any
            // subsequent failure drops `region` outside locks and calls `shm_on_detach`
            // exactly once.
            if let Some(tok) = attach_token {
                let _ = tok.disarm();
            }

            let prot_flags = mmap_prot_to_flags(prot);
            let entry =
                MmapEntry::from_len_flags(length_aligned, prot_flags | MMAP_REGION_FLAG_SHARED);
            if mm.mmap_regions.try_insert(base, entry).is_err() {
                mm.reclaim_empty_shared_fault_pt_capacity();
                drop_region_outside_locks = Some(region);
                Err(SyscallError::ENOMEM)
            } else if mm.shared_regions.try_insert(base, region).is_err() {
                mm.mmap_regions.remove(&base);
                mm.reclaim_empty_shared_fault_pt_capacity();
                Err(SyscallError::ENOMEM)
            } else {
                if update_next {
                    mm.next_mmap_addr = end;
                }
                mm.clear_madv_flags_range(base, end);
                mm.clear_mbind_policies_range(base, end);
                Ok(base)
            }
        }
    };
    if let Some(region) = drop_region_outside_locks {
        crate::fork::SharedAnonRegion::drop_preemptible(region);
    }
    attach_res
}

/// Detach a SysV shared-memory segment previously attached at `addr`.
/// Returns the detached `shm_id` on success.
pub(crate) fn detach_shm_mapping(addr: usize) -> Result<i32, SyscallError> {
    if addr == 0 || (addr & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let (len, shm_id) = {
        let proc = process.lock();
        let mm = proc.mm.lock();
        let Some(region) = mm.shared_regions.get(&addr) else {
            return Err(SyscallError::EINVAL);
        };
        let Some(id) = region.shm_id else {
            return Err(SyscallError::EINVAL);
        };
        (region.page_count.saturating_mul(0x1000), id)
    };
    sys_munmap(addr, len, Some(&process))?;
    Ok(shm_id)
}

/// Tier-1 fast-leaf `mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`
/// running inside a single `with_current_process_locked_on_cpu` critical section
/// with zero `PROCESS_TABLE.read()` and zero `ProcessArc`/`MmState` Arc churn.
#[inline(never)]
pub(super) fn sys_mmap_4k_anon_fast_on_cpu(cpu: usize, pid: ProcessId) -> Option<SyscallResult> {
    const LENGTH: usize = 0x1000;
    const PROT_RW: i32 = 0x3;
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mut mm = proc.mm.lock();
        if mm.fork_in_progress || mm.fork_waiters > 0 {
            // Fall through to `sys_mmap`, which waits via `ForkInhibitGuard`
            // instead of returning non-POSIX `EAGAIN`.
            return None;
        }
        if (mm.mlockall_flags & (MCL_FUTURE as u8)) != 0 {
            return None;
        }
        if !may_expand_as(&proc, &mm, LENGTH as u64, 0) {
            return Some(Err(SyscallError::ENOMEM));
        }
        if mm.mmap_regions.len() >= runtime_max_map_count() {
            return Some(Err(SyscallError::ENOMEM));
        }
        let base = match auto_mmap_base(&mm, LENGTH) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        let end = match check_mmap_range(&mm, base, LENGTH) {
            Ok(e) => e,
            Err(error) => {
                return Some(Err(
                    mmap_range_errno(MmapArm::Auto, error).unwrap_or(SyscallError::EINVAL)
                ));
            }
        };
        if !admit_lazy_anon_overcommit(1) {
            return Some(Err(SyscallError::ENOMEM));
        }
        if mm.reserve_shared_fault_pt(Some((base, LENGTH))).is_err() {
            return Some(Err(SyscallError::ENOMEM));
        }
        if cgroup::try_charge_memory(proc.cgroup_id, LENGTH as u64).is_err() {
            mm.reclaim_empty_shared_fault_pt_capacity();
            return Some(Err(SyscallError::ENOMEM));
        }
        let prot_flags = mmap_prot_to_flags(PROT_RW);
        let committed_entry = MmapEntry::from_len_flags(
            LENGTH,
            prot_flags | MMAP_REGION_FLAG_LAZY_ANON | MMAP_REGION_FLAG_UNFAULTED,
        );
        debug_validate_mmap_entry(committed_entry);
        if mm.mmap_regions.try_insert(base, committed_entry).is_err() {
            cgroup::uncharge_memory(proc.cgroup_id, LENGTH as u64);
            mm.reclaim_empty_shared_fault_pt_capacity();
            return Some(Err(SyscallError::ENOMEM));
        }
        mm.note_lazy_anon_inserted(base, LENGTH);
        mm.clear_madv_flags_range(base, end);
        mm.clear_mbind_policies_range(base, end);
        mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(LENGTH as u64);
        mm.next_mmap_addr = end;
        Some(Ok(base))
    })?
}

/// Tier-1 fast-leaf single-page `munmap(addr, 4096)` for unshared single-threaded
/// private anonymous mappings (`Arc::strong_count(&proc.mm) == 1`).
/// Preserves canonical lock order (`Process -> MmState -> AS_PT_LOCKS`),
/// single-page TLB shootdown, PT-ledger reclamation, and out-of-lock frame frees.
#[inline(never)]
pub(super) fn sys_munmap_4k_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    addr: usize,
) -> Option<SyscallResult> {
    use x86_64::structures::paging::PhysFrame;
    use x86_64::VirtAddr;

    const LENGTH: usize = 0x1000;
    if addr & 0xfff != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let outcome: Result<
        (
            ProcessId,
            u64,
            Option<PhysFrame>,
            [Option<PhysFrame>; 2],
            usize,
        ),
        SyscallError,
    > = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        if Arc::strong_count(&proc.mm) != 1 {
            return None;
        }
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mut mm = proc.mm.lock();
        if mm.fork_in_progress || mm.fork_waiters > 0 {
            // Fall through to `sys_munmap_impl`, which waits via
            // `ForkInhibitGuard` instead of returning non-POSIX `EAGAIN`.
            return None;
        }
        if !mm.uffd_ranges.is_empty() {
            return None;
        }
        if let Some(end) = addr.checked_add(LENGTH) {
            if mm.is_range_sealed(addr, end) {
                return Some(Err(SyscallError::EPERM));
            }
            if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end) {
                return Some(Err(SyscallError::EBUSY));
            }
            if mm.range_has_huge_policy(addr, end)
                || (mm.thp_huge_pages_count > 0 && current_as_va_has_huge_2m(addr))
                || (!mm.madv_flags.is_empty() && mm.range_has_madv_flags(addr, end, u8::MAX))
                || mm.range_has_mbind_policy(addr, end)
            {
                return None;
            }
        }
        let entry = match mm.mmap_regions.get(&addr).copied() {
            Some(e) => e,
            // May overlap the interior/tail of a larger VMA; fall back to the
            // full multi/partial-VMA munmap path instead of rejecting with EINVAL.
            None => return None,
        };
        if entry.has_transient() {
            return Some(Err(SyscallError::EBUSY));
        }
        if mmap_region_len(entry) != LENGTH {
            // Trimming the leading 4 KiB of a larger VMA requires VMA splitting
            // in the full munmap path.
            return None;
        }
        let committed_flags = entry.flags();
        if (committed_flags
            & (MMAP_REGION_FLAG_SHARED
                | MMAP_REGION_FLAG_FILE
                | MMAP_REGION_FLAG_PROT_NONE
                | MMAP_REGION_FLAG_MLOCKED))
            != 0
        {
            return None;
        }
        if (committed_flags & MMAP_REGION_FLAG_UNFAULTED) != 0 {
            let was_present = mm.mmap_regions.remove(&addr).is_some();
            if was_present {
                mm.note_lazy_anon_removed(addr, LENGTH);
                mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(LENGTH as u64);
                cgroup::uncharge_memory(proc.cgroup_id, LENGTH as u64);
            }
            mm.reclaim_empty_shared_fault_pt_capacity();
            return Some(Ok((tgid, mm_root_phys, None, [None, None], 0)));
        }
        let vaddr = VirtAddr::new(addr as u64);
        let (removed_leaf, pruned, pruned_len) = unsafe {
            mm::page_table::with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
                let triple = manager.unmap_single_user_page_and_prune_no_flush(vaddr);
                if triple.0.is_some() || triple.2 > 0 {
                    mm::flush_current_as_range(vaddr, LENGTH);
                }
                (triple, false)
            })
        };
        let _ = mm.sample_hiwater_rss();
        let was_present = mm.mmap_regions.remove(&addr).is_some();
        if was_present && (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 {
            mm.note_lazy_anon_removed(addr, LENGTH);
        }
        let mut total_uncharge = 0u64;
        if was_present {
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(LENGTH as u64);
            if (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 && removed_leaf.is_some() {
                mm.lazy_anon_resident_bytes =
                    mm.lazy_anon_resident_bytes.saturating_sub(LENGTH as u64);
            }
            total_uncharge = total_uncharge.saturating_add(LENGTH as u64);
        }
        if mm.pt_ledger_authoritative && pruned_len > 0 {
            let pt_freed = mm.reclaim_pt_charges(
                pruned
                    .iter()
                    .take(pruned_len)
                    .flatten()
                    .map(|f| f.start_address().as_u64()),
            );
            if pt_freed > 0 {
                mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                total_uncharge = total_uncharge.saturating_add(pt_freed);
            }
        }
        if total_uncharge > 0 {
            cgroup::uncharge_memory(proc.cgroup_id, total_uncharge);
        }
        Some(Ok((tgid, mm_root_phys, removed_leaf, pruned, pruned_len)))
    })??;

    let (tgid, mm_root_phys, removed_leaf, pruned, pruned_len) = match outcome {
        Ok(quint) => quint,
        Err(e) => return Some(Err(e)),
    };
    // P0-2 / Round-5 P0-3: Disarm any uprobes in this page BEFORE releasing
    // PAGE_REF_COUNT / freeing physical frames so cross-CR3
    // `cleanup_pending_uprobe_step_for_tid` is strictly fenced out via
    // `slot.step_lock` before frame deallocation.
    crate::probes::cleanup_uprobes_for_range(
        tgid,
        mm_root_phys,
        addr,
        addr.saturating_add(LENGTH),
        false,
    );
    if let Some(frame) = removed_leaf {
        let phys_addr = frame.start_address().as_u64() as usize;
        if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
            mm::buddy_allocator::free_physical_pages_batch(&[frame]);
        }
    }
    if pruned_len > 0 {
        let mut buf = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 2];
        let mut n = 0usize;
        for f in pruned.iter().take(pruned_len).flatten() {
            buf[n] = *f;
            n += 1;
        }
        if n > 0 {
            // SAFETY: pruned tables were proven 100% zero, flushed, and uncharged above.
            unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&buf[..n]) };
        }
    }
    Some(Ok(0))
}

/// sys_mmap - 内存映射
///
/// Returns `true` when the active boot hardening profile globally forbids
/// user-space W+X mappings (`HardeningProfile::Secure`).
#[inline]
pub(super) fn user_strict_wxorx() -> bool {
    compliance::is_policy_initialized() && compliance::policy().strict_wxorx
}

/// Pure W^X + Linux 6.3+ `PR_SET_MDWE` policy check for `mmap(2)`.
///
/// - Under `HardeningProfile::Secure` (`strict_wxorx == true`): every W+X
///   mapping fails with `EPERM`.
/// - When `PR_MDWE_REFUSE_EXEC_GAIN` is latched on the `MmState`: W+X fails
///   with `EACCES` (Linux `mm/mmap.c` `map_deny_write_exec`).
/// - Under `Balanced`/`Performance` without MDWE: private anonymous mappings
///   (`MAP_PRIVATE | MAP_ANONYMOUS`) are allowed to request `PROT_WRITE |
///   PROT_EXEC` for JIT engines (e.g. V8 / Wasmtime), while file-backed and
///   shared mappings retain strict W^X (`EPERM`).
#[inline]
pub(super) fn check_mmap_wx_policy(
    strict_wxorx: bool,
    mdwe_flags: u64,
    prot: i32,
    is_private_anon: bool,
) -> Result<(), SyscallError> {
    let want_write = (prot & PROT_WRITE) != 0;
    let want_exec = (prot & PROT_EXEC) != 0;
    if !(want_write && want_exec) {
        return Ok(());
    }
    if strict_wxorx {
        return Err(SyscallError::EPERM);
    }
    if (mdwe_flags & PR_MDWE_REFUSE_EXEC_GAIN) != 0 {
        return Err(SyscallError::EACCES);
    }
    if !is_private_anon {
        return Err(SyscallError::EPERM);
    }
    Ok(())
}

/// Pure W^X + Linux 6.3+ `PR_SET_MDWE` policy check for `mprotect(2)`.
///
/// Mirrors Linux `mm/mprotect.c` (`map_deny_write_exec`) plus Nilix's
/// profile-aware W^X boundary:
/// - Under `HardeningProfile::Secure`: W+X fails with `EPERM`.
/// - Under `PR_MDWE_REFUSE_EXEC_GAIN`: granting `PROT_EXEC` together with
///   `PROT_WRITE` OR adding `PROT_EXEC` to a VMA that did not already have
///   `PROT_EXEC` fails with `EACCES`.
/// - File-backed, shared, and ELF VMAs always reject W+X with `EPERM`.
#[inline]
pub(super) fn check_mprotect_wx_policy(
    strict_wxorx: bool,
    mdwe_flags: u64,
    prot: i32,
    existing_has_exec: bool,
    is_private_anon: bool,
) -> Result<(), SyscallError> {
    let want_write = (prot & PROT_WRITE) != 0;
    let want_exec = (prot & PROT_EXEC) != 0;
    if strict_wxorx && want_write && want_exec {
        return Err(SyscallError::EPERM);
    }
    if (mdwe_flags & PR_MDWE_REFUSE_EXEC_GAIN) != 0
        && want_exec
        && (want_write || !existing_has_exec)
    {
        return Err(SyscallError::EACCES);
    }
    if want_write && want_exec && !is_private_anon {
        return Err(SyscallError::EPERM);
    }
    Ok(())
}

type MappingBacking = Arc<dyn crate::process::MmapFileBacking>;

/// Appraise the entire backing before publishing executable permissions.
/// This routine can allocate and do I/O. Never call it under Process or MmState.
#[inline(never)]
fn appraise_mapping(
    backing: &MappingBacking,
    mode: lsm::ImaMode,
) -> Result<Option<MappingBacking>, SyscallError> {
    if mode == lsm::ImaMode::Disabled {
        return Ok(None);
    }
    match measure_mapping(backing, mode) {
        // Audit mode records successful measurements and mismatches. A read
        // failure or an image over the measurement budget cannot deny access.
        Err(_) if mode == lsm::ImaMode::Audit => Ok(None),
        outcome => outcome,
    }
}

#[inline(never)]
fn measure_mapping(
    backing: &MappingBacking,
    mode: lsm::ImaMode,
) -> Result<Option<MappingBacking>, SyscallError> {
    let identity = match backing.ima_path_hash() {
        Some(hash) => hash,
        None if mode == lsm::ImaMode::Audit => lsm::hash_ima_path("[unresolved mmap]"),
        None => return Err(SyscallError::EACCES),
    };
    let pin = if mode == lsm::ImaMode::Enforce {
        Some(backing.ima_exec_pin().map_err(|err| match err {
            SyscallError::ENOMEM => err,
            _ => SyscallError::EACCES,
        })?)
    } else {
        None
    };
    let size = backing.file_size()?;
    if size > crate::MAX_EXEC_IMAGE_BYTES as u64 {
        return Err(SyscallError::E2BIG);
    }
    let mut chunk = [0u8; 4096];
    let mut hash = audit::crypto::StreamingSha256::new();
    let mut off = 0;
    while off < size {
        let want = (size - off).min(chunk.len() as u64) as usize;
        let n = backing.read_at(off, &mut chunk[..want])?;
        if n == 0 || n > want {
            return Err(SyscallError::EIO);
        }
        hash.update(&chunk[..n]);
        off += n as u64;
    }
    if backing.file_size()? != size {
        return Err(SyscallError::EIO);
    }
    lsm::ima_measure_and_appraise_digest(identity, hash.finalize(), None)
        .map_err(|_| SyscallError::EACCES)?;
    Ok(pin)
}

fn check_file_mapping(
    subject: impl FnOnce() -> Option<lsm::ProcessCtx>,
    backing: &MappingBacking,
    prot: i32,
    flags: i32,
) -> Result<Option<MappingBacking>, SyscallError> {
    if !lsm::is_permissive_noop() {
        let ctx = subject().ok_or(SyscallError::EPERM)?;
        lsm::hook_file_mmap(&ctx, backing.dev_ino().1, prot as u32, flags as u32)
            .map_err(|_| SyscallError::EPERM)?;
    }
    if prot & PROT_EXEC == 0 {
        return Ok(None);
    }
    if !backing.allows_exec() {
        return Err(SyscallError::EPERM);
    }
    appraise_mapping(backing, lsm::ima_mode())
}

/// Keep each exact backing alive until commit. CLONE_VM siblings can change
/// the VMA layout while the caller reads files outside the address-space lock.
struct MappingAppraisals {
    mode: lsm::ImaMode,
    entries: vec::Vec<(MappingBacking, Option<MappingBacking>)>,
}

impl MappingAppraisals {
    fn key(backing: &MappingBacking) -> *const () {
        Arc::as_ptr(backing).cast::<()>()
    }

    fn prepare(
        get_mm: impl FnOnce() -> Arc<crate::process::MmLock>,
        addr: usize,
        end: usize,
        prot: i32,
    ) -> Result<Self, SyscallError> {
        let mode = lsm::ima_mode();
        let mut entries = vec::Vec::new();
        if prot & PROT_EXEC != 0 && mode != lsm::ImaMode::Disabled {
            {
                let mm_arc = get_mm();
                let mm = mm_arc.lock();
                mm.for_each_overlapping_vma(addr, end, |base, entry| {
                    if entry.is_file() {
                        let fr = mm.file_regions.get(&base).ok_or(SyscallError::EACCES)?;
                        if !fr.backing.allows_exec() {
                            return Err(SyscallError::EACCES);
                        }
                        entries.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
                        entries.push((fr.backing.clone(), None));
                    }
                    Ok(())
                })?;
            }
            entries.sort_unstable_by_key(|(backing, _)| Self::key(backing));
            entries.dedup_by(|a, b| Arc::ptr_eq(&a.0, &b.0));
            for (backing, pin) in &mut entries {
                *pin = appraise_mapping(backing, mode)?;
            }
        }
        Ok(Self { mode, entries })
    }

    fn lookup(&self, backing: &MappingBacking) -> Option<&Option<MappingBacking>> {
        let index = self
            .entries
            .binary_search_by_key(&Self::key(backing), |(key, _)| Self::key(key))
            .ok()?;
        Some(&self.entries[index].1)
    }

    fn allows(&self, backing: &MappingBacking) -> bool {
        backing.allows_exec()
            && self.mode == lsm::ima_mode()
            && (self.mode == lsm::ImaMode::Disabled || self.lookup(backing).is_some())
    }

    fn permits_region(&self, fr: &crate::process::FileMmapRegion, entry: MmapEntry) -> bool {
        // Appraising the file does not authenticate a resident copy.
        // Require either a live shared page-cache mapping (`shared_pages`),
        // a fresh unfaulted population, or a continuously held exec pin.
        self.allows(&fr.backing)
            && (self.mode != lsm::ImaMode::Enforce
                || (entry.is_shared() && fr.shared_pages.is_some())
                || entry.is_prot_none()
                || entry.is_unfaulted()
                || (entry.prot_exec() && fr.ima_pin.is_some()))
    }

    fn retain_pin(&self, fr: &mut crate::process::FileMmapRegion) {
        if fr.ima_pin.is_none() {
            if let Some(Some(pin)) = self.lookup(&fr.backing) {
                fr.ima_pin = Some(pin.clone());
            }
        }
    }

    fn commit(
        &self,
        mm: &mut crate::process::MmState,
        addr: usize,
        end: usize,
        retiring: &[MappingBacking],
    ) {
        if !retiring.is_empty() {
            // Path C keeps the last references in retiring until after unlock.
            for (_, fr) in mm.file_regions.range_mut(addr..end) {
                fr.ima_pin = None;
            }
        } else if !self.entries.is_empty() && self.mode == lsm::ImaMode::Enforce {
            for (_, fr) in mm.file_regions.range_mut(addr..end) {
                self.retain_pin(fr);
            }
        }
    }
}

/// 使用当前进程的地址空间进行映射，确保进程隔离
pub(super) fn sys_mmap(
    addr: usize,
    length: usize,
    prot: i32,
    flags: i32,
    fd: i32,
    offset: i64,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1050); // sys_mmap entry
    }

    use x86_64::structures::paging::PageTableFlags;

    // 获取当前进程（复用 syscall 入口已解析的 ProcessArc，避免重复查 PROCESS_TABLE）
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = match entry_proc {
        Some(proc_arc) => proc_arc.clone(),
        None => get_process(pid).ok_or(SyscallError::ESRCH)?,
    };

    // 验证参数
    if length == 0 {
        return Err(SyscallError::EINVAL);
    }
    if (prot & !(PROT_READ | PROT_WRITE | PROT_EXEC)) != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Fast-fail global W^X under HardeningProfile::Secure before touching
    // any mapping state. Under Balanced/Performance, private anonymous RWX
    // mappings are governed per-mm by Linux PR_SET_MDWE below.
    let strict_wx = user_strict_wxorx();
    if strict_wx && (prot & PROT_WRITE != 0) && (prot & PROT_EXEC != 0) {
        #[cfg(feature = "kcov")]
        {
            coverage::trace_pc(1051); // sys_mmap W^X violation
        }
        return Err(SyscallError::EPERM);
    }

    // Pure flag pre-parse (no side effects). The LSM hook runs FIRST below so
    // policy audit records still fire before rejecting unsupported flags.
    let shape_res = validate_mmap_flags(flags);

    // Acquire a fresh credential read guard under Process
    // lock and run `lsm::hook_memory_mmap` BEFORE the ST-K2 flag boundary.
    // For anonymous non-MAP_FIXED mappings we retain this single `Process` lock
    // straight into Phase 1, avoiding a redundant unlock/re-lock round-trip.
    let mut held_proc = Some(process.lock());
    if !lsm::is_permissive_noop() {
        let proc = held_proc.as_ref().expect("held_proc initialized");
        let creds = proc.try_credentials_read().ok_or(SyscallError::EPERM)?;
        let (audit_uid, audit_gid, audit_user_ns_id) =
            crate::process::host_audit_ids_from_creds(&creds, &proc.user_ns);
        let ctx = lsm::ProcessCtx::from_fresh_credentials(
            proc.pid, proc.tgid, creds.uid, creds.gid, creds.euid, creds.egid,
        )
        .map(|c| c.with_audit_ids(audit_uid, audit_gid, audit_user_ns_id))
        .ok_or(SyscallError::EPERM)?;
        drop(creds);
        if lsm::hook_memory_mmap(&ctx, addr as u64, length as u64, prot as u32, flags as u32)
            .is_err()
        {
            return Err(SyscallError::EPERM);
        }
    }

    // Reject every flag shape whose semantics are not implemented.
    // This includes MAP_SHARED without MAP_ANONYMOUS, MAP_SHARED_VALIDATE,
    // MAP_FIXED, missing MAP_ANONYMOUS, and unknown bits. The check is before
    // any VMA/cgroup/page-table mutation and after the LSM hook above.
    let shape = match shape_res {
        Ok(shape) => shape,
        Err(error) => {
            #[cfg(feature = "kcov")]
            {
                coverage::trace_pc(1052); // sys_mmap unsupported flags
            }
            return Err(error);
        }
    };

    let arm = MmapArm::for_mmap(shape, flags, addr);
    let is_shared = shape.shared;
    let mut is_file = !shape.anonymous;

    // Enforce Linux PR_SET_MDWE + profile-aware W^X policy before allocating
    // any backing or modifying VMA/page-table state.
    if (prot & PROT_WRITE != 0) && (prot & PROT_EXEC != 0) {
        let mdwe_flags = u64::from(
            held_proc
                .as_ref()
                .expect("held_proc initialized")
                .mm
                .lock()
                .mdwe_flags,
        );
        if let Err(err) = check_mmap_wx_policy(strict_wx, mdwe_flags, prot, !is_shared && !is_file)
        {
            #[cfg(feature = "kcov")]
            {
                coverage::trace_pc(1051); // sys_mmap W^X / MDWE violation
            }
            return Err(err);
        }
    }

    // 对齐到页边界（使用 checked_add 防止整数溢出）；MAP_HUGETLB 对齐到 2 MiB
    let length_aligned = if shape.hugetlb {
        let mask = mm::HUGE_PAGE_2M_SIZE - 1;
        length.checked_add(mask).ok_or(SyscallError::EINVAL)? & !mask
    } else {
        length.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff
    };
    if shape.hugetlb && (shape.fixed || shape.exact) && (addr & (mm::HUGE_PAGE_2M_SIZE - 1)) != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Resolve file backing OUTSIDE `Process`/`MmState` locks so inode
    // stat, LSM permission checks, and fallible Arc allocation never run under
    // PCB lock.
    // Check for `io_uring` shared ring/SQE mmap before regular VFS files.
    if is_file && fd >= 0 {
        let uring_backing = {
            let proc = held_proc.as_ref().expect("held_proc initialized");
            super::uring_security::try_io_uring_mmap_backing(
                proc,
                fd,
                offset as u64,
                length_aligned,
                is_shared,
                prot,
            )
        };
        if let Some(res) = uring_backing {
            drop(held_proc);
            let backing = res?;
            return mmap_attach_shared_backing(addr, length_aligned, prot, arm, backing, None);
        }
        // Extract `PerfEventFdOwner` + `owner_cgroup` under PCB lock, then release
        // `held_proc` BEFORE allocating frames/cgroup memory or registering the sampler.
        // Holding `perf_owner` alive across `mmap_perf_event_transactional` guarantees a
        // concurrent `close(perf_fd)` cannot run `PerfEventFdOwner::drop` before registration.
        let perf_extract = {
            let proc = held_proc.as_ref().expect("held_proc initialized");
            super::uring_security::extract_perf_event_for_mmap(proc, fd)
        };
        if let Some((perf_owner, owner_cgroup)) = perf_extract {
            drop(held_proc);
            return super::uring_security::mmap_perf_event_transactional(
                &perf_owner,
                owner_cgroup,
                offset as u64,
                length_aligned,
                is_shared,
                prot,
                |backing| {
                    mmap_attach_shared_backing_slice_with_max_prot(
                        addr,
                        length_aligned,
                        prot,
                        PROT_READ | PROT_WRITE,
                        arm,
                        backing,
                        0,
                        None,
                    )
                },
            );
        }
        // Check `BPF_MAP_TYPE_RINGBUF` consumer/producer/data ring mmap outside PCB lock.
        let bpf_rb_extract = {
            let proc = held_proc.as_ref().expect("held_proc initialized");
            super::uring_security::extract_bpf_ringbuf_for_mmap(proc, fd)
        };
        if let Some((map_state, can_read, owner_cgroup)) = bpf_rb_extract {
            drop(held_proc);
            let (backing, page_offset, max_prot) =
                super::uring_security::init_bpf_ringbuf_mmap_backing(
                    &map_state,
                    can_read,
                    owner_cgroup,
                    offset as u64,
                    length_aligned,
                    is_shared,
                    prot,
                )?;
            drop(map_state);
            return mmap_attach_shared_backing_slice_with_max_prot(
                addr,
                length_aligned,
                prot,
                max_prot,
                arm,
                backing,
                page_offset,
                None,
            );
        }
        // Check `memfd_secret(447)` backing outside PCB/MmState locks.
        let secretmem_extract = {
            let proc = held_proc.as_ref().expect("held_proc initialized");
            super::uring_security::extract_secretmem_for_mmap(proc, fd)
        };
        if let Some((secret_state, owner_cgroup)) = secretmem_extract {
            drop(held_proc);
            let res = super::uring_security::mmap_secretmem_fd(
                &process,
                &secret_state,
                owner_cgroup,
                addr,
                length_aligned,
                offset as u64,
                is_shared,
                prot,
                arm,
            );
            drop(secret_state);
            return res;
        }
    }

    let file_region = if is_file {
        let file_offset = validate_file_mmap_offset(offset, length_aligned)?;
        if fd < 0 {
            return Err(SyscallError::EBADF);
        }
        let cloned_fd = {
            let proc = held_proc.take().expect("held_proc available");
            let fd_ref = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
            fd_ref.try_clone_box().map_err(|_| SyscallError::ENOMEM)?
        };
        let require_write = is_shared && (prot & PROT_WRITE != 0);
        if cloned_fd.check_dev_zero_mmap(require_write, (prot & PROT_EXEC) != 0)? {
            // Linux `/dev/zero` mmap semantics: map fresh anonymous zero-filled
            // memory (MAP_PRIVATE or MAP_SHARED anonymous), independent of any
            // file page-cache backing.
            drop(cloned_fd);
            is_file = false;
            None
        } else {
            let backing = cloned_fd.mmap_backing(require_write)?;
            let ima_pin = check_file_mapping(lsm_current_process_ctx, &backing, prot, flags)?;
            let file_size = backing.file_size()?;
            let peer_state = if is_shared && backing.mmio_phys_range().is_none() {
                Some(crate::process::SharedFilePeerState::try_new()?)
            } else {
                None
            };
            let initial_shared_pages =
                if prot == PROT_NONE && is_shared && backing.mmio_phys_range().is_none() {
                    crate::process::SharedFilePages::try_new_pinned_reservation(
                        Arc::clone(&backing),
                        file_offset / 0x1000,
                        length_aligned / 0x1000,
                    )?
                } else {
                    None
                };
            drop(cloned_fd);
            let mut region = crate::process::FileMmapRegion::new(
                backing,
                file_offset,
                length_aligned,
                is_shared,
                file_size,
                initial_shared_pages,
                false,
            );
            region.peer_state = peer_state;
            region.ima_pin = ima_pin;
            Some(region)
        }
    } else {
        #[cfg(feature = "kcov")]
        {
            coverage::trace_pc(1054); // sys_mmap anonymous mapping path
        }
        None
    };

    let is_prot_none = prot == PROT_NONE;

    // PROT_NONE (prot=0) should create non-present mapping
    // that faults on access (guard page behavior). Mirror sys_mprotect.
    let mut page_flags = if is_prot_none {
        PageTableFlags::empty()
    } else {
        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE
    };

    // PROT_WRITE
    if prot & 0x2 != 0 {
        page_flags |= PageTableFlags::WRITABLE;
    }

    // PROT_EXEC (x86_64使用NX位表示不可执行)
    if prot & 0x4 == 0 {
        page_flags |= PageTableFlags::NO_EXECUTE;
    }

    // Three-phase mmap to respect documented lock
    // ordering (PT_LOCK before Process::inner in lock_ordering.rs) while still
    // preventing address-space races.
    //
    // Phase 1 (Process lock): select/validate address, reserve in mmap_regions
    //   with a PENDING_MAP flag so concurrent mmap/munmap see it as occupied.
    // Phase 2 (no Process lock): populate through EagerPopulator, whose bounded
    //   with_current_manager() holds acquire PT_LOCK.
    // Phase 3 (Process lock): commit (clear pending flag), or rollback on failure.
    // Inhibit concurrent `fork()` across overlap eviction and Phase 1..3 so
    // multithreaded `mmap()` never returns non-POSIX `EAGAIN` during `fork()`.
    // On the uncontended anonymous path we preserve `held_proc` without an
    // extra Process lock round-trip.
    let _fork_inhibit = {
        let fast_guard = if let Some(proc) = held_proc.as_ref() {
            let mut mm = proc.mm.lock();
            if !mm.fork_in_progress && mm.fork_waiters == 0 {
                mm.fork_inhibit = mm.fork_inhibit.saturating_add(1);
                Some(ForkInhibitGuard(Arc::clone(&proc.mm)))
            } else {
                None
            }
        } else {
            None
        };
        match fast_guard {
            Some(guard) => guard,
            None => {
                drop(held_proc.take());
                ForkInhibitGuard::acquire_and_wait(&process)
            }
        }
    };

    // When `MAP_FIXED` targets a valid range that already contains
    // materialized VMAs in `mmap_regions`, evict those overlapping VMAs first
    // (outside `Process`/`MmState` locks for PT work) while protecting the user
    // stack window, active `brk`, and untracked ELF image pages.
    if shape.fixed {
        drop(held_proc.take());
        evict_map_fixed_overlaps(&process, pid, addr, length_aligned)?;
    }

    // Phase 1 operates on shared MmState via mm Arc.
    let (
        base,
        end,
        update_next,
        cgroup_id,
        old_next_mmap_addr,
        mm_arc,
        mm_peer_id,
        shared_region,
        lock_future,
        prefault_shared,
    ) = {
        let mut proc = match held_proc.take() {
            Some(guard) => guard,
            None => process.lock(),
        };
        let mm_arc: Arc<crate::process::MmLock> = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }

        // Re-check W^X / PR_SET_MDWE under `mm_arc.lock()` to close any
        // concurrent `prctl(PR_SET_MDWE)` TOCTOU race across CLONE_VM siblings.
        check_mmap_wx_policy(
            strict_wx,
            u64::from(mm.mdwe_flags),
            prot,
            !is_shared && !is_file,
        )?;

        // Enforce RLIMIT_AS when finite (N3.2a explicit overcommit boundary).
        if !may_expand_as(&proc, &mm, length_aligned as u64, 0) {
            return Err(SyscallError::ENOMEM);
        }

        // Bound mmap_regions to prevent kernel heap exhaustion DoS.
        // Without this check, unlimited PROT_NONE (or normal) mmaps can grow
        // the BTreeMap until alloc_error_handler panics the kernel. R192-RES-3:
        // checked before placement for every arm, as Linux checks map_count
        // before choosing the address.
        if mm.mmap_regions.len() >= runtime_max_map_count() {
            // Phase D: permanent debug-build site tag (E1). No addresses,
            // no data beyond the requested size — R159-17 gating style.
            #[cfg(debug_assertions)]
            kprintln!(
                "[ST-K3] mmap ENOMEM site=E1 stage=max_map_count len={} regions={}",
                length_aligned,
                mm.mmap_regions.len()
            );
            return Err(SyscallError::ENOMEM);
        }

        // Place the mapping.
        let align = if shape.hugetlb {
            mm::HUGE_PAGE_2M_SIZE
        } else {
            PAGE_SIZE
        };
        let first = arm.candidate(&mm, addr, length_aligned, align)?;
        let (base, end, update_next) = match check_mmap_range(&mm, first, length_aligned) {
            Ok(end) => {
                #[cfg(feature = "kcov")]
                if arm.is_fixed() {
                    coverage::trace_pc(1056); // sys_mmap exact placement
                }
                (first, end, arm == MmapArm::Auto)
            }
            Err(error) => {
                if let Some(errno) = mmap_range_errno(arm, error) {
                    #[cfg(feature = "kcov")]
                    if arm.is_fixed() {
                        coverage::trace_pc(1057); // sys_mmap exact placement refused
                    }
                    return Err(errno);
                }
                #[cfg(feature = "kcov")]
                {
                    coverage::trace_pc(1055); // sys_mmap hint fallback
                }
                let base = auto_mmap_base_aligned(&mm, length_aligned, align)?;
                let end = check_mmap_range(&mm, base, length_aligned).map_err(|error| {
                    mmap_range_errno(MmapArm::Auto, error).unwrap_or(SyscallError::EINVAL)
                })?;
                (base, end, true)
            }
        };

        let mcl_future = (mm.mlockall_flags & (MCL_FUTURE as u8)) != 0;
        let is_fault_shared_file = is_shared
            && file_region
                .as_ref()
                .is_some_and(|fr| fr.backing.shared_fault_lock().is_some());
        let lock_future = mcl_future && !is_prot_none && (!is_shared || is_fault_shared_file);
        let lock_onfault = (mm.mlockall_flags & (MCL_ONFAULT as u8)) != 0;
        if lock_future {
            check_mlock_limit(&proc, &mm, length_aligned as u64)?;
        }

        // Shared mappings reserve only bounded region metadata here;
        // their DATA charge is taken by the first page fault. Private mappings
        // retain the eager whole-range cgroup charge so memory.max / OOM / exact
        // return-to-baseline accounting remain unchanged, while default
        // `MAP_PRIVATE | MAP_ANONYMOUS` (without `MAP_POPULATE`, `MAP_HUGETLB`,
        // or eager `MCL_FUTURE`) defers physical frame allocation and PTE
        // installation to first page fault under the explicit `OvercommitPolicy`.
        let is_lazy_private = !is_file
            && !is_prot_none
            && !is_shared
            && !shape.populate
            && !shape.hugetlb
            && !(lock_future && !lock_onfault);
        if is_lazy_private {
            let pages = length_aligned / 0x1000;
            if !admit_lazy_anon_overcommit(pages) {
                return Err(SyscallError::ENOMEM);
            }
            let extra_pt = if shape.growsdown {
                if mm.madv_flags.len().saturating_add(2) > 1024 {
                    return Err(SyscallError::ENOMEM);
                }
                mm.madv_flags
                    .try_reserve(2)
                    .map_err(|_| SyscallError::ENOMEM)?;
                if lock_future {
                    mm.mmap_regions
                        .try_reserve(2)
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                growsdown_extra_pt_slots(
                    base,
                    length_aligned,
                    proc.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur,
                    !lock_future,
                )
            } else {
                0
            };
            mm.reserve_shared_fault_pt_extra(Some((base, length_aligned)), extra_pt)
                .map_err(|_| SyscallError::ENOMEM)?;
            if let Err(_charge_err) =
                cgroup::try_charge_memory(proc.cgroup_id, length_aligned as u64)
            {
                mm.reclaim_empty_shared_fault_pt_capacity();
                #[cfg(debug_assertions)]
                kprintln!(
                    "[ST-K3] mmap ENOMEM site=E2 stage=cgroup_charge cgroup={} len={} err={:?}",
                    proc.cgroup_id,
                    length_aligned,
                    _charge_err
                );
                return Err(SyscallError::ENOMEM);
            }
            let prot_flags = mmap_prot_to_flags(prot);
            let mlock_bit = if lock_future {
                MMAP_REGION_FLAG_MLOCKED
            } else {
                0
            };
            let committed_entry = MmapEntry::from_len_flags(
                length_aligned,
                prot_flags | MMAP_REGION_FLAG_LAZY_ANON | MMAP_REGION_FLAG_UNFAULTED | mlock_bit,
            );
            debug_validate_mmap_entry(committed_entry);
            if mm.mmap_regions.try_insert(base, committed_entry).is_err() {
                cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
            mm.clear_madv_flags_range(base, end);
            if shape.growsdown {
                if let Err(err) =
                    mm.update_madv_flags(base, end, crate::process::VMA_FLAG_GROWSDOWN, 0)
                {
                    mm.mmap_regions.remove(&base);
                    cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                    mm.reclaim_empty_shared_fault_pt_capacity();
                    return Err(err);
                }
            }
            mm.note_lazy_anon_inserted(base, length_aligned);
            mm.clear_mbind_policies_range(base, end);
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(length_aligned as u64);
            if lock_future {
                mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_add(length_aligned as u64);
            }
            if update_next || (arm != MmapArm::Low32 && mm.next_mmap_addr < end) {
                mm.next_mmap_addr = end;
            }
            drop(mm);
            drop(proc);
            return Ok(base);
        }

        // Default `MAP_PRIVATE` regular-file mappings (without `MAP_POPULATE`,
        // `MAP_HUGETLB`, or eager `MCL_FUTURE`) defer physical frame allocation
        // and file reads to first page fault via `handle_elf_demand_page_fault`
        // (matching Linux `mm/filemap.c` and avoiding eager 140+ MiB reads when
        // dynamic linkers map shared libraries like `libxul.so`).
        let is_lazy_private_file = is_file
            && !is_prot_none
            && !is_shared
            && !shape.populate
            && !shape.hugetlb
            && !(lock_future && !lock_onfault)
            && file_region
                .as_ref()
                .is_some_and(|fr| fr.backing.mmio_phys_range().is_none());
        if is_lazy_private_file {
            // Pre-reserve both VMA maps before cgroup charging and keep
            // `file_region` alive in the outer scope until locks drop so an
            // OOM rollback can never drop the last `Arc<Ext2Inode>` under
            // `Process -> MmState` spinlocks.
            mm.mmap_regions
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
            mm.file_regions
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
            mm.reserve_shared_fault_pt(Some((base, length_aligned)))
                .map_err(|_| SyscallError::ENOMEM)?;
            if let Err(_charge_err) =
                cgroup::try_charge_memory(proc.cgroup_id, length_aligned as u64)
            {
                mm.reclaim_empty_shared_fault_pt_capacity();
                #[cfg(debug_assertions)]
                kprintln!(
                    "[ST-K3] mmap ENOMEM site=E2 stage=cgroup_charge_file cgroup={} len={} err={:?}",
                    proc.cgroup_id,
                    length_aligned,
                    _charge_err
                );
                return Err(SyscallError::ENOMEM);
            }
            let prot_flags = mmap_prot_to_flags(prot);
            let mlock_bit = if lock_future {
                MMAP_REGION_FLAG_MLOCKED
            } else {
                0
            };
            let committed_entry = MmapEntry::from_len_flags(
                length_aligned,
                prot_flags | MMAP_REGION_FLAG_FILE | MMAP_REGION_FLAG_UNFAULTED | mlock_bit,
            );
            debug_validate_mmap_entry(committed_entry);
            if mm.mmap_regions.try_insert(base, committed_entry).is_err() {
                cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
            let mut fr = file_region.as_ref().unwrap().clone();
            fr.set_demand_paged(true);
            if mm.file_regions.try_insert(base, fr).is_err() {
                mm.mmap_regions.remove(&base);
                cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
            mm.clear_huge_policy_range(base, end);
            mm.clear_madv_flags_range(base, end);
            mm.clear_mbind_policies_range(base, end);
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(length_aligned as u64);
            if lock_future {
                mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_add(length_aligned as u64);
            }
            if update_next || (arm != MmapArm::Low32 && mm.next_mmap_addr < end) {
                mm.next_mmap_addr = end;
            }
            drop(mm);
            drop(proc);
            drop(file_region);
            return Ok(base);
        }

        if is_shared
            && !is_prot_none
            && file_region
                .as_ref()
                .is_some_and(|fr| fr.backing.shared_fault_lock().is_some())
        {
            mm.reserve_shared_fault_pt(Some((base, length_aligned)))
                .map_err(|_| SyscallError::ENOMEM)?;
        }
        let shared_region = if is_shared && !is_file {
            let region = crate::fork::SharedAnonRegion::try_new(base, length_aligned, prot)
                .map_err(|_| SyscallError::ENOMEM)?;
            mm.reserve_shared_fault_pt(Some((base, length_aligned)))
                .map_err(|_| SyscallError::ENOMEM)?;
            Some(region)
        } else {
            None
        };

        if shape.growsdown {
            if mm.madv_flags.len().saturating_add(2) > 1024 {
                return Err(SyscallError::ENOMEM);
            }
            mm.madv_flags
                .try_reserve(2)
                .map_err(|_| SyscallError::ENOMEM)?;
            // Pre-reserve an extra VMA slot and PT slots so eager/mlocked
            // `MAP_GROWSDOWN` mappings can still expand downward under the
            // allocation-free `#PF` contract.
            mm.mmap_regions
                .try_reserve(2)
                .map_err(|_| SyscallError::ENOMEM)?;
            let extra_pt = growsdown_extra_pt_slots(
                base,
                length_aligned,
                proc.effective_rlimit(crate::process::RLIMIT_STACK).rlim_cur,
                false,
            );
            mm.reserve_shared_fault_pt_extra(None, extra_pt)
                .map_err(|_| SyscallError::ENOMEM)?;
        }

        // Charge cgroup memory BEFORE inserting PENDING_MAP entry.
        if !is_prot_none && !is_shared {
            // Phase D: bind the error so the E2 tag names the variant;
            // the early-return semantics are unchanged.
            if let Err(_charge_err) =
                cgroup::try_charge_memory(proc.cgroup_id, length_aligned as u64)
            {
                mm.reclaim_empty_shared_fault_pt_capacity();
                #[cfg(debug_assertions)]
                kprintln!(
                    "[ST-K3] mmap ENOMEM site=E2 stage=cgroup_charge cgroup={} len={} err={:?}",
                    proc.cgroup_id,
                    length_aligned,
                    _charge_err
                );
                return Err(SyscallError::ENOMEM);
            }
        }

        // Reserve the region with PENDING_MAP flag before dropping locks.
        // Carry MMAP_REGION_FLAG_MLOCKED when `lock_future` reserves
        // `locked_vm_bytes` so a concurrent `munlockall()` clears this flag
        // atomically alongside `locked_vm_bytes = 0`.
        let phase1_flags = MMAP_REGION_FLAG_PENDING_MAP
            | if is_prot_none {
                MMAP_REGION_FLAG_PROT_NONE
            } else {
                0
            }
            | if is_shared {
                MMAP_REGION_FLAG_SHARED
            } else {
                0
            }
            | if is_file { MMAP_REGION_FLAG_FILE } else { 0 }
            | if lock_future {
                MMAP_REGION_FLAG_MLOCKED
            } else {
                0
            };
        // next-phase #11: fallible insert. `base` is a new key (overlap-checked
        // above), so this allocates a slot. On OOM, roll back the cgroup charge
        // made for the non-PROT_NONE case before returning ENOMEM — otherwise the
        // charge would leak with no region to account for it.
        if mm
            .mmap_regions
            .try_insert(
                base,
                MmapEntry::from_len_flags(length_aligned, phase1_flags),
            )
            .is_err()
        {
            if !is_prot_none && !is_shared {
                cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
            }
            if let Some(sr) = shared_region {
                crate::fork::SharedAnonRegion::drop_preemptible(sr);
            }
            mm.reclaim_empty_shared_fault_pt_capacity();
            // Phase D: site tag (E3) — Phase-1 VMA-map heap admission.
            #[cfg(debug_assertions)]
            kprintln!(
                "[ST-K3] mmap ENOMEM site=E3 stage=phase1_admission len={} regions={}",
                length_aligned,
                mm.mmap_regions.len()
            );
            return Err(SyscallError::ENOMEM);
        }

        if let Some(region) = shared_region.as_ref() {
            if mm
                .shared_regions
                .try_insert(base, Arc::clone(region))
                .is_err()
            {
                mm.mmap_regions.remove(&base);
                if let Some(sr) = shared_region {
                    crate::fork::SharedAnonRegion::drop_preemptible(sr);
                }
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
        }

        if let Some(region) = file_region.as_ref() {
            if mm.file_regions.try_insert(base, region.clone()).is_err() {
                mm.mmap_regions.remove(&base);
                if !is_prot_none && !is_shared {
                    cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                }
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
        }

        if shape.hugetlb {
            if mm
                .set_huge_policy(base, end, crate::process::HUGE_POLICY_HUGETLB)
                .is_err()
            {
                mm.mmap_regions.remove(&base);
                if shared_region.is_some() {
                    mm.shared_regions.remove(&base);
                }
                if file_region.is_some() {
                    mm.file_regions.remove(&base);
                }
                if !is_prot_none && !is_shared {
                    cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                }
                if let Some(sr) = shared_region {
                    crate::fork::SharedAnonRegion::drop_preemptible(sr);
                }
                mm.reclaim_empty_shared_fault_pt_capacity();
                return Err(SyscallError::ENOMEM);
            }
            mm.clear_madv_flags_range(base, end);
            mm.clear_mbind_policies_range(base, end);
        } else {
            mm.clear_huge_policy_range(base, end);
            mm.clear_madv_flags_range(base, end);
            if shape.growsdown {
                if let Err(err) =
                    mm.update_madv_flags(base, end, crate::process::VMA_FLAG_GROWSDOWN, 0)
                {
                    mm.mmap_regions.remove(&base);
                    if shared_region.is_some() {
                        mm.shared_regions.remove(&base);
                    }
                    if file_region.is_some() {
                        mm.file_regions.remove(&base);
                    }
                    if !is_prot_none && !is_shared {
                        cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
                    }
                    if let Some(sr) = shared_region {
                        crate::fork::SharedAnonRegion::drop_preemptible(sr);
                    }
                    mm.reclaim_empty_shared_fault_pt_capacity();
                    return Err(err);
                }
            }
            mm.clear_mbind_policies_range(base, end);
        }

        // Advance next_mmap_addr early so concurrent auto-mmaps don't collide
        // and wrapped automatic allocations resume directly after `end`.
        let old_next_mmap_addr = mm.next_mmap_addr;
        if update_next {
            mm.next_mmap_addr = end;
        }
        // Reserve `locked_vm_bytes` atomically in Phase 1 right after
        // `check_mlock_limit` so concurrent `MCL_FUTURE` mmaps cannot race
        // past `RLIMIT_MEMLOCK` while Phase 2 or eager prefault runs.
        if lock_future {
            mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_add(length_aligned as u64);
        }

        let cgroup_id = proc.cgroup_id;
        let mm_peer_id = mm.peer_mm_id();
        drop(mm);
        (
            base,
            end,
            update_next,
            cgroup_id,
            old_next_mmap_addr,
            mm_arc,
            mm_peer_id,
            shared_region,
            lock_future,
            shape.populate && !(lock_future && !lock_onfault),
        )
    }; // Process lock + MmState lock dropped here — Phase 1 complete

    // PROT_NONE is a pure address reservation per POSIX semantics.
    // No physical frames are allocated and no cgroup memory is charged until
    // protections are elevated (e.g. via mprotect) and a page fault triggers
    // demand allocation. The mmap_regions entry is committed with the
    // PROT_NONE flag so munmap/exit know not to uncharge or free frames.
    if is_prot_none {
        let len_with_flags = if is_file && is_shared {
            MmapEntry::prot_none_shared_file(length_aligned)
        } else if is_file {
            MmapEntry::prot_none_file(length_aligned)
        } else if is_shared {
            MmapEntry::from_len_flags(
                length_aligned,
                MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED,
            )
        } else {
            // Virgin private-anonymous PROT_NONE reservation has never had any
            // PTE or intermediate PT frame built, so tagging UNFAULTED lets a
            // subsequent Path A PROT_NONE -> real lazy upgrade preserve the
            // UNFAULTED munmap fast path without masking Path B leftover tables.
            MmapEntry::from_len_flags(
                length_aligned,
                MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_UNFAULTED,
            )
        };
        {
            let mut mm = mm_arc.lock();
            debug_validate_mmap_entry(len_with_flags);
            // next-phase #11: `base` is still present from Phase 1 (its
            // PENDING_MAP marker makes concurrent munmap/mprotect/fork bail), so
            // this is an in-place replace that never allocates; map_err keeps the
            // path total even in the impossible-realloc case.
            // Phase D: site tag (E4) — annotated-unreachable; the tag
            // exists to FALSIFY that annotation if it ever fires.
            mm.mmap_regions
                .try_insert(base, len_with_flags)
                .map_err(|_| {
                    #[cfg(debug_assertions)]
                    kprintln!(
                        "[ST-K3] mmap ENOMEM site=E4 stage=prot_none_commit len={}",
                        length_aligned
                    );
                    SyscallError::ENOMEM
                })?;
            if !update_next && arm != MmapArm::Low32 && mm.next_mmap_addr < end {
                mm.next_mmap_addr = end;
            }
        }

        // sync_vm_siblings_add_mmap is no longer needed — all
        // CLONE_VM siblings share the same MmState via Arc<Mutex<MmState>>.

        // Gate address-revealing log behind debug_assertions.
        #[cfg(debug_assertions)]
        kprintln!(
            "sys_mmap: pid={}, reserved {} bytes at 0x{:x} (PROT_NONE, no frames)",
            pid,
            length_aligned,
            base
        );

        return Ok(base);
    }

    // Cgroup charge moved into Phase 1 (under process lock, before
    // PENDING_MAP insert). This eliminates the window where migration could
    // snapshot an uncharged PENDING_MAP entry. The old standalone charge call
    // and its rollback are no longer needed.

    // Populate the range in bounded holds. Frames are allocated and
    // zeroed with no lock held, at most POPULATE_CHUNK_PAGES pages are mapped
    // per PT_LOCK hold, and a fatal signal between chunks aborts the call. A
    // failure unmaps the range again and hands its tables to the error arm.
    // On success the populator yields the IDENTITIES of the
    // page-table frames it built, charged and ledgered in Phase 3 after PT_LOCK
    // is dropped (never a cgroup charge under PT_LOCK).
    // shared-anonymous mappings are demand-paged. The VMA and side
    // map were committed in Phase 1; leaf PTEs stay absent until a first
    // access invokes `handle_shared_page_fault`.
    let (pt_frames, shared_file_pages, shared_file_peer_lease) = if let Some(ref fr) = file_region {
        let pop_res: Result<
            (
                vec::Vec<x86_64::structures::paging::PhysFrame>,
                Option<crate::process::SharedFilePagesArc>,
                Option<Arc<()>>,
            ),
            (
                SyscallError,
                vec::Vec<x86_64::structures::paging::PhysFrame>,
                usize,
            ),
        > = if fr.shared {
            if let Some((mmio_phys, mmio_size)) = fr.backing.mmio_phys_range() {
                populate_mmio_shared_pages(
                    base,
                    length_aligned,
                    page_flags,
                    mmio_phys,
                    mmio_size,
                    fr.file_offset,
                )
                .map(|frames| (frames, None, None))
            } else if !page_flags.contains(x86_64::structures::paging::PageTableFlags::WRITABLE)
                && !fr.backing.is_writable()
                && fr.backing.shared_fault_lock().is_none()
                && fr.backing.allows_ro_demand_paging()
                && !shape.populate
                && !prefault_shared
                && length_aligned > 2 * 1024 * 1024
            {
                // Linux `mm/filemap.c` demand-paged read-only `MAP_SHARED` file
                // mapping (e.g. OpenJDK 25 139 MiB `lib/modules` jimage):
                // avoid eagerly allocating tens of thousands of PageCacheEntry
                // slots during `mmap()`; faults materialize individual 4 KiB
                // pages on demand via `handle_elf_demand_page_fault`.
                Ok((vec::Vec::new(), None, None))
            } else {
                match populate_file_shared_pages(
                    base,
                    length_aligned,
                    page_flags,
                    &fr.backing,
                    fr.file_offset,
                    fr.mapped_eof,
                ) {
                    Ok((mut frames, sfp)) => {
                        if sfp.is_writable() {
                            if let Some(ref peer) = fr.peer_state {
                                let (fp_start, fp_end) = fr.file_page_range();
                                match peer.register_writable(mm_peer_id, &sfp, fp_start, fp_end) {
                                    Ok(lease) => Ok((frames, Some(sfp), Some(lease))),
                                    Err(err) => {
                                        let mut unmap_pt =
                                            unmap_vma_pt_range(base, length_aligned, true)
                                                .map(|(_, t)| t)
                                                .unwrap_or_default();
                                        let survivors = crate::populate::count_unpruned(
                                            &mut frames,
                                            &mut unmap_pt,
                                        );
                                        drop(sfp);
                                        Err((err, unmap_pt, survivors))
                                    }
                                }
                            } else {
                                Ok((frames, Some(sfp), None))
                            }
                        } else {
                            Ok((frames, Some(sfp), None))
                        }
                    }
                    Err(err) => Err(err),
                }
            }
        } else {
            populate_file_private_pages(
                base,
                length_aligned,
                page_flags,
                fr.backing.as_ref(),
                fr.file_offset,
                fr.mapped_eof,
            )
            .map(|frames| (frames, None, None))
        };
        match pop_res {
            Ok(triple) => triple,
            Err((error, mut rollback_tables, rollback_survivors)) => {
                let (rollback_cgroup_id, removed_file) = {
                    let proc = process.lock();
                    let mut mm = mm_arc.lock();
                    let removed_entry = mm.mmap_regions.remove(&base);
                    let removed_file = mm.file_regions.remove(&base);
                    if removed_entry.is_some_and(|e| e.is_mlocked()) {
                        mm.locked_vm_bytes =
                            mm.locked_vm_bytes.saturating_sub(length_aligned as u64);
                    }
                    mm.clear_madv_flags_range(base, end);
                    if update_next && mm.next_mmap_addr == end {
                        mm.next_mmap_addr = old_next_mmap_addr;
                    }
                    let (debit, charge) =
                        mm.settle_failed_populate(&rollback_tables, rollback_survivors);
                    if debit > 0 {
                        cgroup::uncharge_memory(proc.cgroup_id, debit);
                    }
                    if charge > 0 {
                        cgroup::charge_memory_forced(proc.cgroup_id, charge);
                    }
                    (proc.cgroup_id, removed_file)
                };
                if !is_shared {
                    cgroup::uncharge_memory(rollback_cgroup_id, length_aligned as u64);
                }
                {
                    let mut fa = mm::memory::FrameAllocator::new();
                    for f in rollback_tables.drain(..) {
                        fa.deallocate_frame(f);
                    }
                }
                drop(removed_file);
                drop(file_region);
                return Err(error);
            }
        }
    } else if shape.hugetlb {
        match populate_huge_2m_pages(base, length_aligned, page_flags) {
            Ok(frames) => (frames, None, None),
            Err(failed) => {
                let rollback_cgroup_id = {
                    let proc = process.lock();
                    let mut mm = mm_arc.lock();
                    let removed_entry = mm.mmap_regions.remove(&base);
                    if removed_entry.is_some_and(|e| e.is_mlocked()) {
                        mm.locked_vm_bytes =
                            mm.locked_vm_bytes.saturating_sub(length_aligned as u64);
                    }
                    mm.clear_huge_policy_range(base, end);
                    mm.clear_madv_flags_range(base, end);
                    mm.clear_mbind_policies_range(base, end);
                    if update_next && mm.next_mmap_addr == end {
                        mm.next_mmap_addr = old_next_mmap_addr;
                    }
                    failed.settle(&mut mm, proc.cgroup_id);
                    proc.cgroup_id
                };
                cgroup::uncharge_memory(rollback_cgroup_id, length_aligned as u64);
                let error = populate_errno(failed.error);
                drop(failed);
                if let Some(sr) = shared_region {
                    crate::fork::SharedAnonRegion::drop_preemptible(sr);
                }
                return Err(error);
            }
        }
    } else {
        let map_result = if is_shared {
            Ok(vec::Vec::new())
        } else {
            EagerPopulator::new("mmap", &process, base, length_aligned / 0x1000, page_flags).run()
        };

        // Cgroup: If mapping fails, rollback the memory charge and Phase 1
        // reservation to maintain correct accounting.
        // Remove reservation under process lock AND capture current
        // cgroup_id, then uncharge with the fresh id. The cached cgroup_id from
        // Phase 1 may be stale if cgroup migration occurred during PT operations.
        match map_result {
            Err(failed) => {
                // Phase D: site tags. E5 is data-frame exhaustion (including
                // the free-frame precheck), E6 page-table material.
                #[cfg(debug_assertions)]
                match failed.error {
                    crate::populate::PopulateError::NoMemory(
                        crate::populate::PopulateStage::MapPage,
                    ) => kprintln!(
                        "[ST-K3] mmap ENOMEM site=E6 stage=map_page len={}",
                        length_aligned
                    ),
                    crate::populate::PopulateError::NoMemory(stage) => kprintln!(
                        "[ST-K3] mmap ENOMEM site=E5 stage=frame_alloc len={} cause={:?}",
                        length_aligned,
                        stage
                    ),
                    crate::populate::PopulateError::Interrupted => {}
                }
                // Only a private mapping populates, so only it can fail here.
                let rollback_cgroup_id = {
                    let proc = process.lock();
                    let mut mm = mm_arc.lock();
                    let removed_entry = mm.mmap_regions.remove(&base);
                    if removed_entry.is_some_and(|e| e.is_mlocked()) {
                        mm.locked_vm_bytes =
                            mm.locked_vm_bytes.saturating_sub(length_aligned as u64);
                    }
                    mm.clear_madv_flags_range(base, end);
                    if update_next && mm.next_mmap_addr == end {
                        mm.next_mmap_addr = old_next_mmap_addr;
                    }
                    // Debit the ledgered tables the rollback pruned and
                    // charge the ones it built and could not prune, migration-atomic
                    // under this Process + MmState hold.
                    failed.settle(&mut mm, proc.cgroup_id);
                    proc.cgroup_id
                };
                cgroup::uncharge_memory(rollback_cgroup_id, length_aligned as u64);
                let error = populate_errno(failed.error);
                // Free-after-remove: the pruned tables reach the buddy only now.
                drop(failed);
                if let Some(sr) = shared_region {
                    crate::fork::SharedAnonRegion::drop_preemptible(sr);
                }
                return Err(error);
            }
            Ok(frames) => (frames, None, None),
        }
    };

    // The page-table-frame charge is exactly the
    // number of recorded PT/PD/PDPT frame identities — `RecordingFrameAllocator`
    // records only the frames `map_to` pulled for intermediate tables; the leaf
    // DATA frame went through `allocate_data_frame` (unrecorded). No data-page
    // subtraction is needed (the count is already PT-only, by identity).
    let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);

    // Phase 3: Commit the reservation (clear PENDING_MAP) AND record the
    // page-table-frame kmem in the SAME Process-lock critical section. Doing both
    // under the Process lock — the sanctioned Process → MmState → cgroup order,
    // exactly like the Phase-1 DATA charge at the top of this fn — makes this
    // mutually exclusive with cgroup migration, which holds the Process lock
    // across compute_cgroup_charged_bytes + the cgroup_id update. So the
    // forced pt charge and the pt_charged_bytes mirror land atomically w.r.t.
    // migration, and no transient mirror field is needed.
    //
    // The pt charge is a SOFT / forced charge (charge_memory_forced), NOT a
    // hard try_charge_memory. The page-table-frame count is knowable only AFTER
    // map_to has run (IM-14: "delta known only after the mutation ⇒ soft cap"),
    // and by then the frames physically exist. A hard reject here would have to
    // free the already-built intermediate PT tables (a leak-prone rollback that
    // would ORPHAN them uncharged → a partial memory.max bypass); instead we KEEP
    // and CHARGE them, accepting a bounded overshoot (≤ this one mapping's pt
    // delta, ~1/512 of the data that already passed the Phase-1 HARD gate). The
    // HARD gate on the NEXT allocation re-enforces memory.max, so this is the
    // over-count-safe / never-under-count direction — it cannot bypass memory.max.
    // Store protection bits so procfs /proc/[pid]/maps shows accurate perms.
    let prot_flags = mmap_prot_to_flags(prot);
    let is_demand_shared_file = is_file
        && is_shared
        && shared_file_pages.is_none()
        && file_region
            .as_ref()
            .is_some_and(|fr| fr.backing.mmio_phys_range().is_none());
    let committed_len_with_flags = MmapEntry::from_len_flags(
        length_aligned,
        prot_flags
            | if is_shared {
                MMAP_REGION_FLAG_SHARED
            } else {
                0
            }
            | if is_file { MMAP_REGION_FLAG_FILE } else { 0 }
            | if is_demand_shared_file {
                MMAP_REGION_FLAG_UNFAULTED
            } else {
                0
            }
            | if lock_future {
                MMAP_REGION_FLAG_MLOCKED
            } else {
                0
            },
    );
    let eager_mlock_fault_shared = lock_future
        && (mm_arc.lock().mlockall_flags & (MCL_ONFAULT as u8)) == 0
        && shared_file_pages
            .as_ref()
            .is_some_and(|sfp| sfp.fault_on_access);
    let mlock_shared_fr = {
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        // Respect any concurrent `munlockall()` that cleared MLOCKED on the
        // Phase-1 `PENDING_MAP` entry while Phase 2 ran.
        let still_mlocked = mm.mmap_regions.get(&base).is_some_and(|e| e.is_mlocked());
        let final_entry = if still_mlocked {
            committed_len_with_flags
        } else {
            committed_len_with_flags.without_mlocked()
        };
        let run_eager_mlock = eager_mlock_fault_shared && still_mlocked;
        // next-phase #11: `base` is still present from Phase 1 (PENDING_MAP), so
        // this is an in-place replace clearing the flag — no allocation.
        let initial_entry = if run_eager_mlock {
            MmapEntry::from_len_flags(
                length_aligned,
                final_entry.flags() | MMAP_REGION_FLAG_PENDING_MPROTECT,
            )
        } else {
            final_entry
        };
        mm.mmap_regions
            .try_insert(base, initial_entry)
            .map_err(|_| {
                #[cfg(debug_assertions)]
                kprintln!(
                    "[ST-K3] mmap ENOMEM site=E8 stage=phase3_commit len={}",
                    length_aligned
                );
                SyscallError::ENOMEM
            })?;
        let mut mlock_fr_clone = None;
        if let Some(sfp) = shared_file_pages {
            if let Some(fr) = mm.file_regions.get_mut(&base) {
                let _ = fr.set_writable_peer_lease(shared_file_peer_lease);
                fr.set_demand_paged(sfp.fault_on_access);
                fr.shared_pages = Some(sfp);
                if run_eager_mlock {
                    mlock_fr_clone = Some(fr.clone());
                }
            }
        } else if is_file && is_shared {
            if let Some(fr) = mm.file_regions.get_mut(&base) {
                if fr.backing.mmio_phys_range().is_none() {
                    fr.set_demand_paged(true);
                }
            }
        }
        if !is_shared {
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(length_aligned as u64);
        }
        if !update_next && arm != MmapArm::Low32 && mm.next_mmap_addr < end {
            mm.next_mmap_addr = end;
        }
        if pt_bytes > 0 {
            let ledgered = if mm.pt_charged_frames.try_reserve(pt_frames.len()).is_ok() {
                let mut all_fresh = true;
                for f in &pt_frames {
                    match mm
                        .pt_charged_frames
                        .try_insert(f.start_address().as_u64(), ())
                    {
                        Ok(None) => {}
                        Ok(Some(_)) => {
                            debug_assert!(
                                false,
                                "pt ledger frame aliased — free-after-remove invariant violated"
                            );
                            all_fresh = false;
                        }
                        Err(_) => {
                            all_fresh = false;
                            break;
                        }
                    }
                }
                all_fresh
            } else {
                false
            };
            cgroup::charge_memory_forced(proc.cgroup_id, pt_bytes);
            mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_add(pt_bytes);
            if ledgered {
                if !mm.pt_ledger_authoritative {
                    mm.pt_ledger_authoritative = true;
                }
            } else {
                for f in &pt_frames {
                    mm.pt_charged_frames.remove(&f.start_address().as_u64());
                }
                mm.pt_inherited_bytes = mm.pt_inherited_bytes.saturating_add(pt_bytes);
            }
        }
        mlock_fr_clone
    };

    if let Some(ref mlock_fr) = mlock_shared_fr {
        match crate::fork::populate_locked_shared_file(&process, base, mlock_fr) {
            Ok(()) => {
                let mut mm = mm_arc.lock();
                if let Some(slot) = mm.mmap_regions.get_mut(&base) {
                    *slot = if slot.is_mlocked() {
                        committed_len_with_flags
                    } else {
                        committed_len_with_flags.without_mlocked()
                    };
                }
            }
            Err(err) => {
                let (removed_leaves, table_frames) =
                    unmap_vma_pt_range(base, length_aligned, true).unwrap_or((0, vec::Vec::new()));
                let detached_fr = {
                    let proc = process.lock();
                    let mut mm = mm_arc.lock();
                    let _ = mm.sample_hiwater_rss();
                    let removed_entry = mm.mmap_regions.remove(&base);
                    let detached = mm.file_regions.remove(&base);
                    if removed_entry.is_some_and(|e| e.is_mlocked()) {
                        mm.locked_vm_bytes =
                            mm.locked_vm_bytes.saturating_sub(length_aligned as u64);
                    }
                    if removed_leaves > 0 {
                        mm.shared_fault_resident_pages = mm
                            .shared_fault_resident_pages
                            .saturating_sub(removed_leaves as u32);
                    }
                    if mm.pt_ledger_authoritative {
                        let pt_freed = mm.reclaim_pt_charges(
                            table_frames.iter().map(|f| f.start_address().as_u64()),
                        );
                        if pt_freed > 0 {
                            mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                            cgroup::uncharge_memory(proc.cgroup_id, pt_freed);
                        }
                    }
                    if update_next && mm.next_mmap_addr == end {
                        mm.next_mmap_addr = old_next_mmap_addr;
                    }
                    mm.reclaim_empty_shared_fault_pt_capacity();
                    detached
                };
                if !table_frames.is_empty() {
                    mm::buddy_allocator::free_physical_pages_batch(&table_frames);
                }
                drop(detached_fr);
                drop(mlock_shared_fr);
                if let Some(sr) = shared_region {
                    crate::fork::SharedAnonRegion::drop_preemptible(sr);
                }
                drop(file_region);
                return Err(err);
            }
        }
    }
    drop(mlock_shared_fr);

    // sync_vm_siblings_add_mmap is no longer needed — all
    // The side-map owns the committed Arc; release this phase-local handle so
    // unmap/exit can observe the precise last-owner transition.
    // Best-effort prefaulting must follow publication so the normal shared
    // fault path can validate the VMA and charge only the pages it installs.
    if prefault_shared
        && is_shared
        && file_region
            .as_ref()
            .is_some_and(|fr| fr.backing.shared_fault_lock().is_some())
    {
        let _ = madvise_populate_range(&mm_arc, pid, base, end, false);
    }
    drop(shared_region);
    drop(file_region);

    // CLONE_VM siblings share the same MmState via Arc<Mutex<MmState>>.

    // Note: Memory is already atomically charged via try_charge_memory() above.
    // No separate accounting call needed - charge/uncharge model is complete.

    // Gate address-revealing log behind debug_assertions.
    #[cfg(debug_assertions)]
    kprintln!(
        "sys_mmap: pid={}, mapped {} bytes at 0x{:x}",
        pid,
        length_aligned,
        base
    );

    Ok(base)
}

/// Preallocated live `userfaultfd` eviction state carried across unlocked
/// multi-VMA `munmap` sub-calls and `MREMAP_FIXED` destination-eviction +
/// source-relocation phases under a single `UffdEvictGuard`.
struct PreallocatedUffdTx {
    woken: mm::AdmittedVec<(Arc<crate::userfaultfd::UserfaultfdState>, usize, usize)>,
    retired: mm::AdmittedVec<crate::userfaultfd::MmUffdRange>,
    _evict_guard: crate::process::UffdEvictGuard,
}

impl PreallocatedUffdTx {
    fn wake_and_clear_retaining_capacity(&mut self) {
        for (uffd, ustart, uend) in self.woken.as_slice() {
            uffd.wake_range(*ustart, uend.saturating_sub(*ustart));
        }
        self.woken.clear_retaining_capacity();
        self.retired.clear_retaining_capacity();
    }
}

/// sys_munmap - 取消内存映射
///
/// 使用当前进程的地址空间进行取消映射，确保进程隔离
pub(super) fn sys_munmap(
    addr: usize,
    length: usize,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    sys_munmap_impl(addr, length, entry_proc, true, None)
}

/// Commit each sub-VMA at its normal point under Process -> MmLock. A sibling
/// must see the hole immediately, even while page-table work for the next
/// mapping is running without either lock.
fn remove_munmap_region(mm: &mut crate::process::MmState, addr: usize, in_batch: bool) -> bool {
    if in_batch {
        mm.mmap_regions.remove_in_batch(&addr).is_some()
    } else {
        mm.mmap_regions.remove(&addr).is_some()
    }
}

/// Stop at the first error and compact only the already-committed prefix.
/// Intervening writers may have compacted it earlier under the same MmLock.
fn unmap_sub_vmas(
    mm: &crate::process::MmLock,
    sub_vmas: &[(usize, usize)],
    mut unmap: impl FnMut(usize, usize) -> SyscallResult,
) -> SyscallResult {
    let result = sub_vmas
        .iter()
        .try_for_each(|&(base, len)| unmap(base, len).map(|_| ()));
    mm.lock().mmap_regions.finish_removals();
    result.map(|()| 0)
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn munmap_batch_preserves_split_edges_and_stops_at_first_error() {
    use crate::process::{MmLock, MmState};

    mm::publish_heap_budgets();
    let sub_vmas = [
        (0x2000, PAGE_SIZE),
        (0x3000, PAGE_SIZE),
        (0x5000, PAGE_SIZE),
    ];
    for stop in 0..=sub_vmas.len() {
        let mut mm = MmState::new(0x1000_0000);
        let page = MmapEntry::prot_none(PAGE_SIZE);
        let pair = MmapEntry::prot_none(2 * PAGE_SIZE);
        for (base, entry) in [
            (0x1000, pair),
            (0x3000, page),
            (0x5000, pair),
            (0x8000, pair),
        ] {
            mm.mmap_regions.try_insert(base, entry).unwrap();
        }
        split_mmap_boundaries_with_sfps(&mut mm, 0x2000, 0x6000, true, None, &mut [None, None])
            .unwrap();
        let mm = MmLock::new(mm);
        let mut visited = 0;
        let result = unmap_sub_vmas(&mm, &sub_vmas, |base, len| {
            let mut state = mm.lock();
            assert_eq!((base, len), sub_vmas[visited]);
            assert_eq!(state.mmap_regions.range(0x2000..base).count(), 0);
            let slot = state.mmap_regions.get_mut(&base).unwrap();
            assert_eq!(*slot, page);
            *slot = page.with_pending_unmap();
            visited += 1;
            if visited - 1 == stop {
                // Model the failed huge-page split before any leaf teardown.
                *slot = page;
                return Err(SyscallError::ENOMEM);
            }
            assert!(remove_munmap_region(&mut state, base, true));
            Ok(0)
        });
        if stop < sub_vmas.len() {
            assert_eq!(result, Err(SyscallError::ENOMEM));
            assert_eq!(visited, stop + 1);
        } else {
            assert_eq!(result, Ok(0));
            assert_eq!(visited, stop);
        }
        let mut state = mm.lock();
        assert_eq!(state.mmap_regions.finish_removals(), 0);
        assert_eq!(state.mmap_regions.len(), 6 - stop);
        assert_eq!(state.mmap_regions.get(&0x1000), Some(&page));
        assert_eq!(state.mmap_regions.get(&0x6000), Some(&page));
        assert_eq!(state.mmap_regions.get(&0x8000), Some(&pair));
        for (i, &(base, _)) in sub_vmas.iter().enumerate() {
            assert_eq!(state.mmap_regions.get(&base), (i >= stop).then_some(&page));
        }
    }
}

fn sys_munmap_impl(
    addr: usize,
    length: usize,
    entry_proc: Option<&ProcessArc>,
    allow_multi: bool,
    mut preallocated_uffd: Option<&mut PreallocatedUffdTx>,
) -> SyscallResult {
    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1060); // sys_munmap entry
    }

    use mm::memory::FrameAllocator;
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::Page;
    use x86_64::VirtAddr;

    // 验证参数
    if addr & 0xfff != 0 {
        return Err(SyscallError::EINVAL);
    }

    if length == 0 {
        return Err(SyscallError::EINVAL);
    }

    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1061); // sys_munmap validation passed
    }

    // 获取当前进程（复用 syscall 入口已解析的 ProcessArc）
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = match entry_proc {
        Some(proc_arc) => proc_arc.clone(),
        None => get_process(pid).ok_or(SyscallError::ESRCH)?,
    };
    // 对齐到页边界（使用 checked_add 防止整数溢出）
    let length_aligned = length.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let end = addr
        .checked_add(length_aligned)
        .filter(|&e| e <= crate::usercopy::USER_SPACE_TOP)
        .ok_or(SyscallError::EINVAL)?;

    // Three-phase munmap to respect documented lock
    // ordering while preventing concurrent munmap double-free.
    //
    // Phase 1 (Process lock): validate region, mark as PENDING_UNMAP so
    //   concurrent mmap/munmap can't race the PT operations.
    // Phase 2 (no Process lock): perform PT unmap via with_current_manager().
    // Phase 3 (Process lock): remove PCB record and uncharge cgroup.
    // Phase 1 operates on shared MmState via mm Arc.
    // Acquire both inhibit guards only at the top-level entry (`allow_multi`);
    // recursive single-VMA unmaps (`allow_multi == false`) already execute
    // under the outer guards and must not re-wait on `fork_waiters > 0`.
    let _fork_inhibit = if allow_multi {
        Some(ForkInhibitGuard::acquire_and_wait(&process))
    } else {
        None
    };
    let _swap_inhibit = if allow_multi {
        Some(SwapOutInhibitGuard::acquire_and_wait(&process))
    } else {
        None
    };
    let mut prepared_split_sfps = if allow_multi {
        prepare_split_pinned_file_sfps(&process, addr, end)?
    } else {
        PreparedSplitSfps::default()
    };
    let mut retired_split_sfps: [Option<crate::process::SharedFilePagesArc>; 2] = [None, None];
    let (
        recorded_length,
        committed_flags,
        mm_arc,
        has_huge_policy,
        tgid,
        mm_root_phys,
        unmap_sfp,
        mut munmap_uffd_woken,
        mut munmap_uffd_retired,
        _munmap_uffd_evict_guard,
    ) = {
        let mut proc = process.lock();
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mm_arc: Arc<crate::process::MmLock> = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }

        // `mseal(462)` forbids unmapping any sealed interval.
        if mm.is_range_sealed(addr, end) {
            return Err(SyscallError::EPERM);
        }
        if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end) {
            return Err(SyscallError::EBUSY);
        }
        // Sample the resident high-water mark once at the top-level munmap entry
        // rather than rescanning `mmap_regions` for every VMA in a multi-VMA range.
        if allow_multi {
            let _ = mm.sample_hiwater_rss();
        }

        let exact_match = mm
            .mmap_regions
            .get(&addr)
            .is_some_and(|e| mmap_region_len(*e) == length_aligned);
        if !exact_match {
            if !allow_multi {
                return Err(SyscallError::EINVAL);
            }
            // Multi-VMA or partial-VMA munmap (e.g. Go runtime freeing an arena
            // split by mprotect(PROT_NONE -> PROT_READ|PROT_WRITE)).
            let preceding = mm
                .mmap_regions
                .range(..addr)
                .next_back()
                .map(|(&base, &lf)| (base, lf));
            let preceding_overlaps = preceding.is_some_and(|(base, lf)| {
                let len = mmap_region_len(lf);
                len > 0 && base.saturating_add(len) > addr
            });
            let overlapping_count = mm
                .mmap_regions
                .range(addr..end)
                .count()
                .checked_add(usize::from(preceding_overlaps))
                .ok_or(SyscallError::ENOMEM)?;
            if overlapping_count == 0 {
                // POSIX/Linux munmap(2): unmapping a valid user address range
                // that contains no mappings is a no-op and succeeds with 0.
                return Ok(0);
            }
            if preceding_overlaps && preceding.is_some_and(|(_, lf)| lf.has_transient()) {
                return Err(SyscallError::EBUSY);
            }
            if mm
                .mmap_regions
                .range(addr..end)
                .any(|(_, lf)| lf.has_transient())
            {
                return Err(SyscallError::EBUSY);
            }
            if !lsm::is_permissive_noop() {
                let ctx = lsm_process_ctx_from(&proc)?;
                if lsm::hook_memory_munmap(&ctx, addr as u64, length_aligned as u64).is_err() {
                    return Err(SyscallError::EPERM);
                }
            }
            // Pre-admit UFFD removal across ALL overlapping sub-VMAs and
            // preallocate `sub_vmas` BEFORE splitting boundaries or tearing
            // down any earlier sub-VMA (e.g. a DRM mapping) so admission
            // refusal or active `uffd_evict_inhibit` fails atomically with
            // zero partial unmap.
            let mut clipped_uffd_ranges: mm::AdmittedVec<(usize, usize)> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            if !mm.uffd_ranges.is_empty() {
                clipped_uffd_ranges
                    .try_reserve_exact(overlapping_count)
                    .map_err(|_| SyscallError::ENOMEM)?;
                if let Some((pb, plf)) = preceding {
                    let plen = mmap_region_len(plf);
                    let pend = pb.saturating_add(plen);
                    if plen > 0 && pend > addr {
                        let cs = pb.max(addr);
                        let ce = pend.min(end);
                        if cs < ce {
                            clipped_uffd_ranges
                                .push_reserved((cs, ce))
                                .map_err(|_| SyscallError::ENOMEM)?;
                        }
                    }
                }
                for (&rb, &rlf) in mm.mmap_regions.range(addr..end) {
                    let rlen = mmap_region_len(rlf);
                    let cs = rb.max(addr);
                    let ce = rb.saturating_add(rlen).min(end);
                    if cs < ce {
                        clipped_uffd_ranges
                            .push_reserved((cs, ce))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
            }
            let prepared_multi_uffd =
                mm.try_prepare_remove_uffd_ranges(&[], clipped_uffd_ranges.as_slice())?;
            drop(clipped_uffd_ranges);
            if prepared_multi_uffd.is_none() && !mm.can_arm_uffd_evict_inhibit() {
                return Err(SyscallError::EAGAIN);
            }
            let mut sub_vmas: mm::AdmittedVec<(usize, usize)> =
                mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
            sub_vmas
                .try_reserve_exact(overlapping_count)
                .map_err(|_| SyscallError::ENOMEM)?;
            split_mmap_boundaries_with_sfps(
                &mut mm,
                addr,
                end,
                true,
                Some(&mut prepared_split_sfps),
                &mut retired_split_sfps,
            )?;
            for (&sub_base, &sub_lf) in mm.mmap_regions.range(addr..end) {
                let sub_len = mmap_region_len(sub_lf);
                if sub_len > 0 {
                    sub_vmas
                        .push_reserved((sub_base, sub_len))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }
            // Always arm an `UffdEvictGuard` across the recursive sub-VMA loop
            // (even when `uffd_ranges` was initially empty/disjoint) so no
            // concurrent `UFFDIO_REGISTER` can introduce new registrations
            // between sub-VMAs and force fallible preparation mid-unmap.
            let mut multi_uffd_tx = match prepared_multi_uffd {
                Some(prepared) => {
                    let (_, _, woken, retired, evict_guard) =
                        mm.commit_prepared_uffd_removal(prepared, &mm_arc);
                    PreallocatedUffdTx {
                        woken,
                        retired,
                        _evict_guard: evict_guard,
                    }
                }
                None => PreallocatedUffdTx {
                    woken: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    retired: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    _evict_guard: mm.try_arm_uffd_register_inhibit(&mm_arc)?,
                },
            };
            drop(mm);
            drop(proc);
            drop(retired_split_sfps);
            drop(prepared_split_sfps);
            let result = unmap_sub_vmas(&mm_arc, sub_vmas.as_slice(), |sub_base, sub_len| {
                sys_munmap_impl(
                    sub_base,
                    sub_len,
                    Some(&process),
                    false,
                    Some(&mut multi_uffd_tx),
                )
            });
            drop(multi_uffd_tx);
            return result;
        }

        // 检查该区域是否在 mmap 记录中（单次 BTreeMap 查找并就地标记 PENDING_UNMAP）
        let recorded_len_with_flags = *mm.mmap_regions.get(&addr).ok_or(SyscallError::EINVAL)?;

        // Reject if another operation is already in progress on this region.
        if recorded_len_with_flags.has_transient() {
            return Err(SyscallError::EBUSY);
        }

        let recorded_length = mmap_region_len(recorded_len_with_flags);
        // Capture committed per-region flags (e.g. PROT_NONE) so
        // we can skip cgroup uncharge for regions that were never charged.
        let committed_flags = recorded_len_with_flags.flags();

        // 验证长度匹配
        if recorded_length != length_aligned {
            return Err(SyscallError::EINVAL);
        }

        // Use lsm_process_ctx_from() instead of ProcessCtx::from_current()
        // to avoid deadlock. Skip credential RwLock when the active LSM policy is
        // the built-in PermissivePolicy no-op.
        if !lsm::is_permissive_noop() {
            let ctx = lsm_process_ctx_from(&proc)?;
            if lsm::hook_memory_munmap(&ctx, addr as u64, length_aligned as u64).is_err() {
                return Err(SyscallError::EPERM);
            }
        }

        // Fast path for untouched lazy private-anonymous mappings: UNFAULTED is
        // cleared under `MmState` lock BEFORE inserting any PTE (or growing via
        // mremap), so zero leaf PTEs and zero PT frames exist for this VMA.
        // Removing and uncharging here skips PT_LOCK, page-table walk, and TLB
        // shootdown completely while remaining linearizable with concurrent #PF.
        if (committed_flags & MMAP_REGION_FLAG_UNFAULTED) != 0
            && (committed_flags
                & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE))
                == 0
        {
            let standalone_uffd_removed = if let Some(tx) = preallocated_uffd.as_deref_mut() {
                mm.commit_preallocated_uffd_range_removal(
                    addr,
                    addr.saturating_add(recorded_length),
                    None,
                    &mut tx.woken,
                    &mut tx.retired,
                );
                None
            } else {
                Some(mm.try_remove_uffd_range_collect(
                    addr,
                    addr.saturating_add(recorded_length),
                    None,
                )?)
            };
            let was_present = remove_munmap_region(&mut mm, addr, !allow_multi);
            if was_present {
                mm.clear_huge_policy_range(addr, addr.saturating_add(recorded_length));
                mm.clear_madv_flags_range(addr, addr.saturating_add(recorded_length));
                mm.clear_mbind_policies_range(addr, addr.saturating_add(recorded_length));
                mm.note_lazy_anon_removed(addr, recorded_length);
                mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(recorded_length as u64);
                if (committed_flags & MMAP_REGION_FLAG_MLOCKED) != 0 {
                    mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(recorded_length as u64);
                }
                cgroup::uncharge_memory(proc.cgroup_id, length_aligned as u64);
            }
            mm.reclaim_empty_shared_fault_pt_capacity();
            drop(mm);
            drop(proc);
            if let Some(uffd_removed) = standalone_uffd_removed {
                uffd_removed.wake_and_drop();
            } else if let Some(tx) = preallocated_uffd.as_deref_mut() {
                tx.wake_and_clear_retaining_capacity();
            }
            return Ok(0);
        }

        let prepared_munmap_uffd = if preallocated_uffd.is_some() {
            None
        } else {
            mm.try_prepare_remove_uffd_ranges(&[], &[(addr, addr.saturating_add(recorded_length))])?
        };

        // Mark as pending-unmap in place so concurrent mmap/munmap can't race the PT ops.
        if let Some(slot) = mm.mmap_regions.get_mut(&addr) {
            *slot =
                MmapEntry::from_len_flags(recorded_length, committed_flags).with_pending_unmap();
        } else {
            return Err(SyscallError::EINVAL);
        }

        let has_huge_policy = mm.range_has_huge_policy(addr, addr.saturating_add(recorded_length))
            || (mm.thp_huge_pages_count > 0
                && (recorded_length != 0x1000 || current_as_va_has_huge_2m(addr)));
        let unmap_sfp = if (committed_flags & (MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE))
            == (MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE)
        {
            mm.file_regions.get(&addr).and_then(|fr| {
                fr.shared_pages
                    .as_ref()
                    .map(|sp| (Arc::clone(sp), fr.file_offset))
            })
        } else {
            None
        };
        let (_, _, munmap_uffd_woken, munmap_uffd_retired, munmap_uffd_evict_guard) =
            match prepared_munmap_uffd {
                Some(prepared) => mm.commit_prepared_uffd_removal(prepared, &mm_arc),
                None => (
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    crate::process::UffdEvictGuard::empty(),
                ),
            };

        // Do NOT capture cgroup_id here — it may change during
        // the lock-drop window (migration).  Re-read under lock in Phase 3.
        drop(mm);
        (
            recorded_length,
            committed_flags,
            mm_arc,
            has_huge_policy,
            tgid,
            mm_root_phys,
            unmap_sfp,
            munmap_uffd_woken,
            munmap_uffd_retired,
            munmap_uffd_evict_guard,
        )
    }; // Process lock + MmState lock dropped here — Phase 1 complete
    drop(retired_split_sfps);
    drop(prepared_split_sfps);

    // P0-2 / Round-5 P0-3: Disarm and restore any uprobes in `[addr, addr + length_aligned)`
    // BEFORE unmapping PTEs or releasing/freeing physical frames so cross-CR3
    // `cleanup_pending_uprobe_step_for_tid` cannot race frame deallocation, and
    // any subsequent Phase-2 error leaves original instructions intact.
    crate::probes::cleanup_uprobes_for_range(
        tgid,
        mm_root_phys,
        addr,
        addr.saturating_add(length_aligned),
        true,
    );

    // Single-page (4 KiB) zero-allocation fast path: avoids `UnmappedFrameBuf`
    // (~512-entry stack return), `free_batch` stack array, and `Vec<PhysFrame>`
    // heap allocation for pruned PT/PD frames, while executing ONE 4-level walk
    // (`unmap_single_user_page_with_flags_and_prune_no_flush`) and preserving 100% of
    // cross-CPU TLB shootdown, atomic dirty-PTE transfer, R171-CG1x0 free-after-remove
    // PT ledger accounting, and S2 data-frame scrubbing.
    // Skipped whenever `has_huge_policy` is set or if an unsplit 2 MiB PDE
    // occupies `addr` (e.g., after a partial VMA split whose PT split OOM'd).
    if length_aligned == 0x1000 && !has_huge_policy {
        use x86_64::structures::paging::{PageTableFlags, PhysFrame};

        enum SingleUnmapOutcome {
            Done(
                Option<(PhysFrame, PageTableFlags)>,
                [Option<PhysFrame>; 2],
                usize,
            ),
            NeedsHugeSplit,
        }

        let single_res: SingleUnmapOutcome = unsafe {
            mm::page_table::with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
                let vaddr = VirtAddr::new(addr as u64);
                if matches!(
                    manager.inspect_user_leaf(vaddr),
                    Some(mm::page_table::UserLeafEntry::Huge2M { .. })
                ) {
                    return (SingleUnmapOutcome::NeedsHugeSplit, false);
                }
                let (removed_leaf, pruned, pruned_len) =
                    manager.unmap_single_user_page_with_flags_and_prune_no_flush(vaddr);
                if removed_leaf.is_some() || pruned_len > 0 {
                    #[cfg(feature = "syscall_test")]
                    crate::fork::shared_fault_test::before_unmap_flush(pid, addr);
                    mm::flush_current_as_range(vaddr, 0x1000);
                    #[cfg(feature = "syscall_test")]
                    crate::fork::shared_fault_test::after_unmap_flush(pid, addr);
                }
                // `unmap_single_user_page_with_flags_and_prune_no_flush` clears only leaf
                // PTE / PDE / PDPTE entries and never writes lower-half PML4.
                (
                    SingleUnmapOutcome::Done(removed_leaf, pruned, pruned_len),
                    false,
                )
            })
        };

        if let SingleUnmapOutcome::Done(removed_leaf, pruned_tables, pruned_len) = single_res {
            // Transfer atomically-captured DIRTY bit into PAGE_CACHE outside PT_LOCK,
            // strictly after TLB shootdown and before `stage_dirty_shared_pages`.
            if let Some((frame, leaf_flags)) = removed_leaf {
                if leaf_flags.contains(PageTableFlags::DIRTY) {
                    if let Some((ref sfp, file_offset)) = unmap_sfp {
                        sfp.mark_dirty_for_unmapped_page(
                            addr,
                            file_offset,
                            addr,
                            frame.start_address().as_u64(),
                        );
                    }
                }
                let phys_addr = frame.start_address().as_u64() as usize;
                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                    mm::buddy_allocator::free_physical_pages_batch(&[frame]);
                }
            }
            drop(unmap_sfp);

            // Leak-safe stack carrier for up to 2 pruned table frames (PT + PD).
            struct InlineTableReclaim {
                frames: [Option<PhysFrame>; 2],
                len: usize,
                drained: bool,
            }
            impl Drop for InlineTableReclaim {
                fn drop(&mut self) {
                    if !self.drained && self.len > 0 {
                        let mut buf = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 2];
                        let mut n = 0usize;
                        for f in self.frames.iter().take(self.len).flatten() {
                            buf[n] = *f;
                            n += 1;
                        }
                        if n > 0 {
                            // SAFETY: pruned tables were proven 100% zero and flushed.
                            unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&buf[..n]) };
                        }
                        self.len = 0;
                    }
                }
            }
            let mut reclaim = InlineTableReclaim {
                frames: pruned_tables,
                len: pruned_len,
                drained: false,
            };
            let removed_leaf_count = usize::from(removed_leaf.is_some());

            let (shared_region_to_drop, file_region_to_drop, retired_empty_uffd) = {
                let proc = process.lock();
                let mut mm = mm_arc.lock();
                let cgroup_id = proc.cgroup_id;

                let was_present = remove_munmap_region(&mut mm, addr, !allow_multi);
                let retired_empty_uffd = if was_present {
                    mm.clear_huge_policy_range(addr, addr.saturating_add(recorded_length));
                    mm.clear_madv_flags_range(addr, addr.saturating_add(recorded_length));
                    mm.clear_mbind_policies_range(addr, addr.saturating_add(recorded_length));
                    if let Some(tx) = preallocated_uffd.as_deref_mut() {
                        mm.commit_preallocated_uffd_range_removal(
                            addr,
                            addr.saturating_add(recorded_length),
                            None,
                            &mut tx.woken,
                            &mut tx.retired,
                        );
                        None
                    } else {
                        mm.commit_preallocated_uffd_range_removal(
                            addr,
                            addr.saturating_add(recorded_length),
                            None,
                            &mut munmap_uffd_woken,
                            &mut munmap_uffd_retired,
                        );
                        if !mm.has_uffd_inhibit() {
                            mm.uffd_ranges.take_empty_capacity()
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };
                if was_present
                    && (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0
                    && (committed_flags & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED))
                        == 0
                {
                    mm.note_lazy_anon_removed(addr, recorded_length);
                } else if was_present && (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 {
                    mm.invalidate_lazy_anon_cache();
                }
                let shared_region = if committed_flags & MMAP_REGION_FLAG_SHARED != 0 {
                    mm.shared_regions.remove(&addr)
                } else {
                    None
                };
                let file_region = if committed_flags & MMAP_REGION_FLAG_FILE != 0 {
                    mm.file_regions.remove(&addr)
                } else {
                    None
                };

                if was_present && (committed_flags & MMAP_REGION_FLAG_MLOCKED) != 0 {
                    mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(recorded_length as u64);
                }

                let mut total_uncharge = 0u64;
                if was_present
                    && (committed_flags & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED))
                        == 0
                {
                    mm.vm_charged_bytes =
                        mm.vm_charged_bytes.saturating_sub(recorded_length as u64);
                    if (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 && removed_leaf_count > 0
                    {
                        mm.lazy_anon_resident_bytes =
                            mm.lazy_anon_resident_bytes.saturating_sub(0x1000);
                    } else if removed_leaf_count > 0
                        && file_region
                            .as_ref()
                            .is_some_and(|fr| !fr.shared && fr.is_demand_paged())
                    {
                        mm.private_file_resident_pages = mm
                            .private_file_resident_pages
                            .saturating_sub(removed_leaf_count as u32);
                    }
                    total_uncharge = total_uncharge.saturating_add(length_aligned as u64);
                } else if was_present
                    && (committed_flags & MMAP_REGION_FLAG_SHARED) != 0
                    && (committed_flags & MMAP_REGION_FLAG_PROT_NONE) == 0
                    && removed_leaf_count > 0
                {
                    if file_region.as_ref().is_some_and(|fr| {
                        fr.shared
                            && fr.shared_pages.is_none()
                            && fr.backing.mmio_phys_range().is_none()
                    }) {
                        let demand_bytes = (removed_leaf_count as u64).saturating_mul(0x1000);
                        mm.elf_charged_bytes = mm.elf_charged_bytes.saturating_sub(demand_bytes);
                        total_uncharge = total_uncharge.saturating_add(demand_bytes);
                    } else if file_region.as_ref().is_some_and(|fr| {
                        fr.shared
                            && fr
                                .shared_pages
                                .as_ref()
                                .is_some_and(|sfp| sfp.fault_on_access)
                    }) {
                        mm.shared_fault_resident_pages = mm
                            .shared_fault_resident_pages
                            .saturating_sub(removed_leaf_count as u32);
                    }
                }

                if mm.pt_ledger_authoritative {
                    let pt_freed = mm.reclaim_pt_charges(
                        reclaim
                            .frames
                            .iter()
                            .take(reclaim.len)
                            .flatten()
                            .map(|f| f.start_address().as_u64()),
                    );
                    if pt_freed > 0 {
                        mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                        total_uncharge = total_uncharge.saturating_add(pt_freed);
                    }
                }
                if total_uncharge > 0 {
                    cgroup::uncharge_memory(cgroup_id, total_uncharge);
                }
                (shared_region, file_region, retired_empty_uffd)
            };
            drop(retired_empty_uffd);
            drop(munmap_uffd_retired);
            drop(_munmap_uffd_evict_guard);
            if let Some(tx) = preallocated_uffd.as_deref_mut() {
                tx.wake_and_clear_retaining_capacity();
            } else {
                for (uffd, ustart, uend) in munmap_uffd_woken.as_slice() {
                    uffd.wake_range(*ustart, uend.saturating_sub(*ustart));
                }
            }
            drop(munmap_uffd_woken);

            if reclaim.len > 0 {
                let mut buf = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 2];
                let mut n = 0usize;
                for f in reclaim.frames.iter().take(reclaim.len).flatten() {
                    buf[n] = *f;
                    n += 1;
                }
                if n > 0 {
                    // SAFETY: pruned tables were proven 100% zero, flushed across CPUs,
                    // and removed from the per-AS PT ledger above.
                    unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&buf[..n]) };
                }
                reclaim.len = 0;
            }
            reclaim.drained = true;

            if let Some(sr) = shared_region_to_drop {
                crate::fork::SharedAnonRegion::drop_preemptible(sr);
            }
            if let Some(ref fr) = file_region_to_drop {
                fr.stage_dirty_shared_pages();
            }
            drop(file_region_to_drop);

            #[cfg(debug_assertions)]
            kprintln!(
                "sys_munmap: pid={}, unmapped {} bytes at 0x{:x}",
                pid,
                length_aligned,
                addr
            );
            return Ok(0);
        }
    }

    // Pre-split at most two partial boundary 2 MiB huge pages OUTSIDE PT_LOCK
    // BEFORE clearing any leaf so the subsequent chunked unmap is infallible
    // and OOM never leaks frames or leaves stale TLBs.
    if let Err(e) = split_partial_boundary_huge_pages(&process, &mm_arc, addr, length_aligned) {
        if let Some(slot) = mm_arc.lock().mmap_regions.get_mut(&addr) {
            *slot = MmapEntry::from_len_flags(recorded_length, committed_flags);
        }
        return Err(e);
    }

    // 使用基于当前 CR3 的页表管理器进行取消映射
    // Issue #109 §1.1:
    // Clear all leaf PTEs (batched per 2 MiB PT, zero per-page invlpg) and
    // detach any now-empty PT/PD tables under PT_LOCK, perform ONE combined
    // cross-CPU TLB/paging-structure shootdown BEFORE dropping PT_LOCK, then
    // release PAGE_REF_COUNT and batch-free last-reference data frames OUTSIDE
    // PT_LOCK (with interrupts enabled). Reclaimed PT/PD frames are published
    // to the buddy strictly AFTER Phase 3 removes them from the per-AS ledger.
    // Bound each PT_LOCK (IF=0) hold in sys_munmap to at most 2 MiB (512 pages,
    // one full PT table). Normal ranges <= 2 MiB execute in a single hold with zero
    // extra overhead (preserving ST-K2-P2(b) remote-holder oracle); larger ranges
    // flush, batch-free data frames outside PT_LOCK, and cond_resched() per 2 MiB chunk.
    const UNMAP_INLINE_CAP: usize = crate::populate::POPULATE_CHUNK_PAGES;
    struct UnmappedFrameBuf {
        inline: [core::mem::MaybeUninit<x86_64::structures::paging::PhysFrame>; UNMAP_INLINE_CAP],
        inline_len: usize,
        overflow: alloc::vec::Vec<x86_64::structures::paging::PhysFrame>,
        /// Stack-tracked 2 MiB contiguous huge-page run (zero heap allocation,
        /// so low-memory `munmap` never falls back to piecemeal subpage frees).
        huge_contig_base: u64,
        huge_contig_len: usize,
    }

    let mut table_frames: alloc::vec::Vec<x86_64::structures::paging::PhysFrame> =
        alloc::vec::Vec::new();
    let mut removed_leaf_count = 0usize;
    let mut chunk_off = 0usize;
    while chunk_off < length_aligned {
        let chunk_addr = addr + chunk_off;
        // Align chunk end to the next 2 MiB boundary so wholly-covered interior
        // 2 MiB huge pages are never split across two chunk holds.
        let next_2m =
            (chunk_addr & !(mm::HUGE_PAGE_2M_SIZE - 1)).saturating_add(mm::HUGE_PAGE_2M_SIZE);
        let chunk_len = (length_aligned - chunk_off).min(next_2m - chunk_addr);

        type ChunkUnmapTuple = (
            UnmappedFrameBuf,
            alloc::vec::Vec<x86_64::structures::paging::PhysFrame>,
            usize,
            [u64; 8],
            bool,
        );
        let unmap_result: Result<ChunkUnmapTuple, SyscallError> = unsafe {
            mm::page_table::with_current_manager_opt_sync(
                VirtAddr::new(0),
                |manager| -> (Result<ChunkUnmapTuple, SyscallError>, bool) {
                    use alloc::vec::Vec;
                    use x86_64::structures::paging::PhysFrame;

                    let mut frame_alloc = FrameAllocator::new();
                    let pages = chunk_len / 0x1000;
                    let mut unmapped = UnmappedFrameBuf {
                        inline: [core::mem::MaybeUninit::uninit(); UNMAP_INLINE_CAP],
                        inline_len: 0,
                        overflow: Vec::new(),
                        huge_contig_base: 0,
                        huge_contig_len: 0,
                    };
                    let track_huge_contig = chunk_len == mm::HUGE_PAGE_2M_SIZE;
                    if !track_huge_contig && pages > UNMAP_INLINE_CAP {
                        let _ = unmapped.overflow.try_reserve(pages - UNMAP_INLINE_CAP);
                    }

                    const SPARSE_FLUSH_MAX: usize = 16;
                    let mut sparse_vas = [VirtAddr::new(0); SPARSE_FLUSH_MAX];
                    let mut dirty_bitmap = [0u64; 8];
                    let mut any_dirty = false;
                    let track_dirty = unmap_sfp.is_some();
                    let mut removed_leaf = false;
                    let mut chunk_leaf_count = 0usize;
                    let mut huge_contig_broken = !track_huge_contig;
                    manager.unmap_user_range_with_flags_no_flush(
                        VirtAddr::new(chunk_addr as u64),
                        chunk_len,
                        |page, frame, leaf_flags| {
                            removed_leaf = true;
                            if track_dirty
                                && leaf_flags
                                    .contains(x86_64::structures::paging::PageTableFlags::DIRTY)
                            {
                                let page_va = page.start_address().as_u64() as usize;
                                let bit_idx = page_va.saturating_sub(chunk_addr) / 0x1000;
                                if bit_idx < 512 {
                                    dirty_bitmap[bit_idx / 64] |= 1u64 << (bit_idx % 64);
                                    any_dirty = true;
                                }
                            }
                            if chunk_leaf_count < SPARSE_FLUSH_MAX {
                                sparse_vas[chunk_leaf_count] = page.start_address();
                            }
                            chunk_leaf_count += 1;

                            let f_phys = frame.start_address().as_u64();
                            if !huge_contig_broken {
                                if unmapped.huge_contig_len == 0 {
                                    if (f_phys & ((mm::HUGE_PAGE_2M_SIZE as u64) - 1)) == 0 {
                                        unmapped.huge_contig_base = f_phys;
                                        unmapped.huge_contig_len = 1;
                                        return;
                                    }
                                    huge_contig_broken = true;
                                } else if f_phys
                                    == unmapped.huge_contig_base
                                        + (unmapped.huge_contig_len as u64) * 4096
                                    && unmapped.huge_contig_len < mm::HUGE_PAGE_2M_PAGES
                                {
                                    unmapped.huge_contig_len += 1;
                                    return;
                                } else {
                                    // Contiguity broke: spill the accumulated prefix into the
                                    // normal buffer so none of those frames are lost.
                                    huge_contig_broken = true;
                                    let prefix_base = unmapped.huge_contig_base;
                                    let prefix_len = unmapped.huge_contig_len;
                                    unmapped.huge_contig_base = 0;
                                    unmapped.huge_contig_len = 0;
                                    let mut prefix_flushed = false;
                                    for i in 0..prefix_len {
                                        let pf = PhysFrame::containing_address(
                                            x86_64::PhysAddr::new(prefix_base + (i as u64) * 4096),
                                        );
                                        if unmapped.inline_len < UNMAP_INLINE_CAP {
                                            unmapped.inline[unmapped.inline_len].write(pf);
                                            unmapped.inline_len += 1;
                                        } else if unmapped.overflow.try_reserve(1).is_ok() {
                                            unmapped.overflow.push(pf);
                                        } else {
                                            if !prefix_flushed {
                                                mm::flush_current_as_range(
                                                    VirtAddr::new(chunk_addr as u64),
                                                    chunk_len,
                                                );
                                                prefix_flushed = true;
                                            }
                                            let pa = pf.start_address().as_u64() as usize;
                                            if PAGE_REF_COUNT.release(pa).should_free_unmapped() {
                                                frame_alloc.deallocate_frame(pf);
                                            }
                                        }
                                    }
                                }
                            }

                            if unmapped.inline_len < UNMAP_INLINE_CAP {
                                unmapped.inline[unmapped.inline_len].write(frame);
                                unmapped.inline_len += 1;
                            } else if unmapped.overflow.try_reserve(1).is_ok() {
                                unmapped.overflow.push(frame);
                            } else {
                                // OOM fallback: flush this page FIRST, then release & free.
                                mm::flush_current_as_page(page.start_address());
                                let phys_addr = frame.start_address().as_u64() as usize;
                                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                                    frame_alloc.deallocate_frame(frame);
                                }
                            }
                        },
                    );

                    // Detach now-empty PT/PD tables BEFORE the flush so that when a
                    // table is collapsed, ONE flush invalidates both the cleared leaves
                    // and the cleared parent PDE/PDPTEs.
                    let mut chunk_tables: Vec<PhysFrame> = Vec::new();
                    let pruned_any = manager.prune_empty_tables_in_range_no_flush(
                        VirtAddr::new(chunk_addr as u64),
                        chunk_len,
                        &mut chunk_tables,
                    );

                    // Shared and COW leaves retain peer references, so every removed leaf
                    // and detached table must be invalidated across all participating CPUs
                    // BEFORE releasing PAGE_REF_COUNT or dropping any Phase-3 pin.
                    if removed_leaf || pruned_any {
                        // The remote-holder oracle pauses here, holding
                        // the AS PT lock, until a sibling's IF=0 shared fault is spinning.
                        #[cfg(feature = "syscall_test")]
                        if chunk_off == 0 {
                            crate::fork::shared_fault_test::before_unmap_flush(pid, addr);
                        }
                        if !pruned_any
                            && chunk_leaf_count > 0
                            && chunk_leaf_count <= SPARSE_FLUSH_MAX
                        {
                            // Sparse lazy-anon unmap (e.g., 34-page pthread stack with
                            // only 1-2 faulted pages): flush only the faulted leaf VAs
                            // instead of escalating the entire virtual span to full CR3.
                            mm::flush_current_as_pages(&sparse_vas[..chunk_leaf_count]);
                        } else if chunk_len > 0 {
                            mm::flush_current_as_range(VirtAddr::new(chunk_addr as u64), chunk_len);
                        } else if pruned_any {
                            mm::flush_current_as_all();
                        }
                        #[cfg(feature = "syscall_test")]
                        if chunk_off == 0 {
                            crate::fork::shared_fault_test::after_unmap_flush(pid, addr);
                        }
                    }

                    // Neither `unmap_user_range_with_flags_no_flush` nor
                    // `prune_empty_tables_in_range_no_flush` modifies lower-half PML4;
                    // skip redundant KPTI user-PML4 sync.
                    (
                        Ok((
                            unmapped,
                            chunk_tables,
                            chunk_leaf_count,
                            dirty_bitmap,
                            any_dirty,
                        )),
                        false,
                    )
                },
            )
        };

        let (unmapped_frames, chunk_tables, chunk_leaf_count, dirty_bitmap, any_dirty) =
            match unmap_result {
                Ok(tuple) => tuple,
                Err(e) => {
                    // Roll back the PENDING_UNMAP marker so the region remains usable.
                    let _ = mm_arc.lock().mmap_regions.try_insert(
                        addr,
                        MmapEntry::from_len_flags(recorded_length, committed_flags),
                    );
                    return Err(e);
                }
            };

        if any_dirty {
            if let Some((ref sfp, file_offset)) = unmap_sfp {
                sfp.mark_dirty_from_bitmap(addr, file_offset, chunk_addr, &dirty_bitmap);
            }
        }

        removed_leaf_count += chunk_leaf_count;
        if !chunk_tables.is_empty() {
            let _ = table_frames.try_reserve(chunk_tables.len());
            table_frames.extend(chunk_tables);
        }

        // Release PAGE_REF_COUNT and batch-scrub/free last-reference data frames
        // OUTSIDE PT_LOCK (with interrupts enabled), strictly after the cross-CPU
        // TLB shootdown completed above.
        if unmapped_frames.huge_contig_len == mm::HUGE_PAGE_2M_PAGES
            && unmapped_frames.inline_len == 0
            && unmapped_frames.overflow.is_empty()
        {
            release_contiguous_2m_huge_span(unmapped_frames.huge_contig_base);
        } else {
            use core::mem::MaybeUninit;
            use x86_64::structures::paging::PhysFrame;

            let mut free_batch = [MaybeUninit::<PhysFrame>::uninit(); UNMAP_INLINE_CAP];
            let mut free_len = 0usize;
            if unmapped_frames.huge_contig_len > 0 {
                for i in 0..unmapped_frames.huge_contig_len {
                    let frame = PhysFrame::containing_address(x86_64::PhysAddr::new(
                        unmapped_frames.huge_contig_base + (i as u64) * 4096,
                    ));
                    let phys_addr = frame.start_address().as_u64() as usize;
                    if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                        free_batch[free_len].write(frame);
                        free_len += 1;
                        if free_len == UNMAP_INLINE_CAP {
                            // SAFETY: all `UNMAP_INLINE_CAP` entries were written above.
                            // lint-repr-c-copy: allow (internal PhysFrame slice, never exposed to userspace)
                            let batch = unsafe {
                                core::slice::from_raw_parts(
                                    free_batch.as_ptr() as *const PhysFrame,
                                    UNMAP_INLINE_CAP,
                                )
                            };
                            mm::buddy_allocator::free_physical_pages_batch(batch);
                            free_len = 0;
                        }
                    }
                }
            }
            // SAFETY: elements `0..unmapped_frames.inline_len` were initialized via `.write(frame)`.
            // lint-repr-c-copy: allow (internal PhysFrame slice, never exposed to userspace)
            let inline_slice = unsafe {
                core::slice::from_raw_parts(
                    unmapped_frames.inline.as_ptr() as *const PhysFrame,
                    unmapped_frames.inline_len,
                )
            };
            for &frame in inline_slice.iter().chain(unmapped_frames.overflow.iter()) {
                let phys_addr = frame.start_address().as_u64() as usize;
                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                    free_batch[free_len].write(frame);
                    free_len += 1;
                    if free_len == UNMAP_INLINE_CAP {
                        // SAFETY: all `UNMAP_INLINE_CAP` entries were written above.
                        // lint-repr-c-copy: allow (internal PhysFrame slice, never exposed to userspace)
                        let batch = unsafe {
                            core::slice::from_raw_parts(
                                free_batch.as_ptr() as *const PhysFrame,
                                UNMAP_INLINE_CAP,
                            )
                        };
                        mm::buddy_allocator::free_physical_pages_batch(batch);
                        free_len = 0;
                    }
                }
            }
            if free_len > 0 {
                // SAFETY: elements `0..free_len` were written above.
                // lint-repr-c-copy: allow (internal PhysFrame slice, never exposed to userspace)
                let batch = unsafe {
                    core::slice::from_raw_parts(free_batch.as_ptr() as *const PhysFrame, free_len)
                };
                mm::buddy_allocator::free_physical_pages_batch(batch);
            }
        }

        chunk_off += chunk_len;
        if chunk_off < length_aligned {
            crate::scheduler_hook::cond_resched();
        }
    }
    drop(unmap_sfp);

    // A leak-safe carrier for the reclaimed PT/PD
    // table frames. The frames are published to the buddy ONLY after Phase 3 removes
    // them from the per-AS ledger (free-after-remove). On any early-return/panic
    // before the explicit drain, Drop frees them so a carried frame can never leak.
    struct TableFrameReclaim {
        frames: alloc::vec::Vec<x86_64::structures::paging::PhysFrame>,
        drained: bool,
    }
    impl Drop for TableFrameReclaim {
        fn drop(&mut self) {
            if !self.drained && !self.frames.is_empty() {
                // SAFETY: `prune_empty_tables_in_range_no_flush` only detaches
                // tables proven 100% zero by `table_empty()`, and the cross-CPU
                // TLB shootdown already completed before Phase 3.
                unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&self.frames) };
                self.frames.clear();
            }
        }
    }
    let mut reclaim = TableFrameReclaim {
        frames: table_frames,
        drained: false,
    };
    let (shared_region_to_drop, file_region_to_drop, retired_empty_uffd) = {
        // Folded Phase 3 —
        // ONE Process→MmState critical section (canonical order, matching sys_mmap
        // Phase 3) so the region removal, the DATA uncharge, AND the per-AS PT-ledger
        // reconcile all land atomically w.r.t. cgroup migration (which snapshots
        // compute_cgroup_charged_bytes under the Process lock, R155-5). The cgroup
        // uncharges run here with PT_LOCK already dropped — lock_ordering sanctions
        // cgroup helpers under the Process lock; never under PT_LOCK.
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        // Re-read cgroup_id under the lock — migration may have moved us during the
        // lock-free Phase 2 PT work.
        let cgroup_id = proc.cgroup_id;

        // Under shared MmState the first remover wins; a racing CLONE_VM sibling
        // sees the entry gone (the shared Mutex serializes; no double-remove).
        let was_present = remove_munmap_region(&mut mm, addr, !allow_multi);
        let retired_empty_uffd = if was_present {
            mm.clear_huge_policy_range(addr, addr.saturating_add(recorded_length));
            mm.clear_madv_flags_range(addr, addr.saturating_add(recorded_length));
            mm.clear_mbind_policies_range(addr, addr.saturating_add(recorded_length));
            if let Some(tx) = preallocated_uffd.as_deref_mut() {
                mm.commit_preallocated_uffd_range_removal(
                    addr,
                    addr.saturating_add(recorded_length),
                    None,
                    &mut tx.woken,
                    &mut tx.retired,
                );
                None
            } else {
                mm.commit_preallocated_uffd_range_removal(
                    addr,
                    addr.saturating_add(recorded_length),
                    None,
                    &mut munmap_uffd_woken,
                    &mut munmap_uffd_retired,
                );
                if !mm.has_uffd_inhibit() {
                    mm.uffd_ranges.take_empty_capacity()
                } else {
                    None
                }
            }
        } else {
            None
        };
        if was_present
            && (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0
            && (committed_flags & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED)) == 0
        {
            mm.note_lazy_anon_removed(addr, recorded_length);
        } else if was_present && (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 {
            mm.invalidate_lazy_anon_cache();
        }
        let shared_region = if committed_flags & MMAP_REGION_FLAG_SHARED != 0 {
            mm.shared_regions.remove(&addr)
        } else {
            None
        };
        let file_region = if committed_flags & MMAP_REGION_FLAG_FILE != 0 {
            mm.file_regions.remove(&addr)
        } else {
            None
        };

        if was_present && (committed_flags & MMAP_REGION_FLAG_MLOCKED) != 0 {
            mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(recorded_length as u64);
        }
        let mut total_uncharge = 0u64;
        // DATA leg: uncharge the region bytes only on the first remove and only for
        // a charged (non-PROT_NONE) region.
        if was_present
            && (committed_flags & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED)) == 0
        {
            mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(recorded_length as u64);
            if (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 && removed_leaf_count > 0 {
                mm.lazy_anon_resident_bytes = mm
                    .lazy_anon_resident_bytes
                    .saturating_sub((removed_leaf_count as u64).saturating_mul(0x1000));
            } else if removed_leaf_count > 0
                && file_region
                    .as_ref()
                    .is_some_and(|fr| !fr.shared && fr.is_demand_paged())
            {
                mm.private_file_resident_pages = mm
                    .private_file_resident_pages
                    .saturating_sub(removed_leaf_count as u32);
            }
            total_uncharge = total_uncharge.saturating_add(length_aligned as u64);
        } else if was_present
            && (committed_flags & MMAP_REGION_FLAG_SHARED) != 0
            && (committed_flags & MMAP_REGION_FLAG_PROT_NONE) == 0
            && removed_leaf_count > 0
        {
            if file_region.as_ref().is_some_and(|fr| {
                fr.shared && fr.shared_pages.is_none() && fr.backing.mmio_phys_range().is_none()
            }) {
                let demand_bytes = (removed_leaf_count as u64).saturating_mul(0x1000);
                mm.elf_charged_bytes = mm.elf_charged_bytes.saturating_sub(demand_bytes);
                total_uncharge = total_uncharge.saturating_add(demand_bytes);
            } else if file_region.as_ref().is_some_and(|fr| {
                fr.shared
                    && fr
                        .shared_pages
                        .as_ref()
                        .is_some_and(|sfp| sfp.fault_on_access)
            }) {
                mm.shared_fault_resident_pages = mm
                    .shared_fault_resident_pages
                    .saturating_sub(removed_leaf_count as u32);
            }
        }

        // PT leg: reconcile the ledger with the frames prune reclaimed. Uncharge a
        // reclaimed frame IFF this AS charged it (on mmap or mprotect Path-A;
        // frame-identity provenance) — never a guessed constant, so an UNCHARGED
        // brk/ELF frame that prune happened to reclaim is correctly NOT debited (defeats the
        // cross-origin memory.max bypass). Skipped while the ledger is
        // non-authoritative (a forked child's inherited basis: empty ledger →
        // nothing to remove; the basis rides to teardown, over-count-safe).
        if mm.pt_ledger_authoritative {
            let pt_freed =
                mm.reclaim_pt_charges(reclaim.frames.iter().map(|f| f.start_address().as_u64()));
            if pt_freed > 0 {
                mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                total_uncharge = total_uncharge.saturating_add(pt_freed);
            }
        }
        if total_uncharge > 0 {
            cgroup::uncharge_memory(cgroup_id, total_uncharge);
        }
        (shared_region, file_region, retired_empty_uffd)
    };
    drop(retired_empty_uffd);
    drop(munmap_uffd_retired);
    drop(_munmap_uffd_evict_guard);
    if let Some(tx) = preallocated_uffd {
        tx.wake_and_clear_retaining_capacity();
    } else {
        for (uffd, ustart, uend) in munmap_uffd_woken.as_slice() {
            uffd.wake_range(*ustart, uend.saturating_sub(*ustart));
        }
    }
    drop(munmap_uffd_woken);

    // NOW publish the reclaimed table frames to the
    // buddy — STRICTLY AFTER the ledger removal above. In the window a frame becomes
    // buddy-reusable it is already gone from the ledger and from pt_charged_bytes, so
    // a concurrent re-allocator that obtains it re-records it fresh (mmap Phase-3
    // try_insert ⇒ Ok(None)); there is no window where a live table is
    // buddy-free-and-charged or live-and-uncharged. The free runs lock-free (buddy
    // internal lock only) — zero new lock-ordering edge.
    {
        if !reclaim.frames.is_empty() {
            // SAFETY: every frame in `reclaim.frames` was verified 100% zero by
            // `table_empty()` in `prune_empty_tables_in_range_no_flush`, unlinked
            // from its parent PDE/PDPTE, flushed across all participating CPUs,
            // and removed from the per-AS PT ledger above. Returning them via
            // `free_prezeroed_pages_batch` skips redundant 4 KiB scrubbing and
            // seeds this CPU's pre-zeroed PCP magazine directly.
            unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(&reclaim.frames) };
            reclaim.frames.clear();
        }
        reclaim.drained = true;
    };

    // Drop the region outside Process/MmState locks and only after the PT
    // transaction has removed every present leaf. Its Drop releases the region
    // pin and first-toucher cgroup charges. Stage harvested dirty shared-file
    // pages while `file_region_to_drop` still holds its strong `Arc` so a
    // concurrent peer `msync(MS_SYNC)` cannot miss pages while `Drop` yields.
    if let Some(sr) = shared_region_to_drop {
        crate::fork::SharedAnonRegion::drop_preemptible(sr);
    }
    if let Some(ref fr) = file_region_to_drop {
        fr.stage_dirty_shared_pages();
    }
    drop(file_region_to_drop);

    // Gate address-revealing log behind debug_assertions.
    #[cfg(debug_assertions)]
    kprintln!(
        "sys_munmap: pid={}, unmapped {} bytes at 0x{:x}",
        pid,
        length_aligned,
        addr
    );

    Ok(0)
}

/// RAII guard that increments `mm.swap_out_inhibit` and waits for any in-flight
/// `kswapd` / `kcompactd` / `khugepaged` `swap_out_in_progress` quiesce window
/// to drain before returning. Prevents `mprotect`, `munmap`, `mlock`, and
/// `mlockall` from racing with `PTE_SWAP_WP` without returning non-POSIX `EAGAIN`.
struct SwapOutInhibitGuard(Arc<crate::process::MmLock>);

impl SwapOutInhibitGuard {
    fn acquire_and_wait(process: &ProcessArc) -> Self {
        let mm_arc = {
            let proc = process.lock();
            Arc::clone(&proc.mm)
        };
        let mut in_flight = {
            let mut mm = mm_arc.lock();
            mm.swap_out_inhibit = mm.swap_out_inhibit.saturating_add(1);
            mm.swap_out_in_progress
        };
        let guard = Self(Arc::clone(&mm_arc));
        while in_flight {
            crate::scheduler_hook::force_reschedule();
            in_flight = mm_arc.lock().swap_out_in_progress;
        }
        guard
    }
}

impl Drop for SwapOutInhibitGuard {
    fn drop(&mut self) {
        let mut guard = self.0.lock();
        guard.swap_out_inhibit = guard.swap_out_inhibit.saturating_sub(1);
    }
}

/// RAII guard that increments `mm.fork_inhibit` and waits for any in-flight
/// `fork()` (`mm.fork_in_progress`) snapshot/COW window to drain before
/// returning. Prevents multithreaded `mmap`, `mprotect`, `munmap`, `mremap`,
/// `brk`, `madvise`, `mlock*`, `msync`, and `mseal` calls from returning
/// non-POSIX `EAGAIN` while a sibling thread executes `fork()`.
struct ForkInhibitGuard(Arc<crate::process::MmLock>);

impl ForkInhibitGuard {
    fn acquire_and_wait_mm(mm_arc: Arc<crate::process::MmLock>) -> Self {
        loop {
            {
                let mut mm = mm_arc.lock();
                if !mm.fork_in_progress && mm.fork_waiters == 0 {
                    mm.fork_inhibit = mm.fork_inhibit.saturating_add(1);
                    drop(mm);
                    return Self(mm_arc);
                }
            }
            crate::scheduler_hook::force_reschedule();
            #[cfg(test)]
            {
                extern crate std;
                std::thread::yield_now();
            }
        }
    }

    fn acquire_and_wait(process: &ProcessArc) -> Self {
        let mm_arc = {
            let proc = process.lock();
            Arc::clone(&proc.mm)
        };
        Self::acquire_and_wait_mm(mm_arc)
    }
}

#[cfg(test)]
mod fork_inhibit_tests {
    extern crate std;
    use super::ForkInhibitGuard;
    use alloc::sync::Arc;

    #[test]
    fn fork_inhibit_guard_waits_for_in_flight_fork_and_writer_waiters() {
        let mm = Arc::new(crate::process::MmLock::new(crate::process::MmState::new(
            0x40_0000,
        )));
        mm.lock().fork_in_progress = true;

        let mm_bg = Arc::clone(&mm);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            let mut guard = mm_bg.lock();
            // While `fork_in_progress` is armed, waiters must not raise `fork_inhibit`.
            assert_eq!(guard.fork_inhibit, 0);
            guard.fork_in_progress = false;
        });

        let guard1 = ForkInhibitGuard::acquire_and_wait_mm(Arc::clone(&mm));
        assert!(!mm.lock().fork_in_progress);
        assert_eq!(mm.lock().fork_inhibit, 1);
        releaser.join().unwrap();

        // While a fork waiter is queued (`fork_waiters > 0`), new top-level
        // `ForkInhibitGuard` acquisitions must yield until the waiter clears.
        mm.lock().fork_waiters = 1;
        let mm_waiter = Arc::clone(&mm);
        let waiter_thread = std::thread::spawn(move || {
            let g2 = ForkInhibitGuard::acquire_and_wait_mm(Arc::clone(&mm_waiter));
            assert_eq!(mm_waiter.lock().fork_waiters, 0);
            drop(g2);
        });
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(mm.lock().fork_inhibit, 1);
        drop(guard1);
        assert_eq!(mm.lock().fork_inhibit, 0);
        mm.lock().fork_waiters = 0;
        waiter_thread.join().unwrap();
        assert_eq!(mm.lock().fork_inhibit, 0);
    }
}

impl Drop for ForkInhibitGuard {
    fn drop(&mut self) {
        let mut guard = self.0.lock();
        guard.fork_inhibit = guard.fork_inhibit.saturating_sub(1);
    }
}

/// mprotect 保护标志
pub(super) const PROT_READ: i32 = 0x1;
pub(super) const PROT_WRITE: i32 = 0x2;
pub(super) const PROT_EXEC: i32 = 0x4;
pub(super) const PROT_NONE: i32 = 0x0;

/// Reconcile requested permissions with the two COW states.
/// BIT_9 means a shared page whose current protection permits writes after a
/// private copy; BIT_10 tracks a shared read-only page with no write entitlement.
pub(super) fn reconcile_cow_mprotect_flags(
    current: PageTableFlags,
    mut requested: PageTableFlags,
) -> PageTableFlags {
    let has_uffd_wp = current.contains(mm::page_table::PTE_UFFD_WP);
    let has_swap_wp = current.contains(mm::page_table::PTE_SWAP_WP);
    let tracked = current.contains(cow_flag()) || current.contains(cow_readonly_flag());
    if tracked {
        if requested.contains(PageTableFlags::WRITABLE) {
            requested.remove(PageTableFlags::WRITABLE);
            requested.remove(cow_readonly_flag());
            requested.insert(cow_flag());
        } else {
            requested.remove(cow_flag());
            requested.insert(cow_readonly_flag());
        }
    }
    // Preserve software userfaultfd and swap/migration/collapse write-protection
    // across mprotect transitions so `mprotect(PROT_READ|PROT_WRITE)` can never
    // bypass `PTE_UFFD_WP` or `PTE_SWAP_WP` writer quiescing.
    if has_uffd_wp {
        requested.remove(PageTableFlags::WRITABLE);
        requested.insert(mm::page_table::PTE_UFFD_WP);
    }
    if has_swap_wp {
        requested.remove(PageTableFlags::WRITABLE);
        requested.insert(mm::page_table::PTE_SWAP_WP);
    }
    // Preserve hardware device-memory cache attributes (e.g. /dev/fb0 MMIO VRAM)
    // and the hardware DIRTY bit across mprotect permission transitions so MMIO
    // PTEs never become write-back RAM and written `MAP_PRIVATE` file pages
    // remain distinguishable from clean file pages after `mprotect(PROT_READ)`.
    let preserved_hw_attrs = current
        & (PageTableFlags::WRITE_THROUGH | PageTableFlags::NO_CACHE | PageTableFlags::DIRTY);
    requested.insert(preserved_hw_attrs);
    requested
}

/// Focused permission-state checks for forked read-only and write-entitled COW
/// mappings. Arithmetic/table rollback is covered by fork's companion test.
pub fn run_cow_mprotect_self_test() {
    let read =
        PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE | PageTableFlags::NO_EXECUTE;
    let write = read | PageTableFlags::WRITABLE;

    let promoted = reconcile_cow_mprotect_flags(read | cow_readonly_flag(), write);
    assert!(promoted.contains(cow_flag()));
    assert!(!promoted.contains(cow_readonly_flag()));
    assert!(!promoted.contains(PageTableFlags::WRITABLE));

    let demoted = reconcile_cow_mprotect_flags(read | cow_flag(), read);
    assert!(demoted.contains(cow_readonly_flag()));
    assert!(!demoted.contains(cow_flag()));
    assert!(!demoted.contains(PageTableFlags::WRITABLE));

    let exclusive = reconcile_cow_mprotect_flags(read, write);
    assert!(exclusive.contains(PageTableFlags::WRITABLE));
    assert!(!exclusive.contains(cow_flag()));
    assert!(!exclusive.contains(cow_readonly_flag()));

    let dirty_demoted = reconcile_cow_mprotect_flags(write | PageTableFlags::DIRTY, read);
    assert!(!dirty_demoted.contains(PageTableFlags::WRITABLE));
    assert!(dirty_demoted.contains(PageTableFlags::DIRTY));
}

/// sys_mprotect - 设置内存区域保护属性
///
/// # Arguments
/// * `addr` - 起始地址（必须页对齐）
/// * `len` - 区域长度
/// * `prot` - 保护标志 (PROT_READ, PROT_WRITE, PROT_EXEC)
///
/// # Returns
/// 成功返回 0，失败返回错误码
/// Return true iff `[addr, end)` is completely covered by one or more
/// page-aligned ELF `PT_LOAD` segments in `segments` (used for `PT_GNU_RELRO`
/// `mprotect` support).
#[inline]
fn elf_segments_cover(segments: &[(usize, usize)], addr: usize, end: usize) -> bool {
    if addr >= end || segments.is_empty() {
        return false;
    }
    let mut cursor = addr;
    loop {
        let mut advanced = false;
        for &(s, e) in segments {
            if s <= cursor && e > cursor {
                cursor = e;
                advanced = true;
                if cursor >= end {
                    return true;
                }
            }
        }
        if !advanced {
            return false;
        }
    }
}

/// Recheck the live attachment under MmState both at preflight and after
/// dropping the lock. A CLONE_VM sibling can replace the VMA at the same base.
fn check_shared_anon_mprotect(
    region: &crate::fork::SharedAnonRegion,
    prot: i32,
) -> Result<(), SyscallError> {
    if !region.allows_prot(prot) {
        return Err(SyscallError::EACCES);
    }
    Ok(())
}

/// Setting the transient claim leaves the VMA's resident contribution
/// unchanged. Account for this guard so the next commit can detect other writers.
fn claim_mprotect_entry(
    mm: &mut crate::process::MmLockGuard<'_>,
    base: usize,
    rss: &mut crate::process::MprotectRss,
) {
    if let Some(slot) = mm.mmap_regions.get_mut(&base) {
        slot.set_pending_mprotect();
        rss.observe_write(mm);
    }
}

/// Complete a claimed shared-anonymous demotion after the PTE shootdown.
/// Dropping MLOCKED and its charge is a single commit under MmState.
pub(super) fn commit_shared_anon_prot_none(
    mm: &mut crate::process::MmLockGuard<'_>,
    region_base: usize,
    rss: &mut crate::process::MprotectRss,
) {
    let Some(old) = mm.mmap_regions.get(&region_base).copied() else {
        return;
    };
    if !old.is_pending_mprotect() {
        return;
    }
    let live_len = old.len();
    if let Some(sr) = mm.shared_regions.get(&region_base) {
        sr.set_prot(PROT_NONE);
    }
    rss.before_demotion(mm);
    if let Some(slot) = mm.mmap_regions.get_mut(&region_base) {
        *slot = MmapEntry::from_len_flags(
            live_len,
            MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED,
        );
        if old.is_mlocked() {
            mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(live_len as u64);
        }
    }
}

#[cfg(test)]
mod shared_anon_mprotect_tests {
    use super::{
        check_shared_anon_mprotect, commit_shared_anon_prot_none, mmap_prot_to_flags, MmapEntry,
        SyscallError, MMAP_REGION_FLAG_SHARED, PROT_EXEC, PROT_NONE, PROT_READ, PROT_WRITE,
    };
    use crate::fork::{SharedAnonPages, SharedAnonRegion};
    use crate::process::{MmLock, MmState, MprotectRss};
    use alloc::sync::Arc;

    #[test]
    fn sysv_grant_survives_prot_none_and_fork() {
        mm::publish_heap_budgets();
        let backing = SharedAnonPages::try_new(0x2000).unwrap();
        let rw = PROT_READ | PROT_WRITE;
        let rx = PROT_READ | PROT_EXEC;
        for grant in [PROT_READ, rw, rx] {
            // Real segment IDs are positive. Use a sentinel so cloning and
            // dropping the attachment cannot affect the global IPC table.
            let parent = SharedAnonRegion::try_new_from_backing(
                0x4000,
                grant,
                Arc::clone(&backing),
                Some(-1),
            )
            .unwrap();
            assert!(parent.try_slice(0x4000, 0, 1).is_err());
            assert_eq!(check_shared_anon_mprotect(&parent, PROT_NONE), Ok(()));
            parent.set_prot(PROT_NONE);
            let child = parent.try_clone_for_fork().unwrap();
            for region in [&parent, &child] {
                assert_eq!(region.prot(), PROT_NONE);
                assert_eq!(check_shared_anon_mprotect(region, PROT_READ), Ok(()));
                assert_eq!(check_shared_anon_mprotect(region, grant), Ok(()));
                if grant != rw {
                    assert_eq!(
                        check_shared_anon_mprotect(region, rw),
                        Err(SyscallError::EACCES)
                    );
                }
                if grant != rx {
                    assert_eq!(
                        check_shared_anon_mprotect(region, rx),
                        Err(SyscallError::EACCES)
                    );
                }
            }
        }
        let ordinary =
            SharedAnonRegion::try_new_from_backing(0x4000, PROT_READ, backing, None).unwrap();
        let slice = ordinary.try_slice(0x5000, 1, 1).unwrap();
        assert_eq!(check_shared_anon_mprotect(&slice, rw), Ok(()));
    }

    /// Regression test for #446 (`kc-memory-syscalls-3`): restricted non-SysV
    /// `SharedAnonRegion` attachments (BPF ring-buffer read-only pages,
    /// `memfd_secret`, and `perf_event` rings) must enforce `max_prot` across
    /// `mprotect`, `try_slice` (partial `munmap`/`mprotect` split), and `fork`.
    #[test]
    fn restricted_shared_anon_max_prot_survives_slice_prot_none_and_fork() {
        mm::publish_heap_budgets();
        let backing = SharedAnonPages::try_new(0x2000).unwrap();
        let rw = PROT_READ | PROT_WRITE;
        let rx = PROT_READ | PROT_EXEC;

        // Read-only BPF ringbuf producer/data ring: cannot upgrade to WRITE or EXEC,
        // even after partial split (`try_slice`), `PROT_NONE`, or `fork()`.
        let ro_ring = SharedAnonRegion::try_new_from_backing_slice_with_max_prot(
            0x4000,
            0,
            2,
            PROT_READ,
            Some(PROT_READ),
            Arc::clone(&backing),
            None,
        )
        .unwrap();
        let ro_slice = ro_ring.try_slice(0x5000, 1, 1).unwrap();
        ro_slice.set_prot(PROT_NONE);
        let ro_fork = ro_slice.try_clone_for_fork().unwrap();
        for region in [&ro_ring, &ro_slice, &ro_fork] {
            assert_eq!(check_shared_anon_mprotect(region, PROT_READ), Ok(()));
            assert_eq!(
                check_shared_anon_mprotect(region, rw),
                Err(SyscallError::EACCES)
            );
            assert_eq!(
                check_shared_anon_mprotect(region, rx),
                Err(SyscallError::EACCES)
            );
        }

        // `memfd_secret` / `perf_event` non-executable ring: allows RW, rejects EXEC
        // even across `try_slice` and `fork()`.
        let noexec = SharedAnonRegion::try_new_from_backing_slice_with_max_prot(
            0x8000,
            0,
            2,
            PROT_READ,
            Some(rw),
            backing,
            None,
        )
        .unwrap();
        let noexec_slice = noexec.try_slice(0x9000, 1, 1).unwrap();
        let noexec_fork = noexec_slice.try_clone_for_fork().unwrap();
        for region in [&noexec, &noexec_slice, &noexec_fork] {
            assert_eq!(check_shared_anon_mprotect(region, rw), Ok(()));
            assert_eq!(
                check_shared_anon_mprotect(region, rx),
                Err(SyscallError::EACCES)
            );
            assert_eq!(
                check_shared_anon_mprotect(region, PROT_EXEC),
                Err(SyscallError::EACCES)
            );
        }
    }

    #[test]
    fn shared_anon_prot_none_releases_only_the_claimed_lock_charge() {
        mm::publish_heap_budgets();
        for locked in [false, true] {
            let base = 0x4000;
            let length = 0x2000;
            let lock = MmLock::new(MmState::new(0x1000_0000));
            let mut mm = lock.lock();
            let mut rss = MprotectRss::default();
            let region = SharedAnonRegion::try_new(base, length, PROT_READ).unwrap();
            let mut entry = MmapEntry::from_len_flags(
                length,
                MMAP_REGION_FLAG_SHARED | mmap_prot_to_flags(PROT_READ),
            );
            mm.locked_vm_bytes = 0x1000;
            if locked {
                entry = entry.with_mlocked();
                mm.locked_vm_bytes += length as u64;
            }
            entry.set_pending_mprotect();
            assert!(mm.mmap_regions.try_insert(base, entry).is_ok());
            assert!(mm
                .shared_regions
                .try_insert(base, Arc::clone(&region))
                .is_ok());
            commit_shared_anon_prot_none(&mut mm, base, &mut rss);
            let after = mm.mmap_regions.get(&base).unwrap();
            assert!(after.is_prot_none() && after.is_shared());
            assert!(!after.is_mlocked() && !after.is_pending_mprotect());
            assert_eq!(region.prot(), PROT_NONE);
            assert_eq!(mm.locked_vm_bytes, 0x1000);
            commit_shared_anon_prot_none(&mut mm, base, &mut rss);
            assert_eq!(mm.locked_vm_bytes, 0x1000);
        }
    }
}

#[cfg(test)]
mod mprotect_rss_tests {
    use super::*;
    use crate::fork::{SharedAnonRegion, SharedPage};
    use crate::process::{FileMmapRegion, MmLock, MmState, MmapFileBacking, MprotectRss};

    const BASE: usize = 0x10000;
    const PAGE: usize = 4096;

    // Synthetic slots exercise the backing-wide resident count without a
    // physical allocator. Clear them before the last backing reference drops.
    struct Pages(Arc<SharedAnonRegion>);

    impl Pages {
        fn new(count: usize) -> Self {
            mm::publish_heap_budgets();
            Self(SharedAnonRegion::try_new(BASE, count * PAGE, PROT_READ).unwrap())
        }

        fn fault(&self, index: usize) {
            self.0.with_slot_mut(index, |slot| {
                *slot = Some(SharedPage {
                    phys_addr: 0,
                    owner: 0,
                    secret_aliases: 0,
                    is_alias: false,
                });
            });
        }

        fn map(&self, mm: &mut MmState, base: usize, count: usize, prot: i32) {
            let view = self.0.try_slice(base, 0, count).unwrap();
            view.set_prot(prot);
            let entry = MmapEntry::from_len_flags(
                count * PAGE,
                MMAP_REGION_FLAG_SHARED | mmap_prot_to_flags(prot),
            );
            mm.mmap_regions.try_insert(base, entry).unwrap();
            mm.shared_regions.try_insert(base, view).unwrap();
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            for i in 0..self.0.page_count {
                self.0.with_slot_mut(i, |slot| *slot = None);
            }
        }
    }

    #[test]
    fn split_shared_demotions_sample_once_and_keep_both_tails() {
        const N: usize = 32;
        let pages = Pages::new(3);
        let mut state = MmState::new(0);
        for i in 0..3 {
            pages.fault(i);
        }
        for i in 0..N {
            let prot = if i % 2 == 0 {
                PROT_READ
            } else {
                PROT_READ | PROT_WRITE
            };
            pages.map(&mut state, BASE + i * 3 * PAGE, 3, prot);
        }
        let end = BASE + (3 * N - 1) * PAGE;
        split_mmap_boundaries_with_sfps(
            &mut state,
            BASE + PAGE,
            end,
            false,
            None,
            &mut [None, None],
        )
        .unwrap();
        let mm = MmLock::new(state);
        let mut rss = MprotectRss::default();
        for i in 0..N {
            let base = if i == 0 {
                BASE + PAGE
            } else {
                BASE + i * 3 * PAGE
            };
            claim_mprotect_entry(&mut mm.lock(), base, &mut rss);
            commit_shared_anon_prot_none(&mut mm.lock(), base, &mut rss);
            // The existing OOM fold counts every slice's whole backing.
            assert_eq!(mm.lock().hiwater_rss_kb, (N as u32 + 2) * 3 * 4);
        }
        assert_eq!(rss.slow_samples, 1);
        let guard = mm.lock();
        assert!(guard.mmap_regions.get(&BASE).unwrap().prot_read());
        assert!(guard.mmap_regions.get(&end).unwrap().prot_write());
        assert!(guard
            .mmap_regions
            .range(BASE + PAGE..end)
            .all(|(_, e)| e.is_prot_none()));
    }

    #[test]
    fn sparse_shared_peer_faults_can_raise_the_peak_between_commits() {
        let pages = Pages::new(4);
        pages.fault(0);
        let mut state = MmState::new(0);
        for i in 0..3 {
            pages.map(&mut state, BASE + i * PAGE, 1, PROT_READ);
        }
        let mm = MmLock::new(state);
        let mut rss = MprotectRss::default();
        for (i, peak) in [12, 32, 32].into_iter().enumerate() {
            let base = BASE + i * PAGE;
            claim_mprotect_entry(&mut mm.lock(), base, &mut rss);
            if i == 1 {
                // A forked attachment can materialize pages outside this
                // slice without acquiring the local address-space lock.
                for j in 1..4 {
                    pages.fault(j);
                }
            }
            commit_shared_anon_prot_none(&mut mm.lock(), base, &mut rss);
            assert_eq!(mm.lock().hiwater_rss_kb, peak);
        }
        assert_eq!(rss.slow_samples, 2);
    }

    #[test]
    fn lockless_faults_and_same_size_sibling_replacements_are_visible() {
        let pages = Pages::new(1);
        pages.fault(0);
        let mut state = MmState::new(0);
        for i in 0..3 {
            pages.map(&mut state, BASE + i * PAGE, 1, PROT_READ);
        }
        let read = mmap_prot_to_flags(PROT_READ);
        state
            .mmap_regions
            .try_insert(
                BASE + 3 * PAGE,
                MmapEntry::from_len_flags(4 * PAGE, read | MMAP_REGION_FLAG_LAZY_ANON),
            )
            .unwrap();
        let sibling = BASE + 7 * PAGE;
        state
            .mmap_regions
            .try_insert(sibling, MmapEntry::prot_none(4 * PAGE))
            .unwrap();
        let mm = MmLock::new(state);
        let mut rss = MprotectRss::default();
        for (i, peak) in [12, 20, 32].into_iter().enumerate() {
            let base = BASE + i * PAGE;
            claim_mprotect_entry(&mut mm.lock(), base, &mut rss);
            if i == 1 {
                assert!(mm.vma_table().is_some());
                mm.record_vma_locked_resident_bytes(3 * PAGE as u64);
                // A read-only acquisition may already have drained the delta.
                assert_eq!(
                    mm.try_lock().unwrap().lazy_anon_resident_bytes,
                    3 * PAGE as u64
                );
            } else if i == 2 {
                *mm.lock().mmap_regions.get_mut(&sibling).unwrap() =
                    MmapEntry::from_len_flags(4 * PAGE, read);
            }
            commit_shared_anon_prot_none(&mut mm.lock(), base, &mut rss);
            assert_eq!(mm.lock().hiwater_rss_kb, peak);
        }
        assert_eq!(rss.slow_samples, 3);
    }

    #[test]
    fn private_file_promotions_preserve_precommit_peaks_on_partial_failure() {
        struct Backing;
        impl MmapFileBacking for Backing {
            fn dev_ino(&self) -> (u64, u64) {
                (1, 2)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(3 * PAGE as u64)
            }
            fn read_at(&self, _: u64, _: &mut [u8]) -> Result<usize, SyscallError> {
                Ok(0)
            }
        }
        mm::publish_heap_budgets();
        let mut state = MmState::new(0);
        let read = mmap_prot_to_flags(PROT_READ);
        state
            .mmap_regions
            .try_insert(BASE - PAGE, MmapEntry::from_len_flags(PAGE, read))
            .unwrap();
        for i in 0..3 {
            let base = BASE + i * PAGE;
            state
                .mmap_regions
                .try_insert(base, MmapEntry::prot_none_file(PAGE))
                .unwrap();
            let file = FileMmapRegion::new(
                Arc::new(Backing),
                (i * PAGE) as u64,
                PAGE,
                false,
                3 * PAGE as u64,
                None,
                false,
            );
            state.file_regions.try_insert(base, file).unwrap();
        }
        let mm = MmLock::new(state);
        let mut rss = MprotectRss::default();
        for i in 0..3 {
            let base = BASE + i * PAGE;
            claim_mprotect_entry(&mut mm.lock(), base, &mut rss);
            let mut guard = mm.lock();
            if i == 2 {
                // Population failed before commit. Roll back just this claim.
                guard
                    .mmap_regions
                    .get_mut(&base)
                    .unwrap()
                    .clear_pending_mprotect();
                break;
            }
            let new_entry = MmapEntry::from_len_flags(PAGE, MMAP_REGION_FLAG_FILE | read);
            rss.before_promotion(&mut guard, new_entry, false);
            *guard.mmap_regions.get_mut(&base).unwrap() = new_entry;
            if i == 0 {
                guard.pt_charged_bytes = PAGE as u64;
            }
            assert_eq!(guard.hiwater_rss_kb, [4, 12][i]);
        }
        assert_eq!(rss.slow_samples, 1);
        let mut guard = mm.lock();
        assert!(guard
            .mmap_regions
            .get(&(BASE + 2 * PAGE))
            .unwrap()
            .is_prot_none());
        assert_eq!(guard.hiwater_rss_kb, 12);
        // A subsequent ordinary sample sees both successfully installed VMAs.
        assert_eq!(guard.sample_hiwater_rss(), 16);
    }
}

/// Check whether `[addr, end)` overlaps the immutable portions of
/// `user_mapping_reserved_window()`: the vDSO/vvar window, the 1-page gap,
/// the stack guard region `[stack_base, usable_base)`, or the `EXEC_STUB_VA`
/// page at `[USER_STACK_TOP, USER_STACK_TOP + PAGE_SIZE)`.
///
/// Live user stack pages inside `[user_stack_usable_floor(), USER_STACK_TOP)`
/// are allowed through so `mprotect(2)` and `madvise(2)` can validate them
/// against `MmState`'s committed `[stack_floor_committed, stack_top)` range.
#[inline]
fn overlaps_immutable_reserved_window(addr: usize, end: usize) -> bool {
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if addr >= win_end || end <= win_start {
        return false;
    }
    let usable_lo = crate::elf_loader::user_stack_usable_floor() as usize;
    let usable_hi = crate::elf_loader::USER_STACK_TOP as usize;
    !(addr >= usable_lo && end <= usable_hi)
}

/// Return the page-aligned committed `brk` heap range `[lo, hi)`, if active.
#[inline]
fn mm_brk_committed_range(mm: &crate::process::MmState) -> Option<(usize, usize)> {
    if mm.brk_start == 0 || mm.brk <= mm.brk_start {
        return None;
    }
    let lo = mm.brk_start & !(PAGE_SIZE - 1);
    let hi = (mm.brk.saturating_add(PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);
    (hi > lo).then_some((lo, hi))
}

/// Return the page-aligned committed user `[stack]` range `[lo, hi)`, strictly
/// bounded inside `[user_stack_usable_floor(), USER_STACK_TOP)`.
#[inline]
fn mm_stack_committed_range(mm: &crate::process::MmState) -> Option<(usize, usize)> {
    let usable_lo = crate::elf_loader::user_stack_usable_floor() as usize;
    let usable_hi = crate::elf_loader::USER_STACK_TOP as usize;
    let lo = mm.stack_floor_committed & !(PAGE_SIZE - 1);
    let hi = (mm.stack_top.saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1)).min(usable_hi);
    if lo >= usable_lo && hi > lo {
        Some((lo, hi))
    } else {
        None
    }
}

/// Zero committed anonymous `brk` heap or user `[stack]` pages in `[addr, addr + len_aligned)`
/// for `madvise(MADV_DONTNEED | MADV_DONTNEED_LOCKED)` without unmapping them.
///
/// Neither `brk` heap pages nor committed stack pages are demand-repopulated on
/// page fault if unmapped, and both are eagerly charged (`brk` / `elf_charged_bytes`).
/// Keeping the mappings present while zeroing exclusive frames in place — and
/// replacing CoW-shared frames with fresh zeroed private frames (with synchronous
/// cross-CPU TLB shootdown before releasing old frames) — preserves exact Linux
/// zero-fill semantics, CoW isolation, and accounting invariants.
///
/// Caller MUST hold `ForkInhibitGuard` and `SwapOutInhibitGuard`, and MUST NOT
/// hold `Process` or `MmState` spinlocks so buddy allocation, cross-CPU TLB
/// shootdowns, and `cond_resched()` between chunks never execute under spinlocks.
#[cfg(feature = "host_harness")]
fn zero_committed_anon_pages_in_place(
    _mm_arc: &Arc<crate::process::MmLock>,
    _is_brk: bool,
    _pid: ProcessId,
    _addr: usize,
    _len_aligned: usize,
) -> Result<(), SyscallError> {
    Ok(())
}

#[cfg(not(feature = "host_harness"))]
fn zero_committed_anon_pages_in_place(
    mm_arc: &Arc<crate::process::MmLock>,
    is_brk: bool,
    pid: ProcessId,
    addr: usize,
    len_aligned: usize,
) -> Result<(), SyscallError> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    const CHUNK_PAGES: usize = 32;
    const CHUNK_BYTES: usize = CHUNK_PAGES * PAGE_SIZE;

    enum DirectZeroStatus {
        Committed,
        Busy,
        Sealed,
        Shrunk,
    }
    let check_range_status =
        |mm: &crate::process::MmState, c_lo: usize, c_hi: usize| -> DirectZeroStatus {
            if mm.fork_in_progress || mm.swap_out_in_progress {
                return DirectZeroStatus::Busy;
            }
            if is_brk {
                if mm.brk_in_progress {
                    return DirectZeroStatus::Busy;
                }
                if !mm_brk_committed_range(mm).is_some_and(|(lo, hi)| c_lo >= lo && c_hi <= hi) {
                    return DirectZeroStatus::Shrunk;
                }
            } else {
                if mm.stack_grow_in_progress {
                    return DirectZeroStatus::Busy;
                }
                if !mm_stack_committed_range(mm).is_some_and(|(lo, hi)| c_lo >= lo && c_hi <= hi) {
                    return DirectZeroStatus::Shrunk;
                }
            }
            if mm.is_range_sealed(c_lo, c_hi) {
                return DirectZeroStatus::Sealed;
            }
            DirectZeroStatus::Committed
        };

    let mut busy_retries = 0usize;
    for chunk_off in (0..len_aligned).step_by(CHUNK_BYTES) {
        if chunk_off > 0 {
            if crate::signal::pending_fatal_signal(pid).is_some() {
                return Err(SyscallError::EINTR);
            }
            crate::scheduler_hook::cond_resched();
        }
        let chunk_addr = addr + chunk_off;
        let chunk_len = (len_aligned - chunk_off).min(CHUNK_BYTES);
        let chunk_end = chunk_addr + chunk_len;
        let mut attempts = 0usize;

        loop {
            let mut cow_targets: [(Page, PhysFrame); CHUNK_PAGES] = [(
                Page::containing_address(VirtAddr::new(0)),
                PhysFrame::containing_address(PhysAddr::new(0)),
            ); CHUNK_PAGES];
            let mut cow_count = 0usize;

            // Phase 1: Under MmState -> AS PT lock, re-verify the chunk is still
            // committed, unsealed, and not mid-brk/stack-grow, zero exclusive
            // pages directly in place, and collect CoW/shared pages for lock-free
            // buddy allocation.
            let phase1_status = {
                let mm_guard = mm_arc.lock();
                let status = check_range_status(&mm_guard, chunk_addr, chunk_end);
                if matches!(status, DirectZeroStatus::Committed) {
                    unsafe {
                        with_current_manager(VirtAddr::new(0), |manager| {
                            for off in (0..chunk_len).step_by(PAGE_SIZE) {
                                let vaddr = VirtAddr::new((chunk_addr + off) as u64);
                                let Some((phys, flags)) = manager.translate_with_flags(vaddr)
                                else {
                                    continue;
                                };
                                let phys_usize = phys.as_u64() as usize;
                                let is_shared = flags.contains(cow_flag())
                                    || flags.contains(cow_readonly_flag())
                                    || PAGE_REF_COUNT.count(phys_usize) > 1;
                                if !is_shared {
                                    let virt =
                                        mm::page_table::phys_to_virt(phys).as_mut_ptr::<u8>();
                                    core::ptr::write_bytes(virt, 0, PAGE_SIZE);
                                } else {
                                    cow_targets[cow_count] = (
                                        Page::containing_address(vaddr),
                                        PhysFrame::containing_address(phys),
                                    );
                                    cow_count += 1;
                                }
                            }
                        });
                    }
                }
                status
            };
            match phase1_status {
                DirectZeroStatus::Committed => {}
                DirectZeroStatus::Busy => {
                    if crate::signal::pending_fatal_signal(pid).is_some() {
                        return Err(SyscallError::EINTR);
                    }
                    busy_retries += 1;
                    if busy_retries > 64 {
                        return Err(SyscallError::EAGAIN);
                    }
                    crate::scheduler_hook::force_reschedule();
                    continue;
                }
                DirectZeroStatus::Sealed => return Err(SyscallError::EPERM),
                DirectZeroStatus::Shrunk => return Err(SyscallError::ENOMEM),
            }

            if cow_count == 0 {
                break;
            }

            // Phase 2: Allocate and zero fresh physical frames with NO spinlocks held.
            let mut new_frames = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK_PAGES];
            let allocated =
                mm::buddy_allocator::alloc_physical_pages_batch(&mut new_frames[..cow_count]);
            if allocated < cow_count {
                if allocated > 0 {
                    mm::buddy_allocator::free_physical_pages_batch(&new_frames[..allocated]);
                }
                return Err(SyscallError::ENOMEM);
            }
            for frame in &new_frames[..cow_count] {
                let virt = mm::page_table::phys_to_virt(frame.start_address()).as_mut_ptr::<u8>();
                unsafe {
                    core::ptr::write_bytes(virt, 0, PAGE_SIZE);
                }
            }

            // Phase 3: Re-lock MmState -> AS PT lock, verify range still committed,
            // derive new PTE flags from live PTE flags under PT lock (never
            // clobbering concurrent CLONE_VM `sys_mprotect` permission updates),
            // and swap CoW PTEs to the fresh private zeroed frames.
            let mut old_frames = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK_PAGES];
            let mut old_count = 0usize;
            let mut unused_frames = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK_PAGES];
            let mut unused_count = 0usize;
            let mut needs_retry = false;

            let phase3_status = {
                let mm_guard = mm_arc.lock();
                let status = check_range_status(&mm_guard, chunk_addr, chunk_end);
                if matches!(status, DirectZeroStatus::Committed) {
                    unsafe {
                        with_current_manager(VirtAddr::new(0), |manager| {
                            for i in 0..cow_count {
                                let (page, expected_frame) = cow_targets[i];
                                let new_frame = new_frames[i];
                                match manager.translate_with_flags(page.start_address()) {
                                    Some((live_phys, live_flags))
                                        if live_phys == expected_frame.start_address() =>
                                    {
                                        let mut new_flags =
                                            live_flags & !(cow_flag() | cow_readonly_flag());
                                        if live_flags.contains(cow_flag()) {
                                            new_flags.insert(PageTableFlags::WRITABLE);
                                        }
                                        match manager.replace_page(
                                            page,
                                            expected_frame,
                                            new_frame,
                                            new_flags,
                                        ) {
                                            Ok(()) => {
                                                old_frames[old_count] = expected_frame;
                                                old_count += 1;
                                            }
                                            Err(_) => {
                                                unused_frames[unused_count] = new_frame;
                                                unused_count += 1;
                                                needs_retry = true;
                                            }
                                        }
                                    }
                                    Some((live_phys, live_flags)) => {
                                        // A concurrent CLONE_VM thread resolved the CoW
                                        // fault while PT locks were dropped. Free our
                                        // unused frame and either zero the now-exclusive
                                        // frame or retry.
                                        unused_frames[unused_count] = new_frame;
                                        unused_count += 1;
                                        let live_shared = live_flags.contains(cow_flag())
                                            || live_flags.contains(cow_readonly_flag())
                                            || PAGE_REF_COUNT.count(live_phys.as_u64() as usize)
                                                > 1;
                                        if !live_shared {
                                            let virt = mm::page_table::phys_to_virt(live_phys)
                                                .as_mut_ptr::<u8>();
                                            core::ptr::write_bytes(virt, 0, PAGE_SIZE);
                                        } else {
                                            needs_retry = true;
                                        }
                                    }
                                    None => {
                                        unused_frames[unused_count] = new_frame;
                                        unused_count += 1;
                                    }
                                }
                            }
                        });
                    }
                }
                status
            };

            match phase3_status {
                DirectZeroStatus::Committed => {}
                DirectZeroStatus::Busy => {
                    mm::buddy_allocator::free_physical_pages_batch(&new_frames[..cow_count]);
                    if crate::signal::pending_fatal_signal(pid).is_some() {
                        return Err(SyscallError::EINTR);
                    }
                    busy_retries += 1;
                    if busy_retries > 64 {
                        return Err(SyscallError::EAGAIN);
                    }
                    crate::scheduler_hook::force_reschedule();
                    continue;
                }
                DirectZeroStatus::Sealed => {
                    mm::buddy_allocator::free_physical_pages_batch(&new_frames[..cow_count]);
                    return Err(SyscallError::EPERM);
                }
                DirectZeroStatus::Shrunk => {
                    mm::buddy_allocator::free_physical_pages_batch(&new_frames[..cow_count]);
                    return Err(SyscallError::ENOMEM);
                }
            }

            // Phase 4: Synchronously flush TLB across all CPUs sharing this AS
            // BEFORE releasing old CoW frames, with NO spinlocks held.
            if old_count > 0 {
                mm::flush_current_as_range(VirtAddr::new(chunk_addr as u64), chunk_len);
                let mut to_free = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK_PAGES];
                let mut free_count = 0usize;
                for &old_frame in &old_frames[..old_count] {
                    if PAGE_REF_COUNT
                        .release(old_frame.start_address().as_u64() as usize)
                        .should_free_unmapped()
                    {
                        to_free[free_count] = old_frame;
                        free_count += 1;
                    }
                }
                if free_count > 0 {
                    mm::buddy_allocator::free_physical_pages_batch(&to_free[..free_count]);
                }
            }
            if unused_count > 0 {
                mm::buddy_allocator::free_physical_pages_batch(&unused_frames[..unused_count]);
            }

            if !needs_retry {
                break;
            }
            attempts += 1;
            if attempts >= 4 {
                return Err(SyscallError::EAGAIN);
            }
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok(())
}

#[inline(never)]
pub(super) fn sys_mprotect(addr: usize, len: usize, prot: i32) -> SyscallResult {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags};
    use x86_64::VirtAddr;

    // 验证地址页对齐
    if addr & 0xfff != 0 {
        return Err(SyscallError::EINVAL);
    }

    // 长度为 0 时直接返回成功
    if len == 0 {
        return Ok(0);
    }

    // 对齐长度到页边界
    let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;

    // Validate that addr + len_aligned doesn't overflow or exceed user space
    let end = addr.checked_add(len_aligned).ok_or(SyscallError::EINVAL)?;
    if end > USER_SPACE_TOP {
        return Err(SyscallError::EINVAL);
    }

    // Reject immutable parts of `user_mapping_reserved_window()` (vDSO/vvar,
    // 1-page gap, stack guard page `[stack_base, usable_base)`, and
    // `EXEC_STUB_VA`) with EINVAL. Live committed `[stack]` pages inside
    // `[user_stack_usable_floor(), USER_STACK_TOP)` are validated against
    // `MmState` under lock below (and remain strictly non-executable and
    // non-`PROT_NONE`).
    if overlaps_immutable_reserved_window(addr, end) {
        return Err(SyscallError::EINVAL);
    }

    // Reject unknown protection bits (matching Linux `mprotect(2)` EINVAL).
    if (prot & !(PROT_READ | PROT_WRITE | PROT_EXEC)) != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Under HardeningProfile::Secure, fast-fail global W^X. Under
    // Balanced/Performance, private anonymous VMAs follow Linux PR_SET_MDWE
    // (checked per-VMA under `mm` lock below), while file-backed, shared, and
    // ELF VMAs retain strict W^X.
    let strict_wx = user_strict_wxorx();
    if strict_wx && (prot & PROT_WRITE != 0) && (prot & PROT_EXEC != 0) {
        return Err(SyscallError::EPERM);
    }

    // Call LSM hook for mprotect operations
    // A missing subject fails closed, never skips the hook.
    if !lsm::is_permissive_noop() {
        let ctx = lsm_current_process_ctx().ok_or(SyscallError::EPERM)?;
        if lsm::hook_memory_mprotect(&ctx, addr as u64, len_aligned as u64, prot as u32).is_err() {
            return Err(SyscallError::EPERM);
        }
    }

    let cpu = cpu_local::current_cpu_id();
    let pid = crate::process::current_pid_on_cpu(cpu).ok_or(SyscallError::ESRCH)?;
    let is_target_prot_none = prot == PROT_NONE;

    // Perf Phase 7: Fast zero-heap single-4K private anonymous VMA path.
    // Preserves canonical lock order (`Process -> MmState -> AS_PT_LOCKS`),
    // CoW read-only reconciliation, and exact single-page TLB flush.
    if !is_target_prot_none && len_aligned == 0x1000 {
        let new_prot_flags = mmap_prot_to_flags(prot);
        let mut pte_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        if prot & PROT_WRITE != 0 {
            pte_flags |= PageTableFlags::WRITABLE;
        }
        if prot & PROT_EXEC == 0 {
            pte_flags |= PageTableFlags::NO_EXECUTE;
        }
        let fast_outcome: Option<Result<bool, SyscallError>> =
            crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
                if Arc::strong_count(&proc.mm) != 1 {
                    return None;
                }
                let mut mm = proc.mm.lock();
                if mm.fork_in_progress || mm.fork_waiters > 0 {
                    // Fall through to the slow path, which waits cleanly via
                    // `ForkInhibitGuard` instead of returning non-POSIX EAGAIN.
                    return None;
                }
                if mm.swap_out_in_progress {
                    // Fall through to the slow path, which waits cleanly via
                    // `SwapOutInhibitGuard` instead of returning non-POSIX EAGAIN.
                    return None;
                }
                if mm.is_range_sealed(addr, addr.saturating_add(0x1000)) {
                    return Some(Err(SyscallError::EPERM));
                }
                let tgid = proc.tgid;
                let mm_root_phys = proc.memory_space as u64;
                if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end) {
                    return Some(Err(SyscallError::EBUSY));
                }
                if ((prot & PROT_EXEC) == 0 || (prot & PROT_WRITE) != 0)
                    && crate::probes::has_armed_uprobe_in_range(tgid, mm_root_phys, addr, end)
                {
                    // Fall through to the slow path to disarm source uprobes outside locks.
                    return None;
                }
                if mm.range_has_huge_policy(addr, end)
                    || (mm.thp_huge_pages_count > 0 && current_as_va_has_huge_2m(addr))
                    || (!mm.madv_flags.is_empty() && mm.range_has_madv_flags(addr, end, u8::MAX))
                {
                    return None;
                }
                let mdwe_flags = u64::from(mm.mdwe_flags);
                let slot = mm.mmap_regions.get_mut(&addr)?;
                if mmap_region_len(*slot) != 0x1000
                    || slot.is_shared()
                    || slot.is_file()
                    || slot.is_prot_none()
                    || slot.has_transient()
                {
                    return None;
                }
                if let Err(err) =
                    check_mprotect_wx_policy(strict_wx, mdwe_flags, prot, slot.prot_exec(), true)
                {
                    return Some(Err(err));
                }
                let mut needs_flush = false;
                if !slot.is_unfaulted() {
                    let vaddr = VirtAddr::new(addr as u64);
                    let page = Page::containing_address(vaddr);
                    let pt_res: Result<(), SyscallError> = unsafe {
                        with_current_manager(VirtAddr::new(0), |manager| {
                            let perm_mask = PageTableFlags::PRESENT
                                | PageTableFlags::WRITABLE
                                | PageTableFlags::USER_ACCESSIBLE
                                | PageTableFlags::NO_EXECUTE
                                | cow_flag()
                                | cow_readonly_flag()
                                | mm::page_table::PTE_UFFD_WP
                                | mm::page_table::PTE_SWAP_WP;
                            match manager.update_user_page_flags_no_flush(page, |current_flags| {
                                let reconciled =
                                    reconcile_cow_mprotect_flags(current_flags, pte_flags);
                                if (current_flags & perm_mask) != (reconciled & perm_mask) {
                                    Some(reconciled)
                                } else {
                                    None
                                }
                            }) {
                                Ok(changed) => {
                                    needs_flush = changed;
                                    Ok(())
                                }
                                Err(mm::page_table::UpdateFlagsError::PageNotMapped) => {
                                    if let Some(raw) = manager.read_raw_user_pte(vaddr) {
                                        if mm::page_table::is_swap_pte(raw) {
                                            let updated = mm::page_table::update_swap_pte_prot(
                                                raw,
                                                (prot & PROT_READ) != 0,
                                                (prot & PROT_WRITE) != 0,
                                                (prot & PROT_EXEC) != 0,
                                            );
                                            manager
                                                .write_raw_user_pte_no_flush(vaddr, updated)
                                                .map_err(|_| SyscallError::EFAULT)?;
                                            Ok(())
                                        } else if slot.is_lazy_anon() {
                                            Ok(())
                                        } else {
                                            Err(SyscallError::EFAULT)
                                        }
                                    } else if slot.is_lazy_anon() {
                                        Ok(())
                                    } else {
                                        Err(SyscallError::EFAULT)
                                    }
                                }
                                Err(_) => Err(SyscallError::EFAULT),
                            }
                        })
                    };
                    if let Err(e) = pt_res {
                        return Some(Err(e));
                    }
                }
                let preserved = slot.committed_flags_excluding_prot();
                *slot = MmapEntry::from_len_flags(0x1000, preserved | new_prot_flags);
                Some(Ok(needs_flush))
            })
            .flatten();
        if let Some(res) = fast_outcome {
            let needs_flush = res?;
            if needs_flush {
                mm::flush_current_as_page(VirtAddr::new(addr as u64));
            }
            return Ok(0);
        }
    }

    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let appraisals = MappingAppraisals::prepare(|| process.lock().mm.clone(), addr, end, prot)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    // Hold `SwapOutInhibitGuard` across Phase 0, ELF/brk, and Paths A/B/C so
    // `kswapd`/`kcompactd`/`khugepaged` `PTE_SWAP_WP` quiescing drains before
    // any PTE or VMA permission update and cannot re-enter mid-mprotect.
    let _swap_inhibit = SwapOutInhibitGuard::acquire_and_wait(&process);

    // Roll back any read-only -> writable `SharedFilePages` upgrades made in
    // Phase 0 if a subsequent split, Path A step, Path C lease reservation, or
    // PTE update fails before Path C commits (preventing leaked `F_SEAL_WRITE`
    // EBUSY pins). Declared outside all locks so `Arc<SharedFilePages>` drops
    // never execute under `Process` or `MmState` locks.
    struct WritableUpgradeGuard {
        upgraded: vec::Vec<crate::process::SharedFilePagesArc>,
        armed: bool,
    }
    impl WritableUpgradeGuard {
        fn commit(&mut self) {
            if self.armed {
                for sp in &self.upgraded {
                    sp.commit_writable();
                }
                self.armed = false;
            }
        }
    }
    impl Drop for WritableUpgradeGuard {
        fn drop(&mut self) {
            if self.armed {
                for sp in self.upgraded.drain(..) {
                    sp.rollback_writable();
                }
            }
        }
    }
    let mut writable_upgrade_guard = WritableUpgradeGuard {
        upgraded: vec::Vec::new(),
        armed: true,
    };

    let mut prepared_split_sfps = prepare_split_pinned_file_sfps(&process, addr, end)?;
    let mut retired_split_sfps: [Option<crate::process::SharedFilePagesArc>; 2] = [None, None];
    // Phase 0: Under process lock, classify each mmap_regions entry in
    // [addr, end) by its current PROT_NONE status.  This determines whether
    // we need frame allocation (PROT_NONE → real) or frame deallocation
    // (real → PROT_NONE).
    // Phase 0 operates on shared MmState via mm Arc.
    let (prot_none_regions, real_regions, mm_arc, tgid, mm_root_phys) = {
        let proc = process.lock();
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mm_arc: Arc<crate::process::MmLock> = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        if mm.is_range_sealed(addr, end) {
            return Err(SyscallError::EPERM);
        }
        if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end) {
            return Err(SyscallError::EBUSY);
        }

        let mdwe_flags = u64::from(mm.mdwe_flags);

        // Count every VMA keyed in [addr, end) plus a preceding VMA whose tail
        // overlaps `addr`. Handle in-place ELF / `brk` / `[stack]` permission
        // updates first when no `mmap_regions` entry overlaps `[addr, end)`.
        let preceding = mm
            .mmap_regions
            .range(..addr)
            .next_back()
            .map(|(&base, &lf)| (base, lf));
        let preceding_overlaps = preceding
            .as_ref()
            .map(|(base, lf)| {
                let region_len = mmap_region_len(*lf);
                region_len > 0 && (*base).saturating_add(region_len) > addr
            })
            .unwrap_or(false);
        let overlapping_region_count = mm
            .mmap_regions
            .range(addr..end)
            .count()
            .checked_add(usize::from(preceding_overlaps))
            .ok_or(SyscallError::ENOMEM)?;

        // Support in-place `mprotect` on loaded ELF `PT_LOAD` segments (e.g.
        // `PT_GNU_RELRO`), committed `brk` heap pages (`[brk_start_page, brk_aligned)`),
        // and committed live user `[stack]` pages (`[stack_floor_committed, stack_top)`).
        // Only non-PROT_NONE permission updates are allowed here so frame
        // ownership and `elf_charged_bytes`/`brk` accounting stay invariant; user
        // stack pages additionally remain strictly non-executable.
        let covers_brk =
            mm_brk_committed_range(&mm).is_some_and(|(lo, hi)| addr >= lo && end <= hi);
        let covers_stack =
            mm_stack_committed_range(&mm).is_some_and(|(lo, hi)| addr >= lo && end <= hi);
        let covers_elf = mm
            .elf_segments
            .as_deref()
            .is_some_and(|segs| elf_segments_cover(segs, addr, end));
        if overlapping_region_count == 0
            && !is_target_prot_none
            && (covers_elf || covers_brk || covers_stack)
        {
            if covers_stack && (prot & PROT_EXEC) != 0 {
                return Err(SyscallError::EPERM);
            }
            // Loaded ELF segments / brk heap / stack always enforce W^X (returning
            // EACCES under MDWE when !strict_wx, EPERM under strict W^X).
            check_mprotect_wx_policy(strict_wx, mdwe_flags, prot, covers_elf, covers_brk)?;
            let has_demand_elf = covers_elf && mm.elf_demand_segments.is_some();
            drop(mm);
            drop(proc);
            if has_demand_elf {
                crate::fork::materialize_elf_demand_range(pid, addr, len_aligned)?;
            }
            let mut elf_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if prot & PROT_WRITE != 0 {
                elf_flags |= PageTableFlags::WRITABLE;
            }
            if prot & PROT_EXEC == 0 {
                elf_flags |= PageTableFlags::NO_EXECUTE;
            }
            let page_count = len_aligned / 0x1000;
            let mut previous_pte_flags: Vec<(Page, PageTableFlags)> = Vec::new();
            previous_pte_flags
                .try_reserve_exact(page_count)
                .map_err(|_| SyscallError::ENOMEM)?;
            // Hold `mm_arc` across PTE inspection/update (canonical MmState -> PT_LOCK
            // order) and re-verify every invariant checked before dropping `mm` so a
            // concurrent `CLONE_VM` sibling cannot swap a read-only `MAP_SHARED` file,
            // sealed range, or in-flight fork/migration/brk/stack-grow beneath this
            // ELF/brk/stack mprotect. Disarm armed source uprobes only after every
            // fallible check succeeds.
            let mut direct_busy_retries = 0usize;
            let (mm_guard, live_mdwe_flags) = loop {
                let mm_guard = mm_arc.lock();
                if mm_guard.fork_in_progress || mm_guard.swap_out_in_progress {
                    return Err(SyscallError::EAGAIN);
                }
                if mm_guard.is_range_sealed(addr, end) {
                    return Err(SyscallError::EPERM);
                }
                if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end) {
                    return Err(SyscallError::EBUSY);
                }
                if mm_guard
                    .has_vma_overlap_checked(addr, end)
                    .map_err(|()| SyscallError::ENOMEM)?
                {
                    return Err(SyscallError::ENOMEM);
                }
                let live_covers_brk = mm_brk_committed_range(&mm_guard)
                    .is_some_and(|(lo, hi)| addr >= lo && end <= hi);
                let live_covers_stack = mm_stack_committed_range(&mm_guard)
                    .is_some_and(|(lo, hi)| addr >= lo && end <= hi);
                let live_covers_elf = mm_guard
                    .elf_segments
                    .as_deref()
                    .is_some_and(|segs| elf_segments_cover(segs, addr, end));
                if !live_covers_elf && !live_covers_brk && !live_covers_stack {
                    return Err(SyscallError::ENOMEM);
                }
                if (live_covers_brk && mm_guard.brk_in_progress)
                    || (live_covers_stack && mm_guard.stack_grow_in_progress)
                {
                    drop(mm_guard);
                    if crate::signal::pending_fatal_signal(pid).is_some() {
                        return Err(SyscallError::EINTR);
                    }
                    direct_busy_retries += 1;
                    if direct_busy_retries > 64 {
                        return Err(SyscallError::EAGAIN);
                    }
                    crate::scheduler_hook::force_reschedule();
                    continue;
                }
                if live_covers_stack && (prot & PROT_EXEC) != 0 {
                    return Err(SyscallError::EPERM);
                }
                let live_mdwe_flags = u64::from(mm_guard.mdwe_flags);
                check_mprotect_wx_policy(
                    strict_wx,
                    live_mdwe_flags,
                    prot,
                    live_covers_elf,
                    live_covers_brk,
                )?;
                if ((prot & PROT_EXEC) == 0 || (prot & PROT_WRITE) != 0)
                    && crate::probes::has_armed_uprobe_in_range(tgid, mm_root_phys, addr, end)
                {
                    drop(mm_guard);
                    crate::probes::try_cleanup_uprobes_for_range(
                        tgid,
                        mm_root_phys,
                        addr,
                        end,
                        true,
                    )?;
                    continue;
                }
                break (mm_guard, live_mdwe_flags);
            };
            #[cfg(feature = "host_harness")]
            {
                let _ = (&elf_flags, &previous_pte_flags, live_mdwe_flags);
                drop(mm_guard);
                return Ok(0);
            }
            #[cfg(not(feature = "host_harness"))]
            {
                let _ = &mm_guard;
                let mdwe_refuse_exec_gain = (live_mdwe_flags & PR_MDWE_REFUSE_EXEC_GAIN) != 0;
                const MPROTECT_CHUNK_BYTES: usize = 512 * 0x1000;
                let mut res: Result<(), SyscallError> = Ok(());
                for chunk_off in (0..len_aligned).step_by(MPROTECT_CHUNK_BYTES) {
                    let chunk_end = (chunk_off + MPROTECT_CHUNK_BYTES).min(len_aligned);
                    let chunk_res: Result<(), SyscallError> = unsafe {
                        with_current_manager(VirtAddr::new(0), |manager| {
                            for offset in (chunk_off..chunk_end).step_by(0x1000) {
                                let vaddr = VirtAddr::new((addr + offset) as u64);
                                let page = Page::containing_address(vaddr);
                                let mut prev_flags: Option<PageTableFlags> = None;
                                let mut mdwe_denied = false;
                                match manager.update_user_page_flags_no_flush(
                                    page,
                                    |current_flags| {
                                        if mdwe_refuse_exec_gain
                                            && (prot & PROT_EXEC) != 0
                                            && current_flags.contains(PageTableFlags::NO_EXECUTE)
                                        {
                                            mdwe_denied = true;
                                            return None;
                                        }
                                        let reconciled =
                                            reconcile_cow_mprotect_flags(current_flags, elf_flags);
                                        if reconciled == current_flags {
                                            return None;
                                        }
                                        prev_flags = Some(current_flags);
                                        Some(reconciled)
                                    },
                                ) {
                                    Ok(_) if mdwe_denied => {
                                        return Err(SyscallError::EACCES);
                                    }
                                    Ok(_) => {
                                        if let Some(cf) = prev_flags {
                                            previous_pte_flags.push((page, cf));
                                        }
                                    }
                                    Err(mm::page_table::UpdateFlagsError::PageNotMapped) => {
                                        return Err(SyscallError::ENOMEM);
                                    }
                                    Err(_) => {
                                        return Err(SyscallError::EFAULT);
                                    }
                                }
                            }
                            Ok(())
                        })
                    };
                    if let Err(err) = chunk_res {
                        res = Err(err);
                        break;
                    }
                }
                if res.is_err() && !previous_pte_flags.is_empty() {
                    let mut idx = previous_pte_flags.len();
                    while idx > 0 {
                        let start = idx.saturating_sub(512);
                        unsafe {
                            with_current_manager(VirtAddr::new(0), |manager| {
                                for &(rb_page, rb_flags) in
                                    previous_pte_flags[start..idx].iter().rev()
                                {
                                    // Reconcile against live PTE flags so a concurrent CLONE_VM
                                    // CoW fault between chunks (which replaced a tracked CoW frame
                                    // with an untracked private frame) never gets stale COW bits
                                    // stamped back onto it.
                                    let mut desired_arch =
                                        rb_flags & !(cow_flag() | cow_readonly_flag());
                                    if rb_flags.contains(cow_flag()) {
                                        desired_arch.insert(PageTableFlags::WRITABLE);
                                    }
                                    let _ = manager.update_user_page_flags_no_flush(
                                        rb_page,
                                        |live_flags| {
                                            Some(reconcile_cow_mprotect_flags(
                                                live_flags,
                                                desired_arch,
                                            ))
                                        },
                                    );
                                }
                            });
                        }
                        idx = start;
                    }
                }
                drop(mm_guard);
                if let Err(err) = res {
                    mm::flush_current_as_range(VirtAddr::new(addr as u64), len_aligned);
                    return Err(err);
                }
                mm::flush_current_as_range(VirtAddr::new(addr as u64), len_aligned);
                return Ok(0);
            }
        }

        // Read-only pre-scan BEFORE `split_mmap_boundaries_with_sfps` or any
        // `SharedFilePages` writability mutation so failed `mprotect` calls
        // (unmapped gaps -> ENOMEM, transient VMAs -> EBUSY, max_map_count ->
        // ENOMEM, RLIMIT_AS -> ENOMEM, W^X/backing checks) never leave behind
        // permanently split VMAs.
        let mut pre_coverage = addr;
        let mut split_additions = 0usize;
        let mut has_prot_none = false;
        if preceding_overlaps {
            let (prev_base, prev_lf) = preceding.expect("preceding_overlaps implies preceding");
            let prev_len = mmap_region_len(prev_lf);
            let prev_end = prev_base.saturating_add(prev_len);
            if prev_lf.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if prev_lf.is_prot_none() {
                has_prot_none = true;
            }
            split_additions += 1 + usize::from(prev_end > end);
            pre_coverage = prev_end.min(end);
        }
        for (&region_base, &len_with_flags) in mm.mmap_regions.range(addr..end) {
            let region_len = mmap_region_len(len_with_flags);
            if region_len > 0 && region_base > pre_coverage {
                return Err(SyscallError::ENOMEM);
            }
            if len_with_flags.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if region_len == 0 {
                continue;
            }
            if len_with_flags.is_prot_none() {
                has_prot_none = true;
            }
            let region_end = region_base.saturating_add(region_len);
            if region_end > end {
                split_additions += 1;
            }
            if region_end > pre_coverage {
                pre_coverage = region_end.min(end);
            }
        }
        if pre_coverage < end {
            return Err(SyscallError::ENOMEM);
        }

        mm.for_each_overlapping_vma(addr, end, |base, entry| {
            check_mprotect_wx_policy(
                strict_wx,
                mdwe_flags,
                prot,
                entry.prot_exec(),
                !entry.is_shared() && !entry.is_file(),
            )?;
            if entry.is_file() && (prot & PROT_EXEC) != 0 {
                let Some(fr) = mm.file_regions.get(&base) else {
                    return Err(SyscallError::EACCES);
                };
                if !appraisals.permits_region(fr, entry) {
                    return Err(SyscallError::EACCES);
                }
            }
            if entry.is_shared() {
                if entry.is_file() {
                    if (prot & PROT_WRITE) != 0 {
                        let Some(fr) = mm.file_regions.get(&base) else {
                            return Err(SyscallError::EACCES);
                        };
                        if !fr.backing.is_writable() {
                            return Err(SyscallError::EACCES);
                        }
                    }
                } else {
                    let Some(sr) = mm.shared_regions.get(&base) else {
                        return Err(SyscallError::EFAULT);
                    };
                    if sr.shm_id.is_some()
                        && (base < addr || base.saturating_add(entry.len()) > end)
                    {
                        return Err(SyscallError::EOPNOTSUPP);
                    }
                    check_shared_anon_mprotect(sr, prot)?;
                }
            }
            Ok(())
        })?;

        // Check MAX_MAP_COUNT accounting for up to 2 boundary splits (matching
        // `split_mmap_boundaries_with_sfps`) and RLIMIT_AS on PROT_NONE -> real
        // upgrades before mutating any state.
        let max_maps = runtime_max_map_count();
        if mm.mmap_regions.len().saturating_add(split_additions) > max_maps
            || (split_additions > 0 && mm.mmap_regions.len().saturating_add(2) >= max_maps)
        {
            return Err(SyscallError::ENOMEM);
        }
        if !is_target_prot_none && has_prot_none && !may_expand_as(&proc, &mm, 0, 0) {
            return Err(SyscallError::ENOMEM);
        }

        let classification_capacity = overlapping_region_count
            .checked_add(2)
            .ok_or(SyscallError::ENOMEM)?;
        let mut prot_none_regions: Vec<(usize, usize)> = Vec::new();
        let mut real_regions: Vec<(usize, usize)> = Vec::new();
        prot_none_regions
            .try_reserve(classification_capacity)
            .map_err(|_| SyscallError::ENOMEM)?;
        real_regions
            .try_reserve(classification_capacity)
            .map_err(|_| SyscallError::ENOMEM)?;

        // Pre-split writable upgrades for ordinary (non-pinned) shared file
        // mappings so memfd `F_SEAL_FUTURE_WRITE` rejections fail BEFORE
        // fragmenting the VMA; pinned DRM mappings upgrade right after split
        // so prepared range-scoped clones match source writability.
        if (prot & PROT_WRITE) != 0 {
            mm.for_each_overlapping_vma(addr, end, |base, entry| {
                if !entry.is_prot_none() && entry.is_shared() && entry.is_file() {
                    if let Some(fr) = mm.file_regions.get(&base) {
                        if let Some(ref sp) = fr.shared_pages {
                            if !sp.has_pin_set()
                                && !writable_upgrade_guard
                                    .upgraded
                                    .last()
                                    .is_some_and(|u| Arc::ptr_eq(u, sp))
                            {
                                match sp.try_mark_writable() {
                                    Ok(true) => {
                                        if writable_upgrade_guard.upgraded.try_reserve(1).is_err() {
                                            sp.rollback_writable();
                                            return Err(SyscallError::ENOMEM);
                                        }
                                        writable_upgrade_guard.upgraded.push(Arc::clone(sp));
                                    }
                                    Ok(false) => {}
                                    Err(err) => {
                                        return Err(err);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }

        // Reuse the unified boundary splitter so `mmap_regions`, `file_regions`,
        // and non-SHM `shared_regions` stay strictly synchronized across partial `mprotect`.
        split_mmap_boundaries_with_sfps(
            &mut mm,
            addr,
            end,
            false,
            Some(&mut prepared_split_sfps),
            &mut retired_split_sfps,
        )?;
        // Upgrade pinned DRM shared file VMAs strictly AFTER boundary splitting
        // so prepared range-scoped `SharedFilePages` match the source
        // writability and untouched sibling halves stay read-only.
        if (prot & PROT_WRITE) != 0 {
            mm.for_each_overlapping_vma(addr, end, |base, entry| {
                if !entry.is_prot_none() && entry.is_shared() && entry.is_file() {
                    if let Some(fr) = mm.file_regions.get(&base) {
                        if let Some(ref sp) = fr.shared_pages {
                            if sp.has_pin_set()
                                && !writable_upgrade_guard
                                    .upgraded
                                    .last()
                                    .is_some_and(|u| Arc::ptr_eq(u, sp))
                            {
                                match sp.try_mark_writable() {
                                    Ok(true) => {
                                        if writable_upgrade_guard.upgraded.try_reserve(1).is_err() {
                                            sp.rollback_writable();
                                            return Err(SyscallError::ENOMEM);
                                        }
                                        writable_upgrade_guard.upgraded.push(Arc::clone(sp));
                                    }
                                    Ok(false) => {}
                                    Err(err) => {
                                        return Err(err);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }
        // Any split/flag transition below may add or remove lazy-anon VMAs.
        mm.invalidate_lazy_anon_cache();

        // Track coverage to detect unmapped gaps in [addr, end).
        let mut coverage = addr;

        for (&region_base, &len_with_flags) in mm.mmap_regions.range(addr..end) {
            let region_len = mmap_region_len(len_with_flags);

            if region_len > 0 && region_base > coverage {
                return Err(SyscallError::ENOMEM);
            }

            if len_with_flags.has_transient() {
                return Err(SyscallError::EBUSY);
            }

            if region_len == 0 {
                continue;
            }

            let region_end = region_base.saturating_add(region_len);
            if region_end > coverage {
                coverage = region_end;
            }

            if len_with_flags.is_prot_none() {
                prot_none_regions.push((region_base, region_len));
            } else {
                real_regions.push((region_base, region_len));
            }
        }

        // Verify full coverage of [addr, end).
        if coverage < end {
            return Err(SyscallError::ENOMEM);
        }

        drop(mm);
        (prot_none_regions, real_regions, mm_arc, tgid, mm_root_phys)
    };
    drop(retired_split_sfps);
    drop(prepared_split_sfps);

    // sync_vm_siblings_split_region is no longer needed — all
    // CLONE_VM siblings share the same MmState via Arc<Mutex<MmState>>.

    // 构建页表标志
    // PROT_NONE 需要清除 PRESENT 标志，使页面不可访问
    let flags = if prot == PROT_NONE {
        // 不可访问：清除 PRESENT，页存在但任何访问都会触发 #PF
        PageTableFlags::empty()
    } else {
        let mut f = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
        if prot & PROT_WRITE != 0 {
            f |= PageTableFlags::WRITABLE;
        }
        if prot & PROT_EXEC == 0 {
            // 如果没有 EXEC 权限，设置 NX 位
            f |= PageTableFlags::NO_EXECUTE;
        }
        f
    };

    let new_prot_flags = mmap_prot_to_flags(prot);

    // ---------------------------------------------------------------
    // Path A — PROT_NONE → real permissions:
    // Allocate frames, charge cgroup, clear PROT_NONE flag.
    //
    // NOTE: If mprotect spans multiple PROT_NONE regions and a later
    // region fails (cgroup charge exhaustion or frame allocation failure),
    // earlier regions that were successfully committed are NOT rolled back.
    // POSIX mprotect(2) allows indeterminate state on error ("if the call
    // fails, some of the address space may have been changed"), so this is
    // not a spec violation. Callers MUST NOT assume all-or-nothing atomicity
    // for multi-region mprotect operations.
    // ---------------------------------------------------------------
    let mut rss = crate::process::MprotectRss::default();
    if !is_target_prot_none && !prot_none_regions.is_empty() {
        for &(region_base, region_len) in &prot_none_regions {
            // Step 1: Charge cgroup for the reservation being materialized.
            //
            // Record the in-flight charge under the process lock so
            // compute_cgroup_charged_bytes() includes it during cgroup migration.
            enum PathAPlan {
                Skip,
                LazyDone,
                Eager {
                    file: Option<crate::process::FileMmapRegion>,
                    mm_peer_id: usize,
                    demand_file: bool,
                    charged_data: bool,
                },
            }

            // Read cgroup_id fresh (not from Phase 0) in case migration occurred.
            // Inspect `entry_copy` under `Process -> MmState` BEFORE charging cgroup
            // memory so shared (anon or file) activations never suffer spurious ENOMEM
            // or unnecessary charge/uncharge churn.
            let path_a_plan: PathAPlan = {
                let proc = process.lock();
                let cgroup_id = proc.cgroup_id;
                let mut mm = mm_arc.lock();
                if mm.fork_in_progress {
                    return Err(SyscallError::EAGAIN);
                }
                let Some(entry_copy) = mm.mmap_regions.get(&region_base).copied() else {
                    return Err(SyscallError::EFAULT);
                };
                if entry_copy.is_pending_mprotect() {
                    return Err(SyscallError::EBUSY);
                }
                // Re-check W^X / PR_SET_MDWE and backing `allows_exec`/`is_writable`
                // against live `mm.mdwe_flags` and live VMA flags under `mm_arc.lock()`
                // before committing Path A.
                if entry_copy.is_prot_none()
                    && !entry_copy.has_transient()
                    && entry_copy.len() == region_len
                {
                    // Enforce RLIMIT_AS on PROT_NONE -> real upgrades so reservations
                    // created prior to lowering RLIMIT_AS cannot bypass the address-space cap.
                    if !may_expand_as(&proc, &mm, 0, 0) {
                        return Err(SyscallError::ENOMEM);
                    }
                    check_mprotect_wx_policy(
                        strict_wx,
                        u64::from(mm.mdwe_flags),
                        prot,
                        entry_copy.prot_exec(),
                        !entry_copy.is_shared() && !entry_copy.is_file(),
                    )?;
                    if entry_copy.is_file() && (prot & PROT_EXEC) != 0 {
                        let allows = mm
                            .file_regions
                            .get(&region_base)
                            .is_some_and(|fr| appraisals.permits_region(fr, entry_copy));
                        if !allows {
                            return Err(SyscallError::EACCES);
                        }
                    }
                    if entry_copy.is_file() && entry_copy.is_shared() && (prot & PROT_WRITE) != 0 {
                        let writable = mm
                            .file_regions
                            .get(&region_base)
                            .is_some_and(|fr| fr.backing.is_writable());
                        if !writable {
                            return Err(SyscallError::EACCES);
                        }
                    }
                }
                // next-phase #11 (symmetric with R168 Path B / IM-12): re-validate
                // the live entry against the Phase-0 snapshot before mutating state.
                if !entry_copy.is_prot_none()
                    || entry_copy.has_transient()
                    || entry_copy.len() != region_len
                {
                    PathAPlan::Skip
                } else if entry_copy.is_shared() && !entry_copy.is_file() {
                    // Shared anonymous PROT_NONE -> real upgrade: demand-paged via
                    // SharedAnonRegion (per-page cgroup charge occurs on fault).
                    let Some(sr) = mm.shared_regions.get(&region_base) else {
                        return Err(SyscallError::EFAULT);
                    };
                    check_shared_anon_mprotect(sr, prot)?;
                    let preserved = entry_copy.committed_flags_excluding_prot();
                    let next_entry =
                        MmapEntry::from_len_flags(region_len, preserved | new_prot_flags);
                    debug_validate_mmap_entry(next_entry);
                    sr.set_prot(prot);
                    if let Some(slot) = mm.mmap_regions.get_mut(&region_base) {
                        *slot = next_entry;
                    }
                    PathAPlan::LazyDone
                } else if entry_copy.is_shared() && entry_copy.is_file() {
                    // Shared file PROT_NONE -> real upgrade: shared file pages are
                    // never charged to per-AS `vm_charged_bytes` (matching `sys_mmap`
                    // and `sys_munmap`). Arm `PENDING_MPROTECT` and populate shared
                    // file/MMIO pages (or arm read-only demand paging for >2 MiB files)
                    // outside locks.
                    let Some(fr) = mm.file_regions.get(&region_base).cloned() else {
                        return Err(SyscallError::EFAULT);
                    };
                    let fault_shared_cache = fr.backing.shared_fault_lock().is_some();
                    let demand_shared_file = !fault_shared_cache
                        && !flags.contains(PageTableFlags::WRITABLE)
                        && !fr.backing.is_writable()
                        && fr.backing.allows_ro_demand_paging()
                        && !entry_copy.is_mlocked()
                        && (mm.mlockall_flags & (MCL_FUTURE as u8)) == 0
                        && fr.backing.mmio_phys_range().is_none()
                        && region_len > 2 * 1024 * 1024;
                    if (demand_shared_file || fault_shared_cache)
                        && mm
                            .reserve_shared_fault_pt(Some((region_base, region_len)))
                            .is_err()
                    {
                        return Err(SyscallError::ENOMEM);
                    }
                    claim_mprotect_entry(&mut mm, region_base, &mut rss);
                    PathAPlan::Eager {
                        file: Some(fr),
                        mm_peer_id: mm.peer_mm_id(),
                        demand_file: demand_shared_file,
                        charged_data: false,
                    }
                } else if !entry_copy.is_file()
                    && !entry_copy.is_shared()
                    && !entry_copy.is_mlocked()
                    && (mm.mlockall_flags & (MCL_FUTURE as u8)) == 0
                    && {
                        #[cfg(feature = "syscall_test")]
                        {
                            region_len / 0x1000 < POPULATE_REPORT_PAGES
                        }
                        #[cfg(not(feature = "syscall_test"))]
                        {
                            true
                        }
                    }
                    && admit_lazy_anon_overcommit(region_len / 0x1000)
                {
                    // Phase 2: Private anonymous PROT_NONE -> real upgrade (e.g.
                    // musl pthread_create's 128 KiB guard+stack mprotect) defers
                    // physical allocation and PTE installation to demand paging,
                    // matching sys_mmap's LAZY_ANON contract while keeping
                    // identical upfront cgroup::try_charge_memory accounting.
                    // Preserve UNFAULTED ONLY when the PROT_NONE entry was virgin
                    // (never populated): Path B (real -> PROT_NONE) clears
                    // UNFAULTED because empty PT/PD frames may remain for munmap
                    // to prune and reclaim (M2-1 SLICE-4e).
                    if mm
                        .reserve_shared_fault_pt(Some((region_base, region_len)))
                        .is_err()
                    {
                        return Err(SyscallError::ENOMEM);
                    }
                    if cgroup::try_charge_memory(cgroup_id, region_len as u64).is_err() {
                        mm.reclaim_empty_shared_fault_pt_capacity();
                        return Err(SyscallError::ENOMEM);
                    }
                    let preserved =
                        entry_copy.committed_flags_excluding_prot() & !MMAP_REGION_FLAG_UNFAULTED;
                    let unfaulted_bit = if entry_copy.is_unfaulted() {
                        MMAP_REGION_FLAG_UNFAULTED
                    } else {
                        0
                    };
                    let lazy_entry = MmapEntry::from_len_flags(
                        region_len,
                        preserved | new_prot_flags | MMAP_REGION_FLAG_LAZY_ANON | unfaulted_bit,
                    );
                    debug_validate_mmap_entry(lazy_entry);
                    if let Some(slot) = mm.mmap_regions.get_mut(&region_base) {
                        *slot = lazy_entry;
                    }
                    // Keep MmState::lazy_anon_cache synchronized with mmap_regions
                    // (reserve_shared_fault_pt above synced cache while entry was
                    // still PROT_NONE, so it omitted this region).
                    mm.note_lazy_anon_inserted(region_base, region_len);
                    mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(region_len as u64);
                    PathAPlan::LazyDone
                } else {
                    // Eager private path (private file-backed, mlocked, MCL_FUTURE, or
                    // overcommit-capped): charge cgroup and arm PENDING_MPROTECT +
                    // mprotect_pending_bytes across Step 2's lock-dropped population window.
                    let mut demand_private_file = false;
                    let file_opt = if entry_copy.is_file() {
                        match mm.file_regions.get(&region_base).cloned() {
                            Some(fr) => {
                                if !fr.shared
                                    && !entry_copy.is_mlocked()
                                    && (mm.mlockall_flags & (MCL_FUTURE as u8)) == 0
                                    && fr.backing.mmio_phys_range().is_none()
                                {
                                    if mm
                                        .reserve_shared_fault_pt(Some((region_base, region_len)))
                                        .is_err()
                                    {
                                        return Err(SyscallError::ENOMEM);
                                    }
                                    demand_private_file = true;
                                }
                                Some(fr)
                            }
                            None => return Err(SyscallError::EFAULT),
                        }
                    } else {
                        None
                    };
                    if cgroup::try_charge_memory(cgroup_id, region_len as u64).is_err() {
                        mm.reclaim_empty_shared_fault_pt_capacity();
                        return Err(SyscallError::ENOMEM);
                    }
                    mm.mprotect_pending_bytes =
                        mm.mprotect_pending_bytes.saturating_add(region_len as u64);
                    claim_mprotect_entry(&mut mm, region_base, &mut rss);
                    PathAPlan::Eager {
                        file: file_opt,
                        mm_peer_id: mm.peer_mm_id(),
                        demand_file: demand_private_file,
                        charged_data: true,
                    }
                }
            };

            let (region_file, mm_peer_id, demand_file, charged_data) = match path_a_plan {
                PathAPlan::Skip | PathAPlan::LazyDone => continue,
                PathAPlan::Eager {
                    file,
                    mm_peer_id,
                    demand_file,
                    charged_data,
                } => (file, mm_peer_id, demand_file, charged_data),
            };

            // Step 2: Allocate zeroed/file-backed frames + map pages.
            // Bounded holds, as sys_mmap; the free-frame precheck
            // refuses a region larger than the free frames before allocating.
            // The populator records the intermediate PT/PD frames
            // map_to builds for this PROT_NONE -> real materialization; they are
            // charged + ledgered at the Step-3 commit, mirroring sys_mmap.
            let mut refreshed_file_eof: Option<u64> = None;
            let mut keep_retained_sfp = false;
            let mut retained_upgraded_sfp: Option<crate::process::SharedFilePagesArc> = None;
            let (pt_frames, mut shared_file_pages, mut new_peer_lease): (
                vec::Vec<x86_64::structures::paging::PhysFrame>,
                Option<crate::process::SharedFilePagesArc>,
                Option<Arc<()>>,
            ) = if let Some(ref fr) = region_file {
                let cur_size = match fr.backing.file_size() {
                    Ok(sz) => {
                        refreshed_file_eof = Some(sz);
                        sz
                    }
                    Err(err) => {
                        let rollback_cgroup_id = {
                            let proc = process.lock();
                            let mut mm = mm_arc.lock();
                            if charged_data {
                                mm.mprotect_pending_bytes =
                                    mm.mprotect_pending_bytes.saturating_sub(region_len as u64);
                            }
                            if let Some(entry) = mm.mmap_regions.get_mut(&region_base) {
                                entry.clear_pending_mprotect();
                            }
                            mm.reclaim_empty_shared_fault_pt_capacity();
                            proc.cgroup_id
                        };
                        drop(region_file);
                        if charged_data {
                            cgroup::uncharge_memory(rollback_cgroup_id, region_len as u64);
                        }
                        return Err(err);
                    }
                };
                if demand_file {
                    (vec::Vec::new(), None, None)
                } else {
                    let pop_res = if fr.shared {
                        if let Some((mmio_phys, mmio_size)) = fr.backing.mmio_phys_range() {
                            populate_mmio_shared_pages(
                                region_base,
                                region_len,
                                flags,
                                mmio_phys,
                                mmio_size,
                                fr.file_offset,
                            )
                            .map(|frames| (frames, None, None))
                        } else if let Some(ref retained_sfp) = fr.shared_pages {
                            if retained_sfp.covers_eof_range(fr.file_offset, region_len, cur_size) {
                                // Reuse the retained `Arc<SharedFilePages>` directly:
                                // preserves any unstaged dirty pages without touching
                                // clean pages during promotion.
                                let upgrade_res = if flags.contains(PageTableFlags::WRITABLE) {
                                    retained_sfp.try_mark_writable()
                                } else {
                                    Ok(false)
                                };
                                match upgrade_res {
                                    Ok(did_upgrade) => match remap_existing_shared_file_pages(
                                        region_base,
                                        region_len,
                                        flags,
                                        retained_sfp,
                                        fr.file_offset,
                                        cur_size,
                                    ) {
                                        Ok(mut frames) => {
                                            let lease_res = if flags
                                                .contains(PageTableFlags::WRITABLE)
                                                && retained_sfp.is_writable()
                                            {
                                                if let Some(ref peer) = fr.peer_state {
                                                    let (fp_start, fp_end) = fr.file_page_range();
                                                    peer.register_writable(
                                                        mm_peer_id,
                                                        retained_sfp,
                                                        fp_start,
                                                        fp_end,
                                                    )
                                                    .map(Some)
                                                } else {
                                                    Ok(None)
                                                }
                                            } else {
                                                Ok(None)
                                            };
                                            match lease_res {
                                                Ok(lease) => {
                                                    keep_retained_sfp = true;
                                                    if did_upgrade {
                                                        retained_upgraded_sfp =
                                                            Some(Arc::clone(retained_sfp));
                                                    }
                                                    Ok((frames, None, lease))
                                                }
                                                Err(err) => {
                                                    let mut unmap_pt = unmap_vma_pt_range(
                                                        region_base,
                                                        region_len,
                                                        true,
                                                    )
                                                    .map(|(_, t)| t)
                                                    .unwrap_or_default();
                                                    let survivors = crate::populate::count_unpruned(
                                                        &mut frames,
                                                        &mut unmap_pt,
                                                    );
                                                    if did_upgrade {
                                                        retained_sfp.rollback_writable();
                                                    }
                                                    Err((err, unmap_pt, survivors))
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            if did_upgrade {
                                                retained_sfp.rollback_writable();
                                            }
                                            Err(err)
                                        }
                                    },
                                    Err(err) => Err((err, vec::Vec::new(), 0)),
                                }
                            } else {
                                // File grew past `retained_sfp` while PROT_NONE: retry
                                // ONLY genuinely dirty pages before replacing it.
                                let fp_start = fr.file_offset / 0x1000;
                                let fp_end = fp_start.saturating_add((region_len / 0x1000) as u64);
                                match retained_sfp.sync_range(fp_start, fp_end, false, false) {
                                    Ok(()) => match populate_file_shared_pages_with_seed(
                                        region_base,
                                        region_len,
                                        flags,
                                        &fr.backing,
                                        fr.file_offset,
                                        cur_size,
                                        Some(retained_sfp),
                                    ) {
                                        Ok((mut frames, sfp)) => {
                                            if sfp.is_writable() {
                                                if let Some(ref peer) = fr.peer_state {
                                                    let (fp_start, fp_end) = fr.file_page_range();
                                                    match peer.register_writable(
                                                        mm_peer_id, &sfp, fp_start, fp_end,
                                                    ) {
                                                        Ok(lease) => {
                                                            Ok((frames, Some(sfp), Some(lease)))
                                                        }
                                                        Err(err) => {
                                                            let mut unmap_pt = unmap_vma_pt_range(
                                                                region_base,
                                                                region_len,
                                                                true,
                                                            )
                                                            .map(|(_, t)| t)
                                                            .unwrap_or_default();
                                                            let survivors =
                                                                crate::populate::count_unpruned(
                                                                    &mut frames,
                                                                    &mut unmap_pt,
                                                                );
                                                            drop(sfp);
                                                            Err((err, unmap_pt, survivors))
                                                        }
                                                    }
                                                } else {
                                                    Ok((frames, Some(sfp), None))
                                                }
                                            } else {
                                                Ok((frames, Some(sfp), None))
                                            }
                                        }
                                        Err(err) => Err(err),
                                    },
                                    Err(err) => Err((err, vec::Vec::new(), 0)),
                                }
                            }
                        } else {
                            match populate_file_shared_pages(
                                region_base,
                                region_len,
                                flags,
                                &fr.backing,
                                fr.file_offset,
                                cur_size,
                            ) {
                                Ok((mut frames, sfp)) => {
                                    if sfp.is_writable() {
                                        if let Some(ref peer) = fr.peer_state {
                                            let (fp_start, fp_end) = fr.file_page_range();
                                            match peer.register_writable(
                                                mm_peer_id, &sfp, fp_start, fp_end,
                                            ) {
                                                Ok(lease) => Ok((frames, Some(sfp), Some(lease))),
                                                Err(err) => {
                                                    let mut unmap_pt = unmap_vma_pt_range(
                                                        region_base,
                                                        region_len,
                                                        true,
                                                    )
                                                    .map(|(_, t)| t)
                                                    .unwrap_or_default();
                                                    let survivors = crate::populate::count_unpruned(
                                                        &mut frames,
                                                        &mut unmap_pt,
                                                    );
                                                    drop(sfp);
                                                    Err((err, unmap_pt, survivors))
                                                }
                                            }
                                        } else {
                                            Ok((frames, Some(sfp), None))
                                        }
                                    } else {
                                        Ok((frames, Some(sfp), None))
                                    }
                                }
                                Err(err) => Err(err),
                            }
                        }
                    } else {
                        populate_file_private_pages(
                            region_base,
                            region_len,
                            flags,
                            fr.backing.as_ref(),
                            fr.file_offset,
                            cur_size,
                        )
                        .map(|frames| (frames, None, None))
                    };
                    match pop_res {
                        Ok(triple) => triple,
                        Err((error, rollback_tables, rollback_survivors)) => {
                            let rollback_cgroup_id = {
                                let proc = process.lock();
                                let mut mm = mm_arc.lock();
                                if charged_data {
                                    mm.mprotect_pending_bytes =
                                        mm.mprotect_pending_bytes.saturating_sub(region_len as u64);
                                }
                                if let Some(entry) = mm.mmap_regions.get_mut(&region_base) {
                                    entry.clear_pending_mprotect();
                                }
                                let (debit, charge) =
                                    mm.settle_failed_populate(&rollback_tables, rollback_survivors);
                                if debit > 0 {
                                    cgroup::uncharge_memory(proc.cgroup_id, debit);
                                }
                                if charge > 0 {
                                    cgroup::charge_memory_forced(proc.cgroup_id, charge);
                                }
                                mm.reclaim_empty_shared_fault_pt_capacity();
                                proc.cgroup_id
                            };
                            if !rollback_tables.is_empty() {
                                mm::buddy_allocator::free_physical_pages_batch(&rollback_tables);
                            }
                            drop(region_file);
                            if charged_data {
                                cgroup::uncharge_memory(rollback_cgroup_id, region_len as u64);
                            }
                            return Err(error);
                        }
                    }
                }
            } else {
                let map_result = EagerPopulator::new(
                    "mprotect",
                    &process,
                    region_base,
                    region_len / 0x1000,
                    flags,
                )
                .run();

                match map_result {
                    Err(failed) => {
                        // Re-read cgroup_id under lock before rollback uncharge.
                        // Clear mprotect_pending_bytes before uncharge.
                        let rollback_cgroup_id = {
                            let proc = process.lock();
                            let mut mm = mm_arc.lock();
                            if charged_data {
                                mm.mprotect_pending_bytes =
                                    mm.mprotect_pending_bytes.saturating_sub(region_len as u64);
                            }
                            // Clear the transient mprotect flag on rollback.
                            if let Some(entry) = mm.mmap_regions.get_mut(&region_base) {
                                entry.clear_pending_mprotect();
                            }
                            // Settle the rolled-back region's tables
                            // under this same hold (free-after-remove).
                            failed.settle(&mut mm, proc.cgroup_id);
                            proc.cgroup_id
                        };
                        if charged_data {
                            cgroup::uncharge_memory(rollback_cgroup_id, region_len as u64);
                        }
                        let error = populate_errno(failed.error);
                        drop(failed);
                        return Err(error);
                    }
                    Ok(frames) => (frames, None, None),
                }
            };

            // Step 3: Commit bookkeeping — clear PROT_NONE, set prot bits,
            // track charge.
            //
            // Verify the entry still exists and has our transient
            // PENDING_MPROTECT flag. If the entry was removed (e.g., by a
            // concurrent munmap that raced before we set the flag — should be
            // impossible with the flag, but defensive), roll back the charge
            // instead of silently re-inserting a ghost entry.
            let mut replaced_shared_pages: Option<crate::process::SharedFilePagesArc> = None;
            let mut replaced_peer_lease: Option<Arc<()>> = None;
            let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);
            let commit_result: Result<MmapEntry, ()> = {
                let proc = process.lock();
                let mut mm = mm_arc.lock();
                match mm.mmap_regions.get(&region_base).copied() {
                    Some(old) if old.is_pending_mprotect() => {
                        // Entry present with our transient flag — commit.
                        // Clear PROT_NONE + old prot bits + transient mprotect flag,
                        // keeping UNFAULTED only when `demand_file` deferred PTE installation.
                        let preserved =
                            old.committed_flags_excluding_prot() & !MMAP_REGION_FLAG_UNFAULTED;
                        let unfaulted_bit = if demand_file {
                            MMAP_REGION_FLAG_UNFAULTED
                        } else {
                            0
                        };
                        let new_entry = MmapEntry::from_len_flags(
                            region_len,
                            preserved | new_prot_flags | unfaulted_bit,
                        );
                        // next-phase #11: `region_base` is present (matched just
                        // above under this same lock hold), so replace in place —
                        // get_mut cannot allocate, keeping this commit infallible.
                        rss.before_promotion(&mut mm, new_entry, demand_file);
                        if let Some(slot) = mm.mmap_regions.get_mut(&region_base) {
                            *slot = new_entry;
                        }
                        if old.is_file() && prot & PROT_EXEC != 0 {
                            if let Some(fr) = mm.file_regions.get_mut(&region_base) {
                                appraisals.retain_pin(fr);
                            }
                        }
                        if let Some(eof) = refreshed_file_eof {
                            if let Some(fr) = mm.file_regions.get_mut(&region_base) {
                                fr.mapped_eof = eof;
                                if fr.shared {
                                    if !keep_retained_sfp {
                                        replaced_shared_pages = fr.shared_pages.take();
                                        fr.shared_pages = shared_file_pages.take();
                                        replaced_peer_lease =
                                            fr.set_writable_peer_lease(new_peer_lease.take());
                                    } else if let Some(lease) = new_peer_lease.take() {
                                        replaced_peer_lease =
                                            fr.set_writable_peer_lease(Some(lease));
                                    } else if !flags.contains(PageTableFlags::WRITABLE) {
                                        replaced_peer_lease = fr.set_writable_peer_lease(None);
                                    }
                                    if let Some(ref upgraded) = retained_upgraded_sfp {
                                        upgraded.commit_writable();
                                    }
                                    fr.set_demand_paged(
                                        demand_file
                                            || fr
                                                .shared_pages
                                                .as_ref()
                                                .is_some_and(|s| s.fault_on_access),
                                    );
                                } else {
                                    fr.set_demand_paged(demand_file);
                                }
                            }
                        }
                        if charged_data {
                            mm.vm_charged_bytes =
                                mm.vm_charged_bytes.saturating_add(region_len as u64);
                            // Charge is now reflected in mmap_regions.
                            mm.mprotect_pending_bytes =
                                mm.mprotect_pending_bytes.saturating_sub(region_len as u64);
                        }
                        if pt_bytes > 0 {
                            cgroup::charge_memory_forced(proc.cgroup_id, pt_bytes);
                            mm.record_pt_charge(&pt_frames);
                        }
                        Ok(new_entry)
                    }
                    _ => {
                        if let Some(ref upgraded) = retained_upgraded_sfp {
                            upgraded.rollback_writable();
                        }
                        if charged_data {
                            mm.mprotect_pending_bytes =
                                mm.mprotect_pending_bytes.saturating_sub(region_len as u64);
                        }
                        Err(())
                    }
                }
            };
            drop(retained_upgraded_sfp);
            drop(replaced_peer_lease);
            drop(new_peer_lease);
            drop(replaced_shared_pages);
            drop(shared_file_pages);
            drop(region_file);

            let (committed, prefault_shared_mprotect) = match commit_result {
                Ok(entry) => {
                    let should_prefault =
                        entry.is_shared() && entry.is_file() && !entry.is_prot_none() && {
                            let mm = mm_arc.lock();
                            let mcl_eager = (mm.mlockall_flags & (MCL_FUTURE as u8)) != 0
                                && (mm.mlockall_flags & (MCL_ONFAULT as u8)) == 0;
                            (entry.is_mlocked() || mcl_eager)
                                && mm.file_regions.get(&region_base).is_some_and(|fr| {
                                    fr.shared_pages
                                        .as_ref()
                                        .is_some_and(|sfp| sfp.fault_on_access)
                                })
                        };
                    (entry, should_prefault)
                }
                Err(()) => {
                    if charged_data {
                        // Rollback charge — entry was removed during PT ops.
                        let rollback_cgroup_id = process.lock().cgroup_id;
                        cgroup::uncharge_memory(rollback_cgroup_id, region_len as u64);
                    }
                    // Continue with remaining regions (POSIX allows partial success).
                    continue;
                }
            };

            if prefault_shared_mprotect {
                let _ = madvise_populate_range(
                    &mm_arc,
                    pid,
                    region_base,
                    region_base.saturating_add(region_len),
                    false,
                );
            }

            // sync_vm_siblings_mprotect_flags is no longer
            // needed — all CLONE_VM siblings share the same MmState.
            let _ = committed; // suppress unused variable warning
        }
    }

    // ---------------------------------------------------------------
    // Path B — real permissions → PROT_NONE:
    // Unmap/free frames, uncharge cgroup, set PROT_NONE flag.
    // ---------------------------------------------------------------
    if is_target_prot_none && !real_regions.is_empty() {
        for &(region_base, region_len) in &real_regions {
            // (found during the D2-MMAP-LIFECYCLE Phase 2 re-land
            // audit): Path B demotes a real region to PROT_NONE by unmapping its
            // frames with the shared MmState lock DROPPED for the page-table
            // work. The previous code set NO transient marker over that window,
            // so a concurrent munmap (or mprotect) on the same MmState (a
            // CLONE_VM sibling) could interleave: capture the region as still
            // real+charged, mark PENDING_UNMAP, drop its lock — and this path's
            // commit would then transition to PROT_NONE and uncharge the cgroup,
            // after which the racing munmap's Phase 3 would uncharge the SAME
            // bytes a SECOND time (cgroup memory_current driven below true usage
            // → memory.max isolation bypass / container DoS). Mirror Path A's
            // proven protocol: claim the entry with PENDING_MPROTECT under the
            // lock BEFORE the unmap, so concurrent munmap / mprotect / fork fail
            // closed on has_transient() for the whole window. The claim is
            // released by the prot_none() commit in Step 3.
            //
            // Path B does NOT touch mprotect_pending_bytes: unlike Path A it does
            // not pre-charge — the region stays charged across the claim window
            // (still non-PROT_NONE, so compute_cgroup_charged_bytes() keeps
            // counting it) and the charge is removed exactly once, at commit.
            //
            // Step 1: Claim the live entry under the lock, re-validating against
            // the Phase-0 snapshot (the lock was free since classification, so a
            // racing op may have demoted / removed / split it in between).
            enum PathBClaim {
                SharedAnon,
                SharedFile {
                    sfp_info: Option<(crate::process::SharedFilePagesArc, u64)>,
                    is_mmio: bool,
                },
                Private,
            }

            let claimed: Option<PathBClaim> = {
                let mut mm = mm_arc.lock();
                if mm.fork_in_progress {
                    return Err(SyscallError::EAGAIN);
                }
                let entry_copy = mm.mmap_regions.get(&region_base).copied();
                match entry_copy {
                    Some(entry) => {
                        if entry.is_prot_none() {
                            // A concurrent mprotect already demoted + uncharged it.
                            None
                        } else if entry.has_transient() {
                            // Another in-flight op (munmap / mprotect) owns it and
                            // will account for it. POSIX permits partial success.
                            None
                        } else if entry.len() != region_len {
                            // Region was split/resized in the window;
                            // the stale Phase-0 length no longer matches the live
                            // entry. Skip rather than rewrite a mismatched length.
                            None
                        } else {
                            let claim = if entry.is_shared() && !entry.is_file() {
                                PathBClaim::SharedAnon
                            } else if entry.is_shared() && entry.is_file() {
                                let (sfp_info, is_mmio) = mm
                                    .file_regions
                                    .get(&region_base)
                                    .map(|fr| {
                                        (
                                            fr.shared_pages
                                                .as_ref()
                                                .map(|sp| (Arc::clone(sp), fr.file_offset)),
                                            fr.backing.mmio_phys_range().is_some(),
                                        )
                                    })
                                    .unwrap_or((None, false));
                                PathBClaim::SharedFile { sfp_info, is_mmio }
                            } else {
                                PathBClaim::Private
                            };
                            claim_mprotect_entry(&mut mm, region_base, &mut rss);
                            Some(claim)
                        }
                    }
                    None => None, // a concurrent munmap removed + uncharged it.
                }
            };
            let Some(claim) = claimed else {
                continue;
            };
            if crate::probes::has_uprobe_in_range(
                tgid,
                mm_root_phys,
                region_base,
                region_base.saturating_add(region_len),
            ) {
                crate::probes::cleanup_uprobes_for_range(
                    tgid,
                    mm_root_phys,
                    region_base,
                    region_base.saturating_add(region_len),
                    true,
                );
            }
            let shared_file_sfp_hold = match claim {
                PathBClaim::SharedAnon => {
                    // Shared anonymous real -> PROT_NONE: unmap present leaf PTEs
                    // WITHOUT freeing SharedAnonPages backing frames, flush TLB,
                    // and mark both VMA and SharedAnonRegion PROT_NONE.
                    let mut removed_any = false;
                    let mut chunk_off = 0usize;
                    while chunk_off < region_len {
                        let chunk_base = region_base + chunk_off;
                        let chunk_len = (region_len - chunk_off).min(mm::HUGE_PAGE_2M_SIZE);
                        let chunk_removed = unsafe {
                            with_current_manager(VirtAddr::new(0), |manager| {
                                let mut removed_count = 0usize;
                                manager.unmap_user_range_no_flush(
                                    VirtAddr::new(chunk_base as u64),
                                    chunk_len,
                                    |_, _| {
                                        removed_count += 1;
                                    },
                                );
                                removed_count
                            })
                        };
                        if chunk_removed > 0 {
                            removed_any = true;
                        }
                        chunk_off += chunk_len;
                    }
                    if removed_any {
                        mm::flush_current_as_range(VirtAddr::new(region_base as u64), region_len);
                    }
                    commit_shared_anon_prot_none(&mut mm_arc.lock(), region_base, &mut rss);
                    continue;
                }
                PathBClaim::SharedFile { sfp_info, is_mmio } => {
                    if is_mmio {
                        // Device MMIO frames are not RAM: clear leaf PTEs and flush
                        // TLB without touching PAGE_REF_COUNT or buddy allocator.
                        let mut removed_any = false;
                        let mut chunk_off = 0usize;
                        while chunk_off < region_len {
                            let chunk_base = region_base + chunk_off;
                            let chunk_len = (region_len - chunk_off).min(mm::HUGE_PAGE_2M_SIZE);
                            let chunk_removed = unsafe {
                                with_current_manager(VirtAddr::new(0), |manager| {
                                    let mut removed_count = 0usize;
                                    manager.unmap_user_range_no_flush(
                                        VirtAddr::new(chunk_base as u64),
                                        chunk_len,
                                        |_, _| {
                                            removed_count += 1;
                                        },
                                    );
                                    removed_count
                                })
                            };
                            if chunk_removed > 0 {
                                removed_any = true;
                            }
                            chunk_off += chunk_len;
                        }
                        if removed_any {
                            mm::flush_current_as_range(
                                VirtAddr::new(region_base as u64),
                                region_len,
                            );
                        }
                        let detached_sfp = {
                            let mut mm = mm_arc.lock();
                            match mm.mmap_regions.get(&region_base).copied() {
                                Some(old) if old.is_pending_mprotect() => {
                                    let live_len = old.len();
                                    rss.before_demotion(&mut mm);
                                    if let Some(slot) = mm.mmap_regions.get_mut(&region_base) {
                                        *slot = MmapEntry::prot_none_shared_file(live_len);
                                    }
                                    if old.is_mlocked() {
                                        mm.locked_vm_bytes =
                                            mm.locked_vm_bytes.saturating_sub(live_len as u64);
                                    }
                                    mm.file_regions.get_mut(&region_base).and_then(|fr| {
                                        fr.set_demand_paged(false);
                                        fr.shared_pages.take()
                                    })
                                }
                                _ => None,
                            }
                        };
                        drop(detached_sfp);
                        drop(sfp_info);
                        continue;
                    }
                    // Regular shared file: keep `sfp_info` alive across Step 2 so
                    // `PAGE_REF_COUNT.release` only drops the PTE mapping pin while
                    // `SharedFilePages` retains its owner pin, then release both
                    // outside locks after Step 3 commits PROT_NONE.
                    Some(sfp_info)
                }
                PathBClaim::Private => None,
            };

            // ---------------------------------------------------------------
            // This
            // real -> PROT_NONE demotion deliberately does NOT prune the now-empty
            // intermediate PT/PD tables. The region stays in mmap_regions as
            // PROT_NONE and its tables stay charged in the per-AS ledger; they are
            // reclaimed + frame-identity-reconciled later by sys_munmap Phase-3 (the
            // common path) or wholesale at last-exit / exec teardown
            // (process::free_process_resources). Pruning here would only churn tables a
            // later Path-A re-materialization rebuilds. This is OVER-COUNT-SAFE
            // (charged-but-reserved): never a memory.max bypass and never a leak —
            // reclamation is by page-table-STRUCTURE walk (prune_empty_tables_in_range)
            // + frame-identity reconcile (pt_ledger_reconcile), NOT by mmap_regions
            // membership. See docs/next-phase-plan.md (M2-1 SLICE-4e) for the full
            // 5-path reclamation proof, incl. the forked-child non-authoritative case
            // (pt_ledger_authoritative=false skips the munmap-time debit; the inherited
            // basis rides to wholesale teardown, process.rs free_process_resources).
            // The DEFER adds zero code under PT_LOCK and zero ledger writes under the
            // Step-3 Process+MmState hold — migration-atomicity is untouched.
            // ---------------------------------------------------------------
            // Step 2: Unmap pages and free frames (COW-aware).
            // Pre-split at most two partial boundary 2 MiB huge pages BEFORE
            // clearing any leaves; roll back PENDING_MPROTECT cleanly on OOM.
            if let Err(e) =
                split_partial_boundary_huge_pages(&process, &mm_arc, region_base, region_len)
            {
                let mut mm = mm_arc.lock();
                if let Some(entry) = mm.mmap_regions.get_mut(&region_base) {
                    if entry.is_pending_mprotect() {
                        entry.clear_pending_mprotect();
                    }
                }
                return Err(e);
            }

            // Quiesce concurrent writers BEFORE sampling hardware PTE DIRTY bits:
            // atomically clear WRITABLE on every present writable leaf in this
            // shared file VMA (preserving concurrent hardware ACCESSED/DIRTY
            // updates from sibling CPUs) and complete a TLB shootdown first so no
            // CLONE_VM sibling can land a store between the DIRTY scan and leaf
            // teardown, while keeping untouched clean pages clean (no spurious
            // RamFS mtime/ctime or Ext3 sparse-hole allocation).
            if let Some(Some((ref sfp, file_offset))) = shared_file_sfp_hold {
                if sfp.is_writable() {
                    let mut downgraded_any = false;
                    let mut chunk_off = 0usize;
                    while chunk_off < region_len {
                        let chunk_base = region_base + chunk_off;
                        let chunk_len = (region_len - chunk_off).min(mm::HUGE_PAGE_2M_SIZE);
                        let chunk_downgraded = unsafe {
                            with_current_manager(VirtAddr::new(0), |manager| {
                                let mut changed = false;
                                for off in (0..chunk_len).step_by(0x1000) {
                                    let page = Page::containing_address(VirtAddr::new(
                                        (chunk_base + off) as u64,
                                    ));
                                    if matches!(
                                        manager.clear_user_page_writable_atomic_no_flush(page),
                                        Ok(true)
                                    ) {
                                        changed = true;
                                    }
                                }
                                changed
                            })
                        };
                        if chunk_downgraded {
                            downgraded_any = true;
                        }
                        chunk_off += chunk_len;
                    }
                    if downgraded_any {
                        mm::flush_current_as_range(VirtAddr::new(region_base as u64), region_len);
                    }
                }
                sfp.harvest_dirty_ptes_for_root(
                    mm_root_phys,
                    region_base,
                    file_offset,
                    region_base,
                    region_base.saturating_add(region_len),
                    false,
                );
            }

            // Fallible deferred frame collection with immediate flush+free on OOM.
            // Issue #109 §1.1 (H1): Always complete TLB shootdown BEFORE calling
            // `PAGE_REF_COUNT.release` so a concurrent process on another PT lock
            // shard cannot observe refcount 2->1 and perform an in-place writable
            // CoW upgrade (or frame reuse) while a sibling CPU still holds a stale TLB.
            // Process in 2 MiB-aligned chunks so an aligned 2 MiB MAP_HUGETLB
            // span demoted to PROT_NONE is returned intact through
            // `release_contiguous_2m_huge_span` outside PT_LOCK rather than
            // freed frame-by-frame to buddy while still tracked in `checked_out`.
            let mut removed_leaf_count = 0usize;
            let mut chunk_off = 0usize;
            while chunk_off < region_len {
                let chunk_base = region_base + chunk_off;
                let next_2m = (chunk_base & !(mm::HUGE_PAGE_2M_SIZE - 1))
                    .saturating_add(mm::HUGE_PAGE_2M_SIZE);
                let chunk_len = (region_len - chunk_off).min(next_2m - chunk_base);
                let track_huge_contig = chunk_len == mm::HUGE_PAGE_2M_SIZE
                    && (chunk_base & (mm::HUGE_PAGE_2M_SIZE - 1)) == 0;

                let (unmapped_frames, huge_contig_base, huge_contig_len, chunk_removed) = unsafe {
                    use alloc::vec::Vec;
                    use mm::memory::FrameAllocator;
                    use x86_64::structures::paging::PhysFrame;

                    with_current_manager(
                        VirtAddr::new(0),
                        |manager| -> (Vec<PhysFrame>, u64, usize, usize) {
                            let mut frame_alloc = FrameAllocator::new();
                            let mut unmapped_frames: Vec<PhysFrame> = Vec::new();
                            if !track_huge_contig {
                                let _ = unmapped_frames.try_reserve(chunk_len / 0x1000);
                            }
                            let mut huge_contig_base = 0u64;
                            let mut huge_contig_len = 0usize;
                            let mut huge_contig_broken = !track_huge_contig;
                            let mut removed_count = 0usize;

                            manager.unmap_user_range_no_flush(
                                VirtAddr::new(chunk_base as u64),
                                chunk_len,
                                |page, frame| {
                                    removed_count += 1;
                                    let f_phys = frame.start_address().as_u64();
                                    if !huge_contig_broken {
                                        if huge_contig_len == 0 {
                                            if (f_phys & ((mm::HUGE_PAGE_2M_SIZE as u64) - 1)) == 0
                                            {
                                                huge_contig_base = f_phys;
                                                huge_contig_len = 1;
                                                return;
                                            }
                                            huge_contig_broken = true;
                                        } else if f_phys
                                            == huge_contig_base + (huge_contig_len as u64) * 4096
                                            && huge_contig_len < mm::HUGE_PAGE_2M_PAGES
                                        {
                                            huge_contig_len += 1;
                                            return;
                                        } else {
                                            huge_contig_broken = true;
                                            let prefix_base = huge_contig_base;
                                            let prefix_len = huge_contig_len;
                                            huge_contig_base = 0;
                                            huge_contig_len = 0;
                                            let mut prefix_flushed = false;
                                            for i in 0..prefix_len {
                                                let pf = PhysFrame::containing_address(
                                                    x86_64::PhysAddr::new(
                                                        prefix_base + (i as u64) * 4096,
                                                    ),
                                                );
                                                if unmapped_frames.try_reserve(1).is_ok() {
                                                    unmapped_frames.push(pf);
                                                } else {
                                                    if !prefix_flushed {
                                                        mm::flush_current_as_range(
                                                            VirtAddr::new(chunk_base as u64),
                                                            chunk_len,
                                                        );
                                                        prefix_flushed = true;
                                                    }
                                                    let phys_addr =
                                                        pf.start_address().as_u64() as usize;
                                                    if PAGE_REF_COUNT
                                                        .release(phys_addr)
                                                        .should_free_unmapped()
                                                    {
                                                        frame_alloc.deallocate_frame(pf);
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    if unmapped_frames.try_reserve(1).is_ok() {
                                        unmapped_frames.push(frame);
                                    } else {
                                        mm::flush_current_as_page(page.start_address());
                                        let phys_addr = frame.start_address().as_u64() as usize;
                                        if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped()
                                        {
                                            frame_alloc.deallocate_frame(frame);
                                        }
                                    }
                                },
                            );

                            // Batch TLB shootdown BEFORE releasing any refcount or freeing frames.
                            if !unmapped_frames.is_empty() || huge_contig_len > 0 {
                                mm::flush_current_as_range(
                                    VirtAddr::new(chunk_base as u64),
                                    chunk_len,
                                );
                            }
                            (
                                unmapped_frames,
                                huge_contig_base,
                                huge_contig_len,
                                removed_count,
                            )
                        },
                    )
                };

                removed_leaf_count += chunk_removed;

                // Release refcounts and return intact 2 MiB pool spans (or free
                // individual 4 KiB frames) OUTSIDE PT_LOCK, strictly after the
                // TLB shootdown completed above.
                if huge_contig_len == mm::HUGE_PAGE_2M_PAGES && unmapped_frames.is_empty() {
                    release_contiguous_2m_huge_span(huge_contig_base);
                } else {
                    let mut frame_alloc = mm::memory::FrameAllocator::new();
                    for i in 0..huge_contig_len {
                        let pf = x86_64::structures::paging::PhysFrame::containing_address(
                            x86_64::PhysAddr::new(huge_contig_base + (i as u64) * 4096),
                        );
                        let phys_addr = pf.start_address().as_u64() as usize;
                        if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                            frame_alloc.deallocate_frame(pf);
                        }
                    }
                    for frame in unmapped_frames {
                        let phys_addr = frame.start_address().as_u64() as usize;
                        if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                            frame_alloc.deallocate_frame(frame);
                        }
                    }
                }

                chunk_off += chunk_len;
            }

            // Stage ONLY genuinely dirty pages into the backing inode BEFORE
            // detaching `fr.shared_pages`. If staging fails (e.g. ENOMEM/EIO in
            // ext2 dirty-list growth), retain `fr.shared_pages` on the demoted
            // VMA so a later `msync(MS_SYNC)` retries or propagates the failure
            // before acknowledging durability.
            let shared_stage_ok = if let Some(Some((ref sfp, file_offset))) = shared_file_sfp_hold {
                let fp_start = file_offset / 0x1000;
                let fp_end = fp_start.saturating_add((region_len / 0x1000) as u64);
                sfp.sync_range(fp_start, fp_end, false, false).is_ok()
            } else {
                true
            };
            // Step 3: Commit real→PROT_NONE in the shared MmState, releasing the
            // PENDING_MPROTECT claim (prot_none() clears every flag but
            // PROT_NONE). Because we held the claim across the unmap window, the
            // entry is guaranteed present, still our claim, and unchanged in
            // length. Read cgroup_id under the SAME Process→MmState critical
            // section as the vm_charged_bytes decrement (R146-2 pattern) so a
            // concurrent cgroup migration can never split the decrement from its
            // uncharge target. Write the LIVE entry length, not the
            // stale Phase-0 region_len.
            let mut detached_ima_pin = None;
            let (transition, detached_sfp, detached_lease): (
                Option<(u64, u64)>,
                Option<crate::process::SharedFilePagesArc>,
                Option<Arc<()>>,
            ) = {
                let proc = process.lock();
                let mut mm = mm_arc.lock();
                match mm.mmap_regions.get(&region_base).copied() {
                    Some(old) if old.is_pending_mprotect() => {
                        let live_len = old.len();
                        // next-phase #11: `region_base` is present (matched just
                        // above under this same lock hold), so replace in place —
                        // get_mut cannot allocate, keeping this commit infallible.
                        rss.before_demotion(&mut mm);
                        if let Some(slot) = mm.mmap_regions.get_mut(&region_base) {
                            *slot = if old.is_file() && old.is_shared() {
                                MmapEntry::prot_none_shared_file(live_len)
                            } else if old.is_file() {
                                MmapEntry::prot_none_file(live_len)
                            } else {
                                MmapEntry::prot_none(live_len)
                            };
                        }
                        if old.is_file() {
                            detached_ima_pin = mm
                                .file_regions
                                .get_mut(&region_base)
                                .and_then(|fr| fr.ima_pin.take());
                        }
                        let (
                            detached_sfp,
                            detached_lease,
                            was_demand_shared_file,
                            was_fault_shared_file,
                        ) = if old.is_file() && old.is_shared() {
                            mm.file_regions
                                .get_mut(&region_base)
                                .map(|fr| {
                                    let was_demand = fr.shared
                                        && fr.shared_pages.is_none()
                                        && fr.backing.mmio_phys_range().is_none();
                                    let was_fault_shared = fr
                                        .shared_pages
                                        .as_ref()
                                        .is_some_and(|sfp| sfp.fault_on_access);
                                    fr.set_demand_paged(false);
                                    // All PTEs for this VMA have been unmapped and DIRTY bits
                                    // harvested, so always retire our writable-peer lease here
                                    // (preventing forced peer writeback on clean/sparse pages).
                                    // Detach `shared_pages` only when staging succeeded; on
                                    // staging failure keep `shared_pages` pinned so `known_sfps`
                                    // can retry only genuinely dirty pages on the next `msync`.
                                    let lease = fr.set_writable_peer_lease(None);
                                    let detached = if shared_stage_ok
                                        && !fr
                                            .shared_pages
                                            .as_ref()
                                            .is_some_and(|sfp| sfp.has_pin_set())
                                    {
                                        fr.shared_pages.take()
                                    } else {
                                        None
                                    };
                                    (detached, lease, was_demand, was_fault_shared)
                                })
                                .unwrap_or((None, None, false, false))
                        } else {
                            (None, None, false, false)
                        };
                        mm.invalidate_lazy_anon_cache();
                        if was_fault_shared_file && removed_leaf_count > 0 {
                            mm.shared_fault_resident_pages = mm
                                .shared_fault_resident_pages
                                .saturating_sub(removed_leaf_count as u32);
                        }
                        if old.is_lazy_anon() && removed_leaf_count > 0 {
                            mm.lazy_anon_resident_bytes = mm
                                .lazy_anon_resident_bytes
                                .saturating_sub((removed_leaf_count as u64).saturating_mul(0x1000));
                        } else if old.is_file()
                            && !old.is_shared()
                            && removed_leaf_count > 0
                            && mm
                                .file_regions
                                .get(&region_base)
                                .is_some_and(|fr| !fr.shared && fr.is_demand_paged())
                        {
                            mm.private_file_resident_pages = mm
                                .private_file_resident_pages
                                .saturating_sub(removed_leaf_count as u32);
                        }
                        if old.is_mlocked() {
                            mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(live_len as u64);
                        }
                        mm.reclaim_empty_shared_fault_pt_capacity();
                        if old.is_shared() {
                            if was_demand_shared_file && removed_leaf_count > 0 {
                                let demand_bytes =
                                    (removed_leaf_count as u64).saturating_mul(0x1000);
                                mm.elf_charged_bytes =
                                    mm.elf_charged_bytes.saturating_sub(demand_bytes);
                                (
                                    Some((proc.cgroup_id, demand_bytes)),
                                    detached_sfp,
                                    detached_lease,
                                )
                            } else {
                                (None, detached_sfp, detached_lease)
                            }
                        } else {
                            mm.vm_charged_bytes =
                                mm.vm_charged_bytes.saturating_sub(live_len as u64);
                            (
                                Some((proc.cgroup_id, live_len as u64)),
                                detached_sfp,
                                detached_lease,
                            )
                        }
                    }
                    _ => {
                        debug_assert!(
                            false,
                            "mprotect Path B: lost PENDING_MPROTECT claim at {:#x}",
                            region_base
                        );
                        (None, None, None)
                    }
                }
            };
            drop(detached_ima_pin);
            drop(detached_lease);
            drop(detached_sfp);
            drop(shared_file_sfp_hold);

            if let Some((uncharge_cgroup_id, uncharge_bytes)) = transition {
                cgroup::uncharge_memory(uncharge_cgroup_id, uncharge_bytes);
            }
        }
    }

    // Path C used to change PTEs first and only later rewrite VMA
    // protection metadata. A CLONE_VM sibling could fork in that gap and clone
    // new PTEs with old metadata. Claim every covered VMA before PT_LOCK and
    // retain the claim through the metadata commit.
    struct MprotectPteReservation {
        mm: Arc<crate::process::MmLock>,
        start: usize,
        end: usize,
        armed: bool,
    }
    impl Drop for MprotectPteReservation {
        fn drop(&mut self) {
            if self.armed {
                let mut mm = self.mm.lock();
                for (_, entry) in mm.mmap_regions.range_mut(self.start..self.end) {
                    if entry.is_pending_mprotect() {
                        entry.clear_pending_mprotect();
                    }
                }
            }
        }
    }

    // Stack-inline rollback storage for small mprotect ranges (<= 8 pages) so
    // hot single-page mprotect toggles incur zero heap allocation; larger ranges
    // spill to a pre-reserved Vec before touching PTEs (on ENOMEM, dropping
    // `MprotectPteReservation` releases PENDING_MPROTECT cleanly).
    const SMALL_PTE_ROLLBACK_INLINE: usize = 8;
    enum SmallPteRollback {
        Inline {
            buf: [core::mem::MaybeUninit<(Page, PageTableFlags)>; SMALL_PTE_ROLLBACK_INLINE],
            len: usize,
        },
        Heap(Vec<(Page, PageTableFlags)>),
    }
    impl SmallPteRollback {
        fn try_with_capacity(cap: usize) -> Result<Self, SyscallError> {
            if cap <= SMALL_PTE_ROLLBACK_INLINE {
                Ok(Self::Inline {
                    buf: [const { core::mem::MaybeUninit::uninit() }; SMALL_PTE_ROLLBACK_INLINE],
                    len: 0,
                })
            } else {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).map_err(|_| SyscallError::ENOMEM)?;
                Ok(Self::Heap(v))
            }
        }
        #[inline]
        fn push(&mut self, item: (Page, PageTableFlags)) {
            match self {
                Self::Inline { buf, len } => {
                    buf[*len].write(item);
                    *len += 1;
                }
                Self::Heap(v) => v.push(item),
            }
        }
        #[inline]
        fn as_slice(&self) -> &[(Page, PageTableFlags)] {
            match self {
                Self::Inline { buf, len } => {
                    // lint-repr-c-copy: allow (typed slice view over initialized MaybeUninit<(Page, PageTableFlags)> prefix, not byte serialization)
                    unsafe {
                        core::slice::from_raw_parts(
                            buf.as_ptr().cast::<(Page, PageTableFlags)>(),
                            *len,
                        )
                    }
                }
                Self::Heap(v) => v.as_slice(),
            }
        }
    }

    let mut retiring_ima_pins = vec::Vec::new();
    let mut path_c_leases: vec::Vec<(usize, Arc<()>)> = vec::Vec::new();
    let mut downgraded_shared_files: vec::Vec<(
        usize,
        crate::process::SharedFilePagesArc,
        u64,
        usize,
    )> = vec::Vec::new();
    let mut pte_reservation = {
        let mut mm = mm_arc.lock();
        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        let mm_peer_id = mm.peer_mm_id();
        let mut coverage = addr;
        let mut all_unfaulted_real = !is_target_prot_none;
        for (&region_base, entry) in mm.mmap_regions.range(addr..end) {
            if entry.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if region_base > coverage {
                return Err(SyscallError::ENOMEM);
            }
            let region_end = region_base.saturating_add(entry.len());
            // Reject any VMA extending past `end` (e.g., a CLONE_VM sibling
            // unmapped and replaced `[addr, end)` with a wider VMA after
            // Phase-0 splitting) so Path C never mutates permissions past `end`.
            if region_end > end {
                return Err(SyscallError::EBUSY);
            }
            // If targeting PROT_NONE, Path B already demoted every live real
            // VMA; if a CLONE_VM sibling materialized a non-PROT_NONE VMA in
            // the gap, fail with EBUSY rather than stripping RWX bits without
            // uncharging cgroup memory. Symmetrically, when granting real
            // permissions, Path A already promoted every PROT_NONE VMA; if a
            // CLONE_VM sibling split or demoted a VMA back to PROT_NONE in the
            // gap, fail with EBUSY rather than returning success with an
            // unmaterialized PROT_NONE reservation still present.
            if is_target_prot_none && !entry.is_prot_none() {
                return Err(SyscallError::EBUSY);
            }
            if !is_target_prot_none && entry.is_prot_none() {
                return Err(SyscallError::EBUSY);
            }
            // Re-validate W^X / PR_SET_MDWE and backing `allows_exec` under
            // `mm_arc.lock()` before committing Path C to prevent RW->RX or
            // concurrent MDWE latch TOCTOU bypasses across CLONE_VM siblings.
            if !is_target_prot_none {
                check_mprotect_wx_policy(
                    strict_wx,
                    u64::from(mm.mdwe_flags),
                    prot,
                    entry.prot_exec(),
                    !entry.is_shared() && !entry.is_file(),
                )?;
                if entry.is_file() && (prot & PROT_EXEC) != 0 {
                    let allows = mm
                        .file_regions
                        .get(&region_base)
                        .is_some_and(|fr| appraisals.permits_region(fr, *entry));
                    if !allows {
                        return Err(SyscallError::EACCES);
                    }
                }
                if entry.is_file() && prot & PROT_EXEC == 0 {
                    if let Some(pin) = mm
                        .file_regions
                        .get(&region_base)
                        .and_then(|fr| fr.ima_pin.as_ref())
                    {
                        retiring_ima_pins
                            .try_reserve(1)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        retiring_ima_pins.push(pin.clone());
                    }
                }
                if entry.is_shared() && !entry.is_file() {
                    let Some(sr) = mm.shared_regions.get(&region_base) else {
                        return Err(SyscallError::EFAULT);
                    };
                    check_shared_anon_mprotect(sr, prot)?;
                }
                if entry.is_shared() && entry.is_file() {
                    if (prot & PROT_WRITE) != 0 {
                        let Some(fr) = mm.file_regions.get(&region_base) else {
                            return Err(SyscallError::EACCES);
                        };
                        if !fr.backing.is_writable() {
                            return Err(SyscallError::EACCES);
                        }
                        if let Some(ref sp) = fr.shared_pages {
                            // Re-acquire a guarded provisional writable claim for any
                            // live `SharedFilePages` that a `CLONE_VM` sibling promoted
                            // to `PROT_READ` after Phase 0 (or whose claim is still
                            // provisional), enforcing `F_SEAL_WRITE` and ensuring
                            // `writable_upgrade_guard` rolls it back on any error.
                            if !writable_upgrade_guard
                                .upgraded
                                .last()
                                .is_some_and(|u| Arc::ptr_eq(u, sp))
                            {
                                match sp.try_mark_writable() {
                                    Ok(true) => {
                                        if writable_upgrade_guard.upgraded.try_reserve(1).is_err() {
                                            sp.rollback_writable();
                                            return Err(SyscallError::ENOMEM);
                                        }
                                        writable_upgrade_guard.upgraded.push(Arc::clone(sp));
                                    }
                                    Ok(false) => {}
                                    Err(err) => return Err(err),
                                }
                            }
                            if !fr.has_writable_peer_lease() {
                                if let Some(ref peer) = fr.peer_state {
                                    path_c_leases
                                        .try_reserve(1)
                                        .map_err(|_| SyscallError::ENOMEM)?;
                                    let (fp_start, fp_end) = fr.file_page_range();
                                    let lease =
                                        peer.register_writable(mm_peer_id, sp, fp_start, fp_end)?;
                                    path_c_leases.push((region_base, lease));
                                }
                            }
                        } else if fr.backing.mmio_phys_range().is_none() {
                            // Fail closed if a concurrent sibling materialized a
                            // demand-paged RO shared file without pinned `SharedFilePages`
                            // so Path C never installs WRITABLE PTEs on untracked pages.
                            return Err(SyscallError::EBUSY);
                        }
                    } else if let Some(fr) = mm.file_regions.get(&region_base) {
                        if fr.has_writable_peer_lease() {
                            if let Some(ref sp) = fr.shared_pages {
                                downgraded_shared_files
                                    .try_reserve(1)
                                    .map_err(|_| SyscallError::ENOMEM)?;
                                downgraded_shared_files.push((
                                    region_base,
                                    Arc::clone(sp),
                                    fr.file_offset,
                                    entry.len(),
                                ));
                            }
                        }
                    }
                }
            }
            if !entry.is_unfaulted() || entry.is_prot_none() {
                all_unfaulted_real = false;
            }
            coverage = coverage.max(region_end);
        }
        if coverage < end {
            return Err(SyscallError::ENOMEM);
        }
        // If targeting PROT_NONE, all covered entries were verified PROT_NONE
        // above (no PTEs to update or display bits to rewrite).
        if is_target_prot_none {
            return Ok(0);
        }
        // Phase 2 fast path: when every covered real VMA is still UNFAULTED
        // (zero PTEs have ever been installed, e.g. right after virgin
        // PROT_NONE -> RW upgrade or fresh lazy mmap), update VMA protection
        // bits in-place with zero PT_LOCK, zero heap allocation, and zero TLB
        // shootdown.
        if all_unfaulted_real {
            for (_, entry) in mm.mmap_regions.range_mut(addr..end) {
                entry.rewrite_prot_bits(new_prot_flags);
            }
            for (region_base, lease) in path_c_leases.drain(..) {
                if let Some(fr) = mm.file_regions.get_mut(&region_base) {
                    let _ = fr.set_writable_peer_lease(Some(lease));
                }
            }
            for &(region_base, _, _, _) in &downgraded_shared_files {
                if let Some(fr) = mm.file_regions.get_mut(&region_base) {
                    let _ = fr.set_writable_peer_lease(None);
                }
            }
            appraisals.commit(&mut mm, addr, end, &retiring_ima_pins);
            writable_upgrade_guard.commit();
            return Ok(0);
        }
        for (_, entry) in mm.mmap_regions.range_mut(addr..end) {
            entry.set_pending_mprotect();
        }
        MprotectPteReservation {
            mm: Arc::clone(&mm_arc),
            start: addr,
            end,
            armed: true,
        }
    };

    // Pre-split any partial boundary 2 MiB huge pages OUTSIDE PT_LOCK so Path C
    // performs zero page-table allocations under PT_LOCK and only updates full
    // 2 MiB huge pages or 4 KiB leaves in place.
    split_partial_boundary_huge_pages(&process, &mm_arc, addr, len_aligned)?;

    // Reserve rollback storage fallibly BEFORE touching any PTE or PDE.
    let page_count = len_aligned / 0x1000;
    let mut previous_pte_flags = SmallPteRollback::try_with_capacity(page_count)?;
    let max_huge_count = len_aligned.div_ceil(mm::HUGE_PAGE_2M_SIZE) + 1;
    let mut previous_huge_flags: vec::Vec<(VirtAddr, PageTableFlags)> = vec::Vec::new();
    previous_huge_flags
        .try_reserve_exact(max_huge_count)
        .map_err(|_| SyscallError::ENOMEM)?;
    let mut previous_swap_ptes: vec::Vec<(VirtAddr, u64)> = vec::Vec::new();
    if crate::swap::has_active_swap() {
        previous_swap_ptes
            .try_reserve_exact(len_aligned / 0x1000)
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    // Disarm source uprobes only after all fallible Path C preparation succeeds,
    // immediately before mutating PTE permissions.
    if ((prot & PROT_EXEC) == 0 || (prot & PROT_WRITE) != 0)
        && crate::probes::has_armed_uprobe_in_range(tgid, mm_root_phys, addr, end)
    {
        crate::probes::try_cleanup_uprobes_for_range(tgid, mm_root_phys, addr, end, true)?;
    }

    // Bound each PT_LOCK (IF=0) hold in mprotect Path C to 2 MiB (512 pages)
    // and cond_resched() between chunks while `MprotectPteReservation` pins the VMA.
    let mut chunk_off = 0usize;
    let mut touched_any_pte = false;
    let mut had_huge_flush = false;
    while chunk_off < len_aligned {
        let chunk_start_va = addr + chunk_off;
        // Align chunk end to the next 2 MiB boundary so wholly-covered interior
        // 2 MiB huge pages never straddle a chunk boundary.
        let next_2m =
            (chunk_start_va & !(mm::HUGE_PAGE_2M_SIZE - 1)).saturating_add(mm::HUGE_PAGE_2M_SIZE);
        let chunk_end = (chunk_off + (next_2m - chunk_start_va)).min(len_aligned);
        let chunk_res: Result<(), SyscallError> = unsafe {
            with_current_manager(VirtAddr::new(0), |manager| -> Result<(), SyscallError> {
                use mm::page_table::UserLeafEntry;
                let mut offset = chunk_off;
                while offset < chunk_end {
                    let va_usize = addr + offset;
                    let vaddr = VirtAddr::new(va_usize as u64);
                    let remaining = chunk_end - offset;
                    if let Some(UserLeafEntry::Huge2M {
                        flags: current_flags,
                        ..
                    }) = manager.inspect_user_leaf(vaddr)
                    {
                        if (va_usize & (mm::HUGE_PAGE_2M_SIZE - 1)) == 0
                            && remaining >= mm::HUGE_PAGE_2M_SIZE
                        {
                            let new_flags = reconcile_cow_mprotect_flags(current_flags, flags);
                            if previous_huge_flags.len() >= previous_huge_flags.capacity() {
                                for &(rb_va, rb_raw) in previous_swap_ptes.iter().rev() {
                                    let _ = manager.write_raw_user_pte_no_flush(rb_va, rb_raw);
                                }
                                for &(rb_va, rb_flags) in previous_huge_flags.iter().rev() {
                                    let _ = manager
                                        .update_user_huge_2m_flags_no_flush(rb_va, |_| {
                                            Some(rb_flags)
                                        });
                                }
                                for &(rollback_page, rollback_flags) in
                                    previous_pte_flags.as_slice().iter().rev()
                                {
                                    let _ = manager.update_flags(rollback_page, rollback_flags);
                                }
                                mm::flush_current_as_all();
                                return Err(SyscallError::ENOMEM);
                            }
                            previous_huge_flags.push((vaddr, current_flags));
                            if manager
                                .update_user_huge_2m_flags_no_flush(vaddr, |_| Some(new_flags))
                                .is_err()
                            {
                                for &(rb_va, rb_raw) in previous_swap_ptes.iter().rev() {
                                    let _ = manager.write_raw_user_pte_no_flush(rb_va, rb_raw);
                                }
                                for &(rb_va, rb_flags) in previous_huge_flags.iter().rev() {
                                    let _ = manager
                                        .update_user_huge_2m_flags_no_flush(rb_va, |_| {
                                            Some(rb_flags)
                                        });
                                }
                                for &(rollback_page, rollback_flags) in
                                    previous_pte_flags.as_slice().iter().rev()
                                {
                                    let _ = manager.update_flags(rollback_page, rollback_flags);
                                }
                                mm::flush_current_as_all();
                                return Err(SyscallError::EFAULT);
                            }
                            touched_any_pte = true;
                            had_huge_flush = true;
                            offset += mm::HUGE_PAGE_2M_SIZE;
                            continue;
                        } else {
                            // Defensive fallback: boundary pre-split should have
                            // already split any partial 2 MiB huge page.
                            for &(rb_va, rb_raw) in previous_swap_ptes.iter().rev() {
                                let _ = manager.write_raw_user_pte_no_flush(rb_va, rb_raw);
                            }
                            for &(rb_va, rb_flags) in previous_huge_flags.iter().rev() {
                                let _ = manager
                                    .update_user_huge_2m_flags_no_flush(rb_va, |_| Some(rb_flags));
                            }
                            for &(rollback_page, rollback_flags) in
                                previous_pte_flags.as_slice().iter().rev()
                            {
                                let _ = manager.update_flags(rollback_page, rollback_flags);
                            }
                            mm::flush_current_as_all();
                            return Err(SyscallError::EAGAIN);
                        }
                    }

                    let page = Page::containing_address(vaddr);
                    let Some((_phys, current_flags)) = manager.translate_with_flags(vaddr) else {
                        if let Some(raw) = manager.read_raw_user_pte(vaddr) {
                            if mm::page_table::is_swap_pte(raw) {
                                if previous_swap_ptes.len() >= previous_swap_ptes.capacity() {
                                    for &(rb_va, rb_raw) in previous_swap_ptes.iter().rev() {
                                        let _ = manager.write_raw_user_pte_no_flush(rb_va, rb_raw);
                                    }
                                    for &(rb_va, rb_flags) in previous_huge_flags.iter().rev() {
                                        let _ = manager
                                            .update_user_huge_2m_flags_no_flush(rb_va, |_| {
                                                Some(rb_flags)
                                            });
                                    }
                                    for &(rollback_page, rollback_flags) in
                                        previous_pte_flags.as_slice().iter().rev()
                                    {
                                        let _ = manager.update_flags(rollback_page, rollback_flags);
                                    }
                                    mm::flush_current_as_range(
                                        VirtAddr::new(addr as u64),
                                        chunk_end,
                                    );
                                    return Err(SyscallError::ENOMEM);
                                }
                                let updated = mm::page_table::update_swap_pte_prot(
                                    raw,
                                    (prot & PROT_READ) != 0,
                                    (prot & PROT_WRITE) != 0,
                                    (prot & PROT_EXEC) != 0,
                                );
                                previous_swap_ptes.push((vaddr, raw));
                                let _ = manager.write_raw_user_pte_no_flush(vaddr, updated);
                            }
                        }
                        offset += 0x1000;
                        continue;
                    };
                    let new_flags = reconcile_cow_mprotect_flags(current_flags, flags);
                    match manager.update_user_page_flags_atomic_no_flush(page, new_flags) {
                        Ok(true) => {
                            previous_pte_flags.push((page, current_flags));
                            touched_any_pte = true;
                        }
                        Ok(false) => {}
                        Err(_) => {
                            for &(rb_va, rb_raw) in previous_swap_ptes.iter().rev() {
                                let _ = manager.write_raw_user_pte_no_flush(rb_va, rb_raw);
                            }
                            for &(rb_va, rb_flags) in previous_huge_flags.iter().rev() {
                                let _ = manager
                                    .update_user_huge_2m_flags_no_flush(rb_va, |_| Some(rb_flags));
                            }
                            for &(rollback_page, rollback_flags) in
                                previous_pte_flags.as_slice().iter().rev()
                            {
                                let _ = manager.update_user_page_flags_atomic_no_flush(
                                    rollback_page,
                                    rollback_flags,
                                );
                            }
                            mm::flush_current_as_range(VirtAddr::new(addr as u64), chunk_end);
                            return Err(SyscallError::EFAULT);
                        }
                    }
                    offset += 0x1000;
                }
                Ok(())
            })
        };
        chunk_res?;
        chunk_off = chunk_end;
        if chunk_off < len_aligned {
            crate::scheduler_hook::cond_resched();
        }
    }

    // 刷新 TLB（仅在至少修改了一个存在页表项时才刷新）
    if touched_any_pte || had_huge_flush {
        if had_huge_flush {
            let mask = mm::HUGE_PAGE_2M_SIZE - 1;
            let flush_start = addr & !mask;
            let flush_end = (addr + len_aligned + mask) & !mask;
            mm::flush_current_as_range(
                VirtAddr::new(flush_start as u64),
                flush_end.saturating_sub(flush_start),
            );
        } else {
            mm::flush_current_as_range(VirtAddr::new(addr as u64), len_aligned);
        }
    }

    // After the write-protect shootdown above completes, no CPU in this
    // address space can complete a new Ring-3 store through any downgraded
    // MAP_SHARED file VMA. Harvest any pending hardware DIRTY bits into
    // PAGE_CACHE before clearing the writable-peer lease on commit so peer
    // `msync` skips clean RamFS pages while still staging genuine writes.
    for (vma_base, sfp, file_offset, vma_len) in &downgraded_shared_files {
        sfp.harvest_dirty_ptes_for_root(
            mm_root_phys,
            *vma_base,
            *file_offset,
            *vma_base,
            vma_base.saturating_add(*vma_len),
            true,
        );
    }

    // Update mmap_regions protection display bits to match the
    // new PTE flags.  Path A/B already handled PROT_NONE transitions above;
    // this block updates the prot display bits (READ/WRITE/EXEC) for all
    // regions in [addr, end) so /proc/[pid]/maps shows accurate permissions.
    // For Path A/B regions this is a harmless no-op (bits already correct).
    //
    // Also propagate display-bit updates to CLONE_VM siblings
    // so their /proc/[pid]/maps shows consistent permissions. Collect
    // updated entries and sync after releasing the process lock.
    // Update display bits directly in shared MmState.
    // sync_vm_siblings_mprotect_flags is no longer needed — all CLONE_VM
    // siblings share the same MmState via Arc<Mutex<MmState>>.
    {
        let mut mm = mm_arc.lock();
        for (&_region_base, len_with_flags) in mm.mmap_regions.range_mut(addr..end) {
            debug_assert!(len_with_flags.is_pending_mprotect());
            len_with_flags.rewrite_prot_bits(new_prot_flags);
            len_with_flags.clear_pending_mprotect();
        }
        for (_, sr) in mm.shared_regions.range(addr..end) {
            sr.set_prot(prot);
        }
        for (region_base, lease) in path_c_leases.drain(..) {
            if let Some(fr) = mm.file_regions.get_mut(&region_base) {
                let _ = fr.set_writable_peer_lease(Some(lease));
            }
        }
        for &(region_base, _, _, _) in &downgraded_shared_files {
            if let Some(fr) = mm.file_regions.get_mut(&region_base) {
                let _ = fr.set_writable_peer_lease(None);
            }
        }
        appraisals.commit(&mut mm, addr, end, &retiring_ima_pins);
        writable_upgrade_guard.commit();
        pte_reservation.armed = false;
    }
    drop(downgraded_shared_files);

    Ok(0)
}

/// Page flags for frames this call materializes for a grown
/// anonymous tail.  Reconstructed from the committed per-region prot bits, so
/// the tail matches the rest of the VMA.  A freshly materialized page has
/// never been shared, so it is plain writable rather than COW — exactly what
/// `sys_mmap` would have produced for the same range.
#[inline]
pub(super) fn mremap_page_flags(
    committed_flags: usize,
) -> x86_64::structures::paging::PageTableFlags {
    use x86_64::structures::paging::PageTableFlags;

    let mut page_flags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
    if committed_flags & MMAP_REGION_FLAG_PROT_WRITE != 0 {
        page_flags |= PageTableFlags::WRITABLE;
    }
    if committed_flags & MMAP_REGION_FLAG_PROT_EXEC == 0 {
        page_flags |= PageTableFlags::NO_EXECUTE;
    }
    page_flags
}

/// Reconstruct a POSIX `prot` word from committed region flags
/// for the LSM destination hook.
#[inline]
pub(super) fn mmap_flags_to_prot(committed_flags: usize) -> u32 {
    let mut prot = 0u32;
    if committed_flags & MMAP_REGION_FLAG_PROT_READ != 0 {
        prot |= PROT_READ as u32;
    }
    if committed_flags & MMAP_REGION_FLAG_PROT_WRITE != 0 {
        prot |= PROT_WRITE as u32;
    }
    if committed_flags & MMAP_REGION_FLAG_PROT_EXEC != 0 {
        prot |= PROT_EXEC as u32;
    }
    prot
}

/// The prepared transaction for one `mremap` call.
///
/// Built entirely inside ONE `Process → MmState` critical section, so the
/// source VMA is claimed (`PENDING_UNMAP`) and the destination reserved
/// (`PENDING_MAP`) atomically with respect to every other mutator and to
/// `fork`'s snapshot.  Phase 2 then runs with both locks dropped.
pub(super) struct MremapTx {
    /// Source VMA base — the key the caller passed.
    pub(super) old_base: usize,
    /// Destination base; equal to `old_base` unless the VMA is relocated.
    pub(super) new_base: usize,
    pub(super) old_len: usize,
    pub(super) new_len: usize,
    /// Committed per-region flags captured from the source entry.
    pub(super) committed_flags: usize,
    /// The VMA is being relocated to `new_base`.
    pub(super) moved: bool,
    /// `MREMAP_DONTUNMAP`: source VMA at `old_base` remains mapped as an empty
    /// demand-zero private anonymous VMA (preserving any `userfaultfd` binding).
    pub(super) dontunmap: bool,
    /// Key of the temporary `PENDING_MAP` entry reserving the growth window
    /// (`old_base + old_len` for an in-place grow, `new_base` for a move).
    /// `0` when the operation only releases address space.
    pub(super) reserved_base: usize,
    pub(super) old_next_mmap_addr: usize,
    /// This call advanced `next_mmap_addr` and must restore it on rollback.
    pub(super) next_advanced: bool,
    /// Bytes charged to the process cgroup in Phase 1 (uncharged verbatim on
    /// Phase-2 rollback): `new_len - old_len` for grow, `old_len` for
    /// `MREMAP_DONTUNMAP`, `0` for equal/shrink move and `PROT_NONE`.
    pub(super) phase1_charged_bytes: u64,
    /// LEAD-MREMAP-MIGRATE-1: what this call added to
    /// `MmState::mremap_uncharged_reserve_bytes`; removed again by the commit or
    /// the rollback that replaces the reservation.
    pub(super) uncharged_reserve: usize,
}

/// Bound both passes, including a failed reservation's cleanup. A missing
/// subtree costs one probe regardless of how far the cursor advances.
const MREMAP_BATCH_PAGES: usize = 64;

#[derive(Default)]
struct MoveStats {
    #[cfg(feature = "syscall_test")]
    holds: usize,
    #[cfg(feature = "syscall_test")]
    max_pages: usize,
    #[cfg(feature = "syscall_test")]
    max_tsc: u64,
}

impl MoveStats {
    /// The batch consumes only the current span. In particular the sparse
    /// hint and leaf edits always use the same PT lock acquisition.
    fn batch<T>(
        &mut self,
        cur: usize,
        end: usize,
        allocating: bool,
        work: impl FnOnce(&mut mm::page_table::PageTableManager, mm::page_table::UserPtSpan, usize) -> T,
    ) -> (usize, T) {
        use mm::page_table::{with_current_manager_opt_sync, UserPtSpan};
        use x86_64::VirtAddr;
        // SAFETY: Phase 1 pins disjoint, transient source and destination
        // VMAs. Only the reservation pass may populate lower-half PML4 entries.
        unsafe {
            with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
                #[cfg(feature = "syscall_test")]
                let start = crate::time::read_tsc();
                let (span, limit) = manager.user_pt_span(cur, end);
                let next = if span == UserPtSpan::Table {
                    limit.min(cur + MREMAP_BATCH_PAGES * 4096)
                } else {
                    limit
                };
                let result = work(manager, span, next);
                #[cfg(feature = "syscall_test")]
                {
                    self.holds += 1;
                    if span == UserPtSpan::Table {
                        self.max_pages = self.max_pages.max((next - cur) / 4096);
                    }
                    self.max_tsc = self
                        .max_tsc
                        .max(crate::time::read_tsc().wrapping_sub(start));
                }
                ((next, result), allocating && span == UserPtSpan::Table)
            })
        }
    }
}

/// Reserve the destination without aliasing a single source frame. A COW
/// fault is still free to replace a source between batches. Fallible work
/// stops here, before any source PTE is changed. On error the returned
/// prefix includes skipped holes but excludes the conflicting slot.
fn reserve_mremap_move(
    tx: &MremapTx,
    len: usize,
    tables: &mut StagedTables<'_>,
    stats: &mut MoveStats,
) -> Result<(), (SyscallError, usize)> {
    use mm::page_table::{MapError, UserPtSpan};
    use x86_64::VirtAddr;

    let lazy = tx.committed_flags & MMAP_REGION_FLAG_LAZY_ANON != 0;
    let mut cur = tx.old_base;
    let end = cur + len;
    while cur < end {
        let (next, result) = stats.batch(cur, end, true, |manager, span, next| {
            if span == UserPtSpan::Skip && lazy {
                return Ok(());
            }
            if span != UserPtSpan::Table {
                return Err((SyscallError::EFAULT, cur - tx.old_base));
            }
            for va in (cur..next).step_by(4096) {
                let offset = va - tx.old_base;
                let src = VirtAddr::new(va as u64);
                let dst = VirtAddr::new((tx.new_base + offset) as u64);
                // SAFETY: both VMAs are exclusively claimed and the staged
                // allocator cannot allocate or reclaim under the PT lock.
                unsafe { manager.reserve_user_move_no_flush(src, dst, lazy, tables) }.map_err(
                    |e| {
                        (
                            match e {
                                MapError::FrameAllocationFailed => SyscallError::ENOMEM,
                                _ => SyscallError::EFAULT,
                            },
                            offset,
                        )
                    },
                )?;
            }
            Ok(())
        });
        result?;
        cur = next;
        crate::scheduler_hook::cond_resched();
    }
    Ok(())
}

/// Walk the reserved slots. During commit the pending VMAs exclude fork,
/// swap-out, demand insertion and structural changes. COW may change the
/// frame, so transfer the live leaf, never a cached translation. A rollback
/// only clears reservations and cannot release source frame or swap refs.
fn finish_mremap_move(
    tx: &MremapTx,
    len: usize,
    commit: bool,
    pruned: &mut vec::Vec<x86_64::structures::paging::PhysFrame>,
    stats: &mut MoveStats,
) {
    use mm::page_table::UserPtSpan;
    use x86_64::VirtAddr;

    let writable = tx.committed_flags & MMAP_REGION_FLAG_PROT_WRITE != 0;
    // Walk the side we empty. A discarded lazy source can have entire
    // empty PTs left by MADV_DONTNEED, with no corresponding destination PT.
    let base = if commit { tx.old_base } else { tx.new_base };
    let mut cur = base;
    let end = base + len;
    while cur < end {
        let (next, ()) = stats.batch(cur, end, false, |manager, span, next| {
            if span != UserPtSpan::Table {
                return;
            }
            let mut changed = false;
            for va in (cur..next).step_by(4096) {
                let dst = VirtAddr::new((tx.new_base + (va - base)) as u64);
                // SAFETY: same transaction and a fresh AS lock acquisition.
                // A marker pins its table even when a neighbour is unmapped.
                changed |= unsafe {
                    if commit {
                        manager.commit_user_move_no_flush(VirtAddr::new(va as u64), dst, writable)
                    } else {
                        manager.cancel_user_move_no_flush(dst)
                    }
                };
            }
            if commit || changed {
                let addr = VirtAddr::new(cur as u64);
                // One PT span retires at most one PT and one PD. Do not
                // allocate inside the lock even if our sizing hint went stale.
                // SAFETY: each detached table stays on the settlement list
                // until after the shootdown and removal from the PT ledger.
                let collapsed = pruned.capacity() - pruned.len() >= 2
                    && unsafe {
                        manager.prune_empty_tables_in_range_no_flush(addr, next - cur, pruned)
                    };
                if collapsed {
                    mm::flush_current_as_all();
                } else if commit && changed {
                    mm::flush_current_as_range(addr, next - cur);
                }
            }
        });
        cur = next;
        if cur < end {
            crate::scheduler_hook::cond_resched();
        }
    }
}

/// The discarded tail has no aliases from the relocation. All fallible
/// work (including huge splits) has completed. The pending VMA claims stay
/// live while this loop drops the PT lock and yields between batches.
fn remove_mremap_tail(
    stage: &mut MremapHoldStage,
    frame_alloc: &mut RecordingFrameAllocator,
    start: usize,
    len: usize,
) -> usize {
    use mm::page_table::{with_current_manager_opt_sync, UserPtSpan};
    use x86_64::VirtAddr;

    let end = start + len;
    let mut cur = start;
    let mut count = 0;
    while cur < end {
        let mut single = None;
        // SAFETY: source removal was reserved in Phase 1. The sparse probe,
        // leaf mutation and invalidation are under one address-space lock.
        let next = unsafe {
            with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
                let (span, mut next) = manager.user_pt_span(cur, end);
                if span == UserPtSpan::Table {
                    let addr = VirtAddr::new(cur as u64);
                    let batch = &mut stage.frames_to_free;
                    // A failed best-effort reservation still permits progress:
                    // carry just one frame on the stack, without allocating.
                    let capacity = batch.capacity();
                    next = next.min(cur + capacity.max(1) * 4096);
                    manager.unmap_user_range_no_flush(addr, next - cur, |_, frame| {
                        if capacity == 0 {
                            single = Some(frame);
                        } else {
                            batch.push(frame);
                        }
                    });
                    if manager.prune_empty_tables_in_range_no_flush(
                        addr,
                        next - cur,
                        &mut stage.reclaimed,
                    ) {
                        mm::flush_current_as_all();
                    } else if single.is_some() || !batch.is_empty() {
                        mm::flush_current_as_range(addr, next - cur);
                    }
                }
                (next, false)
            })
        };
        // ASTRA-1: shootdown must complete before even the refcount drop.
        for frame in stage.frames_to_free.drain(..).chain(single) {
            count += 1;
            if PAGE_REF_COUNT
                .release(frame.start_address().as_u64() as usize)
                .should_free_unmapped()
            {
                frame_alloc.deallocate_frame(frame);
            }
        }
        cur = next;
        if cur < end {
            crate::scheduler_hook::cond_resched();
        }
    }
    count
}

/// The most page tables `map_page` can create for `[dst, dst +
/// len)`: one PT per 2 MiB region, one PD per 1 GiB region and one PDPT per
/// 512 GiB region it touches. A nonempty reservation pins its ancestor
/// tables across batches, so each can be allocated at most once.
pub(super) fn relocation_table_bound(dst: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let last = dst + (len - 1);
    let spans = |shift: u32| (last >> shift) - (dst >> shift) + 1;
    spans(21) + spans(30) + spans(39)
}

/// A source PT intersects at most two destination PTs, each needing
/// at most three new ancestor frames. Preserve the tighter geometric
/// bound for dense moves and the sparse bound for unpopulated ranges.
fn sparse_relocation_table_bound(dst: usize, len: usize, source_tables: usize) -> usize {
    relocation_table_bound(dst, len).min(6 * source_tables)
}

/// Maximum frames held for one shrink batch, released after shootdown
/// and outside the PT lock.
pub(super) const MREMAP_FREE_RESERVE: usize = 512;

/// Storage shared by all batches of a single mremap transaction.
pub(super) struct MremapHoldStage {
    /// Retained through Drop so detached tables lose their ledger entries
    /// before their physical addresses can be reused. Drop runs outside PT_LOCK.
    pub(super) process: crate::process::ProcessArc,
    /// Page-table frames for a relocation, bounded by the active subtrees.
    pub(super) tables: vec::Vec<Option<x86_64::structures::paging::PhysFrame>>,
    /// A shrink's frames to free after the flush (capped).
    pub(super) frames_to_free: vec::Vec<x86_64::structures::paging::PhysFrame>,
    /// Tables the source removal prunes.
    pub(super) reclaimed: vec::Vec<x86_64::structures::paging::PhysFrame>,
}

impl MremapHoldStage {
    /// Give back the staged tables the hold did not take. They were never
    /// linked, so they need no flush. Returns how many.
    pub(super) fn return_unused(&mut self) -> usize {
        let mut allocator = mm::memory::FrameAllocator::new();
        let mut returned = 0;
        for frame in self.tables.drain(..).flatten() {
            allocator.deallocate_frame(frame);
            returned += 1;
        }
        returned
    }
}

impl Drop for MremapHoldStage {
    fn drop(&mut self) {
        // Ordinarily these lists are drained/transferred by step 2. Cover a
        // future early exit too: leaves may not yet have had their final flush,
        // and a detached table may still be named in the address-space ledger.
        if !self.frames_to_free.is_empty() || !self.reclaimed.is_empty() {
            mm::flush_current_as_all();
            if !self.reclaimed.is_empty() {
                let proc = self.process.lock();
                let mut space = proc.mm.lock();
                if space.pt_ledger_authoritative {
                    let bytes = space.reclaim_pt_charges(
                        self.reclaimed.iter().map(|f| f.start_address().as_u64()),
                    );
                    space.pt_charged_bytes = space.pt_charged_bytes.saturating_sub(bytes);
                    cgroup::uncharge_memory(proc.cgroup_id, bytes);
                }
            }
            let mut allocator = mm::memory::FrameAllocator::new();
            for frame in self.frames_to_free.drain(..) {
                if PAGE_REF_COUNT
                    .release(frame.start_address().as_u64() as usize)
                    .should_free_unmapped()
                {
                    allocator.deallocate_frame(frame);
                }
            }
            for frame in self.reclaimed.drain(..) {
                allocator.deallocate_frame(frame);
            }
        }
        self.return_unused();
    }
}

/// Stage the mremap hold. A relocation of `[dst, dst + len)`
/// takes every page table the move can need (with the allocator's OOM
/// handling), their record slots and its prune lists here, so no batch
/// allocates under the page-table lock. It never frees a moved frame
/// (LEAD-MREMAP-RELOC-UAF-1), so it needs no free list. An in-place shrink
/// keeps its best-effort lists.
pub(super) fn stage_mremap_hold(
    process: &crate::process::ProcessArc,
    frame_alloc: &mut RecordingFrameAllocator,
    carried: &mut vec::Vec<x86_64::structures::paging::PhysFrame>,
    relocation: Option<(usize, usize)>,
    removed_len: usize,
    tail_pages: usize,
    source_tables: usize,
) -> Result<MremapHoldStage, SyscallError> {
    let removed_pages = removed_len / 0x1000;
    // Each active source PT can retire one PT and one PD. A stale
    // underestimate of destination tables makes installation roll back.
    let prune_bound = populate_prune_reserve(removed_pages).min(2 * source_tables);
    let mut stage = MremapHoldStage {
        process: Arc::clone(process),
        tables: vec::Vec::new(),
        frames_to_free: vec::Vec::new(),
        reclaimed: vec::Vec::new(),
    };
    let Some((dst, len)) = relocation else {
        if removed_len != 0 {
            let _ = stage
                .frames_to_free
                .try_reserve_exact(removed_pages.min(MREMAP_FREE_RESERVE));
            let _ = stage.reclaimed.try_reserve_exact(prune_bound);
        }
        return Ok(stage);
    };
    if process.lock().pending_kill.load(AtomicOrdering::Acquire) {
        return Err(SyscallError::EINTR);
    }
    let bound = sparse_relocation_table_bound(dst, len, source_tables);
    // RES-2 decision 2b: an impossible request never wakes the OOM killer.
    if !has_enough_free_pages_after_slab_reclaim(bound) {
        return Err(SyscallError::ENOMEM);
    }
    // The install rollback prunes the destination and the tail rollback after
    // it the tail, into the same carried list: reserve both, as `try_reserve`
    // counts from the current length.
    let carry = populate_prune_reserve(len / 0x1000).min(4 * source_tables)
        + populate_prune_reserve(tail_pages);
    // Reserve batch free-list capacity when a `MREMAP_FIXED` relocation also
    // shrinks (`removed_len > len`) so truncated tail frames are flushed and
    // released in bounded batches outside the PT lock.
    let shrunk_tail_pages = removed_len.saturating_sub(len) / 0x1000;
    if shrunk_tail_pages > 0
        && stage
            .frames_to_free
            .try_reserve_exact(shrunk_tail_pages.min(MREMAP_FREE_RESERVE))
            .is_err()
    {
        return Err(SyscallError::ENOMEM);
    }
    // The last batch may need only one slot. Keep one spare so the
    // two-slot preflight still permits that final prune.
    if stage.tables.try_reserve_exact(bound).is_err()
        || stage.reclaimed.try_reserve_exact(prune_bound + 1).is_err()
        || carried.try_reserve(carry + 1).is_err()
        || frame_alloc.pt_frames.try_reserve(bound).is_err()
    {
        return Err(SyscallError::ENOMEM);
    }
    for _ in 0..bound {
        let frame = frame_alloc
            .inner
            .allocate_frame()
            .ok_or(SyscallError::ENOMEM)?;
        stage.tables.push(Some(frame));
    }
    Ok(stage)
}

/// Resize (grow, shrink, or relocate with `MREMAP_MAYMOVE`/`MREMAP_FIXED`) a
/// `MAP_SHARED` file-backed VMA (`SharedFilePages`), supporting e.g.
/// `libwayland-server`'s `wl_shm_pool.resize()` over `memfd`/tmpfs/Ext3 shared buffers.
fn sys_mremap_shared_file(
    process: &ProcessArc,
    old_base: usize,
    old_len: usize,
    new_len: usize,
    flags: i32,
    fixed_new_base: Option<usize>,
) -> Result<usize, SyscallError> {
    if (flags & MREMAP_DONTUNMAP) != 0 {
        return Err(SyscallError::EINVAL);
    }
    use x86_64::structures::paging::PhysFrame;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SharedFileMremapMode {
        Relocate,
        ShrinkInPlace,
        GrowInPlace,
    }

    let range_is_free = |mm: &crate::process::MmState,
                         base: usize,
                         end: usize|
     -> Result<bool, SyscallError> {
        if base < crate::usercopy::MMAP_MIN_ADDR || end > MMAP_USER_SPACE_MAX {
            return Ok(false);
        }
        let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
        if base < win_end && end > win_start {
            return Ok(false);
        }
        if mm.brk_grow_resv_lo < mm.brk_grow_resv_hi
            && base < mm.brk_grow_resv_hi
            && end > mm.brk_grow_resv_lo
        {
            return Ok(false);
        }
        if mm.has_elf_segment_overlap(base, end) {
            return Ok(false);
        }
        if mm
            .has_vma_overlap_checked(base, end)
            .map_err(|()| SyscallError::EFAULT)?
        {
            return Ok(false);
        }
        if mm::page_table::first_occupied_user_page(base as u64, end.saturating_sub(base) as u64)
            .is_some()
        {
            return Ok(false);
        }
        Ok(true)
    };

    // Phase 1: Validate and claim source (+ reserve destination) under Process -> MmLock.
    let (
        mm_arc,
        tgid,
        mm_root_phys,
        mode,
        new_base,
        reserved_base,
        committed_flags,
        old_next_mmap_addr,
        next_advanced,
        backing,
        file_offset,
        old_sfp,
        mm_peer_id,
        old_peer_state,
    ) = {
        let proc = process.lock();
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mm_arc = Arc::clone(&proc.mm);
        let mm_arc_out = Arc::clone(&mm_arc);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress || mm.swap_out_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        let old_end = old_base.checked_add(old_len).ok_or(SyscallError::EINVAL)?;
        if mm.is_range_sealed(old_base, old_end) {
            return Err(SyscallError::EPERM);
        }
        if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, old_base, old_end) {
            return Err(SyscallError::EBUSY);
        }
        let entry = *mm.mmap_regions.get(&old_base).ok_or(SyscallError::EINVAL)?;
        if entry.has_transient() {
            return Err(SyscallError::EBUSY);
        }
        if !entry.is_shared() || !entry.is_file() || entry.is_prot_none() || entry.is_mlocked() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        if entry.len() != old_len {
            return Err(SyscallError::EINVAL);
        }
        let Some(fr) = mm.file_regions.get(&old_base) else {
            return Err(SyscallError::EOPNOTSUPP);
        };
        let Some(old_sfp_ref) = fr.shared_pages.as_ref() else {
            return Err(SyscallError::EOPNOTSUPP);
        };
        if !fr.shared || fr.backing.mmio_phys_range().is_some() {
            return Err(SyscallError::EOPNOTSUPP);
        }
        fr.file_offset
            .checked_add(new_len as u64)
            .filter(|&end_off| end_off <= i64::MAX as u64)
            .ok_or(SyscallError::EINVAL)?;

        let committed_flags = entry.flags();
        let ctx = lsm_process_ctx_from(&proc)?;
        if lsm::hook_memory_munmap(&ctx, old_base as u64, old_len as u64).is_err() {
            return Err(SyscallError::EPERM);
        }
        if fixed_new_base.is_none() && new_len == old_len {
            return Ok(old_base);
        }

        let old_next_mmap_addr = mm.next_mmap_addr;
        let (mode, new_base, reserved_base, reserved_len) = if let Some(target_base) =
            fixed_new_base
        {
            let target_end = target_base
                .checked_add(new_len)
                .ok_or(SyscallError::EFAULT)?;
            if mm.is_range_sealed(target_base, target_end) {
                return Err(SyscallError::EPERM);
            }
            if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, target_base, target_end) {
                return Err(SyscallError::EBUSY);
            }
            if !range_is_free(&mm, target_base, target_end)? {
                return Err(SyscallError::ENOMEM);
            }
            (
                SharedFileMremapMode::Relocate,
                target_base,
                target_base,
                new_len,
            )
        } else if new_len < old_len {
            (
                SharedFileMremapMode::ShrinkInPlace,
                old_base,
                0usize,
                0usize,
            )
        } else if (flags & MREMAP_MAYMOVE) != 0 {
            let base = auto_mmap_base(&mm, new_len)?;
            let end = base.checked_add(new_len).ok_or(SyscallError::EFAULT)?;
            if !range_is_free(&mm, base, end)? {
                return Err(SyscallError::ENOMEM);
            }
            (SharedFileMremapMode::Relocate, base, base, new_len)
        } else {
            let tail_len = new_len - old_len;
            let tail_end = old_end.checked_add(tail_len).ok_or(SyscallError::EFAULT)?;
            if !range_is_free(&mm, old_end, tail_end)? {
                return Err(SyscallError::ENOMEM);
            }
            (
                SharedFileMremapMode::GrowInPlace,
                old_base,
                old_end,
                tail_len,
            )
        };

        let new_end = new_base.checked_add(new_len).ok_or(SyscallError::EFAULT)?;
        if new_len > old_len || mode == SharedFileMremapMode::Relocate {
            if new_len > old_len && !may_expand_as(&proc, &mm, (new_len - old_len) as u64, 0) {
                return Err(SyscallError::ENOMEM);
            }
            check_mmap_wx_policy(
                user_strict_wxorx(),
                u64::from(mm.mdwe_flags),
                mmap_flags_to_prot(committed_flags) as i32,
                false,
            )?;
            if lsm::hook_memory_mmap(
                &ctx,
                new_base as u64,
                new_len as u64,
                mmap_flags_to_prot(committed_flags),
                MAP_SHARED as u32,
            )
            .is_err()
            {
                return Err(SyscallError::EPERM);
            }
            if mm.mmap_regions.len().saturating_add(1) >= runtime_max_map_count() {
                return Err(SyscallError::ENOMEM);
            }
        }

        let backing = Arc::clone(&fr.backing);
        let file_offset = fr.file_offset;
        let old_sfp = Arc::clone(old_sfp_ref);
        let mm_peer_id = mm.peer_mm_id();
        let old_peer_state = fr.peer_state.as_ref().map(Arc::clone);
        if old_sfp.fault_on_access {
            mm.reserve_shared_fault_pt(Some((new_base, new_len)))
                .map_err(|_| SyscallError::ENOMEM)?;
        }

        // Pre-reserve file_regions + VMA metadata capacity before mutating
        // maps so Phase-3 commit cannot fail or drop `replacement_fr`.
        mm.file_regions
            .try_reserve(1)
            .map_err(|_| SyscallError::ENOMEM)?;
        mm.reserve_madv_flags_for_mremap(old_base, old_len, false)?;
        if mode == SharedFileMremapMode::Relocate {
            let _ = mm.prepare_relocate_mbind_policies(old_base, old_len, new_base, new_len)?;
        }

        if reserved_len > 0 {
            if mm
                .mmap_regions
                .try_insert(
                    reserved_base,
                    MmapEntry::from_len_flags(
                        reserved_len,
                        MMAP_REGION_FLAG_PENDING_MAP
                            | MMAP_REGION_FLAG_SHARED
                            | MMAP_REGION_FLAG_FILE,
                    ),
                )
                .is_err()
            {
                return Err(SyscallError::ENOMEM);
            }
        }
        if mm
            .mmap_regions
            .try_insert(
                old_base,
                MmapEntry::from_len_flags(old_len, committed_flags).with_pending_unmap(),
            )
            .is_err()
        {
            if reserved_len > 0 {
                mm.mmap_regions.remove(&reserved_base);
            }
            return Err(SyscallError::ENOMEM);
        }

        let mut next_advanced = false;
        if fixed_new_base.is_none()
            && (mode == SharedFileMremapMode::Relocate
                || (mode == SharedFileMremapMode::GrowInPlace && mm.next_mmap_addr < new_end))
        {
            mm.next_mmap_addr = new_end;
            next_advanced = mm.next_mmap_addr != old_next_mmap_addr;
        }

        (
            mm_arc_out,
            tgid,
            mm_root_phys,
            mode,
            new_base,
            reserved_base,
            committed_flags,
            old_next_mmap_addr,
            next_advanced,
            backing,
            file_offset,
            old_sfp,
            mm_peer_id,
            old_peer_state,
        )
    };

    let rollback_phase1 = |mut rollback_tables: vec::Vec<PhysFrame>, rollback_survivors: usize| {
        {
            let proc = process.lock();
            let mut mm = mm_arc.lock();
            if reserved_base != 0 {
                mm.mmap_regions.remove(&reserved_base);
            }
            let _ = mm.mmap_regions.try_insert(
                old_base,
                MmapEntry::from_len_flags(old_len, committed_flags),
            );
            if next_advanced && mm.next_mmap_addr == new_base.saturating_add(new_len) {
                mm.next_mmap_addr = old_next_mmap_addr;
            }
            let (debit, charge) = mm.settle_failed_populate(&rollback_tables, rollback_survivors);
            if debit > 0 {
                cgroup::uncharge_memory(proc.cgroup_id, debit);
            }
            if charge > 0 {
                cgroup::charge_memory_forced(proc.cgroup_id, charge);
            }
        }
        let mut fa = mm::memory::FrameAllocator::new();
        for f in rollback_tables.drain(..) {
            fa.deallocate_frame(f);
        }
    };

    // Phase 2: Perform blocking VFS/page-cache population and PT updates outside locks.
    let new_eof = match backing.file_size() {
        Ok(sz) => sz,
        Err(err) => {
            rollback_phase1(vec::Vec::new(), 0);
            return Err(err);
        }
    };
    let page_flags = mremap_page_flags(committed_flags);

    let new_fp_start = file_offset / 0x1000;
    let new_fp_end = new_fp_start.saturating_add((new_len / 0x1000) as u64);
    let register_mremap_lease =
        |sfp: &crate::process::SharedFilePagesArc| -> Result<Option<Arc<()>>, SyscallError> {
            if page_flags.contains(PageTableFlags::WRITABLE) && sfp.is_writable() {
                if let Some(ref peer) = old_peer_state {
                    return peer
                        .register_writable(mm_peer_id, sfp, new_fp_start, new_fp_end)
                        .map(Some);
                }
            }
            Ok(None)
        };

    let (new_pt_frames, mut old_pt_frames, removed_old_leaves, new_sfp, new_peer_lease): (
        vec::Vec<PhysFrame>,
        vec::Vec<PhysFrame>,
        usize,
        crate::process::SharedFilePagesArc,
        Option<Arc<()>>,
    ) = match mode {
        SharedFileMremapMode::Relocate => {
            let (mut new_pt, new_sfp) = match populate_file_shared_pages_with_seed(
                new_base,
                new_len,
                page_flags,
                &backing,
                file_offset,
                new_eof,
                Some(&old_sfp),
            ) {
                Ok(res) => res,
                Err((err, rollback_tables, rollback_survivors)) => {
                    rollback_phase1(rollback_tables, rollback_survivors);
                    return Err(err);
                }
            };
            let new_lease = match register_mremap_lease(&new_sfp) {
                Ok(l) => l,
                Err(err) => {
                    let mut unmap_pt = unmap_vma_pt_range(new_base, new_len, true)
                        .map(|(_, t)| t)
                        .unwrap_or_default();
                    let survivors = crate::populate::count_unpruned(&mut new_pt, &mut unmap_pt);
                    drop(new_sfp);
                    rollback_phase1(unmap_pt, survivors);
                    return Err(err);
                }
            };
            crate::probes::cleanup_uprobes_for_range(
                tgid,
                mm_root_phys,
                old_base,
                old_base.saturating_add(old_len),
                true,
            );
            let (removed_leaves, old_pt) = unmap_vma_pt_range_with_sfp(
                old_base,
                old_len,
                true,
                Some((old_sfp.as_ref(), old_base, file_offset)),
            )
            .unwrap_or((0, vec::Vec::new()));
            (new_pt, old_pt, removed_leaves, new_sfp, new_lease)
        }
        SharedFileMremapMode::ShrinkInPlace => {
            let new_sfp = match old_sfp.try_clone_subrange(file_offset / 0x1000, new_len / 0x1000) {
                Ok(s) => s,
                Err(err) => {
                    rollback_phase1(vec::Vec::new(), 0);
                    return Err(err);
                }
            };
            let new_lease = match register_mremap_lease(&new_sfp) {
                Ok(l) => l,
                Err(err) => {
                    drop(new_sfp);
                    rollback_phase1(vec::Vec::new(), 0);
                    return Err(err);
                }
            };
            let tail_start = old_base + new_len;
            let tail_len = old_len - new_len;
            crate::probes::cleanup_uprobes_for_range(
                tgid,
                mm_root_phys,
                tail_start,
                tail_start.saturating_add(tail_len),
                true,
            );
            let (removed_leaves, old_pt) = unmap_vma_pt_range_with_sfp(
                tail_start,
                tail_len,
                true,
                Some((old_sfp.as_ref(), old_base, file_offset)),
            )
            .unwrap_or((0, vec::Vec::new()));
            (vec::Vec::new(), old_pt, removed_leaves, new_sfp, new_lease)
        }
        SharedFileMremapMode::GrowInPlace => {
            let tail_base = old_base + old_len;
            let tail_len = new_len - old_len;
            let tail_file_offset = file_offset.saturating_add(old_len as u64);
            let (mut new_pt, tail_sfp) = match populate_file_shared_pages_with_seed(
                tail_base,
                tail_len,
                page_flags,
                &backing,
                tail_file_offset,
                new_eof,
                Some(&old_sfp),
            ) {
                Ok(res) => res,
                Err((err, rollback_tables, rollback_survivors)) => {
                    rollback_phase1(rollback_tables, rollback_survivors);
                    return Err(err);
                }
            };
            let merged_sfp = match old_sfp.try_concat_subrange(
                file_offset / 0x1000,
                old_len / 0x1000,
                &tail_sfp,
            ) {
                Ok(m) => m,
                Err(err) => {
                    let mut unmap_pt = unmap_vma_pt_range(tail_base, tail_len, true)
                        .map(|(_, t)| t)
                        .unwrap_or_default();
                    let survivors = crate::populate::count_unpruned(&mut new_pt, &mut unmap_pt);
                    drop(tail_sfp);
                    rollback_phase1(unmap_pt, survivors);
                    return Err(err);
                }
            };
            let new_lease = match register_mremap_lease(&merged_sfp) {
                Ok(l) => l,
                Err(err) => {
                    let mut unmap_pt = unmap_vma_pt_range(tail_base, tail_len, true)
                        .map(|(_, t)| t)
                        .unwrap_or_default();
                    let survivors = crate::populate::count_unpruned(&mut new_pt, &mut unmap_pt);
                    drop(merged_sfp);
                    drop(tail_sfp);
                    rollback_phase1(unmap_pt, survivors);
                    return Err(err);
                }
            };
            drop(tail_sfp);
            (new_pt, vec::Vec::new(), 0, merged_sfp, new_lease)
        }
    };

    drop(old_sfp);

    // Phase 3: Commit VMA + FileMmapRegion swap and settle PT ledger atomically.
    let new_pt_bytes = (new_pt_frames.len() as u64).saturating_mul(0x1000);
    let old_fr = {
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        let _ = mm.sample_hiwater_rss();
        mm.mmap_regions.remove_retaining_capacity(&old_base);
        if mode == SharedFileMremapMode::GrowInPlace && reserved_base != 0 {
            mm.mmap_regions.remove_retaining_capacity(&reserved_base);
        }
        let old_fr = mm.file_regions.remove_retaining_capacity(&old_base);
        let _ = mm.mmap_regions.try_insert(
            new_base,
            MmapEntry::from_len_flags(new_len, committed_flags),
        );
        let fault_on_access = new_sfp.fault_on_access;
        if fault_on_access && removed_old_leaves > 0 {
            mm.shared_fault_resident_pages = mm
                .shared_fault_resident_pages
                .saturating_sub(removed_old_leaves as u32);
        }
        let mut replacement_fr = crate::process::FileMmapRegion::new(
            backing,
            file_offset,
            new_len,
            true,
            new_eof,
            Some(new_sfp),
            fault_on_access,
        );
        replacement_fr.peer_state = old_peer_state;
        replacement_fr.ima_pin = old_fr.as_ref().and_then(|fr| fr.ima_pin.clone());
        let _ = replacement_fr.set_writable_peer_lease(new_peer_lease);
        let _ = mm.file_regions.try_insert(new_base, replacement_fr);
        match mode {
            SharedFileMremapMode::Relocate => {
                mm.clear_huge_policy_range(old_base, old_base.saturating_add(old_len));
                let _ = mm.relocate_madv_flags(old_base, old_len, new_base, new_len);
                let _ = mm.relocate_mbind_policies(old_base, old_len, new_base, new_len);
            }
            SharedFileMremapMode::ShrinkInPlace => {
                let tail_start = old_base.saturating_add(new_len);
                let tail_end = old_base.saturating_add(old_len);
                mm.clear_huge_policy_range(tail_start, tail_end);
                mm.clear_madv_flags_range(tail_start, tail_end);
                mm.clear_mbind_policies_range(tail_start, tail_end);
            }
            SharedFileMremapMode::GrowInPlace => {
                if !mm.madv_flags.is_empty() {
                    let tail_mask = mm.query_madv_flags(old_base.saturating_add(old_len - 1));
                    if tail_mask != 0 {
                        let _ = mm.update_madv_flags(
                            old_base.saturating_add(old_len),
                            old_base.saturating_add(new_len),
                            tail_mask,
                            0,
                        );
                    }
                }
                mm.extend_mbind_policy_tail(old_base, old_len, new_len);
            }
        }
        if new_pt_bytes > 0 {
            let ledgered = if mm
                .pt_charged_frames
                .try_reserve(new_pt_frames.len())
                .is_ok()
            {
                let mut all_fresh = true;
                for f in &new_pt_frames {
                    if mm
                        .pt_charged_frames
                        .try_insert(f.start_address().as_u64(), ())
                        .ok()
                        != Some(None)
                    {
                        all_fresh = false;
                    }
                }
                all_fresh
            } else {
                false
            };
            cgroup::charge_memory_forced(proc.cgroup_id, new_pt_bytes);
            mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_add(new_pt_bytes);
            if ledgered {
                if !mm.pt_ledger_authoritative {
                    mm.pt_ledger_authoritative = true;
                }
            } else {
                mm.pt_inherited_bytes = mm.pt_inherited_bytes.saturating_add(new_pt_bytes);
            }
        }
        if mm.pt_ledger_authoritative && !old_pt_frames.is_empty() {
            let pt_freed =
                mm.reclaim_pt_charges(old_pt_frames.iter().map(|f| f.start_address().as_u64()));
            if pt_freed > 0 {
                mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                cgroup::uncharge_memory(proc.cgroup_id, pt_freed);
            }
        }
        old_fr
    };

    // Free pruned PT frames and drop old `FileMmapRegion` strictly outside locks.
    {
        let mut fa = mm::memory::FrameAllocator::new();
        for f in old_pt_frames.drain(..) {
            fa.deallocate_frame(f);
        }
    }
    if let Some(ref fr) = old_fr {
        fr.stage_dirty_shared_pages();
    }
    drop(old_fr);

    Ok(new_base)
}

/// mremap(2) - remap a virtual memory address
///
/// Resizes and/or relocates a private anonymous (including `PROT_NONE`) or
/// `MAP_SHARED` file-backed VMA.
///
/// Supported flag combinations (matching Linux `mm/mremap.c`):
/// - `0`: in-place resize only.
/// - `MREMAP_MAYMOVE`: resize in place, or relocate to a kernel-chosen address.
/// - `MREMAP_MAYMOVE | MREMAP_FIXED`: relocate (grow, shrink, or equal-size) to
///   caller-chosen `new_addr`, evicting any existing VMAs in `[new_addr, new_addr + new_len)`.
/// - `MREMAP_MAYMOVE | MREMAP_DONTUNMAP` (optionally with `MREMAP_FIXED`):
///   move equal-size private anonymous pages to the destination while keeping
///   the source VMA mapped as an empty demand-zero private anonymous VMA
///   (preserving any `userfaultfd` registration on the source).
///
/// `new_addr` is read ONLY when `MREMAP_FIXED` is set (since C callers using
/// `MREMAP_MAYMOVE` alone invoke a varargs ABI that leaves arg5 undefined).
pub(super) fn sys_mremap(
    old_addr: u64,
    old_size: usize,
    new_size: usize,
    flags: i32,
    new_addr: u64,
) -> Result<usize, SyscallError> {
    use x86_64::structures::paging::PhysFrame;

    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1130); // sys_mremap entry
    }

    let old_base = old_addr as usize;

    // ---- Argument validation.  Nothing below reads or writes VMA,
    // page-table or cgroup state until every one of these has passed. ----
    if old_size == 0 || new_size == 0 {
        return Err(SyscallError::EINVAL);
    }
    if old_base & 0xfff != 0 {
        return Err(SyscallError::EINVAL);
    }
    if let Err(error) = validate_mremap_flags(flags) {
        #[cfg(feature = "kcov")]
        {
            coverage::trace_pc(1131); // sys_mremap unsupported flags
        }
        return Err(error);
    }

    let old_len = old_size.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let new_len = new_size.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let old_end = old_base
        .checked_add(old_len)
        .filter(|&end| end <= USER_SPACE_TOP)
        .ok_or(SyscallError::EINVAL)?;

    let is_fixed = (flags & MREMAP_FIXED) != 0;
    let is_dontunmap = (flags & MREMAP_DONTUNMAP) != 0;
    if is_dontunmap && old_len != new_len {
        return Err(SyscallError::EINVAL);
    }
    let fixed_new_base = if is_fixed {
        Some(validate_mremap_fixed_range(
            old_base, old_len, new_addr, new_len,
        )?)
    } else {
        None
    };

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    let _swap_inhibit = SwapOutInhibitGuard::acquire_and_wait(&process);

    // ---- Phase 0 (MREMAP_FIXED only): pre-validate source VMA, destination
    // security policies, resource limits, and metadata capacity BEFORE evicting
    // overlapping VMAs at `[fixed_base, fixed_end)`. This guarantees a failing
    // call (bad source, policy denial, RLIMIT_AS, max_map_count, or metadata
    // exhaustion) never destroys the caller's existing mapping at `new_addr`. ----
    let mut preallocated_fixed_uffd: Option<PreallocatedUffdTx> = None;
    if let Some(target_base) = fixed_new_base {
        let target_end = target_base
            .checked_add(new_len)
            .ok_or(SyscallError::EINVAL)?;
        {
            let proc = process.lock();
            let tgid = proc.tgid;
            let mm_root_phys = proc.memory_space as u64;
            let mut mm = proc.mm.lock();
            if mm.fork_in_progress || mm.swap_out_in_progress {
                return Err(SyscallError::EAGAIN);
            }
            if mm.is_range_sealed(old_base, old_end) || mm.is_range_sealed(target_base, target_end)
            {
                return Err(SyscallError::EPERM);
            }
            if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, old_base, old_end)
                || crate::probes::has_uprobe_xol_in_range(
                    tgid,
                    mm_root_phys,
                    target_base,
                    target_end,
                )
            {
                return Err(SyscallError::EBUSY);
            }
            let entry = *mm.mmap_regions.get(&old_base).ok_or(SyscallError::EINVAL)?;
            if entry.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if entry.len() != old_len {
                return Err(SyscallError::EINVAL);
            }
            if is_dontunmap && (entry.is_shared() || entry.is_file()) {
                return Err(SyscallError::EINVAL);
            }
            let is_shared_file = entry.is_shared() && entry.is_file();
            if is_shared_file {
                if entry.is_prot_none() || entry.is_mlocked() {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                let Some(fr) = mm.file_regions.get(&old_base) else {
                    return Err(SyscallError::EOPNOTSUPP);
                };
                if !fr.shared || fr.shared_pages.is_none() || fr.backing.mmio_phys_range().is_some()
                {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                fr.file_offset
                    .checked_add(new_len as u64)
                    .filter(|&end_off| end_off <= i64::MAX as u64)
                    .ok_or(SyscallError::EINVAL)?;
            } else if entry.is_shared() || entry.is_file() {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let committed_flags = entry.flags();
            let prot_none = committed_flags & MMAP_REGION_FLAG_PROT_NONE != 0;
            let ctx = lsm_process_ctx_from(&proc)?;
            if lsm::hook_memory_munmap(&ctx, old_base as u64, old_len as u64).is_err() {
                return Err(SyscallError::EPERM);
            }
            check_mmap_wx_policy(
                user_strict_wxorx(),
                u64::from(mm.mdwe_flags),
                mmap_flags_to_prot(committed_flags) as i32,
                !is_shared_file,
            )?;
            let mmap_lsm_flags = if is_shared_file {
                MAP_SHARED as u32
            } else {
                (MAP_PRIVATE | MAP_ANONYMOUS) as u32
            };
            if lsm::hook_memory_mmap(
                &ctx,
                target_base as u64,
                new_len as u64,
                mmap_flags_to_prot(committed_flags),
                mmap_lsm_flags,
            )
            .is_err()
            {
                return Err(SyscallError::EPERM);
            }

            // Compute evicted bytes & net VMA-slot delta from existing VMAs
            // overlapping `[target_base, target_end)` so RLIMIT_AS and
            // `max_map_count` are pre-checked without false rejects or
            // destructive eviction.
            let mut evicted_charged_bytes: u64 = 0;
            let mut evicted_total_bytes: u64 = 0;
            let mut removed_whole_vmas: usize = 0;
            let mut added_split_vmas: usize = 0;
            if let Some((&pb, &pe)) = mm.mmap_regions.range(..target_base).next_back() {
                let plen = mmap_region_len(pe);
                let pend = pb.checked_add(plen).ok_or(SyscallError::EFAULT)?;
                if plen > 0 && pend > target_base {
                    let ov_len = pend.min(target_end) - target_base;
                    evicted_total_bytes = evicted_total_bytes.saturating_add(ov_len as u64);
                    if !pe.is_prot_none() && !pe.is_shared() {
                        evicted_charged_bytes = evicted_charged_bytes.saturating_add(ov_len as u64);
                    }
                    if pend > target_end {
                        // A single VMA strictly straddling [target_base, target_end)
                        // splits into left + right surviving halves (+1 VMA).
                        added_split_vmas = added_split_vmas.saturating_add(1);
                    }
                }
            }
            for (&rb, &re) in mm.mmap_regions.range(target_base..target_end) {
                let rlen = mmap_region_len(re);
                let rend = rb.checked_add(rlen).ok_or(SyscallError::EFAULT)?;
                let ov_len = rend.min(target_end) - rb;
                evicted_total_bytes = evicted_total_bytes.saturating_add(ov_len as u64);
                if !re.is_prot_none() && !re.is_shared() {
                    evicted_charged_bytes = evicted_charged_bytes.saturating_add(ov_len as u64);
                }
                if rend <= target_end {
                    removed_whole_vmas = removed_whole_vmas.saturating_add(1);
                }
            }

            let as_delta = if is_dontunmap {
                old_len
            } else {
                new_len.saturating_sub(old_len)
            };
            if as_delta > 0 && !may_expand_as(&proc, &mm, as_delta as u64, evicted_total_bytes) {
                return Err(SyscallError::ENOMEM);
            }

            let projected_vmas = mm
                .mmap_regions
                .len()
                .saturating_sub(removed_whole_vmas)
                .saturating_add(added_split_vmas);
            if projected_vmas.saturating_add(1) >= runtime_max_map_count() {
                return Err(SyscallError::ENOMEM);
            }

            if is_shared_file {
                mm.file_regions
                    .try_reserve(1)
                    .map_err(|_| SyscallError::ENOMEM)?;
            } else if !prot_none {
                let is_lazy_grow = (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0;
                if is_dontunmap {
                    if !has_enough_free_pages_after_slab_reclaim(old_len / 0x1000) {
                        return Err(SyscallError::ENOMEM);
                    }
                    mm.reserve_shared_fault_pt(Some((old_base, old_len)))
                        .map_err(|_| SyscallError::ENOMEM)?;
                    if is_lazy_grow {
                        mm.reserve_shared_fault_pt(Some((target_base, new_len)))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                } else if is_lazy_grow {
                    let tail_pages = new_len.saturating_sub(old_len) / 0x1000;
                    if tail_pages > 0 && !has_enough_free_pages_after_slab_reclaim(tail_pages) {
                        return Err(SyscallError::ENOMEM);
                    }
                    mm.reserve_shared_fault_pt(Some((target_base, new_len)))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
                let phase1_charge_len = if is_dontunmap {
                    old_len as u64
                } else {
                    new_len.saturating_sub(old_len) as u64
                };
                if phase1_charge_len > evicted_charged_bytes {
                    let net_charge = phase1_charge_len - evicted_charged_bytes;
                    // Probe cgroup memory headroom before evicting destination
                    // VMAs; immediately release the probe charge.
                    cgroup::try_charge_memory(proc.cgroup_id, net_charge)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    cgroup::uncharge_memory(proc.cgroup_id, net_charge);
                }
            }
            mm.reserve_madv_flags_for_mremap(old_base, old_len, is_dontunmap)?;
            let _ = mm.prepare_relocate_mbind_policies(old_base, old_len, target_base, new_len)?;
        }
        // Prepare BOTH destination eviction AND source UFFD removal (when
        // `!is_dontunmap`) under ONE `UffdEvictGuard` BEFORE splitting or
        // evicting destination mappings so source UFFD admission refusal or
        // active `uffd_evict_inhibit` preserves the destination intact.
        let extra_src_uffd = if !is_dontunmap {
            Some((old_base, old_end))
        } else {
            None
        };
        preallocated_fixed_uffd = evict_map_fixed_overlaps_with_uffd(
            &process,
            pid,
            target_base,
            new_len,
            extra_src_uffd,
        )?;
    }

    // ---- Phase 1: validate, then claim the source and reserve the
    // destination under ONE Process → MmState critical section. ----
    let (
        tx_opt,
        mm_arc,
        tgid,
        mm_root_phys,
        mut mremap_uffd_woken,
        mut mremap_uffd_retired,
        _mremap_uffd_evict_guard,
    ) = {
        let mut proc = process.lock();
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mm_arc: Arc<crate::process::MmLock> = Arc::clone(&proc.mm);
        // A second handle for the post-Phase-1 lock-free window: `mm` below
        // borrows `mm_arc`, so this clone is what leaves the block.
        let mm_arc_out = Arc::clone(&mm_arc);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress || mm.swap_out_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        if mm.is_range_sealed(old_base, old_end) {
            return Err(SyscallError::EPERM);
        }
        if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, old_base, old_end) {
            return Err(SyscallError::EBUSY);
        }

        let entry = *mm.mmap_regions.get(&old_base).ok_or(SyscallError::EINVAL)?;

        if entry.has_transient() {
            // Another operation owns this VMA right now (mmap commit, munmap,
            // mprotect Path A/B).  Fail closed rather than race it.
            return Err(SyscallError::EBUSY);
        }
        if is_dontunmap && (entry.is_shared() || entry.is_file()) {
            return Err(SyscallError::EINVAL);
        }
        if entry.is_shared() && entry.is_file() {
            drop(mm);
            drop(proc);
            drop(preallocated_fixed_uffd);
            return sys_mremap_shared_file(
                &process,
                old_base,
                old_len,
                new_len,
                flags,
                fixed_new_base,
            );
        }
        if entry.is_shared() || entry.is_file() {
            // A shared-anonymous or private file-backed VMA carries side-table
            // metadata keyed by VMA base; fail closed until supported.
            #[cfg(feature = "kcov")]
            {
                coverage::trace_pc(1132); // sys_mremap shared/file VMA unsupported
            }
            return Err(SyscallError::EOPNOTSUPP);
        }
        if entry.len() != old_len {
            return Err(SyscallError::EINVAL);
        }

        let committed_flags = entry.flags();
        let prot_none = committed_flags & MMAP_REGION_FLAG_PROT_NONE != 0;

        // style: build the LSM subject from the held guard, never via a
        // pid-keyed lookup that would re-take this lock.
        let ctx = lsm_process_ctx_from(&proc)?;
        if lsm::hook_memory_munmap(&ctx, old_base as u64, old_len as u64).is_err() {
            return Err(SyscallError::EPERM);
        }

        // Is [base, end) free of every other VMA, the user-stack window, the
        // brk-grow reservation, and the user-space bounds?
        let range_is_free =
            |mm: &crate::process::MmState, base: usize, end: usize| -> Result<bool, SyscallError> {
                if base < crate::usercopy::MMAP_MIN_ADDR || end > MMAP_USER_SPACE_MAX {
                    return Ok(false);
                }
                let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
                if base < win_end && end > win_start {
                    return Ok(false);
                }
                if mm.brk_grow_resv_lo < mm.brk_grow_resv_hi
                    && base < mm.brk_grow_resv_hi
                    && end > mm.brk_grow_resv_lo
                {
                    return Ok(false);
                }
                if mm.has_elf_segment_overlap(base, end) {
                    return Ok(false);
                }
                if mm
                    .has_vma_overlap_checked(base, end)
                    .map_err(|()| SyscallError::EFAULT)?
                {
                    return Ok(false);
                }
                // + LEAD-MMAP-OWN-1: nor may it reach a
                // translation no VMA records: the identity map, the ELF image
                // or the heap (see sys_mmap).
                if mm::page_table::first_occupied_user_page(
                    base as u64,
                    end.saturating_sub(base) as u64,
                )
                .is_some()
                {
                    return Ok(false);
                }
                Ok(true)
            };

        let old_next_mmap_addr = mm.next_mmap_addr;

        let (result, prepared_mremap_uffd) = if !is_fixed && !is_dontunmap && new_len == old_len {
            // Resize to the current size in place: fully validated, nothing to change.
            (None, None)
        } else if !is_fixed && !is_dontunmap && new_len < old_len {
            // ---- In-place shrink: claim the source; Phase 2 removes the tail. ----
            let prepared_mremap_uffd = mm.try_prepare_remove_uffd_ranges(
                &[],
                &[(
                    old_base.saturating_add(new_len),
                    old_base.saturating_add(old_len),
                )],
            )?;
            mm.mmap_regions
                .try_insert(
                    old_base,
                    MmapEntry::from_len_flags(old_len, committed_flags).with_pending_unmap(),
                )
                .map_err(|_| SyscallError::ENOMEM)?;

            (
                Some(MremapTx {
                    old_base,
                    new_base: old_base,
                    old_len,
                    new_len,
                    committed_flags,
                    moved: false,
                    dontunmap: false,
                    reserved_base: 0,
                    old_next_mmap_addr,
                    next_advanced: false,
                    phase1_charged_bytes: 0,
                    // A shrink reserves nothing; the claimed source stays charged.
                    uncharged_reserve: 0,
                }),
                prepared_mremap_uffd,
            )
        } else {
            // ---- Grow, MREMAP_FIXED relocation (grow/equal/shrink), or MREMAP_DONTUNMAP ----
            let (new_base, reserved_base, reserved_len) = if let Some(target_base) = fixed_new_base
            {
                let target_end = target_base
                    .checked_add(new_len)
                    .ok_or(SyscallError::EFAULT)?;
                if mm.is_range_sealed(target_base, target_end) {
                    return Err(SyscallError::EPERM);
                }
                if crate::probes::has_uprobe_xol_in_range(
                    tgid,
                    mm_root_phys,
                    target_base,
                    target_end,
                ) {
                    return Err(SyscallError::EBUSY);
                }
                if !range_is_free(&mm, target_base, target_end)? {
                    return Err(SyscallError::ENOMEM);
                }
                (target_base, target_base, new_len)
            } else if is_dontunmap {
                let base = auto_mmap_base(&mm, new_len)?;
                let end = base.checked_add(new_len).ok_or(SyscallError::EFAULT)?;
                if !range_is_free(&mm, base, end)? {
                    return Err(SyscallError::ENOMEM);
                }
                (base, base, new_len)
            } else {
                let tail_len = new_len - old_len;
                let tail_end = old_end.checked_add(tail_len).ok_or(SyscallError::EFAULT)?;

                // The source entry ends exactly at `old_end`, so the half-open
                // overlap test below never reports the source against itself.
                let in_place = range_is_free(&mm, old_end, tail_end)?;
                match decide_mremap_placement(in_place, flags & MREMAP_MAYMOVE != 0) {
                    MremapPlacement::InPlace => (old_base, old_end, tail_len),
                    MremapPlacement::Refuse => {
                        // Cannot grow in place and the caller forbade relocation.
                        return Err(SyscallError::ENOMEM);
                    }
                    MremapPlacement::Relocate => {
                        // Auto-place via O(log N) VMA gap search like sys_mmap's hint-less arm.
                        let base = auto_mmap_base(&mm, new_len)?;
                        let end = base.checked_add(new_len).ok_or(SyscallError::EFAULT)?;
                        if !range_is_free(&mm, base, end)? {
                            return Err(SyscallError::ENOMEM);
                        }
                        (base, base, new_len)
                    }
                }
            };

            // Compute the final end address BEFORE any mutation: a `?` after
            // the reservation/charge/claim below would strand all three.
            let new_end = new_base.checked_add(new_len).ok_or(SyscallError::EFAULT)?;
            mm.reserve_madv_flags_for_mremap(old_base, old_len, is_dontunmap)?;
            if new_base != old_base {
                let _ = mm.prepare_relocate_mbind_policies(old_base, old_len, new_base, new_len)?;
            }

            // Refuse growing/relocating a pre-MDWE RWX VMA into fresh RWX pages once
            // `PR_SET_MDWE(PR_MDWE_REFUSE_EXEC_GAIN)` is latched.
            check_mmap_wx_policy(
                user_strict_wxorx(),
                u64::from(mm.mdwe_flags),
                mmap_flags_to_prot(committed_flags) as i32,
                true,
            )?;

            if lsm::hook_memory_mmap(
                &ctx,
                new_base as u64,
                new_len as u64,
                mmap_flags_to_prot(committed_flags),
                (MAP_PRIVATE | MAP_ANONYMOUS) as u32,
            )
            .is_err()
            {
                return Err(SyscallError::EPERM);
            }

            // Enforce RLIMIT_AS on net VMA growth (including MREMAP_DONTUNMAP,
            // which retains the source VMA and adds a second mapping of `old_len`).
            let as_delta = if is_dontunmap {
                old_len
            } else {
                new_len.saturating_sub(old_len)
            };
            if as_delta > 0 && !may_expand_as(&proc, &mm, as_delta as u64, 0) {
                return Err(SyscallError::ENOMEM);
            }

            // style bound: the transient peak is the live map plus the
            // destination reservation (and MREMAP_DONTUNMAP keeps both VMAs).
            if mm.mmap_regions.len().saturating_add(1) >= runtime_max_map_count() {
                return Err(SyscallError::ENOMEM);
            }

            let is_lazy_grow = (committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0;
            // Bytes to charge in Phase 1: growth tail for grow, full `old_len`
            // for `MREMAP_DONTUNMAP` (which leaves an extra demand-zero VMA at
            // `old_base`), and 0 for equal/shrink moves or `PROT_NONE`.
            let phase1_charge_len = if prot_none {
                0
            } else if is_dontunmap {
                old_len
            } else {
                new_len.saturating_sub(old_len)
            };

            // Precheck free RAM and reserve demand-fault PT ledger capacity for
            // lazy anonymous VMAs (including the surviving source VMA of
            // `MREMAP_DONTUNMAP`, which becomes/stays `LAZY_ANON`).
            if !prot_none {
                if is_dontunmap {
                    if !has_enough_free_pages_after_slab_reclaim(old_len / 0x1000) {
                        return Err(SyscallError::ENOMEM);
                    }
                    mm.reserve_shared_fault_pt(Some((old_base, old_len)))
                        .map_err(|_| SyscallError::ENOMEM)?;
                    if is_lazy_grow {
                        mm.reserve_shared_fault_pt(Some((new_base, new_len)))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                } else if is_lazy_grow {
                    let tail_pages = new_len.saturating_sub(old_len) / 0x1000;
                    if tail_pages > 0 && !has_enough_free_pages_after_slab_reclaim(tail_pages) {
                        return Err(SyscallError::ENOMEM);
                    }
                    mm.reserve_shared_fault_pt(Some((new_base, new_len)))
                        .map_err(|_| SyscallError::ENOMEM)?;
                }
            }

            let prepared_mremap_uffd =
                if preallocated_fixed_uffd.is_none() && new_base != old_base && !is_dontunmap {
                    mm.try_prepare_remove_uffd_ranges(&[], &[(old_base, old_end)])?
                } else {
                    None
                };

            // Reserve the destination window BEFORE claiming the source, so a
            // concurrent mmap cannot take it during Phase 2.  `reserved_base`
            // is always a new key here (a growth tail, or a relocation
            // destination), so this is the fallible insert.
            // Preserve LAZY_ANON on lazy reservations AND on `MREMAP_DONTUNMAP`
            // (which charges `old_len` in Phase 1 while only 1x physical frames
            // exist until the kept source is later faulted) so Phase-2 OOM /
            // `sample_hiwater_rss()` never double-count resident pages.
            let reserve_lazy = is_lazy_grow || (is_dontunmap && !prot_none);
            let reserve_flags = MMAP_REGION_FLAG_PENDING_MAP
                | if reserve_lazy {
                    MMAP_REGION_FLAG_LAZY_ANON
                } else {
                    0
                };
            if mm
                .mmap_regions
                .try_insert(
                    reserved_base,
                    MmapEntry::from_len_flags(reserved_len, reserve_flags),
                )
                .is_err()
            {
                return Err(SyscallError::ENOMEM);
            }
            if reserve_lazy {
                // Keep lazy PT cache exact while the temporary PENDING_MAP |
                // LAZY_ANON reservation is visible to concurrent CLONE_VM
                // siblings (and across any Phase-1 rollback under this lock).
                mm.invalidate_lazy_anon_cache();
            }

            // Charge the delta under the same lock, exactly like sys_mmap's
            // Phase-1 DATA charge.  A PROT_NONE reservation is never charged.
            if phase1_charge_len > 0
                && cgroup::try_charge_memory(proc.cgroup_id, phase1_charge_len as u64).is_err()
            {
                mm.mmap_regions.remove(&reserved_base);
                return Err(SyscallError::ENOMEM);
            }

            // Claim the source.  `old_base` is still present, so this is an
            // in-place replace that cannot allocate; the rollback is defensive.
            if mm
                .mmap_regions
                .try_insert(
                    old_base,
                    MmapEntry::from_len_flags(old_len, committed_flags).with_pending_unmap(),
                )
                .is_err()
            {
                mm.mmap_regions.remove(&reserved_base);
                if phase1_charge_len > 0 {
                    cgroup::uncharge_memory(proc.cgroup_id, phase1_charge_len as u64);
                }
                return Err(SyscallError::ENOMEM);
            }

            // LEAD-MREMAP-MIGRATE-1 FIX: the reservation and the claimed source
            // overstate what was just charged; compute_cgroup_charged_bytes
            // subtracts the difference until the commit or rollback.
            let uncharged_reserve =
                mremap_uncharged_reserve(reserved_len, phase1_charge_len, prot_none);
            mm.mremap_uncharged_reserve_bytes = mm
                .mremap_uncharged_reserve_bytes
                .saturating_add(uncharged_reserve as u64);
            if is_lazy_grow {
                mm.mremap_lazy_uncharged_reserve_bytes = mm
                    .mremap_lazy_uncharged_reserve_bytes
                    .saturating_add(uncharged_reserve as u64);
            }

            let moved = new_base != old_base;
            let mut next_advanced = false;
            // Keep the auto-placement cursor at the relocated end (so wrapped
            // placements resume without re-scanning) or at least past an in-place
            // grow's new end. Do not drag `next_mmap_addr` to an arbitrary
            // caller-chosen `MREMAP_FIXED` address.
            if !is_fixed && (moved || mm.next_mmap_addr < new_end) {
                mm.next_mmap_addr = new_end;
                next_advanced = mm.next_mmap_addr != old_next_mmap_addr;
            }

            (
                Some(MremapTx {
                    old_base,
                    new_base,
                    old_len,
                    new_len,
                    committed_flags,
                    moved,
                    dontunmap: is_dontunmap,
                    reserved_base,
                    old_next_mmap_addr,
                    next_advanced,
                    phase1_charged_bytes: phase1_charge_len as u64,
                    uncharged_reserve,
                }),
                prepared_mremap_uffd,
            )
        };
        let (mremap_uffd_woken, mremap_uffd_retired, mremap_uffd_evict_guard) =
            if let Some(pre) = preallocated_fixed_uffd.take() {
                (pre.woken, pre.retired, pre._evict_guard)
            } else {
                match prepared_mremap_uffd {
                    Some(prepared) => {
                        let (_, _, woken, retired, guard) =
                            mm.commit_prepared_uffd_removal(prepared, &mm_arc_out);
                        (woken, retired, guard)
                    }
                    None => (
                        mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                        mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                        crate::process::UffdEvictGuard::empty(),
                    ),
                }
            };
        drop(mm);
        (
            result,
            mm_arc_out,
            tgid,
            mm_root_phys,
            mremap_uffd_woken,
            mremap_uffd_retired,
            mremap_uffd_evict_guard,
        )
    }; // Process lock + MmState lock dropped here — Phase 1 complete

    let Some(tx) = tx_opt else {
        // Resize to the current size: validated, no state to change.
        return Ok(old_base);
    };

    let prot_none = tx.committed_flags & MMAP_REGION_FLAG_PROT_NONE != 0;

    // ---- Phase 2: page-table work with both locks dropped. ----
    //
    // The fresh growth tail is populated first, in bounded holds
    // (allocation and zeroing outside PT_LOCK, at most POPULATE_CHUNK_PAGES
    // pages per hold, a fatal signal aborts between chunks).  The tail lies
    // only in the reserved destination, so the source is untouched and a
    // failure undoes just the tail. Relocation install and removal of its
    // matching prefix run in ONE hold: between holds a sibling's COW fault on the
    // still-live source could split it from an already-installed destination
    // PTE. Stage page tables and lists before taking the lock. Neither
    // pass maps fresh data frames. Both skip absent subtrees. The unrelated
    // discarded tail, including a pure shrink or PROT_NONE reservation,
    // has no relocation aliases and is removed in separate bounded holds.
    //
    // Reserve nonpresent destination slots for the entire relocation before
    // moving any leaf. A failure cancels only our reservations. The source
    // retains every frame and swap reference until the infallible pass.
    //
    // A PROT_NONE reservation owns no frames, so growing it extends the VA
    // record only, exactly as sys_mmap's PROT_NONE arm creates no page tables.
    let is_lazy_anon = (tx.committed_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0;
    let tail_pages = if prot_none || is_lazy_anon {
        0
    } else {
        // GUARD: only a grow has a tail.  A shrink would underflow
        // `new_len - old_len` into a colossal page count.
        mremap_tail_len(tx.old_len, tx.new_len).map_or(0, |len| len / 0x1000)
    };
    let mut populator = EagerPopulator::new(
        "mremap",
        &process,
        tx.new_base + tx.old_len,
        tail_pages,
        mremap_page_flags(tx.committed_flags),
    );
    let phase2: Result<MremapPhase2, (SyscallError, FailedPopulate)> = match populator.populate() {
        Err(error) => Err((populate_errno(error), populator.into_failure(error))),
        Ok(()) => 'phase2: {
            let relocating = tx.moved && !prot_none;
            let copy_len = tx.old_len.min(tx.new_len);
            // The range step 2 removes: the whole source of a move (including
            // `MREMAP_FIXED` grow/equal/shrink and `MREMAP_DONTUNMAP`), or the
            // tail of an in-place shrink.
            let (removed_start, removed_len) = if tx.moved {
                (tx.old_base, tx.old_len)
            } else if tx.new_len < tx.old_len {
                (tx.old_base + tx.new_len, tx.old_len - tx.new_len)
            } else {
                (0, 0)
            };
            // If the source or shrunk tail contains any 2 MiB huge pages, split
            // them to 4 KiB PTEs before staging the mremap hold so relocation
            // and source unmapping both operate uniformly on 4 KiB leaves.
            let source_tables = match split_huge_pages_for_walk(
                &process,
                &mm_arc,
                removed_start,
                removed_len,
                None,
            ) {
                Ok(count) => count,
                Err(error) => {
                    populator.rollback_all();
                    let failed = populator.into_failure(crate::populate::PopulateError::NoMemory(
                        crate::populate::PopulateStage::MapPage,
                    ));
                    break 'phase2 Err((error, failed));
                }
            };
            if removed_len != 0 {
                // P1-2 / Round-5 P0-3: Restore original bytes and disarm any uprobes in the
                // moved or shrunk range BEFORE relocating/unmapping pages so
                // relocated pages never carry orphaned `0xCC` breakpoints.
                crate::probes::cleanup_uprobes_for_range(
                    tgid,
                    mm_root_phys,
                    removed_start,
                    removed_start.saturating_add(removed_len),
                    true,
                );
            }
            // The relocation's tables are recorded with the tail's, and any it
            // prunes are carried with them. R192-RES-2a: they, their record
            // slots and the prune lists are all taken before the hold.
            let (frame_alloc, carried) = populator.parts();
            let staged = stage_mremap_hold(
                &process,
                frame_alloc,
                carried,
                relocating.then_some((tx.new_base, copy_len)),
                removed_len,
                tail_pages,
                source_tables,
            );
            let mut stage = match staged {
                Ok(stage) => stage,
                Err(error) => {
                    #[cfg(feature = "syscall_test")]
                    if relocating && tx.old_len / 0x1000 >= POPULATE_REPORT_PAGES {
                        klog_always!(
                            "R192-RES-2a mremap relocation pages={} staged=0 used=0 returned=0 holds=0 max_pages=0 max_hold_tsc=0 cycles_per_ms=0 max_hold_us~=0 result={}",
                            tx.old_len / 0x1000,
                            if error == SyscallError::EINTR { "eintr" } else { "enomem" }
                        );
                    }
                    populator.rollback_all();
                    let cause = if error == SyscallError::EINTR {
                        crate::populate::PopulateError::Interrupted
                    } else {
                        crate::populate::PopulateError::NoMemory(
                            crate::populate::PopulateStage::MapPage,
                        )
                    };
                    let failed = populator.into_failure(cause);
                    break 'phase2 Err((error, failed));
                }
            };
            #[cfg(feature = "syscall_test")]
            let staged_tables = stage.tables.len();
            // Every table the hold takes is recorded here, so the growth of
            // this list counts the used ones independently of the returns.
            #[cfg(feature = "syscall_test")]
            let recorded_before = frame_alloc.pt_frames.len();
            let mut stats = MoveStats::default();
            let hold = if !relocating {
                Ok(())
            } else {
                let mut tables = StagedTables::new(&mut stage.tables, &mut frame_alloc.pt_frames);
                match reserve_mremap_move(&tx, copy_len, &mut tables, &mut stats) {
                    Ok(()) => {
                        finish_mremap_move(&tx, copy_len, true, &mut stage.reclaimed, &mut stats);
                        Ok(())
                    }
                    Err((error, prepared)) => {
                        finish_mremap_move(&tx, prepared, false, carried, &mut stats);
                        Err(error)
                    }
                }
            };
            // Unused staged tables go back now, outside the lock.
            let _returned = stage.return_unused();
            #[cfg(feature = "syscall_test")]
            if relocating && tx.old_len / 0x1000 >= POPULATE_REPORT_PAGES {
                let per_ms = crate::time::tsc_since_boot() / crate::time::get_ticks().max(1);
                klog_always!(
                    "R192-RES-2a mremap relocation pages={} staged={} used={} returned={} holds={} max_pages={} max_hold_tsc={} cycles_per_ms={} max_hold_us~={} result={}",
                    tx.old_len / 0x1000,
                    staged_tables,
                    frame_alloc.pt_frames.len() - recorded_before,
                    _returned,
                    stats.holds,
                    stats.max_pages,
                    stats.max_tsc,
                    per_ms,
                    stats.max_tsc.saturating_mul(1000) / per_ms.max(1),
                    match &hold {
                        Ok(_) => "ok",
                        Err(SyscallError::EFAULT) => "efault",
                        Err(_) => "enomem",
                    }
                );
            }
            match hold {
                Ok(()) => {
                    let moved_prefix = if relocating { copy_len } else { 0 };
                    let removed = remove_mremap_tail(
                        &mut stage,
                        frame_alloc,
                        removed_start + moved_prefix,
                        removed_len - moved_prefix,
                    );
                    Ok(MremapPhase2 {
                        new_pt_frames: populator.into_commit(),
                        reclaimed_tables: core::mem::take(&mut stage.reclaimed),
                        shrunk_leaf_count: if tx.new_len < tx.old_len { removed } else { 0 },
                    })
                }
                Err(error) => {
                    // The relocation failed after the tail was populated:
                    // unmap the tail again in bounded holds.
                    populator.rollback_all();
                    let failed = populator.into_failure(crate::populate::PopulateError::NoMemory(
                        crate::populate::PopulateStage::MapPage,
                    ));
                    Err((error, failed))
                }
            }
        }
    };

    let phase2 = match phase2 {
        Ok(outcome) => outcome,
        Err((error, failed)) => {
            // Roll back the whole transaction.  Phase 2 already undid any
            // partial destination install and the tail and left the source
            // untouched, so here we restore the VMA records and the cgroup
            // charge and settle the page tables.
            {
                let proc = process.lock();
                let mut mm = mm_arc.lock();

                if tx.reserved_base != 0 {
                    mm.mmap_regions.remove(&tx.reserved_base);
                    if is_lazy_anon || (tx.dontunmap && !prot_none) {
                        mm.invalidate_lazy_anon_cache();
                    }
                }
                // Clear the source claim, restoring the pre-call entry verbatim.
                // `old_base` is still present, so this is an in-place replace.
                let _ = mm.mmap_regions.try_insert(
                    tx.old_base,
                    MmapEntry::from_len_flags(tx.old_len, tx.committed_flags),
                );
                if tx.next_advanced && mm.next_mmap_addr == tx.new_base.saturating_add(tx.new_len) {
                    mm.next_mmap_addr = tx.old_next_mmap_addr;
                }
                // LEAD-MREMAP-MIGRATE-1: the reservation is gone with its lane.
                mm.mremap_uncharged_reserve_bytes = mm
                    .mremap_uncharged_reserve_bytes
                    .saturating_sub(tx.uncharged_reserve as u64);
                if is_lazy_anon {
                    mm.mremap_lazy_uncharged_reserve_bytes = mm
                        .mremap_lazy_uncharged_reserve_bytes
                        .saturating_sub(tx.uncharged_reserve as u64);
                }
                if tx.phase1_charged_bytes > 0 {
                    cgroup::uncharge_memory(proc.cgroup_id, tx.phase1_charged_bytes);
                }
                // Debit the ledgered tables the rollback pruned and
                // charge the ones it built and could not prune.
                failed.settle(&mut mm, proc.cgroup_id);
            }
            // Free-after-remove: the pruned tables reach the buddy only now.
            drop(failed);
            return Err(error);
        }
    };

    // Tables this call emptied (shrink tail / relocation source) are published
    // to the buddy only AFTER Phase 3 removes them from the per-AS ledger.
    // The guard frees them if any early return skips the explicit drain.
    struct TableFrameReclaim {
        frames: vec::Vec<PhysFrame>,
        drained: bool,
    }
    impl Drop for TableFrameReclaim {
        fn drop(&mut self) {
            if !self.drained && !self.frames.is_empty() {
                let mut allocator = mm::memory::FrameAllocator::new();
                for frame in self.frames.drain(..) {
                    allocator.deallocate_frame(frame);
                }
            }
        }
    }
    let mut reclaim = TableFrameReclaim {
        frames: phase2.reclaimed_tables,
        drained: false,
    };
    let pt_frames = phase2.new_pt_frames;
    let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);

    // ---- Phase 3: commit the VMA record and the accounting in ONE
    // Process → MmState critical section, so it is atomic with respect to
    // cgroup migration (which snapshots compute_cgroup_charged_bytes under the
    // Process lock).  Every insert below targets a key that already exists, so
    // this section cannot allocate and cannot fail. ----
    {
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        let cgroup_id = proc.cgroup_id;

        // An eager grow populated its tail; a lazy grow keeps its tail lazy
        // (preserving UNFAULTED when the base mapping was untouched). If an
        // mlocked VMA grows, drop its MLOCKED bit so `locked_vm_bytes` stays exact
        // until the caller explicitly re-locks the grown range.
        let was_mlocked = (tx.committed_flags & MMAP_REGION_FLAG_MLOCKED) != 0;
        let cleared_mlock_on_grow = was_mlocked && tx.new_len > tx.old_len;
        let mut final_flags = if !is_lazy_anon && tx.new_len > tx.old_len && !prot_none {
            tx.committed_flags & !MMAP_REGION_FLAG_UNFAULTED
        } else {
            tx.committed_flags
        };
        if cleared_mlock_on_grow {
            final_flags &= !MMAP_REGION_FLAG_MLOCKED;
        }
        let committed = MmapEntry::from_len_flags(tx.new_len, final_flags);
        debug_validate_mmap_entry(committed);
        // Sample pre-commit RSS BEFORE clearing `mremap_uncharged_reserve_bytes`
        // while both `old_base` and `reserved_base` are still in `mmap_regions`,
        // so equal moves and `PROT_NONE` reservations never inflate `hiwater_rss_kb`.
        let _ = mm.sample_hiwater_rss();
        // LEAD-MREMAP-MIGRATE-1: the committed entry counts exactly the charged
        // bytes again, so the lane goes in this section, before the inserts
        // below: if one ever failed, the stuck entries would over-count, never
        // under-count.
        mm.mremap_uncharged_reserve_bytes = mm
            .mremap_uncharged_reserve_bytes
            .saturating_sub(tx.uncharged_reserve as u64);
        if is_lazy_anon {
            mm.mremap_lazy_uncharged_reserve_bytes = mm
                .mremap_lazy_uncharged_reserve_bytes
                .saturating_sub(tx.uncharged_reserve as u64);
        }

        // Both arms below replace a key that Phase 1 already inserted, so they
        // cannot allocate and cannot fail.  ST-K3 Phase D style: the tag exists
        // to FALSIFY that annotation — if it ever fires, the VMA is left in its
        // transient state with no rollback, exactly like sys_mmap's E8 site.
        let mut retired_empty_uffd = None;
        if tx.moved {
            // The destination key is already present (Phase-1 reservation).
            mm.mmap_regions
                .try_insert(tx.new_base, committed)
                .map_err(|_| {
                    #[cfg(debug_assertions)]
                    kprintln!("[ST-K2-MREMAP] ENOMEM site=M1 stage=commit_move dest");
                    SyscallError::ENOMEM
                })?;
            if tx.dontunmap {
                // `MREMAP_DONTUNMAP`: retain `old_base` as an empty demand-zero
                // private anonymous VMA (preserving `PROT_*` and any registered
                // `userfaultfd` binding on `old_base`, while clearing `MLOCKED`
                // since all resident pages moved to `new_base`). `old_base` is
                // already a key in `mmap_regions`, so this overwrite cannot allocate.
                let kept_flags = if prot_none {
                    tx.committed_flags
                } else {
                    (tx.committed_flags
                        & (MMAP_REGION_FLAG_PROT_READ
                            | MMAP_REGION_FLAG_PROT_WRITE
                            | MMAP_REGION_FLAG_PROT_EXEC))
                        | MMAP_REGION_FLAG_LAZY_ANON
                        | MMAP_REGION_FLAG_UNFAULTED
                };
                let kept = MmapEntry::from_len_flags(tx.old_len, kept_flags);
                debug_validate_mmap_entry(kept);
                let _ = mm.mmap_regions.try_insert(tx.old_base, kept);
            } else {
                mm.mmap_regions.remove(&tx.old_base);
            }
            mm.clear_huge_policy_range(tx.old_base, tx.old_base.saturating_add(tx.old_len));
            if tx.dontunmap {
                let _ = mm.copy_madv_flags_for_dontunmap(
                    tx.old_base,
                    tx.old_len,
                    tx.new_base,
                    tx.new_len,
                );
            } else {
                let _ = mm.relocate_madv_flags(tx.old_base, tx.old_len, tx.new_base, tx.new_len);
            }
            let _ = mm.relocate_mbind_policies(tx.old_base, tx.old_len, tx.new_base, tx.new_len);
            if !tx.dontunmap {
                mm.commit_preallocated_uffd_range_removal(
                    tx.old_base,
                    tx.old_base.saturating_add(tx.old_len),
                    None,
                    &mut mremap_uffd_woken,
                    &mut mremap_uffd_retired,
                );
                if !mm.has_uffd_inhibit() {
                    retired_empty_uffd = mm.uffd_ranges.take_empty_capacity();
                }
            }
        } else {
            mm.mmap_regions
                .try_insert(tx.old_base, committed)
                .map_err(|_| {
                    #[cfg(debug_assertions)]
                    kprintln!("[ST-K2-MREMAP] ENOMEM site=M2 stage=commit_in_place base");
                    SyscallError::ENOMEM
                })?;
            if tx.reserved_base != 0 {
                mm.mmap_regions.remove(&tx.reserved_base);
            }
            if tx.new_len < tx.old_len {
                mm.clear_huge_policy_range(
                    tx.old_base.saturating_add(tx.new_len),
                    tx.old_base.saturating_add(tx.old_len),
                );
                mm.clear_madv_flags_range(
                    tx.old_base.saturating_add(tx.new_len),
                    tx.old_base.saturating_add(tx.old_len),
                );
                mm.clear_mbind_policies_range(
                    tx.old_base.saturating_add(tx.new_len),
                    tx.old_base.saturating_add(tx.old_len),
                );
                mm.commit_preallocated_uffd_range_removal(
                    tx.old_base.saturating_add(tx.new_len),
                    tx.old_base.saturating_add(tx.old_len),
                    None,
                    &mut mremap_uffd_woken,
                    &mut mremap_uffd_retired,
                );
                if !mm.has_uffd_inhibit() {
                    retired_empty_uffd = mm.uffd_ranges.take_empty_capacity();
                }
            } else if tx.new_len > tx.old_len {
                if !mm.madv_flags.is_empty() {
                    let tail_mask = mm.query_madv_flags(tx.old_base.saturating_add(tx.old_len - 1));
                    if tail_mask != 0 {
                        let _ = mm.update_madv_flags(
                            tx.old_base.saturating_add(tx.old_len),
                            tx.old_base.saturating_add(tx.new_len),
                            tail_mask,
                            0,
                        );
                    }
                }
                mm.extend_mbind_policy_tail(tx.old_base, tx.old_len, tx.new_len);
            }
        }
        if cleared_mlock_on_grow {
            mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(tx.old_len as u64);
        } else if was_mlocked && tx.new_len < tx.old_len {
            mm.locked_vm_bytes = mm
                .locked_vm_bytes
                .saturating_sub((tx.old_len - tx.new_len) as u64);
        }
        mm.invalidate_lazy_anon_cache();
        // DATA leg: move the delta between the two lengths.  A PROT_NONE
        // reservation carries no byte charge in either direction.
        if !prot_none {
            if tx.dontunmap {
                // `MREMAP_DONTUNMAP` charged `old_len` to cgroup in Phase 1 for
                // the retained demand-zero source VMA; mirror it into vm_charged_bytes.
                mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(tx.old_len as u64);
            } else {
                match mremap_byte_delta(tx.old_len, tx.new_len) {
                    None => {}
                    Some((true, bytes)) => {
                        mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_add(bytes as u64);
                    }
                    Some((false, bytes)) => {
                        mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(bytes as u64);
                        if is_lazy_anon && phase2.shrunk_leaf_count > 0 {
                            mm.lazy_anon_resident_bytes =
                                mm.lazy_anon_resident_bytes.saturating_sub(
                                    (phase2.shrunk_leaf_count as u64).saturating_mul(0x1000),
                                );
                        }
                        cgroup::uncharge_memory(cgroup_id, bytes as u64);
                    }
                }
            }
        }

        // PT leg (removal): uncharge a reclaimed intermediate table IFF this
        // address space charged it — frame-identity provenance, never a guessed
        // constant.  A forked child's inherited basis is not in the ledger, so
        // the scan is skipped while the AS is non-authoritative.
        if mm.pt_ledger_authoritative {
            let pt_freed =
                mm.reclaim_pt_charges(reclaim.frames.iter().map(|f| f.start_address().as_u64()));
            if pt_freed > 0 {
                mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                cgroup::uncharge_memory(cgroup_id, pt_freed);
            }
        }

        // PT leg (addition): the growth tail's page-table frames.  The count is
        // knowable only after `map_page` ran, so this is the same forced soft
        // charge sys_mmap uses (bounded overshoot, never an under-count).
        if pt_bytes > 0 {
            let ledgered = if mm.pt_charged_frames.try_reserve(pt_frames.len()).is_ok() {
                let mut all_fresh = true;
                for frame in &pt_frames {
                    match mm
                        .pt_charged_frames
                        .try_insert(frame.start_address().as_u64(), ())
                    {
                        Ok(None) => {}
                        Ok(Some(_)) => {
                            debug_assert!(
                                false,
                                "pt ledger frame aliased — free-after-remove invariant violated"
                            );
                            all_fresh = false;
                        }
                        Err(_) => {
                            all_fresh = false;
                            break;
                        }
                    }
                }
                all_fresh
            } else {
                false
            };
            cgroup::charge_memory_forced(cgroup_id, pt_bytes);
            mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_add(pt_bytes);
            if ledgered {
                mm.pt_ledger_authoritative = true;
            } else {
                for frame in &pt_frames {
                    mm.pt_charged_frames.remove(&frame.start_address().as_u64());
                }
                mm.pt_inherited_bytes = mm.pt_inherited_bytes.saturating_add(pt_bytes);
            }
        }
        drop(mm);
        drop(proc);
        drop(retired_empty_uffd);
        drop(mremap_uffd_retired);
        drop(_mremap_uffd_evict_guard);
        for (uffd, ustart, uend) in mremap_uffd_woken.as_slice() {
            uffd.wake_range(*ustart, uend.saturating_sub(*ustart));
        }
        drop(mremap_uffd_woken);
    }

    // Free-after-remove: the reclaimed tables enter the buddy only now, when
    // they are already gone from the ledger and from pt_charged_bytes.
    {
        let mut allocator = mm::memory::FrameAllocator::new();
        for frame in reclaim.frames.drain(..) {
            allocator.deallocate_frame(frame);
        }
        reclaim.drained = true;
    }

    #[cfg(feature = "kcov")]
    {
        coverage::trace_pc(1133); // sys_mremap committed
    }

    // style: keep address-revealing detail behind debug_assertions.
    #[cfg(debug_assertions)]
    kprintln!(
        "sys_mremap: pid={}, {} bytes at 0x{:x} -> {} bytes at 0x{:x}",
        pid,
        tx.old_len,
        tx.old_base,
        tx.new_len,
        tx.new_base
    );

    Ok(tx.new_base)
}

/// page-table outcome of a `mremap` Phase 2.
pub(super) struct MremapPhase2 {
    /// Page-table frames this call materialized for a grown tail (charged).
    pub(super) new_pt_frames: vec::Vec<x86_64::structures::paging::PhysFrame>,
    /// Intermediate tables this call emptied (freed after the ledger removal).
    pub(super) reclaimed_tables: vec::Vec<x86_64::structures::paging::PhysFrame>,
    /// Present leaf pages unmapped by an in-place shrink (for lazy-anon RSS).
    pub(super) shrunk_leaf_count: usize,
}

// ============================================================================
// MAP_FIXED atomic replacement, madvise(2), and mlock(2)/mlockall(2)
// ============================================================================

/// Verify that the already-recorded combined locked bytes (`locked_vm_bytes +
/// secret_locked_vm_bytes`) do not exceed `RLIMIT_MEMLOCK` for unprivileged
/// callers. Used after `MAP_FIXED` eviction when preflight reservation relied
/// on displacement credit, closing any race where a sibling moved the displaced
/// VMA away via `mremap(MREMAP_FIXED)` before eviction ran.
pub(super) fn verify_current_mlock_within_limit(
    proc: &crate::process::Process,
    mm: &crate::process::MmState,
) -> Result<(), SyscallError> {
    let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
    let privileged = proc.user_ns.is_root() && creds.has_cap(crate::process::CAP_IPC_LOCK);
    drop(creds);
    if privileged {
        return Ok(());
    }
    let rlim = proc
        .effective_rlimit(crate::process::RLIMIT_MEMLOCK)
        .rlim_cur;
    if rlim == crate::process::RLIM_INFINITY {
        return Ok(());
    }
    if rlim == 0 {
        return Err(SyscallError::EPERM);
    }
    if mm.total_locked_vm_bytes() > rlim {
        return Err(SyscallError::ENOMEM);
    }
    Ok(())
}

/// Check `CAP_IPC_LOCK` / `RLIMIT_MEMLOCK` before locking `delta_bytes` more memory.
fn check_mlock_limit(
    proc: &crate::process::Process,
    mm: &crate::process::MmState,
    delta_bytes: u64,
) -> Result<(), SyscallError> {
    if delta_bytes == 0 {
        return Ok(());
    }
    let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
    let privileged = proc.user_ns.is_root() && creds.has_cap(crate::process::CAP_IPC_LOCK);
    drop(creds);
    if privileged {
        return Ok(());
    }
    let rlim = proc
        .effective_rlimit(crate::process::RLIMIT_MEMLOCK)
        .rlim_cur;
    if rlim == crate::process::RLIM_INFINITY {
        return Ok(());
    }
    if rlim == 0 {
        return Err(SyscallError::EPERM);
    }
    if mm.total_locked_vm_bytes().saturating_add(delta_bytes) > rlim {
        return Err(SyscallError::ENOMEM);
    }
    Ok(())
}

/// Atomically check `CAP_IPC_LOCK` / `RLIMIT_MEMLOCK` and reserve `charge_bytes`
/// in `MmState::secret_locked_vm_bytes` before materializing a new `memfd_secret`
/// backing. Accounts for eligible displaced locked bytes when `remap_range` is
/// `Some((addr, len))` (`MAP_FIXED` replacement) and propagates `EAGAIN` on
/// credential contention consistently with [`check_mlock_limit`].
pub(super) fn reserve_secretmem_memlock(
    process: &ProcessArc,
    charge_bytes: u64,
    remap_range: Option<(usize, usize)>,
) -> Result<crate::fork::SecretMemlockCharge, SyscallError> {
    let proc = process.lock();
    let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
    let privileged = proc.user_ns.is_root() && creds.has_cap(crate::process::CAP_IPC_LOCK);
    drop(creds);
    let rlim = proc
        .effective_rlimit(crate::process::RLIMIT_MEMLOCK)
        .rlim_cur;

    let mm_arc = Arc::clone(&proc.mm);
    let mut mm = mm_arc.lock();
    if mm.fork_in_progress {
        return Err(SyscallError::EAGAIN);
    }

    let mut displaced_locked_bytes = 0u64;
    if let Some((addr, len)) = remap_range {
        if addr == 0 || (addr & 0xfff) != 0 || len == 0 || (len & 0xfff) != 0 {
            return Err(SyscallError::EINVAL);
        }
        let end = addr
            .checked_add(len)
            .filter(|&e| e <= USER_SPACE_TOP)
            .ok_or(SyscallError::ENOMEM)?;
        let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
        if addr < win_end && end > win_start {
            return Err(SyscallError::ENOMEM);
        }
        if mm.is_range_sealed(addr, end) {
            return Err(SyscallError::EPERM);
        }
        let secret_counter = mm.secret_locked_vm_bytes.as_ref();
        // Track wholly-displaced secret regions as `(backing_id, backing_strong_count, charge_bytes)`,
        // then sort + aggregate in O(n log n) so a backing's charge is credited once
        // when the displaced VMAs collectively hold every remaining strong reference.
        let mut displaced_secret_backings: vec::Vec<(usize, usize, u64)> = vec::Vec::new();
        let mut account_overlap = |base: usize, entry: MmapEntry| -> Result<(), SyscallError> {
            let vma_len = mmap_region_len(entry);
            let vma_end = base.saturating_add(vma_len);
            if vma_len == 0 || vma_end <= addr || base >= end {
                return Ok(());
            }
            if entry.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            let ov_start = base.max(addr);
            let ov_end = vma_end.min(end);
            if entry.is_mlocked() {
                displaced_locked_bytes =
                    displaced_locked_bytes.saturating_add((ov_end - ov_start) as u64);
            } else if entry.is_shared() && !entry.is_file() && base >= addr && vma_end <= end {
                if let (Some(counter), Some(sr)) = (secret_counter, mm.shared_regions.get(&base)) {
                    if let Some((backing_id, strong_count, charge)) =
                        sr.displaced_secret_memlock_info(counter)
                    {
                        if displaced_secret_backings.try_reserve(1).is_ok() {
                            displaced_secret_backings.push((backing_id, strong_count, charge));
                        }
                    }
                }
            }
            Ok(())
        };
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..addr).next_back() {
            account_overlap(pb, pe)?;
        }
        for (&rb, &re) in mm.mmap_regions.range(addr..end) {
            account_overlap(rb, re)?;
        }
        if !displaced_secret_backings.is_empty() {
            displaced_secret_backings.sort_unstable_by_key(|entry| entry.0);
            let mut idx = 0usize;
            while idx < displaced_secret_backings.len() {
                let (backing_id, total_strong, charge) = displaced_secret_backings[idx];
                let mut displaced_refs = 1usize;
                idx += 1;
                while idx < displaced_secret_backings.len()
                    && displaced_secret_backings[idx].0 == backing_id
                {
                    displaced_refs = displaced_refs.saturating_add(1);
                    idx += 1;
                }
                if displaced_refs >= total_strong {
                    displaced_locked_bytes = displaced_locked_bytes.saturating_add(charge);
                }
            }
        }
    }

    if !privileged && rlim != crate::process::RLIM_INFINITY {
        if rlim == 0 {
            return Err(SyscallError::EPERM);
        }
        let effective = mm
            .total_locked_vm_bytes()
            .saturating_sub(displaced_locked_bytes);
        if effective.saturating_add(charge_bytes) > rlim {
            return Err(SyscallError::ENOMEM);
        }
    }

    let counter = mm
        .ensure_secret_locked_counter()
        .map_err(|()| SyscallError::ENOMEM)?;
    crate::fork::SecretMemlockCharge::try_new(counter, charge_bytes)
        .map_err(|()| SyscallError::ENOMEM)
}

/// Split any `mmap_regions` entries that partially straddle `[addr, end)` so
/// every overlapping entry after this call is wholly contained in `[addr, end)`.
///
/// Must be called under the `MmState` lock. Reserves map capacity upfront so
/// partial splits cannot occur on OOM.
struct PreparedBoundarySfp {
    base: usize,
    len: usize,
    orig_sfp: crate::process::SharedFilePagesArc,
    orig_writable: bool,
    left_sfp: crate::process::SharedFilePagesArc,
    mid_sfp: crate::process::SharedFilePagesArc,
    right_sfp: Option<crate::process::SharedFilePagesArc>,
}

#[derive(Default)]
struct PreparedSplitSfps {
    prev: Option<PreparedBoundarySfp>,
    tail: Option<PreparedBoundarySfp>,
}

/// Prepare range-scoped `SharedFilePages` clones strictly outside `Process` /
/// `MmState` locks for any pinned DRM file VMA straddling `addr` or `end`, so
/// partial `munmap` / `mprotect` / `madvise` / `mlock` / `MAP_FIXED` splits
/// release pins for completely unmapped adjacent DRM buffers immediately.
fn prepare_split_pinned_file_sfps(
    process: &crate::process::ProcessArc,
    addr: usize,
    end: usize,
) -> Result<PreparedSplitSfps, SyscallError> {
    let mm_arc = {
        let proc = process.lock();
        Arc::clone(&proc.mm)
    };
    let (prev_snap, tail_snap) = {
        let mm = mm_arc.lock();
        let prev_snap = mm
            .mmap_regions
            .range(..addr)
            .next_back()
            .and_then(|(&base, &lf)| {
                let len = mmap_region_len(lf);
                if len > 0 && base.saturating_add(len) > addr && lf.is_file() {
                    let fr = mm.file_regions.get(&base)?;
                    let sfp = fr.shared_pages.as_ref()?;
                    if sfp.has_pin_set() {
                        return Some((base, len, fr.file_offset, Arc::clone(sfp)));
                    }
                }
                None
            });
        let tail_snap = mm
            .mmap_regions
            .range(addr..end)
            .next_back()
            .and_then(|(&base, &lf)| {
                let len = mmap_region_len(lf);
                if len > 0 && base.saturating_add(len) > end && lf.is_file() {
                    let fr = mm.file_regions.get(&base)?;
                    let sfp = fr.shared_pages.as_ref()?;
                    if sfp.has_pin_set() {
                        return Some((base, len, fr.file_offset, Arc::clone(sfp)));
                    }
                }
                None
            });
        (prev_snap, tail_snap)
    };

    let mut out = PreparedSplitSfps::default();
    if let Some((prev_base, prev_len, file_offset, orig_sfp)) = prev_snap {
        let prev_end = prev_base.saturating_add(prev_len);
        let left_len = addr - prev_base;
        let tail_end = prev_end.min(end);
        let tail_len = tail_end - addr;
        let left_fp = file_offset / 0x1000;
        let mid_fp = file_offset.saturating_add(left_len as u64) / 0x1000;
        if orig_sfp.has_pending_writable_upgrade() {
            return Err(SyscallError::EAGAIN);
        }
        let orig_writable = orig_sfp.is_writable();
        let left_sfp = orig_sfp.try_clone_subrange(left_fp, left_len / 0x1000)?;
        let mid_sfp = orig_sfp.try_clone_subrange(mid_fp, tail_len / 0x1000)?;
        let right_sfp = if prev_end > end {
            let right_len = prev_end - end;
            let right_fp = file_offset.saturating_add((end - prev_base) as u64) / 0x1000;
            Some(orig_sfp.try_clone_subrange(right_fp, right_len / 0x1000)?)
        } else {
            None
        };
        if left_sfp.is_writable() != orig_writable
            || mid_sfp.is_writable() != orig_writable
            || right_sfp
                .as_ref()
                .is_some_and(|r| r.is_writable() != orig_writable)
        {
            return Err(SyscallError::EAGAIN);
        }
        out.prev = Some(PreparedBoundarySfp {
            base: prev_base,
            len: prev_len,
            orig_sfp,
            orig_writable,
            left_sfp,
            mid_sfp,
            right_sfp,
        });
    }
    if let Some((last_base, last_len, file_offset, orig_sfp)) = tail_snap {
        let last_end = last_base.saturating_add(last_len);
        let in_range_len = end - last_base;
        let right_len = last_end - end;
        let left_fp = file_offset / 0x1000;
        let right_fp = file_offset.saturating_add(in_range_len as u64) / 0x1000;
        if orig_sfp.has_pending_writable_upgrade() {
            return Err(SyscallError::EAGAIN);
        }
        let orig_writable = orig_sfp.is_writable();
        let left_sfp = orig_sfp.try_clone_subrange(left_fp, in_range_len / 0x1000)?;
        let right_sfp = orig_sfp.try_clone_subrange(right_fp, right_len / 0x1000)?;
        if left_sfp.is_writable() != orig_writable || right_sfp.is_writable() != orig_writable {
            return Err(SyscallError::EAGAIN);
        }
        out.tail = Some(PreparedBoundarySfp {
            base: last_base,
            len: last_len,
            orig_sfp,
            orig_writable,
            left_sfp,
            mid_sfp: right_sfp,
            right_sfp: None,
        });
    }
    Ok(out)
}

fn split_mmap_boundaries_with_sfps(
    mm: &mut crate::process::MmState,
    addr: usize,
    end: usize,
    reject_shared_split: bool,
    mut prepared_sfps: Option<&mut PreparedSplitSfps>,
    retired_sfps: &mut [Option<crate::process::SharedFilePagesArc>; 2],
) -> Result<(), SyscallError> {
    let preceding = mm
        .mmap_regions
        .range(..addr)
        .next_back()
        .map(|(&base, &lf)| (base, lf));
    let prev_needs_split = preceding
        .map(|(base, lf)| {
            let len = mmap_region_len(lf);
            len > 0 && base.saturating_add(len) > addr
        })
        .unwrap_or(false);

    let trailing = mm
        .mmap_regions
        .range(addr..end)
        .next_back()
        .map(|(&base, &lf)| (base, lf));
    let tail_needs_split = trailing
        .map(|(base, lf)| {
            let len = mmap_region_len(lf);
            len > 0 && base.saturating_add(len) > end
        })
        .unwrap_or(false);

    if !prev_needs_split && !tail_needs_split {
        return Ok(());
    }

    if let Some((_, prev_lf)) = preceding {
        if prev_needs_split {
            if prev_lf.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if reject_shared_split && prev_lf.is_shared() && !prev_lf.is_file() {
                return Err(SyscallError::EOPNOTSUPP);
            }
        }
    }
    if let Some((_, last_lf)) = trailing {
        if tail_needs_split {
            if last_lf.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if reject_shared_split && last_lf.is_shared() && !last_lf.is_file() {
                return Err(SyscallError::EOPNOTSUPP);
            }
        }
    }

    // Pre-build any SharedAnonRegion slices fallibly before mutating maps.
    let mut prev_shared_slices: Option<(
        Arc<crate::fork::SharedAnonRegion>,
        Arc<crate::fork::SharedAnonRegion>,
        Option<Arc<crate::fork::SharedAnonRegion>>,
    )> = None;
    if let Some((prev_base, prev_lf)) = preceding {
        if prev_needs_split && prev_lf.is_shared() && !prev_lf.is_file() {
            let orig = mm
                .shared_regions
                .get(&prev_base)
                .ok_or(SyscallError::EFAULT)?;
            if orig.shm_id.is_some() {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let prev_len = mmap_region_len(prev_lf);
            let prev_end = prev_base.saturating_add(prev_len);
            let left_len = addr - prev_base;
            let tail_end = prev_end.min(end);
            let tail_len = tail_end - addr;
            let left_sr = orig
                .try_slice(prev_base, 0, left_len / PAGE_SIZE)
                .map_err(|_| SyscallError::ENOMEM)?;
            let mid_sr = orig
                .try_slice(addr, left_len / PAGE_SIZE, tail_len / PAGE_SIZE)
                .map_err(|_| SyscallError::ENOMEM)?;
            let right_sr = if prev_end > end {
                let right_len = prev_end - end;
                Some(
                    orig.try_slice(end, (end - prev_base) / PAGE_SIZE, right_len / PAGE_SIZE)
                        .map_err(|_| SyscallError::ENOMEM)?,
                )
            } else {
                None
            };
            prev_shared_slices = Some((left_sr, mid_sr, right_sr));
        }
    }
    let mut tail_shared_slices: Option<(
        Arc<crate::fork::SharedAnonRegion>,
        Arc<crate::fork::SharedAnonRegion>,
    )> = None;
    if let Some((last_base, last_lf)) = trailing {
        if tail_needs_split && last_lf.is_shared() && !last_lf.is_file() {
            let orig = mm
                .shared_regions
                .get(&last_base)
                .ok_or(SyscallError::EFAULT)?;
            if orig.shm_id.is_some() {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let last_len = mmap_region_len(last_lf);
            let last_end = last_base.saturating_add(last_len);
            let in_range_len = end - last_base;
            let right_len = last_end - end;
            let left_sr = orig
                .try_slice(last_base, 0, in_range_len / PAGE_SIZE)
                .map_err(|_| SyscallError::ENOMEM)?;
            let right_sr = orig
                .try_slice(end, in_range_len / PAGE_SIZE, right_len / PAGE_SIZE)
                .map_err(|_| SyscallError::ENOMEM)?;
            tail_shared_slices = Some((left_sr, right_sr));
        }
    }

    // Validate any pre-built range-scoped `SharedFilePages` for pinned DRM
    // splits before mutating maps or registering peer leases.
    let prev_pinned_match = if let Some((prev_base, prev_lf)) = preceding {
        if prev_needs_split && prev_lf.is_file() {
            if let Some(orig) = mm.file_regions.get(&prev_base) {
                if let Some(orig_sfp) = orig.shared_pages.as_ref().filter(|s| s.has_pin_set()) {
                    if let Some(ref prep) = prepared_sfps {
                        let prev_len = mmap_region_len(prev_lf);
                        let matched = prep.prev.as_ref().is_some_and(|p| {
                            let live_writable = orig_sfp.is_writable();
                            !orig_sfp.has_pending_writable_upgrade()
                                && p.base == prev_base
                                && p.len == prev_len
                                && Arc::ptr_eq(&p.orig_sfp, orig_sfp)
                                && p.orig_writable == live_writable
                                && p.left_sfp.is_writable() == live_writable
                                && p.mid_sfp.is_writable() == live_writable
                                && p.right_sfp
                                    .as_ref()
                                    .is_none_or(|r| r.is_writable() == live_writable)
                        });
                        if !matched {
                            return Err(SyscallError::EAGAIN);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    let tail_pinned_match = if let Some((last_base, last_lf)) = trailing {
        if tail_needs_split && last_lf.is_file() {
            if let Some(orig) = mm.file_regions.get(&last_base) {
                if let Some(orig_sfp) = orig.shared_pages.as_ref().filter(|s| s.has_pin_set()) {
                    if let Some(ref prep) = prepared_sfps {
                        let last_len = mmap_region_len(last_lf);
                        let matched = prep.tail.as_ref().is_some_and(|p| {
                            let live_writable = orig_sfp.is_writable();
                            !orig_sfp.has_pending_writable_upgrade()
                                && p.base == last_base
                                && p.len == last_len
                                && Arc::ptr_eq(&p.orig_sfp, orig_sfp)
                                && p.orig_writable == live_writable
                                && p.left_sfp.is_writable() == live_writable
                                && p.mid_sfp.is_writable() == live_writable
                        });
                        if !matched {
                            return Err(SyscallError::EAGAIN);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };

    // Pre-build clipped writable-peer leases for split MAP_SHARED file VMAs
    // fallibly before mutating maps so each surviving half carries only its own
    // `[fp_start, fp_end)` interval (never forcing peer writeback on demoted or
    // unmapped sibling pages).
    let mm_peer_id = mm.peer_mm_id();
    let mut prev_file_leases: Option<(Arc<()>, Arc<()>, Option<Arc<()>>)> = None;
    if let Some((prev_base, prev_lf)) = preceding {
        if prev_needs_split && prev_lf.is_file() && prev_lf.prot_write() {
            if let Some(orig) = mm.file_regions.get(&prev_base) {
                if orig.has_writable_peer_lease() {
                    if let (Some(ref sfp), Some(ref peer)) =
                        (orig.shared_pages.as_ref(), orig.peer_state.as_ref())
                    {
                        let prev_len = mmap_region_len(prev_lf);
                        let prev_end = prev_base.saturating_add(prev_len);
                        let left_len = addr - prev_base;
                        let tail_end = prev_end.min(end);
                        let tail_len = tail_end - addr;
                        let left_fp_start = orig.file_offset / 0x1000;
                        let left_fp_end = left_fp_start.saturating_add((left_len / 0x1000) as u64);
                        let mid_fp_end = left_fp_end.saturating_add((tail_len / 0x1000) as u64);
                        let (left_sfp_ref, mid_sfp_ref, right_sfp_ref) = if prev_pinned_match {
                            let p = prepared_sfps
                                .as_ref()
                                .and_then(|s| s.prev.as_ref())
                                .expect("validated prev prepared split");
                            (&p.left_sfp, &p.mid_sfp, p.right_sfp.as_ref())
                        } else {
                            (*sfp, *sfp, Some(*sfp))
                        };
                        let left_lease = peer.register_writable(
                            mm_peer_id,
                            left_sfp_ref,
                            left_fp_start,
                            left_fp_end,
                        )?;
                        let mid_lease = peer.register_writable(
                            mm_peer_id,
                            mid_sfp_ref,
                            left_fp_end,
                            mid_fp_end,
                        )?;
                        let right_lease = if prev_end > end {
                            let right_len = prev_end - end;
                            let right_fp_end =
                                mid_fp_end.saturating_add((right_len / 0x1000) as u64);
                            Some(peer.register_writable(
                                mm_peer_id,
                                right_sfp_ref.unwrap_or(*sfp),
                                mid_fp_end,
                                right_fp_end,
                            )?)
                        } else {
                            None
                        };
                        prev_file_leases = Some((left_lease, mid_lease, right_lease));
                    }
                }
            }
        }
    }
    let mut tail_file_leases: Option<(Arc<()>, Arc<()>)> = None;
    if let Some((last_base, last_lf)) = trailing {
        if tail_needs_split && last_lf.is_file() && last_lf.prot_write() {
            if let Some(orig) = mm.file_regions.get(&last_base) {
                if orig.has_writable_peer_lease() {
                    if let (Some(ref sfp), Some(ref peer)) =
                        (orig.shared_pages.as_ref(), orig.peer_state.as_ref())
                    {
                        let last_len = mmap_region_len(last_lf);
                        let last_end = last_base.saturating_add(last_len);
                        let in_range_len = end - last_base;
                        let right_len = last_end - end;
                        let left_fp_start = orig.file_offset / 0x1000;
                        let left_fp_end =
                            left_fp_start.saturating_add((in_range_len / 0x1000) as u64);
                        let right_fp_end = left_fp_end.saturating_add((right_len / 0x1000) as u64);
                        let (left_sfp_ref, right_sfp_ref) = if tail_pinned_match {
                            let p = prepared_sfps
                                .as_ref()
                                .and_then(|s| s.tail.as_ref())
                                .expect("validated tail prepared split");
                            (&p.left_sfp, &p.mid_sfp)
                        } else {
                            (*sfp, *sfp)
                        };
                        let left_lease = peer.register_writable(
                            mm_peer_id,
                            left_sfp_ref,
                            left_fp_start,
                            left_fp_end,
                        )?;
                        let right_lease = peer.register_writable(
                            mm_peer_id,
                            right_sfp_ref,
                            left_fp_end,
                            right_fp_end,
                        )?;
                        tail_file_leases = Some((left_lease, right_lease));
                    }
                }
            }
        }
    }

    if mm.mmap_regions.len().saturating_add(2) >= runtime_max_map_count() {
        return Err(SyscallError::ENOMEM);
    }
    mm.mmap_regions
        .try_reserve(2)
        .map_err(|_| SyscallError::ENOMEM)?;
    if prev_shared_slices.is_some() || tail_shared_slices.is_some() {
        mm.shared_regions
            .try_reserve(2)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    let any_file_split = preceding.is_some_and(|(_, lf)| prev_needs_split && lf.is_file())
        || trailing.is_some_and(|(_, lf)| tail_needs_split && lf.is_file());
    if any_file_split {
        mm.file_regions
            .try_reserve(2)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    if mm.has_demand_file_regions()
        || mm
            .mmap_regions
            .values()
            .any(|e| e.is_lazy_anon() && !e.is_prot_none() && !e.is_shared())
    {
        mm.reserve_shared_fault_pt_extra(None, 6)
            .map_err(|_| SyscallError::ENOMEM)?;
    }

    mm.invalidate_lazy_anon_cache();

    if let Some((prev_base, prev_lf)) = preceding {
        if prev_needs_split {
            let prev_len = mmap_region_len(prev_lf);
            let prev_end = prev_base.saturating_add(prev_len);
            let prev_flags = prev_lf.flags();
            let left_len = addr - prev_base;
            mm.mmap_regions
                .try_insert(prev_base, MmapEntry::from_len_flags(left_len, prev_flags))
                .map_err(|_| SyscallError::ENOMEM)?;
            let tail_end = prev_end.min(end);
            let tail_len = tail_end - addr;
            mm.mmap_regions
                .try_insert(addr, MmapEntry::from_len_flags(tail_len, prev_flags))
                .map_err(|_| SyscallError::ENOMEM)?;
            if prev_end > end {
                let right_len = prev_end - end;
                mm.mmap_regions
                    .try_insert(end, MmapEntry::from_len_flags(right_len, prev_flags))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
            if prev_lf.is_file() {
                if let Some(mut orig) = mm.file_regions.remove_retaining_capacity(&prev_base) {
                    let prev_sfp_split = if prev_pinned_match {
                        let prep = prepared_sfps
                            .as_mut()
                            .and_then(|s| s.prev.take())
                            .expect("validated prev prepared split");
                        retired_sfps[0] = orig.shared_pages.take();
                        Some((prep.left_sfp, prep.mid_sfp, prep.right_sfp))
                    } else {
                        None
                    };
                    let mut split_leases = prev_file_leases.take();
                    let mut left_fr = orig.clone();
                    left_fr.len = left_len;
                    if let Some((ref left_sfp, _, _)) = prev_sfp_split {
                        left_fr.shared_pages = Some(Arc::clone(left_sfp));
                    }
                    if let Some((left_lease, _, _)) = split_leases.as_mut() {
                        let _ = left_fr.set_writable_peer_lease(Some(Arc::clone(left_lease)));
                    }
                    let _ = mm.file_regions.try_insert(prev_base, left_fr);
                    let mut mid_fr = orig.clone();
                    mid_fr.file_offset = orig.file_offset.saturating_add(left_len as u64);
                    mid_fr.len = tail_len;
                    if let Some((_, ref mid_sfp, _)) = prev_sfp_split {
                        mid_fr.shared_pages = Some(Arc::clone(mid_sfp));
                    }
                    if let Some((_, mid_lease, _)) = split_leases.as_mut() {
                        let _ = mid_fr.set_writable_peer_lease(Some(Arc::clone(mid_lease)));
                    }
                    let _ = mm.file_regions.try_insert(addr, mid_fr);
                    if prev_end > end {
                        let right_len = prev_end - end;
                        let mut right_fr = orig;
                        right_fr.file_offset = right_fr
                            .file_offset
                            .saturating_add((end - prev_base) as u64);
                        right_fr.len = right_len;
                        if let Some((_, _, right_sfp)) = prev_sfp_split {
                            right_fr.shared_pages = right_sfp;
                        }
                        if let Some((_, _, right_lease)) = split_leases.take() {
                            let _ = right_fr.set_writable_peer_lease(right_lease);
                        }
                        let _ = mm.file_regions.try_insert(end, right_fr);
                    }
                    drop(split_leases);
                }
            }
            if let Some((left_sr, mid_sr, right_sr)) = prev_shared_slices.take() {
                let _ = mm.shared_regions.try_insert(prev_base, left_sr);
                let _ = mm.shared_regions.try_insert(addr, mid_sr);
                if let Some(right_sr) = right_sr {
                    let _ = mm.shared_regions.try_insert(end, right_sr);
                }
            }
        }
    }

    let trailing_after = mm
        .mmap_regions
        .range(addr..end)
        .next_back()
        .map(|(&base, &lf)| (base, lf));
    if let Some((last_base, last_lf)) = trailing_after {
        let last_len = mmap_region_len(last_lf);
        let last_end = last_base.saturating_add(last_len);
        if last_len > 0 && last_end > end {
            let last_flags = last_lf.flags();
            let in_range_len = end - last_base;
            let right_len = last_end - end;
            mm.mmap_regions
                .try_insert(
                    last_base,
                    MmapEntry::from_len_flags(in_range_len, last_flags),
                )
                .map_err(|_| SyscallError::ENOMEM)?;
            mm.mmap_regions
                .try_insert(end, MmapEntry::from_len_flags(right_len, last_flags))
                .map_err(|_| SyscallError::ENOMEM)?;
            if last_lf.is_file() {
                if let Some(mut orig) = mm.file_regions.remove_retaining_capacity(&last_base) {
                    let tail_sfp_split = if tail_pinned_match {
                        let prep = prepared_sfps
                            .as_mut()
                            .and_then(|s| s.tail.take())
                            .expect("validated tail prepared split");
                        retired_sfps[1] = orig.shared_pages.take();
                        Some((prep.left_sfp, prep.mid_sfp))
                    } else {
                        None
                    };
                    let split_leases = tail_file_leases.take();
                    let mut left_fr = orig.clone();
                    left_fr.len = in_range_len;
                    let mut right_fr = orig;
                    right_fr.file_offset = right_fr.file_offset.saturating_add(in_range_len as u64);
                    right_fr.len = right_len;
                    if let Some((left_sfp, right_sfp)) = tail_sfp_split {
                        left_fr.shared_pages = Some(left_sfp);
                        right_fr.shared_pages = Some(right_sfp);
                    }
                    if let Some((left_lease, right_lease)) = split_leases {
                        let _ = left_fr.set_writable_peer_lease(Some(left_lease));
                        let _ = right_fr.set_writable_peer_lease(Some(right_lease));
                    }
                    let _ = mm.file_regions.try_insert(last_base, left_fr);
                    let _ = mm.file_regions.try_insert(end, right_fr);
                }
            }
            if let Some((left_sr, right_sr)) = tail_shared_slices.take() {
                let _ = mm.shared_regions.try_insert(last_base, left_sr);
                let _ = mm.shared_regions.try_insert(end, right_sr);
            }
        }
    }
    Ok(())
}

/// Record and forced-charge page-table frames allocated while splitting a 2 MiB
/// huge page into 512 4 KiB PTEs. Runs strictly outside `PT_LOCK` under the
/// canonical `Process -> MmState -> cgroup` lock order.
fn charge_process_split_pts(
    process: &ProcessArc,
    mm_arc: &Arc<crate::process::MmLock>,
    pt_frames: &[x86_64::structures::paging::PhysFrame],
) {
    if pt_frames.is_empty() {
        return;
    }
    let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);
    let proc = process.lock();
    let mut mm = mm_arc.lock();
    mm.record_pt_charge(pt_frames);
    cgroup::charge_memory_forced(proc.cgroup_id, pt_bytes);
}

/// Convenience wrapper for split-PT charging when the caller does not already
/// hold `ProcessArc` (e.g. `unmap_vma_pt_range`).
fn charge_current_process_split_pts(pt_frames: &[x86_64::structures::paging::PhysFrame]) {
    if pt_frames.is_empty() {
        return;
    }
    if let Some(pid) = current_pid() {
        if let Some(process) = get_process(pid) {
            let mm_arc = {
                let proc = process.lock();
                Arc::clone(&proc.mm)
            };
            charge_process_split_pts(&process, &mm_arc, pt_frames);
        }
    }
}

/// Single-slot pre-allocated frame allocator used to split a 2 MiB PDE into a
/// 4 KiB PT under `PT_LOCK` without ever invoking the buddy allocator while
/// holding `PT_LOCK` (`IF=0`).
struct SinglePreallocFrame {
    slot: Option<x86_64::structures::paging::PhysFrame<x86_64::structures::paging::Size4KiB>>,
}

unsafe impl x86_64::structures::paging::FrameAllocator<x86_64::structures::paging::Size4KiB>
    for SinglePreallocFrame
{
    fn allocate_frame(
        &mut self,
    ) -> Option<x86_64::structures::paging::PhysFrame<x86_64::structures::paging::Size4KiB>> {
        self.slot.take()
    }
}

/// Split one 2 MiB huge page at `va_2m` (2 MiB aligned) if currently resident
/// as a user 2 MiB PDE. Allocates the replacement PT frame OUTSIDE `PT_LOCK` so
/// buddy/reclaim never executes with `IF=0` / `PT_LOCK` held.
fn split_single_2m_huge_page(
    va_2m: usize,
) -> Result<
    Option<x86_64::structures::paging::PhysFrame<x86_64::structures::paging::Size4KiB>>,
    SyscallError,
> {
    use mm::page_table::{with_current_manager, UserLeafEntry};
    use x86_64::VirtAddr;

    // Fast check under PT_LOCK before allocating a PT frame.
    let is_huge = unsafe {
        with_current_manager(VirtAddr::new(0), |manager| {
            matches!(
                manager.inspect_user_leaf(VirtAddr::new(va_2m as u64)),
                Some(UserLeafEntry::Huge2M { .. })
            )
        })
    };
    if !is_huge {
        return Ok(None);
    }

    // Allocate the 4 KiB PT frame strictly OUTSIDE PT_LOCK (`IF=1`).
    let prealloc_frame =
        mm::buddy_allocator::alloc_physical_pages(1).ok_or(SyscallError::ENOMEM)?;
    let mut single = SinglePreallocFrame {
        slot: Some(prealloc_frame),
    };
    let split_res = unsafe {
        with_current_manager(VirtAddr::new(0), |manager| {
            let r = manager.split_user_2m_to_4k_no_flush(VirtAddr::new(va_2m as u64), &mut single);
            if let Ok(Some(_)) = r {
                mm::flush_current_as_range(VirtAddr::new(va_2m as u64), mm::HUGE_PAGE_2M_SIZE);
            }
            r
        })
    };
    if let Some(unused) = single.slot.take() {
        mm::buddy_allocator::free_physical_pages_batch(&[unused]);
    }
    split_res.map_err(|_| SyscallError::ENOMEM)
}

/// Split ONLY the at-most-two partial boundary 2 MiB huge pages overlapping
/// `[start, start + len)` (interior 2 MiB huge pages wholly covered by the
/// range are left intact). Charges any newly allocated split PT frames.
fn split_partial_boundary_huge_pages(
    process: &ProcessArc,
    mm_arc: &Arc<crate::process::MmLock>,
    start: usize,
    len: usize,
) -> Result<(), SyscallError> {
    use x86_64::structures::paging::PhysFrame;

    if len == 0 {
        return Ok(());
    }
    let Some(end) = start.checked_add(len) else {
        return Err(SyscallError::ENOMEM);
    };
    let mask = mm::HUGE_PAGE_2M_SIZE - 1;
    let first_2m = start & !mask;
    let last_2m = (end - 1) & !mask;
    let mut boundaries = [None; 2];
    let mut bcount = 0usize;
    if (start & mask) != 0 || end < first_2m.saturating_add(mm::HUGE_PAGE_2M_SIZE) {
        boundaries[bcount] = Some(first_2m);
        bcount += 1;
    }
    if last_2m != first_2m && (end & mask) != 0 {
        boundaries[bcount] = Some(last_2m);
        bcount += 1;
    }
    let mut split_pts = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 2];
    let mut split_count = 0usize;
    for b_va in boundaries.iter().take(bcount).flatten() {
        match split_single_2m_huge_page(*b_va) {
            Ok(Some(pt_frame)) => {
                split_pts[split_count] = pt_frame;
                split_count += 1;
            }
            Ok(None) => {}
            Err(e) => {
                if split_count > 0 {
                    charge_process_split_pts(process, mm_arc, &split_pts[..split_count]);
                }
                return Err(e);
            }
        }
    }
    if split_count > 0 {
        charge_process_split_pts(process, mm_arc, &split_pts[..split_count]);
    }
    Ok(())
}

/// Current-process variant of `split_partial_boundary_huge_pages` for helpers
/// that do not carry `process`/`mm_arc` handles.
fn split_partial_boundary_huge_pages_current(start: usize, len: usize) -> Result<(), SyscallError> {
    use x86_64::structures::paging::PhysFrame;

    if len == 0 {
        return Ok(());
    }
    let Some(end) = start.checked_add(len) else {
        return Err(SyscallError::ENOMEM);
    };
    let mask = mm::HUGE_PAGE_2M_SIZE - 1;
    let first_2m = start & !mask;
    let last_2m = (end - 1) & !mask;
    let mut boundaries = [None; 2];
    let mut bcount = 0usize;
    if (start & mask) != 0 || end < first_2m.saturating_add(mm::HUGE_PAGE_2M_SIZE) {
        boundaries[bcount] = Some(first_2m);
        bcount += 1;
    }
    if last_2m != first_2m && (end & mask) != 0 {
        boundaries[bcount] = Some(last_2m);
        bcount += 1;
    }
    let mut split_pts = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); 2];
    let mut split_count = 0usize;
    for b_va in boundaries.iter().take(bcount).flatten() {
        match split_single_2m_huge_page(*b_va) {
            Ok(Some(pt_frame)) => {
                split_pts[split_count] = pt_frame;
                split_count += 1;
            }
            Ok(None) => {}
            Err(e) => {
                if split_count > 0 {
                    charge_current_process_split_pts(&split_pts[..split_count]);
                }
                return Err(e);
            }
        }
    }
    if split_count > 0 {
        charge_current_process_split_pts(&split_pts[..split_count]);
    }
    Ok(())
}

/// Return `true` if `addr` in the current address space is mapped by a 2 MiB
/// huge PDE (used by single-page 4 KiB fast paths so unrelated 4 KiB VMAs keep
/// their fast path even when THPs are active elsewhere in the same `MmState`).
#[inline]
fn current_as_va_has_huge_2m(addr: usize) -> bool {
    use mm::page_table::{with_current_manager_opt_sync, UserLeafEntry};
    use x86_64::VirtAddr;

    if addr >= USER_SPACE_TOP {
        return false;
    }
    let Ok(virt) = VirtAddr::try_new(addr as u64) else {
        return false;
    };
    unsafe {
        with_current_manager_opt_sync(VirtAddr::new(0), |manager| {
            (
                matches!(
                    manager.inspect_user_leaf(virt),
                    Some(UserLeafEntry::Huge2M { .. })
                ),
                false,
            )
        })
    }
}

/// Split one 2 MiB huge page at `va_2m` (2 MiB aligned) in `process`'s address
/// space (`mm_arc`), supporting both current-process and remote-process callers
/// (`ptrace`, `process_vm_writev`, cross-process `userfaultfd`). Allocates the
/// replacement 4 KiB PT frame and flushes TLBs strictly OUTSIDE `PT_LOCK`.
fn split_single_2m_huge_page_for_process(
    process: &ProcessArc,
    mm_arc: &Arc<crate::process::MmLock>,
    va_2m: usize,
    expected_mm_exec_gen: Option<u64>,
) -> Result<
    Option<x86_64::structures::paging::PhysFrame<x86_64::structures::paging::Size4KiB>>,
    SyscallError,
> {
    use mm::page_table::with_user_root_manager_sync;
    use x86_64::VirtAddr;

    // Allocate the 4 KiB PT frame strictly OUTSIDE all locks (`IF=1`).
    let prealloc_frame =
        mm::buddy_allocator::alloc_physical_pages(1).ok_or(SyscallError::ENOMEM)?;
    let mut single = SinglePreallocFrame {
        slot: Some(prealloc_frame),
    };
    let (split_res, is_current_as) = {
        let proc = process.lock();
        if matches!(
            proc.state,
            crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
        ) || proc.memory_space == 0
            || !Arc::ptr_eq(&proc.mm, mm_arc)
        {
            let res = if expected_mm_exec_gen.is_some() {
                Err(SyscallError::ESRCH)
            } else {
                Ok(None)
            };
            (res, false)
        } else {
            let root_phys = proc.memory_space as u64;
            let user_root_phys = proc.user_memory_space as u64;
            #[cfg(all(target_arch = "x86_64", target_os = "none"))]
            let is_cur = {
                let active = mm::tlb_shootdown::current_cpu_cr3();
                active == root_phys || (user_root_phys != 0 && active == user_root_phys)
            };
            #[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
            let is_cur = false;
            let mut mm = proc.mm.lock();
            if expected_mm_exec_gen.is_some_and(|g| mm.mm_exec_gen != g) {
                (Err(SyscallError::ESRCH), is_cur)
            } else if mm.swap_out_in_progress || mm.fork_in_progress {
                (Err(SyscallError::EAGAIN), is_cur)
            } else {
                let r = unsafe {
                    with_user_root_manager_sync(root_phys, user_root_phys, |manager| {
                        let res = manager
                            .split_user_2m_to_4k_no_flush(VirtAddr::new(va_2m as u64), &mut single);
                        (res, false)
                    })
                };
                match r {
                    Some(Ok(Some(pt_frame))) => {
                        // Charge and record the replacement PT BEFORE releasing
                        // `proc`/`mm` locks so a concurrent `munmap` cannot
                        // prune and free the PT before it enters the ledger.
                        // Keep `thp_huge_pages_count` conservative until `exec`
                        // so splitting an untracked eager `MAP_HUGETLB` mapping
                        // cannot drop the count below live automatic THPs.
                        mm.record_pt_charge(&[pt_frame]);
                        cgroup::charge_memory_forced(proc.cgroup_id, 0x1000);
                        (Ok(Some(pt_frame)), is_cur)
                    }
                    Some(Ok(None)) => (Ok(None), is_cur),
                    Some(Err(_)) | None => (Err(SyscallError::ENOMEM), is_cur),
                }
            }
        }
    };
    if let Some(unused) = single.slot.take() {
        mm::buddy_allocator::free_physical_pages_batch(&[unused]);
    }
    if matches!(split_res, Ok(Some(_))) {
        if is_current_as {
            mm::flush_current_as_range(VirtAddr::new(va_2m as u64), mm::HUGE_PAGE_2M_SIZE);
        } else {
            mm::flush_all_address_spaces();
        }
    }
    split_res
}

/// Split any resident user 2 MiB huge pages overlapping `[start, start + len)`
/// in `process` into 512 4 KiB PTEs, optionally validating `expected_mm_exec_gen`
/// under the target `mm` lock before every PDE mutation.
pub(crate) fn split_huge_pages_in_range_gen(
    process: &ProcessArc,
    mm_arc: &Arc<crate::process::MmLock>,
    start: usize,
    len: usize,
    expected_mm_exec_gen: Option<u64>,
) -> Result<(), SyscallError> {
    split_huge_pages_for_walk(process, mm_arc, start, len, expected_mm_exec_gen).map(|_| ())
}

/// Split only live huge mappings and count the 2 MiB regions that may
/// contain leaves. This count is a sizing hint for relocation staging,
/// never permission to skip a leaf when committing the move.
fn split_huge_pages_for_walk(
    process: &ProcessArc,
    mm_arc: &Arc<crate::process::MmLock>,
    start: usize,
    len: usize,
    expected_mm_exec_gen: Option<u64>,
) -> Result<usize, SyscallError> {
    use mm::page_table::{with_user_root_manager_sync, UserPtSpan};

    if len == 0 {
        return Ok(0);
    }
    let end = start.checked_add(len).ok_or(SyscallError::ENOMEM)?;
    let mut cur = start & !(mm::HUGE_PAGE_2M_SIZE - 1);
    let mut tables = 0;
    while cur < end {
        let huge = {
            let proc = process.lock();
            if matches!(
                proc.state,
                crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
            ) || proc.memory_space == 0
                || !Arc::ptr_eq(&proc.mm, mm_arc)
            {
                return if expected_mm_exec_gen.is_some() {
                    Err(SyscallError::ESRCH)
                } else {
                    Ok(tables)
                };
            }
            let mm = proc.mm.lock();
            if expected_mm_exec_gen.is_some_and(|g| mm.mm_exec_gen != g) {
                return Err(SyscallError::ESRCH);
            }
            if mm.swap_out_in_progress || mm.fork_in_progress {
                return Err(SyscallError::EAGAIN);
            }
            // SAFETY: Process and MmState pin the validated target root.
            // Bound even a dense scan to one PD's worth of parent probes.
            unsafe {
                with_user_root_manager_sync(
                    proc.memory_space as u64,
                    proc.user_memory_space as u64,
                    |manager| {
                        for _ in 0..512 {
                            let base = cur;
                            let (span, next) = manager.user_pt_span(base, end);
                            cur = next;
                            if span != UserPtSpan::Skip {
                                tables += 1;
                                if span == UserPtSpan::Huge2M {
                                    return (Some(base), false);
                                }
                            }
                            if cur == end {
                                break;
                            }
                        }
                        (None, false)
                    },
                )
            }
            .ok_or(SyscallError::ESRCH)?
        };
        if let Some(base) = huge {
            // Allocates outside the locks, then rechecks the owner, generation
            // and actual PDE under the locks before publishing a split.
            split_single_2m_huge_page_for_process(process, mm_arc, base, expected_mm_exec_gen)?;
        }
        if cur < end {
            crate::scheduler_hook::cond_resched();
        }
    }
    Ok(tables)
}

/// Split any resident user 2 MiB huge pages overlapping `[start, start + len)`
/// in `process` into 512 4 KiB PTEs, flushing each split 2 MiB range and
/// charging all newly allocated PT frames outside `PT_LOCK`.
pub(crate) fn split_huge_pages_in_range(
    process: &ProcessArc,
    mm_arc: &Arc<crate::process::MmLock>,
    start: usize,
    len: usize,
) -> Result<(), SyscallError> {
    split_huge_pages_in_range_gen(process, mm_arc, start, len, None)
}

/// Eagerly allocate and map 2 MiB physically-aligned huge pages over `[base, base + length_aligned)`.
///
/// Pre-allocates both huge data spans and up to 2 intermediate page-table frames
/// strictly OUTSIDE `PT_LOCK`, avoiding any buddy/reclaim call with `IF=0`.
/// On allocation or mapping failure, unmaps all already-installed 2 MiB huge
/// pages, prunes empty intermediate tables, and returns a `FailedPopulate` for
/// exact PT-ledger rollback settlement.
fn populate_huge_2m_pages(
    base: usize,
    length_aligned: usize,
    page_flags: PageTableFlags,
) -> Result<vec::Vec<x86_64::structures::paging::PhysFrame>, FailedPopulate> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{PhysFrame, Size4KiB};
    use x86_64::VirtAddr;

    let huge_count = length_aligned / mm::HUGE_PAGE_2M_SIZE;
    let mut pt_frames: vec::Vec<PhysFrame<Size4KiB>> = vec::Vec::new();
    if let Some(max_tables) = huge_count.checked_mul(2) {
        if pt_frames.try_reserve_exact(max_tables).is_err() {
            return Err(FailedPopulate::new(
                crate::populate::PopulateError::NoMemory(crate::populate::PopulateStage::MapPage),
                vec::Vec::new(),
                pt_frames,
            ));
        }
    } else {
        return Err(FailedPopulate::new(
            crate::populate::PopulateError::NoMemory(crate::populate::PopulateStage::MapPage),
            vec::Vec::new(),
            pt_frames,
        ));
    }

    let mut mapped_bytes = 0usize;

    while mapped_bytes < length_aligned {
        let va_2m = base + mapped_bytes;
        let huge_frame = match mm::hugetlb::alloc_2m_hugepage() {
            Ok(f) => f,
            Err(_) => {
                let rollback_tables = if mapped_bytes > 0 {
                    unmap_vma_pt_range(base, mapped_bytes, true)
                        .map(|(_, t)| t)
                        .unwrap_or_default()
                } else {
                    vec::Vec::new()
                };
                return Err(FailedPopulate::new(
                    crate::populate::PopulateError::NoMemory(
                        crate::populate::PopulateStage::DataFrame,
                    ),
                    rollback_tables,
                    pt_frames,
                ));
            }
        };

        // Pre-allocate up to 2 intermediate table frames OUTSIDE PT_LOCK.
        let mut table_pool: [Option<PhysFrame<Size4KiB>>; 2] = [None; 2];
        for slot in table_pool.iter_mut() {
            if let Some(frame) = mm::buddy_allocator::alloc_physical_pages(1) {
                *slot = Some(frame);
            } else {
                break;
            }
        }
        let mut used_tables: [Option<PhysFrame<Size4KiB>>; 2] = [None; 2];

        let map_res = unsafe {
            with_current_manager(VirtAddr::new(0), |manager| {
                manager.map_user_huge_2m_no_flush(
                    VirtAddr::new(va_2m as u64),
                    huge_frame,
                    page_flags,
                    &mut table_pool,
                    &mut used_tables,
                )
            })
        };

        // Return any unused pre-allocated table frames OUTSIDE PT_LOCK.
        for slot in table_pool.iter_mut() {
            if let Some(unused) = slot.take() {
                mm::buddy_allocator::free_physical_pages_batch(&[unused]);
            }
        }

        match map_res {
            Ok((_pml4_mod, used_count)) => {
                for frame in used_tables.iter().take(used_count).flatten() {
                    pt_frames.push(*frame);
                }
                mapped_bytes += mm::HUGE_PAGE_2M_SIZE;
                if mapped_bytes < length_aligned {
                    crate::scheduler_hook::cond_resched();
                }
            }
            Err(_) => {
                // SAFETY: `huge_frame` is an untouched pre-zeroed 2 MiB span
                // owned exclusively by this failed mapping rollback.
                if !unsafe { mm::hugetlb::try_return_prezeroed_2m_hugepage(huge_frame) } {
                    unsafe { crate::fork::free_prezeroed_2m_huge_span(huge_frame) };
                }
                let rollback_tables = if mapped_bytes > 0 {
                    unmap_vma_pt_range(base, mapped_bytes, true)
                        .map(|(_, t)| t)
                        .unwrap_or_default()
                } else {
                    vec::Vec::new()
                };
                return Err(FailedPopulate::new(
                    crate::populate::PopulateError::NoMemory(
                        crate::populate::PopulateStage::MapPage,
                    ),
                    rollback_tables,
                    pt_frames,
                ));
            }
        }
    }

    Ok(pt_frames)
}

/// Unmap all present leaves in `[base, base + len)`, perform cross-CPU TLB
/// shootdown BEFORE releasing `PAGE_REF_COUNT`, and batch-free last-reference
/// Striped per-span serialization locks so two processes concurrently unmapping
/// the same intact forked 2 MiB huge page cannot interleave their 512-subpage
/// `PAGE_REF_COUNT.release()` loops into two bogus partial releases.
static HUGE_SPAN_RELEASE_LOCKS: [spin::Mutex<()>; 16] = [const { spin::Mutex::new(()) }; 16];

/// Release `PAGE_REF_COUNT` for an intact 2 MiB contiguous huge-page span
/// strictly after its cross-CPU TLB shootdown has completed (zero heap
/// allocation, shared by `sys_munmap_impl`, `unmap_vma_pt_range`, and
/// `free_address_space`):
/// - Serializes the 512-subpage refcount release per physical 2 MiB span so
///   concurrent parent/child unmaps resolve cleanly as `(0, 512)` rather than
///   split halves.
/// - All 512 subpages reach final release -> scrub & return to `POOL_2M` when
///   tracked/below `target_nr`, otherwise free all 512 subpages to buddy.
/// - Zero subpages reach final release -> another intact 2 MiB mapping still
///   owns the span; leave `POOL_2M.checked_out` untouched.
/// - Partial release (`0 < freed < 512`) -> mark span split and free only the
///   released subset to buddy.
pub(crate) fn release_contiguous_2m_huge_span(base_phys: u64) {
    use x86_64::structures::paging::PhysFrame;
    use x86_64::PhysAddr;

    let mut freed_mask = [0u64; 8];
    let mut freed_count = 0usize;
    {
        let stripe = ((base_phys >> 21) as usize) & (HUGE_SPAN_RELEASE_LOCKS.len() - 1);
        let _span_guard = HUGE_SPAN_RELEASE_LOCKS[stripe].lock();
        for i in 0..mm::HUGE_PAGE_2M_PAGES {
            let phys_addr = (base_phys + (i as u64) * 4096) as usize;
            if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                freed_mask[i / 64] |= 1u64 << (i % 64);
                freed_count += 1;
            }
        }
    }

    if freed_count == mm::HUGE_PAGE_2M_PAGES {
        let first_frame = PhysFrame::containing_address(PhysAddr::new(base_phys));
        // SAFETY: all 512 subpages reached final refcount release strictly after
        // cross-CPU TLB shootdown, granting exclusive ownership of `base_phys`.
        if !unsafe { mm::hugetlb::try_return_used_2m_hugepage(first_frame) } {
            unsafe { mm::hugetlb::free_2m_used_span(base_phys) };
        }
    } else if freed_count > 0 {
        let _ = mm::hugetlb::notify_2m_hugepage_split(base_phys);
        let mut free_batch = [PhysFrame::containing_address(PhysAddr::new(0));
            crate::populate::POPULATE_CHUNK_PAGES];
        let mut free_len = 0usize;
        for i in 0..mm::HUGE_PAGE_2M_PAGES {
            if (freed_mask[i / 64] & (1u64 << (i % 64))) != 0 {
                free_batch[free_len] =
                    PhysFrame::containing_address(PhysAddr::new(base_phys + (i as u64) * 4096));
                free_len += 1;
                if free_len == free_batch.len() {
                    mm::buddy_allocator::free_physical_pages_batch(&free_batch);
                    free_len = 0;
                }
            }
        }
        if free_len > 0 {
            mm::buddy_allocator::free_physical_pages_batch(&free_batch[..free_len]);
        }
    }
}

/// Unmap all user leaves in `[base, base + len)`, flush TLBs, and free
/// data frames outside `PT_LOCK`. Optionally prunes empty intermediate PT/PD
/// tables (caller must reconcile and free reclaimed table frames after Phase 3).
///
/// Pre-splits at most two partial boundary 2 MiB huge pages BEFORE clearing
/// any leaf so mid-unmap OOM cannot leak frames or skip TLB shootdowns.
fn unmap_vma_pt_range(
    base: usize,
    len: usize,
    prune_tables: bool,
) -> Result<(usize, vec::Vec<x86_64::structures::paging::PhysFrame>), SyscallError> {
    unmap_vma_pt_range_with_sfp(base, len, prune_tables, None)
}

fn unmap_vma_pt_range_with_sfp(
    base: usize,
    len: usize,
    prune_tables: bool,
    sfp_anchor: Option<(&crate::process::SharedFilePages, usize, u64)>,
) -> Result<(usize, vec::Vec<x86_64::structures::paging::PhysFrame>), SyscallError> {
    use mm::memory::FrameAllocator;
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{PageTableFlags, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    split_partial_boundary_huge_pages_current(base, len)?;

    const UNMAP_INLINE_CAP: usize = crate::populate::POPULATE_CHUNK_PAGES;
    struct UnmappedBuf {
        inline: [PhysFrame; UNMAP_INLINE_CAP],
        inline_len: usize,
        overflow: vec::Vec<PhysFrame>,
        huge_contig_base: u64,
        huge_contig_len: usize,
    }

    let mut all_table_frames: vec::Vec<PhysFrame> = vec::Vec::new();
    let mut total_removed_leaves = 0usize;
    let mut chunk_off = 0usize;
    let track_dirty = sfp_anchor.is_some();
    while chunk_off < len {
        let chunk_base = base + chunk_off;
        // Align chunk end to the next 2 MiB boundary so wholly-covered interior
        // 2 MiB huge pages are never skipped by `unmap_user_range_with_flags_no_flush`.
        let next_2m =
            (chunk_base & !(mm::HUGE_PAGE_2M_SIZE - 1)).saturating_add(mm::HUGE_PAGE_2M_SIZE);
        let chunk_len = (len - chunk_off).min(next_2m - chunk_base);

        let (unmapped, chunk_removed, dirty_bitmap, any_dirty) = unsafe {
            with_current_manager(
                VirtAddr::new(0),
                |manager| -> (UnmappedBuf, usize, [u64; 8], bool) {
                    let mut frame_alloc = FrameAllocator::new();
                    let pages = chunk_len / 0x1000;
                    let mut unmapped = UnmappedBuf {
                        inline: [PhysFrame::containing_address(PhysAddr::new(0)); UNMAP_INLINE_CAP],
                        inline_len: 0,
                        overflow: vec::Vec::new(),
                        huge_contig_base: 0,
                        huge_contig_len: 0,
                    };
                    let track_huge_contig = chunk_len == mm::HUGE_PAGE_2M_SIZE;
                    if !track_huge_contig && pages > UNMAP_INLINE_CAP {
                        let _ = unmapped.overflow.try_reserve(pages - UNMAP_INLINE_CAP);
                    }

                    let mut dirty_bitmap = [0u64; 8];
                    let mut any_dirty = false;
                    let mut removed_leaf = false;
                    let mut removed_leaf_count = 0usize;
                    let mut huge_contig_broken = !track_huge_contig;
                    manager.unmap_user_range_with_flags_no_flush(
                        VirtAddr::new(chunk_base as u64),
                        chunk_len,
                        |page, frame, leaf_flags| {
                            removed_leaf = true;
                            removed_leaf_count += 1;
                            if track_dirty && leaf_flags.contains(PageTableFlags::DIRTY) {
                                let page_va = page.start_address().as_u64() as usize;
                                let bit_idx = page_va.saturating_sub(chunk_base) / 0x1000;
                                if bit_idx < 512 {
                                    dirty_bitmap[bit_idx / 64] |= 1u64 << (bit_idx % 64);
                                    any_dirty = true;
                                }
                            }
                            let f_phys = frame.start_address().as_u64();
                            if !huge_contig_broken {
                                if unmapped.huge_contig_len == 0 {
                                    if (f_phys & ((mm::HUGE_PAGE_2M_SIZE as u64) - 1)) == 0 {
                                        unmapped.huge_contig_base = f_phys;
                                        unmapped.huge_contig_len = 1;
                                        return;
                                    }
                                    huge_contig_broken = true;
                                } else if f_phys
                                    == unmapped.huge_contig_base
                                        + (unmapped.huge_contig_len as u64) * 4096
                                    && unmapped.huge_contig_len < mm::HUGE_PAGE_2M_PAGES
                                {
                                    unmapped.huge_contig_len += 1;
                                    return;
                                } else {
                                    huge_contig_broken = true;
                                    let prefix_base = unmapped.huge_contig_base;
                                    let prefix_len = unmapped.huge_contig_len;
                                    unmapped.huge_contig_base = 0;
                                    unmapped.huge_contig_len = 0;
                                    let mut prefix_flushed = false;
                                    for i in 0..prefix_len {
                                        let pf = PhysFrame::containing_address(
                                            x86_64::PhysAddr::new(prefix_base + (i as u64) * 4096),
                                        );
                                        if unmapped.inline_len < UNMAP_INLINE_CAP {
                                            unmapped.inline[unmapped.inline_len] = pf;
                                            unmapped.inline_len += 1;
                                        } else if unmapped.overflow.try_reserve(1).is_ok() {
                                            unmapped.overflow.push(pf);
                                        } else {
                                            if !prefix_flushed {
                                                mm::flush_current_as_range(
                                                    VirtAddr::new(chunk_base as u64),
                                                    chunk_len,
                                                );
                                                prefix_flushed = true;
                                            }
                                            let pa = pf.start_address().as_u64() as usize;
                                            if PAGE_REF_COUNT.release(pa).should_free_unmapped() {
                                                frame_alloc.deallocate_frame(pf);
                                            }
                                        }
                                    }
                                }
                            }
                            if unmapped.inline_len < UNMAP_INLINE_CAP {
                                unmapped.inline[unmapped.inline_len] = frame;
                                unmapped.inline_len += 1;
                            } else if unmapped.overflow.try_reserve(1).is_ok() {
                                unmapped.overflow.push(frame);
                            } else {
                                mm::flush_current_as_page(page.start_address());
                                let phys_addr = frame.start_address().as_u64() as usize;
                                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                                    frame_alloc.deallocate_frame(frame);
                                }
                            }
                        },
                    );

                    // Pass `all_table_frames` directly so OOM reservation failures
                    // leave empty tables safely attached instead of freeing frames
                    // outside `reclaim_pt_charges`.
                    let pruned_any = if prune_tables {
                        manager.prune_empty_tables_in_range_no_flush(
                            VirtAddr::new(chunk_base as u64),
                            chunk_len,
                            &mut all_table_frames,
                        )
                    } else {
                        false
                    };

                    if removed_leaf || pruned_any {
                        if pruned_any {
                            mm::flush_current_as_all();
                        } else {
                            mm::flush_current_as_range(VirtAddr::new(chunk_base as u64), chunk_len);
                        }
                    }

                    (unmapped, removed_leaf_count, dirty_bitmap, any_dirty)
                },
            )
        };

        if any_dirty {
            if let Some((sfp, vma_base, vma_file_offset)) = sfp_anchor {
                sfp.mark_dirty_from_bitmap(vma_base, vma_file_offset, chunk_base, &dirty_bitmap);
            }
        }

        total_removed_leaves += chunk_removed;

        if unmapped.huge_contig_len == mm::HUGE_PAGE_2M_PAGES
            && unmapped.inline_len == 0
            && unmapped.overflow.is_empty()
        {
            release_contiguous_2m_huge_span(unmapped.huge_contig_base);
        } else {
            let mut free_batch =
                [PhysFrame::containing_address(PhysAddr::new(0)); UNMAP_INLINE_CAP];
            let mut free_len = 0usize;
            for i in 0..unmapped.huge_contig_len {
                let frame = PhysFrame::containing_address(PhysAddr::new(
                    unmapped.huge_contig_base + (i as u64) * 4096,
                ));
                let phys_addr = frame.start_address().as_u64() as usize;
                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                    free_batch[free_len] = frame;
                    free_len += 1;
                    if free_len == UNMAP_INLINE_CAP {
                        mm::buddy_allocator::free_physical_pages_batch(&free_batch);
                        free_len = 0;
                    }
                }
            }
            for &frame in unmapped.inline[..unmapped.inline_len]
                .iter()
                .chain(unmapped.overflow.iter())
            {
                let phys_addr = frame.start_address().as_u64() as usize;
                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                    free_batch[free_len] = frame;
                    free_len += 1;
                    if free_len == UNMAP_INLINE_CAP {
                        mm::buddy_allocator::free_physical_pages_batch(&free_batch);
                        free_len = 0;
                    }
                }
            }
            if free_len > 0 {
                mm::buddy_allocator::free_physical_pages_batch(&free_batch[..free_len]);
            }
        }

        chunk_off += chunk_len;
        if chunk_off < len {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok((total_removed_leaves, all_table_frames))
}

/// Evict any existing `mmap_regions` overlapping `[base, base + length_aligned)`
/// before a `MAP_FIXED` mapping is installed. Protects the reserved user-stack
/// window, active `brk`, and untracked ELF image pages.
fn evict_map_fixed_overlaps(
    process: &ProcessArc,
    pid: ProcessId,
    base: usize,
    length_aligned: usize,
) -> Result<(), SyscallError> {
    let _ = evict_map_fixed_overlaps_with_uffd(process, pid, base, length_aligned, None)?;
    Ok(())
}

/// Evict any existing `mmap_regions` overlapping `[base, base + length_aligned)`
/// before a `MAP_FIXED` / `MREMAP_FIXED` mapping is installed. When
/// `extra_live_uffd` is `Some((src_start, src_end))` (disjoint from
/// `[base, base + length_aligned)`), UFFD removal for BOTH destination eviction
/// and the caller's subsequent source relocation is pre-admitted and serialized
/// under ONE [`crate::process::UffdEvictGuard`] before mutating destination VMAs.
fn evict_map_fixed_overlaps_with_uffd(
    process: &ProcessArc,
    _pid: ProcessId,
    base: usize,
    length_aligned: usize,
    extra_live_uffd: Option<(usize, usize)>,
) -> Result<Option<PreallocatedUffdTx>, SyscallError> {
    if base & 0xfff != 0 {
        return Err(SyscallError::EINVAL);
    }
    if base < crate::usercopy::MMAP_MIN_ADDR {
        return Err(SyscallError::EPERM);
    }
    let end = base
        .checked_add(length_aligned)
        .filter(|&e| e <= MMAP_USER_SPACE_MAX)
        .ok_or(SyscallError::ENOMEM)?;

    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if base < win_end && end > win_start {
        return Err(SyscallError::ENOMEM);
    }

    let mut prepared_split_sfps = prepare_split_pinned_file_sfps(process, base, end)?;
    let mut retired_split_sfps: [Option<crate::process::SharedFilePagesArc>; 2] = [None, None];
    let (
        tgid,
        mm_root_phys,
        mm_arc,
        live_unmap,
        fast_removed_files,
        fast_removed_shared,
        fast_retired_uffd,
        fast_uffd_removed,
        mut live_uffd_woken,
        mut live_uffd_retired,
        _live_uffd_evict_guard,
    ) = {
        let proc = process.lock();
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();
        if mm.is_range_sealed(base, end) {
            return Err(SyscallError::EPERM);
        }
        if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, base, end) {
            return Err(SyscallError::EBUSY);
        }

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        if mm.brk_grow_resv_lo < mm.brk_grow_resv_hi
            && base < mm.brk_grow_resv_hi
            && end > mm.brk_grow_resv_lo
        {
            return Err(SyscallError::ENOMEM);
        }
        if mm.brk > mm.brk_start && base < mm.brk && end > mm.brk_start {
            return Err(SyscallError::ENOMEM);
        }
        // Reject MAP_FIXED / SHM_REMAP ranges overlapping any recorded ELF /
        // dynamic-linker PT_LOAD segment BEFORE splitting or evicting existing
        // VMAs so a failing call never destroys the caller's prior mapping.
        if mm.has_elf_segment_overlap(base, end) {
            return Err(SyscallError::ENOMEM);
        }

        // Inspect all overlapping VMAs AND verify no untracked ELF/kernel-owned
        // leaf PTE exists in any uncovered sub-gap of `[base, end)`.
        let mut overlaps: mm::AdmittedVec<(usize, MmapEntry)> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..base).next_back() {
            let plen = mmap_region_len(pe);
            let pend = pb.checked_add(plen).ok_or(SyscallError::EFAULT)?;
            if plen > 0 && pend > base {
                overlaps
                    .try_push((pb, pe))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        for (&rb, &re) in mm.mmap_regions.range(base..end) {
            let rlen = mmap_region_len(re);
            let _ = rb.checked_add(rlen).ok_or(SyscallError::EFAULT)?;
            overlaps
                .try_push((rb, re))
                .map_err(|_| SyscallError::ENOMEM)?;
        }

        // Reject transient or partially-overlapped shared VMAs before any mutation.
        let mut cursor = base;
        for &(rb, re) in overlaps.as_slice() {
            if re.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            let rlen = mmap_region_len(re);
            let rend = rb.saturating_add(rlen);
            if re.is_shared() && !re.is_file() && (rb < base || rend > end) {
                return Err(SyscallError::EOPNOTSUPP);
            }
            if rb > cursor {
                let gap_len = rb - cursor;
                if mm::page_table::first_occupied_user_page(cursor as u64, gap_len as u64).is_some()
                {
                    return Err(SyscallError::ENOMEM);
                }
            }
            cursor = cursor.max(rend.min(end));
        }
        if cursor < end {
            let gap_len = end - cursor;
            if mm::page_table::first_occupied_user_page(cursor as u64, gap_len as u64).is_some() {
                return Err(SyscallError::ENOMEM);
            }
        }

        if overlaps.is_empty() {
            let extra_tx = if let Some(extra_range) = extra_live_uffd {
                if let Some(prepared) = mm.try_prepare_remove_uffd_ranges(&[], &[extra_range])? {
                    let (_, _, woken, retired, evict_guard) =
                        mm.commit_prepared_uffd_removal(prepared, &mm_arc);
                    Some(PreallocatedUffdTx {
                        woken,
                        retired,
                        _evict_guard: evict_guard,
                    })
                } else {
                    Some(PreallocatedUffdTx {
                        woken: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                        retired: mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                        _evict_guard: mm.try_arm_uffd_register_inhibit(&mm_arc)?,
                    })
                }
            } else {
                None
            };
            drop(mm);
            drop(proc);
            return Ok(extra_tx);
        }

        // Pre-admit and preallocate all retirement vectors (including any
        // replacement `uffd_ranges`, live split capacity, and wakeup/retirement
        // buffers) from the already-inspected overlap set BEFORE splitting
        // boundaries or mutating `mm` so neither fast nor live cleanup ignores
        // a fallible reservation or fails mid-eviction.
        let mut file_overlap_cap = 0usize;
        let mut shared_overlap_cap = 0usize;
        let mut fast_uffd_clip_ranges: mm::AdmittedVec<(usize, usize)> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        let mut live_uffd_clip_ranges: mm::AdmittedVec<(usize, usize)> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        for &(rb, re) in overlaps.as_slice() {
            if re.is_file() {
                file_overlap_cap += 1;
            }
            if re.is_shared() {
                shared_overlap_cap += 1;
            }
            if !mm.uffd_ranges.is_empty() {
                let clip_start = rb.max(base);
                let clip_end = rb.saturating_add(mmap_region_len(re)).min(end);
                if clip_start < clip_end {
                    let no_live_ptes = re.is_prot_none() || (re.is_unfaulted() && !re.is_shared());
                    if no_live_ptes {
                        fast_uffd_clip_ranges
                            .try_push((clip_start, clip_end))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    } else {
                        live_uffd_clip_ranges
                            .try_push((clip_start, clip_end))
                            .map_err(|_| SyscallError::ENOMEM)?;
                    }
                }
            }
        }
        if let Some((extra_start, extra_end)) = extra_live_uffd {
            if !mm.uffd_ranges.is_empty() && extra_start < extra_end {
                live_uffd_clip_ranges
                    .try_push((extra_start, extra_end))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        let mut prepared_uffd_removal = mm.try_prepare_remove_uffd_ranges(
            fast_uffd_clip_ranges.as_slice(),
            live_uffd_clip_ranges.as_slice(),
        )?;
        drop(fast_uffd_clip_ranges);
        drop(live_uffd_clip_ranges);
        if extra_live_uffd.is_some() {
            if let Some(ref mut prepared) = prepared_uffd_removal {
                // Fast-only destination UFFD removal (`fast_woken_cap > 0 &&
                // live_overlap_cap == 0`) must STILL arm `UffdEvictGuard` so
                // an initially-unregistered MREMAP_FIXED source stays protected
                // against concurrent `UFFDIO_REGISTER` until Phase 1 claims it.
                prepared.require_inhibit();
            } else if !mm.can_arm_uffd_evict_inhibit() {
                return Err(SyscallError::EAGAIN);
            }
        }
        let mut fast_remove: mm::AdmittedVec<(usize, usize, usize)> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        fast_remove
            .try_reserve_exact(overlaps.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut live_unmap: mm::AdmittedVec<(
            usize,
            usize,
            usize,
            Option<(crate::process::SharedFilePagesArc, u64)>,
        )> = mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        live_unmap
            .try_reserve_exact(overlaps.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut fast_removed_files: mm::AdmittedVec<crate::process::FileMmapRegion> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        fast_removed_files
            .try_reserve_exact(file_overlap_cap)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut fast_removed_shared: mm::AdmittedVec<Arc<crate::fork::SharedAnonRegion>> =
            mm::AdmittedVec::new(mm::HeapClass::CoreProcess);
        fast_removed_shared
            .try_reserve_exact(shared_overlap_cap)
            .map_err(|_| SyscallError::ENOMEM)?;

        // Sample the resident high-water mark once before evicting overlaps so
        // MAP_FIXED replacement (e.g. with PROT_NONE) preserves peak `ru_maxrss`.
        let _ = mm.sample_hiwater_rss();
        split_mmap_boundaries_with_sfps(
            &mut mm,
            base,
            end,
            true,
            Some(&mut prepared_split_sfps),
            &mut retired_split_sfps,
        )?;

        for (&rb, &re) in mm.mmap_regions.range(base..end) {
            let rlen = mmap_region_len(re);
            let rflags = re.flags();
            let no_live_ptes = re.is_prot_none() || (re.is_unfaulted() && !re.is_shared());
            if no_live_ptes {
                debug_assert!(fast_remove.len() < fast_remove.capacity());
                fast_remove
                    .push_reserved((rb, rlen, rflags))
                    .map_err(|_| SyscallError::ENOMEM)?;
            } else {
                // N-20: Capture shared file pages + file_offset so we harvest PTE
                // dirty bits before `unmap_vma_pt_range` tears down the page tables.
                let sfp_info = if (rflags & (MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE))
                    == (MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE)
                {
                    mm.file_regions.get(&rb).and_then(|fr| {
                        fr.shared_pages
                            .as_ref()
                            .map(|sp| (Arc::clone(sp), fr.file_offset))
                    })
                } else {
                    None
                };
                debug_assert!(live_unmap.len() < live_unmap.capacity());
                live_unmap
                    .push_reserved((rb, rlen, rflags, sfp_info))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }

        let cgroup_id = proc.cgroup_id;
        for &(rb, rlen, rflags) in fast_remove.as_slice() {
            if mm.mmap_regions.remove(&rb).is_some() {
                mm.clear_huge_policy_range(rb, rb.saturating_add(rlen));
                mm.clear_madv_flags_range(rb, rb.saturating_add(rlen));
                mm.clear_mbind_policies_range(rb, rb.saturating_add(rlen));
                if (rflags & MMAP_REGION_FLAG_SHARED) != 0 {
                    if let Some(sr) = mm.shared_regions.remove(&rb) {
                        if let Err(sr) = fast_removed_shared.push_reserved(sr) {
                            debug_assert!(
                                false,
                                "fast_removed_shared pre-reserved to shared_overlap_cap"
                            );
                            drop(sr);
                        }
                    }
                }
                if (rflags & MMAP_REGION_FLAG_FILE) != 0 {
                    if let Some(fr) = mm.file_regions.remove(&rb) {
                        if let Err(fr) = fast_removed_files.push_reserved(fr) {
                            debug_assert!(
                                false,
                                "fast_removed_files pre-reserved to file_overlap_cap"
                            );
                            drop(fr);
                        }
                    }
                }
                if (rflags & MMAP_REGION_FLAG_MLOCKED) != 0 {
                    mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(rlen as u64);
                }
                if (rflags & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED)) == 0 {
                    mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(rlen as u64);
                    cgroup::uncharge_memory(cgroup_id, rlen as u64);
                }
            }
        }
        if !fast_remove.is_empty() {
            mm.invalidate_lazy_anon_cache();
            mm.reclaim_empty_shared_fault_pt_capacity();
        }

        for &(rb, rlen, rflags, _) in live_unmap.as_slice() {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                *slot = MmapEntry::from_len_flags(rlen, rflags).with_pending_unmap();
            } else {
                debug_assert!(false, "live_unmap key missing from mmap_regions");
            }
        }

        let (
            fast_retired_uffd,
            fast_uffd_removed,
            live_uffd_woken,
            live_uffd_retired,
            live_uffd_evict_guard,
        ) = match prepared_uffd_removal {
            Some(prepared) => mm.commit_prepared_uffd_removal(prepared, &mm_arc),
            None => {
                // When `extra_live_uffd` is present (`MREMAP_FIXED`), always
                // arm an `UffdEvictGuard` even if no registrations overlapped
                // at preflight so no concurrent `UFFDIO_REGISTER` can install
                // a registration on the source before Phase 1 claims it.
                let guard = if extra_live_uffd.is_some() {
                    match mm.try_arm_uffd_register_inhibit(&mm_arc) {
                        Ok(guard) => guard,
                        Err(_) => {
                            debug_assert!(
                                false,
                                "can_arm_uffd_evict_inhibit prechecked under the same MmLock"
                            );
                            crate::process::UffdEvictGuard::empty()
                        }
                    }
                } else {
                    crate::process::UffdEvictGuard::empty()
                };
                (
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    mm::AdmittedVec::new(mm::HeapClass::CoreProcess),
                    guard,
                )
            }
        };

        drop(mm);
        (
            tgid,
            mm_root_phys,
            mm_arc,
            live_unmap,
            fast_removed_files,
            fast_removed_shared,
            fast_retired_uffd,
            fast_uffd_removed,
            live_uffd_woken,
            live_uffd_retired,
            live_uffd_evict_guard,
        )
    };
    drop(retired_split_sfps);
    drop(prepared_split_sfps);
    drop(fast_retired_uffd);
    for fr in fast_removed_files.iter() {
        fr.stage_dirty_shared_pages();
    }
    drop(fast_removed_files);
    let mut fast_removed_shared = fast_removed_shared;
    while let Some(sr) = fast_removed_shared.pop() {
        crate::fork::SharedAnonRegion::drop_preemptible(sr);
    }
    for (uffd, ustart, uend) in fast_uffd_removed.as_slice() {
        uffd.wake_range(*ustart, uend.saturating_sub(*ustart));
    }

    for idx in 0..live_unmap.len() {
        let (vma_base, vma_len, vma_flags, ref sfp_info) = live_unmap[idx];
        // P0-2 / Round-5 P0-3: Disarm and restore any uprobes in this `PENDING_UNMAP`
        // range BEFORE `unmap_vma_pt_range_with_sfp` unmaps PTEs and frees physical frames.
        crate::probes::cleanup_uprobes_for_range(
            tgid,
            mm_root_phys,
            vma_base,
            vma_base.saturating_add(vma_len),
            true,
        );
        let (removed_leaf_count, mut table_frames) = match unmap_vma_pt_range_with_sfp(
            vma_base,
            vma_len,
            true,
            sfp_info
                .as_ref()
                .map(|(sfp, file_offset)| (sfp.as_ref(), vma_base, *file_offset)),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                // Pre-split failed before any leaves of this or subsequent VMAs were cleared;
                // clear PENDING_UNMAP on every remaining claimed VMA so none wedge.
                let mut mm = mm_arc.lock();
                for &(rb, rlen, rflags, _) in &live_unmap[idx..] {
                    if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                        *slot = MmapEntry::from_len_flags(rlen, rflags);
                    }
                }
                drop(mm);
                return Err(e);
            }
        };
        let (shared_region, file_region, retired_empty_uffd) = {
            let proc = process.lock();
            let mut mm = mm_arc.lock();
            let cgroup_id = proc.cgroup_id;
            let was_present = mm.mmap_regions.remove(&vma_base).is_some();
            let retired_empty_uffd = if was_present {
                mm.clear_huge_policy_range(vma_base, vma_base.saturating_add(vma_len));
                mm.clear_madv_flags_range(vma_base, vma_base.saturating_add(vma_len));
                mm.clear_mbind_policies_range(vma_base, vma_base.saturating_add(vma_len));
                mm.commit_preallocated_uffd_range_removal(
                    vma_base,
                    vma_base.saturating_add(vma_len),
                    None,
                    &mut live_uffd_woken,
                    &mut live_uffd_retired,
                );
                if extra_live_uffd.is_none() && !mm.has_uffd_inhibit() {
                    mm.uffd_ranges.take_empty_capacity()
                } else {
                    None
                }
            } else {
                None
            };
            let shared_region = if (vma_flags & MMAP_REGION_FLAG_SHARED) != 0 {
                mm.shared_regions.remove(&vma_base)
            } else {
                None
            };
            let file_region = if (vma_flags & MMAP_REGION_FLAG_FILE) != 0 {
                mm.file_regions.remove(&vma_base)
            } else {
                None
            };
            if was_present && (vma_flags & MMAP_REGION_FLAG_MLOCKED) != 0 {
                mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(vma_len as u64);
            }
            if was_present
                && (vma_flags & (MMAP_REGION_FLAG_PROT_NONE | MMAP_REGION_FLAG_SHARED)) == 0
            {
                mm.vm_charged_bytes = mm.vm_charged_bytes.saturating_sub(vma_len as u64);
                if (vma_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 && removed_leaf_count > 0 {
                    mm.lazy_anon_resident_bytes = mm
                        .lazy_anon_resident_bytes
                        .saturating_sub((removed_leaf_count as u64).saturating_mul(0x1000));
                } else if removed_leaf_count > 0
                    && file_region
                        .as_ref()
                        .is_some_and(|fr| !fr.shared && fr.is_demand_paged())
                {
                    mm.private_file_resident_pages = mm
                        .private_file_resident_pages
                        .saturating_sub(removed_leaf_count as u32);
                }
                cgroup::uncharge_memory(cgroup_id, vma_len as u64);
            } else if was_present
                && (vma_flags & MMAP_REGION_FLAG_SHARED) != 0
                && (vma_flags & MMAP_REGION_FLAG_PROT_NONE) == 0
                && removed_leaf_count > 0
            {
                if file_region.as_ref().is_some_and(|fr| {
                    fr.shared && fr.shared_pages.is_none() && fr.backing.mmio_phys_range().is_none()
                }) {
                    let demand_bytes = (removed_leaf_count as u64).saturating_mul(0x1000);
                    mm.elf_charged_bytes = mm.elf_charged_bytes.saturating_sub(demand_bytes);
                    cgroup::uncharge_memory(cgroup_id, demand_bytes);
                } else if file_region.as_ref().is_some_and(|fr| {
                    fr.shared
                        && fr
                            .shared_pages
                            .as_ref()
                            .is_some_and(|sfp| sfp.fault_on_access)
                }) {
                    mm.shared_fault_resident_pages = mm
                        .shared_fault_resident_pages
                        .saturating_sub(removed_leaf_count as u32);
                }
            }
            if mm.pt_ledger_authoritative {
                let pt_freed =
                    mm.reclaim_pt_charges(table_frames.iter().map(|f| f.start_address().as_u64()));
                if pt_freed > 0 {
                    mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(pt_freed);
                    cgroup::uncharge_memory(cgroup_id, pt_freed);
                }
            }
            if was_present {
                mm.invalidate_lazy_anon_cache();
            }
            mm.reclaim_empty_shared_fault_pt_capacity();
            (shared_region, file_region, retired_empty_uffd)
        };
        drop(retired_empty_uffd);
        {
            let mut fa = mm::memory::FrameAllocator::new();
            for f in table_frames.drain(..) {
                fa.deallocate_frame(f);
            }
        }
        if let Some(sr) = shared_region {
            crate::fork::SharedAnonRegion::drop_preemptible(sr);
        }
        if let Some(ref fr) = file_region {
            fr.stage_dirty_shared_pages();
        }
        drop(file_region);
        for (uffd, ustart, uend) in live_uffd_woken.as_slice() {
            uffd.wake_range(*ustart, uend.saturating_sub(*ustart));
        }
        live_uffd_woken.clear_retaining_capacity();
        live_uffd_retired.clear_retaining_capacity();
    }
    if extra_live_uffd.is_some() {
        debug_assert!(
            _live_uffd_evict_guard.is_armed(),
            "MREMAP_FIXED preallocated UFFD transaction must always hold an armed UffdEvictGuard"
        );
        Ok(Some(PreallocatedUffdTx {
            woken: live_uffd_woken,
            retired: live_uffd_retired,
            _evict_guard: _live_uffd_evict_guard,
        }))
    } else {
        drop(_live_uffd_evict_guard);
        Ok(None)
    }
}

/// The mappings outlive a failed mlock. Both callers keep the ledger across
/// every VMA, including the last, partially installed chunk.
#[derive(Default)]
struct MlockPopulation {
    anon_pages: usize,
    pt_frames: vec::Vec<x86_64::structures::paging::PhysFrame>,
    unledgered_pt_frames: usize,
}

impl MlockPopulation {
    /// Fold the recorder outside PT_LOCK before propagating a mapping error.
    fn finish_anon_chunk(
        &mut self,
        mapped: usize,
        tables: vec::Vec<x86_64::structures::paging::PhysFrame>,
        result: Result<(), SyscallError>,
    ) -> Result<(), SyscallError> {
        self.anon_pages = self.anon_pages.saturating_add(mapped);
        if self.pt_frames.try_reserve(tables.len()).is_ok() {
            self.pt_frames.extend(tables);
        } else {
            self.unledgered_pt_frames = self.unledgered_pt_frames.saturating_add(tables.len());
        }
        result
    }

    /// Called once under the process and mm locks on both success and failure.
    /// The anonymous VMA already owns its data charge. Only the page tables
    /// need an additional cgroup charge.
    fn account(&self, mm: &mut crate::process::MmState, cgroup_id: cgroup::CgroupId) {
        mm.lazy_anon_resident_bytes = mm
            .lazy_anon_resident_bytes
            .saturating_add((self.anon_pages as u64).saturating_mul(0x1000));
        let count = self
            .pt_frames
            .len()
            .saturating_add(self.unledgered_pt_frames);
        if count == 0 {
            return;
        }
        cgroup::charge_memory_forced(cgroup_id, (count as u64).saturating_mul(0x1000));
        mm.record_pt_charge(&self.pt_frames);
        if self.unledgered_pt_frames > 0 {
            let bytes = (self.unledgered_pt_frames as u64).saturating_mul(0x1000);
            mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_add(bytes);
            mm.pt_inherited_bytes = mm.pt_inherited_bytes.saturating_add(bytes);
            mm.pt_ledger_authoritative = true;
        }
    }
}

/// Populate any absent pages inside `[base, base + len)` with freshly zeroed
/// frames (used by `sys_mlock` / `sys_mlockall(MCL_CURRENT)` on lazy anonymous VMAs).
fn populate_absent_pages_in_range(
    base: usize,
    len: usize,
    page_flags: x86_64::structures::paging::PageTableFlags,
    progress: &mut MlockPopulation,
) -> Result<(), SyscallError> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PhysFrame};
    use x86_64::VirtAddr;

    const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
    let total_pages = len / 0x1000;
    let mut cursor = 0usize;

    while cursor < total_pages {
        let batch = (total_pages - cursor).min(CHUNK);
        let mut absent_offsets = [0usize; CHUNK];
        let mut absent_len = 0usize;

        unsafe {
            with_current_manager(VirtAddr::new(0), |manager| {
                for i in 0..batch {
                    let va = base + (cursor + i) * 0x1000;
                    let virt = VirtAddr::new(va as u64);
                    if manager.translate_with_flags(virt).is_none()
                        && !manager
                            .read_raw_user_pte(virt)
                            .is_some_and(mm::page_table::is_swap_pte)
                    {
                        absent_offsets[absent_len] = va;
                        absent_len += 1;
                    }
                }
            });
        }

        if absent_len > 0 {
            // Allocate & zero frames outside PT_LOCK.
            let mut staged = [PhysFrame::containing_address(x86_64::PhysAddr::new(0)); CHUNK];
            let mut staged_len = 0usize;
            for slot in staged.iter_mut().take(absent_len) {
                let Some(frame) = mm::buddy_allocator::alloc_physical_pages(1) else {
                    if staged_len > 0 {
                        mm::buddy_allocator::free_physical_pages_batch(&staged[..staged_len]);
                    }
                    return Err(SyscallError::ENOMEM);
                };
                let virt = mm::phys_to_virt(frame.start_address());
                unsafe {
                    core::ptr::write_bytes(virt.as_mut_ptr::<u8>(), 0, 0x1000);
                }
                *slot = frame;
                staged_len += 1;
            }

            let mut recorder = RecordingFrameAllocator::new();
            let mut unused_start = staged_len;
            let map_res: Result<(), SyscallError> = unsafe {
                with_current_manager(VirtAddr::new(0), |manager| {
                    let mut next_frame = 0usize;
                    for &va in absent_offsets.iter().take(absent_len) {
                        let virt = VirtAddr::new(va as u64);
                        if manager.translate_with_flags(virt).is_some()
                            || manager
                                .read_raw_user_pte(virt)
                                .is_some_and(mm::page_table::is_swap_pte)
                        {
                            continue;
                        }
                        let frame = staged[next_frame];
                        let page = Page::containing_address(virt);
                        if manager
                            .map_page(page, frame, page_flags, &mut recorder)
                            .is_err()
                        {
                            unused_start = next_frame;
                            return Err(SyscallError::ENOMEM);
                        }
                        next_frame += 1;
                    }
                    unused_start = next_frame;
                    Ok(())
                })
            };
            if unused_start < staged_len {
                mm::buddy_allocator::free_physical_pages_batch(&staged[unused_start..staged_len]);
            }
            // The consumed prefix contains precisely the newly installed
            // frames, even when a concurrent fault filled some offsets.
            progress.finish_anon_chunk(unused_start, recorder.take_pt_frames(), map_res)?;
        }

        cursor += batch;
        if cursor < total_pages {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok(())
}

/// Populate absent pages of a demand-paged `MAP_PRIVATE` file VMA `[base, base + len)`
/// directly from `fr.backing`, recording every newly allocated intermediate PT frame
/// into `pt_frames_out` (or `unledgered_pt_frames` if vector reservation fails) even
/// when a mid-loop error aborts population.
/// Used by `mlock(2)` / `mlock2(2)` / `mlockall(MCL_CURRENT)` while the VMA holds
/// `PENDING_MPROTECT` outside `Process`/`MmState` locks.
fn populate_absent_file_pages_in_range(
    base: usize,
    len: usize,
    fr: &crate::process::FileMmapRegion,
    page_flags: x86_64::structures::paging::PageTableFlags,
    pt_frames_out: &mut vec::Vec<x86_64::structures::paging::PhysFrame>,
    unledgered_pt_frames: &mut usize,
    installed_out: &mut usize,
) -> Result<(), SyscallError> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::Page;
    use x86_64::VirtAddr;

    const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
    let total_pages = len / 0x1000;
    if total_pages == 0 {
        return Ok(());
    }
    let eof = fr.backing.file_size()?;
    let last_page_off = fr
        .file_offset
        .saturating_add(((total_pages - 1) as u64).saturating_mul(0x1000));
    if last_page_off >= eof {
        return Err(SyscallError::ENOMEM);
    }
    let mut cursor = 0usize;

    while cursor < total_pages {
        let batch = (total_pages - cursor).min(CHUNK);
        let mut absent_vas = [0usize; CHUNK];
        let mut absent_len = 0usize;

        unsafe {
            with_current_manager(VirtAddr::new(0), |manager| {
                for i in 0..batch {
                    let va = base + (cursor + i) * 0x1000;
                    let virt = VirtAddr::new(va as u64);
                    if manager.translate_with_flags(virt).is_none()
                        && !manager
                            .read_raw_user_pte(virt)
                            .is_some_and(mm::page_table::is_swap_pte)
                    {
                        absent_vas[absent_len] = va;
                        absent_len += 1;
                    }
                }
            });
        }

        for &va in absent_vas.iter().take(absent_len) {
            let page_file_off = fr.file_offset.saturating_add((va - base) as u64);
            if page_file_off >= eof {
                return Err(SyscallError::ENOMEM);
            }
            let Some(frame) = mm::buddy_allocator::alloc_physical_pages(1) else {
                return Err(SyscallError::ENOMEM);
            };
            let frame_virt = mm::phys_to_virt(frame.start_address());
            unsafe {
                core::ptr::write_bytes(frame_virt.as_mut_ptr::<u8>(), 0, 0x1000);
            }
            let copy_len = eof.saturating_sub(page_file_off).min(0x1000) as usize;
            // lint-repr-c-copy: allow (raw byte slice over freshly allocated 4 KiB page frame)
            let dst =
                unsafe { core::slice::from_raw_parts_mut(frame_virt.as_mut_ptr::<u8>(), copy_len) };
            let mut done = 0usize;
            while done < copy_len {
                let read_off = match page_file_off.checked_add(done as u64) {
                    Some(o) => o,
                    None => {
                        mm::buddy_allocator::free_physical_pages(frame, 1);
                        return Err(SyscallError::ENOMEM);
                    }
                };
                match fr.backing.read_at(read_off, &mut dst[done..]) {
                    Ok(0) => {
                        if done > 0 {
                            break;
                        }
                        mm::buddy_allocator::free_physical_pages(frame, 1);
                        return Err(SyscallError::ENOMEM);
                    }
                    Ok(n) if n <= copy_len - done => {
                        done += n;
                    }
                    Err(SyscallError::EINTR) => {
                        mm::buddy_allocator::free_physical_pages(frame, 1);
                        return Err(SyscallError::EINTR);
                    }
                    _ => {
                        mm::buddy_allocator::free_physical_pages(frame, 1);
                        return Err(SyscallError::ENOMEM);
                    }
                }
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);

            let mut recorder = RecordingFrameAllocator::new();
            let mut installed = false;
            let map_res: Result<(), SyscallError> = unsafe {
                with_current_manager(VirtAddr::new(0), |manager| {
                    let virt = VirtAddr::new(va as u64);
                    if manager.translate_with_flags(virt).is_some()
                        || manager
                            .read_raw_user_pte(virt)
                            .is_some_and(mm::page_table::is_swap_pte)
                    {
                        return Ok(());
                    }
                    let page = Page::containing_address(virt);
                    manager
                        .map_page(page, frame, page_flags, &mut recorder)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    installed = true;
                    Ok(())
                })
            };
            if !installed {
                mm::buddy_allocator::free_physical_pages(frame, 1);
            } else {
                *installed_out = installed_out.saturating_add(1);
            }
            let chunk_pt = recorder.take_pt_frames();
            if pt_frames_out.try_reserve(chunk_pt.len()).is_ok() {
                pt_frames_out.extend(chunk_pt);
            } else {
                *unledgered_pt_frames = unledgered_pt_frames.saturating_add(chunk_pt.len());
            }
            map_res?;
        }

        cursor += batch;
        if cursor < total_pages {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok(())
}

/// Check that `[start, end)` is completely covered by `mmap_regions` with no gaps
/// and no in-flight transient entries.
fn verify_vma_coverage(
    mm: &crate::process::MmState,
    start: usize,
    end: usize,
) -> Result<(), SyscallError> {
    match pending_vma_in_range(mm, start, end)? {
        Some(_) => Err(SyscallError::EBUSY),
        None => Ok(()),
    }
}

/// Return the first transient VMA base, or ENOMEM for a gap encountered
/// first. A base is only a hint for waiting, never permission to discard.
fn pending_vma_in_range(
    mm: &crate::process::MmState,
    start: usize,
    end: usize,
) -> Result<Option<usize>, SyscallError> {
    let mut covered = start;
    if let Some((&pb, &pe)) = mm.mmap_regions.range(..start).next_back() {
        let pend = pb.saturating_add(mmap_region_len(pe));
        if pend > start {
            if pe.has_transient() {
                return Ok(Some(pb));
            }
            covered = pend.min(end);
        }
    }
    for (&rb, &re) in mm.mmap_regions.range(start..end) {
        if rb > covered {
            return Err(SyscallError::ENOMEM);
        }
        if re.has_transient() {
            return Ok(Some(rb));
        }
        let rend = rb.saturating_add(mmap_region_len(re));
        if rend > covered {
            covered = rend.min(end);
        }
    }
    if covered < end {
        return Err(SyscallError::ENOMEM);
    }
    Ok(None)
}

/// `madvise(2)` - give advice about use of memory.
pub(super) fn sys_madvise(addr: usize, len: usize, advice: i32) -> SyscallResult {
    let cpu = cpu_local::current_cpu_id();
    let pid = crate::process::current_pid_on_cpu(cpu).ok_or(SyscallError::ESRCH)?;
    sys_madvise_on_cpu(cpu, pid, addr, len, advice)
}

pub(super) fn sys_madvise_on_cpu(
    cpu: usize,
    pid: ProcessId,
    addr: usize,
    len: usize,
    advice: i32,
) -> SyscallResult {
    if addr & 0xfff != 0 {
        return Err(SyscallError::EINVAL);
    }
    validate_madvise_advice(advice)?;
    if len == 0 {
        return Ok(0);
    }
    let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let end = addr
        .checked_add(len_aligned)
        .filter(|&e| e <= USER_SPACE_TOP)
        .ok_or(SyscallError::ENOMEM)?;

    if overlaps_immutable_reserved_window(addr, end) {
        return Err(SyscallError::EINVAL);
    }

    // Perf Phase 7: Fast zero-heap single-4K private anonymous `MADV_DONTNEED` path.
    // Preserves canonical lock order (`Process -> MmState -> AS_PT_LOCKS`),
    // single-page TLB flush, PAGE_REF_COUNT release, and lazy-anon accounting.
    if advice == MADV_DONTNEED && len_aligned == 0x1000 {
        let fast_unmapped: Option<
            Result<
                (
                    ProcessId,
                    u64,
                    Option<x86_64::structures::paging::PhysFrame>,
                ),
                SyscallError,
            >,
        > = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
            if Arc::strong_count(&proc.mm) != 1 {
                return None;
            }
            let tgid = proc.tgid;
            let mm_root_phys = proc.memory_space as u64;
            let mut mm = proc.mm.lock();
            if mm.fork_in_progress || mm.fork_waiters > 0 {
                // Fall through to the slow path, which waits cleanly via
                // `ForkInhibitGuard` instead of returning non-POSIX EAGAIN.
                return None;
            }
            if !mm.sealed_ranges.is_empty() && mm.is_range_sealed(addr, end) {
                return Some(Err(SyscallError::EPERM));
            }
            if crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end) {
                return Some(Err(SyscallError::EBUSY));
            }
            if mm.range_has_huge_policy(addr, end)
                || (mm.thp_huge_pages_count > 0 && current_as_va_has_huge_2m(addr))
            {
                return None;
            }
            let entry = *mm.mmap_regions.get(&addr)?;
            if mmap_region_len(entry) != 0x1000
                || entry.is_shared()
                || entry.is_file()
                || entry.is_prot_none()
                || entry.has_transient()
            {
                return None;
            }
            if entry.is_mlocked() {
                return Some(Err(SyscallError::EINVAL));
            }
            if entry.is_unfaulted() {
                return Some(Ok((tgid, mm_root_phys, None)));
            }
            if !entry.is_lazy_anon() && mm.reserve_shared_fault_pt(Some((addr, 0x1000))).is_err() {
                return Some(Err(SyscallError::ENOMEM));
            }
            let unmapped_frame = unsafe {
                mm::page_table::with_current_manager_opt_sync(x86_64::VirtAddr::new(0), |manager| {
                    // Clearing a leaf PTE never modifies lower-half PML4;
                    // skip redundant KPTI user-PML4 sync and PT empty scan.
                    (
                        manager.unmap_single_user_page_no_flush(x86_64::VirtAddr::new(addr as u64)),
                        false,
                    )
                })
            };
            let old_flags = entry.flags();
            let _ = mm.sample_hiwater_rss();
            if (old_flags & MMAP_REGION_FLAG_LAZY_ANON) == 0 {
                let prot_bits = old_flags
                    & (MMAP_REGION_FLAG_PROT_READ
                        | MMAP_REGION_FLAG_PROT_WRITE
                        | MMAP_REGION_FLAG_PROT_EXEC);
                if let Some(slot) = mm.mmap_regions.get_mut(&addr) {
                    *slot =
                        MmapEntry::from_len_flags(0x1000, prot_bits | MMAP_REGION_FLAG_LAZY_ANON);
                }
                mm.invalidate_lazy_anon_cache();
            } else if unmapped_frame.is_some() {
                mm.lazy_anon_resident_bytes = mm.lazy_anon_resident_bytes.saturating_sub(0x1000);
            }
            Some(Ok((tgid, mm_root_phys, unmapped_frame)))
        })
        .flatten();
        if let Some(res) = fast_unmapped {
            let (tgid, mm_root_phys, frame_opt) = res?;
            if let Some(frame) = frame_opt {
                mm::flush_current_as_page(x86_64::VirtAddr::new(addr as u64));
                // Round-4 P0-2 / Round-5 P0-3: Disarm any uprobe on this page BEFORE freeing the frame.
                crate::probes::cleanup_uprobes_for_range(
                    tgid,
                    mm_root_phys,
                    addr,
                    addr.saturating_add(0x1000),
                    false,
                );
                let phys_addr = frame.start_address().as_u64() as usize;
                if PAGE_REF_COUNT.release(phys_addr).should_free_unmapped() {
                    mm::buddy_allocator::free_physical_pages_batch(&[frame]);
                }
            }
            return Ok(0);
        }
    }

    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    madvise_slow(
        process,
        pid,
        addr,
        end,
        advice,
        crate::scheduler_hook::force_reschedule,
    )
}

// Bound full range walks separately from cheap probes of one busy VMA.
// Both budgets are per syscall, including repeated edits at different bases
// and inhibitor-wait yields.
const MADVISE_MAX_RECHECKS: usize = 128;
const MADVISE_MAX_YIELDS: usize = 4096;

#[inline]
fn madvise_abort_locked(proc: &crate::process::Process) -> bool {
    crate::process::wait_abort_locked(proc)
        || crate::signal::pending_fatal_signal_locked(proc).is_some()
}

#[inline]
fn madvise_should_abort(process: &ProcessArc) -> bool {
    let proc = process.lock();
    madvise_abort_locked(&proc)
}

/// Acquire both `fork_inhibit` and `swap_out_inhibit` atomically for
/// `MADV_DONTNEED` / `MADV_DONTNEED_LOCKED` without holding any locks,
/// inhibitors, or prepared split references across `reschedule()`, charging
/// every wait yield against the syscall-wide `yields` budget and aborting
/// promptly with `EINTR` on fatal exit, fatal signal, or exec handoff.
fn try_acquire_madvise_inhibits(
    process: &ProcessArc,
    yields: &mut usize,
    prepared_split_sfps: &mut PreparedSplitSfps,
    prepared_sfps_stale_retry: &mut bool,
    reschedule: &mut impl FnMut(),
) -> Result<(ForkInhibitGuard, SwapOutInhibitGuard), SyscallError> {
    loop {
        let mm_arc = {
            let proc = process.lock();
            if madvise_abort_locked(&proc) {
                return Err(SyscallError::EINTR);
            }
            Arc::clone(&proc.mm)
        };
        {
            let mut mm = mm_arc.lock();
            if !mm.fork_in_progress && mm.fork_waiters == 0 && !mm.swap_out_in_progress {
                mm.fork_inhibit = mm.fork_inhibit.saturating_add(1);
                mm.swap_out_inhibit = mm.swap_out_inhibit.saturating_add(1);
                drop(mm);
                return Ok((
                    ForkInhibitGuard(Arc::clone(&mm_arc)),
                    SwapOutInhibitGuard(mm_arc),
                ));
            }
        }
        if *yields == 0 {
            return Err(SyscallError::EAGAIN);
        }
        // Never hold pinned split-file references across a scheduling point.
        *prepared_split_sfps = PreparedSplitSfps::default();
        *prepared_sfps_stale_retry = false;
        *yields -= 1;
        reschedule();
    }
}

/// Commit a private anonymous VMA entry after `MADV_DONTNEED` /
/// `MADV_DONTNEED_LOCKED` unmapping, preserving `MLOCKED` from the live slot
/// rather than the pre-unmap snapshot so a concurrent `munlockall()` cannot
/// have its `MLOCKED` clear resurrected without restoring `locked_vm_bytes`.
fn commit_dontneed_anon_slot(
    mm: &mut crate::process::MmState,
    vma_base: usize,
    vma_len: usize,
    clip_start: usize,
    clip_len: usize,
    old_flags: usize,
) {
    if let Some(slot) = mm.mmap_regions.get_mut(&vma_base) {
        if slot.is_pending_mprotect() {
            let full_vma = clip_start == vma_base && clip_len == vma_len;
            let prot_bits = old_flags
                & (MMAP_REGION_FLAG_PROT_READ
                    | MMAP_REGION_FLAG_PROT_WRITE
                    | MMAP_REGION_FLAG_PROT_EXEC);
            let mlocked_bit = slot.flags() & MMAP_REGION_FLAG_MLOCKED;
            let unfaulted_bit = if full_vma {
                MMAP_REGION_FLAG_UNFAULTED
            } else {
                0
            };
            *slot = MmapEntry::from_len_flags(
                vma_len,
                prot_bits | mlocked_bit | MMAP_REGION_FLAG_LAZY_ANON | unfaulted_bit,
            );
            if (old_flags & MMAP_REGION_FLAG_LAZY_ANON) == 0 {
                mm.invalidate_lazy_anon_cache();
            }
        }
    }
}

#[cfg(test)]
#[test]
fn madvise_contention_rechecks_mapping_after_dropping_all_guards() {
    use crate::process::{ExecHandoff, HandoffThreadState, Process, ProcessNameSnapshot};
    use crate::signal::Signal;
    mm::publish_heap_budgets();
    let pid = 9202;
    let process =
        Process::try_new_pcb(pid, 1, ProcessNameSnapshot::from_parts("madvise", ""), 10).unwrap();
    let mm_arc = Arc::clone(&process.lock().mm);
    let base = 0x4000;
    let flags = mmap_prot_to_flags(PROT_READ | PROT_WRITE)
        | MMAP_REGION_FLAG_LAZY_ANON
        | MMAP_REGION_FLAG_UNFAULTED;
    let stable = MmapEntry::from_len_flags(0x3000, flags);
    let pending = |bit| MmapEntry::from_len_flags(0x3000, flags | bit);
    assert!(mm_arc.lock().mmap_regions.try_insert(base, stable).is_ok());

    // Drive the real slow path with a deterministic sibling transition at
    // the scheduling point. Cover both a VMA starting at addr and a prefix.
    for (bit, start, advice) in [
        (MMAP_REGION_FLAG_PENDING_MPROTECT, base, MADV_DONTNEED),
        (MMAP_REGION_FLAG_PENDING_MAP, base + 0x1000, MADV_DONTNEED),
        (
            MMAP_REGION_FLAG_PENDING_UNMAP,
            base + 0x1000,
            MADV_DONTNEED_LOCKED,
        ),
    ] {
        *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() = pending(bit);
        let mut waits = 0;
        let result = madvise_slow(
            Arc::clone(&process),
            pid,
            start,
            base + 0x3000,
            advice,
            || {
                let _proc = process.try_lock().expect("process held across reschedule");
                let mut mm = mm_arc.try_lock_mut().expect("mm held across reschedule");
                assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
                waits += 1;
                if waits == MADVISE_MAX_RECHECKS + 1 {
                    *mm.mmap_regions.get_mut(&base).unwrap() = stable;
                }
            },
        );
        assert_eq!(result, Ok(0));
        assert_eq!(waits, MADVISE_MAX_RECHECKS + 1);
    }

    let advise = |wait: &mut dyn FnMut()| {
        madvise_slow(
            Arc::clone(&process),
            pid,
            base,
            base + 0x3000,
            MADV_DONTNEED,
            wait,
        )
    };

    // Exhausting the per-syscall yield budget on one persistently busy VMA returns EAGAIN.
    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
        pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
    let mut waits = 0;
    assert_eq!(
        advise(&mut || {
            waits += 1;
            assert!(waits <= MADVISE_MAX_YIELDS);
        }),
        Err(SyscallError::EAGAIN)
    );
    assert_eq!(waits, MADVISE_MAX_YIELDS);

    // Unrelated advice must still fail immediately with EBUSY without yielding.
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            base,
            base + 0x3000,
            MADV_NORMAL,
            || panic!("unrelated advice must not wait")
        ),
        Err(SyscallError::EBUSY)
    );

    // Failed `mm_arc.try_lock()` polling branch: keep the MM lock held across
    // one callback boundary and release/stabilize it on the next callback.
    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
        pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
    let mut held_mm = None;
    let mut try_lock_waits = 0;
    assert_eq!(
        advise(&mut || {
            try_lock_waits += 1;
            if try_lock_waits == 1 {
                held_mm = Some(mm_arc.lock());
            } else {
                let mut mm = held_mm.take().expect("mm guard held from previous yield");
                *mm.mmap_regions.get_mut(&base).unwrap() = stable;
            }
        }),
        Ok(0)
    );
    assert!(held_mm.is_none());
    assert_eq!(try_lock_waits, 2);

    // Post-wait revalidation: mlocked -> EINVAL, sealed -> EPERM, unmapped -> ENOMEM.
    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
        pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
    assert_eq!(
        advise(&mut || {
            *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() = stable.with_mlocked();
        }),
        Err(SyscallError::EINVAL)
    );
    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
        pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
    assert_eq!(
        advise(&mut || {
            let mut mm = mm_arc.lock();
            *mm.mmap_regions.get_mut(&base).unwrap() = stable;
            mm.seal_range(base, base + 0x3000).unwrap();
        }),
        Err(SyscallError::EPERM)
    );
    assert_eq!(mm_arc.lock().mmap_regions.get(&base).copied(), Some(stable));
    mm_arc.lock().sealed_ranges.clear();

    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() = pending(MMAP_REGION_FLAG_PENDING_UNMAP);
    assert_eq!(
        advise(&mut || {
            mm_arc.lock().mmap_regions.remove(&base);
        }),
        Err(SyscallError::ENOMEM)
    );

    // Full-range recheck budget: alternate transient flags across two adjacent
    // VMAs so every callback forces a new outer range walk.
    let vma_a = base;
    let vma_b = base + 0x1000;
    let page_stable = MmapEntry::from_len_flags(0x1000, flags);
    let page_pending = MmapEntry::from_len_flags(0x1000, flags | MMAP_REGION_FLAG_PENDING_MPROTECT);
    {
        let mut mm = mm_arc.lock();
        mm.mmap_regions.clear();
        assert!(mm.mmap_regions.try_insert(vma_a, page_pending).is_ok());
        assert!(mm.mmap_regions.try_insert(vma_b, page_stable).is_ok());
    }
    let mut handoffs = 0;
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            vma_a,
            vma_b + 0x1000,
            MADV_DONTNEED,
            || {
                let mut mm = mm_arc.lock();
                handoffs += 1;
                if handoffs < 4 {
                    if handoffs % 2 == 1 {
                        *mm.mmap_regions.get_mut(&vma_a).unwrap() = page_stable;
                        *mm.mmap_regions.get_mut(&vma_b).unwrap() = page_pending;
                    } else {
                        *mm.mmap_regions.get_mut(&vma_a).unwrap() = page_pending;
                        *mm.mmap_regions.get_mut(&vma_b).unwrap() = page_stable;
                    }
                } else {
                    *mm.mmap_regions.get_mut(&vma_a).unwrap() = page_stable;
                    *mm.mmap_regions.get_mut(&vma_b).unwrap() = page_stable;
                }
            },
        ),
        Ok(0)
    );
    assert_eq!(handoffs, 4);

    {
        let mut mm = mm_arc.lock();
        *mm.mmap_regions.get_mut(&vma_a).unwrap() = page_pending;
        *mm.mmap_regions.get_mut(&vma_b).unwrap() = page_stable;
    }
    let mut recheck_waits = 0;
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            vma_a,
            vma_b + 0x1000,
            MADV_DONTNEED,
            || {
                let mut mm = mm_arc.lock();
                assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
                recheck_waits += 1;
                if recheck_waits % 2 == 1 {
                    *mm.mmap_regions.get_mut(&vma_a).unwrap() = page_stable;
                    *mm.mmap_regions.get_mut(&vma_b).unwrap() = page_pending;
                } else {
                    *mm.mmap_regions.get_mut(&vma_a).unwrap() = page_pending;
                    *mm.mmap_regions.get_mut(&vma_b).unwrap() = page_stable;
                }
            },
        ),
        Err(SyscallError::EAGAIN)
    );
    assert_eq!(recheck_waits, MADVISE_MAX_RECHECKS);

    // Shortened replacement prefix VMA must break inner polling immediately
    // once it no longer overlaps `[addr, end)`.
    {
        let mut mm = mm_arc.lock();
        mm.mmap_regions.clear();
        assert!(mm
            .mmap_regions
            .try_insert(base, pending(MMAP_REGION_FLAG_PENDING_MPROTECT))
            .is_ok());
    }
    let mut split_waits = 0;
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            base + 0x2000,
            base + 0x3000,
            MADV_DONTNEED,
            || {
                let mut mm = mm_arc.lock();
                split_waits += 1;
                assert_eq!(split_waits, 1, "must not spin on non-overlapping prefix");
                *mm.mmap_regions.get_mut(&base).unwrap() =
                    MmapEntry::from_len_flags(0x2000, flags | MMAP_REGION_FLAG_PENDING_MPROTECT);
                assert!(mm
                    .mmap_regions
                    .try_insert(base + 0x2000, page_stable)
                    .is_ok());
            },
        ),
        Ok(0)
    );
    assert_eq!(split_waits, 1);

    // Kill, fatal signal, and exec handoff abort promptly with EINTR, both
    // pre-existing and arriving on the first yield (even if VMA stabilizes).
    {
        let mut mm = mm_arc.lock();
        mm.mmap_regions.clear();
        assert!(mm
            .mmap_regions
            .try_insert(base, pending(MMAP_REGION_FLAG_PENDING_MPROTECT))
            .is_ok());
    }
    process
        .lock()
        .pending_kill
        .store(true, AtomicOrdering::Release);
    assert_eq!(
        advise(&mut || panic!("already-killed task must not yield")),
        Err(SyscallError::EINTR)
    );
    process
        .lock()
        .pending_kill
        .store(false, AtomicOrdering::Release);

    for stabilize_on_kill in [false, true] {
        *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
            pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
        let mut kill_waits = 0;
        assert_eq!(
            advise(&mut || {
                kill_waits += 1;
                assert_eq!(kill_waits, 1);
                process
                    .lock()
                    .pending_kill
                    .store(true, AtomicOrdering::Release);
                if stabilize_on_kill {
                    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() = stable;
                }
            }),
            Err(SyscallError::EINTR)
        );
        assert_eq!(kill_waits, 1);
        process
            .lock()
            .pending_kill
            .store(false, AtomicOrdering::Release);
    }

    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
        pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
    let mut sig_waits = 0;
    assert_eq!(
        advise(&mut || {
            sig_waits += 1;
            assert_eq!(sig_waits, 1);
            process.lock().pending_signals.set(Signal::SIGTERM);
        }),
        Err(SyscallError::EINTR)
    );
    assert_eq!(sig_waits, 1);
    process.lock().pending_signals.clear(Signal::SIGTERM);

    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() =
        pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
    let mut exec_waits = 0;
    assert_eq!(
        advise(&mut || {
            exec_waits += 1;
            assert_eq!(exec_waits, 1);
            let mut proc = process.lock();
            let state = HandoffThreadState {
                blocked: 0,
                pending: 0,
                rt_sigqueue: crate::signal::RtSigQueue::new(),
                rlimits: proc.effective_rlimits(),
                nproc_observed_epoch: proc.nproc_observed_epoch(),
                nproc_exceeded: proc.nproc_exceeded(),
                allowed_cpus: proc.allowed_cpus,
                seccomp_state: proc.seccomp_state.try_clone().unwrap(),
                seccomp_generation: 0,
                pledge_state: None,
                landlock_domain: None,
                lsm_attrs: None,
                spec_ctrl_flags: 0,
                pid_ns_for_children: proc.pid_ns_for_children.clone(),
                files: None,
                fs: None,
                exec_former_tid: proc.pid,
                exec_former_tid_in_tracer_ns: None,
                ptrace_transfer: None,
            };
            proc.exec_handoff = Some(
                ExecHandoff::try_new(
                    crate::elf_loader::ExecImage::new(),
                    None,
                    vec::Vec::new(),
                    vec::Vec::new(),
                    vec::Vec::new(),
                    None,
                    vec::Vec::new(),
                    state,
                    None,
                    0x7FFF_FFFF_E000,
                )
                .unwrap(),
            );
        }),
        Err(SyscallError::EINTR)
    );
    assert_eq!(exec_waits, 1);
    process.lock().exec_handoff = None;

    // Inhibit-guard waits (fork_in_progress / swap_out_in_progress) share the
    // syscall-wide yield budget and abort promptly on pending_kill.
    *mm_arc.lock().mmap_regions.get_mut(&base).unwrap() = stable;
    mm_arc.lock().fork_in_progress = true;
    let mut fork_waits = 0;
    assert_eq!(
        advise(&mut || {
            let mm = mm_arc.try_lock().expect("mm held across fork wait yield");
            assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
            fork_waits += 1;
            assert!(fork_waits <= MADVISE_MAX_YIELDS);
        }),
        Err(SyscallError::EAGAIN)
    );
    assert_eq!(fork_waits, MADVISE_MAX_YIELDS);
    let mut fork_kill_waits = 0;
    assert_eq!(
        advise(&mut || {
            fork_kill_waits += 1;
            assert_eq!(fork_kill_waits, 1);
            process
                .lock()
                .pending_kill
                .store(true, AtomicOrdering::Release);
        }),
        Err(SyscallError::EINTR)
    );
    assert_eq!(fork_kill_waits, 1);
    process
        .lock()
        .pending_kill
        .store(false, AtomicOrdering::Release);
    mm_arc.lock().fork_in_progress = false;

    mm_arc.lock().swap_out_in_progress = true;
    let mut swap_waits = 0;
    assert_eq!(
        advise(&mut || {
            swap_waits += 1;
            if swap_waits == 3 {
                mm_arc.lock().swap_out_in_progress = false;
            }
        }),
        Ok(0)
    );
    assert_eq!(swap_waits, 3);

    // Mixed contention: `fork_waiters` and a pending VMA must share the exact
    // same syscall-wide `MADVISE_MAX_YIELDS` budget. Start with a stable VMA
    // so ignoring `fork_waiters` would return `Ok(0)` immediately.
    {
        let mut mm = mm_arc.lock();
        mm.fork_waiters = 1;
        *mm.mmap_regions.get_mut(&base).unwrap() = stable;
    }
    let mut mixed_waits = 0;
    assert_eq!(
        advise(&mut || {
            let mut mm = mm_arc.try_lock_mut().expect("mm held across mixed yield");
            assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
            mixed_waits += 1;
            assert!(mixed_waits <= MADVISE_MAX_YIELDS);
            if mixed_waits == 3 {
                mm.fork_waiters = 0;
                *mm.mmap_regions.get_mut(&base).unwrap() =
                    pending(MMAP_REGION_FLAG_PENDING_MPROTECT);
            }
        }),
        Err(SyscallError::EAGAIN)
    );
    assert_eq!(mixed_waits, MADVISE_MAX_YIELDS);
    {
        let mm = mm_arc.lock();
        assert_eq!(
            (mm.fork_inhibit, mm.swap_out_inhibit, mm.fork_waiters),
            (0, 0, 0)
        );
    }

    // Mixed-boundary pinned-file split retry: eager anonymous prefix straddling
    // `addr`, private file middle (returning EIO from `file_size` before PT
    // unmap so the test stays hosted-safe), and pinned shared file straddling
    // `end` with a provisional writable upgrade.
    // Serialize against global uprobe tests because the discard path calls
    // `cleanup_uprobes_for_range`, which can reap global retired uprobes.
    {
        let _probe_serial = crate::probes::HOSTED_PROBE_TEST_LOCK.lock();
        use crate::process::{FileMmapRegion, MmapFileBacking, SharedFilePages, SharedFilePinSet};
        struct DummyPinSet;
        impl SharedFilePinSet for DummyPinSet {
            fn get_or_load_page(
                &self,
                _page_index: u64,
                _writable: bool,
            ) -> Result<Arc<mm::PageCacheEntry>, SyscallError> {
                Err(SyscallError::EIO)
            }
            fn sync_page(
                &self,
                _page_index: u64,
                _page: &mm::PageCacheEntry,
                _sync_to_disk: bool,
            ) -> Result<(), SyscallError> {
                Ok(())
            }
            fn inherit_pins_for_range(
                &self,
                _source: &dyn SharedFilePinSet,
                _start_page: u64,
                _end_page: u64,
            ) -> Result<(), SyscallError> {
                Ok(())
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
        }
        struct DummyPinnedBacking;
        impl MmapFileBacking for DummyPinnedBacking {
            fn dev_ino(&self) -> (u64, u64) {
                (1, 92021)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Ok(0x2000)
            }
            fn read_at(&self, _offset: u64, _dst: &mut [u8]) -> Result<usize, SyscallError> {
                Err(SyscallError::EIO)
            }
            fn is_writable(&self) -> bool {
                true
            }
            fn try_new_shared_pin_set(
                &self,
            ) -> Result<Option<Arc<dyn SharedFilePinSet>>, SyscallError> {
                Ok(Some(Arc::new(DummyPinSet)))
            }
        }
        struct DummyPrivateEioBacking;
        impl MmapFileBacking for DummyPrivateEioBacking {
            fn dev_ino(&self) -> (u64, u64) {
                (1, 92022)
            }
            fn file_size(&self) -> Result<u64, SyscallError> {
                Err(SyscallError::EIO)
            }
            fn read_at(&self, _offset: u64, _dst: &mut [u8]) -> Result<usize, SyscallError> {
                Err(SyscallError::EIO)
            }
            fn is_writable(&self) -> bool {
                false
            }
        }

        let pinned_backing: Arc<dyn MmapFileBacking> = Arc::new(DummyPinnedBacking);
        let pinned_sfp =
            SharedFilePages::try_new_pinned_reservation(Arc::clone(&pinned_backing), 0, 2)
                .unwrap()
                .unwrap();
        assert!(pinned_sfp.has_pin_set());
        assert!(pinned_sfp.try_mark_writable().unwrap());
        assert!(pinned_sfp.has_pending_writable_upgrade());

        let eager_unfaulted = MmapEntry::from_len_flags(
            0x2000,
            mmap_prot_to_flags(PROT_READ | PROT_WRITE) | MMAP_REGION_FLAG_UNFAULTED,
        );
        let priv_file_entry = MmapEntry::from_len_flags(
            0x1000,
            mmap_prot_to_flags(PROT_READ) | MMAP_REGION_FLAG_FILE,
        );
        let shared_pinned_entry = MmapEntry::from_len_flags(
            0x2000,
            mmap_prot_to_flags(PROT_READ) | MMAP_REGION_FLAG_SHARED | MMAP_REGION_FLAG_FILE,
        );
        let priv_fr = FileMmapRegion::new(
            Arc::new(DummyPrivateEioBacking),
            0,
            0x1000,
            false,
            0x1000,
            None,
            false,
        );
        let shared_fr = FileMmapRegion::new(
            pinned_backing,
            0,
            0x2000,
            true,
            0x2000,
            Some(Arc::clone(&pinned_sfp)),
            false,
        );
        {
            let mut mm = mm_arc.lock();
            mm.mmap_regions.clear();
            mm.file_regions.clear();
            assert!(mm.mmap_regions.try_insert(base, eager_unfaulted).is_ok());
            assert!(mm
                .mmap_regions
                .try_insert(base + 0x2000, priv_file_entry)
                .is_ok());
            assert!(mm.file_regions.try_insert(base + 0x2000, priv_fr).is_ok());
            assert!(mm
                .mmap_regions
                .try_insert(base + 0x3000, shared_pinned_entry)
                .is_ok());
            assert!(mm.file_regions.try_insert(base + 0x3000, shared_fr).is_ok());
        }

        // An unmapped gap must return ENOMEM immediately without being masked
        // by the provisional writable upgrade on the pinned file boundary.
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                base - 0x1000,
                base + 0x4000,
                MADV_DONTNEED,
                || panic!("unmapped gap must not yield on pinned file upgrade"),
            ),
            Err(SyscallError::ENOMEM)
        );

        // Persistent provisional writable upgrade yields with all guards
        // dropped and exhausts the bounded recheck budget cleanly with EAGAIN.
        let mut sfp_exhaust_waits = 0;
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                base + 0x1000,
                base + 0x4000,
                MADV_DONTNEED,
                || {
                    let _proc = process.try_lock().expect("process held across sfp yield");
                    let mm = mm_arc.try_lock().expect("mm held across sfp yield");
                    assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
                    sfp_exhaust_waits += 1;
                    assert!(sfp_exhaust_waits <= MADVISE_MAX_RECHECKS);
                },
            ),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(sfp_exhaust_waits, MADVISE_MAX_RECHECKS);

        // Clearing the provisional writable upgrade on yield 1 lets lazy
        // preparation succeed on revalidation and split both straddling VMAs.
        let mut sfp_retry_waits = 0;
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                base + 0x1000,
                base + 0x4000,
                MADV_DONTNEED,
                || {
                    let _proc = process.try_lock().expect("process held across sfp yield");
                    let mm = mm_arc.try_lock().expect("mm held across sfp yield");
                    assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
                    sfp_retry_waits += 1;
                    assert_eq!(sfp_retry_waits, 1);
                    pinned_sfp.rollback_writable();
                },
            ),
            Err(SyscallError::EIO)
        );
        assert_eq!(sfp_retry_waits, 1);
        {
            let mut mm = mm_arc.lock();
            assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
            assert_eq!(
                mmap_region_len(*mm.mmap_regions.get(&base).unwrap()),
                0x1000
            );
            assert_eq!(
                mmap_region_len(*mm.mmap_regions.get(&(base + 0x1000)).unwrap()),
                0x1000
            );
            assert!(!mm
                .mmap_regions
                .get(&(base + 0x2000))
                .unwrap()
                .has_transient());
            assert_eq!(
                mmap_region_len(*mm.mmap_regions.get(&(base + 0x3000)).unwrap()),
                0x1000
            );
            assert_eq!(
                mmap_region_len(*mm.mmap_regions.get(&(base + 0x4000)).unwrap()),
                0x1000
            );
            let left_sfp = mm
                .file_regions
                .get(&(base + 0x3000))
                .and_then(|fr| fr.shared_pages.as_ref())
                .expect("split left pinned sfp");
            let right_sfp = mm
                .file_regions
                .get(&(base + 0x4000))
                .and_then(|fr| fr.shared_pages.as_ref())
                .expect("split right pinned sfp");
            assert!(!Arc::ptr_eq(left_sfp, &pinned_sfp));
            assert!(!Arc::ptr_eq(right_sfp, &pinned_sfp));
            assert!(!Arc::ptr_eq(left_sfp, right_sfp));
            mm.mmap_regions.clear();
            mm.file_regions.clear();
            assert!(mm.mmap_regions.try_insert(base, stable).is_ok());
        }
    }

    // Commit path must preserve MLOCKED from the live slot so a concurrent
    // `munlockall()` clearing MLOCKED is never resurrected without accounting.
    {
        let mut mm = mm_arc.lock();
        let locked_flags = mmap_prot_to_flags(PROT_READ | PROT_WRITE)
            | MMAP_REGION_FLAG_LAZY_ANON
            | MMAP_REGION_FLAG_MLOCKED;
        let mut entry = MmapEntry::from_len_flags(0x3000, locked_flags);
        entry.set_pending_mprotect();
        *mm.mmap_regions.get_mut(&base).unwrap() = entry;
        mm.locked_vm_bytes = 0x3000;
        // Simulate concurrent `munlockall()` clearing MLOCKED and locked_vm_bytes.
        let slot = mm.mmap_regions.get_mut(&base).unwrap();
        *slot = slot.without_mlocked();
        mm.locked_vm_bytes = 0;
        commit_dontneed_anon_slot(&mut mm, base, 0x3000, base, 0x3000, locked_flags);
        let committed = *mm.mmap_regions.get(&base).unwrap();
        assert!(!committed.is_mlocked());
        assert!(!committed.has_transient());
        assert!(committed.is_unfaulted());
        assert_eq!(mm.locked_vm_bytes, 0);

        // When no `munlockall()` ran, MLOCKED remains preserved.
        let mut still_locked = MmapEntry::from_len_flags(0x3000, locked_flags);
        still_locked.set_pending_mprotect();
        *mm.mmap_regions.get_mut(&base).unwrap() = still_locked;
        mm.locked_vm_bytes = 0x3000;
        commit_dontneed_anon_slot(&mut mm, base, 0x3000, base, 0x3000, locked_flags);
        let committed_locked = *mm.mmap_regions.get(&base).unwrap();
        assert!(committed_locked.is_mlocked());
        assert!(!committed_locked.has_transient());
        assert_eq!(mm.locked_vm_bytes, 0x3000);
    }

    let mm = mm_arc.lock();
    assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn madvise_and_mprotect_support_committed_brk_and_stack_while_guarding_reserved_windows() {
    use crate::process::{Process, ProcessNameSnapshot};
    mm::publish_heap_budgets();

    let (vdso_start, _vdso_end) = crate::elf_loader::vdso_reserved_window();
    let (stack_base, stack_end) = crate::elf_loader::user_stack_window();
    let usable_lo = crate::elf_loader::user_stack_usable_floor() as usize;
    let usable_hi = crate::elf_loader::USER_STACK_TOP as usize;
    assert_eq!(stack_end, usable_hi);

    // Immutable reserved regions MUST remain rejected with EINVAL in both
    // `sys_mprotect` and `sys_madvise_on_cpu`.
    let immutable_ranges = [
        (vdso_start, PAGE_SIZE),                // vDSO/vvar window
        (stack_base - PAGE_SIZE, PAGE_SIZE),    // 1-page gap
        (stack_base, PAGE_SIZE),                // stack guard page
        (usable_lo - PAGE_SIZE, 2 * PAGE_SIZE), // straddles guard -> stack
        (usable_hi, PAGE_SIZE),                 // EXEC_STUB_VA
        (usable_hi - PAGE_SIZE, 2 * PAGE_SIZE), // straddles stack -> EXEC_STUB_VA
    ];
    for (bad_addr, bad_len) in immutable_ranges {
        assert!(
            overlaps_immutable_reserved_window(bad_addr, bad_addr + bad_len),
            "expected immutable reserved overlap for [{:#x}, {:#x})",
            bad_addr,
            bad_addr + bad_len
        );
        assert_eq!(
            sys_mprotect(bad_addr, bad_len, PROT_READ | PROT_WRITE),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            sys_madvise_on_cpu(0, 9203, bad_addr, bad_len, MADV_DONTNEED),
            Err(SyscallError::EINVAL)
        );
    }

    // Live usable stack window MUST NOT be blocked by the pre-lock reserved check.
    assert!(!overlaps_immutable_reserved_window(
        usable_lo,
        usable_lo + PAGE_SIZE
    ));
    assert!(!overlaps_immutable_reserved_window(
        usable_hi - 2 * PAGE_SIZE,
        usable_hi
    ));

    let pid = 9203;
    let process = Process::try_new_pcb(
        pid,
        1,
        ProcessNameSnapshot::from_parts("madv_brk_stk", ""),
        10,
    )
    .unwrap();
    let mm_arc = Arc::clone(&process.lock().mm);

    let brk_base = 0x0060_0000usize;
    let stack_floor = usable_hi - 4 * PAGE_SIZE;
    {
        let mut mm = mm_arc.lock();
        mm.brk_start = brk_base;
        mm.brk = brk_base + 3 * PAGE_SIZE;
        mm.stack_floor_committed = stack_floor;
        mm.stack_top = usable_hi;
        assert_eq!(
            mm_brk_committed_range(&mm),
            Some((brk_base, brk_base + 3 * PAGE_SIZE))
        );
        assert_eq!(
            mm_stack_committed_range(&mm),
            Some((stack_floor, usable_hi))
        );
    }

    // 1) Committed brk heap and committed live user stack support MADV_DONTNEED,
    //    MADV_DONTNEED_LOCKED, hint advices, and VMA flag advices.
    for (range_start, range_end) in [
        (brk_base, brk_base + 2 * PAGE_SIZE),
        (stack_floor, stack_floor + 2 * PAGE_SIZE),
    ] {
        for advice in [
            MADV_DONTNEED,
            MADV_DONTNEED_LOCKED,
            MADV_FREE,
            MADV_WILLNEED,
            MADV_NORMAL,
            MADV_RANDOM,
            MADV_SEQUENTIAL,
            MADV_DONTDUMP,
            MADV_DODUMP,
            MADV_DOFORK,
            MADV_KEEPONFORK,
        ] {
            assert_eq!(
                madvise_slow(
                    Arc::clone(&process),
                    pid,
                    range_start,
                    range_end,
                    advice,
                    || panic!("unexpected yield on stable brk/stack range"),
                ),
                Ok(0),
                "advice {} failed on [{:#x}, {:#x})",
                advice,
                range_start,
                range_end
            );
        }
        // MADV_REMOVE is rejected on private anonymous brk/stack with EINVAL.
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                range_start,
                range_end,
                MADV_REMOVE,
                || panic!("unexpected yield on MADV_REMOVE"),
            ),
            Err(SyscallError::EINVAL)
        );
    }

    // Verify MADV_DONTDUMP updates `madv_flags` for brk heap and stack, while
    // MADV_DONTFORK / MADV_WIPEONFORK fail closed with EINVAL on direct ranges
    // (fork does not split eager brk/stack segments into lazy-anon VMAs).
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            brk_base,
            brk_base + PAGE_SIZE,
            MADV_DONTDUMP,
            || {},
        ),
        Ok(0)
    );
    assert_ne!(
        mm_arc.lock().query_madv_flags(brk_base) & crate::process::VMA_MADV_DONTDUMP,
        0
    );
    for unsupported in [MADV_DONTFORK, MADV_WIPEONFORK] {
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                brk_base,
                brk_base + PAGE_SIZE,
                unsupported,
                || {},
            ),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                stack_floor,
                stack_floor + PAGE_SIZE,
                unsupported,
                || {},
            ),
            Err(SyscallError::EINVAL)
        );
    }
    for noop_fork_advice in [MADV_DOFORK, MADV_KEEPONFORK] {
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                brk_base,
                brk_base + PAGE_SIZE,
                noop_fork_advice,
                || {},
            ),
            Ok(0)
        );
    }

    // 2) Past-brk and uncommitted lazy stack below `stack_floor_committed` return ENOMEM.
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            brk_base + 3 * PAGE_SIZE,
            brk_base + 4 * PAGE_SIZE,
            MADV_DONTNEED,
            || {},
        ),
        Err(SyscallError::ENOMEM)
    );
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            stack_floor - PAGE_SIZE,
            stack_floor,
            MADV_DONTNEED,
            || {},
        ),
        Err(SyscallError::ENOMEM)
    );

    // 3) Concurrent `brk_in_progress` and `stack_grow_in_progress` wait cleanly
    //    without returning EBUSY and succeed once cleared.
    {
        mm_arc.lock().brk_in_progress = true;
        let mut yields = 0usize;
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                brk_base,
                brk_base + PAGE_SIZE,
                MADV_DONTNEED,
                || {
                    let _proc = process.try_lock().expect("process held across brk yield");
                    {
                        let mm = mm_arc.try_lock().expect("mm held across brk yield");
                        assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
                    }
                    yields += 1;
                    mm_arc.lock().brk_in_progress = false;
                },
            ),
            Ok(0)
        );
        assert_eq!(yields, 1);
    }
    {
        mm_arc.lock().stack_grow_in_progress = true;
        let mut yields = 0usize;
        assert_eq!(
            madvise_slow(
                Arc::clone(&process),
                pid,
                stack_floor,
                stack_floor + PAGE_SIZE,
                MADV_DONTNEED,
                || {
                    let _proc = process.try_lock().expect("process held across stack yield");
                    {
                        let mm = mm_arc.try_lock().expect("mm held across stack yield");
                        assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
                    }
                    yields += 1;
                    mm_arc.lock().stack_grow_in_progress = false;
                },
            ),
            Ok(0)
        );
        assert_eq!(yields, 1);
    }

    // 4) Sealed brk/stack range returns EPERM for MADV_DONTNEED.
    mm_arc
        .lock()
        .seal_range(brk_base, brk_base + PAGE_SIZE)
        .expect("seal brk page");
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            brk_base,
            brk_base + PAGE_SIZE,
            MADV_DONTNEED,
            || {},
        ),
        Err(SyscallError::EPERM)
    );

    // Empty brk (`brk == brk_start`) is not considered committed.
    {
        let mut mm = mm_arc.lock();
        mm.brk = mm.brk_start;
        assert_eq!(mm_brk_committed_range(&mm), None);
    }
    assert_eq!(
        madvise_slow(
            Arc::clone(&process),
            pid,
            brk_base,
            brk_base + PAGE_SIZE,
            MADV_DONTNEED,
            || {},
        ),
        Err(SyscallError::ENOMEM)
    );

    let mm = mm_arc.lock();
    assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
}

#[cfg(all(test, feature = "host_harness"))]
#[test]
fn mprotect_supports_committed_brk_heap_and_stack_with_guards() {
    use crate::process::{
        current_pid, force_init_current_pid, reserve_test_pids, set_current_pid, Process,
        ProcessNameSnapshot, PROCESS_TABLE,
    };

    struct CurrentPidFixture {
        pid: usize,
        saved_pid: Option<usize>,
    }
    impl Drop for CurrentPidFixture {
        fn drop(&mut self) {
            set_current_pid(self.saved_pid);
            let removed = {
                let mut table = PROCESS_TABLE.lock();
                if self.pid < table.len() {
                    table[self.pid].take()
                } else {
                    None
                }
            };
            drop(removed);
        }
    }

    let _cpu_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
    mm::publish_heap_budgets();
    force_init_current_pid();
    lsm::register_context_provider(
        crate::lsm_get_pid,
        crate::lsm_get_credentials,
        crate::lsm_get_ticks,
    );
    lsm::register_tgid_provider(crate::lsm_get_tgid);
    lsm::register_subject_provider(crate::lsm_get_subject);

    let [pid] = reserve_test_pids::<1>();
    let process = Process::try_new_pcb(
        pid,
        1,
        ProcessNameSnapshot::from_parts("mprot_brk_stk", ""),
        10,
    )
    .expect("mprotect brk/stack pcb");
    let mm_arc = Arc::clone(&process.lock().mm);

    let usable_hi = crate::elf_loader::USER_STACK_TOP as usize;
    let brk_base = 0x0060_0000usize;
    let stack_floor = usable_hi - 4 * PAGE_SIZE;
    {
        let mut mm = mm_arc.lock();
        mm.brk_start = brk_base;
        mm.brk = brk_base + 3 * PAGE_SIZE;
        mm.stack_floor_committed = stack_floor;
        mm.stack_top = usable_hi;
    }

    let _fixture = CurrentPidFixture {
        pid,
        saved_pid: current_pid(),
    };
    {
        let mut table = PROCESS_TABLE.lock();
        let prev = table[pid].replace(Arc::clone(&process));
        drop(table);
        drop(prev);
    }
    set_current_pid(Some(pid));

    // 1) Committed brk heap and committed [stack] accept PROT_READ and PROT_READ|PROT_WRITE
    //    (both single-page and multi-page ranges).
    assert_eq!(sys_mprotect(brk_base, PAGE_SIZE, PROT_READ), Ok(0));
    assert_eq!(
        sys_mprotect(brk_base, 2 * PAGE_SIZE, PROT_READ | PROT_WRITE),
        Ok(0)
    );
    assert_eq!(sys_mprotect(stack_floor, PAGE_SIZE, PROT_READ), Ok(0));
    assert_eq!(
        sys_mprotect(stack_floor, 2 * PAGE_SIZE, PROT_READ | PROT_WRITE),
        Ok(0)
    );

    // 2) Committed [stack] stays strictly non-executable (EPERM).
    assert_eq!(
        sys_mprotect(stack_floor, PAGE_SIZE, PROT_READ | PROT_EXEC),
        Err(SyscallError::EPERM)
    );

    // 3) PROT_NONE on committed brk/[stack] and uncommitted ranges return ENOMEM.
    assert_eq!(
        sys_mprotect(brk_base, PAGE_SIZE, PROT_NONE),
        Err(SyscallError::ENOMEM)
    );
    assert_eq!(
        sys_mprotect(stack_floor, PAGE_SIZE, PROT_NONE),
        Err(SyscallError::ENOMEM)
    );
    assert_eq!(
        sys_mprotect(stack_floor - PAGE_SIZE, PAGE_SIZE, PROT_READ | PROT_WRITE),
        Err(SyscallError::ENOMEM)
    );
    assert_eq!(
        sys_mprotect(brk_base + 3 * PAGE_SIZE, PAGE_SIZE, PROT_READ | PROT_WRITE),
        Err(SyscallError::ENOMEM)
    );

    // 4) In-flight brk / stack-grow reservations return EAGAIN for the matching region.
    {
        mm_arc.lock().brk_in_progress = true;
        assert_eq!(
            sys_mprotect(brk_base, PAGE_SIZE, PROT_READ),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(sys_mprotect(stack_floor, PAGE_SIZE, PROT_READ), Ok(0));
        mm_arc.lock().brk_in_progress = false;
    }
    {
        mm_arc.lock().stack_grow_in_progress = true;
        assert_eq!(
            sys_mprotect(stack_floor, PAGE_SIZE, PROT_READ),
            Err(SyscallError::EAGAIN)
        );
        assert_eq!(sys_mprotect(brk_base, PAGE_SIZE, PROT_READ), Ok(0));
        mm_arc.lock().stack_grow_in_progress = false;
    }

    let mm = mm_arc.lock();
    assert_eq!((mm.fork_inhibit, mm.swap_out_inhibit), (0, 0));
}

fn madvise_slow(
    process: ProcessArc,
    pid: ProcessId,
    addr: usize,
    end: usize,
    advice: i32,
    mut reschedule: impl FnMut(),
) -> SyscallResult {
    let len_aligned = end - addr;
    let is_dontneed = matches!(advice, MADV_DONTNEED | MADV_DONTNEED_LOCKED);
    let mut rechecks = MADVISE_MAX_RECHECKS;
    let mut yields = MADVISE_MAX_YIELDS;
    let mut prepared_split_sfps = PreparedSplitSfps::default();
    let mut prepared_sfps_stale_retry = false;
    let (tgid, mm_root_phys, mm_arc, dontneed_targets, _fork_guard, _swap_guard) = loop {
        let (_fork_inhibit, _swap_inhibit) = if is_dontneed {
            try_acquire_madvise_inhibits(
                &process,
                &mut yields,
                &mut prepared_split_sfps,
                &mut prepared_sfps_stale_retry,
                &mut reschedule,
            )?
        } else {
            (
                ForkInhibitGuard::acquire_and_wait(&process),
                SwapOutInhibitGuard::acquire_and_wait(&process),
            )
        };
        if matches!(
            advice,
            MADV_DONTFORK
                | MADV_DOFORK
                | MADV_WIPEONFORK
                | MADV_KEEPONFORK
                | MADV_DONTDUMP
                | MADV_DODUMP
        ) {
            prepared_split_sfps = prepare_split_pinned_file_sfps(&process, addr, end)?;
        }
        let mut retired_split_sfps: [Option<crate::process::SharedFilePagesArc>; 2] = [None, None];
        let proc = process.lock();
        let tgid = proc.tgid;
        let mm_root_phys = proc.memory_space as u64;
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if is_dontneed {
            if madvise_abort_locked(&proc) {
                return Err(SyscallError::EINTR);
            }
            if !Arc::ptr_eq(&mm_arc, &_fork_inhibit.0) {
                if rechecks == 0 {
                    return Err(SyscallError::EAGAIN);
                }
                rechecks -= 1;
                prepared_sfps_stale_retry = false;
                drop(mm);
                drop(proc);
                drop(retired_split_sfps);
                drop(_swap_inhibit);
                drop(_fork_inhibit);
                prepared_split_sfps = PreparedSplitSfps::default();
                continue;
            }
        }
        if mm.fork_in_progress || mm.swap_out_in_progress {
            return Err(SyscallError::EAGAIN);
        }

        // Support `madvise(2)` on committed `brk` heap pages and committed live
        // user `[stack]` pages, which are managed directly in `MmState` rather
        // than `mmap_regions`.
        let has_mmap_overlap = mm
            .has_vma_overlap_checked(addr, end)
            .map_err(|()| SyscallError::ENOMEM)?;
        let covers_brk = !has_mmap_overlap
            && mm_brk_committed_range(&mm).is_some_and(|(lo, hi)| addr >= lo && end <= hi);
        let covers_stack = !has_mmap_overlap
            && mm_stack_committed_range(&mm).is_some_and(|(lo, hi)| addr >= lo && end <= hi);
        if covers_brk || covers_stack {
            let direct_busy =
                (covers_brk && mm.brk_in_progress) || (covers_stack && mm.stack_grow_in_progress);
            if direct_busy {
                if !is_dontneed {
                    return Err(SyscallError::EAGAIN);
                }
                if madvise_abort_locked(&proc) {
                    return Err(SyscallError::EINTR);
                }
                if rechecks == 0 || yields == 0 {
                    return Err(SyscallError::EAGAIN);
                }
                rechecks -= 1;
                prepared_sfps_stale_retry = false;
                let waiting_brk = covers_brk && mm.brk_in_progress;
                drop(mm);
                drop(proc);
                drop(retired_split_sfps);
                drop(_swap_inhibit);
                drop(_fork_inhibit);
                prepared_split_sfps = PreparedSplitSfps::default();

                while yields > 0 {
                    yields -= 1;
                    reschedule();
                    if madvise_should_abort(&process) {
                        return Err(SyscallError::EINTR);
                    }
                    if mm_arc.try_lock().is_some_and(|state| {
                        if waiting_brk {
                            !state.brk_in_progress
                        } else {
                            !state.stack_grow_in_progress
                        }
                    }) {
                        break;
                    }
                }
                continue;
            }
            if matches!(
                advice,
                MADV_DONTNEED
                    | MADV_DONTNEED_LOCKED
                    | MADV_FREE
                    | MADV_REMOVE
                    | MADV_DONTFORK
                    | MADV_WIPEONFORK
            ) && mm.is_range_sealed(addr, end)
            {
                return Err(SyscallError::EPERM);
            }
            if matches!(
                advice,
                MADV_DONTNEED
                    | MADV_DONTNEED_LOCKED
                    | MADV_FREE
                    | MADV_REMOVE
                    | MADV_DONTFORK
                    | MADV_DOFORK
                    | MADV_WIPEONFORK
                    | MADV_KEEPONFORK
                    | MADV_HUGEPAGE
            ) && crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end)
            {
                return Err(SyscallError::EBUSY);
            }
            if matches!(advice, MADV_REMOVE | MADV_DONTFORK | MADV_WIPEONFORK) {
                // Direct `brk` heap and `[stack]` segments are eagerly mapped
                // rather than `mmap_regions` VMAs; fail closed with EINVAL for
                // `MADV_DONTFORK` / `MADV_WIPEONFORK` instead of silently
                // claiming success while leaking contents across `fork(2)`.
                return Err(SyscallError::EINVAL);
            }
            if matches!(advice, MADV_DOFORK | MADV_KEEPONFORK) {
                return Ok(0);
            }
            if matches!(advice, MADV_DONTDUMP | MADV_DODUMP) {
                let (set_bits, clear_bits) = match advice {
                    MADV_DONTDUMP => (crate::process::VMA_MADV_DONTDUMP, 0),
                    MADV_DODUMP => (0, crate::process::VMA_MADV_DONTDUMP),
                    _ => unreachable!(),
                };
                mm.update_madv_flags(addr, end, set_bits, clear_bits)?;
                return Ok(0);
            }
            if matches!(advice, MADV_POPULATE_READ | MADV_POPULATE_WRITE) {
                let is_write = advice == MADV_POPULATE_WRITE;
                drop(mm);
                drop(proc);
                drop(retired_split_sfps);
                drop(_swap_inhibit);
                drop(_fork_inhibit);
                return madvise_populate_range(&mm_arc, pid, addr, end, is_write);
            }
            if is_dontneed {
                if crate::probes::has_armed_uprobe_in_range(tgid, mm_root_phys, addr, end) {
                    if rechecks == 0 {
                        return Err(SyscallError::EAGAIN);
                    }
                    rechecks -= 1;
                    drop(mm);
                    drop(proc);
                    drop(retired_split_sfps);
                    drop(_swap_inhibit);
                    drop(_fork_inhibit);
                    prepared_split_sfps = PreparedSplitSfps::default();
                    crate::probes::try_cleanup_uprobes_for_range(
                        tgid,
                        mm_root_phys,
                        addr,
                        end,
                        true,
                    )?;
                    continue;
                }
                drop(mm);
                drop(proc);
                drop(retired_split_sfps);
                zero_committed_anon_pages_in_place(&mm_arc, covers_brk, pid, addr, len_aligned)?;
                return Ok(0);
            }
            return Ok(0);
        }

        if let Some(base) = pending_vma_in_range(&mm, addr, end)? {
            if !is_dontneed {
                return Err(SyscallError::EBUSY);
            }
            if madvise_abort_locked(&proc) {
                return Err(SyscallError::EINTR);
            }
            if rechecks == 0 || yields == 0 {
                return Err(SyscallError::EAGAIN);
            }
            rechecks -= 1;
            prepared_sfps_stale_retry = false;
            drop(mm);
            drop(proc);
            drop(retired_split_sfps);
            drop(_swap_inhibit);
            drop(_fork_inhibit);
            prepared_split_sfps = PreparedSplitSfps::default();

            // A sibling may be updating page tables with the mm lock dropped.
            // Yield without locks or inhibitors. Poll just its pending entry
            // (while it still overlaps `[addr, end)`) so a single long edit
            // does not burn the range-walk budget.
            while yields > 0 {
                yields -= 1;
                reschedule();
                if madvise_should_abort(&process) {
                    return Err(SyscallError::EINTR);
                }
                if mm_arc.try_lock().is_some_and(|state| {
                    !state.mmap_regions.get(&base).is_some_and(|entry| {
                        entry.has_transient()
                            && base < end
                            && base.saturating_add(mmap_region_len(*entry)) > addr
                    })
                }) {
                    break;
                }
            }
            // Reacquire the current mm and repeat coverage, seal and permission
            // checks even if the old entry disappeared or was replaced.
            continue;
        }
        if matches!(
            advice,
            MADV_DONTNEED
                | MADV_DONTNEED_LOCKED
                | MADV_FREE
                | MADV_REMOVE
                | MADV_DONTFORK
                | MADV_WIPEONFORK
        ) && mm.is_range_sealed(addr, end)
        {
            return Err(SyscallError::EPERM);
        }
        if matches!(
            advice,
            MADV_DONTNEED
                | MADV_DONTNEED_LOCKED
                | MADV_FREE
                | MADV_REMOVE
                | MADV_DONTFORK
                | MADV_DOFORK
                | MADV_WIPEONFORK
                | MADV_KEEPONFORK
                | MADV_HUGEPAGE
        ) && crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end)
        {
            return Err(SyscallError::EBUSY);
        }

        // Check lock/shared/file/permission restrictions across all overlapping VMAs before mutating.
        let check_vma = |base: usize, entry: MmapEntry| -> Result<(), SyscallError> {
            let is_secret = entry.is_shared()
                && !entry.is_file()
                && mm
                    .shared_regions
                    .get(&base)
                    .is_some_and(|sr| sr.is_secret());
            if matches!(advice, MADV_DONTNEED | MADV_FREE | MADV_REMOVE)
                && (entry.is_mlocked() || is_secret)
            {
                return Err(SyscallError::EINVAL);
            }
            if matches!(advice, MADV_FREE | MADV_WIPEONFORK | MADV_KEEPONFORK)
                && (entry.is_shared() || entry.is_file())
            {
                return Err(SyscallError::EINVAL);
            }
            if advice == MADV_REMOVE {
                if entry.has_transient() {
                    return Err(SyscallError::EBUSY);
                }
                if !entry.is_shared() {
                    return Err(SyscallError::EINVAL);
                }
                if entry.is_prot_none() || !entry.prot_write() {
                    return Err(SyscallError::EACCES);
                }
            }
            if advice == MADV_POPULATE_READ && (entry.is_prot_none() || !entry.prot_read()) {
                return Err(SyscallError::EFAULT);
            }
            if advice == MADV_POPULATE_WRITE && (entry.is_prot_none() || !entry.prot_write()) {
                return Err(SyscallError::EFAULT);
            }
            Ok(())
        };
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..addr).next_back() {
            if pb.saturating_add(mmap_region_len(pe)) > addr {
                check_vma(pb, pe)?;
            }
        }
        for (&rb, &re) in mm.mmap_regions.range(addr..end) {
            check_vma(rb, re)?;
        }

        if advice == MADV_HUGEPAGE {
            mm.set_huge_policy(addr, end, crate::process::HUGE_POLICY_THP)?;
            drop(mm);
            drop(proc);
            crate::khugepaged::wake_khugepaged();
            return Ok(0);
        }
        if advice == MADV_NOHUGEPAGE {
            // `_swap_inhibit` is already held from entry, inhibiting concurrent
            // `khugepaged` collapse and demand-fault THP promotion across the
            // split and policy publication so an OOM on split never leaves
            // `HUGE_POLICY_NOHUGE` recorded over a resident 2 MiB PDE.
            drop(mm);
            drop(proc);
            split_huge_pages_in_range(&process, &mm_arc, addr, len_aligned)?;
            {
                let mut mm = mm_arc.lock();
                mm.set_huge_policy(addr, end, crate::process::HUGE_POLICY_NOHUGE)?;
            }
            return Ok(0);
        }
        if matches!(
            advice,
            MADV_DONTFORK
                | MADV_DOFORK
                | MADV_WIPEONFORK
                | MADV_KEEPONFORK
                | MADV_DONTDUMP
                | MADV_DODUMP
        ) {
            let (set_bits, clear_bits, require_vma_split, needs_huge_split) = match advice {
                MADV_DONTFORK => (crate::process::VMA_MADV_DONTFORK, 0, true, true),
                MADV_DOFORK => (0, crate::process::VMA_MADV_DONTFORK, true, false),
                MADV_WIPEONFORK => (crate::process::VMA_MADV_WIPEONFORK, 0, true, true),
                MADV_KEEPONFORK => (0, crate::process::VMA_MADV_WIPEONFORK, true, false),
                MADV_DONTDUMP => (crate::process::VMA_MADV_DONTDUMP, 0, false, false),
                MADV_DODUMP => (0, crate::process::VMA_MADV_DONTDUMP, false, false),
                _ => unreachable!(),
            };
            // Split VMA boundaries FIRST (while holding `mm`) so `/proc/[pid]/smaps`
            // reflects exact per-VMA flags and no concurrent thread can install a fresh
            // straddling 2 MiB huge PDE across `[addr, end)` while huge pages are split.
            if require_vma_split {
                split_mmap_boundaries_with_sfps(
                    &mut mm,
                    addr,
                    end,
                    true,
                    Some(&mut prepared_split_sfps),
                    &mut retired_split_sfps,
                )?;
            } else {
                // For `DONTDUMP`/`DODUMP`, split non-shared-anon VMAs for exact `smaps`
                // reporting; if a sub-range falls inside `MAP_SHARED | MAP_ANONYMOUS`
                // (`EOPNOTSUPP`), keep going because `coredump.rs` subtracts `madv_flags`
                // intervals directly.
                match split_mmap_boundaries_with_sfps(
                    &mut mm,
                    addr,
                    end,
                    true,
                    Some(&mut prepared_split_sfps),
                    &mut retired_split_sfps,
                ) {
                    Ok(()) | Err(SyscallError::EOPNOTSUPP) => {}
                    Err(e) => return Err(e),
                }
            }
            let unaligned_2m = ((addr | end) & (mm::HUGE_PAGE_2M_SIZE - 1)) != 0;
            let huge_probe_start = addr & !(mm::HUGE_PAGE_2M_SIZE - 1);
            let huge_probe_end =
                end.saturating_add(mm::HUGE_PAGE_2M_SIZE - 1) & !(mm::HUGE_PAGE_2M_SIZE - 1);
            if needs_huge_split
                && unaligned_2m
                && mm.may_have_huge_pages(huge_probe_start, huge_probe_end)
            {
                drop(mm);
                drop(proc);
                drop(retired_split_sfps);
                drop(prepared_split_sfps);
                split_huge_pages_in_range(&process, &mm_arc, addr, len_aligned)?;
                let mut prepared_split_sfps2 = prepare_split_pinned_file_sfps(&process, addr, end)?;
                let mut retired_split_sfps2: [Option<crate::process::SharedFilePagesArc>; 2] =
                    [None, None];
                {
                    let _proc2 = process.lock();
                    let mut mm2 = mm_arc.lock();
                    if mm2.fork_in_progress {
                        return Err(SyscallError::EAGAIN);
                    }
                    verify_vma_coverage(&mm2, addr, end)?;
                    if matches!(advice, MADV_DONTFORK | MADV_WIPEONFORK)
                        && mm2.is_range_sealed(addr, end)
                    {
                        return Err(SyscallError::EPERM);
                    }
                    if matches!(
                        advice,
                        MADV_DONTFORK | MADV_DOFORK | MADV_WIPEONFORK | MADV_KEEPONFORK
                    ) && crate::probes::has_uprobe_xol_in_range(tgid, mm_root_phys, addr, end)
                    {
                        return Err(SyscallError::EBUSY);
                    }
                    if matches!(advice, MADV_WIPEONFORK | MADV_KEEPONFORK) {
                        if let Some((&pb, &pe)) = mm2.mmap_regions.range(..addr).next_back() {
                            if pb.saturating_add(mmap_region_len(pe)) > addr
                                && (pe.is_shared() || pe.is_file())
                            {
                                return Err(SyscallError::EINVAL);
                            }
                        }
                        for (_, &re) in mm2.mmap_regions.range(addr..end) {
                            if re.is_shared() || re.is_file() {
                                return Err(SyscallError::EINVAL);
                            }
                        }
                    }
                    split_mmap_boundaries_with_sfps(
                        &mut mm2,
                        addr,
                        end,
                        true,
                        Some(&mut prepared_split_sfps2),
                        &mut retired_split_sfps2,
                    )?;
                    mm2.update_madv_flags(addr, end, set_bits, clear_bits)?;
                }
                drop(retired_split_sfps2);
                drop(prepared_split_sfps2);
                return Ok(0);
            }
            mm.update_madv_flags(addr, end, set_bits, clear_bits)?;
            return Ok(0);
        }
        if advice == MADV_REMOVE {
            enum RemoveTarget {
                SharedAnon {
                    region: Arc<crate::fork::SharedAnonRegion>,
                    clip_start: usize,
                    clip_end: usize,
                },
                SharedFile {
                    pages: crate::process::SharedFilePagesArc,
                    file_page_start: u64,
                    file_page_end: u64,
                },
            }
            let mut remove_targets: vec::Vec<RemoveTarget> = vec::Vec::new();
            let mut collect_remove = |rb: usize, re: MmapEntry| -> Result<(), SyscallError> {
                let rlen = mmap_region_len(re);
                let rend = rb.saturating_add(rlen);
                let clip_start = rb.max(addr);
                let clip_end = rend.min(end);
                if clip_start >= clip_end {
                    return Ok(());
                }
                if re.is_file() {
                    let fr = mm.file_regions.get(&rb).ok_or(SyscallError::EINVAL)?;
                    if fr.backing.mmio_phys_range().is_some() {
                        return Err(SyscallError::EOPNOTSUPP);
                    }
                    if !fr.backing.is_writable() {
                        return Err(SyscallError::EACCES);
                    }
                    let pages = fr
                        .shared_pages
                        .as_ref()
                        .map(Arc::clone)
                        .ok_or(SyscallError::EACCES)?;
                    let off_start = fr.file_offset.saturating_add((clip_start - rb) as u64);
                    let off_end = fr.file_offset.saturating_add((clip_end - rb) as u64);
                    remove_targets
                        .try_reserve(1)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    remove_targets.push(RemoveTarget::SharedFile {
                        pages,
                        file_page_start: off_start / 0x1000,
                        file_page_end: off_end.div_ceil(0x1000),
                    });
                } else {
                    let region = mm
                        .shared_regions
                        .get(&rb)
                        .map(Arc::clone)
                        .ok_or(SyscallError::EINVAL)?;
                    remove_targets
                        .try_reserve(1)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    remove_targets.push(RemoveTarget::SharedAnon {
                        region,
                        clip_start,
                        clip_end,
                    });
                }
                Ok(())
            };
            if let Some((&pb, &pe)) = mm.mmap_regions.range(..addr).next_back() {
                if pb.saturating_add(mmap_region_len(pe)) > addr {
                    collect_remove(pb, pe)?;
                }
            }
            for (&rb, &re) in mm.mmap_regions.range(addr..end) {
                collect_remove(rb, re)?;
            }
            drop(mm);
            drop(proc);
            for target in remove_targets {
                match target {
                    RemoveTarget::SharedAnon {
                        region,
                        clip_start,
                        clip_end,
                    } => {
                        region.zero_va_range(clip_start, clip_end)?;
                    }
                    RemoveTarget::SharedFile {
                        pages,
                        file_page_start,
                        file_page_end,
                    } => {
                        pages.zero_range(file_page_start, file_page_end)?;
                    }
                }
            }
            return Ok(0);
        }
        if matches!(advice, MADV_POPULATE_READ | MADV_POPULATE_WRITE) {
            let is_write = advice == MADV_POPULATE_WRITE;
            drop(mm);
            drop(proc);
            // Release both inhibit guards before driving fault handlers, which
            // may sleep indefinitely in `handle_userfault_block` or perform
            // swap/file I/O and already retry on transient fork/swap states.
            drop(_swap_inhibit);
            drop(_fork_inhibit);
            return madvise_populate_range(&mm_arc, pid, addr, end, is_write);
        }
        if advice == MADV_PAGEOUT {
            drop(mm);
            drop(proc);
            // `swap_out_user_range` bails out when `swap_out_inhibit > 0` and
            // serializes against `fork_in_progress` / `swap_out_in_progress`
            // internally, so both guards must drop before invoking it.
            drop(_swap_inhibit);
            drop(_fork_inhibit);
            let _ = crate::swap::swap_out_user_range(&process, addr, len_aligned)?;
            return Ok(0);
        }
        if !matches!(advice, MADV_DONTNEED | MADV_DONTNEED_LOCKED) {
            return Ok(0);
        }

        // Reject `MADV_DONTNEED` on MMIO / PFNMAP file VMAs (`VM_IO | VM_PFNMAP`
        // semantics): unmapping an MMIO private copy would leave an unrecoverable
        // fault hole because MMIO VMAs are not demand-pageable.
        let hits_mmio_file = {
            let prev_mmio = mm
                .mmap_regions
                .range(..addr)
                .next_back()
                .is_some_and(|(&pb, &pe)| {
                    pb.saturating_add(mmap_region_len(pe)) > addr
                        && pe.is_file()
                        && mm
                            .file_regions
                            .get(&pb)
                            .is_some_and(|fr| fr.backing.mmio_phys_range().is_some())
                });
            prev_mmio
                || mm.mmap_regions.range(addr..end).any(|(&rb, &re)| {
                    re.is_file()
                        && mm
                            .file_regions
                            .get(&rb)
                            .is_some_and(|fr| fr.backing.mmio_phys_range().is_some())
                })
        };
        if hits_mmio_file {
            return Err(SyscallError::EINVAL);
        }

        // Only private anonymous or private file VMAs that are not PROT_NONE
        // and not already UNFAULTED have frames to discard.
        let needs_discard = {
            let prev_hit = mm
                .mmap_regions
                .range(..addr)
                .next_back()
                .map(|(&pb, &pe)| {
                    pb.saturating_add(mmap_region_len(pe)) > addr
                        && !pe.is_prot_none()
                        && !pe.is_shared()
                        && !pe.is_unfaulted()
                })
                .unwrap_or(false);
            prev_hit
                || mm
                    .mmap_regions
                    .range(addr..end)
                    .any(|(_, &re)| !re.is_prot_none() && !re.is_shared() && !re.is_unfaulted())
        };
        if !needs_discard {
            return Ok(0);
        }

        // Only split boundary VMAs if a straddling boundary is an EAGER anonymous
        // mapping; already-LAZY_ANON and FILE VMAs can handle any interior
        // sub-range `[clip_start, clip_end)` without fragmenting the VMA.
        let boundary_needs_split = {
            let prev_eager = mm
                .mmap_regions
                .range(..addr)
                .next_back()
                .map(|(&pb, &pe)| {
                    pb.saturating_add(mmap_region_len(pe)) > addr
                        && !pe.is_prot_none()
                        && !pe.is_shared()
                        && !pe.is_file()
                        && !pe.is_lazy_anon()
                })
                .unwrap_or(false);
            let tail_eager = mm
                .mmap_regions
                .range(addr..end)
                .next_back()
                .map(|(&rb, &re)| {
                    rb.saturating_add(mmap_region_len(re)) > end
                        && !re.is_prot_none()
                        && !re.is_shared()
                        && !re.is_file()
                        && !re.is_lazy_anon()
                })
                .unwrap_or(false);
            prev_eager || tail_eager
        };
        if boundary_needs_split {
            match split_mmap_boundaries_with_sfps(
                &mut mm,
                addr,
                end,
                false,
                Some(&mut prepared_split_sfps),
                &mut retired_split_sfps,
            ) {
                Ok(()) => {}
                Err(SyscallError::EAGAIN) => {
                    drop(mm);
                    drop(proc);
                    drop(retired_split_sfps);
                    drop(_swap_inhibit);
                    drop(_fork_inhibit);
                    prepared_split_sfps = PreparedSplitSfps::default();
                    if !prepared_sfps_stale_retry {
                        if madvise_should_abort(&process) {
                            return Err(SyscallError::EINTR);
                        }
                        if rechecks == 0 {
                            return Err(SyscallError::EAGAIN);
                        }
                        rechecks -= 1;
                        match prepare_split_pinned_file_sfps(&process, addr, end) {
                            Ok(sfps) => {
                                prepared_split_sfps = sfps;
                                prepared_sfps_stale_retry = true;
                                continue;
                            }
                            Err(SyscallError::EAGAIN) => {
                                if madvise_should_abort(&process) {
                                    return Err(SyscallError::EINTR);
                                }
                                if yields == 0 {
                                    return Err(SyscallError::EAGAIN);
                                }
                                yields -= 1;
                                reschedule();
                                if madvise_should_abort(&process) {
                                    return Err(SyscallError::EINTR);
                                }
                                continue;
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        prepared_sfps_stale_retry = false;
                        if madvise_should_abort(&process) {
                            return Err(SyscallError::EINTR);
                        }
                        if rechecks == 0 || yields == 0 {
                            return Err(SyscallError::EAGAIN);
                        }
                        rechecks -= 1;
                        yields -= 1;
                        reschedule();
                        if madvise_should_abort(&process) {
                            return Err(SyscallError::EINTR);
                        }
                        continue;
                    }
                }
                Err(err) => return Err(err),
            }
        }

        // Collect `(vma_base, vma_len, clip_start, clip_len, old_flags, opt_file_region)`.
        let mut targets: vec::Vec<(
            usize,
            usize,
            usize,
            usize,
            usize,
            Option<crate::process::FileMmapRegion>,
        )> = vec::Vec::new();
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..addr).next_back() {
            let plen = mmap_region_len(pe);
            let pend = pb.saturating_add(plen);
            if pend > addr && !pe.is_prot_none() && !pe.is_shared() && !pe.is_unfaulted() {
                let clip_end = pend.min(end);
                let fr = if pe.is_file() {
                    mm.file_regions.get(&pb).cloned()
                } else {
                    None
                };
                targets.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
                targets.push((pb, plen, addr, clip_end - addr, pe.flags(), fr));
            }
        }
        for (&rb, &re) in mm.mmap_regions.range(addr..end) {
            if re.is_prot_none() || re.is_shared() || re.is_unfaulted() {
                continue;
            }
            let rlen = mmap_region_len(re);
            let clip_end = rb.saturating_add(rlen).min(end);
            let fr = if re.is_file() {
                mm.file_regions.get(&rb).cloned()
            } else {
                None
            };
            targets.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
            targets.push((rb, rlen, rb, clip_end - rb, re.flags(), fr));
        }

        // Ensure demand-fault PT ledger headroom before transitioning eager anon
        // or private file VMAs into demand-paged state.
        for &(rb, rlen, _, _, old_flags, ref fr) in &targets {
            let needs_pt_resv = match fr {
                None => (old_flags & MMAP_REGION_FLAG_LAZY_ANON) == 0,
                Some(f) => !f.shared && f.backing.mmio_phys_range().is_none(),
            };
            if needs_pt_resv {
                mm.reserve_shared_fault_pt(Some((rb, rlen)))
                    .map_err(|_| SyscallError::ENOMEM)?;
            }
        }
        for &(rb, _, _, _, _, _) in &targets {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.set_pending_mprotect();
            }
        }
        // Batch resident peak sampling once before discarding pages across targets.
        if !targets.is_empty() {
            let _ = mm.sample_hiwater_rss();
        }

        drop(mm);
        drop(proc);
        drop(retired_split_sfps);
        drop(prepared_split_sfps);
        break (
            tgid,
            mm_root_phys,
            mm_arc,
            targets,
            _fork_inhibit,
            _swap_inhibit,
        );
    };

    for idx in 0..dontneed_targets.len() {
        let (vma_base, vma_len, clip_start, clip_len, old_flags, opt_file) =
            dontneed_targets[idx].clone();
        // Round-4 P0-2 / Round-5 P0-3: Disarm and restore any uprobes in this `PENDING_MPROTECT`
        // range BEFORE `reload_file_private_range` / `unmap_vma_pt_range` unmaps
        // PTEs and releases physical frames.
        crate::probes::cleanup_uprobes_for_range(
            tgid,
            mm_root_phys,
            clip_start,
            clip_start.saturating_add(clip_len),
            true,
        );
        if let Some(fr) = opt_file {
            // `MADV_DONTNEED` on a `MAP_PRIVATE` file-backed VMA discards
            // private modifications by unmapping the range; subsequent faults
            // materialize fresh bytes from the backing file on demand.
            let discard_res: Result<(u64, usize), SyscallError> = (|| {
                let eof = fr.backing.file_size()?;
                let (removed, _tables) = unmap_vma_pt_range(clip_start, clip_len, false)?;
                Ok((eof, removed))
            })();
            let _proc = process.lock();
            let mut mm = mm_arc.lock();
            if let Some(slot) = mm.mmap_regions.get_mut(&vma_base) {
                slot.clear_pending_mprotect();
            }
            match discard_res {
                Ok((eof, removed)) => {
                    if let Some(live_fr) = mm.file_regions.get_mut(&vma_base) {
                        live_fr.mapped_eof = eof;
                        if !live_fr.shared && live_fr.backing.mmio_phys_range().is_none() {
                            let was_demand = live_fr.is_demand_paged();
                            live_fr.set_demand_paged(true);
                            if !was_demand {
                                let remaining = (vma_len / 0x1000).saturating_sub(removed);
                                mm.private_file_resident_pages = mm
                                    .private_file_resident_pages
                                    .saturating_add(remaining as u32);
                            } else {
                                mm.private_file_resident_pages = mm
                                    .private_file_resident_pages
                                    .saturating_sub(removed as u32);
                            }
                        }
                    }
                }
                Err(err) => {
                    for &(rem_base, _, _, _, _, _) in &dontneed_targets[idx + 1..] {
                        if let Some(slot) = mm.mmap_regions.get_mut(&rem_base) {
                            slot.clear_pending_mprotect();
                        }
                    }
                    return Err(err);
                }
            }
            continue;
        }
        // Keep intermediate PT tables charged in the ledger (M2-1 SLICE-4e):
        // the next zero-fill fault reuses them without PT churn.
        let (removed_leaf_count, _tables) = match unmap_vma_pt_range(clip_start, clip_len, false) {
            Ok(pair) => pair,
            Err(err) => {
                let mut mm = mm_arc.lock();
                for &(rem_base, _, _, _, _, _) in &dontneed_targets[idx..] {
                    if let Some(slot) = mm.mmap_regions.get_mut(&rem_base) {
                        slot.clear_pending_mprotect();
                    }
                }
                return Err(err);
            }
        };
        let _proc = process.lock();
        let mut mm = mm_arc.lock();
        commit_dontneed_anon_slot(&mut mm, vma_base, vma_len, clip_start, clip_len, old_flags);
        if (old_flags & MMAP_REGION_FLAG_LAZY_ANON) != 0 && removed_leaf_count > 0 {
            mm.lazy_anon_resident_bytes = mm
                .lazy_anon_resident_bytes
                .saturating_sub((removed_leaf_count as u64).saturating_mul(0x1000));
        }
    }

    Ok(0)
}

/// Prefault every page in `[addr, end)` for reading or writing (`MADV_POPULATE_READ` /
/// `MADV_POPULATE_WRITE`), materializing lazy anonymous, shared anonymous, swapped-out,
/// demand-paged ELF/file, and CoW pages cleanly without holding `Process` or `MmState` locks.
fn madvise_populate_range(
    mm_arc: &Arc<crate::process::MmLock>,
    pid: ProcessId,
    addr: usize,
    end: usize,
    is_write: bool,
) -> SyscallResult {
    use crate::fork::{CowFaultFailure, CowFaultResult, ElfDemandFaultError, SharedFaultResult};
    use crate::swap::SwapInError;
    use x86_64::structures::paging::PageTableFlags;
    use x86_64::VirtAddr;

    const MAX_PAGE_RETRIES: usize = 64;
    let mut va = addr;
    let mut pages_done = 0usize;
    while va < end {
        if (pages_done & 63) == 0 {
            if crate::signal::pending_fatal_signal(pid).is_some() {
                return Err(SyscallError::EINTR);
            }
            let _ = crate::scheduler_hook::cond_resched();
        }
        let mut populated = false;
        for _ in 0..MAX_PAGE_RETRIES {
            if crate::signal::pending_fatal_signal(pid).is_some() {
                return Err(SyscallError::EINTR);
            }
            let virt = VirtAddr::new(va as u64);
            let translated = unsafe {
                mm::page_table::with_current_manager(VirtAddr::new(0), |mgr| {
                    mgr.translate_with_flags(virt)
                })
            };
            match translated {
                Some((_, flags))
                    if flags.contains(PageTableFlags::USER_ACCESSIBLE)
                        && (!is_write || flags.contains(PageTableFlags::WRITABLE)) =>
                {
                    populated = true;
                    break;
                }
                Some((_, flags)) if !flags.contains(PageTableFlags::USER_ACCESSIBLE) => {
                    return Err(SyscallError::EFAULT);
                }
                Some((_, flags)) => {
                    if flags.contains(mm::page_table::PTE_UFFD_WP) {
                        let uffd_opt = {
                            let mm = mm_arc.lock();
                            mm.lookup_uffd_for_fault(
                                va,
                                crate::userfaultfd::UFFDIO_REGISTER_MODE_WP,
                            )
                        };
                        if let Some(uffd) = uffd_opt {
                            crate::userfaultfd::handle_userfault_block_for_syscall(
                                pid, uffd, va, true, true,
                            )?;
                            continue;
                        }
                        return Err(SyscallError::EFAULT);
                    }
                    match unsafe { crate::fork::handle_cow_page_fault(pid, va) } {
                        CowFaultResult::Handled => continue,
                        CowFaultResult::Busy | CowFaultResult::SwapOutInProgress => {
                            crate::scheduler_hook::force_reschedule();
                            continue;
                        }
                        CowFaultResult::NeedsReclaim => {
                            if crate::fork::reclaim_for_page_fault() {
                                continue;
                            }
                            return Err(SyscallError::ENOMEM);
                        }
                        CowFaultResult::Fatal(CowFaultFailure::OutOfMemory) => {
                            return Err(SyscallError::ENOMEM);
                        }
                        CowFaultResult::NotCow | CowFaultResult::Fatal(_) => {
                            return Err(SyscallError::EFAULT);
                        }
                    }
                }
                None => match unsafe {
                    crate::fork::handle_demand_page_fault(pid, va, is_write, false, true)
                } {
                    SharedFaultResult::Handled => continue,
                    SharedFaultResult::Busy => {
                        crate::scheduler_hook::force_reschedule();
                        continue;
                    }
                    SharedFaultResult::NeedsSwapIn(swap_pte) => {
                        match crate::swap::handle_swap_in_fault(pid, va, swap_pte) {
                            Ok(()) => continue,
                            Err(SwapInError::Retry) => {
                                crate::scheduler_hook::force_reschedule();
                                continue;
                            }
                            Err(SwapInError::Fatal) => {
                                return Err(SyscallError::EFAULT);
                            }
                        }
                    }
                    SharedFaultResult::NeedsElfDemand {
                        page_base,
                        mm_exec_gen,
                    } => {
                        match crate::fork::handle_elf_demand_page_fault(
                            pid,
                            page_base,
                            mm_exec_gen,
                            is_write,
                            false,
                        ) {
                            Ok(_) => continue,
                            Err(ElfDemandFaultError::DeferredIoThrottle) => {
                                return Err(SyscallError::EAGAIN);
                            }
                            Err(ElfDemandFaultError::Retry) => {
                                crate::scheduler_hook::force_reschedule();
                                continue;
                            }
                            Err(ElfDemandFaultError::Interrupted) => {
                                return Err(SyscallError::EINTR);
                            }
                            Err(ElfDemandFaultError::OutOfMemory) => {
                                return Err(SyscallError::ENOMEM);
                            }
                            Err(ElfDemandFaultError::Fatal | ElfDemandFaultError::Bus) => {
                                return Err(SyscallError::EFAULT);
                            }
                        }
                    }
                    SharedFaultResult::NeedsUserfault {
                        uffd,
                        page_va,
                        is_write: uw,
                        is_wp,
                    } => {
                        crate::userfaultfd::handle_userfault_block_for_syscall(
                            pid, uffd, page_va, uw, is_wp,
                        )?;
                        continue;
                    }
                    SharedFaultResult::NeedsReclaim => {
                        if crate::fork::reclaim_for_page_fault() {
                            continue;
                        }
                        return Err(SyscallError::ENOMEM);
                    }
                    SharedFaultResult::Fatal(CowFaultFailure::OutOfMemory) => {
                        return Err(SyscallError::ENOMEM);
                    }
                    SharedFaultResult::NotShared
                    | SharedFaultResult::Fatal(_)
                    | SharedFaultResult::Reentry(_) => {
                        return Err(SyscallError::EFAULT);
                    }
                },
            }
        }
        if !populated {
            return Err(SyscallError::EAGAIN);
        }
        va = va.saturating_add(0x1000);
        pages_done += 1;
    }
    Ok(0)
}

/// `mlock(2)` - lock pages in memory.
pub(super) fn sys_mlock(addr: usize, len: usize) -> SyscallResult {
    sys_mlock_inner(addr, len, false)
}

/// `mlock2(325)` - lock pages in memory with optional `MLOCK_ONFAULT`.
pub(super) fn sys_mlock2(addr: usize, len: usize, flags: i32) -> SyscallResult {
    const MLOCK_ONFAULT: i32 = 0x01;
    if (flags & !MLOCK_ONFAULT) != 0 {
        return Err(SyscallError::EINVAL);
    }
    sys_mlock_inner(addr, len, (flags & MLOCK_ONFAULT) != 0)
}

fn sys_mlock_inner(addr: usize, len: usize, onfault: bool) -> SyscallResult {
    if len == 0 {
        return Ok(0);
    }
    let start = addr & !0xfff;
    let raw_end = addr.checked_add(len).ok_or(SyscallError::ENOMEM)?;
    let end = raw_end.checked_add(0xfff).ok_or(SyscallError::ENOMEM)? & !0xfff;
    if end > USER_SPACE_TOP {
        return Err(SyscallError::ENOMEM);
    }
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if start < win_end && end > win_start {
        return Err(SyscallError::ENOMEM);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    let _swap_inhibit = SwapOutInhibitGuard::acquire_and_wait(&process);
    let mut prepared_split_sfps = prepare_split_pinned_file_sfps(&process, start, end)?;
    let mut retired_split_sfps: [Option<crate::process::SharedFilePagesArc>; 2] = [None, None];

    let (mm_arc, lazy_to_populate, file_to_populate) = {
        let proc = process.lock();
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        verify_vma_coverage(&mm, start, end)?;

        // Cannot lock unreadable PROT_NONE pages (Linux returns ENOMEM).
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..start).next_back() {
            if pb.saturating_add(mmap_region_len(pe)) > start && pe.is_prot_none() {
                return Err(SyscallError::ENOMEM);
            }
        }
        for (_, &re) in mm.mmap_regions.range(start..end) {
            if re.is_prot_none() {
                return Err(SyscallError::ENOMEM);
            }
        }

        split_mmap_boundaries_with_sfps(
            &mut mm,
            start,
            end,
            true,
            Some(&mut prepared_split_sfps),
            &mut retired_split_sfps,
        )?;

        let mut delta_bytes = 0u64;
        for (&rb, &re) in mm.mmap_regions.range(start..end) {
            let is_secret = re.is_shared()
                && !re.is_file()
                && mm.shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
            if !re.is_mlocked() && !is_secret {
                delta_bytes = delta_bytes.saturating_add(mmap_region_len(re) as u64);
            }
        }
        check_mlock_limit(&proc, &mm, delta_bytes)?;

        let mut lazy_targets: vec::Vec<(usize, usize, usize)> = vec::Vec::new();
        let mut file_targets: vec::Vec<(usize, usize, usize, crate::process::FileMmapRegion)> =
            vec::Vec::new();
        if !onfault {
            for (&rb, &re) in mm.mmap_regions.range(start..end) {
                if re.is_lazy_anon() && !re.is_shared() {
                    lazy_targets
                        .try_reserve(1)
                        .map_err(|_| SyscallError::ENOMEM)?;
                    lazy_targets.push((rb, mmap_region_len(re), re.flags()));
                } else if re.is_file() && !re.is_prot_none() {
                    if let Some(fr) = mm.file_regions.get(&rb) {
                        if (!fr.shared
                            || fr.shared_pages.as_ref().is_some_and(|s| s.fault_on_access))
                            && fr.is_demand_paged()
                            && fr.backing.mmio_phys_range().is_none()
                        {
                            file_targets
                                .try_reserve(1)
                                .map_err(|_| SyscallError::ENOMEM)?;
                            file_targets.push((rb, mmap_region_len(re), re.flags(), fr.clone()));
                        }
                    }
                }
            }
        }

        let need_swap_in = !onfault && crate::swap::has_active_swap();
        if lazy_targets.is_empty() && file_targets.is_empty() && !need_swap_in {
            let crate::process::MmState {
                mmap_regions,
                shared_regions,
                locked_vm_bytes,
                ..
            } = &mut *mm;
            for (&rb, slot) in mmap_regions.range_mut(start..end) {
                let is_secret = slot.is_shared()
                    && !slot.is_file()
                    && shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
                if !slot.is_mlocked() && !is_secret {
                    *slot = slot.with_mlocked();
                }
            }
            *locked_vm_bytes = locked_vm_bytes.saturating_add(delta_bytes);
            return Ok(0);
        }

        // Claim covered VMAs while we swap in and fault absent lazy pages outside locks.
        for (_, slot) in mm.mmap_regions.range_mut(start..end) {
            slot.claim_for_mlock();
        }
        drop(mm);
        (mm_arc, lazy_targets, file_targets)
    };
    drop(retired_split_sfps);
    drop(prepared_split_sfps);

    let mut progress = MlockPopulation::default();
    let mut pop_err: Option<SyscallError> = None;

    if !onfault && crate::swap::has_active_swap() {
        if let Err(e) = crate::swap::swap_in_user_range(&process, start, end - start) {
            pop_err = Some(e);
        }
    }

    if pop_err.is_none() {
        for &(vma_base, vma_len, vma_flags) in &lazy_to_populate {
            let mut pflags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if (vma_flags & MMAP_REGION_FLAG_PROT_WRITE) != 0 {
                pflags |= PageTableFlags::WRITABLE;
            }
            if (vma_flags & MMAP_REGION_FLAG_PROT_EXEC) == 0 {
                pflags |= PageTableFlags::NO_EXECUTE;
            }
            if let Err(e) = populate_absent_pages_in_range(vma_base, vma_len, pflags, &mut progress)
            {
                pop_err = Some(e);
                break;
            }
        }
    }

    let mut file_newly_installed = 0usize;
    let mut file_prev_resident = 0usize;
    if pop_err.is_none() {
        for &(vma_base, vma_len, vma_flags, ref fr) in &file_to_populate {
            if fr.shared {
                if let Err(err) = crate::fork::populate_locked_shared_file(&process, vma_base, fr) {
                    pop_err = Some(err);
                    break;
                }
                continue;
            }
            let mut pflags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if (vma_flags & MMAP_REGION_FLAG_PROT_WRITE) != 0 {
                pflags |= PageTableFlags::WRITABLE;
            }
            if (vma_flags & MMAP_REGION_FLAG_PROT_EXEC) == 0 {
                pflags |= PageTableFlags::NO_EXECUTE;
            }
            let mut installed = 0usize;
            let res = populate_absent_file_pages_in_range(
                vma_base,
                vma_len,
                fr,
                pflags,
                &mut progress.pt_frames,
                &mut progress.unledgered_pt_frames,
                &mut installed,
            );
            file_newly_installed = file_newly_installed.saturating_add(installed);
            if let Err(e) = res {
                pop_err = Some(e);
                break;
            }
            file_prev_resident =
                file_prev_resident.saturating_add((vma_len / 0x1000).saturating_sub(installed));
        }
    }

    let final_res = {
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        if pop_err.is_some() {
            mm.private_file_resident_pages = mm
                .private_file_resident_pages
                .saturating_add(file_newly_installed as u32);
        } else {
            mm.private_file_resident_pages = mm
                .private_file_resident_pages
                .saturating_sub(file_prev_resident as u32);
        }
        progress.account(&mut mm, proc.cgroup_id);

        if let Some(err) = pop_err {
            for (_, slot) in mm.mmap_regions.range_mut(start..end) {
                slot.clear_pending_mprotect();
            }
            Err(err)
        } else {
            for &(vma_base, _, _, _) in &file_to_populate {
                if let Some(live_fr) = mm.file_regions.get_mut(&vma_base) {
                    if !live_fr.shared {
                        live_fr.set_demand_paged(false);
                    }
                }
            }
            let mut newly_locked = 0u64;
            for (&rb, &re) in mm.mmap_regions.range(start..end) {
                let is_secret = re.is_shared()
                    && !re.is_file()
                    && mm.shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
                if !re.is_mlocked() && !is_secret {
                    newly_locked = newly_locked.saturating_add(re.len() as u64);
                }
            }
            if let Err(err) = check_mlock_limit(&proc, &mm, newly_locked) {
                for (_, slot) in mm.mmap_regions.range_mut(start..end) {
                    slot.clear_pending_mprotect();
                }
                Err(err)
            } else {
                {
                    let crate::process::MmState {
                        mmap_regions,
                        shared_regions,
                        ..
                    } = &mut *mm;
                    for (&rb, slot) in mmap_regions.range_mut(start..end) {
                        slot.clear_pending_mprotect();
                        let is_secret = slot.is_shared()
                            && !slot.is_file()
                            && shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
                        if !slot.is_mlocked() && !is_secret {
                            *slot = slot.with_mlocked();
                        }
                    }
                }
                mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_add(newly_locked);
                Ok(0)
            }
        }
    };
    drop(file_to_populate);
    final_res
}

/// `mincore(27)` - determine whether pages in `[addr, addr + length)`
/// are resident in physical memory.
///
/// Writes one byte per 4 KiB page to `vec` (`1` if present PTE, `0` otherwise).
/// Returns `EINVAL` if `addr` is not page-aligned, `ENOMEM` if any part of the
/// range is unmapped, and `EFAULT` if `vec` is not writable.
/// Single-pass Tier-1 fast path for `mincore(27)` on ranges `<= 256` pages (`<= 1 MiB`).
#[inline(never)]
pub(super) fn sys_mincore_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    addr: usize,
    length: usize,
    vec: *mut u8,
) -> Option<SyscallResult> {
    if (addr & 0xfff) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if length == 0 {
        return Some(Ok(0));
    }
    if vec.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let pages = match length.checked_add(0xfff) {
        Some(v) => v >> 12,
        None => return Some(Err(SyscallError::ENOMEM)),
    };
    if pages > 256 {
        return None;
    }
    let byte_len = match pages.checked_mul(0x1000) {
        Some(v) => v,
        None => return Some(Err(SyscallError::ENOMEM)),
    };
    let end = match addr.checked_add(byte_len) {
        Some(e) if e <= USER_SPACE_TOP => e,
        _ => return Some(Err(SyscallError::ENOMEM)),
    };
    let _ = end;

    let mut chunk_buf = [0u8; 256];
    let walk_res = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let root_phys = proc.memory_space as u64;
        if root_phys == 0 {
            return Err(SyscallError::ENOMEM);
        }
        let mm = proc.mm.lock();
        let walked = unsafe {
            mm::page_table::with_user_root_manager(root_phys, |mgr| -> Result<(), SyscallError> {
                for (i, slot) in chunk_buf.iter_mut().take(pages).enumerate() {
                    let va = addr + (i << 12);
                    let present_user = mgr.is_user_page_resident(x86_64::VirtAddr::new(va as u64));
                    if present_user {
                        *slot = 1;
                    } else {
                        let covered = (mm.vvar_va != 0 && va == mm.vvar_va)
                            || (mm.vdso_va != 0 && va == mm.vdso_va)
                            || (mm.brk_start != 0
                                && mm.brk > mm.brk_start
                                && va >= (mm.brk_start & !0xfff)
                                && va < ((mm.brk.saturating_add(0xfff)) & !0xfff))
                            || mm.has_elf_segment_overlap(va, va.saturating_add(0x1000))
                            || mm.mmap_regions.range(..=va).next_back().is_some_and(
                                |(&start, &entry)| {
                                    va < start.saturating_add(mmap_region_len(entry))
                                },
                            );
                        if !covered {
                            return Err(SyscallError::ENOMEM);
                        }
                        *slot = 0;
                    }
                }
                Ok(())
            })
        };
        match walked {
            Some(Ok(())) => Ok(()),
            Some(Err(e)) => Err(e),
            None => Err(SyscallError::ENOMEM),
        }
    })?;
    if let Err(e) = walk_res {
        return Some(Err(e));
    }
    match crate::usercopy::copy_to_user_safe(vec, &chunk_buf[..pages]) {
        Ok(()) => Some(Ok(0)),
        Err(_) => Some(Err(SyscallError::EFAULT)),
    }
}

/// Return the exclusive end VA of the mapping covering `va` in `mm` for
/// `mincore(2)` (including vvar/vDSO, brk, eager ELF segments, unfaulted
/// demand-paged ELF / BSS tails, and `mmap_regions`), or `None` if unmapped.
#[inline]
pub(crate) fn mincore_mm_covered_end(mm: &crate::process::MmState, va: usize) -> Option<usize> {
    if mm.vvar_va != 0 && va == mm.vvar_va {
        return Some(va.saturating_add(0x1000));
    }
    if mm.vdso_va != 0 && va == mm.vdso_va {
        return Some(va.saturating_add(0x1000));
    }
    if mm.brk_start != 0 && mm.brk > mm.brk_start {
        let brk_lo = mm.brk_start & !0xfff;
        let brk_end = (mm.brk.saturating_add(0xfff)) & !0xfff;
        if va >= brk_lo && va < brk_end {
            return Some(brk_end);
        }
    }
    if let Some(segs) = mm.elf_segments.as_deref() {
        for &(seg_start, seg_end) in segs {
            if va >= seg_start && va < seg_end {
                return Some(seg_end);
            }
        }
    }
    if let Some(dsegs) = mm.elf_demand_segments.as_deref() {
        for seg in dsegs {
            if va >= seg.page_base && va < seg.page_end {
                return Some(seg.page_end);
            }
        }
    }
    if let Some((&start, &entry)) = mm.mmap_regions.range(..=va).next_back() {
        let span_end = start.saturating_add(mmap_region_len(entry));
        if va < span_end {
            return Some(span_end);
        }
    }
    None
}

#[inline(never)]
pub(super) fn sys_mincore(addr: usize, length: usize, vec: *mut u8) -> SyscallResult {
    if (addr & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if length == 0 {
        return Ok(0);
    }
    if vec.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let pages = length.checked_add(0xfff).ok_or(SyscallError::ENOMEM)? >> 12;
    let byte_len = pages.checked_mul(0x1000).ok_or(SyscallError::ENOMEM)?;
    let end = addr.checked_add(byte_len).ok_or(SyscallError::ENOMEM)?;
    if end > USER_SPACE_TOP {
        return Err(SyscallError::ENOMEM);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    let mm_covered_end = mincore_mm_covered_end;

    // Phase 1: Validate full range coverage before writing any bytes to `vec`
    // so an unmapped hole / guard page fails atomically with `ENOMEM`, while
    // permitting live user stack, ELF segments, brk, vDSO, and mmap regions.
    // Bounded to at most 256 VMA/PTE steps per lock acquisition with O(VMA)
    // interval jumps and `cond_resched()` between slices so huge lazy/PROT_NONE
    // mappings never cause a non-preemptible CPU lockup.
    {
        let mut cursor = addr;
        while cursor < end {
            let next_cursor = {
                let proc = process.lock();
                let root_phys = proc.memory_space as u64;
                if root_phys == 0 {
                    return Err(SyscallError::ENOMEM);
                }
                let mm = proc.mm.lock();
                let checked = unsafe {
                    mm::page_table::with_user_root_manager(
                        root_phys,
                        |mgr| -> Result<usize, SyscallError> {
                            let mut va = cursor;
                            let mut steps = 0usize;
                            while va < end && steps < 256 {
                                steps += 1;
                                if let Some(span_end) = mm_covered_end(&mm, va) {
                                    va = span_end.min(end);
                                    continue;
                                }
                                let present_user =
                                    mgr.is_user_page_resident(x86_64::VirtAddr::new(va as u64));
                                if !present_user {
                                    return Err(SyscallError::ENOMEM);
                                }
                                va = va.saturating_add(0x1000);
                            }
                            Ok(va)
                        },
                    )
                };
                match checked {
                    Some(Ok(next_va)) => next_va,
                    Some(Err(e)) => return Err(e),
                    None => return Err(SyscallError::ENOMEM),
                }
            };
            if next_cursor <= cursor {
                return Err(SyscallError::ENOMEM);
            }
            cursor = next_cursor;
            if cursor < end {
                crate::scheduler_hook::cond_resched();
            }
        }
    }

    let mut page_idx = 0usize;
    let mut chunk_buf = [0u8; 256];
    while page_idx < pages {
        let chunk = (pages - page_idx).min(chunk_buf.len());
        {
            let proc = process.lock();
            let root_phys = proc.memory_space as u64;
            if root_phys == 0 {
                return Err(SyscallError::ENOMEM);
            }
            let _mm = proc.mm.lock();
            // SAFETY: `proc` and `_mm` locks pin `root_phys` alive; read-only walk.
            let walked = unsafe {
                mm::page_table::with_user_root_manager(root_phys, |mgr| {
                    for (i, slot) in chunk_buf.iter_mut().take(chunk).enumerate() {
                        let va = addr + ((page_idx + i) << 12);
                        *slot =
                            u8::from(mgr.is_user_page_resident(x86_64::VirtAddr::new(va as u64)));
                    }
                })
            };
            if walked.is_none() {
                return Err(SyscallError::ENOMEM);
            }
        }
        // Copy out strictly outside `Process` / `MmState` / `AS_PT_LOCKS`.
        let dst = (vec as usize)
            .checked_add(page_idx)
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        crate::usercopy::copy_to_user_safe(dst, &chunk_buf[..chunk])
            .map_err(|_| SyscallError::EFAULT)?;
        page_idx += chunk;
        if page_idx < pages {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok(0)
}

/// `munlock(2)` - unlock pages in memory.
pub(super) fn sys_munlock(addr: usize, len: usize) -> SyscallResult {
    if len == 0 {
        return Ok(0);
    }
    let start = addr & !0xfff;
    let raw_end = addr.checked_add(len).ok_or(SyscallError::ENOMEM)?;
    let end = raw_end.checked_add(0xfff).ok_or(SyscallError::ENOMEM)? & !0xfff;
    if end > USER_SPACE_TOP {
        return Err(SyscallError::ENOMEM);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    let mut prepared_split_sfps = prepare_split_pinned_file_sfps(&process, start, end)?;
    let mut retired_split_sfps: [Option<crate::process::SharedFilePagesArc>; 2] = [None, None];
    {
        let proc = process.lock();
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        verify_vma_coverage(&mm, start, end)?;
        split_mmap_boundaries_with_sfps(
            &mut mm,
            start,
            end,
            true,
            Some(&mut prepared_split_sfps),
            &mut retired_split_sfps,
        )?;

        let mut unlocked = 0u64;
        for (_, slot) in mm.mmap_regions.range_mut(start..end) {
            if slot.is_mlocked() {
                unlocked = unlocked.saturating_add(slot.len() as u64);
                *slot = slot.without_mlocked();
            }
        }
        mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_sub(unlocked);
    }
    drop(retired_split_sfps);
    drop(prepared_split_sfps);
    Ok(0)
}

/// `mseal(462)` - permanently seal virtual memory mappings against
/// `munmap`, `mprotect`, `mremap`, `MAP_FIXED`, and destructive `madvise`.
pub(super) fn sys_mseal(addr: usize, len: usize, flags: u64) -> SyscallResult {
    if flags != 0 || (addr & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if len == 0 {
        return Ok(0);
    }
    let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::EINVAL)? & !0xfff;
    let end = addr
        .checked_add(len_aligned)
        .filter(|&e| e <= USER_SPACE_TOP)
        .ok_or(SyscallError::ENOMEM)?;
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if addr < win_end && end > win_start {
        return Err(SyscallError::ENOMEM);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    let proc = process.lock();
    let mm_arc = Arc::clone(&proc.mm);
    let mut mm = mm_arc.lock();
    if mm.fork_in_progress {
        return Err(SyscallError::EAGAIN);
    }
    if crate::probes::has_uprobe_xol_in_range(proc.tgid, proc.memory_space as u64, addr, end) {
        return Err(SyscallError::EBUSY);
    }
    verify_vma_coverage(&mm, addr, end)?;
    mm.seal_range(addr, end)?;
    Ok(0)
}

/// Fast-leaf `mseal(addr, len, flags)` (462) avoiding `get_process` and `Arc::clone(&proc.mm)`.
#[inline(never)]
pub(super) fn sys_mseal_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    addr: usize,
    len: usize,
    flags: u64,
) -> Option<SyscallResult> {
    if flags != 0 || (addr & 0xfff) != 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    if len == 0 {
        return Some(Ok(0));
    }
    let Some(len_aligned) = len.checked_add(0xfff).map(|v| v & !0xfff) else {
        return Some(Err(SyscallError::EINVAL));
    };
    let Some(end) = addr
        .checked_add(len_aligned)
        .filter(|&e| e <= USER_SPACE_TOP)
    else {
        return Some(Err(SyscallError::ENOMEM));
    };
    let (win_start, win_end) = crate::elf_loader::user_mapping_reserved_window();
    if addr < win_end && end > win_start {
        return Some(Err(SyscallError::ENOMEM));
    }
    crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mut mm = proc.mm.lock();
        if mm.fork_in_progress || mm.fork_waiters > 0 {
            return None;
        }
        if crate::probes::has_uprobe_xol_in_range(proc.tgid, proc.memory_space as u64, addr, end) {
            return Some(Err(SyscallError::EBUSY));
        }
        if let Err(e) = verify_vma_coverage(&mm, addr, end) {
            return Some(Err(e));
        }
        if let Err(e) = mm.seal_range(addr, end) {
            return Some(Err(e));
        }
        Some(Ok(0))
    })?
}

/// `mlockall(2)` - lock current and/or future process mappings in RAM.
pub(super) fn sys_mlockall(flags: i32) -> SyscallResult {
    validate_mlockall_flags(flags)?;
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    let lock_current = (flags & MCL_CURRENT) != 0;
    let lock_onfault = (flags & MCL_ONFAULT) != 0;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    let _swap_inhibit = SwapOutInhibitGuard::acquire_and_wait(&process);

    let (mm_arc, swap_targets, lazy_to_populate, file_to_populate) = {
        let proc = process.lock();
        let mm_arc = Arc::clone(&proc.mm);
        let mut mm = mm_arc.lock();

        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        if !lock_current {
            mm.mlockall_flags = flags as u8;
            return Ok(0);
        }

        let mut delta_bytes = 0u64;
        for (&rb, &re) in mm.mmap_regions.iter() {
            if re.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            let is_secret = re.is_shared()
                && !re.is_file()
                && mm.shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
            if !re.is_prot_none() && !re.is_mlocked() && !is_secret {
                delta_bytes = delta_bytes.saturating_add(re.len() as u64);
            }
        }
        check_mlock_limit(&proc, &mm, delta_bytes)?;

        let need_swap_in = !lock_onfault && crate::swap::has_active_swap();
        let mut swap_targets: vec::Vec<(usize, usize)> = vec::Vec::new();
        let mut lazy_targets: vec::Vec<(usize, usize, usize)> = vec::Vec::new();
        let mut file_targets: vec::Vec<(usize, usize, usize, crate::process::FileMmapRegion)> =
            vec::Vec::new();
        if !lock_onfault {
            for (&rb, &re) in mm.mmap_regions.iter() {
                if !re.is_prot_none() && !re.is_shared() && !re.is_file() {
                    if need_swap_in {
                        swap_targets
                            .try_reserve(1)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        swap_targets.push((rb, re.len()));
                    }
                    if re.is_lazy_anon() {
                        lazy_targets
                            .try_reserve(1)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        lazy_targets.push((rb, re.len(), re.flags()));
                    }
                } else if !re.is_prot_none() && re.is_file() {
                    if let Some(fr) = mm.file_regions.get(&rb) {
                        if (!fr.shared
                            || fr.shared_pages.as_ref().is_some_and(|s| s.fault_on_access))
                            && fr.is_demand_paged()
                            && fr.backing.mmio_phys_range().is_none()
                        {
                            file_targets
                                .try_reserve(1)
                                .map_err(|_| SyscallError::ENOMEM)?;
                            file_targets.push((rb, re.len(), re.flags(), fr.clone()));
                        }
                    }
                }
            }
        }

        if lazy_targets.is_empty() && swap_targets.is_empty() && file_targets.is_empty() {
            let crate::process::MmState {
                mmap_regions,
                shared_regions,
                locked_vm_bytes,
                mlockall_flags,
                ..
            } = &mut *mm;
            for (&rb, slot) in mmap_regions.iter_mut() {
                let is_secret = slot.is_shared()
                    && !slot.is_file()
                    && shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
                if !slot.is_prot_none() && !slot.is_mlocked() && !is_secret {
                    *slot = slot.with_mlocked();
                }
            }
            *locked_vm_bytes = locked_vm_bytes.saturating_add(delta_bytes);
            *mlockall_flags = flags as u8;
            return Ok(0);
        }

        for &(rb, _) in &swap_targets {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.claim_for_mlock();
            }
        }
        for &(rb, _, _) in &lazy_targets {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.claim_for_mlock();
            }
        }
        for &(rb, _, _, _) in &file_targets {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.claim_for_mlock();
            }
        }
        drop(mm);
        (mm_arc, swap_targets, lazy_targets, file_targets)
    };

    let mut progress = MlockPopulation::default();
    let mut pop_err: Option<SyscallError> = None;

    for &(vma_base, vma_len) in &swap_targets {
        if let Err(e) = crate::swap::swap_in_user_range(&process, vma_base, vma_len) {
            pop_err = Some(e);
            break;
        }
    }

    if pop_err.is_none() {
        for &(vma_base, vma_len, vma_flags) in &lazy_to_populate {
            let mut pflags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if (vma_flags & MMAP_REGION_FLAG_PROT_WRITE) != 0 {
                pflags |= PageTableFlags::WRITABLE;
            }
            if (vma_flags & MMAP_REGION_FLAG_PROT_EXEC) == 0 {
                pflags |= PageTableFlags::NO_EXECUTE;
            }
            if let Err(e) = populate_absent_pages_in_range(vma_base, vma_len, pflags, &mut progress)
            {
                pop_err = Some(e);
                break;
            }
        }
    }

    let mut file_newly_installed = 0usize;
    let mut file_prev_resident = 0usize;
    if pop_err.is_none() {
        for &(vma_base, vma_len, vma_flags, ref fr) in &file_to_populate {
            if fr.shared {
                if let Err(err) = crate::fork::populate_locked_shared_file(&process, vma_base, fr) {
                    pop_err = Some(err);
                    break;
                }
                continue;
            }
            let mut pflags = PageTableFlags::PRESENT | PageTableFlags::USER_ACCESSIBLE;
            if (vma_flags & MMAP_REGION_FLAG_PROT_WRITE) != 0 {
                pflags |= PageTableFlags::WRITABLE;
            }
            if (vma_flags & MMAP_REGION_FLAG_PROT_EXEC) == 0 {
                pflags |= PageTableFlags::NO_EXECUTE;
            }
            let mut installed = 0usize;
            let res = populate_absent_file_pages_in_range(
                vma_base,
                vma_len,
                fr,
                pflags,
                &mut progress.pt_frames,
                &mut progress.unledgered_pt_frames,
                &mut installed,
            );
            file_newly_installed = file_newly_installed.saturating_add(installed);
            if let Err(e) = res {
                pop_err = Some(e);
                break;
            }
            file_prev_resident =
                file_prev_resident.saturating_add((vma_len / 0x1000).saturating_sub(installed));
        }
    }

    let final_res = {
        let proc = process.lock();
        let mut mm = mm_arc.lock();
        if pop_err.is_some() {
            mm.private_file_resident_pages = mm
                .private_file_resident_pages
                .saturating_add(file_newly_installed as u32);
        } else {
            mm.private_file_resident_pages = mm
                .private_file_resident_pages
                .saturating_sub(file_prev_resident as u32);
        }
        progress.account(&mut mm, proc.cgroup_id);

        for &(rb, _) in &swap_targets {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.clear_pending_mprotect();
            }
        }
        for &(rb, _, _) in &lazy_to_populate {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.clear_pending_mprotect();
            }
        }
        for &(rb, _, _, _) in &file_to_populate {
            if let Some(slot) = mm.mmap_regions.get_mut(&rb) {
                slot.clear_pending_mprotect();
            }
        }

        if let Some(err) = pop_err {
            Err(err)
        } else {
            for &(rb, _, _, _) in &file_to_populate {
                if let Some(live_fr) = mm.file_regions.get_mut(&rb) {
                    if !live_fr.shared {
                        live_fr.set_demand_paged(false);
                    }
                }
            }
            let mut newly_locked = 0u64;
            for (&rb, &re) in mm.mmap_regions.iter() {
                let is_secret = re.is_shared()
                    && !re.is_file()
                    && mm.shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
                if !re.is_prot_none() && !re.is_mlocked() && !is_secret {
                    newly_locked = newly_locked.saturating_add(re.len() as u64);
                }
            }
            if let Err(err) = check_mlock_limit(&proc, &mm, newly_locked) {
                Err(err)
            } else {
                {
                    let crate::process::MmState {
                        mmap_regions,
                        shared_regions,
                        ..
                    } = &mut *mm;
                    for (&rb, slot) in mmap_regions.iter_mut() {
                        let is_secret = slot.is_shared()
                            && !slot.is_file()
                            && shared_regions.get(&rb).is_some_and(|sr| sr.is_secret());
                        if !slot.is_prot_none() && !slot.is_mlocked() && !is_secret {
                            *slot = slot.with_mlocked();
                        }
                    }
                }
                mm.locked_vm_bytes = mm.locked_vm_bytes.saturating_add(newly_locked);
                mm.mlockall_flags = flags as u8;
                Ok(0)
            }
        }
    };
    drop(file_to_populate);
    final_res
}

/// `munlockall(2)` - unlock all process mappings.
pub(super) fn sys_munlockall_on_cpu(cpu: usize, pid: ProcessId) -> SyscallResult {
    if let Some(Some(res)) = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mut mm = proc.mm.lock();
        if mm.fork_in_progress || mm.fork_waiters > 0 {
            return None;
        }
        if mm.locked_vm_bytes != 0 {
            for (_, slot) in mm.mmap_regions.iter_mut() {
                if slot.is_mlocked() {
                    *slot = slot.without_mlocked();
                }
            }
            mm.locked_vm_bytes = 0;
        }
        mm.mlockall_flags = 0;
        Some(Ok(0))
    }) {
        return res;
    }
    sys_munlockall()
}

pub(super) fn sys_munlockall() -> SyscallResult {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
    let proc = process.lock();
    let mm_arc = Arc::clone(&proc.mm);
    let mut mm = mm_arc.lock();

    if mm.fork_in_progress {
        return Err(SyscallError::EAGAIN);
    }
    for (_, slot) in mm.mmap_regions.iter_mut() {
        if slot.is_mlocked() {
            *slot = slot.without_mlocked();
        }
    }
    mm.locked_vm_bytes = 0;
    mm.mlockall_flags = 0;
    Ok(0)
}

/// Read up to `want` bytes starting at `file_off` into `dst[..want]`,
/// looping on short reads until `want` bytes or EOF (`0`). Remaining bytes in
/// `dst[..0x1000]` stay zero-filled (ELF `.bss` tail-page zeroing).
fn read_file_page_bytes(
    backing: &dyn crate::process::MmapFileBacking,
    file_off: u64,
    dst: &mut [u8],
) -> Result<(), SyscallError> {
    let mut done = 0usize;
    while done < dst.len() {
        let n = backing.read_at(file_off.saturating_add(done as u64), &mut dst[done..])?;
        if n == 0 {
            break;
        }
        done += n;
    }
    Ok(())
}

/// Populate private frames for a `MAP_PRIVATE` file-backed mapping in
/// bounded chunks (`POPULATE_CHUNK_PAGES = 64`), with file I/O and frame
/// allocation strictly outside `Process`, `MmState`, and `PT_LOCK` (IF=1).
///
/// Pages wholly beyond `file_size` (`file_page_copy_len == None`) are left
/// unmapped so Ring-3 accesses deliver `SIGBUS`. On any error, unmaps the
/// already-populated prefix, frees data frames, and returns any pruned table
/// frames for Phase-3 ledger reconciliation.
fn populate_file_private_pages(
    base: usize,
    len: usize,
    page_flags: x86_64::structures::paging::PageTableFlags,
    backing: &dyn crate::process::MmapFileBacking,
    file_offset: u64,
    file_size: u64,
) -> Result<
    vec::Vec<x86_64::structures::paging::PhysFrame>,
    (
        SyscallError,
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        usize,
    ),
> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
    let total_pages = len / 0x1000;
    let mut all_pt_frames: vec::Vec<PhysFrame> = vec::Vec::new();
    let mut mapped_prefix_bytes = 0usize;
    let mut cursor = 0usize;

    let rollback = |mapped_bytes: usize,
                    err: SyscallError,
                    mut recorded: vec::Vec<PhysFrame>,
                    mut extra: vec::Vec<PhysFrame>|
     -> (SyscallError, vec::Vec<PhysFrame>, usize) {
        let mut tables = if mapped_bytes > 0 {
            unmap_vma_pt_range(base, mapped_bytes, true)
                .map(|(_, t)| t)
                .unwrap_or_default()
        } else {
            vec::Vec::new()
        };
        let survivors = crate::populate::count_unpruned(&mut recorded, &mut tables)
            .saturating_add(crate::populate::count_unpruned(&mut extra, &mut tables));
        (err, tables, survivors)
    };

    while cursor < total_pages {
        let batch = (total_pages - cursor).min(CHUNK);
        let mut staged_frames = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK];
        let mut staged_vas = [0usize; CHUNK];
        let mut staged_len = 0usize;

        for i in 0..batch {
            let page_idx = cursor + i;
            let Some(copy_len) = file_page_copy_len(file_offset, page_idx, file_size) else {
                // Wholly beyond EOF: leave non-present so Ring-3 access raises SIGBUS.
                continue;
            };
            let Some(frame) = mm::buddy_allocator::alloc_physical_pages(1) else {
                if staged_len > 0 {
                    mm::buddy_allocator::free_physical_pages_batch(&staged_frames[..staged_len]);
                }
                return Err(rollback(
                    mapped_prefix_bytes,
                    SyscallError::ENOMEM,
                    all_pt_frames,
                    vec::Vec::new(),
                ));
            };
            let direct = mm::phys_to_virt(frame.start_address());
            // lint-repr-c-copy: allow (raw 4 KiB page frame backing buffer, not a repr(C) struct)
            let page_slice =
                unsafe { core::slice::from_raw_parts_mut(direct.as_mut_ptr::<u8>(), 0x1000) };
            page_slice.fill(0);
            let page_file_off =
                file_offset.saturating_add((page_idx as u64).saturating_mul(0x1000));
            if let Err(io_err) =
                read_file_page_bytes(backing, page_file_off, &mut page_slice[..copy_len])
            {
                mm::buddy_allocator::free_physical_pages(frame, 1);
                if staged_len > 0 {
                    mm::buddy_allocator::free_physical_pages_batch(&staged_frames[..staged_len]);
                }
                return Err(rollback(
                    mapped_prefix_bytes,
                    io_err,
                    all_pt_frames,
                    vec::Vec::new(),
                ));
            }
            staged_frames[staged_len] = frame;
            staged_vas[staged_len] = base + page_idx * 0x1000;
            staged_len += 1;
        }

        if staged_len > 0 {
            let mut recorder = RecordingFrameAllocator::new();
            let mut mapped_in_chunk = 0usize;
            let map_res: Result<(), SyscallError> = unsafe {
                with_current_manager(VirtAddr::new(0), |manager| {
                    for idx in 0..staged_len {
                        let page = Page::containing_address(VirtAddr::new(staged_vas[idx] as u64));
                        if manager
                            .map_page_with_rmap_flags(
                                page,
                                staged_frames[idx],
                                page_flags,
                                mm::RMAP_FLAG_ANON,
                                &mut recorder,
                            )
                            .is_err()
                        {
                            return Err(SyscallError::ENOMEM);
                        }
                        mapped_in_chunk += 1;
                    }
                    Ok(())
                })
            };
            if mapped_in_chunk < staged_len {
                mm::buddy_allocator::free_physical_pages_batch(
                    &staged_frames[mapped_in_chunk..staged_len],
                );
            }
            let chunk_pt = recorder.take_pt_frames();
            if let Err(err) = map_res {
                let fail_span = (cursor + batch) * 0x1000;
                return Err(rollback(fail_span, err, all_pt_frames, chunk_pt));
            }
            if all_pt_frames.try_reserve(chunk_pt.len()).is_err() {
                let fail_span = (cursor + batch) * 0x1000;
                return Err(rollback(
                    fail_span,
                    SyscallError::ENOMEM,
                    all_pt_frames,
                    chunk_pt,
                ));
            }
            all_pt_frames.extend(chunk_pt);
        }

        cursor += batch;
        mapped_prefix_bytes = cursor * 0x1000;
        if cursor < total_pages {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok(all_pt_frames)
}

/// Populate `MAP_SHARED` file-backed pages directly from `PAGE_CACHE`
/// in bounded chunks (`POPULATE_CHUNK_PAGES = 64`), strictly outside `Process`,
/// `MmState`, and `PT_LOCK` (IF=1).
///
/// Each page within `file_size` is fetched via `backing.get_or_load_page`,
/// pinned with `PAGE_REF_COUNT.acquire_external_shared_pair` (+1 owner pin held
/// by `SharedFilePages` + 1 PTE mapping pin), and mapped directly into the
/// Zero-copy `MAP_SHARED` device MMIO mapper (e.g. `/dev/fb0` GOP framebuffer).
///
/// Maps validated hardware physical frames directly into the user page table
/// with `NO_EXECUTE | WRITE_THROUGH` (no buddy frame allocation and no
/// `PAGE_REF_COUNT` mutation, so `munmap`/exit never frees device MMIO frames).
fn populate_mmio_shared_pages(
    base: usize,
    len: usize,
    page_flags: x86_64::structures::paging::PageTableFlags,
    mmio_phys: u64,
    mmio_size: u64,
    file_offset: u64,
) -> Result<
    vec::Vec<x86_64::structures::paging::PhysFrame>,
    (
        SyscallError,
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        usize,
    ),
> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
    if mmio_phys == 0 || mmio_phys % 0x1000 != 0 || mmio_size == 0 || file_offset % 0x1000 != 0 {
        return Err((SyscallError::EINVAL, vec::Vec::new(), 0));
    }
    let mmio_size_aligned = mmio_size
        .checked_add(0xFFF)
        .map(|v| v & !0xFFF)
        .ok_or_else(|| (SyscallError::EINVAL, vec::Vec::new(), 0))?;
    let end_off = file_offset
        .checked_add(len as u64)
        .ok_or_else(|| (SyscallError::EINVAL, vec::Vec::new(), 0))?;
    if end_off > mmio_size_aligned {
        return Err((SyscallError::EINVAL, vec::Vec::new(), 0));
    }
    let start_phys = mmio_phys
        .checked_add(file_offset)
        .ok_or_else(|| (SyscallError::EINVAL, vec::Vec::new(), 0))?;
    if start_phys.checked_add(len as u64).is_none() {
        return Err((SyscallError::EINVAL, vec::Vec::new(), 0));
    }

    // Never allow executable device MMIO mappings; use PWT (write-through / WC friendly).
    let mmio_flags = page_flags | PageTableFlags::NO_EXECUTE | PageTableFlags::WRITE_THROUGH;
    let total_pages = len / 0x1000;
    let mut all_pt_frames: vec::Vec<PhysFrame> = vec::Vec::new();
    let mut cursor = 0usize;

    while cursor < total_pages {
        let batch = (total_pages - cursor).min(CHUNK);
        let mut recorder = RecordingFrameAllocator::new();
        let map_res: Result<(), SyscallError> = unsafe {
            with_current_manager(VirtAddr::new(0), |manager| {
                for i in 0..batch {
                    let page_idx = cursor + i;
                    let va = VirtAddr::new((base + page_idx * 0x1000) as u64);
                    let pa = PhysAddr::new(start_phys + (page_idx as u64) * 0x1000);
                    let page = Page::containing_address(va);
                    let frame = PhysFrame::containing_address(pa);
                    // Device MMIO frames are not RAM and are excluded from rmap (rmap_flags = 0).
                    if manager
                        .map_page_with_rmap_flags(page, frame, mmio_flags, 0, &mut recorder)
                        .is_err()
                    {
                        return Err(SyscallError::ENOMEM);
                    }
                }
                Ok(())
            })
        };
        let mut chunk_pt = recorder.take_pt_frames();
        if let Err(err) = map_res {
            let mapped_bytes = (cursor + batch) * 0x1000;
            let mut tables = unmap_vma_pt_range(base, mapped_bytes, true)
                .map(|(_, t)| t)
                .unwrap_or_default();
            let survivors = crate::populate::count_unpruned(&mut all_pt_frames, &mut tables)
                .saturating_add(crate::populate::count_unpruned(&mut chunk_pt, &mut tables));
            return Err((err, tables, survivors));
        }
        if all_pt_frames.try_reserve(chunk_pt.len()).is_err() {
            let mapped_bytes = (cursor + batch) * 0x1000;
            let mut tables = unmap_vma_pt_range(base, mapped_bytes, true)
                .map(|(_, t)| t)
                .unwrap_or_default();
            let survivors = crate::populate::count_unpruned(&mut all_pt_frames, &mut tables)
                .saturating_add(crate::populate::count_unpruned(&mut chunk_pt, &mut tables));
            return Err((SyscallError::ENOMEM, tables, survivors));
        }
        all_pt_frames.extend(chunk_pt);
        cursor += batch;
    }

    Ok(all_pt_frames)
}

/// process page table. Pages wholly beyond EOF stay unmapped (`SIGBUS` 135).
fn populate_file_shared_pages(
    base: usize,
    len: usize,
    page_flags: x86_64::structures::paging::PageTableFlags,
    backing: &Arc<dyn crate::process::MmapFileBacking>,
    file_offset: u64,
    file_size: u64,
) -> Result<
    (
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        crate::process::SharedFilePagesArc,
    ),
    (
        SyscallError,
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        usize,
    ),
> {
    populate_file_shared_pages_with_seed(
        base,
        len,
        page_flags,
        backing,
        file_offset,
        file_size,
        None,
    )
}

fn populate_file_shared_pages_with_seed(
    base: usize,
    len: usize,
    page_flags: x86_64::structures::paging::PageTableFlags,
    backing: &Arc<dyn crate::process::MmapFileBacking>,
    file_offset: u64,
    file_size: u64,
    seed_sfp: Option<&crate::process::SharedFilePages>,
) -> Result<
    (
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        crate::process::SharedFilePagesArc,
    ),
    (
        SyscallError,
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        usize,
    ),
> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PageTableFlags, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
    let total_pages = len / 0x1000;
    let base_file_page = file_offset / 0x1000;
    let writable = page_flags.contains(PageTableFlags::WRITABLE) && backing.is_writable();
    let shared_pages = match crate::process::SharedFilePages::try_new(
        Arc::clone(backing),
        writable,
        base_file_page,
        total_pages,
    ) {
        Ok(sp) => sp,
        Err(err) => return Err((err, vec::Vec::new(), 0)),
    };
    if let Some(seed) = seed_sfp {
        if let Err(err) = shared_pages.inherit_pins_from(
            seed,
            base_file_page,
            base_file_page.saturating_add(total_pages as u64),
        ) {
            drop(shared_pages);
            return Err((err, vec::Vec::new(), 0));
        }
    }
    if shared_pages.fault_on_access {
        return Ok((vec::Vec::new(), shared_pages));
    }

    let mut all_pt_frames: vec::Vec<PhysFrame> = vec::Vec::new();
    let mut mapped_prefix_bytes = 0usize;
    let mut cursor = 0usize;

    let rollback = |mapped_bytes: usize,
                    err: SyscallError,
                    shared_pages: crate::process::SharedFilePagesArc,
                    mut recorded: vec::Vec<PhysFrame>,
                    mut extra: vec::Vec<PhysFrame>|
     -> (SyscallError, vec::Vec<PhysFrame>, usize) {
        // Detach all installed PTEs FIRST so `PAGE_REF_COUNT` drops PTE pins
        // while `shared_pages` still holds every owner pin, then drop `shared_pages`.
        let mut tables = if mapped_bytes > 0 {
            unmap_vma_pt_range(base, mapped_bytes, true)
                .map(|(_, t)| t)
                .unwrap_or_default()
        } else {
            vec::Vec::new()
        };
        let survivors = crate::populate::count_unpruned(&mut recorded, &mut tables)
            .saturating_add(crate::populate::count_unpruned(&mut extra, &mut tables));
        drop(shared_pages);
        (err, tables, survivors)
    };

    while cursor < total_pages {
        let batch = (total_pages - cursor).min(CHUNK);
        let mut staged_frames = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK];
        let mut staged_vas = [0usize; CHUNK];
        let mut staged_len = 0usize;

        for i in 0..batch {
            let page_idx = cursor + i;
            if file_page_copy_len(file_offset, page_idx, file_size).is_none() {
                // Wholly beyond EOF: leave unmapped so Ring-3 access raises SIGBUS.
                continue;
            }
            let file_page_idx = base_file_page.saturating_add(page_idx as u64);
            let page_entry = match shared_pages.get_or_load_page(file_page_idx) {
                Ok(p) => p,
                Err(err) => {
                    for idx in 0..staged_len {
                        let _ = crate::fork::PAGE_REF_COUNT
                            .release(staged_frames[idx].start_address().as_u64() as usize);
                    }
                    return Err(rollback(
                        mapped_prefix_bytes,
                        err,
                        shared_pages,
                        all_pt_frames,
                        vec::Vec::new(),
                    ));
                }
            };
            let phys = page_entry.physical_address() as usize;
            if crate::fork::PAGE_REF_COUNT
                .acquire_external_shared_pair(phys)
                .is_err()
            {
                drop(page_entry);
                for idx in 0..staged_len {
                    let _ = crate::fork::PAGE_REF_COUNT
                        .release(staged_frames[idx].start_address().as_u64() as usize);
                }
                return Err(rollback(
                    mapped_prefix_bytes,
                    SyscallError::ENOMEM,
                    shared_pages,
                    all_pt_frames,
                    vec::Vec::new(),
                ));
            }
            // Do NOT eagerly mark clean newly-mapped pages dirty; hardware sets
            // `PageTableFlags::DIRTY` on actual Ring-3 stores, which `msync` and
            // teardown harvest into `PAGE_CACHE.mark_dirty`.
            let _ = writable;
            shared_pages.insert_initial_slot(page_idx, page_entry);
            staged_frames[staged_len] = PhysFrame::containing_address(PhysAddr::new(phys as u64));
            staged_vas[staged_len] = base + page_idx * 0x1000;
            staged_len += 1;
        }

        if staged_len > 0 {
            let mut recorder = RecordingFrameAllocator::new();
            let mut mapped_in_chunk = 0usize;
            let map_res: Result<(), SyscallError> = unsafe {
                with_current_manager(VirtAddr::new(0), |manager| {
                    for idx in 0..staged_len {
                        let page = Page::containing_address(VirtAddr::new(staged_vas[idx] as u64));
                        if manager
                            .map_page_with_rmap_flags(
                                page,
                                staged_frames[idx],
                                page_flags,
                                mm::RMAP_FLAG_FILE | mm::RMAP_FLAG_SHARED,
                                &mut recorder,
                            )
                            .is_err()
                        {
                            return Err(SyscallError::ENOMEM);
                        }
                        mapped_in_chunk += 1;
                    }
                    Ok(())
                })
            };
            // Release the PTE pin (+1) for any staged page whose PTE was not installed;
            // its owner pin (+1) will be released when `shared_pages` drops on rollback.
            for idx in mapped_in_chunk..staged_len {
                let _ = crate::fork::PAGE_REF_COUNT
                    .release(staged_frames[idx].start_address().as_u64() as usize);
            }
            let chunk_pt = recorder.take_pt_frames();
            if let Err(err) = map_res {
                let fail_span = (cursor + batch) * 0x1000;
                return Err(rollback(
                    fail_span,
                    err,
                    shared_pages,
                    all_pt_frames,
                    chunk_pt,
                ));
            }
            if all_pt_frames.try_reserve(chunk_pt.len()).is_err() {
                let fail_span = (cursor + batch) * 0x1000;
                return Err(rollback(
                    fail_span,
                    SyscallError::ENOMEM,
                    shared_pages,
                    all_pt_frames,
                    chunk_pt,
                ));
            }
            all_pt_frames.extend(chunk_pt);
        }

        cursor += batch;
        mapped_prefix_bytes = cursor * 0x1000;
        if cursor < total_pages {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok((all_pt_frames, shared_pages))
}

/// Remap already-pinned `PageCacheEntry` frames from a retained `SharedFilePages`
/// back into `[base, base + len)` with `page_flags`, acquiring only the new PTE
/// mapping pin (+1) per mapped page so peer `Arc<SharedFilePages>` identity and
/// any unstaged dirty state remain intact.
fn remap_existing_shared_file_pages(
    base: usize,
    len: usize,
    page_flags: x86_64::structures::paging::PageTableFlags,
    shared_pages: &crate::process::SharedFilePages,
    file_offset: u64,
    file_size: u64,
) -> Result<
    vec::Vec<x86_64::structures::paging::PhysFrame>,
    (
        SyscallError,
        vec::Vec<x86_64::structures::paging::PhysFrame>,
        usize,
    ),
> {
    use mm::page_table::with_current_manager;
    use x86_64::structures::paging::{Page, PhysFrame};
    use x86_64::{PhysAddr, VirtAddr};

    const CHUNK: usize = crate::populate::POPULATE_CHUNK_PAGES;
    let total_pages = len / 0x1000;
    let vma_start = file_offset / 0x1000;
    // Even a retained cache pin needs a fresh storage check after hole punch.
    if shared_pages.fault_on_access {
        return Ok(vec::Vec::new());
    }
    let Some(base_slot_u64) = vma_start.checked_sub(shared_pages.base_file_page) else {
        return Err((SyscallError::EINVAL, vec::Vec::new(), 0));
    };
    let base_slot = base_slot_u64 as usize;

    let mut all_pt_frames: vec::Vec<PhysFrame> = vec::Vec::new();
    let mut mapped_prefix_bytes = 0usize;
    let mut cursor = 0usize;

    let rollback = |mapped_bytes: usize,
                    err: SyscallError,
                    mut recorded: vec::Vec<PhysFrame>,
                    mut extra: vec::Vec<PhysFrame>|
     -> (SyscallError, vec::Vec<PhysFrame>, usize) {
        // Release ONLY the PTE mapping pins installed by this remap;
        // `shared_pages` retains every owner pin.
        let mut tables = if mapped_bytes > 0 {
            unmap_vma_pt_range(base, mapped_bytes, true)
                .map(|(_, t)| t)
                .unwrap_or_default()
        } else {
            vec::Vec::new()
        };
        let survivors = crate::populate::count_unpruned(&mut recorded, &mut tables)
            .saturating_add(crate::populate::count_unpruned(&mut extra, &mut tables));
        (err, tables, survivors)
    };

    while cursor < total_pages {
        let batch = (total_pages - cursor).min(CHUNK);
        let mut staged_frames = [PhysFrame::containing_address(PhysAddr::new(0)); CHUNK];
        let mut staged_vas = [0usize; CHUNK];
        let mut staged_len = 0usize;

        for i in 0..batch {
            let page_idx = cursor + i;
            if file_page_copy_len(file_offset, page_idx, file_size).is_none() {
                continue;
            }
            let Some(page_entry) = shared_pages.slot_get(base_slot + page_idx) else {
                for idx in 0..staged_len {
                    let _ = crate::fork::PAGE_REF_COUNT
                        .release(staged_frames[idx].start_address().as_u64() as usize);
                }
                return Err(rollback(
                    mapped_prefix_bytes,
                    SyscallError::EFAULT,
                    all_pt_frames,
                    vec::Vec::new(),
                ));
            };
            let phys = page_entry.physical_address() as usize;
            if crate::fork::PAGE_REF_COUNT
                .acquire_shared_mapping(phys)
                .is_err()
            {
                for idx in 0..staged_len {
                    let _ = crate::fork::PAGE_REF_COUNT
                        .release(staged_frames[idx].start_address().as_u64() as usize);
                }
                return Err(rollback(
                    mapped_prefix_bytes,
                    SyscallError::ENOMEM,
                    all_pt_frames,
                    vec::Vec::new(),
                ));
            }
            staged_frames[staged_len] = PhysFrame::containing_address(PhysAddr::new(phys as u64));
            staged_vas[staged_len] = base + page_idx * 0x1000;
            staged_len += 1;
        }

        if staged_len > 0 {
            let mut recorder = RecordingFrameAllocator::new();
            let mut mapped_in_chunk = 0usize;
            let map_res: Result<(), SyscallError> = unsafe {
                with_current_manager(VirtAddr::new(0), |manager| {
                    for idx in 0..staged_len {
                        let page = Page::containing_address(VirtAddr::new(staged_vas[idx] as u64));
                        if manager
                            .map_page_with_rmap_flags(
                                page,
                                staged_frames[idx],
                                page_flags,
                                mm::RMAP_FLAG_FILE | mm::RMAP_FLAG_SHARED,
                                &mut recorder,
                            )
                            .is_err()
                        {
                            return Err(SyscallError::ENOMEM);
                        }
                        mapped_in_chunk += 1;
                    }
                    Ok(())
                })
            };
            for idx in mapped_in_chunk..staged_len {
                let _ = crate::fork::PAGE_REF_COUNT
                    .release(staged_frames[idx].start_address().as_u64() as usize);
            }
            let chunk_pt = recorder.take_pt_frames();
            if let Err(err) = map_res {
                let fail_span = (cursor + batch) * 0x1000;
                return Err(rollback(fail_span, err, all_pt_frames, chunk_pt));
            }
            if all_pt_frames.try_reserve(chunk_pt.len()).is_err() {
                let fail_span = (cursor + batch) * 0x1000;
                return Err(rollback(
                    fail_span,
                    SyscallError::ENOMEM,
                    all_pt_frames,
                    chunk_pt,
                ));
            }
            all_pt_frames.extend(chunk_pt);
        }

        cursor += batch;
        mapped_prefix_bytes = cursor * 0x1000;
        if cursor < total_pages {
            crate::scheduler_hook::cond_resched();
        }
    }

    Ok(all_pt_frames)
}

/// Linux `msync(2)` flags.
pub const MS_ASYNC: i32 = 1;
pub const MS_INVALIDATE: i32 = 2;
pub const MS_SYNC: i32 = 4;

/// Pure `msync(2)` argument & flag validator matching Linux `mm/msync.c`.
/// Returns `Ok(None)` when `len == 0` (no-op after flag/alignment validation),
/// or `Ok(Some(end))` for a non-empty page-aligned span `[addr, end)`.
#[inline]
pub(super) fn validate_msync_args(
    addr: usize,
    len: usize,
    flags: i32,
) -> Result<Option<usize>, SyscallError> {
    let valid_mask = MS_ASYNC | MS_INVALIDATE | MS_SYNC;
    if (flags & !valid_mask) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (flags & MS_ASYNC) != 0 && (flags & MS_SYNC) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if (addr & 0xfff) != 0 {
        return Err(SyscallError::EINVAL);
    }
    if len == 0 {
        return Ok(None);
    }
    let len_aligned = len.checked_add(0xfff).ok_or(SyscallError::ENOMEM)? & !0xfff;
    let end = addr.checked_add(len_aligned).ok_or(SyscallError::ENOMEM)?;
    if end > USER_SPACE_TOP {
        return Err(SyscallError::ENOMEM);
    }
    Ok(Some(end))
}

/// Fast-leaf `msync(addr, len, flags)` (26) for `MS_ASYNC` / non-shared regions
/// without `PROCESS_TABLE` RwLock, `Arc::clone(&mm)`, or `Vec<SyncSlice>` heap alloc.
#[inline(never)]
pub(super) fn sys_msync_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    addr: usize,
    len: usize,
    flags: i32,
) -> Option<SyscallResult> {
    let end = match validate_msync_args(addr, len, flags) {
        Ok(Some(end)) => end,
        Ok(None) => return Some(Ok(0)),
        Err(e) => return Some(Err(e)),
    };
    if (flags & MS_SYNC) != 0 {
        return None;
    }
    let invalidate = (flags & MS_INVALIDATE) != 0;
    let res = crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
        let mm = proc.mm.lock();
        if mm.fork_in_progress || mm.fork_waiters > 0 {
            // Fall through to `sys_msync`, which waits via `ForkInhibitGuard`.
            return None;
        }
        let mut cursor = addr;
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..addr).next_back() {
            let plen = mmap_region_len(pe);
            let pend = pb.saturating_add(plen);
            if plen > 0 && pend > addr {
                if pe.has_transient() || (invalidate && pe.is_mlocked()) {
                    return Some(Err(SyscallError::EBUSY));
                }
                if pe.is_shared() && pe.is_file() {
                    return None;
                }
                cursor = pend.min(end);
            }
        }
        for (&rb, &re) in mm.mmap_regions.range(addr..end) {
            let rlen = mmap_region_len(re);
            if rlen == 0 {
                continue;
            }
            if rb > cursor {
                return Some(Err(SyscallError::ENOMEM));
            }
            if re.has_transient() || (invalidate && re.is_mlocked()) {
                return Some(Err(SyscallError::EBUSY));
            }
            if re.is_shared() && re.is_file() {
                return None;
            }
            let clip_end = rb.saturating_add(rlen).min(end);
            if clip_end > cursor {
                cursor = clip_end;
            }
        }
        if cursor < end {
            return Some(Err(SyscallError::ENOMEM));
        }
        Some(Ok(0))
    })?;
    res
}

/// `msync(2)` — synchronize a file-backed `MAP_SHARED` memory region
/// with its backing inode/filesystem (`SYS_MSYNC = 26`).
pub(super) fn sys_msync(addr: usize, len: usize, flags: i32) -> SyscallResult {
    let Some(end) = validate_msync_args(addr, len, flags)? else {
        return Ok(0);
    };
    let sync_to_disk = (flags & MS_SYNC) != 0;
    let invalidate = (flags & MS_INVALIDATE) != 0;

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;

    // Snapshot overlapping shared file regions under `MmState` lock, verifying
    // full contiguous VMA coverage (`ENOMEM` on any unmapped hole) and POSIX
    // `MS_INVALIDATE` vs `mlock` (`EBUSY`).
    struct SyncSlice {
        shared_pages: crate::process::SharedFilePagesArc,
        peer_state: Option<Arc<crate::process::SharedFilePeerState>>,
        vma_base: usize,
        vma_file_offset: u64,
        va_start: usize,
        va_end: usize,
        file_page_start: u64,
        file_page_end: u64,
    }

    struct DemotedSyncTarget {
        backing: Arc<dyn crate::process::MmapFileBacking>,
        peer_state: Option<Arc<crate::process::SharedFilePeerState>>,
        file_page_start: u64,
        file_page_end: u64,
    }

    let (mm_root_phys, caller_mm_id, slices, sync_only_backings): (
        u64,
        usize,
        vec::Vec<SyncSlice>,
        vec::Vec<DemotedSyncTarget>,
    ) = {
        let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
        let _fork_inhibit = ForkInhibitGuard::acquire_and_wait(&process);
        let (mm_root_phys, mm_arc) = {
            let proc = process.lock();
            (proc.memory_space as u64, Arc::clone(&proc.mm))
        };
        let mm = mm_arc.lock();
        if mm.fork_in_progress {
            return Err(SyscallError::EAGAIN);
        }
        let caller_mm_id = mm.peer_mm_id();

        let mut cursor = addr;
        let mut out: vec::Vec<SyncSlice> = vec::Vec::new();
        let mut sync_backings: vec::Vec<DemotedSyncTarget> = vec::Vec::new();

        // Check preceding VMA whose tail overlaps `addr`.
        if let Some((&pb, &pe)) = mm.mmap_regions.range(..addr).next_back() {
            let plen = mmap_region_len(pe);
            let pend = pb.saturating_add(plen);
            if plen > 0 && pend > addr {
                if pe.has_transient() {
                    return Err(SyscallError::EBUSY);
                }
                if invalidate && pe.is_mlocked() {
                    return Err(SyscallError::EBUSY);
                }
                let clip_end = pend.min(end);
                if pe.is_shared() && pe.is_file() {
                    if let Some(fr) = mm.file_regions.get(&pb) {
                        let delta = (addr - pb) as u64;
                        let fp_start = fr.file_offset.saturating_add(delta) / 0x1000;
                        let fp_end = fp_start.saturating_add(((clip_end - addr) / 0x1000) as u64);
                        if let Some(ref sp) = fr.shared_pages {
                            out.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
                            out.push(SyncSlice {
                                shared_pages: Arc::clone(sp),
                                peer_state: fr.peer_state.as_ref().map(Arc::clone),
                                vma_base: pb,
                                vma_file_offset: fr.file_offset,
                                va_start: addr,
                                va_end: clip_end,
                                file_page_start: fp_start,
                                file_page_end: fp_end,
                            });
                        } else if sync_to_disk && fr.backing.mmio_phys_range().is_none() {
                            // Demoted or unpromoted PROT_NONE shared file range:
                            // stage any live forked peer's dirty pages overlapping
                            // `[fp_start, fp_end)`, then issue the durability barrier.
                            sync_backings
                                .try_reserve(1)
                                .map_err(|_| SyscallError::ENOMEM)?;
                            sync_backings.push(DemotedSyncTarget {
                                backing: Arc::clone(&fr.backing),
                                peer_state: fr.peer_state.as_ref().map(Arc::clone),
                                file_page_start: fp_start,
                                file_page_end: fp_end,
                            });
                        }
                    }
                }
                cursor = clip_end;
            }
        }

        for (&rb, &re) in mm.mmap_regions.range(addr..end) {
            let rlen = mmap_region_len(re);
            if rlen == 0 {
                continue;
            }
            if rb > cursor {
                return Err(SyscallError::ENOMEM);
            }
            if re.has_transient() {
                return Err(SyscallError::EBUSY);
            }
            if invalidate && re.is_mlocked() {
                return Err(SyscallError::EBUSY);
            }
            let clip_start = rb.max(addr);
            let clip_end = rb.saturating_add(rlen).min(end);
            if re.is_shared() && re.is_file() {
                if let Some(fr) = mm.file_regions.get(&rb) {
                    let delta = (clip_start - rb) as u64;
                    let fp_start = fr.file_offset.saturating_add(delta) / 0x1000;
                    let fp_end = fp_start.saturating_add(((clip_end - clip_start) / 0x1000) as u64);
                    if let Some(ref sp) = fr.shared_pages {
                        out.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
                        out.push(SyncSlice {
                            shared_pages: Arc::clone(sp),
                            peer_state: fr.peer_state.as_ref().map(Arc::clone),
                            vma_base: rb,
                            vma_file_offset: fr.file_offset,
                            va_start: clip_start,
                            va_end: clip_end,
                            file_page_start: fp_start,
                            file_page_end: fp_end,
                        });
                    } else if sync_to_disk && fr.backing.mmio_phys_range().is_none() {
                        sync_backings
                            .try_reserve(1)
                            .map_err(|_| SyscallError::ENOMEM)?;
                        sync_backings.push(DemotedSyncTarget {
                            backing: Arc::clone(&fr.backing),
                            peer_state: fr.peer_state.as_ref().map(Arc::clone),
                            file_page_start: fp_start,
                            file_page_end: fp_end,
                        });
                    }
                }
            }
            if clip_end > cursor {
                cursor = clip_end;
            }
        }

        if cursor < end {
            return Err(SyscallError::ENOMEM);
        }
        (mm_root_phys, caller_mm_id, out, sync_backings)
    };

    // Perform all file writeback and fsync strictly outside `Process`/`MmState`/`PT_LOCK` (IF=1).
    // 1. Harvest our own hardware PTE `DIRTY` bits first (clearing them so later clean
    //    unmaps skip redundant writeback) and stage our own dirty pages (`force_all = false`).
    // 2. Snapshot each distinct `SharedFilePeerState` AT MOST ONCE per `msync` call with
    //    the coalesced disjoint intervals requested for that tracker (avoiding O(VMA^2)
    //    scans across thousands of split VMAs), then intersect each live writable peer
    //    interval (`force_all = true`) and each still-alive `SharedFilePages` (`force_all
    //    = false`, keeping harvested dirty pages reachable after a writer unmaps without
    //    touching clean RamFS/Ext3 pages) against those coalesced intervals.
    // 3. When `MS_SYNC` is requested, issue `sync_file()` once per distinct backing inode.
    for slice in &slices {
        slice.shared_pages.harvest_dirty_ptes_for_root(
            mm_root_phys,
            slice.vma_base,
            slice.vma_file_offset,
            slice.va_start,
            slice.va_end,
            true,
        );
        slice
            .shared_pages
            .sync_range(slice.file_page_start, slice.file_page_end, false, false)?;
    }

    let mut peer_reqs: vec::Vec<(usize, Arc<crate::process::SharedFilePeerState>, u64, u64)> =
        vec::Vec::new();
    let peer_cap = slices.len().saturating_add(sync_only_backings.len());
    if peer_cap > 0 {
        peer_reqs
            .try_reserve(peer_cap)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    for slice in &slices {
        if let Some(ref peer) = slice.peer_state {
            if slice.file_page_start < slice.file_page_end {
                peer_reqs.push((
                    Arc::as_ptr(peer) as usize,
                    Arc::clone(peer),
                    slice.file_page_start,
                    slice.file_page_end,
                ));
            }
        }
    }
    for target in &sync_only_backings {
        if let Some(ref peer) = target.peer_state {
            if target.file_page_start < target.file_page_end {
                peer_reqs.push((
                    Arc::as_ptr(peer) as usize,
                    Arc::clone(peer),
                    target.file_page_start,
                    target.file_page_end,
                ));
            }
        }
    }
    peer_reqs.sort_unstable_by_key(|&(ptr, _, s, e)| (ptr, s, e));

    let mut latched_wb_err: Option<SyscallError> = None;
    let mut req_intervals: vec::Vec<(u64, u64)> = vec::Vec::new();
    let mut group_idx = 0usize;
    while group_idx < peer_reqs.len() {
        let group_ptr = peer_reqs[group_idx].0;
        let mut group_end = group_idx + 1;
        while group_end < peer_reqs.len() && peer_reqs[group_end].0 == group_ptr {
            group_end += 1;
        }
        req_intervals.clear();
        for &(_, _, s, e) in &peer_reqs[group_idx..group_end] {
            if let Some(last) = req_intervals.last_mut() {
                if s <= last.1 {
                    if e > last.1 {
                        last.1 = e;
                    }
                    continue;
                }
            }
            req_intervals
                .try_reserve(1)
                .map_err(|_| SyscallError::ENOMEM)?;
            req_intervals.push((s, e));
        }
        if let (Some(&(req_min, _)), Some(&(_, req_max))) =
            (req_intervals.first(), req_intervals.last())
        {
            let (forced_peers, dirty_only) =
                peer_reqs[group_idx]
                    .1
                    .collect_sync_targets(caller_mm_id, req_min, req_max)?;
            for (peer_sfp, p_start, p_end) in &forced_peers {
                let mut iv = req_intervals.partition_point(|&(_, re)| re <= *p_start);
                while iv < req_intervals.len() && req_intervals[iv].0 < *p_end {
                    let c_start = (*p_start).max(req_intervals[iv].0);
                    let c_end = (*p_end).min(req_intervals[iv].1);
                    if c_start < c_end {
                        peer_sfp.sync_range(c_start, c_end, false, true)?;
                    }
                    iv += 1;
                }
            }
            for known_sfp in &dirty_only {
                let sfp_start = known_sfp.base_file_page;
                let sfp_end = sfp_start.saturating_add(known_sfp.pages.len() as u64);
                let mut iv = req_intervals.partition_point(|&(_, re)| re <= sfp_start);
                while iv < req_intervals.len() && req_intervals[iv].0 < sfp_end {
                    let c_start = sfp_start.max(req_intervals[iv].0);
                    let c_end = sfp_end.min(req_intervals[iv].1);
                    if c_start < c_end {
                        known_sfp.sync_range(c_start, c_end, false, false)?;
                    }
                    iv += 1;
                }
            }
            drop(forced_peers);
            drop(dirty_only);
        }
        if sync_to_disk {
            if let Some(err) = peer_reqs[group_idx].1.take_writeback_error() {
                if latched_wb_err.is_none() {
                    latched_wb_err = Some(err);
                }
            }
        }
        group_idx = group_end;
    }
    drop(peer_reqs);

    if sync_to_disk {
        let mut synced_backings: vec::Vec<usize> = vec::Vec::new();
        for slice in &slices {
            let ptr = Arc::as_ptr(&slice.shared_pages.backing) as *const () as usize;
            let Err(pos) = synced_backings.binary_search(&ptr) else {
                continue;
            };
            slice.shared_pages.backing.sync_file()?;
            if synced_backings.try_reserve(1).is_ok() {
                synced_backings.insert(pos, ptr);
            }
        }
        for target in &sync_only_backings {
            let ptr = Arc::as_ptr(&target.backing) as *const () as usize;
            let Err(pos) = synced_backings.binary_search(&ptr) else {
                continue;
            };
            target.backing.sync_file()?;
            if synced_backings.try_reserve(1).is_ok() {
                synced_backings.insert(pos, ptr);
            }
        }
        if let Some(err) = latched_wb_err {
            drop(sync_only_backings);
            drop(slices);
            return Err(err);
        }
    }
    drop(sync_only_backings);
    drop(slices);
    Ok(0)
}

#[cfg(test)]
mod elf_bss_memory_tests {
    use super::*;

    struct DummyBssBacking;
    impl crate::process::MmapFileBacking for DummyBssBacking {
        fn dev_ino(&self) -> (u64, u64) {
            (0, 0)
        }
        fn file_size(&self) -> Result<u64, SyscallError> {
            Ok(0)
        }
        fn read_at(&self, _offset: u64, _dst: &mut [u8]) -> Result<usize, SyscallError> {
            Ok(0)
        }
        fn is_writable(&self) -> bool {
            false
        }
    }

    #[test]
    fn mincore_and_brk_overlap_cover_eager_and_unfaulted_demand_elf_bss() {
        let _counter_guard = crate::elf_loader::DEMAND_ELF_COUNTER_TEST_LOCK.lock();
        let mut mm = crate::process::MmState::new(0x1000_0000);
        let eager_start = 0x0040_0000usize;
        let eager_end = 0x0040_2000usize;
        let bss_start = 0x0040_2000usize;
        let bss_end = 0x0041_2000usize;
        let interp_bss_start = 0x7000_2000usize;
        let interp_bss_end = 0x7000_6000usize;

        mm.elf_segments = Some(Arc::new(alloc::vec![(eager_start, eager_end)]));
        mm.elf_demand_segments = Some(Arc::new(alloc::vec![
            crate::elf_loader::DemandElfSegment::new(
                bss_start,
                bss_end,
                bss_start,
                0,
                0,
                true,
                true,
                false,
                Arc::new(DummyBssBacking),
            ),
            crate::elf_loader::DemandElfSegment::new(
                interp_bss_start,
                interp_bss_end,
                interp_bss_start,
                0,
                0,
                true,
                true,
                false,
                Arc::new(DummyBssBacking),
            ),
        ]));

        // Both mincore general coverage and fast-path/brk overlap recognize eager + unfaulted BSS.
        assert_eq!(mincore_mm_covered_end(&mm, eager_start), Some(eager_end));
        assert_eq!(mincore_mm_covered_end(&mm, bss_start), Some(bss_end));
        assert_eq!(
            mincore_mm_covered_end(&mm, interp_bss_start + 0x1000),
            Some(interp_bss_end)
        );
        assert_eq!(mincore_mm_covered_end(&mm, bss_end), None);
        assert_eq!(mincore_mm_covered_end(&mm, interp_bss_end), None);

        assert!(mm.has_elf_segment_overlap(bss_start, bss_start + 0x1000));
        assert!(mm.has_elf_segment_overlap(interp_bss_start - 0x1000, interp_bss_start + 0x1000));
        assert!(!mm.has_elf_segment_overlap(bss_end, bss_end + 0x1000));
    }

    /// Regression test for #446 (`kc-memory-syscalls-7`): `may_expand_as` and
    /// `brk_within_rlimit_data` must count `PROT_NONE` VMA reservations, `brk`
    /// heap growth, and ELF bytes against `RLIMIT_AS` / `RLIMIT_DATA`, blocking
    /// both `brk` expansion and `PROT_NONE -> RW` upgrade past the ceiling.
    #[test]
    fn rlimit_as_and_data_enforced_for_brk_and_prot_none_upgrades() {
        let mut proc =
            crate::process::Process::new(70_100, 1, alloc::string::String::from("rlim_as"), 120);
        let mut mm = crate::process::MmState::new(0x0040_0000);
        mm.brk_start = 0x0060_0000;
        mm.brk = 0x0060_0000;
        mm.elf_charged_bytes = 2 * 1024 * 1024; // 2 MiB ELF

        let limit_16m = 16 * 1024 * 1024u64;
        proc.set_rlimit(
            crate::process::RLIMIT_AS,
            crate::process::RLimit {
                rlim_cur: limit_16m,
                rlim_max: limit_16m,
            },
        );

        // 1) brk growth within 16 MiB succeeds; growth past 16 MiB is rejected.
        assert!(may_expand_as(&proc, &mm, 14 * 1024 * 1024, 0));
        assert!(!may_expand_as(&proc, &mm, 14 * 1024 * 1024 + 0x1000, 0));

        // 2) RLIMIT_DATA rejects brk growth past data ceiling even when RLIMIT_AS allows it.
        let mut data_lim = proc.effective_rlimit(crate::process::RLIMIT_DATA);
        data_lim.rlim_cur = 4 * 1024 * 1024;
        proc.set_rlimit(crate::process::RLIMIT_DATA, data_lim);
        assert!(brk_within_rlimit_data(
            &proc,
            &mm,
            mm.brk_start + 4 * 1024 * 1024
        ));
        assert!(!brk_within_rlimit_data(
            &proc,
            &mm,
            mm.brk_start + 4 * 1024 * 1024 + 0x1000
        ));

        // 3) PROT_NONE VMA reservations count toward total_as_bytes(), blocking
        //    both further mmaps and mprotect(PROT_NONE -> RW) past RLIMIT_AS.
        let vma_8m = MmapEntry::from_len_flags(8 * 1024 * 1024, MMAP_REGION_FLAG_PROT_NONE);
        mm.mmap_regions.try_insert(0x1000_0000, vma_8m).unwrap();
        assert_eq!(mm.total_as_bytes(), 10 * 1024 * 1024);
        assert!(may_expand_as(&proc, &mm, 6 * 1024 * 1024, 0));
        assert!(!may_expand_as(&proc, &mm, 6 * 1024 * 1024 + 0x1000, 0));

        // If a larger PROT_NONE reservation existed before lowering RLIMIT_AS,
        // mprotect Path A (`may_expand_as(&proc, &mm, 0, 0)`) rejects the upgrade.
        let mut as_lim = proc.effective_rlimit(crate::process::RLIMIT_AS);
        as_lim.rlim_cur = 8 * 1024 * 1024;
        proc.set_rlimit(crate::process::RLIMIT_AS, as_lim);
        assert!(!may_expand_as(&proc, &mm, 0, 0));
    }
}
