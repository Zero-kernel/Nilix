//! Transparent Huge Page (THP) Policy, `khugepaged` Tunables, and Telemetry
//!
//! Pure leaf-crate configuration and lock-free atomic telemetry backing:
//! - `/sys/kernel/mm/transparent_hugepage/enabled` (`always`, `madvise`, `never`)
//! - `/sys/kernel/mm/transparent_hugepage/defrag` (`always`, `defer`, `defer+madvise`, `madvise`, `never`)
//! - `/sys/kernel/mm/transparent_hugepage/khugepaged/{pages_collapsed,full_scans,scan_sleep_millisecs,alloc_sleep_millisecs,pages_to_scan,max_ptes_none}`
//! - Coordination of active `PTE_SWAP_WP` collapse transitions with guarded usercopy.

use core::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};

/// Default `khugepaged` inter-pass scan sleep interval (10 s, matching Linux).
pub const DEFAULT_SCAN_SLEEP_MS: u64 = 10_000;
/// Maximum allowed `scan_sleep_millisecs` / `alloc_sleep_millisecs` (10 min).
pub const MAX_SLEEP_MS: u64 = 600_000;
/// Default `khugepaged` sleep interval after a 2 MiB buddy allocation failure (60 s, matching Linux).
pub const DEFAULT_ALLOC_SLEEP_MS: u64 = 60_000;
/// Default 4 KiB pages scanned per `khugepaged` pass (4096 pages = 8 candidate 2 MiB PMDs).
pub const DEFAULT_PAGES_TO_SCAN: usize = 4096;
/// Maximum allowed `pages_to_scan` per pass.
pub const MAX_PAGES_TO_SCAN: usize = 65_536;
/// Default `max_ptes_none` (require all 512 4 KiB PTEs resident by default so
/// collapse never inflates RSS).
pub const DEFAULT_MAX_PTES_NONE: usize = 0;

/// Global Transparent Huge Page enablement policy (`/sys/kernel/mm/transparent_hugepage/enabled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ThpEnabledMode {
    Always = 0,
    Madvise = 1,
    Never = 2,
}

impl ThpEnabledMode {
    #[inline]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Always,
            2 => Self::Never,
            _ => Self::Madvise,
        }
    }

    #[inline]
    pub const fn sysfs_display(self) -> &'static str {
        match self {
            Self::Always => "[always] madvise never\n",
            Self::Madvise => "always [madvise] never\n",
            Self::Never => "always madvise [never]\n",
        }
    }

    pub fn parse_sysfs(input: &str) -> Option<Self> {
        match input.trim() {
            "always" => Some(Self::Always),
            "madvise" => Some(Self::Madvise),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

/// Global Transparent Huge Page defrag policy (`/sys/kernel/mm/transparent_hugepage/defrag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ThpDefragMode {
    Always = 0,
    Defer = 1,
    DeferMadvise = 2,
    Madvise = 3,
    Never = 4,
}

impl ThpDefragMode {
    #[inline]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Always,
            1 => Self::Defer,
            2 => Self::DeferMadvise,
            4 => Self::Never,
            _ => Self::Madvise,
        }
    }

    #[inline]
    pub const fn sysfs_display(self) -> &'static str {
        match self {
            Self::Always => "[always] defer defer+madvise madvise never\n",
            Self::Defer => "always [defer] defer+madvise madvise never\n",
            Self::DeferMadvise => "always defer [defer+madvise] madvise never\n",
            Self::Madvise => "always defer defer+madvise [madvise] never\n",
            Self::Never => "always defer defer+madvise madvise [never]\n",
        }
    }

    pub fn parse_sysfs(input: &str) -> Option<Self> {
        match input.trim() {
            "always" => Some(Self::Always),
            "defer" => Some(Self::Defer),
            "defer+madvise" => Some(Self::DeferMadvise),
            "madvise" => Some(Self::Madvise),
            "never" => Some(Self::Never),
            _ => None,
        }
    }

    /// Whether `khugepaged` should attempt bounded reclaim + retry when a 2 MiB
    /// allocation fails while collapsing a span (`is_madvise_vma` = `MADV_HUGEPAGE`).
    #[inline]
    pub const fn should_reclaim_on_collapse(self, is_madvise_vma: bool) -> bool {
        match self {
            Self::Always => true,
            Self::DeferMadvise | Self::Madvise => is_madvise_vma,
            Self::Defer | Self::Never => false,
        }
    }

    /// Whether a demand-fault 2 MiB THP allocation failure should request an
    /// asynchronous background `khugepaged` pass (`is_madvise_vma` = `MADV_HUGEPAGE`).
    #[inline]
    pub const fn should_wake_background_on_fault(self, is_madvise_vma: bool) -> bool {
        match self {
            Self::Always | Self::Defer | Self::DeferMadvise => true,
            Self::Madvise => is_madvise_vma,
            Self::Never => false,
        }
    }
}

/// Snapshot of THP and `khugepaged` runtime counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThpStats {
    pub enabled: ThpEnabledMode,
    pub defrag: ThpDefragMode,
    pub pages_collapsed: u64,
    pub full_scans: u64,
    pub alloc_failed: u64,
    pub scan_runs: u64,
    pub scan_sleep_millisecs: u64,
    pub alloc_sleep_millisecs: u64,
    pub pages_to_scan: usize,
    pub max_ptes_none: usize,
}

static THP_ENABLED: AtomicU8 = AtomicU8::new(ThpEnabledMode::Madvise as u8);
static THP_DEFRAG: AtomicU8 = AtomicU8::new(ThpDefragMode::Madvise as u8);
static KHUGEPAGED_SCAN_SLEEP_MS: AtomicU64 = AtomicU64::new(DEFAULT_SCAN_SLEEP_MS);
static KHUGEPAGED_ALLOC_SLEEP_MS: AtomicU64 = AtomicU64::new(DEFAULT_ALLOC_SLEEP_MS);
static KHUGEPAGED_PAGES_TO_SCAN: AtomicUsize = AtomicUsize::new(DEFAULT_PAGES_TO_SCAN);
static KHUGEPAGED_MAX_PTES_NONE: AtomicUsize = AtomicUsize::new(DEFAULT_MAX_PTES_NONE);

static KHUGEPAGED_PAGES_COLLAPSED: AtomicU64 = AtomicU64::new(0);
static KHUGEPAGED_FULL_SCANS: AtomicU64 = AtomicU64::new(0);
static KHUGEPAGED_ALLOC_FAILED: AtomicU64 = AtomicU64::new(0);
static KHUGEPAGED_SCAN_RUNS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_THP_COLLAPSE_WP: AtomicUsize = AtomicUsize::new(0);
static THP_COLLAPSE_WP_STARTED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn thp_enabled_mode() -> ThpEnabledMode {
    ThpEnabledMode::from_raw(THP_ENABLED.load(Ordering::Acquire))
}

#[inline]
pub fn set_thp_enabled_mode(mode: ThpEnabledMode) {
    THP_ENABLED.store(mode as u8, Ordering::Release);
}

#[inline]
pub fn thp_defrag_mode() -> ThpDefragMode {
    ThpDefragMode::from_raw(THP_DEFRAG.load(Ordering::Acquire))
}

#[inline]
pub fn set_thp_defrag_mode(mode: ThpDefragMode) {
    THP_DEFRAG.store(mode as u8, Ordering::Release);
}

#[inline]
pub fn khugepaged_scan_sleep_ms() -> u64 {
    KHUGEPAGED_SCAN_SLEEP_MS.load(Ordering::Acquire)
}

pub fn set_khugepaged_scan_sleep_ms(ms: u64) -> Result<(), ()> {
    if ms > MAX_SLEEP_MS {
        return Err(());
    }
    KHUGEPAGED_SCAN_SLEEP_MS.store(ms, Ordering::Release);
    Ok(())
}

#[inline]
pub fn khugepaged_alloc_sleep_ms() -> u64 {
    KHUGEPAGED_ALLOC_SLEEP_MS.load(Ordering::Acquire)
}

pub fn set_khugepaged_alloc_sleep_ms(ms: u64) -> Result<(), ()> {
    if ms > MAX_SLEEP_MS {
        return Err(());
    }
    KHUGEPAGED_ALLOC_SLEEP_MS.store(ms, Ordering::Release);
    Ok(())
}

#[inline]
pub fn khugepaged_pages_to_scan() -> usize {
    KHUGEPAGED_PAGES_TO_SCAN.load(Ordering::Acquire)
}

pub fn set_khugepaged_pages_to_scan(pages: usize) -> Result<(), ()> {
    if pages == 0 || pages > MAX_PAGES_TO_SCAN {
        return Err(());
    }
    KHUGEPAGED_PAGES_TO_SCAN.store(pages, Ordering::Release);
    Ok(())
}

#[inline]
pub fn khugepaged_max_ptes_none() -> usize {
    KHUGEPAGED_MAX_PTES_NONE.load(Ordering::Acquire)
}

pub fn set_khugepaged_max_ptes_none(max_none: usize) -> Result<(), ()> {
    // Resident-only collapse currently requires all 512 leaves to be PRESENT.
    if max_none != 0 {
        return Err(());
    }
    KHUGEPAGED_MAX_PTES_NONE.store(0, Ordering::Release);
    Ok(())
}

#[inline]
pub fn khugepaged_pages_collapsed() -> u64 {
    KHUGEPAGED_PAGES_COLLAPSED.load(Ordering::Relaxed)
}

#[inline]
pub fn khugepaged_full_scans() -> u64 {
    KHUGEPAGED_FULL_SCANS.load(Ordering::Relaxed)
}

#[inline]
pub fn record_khugepaged_collapsed(count: u64) {
    if count > 0 {
        KHUGEPAGED_PAGES_COLLAPSED.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub fn record_khugepaged_full_scan() {
    KHUGEPAGED_FULL_SCANS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn record_khugepaged_alloc_failed() {
    KHUGEPAGED_ALLOC_FAILED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn record_khugepaged_scan_run() {
    KHUGEPAGED_SCAN_RUNS.fetch_add(1, Ordering::Relaxed);
}

/// Begin an active `khugepaged` `PTE_SWAP_WP` collapse transaction so guarded
/// usercopy and self-exit teardown recognize in-flight `PTE_SWAP_WP` transitions
/// even when no swap device is active.
#[inline]
pub fn begin_thp_collapse_wp() {
    THP_COLLAPSE_WP_STARTED.fetch_add(1, Ordering::AcqRel);
    ACTIVE_THP_COLLAPSE_WP.fetch_add(1, Ordering::AcqRel);
}

/// Complete an active `khugepaged` `PTE_SWAP_WP` collapse transaction.
#[inline]
pub fn end_thp_collapse_wp() {
    let prev = ACTIVE_THP_COLLAPSE_WP.fetch_sub(1, Ordering::AcqRel);
    debug_assert!(prev > 0, "unbalanced end_thp_collapse_wp");
}

/// Returns `true` while any `khugepaged` collapse holds transient `PTE_SWAP_WP`
/// markers on a user address space.
#[inline]
pub fn has_active_thp_collapse_wp() -> bool {
    ACTIVE_THP_COLLAPSE_WP.load(Ordering::Acquire) > 0
}

/// Returns `true` if at least one `khugepaged` `PTE_SWAP_WP` transition has
/// started since boot. Used by slow-path usercopy fault recovery so a collapse
/// completing between `#PF` unwind and `can_fault_in_from_usercopy` never skips
/// the accessibility retry check.
#[inline]
pub fn has_thp_collapse_wp_started() -> bool {
    THP_COLLAPSE_WP_STARTED.load(Ordering::Acquire) > 0
}

pub fn thp_stats() -> ThpStats {
    ThpStats {
        enabled: thp_enabled_mode(),
        defrag: thp_defrag_mode(),
        pages_collapsed: KHUGEPAGED_PAGES_COLLAPSED.load(Ordering::Relaxed),
        full_scans: KHUGEPAGED_FULL_SCANS.load(Ordering::Relaxed),
        alloc_failed: KHUGEPAGED_ALLOC_FAILED.load(Ordering::Relaxed),
        scan_runs: KHUGEPAGED_SCAN_RUNS.load(Ordering::Relaxed),
        scan_sleep_millisecs: khugepaged_scan_sleep_ms(),
        alloc_sleep_millisecs: khugepaged_alloc_sleep_ms(),
        pages_to_scan: khugepaged_pages_to_scan(),
        max_ptes_none: khugepaged_max_ptes_none(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thp_mode_parse_display_and_bounds() {
        assert_eq!(
            ThpEnabledMode::parse_sysfs("always\n"),
            Some(ThpEnabledMode::Always)
        );
        assert_eq!(
            ThpEnabledMode::parse_sysfs("madvise"),
            Some(ThpEnabledMode::Madvise)
        );
        assert_eq!(
            ThpEnabledMode::parse_sysfs("never "),
            Some(ThpEnabledMode::Never)
        );
        assert_eq!(ThpEnabledMode::parse_sysfs("bogus"), None);

        assert_eq!(
            ThpEnabledMode::Always.sysfs_display(),
            "[always] madvise never\n"
        );
        assert_eq!(
            ThpEnabledMode::Madvise.sysfs_display(),
            "always [madvise] never\n"
        );
        assert_eq!(
            ThpEnabledMode::Never.sysfs_display(),
            "always madvise [never]\n"
        );

        assert_eq!(
            ThpDefragMode::parse_sysfs("defer+madvise\n"),
            Some(ThpDefragMode::DeferMadvise)
        );
        assert_eq!(ThpDefragMode::parse_sysfs("bad"), None);
        assert!(ThpDefragMode::Always.should_reclaim_on_collapse(false));
        assert!(!ThpDefragMode::Defer.should_reclaim_on_collapse(true));
        assert!(ThpDefragMode::Defer.should_wake_background_on_fault(false));
        assert!(!ThpDefragMode::DeferMadvise.should_reclaim_on_collapse(false));
        assert!(ThpDefragMode::DeferMadvise.should_reclaim_on_collapse(true));
        assert!(ThpDefragMode::DeferMadvise.should_wake_background_on_fault(false));
        assert!(!ThpDefragMode::Madvise.should_wake_background_on_fault(false));
        assert!(ThpDefragMode::Madvise.should_wake_background_on_fault(true));
        assert!(!ThpDefragMode::Never.should_wake_background_on_fault(true));

        assert!(set_khugepaged_scan_sleep_ms(MAX_SLEEP_MS + 1).is_err());
        assert!(set_khugepaged_alloc_sleep_ms(MAX_SLEEP_MS + 1).is_err());
        assert!(set_khugepaged_pages_to_scan(0).is_err());
        assert!(set_khugepaged_pages_to_scan(MAX_PAGES_TO_SCAN + 1).is_err());
        assert!(set_khugepaged_max_ptes_none(0).is_ok());
        assert!(set_khugepaged_max_ptes_none(1).is_err());
        assert!(set_khugepaged_max_ptes_none(512).is_err());

        let prev_wp = has_active_thp_collapse_wp();
        begin_thp_collapse_wp();
        assert!(has_active_thp_collapse_wp());
        end_thp_collapse_wp();
        assert_eq!(has_active_thp_collapse_wp(), prev_wp);
    }
}
