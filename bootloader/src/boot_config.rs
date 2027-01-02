//! Pure `no_std + alloc` parser and rollback state logic for `\loader\nilix.cfg`
//! (Schema v1 and v2) and `\loader\boot-tries.cfg`.
//!
//! Kept free of UEFI protocol types so every parsing, validation, and rollback
//! edge case can be exhaustively unit-tested on the host as well as linked into
//! the UEFI bootloader image.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::sha256::parse_hex_sha256;

/// Maximum accepted `\loader\nilix.cfg` size (16 KiB).
pub const MAX_BOOT_CFG_SIZE: usize = 16 * 1024;
/// Maximum accepted `\loader\boot-tries.cfg` size (1 KiB).
pub const MAX_BOOT_TRIES_SIZE: usize = 1024;
/// Maximum number of menu entries parsed from `\loader\nilix.cfg` (expanded to
/// 16 in P0 to accommodate multi-generation rolling kernels + recovery entries).
pub const MAX_BOOT_ENTRIES: usize = 16;
/// Maximum number of selectable software components parsed from `\loader\nilix.cfg`.
pub const MAX_BOOT_COMPONENTS: usize = 12;
/// Maximum cmdline byte length passed via `BootInfo::cmdline` (`[u8; 256]`).
pub const MAX_CMDLINE_BYTES: usize = 256;
/// Maximum permitted boot attempt count for a staged kernel generation.
pub const MAX_BOOT_TRIES: u8 = 9;
/// Default boot attempts assigned to a `role staged` entry if `tries` is omitted.
pub const DEFAULT_STAGED_TRIES: u8 = 3;

pub const KERNEL_PAGE_SIZE: u64 = 4096;
pub const KERNEL_PAGE_EXECUTABLE: u8 = 1 << 0;
pub const KERNEL_PAGE_WRITABLE: u8 = 1 << 1;
pub const KERNEL_PAGE_CLAIMED: u8 = 1 << 2;

/// Merge a high-half PT_LOAD's memory extent (including .bss) into the
/// image-relative permission map used for the final 4 KiB leaves.
pub fn record_load_permissions(
    pages: &mut [u8],
    offset: u64,
    mem_size: u64,
    writable: bool,
    executable: bool,
) -> Result<(), &'static str> {
    if mem_size == 0 {
        return Ok(());
    }
    let last = offset
        .checked_add(mem_size - 1)
        .ok_or("ELF LOAD range overflow")?;
    let first_page = usize::try_from(offset / KERNEL_PAGE_SIZE).map_err(|_| "ELF page overflow")?;
    let last_page = usize::try_from(last / KERNEL_PAGE_SIZE).map_err(|_| "ELF page overflow")?;
    let extent = pages
        .get_mut(first_page..=last_page)
        .ok_or("ELF LOAD permission range exceeds image")?;
    let mut flags = KERNEL_PAGE_CLAIMED;
    if writable {
        flags |= KERNEL_PAGE_WRITABLE;
    }
    if executable {
        flags |= KERNEL_PAGE_EXECUTABLE;
    }
    for page in extent {
        *page |= flags;
        if *page & KERNEL_PAGE_WRITABLE != 0 && *page & KERNEL_PAGE_EXECUTABLE != 0 {
            return Err("ELF LOAD segments require a writable/executable 4 KiB page");
        }
    }
    Ok(())
}

pub const RECOVERY_CMDLINE: &str = "console=ttyS0 selftest=0 nilix.mode=recovery";

fn profile_value(token: &str) -> Option<&str> {
    let (key, value) = token.split_once('=')?;
    key.eq_ignore_ascii_case("profile").then_some(value)
}

/// Match the kernel's `compliance::parse_boot_profile` semantics across the
/// combined command line (`cmdline` followed by firmware `load_options`):
/// the last valid `profile=` token wins, while any malformed `profile=` token
/// fails closed (requiring a digest just like Secure).
fn effective_requires_secure_digest(cmdline: &str, load_options: &str) -> bool {
    let mut last_secure: Option<bool> = None;
    for value in cmdline
        .split_ascii_whitespace()
        .chain(load_options.split_ascii_whitespace())
        .filter_map(profile_value)
    {
        if ["secure", "strict", "hardened"]
            .iter()
            .any(|alias| value.eq_ignore_ascii_case(alias))
        {
            last_secure = Some(true);
        } else if [
            "balanced",
            "default",
            "normal",
            "performance",
            "perf",
            "fast",
        ]
        .iter()
        .any(|alias| value.eq_ignore_ascii_case(alias))
        {
            last_secure = Some(false);
        } else {
            // Unrecognized/malformed profile token: kernel rejects fail-closed.
            return true;
        }
    }
    last_secure.unwrap_or(false)
}

/// Compare two FAT/UEFI relative file paths ASCII case-insensitively using
/// the exact same canonicalization applied before opening files on the ESP.
pub fn fat_paths_eq(a: &str, b: &str) -> bool {
    match (normalize_uefi_path(a), normalize_uefi_path(b)) {
        (Some(na), Some(nb)) => na.eq_ignore_ascii_case(&nb),
        _ => false,
    }
}

/// Look up a configured boot-volume SHA-256 digest for `path` using FAT
/// case-insensitive path matching.
pub fn lookup_fat_digest(digests: &[(String, [u8; 32])], path: &str) -> Option<[u8; 32]> {
    digests
        .iter()
        .find(|(p, _)| fat_paths_eq(p, path))
        .map(|(_, d)| *d)
}

/// Minimal view of an already-queued boot-volume candidate used to decide
/// whether an emergency recovery candidate is redundant.
pub struct EmergencyCandidateView<'a> {
    pub kernel_path: &'a str,
    pub kernel_sha256: Option<[u8; 32]>,
    pub cmdline: &'a str,
    pub cmdline_truncated: bool,
    pub has_initramfs: bool,
    pub requires_tries_persistence: bool,
    pub fallback_policy: Option<FallbackPolicy>,
}

/// Return `true` if an emergency candidate for `(fb_path, fb_digest)` on the
/// boot volume is not already covered by an existing eligible (non-truncated,
/// initramfs-free, persistence-free, policy-allowed) boot-volume candidate.
pub fn should_add_emergency_candidate<'a>(
    existing_boot_volume: impl IntoIterator<Item = EmergencyCandidateView<'a>>,
    load_options: &str,
    fb_path: &str,
    fb_digest: Option<[u8; 32]>,
) -> bool {
    !existing_boot_volume.into_iter().any(|c| {
        !c.cmdline_truncated
            && !c.has_initramfs
            && !c.requires_tries_persistence
            && c.fallback_policy.unwrap_or_default().allows(
                c.cmdline,
                load_options,
                c.kernel_sha256,
                false,
                None,
            )
            && fat_paths_eq(c.kernel_path, fb_path)
            && (c.kernel_sha256 == fb_digest || fb_digest.is_none())
    })
}

/// Automatic rollback can happen before the menu (exhausted tries) or
/// after selection. Never substitute the failed image's hash for another's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FallbackPolicy {
    require_digest: bool,
}

impl FallbackPolicy {
    pub fn after_failure(self, cmdline: &str, load_options: &str, pinned: bool) -> Self {
        Self {
            require_digest: self.require_digest
                || pinned
                || effective_requires_secure_digest(cmdline, load_options),
        }
    }

    /// Apply the effective profile even to a primary candidate without an
    /// inherited policy. Each payload must have its own pin when required.
    pub fn allows(
        self,
        cmdline: &str,
        load_options: &str,
        kernel_sha256: Option<[u8; 32]>,
        has_initramfs: bool,
        initramfs_sha256: Option<[u8; 32]>,
    ) -> bool {
        !(self.require_digest || effective_requires_secure_digest(cmdline, load_options))
            || (kernel_sha256.is_some() && (!has_initramfs || initramfs_sha256.is_some()))
    }
}

/// Keep the complete profile sequence (the kernel rejects malformed tokens
/// and uses the last valid value). Replace conflicting fallback profiles.
/// Keep the full result until the caller checks its effective menu budget.
pub fn fallback_cmdline(selected: &str, base: &str) -> String {
    let profiles = selected
        .split_ascii_whitespace()
        .filter(|token| profile_value(token).is_some());
    let inherit = profiles.clone().next().is_some();
    base.split_ascii_whitespace()
        .filter(|token| !token.starts_with("nilix.rollback_from="))
        .filter(|token| !inherit || profile_value(token).is_none())
        .chain(profiles)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Role classification for a `\loader\nilix.cfg` v2 boot entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BootRole {
    Standard,
    Staged,
    Active,
    KnownGood,
    Previous,
    Console,
    Recovery,
    Live,
}

impl BootRole {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "standard" => Some(Self::Standard),
            "staged" => Some(Self::Staged),
            "active" => Some(Self::Active),
            "known-good" | "known_good" => Some(Self::KnownGood),
            "previous" => Some(Self::Previous),
            "console" => Some(Self::Console),
            "recovery" => Some(Self::Recovery),
            "live" => Some(Self::Live),
            _ => None,
        }
    }
}

/// Selectable software/block component shown in the UEFI component selector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootComponent {
    pub id: String,
    pub label: String,
    pub default_enabled: bool,
}

/// Parsed representation of a single `entry` block from `\loader\nilix.cfg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedBootEntry {
    pub title: String,
    pub id: Option<String>,
    pub role: BootRole,
    pub kernel: String,
    pub kernel_sha256: Option<[u8; 32]>,
    pub initramfs: Option<String>,
    pub initramfs_sha256: Option<[u8; 32]>,
    pub tries: Option<u8>,
    pub cmdline: String,
    /// Original un-inherited configured command line, preserved across
    /// exhausted-tries auto-rollback so manual selection of another entry never
    /// inherits the exhausted default's profile when rolling back to known-good.
    pub base_cmdline: String,
    pub inherited_policy: Option<FallbackPolicy>,
}

/// Parsed representation of `\loader\nilix.cfg` (Schema v1 & v2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedBootConfig {
    pub schema_version: u32,
    pub timeout_secs: u32,
    pub default_index: usize,
    pub known_good_index: Option<usize>,
    pub entries: Vec<ParsedBootEntry>,
    pub components: Vec<BootComponent>,
    pub warning: Option<String>,
}

/// Persistent per-entry remaining try counters stored in `\loader\boot-tries.cfg`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootTriesState {
    entries: Vec<(String, u8)>,
}

impl BootTriesState {
    /// Strict parser used to distinguish a valid persisted `boot-tries.cfg`
    /// from an empty, comment-only, or corrupted file so the bootloader can
    /// fall back to `boot-tries.cfg.bak` when primary persistence was interrupted.
    pub fn parse_strict(raw: &[u8]) -> Option<Self> {
        let text = core::str::from_utf8(raw).ok()?;
        let mut out = Self::default();
        let mut saw_entry = false;
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_ascii_whitespace();
            let id = parts.next()?;
            let val_str = parts.next()?;
            if parts.next().is_some() || !is_valid_entry_id(id) {
                return None;
            }
            let count = val_str.parse::<u8>().ok()?;
            let _ = out.set(id, count.min(MAX_BOOT_TRIES));
            saw_entry = true;
        }
        if saw_entry {
            Some(out)
        } else {
            None
        }
    }

    pub fn get(&self, id: &str) -> Option<u8> {
        self.entries
            .iter()
            .find(|(existing, _)| existing == id)
            .map(|(_, count)| *count)
    }

    /// Retain only retry counters whose IDs still appear in the active volume's
    /// `\loader\nilix.cfg` so obsolete historical generations never crowd out
    /// newly staged ones.
    pub fn prune_to_active_ids(&mut self, active_ids: &[&str]) {
        self.entries
            .retain(|(id, _)| active_ids.contains(&id.as_str()));
    }

    /// Record `count` for `id`, returning `true` only if `id` is valid and the
    /// counter is guaranteed present in the state table.
    pub fn set(&mut self, id: &str, count: u8) -> bool {
        if !is_valid_entry_id(id) {
            return false;
        }
        let clamped = count.min(MAX_BOOT_TRIES);
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == id) {
            *existing = clamped;
            return true;
        }
        if self.entries.len() >= MAX_BOOT_ENTRIES {
            // Evict the oldest tracked ID if the table is still saturated.
            self.entries.remove(0);
        }
        self.entries.push((id.to_string(), clamped));
        true
    }

    pub fn serialize(&self) -> String {
        let mut out = String::from("# Nilix boot-tries state (auto-managed by bootloader)\n");
        for (id, count) in &self.entries {
            let line = format!("{} {}\n", id, count);
            if out.len() + line.len() > MAX_BOOT_TRIES_SIZE {
                break;
            }
            out.push_str(&line);
        }
        out
    }
}

/// Normalize a boot configuration path into a canonical UEFI relative backslash
/// file path (e.g. `/nilix/./gen/g0042/kernel.elf` or `.\kernel.elf` ->
/// `nilix\gen\g0042\kernel.elf` or `kernel.elf`).
/// Rejects path traversal (`..`), trailing separators, and terminal `.` segments.
pub fn normalize_uefi_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 240
        || !trimmed
            .chars()
            .all(|ch| ch.is_ascii() && !ch.is_ascii_control())
        || trimmed.ends_with(['/', '\\'])
    {
        return None;
    }
    let mut parts = Vec::new();
    let mut last_non_empty = "";
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() {
            continue;
        }
        // Reject path traversal segments ("..") and components with leading or
        // trailing ASCII whitespace so normalization is strictly idempotent.
        if seg == ".."
            || seg.bytes().next().is_some_and(|b| b.is_ascii_whitespace())
            || seg.bytes().last().is_some_and(|b| b.is_ascii_whitespace())
        {
            return None;
        }
        last_non_empty = seg;
        if seg != "." {
            parts.push(seg);
        }
    }
    if parts.is_empty() || last_non_empty == "." {
        None
    } else {
        Some(parts.join("\\"))
    }
}

pub fn is_valid_entry_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 24
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

pub fn is_valid_component_id(id: &str) -> bool {
    id != "none" && is_valid_entry_id(id)
}

fn parse_boot_component(val: &str) -> Option<BootComponent> {
    let mut parts = val.splitn(2, |c: char| c.is_ascii_whitespace());
    let id = parts.next()?.trim();
    let rest = parts.next()?.trim();
    if !is_valid_component_id(id) || rest.is_empty() {
        return None;
    }
    let (label_raw, default_enabled) = if let Some(stripped) = rest.strip_suffix("[default]") {
        (stripped.trim(), true)
    } else {
        (rest, false)
    };
    if label_raw.is_empty()
        || label_raw.len() > 64
        || !label_raw.bytes().all(|b| (0x20..=0x7E).contains(&b))
    {
        return None;
    }
    Some(BootComponent {
        id: id.to_string(),
        label: label_raw.to_string(),
        default_enabled,
    })
}

/// Parse `\loader\nilix.cfg` supporting both Schema v1 (legacy) and Schema v2
/// (rolling generations, SHA-256 integrity checks, `known_good`, `tries`).
///
/// Fail-closed rules:
/// - Invalid UTF-8 or zero entries -> `None`.
/// - Malformed `kernel`, `initramfs`, `kernel_sha256`, or `initramfs_sha256`
///   directives -> `None` (never silently drop a security digest check).
pub fn parse_boot_config(raw: &[u8]) -> Option<ParsedBootConfig> {
    let text = core::str::from_utf8(raw).ok()?;
    let mut schema_version: u32 = 1;
    let mut timeout_secs: u32 = 0;
    let mut default_spec: Option<String> = None;
    let mut known_good_spec: Option<String> = None;
    let mut entries: Vec<ParsedBootEntry> = Vec::new();
    let mut components: Vec<BootComponent> = Vec::new();
    let mut active_entry: Option<usize> = None;
    let mut warning: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
        let key = parts.next().unwrap_or("");
        let val = parts.next().unwrap_or("").trim();

        match key {
            "schema" => {
                let parsed = val.parse::<u32>().ok()?;
                if parsed == 0 {
                    return None;
                }
                schema_version = parsed;
                if parsed > 2 {
                    warning = Some(format!(
                        "WARN: nilix.cfg schema v{} > v2 (best-effort)",
                        parsed
                    ));
                }
            }
            "timeout" => {
                if let Ok(secs) = val.parse::<u32>() {
                    timeout_secs = secs.min(60);
                }
            }
            "default" => {
                if !val.is_empty() {
                    default_spec = Some(val.to_string());
                }
            }
            "known_good" => {
                if is_valid_entry_id(val) {
                    known_good_spec = Some(val.to_string());
                }
            }
            "component" => {
                if components.len() < MAX_BOOT_COMPONENTS {
                    if let Some(comp) = parse_boot_component(val) {
                        if !components.iter().any(|existing| existing.id == comp.id) {
                            components.push(comp);
                        }
                    }
                }
            }
            "entry" => {
                if !val.is_empty() && entries.len() < MAX_BOOT_ENTRIES {
                    let idx = entries.len();
                    entries.push(ParsedBootEntry {
                        title: val.to_string(),
                        id: None,
                        role: BootRole::Standard,
                        kernel: "kernel.elf".to_string(),
                        kernel_sha256: None,
                        initramfs: None,
                        initramfs_sha256: None,
                        tries: None,
                        cmdline: String::new(),
                        base_cmdline: String::new(),
                        inherited_policy: None,
                    });
                    active_entry = Some(idx);
                } else {
                    active_entry = None;
                }
            }
            "id" => {
                if let Some(idx) = active_entry {
                    if is_valid_entry_id(val)
                        && !entries
                            .iter()
                            .any(|existing| existing.id.as_deref() == Some(val))
                    {
                        entries[idx].id = Some(val.to_string());
                    }
                }
            }
            "role" => {
                if let Some(idx) = active_entry {
                    if let Some(role) = BootRole::parse(val) {
                        entries[idx].role = role;
                    }
                }
            }
            "tries" => {
                if let Some(idx) = active_entry {
                    if let Ok(t) = val.parse::<u8>() {
                        entries[idx].tries = Some(t.min(MAX_BOOT_TRIES));
                    }
                }
            }
            "kernel" => {
                if let Some(idx) = active_entry {
                    let path = normalize_uefi_path(val)?;
                    entries[idx].kernel = path;
                }
            }
            "kernel_sha256" => {
                if let Some(idx) = active_entry {
                    let digest = parse_hex_sha256(val)?;
                    entries[idx].kernel_sha256 = Some(digest);
                }
            }
            "initramfs" | "initrd" => {
                if let Some(idx) = active_entry {
                    let path = normalize_uefi_path(val)?;
                    entries[idx].initramfs = Some(path);
                }
            }
            "initramfs_sha256" | "initrd_sha256" => {
                if let Some(idx) = active_entry {
                    let digest = parse_hex_sha256(val)?;
                    entries[idx].initramfs_sha256 = Some(digest);
                }
            }
            "cmdline" | "options" => {
                if let Some(idx) = active_entry {
                    for tok in val.split_ascii_whitespace() {
                        if !tok.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
                            return None;
                        }
                        let sep = usize::from(!entries[idx].cmdline.is_empty());
                        if entries[idx].cmdline.len() + sep + tok.len() > MAX_CMDLINE_BYTES {
                            return None;
                        }
                        if sep > 0 {
                            entries[idx].cmdline.push(' ');
                        }
                        entries[idx].cmdline.push_str(tok);
                    }
                }
            }
            _ => {}
        }
    }

    if entries.is_empty() {
        return None;
    }

    for entry in &mut entries {
        entry.base_cmdline = entry.cmdline.clone();
    }

    // Resolve `default`: prefer exact entry `id` match, then legacy numeric index.
    let default_index = match default_spec.as_deref() {
        Some(spec) => entries
            .iter()
            .position(|e| e.id.as_deref() == Some(spec))
            .or_else(|| spec.parse::<usize>().ok().filter(|&i| i < entries.len()))
            .unwrap_or(0),
        None => 0,
    };

    // Resolve `known_good`: explicit global directive takes precedence, then first
    // entry tagged `role known-good`.
    let known_good_index = known_good_spec
        .as_deref()
        .and_then(|spec| entries.iter().position(|e| e.id.as_deref() == Some(spec)))
        .or_else(|| entries.iter().position(|e| e.role == BootRole::KnownGood));

    // Fail-closed rollback prerequisite validation: a tracked default (`role staged`
    // or explicit `tries`) MUST have a valid `id` AND a distinct `known_good` target;
    // otherwise a broken generation could boot indefinitely without rolling back.
    let def_entry = &entries[default_index];
    if def_entry.role == BootRole::Staged || def_entry.tries.is_some() {
        let has_valid_id = def_entry.id.is_some();
        let has_distinct_known_good = known_good_index.is_some_and(|kg| kg != default_index);
        if !has_valid_id || !has_distinct_known_good {
            return None;
        }
    }

    Some(ParsedBootConfig {
        schema_version,
        timeout_secs,
        default_index,
        known_good_index,
        entries,
        components,
        warning,
    })
}

/// Compute effective remaining boot tries for an entry, combining static config
/// and persisted `\loader\boot-tries.cfg` state.
pub fn effective_tries_for(entry: &ParsedBootEntry, state: &BootTriesState) -> Option<u8> {
    let is_tracked = entry.role == BootRole::Staged || entry.tries.is_some();
    if !is_tracked {
        return None;
    }
    if let Some(ref id) = entry.id {
        if let Some(persisted) = state.get(id) {
            return Some(persisted);
        }
    }
    Some(entry.tries.unwrap_or(DEFAULT_STAGED_TRIES))
}

/// Append (or replace by `key=`) a single ASCII token in a cmdline string while
/// strictly respecting the `limit` byte cap.
#[cfg(test)]
pub fn is_selftest_opt_in_token(tok: &str) -> bool {
    tok.eq_ignore_ascii_case("selftest=1")
        || tok.eq_ignore_ascii_case("selftest=on")
        || tok.starts_with("selftest_disk=")
}

#[cfg(test)]
pub fn strip_selftest_opt_in_tokens(cmdline: &str) -> String {
    let mut out = String::new();
    for tok in cmdline.split_ascii_whitespace() {
        if is_selftest_opt_in_token(tok) {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

/// Normalize whitespace-separated tokens in `base` and fail closed if the
/// resulting command line would exceed `limit` bytes (never silently drops
/// trailing tokens such as `profile=secure`).
pub fn clamp_cmdline_tokens_checked(base: &str, limit: usize) -> Result<String, &'static str> {
    let mut out = String::new();
    for tok in base.split_ascii_whitespace() {
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + tok.len() > limit {
            return Err("command line exceeds byte limit");
        }
        if sep > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }
    Ok(out)
}

/// Append (or replace by `key=`) a single printable ASCII token without ever
/// silently dropping existing tokens or the new token when `limit` is exceeded.
pub fn try_append_cmdline_token(
    base: &str,
    token: &str,
    limit: usize,
) -> Result<String, &'static str> {
    let key_prefix = token.find('=').map(|pos| &token[..=pos]);
    let mut out = String::new();
    for tok in base.split_ascii_whitespace() {
        if let Some(prefix) = key_prefix {
            if tok.starts_with(prefix) {
                continue;
            }
        } else if tok == token {
            continue;
        }
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + tok.len() > limit {
            return Err("command line exceeds byte limit");
        }
        if sep > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }

    if !token.is_empty() {
        if !token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
            return Err("invalid non-ASCII command line token");
        }
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + token.len() > limit {
            return Err("command line exceeds byte limit");
        }
        if sep > 0 {
            out.push(' ');
        }
        out.push_str(token);
    }
    Ok(out)
}

/// Remove any existing `nilix.rollback_from=` token from `cmdline` so omitting
/// an optional rollback marker never retains a stale generation ID.
pub fn strip_rollback_marker(cmdline: &str) -> String {
    let mut out = String::new();
    for tok in cmdline.split_ascii_whitespace() {
        if tok.starts_with("nilix.rollback_from=") {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

/// Apply optional `nilix.pkgs=...` component selection to `base`, failing
/// closed with `Err` if either `base` or the combined command line exceeds
/// `limit` bytes (fixes `bootloader-3`).
pub fn apply_components_to_cmdline_checked(
    base: &str,
    components: &[BootComponent],
    enabled: &[bool],
    force_append: bool,
    limit: usize,
) -> Result<String, &'static str> {
    if components.is_empty() {
        return clamp_cmdline_tokens_checked(base, limit);
    }
    let has_explicit_pkgs = base
        .split_ascii_whitespace()
        .any(|t| t.starts_with("nilix.pkgs="));
    if !force_append && !has_explicit_pkgs {
        return clamp_cmdline_tokens_checked(base, limit);
    }

    // Strip any existing `nilix.pkgs=` token BEFORE enforcing `limit` so
    // deselecting components from an oversized cmdline can immediately fit.
    let mut stripped = String::new();
    for tok in base.split_ascii_whitespace() {
        if tok.starts_with("nilix.pkgs=") {
            continue;
        }
        if !tok.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
            return Err("invalid non-ASCII command line token");
        }
        let sep = usize::from(!stripped.is_empty());
        if stripped.len() + sep + tok.len() > limit {
            return Err("command line exceeds byte limit");
        }
        if sep > 0 {
            stripped.push(' ');
        }
        stripped.push_str(tok);
    }

    let prefix = if stripped.is_empty() {
        "nilix.pkgs="
    } else {
        " nilix.pkgs="
    };
    let any_enabled = components.iter().zip(enabled.iter()).any(|(_, &on)| on);
    if !any_enabled {
        if stripped.len() + prefix.len() + 4 > limit {
            return Err("command line exceeds byte limit");
        }
        stripped.push_str(prefix);
        stripped.push_str("none");
        return Ok(stripped);
    }

    if stripped.len() + prefix.len() >= limit {
        return Err("command line exceeds byte limit");
    }

    let mut token = String::from(prefix);
    let mut count = 0usize;
    for (comp, &on) in components.iter().zip(enabled.iter()) {
        if !on {
            continue;
        }
        let sep = usize::from(count > 0);
        if stripped.len() + token.len() + sep + comp.id.len() > limit {
            return Err("command line exceeds byte limit");
        }
        if sep > 0 {
            token.push(',');
        }
        token.push_str(&comp.id);
        count += 1;
    }
    if count > 0 {
        stripped.push_str(&token);
    }
    Ok(stripped)
}

#[cfg(test)]
pub fn append_cmdline_token(base: &str, token: &str, limit: usize) -> String {
    append_cmdline_token_checked(base, token, limit).0
}

#[cfg(test)]
pub fn append_cmdline_token_checked(base: &str, token: &str, limit: usize) -> (String, bool) {
    let key_prefix = token.find('=').map(|pos| &token[..=pos]);
    let mut out = String::new();
    let mut truncated = false;
    for tok in base.split_ascii_whitespace() {
        if let Some(prefix) = key_prefix {
            if tok.starts_with(prefix) {
                continue;
            }
        } else if tok == token {
            continue;
        }
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + tok.len() > limit {
            truncated = true;
            break;
        }
        if sep > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }
    if truncated {
        out = strip_selftest_opt_in_tokens(&out);
    }

    if !token.is_empty() && token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + token.len() <= limit {
            if sep > 0 {
                out.push(' ');
            }
            out.push_str(token);
        } else {
            truncated = true;
            out = strip_selftest_opt_in_tokens(&out);
        }
    }
    (out, truncated)
}

/// Evaluate boot-try counters against the default entry.
///
/// If the default entry is staged/tracked and its remaining tries have reached
/// `0`, automatically switches `cfg.default_index` to `known_good_index`,
/// appends `nilix.rollback_from=<failed_id>` to the fallback entry's cmdline,
/// and records a user-visible warning banner. Returns `Some(failed_id)` when an
/// automatic rollback occurred.
#[cfg(test)]
pub fn apply_boot_tries_policy(
    cfg: &mut ParsedBootConfig,
    state: &BootTriesState,
) -> Option<String> {
    apply_boot_tries_policy_with_options(cfg, state, MAX_CMDLINE_BYTES, "")
}

#[cfg(test)]
pub fn apply_boot_tries_policy_with_limit(
    cfg: &mut ParsedBootConfig,
    state: &BootTriesState,
    max_cmdline_bytes: usize,
) -> Option<String> {
    apply_boot_tries_policy_with_options(cfg, state, max_cmdline_bytes, "")
}

pub fn apply_boot_tries_policy_with_options(
    cfg: &mut ParsedBootConfig,
    state: &BootTriesState,
    max_cmdline_bytes: usize,
    load_options: &str,
) -> Option<String> {
    let def_idx = cfg.default_index;
    let def_entry = cfg.entries.get(def_idx)?;
    let tries_left = effective_tries_for(def_entry, state)?;
    if tries_left > 0 {
        return None;
    }

    let kg_idx = cfg.known_good_index?;
    if kg_idx == def_idx || kg_idx >= cfg.entries.len() {
        return None;
    }

    let failed_id = def_entry
        .id
        .clone()
        .unwrap_or_else(|| format!("entry-{}", def_idx + 1));
    let kg_label = cfg.entries[kg_idx]
        .id
        .clone()
        .unwrap_or_else(|| format!("entry-{}", kg_idx + 1));

    cfg.default_index = kg_idx;
    let rollback_tok = format!("nilix.rollback_from={}", failed_id);
    let base_without_stale_rb =
        fallback_cmdline(&def_entry.cmdline, &cfg.entries[kg_idx].base_cmdline);
    cfg.entries[kg_idx].inherited_policy = Some(FallbackPolicy::default().after_failure(
        &def_entry.cmdline,
        load_options,
        def_entry.kernel_sha256.is_some() || def_entry.initramfs_sha256.is_some(),
    ));
    let default_enabled: Vec<bool> = cfg.components.iter().map(|c| c.default_enabled).collect();
    let updated_ok =
        try_append_cmdline_token(&base_without_stale_rb, &rollback_tok, max_cmdline_bytes)
            .ok()
            .filter(|candidate| {
                apply_components_to_cmdline_checked(
                    candidate,
                    &cfg.components,
                    &default_enabled,
                    false,
                    max_cmdline_bytes,
                )
                .is_ok()
            });
    cfg.entries[kg_idx].cmdline = updated_ok.unwrap_or(base_without_stale_rb);
    cfg.warning = Some(format!(
        "AUTO-ROLLBACK: {} exhausted tries -> {}",
        failed_id, kg_label
    ));
    Some(failed_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SHA_A: &str = "4d9c8e12f0a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabb";
    const SAMPLE_SHA_B: &str = "9b2a7c34e1f0d9c8b7a69584736251403f2e1d0c9b8a7968574635241302f1e0";

    #[test]
    fn shared_page_wx_fails_in_either_load_order() {
        for write_first in [false, true] {
            let mut pages = [0; 2];
            // Disjoint byte ranges meet in the middle of the second page.
            record_load_permissions(&mut pages, 0, 0x1800, write_first, !write_first).unwrap();
            assert!(
                record_load_permissions(&mut pages, 0x1800, 1, !write_first, write_first).is_err()
            );
        }
    }

    #[test]
    fn load_permissions_respect_boundaries_and_zero_length_segments() {
        let mut pages = [0; 2];
        record_load_permissions(&mut pages, 0, 4096, false, true).unwrap();
        record_load_permissions(&mut pages, 4095, 0, true, false).unwrap();
        record_load_permissions(&mut pages, 4095, 2, false, false).unwrap();
        record_load_permissions(&mut pages, 4096, 4096, true, false).unwrap();
        assert_eq!(
            pages,
            [
                KERNEL_PAGE_CLAIMED | KERNEL_PAGE_EXECUTABLE,
                KERNEL_PAGE_CLAIMED | KERNEL_PAGE_WRITABLE
            ]
        );
        assert!(record_load_permissions(&mut pages, 8192, 1, true, false).is_err());
        assert!(record_load_permissions(&mut pages, u64::MAX, 2, true, false).is_err());
    }

    #[test]
    fn fallback_inherits_only_profiles_and_rejects_overflow() {
        let selected = "root=bad profile=balanced PROFILE=secure selftest=1";
        let recovery = fallback_cmdline(selected, RECOVERY_CMDLINE);
        assert_eq!(
            recovery,
            format!("{RECOVERY_CMDLINE} profile=balanced PROFILE=secure")
        );
        assert!(clamp_cmdline_tokens_checked(&recovery, recovery.len() - 1).is_err());
        assert_eq!(
            fallback_cmdline(
                "profile=performance",
                "root=ok PROFILE=balanced nilix.rollback_from=old"
            ),
            "root=ok profile=performance"
        );
        assert_eq!(
            fallback_cmdline("quiet", "profile=secure"),
            "profile=secure"
        );
    }

    #[test]
    fn secure_primary_and_pinned_rollback_require_each_loaded_digest() {
        let primary = FallbackPolicy::default();
        let pinned = primary.after_failure("quiet", "", true);
        let kernel = Some([0x12; 32]);
        let initrd = Some([0x34; 32]);
        for (policy, cmdline, options) in [
            (primary, "profile=secure", ""),
            (primary, "profile=normal", "PROFILE=Strict"),
            (primary, "profile=bogus", "profile=balanced"),
            (pinned, "profile=balanced", ""),
            (pinned.after_failure("quiet", "", false), "", "profile=fast"),
        ] {
            assert!(!policy.allows(cmdline, options, None, true, initrd));
            assert!(!policy.allows(cmdline, options, kernel, true, None));
            assert!(policy.allows(cmdline, options, kernel, true, initrd));
            assert!(policy.allows(cmdline, options, kernel, false, None));
        }
        assert!(primary.allows("", "", None, true, None));
        assert!(primary.allows("profile=secure", "profile=normal", kernel, true, None));
    }

    #[test]
    fn automatic_fallback_requires_its_own_digest_for_secure_or_pinned_selection() {
        let recovery = FallbackPolicy::default();
        assert!(recovery.allows(RECOVERY_CMDLINE, "", None, false, None));
        assert!(!recovery.allows(RECOVERY_CMDLINE, "PROFILE=Secure", None, false, None));
        assert!(!recovery.allows("profile=secure", "", None, false, None));
        for (selected, pinned) in [
            ("profile=secure", false),
            ("PROFILE=Strict", false),
            ("profile=hardened", false),
            ("profile=balanced", true),
            ("profile=bogus profile=balanced", false),
        ] {
            let policy = recovery.after_failure(selected, "", pinned);
            assert!(!policy.allows(RECOVERY_CMDLINE, "", None, false, None));
            assert!(policy.allows(RECOVERY_CMDLINE, "", Some([42; 32]), false, None));
            assert!(!policy.after_failure("quiet", "", false).allows(
                RECOVERY_CMDLINE,
                "",
                None,
                false,
                None
            ));
        }

        // Last valid profile token wins across cmdline + firmware LoadOptions.
        let overridden_in_cmdline =
            recovery.after_failure("profile=secure profile=balanced", "", false);
        assert!(overridden_in_cmdline.allows(RECOVERY_CMDLINE, "", None, false, None));

        let overridden_by_load_options =
            recovery.after_failure("profile=secure", "PROFILE=Balanced", false);
        assert!(overridden_by_load_options.allows(
            RECOVERY_CMDLINE,
            "PROFILE=Balanced",
            None,
            false,
            None
        ));
        assert!(recovery.allows("profile=secure", "profile=balanced", None, false, None));
    }

    #[test]
    fn exhausted_tries_preserve_policy_without_contaminating_manual_selection() {
        let mut cfg = parse_boot_config(
            b"schema 2\ndefault new\nknown_good old\nentry New\n id new\n tries 1\n cmdline profile=secure\nentry Stable\n id old\n cmdline root=ok profile=balanced\nentry Manual\n id man\n cmdline root=man\n",
        ).unwrap();
        let state = BootTriesState::parse_strict(b"new 0\n").unwrap();
        assert_eq!(
            apply_boot_tries_policy(&mut cfg, &state).as_deref(),
            Some("new")
        );
        let kg = &cfg.entries[cfg.default_index];
        assert_eq!(kg.cmdline, "root=ok profile=secure nilix.rollback_from=new");
        assert_eq!(kg.base_cmdline, "root=ok profile=balanced");
        assert!(!kg.inherited_policy.unwrap().allows(
            &kg.cmdline,
            "",
            kg.kernel_sha256,
            kg.initramfs.is_some(),
            kg.initramfs_sha256
        ));

        // Manually selecting `Manual` (no explicit profile) and rolling back
        // to `known_good` must inherit from `base_cmdline`, NOT `profile=secure`.
        let manual = &cfg.entries[2];
        let manual_rollback_cmd = fallback_cmdline(&manual.cmdline, &kg.base_cmdline);
        assert_eq!(manual_rollback_cmd, "root=ok profile=balanced");
        let manual_policy = FallbackPolicy::default().after_failure(&manual.cmdline, "", false);
        assert!(manual_policy.allows(&manual_rollback_cmd, "", None, false, None));
    }

    #[test]
    fn fat_digest_lookup_is_case_insensitive_and_pinned_emergency_not_suppressed() {
        let digest = [0xAB; 32];
        let digests = vec![
            ("\\NILIX\\.\\FALLBACK\\\\KERNEL.ELF".to_string(), digest),
            (".\\KERNEL.ELF".to_string(), [0xCD; 32]),
        ];
        assert_eq!(
            lookup_fat_digest(&digests, "nilix\\fallback\\kernel.elf"),
            Some(digest)
        );
        assert_eq!(
            lookup_fat_digest(&digests, "nilix/./fallback/kernel.elf"),
            Some(digest)
        );
        assert_eq!(lookup_fat_digest(&digests, "kernel.elf"), Some([0xCD; 32]));
        assert_eq!(
            lookup_fat_digest(&digests, "/./KERNEL.ELF"),
            Some([0xCD; 32])
        );
        // Terminal `.` and trailing separators are not valid file paths and
        // must be rejected consistently by both `normalize_uefi_path` and
        // `fat_paths_eq`.
        assert_eq!(
            normalize_uefi_path(".\\KERNEL.ELF").as_deref(),
            Some("KERNEL.ELF")
        );
        assert_eq!(
            normalize_uefi_path("\\nilix\\.\\fallback\\\\kernel.elf").as_deref(),
            Some("nilix\\fallback\\kernel.elf")
        );
        assert_eq!(normalize_uefi_path("kernel.elf\\."), None);
        assert_eq!(normalize_uefi_path("kernel.elf/."), None);
        assert_eq!(normalize_uefi_path("kernel.elf\\"), None);
        assert_eq!(normalize_uefi_path("."), None);
        // Leading/trailing whitespace inside path components is rejected so
        // normalization is strictly idempotent (`f(f(x)) == f(x)`).
        assert_eq!(normalize_uefi_path("/ kernel.elf"), None);
        assert_eq!(normalize_uefi_path("/dir /kernel.elf"), None);
        for sample in [
            "  /kernel.elf  ",
            ".\\KERNEL.ELF",
            "\\nilix\\.\\fallback\\\\kernel.elf",
            "/my dir/kernel.elf",
        ] {
            let norm = normalize_uefi_path(sample).expect("valid sample path");
            assert_eq!(normalize_uefi_path(&norm).as_deref(), Some(norm.as_str()));
        }
        assert!(!fat_paths_eq("/ kernel.elf", "kernel.elf"));
        assert!(!fat_paths_eq("kernel.elf\\.", "kernel.elf"));
        assert!(!fat_paths_eq("kernel.elf\\", "kernel.elf"));
        assert!(should_add_emergency_candidate(
            [EmergencyCandidateView {
                kernel_path: "kernel.elf\\.",
                kernel_sha256: Some([0xCD; 32]),
                cmdline: "root=ok",
                cmdline_truncated: false,
                has_initramfs: false,
                requires_tries_persistence: false,
                fallback_policy: None,
            }],
            "",
            "kernel.elf",
            Some([0xCD; 32])
        ));

        let view = |path, digest, cmdline, truncated, has_initramfs, persist, policy| {
            EmergencyCandidateView {
                kernel_path: path,
                kernel_sha256: digest,
                cmdline,
                cmdline_truncated: truncated,
                has_initramfs,
                requires_tries_persistence: persist,
                fallback_policy: policy,
            }
        };

        // An unpinned known-good candidate targeting `kernel.elf` must NOT
        // suppress adding a pinned emergency candidate for `kernel.elf`.
        assert!(should_add_emergency_candidate(
            [view(
                "kernel.elf",
                None,
                "root=ok",
                false,
                false,
                false,
                None
            )],
            "",
            "kernel.elf",
            Some([0xCD; 32])
        ));
        // A cmdline-truncated pinned candidate must NOT suppress the shorter
        // recovery emergency candidate using the same verified digest.
        assert!(should_add_emergency_candidate(
            [view(
                "\\KERNEL.ELF",
                Some([0xCD; 32]),
                "root=ok",
                true,
                false,
                false,
                None
            )],
            "",
            "kernel.elf",
            Some([0xCD; 32])
        ));
        // A pinned candidate requiring an initramfs must NOT suppress the
        // initramfs-free recovery emergency candidate using the same digest.
        assert!(should_add_emergency_candidate(
            [view(
                "\\KERNEL.ELF",
                Some([0xCD; 32]),
                "root=ok",
                false,
                true,
                false,
                None
            )],
            "",
            "kernel.elf",
            Some([0xCD; 32])
        ));
        // A staged candidate that requires boot-tries persistence may be
        // skipped before kernel load on ESP write failure and must NOT
        // suppress the emergency recovery candidate.
        assert!(should_add_emergency_candidate(
            [view(
                ".\\KERNEL.ELF",
                Some([0xCD; 32]),
                "root=ok",
                false,
                false,
                true,
                None
            )],
            "",
            "kernel.elf",
            Some([0xCD; 32])
        ));
        // An unpinned known-good candidate rejected by its own FallbackPolicy
        // (e.g. `profile=secure` with no digest) must NOT suppress a bootable
        // recovery emergency candidate.
        assert!(should_add_emergency_candidate(
            [view(
                "kernel.elf",
                None,
                "profile=secure",
                false,
                false,
                false,
                Some(FallbackPolicy::default())
            )],
            "",
            "kernel.elf",
            None
        ));
        // An unpinned primary has no inherited policy, but its own Secure
        // profile still makes it ineligible for emergency deduplication.
        assert!(should_add_emergency_candidate(
            [view(
                "kernel.elf",
                None,
                "profile=secure",
                false,
                false,
                false,
                None
            )],
            "",
            "kernel.elf",
            None
        ));
        // An already-pinned non-truncated initramfs-free eligible candidate IS deduplicated.
        assert!(!should_add_emergency_candidate(
            [view(
                ".\\KERNEL.ELF",
                Some([0xCD; 32]),
                "root=ok",
                false,
                false,
                false,
                None
            )],
            "",
            "kernel.elf",
            Some([0xCD; 32])
        ));
        // An unpinned emergency candidate IS deduplicated against an existing eligible path.
        assert!(!should_add_emergency_candidate(
            [view(
                "kernel.elf",
                None,
                "root=ok",
                false,
                false,
                false,
                None
            )],
            "",
            "KERNEL.ELF",
            None
        ));
    }

    #[test]
    fn parse_v1_backward_compat() {
        let cfg_txt = b"\
timeout 3
default 1
entry First
    kernel \\kernel.elf
    cmdline console=ttyS0
entry Second
    kernel /boot/alt.elf
    initramfs \\initramfs.cpio
    cmdline root=live selftest=0
";
        let cfg = parse_boot_config(cfg_txt).expect("valid v1 cfg");
        assert_eq!(cfg.schema_version, 1);
        assert_eq!(cfg.timeout_secs, 3);
        assert_eq!(cfg.default_index, 1);
        assert_eq!(cfg.known_good_index, None);
        assert_eq!(cfg.entries.len(), 2);
        assert_eq!(cfg.entries[1].kernel, "boot\\alt.elf");
        assert_eq!(cfg.entries[1].initramfs.as_deref(), Some("initramfs.cpio"));
    }

    #[test]
    fn parse_v2_id_default_and_known_good() {
        let cfg_txt = format!(
            "\
schema 2
timeout 5
default g0042
known_good g0041

entry Testing Gen
    id g0042
    role staged
    tries 3
    kernel \\nilix\\gen\\g0042\\kernel.elf
    kernel_sha256 {SAMPLE_SHA_A}
    cmdline root=PARTUUID=abc nilix.gen=g0042

entry Known Good Gen
    id g0041
    role known-good
    kernel \\nilix\\gen\\g0041\\kernel.elf
    kernel_sha256 {SAMPLE_SHA_B}
    cmdline root=PARTUUID=abc nilix.gen=g0041
"
        );
        let cfg = parse_boot_config(cfg_txt.as_bytes()).expect("valid v2 cfg");
        assert_eq!(cfg.schema_version, 2);
        assert_eq!(cfg.default_index, 0);
        assert_eq!(cfg.known_good_index, Some(1));
        assert_eq!(cfg.entries[0].role, BootRole::Staged);
        assert_eq!(cfg.entries[0].tries, Some(3));
        assert!(cfg.entries[0].kernel_sha256.is_some());
        assert_eq!(cfg.entries[1].role, BootRole::KnownGood);
    }

    #[test]
    fn fail_closed_on_malformed_sha256() {
        let bad = b"\
schema 2
default g0001
entry Bad Digest
    id g0001
    kernel \\kernel.elf
    kernel_sha256 not_a_valid_hex_digest
";
        assert!(parse_boot_config(bad).is_none());
    }

    #[test]
    fn fail_closed_on_path_traversal() {
        let bad = b"\
entry Escape
    kernel \\..\\secret.elf
";
        assert!(parse_boot_config(bad).is_none());
    }

    #[test]
    fn supports_sixteen_entries_and_caps_overflow() {
        let mut txt = String::from("schema 2\ndefault g0016\n");
        for i in 1..=20 {
            txt.push_str(&format!(
                "entry Gen {i}\n    id g{i:04}\n    kernel \\nilix\\gen\\g{i:04}\\kernel.elf\n"
            ));
        }
        let cfg = parse_boot_config(txt.as_bytes()).expect("valid 16-entry cfg");
        assert_eq!(cfg.entries.len(), MAX_BOOT_ENTRIES);
        assert_eq!(MAX_BOOT_ENTRIES, 16);
        assert_eq!(cfg.default_index, 15);
        assert_eq!(cfg.entries[15].id.as_deref(), Some("g0016"));
    }

    #[test]
    fn boot_tries_auto_rollback_on_zero() {
        let cfg_txt = b"\
schema 2
default g0042
known_good g0041

entry Testing
    id g0042
    role staged
    tries 3
    kernel \\nilix\\gen\\g0042\\kernel.elf
    cmdline console=ttyS0 nilix.gen=g0042

entry Stable
    id g0041
    role known-good
    kernel \\nilix\\gen\\g0041\\kernel.elf
    cmdline console=ttyS0 nilix.gen=g0041
";
        let mut cfg = parse_boot_config(cfg_txt).unwrap();
        let state = BootTriesState::parse_strict(b"g0042 0\n").unwrap();
        let rolled = apply_boot_tries_policy(&mut cfg, &state);
        assert_eq!(rolled.as_deref(), Some("g0042"));
        assert_eq!(cfg.default_index, 1);
        assert!(cfg.entries[1].cmdline.contains("nilix.rollback_from=g0042"));
        assert!(cfg
            .warning
            .as_deref()
            .unwrap_or("")
            .contains("AUTO-ROLLBACK"));
    }

    #[test]
    fn boot_tries_roundtrip_serialization() {
        let mut state = BootTriesState::default();
        state.set("g0042", 2);
        state.set("g0041", 0);
        let serialized = state.serialize();
        let reparsed = BootTriesState::parse_strict(serialized.as_bytes()).unwrap();
        assert_eq!(reparsed.get("g0042"), Some(2));
        assert_eq!(reparsed.get("g0041"), Some(0));
    }

    #[test]
    fn append_cmdline_replaces_existing_key_and_respects_limit() {
        let updated = append_cmdline_token(
            "console=ttyS0 nilix.rollback_from=g0010 root=live",
            "nilix.rollback_from=g0042",
            256,
        );
        assert_eq!(updated, "console=ttyS0 root=live nilix.rollback_from=g0042");

        // Tight limit prevents overflow.
        let clamped = append_cmdline_token("console=ttyS0", "nilix.rollback_from=g0042", 20);
        assert_eq!(clamped, "console=ttyS0");
        assert!(clamped.len() <= 20);
    }

    #[test]
    fn reject_tracked_default_without_id_or_distinct_known_good() {
        // Missing id on staged default -> fail-closed.
        let missing_id = b"\
schema 2
default 0
known_good g0001
entry Staged Without ID
    role staged
    tries 1
    kernel \\kernel.elf
entry Known Good
    id g0001
    role known-good
    kernel \\kernel.elf
";
        assert!(parse_boot_config(missing_id).is_none());

        // Missing known_good -> fail-closed.
        let missing_kg = b"\
schema 2
default g0002
entry Staged Without Known Good
    id g0002
    role staged
    tries 2
    kernel \\kernel.elf
";
        assert!(parse_boot_config(missing_kg).is_none());

        // known_good pointing at the staged default itself -> fail-closed.
        let self_kg = b"\
schema 2
default g0002
known_good g0002
entry Staged Self KG
    id g0002
    role staged
    tries 2
    kernel \\kernel.elf
";
        assert!(parse_boot_config(self_kg).is_none());
    }

    #[test]
    fn boot_tries_prunes_obsolete_ids_and_records_seventeenth() {
        let mut state = BootTriesState::default();
        for i in 1..=16 {
            assert!(state.set(&format!("g{i:04}"), 0));
        }
        // Only g0016 and g0017 remain active in the menu; obsolete g0001..g0015 pruned.
        state.prune_to_active_ids(&["g0016", "g0017"]);
        assert_eq!(state.get("g0001"), None);
        assert_eq!(state.get("g0016"), Some(0));
        assert!(state.set("g0017", 2));
        assert_eq!(state.get("g0017"), Some(2));

        // Even without explicit pruning, inserting a 17th distinct ID succeeds via eviction.
        let mut full = BootTriesState::default();
        for i in 1..=16 {
            assert!(full.set(&format!("h{i:04}"), 1));
        }
        assert!(full.set("h0017", 2));
        assert_eq!(full.get("h0017"), Some(2));
    }

    #[test]
    fn boot_tries_parse_strict_rejects_corrupt_or_empty() {
        assert!(BootTriesState::parse_strict(b"").is_none());
        assert!(BootTriesState::parse_strict(b"   \n").is_none());
        assert!(BootTriesState::parse_strict(b"# comment-only truncated header\n").is_none());
        assert!(BootTriesState::parse_strict(b"bad line extra\n").is_none());
        assert!(BootTriesState::parse_strict(b"g0042 notanumber\n").is_none());
        let ok = BootTriesState::parse_strict(b"# header\ng0042 2\n").unwrap();
        assert_eq!(ok.get("g0042"), Some(2));
    }

    #[test]
    fn bootloader3_parse_boot_config_rejects_260_byte_cmdline_ending_in_profile_secure() {
        let mut cmdline = String::from("console=ttyS0 ");
        while cmdline.len() + "profile=secure".len() < 260 {
            cmdline.push_str("pad=0123456789 ");
        }
        cmdline.push_str("profile=secure");
        assert!(cmdline.len() >= 260);
        assert!(cmdline.ends_with("profile=secure"));

        let cfg_txt = format!(
            "schema 2\ndefault g0001\nentry Secure\n    id g0001\n    kernel \\kernel.elf\n    cmdline {cmdline}\n"
        );
        assert!(
            parse_boot_config(cfg_txt.as_bytes()).is_none(),
            "260-byte cmdline ending in profile=secure must be rejected, never silently truncated"
        );
    }

    #[test]
    fn bootloader3_apply_components_and_clamp_reject_200_byte_cmdline_under_195_limit() {
        let mut cmdline = String::from("console=ttyS0 ");
        while cmdline.len() + "profile=secure".len() < 200 {
            cmdline.push_str("arg=0123456789 ");
        }
        cmdline.push_str("profile=secure");
        assert!(cmdline.len() >= 200);
        assert!(cmdline.len() <= MAX_CMDLINE_BYTES);

        // Under a 195-byte effective limit (e.g. 60 bytes of UEFI LoadOptions),
        // both clamp_cmdline_tokens_checked and apply_components_to_cmdline_checked
        // must return Err rather than silently dropping `profile=secure`.
        assert!(clamp_cmdline_tokens_checked(&cmdline, 195).is_err());
        assert!(apply_components_to_cmdline_checked(&cmdline, &[], &[], false, 195).is_err());

        // When the limit accommodates the full line, `profile=secure` is preserved.
        let ok = apply_components_to_cmdline_checked(&cmdline, &[], &[], false, MAX_CMDLINE_BYTES)
            .expect("cmdline within 256-byte limit should succeed");
        assert!(ok.contains("profile=secure"));

        // Deselecting components from an oversized `nilix.pkgs=...` cmdline must
        // strip the old `nilix.pkgs=` token before enforcing `limit` so it recovers.
        let comps = vec![
            BootComponent {
                id: String::from("a"),
                label: String::from("A"),
                default_enabled: true,
            },
            BootComponent {
                id: String::from("very_long_optional_component_name"),
                label: String::from("Long"),
                default_enabled: false,
            },
        ];
        let oversized_pkgs = "console=ttyS0 nilix.pkgs=a,very_long_optional_component_name";
        assert!(oversized_pkgs.len() > 35);
        let recovered =
            apply_components_to_cmdline_checked(oversized_pkgs, &comps, &[true, false], true, 35)
                .expect("deselecting long component should fit within 35 bytes");
        assert_eq!(recovered, "console=ttyS0 nilix.pkgs=a");
    }

    #[test]
    fn bootloader3_try_append_rejects_overflow_without_dropping_profile_secure() {
        let mut cmdline = String::from("console=ttyS0 ");
        while cmdline.len() + "profile=secure".len() < 245 {
            cmdline.push_str("opt=0123456789 ");
        }
        cmdline.push_str("profile=secure");
        assert!(cmdline.len() <= MAX_CMDLINE_BYTES);

        // Appending a token that would overflow 256 bytes returns Err instead of
        // silently dropping trailing tokens.
        assert!(
            try_append_cmdline_token(&cmdline, "nilix.rollback_from=g0042", MAX_CMDLINE_BYTES)
                .is_err()
        );

        // Auto-rollback respects the effective UEFI LoadOptions budget (`max_menu_bytes`)
        // including subsequent default component expansion (`nilix.pkgs=...`),
        // so appending optional `nilix.rollback_from=...` never disqualifies a
        // bootable known-good entry.
        let mut cfg = parse_boot_config(
            b"schema 2\ndefault g0042\nknown_good g0001\ncomponent base Base\nentry New\n    id g0042\n    kernel \\k1.elf\n    tries 1\nentry Stable\n    id g0001\n    kernel \\k0.elf\n    cmdline console=ttyS0 nilix.pkgs=a\n",
        )
        .unwrap();
        let tries = BootTriesState::parse_strict(b"g0042 0\n").unwrap();
        // `console=ttyS0 nilix.pkgs=a` (26) + ` nilix.rollback_from=g0042` (26) = 52 bytes,
        // which fits 52 bytes before component expansion, but expanding `nilix.pkgs=a` ->
        // `nilix.pkgs=base` needs 55 bytes. Rollback must skip the optional marker.
        let rolled = apply_boot_tries_policy_with_limit(&mut cfg, &tries, 52);
        assert_eq!(rolled.as_deref(), Some("g0042"));
        assert_eq!(cfg.default_index, 1);
        assert_eq!(cfg.entries[1].cmdline, "console=ttyS0 nilix.pkgs=a");

        // Replacing a shorter stale `nilix.rollback_from=x` with a longer ID that
        // exceeds the budget must strip the stale marker rather than keeping it.
        let mut cfg_stale = parse_boot_config(
            b"schema 2\ndefault longer_gen\nknown_good g0001\nentry New\n    id longer_gen\n    kernel \\k1.elf\n    tries 1\nentry Stable\n    id g0001\n    kernel \\k0.elf\n    cmdline console=ttyS0 nilix.rollback_from=x\n",
        )
        .unwrap();
        let tries_stale = BootTriesState::parse_strict(b"longer_gen 0\n").unwrap();
        let rolled_stale = apply_boot_tries_policy_with_limit(&mut cfg_stale, &tries_stale, 40);
        assert_eq!(rolled_stale.as_deref(), Some("longer_gen"));
        assert_eq!(cfg_stale.entries[1].cmdline, "console=ttyS0");
    }
}
