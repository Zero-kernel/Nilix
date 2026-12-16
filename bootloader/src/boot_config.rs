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
    pub fn parse(raw: &[u8]) -> Self {
        let mut out = Self::default();
        let Ok(text) = core::str::from_utf8(raw) else {
            return out;
        };
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_ascii_whitespace();
            let Some(id) = parts.next() else {
                continue;
            };
            let Some(val_str) = parts.next() else {
                continue;
            };
            if !is_valid_entry_id(id) {
                continue;
            }
            if let Ok(count) = val_str.parse::<u8>() {
                out.set(id, count.min(MAX_BOOT_TRIES));
            }
        }
        out
    }

    pub fn get(&self, id: &str) -> Option<u8> {
        self.entries
            .iter()
            .find(|(existing, _)| existing == id)
            .map(|(_, count)| *count)
    }

    pub fn set(&mut self, id: &str, count: u8) {
        if !is_valid_entry_id(id) {
            return;
        }
        let clamped = count.min(MAX_BOOT_TRIES);
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == id) {
            *existing = clamped;
        } else if self.entries.len() < MAX_BOOT_ENTRIES {
            self.entries.push((id.to_string(), clamped));
        }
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

/// Normalize a boot configuration path into a UEFI relative backslash path
/// (e.g. `/nilix/gen/g0042/kernel.elf` or `\kernel.elf` -> `nilix\gen\g0042\kernel.elf`).
pub fn normalize_uefi_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 240 {
        return None;
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if !ch.is_ascii() || ch.is_ascii_control() {
            return None;
        }
        if ch == '/' {
            out.push('\\');
        } else {
            out.push(ch);
        }
    }
    // Reject path traversal segments ("..") to keep reads confined to ESP.
    for seg in out.split('\\') {
        if seg == ".." {
            return None;
        }
    }
    let stripped = out.trim_start_matches('\\');
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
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
                            continue;
                        }
                        let sep = usize::from(!entries[idx].cmdline.is_empty());
                        if entries[idx].cmdline.len() + sep + tok.len() > MAX_CMDLINE_BYTES {
                            break;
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
pub fn append_cmdline_token(base: &str, token: &str, limit: usize) -> String {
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
            break;
        }
        if sep > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }

    if !token.is_empty() && token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + token.len() <= limit {
            if sep > 0 {
                out.push(' ');
            }
            out.push_str(token);
        }
    }
    out
}

/// Evaluate boot-try counters against the default entry.
///
/// If the default entry is staged/tracked and its remaining tries have reached
/// `0`, automatically switches `cfg.default_index` to `known_good_index`,
/// appends `nilix.rollback_from=<failed_id>` to the fallback entry's cmdline,
/// and records a user-visible warning banner. Returns `Some(failed_id)` when an
/// automatic rollback occurred.
pub fn apply_boot_tries_policy(
    cfg: &mut ParsedBootConfig,
    state: &BootTriesState,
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
    cfg.entries[kg_idx].cmdline = append_cmdline_token(
        &cfg.entries[kg_idx].cmdline,
        &rollback_tok,
        MAX_CMDLINE_BYTES,
    );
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
        let state = BootTriesState::parse(b"g0042 0\n");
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
        let reparsed = BootTriesState::parse(serialized.as_bytes());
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
}
