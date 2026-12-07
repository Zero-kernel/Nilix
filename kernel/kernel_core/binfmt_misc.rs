//! Linux `binfmt_misc` Binary Format Registration & Exec Matcher
//!
//! Implements `/proc/sys/fs/binfmt_misc/{register,status,<name>}` parsing,
//! registration, status management, and `execve(2)` binary matching per Linux
//! `Documentation/admin-guide/binfmt-misc.rst`:
//! - Registration syntax: `:name:type:offset:magic:mask:interpreter:flags`
//!   (where the leading byte is an arbitrary single-byte delimiter)
//! - Match types:
//!   - `'M'` (magic): matches `magic` (with optional `mask` and byte `offset`)
//!     against the executable header prefix; supports `\xNN` hex escapes
//!   - `'E'` (extension): matches the filename extension after the final `.`
//! - Flags: `'P'` (preserve `argv[0]`), `'O'`, `'C'`, `'F'`
//! - Global toggle (`status`: `"1"` enable, `"0"` disable, `"-1"` flush all)
//! - Per-entry toggle (`<name>`: `"1"` enable, `"0"` disable, `"-1"` remove)
//!
//! # Performance & Lock Discipline
//! - `ACTIVE_ENTRIES` atomic fast-path ensures `execve` pays zero spinlock
//!   overhead when no `binfmt_misc` handlers are registered or globally enabled.
//! - `BINFMT_MISC_TABLE` is a pure leaf spinlock (never held across VFS I/O).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use spin::Mutex;

use crate::syscall::SyscallError;

/// Maximum simultaneously registered `binfmt_misc` handlers.
pub const MAX_BINFMT_MISC_ENTRIES: usize = 64;

/// Maximum magic/mask/extension pattern length in bytes (matches Linux `BINPRM_BUF_SIZE`).
pub const MAX_MAGIC_LEN: usize = 128;

/// Maximum header offset + magic window inspected during `execve`.
pub const BINFMT_MISC_PREFIX_WINDOW: usize = 256;

/// Maximum handler name length (Linux limits to 128 bytes; matches dirent caps).
pub const MAX_ENTRY_NAME_LEN: usize = 64;

/// Maximum interpreter path length.
pub const MAX_INTERP_PATH_LEN: usize = 256;

/// Maximum single registration line length accepted by `/proc/sys/fs/binfmt_misc/register`.
pub const MAX_REGISTER_LINE_LEN: usize = 1024;

/// `binfmt_misc` entry flags.
pub const BINFMT_FLAG_PRESERVE_ARGV0: u8 = 1 << 0; // 'P'
pub const BINFMT_FLAG_OPEN_BINARY: u8 = 1 << 1; // 'O'
pub const BINFMT_FLAG_CREDENTIALS: u8 = 1 << 2; // 'C'
pub const BINFMT_FLAG_FIX_BINARY: u8 = 1 << 3; // 'F'

#[derive(Debug, Clone, PartialEq, Eq)]
enum MatchKind {
    Magic {
        offset: usize,
        magic: Vec<u8>,
        mask: Option<Vec<u8>>,
    },
    Extension {
        ext: String,
    },
}

#[derive(Debug, Clone)]
struct BinfmtEntry {
    name: String,
    enabled: bool,
    kind: MatchKind,
    interpreter: String,
    flags: u8,
}

/// Matched `binfmt_misc` interpreter invocation returned to `execve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinfmtMatch {
    pub interpreter: String,
    pub preserve_argv0: bool,
}

static GLOBAL_ENABLED: AtomicBool = AtomicBool::new(true);
static ACTIVE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static BINFMT_MISC_TABLE: Mutex<Vec<BinfmtEntry>> = Mutex::new(Vec::new());

/// Fast check whether any `binfmt_misc` entry is currently active.
#[inline]
pub fn has_active_entries() -> bool {
    GLOBAL_ENABLED.load(Ordering::Acquire) && ACTIVE_ENTRIES.load(Ordering::Acquire) > 0
}

/// Returns whether `binfmt_misc` is globally enabled.
#[inline]
pub fn is_globally_enabled() -> bool {
    GLOBAL_ENABLED.load(Ordering::Acquire)
}

/// Read `/proc/sys/fs/binfmt_misc/status` content.
pub fn status_text() -> &'static str {
    if is_globally_enabled() {
        "enabled\n"
    } else {
        "disabled\n"
    }
}

/// Handle a write to `/proc/sys/fs/binfmt_misc/status` (`"0"`, `"1"`, or `"-1"`).
pub fn write_global_status(data: &[u8]) -> Result<(), SyscallError> {
    let s = core::str::from_utf8(data)
        .map_err(|_| SyscallError::EINVAL)?
        .trim();
    match s {
        "0" => {
            GLOBAL_ENABLED.store(false, Ordering::Release);
            Ok(())
        }
        "1" => {
            GLOBAL_ENABLED.store(true, Ordering::Release);
            Ok(())
        }
        "-1" => {
            let mut tbl = BINFMT_MISC_TABLE.lock();
            tbl.clear();
            ACTIVE_ENTRIES.store(0, Ordering::Release);
            Ok(())
        }
        _ => Err(SyscallError::EINVAL),
    }
}

/// Decode `\xNN` escape sequences in a `binfmt_misc` magic or mask field.
fn decode_hex_escapes(raw: &[u8]) -> Result<Vec<u8>, SyscallError> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let byte =
            if raw[i] == b'\\' && i + 3 < raw.len() && (raw[i + 1] == b'x' || raw[i + 1] == b'X') {
                let hi = hex_nibble(raw[i + 2]).ok_or(SyscallError::EINVAL)?;
                let lo = hex_nibble(raw[i + 3]).ok_or(SyscallError::EINVAL)?;
                i += 4;
                (hi << 4) | lo
            } else {
                let b = raw[i];
                i += 1;
                b
            };
        if out.len() >= MAX_MAGIC_LEN {
            return Err(SyscallError::EINVAL);
        }
        out.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
        out.push(byte);
    }
    Ok(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn validate_entry_name(name: &str) -> Result<(), SyscallError> {
    if name.is_empty()
        || name.len() > MAX_ENTRY_NAME_LEN
        || name == "."
        || name == ".."
        || name == "register"
        || name == "status"
        || name
            .bytes()
            .any(|b| b == b'/' || b == 0 || b < 0x20 || b == 0x7f)
    {
        return Err(SyscallError::EINVAL);
    }
    Ok(())
}

/// Parse and register a `binfmt_misc` handler line written to
/// `/proc/sys/fs/binfmt_misc/register`.
pub fn register_entry(raw: &[u8]) -> Result<(), SyscallError> {
    // Strip optional single trailing newline (matches Linux `create_entry`).
    let line = if raw.ends_with(b"\n") {
        &raw[..raw.len() - 1]
    } else {
        raw
    };
    if line.len() < 11 || line.len() > MAX_REGISTER_LINE_LEN {
        return Err(SyscallError::EINVAL);
    }
    let delim = line[0];
    // Split into 7 fields after the leading delimiter:
    // name, type, offset, magic, mask, interpreter, flags.
    let mut fields: [&[u8]; 7] = [&[]; 7];
    let mut start = 1usize;
    for slot in fields.iter_mut().take(6) {
        let rel = line[start..]
            .iter()
            .position(|&b| b == delim)
            .ok_or(SyscallError::EINVAL)?;
        *slot = &line[start..start + rel];
        start = start + rel + 1;
    }
    fields[6] = &line[start..];

    let name_str = core::str::from_utf8(fields[0]).map_err(|_| SyscallError::EINVAL)?;
    validate_entry_name(name_str)?;

    if fields[1].len() != 1 {
        return Err(SyscallError::EINVAL);
    }
    let match_type = fields[1][0];

    let interp_str = core::str::from_utf8(fields[5]).map_err(|_| SyscallError::EINVAL)?;
    if interp_str.is_empty()
        || !interp_str.starts_with('/')
        || interp_str.len() > MAX_INTERP_PATH_LEN
        || interp_str.bytes().any(|b| b == 0)
    {
        return Err(SyscallError::EINVAL);
    }

    let mut flags = 0u8;
    for &f in fields[6] {
        match f {
            b'P' => flags |= BINFMT_FLAG_PRESERVE_ARGV0,
            b'O' => flags |= BINFMT_FLAG_OPEN_BINARY,
            b'C' => flags |= BINFMT_FLAG_CREDENTIALS,
            b'F' => flags |= BINFMT_FLAG_FIX_BINARY,
            _ => return Err(SyscallError::EINVAL),
        }
    }

    let kind = match match_type {
        b'M' => {
            let offset = if fields[2].is_empty() {
                0usize
            } else {
                let off_str = core::str::from_utf8(fields[2]).map_err(|_| SyscallError::EINVAL)?;
                off_str.parse::<usize>().map_err(|_| SyscallError::EINVAL)?
            };
            let magic = decode_hex_escapes(fields[3])?;
            if magic.is_empty() {
                return Err(SyscallError::EINVAL);
            }
            if offset
                .checked_add(magic.len())
                .map_or(true, |end| end > BINFMT_MISC_PREFIX_WINDOW)
            {
                return Err(SyscallError::EINVAL);
            }
            let mask = if fields[4].is_empty() {
                None
            } else {
                let m = decode_hex_escapes(fields[4])?;
                if m.len() != magic.len() {
                    return Err(SyscallError::EINVAL);
                }
                Some(m)
            };
            MatchKind::Magic {
                offset,
                magic,
                mask,
            }
        }
        b'E' => {
            if !fields[2].is_empty() || !fields[4].is_empty() {
                return Err(SyscallError::EINVAL);
            }
            let ext_str = core::str::from_utf8(fields[3]).map_err(|_| SyscallError::EINVAL)?;
            if ext_str.is_empty()
                || ext_str.len() > MAX_MAGIC_LEN
                || ext_str.bytes().any(|b| b == b'/' || b == b'.' || b == 0)
            {
                return Err(SyscallError::EINVAL);
            }
            let mut ext = String::new();
            ext.try_reserve(ext_str.len())
                .map_err(|_| SyscallError::ENOMEM)?;
            ext.push_str(ext_str);
            MatchKind::Extension { ext }
        }
        _ => return Err(SyscallError::EINVAL),
    };

    let mut name = String::new();
    name.try_reserve(name_str.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    name.push_str(name_str);

    let mut interpreter = String::new();
    interpreter
        .try_reserve(interp_str.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    interpreter.push_str(interp_str);

    let entry = BinfmtEntry {
        name,
        enabled: true,
        kind,
        interpreter,
        flags,
    };

    let mut tbl = BINFMT_MISC_TABLE.lock();
    if tbl.iter().any(|e| e.name == entry.name) {
        return Err(SyscallError::EEXIST);
    }
    if tbl.len() >= MAX_BINFMT_MISC_ENTRIES {
        return Err(SyscallError::ENOSPC);
    }
    tbl.try_reserve(1).map_err(|_| SyscallError::ENOMEM)?;
    tbl.push(entry);
    let enabled_count = tbl.iter().filter(|e| e.enabled).count();
    ACTIVE_ENTRIES.store(enabled_count, Ordering::Release);
    Ok(())
}

/// Snapshot all registered entry names for `/proc/sys/fs/binfmt_misc` `readdir`.
pub fn list_entry_names() -> Result<Vec<String>, SyscallError> {
    let tbl = BINFMT_MISC_TABLE.lock();
    let mut out = Vec::new();
    out.try_reserve(tbl.len())
        .map_err(|_| SyscallError::ENOMEM)?;
    for entry in tbl.iter() {
        let mut s = String::new();
        s.try_reserve(entry.name.len())
            .map_err(|_| SyscallError::ENOMEM)?;
        s.push_str(&entry.name);
        out.push(s);
    }
    Ok(out)
}

/// Returns `true` if a `binfmt_misc` entry named `name` exists.
pub fn entry_exists(name: &str) -> bool {
    let tbl = BINFMT_MISC_TABLE.lock();
    tbl.iter().any(|e| e.name == name)
}

/// Render `/proc/sys/fs/binfmt_misc/<name>` status text.
pub fn format_entry(name: &str) -> Result<Option<String>, SyscallError> {
    let tbl = BINFMT_MISC_TABLE.lock();
    let Some(entry) = tbl.iter().find(|e| e.name == name) else {
        return Ok(None);
    };
    let mut out = String::new();
    out.try_reserve(256).map_err(|_| SyscallError::ENOMEM)?;
    let _ = writeln!(
        out,
        "{}",
        if entry.enabled { "enabled" } else { "disabled" }
    );
    let _ = writeln!(out, "interpreter {}", entry.interpreter);
    let _ = write!(out, "flags: ");
    if (entry.flags & BINFMT_FLAG_PRESERVE_ARGV0) != 0 {
        let _ = out.write_char('P');
    }
    if (entry.flags & BINFMT_FLAG_OPEN_BINARY) != 0 {
        let _ = out.write_char('O');
    }
    if (entry.flags & BINFMT_FLAG_CREDENTIALS) != 0 {
        let _ = out.write_char('C');
    }
    if (entry.flags & BINFMT_FLAG_FIX_BINARY) != 0 {
        let _ = out.write_char('F');
    }
    let _ = out.write_char('\n');
    match &entry.kind {
        MatchKind::Magic {
            offset,
            magic,
            mask,
        } => {
            let _ = writeln!(out, "offset {}", offset);
            let _ = write!(out, "magic ");
            for &b in magic {
                let _ = write!(out, "{:02x}", b);
            }
            let _ = out.write_char('\n');
            if let Some(m) = mask {
                let _ = write!(out, "mask ");
                for &b in m {
                    let _ = write!(out, "{:02x}", b);
                }
                let _ = out.write_char('\n');
            }
        }
        MatchKind::Extension { ext } => {
            let _ = writeln!(out, "extension .{}", ext);
        }
    }
    Ok(Some(out))
}

/// Handle a write to `/proc/sys/fs/binfmt_misc/<name>` (`"0"`, `"1"`, or `"-1"`).
pub fn write_entry_status(name: &str, data: &[u8]) -> Result<(), SyscallError> {
    let s = core::str::from_utf8(data)
        .map_err(|_| SyscallError::EINVAL)?
        .trim();
    let mut tbl = BINFMT_MISC_TABLE.lock();
    let Some(idx) = tbl.iter().position(|e| e.name == name) else {
        return Err(SyscallError::ENOENT);
    };
    match s {
        "0" => tbl[idx].enabled = false,
        "1" => tbl[idx].enabled = true,
        "-1" => {
            tbl.remove(idx);
        }
        _ => return Err(SyscallError::EINVAL),
    }
    let enabled_count = tbl.iter().filter(|e| e.enabled).count();
    ACTIVE_ENTRIES.store(enabled_count, Ordering::Release);
    Ok(())
}

/// Match an executable's `path` and header `prefix` against registered enabled
/// `binfmt_misc` entries (most-recently-registered first, matching Linux `list_add`).
pub fn match_binary(path: &str, prefix: &[u8]) -> Option<BinfmtMatch> {
    if !has_active_entries() {
        return None;
    }
    let basename = path.rsplit('/').next().unwrap_or(path);
    let ext_opt = basename.rsplit_once('.').map(|(_, ext)| ext);

    let tbl = BINFMT_MISC_TABLE.lock();
    for entry in tbl.iter().rev() {
        if !entry.enabled {
            continue;
        }
        let matched = match &entry.kind {
            MatchKind::Magic {
                offset,
                magic,
                mask,
            } => {
                let end = offset.saturating_add(magic.len());
                if end > prefix.len() {
                    false
                } else {
                    let slice = &prefix[*offset..end];
                    match mask {
                        Some(m) => slice
                            .iter()
                            .zip(magic.iter())
                            .zip(m.iter())
                            .all(|((&b, &want), &mask_b)| (b & mask_b) == (want & mask_b)),
                        None => slice == magic.as_slice(),
                    }
                }
            }
            MatchKind::Extension { ext } => ext_opt.is_some_and(|e| e == ext.as_str()),
        };
        if matched {
            let mut interp = String::new();
            if interp.try_reserve(entry.interpreter.len()).is_err() {
                return None;
            }
            interp.push_str(&entry.interpreter);
            return Some(BinfmtMatch {
                interpreter: interp,
                preserve_argv0: (entry.flags & BINFMT_FLAG_PRESERVE_ARGV0) != 0,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binfmt_misc_magic_extension_status_and_flush() {
        // Clear any leftover state from prior tests.
        write_global_status(b"-1\n").expect("flush");
        write_global_status(b"1\n").expect("enable");
        assert!(!has_active_entries());
        assert_eq!(status_text(), "enabled\n");

        // Register a magic handler with hex escape + mask + P flag.
        register_entry(b":wasm:M:0:\\x00asm:\\xff\\xff\\xff\\xff:/usr/bin/wasmrun:P\n")
            .expect("register wasm magic");
        // Register an extension handler.
        register_entry(b":pyext:E::py::/usr/bin/python3:\n").expect("register py ext");
        assert!(has_active_entries());
        assert!(entry_exists("wasm"));
        assert!(entry_exists("pyext"));
        assert_eq!(
            register_entry(b":wasm:E::wasm::/bin/true:"),
            Err(SyscallError::EEXIST)
        );

        let m = match_binary("/tmp/app.bin", b"\x00asm\x01\x00\x00\x00").expect("match wasm");
        assert_eq!(m.interpreter, "/usr/bin/wasmrun");
        assert!(m.preserve_argv0);

        let e = match_binary("/tmp/script.py", b"print(1)\n").expect("match py ext");
        assert_eq!(e.interpreter, "/usr/bin/python3");
        assert!(!e.preserve_argv0);

        assert!(match_binary("/tmp/plain", b"hello").is_none());

        let info = format_entry("wasm").expect("fmt").expect("exists");
        assert!(info.contains("enabled\n"));
        assert!(info.contains("interpreter /usr/bin/wasmrun\n"));
        assert!(info.contains("flags: P\n"));
        assert!(info.contains("magic 0061736d\n"));

        // Disable single entry
        write_entry_status("wasm", b"0\n").expect("disable wasm");
        assert!(match_binary("/tmp/app.bin", b"\x00asm\x01\x00\x00\x00").is_none());
        // Global disable
        write_global_status(b"0\n").expect("global disable");
        assert_eq!(status_text(), "disabled\n");
        assert!(match_binary("/tmp/script.py", b"print(1)\n").is_none());
        // Re-enable and remove
        write_global_status(b"1\n").expect("global enable");
        write_entry_status("pyext", b"-1\n").expect("remove pyext");
        assert!(!entry_exists("pyext"));
        write_global_status(b"-1\n").expect("flush all");
        assert!(!has_active_entries());
    }
}
