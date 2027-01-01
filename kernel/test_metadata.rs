//! Shared by build.rs and the standalone rustc --test coverage gate.
//! Keep this std-only. The hosted inventory builds both without Cargo.

use std::fs;
use std::path::{Path, PathBuf};

pub const P0_CATEGORIES: [&str; 5] = ["Architecture", "Memory", "IPC", "Scheduler", "VFS"];
pub const MIN_P0: usize = 3;

#[derive(Debug, PartialEq, Eq)]
pub enum Status {
    Implemented,
    Skipped,
    Placeholder,
    DeferredOnly,
    Unknown,
}

#[derive(Debug)]
pub struct TestMetadata {
    pub name: String,
    pub runtime_name: Option<String>,
    pub category: String,
    pub priority: String,
    pub status: Status,
    pub description: Option<String>,
    pub placeholder_date: Option<String>,
    pub waiver_owner: Option<String>,
    pub waiver_expiration: Option<String>,
    pub file: PathBuf,
    pub line: usize,
}

impl TestMetadata {
    pub fn implemented_p0(&self) -> bool {
        self.priority == "P0" && self.status == Status::Implemented
    }
}

/// Preserve the main module first, followed by its files in a stable order.
/// A missing source or unreadable directory must never shrink the registry.
pub fn scan_test_files(manifest_dir: &Path) -> Vec<PathBuf> {
    let src = manifest_dir.join("src");
    let mut files = vec![src.join("runtime_tests.rs")];
    for entry in fs::read_dir(src.join("runtime_tests")).expect("read runtime test directory") {
        let path = entry.expect("read runtime test directory entry").path();
        if path.extension().is_some_and(|ext| ext == "rs") {
            files.push(path);
        }
    }
    files[1..].sort();
    files
}

pub fn parse_test_metadata(files: &[PathBuf]) -> Vec<TestMetadata> {
    files
        .iter()
        .flat_map(|file| {
            let source = fs::read_to_string(file)
                .unwrap_or_else(|err| panic!("cannot read {}: {err}", file.display()));
            parse_source(file, &source)
        })
        .collect()
}

// Keep delimited groups intact. In particular a literal is a single token,
// even if it contains braces, comments or an entire fake implementation.
#[derive(Debug)]
enum Token<'a> {
    Word(&'a str),
    Group(char, Vec<Token<'a>>),
}
use Token::{Group, Word};

fn tokens<'a>(source: &mut &'a str, close: Option<char>) -> Vec<Token<'a>> {
    let mut result = Vec::new();
    loop {
        let s = source.trim_start();
        let Some(first) = s.chars().next() else {
            assert!(close.is_none(), "unclosed delimiter in runtime test source");
            break;
        };
        if Some(first) == close {
            *source = &s[1..];
            break;
        }
        if let Some(end) = match first {
            '(' => Some(')'),
            '[' => Some(']'),
            '{' => Some('}'),
            _ => None,
        } {
            *source = &s[1..];
            result.push(Group(first, tokens(source, Some(end))));
            continue;
        }
        if s.starts_with("//") {
            let n = s.find('\n').unwrap_or(s.len());
            if s.starts_with("///") && !s.starts_with("////") {
                result.push(Word(&s[..n]));
            }
            *source = &s[n..];
            continue;
        }
        if s.starts_with("/*") {
            let (mut n, mut depth) = (2, 1);
            while depth != 0 {
                let i = s[n..].find(['/', '*']).expect("unclosed block comment") + n;
                if s[i..].starts_with("/*") {
                    depth += 1;
                    n = i + 2;
                } else if s[i..].starts_with("*/") {
                    depth -= 1;
                    n = i + 2;
                } else {
                    n = i + 1;
                }
            }
            if s.starts_with("/**") && !s.starts_with("/***") && n > 4 {
                result.push(Word(&s[..n]));
            }
            *source = &s[n..];
            continue;
        }

        let prefix = s
            .strip_prefix('b')
            .or_else(|| s.strip_prefix('c'))
            .unwrap_or(s);
        let raw = prefix.strip_prefix('r').and_then(|r| {
            let body = r.trim_start_matches('#');
            body.strip_prefix('"')
                .map(|text| (&r[..r.len() - body.len()], text))
        });
        let n = if let Some((hashes, text)) = raw {
            let end = format!("\"{hashes}");
            s.len() - text.len() + text.find(&end).expect("unclosed raw string") + end.len()
        } else if first == '"'
            || (first == '\'' && (s.starts_with("'\\") || s[1..].chars().nth(1) == Some('\'')))
        {
            let mut chars = s[1..].char_indices();
            loop {
                let (i, c) = chars.next().expect("unclosed literal");
                if c == first {
                    break i + 2;
                }
                if c == '\\' {
                    chars.next();
                }
            }
        } else if first.is_alphanumeric() || first == '_' {
            s.find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(s.len())
        } else if ["::", "=>", "&&", "||"].iter().any(|op| s.starts_with(op)) {
            2
        } else {
            first.len_utf8()
        };
        result.push(Word(&s[..n]));
        *source = &s[n..];
    }
    result
}

fn docs<'a>(mut before: &[Token<'a>]) -> Vec<&'a str> {
    let mut lines = Vec::new();
    loop {
        match before {
            [rest @ .., Word("#"), Group('[', _)]
            | [rest @ .., Word("pub"), Group('(', _)]
            | [rest @ .., Word("pub")] => before = rest,
            [rest @ .., Word(s)] if s.starts_with("///") => {
                lines.push(s[3..].trim());
                before = rest;
            }
            [rest @ .., Word(s)] if s.starts_with("/**") => {
                lines.extend(
                    s[3..s.len() - 2]
                        .lines()
                        .rev()
                        .map(|l| l.trim().trim_start_matches('*').trim()),
                );
                before = rest;
            }
            _ => break,
        }
    }
    lines.reverse();
    lines
}

fn method<'a>(body: &'a [Token<'a>], name: &str) -> Option<&'a [Token<'a>]> {
    let start = body
        .windows(2)
        .position(|pair| matches!(pair, [Word("fn"), Word(n)] if *n == name))?;
    body[start..].iter().find_map(|t| match t {
        Group('{', block) => Some(block.as_slice()),
        _ => None,
    })
}

pub fn parse_source(file: &Path, mut source: &str) -> Vec<TestMetadata> {
    let original = source;
    let items = tokens(&mut source, None);
    let mut metadata = Vec::new();
    parse_items(file, original, &items, &mut metadata);
    metadata
}

fn parse_items(file: &Path, original: &str, items: &[Token<'_>], metadata: &mut Vec<TestMetadata>) {
    for i in 0..items.len() {
        let mut item = &items[i..];
        if let [Word("mod"), Word(_), Group('{', nested), ..] = item {
            parse_items(file, original, nested, metadata);
            continue;
        }
        let [Word(start @ "impl"), rest @ ..] = item else {
            continue;
        };
        item = rest;
        // Also accept an explicit module path to the RuntimeTest trait.
        while let [Word(_), Word("::"), rest @ ..] = item {
            item = rest;
        }
        let [Word("RuntimeTest"), Word("for"), Word(name), Group('{', body), ..] = item else {
            continue;
        };
        // Impl fields take precedence. Only the declaration of this exact
        // type in the same module may supply missing fields.
        let mut lines = docs(&items[..i]);
        if let Some(j) = items
            .windows(2)
            .position(|pair| matches!(pair, [Word("struct"), Word(n)] if n == name))
        {
            lines.extend(docs(&items[..j]));
        }
        let field = |key: &str| {
            lines
                .iter()
                .find_map(|line| line.strip_prefix(key).map(|s| s.trim().to_owned()))
        };
        let status = match field("Status:").as_deref() {
            _ if !method(body, "run").is_some_and(|b| flow(b, true) == Flow::Pass) => {
                Status::DeferredOnly
            }
            Some("Implemented") => Status::Implemented,
            Some("Placeholder") => Status::Placeholder,
            Some("Skipped") => Status::Skipped,
            _ => Status::Unknown,
        };
        let priority = if file.ends_with("regression_tests.rs") {
            "P0"
        } else {
            "P1"
        };
        let runtime_name = match method(body, "name") {
            Some([Word(literal)]) => literal
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(str::to_owned),
            _ => None,
        };
        let offset = start.as_ptr() as usize - original.as_ptr() as usize;
        metadata.push(TestMetadata {
            name: name.to_string(),
            runtime_name,
            category: field("Category:").unwrap_or_else(|| infer_category(name).to_owned()),
            priority: field("Priority:").unwrap_or_else(|| priority.to_owned()),
            status,
            description: lines
                .iter()
                .find(|s| {
                    !s.is_empty()
                        && ![
                            "Status:",
                            "Category:",
                            "Priority:",
                            "TODO:",
                            "QA Round:",
                            "Waiver-Owner:",
                            "Waiver-Expires:",
                        ]
                        .iter()
                        .any(|key| s.starts_with(key))
                })
                .map(|s| s.to_string()),
            placeholder_date: field("TODO:"),
            waiver_owner: field("Waiver-Owner:"),
            waiver_expiration: field("Waiver-Expires:"),
            file: file.to_owned(),
            line: original[..offset].bytes().filter(|&b| b == b'\n').count() + 1,
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Pass,
    Stops,
    Continues,
}

// Fold literal guards before walking branches. Leave predicates depending
// on the runtime environment unknown so both outcomes remain possible.
fn boolean(tokens: &[Token<'_>]) -> Option<bool> {
    for (op, decisive) in [("||", true), ("&&", false)] {
        if let Some(i) = tokens.iter().position(|t| matches!(t, Word(w) if *w == op)) {
            let left = boolean(&tokens[..i]);
            let right = boolean(&tokens[i + 1..]);
            return if left == Some(decisive) || right == Some(decisive) {
                Some(decisive)
            } else {
                left.and(right)
            };
        }
    }
    match tokens {
        [Word("true")] => Some(true),
        [Word("false")] => Some(false),
        [Group('(', inner)] => boolean(inner),
        [Word("!"), expr @ ..] => boolean(expr).map(|v| !v),
        _ => None,
    }
}

// Follow explicit returns and value-producing tails in the RuntimeTest idiom.
// Ignore patterns, arguments, local items, macros and discarded expressions.
// This is a source gate, not a proof of arbitrary Rust predicates: require a
// direct Pass path here and independently check the actual boot outcomes.
fn flow(mut body: &[Token<'_>], tail: bool) -> Flow {
    use Flow::*;
    while !body.is_empty() {
        let end = || {
            body.iter()
                .position(|t| matches!(t, Word(";")))
                .unwrap_or(body.len())
        };
        match body {
            [Word("TestResult"), Word("::"), Word("Pass")] if tail => return Pass,
            [Group('(', value)] if tail => return flow(value, true),
            [Word("return"), ..] => {
                return if flow(&body[1..end()], true) == Pass {
                    Pass
                } else {
                    Stops
                };
            }
            [Word("break" | "continue"), ..]
            | [Word("panic" | "unreachable" | "unimplemented" | "todo"), Word("!"), ..] => {
                return Stops
            }
            [Word("if" | "while" | "for" | "loop" | "match"), ..] => {
                let Some(i) = body.iter().position(|t| matches!(t, Group('{', _))) else {
                    return Continues;
                };
                let Group(_, block) = &body[i] else {
                    unreachable!()
                };
                let cond = &body[1..i];
                let rest = &body[i + 1..];
                let result = match body[0] {
                    Word("if") => {
                        let (otherwise, after) = match rest {
                            [Word("else"), Group('{', other), after @ ..] => {
                                (other.as_slice(), after)
                            }
                            [Word("else"), other @ ..] => (other, &[][..]),
                            _ => (&[][..], rest),
                        };
                        let yields = tail && after.is_empty();
                        let yes = flow(block, yields);
                        let no = flow(otherwise, yields);
                        body = after;
                        match boolean(cond) {
                            Some(false) => no,
                            Some(true) => yes,
                            _ if yes == Pass || no == Pass => Pass,
                            _ if yes == Stops && no == Stops => Stops,
                            _ => Continues,
                        }
                    }
                    Word("match") => {
                        body = rest;
                        let mut result = Stops;
                        let mut arms = block.as_slice();
                        while let Some(pos) = arms.iter().position(|t| matches!(t, Word("=>"))) {
                            let pattern = &arms[..pos];
                            let expr = &arms[pos + 1..];
                            // The comma after a braced match arm is optional.
                            let n = if matches!(expr.first(), Some(Group('{', _))) {
                                1
                            } else {
                                expr.iter()
                                    .position(|t| matches!(t, Word(",")))
                                    .unwrap_or(expr.len())
                            };
                            let (arm, next) = expr.split_at(n);
                            arms = match next {
                                [Word(","), rest @ ..] => rest,
                                _ => next,
                            };
                            let (pattern, guard) =
                                match pattern.iter().position(|t| matches!(t, Word("if"))) {
                                    Some(i) => (&pattern[..i], boolean(&pattern[i + 1..])),
                                    None => (pattern, Some(true)),
                                };
                            let literal = boolean(cond).zip(boolean(pattern));
                            if guard == Some(false) || literal.is_some_and(|(a, b)| a != b) {
                                continue;
                            }
                            match flow(arm, tail && rest.is_empty()) {
                                Pass => return Pass,
                                Continues => result = Continues,
                                Stops => (),
                            }
                            if guard == Some(true)
                                && (matches!(pattern, [Word("_")]) || literal.is_some())
                            {
                                break;
                            }
                        }
                        result
                    }
                    _ => {
                        let infinite = matches!(body[0], Word("loop"))
                            || (matches!(body[0], Word("while")) && boolean(cond) == Some(true));
                        body = rest;
                        if boolean(cond) != Some(false) && flow(block, false) == Pass {
                            Pass
                        } else if infinite && !block.iter().any(|t| matches!(t, Word("break"))) {
                            Stops
                        } else {
                            Continues
                        }
                    }
                };
                if result != Continues {
                    return result;
                }
            }
            [Word("unsafe"), Group('{', block), rest @ ..] | [Group('{', block), rest @ ..] => {
                let result = flow(block, tail && rest.is_empty());
                if result != Continues {
                    return result;
                }
                body = rest;
            }
            [Word("'"), Word(_), Word(":"), rest @ ..] => body = rest,
            [Word("fn"), ..] => {
                let Some(i) = body.iter().position(|t| matches!(t, Group('{', _))) else {
                    return Continues;
                };
                body = &body[i + 1..];
            }
            _ => body = body.get(end() + 1..).unwrap_or_default(),
        }
    }
    Continues
}

pub fn parse_date(date_str: &str) -> Option<u64> {
    // Parse without allocating a temporary Vec and reject impossible
    // calendar dates before converting to seconds.  Build metadata is input
    // to generated test ordering, so wrapped/ambiguous timestamps must fail
    // closed rather than silently changing the registry order.
    let mut parts = date_str.split('-');
    let year: u64 = parts.next()?.parse().ok()?;
    let month: u64 = parts.next()?.parse().ok()?;
    let day: u64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }

    if year < 1970 || !(1..=12).contains(&month) {
        return None;
    }

    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let month_days = [
        31u64,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if day == 0 || day > month_days[(month - 1) as usize] {
        return None;
    }

    let years = year.checked_sub(1970)?;
    let leap_days = ((year - 1) / 4 - 1969 / 4)
        .checked_sub((year - 1) / 100 - 1969 / 100)?
        .checked_add((year - 1) / 400 - 1969 / 400)?;
    let prior_month_days = month_days[..(month - 1) as usize]
        .iter()
        .try_fold(0u64, |sum, days| sum.checked_add(*days))?;
    let days_since_epoch = years
        .checked_mul(365)?
        .checked_add(leap_days)?
        .checked_add(prior_month_days)?
        .checked_add(day - 1)?;
    days_since_epoch.checked_mul(24 * 60 * 60)
}

fn infer_category(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.contains("heap")
        || lower.contains("tlb")
        || lower.contains("cow")
        || lower.contains("memory")
    {
        "Memory"
    } else if lower.contains("futex") || lower.contains("pipe") || lower.contains("signal") {
        "Ipc"
    } else if lower.contains("sched") || lower.contains("cpu") || lower.contains("starvation") {
        "Scheduler"
    } else if lower.contains("vfs") || lower.contains("ramfs") || lower.contains("mount") {
        "Vfs"
    } else if lower.contains("net") || lower.contains("tcp") || lower.contains("arp") {
        "Network"
    } else if lower.contains("security") || lower.contains("seccomp") || lower.contains("audit") {
        "Security"
    } else if lower.contains("smp") || lower.contains("ipi") {
        "Smp"
    } else if lower.contains("namespace") || lower.contains("ns") {
        "Namespaces"
    } else if lower.contains("context") || lower.contains("tls") || lower.contains("fpu") {
        "Architecture"
    } else {
        "Regression"
    }
}

pub fn placeholder_problem(meta: &TestMetadata, now: u64) -> Option<String> {
    match meta.status {
        Status::Implemented | Status::Skipped => return None,
        Status::Unknown => return Some("missing or invalid Status: tag".into()),
        Status::DeferredOnly => return Some("run() has no reachable TestResult::Pass".into()),
        Status::Placeholder => (),
    }
    let Some(date) = &meta.placeholder_date else {
        return Some("missing TODO date".into());
    };
    let Some(created) = parse_date(date) else {
        return Some(format!("invalid TODO date {date:?}"));
    };
    const EIGHT_WEEKS: u64 = 8 * 7 * 24 * 60 * 60;
    if now <= created.saturating_add(EIGHT_WEEKS) {
        return None;
    }
    if meta.waiver_owner.as_ref().is_some_and(|s| !s.is_empty())
        && meta
            .waiver_expiration
            .as_deref()
            .and_then(parse_date)
            .is_some_and(|expiration| now <= expiration)
    {
        return None;
    }
    Some(format!("created {date}, >8 weeks old"))
}
