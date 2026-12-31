//! Select PID 1 independently of diagnostic capabilities.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootProgram<'a> {
    Init(&'a str),
    EmbeddedTest,
    Idle,
}

impl<'a> BootProgram<'a> {
    pub(super) fn select<E>(
        configured: Option<&'a str>,
        initramfs_loaded: bool,
        debug_enabled: bool,
        mut exists: impl FnMut(&str) -> Result<bool, E>,
    ) -> Result<Self, E> {
        if let Some(path) = configured {
            return Ok(Self::Init(path));
        }
        if initramfs_loaded {
            for path in ["/init", "/sbin/nilix-init"] {
                if exists(path)? {
                    return Ok(Self::Init(path));
                }
            }
        }
        if debug_enabled {
            Ok(Self::EmbeddedTest)
        } else {
            Ok(Self::Idle)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InitFailureAction {
    /// Secure profile: redact paths/arguments and halt boot.
    PanicRedacted,
    /// Explicit `init=` failed in a non-Secure profile: fail closed instead of
    /// silently falling back to an unauthenticated Ring-0 shell.
    PanicVerbose,
    /// No explicit `init=` was requested; keep booting with idle/debug policy.
    Continue,
}

/// Decide how boot should respond when loading or discovering PID 1 fails.
pub(super) const fn init_failure_action(
    debug_enabled: bool,
    explicit_init_configured: bool,
) -> InitFailureAction {
    if !debug_enabled {
        InitFailureAction::PanicRedacted
    } else if explicit_init_configured {
        InitFailureAction::PanicVerbose
    } else {
        InitFailureAction::Continue
    }
}

/// Decide whether the unauthenticated Ring-0 serial debug shell may run on the
/// BSP console. Requires BOTH a profile with debug interfaces enabled AND an
/// explicit operator opt-in (`debug_shell=1` / `ring0_shell=1` cmdline or the
/// `debug_shell` cargo feature), and never competes with Ring-3 PID 1 or
/// `busybox_gate`.
pub(super) const fn should_start_ring0_debug_shell(
    debug_enabled: bool,
    debug_shell_opt_in: bool,
    busybox_gate: bool,
    ring3_init_active: bool,
) -> bool {
    debug_enabled && debug_shell_opt_in && !busybox_gate && !ring3_init_active
}

#[cfg(test)]
mod tests {
    use super::BootProgram::*;
    use super::{init_failure_action, should_start_ring0_debug_shell, InitFailureAction};

    #[test]
    fn explicit_init_wins_in_every_profile() {
        for debug in [false, true] {
            for initramfs in [false, true] {
                let path = "/mnt/sbin/nilix-init";
                let selected =
                    super::BootProgram::select::<()>(Some(path), initramfs, debug, |_| {
                        panic!("explicit init must not search for a fallback")
                    });
                assert_eq!(selected, Ok(Init(path)));
            }
        }
    }

    #[test]
    fn secure_uses_initramfs_in_priority_order() {
        assert_eq!(
            super::BootProgram::select::<()>(None, true, false, |_| Ok(true)),
            Ok(Init("/init"))
        );
        assert_eq!(
            super::BootProgram::select::<()>(None, true, false, |path| Ok(
                path == "/sbin/nilix-init"
            )),
            Ok(Init("/sbin/nilix-init"))
        );
        // Non-NotFound VFS probe errors must propagate instead of silently
        // skipping a higher-priority init or falling back to Idle/EmbeddedTest.
        assert_eq!(
            super::BootProgram::select(None, true, false, |path| {
                if path == "/init" {
                    Err("io")
                } else {
                    Ok(true)
                }
            }),
            Err("io")
        );
        assert_eq!(
            super::BootProgram::select(None, true, true, |_| Err("nomem")),
            Err("nomem")
        );
    }

    #[test]
    fn embedded_test_requires_debug_and_no_init() {
        for debug in [false, true] {
            let expected = if debug { EmbeddedTest } else { Idle };
            assert_eq!(
                super::BootProgram::select::<()>(None, true, debug, |_| Ok(false)),
                Ok(expected)
            );
            assert_eq!(
                super::BootProgram::select::<()>(None, false, debug, |_| panic!("no initramfs")),
                Ok(expected)
            );
        }
    }

    #[test]
    fn explicit_init_failure_halts_in_every_profile() {
        assert_eq!(
            init_failure_action(false, true),
            InitFailureAction::PanicRedacted
        );
        assert_eq!(
            init_failure_action(false, false),
            InitFailureAction::PanicRedacted
        );
        assert_eq!(
            init_failure_action(true, true),
            InitFailureAction::PanicVerbose
        );
        assert_eq!(
            init_failure_action(true, false),
            InitFailureAction::Continue
        );
    }

    #[test]
    fn ring0_debug_shell_requires_explicit_opt_in() {
        // Default Balanced profile without opt-in must NOT launch Ring-0 shell.
        assert!(!should_start_ring0_debug_shell(true, false, false, false));
        // Secure profile never launches Ring-0 shell even if opted in.
        assert!(!should_start_ring0_debug_shell(false, true, false, false));
        // Active Ring-3 init or busybox_gate suppresses Ring-0 shell.
        assert!(!should_start_ring0_debug_shell(true, true, true, false));
        assert!(!should_start_ring0_debug_shell(true, true, false, true));
        // Only debug-enabled + explicit opt-in + no Ring-3 init enables it.
        assert!(should_start_ring0_debug_shell(true, true, false, false));
    }
}
