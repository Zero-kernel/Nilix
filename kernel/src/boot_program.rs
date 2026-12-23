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

#[cfg(test)]
mod tests {
    use super::BootProgram::*;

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
}
