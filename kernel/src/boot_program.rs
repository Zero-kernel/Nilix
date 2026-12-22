//! Select PID 1 independently of diagnostic capabilities.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BootProgram<'a> {
    Init(&'a str),
    EmbeddedTest,
    Idle,
}

impl<'a> BootProgram<'a> {
    pub(super) fn select(
        configured: Option<&'a str>,
        initramfs_loaded: bool,
        debug_enabled: bool,
        mut exists: impl FnMut(&str) -> bool,
    ) -> Self {
        if let Some(path) = configured {
            return Self::Init(path);
        }
        if initramfs_loaded {
            for path in ["/init", "/sbin/nilix-init"] {
                if exists(path) {
                    return Self::Init(path);
                }
            }
        }
        if debug_enabled {
            Self::EmbeddedTest
        } else {
            Self::Idle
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
                let selected = super::BootProgram::select(Some(path), initramfs, debug, |_| {
                    panic!("explicit init must not search for a fallback")
                });
                assert_eq!(selected, Init(path));
            }
        }
    }

    #[test]
    fn secure_uses_initramfs_in_priority_order() {
        assert_eq!(
            super::BootProgram::select(None, true, false, |_| true),
            Init("/init")
        );
        assert_eq!(
            super::BootProgram::select(None, true, false, |path| path == "/sbin/nilix-init"),
            Init("/sbin/nilix-init")
        );
    }

    #[test]
    fn embedded_test_requires_debug_and_no_init() {
        for debug in [false, true] {
            let expected = if debug { EmbeddedTest } else { Idle };
            assert_eq!(
                super::BootProgram::select(None, true, debug, |_| false),
                expected
            );
            assert_eq!(
                super::BootProgram::select(None, false, debug, |_| panic!("no initramfs")),
                expected
            );
        }
    }
}
