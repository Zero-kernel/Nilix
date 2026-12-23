//! Kani proofs over unmodified Nilix production source. See README.md.
#![cfg_attr(kani, feature(allocator_api))]
#![allow(dead_code, unused_imports, unused_macros)]

#[cfg(kani)]
mod model;

/// `kernel/cap/lib.rs` and `kernel/cap/types.rs`, included by build.rs.
#[cfg(kani)]
#[allow(clippy::all)]
mod cap {
    use crate::model::mm;

    macro_rules! klog_always {
        ($($arg:tt)*) => {};
    }

    include!(concat!(env!("OUT_DIR"), "/cap.rs"));

    // A child module, so the rules can state facts about private table state.
    mod proofs;
}

/// Arithmetic of `kernel/kernel_core/ebpf.rs`, extracted by build.rs.
#[cfg(kani)]
#[allow(clippy::all)]
mod ebpf {
    use crate::model::agreed;

    /// The errors that the extracted code names.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SyscallError {
        EACCES,
        EINVAL,
    }

    /// The current frame of a `VerifierState`, which is all that ALU uses.
    struct Registers(CallFrame);

    impl Registers {
        fn cur(&self) -> &CallFrame {
            &self.0
        }
        fn cur_mut(&mut self) -> &mut CallFrame {
            &mut self.0
        }
    }

    fn verify_log_write(_log: &mut (), _msg: &str) {}

    include!(concat!(env!("OUT_DIR"), "/ebpf.rs"));

    mod proofs;
}

/// The filter language of `kernel/seccomp/types.rs`, extracted by build.rs.
#[cfg(kani)]
#[allow(clippy::all)]
mod seccomp {
    use crate::model::arith;
    use core::mem::size_of;

    include!(concat!(env!("OUT_DIR"), "/seccomp.rs"));

    mod proofs;
}
