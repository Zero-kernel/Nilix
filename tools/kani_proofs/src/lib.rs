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

    /// The errors that the extracted code names, with the kernel's values.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SyscallError {
        ENOENT = -2,
        E2BIG = -7,
        EACCES = -13,
        EINVAL = -22,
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

    /// The call stack of the verifier, for a program inside one call.
    struct VerifierState {
        frames: Frames,
        acquired_refs: u32,
    }

    struct Frames([CallFrame; 2]);

    impl core::ops::Deref for Frames {
        type Target = [CallFrame];
        fn deref(&self) -> &[CallFrame] {
            &self.0
        }
    }

    impl core::ops::DerefMut for Frames {
        fn deref_mut(&mut self) -> &mut [CallFrame] {
            &mut self.0
        }
    }

    impl<'a> IntoIterator for &'a mut Frames {
        type Item = &'a mut CallFrame;
        type IntoIter = core::slice::IterMut<'a, CallFrame>;
        fn into_iter(self) -> Self::IntoIter {
            self.0.iter_mut()
        }
    }

    /// The one access of a load or store. A load returns any value.
    #[derive(Default)]
    struct Memory(Option<Access>);

    #[derive(Clone, Copy)]
    struct Access {
        start: u64,
        size: u64,
        write: bool,
    }

    impl Memory {
        fn record<T>(&mut self, start: usize, write: bool) {
            assert!(self.0.is_none(), "more than one access");
            self.0 = Some(Access {
                start: start as u64,
                size: size_of::<T>() as u64,
                write,
            });
        }

        // `unsafe` only so that the extracted `unsafe` blocks stay as they are.
        unsafe fn read<T: kani::Arbitrary>(&mut self, from: *const T) -> T {
            self.record::<T>(from as usize, false);
            kani::any()
        }

        unsafe fn write<T>(&mut self, to: *mut T, _value: T) {
            self.record::<T>(to as usize, true);
        }
    }

    fn verify_log_write(_log: &mut (), _msg: &str) {}

    include!(concat!(env!("OUT_DIR"), "/ebpf.rs"));

    /// The verifier's conditional jump, and as much of its state as that uses.
    mod jump {
        use super::*;

        /// R0 and R1 only. The code treats all registers alike, and each
        /// further one costs a lot of time.
        #[derive(Clone, Copy)]
        pub struct CallFrame {
            pub pc: usize,
            pub regs: [RegState; 2],
        }

        /// The caller's frame and the current one.
        pub struct VerifierState {
            pub frames: [CallFrame; 2],
            pub acquired_refs: u32,
        }

        impl VerifierState {
            /// In the kernel this can run out of memory, which refuses the
            /// program.
            fn try_clone(&self) -> Result<Self, SyscallError> {
                Ok(Self { ..*self })
            }
        }

        include!(concat!(env!("OUT_DIR"), "/ebpf_jump.rs"));
    }

    /// The verifier's checks of a helper call, and the helpers themselves.
    mod call;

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
