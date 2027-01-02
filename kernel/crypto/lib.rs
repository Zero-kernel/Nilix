//! Shared cryptographic primitives for Zero-OS kernel.
//!
//! Consolidates duplicate SHA-256 implementations from the audit
//! and livepatch subsystems into a single canonical FIPS 180-4 implementation.
//! This eliminates maintenance drift risk and ensures both subsystems use the
//! same KAT-validated code path.

#![no_std]

#[cfg(all(feature = "test_fault_hooks", target_os = "none"))]
compile_error!("crypto: feature `test_fault_hooks` must never be enabled on bare metal");

/// Canonical fail-closed FIPS state and non-FIPS admission gate shared by
/// `crypto`, `security`, `livepatch`, `audit`, `lsm`, and `compliance` without
/// introducing cyclic crate dependencies.
///
/// The backing `AtomicU8` is kept strictly private inside this module and every
/// production transition is routed through [`set_fips_state`], which masks local
/// IRQs on bare metal, closes and drains the non-FIPS operation gate, and
/// publishes the resulting state atomically in a single CAS.
pub mod fips {
    use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    /// FIPS mode states.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub enum FipsState {
        /// FIPS mode not enabled.
        Disabled = 0,
        /// FIPS mode enabled (sticky until reboot).
        Enabled = 1,
        /// FIPS mode enable failed (e.g., self-test failure) or state corrupted.
        Failed = 2,
    }

    const DEFAULT_MAX_GATE_SPINS: u64 = 10_000_000;
    const GATE_CLOSED: usize = 1usize << (usize::BITS - 1);
    const GATE_ACTIVE_MASK: usize = GATE_CLOSED - 1;

    /// Execute `f` with local hardware interrupts masked on bare metal so an
    /// IRQ handler on the transitioning CPU cannot preempt `set_fips_state`
    /// between closing `GATE_CLOSED` and publishing `mode`.
    #[inline]
    fn with_fips_irqs_disabled<R>(f: impl FnOnce() -> R) -> R {
        #[cfg(all(target_os = "none", target_arch = "x86_64"))]
        {
            let rflags: u64;
            // SAFETY: Reading RFLAGS and masking/restoring IF is valid in ring 0.
            unsafe {
                core::arch::asm!(
                    "pushfq",
                    "pop {}",
                    out(reg) rflags,
                    options(preserves_flags),
                );
                if (rflags & (1 << 9)) != 0 {
                    core::arch::asm!("cli", options(nostack, preserves_flags));
                }
            }
            let res = f();
            if (rflags & (1 << 9)) != 0 {
                // SAFETY: Restores the prior IF=1 interrupt state.
                unsafe {
                    core::arch::asm!("sti", options(nostack, preserves_flags));
                }
            }
            res
        }
        #[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
        {
            f()
        }
    }

    /// RAII guard holding an active non-FIPS operation slot on `GLOBAL_FIPS`.
    pub struct NonFipsOperationGuard {
        gate: *const AtomicUsize,
    }

    impl Drop for NonFipsOperationGuard {
        fn drop(&mut self) {
            // SAFETY: `gate` always points to `&'static GLOBAL_FIPS.gate`.
            let previous = unsafe { (*self.gate).fetch_sub(1, Ordering::Release) };
            debug_assert!(
                previous & GATE_ACTIVE_MASK != 0,
                "non-FIPS operation counter underflow"
            );
        }
    }

    #[cfg(any(test, feature = "test_fault_hooks"))]
    struct LocalNonFipsGuard<'a> {
        gate: &'a AtomicUsize,
    }

    #[cfg(any(test, feature = "test_fault_hooks"))]
    impl Drop for LocalNonFipsGuard<'_> {
        fn drop(&mut self) {
            let previous = self.gate.fetch_sub(1, Ordering::Release);
            debug_assert!(
                previous & GATE_ACTIVE_MASK != 0,
                "local non-FIPS operation counter underflow"
            );
        }
    }

    struct FipsGateState {
        mode: AtomicU8,
        gate: AtomicUsize,
    }

    impl FipsGateState {
        const fn new() -> Self {
            Self {
                mode: AtomicU8::new(FipsState::Disabled as u8),
                gate: AtomicUsize::new(0),
            }
        }

        #[inline]
        fn state(&self) -> FipsState {
            match self.mode.load(Ordering::Acquire) {
                0 => FipsState::Disabled,
                1 => FipsState::Enabled,
                2 => FipsState::Failed,
                _ => FipsState::Failed,
            }
        }

        fn begin_non_fips_operation(&'static self) -> Result<NonFipsOperationGuard, FipsState> {
            const MAX_TRANSITION_SPINS: u64 = 10_000_000;

            let state = self.state();
            if state != FipsState::Disabled {
                return Err(state);
            }

            let mut gate = self.gate.load(Ordering::Acquire);
            loop {
                if gate & GATE_CLOSED != 0 {
                    let mut spins = 0u64;
                    loop {
                        let current = self.state();
                        if current != FipsState::Disabled {
                            return Err(current);
                        }
                        spins = spins.saturating_add(1);
                        if spins >= MAX_TRANSITION_SPINS {
                            return Err(FipsState::Failed);
                        }
                        core::hint::spin_loop();
                    }
                }
                if gate & GATE_ACTIVE_MASK == GATE_ACTIVE_MASK {
                    return Err(FipsState::Failed);
                }
                match self.gate.compare_exchange_weak(
                    gate,
                    gate + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(observed) => gate = observed,
                }
            }

            Ok(NonFipsOperationGuard {
                gate: &self.gate as *const AtomicUsize,
            })
        }

        #[cfg(any(test, feature = "test_fault_hooks"))]
        fn begin_non_fips_operation_local(&self) -> Result<LocalNonFipsGuard<'_>, FipsState> {
            let state = self.state();
            if state != FipsState::Disabled {
                return Err(state);
            }
            let mut gate = self.gate.load(Ordering::Acquire);
            loop {
                if gate & GATE_CLOSED != 0 || gate & GATE_ACTIVE_MASK == GATE_ACTIVE_MASK {
                    return Err(FipsState::Failed);
                }
                match self.gate.compare_exchange_weak(
                    gate,
                    gate + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(observed) => gate = observed,
                }
            }
            Ok(LocalNonFipsGuard { gate: &self.gate })
        }

        fn set_state(&self, state: FipsState, max_gate_spins: u64) -> FipsState {
            let desired = state as u8;
            if desired == FipsState::Disabled as u8 {
                return self.state();
            }
            with_fips_irqs_disabled(|| {
                let mut gate = self.gate.load(Ordering::Acquire);
                loop {
                    let current = self.state();
                    if current != FipsState::Disabled {
                        return current;
                    }
                    if gate & GATE_CLOSED != 0 {
                        let mut spins = 0u64;
                        while self.state() == FipsState::Disabled {
                            spins = spins.saturating_add(1);
                            if spins >= max_gate_spins {
                                let _ = self.mode.compare_exchange(
                                    FipsState::Disabled as u8,
                                    FipsState::Failed as u8,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                );
                                return self.state();
                            }
                            core::hint::spin_loop();
                        }
                        return self.state();
                    }
                    match self.gate.compare_exchange_weak(
                        gate,
                        gate | GATE_CLOSED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(observed) => gate = observed,
                    }
                }

                let mut spins = 0u64;
                let mut target = desired;
                while self.gate.load(Ordering::Acquire) & GATE_ACTIVE_MASK != 0 {
                    spins = spins.saturating_add(1);
                    if spins >= max_gate_spins {
                        target = FipsState::Failed as u8;
                        break;
                    }
                    core::hint::spin_loop();
                }

                let _ = self.mode.compare_exchange(
                    FipsState::Disabled as u8,
                    target,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                self.state()
            })
        }
    }

    static GLOBAL_FIPS: FipsGateState = FipsGateState::new();

    #[cfg(any(test, feature = "test_fault_hooks"))]
    static TEST_MAX_GATE_SPINS: AtomicUsize = AtomicUsize::new(DEFAULT_MAX_GATE_SPINS as usize);

    /// Get the current canonical FIPS state (fail-closed on corruption).
    #[inline]
    pub fn fips_state() -> FipsState {
        GLOBAL_FIPS.state()
    }

    /// Enter a non-FIPS-approved primitive only while FIPS is stably `Disabled`.
    #[inline]
    pub fn begin_non_fips_operation() -> Result<NonFipsOperationGuard, FipsState> {
        GLOBAL_FIPS.begin_non_fips_operation()
    }

    /// Transition the canonical global FIPS state through the non-FIPS
    /// admission gate and return the state actually published.
    #[inline]
    pub fn set_fips_state(state: FipsState) -> FipsState {
        #[cfg(any(test, feature = "test_fault_hooks"))]
        let max_spins = TEST_MAX_GATE_SPINS.load(Ordering::Acquire) as u64;
        #[cfg(not(any(test, feature = "test_fault_hooks")))]
        let max_spins = DEFAULT_MAX_GATE_SPINS;

        GLOBAL_FIPS.set_state(state, max_spins)
    }

    /// Returns `true` when FIPS is in the fail-closed `Failed` (or corrupted) state.
    #[inline]
    pub fn is_fips_failed() -> bool {
        fips_state() == FipsState::Failed
    }

    /// Returns `true` when SHA-256 is permitted by the active FIPS policy.
    #[inline]
    pub fn is_sha256_permitted() -> bool {
        !is_fips_failed()
    }

    /// Returns `true` when HMAC-SHA256 is permitted by the active FIPS policy.
    #[inline]
    pub fn is_hmac_sha256_permitted() -> bool {
        !is_fips_failed()
    }

    /// Returns `true` when ECDSA P-256 is permitted by the active FIPS policy.
    #[inline]
    pub fn is_ecdsa_p256_permitted() -> bool {
        !is_fips_failed()
    }

    /// Hosted test-only RAII guard holding an active non-FIPS operation slot.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub struct TestNonFipsGuard {
        _inner: NonFipsOperationGuard,
    }

    /// Hosted test-only helper to acquire a `NonFipsOperationGuard` on the global
    /// FIPS gate so `compliance` tests can deterministically trigger drain timeout.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn acquire_non_fips_guard_for_test() -> Result<TestNonFipsGuard, FipsState> {
        begin_non_fips_operation().map(|inner| TestNonFipsGuard { _inner: inner })
    }

    /// Hosted test-only helper to configure the bounded drain spin limit.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn set_gate_spin_limit_for_test(limit: u64) {
        let clamped = usize::try_from(limit).unwrap_or(usize::MAX).max(1);
        TEST_MAX_GATE_SPINS.store(clamped, Ordering::Release);
    }

    /// Hosted test-only setter allowing regression tests to force `Failed`
    /// or restore `Disabled`.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn set_fips_state_for_test(raw: u8) {
        GLOBAL_FIPS.mode.store(raw, Ordering::Release);
    }

    /// Hosted test-only reset restoring `Disabled`, gate, and spin limit between tests.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn reset_fips_state_for_test() {
        GLOBAL_FIPS
            .mode
            .store(FipsState::Disabled as u8, Ordering::Release);
        GLOBAL_FIPS.gate.store(0, Ordering::Release);
        TEST_MAX_GATE_SPINS.store(DEFAULT_MAX_GATE_SPINS as usize, Ordering::Release);
    }

    /// Hosted test-only self-test verifying bounded drain timeout returns `Failed`.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn assert_non_fips_guard_drain_timeout_returns_failed() {
        let local = FipsGateState::new();
        let guard = local
            .begin_non_fips_operation_local()
            .expect("fresh FipsGateState must admit non-FIPS operation");
        let resulting = local.set_state(FipsState::Enabled, 64);
        assert_eq!(
            resulting,
            FipsState::Failed,
            "holding NonFipsOperationGuard past spin limit must return FipsState::Failed"
        );
        assert_eq!(local.state(), FipsState::Failed);
        assert_eq!(local.set_state(FipsState::Enabled, 64), FipsState::Failed);
        drop(guard);
    }
}

/// SHA-256 (FIPS 180-4) implementation for no_std kernel environment.
pub mod sha256 {
    /// SHA-256 round constants (FIPS 180-4, Section 4.2.2), 16-byte aligned for SHA-NI.
    #[repr(C, align(16))]
    struct AlignedK([u32; 64]);

    static K_ALIGNED: AlignedK = AlignedK([
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ]);

    const K: [u32; 64] = K_ALIGNED.0;

    #[cfg(target_arch = "x86_64")]
    mod sha_ni {
        use super::K_ALIGNED;
        use core::sync::atomic::{AtomicU8, Ordering};

        /// Bare-metal SHA-NI intersection state (hosted builds lazily cache once):
        /// - `0`: uninitialized (scalar fallback until all online CPUs are verified)
        /// - `1`: scalar-only (sticky: at least one verified CPU lacked SHA-NI/SSSE3/SSE4.1)
        /// - `2`: enabled (BSP and every admitted AP verified uniform support)
        static SHA_NI_STATE: AtomicU8 = AtomicU8::new(0);
        #[cfg(target_os = "none")]
        static SHA_NI_CPU_SEEN: core::sync::atomic::AtomicBool =
            core::sync::atomic::AtomicBool::new(false);

        #[cfg(any(test, feature = "test_fault_hooks"))]
        static FAULT_FLIP_COMPRESS_BLOCKS: core::sync::atomic::AtomicBool =
            core::sync::atomic::AtomicBool::new(false);
        #[cfg(any(test, feature = "test_fault_hooks"))]
        static FAULT_FLIP_HMAC_ASM: core::sync::atomic::AtomicBool =
            core::sync::atomic::AtomicBool::new(false);

        #[cfg(any(test, feature = "test_fault_hooks"))]
        pub(super) fn set_compress_fault_for_test(enabled: bool) {
            FAULT_FLIP_COMPRESS_BLOCKS.store(enabled, Ordering::Release);
        }

        #[cfg(any(test, feature = "test_fault_hooks"))]
        pub(super) fn set_hmac_fault_for_test(enabled: bool) {
            FAULT_FLIP_HMAC_ASM.store(enabled, Ordering::Release);
        }

        #[repr(C, align(16))]
        struct AlignedBytes16([u8; 16]);

        #[repr(C, align(16))]
        struct AlignedOuterTail([u32; 8]);

        /// `pshufb` mask converting 4 big-endian `u32` words to little-endian dwords (and back).
        static BSWAP_32_MASK: AlignedBytes16 =
            AlignedBytes16([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);

        /// Outer HMAC-SHA256 second half of the 64-byte block:
        /// `[0x8000_0000, 0, 0, 0, 0, 0, 0, (64 + 32) * 8]`.
        static OUTER_HMAC_TAIL: AlignedOuterTail =
            AlignedOuterTail([0x8000_0000, 0, 0, 0, 0, 0, 0, (64 + 32) * 8]);

        #[inline]
        fn cpuid_query(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
            // SAFETY: CPUID is supported on all x86-64 CPUs. Using the core
            // intrinsic lets LLVM manage RBX reservation without risking
            // `out(reg)` aliasing RBX across push/pop.
            let res = unsafe { core::arch::x86_64::__cpuid_count(leaf, subleaf) };
            (res.eax, res.ebx, res.ecx, res.edx)
        }

        #[inline]
        fn detect_current_cpu() -> bool {
            let (max_leaf, _, _, _) = cpuid_query(0, 0);
            let (_, _, ecx1, edx1) = cpuid_query(1, 0);
            // Require FXSR (EDX[24]), SSE2 (EDX[26]), SSSE3 (ECX[9]), SSE4.1 (ECX[19]).
            let sse_ok = (edx1 & (1 << 24)) != 0
                && (edx1 & (1 << 26)) != 0
                && (ecx1 & (1 << 9)) != 0
                && (ecx1 & (1 << 19)) != 0;
            let sha_ok = if max_leaf >= 7 {
                let (_, ebx7, _, _) = cpuid_query(7, 0);
                (ebx7 & (1 << 29)) != 0
            } else {
                false
            };
            if !(sse_ok && sha_ok) {
                return false;
            }
            // On bare metal, verify boot-permanent CR0.EM == 0 and CR4.OSFXSR == 1
            // once per CPU before publishing SHA-NI availability so the hot path
            // never needs redundant CR4 reads inside AUDIT_RING.lock().
            #[cfg(target_os = "none")]
            {
                let cr0: u64;
                let cr4: u64;
                unsafe {
                    core::arch::asm!(
                        "mov {}, cr0",
                        out(reg) cr0,
                        options(nomem, nostack, preserves_flags),
                    );
                    core::arch::asm!(
                        "mov {}, cr4",
                        out(reg) cr4,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                if (cr0 & (1 << 2)) != 0 || (cr4 & (1 << 9)) == 0 {
                    return false;
                }
            }
            true
        }

        /// Record the executing CPU's SHA-NI capability into the SMP feature
        /// intersection. Any CPU lacking FXSR+SSE2+SSSE3+SSE4.1+SHA-NI
        /// permanently pins the kernel to scalar SHA-256 (`1`).
        pub(super) fn record_current_cpu() -> bool {
            let ok = detect_current_cpu();
            #[cfg(target_os = "none")]
            SHA_NI_CPU_SEEN.store(true, Ordering::SeqCst);
            if !ok {
                SHA_NI_STATE.store(1, Ordering::SeqCst);
            }
            ok
        }

        /// Execute `f` with hardware interrupts masked on bare metal, restoring
        /// the previous `RFLAGS.IF` state on exit.
        #[inline]
        fn with_irqs_disabled_hw<R>(f: impl FnOnce() -> R) -> R {
            #[cfg(target_os = "none")]
            {
                let rflags: u64;
                // SAFETY: Save RFLAGS and disable IRQs if currently enabled.
                unsafe {
                    core::arch::asm!(
                        "pushfq",
                        "pop {}",
                        out(reg) rflags,
                        options(preserves_flags),
                    );
                    if (rflags & (1 << 9)) != 0 {
                        core::arch::asm!("cli", options(nostack, preserves_flags));
                    }
                }
                let res = f();
                if (rflags & (1 << 9)) != 0 {
                    // SAFETY: Restores prior IF=1 state.
                    unsafe {
                        core::arch::asm!("sti", options(nostack, preserves_flags));
                    }
                }
                res
            }
            #[cfg(not(target_os = "none"))]
            {
                f()
            }
        }

        /// Self-test both hardware SHA-NI assembly paths (`try_compress_blocks_hw`
        /// and `hmac_from_midstates_padded_asm_into`) against NIST FIPS 180-4 /
        /// NIST CSRC known-answer vectors BEFORE publishing `SHA_NI_STATE = 2`.
        ///
        /// Returns `true` only if every vector executed on hardware and matched
        /// bit-for-bit.
        pub(super) fn self_test_hw() -> bool {
            // NIST FIPS 180-4: SHA-256("a" x 1,000,000)
            const EXPECT_1M_A: [u8; 32] = [
                0xcd, 0xc7, 0x6e, 0x5c, 0x99, 0x14, 0xfb, 0x92, 0x81, 0xa1, 0xc7, 0xe2, 0x84, 0xd7,
                0x3e, 0x67, 0xf1, 0x80, 0x9a, 0x48, 0xa4, 0x97, 0x20, 0x0e, 0x04, 0x6d, 0x39, 0xcc,
                0xc7, 0x11, 0x2c, 0xd0,
            ];
            // NIST CSRC HMAC-SHA256 vectors (keylen = 64, 32, 100)
            const EXPECT_HMAC_64: [u8; 32] = [
                0x8b, 0xb9, 0xa1, 0xdb, 0x98, 0x06, 0xf2, 0x0d, 0xf7, 0xf7, 0x7b, 0x82, 0x13, 0x8c,
                0x79, 0x14, 0xd1, 0x74, 0xd5, 0x9e, 0x13, 0xdc, 0x4d, 0x01, 0x69, 0xc9, 0x05, 0x7b,
                0x13, 0x3e, 0x1d, 0x62,
            ];
            const EXPECT_HMAC_32: [u8; 32] = [
                0xa2, 0x8c, 0xf4, 0x31, 0x30, 0xee, 0x69, 0x6a, 0x98, 0xf1, 0x4a, 0x37, 0x67, 0x8b,
                0x56, 0xbc, 0xfc, 0xbd, 0xd9, 0xe5, 0xcf, 0x69, 0x71, 0x7f, 0xec, 0xf5, 0x48, 0x0f,
                0x0e, 0xbd, 0xf7, 0x90,
            ];
            const EXPECT_HMAC_100: [u8; 32] = [
                0xbd, 0xcc, 0xb6, 0xc7, 0x2d, 0xde, 0xad, 0xb5, 0x00, 0xae, 0x76, 0x83, 0x86, 0xcb,
                0x38, 0xcc, 0x41, 0xc6, 0x3d, 0xbb, 0x08, 0x78, 0xdd, 0xb9, 0xc7, 0xa3, 0x8a, 0x43,
                0x1b, 0x78, 0x37, 0x8d,
            ];

            // Static 4 KiB 'a' chunk avoids placing 4 KiB on early-boot kernel stacks.
            static A_CHUNK_4096: [u8; 4096] = [b'a'; 4096];

            // 1) Verify `try_compress_blocks_hw` with 1,000,000 x 'a' in 4096-byte slices.
            let mut state = super::INIT_STATE;
            let mut remaining = 1_000_000usize;
            while remaining >= 4096 {
                if try_compress_blocks_hw(&mut state, &A_CHUNK_4096) != 4096 {
                    return false;
                }
                remaining -= 4096;
            }
            // 1_000_000 % 4096 = 576 = 9 * 64 (exact multiple of 64 bytes).
            if remaining != 0
                && try_compress_blocks_hw(&mut state, &A_CHUNK_4096[..remaining]) != remaining
            {
                return false;
            }
            let mut final_pad = [0u8; 64];
            final_pad[0] = 0x80;
            let total_bits = 1_000_000u64 * 8;
            final_pad[56..64].copy_from_slice(&total_bits.to_be_bytes());
            if try_compress_blocks_hw(&mut state, &final_pad) != 64 {
                return false;
            }
            let mut digest = [0u8; 32];
            for (i, chunk) in digest.chunks_exact_mut(4).enumerate() {
                chunk.copy_from_slice(&state[i].to_be_bytes());
            }
            if !crate::ct_eq(&digest, &EXPECT_1M_A) {
                return false;
            }

            // 2) Verify `hmac_from_midstates_padded_asm_into` via the scoped batch token.
            let mut key_64 = [0u8; 64];
            for (i, b) in key_64.iter_mut().enumerate() {
                *b = i as u8;
            }
            let mut key_32 = [0u8; 32];
            for (i, b) in key_32.iter_mut().enumerate() {
                *b = i as u8;
            }
            let mut key_100 = [0u8; 100];
            for (i, b) in key_100.iter_mut().enumerate() {
                *b = i as u8;
            }

            let vectors: [(&[u8], &[u8], &[u8; 32]); 3] = [
                (
                    &key_64,
                    b"Sample message for keylen=blocklen",
                    &EXPECT_HMAC_64,
                ),
                (
                    &key_32,
                    b"Sample message for keylen<blocklen",
                    &EXPECT_HMAC_32,
                ),
                (
                    &key_100,
                    b"Sample message for keylen=blocklen",
                    &EXPECT_HMAC_100,
                ),
            ];

            for (key, msg, expected) in vectors {
                let mut key_block = [0u8; 64];
                if key.len() > 64 {
                    let kh = super::Sha256::digest(key);
                    key_block[..32].copy_from_slice(&kh);
                } else {
                    key_block[..key.len()].copy_from_slice(key);
                }
                let mut ipad_blk = [0x36u8; 64];
                let mut opad_blk = [0x5cu8; 64];
                for i in 0..64 {
                    ipad_blk[i] ^= key_block[i];
                    opad_blk[i] ^= key_block[i];
                }
                let mut ipad_state = [0u32; 8];
                let mut opad_state = [0u32; 8];
                super::Sha256::compute_block_midstate(&ipad_blk, &mut ipad_state);
                super::Sha256::compute_block_midstate(&opad_blk, &mut opad_state);

                // All three messages are 34 bytes -> single 64-byte padded inner block.
                let mut padded = [0u8; 64];
                padded[..msg.len()].copy_from_slice(msg);
                padded[msg.len()] = 0x80;
                let inner_bits = (64u64 + msg.len() as u64) * 8;
                padded[56..64].copy_from_slice(&inner_bits.to_be_bytes());

                let mut mac = [0u8; 32];
                let mut scratch = ShaNiScratch::uninit();
                let used = with_irqs_disabled_hw(|| {
                    // SAFETY: Interrupts are disabled on bare metal, CPUID/CR0/CR4 were
                    // verified before calling `self_test_hw`, and the callback only runs
                    // pure in-memory SHA-NI HMAC instructions.
                    unsafe {
                        with_sha_ni_batch_irqs_disabled_hw(|token| {
                            let Some(t) = token else {
                                return false;
                            };
                            t.try_hmac_from_midstates_padded_into(
                                &ipad_state,
                                &opad_state,
                                &padded,
                                &mut mac,
                                &mut scratch,
                            )
                        })
                    }
                });
                ShaNiScratch::scrub(&mut scratch);
                if !used || !crate::ct_eq(&mac, expected) {
                    return false;
                }
            }

            true
        }

        /// Finalize bare-metal SHA-NI publication once BSP and all admitted APs
        /// have run [`record_current_cpu`]. Runs [`self_test_hw`] before the
        /// `0 -> 2` transition and stores `1` (scalar-only) on mismatch so
        /// acceleration is never published untested.
        pub(super) fn finalize_boot() -> bool {
            #[cfg(target_os = "none")]
            {
                if !SHA_NI_CPU_SEEN.load(Ordering::SeqCst) {
                    return false;
                }
                let current = SHA_NI_STATE.load(Ordering::Acquire);
                if current != 0 {
                    return current == 2;
                }
                if !self_test_hw() {
                    SHA_NI_STATE.store(1, Ordering::SeqCst);
                    return false;
                }
                let _ = SHA_NI_STATE.compare_exchange(0, 2, Ordering::SeqCst, Ordering::SeqCst);
                SHA_NI_STATE.load(Ordering::Acquire) == 2
            }
            #[cfg(not(target_os = "none"))]
            {
                is_available()
            }
        }

        /// Permanently disable hardware SHA-NI acceleration at runtime (e.g.
        /// after a FIPS KAT mismatch) so all subsequent SHA-256 and audit
        /// HMAC-SHA256 operations fall back to portable software SHA-256.
        #[inline]
        pub(super) fn disable() {
            SHA_NI_STATE.store(1, Ordering::SeqCst);
        }

        #[cfg(any(test, feature = "test_fault_hooks"))]
        pub(super) fn reset_state_for_test() {
            SHA_NI_STATE.store(0, Ordering::SeqCst);
        }

        #[inline]
        pub(super) fn is_available() -> bool {
            #[cfg(target_os = "none")]
            {
                // Fail-closed until BSP finalizes the verified SMP CPU intersection.
                SHA_NI_STATE.load(Ordering::Acquire) == 2
            }
            #[cfg(not(target_os = "none"))]
            {
                match SHA_NI_STATE.load(Ordering::Acquire) {
                    2 => true,
                    1 => false,
                    _ => {
                        let ok = detect_current_cpu() && self_test_hw();
                        if !ok {
                            SHA_NI_STATE.store(1, Ordering::SeqCst);
                            return false;
                        }
                        let _ =
                            SHA_NI_STATE.compare_exchange(0, 2, Ordering::SeqCst, Ordering::SeqCst);
                        SHA_NI_STATE.load(Ordering::Acquire) == 2
                    }
                }
            }
        }

        /// Caller-owned scratch buffer for SHA-NI XMM/chaining state saves.
        ///
        /// Holding this on the caller's stack lets `audit::emit()` release
        /// `AUDIT_RING.lock()` BEFORE executing the 160-byte R94-10 volatile
        /// scrub, trimming the global spinlock critical section without
        /// weakening stack scrubbing.
        #[repr(C, align(16))]
        pub struct ShaNiScratch {
            xmm_save: [u128; 11],
        }

        impl ShaNiScratch {
            #[inline(always)]
            pub const fn uninit() -> core::mem::MaybeUninit<Self> {
                core::mem::MaybeUninit::uninit()
            }

            /// volatile-scrub saved XMM and SHA chaining buffers.
            #[inline]
            pub fn scrub(slot: &mut core::mem::MaybeUninit<Self>) {
                let p = slot.as_mut_ptr().cast::<u64>();
                for i in 0..(core::mem::size_of::<Self>() / 8) {
                    // SAFETY: `p` points to `size_of::<ShaNiScratch>()` bytes
                    // aligned to 16 bytes (multiple of 8).
                    unsafe { core::ptr::write_volatile(p.add(i), 0) };
                }
                core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            }
        }

        /// Core SHA-NI fused HMAC-SHA256 assembly.
        ///
        /// On bare metal (`target_os = "none"`), `xmm0..xmm7` save/restore is
        /// amortized ONCE per batch by `with_sha_ni_batch_irqs_disabled` (the
        /// kernel compiles with `-sse,-sse2`, so Rust code between events never
        /// touches XMM registers). Hosted builds retain per-call XMM save/restore
        /// because host Rust code uses SSE registers freely inside batch closures.
        ///
        /// # Safety
        ///
        /// Caller must ensure:
        /// - `is_available()` is true (CPUID verified FXSR+SSE2+SSSE3+SSE4.1+SHA-NI
        ///   and `CR0.EM == 0 && CR4.OSFXSR == 1` on all online CPUs),
        /// - On bare metal (`target_os = "none"`): `RFLAGS.IF == 0`, `CR0.TS == 0`,
        ///   and the enclosing [`ShaNiBatchToken`] owns `xmm0..xmm7` save/restore,
        /// - `!padded_blocks.is_empty() && padded_blocks.len() % 64 == 0`,
        /// - Caller invokes [`ShaNiScratch::scrub`] on `scratch` after completion.
        #[inline(never)]
        unsafe fn hmac_from_midstates_padded_asm_into(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
            out: &mut [u8; 32],
            scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
        ) {
            let block_count = padded_blocks.len() / 64;

            macro_rules! run_hmac_sha_ni_asm {
                ($save_xmm:literal, $restore_xmm:literal) => {
                    core::arch::asm!(
                        $save_xmm,

                        // Hoist byte-swap mask into xmm10 once per HMAC (reused across all inner blocks + outer unpack).
                        "movdqa xmm10, [r10]",

                        // Pack ipad_state ([a,b,c,d], [e,f,g,h]) -> xmm1=[f,e,b,a], xmm2=[h,g,d,c]
                        "movdqu xmm7, [rdi + 0]",
                        "movdqu xmm2, [rdi + 16]",
                        "pshufd xmm7, xmm7, 0xB1",
                        "pshufd xmm2, xmm2, 0x1B",
                        "movdqa xmm1, xmm7",
                        "palignr xmm1, xmm2, 8",
                        "pblendw xmm2, xmm7, 0xF0",

                        // Inner block loop: rdx = block_ptr, rcx = block_count
                        "2:",
                        "movdqu xmm3, [rdx + 0]",
                        "movdqu xmm4, [rdx + 16]",
                        "movdqu xmm5, [rdx + 32]",
                        "movdqu xmm6, [rdx + 48]",
                        "pshufb xmm3, xmm10",
                        "pshufb xmm4, xmm10",
                        "pshufb xmm5, xmm10",
                        "pshufb xmm6, xmm10",
                        "movdqa xmm8, xmm1",
                        "movdqa xmm9, xmm2",

                        // Inner Rounds 0..3
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 0]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "sha256msg1 xmm3, xmm4",

                        // Inner Rounds 4..7
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 16]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Inner Rounds 8..11
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 32]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Inner Rounds 12..15
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 48]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Inner Rounds 16..19
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 64]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",
                        "sha256msg1 xmm3, xmm4",

                        // Inner Rounds 20..23
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 80]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Inner Rounds 24..27
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 96]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Inner Rounds 28..31
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 112]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Inner Rounds 32..35
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 128]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",
                        "sha256msg1 xmm3, xmm4",

                        // Inner Rounds 36..39
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 144]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Inner Rounds 40..43
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 160]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Inner Rounds 44..47
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 176]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Inner Rounds 48..51
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 192]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",

                        // Inner Rounds 52..55
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 208]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Inner Rounds 56..59
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 224]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Inner Rounds 60..63
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 240]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Inner feed-forward state addition
                        "paddd xmm1, xmm8",
                        "paddd xmm2, xmm9",

                        "add rdx, 64",
                        "dec rcx",
                        "jnz 2b",

                        // Unpack inner state xmm1=[f,e,b,a], xmm2=[h,g,d,c] directly into
                        // outer block MSG0=xmm3=[a,b,c,d], MSG1=xmm4=[e,f,g,h]
                        "pshufd xmm1, xmm1, 0x1B",
                        "pshufd xmm2, xmm2, 0xB1",
                        "movdqa xmm3, xmm1",
                        "pblendw xmm3, xmm2, 0xF0",
                        "movdqa xmm4, xmm2",
                        "palignr xmm4, xmm1, 8",
                        "movdqa xmm5, [r11 + 0]",
                        "movdqa xmm6, [r11 + 16]",

                        // Pack opad_state ([a,b,c,d], [e,f,g,h]) -> xmm1=[f,e,b,a], xmm2=[h,g,d,c]
                        "movdqu xmm7, [rsi + 0]",
                        "movdqu xmm2, [rsi + 16]",
                        "pshufd xmm7, xmm7, 0xB1",
                        "pshufd xmm2, xmm2, 0x1B",
                        "movdqa xmm1, xmm7",
                        "palignr xmm1, xmm2, 8",
                        "pblendw xmm2, xmm7, 0xF0",
                        "movdqa xmm8, xmm1",
                        "movdqa xmm9, xmm2",

                        // Straight-line Outer Block (zero shared-subroutine branch misprediction)
                        // Outer Rounds 0..3
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 0]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "sha256msg1 xmm3, xmm4",

                        // Outer Rounds 4..7
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 16]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Outer Rounds 8..11
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 32]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Outer Rounds 12..15
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 48]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Outer Rounds 16..19
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 64]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",
                        "sha256msg1 xmm3, xmm4",

                        // Outer Rounds 20..23
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 80]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Outer Rounds 24..27
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 96]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Outer Rounds 28..31
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 112]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Outer Rounds 32..35
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 128]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",
                        "sha256msg1 xmm3, xmm4",

                        // Outer Rounds 36..39
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 144]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Outer Rounds 40..43
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 160]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Outer Rounds 44..47
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 176]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Outer Rounds 48..51
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 192]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",

                        // Outer Rounds 52..55
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 208]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Outer Rounds 56..59
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 224]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Outer Rounds 60..63
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 240]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Outer feed-forward state addition
                        "paddd xmm1, xmm8",
                        "paddd xmm2, xmm9",

                        // Unpack outer digest into big-endian bytes in `out`
                        "pshufd xmm1, xmm1, 0x1B",
                        "pshufd xmm2, xmm2, 0xB1",
                        "movdqa xmm3, xmm1",
                        "pblendw xmm3, xmm2, 0xF0",
                        "movdqa xmm4, xmm2",
                        "palignr xmm4, xmm1, 8",
                        "pshufb xmm3, xmm10",
                        "pshufb xmm4, xmm10",
                        "movdqu [r12 + 0], xmm3",
                        "movdqu [r12 + 16], xmm4",

                        $restore_xmm,

                        in("rdi") ipad_state.as_ptr(),
                        in("rsi") opad_state.as_ptr(),
                        inout("rdx") padded_blocks.as_ptr() => _,
                        inout("rcx") block_count => _,
                        in("r8") scratch.as_mut_ptr(),
                        in("r9") K_ALIGNED.0.as_ptr(),
                        in("r10") BSWAP_32_MASK.0.as_ptr(),
                        in("r11") OUTER_HMAC_TAIL.0.as_ptr(),
                        in("r12") out.as_mut_ptr(),
                        options(nostack),
                    );
                };
            }

            #[cfg(target_os = "none")]
            run_hmac_sha_ni_asm!("", "");

            #[cfg(not(target_os = "none"))]
            run_hmac_sha_ni_asm!(
                "movdqu [r8 + 0], xmm0\n\
                 movdqu [r8 + 16], xmm1\n\
                 movdqu [r8 + 32], xmm2\n\
                 movdqu [r8 + 48], xmm3\n\
                 movdqu [r8 + 64], xmm4\n\
                 movdqu [r8 + 80], xmm5\n\
                 movdqu [r8 + 96], xmm6\n\
                 movdqu [r8 + 112], xmm7\n\
                 movdqu [r8 + 128], xmm8\n\
                 movdqu [r8 + 144], xmm9\n\
                 movdqu [r8 + 160], xmm10",
                "movdqu xmm0, [r8 + 0]\n\
                 movdqu xmm1, [r8 + 16]\n\
                 movdqu xmm2, [r8 + 32]\n\
                 movdqu xmm3, [r8 + 48]\n\
                 movdqu xmm4, [r8 + 64]\n\
                 movdqu xmm5, [r8 + 80]\n\
                 movdqu xmm6, [r8 + 96]\n\
                 movdqu xmm7, [r8 + 112]\n\
                 movdqu xmm8, [r8 + 128]\n\
                 movdqu xmm9, [r8 + 144]\n\
                 movdqu xmm10, [r8 + 160]"
            );

            #[cfg(any(test, feature = "test_fault_hooks"))]
            if FAULT_FLIP_HMAC_ASM.load(Ordering::Acquire) {
                out[0] ^= 1;
            }
        }

        #[inline]
        unsafe fn hmac_from_midstates_padded_asm(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
            scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
        ) -> [u8; 32] {
            // The writer takes a reference to a fully initialized array.
            let mut out = [0u8; 32];
            // SAFETY: The batch token checked the CPU state and padded length.
            unsafe {
                hmac_from_midstates_padded_asm_into(
                    ipad_state,
                    opad_state,
                    padded_blocks,
                    &mut out,
                    scratch,
                );
            }
            out
        }

        /// Scoped, non-`Send`, non-`Sync` capability token proving the current
        /// CPU has entered an IRQ-disabled SHA-NI batch with `CR0.TS == 0`.
        ///
        /// Can only be obtained inside [`with_sha_ni_batch_irqs_disabled`],
        /// preventing cross-CPU transfer and out-of-order drop nesting.
        pub struct ShaNiBatchToken<'a> {
            _not_send_sync: core::marker::PhantomData<*mut ()>,
            _scope: core::marker::PhantomData<&'a mut ()>,
        }

        impl ShaNiBatchToken<'_> {
            #[inline]
            pub fn try_hmac_from_midstates_padded_into(
                &self,
                ipad_state: &[u32; 8],
                opad_state: &[u32; 8],
                padded_blocks: &[u8],
                out: &mut [u8; 32],
                scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
            ) -> bool {
                if SHA_NI_STATE.load(Ordering::Acquire) == 1
                    || padded_blocks.is_empty()
                    || padded_blocks.len() % 64 != 0
                {
                    return false;
                }
                // SAFETY: Same invariants as `try_hmac_from_midstates_padded`.
                unsafe {
                    hmac_from_midstates_padded_asm_into(
                        ipad_state,
                        opad_state,
                        padded_blocks,
                        out,
                        scratch,
                    );
                }
                true
            }

            /// Compute fused HMAC-SHA256 over caller-padded 64-byte blocks.
            ///
            /// Enforces non-empty, multiple-of-64 length in **every** build
            /// (including release) before entering assembly, returning `None`
            /// on invalid input. Caller MUST invoke [`ShaNiScratch::scrub`] on
            /// `scratch` whenever this returns `Some(_)`.
            #[inline]
            pub fn try_hmac_from_midstates_padded(
                &self,
                ipad_state: &[u32; 8],
                opad_state: &[u32; 8],
                padded_blocks: &[u8],
                scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
            ) -> Option<[u8; 32]> {
                if SHA_NI_STATE.load(Ordering::Acquire) == 1
                    || padded_blocks.is_empty()
                    || padded_blocks.len() % 64 != 0
                {
                    return None;
                }
                // SAFETY:
                // - Token can only be created by `unsafe fn with_sha_ni_batch_irqs_disabled`
                //   after verifying `is_available()`, `RFLAGS.IF == 0`, `CR0.EM == 0`,
                //   and clearing `CR0.TS`.
                // - By `with_sha_ni_batch_irqs_disabled`'s `# Safety` contract, the
                //   enclosing callback never re-enables interrupts, reschedules,
                //   migrates CPUs, or modifies `CR0.TS`/`CR0.EM`.
                // - Token is `!Send + !Sync` and bound to the scoped closure stack
                //   frame, so it cannot escape to another CPU or outlive CR0 restore.
                // - `padded_blocks` is verified non-empty and 64-byte-aligned above.
                Some(unsafe {
                    hmac_from_midstates_padded_asm(ipad_state, opad_state, padded_blocks, scratch)
                })
            }
        }

        /// Internal RAII guard saving/restoring `xmm0..xmm10` (bare metal) and
        /// `CR0.TS` once per SHA-NI batch on scope exit (including unwind).
        #[repr(C, align(16))]
        struct Cr0TsRestoreGuard {
            #[cfg(target_os = "none")]
            xmm_save: core::mem::MaybeUninit<[u128; 11]>,
            #[cfg(target_os = "none")]
            cr0_saved: u64,
        }

        impl Drop for Cr0TsRestoreGuard {
            #[inline]
            fn drop(&mut self) {
                #[cfg(target_os = "none")]
                {
                    // SAFETY: Interrupts remain disabled and CR0.TS == 0 until
                    // restored below. Restoring `xmm0..xmm10` verbatim also erases
                    // all SHA-NI key/chaining material from XMM registers.
                    unsafe {
                        core::arch::asm!(
                            "movdqu xmm0, [rax + 0]",
                            "movdqu xmm1, [rax + 16]",
                            "movdqu xmm2, [rax + 32]",
                            "movdqu xmm3, [rax + 48]",
                            "movdqu xmm4, [rax + 64]",
                            "movdqu xmm5, [rax + 80]",
                            "movdqu xmm6, [rax + 96]",
                            "movdqu xmm7, [rax + 112]",
                            "movdqu xmm8, [rax + 128]",
                            "movdqu xmm9, [rax + 144]",
                            "movdqu xmm10, [rax + 160]",
                            in("rax") self.xmm_save.as_ptr(),
                            options(nostack, preserves_flags),
                        );
                    }
                    if (self.cr0_saved & (1 << 3)) != 0 {
                        // SAFETY: Restores prior CR0.TS Lazy-FPU state on the same
                        // CPU while interrupts remain disabled.
                        unsafe {
                            core::arch::asm!(
                                "mov cr0, {}",
                                in(reg) self.cr0_saved,
                                options(nomem, nostack, preserves_flags),
                            );
                        }
                    }
                    // defense in depth: volatile-scrub saved user XMM stack buffer.
                    let p = self.xmm_save.as_mut_ptr().cast::<u64>();
                    for i in 0..22 {
                        // SAFETY: `xmm_save` is 176 bytes (22 u64s), 16-byte aligned.
                        unsafe { core::ptr::write_volatile(p.add(i), 0) };
                    }
                    core::sync::atomic::compiler_fence(Ordering::SeqCst);
                }
            }
        }

        /// Run `f` inside a scoped, strictly LIFO-nested SHA-NI batch on the
        /// current CPU, amortizing `CR0.TS` save/restore across the whole batch.
        ///
        /// Verifies `is_available()`, `RFLAGS.IF == 0` (on bare metal, in ALL
        /// builds), and `CR0.EM == 0` before passing `Some(&ShaNiBatchToken)`;
        /// passes `None` otherwise so callers fall back safely to software.
        ///
        /// # Safety
        ///
        /// While `f` is executing, `CR0.TS` is cleared on the current CPU and
        /// restored on scope exit. The caller MUST guarantee that `f`:
        /// - Never re-enables hardware interrupts (e.g. `sti` / `interrupts::enable`).
        /// - Never invokes the scheduler, blocks, context-switches, or migrates
        ///   to another CPU.
        /// - Never mutates `CR0.TS` or `CR0.EM` directly.
        ///
        /// Breaking any of these invariants can execute SSE/SHA-NI instructions
        /// while `CR0.TS == 1` (causing `#NM` / lazy-FPU corruption) or restore
        /// a stale `CR0.TS` on the wrong CPU/context.
        #[inline]
        pub unsafe fn with_sha_ni_batch_irqs_disabled<R>(
            f: impl FnOnce(Option<&ShaNiBatchToken<'_>>) -> R,
        ) -> R {
            if !is_available() {
                return f(None);
            }
            // SAFETY: Caller upholds `with_sha_ni_batch_irqs_disabled` contract
            // and `is_available()` verified CPUID + CR0/CR4 + self-test.
            unsafe { with_sha_ni_batch_irqs_disabled_hw(f) }
        }

        /// Internal core of [`with_sha_ni_batch_irqs_disabled`] used both by
        /// normal callers (after `is_available()`) and by [`self_test_hw`]
        /// before `SHA_NI_STATE` transitions `0 -> 2`.
        #[inline]
        unsafe fn with_sha_ni_batch_irqs_disabled_hw<R>(
            f: impl FnOnce(Option<&ShaNiBatchToken<'_>>) -> R,
        ) -> R {
            #[cfg(target_os = "none")]
            let cr0 = {
                let rflags: u64;
                // SAFETY: Reading RFLAGS has no side effects.
                unsafe {
                    core::arch::asm!(
                        "pushfq",
                        "pop {}",
                        out(reg) rflags,
                        options(preserves_flags),
                    );
                }
                if (rflags & (1 << 9)) != 0 {
                    return f(None);
                }
                let cr0: u64;
                // SAFETY: Ring-0 CR0 read; `CR0.EM == 0 && CR4.OSFXSR == 1` were
                // verified on BSP and every admitted AP before publishing SHA-NI.
                unsafe {
                    core::arch::asm!(
                        "mov {}, cr0",
                        out(reg) cr0,
                        options(nomem, nostack, preserves_flags),
                    );
                }
                if (cr0 & (1 << 2)) != 0 {
                    return f(None);
                }
                if (cr0 & (1 << 3)) != 0 {
                    // SAFETY: Ring-0 CLTS under IF=0; restored by `_cr0_guard` on exit.
                    // Nested calls observe `TS == 0` so only the outermost guard
                    // restores `TS = 1`, guaranteeing LIFO-safe nesting.
                    unsafe {
                        core::arch::asm!("clts", options(nomem, nostack, preserves_flags));
                    }
                }
                cr0
            };
            // Construct the guard in-place at function scope and save `xmm0..xmm7`
            // directly into `_cr0_guard.xmm_save` so no by-value move can leave an
            // unscrubbed stack copy of caller XMM state.
            #[cfg(target_os = "none")]
            let mut _cr0_guard = Cr0TsRestoreGuard {
                xmm_save: core::mem::MaybeUninit::uninit(),
                cr0_saved: cr0,
            };
            #[cfg(target_os = "none")]
            // SAFETY: `CR0.TS == 0`, `CR0.EM == 0`, `CR4.OSFXSR == 1`, `IF == 0`,
            // and `_cr0_guard.xmm_save` is 16-byte aligned for 176 bytes.
            unsafe {
                core::arch::asm!(
                    "movdqu [rax + 0], xmm0",
                    "movdqu [rax + 16], xmm1",
                    "movdqu [rax + 32], xmm2",
                    "movdqu [rax + 48], xmm3",
                    "movdqu [rax + 64], xmm4",
                    "movdqu [rax + 80], xmm5",
                    "movdqu [rax + 96], xmm6",
                    "movdqu [rax + 112], xmm7",
                    "movdqu [rax + 128], xmm8",
                    "movdqu [rax + 144], xmm9",
                    "movdqu [rax + 160], xmm10",
                    in("rax") _cr0_guard.xmm_save.as_mut_ptr(),
                    options(nostack, preserves_flags),
                );
            }
            #[cfg(not(target_os = "none"))]
            let _cr0_guard = Cr0TsRestoreGuard {};

            let token = ShaNiBatchToken {
                _not_send_sync: core::marker::PhantomData,
                _scope: core::marker::PhantomData,
            };
            f(Some(&token))
        }

        /// Try to compute fused HMAC-SHA256 over caller-padded 64-byte blocks
        /// using x86-64 SHA-NI (`sha256rnds2` / `sha256msg1` / `sha256msg2`).
        ///
        /// Caller MUST invoke [`ShaNiScratch::scrub`] on `scratch` whenever this
        /// function returns `Some(_)`.
        #[inline(never)]
        pub(super) fn try_hmac_from_midstates_padded_with_scratch(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
            scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
            _irqs_known_disabled: bool,
        ) -> Option<[u8; 32]> {
            if !is_available() || padded_blocks.is_empty() || padded_blocks.len() % 64 != 0 {
                return None;
            }
            // SAFETY: The callback only invokes `try_hmac_from_midstates_padded`,
            // which never re-enables interrupts, reschedules, migrates CPUs, or
            // mutates `CR0.TS`/`CR0.EM`.
            unsafe {
                with_sha_ni_batch_irqs_disabled(|token| {
                    token?.try_hmac_from_midstates_padded(
                        ipad_state,
                        opad_state,
                        padded_blocks,
                        scratch,
                    )
                })
            }
        }

        /// Compress one or more 64-byte SHA-256 blocks directly into `state`
        /// using hardware SHA-NI (`sha256rnds2` / `sha256msg1` / `sha256msg2`).
        ///
        /// Returns the exact number of bytes compressed into `state` (always a
        /// multiple of 64) so callers can cleanly fall back to software for any
        /// uncompressed suffix without ever double-compressing a chunk.
        ///
        /// Processes input in bounded 4 KiB (64-block) chunks while temporarily
        /// masking interrupts (if enabled) so interrupt latency stays ~2 us
        /// while giving ~8-10x speedup on 4 KiB filesystem/exec hashing.
        #[inline(never)]
        pub(super) fn try_compress_blocks(state: &mut [u32; 8], blocks: &[u8]) -> usize {
            if !is_available() {
                return 0;
            }
            try_compress_blocks_hw(state, blocks)
        }

        #[inline(never)]
        fn try_compress_blocks_hw(state: &mut [u32; 8], blocks: &[u8]) -> usize {
            if blocks.is_empty() || blocks.len() % 64 != 0 {
                return 0;
            }

            // Cap each IRQ-disabled SHA-NI burst to 4 KiB (64 blocks, ~5k cycles).
            const MAX_CHUNK_BYTES: usize = 4096;
            let mut scratch = ShaNiScratch::uninit();
            let mut compressed_bytes = 0usize;

            for chunk in blocks.chunks(MAX_CHUNK_BYTES) {
                let block_count = chunk.len() / 64;

                #[cfg(target_os = "none")]
                let (rflags_saved, cr0_saved) = {
                    let rflags: u64;
                    let cr0: u64;
                    // SAFETY: Save RFLAGS, disable IRQs if enabled, inspect CR0.
                    unsafe {
                        core::arch::asm!(
                            "pushfq",
                            "pop {}",
                            out(reg) rflags,
                            options(preserves_flags),
                        );
                        if (rflags & (1 << 9)) != 0 {
                            core::arch::asm!("cli", options(nostack, preserves_flags));
                        }
                        core::arch::asm!(
                            "mov {}, cr0",
                            out(reg) cr0,
                            options(nomem, nostack, preserves_flags),
                        );
                    }
                    if (cr0 & (1 << 2)) != 0 {
                        if (rflags & (1 << 9)) != 0 {
                            unsafe {
                                core::arch::asm!("sti", options(nostack, preserves_flags));
                            }
                        }
                        if compressed_bytes != 0 {
                            ShaNiScratch::scrub(&mut scratch);
                        }
                        return compressed_bytes;
                    }
                    if (cr0 & (1 << 3)) != 0 {
                        unsafe {
                            core::arch::asm!("clts", options(nomem, nostack, preserves_flags));
                        }
                    }
                    (rflags, cr0)
                };

                // SAFETY:
                // - CPUID verified FXSR+SSE2+SSSE3+SSE4.1+SHA-NI and CR0.EM=0/CR4.OSFXSR=1.
                // - On bare metal, IF=0 and CR0.TS=0.
                // - `xmm0..xmm7` are saved and restored verbatim around the loop.
                unsafe {
                    core::arch::asm!(
                        // Save xmm0..xmm7
                        "movdqu [r8 + 0], xmm0",
                        "movdqu [r8 + 16], xmm1",
                        "movdqu [r8 + 32], xmm2",
                        "movdqu [r8 + 48], xmm3",
                        "movdqu [r8 + 64], xmm4",
                        "movdqu [r8 + 80], xmm5",
                        "movdqu [r8 + 96], xmm6",
                        "movdqu [r8 + 112], xmm7",

                        // Pack state ([a,b,c,d], [e,f,g,h]) -> xmm1=[f,e,b,a], xmm2=[h,g,d,c]
                        "movdqu xmm7, [rdi + 0]",
                        "movdqu xmm2, [rdi + 16]",
                        "pshufd xmm7, xmm7, 0xB1",
                        "pshufd xmm2, xmm2, 0x1B",
                        "movdqa xmm1, xmm7",
                        "palignr xmm1, xmm2, 8",
                        "pblendw xmm2, xmm7, 0xF0",

                        // Block loop: rdx = block_ptr, rcx = block_count
                        "2:",
                        "movdqu xmm3, [rdx + 0]",
                        "movdqu xmm4, [rdx + 16]",
                        "movdqu xmm5, [rdx + 32]",
                        "movdqu xmm6, [rdx + 48]",
                        "movdqa xmm7, [r10]",
                        "pshufb xmm3, xmm7",
                        "pshufb xmm4, xmm7",
                        "pshufb xmm5, xmm7",
                        "pshufb xmm6, xmm7",

                        "movdqu [r8 + 128], xmm1",
                        "movdqu [r8 + 144], xmm2",

                        // Rounds 0..3
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 0]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "sha256msg1 xmm3, xmm4",

                        // Rounds 4..7
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 16]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Rounds 8..11
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 32]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Rounds 12..15
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 48]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Rounds 16..19
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 64]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",
                        "sha256msg1 xmm3, xmm4",

                        // Rounds 20..23
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 80]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Rounds 24..27
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 96]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Rounds 28..31
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 112]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Rounds 32..35
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 128]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",
                        "sha256msg1 xmm3, xmm4",

                        // Rounds 36..39
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 144]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm6",
                        "palignr xmm7, xmm5, 4",
                        "paddd xmm3, xmm7",
                        "sha256msg2 xmm3, xmm6",
                        "sha256msg1 xmm4, xmm5",

                        // Rounds 40..43
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 160]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm3",
                        "palignr xmm7, xmm6, 4",
                        "paddd xmm4, xmm7",
                        "sha256msg2 xmm4, xmm3",
                        "sha256msg1 xmm5, xmm6",

                        // Rounds 44..47
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 176]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm4",
                        "palignr xmm7, xmm3, 4",
                        "paddd xmm5, xmm7",
                        "sha256msg2 xmm5, xmm4",
                        "sha256msg1 xmm6, xmm3",

                        // Rounds 48..51
                        "movdqa xmm0, xmm3",
                        "paddd xmm0, [r9 + 192]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",
                        "movdqa xmm7, xmm5",
                        "palignr xmm7, xmm4, 4",
                        "paddd xmm6, xmm7",
                        "sha256msg2 xmm6, xmm5",

                        // Rounds 52..55
                        "movdqa xmm0, xmm4",
                        "paddd xmm0, [r9 + 208]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Rounds 56..59
                        "movdqa xmm0, xmm5",
                        "paddd xmm0, [r9 + 224]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Rounds 60..63
                        "movdqa xmm0, xmm6",
                        "paddd xmm0, [r9 + 240]",
                        "sha256rnds2 xmm2, xmm1",
                        "pshufd xmm0, xmm0, 0x0E",
                        "sha256rnds2 xmm1, xmm2",

                        // Feed-forward state addition
                        "paddd xmm1, [r8 + 128]",
                        "paddd xmm2, [r8 + 144]",

                        "add rdx, 64",
                        "dec rcx",
                        "jnz 2b",

                        // Unpack xmm1=[f,e,b,a], xmm2=[h,g,d,c] -> state[0..4]=[a,b,c,d], state[4..8]=[e,f,g,h]
                        "pshufd xmm1, xmm1, 0x1B",
                        "pshufd xmm2, xmm2, 0xB1",
                        "movdqa xmm3, xmm1",
                        "pblendw xmm3, xmm2, 0xF0",
                        "movdqa xmm4, xmm2",
                        "palignr xmm4, xmm1, 8",
                        "movdqu [rdi + 0], xmm3",
                        "movdqu [rdi + 16], xmm4",

                        // Restore xmm0..xmm7 verbatim
                        "movdqu xmm0, [r8 + 0]",
                        "movdqu xmm1, [r8 + 16]",
                        "movdqu xmm2, [r8 + 32]",
                        "movdqu xmm3, [r8 + 48]",
                        "movdqu xmm4, [r8 + 64]",
                        "movdqu xmm5, [r8 + 80]",
                        "movdqu xmm6, [r8 + 96]",
                        "movdqu xmm7, [r8 + 112]",

                        in("rdi") state.as_mut_ptr(),
                        inout("rdx") chunk.as_ptr() => _,
                        inout("rcx") block_count => _,
                        in("r8") scratch.as_mut_ptr(),
                        in("r9") K_ALIGNED.0.as_ptr(),
                        in("r10") BSWAP_32_MASK.0.as_ptr(),
                        options(nostack),
                    );
                }

                #[cfg(target_os = "none")]
                {
                    if (cr0_saved & (1 << 3)) != 0 {
                        unsafe {
                            core::arch::asm!(
                                "mov cr0, {}",
                                in(reg) cr0_saved,
                                options(nomem, nostack, preserves_flags),
                            );
                        }
                    }
                    if (rflags_saved & (1 << 9)) != 0 {
                        unsafe {
                            core::arch::asm!("sti", options(nostack, preserves_flags));
                        }
                    }
                }
                compressed_bytes += chunk.len();
            }

            if compressed_bytes != 0 {
                ShaNiScratch::scrub(&mut scratch);
                #[cfg(any(test, feature = "test_fault_hooks"))]
                if FAULT_FLIP_COMPRESS_BLOCKS.load(Ordering::Acquire) {
                    state[0] ^= 1;
                }
            }
            compressed_bytes
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub use sha_ni::{with_sha_ni_batch_irqs_disabled, ShaNiBatchToken, ShaNiScratch};

    #[cfg(not(target_arch = "x86_64"))]
    #[repr(C, align(16))]
    pub struct ShaNiScratch {
        _unused: [u8; 16],
    }

    #[cfg(not(target_arch = "x86_64"))]
    impl ShaNiScratch {
        #[inline(always)]
        pub const fn uninit() -> core::mem::MaybeUninit<Self> {
            core::mem::MaybeUninit::uninit()
        }

        #[inline(always)]
        pub fn scrub(_slot: &mut core::mem::MaybeUninit<Self>) {}
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub struct ShaNiBatchToken<'a> {
        _not_send_sync: core::marker::PhantomData<*mut ()>,
        _scope: core::marker::PhantomData<&'a mut ()>,
    }

    #[cfg(not(target_arch = "x86_64"))]
    impl ShaNiBatchToken<'_> {
        #[inline]
        pub fn try_hmac_from_midstates_padded_into(
            &self,
            _ipad_state: &[u32; 8],
            _opad_state: &[u32; 8],
            _padded_blocks: &[u8],
            _out: &mut [u8; 32],
            _scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
        ) -> bool {
            false
        }

        #[inline]
        pub fn try_hmac_from_midstates_padded(
            &self,
            _ipad_state: &[u32; 8],
            _opad_state: &[u32; 8],
            _padded_blocks: &[u8],
            _scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
        ) -> Option<[u8; 32]> {
            None
        }
    }

    /// Non-x86_64 fallback for [`with_sha_ni_batch_irqs_disabled`]; always passes `None`.
    ///
    /// # Safety
    ///
    /// Mirrors the x86_64 contract so portable callers uphold identical invariants:
    /// while `f` is executing, the caller MUST guarantee that `f`:
    /// - Never re-enables hardware interrupts (e.g. `sti` / `interrupts::enable`).
    /// - Never invokes the scheduler, blocks, context-switches, or migrates
    ///   to another CPU.
    /// - Never mutates `CR0.TS` or `CR0.EM` directly.
    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    pub unsafe fn with_sha_ni_batch_irqs_disabled<R>(
        f: impl FnOnce(Option<&ShaNiBatchToken<'_>>) -> R,
    ) -> R {
        f(None)
    }

    /// Record the executing CPU's SHA-NI capability into the SMP feature
    /// intersection. Must be invoked on BSP and every admitted AP before
    /// [`finalize_boot_sha_ni`].
    pub fn record_current_cpu_sha_ni() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            sha_ni::record_current_cpu()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Publish hardware SHA-NI availability once BSP and every admitted AP
    /// have verified uniform FXSR + SSE2 + SSSE3 + SSE4.1 + SHA-NI support
    /// and passed the hardware SHA-NI self-test.
    pub fn finalize_boot_sha_ni() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            sha_ni::finalize_boot()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Returns `true` when hardware SHA-NI acceleration is active for SHA-256
    /// and midstate HMAC-SHA256 operations.
    #[inline]
    pub fn sha_ni_active() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            sha_ni::is_available()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Permanently disable hardware SHA-NI acceleration (e.g. after a runtime
    /// FIPS KAT failure) so subsequent SHA-256 and audit HMAC-SHA256 operations
    /// execute on the portable software implementation.
    #[inline]
    pub fn disable_sha_ni() {
        #[cfg(target_arch = "x86_64")]
        sha_ni::disable();
    }

    /// Hosted test-only reset restoring `SHA_NI_STATE` to unprobed (`0`) after
    /// fault-injection KAT tests disable SHA-NI.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn reset_sha_ni_state_for_test() {
        #[cfg(target_arch = "x86_64")]
        sha_ni::reset_state_for_test();
    }

    /// Hosted test-only fault hook: when enabled, flips one bit in the output
    /// state of `sha_ni::try_compress_blocks`.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn set_sha_ni_compress_fault_for_test(enabled: bool) {
        #[cfg(target_arch = "x86_64")]
        sha_ni::set_compress_fault_for_test(enabled);
        #[cfg(not(target_arch = "x86_64"))]
        let _ = enabled;
    }

    /// Hosted test-only fault hook: when enabled, flips one bit in the output
    /// digest of `sha_ni::hmac_from_midstates_padded_asm_into`.
    #[cfg(any(test, feature = "test_fault_hooks"))]
    pub fn set_sha_ni_hmac_fault_for_test(enabled: bool) {
        #[cfg(target_arch = "x86_64")]
        sha_ni::set_hmac_fault_for_test(enabled);
        #[cfg(not(target_arch = "x86_64"))]
        let _ = enabled;
    }

    /// SHA-256 initial hash values (FIPS 180-4, Section 5.3.3)
    const INIT_STATE: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    /// SHA-256 block size in bytes.
    pub const BLOCK_SIZE: usize = 64;

    /// SHA-256 digest size in bytes.
    pub const DIGEST_SIZE: usize = 32;

    #[inline(always)]
    fn ch(x: u32, y: u32, z: u32) -> u32 {
        z ^ (x & (y ^ z))
    }

    #[inline(always)]
    fn maj(x: u32, y: u32, z: u32) -> u32 {
        (x & y) | (z & (x | y))
    }

    #[inline(always)]
    fn big_sigma0(x: u32) -> u32 {
        x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
    }

    #[inline(always)]
    fn big_sigma1(x: u32) -> u32 {
        x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
    }

    #[inline(always)]
    fn small_sigma0(x: u32) -> u32 {
        x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
    }

    #[inline(always)]
    fn small_sigma1(x: u32) -> u32 {
        x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
    }

    /// Hosted test-only wrapper invoking `sha_ni::self_test_hw()` directly.
    #[cfg(test)]
    pub(crate) fn run_sha_ni_self_test_for_test() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            sha_ni::self_test_hw()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// 8-byte-aligned SHA-256 message schedule so scrubbing executes as 32
    /// `u64` volatile stores rather than 64 `u32` stores.
    #[repr(align(8))]
    pub(crate) struct AlignedSchedule(pub(crate) [u32; 64]);

    #[inline]
    fn scrub_schedule(w: &mut AlignedSchedule) {
        let p = w.0.as_mut_ptr().cast::<u64>();
        for i in 0..32 {
            // SAFETY: `AlignedSchedule` is 8-byte aligned and 256 bytes (32 u64s).
            unsafe { core::ptr::write_volatile(p.add(i), 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    /// Streaming SHA-256 hasher.
    ///
    /// Implements [`Drop`] with aligned 64-bit volatile zeroization so
    /// key-derived HMAC chaining state and partial message blocks are scrubbed
    /// on every exit path without relying on callers to consume the hasher by
    /// value.
    #[repr(C, align(8))]
    pub struct Sha256 {
        pub(crate) state: [u32; 8],
        pub(crate) buffer: [u8; 64],
        pub(crate) buffer_len: usize,
        pub(crate) total_len: u64,
    }

    impl Drop for Sha256 {
        fn drop(&mut self) {
            // `#[repr(C, align(8))]` places `state` at offset 0 (32 B = 4 u64s)
            // and `buffer` at offset 32 (64 B = 8 u64s), both 8-byte aligned.
            let state_p = self.state.as_mut_ptr().cast::<u64>();
            for i in 0..4 {
                unsafe { core::ptr::write_volatile(state_p.add(i), 0) };
            }
            let buf_p = self.buffer.as_mut_ptr().cast::<u64>();
            for i in 0..8 {
                unsafe { core::ptr::write_volatile(buf_p.add(i), 0) };
            }
            unsafe {
                core::ptr::write_volatile(&mut self.buffer_len, 0);
                core::ptr::write_volatile(&mut self.total_len, 0);
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
    }

    impl Default for Sha256 {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Caller-owned reusable scratch for batched software HMAC-SHA256
    /// execution (e.g. per-CPU audit ring drains on CPUs without SHA-NI).
    ///
    /// Reuses aligned chaining states and the 64-word message schedule
    /// across every event in a single IRQ-disabled batch, then performs one
    /// volatile zeroization of all key-derived intermediates plus one
    /// [`scrub_crypto_stack`] on [`Drop`].
    #[repr(align(8))]
    pub struct SwHmacBatchScratch {
        pub(crate) inner_state: [u32; 8],
        pub(crate) outer_state: [u32; 8],
        pub(crate) w: [u32; 64],
        dirty: bool,
    }

    impl SwHmacBatchScratch {
        #[inline]
        pub const fn new() -> Self {
            Self {
                inner_state: [0u32; 8],
                outer_state: [0u32; 8],
                w: [0u32; 64],
                dirty: false,
            }
        }

        #[inline]
        pub(crate) fn scrub_now(&mut self) {
            if !self.dirty {
                return;
            }
            let inner_p = self.inner_state.as_mut_ptr().cast::<u64>();
            for i in 0..4 {
                unsafe { core::ptr::write_volatile(inner_p.add(i), 0) };
            }
            let outer_p = self.outer_state.as_mut_ptr().cast::<u64>();
            for i in 0..4 {
                unsafe { core::ptr::write_volatile(outer_p.add(i), 0) };
            }
            let w_p = self.w.as_mut_ptr().cast::<u64>();
            for i in 0..32 {
                unsafe { core::ptr::write_volatile(w_p.add(i), 0) };
            }
            self.dirty = false;
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            scrub_crypto_stack();
        }
    }

    impl Default for SwHmacBatchScratch {
        #[inline]
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for SwHmacBatchScratch {
        #[inline]
        fn drop(&mut self) {
            self.scrub_now();
        }
    }

    impl Sha256 {
        /// Create a new SHA-256 hasher.
        pub const fn new() -> Self {
            Self {
                state: INIT_STATE,
                buffer: [0u8; 64],
                buffer_len: 0,
                total_len: 0,
            }
        }

        /// Compute the SHA-256 chaining midstate after compressing one 64-byte
        /// block directly into `out`, leaving no temporary state copies on the
        /// caller's stack.
        #[inline]
        pub fn compute_block_midstate(block: &[u8; 64], out: &mut [u32; 8]) {
            *out = INIT_STATE;
            Self::compress_state(out, block);
            scrub_crypto_stack();
        }

        /// Construct a hasher resumed from a block-aligned chaining state
        /// after `prefix_bytes` bytes (must be a multiple of `BLOCK_SIZE`).
        ///
        /// Takes `state` by reference to avoid creating an unzeroized by-value
        /// parameter copy on the caller's stack.
        #[inline]
        pub fn from_midstate(state: &[u32; 8], prefix_bytes: u64) -> Self {
            let mut hasher = Self {
                state: [0u32; 8],
                buffer: [0u8; 64],
                buffer_len: 0,
                total_len: prefix_bytes,
            };
            hasher.state.copy_from_slice(state);
            hasher
        }

        /// Compute SHA-256 digest of `data` starting from a precomputed
        /// block-aligned `state` (`prefix_bytes` already compressed).
        ///
        /// Finalizes in place and relies on [`Drop`] + [`scrub_crypto_stack`]
        /// to scrub both the hasher and any compiler-spilled compressor frame.
        #[inline]
        pub fn digest_from_midstate(state: &[u32; 8], prefix_bytes: u64, data: &[u8]) -> [u8; 32] {
            // Use a lexical scope so `Drop::drop(&mut hasher)` scrubs the
            // single stack slot in place without `core::mem::drop`'s by-value
            // move copying the state to a second slot.
            let digest = {
                let mut hasher = Self {
                    state: [0u32; 8],
                    buffer: [0u8; 64],
                    buffer_len: 0,
                    total_len: prefix_bytes,
                };
                hasher.state.copy_from_slice(state);
                hasher.update(data);
                hasher.finalize_in_place()
            };
            scrub_crypto_stack();
            digest
        }

        /// Fast fused HMAC-SHA256 from precomputed RFC 2104 `ipad`/`opad`
        /// midstates (each representing 64 bytes already compressed).
        ///
        /// Compresses full 64-byte blocks directly from `data`, folds the
        /// 32-byte inner digest into the single outer block, and performs ONE
        /// scrub of all working buffers + ONE `scrub_crypto_stack()` before
        /// returning (preserving R94-10 zeroization).
        #[inline]
        pub fn hmac_from_midstates(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            data: &[u8],
        ) -> [u8; 32] {
            // Fast path: when SHA-NI is verified across all CPUs and `data`
            // fits in a 4-block (256-byte) padded stack buffer, delegate to the
            // fused SHA-NI HMAC path and volatile-zero the stack buffer.
            #[cfg(target_arch = "x86_64")]
            if data.len() <= 247 && sha_ni::is_available() {
                let padded_len = (data.len() + 9 + 63) & !63;
                let mut padded = [0u8; 256];
                padded[..data.len()].copy_from_slice(data);
                padded[data.len()] = 0x80;
                let inner_bits = (64u64).wrapping_add(data.len() as u64).wrapping_mul(8);
                padded[padded_len - 8..padded_len].copy_from_slice(&inner_bits.to_be_bytes());
                let out =
                    Self::hmac_from_midstates_padded(ipad_state, opad_state, &padded[..padded_len]);
                let ptr = padded.as_mut_ptr().cast::<u64>();
                for i in 0..(padded_len / 8) {
                    unsafe { core::ptr::write_volatile(ptr.add(i), 0) };
                }
                core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
                return out;
            }

            #[repr(align(8))]
            struct AlignedState([u32; 8]);
            #[repr(align(8))]
            struct AlignedSchedule([u32; 64]);
            #[repr(align(8))]
            struct AlignedBlock([u8; 64]);

            let mut inner_state = AlignedState([0u32; 8]);
            inner_state.0.copy_from_slice(ipad_state);
            let mut w = AlignedSchedule([0u32; 64]);
            let mut block_buf = AlignedBlock([0u8; 64]);
            let block = &mut block_buf.0;

            let mut input = data;
            while input.len() >= 64 {
                let (head, tail) = input.split_at(64);
                let blk: &[u8; 64] = head.try_into().expect("64-byte SHA-256 block");
                Self::load_block_words(blk, &mut w.0);
                Self::compress_words(&mut inner_state.0, &mut w.0);
                input = tail;
            }

            let rem = input.len();
            block[..rem].copy_from_slice(input);
            block[rem] = 0x80;
            let inner_bits = (64u64).wrapping_add(data.len() as u64).wrapping_mul(8);
            if rem >= 56 {
                block[rem + 1..64].fill(0);
                Self::load_block_words(block, &mut w.0);
                Self::compress_words(&mut inner_state.0, &mut w.0);
                block[..56].fill(0);
            } else {
                block[rem + 1..56].fill(0);
            }
            block[56..64].copy_from_slice(&inner_bits.to_be_bytes());
            Self::load_block_words(block, &mut w.0);
            Self::compress_words(&mut inner_state.0, &mut w.0);

            let out = Self::finish_hmac_outer(opad_state, &mut inner_state.0, &mut w.0);

            let block_u64 = block.as_mut_ptr().cast::<u64>();
            for i in 0..8 {
                unsafe { core::ptr::write_volatile(block_u64.add(i), 0) };
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            scrub_crypto_stack();
            out
        }

        /// Fast fused HMAC-SHA256 over caller-padded 64-byte blocks.
        ///
        /// Scrubs all working state AND invokes [`scrub_crypto_stack`] before
        /// returning so compressor spill frames directly below this frame are
        /// always within `scrub_crypto_stack`'s exact coverage window in both
        /// debug and release builds.
        ///
        /// `padded_blocks` MUST be a non-empty multiple of 64 bytes already
        /// terminated with `0x80`, zero padding, and the big-endian total bit
        /// length `(64 + payload_len) * 8`.
        #[inline]
        pub fn hmac_from_midstates_padded(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
        ) -> [u8; 32] {
            let mut scratch = ShaNiScratch::uninit();
            let (out, used_sha_ni) = Self::hmac_from_midstates_padded_with_scratch(
                ipad_state,
                opad_state,
                padded_blocks,
                &mut scratch,
                false,
            );
            // On bare metal (`target_os = "none"`), `hmac_from_midstates_padded_asm_into`
            // leaves `scratch` untouched because `Cr0TsRestoreGuard` owns XMM save/restore/scrub.
            #[cfg(not(target_os = "none"))]
            if used_sha_ni {
                ShaNiScratch::scrub(&mut scratch);
            }
            #[cfg(target_os = "none")]
            let _ = used_sha_ni;
            out
        }

        /// Variant of [`Self::hmac_from_midstates_padded`] using a caller-owned
        /// [`ShaNiScratch`] slot so lock-holding callers can release their lock
        /// before running [`ShaNiScratch::scrub`].
        ///
        /// Returns `(digest, used_sha_ni)`. When `used_sha_ni` is `true`, the
        /// caller MUST invoke [`ShaNiScratch::scrub`] on `scratch` before
        /// returning.
        #[inline]
        pub fn hmac_from_midstates_padded_with_scratch(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
            scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
            irqs_known_disabled: bool,
        ) -> ([u8; 32], bool) {
            #[cfg(target_arch = "x86_64")]
            if let Some(out) = sha_ni::try_hmac_from_midstates_padded_with_scratch(
                ipad_state,
                opad_state,
                padded_blocks,
                scratch,
                irqs_known_disabled,
            ) {
                return (out, true);
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = (scratch, irqs_known_disabled);

            Self::hmac_from_midstates_padded_sw(ipad_state, opad_state, padded_blocks)
        }

        /// Compute outer HMAC-SHA256 compression directly from `inner_state`
        /// words and volatile-scrub `inner_state`, `outer_state`, and `w`.
        #[inline(always)]
        fn finish_hmac_outer(
            opad_state: &[u32; 8],
            inner_state: &mut [u32; 8],
            w: &mut [u32; 64],
        ) -> [u8; 32] {
            #[repr(align(8))]
            struct AlignedState([u32; 8]);

            w[0] = inner_state[0];
            w[1] = inner_state[1];
            w[2] = inner_state[2];
            w[3] = inner_state[3];
            w[4] = inner_state[4];
            w[5] = inner_state[5];
            w[6] = inner_state[6];
            w[7] = inner_state[7];
            w[8] = 0x8000_0000;
            w[9] = 0;
            w[10] = 0;
            w[11] = 0;
            w[12] = 0;
            w[13] = 0;
            w[14] = 0;
            w[15] = (64 + 32) * 8;

            let mut outer_state = AlignedState([0u32; 8]);
            outer_state.0.copy_from_slice(opad_state);
            Self::compress_words(&mut outer_state.0, w);

            let mut out = [0u8; 32];
            for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
                chunk.copy_from_slice(&outer_state.0[i].to_be_bytes());
            }

            // Scrub every key-derived chaining state and message schedule
            // using aligned 64-bit volatile stores where guaranteed.
            let inner_ptr = inner_state.as_mut_ptr();
            let w_ptr = w.as_mut_ptr();
            if inner_ptr as usize % 8 == 0 {
                let p = inner_ptr.cast::<u64>();
                for i in 0..4 {
                    unsafe { core::ptr::write_volatile(p.add(i), 0) };
                }
            } else {
                for word in inner_state.iter_mut() {
                    unsafe { core::ptr::write_volatile(word, 0) };
                }
            }
            let outer_p = outer_state.0.as_mut_ptr().cast::<u64>();
            for i in 0..4 {
                unsafe { core::ptr::write_volatile(outer_p.add(i), 0) };
            }
            if w_ptr as usize % 8 == 0 {
                let p = w_ptr.cast::<u64>();
                for i in 0..32 {
                    unsafe { core::ptr::write_volatile(p.add(i), 0) };
                }
            } else {
                for word in w.iter_mut() {
                    unsafe { core::ptr::write_volatile(word, 0) };
                }
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            out
        }

        /// Fast single-block finalization from a block-aligned `state` for a
        /// 32-byte payload (used by HMAC-SHA256 outer hash).
        #[inline]
        pub fn digest_single_block_from_midstate(
            state: &[u32; 8],
            prefix_bytes: u64,
            data: &[u8; 32],
        ) -> [u8; 32] {
            #[repr(align(8))]
            struct AlignedState([u32; 8]);
            #[repr(align(8))]
            struct AlignedBlock([u8; 64]);

            let mut local_state = AlignedState([0u32; 8]);
            local_state.0.copy_from_slice(state);
            let total_bits = prefix_bytes.wrapping_add(32).wrapping_mul(8);
            let mut block = AlignedBlock([0u8; 64]);
            block.0[..32].copy_from_slice(data);
            block.0[32] = 0x80;
            block.0[56..64].copy_from_slice(&total_bits.to_be_bytes());
            Self::compress_state(&mut local_state.0, &block.0);

            let mut out = [0u8; 32];
            for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
                chunk.copy_from_slice(&local_state.0[i].to_be_bytes());
            }

            // Scrub key-derived chaining state, intermediate block, and any
            // compiler-spilled slots left below RSP by `compress_state`.
            let state_p = local_state.0.as_mut_ptr().cast::<u64>();
            for i in 0..4 {
                unsafe { core::ptr::write_volatile(state_p.add(i), 0) };
            }
            let block_p = block.0.as_mut_ptr().cast::<u64>();
            for i in 0..8 {
                unsafe { core::ptr::write_volatile(block_p.add(i), 0) };
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            scrub_crypto_stack();
            out
        }

        /// Compute SHA-256 digest of a single message.
        pub fn digest(data: &[u8]) -> [u8; 32] {
            let mut hasher = Self::new();
            hasher.update(data);
            hasher.finalize_in_place()
        }

        /// Fused HMAC-SHA256 using an already-entered [`ShaNiBatchToken`]
        /// when available, falling back to software HMAC-SHA256 otherwise.
        ///
        /// Amortizes `CR0.TS` save/restore across an entire per-CPU audit batch.
        /// Panics if `padded_blocks` is empty or not a multiple of 64 bytes.
        #[inline]
        pub fn hmac_from_midstates_padded_with_session(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
            token: Option<&ShaNiBatchToken<'_>>,
            scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
        ) -> ([u8; 32], bool) {
            assert!(
                !padded_blocks.is_empty() && padded_blocks.len() % 64 == 0,
                "padded_blocks must be non-empty and a multiple of 64 bytes"
            );
            if let Some(t) = token {
                if let Some(out) =
                    t.try_hmac_from_midstates_padded(ipad_state, opad_state, padded_blocks, scratch)
                {
                    return (out, true);
                }
            }
            Self::hmac_from_midstates_padded_sw(ipad_state, opad_state, padded_blocks)
        }

        /// Batched variant of [`Self::hmac_from_midstates_padded_with_session`]
        /// that also amortizes software HMAC working-buffer zeroization and
        /// [`scrub_crypto_stack`] across an entire IRQ-disabled drain batch via
        /// [`SwHmacBatchScratch`] (R94-10: `SwHmacBatchScratch::drop` scrubs
        /// all intermediates and the compressor spill region before the batch
        /// returns).
        #[inline]
        pub fn hmac_from_midstates_padded_with_session_sw_batch(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
            token: Option<&ShaNiBatchToken<'_>>,
            scratch: &mut core::mem::MaybeUninit<ShaNiScratch>,
            sw_scratch: &mut SwHmacBatchScratch,
        ) -> ([u8; 32], bool) {
            assert!(
                !padded_blocks.is_empty() && padded_blocks.len() % 64 == 0,
                "padded_blocks must be non-empty and a multiple of 64 bytes"
            );
            if let Some(t) = token {
                if let Some(out) =
                    t.try_hmac_from_midstates_padded(ipad_state, opad_state, padded_blocks, scratch)
                {
                    return (out, true);
                }
            }
            sw_scratch.dirty = true;
            sw_scratch.inner_state.copy_from_slice(ipad_state);
            for chunk in padded_blocks.chunks_exact(64) {
                let blk: &[u8; 64] = chunk.try_into().expect("64-byte SHA-256 block");
                Self::load_block_words(blk, &mut sw_scratch.w);
                Self::compress_words(&mut sw_scratch.inner_state, &mut sw_scratch.w);
            }
            sw_scratch.w[0] = sw_scratch.inner_state[0];
            sw_scratch.w[1] = sw_scratch.inner_state[1];
            sw_scratch.w[2] = sw_scratch.inner_state[2];
            sw_scratch.w[3] = sw_scratch.inner_state[3];
            sw_scratch.w[4] = sw_scratch.inner_state[4];
            sw_scratch.w[5] = sw_scratch.inner_state[5];
            sw_scratch.w[6] = sw_scratch.inner_state[6];
            sw_scratch.w[7] = sw_scratch.inner_state[7];
            sw_scratch.w[8] = 0x8000_0000;
            sw_scratch.w[9] = 0;
            sw_scratch.w[10] = 0;
            sw_scratch.w[11] = 0;
            sw_scratch.w[12] = 0;
            sw_scratch.w[13] = 0;
            sw_scratch.w[14] = 0;
            sw_scratch.w[15] = (64 + 32) * 8;

            sw_scratch.outer_state.copy_from_slice(opad_state);
            Self::compress_words(&mut sw_scratch.outer_state, &mut sw_scratch.w);

            let mut out = [0u8; 32];
            for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
                chunk.copy_from_slice(&sw_scratch.outer_state[i].to_be_bytes());
            }
            (out, false)
        }

        #[inline]
        fn hmac_from_midstates_padded_sw(
            ipad_state: &[u32; 8],
            opad_state: &[u32; 8],
            padded_blocks: &[u8],
        ) -> ([u8; 32], bool) {
            #[repr(align(8))]
            struct AlignedState([u32; 8]);
            #[repr(align(8))]
            struct AlignedSchedule([u32; 64]);

            assert!(
                !padded_blocks.is_empty() && padded_blocks.len().is_multiple_of(64),
                "hmac_from_midstates_padded_sw requires non-empty 64-byte-aligned padded_blocks"
            );
            let mut inner_state = AlignedState([0u32; 8]);
            inner_state.0.copy_from_slice(ipad_state);
            let mut w = AlignedSchedule([0u32; 64]);

            for chunk in padded_blocks.chunks_exact(64) {
                let blk: &[u8; 64] = chunk.try_into().expect("64-byte SHA-256 block");
                Self::load_block_words(blk, &mut w.0);
                Self::compress_words(&mut inner_state.0, &mut w.0);
            }

            let out = Self::finish_hmac_outer(opad_state, &mut inner_state.0, &mut w.0);
            scrub_crypto_stack();
            (out, false)
        }

        /// Compress one or more full 64-byte blocks in software, reusing one
        /// 8-byte-aligned message schedule across the loop and scrubbing it
        /// once at the end with 32 `u64` volatile stores.
        #[inline(never)]
        fn compress_blocks_sw(state: &mut [u32; 8], blocks: &[u8]) {
            let mut w = AlignedSchedule([0u32; 64]);
            Self::compress_blocks_sw_with_schedule(state, blocks, &mut w);
        }

        #[inline(always)]
        pub(crate) fn compress_blocks_sw_with_schedule(
            state: &mut [u32; 8],
            blocks: &[u8],
            w: &mut AlignedSchedule,
        ) {
            let mut ran = false;
            for chunk in blocks.chunks_exact(64) {
                let block: &[u8; 64] = chunk.try_into().expect("64-byte SHA-256 block");
                Self::load_block_words(block, &mut w.0);
                Self::compress_words(state, &mut w.0);
                ran = true;
            }
            if ran {
                scrub_schedule(w);
            }
        }

        /// Compress full 64-byte blocks directly from the caller's slice.
        /// Uses hardware SHA-NI for multi-block slices (>= 128 B) when verified
        /// across all online CPUs, amortizing XMM save/restore and scrub.
        /// Returns `true` if hardware SHA-NI compressed at least one block.
        #[inline]
        fn compress_full_blocks(&mut self, mut blocks: &[u8]) -> bool {
            let mut used_hw = false;
            #[cfg(target_arch = "x86_64")]
            if blocks.len() >= 128 {
                let done = sha_ni::try_compress_blocks(&mut self.state, blocks);
                if done != 0 {
                    used_hw = true;
                }
                blocks = &blocks[done..];
            }
            if blocks.len() >= 64 {
                Self::compress_blocks_sw(&mut self.state, blocks);
            }
            used_hw
        }

        /// Feed more data into the hasher.
        pub fn update(&mut self, data: &[u8]) {
            let _ = self.update_report_hw(data);
        }

        /// Feed more data into the hasher and report whether hardware SHA-NI
        /// compressed at least one full block during this call.
        pub fn update_report_hw(&mut self, data: &[u8]) -> bool {
            let mut input = data;
            let mut used_hw = false;
            self.total_len = self.total_len.wrapping_add(input.len() as u64);

            // Fill an existing partial block first.
            if self.buffer_len != 0 {
                let take = core::cmp::min(64 - self.buffer_len, input.len());
                self.buffer[self.buffer_len..self.buffer_len + take]
                    .copy_from_slice(&input[..take]);
                self.buffer_len += take;
                input = &input[take..];

                if self.buffer_len == 64 {
                    Self::compress_state(&mut self.state, &self.buffer);
                    self.buffer_len = 0;
                }
            }

            // Compress full 64-byte blocks directly from the caller's slice.
            let full_len = input.len() & !63;
            if full_len != 0 {
                used_hw = self.compress_full_blocks(&input[..full_len]);
                input = &input[full_len..];
            }

            // Buffer any remaining tail bytes (< 64).
            if !input.is_empty() {
                self.buffer[..input.len()].copy_from_slice(input);
                self.buffer_len = input.len();
            }
            used_hw
        }

        /// Finalize in place without moving `self` by value, avoiding extra
        /// stack copies of key-derived chaining state. [`Drop`] scrubs `self`.
        fn finalize_in_place(&mut self) -> [u8; 32] {
            let total_bits = self.total_len.wrapping_mul(8);

            // Pad with 0x80
            self.buffer[self.buffer_len] = 0x80;
            self.buffer_len += 1;

            // If not enough room for the 8-byte length, pad and compress
            if self.buffer_len > 56 {
                self.buffer[self.buffer_len..64].fill(0);
                Self::compress_state(&mut self.state, &self.buffer);
                self.buffer_len = 0;
            }

            // Pad with zeros until length field position
            self.buffer[self.buffer_len..56].fill(0);

            // Append bit length in big-endian
            self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
            Self::compress_state(&mut self.state, &self.buffer);

            // Output state in big-endian
            let mut out = [0u8; 32];
            for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
                chunk.copy_from_slice(&self.state[i].to_be_bytes());
            }
            out
        }

        /// Finalize and return the 32-byte digest. Consumes the hasher, whose
        /// [`Drop`] implementation scrubs all internal state and buffers.
        pub fn finalize(mut self) -> [u8; 32] {
            self.finalize_in_place()
        }

        /// Compress a single 512-bit block into `state`.
        ///
        /// Marked `#[inline(never)]` so `update()`/`finalize()` stay small on
        /// 32 KiB kernel stacks; debug builds use a compact 1-round loop while
        /// release builds unroll 8 rounds. Callers operating on key-derived
        /// midstates follow up with [`scrub_crypto_stack`] to erase any
        /// compiler-spilled frame slots left below RSP.
        #[inline(never)]
        fn compress_state(state: &mut [u32; 8], block: &[u8; 64]) {
            let mut w = AlignedSchedule([0u32; 64]);
            Self::load_block_words(block, &mut w.0);
            Self::compress_words(state, &mut w.0);
            // Scrub message schedule words with aligned 64-bit stores so
            // key-derived pad blocks do not linger.
            scrub_schedule(&mut w);
        }

        #[inline(always)]
        fn load_block_words(block: &[u8; 64], w: &mut [u32; 64]) {
            for i in 0..16 {
                let off = i * 4;
                w[i] = u32::from_be_bytes([
                    block[off],
                    block[off + 1],
                    block[off + 2],
                    block[off + 3],
                ]);
            }
        }

        #[inline(never)]
        fn compress_words(state: &mut [u32; 8], w: &mut [u32; 64]) {
            // Phase 1: expand W[16..64] and fold K[0..64] into W[0..64] in place
            // before loading the 8 working state variables into registers.
            // Unrolling by 4 exposes ILP between independent W[i] and W[i+1]
            // (since W[i] depends on W[i-2]).
            macro_rules! expand_word {
                ($idx:expr) => {{
                    let idx = $idx;
                    let w16 = w[idx - 16];
                    w[idx] = w16
                        .wrapping_add(small_sigma0(w[idx - 15]))
                        .wrapping_add(w[idx - 7])
                        .wrapping_add(small_sigma1(w[idx - 2]));
                    w[idx - 16] = w16.wrapping_add(K[idx - 16]);
                }};
            }
            let mut i = 16usize;
            while i < 64 {
                expand_word!(i);
                expand_word!(i + 1);
                expand_word!(i + 2);
                expand_word!(i + 3);
                i += 4;
            }
            for i in 48..64 {
                w[i] = w[i].wrapping_add(K[i]);
            }

            #[cfg(debug_assertions)]
            {
                let mut v = *state;
                for &wk in w.iter() {
                    let t1 = v[7]
                        .wrapping_add(big_sigma1(v[4]))
                        .wrapping_add(ch(v[4], v[5], v[6]))
                        .wrapping_add(wk);
                    let t2 = big_sigma0(v[0]).wrapping_add(maj(v[0], v[1], v[2]));
                    v[7] = v[6];
                    v[6] = v[5];
                    v[5] = v[4];
                    v[4] = v[3].wrapping_add(t1);
                    v[3] = v[2];
                    v[2] = v[1];
                    v[1] = v[0];
                    v[0] = t1.wrapping_add(t2);
                }
                for i in 0..8 {
                    state[i] = state[i].wrapping_add(v[i]);
                }
                // Scrub working variables so key-derived chaining states do not linger.
                for word in &mut v {
                    unsafe { core::ptr::write_volatile(word, 0) };
                }
            }

            #[cfg(not(debug_assertions))]
            {
                let mut a = state[0];
                let mut b = state[1];
                let mut c = state[2];
                let mut d = state[3];
                let mut e = state[4];
                let mut f = state[5];
                let mut g = state[6];
                let mut h = state[7];

                macro_rules! sha256_round {
                    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
                        let t1 = $h
                            .wrapping_add(big_sigma1($e))
                            .wrapping_add(ch($e, $f, $g))
                            .wrapping_add($wk);
                        let t2 = big_sigma0($a).wrapping_add(maj($a, $b, $c));
                        $d = $d.wrapping_add(t1);
                        $h = t1.wrapping_add(t2);
                    }};
                }

                // Compact 8-round loop reading pre-added `wk = W[r] + K[r]`
                // sequentially: 8 state regs + 1 slice ptr + 4 scratch regs =
                // zero GPR spills and ~1 KiB L1I footprint.
                for chunk in w.chunks_exact(8) {
                    sha256_round!(a, b, c, d, e, f, g, h, chunk[0]);
                    sha256_round!(h, a, b, c, d, e, f, g, chunk[1]);
                    sha256_round!(g, h, a, b, c, d, e, f, chunk[2]);
                    sha256_round!(f, g, h, a, b, c, d, e, chunk[3]);
                    sha256_round!(e, f, g, h, a, b, c, d, chunk[4]);
                    sha256_round!(d, e, f, g, h, a, b, c, chunk[5]);
                    sha256_round!(c, d, e, f, g, h, a, b, chunk[6]);
                    sha256_round!(b, c, d, e, f, g, h, a, chunk[7]);
                }

                // Update state
                state[0] = state[0].wrapping_add(a);
                state[1] = state[1].wrapping_add(b);
                state[2] = state[2].wrapping_add(c);
                state[3] = state[3].wrapping_add(d);
                state[4] = state[4].wrapping_add(e);
                state[5] = state[5].wrapping_add(f);
                state[6] = state[6].wrapping_add(g);
                state[7] = state[7].wrapping_add(h);
            }
        }
    }

    /// Overwrite the stack region immediately below the caller's frame so any
    /// compiler-generated spill slots left behind by `Sha256::compress_state`
    /// (saved input state words or working variables) are erased in both debug
    /// and release builds.
    ///
    /// Sized strictly larger than `compress_state`'s frame (and its transitive
    /// `update`/`finalize_in_place` frames in `digest_from_midstate`):
    /// - release: `compress_words` ~64 B, `compress_state` ~320 B,
    ///   `update`/`finalize_in_place` ~128 B -> 512 B (64 u64 words) covers
    ///   the full callee stack footprint;
    /// - debug: `update`/`finalize_in_place` ~424 B + `compress_state` ~1048 B
    ///   -> 2048 B (256 u64 words) covers the full nested debug call footprint.
    #[inline(never)]
    pub fn scrub_crypto_stack() {
        #[cfg(debug_assertions)]
        const SCRUB_WORDS: usize = 256;
        #[cfg(not(debug_assertions))]
        const SCRUB_WORDS: usize = 64;

        let mut wipe = [0u64; SCRUB_WORDS];
        for word in &mut wipe {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        core::hint::black_box(&wipe);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Constant-time byte-slice equality for MACs, digests and other authenticators.
///
/// One shared helper instead of per-crate copies. The loop always
/// visits every byte and folds differences with OR, so the running time
/// depends only on the lengths, never on where the first mismatch is.
/// `black_box` keeps the optimizer from turning the fold into an early exit.
/// Lengths are not secret here (fixed-size digests), so a length mismatch
/// returns immediately.
#[inline(never)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= core::hint::black_box(x ^ y);
    }
    core::hint::black_box(diff) == 0
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::sha256::{with_sha_ni_batch_irqs_disabled, Sha256, ShaNiScratch};
    use std::sync::RwLock;

    /// Prevents the SHA-NI fault-injection test from flipping bits while
    /// normal SHA-256 / SHA-NI tests run concurrently on other threads.
    static SHA_NI_FAULT_LOCK: RwLock<()> = RwLock::new(());

    #[test]
    fn sha256_known_answers_and_random_streaming() {
        let _guard = SHA_NI_FAULT_LOCK.read().unwrap();
        // FIPS 180-4 / NIST SHA-256 known answers: independent of both paths.
        for (input, hex) in [
            (
                b"".as_slice(),
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc".as_slice(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".as_slice(),
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ] {
            let mut expected = [0u8; 32];
            for (i, byte) in expected.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
            }
            assert_eq!(Sha256::digest(input), expected);
            assert_eq!(software_sha256_reference(input), expected);
        }
        let mut rng = 0x5eed_u64;
        let mut data = [0u8; 8193];
        for case in 0..512 {
            for byte in &mut data {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *byte = rng as u8;
            }
            let len = rng as usize % data.len();
            let bytes = &data[1..1 + len]; // deliberately unaligned
            let expected = software_sha256_reference(bytes);
            assert_eq!(Sha256::digest(bytes), expected, "case {case}");
            let mut stream = Sha256::new();
            for chunk in bytes.chunks(1 + case % 257) {
                stream.update(chunk);
            }
            assert_eq!(stream.finalize(), expected, "stream case {case}");
        }
    }

    fn software_sha256_reference(data: &[u8]) -> [u8; 32] {
        // Feed 31 bytes at a time so `compress_full_blocks` never crosses the
        // 128-byte SHA-NI threshold and always exercises pure software SHA-256.
        let mut h = Sha256::new();
        for b in data.chunks(31) {
            h.update(b);
        }
        h.finalize()
    }

    #[test]
    fn sha256_sha_ni_matches_software_across_block_and_chunk_boundaries() {
        let _guard = SHA_NI_FAULT_LOCK.read().unwrap();
        let mut buf = [0u8; 12_500];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 3)) & 0xff) as u8;
        }
        for len in [
            0usize, 1, 63, 64, 65, 127, 128, 192, 256, 4095, 4096, 4097, 4123, 8192, 12_500,
        ] {
            let expected = software_sha256_reference(&buf[..len]);
            let actual = Sha256::digest(&buf[..len]);
            assert_eq!(actual, expected, "digest mismatch at len={}", len);

            // Also test unaligned streaming split across 4 KiB chunk boundary.
            let mut h = Sha256::new();
            let split = len.min(17);
            h.update(&buf[..split]);
            h.update(&buf[split..len]);
            assert_eq!(h.finalize(), expected, "streaming mismatch at len={}", len);
        }
    }

    #[test]
    fn sha_ni_returned_and_in_place_hmac_match_rfc4231() {
        let _guard = SHA_NI_FAULT_LOCK.read().unwrap();
        // RFC 4231 case 1, with the 64-byte inner key block already compressed.
        let mut ipad = [0x36; 64];
        let mut opad = [0x5c; 64];
        ipad[..20].fill(0x36 ^ 0x0b);
        opad[..20].fill(0x5c ^ 0x0b);
        let mut inner = [0; 8];
        let mut outer = [0; 8];
        Sha256::compute_block_midstate(&ipad, &mut inner);
        Sha256::compute_block_midstate(&opad, &mut outer);
        let mut block = [0; 64];
        block[..8].copy_from_slice(b"Hi There");
        block[8] = 0x80;
        block[56..].copy_from_slice(&(72u64 * 8).to_be_bytes());
        let expected = [
            0xb0, 0x34, 0x4c, 0x61, 0xd8, 0xdb, 0x38, 0x53, 0x5c, 0xa8, 0xaf, 0xce, 0xaf, 0x0b,
            0xf1, 0x2b, 0x88, 0x1d, 0xc2, 0x00, 0xc9, 0x83, 0x3d, 0xa7, 0x26, 0xe9, 0x37, 0x6c,
            0x2e, 0x32, 0xcf, 0xf7,
        ];
        let mut scratch = ShaNiScratch::uninit();
        let mut out = [0xa5; 32];
        // SAFETY: Hosted batch performs only in-memory HMAC operations.
        let returned = unsafe {
            with_sha_ni_batch_irqs_disabled(|token| {
                let token = token?;
                assert!(token.try_hmac_from_midstates_padded_into(
                    &inner,
                    &outer,
                    &block,
                    &mut out,
                    &mut scratch
                ));
                token.try_hmac_from_midstates_padded(&inner, &outer, &block, &mut scratch)
            })
        };
        ShaNiScratch::scrub(&mut scratch);
        if super::sha256::sha_ni_active() {
            assert_eq!(returned, Some(expected));
            assert_eq!(out, expected);
        } else {
            assert_eq!(returned, None);
            assert_eq!(
                Sha256::hmac_from_midstates_padded(&inner, &outer, &block),
                expected
            );
        }
    }

    #[test]
    fn sha_ni_batch_token_matches_software_and_rejects_invalid_lengths() {
        let _guard = SHA_NI_FAULT_LOCK.read().unwrap();
        let mut ipad_blk = [0x36u8; 64];
        let mut opad_blk = [0x5cu8; 64];
        for i in 0..32 {
            ipad_blk[i] ^= (i as u8).wrapping_mul(7).wrapping_add(3);
            opad_blk[i] ^= (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let mut ipad_state = [0u32; 8];
        let mut opad_state = [0u32; 8];
        Sha256::compute_block_midstate(&ipad_blk, &mut ipad_state);
        Sha256::compute_block_midstate(&opad_blk, &mut opad_state);

        let mut msg = [0u8; 192];
        for i in 0..176 {
            msg[i] = (i as u8).wrapping_mul(29);
        }
        msg[176] = 0x80;
        let bits: u64 = (64 + 176) * 8;
        msg[184..192].copy_from_slice(&bits.to_be_bytes());

        let expected = Sha256::hmac_from_midstates(&ipad_state, &opad_state, &msg[..176]);
        let mut scratch = ShaNiScratch::uninit();
        // SAFETY: Hosted unit test callback only invokes pure in-memory HMAC
        // helpers and never touches interrupts, scheduling, or CR0.
        let (actual, used) = unsafe {
            with_sha_ni_batch_irqs_disabled(|token| {
                // Invalid lengths must be rejected safely at the public boundary
                // without ever entering assembly (even in release builds).
                if let Some(t) = token {
                    assert!(t
                        .try_hmac_from_midstates_padded(&ipad_state, &opad_state, &[], &mut scratch)
                        .is_none());
                    assert!(t
                        .try_hmac_from_midstates_padded(
                            &ipad_state,
                            &opad_state,
                            &msg[..63],
                            &mut scratch
                        )
                        .is_none());
                    assert!(t
                        .try_hmac_from_midstates_padded(
                            &ipad_state,
                            &opad_state,
                            &msg[..65],
                            &mut scratch
                        )
                        .is_none());
                }
                // Verify LIFO nesting works cleanly.
                // SAFETY: Nested callback performs only pure in-memory HMAC.
                with_sha_ni_batch_irqs_disabled(|inner_token| {
                    Sha256::hmac_from_midstates_padded_with_session(
                        &ipad_state,
                        &opad_state,
                        &msg,
                        inner_token,
                        &mut scratch,
                    )
                })
            })
        };
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            used,
            std::is_x86_feature_detected!("sha")
                && std::is_x86_feature_detected!("ssse3")
                && std::is_x86_feature_detected!("sse4.1"),
            "hardware-capable host must exercise the SHA-NI batch path"
        );
        std::println!("SHA-NI batch hardware executed: {used}");
        if std::env::var_os("NILIX_REQUIRE_SHA_NI").is_some() {
            assert!(
                used,
                "CI required SHA-NI but only software fallback executed"
            );
        }
        if used {
            ShaNiScratch::scrub(&mut scratch);
        }
        assert_eq!(actual, expected);
    }

    #[test]
    #[should_panic(expected = "64-byte-aligned")]
    fn hmac_from_midstates_padded_rejects_unaligned_at_runtime() {
        let ipad_state = [0x6a09e667u32; 8];
        let opad_state = [0xbb67ae85u32; 8];
        let bad_buf = [0u8; 63];
        let _ = Sha256::hmac_from_midstates_padded(&ipad_state, &opad_state, &bad_buf);
    }

    #[test]
    fn portable_sha256_scrubs_schedule_and_hasher_after_keyed_operation() {
        // 1) Verify multi-block software compression clears the reusable
        //    8-byte-aligned schedule after compressing keyed pad + payload blocks.
        let mut state = [0x6a09e667u32; 8];
        let mut keyed_blocks = [0x36u8; 192];
        for (i, b) in keyed_blocks.iter_mut().enumerate() {
            *b ^= (i as u8).wrapping_mul(17).wrapping_add(5);
        }
        let mut schedule = super::sha256::AlignedSchedule([0xA5A5_A5A5u32; 64]);
        Sha256::compress_blocks_sw_with_schedule(&mut state, &keyed_blocks, &mut schedule);
        assert_eq!(
            schedule.0, [0u32; 64],
            "reusable message schedule must be scrubbed to zero after keyed blocks"
        );

        // 2) Verify SwHmacBatchScratch clears inner_state, outer_state, and w on scrub.
        let mut ipad_state = [0u32; 8];
        let mut opad_state = [0u32; 8];
        let ipad_blk: &[u8; 64] = keyed_blocks[..64].try_into().unwrap();
        let opad_blk: &[u8; 64] = keyed_blocks[64..128].try_into().unwrap();
        Sha256::compute_block_midstate(ipad_blk, &mut ipad_state);
        Sha256::compute_block_midstate(opad_blk, &mut opad_state);
        let mut padded = [0u8; 64];
        padded[..11].copy_from_slice(b"secret-data");
        padded[11] = 0x80;
        let bits = (64u64 + 11) * 8;
        padded[56..64].copy_from_slice(&bits.to_be_bytes());
        let mut sha_scratch = ShaNiScratch::uninit();
        let mut sw_scratch = super::sha256::SwHmacBatchScratch::new();
        let (_mac, used_hw) = Sha256::hmac_from_midstates_padded_with_session_sw_batch(
            &ipad_state,
            &opad_state,
            &padded,
            None,
            &mut sha_scratch,
            &mut sw_scratch,
        );
        assert!(!used_hw);
        assert!(sw_scratch.w.iter().any(|&w| w != 0));
        sw_scratch.scrub_now();
        assert_eq!(sw_scratch.inner_state, [0u32; 8]);
        assert_eq!(sw_scratch.outer_state, [0u32; 8]);
        assert_eq!(sw_scratch.w, [0u32; 64]);

        // 3) Verify Sha256::drop clears every initialized field via 64-bit stores
        // without reading struct padding bytes (which would be UB on 32-bit targets).
        let mut slot = core::mem::MaybeUninit::new(Sha256::from_midstate(&ipad_state, 64));
        unsafe {
            let hasher = slot.assume_init_mut();
            hasher.update(b"sensitive-key-tail-bytes");
            core::ptr::drop_in_place(hasher);
            let ptr = slot.as_ptr();
            let state_ptr = core::ptr::addr_of!((*ptr).state).cast::<u32>();
            for i in 0..8 {
                assert_eq!(
                    core::ptr::read_volatile(state_ptr.add(i)),
                    0,
                    "Sha256.state[{i}] was not zeroed by Drop"
                );
            }
            let buf_ptr = core::ptr::addr_of!((*ptr).buffer).cast::<u8>();
            for i in 0..64 {
                assert_eq!(
                    core::ptr::read_volatile(buf_ptr.add(i)),
                    0,
                    "Sha256.buffer[{i}] was not zeroed by Drop"
                );
            }
            assert_eq!(
                core::ptr::read_volatile(core::ptr::addr_of!((*ptr).buffer_len)),
                0,
                "Sha256.buffer_len was not zeroed by Drop"
            );
            assert_eq!(
                core::ptr::read_volatile(core::ptr::addr_of!((*ptr).total_len)),
                0,
                "Sha256.total_len was not zeroed by Drop"
            );
        }
    }

    #[test]
    fn sha_ni_boot_self_test_detects_compress_and_hmac_faults() {
        let _write_guard = SHA_NI_FAULT_LOCK.write().unwrap();
        #[cfg(target_arch = "x86_64")]
        {
            if !super::sha256::sha_ni_active() {
                return;
            }
            struct FaultResetGuard;
            impl Drop for FaultResetGuard {
                fn drop(&mut self) {
                    super::sha256::set_sha_ni_compress_fault_for_test(false);
                    super::sha256::set_sha_ni_hmac_fault_for_test(false);
                }
            }
            let _guard = FaultResetGuard;
            assert!(super::sha256::run_sha_ni_self_test_for_test());

            super::sha256::set_sha_ni_compress_fault_for_test(true);
            assert!(
                !super::sha256::run_sha_ni_self_test_for_test(),
                "self_test_hw must fail when try_compress_blocks flips a bit"
            );
            super::sha256::set_sha_ni_compress_fault_for_test(false);

            super::sha256::set_sha_ni_hmac_fault_for_test(true);
            assert!(
                !super::sha256::run_sha_ni_self_test_for_test(),
                "self_test_hw must fail when hmac_from_midstates_padded_asm_into flips a bit"
            );
            super::sha256::set_sha_ni_hmac_fault_for_test(false);
        }
    }
}
