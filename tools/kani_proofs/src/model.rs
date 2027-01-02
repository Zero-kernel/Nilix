//! Stand-ins for the kernel crates that the proven source depends on.
//!
//! These are assumptions of every proof in this crate, not verified code.

/// Heap admission ledger (`kernel/mm/heap_admission.rs`).
///
/// Every fallible request may fail at any time, so the proofs cover each
/// out-of-memory path. A vector asks three times: the ledger, the allocator,
/// and the ledger again if it got more than it asked for. `commit` of an armed
/// reservation succeeds: in the kernel it fails only when the ledger itself is
/// corrupt.
pub mod mm {
    use core::mem::size_of;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum HeapClass {
        Capability,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum HeapAdmissionError {
        ArithmeticOverflow,
        LimitExceeded,
    }

    /// How the ledger answers. `Any` is the general case.
    #[derive(Clone, Copy)]
    enum Policy {
        Any,
        /// Skip refusals, for rules that only speak about a successful result.
        Admit,
        /// Answer request `n` with bit `n`, for exactly `len` requests. Only the
        /// first step refuses: `a_vector_is_ready_or_refused` covers the others.
        Script {
            answers: u8,
            len: u8,
        },
    }

    // These exist only under Kani, where each proof runs alone on one thread
    // and starts from the initial values. No reference to them is ever kept.
    static mut POLICY: Policy = Policy::Any;
    static mut REQUESTS: u8 = 0;
    static mut REFUSED: bool = false;

    pub fn assume_admitted() {
        // SAFETY: single-threaded proof, see `POLICY`.
        unsafe { POLICY = Policy::Admit }
    }

    /// Fix every answer, so that one proof follows one path. A request beyond
    /// the script fails the proof, so a set of scripts cannot silently miss a
    /// path; `script_finished` rejects a script that is too long.
    pub fn script(answers: &[bool]) {
        let mut bits = 0;
        let mut i = 0;
        while i < answers.len() {
            bits |= (answers[i] as u8) << i;
            i += 1;
        }
        // SAFETY: single-threaded proof, see `POLICY`.
        unsafe {
            POLICY = Policy::Script {
                answers: bits,
                len: answers.len() as u8,
            }
        }
    }

    pub fn script_finished() -> bool {
        // SAFETY: single-threaded proof, see `POLICY`.
        unsafe { matches!(POLICY, Policy::Script { len, .. } if len == REQUESTS) }
    }

    /// Whether any step has refused so far.
    pub fn refused() -> bool {
        // SAFETY: single-threaded proof, see `POLICY`.
        unsafe { REFUSED }
    }

    fn answer(ok: bool) -> Result<(), HeapAdmissionError> {
        if ok {
            return Ok(());
        }
        // SAFETY: single-threaded proof, see `POLICY`.
        unsafe { REFUSED = true }
        Err(HeapAdmissionError::LimitExceeded)
    }

    /// The first step of a request.
    fn admit() -> Result<(), HeapAdmissionError> {
        // SAFETY: single-threaded proof, see `POLICY`.
        answer(match unsafe { POLICY } {
            Policy::Any => kani::any(),
            Policy::Admit => true,
            // SAFETY: single-threaded proof, see `POLICY`.
            Policy::Script { answers, len } => unsafe {
                assert!(REQUESTS < len, "request not covered by the script");
                REQUESTS += 1;
                answers >> (REQUESTS - 1) & 1 == 1
            },
        })
    }

    /// A later step of a request that was admitted.
    fn proceed() -> Result<(), HeapAdmissionError> {
        // SAFETY: single-threaded proof, see `POLICY`.
        answer(match unsafe { POLICY } {
            Policy::Any => kani::any(),
            Policy::Admit | Policy::Script { .. } => true,
        })
    }

    /// `Vec::try_reserve_exact`. Kani's own allocator never fails.
    pub fn reserve_exact<T>(
        values: &mut Vec<T>,
        additional: usize,
    ) -> Result<(), HeapAdmissionError> {
        proceed()?;
        values
            .try_reserve_exact(additional)
            .map_err(|_| HeapAdmissionError::LimitExceeded)
    }

    #[derive(Debug)]
    pub struct HeapReservation {
        bytes: usize,
    }

    impl HeapReservation {
        pub fn resize(&mut self, new_bytes: usize) -> Result<(), HeapAdmissionError> {
            // Kani never hands out more than was asked for, so a refusal does
            // not depend on the size here.
            proceed()?;
            self.bytes = new_bytes;
            Ok(())
        }

        pub fn commit(self) -> Result<HeapCharge, HeapAdmissionError> {
            Ok(HeapCharge {
                bytes: self.bytes,
                owner: 1,
            })
        }
    }

    #[derive(Debug)]
    pub struct HeapCharge {
        bytes: usize,
        owner: usize,
    }

    impl HeapCharge {
        pub fn owner_key(&self) -> usize {
            self.owner
        }
    }

    /// A committed charge that existed before the proof starts.
    pub fn charge_of(owner: usize) -> HeapCharge {
        HeapCharge { bytes: 0, owner }
    }

    pub fn try_reserve_heap(
        _class: HeapClass,
        bytes: usize,
    ) -> Result<HeapReservation, HeapAdmissionError> {
        admit()?;
        Ok(HeapReservation { bytes })
    }

    pub fn arc_charge_bytes<T>() -> Result<usize, HeapAdmissionError> {
        Ok(size_of::<T>() + 2 * size_of::<usize>())
    }

    pub fn vec_charge_bytes<T>(capacity: usize) -> Result<usize, HeapAdmissionError> {
        size_of::<T>()
            .checked_mul(capacity)
            .ok_or(HeapAdmissionError::ArithmeticOverflow)
    }

    pub fn heap_class_snapshot(_class: HeapClass) -> usize {
        0
    }
}

/// Multiplication, division and remainder where two pieces of code must agree,
/// which are too costly to reason about exactly.
///
/// The result is arbitrary, but repeating an operation on the same inputs
/// repeats its result. A rule that holds for this holds for the real operation.
pub mod agreed {
    pub trait Word: Copy {
        fn widen(self) -> u64;
        fn cut(value: u64) -> Self;
    }

    impl Word for u32 {
        fn widen(self) -> u64 {
            u64::from(self)
        }
        fn cut(value: u64) -> Self {
            value as u32
        }
    }

    impl Word for u64 {
        fn widen(self) -> u64 {
            self
        }
        fn cut(value: u64) -> Self {
            value
        }
    }

    type Call = (u8, u64, u64);

    // Only under Kani, where each proof runs alone on one thread.
    // Each of two executions of a four-insn filter can use three arithmetic
    // instructions before RET. Remember non-adjacent calls across both runs.
    // Unrolled without a loop so harnesses keep `#[kani::unwind(n + 1)]`.
    const SLOTS: usize = 6;
    static mut RESULTS: [Option<(Call, u64)>; SLOTS] = [None; SLOTS];
    static mut MEMO: bool = true;

    /// Single-execution proofs do not need repeated calls to agree; skipping the
    /// associative table avoids unnecessary CBMC state-space blowup.
    pub fn disable_memo() {
        // SAFETY: single-threaded proof, set before any arithmetic executes.
        unsafe { MEMO = false }
    }

    fn result<W: Word>(op: u8, a: W, b: W) -> W {
        // SAFETY: single-threaded proof, no reference escapes.
        if !unsafe { MEMO } {
            return W::cut(kani::any());
        }
        let tag = op | ((core::mem::size_of::<W>() as u8) << 2);
        let call = (tag, a.widen(), b.widen());
        macro_rules! check_slot {
            ($i:literal) => {
                // SAFETY: single-threaded proof, no reference escapes.
                match unsafe { RESULTS[$i] } {
                    Some((key, value)) if key == call => return W::cut(value),
                    Some(_) => {}
                    None => {
                        let value = kani::any();
                        unsafe {
                            RESULTS[$i] = Some((call, value));
                        }
                        return W::cut(value);
                    }
                }
            };
        }
        check_slot!(0);
        check_slot!(1);
        check_slot!(2);
        check_slot!(3);
        check_slot!(4);
        check_slot!(5);
        panic!("arithmetic model capacity exceeded");
    }

    pub fn mul<W: Word>(a: W, b: W) -> W {
        result(0, a, b)
    }

    pub fn div<W: Word>(a: W, b: W) -> W {
        assert!(b.widen() != 0, "division by zero");
        result(1, a, b)
    }

    pub fn rem<W: Word>(a: W, b: W) -> W {
        assert!(b.widen() != 0, "remainder by zero");
        result(2, a, b)
    }
}
