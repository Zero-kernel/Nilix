//! What the helpers need from the kernel, with stand-ins around it.
use super::*;

/// The memory that a helper reaches through a pointer from the program. Nothing
/// is read or written there; each access is recorded, so a rule can judge it.
pub mod program {
    use super::super::Access;

    static mut ACCESSES: [Option<Access>; 3] = [None; 3];
    /// As large as the largest map value.
    static mut CONTENT: [u8; 4096] = [0; 4096];
    /// Address and size of the last buffer that was filled with zeros.
    static mut CLEARED: Option<(u64, usize)> = None;

    static mut PROBE_FAILED: bool = false;

    /// A reader may write a prefix before it faults. The pre-clear is
    /// necessary but cannot witness the post-error scrub.
    pub fn dirty(buffer: &[u8], failed: bool) {
        assert!(cleared() == Some((buffer.as_ptr() as u64, buffer.len())));
        // SAFETY: single-threaded proof, one probe per call.
        unsafe {
            CLEARED = None;
            PROBE_FAILED = failed;
        }
    }

    pub fn probe_failed() -> bool {
        // SAFETY: as above.
        unsafe { PROBE_FAILED }
    }

    pub fn clear(buffer: &[u8]) {
        // SAFETY: each proof is single-threaded and keeps no reference.
        unsafe { CLEARED = Some((buffer.as_ptr() as u64, buffer.len())) }
    }

    pub fn cleared() -> Option<(u64, usize)> {
        // SAFETY: as above.
        unsafe { CLEARED }
    }

    /// The last thing cleared is the whole destination of a `write`.
    pub fn is_cleared(size: u64) -> bool {
        cleared() == Some((core::ptr::addr_of!(CONTENT) as u64, size as usize))
    }

    /// Every access so far.
    pub fn accesses() -> [Option<Access>; 3] {
        // SAFETY: each proof is single-threaded and keeps no reference.
        unsafe { ACCESSES }
    }

    fn record(start: usize, size: usize, write: bool) {
        let access = Access {
            start: start as u64,
            size: size as u64,
            write,
        };
        // SAFETY: each proof is single-threaded and keeps no reference.
        unsafe {
            let free = if ACCESSES[0].is_none() {
                0
            } else if ACCESSES[1].is_none() {
                1
            } else {
                2
            };
            assert!(ACCESSES[free].is_none(), "more than three accesses");
            ACCESSES[free] = Some(access);
        }
    }

    // `unsafe` only so that the extracted `unsafe` blocks stay as they are.
    pub unsafe fn read<'a>(from: *const u8, size: usize) -> &'a [u8] {
        record(from as usize, size, false);
        // SAFETY: each proof is single-threaded, and nobody reads the content.
        unsafe { &(&*core::ptr::addr_of!(CONTENT))[..size] }
    }

    pub unsafe fn write<'a>(to: *mut u8, size: usize) -> &'a mut [u8] {
        record(to as usize, size, true);
        // SAFETY: each proof is single-threaded, and no helper asks for two.
        unsafe { &mut (&mut *core::ptr::addr_of_mut!(CONTENT))[..size] }
    }

    /// Writes only the last byte, so that Kani checks the size of the copy. No
    /// rule looks at the bytes.
    pub unsafe fn copy(from: *const u8, to: *mut u8, size: usize) {
        record(from as usize, size, false);
        if size > 0 {
            // SAFETY: this is what the proof checks.
            unsafe { to.add(size - 1).write(0) }
        }
    }
}

/// Bytes that no rule looks at. Leaving them alone saves a lot of time. The
/// slices are still checked, and what is cleared is recorded.
trait Bytes {
    /// Stands for `fill(0)`.
    fn forget(&mut self);
    /// Stands for `copy_from_slice`.
    fn forget_like(&mut self, from: &[u8]);
}

impl Bytes for [u8] {
    fn forget(&mut self) {
        program::clear(self);
    }
    fn forget_like(&mut self, from: &[u8]) {
        assert!(self.len() == from.len());
    }
}

mod mm {
    pub enum HeapClass {
        CoreProcess,
    }

    pub struct AdmittedVec<T>(pub Vec<T>);

    impl AdmittedVec<u8> {
        /// May be refused, like every allocation.
        pub fn try_zeroed(_class: HeapClass, size: usize) -> Result<Self, ()> {
            if kani::any() {
                Ok(Self(vec![0; size]))
            } else {
                Err(())
            }
        }
        /// Copies the size but not the bytes, which no rule looks at.
        pub fn try_copy_from_slice(class: HeapClass, from: &[u8]) -> Result<Self, ()> {
            Self::try_zeroed(class, from.len())
        }
    }

    impl<T> AdmittedVec<T> {
        pub fn len(&self) -> usize {
            self.0.len()
        }
        pub fn as_slice(&self) -> &[T] {
            &self.0
        }
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            &mut self.0
        }
        pub fn try_push(&mut self, value: T) -> Result<(), ()> {
            if kani::any() {
                self.0.push(value);
                Ok(())
            } else {
                Err(())
            }
        }
    }
}

/// How a ring buffer record ended: its map pointer, position and size, and
/// whether it was submitted. Each proof ends at most one.
static mut ENDED: Option<(usize, u64, usize, bool)> = None;

fn end_record(map: usize, position: u64, size: usize, submitted: bool) {
    // SAFETY: each proof is single-threaded and keeps no reference.
    unsafe {
        assert!(ENDED.is_none(), "a record ended twice");
        ENDED = Some((map, position, size, submitted));
    }
}

/// A map that answers anything, but insists on the right sizes.
#[derive(Clone, Copy)]
pub struct Map {
    pub map_type: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub can_write: bool,
}

impl Map {
    fn map_id(&self) -> u32 {
        kani::any()
    }
    fn can_write(&self) -> bool {
        self.can_write
    }
    fn map_type(&self) -> u32 {
        self.map_type
    }
    fn key_size(&self) -> u32 {
        self.key_size
    }
    fn value_size(&self) -> u32 {
        self.value_size
    }
    fn lookup_copy_cpu(&self, key: &[u8], _cpu: u32, out: &mut [u8]) -> bool {
        assert!(key.len() == self.key_size as usize && out.len() == self.value_size as usize);
        kani::any()
    }
    fn lookup_devmap_target_irq(&self, key: &[u8]) -> Option<(u32, u64)> {
        assert_eq!(key.len(), 4);
        kani::any()
    }
    fn lookup_copy_cpu_irq(&self, key: &[u8], cpu: u32, out: &mut [u8]) -> bool {
        if self.map_type == BPF_MAP_TYPE_CPUMAP && out.len() == 4 {
            out.copy_from_slice(&kani::any::<u32>().to_ne_bytes());
        }
        self.lookup_copy_cpu(key, cpu, out)
    }
    fn update_copy_cpu(&self, key: &[u8], _cpu: u32, value: &[u8], _flags: u64) -> i64 {
        assert!(self.can_write);
        assert!(key.len() == self.key_size as usize && value.len() == self.value_size as usize);
        kani::any()
    }
    fn update_copy_cpu_irq(&self, key: &[u8], cpu: u32, value: &[u8], flags: u64) -> i64 {
        self.update_copy_cpu(key, cpu, value, flags)
    }
    fn delete_key(&self, key: &[u8]) -> i64 {
        assert!(self.can_write && key.len() == self.key_size as usize);
        kani::any()
    }
    fn delete_key_irq(&self, key: &[u8]) -> i64 {
        self.delete_key(key)
    }
    fn lookup_tail_call(&self, _index: u32) -> Option<Program> {
        kani::any::<bool>().then(|| Program(kani::any()))
    }
    fn ringbuf_output(&self, _data: &[u8], _flags: u64) -> i64 {
        assert!(self.can_write);
        kani::any()
    }
    fn ringbuf_output_irq(&self, data: &[u8], flags: u64) -> i64 {
        self.ringbuf_output(data, flags)
    }
    fn ringbuf_reserve(&self, _size: u32, _flags: u64) -> Option<u64> {
        assert!(self.can_write);
        kani::any()
    }
    fn ringbuf_reserve_irq(&self, size: u32, flags: u64) -> Option<u64> {
        self.ringbuf_reserve(size, flags)
    }
    fn ringbuf_commit(&self, position: u64, data: &[u8], _flags: u64) {
        end_record(self as *const Self as usize, position, data.len(), true);
    }
    fn ringbuf_commit_irq(&self, position: u64, data: &[u8], _flags: u64) {
        end_record(self as *const Self as usize, position, data.len(), true);
    }
    fn ringbuf_discard(&self, position: u64, size: u32, _flags: u64) {
        end_record(self as *const Self as usize, position, size as usize, false);
    }
    fn ringbuf_discard_irq(&self, position: u64, size: u32, _flags: u64) {
        end_record(self as *const Self as usize, position, size as usize, false);
    }
    fn ringbuf_query(&self, _flags: u64) -> u64 {
        kani::any()
    }
}

/// The target of a tail call.
struct Program(u32);

impl Program {
    fn prog_type(&self) -> u32 {
        self.0
    }
}

type ProbeReadFn = fn(&mut [u8], u64) -> Result<(), i64>;

fn default_probe_read_kernel(into: &mut [u8], _from: u64) -> Result<(), i64> {
    let result: Result<(), i64> = kani::any();
    program::dirty(into, result.is_err());
    result
}

fn default_probe_read_user(into: &mut [u8], from: u64) -> Result<(), i64> {
    default_probe_read_kernel(into, from)
}

/// Safe code that gets the destination as a slice, so it cannot leave it.
fn probe_read_str_via(into: &mut [u8], _from: u64, _read: ProbeReadFn) -> Result<i64, i64> {
    let result: Result<i64, i64> = kani::any();
    program::dirty(into, result.is_err());
    result
}

/// The fields that the extracted helpers use.
pub struct BpfExecEnv<'a> {
    tail_active: u64,
    tail_ret: u64,
    ktime_ns: u64,
    maps: &'a [Map],
    lookup_slots: mm::AdmittedVec<LookupSlot>,
    ringbuf_slots: mm::AdmittedVec<RingbufReserveSlot>,
    cpu_id: u32,
    tail_call_cnt: u32,
    caller_prog_type: u32,
    comm: [u8; 16],
    probe_read_kernel_fn: Option<ProbeReadFn>,
    probe_read_user_fn: Option<ProbeReadFn>,
    pending_tail_target: Option<Program>,
    pending_tail_ctx: [u8; BPF_STATIC_CTX_SIZE],
    irq_scratch: *mut BpfIrqScratch,
    /// Logical value length of the pre-existing `LookupSlot` seeded by `start()`,
    /// whose 1-byte sentinel avoids allocating two 4096-byte symbolic vectors.
    preexisting_val_len: Option<usize>,
}

static mut IRQ_SCRATCH: BpfIrqScratch = BpfIrqScratch::empty();

impl<'a> BpfExecEnv<'a> {
    /// One task-context lookup may already have a pending writeback.
    /// Program reads model zero bytes. One different key byte suffices to
    /// distinguish equal and unequal keys without symbolic large buffers.
    pub fn start(maps: &'a [Map], irq: bool, helper: i32) -> Self {
        let cpu_id = kani::any();
        let mut slots = Vec::new();
        let mut preexisting_val_len = None;
        if !irq
            && matches!(
                helper,
                BPF_FUNC_MAP_LOOKUP_ELEM | BPF_FUNC_MAP_UPDATE_ELEM | BPF_FUNC_MAP_DELETE_ELEM
            )
            && kani::any()
        {
            let map = maps[1];
            let mut key = vec![0; map.key_size as usize];
            if let Some(byte) = key.first_mut() {
                *byte = kani::any();
            }
            // Reuse, update, and delete never inspect existing slot value bytes,
            // and `flush_lookup_writebacks` is a no-op here; a 1-byte sentinel
            // plus `preexisting_val_len` gives a unique non-null heap pointer and
            // exact logical length without two 4096-byte symbolic vectors.
            preexisting_val_len = Some(map.value_size as usize);
            slots.push(LookupSlot {
                map_idx: 1,
                map_id: map.map_id(),
                cpu_id: if kani::any() { cpu_id } else { kani::any() },
                key: mm::AdmittedVec(key),
                val: mm::AdmittedVec(vec![1u8; 1]),
                orig: mm::AdmittedVec(vec![0u8; 1]),
                active: true,
            });
        }
        Self {
            tail_active: 0,
            tail_ret: kani::any(),
            ktime_ns: kani::any(),
            maps,
            lookup_slots: mm::AdmittedVec(slots),
            ringbuf_slots: mm::AdmittedVec(Vec::new()),
            cpu_id,
            tail_call_cnt: kani::any(),
            caller_prog_type: kani::any(),
            comm: kani::any(),
            probe_read_kernel_fn: None,
            probe_read_user_fn: None,
            pending_tail_target: None,
            pending_tail_ctx: [0; BPF_STATIC_CTX_SIZE],
            irq_scratch: if irq {
                core::ptr::addr_of_mut!(IRQ_SCRATCH)
            } else {
                core::ptr::null_mut()
            },
            preexisting_val_len,
        }
    }

    // The redirect helpers' side effects are outside the R0 range proof.
    fn set_xdp_redirect(&self, _kind: u32, _target: u32) {}
    fn set_xdp_redirect_dev_gen(&self, _target: u32, _generation: u64) {}

    /// Independent witness for the entry that predates this instruction.
    pub fn earlier_lookup(&self) -> Option<(u64, bool, bool)> {
        let slot = self.lookup_slots.as_slice().first()?;
        let same_key = slot.key.as_slice().first().copied().unwrap_or(0) == 0;
        Some((
            slot.val.as_slice().as_ptr() as u64,
            same_key,
            slot.cpu_id == self.cpu_id,
        ))
    }

    pub fn pending_writeback(&self) -> bool {
        self.lookup_slots.as_slice()[0].active
    }

    /// Writes the program's changes back to its maps. No program pointer is used.
    fn flush_lookup_writebacks(&mut self) {}

    /// Reserves a record of `size` bytes, as an earlier call would. Returns its
    /// address and its position in the ring buffer.
    pub fn hold_record(&mut self, size: usize) -> (u64, u64) {
        let (map_idx, rec_pos): (usize, u64) = kani::any();
        kani::assume(map_idx < self.maps.len() && size > 0);
        if self.is_irq_safe() {
            kani::assume(size <= BPF_IRQ_RINGBUF_MAX_SIZE);
            // SAFETY: each proof is single-threaded; the borrow ends here.
            let slot = unsafe { &mut (*self.irq_scratch).ringbuf_slots[1] };
            slot.map_idx = map_idx;
            slot.rec_pos = rec_pos;
            slot.len = size as u16;
            slot.active = true;
            return (slot.buf.as_ptr() as u64, rec_pos);
        }
        kani::assume(size <= BPF_MAX_RINGBUF_RESERVE as usize);
        let buf = mm::AdmittedVec(vec![0; size]);
        let address = buf.0.as_ptr() as u64;
        self.ringbuf_slots.0.push(RingbufReserveSlot {
            map_idx,
            rec_pos,
            buf,
            active: true,
        });
        (address, rec_pos)
    }

    /// The record of `hold_record` ended on its own map this way, and its slot
    /// is free again.
    pub fn record_ended(&self, position: u64, size: usize, submitted: bool) -> bool {
        // SAFETY: each proof is single-threaded and keeps no reference.
        let ended = unsafe { ENDED };
        let (map_idx, active) = if self.is_irq_safe() {
            // SAFETY: as above.
            let slot = unsafe { &(*self.irq_scratch).ringbuf_slots[1] };
            (slot.map_idx, slot.active)
        } else {
            let slot = &self.ringbuf_slots.0[0];
            (slot.map_idx, slot.active)
        };
        let expected_map = &self.maps[map_idx] as *const Map as usize;
        !active && ended == Some((expected_map, position, size, submitted))
    }

    /// A tail call goes only to a program of the same type, or of none, and
    /// never happens in an interrupt.
    pub fn tail_call_is_allowed(&self) -> bool {
        match &self.pending_tail_target {
            None => self.tail_active == 0,
            Some(Program(to)) => {
                let from = self.caller_prog_type;
                !self.is_irq_safe() && (from == 0 || *to == 0 || from == *to)
            }
        }
    }

    /// The buffer that the last lookup returned: its address and size.
    pub fn looked_up(&self) -> Option<(u64, usize)> {
        if self.is_irq_safe() {
            // SAFETY: each proof is single-threaded; the borrow ends here.
            let slot = unsafe { &(*self.irq_scratch).lookup_slots[0] };
            return slot
                .active
                .then(|| (slot.val.as_ptr() as u64, usize::from(slot.val_len)));
        }
        let slots = self.lookup_slots.as_slice();
        let slot = slots.last()?;
        let len = if slots.len() == 1 {
            self.preexisting_val_len.unwrap_or_else(|| slot.val.len())
        } else {
            slot.val.len()
        };
        Some((slot.val.0.as_ptr() as u64, len))
    }

    /// The buffer that the last reservation returned: its address and size.
    pub fn reserved(&self) -> Option<(u64, usize)> {
        if self.is_irq_safe() {
            // SAFETY: each proof is single-threaded; the borrow ends here.
            let slot = unsafe { &(*self.irq_scratch).ringbuf_slots[0] };
            return slot
                .active
                .then(|| (slot.buf.as_ptr() as u64, usize::from(slot.len)));
        }
        let slot = self.ringbuf_slots.as_slice().last()?;
        Some((slot.buf.0.as_ptr() as u64, slot.buf.len()))
    }
}

include!(concat!(env!("OUT_DIR"), "/ebpf_call.rs"));
