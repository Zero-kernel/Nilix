//! What the helpers need from the kernel, with stand-ins around it.
use super::*;

/// The memory that a helper reaches through a pointer from the program. Nothing
/// is read or written there; each access is recorded, so a rule can judge it.
pub mod program {
    use super::super::Access;
    use super::BPF_STACK_SIZE;

    static mut ACCESSES: [Option<Access>; 3] = [None; 3];
    static mut CONTENT: [u8; BPF_STACK_SIZE] = [0; BPF_STACK_SIZE];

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

    /// The bytes stay at zero in the kernel's copy. Only another active slot
    /// would look at them, and the rules start without one.
    pub unsafe fn copy(from: *const u8, _to: *mut u8, size: usize) {
        record(from as usize, size, false);
    }
}

/// Bytes that no rule looks at. Leaving them alone saves a lot of time, and the
/// slices that these work on are still checked.
trait Bytes {
    /// Stands for `fill(0)`.
    fn forget(&mut self);
    /// Stands for `copy_from_slice`.
    fn forget_like(&mut self, from: &[u8]);
}

impl Bytes for [u8] {
    fn forget(&mut self) {}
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
    fn lookup_copy_cpu_irq(&self, key: &[u8], cpu: u32, out: &mut [u8]) -> bool {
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
    fn ringbuf_commit(&self, _position: u64, _data: &[u8], _flags: u64) {}
    fn ringbuf_commit_irq(&self, _position: u64, _data: &[u8], _flags: u64) {}
    fn ringbuf_discard(&self, _position: u64, _size: u32, _flags: u64) {}
    fn ringbuf_discard_irq(&self, _position: u64, _size: u32, _flags: u64) {}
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

fn default_probe_read_kernel(_into: &mut [u8], _from: u64) -> Result<(), i64> {
    if kani::any() {
        Ok(())
    } else {
        Err(kani::any())
    }
}

fn default_probe_read_user(into: &mut [u8], from: u64) -> Result<(), i64> {
    default_probe_read_kernel(into, from)
}

/// Safe code that gets the destination as a slice, so it cannot leave it.
fn probe_read_str_via(_into: &mut [u8], _from: u64, _read: ProbeReadFn) -> Result<i64, i64> {
    kani::any()
}

/// The fields that the extracted helpers use.
pub struct BpfExecEnv<'a> {
    tail_active: u64,
    tail_ret: u64,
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
}

static mut IRQ_SCRATCH: BpfIrqScratch = BpfIrqScratch::empty();

impl<'a> BpfExecEnv<'a> {
    /// The start of a program, in task context or in an interrupt.
    pub fn start(maps: &'a [Map], irq: bool) -> Self {
        Self {
            tail_active: 0,
            tail_ret: kani::any(),
            maps,
            lookup_slots: mm::AdmittedVec(Vec::new()),
            ringbuf_slots: mm::AdmittedVec(Vec::new()),
            cpu_id: kani::any(),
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
        }
    }

    /// Writes the program's changes back to its maps. No program pointer is used.
    fn flush_lookup_writebacks(&mut self) {}

    /// The buffer that the last lookup returned: its address and size.
    pub fn looked_up(&self) -> Option<(u64, usize)> {
        if self.is_irq_safe() {
            // SAFETY: each proof is single-threaded; the borrow ends here.
            let slot = unsafe { &(*self.irq_scratch).lookup_slots[0] };
            return slot
                .active
                .then(|| (slot.val.as_ptr() as u64, usize::from(slot.val_len)));
        }
        let slot = self.lookup_slots.as_slice().last()?;
        Some((slot.val.0.as_ptr() as u64, slot.val.len()))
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
