//! Ownership of fixed descriptor chains in the small split virtqueues.
//! The device owns the bounce pages from publication to the matching used
//! entry. Abandoning a wait changes the recipient, never this lifetime.
extern crate alloc;
use alloc::collections::VecDeque;
use core::ptr;
use core::sync::atomic::{fence, Ordering};

pub const RING_SIZE: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VringUsedElem {
    pub id: u32,
    pub len: u32,
}

#[repr(C)]
pub struct VringUsed {
    pub flags: u16,
    pub idx: u16,
    pub ring: [VringUsedElem; RING_SIZE],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Owner {
    Free,
    Awaited,
    Detached,
    Returned(u32),
}

/// Each slot owns STRIDE consecutive descriptors starting at slot * STRIDE.
/// Only the awaiting caller consumes Returned, even if a different CPU
/// reaped that reply. Detached sends have no CPU-side reply consumer.
pub struct InFlight<const N: usize, const STRIDE: usize> {
    owners: [Owner; N],
    next_used: u16,
}

impl<const N: usize, const STRIDE: usize> InFlight<N, STRIDE> {
    pub const fn new() -> Self {
        assert!(N > 0 && STRIDE > 0 && N * STRIDE <= RING_SIZE);
        Self {
            owners: [Owner::Free; N],
            next_used: 0,
        }
    }

    /// Reserve before writing DMA memory. Publication is infallible from here.
    pub fn claim(&mut self, detached: bool, reserve: usize) -> Option<usize> {
        let mut free = self
            .owners
            .iter()
            .enumerate()
            .filter(|(_, owner)| **owner == Owner::Free);
        let (slot, _) = free.next()?;
        if reserve > 0 && free.take(reserve).count() < reserve {
            return None;
        }
        self.owners[slot] = if detached {
            Owner::Detached
        } else {
            Owner::Awaited
        };
        Some(slot)
    }

    /// Sleeping waiters never occupy the penultimate slot. A synchronous
    /// metadata caller on one CPU must be able to run even when every sleeping
    /// task has a reply waiting to be copied. The last slot is for closes.
    pub fn fs_slot(&self, sleepable: bool) -> Option<usize> {
        let end = N - 1 - usize::from(sleepable);
        self.owners[..end]
            .iter()
            .position(|owner| *owner == Owner::Free)
    }

    pub fn claim_fs(&mut self, slot: usize) {
        debug_assert!(self.owners[slot] == Owner::Free);
        self.owners[slot] = if slot == N - 1 {
            Owner::Detached
        } else {
            Owner::Awaited
        };
    }

    pub fn can_close(&self) -> bool {
        self.owners[N - 1] == Owner::Free
    }

    pub fn can_claim(&self, reserve: usize) -> bool {
        self.owners
            .iter()
            .filter(|&&owner| owner == Owner::Free)
            .nth(reserve)
            .is_some()
    }

    pub fn take(&mut self, slot: usize) -> Option<usize> {
        let Owner::Returned(len) = self.owners[slot] else {
            return None;
        };
        self.owners[slot] = Owner::Free;
        Some(len as usize)
    }

    pub fn abandon(&mut self, slot: usize) {
        debug_assert!(self.owners[slot] == Owner::Awaited);
        self.owners[slot] = Owner::Detached;
    }

    /// Release a claimed slot that was never published into the avail ring.
    pub fn cancel(&mut self, slot: usize) {
        debug_assert!(matches!(
            self.owners[slot],
            Owner::Awaited | Owner::Detached
        ));
        self.owners[slot] = Owner::Free;
    }

    pub fn is_device_owned(&self, slot: usize) -> bool {
        matches!(self.owners[slot], Owner::Awaited | Owner::Detached)
    }

    /// Consume exactly one snapshot. The caller must retire the queue on
    /// malformed completion, even if an earlier entry of the batch was valid.
    ///
    /// # Safety
    /// `used` is the live DMA used ring for this queue, with a single driver
    /// consumer under the same serialization as allocation and submission.
    pub unsafe fn reap(&mut self, used: *const VringUsed) -> Result<bool, ()> {
        let end = ptr::read_volatile(ptr::addr_of!((*used).idx));
        let count = end.wrapping_sub(self.next_used) as usize;
        if count > N {
            return Err(());
        }
        if count == 0 {
            return Ok(false);
        }
        fence(Ordering::SeqCst);
        while self.next_used != end {
            let pos = self.next_used as usize % RING_SIZE;
            let entry = ptr::read_volatile(ptr::addr_of!((*used).ring[pos]));
            let head = entry.id as usize;
            if head >= N * STRIDE || !head.is_multiple_of(STRIDE) {
                return Err(());
            }
            let owner = &mut self.owners[head / STRIDE];
            *owner = match *owner {
                Owner::Awaited => Owner::Returned(entry.len),
                Owner::Detached => Owner::Free,
                Owner::Free | Owner::Returned(_) => return Err(()),
            };
            self.next_used = self.next_used.wrapping_add(1);
        }
        Ok(true)
    }
}

/// Reserve bounded software overflow space before acquiring a remote
/// handle/reference. Pre-allocated to `MAX_QUEUED` at init so neither reserve
/// nor enqueue performs unbounded heap growth at runtime.
pub struct CleanupQueue<const BYTES: usize, const MAX_QUEUED: usize> {
    frames: VecDeque<[u8; BYTES]>,
    reserved: usize,
}

impl<const BYTES: usize, const MAX_QUEUED: usize> CleanupQueue<BYTES, MAX_QUEUED> {
    pub fn try_new() -> Result<Self, ()> {
        let mut frames = VecDeque::new();
        frames.try_reserve_exact(MAX_QUEUED).map_err(|_| ())?;
        Ok(Self {
            frames,
            reserved: 0,
        })
    }
    pub fn reserve(&mut self) -> Result<(), ()> {
        let total = self.frames.len().checked_add(self.reserved).ok_or(())?;
        if total >= MAX_QUEUED {
            return Err(());
        }
        self.reserved += 1;
        Ok(())
    }
    pub fn cancel(&mut self) {
        if self.reserved > 0 {
            self.reserved -= 1;
        }
    }
    pub fn enqueue(&mut self, frame: [u8; BYTES], refs: usize) -> Result<(), ()> {
        if refs == 0 || self.reserved < refs || self.frames.len() >= MAX_QUEUED {
            return Err(());
        }
        self.reserved -= refs;
        debug_assert!(self.frames.len() < self.frames.capacity());
        self.frames.push_back(frame);
        Ok(())
    }
    pub fn pop(&mut self) -> Option<[u8; BYTES]> {
        self.frames.pop_front()
    }
    pub fn pop_where<F: FnMut(&[u8; BYTES]) -> bool>(
        &mut self,
        mut pred: F,
    ) -> Option<[u8; BYTES]> {
        let pos = self.frames.iter().position(|frame| pred(frame))?;
        self.frames.remove(pos)
    }
    pub fn any<F: FnMut(&[u8; BYTES]) -> bool>(&self, mut pred: F) -> bool {
        self.frames.iter().any(|frame| pred(frame))
    }
}

/// Completion can be checked while a DRM pixel guard is held. The independent
/// poll cap also bounds this fast path if the clock stops during a call.
pub fn gpu_poll_expired(polls: u32, elapsed_ns: u64) -> bool {
    elapsed_ns >= 2_000_000 || polls >= 65_536
}

/// The display pipeline has a single ordered command stream. A command
/// which outlives its caller must still commit its exact resource transition.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GpuCommand {
    Probe,
    Create(u32, u32, u32),
    Unref,
    Attach,
    Scanout(bool),
    Pixels,
}

#[derive(Default)]
pub struct GpuResource {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub attached: bool,
    pub bound: bool,
}

/// Follow-up work after a checked, fenced completion (including late replies).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuCleanup {
    Keep,
    Unref,
    FreeBacking,
}

impl GpuResource {
    pub fn complete(&mut self, cmd: GpuCommand, success: bool) -> GpuCleanup {
        if !success {
            return match cmd {
                // A rejected attachment never transferred ownership.
                GpuCommand::Attach => GpuCleanup::FreeBacking,
                GpuCommand::Scanout(true) | GpuCommand::Pixels => GpuCleanup::Unref,
                // In particular, a failed UNREF leaves all pages pinned.
                _ => GpuCleanup::Keep,
            };
        }
        match cmd {
            GpuCommand::Create(id, width, height) => {
                *self = Self {
                    id,
                    width,
                    height,
                    ..Self::default()
                };
            }
            GpuCommand::Unref => {
                *self = Self::default();
                return GpuCleanup::FreeBacking;
            }
            GpuCommand::Attach => self.attached = true,
            GpuCommand::Scanout(bound) => {
                self.bound = bound;
                if !bound && self.id != 0 {
                    return GpuCleanup::Unref;
                }
            }
            GpuCommand::Probe | GpuCommand::Pixels => {}
        }
        GpuCleanup::Keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delayed_display_state_changes_commit_only_when_acknowledged() {
        let mut gpu = GpuResource::default();
        gpu.complete(GpuCommand::Probe, true);
        gpu.complete(GpuCommand::Create(42, 800, 600), true);
        assert_eq!((gpu.id, gpu.width, gpu.height), (42, 800, 600));
        assert!(!gpu.attached && !gpu.bound);
        gpu.complete(GpuCommand::Attach, true);
        gpu.complete(GpuCommand::Scanout(true), true);
        gpu.complete(GpuCommand::Pixels, true);
        gpu.complete(GpuCommand::Unref, false);
        assert!(gpu.attached && gpu.bound && gpu.id == 42);
        gpu.complete(GpuCommand::Scanout(false), true);
        assert!(gpu.attached && !gpu.bound);
        gpu.complete(GpuCommand::Unref, true);
        assert!(!gpu.attached && !gpu.bound && gpu.id == 0);
    }

    #[test]
    fn gpu_backing_release_requires_rejected_attach_or_confirmed_unref() {
        let mut gpu = GpuResource::default();
        gpu.complete(GpuCommand::Create(1, 1920, 1080), true);
        assert_eq!(
            gpu.complete(GpuCommand::Attach, false),
            GpuCleanup::FreeBacking
        );
        assert!(!gpu.attached);
        assert_eq!(gpu.complete(GpuCommand::Attach, true), GpuCleanup::Keep);
        assert_eq!(
            gpu.complete(GpuCommand::Scanout(true), false),
            GpuCleanup::Unref
        );
        assert_eq!(gpu.complete(GpuCommand::Pixels, false), GpuCleanup::Unref);
        assert_eq!(
            gpu.complete(GpuCommand::Scanout(false), true),
            GpuCleanup::Unref
        );
        assert_eq!(gpu.complete(GpuCommand::Unref, false), GpuCleanup::Keep);
        assert!(gpu.attached);
        assert_eq!(
            gpu.complete(GpuCommand::Unref, true),
            GpuCleanup::FreeBacking
        );
        assert!(!gpu.attached);
    }

    #[test]
    fn cleanup_reservations_cover_full_queues_and_aggregated_lookups() {
        let mut slots = InFlight::<4, 2>::new();
        assert!(slots.can_close());
        slots.claim_fs(3);
        assert!(!slots.can_close());
        assert!(slots.is_device_owned(3));
        for i in 0..2 {
            assert_eq!(slots.fs_slot(true), Some(i));
            slots.claim_fs(i);
        }
        let mut r = ring();
        complete(&mut r, 0, 16);
        complete(&mut r, 2, 16);
        unsafe { slots.reap(&r) }.unwrap();
        assert!(!slots.is_device_owned(0));
        assert!(!slots.is_device_owned(1));
        assert_eq!(slots.fs_slot(true), None);
        assert_eq!(slots.fs_slot(false), Some(2));
        slots.claim_fs(2);
        assert_eq!(slots.fs_slot(false), None);
        let mut q = CleanupQueue::<48, 256>::try_new().unwrap();
        let cap = q.frames.capacity();
        for _ in 0..256 {
            q.reserve().unwrap();
        }
        // Hard cap prevents unbounded queue growth.
        assert!(q.reserve().is_err());
        q.cancel();
        q.reserve().unwrap();
        for i in 0..256 {
            q.enqueue([i as u8; 48], 1).unwrap();
        }
        assert_eq!(q.frames.capacity(), cap);
        assert!(q.enqueue([0; 48], 1).is_err());
        // Deferred release for an active fh can be skipped while another fh drains.
        assert_eq!(q.pop_where(|f| f[0] != 0), Some([1u8; 48]));
        assert_eq!(q.pop(), Some([0u8; 48]));
        for i in 2..256 {
            assert_eq!(q.pop(), Some([i as u8; 48]));
        }
        assert!(q.pop().is_none());
    }

    #[test]
    fn stopped_gpu_clock_returns_with_command_owned_until_one_completion() {
        let mut q = InFlight::<1, 2>::new();
        q.claim(false, 0).unwrap();
        assert!(!q.can_claim(0));
        assert!(gpu_poll_expired(65_536, 0));
        assert!(gpu_poll_expired(1, 2_000_000));
        assert!(!gpu_poll_expired(1, 1_999_999));
        assert_eq!(q.claim(false, 0), None);
        let mut r = ring();
        complete(&mut r, 0, 24);
        unsafe { q.reap(&r) }.unwrap();
        assert_eq!(q.take(0), Some(24));
        assert_eq!(q.take(0), None);
        assert!(q.can_claim(0));
    }

    fn ring() -> VringUsed {
        VringUsed {
            flags: 0,
            idx: 0,
            ring: [VringUsedElem::default(); RING_SIZE],
        }
    }

    fn complete(r: &mut VringUsed, id: u32, len: u32) {
        r.ring[r.idx as usize % RING_SIZE] = VringUsedElem { id, len };
        r.idx = r.idx.wrapping_add(1);
    }

    #[test]
    fn delayed_fsync_does_not_block_later_replies_or_lose_its_slot() {
        let mut q = InFlight::<4, 2>::new();
        let mut r = ring();
        assert_eq!(q.claim(false, 1), Some(0));
        for i in 1..=100 {
            assert_eq!(q.claim(false, 1), Some(1));
            complete(&mut r, 2, i);
            assert_eq!(unsafe { q.reap(&r) }, Ok(true));
            assert_eq!(q.take(0), None);
            assert_eq!(q.take(1), Some(i as usize));
        }
        complete(&mut r, 0, 16);
        unsafe { q.reap(&r) }.unwrap();
        assert_eq!(q.claim(false, 1), Some(1));
        assert_eq!(q.take(0), Some(16));
        assert_eq!(q.claim(false, 1), Some(0));
    }

    #[test]
    fn abandoned_buffer_stays_pinned_until_late_completion() {
        let mut q = InFlight::<1, 2>::new();
        let mut r = ring();
        let slot = q.claim(false, 0).unwrap();
        q.abandon(slot);
        assert_eq!(unsafe { q.reap(&r) }, Ok(false));
        assert_eq!(q.claim(false, 0), None);
        complete(&mut r, 0, 24);
        unsafe { q.reap(&r) }.unwrap();
        assert_eq!(q.take(0), None);
        assert_eq!(q.claim(false, 0), Some(slot));
    }

    #[test]
    fn asynchronous_sends_preserve_a_control_slot_and_handle_index_wrap() {
        let mut q = InFlight::<16, 1>::new();
        let mut r = ring();
        q.next_used = u16::MAX - 2;
        r.idx = q.next_used;
        for i in 0..15 {
            assert_eq!(q.claim(true, 1), Some(i));
        }
        assert_eq!(q.claim(true, 1), None);
        assert_eq!(q.claim(true, 0), Some(15));
        assert_eq!(q.claim(true, 0), None);
        complete(&mut r, 8, 0);
        unsafe { q.reap(&r) }.unwrap();
        assert!(q.can_claim(0));
        assert!(!q.can_claim(2));
        for i in [15, 0, 2] {
            complete(&mut r, i, 0);
        }
        unsafe { q.reap(&r) }.unwrap();
        for i in [0, 2, 8, 15] {
            assert_eq!(q.claim(true, 0), Some(i));
        }
        assert_eq!(q.claim(true, 0), None);
    }

    #[test]
    fn reject_non_heads_unowned_slots_duplicate_entries_and_impossible_jumps() {
        for id in [1, 2, 8, u32::MAX] {
            let mut q = InFlight::<4, 2>::new();
            q.claim(false, 0).unwrap();
            let mut r = ring();
            complete(&mut r, id, 0);
            assert!(unsafe { q.reap(&r) }.is_err());
            assert_eq!(q.take(0), None);
        }
        let mut q = InFlight::<4, 2>::new();
        q.claim(false, 0).unwrap();
        let mut r = ring();
        complete(&mut r, 0, 16);
        complete(&mut r, 0, 32);
        assert!(unsafe { q.reap(&r) }.is_err());
        r.idx = 10;
        assert!(unsafe { q.reap(&r) }.is_err());
    }
}
