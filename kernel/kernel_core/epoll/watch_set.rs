//! Fallible epoll registration storage. The index, insertion order and free
//! list share one admitted allocation. No target moves on removal.

use super::{AdmittedVec, EpollWatch, HeapClass, SyscallError, WaitKey, EPOLL_MAX_WATCHES_CEILING};

const NONE: u32 = u32::MAX;
const _: () = assert!(EPOLL_MAX_WATCHES_CEILING < NONE as usize);

/// A slot alone is never sufficient after dropping the instance lock.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WatchId {
    serial: u64,
    slot: u32,
}

impl WatchId {
    pub(super) fn new(serial: u64) -> Self {
        Self { serial, slot: NONE }
    }
}

/// The exact ctl identity, independent of interest, user data and owner tgid.
/// The wait key distinguishes reused fds, except that evdev clients and
/// independent pidfds targeting the same thread group share a wake source and
/// split endpoints may share their underlying object.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct WatchKey {
    pub(super) fd: i32,
    pub(super) wait_key: WaitKey,
    pub(super) write_end: bool,
    pub(super) instance_id: Option<u64>,
}

impl EpollWatch {
    fn key(&self) -> WatchKey {
        WatchKey {
            fd: self.fd,
            wait_key: self.wait_key,
            write_end: self.target.is_write_end(),
            instance_id: self.target.watch_instance_id(),
        }
    }
}

impl WatchKey {
    /// Lossless routing bits for the binary digital search tree. Fold object
    /// IDs into the first word so consecutive fds and repeated uses of a
    /// single fd both branch early. The other words retain both IDs in full.
    fn route(self) -> [u64; 3] {
        let (tag, id) = self.wait_key.encode_tag_id();
        let instance = self.instance_id.unwrap_or(0);
        let flags = u64::from(self.fd as u32)
            | (u64::from(tag) << 32)
            | (u64::from(self.write_end) << 40)
            | (u64::from(self.instance_id.is_some()) << 41);
        [
            flags ^ id.rotate_left(1) ^ instance.rotate_left(2),
            id,
            instance,
        ]
    }
}

struct Slot {
    watch: Option<EpollWatch>,
    child: [u32; 2],
    prev: u32,
    // Next registration in insertion order, or next vacant slot if free.
    next: u32,
}

/// The incoming tree edge. The root has no parent.
enum Link {
    Root,
    Child(u32, usize),
}

pub(super) struct WatchSet {
    slots: AdmittedVec<Slot>,
    root: u32,
    head: u32,
    tail: u32,
    free: u32,
    len: usize,
    #[cfg(test)]
    pub(super) index_visits: usize,
    #[cfg(test)]
    pub(super) order_visits: core::cell::Cell<usize>,
    #[cfg(test)]
    pub(super) fail_growth: bool,
}

impl WatchSet {
    pub(super) fn new() -> Self {
        Self {
            slots: AdmittedVec::new(HeapClass::SocketObject),
            root: NONE,
            head: NONE,
            tail: NONE,
            free: NONE,
            len: 0,
            #[cfg(test)]
            index_visits: 0,
            #[cfg(test)]
            order_visits: core::cell::Cell::new(0),
            #[cfg(test)]
            fail_growth: false,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    fn set_link(&mut self, link: Link, slot: u32) {
        match link {
            Link::Root => self.root = slot,
            Link::Child(parent, side) => self.slots[parent as usize].child[side] = slot,
        }
    }

    /// Each edge fixes one more bit of the requested key. At depth 192
    /// every bit agrees, so even adversarial prefixes have bounded cost.
    /// Compare the complete identity at every node, including the root.
    fn search(&mut self, key: WatchKey) -> (Link, u32) {
        let bits = key.route();
        let mut link = Link::Root;
        let mut at = self.root;
        let mut depth = 0;
        while at != NONE {
            #[cfg(test)]
            {
                self.index_visits += 1;
            }
            let slot = &self.slots[at as usize];
            if slot.watch.as_ref().expect("live tree node").key() == key {
                break;
            }
            let side = ((bits[depth / 64] >> (depth % 64)) & 1) as usize;
            link = Link::Child(at, side);
            at = slot.child[side];
            depth += 1;
        }
        (link, at)
    }

    pub(super) fn try_insert(
        &mut self,
        mut watch: EpollWatch,
        limit: usize,
    ) -> Result<(), (SyscallError, EpollWatch)> {
        let (link, existing) = self.search(watch.key());
        if existing != NONE {
            return Err((SyscallError::EEXIST, watch));
        }
        if self.len >= limit {
            return Err((SyscallError::ENOSPC, watch));
        }
        // Complete the only fallible step before publishing any links. On
        // error the caller drops the returned probe outside both locks.
        let at = if self.free != NONE {
            let at = self.free;
            self.free = self.slots[at as usize].next;
            at
        } else {
            #[cfg(test)]
            if self.fail_growth && self.slots.len() == self.slots.capacity() {
                return Err((SyscallError::ENOMEM, watch));
            }
            let at = self.slots.len() as u32;
            if self
                .slots
                .try_push(Slot {
                    watch: None,
                    child: [NONE; 2],
                    prev: NONE,
                    next: NONE,
                })
                .is_err()
            {
                return Err((SyscallError::ENOMEM, watch));
            }
            at
        };
        watch.watch_id.slot = at;
        self.slots[at as usize] = Slot {
            watch: Some(watch),
            child: [NONE; 2],
            prev: self.tail,
            next: NONE,
        };
        if self.tail == NONE {
            self.head = at;
        } else {
            self.slots[self.tail as usize].next = at;
        }
        self.tail = at;
        self.set_link(link, at);
        self.len += 1;
        Ok(())
    }

    pub(super) fn find_mut(&mut self, key: WatchKey) -> Option<&mut EpollWatch> {
        let (_, at) = self.search(key);
        self.slots.get_mut(at as usize)?.watch.as_mut()
    }

    /// Claims and EFAULT rollback address a stable slot in O(1), rejecting
    /// recycled slots even when the new registration has the same ctl key.
    pub(super) fn get_mut(&mut self, id: WatchId) -> Option<&mut EpollWatch> {
        self.slots
            .get_mut(id.slot as usize)?
            .watch
            .as_mut()
            .filter(|w| w.watch_id == id)
    }

    pub(super) fn remove(&mut self, key: WatchKey) -> Option<EpollWatch> {
        let (incoming, at) = self.search(key);
        if at == NONE {
            return None;
        }

        // Any descendant shares the removed node's routing prefix. Detach
        // one leaf first (it may be a direct child), then promote it without
        // moving its watch, changing its slot, or disturbing insertion order.
        let mut leaf = at;
        let mut leaf_link = None;
        loop {
            let children = self.slots[leaf as usize].child;
            let side = usize::from(children[0] == NONE);
            if children[side] == NONE {
                break;
            }
            #[cfg(test)]
            {
                self.index_visits += 1;
            }
            leaf_link = Some(Link::Child(leaf, side));
            leaf = children[side];
        }
        if let Some(link) = leaf_link {
            self.set_link(link, NONE);
            self.slots[leaf as usize].child = self.slots[at as usize].child;
            self.set_link(incoming, leaf);
        } else {
            self.set_link(incoming, NONE);
        }

        let slot = &mut self.slots[at as usize];
        let (prev, next) = (slot.prev, slot.next);
        let watch = slot.watch.take();
        slot.next = self.free;
        self.free = at;
        if prev == NONE {
            self.head = next;
        } else {
            self.slots[prev as usize].next = next;
        }
        if next == NONE {
            self.tail = prev;
        } else {
            self.slots[next as usize].prev = prev;
        }
        self.len -= 1;
        if self.len == 0 {
            self.slots.clear();
            self.free = NONE;
        }
        watch
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &EpollWatch> {
        self.iter_after(None)
    }

    /// Resume a batched walk in O(1) when its last watch is still present.
    /// If a concurrent deletion invalidated it, seek by monotonic serial.
    pub(super) fn iter_after(&self, last: Option<WatchId>) -> impl Iterator<Item = &EpollWatch> {
        let mut at = self.head;
        if let Some(id) = last {
            if let Some(slot) = self
                .slots
                .get(id.slot as usize)
                .filter(|s| s.watch.as_ref().is_some_and(|w| w.watch_id == id))
            {
                at = slot.next;
            } else {
                while at != NONE {
                    let slot = &self.slots[at as usize];
                    if slot.watch.as_ref().expect("live list node").watch_id > id {
                        break;
                    }
                    at = slot.next;
                }
            }
        }
        core::iter::from_fn(move || {
            let slot = self.slots.get(at as usize)?;
            at = slot.next;
            #[cfg(test)]
            self.order_visits.set(self.order_visits.get() + 1);
            slot.watch.as_ref()
        })
    }

    /// Keep a cursor on the last retained watch so a full batch does not
    /// restart at the head. The caller drops detached probes outside locks.
    pub(super) fn drain_matching(
        &mut self,
        keep_cursor: &mut Option<WatchId>,
        predicate: &mut impl FnMut(&EpollWatch) -> bool,
        drained: &mut [Option<EpollWatch>],
    ) -> usize {
        let mut count = 0;
        while count < drained.len() {
            let key = self.iter_after(*keep_cursor).find_map(|w| {
                if predicate(w) {
                    Some(w.key())
                } else {
                    *keep_cursor = Some(w.watch_id);
                    None
                }
            });
            let Some(key) = key else { break };
            drained[count] = self.remove(key);
            count += 1;
        }
        count
    }
}
