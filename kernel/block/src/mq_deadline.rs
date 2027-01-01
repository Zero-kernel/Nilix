//! Multi-Queue Deadline I/O Scheduler (`mq-deadline`)
//!
//! Implements Linux `block/mq-deadline.c` elevator + deadline starvation control:
//! - Separate **Read** and **Write** queues per hardware context (`hctx`)
//! - LBA-sorted elevator scan (`C-LOOK`) for sequential disk throughput
//! - Paired FIFO expiration deadlines (`READ_EXPIRE_MS = 500`, `WRITE_EXPIRE_MS = 5000`)
//! - Write-starvation prevention (`WRITES_STARVED = 2` read batches max before forcing writes)
//! - Bounded sequential batching (`FIFO_BATCH = 16`)
//! - Front and back adjacent-LBA request merging (`try_merge`)

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::vec::Vec;
use spin::Mutex;

use crate::BlockError;

/// Default read request expiration deadline in milliseconds (Linux `read_expire = 500`).
pub const READ_EXPIRE_MS: u64 = 500;
/// Default write request expiration deadline in milliseconds (Linux `write_expire = 5000`).
pub const WRITE_EXPIRE_MS: u64 = 5_000;
/// Maximum consecutive read batches before forcing a write batch (Linux `writes_starved = 2`).
pub const WRITES_STARVED: u32 = 2;
/// Maximum contiguous requests dispatched per directional batch (Linux `fifo_batch = 16`).
pub const FIFO_BATCH: u32 = 16;
/// Maximum sectors a single merged request may span (`512 KiB` at 512B sectors).
pub const MAX_MERGED_SECTORS: u32 = 1024;

/// I/O direction handled by `mq-deadline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoDirection {
    Read,
    Write,
}

/// A queued block I/O request descriptor tracked by `mq-deadline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeadlineRequest {
    pub tag: u64,
    pub direction: IoDirection,
    pub sector: u64,
    pub nr_sectors: u32,
    pub expire_ms: u64,
}

impl DeadlineRequest {
    #[inline]
    pub const fn end_sector(&self) -> u64 {
        self.sector.saturating_add(self.nr_sectors as u64)
    }

    #[inline]
    pub const fn checked_end_sector(&self) -> Option<u64> {
        self.sector.checked_add(self.nr_sectors as u64)
    }
}

/// Configurable `mq-deadline` tunables (matching `/sys/block/<dev>/queue/iosched/*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MqDeadlineConfig {
    pub read_expire_ms: u64,
    pub write_expire_ms: u64,
    pub writes_starved: u32,
    pub fifo_batch: u32,
    pub front_merges: bool,
}

impl Default for MqDeadlineConfig {
    fn default() -> Self {
        Self {
            read_expire_ms: READ_EXPIRE_MS,
            write_expire_ms: WRITE_EXPIRE_MS,
            writes_starved: WRITES_STARVED,
            fifo_batch: FIFO_BATCH,
            front_merges: true,
        }
    }
}

#[derive(Default)]
struct DirectionQueue {
    /// Sorted by (sector, insertion sequence). A recycled hardware tag must
    /// never make a lazily pruned FIFO entry refer to a different request.
    by_lba: BTreeMap<(u64, u64), DeadlineRequest>,
    /// FIFO arrival order for O(1) expiration checks.
    fifo: VecDeque<(u64, u64)>,
    /// Last dispatched end-sector for elevator cursor advancement.
    last_sector: u64,
}

impl DirectionQueue {
    #[inline]
    fn is_empty(&self) -> bool {
        self.by_lba.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.by_lba.len()
    }

    /// Clean stale FIFO heads whose entries were already dispatched via elevator scan.
    fn prune_fifo_head(&mut self) {
        while let Some(&key) = self.fifo.front() {
            if self.by_lba.contains_key(&key) {
                break;
            }
            self.fifo.pop_front();
        }
    }

    fn oldest_expired(&mut self, now_ms: u64) -> Option<(u64, u64)> {
        self.prune_fifo_head();
        let &key = self.fifo.front()?;
        let req = self.by_lba.get(&key)?;
        if now_ms >= req.expire_ms {
            Some(key)
        } else {
            None
        }
    }

    fn insert(&mut self, req: DeadlineRequest, seq: u64) {
        let key = (req.sector, seq);
        self.by_lba.insert(key, req);
        self.fifo.push_back(key);
    }

    fn remove_key(&mut self, key: (u64, u64)) -> Option<DeadlineRequest> {
        let req = self.by_lba.remove(&key)?;
        self.last_sector = req.end_sector();
        Some(req)
    }

    /// Pick next request at or after `last_sector` (wrapping around to lowest LBA).
    fn pop_next_elevator(&mut self) -> Option<DeadlineRequest> {
        let key = self
            .by_lba
            .range((self.last_sector, 0)..)
            .next()
            .or_else(|| self.by_lba.iter().next())
            .map(|(&k, _)| k)?;
        self.remove_key(key)
    }

    /// Attempt to merge an incoming request with an existing adjacent request
    /// (back-merge: existing.end == req.sector; front-merge: req.end == existing.sector).
    fn try_merge(&mut self, req: DeadlineRequest, allow_front: bool) -> bool {
        // 1. Back-merge: look for the highest LBA <= req.sector.
        if let Some((&prev_key, prev_req)) =
            self.by_lba.range(..=(req.sector, u64::MAX)).next_back()
        {
            if prev_req.checked_end_sector() == Some(req.sector) {
                if let Some(combined) = prev_req.nr_sectors.checked_add(req.nr_sectors) {
                    if combined <= MAX_MERGED_SECTORS {
                        if let Some(entry) = self.by_lba.get_mut(&prev_key) {
                            entry.nr_sectors = combined;
                            entry.expire_ms = entry.expire_ms.min(req.expire_ms);
                            return true;
                        }
                    }
                }
            }
        }
        // 2. Front-merge: look for an entry starting exactly at req.checked_end_sector().
        if allow_front {
            if let Some(target_start) = req.checked_end_sector() {
                if let Some((&next_key, &next_req)) = self.by_lba.range((target_start, 0)..).next()
                {
                    if next_req.sector == target_start {
                        if let Some(combined) = next_req.nr_sectors.checked_add(req.nr_sectors) {
                            if combined <= MAX_MERGED_SECTORS {
                                let mut merged = next_req;
                                merged.sector = req.sector;
                                merged.nr_sectors = combined;
                                merged.expire_ms = merged.expire_ms.min(req.expire_ms);
                                self.by_lba.remove(&next_key);
                                let new_key = (merged.sector, next_key.1);
                                self.by_lba.insert(new_key, merged);
                                // Update the existing FIFO entry in-place to preserve
                                // deadline ordering and avoid leaving a zombie FIFO entry.
                                if let Some(slot) = self.fifo.iter_mut().find(|k| **k == next_key) {
                                    *slot = new_key;
                                } else {
                                    self.fifo.push_back(new_key);
                                }
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

struct MqDeadlineInner {
    cfg: MqDeadlineConfig,
    reads: DirectionQueue,
    writes: DirectionQueue,
    seq: u64,
    // Hardware tags are unique across both directions within one hctx.
    active_tags: BTreeSet<u64>,
    last_dir: IoDirection,
    batching: u32,
    starved: u32,
    merged_count: u64,
    dispatched_count: u64,
}

impl MqDeadlineInner {
    fn record_dispatch(&mut self, req: DeadlineRequest) -> DeadlineRequest {
        let removed = self.active_tags.remove(&req.tag);
        debug_assert!(removed);
        self.dispatched_count = self.dispatched_count.saturating_add(1);
        req
    }
}

/// Single hardware-context `mq-deadline` scheduler queue.
/// Cache-line padded (`align(64)`) to prevent false sharing across hardware queues.
#[repr(align(64))]
pub struct MqDeadlineQueue {
    inner: Mutex<MqDeadlineInner>,
}

impl MqDeadlineQueue {
    pub fn new(cfg: MqDeadlineConfig) -> Self {
        Self {
            inner: Mutex::new(MqDeadlineInner {
                cfg,
                reads: DirectionQueue::default(),
                writes: DirectionQueue::default(),
                seq: 0,
                active_tags: BTreeSet::new(),
                last_dir: IoDirection::Read,
                batching: 0,
                starved: 0,
                merged_count: 0,
                dispatched_count: 0,
            }),
        }
    }

    /// Enqueue a request at `now_ms`, merging with an adjacent queued request if possible.
    /// Returns `true` only for a merge. Zero-length requests and duplicate active
    /// tags are rejected. Use [`Self::try_enqueue`] to distinguish rejection from insertion.
    pub fn enqueue(
        &self,
        tag: u64,
        direction: IoDirection,
        sector: u64,
        nr_sectors: u32,
        now_ms: u64,
    ) -> bool {
        self.try_enqueue(tag, direction, sector, nr_sectors, now_ms)
            .unwrap_or(false)
    }

    /// On a merge the original request retains its tag and FIFO position.
    /// The caller can immediately reuse the incoming tag. Separate insertions
    /// own their tag until dispatch, even if their LBAs coincide.
    pub fn try_enqueue(
        &self,
        tag: u64,
        direction: IoDirection,
        sector: u64,
        nr_sectors: u32,
        now_ms: u64,
    ) -> Result<bool, BlockError> {
        if nr_sectors == 0 {
            return Err(BlockError::Invalid);
        }
        let mut st = self.inner.lock();
        if st.active_tags.contains(&tag) {
            return Err(BlockError::Busy);
        }
        let expire_ms = match direction {
            IoDirection::Read => now_ms.saturating_add(st.cfg.read_expire_ms),
            IoDirection::Write => now_ms.saturating_add(st.cfg.write_expire_ms),
        };
        let req = DeadlineRequest {
            tag,
            direction,
            sector,
            nr_sectors,
            expire_ms,
        };
        let allow_front = st.cfg.front_merges;
        let st = &mut *st;
        let q = match direction {
            IoDirection::Read => &mut st.reads,
            IoDirection::Write => &mut st.writes,
        };
        if q.try_merge(req, allow_front) {
            st.merged_count = st.merged_count.saturating_add(1);
            return Ok(true);
        }
        // Never wrap a sequence onto a live or stale FIFO key.
        st.seq = st.seq.checked_add(1).ok_or(BlockError::TooLarge)?;
        q.insert(req, st.seq);
        st.active_tags.insert(tag);
        Ok(false)
    }

    /// Select and remove the next request to dispatch to the hardware driver at `now_ms`.
    pub fn dispatch_next(&self, now_ms: u64) -> Option<DeadlineRequest> {
        let mut st = self.inner.lock();
        if st.reads.is_empty() && st.writes.is_empty() {
            st.batching = 0;
            return None;
        }

        // 1. Continue an active directional batch if under `fifo_batch` and the same
        //    direction still has work (unless the opposite direction has expired!).
        let continue_batch = st.batching > 0 && st.batching < st.cfg.fifo_batch;
        if continue_batch {
            let opp_expired = match st.last_dir {
                IoDirection::Read => st.writes.oldest_expired(now_ms).is_some(),
                IoDirection::Write => st.reads.oldest_expired(now_ms).is_some(),
            };
            let same_has_work = match st.last_dir {
                IoDirection::Read => !st.reads.is_empty(),
                IoDirection::Write => !st.writes.is_empty(),
            };
            if same_has_work && !opp_expired {
                let req = match st.last_dir {
                    IoDirection::Read => st.reads.pop_next_elevator(),
                    IoDirection::Write => st.writes.pop_next_elevator(),
                };
                if let Some(r) = req {
                    st.batching += 1;
                    return Some(st.record_dispatch(r));
                }
            }
        }

        // 2. Start a new batch: check starvation & FIFO expiration deadlines.
        let read_expired = st.reads.oldest_expired(now_ms);
        let write_expired = st.writes.oldest_expired(now_ms);

        let chosen_dir = if !st.reads.is_empty() && !st.writes.is_empty() {
            if st.starved >= st.cfg.writes_starved {
                // Force a write batch to prevent write starvation.
                IoDirection::Write
            } else if read_expired.is_some() {
                IoDirection::Read
            } else if write_expired.is_some() {
                IoDirection::Write
            } else {
                // Reads have priority until `writes_starved` batches have run.
                IoDirection::Read
            }
        } else if !st.reads.is_empty() {
            IoDirection::Read
        } else {
            IoDirection::Write
        };

        let req = match chosen_dir {
            IoDirection::Read => {
                if !st.writes.is_empty() {
                    st.starved = st.starved.saturating_add(1);
                }
                if let Some(exp_key) = read_expired {
                    st.reads.remove_key(exp_key)
                } else {
                    st.reads.pop_next_elevator()
                }
            }
            IoDirection::Write => {
                st.starved = 0;
                if let Some(exp_key) = write_expired {
                    st.writes.remove_key(exp_key)
                } else {
                    st.writes.pop_next_elevator()
                }
            }
        }?;

        st.last_dir = chosen_dir;
        st.batching = 1;
        Some(st.record_dispatch(req))
    }

    /// Snapshot `(pending_reads, pending_writes, merged_count, dispatched_count)`.
    pub fn stats(&self) -> (usize, usize, u64, u64) {
        let st = self.inner.lock();
        (
            st.reads.len(),
            st.writes.len(),
            st.merged_count,
            st.dispatched_count,
        )
    }
}

/// Multi-queue `mq-deadline` scheduler spanning `num_queues` hardware contexts (`hctx`).
pub struct MqDeadlineScheduler {
    queues: Vec<MqDeadlineQueue>,
}

impl MqDeadlineScheduler {
    pub fn new(num_queues: usize, cfg: MqDeadlineConfig) -> Self {
        let count = num_queues.max(1);
        let mut queues = Vec::with_capacity(count);
        for _ in 0..count {
            queues.push(MqDeadlineQueue::new(cfg));
        }
        Self { queues }
    }

    #[inline]
    pub fn num_queues(&self) -> usize {
        self.queues.len()
    }

    #[inline]
    pub fn queue_for_cpu(&self, cpu_id: usize) -> &MqDeadlineQueue {
        &self.queues[cpu_id % self.queues.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recycled_tag_at_same_lba_does_not_hide_expired_fifo_head() {
        let q = MqDeadlineQueue::new(MqDeadlineConfig {
            fifo_batch: 1,
            ..Default::default()
        });
        assert!(!q.enqueue(0, IoDirection::Write, 100, 8, 0));
        assert!(!q.enqueue(1, IoDirection::Write, 500, 8, 1));
        assert_eq!(q.dispatch_next(10).unwrap().tag, 0);
        // The stale (100, first sequence) is still at the FIFO head.
        assert!(!q.enqueue(0, IoDirection::Write, 100, 8, 4900));
        assert!(!q.enqueue(2, IoDirection::Read, 50, 8, 4900));
        assert_eq!(q.dispatch_next(5001).unwrap().tag, 1);
        assert_eq!(q.dispatch_next(5001).unwrap().tag, 2);
        assert_eq!(q.dispatch_next(5001).unwrap().tag, 0);
        assert_eq!(q.stats(), (0, 0, 0, 4));
    }

    #[test]
    fn active_tag_and_merge_checks_preserve_queued_requests() {
        let q = MqDeadlineQueue::new(MqDeadlineConfig::default());
        assert!(!q.enqueue(0, IoDirection::Read, 10, 0, 0));
        assert_eq!(q.stats(), (0, 0, 0, 0));
        assert_eq!(q.try_enqueue(0, IoDirection::Read, 10, 2, 0), Ok(false));
        assert_eq!(
            q.try_enqueue(0, IoDirection::Read, 10, 1, 1),
            Err(BlockError::Busy)
        );
        assert_eq!(
            q.try_enqueue(0, IoDirection::Write, 20, 1, 1),
            Err(BlockError::Busy)
        );
        assert!(!q.enqueue(1, IoDirection::Read, 8, 1, 2));
        // A front merge must preserve both live requests now starting at 8.
        assert!(q.enqueue(2, IoDirection::Read, 8, 2, 3));
        assert_eq!(
            q.try_enqueue(1, IoDirection::Read, 12, 2, 4),
            Err(BlockError::Busy)
        );
        assert_eq!(q.try_enqueue(2, IoDirection::Read, 50, 2, 4), Ok(false));
        let merged = q.dispatch_next(501).unwrap();
        assert_eq!((merged.tag, merged.sector, merged.nr_sectors), (0, 8, 4));
        assert_eq!(q.dispatch_next(501).unwrap().tag, 2);
        assert_eq!(q.dispatch_next(501).unwrap().tag, 1);
        assert_eq!(q.stats(), (0, 0, 1, 3));
        // A tag dispatched by the batch path can be reused as well.
        assert_eq!(q.try_enqueue(2, IoDirection::Read, 50, 1, 502), Ok(false));
        q.inner.lock().seq = u64::MAX;
        assert_eq!(
            q.try_enqueue(3, IoDirection::Read, 60, 1, 502),
            Err(BlockError::TooLarge)
        );
        assert_eq!(q.dispatch_next(502).unwrap().tag, 2);
        assert!(q.dispatch_next(502).is_none());
    }

    #[test]
    fn mq_deadline_merges_sorts_and_prevents_write_starvation() {
        let cfg = MqDeadlineConfig {
            read_expire_ms: 500,
            write_expire_ms: 5_000,
            writes_starved: 2,
            fifo_batch: 2,
            front_merges: true,
        };
        let sched = MqDeadlineScheduler::new(4, cfg);
        let q = sched.queue_for_cpu(1);

        // Enqueue out-of-order reads + an adjacent back-merge and front-merge.
        assert!(!q.enqueue(1, IoDirection::Read, 100, 8, 10));
        assert!(q.enqueue(2, IoDirection::Read, 108, 8, 11)); // back-merges into tag 1 -> 16 sectors
        assert!(q.enqueue(3, IoDirection::Read, 92, 8, 12)); // front-merges -> sector 92, 24 sectors
        assert!(!q.enqueue(4, IoDirection::Read, 200, 4, 13));
        assert!(!q.enqueue(5, IoDirection::Read, 300, 4, 14));
        assert!(!q.enqueue(6, IoDirection::Read, 400, 4, 15));
        assert!(!q.enqueue(7, IoDirection::Read, 500, 4, 16));
        assert!(!q.enqueue(10, IoDirection::Write, 50, 8, 10));

        // Batch 1 (2 reads in ascending LBA order): sector 92 (merged 24), sector 200.
        let r1 = q.dispatch_next(20).expect("r1");
        assert_eq!(r1.direction, IoDirection::Read);
        assert_eq!((r1.sector, r1.nr_sectors), (92, 24));
        let r2 = q.dispatch_next(20).expect("r2");
        assert_eq!(r2.sector, 200);

        // Batch 2 (2 more reads): sector 300, sector 400. Now writes_starved == 2!
        let r3 = q.dispatch_next(20).expect("r3");
        assert_eq!(r3.sector, 300);
        let r4 = q.dispatch_next(20).expect("r4");
        assert_eq!(r4.sector, 400);

        // Next batch MUST dispatch the waiting write (tag 10) even though read sector 500 remains!
        let w1 = q.dispatch_next(20).expect("w1 prevents write starvation");
        assert_eq!(w1.direction, IoDirection::Write);
        assert_eq!(w1.tag, 10);

        // Remaining read dispatches cleanly.
        let r5 = q.dispatch_next(20).expect("r5");
        assert_eq!(r5.sector, 500);
        assert_eq!(q.dispatch_next(20), None);

        let (_, _, merged, dispatched) = q.stats();
        assert_eq!(merged, 2);
        assert_eq!(dispatched, 6);
    }

    #[test]
    fn mq_deadline_expired_write_preempts_fresh_reads() {
        let q = MqDeadlineQueue::new(MqDeadlineConfig::default());
        assert!(!q.enqueue(1, IoDirection::Write, 1000, 8, 0)); // expires at 5000ms
        assert!(!q.enqueue(2, IoDirection::Read, 10, 8, 4900)); // expires at 5400ms
                                                                // At t = 5100ms, the write is expired while the read is fresh -> write MUST dispatch!
        let d = q.dispatch_next(5100).expect("expired write");
        assert_eq!(d.direction, IoDirection::Write);
        assert_eq!(d.tag, 1);
    }

    #[test]
    fn mq_deadline_front_merge_preserves_fifo_and_blocks_u64_max_wrap() {
        let q = MqDeadlineQueue::new(MqDeadlineConfig::default());
        // Request near u64::MAX must NOT falsely merge with u64::MAX.
        assert!(!q.enqueue(1, IoDirection::Read, u64::MAX - 4, 8, 0));
        assert!(!q.enqueue(2, IoDirection::Read, u64::MAX, 1, 0));
        assert_eq!(q.dispatch_next(0).unwrap().tag, 1);
        assert_eq!(q.dispatch_next(0).unwrap().tag, 2);

        // Front-merge preserves earlier FIFO position without leaving zombie entries.
        let q2 = MqDeadlineQueue::new(MqDeadlineConfig::default());
        assert!(!q2.enqueue(10, IoDirection::Read, 200, 8, 0)); // expires at 500ms
        assert!(!q2.enqueue(11, IoDirection::Read, 50, 8, 100)); // expires at 600ms
        assert!(q2.enqueue(12, IoDirection::Read, 192, 8, 200)); // front-merges into tag 10
                                                                 // At t = 550ms, merged tag 10 (at sector 192) is expired and MUST beat tag 11!
        let first = q2.dispatch_next(550).expect("expired front-merged request");
        assert_eq!((first.tag, first.sector, first.nr_sectors), (10, 192, 16));
        let second = q2.dispatch_next(550).expect("second request");
        assert_eq!(second.tag, 11);
    }
}
