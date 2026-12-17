//! Offload-aware GDSF-clock prefix checkpoint tree, 4-page contiguous `PageId` allocator,
//! `compact_ancestor`, and fence-gated physical ID retirement.

use std::collections::{BTreeSet, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::TemperError;
use crate::hash::{PrefixHistory, PrefixKey};

/// Contiguous run alignment for `attn_mpp` (prevents 10-14% scattered-page verify penalty).
pub const CONTIGUOUS_RUN_PAGES: usize = 4;
/// Batch size for coalesced ascending-order page returns.
pub const FREE_SORT_BATCH: usize = 64;

/// Logical KV page identifier indexing all `KV_PAGES` planes on a rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PageId(pub u32);

/// ContinuationPool snapshot row identifier (`0` is reserved for the immutable null row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SnapshotId(pub u32);

/// Unique identifier for a GPU-resident prefix checkpoint node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CheckpointId(pub u64);

/// Monotonic GPU completion fence value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Fence(pub u64);

/// Eviction retention role ordering (`Endpoint < Message < Anchor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum RetentionRole {
    Endpoint = 0,
    Message = 1,
    Anchor = 2,
}

impl RetentionRole {
    #[inline]
    fn gdsf_weight(self) -> f64 {
        match self {
            RetentionRole::Endpoint => 1.0,
            RetentionRole::Message => 4.0,
            RetentionRole::Anchor => 16.0,
        }
    }
}

/// Physical resources retired logically at eviction/compaction, held until `completed_fence >= retire_after`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetiredResources {
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
    pub retire_after: Fence,
}

/// Contiguous 4-page aligned `PageId` allocator.
///
/// Groups free `PageId`s into 4-page aligned runs (`id % 4 == 0`) so multi-page allocations
/// return contiguous aligned blocks for `attn_mpp`, and buffers freed pages into ascending
/// sorted batches of up to 64 blocks to preserve contiguity.
#[derive(Debug, Clone)]
pub struct ContiguousPageAllocator {
    total_pages: u32,
    /// Aligned 4-page run bases (`base % 4 == 0`, meaning `[base, base+1, base+2, base+3]` are all free).
    free_quads: BTreeSet<u32>,
    /// Individual free pages not currently part of a full aligned 4-page quad.
    free_singles: BTreeSet<u32>,
    /// Staging buffer for ascending-order coalescing of freed pages.
    pending_free: Vec<PageId>,
}

impl ContiguousPageAllocator {
    pub fn new(total_pages: u32) -> Self {
        let mut free_quads = BTreeSet::new();
        let mut free_singles = BTreeSet::new();
        let full_quads = total_pages / (CONTIGUOUS_RUN_PAGES as u32);
        for q in 0..full_quads {
            free_quads.insert(q * (CONTIGUOUS_RUN_PAGES as u32));
        }
        for p in (full_quads * (CONTIGUOUS_RUN_PAGES as u32))..total_pages {
            free_singles.insert(p);
        }
        Self {
            total_pages,
            free_quads,
            free_singles,
            pending_free: Vec::new(),
        }
    }

    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    pub fn free_count(&self) -> usize {
        self.free_quads.len() * CONTIGUOUS_RUN_PAGES
            + self.free_singles.len()
            + self.pending_free.len()
    }

    pub fn free_quad_count(&self) -> usize {
        self.free_quads.len()
    }

    /// Flush buffered frees in ascending order, coalescing completed 4-page aligned quads.
    pub fn flush_pending_frees(&mut self) {
        if self.pending_free.is_empty() {
            return;
        }
        self.pending_free.sort_unstable();
        let drained = std::mem::take(&mut self.pending_free);
        for pid in drained {
            debug_assert!(pid.0 < self.total_pages);
            self.free_singles.insert(pid.0);
            let quad_base = pid.0 - (pid.0 % CONTIGUOUS_RUN_PAGES as u32);
            if quad_base + (CONTIGUOUS_RUN_PAGES as u32) <= self.total_pages
                && (0..CONTIGUOUS_RUN_PAGES as u32).all(|off| self.free_singles.contains(&(quad_base + off)))
            {
                for off in 0..CONTIGUOUS_RUN_PAGES as u32 {
                    self.free_singles.remove(&(quad_base + off));
                }
                self.free_quads.insert(quad_base);
            }
        }
    }

    /// Return freed pages to the allocator. Coalesces in ascending order in batches of 64.
    pub fn free_pages(&mut self, pages: impl IntoIterator<Item = PageId>) {
        self.pending_free.extend(pages);
        if self.pending_free.len() >= FREE_SORT_BATCH {
            self.flush_pending_frees();
        }
    }

    /// Allocate `count` pages, prioritizing 4-page aligned contiguous runs.
    pub fn alloc(&mut self, count: usize) -> Option<Vec<PageId>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if self.free_count() < count {
            return None;
        }
        if !self.pending_free.is_empty() {
            self.flush_pending_frees();
        }
        let mut out = Vec::with_capacity(count);

        // 1. Satisfy full 4-page chunks directly from aligned quads.
        while out.len() + CONTIGUOUS_RUN_PAGES <= count {
            if let Some(base) = self.free_quads.pop_first() {
                for off in 0..CONTIGUOUS_RUN_PAGES as u32 {
                    out.push(PageId(base + off));
                }
            } else {
                break;
            }
        }

        // 2. Satisfy remaining (< 4, or if quads exhausted) from singles first, splitting a quad only when needed.
        while out.len() < count {
            if let Some(p) = self.free_singles.pop_first() {
                out.push(PageId(p));
            } else if let Some(base) = self.free_quads.pop_first() {
                let need = (count - out.len()).min(CONTIGUOUS_RUN_PAGES);
                for off in 0..need as u32 {
                    out.push(PageId(base + off));
                }
                for off in (need as u32)..(CONTIGUOUS_RUN_PAGES as u32) {
                    self.free_singles.insert(base + off);
                }
            } else {
                // Rollback shouldn't happen due to free_count check above.
                self.free_pages(out);
                return None;
            }
        }
        Some(out)
    }
}

/// Snapshot row free-list allocator (`1..=total_snapshot_rows`, never returning null row `0`).
#[derive(Debug, Clone)]
pub struct SnapshotAllocator {
    free: BTreeSet<u32>,
    total: u32,
}

impl SnapshotAllocator {
    pub fn new(first_snapshot_row: u32, count: u32) -> Result<Self, TemperError> {
        if first_snapshot_row == 0 {
            return Err(TemperError::Checkpoint(
                "snapshot rows must start >= 1 (row 0 is the immutable null row)".to_string(),
            ));
        }
        let mut free = BTreeSet::new();
        for i in 0..count {
            free.insert(first_snapshot_row + i);
        }
        Ok(Self { free, total: count })
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    pub fn total_count(&self) -> u32 {
        self.total
    }

    pub fn alloc(&mut self) -> Option<SnapshotId> {
        self.free.pop_first().map(SnapshotId)
    }

    pub fn free(&mut self, id: SnapshotId) {
        debug_assert!(id.0 > 0);
        self.free.insert(id.0);
    }
}

/// Immutable GPU-resident prefix checkpoint node inside [`PrefixCheckpointTree`].
#[derive(Debug, Clone)]
pub struct CheckpointNode {
    pub id: CheckpointId,
    pub key: PrefixKey,
    pub bucket_digest: [u8; 16],
    pub parent: Option<CheckpointId>,
    pub children: Vec<CheckpointId>,
    pub tail_pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub role: RetentionRole,
    pub direct_pins: u32,
    pub access_count: u64,
    pub last_touch_tick: u64,
    pub gdsf_priority: f64,
    pub ready_after: Fence,
}

impl CheckpointNode {
    pub fn child_count(&self) -> usize {
        self.children.len()
    }
}

/// Outcome of one GDSF-clock eviction step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvictionAction {
    /// Unpinned leaf removed; both its tail pages and snapshot enter fence-gated retirement.
    LeafRemoved {
        evicted: CheckpointId,
        key: PrefixKey,
        retired_pages: usize,
        retired_snapshot: SnapshotId,
    },
    /// Unpinned single-child ancestor compacted: `tail_pages` transferred to `heir`,
    /// and ONLY the ancestor's `SnapshotId` enters fence-gated retirement.
    AncestorCompacted {
        compacted: CheckpointId,
        key: PrefixKey,
        heir: CheckpointId,
        heir_key: PrefixKey,
        transferred_pages: usize,
        retired_snapshot: SnapshotId,
    },
}

/// Lookup match returned by O(1) bucket scan on [`PrefixCheckpointTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointMatch {
    pub id: CheckpointId,
    pub key: PrefixKey,
    pub snapshot: SnapshotId,
    pub full_page_chain: Vec<PageId>,
}

/// Offload-aware GDSF-clock prefix checkpoint tree managing GPU UMA checkpoints,
/// 4-page contiguous page allocation, `compact_ancestor`, and fence-gated physical ID retirement.
#[derive(Debug)]
pub struct PrefixCheckpointTree {
    page_tokens: u64,
    page_bytes: u64,
    row_bytes: u64,
    next_id: u64,
    tick: u64,
    gdsf_clock: f64,
    completed_fence: Fence,
    nodes: HashMap<CheckpointId, CheckpointNode>,
    by_key: HashMap<PrefixKey, CheckpointId>,
    /// O(1) lookup buckets keyed by aligned 64-token boundary digest.
    buckets: HashMap<[u8; 16], Vec<CheckpointId>>,
    pub pages: ContiguousPageAllocator,
    pub snapshots: SnapshotAllocator,
    retired: VecDeque<RetiredResources>,
}

impl PrefixCheckpointTree {
    pub fn new(
        page_tokens: u64,
        page_bytes: u64,
        row_bytes: u64,
        total_pages: u32,
        first_snapshot_row: u32,
        total_snapshots: u32,
    ) -> Result<Self, TemperError> {
        if !matches!(page_tokens, 16 | 32 | 64 | 128 | 256) {
            return Err(TemperError::Checkpoint(format!(
                "invalid page_tokens {page_tokens}"
            )));
        }
        let snapshots = SnapshotAllocator::new(first_snapshot_row, total_snapshots)?;
        Ok(Self {
            page_tokens,
            page_bytes: page_bytes.max(1),
            row_bytes: row_bytes.max(1),
            next_id: 1,
            tick: 0,
            gdsf_clock: 0.0,
            completed_fence: Fence(0),
            nodes: HashMap::new(),
            by_key: HashMap::new(),
            buckets: HashMap::new(),
            pages: ContiguousPageAllocator::new(total_pages),
            snapshots,
            retired: VecDeque::new(),
        })
    }

    pub fn completed_fence(&self) -> Fence {
        self.completed_fence
    }

    pub fn gdsf_clock(&self) -> f64 {
        self.gdsf_clock
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn pending_retired_count(&self) -> usize {
        self.retired.len()
    }

    pub fn get(&self, id: CheckpointId) -> Option<&CheckpointNode> {
        self.nodes.get(&id)
    }

    pub fn id_for_key(&self, key: &PrefixKey) -> Option<CheckpointId> {
        self.by_key.get(key).copied()
    }

    /// Publish an immutable checkpoint owning `tail_pages` and `snapshot`.
    ///
    /// Strictly validates `tail_pages.len() == consumed / page_tokens - parent_consumed / page_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        &mut self,
        parent: Option<CheckpointId>,
        key: PrefixKey,
        bucket_digest: [u8; 16],
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: RetentionRole,
        ready_after: Fence,
    ) -> Result<CheckpointId, TemperError> {
        if snapshot.0 == 0 {
            return Err(TemperError::Checkpoint(
                "cannot publish checkpoint with null SnapshotId(0)".to_string(),
            ));
        }
        let parent_consumed = if let Some(pid) = parent {
            let pnode = self.nodes.get(&pid).ok_or_else(|| {
                TemperError::Checkpoint(format!("parent checkpoint {pid:?} does not exist"))
            })?;
            if key.consumed_tokens < pnode.key.consumed_tokens {
                return Err(TemperError::Checkpoint(format!(
                    "child consumed_tokens ({}) < parent consumed_tokens ({})",
                    key.consumed_tokens, pnode.key.consumed_tokens
                )));
            }
            pnode.key.consumed_tokens
        } else {
            0
        };

        let expected_tail_pages =
            (key.consumed_tokens / self.page_tokens) - (parent_consumed / self.page_tokens);
        if tail_pages.len() as u64 != expected_tail_pages {
            return Err(TemperError::Checkpoint(format!(
                "tail_pages.len() ({}) != expected ({expected_tail_pages}) for consumed={} parent={parent_consumed} page_tokens={}",
                tail_pages.len(),
                key.consumed_tokens,
                self.page_tokens
            )));
        }

        if let Some(&existing_id) = self.by_key.get(&key) {
            // Existing checkpoint for identical key: keep existing, caller should release duplicate resources.
            return Err(TemperError::Checkpoint(format!(
                "checkpoint for key {:?} already published as {existing_id:?}",
                key
            )));
        }

        self.tick += 1;
        let id = CheckpointId(self.next_id);
        self.next_id += 1;

        let size_units = self.node_size_units(tail_pages.len());
        let priority = self.gdsf_clock + role.gdsf_weight() / size_units;

        let node = CheckpointNode {
            id,
            key,
            bucket_digest,
            parent,
            children: Vec::new(),
            tail_pages,
            snapshot,
            role,
            direct_pins: 0,
            access_count: 1,
            last_touch_tick: self.tick,
            gdsf_priority: priority,
            ready_after,
        };

        if let Some(pid) = parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children.push(id);
            }
        }
        self.by_key.insert(key, id);
        self.buckets.entry(bucket_digest).or_default().push(id);
        self.nodes.insert(id, node);
        Ok(id)
    }

    fn node_size_units(&self, tail_pages_len: usize) -> f64 {
        let bytes = (tail_pages_len as u64)
            .saturating_mul(self.page_bytes)
            .saturating_add(self.row_bytes);
        (bytes as f64 / self.row_bytes as f64).max(1.0)
    }

    /// Pin a checkpoint against leaf eviction and ancestor compaction.
    pub fn pin(&mut self, id: CheckpointId) -> Result<(), TemperError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        node.direct_pins = node
            .direct_pins
            .checked_add(1)
            .ok_or_else(|| TemperError::Checkpoint("pin count overflow".to_string()))?;
        Ok(())
    }

    /// Unpin a checkpoint.
    pub fn unpin(&mut self, id: CheckpointId) -> Result<(), TemperError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        if node.direct_pins == 0 {
            return Err(TemperError::Checkpoint(format!(
                "unpin underflow on checkpoint {id:?}"
            )));
        }
        node.direct_pins -= 1;
        Ok(())
    }

    /// Record reuse of a checkpoint, updating its GDSF-clock priority.
    pub fn touch(&mut self, id: CheckpointId) -> Result<(), TemperError> {
        self.tick += 1;
        let tick = self.tick;
        let clock = self.gdsf_clock;
        let page_bytes = self.page_bytes;
        let row_bytes = self.row_bytes;

        let node = self
            .nodes
            .get_mut(&id)
            .ok_or_else(|| TemperError::Checkpoint(format!("unknown checkpoint {id:?}")))?;
        node.access_count += 1;
        node.last_touch_tick = tick;
        let bytes = (node.tail_pages.len() as u64)
            .saturating_mul(page_bytes)
            .saturating_add(row_bytes);
        let size_units = (bytes as f64 / row_bytes as f64).max(1.0);
        node.gdsf_priority =
            clock + (node.role.gdsf_weight() * (node.access_count as f64)) / size_units;
        Ok(())
    }

    /// Reconstruct the complete ascending page chain from root to `id`.
    pub fn full_page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>, TemperError> {
        let mut segments: Vec<&[PageId]> = Vec::new();
        let mut cursor = Some(id);
        let mut total = 0usize;
        while let Some(cid) = cursor {
            let node = self
                .nodes
                .get(&cid)
                .ok_or_else(|| TemperError::Checkpoint(format!("broken parent link {cid:?}")))?;
            total += node.tail_pages.len();
            segments.push(&node.tail_pages);
            cursor = node.parent;
        }
        let mut chain = Vec::with_capacity(total);
        for seg in segments.into_iter().rev() {
            chain.extend_from_slice(seg);
        }
        Ok(chain)
    }

    /// O(1)-bucket longest-prefix lookup against `history` for checkpoints ready by `completed_fence`.
    pub fn lookup(&self, history: &PrefixHistory) -> Option<CheckpointMatch> {
        self.lookup_up_to(history, history.len() as usize)
    }

    /// O(1)-bucket longest-prefix lookup against `history` capped at `max_consumed` tokens
    /// for checkpoints ready by `completed_fence`.
    pub fn lookup_up_to(
        &self,
        history: &PrefixHistory,
        max_consumed: usize,
    ) -> Option<CheckpointMatch> {
        let max_len = history.len().min(max_consumed as u64);
        if max_len == 0 {
            return None;
        }
        for (_boundary, bucket_digest) in history.bucket_digests_descending(max_len, 0) {
            let Some(candidates) = self.buckets.get(&bucket_digest) else {
                continue;
            };
            let mut best: Option<&CheckpointNode> = None;
            for &cid in candidates {
                let Some(node) = self.nodes.get(&cid) else {
                    continue;
                };
                if node.ready_after > self.completed_fence {
                    continue;
                }
                if node.key.consumed_tokens > max_len {
                    continue;
                }
                if let Some(best_node) = best {
                    if node.key.consumed_tokens <= best_node.key.consumed_tokens {
                        continue;
                    }
                }
                if history.key_at(node.key.consumed_tokens) == Some(node.key) {
                    best = Some(node);
                }
            }
            if let Some(winner) = best {
                let chain = self.full_page_chain(winner.id).ok()?;
                return Some(CheckpointMatch {
                    id: winner.id,
                    key: winner.key,
                    snapshot: winner.snapshot,
                    full_page_chain: chain,
                });
            }
        }
        None
    }

    /// Compact a single-child unpinned ancestor (`direct_pins == 0 && child_count == 1`),
    /// transferring all of its `tail_pages` to its sole `heir` and retiring ONLY its `SnapshotId`
    /// behind `retire_after`.
    pub fn compact_ancestor(
        &mut self,
        ancestor_id: CheckpointId,
        retire_after: Fence,
    ) -> Result<EvictionAction, TemperError> {
        let (key, bucket_digest, parent_id, heir_id, ancestor_pages, ancestor_snapshot, priority) = {
            let node = self.nodes.get(&ancestor_id).ok_or_else(|| {
                TemperError::Checkpoint(format!("unknown ancestor {ancestor_id:?}"))
            })?;
            if node.direct_pins != 0 {
                return Err(TemperError::Checkpoint(format!(
                    "cannot compact pinned ancestor {ancestor_id:?}"
                )));
            }
            if node.children.len() != 1 {
                return Err(TemperError::Checkpoint(format!(
                    "compact_ancestor requires child_count == 1 (got {})",
                    node.children.len()
                )));
            }
            (
                node.key,
                node.bucket_digest,
                node.parent,
                node.children[0],
                node.tail_pages.clone(),
                node.snapshot,
                node.gdsf_priority,
            )
        };

        let transferred_pages = ancestor_pages.len();

        // Prepend ancestor tail_pages onto heir's tail_pages, preserving exact page chain order.
        let heir_key = {
            let heir = self.nodes.get_mut(&heir_id).ok_or_else(|| {
                TemperError::Checkpoint(format!("missing heir {heir_id:?}"))
            })?;
            let mut combined = Vec::with_capacity(ancestor_pages.len() + heir.tail_pages.len());
            combined.extend(ancestor_pages);
            combined.extend_from_slice(&heir.tail_pages);
            heir.tail_pages = combined;
            heir.parent = parent_id;
            heir.key
        };

        // Re-link grandparent -> heir.
        if let Some(gp_id) = parent_id {
            if let Some(gp) = self.nodes.get_mut(&gp_id) {
                if let Some(slot) = gp.children.iter_mut().find(|c| **c == ancestor_id) {
                    *slot = heir_id;
                }
            }
        }

        // Remove ancestor node from maps & lookup buckets.
        self.nodes.remove(&ancestor_id);
        self.by_key.remove(&key);
        self.remove_from_bucket(bucket_digest, ancestor_id);
        self.gdsf_clock = self.gdsf_clock.max(priority);

        // Fence-gate ONLY the ancestor's SnapshotId (pages were conserved on heir!).
        self.enqueue_retired(RetiredResources {
            pages: Vec::new(),
            snapshot: Some(ancestor_snapshot),
            retire_after,
        });

        Ok(EvictionAction::AncestorCompacted {
            compacted: ancestor_id,
            key,
            heir: heir_id,
            heir_key,
            transferred_pages,
            retired_snapshot: ancestor_snapshot,
        })
    }

    /// Evict one victim chosen by GDSF-clock ranking over unpinned leaves and single-child
    /// unpinned ancestors (`direct_pins == 0 && child_count <= 1`).
    ///
    /// Returns `Ok(None)` if no evictable node exists.
    pub fn evict_one(&mut self, retire_after: Fence) -> Result<Option<EvictionAction>, TemperError> {
        let victim_id = self.select_gdsf_victim();
        let Some(vid) = victim_id else {
            return Ok(None);
        };

        let is_single_child_ancestor = self
            .nodes
            .get(&vid)
            .map(|n| n.children.len() == 1)
            .unwrap_or(false);

        if is_single_child_ancestor {
            return Ok(Some(self.compact_ancestor(vid, retire_after)?));
        }

        // Leaf removal.
        let node = self
            .nodes
            .remove(&vid)
            .ok_or_else(|| TemperError::Checkpoint("victim vanished".to_string()))?;
        debug_assert!(node.direct_pins == 0 && node.children.is_empty());

        if let Some(pid) = node.parent {
            if let Some(parent) = self.nodes.get_mut(&pid) {
                parent.children.retain(|&c| c != vid);
            }
        }
        self.by_key.remove(&node.key);
        self.remove_from_bucket(node.bucket_digest, vid);
        self.gdsf_clock = self.gdsf_clock.max(node.gdsf_priority);

        let retired_pages = node.tail_pages.len();
        let retired_snapshot = node.snapshot;
        self.enqueue_retired(RetiredResources {
            pages: node.tail_pages,
            snapshot: Some(retired_snapshot),
            retire_after,
        });

        Ok(Some(EvictionAction::LeafRemoved {
            evicted: vid,
            key: node.key,
            retired_pages,
            retired_snapshot,
        }))
    }

    /// Select the lowest-ranked evictable node by `(RetentionRole, gdsf_priority, last_touch_tick, id)`.
    fn select_gdsf_victim(&self) -> Option<CheckpointId> {
        let mut best: Option<&CheckpointNode> = None;
        for node in self.nodes.values() {
            if node.direct_pins != 0 || node.children.len() > 1 {
                continue;
            }
            let better = match best {
                None => true,
                Some(cur) => {
                    (
                        node.role,
                        node.gdsf_priority.to_bits(),
                        node.last_touch_tick,
                        node.id,
                    ) < (
                        cur.role,
                        cur.gdsf_priority.to_bits(),
                        cur.last_touch_tick,
                        cur.id,
                    )
                }
            };
            if better {
                best = Some(node);
            }
        }
        best.map(|n| n.id)
    }

    fn remove_from_bucket(&mut self, bucket: [u8; 16], id: CheckpointId) {
        if let Some(vec) = self.buckets.get_mut(&bucket) {
            vec.retain(|&x| x != id);
            if vec.is_empty() {
                self.buckets.remove(&bucket);
            }
        }
    }

    /// Explicitly enqueue retired physical resources behind a fence.
    /// Physical IDs are NEVER returned to free pools until `advance_completed(fence)` passes `retire_after`.
    pub fn enqueue_retired(&mut self, res: RetiredResources) {
        if res.retire_after <= self.completed_fence {
            self.release_physical(res);
        } else {
            self.retired.push_back(res);
        }
    }

    /// Advance the GPU completed fence and return all retired physical `PageId`s and `SnapshotId`s
    /// whose `retire_after <= completed_fence` to their free pools.
    pub fn advance_completed(&mut self, completed_fence: Fence) -> usize {
        if completed_fence > self.completed_fence {
            self.completed_fence = completed_fence;
        }
        let mut released_entries = 0usize;
        let mut remaining = VecDeque::new();
        while let Some(res) = self.retired.pop_front() {
            if res.retire_after <= self.completed_fence {
                self.release_physical(res);
                released_entries += 1;
            } else {
                remaining.push_back(res);
            }
        }
        self.retired = remaining;
        released_entries
    }

    fn release_physical(&mut self, res: RetiredResources) {
        if !res.pages.is_empty() {
            self.pages.free_pages(res.pages);
        }
        if let Some(snap) = res.snapshot {
            self.snapshots.free(snap);
        }
    }
}

#[cfg(test)]
mod lookup_up_to_tests {
    use super::*;
    use crate::hash::{OffloadIdentity, StateMode};

    #[test]
    fn lookup_up_to_caps_match_strictly_at_max_consumed() {
        let mut tree = PrefixCheckpointTree::new(16, 4096, 1024, 32, 5, 8).unwrap();
        let id = OffloadIdentity::derive("test-model", StateMode::Ordinary);
        let tokens: Vec<u32> = (0..64).collect();
        let hist = PrefixHistory::new(id, &tokens);

        let p1 = tree.pages.alloc(2).unwrap();
        let s1 = tree.snapshots.alloc().unwrap();
        let cp32 = tree
            .publish(
                None,
                hist.key_at(32).unwrap(),
                hist.bucket_digest_at(32).unwrap(),
                p1,
                s1,
                RetentionRole::Message,
                Fence(0),
            )
            .unwrap();

        let p2 = tree.pages.alloc(2).unwrap();
        let s2 = tree.snapshots.alloc().unwrap();
        let cp64 = tree
            .publish(
                Some(cp32),
                hist.key_at(64).unwrap(),
                hist.bucket_digest_at(64).unwrap(),
                p2,
                s2,
                RetentionRole::Endpoint,
                Fence(0),
            )
            .unwrap();

        assert_eq!(tree.lookup(&hist).unwrap().id, cp64);
        assert_eq!(tree.lookup_up_to(&hist, 64).unwrap().id, cp64);
        // Capping to `prompt_len - 1` (63) skips cp64 and falls back to ancestor cp32!
        assert_eq!(tree.lookup_up_to(&hist, 63).unwrap().id, cp32);
        assert_eq!(tree.lookup_up_to(&hist, 32).unwrap().id, cp32);
        assert!(tree.lookup_up_to(&hist, 31).is_none());
        assert!(tree.lookup_up_to(&hist, 0).is_none());
    }
}
