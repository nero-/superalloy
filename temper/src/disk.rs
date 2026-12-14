//! `F_NOCACHE` NVMe `DiskStore` with exclusive `flock` directory ownership, O(1) hash-bucket
//! disk index, compact startup catalog reload (`#750`), urgent-vs-background worker queues,
//! gated write waves, leaf-first LRU eviction, and clean event-driven shutdown drain (`#958`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use superalloy_flux::{FlockGuard, FlockMode};

use crate::error::TemperError;
use crate::hash::{CacheGeometry, OffloadIdentity, PrefixHistory, PrefixKey};
use crate::record::{
    read_compact_catalog, read_record_header, read_record_verified, write_compact_catalog,
    write_record_atomic, CatalogEntry, CheckpointPayload, RecordHeader,
};

/// Default maximum pages copied per coalesced I/O wave.
pub const DEFAULT_MAX_WAVE_PAGES: usize = 64;

/// Configuration for a local `F_NOCACHE` NVMe `DiskStore`.
#[derive(Debug, Clone)]
pub struct DiskStoreConfig {
    pub base_dir: PathBuf,
    pub disk_limit_bytes: u64,
    pub max_wave_pages: usize,
    pub max_inflight_writes: usize,
}

/// Disk index node tracked in O(1) hash buckets on the worker/coordinator side.
#[derive(Debug, Clone)]
pub struct DiskNode {
    pub key: PrefixKey,
    pub parent_key: Option<PrefixKey>,
    pub bucket_digest: [u8; 16],
    pub tail_page_count: u64,
    pub file_len: u64,
    pub has_row: bool,
    pub committed: bool,
    pub pins: u32,
    pub children: Vec<PrefixKey>,
    pub last_touch_tick: u64,
    pub header: Option<RecordHeader>,
}

/// Result of an O(1) disk index lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskLookupHit {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    /// Ascending chain of committed record keys from stopping parent to endpoint.
    pub chain: Vec<PrefixKey>,
    /// Number of leading pages in `chain[0]` already covered by the GPU resident ancestor.
    pub skip_leading_pages: usize,
    /// Total tail pages that must be restored into fresh `PageId`s.
    pub restore_pages: usize,
    /// Estimated total bytes to read from NVMe.
    pub transfer_bytes: u64,
}

/// Work items submitted to the background disk I/O thread.
enum DiskJob {
    ReadChain {
        req_id: u64,
        endpoint_key: PrefixKey,
        chain: Vec<PrefixKey>,
        skip_leading_pages: usize,
    },
    WriteRecord {
        key: PrefixKey,
        parent_key: Option<PrefixKey>,
        bucket_digest: [u8; 16],
        payload: CheckpointPayload,
    },
    UnlinkRecord {
        key: PrefixKey,
    },
}

/// Completion events emitted by the background disk I/O thread.
#[derive(Debug)]
pub enum DiskEvent {
    Stored {
        key: PrefixKey,
        header: RecordHeader,
        file_len: u64,
        has_row: bool,
    },
    StoreFailed {
        key: PrefixKey,
        error: String,
    },
    Fetched {
        req_id: u64,
        endpoint_key: PrefixKey,
        payload: CheckpointPayload,
    },
    FetchFailed {
        req_id: u64,
        endpoint_key: PrefixKey,
        error: String,
    },
    Unlinked {
        key: PrefixKey,
    },
}

/// Two-priority job queue ensuring urgent restores always preempt background write waves.
#[derive(Default)]
struct QueueState {
    urgent: VecDeque<DiskJob>,
    background: VecDeque<DiskJob>,
    draining: bool,
    closed: bool,
}

struct SharedQueue {
    state: Mutex<QueueState>,
    cv: Condvar,
}

impl SharedQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
        }
    }

    fn push_urgent(&self, job: DiskJob) -> Result<(), TemperError> {
        let mut st = self.state.lock().unwrap();
        if st.closed || st.draining {
            return Err(TemperError::DiskStore("disk worker is shutting down".to_string()));
        }
        st.urgent.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn push_background(&self, job: DiskJob) -> Result<(), TemperError> {
        let mut st = self.state.lock().unwrap();
        if st.closed || st.draining {
            return Err(TemperError::DiskStore("disk worker is shutting down".to_string()));
        }
        st.background.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn begin_drain(&self) {
        let mut st = self.state.lock().unwrap();
        st.draining = true;
        self.cv.notify_all();
    }

    fn force_close(&self) {
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        st.urgent.clear();
        st.background.clear();
        self.cv.notify_all();
    }

    fn pop_next(&self) -> Option<DiskJob> {
        let mut st = self.state.lock().unwrap();
        loop {
            if st.closed {
                return None;
            }
            if let Some(job) = st.urgent.pop_front() {
                return Some(job);
            }
            if let Some(job) = st.background.pop_front() {
                return Some(job);
            }
            if st.draining {
                return None;
            }
            st = self.cv.wait(st).unwrap();
        }
    }
}

/// Statistics tracked by [`DiskStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskStoreStats {
    pub committed_records: usize,
    pub inflight_writes: usize,
    pub inflight_reads: usize,
    pub used_bytes: u64,
    pub limit_bytes: u64,
    pub loaded_from_compact_catalog: bool,
    pub evicted_records: u64,
}

/// Local `F_NOCACHE` NVMe prefix-cache store with exclusive directory lock, O(1) bucket index,
/// compact startup catalog, prioritized background I/O worker, and clean shutdown drain.
pub struct DiskStore {
    namespace_dir: PathBuf,
    identity: OffloadIdentity,
    geometry: CacheGeometry,
    disk_limit_bytes: u64,
    max_inflight_writes: usize,
    /// Open directory `.lock` file kept alive with an exclusive `flock` for the lifetime of the store.
    /// Dropping `_lock_file` closes the sole fd for this open file description, releasing the lock.
    _lock_file: File,
    tick: u64,
    used_bytes: u64,
    inflight_writes: usize,
    inflight_reads: usize,
    evicted_records: u64,
    loaded_from_compact_catalog: bool,
    nodes: HashMap<PrefixKey, DiskNode>,
    /// O(1) lookup buckets keyed by aligned 64-token boundary digest.
    buckets: HashMap<[u8; 16], Vec<PrefixKey>>,
    queue: Arc<SharedQueue>,
    event_rx: mpsc::Receiver<DiskEvent>,
    worker: Option<JoinHandle<()>>,
}

impl DiskStore {
    /// Open (or create) a locked namespace directory under `config.base_dir`, reload committed
    /// records from the compact startup catalog (or fall back to scanning `.ckpt` headers and
    /// pruning orphans), and spawn the `F_NOCACHE` background I/O worker thread.
    pub fn open(
        config: DiskStoreConfig,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    ) -> Result<Self, TemperError> {
        geometry.validate()?;
        if config.disk_limit_bytes == 0 {
            return Err(TemperError::DiskStore(
                "disk_limit_bytes must be > 0".to_string(),
            ));
        }

        let namespace_dir = config.base_dir.join(geometry.namespace_dir_name(identity));
        fs::create_dir_all(&namespace_dir)
            .map_err(|e| TemperError::io("create disk namespace dir", e))?;

        // Acquire exclusive non-blocking advisory flock on `.lock` before scanning or modifying files.
        let lock_path = namespace_dir.join(".lock");
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| TemperError::io("open namespace .lock", e))?;
        {
            let maybe = FlockGuard::try_lock(&lock_file, FlockMode::Exclusive)?;
            if let Some(guard) = maybe {
                // Keep lock held across struct lifetime without self-reference by forgetting RAII
                // and releasing explicitly in `Drop` (or OS releases on fd close).
                std::mem::forget(guard);
            } else {
                return Err(TemperError::DiskStore(format!(
                    "namespace directory `{}` is already locked by another process",
                    namespace_dir.display()
                )));
            }
        }

        // Remove stale `.tmp` files from any crashed writer.
        cleanup_stale_tmp_files(&namespace_dir)?;

        // Try compact startup catalog first (#750), falling back to full `.ckpt` header scan.
        let layout_fp = geometry.layout_fingerprint();
        let (entries, loaded_from_compact_catalog) =
            match read_compact_catalog(&namespace_dir, identity, layout_fp)? {
                Some(entries) => (entries, true),
                None => (scan_and_prune_directory(&namespace_dir, identity, layout_fp)?, false),
            };

        let mut nodes: HashMap<PrefixKey, DiskNode> = HashMap::new();
        let mut buckets: HashMap<[u8; 16], Vec<PrefixKey>> = HashMap::new();
        let mut used_bytes = 0u64;
        let mut tick = 0u64;

        for entry in entries {
            tick += 1;
            used_bytes = used_bytes.saturating_add(entry.file_len);
            let k = entry.header.key;
            let bd = entry.header.bucket_digest;
            let parent_key = entry.header.parent_key;
            let tail_page_count = entry.header.tail_page_count;
            nodes.insert(
                k,
                DiskNode {
                    key: k,
                    parent_key,
                    bucket_digest: bd,
                    tail_page_count,
                    file_len: entry.file_len,
                    has_row: entry.has_row,
                    committed: true,
                    pins: 0,
                    children: Vec::new(),
                    last_touch_tick: tick,
                    header: Some(entry.header),
                },
            );
            buckets.entry(bd).or_default().push(k);
        }

        // Rebuild parent -> children edges and prune any orphans (missing parent).
        prune_orphans_and_link(&namespace_dir, &mut nodes, &mut buckets, &mut used_bytes);

        let queue = Arc::new(SharedQueue::new());
        let (event_tx, event_rx) = mpsc::channel();
        let worker_queue = Arc::clone(&queue);
        let worker_dir = namespace_dir.clone();
        let worker_geo = geometry.clone();
        let max_wave_pages = config.max_wave_pages.max(1);

        let worker = thread::Builder::new()
            .name("temper-disk-io".to_string())
            .spawn(move || {
                disk_worker_loop(
                    worker_queue,
                    event_tx,
                    worker_dir,
                    identity,
                    worker_geo,
                    max_wave_pages,
                );
            })
            .map_err(|e| TemperError::io("spawn temper-disk-io thread", e))?;

        Ok(Self {
            namespace_dir,
            identity,
            geometry,
            disk_limit_bytes: config.disk_limit_bytes,
            max_inflight_writes: config.max_inflight_writes.max(1),
            _lock_file: lock_file,
            tick,
            used_bytes,
            inflight_writes: 0,
            inflight_reads: 0,
            evicted_records: 0,
            loaded_from_compact_catalog,
            nodes,
            buckets,
            queue,
            event_rx,
            worker: Some(worker),
        })
    }

    pub fn namespace_dir(&self) -> &Path {
        &self.namespace_dir
    }

    pub fn geometry(&self) -> &CacheGeometry {
        &self.geometry
    }

    pub fn identity(&self) -> OffloadIdentity {
        self.identity
    }

    pub fn stats(&self) -> DiskStoreStats {
        let committed_records = self.nodes.values().filter(|n| n.committed).count();
        DiskStoreStats {
            committed_records,
            inflight_writes: self.inflight_writes,
            inflight_reads: self.inflight_reads,
            used_bytes: self.used_bytes,
            limit_bytes: self.disk_limit_bytes,
            loaded_from_compact_catalog: self.loaded_from_compact_catalog,
            evicted_records: self.evicted_records,
        }
    }

    /// O(1) hash-bucket lookup across committed disk checkpoints deeper than `resident_consumed`.
    pub fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<DiskLookupHit> {
        let max_len = history.len();
        if max_len <= resident_consumed {
            return None;
        }
        let page_tokens = self.geometry.page_tokens;

        for (_boundary, bucket_digest) in history.bucket_digests_descending(max_len, resident_consumed)
        {
            let candidates = self.buckets.get(&bucket_digest)?.clone();
            let mut best_key: Option<PrefixKey> = None;
            for key in candidates {
                let Some(node) = self.nodes.get(&key) else {
                    continue;
                };
                if !node.committed || !node.has_row {
                    continue;
                }
                if key.consumed_tokens <= resident_consumed || key.consumed_tokens > max_len {
                    continue;
                }
                if let Some(prev) = best_key {
                    if key.consumed_tokens <= prev.consumed_tokens {
                        continue;
                    }
                }
                if history.key_at(key.consumed_tokens) == Some(key) {
                    best_key = Some(key);
                }
            }

            if let Some(endpoint_key) = best_key {
                if let Some(hit) = self.build_feasible_chain(endpoint_key, resident_consumed, page_tokens) {
                    self.tick += 1;
                    let t = self.tick;
                    for &ck in &hit.chain {
                        if let Some(n) = self.nodes.get_mut(&ck) {
                            n.last_touch_tick = t;
                        }
                    }
                    return Some(hit);
                }
            }
        }
        None
    }

    fn build_feasible_chain(
        &self,
        endpoint_key: PrefixKey,
        resident_consumed: u64,
        page_tokens: u64,
    ) -> Option<DiskLookupHit> {
        let mut rev_chain = Vec::new();
        let mut cursor = Some(endpoint_key);
        let mut stopping_parent_consumed = 0u64;
        let mut total_chain_pages = 0u64;

        while let Some(k) = cursor {
            let node = self.nodes.get(&k)?;
            if !node.committed {
                return None;
            }
            rev_chain.push(k);
            total_chain_pages += node.tail_page_count;
            match node.parent_key {
                None => {
                    stopping_parent_consumed = 0;
                    break;
                }
                Some(pk) if pk.consumed_tokens <= resident_consumed => {
                    stopping_parent_consumed = pk.consumed_tokens;
                    break;
                }
                Some(pk) => {
                    cursor = Some(pk);
                }
            }
        }

        rev_chain.reverse();
        let skip_leading_pages =
            ((resident_consumed / page_tokens).saturating_sub(stopping_parent_consumed / page_tokens))
                as usize;
        let restore_pages = (total_chain_pages as usize).saturating_sub(skip_leading_pages);
        let transfer_bytes = (restore_pages as u64) * self.geometry.total_page_bytes()
            + self.geometry.total_row_bytes();

        Some(DiskLookupHit {
            key: endpoint_key,
            consumed_tokens: endpoint_key.consumed_tokens,
            chain: rev_chain,
            skip_leading_pages,
            restore_pages,
            transfer_bytes,
        })
    }

    /// Submit a background write wave for a checkpoint (choosing the nearest committed offered
    /// ancestor or storing as a root record if none is committed yet).
    pub fn submit_write(
        &mut self,
        key: PrefixKey,
        offered_ancestors: &[PrefixKey],
        bucket_digest: [u8; 16],
        full_pages: &[Vec<u8>],
        row: Vec<u8>,
    ) -> Result<bool, TemperError> {
        if let Some(existing) = self.nodes.get(&key) {
            if existing.committed || !existing.committed {
                // Already present or in flight.
                return Ok(false);
            }
        }
        if self.inflight_writes >= self.max_inflight_writes {
            return Ok(false);
        }

        // Link under nearest committed offered ancestor (nearest first), or store as root.
        let mut chosen_parent: Option<PrefixKey> = None;
        for &anc in offered_ancestors {
            if let Some(node) = self.nodes.get(&anc) {
                if node.committed {
                    chosen_parent = Some(anc);
                    break;
                }
            }
        }

        let parent_pages = chosen_parent
            .map(|pk| (pk.consumed_tokens / self.geometry.page_tokens) as usize)
            .unwrap_or(0);
        let expected_total_pages = (key.consumed_tokens / self.geometry.page_tokens) as usize;
        if full_pages.len() != expected_total_pages {
            return Err(TemperError::DiskStore(format!(
                "submit_write full_pages.len() ({}) != expected ({expected_total_pages})",
                full_pages.len()
            )));
        }
        let tail_pages = full_pages[parent_pages..].to_vec();
        let est_bytes = estimate_record_bytes(&self.geometry, tail_pages.len(), true);
        if est_bytes > self.disk_limit_bytes {
            return Err(TemperError::DiskStore(format!(
                "record size {est_bytes} exceeds disk_limit_bytes {}",
                self.disk_limit_bytes
            )));
        }

        // Evict cold unpinned leaves if needed to stay under disk_limit_bytes.
        while self.used_bytes.saturating_add(est_bytes) > self.disk_limit_bytes {
            if !self.evict_one_leaf()? {
                return Ok(false);
            }
        }

        self.tick += 1;
        let t = self.tick;
        if let Some(pk) = chosen_parent {
            if let Some(p) = self.nodes.get_mut(&pk) {
                p.children.push(key);
                p.pins += 1;
            }
        }
        self.nodes.insert(
            key,
            DiskNode {
                key,
                parent_key: chosen_parent,
                bucket_digest,
                tail_page_count: tail_pages.len() as u64,
                file_len: est_bytes,
                has_row: true,
                committed: false,
                pins: 1,
                children: Vec::new(),
                last_touch_tick: t,
                header: None,
            },
        );
        self.buckets.entry(bucket_digest).or_default().push(key);
        self.used_bytes = self.used_bytes.saturating_add(est_bytes);
        self.inflight_writes += 1;

        self.queue.push_background(DiskJob::WriteRecord {
            key,
            parent_key: chosen_parent,
            bucket_digest,
            payload: CheckpointPayload {
                pages: tail_pages,
                row: Some(row),
            },
        })?;
        Ok(true)
    }

    /// Submit a restore read onto the urgent queue (preempting background write waves).
    pub fn submit_read(&mut self, req_id: u64, hit: &DiskLookupHit) -> Result<(), TemperError> {
        // Pin every node in the chain while reading so eviction cannot unlink them.
        for &ck in &hit.chain {
            let node = self.nodes.get_mut(&ck).ok_or_else(|| {
                TemperError::DiskStore(format!("chain key {:?} missing from disk index", ck))
            })?;
            if !node.committed {
                return Err(TemperError::DiskStore(format!(
                    "chain key {:?} is not yet committed",
                    ck
                )));
            }
            node.pins += 1;
        }
        self.inflight_reads += 1;
        self.queue.push_urgent(DiskJob::ReadChain {
            req_id,
            endpoint_key: hit.key,
            chain: hit.chain.clone(),
            skip_leading_pages: hit.skip_leading_pages,
        })
    }

    /// Release chain pins after a fetch completes or fails.
    pub fn release_chain_pins(&mut self, chain: &[PrefixKey]) {
        for &ck in chain {
            if let Some(node) = self.nodes.get_mut(&ck) {
                node.pins = node.pins.saturating_sub(1);
            }
        }
    }

    /// Non-blocking poll draining completed disk I/O events and updating index state.
    pub fn poll(&mut self, out: &mut Vec<DiskEvent>) -> Result<(), TemperError> {
        while let Ok(ev) = self.event_rx.try_recv() {
            self.apply_event(&ev);
            out.push(ev);
        }
        Ok(())
    }

    fn apply_event(&mut self, ev: &DiskEvent) {
        match ev {
            DiskEvent::Stored {
                key,
                header,
                file_len,
                has_row,
            } => {
                self.inflight_writes = self.inflight_writes.saturating_sub(1);
                let parent_to_unpin = if let Some(node) = self.nodes.get_mut(key) {
                    self.used_bytes = self
                        .used_bytes
                        .saturating_sub(node.file_len)
                        .saturating_add(*file_len);
                    node.file_len = *file_len;
                    node.has_row = *has_row;
                    node.committed = true;
                    node.pins = node.pins.saturating_sub(1);
                    node.header = Some(header.clone());
                    node.parent_key
                } else {
                    None
                };
                if let Some(pk) = parent_to_unpin {
                    if let Some(p) = self.nodes.get_mut(&pk) {
                        p.pins = p.pins.saturating_sub(1);
                    }
                }
            }
            DiskEvent::StoreFailed { key, .. } => {
                self.inflight_writes = self.inflight_writes.saturating_sub(1);
                if let Some(node) = self.nodes.remove(key) {
                    self.used_bytes = self.used_bytes.saturating_sub(node.file_len);
                    self.remove_from_bucket(node.bucket_digest, *key);
                    if let Some(pk) = node.parent_key {
                        if let Some(p) = self.nodes.get_mut(&pk) {
                            p.children.retain(|c| c != key);
                            p.pins = p.pins.saturating_sub(1);
                        }
                    }
                }
            }
            DiskEvent::Fetched { .. } | DiskEvent::FetchFailed { .. } => {
                self.inflight_reads = self.inflight_reads.saturating_sub(1);
            }
            DiskEvent::Unlinked { .. } => {}
        }
    }

    fn evict_one_leaf(&mut self) -> Result<bool, TemperError> {
        let victim = self
            .nodes
            .values()
            .filter(|n| n.committed && n.pins == 0 && n.children.is_empty())
            .min_by_key(|n| (n.last_touch_tick, n.key))
            .map(|n| n.key);

        let Some(vk) = victim else {
            return Ok(false);
        };
        if let Some(node) = self.nodes.remove(&vk) {
            self.used_bytes = self.used_bytes.saturating_sub(node.file_len);
            self.remove_from_bucket(node.bucket_digest, vk);
            if let Some(pk) = node.parent_key {
                if let Some(p) = self.nodes.get_mut(&pk) {
                    p.children.retain(|&c| c != vk);
                }
            }
            self.evicted_records += 1;
            self.queue.push_background(DiskJob::UnlinkRecord { key: vk })?;
        }
        Ok(true)
    }

    fn remove_from_bucket(&mut self, bucket: [u8; 16], key: PrefixKey) {
        if let Some(v) = self.buckets.get_mut(&bucket) {
            v.retain(|&k| k != key);
            if v.is_empty() {
                self.buckets.remove(&bucket);
            }
        }
    }

    /// Event-driven clean shutdown drain (`#958`): finishes accepted writes up to `timeout`,
    /// applies all completion events, writes the compact startup catalog (`catalog.sloycat`),
    /// and joins the I/O worker cleanly.
    pub fn close_with_drain(&mut self, timeout: Duration) -> Result<Vec<DiskEvent>, TemperError> {
        let deadline = Instant::now() + timeout;
        self.queue.begin_drain();

        let mut drained_events = Vec::new();
        while self.inflight_writes > 0 || self.inflight_reads > 0 {
            let now = Instant::now();
            if now >= deadline {
                self.queue.force_close();
                break;
            }
            let wait = (deadline - now).min(Duration::from_millis(25));
            match self.event_rx.recv_timeout(wait) {
                Ok(ev) => {
                    self.apply_event(&ev);
                    drained_events.push(ev);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        // Drain any trailing already-queued events.
        while let Ok(ev) = self.event_rx.try_recv() {
            self.apply_event(&ev);
            drained_events.push(ev);
        }

        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }

        // Persist compact startup metadata catalog for instant restart reload (#750).
        let catalog_entries: Vec<CatalogEntry> = self
            .nodes
            .values()
            .filter_map(|n| {
                if n.committed {
                    n.header.as_ref().map(|h| CatalogEntry {
                        header: h.clone(),
                        file_len: n.file_len,
                        has_row: n.has_row,
                    })
                } else {
                    None
                }
            })
            .collect();
        write_compact_catalog(
            &self.namespace_dir,
            self.identity,
            self.geometry.layout_fingerprint(),
            &catalog_entries,
        )?;

        Ok(drained_events)
    }
}

impl Drop for DiskStore {
    fn drop(&mut self) {
        if self.worker.is_some() {
            let _ = self.close_with_drain(Duration::from_secs(5));
        }
    }
}

fn estimate_record_bytes(geo: &CacheGeometry, tail_pages: usize, has_row: bool) -> u64 {
    let align = crate::record::RECORD_ALIGNMENT as u64;
    let csum_len = superalloy_flux::align_up((tail_pages * 16).max(1), align as usize) as u64;
    let page_stride =
        superalloy_flux::align_up((geo.total_page_bytes() as usize).max(1), align as usize) as u64;
    let row_len = if has_row {
        superalloy_flux::align_up((geo.total_row_bytes() as usize).max(1), align as usize) as u64
    } else {
        0
    };
    align + csum_len + (tail_pages as u64) * page_stride + row_len
}

fn disk_worker_loop(
    queue: Arc<SharedQueue>,
    tx: mpsc::Sender<DiskEvent>,
    namespace_dir: PathBuf,
    identity: OffloadIdentity,
    geometry: CacheGeometry,
    max_wave_pages: usize,
) {
    while let Some(job) = queue.pop_next() {
        match job {
            DiskJob::WriteRecord {
                key,
                parent_key,
                bucket_digest,
                payload,
            } => {
                let has_row = payload.row.is_some();
                match write_record_atomic(
                    &namespace_dir,
                    identity,
                    &geometry,
                    key,
                    parent_key,
                    bucket_digest,
                    &payload,
                ) {
                    Ok((header, file_len, _path)) => {
                        let _ = tx.send(DiskEvent::Stored {
                            key,
                            header,
                            file_len,
                            has_row,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(DiskEvent::StoreFailed {
                            key,
                            error: e.to_string(),
                        });
                    }
                }
            }
            DiskJob::ReadChain {
                req_id,
                endpoint_key,
                chain,
                skip_leading_pages,
            } => {
                let mut combined_pages = Vec::new();
                let mut final_row = None;
                let mut err_msg = None;

                for (idx, ck) in chain.iter().enumerate() {
                    let is_last = idx + 1 == chain.len();
                    let skip = if idx == 0 { skip_leading_pages } else { 0 };
                    let path = namespace_dir.join(ck.record_filename());
                    match read_record_verified(
                        &path,
                        identity,
                        &geometry,
                        skip,
                        is_last,
                        max_wave_pages,
                    ) {
                        Ok((_hdr, part)) => {
                            combined_pages.extend(part.pages);
                            if is_last {
                                final_row = part.row;
                            }
                        }
                        Err(e) => {
                            err_msg = Some(e.to_string());
                            break;
                        }
                    }
                }

                match err_msg {
                    None => {
                        let _ = tx.send(DiskEvent::Fetched {
                            req_id,
                            endpoint_key,
                            payload: CheckpointPayload {
                                pages: combined_pages,
                                row: final_row,
                            },
                        });
                    }
                    Some(error) => {
                        let _ = tx.send(DiskEvent::FetchFailed {
                            req_id,
                            endpoint_key,
                            error,
                        });
                    }
                }
            }
            DiskJob::UnlinkRecord { key } => {
                let path = namespace_dir.join(key.record_filename());
                let _ = fs::remove_file(path);
                let _ = tx.send(DiskEvent::Unlinked { key });
            }
        }
    }
}

fn cleanup_stale_tmp_files(dir: &Path) -> Result<(), TemperError> {
    for entry in fs::read_dir(dir).map_err(|e| TemperError::io("read_dir cleanup", e))? {
        let entry = entry.map_err(|e| TemperError::io("dir entry", e))?;
        let name = entry.file_name();
        if let Some(s) = name.to_str() {
            if s.ends_with(".tmp") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    Ok(())
}

fn scan_and_prune_directory(
    dir: &Path,
    expected_identity: OffloadIdentity,
    expected_fp: [u8; 16],
) -> Result<Vec<CatalogEntry>, TemperError> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| TemperError::io("read_dir scan", e))? {
        let entry = entry.map_err(|e| TemperError::io("dir entry", e))?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("ckpt") {
            continue;
        }
        match read_record_header(&path) {
            Ok((header, file_len, has_row))
                if header.identity == expected_identity
                    && header.layout_fingerprint == expected_fp
                    && path.file_name().and_then(|s| s.to_str())
                        == Some(header.key.record_filename().as_str()) =>
            {
                entries.push(CatalogEntry {
                    header,
                    file_len,
                    has_row,
                });
            }
            _ => {
                // Invalid / incompatible / corrupt file: remove during recovery.
                let _ = fs::remove_file(&path);
            }
        }
    }
    Ok(entries)
}

fn prune_orphans_and_link(
    dir: &Path,
    nodes: &mut HashMap<PrefixKey, DiskNode>,
    buckets: &mut HashMap<[u8; 16], Vec<PrefixKey>>,
    used_bytes: &mut u64,
) {
    loop {
        let orphans: Vec<PrefixKey> = nodes
            .values()
            .filter_map(|n| match n.parent_key {
                Some(pk) if !nodes.contains_key(&pk) => Some(n.key),
                _ => None,
            })
            .collect();
        if orphans.is_empty() {
            break;
        }
        for k in orphans {
            if let Some(removed) = nodes.remove(&k) {
                *used_bytes = used_bytes.saturating_sub(removed.file_len);
                if let Some(b) = buckets.get_mut(&removed.bucket_digest) {
                    b.retain(|&x| x != k);
                    if b.is_empty() {
                        buckets.remove(&removed.bucket_digest);
                    }
                }
                let _ = fs::remove_file(dir.join(k.record_filename()));
            }
        }
    }

    // Build parent -> children links for surviving valid nodes.
    let links: Vec<(PrefixKey, PrefixKey)> = nodes
        .values()
        .filter_map(|n| n.parent_key.map(|pk| (pk, n.key)))
        .collect();
    let mut seen: HashSet<(PrefixKey, PrefixKey)> = HashSet::new();
    for (pk, ck) in links {
        if seen.insert((pk, ck)) {
            if let Some(p) = nodes.get_mut(&pk) {
                p.children.push(ck);
            }
        }
    }
}
