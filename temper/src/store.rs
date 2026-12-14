//! `HostStore` trait, UMA policy enforcement, and `UmaDiskHostStore` implementation.
//!
//! **UMA Law:** On Apple Silicon unified memory, CPU and GPU share one physical DRAM pool.
//! Allocating a duplicate host-RAM `MemoryStore` copy halves usable KV capacity. Therefore
//! `HostStoreBuilder` explicitly refuses `memory_bytes > 0` unless `allow_non_uma_memory_store`
//! is opted into explicitly (e.g. for non-UMA tests). Default on Apple Silicon is zero-copy
//! UMA `PageId` retention + `F_NOCACHE` NVMe `DiskStore`.

use std::collections::HashMap;
use std::time::Duration;

use crate::disk::{DiskEvent, DiskLookupHit, DiskStore, DiskStoreConfig, DiskStoreStats};
use crate::error::TemperError;
use crate::hash::{CacheGeometry, OffloadIdentity, PrefixHistory, PrefixKey};
use crate::record::CheckpointPayload;
use crate::tickets::TicketId;

/// Offer submitted by the runtime to persist an immutable GPU checkpoint to host storage.
#[derive(Debug, Clone)]
pub struct StoreOffer {
    pub key: PrefixKey,
    /// Up to 256 offered ancestors, nearest first with strictly decreasing `consumed_tokens`.
    pub offered_ancestors: Vec<PrefixKey>,
    pub bucket_digest: [u8; 16],
    /// Complete page chain bytes in ascending order.
    pub full_pages: Vec<Vec<u8>>,
    /// Complete continuation row bytes across all ranks.
    pub row: Vec<u8>,
}

/// Immediate synchronous outcome of `HostStore::store`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOutcome {
    /// Queued for asynchronous background write wave (caller keeps GPU pin until `Stored`/`Deferred`).
    Queued,
    /// Already committed locally.
    Present,
    /// Temporarily full / write queue saturated; retry later without holding a copy pin.
    Retry,
}

/// Lookup hit returned by `HostStore::lookup`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostHit {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    pub restore_pages: usize,
    pub transfer_bytes: u64,
    pub disk_hit: Option<DiskLookupHit>,
}

/// Asynchronous events drained via `HostStore::poll`.
#[derive(Debug)]
pub enum StoreEvent {
    Stored {
        key: PrefixKey,
        file_len: u64,
    },
    Deferred {
        key: PrefixKey,
        reason: String,
    },
    Fetched {
        ticket_id: TicketId,
        key: PrefixKey,
        payload: CheckpointPayload,
    },
    FetchFailed {
        ticket_id: TicketId,
        key: PrefixKey,
        error: String,
    },
}

/// Summary statistics for a `HostStore`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub committed_records: usize,
    pub inflight_writes: usize,
    pub inflight_reads: usize,
    pub used_bytes: u64,
    pub limit_bytes: u64,
    pub loaded_from_compact_catalog: bool,
    pub evicted_records: u64,
}

impl From<DiskStoreStats> for StoreStats {
    fn from(s: DiskStoreStats) -> Self {
        Self {
            committed_records: s.committed_records,
            inflight_writes: s.inflight_writes,
            inflight_reads: s.inflight_reads,
            used_bytes: s.used_bytes,
            limit_bytes: s.limit_bytes,
            loaded_from_compact_catalog: s.loaded_from_compact_catalog,
            evicted_records: s.evicted_records,
        }
    }
}

/// Core host prefix-cache store trait mirroring Hyperflare's `selene::HostStore`.
pub trait HostStore: Send {
    fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<HostHit>;
    fn store(&mut self, offer: StoreOffer) -> Result<StoreOutcome, TemperError>;
    fn fetch(&mut self, hit: &HostHit, ticket_id: TicketId) -> Result<(), TemperError>;
    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<(), TemperError>;
    fn stats(&self) -> StoreStats;
    fn close_with_drain(&mut self, timeout: Duration) -> Result<(), TemperError>;
}

/// Top-level store configuration enforcing the Apple Silicon UMA rule by default.
#[derive(Debug, Clone)]
pub struct StoreConfig {
    /// Warm host-RAM budget. MUST be `0` on UMA unless `allow_non_uma_memory_store` is explicitly `true`.
    pub memory_bytes: u64,
    /// Explicit opt-in for non-UMA testing only (default `false`).
    pub allow_non_uma_memory_store: bool,
    /// Optional `F_NOCACHE` NVMe disk tier.
    pub disk: Option<DiskStoreConfig>,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            memory_bytes: 0,
            allow_non_uma_memory_store: false,
            disk: None,
        }
    }
}

/// Builder enforcing the UMA policy before constructing a [`HostStore`].
pub struct HostStoreBuilder;

impl HostStoreBuilder {
    pub fn build(
        config: StoreConfig,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    ) -> Result<Option<Box<dyn HostStore>>, TemperError> {
        geometry.validate()?;

        // Strict UMA rule: refuse duplicate host-RAM MemoryStore copies unless explicitly testing non-UMA.
        if config.memory_bytes > 0 && !config.allow_non_uma_memory_store {
            return Err(TemperError::UmaMemoryStoreRefused(
                "duplicate host-RAM MemoryStore is forbidden on Apple Silicon UMA (use zero-copy UMA GPU PageId retention + F_NOCACHE DiskStore, or set allow_non_uma_memory_store=true for non-UMA tests)"
                    .to_string(),
            ));
        }

        match (config.memory_bytes > 0, config.disk) {
            (false, None) => Ok(None),
            (false, Some(disk_cfg)) => {
                let disk = DiskStore::open(disk_cfg, identity, geometry)?;
                Ok(Some(Box::new(UmaDiskHostStore::new(disk))))
            }
            (true, None) => {
                // Only reachable when `allow_non_uma_memory_store == true`.
                Ok(Some(Box::new(NonUmaMemoryStore::new(
                    config.memory_bytes,
                    geometry,
                ))))
            }
            (true, Some(disk_cfg)) => {
                // Non-UMA test mode: prefer DiskStore backed by direct I/O when both configured.
                let disk = DiskStore::open(disk_cfg, identity, geometry)?;
                Ok(Some(Box::new(UmaDiskHostStore::new(disk))))
            }
        }
    }
}

/// Default Apple Silicon UMA host store: zero host-RAM duplicate copies, direct `F_NOCACHE` NVMe tier.
pub struct UmaDiskHostStore {
    disk: DiskStore,
    inflight_read_chains: HashMap<u64, Vec<PrefixKey>>,
}

impl UmaDiskHostStore {
    pub fn new(disk: DiskStore) -> Self {
        Self {
            disk,
            inflight_read_chains: HashMap::new(),
        }
    }

    pub fn disk(&self) -> &DiskStore {
        &self.disk
    }
}

impl HostStore for UmaDiskHostStore {
    fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<HostHit> {
        let hit = self.disk.lookup(history, resident_consumed)?;
        Some(HostHit {
            key: hit.key,
            consumed_tokens: hit.consumed_tokens,
            restore_pages: hit.restore_pages,
            transfer_bytes: hit.transfer_bytes,
            disk_hit: Some(hit),
        })
    }

    fn store(&mut self, offer: StoreOffer) -> Result<StoreOutcome, TemperError> {
        let queued = self.disk.submit_write(
            offer.key,
            &offer.offered_ancestors,
            offer.bucket_digest,
            &offer.full_pages,
            offer.row,
        )?;
        if queued {
            Ok(StoreOutcome::Queued)
        } else {
            Ok(StoreOutcome::Retry)
        }
    }

    fn fetch(&mut self, hit: &HostHit, ticket_id: TicketId) -> Result<(), TemperError> {
        let disk_hit = hit.disk_hit.as_ref().ok_or_else(|| {
            TemperError::DiskStore("HostHit missing DiskLookupHit for UmaDiskHostStore".to_string())
        })?;
        self.disk.submit_read(ticket_id.0, disk_hit)?;
        self.inflight_read_chains
            .insert(ticket_id.0, disk_hit.chain.clone());
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<(), TemperError> {
        let mut raw = Vec::new();
        self.disk.poll(&mut raw)?;
        for ev in raw {
            match ev {
                DiskEvent::Stored { key, file_len, .. } => {
                    events.push(StoreEvent::Stored { key, file_len });
                }
                DiskEvent::StoreFailed { key, error } => {
                    events.push(StoreEvent::Deferred {
                        key,
                        reason: error,
                    });
                }
                DiskEvent::Fetched {
                    req_id,
                    endpoint_key,
                    payload,
                } => {
                    if let Some(chain) = self.inflight_read_chains.remove(&req_id) {
                        self.disk.release_chain_pins(&chain);
                    }
                    events.push(StoreEvent::Fetched {
                        ticket_id: TicketId(req_id),
                        key: endpoint_key,
                        payload,
                    });
                }
                DiskEvent::FetchFailed {
                    req_id,
                    endpoint_key,
                    error,
                } => {
                    if let Some(chain) = self.inflight_read_chains.remove(&req_id) {
                        self.disk.release_chain_pins(&chain);
                    }
                    events.push(StoreEvent::FetchFailed {
                        ticket_id: TicketId(req_id),
                        key: endpoint_key,
                        error,
                    });
                }
                DiskEvent::Unlinked { .. } => {}
            }
        }
        Ok(())
    }

    fn stats(&self) -> StoreStats {
        self.disk.stats().into()
    }

    fn close_with_drain(&mut self, timeout: Duration) -> Result<(), TemperError> {
        let _ = self.disk.close_with_drain(timeout)?;
        Ok(())
    }
}

/// Opt-in non-UMA in-memory store strictly for non-UMA unit tests.
struct NonUmaMemoryStore {
    limit_bytes: u64,
    used_bytes: u64,
    geometry: CacheGeometry,
    records: HashMap<PrefixKey, CheckpointPayload>,
    buckets: HashMap<[u8; 16], Vec<PrefixKey>>,
    pending_events: Vec<StoreEvent>,
}

impl NonUmaMemoryStore {
    fn new(limit_bytes: u64, geometry: CacheGeometry) -> Self {
        Self {
            limit_bytes,
            used_bytes: 0,
            geometry,
            records: HashMap::new(),
            buckets: HashMap::new(),
            pending_events: Vec::new(),
        }
    }
}

impl HostStore for NonUmaMemoryStore {
    fn lookup(&mut self, history: &PrefixHistory, resident_consumed: u64) -> Option<HostHit> {
        let max_len = history.len();
        for (_boundary, bucket) in history.bucket_digests_descending(max_len, resident_consumed) {
            let Some(keys) = self.buckets.get(&bucket) else {
                continue;
            };
            for &key in keys {
                if key.consumed_tokens > resident_consumed
                    && key.consumed_tokens <= max_len
                    && history.key_at(key.consumed_tokens) == Some(key)
                {
                    let pages = ((key.consumed_tokens - resident_consumed)
                        / self.geometry.page_tokens) as usize;
                    let transfer_bytes = (pages as u64) * self.geometry.total_page_bytes()
                        + self.geometry.total_row_bytes();
                    return Some(HostHit {
                        key,
                        consumed_tokens: key.consumed_tokens,
                        restore_pages: pages,
                        transfer_bytes,
                        disk_hit: None,
                    });
                }
            }
        }
        None
    }

    fn store(&mut self, offer: StoreOffer) -> Result<StoreOutcome, TemperError> {
        if self.records.contains_key(&offer.key) {
            return Ok(StoreOutcome::Present);
        }
        let bytes = (offer.full_pages.len() as u64) * self.geometry.total_page_bytes()
            + offer.row.len() as u64;
        if self.used_bytes + bytes > self.limit_bytes {
            return Ok(StoreOutcome::Retry);
        }
        self.used_bytes += bytes;
        self.records.insert(
            offer.key,
            CheckpointPayload {
                pages: offer.full_pages,
                row: Some(offer.row),
            },
        );
        self.buckets
            .entry(offer.bucket_digest)
            .or_default()
            .push(offer.key);
        self.pending_events.push(StoreEvent::Stored {
            key: offer.key,
            file_len: bytes,
        });
        Ok(StoreOutcome::Queued)
    }

    fn fetch(&mut self, hit: &HostHit, ticket_id: TicketId) -> Result<(), TemperError> {
        if let Some(payload) = self.records.get(&hit.key).cloned() {
            self.pending_events.push(StoreEvent::Fetched {
                ticket_id,
                key: hit.key,
                payload,
            });
            Ok(())
        } else {
            Err(TemperError::DiskStore("missing non-UMA memory record".to_string()))
        }
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<(), TemperError> {
        events.append(&mut self.pending_events);
        Ok(())
    }

    fn stats(&self) -> StoreStats {
        StoreStats {
            committed_records: self.records.len(),
            inflight_writes: 0,
            inflight_reads: 0,
            used_bytes: self.used_bytes,
            limit_bytes: self.limit_bytes,
            loaded_from_compact_catalog: false,
            evicted_records: 0,
        }
    }

    fn close_with_drain(&mut self, _timeout: Duration) -> Result<(), TemperError> {
        Ok(())
    }
}
