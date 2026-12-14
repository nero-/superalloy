//! Multi-client Unix-domain-socket `TemperBroker` managing `flock`-protected `DiskStore`
//! namespaces with clean shutdown drain.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use superalloy_flux::{FlockGuard, FlockMode};
use superalloy_temper::{
    CacheGeometry, CheckpointPayload, DiskEvent, DiskLookupHit, DiskStore, DiskStoreConfig,
    OffloadIdentity, PrefixHistory, DEFAULT_MAX_WAVE_PAGES,
};

use crate::error::BrokerError;
use crate::protocol::{
    read_blob, read_control, write_blob, write_control, BrokerHit, BrokerRequest, BrokerResponse,
    BROKER_PROTOCOL_VERSION,
};

/// Configuration for [`TemperBroker`].
#[derive(Debug, Clone)]
pub struct BrokerConfig {
    pub pool_name: String,
    pub root_dir: PathBuf,
    pub socket_path: PathBuf,
    pub disk_limit_bytes: u64,
    pub shutdown_drain_timeout: Duration,
}

type NamespaceKey = (OffloadIdentity, [u8; 16]);

struct BrokerState {
    config: BrokerConfig,
    namespaces: HashMap<NamespaceKey, DiskStore>,
}

impl BrokerState {
    fn get_or_open_namespace(
        &mut self,
        identity: OffloadIdentity,
        geometry: &CacheGeometry,
    ) -> Result<&mut DiskStore, BrokerError> {
        let key = (identity, geometry.layout_fingerprint());
        if !self.namespaces.contains_key(&key) {
            let store = DiskStore::open(
                DiskStoreConfig {
                    base_dir: self.config.root_dir.clone(),
                    disk_limit_bytes: self.config.disk_limit_bytes,
                    max_wave_pages: DEFAULT_MAX_WAVE_PAGES,
                    max_inflight_writes: 16,
                },
                identity,
                geometry.clone(),
            )?;
            self.namespaces.insert(key, store);
        }
        Ok(self.namespaces.get_mut(&key).unwrap())
    }

    fn drain_all(&mut self, timeout: Duration) {
        for store in self.namespaces.values_mut() {
            let _ = store.close_with_drain(timeout);
        }
    }
}

/// Running `temper` Unix-domain-socket record broker handle.
pub struct TemperBroker {
    socket_path: PathBuf,
    shutdown_flag: Arc<AtomicBool>,
    state: Arc<Mutex<BrokerState>>,
    accept_thread: Option<JoinHandle<()>>,
    /// Exclusive advisory `flock` on `<root_dir>/broker.lock` held for broker lifetime.
    _broker_lock: File,
}

impl TemperBroker {
    /// Start the `temper` record broker on `config.socket_path`, acquiring an exclusive `flock`
    /// on `<root_dir>/broker.lock`.
    pub fn start(config: BrokerConfig) -> Result<Self, BrokerError> {
        if config.pool_name.is_empty() {
            return Err(BrokerError::Broker(
                "pool_name must be non-empty".to_string(),
            ));
        }
        if config.disk_limit_bytes == 0 {
            return Err(BrokerError::Broker(
                "disk_limit_bytes must be > 0".to_string(),
            ));
        }
        fs::create_dir_all(&config.root_dir)
            .map_err(|e| BrokerError::io("create broker root_dir", e))?;
        if let Some(parent) = config.socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| BrokerError::io("create socket parent dir", e))?;
            }
        }

        // Acquire exclusive non-blocking flock on `<root_dir>/broker.lock`.
        let lock_path = config.root_dir.join("broker.lock");
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| BrokerError::io("open broker.lock", e))?;
        match FlockGuard::try_lock(&lock_file, FlockMode::Exclusive)? {
            Some(guard) => {
                // Keep lock held until `lock_file` drops on broker exit.
                std::mem::forget(guard);
            }
            None => {
                return Err(BrokerError::Broker(format!(
                    "broker root `{}` is already exclusively locked by another temper process",
                    config.root_dir.display()
                )));
            }
        }

        // Safe to unlink stale socket now that we hold the exclusive broker lock.
        if config.socket_path.exists() {
            let _ = fs::remove_file(&config.socket_path);
        }

        let listener = UnixListener::bind(&config.socket_path)
            .map_err(|e| BrokerError::io("bind unix socket", e))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| BrokerError::io("set_nonblocking listener", e))?;

        let socket_path = config.socket_path.clone();
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(BrokerState {
            config,
            namespaces: HashMap::new(),
        }));

        let accept_shutdown = Arc::clone(&shutdown_flag);
        let accept_state = Arc::clone(&state);

        let accept_thread = thread::Builder::new()
            .name("temper-mgr-accept".to_string())
            .spawn(move || {
                accept_loop(listener, accept_state, accept_shutdown);
            })
            .map_err(|e| BrokerError::io("spawn accept thread", e))?;

        Ok(Self {
            socket_path,
            shutdown_flag,
            state,
            accept_thread: Some(accept_thread),
            _broker_lock: lock_file,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    /// Trigger clean shutdown, join listener & client threads, drain every `DiskStore` namespace
    /// (writing compact startup catalogs), and remove the Unix socket file.
    pub fn shutdown(&mut self) -> Result<(), BrokerError> {
        self.shutdown_flag.store(true, Ordering::Release);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        let timeout = {
            let guard = self.state.lock().unwrap();
            guard.config.shutdown_drain_timeout
        };
        {
            let mut guard = self.state.lock().unwrap();
            guard.drain_all(timeout);
        }
        let _ = fs::remove_file(&self.socket_path);
        Ok(())
    }
}

impl Drop for TemperBroker {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn accept_loop(
    listener: UnixListener,
    state: Arc<Mutex<BrokerState>>,
    shutdown: Arc<AtomicBool>,
) {
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let st = Arc::clone(&state);
                let sd = Arc::clone(&shutdown);
                if let Ok(h) = thread::Builder::new()
                    .name("temper-mgr-conn".to_string())
                    .spawn(move || handle_client(stream, st, sd))
                {
                    workers.push(h);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                break;
            }
        }
        workers.retain(|h| !h.is_finished());
    }
    for h in workers {
        let _ = h.join();
    }
}

fn handle_client(
    mut stream: UnixStream,
    state: Arc<Mutex<BrokerState>>,
    shutdown: Arc<AtomicBool>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut session_ns: Option<(OffloadIdentity, CacheGeometry)> = None;

    while let Ok(Some(req)) = read_control::<BrokerRequest, _>(&mut stream) {
        match req {
            BrokerRequest::Hello {
                protocol_version,
                client_id: _,
                identity,
                geometry,
            } => {
                if protocol_version != BROKER_PROTOCOL_VERSION {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!(
                                "protocol version mismatch: client {protocol_version} != broker {BROKER_PROTOCOL_VERSION}"
                            ),
                        },
                    );
                    return;
                }
                let mut guard = state.lock().unwrap();
                let pool_name = guard.config.pool_name.clone();
                match guard.get_or_open_namespace(identity, &geometry) {
                    Ok(ds) => {
                        let st = ds.stats();
                        session_ns = Some((identity, geometry));
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::HelloAck {
                                protocol_version: BROKER_PROTOCOL_VERSION,
                                pool_name,
                                committed_records: st.committed_records,
                                loaded_from_compact_catalog: st.loaded_from_compact_catalog,
                            },
                        );
                    }
                    Err(e) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: e.to_string(),
                            },
                        );
                        return;
                    }
                }
            }
            BrokerRequest::Lookup {
                tokens,
                resident_consumed,
            } => {
                let Some((identity, ref geometry)) = session_ns else {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "Hello handshake required before Lookup".to_string(),
                        },
                    );
                    return;
                };
                let hist = PrefixHistory::new(identity, &tokens);
                let mut guard = state.lock().unwrap();
                let key = (identity, geometry.layout_fingerprint());
                let hit = guard
                    .namespaces
                    .get_mut(&key)
                    .and_then(|ds| ds.lookup(&hist, resident_consumed))
                    .map(|h| BrokerHit {
                        key: h.key,
                        consumed_tokens: h.consumed_tokens,
                        chain: h.chain,
                        skip_leading_pages: h.skip_leading_pages,
                        restore_pages: h.restore_pages,
                        transfer_bytes: h.transfer_bytes,
                    });
                let _ = write_control(&mut stream, &BrokerResponse::LookupResult { hit });
            }
            BrokerRequest::Put {
                key,
                offered_ancestors,
                bucket_digest,
                page_count,
                page_bytes,
                row_bytes,
            } => {
                let Some((identity, ref geometry)) = session_ns else {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "Hello handshake required before Put".to_string(),
                        },
                    );
                    return;
                };
                let blob = match read_blob(&mut stream) {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: e.to_string(),
                            },
                        );
                        return;
                    }
                };
                let expected_len = page_count
                    .saturating_mul(page_bytes)
                    .saturating_add(row_bytes);
                if blob.len() != expected_len {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!(
                                "Put blob size {} != expected {expected_len}",
                                blob.len()
                            ),
                        },
                    );
                    continue;
                }
                let mut full_pages = Vec::with_capacity(page_count);
                for i in 0..page_count {
                    full_pages.push(blob[i * page_bytes..(i + 1) * page_bytes].to_vec());
                }
                let row = blob[page_count * page_bytes..].to_vec();

                let ns_key = (identity, geometry.layout_fingerprint());
                let res = {
                    let mut guard = state.lock().unwrap();
                    let ds = guard.namespaces.get_mut(&ns_key).unwrap();
                    match ds.submit_write(
                        key,
                        &offered_ancestors,
                        bucket_digest,
                        &full_pages,
                        row,
                    ) {
                        Ok(false) => Ok((false, 0u64)),
                        Ok(true) => wait_for_write_commit(ds, key, Duration::from_secs(10)),
                        Err(e) => Err(e.to_string()),
                    }
                };

                match res {
                    Ok((stored, file_len)) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::PutAck { stored, file_len },
                        );
                    }
                    Err(message) => {
                        let _ = write_control(&mut stream, &BrokerResponse::Error { message });
                    }
                }
            }
            BrokerRequest::Get {
                chain,
                endpoint_key,
                skip_leading_pages,
            } => {
                let Some((identity, ref geometry)) = session_ns else {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "Hello handshake required before Get".to_string(),
                        },
                    );
                    return;
                };
                let ns_key = (identity, geometry.layout_fingerprint());
                let fetch_res = {
                    let mut guard = state.lock().unwrap();
                    let ds = guard.namespaces.get_mut(&ns_key).unwrap();
                    let hit = DiskLookupHit {
                        key: endpoint_key,
                        consumed_tokens: endpoint_key.consumed_tokens,
                        chain: chain.clone(),
                        skip_leading_pages,
                        restore_pages: 0,
                        transfer_bytes: 0,
                    };
                    let req_id = endpoint_key.consumed_tokens ^ 0x5A5A_1234;
                    match ds.submit_read(req_id, &hit) {
                        Ok(()) => {
                            let r = wait_for_read_complete(ds, req_id, Duration::from_secs(10));
                            ds.release_chain_pins(&chain);
                            r
                        }
                        Err(e) => Err(e.to_string()),
                    }
                };

                match fetch_res {
                    Ok(payload) => {
                        let page_count = payload.pages.len();
                        let page_bytes = payload.pages.first().map(Vec::len).unwrap_or(0);
                        let row = payload.row.unwrap_or_default();
                        let row_bytes = row.len();
                        let mut flat = Vec::with_capacity(page_count * page_bytes + row_bytes);
                        for p in &payload.pages {
                            flat.extend_from_slice(p);
                        }
                        flat.extend_from_slice(&row);
                        if write_control(
                            &mut stream,
                            &BrokerResponse::GetAck {
                                page_count,
                                page_bytes,
                                row_bytes,
                            },
                        )
                        .is_ok()
                        {
                            let _ = write_blob(&mut stream, &flat);
                        }
                    }
                    Err(message) => {
                        let _ = write_control(&mut stream, &BrokerResponse::Error { message });
                    }
                }
            }
            BrokerRequest::Stats => {
                let guard = state.lock().unwrap();
                let mut committed_records = 0usize;
                let mut used_bytes = 0u64;
                for ds in guard.namespaces.values() {
                    let st = ds.stats();
                    committed_records += st.committed_records;
                    used_bytes += st.used_bytes;
                }
                let _ = write_control(
                    &mut stream,
                    &BrokerResponse::StatsResult {
                        pool_name: guard.config.pool_name.clone(),
                        namespaces: guard.namespaces.len(),
                        committed_records,
                        used_bytes,
                        limit_bytes: guard.config.disk_limit_bytes,
                    },
                );
            }
            BrokerRequest::Shutdown => {
                shutdown.store(true, Ordering::Release);
                let _ = write_control(&mut stream, &BrokerResponse::ShutdownAck);
                return;
            }
        }
    }
}

fn wait_for_write_commit(
    ds: &mut DiskStore,
    target: superalloy_temper::PrefixKey,
    timeout: Duration,
) -> Result<(bool, u64), String> {
    let deadline = Instant::now() + timeout;
    let mut events = Vec::new();
    while Instant::now() < deadline {
        ds.poll(&mut events).map_err(|e| e.to_string())?;
        for ev in events.drain(..) {
            match ev {
                DiskEvent::Stored { key, file_len, .. } if key == target => {
                    return Ok((true, file_len));
                }
                DiskEvent::StoreFailed { key, error } if key == target => {
                    return Err(error);
                }
                _ => {}
            }
        }
        thread::sleep(Duration::from_millis(2));
    }
    Err("timed out waiting for disk write commit".to_string())
}

fn wait_for_read_complete(
    ds: &mut DiskStore,
    req_id: u64,
    timeout: Duration,
) -> Result<CheckpointPayload, String> {
    let deadline = Instant::now() + timeout;
    let mut events = Vec::new();
    while Instant::now() < deadline {
        ds.poll(&mut events).map_err(|e| e.to_string())?;
        for ev in events.drain(..) {
            match ev {
                DiskEvent::Fetched {
                    req_id: id,
                    payload,
                    ..
                } if id == req_id => {
                    return Ok(payload);
                }
                DiskEvent::FetchFailed {
                    req_id: id, error, ..
                } if id == req_id => {
                    return Err(error);
                }
                _ => {}
            }
        }
        thread::sleep(Duration::from_millis(2));
    }
    Err("timed out waiting for disk read completion".to_string())
}
