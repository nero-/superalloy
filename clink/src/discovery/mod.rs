pub mod apple_silicon;
pub mod lattice;
pub mod local;
pub mod mdns;
pub mod ssh;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::client::ForgeClient;
use crate::models::{
    ClusterTopology, DiscoveredInstance, DiscoverySource, GpuRunAggregate, GpuTelemetry,
    HostTopology, MdnsAdvertisement, TelemetrySummary,
};

use self::lattice::LatticeClient;

#[derive(Clone, Debug, Default)]
pub struct DiscoveryOptions {
    pub manual_urls: Vec<String>,
    pub api_key: Option<String>,
    pub model_override: Option<String>,
    pub superalloy_bin: Option<PathBuf>,
    pub lattice_config: Option<PathBuf>,
    pub config_dir: Option<PathBuf>,
    pub cluster: Option<String>,
    pub group: Option<String>,
    pub ssh_host: Option<String>,
    pub ssh_user: Option<String>,
    pub ssh_telemetry: bool,
    pub mdns_timeout_ms: u64,
}

/// 5-layer `superalloy` `forge` instance discovery:
/// 1) Explicit `--url` flags + saved servers (`<config_dir>/servers.txt`)
/// 2) mDNS `_superalloy._tcp.local.` & `_ai-gateway._tcp.local.`
/// 3) Local macOS `ps`/`lsof` scan for running `superalloy run` / `forge` processes
/// 4) `lattice` multi-Mac cluster config (`~/.config/superalloy/lattice.toml`)
/// 5) Loopback fallback probes (:8000, :8080, :30000)
pub async fn discover_instances(opts: &DiscoveryOptions) -> Vec<DiscoveredInstance> {
    let mut candidates: BTreeMap<String, CandidateBuilder> = BTreeMap::new();

    for url in &opts.manual_urls {
        let norm = normalize_url(url);
        if !norm.is_empty() {
            candidates
                .entry(norm.clone())
                .or_insert_with(|| CandidateBuilder::new(norm))
                .sources
                .push(DiscoverySource::Manual);
        }
    }

    // When explicit `--url` targets are passed on the CLI, only probe those unless empty.
    let explicit_only = !opts.manual_urls.is_empty();

    if !explicit_only {
        for url in load_saved_servers(opts.config_dir.as_deref()) {
            let norm = normalize_url(&url);
            if !norm.is_empty() {
                candidates
                    .entry(norm.clone())
                    .or_insert_with(|| CandidateBuilder::new(norm))
                    .sources
                    .push(DiscoverySource::Manual);
            }
        }

        // Layer 1: mDNS `_superalloy._tcp.local.` and `_ai-gateway._tcp.local.`
        let mdns_timeout = Duration::from_millis(opts.mdns_timeout_ms.max(250));
        let mdns_results =
            tokio::task::spawn_blocking(move || mdns::browse_mdns_endpoints(mdns_timeout))
                .await
                .unwrap_or_default();

        for adv in mdns_results {
            if let Some(addr) = adv.addresses.first() {
                let scheme = if adv.tls { "https" } else { "http" };
                let path = adv.path.trim_end_matches('/');
                let url = normalize_url(&format!("{scheme}://{addr}:{}{path}", adv.port));
                let entry = candidates
                    .entry(url.clone())
                    .or_insert_with(|| CandidateBuilder::new(url));
                entry.sources.push(DiscoverySource::Mdns);
                entry.auth_hint |= adv.auth_required;
                entry.mdns = Some(adv);
            }
        }

        // Layer 2: Local `ps` + `lsof` scan for `superalloy run` / `forge`
        let local_procs = tokio::task::spawn_blocking(local::scan_local_forge_processes)
            .await
            .unwrap_or_default();
        for proc in local_procs {
            for raw_url in proc.listen_urls {
                let url = normalize_url(&raw_url);
                let entry = candidates
                    .entry(url.clone())
                    .or_insert_with(|| CandidateBuilder::new(url));
                entry.sources.push(DiscoverySource::LocalProc);
                entry.local_pid = Some(proc.pid);
                entry.local_cmdline = Some(proc.cmdline.clone());
            }
        }

        // Layer 5: Lightweight localhost fallback probes
        for port in [8000u16, 8080, 30000] {
            let url = format!("http://127.0.0.1:{port}");
            candidates.entry(url.clone()).or_insert_with(|| {
                let mut b = CandidateBuilder::new(url);
                b.sources.push(DiscoverySource::PortProbe);
                b
            });
        }
    }

    // Layer 3: `lattice` multi-Mac cluster configuration & topology
    let lattice_client = LatticeClient::try_load(
        opts.lattice_config.as_deref(),
        opts.cluster.clone(),
        opts.group.clone(),
    );
    let lattice_topology = if let Some(ref lc) = lattice_client {
        if !explicit_only {
            for hint in lc.discover_rank0_endpoints() {
                let url = normalize_url(&hint.url);
                let entry = candidates
                    .entry(url.clone())
                    .or_insert_with(|| CandidateBuilder::new(url));
                entry.sources.push(DiscoverySource::Lattice);
            }
        }
        let lc_clone = lc.clone();
        let allow_ssh = opts.ssh_telemetry;
        tokio::task::spawn_blocking(move || lc_clone.poll_topology(allow_ssh))
            .await
            .ok()
    } else {
        None
    };

    let hostname = read_hostname();
    let probe_futs = candidates.into_values().map(|cand| {
        let hostname = hostname.clone();
        let lattice_topology = lattice_topology.clone();
        let opts = opts.clone();
        async move {
            let client = ForgeClient::new(&cand.url, opts.api_key.clone()).ok()?;

            let healthy = client.check_health().await.unwrap_or(false);
            let initial_metrics = client.fetch_metrics().await.ok();
            let (model, auth_required_probe) = match client.fetch_models().await {
                Ok((mut models, _)) => {
                    let selected = if let Some(ref wanted) = opts.model_override {
                        models
                            .iter()
                            .find(|m| m.id == *wanted)
                            .cloned()
                            .or_else(|| {
                                let mut m = models.pop().unwrap_or_default();
                                m.id = wanted.clone();
                                Some(m)
                            })
                    } else {
                        models.into_iter().next()
                    };
                    (selected, false)
                }
                Err(e) => {
                    let auth_err = e.to_string().contains("401") || e.to_string().contains("403");
                    (None, auth_err)
                }
            };

            let is_probe_only =
                cand.sources.len() == 1 && cand.sources[0] == DiscoverySource::PortProbe;
            if is_probe_only && !healthy && model.is_none() && initial_metrics.is_none() {
                return None;
            }

            let (topology, ssh_target) =
                resolve_topology(&cand, &hostname, lattice_topology.as_ref(), &opts).await;

            let mut sources = cand.sources;
            sources.dedup();

            Some(DiscoveredInstance {
                base_url: cand.url,
                sources,
                healthy,
                auth_required: cand.auth_hint || auth_required_probe,
                local_pid: cand.local_pid,
                local_cmdline: cand.local_cmdline,
                ssh_target,
                mdns: cand.mdns,
                model,
                initial_metrics,
                topology,
            })
        }
    });

    let mut instances: Vec<DiscoveredInstance> = futures_util::future::join_all(probe_futs)
        .await
        .into_iter()
        .flatten()
        .collect();

    instances.sort_by_key(|inst| {
        let is_manual = inst.sources.contains(&DiscoverySource::Manual);
        let is_superalloy_mdns = inst
            .mdns
            .as_ref()
            .and_then(|m| m.product.as_deref())
            .is_some_and(|p| p.eq_ignore_ascii_case("superalloy") || p.eq_ignore_ascii_case("forge"));
        (!is_manual, !inst.healthy, !is_superalloy_mdns, inst.base_url.clone())
    });

    instances
}

fn extract_url_host(url: &str) -> Option<&str> {
    let without_scheme = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let authority = without_scheme.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().filter(|s| !s.is_empty())
    } else {
        authority.split(':').next().filter(|s| !s.is_empty())
    }
}

fn is_local_url(url: &str, hostname: &str) -> bool {
    let Some(h) = extract_url_host(url) else {
        return false;
    };
    matches!(h, "127.0.0.1" | "localhost" | "::1" | "0.0.0.0")
        || h.eq_ignore_ascii_case(hostname)
        || h.strip_suffix(".local")
            .is_some_and(|s| s.eq_ignore_ascii_case(hostname))
}

async fn resolve_topology(
    cand: &CandidateBuilder,
    hostname: &str,
    lattice_topology: Option<&ClusterTopology>,
    opts: &DiscoveryOptions,
) -> (ClusterTopology, Option<String>) {
    if let Some(lt) = lattice_topology
        && (opts.lattice_config.is_some()
            || opts.cluster.is_some()
            || opts.group.is_some()
            || cand.sources.contains(&DiscoverySource::Lattice))
    {
        return (lt.clone(), None);
    }

    let is_local = cand.local_pid.is_some() || is_local_url(&cand.url, hostname);
    if is_local {
        let host = hostname.to_string();
        let sa_bin = opts.superalloy_bin.clone();
        let res = tokio::task::spawn_blocking(move || {
            apple_silicon::sample_local_apple_silicon(&host, sa_bin.as_deref())
        })
        .await
        .unwrap_or_else(|e| Err(e.to_string()));
        let topo = match res {
            Ok(gpus) => ClusterTopology {
                mode: "apple-silicon".into(),
                cluster_name: None,
                group_name: None,
                group_id: None,
                hosts: vec![HostTopology {
                    host: hostname.to_string(),
                    address: Some("127.0.0.1".into()),
                    source: "apple-silicon".into(),
                    reachable: true,
                    error: None,
                    gpus,
                }],
            },
            Err(e) => ClusterTopology {
                mode: "local-no-telemetry".into(),
                cluster_name: None,
                group_name: None,
                group_id: None,
                hosts: vec![HostTopology {
                    host: hostname.to_string(),
                    address: Some("127.0.0.1".into()),
                    source: "apple-silicon".into(),
                    reachable: false,
                    error: Some(e),
                    gpus: Vec::new(),
                }],
            },
        };
        return (topo, None);
    }

    if opts.ssh_telemetry {
        let explicit_ssh = opts.ssh_host.clone();
        let ssh_user = opts.ssh_user.clone();
        let mdns_srv = cand.mdns.as_ref().map(|m| m.srv_target.clone());
        let url_host = extract_url_host(&cand.url).map(str::to_owned);
        if let Ok(Some((topo, target))) = tokio::task::spawn_blocking(move || {
            ssh::auto_probe_ssh_target(
                explicit_ssh.as_deref(),
                ssh_user.as_deref(),
                mdns_srv.as_deref(),
                url_host.as_deref(),
            )
        })
        .await
        {
            return (topo, Some(target));
        }
    }

    (
        ClusterTopology {
            mode: "remote-http-only".into(),
            cluster_name: None,
            group_name: None,
            group_id: None,
            hosts: Vec::new(),
        },
        None,
    )
}

#[derive(Default)]
struct CandidateBuilder {
    url: String,
    sources: Vec<DiscoverySource>,
    auth_hint: bool,
    local_pid: Option<u32>,
    local_cmdline: Option<String>,
    mdns: Option<MdnsAdvertisement>,
}

impl CandidateBuilder {
    fn new(url: String) -> Self {
        Self {
            url,
            ..Default::default()
        }
    }
}

pub fn normalize_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn servers_file_path(config_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = config_dir {
        return Some(dir.join("servers.txt"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/clink/servers.txt"))
}

pub fn load_saved_servers(config_dir: Option<&Path>) -> Vec<String> {
    let Some(path) = servers_file_path(config_dir) else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

pub fn save_server_url(url: &str, config_dir: Option<&Path>) -> std::io::Result<()> {
    let norm = normalize_url(url);
    if norm.is_empty() {
        return Ok(());
    }
    let Some(path) = servers_file_path(config_dir) else {
        return Ok(());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut existing = load_saved_servers(config_dir);
    if !existing.iter().any(|u| normalize_url(u) == norm) {
        existing.push(norm);
        std::fs::write(path, format!("{}\n", existing.join("\n")))?;
    }
    Ok(())
}

pub fn read_hostname() -> String {
    std::process::Command::new("hostname")
        .arg("-s")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "localhost".to_string())
}

pub fn format_gpu_summary(gpu: &GpuTelemetry) -> String {
    let tot_gb = gpu.memory_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let free_gb = gpu.memory_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let used_gb = (tot_gb - free_gb).max(0.0);
    let cores = gpu
        .gpu_core_count
        .map(|c| format!("{c}c"))
        .unwrap_or_else(|| "--".into());
    let util = gpu
        .utilization_pct
        .map(|u| format!("{u:>3}%"))
        .unwrap_or_else(|| " --%".into());
    let gpu_mem = gpu
        .gpu_in_use_bytes
        .map(|b| format!(" gpu_in_use={:.2}GiB", b as f64 / (1024.0 * 1024.0 * 1024.0)))
        .unwrap_or_default();
    let metal = match (gpu.supports_metal4, gpu.supports_apple10_nax) {
        (Some(true), Some(true)) => " [Metal4+NAX]",
        (Some(true), _) => " [Metal4]",
        _ => "",
    };
    let thr = if gpu.throttle_reasons.is_empty() {
        String::new()
    } else {
        format!(" THROTTLED:{}", gpu.throttle_reasons.join("+"))
    };
    format!(
        "{} ({}, {}) util={} mem={:.1}/{:.1}GiB{}{}{}",
        gpu.name, gpu.hardware_model, cores, util, used_gb, tot_gb, gpu_mem, metal, thr
    )
}

/// Background hardware telemetry sampler that records Apple Silicon / SSH / `lattice` metrics
/// periodically during a benchmark run and produces a `TelemetrySummary`.
pub struct TelemetrySampler {
    cancel: CancellationToken,
    state: Arc<Mutex<SamplerState>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

#[derive(Default)]
struct SamplerState {
    samples: usize,
    any_throttled: bool,
    throttle_events: BTreeSet<String>,
    per_gpu: BTreeMap<String, GpuAcc>,
}

#[derive(Default)]
struct GpuAcc {
    host: String,
    index: u32,
    uuid: String,
    name: String,
    hardware_model: String,
    gpu_core_count: Option<u32>,
    used_by_forge: bool,
    util_sum: f64,
    util_n: usize,
    peak_util: Option<u32>,
    peak_gpu_in_use_bytes: Option<u64>,
    peak_temp: Option<u32>,
    power_sum: f64,
    power_n: usize,
    peak_power: Option<f64>,
    throttles: BTreeSet<String>,
}

impl TelemetrySampler {
    pub fn start(
        instance: &DiscoveredInstance,
        superalloy_bin: Option<&Path>,
        lattice_config: Option<&Path>,
        cluster: Option<String>,
        group: Option<String>,
        on_sample: Option<Arc<dyn Fn(ClusterTopology) + Send + Sync>>,
    ) -> Self {
        let cancel = CancellationToken::new();
        let state = Arc::new(Mutex::new(SamplerState::default()));
        let mode = instance.topology.mode.clone();
        let ssh_target = instance.ssh_target.clone();
        let sa_bin = superalloy_bin.map(PathBuf::from);
        let lat_cfg = lattice_config.map(PathBuf::from);
        let hostname = read_hostname();

        // Seed initial snapshot so even sub-second runs have a telemetry sample.
        record_topology(&state, &instance.topology);

        let st_clone = Arc::clone(&state);
        let cancel_clone = cancel.clone();
        let handle = tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(1));
            iv.tick().await;
            loop {
                tokio::select! {
                    _ = cancel_clone.cancelled() => break,
                    _ = iv.tick() => {
                        let topo_opt = if mode == "apple-silicon" {
                            let h = hostname.clone();
                            let sb = sa_bin.clone();
                            tokio::task::spawn_blocking(move || {
                                apple_silicon::sample_local_apple_silicon(&h, sb.as_deref()).ok().map(|gpus| {
                                    ClusterTopology {
                                        mode: "apple-silicon".into(),
                                        cluster_name: None,
                                        group_name: None,
                                        group_id: None,
                                        hosts: vec![HostTopology {
                                            host: h,
                                            address: Some("127.0.0.1".into()),
                                            source: "apple-silicon".into(),
                                            reachable: true,
                                            error: None,
                                            gpus,
                                        }],
                                    }
                                })
                            }).await.ok().flatten()
                        } else if mode == "ssh-macos" {
                            if let Some(ref target) = ssh_target {
                                let t = target.clone();
                                tokio::task::spawn_blocking(move || ssh::sample_remote_macos_ssh(&t).ok())
                                    .await
                                    .ok()
                                    .flatten()
                            } else {
                                None
                            }
                        } else if mode == "lattice" {
                            let lc_path = lat_cfg.clone();
                            let cl = cluster.clone();
                            let gr = group.clone();
                            tokio::task::spawn_blocking(move || {
                                LatticeClient::try_load(lc_path.as_deref(), cl, gr)
                                    .map(|c| c.poll_topology(true))
                            }).await.ok().flatten()
                        } else {
                            None
                        };

                        if let Some(topo) = topo_opt {
                            record_topology(&st_clone, &topo);
                            if let Some(ref cb) = on_sample {
                                cb(topo);
                            }
                        }
                    }
                }
            }
        });

        Self {
            cancel,
            state,
            handle: Some(handle),
        }
    }

    pub async fn stop_and_summarize(mut self) -> TelemetrySummary {
        self.cancel.cancel();
        if let Some(h) = self.handle.take() {
            let _ = h.await;
        }
        let guard = self.state.lock().unwrap();
        let per_gpu = guard
            .per_gpu
            .values()
            .map(|a| GpuRunAggregate {
                host: a.host.clone(),
                index: a.index,
                uuid: a.uuid.clone(),
                name: a.name.clone(),
                hardware_model: a.hardware_model.clone(),
                gpu_core_count: a.gpu_core_count,
                used_by_forge: a.used_by_forge,
                avg_util_pct: (a.util_n > 0).then_some(a.util_sum / a.util_n as f64),
                peak_util_pct: a.peak_util,
                peak_gpu_in_use_bytes: a.peak_gpu_in_use_bytes,
                peak_temp_c: a.peak_temp,
                avg_power_w: (a.power_n > 0).then_some(a.power_sum / a.power_n as f64),
                peak_power_w: a.peak_power,
                throttle_reasons_seen: a.throttles.iter().cloned().collect(),
            })
            .collect();
        TelemetrySummary {
            samples: guard.samples,
            any_throttled: guard.any_throttled,
            throttle_events: guard.throttle_events.iter().cloned().collect(),
            per_gpu,
        }
    }
}

fn record_topology(state: &Arc<Mutex<SamplerState>>, topo: &ClusterTopology) {
    let Ok(mut guard) = state.lock() else {
        return;
    };
    let gpus: Vec<&GpuTelemetry> = topo.hosts.iter().flat_map(|h| h.gpus.iter()).collect();
    if gpus.is_empty() {
        return;
    }
    guard.samples += 1;
    for g in gpus {
        let key = format!("{}:{}:{}", g.host, g.index, g.uuid);
        let acc = guard.per_gpu.entry(key).or_insert_with(|| GpuAcc {
            host: g.host.clone(),
            index: g.index,
            uuid: g.uuid.clone(),
            name: g.name.clone(),
            hardware_model: g.hardware_model.clone(),
            gpu_core_count: g.gpu_core_count,
            used_by_forge: g.used_by_forge,
            ..Default::default()
        });
        if let Some(u) = g.utilization_pct {
            acc.util_sum += u as f64;
            acc.util_n += 1;
            acc.peak_util = Some(acc.peak_util.map_or(u, |p| p.max(u)));
        }
        if let Some(b) = g.gpu_in_use_bytes {
            acc.peak_gpu_in_use_bytes = Some(acc.peak_gpu_in_use_bytes.map_or(b, |p| p.max(b)));
        }
        if let Some(t) = g.temperature_c {
            acc.peak_temp = Some(acc.peak_temp.map_or(t, |p| p.max(t)));
        }
        if let Some(p) = g.power_watts {
            acc.power_sum += p;
            acc.power_n += 1;
            acc.peak_power = Some(acc.peak_power.map_or(p, |pk| pk.max(p)));
        }
        for r in &g.throttle_reasons {
            acc.throttles.insert(r.clone());
        }
        if g.used_by_forge && !g.throttle_reasons.is_empty() {
            guard.any_throttled = true;
            for r in &g.throttle_reasons {
                guard.throttle_events.insert(format!("{}: {}", g.host, r));
            }
        }
    }
}
