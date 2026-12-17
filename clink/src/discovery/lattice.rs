//! Multi-Mac `lattice` cluster discovery (`~/.config/superalloy/lattice.toml` or `--lattice-config`)
//! for TB5 RDMA/JACCL Mac Studio M5 Ultra clusters (TP2 / TP4 / TP8).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::discovery::ssh::sample_remote_macos_ssh;
use crate::models::{ClusterTopology, GpuTelemetry, HostTopology};

#[derive(Clone, Debug)]
pub struct LatticeRankHint {
    pub cluster: String,
    pub group: String,
    pub url: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct LatticeConfigFile {
    default_cluster: Option<String>,
    clusters: BTreeMap<String, LatticeClusterConfig>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct LatticeClusterConfig {
    name: Option<String>,
    group: Option<String>,
    serve_url: Option<String>,
    ranks: Vec<LatticeRankConfig>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct LatticeRankConfig {
    rank: usize,
    host: String,
    ssh_target: Option<String>,
    port: u16,
    serve_port: Option<u16>,
    device_ordinal: u32,
}

#[derive(Clone, Debug)]
pub struct LatticeClient {
    cluster_name: String,
    group_name: Option<String>,
    cluster: LatticeClusterConfig,
}

impl LatticeClient {
    pub fn try_load(
        explicit_path: Option<&Path>,
        cluster_override: Option<String>,
        group_override: Option<String>,
    ) -> Option<Self> {
        let path = explicit_path
            .map(PathBuf::from)
            .or_else(default_lattice_config_path)?;
        let raw = fs::read_to_string(&path).ok()?;
        Self::parse_toml(&raw, cluster_override, group_override)
    }

    pub fn parse_toml(
        raw: &str,
        cluster_override: Option<String>,
        group_override: Option<String>,
    ) -> Option<Self> {
        let cfg: LatticeConfigFile = toml::from_str(raw).ok()?;
        let name = cluster_override
            .or(cfg.default_cluster)
            .or_else(|| cfg.clusters.keys().next().cloned())?;
        let cluster = cfg.clusters.get(&name)?.clone();
        let group_name = group_override.or_else(|| cluster.group.clone());
        Some(Self {
            cluster_name: cluster.name.clone().unwrap_or(name),
            group_name,
            cluster,
        })
    }

    pub fn discover_rank0_endpoints(&self) -> Vec<LatticeRankHint> {
        let mut hints = Vec::new();
        let group = self
            .group_name
            .clone()
            .unwrap_or_else(|| format!("tp{}", self.cluster.ranks.len().max(1)));

        if let Some(ref url) = self.cluster.serve_url {
            hints.push(LatticeRankHint {
                cluster: self.cluster_name.clone(),
                group: group.clone(),
                url: url.clone(),
            });
            return hints;
        }
        if let Some(rank0) = self.cluster.ranks.iter().find(|r| r.rank == 0)
            .or_else(|| self.cluster.ranks.first())
        {
            let port = rank0.serve_port.unwrap_or(8000);
            hints.push(LatticeRankHint {
                cluster: self.cluster_name.clone(),
                group,
                url: format!("http://{}:{port}", rank0.host),
            });
        }
        hints
    }

    pub fn poll_topology(&self, allow_ssh: bool) -> ClusterTopology {
        let mut hosts = Vec::new();
        let group_label = self
            .group_name
            .clone()
            .unwrap_or_else(|| format!("tp{}", self.cluster.ranks.len().max(1)));

        for rank in &self.cluster.ranks {
            let ssh_dest = rank.ssh_target.as_deref().unwrap_or(&rank.host);
            let mut host_topo = if allow_ssh {
                match sample_remote_macos_ssh(ssh_dest) {
                    Ok(mut t) if !t.hosts.is_empty() => t.hosts.remove(0),
                    Ok(_) => HostTopology {
                        host: rank.host.clone(),
                        address: Some(format!("{}:{}", rank.host, rank.port)),
                        source: "lattice".into(),
                        reachable: false,
                        error: Some("empty telemetry".into()),
                        gpus: Vec::new(),
                    },
                    Err(e) => HostTopology {
                        host: rank.host.clone(),
                        address: Some(format!("{}:{}", rank.host, rank.port)),
                        source: "lattice".into(),
                        reachable: false,
                        error: Some(e),
                        gpus: vec![placeholder_rank_gpu(rank, &group_label)],
                    },
                }
            } else {
                HostTopology {
                    host: rank.host.clone(),
                    address: Some(format!("{}:{}", rank.host, rank.port)),
                    source: "lattice".into(),
                    reachable: true,
                    error: None,
                    gpus: vec![placeholder_rank_gpu(rank, &group_label)],
                }
            };

            host_topo.source = "lattice".into();
            for gpu in &mut host_topo.gpus {
                gpu.used_by_forge = true;
                gpu.lattice_group = Some(group_label.clone());
                gpu.lattice_rank = Some(rank.rank);
            }
            hosts.push(host_topo);
        }

        ClusterTopology {
            mode: "lattice".into(),
            cluster_name: Some(self.cluster_name.clone()),
            group_name: Some(group_label),
            group_id: None,
            hosts,
        }
    }
}

fn placeholder_rank_gpu(rank: &LatticeRankConfig, group: &str) -> GpuTelemetry {
    GpuTelemetry {
        host: rank.host.clone(),
        index: rank.device_ordinal,
        uuid: format!("lattice-{}-rank{}", rank.host, rank.rank),
        name: "Apple Silicon (lattice rank)".into(),
        hardware_model: "Mac Studio".into(),
        used_by_forge: true,
        lattice_group: Some(group.to_string()),
        lattice_rank: Some(rank.rank),
        ..Default::default()
    }
}

fn default_lattice_config_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let p = home.join(".config/superalloy/lattice.toml");
    p.is_file().then_some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lattice_tp4_toml_and_discovers_rank0() {
        let toml_src = r#"
default_cluster = "studio-quad"

[clusters.studio-quad]
group = "tp4-ultra"
serve_url = "http://studio-0.local:8000"

[[clusters.studio-quad.ranks]]
rank = 0
host = "studio-0.local"
port = 9000
device_ordinal = 0

[[clusters.studio-quad.ranks]]
rank = 1
host = "studio-1.local"
port = 9001
device_ordinal = 0
"#;
        let client = LatticeClient::parse_toml(toml_src, None, None).expect("parse lattice");
        let hints = client.discover_rank0_endpoints();
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].url, "http://studio-0.local:8000");
        assert_eq!(hints[0].group, "tp4-ultra");

        let topo = client.poll_topology(false);
        assert_eq!(topo.mode, "lattice");
        assert_eq!(topo.hosts.len(), 2);
        assert_eq!(topo.hosts[0].gpus[0].lattice_rank, Some(0));
        assert_eq!(topo.hosts[1].gpus[0].lattice_rank, Some(1));
    }
}
