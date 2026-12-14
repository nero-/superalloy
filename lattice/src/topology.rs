//! Rank identity and validated world topology descriptors (`TP1` in M1; `TP2..=TP16` for M5).

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::LatticeError;

/// Maximum supported tensor-parallel world size across TB5 RDMA/JACCL nodes.
pub const MAX_WORLD_SIZE: u32 = 16;

/// Zero-based rank identifier within a tensor-parallel world (`0..world_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RankId(pub u32);

impl fmt::Display for RankId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rank-{}", self.0)
    }
}

/// Network and device endpoint descriptor for one participating rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankEndpoint {
    pub rank: RankId,
    pub host: String,
    pub port: u16,
    pub device_ordinal: u32,
}

/// Validated tensor-parallel world topology descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldTopology {
    world_size: u32,
    local_rank: RankId,
    endpoints: Vec<RankEndpoint>,
}

impl WorldTopology {
    /// Default single-rank local topology used throughout M1–M4.
    pub fn single_rank() -> Self {
        Self::single_rank_on_device(0)
    }

    /// Single-rank local topology pinned to a specific Metal device ordinal.
    pub fn single_rank_on_device(device_ordinal: u32) -> Self {
        Self {
            world_size: 1,
            local_rank: RankId(0),
            endpoints: vec![RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".to_string(),
                port: 0,
                device_ordinal,
            }],
        }
    }

    /// Construct and validate a multi-rank (`TP1`, `TP2`, `TP4`, `TP8`, `TP16`) world topology.
    pub fn new(
        world_size: u32,
        local_rank: RankId,
        mut endpoints: Vec<RankEndpoint>,
    ) -> Result<Self, LatticeError> {
        if world_size == 0 || world_size > MAX_WORLD_SIZE || !world_size.is_power_of_two() {
            return Err(LatticeError::InvalidTopology(format!(
                "world_size {world_size} must be a power of two in 1..={MAX_WORLD_SIZE}"
            )));
        }
        if local_rank.0 >= world_size {
            return Err(LatticeError::InvalidTopology(format!(
                "local_rank {} out of bounds for world_size {world_size}",
                local_rank.0
            )));
        }
        if endpoints.len() != world_size as usize {
            return Err(LatticeError::InvalidTopology(format!(
                "expected {world_size} rank endpoints, got {}",
                endpoints.len()
            )));
        }
        let mut seen = HashSet::with_capacity(endpoints.len());
        for ep in &endpoints {
            if ep.rank.0 >= world_size {
                return Err(LatticeError::InvalidTopology(format!(
                    "endpoint rank {} exceeds world_size {world_size}",
                    ep.rank.0
                )));
            }
            if ep.host.is_empty() {
                return Err(LatticeError::InvalidTopology(format!(
                    "endpoint for rank {} has empty host",
                    ep.rank.0
                )));
            }
            if !seen.insert(ep.rank) {
                return Err(LatticeError::InvalidTopology(format!(
                    "duplicate endpoint for rank {}",
                    ep.rank.0
                )));
            }
        }
        endpoints.sort_unstable_by_key(|e| e.rank);
        Ok(Self {
            world_size,
            local_rank,
            endpoints,
        })
    }

    #[inline]
    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    #[inline]
    pub fn local_rank(&self) -> RankId {
        self.local_rank
    }

    #[inline]
    pub fn is_single_rank(&self) -> bool {
        self.world_size == 1
    }

    #[inline]
    pub fn is_leader(&self) -> bool {
        self.local_rank.0 == 0
    }

    pub fn endpoints(&self) -> &[RankEndpoint] {
        &self.endpoints
    }

    pub fn endpoint(&self, rank: RankId) -> Option<&RankEndpoint> {
        self.endpoints.get(rank.0 as usize)
    }

    /// Deterministic SHA-256 fingerprint over the sorted topology endpoints.
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"superalloy-lattice-topology-v1");
        hasher.update(self.world_size.to_le_bytes());
        for ep in &self.endpoints {
            hasher.update(ep.rank.0.to_le_bytes());
            hasher.update((ep.host.len() as u32).to_le_bytes());
            hasher.update(ep.host.as_bytes());
            hasher.update(ep.port.to_le_bytes());
            hasher.update(ep.device_ordinal.to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }
}
