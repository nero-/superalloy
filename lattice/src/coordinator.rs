//! Rank coordinator trait and single-rank M1 implementation (zero network I/O).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::LatticeError;
use crate::topology::{RankId, WorldTopology};

/// Collective operation kinds supported by the future M5 TB5 RDMA/JACCL transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectiveKind {
    AllReduceSum,
    ReduceScatter,
    AllGather,
    Barrier,
}

/// Per-step rank consensus vote exchanged across tensor-parallel peers after GPU completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankConsensus {
    pub sequence: u64,
    pub status_code: i32,
    pub completion_digest: [u8; 32],
}

/// Rank coordination contract shared by single-rank M1 serving and multi-Mac M5 deployments.
pub trait RankCoordinator: Send + Sync {
    fn topology(&self) -> &WorldTopology;

    fn local_rank(&self) -> RankId {
        self.topology().local_rank()
    }

    fn world_size(&self) -> u32 {
        self.topology().world_size()
    }

    /// Synchronize all ranks at step `sequence`.
    fn barrier(&self, sequence: u64) -> Result<(), LatticeError>;

    /// Exchange and verify per-step completion consensus across all ranks.
    ///
    /// Returns the agreed [`RankConsensus`] or [`LatticeError::ConsensusMismatch`] if any peer
    /// diverges (which transitions the executor permanently to `Poisoned`).
    fn exchange_consensus(&self, local: RankConsensus) -> Result<RankConsensus, LatticeError>;

    /// Mark the coordinator shut down cleanly.
    fn shutdown(&self);
}

/// M1 single-rank coordinator requiring zero sockets or RDMA transport.
#[derive(Debug)]
pub struct SingleRankCoordinator {
    topology: WorldTopology,
    last_sequence: AtomicU64,
    shut_down: AtomicBool,
}

impl SingleRankCoordinator {
    pub fn new(device_ordinal: u32) -> Self {
        Self {
            topology: WorldTopology::single_rank_on_device(device_ordinal),
            last_sequence: AtomicU64::new(0),
            shut_down: AtomicBool::new(false),
        }
    }

    pub fn last_sequence(&self) -> u64 {
        self.last_sequence.load(Ordering::Acquire)
    }

    pub fn is_shut_down(&self) -> bool {
        self.shut_down.load(Ordering::Acquire)
    }
}

impl Default for SingleRankCoordinator {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RankCoordinator for SingleRankCoordinator {
    fn topology(&self) -> &WorldTopology {
        &self.topology
    }

    fn barrier(&self, sequence: u64) -> Result<(), LatticeError> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(LatticeError::ShutDown);
        }
        self.last_sequence.fetch_max(sequence, Ordering::AcqRel);
        Ok(())
    }

    fn exchange_consensus(&self, local: RankConsensus) -> Result<RankConsensus, LatticeError> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(LatticeError::ShutDown);
        }
        self.last_sequence
            .fetch_max(local.sequence, Ordering::AcqRel);
        Ok(local)
    }

    fn shutdown(&self) {
        self.shut_down.store(true, Ordering::Release);
    }
}
