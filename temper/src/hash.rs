//! Prefix hashing (`HASH_BLOCK_TOKENS = 64` BLAKE2b-128 chained keys),
//! domain-separated `offload_identity`, and `CacheGeometry` 16-byte layout fingerprinting.

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use serde::{Deserialize, Serialize};

use crate::error::TemperError;

/// Token block granularity for chained BLAKE2b-128 prefix keys, decoupled from physical `page_tokens`.
pub const HASH_BLOCK_TOKENS: u64 = 64;

/// Fixed domain separator for `offload_identity`.
pub const OFFLOAD_IDENTITY_DOMAIN: &[u8] = b"superalloy-prefix-state-v1";

/// Fixed domain separator for core-parameter prefix salting (`#505`).
pub const CORE_PARAMS_PREFIX_DOMAIN: &[u8] = b"superalloy-core-params-v1";

/// Continuation-state mode domain-separating checkpoints so ordinary-decode checkpoints
/// never load into speculative runs even when physical layouts match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum StateMode {
    Ordinary = 1,
    LearnedSpeculation = 2,
    CopySpeculation = 3,
}

impl StateMode {
    pub fn as_domain_bytes(self) -> &'static [u8] {
        match self {
            StateMode::Ordinary => b"ordinary",
            StateMode::LearnedSpeculation => b"learned-speculation",
            StateMode::CopySpeculation => b"copy-speculation",
        }
    }
}

/// 32-byte domain-separated offload identity derived from `(model_id, state_mode)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OffloadIdentity(pub [u8; 32]);

impl OffloadIdentity {
    /// Compute `BLAKE2b-256("superalloy-prefix-state-v1", model_id, state_mode)`.
    pub fn derive(model_id: &str, state_mode: StateMode) -> Self {
        let mut hasher = Blake2bVar::new(32).expect("BLAKE2b-256 valid");
        hasher.update(OFFLOAD_IDENTITY_DOMAIN);
        hasher.update(&(model_id.len() as u64).to_le_bytes());
        hasher.update(model_id.as_bytes());
        let mode_bytes = state_mode.as_domain_bytes();
        hasher.update(&(mode_bytes.len() as u64).to_le_bytes());
        hasher.update(mode_bytes);
        let mut out = [0u8; 32];
        hasher
            .finalize_variable(&mut out)
            .expect("BLAKE2b-256 finalize");
        Self(out)
    }

    pub fn prefix_hex(&self) -> String {
        hex::encode(&self.0[..8])
    }

    pub fn full_hex(&self) -> String {
        hex::encode(self.0)
    }
}

/// Exact endpoint key identifying a token prefix `(consumed_tokens, blake2b_128_digest)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PrefixKey {
    pub consumed_tokens: u64,
    pub digest: [u8; 16],
}

impl PrefixKey {
    /// Deterministic filename stem `<consumed_hex16>-<digest_hex32>`.
    pub fn record_stem(&self) -> String {
        format!("{:016x}-{}", self.consumed_tokens, hex::encode(self.digest))
    }

    pub fn record_filename(&self) -> String {
        format!("{}.ckpt", self.record_stem())
    }
}

/// Precomputed chained 64-token BLAKE2b-128 prefix history for a request token sequence.
///
/// Supports O(1) exact `key_at(consumed)` computation (hashing at most `HASH_BLOCK_TOKENS`
/// trailing tokens from the nearest aligned block) and O(1) lookup bucket traversal.
#[derive(Debug, Clone)]
pub struct PrefixHistory {
    model_seed: [u8; 16],
    tokens: Vec<u32>,
    /// `block_digests[k]` is the chained BLAKE2b-128 digest after `k * HASH_BLOCK_TOKENS` tokens.
    /// `block_digests[0]` is the root seed digest (0 tokens).
    block_digests: Vec<[u8; 16]>,
}

impl PrefixHistory {
    /// Build a chained BLAKE2b-128 history over `tokens` scoped by `offload_identity`.
    pub fn new(identity: OffloadIdentity, tokens: &[u32]) -> Self {
        Self::from_seed(root_seed_digest(identity), tokens)
    }

    /// Build a chained BLAKE2b-128 history over `tokens` scoped by `offload_identity` and
    /// domain-separated by resolved `(name, value)` core parameters that affect prefix state.
    ///
    /// When `core_params` is empty, returns the exact same [`PrefixHistory`] as
    /// [`PrefixHistory::new`].
    pub fn with_core_parameters(
        offload_identity: OffloadIdentity,
        tokens: &[u32],
        core_params: &[(&str, f32)],
    ) -> Self {
        let base_seed = root_seed_digest(offload_identity);
        if core_params.is_empty() {
            return Self::from_seed(base_seed, tokens);
        }
        let salted_seed = fold_core_params_seed(base_seed, core_params);
        Self::from_seed(salted_seed, tokens)
    }

    fn from_seed(model_seed: [u8; 16], tokens: &[u32]) -> Self {
        let num_full_blocks = tokens.len() / (HASH_BLOCK_TOKENS as usize);
        let mut block_digests = Vec::with_capacity(num_full_blocks + 1);
        block_digests.push(model_seed);

        let mut prev = model_seed;
        for b in 0..num_full_blocks {
            let start = b * (HASH_BLOCK_TOKENS as usize);
            let end = start + (HASH_BLOCK_TOKENS as usize);
            prev = chain_block_digest(prev, &tokens[start..end], end as u64);
            block_digests.push(prev);
        }

        Self {
            model_seed,
            tokens: tokens.to_vec(),
            block_digests,
        }
    }

    pub fn len(&self) -> u64 {
        self.tokens.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Root bucket digest (for endpoints with `consumed_tokens < HASH_BLOCK_TOKENS`).
    pub fn root_bucket_digest(&self) -> [u8; 16] {
        self.model_seed
    }

    /// Return the aligned 64-token bucket digest at or below `consumed_tokens`.
    pub fn bucket_digest_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        if consumed_tokens > self.len() {
            return None;
        }
        let block_idx = (consumed_tokens / HASH_BLOCK_TOKENS) as usize;
        self.block_digests.get(block_idx).copied()
    }

    /// Compute the exact endpoint [`PrefixKey`] for the first `consumed_tokens` tokens.
    /// Costs at most one BLAKE2b-128 hash over `< 64` tokens.
    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        if consumed_tokens > self.len() {
            return None;
        }
        let block_idx = (consumed_tokens / HASH_BLOCK_TOKENS) as usize;
        let base_digest = self.block_digests[block_idx];
        let rem_start = block_idx * (HASH_BLOCK_TOKENS as usize);
        let rem_end = consumed_tokens as usize;
        let digest = if rem_start == rem_end {
            base_digest
        } else {
            chain_block_digest(base_digest, &self.tokens[rem_start..rem_end], consumed_tokens)
        };
        Some(PrefixKey {
            consumed_tokens,
            digest,
        })
    }

    /// Iterate aligned 64-token boundary bucket digests from the longest boundary at or below
    /// `max_consumed` down to the block containing `min_consumed` (inclusive).
    pub fn bucket_digests_descending(
        &self,
        max_consumed: u64,
        min_consumed: u64,
    ) -> impl Iterator<Item = (u64, [u8; 16])> + '_ {
        let clamped_max = max_consumed.min(self.len());
        let top_block = (clamped_max / HASH_BLOCK_TOKENS) as usize;
        let low_block = (min_consumed.min(clamped_max) / HASH_BLOCK_TOKENS) as usize;
        (low_block..=top_block).rev().map(move |b| {
            let boundary_tokens = (b as u64) * HASH_BLOCK_TOKENS;
            (boundary_tokens, self.block_digests[b])
        })
    }
}

fn root_seed_digest(identity: OffloadIdentity) -> [u8; 16] {
    let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 valid");
    hasher.update(b"superalloy-prefix-root-v1");
    hasher.update(&identity.0);
    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("BLAKE2b-128 finalize");
    out
}

fn fold_core_params_seed(base_seed: [u8; 16], core_params: &[(&str, f32)]) -> [u8; 16] {
    let mut sorted: Vec<(&str, u32)> = core_params
        .iter()
        .map(|&(name, val)| {
            let bits = if val == 0.0 {
                0.0f32.to_bits()
            } else {
                val.to_bits()
            };
            (name, bits)
        })
        .collect();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));

    let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 valid");
    hasher.update(CORE_PARAMS_PREFIX_DOMAIN);
    hasher.update(&base_seed);
    hasher.update(&(sorted.len() as u64).to_le_bytes());
    for (name, bits) in sorted {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&bits.to_le_bytes());
    }
    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("BLAKE2b-128 finalize");
    out
}

fn chain_block_digest(prev: [u8; 16], tokens: &[u32], total_consumed: u64) -> [u8; 16] {
    let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 valid");
    hasher.update(&prev);
    hasher.update(&total_consumed.to_le_bytes());
    hasher.update(&(tokens.len() as u64).to_le_bytes());
    for &tok in tokens {
        hasher.update(&tok.to_le_bytes());
    }
    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("BLAKE2b-128 finalize");
    out
}

/// Named page plane inside a rank's `KV_PAGES` allocation group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagePlaneSpec {
    pub name: String,
    pub unit_bytes: u64,
}

/// Per-rank physical cache layout (independent of `LoadOptions` concurrency or verification width).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheGeometry {
    pub ranks: u32,
    pub page_tokens: u64,
    pub planes: Vec<PagePlaneSpec>,
    pub row_plane_name: String,
    pub row_bytes: u64,
}

impl CacheGeometry {
    pub fn validate(&self) -> Result<(), TemperError> {
        if self.ranks == 0 {
            return Err(TemperError::Checkpoint(
                "CacheGeometry.ranks must be >= 1".to_string(),
            ));
        }
        if !matches!(self.page_tokens, 16 | 32 | 64 | 128 | 256) {
            return Err(TemperError::Checkpoint(format!(
                "invalid page_tokens {} (must be 16, 32, 64, 128, or 256)",
                self.page_tokens
            )));
        }
        if self.planes.is_empty() {
            return Err(TemperError::Checkpoint(
                "CacheGeometry.planes must be non-empty".to_string(),
            ));
        }
        let mut names = std::collections::HashSet::new();
        for p in &self.planes {
            if p.name.is_empty() || p.unit_bytes == 0 {
                return Err(TemperError::Checkpoint(
                    "PagePlaneSpec must have non-empty name and unit_bytes > 0".to_string(),
                ));
            }
            if !names.insert(p.name.as_str()) {
                return Err(TemperError::Checkpoint(format!(
                    "duplicate PagePlaneSpec name `{}`",
                    p.name
                )));
            }
        }
        if self.row_plane_name.is_empty() || self.row_bytes == 0 || self.row_bytes % 256 != 0 {
            return Err(TemperError::Checkpoint(
                "CacheGeometry row_plane_name must be non-empty and row_bytes a positive multiple of 256"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Unpadded bytes for one logical page across all planes on one rank.
    pub fn per_rank_page_bytes(&self) -> u64 {
        self.planes.iter().map(|p| p.unit_bytes).sum()
    }

    /// Unpadded bytes for one logical page across all ranks.
    pub fn total_page_bytes(&self) -> u64 {
        self.per_rank_page_bytes() * u64::from(self.ranks)
    }

    /// Unpadded bytes for one continuation row across all ranks.
    pub fn total_row_bytes(&self) -> u64 {
        self.row_bytes * u64::from(self.ranks)
    }

    /// Ordered plane list sorted deterministically by plane name.
    pub fn ordered_planes(&self) -> Vec<&PagePlaneSpec> {
        let mut v: Vec<&PagePlaneSpec> = self.planes.iter().collect();
        v.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        v
    }

    /// Deterministic 16-byte BLAKE2b-128 layout fingerprint covering rank count, `page_tokens`,
    /// ordered plane names/sizes, and row plane name/size.
    pub fn layout_fingerprint(&self) -> [u8; 16] {
        let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 valid");
        hasher.update(b"superalloy-cache-geometry-v1");
        hasher.update(&self.ranks.to_le_bytes());
        hasher.update(&self.page_tokens.to_le_bytes());
        let ordered = self.ordered_planes();
        hasher.update(&(ordered.len() as u64).to_le_bytes());
        for p in ordered {
            hasher.update(&(p.name.len() as u64).to_le_bytes());
            hasher.update(p.name.as_bytes());
            hasher.update(&p.unit_bytes.to_le_bytes());
        }
        hasher.update(&(self.row_plane_name.len() as u64).to_le_bytes());
        hasher.update(self.row_plane_name.as_bytes());
        hasher.update(&self.row_bytes.to_le_bytes());

        let mut out = [0u8; 16];
        hasher
            .finalize_variable(&mut out)
            .expect("BLAKE2b-128 finalize");
        out
    }

    /// Canonical namespace directory name `<identity_prefix>-<fingerprint_hex>`.
    pub fn namespace_dir_name(&self, identity: OffloadIdentity) -> String {
        format!(
            "{}-{}",
            identity.prefix_hex(),
            hex::encode(self.layout_fingerprint())
        )
    }
}
