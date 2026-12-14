//! Ed25519 signed capability grants for multi-Mac `lattice` control plane authorization.

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::LatticeError;
use crate::topology::RankId;

/// Cryptographic domain separator for `lattice` signed grants.
pub const GRANT_SIGNATURE_DOMAIN: &[u8] = b"superalloy-lattice-grant-v1";

/// Scoped operations authorized by a [`SignedGrant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantScope {
    Serve,
    Inspect,
    Prepare,
    Transfer,
}

/// Canonical capability claims covered by an Ed25519 grant signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrantClaims {
    pub grant_id: String,
    pub issuer_namespace: String,
    pub core_id_hex: String,
    pub world_size: u32,
    pub allowed_ranks: Vec<RankId>,
    pub scopes: Vec<GrantScope>,
    pub issued_at_unix_s: u64,
    pub expires_at_unix_s: u64,
}

impl GrantClaims {
    /// Validate structural invariants of the grant claims before signing or trusting.
    pub fn validate(&self) -> Result<(), LatticeError> {
        if self.grant_id.is_empty() {
            return Err(LatticeError::GrantVerification(
                "grant_id must be non-empty".to_string(),
            ));
        }
        if self.issuer_namespace.is_empty() {
            return Err(LatticeError::GrantVerification(
                "issuer_namespace must be non-empty".to_string(),
            ));
        }
        if self.world_size == 0 || !self.world_size.is_power_of_two() || self.world_size > 16 {
            return Err(LatticeError::GrantVerification(format!(
                "invalid grant world_size {}",
                self.world_size
            )));
        }
        if self.allowed_ranks.is_empty() {
            return Err(LatticeError::GrantVerification(
                "allowed_ranks must be non-empty".to_string(),
            ));
        }
        for r in &self.allowed_ranks {
            if r.0 >= self.world_size {
                return Err(LatticeError::GrantVerification(format!(
                    "allowed rank {} out of bounds for world_size {}",
                    r.0, self.world_size
                )));
            }
        }
        if self.scopes.is_empty() {
            return Err(LatticeError::GrantVerification(
                "scopes must be non-empty".to_string(),
            ));
        }
        if self.expires_at_unix_s <= self.issued_at_unix_s {
            return Err(LatticeError::GrantVerification(
                "expires_at_unix_s must be strictly greater than issued_at_unix_s".to_string(),
            ));
        }
        Ok(())
    }

    pub fn allows_rank(&self, rank: RankId) -> bool {
        self.allowed_ranks.contains(&rank)
    }

    pub fn allows_scope(&self, scope: GrantScope) -> bool {
        self.scopes.contains(&scope)
    }
}

/// Cryptographically signed Ed25519 capability grant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedGrant {
    /// Exact serialized JSON bytes of [`GrantClaims`] covered by the signature.
    pub claims_bytes: Vec<u8>,
    /// 32-byte SHA-256 fingerprint of the issuer's Ed25519 verifying key.
    pub signer_fingerprint: [u8; 32],
    /// 64-byte Ed25519 signature over `GRANT_SIGNATURE_DOMAIN || len || claims_bytes`.
    pub signature: Vec<u8>,
}

fn signing_payload(claims_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(GRANT_SIGNATURE_DOMAIN.len() + 8 + claims_bytes.len());
    out.extend_from_slice(GRANT_SIGNATURE_DOMAIN);
    out.extend_from_slice(&(claims_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(claims_bytes);
    out
}

pub fn verifying_key_fingerprint(vk: &VerifyingKey) -> [u8; 32] {
    let digest = Sha256::digest(vk.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

impl SignedGrant {
    /// Sign validated [`GrantClaims`] with an Ed25519 signing key.
    pub fn sign(signing_key: &SigningKey, claims: &GrantClaims) -> Result<Self, LatticeError> {
        claims.validate()?;
        let claims_bytes = serde_json::to_vec(claims)?;
        let payload = signing_payload(&claims_bytes);
        let sig = signing_key.sign(&payload).to_bytes().to_vec();
        let fp = verifying_key_fingerprint(&signing_key.verifying_key());
        Ok(Self {
            claims_bytes,
            signer_fingerprint: fp,
            signature: sig,
        })
    }

    /// Verify signature, signer fingerprint, structural validity, and wall-clock expiration.
    pub fn verify(
        &self,
        verifying_key: &VerifyingKey,
        now_unix_s: u64,
    ) -> Result<GrantClaims, LatticeError> {
        let expected_fp = verifying_key_fingerprint(verifying_key);
        if self.signer_fingerprint != expected_fp {
            return Err(LatticeError::GrantVerification(format!(
                "signer fingerprint mismatch: grant has {}, key has {}",
                hex::encode(self.signer_fingerprint),
                hex::encode(expected_fp)
            )));
        }
        let sig_arr: [u8; 64] = self.signature.as_slice().try_into().map_err(|_| {
            LatticeError::GrantVerification(format!(
                "invalid signature length {} (expected 64)",
                self.signature.len()
            ))
        })?;
        let sig = Signature::from_bytes(&sig_arr);
        let payload = signing_payload(&self.claims_bytes);
        verifying_key.verify(&payload, &sig).map_err(|e| {
            LatticeError::GrantVerification(format!("Ed25519 signature verification failed: {e}"))
        })?;

        let claims: GrantClaims = serde_json::from_slice(&self.claims_bytes)?;
        claims.validate()?;

        if now_unix_s >= claims.expires_at_unix_s {
            return Err(LatticeError::GrantExpired {
                now_unix_s,
                expires_at_unix_s: claims.expires_at_unix_s,
            });
        }
        if now_unix_s < claims.issued_at_unix_s {
            return Err(LatticeError::GrantVerification(format!(
                "grant not yet valid (now={now_unix_s}, issued_at={})",
                claims.issued_at_unix_s
            )));
        }
        Ok(claims)
    }
}
