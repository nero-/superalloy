//! Ed25519 `ProtectedCore` signing, offline `publisher.json` trust verification,
//! claim inspection, and namespace authorization.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::contract::{PreparedContract, SUPPORTED_PAYLOAD_FORMAT_VERSION};
use crate::error::IngotError;
use crate::executable::verify_and_decode_executable;
use crate::proto::{
    CoreBody, DeploymentBody, DeploymentCommitment, ExecutableKind, ExecutableResource,
    PayloadDescriptor, ProtectedCore, PublisherMetadata, RankBody, RankCommitment,
    SignedDeployment, SignedRank,
};
use crate::safetensors::IngotContainer;

/// Fixed cryptographic signature domain separator for ingot payload format v2.
pub const SIGNATURE_DOMAIN: &[u8] = b"superalloy-ingot-signature-v2";

const ROLE_CORE: u8 = 1;
const ROLE_DEPLOYMENT: u8 = 2;
const ROLE_RANK: u8 = 3;

/// Compute the 32-byte SHA-256 fingerprint of an Ed25519 verifying key.
pub fn key_fingerprint(key: &VerifyingKey) -> [u8; 32] {
    sha256_bytes(key.as_bytes())
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn build_signing_message(role: u8, exact_body_bytes: &[u8]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(SIGNATURE_DOMAIN.len() + 1 + 8 + exact_body_bytes.len());
    msg.extend_from_slice(SIGNATURE_DOMAIN);
    msg.push(role);
    msg.extend_from_slice(&(exact_body_bytes.len() as u64).to_le_bytes());
    msg.extend_from_slice(exact_body_bytes);
    msg
}

fn sign_body(signing_key: &SigningKey, role: u8, exact_body_bytes: &[u8]) -> Vec<u8> {
    let msg = build_signing_message(role, exact_body_bytes);
    signing_key.sign(&msg).to_bytes().to_vec()
}

fn verify_body(
    verifying_key: &VerifyingKey,
    role: u8,
    exact_body_bytes: &[u8],
    sig_bytes: &[u8],
) -> Result<(), IngotError> {
    let sig_arr: [u8; 64] = sig_bytes.try_into().map_err(|_| {
        IngotError::Signature(format!(
            "invalid Ed25519 signature length {} (expected 64)",
            sig_bytes.len()
        ))
    })?;
    let sig = Signature::from_bytes(&sig_arr);
    let msg = build_signing_message(role, exact_body_bytes);
    verifying_key
        .verify(&msg, &sig)
        .map_err(|e| IngotError::Signature(format!("Ed25519 signature verification failed: {e}")))
}

/// Sign a complete core hierarchy (`CoreBody` -> `DeploymentBody[]` -> `RankBody[][]`)
/// into an authenticated `ProtectedCore` envelope.
///
/// Parent commitments (`DeploymentCommitment.body_digest`, `RankCommitment.body_digest`)
/// are computed automatically from the exact serialized child wire bytes before signing.
pub fn sign_protected_core(
    signing_key: &SigningKey,
    mut core_body: CoreBody,
    deployments: Vec<(DeploymentBody, Vec<RankBody>)>,
) -> Result<ProtectedCore, IngotError> {
    if core_body.format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(IngotError::Signature(format!(
            "CoreBody.format_version must be {SUPPORTED_PAYLOAD_FORMAT_VERSION}"
        )));
    }
    if core_body.core_id.len() != 32 {
        return Err(IngotError::Signature(format!(
            "CoreBody.core_id must be 32 bytes (got {})",
            core_body.core_id.len()
        )));
    }

    let verifying_key = signing_key.verifying_key();
    let signer_fp = key_fingerprint(&verifying_key);

    let mut deployment_commitments = Vec::with_capacity(deployments.len());
    let mut signed_deployments = Vec::with_capacity(deployments.len());
    let mut signed_ranks = Vec::new();

    for (dep_idx, (mut dep_body, ranks)) in deployments.into_iter().enumerate() {
        let mut rank_commitments = Vec::with_capacity(ranks.len());
        for rank_body in ranks {
            let rank_id = rank_body.rank;
            let raw_rank = rank_body.encode_to_vec();
            let rank_digest = sha256_bytes(&raw_rank);
            let rank_sig = sign_body(signing_key, ROLE_RANK, &raw_rank);
            rank_commitments.push(RankCommitment {
                rank: rank_id,
                body_digest: rank_digest.to_vec(),
            });
            signed_ranks.push(SignedRank {
                deployment: dep_idx as u32,
                rank: rank_id,
                body: raw_rank,
                signature: rank_sig,
            });
        }
        dep_body.ranks = rank_commitments;

        let raw_dep = dep_body.encode_to_vec();
        let dep_digest = sha256_bytes(&raw_dep);
        let dep_sig = sign_body(signing_key, ROLE_DEPLOYMENT, &raw_dep);
        deployment_commitments.push(DeploymentCommitment {
            deployment_id: dep_body.deployment_id.clone(),
            body_digest: dep_digest.to_vec(),
        });
        signed_deployments.push(SignedDeployment {
            index: dep_idx as u32,
            body: raw_dep,
            signature: dep_sig,
        });
    }

    core_body.deployments = deployment_commitments;
    let raw_core = core_body.encode_to_vec();
    let core_sig = sign_body(signing_key, ROLE_CORE, &raw_core);

    Ok(ProtectedCore {
        version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: core_body.core_id.clone(),
        signer: signer_fp.to_vec(),
        core_body: raw_core,
        core_signature: core_sig,
        deployments: signed_deployments,
        ranks: signed_ranks,
    })
}

// ============================================================================
// Offline publisher.json trust store
// ============================================================================

/// Single publisher entry in `publisher.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublisherProfile {
    pub name: String,
    pub namespace: String,
    /// Ed25519 verifying key bytes (32 bytes).
    pub public_key: [u8; 32],
    #[serde(default)]
    pub development: bool,
}

impl PublisherProfile {
    pub fn verifying_key(&self) -> Result<VerifyingKey, IngotError> {
        VerifyingKey::from_bytes(&self.public_key)
            .map_err(|e| IngotError::Signature(format!("invalid Ed25519 public key: {e}")))
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        sha256_bytes(&self.public_key)
    }
}

/// Offline `publisher.json` document containing trusted profiles and revoked key fingerprints.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PublisherTrustFile {
    #[serde(default)]
    pub publishers: Vec<PublisherProfile>,
    #[serde(default)]
    pub revoked_fingerprints: Vec<String>,
}

/// Resolved offline trust store enforcing unique key bindings and key revocation.
#[derive(Debug, Clone, Default)]
pub struct PublisherTrustStore {
    by_fingerprint: HashMap<[u8; 32], PublisherProfile>,
    revoked: std::collections::HashSet<[u8; 32]>,
}

impl PublisherTrustStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load a `publisher.json` file from disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, IngotError> {
        let bytes = fs::read(path.as_ref()).map_err(|e| IngotError::io("read publisher.json", e))?;
        Self::from_json_slice(&bytes)
    }

    /// Parse a `publisher.json` JSON slice.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, IngotError> {
        let doc: PublisherTrustFile = serde_json::from_slice(bytes)?;
        let mut store = Self::new();
        for fp_hex in doc.revoked_fingerprints {
            let decoded = hex::decode(&fp_hex).map_err(|e| {
                IngotError::Signature(format!("invalid revoked fingerprint hex `{fp_hex}`: {e}"))
            })?;
            let fp: [u8; 32] = decoded.as_slice().try_into().map_err(|_| {
                IngotError::Signature(format!(
                    "revoked fingerprint `{fp_hex}` must be 32 bytes"
                ))
            })?;
            store.revoked.insert(fp);
        }
        for profile in doc.publishers {
            store.add_profile(profile)?;
        }
        Ok(store)
    }

    /// Add a publisher profile; rejects conflicting attributes for the same key fingerprint.
    pub fn add_profile(&mut self, profile: PublisherProfile) -> Result<(), IngotError> {
        if profile.namespace.is_empty() {
            return Err(IngotError::Signature(
                "publisher profile namespace must be non-empty".to_string(),
            ));
        }
        // Validate curve point early.
        let _ = profile.verifying_key()?;
        let fp = profile.fingerprint();
        if let Some(existing) = self.by_fingerprint.get(&fp) {
            if existing.namespace != profile.namespace
                || existing.name != profile.name
                || existing.development != profile.development
            {
                return Err(IngotError::Signature(format!(
                    "conflicting publisher profile attributes for key {}",
                    hex::encode(fp)
                )));
            }
            return Ok(());
        }
        self.by_fingerprint.insert(fp, profile);
        Ok(())
    }

    pub fn revoke_fingerprint(&mut self, fingerprint: [u8; 32]) {
        self.revoked.insert(fingerprint);
    }

    /// Resolve a non-revoked verifying key matching both `fingerprint` and `expected_namespace`.
    pub fn resolve_key(
        &self,
        fingerprint: &[u8; 32],
        expected_namespace: &str,
    ) -> Result<(&PublisherProfile, VerifyingKey), IngotError> {
        if self.revoked.contains(fingerprint) {
            return Err(IngotError::Signature(format!(
                "signer key {} is revoked",
                hex::encode(fingerprint)
            )));
        }
        let profile = self.by_fingerprint.get(fingerprint).ok_or_else(|| {
            IngotError::Signature(format!(
                "unknown signer key fingerprint {}",
                hex::encode(fingerprint)
            ))
        })?;
        if profile.namespace != expected_namespace {
            return Err(IngotError::Signature(format!(
                "signer key {} belongs to namespace `{}`, not claimed namespace `{expected_namespace}`",
                hex::encode(fingerprint),
                profile.namespace
            )));
        }
        let vk = profile.verifying_key()?;
        Ok((profile, vk))
    }
}

// ============================================================================
// CoreClaim -> VerifiedCore -> AuthorizedCore pipeline
// ============================================================================

/// Unverified claim read from a core envelope before cryptographic verification.
#[derive(Debug, Clone, Serialize)]
pub struct CoreClaim {
    pub format_version: u32,
    pub core_id_hex: String,
    pub signer_fingerprint_hex: String,
    pub namespace: String,
    pub official_source: String,
    pub development: bool,
    pub license_name: String,
    pub license_link: String,
    pub model_identity: String,
    pub hardware_identity: String,
}

impl CoreClaim {
    /// Read unverified claims from a `ProtectedCore` so callers can select/resolve publisher trust.
    pub fn read(protected: &ProtectedCore) -> Result<Self, IngotError> {
        let core_id: [u8; 32] = protected.core_id.as_slice().try_into().map_err(|_| {
            IngotError::Signature("ProtectedCore.core_id must be 32 bytes".to_string())
        })?;
        let signer: [u8; 32] = protected.signer.as_slice().try_into().map_err(|_| {
            IngotError::Signature("ProtectedCore.signer must be 32 bytes".to_string())
        })?;
        let core_body = CoreBody::decode(protected.core_body.as_slice())?;
        let pub_meta = core_body.publisher.unwrap_or(PublisherMetadata {
            namespace: String::new(),
            official_source: String::new(),
            development: false,
            license_name: String::new(),
            license_link: String::new(),
            ranks: 0,
        });
        Ok(Self {
            format_version: protected.version,
            core_id_hex: hex::encode(core_id),
            signer_fingerprint_hex: hex::encode(signer),
            namespace: pub_meta.namespace,
            official_source: pub_meta.official_source,
            development: pub_meta.development,
            license_name: pub_meta.license_name,
            license_link: pub_meta.license_link,
            model_identity: core_body.model_identity,
            hardware_identity: core_body.hardware_identity,
        })
    }
}

/// Verified deployment and its authenticated ranks.
#[derive(Debug, Clone)]
pub struct VerifiedDeployment {
    pub deployment: DeploymentBody,
    pub ranks: Vec<RankBody>,
}

/// Cryptographically authenticated core whose signatures, commitment chains, and contracts
/// have all been verified over exact wire bytes.
#[derive(Debug)]
pub struct VerifiedCore {
    pub container: IngotContainer,
    pub publisher_profile: PublisherProfile,
    pub core_body: CoreBody,
    pub deployments: Vec<VerifiedDeployment>,
}

impl VerifiedCore {
    /// Open and cryptographically verify an ingot container (packed or directory) against `trust`.
    pub fn open(
        path: impl AsRef<Path>,
        trust: &PublisherTrustStore,
    ) -> Result<Self, IngotError> {
        let container = IngotContainer::open(path)?;
        Self::verify_container(container, trust)
    }

    pub fn verify_container(
        container: IngotContainer,
        trust: &PublisherTrustStore,
    ) -> Result<Self, IngotError> {
        let protected = container.protected_core();
        if protected.version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
            return Err(IngotError::Signature(format!(
                "unsupported ProtectedCore version {} (expected {SUPPORTED_PAYLOAD_FORMAT_VERSION})",
                protected.version
            )));
        }
        let signer_fp: [u8; 32] = protected.signer.as_slice().try_into().map_err(|_| {
            IngotError::Signature("ProtectedCore.signer must be 32 bytes".to_string())
        })?;
        let env_core_id: [u8; 32] = protected.core_id.as_slice().try_into().map_err(|_| {
            IngotError::Signature("ProtectedCore.core_id must be 32 bytes".to_string())
        })?;

        // Peek claimed namespace from core_body to look up the verifying key in trust store,
        // then verify the signature over the EXACT unmodified `protected.core_body` bytes!
        let unverified_core = CoreBody::decode(protected.core_body.as_slice())?;
        let claimed_ns = unverified_core
            .publisher
            .as_ref()
            .map(|p| p.namespace.as_str())
            .unwrap_or("");
        if claimed_ns.is_empty() {
            return Err(IngotError::Signature(
                "CoreBody missing publisher namespace".to_string(),
            ));
        }

        let (profile, vk) = trust.resolve_key(&signer_fp, claimed_ns)?;

        // 1. Verify CoreBody signature over exact wire bytes.
        verify_body(&vk, ROLE_CORE, &protected.core_body, &protected.core_signature)?;

        if unverified_core.format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
            return Err(IngotError::Signature(format!(
                "CoreBody.format_version {} != {SUPPORTED_PAYLOAD_FORMAT_VERSION}",
                unverified_core.format_version
            )));
        }
        if unverified_core.core_id.as_slice() != env_core_id.as_slice() {
            return Err(IngotError::Signature(
                "CoreBody.core_id does not match ProtectedCore.core_id".to_string(),
            ));
        }
        if let Some(pub_meta) = &unverified_core.publisher {
            if pub_meta.development != profile.development {
                return Err(IngotError::Signature(
                    "CoreBody development flag mismatches trusted publisher profile".to_string(),
                ));
            }
        }

        // Collect authenticated payload descriptor lengths across shared/deployment/rank bodies
        // and reject conflicting lengths for the same payload ID.
        let mut payload_lengths: HashMap<[u8; 32], u64> = HashMap::new();
        register_payload_descriptors(&mut payload_lengths, &unverified_core.payloads)?;

        // 2. Verify every SignedDeployment commitment & signature.
        let mut verified_deployments = Vec::with_capacity(protected.deployments.len());
        for (dep_pos, signed_dep) in protected.deployments.iter().enumerate() {
            let commitment = unverified_core
                .deployments
                .get(signed_dep.index as usize)
                .ok_or_else(|| {
                    IngotError::Signature(format!(
                        "SignedDeployment index {} out of bounds",
                        signed_dep.index
                    ))
                })?;
            let actual_digest = sha256_bytes(&signed_dep.body);
            if actual_digest.as_slice() != commitment.body_digest.as_slice() {
                return Err(IngotError::Signature(format!(
                    "DeploymentBody `{}` digest mismatch against CoreBody commitment",
                    commitment.deployment_id
                )));
            }
            verify_body(&vk, ROLE_DEPLOYMENT, &signed_dep.body, &signed_dep.signature)?;
            let dep_body = DeploymentBody::decode(signed_dep.body.as_slice())?;
            if dep_body.deployment_id != commitment.deployment_id {
                return Err(IngotError::Signature(format!(
                    "DeploymentBody id `{}` mismatches CoreBody commitment `{}`",
                    dep_body.deployment_id, commitment.deployment_id
                )));
            }
            register_payload_descriptors(&mut payload_lengths, &dep_body.payloads)?;

            // 3. Verify every SignedRank belonging to this deployment.
            let mut dep_ranks = Vec::new();
            for signed_rank in protected
                .ranks
                .iter()
                .filter(|r| r.deployment == dep_pos as u32)
            {
                let rank_commit = dep_body
                    .ranks
                    .iter()
                    .find(|rc| rc.rank == signed_rank.rank)
                    .ok_or_else(|| {
                        IngotError::Signature(format!(
                            "SignedRank {} has no commitment in deployment `{}`",
                            signed_rank.rank, dep_body.deployment_id
                        ))
                    })?;
                let actual_rank_digest = sha256_bytes(&signed_rank.body);
                if actual_rank_digest.as_slice() != rank_commit.body_digest.as_slice() {
                    return Err(IngotError::Signature(format!(
                        "RankBody {} digest mismatch against DeploymentBody commitment",
                        signed_rank.rank
                    )));
                }
                verify_body(&vk, ROLE_RANK, &signed_rank.body, &signed_rank.signature)?;
                let rank_body = RankBody::decode(signed_rank.body.as_slice())?;
                if rank_body.rank != signed_rank.rank
                    || rank_body.deployment_id != dep_body.deployment_id
                {
                    return Err(IngotError::Signature(format!(
                        "RankBody header mismatch for rank {} in deployment `{}`",
                        signed_rank.rank, dep_body.deployment_id
                    )));
                }
                register_payload_descriptors(&mut payload_lengths, &rank_body.payloads)?;

                // Validate PreparedContract for this deployment + rank.
                let serving = dep_body.contract.clone().ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "deployment `{}` missing ServingContract",
                        dep_body.deployment_id
                    ))
                })?;
                let prepared = PreparedContract::new(
                    serving,
                    rank_body.allocations.clone(),
                    rank_body.initializers.clone(),
                );
                prepared.validate()?;

                dep_ranks.push(rank_body);
            }

            if dep_ranks.len() != dep_body.ranks.len() {
                return Err(IngotError::Signature(format!(
                    "deployment `{}` missing signed ranks ({} present, {} committed)",
                    dep_body.deployment_id,
                    dep_ranks.len(),
                    dep_body.ranks.len()
                )));
            }

            verified_deployments.push(VerifiedDeployment {
                deployment: dep_body,
                ranks: dep_ranks,
            });
        }

        // Verify all declared payload physical lengths exist in container.
        for (pid, expected_len) in &payload_lengths {
            let actual_len = container.payload_len(pid)?;
            if actual_len != *expected_len {
                return Err(IngotError::Signature(format!(
                    "payload {} length mismatch: container has {actual_len}, signed descriptor expects {expected_len}",
                    hex::encode(pid)
                )));
            }
        }

        Ok(Self {
            container,
            publisher_profile: profile.clone(),
            core_body: unverified_core,
            deployments: verified_deployments,
        })
    }

    /// Authorize the verified core by matching the user-accepted namespace string exactly
    /// and optionally verifying every payload's SHA-256 bytes (`verify_all_payloads`).
    pub fn authorize(
        self,
        accepted_namespace: &str,
        verify_all_payloads: bool,
    ) -> Result<AuthorizedCore, IngotError> {
        let signed_ns = self
            .core_body
            .publisher
            .as_ref()
            .map(|p| p.namespace.as_str())
            .unwrap_or("");
        if accepted_namespace != signed_ns {
            return Err(IngotError::Authorization(format!(
                "accepted namespace `{accepted_namespace}` does not equal signed namespace `{signed_ns}`"
            )));
        }

        if verify_all_payloads {
            let mut checked = std::collections::HashSet::new();
            let all_descs = self
                .core_body
                .payloads
                .iter()
                .chain(self.deployments.iter().flat_map(|d| {
                    d.deployment
                        .payloads
                        .iter()
                        .chain(d.ranks.iter().flat_map(|r| r.payloads.iter()))
                }));
            for desc in all_descs {
                let pid: [u8; 32] = desc.id.as_slice().try_into().map_err(|_| {
                    IngotError::Signature("PayloadDescriptor.id must be 32 bytes".to_string())
                })?;
                if checked.insert(pid) {
                    let actual_hash = self.container.hash_payload(&pid)?;
                    if actual_hash != pid {
                        return Err(IngotError::Signature(format!(
                            "payload {} SHA-256 mismatch (tampered bytes detected)",
                            hex::encode(pid)
                        )));
                    }
                }
            }
        }

        Ok(AuthorizedCore { verified: self })
    }
}

fn register_payload_descriptors(
    map: &mut HashMap<[u8; 32], u64>,
    descs: &[PayloadDescriptor],
) -> Result<(), IngotError> {
    for d in descs {
        let id: [u8; 32] = d.id.as_slice().try_into().map_err(|_| {
            IngotError::Signature("PayloadDescriptor.id must be 32 bytes".to_string())
        })?;
        if let Some(&prev) = map.get(&id) {
            if prev != d.nbytes {
                return Err(IngotError::Signature(format!(
                    "conflicting lengths for payload {}: {prev} vs {}",
                    hex::encode(id),
                    d.nbytes
                )));
            }
        } else {
            map.insert(id, d.nbytes);
        }
    }
    Ok(())
}

/// Authorized core cleared for runtime loading and executable materialization.
#[derive(Debug)]
pub struct AuthorizedCore {
    verified: VerifiedCore,
}

impl AuthorizedCore {
    pub fn verified(&self) -> &VerifiedCore {
        &self.verified
    }

    pub fn container(&self) -> &IngotContainer {
        &self.verified.container
    }

    pub fn core_body(&self) -> &CoreBody {
        &self.verified.core_body
    }

    pub fn deployments(&self) -> &[VerifiedDeployment] {
        &self.verified.deployments
    }

    /// Authenticate and decode an executable resource (`MTL4Archive` or `Program`) from a rank.
    pub fn decode_executable(&self, res: &ExecutableResource) -> Result<Vec<u8>, IngotError> {
        let slice = res.stored.as_ref().ok_or_else(|| {
            IngotError::Executable("ExecutableResource missing stored slice".to_string())
        })?;
        let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
            IngotError::Executable("ExecutableResource payload_id must be 32 bytes".to_string())
        })?;
        let stored_bytes =
            self.verified
                .container
                .read_payload_slice(&pid, slice.offset, slice.nbytes)?;
        verify_and_decode_executable(res, &stored_bytes)
    }

    /// Locate the first `MTL4Archive` executable resource for `(deployment_id, rank)`.
    pub fn find_mtl4_archive_resource(
        &self,
        deployment_id: &str,
        rank: u32,
    ) -> Result<&ExecutableResource, IngotError> {
        let dep = self
            .verified
            .deployments
            .iter()
            .find(|d| d.deployment.deployment_id == deployment_id)
            .ok_or_else(|| {
                IngotError::Executable(format!("deployment `{deployment_id}` not found"))
            })?;
        let rb = dep
            .ranks
            .iter()
            .find(|r| r.rank == rank)
            .ok_or_else(|| {
                IngotError::Executable(format!(
                    "rank {rank} not found in deployment `{deployment_id}`"
                ))
            })?;
        rb.resources
            .iter()
            .find(|res| {
                ExecutableKind::try_from(res.kind) == Ok(ExecutableKind::Mtl4Archive)
            })
            .ok_or_else(|| {
                IngotError::Executable(format!(
                    "no MTL4Archive executable resource found for `{deployment_id}` rank {rank}"
                ))
            })
    }
}
