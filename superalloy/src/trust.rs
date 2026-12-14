//! Offline `publisher.json` trust store management and Ed25519 PEM/hex key parsing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use base64::Engine;
use ed25519_dalek::{SigningKey, VerifyingKey};
use superalloy_ingot::{PublisherProfile, PublisherTrustFile, PublisherTrustStore};

use crate::error::SuperalloyError;

/// Default trust store location (`$HOME/.superalloy/publisher.json`).
pub fn default_trust_path() -> PathBuf {
    default_state_root().join("publisher.json")
}

/// Default `.verified` model cache root (`$HOME/.superalloy/cache`).
pub fn default_cache_dir() -> PathBuf {
    default_state_root().join("cache")
}

fn default_state_root() -> PathBuf {
    // Standard Unix home directory lookup (not a behavior toggle).
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home).join(".superalloy")
    } else {
        PathBuf::from(".superalloy")
    }
}

/// Manages a `publisher.json` trust store file on disk.
#[derive(Debug, Clone)]
pub struct TrustManager {
    path: PathBuf,
}

impl TrustManager {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load_file(&self) -> Result<PublisherTrustFile, SuperalloyError> {
        if !self.path.is_file() {
            return Ok(PublisherTrustFile::default());
        }
        let bytes = fs::read(&self.path)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn save_file(&self, file: &PublisherTrustFile) -> Result<(), SuperalloyError> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json_bytes = serde_json::to_vec_pretty(file)?;
        let tmp = self.path.with_extension(format!("json.tmp.{}", std::process::id()));
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&json_bytes)?;
            f.sync_data()?;
        }
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    pub fn load_store(&self) -> Result<PublisherTrustStore, SuperalloyError> {
        let doc = self.load_file()?;
        let raw = serde_json::to_vec(&doc)?;
        Ok(PublisherTrustStore::from_json_slice(&raw)?)
    }

    pub fn list_publishers(&self) -> Result<PublisherTrustFile, SuperalloyError> {
        self.load_file()
    }

    /// Add or validate a trusted publisher profile in `publisher.json`.
    pub fn add_publisher(&self, profile: PublisherProfile) -> Result<String, SuperalloyError> {
        let vk = profile.verifying_key()?;
        let fp = hex::encode(superalloy_ingot::key_fingerprint(&vk));

        let mut doc = self.load_file()?;
        // Validate against existing trust store rules (rejects conflicting namespace/name/dev flags).
        let mut store = self.load_store()?;
        store.add_profile(profile.clone())?;

        if !doc
            .publishers
            .iter()
            .any(|p| p.public_key == profile.public_key)
        {
            doc.publishers.push(profile);
        }
        self.save_file(&doc)?;
        Ok(fp)
    }

    /// Permanently revoke a 32-byte SHA-256 key fingerprint (64 hex chars).
    pub fn revoke_fingerprint(&self, fingerprint_hex: &str) -> Result<(), SuperalloyError> {
        let decoded = hex::decode(fingerprint_hex).map_err(|e| {
            SuperalloyError::Trust(format!("invalid fingerprint hex `{fingerprint_hex}`: {e}"))
        })?;
        if decoded.len() != 32 {
            return Err(SuperalloyError::Trust(format!(
                "fingerprint must be 32 bytes (64 hex chars), got {} bytes",
                decoded.len()
            )));
        }
        let norm = hex::encode(&decoded);
        let mut doc = self.load_file()?;
        if !doc.revoked_fingerprints.iter().any(|x| x.eq_ignore_ascii_case(&norm)) {
            doc.revoked_fingerprints.push(norm);
        }
        self.save_file(&doc)?;
        Ok(())
    }
}

/// Parse an Ed25519 private signing key from either:
/// - PKCS#8 PEM (`-----BEGIN PRIVATE KEY-----` with standard 48-byte Ed25519 DER encoding), or
/// - 64-character hex string (raw 32-byte Ed25519 secret seed).
pub fn load_signing_key(path: impl AsRef<Path>) -> Result<SigningKey, SuperalloyError> {
    let raw = fs::read_to_string(path.as_ref())?;
    parse_signing_key_str(&raw)
}

pub fn parse_signing_key_str(input: &str) -> Result<SigningKey, SuperalloyError> {
    let trimmed = input.trim();
    if trimmed.contains("BEGIN PRIVATE KEY") {
        let b64: String = trimmed
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .map(str::trim)
            .collect();
        let der = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .map_err(|e| SuperalloyError::SigningKey(format!("invalid PEM base64: {e}")))?;
        // RFC 8410 Ed25519 PKCS#8 v1 DER is 48 bytes with the 32-byte seed in the final 32 bytes
        // preceded by OID 1.3.101.112 (`06 03 2B 65 70`) and OCTET STRING header `04 22 04 20`.
        if der.len() < 34 {
            return Err(SuperalloyError::SigningKey(format!(
                "Ed25519 PKCS#8 DER too short ({} bytes)",
                der.len()
            )));
        }
        // Locate RFC 8410 curvePrivateKey tag `04 20` followed by 32 bytes.
        let seed_slice = if der.len() >= 48 && der[der.len() - 34] == 0x04 && der[der.len() - 33] == 0x20 {
            &der[der.len() - 32..]
        } else if der.len() == 32 {
            &der[..]
        } else {
            return Err(SuperalloyError::SigningKey(
                "unrecognized Ed25519 PKCS#8 PEM structure".to_string(),
            ));
        };
        let seed: [u8; 32] = seed_slice.try_into().unwrap();
        return Ok(SigningKey::from_bytes(&seed));
    }

    let bytes = hex::decode(trimmed).map_err(|e| {
        SuperalloyError::SigningKey(format!(
            "key must be Ed25519 PKCS#8 PEM or 64-char hex seed: {e}"
        ))
    })?;
    let seed: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        SuperalloyError::SigningKey(format!(
            "hex signing key must be 32 bytes, got {}",
            bytes.len()
        ))
    })?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Encode an Ed25519 [`SigningKey`] as standard RFC 8410 PKCS#8 PEM.
pub fn encode_signing_key_pem(key: &SigningKey) -> String {
    // Standard 16-byte PKCS#8 v1 prefix for Ed25519 followed by 32-byte raw seed.
    const PKCS8_ED25519_PREFIX: [u8; 16] = [
        0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04,
        0x20,
    ];
    let mut der = Vec::with_capacity(48);
    der.extend_from_slice(&PKCS8_ED25519_PREFIX);
    der.extend_from_slice(key.as_bytes());
    let b64 = base64::engine::general_purpose::STANDARD.encode(&der);
    format!("-----BEGIN PRIVATE KEY-----\n{b64}\n-----END PRIVATE KEY-----\n")
}

/// Parse a 32-byte Ed25519 public key from 64-char hex or SubjectPublicKeyInfo PEM.
pub fn parse_public_key(input: &str) -> Result<[u8; 32], SuperalloyError> {
    let trimmed = input.trim();
    if trimmed.contains("BEGIN PUBLIC KEY") {
        let b64: String = trimmed
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .map(str::trim)
            .collect();
        let der = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .map_err(|e| SuperalloyError::Trust(format!("invalid public key PEM base64: {e}")))?;
        if der.len() < 32 {
            return Err(SuperalloyError::Trust("public key DER too short".to_string()));
        }
        let raw: [u8; 32] = der[der.len() - 32..].try_into().unwrap();
        let _ = VerifyingKey::from_bytes(&raw)
            .map_err(|e| SuperalloyError::Trust(format!("invalid Ed25519 public key: {e}")))?;
        return Ok(raw);
    }
    let bytes = hex::decode(trimmed)
        .map_err(|e| SuperalloyError::Trust(format!("invalid public key hex: {e}")))?;
    let raw: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        SuperalloyError::Trust(format!("public key must be 32 bytes, got {}", bytes.len()))
    })?;
    let _ = VerifyingKey::from_bytes(&raw)
        .map_err(|e| SuperalloyError::Trust(format!("invalid Ed25519 public key: {e}")))?;
    Ok(raw)
}
