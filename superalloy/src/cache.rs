//! `.verified` hardlinked core cache inspection, verification, and garbage collection.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use superalloy_ingot::{
    AuthorizedCore, CachedIngotEntry, IngotContainer, PublisherTrustStore, VerifiedBlobCache,
    VERIFIED_MARKER_FILENAME,
};

use crate::error::SuperalloyError;

#[derive(Debug, Clone, Serialize)]
pub struct CachedModelSummary {
    pub model_key: String,
    pub entry_id: String,
    pub entry_dir: PathBuf,
    pub verified_marker_present: bool,
    pub core_id_hex: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheVerificationResult {
    pub model_key: String,
    pub entry_id: String,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct GcReport {
    pub removed_blobs: usize,
    pub removed_staging_entries: usize,
    pub reclaimed_bytes: u64,
}

/// High-level manager over [`VerifiedBlobCache`].
#[derive(Debug, Clone)]
pub struct ModelCacheManager {
    cache: VerifiedBlobCache,
}

impl ModelCacheManager {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, SuperalloyError> {
        Ok(Self {
            cache: VerifiedBlobCache::open(root)?,
        })
    }

    pub fn cache(&self) -> &VerifiedBlobCache {
        &self.cache
    }

    pub fn install(
        &self,
        model_key: &str,
        entry_id: &str,
        authorized: &AuthorizedCore,
    ) -> Result<CachedIngotEntry, SuperalloyError> {
        Ok(self.cache.install_authorized(model_key, entry_id, authorized)?)
    }

    /// List all model entries stored in `<cache>/models/<model_key>/<entry_id>`.
    pub fn list_models(&self) -> Result<Vec<CachedModelSummary>, SuperalloyError> {
        let mut out = Vec::new();
        let models_dir = self.cache.models_dir();
        if !models_dir.is_dir() {
            return Ok(out);
        }
        for model_ent in fs::read_dir(&models_dir)? {
            let model_ent = model_ent?;
            if !model_ent.file_type()?.is_dir() {
                continue;
            }
            let model_key = model_ent.file_name().to_string_lossy().into_owned();
            for entry_ent in fs::read_dir(model_ent.path())? {
                let entry_ent = entry_ent?;
                if !entry_ent.file_type()?.is_dir() {
                    continue;
                }
                let entry_id = entry_ent.file_name().to_string_lossy().into_owned();
                let entry_dir = entry_ent.path();
                let marker = entry_dir.join(VERIFIED_MARKER_FILENAME);
                let verified_marker_present = marker.is_file();
                let core_id_hex = if verified_marker_present {
                    fs::read_to_string(&marker)
                        .ok()
                        .and_then(|s| s.trim().strip_prefix("verified_core_id=").map(str::to_string))
                } else {
                    None
                };
                out.push(CachedModelSummary {
                    model_key: model_key.clone(),
                    entry_id,
                    entry_dir,
                    verified_marker_present,
                    core_id_hex,
                });
            }
        }
        out.sort_by(|a, b| (&a.model_key, &a.entry_id).cmp(&(&b.model_key, &b.entry_id)));
        Ok(out)
    }

    /// Re-verify every cached entry against `trust` (signatures + `.verified` marker + contracts).
    pub fn verify_all(
        &self,
        trust: &PublisherTrustStore,
    ) -> Result<Vec<CacheVerificationResult>, SuperalloyError> {
        let entries = self.list_models()?;
        let mut results = Vec::with_capacity(entries.len());
        for ent in entries {
            match self
                .cache
                .open_verified_entry(&ent.model_key, &ent.entry_id, trust)
            {
                Ok(_) => results.push(CacheVerificationResult {
                    model_key: ent.model_key,
                    entry_id: ent.entry_id,
                    ok: true,
                    error: None,
                }),
                Err(e) => results.push(CacheVerificationResult {
                    model_key: ent.model_key,
                    entry_id: ent.entry_id,
                    ok: false,
                    error: Some(e.to_string()),
                }),
            }
        }
        Ok(results)
    }

    /// Garbage-collect unreferenced blobs in `<cache>/blobs/` and stale entries in `<cache>/staging/`.
    pub fn gc(&self) -> Result<GcReport, SuperalloyError> {
        let mut report = GcReport::default();

        // 1. Collect all payload SHA-256 hex IDs referenced by any verified entry.
        let mut referenced_blobs: HashSet<String> = HashSet::new();
        for ent in self.list_models()? {
            if !ent.verified_marker_present {
                continue;
            }
            if let Ok(container) = IngotContainer::open(&ent.entry_dir) {
                for loc in &container.location_set().locations {
                    if loc.payload_id.len() == 32 {
                        referenced_blobs.insert(format!("{}.safetensors", hex::encode(&loc.payload_id)));
                    }
                }
            }
        }

        // 2. Remove unreferenced blob files.
        let blobs_dir = self.cache.blobs_dir();
        if blobs_dir.is_dir() {
            for ent in fs::read_dir(&blobs_dir)? {
                let ent = ent?;
                let name = ent.file_name().to_string_lossy().into_owned();
                if !referenced_blobs.contains(&name) && ent.file_type()?.is_file() {
                    let len = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    if fs::remove_file(ent.path()).is_ok() {
                        report.removed_blobs += 1;
                        report.reclaimed_bytes += len;
                    }
                }
            }
        }

        // 3. Clean stale staging files/dirs.
        let staging_dir = self.cache.root().join("staging");
        if staging_dir.is_dir() {
            for ent in fs::read_dir(&staging_dir)? {
                let ent = ent?;
                let path = ent.path();
                let res = if ent.file_type()?.is_dir() {
                    fs::remove_dir_all(&path)
                } else {
                    fs::remove_file(&path)
                };
                if res.is_ok() {
                    report.removed_staging_entries += 1;
                }
            }
        }

        Ok(report)
    }
}
