//! Hub HTTP/2 core downloader configuration & shard download planner (`v0.3.1`).
//!
//! Resolves repository/revision references into authenticated download plans targeting
//! `VerifiedBlobCache`. Actual remote transport is intentionally decoupled so offline
//! local-ingot serving and tests never require network connectivity.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::SuperalloyError;

/// Configuration for the Hub HTTP/2 core downloader.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubConfig {
    pub base_url: String,
    pub max_parallel_streams: usize,
    pub auth_token: Option<String>,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            base_url: "https://huggingface.co".to_string(),
            max_parallel_streams: 8,
            auth_token: None,
        }
    }
}

/// Reference to a remote ingot repository and pinned revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubCoreRef {
    pub repo_id: String,
    pub revision: String,
    pub filename: String,
}

/// Planned download target into the local `.verified` blob cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadPlan {
    pub url: String,
    pub cache_model_key: String,
    pub cache_entry_id: String,
    pub staging_path: PathBuf,
}

/// Parallel HTTP/2 Hub core downloader client.
#[derive(Debug, Clone)]
pub struct HubClient {
    config: HubConfig,
}

impl HubClient {
    pub fn new(config: HubConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &HubConfig {
        &self.config
    }

    /// Resolve a [`HubCoreRef`] into its canonical HTTPS download URL and cache coordinates.
    pub fn plan_download(
        &self,
        core_ref: &HubCoreRef,
        staging_root: impl Into<PathBuf>,
    ) -> Result<DownloadPlan, SuperalloyError> {
        if core_ref.repo_id.is_empty() || !core_ref.repo_id.contains('/') {
            return Err(SuperalloyError::Hub(format!(
                "repo_id `{}` must have `namespace/name` format",
                core_ref.repo_id
            )));
        }
        if core_ref.revision.is_empty() {
            return Err(SuperalloyError::Hub(
                "revision must be non-empty".to_string(),
            ));
        }
        let filename = if core_ref.filename.is_empty() {
            "model.safetensors"
        } else {
            core_ref.filename.as_str()
        };
        let base = self.config.base_url.trim_end_matches('/');
        let url = format!(
            "{base}/{}/resolve/{}/{filename}",
            core_ref.repo_id, core_ref.revision
        );
        let cache_model_key = core_ref.repo_id.replace('/', "--");
        let cache_entry_id = core_ref.revision.clone();
        let staging_path = staging_root
            .into()
            .join(format!("{cache_model_key}_{cache_entry_id}_{filename}"));
        Ok(DownloadPlan {
            url,
            cache_model_key,
            cache_entry_id,
            staging_path,
        })
    }
}
