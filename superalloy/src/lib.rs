//! `superalloy`: Application library orchestrating verified `ingot` loading, `publisher.json`
//! trust management, `.verified` blob cache inspection/GC, Hub download planning, Metal 4
//! hardware `doctor` diagnostics, and zero-Python `forge` serving sessions.

pub mod cache;
pub mod config;
pub mod doctor;
pub mod error;
pub mod hub;
pub mod session;
pub mod trust;

pub use cache::{CacheVerificationResult, CachedModelSummary, GcReport, ModelCacheManager};
pub use config::{default_config_path, SuperalloyConfig};
pub use doctor::{run_doctor, DoctorReport};
pub use error::SuperalloyError;
pub use hub::{DownloadPlan, HubClient, HubConfig, HubCoreRef};
pub use session::{
    build_ingot_inspect_report, inspect_ingot_json, inspect_ingot_json_with_options,
    inspect_unverified_claim, sign_ingot_file, ServingSession, SessionConfig,
};
pub use superalloy_flux::raise_nofile_limit;
pub use trust::{
    default_cache_dir, default_trust_path, encode_signing_key_pem, load_signing_key,
    parse_public_key, parse_signing_key_str, TrustManager,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use superalloy_ingot::PublisherProfile;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_app_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn trust_manager_pem_roundtrip_and_revocation() {
        let dir = temp_dir("trust");
        let _c = Cleanup(dir.clone());

        let key = SigningKey::from_bytes(&[0x19u8; 32]);
        let pem = encode_signing_key_pem(&key);
        let parsed = parse_signing_key_str(&pem).expect("parse PKCS#8 PEM");
        assert_eq!(parsed.as_bytes(), key.as_bytes());

        let pub_hex = hex::encode(key.verifying_key().to_bytes());
        assert_eq!(
            parse_public_key(&pub_hex).expect("parse hex pubkey"),
            key.verifying_key().to_bytes()
        );

        let trust_path = dir.join("publisher.json");
        let mgr = TrustManager::new(&trust_path);
        let fp = mgr
            .add_publisher(PublisherProfile {
                name: "Test Pub".to_string(),
                namespace: "org-test".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: true,
            })
            .expect("add publisher");
        assert_eq!(mgr.list_publishers().unwrap().publishers.len(), 1);
        let store = mgr.load_store().unwrap();
        let fp_bytes: [u8; 32] = hex::decode(&fp).unwrap().try_into().unwrap();
        assert!(store.resolve_key(&fp_bytes, "org-test").is_ok());

        mgr.revoke_fingerprint(&fp).expect("revoke");
        let revoked_store = mgr.load_store().unwrap();
        assert!(revoked_store.resolve_key(&fp_bytes, "org-test").is_err());
    }

    #[test]
    fn hub_plan_and_doctor_on_m5_pro() {
        let hub = HubClient::new(HubConfig::default());
        let plan = hub
            .plan_download(
                &HubCoreRef {
                    repo_id: "org/model-core".to_string(),
                    revision: "abc1234".to_string(),
                    filename: "model.safetensors".to_string(),
                },
                "/tmp/staging",
            )
            .expect("plan_download");
        assert_eq!(
            plan.url,
            "https://huggingface.co/org/model-core/resolve/abc1234/model.safetensors"
        );
        assert_eq!(plan.cache_model_key, "org--model-core");

        let report = run_doctor(0).expect("run_doctor");
        assert!(report.ready, "M5 Pro must report ready=true");
        assert!(report.page_size_16k_verified);
        assert!(report.metal_device.supports_metal4);
    }

    #[test]
    fn model_cache_gc_cleans_unreferenced_blobs() {
        let dir = temp_dir("cache_gc");
        let _c = Cleanup(dir.clone());
        let mgr = ModelCacheManager::open(&dir).expect("open cache");
        let orphan = mgr.cache().blobs_dir().join("deadbeef.safetensors");
        fs::write(&orphan, b"orphan data").unwrap();
        let stale = mgr.cache().root().join("staging").join("stale.tmp");
        fs::write(&stale, b"tmp").unwrap();

        let gc = mgr.gc().expect("gc");
        assert_eq!(gc.removed_blobs, 1);
        assert_eq!(gc.removed_staging_entries, 1);
        assert!(!orphan.exists());
        assert!(!stale.exists());
    }
}
