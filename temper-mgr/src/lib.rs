//! `superalloy-temper-mgr`: Cross-process Unix-domain-socket record broker and client protocol
//! for sharing committed `superalloy-temper` `F_NOCACHE` NVMe prefix-cache records safely with
//! `flock` locking and clean shutdown drain.
//!
//! Strictly ZERO Metal / `quench` dependency.

pub mod broker;
pub mod client;
pub mod error;
pub mod protocol;

pub use broker::{BrokerConfig, TemperBroker};
pub use client::{ClientHandshake, TemperClient};
pub use error::BrokerError;
pub use protocol::{
    BrokerHit, BrokerRequest, BrokerResponse, BROKER_PROTOCOL_VERSION, MAX_CONTROL_FRAME_BYTES,
    MAX_PAYLOAD_FRAME_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;
    use superalloy_temper::{
        CacheGeometry, OffloadIdentity, PagePlaneSpec, PrefixHistory, StateMode,
    };

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_temper_mgr_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct TempCleanup(PathBuf);
    impl Drop for TempCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_geometry() -> CacheGeometry {
        CacheGeometry {
            ranks: 1,
            page_tokens: 64,
            planes: vec![
                PagePlaneSpec {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 8192,
                },
                PagePlaneSpec {
                    name: "kv.layer0.v".to_string(),
                    unit_bytes: 8192,
                },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }
    }

    #[test]
    fn multi_instance_unix_socket_broker_sharing_flock_and_restart_drain() {
        let dir = temp_dir("broker_e2e");
        let _cleanup = TempCleanup(dir.clone());

        let root_dir = dir.join("pool_root");
        let socket_path = dir.join("temper.sock");
        let id = OffloadIdentity::derive("org/shared-model", StateMode::Ordinary);
        let geo = sample_geometry();

        let tokens: Vec<u32> = (0..192).map(|i| i * 5 + 1).collect();
        let hist = PrefixHistory::new(id, &tokens);
        let k1 = hist.key_at(128).unwrap();
        let b1 = hist.bucket_digest_at(128).unwrap();
        let k2 = hist.key_at(192).unwrap();
        let b2 = hist.bucket_digest_at(192).unwrap();

        let page_len = geo.total_page_bytes() as usize;
        let row_len = geo.total_row_bytes() as usize;
        let pages: Vec<Vec<u8>> = (0..3)
            .map(|p| (0..page_len).map(|i| ((p * 41 + i) & 0xFF) as u8).collect())
            .collect();
        let row1 = vec![0xA1u8; row_len];
        let row2 = vec![0xB2u8; row_len];

        // Start Broker #1.
        let mut broker1 = TemperBroker::start(BrokerConfig {
            pool_name: "studio-pool".to_string(),
            root_dir: root_dir.clone(),
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .expect("start broker1");

        // Second broker on the SAME root MUST fail due to exclusive flock!
        assert!(TemperBroker::start(BrokerConfig {
            pool_name: "studio-pool-dup".to_string(),
            root_dir: root_dir.clone(),
            socket_path: dir.join("temper_dup.sock"),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .is_err());

        // Protocol version mismatch rejected at Hello.
        assert!(TemperClient::connect_with_protocol_version(
            &socket_path,
            999,
            "bad-client",
            id,
            geo.clone(),
        )
        .is_err());

        // Client A connects and publishes parent (128 tok) + child (192 tok).
        let mut client_a =
            TemperClient::connect(&socket_path, "instance-a", id, geo.clone()).expect("client_a");
        assert_eq!(client_a.handshake().pool_name, "studio-pool");

        let (stored1, len1) = client_a.put(k1, &[], b1, &pages[0..2], &row1).expect("put k1");
        assert!(stored1 && len1 > 0);
        let (stored2, len2) = client_a
            .put(k2, &[k1], b2, &pages, &row2)
            .expect("put k2");
        assert!(stored2 && len2 > 0);

        // Client B (second instance) connects concurrently, looks up, and restores bit-exact!
        let mut client_b =
            TemperClient::connect(&socket_path, "instance-b", id, geo.clone()).expect("client_b");
        let hit = client_b
            .lookup(&tokens, 0)
            .expect("lookup")
            .expect("expected shared hit");
        assert_eq!(hit.key, k2);
        assert_eq!(hit.restore_pages, 3);

        let restored = client_b.get(&hit).expect("get shared record");
        assert_eq!(restored.pages, pages);
        assert_eq!(restored.row.as_deref(), Some(row2.as_slice()));

        let (pool_name, ns_count, committed, _used, _limit) = client_b.stats().expect("stats");
        assert_eq!(pool_name, "studio-pool");
        assert_eq!(ns_count, 1);
        assert_eq!(committed, 2);

        // Clean shutdown drain via client Shutdown request + broker.shutdown().
        client_b.request_shutdown().expect("request_shutdown");
        drop(client_a);
        drop(client_b);
        broker1.shutdown().expect("broker1 shutdown");
        drop(broker1);

        // Restart Broker #2 on the same root -> reloads committed records from compact catalog!
        let mut broker2 = TemperBroker::start(BrokerConfig {
            pool_name: "studio-pool-restarted".to_string(),
            root_dir: root_dir.clone(),
            socket_path: socket_path.clone(),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        })
        .expect("start broker2");

        let mut client_c =
            TemperClient::connect(&socket_path, "instance-c", id, geo.clone()).expect("client_c");
        assert!(client_c.handshake().loaded_from_compact_catalog);
        assert_eq!(client_c.handshake().committed_records, 2);

        let hit_after_restart = client_c
            .lookup(&tokens, 0)
            .expect("lookup after restart")
            .expect("committed record survived restart");
        let restored2 = client_c.get(&hit_after_restart).expect("get after restart");
        assert_eq!(restored2.pages, pages);
        assert_eq!(restored2.row.as_deref(), Some(row2.as_slice()));

        drop(client_c);
        broker2.shutdown().expect("broker2 shutdown");
    }
}
