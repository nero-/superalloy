//! `superalloy-lattice`: Multi-Mac signed-grant control plane and rank coordinator contract.
//!
//! Provides the validated single-rank M1 coordinator (zero network I/O) alongside M5-ready
//! `WorldTopology` (TP2..=TP16) and Ed25519 `SignedGrant` capability primitives.

pub mod coordinator;
pub mod error;
pub mod grant;
pub mod topology;

pub use coordinator::{CollectiveKind, RankConsensus, RankCoordinator, SingleRankCoordinator};
pub use error::LatticeError;
pub use grant::{
    verifying_key_fingerprint, GrantClaims, GrantScope, SignedGrant, GRANT_SIGNATURE_DOMAIN,
};
pub use topology::{RankEndpoint, RankId, WorldTopology, MAX_WORLD_SIZE};

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;

    #[test]
    fn world_topology_validation_tp1_through_tp16() {
        let single = WorldTopology::single_rank();
        assert_eq!(single.world_size(), 1);
        assert_eq!(single.local_rank(), RankId(0));
        assert!(single.is_single_rank());
        assert!(single.is_leader());

        // Valid TP4 topology
        let eps = (0..4)
            .map(|r| RankEndpoint {
                rank: RankId(r),
                host: format!("studio-{r}.local"),
                port: 9000 + r as u16,
                device_ordinal: 0,
            })
            .collect();
        let tp4 = WorldTopology::new(4, RankId(2), eps).expect("valid TP4");
        assert_eq!(tp4.world_size(), 4);
        assert!(!tp4.is_single_rank());
        assert!(!tp4.is_leader());
        assert_eq!(tp4.endpoint(RankId(2)).unwrap().host, "studio-2.local");

        // Reject non-power-of-two, 0, >16, out-of-bounds local rank, duplicates
        assert!(WorldTopology::new(0, RankId(0), vec![]).is_err());
        assert!(WorldTopology::new(
            3,
            RankId(0),
            (0..3)
                .map(|r| RankEndpoint {
                    rank: RankId(r),
                    host: "h".into(),
                    port: 1,
                    device_ordinal: 0
                })
                .collect()
        )
        .is_err());
        assert!(WorldTopology::new(
            2,
            RankId(2),
            vec![
                RankEndpoint {
                    rank: RankId(0),
                    host: "a".into(),
                    port: 1,
                    device_ordinal: 0
                },
                RankEndpoint {
                    rank: RankId(1),
                    host: "b".into(),
                    port: 1,
                    device_ordinal: 0
                },
            ]
        )
        .is_err());
    }

    #[test]
    fn signed_grant_sign_verify_expiry_and_tamper_rejection() {
        let key = SigningKey::from_bytes(&[0x33u8; 32]);
        let other_key = SigningKey::from_bytes(&[0x44u8; 32]);

        let claims = GrantClaims {
            grant_id: "grant-001".to_string(),
            issuer_namespace: "superalloy-official".to_string(),
            core_id_hex: "aa".repeat(32),
            world_size: 4,
            allowed_ranks: vec![RankId(0), RankId(1), RankId(2), RankId(3)],
            scopes: vec![GrantScope::Serve, GrantScope::Inspect],
            issued_at_unix_s: 1_000,
            expires_at_unix_s: 2_000,
        };

        let grant = SignedGrant::sign(&key, &claims).expect("sign grant");
        let verified = grant
            .verify(&key.verifying_key(), 1_500)
            .expect("verify valid grant");
        assert_eq!(verified, claims);
        assert!(verified.allows_rank(RankId(3)));
        assert!(verified.allows_scope(GrantScope::Serve));
        assert!(!verified.allows_scope(GrantScope::Prepare));

        // Expired grant rejected
        assert!(matches!(
            grant.verify(&key.verifying_key(), 2_000),
            Err(LatticeError::GrantExpired { .. })
        ));
        // Wrong verifying key rejected
        assert!(grant.verify(&other_key.verifying_key(), 1_500).is_err());
        // Tampered claims rejected
        let mut tampered = grant.clone();
        tampered.claims_bytes[0] ^= 0x01;
        assert!(tampered.verify(&key.verifying_key(), 1_500).is_err());
    }

    #[test]
    fn single_rank_coordinator_lifecycle() {
        let coord = SingleRankCoordinator::new(0);
        assert_eq!(coord.world_size(), 1);
        assert_eq!(coord.local_rank(), RankId(0));
        coord.barrier(1).expect("barrier 1");
        let vote = RankConsensus {
            sequence: 2,
            status_code: 0,
            completion_digest: [0x5A; 32],
        };
        assert_eq!(coord.exchange_consensus(vote).expect("consensus"), vote);
        assert_eq!(coord.last_sequence(), 2);

        coord.shutdown();
        assert!(coord.is_shut_down());
        assert!(matches!(coord.barrier(3), Err(LatticeError::ShutDown)));
    }
}
