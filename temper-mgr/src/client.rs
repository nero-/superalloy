//! Unix-domain-socket client connecting a `superalloy` instance to a `temper` record broker.

use std::os::unix::net::UnixStream;
use std::path::Path;

use superalloy_temper::{CacheGeometry, CheckpointPayload, OffloadIdentity, PrefixKey};

use crate::error::BrokerError;
use crate::protocol::{
    read_blob, read_control, write_blob, write_control, BrokerHit, BrokerRequest, BrokerResponse,
    BROKER_PROTOCOL_VERSION,
};

/// Handshake result returned by [`TemperClient::connect`].
#[derive(Debug, Clone)]
pub struct ClientHandshake {
    pub pool_name: String,
    pub committed_records: usize,
    pub loaded_from_compact_catalog: bool,
}

/// Client connection to a running [`crate::TemperBroker`].
pub struct TemperClient {
    stream: UnixStream,
    handshake: ClientHandshake,
}

impl TemperClient {
    /// Connect to `socket_path` and complete the version-checked `Hello` handshake.
    pub fn connect(
        socket_path: impl AsRef<Path>,
        client_id: impl Into<String>,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    ) -> Result<Self, BrokerError> {
        Self::connect_with_protocol_version(
            socket_path,
            BROKER_PROTOCOL_VERSION,
            client_id,
            identity,
            geometry,
        )
    }

    /// Connect using an explicit protocol version (useful for negative protocol-version tests).
    pub fn connect_with_protocol_version(
        socket_path: impl AsRef<Path>,
        protocol_version: u32,
        client_id: impl Into<String>,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    ) -> Result<Self, BrokerError> {
        let mut stream = UnixStream::connect(socket_path.as_ref())
            .map_err(|e| BrokerError::io("connect unix socket", e))?;
        write_control(
            &mut stream,
            &BrokerRequest::Hello {
                protocol_version,
                client_id: client_id.into(),
                identity,
                geometry,
            },
        )?;
        match read_control::<BrokerResponse, _>(&mut stream)? {
            Some(BrokerResponse::HelloAck {
                protocol_version: srv_ver,
                pool_name,
                committed_records,
                loaded_from_compact_catalog,
            }) => {
                if srv_ver != BROKER_PROTOCOL_VERSION {
                    return Err(BrokerError::Protocol(format!(
                        "unexpected broker protocol version {srv_ver}"
                    )));
                }
                Ok(Self {
                    stream,
                    handshake: ClientHandshake {
                        pool_name,
                        committed_records,
                        loaded_from_compact_catalog,
                    },
                })
            }
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Protocol(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Hello response: {other:?}"
            ))),
        }
    }

    pub fn handshake(&self) -> &ClientHandshake {
        &self.handshake
    }

    /// Look up the deepest committed prefix in the broker for `tokens` beyond `resident_consumed`.
    pub fn lookup(
        &mut self,
        tokens: &[u32],
        resident_consumed: u64,
    ) -> Result<Option<BrokerHit>, BrokerError> {
        write_control(
            &mut self.stream,
            &BrokerRequest::Lookup {
                tokens: tokens.to_vec(),
                resident_consumed,
            },
        )?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::LookupResult { hit }) => Ok(hit),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Lookup response: {other:?}"
            ))),
        }
    }

    /// Commit a checkpoint record into the broker's shared `F_NOCACHE` `DiskStore`.
    pub fn put(
        &mut self,
        key: PrefixKey,
        offered_ancestors: &[PrefixKey],
        bucket_digest: [u8; 16],
        full_pages: &[Vec<u8>],
        row: &[u8],
    ) -> Result<(bool, u64), BrokerError> {
        let page_count = full_pages.len();
        let page_bytes = full_pages.first().map(Vec::len).unwrap_or(0);
        let row_bytes = row.len();
        let mut flat = Vec::with_capacity(page_count * page_bytes + row_bytes);
        for p in full_pages {
            flat.extend_from_slice(p);
        }
        flat.extend_from_slice(row);

        write_control(
            &mut self.stream,
            &BrokerRequest::Put {
                key,
                offered_ancestors: offered_ancestors.to_vec(),
                bucket_digest,
                page_count,
                page_bytes,
                row_bytes,
            },
        )?;
        write_blob(&mut self.stream, &flat)?;

        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::PutAck { stored, file_len }) => Ok((stored, file_len)),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Put response: {other:?}"
            ))),
        }
    }

    /// Restore a committed prefix chain from the broker.
    pub fn get(&mut self, hit: &BrokerHit) -> Result<CheckpointPayload, BrokerError> {
        write_control(
            &mut self.stream,
            &BrokerRequest::Get {
                chain: hit.chain.clone(),
                endpoint_key: hit.key,
                skip_leading_pages: hit.skip_leading_pages,
            },
        )?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::GetAck {
                page_count,
                page_bytes,
                row_bytes,
            }) => {
                let blob = read_blob(&mut self.stream)?;
                let expected = page_count * page_bytes + row_bytes;
                if blob.len() != expected {
                    return Err(BrokerError::Protocol(format!(
                        "Get blob len {} != expected {expected}",
                        blob.len()
                    )));
                }
                let mut pages = Vec::with_capacity(page_count);
                for i in 0..page_count {
                    pages.push(blob[i * page_bytes..(i + 1) * page_bytes].to_vec());
                }
                let row = if row_bytes > 0 {
                    Some(blob[page_count * page_bytes..].to_vec())
                } else {
                    None
                };
                Ok(CheckpointPayload { pages, row })
            }
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Get response: {other:?}"
            ))),
        }
    }

    /// Query broker-wide stats.
    pub fn stats(&mut self) -> Result<(String, usize, usize, u64, u64), BrokerError> {
        write_control(&mut self.stream, &BrokerRequest::Stats)?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::StatsResult {
                pool_name,
                namespaces,
                committed_records,
                used_bytes,
                limit_bytes,
            }) => Ok((pool_name, namespaces, committed_records, used_bytes, limit_bytes)),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Stats response: {other:?}"
            ))),
        }
    }

    /// Request graceful shutdown drain on the broker.
    pub fn request_shutdown(&mut self) -> Result<(), BrokerError> {
        write_control(&mut self.stream, &BrokerRequest::Shutdown)?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::ShutdownAck) => Ok(()),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Shutdown response: {other:?}"
            ))),
        }
    }
}
