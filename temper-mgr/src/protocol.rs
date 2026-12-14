//! Length-prefixed binary-framed Unix-domain-socket protocol between `superalloy` instances
//! and the `temper` record broker.

use std::io::{Read, Write};

use serde::{Deserialize, Serialize};
use superalloy_temper::{CacheGeometry, OffloadIdentity, PrefixKey};

use crate::error::BrokerError;

/// Wire protocol version checked strictly during `Hello`.
pub const BROKER_PROTOCOL_VERSION: u32 = 1;
/// Maximum JSON control frame size (16 MiB).
pub const MAX_CONTROL_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Maximum binary payload frame size (256 MiB).
pub const MAX_PAYLOAD_FRAME_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BrokerRequest {
    Hello {
        protocol_version: u32,
        client_id: String,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    },
    Lookup {
        tokens: Vec<u32>,
        resident_consumed: u64,
    },
    Put {
        key: PrefixKey,
        offered_ancestors: Vec<PrefixKey>,
        bucket_digest: [u8; 16],
        page_count: usize,
        page_bytes: usize,
        row_bytes: usize,
    },
    Get {
        chain: Vec<PrefixKey>,
        endpoint_key: PrefixKey,
        skip_leading_pages: usize,
    },
    Stats,
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokerHit {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    pub chain: Vec<PrefixKey>,
    pub skip_leading_pages: usize,
    pub restore_pages: usize,
    pub transfer_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BrokerResponse {
    HelloAck {
        protocol_version: u32,
        pool_name: String,
        committed_records: usize,
        loaded_from_compact_catalog: bool,
    },
    LookupResult {
        hit: Option<BrokerHit>,
    },
    PutAck {
        stored: bool,
        file_len: u64,
    },
    GetAck {
        page_count: usize,
        page_bytes: usize,
        row_bytes: usize,
    },
    StatsResult {
        pool_name: String,
        namespaces: usize,
        committed_records: usize,
        used_bytes: u64,
        limit_bytes: u64,
    },
    ShutdownAck,
    Error {
        message: String,
    },
}

/// Write a length-prefixed JSON control message.
pub fn write_control<T: Serialize, W: Write>(w: &mut W, msg: &T) -> Result<(), BrokerError> {
    let json = serde_json::to_vec(msg)?;
    if json.len() > MAX_CONTROL_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "control frame {} bytes exceeds limit {MAX_CONTROL_FRAME_BYTES}",
            json.len()
        )));
    }
    w.write_all(&(json.len() as u32).to_le_bytes())
        .map_err(|e| BrokerError::io("write control len", e))?;
    w.write_all(&json)
        .map_err(|e| BrokerError::io("write control body", e))?;
    w.flush().map_err(|e| BrokerError::io("flush control", e))?;
    Ok(())
}

/// Read a length-prefixed JSON control message. Returns `Ok(None)` on clean EOF.
pub fn read_control<T: for<'de> Deserialize<'de>, R: Read>(
    r: &mut R,
) -> Result<Option<T>, BrokerError> {
    let mut len_buf = [0u8; 4];
    match r.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(BrokerError::io("read control len", e)),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_CONTROL_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "invalid control frame length {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| BrokerError::io("read control body", e))?;
    let val = serde_json::from_slice(&buf)?;
    Ok(Some(val))
}

/// Write a raw length-prefixed binary payload block.
pub fn write_blob<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), BrokerError> {
    if bytes.len() > MAX_PAYLOAD_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "payload frame {} bytes exceeds limit {MAX_PAYLOAD_FRAME_BYTES}",
            bytes.len()
        )));
    }
    w.write_all(&(bytes.len() as u32).to_le_bytes())
        .map_err(|e| BrokerError::io("write blob len", e))?;
    w.write_all(bytes)
        .map_err(|e| BrokerError::io("write blob body", e))?;
    w.flush().map_err(|e| BrokerError::io("flush blob", e))?;
    Ok(())
}

/// Read a raw length-prefixed binary payload block.
pub fn read_blob<R: Read>(r: &mut R) -> Result<Vec<u8>, BrokerError> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)
        .map_err(|e| BrokerError::io("read blob len", e))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_PAYLOAD_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "payload frame length {len} exceeds limit {MAX_PAYLOAD_FRAME_BYTES}"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| BrokerError::io("read blob body", e))?;
    Ok(buf)
}
