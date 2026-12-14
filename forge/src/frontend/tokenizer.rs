//! Asset digest-verified pure-Rust tokenizer loader (HuggingFace `tokenizer.json` + byte-exact
//! fallback table) with zero Python or C++ dependencies.

use std::collections::HashMap;

use serde::Deserialize;
use superalloy_ingot::{sha256_bytes, AuthorizedCore};

use crate::error::ForgeError;

/// Verified native tokenizer used by `forge`'s frontend and grammar engine.
#[derive(Debug, Clone)]
pub struct NativeTokenizer {
    vocab_size: usize,
    token_to_id: HashMap<String, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    /// Ordered BPE merge pairs `(a, b) -> rank` when loaded from a BPE `tokenizer.json`.
    bpe_ranks: HashMap<(String, String), usize>,
    byte_level: bool,
    eos_token_ids: Vec<u32>,
    /// Lookup from single byte `0..=255` to token ID for lossless byte fallback.
    byte_fallback_ids: [Option<u32>; 256],
}

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    model: Option<HfModel>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
struct HfModel {
    #[serde(default)]
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

impl NativeTokenizer {
    /// Load and SHA-256 verify the tokenizer asset from an [`AuthorizedCore`], falling back to
    /// a deterministic byte-level vocabulary matching `VocabContract.vocabulary` if no
    /// `tokenizer.json` asset is bundled (e.g., synthetic minimal cores).
    pub fn from_authorized_core(
        authorized: &AuthorizedCore,
        vocab_size: usize,
        eos_token_ids: Vec<u32>,
    ) -> Result<Self, ForgeError> {
        let asset = authorized
            .core_body()
            .assets
            .iter()
            .find(|a| a.name == "tokenizer.json" || a.name.ends_with("/tokenizer.json"));

        if let Some(a) = asset {
            let bytes = read_verified_asset(authorized, a)?;
            return Self::from_tokenizer_json(&bytes, vocab_size, eos_token_ids);
        }

        Ok(Self::byte_fallback(vocab_size.max(260), eos_token_ids))
    }

    /// Construct a deterministic byte-level tokenizer (`id 0..255` = raw bytes, `256+` = specials).
    pub fn byte_fallback(vocab_size: usize, eos_token_ids: Vec<u32>) -> Self {
        let size = vocab_size.max(260);
        let mut id_to_bytes = vec![Vec::new(); size];
        let mut token_to_id = HashMap::new();
        let mut byte_fallback_ids = [None; 256];
        for b in 0..=255u8 {
            id_to_bytes[b as usize] = vec![b];
            byte_fallback_ids[b as usize] = Some(u32::from(b));
            if b.is_ascii() {
                token_to_id.insert((b as char).to_string(), u32::from(b));
            }
        }
        Self {
            vocab_size: size,
            token_to_id,
            id_to_bytes,
            bpe_ranks: HashMap::new(),
            byte_level: false,
            eos_token_ids,
            byte_fallback_ids,
        }
    }

    /// Construct a tokenizer with explicit `(id, bytes)` entries (ideal for tests & custom vocabs).
    pub fn from_byte_table(
        vocab_size: usize,
        entries: &[(u32, &[u8])],
        eos_token_ids: Vec<u32>,
    ) -> Self {
        let mut tok = Self::byte_fallback(vocab_size, eos_token_ids);
        for &(id, bytes) in entries {
            let idx = id as usize;
            if idx < tok.id_to_bytes.len() {
                tok.id_to_bytes[idx] = bytes.to_vec();
                if let Ok(s) = std::str::from_utf8(bytes) {
                    tok.token_to_id.insert(s.to_string(), id);
                }
                if bytes.len() == 1 {
                    tok.byte_fallback_ids[bytes[0] as usize] = Some(id);
                }
            }
        }
        tok
    }

    /// Parse a HuggingFace `tokenizer.json` document into a native byte-exact tokenizer.
    pub fn from_tokenizer_json(
        json_bytes: &[u8],
        contract_vocab_size: usize,
        eos_token_ids: Vec<u32>,
    ) -> Result<Self, ForgeError> {
        let parsed: HfTokenizerJson = serde_json::from_slice(json_bytes).map_err(|e| {
            ForgeError::Frontend(format!("failed to parse tokenizer.json: {e}"))
        })?;

        let byte_level = parsed
            .pre_tokenizer
            .as_ref()
            .map(|v| v.to_string().contains("ByteLevel"))
            .unwrap_or(false);

        let mut max_id = contract_vocab_size;
        if let Some(m) = &parsed.model {
            for &id in m.vocab.values() {
                max_id = max_id.max(id as usize + 1);
            }
        }
        for at in &parsed.added_tokens {
            max_id = max_id.max(at.id as usize + 1);
        }

        let mut id_to_bytes = vec![Vec::new(); max_id];
        let mut token_to_id = HashMap::new();
        let mut byte_fallback_ids = [None; 256];
        let gpt2_decode = gpt2_unicode_to_byte_map();

        if let Some(m) = &parsed.model {
            for (tok_str, &id) in &m.vocab {
                let raw = if byte_level {
                    decode_gpt2_byte_level(tok_str, &gpt2_decode)
                } else {
                    tok_str.as_bytes().to_vec()
                };
                if raw.len() == 1 && byte_fallback_ids[raw[0] as usize].is_none() {
                    byte_fallback_ids[raw[0] as usize] = Some(id);
                }
                id_to_bytes[id as usize] = raw;
                token_to_id.insert(tok_str.clone(), id);
            }
        }
        for at in &parsed.added_tokens {
            id_to_bytes[at.id as usize] = at.content.as_bytes().to_vec();
            token_to_id.insert(at.content.clone(), at.id);
        }

        let mut bpe_ranks = HashMap::new();
        if let Some(m) = &parsed.model {
            for (rank, entry) in m.merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(arr) = entry.as_array() {
                    if arr.len() == 2 {
                        if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                            bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        Ok(Self {
            vocab_size: max_id,
            token_to_id,
            id_to_bytes,
            bpe_ranks,
            byte_level,
            eos_token_ids,
            byte_fallback_ids,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Byte representation of `token_id`, empty if out of range.
    #[inline]
    pub fn decode_token_bytes(&self, token_id: u32) -> &[u8] {
        self.id_to_bytes
            .get(token_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Decode a sequence of token IDs into a UTF-8 string (lossy only on invalid final bytes).
    pub fn decode_tokens(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            bytes.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encode UTF-8 text into token IDs (greedy longest-token / BPE merge + lossless byte fallback).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        if !self.bpe_ranks.is_empty() {
            return self.encode_bpe(text);
        }

        // Greedy match on vocabulary strings, falling back to single-byte tokens.
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            // Probe multi-byte UTF-8 substrings up to 32 bytes when starting on a char boundary.
            if text.is_char_boundary(i) {
                let max_end = (i + 32).min(bytes.len());
                let mut end = max_end;
                while end > i {
                    if text.is_char_boundary(end) {
                        let sub = &text[i..end];
                        if let Some(&id) = self.token_to_id.get(sub) {
                            matched = Some((id, end - i));
                            break;
                        }
                    }
                    end -= 1;
                }
            }
            if let Some((id, len)) = matched {
                out.push(id);
                i += len;
            } else {
                let b = bytes[i];
                let id = self.byte_fallback_ids[b as usize].unwrap_or(u32::from(b));
                out.push(id);
                i += 1;
            }
        }
        out
    }

    fn encode_bpe(&self, text: &str) -> Vec<u32> {
        let gpt2_encode = gpt2_byte_to_unicode_map();
        let mut pieces: Vec<String> = if self.byte_level {
            text.as_bytes()
                .iter()
                .map(|&b| gpt2_encode[b as usize].to_string())
                .collect()
        } else {
            text.chars().map(|c| c.to_string()).collect()
        };

        loop {
            if pieces.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_pos = None;
            for i in 0..(pieces.len() - 1) {
                if let Some(&r) = self
                    .bpe_ranks
                    .get(&(pieces[i].clone(), pieces[i + 1].clone()))
                {
                    if r < best_rank {
                        best_rank = r;
                        best_pos = Some(i);
                    }
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let merged = format!("{}{}", pieces[pos], pieces[pos + 1]);
            pieces[pos] = merged;
            pieces.remove(pos + 1);
        }

        let mut out = Vec::with_capacity(pieces.len());
        for p in pieces {
            if let Some(&id) = self.token_to_id.get(&p) {
                out.push(id);
            } else {
                for &b in p.as_bytes() {
                    out.push(self.byte_fallback_ids[b as usize].unwrap_or(u32::from(b)));
                }
            }
        }
        out
    }
}

/// Read and strictly verify the SHA-256 digest of a [`superalloy_ingot::proto::FrontendAsset`].
pub fn read_verified_asset(
    authorized: &AuthorizedCore,
    asset: &superalloy_ingot::proto::FrontendAsset,
) -> Result<Vec<u8>, ForgeError> {
    let slice = asset
        .payload
        .as_ref()
        .and_then(|u| u.slice.as_ref())
        .ok_or_else(|| {
            ForgeError::Frontend(format!("FrontendAsset `{}` missing payload slice", asset.name))
        })?;
    let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
        ForgeError::Frontend(format!(
            "FrontendAsset `{}` has invalid payload_id length",
            asset.name
        ))
    })?;
    let bytes = authorized
        .container()
        .read_payload_slice(&pid, slice.offset, slice.nbytes)?;
    if asset.sha256.len() != 32 {
        return Err(ForgeError::Frontend(format!(
            "FrontendAsset `{}` missing 32-byte SHA-256 digest",
            asset.name
        )));
    }
    let actual = sha256_bytes(&bytes);
    if actual.as_slice() != asset.sha256.as_slice() {
        return Err(ForgeError::Frontend(format!(
            "FrontendAsset `{}` SHA-256 digest mismatch",
            asset.name
        )));
    }
    Ok(bytes)
}

fn gpt2_byte_to_unicode_map() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut map = ['\0'; 256];
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        map[b as usize] = char::from_u32(c).unwrap_or('?');
    }
    map
}

fn gpt2_unicode_to_byte_map() -> HashMap<char, u8> {
    let fwd = gpt2_byte_to_unicode_map();
    let mut rev = HashMap::with_capacity(256);
    for (b, &ch) in fwd.iter().enumerate() {
        rev.insert(ch, b as u8);
    }
    rev
}

fn decode_gpt2_byte_level(token: &str, rev: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        if let Some(&b) = rev.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}
