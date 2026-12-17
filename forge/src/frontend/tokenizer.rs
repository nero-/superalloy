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
    /// Non-empty `added_tokens` sorted by descending byte length for longest-match-first splitting.
    added_tokens_sorted: Vec<(String, u32)>,
    /// Fast O(1) first-byte filter indicating whether any entry in `added_tokens_sorted` starts with `b`.
    added_first_byte: [bool; 256],
    byte_level: bool,
    max_digit_run: usize,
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
            added_tokens_sorted: Vec::new(),
            added_first_byte: [false; 256],
            byte_level: false,
            max_digit_run: 1,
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

        let pre_tok_str = parsed
            .pre_tokenizer
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_default();
        let byte_level = pre_tok_str.contains("ByteLevel");
        let max_digit_run = if pre_tok_str.contains("{1,3}") { 3 } else { 1 };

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
        let byte_decode = byte_level_decode_map();

        if let Some(m) = &parsed.model {
            for (tok_str, &id) in &m.vocab {
                let raw = if byte_level {
                    decode_byte_level(tok_str, &byte_decode)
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
        let mut added_tokens_sorted: Vec<(String, u32)> = Vec::new();
        let mut added_first_byte = [false; 256];
        for at in &parsed.added_tokens {
            id_to_bytes[at.id as usize] = at.content.as_bytes().to_vec();
            token_to_id.insert(at.content.clone(), at.id);
            if !at.content.is_empty() {
                added_first_byte[at.content.as_bytes()[0] as usize] = true;
                added_tokens_sorted.push((at.content.clone(), at.id));
            }
        }
        added_tokens_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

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
            added_tokens_sorted,
            added_first_byte,
            byte_level,
            max_digit_run,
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

    /// Return the unique token ID if `marker` encodes to a single token that decodes back
    /// identically to `marker` (used to gate single-token reasoning and TML control delimiters).
    pub fn single_token_id(&self, marker: &str) -> Option<u32> {
        if marker.is_empty() {
            return None;
        }
        let ids = self.encode(marker);
        if ids.len() == 1 && self.decode_token_bytes(ids[0]) == marker.as_bytes() {
            return Some(ids[0]);
        }
        if let Some(&id) = self.token_to_id.get(marker) {
            if self.decode_token_bytes(id) == marker.as_bytes() {
                return Some(id);
            }
        }
        None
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

    /// Encode UTF-8 text into token IDs (added-token splitting, ByteLevel pre-tokenization,
    /// BPE merges, and lossless byte fallback).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        let mut out = Vec::new();
        if self.added_tokens_sorted.is_empty() {
            self.encode_segment(text, &mut out);
            return out;
        }

        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            if self.added_first_byte[bytes[i] as usize] {
                let rest = &text[i..];
                for (tok, id) in &self.added_tokens_sorted {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if i > seg_start {
                    self.encode_segment(&text[seg_start..i], &mut out);
                }
                out.push(id);
                i += len;
                seg_start = i;
            } else {
                let ch = text[i..].chars().next().expect("valid UTF-8 char boundary");
                i += ch.len_utf8();
            }
        }
        if seg_start < bytes.len() {
            self.encode_segment(&text[seg_start..], &mut out);
        }
        out
    }

    fn encode_segment(&self, segment: &str, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }

        if !self.bpe_ranks.is_empty() {
            self.encode_bpe(segment, out);
            return;
        }

        // Greedy match on vocabulary strings, falling back to single-byte tokens.
        let bytes = segment.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            // Probe multi-byte UTF-8 substrings up to 32 bytes when starting on a char boundary.
            if segment.is_char_boundary(i) {
                let max_end = (i + 32).min(bytes.len());
                let mut end = max_end;
                while end > i {
                    if segment.is_char_boundary(end) {
                        let sub = &segment[i..end];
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
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let byte_encode = byte_level_encode_map();
        let byte_decode = if self.byte_level {
            Some(byte_level_decode_map())
        } else {
            None
        };

        for chunk in pretokenize_byte_level_with_digits(text, self.max_digit_run) {
            let mut pieces: Vec<String> = if self.byte_level {
                chunk
                    .as_bytes()
                    .iter()
                    .map(|&b| byte_encode[b as usize].to_string())
                    .collect()
            } else {
                chunk.chars().map(|c| c.to_string()).collect()
            };

            loop {
                if pieces.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..(pieces.len() - 1) {
                    if let Some(&r) = self
                        .bpe_ranks
                        .get(&(pieces[i].clone(), pieces[i + 1].clone()))
                    {
                        if r < best_rank {
                            best_rank = r;
                            best_pair = Some((pieces[i].clone(), pieces[i + 1].clone()));
                        }
                    }
                }
                let Some((first, second)) = best_pair else {
                    break;
                };
                let mut merged = Vec::with_capacity(pieces.len());
                let mut idx = 0usize;
                while idx < pieces.len() {
                    if idx + 1 < pieces.len() && pieces[idx] == first && pieces[idx + 1] == second {
                        let mut combined = String::with_capacity(first.len() + second.len());
                        combined.push_str(&first);
                        combined.push_str(&second);
                        merged.push(combined);
                        idx += 2;
                    } else {
                        merged.push(std::mem::take(&mut pieces[idx]));
                        idx += 1;
                    }
                }
                pieces = merged;
            }

            for p in pieces {
                if let Some(&id) = self.token_to_id.get(&p) {
                    out.push(id);
                } else if let Some(rev) = byte_decode.as_ref() {
                    for b in decode_byte_level(&p, rev) {
                        out.push(self.byte_fallback_ids[b as usize].unwrap_or(u32::from(b)));
                    }
                } else {
                    for &b in p.as_bytes() {
                        out.push(self.byte_fallback_ids[b as usize].unwrap_or(u32::from(b)));
                    }
                }
            }
        }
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

fn match_contraction(b: &[u8]) -> Option<usize> {
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

/// Pure-Rust ByteLevel BPE pre-tokenizer matching the standard 6-branch regex split
/// (contractions, optional-prefix letters, single digits, optional-space punctuation + CR/LF,
/// whitespace ending in CR/LF, and remaining whitespace runs).
#[cfg(test)]
fn pretokenize_byte_level(text: &str) -> Vec<&str> {
    pretokenize_byte_level_with_digits(text, 1)
}

fn pretokenize_byte_level_with_digits(text: &str, max_digit_run: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let rest = &text[i..];

        // 1. English contractions ('s, 't, 're, 've, 'm, 'll, 'd, case-insensitive).
        if bytes[i] == b'\'' {
            if let Some(clen) = match_contraction(&bytes[i..]) {
                chunks.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().expect("non-empty rest");
        let c0_len = c0.len_utf8();

        // 2. Optional non-CR/LF non-letter/non-digit char followed by 1+ Unicode letters.
        if c0.is_alphabetic() {
            let mut end = c0_len;
            for (off, ch) in chars {
                if ch.is_alphabetic() {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
            let mut look = rest[c0_len..].char_indices();
            if let Some((_, c1)) = look.next() {
                if c1.is_alphabetic() {
                    let mut end = c0_len + c1.len_utf8();
                    for (off, ch) in look {
                        if ch.is_alphabetic() {
                            end = c0_len + off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // 3. Numeric digit run (1 digit for Qwen-style \p{N}, up to 3 digits for o200k-style \p{N}{1,3}).
        if c0.is_numeric() {
            let mut end = c0_len;
            let mut count = 1usize;
            for (off, ch) in rest[c0_len..].char_indices() {
                if count >= max_digit_run || !ch.is_numeric() {
                    break;
                }
                end = c0_len + off + ch.len_utf8();
                count += 1;
            }
            chunks.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4. Optional leading ASCII space + 1+ punctuation chars + trailing \r/\n.
        let punct_start = if c0 == ' ' {
            Some(c0_len)
        } else if !c0.is_whitespace() {
            Some(0)
        } else {
            None
        };
        if let Some(pstart) = punct_start {
            let mut end = pstart;
            let mut matched_punct = false;
            for (off, ch) in rest[pstart..].char_indices() {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    matched_punct = true;
                    end = pstart + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            if matched_punct {
                let tail_start = end;
                for (off, ch) in rest[tail_start..].char_indices() {
                    if ch == '\r' || ch == '\n' {
                        end = tail_start + off + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..i + end]);
                i += end;
                continue;
            }
        }

        // 5 & 6. Whitespace ending in \r/\n, or remaining whitespace runs (splitting off
        // a single trailing space before non-space so " word" keeps its leading space).
        if c0.is_whitespace() {
            let mut ws_end = c0_len;
            let mut last_nl_end = if c0 == '\r' || c0 == '\n' {
                Some(c0_len)
            } else {
                None
            };
            let mut last_ws_start = 0usize;
            for (off, ch) in rest[c0_len..].char_indices() {
                if ch.is_whitespace() {
                    let abs_start = c0_len + off;
                    let abs_end = abs_start + ch.len_utf8();
                    last_ws_start = abs_start;
                    ws_end = abs_end;
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(abs_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                chunks.push(&text[i..i + nl_end]);
                i += nl_end;
            } else if ws_end < rest.len() && last_ws_start > 0 {
                chunks.push(&text[i..i + last_ws_start]);
                i += last_ws_start;
            } else {
                chunks.push(&text[i..i + ws_end]);
                i += ws_end;
            }
            continue;
        }

        chunks.push(&text[i..i + c0_len]);
        i += c0_len;
    }

    chunks
}

fn byte_level_encode_map() -> [char; 256] {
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

fn byte_level_decode_map() -> HashMap<char, u8> {
    let fwd = byte_level_encode_map();
    let mut rev = HashMap::with_capacity(256);
    for (b, &ch) in fwd.iter().enumerate() {
        rev.insert(ch, b as u8);
    }
    rev
}

fn decode_byte_level(token: &str, rev: &HashMap<char, u8>) -> Vec<u8> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a complete ByteLevel BPE `tokenizer.json` with all 256 byte base tokens,
    /// multi-byte BPE merges, and special added tokens.
    fn build_byte_level_bpe_tokenizer() -> NativeTokenizer {
        let enc = byte_level_encode_map();
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(enc[b as usize].to_string(), serde_json::json!(b as u32));
        }
        // Merged subwords / words using ByteLevel 'Ġ' (space) prefix.
        let space = enc[b' ' as usize];
        let g_h = format!("{space}h");
        let g_he = format!("{space}he");
        let g_hel = format!("{space}hel");
        let g_hell = format!("{space}hell");
        let g_hello = format!("{space}hello");
        vocab.insert(g_h.clone(), serde_json::json!(256));
        vocab.insert(g_he.clone(), serde_json::json!(257));
        vocab.insert(g_hel.clone(), serde_json::json!(258));
        vocab.insert(g_hell.clone(), serde_json::json!(259));
        vocab.insert(g_hello.clone(), serde_json::json!(260));
        vocab.insert("he".to_string(), serde_json::json!(261));
        vocab.insert("hel".to_string(), serde_json::json!(262));
        vocab.insert("hell".to_string(), serde_json::json!(263));
        vocab.insert("hello".to_string(), serde_json::json!(264));
        vocab.insert("wo".to_string(), serde_json::json!(265));
        vocab.insert("wor".to_string(), serde_json::json!(266));
        vocab.insert("worl".to_string(), serde_json::json!(267));
        vocab.insert("world".to_string(), serde_json::json!(268));
        vocab.insert(format!("{space}wo"), serde_json::json!(269));
        vocab.insert(format!("{space}world"), serde_json::json!(270));
        // Deliberately include a cross-boundary merge candidate ("oĠ") to verify
        // pre-tokenization prevents merges from crossing chunk boundaries.
        vocab.insert(format!("o{space}"), serde_json::json!(271));

        let merges = serde_json::json!([
            [format!("{space}"), "h"],
            [g_h, "e"],
            [g_he, "l"],
            [g_hel, "l"],
            [g_hell, "o"],
            ["h", "e"],
            ["he", "l"],
            ["hel", "l"],
            ["hell", "o"],
            ["w", "o"],
            ["wo", "r"],
            ["wor", "l"],
            ["worl", "d"],
            [format!("{space}"), "wo"],
            [format!("{space}wo"), "rld"],
            ["o", format!("{space}")],
        ]);

        let json = serde_json::json!({
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
            "added_tokens": [
                { "id": 300, "content": "<|im_start|>", "special": true },
                { "id": 301, "content": "<|im_end|>", "special": true },
                { "id": 302, "content": "<think>", "special": false },
                { "id": 303, "content": "</think>", "special": false },
                { "id": 304, "content": "<|im_", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            }
        });
        let bytes = serde_json::to_vec(&json).unwrap();
        NativeTokenizer::from_tokenizer_json(&bytes, 305, vec![301]).unwrap()
    }

    #[test]
    fn special_added_tokens_emit_exact_single_ids_without_bpe_splitting() {
        let tok = build_byte_level_bpe_tokenizer();
        let prompt = "<|im_start|>user\n hello<|im_end|><think>world</think>";
        let ids = tok.encode(prompt);

        // Longest-match-first ensures `<|im_start|>` (300) wins over shorter `<|im_` (304).
        assert_eq!(ids[0], 300, "leading <|im_start|> must be single exact ID");
        assert!(ids.contains(&301), "<|im_end|> must be emitted verbatim");
        assert!(ids.contains(&302), "<think> must be emitted verbatim");
        assert!(ids.contains(&303), "</think> must be emitted verbatim");
        assert!(!ids.contains(&304), "shorter prefix <|im_ must not shadow <|im_start|>");

        // Verify adjacent special tokens and exact positioning.
        let end_pos = ids.iter().position(|&x| x == 301).unwrap();
        assert_eq!(ids[end_pos + 1], 302);
        assert_eq!(ids[end_pos + 2], 268, "'world' merges inside its chunk");
        assert_eq!(ids[end_pos + 3], 303);

        // Leading space stays attached to "hello" -> single token 260 (`Ġhello`).
        assert_eq!(ids[end_pos - 1], 260);
        assert_eq!(tok.decode_tokens(&ids), prompt);
    }

    #[test]
    fn pretokenization_attaches_leading_space_and_splits_digits_newlines_contractions() {
        assert_eq!(
            pretokenize_byte_level("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
        assert_eq!(
            pretokenize_byte_level("I'm don't won't I'VE we'LL they'D it'S"),
            vec![
                "I", "'m", " don", "'t", " won", "'t", " I", "'VE", " we", "'LL", " they", "'D",
                " it", "'S"
            ]
        );
        assert_eq!(
            pretokenize_byte_level("def foo():\n    return 42\n"),
            vec!["def", " foo", "():\n", "   ", " return", " ", "4", "2", "\n"]
        );
        assert_eq!(
            pretokenize_byte_level("a\n  b\r\n   "),
            vec!["a", "\n", " ", " b", "\r\n", "   "]
        );
        assert_eq!(
            pretokenize_byte_level(" hello world"),
            vec![" hello", " world"]
        );

        let tok = build_byte_level_bpe_tokenizer();
        // `"hello hello"` splits as `["hello", " hello"]` -> `[264, 260]`, never merging `"oĠ"`.
        assert_eq!(tok.encode("hello hello"), vec![264, 260]);
    }

    #[test]
    fn byte_level_bpe_round_trips_mixed_english_code_punctuation_numbers_and_utf8() {
        let tok = build_byte_level_bpe_tokenizer();
        let samples = [
            "Hello, world! It's 2026: price = $19.95 (42% off).",
            "fn main() {\n    let x = 12345;\n    println!(\"ok: {}\", x);\n}\n",
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n你好世界 🚀 café naïve — 3.14159<|im_end|>",
            "   \t\r\n  leading   and   trailing   spaces   ",
            "<think>\nStep 1: 9 + 10 = 19.\nStep 2: check 're/'ve/'ll/'d/'m/'s/'t.\n</think>",
        ];
        for sample in samples {
            let ids = tok.encode(sample);
            assert!(!ids.is_empty());
            assert_eq!(
                tok.decode_tokens(&ids),
                sample,
                "round-trip mismatch for sample: {sample:?}"
            );
        }
    }
}
