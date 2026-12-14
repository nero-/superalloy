//! Retraction-free byte-level UTF-8 + `verbatim / content / reasoning / tool` streaming
//! parser with `partial_marker` suffix buffering, bounded tool envelopes (1 MiB / 8 MiB),
//! token stop sequences (up to 16 × 64 IDs), and string stops (up to 4 strings / 4 KiB).

use superalloy_ingot::proto::{FrontendContract, ReasoningParserKind, ToolParserKind};

use crate::error::ForgeError;

/// Maximum bytes for a single parsed tool-call envelope (1 MiB).
pub const MAX_TOOL_ENVELOPE_BYTES: usize = 1024 * 1024;
/// Maximum cumulative bytes across all tool-call envelopes in one response (8 MiB).
pub const MAX_TOTAL_TOOL_BYTES: usize = 8 * 1024 * 1024;
/// Maximum configured token stop sequences.
pub const MAX_TOKEN_STOP_SEQUENCES: usize = 16;
/// Maximum token IDs per token stop sequence.
pub const MAX_TOKEN_STOP_LEN: usize = 64;
/// Maximum configured string stop sequences.
pub const MAX_STRING_STOPS: usize = 4;
/// Maximum total bytes across all configured string stop sequences (4 KiB).
pub const MAX_STRING_STOPS_TOTAL_BYTES: usize = 4096;

/// Validated stop-sequence configuration attached to a request.
#[derive(Debug, Clone, Default)]
pub struct StopConfig {
    pub token_stops: Vec<Vec<u32>>,
    pub string_stops: Vec<String>,
}

impl StopConfig {
    pub fn new(token_stops: Vec<Vec<u32>>, string_stops: Vec<String>) -> Result<Self, ForgeError> {
        if token_stops.len() > MAX_TOKEN_STOP_SEQUENCES {
            return Err(ForgeError::InvalidRequest(format!(
                "too many token stop sequences ({} > {MAX_TOKEN_STOP_SEQUENCES})",
                token_stops.len()
            )));
        }
        for (i, seq) in token_stops.iter().enumerate() {
            if seq.is_empty() || seq.len() > MAX_TOKEN_STOP_LEN {
                return Err(ForgeError::InvalidRequest(format!(
                    "token stop sequence {i} length {} must be in 1..={MAX_TOKEN_STOP_LEN}",
                    seq.len()
                )));
            }
        }
        if string_stops.len() > MAX_STRING_STOPS {
            return Err(ForgeError::InvalidRequest(format!(
                "too many string stop sequences ({} > {MAX_STRING_STOPS})",
                string_stops.len()
            )));
        }
        let mut total_bytes = 0usize;
        for s in &string_stops {
            if s.is_empty() {
                return Err(ForgeError::InvalidRequest(
                    "empty string stop sequence is not allowed".to_string(),
                ));
            }
            total_bytes += s.len();
        }
        if total_bytes > MAX_STRING_STOPS_TOTAL_BYTES {
            return Err(ForgeError::InvalidRequest(format!(
                "string stop sequences total {total_bytes} bytes exceeds {MAX_STRING_STOPS_TOTAL_BYTES} B"
            )));
        }
        Ok(Self {
            token_stops,
            string_stops,
        })
    }

    pub fn has_stops(&self) -> bool {
        !self.token_stops.is_empty() || !self.string_stops.is_empty()
    }
}

/// Parsed tool call emitted when a complete tool envelope closes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Output delta emitted by [`StreamingOutputParser::push_token`] without retraction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParserDelta {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub matched_stop: bool,
    pub matched_stop_text: Option<String>,
}

impl ParserDelta {
    pub fn has_visible_output(&self) -> bool {
        !self.content.is_empty() || !self.reasoning.is_empty() || !self.tool_calls.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Verbatim,
    Content,
    Reasoning,
    Tool,
}

/// Retraction-free byte-level streaming parser.
#[derive(Debug, Clone)]
pub struct StreamingOutputParser {
    mode: ParserMode,
    reasoning_open: Option<String>,
    reasoning_close: Option<String>,
    tool_open: Option<String>,
    tool_close: Option<String>,
    stops: StopConfig,
    /// Trailing incomplete UTF-8 byte sequence (0..=3 bytes) awaiting completion.
    utf8_pending: Vec<u8>,
    /// Valid UTF-8 text buffered for marker / stop matching (`partial_marker` holdback).
    text_pending: String,
    /// Recent token ring for token-ID stop sequence matching.
    recent_tokens: Vec<u32>,
    /// Current in-progress tool envelope buffer.
    tool_buf: String,
    total_tool_bytes: usize,
    tool_call_count: usize,
    stopped: bool,
}

impl StreamingOutputParser {
    /// Construct a streaming parser configured from the core's [`FrontendContract`].
    pub fn from_contract(
        contract: Option<&FrontendContract>,
        verbatim: bool,
        stops: StopConfig,
    ) -> Self {
        let mut reasoning_open = None;
        let mut reasoning_close = None;
        let mut tool_open = None;
        let mut tool_close = None;

        if !verbatim {
            if let Some(fc) = contract {
                if let Some(r) = &fc.reasoning {
                    let kind = ReasoningParserKind::try_from(r.kind)
                        .unwrap_or(ReasoningParserKind::Unspecified);
                    if kind != ReasoningParserKind::Unspecified {
                        let open = if r.open.is_empty() {
                            "<think>".to_string()
                        } else {
                            r.open.clone()
                        };
                        let close = if r.close.is_empty() {
                            "</think>".to_string()
                        } else {
                            r.close.clone()
                        };
                        reasoning_open = Some(open);
                        reasoning_close = Some(close);
                    }
                }
                if let Some(t) = &fc.tools {
                    let kind =
                        ToolParserKind::try_from(t.kind).unwrap_or(ToolParserKind::Unspecified);
                    if kind != ToolParserKind::Unspecified {
                        let (open, close) = match kind {
                            ToolParserKind::CallBlock => ("<call>", "</call>"),
                            ToolParserKind::Dsml => ("<dsml:invoke>", "</dsml:invoke>"),
                            _ => ("<tool_call>", "</tool_call>"),
                        };
                        tool_open = Some(open.to_string());
                        tool_close = Some(close.to_string());
                    }
                }
            }
        }

        Self {
            mode: if verbatim {
                ParserMode::Verbatim
            } else {
                ParserMode::Content
            },
            reasoning_open,
            reasoning_close,
            tool_open,
            tool_close,
            stops,
            utf8_pending: Vec::with_capacity(4),
            text_pending: String::new(),
            recent_tokens: Vec::new(),
            tool_buf: String::new(),
            total_tool_bytes: 0,
            tool_call_count: 0,
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push one generated token (`token_id`, raw `token_bytes`) into the byte-level state machine.
    pub fn push_token(&mut self, token_id: u32, token_bytes: &[u8]) -> Result<ParserDelta, ForgeError> {
        let mut delta = ParserDelta::default();
        if self.stopped {
            return Ok(delta);
        }

        // 1. Check token-ID stop sequences before emitting bytes.
        if !self.stops.token_stops.is_empty() {
            self.recent_tokens.push(token_id);
            let max_stop = self
                .stops
                .token_stops
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            if self.recent_tokens.len() > max_stop {
                let drop_n = self.recent_tokens.len() - max_stop;
                self.recent_tokens.drain(..drop_n);
            }
            for seq in &self.stops.token_stops {
                if self.recent_tokens.ends_with(seq) {
                    self.stopped = true;
                    delta.matched_stop = true;
                    return Ok(delta);
                }
            }
        }

        // 2. Retraction-free incremental UTF-8 decode: buffer incomplete trailing multi-byte
        //    sequences across token boundaries without emitting U+FFFD!
        self.utf8_pending.extend_from_slice(token_bytes);
        let decoded = drain_valid_utf8_prefix(&mut self.utf8_pending);
        if decoded.is_empty() {
            return Ok(delta);
        }
        self.text_pending.push_str(&decoded);

        // 3. Process state transitions, markers, and string stops.
        self.drain_pending(&mut delta, false)?;
        Ok(delta)
    }

    /// Flush any remaining held-back `partial_marker` suffix at end-of-stream (`EOS` / `Length`).
    pub fn finish(&mut self) -> Result<ParserDelta, ForgeError> {
        let mut delta = ParserDelta::default();
        if !self.utf8_pending.is_empty() {
            // Only at hard EOS: flush any genuinely truncated final bytes cleanly.
            let rem = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.text_pending.push_str(&rem);
        }
        self.drain_pending(&mut delta, true)?;
        Ok(delta)
    }

    fn drain_pending(&mut self, delta: &mut ParserDelta, eof: bool) -> Result<(), ForgeError> {
        loop {
            if self.text_pending.is_empty() {
                break;
            }

            // Check string stop sequences first (in any non-tool mode or verbatim).
            if let Some((pos, stop_len, stop_str)) = self.find_earliest_string_stop() {
                let before = self.text_pending[..pos].to_string();
                self.text_pending.drain(..pos + stop_len);
                self.emit_text_for_mode(&before, delta)?;
                self.stopped = true;
                delta.matched_stop = true;
                delta.matched_stop_text = Some(stop_str);
                return Ok(());
            }

            match self.mode {
                ParserMode::Verbatim => {
                    let hold = if eof { 0 } else { self.longest_stop_prefix_suffix() };
                    let emit_len = self.text_pending.len().saturating_sub(hold);
                    if emit_len == 0 {
                        break;
                    }
                    let chunk: String = self.text_pending.drain(..emit_len).collect();
                    delta.content.push_str(&chunk);
                    break;
                }
                ParserMode::Content => {
                    // Check earliest reasoning_open or tool_open marker.
                    let r_pos = self
                        .reasoning_open
                        .as_deref()
                        .and_then(|m| self.text_pending.find(m).map(|p| (p, m.len(), true)));
                    let t_pos = self
                        .tool_open
                        .as_deref()
                        .and_then(|m| self.text_pending.find(m).map(|p| (p, m.len(), false)));
                    let earliest = match (r_pos, t_pos) {
                        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };

                    if let Some((pos, mlen, is_reasoning)) = earliest {
                        if pos > 0 {
                            let before: String = self.text_pending.drain(..pos).collect();
                            delta.content.push_str(&before);
                        }
                        self.text_pending.drain(..mlen);
                        self.mode = if is_reasoning {
                            ParserMode::Reasoning
                        } else {
                            self.tool_buf.clear();
                            ParserMode::Tool
                        };
                        continue;
                    }

                    // Hold back any suffix that is a partial prefix of a marker or string stop.
                    let hold = if eof {
                        0
                    } else {
                        let mut h = self.longest_stop_prefix_suffix();
                        if let Some(m) = &self.reasoning_open {
                            h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                        }
                        if let Some(m) = &self.tool_open {
                            h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                        }
                        h
                    };
                    let emit_len = self.text_pending.len().saturating_sub(hold);
                    if emit_len == 0 {
                        break;
                    }
                    let chunk: String = self.text_pending.drain(..emit_len).collect();
                    delta.content.push_str(&chunk);
                    break;
                }
                ParserMode::Reasoning => {
                    if let Some(close) = self.reasoning_close.clone() {
                        if let Some(pos) = self.text_pending.find(&close) {
                            if pos > 0 {
                                let before: String = self.text_pending.drain(..pos).collect();
                                delta.reasoning.push_str(&before);
                            }
                            self.text_pending.drain(..close.len());
                            self.mode = ParserMode::Content;
                            continue;
                        }
                        let hold = if eof {
                            0
                        } else {
                            self.longest_stop_prefix_suffix()
                                .max(longest_partial_marker_suffix(&self.text_pending, &close))
                        };
                        let emit_len = self.text_pending.len().saturating_sub(hold);
                        if emit_len == 0 {
                            break;
                        }
                        let chunk: String = self.text_pending.drain(..emit_len).collect();
                        delta.reasoning.push_str(&chunk);
                        break;
                    } else {
                        self.mode = ParserMode::Content;
                    }
                }
                ParserMode::Tool => {
                    if let Some(close) = self.tool_close.clone() {
                        if let Some(pos) = self.text_pending.find(&close) {
                            let body: String = self.text_pending.drain(..pos).collect();
                            self.text_pending.drain(..close.len());
                            self.append_tool_bytes(&body)?;
                            let parsed = self.finalize_tool_envelope();
                            delta.tool_calls.push(parsed);
                            self.mode = ParserMode::Content;
                            continue;
                        }
                        let hold = if eof {
                            0
                        } else {
                            longest_partial_marker_suffix(&self.text_pending, &close)
                        };
                        let take_len = self.text_pending.len().saturating_sub(hold);
                        if take_len > 0 {
                            let chunk: String = self.text_pending.drain(..take_len).collect();
                            self.append_tool_bytes(&chunk)?;
                        }
                        if eof && !self.tool_buf.is_empty() {
                            // Unclosed tool envelope at EOF: emit verbatim as content without losing data.
                            delta.content.push_str(&self.tool_buf);
                            self.tool_buf.clear();
                            self.mode = ParserMode::Content;
                        }
                        break;
                    } else {
                        self.mode = ParserMode::Content;
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_text_for_mode(&mut self, text: &str, delta: &mut ParserDelta) -> Result<(), ForgeError> {
        if text.is_empty() {
            return Ok(());
        }
        match self.mode {
            ParserMode::Verbatim | ParserMode::Content => delta.content.push_str(text),
            ParserMode::Reasoning => delta.reasoning.push_str(text),
            ParserMode::Tool => self.append_tool_bytes(text)?,
        }
        Ok(())
    }

    fn append_tool_bytes(&mut self, s: &str) -> Result<(), ForgeError> {
        if self.tool_buf.len() + s.len() > MAX_TOOL_ENVELOPE_BYTES {
            return Err(ForgeError::Frontend(format!(
                "tool call envelope exceeds 1 MiB limit ({MAX_TOOL_ENVELOPE_BYTES} B)"
            )));
        }
        if self.total_tool_bytes + s.len() > MAX_TOTAL_TOOL_BYTES {
            return Err(ForgeError::Frontend(format!(
                "total tool call payload exceeds 8 MiB limit ({MAX_TOTAL_TOOL_BYTES} B)"
            )));
        }
        self.tool_buf.push_str(s);
        self.total_tool_bytes += s.len();
        Ok(())
    }

    fn finalize_tool_envelope(&mut self) -> ParsedToolCall {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        let index = self.tool_call_count;
        self.tool_call_count += 1;

        let (name, arguments) = if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let n = v
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("function")
                .to_string();
            let args = match v.get("arguments") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            (n, args)
        } else {
            ("function".to_string(), raw)
        };

        ParsedToolCall {
            index,
            id: format!("call_{index}"),
            name,
            arguments,
        }
    }

    fn find_earliest_string_stop(&self) -> Option<(usize, usize, String)> {
        let mut best: Option<(usize, usize, String)> = None;
        for stop in &self.stops.string_stops {
            if let Some(pos) = self.text_pending.find(stop.as_str()) {
                if best.as_ref().map(|b| pos < b.0).unwrap_or(true) {
                    best = Some((pos, stop.len(), stop.clone()));
                }
            }
        }
        best
    }

    fn longest_stop_prefix_suffix(&self) -> usize {
        let mut max_h = 0usize;
        for stop in &self.stops.string_stops {
            max_h = max_h.max(longest_partial_marker_suffix(&self.text_pending, stop));
        }
        max_h
    }
}

/// Drain the longest valid UTF-8 prefix from `buf`, keeping only an incomplete trailing
/// multi-byte sequence (1..=3 bytes) in `buf`.
fn drain_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut cursor = 0usize;
    while cursor < buf.len() {
        match std::str::from_utf8(&buf[cursor..]) {
            Ok(valid) => {
                out.push_str(valid);
                cursor = buf.len();
                break;
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    // SAFETY: `from_utf8` verified `[cursor..cursor+valid_up_to]` is valid UTF-8.
                    let s = unsafe {
                        std::str::from_utf8_unchecked(&buf[cursor..cursor + valid_up_to])
                    };
                    out.push_str(s);
                    cursor += valid_up_to;
                }
                if let Some(error_len) = err.error_len() {
                    // Truly invalid byte sequence (not an incomplete suffix): skip cleanly with U+FFFD.
                    out.push('\u{FFFD}');
                    cursor += error_len;
                } else {
                    // Incomplete multi-byte UTF-8 sequence at tail -> keep in `buf` for next token!
                    break;
                }
            }
        }
    }
    if cursor > 0 {
        buf.drain(..cursor);
    }
    out
}

/// Length (in bytes) of the longest non-empty proper suffix of `text` that is a prefix of `marker`.
fn longest_partial_marker_suffix(text: &str, marker: &str) -> usize {
    if text.is_empty() || marker.len() <= 1 {
        return 0;
    }
    let max_k = text.len().min(marker.len() - 1);
    for k in (1..=max_k).rev() {
        let start = text.len() - k;
        if text.is_char_boundary(start) && marker.starts_with(&text[start..]) {
            return k;
        }
    }
    0
}
