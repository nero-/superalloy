//! Retraction-free byte-level UTF-8 + `verbatim / content / reasoning / tool / TMLv0` streaming
//! parser with prompt-tail start detection, single-token delimiter gating, `partial_marker`
//! suffix buffering, bounded tool envelopes (1 MiB / 8 MiB), token stop sequences (up to 16 × 64
//! IDs), and string stops (up to 4 strings / 4 KiB).

use superalloy_ingot::proto::{FrontendContract, ReasoningParserKind, ToolParserKind};

use crate::error::ForgeError;
use crate::frontend::tokenizer::NativeTokenizer;

/// Maximum bytes for a single parsed tool-call envelope or TML header (1 MiB).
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

// TMLv0 control-token markers (Hyperflare `helios/src/output/tml.rs`).
const TML_MODEL: &str = "<|message_model|>";
const TML_USER: &str = "<|message_user|>";
const TML_SYSTEM: &str = "<|message_system|>";
const TML_TOOL: &str = "<|message_tool|>";
const TML_TEXT: &str = "<|content_text|>";
const TML_THINK: &str = "<|content_thinking|>";
const TML_JSON_CALL: &str = "<|content_invoke_tool_json|>";
const TML_TEXT_CALL: &str = "<|content_invoke_tool_text|>";
const TML_TOOL_ERROR: &str = "<|content_tool_error|>";
const TML_XML: &str = "<|content_xml|>";
const TML_IMAGE: &str = "<|content_image|>";
const TML_END: &str = "<|end_message|>";
const TML_TURN_END: &str = "<|content_model_end_sampling|>";
const TML_BEGIN: &str = "<|begin_of_text|>";

const TML_CONTROL_MARKERS: [&str; 14] = [
    TML_MODEL,
    TML_USER,
    TML_SYSTEM,
    TML_TOOL,
    TML_TEXT,
    TML_THINK,
    TML_JSON_CALL,
    TML_TEXT_CALL,
    TML_TOOL_ERROR,
    TML_XML,
    TML_IMAGE,
    TML_END,
    TML_TURN_END,
    TML_BEGIN,
];

/// Initial parser state detected from the rendered prompt tail and frontend contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputStart {
    #[default]
    Content,
    Reasoning,
    TmlFrame,
    TmlHeader,
    TmlContent,
    TmlReasoning,
    TmlTool,
}

/// True when `contract` uses TMLv0 control-token framing (either `TmlJson` tools or
/// `ContentHeaders` reasoning, covering both legacy and updated TMLv0 cores).
pub fn is_tml_contract(contract: &FrontendContract) -> bool {
    let tool_tml = contract
        .tools
        .as_ref()
        .and_then(|t| ToolParserKind::try_from(t.kind).ok())
        == Some(ToolParserKind::TmlJson);
    let reason_tml = contract
        .reasoning
        .as_ref()
        .and_then(|r| ReasoningParserKind::try_from(r.kind).ok())
        == Some(ReasoningParserKind::ContentHeaders);
    tool_tml || reason_tml
}

fn tml_start_for_marker(marker: &str) -> OutputStart {
    match marker {
        TML_MODEL | TML_USER | TML_SYSTEM | TML_TOOL => OutputStart::TmlHeader,
        TML_THINK => OutputStart::TmlReasoning,
        TML_JSON_CALL => OutputStart::TmlTool,
        TML_TEXT | TML_TEXT_CALL | TML_TOOL_ERROR | TML_XML | TML_IMAGE => OutputStart::TmlContent,
        _ => OutputStart::TmlFrame,
    }
}

/// Detect the initial output parser state from the rendered chat prompt and its token IDs.
///
/// - For TMLv0 contracts (`ToolParserKind::TmlJson` or `ReasoningParserKind::ContentHeaders`),
///   scans `prompt_tokens` backward for the last TML control token (falling back to rendered
///   text markers when the tokenizer has no single-token TML control IDs).
/// - For tagged reasoning contracts (e.g., `<think>` / `</think>`), locates the last `assistant_marker`,
///   advances past any later `message_end_markers`, and returns [`OutputStart::Reasoning`] if
///   `reasoning.open` appears after it with no subsequent `reasoning.close`.
pub fn detect_output_start(
    contract: Option<&FrontendContract>,
    rendered_text: &str,
    prompt_tokens: &[u32],
    tokenizer: &NativeTokenizer,
) -> OutputStart {
    let Some(fc) = contract else {
        return OutputStart::Content;
    };

    if is_tml_contract(fc) {
        let mut controls: Vec<(u32, &'static str)> = Vec::new();
        for &marker in &TML_CONTROL_MARKERS {
            if let Some(id) = tokenizer.single_token_id(marker) {
                controls.push((id, marker));
            }
        }
        if !controls.is_empty() {
            for &tok in prompt_tokens.iter().rev() {
                if let Some(&(_, marker)) = controls.iter().find(|&&(id, _)| id == tok) {
                    return tml_start_for_marker(marker);
                }
            }
            return OutputStart::TmlFrame;
        }
        // Fallback for synthetic tokenizers where TML markers are multi-token.
        let last_marker = TML_CONTROL_MARKERS
            .iter()
            .filter_map(|&m| rendered_text.rfind(m).map(|pos| (pos, m)))
            .max_by_key(|&(pos, _)| pos)
            .map(|(_, m)| m);
        return last_marker.map_or(OutputStart::TmlFrame, tml_start_for_marker);
    }

    if let Some(r) = &fc.reasoning {
        let kind = ReasoningParserKind::try_from(r.kind).unwrap_or(ReasoningParserKind::Unspecified);
        if kind != ReasoningParserKind::Unspecified {
            let open = if r.open.is_empty() {
                "<think>"
            } else {
                r.open.as_str()
            };
            let close = if r.close.is_empty() {
                "</think>"
            } else {
                r.close.as_str()
            };

            let body_start = if fc.assistant_marker.is_empty() {
                0
            } else if let Some(pos) = rendered_text.rfind(&fc.assistant_marker) {
                pos + fc.assistant_marker.len()
            } else {
                return OutputStart::Content;
            };

            let from = fc
                .message_end_markers
                .iter()
                .filter_map(|end| {
                    if end.is_empty() {
                        None
                    } else {
                        rendered_text[body_start..]
                            .rfind(end)
                            .map(|pos| body_start + pos + end.len())
                    }
                })
                .max()
                .unwrap_or(body_start);

            let tail = &rendered_text[from..];
            if let Some(open_pos) = tail.rfind(open) {
                let closed_after = tail
                    .rfind(close)
                    .is_some_and(|close_pos| close_pos > open_pos);
                if !closed_after {
                    return OutputStart::Reasoning;
                }
            }
        }
    }

    OutputStart::Content
}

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
    Tml,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TmlBodyKind {
    Text,
    Thinking,
    Call,
    Visible,
}

fn tml_body_kind(marker: &str) -> Option<TmlBodyKind> {
    match marker {
        TML_TEXT => Some(TmlBodyKind::Text),
        TML_THINK => Some(TmlBodyKind::Thinking),
        TML_JSON_CALL => Some(TmlBodyKind::Call),
        TML_TEXT_CALL | TML_TOOL_ERROR | TML_XML | TML_IMAGE => Some(TmlBodyKind::Visible),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TmlMode {
    Frame,
    Skip,
    Unframed,
    Header { model: bool },
    Body { kind: TmlBodyKind, model: bool },
    Closed,
}

/// Retraction-free byte-level streaming parser.
#[derive(Debug, Clone)]
pub struct StreamingOutputParser {
    mode: ParserMode,
    reasoning_open: Option<String>,
    reasoning_close: Option<String>,
    reasoning_open_id: Option<u32>,
    reasoning_close_id: Option<u32>,
    reasoning_wrapping_newlines: usize,
    trim_leading_newlines: usize,
    tool_kind: Option<ToolParserKind>,
    tool_open: Option<String>,
    tool_close: Option<String>,
    // TMLv0 state
    tml_mode: TmlMode,
    tml_control_tokens: Vec<(u32, &'static str)>,
    tml_header_buf: String,
    tml_header_name: Option<String>,
    // Shared buffering & stop config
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
    /// Construct a streaming parser configured from the core's [`FrontendContract`],
    /// initial [`OutputStart`] detected from the prompt tail, and optional [`NativeTokenizer`]
    /// for single-token delimiter gating.
    pub fn from_contract(
        contract: Option<&FrontendContract>,
        verbatim: bool,
        stops: StopConfig,
        initial_start: OutputStart,
        tokenizer: Option<&NativeTokenizer>,
    ) -> Self {
        let mut reasoning_open = None;
        let mut reasoning_close = None;
        let mut reasoning_open_id = None;
        let mut reasoning_close_id = None;
        let mut reasoning_wrapping_newlines = 0usize;
        let mut tool_kind = None;
        let mut tool_open = None;
        let mut tool_close = None;
        let mut tml_control_tokens = Vec::new();

        let is_tml_start = matches!(
            initial_start,
            OutputStart::TmlFrame
                | OutputStart::TmlHeader
                | OutputStart::TmlContent
                | OutputStart::TmlReasoning
                | OutputStart::TmlTool
        );
        let use_tml = !verbatim
            && (is_tml_start || contract.is_some_and(is_tml_contract));

        if use_tml {
            if let Some(tok) = tokenizer {
                for &marker in &TML_CONTROL_MARKERS {
                    if let Some(id) = tok.single_token_id(marker) {
                        tml_control_tokens.push((id, marker));
                    }
                }
            }
            let tml_mode = match initial_start {
                OutputStart::TmlFrame => TmlMode::Frame,
                OutputStart::TmlHeader => TmlMode::Header { model: true },
                OutputStart::TmlContent | OutputStart::Content => TmlMode::Body {
                    kind: TmlBodyKind::Text,
                    model: true,
                },
                OutputStart::TmlReasoning | OutputStart::Reasoning => TmlMode::Body {
                    kind: TmlBodyKind::Thinking,
                    model: true,
                },
                OutputStart::TmlTool => TmlMode::Body {
                    kind: TmlBodyKind::Call,
                    model: true,
                },
            };
            return Self {
                mode: ParserMode::Tml,
                reasoning_open: None,
                reasoning_close: None,
                reasoning_open_id: None,
                reasoning_close_id: None,
                reasoning_wrapping_newlines: 0,
                trim_leading_newlines: 0,
                tool_kind: Some(ToolParserKind::TmlJson),
                tool_open: None,
                tool_close: None,
                tml_mode,
                tml_control_tokens,
                tml_header_buf: String::new(),
                tml_header_name: None,
                stops,
                utf8_pending: Vec::with_capacity(4),
                text_pending: String::new(),
                recent_tokens: Vec::new(),
                tool_buf: String::new(),
                total_tool_bytes: 0,
                tool_call_count: 0,
                stopped: false,
            };
        }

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
                        if let Some(tok) = tokenizer {
                            reasoning_open_id = tok.single_token_id(&open);
                            reasoning_close_id = tok.single_token_id(&close);
                        }
                        reasoning_wrapping_newlines = r.wrapping_newlines as usize;
                        reasoning_open = Some(open);
                        reasoning_close = Some(close);
                    }
                }
                if let Some(t) = &fc.tools {
                    let kind =
                        ToolParserKind::try_from(t.kind).unwrap_or(ToolParserKind::Unspecified);
                    if kind != ToolParserKind::Unspecified {
                        tool_kind = Some(kind);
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

        let (mode, trim_leading_newlines) = if verbatim {
            (ParserMode::Verbatim, 0)
        } else if initial_start == OutputStart::Reasoning && reasoning_close.is_some() {
            (ParserMode::Reasoning, reasoning_wrapping_newlines)
        } else {
            (ParserMode::Content, 0)
        };

        Self {
            mode,
            reasoning_open,
            reasoning_close,
            reasoning_open_id,
            reasoning_close_id,
            reasoning_wrapping_newlines,
            trim_leading_newlines,
            tool_kind,
            tool_open,
            tool_close,
            tml_mode: TmlMode::Frame,
            tml_control_tokens,
            tml_header_buf: String::new(),
            tml_header_name: None,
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

        // 2. TMLv0 streaming state machine.
        if self.mode == ParserMode::Tml {
            return self.push_token_tml(token_id, token_bytes, delta);
        }

        // 3. Single-token reasoning delimiter gating (so subword spellings of `</think>` or
        //    `<think>` inside code/prose never falsely toggle reasoning mode).
        if self.mode == ParserMode::Content && self.reasoning_open_id == Some(token_id) {
            self.flush_utf8_lossy_into_pending();
            self.drain_pending(&mut delta, true)?;
            if !self.stopped {
                self.mode = ParserMode::Reasoning;
                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
            }
            return Ok(delta);
        }
        if self.mode == ParserMode::Reasoning && self.reasoning_close_id == Some(token_id) {
            self.flush_utf8_lossy_into_pending();
            if self.reasoning_wrapping_newlines > 0 && self.text_pending.ends_with('\n') {
                self.text_pending.pop();
            }
            self.drain_pending(&mut delta, true)?;
            if !self.stopped {
                self.mode = ParserMode::Content;
                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
            }
            return Ok(delta);
        }

        // 4. Retraction-free incremental UTF-8 decode: buffer incomplete trailing multi-byte
        //    sequences across token boundaries without emitting U+FFFD!
        self.utf8_pending.extend_from_slice(token_bytes);
        let decoded = drain_valid_utf8_prefix(&mut self.utf8_pending);
        if decoded.is_empty() {
            return Ok(delta);
        }
        self.text_pending.push_str(&decoded);

        // 5. Process state transitions, markers, and string stops.
        self.drain_pending(&mut delta, false)?;
        Ok(delta)
    }

    /// Flush any remaining held-back `partial_marker` suffix at end-of-stream (`EOS` / `Length`).
    pub fn finish(&mut self) -> Result<ParserDelta, ForgeError> {
        let mut delta = ParserDelta::default();
        self.flush_utf8_lossy_into_pending();
        if self.mode == ParserMode::Tml {
            self.drain_tml_pending(&mut delta, true)?;
            if let TmlMode::Body {
                kind: TmlBodyKind::Call,
                model: true,
            } = self.tml_mode
            {
                if !self.tool_buf.is_empty() {
                    self.finalize_tml_tool_call(&mut delta);
                }
            }
            self.tml_header_buf.clear();
            self.tml_mode = TmlMode::Closed;
            return Ok(delta);
        }
        self.drain_pending(&mut delta, true)?;
        Ok(delta)
    }

    fn flush_utf8_lossy_into_pending(&mut self) {
        if !self.utf8_pending.is_empty() {
            let rem = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.text_pending.push_str(&rem);
        }
    }

    fn push_token_tml(
        &mut self,
        token_id: u32,
        token_bytes: &[u8],
        mut delta: ParserDelta,
    ) -> Result<ParserDelta, ForgeError> {
        if self.tml_mode == TmlMode::Closed {
            self.stopped = true;
            return Ok(delta);
        }

        // Token-ID gated control markers when single-token IDs are known from tokenizer.
        if let Some(&(_, marker)) = self
            .tml_control_tokens
            .iter()
            .find(|&&(id, _)| id == token_id)
        {
            self.flush_utf8_lossy_into_pending();
            self.drain_tml_pending(&mut delta, true)?;
            if self.stopped {
                return Ok(delta);
            }
            self.apply_tml_marker(marker, &mut delta)?;
            return Ok(delta);
        }

        self.utf8_pending.extend_from_slice(token_bytes);
        let decoded = drain_valid_utf8_prefix(&mut self.utf8_pending);
        if decoded.is_empty() {
            return Ok(delta);
        }
        self.text_pending.push_str(&decoded);
        self.drain_tml_pending(&mut delta, false)?;
        Ok(delta)
    }

    fn apply_tml_marker(
        &mut self,
        marker: &'static str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        match self.tml_mode {
            TmlMode::Closed => {
                self.stopped = true;
            }
            TmlMode::Frame | TmlMode::Skip | TmlMode::Unframed => {
                self.tml_header_name = None;
                self.tml_header_buf.clear();
                self.tml_mode = match marker {
                    TML_MODEL => TmlMode::Header { model: true },
                    TML_USER | TML_SYSTEM | TML_TOOL => TmlMode::Header { model: false },
                    TML_TURN_END => {
                        self.stopped = true;
                        delta.matched_stop = true;
                        TmlMode::Closed
                    }
                    TML_END => {
                        if self.tml_mode == TmlMode::Unframed {
                            TmlMode::Frame
                        } else {
                            self.tml_mode
                        }
                    }
                    other => match tml_body_kind(other) {
                        Some(kind) => {
                            if kind == TmlBodyKind::Call {
                                self.tool_buf.clear();
                            }
                            TmlMode::Body { kind, model: true }
                        }
                        None => TmlMode::Skip,
                    },
                };
            }
            TmlMode::Header { model } => {
                let header_name = std::mem::take(&mut self.tml_header_buf);
                self.tml_mode = match marker {
                    TML_MODEL => TmlMode::Header { model: true },
                    TML_USER | TML_SYSTEM | TML_TOOL => TmlMode::Header { model: false },
                    TML_END => {
                        self.tml_header_name = None;
                        TmlMode::Frame
                    }
                    TML_TURN_END => {
                        self.tml_header_name = None;
                        self.stopped = true;
                        delta.matched_stop = true;
                        TmlMode::Closed
                    }
                    other => match tml_body_kind(other) {
                        Some(kind) => {
                            let trimmed = header_name.trim().to_string();
                            self.tml_header_name = (!trimmed.is_empty()).then_some(trimmed);
                            if kind == TmlBodyKind::Call {
                                self.tool_buf.clear();
                            }
                            TmlMode::Body { kind, model }
                        }
                        None => TmlMode::Header { model },
                    },
                };
            }
            TmlMode::Body { kind, model } => {
                if marker == TML_END || marker == TML_TURN_END {
                    if kind == TmlBodyKind::Call && model {
                        self.finalize_tml_tool_call(delta);
                    }
                    self.tml_header_name = None;
                    if marker == TML_TURN_END {
                        self.tml_mode = TmlMode::Closed;
                        self.stopped = true;
                        delta.matched_stop = true;
                    } else {
                        self.tml_mode = TmlMode::Frame;
                    }
                } else {
                    // Per TMLv0 spec, any control token other than frame/turn end inside a body
                    // is literal text belonging to the body.
                    self.emit_tml_body_text(kind, model, marker, delta)?;
                }
            }
        }
        Ok(())
    }

    fn emit_tml_body_text(
        &mut self,
        kind: TmlBodyKind,
        model: bool,
        text: &str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        if text.is_empty() || !model {
            return Ok(());
        }
        match kind {
            TmlBodyKind::Thinking => delta.reasoning.push_str(text),
            TmlBodyKind::Text | TmlBodyKind::Visible => delta.content.push_str(text),
            TmlBodyKind::Call => self.append_tool_bytes(text)?,
        }
        Ok(())
    }

    fn emit_tml_text_for_mode(
        &mut self,
        text: &str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        if text.is_empty() {
            return Ok(());
        }
        match self.tml_mode {
            TmlMode::Closed | TmlMode::Skip => {}
            TmlMode::Frame => {
                self.tml_mode = TmlMode::Unframed;
                delta.content.push_str(text);
            }
            TmlMode::Unframed => {
                delta.content.push_str(text);
            }
            TmlMode::Header { .. } => {
                if self.tml_header_buf.len() + text.len() > MAX_TOOL_ENVELOPE_BYTES {
                    return Err(ForgeError::Frontend(format!(
                        "TML header exceeds 1 MiB limit ({MAX_TOOL_ENVELOPE_BYTES} B)"
                    )));
                }
                self.tml_header_buf.push_str(text);
            }
            TmlMode::Body { kind, model } => {
                self.emit_tml_body_text(kind, model, text, delta)?;
            }
        }
        Ok(())
    }

    fn drain_tml_pending(
        &mut self,
        delta: &mut ParserDelta,
        eof: bool,
    ) -> Result<(), ForgeError> {
        let text_fallback = self.tml_control_tokens.is_empty();
        loop {
            if self.text_pending.is_empty() || self.tml_mode == TmlMode::Closed {
                if self.tml_mode == TmlMode::Closed {
                    self.text_pending.clear();
                }
                break;
            }

            // Check string stop sequences first.
            if let Some((pos, stop_len, stop_str)) = self.find_earliest_string_stop() {
                let before = self.text_pending[..pos].to_string();
                self.text_pending.drain(..pos + stop_len);
                self.emit_tml_text_for_mode(&before, delta)?;
                self.stopped = true;
                delta.matched_stop = true;
                delta.matched_stop_text = Some(stop_str);
                return Ok(());
            }

            if text_fallback {
                let active_markers: &[&'static str] = match self.tml_mode {
                    TmlMode::Body { .. } => &[TML_END, TML_TURN_END],
                    _ => &TML_CONTROL_MARKERS,
                };
                let earliest = active_markers
                    .iter()
                    .filter_map(|&m| self.text_pending.find(m).map(|p| (p, m)))
                    .min_by_key(|&(p, _)| p);
                if let Some((pos, marker)) = earliest {
                    if pos > 0 {
                        let before: String = self.text_pending.drain(..pos).collect();
                        self.emit_tml_text_for_mode(&before, delta)?;
                    }
                    self.text_pending.drain(..marker.len());
                    self.apply_tml_marker(marker, delta)?;
                    if self.stopped {
                        return Ok(());
                    }
                    continue;
                }
                let hold = if eof {
                    0
                } else {
                    let mut h = self.longest_stop_prefix_suffix();
                    for &m in active_markers {
                        h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                    }
                    h
                };
                let emit_len = self.text_pending.len().saturating_sub(hold);
                if emit_len == 0 {
                    break;
                }
                let chunk: String = self.text_pending.drain(..emit_len).collect();
                self.emit_tml_text_for_mode(&chunk, delta)?;
                break;
            }

            // Token-ID gated mode: only hold back partial string stops.
            let hold = if eof {
                0
            } else {
                self.longest_stop_prefix_suffix()
            };
            let emit_len = self.text_pending.len().saturating_sub(hold);
            if emit_len == 0 {
                break;
            }
            let chunk: String = self.text_pending.drain(..emit_len).collect();
            self.emit_tml_text_for_mode(&chunk, delta)?;
            break;
        }
        Ok(())
    }

    fn finalize_tml_tool_call(&mut self, delta: &mut ParserDelta) {
        let raw = std::mem::take(&mut self.tool_buf);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(trimmed)
        {
            let name_opt = obj.get("name").and_then(|v| v.as_str());
            let args_opt = obj.get("args").or_else(|| obj.get("arguments"));
            if let (Some(name), Some(args_val)) = (name_opt, args_opt) {
                let header_matches = self
                    .tml_header_name
                    .as_deref()
                    .is_none_or(|h| h == name);
                if header_matches {
                    let args_str = match args_val {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    let index = self.tool_call_count;
                    self.tool_call_count += 1;
                    delta.tool_calls.push(ParsedToolCall {
                        index,
                        id: format!("call_{index}"),
                        name: name.to_string(),
                        arguments: args_str,
                    });
                    return;
                }
            }
        }
        // Per TMLv0 spec: malformed/mismatched invocations remain visible as content.
        delta.content.push_str(&raw);
    }

    fn trim_pending_leading_newlines(&mut self) {
        while self.trim_leading_newlines > 0 && !self.text_pending.is_empty() {
            if self.text_pending.starts_with('\n') {
                self.text_pending.remove(0);
                self.trim_leading_newlines -= 1;
            } else {
                self.trim_leading_newlines = 0;
            }
        }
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
                    self.trim_pending_leading_newlines();
                    if self.text_pending.is_empty() {
                        break;
                    }
                    // Check earliest reasoning_open (text-only when not single-token gated) or tool_open marker.
                    let r_pos = if self.reasoning_open_id.is_none() {
                        self.reasoning_open
                            .as_deref()
                            .and_then(|m| self.text_pending.find(m).map(|p| (p, m.len(), true)))
                    } else {
                        None
                    };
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
                            self.trim_leading_newlines = self.reasoning_wrapping_newlines;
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
                        if self.reasoning_open_id.is_none() {
                            if let Some(m) = &self.reasoning_open {
                                h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                            }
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
                    self.trim_pending_leading_newlines();
                    if self.text_pending.is_empty() {
                        break;
                    }
                    if self.reasoning_close_id.is_some() {
                        // Single-token gated: close delimiter is matched strictly on token ID
                        // in `push_token`, so literal `</think>` text remains reasoning!
                        let hold = if eof {
                            0
                        } else {
                            let wrap_hold = usize::from(
                                self.reasoning_wrapping_newlines > 0
                                    && self.text_pending.ends_with('\n'),
                            );
                            self.longest_stop_prefix_suffix().max(wrap_hold)
                        };
                        let emit_len = self.text_pending.len().saturating_sub(hold);
                        if emit_len == 0 {
                            break;
                        }
                        let chunk: String = self.text_pending.drain(..emit_len).collect();
                        delta.reasoning.push_str(&chunk);
                        break;
                    }
                    if let Some(close) = self.reasoning_close.clone() {
                        if let Some(pos) = self.text_pending.find(&close) {
                            if pos > 0 {
                                let mut before: String = self.text_pending.drain(..pos).collect();
                                if self.reasoning_wrapping_newlines > 0 && before.ends_with('\n') {
                                    before.pop();
                                }
                                delta.reasoning.push_str(&before);
                            }
                            self.text_pending.drain(..close.len());
                            self.mode = ParserMode::Content;
                            self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                            continue;
                        }
                        let hold = if eof {
                            0
                        } else {
                            let mut h = self
                                .longest_stop_prefix_suffix()
                                .max(longest_partial_marker_suffix(&self.text_pending, &close));
                            if self.reasoning_wrapping_newlines > 0 {
                                let nl_close = format!("\n{close}");
                                h = h.max(longest_partial_marker_suffix(
                                    &self.text_pending,
                                    &nl_close,
                                ));
                            }
                            h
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
                ParserMode::Tml => {
                    self.drain_tml_pending(delta, eof)?;
                    break;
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
            ParserMode::Tml => self.emit_tml_text_for_mode(text, delta)?,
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

        let parse_json = |s: &str| -> Option<(String, String)> {
            let v = serde_json::from_str::<serde_json::Value>(s).ok()?;
            let n = v
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("function")
                .to_string();
            let args = match v.get("arguments").or_else(|| v.get("args")) {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            Some((n, args))
        };

        let (name, arguments) = if self.tool_kind == Some(ToolParserKind::XmlFunctionCall) {
            parse_xml_function_call(&raw)
                .or_else(|| parse_json(&raw))
                .unwrap_or_else(|| ("function".to_string(), raw))
        } else {
            parse_json(&raw)
                .or_else(|| parse_xml_function_call(&raw))
                .unwrap_or_else(|| ("function".to_string(), raw))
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

/// Parse XML function-call tool payload format:
/// `<function=NAME><parameter=K>V</parameter>...</function>`.
fn parse_xml_function_call(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let after_open = &rest[name_end + 1..];
    let body = after_open
        .trim_end()
        .strip_suffix("</function>")
        .unwrap_or(after_open);
    let mut args = serde_json::Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(k_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..k_end].trim().to_string();
        let val_rest = &after_p[k_end + 1..];
        let Some(v_end) = val_rest.find("</parameter>") else {
            break;
        };
        let mut val_str = &val_rest[..v_end];
        if let Some(stripped) = val_str.strip_prefix('\n') {
            val_str = stripped;
        }
        if let Some(stripped) = val_str.strip_suffix('\n') {
            val_str = stripped;
        }
        let json_val = serde_json::from_str::<serde_json::Value>(val_str.trim())
            .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()));
        if !key.is_empty() {
            args.insert(key, json_val);
        }
        cursor = &val_rest[v_end + "</parameter>".len()..];
    }
    Some((name, serde_json::Value::Object(args).to_string()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use superalloy_ingot::proto::{ReasoningParser, ToolParser};

    fn tagged_xml_contract(wrapping_newlines: u32) -> FrontendContract {
        FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::XmlFunctionCall as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|im_start|>assistant\n".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
        }
    }

    fn tml_contract() -> FrontendContract {
        FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::TmlJson as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
            }),
            // Intentionally set legacy ThinkTags here to verify TmlJson alone activates TMLv0!
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "assistant".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
        }
    }

    #[test]
    fn prompt_opened_think_routes_reasoning_and_consumes_close_without_leak() {
        let fc = tagged_xml_contract(1);
        let tok = NativeTokenizer::from_byte_table(
            400,
            &[(300, b"<think>"), (301, b"</think>")],
            vec![302],
        );

        let prompt_thinking = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let toks = tok.encode(prompt_thinking);
        let start = detect_output_start(Some(&fc), prompt_thinking, &toks, &tok);
        assert_eq!(start, OutputStart::Reasoning);

        // Disabled thinking prompt ends with closed `<think>\n\n</think>\n\n` -> Content.
        let prompt_no_think =
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let toks_no = tok.encode(prompt_no_think);
        assert_eq!(
            detect_output_start(Some(&fc), prompt_no_think, &toks_no, &tok),
            OutputStart::Content
        );

        // Single-token gating: literal `</think>` spelled as byte subwords inside reasoning
        // must NOT prematurely close reasoning; only token 301 closes reasoning!
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            start,
            Some(&tok),
        );
        let mut reasoning = String::new();
        let mut content = String::new();

        for &b in b"Note: avoid literal </think> tag.\n" {
            let d = parser.push_token(u32::from(b), &[b]).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        // Emit real close token 301 (`</think>`).
        let d_close = parser.push_token(301, b"</think>").unwrap();
        reasoning.push_str(&d_close.reasoning);
        content.push_str(&d_close.content);

        for &b in b"\nThe answer is 4." {
            let d = parser.push_token(u32::from(b), &[b]).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let d_end = parser.finish().unwrap();
        reasoning.push_str(&d_end.reasoning);
        content.push_str(&d_end.content);

        assert_eq!(reasoning, "Note: avoid literal </think> tag.");
        assert_eq!(content, "The answer is 4.");
        assert!(!content.contains("</think>"));
    }

    #[test]
    fn tmlv0_parses_thinking_content_tool_and_stops_on_end_sampling() {
        let fc = tml_contract();
        let entries: Vec<(u32, &[u8])> = TML_CONTROL_MARKERS
            .iter()
            .enumerate()
            .map(|(i, m)| (300 + i as u32, m.as_bytes()))
            .collect();
        let tok = NativeTokenizer::from_byte_table(400, &entries, vec![312]);
        let id = |m: &str| tok.single_token_id(m).expect("single token");

        // Prompt ends with `<|message_model|>` -> TmlHeader.
        let prompt_toks = vec![id(TML_USER), id(TML_TEXT), b'h' as u32, id(TML_END), id(TML_MODEL)];
        let start = detect_output_start(Some(&fc), "", &prompt_toks, &tok);
        assert_eq!(start, OutputStart::TmlHeader);

        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            start,
            Some(&tok),
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        let mut matched_stop = false;

        let mut push_piece = |piece: &str, is_ctrl: bool| {
            if is_ctrl {
                let tid = id(piece);
                let d = parser.push_token(tid, piece.as_bytes()).unwrap();
                reasoning.push_str(&d.reasoning);
                content.push_str(&d.content);
                tools.extend(d.tool_calls);
                matched_stop |= d.matched_stop;
            } else {
                for &b in piece.as_bytes() {
                    let d = parser.push_token(u32::from(b), &[b]).unwrap();
                    reasoning.push_str(&d.reasoning);
                    content.push_str(&d.content);
                    tools.extend(d.tool_calls);
                    matched_stop |= d.matched_stop;
                }
            }
        };

        // Frame 1: thinking
        push_piece(TML_THINK, true);
        push_piece("Step 1: compute.", false);
        push_piece(TML_END, true);
        // Frame 2: JSON tool call
        push_piece(TML_MODEL, true);
        push_piece("lookup", false);
        push_piece(TML_JSON_CALL, true);
        push_piece(r#"{"name":"lookup","args":{"q":"rust"}}"#, false);
        push_piece(TML_END, true);
        // Frame 3: visible text
        push_piece(TML_MODEL, true);
        push_piece(TML_TEXT, true);
        push_piece("Final answer.", false);
        push_piece(TML_END, true);
        // Turn end
        push_piece(TML_TURN_END, true);

        assert!(matched_stop);
        assert!(parser.is_stopped());
        assert_eq!(reasoning, "Step 1: compute.");
        assert_eq!(content, "Final answer.");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "lookup");
        assert_eq!(tools[0].arguments, r#"{"q":"rust"}"#);
    }

    #[test]
    fn xml_function_call_parses_typed_parameters() {
        let fc = tagged_xml_contract(0);
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let stream = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let mut tools = Vec::new();
        for &b in stream.as_bytes() {
            let d = parser.push_token(u32::from(b), &[b]).unwrap();
            tools.extend(d.tool_calls);
        }
        let tail = parser.finish().unwrap();
        tools.extend(tail.tool_calls);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        let parsed: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(parsed["city"], "Paris");
        assert_eq!(parsed["days"], 3);
    }
}
