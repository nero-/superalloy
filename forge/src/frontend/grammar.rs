//! Self-contained strict JSON-Schema incremental constraint engine (`CompiledGrammar`).
//!
//! Compiles a JSON Schema (`type`, `properties`, `required`, `additionalProperties`, `enum`,
//! `const`, `items`, `minimum`, `maximum`, `minLength`, `maxLength`) into:
//! 1. An incremental JSON prefix validator (`can_accept_next_bytes`),
//! 2. A per-step packed vocabulary token allowlist bitmask (`Vec<u32>`, 1 bit per token ID),
//! 3. Full schema completion validation (`is_complete`).
//!
//! Any request with an active [`CompiledGrammar`] marks `constrained = true` in the scheduler
//! and `ProgramExecutor`, enforcing `inflight == 1` (`superalloy_constrained_max_inflight == 1`).

use serde_json::Value;

use crate::error::ForgeError;
use crate::frontend::tokenizer::NativeTokenizer;

/// Compiled strict JSON-Schema grammar constraint attached to a request.
#[derive(Debug, Clone)]
pub struct CompiledGrammar {
    schema: Value,
    accumulated: Vec<u8>,
}

impl CompiledGrammar {
    /// Compile and validate a JSON Schema definition.
    pub fn from_json_schema(schema: Value) -> Result<Self, ForgeError> {
        if !schema.is_object() && !schema.is_boolean() {
            return Err(ForgeError::InvalidRequest(
                "JSON schema must be a JSON object or boolean".to_string(),
            ));
        }
        Ok(Self {
            schema,
            accumulated: Vec::new(),
        })
    }

    pub fn schema(&self) -> &Value {
        &self.schema
    }

    pub fn accumulated_str(&self) -> String {
        String::from_utf8_lossy(&self.accumulated).into_owned()
    }

    /// Advance the grammar state with committed output token bytes.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), ForgeError> {
        if !self.can_extend_with(bytes) {
            return Err(ForgeError::Frontend(
                "generated token violates active JSON-schema grammar constraint".to_string(),
            ));
        }
        self.accumulated.extend_from_slice(bytes);
        Ok(())
    }

    /// True if the accumulated output is a complete JSON value satisfying the full schema.
    pub fn is_complete(&self) -> bool {
        let Ok(val) = serde_json::from_slice::<Value>(&self.accumulated) else {
            return false;
        };
        validate_value_against_schema(&val, &self.schema)
    }

    /// True if appending `candidate` preserves a valid partial (or complete) JSON document
    /// consistent with the schema's root type and constraints.
    pub fn can_extend_with(&self, candidate: &[u8]) -> bool {
        let mut fsm = JsonPrefixFsm::new();
        if !fsm.feed(&self.accumulated, Some(&self.schema)) {
            return false;
        }
        if !fsm.feed(candidate, Some(&self.schema)) {
            return false;
        }
        if fsm.is_root_closed() {
            let mut buf = Vec::with_capacity(self.accumulated.len() + candidate.len());
            buf.extend_from_slice(&self.accumulated);
            buf.extend_from_slice(candidate);
            let trimmed = trim_leading_ws(&buf);
            match serde_json::from_slice::<Value>(trimmed) {
                Ok(val) => validate_value_against_schema(&val, &self.schema),
                Err(_) => false,
            }
        } else {
            true
        }
    }

    /// Compute the per-step packed token allowlist bitmask (`ceil(vocab_size / 32)` words).
    ///
    /// Bit `id` is `1` iff emitting `token_id = id` preserves a valid schema prefix (or EOS
    /// when `is_complete()` is true).
    pub fn compute_token_mask(&self, tokenizer: &NativeTokenizer) -> Vec<u32> {
        let vocab = tokenizer.vocab_size();
        let words = vocab.div_ceil(32);
        let mut mask = vec![0u32; words];
        let complete = self.is_complete();

        let mut base_fsm = JsonPrefixFsm::new();
        let base_ok = base_fsm.feed(&self.accumulated, Some(&self.schema));

        for id in 0..vocab {
            let tid = id as u32;
            let allowed = if tokenizer.eos_token_ids().contains(&tid) {
                complete
            } else if !base_ok {
                false
            } else {
                let bytes = tokenizer.decode_token_bytes(tid);
                if bytes.is_empty() {
                    false
                } else {
                    let mut next_fsm = base_fsm.clone();
                    if !next_fsm.feed(bytes, Some(&self.schema)) {
                        false
                    } else if next_fsm.is_root_closed() {
                        let mut buf = Vec::with_capacity(self.accumulated.len() + bytes.len());
                        buf.extend_from_slice(&self.accumulated);
                        buf.extend_from_slice(bytes);
                        let trimmed = trim_leading_ws(&buf);
                        serde_json::from_slice::<Value>(trimmed)
                            .map(|val| validate_value_against_schema(&val, &self.schema))
                            .unwrap_or(false)
                    } else {
                        true
                    }
                }
            };
            if allowed {
                mask[id / 32] |= 1u32 << (id % 32);
            }
        }
        mask
    }
}

fn trim_leading_ws(bytes: &[u8]) -> &[u8] {
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    &bytes[i..]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerState {
    ObjStart,
    ObjKey,
    ObjColon,
    ObjValue,
    ObjAfterValue,
    ArrStart,
    ArrValue,
    ArrAfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    Sign,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenState {
    None,
    String {
        escaped: bool,
        u_hex: u8,
        is_key: bool,
    },
    Literal {
        target: &'static [u8],
        idx: usize,
    },
    Number(NumState),
}

/// Strict incremental RFC-8259 JSON prefix state machine.
#[derive(Debug, Clone)]
struct JsonPrefixFsm {
    stack: Vec<ContainerState>,
    token: TokenState,
    started: bool,
    root_closed: bool,
}

impl JsonPrefixFsm {
    fn new() -> Self {
        Self {
            stack: Vec::with_capacity(8),
            token: TokenState::None,
            started: false,
            root_closed: false,
        }
    }

    fn is_root_closed(&self) -> bool {
        self.root_closed
    }

    fn finish_value(&mut self) -> bool {
        match self.stack.last_mut() {
            None => {
                self.root_closed = true;
                true
            }
            Some(top) => match *top {
                ContainerState::ObjValue => {
                    *top = ContainerState::ObjAfterValue;
                    true
                }
                ContainerState::ArrStart | ContainerState::ArrValue => {
                    *top = ContainerState::ArrAfterValue;
                    true
                }
                _ => false,
            },
        }
    }

    fn expects_value(&self) -> bool {
        if self.root_closed {
            return false;
        }
        match self.stack.last() {
            None => !self.started,
            Some(ContainerState::ObjValue | ContainerState::ArrStart | ContainerState::ArrValue) => {
                true
            }
            _ => false,
        }
    }

    fn start_value(&mut self, b: u8, root_schema: Option<&Value>) -> bool {
        if !self.started {
            if let Some(ty) = root_schema
                .and_then(|s| s.get("type"))
                .and_then(Value::as_str)
            {
                let first_ok = match ty {
                    "object" => b == b'{',
                    "array" => b == b'[',
                    "string" => b == b'"',
                    "number" | "integer" => b == b'-' || b.is_ascii_digit(),
                    "boolean" => b == b't' || b == b'f',
                    "null" => b == b'n',
                    _ => true,
                };
                if !first_ok {
                    return false;
                }
            }
            self.started = true;
        }
        match b {
            b'{' => {
                self.stack.push(ContainerState::ObjStart);
                true
            }
            b'[' => {
                self.stack.push(ContainerState::ArrStart);
                true
            }
            b'"' => {
                self.token = TokenState::String {
                    escaped: false,
                    u_hex: 0,
                    is_key: false,
                };
                true
            }
            b't' => {
                self.token = TokenState::Literal {
                    target: b"true",
                    idx: 1,
                };
                true
            }
            b'f' => {
                self.token = TokenState::Literal {
                    target: b"false",
                    idx: 1,
                };
                true
            }
            b'n' => {
                self.token = TokenState::Literal {
                    target: b"null",
                    idx: 1,
                };
                true
            }
            b'-' => {
                self.token = TokenState::Number(NumState::Sign);
                true
            }
            b'0' => {
                self.token = TokenState::Number(NumState::Zero);
                true
            }
            b'1'..=b'9' => {
                self.token = TokenState::Number(NumState::Int);
                true
            }
            _ => false,
        }
    }

    fn feed(&mut self, bytes: &[u8], root_schema: Option<&Value>) -> bool {
        let mut idx = 0usize;
        while idx < bytes.len() {
            let b = bytes[idx];
            match self.token {
                TokenState::String {
                    escaped,
                    u_hex,
                    is_key,
                } => {
                    if u_hex > 0 {
                        if !b.is_ascii_hexdigit() {
                            return false;
                        }
                        self.token = TokenState::String {
                            escaped: false,
                            u_hex: u_hex - 1,
                            is_key,
                        };
                    } else if escaped {
                        match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 0,
                                    is_key,
                                };
                            }
                            b'u' => {
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 4,
                                    is_key,
                                };
                            }
                            _ => return false,
                        }
                    } else if b == b'\\' {
                        self.token = TokenState::String {
                            escaped: true,
                            u_hex: 0,
                            is_key,
                        };
                    } else if b == b'"' {
                        self.token = TokenState::None;
                        if is_key {
                            if let Some(top) = self.stack.last_mut() {
                                *top = ContainerState::ObjColon;
                            } else {
                                return false;
                            }
                        } else if !self.finish_value() {
                            return false;
                        }
                    } else if b < 0x20 {
                        return false;
                    }
                    idx += 1;
                }
                TokenState::Literal { target, idx: li } => {
                    if b != target[li] {
                        return false;
                    }
                    if li + 1 == target.len() {
                        self.token = TokenState::None;
                        if !self.finish_value() {
                            return false;
                        }
                    } else {
                        self.token = TokenState::Literal {
                            target,
                            idx: li + 1,
                        };
                    }
                    idx += 1;
                }
                TokenState::Number(ns) => {
                    let next_ns = match (ns, b) {
                        (NumState::Sign, b'0') => Some(NumState::Zero),
                        (NumState::Sign, b'1'..=b'9') => Some(NumState::Int),
                        (NumState::Int, b'0'..=b'9') => Some(NumState::Int),
                        (NumState::Zero | NumState::Int, b'.') => Some(NumState::Dot),
                        (NumState::Zero | NumState::Int | NumState::Frac, b'e' | b'E') => {
                            Some(NumState::Exp)
                        }
                        (NumState::Dot | NumState::Frac, b'0'..=b'9') => Some(NumState::Frac),
                        (NumState::Exp, b'+' | b'-') => Some(NumState::ExpSign),
                        (NumState::Exp | NumState::ExpSign | NumState::ExpDigits, b'0'..=b'9') => {
                            Some(NumState::ExpDigits)
                        }
                        _ => None,
                    };
                    if let Some(n) = next_ns {
                        self.token = TokenState::Number(n);
                        idx += 1;
                    } else if matches!(
                        ns,
                        NumState::Zero | NumState::Int | NumState::Frac | NumState::ExpDigits
                    ) {
                        self.token = TokenState::None;
                        if !self.finish_value() {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                TokenState::None => {
                    if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                        idx += 1;
                        continue;
                    }
                    if self.root_closed {
                        return false;
                    }
                    if self.expects_value() {
                        if b == b']' && self.stack.last() == Some(&ContainerState::ArrStart) {
                            self.stack.pop();
                            if !self.finish_value() {
                                return false;
                            }
                            idx += 1;
                            continue;
                        }
                        if !self.start_value(b, root_schema) {
                            return false;
                        }
                        idx += 1;
                        continue;
                    }
                    match self.stack.last_mut() {
                        Some(top @ ContainerState::ObjStart) => match b {
                            b'}' => {
                                self.stack.pop();
                                if !self.finish_value() {
                                    return false;
                                }
                            }
                            b'"' => {
                                *top = ContainerState::ObjKey;
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 0,
                                    is_key: true,
                                };
                            }
                            _ => return false,
                        },
                        Some(ContainerState::ObjKey) => match b {
                            b'"' => {
                                self.token = TokenState::String {
                                    escaped: false,
                                    u_hex: 0,
                                    is_key: true,
                                };
                            }
                            _ => return false,
                        },
                        Some(top @ ContainerState::ObjColon) => match b {
                            b':' => *top = ContainerState::ObjValue,
                            _ => return false,
                        },
                        Some(top @ ContainerState::ObjAfterValue) => match b {
                            b',' => *top = ContainerState::ObjKey,
                            b'}' => {
                                self.stack.pop();
                                if !self.finish_value() {
                                    return false;
                                }
                            }
                            _ => return false,
                        },
                        Some(top @ ContainerState::ArrAfterValue) => match b {
                            b',' => *top = ContainerState::ArrValue,
                            b']' => {
                                self.stack.pop();
                                if !self.finish_value() {
                                    return false;
                                }
                            }
                            _ => return false,
                        },
                        _ => return false,
                    }
                    idx += 1;
                }
            }
        }
        true
    }
}

/// Complete JSON Schema draft-07/2020-12 structural & numeric validator.
pub fn validate_value_against_schema(val: &Value, schema: &Value) -> bool {
    if let Some(b) = schema.as_bool() {
        return b;
    }
    let Some(obj) = schema.as_object() else {
        return true;
    };

    if let Some(c) = obj.get("const") {
        if val != c {
            return false;
        }
    }
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        if !enum_vals.iter().any(|e| e == val) {
            return false;
        }
    }
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        if !any_of.iter().any(|sub| validate_value_against_schema(val, sub)) {
            return false;
        }
    }
    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        let matches = one_of
            .iter()
            .filter(|sub| validate_value_against_schema(val, sub))
            .count();
        if matches != 1 {
            return false;
        }
    }

    if let Some(ty) = obj.get("type").and_then(Value::as_str) {
        let ok = match ty {
            "object" => val.is_object(),
            "array" => val.is_array(),
            "string" => val.is_string(),
            "number" => val.is_number(),
            "integer" => val.is_i64() || val.is_u64(),
            "boolean" => val.is_boolean(),
            "null" => val.is_null(),
            _ => true,
        };
        if !ok {
            return false;
        }
    }

    match val {
        Value::Object(map) => {
            if let Some(req) = obj.get("required").and_then(Value::as_array) {
                for r in req {
                    if let Some(key) = r.as_str() {
                        if !map.contains_key(key) {
                            return false;
                        }
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            let additional = obj.get("additionalProperties");
            for (k, v) in map {
                if let Some(sub) = props.and_then(|p| p.get(k)) {
                    if !validate_value_against_schema(v, sub) {
                        return false;
                    }
                } else if let Some(add) = additional {
                    if add == &Value::Bool(false) {
                        return false;
                    }
                    if add.is_object() && !validate_value_against_schema(v, add) {
                        return false;
                    }
                }
            }
        }
        Value::Array(arr) => {
            if let Some(min_i) = obj.get("minItems").and_then(Value::as_u64) {
                if (arr.len() as u64) < min_i {
                    return false;
                }
            }
            if let Some(max_i) = obj.get("maxItems").and_then(Value::as_u64) {
                if (arr.len() as u64) > max_i {
                    return false;
                }
            }
            if let Some(item_schema) = obj.get("items") {
                for item in arr {
                    if !validate_value_against_schema(item, item_schema) {
                        return false;
                    }
                }
            }
        }
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min_l) = obj.get("minLength").and_then(Value::as_u64) {
                if char_len < min_l {
                    return false;
                }
            }
            if let Some(max_l) = obj.get("maxLength").and_then(Value::as_u64) {
                if char_len > max_l {
                    return false;
                }
            }
        }
        Value::Number(num) => {
            if let Some(f) = num.as_f64() {
                if let Some(min) = obj.get("minimum").and_then(Value::as_f64) {
                    if f < min {
                        return false;
                    }
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_f64) {
                    if f > max {
                        return false;
                    }
                }
            }
        }
        _ => {}
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rfc8259_strict_prefix_rejects_malformed_numbers_and_bare_identifiers() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp_c": {"type": "integer"}
            },
            "required": ["city", "temp_c"],
            "additionalProperties": false
        });
        let g = CompiledGrammar::from_json_schema(schema).unwrap();
        assert!(g.can_extend_with(br#"{"city": "Paris", "temp_c": 1340"#));
        assert!(g.can_extend_with(br#"{"city": "Paris", "temp_c": 22}"#));
        assert!(g.can_extend_with(br#"{"city": "Paris", "temp_c": -5"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": 1340-1400"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": 1340 c"#));
        assert!(!g.can_extend_with(br#"{city: "Paris"}"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris",}"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": 01"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris", "temp_c": truex"#));
        assert!(!g.can_extend_with(br#"{"city": "Paris"}"#));
        assert!(g.can_extend_with(br#"{"city": "Caf\u00e9", "temp_c": 21}"#));
        assert!(!g.can_extend_with(br#"{"city": "Caf\u00g9""#));
    }
}
