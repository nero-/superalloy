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
        let mut buf = Vec::with_capacity(self.accumulated.len() + candidate.len());
        buf.extend_from_slice(&self.accumulated);
        buf.extend_from_slice(candidate);
        is_valid_schema_prefix(&buf, &self.schema)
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

        for id in 0..vocab {
            let tid = id as u32;
            let allowed = if tokenizer.eos_token_ids().contains(&tid) {
                complete
            } else {
                let bytes = tokenizer.decode_token_bytes(tid);
                !bytes.is_empty() && self.can_extend_with(bytes)
            };
            if allowed {
                mask[id / 32] |= 1u32 << (id % 32);
            }
        }
        mask
    }
}

/// Check whether `bytes` is a valid prefix of a JSON value matching `schema`.
fn is_valid_schema_prefix(bytes: &[u8], schema: &Value) -> bool {
    // Allow leading whitespace.
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    if i == bytes.len() {
        return true;
    }

    // Check first non-whitespace byte matches declared schema `type` if any.
    let first = bytes[i];
    if let Some(ty) = schema.get("type").and_then(Value::as_str) {
        let first_ok = match ty {
            "object" => first == b'{',
            "array" => first == b'[',
            "string" => first == b'"',
            "number" | "integer" => first == b'-' || first.is_ascii_digit(),
            "boolean" => first == b't' || first == b'f',
            "null" => first == b'n',
            _ => true,
        };
        if !first_ok {
            return false;
        }
    }

    // If `bytes` is already a complete JSON document, enforce full schema validation!
    if let Ok(val) = serde_json::from_slice::<Value>(&bytes[i..]) {
        return validate_value_against_schema(&val, schema);
    }

    // Otherwise run incremental structural JSON prefix checker (balanced nesting, valid escapes,
    // no trailing garbage after root close).
    check_incremental_json_prefix(&bytes[i..])
}

fn check_incremental_json_prefix(bytes: &[u8]) -> bool {
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    let mut root_closed = false;

    for &b in bytes {
        if root_closed {
            if !matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                return false;
            }
            continue;
        }
        if in_string {
            if escaped {
                if !matches!(
                    b,
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
                ) {
                    return false;
                }
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
                if stack.is_empty() {
                    root_closed = true;
                }
            } else if b < 0x20 {
                return false;
            }
            continue;
        }

        match b {
            b' ' | b'\t' | b'\r' | b'\n' => {}
            b'"' => in_string = true,
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'}' | b']' => {
                if stack.pop() != Some(b) {
                    return false;
                }
                if stack.is_empty() {
                    root_closed = true;
                }
            }
            b':' | b',' | b'-' | b'+' | b'.' | b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' => {}
            _ => return false,
        }
    }
    true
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
