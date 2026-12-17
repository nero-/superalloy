//! Digest-verified `minijinja` chat-template renderer with exact message/prompt endpoint
//! token-cut mapping (never splitting mid-BPE or mid-UTF-8).

use std::collections::BTreeMap;

use minijinja::value::{from_args, Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State, Value};
use serde::{Deserialize, Serialize};
use superalloy_ingot::AuthorizedCore;
use superalloy_temper::RetentionRole;

use crate::error::ForgeError;
use crate::frontend::tokenizer::{read_verified_asset, NativeTokenizer};

const DEFAULT_CHAT_TEMPLATE: &str = r#"{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

fn pycompat_unknown_method(
    _state: &State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        return match method {
            "startswith" => {
                let (prefix,): (Value,) = from_args(args)?;
                if let Some(p) = prefix.as_str() {
                    Ok(Value::from(s.starts_with(p)))
                } else if prefix.kind() == ValueKind::Seq {
                    let mut matched = false;
                    for item in prefix.try_iter()? {
                        if let Some(p) = item.as_str() {
                            if s.starts_with(p) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    Ok(Value::from(matched))
                } else {
                    Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "startswith() argument must be str or sequence of str",
                    ))
                }
            }
            "endswith" => {
                let (suffix,): (Value,) = from_args(args)?;
                if let Some(p) = suffix.as_str() {
                    Ok(Value::from(s.ends_with(p)))
                } else if suffix.kind() == ValueKind::Seq {
                    let mut matched = false;
                    for item in suffix.try_iter()? {
                        if let Some(p) = item.as_str() {
                            if s.ends_with(p) {
                                matched = true;
                                break;
                            }
                        }
                    }
                    Ok(Value::from(matched))
                } else {
                    Err(Error::new(
                        ErrorKind::InvalidOperation,
                        "endswith() argument must be str or sequence of str",
                    ))
                }
            }
            "strip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                let out = match chars {
                    Some(c) => s.trim_matches(|ch| c.contains(ch)),
                    None => s.trim(),
                };
                Ok(Value::from(out))
            }
            "lstrip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                let out = match chars {
                    Some(c) => s.trim_start_matches(|ch| c.contains(ch)),
                    None => s.trim_start(),
                };
                Ok(Value::from(out))
            }
            "rstrip" => {
                let (chars,): (Option<&str>,) = from_args(args)?;
                let out = match chars {
                    Some(c) => s.trim_end_matches(|ch| c.contains(ch)),
                    None => s.trim_end(),
                };
                Ok(Value::from(out))
            }
            "split" => {
                let (sep, maxsplit): (Option<&str>, Option<isize>) = from_args(args)?;
                let parts: Vec<Value> = match (sep, maxsplit) {
                    (None, None) | (None, Some(-1)) => {
                        s.split_whitespace().map(Value::from).collect()
                    }
                    (None, Some(n)) if n >= 0 => {
                        let mut res = Vec::new();
                        let mut rest = s.trim_start();
                        for _ in 0..n {
                            if let Some(idx) = rest.find(char::is_whitespace) {
                                res.push(Value::from(&rest[..idx]));
                                rest = rest[idx..].trim_start();
                            } else {
                                break;
                            }
                        }
                        if !rest.is_empty() {
                            res.push(Value::from(rest));
                        }
                        res
                    }
                    (Some(sep), None) | (Some(sep), Some(-1)) => {
                        s.split(sep).map(Value::from).collect()
                    }
                    (Some(sep), Some(n)) if n >= 0 => {
                        s.splitn((n as usize) + 1, sep).map(Value::from).collect()
                    }
                    _ => s.split_whitespace().map(Value::from).collect(),
                };
                Ok(Value::from(parts))
            }
            "rsplit" => {
                let (sep, maxsplit): (Option<&str>, Option<isize>) = from_args(args)?;
                let mut parts: Vec<Value> = match (sep, maxsplit) {
                    (None, None) | (None, Some(-1)) => {
                        s.split_whitespace().map(Value::from).collect()
                    }
                    (Some(sep), None) | (Some(sep), Some(-1)) => {
                        s.split(sep).map(Value::from).collect()
                    }
                    (Some(sep), Some(n)) if n >= 0 => {
                        let mut v: Vec<Value> =
                            s.rsplitn((n as usize) + 1, sep).map(Value::from).collect();
                        v.reverse();
                        v
                    }
                    _ => s.split_whitespace().map(Value::from).collect(),
                };
                if sep.is_none() {
                    if let Some(n) = maxsplit {
                        if n >= 0 && parts.len() > (n as usize) + 1 {
                            let head_count = parts.len() - (n as usize);
                            let head: String = parts[..head_count]
                                .iter()
                                .filter_map(|v| v.as_str())
                                .collect::<Vec<_>>()
                                .join(" ");
                            let mut combined = vec![Value::from(head)];
                            combined.extend(parts.drain(head_count..));
                            parts = combined;
                        }
                    }
                }
                Ok(Value::from(parts))
            }
            "replace" => {
                let (old, new, count): (&str, &str, Option<usize>) = from_args(args)?;
                let out = match count {
                    Some(n) => s.replacen(old, new, n),
                    None => s.replace(old, new),
                };
                Ok(Value::from(out))
            }
            "lower" => {
                let (): () = from_args(args)?;
                Ok(Value::from(s.to_lowercase()))
            }
            "upper" => {
                let (): () = from_args(args)?;
                Ok(Value::from(s.to_uppercase()))
            }
            "title" => {
                let (): () = from_args(args)?;
                let mut out = String::with_capacity(s.len());
                let mut cap = true;
                for ch in s.chars() {
                    if ch.is_alphabetic() {
                        if cap {
                            for u in ch.to_uppercase() {
                                out.push(u);
                            }
                            cap = false;
                        } else {
                            for l in ch.to_lowercase() {
                                out.push(l);
                            }
                        }
                    } else {
                        out.push(ch);
                        cap = true;
                    }
                }
                Ok(Value::from(out))
            }
            "find" => {
                let (sub,): (&str,) = from_args(args)?;
                let pos = s.find(sub).map(|i| i as isize).unwrap_or(-1);
                Ok(Value::from(pos))
            }
            "count" => {
                let (sub,): (&str,) = from_args(args)?;
                Ok(Value::from(s.matches(sub).count()))
            }
            "join" => {
                let (iter,): (Value,) = from_args(args)?;
                let mut parts = Vec::new();
                for item in iter.try_iter()? {
                    parts.push(item.to_string());
                }
                Ok(Value::from(parts.join(s)))
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        };
    }

    if value.kind() == ValueKind::Map {
        return match method {
            "get" => {
                let (key, default): (Value, Option<Value>) = from_args(args)?;
                match value.get_item(&key) {
                    Ok(v) if !v.is_undefined() => Ok(v),
                    _ => Ok(default.unwrap_or(Value::from(()))),
                }
            }
            "keys" => {
                let (): () = from_args(args)?;
                let keys: Vec<Value> = value.try_iter()?.collect();
                Ok(Value::from(keys))
            }
            "values" => {
                let (): () = from_args(args)?;
                let mut vals = Vec::new();
                for k in value.try_iter()? {
                    vals.push(value.get_item(&k)?);
                }
                Ok(Value::from(vals))
            }
            "items" => {
                let (): () = from_args(args)?;
                let mut pairs = Vec::new();
                for k in value.try_iter()? {
                    let v = value.get_item(&k)?;
                    pairs.push(Value::from(vec![k, v]));
                }
                Ok(Value::from(pairs))
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        };
    }

    Err(Error::from(ErrorKind::UnknownMethod))
}

/// Strip HuggingFace Transformers training-mask tags (`{% generation %}` / `{% endgeneration %}`,
/// with optional `-` whitespace-control markers) which are no-ops during inference rendering.
fn strip_hf_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open_idx) = rest.find("{%") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 2..];
        if let Some(close_rel) = after_open.find("%}") {
            let inner = after_open[..close_rel]
                .trim_matches(|c: char| c.is_whitespace() || c == '-');
            if inner == "generation" || inner == "endgeneration" {
                rest = &after_open[close_rel + 2..];
                continue;
            }
            out.push_str("{%");
            out.push_str(&after_open[..close_rel + 2]);
            rest = &after_open[close_rel + 2..];
        } else {
            out.push_str(&rest[open_idx..]);
            rest = "";
        }
    }
    out.push_str(rest);
    out
}

fn build_jinja_env() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(pycompat_unknown_method);
    env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |_fmt: String| -> String {
        "2026-12-16".to_string()
    });
    env.add_filter("tojson", |v: Value, kwargs: Kwargs| -> Result<String, Error> {
        let indent: Option<usize> = kwargs.get("indent")?;
        let _sort_keys: Option<bool> = kwargs.get("sort_keys")?;
        let _separators: Option<Value> = kwargs.get("separators")?;
        let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
        kwargs.assert_all_used()?;
        let jv: serde_json::Value = serde_json::to_value(&v).map_err(|e| {
            Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}"))
        })?;
        match indent {
            Some(n) if n > 0 => serde_json::to_string_pretty(&jv),
            _ => serde_json::to_string(&jv),
        }
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}")))
    });
    env.add_filter("dictsort", |v: Value, kwargs: Kwargs| -> Result<Value, Error> {
        let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
        let by: String = kwargs
            .get::<Option<String>>("by")?
            .unwrap_or_else(|| "key".to_string());
        let reverse: bool = kwargs.get::<Option<bool>>("reverse")?.unwrap_or(false);
        kwargs.assert_all_used()?;
        if v.kind() != ValueKind::Map {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "dictsort expects a mapping",
            ));
        }
        let mut pairs: Vec<(Value, Value)> = Vec::new();
        for k in v.try_iter()? {
            let val = v.get_item(&k)?;
            pairs.push((k, val));
        }
        pairs.sort_by(|a, b| {
            let (lhs, rhs) = if by == "value" {
                (a.1.to_string(), b.1.to_string())
            } else {
                (a.0.to_string(), b.0.to_string())
            };
            let ord = if case_sensitive {
                lhs.cmp(&rhs)
            } else {
                lhs.to_lowercase().cmp(&rhs.to_lowercase())
            };
            if reverse { ord.reverse() } else { ord }
        });
        let out: Vec<Value> = pairs.into_iter().map(|(k, val)| Value::from(vec![k, val])).collect();
        Ok(Value::from(out))
    });
    env
}

/// Normalized chat message consumed by [`ChatTemplate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, alias = "reasoning", skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
}

/// Exact token cut marking a completed message or prompt endpoint for prefix checkpoint retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MessageCut {
    pub token_offset: usize,
    pub role: RetentionRole,
}

/// Rendered prompt string, exact token sequence, and exact checkpoint endpoint cuts.
#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub text: String,
    pub tokens: Vec<u32>,
    pub message_cuts: Vec<MessageCut>,
}

/// Verified chat-template renderer backed by `minijinja`.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
}

impl ChatTemplate {
    /// Load and SHA-256 verify `chat_template.jinja` from an [`AuthorizedCore`], falling back
    /// to the default ChatML template if no template asset is shipped.
    pub fn from_authorized_core(authorized: &AuthorizedCore) -> Result<Self, ForgeError> {
        let asset = authorized.core_body().assets.iter().find(|a| {
            a.name == "chat_template.jinja" || a.name.ends_with("/chat_template.jinja")
        });
        if let Some(a) = asset {
            let bytes = read_verified_asset(authorized, a)?;
            let src = String::from_utf8(bytes).map_err(|e| {
                ForgeError::Frontend(format!("chat_template.jinja is not valid UTF-8: {e}"))
            })?;
            return Self::new(src);
        }
        Self::new(DEFAULT_CHAT_TEMPLATE.to_string())
    }

    pub fn new(source: String) -> Result<Self, ForgeError> {
        let normalized = strip_hf_generation_tags(&source);
        // Validate template compiles upfront at load time.
        let mut env = build_jinja_env();
        env.add_template("chat", &normalized).map_err(|e| {
            ForgeError::Frontend(format!("invalid chat template: {e}"))
        })?;
        Ok(Self { source: normalized })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
    ) -> Result<String, ForgeError> {
        self.render_with_kwargs(messages, tools, add_generation_prompt, None)
    }

    pub fn render_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        extra_kwargs: Option<&BTreeMap<String, serde_json::Value>>,
    ) -> Result<String, ForgeError> {
        let mut env = build_jinja_env();
        env.add_template("chat", &self.source).map_err(|e| {
            ForgeError::Frontend(format!("chat template compile error: {e}"))
        })?;
        let tmpl = env.get_template("chat").unwrap();
        let mut ctx_map: BTreeMap<String, Value> = BTreeMap::new();
        if let Some(kwargs) = extra_kwargs {
            for (k, v) in kwargs {
                ctx_map.insert(k.clone(), Value::from_serialize(v));
            }
        }
        ctx_map.insert("messages".to_string(), Value::from_serialize(messages));
        if tools.is_some() || !ctx_map.contains_key("tools") {
            ctx_map.insert("tools".to_string(), Value::from_serialize(tools));
        }
        ctx_map.insert(
            "add_generation_prompt".to_string(),
            Value::from(add_generation_prompt),
        );
        let rendered = tmpl
            .render(Value::from_iter(ctx_map))
            .map_err(|e| ForgeError::Frontend(format!("chat template render error: {e}")))?;
        Ok(rendered)
    }

    /// Render messages and compute exact message/prompt endpoint token cuts without partial-BPE
    /// splits (`scheduling-runtime-design.md`).
    pub fn render_with_cuts(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        tokenizer: &NativeTokenizer,
    ) -> Result<RenderedPrompt, ForgeError> {
        self.render_with_cuts_and_kwargs(messages, tools, add_generation_prompt, None, tokenizer)
    }

    /// Render messages with extra template keyword arguments (`enable_thinking`, `reasoning_effort`,
    /// `preserve_thinking`, `chat_template_kwargs`, etc.) and compute exact token cuts.
    pub fn render_with_cuts_and_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
        extra_kwargs: Option<&BTreeMap<String, serde_json::Value>>,
        tokenizer: &NativeTokenizer,
    ) -> Result<RenderedPrompt, ForgeError> {
        let full_text =
            self.render_with_kwargs(messages, tools, add_generation_prompt, extra_kwargs)?;
        let full_tokens = tokenizer.encode(&full_text);

        let mut cuts: Vec<MessageCut> = Vec::new();
        let mut last_cut = 0usize;

        for prefix_len in 1..=messages.len() {
            let prefix_text =
                self.render_with_kwargs(&messages[..prefix_len], tools, false, extra_kwargs)?;
            if full_text.starts_with(&prefix_text) {
                let prefix_toks = tokenizer.encode(&prefix_text);
                // Confirm exact token-prefix alignment (no BPE merge across boundary).
                if prefix_toks.len() <= full_tokens.len()
                    && full_tokens[..prefix_toks.len()] == prefix_toks[..]
                    && prefix_toks.len() > last_cut
                {
                    let role = if prefix_len == messages.len() {
                        RetentionRole::Anchor
                    } else {
                        RetentionRole::Message
                    };
                    cuts.push(MessageCut {
                        token_offset: prefix_toks.len(),
                        role,
                    });
                    last_cut = prefix_toks.len();
                }
            }
        }

        if full_tokens.len() > last_cut {
            cuts.push(MessageCut {
                token_offset: full_tokens.len(),
                role: RetentionRole::Endpoint,
            });
        }

        Ok(RenderedPrompt {
            text: full_text,
            tokens: full_tokens,
            message_cuts: cuts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_chat_template_pycompat_methods() {
        let chatml_template = r#"{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + message.content.strip() + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {%- set content = message.content %}
        {%- if '</think>' in content %}
            {%- set reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
            {%- set answer = content.split('</think>')[-1].lstrip('\n') %}
            {{- '<|im_start|>assistant\n<think>\n' + reasoning.strip('\n') + '\n</think>\n\n' + answer + '<|im_end|>\n' }}
        {%- else %}
            {{- '<|im_start|>assistant\n' + content + '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

        let tmpl = ChatTemplate::new(chatml_template.to_string()).expect("compile hf template");
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "  Explain 2+2  ".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "<think>\n2+2 is 4\n</think>\n\nIt equals 4.".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "And 3+3?".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let rendered = tmpl.render(&msgs, None, true).expect("render hf template");
        assert!(rendered.contains("<|im_start|>user\nExplain 2+2<|im_end|>\n"));
        assert!(rendered.contains("<think>\n2+2 is 4\n</think>\n\nIt equals 4.<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn hf_chat_template_tojson_kwargs_dictsort_and_generation_tags() {
        let tmpl_src = r#"{%- if tools -%}
TOOLS={{ tools | tojson(sort_keys=true, separators=(",", ":")) }}
{%- endif -%}
{%- for m in messages -%}
{%- generation -%}{{ m.role }}:{{ m.content }}{%- if m.tool_calls -%}[{%- for tc in m.tool_calls -%}{% for k, v in tc.function.arguments | dictsort(case_sensitive=true) %}{{ k }}={{ v | tojson(separators=(",", ":")) }};{% endfor %}{%- endfor -%}]{%- endif -%}{%- endgeneration -%}
{%- endfor -%}"#;
        let tmpl = ChatTemplate::new(tmpl_src.to_string()).expect("compile template");
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }]);
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "weather?".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(serde_json::json!([{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"unit": "c", "city": "Paris"}}
                }])),
            },
        ];
        let out = tmpl.render(&msgs, Some(&tools), true).expect("render with tools");
        assert!(out.contains(r#"TOOLS=[{"function":{"name":"get_weather","parameters":{"type":"object"}},"type":"function"}]"#));
        assert!(out.contains(r#"assistant:[city="Paris";unit="c";]"#));
    }

    #[test]
    fn template_forwards_reasoning_content_and_thinking_kwargs() {
        let tmpl_src = r#"{%- for m in messages -%}
<|im_start|>{{ m.role }}
{%- if m.role == "assistant" and m.reasoning_content -%}
<think>{{ m.reasoning_content }}</think>{%- endif -%}
{{ m.content }}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{% if enable_thinking is defined and not enable_thinking %}<think></think>{% else %}<think>{% endif -%}
{%- if reasoning_effort is defined %}[effort={{ reasoning_effort }}]{% endif -%}
{%- endif -%}"#;
        let tmpl = ChatTemplate::new(tmpl_src.to_string()).expect("compile template");
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
                reasoning_content: Some("greet user".into()),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Next?".into(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let mut kwargs = BTreeMap::new();
        kwargs.insert("enable_thinking".to_string(), serde_json::json!(true));
        kwargs.insert("reasoning_effort".to_string(), serde_json::json!("high"));
        let out = tmpl
            .render_with_kwargs(&msgs, None, true, Some(&kwargs))
            .expect("render with kwargs");
        assert!(out.contains("<think>greet user</think>Hello!"));
        assert!(out.ends_with("<|im_start|>assistant\n<think>[effort=high]"));
    }
}
