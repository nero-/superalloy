//! Digest-verified `minijinja` chat-template renderer with exact message/prompt endpoint
//! token-cut mapping (never splitting mid-BPE or mid-UTF-8).

use minijinja::{context, Environment};
use serde::{Deserialize, Serialize};
use superalloy_ingot::AuthorizedCore;
use superalloy_temper::RetentionRole;

use crate::error::ForgeError;
use crate::frontend::tokenizer::{read_verified_asset, NativeTokenizer};

const DEFAULT_CHAT_TEMPLATE: &str = r#"{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

/// Normalized chat message consumed by [`ChatTemplate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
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
        // Validate template compiles upfront at load time.
        let mut env = Environment::new();
        env.add_template("chat", &source).map_err(|e| {
            ForgeError::Frontend(format!("invalid chat template: {e}"))
        })?;
        Ok(Self { source })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        add_generation_prompt: bool,
    ) -> Result<String, ForgeError> {
        let mut env = Environment::new();
        env.add_template("chat", &self.source).map_err(|e| {
            ForgeError::Frontend(format!("chat template compile error: {e}"))
        })?;
        let tmpl = env.get_template("chat").unwrap();
        let rendered = tmpl
            .render(context!(
                messages => messages,
                tools => tools,
                add_generation_prompt => add_generation_prompt,
            ))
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
        let full_text = self.render(messages, tools, add_generation_prompt)?;
        let full_tokens = tokenizer.encode(&full_text);

        let mut cuts: Vec<MessageCut> = Vec::new();
        let mut last_cut = 0usize;

        for prefix_len in 1..=messages.len() {
            let prefix_text = self.render(&messages[..prefix_len], tools, false)?;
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
