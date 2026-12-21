use axum::http::{HeaderMap, header::AUTHORIZATION};
use serde_json::Value;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokenizers::Tokenizer;

pub const WINDOW: &str = "x-model-context-window";

/// Check the entire store even after finding a match. Malformed records make
/// the store unavailable, independently of which client is connecting.
pub fn authorize(store: &[u8], headers: &HeaderMap) -> Result<(), u16> {
    let mut auth = headers.get_all(AUTHORIZATION).iter();
    let value = auth.next().and_then(|v| v.to_str().ok()).ok_or(401u16)?;
    let parts: Vec<_> = value.split_ascii_whitespace().collect();
    if auth.next().is_some()
        || parts.len() != 2
        || !parts[0].eq_ignore_ascii_case("bearer")
        || parts[1].len() > 256
    {
        return Err(401);
    }
    let data: Value = serde_json::from_slice(store).map_err(|_| 503u16)?;
    if data["version"] != 1 {
        return Err(503);
    }
    let hash = format!("{:x}", Sha256::digest(parts[1].as_bytes()));
    let mut accepted = false;
    for record in data["records"].as_object().ok_or(503u16)?.values() {
        let text = record["sha256"].as_str().ok_or(503u16)?;
        if text.len() != 64
            || !text
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            return Err(503);
        }
        let active = record["active"].as_bool().ok_or(503u16)?;
        accepted |= bool::from(hash.as_bytes().ct_eq(text.as_bytes())) & active;
    }
    if accepted { Ok(()) } else { Err(401) }
}

pub fn window(headers: &HeaderMap) -> Option<u64> {
    let mut it = headers.get_all(WINDOW).iter();
    let Some(h) = it.next() else { return Some(0) };
    let text = h.to_str().ok()?;
    if it.next().is_some() || text.len() > 10 || !text.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse::<u64>().ok().filter(|x| *x > 0)
}

pub fn has_image(v: &Value) -> bool {
    match v {
        Value::Array(values) => values.iter().any(has_image),
        Value::Object(map) => map.iter().any(|(k, v)| {
            matches!(
                k.as_str(),
                "image_url"
                    | "image"
                    | "images"
                    | "image_data"
                    | "input_image"
                    | "multi_modal_data"
                    | "multimodal_data"
            ) || (k == "type"
                && v.as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("image")))
                || (matches!(k.as_str(), "mime_type" | "media_type")
                    && v.as_str()
                        .is_some_and(|s| s.to_ascii_lowercase().starts_with("image/")))
                || has_image(v)
        }),
        _ => false,
    }
}

/// Conservative prefilter. For large prompts count encoded chunks using the
/// supplied model tokenizer. Missing or invalid tokenization fails closed.
pub fn text_fits(value: &Value, limit: u64, tokenizer: Option<&Tokenizer>) -> bool {
    let Some(messages) = value["messages"].as_array() else {
        return false;
    };
    if has_image(value)
        || ["chat_template", "documents", "prompt_embeds"]
            .iter()
            .any(|k| value.get(*k).is_some())
    {
        return false;
    }
    let opts = &value["chat_template_kwargs"];
    if (!opts.is_null() && !opts.is_object()) || opts.get("chat_template").is_some() {
        return false;
    }
    for m in messages {
        if !m.is_object() || m.get("audio").is_some() {
            return false;
        }
        match &m["content"] {
            Value::String(_) | Value::Null => (),
            Value::Array(parts)
                if parts
                    .iter()
                    .all(|x| matches!(x["type"].as_str(), Some("text" | "input_text"))) => {}
            _ => return false,
        }
    }
    let mut reserved = 0;
    for k in ["max_tokens", "max_completion_tokens", "max_output_tokens"] {
        if value[k].is_null() {
            continue;
        }
        let Some(n) = value[k].as_u64().filter(|n| *n > 0) else {
            return false;
        };
        reserved = reserved.max(n);
    }
    if reserved == 0 {
        reserved = 32768
    }
    let tools = match &value["tools"] {
        Value::Null => 0,
        Value::Array(items) => items.len(),
        _ => return false,
    };
    let margin = (4096 + 16 * messages.len() + 64 * tools) as u64;
    let available = limit.saturating_sub(margin).saturating_sub(reserved);
    if available == 0 {
        return false;
    }
    let raw = value.to_string();
    if raw.len() as u64 <= available {
        return true;
    }
    let Some(tok) = tokenizer else { return false };
    if raw.chars().count() > 4194304 {
        return false;
    }
    let mut chars = raw.chars();
    let mut used = 0;
    loop {
        let piece: String = chars.by_ref().take(8192).collect();
        if piece.is_empty() {
            return true;
        }
        let Ok(e) = tok.encode(piece.as_str(), false) else {
            return false;
        };
        used += e.get_ids().len() as u64;
        if used > available {
            return false;
        }
    }
}

/// Budget supported inline images without tokenizing large base64 values.
/// All other media or alternate encodings stay with the existing adapter.
pub fn fits(value: &Value, limit: u64, tokenizer: Option<&Tokenizer>, allow_images: bool) -> bool {
    if !allow_images || !has_image(value) {
        return text_fits(value, limit, tokenizer);
    }
    let Some(messages) = value["messages"].as_array() else {
        return false;
    };
    let mut count = 0u64;
    let mut normalized = Vec::with_capacity(messages.len());
    for message in messages {
        let Some(map) = message.as_object() else {
            return false;
        };
        let mut m = Value::Object(
            map.iter()
                .filter(|(k, _)| k.as_str() != "content")
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        if let Some(parts) = message["content"].as_array() {
            let mut out = Vec::with_capacity(parts.len());
            for item in parts {
                match item["type"].as_str() {
                    Some("text" | "input_text") => out.push(item.clone()),
                    Some("image_url")
                        if item["image_url"]["url"].as_str().is_some_and(|s| {
                            s.starts_with("data:image/")
                                || s.starts_with("https://")
                                || s.starts_with("http://")
                        }) =>
                    {
                        count += 1;
                        out.push(serde_json::json!({"type":"text","text":"<media>"}));
                    }
                    _ => return false,
                }
            }
            m["content"] = Value::Array(out);
        } else if let Some(v) = message.get("content") {
            m["content"] = v.clone();
        }
        normalized.push(m);
    }
    if count == 0 {
        return false;
    }
    let Some(fields) = value.as_object() else {
        return false;
    };
    let mut v = Value::Object(
        fields
            .iter()
            .filter(|(k, _)| k.as_str() != "messages")
            .map(|(k, x)| (k.clone(), x.clone()))
            .collect(),
    );
    v["messages"] = Value::Array(normalized);
    text_fits(
        &v,
        limit.saturating_sub(count.saturating_mul(4096)),
        tokenizer,
    )
}

/// A private upstream receives no client auth or identifying HTTP headers.
pub fn rewrite(v: &mut Value, model: &str) {
    v["model"] = Value::String(model.into());
    if (v["reasoning_effort"] == "medium"
        || v["chat_template_kwargs"]["reasoning_effort"] == "medium")
        && (v["chat_template_kwargs"].is_null() || v["chat_template_kwargs"].is_object())
    {
        if let Some(obj) = v.as_object_mut() {
            obj.remove("reasoning_effort");
        }
        v["chat_template_kwargs"]["reasoning_effort"] = 50.into();
    }
}
