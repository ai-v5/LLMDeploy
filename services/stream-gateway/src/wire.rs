use crate::{ModelPolicy, admission::Outcome, metrics::Track};
use axum::http::{HeaderMap, HeaderName, HeaderValue, header};
use bytes::{Bytes, BytesMut};
use serde_json::Value;
use std::{collections::HashSet, time::Duration};

pub const MAX_BODY: usize = 64 * 1024 * 1024;
const MAX_LINE: usize = 1024 * 1024;
pub const BACKEND: &str = "x-llmdeploy-backend";
pub const SERVED: &str = "x-llmdeploy-served-model";
pub const UPSTREAM: &str = "x-llmdeploy-upstream-model";

pub fn relay_headers(src: &HeaderMap, request: bool) -> HeaderMap {
    let dynamic: HashSet<_> = src
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let mut out = HeaderMap::new();
    for (k, v) in src {
        if matches!(
            k.as_str(),
            "connection"
                | "keep-alive"
                | "proxy-authenticate"
                | "proxy-authorization"
                | "te"
                | "trailer"
                | "transfer-encoding"
                | "upgrade"
                | "host"
                | "content-length"
                | "authorization"
                | "accept-encoding"
        ) || dynamic.contains(k.as_str())
        {
            continue;
        }
        if request
            && k.as_str().starts_with("x-llmdeploy-")
            && !matches!(
                k.as_str(),
                "x-llmdeploy-client-ip" | "x-llmdeploy-loop-guard"
            )
        {
            continue;
        }
        out.append(k.clone(), v.clone());
    }
    if request {
        if let Some(token) = src.get(header::AUTHORIZATION) {
            let mut value = token.clone();
            value.set_sensitive(true);
            out.insert(header::AUTHORIZATION, value);
        }
        out.insert(
            header::ACCEPT_ENCODING,
            HeaderValue::from_static("identity"),
        );
        out.insert(header::CONNECTION, HeaderValue::from_static("close"));
    }
    out
}

pub fn header_str<'a>(h: &'a HeaderMap, key: &str) -> Option<&'a str> {
    h.get(key).and_then(|s| s.to_str().ok())
}

pub fn add(h: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        h.insert(HeaderName::from_static(name), v);
    }
}

pub struct Source {
    pub response: reqwest::Response,
    buffer: BytesMut,
    idle: Duration,
}
impl Source {
    pub fn new(response: reqwest::Response, idle: Duration) -> Self {
        Self {
            response,
            buffer: BytesMut::new(),
            idle,
        }
    }
    pub async fn chunk(&mut self) -> Result<Option<Bytes>, Outcome> {
        tokio::time::timeout(self.idle, self.response.chunk())
            .await
            .map_err(|_| Outcome::Transport)?
            .map_err(|_| Outcome::Transport)
    }
    pub async fn line(&mut self) -> Result<Option<Bytes>, Outcome> {
        let mut start = 0;
        loop {
            if let Some(n) = self.buffer[start..].iter().position(|c| *c == b'\n') {
                if n + start >= MAX_LINE {
                    return Err(Outcome::Incomplete);
                }
                return Ok(Some(self.buffer.split_to(start + n + 1).freeze()));
            }
            if self.buffer.len() >= MAX_LINE {
                return Err(Outcome::Incomplete);
            }
            start = self.buffer.len();
            match self.chunk().await? {
                Some(b) => self.buffer.extend_from_slice(&b),
                None if start > 0 => return Ok(Some(self.buffer.split().freeze())),
                None => return Ok(None),
            }
        }
    }
    pub async fn json(&mut self) -> Result<Value, Outcome> {
        while let Some(b) = self.chunk().await? {
            if b.len() + self.buffer.len() > MAX_BODY {
                return Err(Outcome::Incomplete);
            }
            self.buffer.extend_from_slice(&b);
        }
        serde_json::from_slice(&self.buffer).map_err(|_| Outcome::Incomplete)
    }
}

pub fn valid(v: &Value, policy: &ModelPolicy) -> Result<(), Outcome> {
    if !v["error"].is_null() {
        let msg = v["error"].to_string().to_ascii_lowercase();
        return Err(
            if ["429", "rate_limit", "rate limit", "cooldown"]
                .iter()
                .any(|k| msg.contains(k))
            {
                Outcome::Limited
            } else {
                Outcome::Transport
            },
        );
    }
    if !v["choices"].is_array() {
        return Err(Outcome::Incomplete);
    }
    if let ModelPolicy::Verified(models) = policy
        && !models.iter().any(|m| v["model"] == *m)
    {
        return Err(Outcome::Identity);
    }
    Ok(())
}

pub enum Event {
    Other,
    Done,
    Data(Value),
}
pub fn event(line: &[u8]) -> Result<Event, Outcome> {
    let Some(text) = line.strip_prefix(b"data:") else {
        return Ok(Event::Other);
    };
    let text = text.trim_ascii();
    if text == b"[DONE]" {
        return Ok(Event::Done);
    }
    serde_json::from_slice(text)
        .map(Event::Data)
        .map_err(|_| Outcome::Incomplete)
}

pub fn alias_line(value: &mut Value, alias: &str, line: &[u8]) -> Bytes {
    value["model"] = alias.into();
    let mut bytes = Vec::with_capacity(line.len() + 64);
    bytes.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut bytes, value).expect("JSON value always serializes");
    if line.ends_with(b"\r\n") {
        bytes.extend_from_slice(b"\r\n")
    } else {
        bytes.push(b'\n')
    }
    Bytes::from(bytes)
}

/// Passive observation of an opaque stream. Large or non-JSON events can
/// reduce measurement coverage but cannot change forwarding behavior.
#[derive(Default)]
pub struct Tap {
    buffer: Vec<u8>,
    skipping: bool,
    pub done: bool,
}
impl Tap {
    pub fn observe(&mut self, bytes: &[u8], track: &Track, stream: bool) {
        if !stream {
            if !self.skipping && self.buffer.len() + bytes.len() <= MAX_LINE {
                self.buffer.extend_from_slice(bytes);
            } else {
                self.skipping = true;
                track.mark_incomplete();
            }
            return;
        }
        for part in bytes.split_inclusive(|b| *b == b'\n') {
            if self.buffer.len() + part.len() > MAX_LINE {
                self.skipping = true;
                track.mark_incomplete();
            }
            if !self.skipping {
                self.buffer.extend_from_slice(part)
            }
            if part.ends_with(b"\n") {
                if !self.skipping {
                    match event(&self.buffer) {
                        Ok(Event::Data(v)) => track.event(&v, true),
                        Ok(Event::Done) => {
                            track.done();
                            self.done = true;
                        }
                        Ok(Event::Other) => (),
                        Err(_) => track.mark_incomplete(),
                    }
                }
                self.skipping = false;
                self.buffer.clear()
            }
        }
    }
    pub fn end_json(&self, track: &Track) {
        if !self.skipping
            && let Ok(v) = serde_json::from_slice::<Value>(&self.buffer)
        {
            track.event(&v, false);
            if v["choices"].is_array() && v["error"].is_null() {
                track.done()
            }
        }
    }
}
