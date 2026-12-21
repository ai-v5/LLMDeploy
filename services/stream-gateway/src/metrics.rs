//! Bounded telemetry. Never retain a prompt, generated text, raw session ID or HTTP headers.
use crate::admission::{Outcome, Pool, Unavailable};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;

fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
fn lock<T>(s: &Mutex<T>) -> MutexGuard<'_, T> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}
fn rounded(n: f64) -> f64 {
    (n * 1000.).round() / 1000.
}

struct State {
    active: BTreeMap<u64, Arc<Mutex<Record>>>,
    recent: VecDeque<Arc<Value>>,
}
struct Inner {
    state: Mutex<State>,
    start: Instant,
    next: AtomicU64,
    sink: Option<mpsc::Sender<Value>>,
    dropped: AtomicU64,
}
#[derive(Clone)]
pub struct Metrics(Arc<Inner>);
pub struct Track {
    metrics: Metrics,
    id: u64,
    record: Arc<Mutex<Record>>,
    finished: bool,
}
impl Metrics {
    pub fn new(sink: Option<mpsc::Sender<Value>>) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                active: BTreeMap::new(),
                recent: VecDeque::new(),
            }),
            start: Instant::now(),
            next: AtomicU64::new((epoch() * 1e6) as u64),
            sink,
            dropped: AtomicU64::new(0),
        }))
    }
    pub fn start(&self, model: &str, session: Option<&[u8]>, size: usize) -> Track {
        let id = self.0.next.fetch_add(1, Ordering::Relaxed);
        let record = Arc::new(Mutex::new(Record {
            id: format!("{id:016x}"),
            start: Instant::now(),
            wall: epoch(),
            model: model.to_owned(),
            session: session.map(|s| format!("{:x}", Sha256::digest(s))[..12].to_owned()),
            bytes_in: size,
            ..Record::default()
        }));
        lock(&self.0.state).active.insert(id, record.clone());
        Track {
            metrics: self.clone(),
            id,
            record,
            finished: false,
        }
    }
    pub fn snapshot(&self, pool: &Pool) -> Value {
        let (rows, recent) = {
            let s = lock(&self.0.state);
            (
                s.active.values().cloned().collect::<Vec<_>>(),
                s.recent.clone(),
            )
        };
        let recent: Vec<&Value> = recent.iter().map(Arc::as_ref).collect();
        let mut seen = HashSet::new();
        let mut unknown = 0;
        let active: Vec<_> = rows
            .into_iter()
            .map(|r| {
                let row = lock(&r);
                match row.session.as_ref() {
                    Some(s) => {
                        seen.insert(s.clone());
                    }
                    None => unknown += 1,
                }
                row.view(false)
            })
            .collect();
        json!({"updated_at":epoch(),"active_count":active.len(),"active":active,"recent":recent,
            "observed_session_count":seen.len(),"unknown_session_requests":unknown,
            "dropped_events":self.0.dropped.load(Ordering::Relaxed),"engine":"rust",
            "uptime_s":rounded(self.0.start.elapsed().as_secs_f64()),"pool":pool.snapshot()})
    }
}
impl Track {
    pub(crate) fn route(&self, reason: &'static str) {
        lock(&self.record).route = Some(reason);
    }
    pub(crate) fn unavailable(&self, blocked: Unavailable) {
        let mut r = lock(&self.record);
        r.route = Some("no_lane");
        r.blocked = Some(blocked);
    }
    pub(crate) fn failed_attempt(&self, name: &str, outcome: Outcome) {
        let mut r = lock(&self.record);
        if r.failures.len() < 32 {
            r.failures.push((name.to_owned(), outcome));
        }
    }
    pub fn candidate(&self, name: &str) {
        let mut r = lock(&self.record);
        r.backend = Some(name.into());
        r.attempts += 1;
    }
    pub fn headers(&self, status: u16, backend: &str, served: Option<&str>) {
        let mut r = lock(&self.record);
        r.status = Some(status);
        r.backend = Some(backend.into());
        r.served = served.map(str::to_owned);
    }
    pub fn bytes(&self, size: usize) {
        lock(&self.record).bytes_out += size;
    }
    pub fn event(&self, v: &Value, stream: bool) {
        lock(&self.record).observe(v, stream);
    }
    pub fn mark_incomplete(&self) {
        lock(&self.record).incomplete = true;
    }
    pub fn done(&self) {
        lock(&self.record).done = true;
    }
    pub(crate) fn upstream_rate(&self) -> Option<f64> {
        let r = lock(&self.record);
        if r.status == Some(200)
            && r.done
            && !r.error
            && !r.incomplete
            && r.tokens() >= 32
            && r.span().is_some_and(|v| v >= 0.1)
        {
            r.rate()
        } else {
            None
        }
    }
    pub fn finish(&mut self, client: u16, error: bool) -> Option<f64> {
        let mut r = lock(&self.record);
        r.client = Some(client);
        r.error |= error;
        self.finished = true;
        drop(r);
        (client == 200).then(|| self.upstream_rate()).flatten()
    }
}
impl Drop for Track {
    fn drop(&mut self) {
        if !self.finished {
            let completed = lock(&self.record).done;
            self.finish(499, !completed);
        }
        let view = lock(&self.record).view(true);
        if let Some(tx) = &self.metrics.0.sink
            && tx.try_send(view.clone()).is_err()
        {
            self.metrics.0.dropped.fetch_add(1, Ordering::Relaxed);
        }
        let mut s = lock(&self.metrics.0.state);
        s.active.remove(&self.id);
        s.recent.push_front(Arc::new(view));
        s.recent.truncate(200);
    }
}
struct Record {
    id: String,
    start: Instant,
    wall: f64,
    model: String,
    session: Option<String>,
    backend: Option<String>,
    served: Option<String>,
    bytes_in: usize,
    bytes_out: usize,
    input: Option<u64>,
    output: Option<u64>,
    estimated: f64,
    first: Option<f64>,
    last: Option<f64>,
    samples: VecDeque<(u64, f64)>,
    attempts: usize,
    route: Option<&'static str>,
    blocked: Option<Unavailable>,
    failures: Vec<(String, Outcome)>,
    status: Option<u16>,
    client: Option<u16>,
    reason: Option<String>,
    done: bool,
    error: bool,
    incomplete: bool,
}
impl Default for Record {
    fn default() -> Self {
        Self {
            id: String::new(),
            start: Instant::now(),
            wall: 0.,
            model: String::new(),
            session: None,
            backend: None,
            served: None,
            bytes_in: 0,
            bytes_out: 0,
            input: None,
            output: None,
            estimated: 0.,
            first: None,
            last: None,
            samples: VecDeque::new(),
            attempts: 0,
            route: None,
            blocked: None,
            failures: Vec::new(),
            status: None,
            client: None,
            reason: None,
            done: false,
            error: false,
            incomplete: false,
        }
    }
}
fn estimate(v: &Value) -> f64 {
    v.as_str()
        .unwrap_or_default()
        .chars()
        .map(|c| if c.is_ascii() { 0.25 } else { 1. })
        .sum()
}
impl Record {
    fn observe(&mut self, v: &Value, stream: bool) {
        let time = self.start.elapsed().as_secs_f64();
        let usage = &v["usage"];
        self.input = usage["prompt_tokens"]
            .as_u64()
            .or(usage["input_tokens"].as_u64())
            .or(self.input);
        self.output = usage["completion_tokens"]
            .as_u64()
            .or(usage["output_tokens"].as_u64())
            .or(self.output);
        let mut count = 0.;
        for choice in v["choices"].as_array().into_iter().flatten() {
            let d = &choice[if stream { "delta" } else { "message" }];
            count += estimate(&choice["text"])
                + estimate(&d["content"])
                + estimate(&d["reasoning_content"])
                + estimate(&d["reasoning"]);
            for tool in d["tool_calls"].as_array().into_iter().flatten() {
                count +=
                    estimate(&tool["function"]["name"]) + estimate(&tool["function"]["arguments"]);
            }
            if let Some(
                s @ ("stop" | "length" | "tool_calls" | "function_call" | "content_filter"),
            ) = choice["finish_reason"].as_str()
            {
                self.reason = Some(s.into());
            }
        }
        self.estimated += count;
        if stream && count > 0. {
            self.first.get_or_insert(time);
            self.last = Some(time);
            let second = time.floor() as u64;
            if let Some((s, n)) = self.samples.back_mut()
                && *s == second
            {
                *n += count;
            } else {
                self.samples.push_back((second, count));
            }
            if self.samples.len() > 11 {
                self.samples.pop_front();
            }
        }
        if !v["error"].is_null() {
            self.error = true;
        }
    }
    fn tokens(&self) -> u64 {
        self.output.unwrap_or(self.estimated.round() as u64)
    }
    fn span(&self) -> Option<f64> {
        Some(self.last? - self.first?)
    }
    fn rate(&self) -> Option<f64> {
        self.span()
            .filter(|s| *s >= 0.05 && !self.incomplete)
            .map(|s| self.tokens().saturating_sub(1) as f64 / s)
    }
    fn live(&self, now: f64) -> Option<f64> {
        let lower = (now as u64).saturating_sub(9);
        let seconds = now - self.first?.max(lower as f64);
        if seconds < 0.5 || self.incomplete {
            return None;
        }
        let count: f64 = self
            .samples
            .iter()
            .filter(|(t, _)| *t >= lower)
            .map(|(_, n)| *n)
            .sum();
        Some(rounded(count / seconds))
    }
    fn view(&self, finished: bool) -> Value {
        let now = self.start.elapsed().as_secs_f64();
        json!({"request_id":self.id,"started_at":self.wall,"session_hash":self.session,"model":self.model,
            "backend":self.backend.as_deref().unwrap_or("unknown"),"served_model":self.served,
            "http_status":self.status,"client_status":self.client,"response_bytes":self.bytes_out,
            "done":self.done,"finish_reason":self.reason,"stream_error":self.error,"attempts":self.attempts,
            "closed_after_done":self.client==Some(499)&&self.done&&!self.error,
            "route_reason":self.route,"unavailable":self.blocked,"failed_attempts":self.failures,
            "input_tokens":self.input.unwrap_or((self.bytes_in as f64/3.).round() as u64),
            "input_tokens_source":if self.input.is_some(){"upstream_usage"}else{"request_bytes_div_3_estimate"},
            "output_tokens":self.tokens(),"output_tokens_source":if self.output.is_some(){"upstream_usage"}else{"text_estimate"},
            "elapsed_s":rounded(now),"ttft_s":self.first.map(rounded),"prefill_s":null,
            "prefill_source":"not_exposed","prefill_proxy_s":self.first.map(rounded),"decode_s":self.span().map(rounded),
            "decode_tok_s":self.rate().map(rounded),"live_tok_s":if finished{None}else{self.live(now)},
            "metrics_incomplete":self.incomplete,"state":if finished{"finished"}else{"active"},"sample_kind":"business"})
    }
}
