use crate::{
    admission::{Admission, Lane, Pool, Reservation, Settings},
    direct::{ModelPolicy, Target},
    metrics::{Metrics, Track},
    request,
    wire::{self, Source, Tap},
};
use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::get,
};
use bytes::Bytes;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    io,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};
use tokenizers::Tokenizer;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// An adapter may end a single-model request with the actual local reason,
/// or adjust a multi-model request before forwarding to its next provider.
pub type PrepareFallback = fn(&str, &mut HeaderMap, &mut Bytes, u16) -> Result<(), u16>;

#[derive(Clone)]
pub struct Routes {
    /// Known labels are the only user-visible names that can reach telemetry.
    pub models: HashSet<String>,
    pub backends: HashSet<String>,
    pub backend_aliases: HashMap<String, String>,
    pub short_candidates: HashSet<String>,
    pub skip_short: HashSet<String>,
    pub auto_short: HashSet<String>,
    pub short_name: String,
    pub upstream_model: String,
    pub short_window: u64,
    /// All relay ports are local, including the independent fallback.
    pub previous_chat: u16,
    pub previous_api: u16,
    pub fallback: u16,
    /// An optional second local pool, independently capped. Unrelated
    /// routes go directly to the ordinary adapter.
    pub overflow: Option<u16>,
    /// Media support must be explicitly verified for the only configured target.
    pub image_candidates: HashSet<String>,
    pub prepare_fallback: Option<PrepareFallback>,
}

pub struct Config {
    pub routes: Routes,
    pub store: PathBuf,
    pub endpoint: String,
    pub targets: Vec<Target>,
    pub settings: Settings,
    pub tokenizer: Option<Tokenizer>,
    pub idle: Duration,
    pub dashboard: Arc<str>,
    pub metrics: Metrics,
}

pub struct Gateway {
    pub pool: Pool,
    pub metrics: Metrics,
    pub(crate) routes: Routes,
    pub(crate) targets: Vec<Target>,
    pub(crate) client: reqwest::Client,
    pub(crate) endpoint: String,
    pub(crate) idle: Duration,
    store: PathBuf,
    tokenizer: Option<Arc<Tokenizer>>,
    dashboard: Arc<str>,
    requests: Arc<Semaphore>,
    body_limit: Arc<Semaphore>,
    cpu: Arc<Semaphore>,
}

pub(crate) struct Call {
    pub model: String,
    method: Method,
    uri: String,
    headers: HeaderMap,
    body: Bytes,
}

#[derive(Default)]
pub(crate) struct ResponseGuard {
    pub track: Option<Track>,
    _permits: Option<(OwnedSemaphorePermit, OwnedSemaphorePermit)>,
    old: Option<Reservation>,
    relay_eof: bool,
}
impl ResponseGuard {
    pub fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}
// Keep all permits with the response body even with disjoint closure capture.
impl Drop for ResponseGuard {
    fn drop(&mut self) {
        // Give a previous gateway time to detect a closed downstream and
        // unwind its own upstream before reusing a transferred slot.
        if let Some(old) = self.old.take() {
            if !self.relay_eof {
                old.quarantine();
                return;
            }
            let Ok(runtime) = tokio::runtime::Handle::try_current() else {
                old.quarantine();
                return;
            };
            runtime.spawn(async move {
                tokio::time::sleep(Duration::from_secs(2)).await;
                drop(old);
            });
        }
    }
}

fn error(status: u16, message: &'static str) -> Response {
    let mut response = (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        Json(json!({"error":{"message":message,"type":"gateway_error"}})),
    )
        .into_response();
    if status == 429 {
        wire::add(response.headers_mut(), "retry-after", "1")
    }
    response
}

impl Gateway {
    pub fn new(config: Config) -> Result<Arc<Self>, &'static str> {
        let url = reqwest::Url::parse(&config.endpoint).map_err(|_| "invalid upstream")?;
        let allow_fixture = url.scheme() == "http" && url.host_str() == Some("127.0.0.1");
        if (url.scheme() != "https" && !allow_fixture)
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err("invalid upstream");
        }
        let mut unique = HashSet::new();
        if !config.routes.image_candidates.is_empty()
            && (config.targets.len() != 1
                || !config
                    .routes
                    .image_candidates
                    .is_subset(&config.routes.short_candidates))
        {
            return Err("media requires a dedicated single-target pool");
        }
        let valid_name = |s: &str| {
            !s.is_empty()
                && s.len() <= 160
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        };
        for t in &config.targets {
            if !valid_name(&t.name)
                || !unique.insert(&t.credential)
                || t.credential.is_empty()
                || !t.credential.bytes().all(|c| c.is_ascii_graphic())
                || !match &t.policy {
                    ModelPolicy::Verified(names) => {
                        !names.is_empty() && names.iter().all(|m| valid_name(m))
                    }
                    ModelPolicy::Requested(model) => {
                        valid_name(model) && *model == config.routes.upstream_model
                    }
                }
                || !config.routes.backends.contains(&t.name)
            {
                return Err("invalid target");
            }
        }
        let lanes = config
            .targets
            .iter()
            .map(|t| Lane {
                name: t.name.clone(),
                ceiling: t.ceiling,
                tier: t.tier,
            })
            .collect();
        let pool = Pool::new(lanes, config.settings)?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .http1_only()
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(5))
            .pool_max_idle_per_host(0)
            .tcp_nodelay(true)
            .build()
            .map_err(|_| "HTTP client initialization failed")?;
        Ok(Arc::new(Self {
            pool,
            metrics: config.metrics,
            routes: config.routes,
            targets: config.targets,
            client,
            endpoint: config.endpoint,
            idle: config.idle,
            store: config.store,
            tokenizer: config.tokenizer.map(Arc::new),
            dashboard: config.dashboard,
            requests: Arc::new(Semaphore::new(512)),
            body_limit: Arc::new(Semaphore::new(512 * 1024 * 1024)),
            cpu: Arc::new(Semaphore::new(2)),
        }))
    }
    pub fn api(self: &Arc<Self>) -> Router {
        Router::new().fallback(handle).with_state(self.clone())
    }
    pub fn monitor(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/", get(home))
            .route("/api/metrics", get(metrics))
            .route("/api/status", get(status))
            .with_state(self.clone())
    }

    async fn serve(&self, req: Request) -> Response {
        let Ok(permit) = self.requests.clone().try_acquire_owned() else {
            return error(429, "Service request capacity reached");
        };
        let (parts, body) = req.into_parts();
        let Ok(keys) = tokio::fs::read(&self.store).await else {
            return error(503, "Gateway credential store is unavailable");
        };
        if let Err(code) = request::authorize(&keys, &parts.headers) {
            return error(
                code,
                if code == 401 {
                    "A valid bearer API key is required"
                } else {
                    "Gateway credential store is unavailable"
                },
            );
        }
        drop(keys);
        let path = parts.uri.path();
        if parts.uri.scheme().is_some()
            || parts.uri.authority().is_some()
            || !(path.starts_with("/v1/") || path == "/health")
            || path.contains('\\')
            || path
                .split('/')
                .any(|s| matches!(s, "." | "..") || s.to_ascii_lowercase().contains("%2e"))
        {
            return error(404, "API route is unavailable");
        }
        if !matches!(parts.method, Method::GET | Method::POST | Method::HEAD) {
            return error(405, "Unsupported method");
        }
        if parts.headers.contains_key(header::TRANSFER_ENCODING)
            || parts.headers.get_all(header::CONTENT_LENGTH).iter().count() > 1
        {
            return error(400, "A single Content-Length is required");
        }
        let length = wire::header_str(&parts.headers, "content-length")
            .unwrap_or("0")
            .parse::<usize>()
            .unwrap_or(usize::MAX);
        if length > wire::MAX_BODY {
            return error(413, "Invalid or oversized request body");
        }
        let Ok(size) = self
            .body_limit
            .clone()
            .try_acquire_many_owned(length as u32)
        else {
            return error(429, "Request body capacity reached");
        };
        let bytes =
            match tokio::time::timeout(Duration::from_secs(30), to_bytes(body, length)).await {
                Ok(Ok(b)) if b.len() == length => b,
                Err(_) => return error(408, "Request body timed out"),
                _ => return error(400, "Incomplete request body"),
            };
        let completion = parts.method == Method::POST
            && matches!(path, "/v1/chat/completions" | "/v1/completions");
        let chat = completion && path == "/v1/chat/completions";
        let mut value = if completion {
            if length > 128 * 1024 {
                let Ok(worker) = self.cpu.clone().acquire_owned().await else {
                    return error(503, "Worker unavailable");
                };
                let raw = bytes.clone();
                tokio::task::spawn_blocking(move || {
                    let _hold = worker;
                    serde_json::from_slice::<Value>(&raw).ok()
                })
                .await
                .ok()
                .flatten()
            } else {
                serde_json::from_slice(&bytes).ok()
            }
        } else {
            None
        };
        if completion && value.is_none() {
            return error(400, "Invalid completion request");
        }
        let name = value
            .as_ref()
            .and_then(|v| v["model"].as_str())
            .filter(|s| self.routes.models.contains(*s))
            .unwrap_or("unknown")
            .to_string();
        let mut call = Call {
            method: parts.method,
            uri: parts
                .uri
                .path_and_query()
                .map_or("/", |p| p.as_str())
                .into(),
            headers: parts.headers,
            body: bytes,
            model: name,
        };
        let session = [
            "x-session-id",
            "x-dsh-session-id",
            "session_id",
            "x-deepseek-harness-session-id",
            "x-session-affinity",
        ]
        .iter()
        .find_map(|k| call.headers.get(*k).map(|h| h.as_bytes()));
        let track = completion.then(|| self.metrics.start(&call.model, session, length));
        let mut guard = ResponseGuard {
            track,
            _permits: Some((permit, size)),
            old: None,
            relay_eof: false,
        };
        let candidates = chat && self.routes.short_candidates.contains(&call.model);
        let allow_images = self.routes.image_candidates.contains(&call.model);
        let mut overflow = None;
        let window = request::window(&call.headers);
        if chat && window.is_none() {
            if let Some(t) = &mut guard.track {
                t.route("window");
                t.headers(400, "unknown", None);
                t.finish(400, true);
            }
            return error(400, "Invalid model context window");
        }
        let mut fallback_status = 400;
        if let Some(t) = &guard.track {
            t.route(if candidates { "window" } else { "adapter" });
        }
        let prev = if chat {
            self.routes.previous_chat
        } else {
            self.routes.previous_api
        };
        match self
            .pool
            .start(candidates || chat && call.model == "unknown")
        {
            Admission::Relay(ticket) => {
                if self.routes.overflow.is_none() || ticket.is_some() {
                    if let Some(t) = &guard.track {
                        t.route("relay");
                    }
                    if !candidates
                        && self.routes.skip_short.contains(&call.model)
                        && let Some(w) = window
                    {
                        wire::add(
                            &mut call.headers,
                            request::WINDOW,
                            &(self.routes.short_window + 1).max(w).to_string(),
                        );
                    }
                    guard.old = ticket;
                    return self.forward(prev, call, guard).await;
                }
            }
            Admission::Native
                if candidates && window.is_some_and(|w| w <= self.routes.short_window) =>
            {
                overflow = self.routes.overflow;
                if let Some(mut v) = value.take() {
                    let limit = self.routes.short_window;
                    let fits = if length >= 64 * 1024 {
                        let Ok(worker) = self.cpu.clone().acquire_owned().await else {
                            return error(503, "Worker unavailable");
                        };
                        let tok = self.tokenizer.clone();
                        let Ok((back, result)) = tokio::task::spawn_blocking(move || {
                            let _hold = worker;
                            let ok = request::fits(&v, limit, tok.as_deref(), allow_images);
                            (v, ok)
                        })
                        .await
                        else {
                            return error(503, "Context worker unavailable");
                        };
                        v = back;
                        result
                    } else {
                        request::fits(&v, limit, self.tokenizer.as_deref(), allow_images)
                    };
                    if fits {
                        match self.try_pool(&call, &mut v, &mut guard).await {
                            Ok(response) => return response,
                            Err(code) => fallback_status = code,
                        }
                    } else if let Some(t) = &guard.track {
                        t.route(if request::has_image(&v) {
                            "vision"
                        } else {
                            "budget_or_format"
                        });
                    }
                }
            }
            Admission::Drain => {
                fallback_status = 503;
                if candidates {
                    overflow = self.routes.overflow;
                }
                if let Some(t) = &guard.track {
                    t.route("drain");
                }
            }
            _ => (),
        }
        if self.routes.skip_short.contains(&call.model)
            && let Some(w) = window
        {
            wire::add(
                &mut call.headers,
                request::WINDOW,
                &(self.routes.short_window + 1).max(w).to_string(),
            );
        }
        if let Some(port) = overflow {
            return self.forward(port, call, guard).await;
        }
        if chat
            && let Some(prepare) = self.routes.prepare_fallback
            && let Err(code) = prepare(
                &call.model,
                &mut call.headers,
                &mut call.body,
                fallback_status,
            )
        {
            if let Some(t) = &mut guard.track {
                t.headers(code, "unknown", None);
                t.finish(code, true);
            }
            return error(
                code,
                match code {
                    429 => "Model capacity reached",
                    400 => "Invalid request or context budget",
                    502 => "Upstream unavailable",
                    _ => "Model route unavailable",
                },
            );
        }
        self.forward(self.routes.fallback, call, guard).await
    }

    async fn forward(&self, port: u16, call: Call, mut guard: ResponseGuard) -> Response {
        let uri = format!("http://127.0.0.1:{port}{}", call.uri);
        let mut outbound = wire::relay_headers(&call.headers, true);
        // This routing constraint is decided by the gateway. Re-emit it
        // after hop-by-hop filtering, including for a constrained long route.
        if let Some(n) = request::window(&call.headers).filter(|n| *n > 0) {
            wire::add(&mut outbound, request::WINDOW, &n.to_string());
        }
        let mut request = self
            .client
            .request(call.method.clone(), uri)
            .headers(outbound);
        if call.method == Method::POST {
            request = request.body(call.body)
        }
        let idle = Duration::from_secs(10800);
        let response = match tokio::time::timeout(idle, request.send()).await {
            Ok(Ok(v)) => v,
            _ => {
                if let Some(t) = &mut guard.track {
                    t.headers(502, "unknown", None);
                    t.finish(502, true);
                }
                return error(502, "Upstream unavailable");
            }
        };
        let code = response.status();
        let h = response.headers();
        let mut headers = wire::relay_headers(h, false);
        if call.method == Method::HEAD
            && let Some(length) = h.get(header::CONTENT_LENGTH)
        {
            headers.insert(header::CONTENT_LENGTH, length.clone());
        }
        let content = wire::header_str(h, "content-type")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let stream = content.contains("text/event-stream");
        let json = content.contains("application/json");
        let backend = [wire::BACKEND, "x-llmdeploy-pool"]
            .into_iter()
            .filter_map(|k| wire::header_str(h, k))
            .find(|s| {
                self.routes.backends.contains(*s) || self.routes.backend_aliases.contains_key(*s)
            })
            .unwrap_or("legacy-router-unidentified");
        let backend = self
            .routes
            .backend_aliases
            .get(backend)
            .map_or(backend, |s| s.as_str());
        if let Some(ticket) = &mut guard.old {
            if self.targets.iter().any(|t| t.name == backend) {
                ticket.committed(backend)
            } else if self.routes.backends.contains(backend) {
                guard.old = None;
            }
        }
        let served = wire::header_str(h, wire::SERVED).filter(|s| self.routes.models.contains(*s));
        if let Some(t) = &guard.track {
            t.headers(code.as_u16(), backend, served)
        }
        let mut source = Source::new(response, idle);
        let data = async_stream::stream! {
            let mut tap=Tap::default();
            let mut failure=false;
            loop{
                match source.chunk().await{
                    Ok(Some(b))=>{
                        if let Some(t)=&guard.track {
                            t.bytes(b.len());
                            if stream||json{tap.observe(&b,t,stream)}
                        }
                        yield Ok::<Bytes,io::Error>(b)
                    }
                    Ok(None)=>{guard.relay_eof=!stream||tap.done;break},
                    Err(_)=>{failure=true;break;}
                }
            }
            if let Some(t)=&mut guard.track{
                if json && !stream{tap.end_json(t)}
                t.finish(code.as_u16(),failure||code.is_server_error()||stream&&!tap.done);
            }
            if failure{yield Err(io::Error::other("upstream stream terminated"));}
        };
        let mut out = Response::new(Body::from_stream(data));
        *out.status_mut() = code;
        *out.headers_mut() = headers;
        out
    }
}

async fn handle(State(app): State<Arc<Gateway>>, req: Request) -> Response {
    app.serve(req).await
}
async fn home(State(app): State<Arc<Gateway>>) -> Response {
    let mut response = Html(app.dashboard.to_string()).into_response();
    wire::add(response.headers_mut(), "cache-control", "no-store");
    wire::add(
        response.headers_mut(),
        "content-security-policy",
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
    );
    response
}
async fn metrics(State(app): State<Arc<Gateway>>) -> Response {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(app.metrics.snapshot(&app.pool)),
    )
        .into_response()
}
async fn status(State(app): State<Arc<Gateway>>) -> Response {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({"engine":"rust","pid":std::process::id(),"pool":app.pool.snapshot()})),
    )
        .into_response()
}
