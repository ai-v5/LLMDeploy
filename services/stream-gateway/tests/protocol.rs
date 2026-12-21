use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    net::Ipv4Addr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use stream_gateway::{
    Config, Gateway, Routes, Target,
    admission::{Mode, Policy, Settings},
    metrics::Metrics,
    request,
};
use tokio::{net::TcpListener, sync::Notify, task::JoinHandle};
const MODEL: &str = "fixture";
const URL: &str = "/v1/chat/completions";

#[tokio::test]
async fn slow_json_body_holds_request_until_consumed_or_cancelled() {
    use tower::ServiceExt;
    let r = Rig::new().await;
    for cancel in [true, false] {
        let value =
            json!({"model":MODEL,"messages":[{"content":"json"}],"reasoning_effort":"medium"})
                .to_string();
        let req = axum::http::Request::post(URL)
            .header("authorization", "Bearer fixture-client")
            .header("content-length", value.len())
            .body(Body::from(value))
            .unwrap();
        let resp = r.app.api().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(r.snap()["active_count"], 1);
        if cancel {
            drop(resp)
        } else {
            let v = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&v).unwrap()["model"], MODEL);
        }
        assert_eq!(r.snap()["active_count"], 0);
        assert_eq!(
            r.snap()["recent"][0]["client_status"],
            if cancel { 499 } else { 200 }
        );
    }
}
static NEXT: AtomicUsize = AtomicUsize::new(0);

#[tokio::test]
async fn closing_on_terminal_event_preserves_provider_success() {
    use futures_util::StreamExt;
    use tower::ServiceExt;
    let r = Rig::new().await;
    let v = json!({"model":MODEL,"messages":[{"content":"terminal"}],"reasoning_effort":"medium"})
        .to_string();
    let req = axum::http::Request::post(URL)
        .header("authorization", "Bearer fixture-client")
        .header("content-length", v.len())
        .body(Body::from(v))
        .unwrap();
    let res = r.app.api().oneshot(req).await.unwrap();
    let mut body = res.into_body().into_data_stream();
    while let Some(item) = body.next().await {
        if item.unwrap().starts_with(b"data: [DONE]") {
            break;
        }
    }
    assert_eq!(r.snap()["pool"]["lanes"][0]["active"], 1);
    drop(body);
    let s = r.snap();
    assert_eq!(s["pool"]["lanes"][0]["active"], 0);
    assert_eq!(s["pool"]["lanes"][0]["completed"], 1);
    assert_eq!(s["pool"]["lanes"][0]["cancelled"], 0);
    assert_eq!(s["recent"][0]["closed_after_done"], true);
    assert_eq!(s["recent"][0]["stream_error"], false);
}

#[derive(Default)]
struct Mock {
    attempts: AtomicUsize,
    legacy: AtomicUsize,
    release: Notify,
}
async fn provider(
    State(state): State<Arc<Mock>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    state.attempts.fetch_add(1, Ordering::SeqCst);
    assert!(headers.get("x-session-id").is_none());
    assert_eq!(body["model"], "upstream");
    assert_eq!(body["chat_template_kwargs"]["reasoning_effort"], 50);
    assert!(body.get("reasoning_effort").is_none());
    let first = headers[header::AUTHORIZATION] == "Bearer fixture-first";
    let scenario = body["messages"][0]["content"].as_str().unwrap().to_string();
    if scenario == "limited" && first {
        return StatusCode::TOO_MANY_REQUESTS.into_response();
    }
    if scenario == "unauth" && first {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if scenario == "bad_model" && first {
        return Json(json!({"model":"other","choices":[]})).into_response();
    }
    if scenario == "missing_label" {
        return Json(json!({"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}))
            .into_response();
    }
    if scenario == "invalid_choices" && first {
        return Json(json!({"model":"other","choices":"bad"})).into_response();
    }
    if scenario == "mixed_labels" {
        return ([(header::CONTENT_TYPE,"text/event-stream")],concat!(
            "data: {\"model\":\"alternate\",\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
            "data: {\"model\":\"different\",\"choices\":[{\"delta\":{\"content\":\"second\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n")).into_response();
    }
    if scenario == "rejected" {
        return StatusCode::BAD_REQUEST.into_response();
    }
    if scenario == "json" || scenario == "bad_model" {
        return Json(json!({"model":"valid","choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1}})).into_response();
    }
    let stream = async_stream::stream! {
        yield Ok::<_,std::io::Error>(Bytes::from_static(b": ping\n\ndata: {\"mod"));
        if scenario=="bad_first" && first{
            yield Ok(Bytes::from_static(b"el\":\"other\",\"choices\":[]}\n\n"));return
        }
        yield Ok(Bytes::from_static(b"el\":\"valid\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n"));
        if scenario=="hold"{state.release.notified().await;}
        if scenario=="broken"{return}
        if scenario=="post_error"{
            yield Ok(Bytes::from_static(b"data: {\"error\":{\"code\":429}}\n\n"));return
        }
        yield Ok(Bytes::from_static(b"data: {\"model\":\"valid\",\"choices\":[{\"delta\":{\"reasoning_content\":\"yes\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":55}}\n\ndata: [DONE]\n\n"))
    };
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        Body::from_stream(stream),
    )
        .into_response()
}
async fn fallback(State(state): State<Arc<Mock>>, headers: HeaderMap, body: Bytes) -> Response {
    state.legacy.fetch_add(1, Ordering::SeqCst);
    assert_eq!(headers[header::AUTHORIZATION], "Bearer fixture-client");
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    if parsed["messages"][0]["content"] == "orphan" {
        // Simulate a worker that keeps its lease after downstream cancellation.
        state.attempts.fetch_add(1, Ordering::SeqCst);
        tokio::spawn(async move {
            state.release.notified().await;
            state.attempts.fetch_sub(1, Ordering::SeqCst);
        });
        let stream = async_stream::stream! {
            yield Ok::<_,std::io::Error>(Bytes::from_static(b": ready\n\n"));
            std::future::pending::<()>().await;
        };
        return (
            [
                ("content-type", "text/event-stream"),
                ("x-llmdeploy-backend", "first"),
            ],
            Body::from_stream(stream),
        )
            .into_response();
    }
    let window = headers
        .get(request::WINDOW)
        .and_then(|w| w.to_str().ok())
        .unwrap_or_default();
    Json(json!({"model":parsed["model"],"legacy":true,"window":window,"choices":[]}))
        .into_response()
}
#[tokio::test]
async fn old_worker_can_outlive_the_cancelled_stream() {
    let r = Rig::new().await;
    let mut cfg = r.app.pool.snapshot().config;
    cfg.generation += 1;
    cfg.mode = Mode::Relay;
    r.app.pool.apply(cfg.clone()).unwrap();
    let mut response = r.run("orphan").await;
    assert!(response.chunk().await.unwrap().is_some());
    cfg.generation += 1;
    cfg.mode = Mode::Native;
    r.app.pool.apply(cfg.clone()).unwrap();
    drop(response);
    tokio::time::sleep(Duration::from_millis(2200)).await;
    let lane = &r.app.pool.snapshot().lanes[0];
    assert_eq!(r.count(), 1);
    assert_eq!(lane.previous_cancelled, 1);
    assert_eq!(lane.available, 0);
    r.state.release.notify_one();
    tokio::time::timeout(Duration::from_secs(2), async {
        while r.count() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    r.app.pool.confirm_previous_idle(cfg.generation).unwrap();
    assert_eq!(r.app.pool.snapshot().lanes[0].available, 1);
}

async fn serve(router: Router) -> (u16, JoinHandle<()>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    (
        port,
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() }),
    )
}
struct Rig {
    state: Arc<Mock>,
    app: Arc<Gateway>,
    client: reqwest::Client,
    url: String,
    tasks: Vec<JoinHandle<()>>,
    file: PathBuf,
}
impl Drop for Rig {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort()
        }
        let _ = std::fs::remove_file(&self.file);
    }
}
fn names(items: &[&str]) -> HashSet<String> {
    items.iter().map(|s| s.to_string()).collect()
}
impl Rig {
    async fn new() -> Self {
        Self::with_policy(stream_gateway::ModelPolicy::Verified(vec!["valid".into()])).await
    }
    async fn with_policy(policy: stream_gateway::ModelPolicy) -> Self {
        let state = Arc::new(Mock::default());
        let (port, t1) = serve(
            Router::new()
                .route(URL, post(provider))
                .with_state(state.clone()),
        )
        .await;
        let (other, t2) = serve(
            Router::new()
                .route(URL, post(fallback))
                .with_state(state.clone()),
        )
        .await;
        let file = std::env::temp_dir().join(format!(
            "stream-fixture-{}-{}.json",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        let store = json!({"version":1,"records":{"fixture":{"active":true,"sha256":format!("{:x}",Sha256::digest(b"fixture-client"))}}});
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&file)
            .and_then(|mut f| std::io::Write::write_all(&mut f, store.to_string().as_bytes()))
            .unwrap();
        let targets: Vec<_> = ["first", "second"]
            .into_iter()
            .enumerate()
            .map(|(tier, n)| Target {
                name: n.into(),
                credential: format!("fixture-{n}"),
                ceiling: 1,
                tier,
                policy: policy.clone(),
            })
            .collect();
        let settings = Settings {
            generation: 1,
            mode: Mode::Native,
            policy: Policy::Ordered,
            limits: targets.iter().map(|t| (t.name.clone(), 1)).collect(),
        };
        let routes = Routes {
            models: names(&[MODEL, "long"]),
            backends: names(&["first", "second"]),
            backend_aliases: Default::default(),
            short_candidates: names(&[MODEL]),
            skip_short: names(&["long"]),
            auto_short: names(&[MODEL]),
            short_name: "short".into(),
            upstream_model: "upstream".into(),
            short_window: 65536,
            previous_chat: other,
            previous_api: other,
            fallback: other,
            overflow: None,
            image_candidates: Default::default(),
            prepare_fallback: None,
        };
        let app = Gateway::new(Config {
            routes,
            settings,
            store: file.clone(),
            targets,
            endpoint: format!("http://127.0.0.1:{port}{URL}"),
            tokenizer: None,
            idle: Duration::from_secs(5),
            dashboard: "<html>fixture</html>".into(),
            metrics: Metrics::new(None),
        })
        .unwrap();
        let (api, t3) = serve(app.api()).await;
        Self {
            client: reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(8))
                .build()
                .unwrap(),
            state,
            app,
            url: format!("http://127.0.0.1:{api}{URL}"),
            file,
            tasks: vec![t1, t2, t3],
        }
    }
    async fn post(&self, v: Value) -> reqwest::Response {
        self.client
            .post(&self.url)
            .bearer_auth("fixture-client")
            .header("x-session-id", "fixture-session")
            .body(v.to_string())
            .send()
            .await
            .unwrap()
    }
    async fn run(&self, scenario: &str) -> reqwest::Response {
        self.post(json!({"model":MODEL,"reasoning_effort":"medium","messages":[{"role":"user","content":scenario}]})).await
    }
    fn count(&self) -> usize {
        self.state.attempts.load(Ordering::SeqCst)
    }
    fn snap(&self) -> Value {
        self.app.metrics.snapshot(&self.app.pool)
    }
}
#[tokio::test]
async fn requested_identity_is_pinned_and_errors_are_still_enforced() {
    for scenario in [
        "mixed_labels",
        "missing_label",
        "limited",
        "invalid_choices",
        "unauth",
    ] {
        let rig = Rig::with_policy(stream_gateway::ModelPolicy::Requested("upstream".into())).await;
        let res = rig.run(scenario).await;
        assert_eq!(res.status(), 200);
        assert_eq!(res.headers()["x-llmdeploy-upstream-model"], "upstream");
        assert_eq!(res.headers()["x-llmdeploy-model-source"], "request");
        let raw = res.text().await.unwrap();
        assert!(!raw.contains("alternate") && !raw.contains("different"));
        if scenario == "mixed_labels" {
            assert_eq!(raw.matches("\"model\":\"fixture\"").count(), 3);
            assert!(raw.contains("first") && raw.contains("second") && raw.contains("[DONE]"));
        }
        if scenario == "missing_label" {
            let v: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(v["model"], MODEL);
        }
        let count = if matches!(scenario, "mixed_labels" | "missing_label") {
            1
        } else {
            2
        };
        assert_eq!(rig.count(), count);
        let snap = rig.snap();
        assert_eq!(snap["pool"]["lanes"][0]["mismatches"], 0);
        assert_eq!(snap["recent"][0]["done"], true);
    }
}

#[tokio::test]
async fn validate_then_commit() {
    for test in ["limited", "unauth", "bad_model", "bad_first"] {
        let r = Rig::new().await;
        let v = r.run(test).await;
        assert_eq!(v.status(), 200);
        assert_eq!(v.headers()["x-llmdeploy-backend"], "second");
        let body = v.text().await.unwrap();
        assert!(body.contains(MODEL));
        assert!(!body.contains("other"));
        assert_eq!(r.count(), 2);
        let snap = r.snap();
        assert_eq!(snap["pool"]["lanes"][0]["failures"], 1);
        assert_eq!(snap["recent"][0]["done"], true);
        assert_eq!(snap["recent"][0]["attempts"], 2);
        assert_eq!(snap["recent"][0]["route_reason"], "direct");
        let failure = match test {
            "limited" => "limited",
            "unauth" => "unauthorized",
            _ => "identity",
        };
        assert_eq!(
            snap["recent"][0]["failed_attempts"],
            json!([["first", failure]])
        );
        for private in [
            "fixture-client",
            "fixture-session",
            "fixture-first",
            "fixture-second",
            "reasoning_content",
        ] {
            assert!(!snap.to_string().contains(private));
        }
    }
}
#[tokio::test]
async fn errors_after_commit_never_trigger_a_second_attempt() {
    for test in ["broken", "post_error"] {
        let r = Rig::new().await;
        let v = r.run(test).await;
        assert!(v.bytes().await.is_err());
        assert_eq!(r.count(), 1);
        assert_eq!(r.state.legacy.load(Ordering::SeqCst), 0);
        assert_eq!(r.snap()["recent"][0]["stream_error"], true);
        assert_eq!(r.snap()["pool"]["lanes"][0]["active"], 0);
    }
}
#[tokio::test]
async fn release_on_completion_and_cancel() {
    let r = Rig::new().await;
    let a = r.run("hold").await;
    let b = r.run("hold").await;
    assert_eq!(r.snap()["active_count"], 2);
    let c = r.run("json").await;
    assert!(c.text().await.unwrap().contains("legacy"));
    assert_eq!(r.count(), 2);
    assert_eq!(r.snap()["recent"][0]["unavailable"]["busy"], 2);
    assert_eq!(r.snap()["recent"][0]["route_reason"], "no_lane");
    drop(a);
    for _ in 0..100 {
        if r.snap()["active_count"] == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(r.snap()["active_count"], 1);
    let d = r.run("json").await;
    assert_eq!(d.headers()["x-llmdeploy-backend"], "first");
    r.state.release.notify_waiters();
    assert!(b.text().await.unwrap().contains("[DONE]"));
    let snap = r.snap();
    assert_eq!(snap["active_count"], 0);
    assert_eq!(snap["recent"][0]["output_tokens"], 55);
    assert_eq!(snap["recent"][0]["input_tokens"], 5);
}
#[tokio::test]
async fn auth_budget_and_non_text_routing() {
    let r = Rig::new().await;
    let rejected = r.client.post(&r.url).send().await.unwrap();
    assert_eq!(rejected.status(), 401);
    let submit = |window: &str| {
        r.client
            .post(&r.url)
            .bearer_auth("fixture-client")
            .header(header::CONNECTION, request::WINDOW)
            .header(request::WINDOW, window)
            .body(json!({"model":"long","messages":[]}).to_string())
    };
    assert_eq!(submit("bad").send().await.unwrap().status(), 400);
    let reply = submit("42").send().await.unwrap().bytes().await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&reply).unwrap()["window"],
        "65537"
    );
    for payload in [
        json!({"model":MODEL,"messages":[{"content":[{"type":"image_url"}]}]}),
        json!({"model":MODEL,"messages":[],"max_tokens":65536}),
        json!({"model":MODEL,"messages":[],"prompt_embeds":[]}),
        json!({"model":"long","messages":[]}),
    ] {
        let v = r.post(payload.clone()).await;
        let val: Value = serde_json::from_slice(&v.bytes().await.unwrap()).unwrap();
        assert_eq!(val["legacy"], true);
        if payload["model"] == "long" {
            assert_eq!(val["window"], "65537")
        }
    }
    assert_eq!(r.count(), 0);
    std::fs::write(&r.file, b"{}").unwrap();
    assert_eq!(r.run("json").await.status(), 503);
}
