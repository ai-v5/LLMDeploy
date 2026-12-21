use crate::{
    admission::{Lease, Outcome},
    request,
    server::{Call, Gateway, ResponseGuard},
    wire::{self, Event, Source},
};
use axum::{
    body::Body,
    http::{HeaderMap, HeaderValue, header},
    response::Response,
};
use bytes::Bytes;
use serde_json::Value;
use std::{collections::HashSet, io, time::Duration};

/// Per-provider contract. Requested mode requires an explicit match to the
/// configured outbound model. An upstream's free-form response label is never
/// trusted as a public model ID or header value.
#[derive(Clone)]
pub enum ModelPolicy {
    Verified(Vec<String>),
    Requested(String),
}

/// API keys are runtime values. This type deliberately does not implement Debug.
pub struct Target {
    pub name: String,
    pub credential: String,
    pub policy: ModelPolicy,
    pub tier: usize,
    pub ceiling: usize,
}

enum Ready {
    Stream {
        source: Source,
        prefix: Vec<Bytes>,
        first: Value,
        raw: Bytes,
    },
    Json(Value),
}
struct Attempt {
    lease: Lease,
    ready: Ready,
    index: usize,
}

async fn open(
    client: &reqwest::Client,
    endpoint: &str,
    target: &Target,
    body: Bytes,
    idle: Duration,
) -> Result<Ready, Outcome> {
    let send = client
        .post(endpoint)
        .bearer_auth(&target.credential)
        .header(header::ACCEPT_ENCODING, "identity")
        .header(header::CONNECTION, "close")
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .send();
    let response = tokio::time::timeout(idle, send)
        .await
        .map_err(|_| Outcome::Transport)?
        .map_err(|_| Outcome::Transport)?;
    match response.status().as_u16() {
        200 => (),
        429 => return Err(Outcome::Limited),
        401 | 403 => return Err(Outcome::Unauthorized),
        400 | 413 | 422 => return Err(Outcome::Rejected),
        _ => return Err(Outcome::Transport),
    }
    let content = wire::header_str(response.headers(), "content-type")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut source = Source::new(response, idle);
    if content.contains("text/event-stream") {
        let mut prefix = Vec::new();
        let mut n = 0;
        for _ in 0..32 {
            let raw = source.line().await?.ok_or(Outcome::Incomplete)?;
            n += raw.len();
            if n > 1024 * 1024 {
                return Err(Outcome::Incomplete);
            }
            match wire::event(&raw)? {
                Event::Other => prefix.push(raw),
                Event::Done => return Err(Outcome::Incomplete),
                Event::Data(first) => {
                    wire::valid(&first, &target.policy)?;
                    return Ok(Ready::Stream {
                        source,
                        prefix,
                        first,
                        raw,
                    });
                }
            }
        }
        Err(Outcome::Incomplete)
    } else if content.contains("application/json") {
        let v = source.json().await?;
        wire::valid(&v, &target.policy)?;
        Ok(Ready::Json(v))
    } else {
        Err(Outcome::Incomplete)
    }
}

impl Gateway {
    pub(crate) async fn try_pool(
        &self,
        call: &Call,
        value: &mut Value,
        guard: &mut ResponseGuard,
    ) -> Result<Response, u16> {
        request::rewrite(value, &self.routes.upstream_model);
        let bytes: Bytes = serde_json::to_vec(value).map_err(|_| 400u16)?.into();
        let mut excluded = HashSet::new();
        let mut cause = 429;
        let attempt = loop {
            let mut lease = match self.pool.try_acquire(&call.model, &excluded) {
                Ok(lease) => lease,
                Err(blocked) => {
                    if blocked.draining {
                        cause = 503;
                    }
                    if let Some(t) = &guard.track {
                        t.unavailable(blocked);
                    }
                    return Err(cause);
                }
            };
            let index = lease.index();
            excluded.insert(index);
            let target = &self.targets[index];
            if let Some(t) = &guard.track {
                t.route("direct");
                t.candidate(&target.name);
            }
            match open(
                &self.client,
                &self.endpoint,
                target,
                bytes.clone(),
                self.idle,
            )
            .await
            {
                Ok(ready) => {
                    break Attempt {
                        lease,
                        ready,
                        index,
                    };
                }
                Err(outcome) => {
                    lease.finish(outcome, None);
                    if let Some(t) = &guard.track {
                        t.failed_attempt(&target.name, outcome);
                    }
                    if outcome == Outcome::Rejected {
                        if let Some(t) = &guard.track {
                            t.route("rejected");
                        }
                        return Err(400);
                    }
                    if outcome != Outcome::Limited {
                        cause = 502;
                    }
                }
            }
        };
        let Attempt {
            mut lease,
            ready,
            index,
        } = attempt;
        let target = &self.targets[index];
        let policy = target.policy.clone();
        let served = if self.routes.auto_short.contains(&call.model) {
            &self.routes.short_name
        } else {
            &call.model
        };
        let model = match &policy {
            ModelPolicy::Requested(name) => name.as_str(),
            ModelPolicy::Verified(_) => match &ready {
                Ready::Stream { first, .. } => &first["model"],
                Ready::Json(v) => &v["model"],
            }
            .as_str()
            .ok_or(502u16)?,
        };
        let mut headers = HeaderMap::new();
        wire::add(&mut headers, wire::BACKEND, &target.name);
        wire::add(&mut headers, wire::SERVED, served);
        wire::add(&mut headers, wire::UPSTREAM, model);
        if matches!(policy, ModelPolicy::Requested(_)) {
            wire::add(&mut headers, "x-llmdeploy-model-source", "request");
        }
        if let Some(t) = &guard.track {
            t.headers(200, &target.name, Some(served));
        }
        let alias = call.model.clone();
        let body = match ready {
            Ready::Json(mut v) => {
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                v["model"] = alias.into();
                let out = serde_json::to_vec(&v).map_err(|_| 502u16)?;
                if let Some(t) = &guard.track {
                    t.event(&v, false);
                }
                lease.finish(Outcome::Completed, None);
                let mut held = guard.take();
                let mut output = Bytes::from(out);
                // Keep request and byte permits until the body is drained or
                // dropped. Bounded chunks let HTTP backpressure reach us.
                Body::from_stream(async_stream::stream! {
                    while !output.is_empty() {
                        let chunk=output.split_to(output.len().min(65536));
                        if let Some(t)=&held.track {t.bytes(chunk.len());}
                        yield Ok::<Bytes,io::Error>(chunk);
                    }
                    if let Some(t)=&mut held.track {t.done(); t.finish(200,false);}
                })
            }
            Ready::Stream {
                mut source,
                prefix,
                mut first,
                raw,
            } => {
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
                let mut held = guard.take();
                let stream = async_stream::stream! {
                    for line in prefix{
                        if let Some(t)=&held.track{t.bytes(line.len())}
                        yield Ok::<Bytes,io::Error>(line);
                    }
                    if let Some(t)=&held.track{t.event(&first,true)}
                    let initial=wire::alias_line(&mut first,&alias,&raw);
                    if let Some(t)=&held.track{t.bytes(initial.len())}
                    yield Ok(initial);
                    let mut done=false;
                    let result=loop{
                        let line=match source.line().await{
                            Ok(Some(line))=>line,
                            Ok(None) if done=>break Outcome::Completed,
                            Ok(None)=>break Outcome::Incomplete,
                            Err(e)=>break e,
                        };
                        let output=match wire::event(&line){
                            Ok(Event::Data(mut v))=>{
                                if done{break Outcome::Incomplete}
                                if let Err(e)=wire::valid(&v,&policy){break e}
                                if let Some(t)=&held.track{t.event(&v,true);}
                                wire::alias_line(&mut v,&alias,&line)
                            }
                            Ok(Event::Done)=>{
                                done=true;
                                if let Some(t)=&held.track{t.done()}
                                // A downstream can close as soon as the terminal marker
                                // arrives. Keep holding the lease, but preserve this
                                // completed provider sample even if EOF isn't polled.
                                lease.finish(Outcome::Completed,held.track.as_ref().and_then(|t|t.upstream_rate()));
                                line
                            }
                            Ok(Event::Other)=>line,
                            Err(e)=>break e,
                        };
                        if let Some(t)=&held.track{t.bytes(output.len())}
                        yield Ok(output);
                    };
                    let failed=result!=Outcome::Completed;
                    let rate=held.track.as_mut().and_then(|t|t.finish(200,failed));
                    lease.finish(result,rate);
                    if failed{yield Err(io::Error::other("incomplete upstream stream"));}
                };
                Body::from_stream(stream)
            }
        };
        let mut response = Response::new(body);
        *response.headers_mut() = headers;
        Ok(response)
    }
}
