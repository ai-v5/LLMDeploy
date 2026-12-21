//! A single lock covers quota changes, reservation transfer and admission.
//! No lock is held across network I/O.
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashSet, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// The previous owner is still admitting traffic.
    Relay,
    /// New local admissions must account for outstanding relay requests.
    Native,
    /// Only the independent fallback is available to new requests.
    Drain,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    Ordered,
    Decode,
}

#[derive(Clone, Debug)]
pub struct Lane {
    pub name: String,
    pub ceiling: usize,
    pub tier: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub generation: u64,
    pub mode: Mode,
    pub policy: Policy,
    /// Complete map, including deliberately disabled lanes (limit zero).
    pub limits: std::collections::BTreeMap<String, usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    Cancelled,
    Limited,
    Unauthorized,
    Identity,
    Transport,
    Incomplete,
    Rejected,
}

/// Mutually exclusive counts of lanes at the actual admission decision.
/// They are not inferred from a later monitoring snapshot.
#[derive(Default, Debug, Serialize)]
pub struct Unavailable {
    pub busy: usize,
    pub cooling: usize,
    pub reserved: usize,
    pub attempted: usize,
    pub disabled: usize,
    pub draining: bool,
}
impl Outcome {
    fn delay(self) -> u64 {
        match self {
            Self::Limited | Self::Identity => 30,
            Self::Unauthorized => 300,
            Self::Transport | Self::Incomplete => 5,
            _ => 0,
        }
    }
}

#[derive(Clone)]
pub struct Pool(Arc<Mutex<Inner>>);
struct Inner {
    config: Settings,
    lanes: Vec<Slot>,
    uncertain: usize,
    orphaned: usize,
    allocations: u64,
    relay_epoch: u64,
    cursor: usize,
}
struct Slot {
    lane: Lane,
    local: usize,
    previous: usize,
    orphaned: usize,
    peak: usize,
    admitted: u64,
    completed: u64,
    cancelled: u64,
    failures: u64,
    rate_limits: u64,
    mismatches: u64,
    denied: u64,
    broken_streams: u64,
    until: Instant,
    samples: VecDeque<(Instant, String, f64)>,
}

#[derive(Serialize)]
pub struct Snapshot {
    pub config: Settings,
    pub unassigned_previous: usize,
    pub unassigned_cancelled: usize,
    pub relay_epoch: u64,
    pub lanes: Vec<LaneView>,
}
#[derive(Serialize)]
pub struct LaneView {
    pub name: String,
    pub capacity: usize,
    pub active: usize,
    pub previous: usize,
    pub previous_cancelled: usize,
    pub available: usize,
    pub peak: usize,
    pub admitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failures: u64,
    pub rate_limits: u64,
    pub mismatches: u64,
    pub denied: u64,
    pub broken_streams: u64,
    pub cooldown_s: f64,
    pub median_tok_s: Option<f64>,
    pub samples: usize,
}

pub enum Admission {
    Relay(Option<Reservation>),
    Native,
    Drain,
}

/// A relay request might still retry on another lane until its response commits.
pub struct Reservation {
    pool: Pool,
    known: Option<usize>,
    abandoned: bool,
}
impl Reservation {
    /// Disconnection proves nothing about when the previous worker stopped.
    /// Quarantine its quota until the deployment controller proves it idle.
    pub fn quarantine(mut self) {
        self.abandoned = true;
    }
    /// Unknown or missing backend labels retain the conservative reservation.
    pub fn committed(&mut self, backend: &str) {
        if self.known.is_some() {
            return;
        }
        let mut p = self.pool.lock();
        if let Some(i) = p.lanes.iter().position(|x| x.lane.name == backend) {
            p.uncertain -= 1;
            p.lanes[i].previous += 1;
            self.known = Some(i);
        }
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut p = self.pool.lock();
        if let Some(i) = self.known {
            if self.abandoned {
                p.lanes[i].orphaned += 1;
            } else {
                p.lanes[i].previous -= 1
            }
        } else {
            if self.abandoned {
                p.orphaned += 1;
            } else {
                p.uncertain -= 1
            }
        }
    }
}

pub struct Lease {
    pool: Pool,
    index: usize,
    model: String,
    result: Outcome,
    sample: Option<f64>,
}
impl Lease {
    pub fn index(&self) -> usize {
        self.index
    }
    pub fn finish(&mut self, result: Outcome, rate: Option<f64>) {
        self.result = result;
        self.sample = rate.filter(|r| r.is_finite() && *r > 0. && *r <= 10000.);
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut p = self.pool.lock();
        let s = &mut p.lanes[self.index];
        s.local -= 1;
        let now = Instant::now();
        match self.result {
            Outcome::Completed => {
                s.completed += 1;
                if let Some(r) = self.sample {
                    s.samples
                        .push_back((now, std::mem::take(&mut self.model), r));
                    if s.samples.len() > 128 {
                        s.samples.pop_front();
                    }
                }
            }
            Outcome::Cancelled => s.cancelled += 1,
            failure => {
                s.failures += 1;
                match failure {
                    Outcome::Limited => s.rate_limits += 1,
                    Outcome::Identity => s.mismatches += 1,
                    Outcome::Unauthorized => s.denied += 1,
                    Outcome::Incomplete => s.broken_streams += 1,
                    _ => (),
                }
                s.until = s.until.max(now + Duration::from_secs(failure.delay()));
            }
        }
    }
}
impl Slot {
    fn score(&self, model: Option<&str>, now: Instant) -> (Option<f64>, usize) {
        let mut v: Vec<f64> = self
            .samples
            .iter()
            .rev()
            .take_while(|(t, _, _)| now.duration_since(*t).as_secs() < 1800)
            .filter(|(_, m, _)| model.is_none_or(|wanted| m == wanted))
            .take(20)
            .map(|(_, _, r)| *r)
            .collect();
        if v.len() < 3 && model.is_some() {
            return self.score(None, now);
        }
        v.sort_by(f64::total_cmp);
        let n = v.len();
        ((n >= 3).then(|| (v[(n - 1) / 2] + v[n / 2]) / 2.), n)
    }
}

impl Pool {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn new(lanes: Vec<Lane>, config: Settings) -> Result<Self, &'static str> {
        let names: HashSet<_> = lanes.iter().map(|s| s.name.as_str()).collect();
        if names.len() != lanes.len()
            || lanes.is_empty()
            || lanes.iter().any(|x| x.name.is_empty() || x.ceiling == 0)
        {
            return Err("invalid lanes");
        }
        let lanes = lanes
            .into_iter()
            .map(|lane| Slot {
                lane,
                local: 0,
                previous: 0,
                orphaned: 0,
                peak: 0,
                admitted: 0,
                completed: 0,
                cancelled: 0,
                failures: 0,
                rate_limits: 0,
                mismatches: 0,
                denied: 0,
                broken_streams: 0,
                until: Instant::now(),
                samples: VecDeque::new(),
            })
            .collect();
        let p = Inner {
            config,
            lanes,
            uncertain: 0,
            orphaned: 0,
            allocations: 0,
            relay_epoch: 0,
            cursor: 0,
        };
        p.validate(&p.config)?;
        Ok(Self(Arc::new(Mutex::new(p))))
    }
    pub fn apply(&self, next: Settings) -> Result<(), &'static str> {
        self.apply_when_ready(next, usize::MAX)
    }
    /// A deployment can defer activation on heavy unassigned legacy traffic
    /// without pausing new requests. Check and transition under the same lock.
    pub fn apply_when_ready(
        &self,
        next: Settings,
        max_uncertain: usize,
    ) -> Result<(), &'static str> {
        let mut p = self.lock();
        p.validate(&next)?;
        if next.generation <= p.config.generation {
            return Err("stale generation");
        }
        if next.mode == Mode::Relay && p.lanes.iter().any(|s| s.local != 0) {
            return Err("local requests must finish before handback");
        }
        if p.config.mode == Mode::Relay
            && next.mode == Mode::Native
            && p.uncertain - p.orphaned > max_uncertain
        {
            return Err("waiting for legacy response headers");
        }
        p.config = next;
        Ok(())
    }
    pub fn start(&self, may_use_pool: bool) -> Admission {
        let mut p = self.lock();
        match p.config.mode {
            Mode::Relay => Admission::Relay(may_use_pool.then(|| {
                p.relay_epoch += 1;
                p.uncertain += 1;
                Reservation {
                    pool: self.clone(),
                    known: None,
                    abandoned: false,
                }
            })),
            Mode::Native => Admission::Native,
            Mode::Drain => Admission::Drain,
        }
    }
    /// Atomically apply an independently verified idle handover. The caller
    /// must check the previous workers and all ingress paths for outstanding
    /// work, bracketing that proof with this process's relay epoch.
    pub fn promote_idle(&self, next: Settings, epoch: u64) -> Result<(), &'static str> {
        let mut p = self.lock();
        p.validate(&next)?;
        if p.config.mode != Mode::Relay
            || next.mode != Mode::Native
            || next.generation
                != p.config
                    .generation
                    .checked_add(1)
                    .ok_or("generation exhausted")?
            || epoch != p.relay_epoch
            || p.uncertain != p.orphaned
            || p.lanes
                .iter()
                .any(|s| s.previous != s.orphaned || s.local != 0)
        {
            return Err("idle proof stale or work remains");
        }
        p.clear_orphans();
        p.config = next;
        Ok(())
    }
    pub fn acquire(&self, model: &str, excluded: &HashSet<usize>) -> Option<Lease> {
        self.try_acquire(model, excluded).ok()
    }
    pub fn try_acquire(
        &self,
        model: &str,
        excluded: &HashSet<usize>,
    ) -> Result<Lease, Unavailable> {
        let mut p = self.lock();
        if p.config.mode != Mode::Native {
            return Err(Unavailable {
                draining: true,
                ..Default::default()
            });
        }
        let now = Instant::now();
        let n = p.lanes.len();
        let policy = p.config.policy;
        let selected = p
            .lanes
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                !excluded.contains(i)
                    && now >= s.until
                    && s.local + s.previous + p.uncertain < p.config.limits[&s.lane.name]
            })
            .min_by_key(|(i, s)| {
                let rr = (*i + n - p.cursor) % n;
                match policy {
                    Policy::Ordered => (1, s.lane.tier, 0, rr),
                    Policy::Decode => {
                        let (rate, _) = s.score(Some(model), now);
                        let stale = s
                            .samples
                            .back()
                            .is_none_or(|(t, _, _)| now.duration_since(*t).as_secs() > 300);
                        let explore = s.local + s.previous == 0
                            && (rate.is_none() || stale)
                            && p.allocations % 32 == 31;
                        (
                            usize::from(!explore),
                            0,
                            -((rate.unwrap_or_default() * 1000.) as i64),
                            rr,
                        )
                    }
                }
            })
            .map(|(i, _)| i)
            .ok_or_else(|| {
                let mut reason = Unavailable::default();
                for (i, s) in p.lanes.iter().enumerate() {
                    let cap = p.config.limits[&s.lane.name];
                    if excluded.contains(&i) {
                        reason.attempted += 1
                    } else if cap == 0 {
                        reason.disabled += 1
                    } else if now < s.until {
                        reason.cooling += 1
                    } else if s.local >= cap {
                        reason.busy += 1
                    } else {
                        reason.reserved += 1
                    }
                }
                reason
            })?;
        p.cursor = (selected + 1) % n;
        p.allocations += 1;
        let s = &mut p.lanes[selected];
        s.local += 1;
        s.admitted += 1;
        s.peak = s.peak.max(s.local + s.previous);
        Ok(Lease {
            pool: self.clone(),
            index: selected,
            model: model.into(),
            result: Outcome::Cancelled,
            sample: None,
        })
    }
    /// Requires an external, generation-bound proof that no previous worker
    /// still owns a connection. Refuse while any live reservation remains.
    pub fn confirm_previous_idle(&self, generation: u64) -> Result<(), &'static str> {
        let mut p = self.lock();
        if p.config.generation != generation
            || p.config.mode != Mode::Native
            || p.orphaned != p.uncertain
            || p.lanes.iter().any(|s| s.orphaned != s.previous)
        {
            return Err("old workers still active or generation changed");
        }
        p.clear_orphans();
        Ok(())
    }
    pub fn snapshot(&self) -> Snapshot {
        let p = self.lock();
        let now = Instant::now();
        Snapshot {
            config: p.config.clone(),
            unassigned_previous: p.uncertain,
            unassigned_cancelled: p.orphaned,
            relay_epoch: p.relay_epoch,
            lanes: p
                .lanes
                .iter()
                .map(|s| {
                    let capacity = p.config.limits[&s.lane.name];
                    let (median_tok_s, samples) = s.score(None, now);
                    LaneView {
                        name: s.lane.name.clone(),
                        capacity,
                        active: s.local,
                        previous: s.previous,
                        previous_cancelled: s.orphaned,
                        available: if now < s.until || p.config.mode != Mode::Native {
                            0
                        } else {
                            capacity.saturating_sub(s.local + s.previous + p.uncertain)
                        },
                        peak: s.peak,
                        admitted: s.admitted,
                        completed: s.completed,
                        cancelled: s.cancelled,
                        failures: s.failures,
                        rate_limits: s.rate_limits,
                        mismatches: s.mismatches,
                        denied: s.denied,
                        broken_streams: s.broken_streams,
                        cooldown_s: s.until.saturating_duration_since(now).as_secs_f64(),
                        median_tok_s,
                        samples,
                    }
                })
                .collect(),
        }
    }
}
impl Inner {
    fn clear_orphans(&mut self) {
        self.orphaned = 0;
        self.uncertain = 0;
        for lane in &mut self.lanes {
            lane.orphaned = 0;
            lane.previous = 0;
        }
    }
    fn validate(&self, next: &Settings) -> Result<(), &'static str> {
        if next.limits.len() != self.lanes.len()
            || self.lanes.iter().any(|s| {
                next.limits
                    .get(&s.lane.name)
                    .is_none_or(|cap| *cap > s.lane.ceiling)
            })
        {
            return Err("invalid limits");
        }
        Ok(())
    }
}
