use std::{
    collections::HashSet,
    sync::{Arc, Barrier},
    thread,
};
use stream_gateway::admission::{Admission, Lane, Mode, Outcome, Policy, Pool, Settings};

fn config(mode: Mode, gen_id: u64) -> Settings {
    Settings {
        generation: gen_id,
        mode,
        policy: Policy::Ordered,
        limits: [("primary".into(), 2), ("second".into(), 1)]
            .into_iter()
            .collect(),
    }
}
fn pool(mode: Mode) -> Pool {
    let lanes = vec![
        Lane {
            name: "primary".into(),
            ceiling: 2,
            tier: 0,
        },
        Lane {
            name: "second".into(),
            ceiling: 1,
            tier: 1,
        },
    ];
    Pool::new(lanes, config(mode, 1)).unwrap()
}

#[test]
fn concurrent_borrowers_cannot_overbook() {
    let pool = pool(Mode::Native);
    let barrier = Arc::new(Barrier::new(25));
    let mut tasks = Vec::new();
    for _ in 0..24 {
        let (p, b) = (pool.clone(), barrier.clone());
        tasks.push(thread::spawn(move || {
            let lease = p.acquire("demo", &HashSet::new());
            b.wait();
            b.wait();
            lease.map(|l| l.index())
        }));
    }
    barrier.wait();
    let snapshot = pool.snapshot();
    barrier.wait();
    let borrowed = tasks
        .into_iter()
        .filter_map(|t| t.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(borrowed.len(), 3);
    assert_eq!(snapshot.lanes[0].active, 2);
    assert_eq!(snapshot.lanes[1].active, 1);
    assert!(pool.snapshot().lanes.iter().all(|l| l.active == 0));
}

#[test]
fn idle_proof_cannot_outlive_a_new_admission_or_clear_live_work() {
    let p = pool(Mode::Relay);
    let Admission::Relay(Some(mut old)) = p.start(true) else {
        panic!()
    };
    old.committed("primary");
    let observed = p.snapshot().relay_epoch;
    assert!(p.promote_idle(config(Mode::Native, 2), observed).is_err());
    old.quarantine();
    let Admission::Relay(Some(another)) = p.start(true) else {
        panic!()
    };
    another.quarantine();
    assert!(p.promote_idle(config(Mode::Native, 2), observed).is_err());
    let current = p.snapshot().relay_epoch;
    assert!(p.promote_idle(config(Mode::Native, 3), current).is_err());
    assert_eq!(p.snapshot().unassigned_cancelled, 1);
    p.promote_idle(config(Mode::Native, 2), current).unwrap();
    let view = p.snapshot();
    assert_eq!(view.unassigned_cancelled, 0);
    assert!(view.lanes.iter().all(|s| s.available == s.capacity));
    assert!(p.promote_idle(config(Mode::Native, 3), current).is_err());
}

#[test]
fn abandoned_legacy_work_stays_reserved_until_independent_confirmation() {
    let p = pool(Mode::Relay);
    let Admission::Relay(Some(mut known)) = p.start(true) else {
        panic!()
    };
    known.committed("primary");
    known.quarantine();
    let Admission::Relay(Some(pending)) = p.start(true) else {
        panic!()
    };
    assert!(p.apply_when_ready(config(Mode::Native, 2), 0).is_err());
    p.apply_when_ready(config(Mode::Native, 2), 1).unwrap();
    assert!(p.confirm_previous_idle(2).is_err());
    pending.quarantine();
    assert!(p.acquire("demo", &HashSet::new()).is_none());
    assert!(p.confirm_previous_idle(1).is_err());
    assert_eq!(p.snapshot().unassigned_cancelled, 1);
    p.confirm_previous_idle(2).unwrap();
    assert_eq!(p.snapshot().lanes[0].available, 2);
    assert_eq!(p.snapshot().lanes[1].available, 1);
}

#[test]
fn handoff_with_pending_and_committed_requests() {
    let p = pool(Mode::Relay);
    let Admission::Relay(Some(mut a)) = p.start(true) else {
        panic!()
    };
    let Admission::Relay(Some(mut b)) = p.start(true) else {
        panic!()
    };
    a.committed("unverified");
    assert_eq!(p.snapshot().unassigned_previous, 2);
    p.apply(config(Mode::Native, 2)).unwrap();
    assert!(p.acquire("demo", &HashSet::new()).is_none());
    a.committed("primary");
    b.committed("second");
    let held = p.acquire("demo", &HashSet::new()).unwrap();
    assert_eq!(held.index(), 0);
    assert!(p.acquire("demo", &HashSet::new()).is_none());
    drop(b);
    let also = p.acquire("demo", &HashSet::new()).unwrap();
    assert_eq!(also.index(), 1);
    drop(a);
    p.apply(config(Mode::Drain, 3)).unwrap();
    assert!(p.acquire("demo", &HashSet::new()).is_none());
    assert!(p.apply(config(Mode::Relay, 4)).is_err());
    drop((held, also));
    p.apply(config(Mode::Relay, 4)).unwrap();
    assert!(
        p.snapshot()
            .lanes
            .iter()
            .all(|l| l.active == 0 && l.previous == 0)
    );
}

#[test]
fn shrink_never_revokes_and_invalid_update_is_atomic() {
    let p = pool(Mode::Native);
    let none = HashSet::new();
    let a = p.acquire("demo", &none).unwrap();
    let b = p.acquire("demo", &none).unwrap();
    let mut bad = config(Mode::Native, 2);
    bad.limits.insert("primary".into(), 3);
    assert!(p.apply(bad).is_err());
    assert_eq!(p.snapshot().config.generation, 1);
    let mut small = config(Mode::Native, 2);
    small.limits.insert("primary".into(), 1);
    p.apply(small.clone()).unwrap();
    assert!(p.apply(small).is_err());
    assert_eq!(p.snapshot().lanes[0].active, 2);
    assert_eq!(p.acquire("demo", &none).unwrap().index(), 1);
    drop(a);
    assert_eq!(p.acquire("demo", &none).unwrap().index(), 1);
    drop(b);
    assert_eq!(p.acquire("demo", &none).unwrap().index(), 0);
}

#[test]
fn decode_policy_respects_confidence_and_cooldown() {
    let p = pool(Mode::Native);
    let mut next = config(Mode::Native, 2);
    next.policy = Policy::Decode;
    p.apply(next).unwrap();
    for i in 0..2 {
        for _ in 0..3 {
            let mut lease = p.acquire("demo", &HashSet::from([1 - i])).unwrap();
            lease.finish(Outcome::Completed, Some(5. + 10. * i as f64));
        }
    }
    let mut lease = p.acquire("demo", &HashSet::new()).unwrap();
    assert_eq!(lease.index(), 1);
    lease.finish(Outcome::Limited, None);
    drop(lease);
    assert_eq!(p.snapshot().lanes[1].rate_limits, 1);
    assert_eq!(p.acquire("other", &HashSet::new()).unwrap().index(), 0);
}
