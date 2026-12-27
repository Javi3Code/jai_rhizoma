use rhizoma_ai::pacing::BatchPacer;
use std::{
    num::NonZeroU32,
    time::{Duration, Instant},
};

fn budget(rpm: u32) -> BatchPacer {
    BatchPacer::new(NonZeroU32::new(rpm).unwrap())
}

#[test]
fn separate_pools_and_exact_boundary() {
    let mut embed = budget(120);
    let mut rank = budget(60);
    let now = Instant::now();
    assert_eq!(embed.try_start(now), Ok(()));
    assert_eq!(rank.try_start(now), Ok(()));
    let next = now + Duration::from_millis(500);
    assert_eq!(
        embed.try_start(next - Duration::from_nanos(1)),
        Err(Duration::from_nanos(1))
    );
    assert_eq!(embed.try_start(next), Ok(()));
    assert_eq!(rank.try_start(next), Err(Duration::from_millis(500)));
    assert_eq!(embed.started(), 2);
    assert_eq!(rank.started(), 1);
}

#[test]
fn fractional_spacing_rounds_up_and_idle_time_does_not_bank_a_burst() {
    let mut p = budget(7);
    let t = Instant::now();
    p.try_start(t).unwrap();
    let later = t + Duration::from_secs(600);
    p.try_start(later).unwrap();
    assert_eq!(p.try_start(later), Err(Duration::from_nanos(8_571_428_572)));
}

#[test]
fn no_wait_rejects_before_call_and_keeps_provider_errors_intact() {
    let mut p = budget(1);
    let first = p.run(Duration::ZERO, || Err::<(), _>("offline"));
    assert_eq!(first, Ok(Err("offline")));
    let wait = p
        .run(Duration::ZERO, || panic!("must not dispatch"))
        .unwrap_err();
    assert!(wait > Duration::ZERO && wait <= Duration::from_secs(60));
    assert_eq!(p.started(), 1);
    assert_eq!(p.waited(), Duration::ZERO);
}

#[test]
fn provider_cooldown_can_extend_but_not_shorten_a_local_interval() {
    let mut p = budget(120);
    let t = Instant::now();
    p.try_start(t).unwrap();
    p.defer_for(t, Duration::from_secs(2));
    p.defer_for(t, Duration::from_millis(10));
    assert_eq!(
        p.try_start(t + Duration::from_secs(1)),
        Err(Duration::from_secs(1))
    );
    assert_eq!(p.try_start(t + Duration::from_secs(2)), Ok(()));
}

#[test]
fn accepted_wait_preserves_the_result_and_counts_only_local_time() {
    let mut p = budget(6000);
    let start = Instant::now();
    let delay = Duration::from_millis(50);
    p.defer_for(start, delay);
    assert_eq!(p.run(Duration::from_secs(1), || 42), Ok(42));
    assert_eq!(p.started(), 1);
    assert!(start.elapsed() >= delay);
    assert!(p.waited() > Duration::ZERO);
    assert!(p.waited() <= start.elapsed());
}

#[test]
fn a_delayed_hint_cannot_move_an_active_deadline_backwards() {
    let mut p = budget(60);
    let old = Instant::now();
    let start = old + Duration::from_secs(3);
    p.try_start(start).unwrap();
    p.defer_for(old, Duration::from_secs(2));
    assert_eq!(p.try_start(start), Err(Duration::from_secs(1)));
    p.defer_for(old, Duration::from_secs(5));
    assert_eq!(p.try_start(start), Err(Duration::from_secs(2)));
    assert_eq!(p.try_start(start + Duration::from_secs(2)), Ok(()));
}
