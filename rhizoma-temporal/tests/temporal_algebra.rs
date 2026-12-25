use rhizoma_domain::{BiTemporal, Granularity, TimeRange, Timestamp};
use rhizoma_temporal::{
    ChangeClass, TemporalVersion, as_of_reconstruct, classify_change, contains, decay,
    decay_by_age, decay_factor, overlaps, succession_chain, valid_at,
};

fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

fn range(start: Option<i64>, end: Option<i64>, granularity: Granularity) -> TimeRange {
    TimeRange::new(
        start.map(ts),
        end.map(ts),
        granularity,
    )
    .expect("valid range")
}

fn version(
    version_no: u32,
    value: &str,
    record_time: i64,
    invalidated_at: Option<i64>,
    event_time: Option<TimeRange>,
) -> TemporalVersion {
    let mut temporal = BiTemporal::new(ts(record_time));
    if let Some(event_time) = event_time {
        temporal = temporal.with_event_time(event_time);
    }
    if let Some(at) = invalidated_at {
        temporal = temporal.invalidate(ts(at)).expect("monotonic invalidation");
    }
    TemporalVersion::new(version_no, value, temporal)
}

#[test]
fn validity_algebra_wraps_domain_half_open_and_record_windows() {
    let window = range(Some(10), Some(20), Granularity::Second);
    assert!(contains(&window, ts(10)));
    assert!(contains(&window, ts(19)));
    assert!(!contains(&window, ts(20)));
    assert!(!contains(&window, ts(9)));

    let touching = range(Some(20), Some(30), Granularity::Second);
    let overlapping = range(Some(15), Some(25), Granularity::Second);
    assert!(!overlaps(&window, &touching));
    assert!(!overlaps(&touching, &window));
    assert!(overlaps(&window, &overlapping));
    assert!(overlaps(&overlapping, &window));

    let temporal = BiTemporal::new(ts(100));
    assert!(!valid_at(&temporal, ts(99)));
    assert!(valid_at(&temporal, ts(100)));
    let closed = temporal.invalidate(ts(200)).expect("invalidate");
    assert!(valid_at(&closed, ts(199)));
    assert!(!valid_at(&closed, ts(200)));
}

#[test]
fn three_change_fact_evolution_reconstructs_each_state() {
    let event_v1 = range(Some(0), Some(100), Granularity::Second);
    let event_v2 = range(Some(100), Some(200), Granularity::Second);
    let event_v3 = range(Some(200), None, Granularity::Second);
    let v1 = version(1, "Paris", 10, Some(110), Some(event_v1));
    let v2 = version(2, "Lyon", 110, Some(210), Some(event_v2));
    let v3 = version(3, "Marseille", 210, None, Some(event_v3));
    let history = vec![v1.clone(), v2.clone(), v3.clone()];

    assert_eq!(as_of_reconstruct(&history, 5), None);
    assert_eq!(as_of_reconstruct(&history, 10), Some(&v1));
    assert_eq!(as_of_reconstruct(&history, 109), Some(&v1));
    assert_eq!(as_of_reconstruct(&history, 110), Some(&v2));
    assert_eq!(as_of_reconstruct(&history, 209), Some(&v2));
    assert_eq!(as_of_reconstruct(&history, 210), Some(&v3));
    assert_eq!(as_of_reconstruct(&history, 100_000), Some(&v3));

    let shuffled = vec![v3.clone(), v1.clone(), v2.clone()];
    let chain = succession_chain(&shuffled);
    assert_eq!(chain, vec![&v1, &v2, &v3]);

    assert_eq!(classify_change(&v1, &v2), ChangeClass::Succession);
    assert_eq!(classify_change(&v2, &v3), ChangeClass::Succession);
}

#[test]
fn late_correction_keeps_the_old_state_until_the_correction_is_recorded() {
    let event = range(Some(900), Some(1000), Granularity::Second);
    let wrong = version(1, "Madrid", 2_000, Some(5_000), Some(event));
    let corrected = version(2, "Barcelona", 5_000, None, Some(event));
    let history = vec![wrong.clone(), corrected.clone()];

    assert_eq!(as_of_reconstruct(&history, 1_999), None);
    assert_eq!(as_of_reconstruct(&history, 2_000), Some(&wrong));
    assert_eq!(as_of_reconstruct(&history, 4_999), Some(&wrong));
    assert_eq!(as_of_reconstruct(&history, 5_000), Some(&corrected));
    assert_eq!(as_of_reconstruct(&history, 10_000), Some(&corrected));

    assert_eq!(classify_change(&wrong, &corrected), ChangeClass::Correction);
    assert_eq!(
        ChangeClass::Correction.conflict_verdict(),
        rhizoma_domain::ConflictVerdict::TemporalChange
    );
}

#[test]
fn no_data_periods_reconstruct_to_none() {
    let v1 = version(
        1,
        "alpha",
        100,
        Some(200),
        Some(range(Some(0), Some(100), Granularity::Second)),
    );
    let v2 = version(
        2,
        "beta",
        300,
        None,
        Some(range(Some(200), Some(300), Granularity::Second)),
    );
    let history = vec![v1.clone(), v2.clone()];

    assert_eq!(as_of_reconstruct(&[], 100), None);
    assert_eq!(as_of_reconstruct(&history, 99), None);
    assert_eq!(as_of_reconstruct(&history, 100), Some(&v1));
    assert_eq!(as_of_reconstruct(&history, 199), Some(&v1));
    assert_eq!(as_of_reconstruct(&history, 200), None);
    assert_eq!(as_of_reconstruct(&history, 299), None);
    assert_eq!(as_of_reconstruct(&history, 300), Some(&v2));
}

#[test]
fn as_of_boundaries_are_inclusive_at_record_time_and_exclusive_at_invalidation() {
    let v = version(1, "state", 1_000, Some(2_000), None);
    let history = vec![v.clone()];

    assert_eq!(as_of_reconstruct(&history, 999), None);
    assert_eq!(as_of_reconstruct(&history, 1_000), Some(&v));
    assert_eq!(as_of_reconstruct(&history, 1_999), Some(&v));
    assert_eq!(as_of_reconstruct(&history, 2_000), None);
    assert_eq!(as_of_reconstruct(&history, i64::MIN), None);
    assert_eq!(as_of_reconstruct(&history, i64::MAX), None);

    let open = version(2, "open", 10, None, None);
    let open_history = vec![open.clone()];
    assert_eq!(as_of_reconstruct(&open_history, i64::MAX), Some(&open));
}

#[test]
fn classification_table_covers_succession_contradiction_and_correction() {
    let past_event = range(Some(0), Some(100), Granularity::Second);
    let next_event = range(Some(100), Some(200), Granularity::Second);
    let overlapping_event = range(Some(50), Some(150), Granularity::Second);
    let point_past = TimeRange::point(ts(50));

    // Disjoint event time with ordered record time: temporal evolution.
    let prev = version(1, "old", 100, Some(200), Some(past_event));
    let next = version(2, "new", 200, None, Some(next_event));
    assert_eq!(classify_change(&prev, &next), ChangeClass::Succession);

    // Half-open boundaries touching do not overlap: still succession.
    let prev_open_end = version(1, "old", 100, Some(200), Some(past_event));
    let next_touch = version(2, "new", 200, None, Some(past_event));
    let disjoint_touch = version(
        3,
        "newer",
        200,
        None,
        Some(range(Some(100), Some(150), Granularity::Second)),
    );
    assert_eq!(
        classify_change(&prev_open_end, &disjoint_touch),
        ChangeClass::Succession
    );
    assert_eq!(classify_change(&prev, &next_touch), ChangeClass::Correction);

    // Same event time while the previous version is still open: contradiction.
    let concurrent_prev = version(1, "A", 100, None, Some(past_event));
    let concurrent_next = version(2, "B", 150, None, Some(past_event));
    assert_eq!(
        classify_change(&concurrent_prev, &concurrent_next),
        ChangeClass::Contradiction
    );

    // Overlapping record validity windows: contradiction even if later closed.
    let closed_late = version(1, "A", 100, Some(300), Some(past_event));
    let inside = version(2, "B", 200, None, Some(overlapping_event));
    assert_eq!(
        classify_change(&closed_late, &inside),
        ChangeClass::Contradiction
    );

    // Closed version followed by a correction of the same past event.
    let corrected = version(2, "B", 300, None, Some(past_event));
    assert_eq!(
        classify_change(&closed_late, &corrected),
        ChangeClass::Correction
    );

    // Point event in the past after supersession is a late correction.
    let prev_point = version(1, "A", 100, Some(300), Some(point_past));
    let next_point = version(2, "B", 300, None, Some(point_past));
    assert_eq!(
        classify_change(&prev_point, &next_point),
        ChangeClass::Correction
    );

    // Identical value is never an incompatible claim.
    let same_prev = version(1, "A", 100, Some(200), Some(past_event));
    let same_next = version(2, "A", 200, None, Some(past_event));
    assert_eq!(
        classify_change(&same_prev, &same_next),
        ChangeClass::Succession
    );

    // Missing event time: ordered supersession is temporal evolution.
    let no_time_prev = version(1, "A", 100, Some(200), None);
    let no_time_next = version(2, "B", 200, None, None);
    assert_eq!(
        classify_change(&no_time_prev, &no_time_next),
        ChangeClass::Succession
    );

    // Event time still ahead of record time: temporal evolution, not a correction.
    let future_event = range(Some(500), Some(600), Granularity::Second);
    let future_prev = version(1, "A", 100, Some(200), Some(future_event));
    let future_next = version(2, "B", 200, None, Some(future_event));
    assert_eq!(
        classify_change(&future_prev, &future_next),
        ChangeClass::Succession
    );

    // ConflictVerdict mapping is total for every class.
    assert_eq!(
        ChangeClass::ALL.len(),
        3,
        "closed change-class vocabulary"
    );
    for class in ChangeClass::ALL {
        let verdict = class.conflict_verdict();
        assert!(rhizoma_domain::ConflictVerdict::ALL.contains(&verdict));
    }
    assert_eq!(
        ChangeClass::Contradiction.conflict_verdict(),
        rhizoma_domain::ConflictVerdict::Contradiction
    );
    assert_eq!(
        ChangeClass::Succession.conflict_verdict(),
        rhizoma_domain::ConflictVerdict::TemporalChange
    );
}

#[test]
fn as_of_prefers_the_latest_record_time_then_version_number() {
    let older = version(1, "older", 100, Some(200), None);
    let newer = version(2, "newer", 100, Some(200), None);
    let history = vec![older.clone(), newer.clone()];

    assert_eq!(as_of_reconstruct(&history, 150), Some(&newer));
    assert_eq!(as_of_reconstruct(&history, 100), Some(&newer));
    assert_eq!(
        as_of_reconstruct(&[newer.clone(), older.clone()], 150),
        Some(&newer)
    );
}

#[test]
fn decay_properties_are_bounded_monotonic_and_configurable() {
    let half_life = 1_000;
    assert_eq!(decay_factor(0, half_life), 1.0);
    assert!((decay_factor(half_life, half_life) - 0.5).abs() < 1e-12);
    assert!((decay_factor(2 * half_life, half_life) - 0.25).abs() < 1e-12);
    assert!(
        decay_factor(100, half_life) > decay_factor(200, half_life),
        "factor strictly decreases with age"
    );
    assert_eq!(decay_factor(-50, half_life), 1.0, "future is clamped to no decay");
    assert_eq!(decay_factor(100, 0), 0.0, "non-positive half-life forgets");
    assert_eq!(decay_factor(0, 0), 1.0, "an unaged fact never decays");

    assert!((decay_by_age(0.8, 0, half_life) - 0.8).abs() < 1e-12);
    assert!((decay_by_age(0.8, half_life, half_life) - 0.4).abs() < 1e-12);
    assert_eq!(decay_by_age(1.5, 0, half_life), 1.0, "importance clamped to 1");
    assert_eq!(decay_by_age(-1.0, 0, half_life), 0.0);
    assert_eq!(decay_by_age(f64::NAN, 0, half_life), 0.0);
    assert_eq!(decay_by_age(f64::INFINITY, 0, half_life), 0.0);
    assert!(decay_by_age(0.8, 10_000_000, half_life) < 0.8);
    assert!(decay_by_age(0.8, 10_000_000, half_life) >= 0.0);

    let two_weeks = decay_factor(14 * 86_400_000, 14 * 86_400_000);
    let thirty_days = decay_factor(14 * 86_400_000, 30 * 86_400_000);
    assert!(thirty_days > two_weeks, "longer half-life decays slower");

    let now: i64 = 10_000;
    assert_eq!(
        decay(0.8, now - half_life * 2, half_life, now),
        decay_by_age(0.8, half_life * 2, half_life)
    );
    assert_eq!(
        decay(0.8, now + 500, half_life, now),
        decay_by_age(0.8, 0, half_life),
        "future-dated instants get no boost"
    );
    assert_eq!(
        decay(0.8, i64::MIN, half_life, now),
        decay_by_age(0.8, now.saturating_sub(i64::MIN), half_life)
    );
    assert_eq!(decay(0.8, now, half_life, now), 0.8);
}
