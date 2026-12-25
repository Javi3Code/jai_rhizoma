use rhizoma_domain::{
    BiTemporal, Clock, DomainError, FixedClock, Granularity, SystemClock, TimeRange, Timestamp,
};

fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

#[test]
fn timestamp_accepts_its_documented_range() {
    assert_eq!(ts(0).millis(), 0);
    assert_eq!(
        Timestamp::from_millis(-62_135_596_800_000)
            .expect("minimum")
            .millis(),
        -62_135_596_800_000
    );
    assert_eq!(
        Timestamp::from_millis(253_402_300_799_999)
            .expect("maximum")
            .millis(),
        253_402_300_799_999
    );
    assert!(matches!(
        Timestamp::from_millis(253_402_300_800_000),
        Err(DomainError::InvalidTimeRange(_))
    ));
    assert!(matches!(
        Timestamp::from_millis(-62_135_596_800_001),
        Err(DomainError::InvalidTimeRange(_))
    ));
}

#[test]
fn timestamp_serde_roundtrip_and_rejects_out_of_range() {
    let t = ts(1_700_000_000_000);
    let json = serde_json::to_string(&t).expect("serialize");
    assert_eq!(json, "1700000000000");
    assert_eq!(
        serde_json::from_str::<Timestamp>(&json).expect("deserialize"),
        t
    );
    assert!(serde_json::from_str::<Timestamp>("253402300800000").is_err());
}

#[test]
fn time_range_point_contains_only_its_instant() {
    let point = TimeRange::point(ts(50));
    assert!(point.is_point());
    assert!(point.contains(ts(50)));
    assert!(!point.contains(ts(49)));
    assert!(!point.contains(ts(51)));
}

#[test]
fn half_open_interval_contains_start_not_end() {
    let range = TimeRange::new(Some(ts(10)), Some(ts(20)), Granularity::Second).expect("valid");
    assert!(!range.is_point());
    assert!(range.contains(ts(10)));
    assert!(range.contains(ts(19)));
    assert!(!range.contains(ts(20)));
    assert!(!range.contains(ts(9)));
}

#[test]
fn time_range_rejects_an_inverted_window_and_validates_open_bounds() {
    let err = TimeRange::new(Some(ts(20)), Some(ts(10)), Granularity::Instant)
        .expect_err("inverted window must fail");
    assert!(matches!(err, DomainError::InvalidTimeRange(_)), "{err:?}");

    let open_end = TimeRange::new(Some(ts(10)), None, Granularity::Day).expect("open end");
    assert!(open_end.contains(ts(10)));
    assert!(open_end.contains(ts(1_000_000)));
    assert!(!open_end.contains(ts(9)));

    let open_start = TimeRange::new(None, Some(ts(10)), Granularity::Day).expect("open start");
    assert!(open_start.contains(ts(10 - 1)));
    assert!(!open_start.contains(ts(10)));

    let unbounded = TimeRange::new(None, None, Granularity::Year).expect("unbounded");
    assert!(unbounded.contains(ts(0)));
}

#[test]
fn time_range_overlap_is_half_open_and_symmetric() {
    let a = TimeRange::new(Some(ts(0)), Some(ts(10)), Granularity::Second).expect("valid");
    let b = TimeRange::new(Some(ts(10)), Some(ts(20)), Granularity::Second).expect("valid");
    let c = TimeRange::new(Some(ts(5)), Some(ts(15)), Granularity::Second).expect("valid");
    let open = TimeRange::new(None, Some(ts(5)), Granularity::Day).expect("valid");
    let point_at_end = TimeRange::point(ts(10));
    let point_at_start = TimeRange::point(ts(10));

    assert!(!a.overlaps(&b));
    assert!(!b.overlaps(&a));
    assert!(a.overlaps(&c));
    assert!(c.overlaps(&a));
    assert!(a.overlaps(&open));
    assert!(open.overlaps(&a));
    assert!(!point_at_end.overlaps(&a));
    assert!(!a.overlaps(&point_at_end));
    assert!(point_at_start.overlaps(&b));
    assert!(b.overlaps(&point_at_start));
}

#[test]
fn bi_temporal_as_of_reconstructs_on_record_time() {
    let bt = BiTemporal::new(ts(100));
    assert!(!bt.is_valid_at(ts(99)));
    assert!(bt.is_valid_at(ts(100)));
    assert!(bt.is_valid_at(ts(500)));

    let closed = bt
        .invalidate(ts(200))
        .expect("invalidate after record time");
    assert_eq!(closed.invalidated_at, Some(ts(200)));
    assert_eq!(closed.record_time, ts(100));
    assert!(closed.is_valid_at(ts(100)));
    assert!(closed.is_valid_at(ts(199)));
    assert!(!closed.is_valid_at(ts(200)));
    assert!(!closed.is_valid_at(ts(500)));

    // invalidating returns a new value: the original stays open
    assert_eq!(bt.invalidated_at, None);
    assert!(bt.is_valid_at(ts(500)));
}

#[test]
fn invalidate_rejects_non_monotonic_and_double_invalidation() {
    let bt = BiTemporal::new(ts(100));
    let err = bt
        .invalidate(ts(99))
        .expect_err("earlier instant must fail");
    assert!(
        matches!(err, DomainError::InvalidInvalidation(_)),
        "{err:?}"
    );

    let closed = bt.invalidate(ts(100)).expect("equal instant is monotonic");
    assert_eq!(closed.invalidated_at, Some(ts(100)));
    let err = closed
        .invalidate(ts(200))
        .expect_err("double invalidation must fail");
    assert!(
        matches!(err, DomainError::InvalidInvalidation(_)),
        "{err:?}"
    );
}

#[test]
fn supersedes_requires_a_closed_previous_version() {
    let first = BiTemporal::new(ts(100));
    let successor = BiTemporal::new(ts(200));
    assert!(
        !successor.supersedes(&first),
        "open previous cannot be superseded"
    );

    let closed_first = first.invalidate(ts(150)).expect("invalidate");
    assert!(successor.supersedes(&closed_first));
    assert!(BiTemporal::new(ts(150)).supersedes(&closed_first));
    assert!(!BiTemporal::new(ts(140)).supersedes(&closed_first));
    assert!(!first.supersedes(&closed_first));
}

#[test]
fn with_validity_and_event_time_validate_their_window() {
    let bt = BiTemporal::new(ts(100)).with_event_time(TimeRange::point(ts(50)));
    assert!(bt.event_time.is_some());
    assert!(bt.validate().is_ok());

    let err = bt
        .clone()
        .with_validity(Some(ts(200)), Some(ts(100)))
        .expect_err("inverted validity window must fail");
    assert!(matches!(err, DomainError::InvalidTimeRange(_)), "{err:?}");

    let ok = bt
        .with_validity(Some(ts(90)), Some(ts(190)))
        .expect("valid window");
    assert_eq!(ok.valid_from, Some(ts(90)));
    assert_eq!(ok.valid_until, Some(ts(190)));
    assert!(ok.validate().is_ok());
}

#[test]
fn bi_temporal_validate_rejects_inconsistent_state() {
    let mut invalidated_before_recorded = BiTemporal::new(ts(100));
    invalidated_before_recorded.invalidated_at = Some(ts(99));
    assert!(matches!(
        invalidated_before_recorded.validate(),
        Err(DomainError::InvalidInvalidation(_))
    ));

    let mut inverted_validity = BiTemporal::new(ts(100));
    inverted_validity.valid_from = Some(ts(200));
    inverted_validity.valid_until = Some(ts(100));
    assert!(matches!(
        inverted_validity.validate(),
        Err(DomainError::InvalidTimeRange(_))
    ));
}

#[test]
fn bi_temporal_serde_roundtrip() {
    let bt = BiTemporal::new(ts(100))
        .with_event_time(
            TimeRange::new(Some(ts(10)), Some(ts(20)), Granularity::Minute).expect("valid"),
        )
        .with_validity(Some(ts(5)), Some(ts(95)))
        .expect("valid")
        .invalidate(ts(300))
        .expect("invalidate");
    let json = serde_json::to_string(&bt).expect("serialize");
    let back: BiTemporal = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, bt);
}

#[test]
fn fixed_clock_is_deterministic_and_object_safe() {
    let clock = FixedClock::new(ts(1_234));
    assert_eq!(clock.now(), ts(1_234));
    assert_eq!(clock.now(), ts(1_234));
    let boxed: Box<dyn Clock> = Box::new(clock);
    assert_eq!(boxed.now(), ts(1_234));
}

#[test]
fn system_clock_returns_a_valid_timestamp() {
    let now = SystemClock.now();
    assert!(now.millis() > 0);
}
