use proptest::prelude::*;
use rhizoma_domain::{BiTemporal, Granularity, TimeRange, Timestamp};
use rhizoma_temporal::{TemporalVersion, as_of_reconstruct, succession_chain};

fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

fn event_strategy() -> impl Strategy<Value = Option<TimeRange>> {
    prop::option::of((0i64..1_000, 0i64..1_000, prop::bool::ANY)).prop_map(
        |maybe| {
            maybe.map(|(a, b, point)| {
                let (start, end) = if a <= b { (a, b) } else { (b, a) };
                if point || start == end {
                    TimeRange::point(ts(start))
                } else {
                    TimeRange::new(Some(ts(start)), Some(ts(end)), Granularity::Second)
                        .expect("ordered range")
                }
            })
        },
    )
}

fn version_strategy() -> impl Strategy<Value = TemporalVersion> {
    (
        0u32..8,
        "[a-d]{1,3}",
        0i64..1_000,
        prop::option::of(0i64..1_000),
        event_strategy(),
    )
        .prop_map(|(version_no, value, recorded, invalidated, event_time)| {
            let mut temporal = BiTemporal::new(ts(recorded));
            if let Some(event_time) = event_time {
                temporal = temporal.with_event_time(event_time);
            }
            if let Some(at) = invalidated {
                let at = at.max(recorded);
                temporal = temporal.invalidate(ts(at)).expect("monotonic invalidation");
            }
            TemporalVersion::new(version_no, value, temporal)
        })
}

fn history_strategy() -> impl Strategy<Value = Vec<TemporalVersion>> {
    prop::collection::vec(version_strategy(), 0..8)
}

proptest! {
    #[test]
    fn as_of_reconstruction_is_deterministic(
        history in history_strategy(),
        query in -100i64..1_200,
    ) {
        let first = as_of_reconstruct(&history, query);
        let second = as_of_reconstruct(&history, query);
        prop_assert_eq!(first, second);
    }

    #[test]
    fn as_of_reconstruction_returns_a_version_valid_at_the_query(
        history in history_strategy(),
        query in -100i64..1_200,
    ) {
        if let Some(selected) = as_of_reconstruct(&history, query) {
            let recorded = selected.temporal.record_time.millis();
            prop_assert!(recorded <= query);
            if let Some(invalidated) = selected.temporal.invalidated_at {
                prop_assert!(query < invalidated.millis());
            }
            // The chosen version is the maximal valid candidate under the
            // documented (record_time, version_no, value) order.
            let best = history
                .iter()
                .filter(|v| {
                    v.temporal.record_time.millis() <= query
                        && v.temporal
                            .invalidated_at
                            .is_none_or(|at| query < at.millis())
                })
                .max_by(|a, b| {
                    (
                        a.temporal.record_time.millis(),
                        a.version_no,
                        a.value.as_str(),
                    )
                        .cmp(&(
                            b.temporal.record_time.millis(),
                            b.version_no,
                            b.value.as_str(),
                        ))
                });
            prop_assert_eq!(Some(selected), best);
        } else {
            let any_valid = history.iter().any(|v| {
                v.temporal.record_time.millis() <= query
                    && v.temporal
                        .invalidated_at
                        .is_none_or(|at| query < at.millis())
            });
            prop_assert!(!any_valid);
        }
    }

    #[test]
    fn as_of_reconstruction_is_independent_of_input_order(
        history in history_strategy(),
        query in -100i64..1_200,
    ) {
        let mut reversed = history.clone();
        reversed.reverse();
        prop_assert_eq!(
            as_of_reconstruct(&history, query).map(|v| (v.version_no, v.value.clone())),
            as_of_reconstruct(&reversed, query).map(|v| (v.version_no, v.value.clone())),
        );
    }

    #[test]
    fn succession_chain_is_monotonic_in_record_time(
        history in history_strategy(),
    ) {
        let chain = succession_chain(&history);
        prop_assert_eq!(chain.len(), history.len());
        for pair in chain.windows(2) {
            let left = &pair[0];
            let right = &pair[1];
            let left_key = (left.temporal.record_time.millis(), left.version_no);
            let right_key = (right.temporal.record_time.millis(), right.version_no);
            prop_assert!(left_key <= right_key);
        }
        // The chain is a permutation of the input versions.
        let mut input_ids: Vec<_> = history.iter().map(|v| (v.version_no, v.value.clone())).collect();
        let mut chain_ids: Vec<_> = chain.iter().map(|v| (v.version_no, v.value.clone())).collect();
        input_ids.sort();
        chain_ids.sort();
        prop_assert_eq!(input_ids, chain_ids);
    }
}
