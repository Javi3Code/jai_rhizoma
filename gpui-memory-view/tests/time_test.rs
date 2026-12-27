//! Behavior tests for the pure instant module (`time.rs`): the one place
//! record instants are read. Instants arrive either as ISO-8601 strings or
//! as epoch milliseconds (the store's native unit); both must render the
//! real calendar date — never epoch 0, never "as if seconds".
//! Pure functions — no window needed.

use rhizoma_view::time::*;

#[test]
fn parses_iso_instants() {
    // Date only.
    assert_eq!(parse_instant_ms("2025-12-01"), Some(1_764_547_200_000));
    // Date-time with Z.
    assert_eq!(
        parse_instant_ms("2025-12-25T18:58:33.931Z"),
        Some(1_766_689_113_931)
    );
    // Date-time without milliseconds.
    assert_eq!(
        parse_instant_ms("2026-03-15T00:00:00Z"),
        Some(1_773_532_800_000)
    );
    // Space separator instead of `T`.
    assert_eq!(
        parse_instant_ms("2026-03-15 00:00:00Z"),
        Some(1_773_532_800_000)
    );
    // Positive UTC offset: 02:00+02:00 == 00:00Z.
    assert_eq!(
        parse_instant_ms("2026-03-15T02:00:00+02:00"),
        Some(1_773_532_800_000)
    );
    // Negative offset: 02:00-02:00 == 04:00Z.
    assert_eq!(
        parse_instant_ms("2026-03-15T02:00:00-02:00"),
        Some(1_773_547_200_000)
    );
}

#[test]
fn parses_epoch_millisecond_instants() {
    // The store's native unit: all-digit strings are epoch milliseconds.
    assert_eq!(parse_instant_ms("1764547200000"), Some(1_764_547_200_000));
    assert_eq!(parse_instant_ms("1797724800000"), Some(1_797_724_800_000));
    // Pre-epoch instants keep the sign.
    assert_eq!(parse_instant_ms("-86400000"), Some(-86_400_000));
    // Epoch zero is a real instant (the migrated store's zeros).
    assert_eq!(parse_instant_ms("0"), Some(0));
}

#[test]
fn rejects_garbage_instants() {
    assert_eq!(parse_instant_ms(""), None);
    assert_eq!(parse_instant_ms("nonsense"), None);
    assert_eq!(parse_instant_ms("2026-13-01"), None, "month 13");
    assert_eq!(parse_instant_ms("2026-00-10"), None, "month 0");
    assert_eq!(parse_instant_ms("2026-01-32"), None, "day 32 is out");
    assert_eq!(parse_instant_ms("26-01-01"), None, "short year");
    assert_eq!(parse_instant_ms("2026-01"), None, "no day");
    assert_eq!(parse_instant_ms("2026-01-01T99:00:00Z"), None, "hour 99");
    // A bare numeric string is an epoch-millisecond instant per the
    // contract — no digit-count floor: `0` is epoch zero, `12345` is
    // 12.345 s after it.
    assert_eq!(parse_instant_ms("12345"), Some(12_345));
    assert_eq!(parse_instant_ms("1000000000"), Some(1_000_000_000));
}

#[test]
fn renders_the_real_calendar() {
    // Epoch milliseconds render as the real date — the G1 regression:
    // 1764547200000 ms is 2025-12-01, never 1970.
    assert_eq!(day_of_ms(1_764_547_200_000), "2025-12-01");
    assert_eq!(day_of_ms(1_797_724_800_000), "2026-12-20");
    assert_eq!(day_of_ms(0), "1970-01-01");
    assert_eq!(day_of_ms(-86_400_000), "1969-12-31");

    assert_eq!(month_of_ms(1_764_547_200_000), Some((2025, 12)));
    assert_eq!(month_of_ms(1_797_724_800_000), Some((2026, 12)));

    // Month labels carry the real month and a 2-digit year.
    assert_eq!(month_label(1_764_547_200_000), "dic 25");
    assert_eq!(month_label(1_773_532_800_000), "mar 26");
    assert_eq!(month_label(1_797_724_800_000), "dic 26");

    // Full instant rendering round-trips the ISO form.
    assert_eq!(
        format_instant_ms(1_764_547_200_000),
        "2025-12-01T00:00:00.000Z"
    );
    assert_eq!(
        format_instant_ms(1_766_689_113_931),
        "2025-12-25T18:58:33.931Z"
    );
}

#[test]
fn days_between_spans_the_real_domain() {
    // The owner's real domain: Dec 2025 – Dec 2026.
    let first = parse_instant_ms("2025-12-01").expect("parses");
    let last = parse_instant_ms("2026-12-20").expect("parses");
    assert_eq!(days_between(first, last), 384);
    assert_eq!(days_between(last, first), -384);
    assert_eq!(days_between(first, first), 0);
}

#[test]
fn civil_day_round_trip() {
    // days_from_civil and civil_from_days are exact inverses across the
    // tested domain (leap years included).
    for (y, m, d) in [
        (1970, 1, 1),
        (2024, 2, 29),
        (2025, 12, 1),
        (2026, 12, 20),
        (2000, 2, 29),
        (1969, 12, 31),
    ] {
        let days = days_from_civil(y, m, d);
        assert_eq!(civil_from_days(days), (y, m, d), "{y}-{m:02}-{d:02}");
    }
}
