//! Deterministic ISO-8601 parsing for imported timestamps.
//!
//! Imported legacy rows carry instants as ISO strings (`valid_from`,
//! `created_at`, `expires_at`). The import layer may not read the system clock
//! and uses no date dependency, so this module parses the audited subset
//! (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SS[.fraction][Z|±HH:MM]`) into Unix
//! milliseconds deterministically.
//!
//! Engram writes instants with SQLite `datetime('now')`: the naive
//! `YYYY-MM-DD HH:MM:SS` shape — a space instead of `T`, no offset designator,
//! UTC semantics. A naive date/time (no `Z`/`±HH:MM` tail, with or without a
//! fractional part) is therefore interpreted as UTC, deterministically; the
//! import layer never reads the system clock.

/// Parses an ISO-8601 instant into Unix milliseconds, or `None` when the input
/// is not a well-formed date/time in the supported subset.
pub(crate) fn parse_millis(raw: &str) -> Option<i64> {
    let text = raw.trim();
    if text.len() < 10 {
        return None;
    }
    let bytes = text.as_bytes();
    if bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year: i64 = text[0..4].parse().ok()?;
    let month: u32 = text[5..7].parse().ok()?;
    let day: u32 = text[8..10].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    let rest = &text[10..];
    if rest.is_empty() {
        return Some(days_from_civil(year, month, day) * 86_400_000);
    }
    let rest = rest
        .strip_prefix('T')
        .or_else(|| rest.strip_prefix(' '))
        .unwrap_or(rest);
    if rest.len() < 8 {
        return None;
    }
    let time_bytes = rest.as_bytes();
    if time_bytes[2] != b':' || time_bytes[5] != b':' {
        return None;
    }
    let hour: i64 = rest[0..2].parse().ok()?;
    let minute: i64 = rest[3..5].parse().ok()?;
    let second: i64 = rest[6..8].parse().ok()?;
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }

    let mut tail = &rest[8..];
    let mut millis: i64 = 0;
    if let Some(fraction) = tail.strip_prefix('.') {
        let digits: String = fraction
            .chars()
            .take_while(|character| character.is_ascii_digit())
            .collect();
        if digits.is_empty() {
            return None;
        }
        let mut padded = digits.clone();
        while padded.len() < 3 {
            padded.push('0');
        }
        millis = padded[..3].parse().ok()?;
        tail = &fraction[digits.len()..];
    }

    // A naive instant (no offset designator) is UTC: the Engram
    // `datetime('now')` shape `YYYY-MM-DD HH:MM:SS` lands here.
    let offset_seconds = if tail.trim().is_empty() {
        0
    } else {
        parse_offset(tail)?
    };

    let days = days_from_civil(year, month, day);
    let seconds = days * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds;
    Some(seconds * 1000 + millis)
}

fn parse_offset(tail: &str) -> Option<i64> {
    if tail == "Z" || tail == "z" {
        return Some(0);
    }
    let negative = tail.starts_with('-');
    let sign = tail.strip_prefix('+').or_else(|| tail.strip_prefix('-'))?;
    let (hours, minutes) = if let Some((hours, minutes)) = sign.split_once(':') {
        (hours.parse::<i64>().ok()?, minutes.parse::<i64>().ok()?)
    } else if sign.len() == 4 {
        (
            sign[0..2].parse::<i64>().ok()?,
            sign[2..4].parse::<i64>().ok()?,
        )
    } else {
        return None;
    };
    if hours > 23 || minutes > 59 {
        return None;
    }
    let magnitude = hours * 3600 + minutes * 60;
    Some(if negative { -magnitude } else { magnitude })
}

/// Howard Hinnant's civil-date-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let month = i64::from(month);
    let day = i64::from(day);
    let adjusted_year = if month <= 2 { year - 1 } else { year };
    let era = if adjusted_year >= 0 {
        adjusted_year
    } else {
        adjusted_year - 399
    } / 400;
    let year_of_era = adjusted_year - era * 400;
    let shifted_month = (month + 9) % 12;
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_audited_iso_shapes() {
        assert_eq!(
            parse_millis("2026-01-02T03:04:05Z"),
            Some(1_767_323_045_000)
        );
        assert_eq!(
            parse_millis("2026-01-02T03:04:05+00:00"),
            Some(1_767_323_045_000)
        );
        assert_eq!(parse_millis("2026-01-02"), Some(1_767_312_000_000));
        assert_eq!(
            parse_millis("2026-01-02T05:04:05+02:00"),
            Some(1_767_323_045_000)
        );
        assert_eq!(
            parse_millis("2026-01-02T03:04:05.250Z"),
            Some(1_767_323_045_250)
        );
    }

    #[test]
    fn interprets_naive_instants_as_utc() {
        // The Engram `datetime('now')` shape: space separator, no designator.
        assert_eq!(parse_millis("2026-11-27 18:39:04"), Some(1_795_804_744_000));
        // Naive with fractional seconds (Python `datetime` 9-digit fraction).
        assert_eq!(
            parse_millis("2026-12-06 17:40:53.699678000"),
            Some(1_796_578_853_699)
        );
        // Naive `T` shape equals the same instant with `Z`.
        assert_eq!(
            parse_millis("2026-01-02T03:04:05"),
            parse_millis("2026-01-02T03:04:05Z")
        );
        assert_eq!(parse_millis("2026-01-02T03:04:05"), Some(1_767_323_045_000));
    }

    #[test]
    fn rejects_malformed_input() {
        assert_eq!(parse_millis(""), None);
        assert_eq!(parse_millis("yesterday"), None);
        assert_eq!(parse_millis("2026-13-02T00:00:00Z"), None);
        assert_eq!(parse_millis("2026-01-02T03:04:05X"), None);
        assert_eq!(parse_millis("2026-01-02T03:04:05+25:00"), None);
    }
}
