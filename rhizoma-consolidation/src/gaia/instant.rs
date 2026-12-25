//! POSIX-millisecond instants and their ISO-8601 UTC spelling.
//!
//! The caretaker never reads the system clock on its own: every instant comes
//! from the injected [`rhizoma_domain::Clock`]. The ISO helpers exist because
//! the artifacts the caretaker writes (`state.json`, `quarantine/*.json`,
//! `trace.jsonl`) carry human-readable UTC instants, and the workspace's
//! storage importer reads them back.

use serde_json::Value;

const MS_PER_SECOND: i64 = 1_000;
const MS_PER_DAY: i64 = 86_400_000;

/// Formats a POSIX-millisecond instant as ISO-8601 UTC (`2025-01-01T00:00:00.000Z`).
#[must_use]
pub fn iso_utc(millis: i64) -> String {
    let seconds = millis.div_euclid(MS_PER_SECOND);
    let sub_millis = millis.rem_euclid(MS_PER_SECOND);
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = second_of_day / 3_600;
    let minute = (second_of_day % 3_600) / 60;
    let second = second_of_day % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{sub_millis:03}Z")
}

/// Parses an ISO-8601 UTC instant (`Z` or `±HH:MM`) or a plain integer string,
/// as POSIX milliseconds; `None` when it is not a valid instant.
#[must_use]
pub fn parse_iso(raw: &str) -> Option<i64> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(millis) = text.parse::<i64>() {
        return Some(millis);
    }
    if !text.is_ascii() || text.len() < 19 {
        return None;
    }
    let year: i64 = text.get(0..4)?.parse().ok()?;
    let month: u32 = text.get(5..7)?.parse().ok()?;
    let day: u32 = text.get(8..10)?.parse().ok()?;
    let hour: i64 = text.get(11..13)?.parse().ok()?;
    let minute: i64 = text.get(14..16)?.parse().ok()?;
    let second: i64 = text.get(17..19)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    if !(0..24).contains(&hour) || !(0..60).contains(&minute) || !(0..=60).contains(&second) {
        return None;
    }
    let mut rest = text.get(19..)?;
    let mut sub_millis: i64 = 0;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let count = after_dot
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        if count == 0 {
            return None;
        }
        let mut padded = after_dot.get(0..count)?.to_string();
        padded.truncate(3);
        while padded.len() < 3 {
            padded.push('0');
        }
        sub_millis = padded.parse().ok()?;
        rest = after_dot.get(count..)?;
    }
    let offset_minutes: i64 = if let Some(zone) = rest.strip_prefix('Z') {
        if !zone.is_empty() {
            return None;
        }
        0
    } else if rest.starts_with('+') || rest.starts_with('-') {
        let sign = if rest.starts_with('-') { -1_i64 } else { 1_i64 };
        let zone = rest.get(1..)?;
        let digits: String = zone.chars().filter(|c| *c != ':').collect();
        if digits.len() != 4 {
            return None;
        }
        let hours: i64 = digits.get(0..2)?.parse().ok()?;
        let minutes: i64 = digits.get(2..4)?.parse().ok()?;
        sign * (hours * 60 + minutes)
    } else {
        return None;
    };
    let days = days_from_civil(year, month, day);
    let millis = days * MS_PER_DAY
        + hour * 3_600_000
        + minute * 60_000
        + second * 1_000
        + sub_millis
        - offset_minutes * 60_000;
    Some(millis)
}

/// Parses a JSON value that may be an instant: a number (milliseconds) or an
/// ISO-8601 string. Booleans and everything else are `None`.
#[must_use]
pub fn parse_instant(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().or_else(|| number.as_f64().map(|f| f as i64)),
        Value::String(text) => parse_iso(text),
        _ => None,
    }
}

/// Converts days since the Unix epoch into `(year, month, day)` (civil date).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = (z - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// Converts a civil `(year, month, day)` into days since the Unix epoch.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = (year - era * 400) as u64;
    let mp = if month > 2 { month - 3 } else { month + 9 } as u64;
    let day_of_year = (153 * mp + 2) / 5 + u64::from(day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era as i64 - 719_468
}
