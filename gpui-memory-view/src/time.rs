//! Pure instant reading and calendar rendering — the one place record
//! instants are parsed (G1).
//!
//! Instants arrive in the two forms the Rhizoma exporters emit:
//!
//! - **ISO-8601 strings** — `2025-12-01`, `2025-12-25T18:58:33.931Z`,
//!   with an optional `T`/space separator, optional `.fff` fraction and an
//!   optional `Z` or `±HH:MM` zone;
//! - **epoch milliseconds** — the store's native unit (`created_at_ms`),
//!   arriving as a JSON number or an all-digit string (optionally signed);
//!   `0` is epoch zero, a real instant the migrated store carries.
//!
//! Everything downstream — the timeline strip, the swimlane axis, the
//! Gaia panel, the inspector — reads instants through this module, so a
//! store written in Dec 2025 renders in Dec 2025, never in 1970. Pure
//! integer civil arithmetic (Howard Hinnant's algorithms, public domain);
//! no clock, no timezone database, no crates.

/// Milliseconds in one day.
pub const DAY_MS: i64 = 86_400_000;

/// The short Spanish month names the view's axes label with.
pub const MONTH_NAMES: [&str; 12] = [
    "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic",
];

/// Parse an instant from a schema date field into epoch milliseconds.
///
/// Accepts ISO-8601 (date, date-time, optional fraction, optional zone)
/// and epoch milliseconds (all-digit string, optional sign).
/// `None` for anything else — the caller degrades honestly (the axis
/// origin, no cell), never guesses.
pub fn parse_instant_ms(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    if is_epoch_ms(s) {
        return s.parse::<i64>().ok();
    }
    parse_iso_ms(s)
}

/// True for an epoch-millisecond literal: an optional sign followed by
/// only ASCII digits. Per the schema contract a bare numeric string in a
/// date field IS an epoch-millisecond instant (the store's native unit,
/// including the migrated store's zeros), so no digit-count floor is
/// applied — `0` is epoch zero, a real instant.
fn is_epoch_ms(s: &str) -> bool {
    let body = s.strip_prefix('-').unwrap_or(s);
    !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit())
}

/// Parse an ISO-8601 instant: `YYYY-MM-DD`, optionally followed by
/// `[T| ]HH:MM:SS(.fff)?` and a `Z` or `±HH:MM` zone.
fn parse_iso_ms(s: &str) -> Option<i64> {
    if s.len() < 10 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let base = days_from_civil(year, month, day) * DAY_MS;

    let mut rest = &s[10..];
    if rest.is_empty() {
        return Some(base);
    }
    // Time part: a `T`, `t` or space separator, then `HH:MM:SS`.
    let sep = rest.as_bytes()[0];
    if sep != b'T' && sep != b't' && sep != b' ' {
        return None;
    }
    rest = &rest[1..];
    if rest.len() < 8 {
        return None;
    }
    let hour: i64 = rest.get(0..2)?.parse().ok()?;
    let minute: i64 = rest.get(3..5)?.parse().ok()?;
    let second: i64 = rest.get(6..8)?.parse().ok()?;
    if rest.as_bytes()[2] != b':' || rest.as_bytes()[5] != b':' {
        return None;
    }
    if !(0..24).contains(&hour) || !(0..60).contains(&minute) || !(0..60).contains(&second) {
        return None;
    }
    rest = &rest[8..];

    // Optional `.fff` fraction (padded to milliseconds on the right).
    let mut millis: i64 = 0;
    if let Some(after) = rest.strip_prefix('.') {
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            return None;
        }
        let digit_count = digits.len();
        let mut frac = digits;
        while frac.len() < 3 {
            frac.push('0');
        }
        millis = frac.get(..3)?.parse().ok()?;
        rest = &after[3.min(digit_count)..];
    }

    // Optional zone: `Z`/`z` (UTC) or `±HH:MM`.
    let offset_ms = if rest.is_empty() || rest == "Z" || rest == "z" {
        0
    } else {
        parse_zone_offset(rest)?
    };

    Some(base + hour * 3_600_000 + minute * 60_000 + second * 1_000 + millis - offset_ms)
}

/// Parse a `±HH:MM` zone offset into milliseconds (east of UTC positive).
fn parse_zone_offset(s: &str) -> Option<i64> {
    let sign = match s.as_bytes().first()? {
        b'+' => 1_i64,
        b'-' => -1_i64,
        _ => return None,
    };
    let rest = &s[1..];
    if rest.len() < 5 || rest.as_bytes()[2] != b':' {
        return None;
    }
    let hh: i64 = rest.get(0..2)?.parse().ok()?;
    let mm: i64 = rest.get(3..5)?.parse().ok()?;
    if hh > 23 || mm > 59 {
        return None;
    }
    Some(sign * (hh * 3_600_000 + mm * 60_000))
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm,
/// public domain; pure integer arithmetic).
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = (month as i64 + 9) % 12; // March = 0
    let day_of_year = (153 * month_prime + 2) / 5 + day as i64 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Days-since-epoch (1970-01-01) → (year, month, day), the inverse of
/// [`days_from_civil`].
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The UTC calendar day (`YYYY-MM-DD`) of an epoch-millisecond instant.
pub fn day_of_ms(ms: i64) -> String {
    let (year, month, day) = civil_from_days(ms.div_euclid(DAY_MS));
    format!("{year:04}-{month:02}-{day:02}")
}

/// The UTC `(year, month)` of an epoch-millisecond instant.
pub fn month_of_ms(ms: i64) -> Option<(i32, u32)> {
    let (year, month, _) = civil_from_days(ms.div_euclid(DAY_MS));
    Some((year as i32, month))
}

/// The short month label of an instant (`dic 25`): the real month name
/// and a 2-digit year.
pub fn month_label(ms: i64) -> String {
    let (year, month, _) = civil_from_days(ms.div_euclid(DAY_MS));
    format!(
        "{} {y:02}",
        MONTH_NAMES[(month - 1).clamp(0, 11) as usize],
        y = year.rem_euclid(100)
    )
}

/// Render an epoch-millisecond instant as the canonical ISO-8601 UTC form
/// (`2025-12-25T18:58:33.931Z`) — the inspector's readable date.
pub fn format_instant_ms(ms: i64) -> String {
    let days = ms.div_euclid(DAY_MS);
    let ms_of_day = ms.rem_euclid(DAY_MS);
    let (year, month, day) = civil_from_days(days);
    let hour = ms_of_day / 3_600_000;
    let minute = (ms_of_day % 3_600_000) / 60_000;
    let second = (ms_of_day % 60_000) / 1_000;
    let millis_part = ms_of_day % 1_000;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis_part:03}Z")
}

/// The civil-day distance from instant `a` to instant `b` (negative when
/// `b` precedes `a`).
pub fn days_between(a_ms: i64, b_ms: i64) -> i64 {
    b_ms.div_euclid(DAY_MS) - a_ms.div_euclid(DAY_MS)
}
