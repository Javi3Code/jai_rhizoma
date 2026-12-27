//! Shared std-only UTC date helpers (T8 item 9): the civil-from-days /
//! days-from-civil calendar math and the UTC stamp formatting that
//! [`crate::ledger`] (the rotation stamp) and [`crate::compact`] (the
//! archive stamp, the day keys and the purge stamp) both need. Howard
//! Hinnant's algorithms, std-only, no clock reads: every instant arrives as
//! caller-supplied data.

/// Days since the Unix epoch to a proleptic Gregorian `(year, month, day)`
/// (Howard Hinnant's `civil_from_days`), std-only.
pub(super) fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = (z - era * 146_097) as u64; // [0, 146096]
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * shifted_month + 2) / 5 + 1) as u32;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

/// Days from the Unix epoch to a proleptic Gregorian date (Howard Hinnant's
/// `days_from_civil`), std-only; `None` for an out-of-range month or day.
pub(super) fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = (year - era * 400) as u64;
    let month_of_era = if month > 2 { month - 3 } else { month + 9 } as u64;
    let day_of_year = (153 * month_of_era + 2) / 5 + day as u64 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    Some(era * 146_097 + day_of_era as i64 - 719_468)
}

/// The UTC day `YYYY-MM-DD` of an epoch-millisecond instant.
pub(super) fn utc_day(millis: i64) -> String {
    let (year, month, day) = civil_from_days(millis.div_euclid(86_400_000));
    format!("{year:04}-{month:02}-{day:02}")
}

/// The UTC stamp `YYYYMMDDTHHMMSSZ` of whole seconds since the Unix epoch
/// (the rotation stamp shape).
pub(super) fn utc_stamp_secs(secs: i64) -> String {
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    let hour = secs.rem_euclid(86_400) / 3_600;
    let minute = secs.rem_euclid(3_600) / 60;
    let second = secs.rem_euclid(60);
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

/// The UTC stamp `YYYYMMDDTHHMMSSZ` of an epoch-millisecond instant.
pub(super) fn utc_stamp_ms(millis: i64) -> String {
    utc_stamp_secs(millis.div_euclid(1_000))
}
