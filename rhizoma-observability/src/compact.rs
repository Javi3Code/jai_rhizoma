//! Compact aggregation of the durable usage ledger (T3, S6): per (UTC day ×
//! record kind) aggregates over the unpruned records — record counts,
//! per-outcome counts, empty (abstain) and degraded rates and the
//! nearest-rank p50/p95 of the `total_ms` each record's payload carries —
//! archived as one JSON document, with a keep-days purge over the derived
//! compact archives.
//!
//! The aggregation is pure and deterministic: it reads a [`LedgerSnapshot`]
//! (never the clock) and works over [`LedgerSnapshot::unpruned_records`],
//! the same record set every analysis consumer uses, so pruned (tombstoned)
//! records are excluded everywhere. The archive stamp and the purge window
//! are the only clock-derived values, and both arrive as injected `now_ms`
//! data from the caller.
//!
//! The UTC date helpers mirror the private `civil_from_days` / `utc_stamp`
//! pair in [`crate::ledger`]; the ledger module is outside this task's edit
//! surface, so they are carried here rather than shared — a follow-up can
//! consolidate them into one date module.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::bench::LatencySummary;
use crate::ledger::{
    LEDGER_DISCLOSURE, LedgerError, LedgerResult, LedgerRecord, LedgerSnapshot, RecordKind,
    RecordOutcome,
};

/// Canonical schema id of a compact archive document.
pub const COMPACT_SCHEMA_ID: &str = "rhizoma-usage-compact/1";

/// One UTC day's compacted aggregates over the unpruned records: record
/// counts by kind and outcome, the empty (abstain) and degraded rates and
/// the nearest-rank `total_ms` percentiles.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactDay {
    day: String,
    records: u64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    empty_rate: f64,
    degraded_rate: f64,
    total_ms: Option<LatencySummary>,
}

impl CompactDay {
    /// The UTC day, `YYYY-MM-DD`.
    pub fn day(&self) -> &str {
        &self.day
    }

    /// Total unpruned record count of the day.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Record counts by kind (the group), in canonical key order.
    pub fn counts_by_kind(&self) -> &BTreeMap<RecordKind, u64> {
        &self.counts_by_kind
    }

    /// Record counts by outcome, in canonical key order.
    pub fn counts_by_outcome(&self) -> &BTreeMap<RecordOutcome, u64> {
        &self.counts_by_outcome
    }

    /// The empty rate: abstain records over the day's records.
    pub fn empty_rate(&self) -> f64 {
        self.empty_rate
    }

    /// The degraded rate: degraded records over the day's records.
    pub fn degraded_rate(&self) -> f64 {
        self.degraded_rate
    }

    /// The nearest-rank `total_ms` summary of the day's records, when any
    /// record's payload carries a usable `total_ms`.
    pub fn total_ms(&self) -> Option<&LatencySummary> {
        self.total_ms.as_ref()
    }
}

/// The accumulated tally of one UTC day while absorbing records.
#[derive(Default)]
struct DayTally {
    records: u64,
    counts_by_kind: BTreeMap<RecordKind, u64>,
    counts_by_outcome: BTreeMap<RecordOutcome, u64>,
    total_samples: Vec<f64>,
}

impl DayTally {
    fn absorb(&mut self, record: &LedgerRecord) {
        self.records += 1;
        *self.counts_by_kind.entry(record.kind()).or_insert(0) += 1;
        *self.counts_by_outcome.entry(record.outcome()).or_insert(0) += 1;
        if let Some(total_ms) = total_ms_of(record) {
            self.total_samples.push(total_ms);
        }
    }

    fn into_day(self, day: String) -> CompactDay {
        let abstain = self
            .counts_by_outcome
            .get(&RecordOutcome::Abstain)
            .copied()
            .unwrap_or(0);
        let degraded = self
            .counts_by_outcome
            .get(&RecordOutcome::Degraded)
            .copied()
            .unwrap_or(0);
        let records = self.records.max(1);
        CompactDay {
            total_ms: LatencySummary::from_values(&self.total_samples),
            day,
            records: self.records,
            counts_by_kind: self.counts_by_kind,
            counts_by_outcome: self.counts_by_outcome,
            empty_rate: abstain as f64 / records as f64,
            degraded_rate: degraded as f64 / records as f64,
        }
    }
}

/// The `total_ms` one record's raw payload carries: a finite, non-negative
/// number. Records without a payload, without the field or with an unusable
/// value contribute no sample (the bench sanitization rule).
fn total_ms_of(record: &LedgerRecord) -> Option<f64> {
    let value: serde_json::Value = serde_json::from_str(record.raw_payload()?).ok()?;
    let total_ms = value.get("total_ms")?.as_f64()?;
    if total_ms.is_finite() && total_ms >= 0.0 {
        Some(total_ms)
    } else {
        None
    }
}

/// The per (UTC day × record kind) aggregates of the unpruned records, in
/// ascending day order. Pruned (tombstoned) records are excluded.
#[must_use]
pub fn compact_days(snapshot: &LedgerSnapshot) -> Vec<CompactDay> {
    let mut by_day: BTreeMap<String, DayTally> = BTreeMap::new();
    for record in snapshot.unpruned_records() {
        by_day
            .entry(utc_day(record.started_at_ms()))
            .or_default()
            .absorb(&record);
    }
    by_day
        .into_iter()
        .map(|(day, tally)| tally.into_day(day))
        .collect()
}

/// The default compact archive path for a ledger at `now_ms`:
/// `<ledger-dir>/<ledger-stem>.compact-<YYYYMMDDTHHMMSSZ>.json`.
#[must_use]
pub fn default_archive_path(ledger_path: &Path, now_ms: i64) -> PathBuf {
    let stem = ledger_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ledger".to_owned());
    let name = format!("{stem}.compact-{}.json", utc_stamp_ms(now_ms));
    match ledger_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Writes the compact archive document for `snapshot` (aggregated from the
/// ledger at `ledger_path`) to `out_path`. The caller reads the ledger first,
/// so a malformed ledger never reaches this write.
pub fn write_compact_archive(
    snapshot: &LedgerSnapshot,
    ledger_path: &Path,
    out_path: &Path,
) -> LedgerResult<()> {
    let days = compact_days(snapshot);
    let records: u64 = days.iter().map(CompactDay::records).sum();
    let document = json!({
        "schema": COMPACT_SCHEMA_ID,
        "ledger": ledger_path.display().to_string(),
        "records": records,
        "days": days.iter().map(compact_day_json).collect::<Vec<Value>>(),
        "disclosure": LEDGER_DISCLOSURE,
    });
    let text = serde_json::to_string_pretty(&document)
        .map_err(|error| LedgerError::Encoding(error.to_string()))?;
    fs::write(out_path, text + "\n")
        .map_err(|error| LedgerError::Storage(format!("{}: {error}", out_path.display())))
}

fn compact_day_json(day: &CompactDay) -> Value {
    json!({
        "day": day.day(),
        "records": day.records(),
        "counts_by_kind": day.counts_by_kind()
            .iter()
            .map(|(kind, count)| (kind.as_str().to_string(), json!(count)))
            .collect::<BTreeMap<String, Value>>(),
        "counts_by_outcome": day.counts_by_outcome()
            .iter()
            .map(|(outcome, count)| (outcome.as_str().to_string(), json!(count)))
            .collect::<BTreeMap<String, Value>>(),
        "empty_rate": day.empty_rate(),
        "degraded_rate": day.degraded_rate(),
        "total_ms": day.total_ms().map(|summary| json!({
            "samples": summary.samples(),
            "p50": summary.p50(),
            "p95": summary.p95(),
        })),
    })
}

/// Purges the compact archives in the ledger's directory that are older than
/// `keep_days` days at `now_ms`: only files matching the compact archive
/// naming pattern `<ledger-stem>.compact-<YYYYMMDDTHHMMSSZ>.json` are ever
/// removed — never the ledger itself, its rotation siblings or any other
/// file. Returns the removed paths in sorted order. Archives are derived
/// data: every one of them is regenerable from the ledger.
pub fn purge_compact_archives(
    ledger_path: &Path,
    keep_days: i64,
    now_ms: i64,
) -> LedgerResult<Vec<PathBuf>> {
    let Some(dir) = ledger_path.parent() else {
        return Ok(Vec::new());
    };
    let Some(stem) = ledger_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
    else {
        return Ok(Vec::new());
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        // A missing directory holds no archives: nothing to purge.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(LedgerError::Storage(format!("{}: {error}", dir.display())));
        }
    };
    // Second-truncated now: an archive stamped this very second is never
    // "older than 0 days".
    let cutoff_ms = now_ms.div_euclid(1_000) * 1_000 - keep_days.saturating_mul(86_400_000);
    let prefix = format!("{stem}.compact-");
    let mut purged: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stamp) = name
            .strip_prefix(prefix.as_str())
            .and_then(|rest| rest.strip_suffix(".json"))
        else {
            continue;
        };
        let Some(stamp_ms) = stamp_to_ms(stamp) else {
            continue;
        };
        if stamp_ms >= cutoff_ms {
            continue;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        fs::remove_file(&path)
            .map_err(|error| LedgerError::Storage(format!("{}: {error}", path.display())))?;
        purged.push(path);
    }
    purged.sort();
    Ok(purged)
}

/// The UTC day `YYYY-MM-DD` of an epoch-millisecond instant.
fn utc_day(millis: i64) -> String {
    let (year, month, day) = civil_from_days(millis.div_euclid(86_400_000));
    format!("{year:04}-{month:02}-{day:02}")
}

/// The UTC stamp `YYYYMMDDTHHMMSSZ` of an epoch-millisecond instant (the
/// rotation stamp shape).
fn utc_stamp_ms(millis: i64) -> String {
    let secs = millis.div_euclid(1_000);
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    let hour = secs.rem_euclid(86_400) / 3_600;
    let minute = secs.rem_euclid(3_600) / 60;
    let second = secs.rem_euclid(60);
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

/// Parses a `YYYYMMDDTHHMMSSZ` stamp into epoch milliseconds; `None` for any
/// other shape (the purge only matches well-formed stamps).
fn stamp_to_ms(stamp: &str) -> Option<i64> {
    let bytes = stamp.as_bytes();
    if bytes.len() != 16 || bytes[8] != b'T' || bytes[15] != b'Z' {
        return None;
    }
    let digits = |range: std::ops::Range<usize>| -> Option<i64> {
        stamp[range.clone()]
            .parse()
            .ok()
            .filter(|_| stamp[range].chars().all(|c| c.is_ascii_digit()))
    };
    let year = digits(0..4)?;
    let month = digits(4..6)?;
    let day = digits(6..8)?;
    let hour = digits(9..11)?;
    let minute = digits(11..13)?;
    let second = digits(13..15)?;
    if !(1..=12).contains(&month) || !(0..=23).contains(&hour) || minute > 59 || second > 59 {
        return None;
    }
    let days = days_from_civil(year, month as u32, day as u32)?;
    Some(days * 86_400_000 + hour * 3_600_000 + minute * 60_000 + second * 1_000)
}

/// Days since the Unix epoch to a proleptic Gregorian `(year, month, day)`
/// (Howard Hinnant's `civil_from_days`), std-only. Mirrors the private
/// helper in [`crate::ledger`].
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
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
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    if month < 1 || month > 12 || day < 1 || day > 31 {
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

/// The current epoch milliseconds (the only clock read of the module, used
/// for the archive stamp and the purge window).
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as i64)
        .unwrap_or(0)
}