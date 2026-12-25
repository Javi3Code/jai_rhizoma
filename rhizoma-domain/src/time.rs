//! Time primitives, bi-temporal validity (ADR-005) and the injected [`Clock`].
//!
//! Two independent axes are modelled:
//!
//! - **Event time** (world time): [`TimeRange`], a point is `start == end` and an
//!   interval is half-open `[start, end)`.
//! - **Record time** (knowledge time): [`BiTemporal::record_time`], closed by
//!   [`BiTemporal::invalidate`] which sets `invalidated_at` without ever mutating or
//!   erasing the previous state.
//!
//! No function in this crate reads the system clock directly: callers inject a
//! [`Clock`] ([`FixedClock`] in deterministic tests, [`SystemClock`] at the binary edge).

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{DomainError, DomainResult};

/// Minimum accepted timestamp: `0001-01-01T00:00:00Z` in Unix milliseconds.
pub const MIN_TIMESTAMP_MILLIS: i64 = -62_135_596_800_000;

/// Maximum accepted timestamp: `9999-12-31T23:59:59.999Z` in Unix milliseconds.
pub const MAX_TIMESTAMP_MILLIS: i64 = 253_402_300_799_999;

/// A validated instant on the Unix timeline, in milliseconds since the epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "i64", into = "i64")]
pub struct Timestamp(i64);

impl Timestamp {
    /// Builds a timestamp, rejecting values outside the documented range.
    pub fn from_millis(millis: i64) -> DomainResult<Self> {
        if !(MIN_TIMESTAMP_MILLIS..=MAX_TIMESTAMP_MILLIS).contains(&millis) {
            return Err(DomainError::InvalidTimeRange(format!(
                "timestamp {millis} is outside [{MIN_TIMESTAMP_MILLIS}, {MAX_TIMESTAMP_MILLIS}]"
            )));
        }
        Ok(Self(millis))
    }

    /// Returns the instant as Unix milliseconds.
    pub fn millis(self) -> i64 {
        self.0
    }
}

impl TryFrom<i64> for Timestamp {
    type Error = DomainError;

    fn try_from(value: i64) -> Result<Self, Self::Error> {
        Self::from_millis(value)
    }
}

impl From<Timestamp> for i64 {
    fn from(value: Timestamp) -> i64 {
        value.0
    }
}

/// Precision the event-time range was expressed with (ADR-005).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Granularity {
    /// An exact instant.
    #[default]
    Instant,
    /// Millisecond precision.
    Millisecond,
    /// Second precision.
    Second,
    /// Minute precision.
    Minute,
    /// Hour precision.
    Hour,
    /// Day precision.
    Day,
    /// Month precision.
    Month,
    /// Year precision.
    Year,
}

/// Event time (world time) window: a point is `start == end`, an interval is
/// half-open `[start, end)`; `None` bounds are unbounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TimeRange {
    /// Inclusive start of the window, or unbounded when `None`.
    pub start: Option<Timestamp>,
    /// Exclusive end of the window, or unbounded when `None`.
    pub end: Option<Timestamp>,
    /// Precision the range was expressed with.
    pub granularity: Granularity,
}

impl TimeRange {
    /// Builds a range, rejecting an inverted window (`start > end`).
    pub fn new(
        start: Option<Timestamp>,
        end: Option<Timestamp>,
        granularity: Granularity,
    ) -> DomainResult<Self> {
        let range = Self {
            start,
            end,
            granularity,
        };
        range.validate()?;
        Ok(range)
    }

    /// Builds a point range (`start == end`) at an exact instant.
    pub fn point(at: Timestamp) -> Self {
        Self {
            start: Some(at),
            end: Some(at),
            granularity: Granularity::Instant,
        }
    }

    /// Rejects an inverted window.
    pub fn validate(&self) -> DomainResult<()> {
        if let (Some(start), Some(end)) = (self.start, self.end) {
            if start > end {
                return Err(DomainError::InvalidTimeRange(format!(
                    "start {} is later than end {}",
                    start.millis(),
                    end.millis()
                )));
            }
        }
        Ok(())
    }

    /// True when the range is a point (`start == end`).
    pub fn is_point(&self) -> bool {
        matches!((self.start, self.end), (Some(start), Some(end)) if start == end)
    }

    /// Membership: half-open intervals include `start` and exclude `end`; a point
    /// contains only its own instant.
    pub fn contains(&self, at: Timestamp) -> bool {
        match (self.start, self.end) {
            (Some(start), Some(end)) if start == end => at == start,
            (Some(start), Some(end)) => at >= start && at < end,
            (Some(start), None) => at >= start,
            (None, Some(end)) => at < end,
            (None, None) => true,
        }
    }

    /// Symmetric overlap test for half-open windows and points.
    pub fn overlaps(&self, other: &Self) -> bool {
        if self.is_point() {
            if let Some(at) = self.start {
                return other.contains(at);
            }
        }
        if other.is_point() {
            if let Some(at) = other.start {
                return self.contains(at);
            }
        }
        let self_starts_before_other_ends = match (self.start, other.end) {
            (Some(start), Some(end)) => start < end,
            _ => true,
        };
        let other_starts_before_self_ends = match (other.start, self.end) {
            (Some(start), Some(end)) => start < end,
            _ => true,
        };
        self_starts_before_other_ends && other_starts_before_self_ends
    }
}

/// Bi-temporal state of one record version: event time plus record (knowledge) time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiTemporal {
    /// Event time (world time) of the fact, when the record states one.
    pub event_time: Option<TimeRange>,
    /// Record time (knowledge time): when Rhizoma learned this version.
    pub record_time: Timestamp,
    /// Start of the record's own validity window, when bounded.
    pub valid_from: Option<Timestamp>,
    /// End of the record's own validity window, when bounded.
    pub valid_until: Option<Timestamp>,
    /// Closing instant of this version; `None` while the version is open.
    pub invalidated_at: Option<Timestamp>,
}

impl BiTemporal {
    /// Creates an open bi-temporal state at `record_time` with no event time.
    pub fn new(record_time: Timestamp) -> Self {
        Self {
            event_time: None,
            record_time,
            valid_from: None,
            valid_until: None,
            invalidated_at: None,
        }
    }

    /// Sets the event-time range (world time).
    pub fn with_event_time(mut self, event_time: TimeRange) -> Self {
        self.event_time = Some(event_time);
        self
    }

    /// Sets and validates the record's own validity window.
    pub fn with_validity(
        mut self,
        valid_from: Option<Timestamp>,
        valid_until: Option<Timestamp>,
    ) -> DomainResult<Self> {
        self.valid_from = valid_from;
        self.valid_until = valid_until;
        self.validate()?;
        Ok(self)
    }

    /// Rejects inverted windows, invalid event-time ranges and an invalidation
    /// that precedes the record time.
    pub fn validate(&self) -> DomainResult<()> {
        if let Some(event_time) = &self.event_time {
            event_time.validate()?;
        }
        if let (Some(from), Some(until)) = (self.valid_from, self.valid_until) {
            if from > until {
                return Err(DomainError::InvalidTimeRange(format!(
                    "valid_from {} is later than valid_until {}",
                    from.millis(),
                    until.millis()
                )));
            }
        }
        if let Some(invalidated_at) = self.invalidated_at {
            if invalidated_at < self.record_time {
                return Err(DomainError::InvalidInvalidation(format!(
                    "invalidation at {} precedes record time {}",
                    invalidated_at.millis(),
                    self.record_time.millis()
                )));
            }
        }
        Ok(())
    }

    /// As-of reconstruction on record time: this version was the known state at
    /// `query_time` when it had already been recorded and was not yet superseded.
    pub fn is_valid_at(&self, query_time: Timestamp) -> bool {
        self.record_time <= query_time
            && self
                .invalidated_at
                .is_none_or(|invalidated_at| query_time < invalidated_at)
    }

    /// True when this version was already closed at `query_time`.
    pub fn is_superseded_at(&self, query_time: Timestamp) -> bool {
        self.invalidated_at
            .is_some_and(|invalidated_at| query_time >= invalidated_at)
    }

    /// Returns a closed copy: sets `invalidated_at = at` enforcing monotonic record
    /// time (`at >= record_time`) and rejecting a second invalidation.
    pub fn invalidate(&self, at: Timestamp) -> DomainResult<Self> {
        if let Some(existing) = self.invalidated_at {
            return Err(DomainError::InvalidInvalidation(format!(
                "already invalidated at {}",
                existing.millis()
            )));
        }
        if at < self.record_time {
            return Err(DomainError::InvalidInvalidation(format!(
                "invalidation at {} precedes record time {}",
                at.millis(),
                self.record_time.millis()
            )));
        }
        let mut next = self.clone();
        next.invalidated_at = Some(at);
        Ok(next)
    }

    /// True when this state is a successor of `previous`: the previous version is
    /// closed and this version's record time is not earlier than the closing instant.
    pub fn supersedes(&self, previous: &Self) -> bool {
        previous.invalidated_at.is_some_and(|closed_at| {
            self.record_time >= closed_at && closed_at >= previous.record_time
        })
    }
}

/// Injected clock (ADR-005/ADR-015: no library function reads the system clock).
pub trait Clock: Send + Sync {
    /// Returns the current instant.
    fn now(&self) -> Timestamp;
}

/// Deterministic clock for tests and replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedClock {
    now: Timestamp,
}

impl FixedClock {
    /// Creates a clock fixed at an instant.
    pub fn new(now: Timestamp) -> Self {
        Self { now }
    }
}

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        self.now
    }
}

/// System clock, allowed only at the binary edge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Timestamp {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
            });
        let clamped = millis.clamp(MIN_TIMESTAMP_MILLIS, MAX_TIMESTAMP_MILLIS);
        Timestamp::from_millis(clamped).unwrap_or(Timestamp(0))
    }
}
