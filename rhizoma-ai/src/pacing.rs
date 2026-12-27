//! Opt-in pacing for sequential batch jobs. No global state or stored inputs.
//!
//! Keep one pacer per upstream quota pool, not per request. A pacer meters
//! calls, not internal retries: disable provider retries when each wire request
//! must be accounted for. It does not coordinate other processes or clients.

use std::num::NonZeroU32;
use std::time::{Duration, Instant};

/// Evenly spaces starts; the first call is immediate and idle time earns no burst.
/// Use monotonic timestamps from the same clock for all calls on a pacer.
///
/// ```
/// use rhizoma_ai::{EmbedRequest, Embedder, LocalHashEmbedder, pacing::BatchPacer};
/// use std::{num::NonZeroU32, time::Duration};
/// let mut pool = BatchPacer::new(NonZeroU32::new(120).unwrap());
/// let model = LocalHashEmbedder::default();
/// let request = EmbedRequest::documents(&["example".to_owned()]);
/// let result = pool.run(Duration::ZERO, || model.embed(&request));
/// assert_eq!(result.unwrap().unwrap().len(), 1);
/// ```
#[derive(Debug)]
pub struct BatchPacer {
    interval: Duration,
    hold: Option<(Instant, Duration)>,
    started: u64,
    waited: Duration,
}

impl BatchPacer {
    /// Choose a share of the upstream requests-per-minute limit.
    #[must_use]
    pub fn new(requests_per_minute: NonZeroU32) -> Self {
        let nanos = 60_000_000_000_u64.div_ceil(u64::from(requests_per_minute.get()));
        Self {
            interval: Duration::from_nanos(nanos),
            hold: None,
            started: 0,
            waited: Duration::ZERO,
        }
    }

    fn remaining(&self, now: Instant) -> Duration {
        self.hold.map_or(Duration::ZERO, |(since, delay)| {
            // A delayed hint may carry a timestamp older than the active hold.
            // Compare both deadlines relative to that timestamp, without adding
            // an untrusted duration to an Instant.
            if now < since {
                delay.saturating_add(since.duration_since(now))
            } else {
                delay.saturating_sub(now.duration_since(since))
            }
        })
    }

    /// Extend the hold with a caller-supplied backoff (e.g. a validated
    /// `Retry-After` delay). Does not sleep or retry a failed operation.
    pub fn defer_for(&mut self, now: Instant, delay: Duration) {
        if delay > self.remaining(now) {
            self.hold = Some((now, delay));
        }
    }

    /// Record one start now or return the remaining delay without reserving it.
    pub fn try_start(&mut self, now: Instant) -> Result<(), Duration> {
        let delay = self.remaining(now);
        if !delay.is_zero() {
            return Err(delay);
        }
        self.hold = Some((now, self.interval));
        self.started = self.started.saturating_add(1);
        Ok(())
    }

    /// Run once if the required local wait fits `max_wait`, otherwise return
    /// that delay without calling `request`. The budget covers requested sleep,
    /// not OS scheduling or the provider's own execution time. Provider errors
    /// count as starts and are returned unchanged inside `Ok`.
    pub fn run<T>(
        &mut self,
        max_wait: Duration,
        request: impl FnOnce() -> T,
    ) -> Result<T, Duration> {
        let now = Instant::now();
        let delay = self.remaining(now);
        if delay > max_wait {
            return Err(delay);
        }
        if !delay.is_zero() {
            std::thread::sleep(delay);
            self.waited = self.waited.saturating_add(now.elapsed());
        }
        self.try_start(Instant::now())?;
        Ok(request())
    }

    /// Total admitted calls including failures; excludes rejected attempts.
    #[must_use]
    pub fn started(&self) -> u64 {
        self.started
    }

    /// Observed local sleep time inside `run`, excluding network/queue time.
    #[must_use]
    pub fn waited(&self) -> Duration {
        self.waited
    }
}
