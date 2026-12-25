//! Concrete event sinks: bounded in-memory, tracing facade, and no-op.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};

use crate::event::{Event, EventSink, Level};

/// Default capacity of [`InMemorySink`].
pub const DEFAULT_IN_MEMORY_CAPACITY: usize = 256;

/// Bounded ring buffer of recent events, safe to share across threads.
#[derive(Debug)]
pub struct InMemorySink {
    capacity: usize,
    events: Mutex<VecDeque<Event>>,
}

impl InMemorySink {
    /// Creates a sink that keeps at most `capacity` most recent events.
    ///
    /// A capacity of zero discards every event.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            events: Mutex::new(VecDeque::with_capacity(
                capacity.min(DEFAULT_IN_MEMORY_CAPACITY),
            )),
        }
    }

    /// Configured maximum number of retained events.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of events currently retained.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Returns `true` when no event is retained.
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// Snapshot of the retained events, oldest first.
    pub fn events(&self) -> Vec<Event> {
        self.lock().iter().cloned().collect()
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<Event>> {
        self.events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Default for InMemorySink {
    fn default() -> Self {
        Self::new(DEFAULT_IN_MEMORY_CAPACITY)
    }
}

impl EventSink for InMemorySink {
    fn write(&self, event: &Event) {
        if self.capacity == 0 {
            return;
        }
        let mut events = self.lock();
        if events.len() >= self.capacity {
            events.pop_front();
        }
        events.push_back(event.clone());
    }
}

/// Sink that maps events to `tracing` macros, filtered by a minimum level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TracingSink {
    min_level: Level,
}

impl TracingSink {
    /// Creates a sink that emits events with `level >= min_level`.
    pub const fn new(min_level: Level) -> Self {
        Self { min_level }
    }

    /// Configured minimum level.
    pub const fn min_level(&self) -> Level {
        self.min_level
    }

    /// Returns `true` when an event at `level` would be emitted.
    pub fn accepts(&self, level: Level) -> bool {
        level >= self.min_level
    }
}

impl Default for TracingSink {
    fn default() -> Self {
        Self::new(Level::Info)
    }
}

impl EventSink for TracingSink {
    fn write(&self, event: &Event) {
        if !self.accepts(event.level()) {
            return;
        }
        let message = event.message();
        let target = event.target();
        let timestamp_ms = event.timestamp_ms();
        let fields = event.fields();
        match event.level() {
            Level::Debug => tracing::debug!(
                target: "rhizoma_observability",
                event_target = %target,
                timestamp_ms = timestamp_ms,
                fields = ?fields,
                "{}",
                message
            ),
            Level::Info => tracing::info!(
                target: "rhizoma_observability",
                event_target = %target,
                timestamp_ms = timestamp_ms,
                fields = ?fields,
                "{}",
                message
            ),
            Level::Warn => tracing::warn!(
                target: "rhizoma_observability",
                event_target = %target,
                timestamp_ms = timestamp_ms,
                fields = ?fields,
                "{}",
                message
            ),
            Level::Error => tracing::error!(
                target: "rhizoma_observability",
                event_target = %target,
                timestamp_ms = timestamp_ms,
                fields = ?fields,
                "{}",
                message
            ),
        }
    }
}

/// Sink that discards every event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoopSink;

impl NoopSink {
    /// Creates the no-op sink.
    pub const fn new() -> Self {
        Self
    }
}

impl EventSink for NoopSink {
    fn write(&self, _event: &Event) {}
}
