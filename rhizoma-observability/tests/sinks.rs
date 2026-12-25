use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use rhizoma_observability::{
    Event, EventSink, InMemorySink, Level, NoopSink, TracingSink, DEFAULT_IN_MEMORY_CAPACITY,
};

fn event(timestamp_ms: u64) -> Event {
    Event::new(
        Level::Info,
        "rhizoma::test",
        format!("message {timestamp_ms}"),
        BTreeMap::new(),
        timestamp_ms,
    )
}

#[test]
fn in_memory_sink_keeps_last_events_within_capacity() {
    let sink = InMemorySink::new(3);
    assert_eq!(sink.capacity(), 3);
    assert!(sink.is_empty());

    for i in 0..5 {
        sink.write(&event(i));
    }

    let events = sink.events();
    assert_eq!(events.len(), 3);
    assert_eq!(sink.len(), 3);
    assert!(!sink.is_empty());
    let timestamps: Vec<u64> = events.iter().map(Event::timestamp_ms).collect();
    assert_eq!(timestamps, vec![2, 3, 4]);
}

#[test]
fn in_memory_sink_with_zero_capacity_discards_events() {
    let sink = InMemorySink::new(0);
    sink.write(&event(0));
    assert!(sink.events().is_empty());
}

#[test]
fn in_memory_sink_default_is_bounded() {
    let sink = InMemorySink::default();
    assert_eq!(sink.capacity(), DEFAULT_IN_MEMORY_CAPACITY);
    for i in 0..(DEFAULT_IN_MEMORY_CAPACITY as u64 + 5) {
        sink.write(&event(i));
    }
    assert_eq!(sink.events().len(), DEFAULT_IN_MEMORY_CAPACITY);
}

#[test]
fn in_memory_sink_is_thread_safe() {
    let sink = Arc::new(InMemorySink::new(100));
    thread::scope(|scope| {
        for worker in 0..4u64 {
            let sink = Arc::clone(&sink);
            scope.spawn(move || {
                for i in 0..25u64 {
                    sink.write(&event(worker * 100 + i));
                }
            });
        }
    });
    let events = sink.events();
    assert_eq!(events.len(), 100);
    let mut timestamps: Vec<u64> = events.iter().map(Event::timestamp_ms).collect();
    timestamps.sort_unstable();
    timestamps.dedup();
    assert_eq!(timestamps.len(), 100);
}

#[test]
fn noop_sink_discards_events() {
    let sink = NoopSink::new();
    sink.write(&event(0));
    let boxed: Box<dyn EventSink> = Box::new(NoopSink);
    boxed.write(&event(1));
}

#[test]
fn tracing_sink_is_level_filtered() {
    let sink = TracingSink::new(Level::Warn);
    assert_eq!(sink.min_level(), Level::Warn);
    assert!(!sink.accepts(Level::Debug));
    assert!(!sink.accepts(Level::Info));
    assert!(sink.accepts(Level::Warn));
    assert!(sink.accepts(Level::Error));

    let default_sink = TracingSink::default();
    assert_eq!(default_sink.min_level(), Level::Info);

    // Below-threshold writes are dropped before touching the tracing macros.
    sink.write(&event(0));
}
