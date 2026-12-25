use std::collections::BTreeMap;
use std::sync::Mutex;

use rhizoma_observability::{
    Event, EventSink, Level, NoopSink, Observer, REDACTED,
};

fn sample_fields() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("token".to_string(), "abc123".to_string()),
        ("password".to_string(), "hunter2".to_string()),
        (
            "note".to_string(),
            "sk-live-abcdefgh12345678".to_string(),
        ),
        ("count".to_string(), "5".to_string()),
    ])
}

#[test]
fn event_new_redacts_message_and_fields() {
    let event = Event::new(
        Level::Info,
        "rhizoma::test",
        "token=abc123 and sk-live-abcdefgh12345678",
        sample_fields(),
        1234,
    );

    assert_eq!(event.level(), Level::Info);
    assert_eq!(event.target(), "rhizoma::test");
    assert_eq!(event.timestamp_ms(), 1234);
    assert!(!event.message().contains("abc123"), "message: {}", event.message());
    assert!(
        !event.message().contains("sk-live-abcdefgh12345678"),
        "message: {}",
        event.message()
    );
    assert!(event.message().contains(REDACTED));
    assert_eq!(event.fields()["token"], REDACTED);
    assert_eq!(event.fields()["password"], REDACTED);
    assert_eq!(event.fields()["note"], REDACTED);
    assert_eq!(event.fields()["count"], "5");
}

#[test]
fn redacted_accessor_is_idempotent() {
    let event = Event::new(
        Level::Warn,
        "rhizoma::test",
        "Bearer abcdef123456",
        sample_fields(),
        9,
    );
    let again = event.redacted();
    assert_eq!(again, event);
    assert!(event.is_redacted());
}

#[test]
fn event_serde_roundtrip_and_deserialize_redacts() {
    let event = Event::new(
        Level::Error,
        "rhizoma::test",
        "token=abc123",
        sample_fields(),
        77,
    );
    let json = serde_json::to_string(&event).expect("serialize");
    let back: Event = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, event);

    let raw = serde_json::json!({
        "level": "warn",
        "target": "rhizoma::test",
        "message": "token=supersecret123",
        "fields": { "password": "hunter2", "count": "5" },
        "timestamp_ms": 42u64
    });
    let injected: Event = serde_json::from_value(raw).expect("deserialize injected event");
    assert_eq!(injected.level(), Level::Warn);
    assert_eq!(injected.message(), format!("token={REDACTED}"));
    assert_eq!(injected.fields()["password"], REDACTED);
    assert_eq!(injected.fields()["count"], "5");
    assert_eq!(injected.timestamp_ms(), 42);
}

#[test]
fn level_ordering_and_display() {
    assert!(Level::Debug < Level::Info);
    assert!(Level::Info < Level::Warn);
    assert!(Level::Warn < Level::Error);
    assert_eq!(Level::Debug.as_str(), "debug");
    assert_eq!(Level::Info.to_string(), "info");
    assert_eq!(Level::Warn.to_string(), "warn");
    assert_eq!(Level::Error.to_string(), "error");
}

#[test]
fn observer_and_sink_traits_are_object_safe() {
    struct RecordingObserver(Mutex<Vec<Event>>);
    impl Observer for RecordingObserver {
        fn record(&self, event: &Event) {
            self.0.lock().expect("lock").push(event.clone());
        }
    }

    let boxed: Box<dyn Observer> = Box::new(RecordingObserver(Mutex::new(Vec::new())));
    let event = Event::new(Level::Info, "rhizoma::test", "hello", BTreeMap::new(), 1);
    boxed.record(&event);

    let sink: Box<dyn EventSink> = Box::new(NoopSink);
    sink.write(&event);
}
