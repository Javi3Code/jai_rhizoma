use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use rhizoma_observability::{Event, EventSink, Level, TracingSink};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Metadata, Subscriber};

#[derive(Debug, Default)]
struct FieldVisitor {
    message: Option<String>,
    fields: Vec<String>,
    timestamp_ms: Option<u64>,
}

impl Visit for FieldVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "message" => self.message = Some(format!("{value:?}")),
            "fields" => self.fields.push(format!("{value:?}")),
            "event_target" => self.fields.push(format!("event_target={value:?}")),
            other => self.fields.push(format!("{other}={value:?}")),
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "timestamp_ms" {
            self.timestamp_ms = Some(value);
        } else {
            self.fields.push(format!("{}={value}", field.name()));
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields.push(format!("{}={value}", field.name()));
    }
}

type CapturedEvent = (tracing::Level, String, String, String, Option<u64>);

#[derive(Default)]
struct CaptureSubscriber {
    captured: Arc<Mutex<Vec<CapturedEvent>>>,
}

impl Subscriber for CaptureSubscriber {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        let metadata = event.metadata();
        self.captured.lock().expect("lock").push((
            *metadata.level(),
            metadata.target().to_owned(),
            visitor.message.unwrap_or_default(),
            visitor.fields.join(","),
            visitor.timestamp_ms,
        ));
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[test]
fn tracing_sink_filters_by_level_and_maps_events() {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let subscriber = CaptureSubscriber {
        captured: Arc::clone(&captured),
    };
    let sink = TracingSink::new(Level::Warn);

    let fields = BTreeMap::from([
        ("count".to_string(), "5".to_string()),
        ("password".to_string(), "hunter2".to_string()),
    ]);
    let debug_event = Event::new(
        Level::Debug,
        "rhizoma::test",
        "debug hidden",
        BTreeMap::new(),
        1,
    );
    let info_event = Event::new(
        Level::Info,
        "rhizoma::test",
        "info hidden",
        BTreeMap::new(),
        2,
    );
    let warn_event = Event::new(
        Level::Warn,
        "rhizoma::test",
        "warn message",
        fields.clone(),
        3,
    );
    let error_event = Event::new(
        Level::Error,
        "rhizoma::test",
        "error message",
        BTreeMap::new(),
        4,
    );

    tracing::subscriber::with_default(subscriber, || {
        sink.write(&debug_event);
        sink.write(&info_event);
        sink.write(&warn_event);
        sink.write(&error_event);
    });

    let events = captured.lock().expect("lock");
    assert_eq!(events.len(), 2, "captured: {events:?}");

    assert_eq!(events[0].0, tracing::Level::WARN);
    assert_eq!(events[0].1, "rhizoma_observability");
    assert_eq!(events[0].2, "warn message");
    assert!(events[0].3.contains("count"), "fields: {}", events[0].3);
    assert!(
        events[0].3.contains("[REDACTED]"),
        "password field must be redacted: {}",
        events[0].3
    );
    assert!(!events[0].3.contains("hunter2"), "fields: {}", events[0].3);
    assert!(
        events[0].3.contains("rhizoma::test"),
        "fields: {}",
        events[0].3
    );
    assert_eq!(events[0].4, Some(3));

    assert_eq!(events[1].0, tracing::Level::ERROR);
    assert_eq!(events[1].1, "rhizoma_observability");
    assert_eq!(events[1].2, "error message");
    assert_eq!(events[1].4, Some(4));
}
