use std::collections::BTreeMap;
use std::sync::Arc;

use rhizoma_observability::{
    DEFAULT_MAX_FIELD_BYTES, DEFAULT_MAX_MESSAGE_BYTES, Event, EventSink, InMemorySink, Level,
    MAX_BOUND_BYTES, NoopSink, ObservabilityConfig, ObservabilityError, Observer, ObserverHandle,
    REDACTED, truncate_utf8,
};

#[test]
fn default_config_is_valid_and_local_only() {
    let config = ObservabilityConfig::default();
    assert!(config.local_only);
    assert!(!config.export_enabled);
    assert_eq!(config.max_field_bytes, DEFAULT_MAX_FIELD_BYTES);
    assert_eq!(config.max_message_bytes, DEFAULT_MAX_MESSAGE_BYTES);
    assert_eq!(config.validate(), Ok(()));
}

#[test]
fn config_serde_roundtrip() {
    let config = ObservabilityConfig::default();
    let json = serde_json::to_string(&config).expect("serialize");
    let back: ObservabilityConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, config);
    assert_eq!(back.validate(), Ok(()));

    let non_local: ObservabilityConfig = serde_json::from_value(serde_json::json!({
        "local_only": false,
        "max_field_bytes": 16,
        "max_message_bytes": 32,
        "export_enabled": false
    }))
    .expect("deserialize structural config");
    assert_eq!(
        non_local.validate(),
        Err(ObservabilityError::LocalOnlyRequired)
    );
}

#[test]
fn config_validation_enforces_local_only_and_no_export() {
    let config = ObservabilityConfig {
        local_only: false,
        ..ObservabilityConfig::default()
    };
    assert_eq!(
        config.validate(),
        Err(ObservabilityError::LocalOnlyRequired)
    );

    let config = ObservabilityConfig {
        export_enabled: true,
        ..ObservabilityConfig::default()
    };
    assert_eq!(
        config.validate(),
        Err(ObservabilityError::ExportUnsupported)
    );
}

#[test]
fn config_validation_rejects_invalid_bounds() {
    let config = ObservabilityConfig {
        max_field_bytes: 0,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        config.validate(),
        Err(ObservabilityError::InvalidBound {
            field: "max_field_bytes",
            value: 0,
            ..
        })
    ));

    let config = ObservabilityConfig {
        max_message_bytes: 0,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        config.validate(),
        Err(ObservabilityError::InvalidBound {
            field: "max_message_bytes",
            value: 0,
            ..
        })
    ));

    let config = ObservabilityConfig {
        max_field_bytes: MAX_BOUND_BYTES + 1,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        config.validate(),
        Err(ObservabilityError::InvalidBound {
            field: "max_field_bytes",
            max: MAX_BOUND_BYTES,
            ..
        })
    ));

    let config = ObservabilityConfig {
        max_message_bytes: MAX_BOUND_BYTES + 1,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        config.validate(),
        Err(ObservabilityError::InvalidBound {
            field: "max_message_bytes",
            max: MAX_BOUND_BYTES,
            ..
        })
    ));
}

#[test]
fn observer_handle_rejects_invalid_config() {
    let sink: Arc<dyn EventSink> = Arc::new(InMemorySink::new(4));

    let bad_local = ObservabilityConfig {
        local_only: false,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        ObserverHandle::new(bad_local, Arc::clone(&sink)),
        Err(ObservabilityError::LocalOnlyRequired)
    ));

    let bad_export = ObservabilityConfig {
        export_enabled: true,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        ObserverHandle::new(bad_export, Arc::clone(&sink)),
        Err(ObservabilityError::ExportUnsupported)
    ));

    let bad_bound = ObservabilityConfig {
        max_message_bytes: 0,
        ..ObservabilityConfig::default()
    };
    assert!(matches!(
        ObserverHandle::new(bad_bound, Arc::clone(&sink)),
        Err(ObservabilityError::InvalidBound {
            field: "max_message_bytes",
            ..
        })
    ));
}

#[test]
fn observer_handle_dispatches_redacted_bounded_events() {
    let sink = Arc::new(InMemorySink::new(8));
    let handle = ObserverHandle::new(
        ObservabilityConfig {
            local_only: true,
            max_field_bytes: 16,
            max_message_bytes: 32,
            export_enabled: false,
        },
        sink.clone(),
    )
    .expect("valid config");

    assert!(handle.is_local_only());
    assert!(!handle.export_enabled());
    assert_eq!(handle.config().max_message_bytes, 32);

    let fields = BTreeMap::from([
        ("password".to_string(), "supersecretlongvalue".to_string()),
        (
            "note".to_string(),
            "a-message-that-is-way-too-long-for-the-bound".to_string(),
        ),
        ("count".to_string(), "5".to_string()),
    ]);
    let event = Event::new(
        Level::Error,
        "rhizoma::test",
        "Bearer abcdefghijklmnop and a long tail message here",
        fields,
        77,
    );

    handle.record(&event);

    let events = sink.events();
    assert_eq!(events.len(), 1);
    let delivered = &events[0];
    assert_eq!(delivered.level(), Level::Error);
    assert_eq!(delivered.target(), "rhizoma::test");
    assert_eq!(delivered.timestamp_ms(), 77);
    assert!(
        delivered.message().len() <= 32,
        "message: {}",
        delivered.message()
    );
    assert!(delivered.message().starts_with("Bearer [REDACTED]"));
    assert!(!delivered.message().contains("abcdefghijklmnop"));
    assert_eq!(delivered.fields()["password"], REDACTED);
    assert!(delivered.fields()["note"].len() <= 16);
    assert_eq!(delivered.fields()["count"], "5");
}

#[test]
fn observer_handle_sanitize_truncates_utf8_safely() {
    let handle = ObserverHandle::new(
        ObservabilityConfig {
            local_only: true,
            max_field_bytes: 8,
            max_message_bytes: 12,
            export_enabled: false,
        },
        Arc::new(NoopSink),
    )
    .expect("valid config");

    let original = "héllo wörld héllo";
    let event = Event::new(Level::Info, "rhizoma::test", original, BTreeMap::new(), 1);
    let sanitized = handle.sanitize(&event);
    assert!(sanitized.message().len() <= 12);
    assert!(original.starts_with(sanitized.message()));
}

#[test]
fn observer_handle_works_through_observer_trait_object() {
    let sink = Arc::new(InMemorySink::new(2));
    let handle =
        ObserverHandle::new(ObservabilityConfig::default(), sink.clone()).expect("valid config");
    let observer: &dyn Observer = &handle;
    let event = Event::new(
        Level::Info,
        "rhizoma::test",
        "token=abc123",
        BTreeMap::new(),
        5,
    );
    observer.record(&event);
    let events = sink.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].message(), format!("token={REDACTED}"));

    let owned =
        ObserverHandle::from_sink(ObservabilityConfig::default(), NoopSink).expect("valid config");
    Observer::record(&owned, &event);
}

#[test]
fn truncate_utf8_never_splits_a_character() {
    assert_eq!(truncate_utf8("abc", 10), "abc");
    assert_eq!(truncate_utf8("abc", 0), "");
    assert_eq!(truncate_utf8("aé", 1), "a");
    assert_eq!(truncate_utf8("aé", 2), "a");
    assert_eq!(truncate_utf8("aé", 3), "aé");
}
