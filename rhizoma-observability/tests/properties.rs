use std::collections::BTreeMap;
use std::sync::Arc;

use proptest::prelude::*;
use rhizoma_observability::{
    Event, InMemorySink, Level, ObservabilityConfig, Observer, ObserverHandle, REDACTED,
    RedactionPolicy, truncate_utf8,
};

fn arbitrary_text(max_chars: usize) -> impl Strategy<Value = String> {
    prop::collection::vec(any::<char>(), 0..max_chars)
        .prop_map(|chars| chars.into_iter().collect::<String>())
}

fn long_secret_token() -> impl Strategy<Value = String> {
    "[A-Za-z0-9]{12,32}"
}

fn short_secret_value() -> impl Strategy<Value = String> {
    "[A-Za-z0-9]{8,16}".prop_filter("secret must not be a placeholder substring", |value| {
        !REDACTED.contains(value.as_str())
            && value.chars().any(|c| c.is_ascii_digit())
            && value.chars().any(|c| c.is_ascii_alphabetic())
    })
}

fn secret_shaped_input() -> impl Strategy<Value = (String, String)> {
    prop_oneof![
        long_secret_token().prop_map(|token| {
            let input = format!("Authorization: Bearer {token}");
            (input, token)
        }),
        long_secret_token().prop_map(|token| {
            let input = format!("sk-live-{token}");
            (input, token)
        }),
        long_secret_token().prop_map(|token| {
            let input = format!("ghp_{token}");
            (input, token)
        }),
        "[A-Z0-9]{12,20}".prop_map(|token| {
            let input = format!("AKIA{token}");
            (input, token)
        }),
        (env_key(), short_secret_value()).prop_map(|(key, value)| {
            let input = format!("{key}={value}");
            (input, value)
        }),
        (env_key(), short_secret_value()).prop_map(|(key, value)| {
            let input = format!("{key}=\"{value}\"");
            (input, value)
        }),
        (env_key(), short_secret_value()).prop_map(|(key, value)| {
            let input = format!("{key}=Bearer {value}");
            (input, value)
        }),
        "[0-9a-f]{16,64}"
            .prop_filter("hex blob must contain a hex letter", |value| {
                value.chars().any(|c| c.is_ascii_alphabetic())
            })
            .prop_map(|token| {
                let input = format!("hash={token}");
                (input, token)
            }),
        "[A-Za-z0-9+/]{24,64}"
            .prop_filter("base64 blob must look mixed", |value| {
                value.chars().any(|c| c.is_ascii_uppercase())
                    && value.chars().any(|c| c.is_ascii_lowercase())
                    && value.chars().any(|c| c.is_ascii_digit())
            })
            .prop_map(|token| {
                let input = format!("blob {token} end");
                (input, token)
            }),
    ]
}

fn env_key() -> impl Strategy<Value = &'static str> {
    prop_oneof![
        Just("token"),
        Just("secret"),
        Just("password"),
        Just("api_key"),
        Just("authorization"),
        Just("OPENAI_API_KEY"),
        Just("DB_PASSWORD"),
        Just("X_AUTH_TOKEN"),
    ]
}

proptest! {
    #[test]
    fn redaction_is_idempotent(input in arbitrary_text(120)) {
        let policy = RedactionPolicy;
        let once = policy.redact(&input);
        let twice = policy.redact(&once);
        prop_assert_eq!(&once, &twice);
    }

    #[test]
    fn generated_secret_shaped_strings_never_leak((input, secret) in secret_shaped_input()) {
        let policy = RedactionPolicy;
        let out = policy.redact(&input);
        prop_assert!(
            out.contains(REDACTED),
            "input {:?} was not redacted: {:?}",
            input,
            out
        );
        prop_assert!(
            !out.contains(&secret),
            "secret {:?} leaked in {:?}",
            secret,
            out
        );
        let twice = policy.redact(&out);
        prop_assert_eq!(out, twice);
    }

    #[test]
    fn sensitive_field_values_never_leak(
        key in prop_oneof![
            Just("token"),
            Just("secret"),
            Just("password"),
            Just("api_key"),
            Just("authorization"),
            Just("X-Auth-Token"),
            Just("userPassword"),
            Just("apiKey"),
        ],
        value in short_secret_value(),
    ) {
        let policy = RedactionPolicy;
        let mut fields = BTreeMap::new();
        fields.insert(key.to_string(), value.clone());
        let redacted = policy.redact_fields(&fields);
        prop_assert_eq!(redacted.get(key).map(String::as_str), Some(REDACTED));
        prop_assert_eq!(&policy.redact_fields(&redacted), &redacted);
    }

    #[test]
    fn field_redaction_is_idempotent(
        fields in prop::collection::btree_map(
            "[a-zA-Z_-]{1,24}",
            arbitrary_text(40),
            0..6,
        ),
    ) {
        let policy = RedactionPolicy;
        let once = policy.redact_fields(&fields);
        let twice = policy.redact_fields(&once);
        prop_assert_eq!(&once, &twice);
    }

    #[test]
    fn truncate_utf8_is_a_prefix_within_bound(
        input in arbitrary_text(80),
        max_bytes in 0usize..=64,
    ) {
        let out = truncate_utf8(&input, max_bytes);
        prop_assert!(out.len() <= max_bytes);
        prop_assert!(input.starts_with(&out));
    }

    #[test]
    fn observer_handle_enforces_configured_bounds(
        message in arbitrary_text(120),
        field_value in arbitrary_text(80),
        max_message_bytes in 1usize..=48,
        max_field_bytes in 1usize..=24,
    ) {
        let config = ObservabilityConfig {
            local_only: true,
            max_field_bytes,
            max_message_bytes,
            export_enabled: false,
        };
        let sink = Arc::new(InMemorySink::new(1));
        let handle = ObserverHandle::new(config, sink.clone()).expect("valid bounds");
        let mut fields = BTreeMap::new();
        fields.insert("note".to_string(), field_value);
        fields.insert("token".to_string(), "supersecret".to_string());

        let event = Event::new(Level::Info, "rhizoma::prop", message, fields, 1);
        let sanitized = handle.sanitize(&event);
        prop_assert!(sanitized.message().len() <= max_message_bytes);
        prop_assert!(
            sanitized.fields().values().all(|value| value.len() <= max_field_bytes)
        );

        handle.record(&event);
        let events = sink.events();
        prop_assert_eq!(events.len(), 1);
        prop_assert!(events[0].message().len() <= max_message_bytes);
        prop_assert!(
            events[0].fields().values().all(|value| value.len() <= max_field_bytes)
        );
        let token_field = events[0].fields().get("token").map(String::as_str).unwrap_or_default();
        prop_assert!(REDACTED.starts_with(token_field));
        prop_assert!(!token_field.contains("supersecret"));
    }
}
