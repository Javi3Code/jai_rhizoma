use std::collections::BTreeMap;

use rhizoma_observability::redact::{is_sensitive_key, redact, redact_fields};
use rhizoma_observability::{REDACTED, RedactionPolicy};

fn policy() -> RedactionPolicy {
    RedactionPolicy
}

#[test]
fn redacts_bearer_tokens() {
    let out = policy().redact("authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig");
    assert!(out.contains(&format!("Bearer {REDACTED}")), "out: {out}");
    assert!(!out.contains("eyJhbGciOiJIUzI1NiJ9"), "out: {out}");
    assert!(!out.contains("payload.sig"), "out: {out}");

    let lowercase = policy().redact("bearer abc123XYZ");
    assert!(lowercase.contains(REDACTED), "out: {lowercase}");
    assert!(!lowercase.contains("abc123XYZ"), "out: {lowercase}");
}

#[test]
fn redacts_provider_style_keys() {
    let sk = policy().redact("key sk-proj-AbCdEf1234567890 end");
    assert!(!sk.contains("sk-proj-AbCdEf1234567890"), "out: {sk}");
    assert!(sk.contains(REDACTED), "out: {sk}");

    let ghp = policy().redact("ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789");
    assert!(!ghp.contains("ghp_AbCdEf"), "out: {ghp}");
    assert!(ghp.contains(REDACTED), "out: {ghp}");

    let akia = policy().redact("aws=AKIAIOSFODNN7EXAMPLE");
    assert!(!akia.contains("AKIAIOSFODNN7EXAMPLE"), "out: {akia}");
    assert!(akia.contains(REDACTED), "out: {akia}");

    // `sk-` inside a longer word is not a provider key and must not be redacted.
    assert_eq!(
        policy().redact("task-notasecretidentifier"),
        "task-notasecretidentifier"
    );
}

#[test]
fn redacts_env_like_pairs() {
    for (input, secret) in [
        ("OPENAI_API_KEY=plainvalue123", "plainvalue123"),
        ("DB_PASSWORD=hunter2", "hunter2"),
        ("client_secret=abc123", "abc123"),
        ("auth_token=tok_abcdef123456", "tok_abcdef123456"),
        ("Authorization=BearerValue123", "BearerValue123"),
        ("AUTH_TOKEN=Bearer abcdef123456", "abcdef123456"),
    ] {
        let out = policy().redact(input);
        assert!(!out.contains(secret), "leaked {secret} in {out}");
        assert!(out.contains(REDACTED), "missing placeholder in {out}");
    }

    let quoted = policy().redact("TOKEN=\"supersecret\"");
    assert_eq!(quoted, format!("TOKEN=\"{REDACTED}\""));

    // Plain, non-secret assignments must stay readable.
    assert_eq!(policy().redact("count=5"), "count=5");
    assert_eq!(policy().redact("result=ok"), "result=ok");
}

#[test]
fn redacts_long_hex_and_base64_like_blobs() {
    let hex64 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let out = policy().redact(hex64);
    assert_eq!(out, REDACTED);

    let hex_upper = "DEADBEEFDEADBEEFDEADBEEFDEADBEEF";
    assert_eq!(policy().redact(hex_upper), REDACTED);

    let hex16 = "deadbeefdeadbeef";
    assert_eq!(policy().redact(hex16), REDACTED);

    let base64_like = "AbCdEfGhIjKlMnOpQrStUvWx1234567890";
    let out = policy().redact(base64_like);
    assert_eq!(out, REDACTED);

    // Ordinary words are not secret-shaped.
    let plain = "supercalifragilisticexpialidocious";
    assert_eq!(policy().redact(plain), plain);
    let camel = "CamelCaseIdentifierWithoutAnyDigitsHere";
    assert_eq!(policy().redact(camel), camel);
}

#[test]
fn redacts_sensitive_field_names_regardless_of_shape() {
    let fields = BTreeMap::from([
        ("token".to_string(), "abc".to_string()),
        ("secret".to_string(), "s".to_string()),
        ("password".to_string(), "hunter2".to_string()),
        ("api_key".to_string(), "k".to_string()),
        ("apiKey".to_string(), "k2".to_string()),
        ("X-Api-Key".to_string(), "k3".to_string()),
        ("Authorization".to_string(), "Basic xyz".to_string()),
        ("nested_auth_token".to_string(), "short".to_string()),
        ("count".to_string(), "5".to_string()),
        ("note".to_string(), "hello world".to_string()),
        ("leaked".to_string(), "sk-live-abcdefgh12345678".to_string()),
    ]);

    let redacted = policy().redact_fields(&fields);
    for key in [
        "token",
        "secret",
        "password",
        "api_key",
        "apiKey",
        "X-Api-Key",
        "Authorization",
        "nested_auth_token",
    ] {
        assert_eq!(
            redacted.get(key).map(String::as_str),
            Some(REDACTED),
            "key {key}"
        );
    }
    assert_eq!(redacted["count"], "5");
    assert_eq!(redacted["note"], "hello world");
    assert_eq!(redacted["leaked"], REDACTED);
}

#[test]
fn sensitive_key_detection_matches_the_documented_tokens() {
    for key in [
        "token",
        "access_token",
        "secret",
        "client_secret",
        "password",
        "userPassword",
        "api_key",
        "X-Api-Key",
        "apiKey",
        "authorization",
        "Authorization",
    ] {
        assert!(is_sensitive_key(key), "expected sensitive: {key}");
    }
    for key in ["count", "note", "target", "message", "user", "id"] {
        assert!(!is_sensitive_key(key), "expected non-sensitive: {key}");
    }
}

#[test]
fn module_functions_use_the_default_policy() {
    assert_eq!(redact("token=abc123"), format!("token={REDACTED}"));
    let fields = BTreeMap::from([("password".to_string(), "x".to_string())]);
    assert_eq!(
        redact_fields(&fields).get("password").map(String::as_str),
        Some(REDACTED)
    );
}

#[test]
fn redaction_is_deterministic_and_does_not_over_redact_plain_text() {
    let input = "user ada opened workspace; count=5; status=ok on 2026-12-24";
    let first = policy().redact(input);
    let second = policy().redact(input);
    assert_eq!(first, second);
    assert_eq!(first, input);
}

// ---------------------------------------------------------------------------
// T9 (the T8 verifier's pre-existing finding): the payload redactor must
// understand JSON escaping. A persisted payload carries its string values
// JSON-escaped, so a quoted secret arrives as `key=\"value\"` — the pair
// scanner must redact it and keep the document parseable — and a trailing
// `key=` must not let the scanner consume the JSON string terminator.
// ---------------------------------------------------------------------------

#[test]
fn json_escaped_quoted_secret_values_are_redacted_and_the_document_stays_parseable() {
    // The JSON-escaped quoted secret under a secret key: the value goes and
    // the surrounding JSON stays valid.
    let out = redact(r#"{"query":"call api_key=\"my secret value\" now"}"#);
    assert_eq!(
        out,
        r#"{"query":"call api_key=\"[REDACTED]\" now"}"#
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&out).expect("the redacted document must stay valid JSON");
    let query = parsed["query"].as_str().expect("the query field");
    assert!(!query.contains("my secret value"), "the secret is gone: {out}");
    assert!(query.contains(REDACTED), "the value is redacted: {out}");

    // A secret-shaped value under a non-secret key is redacted too (the
    // shape rule fires regardless of the key).
    let shaped = redact(r#"{"note":"sk-abc123456789xyz"}"#);
    assert!(
        !shaped.contains("sk-abc123456789xyz"),
        "the secret-shaped value is gone: {shaped}"
    );

    // Benign quoted text under a non-secret key stays verbatim.
    let benign = redact(r#"{"query":"note=\"plain words\" ok"}"#);
    assert_eq!(
        benign,
        r#"{"query":"note=\"plain words\" ok"}"#,
        "benign quoted text stays verbatim"
    );
}

#[test]
fn a_trailing_key_with_no_value_leaves_the_text_untouched() {
    // The `"` after `=` is the JSON string terminator, not a value quote:
    // the scanner must not consume it (the pre-T9 corruption).
    let out = redact(r#"{"query":"find token="}"#);
    assert_eq!(out, r#"{"query":"find token="}"#);
    let parsed: serde_json::Value =
        serde_json::from_str(&out).expect("the document must stay valid JSON");
    assert_eq!(parsed["query"].as_str(), Some("find token="));
}

// ---------------------------------------------------------------------------
// T15 (R2-002, the T9 review's pre-existing finding): the payload redactor
// must keep a JSON payload parseable REGARDLESS of which field follows the
// query. T9 fixed the trailing-`key=` corruption only for the query-last
// order (the scan runs into end-of-input and leaves the pair untouched); with
// another field after the query the bare-quote scan consumed the JSON string
// terminator plus the next field's opening quote and broke the document.
// ---------------------------------------------------------------------------

#[test]
fn a_trailing_sensitive_key_keeps_the_payload_valid_json_in_every_field_order() {
    // A query ending with a sensitive `key=` carries no value: in the
    // persisted JSON the `"` after `=` is the string terminator, never a
    // value quote. The redactor must leave the pair untouched whichever
    // field follows the query — the document stays valid JSON and no field
    // is swallowed (R2-002).
    for payload in [
        r#"{"query":"find token=","n_results":3}"#,
        r#"{"query":"find token=","n_results":3,"n_candidates":7}"#,
        r#"{"query":"find password=","empty_reason":"low_lexical_signal"}"#,
        r#"{"query":"find api_key=","n_results":0,"empty_reason":"no_candidates"}"#,
        r#"{"query":"find secret=","agent_scope":"agent-1","n_results":3}"#,
        r#"{"query":"find token="}"#,
        // Whitespace between the terminator and the next structural
        // character is valid JSON and must not reopen the scan.
        r#"{"query":"find token=" ,"n_results":3}"#,
        "{\"query\":\"find token=\"\t,\"n_results\":3}",
    ] {
        let out = redact(payload);
        // Nothing in these payloads is secret-shaped: the redaction is a
        // no-op and every field of the input survives verbatim.
        assert_eq!(out, payload, "a trailing key= redacts nothing: {out}");
        // The output parses as JSON in every field order (R2-002).
        serde_json::from_str::<serde_json::Value>(&out)
            .unwrap_or_else(|error| panic!("the payload must stay valid JSON ({error}): {out}"));
    }
}

#[test]
fn a_json_escaped_value_ending_in_an_escaped_backslash_keeps_the_payload_valid() {
    // The quoted value ends with an escaped backslash (`\\`) right before
    // the JSON string terminator: the scan must not read the terminator as
    // the value's closing `\"` — the pre-T15 scan consumed it and broke the
    // document in every field order (R2-002's sibling shape).
    for payload in [
        r#"{"query":"api_key=\"abc\\\\","n_results":3}"#,
        r#"{"query":"api_key=\"abc\\\\"}"#,
        r#"{"query":"api_key=\"abc\\\\","empty_reason":"x","n_results":3}"#,
    ] {
        let out = redact(payload);
        let parsed: serde_json::Value = serde_json::from_str(&out)
            .unwrap_or_else(|error| panic!("the payload must stay valid JSON ({error}): {out}"));
        let query = parsed["query"].as_str().expect("the query field");
        assert!(!query.contains("abc"), "the secret value is gone: {out}");
        assert!(query.contains("[REDACTED]"), "the value is redacted: {out}");
        let input_keys: Vec<String> = serde_json::from_str::<serde_json::Value>(payload)
            .expect("the input is valid JSON")
            .as_object()
            .expect("an object")
            .keys()
            .cloned()
            .collect();
        let output_keys: Vec<String> = parsed
            .as_object()
            .expect("an object")
            .keys()
            .cloned()
            .collect();
        assert_eq!(
            output_keys, input_keys,
            "no field is swallowed by the redaction: {out}"
        );
    }
}

#[test]
fn a_trailing_single_quote_keeps_the_following_fields_intact() {
    // The query ends with `token='`: json_escape does not escape `'`, so the
    // `'` is the last content char of the JSON string value, followed by the
    // string terminator `"`. The redactor must not scan across the field
    // boundary to a `'` in a later field and swallow everything between
    // (the pre-T15 scan consumed the terminator, the next field and its
    // opening quote).
    let payload = r#"{"query":"find token='","note":"it's","n_results":3}"#;
    let out = redact(payload);
    let parsed: serde_json::Value = serde_json::from_str(&out)
        .unwrap_or_else(|error| panic!("the payload must stay valid JSON ({error}): {out}"));
    assert_eq!(parsed["query"].as_str(), Some("find token='"));
    assert_eq!(parsed["note"].as_str(), Some("it's"));
    assert_eq!(parsed["n_results"], serde_json::json!(3));
}

// ---------------------------------------------------------------------------
// T15 item 3 (the T9 trade-off coverage): the payload-layer redactor leaves
// an unterminated bare quoted value untouched — in a JSON payload the `"`
// after `=` is the string terminator, not a value quote, and the emission-
// side redaction is what catches the secret. Pinned here in every field
// order: the document stays parseable and the pair stays verbatim.
// ---------------------------------------------------------------------------

#[test]
fn an_unterminated_bare_quoted_value_is_left_untouched_and_the_json_stays_valid() {
    for payload in [
        r#"{"query":"find token=","n_results":3}"#,
        r#"{"query":"find token="}"#,
        r#"{"query":"find note=","n_results":3}"#,
        r#"{"query":"find note="}"#,
        r#"{"query":"find token=","empty_reason":"x","n_results":3,"n_candidates":7}"#,
    ] {
        let out = redact(payload);
        let parsed: serde_json::Value = serde_json::from_str(&out)
            .unwrap_or_else(|error| panic!("the payload must stay valid JSON ({error}): {out}"));
        assert_eq!(
            out, payload,
            "an unterminated bare quoted value is left untouched: {out}"
        );
        assert!(
            parsed["query"].as_str().is_some(),
            "the query field survives: {out}"
        );
    }
}
