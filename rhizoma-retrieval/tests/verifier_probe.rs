//! Independent verifier probes for T8 item 2 (redaction of the PERSISTED
//! query field). Fixture queries are derived from the request's advertised
//! pattern list, not from the writer's tests. Read-only verification: this
//! file lives only in the verifier's scratch copy.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::{LedgerConfig, RecordKind, RecordOutcome, UsageLedger};
use rhizoma_retrieval::UsageEmission;
use rhizoma_retrieval::telemetry::{QueryDetails, redact_query_secrets};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "verifier-retrieval-{}-{}-{}",
            label,
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).expect("scratch directory must be creatable");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn enabled_ledger(path: &std::path::Path) -> Arc<UsageLedger> {
    let ledger = Arc::new(
        UsageLedger::new(LedgerConfig::new(path).with_enabled(true))
            .expect("an enabled ledger with a path must construct"),
    );
    ledger
        .open_epoch("run-verifier", "0.0.0", 1_000)
        .expect("an enabled ledger must open its epoch");
    ledger
}

/// Emit one query record through the real seam and return the `query` field
/// exactly as PERSISTED in the ledger file on disk (not the in-memory view).
fn persisted_query(path: &std::path::Path, ledger: &Arc<UsageLedger>, query: &str) -> String {
    let emission = UsageEmission::new(Arc::clone(ledger), 2_000);
    assert!(
        emission.emit_with_query_details(
            RecordKind::Query,
            RecordOutcome::Ok,
            "q-verifier",
            &[],
            1.0,
            Some(&QueryDetails {
                query: Some(query.to_string()),
                ..QueryDetails::default()
            }),
        ),
        "the emission must land"
    );
    let text = fs::read_to_string(path).expect("the ledger file must exist");
    let line = text
        .lines()
        .rev()
        .find(|line| line.contains("\"type\":\"record\""))
        .expect("a record line must exist");
    let value: serde_json::Value = serde_json::from_str(line).expect("the record line is JSON");
    let raw = value["raw_payload"]
        .as_str()
        .expect("the record carries a payload");
    let payload: serde_json::Value = serde_json::from_str(raw)
        .unwrap_or_else(|error| panic!("the payload is JSON ({error}): {raw}"));
    payload["query"]
        .as_str()
        .expect("the payload carries the query field")
        .to_string()
}

#[test]
fn verifier_each_advertised_pattern_is_redacted_in_the_persisted_query_field() {
    let scratch = Scratch::new("patterns");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    // sk- provider key: secret gone, benign framing verbatim.
    let stored = persisted_query(&path, &ledger, "connect with sk-projAbCdEf1234567890Zz now");
    assert!(
        !stored.contains("sk-projAbCdEf1234567890Zz") && stored.contains("[REDACTED]"),
        "sk- span redacted: {stored}"
    );
    assert!(
        stored.starts_with("connect with ") && stored.ends_with(" now"),
        "benign framing verbatim: {stored}"
    );

    // ghp_ provider key.
    let stored = persisted_query(&path, &ledger, "ghp_aaaaBBBB1111cccc2222 token please");
    assert!(
        !stored.contains("ghp_aaaaBBBB1111cccc2222") && stored.contains("[REDACTED]"),
        "ghp_ span redacted: {stored}"
    );

    // gho_ provider key.
    let stored = persisted_query(
        &path,
        &ledger,
        "gho_16C7e42F292c6912E7710c838349A73445d12e30",
    );
    assert!(
        !stored.contains("gho_16C7e42F292c6912E7710c838349A73445d12e30")
            && stored.contains("[REDACTED]"),
        "gho_ span redacted: {stored}"
    );

    // xox[baprs]- provider keys: every letter of the class.
    for prefix in ["xoxb", "xoxp", "xoxa", "xoxr", "xoxs"] {
        let secret = format!("{prefix}-1234567890abcdef");
        let stored = persisted_query(&path, &ledger, &format!("slack {secret} here"));
        assert!(
            !stored.contains(&secret) && stored.contains("[REDACTED]"),
            "{prefix}- span redacted: {stored}"
        );
    }

    // AKIA + exactly 16 uppercase alphanumerics.
    let stored = persisted_query(&path, &ledger, "aws AKIAIOSFODNN7EXAMPLE export");
    assert!(
        !stored.contains("AKIAIOSFODNN7EXAMPLE") && stored.contains("[REDACTED]"),
        "AKIA span redacted: {stored}"
    );

    // Bearer <token> with a >=8-char token: scheme word stays, token goes.
    let stored = persisted_query(
        &path,
        &ledger,
        "call with Bearer eyJhbGciOiJIUzI1NiJ9.9azdqy now",
    );
    assert!(
        !stored.contains("eyJhbGciOiJIUzI1NiJ9.9azdqy") && stored.contains("Bearer [REDACTED]"),
        "Bearer token redacted, scheme word kept: {stored}"
    );

    // secret/token/password/apikey-keyed key=value pairs.
    let stored = persisted_query(&path, &ledger, "password=hunter2two login");
    assert!(
        stored == "password=[REDACTED] login",
        "password= pair redacted, key kept: {stored}"
    );
    let stored = persisted_query(&path, &ledger, "api_key=abc123def456 rest");
    assert!(
        stored == "api_key=[REDACTED] rest",
        "unquoted api_key= pair redacted, key kept: {stored}"
    );
    let stored = persisted_query(&path, &ledger, "CLIENT_SECRET=xyz123456789");
    assert!(
        stored == "CLIENT_SECRET=[REDACTED]",
        "case-insensitive/underscored secret key redacted: {stored}"
    );
    let stored = persisted_query(&path, &ledger, "token=abc12345");
    assert!(
        stored == "token=[REDACTED]",
        "token= pair redacted: {stored}"
    );
}

#[test]
fn verifier_benign_and_boundary_inputs_stay_verbatim_in_the_persisted_query() {
    let scratch = Scratch::new("benign");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    for benign in [
        "how do i restart the nginx server?",
        "sk-abc",                 // suffix < 8 chars: not high-confidence
        "mysk-abcdef123456",      // glued to a word: not a secret
        "myAKIAIOSFODNN7EXAMPLE", // glued prefix: not a secret
        // NOTE: "the bearer of bad news" and "Bearer abc" are NOT in this
        // list: the PRE-EXISTING payload redactor (redact.rs try_bearer,
        // no minimum token length) redacts any `bearer <token>` regardless
        // of T8's 8-char minimum. That defense-in-depth layer is observed
        // and noted, not a T8 defect; the T8-level boundaries are pinned
        // by the direct redact_query_secrets checks below.
        // NOTE: "token=" (empty value) WAS excluded from this list before
        // T9: the PRE-EXISTING payload redactor consumed the JSON string's
        // closing quote as the pair value and corrupted the payload. T9
        // fixed that (an unterminated quoted value is left untouched, so
        // the terminator survives), so the entry is now safe and pins the
        // fix end-to-end through the seam.
        "token=",
        "secretary notes about lunch",
    ] {
        let stored = persisted_query(&path, &ledger, benign);
        assert_eq!(
            stored, benign,
            "benign query persisted verbatim: {benign:?}"
        );
    }

    // T8 redactor boundaries at the pure-function level (the persisted
    // field additionally passes the PRE-EXISTING payload redactor, which
    // redacts e.g. AKIA + 8-char suffixes and long alphanumeric blobs:
    // defense in depth, observed, not a T8 defect).
    assert_eq!(
        redact_query_secrets("AKIAIOSFODNN7EXAMPL"),
        "AKIAIOSFODNN7EXAMPL",
        "15-char AKIA suffix stays below the T8 minimum"
    );
    assert_eq!(
        redact_query_secrets("AKIAIOSFODNN7EXAMPLE"),
        "[REDACTED]",
        "16-char AKIA suffix redacted"
    );
    assert_eq!(
        redact_query_secrets("sk-abcdefg"),
        "sk-abcdefg",
        "7-char sk- suffix stays"
    );
    assert_eq!(
        redact_query_secrets("sk-abcdefgh"),
        "[REDACTED]",
        "8-char sk- suffix redacted"
    );
    assert_eq!(
        redact_query_secrets("Bearer abcdefg"),
        "Bearer abcdefg",
        "7-char bearer token stays"
    );
    assert_eq!(
        redact_query_secrets("Bearer abcdefgh"),
        "Bearer [REDACTED]",
        "8-char bearer token redacted"
    );
}

#[test]
fn verifier_redaction_runs_before_the_two_hundred_char_truncation() {
    let scratch = Scratch::new("truncation");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);

    // 185 benign chars + space + a 23-char sk- secret + benign tail.
    // Truncation-first would cut the secret mid-span at char 200 and
    // persist "sk-projABCDEFGH" verbatim; redaction-first replaces the
    // whole span with [REDACTED] (10 chars) so the 200-char cut lands in
    // the benign tail instead.
    // 186-char benign prefix with no 24+ char alphanumeric run (the
    // pre-existing payload redactor would otherwise eat long blobs), then
    // a 21-char xoxb- secret (unknown to the payload redactor, so only
    // T8's redaction is observed), then a benign tail.
    let prefix = "a ".repeat(93);
    let query = format!("{prefix} xoxb-1234567890abcdef tail-marker");
    let stored = persisted_query(&path, &ledger, &query);

    assert!(
        stored.chars().count() <= 200,
        "the persisted query stays within 200 chars: {}",
        stored.chars().count()
    );
    assert!(
        !stored.contains("xoxb") && !stored.contains("1234567890abcdef"),
        "no fragment of the secret survives truncation: {stored}"
    );
    assert!(
        stored.contains("[REDACTED]"),
        "the redaction span survives the truncation: {stored}"
    );
    // Truncation-first would cut the secret mid-span at char 200 and
    // persist "xoxb-1234567890" verbatim; redaction-first replaces the
    // whole span, so the 200-char cut lands in the benign tail.
    assert!(
        stored.starts_with(&prefix) && stored.ends_with(" ta"),
        "the cut lands in the benign tail after redaction: {stored}"
    );

    // The same ordering holds at the pure-function level.
    let direct = redact_query_secrets(&query);
    assert!(direct.contains("[REDACTED]") && !direct.contains("xoxb"));
}

#[test]
fn verifier_quoted_api_key_value_payload_stays_valid_json_after_the_t9_fix() {
    // History: a quoted `api_key="..."` value used to make the PERSISTED
    // payload invalid JSON. The pre-T8 ledger payload redactor (redact.rs)
    // did not understand JSON escaping: its unquoted-value branch consumed
    // the lone `\` of the `\"` escape as the pair value (a backslash is
    // not a value delimiter), leaving a bare `"` that broke the document —
    // and at the baseline c1839ba it also LEAKED the secret value (the
    // emission-side redaction that hides the value landed in T8). T9 fixed
    // the payload redactor: a JSON-escaped quoted value (`key=\"value\"`)
    // is now recognized and redacted as a unit, so the persisted payload
    // stays valid JSON and the secret never appears.
    let scratch = Scratch::new("quoted-preexisting");
    let path = scratch.path("ledger.jsonl");
    let ledger = enabled_ledger(&path);
    let emission = UsageEmission::new(Arc::clone(&ledger), 2_000);
    assert!(emission.emit_with_query_details(
        RecordKind::Query,
        RecordOutcome::Ok,
        "q-quoted",
        &[],
        1.0,
        Some(&QueryDetails {
            query: Some("api_key=\"with space inside\" rest".to_string()),
            ..QueryDetails::default()
        }),
    ));
    let text = fs::read_to_string(&path).expect("file");
    let line = text
        .lines()
        .rev()
        .find(|l| l.contains("\"type\":\"record\""))
        .expect("record");
    let value: serde_json::Value = serde_json::from_str(line).expect("record json");
    let raw = value["raw_payload"].as_str().expect("payload").to_string();
    let payload: serde_json::Value = serde_json::from_str(&raw)
        .unwrap_or_else(|error| panic!("the T9 fix keeps the payload valid JSON ({error}): {raw}"));
    assert!(
        !raw.contains("with space inside"),
        "the secret value never appears in the payload: {raw}"
    );
    let query = payload["query"].as_str().expect("the query field");
    assert!(
        query.contains("[REDACTED]"),
        "the quoted value is redacted: {raw}"
    );
    assert!(
        query.starts_with("api_key=") && query.ends_with(" rest"),
        "the key and the benign framing stay verbatim: {raw}"
    );
}
