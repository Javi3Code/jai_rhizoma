//! Optional usage emission seam (usage-telemetry task T3, specs S3 and S6).
//!
//! The retrieval and context paths stay inert by default: emission happens
//! only when the caller hands them a [`UsageEmission`] handle. The handle
//! carries the caller-supplied instant (`now_ms` — no system clock read ever
//! happens here) and optional agent/workspace scopes, and appends one
//! best-effort record per call through the durable usage ledger
//! ([`rhizoma_observability::UsageLedger`]).
//!
//! Redaction is by construction: content enters only as the ledger's own
//! [`digest_hex`](rhizoma_observability::digest_hex) digest and the raw
//! payload carries latencies, the instant and scopes. Per the S5 query-mining
//! contract the search query text rides additively in the payload (truncated
//! to [`MAX_QUERY_CHARS`] chars) together with the result count, the
//! abstain/empty reason and the candidate count; record text is never kept.
//! Before the query text is persisted it passes through
//! [`redact_query_secrets`]: high-confidence secret-shaped tokens (`sk-...`,
//! `ghp_...`, `gho_...`, `xox[baprs]-...`, `AKIA...`, `Bearer <token>` and
//! `key=value` pairs whose key carries a secret token) are replaced with
//! `[REDACTED]`; everything else stays verbatim, because query mining
//! depends on the text. Every ledger refusal (disabled opt-in, no open
//! epoch, storage failure, encoding failure) is swallowed: telemetry never
//! fails a search or a context assembly.
//!
//! Test-mode tagging and deterministic sampling (T1, S8) carry over the
//! retired Python telemetry contract: `NAN_TELEMETRY_MODE=test` tags records
//! so harness runs can be pruned later, and `NAN_TELEMETRY_SAMPLE` keeps an
//! event by a stable SHA-256 bucket of a per-event key — the open epoch's run
//! id, a per-event discriminator and the caller-supplied instant — so the
//! configured rate applies per event, never a random draw and never whole
//! runs. Both are read at emission time, never at construction.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rhizoma_observability::{RecordKind, RecordOutcome, UsageLedger};

// The telemetry environment contract strings and their effective readings
// live in the shared `rhizoma-observability` telemetry-env module (T8 item
// 10): the emission side and the CLI readout call the same helpers, so the
// rule can never drift between them. The names are re-exported here to keep
// the retrieval-side public API stable.
pub use rhizoma_observability::telemetry_env::{SAMPLE_ENV, TEST_MODE_ENV};

/// The sample rate used when the environment carries none: keep everything.
const DEFAULT_SAMPLE_RATE: f64 = 1.0;

/// The bound on the query text stored in a usage payload, in chars (the
/// Python telemetry contract): a longer query is truncated to this many
/// chars. Redaction runs before the truncation.
pub const MAX_QUERY_CHARS: usize = 200;

/// The replacement text for every redacted secret-shaped span.
const QUERY_REDACTED: &str = "[REDACTED]";

/// Minimum suffix length after a provider prefix (`sk-`, `ghp_`, `gho_`,
/// `xox[baprs]-`) for the token to count as high-confidence.
const MIN_PROVIDER_SUFFIX: usize = 8;

/// Minimum token length after a `Bearer` scheme word.
const MIN_BEARER_TOKEN: usize = 8;

/// Minimum suffix length after the `AKIA` prefix (AWS access key ids carry
/// exactly 16 uppercase alphanumeric characters after it).
const MIN_AKIA_SUFFIX: usize = 16;

/// The additive query-mining details (S5) one emitted usage record carries:
/// the query text, the result count, the abstain/empty reason and the
/// candidate count. Every field is optional — a `None` field is simply not
/// written, so an emission without details keeps the exact old payload shape.
#[derive(Debug, Clone, Default)]
pub struct QueryDetails {
    /// The query text (secret-shaped tokens redacted by
    /// [`redact_query_secrets`], then truncated to [`MAX_QUERY_CHARS`] chars
    /// at emission).
    pub query: Option<String>,
    /// The number of results the search returned.
    pub n_results: Option<usize>,
    /// The abstain/empty reason, when the search abstained or came back empty.
    pub empty_reason: Option<String>,
    /// The candidate count the search saw, when known.
    pub n_candidates: Option<usize>,
}

/// Caller-supplied usage emission handle: the ledger, the instant and the
/// scopes one usage event is recorded with.
///
/// Two handles are equal when they share the same ledger (pointer identity),
/// instant and scopes, so a request carrying one stays `PartialEq` comparable.
#[derive(Debug, Clone)]
pub struct UsageEmission {
    ledger: Arc<UsageLedger>,
    now_ms: i64,
    agent_scope: Option<String>,
    workspace_scope: Option<String>,
    /// Per-event discriminator for the sampling key (T7 hardening, R4):
    /// counts the sampling-active events this handle has emitted, so the
    /// configured rate applies per event instead of keeping or dropping
    /// whole runs. Same event inputs on a fresh handle give the same keys
    /// and therefore the same decisions. Shared across clones of the handle
    /// so a cloned handle continues the sequence instead of restarting it.
    event_index: Arc<AtomicU64>,
}

impl PartialEq for UsageEmission {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ledger, &other.ledger)
            && self.now_ms == other.now_ms
            && self.agent_scope == other.agent_scope
            && self.workspace_scope == other.workspace_scope
    }
}

impl UsageEmission {
    /// Builds a handle over `ledger`, stamped with the caller-supplied
    /// instant `now_ms`. Instants arrive as data: nothing here reads a clock.
    pub fn new(ledger: Arc<UsageLedger>, now_ms: i64) -> Self {
        Self {
            ledger,
            now_ms,
            agent_scope: None,
            workspace_scope: None,
            event_index: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Attaches the agent scope recorded with each event.
    #[must_use]
    pub fn with_agent_scope(mut self, agent: impl Into<String>) -> Self {
        self.agent_scope = Some(agent.into());
        self
    }

    /// Attaches the workspace scope recorded with each event.
    #[must_use]
    pub fn with_workspace_scope(mut self, workspace: impl Into<String>) -> Self {
        self.workspace_scope = Some(workspace.into());
        self
    }

    /// The ledger this handle records into.
    #[must_use]
    pub fn ledger(&self) -> &UsageLedger {
        &self.ledger
    }

    /// The caller-supplied instant carried by each event.
    #[must_use]
    pub fn now_ms(&self) -> i64 {
        self.now_ms
    }

    /// The agent scope, when the caller has one.
    #[must_use]
    pub fn agent_scope(&self) -> Option<&str> {
        self.agent_scope.as_deref()
    }

    /// The workspace scope, when the caller has one.
    #[must_use]
    pub fn workspace_scope(&self) -> Option<&str> {
        self.workspace_scope.as_deref()
    }

    /// Appends one best-effort usage record of `kind`/`outcome`. `content`
    /// is kept only as the ledger's digest; the raw payload carries the
    /// caller-supplied instant, the per-stage latencies and the scopes —
    /// never `content` itself.
    ///
    /// Test-mode tagging and deterministic sampling are read from the
    /// environment at emission time: a `NAN_TELEMETRY_MODE=test` process
    /// tags every record, and `NAN_TELEMETRY_SAMPLE` drops events whose
    /// stable SHA-256 bucket falls at or above the rate (a dropped event
    /// lands nothing and reports `false`).
    ///
    /// Every ledger refusal (disabled, no open epoch, storage, encoding) is
    /// swallowed and reported as `false`; this never panics and never fails
    /// the caller's operation. The boolean lets a host count refusals if it
    /// wants to.
    pub fn emit(
        &self,
        kind: RecordKind,
        outcome: RecordOutcome,
        content: &str,
        stage_latencies: &[(String, f64)],
        total_ms: f64,
    ) -> bool {
        self.emit_with_query_details(kind, outcome, content, stage_latencies, total_ms, None)
    }

    /// Appends one best-effort usage record carrying the additive S5
    /// query-mining details ([`QueryDetails`]) in its raw payload. Identical
    /// to [`emit`](Self::emit) otherwise: sampling and test-mode tagging are
    /// read from the environment at emission time, and every ledger refusal
    /// is swallowed and reported as `false`.
    pub fn emit_with_query_details(
        &self,
        kind: RecordKind,
        outcome: RecordOutcome,
        content: &str,
        stage_latencies: &[(String, f64)],
        total_ms: f64,
        details: Option<&QueryDetails>,
    ) -> bool {
        // Sampling first (the Python contract): a dropped event never reaches
        // the ledger at all. A keep-all rate short-circuits without consuming
        // a per-event discriminator.
        let rate = sample_rate_from_env();
        if rate < 1.0 && !sample_decision_with_rate(&self.sampling_key(), rate) {
            return false;
        }
        let test = is_test_mode();
        let payload = self.payload(stage_latencies, total_ms, rate, details);
        self.ledger
            .record_with_test(kind, outcome, content, Some(&payload), test)
            .is_ok()
    }

    /// The stable per-event key an event is sampled by (T7 hardening, R4):
    /// the open epoch's run id (or the caller-supplied instant when no epoch
    /// is open), a per-event discriminator and the caller-supplied instant.
    /// The discriminator makes the configured rate apply per event instead of
    /// keeping or dropping whole runs; the same event inputs always give the
    /// same key, and therefore the same decision.
    fn sampling_key(&self) -> String {
        let run_id = self
            .ledger
            .epochs()
            .last()
            .map(|epoch| epoch.run_id().to_owned())
            .unwrap_or_else(|| self.now_ms.to_string());
        let event_index = self.event_index.fetch_add(1, Ordering::Relaxed);
        event_sampling_key(&run_id, event_index, self.now_ms)
    }

    /// The raw payload: a deterministic JSON object with the instant, the
    /// total latency, the per-stage latencies, the effective sample rate
    /// (only when it is below 1.0), the scopes and — additively, only when
    /// the caller supplies them — the S5 query-mining details. Scope and
    /// query text is JSON-escaped; the ledger redacts and bounds it on its
    /// side.
    fn payload(
        &self,
        stage_latencies: &[(String, f64)],
        total_ms: f64,
        sample_rate: f64,
        details: Option<&QueryDetails>,
    ) -> String {
        let mut out = String::from("{\"now_ms\":");
        out.push_str(&self.now_ms.to_string());
        out.push_str(",\"total_ms\":");
        out.push_str(&sanitize_latency(total_ms).to_string());
        out.push_str(",\"stage_latency_ms\":{");
        for (index, (stage, latency)) in stage_latencies.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&json_escape(stage));
            out.push_str("\":");
            out.push_str(&sanitize_latency(*latency).to_string());
        }
        out.push('}');
        if sample_rate < 1.0 {
            out.push_str(",\"sample_rate\":");
            out.push_str(&sample_rate.to_string());
        }
        if let Some(agent) = &self.agent_scope {
            out.push_str(",\"agent_scope\":\"");
            out.push_str(&json_escape(agent));
            out.push('"');
        }
        if let Some(workspace) = &self.workspace_scope {
            out.push_str(",\"workspace_scope\":\"");
            out.push_str(&json_escape(workspace));
            out.push('"');
        }
        if let Some(details) = details {
            if let Some(query) = &details.query {
                out.push_str(",\"query\":\"");
                // Redaction first (T8 item 1): secret-shaped tokens never
                // reach the persisted payload, then the 200-char truncation
                // applies to the redacted text.
                out.push_str(&json_escape(&truncate_chars(
                    &redact_query_secrets(query),
                    MAX_QUERY_CHARS,
                )));
                out.push('"');
            }
            if let Some(n_results) = details.n_results {
                out.push_str(",\"n_results\":");
                out.push_str(&n_results.to_string());
            }
            if let Some(empty_reason) = &details.empty_reason {
                out.push_str(",\"empty_reason\":\"");
                out.push_str(&json_escape(empty_reason));
                out.push('"');
            }
            if let Some(n_candidates) = details.n_candidates {
                out.push_str(",\"n_candidates\":");
                out.push_str(&n_candidates.to_string());
            }
        }
        out.push('}');
        out
    }
}

/// True when events should be tagged `test` (the Python `is_test_mode`
/// contract): `NAN_TELEMETRY_MODE=test`, trimmed and case-insensitive. Read
/// at call time, never cached: the value is a per-process property. The
/// rule itself is the shared `rhizoma-observability` telemetry-env helper
/// (T8 item 10).
pub fn is_test_mode() -> bool {
    rhizoma_observability::telemetry_env::is_test_mode()
}

/// The effective sample rate from `NAN_TELEMETRY_SAMPLE`: unset, blank,
/// invalid or out-of-range means 1.0 (keep every event), exactly the Python
/// `_sample_rate` rule. The rule itself is the shared
/// `rhizoma-observability` telemetry-env helper (T8 item 10).
pub fn sample_rate_from_env() -> f64 {
    rhizoma_observability::telemetry_env::sample_rate_from_env()
}

/// Deterministic hash sampling for one event key (the Python
/// `sample_decision` contract): `rate` is a probability in `[0, 1]`; when
/// omitted it is read from `NAN_TELEMETRY_SAMPLE` at call time. Unset, blank
/// or invalid values mean 1.0 (keep every event). The same key and rate
/// always give the same answer: the bucket is a stable SHA-256 digest of the
/// key, never a random draw.
pub fn sample_decision(key: &str, rate: Option<f64>) -> bool {
    let effective = match rate {
        Some(rate) => normalize_rate(rate),
        None => sample_rate_from_env(),
    };
    sample_decision_with_rate(key, effective)
}

/// The per-event sampling key (T7 hardening, R4): the open epoch's run id
/// (or the caller-supplied instant when no epoch is open), the per-event
/// discriminator and the caller-supplied instant, joined. The key is a stable
/// digest input, never a random draw: the same inputs always give the same
/// key, and therefore the same sampling decision.
pub fn event_sampling_key(run_id: &str, event_index: u64, now_ms: i64) -> String {
    format!("{run_id}:{event_index}:{now_ms}")
}

fn sample_decision_with_rate(key: &str, effective: f64) -> bool {
    if effective >= 1.0 {
        return true;
    }
    if effective <= 0.0 {
        return false;
    }
    sample_bucket(key) < effective
}

/// The sampling bucket of `key` in `[0, 1)`: the leading 64 bits of the
/// SHA-256 digest, big-endian, normalized. Deterministic and stable across
/// processes; identical decisions to the Python 256-bit bucket for every
/// rate a caller can express (they can only differ within 2^-53 of a
/// threshold).
fn sample_bucket(key: &str) -> f64 {
    let digest = sha256(key.as_bytes());
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(prefix) as f64 / (u64::MAX as f64 + 1.0)
}

/// A rate outside `[0, 1]` (or non-finite) means keep-all, the Python
/// `_sample_rate` fallback.
fn normalize_rate(rate: f64) -> f64 {
    if !rate.is_finite() || rate < 0.0 || rate > 1.0 {
        DEFAULT_SAMPLE_RATE
    } else {
        rate
    }
}

/// SHA-256 of `data` as 64 hex characters (the sampling bucket's digest).
/// Std-only: the workspace carries no hash dependency, and the canonical
/// vectors pin the implementation.
pub fn sha256_digest_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Std-only SHA-256 (FIPS 180-4), pinned against the canonical test vectors
/// by `the_sha256_digest_matches_the_canonical_vectors`.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    // Padding: 0x80, zeros, then the 64-bit big-endian bit length.
    let mut message = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut schedule = [0u32; 64];
        for index in 0..16 {
            schedule[index] = u32::from_be_bytes([
                chunk[index * 4],
                chunk[index * 4 + 1],
                chunk[index * 4 + 2],
                chunk[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let previous = schedule[index - 15];
            let s0 = previous.rotate_right(7) ^ previous.rotate_right(18) ^ (previous >> 3);
            let previous = schedule[index - 2];
            let s1 = previous.rotate_right(17) ^ previous.rotate_right(19) ^ (previous >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(K[index])
                .wrapping_add(schedule[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    let mut out = [0u8; 32];
    for (index, word) in state.iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Finite non-negative latency; anything else (including NaN/inf) becomes 0.
fn sanitize_latency(latency_ms: f64) -> f64 {
    if latency_ms.is_finite() {
        latency_ms.max(0.0)
    } else {
        0.0
    }
}

/// The first `max` chars of `value` (the S5 query-text bound): a char-boundary
/// safe truncation, never a byte slice.
fn truncate_chars(value: &str, max: usize) -> String {
    value.chars().take(max).collect()
}

/// Conservative secret redaction of the query text (T8 item 1): every
/// high-confidence secret-shaped token is replaced with `[REDACTED]` before
/// the query is persisted; everything else stays byte-verbatim, because query
/// mining depends on the text. The matched patterns:
///
/// - provider-prefixed keys: `sk-...`, `ghp_...`, `gho_...`,
///   `xox[baprs]-...` (each with a suffix of at least
///   [`MIN_PROVIDER_SUFFIX`] chars) and `AKIA...` (at least
///   [`MIN_AKIA_SUFFIX`] uppercase alphanumeric characters);
/// - `Bearer <token>` (case-insensitive scheme word, a token of at least
///   [`MIN_BEARER_TOKEN`] chars — the scheme word and separator stay);
/// - `key=value` pairs whose key carries a secret token (`secret`, `token`,
///   `password`, `apikey`, case-insensitive, underscores ignored) — the key
///   and `=` stay, the value goes (quoted values included; an unterminated
///   quoted value redacts to the end of the input, T9 R1-003, and an
///   unquoted value stops at the first delimiter — `=` no longer ends it
///   (T15 closes R1-PAIR-DELIM-EQ / R3-REDACT-EQ-PARTIAL-LEAK, superseding
///   the `=` clause of T9's R3-REDACT-PAIR-DELIM), so an '='-bearing value
///   is fully redacted).
///
/// Std-only and deterministic: a single left-to-right pass, no regex.
pub fn redact_query_secrets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        if let Some(end) = try_bearer_secret(input, cursor, &mut out) {
            cursor = end;
            continue;
        }
        if let Some(end) = try_provider_secret(input, cursor, &mut out) {
            cursor = end;
            continue;
        }
        if let Some(end) = try_secret_pair(input, cursor, &mut out) {
            cursor = end;
            continue;
        }
        let character = input[cursor..].chars().next().expect("valid char boundary");
        out.push(character);
        cursor += character.len_utf8();
    }
    out
}

/// True when `prefix` matches `bytes` at `at`.
fn starts_with(bytes: &[u8], at: usize, prefix: &[u8]) -> bool {
    bytes
        .get(at..at + prefix.len())
        .is_some_and(|slice| slice == prefix)
}

/// The end of the run of bytes accepted by `accept` starting at `start`.
fn run_end(bytes: &[u8], start: usize, accept: impl Fn(u8) -> bool) -> usize {
    let mut end = start;
    while end < bytes.len() && accept(bytes[end]) {
        end += 1;
    }
    end
}

/// A byte that may not follow a secret prefix inside a larger word: a
/// prefix glued to a word (`mysk-...`, `myAKIA...`) is not a secret.
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

/// Bytes that may form a bearer token (the JWT/base64url alphabet plus the
/// `=` padding).
fn is_bearer_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

/// Redacts a `Bearer <token>` span at `at`: the scheme word (any case) and
/// the separator stay verbatim, the token becomes `[REDACTED]`. A token
/// shorter than [`MIN_BEARER_TOKEN`] chars is prose ("the bearer of bad
/// news"), not a credential, and stays untouched.
fn try_bearer_secret(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if at > 0 && bytes[at - 1].is_ascii_alphanumeric() {
        return None;
    }
    if !starts_with_ignore_case(bytes, at, b"bearer") {
        return None;
    }
    let mut cursor = at + 6;
    let separator_start = cursor;
    while cursor < bytes.len() && (bytes[cursor] == b' ' || bytes[cursor] == b'\t') {
        cursor += 1;
    }
    if cursor == separator_start {
        return None;
    }
    let token_start = cursor;
    let token_end = run_end(bytes, token_start, is_bearer_token_byte);
    if token_end - token_start < MIN_BEARER_TOKEN {
        return None;
    }
    out.push_str(&input[at..token_start]);
    out.push_str(QUERY_REDACTED);
    Some(token_end)
}

/// Case-insensitive `starts_with` for the ASCII scheme word.
fn starts_with_ignore_case(bytes: &[u8], at: usize, word: &[u8]) -> bool {
    bytes
        .get(at..at + word.len())
        .is_some_and(|slice| slice.eq_ignore_ascii_case(word))
}

/// Redacts a provider-prefixed key at `at` (`sk-`, `ghp_`, `gho_`,
/// `xox[baprs]-`, `AKIA`). The prefix must start at a word boundary and the
/// suffix must be long enough to be high-confidence; the whole span becomes
/// `[REDACTED]`.
fn try_provider_secret(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if at > 0 && is_word_byte(bytes[at - 1]) {
        return None;
    }
    if starts_with(bytes, at, b"sk-") {
        let end = run_end(bytes, at + 3, |byte| is_word_byte(byte));
        return redact_span(end, at + 3, MIN_PROVIDER_SUFFIX, out);
    }
    if starts_with(bytes, at, b"ghp_") || starts_with(bytes, at, b"gho_") {
        let end = run_end(bytes, at + 4, |byte| byte.is_ascii_alphanumeric());
        return redact_span(end, at + 4, MIN_PROVIDER_SUFFIX, out);
    }
    if starts_with(bytes, at, b"xox")
        && bytes
            .get(at + 3)
            .is_some_and(|byte| matches!(byte, b'b' | b'a' | b'p' | b'r' | b's'))
        && bytes.get(at + 4) == Some(&b'-')
    {
        let end = run_end(bytes, at + 5, |byte| {
            byte.is_ascii_alphanumeric() || byte == b'-'
        });
        return redact_span(end, at + 5, MIN_PROVIDER_SUFFIX, out);
    }
    if starts_with(bytes, at, b"AKIA") {
        let end = run_end(bytes, at + 4, |byte| {
            byte.is_ascii_uppercase() || byte.is_ascii_digit()
        });
        return redact_span(end, at + 4, MIN_AKIA_SUFFIX, out);
    }
    None
}

/// Emits `[REDACTED]` for the span ending at `end` when the suffix
/// `suffix_start..end` is at least `minimum` chars long; `None` otherwise
/// (the caller then advances one character and the span stays verbatim).
fn redact_span(end: usize, suffix_start: usize, minimum: usize, out: &mut String) -> Option<usize> {
    if end - suffix_start < minimum {
        return None;
    }
    out.push_str(QUERY_REDACTED);
    Some(end)
}

/// Bytes that end an unquoted `key=value` value. `=` no longer ends the
/// value (T15 closes R1-PAIR-DELIM-EQ / R3-REDACT-EQ-PARTIAL-LEAK,
/// superseding the `=` clause of T9's R3-REDACT-PAIR-DELIM): `token=abc=def`
/// redacts the whole `abc=def` run instead of leaking the `=def` tail. The
/// change is strictly more redactive — the delimiter set only shrinks, so an
/// unquoted value run can only grow, never shrink.
fn is_pair_value_delimiter(byte: u8) -> bool {
    byte.is_ascii_whitespace()
        || matches!(
            byte,
            b';' | b',' | b'&' | b'"' | b'\'' | b'(' | b')' | b'{' | b'}'
        )
}

/// True when the pair key carries a secret token: `secret`, `token`,
/// `password` or `apikey`, case-insensitive, underscores ignored (so
/// `api_key`, `APIKEY` and `client_secret` all match).
fn key_is_secret_key(key: &str) -> bool {
    let compact: String = key
        .to_ascii_lowercase()
        .chars()
        .filter(|character| *character != '_')
        .collect();
    ["secret", "token", "password", "apikey"]
        .iter()
        .any(|token| compact.contains(*token))
}

/// Redacts a `key=value` pair at `at` when the key carries a secret token:
/// the key and `=` stay verbatim, the value becomes `[REDACTED]` (a quoted
/// value keeps its quotes). Std-only single pass.
fn try_secret_pair(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if at > 0 && (bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_') {
        return None;
    }
    if !bytes
        .get(at)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return None;
    }
    let key_end = run_end(bytes, at, |byte| {
        byte.is_ascii_alphanumeric() || byte == b'_'
    });
    if bytes.get(key_end) != Some(&b'=') {
        return None;
    }
    let key = &input[at..key_end];
    if !key_is_secret_key(key) {
        return None;
    }
    let value_start = key_end + 1;
    if value_start >= bytes.len() {
        return None;
    }
    let first = bytes[value_start];
    if first == b'"' || first == b'\'' {
        let mut end = value_start + 1;
        while end < bytes.len() && bytes[end] != first {
            end += 1;
        }
        if end < bytes.len() {
            if end == value_start + 1 {
                // An empty, terminated quoted value carries nothing to redact.
                return None;
            }
            out.push_str(&input[at..value_start + 1]);
            out.push_str(QUERY_REDACTED);
            out.push(first as char);
            return Some(end + 1);
        }
        // Unterminated quoted value (T9, R1-003): the closing quote is
        // missing, so the value may run to the end of the input — redact
        // the whole remainder instead of letting the pair escape redaction.
        out.push_str(&input[at..value_start + 1]);
        out.push_str(QUERY_REDACTED);
        return Some(bytes.len());
    }
    let value_end = run_end(bytes, value_start, |byte| !is_pair_value_delimiter(byte));
    if value_end == value_start {
        return None;
    }
    // T15 differential check: the '='-extended value run can end with a
    // `bearer` scheme word glued to the value (`token=abc=bearer <token>`).
    // The old `=` delimiter kept the scheme word out of the value, so the
    // bearer span was processed on its own and its token was redacted; the
    // extension must not regress that. Truncate the run before the glued
    // scheme word so the bearer span is processed on its own and the token
    // is never orphaned into a verbatim span.
    let value_end = bearer_scheme_truncation(bytes, value_start, value_end).unwrap_or(value_end);
    out.push_str(&input[at..value_start]);
    out.push_str(QUERY_REDACTED);
    Some(value_end)
}

/// The truncation point of an unquoted pair value run that ends with a
/// `bearer` scheme word glued to the value (T15 differential check): the
/// last word-boundary `bearer` occurrence inside the run, or `None` when
/// the run does not end with one. The caller truncates the value run there
/// so the bearer span is processed on its own and its token is never
/// orphaned into a verbatim span. A run that IS exactly the scheme word is
/// left alone: truncating it would empty the value and un-redact the pair.
fn bearer_scheme_truncation(bytes: &[u8], value_start: usize, value_end: usize) -> Option<usize> {
    if value_end <= value_start + 6 {
        return None;
    }
    let mut p = value_end - 6;
    loop {
        if bytes[p..p + 6].eq_ignore_ascii_case(b"bearer") && !is_word_byte(bytes[p - 1]) {
            return Some(p);
        }
        if p == value_start + 1 {
            return None;
        }
        p -= 1;
    }
}

/// Minimal JSON string escaping for the scope and stage text.
fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control <= '\u{1f}' => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out
}
