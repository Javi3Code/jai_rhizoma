//! Contract tests of the Gaia caretaker seam (FASE 5, T3b): the Studio read
//! views, the opt-in admin mutations, the `gaiaEnabled` gate, the real state
//! directory and the no-network guarantee.
//!
//! Every test pins behaviour through the public HTTP surface or the composed
//! `AppState`; no test touches `~/.local/share/rhizoma` (every state dir lives
//! under a fresh system temp directory removed on drop) and no test opens a
//! socket other than the loopback server under test.

mod common;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use common::{ADMIN_TOKEN, AGENT, agent, episodic};
use rhizoma_domain::{Clock, MemoryRecord, Scope, Timestamp};
use rhizoma_server::config::{
    ADMIN_TOKEN_HEADER, ADMIN_TOKEN_REQUIRED_ERROR, GAIA_UNAVAILABLE_ADMIN_ERROR, GaiaSettings,
};
use rhizoma_server::{AppState, Server, ServerConfig};
use serde_json::Value;
use tempfile::TempDir;

const NOW_MS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z
const DAY_MS: i64 = 86_400_000;
const SECRET_CONTENT: &str =
    "the vault passphrase is sk-live-supersecretvalue0123456789 do not trace me";

/// A deterministic advancing clock: every read moves the instant one second
/// forward, so append-only version writes always land on a fresh record time.
struct StepClock {
    next: AtomicI64,
}

impl StepClock {
    fn new(start: i64) -> Self {
        Self {
            next: AtomicI64::new(start),
        }
    }
}

impl Clock for StepClock {
    fn now(&self) -> Timestamp {
        let millis = self.next.fetch_add(1_000, Ordering::SeqCst);
        Timestamp::from_millis(millis).expect("valid timestamp")
    }
}

struct Response {
    status: u16,
    body: String,
}

impl Response {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|error| panic!("body is not JSON ({error}): {:?}", self.body))
    }

    fn error(&self) -> String {
        self.json()
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| panic!("no error field in body: {:?}", self.body))
    }
}

struct GaiaHarness {
    dir: TempDir,
    state: Arc<AppState>,
    server: Server,
    gaia_dir: PathBuf,
    token: Option<String>,
}

impl GaiaHarness {
    fn start(admin: bool, gaia: GaiaSettings) -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        let store_path = dir.path().join("store.sqlite3");
        let gaia_dir = dir.path().join("gaia");
        let mut gaia = gaia;
        if gaia.state_dir.is_none() && gaia.is_configured() {
            gaia = gaia.with_state_dir(gaia_dir.clone());
        }
        let mut config = ServerConfig::new(store_path)
            .with_port(0)
            .with_gaia(gaia)
            .with_clock(Arc::new(StepClock::new(NOW_MS)));
        if admin {
            config = config.admin(true).with_admin_token(ADMIN_TOKEN);
        }
        let state = AppState::open(&config).expect("state opens");
        let server = Server::bind(config, Arc::clone(&state)).expect("server binds loopback");
        let token = server.admin_token().map(str::to_string);
        Self {
            dir,
            state,
            server,
            gaia_dir,
            token,
        }
    }

    fn configured(admin: bool) -> Self {
        Self::start(admin, GaiaSettings::default().with_enabled(true))
    }

    fn unconfigured(admin: bool) -> Self {
        Self::start(admin, GaiaSettings::default())
    }

    fn addr(&self) -> SocketAddr {
        self.server.local_addr()
    }

    fn token(&self) -> &str {
        self.token.as_deref().expect("admin mode is enabled")
    }

    fn seed(&self, record: &MemoryRecord) {
        self.state
            .write_record(record.clone())
            .expect("seed write succeeds");
    }

    /// Seeds a record straight through the canonical store, the way the
    /// importer writes the shared corpus: a foreign owner is not the local
    /// agent, so the engine's create-ownership rule does not apply to the
    /// seeded row.
    fn seed_imported(&self, record: &MemoryRecord) {
        self.state
            .store()
            .put(record)
            .expect("importer seed write succeeds");
    }

    fn seed_corpus(&self) {
        // The caretaker's window is the global scope: the corpus it maintains
        // is the shared imported corpus, not the local agent's private scope.
        let scope = Scope::Global;
        self.seed(&episodic(
            "dup-a",
            "el usuario configura el proyecto rhizoma en el servidor local cada lunes",
            AGENT,
            scope.clone(),
            NOW_MS - 10 * DAY_MS,
        ));
        self.seed(&episodic(
            "dup-b",
            "el usuario configura el proyecto rhizoma en el servidor local cada lunes",
            AGENT,
            scope.clone(),
            NOW_MS - 10 * DAY_MS,
        ));
        let stale = episodic(
            "stale-old",
            "el usuario usaba el servidor antiguo antes de la migracion",
            AGENT,
            scope.clone(),
            NOW_MS - 400 * DAY_MS,
        );
        let mut stale = stale;
        stale.importance = 0.05;
        stale.validate().expect("valid stale record");
        self.seed(&stale);
        let mut fresh = episodic(
            "keep-fresh",
            "el usuario accede al repositorio principal cada manana",
            AGENT,
            scope,
            NOW_MS - DAY_MS,
        );
        fresh.importance = 0.9;
        fresh.validate().expect("valid fresh record");
        self.seed(&fresh);
    }

    fn request(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: &str,
    ) -> Response {
        let mut raw = format!("{method} {target} HTTP/1.1\r\nHost: {}\r\n", self.addr());
        for (name, value) in headers {
            raw.push_str(&format!("{name}: {value}\r\n"));
        }
        if !body.is_empty() || method != "GET" {
            raw.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        raw.push_str("Connection: close\r\n\r\n");
        raw.push_str(body);
        let mut stream = TcpStream::connect(self.addr()).expect("connect loopback server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        stream.write_all(raw.as_bytes()).expect("write request");
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).expect("read response");
        let text = String::from_utf8_lossy(&bytes);
        let (head, response_body) = text
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("malformed response: {text:?}"));
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or_else(|| panic!("unparseable status line: {head:?}"));
        Response {
            status,
            body: response_body.to_string(),
        }
    }

    fn get(&self, target: &str) -> Response {
        self.request("GET", target, &[], "")
    }

    fn admin_post(&self, target: &str, body: &str) -> Response {
        self.request("POST", target, &[(ADMIN_TOKEN_HEADER, self.token())], body)
    }

    fn rows(&self) -> BTreeMap<String, String> {
        let mut rows = BTreeMap::new();
        for record in self
            .state
            .store()
            .list(&rhizoma_domain::RecordQuery::default())
            .expect("store list")
        {
            rows.insert(record.id.to_string(), format!("{:?}", record.status));
        }
        rows
    }
}

fn private_scope() -> Scope {
    Scope::Private(agent(AGENT))
}

/// An imported-corpus record: global scope, foreign owner.
fn global_imported(id: &str, content: &str, created_ms: i64) -> MemoryRecord {
    episodic(id, content, "importer", Scope::Global, created_ms)
}

#[test]
fn read_views_serve_real_caretaker_state_and_never_create_it() {
    let harness = GaiaHarness::configured(true);
    harness.seed_corpus();

    // status creates nothing and reports the real (absent) state directory.
    let response = harness.get("/api/gaia/status");
    assert_eq!(response.status, 200);
    let status = response.json();
    assert_eq!(status["available"], true);
    assert_eq!(status["op"], "status");
    assert_eq!(status["exists"], false);
    assert_eq!(status["gaia_enabled"], true);
    assert_eq!(status["counters"]["runs"], 0);
    assert_eq!(status["store_rows"], 4);
    assert_eq!(status["state_dir"], harness.gaia_dir.display().to_string());
    assert!(
        status["caps"]["max_state_bytes"]
            .as_u64()
            .is_some_and(|v| v > 0)
    );
    assert!(
        !harness.gaia_dir.exists(),
        "a read view never creates state"
    );

    // Every gated read view reports the honest unavailability before the
    // caretaker has ever run, never inventing data and never creating state.
    for path in [
        "/api/gaia/review",
        "/api/gaia/quarantine",
        "/api/gaia/trace",
        "/api/gaia/decisions",
        "/api/gaia/comparison?key=dup-a",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        let payload = response.json();
        assert_eq!(payload["available"], false, "{path}");
        assert!(
            payload["reason"]
                .as_str()
                .is_some_and(|reason| reason.contains("does not exist yet")),
            "{path} names the never-run reason: {payload}"
        );
    }
    assert!(!harness.gaia_dir.exists(), "no read view created state");

    // Once the caretaker has run, the read views serve its real readouts.
    let response = harness.get("/api/admin/gaia/preview?op=cure");
    assert_eq!(response.status, 200);
    let preview = response.json();
    assert_eq!(preview["available"], false);
    assert_eq!(preview["preview"], true);
    assert_eq!(preview["store_mutated"], false);
    assert!(preview["reason"].as_str().is_some_and(|r| !r.is_empty()));

    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"purge"}"#);
    assert_eq!(response.status, 200, "{}", response.body);
    let applied = response.json();
    assert_eq!(applied["op"], "purge");
    assert_eq!(applied["admin"]["applied_via"], "studio");
    assert_eq!(applied["admin"]["op"], "purge");
    assert!(harness.gaia_dir.is_dir(), "the caretaker created its state");

    let response = harness.get("/api/gaia/quarantine");
    assert_eq!(response.status, 200);
    let quarantine = response.json();
    assert_eq!(quarantine["available"], true);
    assert!(quarantine["count"].as_u64().is_some_and(|count| count >= 1));
    let records = quarantine["records"].as_array().expect("quarantine rows");
    let stale = records
        .iter()
        .find(|row| row["key"] == "stale-old")
        .expect("the stale low-retention record is quarantined");
    assert_eq!(stale["reason"], "retention-low");
    assert!(stale["created_at"].as_str().is_some_and(|v| !v.is_empty()));
    assert!(stale["expires_at"].as_str().is_some_and(|v| !v.is_empty()));
    assert!(
        stale.get("content").is_none(),
        "the quarantine view carries metadata only, never the content copy"
    );

    let response = harness.get("/api/gaia/comparison?key=stale-old");
    assert_eq!(response.status, 200);
    let comparison = response.json();
    assert_eq!(comparison["available"], true);
    assert_eq!(comparison["found"], true);
    assert_eq!(comparison["status"], "quarantined");
    assert!(comparison["before"].is_object());
    assert!(comparison["after"].is_object());
    assert_eq!(comparison["quarantine"]["reason"], "retention-low");

    let response = harness.get("/api/gaia/trace?limit=20");
    assert_eq!(response.status, 200);
    let trace = response.json();
    assert_eq!(trace["available"], true);
    assert_eq!(trace["op"], "trace");
    assert!(
        trace["entry_count"]
            .as_u64()
            .is_some_and(|count| count >= 1)
    );
    assert!(
        trace["bytes"]["total"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0)
    );
    assert!(
        trace["timeline"]["total_recorded"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );
    assert_eq!(
        trace["timeline"]["count"],
        trace["timeline"]["entries"]
            .as_array()
            .map(Vec::len)
            .unwrap_or(0)
    );
    assert!(trace["metrics"]["validation"]["window_days"] == 30);
    assert!(
        trace["metrics"]["validation"]["quarantined"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );

    let response = harness.get("/api/gaia/decisions?limit=20");
    assert_eq!(response.status, 200);
    let decisions = response.json();
    assert_eq!(decisions["available"], true);
    assert!(decisions["note"].as_str().is_some_and(|n| !n.is_empty()));
    let entries = decisions["entries"].as_array().expect("decision entries");
    assert!(!entries.is_empty());
    for entry in entries {
        assert!(
            entry["ts"].as_i64().is_some(),
            "ts is a POSIX-millisecond instant"
        );
        assert!(entry["op"].is_string());
        assert!(entry["outcome"].is_string());
        assert!(entry["detail"].is_object());
    }

    let response = harness.get("/api/gaia/review");
    assert_eq!(response.status, 200);
    let review = response.json();
    assert_eq!(review["available"], true);
    assert_eq!(review["op"], "review");
    assert_eq!(review["store_mutated"], false);
    assert!(
        review["counts"]["duplicates"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );
}

#[test]
fn unconfigured_session_reports_unavailable_and_admin_refuses() {
    let harness = GaiaHarness::unconfigured(true);
    harness.seed_corpus();
    let before = harness.rows();

    for path in [
        "/api/gaia/status",
        "/api/gaia/review",
        "/api/gaia/quarantine",
        "/api/gaia/trace",
        "/api/gaia/decisions",
        "/api/gaia/comparison?key=dup-a",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        let payload = response.json();
        assert_eq!(payload["available"], false, "{path}");
        assert!(
            payload["reason"]
                .as_str()
                .is_some_and(|reason| reason.contains("no gaia caretaker is configured")),
            "{path}: {payload}"
        );
    }

    let response = harness.get("/api/admin/gaia/preview?op=cure");
    assert_eq!(response.status, 200);
    let preview = response.json();
    assert_eq!(preview["available"], false);
    assert_eq!(preview["op"], "cure");
    assert_eq!(preview["preview"], true);
    assert_eq!(preview["store_mutated"], false);

    for (path, body) in [
        ("/api/admin/gaia/apply", r#"{"op":"cure"}"#),
        ("/api/admin/gaia/restore", r#"{"keys":["stale-old"]}"#),
    ] {
        let response = harness.admin_post(path, body);
        assert_eq!(response.status, 503, "{path}");
        assert_eq!(response.error(), GAIA_UNAVAILABLE_ADMIN_ERROR);
    }
    assert_eq!(harness.rows(), before, "the store is unchanged");
}

#[test]
fn disabled_gate_refuses_writes_and_keeps_readouts_honest() {
    // Provision the caretaker first (opt-in approved), then reopen the same
    // state directory with the opt-in withdrawn.
    let dir = tempfile::tempdir().expect("temp dir");
    let state_dir = dir.path().join("gaia");
    let store_path = dir.path().join("store.sqlite3");
    let enabled = GaiaSettings::default()
        .with_enabled(true)
        .with_state_dir(state_dir.clone());
    let config = ServerConfig::new(&store_path)
        .with_port(0)
        .with_gaia(enabled)
        .with_clock(Arc::new(StepClock::new(NOW_MS)));
    let state = AppState::open(&config).expect("state opens");
    state.gaia_provision().expect("provision");
    assert!(state_dir.is_dir());

    let disabled = GaiaSettings::default().with_state_dir(state_dir.clone());
    let config = ServerConfig::new(&store_path)
        .with_port(0)
        .with_gaia(disabled)
        .with_clock(Arc::new(StepClock::new(NOW_MS)))
        .admin(true)
        .with_admin_token(ADMIN_TOKEN);
    let state = AppState::open(&config).expect("state opens");
    let server = Server::bind(config, Arc::clone(&state)).expect("server binds");
    let harness = GaiaHarness {
        dir,
        state,
        server,
        gaia_dir: state_dir,
        token: Some(ADMIN_TOKEN.to_string()),
    };

    // The status readout is honest about the withdrawn opt-in.
    let response = harness.get("/api/gaia/status");
    assert_eq!(response.status, 200);
    let status = response.json();
    assert_eq!(status["available"], true);
    assert_eq!(status["exists"], true);
    assert_eq!(status["gaia_enabled"], false);

    // The findings pass requires the opt-in: the engine's own refusal is data.
    let response = harness.get("/api/gaia/review");
    assert_eq!(response.status, 200);
    let review = response.json();
    assert_eq!(review["available"], false);
    assert!(
        review["reason"].as_str().is_some_and(
            |reason| reason.contains("gaia is not enabled") && reason.contains("provision")
        ),
        "{review}"
    );

    // The admin mutations refuse through the engine's own gate.
    let before = harness.rows();
    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"cure"}"#);
    assert_eq!(response.status, 503);
    assert!(
        response.error().contains("gaia is not enabled"),
        "{}",
        response.error()
    );
    let response = harness.admin_post("/api/admin/gaia/restore", r#"{"keys":["stale-old"]}"#);
    assert_eq!(response.status, 503);
    assert!(response.error().contains("gaia is not enabled"));
    assert_eq!(harness.rows(), before, "the store is unchanged");
}

#[test]
fn admin_allowlist_and_token_gate_the_caretaker_mutations() {
    let harness = GaiaHarness::configured(true);
    harness.seed_corpus();
    let before = harness.rows();

    // Missing token stays a 403 naming the token header.
    let response = harness.request("POST", "/api/admin/gaia/apply", &[], r#"{"op":"purge"}"#);
    assert_eq!(response.status, 403);
    assert_eq!(response.error(), ADMIN_TOKEN_REQUIRED_ERROR);

    // A valid token on a route outside the closed allowlist is refused.
    let response = harness.admin_post("/api/admin/gaia/expire", "{}");
    assert_eq!(response.status, 403);
    assert!(
        response
            .error()
            .contains("not an allowlisted admin mutation")
    );
    assert!(response.error().contains("/api/admin/gaia/apply"));

    // A bad or missing op is a 400 naming the closed set.
    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"nope"}"#);
    assert_eq!(response.status, 400);
    assert_eq!(
        response.error(),
        "op must be one of cure, reorder, purge, got 'nope'"
    );
    let response = harness.admin_post("/api/admin/gaia/apply", "{}");
    assert_eq!(response.status, 400);
    assert_eq!(response.error(), "missing op");

    // The restore body is strictly validated (audited `_admin_restore` rules).
    for (body, needle) in [
        ("{}", "keys must be a non-empty list of memory ids"),
        (
            r#"{"keys":[]}"#,
            "keys must be a non-empty list of memory ids",
        ),
        (
            r#"{"keys":["ok","a/b"]}"#,
            "restore keys carry path characters; refused",
        ),
        (
            r#"{"keys":["ok",7]}"#,
            "every restore key must be a non-empty string",
        ),
    ] {
        let response = harness.admin_post("/api/admin/gaia/restore", body);
        assert_eq!(response.status, 400, "{body}");
        assert!(
            response.error().contains(needle),
            "{body}: {}",
            response.error()
        );
    }
    assert_eq!(
        harness.rows(),
        before,
        "no refused request touched the store"
    );

    // The allowlisted mutations run the caretaker's own operations.
    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"cure"}"#);
    assert_eq!(response.status, 200, "{}", response.body);
    let cured = response.json();
    assert_eq!(cured["op"], "cure");
    assert_eq!(cured["admin"]["applied_via"], "studio");
    assert_eq!(cured["admin"]["op"], "cure");
    assert!(
        cured["counts"]["superseded"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );

    // Now that the caretaker has run, the read-only plan preview reports the
    // caretaker's own findings without mutating anything.
    let response = harness.get("/api/admin/gaia/preview?op=purge");
    assert_eq!(response.status, 200);
    let preview = response.json();
    assert_eq!(preview["available"], true);
    assert_eq!(preview["op"], "purge");
    assert_eq!(preview["preview"], true);
    assert_eq!(preview["store_mutated"], false);
    assert!(
        preview["counts"]["low_retention"]
            .as_u64()
            .is_some_and(|n| n >= 1)
    );
    assert!(
        preview["note"]
            .as_str()
            .is_some_and(|note| !note.is_empty())
    );

    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"reorder"}"#);
    assert_eq!(response.status, 200, "{}", response.body);
    let reordered = response.json();
    assert_eq!(reordered["op"], "reorder");
    assert_eq!(reordered["planner"], "deterministic");
    assert_eq!(reordered["model_calls"], 0);

    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"purge"}"#);
    assert_eq!(response.status, 200, "{}", response.body);
    let purged = response.json();
    assert_eq!(purged["op"], "purge");
    assert!(
        purged["quarantined"].as_array().is_some_and(|rows| rows
            .iter()
            .any(|row| row["key"] == "stale-old" && row["deleted"] == false)),
        "{purged}"
    );

    // Restore puts the quarantined record back and the comparison says so.
    let response = harness.admin_post(
        "/api/admin/gaia/restore",
        r#"{"keys":["stale-old","stale-old"]}"#,
    );
    assert_eq!(response.status, 200, "{}", response.body);
    let restored = response.json();
    assert_eq!(restored["op"], "restore");
    assert_eq!(restored["restored"], serde_json::json!(["stale-old"]));

    let response = harness.get("/api/gaia/comparison?key=stale-old");
    assert_eq!(response.status, 200);
    let comparison = response.json();
    assert_eq!(comparison["status"], "restored");
    assert!(
        comparison["after"].is_object(),
        "the restored row is back in the store"
    );

    // The admin token never leaks through the Gaia read views.
    let token = harness.token().to_string();
    for path in [
        "/api/gaia/status",
        "/api/gaia/review",
        "/api/gaia/quarantine",
        "/api/gaia/trace",
        "/api/gaia/decisions",
        "/api/gaia/comparison?key=stale-old",
        "/api/admin/gaia/preview?op=purge",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        assert!(
            !response.body.contains(&token),
            "token leaked through {path}"
        );
    }
}

#[test]
fn trace_and_quarantine_never_expose_record_content() {
    let harness = GaiaHarness::configured(true);
    let record = episodic(
        "secret-row",
        SECRET_CONTENT,
        AGENT,
        Scope::Global,
        NOW_MS - 400 * DAY_MS,
    );
    let mut record = record;
    record.importance = 0.05;
    record.validate().expect("valid record");
    harness.seed(&record);

    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"purge"}"#);
    assert_eq!(response.status, 200, "{}", response.body);

    for path in [
        "/api/gaia/trace?limit=50",
        "/api/gaia/decisions?limit=50",
        "/api/gaia/quarantine",
        "/api/gaia/status",
    ] {
        let response = harness.get(path);
        assert_eq!(response.status, 200, "{path}");
        assert_eq!(response.json()["available"], true, "{path}");
        assert!(
            !response.body.contains(SECRET_CONTENT),
            "{path} exposed raw record content"
        );
        assert!(
            !response.body.contains("supersecretvalue"),
            "{path} exposed a credential fragment"
        );
    }
    assert!(harness.gaia_dir.is_dir());
}

#[test]
fn the_caretaker_runs_on_the_injected_clock_with_no_network() {
    let harness = GaiaHarness::configured(true);
    harness.seed_corpus();

    let response = harness.admin_post("/api/admin/gaia/apply", r#"{"op":"reorder"}"#);
    assert_eq!(response.status, 200, "{}", response.body);
    let report = response.json();
    assert_eq!(
        report["planner"], "deterministic",
        "no model hook: deterministic planner"
    );
    assert_eq!(report["model_calls"], 0);

    let response = harness.get("/api/gaia/trace?limit=5");
    assert_eq!(response.status, 200);
    let trace = response.json();
    let entries = trace["entries"].as_array().expect("trace entries");
    assert!(!entries.is_empty());
    for entry in entries {
        let ts = entry["ts"].as_i64().expect("ts millis");
        assert!(
            (NOW_MS..=NOW_MS + 600_000).contains(&ts),
            "the injected clock decides every instant, got {ts}"
        );
    }

    // The state lives under the injected state directory, never a home path.
    assert!(harness.gaia_dir.join("state.json").is_file());
    assert!(harness.gaia_dir.join("trace.jsonl").is_file());
    assert!(harness.gaia_dir.join("ephemeral").is_dir());
    assert!(
        harness.dir.path().starts_with(std::env::temp_dir()),
        "the caretaker state can only live inside the test temp directory"
    );
}

#[test]
fn status_window_covers_global_records_regardless_of_owner() {
    let harness = GaiaHarness::configured(true);
    // The imported-corpus shape: global records owned by the foreign importer.
    harness.seed_imported(&global_imported(
        "imported-a",
        "el usuario importa el corpus global compartido del proyecto",
        NOW_MS - 10 * DAY_MS,
    ));
    harness.seed_imported(&global_imported(
        "imported-b",
        "el usuario importa el corpus global compartido del proyecto",
        NOW_MS - 9 * DAY_MS,
    ));
    harness.seed_imported(&global_imported(
        "imported-c",
        "el usuario revisa el corpus global compartido cada semana",
        NOW_MS - 8 * DAY_MS,
    ));
    // A private record of the local agent stays outside the global window.
    harness.seed(&episodic(
        "private-row",
        "el usuario usa su scope privado local",
        AGENT,
        private_scope(),
        NOW_MS - DAY_MS,
    ));

    let response = harness.get("/api/gaia/status");
    assert_eq!(response.status, 200);
    let status = response.json();
    assert_eq!(
        status["store_rows"], 3,
        "the caretaker window covers active global records regardless of owner"
    );
}

#[test]
fn run_processes_the_global_window_within_batch_caps() {
    let harness = GaiaHarness::start(
        true,
        GaiaSettings::default()
            .with_enabled(true)
            .with_batch_size(2),
    );
    // Five global records owned by the foreign importer; the window is capped.
    const DUP: &str = "el usuario configura el proyecto rhizoma en el servidor local cada lunes";
    harness.seed_imported(&global_imported("g-dup-a", DUP, NOW_MS - 10 * DAY_MS));
    harness.seed_imported(&global_imported("g-dup-b", DUP, NOW_MS - 10 * DAY_MS));
    let mut fresh = global_imported(
        "g-fresh-1",
        "el usuario accede al repositorio principal cada manana",
        NOW_MS - DAY_MS,
    );
    fresh.importance = 0.9;
    fresh.validate().expect("valid fresh record");
    harness.seed_imported(&fresh);
    harness.seed_imported(&global_imported(
        "g-fresh-2",
        "el usuario revisa el corpus global compartido cada semana",
        NOW_MS - 2 * DAY_MS,
    ));
    let mut stale = global_imported(
        "g-stale",
        "el usuario usaba el servidor antiguo antes de la migracion",
        NOW_MS - 400 * DAY_MS,
    );
    stale.importance = 0.05;
    stale.validate().expect("valid stale record");
    harness.seed_imported(&stale);

    // One bounded cycle over the global window: capped at batch_size, the
    // duplicate pair collapses by supersession, the cursor advances.
    let report = harness.state.gaia_run().expect("run succeeds");
    assert_eq!(report["op"], "run");
    assert_eq!(
        report["window_count"], 2,
        "the window covers the global records and stays capped at batch_size"
    );
    assert_eq!(report["cursor_after"], "g-dup-b");
    assert!(
        report["ops"]["cure"]["counts"]["superseded"]
            .as_u64()
            .is_some_and(|n| n >= 1),
        "the duplicate pair collapses inside the global window: {report}"
    );
    assert_eq!(
        report["store_rows"], 4,
        "one duplicate closed by supersession; the rest stay active"
    );

    // The durable cursor resumes the next cycle over the remaining records.
    let second = harness.state.gaia_run().expect("second run succeeds");
    assert_eq!(second["cursor_before"], "g-dup-b");
    assert_eq!(second["window_count"], 2);
    assert_eq!(second["store_rows"], 4);
}
