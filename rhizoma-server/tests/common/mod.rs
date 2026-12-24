//! Shared harness for the `rhizoma-server` integration tests: a fresh temp
//! canonical store, an injected fixed clock, a shared in-memory observability
//! sink and a raw loopback HTTP client (std-only, no network beyond
//! 127.0.0.1).

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use rhizoma_observability::{EventSink, InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_server::{AppState, Server, ServerConfig};
use tempfile::TempDir;

pub const AGENT: &str = "local";
pub const ADMIN_TOKEN: &str = "test-session-admin-token-0123456789";
pub const CREATED_MS: i64 = 1_600_000_000_000;

/// A deterministic advancing clock: every read moves the instant one second
/// forward, so append-only version writes always land on a fresh record time.
struct TestClock {
    next: AtomicI64,
}

impl TestClock {
    fn new(start: i64) -> Self {
        Self {
            next: AtomicI64::new(start),
        }
    }
}

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        let millis = self.next.fetch_add(1_000, Ordering::SeqCst);
        Timestamp::from_millis(millis).expect("valid timestamp")
    }
}

pub fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

pub fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

pub fn mem_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

pub fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("valid source")
}

/// A valid episodic record owned by `owner`.
pub fn episodic(
    id_raw: &str,
    content: &str,
    owner: &str,
    scope: Scope,
    created_ms: i64,
) -> MemoryRecord {
    MemoryRecord::new(
        mem_id(id_raw),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![agent(owner)],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        scope,
        agent(owner),
        source(),
        ts(created_ms),
    )
    .expect("valid record")
}

/// A server bound to an ephemeral loopback port over a fresh temp store.
pub struct Harness {
    pub dir: TempDir,
    pub server: Server,
    pub state: Arc<AppState>,
    pub sink: Arc<InMemorySink>,
    pub token: Option<String>,
}

impl Harness {
    pub fn read_only() -> Self {
        Self::start(false)
    }

    pub fn admin() -> Self {
        Self::start(true)
    }

    pub fn start(admin: bool) -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        let store_path = dir.path().join("store.sqlite3");
        let mut config = ServerConfig::new(store_path).with_port(0);
        if admin {
            config = config.admin(true).with_admin_token(ADMIN_TOKEN);
        }
        let sink = Arc::new(InMemorySink::new(64));
        let observer_sink: Arc<dyn EventSink> = sink.clone();
        let observer = ObserverHandle::new(ObservabilityConfig::default(), observer_sink)
            .expect("valid observer config");
        let clock: Arc<dyn Clock> = Arc::new(TestClock::new(1_700_000_000_000));
        let state = AppState::open_with(&config, observer, Some(clock)).expect("state opens");
        let server = Server::bind(config, Arc::clone(&state)).expect("server binds loopback");
        let token = server.admin_token().map(str::to_string);
        Self {
            dir,
            server,
            state,
            sink,
            token,
        }
    }

    pub fn addr(&self) -> SocketAddr {
        self.server.local_addr()
    }

    pub fn token(&self) -> &str {
        self.token.as_deref().expect("admin mode is enabled")
    }

    pub fn seed(&self, record: &MemoryRecord) -> MemoryRecord {
        self.state
            .write_record(record.clone())
            .expect("seed write succeeds")
            .record
    }

    /// Seeds a record through the memory engine as an explicit actor.
    pub fn seed_as(&self, actor: &str, record: &MemoryRecord) -> MemoryRecord {
        self.state
            .engine()
            .write(&agent(actor), record.clone())
            .expect("seed write succeeds")
    }

    /// A plain GET with only the Host header set to the bound loopback address.
    pub fn get(&self, target: &str) -> Response {
        self.request("GET", target)
    }

    pub fn request(&self, method: &str, target: &str) -> Response {
        self.request_full(method, target, &[], "")
    }

    /// A request with explicit extra headers and an optional text body.
    pub fn request_full(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: &str,
    ) -> Response {
        let mut raw = format!("{method} {target} HTTP/1.1\r\n");
        let has_host = headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("host"));
        if !has_host {
            raw.push_str(&format!("Host: {}\r\n", self.addr()));
        }
        for (name, value) in headers {
            raw.push_str(&format!("{name}: {value}\r\n"));
        }
        if !body.is_empty() || method != "GET" {
            raw.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        raw.push_str("Connection: close\r\n\r\n");
        raw.push_str(body);
        self.send_raw(&raw)
    }

    /// Sends a POST carrying the per-session admin token.
    pub fn admin_post(&self, path: &str, body: &str) -> Response {
        self.request_full(
            "POST",
            path,
            &[("X-Rhizoma-Admin-Token", self.token())],
            body,
        )
    }

    /// Sends exact request bytes over a loopback socket and parses the reply.
    pub fn send_raw(&self, raw: &str) -> Response {
        let mut stream = TcpStream::connect(self.addr()).expect("connect loopback server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("write timeout");
        stream.write_all(raw.as_bytes()).expect("write request");
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).expect("read response");
        parse_response(&bytes)
    }

    /// Sends only the header block (no body bytes) — used by the bounded body tests.
    pub fn send_head_only(&self, raw: &str) -> Response {
        let mut stream = TcpStream::connect(self.addr()).expect("connect loopback server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        stream.write_all(raw.as_bytes()).expect("write request");
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).expect("read response");
        parse_response(&bytes)
    }
}

/// One parsed HTTP response.
#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: String,
}

impl Response {
    /// The body parsed as JSON (panics with the raw body when it is not JSON).
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|error| panic!("body is not JSON ({error}): {:?}", self.body))
    }

    /// The `error` field of a JSON error body.
    pub fn error(&self) -> String {
        self.json()
            .get("error")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| panic!("no error field in body: {:?}", self.body))
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }
}

fn parse_response(bytes: &[u8]) -> Response {
    let text = String::from_utf8_lossy(bytes);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("response has no header terminator: {text:?}"));
    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("status line");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("unparseable status line: {status_line:?}"));
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    Response {
        status,
        headers,
        body: body.to_string(),
    }
}
