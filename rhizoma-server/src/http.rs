//! The loopback-only HTTP/1.1 server (std-only, no external HTTP dependency).
//!
//! Binds `127.0.0.1`/`::1` only, enforces the audited Host/Origin loopback gate
//! on every request, refuses every non-GET method with 405 by default, gates
//! the opt-in admin session behind the per-session token and the closed
//! allowlist, bounds the request head, body and socket operations, and shuts
//! down gracefully. The transport parses the envelope and serializes the
//! service reply — it holds no logic (ADR-003 rule 4).

use std::collections::BTreeMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rhizoma_observability::Level;
use serde_json::{Map, Value, json};

use crate::config::{
    ADMIN_TOKEN_HEADER, ADMIN_TOKEN_REQUIRED_ERROR, AdminReport, LOOPBACK_CLIENT_ERROR,
    MAX_ADMIN_BODY_BYTES, MAX_CONNECTIONS, MAX_HEADER_BYTES, MAX_HEADER_COUNT,
    MAX_REQUEST_LINE_BYTES, READ_ONLY_REFUSAL_MESSAGE, ServerConfig, ServerFacts, new_admin_token,
    validate_host,
};
use crate::error::ServerError;
use crate::guard;
use crate::params::QueryParams;
use crate::routes::{Reply, dispatch_get, dispatch_post};
use crate::state::AppState;

const HEAD_TERMINATOR: &[u8] = b"\r\n\r\n";

struct ServerInner {
    state: Arc<AppState>,
    facts: ServerFacts,
    admin_token: Option<String>,
    stop: Arc<AtomicBool>,
    read_timeout: Duration,
    write_timeout: Duration,
    active: AtomicUsize,
}

/// The bound loopback HTTP server.
pub struct Server {
    local_addr: SocketAddr,
    admin_token: Option<String>,
    inner: Arc<ServerInner>,
    handle: Option<JoinHandle<()>>,
    connection_handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl Server {
    /// Validates the loopback host, binds the socket and starts the accept
    /// loop. A non-loopback host is refused before any socket exists.
    pub fn bind(config: ServerConfig, state: Arc<AppState>) -> Result<Self, ServerError> {
        let host = validate_host(&config.host)?;
        let ip = match host.to_ascii_lowercase().as_str() {
            "127.0.0.1" | "localhost" => IpAddr::V4(Ipv4Addr::LOCALHOST),
            "::1" => IpAddr::V6(Ipv6Addr::LOCALHOST),
            _ => return Err(ServerError::NonLoopbackHost { host }),
        };
        let admin_token = if config.admin {
            let token = config.admin_token.clone().unwrap_or_else(new_admin_token);
            if token.trim().is_empty() {
                return Err(ServerError::Configuration(format!(
                    "the admin token must be a non-empty string or None, got {token:?}"
                )));
            }
            Some(token)
        } else {
            None
        };
        let listener = TcpListener::bind(SocketAddr::new(ip, config.port))?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let facts = ServerFacts {
            host: host.clone(),
            admin: AdminReport::new(admin_token.is_some()),
        };
        let inner = Arc::new(ServerInner {
            state,
            facts,
            admin_token: admin_token.clone(),
            stop: Arc::clone(&stop),
            read_timeout: config.read_timeout,
            write_timeout: config.write_timeout,
            active: AtomicUsize::new(0),
        });
        let connection_handles: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
        let handles_thread = Arc::clone(&connection_handles);
        let accept_inner = Arc::clone(&inner);
        let handle = thread::spawn(move || {
            while !accept_inner.stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // accept() on a non-blocking listener hands the new socket the
                        // listener's O_NONBLOCK flag on macOS/BSD; restore blocking mode so
                        // the SO_RCVTIMEO read/write timeouts set in handle_connection are
                        // honored instead of returning a spurious EAGAIN before the request
                        // bytes arrive.
                        let _ = stream.set_nonblocking(false);
                        if accept_inner.active.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                            let body = json!({
                                "error": "server is busy: too many concurrent connections"
                            });
                            let _ = write_reply(&mut stream, 503, &body, None);
                            finish_connection(&mut stream, accept_inner.read_timeout);
                            continue;
                        }
                        accept_inner.active.fetch_add(1, Ordering::SeqCst);
                        let connection_inner = Arc::clone(&accept_inner);
                        let connection_handle = thread::spawn(move || {
                            handle_connection(&connection_inner, stream);
                            connection_inner.active.fetch_sub(1, Ordering::SeqCst);
                        });
                        let mut handles = handles_thread
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner());
                        handles.retain(|handle| !handle.is_finished());
                        handles.push(connection_handle);
                    }
                    Err(error) if error.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => thread::sleep(Duration::from_millis(5)),
                }
            }
        });
        Ok(Self {
            local_addr,
            admin_token,
            inner,
            handle: Some(handle),
            connection_handles,
        })
    }

    /// The bound loopback socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// The per-session admin token when admin mode is on. Printed only to the
    /// local console by the host; never served by any GET endpoint, never
    /// logged and never stored.
    pub fn admin_token(&self) -> Option<&str> {
        self.admin_token.as_deref()
    }

    /// Stops the accept loop and waits for the listener and in-flight
    /// connections to finish.
    pub fn shutdown(&mut self) {
        self.inner.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self
                .connection_handles
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct RequestHead {
    method: String,
    target: String,
    headers: BTreeMap<String, String>,
}

impl RequestHead {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "request head is not valid UTF-8".to_string())?;
        let mut lines = text.split("\r\n");
        let request_line = lines
            .next()
            .ok_or_else(|| "missing request line".to_string())?;
        if request_line.len() > MAX_REQUEST_LINE_BYTES {
            return Err("request line is too large".to_string());
        }
        let mut parts = request_line.split(' ');
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("");
        let version = parts.next().unwrap_or("");
        if method.is_empty() || target.is_empty() || version.is_empty() || parts.next().is_some() {
            return Err("malformed request line".to_string());
        }
        if !version.starts_with("HTTP/1.") {
            return Err("unsupported HTTP version".to_string());
        }
        if !target.starts_with('/') {
            return Err("request target must be an origin-form path".to_string());
        }
        let mut headers: BTreeMap<String, String> = BTreeMap::new();
        let mut count = 0_usize;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            count += 1;
            if count > MAX_HEADER_COUNT {
                return Err("too many request headers".to_string());
            }
            let Some((name, value)) = line.split_once(':') else {
                return Err("malformed request header".to_string());
            };
            let name = name.trim().to_ascii_lowercase();
            if name.is_empty() {
                return Err("malformed request header".to_string());
            }
            headers
                .entry(name)
                .or_insert_with(|| value.trim().to_string());
        }
        Ok(Self {
            method: method.to_string(),
            target: target.to_string(),
            headers,
        })
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

enum HeadError {
    Io,
    TooLarge,
    Malformed(String),
}

/// The request head bytes plus the body bytes already read off the socket.
struct HeadBytes {
    head: Vec<u8>,
    leftover: Vec<u8>,
}

fn read_head(stream: &mut TcpStream) -> Result<Option<HeadBytes>, HeadError> {
    let limit = MAX_REQUEST_LINE_BYTES + MAX_HEADER_BYTES + HEAD_TERMINATOR.len();
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 1024];
    loop {
        if let Some(position) = find_subslice(&buffer, HEAD_TERMINATOR) {
            let leftover = buffer[position + HEAD_TERMINATOR.len()..].to_vec();
            buffer.truncate(position);
            return Ok(Some(HeadBytes {
                head: buffer,
                leftover,
            }));
        }
        if buffer.len() > limit {
            return Err(HeadError::TooLarge);
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                if buffer.is_empty() {
                    return Ok(None);
                }
                return Err(HeadError::Malformed(
                    "request head is incomplete".to_string(),
                ));
            }
            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(HeadError::Io),
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn handle_connection(inner: &Arc<ServerInner>, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(inner.read_timeout));
    let _ = stream.set_write_timeout(Some(inner.write_timeout));
    let HeadBytes {
        head: bytes,
        mut leftover,
    } = match read_head(&mut stream) {
        Ok(Some(parts)) => parts,
        Ok(None) => return,
        Err(HeadError::TooLarge) => {
            let body = json!({ "error": "request head is too large" });
            let _ = write_reply(&mut stream, 400, &body, None);
            finish_connection(&mut stream, inner.read_timeout);
            return;
        }
        Err(HeadError::Malformed(message)) => {
            let body = json!({ "error": message });
            let _ = write_reply(&mut stream, 400, &body, None);
            finish_connection(&mut stream, inner.read_timeout);
            return;
        }
        Err(HeadError::Io) => return,
    };
    let head = match RequestHead::parse(&bytes) {
        Ok(head) => head,
        Err(message) => {
            let body = json!({ "error": message });
            let _ = write_reply(&mut stream, 400, &body, None);
            finish_connection(&mut stream, inner.read_timeout);
            return;
        }
    };
    let (raw_path, query) = match head.target.split_once('?') {
        Some((path, query)) => (path.to_string(), Some(query.to_string())),
        None => (head.target.clone(), None),
    };
    let params = QueryParams::parse(query.as_deref());

    let outcome = handle_request(inner, &mut stream, &head, &raw_path, &params, &mut leftover);
    let reply = match outcome {
        Ok(reply) => reply,
        Err(error) => {
            let status = error.status_code();
            Reply::Json {
                status,
                body: json!({ "error": error.to_string() }),
            }
        }
    };
    let status = reply.status();
    let allow = if status == 405 {
        Some(if inner.admin_token.is_some() {
            "GET, POST"
        } else {
            "GET"
        })
    } else {
        None
    };
    let (content_type, body) = match &reply {
        Reply::Json { body, .. } => (
            "application/json; charset=utf-8",
            serde_json::to_vec(body)
                .unwrap_or_else(|_| b"{\"error\":\"response serialization failed\"}".to_vec()),
        ),
        Reply::Html { body, .. } => ("text/html; charset=utf-8", body.as_bytes().to_vec()),
        Reply::Asset {
            content_type, body, ..
        } => (*content_type, body.as_bytes().to_vec()),
    };
    let _ = write_http(&mut stream, status, content_type, &body, allow);
    record_event(inner, &head.method, &raw_path, status);
    finish_connection(&mut stream, inner.read_timeout);
}

/// Half-closes the response side and drains the remaining request bytes with a
/// short bound, so an early refusal (an over-cap body, an oversized head) never
/// resets the client's read with unread bytes still in the socket buffer.
fn finish_connection(stream: &mut TcpStream, read_timeout: Duration) {
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(read_timeout.min(Duration::from_millis(200))));
    let mut scratch = [0_u8; 4096];
    let mut drained = 0_usize;
    while drained < 256 * 1024 {
        match stream.read(&mut scratch) {
            Ok(0) => break,
            Ok(read) => drained += read,
            Err(_) => break,
        }
    }
}

fn handle_request(
    inner: &Arc<ServerInner>,
    stream: &mut TcpStream,
    head: &RequestHead,
    raw_path: &str,
    params: &QueryParams,
    leftover: &mut Vec<u8>,
) -> Result<Reply, ServerError> {
    // The loopback Host/Origin gate guards every request, every method.
    if !guard::loopback_client(head.header("host"), head.header("origin")) {
        return Err(ServerError::Forbidden(LOOPBACK_CLIENT_ERROR.to_string()));
    }
    match head.method.as_str() {
        "GET" => dispatch_get(&inner.state, raw_path, params, &inner.facts),
        "POST" => handle_post(inner, stream, head, raw_path, leftover),
        _ => Err(ServerError::MethodNotAllowed(
            READ_ONLY_REFUSAL_MESSAGE.to_string(),
        )),
    }
}

fn handle_post(
    inner: &Arc<ServerInner>,
    stream: &mut TcpStream,
    head: &RequestHead,
    raw_path: &str,
    leftover: &mut Vec<u8>,
) -> Result<Reply, ServerError> {
    let Some(expected_token) = inner.admin_token.as_deref() else {
        // Read-only by construction: every write method is refused.
        return Err(ServerError::MethodNotAllowed(
            READ_ONLY_REFUSAL_MESSAGE.to_string(),
        ));
    };
    let token_header = ADMIN_TOKEN_HEADER.to_ascii_lowercase();
    if !guard::token_matches(head.header(&token_header), expected_token) {
        return Err(ServerError::Forbidden(
            ADMIN_TOKEN_REQUIRED_ERROR.to_string(),
        ));
    }
    if !guard::is_admin_write_route(raw_path) {
        return Err(ServerError::Forbidden(format!(
            "{raw_path} is not an allowlisted admin mutation; allowed: {}",
            guard::admin_write_routes().join(", ")
        )));
    }
    let body = read_admin_body(stream, head, leftover)?;
    dispatch_post(&inner.state, raw_path, &body)
}

fn read_admin_body(
    stream: &mut TcpStream,
    head: &RequestHead,
    leftover: &mut Vec<u8>,
) -> Result<Map<String, Value>, ServerError> {
    if let Some(encoding) = head.header("transfer-encoding") {
        if !encoding.eq_ignore_ascii_case("identity") {
            return Err(ServerError::BadRequest(
                "chunked request bodies are not supported; send Content-Length".to_string(),
            ));
        }
    }
    let length: i64 = match head.header("content-length") {
        None => 0,
        Some(raw) => raw.trim().parse::<i64>().map_err(|_| {
            ServerError::BadRequest("admin request Content-Length must be an integer".to_string())
        })?,
    };
    if length < 0 || length as usize > MAX_ADMIN_BODY_BYTES {
        return Err(ServerError::BadRequest(format!(
            "admin request body must be within 0..{MAX_ADMIN_BODY_BYTES} bytes, got {length}"
        )));
    }
    let mut raw = vec![0_u8; length as usize];
    if length > 0 {
        let available = leftover.len().min(raw.len());
        raw[..available].copy_from_slice(&leftover[..available]);
        leftover.drain(..available);
        if available < raw.len() {
            stream.read_exact(&mut raw[available..]).map_err(|_| {
                ServerError::BadRequest("admin request body is incomplete".to_string())
            })?;
        }
    }
    if raw.is_empty() {
        return Err(ServerError::BadRequest(
            "admin request body must be a JSON object".to_string(),
        ));
    }
    let text = std::str::from_utf8(&raw).map_err(|_| {
        ServerError::BadRequest("admin request body must be valid JSON".to_string())
    })?;
    let value: Value = serde_json::from_str(text).map_err(|_| {
        ServerError::BadRequest("admin request body must be valid JSON".to_string())
    })?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(ServerError::BadRequest(
            "admin request body must be a JSON object".to_string(),
        )),
    }
}

fn record_event(inner: &Arc<ServerInner>, method: &str, path: &str, status: u16) {
    let mut fields = BTreeMap::new();
    fields.insert("method".to_string(), method.to_string());
    fields.insert("path".to_string(), path.to_string());
    fields.insert("status".to_string(), status.to_string());
    let metrics = inner.state.metrics();
    metrics.increment("http_requests_total", 1);
    metrics.increment(&format!("http_status_{status}"), 1);
    metrics.record_digest("last_http_path", path);
    inner
        .state
        .observe(Level::Info, "rhizoma_server::http", "http.request", fields);
}

fn write_reply(
    stream: &mut TcpStream,
    status: u16,
    body: &Value,
    allow: Option<&str>,
) -> std::io::Result<()> {
    let payload = serde_json::to_vec(body)
        .unwrap_or_else(|_| b"{\"error\":\"response serialization failed\"}".to_vec());
    write_http(
        stream,
        status,
        "application/json; charset=utf-8",
        &payload,
        allow,
    )
}

fn write_http(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    allow: Option<&str>,
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n",
        reason_phrase(status),
        body.len()
    );
    if let Some(allow) = allow {
        head.push_str(&format!("Allow: {allow}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}
