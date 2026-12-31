//! The loopback HTTP tier (ADR-009): OpenAI-compatible `/v1/embeddings` and
//! `/v1/rerank` against a configurable base URL (default
//! `http://127.0.0.1:8082/v1`).
//!
//! **Transport: a bounded std-only HTTP/1.1 client.** The default build carries
//! no HTTP dependency at all; the client speaks **plain HTTP to a loopback host
//! only** (`localhost`, `127.0.0.1`, `::1`), with an explicit connect/read/write
//! timeout, a bounded response size, `Content-Length` and `Transfer-Encoding:
//! chunked` framing, and no TLS. An `https://` endpoint or a non-loopback host
//! is refused loudly ([`ProviderError::Unsupported`] /
//! [`ProviderError::EndpointNotLoopback`]) before any socket is opened; the
//! remote tier's transport is opt-in and not part of this build.
//!
//! **Keyless loopback.** A loopback endpoint is called with no `Authorization`
//! header at all unless a key is stated; a stated key always rides along. A
//! remote endpoint without a key is refused loudly with the audited
//! `missing_credential_message` wording, before any socket is opened.
//!
//! **Strict responses.** The request's inputs and the response's vectors must
//! agree one for one: a missing `data` array, a count mismatch, an out-of-range
//! or duplicate `index`, a non-numeric, empty or dimension-mismatched vector is
//! a `MalformedResponse`, never a silently wrong ranking. Rerank scores arrive
//! as `results`/`data` with `index`/`document_index` and
//! `relevance_score`/`score` (the audited parsing spellings) and are returned
//! sorted by document index.

use std::collections::BTreeMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv6Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use rhizoma_domain::{Env, RhizomaSettings};
use serde_json::{Value, json};

use crate::config::{LOOPBACK_HOSTS, PROVIDER_NAME, ProviderConfig, is_loopback_endpoint};
use crate::error::{ProviderError, ProviderResult};
use crate::provider::{EmbedRequest, Embedder, RerankRequest, Reranker};
use crate::types::{CapabilityKind, Embedding, ProviderKind, RerankScore};

/// Bound on the response header block.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Bound on a response body (8 MiB).
pub const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Bound on the body excerpt quoted in a status error.
pub const MAX_STATUS_EXCERPT: usize = 200;

/// The loopback HTTP provider: one client serving both the embed and the
/// rerank capability, with the endpoint, credential, model, timeout and retry
/// policy resolved in [`ProviderConfig`].
#[derive(Debug, Clone)]
pub struct LoopbackProvider {
    config: ProviderConfig,
    embed_timeout: Duration,
}

impl LoopbackProvider {
    /// Builds a provider from a resolved configuration, running the
    /// construction-boundary local-only guard first: an injected
    /// [`ProviderConfig`] cannot bypass the guard.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::LocalOnlyViolation`] when the guard is on and a
    /// configured endpoint is not loopback.
    pub fn from_config(config: ProviderConfig) -> ProviderResult<Self> {
        config.validate_as_injected()?;
        Ok(Self {
            embed_timeout: config.timeout,
            config,
        })
    }

    /// Builds a provider from the typed settings and the environment.
    ///
    /// # Errors
    ///
    /// Propagates the resolution errors of [`ProviderConfig::from_settings`].
    pub fn from_settings(settings: &RhizomaSettings, env: &dyn Env) -> ProviderResult<Self> {
        let (config, embed_timeout) = ProviderConfig::resolve_timeouts(settings, env)?;
        let mut provider = Self::from_config(config)?;
        provider.embed_timeout = embed_timeout;
        Ok(provider)
    }

    /// Network budget for one embedding call, including transient retries.
    #[must_use]
    pub fn embed_timeout(&self) -> Duration {
        self.embed_timeout
    }

    /// The resolved configuration.
    #[must_use]
    pub fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// Human-readable provider name.
    #[must_use]
    pub fn name(&self) -> String {
        PROVIDER_NAME.to_string()
    }

    /// Identity of the embedding function for content-addressed caching.
    #[must_use]
    pub fn embed_fingerprint(&self) -> String {
        self.config.fingerprint()
    }

    /// Identity of the rerank function for content-addressed caching.
    #[must_use]
    pub fn rerank_fingerprint(&self) -> String {
        self.config.rerank_fingerprint()
    }

    /// Whether the provider can be used right now: a stated embed credential or
    /// a loopback embed endpoint (the audited `NaNProvider.is_available`).
    /// Deliberately cheap and offline: it never performs a network probe.
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.config.embed_is_available()
    }

    /// The audited credential rule, per capability: a stated key rides along;
    /// a keyless call is allowed only against a loopback endpoint (and then
    /// carries no `Authorization` header at all); a remote endpoint without a
    /// key is refused loudly before any socket is opened.
    fn authorization_header(
        &self,
        capability: CapabilityKind,
        base_url: &str,
        api_key: Option<&str>,
    ) -> ProviderResult<Option<String>> {
        if let Some(key) = api_key.filter(|key| !key.is_empty()) {
            return Ok(Some(format!("Bearer {key}")));
        }
        if is_loopback_endpoint(base_url) {
            return Ok(None);
        }
        let (generic, legacy) = credential_hint(capability);
        Err(ProviderError::MissingCredential {
            capability,
            generic,
            legacy,
        })
    }

    /// One JSON request with the bounded retry policy for transient statuses.
    fn request_json(
        &self,
        capability: CapabilityKind,
        base_url: &str,
        route: &str,
        body: &Value,
        api_key: Option<&str>,
    ) -> ProviderResult<Value> {
        let authorization = self.authorization_header(capability, base_url, api_key)?;
        let endpoint = parse_endpoint(capability, base_url, route)?;
        let payload = serde_json::to_vec(body).map_err(|error| ProviderError::Unsupported {
            capability,
            detail: format!("request body cannot be serialised: {error}"),
        })?;

        let budget = Budget {
            started: (capability == CapabilityKind::Embed).then(Instant::now),
            timeout: if capability == CapabilityKind::Embed {
                self.embed_timeout
            } else {
                self.config.timeout
            },
        };
        let mut attempt = 0u32;
        loop {
            let response =
                self.send_once(capability, &endpoint, &authorization, &payload, budget)?;
            budget.check(capability)?;
            if (200..300).contains(&response.status) {
                return serde_json::from_slice(&response.body).map_err(|error| {
                    ProviderError::MalformedResponse {
                        capability,
                        detail: format!("response body is not JSON: {error}"),
                    }
                });
            }
            if is_transient_status(response.status) && attempt < self.config.max_retries {
                let delay = retry_delay(attempt, self.config.max_retry_wait);
                if budget.started.is_some() && delay >= budget.check(capability)? {
                    return Err(ProviderError::Timeout {
                        capability,
                        after_ms: budget.millis(),
                        detail: "retry wait exceeds remaining embedding budget".into(),
                    });
                }
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                attempt += 1;
                continue;
            }
            return Err(ProviderError::Status {
                capability,
                status: response.status,
                detail: body_excerpt(&response.body),
            });
        }
    }

    fn send_once(
        &self,
        capability: CapabilityKind,
        endpoint: &HttpEndpoint,
        authorization: &Option<String>,
        payload: &[u8],
        budget: Budget,
    ) -> ProviderResult<HttpResponse> {
        let timeout_ms = budget.millis();
        let socket = TcpStream::connect_timeout(&endpoint.address, budget.check(capability)?)
            .map_err(|error| io_failure(capability, timeout_ms, "connect", &error))?;
        let _ = socket.set_nodelay(true);
        let mut stream = BudgetStream { socket, budget };

        let mut head = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: \
             application/json\r\nContent-Length: {}\r\n",
            endpoint.path,
            endpoint.host_header,
            payload.len()
        );
        if let Some(value) = authorization {
            head.push_str("Authorization: ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head.push_str("Connection: close\r\n\r\n");
        stream
            .write_all(head.as_bytes())
            .map_err(|error| io_failure(capability, timeout_ms, "write", &error))?;
        stream
            .write_all(payload)
            .map_err(|error| io_failure(capability, timeout_ms, "write", &error))?;
        stream
            .flush()
            .map_err(|error| io_failure(capability, timeout_ms, "flush", &error))?;

        read_response(&mut stream, capability, timeout_ms)
    }
}

impl Embedder for LoopbackProvider {
    fn kind(&self) -> ProviderKind {
        crate::config::provider_kind_for_endpoint(&self.config.embed_base_url)
    }

    fn name(&self) -> String {
        LoopbackProvider::name(self)
    }

    fn is_available(&self) -> bool {
        LoopbackProvider::is_available(self)
    }

    fn embed(&self, request: &EmbedRequest) -> ProviderResult<Vec<Embedding>> {
        if request.texts.is_empty() {
            return Ok(Vec::new());
        }
        let body = json!({
            "model": &self.config.embed_model,
            "input": &request.texts,
        });
        let value = self.request_json(
            CapabilityKind::Embed,
            &self.config.embed_base_url,
            "/embeddings",
            &body,
            self.config.embed_api_key.as_deref(),
        )?;
        parse_embeddings(CapabilityKind::Embed, request.texts.len(), &value)
    }
}

impl Reranker for LoopbackProvider {
    fn kind(&self) -> ProviderKind {
        crate::config::provider_kind_for_endpoint(&self.config.rerank_base_url)
    }

    fn name(&self) -> String {
        LoopbackProvider::name(self)
    }

    fn is_available(&self) -> bool {
        self.config.rerank_is_available()
    }

    fn rerank(&self, request: &RerankRequest) -> ProviderResult<Vec<RerankScore>> {
        if request.documents.is_empty() {
            return Ok(Vec::new());
        }
        let body = json!({
            "model": &self.config.rerank_model,
            "query": &request.query,
            "documents": &request.documents,
        });
        let value = self.request_json(
            CapabilityKind::Rerank,
            &self.config.rerank_base_url,
            "/rerank",
            &body,
            self.config.rerank_api_key.as_deref(),
        )?;
        parse_rerank(CapabilityKind::Rerank, request.documents.len(), &value)
    }
}

/// The credential hint of a capability: the variable to set from now on and the
/// legacy variables that still work (the audited `missing_credential_message`).
fn credential_hint(capability: CapabilityKind) -> (&'static str, &'static str) {
    match capability {
        CapabilityKind::Embed => (
            "RHIZOMA_EMBED_API_KEY",
            "JAI_CTX_EMBED_API_KEY or NAN_EMBED_API_KEY or NAN_API_KEY",
        ),
        CapabilityKind::Rerank => (
            "RHIZOMA_RERANK_API_KEY",
            "JAI_CTX_RERANK_API_KEY or NAN_RERANK_API_KEY or NAN_API_KEY",
        ),
        CapabilityKind::Complete | CapabilityKind::Extract => {
            ("NAN_API_KEY", "JAI_CTX_API_KEY or NAN_API_KEY")
        }
    }
}

fn is_transient_status(status: u16) -> bool {
    status == 429 || (500..600).contains(&status)
}

/// `2^attempt` seconds capped by the configured maximum wait (the audited
/// backoff rule).
fn retry_delay(attempt: u32, max_wait: Duration) -> Duration {
    let seconds = 2_f64.powi(i32::try_from(attempt).unwrap_or(i32::MAX));
    Duration::try_from_secs_f64(seconds)
        .unwrap_or(max_wait)
        .min(max_wait)
}

fn body_excerpt(body: &[u8]) -> String {
    let end = body.len().min(MAX_STATUS_EXCERPT);
    String::from_utf8_lossy(&body[..end]).trim().to_string()
}

// Embeddings share one monotonic budget across all attempts. Reranking
// retains the original per-operation timeout (no start instant).
#[derive(Clone, Copy)]
struct Budget {
    started: Option<Instant>,
    timeout: Duration,
}

impl Budget {
    fn millis(self) -> u64 {
        u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX)
    }

    fn remaining(self) -> std::io::Result<Duration> {
        let elapsed = self.started.map_or(Duration::ZERO, |start| start.elapsed());
        self.timeout
            .checked_sub(elapsed)
            .filter(|time| !time.is_zero())
            .ok_or_else(|| ErrorKind::TimedOut.into())
    }

    fn check(self, capability: CapabilityKind) -> ProviderResult<Duration> {
        self.remaining()
            .map_err(|error| io_failure(capability, self.millis(), "request budget", &error))
    }
}

struct BudgetStream {
    socket: TcpStream,
    budget: Budget,
}

impl Read for BudgetStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.socket
            .set_read_timeout(Some(self.budget.remaining()?))?;
        self.socket.read(buf)
    }
}

impl Write for BudgetStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.socket
            .set_write_timeout(Some(self.budget.remaining()?))?;
        self.socket.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.socket.flush()
    }
}

fn io_failure(
    capability: CapabilityKind,
    timeout_ms: u64,
    stage: &str,
    error: &std::io::Error,
) -> ProviderError {
    match error.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => ProviderError::Timeout {
            capability,
            after_ms: timeout_ms,
            detail: format!("{stage}: {error}"),
        },
        _ => ProviderError::Transport {
            capability,
            detail: format!("{stage}: {error}"),
        },
    }
}

/// A parsed loopback endpoint: the socket to reach, the `Host` header value and
/// the request path.
struct HttpEndpoint {
    address: SocketAddr,
    host_header: String,
    path: String,
}

/// Parses `base_url` into a loopback plain-HTTP endpoint with `route` appended.
///
/// Refusals, in this order: no authority or a non-loopback host
/// ([`ProviderError::EndpointNotLoopback`]), a scheme other than `http`
/// ([`ProviderError::Unsupported`], the std client has no TLS), an unparsable
/// port ([`ProviderError::Unsupported`]).
fn parse_endpoint(
    capability: CapabilityKind,
    base_url: &str,
    route: &str,
) -> ProviderResult<HttpEndpoint> {
    let not_loopback = || ProviderError::EndpointNotLoopback {
        capability,
        url: base_url.to_string(),
    };
    let Some((scheme, rest)) = base_url.split_once("://") else {
        return Err(not_loopback());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let base_path = &rest[authority_end..];
    let host_port = match authority.rsplit_once('@') {
        Some((_userinfo, host_port)) => host_port,
        None => authority,
    };
    if host_port.is_empty() {
        return Err(not_loopback());
    }
    let (host, port_raw) = if let Some(bracketed) = host_port.strip_prefix('[') {
        let Some((host, tail)) = bracketed.split_once(']') else {
            return Err(not_loopback());
        };
        (host.to_string(), tail.strip_prefix(':'))
    } else if let Some((host, port)) = host_port.rsplit_once(':') {
        (host.to_string(), Some(port))
    } else {
        (host_port.to_string(), None)
    };
    let host = host.to_ascii_lowercase();
    if !LOOPBACK_HOSTS.contains(&host.as_str()) {
        return Err(not_loopback());
    }
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(ProviderError::Unsupported {
            capability,
            detail: format!(
                "endpoint scheme `{scheme}` is not supported: the std loopback client speaks \
                 plain http only (no TLS); point it at an http loopback endpoint"
            ),
        });
    }
    let port = match port_raw {
        None | Some("") => 80u16,
        Some(raw) => raw.parse::<u16>().map_err(|_| ProviderError::Unsupported {
            capability,
            detail: format!("endpoint `{base_url}` carries an invalid port `{raw}`"),
        })?,
    };
    let address = if host == "::1" {
        SocketAddr::from((Ipv6Addr::LOCALHOST, port))
    } else {
        SocketAddr::from(([127, 0, 0, 1], port))
    };
    let host_header = if host == "::1" {
        format!("[::1]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let path = format!("{}{route}", base_path.trim_end_matches('/'));
    Ok(HttpEndpoint {
        address,
        host_header,
        path,
    })
}

struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

fn read_response(
    stream: &mut BudgetStream,
    capability: CapabilityKind,
    timeout_ms: u64,
) -> ProviderResult<HttpResponse> {
    let mut buffer: Vec<u8> = Vec::new();
    let header_end = loop {
        if let Some(index) = find_subslice(&buffer, b"\r\n\r\n") {
            break index + 4;
        }
        let read = read_more(
            stream,
            &mut buffer,
            capability,
            timeout_ms,
            MAX_HEADER_BYTES,
            "headers",
        )?;
        if read == 0 {
            return Err(ProviderError::MalformedResponse {
                capability,
                detail: "connection closed before the response headers were complete".to_string(),
            });
        }
    };

    let head = String::from_utf8_lossy(&buffer[..header_end - 4]).into_owned();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| ProviderError::MalformedResponse {
            capability,
            detail: format!("malformed HTTP status line `{status_line}`"),
        })?;
    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }

    let mut body = buffer[header_end..].to_vec();
    let chunked = headers
        .get("transfer-encoding")
        .is_some_and(|value| value.to_ascii_lowercase().contains("chunked"));
    if chunked {
        body = decode_chunked(stream, body, capability, timeout_ms)?;
    } else if let Some(raw_length) = headers.get("content-length") {
        let length = raw_length
            .parse::<usize>()
            .map_err(|_| ProviderError::MalformedResponse {
                capability,
                detail: format!("invalid Content-Length header `{raw_length}`"),
            })?;
        if length > MAX_BODY_BYTES {
            return Err(ProviderError::MalformedResponse {
                capability,
                detail: format!("response body exceeds {MAX_BODY_BYTES} bytes"),
            });
        }
        while body.len() < length {
            let read = read_more(
                stream,
                &mut body,
                capability,
                timeout_ms,
                MAX_BODY_BYTES,
                "body",
            )?;
            if read == 0 {
                break;
            }
        }
        if body.len() < length {
            return Err(ProviderError::MalformedResponse {
                capability,
                detail: format!(
                    "response body was truncated: expected {length} bytes, got {}",
                    body.len()
                ),
            });
        }
        body.truncate(length);
    } else {
        loop {
            let read = read_more(
                stream,
                &mut body,
                capability,
                timeout_ms,
                MAX_BODY_BYTES,
                "body",
            )?;
            if read == 0 {
                break;
            }
        }
    }

    Ok(HttpResponse { status, body })
}

fn decode_chunked(
    stream: &mut BudgetStream,
    mut buffer: Vec<u8>,
    capability: CapabilityKind,
    timeout_ms: u64,
) -> ProviderResult<Vec<u8>> {
    let framing_bound = MAX_BODY_BYTES + 4096;
    let mut output: Vec<u8> = Vec::new();
    loop {
        let line_end = loop {
            if let Some(index) = find_subslice(&buffer, b"\r\n") {
                break index;
            }
            let read = read_more(
                stream,
                &mut buffer,
                capability,
                timeout_ms,
                framing_bound,
                "chunked body",
            )?;
            if read == 0 {
                return Err(ProviderError::MalformedResponse {
                    capability,
                    detail: "chunked response ended inside a chunk header".to_string(),
                });
            }
        };
        let header = String::from_utf8_lossy(&buffer[..line_end]).into_owned();
        let token = header.split(';').next().unwrap_or_default().trim();
        let size =
            usize::from_str_radix(token, 16).map_err(|_| ProviderError::MalformedResponse {
                capability,
                detail: format!("invalid chunk size `{token}`"),
            })?;
        buffer.drain(..line_end + 2);
        if size == 0 {
            break;
        }
        if output.len() + size > MAX_BODY_BYTES {
            return Err(ProviderError::MalformedResponse {
                capability,
                detail: format!("response body exceeds {MAX_BODY_BYTES} bytes"),
            });
        }
        while buffer.len() < size + 2 {
            let read = read_more(
                stream,
                &mut buffer,
                capability,
                timeout_ms,
                framing_bound,
                "chunked body",
            )?;
            if read == 0 {
                return Err(ProviderError::MalformedResponse {
                    capability,
                    detail: "chunked response ended inside a chunk".to_string(),
                });
            }
        }
        output.extend_from_slice(&buffer[..size]);
        if &buffer[size..size + 2] != b"\r\n" {
            return Err(ProviderError::MalformedResponse {
                capability,
                detail: "chunk is not terminated by CRLF".to_string(),
            });
        }
        buffer.drain(..size + 2);
    }
    Ok(output)
}

fn read_more(
    stream: &mut BudgetStream,
    buffer: &mut Vec<u8>,
    capability: CapabilityKind,
    timeout_ms: u64,
    limit: usize,
    what: &str,
) -> ProviderResult<usize> {
    let mut chunk = [0u8; 4096];
    match stream.read(&mut chunk) {
        Ok(0) => Ok(0),
        Ok(read) => {
            buffer.extend_from_slice(&chunk[..read]);
            if buffer.len() > limit {
                return Err(ProviderError::MalformedResponse {
                    capability,
                    detail: format!("response {what} exceed {limit} bytes"),
                });
            }
            Ok(read)
        }
        Err(error) => Err(io_failure(capability, timeout_ms, "read", &error)),
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Strict OpenAI-compatible embeddings parsing: `{"data":[{"index":0,
/// "embedding":[...]}]}`, one entry per input, indices a permutation of
/// `0..expected`, non-empty finite vectors of one shared dimension. Items are
/// placed by `index`, never by arrival order.
fn parse_embeddings(
    capability: CapabilityKind,
    expected: usize,
    value: &Value,
) -> ProviderResult<Vec<Embedding>> {
    let malformed = |detail: String| ProviderError::MalformedResponse { capability, detail };
    let object = value
        .as_object()
        .ok_or_else(|| malformed("response body is not a JSON object".to_string()))?;
    let data = object
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("response has no `data` array".to_string()))?;
    if data.len() != expected {
        return Err(malformed(format!(
            "embedding count mismatch: expected {expected}, got {}",
            data.len()
        )));
    }
    let mut slots: Vec<Option<Embedding>> = vec![None; expected];
    let mut dimension: Option<usize> = None;
    for (position, item) in data.iter().enumerate() {
        let item_object = item
            .as_object()
            .ok_or_else(|| malformed(format!("data item {position} is not an object")))?;
        let index = item_object
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|raw| usize::try_from(raw).ok())
            .ok_or_else(|| malformed(format!("data item {position} has no integer `index`")))?;
        if index >= expected {
            return Err(malformed(format!(
                "index {index} is out of range for {expected} inputs"
            )));
        }
        if slots[index].is_some() {
            return Err(malformed(format!(
                "duplicate index {index} in the embedding response"
            )));
        }
        let raw_values = item_object
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed(format!("data item {position} has no `embedding` array")))?;
        if raw_values.is_empty() {
            return Err(malformed(format!("embedding at index {index} is empty")));
        }
        let mut vector = Vec::with_capacity(raw_values.len());
        for raw in raw_values {
            let number = raw.as_f64().ok_or_else(|| {
                malformed(format!("embedding value at index {index} is not a number"))
            })?;
            let narrowed = number as f32;
            if !narrowed.is_finite() {
                return Err(malformed(format!(
                    "embedding value at index {index} is not a finite number"
                )));
            }
            vector.push(narrowed);
        }
        match dimension {
            None => dimension = Some(vector.len()),
            Some(dim) if dim != vector.len() => {
                return Err(malformed(format!(
                    "embedding dimension mismatch: expected {dim}, got {}",
                    vector.len()
                )));
            }
            Some(_) => {}
        }
        slots[index] = Some(Embedding::new(vector));
    }
    let mut embeddings = Vec::with_capacity(expected);
    for (index, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(embedding) => embeddings.push(embedding),
            None => {
                return Err(malformed(format!(
                    "embedding response is missing an `embedding` for input {index}"
                )));
            }
        }
    }
    Ok(embeddings)
}

/// Strict rerank parsing: `results` (or the legacy `data` array) of items with
/// `index`/`document_index` and `relevance_score`/`score`, indices in range and
/// unique, returned sorted by document index.
fn parse_rerank(
    capability: CapabilityKind,
    documents: usize,
    value: &Value,
) -> ProviderResult<Vec<RerankScore>> {
    let malformed = |detail: String| ProviderError::MalformedResponse { capability, detail };
    let object = value
        .as_object()
        .ok_or_else(|| malformed("response body is not a JSON object".to_string()))?;
    let results = object
        .get("results")
        .or_else(|| object.get("data"))
        .ok_or_else(|| malformed("response has no `results` or `data` array".to_string()))?
        .as_array()
        .ok_or_else(|| malformed("response `results` is not an array".to_string()))?;
    let mut scores: Vec<RerankScore> = Vec::with_capacity(results.len());
    for (position, item) in results.iter().enumerate() {
        let item_object = item
            .as_object()
            .ok_or_else(|| malformed(format!("result {position} is not an object")))?;
        let index = item_object
            .get("index")
            .or_else(|| item_object.get("document_index"))
            .and_then(Value::as_u64)
            .and_then(|raw| usize::try_from(raw).ok())
            .ok_or_else(|| malformed(format!("result {position} has no integer `index`")))?;
        if index >= documents {
            return Err(malformed(format!(
                "result index {index} is out of range for {documents} documents"
            )));
        }
        if scores.iter().any(|existing| existing.index == index) {
            return Err(malformed(format!(
                "duplicate index {index} in the rerank response"
            )));
        }
        let score = item_object
            .get("relevance_score")
            .or_else(|| item_object.get("score"))
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                malformed(format!(
                    "result {position} has no numeric `score` or `relevance_score`"
                ))
            })?;
        scores.push(RerankScore::new(index, score));
    }
    scores.sort_by_key(|score| score.index);
    Ok(scores)
}
