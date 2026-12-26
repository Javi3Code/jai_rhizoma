//! T10: the MCP server must wire the semantic providers the resolved settings
//! configure, through the canonical composition seam
//! (`rhizoma_server::compose_retrieval_providers`), instead of hardcoding the
//! keyword floor.
//!
//! The test double is a loopback HTTP server injected through the same seam
//! production uses — resolved settings (`RHIZOMA_EMBED_BASE_URL` /
//! `RHIZOMA_RERANK_BASE_URL`) folded by `resolve_settings`, composed by the
//! canonical composer, called by the loopback provider: no new public API and
//! no socket beyond loopback. Three heads are pinned:
//!
//! * with a reachable provider the semantic arm produces semantic scores and
//!   no degraded reason, and the result shape stays the frozen ten keys;
//! * with an unreachable endpoint the search degrades with the existing
//!   `provider_error` reason and the frozen shape plus `degraded_reason`;
//! * with settings that name no endpoint the search stays lexical-only with
//!   the existing `no_semantic_provider` reason.
//!
//! Two further heads pin the composition seam itself: the capability snapshot
//! `compose_retrieval_providers` composes is observable on the MCP search
//! surface (the plan never takes `R0` with a reachable provider, and the row's
//! `provider` stays `lexical_only` without one), and the MCP cache wrapper is
//! the records provider the semantic composition serves through (the second
//! identical search is served from cache).

mod common;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use common::{Harness, MapEnv};
use serde_json::{Value, json};

/// The ten mandatory result keys of the audited search contract, sorted.
const FROZEN_SEARCH_KEYS: [&str; 10] = [
    "content",
    "fusion_score",
    "hybrid_score",
    "id",
    "keyword_score",
    "provider",
    "rerank_score",
    "semantic_score",
    "tier",
    "title",
];

fn sorted_keys(value: &Value) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .unwrap_or_else(|| panic!("expected an object, got {value}"))
        .keys()
        .cloned()
        .collect();
    keys.sort_unstable();
    keys
}

/// A loopback HTTP test double speaking the OpenAI-compatible `/embeddings`
/// and `/rerank` routes: every input embeds to the same unit vector and every
/// document reranks to the same score, so a reachable provider is
/// deterministic. It is injected through the settings seam only. The per-route
/// call counters make the contact observable: a test can pin that the embed
/// and rerank endpoints were actually reached through the MCP path.
struct StubProvider {
    addr: String,
    base_url: String,
    embed_calls: Arc<AtomicUsize>,
    rerank_calls: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl StubProvider {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("the stub binds a loopback port");
        let port = listener
            .local_addr()
            .expect("the stub port resolves")
            .port();
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&shutdown);
        let embed_calls = Arc::new(AtomicUsize::new(0));
        let rerank_calls = Arc::new(AtomicUsize::new(0));
        let embed_counter = Arc::clone(&embed_calls);
        let rerank_counter = Arc::clone(&rerank_calls);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if flag.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                let _ = serve_connection(&mut stream, &embed_counter, &rerank_counter);
            }
        });
        let addr = format!("127.0.0.1:{port}");
        let base_url = format!("http://{addr}/v1");
        Self {
            addr,
            base_url,
            embed_calls,
            rerank_calls,
            shutdown,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    /// How many `/embeddings` requests the stub has answered.
    fn embed_calls(&self) -> usize {
        self.embed_calls.load(Ordering::Relaxed)
    }

    /// How many `/rerank` requests the stub has answered.
    fn rerank_calls(&self) -> usize {
        self.rerank_calls.load(Ordering::Relaxed)
    }
}

impl Drop for StubProvider {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        // Wake the blocked `accept` so the thread observes the flag and exits.
        let _ = TcpStream::connect(&self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The bound on one stub connection: a hung client closes the connection
/// instead of stalling the suite.
const STUB_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// One request/response exchange: read the head, read the `Content-Length`
/// body, answer the matching route. Every read carries an explicit timeout so
/// a hung client cannot stall the suite, and the per-route counters record
/// that the endpoint was actually contacted.
fn serve_connection(
    stream: &mut TcpStream,
    embed_calls: &AtomicUsize,
    rerank_calls: &AtomicUsize,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(STUB_READ_TIMEOUT))?;
    let mut head: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        if stream.read(&mut byte)? == 0 {
            return Ok(());
        }
        head.push(byte[0]);
        if head.len() > 64 * 1024 {
            return Ok(());
        }
    }
    let head_text = String::from_utf8_lossy(&head).into_owned();
    let mut lines = head_text.lines();
    let request_line = lines.next().unwrap_or_default();
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("/")
        .to_string();
    let content_length = lines
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let body_start = head
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| index + 4)
        .unwrap_or(head.len());
    let mut body: Vec<u8> = head[body_start..].to_vec();
    while body.len() < content_length {
        let mut chunk = [0u8; 4096];
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    let response = if path.ends_with("/embeddings") {
        embed_calls.fetch_add(1, Ordering::Relaxed);
        embeddings_response(&body)
    } else if path.ends_with("/rerank") {
        rerank_calls.fetch_add(1, Ordering::Relaxed);
        rerank_response(&body)
    } else {
        br#"{"error":"unknown route"}"#.to_vec()
    };
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.len()
    )?;
    stream.write_all(&response)?;
    stream.flush()
}

/// One vector per requested input text, all the same unit vector.
fn embeddings_response(body: &[u8]) -> Vec<u8> {
    let request: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
    let inputs = request
        .get("input")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let data: Vec<Value> = (0..inputs)
        .map(|index| json!({"index": index, "embedding": [1.0_f64, 0.0, 0.0]}))
        .collect();
    serde_json::to_vec(&json!({"data": data})).expect("the stub serialises")
}

/// One score per requested document.
fn rerank_response(body: &[u8]) -> Vec<u8> {
    let request: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
    let documents = request
        .get("documents")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let results: Vec<Value> = (0..documents)
        .map(|index| json!({"index": index, "relevance_score": 0.9_f64}))
        .collect();
    serde_json::to_vec(&json!({"results": results})).expect("the stub serialises")
}

/// A loopback endpoint that fails every request deterministically: the
/// listener stays bound for the whole test — so no other process can take the
/// port between the bind and the server's connect — and every accepted
/// connection is closed at once. The provider client reports the closed
/// connection as a transport failure, the same closed degradation an
/// unreachable endpoint produces, and the client never hangs on a backlog
/// connection.
struct DeadEndpoint {
    addr: String,
    base_url: String,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl DeadEndpoint {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("the probe binds a loopback port");
        let port = listener
            .local_addr()
            .expect("the probe port resolves")
            .port();
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if flag.load(Ordering::Relaxed) {
                    break;
                }
                // Refuse deterministically: accept and close at once, so the
                // client sees a closed connection instead of a hang.
                drop(stream);
            }
        });
        let addr = format!("127.0.0.1:{port}");
        let base_url = format!("http://{addr}/v1");
        Self {
            addr,
            base_url,
            shutdown,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }
}

impl Drop for DeadEndpoint {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        // Wake the blocked `accept` so the thread observes the flag and exits.
        let _ = TcpStream::connect(&self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn harness_with_endpoints(embed: &str, rerank: Option<&str>) -> Harness {
    let mut env = MapEnv::new().set("RHIZOMA_EMBED_BASE_URL", embed);
    if let Some(rerank) = rerank {
        env = env.set("RHIZOMA_RERANK_BASE_URL", rerank);
    }
    Harness::with_env(&env)
}

// --- the semantic arm engages when the provider is reachable -------------------

#[test]
fn the_reachable_provider_produces_semantic_scores_and_no_degraded_reason() {
    let stub = StubProvider::start();
    let harness = harness_with_endpoints(stub.base_url(), Some(stub.base_url()));
    harness.seed("rec-cache", "the cache server restarts after the upgrade");
    let response = harness.call(
        1,
        "smart_search",
        json!({"query": "cache server restart upgrade", "top_k": 5}),
    );
    let payload = harness.payload(&response);
    let hits = payload.as_array().expect("the payload is the ranked array");
    assert!(!hits.is_empty(), "the seeded row still answers: {payload}");
    for hit in hits {
        assert_eq!(
            sorted_keys(hit),
            FROZEN_SEARCH_KEYS,
            "a reachable provider keeps the frozen ten keys, no degraded_reason: {hit}"
        );
    }
    assert!(
        hits.iter()
            .any(|hit| hit["semantic_score"].as_f64().unwrap_or(0.0) > 0.0),
        "the semantic arm must produce a semantic score: {hits:?}"
    );
    // The stub endpoints were actually contacted through the MCP path: the
    // semantic scores above cannot come from anywhere else.
    assert!(
        stub.embed_calls() >= 1,
        "the reachable search must contact the embed endpoint"
    );
    assert!(
        stub.rerank_calls() >= 1,
        "the reachable search must contact the rerank endpoint"
    );
}

// --- the composed capability snapshot is observable on the MCP surface --------

#[test]
fn the_composed_capability_snapshot_reaches_the_search_response() {
    let stub = StubProvider::start();
    let harness = harness_with_endpoints(stub.base_url(), Some(stub.base_url()));
    harness.seed("rec-cache", "the cache server restarts after the upgrade");
    let response = harness.call(
        1,
        "smart_search",
        json!({"query": "cache server restart upgrade", "top_k": 5}),
    );
    let payload = harness.payload(&response);
    let hits = payload.as_array().expect("the payload is the ranked array");
    assert!(!hits.is_empty(), "the seeded row still answers: {payload}");
    for hit in hits {
        // The plan selector decides on the capability snapshot
        // `compose_retrieval_providers` composes: with the semantic capability
        // reported it never takes `R0`, so the row's provider is a semantic
        // strategy, never the keyword floor's `lexical_only`.
        let provider = hit["provider"].as_str().expect("the provider name");
        assert_ne!(
            provider, "lexical_only",
            "the capability snapshot must keep the plan off R0: {hit}"
        );
        // The reranker capability is reported available too (the rerank
        // endpoint is configured), so the rerank window ran and scored.
        assert!(
            hit["rerank_score"].as_f64().unwrap_or(0.0) > 0.0,
            "the rerank capability must engage the rerank window: {hit}"
        );
    }
}

// --- the MCP cache wrapper serves the semantic composition too ----------------

#[test]
fn the_second_identical_search_is_served_from_the_cache_wrapper() {
    let stub = StubProvider::start();
    let harness = harness_with_endpoints(stub.base_url(), Some(stub.base_url()));
    harness.seed("rec-cache", "the cache server restarts after the upgrade");
    let args = json!({"query": "cache server restart upgrade", "top_k": 5});
    let first = harness.call(1, "smart_search", args.clone());
    let after_first = harness.server.cache_stats();
    assert_eq!(
        (after_first.entries, after_first.misses),
        (1, 1),
        "the first search builds the pool once and caches it: {after_first:?}"
    );
    let second = harness.call(2, "smart_search", args);
    let after_second = harness.server.cache_stats();
    assert_eq!(
        (after_second.entries, after_second.hits),
        (1, 1),
        "the identical search is served from the cache wrapper the MCP composition injects under the semantic providers: {after_second:?}"
    );
    assert_eq!(
        harness.payload(&first),
        harness.payload(&second),
        "the cached pool answers byte for byte"
    );
}

// --- the semantic arm degrades with the existing reason when unreachable --------

#[test]
fn the_unreachable_endpoint_degrades_with_the_existing_provider_error() {
    let dead = DeadEndpoint::start();
    let harness = harness_with_endpoints(dead.base_url(), None);
    harness.seed("rec-cache", "the cache server restarts after the upgrade");
    let response = harness.call(
        1,
        "smart_search",
        json!({"query": "cache server restart upgrade", "top_k": 5}),
    );
    let payload = harness.payload(&response);
    let hits = payload.as_array().expect("the payload is the ranked array");
    assert!(
        !hits.is_empty(),
        "the keyword floor still answers the query: {payload}"
    );
    for hit in hits {
        let mut keys = FROZEN_SEARCH_KEYS.to_vec();
        keys.push("degraded_reason");
        keys.sort_unstable();
        assert_eq!(
            sorted_keys(hit),
            keys,
            "the degraded row keeps the frozen keys plus degraded_reason: {hit}"
        );
        assert_eq!(
            hit["degraded_reason"].as_str(),
            Some("provider_error"),
            "the unreachable provider degrades with the existing closed reason: {hit}"
        );
        assert_eq!(
            hit["semantic_score"].as_f64(),
            Some(0.0),
            "no invented semantic signal: {hit}"
        );
        // The capability snapshot is composed from the configuration, not from
        // reachability: the endpoint is configured, so the plan still takes a
        // semantic strategy (never `R0`'s `lexical_only`) and the failed call
        // degrades the row instead of silently dropping the semantic plan.
        assert_ne!(
            hit["provider"].as_str(),
            Some("lexical_only"),
            "the configured capability keeps the plan off R0 even when the call fails: {hit}"
        );
    }
}

// --- settings without an endpoint stay lexical-only ------------------------------

#[test]
fn the_unconfigured_search_stays_lexical_only_with_the_existing_reason() {
    let harness = Harness::plain();
    harness.seed("rec-cache", "the cache server restarts after the upgrade");
    let response = harness.call(
        1,
        "smart_search",
        json!({"query": "cache server restart upgrade", "top_k": 5}),
    );
    let payload = harness.payload(&response);
    let hits = payload.as_array().expect("the payload is the ranked array");
    assert!(!hits.is_empty(), "the keyword floor answers: {payload}");
    for hit in hits {
        let mut keys = FROZEN_SEARCH_KEYS.to_vec();
        keys.push("degraded_reason");
        keys.sort_unstable();
        assert_eq!(
            sorted_keys(hit),
            keys,
            "the lexical-only row keeps the frozen keys plus degraded_reason: {hit}"
        );
        assert_eq!(
            hit["degraded_reason"].as_str(),
            Some("no_semantic_provider"),
            "the unconfigured search keeps the existing closed reason: {hit}"
        );
        assert_eq!(
            hit["semantic_score"].as_f64(),
            Some(0.0),
            "no invented semantic signal: {hit}"
        );
        // Without a composed semantic capability the plan takes `R0`: the row's
        // provider is the keyword floor's closed strategy name.
        assert_eq!(
            hit["provider"].as_str(),
            Some("lexical_only"),
            "the lexical-only plan stays on the keyword floor: {hit}"
        );
    }
}

// --- the sibling tool keeps its frozen shape with a reachable provider -----------

#[test]
fn build_context_keeps_its_frozen_shape_with_a_reachable_provider() {
    let stub = StubProvider::start();
    let harness = harness_with_endpoints(stub.base_url(), Some(stub.base_url()));
    harness.seed("rec-cache", "the cache server restarts after the upgrade");
    let response = harness.call(
        1,
        "build_context",
        json!({"query": "cache server restart upgrade", "max_tokens": 200}),
    );
    let payload = harness.payload(&response);
    assert_eq!(
        sorted_keys(&payload),
        vec![
            "dropped".to_string(),
            "items".to_string(),
            "max_tokens".to_string(),
            "text".to_string(),
            "tokens_used".to_string(),
        ],
        "build_context keeps its five frozen keys: {payload}"
    );
    let items = payload["items"].as_array();
    assert!(
        items.is_some_and(|items| !items.is_empty()),
        "the packed context still carries items: {payload}"
    );
}
