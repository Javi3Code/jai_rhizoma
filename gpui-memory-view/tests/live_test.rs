//! Live-loader tests (`live` feature): a stdlib `TcpListener` on
//! 127.0.0.1 serves the seeded fixture bytes — no external network.
//! Asserts the fetch+parse path yields the same model as the fixture
//! path, and that transport/validation failures are honest errors.

#![cfg(feature = "live")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use rhizoma_view::{
    HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT, MAX_BODY_BYTES, MemoryGraphModel, build_agent,
    fetch_view_document, fetch_view_document_with_limits, parse_view_document,
};

const FIXTURE: &str = include_str!("../fixtures/sample-graph.json");

/// Serve `status_line` + `body` once on an ephemeral 127.0.0.1 port and
/// return the URL. The request head is drained so the client is never
/// reset mid-write.
fn serve(status_line: &str, body: &[u8]) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let url = format!("http://{}/api/export/view", listener.local_addr().unwrap());
    let status_line = status_line.to_string();
    let body = body.to_vec();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = [0u8; 1024];
        let mut drained: Vec<u8> = Vec::new();
        loop {
            let n = stream.read(&mut buf).expect("read request");
            if n == 0 {
                break;
            }
            drained.extend_from_slice(&buf[..n]);
            if drained.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let head = format!(
            "{status_line}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).expect("write head");
        stream.write_all(&body).expect("write body");
        stream.flush().ok();
    });
    url
}

/// Fetch + parse of the served fixture yields exactly the model the
/// `--fixture` path builds from the same bytes.
#[test]
fn fetch_and_parse_yield_the_fixture_model() {
    let url = serve("HTTP/1.1 200 OK", FIXTURE.as_bytes());
    let doc = fetch_view_document(&url).expect("fetch succeeds");
    let parsed = parse_view_document(&doc).expect("parse succeeds");
    let direct = MemoryGraphModel::from_json_str(FIXTURE).expect("fixture validates");
    assert_eq!(parsed, direct);
    assert_eq!(parsed.status_counts(), direct.status_counts());
}

/// A non-2xx answer is an honest error naming the status — never a
/// silent fallback to the seed fixture.
#[test]
fn non_2xx_is_an_honest_error() {
    let url = serve("HTTP/1.1 404 Not Found", b"");
    let err = fetch_view_document(&url).expect_err("404 is an error");
    assert!(err.message.contains("404"), "unexpected message: {err}");
}

/// A 200 whose body is not a valid view document is an honest error
/// carrying the model's validation message.
#[test]
fn invalid_json_body_is_an_honest_error() {
    let url = serve("HTTP/1.1 200 OK", b"{ not json");
    let doc = fetch_view_document(&url).expect("fetch succeeds");
    let err = parse_view_document(&doc).expect_err("invalid JSON rejected");
    assert!(
        err.message.contains("invalid memory graph"),
        "unexpected message: {err}"
    );
}

/// The timeout/cap constants are the documented ones and the agent
/// builder applies them (configuration-level pin: a live connect-stall
/// test would need a blackholed address and is environment-dependent,
/// so the connect timeout is pinned here while the read timeout gets the
/// functional stall test below).
#[test]
fn timeout_and_cap_constants_are_the_documented_ones() {
    assert_eq!(HTTP_CONNECT_TIMEOUT, Duration::from_secs(10));
    assert_eq!(HTTP_READ_TIMEOUT, Duration::from_secs(30));
    assert_eq!(MAX_BODY_BYTES, 64 * 1024 * 1024);
    let agent = build_agent();
    let url = serve("HTTP/1.1 200 OK", FIXTURE.as_bytes());
    let response = agent.get(&url).call().expect("built agent fetches");
    assert!(response.status().is_success());
}

/// A server that accepts and then stalls past the read timeout is an
/// honest timeout error — the demo never hangs forever.
#[test]
fn stalling_server_hits_the_read_timeout() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let url = format!("http://{}/api/export/view", listener.local_addr().unwrap());
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        // Accept, stall past the client's read timeout, then answer. The
        // write may fail once the client gives up; that is the point.
        thread::sleep(Duration::from_secs(2));
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
    });
    let err = fetch_view_document_with_limits(
        &url,
        Duration::from_millis(500),
        Duration::from_millis(250),
        MAX_BODY_BYTES,
    )
    .expect_err("stalled server times out");
    assert!(err.message.contains("timeout"), "unexpected message: {err}");
}

/// A body over the cap is an honest error naming the cap; a body at or
/// under the cap loads (the cap is a parameter, so the over-cap path is
/// pinned over the real listener without a 64 MiB payload).
#[test]
fn oversized_body_is_an_honest_error() {
    let big = vec![b'a'; 200];
    let over_url = serve("HTTP/1.1 200 OK", &big);
    let err =
        fetch_view_document_with_limits(&over_url, HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT, 64)
            .expect_err("200-byte body over a 64-byte cap is an error");
    assert!(err.message.contains("64"), "unexpected message: {err}");
    // The same bytes under the cap load fine.
    let under_url = serve("HTTP/1.1 200 OK", &big);
    let doc = fetch_view_document_with_limits(
        &under_url,
        HTTP_CONNECT_TIMEOUT,
        HTTP_READ_TIMEOUT,
        200,
    )
    .expect("a 200-byte body under a 200-byte cap loads");
    assert_eq!(doc.len(), 200);
}