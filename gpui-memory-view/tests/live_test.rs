//! Live-loader tests (`live` feature): a stdlib `TcpListener` on
//! 127.0.0.1 serves the seeded fixture bytes — no external network.
//! Asserts the fetch+parse path yields the same model as the fixture
//! path, and that transport/validation failures are honest errors.

#![cfg(feature = "live")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

use rhizoma_view::{MemoryGraphModel, fetch_view_document, parse_view_document};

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