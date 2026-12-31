//! End-to-end expansion over an isolated local store and a recording loopback model.
mod common;

use common::{Sandbox, run, run_env, run_stdin_env};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::time::Duration;

fn seed(s: &Sandbox, id: &str, body: &str, scope: &str) {
    run(
        s,
        &[
            "remember",
            "--store",
            &s.store_str(),
            "--type",
            "semantic",
            "--content",
            body,
            "--id",
            id,
            "--scope",
            scope,
        ],
    )
    .expect_ok();
}

// Stop on channel disconnect even if the CLI never calls the provider.
fn model(
    malformed: bool,
) -> (
    String,
    mpsc::Sender<()>,
    std::thread::JoinHandle<Vec<String>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let mut sent = vec![];
        while let Err(mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(Duration::from_millis(1)) {
            let Ok((mut stream, _)) = listener.accept() else {
                continue;
            };
            // Accepted sockets can inherit nonblocking mode on BSD/macOS.
            // Only accept should poll; wait for the request within the existing deadline.
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut reader = BufReader::new(&stream);
            let mut length = 0;
            for line in reader.by_ref().lines() {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap();
                }
            }
            let mut buf = vec![0; length];
            reader.read_exact(&mut buf).unwrap();
            let body: Value = serde_json::from_slice(&buf).unwrap();
            let inputs = body["input"].as_array().unwrap();
            let mut data = vec![];
            for (index, x) in inputs.iter().enumerate() {
                let text = x.as_str().unwrap();
                sent.push(text.to_string());
                let vector = if text.contains("oranges") {
                    [2, 3] // cosine ~0.555: weak resemblance alone is not enough
                } else {
                    [1, 0]
                };
                if !malformed || index == 0 {
                    data.push(json!({"index":index,"embedding":vector}));
                }
            }
            let response = json!({"data":data}).to_string();
            write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",response.len(),response).unwrap();
        }
        sent
    });
    (url, tx, handle)
}

#[test]
fn expands_only_authorized_scoped_rows_in_single_and_batch_search() {
    let s = Sandbox::new("paraphrase");
    seed(&s, "target", "automobile repair", r#""global""#);
    seed(&s, "noise", "oranges", r#""global""#);
    seed(&s, "hidden", "garage workshop", r#"{"private":"local"}"#);
    let (url, stop, handle) = model(false);
    let env = [
        ("RHIZOMA_EMBED_BASE_URL", url.as_str()),
        ("RHIZOMA_LOCAL_ONLY", "1"),
    ];
    let store = s.store_str();
    let mut args = vec![
        "search",
        "--store",
        &store,
        "--query",
        "fix my car",
        "--scope",
        r#""global""#,
    ];
    let plain = run_env(&s, &args, &env).expect_ok();
    assert_eq!(plain["results"], json!([]));
    args.extend(["--expand", "--validity-at-ms", "1000"]);
    let result = run_env(&s, &args, &env).expect_ok();
    let batch = run_stdin_env(
        &s,
        &["search", "--store", &store, "--batch", "--expand"],
        &env,
        "{\"query\":\"fix my car\",\"scope\":\"global\"}\n",
    )
    .expect_ok();
    drop(stop);
    let sent = handle.join().unwrap();
    assert!(!sent.iter().any(|text| text.contains("garage")));
    assert_eq!(
        sent.iter().filter(|s| s.contains("automobile")).count(),
        1,
        "a repeated expanded search must reuse the authorized document vector"
    );
    for value in [&result, &batch["result"]] {
        assert_eq!(value["results"].as_array().unwrap().len(), 1, "{value}");
        assert_eq!(value["results"][0]["id"], "target");
        assert_eq!(value["explanations"][0]["id"], "target");
        assert_eq!(value["results"][0]["keyword_score"], 0.0);
        assert_eq!(value["results"][0]["semantic_score"], 1.0);
        assert_eq!(value["abstained"], false);
    }
    assert!(result["results"][0]["validity"].is_object());
}

#[test]
fn partial_vectors_cannot_admit_a_semantic_only_hit() {
    let s = Sandbox::new("expand-fallback");
    seed(&s, "literal", "car engine", r#""global""#);
    seed(&s, "target", "automobile repair", r#""global""#);
    let (url, stop, handle) = model(true);
    let result = run_env(
        &s,
        &[
            "search",
            "--store",
            &s.store_str(),
            "--query",
            "fix my car",
            "--expand",
        ],
        &[
            ("RHIZOMA_EMBED_BASE_URL", &url),
            ("RHIZOMA_LOCAL_ONLY", "1"),
        ],
    )
    .expect_ok();
    drop(stop);
    let sent = handle.join().unwrap();
    assert!(sent.iter().any(|x| x.contains("automobile")));
    assert_eq!(result["results"].as_array().unwrap().len(), 1);
    assert_eq!(result["results"][0]["id"], "literal");
    assert_eq!(result["results"][0]["semantic_score"], 0.0);
    assert!(
        result["degraded_reasons"]
            .as_array()
            .unwrap()
            .contains(&json!("provider_error"))
    );
}
