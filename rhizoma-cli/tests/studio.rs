//! Contract tests of `rhiz studio`: the loopback-only bind, the read-only
//! default, the opt-in admin mode and the per-session token that is printed to
//! the local console only.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::Child;
use std::time::Duration;

use common::{Sandbox, run as rhiz_run};
use serde_json::Value;

struct Studio {
    child: Child,
    port: u16,
    startup: Value,
    console: String,
    token: Option<String>,
}

impl Drop for Studio {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start_studio(sandbox: &Sandbox, args: &[&str]) -> Studio {
    let mut child = common::spawn_child(sandbox, args, &[]);
    let stdout = child.stdout.take().expect("stdout pipe");
    let stderr = child.stderr.take().expect("stderr pipe");
    let mut stdout_reader = BufReader::new(stdout);
    let mut line = String::new();
    stdout_reader
        .read_line(&mut line)
        .expect("the studio startup document is printed before serving");
    let startup: Value = serde_json::from_str(line.trim()).unwrap_or_else(|error| {
        panic!("the startup document is one JSON line ({error}): {line:?}")
    });
    let port = startup["port"].as_u64().expect("bound port") as u16;
    let mut stderr_reader = BufReader::new(stderr);
    let mut console = String::new();
    let mut token = None;
    if args.contains(&"--admin") {
        stderr_reader
            .read_line(&mut console)
            .expect("the admin token line is printed to the local console");
        token = console
            .trim()
            .split("session token: ")
            .nth(1)
            .map(str::to_string);
    }
    Studio {
        child,
        port,
        startup,
        console,
        token,
    }
}

fn http(port: u16, request: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to the studio socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    stream
        .write_all(request.as_bytes())
        .expect("write the request");
    stream.flush().expect("flush the request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read the response");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_string())
        .unwrap_or_default();
    (status, body)
}

fn get(port: u16, path: &str) -> (u16, String) {
    http(
        port,
        &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
    )
}

fn post(port: u16, path: &str, token: Option<&str>) -> (u16, String) {
    let token_header = match token {
        Some(token) => format!("X-Rhizoma-Admin-Token: {token}\r\n"),
        None => String::new(),
    };
    http(
        port,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{token_header}\
             Content-Type: application/json\r\nContent-Length: 2\r\n\
             Connection: close\r\n\r\n{{}}"
        ),
    )
}

#[test]
fn studio_binds_loopback_and_prints_its_startup_document() {
    let sandbox = Sandbox::new("studio");
    let store = sandbox.store_str();
    let studio = start_studio(&sandbox, &["studio", "--port", "0", "--db", &store]);
    assert_eq!(studio.startup["command"], "studio");
    assert_eq!(studio.startup["host"], "127.0.0.1");
    assert_eq!(studio.startup["admin"], false);
    assert_eq!(studio.startup["read_only"], true);
    assert_eq!(studio.startup["store"], store);
    assert!(studio.port > 0);
    assert_eq!(
        studio.startup["url"],
        format!("http://127.0.0.1:{}/", studio.port)
    );
    assert!(studio.token.is_none(), "no token without --admin");
    assert!(!studio.console.contains("session token"));

    let (status, body) = get(studio.port, "/api/config");
    assert_eq!(status, 200, "{body}");
    let config: Value = serde_json::from_str(&body).expect("json body");
    assert_eq!(config["admin"]["enabled"], false);

    // Read-only by default: every write method is refused.
    let (status, body) = post(studio.port, "/api/records", None);
    assert_eq!(status, 405, "{body}");
    assert!(body.contains("read-only"), "{body}");
}

#[test]
fn studio_admin_token_is_printed_to_the_local_console_only() {
    let sandbox = Sandbox::new("studio-admin");
    let store = sandbox.store_str();
    let studio = start_studio(
        &sandbox,
        &["studio", "--port", "0", "--db", &store, "--admin"],
    );
    assert_eq!(studio.startup["admin"], true);
    assert_eq!(studio.startup["read_only"], false);
    let token = studio
        .token
        .clone()
        .expect("admin mode prints the session token to the local console");
    assert!(token.len() >= 20, "a random per-session token: {token:?}");
    assert!(
        studio
            .console
            .starts_with("admin mode: ON -- session token: "),
        "the token line rides on the local console: {:?}",
        studio.console
    );
    assert!(
        !studio.startup.to_string().contains(&token),
        "the startup JSON document never carries the token"
    );

    // No GET endpoint re-serves the token.
    for path in [
        "/api/config",
        "/api/system",
        "/api/stats",
        "/api/gaia/status",
    ] {
        let (status, body) = get(studio.port, path);
        assert_eq!(status, 200, "{path}: {body}");
        assert!(
            !body.contains(&token),
            "the token is never served by {path}: {body}"
        );
    }

    // The token gates the allowlisted admin mutation, which reports the Gaia
    // caretaker's explicit unavailability rather than simulating an action.
    let (status, body) = post(studio.port, "/api/admin/gaia/apply", None);
    assert_eq!(status, 403, "{body}");
    let (status, body) = post(studio.port, "/api/admin/gaia/apply", Some(&token));
    assert_eq!(status, 503, "{body}");
    let body: Value = serde_json::from_str(&body).expect("json body");
    assert!(
        body["error"]
            .as_str()
            .is_some_and(|error| error.contains("gaia caretaker is unavailable")),
        "{body}"
    );

    // A non-allowlisted write stays refused even with the token.
    let (status, body) = post(studio.port, "/api/episodes", Some(&token));
    assert_eq!(status, 403, "{body}");
}

#[test]
fn studio_refuses_a_non_loopback_host_before_a_socket_exists() {
    let sandbox = Sandbox::new("studio-host");
    let store = sandbox.store_str();
    let run = rhiz_run(
        &sandbox,
        &["studio", "--port", "0", "--host", "0.0.0.0", "--db", &store],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("loopback only"), "{stderr}");
    let run = rhiz_run(
        &sandbox,
        &[
            "studio",
            "--port",
            "0",
            "--host",
            "evil.example.com",
            "--db",
            &store,
        ],
    );
    let stderr = run.expect_usage();
    assert!(stderr.contains("loopback only"), "{stderr}");
}

#[test]
fn studio_refuses_a_request_without_a_loopback_host_header() {
    let sandbox = Sandbox::new("studio-gate");
    let store = sandbox.store_str();
    let studio = start_studio(&sandbox, &["studio", "--port", "0", "--db", &store]);
    let (status, body) = http(
        studio.port,
        "GET /api/config HTTP/1.1\r\nHost: evil.example.com\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(status, 403, "{body}");
    assert!(body.contains("loopback"), "{body}");
}
