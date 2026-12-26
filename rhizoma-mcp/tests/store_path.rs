//! Store-path resolution tests: a tilde-prefixed `localStorePath` in the
//! settings file resolves to the home-expanded path and the MCP server opens
//! the real store there, returning records instead of an empty list.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use rhizoma_domain::config::{Env, Fs, resolve_settings};
use rhizoma_domain::{
    AgentId, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use rhizoma_mcp::McpServer;
use rhizoma_server::ServerConfig;
use serde_json::{Value, json};
use tempfile::TempDir;

/// A hermetic filesystem with a configurable home directory.
struct HomeFs {
    files: BTreeMap<PathBuf, String>,
    home: Option<PathBuf>,
}

impl HomeFs {
    fn new(home: &Path) -> Self {
        Self {
            files: BTreeMap::new(),
            home: Some(home.to_path_buf()),
        }
    }

    fn file(mut self, path: impl Into<PathBuf>, content: &str) -> Self {
        self.files.insert(path.into(), content.to_string());
        self
    }
}

impl Fs for HomeFs {
    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        self.files.get(path).cloned().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("no file at {}", path.display()),
            )
        })
    }

    fn exists(&self, path: &Path) -> bool {
        self.files.contains_key(path)
    }

    fn home_dir(&self) -> Option<PathBuf> {
        self.home.clone()
    }
}

/// A hermetic process environment (empty — no env vars set).
struct EmptyEnv;

impl Env for EmptyEnv {
    fn get(&self, _key: &str) -> Option<String> {
        None
    }
}

fn episodic_record(id: &str, content: &str) -> MemoryRecord {
    MemoryRecord::new(
        MemoryId::new(id).expect("valid id"),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![AgentId::new("local").expect("valid agent")],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid body"),
        ),
        Scope::Global,
        AgentId::new("local").expect("valid agent"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        Timestamp::from_millis(1_600_000_000_000).expect("valid timestamp"),
    )
    .expect("valid record")
}

fn call_tool(server: &McpServer, id: i64, name: &str, arguments: Value) -> Value {
    let line = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }))
    .expect("serialize");
    let response = server
        .handle_line(&line)
        .expect("a tool call answers");
    serde_json::from_str(&response).expect("JSON response")
}

fn payload(response: &Value) -> Value {
    let text = response["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("no content text in {response}"));
    serde_json::from_str(text).unwrap_or_else(|error| panic!("{error}: {text:?}"))
}

#[test]
fn tilde_local_store_path_opens_the_real_store_and_returns_records() {
    let home = TempDir::new().expect("temp home");
    let home_path = home.path();

    // Create the store directory at the expanded path so Store::open can
    // create the SQLite file there.
    let store_dir = home_path.join(".local/share/rhizoma2");
    std::fs::create_dir_all(&store_dir).expect("create store dir");

    // Resolve settings with a filesystem that has the home set and a global
    // settings file carrying a tilde-prefixed localStorePath.
    let settings_path = home_path.join(".pi/agent/rhizoma.json");
    let fs = HomeFs::new(home_path).file(
        &settings_path,
        r#"{"localStorePath": "~/.local/share/rhizoma2/store.sqlite3"}"#,
    );
    let settings = resolve_settings(&EmptyEnv, &fs, home_path).expect("settings resolve");

    // The resolved path must be the home-expanded absolute path, not the
    // literal `~/...` string.
    let resolved = settings
        .local_store_path
        .as_deref()
        .expect("local_store_path is set");
    assert!(
        !resolved.starts_with('~'),
        "the resolved path must not start with '~': {resolved}"
    );
    assert_eq!(
        Path::new(resolved),
        store_dir.join("store.sqlite3"),
        "the resolved path must be the home-expanded path"
    );

    // Open the MCP server at the resolved path.
    let store_path = PathBuf::from(resolved);
    let server =
        McpServer::open(&ServerConfig::new(store_path), settings).expect("mcp server opens");

    // Seed a record through the service layer.
    let record = episodic_record("rec-tilde", "tilde expansion test record");
    server
        .state()
        .write_record(record)
        .expect("seed write succeeds");

    // Call smart_search and verify it returns the seeded record, not an
    // empty list.
    let response = call_tool(
        &server,
        1,
        "smart_search",
        json!({"query": "tilde expansion", "top_k": 5}),
    );
    let hits = payload(&response);
    let hits = hits.as_array().unwrap_or_else(|| {
        panic!("smart_search must return an array, got: {hits:?}")
    });
    assert!(
        !hits.is_empty(),
        "smart_search must return the seeded record, got: {hits:?}"
    );
    assert_eq!(hits[0]["id"], "rec-tilde");
}

#[test]
fn absolute_local_store_path_still_works_unchanged() {
    let dir = TempDir::new().expect("temp dir");
    let store_path = dir.path().join("store.sqlite3");

    // Resolve settings with an absolute localStorePath.
    let fs = HomeFs::new(dir.path()).file(
        dir.path().join(".rhizoma.json"),
        &format!(
            r#"{{"localStorePath": "{}"}}"#,
            store_path.display()
        ),
    );
    let settings = resolve_settings(&EmptyEnv, &fs, dir.path()).expect("settings resolve");

    let resolved = settings
        .local_store_path
        .as_deref()
        .expect("local_store_path is set");
    assert_eq!(Path::new(resolved), store_path);

    // Open the MCP server and verify it works.
    let server =
        McpServer::open(&ServerConfig::new(store_path), settings).expect("mcp server opens");
    let record = episodic_record("rec-abs", "absolute path test record");
    server
        .state()
        .write_record(record)
        .expect("seed write succeeds");

    let response = call_tool(
        &server,
        1,
        "smart_search",
        json!({"query": "absolute path", "top_k": 5}),
    );
    let hits = payload(&response);
    let hits = hits.as_array().expect("hits array");
    assert!(!hits.is_empty(), "smart_search must return records: {hits:?}");
    assert_eq!(hits[0]["id"], "rec-abs");
}

#[test]
fn env_override_wins_over_tilde_settings_path_in_mcp() {
    let home = TempDir::new().expect("temp home");
    let home_path = home.path();
    let env_store_dir = TempDir::new().expect("temp env store");
    let env_store_path = env_store_dir.path().join("store.sqlite3");

    // The settings file has a tilde path, but the env override points to a
    // different absolute path.
    let fs = HomeFs::new(home_path).file(
        home_path.join(".pi/agent/rhizoma.json"),
        r#"{"localStorePath": "~/.local/share/rhizoma2/store.sqlite3"}"#,
    );
    let env = MapEnv::new().set(
        "RHIZOMA_LOCAL_STORE_PATH",
        &env_store_path.display().to_string(),
    );
    let settings = resolve_settings(&env, &fs, home_path).expect("settings resolve");

    // The env override wins: the resolved path is the env path, not the
    // tilde-expanded settings path.
    let resolved = settings
        .local_store_path
        .as_deref()
        .expect("local_store_path is set");
    assert_eq!(Path::new(resolved), env_store_path);

    // Open the MCP server at the env path and verify it works.
    let server =
        McpServer::open(&ServerConfig::new(env_store_path), settings).expect("mcp server opens");
    let record = episodic_record("rec-env", "env override test record");
    server
        .state()
        .write_record(record)
        .expect("seed write succeeds");

    let response = call_tool(
        &server,
        1,
        "smart_search",
        json!({"query": "env override", "top_k": 5}),
    );
    let hits = payload(&response);
    let hits = hits.as_array().expect("hits array");
    assert!(!hits.is_empty(), "smart_search must return records: {hits:?}");
    assert_eq!(hits[0]["id"], "rec-env");
}

/// A minimal hermetic environment for the env-override test.
#[derive(Debug, Default, Clone)]
struct MapEnv {
    vars: BTreeMap<String, String>,
}

impl MapEnv {
    fn new() -> Self {
        Self::default()
    }

    fn set(mut self, key: &str, value: &str) -> Self {
        self.vars.insert(key.to_string(), value.to_string());
        self
    }
}

impl Env for MapEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.vars.get(key).cloned()
    }
}