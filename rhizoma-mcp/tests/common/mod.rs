//! Shared harness for the `rhizoma-mcp` integration tests: a fresh temp
//! canonical store composed into a real [`McpServer`], a hermetic environment
//! and filesystem for the settings chain, and helpers that drive the JSON-RPC
//! framing through the public interface only.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use rhizoma_domain::config::{Env, Fs, resolve_settings};
use rhizoma_domain::{
    AgentId, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, RhizomaSettings, Scope,
    SourceRef, Timestamp,
};
use rhizoma_mcp::McpServer;
use rhizoma_server::ServerConfig;
use serde_json::{Value, json};
use tempfile::TempDir;

pub const AGENT: &str = "local";
pub const CREATED_MS: i64 = 1_600_000_000_000;

/// A hermetic process environment for the settings chain.
#[derive(Debug, Default, Clone)]
pub struct MapEnv {
    vars: BTreeMap<String, String>,
}

impl MapEnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(mut self, key: &str, value: &str) -> Self {
        self.vars.insert(key.to_string(), value.to_string());
        self
    }
}

impl Env for MapEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.vars.get(key).cloned()
    }
}

/// A hermetic filesystem: only the files the test names exist, and there is no
/// home directory (so the global settings chain never reads the host's).
#[derive(Debug, Default, Clone)]
pub struct MemoryFs {
    files: BTreeMap<PathBuf, String>,
}

impl MemoryFs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn file(mut self, path: impl Into<PathBuf>, content: &str) -> Self {
        self.files.insert(path.into(), content.to_string());
        self
    }
}

impl Fs for MemoryFs {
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
        None
    }
}

/// One composed MCP server over a fresh temp store.
pub struct Harness {
    pub dir: TempDir,
    pub server: McpServer,
}

impl Harness {
    /// A server with the typed defaults (every tool enabled, guardrail off).
    pub fn plain() -> Self {
        Self::new(&MapEnv::new(), None)
    }

    /// A server with an explicit environment and no settings file.
    pub fn with_env(env: &MapEnv) -> Self {
        Self::new(env, None)
    }

    /// A server whose workspace carries a `.rhizoma.json` with `content`.
    pub fn with_workspace_file(env: &MapEnv, content: &str) -> Self {
        Self::new(env, Some(content))
    }

    fn new(env: &MapEnv, workspace_file: Option<&str>) -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        let store_path = dir.path().join("store.sqlite3");
        let mut fs = MemoryFs::new();
        if let Some(content) = workspace_file {
            fs = fs.file(dir.path().join(".rhizoma.json"), content);
        }
        let settings = resolve_settings(env, &fs, dir.path()).expect("settings resolve");
        let server =
            McpServer::open(&ServerConfig::new(store_path), settings).expect("mcp server opens");
        Self { dir, server }
    }

    /// Seeds one episodic record through the service layer.
    pub fn seed(&self, id: &str, content: &str) -> MemoryRecord {
        let record = episodic(id, content);
        self.server
            .state()
            .write_record(record)
            .expect("seed write succeeds")
            .record
    }

    /// Handles one raw line and parses the response, when one is due.
    pub fn raw(&self, line: &str) -> Option<Value> {
        self.server
            .handle_line(line)
            .map(|out| serde_json::from_str(&out).expect("the response is JSON"))
    }

    /// Sends one JSON request object and parses the response.
    pub fn request(&self, payload: Value) -> Option<Value> {
        self.raw(&payload.to_string())
    }

    /// Sends `initialize` and asserts the handshake answered.
    pub fn initialize(&self) {
        let response = self
            .request(json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}))
            .expect("initialize answers");
        assert_eq!(response["jsonrpc"], "2.0");
    }

    /// Calls a tool and returns the whole JSON-RPC response.
    pub fn call(&self, id: i64, name: &str, arguments: Value) -> Value {
        self.request(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
        .expect("a tool call answers")
    }

    /// The parsed JSON payload of a successful tool result's text content.
    pub fn payload(&self, response: &Value) -> Value {
        let text = response["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("no content text in {response}"));
        serde_json::from_str(text).unwrap_or_else(|error| panic!("{error}: {text:?}"))
    }

    /// The structured `error` field of a tool result payload.
    pub fn structured_error(&self, response: &Value) -> String {
        let payload = self.payload(response);
        assert_eq!(
            payload
                .as_object()
                .map(|map| map.keys().cloned().collect::<Vec<_>>()),
            Some(vec!["error".to_string()]),
            "a structured error carries exactly one `error` key: {payload}"
        );
        payload["error"]
            .as_str()
            .map(str::to_string)
            .expect("the error field is a string")
    }

    /// The JSON-RPC error code and message of a refused request.
    pub fn rpc_error(&self, response: &Value) -> (i64, String) {
        let code = response["error"]["code"]
            .as_i64()
            .unwrap_or_else(|| panic!("no error code in {response}"));
        let message = response["error"]["message"]
            .as_str()
            .unwrap_or_else(|| panic!("no error message in {response}"))
            .to_string();
        (code, message)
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

/// A valid episodic record owned by the local agent in a global scope.
pub fn episodic(id_raw: &str, content: &str) -> MemoryRecord {
    MemoryRecord::new(
        mem_id(id_raw),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![agent(AGENT)],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        Scope::Global,
        agent(AGENT),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        ts(CREATED_MS),
    )
    .expect("valid record")
}

/// The default settings snapshot the harness resolves, for tests that tweak it.
pub fn default_settings() -> RhizomaSettings {
    RhizomaSettings::default()
}
