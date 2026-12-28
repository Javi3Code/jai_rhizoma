//! The stdio JSON-RPC 2.0 server: composition, framing and dispatch.
//!
//! One line in, at most one line out. The server composes the canonical store
//! once with the bounded candidate-pool cache under the retrieval providers
//! (no listener, no daemon; the semantic providers, when the resolved settings
//! configure a loopback endpoint, are the only outbound calls), and every
//! request is a translation into a service-layer or pure-engine call
//! (ADR-003 rule 4).
//!
//! **Stdout hygiene.** Only JSON-RPC response documents are written to stdout;
//! diagnostics are recorded through the redacting observer handle and a
//! composition failure is reported on stderr by the binary, never mixed into
//! the protocol stream.

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use rhizoma_domain::{Clock, RhizomaSettings, SystemClock};
use rhizoma_observability::{NoopSink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::RecordProvider;
use rhizoma_server::{
    AppParts, AppState, ServerConfig, StoreRecordProvider, compose_retrieval_providers,
};
use rhizoma_storage::{Store, StoreConfig};
use serde_json::{Map, Value};

use crate::cache::{CacheStats, CachedRecordProvider, CandidateCache};
use crate::error::{INVALID_PARAMS, INVALID_REQUEST, McpError, McpResult};
use crate::guardrail::{GuardMode, guard_result};
use crate::protocol::{
    LineOutcome, MAX_LINE_BYTES, error_response, initialize_result, ok_response, read_bounded_line,
    serialize,
};
use crate::tools::published_descriptors;

/// The parity value reported for a `tools/call` whose `params` carry no `name`:
/// the audited server answers `Tool 'None' not found`.
const MISSING_TOOL_NAME: &str = "None";

/// One MCP server process: the composed service state, the resolved settings
/// snapshot and the process-level candidate-pool cache.
pub struct McpServer {
    pub(crate) state: Arc<AppState>,
    pub(crate) settings: RhizomaSettings,
    pub(crate) cache: CandidateCache,
}

impl McpServer {
    /// Composes the MCP process over the canonical store named by `config`.
    ///
    /// The composition mirrors the server's own defaults (system clock when
    /// none is injected, the store path as the resolved local-store path, no-op
    /// observer sink) and injects the bounded candidate-pool cache under the
    /// retrieval providers. The providers themselves are composed through the
    /// canonical seam ([`compose_retrieval_providers`]) over the resolved
    /// settings, exactly as the server's own open path does: a configured
    /// embed endpoint engages the semantic providers (subject to the
    /// construction-boundary local-only guard, which degrades to the keyword
    /// floor), and an unconfigured one keeps the audited keyword floor. Only
    /// the record provider is swapped for the cached one, so the MCP
    /// candidate-pool cache sits under whichever provider set the settings
    /// configured.
    ///
    /// # Errors
    ///
    /// Returns [`McpError::Configuration`] when the observer configuration is
    /// refused and [`McpError::Server`] when the store cannot be opened.
    pub fn open(config: &ServerConfig, settings: RhizomaSettings) -> McpResult<Self> {
        let store = Arc::new(
            Store::open(&config.store_path, StoreConfig::default())
                .map_err(rhizoma_server::ServerError::from)?,
        );
        let mut resolved = settings;
        if resolved.local_store_path.is_none() {
            resolved.local_store_path = Some(config.store_path.display().to_string());
        }
        let clock: Arc<dyn Clock> = config
            .clock
            .clone()
            .unwrap_or_else(|| Arc::new(SystemClock));
        let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), NoopSink)
            .map_err(|error| McpError::Configuration(error.to_string()))?;
        let cache = CandidateCache::new();
        let records: Arc<dyn RecordProvider> = Arc::new(CachedRecordProvider::new(
            Arc::clone(&store),
            Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
            cache.clone(),
        ));
        let mut providers = compose_retrieval_providers(Arc::clone(&store), &resolved);
        providers.records = records;
        let state = AppState::compose(AppParts {
            store,
            settings: resolved.clone(),
            clock,
            observer,
            providers,
            local_agent: config.local_agent.clone(),
            backups_dir: config.resolved_backups_dir(),
        });
        Ok(Self {
            state,
            settings: resolved,
            cache,
        })
    }

    /// The composed service state.
    #[must_use]
    pub fn state(&self) -> &Arc<AppState> {
        &self.state
    }

    /// The resolved settings snapshot this process serves.
    #[must_use]
    pub fn settings(&self) -> &RhizomaSettings {
        &self.settings
    }

    /// The counters of the process-level candidate-pool cache.
    #[must_use]
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Handles one request line, returning the response line when one is due.
    ///
    /// A blank line, a notification and an unknown notification answer `None`
    /// (nothing is written); every other input answers exactly one JSON-RPC
    /// document — a result or an error.
    #[must_use]
    pub fn handle_line(&self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let request: Value = match serde_json::from_str(trimmed) {
            Ok(value) => value,
            Err(_) => {
                return Some(serialize(&error_response(
                    Value::Null,
                    crate::error::PARSE_ERROR,
                    "Parse error",
                )));
            }
        };
        let Some(object) = request.as_object() else {
            return Some(serialize(&error_response(
                Value::Null,
                INVALID_REQUEST,
                "invalid request: a JSON-RPC request must be an object",
            )));
        };
        let id = object.get("id").cloned();
        let Some(method) = object.get("method").and_then(Value::as_str) else {
            return id.map(|_| {
                serialize(&error_response(
                    Value::Null,
                    INVALID_REQUEST,
                    "invalid request: a request must carry a string method",
                ))
            });
        };
        let params = match object.get("params") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return id.map(|id| {
                    serialize(&error_response(
                        id,
                        INVALID_PARAMS,
                        "invalid params: params must be an object",
                    ))
                });
            }
        };
        if method.starts_with("notifications/") {
            return None;
        }
        let Some(id) = id else {
            // An unknown notification requires no response.
            return None;
        };
        let response = match self.dispatch(method, &params) {
            Ok(result) => ok_response(id, result),
            Err(error) => error_response(id, error.code(), &error.to_string()),
        };
        Some(serialize(&response))
    }

    /// Runs the stdio loop until the input ends, writing one response line per
    /// answered request.
    ///
    /// # Errors
    ///
    /// Returns the reader's or writer's I/O error.
    pub fn serve<R: BufRead, W: Write>(&self, mut input: R, out: &mut W) -> io::Result<()> {
        loop {
            match read_bounded_line(&mut input, MAX_LINE_BYTES)? {
                LineOutcome::Eof => return Ok(()),
                LineOutcome::TooLong => {
                    let response = error_response(
                        Value::Null,
                        INVALID_REQUEST,
                        &format!(
                            "invalid request: the line exceeds the {MAX_LINE_BYTES}-byte bound"
                        ),
                    );
                    writeln!(out, "{}", serialize(&response))?;
                    out.flush()?;
                }
                LineOutcome::Line(line) => {
                    if let Some(response) = self.handle_line(&line) {
                        writeln!(out, "{response}")?;
                        out.flush()?;
                    }
                }
            }
        }
    }

    /// Dispatches one method to its result document.
    fn dispatch(&self, method: &str, params: &Map<String, Value>) -> McpResult<Value> {
        match method {
            "initialize" => {
                let requested = params.get("protocolVersion").and_then(Value::as_str);
                Ok(initialize_result(requested))
            }
            "tools/list" => Ok(serde_json::json!({
                "tools": published_descriptors(&self.settings),
            })),
            "tools/call" => self.dispatch_tool_call(params),
            other => Err(McpError::MethodNotFound {
                method: other.to_string(),
            }),
        }
    }

    /// Dispatches one `tools/call`: the payload wrapped into the MCP text
    /// content, guarded when the output guardrail capability is on.
    fn dispatch_tool_call(&self, params: &Map<String, Value>) -> McpResult<Value> {
        let name = match params.get("name") {
            Some(Value::String(name)) => name.clone(),
            _ => MISSING_TOOL_NAME.to_string(),
        };
        let arguments = match params.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return Err(McpError::InvalidParams(
                    "invalid params: arguments must be an object".to_string(),
                ));
            }
        };
        let (payload, provenance) = self.handle_tool_call_with_provenance(&name, &arguments)?;
        Ok(self.tool_result(payload, provenance))
    }

    /// Keep the original payload and its guard paths intact. Scan the second
    /// block independently: identifiers can originate in caller-supplied rows.
    fn tool_result(&self, payload: Value, provenance: Option<Value>) -> Value {
        let block = |value: &Value| serde_json::json!({"type": "text", "text": serialize(value)});
        if !self.settings.output_guardrail {
            let mut content = vec![block(&payload)];
            content.extend(provenance.as_ref().map(block));
            return serde_json::json!({"content": content});
        }
        let mut guarded = guard_result(&payload, GuardMode::Wrap);
        let mut content = vec![block(&guarded.value)];
        if let Some(document) = provenance {
            let extra = guard_result(&document, GuardMode::Wrap);
            content.push(block(&extra.value));
            for mut flag in extra.metadata.flags {
                flag.field.insert_str(0, "provenance.");
                guarded.metadata.flags.push(flag);
            }
        }
        serde_json::json!({"content": content, "guardrail": guarded.metadata})
    }
}
