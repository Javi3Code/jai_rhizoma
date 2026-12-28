//! The six frozen MCP tools: their descriptors, the capability switches and
//! the translation of one call into a service-layer call.
//!
//! **Transport only (ADR-003 rule 4).** Every decision lives in
//! `rhizoma-domain` types and service functions: `smart_search` and
//! `build_context` call the service layer of `rhizoma-server`, `schema_derive`
//! calls `rhizoma-context`'s gist derivation, and `prospective_due` /
//! `transactive_who_knows` call the pure memory-OS engines of
//! `rhizoma-memory`. This module only reads arguments, calls and projects the
//! answer onto the frozen result keys.
//!
//! **Frozen surface.** The six tool names, their descriptions and their exact
//! `inputSchema` objects are the audited Python `TOOLS` table verbatim; the
//! table lives here as one JSON document so a freeze test can compare it head
//! for head.
//!
//! **Capability switches.** A tool is published by `tools/list` exactly when
//! the resolved settings snapshot enables it, and a call to a disabled tool is
//! refused with the audited message — one decision for the list and the
//! dispatch, so the two cannot disagree. Switches resolve through the single
//! configuration resolver of `rhizoma-domain` (`RHIZOMA_ENABLE_<TOOL>`, legacy
//! `JAI_CTX_ENABLE_<TOOL>`, then the workspace and global settings files, then
//! enabled). The three read-only curation tools are published like every other
//! tool and are enabled by default.
//!
//! **Result keys.** `smart_search` / `find_related` answer the ranked array of
//! the frozen ten-key contract (`degraded_reason` on top when a row degraded),
//! `build_context` answers the five-key bundle, and the three curation tools
//! answer their documented payloads; a validation problem of a curation tool
//! arrives as a successful result whose payload is `{"error": …}`, exactly the
//! shape the audited transport uses.
//!
//! **Additive provenance (T3).** `smart_search` answers one more text content
//! block after the frozen ranked array: a per-result retrieval provenance
//! document tied to the visible `id` and 1-based `rank` of each returned row,
//! built only from the search's own `HitExplanation` records and the row's
//! closed degraded reason. The frozen first block stays byte for byte; the
//! provenance never exposes unreturned ids, memory content, query text or raw
//! provider/telemetry, and never infers a reason from unavailable evidence.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use rhizoma_context::gist::{
    DEFAULT_MAX_GIST_TOKENS, DEFAULT_MIN_SUPPORT, EpisodeRow, derive_schemas_with,
};
use rhizoma_context::schema_metrics::gist_coverage;
use rhizoma_domain::config::{
    TOOL_ORDER as DOMAIN_TOOL_ORDER, TOOL_SETTINGS_KEYS, tool_switch_env,
};
use rhizoma_domain::{AgentId, MemoryId, RecordQuery, RhizomaSettings, ScopeAction};
use rhizoma_memory::prospective::{
    Intention, IntentionDraft, due_intentions, pending_intentions, trigger_event,
    upcoming_intentions,
};
use rhizoma_memory::transactive::{KnowsRecord, ScopeKind, build_index, who_knows};
use rhizoma_observability::Level;
use rhizoma_retrieval::{HitExplanation, SearchHit, SearchResult};
use rhizoma_server::config::DEFAULT_SEARCH_TOP_K;
use rhizoma_server::service::{FindRelatedRequest, ScopeFilter, parse_candidate_rows};
use rhizoma_storage::{AccessDecision, SharePermission};
use serde_json::{Map, Value, json};

use crate::error::{McpError, McpResult};
use crate::server::McpServer;

/// The six frozen tool names, in declaration order (also the order a client
/// sees in `tools/list`).
pub const TOOL_ORDER: [&str; 6] = DOMAIN_TOOL_ORDER;

/// Default result count of `find_related` (audited default).
pub const DEFAULT_FIND_RELATED_TOP_K: usize = 5;

/// The frozen descriptors of the six published tools, verbatim from the
/// audited `TOOLS` table (declaration order).
const FROZEN_TOOLS_JSON: &str = r##"[{"name":"smart_search","description":"Re-rank memory results by meaning (embeddings, rerank, calibrated fusion). Use it after mem_search on a broad or ambiguous topic, or when mem_search returned too many plausible hits and you need the best few. Its first stage is keyword LIKE over terms of 3+ chars, max 8 terms, no stemming or synonyms: pass 3-8 distinctive terms, not a sentence. Omit keyword_results to let it read Engram's candidate pool read-only, unless that is disabled in settings.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"top_k":{"type":"integer","default":10},"keyword_results":{"type":"array","items":{"type":"object"}},"scope":{"type":"object"}},"required":["query"]}},{"name":"find_related","description":"Find memories semantically related to one observation. With a semantic provider available, give it obs_id and it resolves the observation and its candidate pool from Engram itself; pass content or corpus to supply your own instead. It returns an empty list when it has nothing to compare against — no semantic provider, an unknown observation, no candidates, or a failed Engram read or provider call — so an empty result is not proof that nothing related exists.","inputSchema":{"type":"object","properties":{"obs_id":{"type":"integer"},"content":{"type":"string"},"corpus":{"type":"array","items":{"type":"object"}},"top_k":{"type":"integer","default":5},"scope":{"type":"object"}},"required":["obs_id"]}},{"name":"build_context","description":"Assemble the definitive token-budgeted context for one prompt from ranked memories. It runs the same retrieval as smart_search — embeddings, rerank, calibrated fusion, optional scope filter — and packs the results into a strict max_tokens budget, ordered by relevance, trust and recency, deduplicated by id and content. It returns the bundle text, the included items, the dropped ones and the token counts. Use it when a prompt needs one packed context instead of a ranked list.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"max_tokens":{"type":"integer"},"top_k":{"type":"integer"},"scope":{"type":"object"}},"required":["query","max_tokens"]}},{"name":"prospective_due","description":"Read-only query over prospective intentions, the memory-OS time and event surfaces. Pass intentions as JSON objects in the shipped Intention shape (id, content, trigger_kind 'at' or 'event', due_at for 'at' triggers, event for 'event' triggers, optional status, scope, created_at, completed_at) and now as a timezone-aware ISO-8601 instant: the clock is injected, never read from the system. It returns the ids due at now (inclusive boundary), the ids triggered by event when one is given, and the pending and upcoming sets, in the module's documented total order. Pure and deterministic: no writes, no network, no environment; a validation problem comes back as an error field, never a crash.","inputSchema":{"type":"object","properties":{"intentions":{"type":"array","items":{"type":"object"}},"now":{"type":"string"},"event":{"type":"string"}},"required":["intentions","now"]}},{"name":"transactive_who_knows","description":"Read-only who-knows-what query over memory records the caller already curated. Pass records in the shipped KnowsRecord shape (id, owner, scope_kind 'agent', 'project' or 'user', topics, tags, title, content, optional salience) and a query; it builds the transactive index and ranks owners by the documented evidence — topic exact match, tag exact match, overlapping keyword tokens — with an optional scope_kind narrow and limit. The index is a function of the data, never of the insertion order: pure, deterministic, stdlib-only. It never authorises anything across scopes — authorisation stays the caller's own scope filter.","inputSchema":{"type":"object","properties":{"records":{"type":"array","items":{"type":"object"}},"query":{"type":"string"},"scope_kind":{"type":"string","enum":["agent","project","user"]},"limit":{"type":"integer"}},"required":["records","query"]}},{"name":"schema_derive","description":"Deterministic episode-to-schema gist extraction from the memory-OS schema surface. Pass episodes as JSON objects with id, title, content and optional tags; episodes are grouped by tag slug, groups below min_support (default 2) are skipped, and each surviving group yields one gist record (id, topic, gist, source_ids, tags, token_count, gist_coverage). Pure curation over explicit structured fields — no model, no network, no writes — and the result order is a documented total order, so two runs cannot disagree.","inputSchema":{"type":"object","properties":{"episodes":{"type":"array","items":{"type":"object"}},"min_support":{"type":"integer"},"max_gist_tokens":{"type":"integer"}},"required":["episodes"]}}]"##;

/// The additive isolated multi-agent tools (FASE 7 T3): explicit agent
/// context, storage-layer isolation and structured denial responses. They are
/// published after the six frozen tools and never reorder or rename them.
pub const MULTI_AGENT_TOOL_ORDER: [&str; 3] = [
    "agent_memory_list",
    "agent_memory_read",
    "agent_share_grant",
];

/// The additive multi-agent tool descriptors with their closed input schemas.
const MULTI_AGENT_TOOLS_JSON: &str = r##"[{"name":"agent_memory_list","description":"List the memory records one agent may read under the storage-layer isolation (visibility x explicit share grants). Private records stay invisible to every other agent and to other agents sharing the same workspace until an explicit share grant exists. Read-only: no writes, no network. The agent is supplied by the host as data, never an identity proof.","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"limit":{"type":"integer"}},"required":["agent"]}},{"name":"agent_memory_read","description":"Read one memory record as an explicit agent under the storage-layer isolation. Returns the canonical record with its attributed provenance chain when the agent may read it, and a structured denial response (`scope denied: agent <id> may not read`) when the record exists but the agent holds no read access; an unknown record answers `unknown record: <id>`. Read-only: no writes, no network.","inputSchema":{"type":"object","properties":{"agent":{"type":"string"},"record_id":{"type":"string"}},"required":["agent","record_id"]}},{"name":"agent_share_grant","description":"Issue an explicit share grant (read, write, share or admin) on a record on behalf of an acting agent. The acting agent must hold the Share permission on the record (its scope owner, a share-permitted member, or the holder of a share/admin grant); otherwise the response is a structured denial (`scope denied: agent <id> may not share`). A granted share is attributed on the record provenance chain.","inputSchema":{"type":"object","properties":{"actor":{"type":"string"},"record_id":{"type":"string"},"grantee":{"type":"string"},"permission":{"type":"string","enum":["read","write","share","admin"]}},"required":["actor","record_id","grantee","permission"]}}]"##;

static MULTI_AGENT_TOOLS: LazyLock<Vec<Value>> =
    LazyLock::new(|| serde_json::from_str(MULTI_AGENT_TOOLS_JSON).unwrap_or_else(|_| Vec::new()));

/// The additive multi-agent tool descriptors, in declaration order.
#[must_use]
pub fn multi_agent_descriptors() -> &'static [Value] {
    &MULTI_AGENT_TOOLS
}

/// The descriptors the server publishes: the enabled frozen tools first, then
/// the additive multi-agent tools (always published).
#[must_use]
pub fn published_descriptors(settings: &RhizomaSettings) -> Vec<Value> {
    let mut descriptors = enabled_descriptors(settings);
    descriptors.extend(multi_agent_descriptors().iter().cloned());
    descriptors
}

static FROZEN_TOOLS: LazyLock<Vec<Value>> =
    LazyLock::new(|| serde_json::from_str(FROZEN_TOOLS_JSON).unwrap_or_else(|_| Vec::new()));

/// The frozen descriptors of the six published tools, in declaration order.
#[must_use]
pub fn tool_descriptors() -> &'static [Value] {
    &FROZEN_TOOLS
}

/// Whether `name` is loadable under `settings`: unset means enabled, so only an
/// explicit off removes a tool.
#[must_use]
pub fn tool_enabled(name: &str, settings: &RhizomaSettings) -> bool {
    settings.tool_switches.get(name).copied().unwrap_or(true)
}

/// The tools this configuration publishes, in declaration order.
#[must_use]
pub fn enabled_tool_names(settings: &RhizomaSettings) -> Vec<&'static str> {
    TOOL_ORDER
        .iter()
        .copied()
        .filter(|name| tool_enabled(name, settings))
        .collect()
}

/// The descriptors this configuration publishes, in declaration order.
#[must_use]
pub fn enabled_descriptors(settings: &RhizomaSettings) -> Vec<Value> {
    FROZEN_TOOLS
        .iter()
        .filter(|descriptor| {
            descriptor["name"]
                .as_str()
                .is_none_or(|name| tool_enabled(name, settings))
        })
        .cloned()
        .collect()
}

/// The audited refusal of a tool the configuration switched off: it names both
/// surfaces — the environment variable and the settings key — and says what
/// loads the tool again.
#[must_use]
pub fn disabled_tool_message(name: &str) -> String {
    let variable = tool_switch_env(name);
    let settings_key = TOOL_SETTINGS_KEYS
        .iter()
        .find(|(tool, _)| *tool == name)
        .map_or("", |(_, key)| *key);
    format!(
        "Tool '{name}' is disabled. Set {variable}=true in the environment, or \
\"{settings_key}\": true in the plugin settings file, to load it."
    )
}

/// A structured tool error payload: a successful result carrying exactly one
/// `error` key, the shape the audited transport uses for a validation problem.
fn structured_error(message: impl AsRef<str>) -> Value {
    json!({"error": message.as_ref()})
}

/// The Python type name of a JSON value, used by the audited refusal texts.
fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// The Python-style repr of a JSON value, used by the audited refusal texts.
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, item)| format!("'{key}': {}", py_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The repr of an optional argument, `None` when absent.
fn repr_of(value: Option<&Value>) -> String {
    value.map_or_else(|| "None".to_string(), py_repr)
}

/// An optional non-negative integer argument.
fn optional_usize(
    arguments: &Map<String, Value>,
    key: &str,
    default: usize,
    context: &str,
) -> McpResult<usize> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => match value.as_u64() {
            Some(number) => usize::try_from(number).map_err(|_| {
                McpError::BadArguments(format!(
                    "{context}: {key} must be a non-negative integer, got {}",
                    py_repr(value)
                ))
            }),
            None => Err(McpError::BadArguments(format!(
                "{context}: {key} must be a non-negative integer, got {}",
                py_repr(value)
            ))),
        },
    }
}

/// A required positive integer argument with the audited message prefix.
fn positive_integer(value: Option<&Value>, prefix: &str) -> McpResult<usize> {
    let refuse = || McpError::BadArguments(format!("{prefix}, got {}", repr_of(value)));
    let Some(value) = value else {
        return Err(refuse());
    };
    if let Some(number) = value.as_u64() {
        if number == 0 {
            return Err(refuse());
        }
        return usize::try_from(number).map_err(|_| refuse());
    }
    Err(refuse())
}

/// The frozen ten-key projection of one ranked row, plus `degraded_reason` when
/// the row degraded (the audited contract).
fn hit_json(hit: &SearchHit) -> Value {
    let mut object = Map::new();
    object.insert("id".to_string(), json!(hit.id.as_str()));
    object.insert("title".to_string(), json!(hit.title));
    object.insert("content".to_string(), json!(hit.content));
    object.insert("keyword_score".to_string(), json!(hit.keyword_score));
    object.insert("semantic_score".to_string(), json!(hit.semantic_score));
    object.insert("rerank_score".to_string(), json!(hit.rerank_score));
    object.insert("fusion_score".to_string(), json!(hit.fusion_score));
    object.insert("hybrid_score".to_string(), json!(hit.hybrid_score));
    object.insert("provider".to_string(), json!(hit.provider));
    object.insert(
        "tier".to_string(),
        serde_json::to_value(hit.tier).unwrap_or(Value::Null),
    );
    if let Some(reason) = hit.degraded_reason {
        object.insert("degraded_reason".to_string(), json!(reason.as_str()));
    }
    Value::Object(object)
}

/// The ranked array of one search result.
fn search_payload(result: &SearchResult) -> Value {
    Value::Array(result.results.iter().map(hit_json).collect())
}

/// The concise deterministic reason of one row: the closed signal clauses its
/// actual [`HitExplanation`] records, in fixed order, plus the row's closed
/// degraded reason when the row degraded. Nothing is inferred.
fn retrieval_reason(hit: &SearchHit, explanation: &HitExplanation) -> String {
    let mut clauses: Vec<&'static str> = Vec::new();
    if explanation.keyword > 0.0 {
        clauses.push("keyword match");
    }
    if explanation.semantic > 0.0 {
        clauses.push("semantic similarity");
    }
    if explanation.rerank > 0.0 {
        clauses.push("rerank signal");
    }
    if explanation.graph > 0.0 {
        clauses.push("graph relation");
    }
    if explanation.temporal > 0.0 {
        clauses.push("temporal signal");
    }
    if clauses.is_empty() {
        clauses.push("no per-hit retrieval signal recorded");
    }
    let mut reason = clauses.join("; ");
    if let Some(degraded) = hit.degraded_reason {
        reason.push_str("; degraded: ");
        reason.push_str(degraded.as_str());
    }
    reason
}

/// The additive per-result retrieval provenance of one `smart_search` answer:
/// one entry per returned row, tied to the visible `id` and 1-based `rank`,
/// built only from the search's own [`HitExplanation`] records (verified by
/// rank, id and scores) and the row's closed degraded reason. No extra reads,
/// no unreturned ids, no memory content, no query text and no raw
/// provider/telemetry; a row without a recorded explanation is reported as
/// such, never guessed.
fn search_provenance(result: &SearchResult) -> Value {
    let entries: Vec<Value> = result
        .results
        .iter()
        .enumerate()
        .map(|(position, hit)| {
            let rank = position + 1;
            let id = hit.id.as_str();
            // Retrieval emits each pair together. Caller-supplied ids can repeat,
            // so an id-keyed map would overwrite an earlier hit's explanation.
            let evidence = result.explanations.get(position).filter(|e| {
                e.id == id
                    && e.tier == hit.tier
                    && e.keyword == hit.keyword_score
                    && e.semantic == hit.semantic_score
                    && e.rerank == hit.rerank_score
                    && e.fusion == hit.fusion_score
                    && e.hybrid == hit.hybrid_score
            });
            match evidence {
                Some(explanation) => json!({
                    "id": id,
                    "rank": rank,
                    "reason": retrieval_reason(hit, explanation),
                    "signals": {
                        "keyword": explanation.keyword,
                        "semantic": explanation.semantic,
                        "rerank": explanation.rerank,
                        "graph": explanation.graph,
                        "temporal": explanation.temporal,
                    },
                }),
                None => json!({
                    "id": id,
                    "rank": rank,
                    "reason": "no retrieval evidence recorded for this row",
                }),
            }
        })
        .collect();
    json!({
        "kind": "smart_search_provenance",
        "count": entries.len(),
        "results": entries,
    })
}

/// The ids of a curated intention slice, in order.
fn intention_ids(intentions: &[Intention]) -> Vec<String> {
    intentions
        .iter()
        .map(|intention| intention.id().to_string())
        .collect()
}

impl McpServer {
    /// Dispatches one tool call and returns the tool payload (the text content
    /// the transport wraps, before the guardrail).
    ///
    /// # Errors
    ///
    /// Returns [`McpError::ToolNotFound`] for an unknown name,
    /// [`McpError::DisabledTool`] when the configuration switched the tool off,
    /// and the transport's own refusals for a missing or malformed argument
    /// (a validation problem of the three curation tools travels inside the
    /// payload as a structured `{"error": …}` result instead).
    pub fn handle_tool_call(&self, name: &str, arguments: &Map<String, Value>) -> McpResult<Value> {
        self.handle_tool_call_with_provenance(name, arguments)
            .map(|(payload, _)| payload)
    }

    /// Like [`handle_tool_call`], but `smart_search` also answers its additive
    /// per-result provenance document (the second content block); every other
    /// tool answers `None`.
    pub(crate) fn handle_tool_call_with_provenance(
        &self,
        name: &str,
        arguments: &Map<String, Value>,
    ) -> McpResult<(Value, Option<Value>)> {
        if MULTI_AGENT_TOOL_ORDER.contains(&name) {
            return Ok((self.tool_multi_agent(name, arguments), None));
        }
        if !TOOL_ORDER.contains(&name) {
            return Err(McpError::ToolNotFound(format!("Tool '{name}' not found")));
        }
        if !tool_enabled(name, self.settings()) {
            return Err(McpError::DisabledTool(disabled_tool_message(name)));
        }
        let payload = match name {
            "smart_search" => {
                let (payload, provenance) = self.tool_smart_search(arguments)?;
                return Ok((payload, Some(provenance)));
            }
            "find_related" => self.tool_find_related(arguments)?,
            "build_context" => self.tool_build_context(arguments)?,
            "prospective_due" => run_prospective_due(arguments).unwrap_or_else(structured_error),
            "transactive_who_knows" => {
                run_transactive_who_knows(arguments).unwrap_or_else(structured_error)
            }
            "schema_derive" => run_schema_derive(arguments).unwrap_or_else(structured_error),
            other => return Err(McpError::ToolNotFound(format!("Tool '{other}' not found"))),
        };
        Ok((payload, None))
    }

    /// `smart_search`: the audited retrieval over the service layer with an
    /// optional caller-supplied candidate pool (`keyword_results`) and an
    /// optional candidate scope filter (`scope`). Answers the frozen ranked
    /// array plus the additive per-result provenance document.
    fn tool_smart_search(&self, arguments: &Map<String, Value>) -> McpResult<(Value, Value)> {
        let query = match arguments.get("query") {
            Some(Value::String(text)) if !text.trim().is_empty() => text.clone(),
            _ => return Err(McpError::missing_parameter("query")),
        };
        let pool = parse_candidate_rows(
            "smart_search",
            "keyword_results",
            arguments.get("keyword_results"),
        )?;
        let scope = ScopeFilter::parse(
            "smart_search",
            self.state().local_agent(),
            arguments.get("scope"),
        )?;
        let top_k = optional_usize(arguments, "top_k", DEFAULT_SEARCH_TOP_K, "smart_search")?;
        let result = self
            .state()
            .search_with(&query, top_k, pool.as_deref(), scope.as_ref())?;
        Ok((search_payload(&result), search_provenance(&result)))
    }

    /// `find_related`: the audited semantic neighbourhood over the service
    /// layer's similarity seam, projected onto the frozen
    /// `{id,title,content,similarity}` rows.
    fn tool_find_related(&self, arguments: &Map<String, Value>) -> McpResult<Value> {
        let obs_id = match arguments.get("obs_id") {
            None | Some(Value::Null) => return Err(McpError::missing_parameter("obs_id")),
            Some(value) => value
                .as_i64()
                .or_else(|| value.as_u64().and_then(|raw| i64::try_from(raw).ok()))
                .ok_or_else(|| {
                    McpError::BadArguments(format!(
                        "find_related: obs_id must be an integer, got {}",
                        py_repr(value)
                    ))
                })?,
        };
        let content = match arguments.get("content") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => {
                return Err(McpError::BadArguments(format!(
                    "find_related: content must be a string, got {}",
                    py_type_name(other)
                )));
            }
        };
        let corpus = parse_candidate_rows("find_related", "corpus", arguments.get("corpus"))?;
        let scope = ScopeFilter::parse(
            "find_related",
            self.state().local_agent(),
            arguments.get("scope"),
        )?;
        let top_k = optional_usize(
            arguments,
            "top_k",
            DEFAULT_FIND_RELATED_TOP_K,
            "find_related",
        )?;
        let request = FindRelatedRequest {
            obs_id: obs_id.to_string(),
            content,
            corpus,
            top_k,
            scope,
        };
        let related = self.state().find_related(&request)?;
        if let Some(reason) = related.degraded_reason {
            // The empty reason is recorded read-only; the payload is the
            // audited empty list.
            let mut fields = BTreeMap::new();
            fields.insert("tool".to_string(), "find_related".to_string());
            fields.insert("obs_id".to_string(), obs_id.to_string());
            fields.insert("reason".to_string(), reason.as_str().to_string());
            self.state().observe(
                Level::Info,
                "rhizoma-mcp",
                "find_related returned the empty list",
                fields,
            );
        }
        Ok(related.rows_json())
    }

    /// `build_context`: the token-budgeted bundle of the service layer,
    /// projected onto the five frozen keys.
    fn tool_build_context(&self, arguments: &Map<String, Value>) -> McpResult<Value> {
        let query = match arguments.get("query") {
            Some(Value::String(text)) if !text.trim().is_empty() => text.clone(),
            _ => return Err(McpError::missing_parameter("query")),
        };
        let max_tokens = positive_integer(
            arguments.get("max_tokens"),
            "Parameter max_tokens must be a positive integer",
        )?;
        let top_k = optional_usize(arguments, "top_k", DEFAULT_SEARCH_TOP_K, "build_context")?;
        let value = self.state().build_context(&query, max_tokens, top_k)?;
        let mut out = Map::new();
        for key in ["text", "items", "dropped", "tokens_used", "max_tokens"] {
            out.insert(
                key.to_string(),
                value.get(key).cloned().unwrap_or(Value::Null),
            );
        }
        Ok(Value::Object(out))
    }
}

/// The audited field vocabulary of one intention.
const INTENTION_FIELDS: [&str; 9] = [
    "id",
    "content",
    "trigger_kind",
    "due_at",
    "event",
    "status",
    "scope",
    "created_at",
    "completed_at",
];

/// The audited field vocabulary of one knows-record.
const KNOWS_RECORD_FIELDS: [&str; 8] = [
    "id",
    "owner",
    "scope_kind",
    "topics",
    "tags",
    "title",
    "content",
    "salience",
];

/// One optional string field of a mapping: `None` when absent or null, the
/// value when it is a string, and a refusal otherwise.
fn string_field(object: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(format!("{key} must be a string, got {}", py_repr(other))),
    }
}

/// The sorted unknown fields of one mapping against a closed vocabulary.
fn unknown_fields(object: &Map<String, Value>, allowed: &[&str]) -> Vec<String> {
    object
        .keys()
        .filter(|key| !allowed.contains(&key.as_str()))
        .cloned()
        .collect()
}

fn intention_from_mapping(item: &Value, position: usize) -> Result<Intention, String> {
    let Some(object) = item.as_object() else {
        return Err(format!(
            "prospective_due: intention at position {position} must be an object, got {}",
            py_type_name(item)
        ));
    };
    let unknown = unknown_fields(object, &INTENTION_FIELDS);
    if !unknown.is_empty() {
        return Err(format!(
            "prospective_due: intention at position {position} has unknown field(s): {}",
            unknown.join(", ")
        ));
    }
    let wrap =
        |message: String| format!("prospective_due: intention at position {position}: {message}");
    let mut draft = IntentionDraft {
        id: string_field(object, "id")
            .map_err(&wrap)?
            .unwrap_or_default(),
        content: string_field(object, "content")
            .map_err(&wrap)?
            .unwrap_or_default(),
        ..IntentionDraft::default()
    };
    for (key, slot) in [
        ("trigger_kind", &mut draft.trigger_kind),
        ("due_at", &mut draft.due_at),
        ("event", &mut draft.event),
        ("status", &mut draft.status),
        ("scope", &mut draft.scope),
        ("created_at", &mut draft.created_at),
        ("completed_at", &mut draft.completed_at),
    ] {
        *slot = string_field(object, key).map_err(&wrap)?;
    }
    Intention::from_draft(draft).map_err(|error| wrap(McpError::memory_message(&error)))
}

/// The pure execution path of `prospective_due`: due ids (inclusive boundary),
/// the triggered ids when an event is given, every pending id and the upcoming
/// ids, in the engine's documented total order.
fn run_prospective_due(arguments: &Map<String, Value>) -> Result<Value, String> {
    let intentions = match arguments.get("intentions") {
        None | Some(Value::Null) => {
            return Err("Missing required parameter: intentions".to_string());
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(format!(
                "prospective_due: intentions must be an array, got {}",
                py_type_name(other)
            ));
        }
    };
    let now = match arguments.get("now") {
        None | Some(Value::Null) => return Err("Missing required parameter: now".to_string()),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "now must be a timezone-aware ISO-8601 instant, got {}",
                py_repr(other)
            ));
        }
    };
    let event = match arguments.get("event") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(other) => {
            return Err(format!(
                "prospective_due: event must be a string, got {}",
                py_type_name(other)
            ));
        }
    };

    let mut items = Vec::with_capacity(intentions.len());
    for (position, item) in intentions.iter().enumerate() {
        items.push(intention_from_mapping(item, position)?);
    }

    let due = due_intentions(&items, &now).map_err(|error| McpError::memory_message(&error))?;
    let mut payload = Map::new();
    payload.insert("due".to_string(), json!(intention_ids(&due)));
    if let Some(event) = event {
        let triggered = trigger_event(&items, &event, &now)
            .map_err(|error| McpError::memory_message(&error))?;
        payload.insert("triggered".to_string(), json!(intention_ids(&triggered)));
    }
    let pending = pending_intentions(&items).map_err(|error| McpError::memory_message(&error))?;
    payload.insert("pending".to_string(), json!(intention_ids(&pending)));
    let upcoming =
        upcoming_intentions(&items, &now).map_err(|error| McpError::memory_message(&error))?;
    payload.insert("upcoming".to_string(), json!(intention_ids(&upcoming)));
    Ok(Value::Object(payload))
}

/// One JSON knows-record as a validated [`KnowsRecord`].
fn knows_record_from_mapping(item: &Value, position: usize) -> Result<KnowsRecord, String> {
    let Some(object) = item.as_object() else {
        return Err(format!(
            "transactive_who_knows: record at position {position} must be an object, got {}",
            py_type_name(item)
        ));
    };
    let unknown = unknown_fields(object, &KNOWS_RECORD_FIELDS);
    if !unknown.is_empty() {
        return Err(format!(
            "transactive_who_knows: record at position {position} has unknown field(s): {}",
            unknown.join(", ")
        ));
    }
    let wrap = |message: String| {
        format!("transactive_who_knows: record at position {position}: {message}")
    };
    let text = |key: &str| -> Result<String, String> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(value)) => Ok(value.clone()),
            Some(other) => Err(wrap(format!(
                "KnowsRecord {key} must be a string, got {}",
                py_repr(other)
            ))),
        }
    };
    let id = text("id")?;
    let owner = text("owner")?;
    let scope_kind = match object.get("scope_kind") {
        Some(Value::String(raw)) => {
            ScopeKind::parse(raw).map_err(|error| wrap(McpError::memory_message(&error)))?
        }
        Some(other) => {
            return Err(wrap(format!(
                "KnowsRecord scope_kind must be one of 'agent', 'project', 'user', got {}",
                py_repr(other)
            )));
        }
        None => {
            return Err(wrap(
                "KnowsRecord scope_kind must be one of 'agent', 'project', 'user', got None"
                    .to_string(),
            ));
        }
    };
    let list = |key: &str| -> Result<Vec<String>, String> {
        let Some(value) = object.get(key) else {
            return Ok(Vec::new());
        };
        if value.is_null() {
            return Ok(Vec::new());
        }
        let Some(items) = value.as_array() else {
            return Err(wrap(format!(
                "KnowsRecord {key} must be a tuple of non-empty strings, got {}",
                py_repr(value)
            )));
        };
        let mut out = Vec::with_capacity(items.len());
        for entry in items {
            match entry {
                Value::String(text) => out.push(text.clone()),
                other => {
                    return Err(wrap(format!(
                        "KnowsRecord {key} must be a tuple of non-empty strings, got {}",
                        py_repr(other)
                    )));
                }
            }
        }
        Ok(out)
    };
    let record = KnowsRecord::new(id, owner, scope_kind)
        .map_err(|error| wrap(McpError::memory_message(&error)))?;
    let record = record
        .with_topics(list("topics")?)
        .map_err(|error| wrap(McpError::memory_message(&error)))?;
    let record = record
        .with_tags(list("tags")?)
        .map_err(|error| wrap(McpError::memory_message(&error)))?;
    let record = record.with_text(text("title")?, text("content")?);
    match object.get("salience") {
        None | Some(Value::Null) => Ok(record),
        Some(Value::Bool(flag)) => Err(wrap(format!(
            "KnowsRecord salience must be a finite number or None, got {}",
            if *flag { "True" } else { "False" }
        ))),
        Some(value) => {
            let Some(number) = value.as_f64() else {
                return Err(wrap(format!(
                    "KnowsRecord salience must be a finite number or None, got {}",
                    py_repr(value)
                )));
            };
            record
                .with_salience(number)
                .map_err(|error| wrap(McpError::memory_message(&error)))
        }
    }
}

/// The pure execution path of `transactive_who_knows`: the ranked owners of the
/// documented evidence, with the optional scope narrow and limit.
fn run_transactive_who_knows(arguments: &Map<String, Value>) -> Result<Value, String> {
    let records = match arguments.get("records") {
        None | Some(Value::Null) => {
            return Err("Missing required parameter: records".to_string());
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(format!(
                "transactive_who_knows: records must be an array, got {}",
                py_type_name(other)
            ));
        }
    };
    let query = match arguments.get("query") {
        None | Some(Value::Null) => return Err("Missing required parameter: query".to_string()),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "transactive_who_knows: query must be a string, got {}",
                py_type_name(other)
            ));
        }
    };
    let scope_kind = match arguments.get("scope_kind") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => Some(
            ScopeKind::parse_optional_arg("who_knows", raw)
                .map_err(|error| McpError::memory_message(&error))?,
        ),
        Some(other) => {
            return Err(format!(
                "transactive_who_knows: scope_kind must be a string, got {}",
                py_type_name(other)
            ));
        }
    };
    let limit = match arguments.get("limit") {
        None | Some(Value::Null) => None,
        Some(value) => match value.as_u64() {
            Some(number) if number >= 1 => Some(usize::try_from(number).map_err(|_| {
                format!("who_knows limit must be a positive integer or None, got {number}")
            })?),
            Some(_) | None => {
                return Err(format!(
                    "who_knows limit must be a positive integer or None, got {}",
                    py_repr(value)
                ));
            }
        },
    };

    let mut items = Vec::with_capacity(records.len());
    for (position, item) in records.iter().enumerate() {
        items.push(knows_record_from_mapping(item, position)?);
    }
    let index = build_index(&items).map_err(|error| McpError::memory_message(&error))?;
    let ranked = who_knows(&index, &query, scope_kind, limit)
        .map_err(|error| McpError::memory_message(&error))?;
    let matches: Vec<Value> = ranked
        .iter()
        .map(|(owner, score)| json!({"owner": owner, "score": score}))
        .collect();
    Ok(json!({"count": matches.len(), "matches": matches}))
}

/// One JSON episode as a validated [`EpisodeRow`].
fn episode_from_mapping(item: &Value, position: usize) -> Result<EpisodeRow, String> {
    let Some(object) = item.as_object() else {
        return Err(format!(
            "schema_derive: episode at position {position} must be an object, got {}",
            py_type_name(item)
        ));
    };
    let id = match object.get("id") {
        Some(Value::String(raw)) => MemoryId::new(raw.clone()).map_err(|error| {
            format!("schema_derive: episode at position {position} needs a valid id: {error}")
        })?,
        other => {
            return Err(format!(
                "schema_derive: episode at position {position} needs a non-empty string id, got {}",
                repr_of(other)
            ));
        }
    };
    let title = match object.get("title") {
        Some(Value::String(raw)) => raw.clone(),
        other => {
            return Err(format!(
                "schema_derive: episode at position {position} needs a non-empty string title, \
got {}",
                repr_of(other)
            ));
        }
    };
    let content = match object.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(raw)) => raw.clone(),
        Some(other) => {
            return Err(format!(
                "schema_derive: episode at position {position} needs a string content, got {}",
                py_repr(other)
            ));
        }
    };
    let mut tags = Vec::new();
    match object.get("tags") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for entry in items {
                match entry {
                    Value::String(text) => tags.push(text.clone()),
                    other => {
                        return Err(format!(
                            "schema_derive: episode at position {position} needs string tags, \
got {}",
                            py_repr(other)
                        ));
                    }
                }
            }
        }
        Some(other) => {
            return Err(format!(
                "schema_derive: episode at position {position} needs an array of tags, got {}",
                py_type_name(other)
            ));
        }
    }
    EpisodeRow::new(id, title, content, tags)
        .map_err(|error| format!("schema_derive: episode at position {position}: {error}"))
}

/// An optional positive integer knob of `schema_derive`.
fn optional_positive_integer(
    arguments: &Map<String, Value>,
    key: &str,
) -> Result<Option<usize>, String> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => match value.as_u64() {
            Some(number) if number >= 1 => usize::try_from(number).map(Some).map_err(|_| {
                format!("schema_derive: {key} must be a positive integer, got {number}")
            }),
            Some(number) => Err(format!(
                "schema_derive: {key} must be a positive integer, got {number}"
            )),
            None => Err(format!(
                "schema_derive: {key} must be an integer, got {}",
                py_repr(value)
            )),
        },
    }
}

/// The pure execution path of `schema_derive`: one gist record per surviving
/// tag group with its measured `gist_coverage`.
fn run_schema_derive(arguments: &Map<String, Value>) -> Result<Value, String> {
    let episodes = match arguments.get("episodes") {
        None | Some(Value::Null) => {
            return Err("Missing required parameter: episodes".to_string());
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(format!(
                "schema_derive: episodes must be an array, got {}",
                py_type_name(other)
            ));
        }
    };
    let min_support = optional_positive_integer(arguments, "min_support")?;
    let max_gist_tokens = optional_positive_integer(arguments, "max_gist_tokens")?;

    let mut rows = Vec::with_capacity(episodes.len());
    for (position, item) in episodes.iter().enumerate() {
        rows.push(episode_from_mapping(item, position)?);
    }
    let schemas = derive_schemas_with(
        &rows,
        min_support.unwrap_or(DEFAULT_MIN_SUPPORT),
        max_gist_tokens.unwrap_or(DEFAULT_MAX_GIST_TOKENS),
    )
    .map_err(|error| error.to_string())?;

    let mut records = Vec::with_capacity(schemas.len());
    for schema in &schemas {
        let coverage = gist_coverage(&rows, schema).map_err(|error| error.to_string())?;
        records.push(json!({
            "id": schema.id.as_str(),
            "topic": schema.topic,
            "gist": schema.gist,
            "source_ids": schema.source_ids.iter().map(MemoryId::as_str).collect::<Vec<_>>(),
            "tags": schema.tags,
            "token_count": schema.token_count,
            "gist_coverage": coverage,
        }));
    }
    Ok(json!({"count": records.len(), "schemas": records}))
}

// --- additive isolated multi-agent tools (FASE 7 T3) ---------------------------------

impl McpServer {
    /// One additive multi-agent tool call: every validation problem and every
    /// authorization denial travels as the structured `{"error": …}` result
    /// payload, the same shape the audited curation tools use.
    fn tool_multi_agent(&self, name: &str, arguments: &Map<String, Value>) -> Value {
        let payload = match name {
            "agent_memory_list" => self.run_agent_memory_list(arguments),
            "agent_memory_read" => self.run_agent_memory_read(arguments),
            "agent_share_grant" => self.run_agent_share_grant(arguments),
            other => Err(format!("Tool '{other}' not found")),
        };
        match payload {
            Ok(value) => value,
            Err(message) => structured_error(message),
        }
    }

    fn run_agent_memory_list(&self, arguments: &Map<String, Value>) -> Result<Value, String> {
        let agent = agent_argument(arguments, "agent", "agent_memory_list")?;
        let mut query = RecordQuery::default();
        if let Some(value) = arguments.get("limit") {
            match value.as_u64() {
                Some(limit) if limit >= 1 => {
                    query.limit = Some(
                        usize::try_from(limit)
                            .map_err(|_| "agent_memory_list: limit is out of range".to_string())?,
                    );
                }
                _ => {
                    return Err(format!(
                        "agent_memory_list: limit must be a positive integer, got {}",
                        py_repr(value)
                    ));
                }
            }
        }
        let records = self
            .state()
            .multi_agent()
            .list_records(&agent, &query)
            .map_err(|error| error.to_string())?;
        Ok(json!({
            "agent": agent.as_str(),
            "count": records.len(),
            "records": records,
        }))
    }

    fn run_agent_memory_read(&self, arguments: &Map<String, Value>) -> Result<Value, String> {
        let agent = agent_argument(arguments, "agent", "agent_memory_read")?;
        let record_id = string_argument(arguments, "record_id", "agent_memory_read")?;
        let decision = self
            .state()
            .store()
            .authorize_action(&agent, &record_id, ScopeAction::Read)
            .map_err(|error| error.to_string())?;
        match decision {
            None => Err(format!("unknown record: {record_id}")),
            Some(AccessDecision::Denied { action }) => {
                Err(format!("scope denied: agent {agent} may not {action}"))
            }
            Some(AccessDecision::Allowed) => {
                let record = self
                    .state()
                    .multi_agent()
                    .read_record(&agent, &record_id)
                    .map_err(|error| error.to_string())?
                    .ok_or_else(|| format!("unknown record: {record_id}"))?;
                serde_json::to_value(&record)
                    .map_err(|error| format!("cannot serialize the record: {error}"))
            }
        }
    }

    fn run_agent_share_grant(&self, arguments: &Map<String, Value>) -> Result<Value, String> {
        let actor = agent_argument(arguments, "actor", "agent_share_grant")?;
        let record_id = string_argument(arguments, "record_id", "agent_share_grant")?;
        let grantee = agent_argument(arguments, "grantee", "agent_share_grant")?;
        let raw_permission = string_argument(arguments, "permission", "agent_share_grant")?;
        let permission = SharePermission::parse(&raw_permission).ok_or_else(|| {
            format!(
                "agent_share_grant: permission must be one of read, write, share, admin, got {raw_permission:?}"
            )
        })?;
        let report = self
            .state()
            .multi_agent()
            .grant_share(&actor, &record_id, &grantee, permission)
            .map_err(|error| error.to_string())?;
        Ok(json!({
            "granted": report.granted,
            "share": {
                "record_id": report.share.record_id,
                "grantee": report.share.grantee,
                "permission": report.share.permission,
                "granted_by": report.share.granted_by,
                "granted_at_ms": report.share.granted_at_ms,
            },
            "record": report.record,
        }))
    }
}

/// A required non-empty string argument of one additive tool.
fn string_argument(
    arguments: &Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<String, String> {
    match arguments.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.clone()),
        other => Err(format!(
            "{context}: {key} must be a non-empty string, got {}",
            repr_of(other)
        )),
    }
}

/// A required agent id argument of one additive tool.
fn agent_argument(
    arguments: &Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<AgentId, String> {
    let raw = string_argument(arguments, key, context)?;
    AgentId::new(raw).map_err(|error| format!("{context}: {key} must be a valid agent id: {error}"))
}
