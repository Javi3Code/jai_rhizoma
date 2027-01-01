//! Application service layer: every HTTP route is a translation into one of
//! these calls, and every decision (validation, scoping, budgets, frozen
//! contracts) lives here or in the composed crates — never in the transport.

use std::collections::BTreeMap;
use std::fs;

use rhizoma_domain::{AgentId, MemoryId, MemoryRecord, RecordQuery, Scope};
use rhizoma_observability::REDACTED;
use rhizoma_retrieval::{AdaptiveFilterConfig, Candidate, SearchRequest, SearchResult};
use serde_json::{Value, json};

use crate::config::{MAX_CONTEXT_MAX_TOKENS, MAX_SEARCH_TOP_K, ServerFacts};
use crate::error::ServerError;
pub use crate::state::RelatedDegradedReason;
use crate::state::{
    AppState, NeighbourCandidate, RowPoolProvider, candidate_from_record, display_title,
    is_active_record, is_searchable,
};

/// Outcome of one memory write through the service layer.
pub struct RecordWrite {
    /// The stored version (with its attributed provenance).
    pub record: MemoryRecord,
    /// Whether the write created a brand-new record.
    pub created: bool,
}

impl AppState {
    /// Writes a record as the local agent (create or append a version).
    pub fn write_record(&self, record: MemoryRecord) -> Result<RecordWrite, ServerError> {
        record.validate()?;
        let created = self.store().get(&record.id, None)?.is_none();
        let record = self
            .engine()
            .write(self.local_agent(), record)
            .map_err(ServerError::from_memory)?;
        Ok(RecordWrite { record, created })
    }

    /// Reads one record by id, enforcing the local agent's read scope.
    pub fn get_record(&self, id_raw: &str) -> Result<MemoryRecord, ServerError> {
        let id = MemoryId::new(id_raw)
            .map_err(|error| ServerError::BadRequest(format!("invalid memory id: {error}")))?;
        let record = self
            .engine()
            .get(self.local_agent(), &id)
            .map_err(ServerError::from_memory)?;
        record.ok_or_else(|| ServerError::NotFound(format!("unknown record: {id_raw}")))
    }

    /// Runs the adaptive retrieval engine over the injected providers.
    pub fn search(&self, query: &str, top_k: usize) -> Result<SearchResult, ServerError> {
        self.search_with(query, top_k, None, None)
    }

    /// Opt in to semantic expansion. Authorize the snapshot and apply the
    /// requested scope before ranking, even when no embedder is available.
    /// Only lexical plans can safely prefilter by content overlap.
    pub fn search_expanded(
        &self,
        query: &str,
        top_k: usize,
        scope: Option<&Scope>,
    ) -> Result<SearchResult, ServerError> {
        let request = self.search_request(query, top_k, true)?;
        Ok(self
            .retriever()
            .search_expanded_with_filter(&request, |filter, accept| {
                let visit = |row| accept(candidate_from_record(&row));
                match filter {
                    Some(text) => self.store().visit_lexical_search_records(
                        self.local_agent(),
                        scope,
                        text,
                        visit,
                    ),
                    None => self
                        .store()
                        .visit_search_records(self.local_agent(), scope, visit),
                }
            })?)
    }

    /// Runs the adaptive retrieval engine over an optional caller-supplied
    /// candidate pool (`keyword_results`) and an optional candidate scope
    /// filter. An absent or empty pool and an absent or empty filter keep the
    /// canonical-store path byte for byte; a supplied pool is used instead of
    /// the full store pool and is validated by the service layer.
    ///
    /// When the host configuration approved the usage ledger
    /// (usage-telemetry T3b), the request carries one usage emission handle:
    /// the search appends one best-effort usage record (query digest only)
    /// and every ledger refusal is swallowed. With the ledger off the request
    /// stays untouched.
    pub fn search_with(
        &self,
        query: &str,
        top_k: usize,
        pool: Option<&[CandidateRow]>,
        scope: Option<&ScopeFilter>,
    ) -> Result<SearchResult, ServerError> {
        self.search_inner(query, top_k, pool, scope, true)
    }

    /// The retrieval behind one context request (usage-telemetry T3b): the
    /// context paths record the assembled packet instead, so a context
    /// request lands exactly one usage record (kind `context`) and the inner
    /// search stays unrecorded.
    pub fn search_for_context(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<SearchResult, ServerError> {
        self.search_inner(query, top_k, None, None, false)
    }

    fn search_request(
        &self,
        query: &str,
        top_k: usize,
        record: bool,
    ) -> Result<SearchRequest, ServerError> {
        if query.trim().is_empty() {
            return Err(ServerError::BadRequest("missing query".to_string()));
        }
        if top_k == 0 || top_k > MAX_SEARCH_TOP_K {
            return Err(ServerError::BadRequest(format!(
                "top_k must be within 1..{MAX_SEARCH_TOP_K}, got {top_k}"
            )));
        }
        let mut request = SearchRequest::new(query).with_top_k(top_k);
        // The adaptive filtering opt-in (`RHIZOMA_ADAPTIVE_FILTER`, settings
        // `adaptiveFilter`, M3): when on, the query-adaptive threshold stage
        // runs behind every search the service composes (plain, expanded and
        // the context path); with the knob absent/off the request stays
        // untouched and every default output is byte-identical.
        if self.settings().adaptive_filter {
            request = request.with_adaptive_filter(AdaptiveFilterConfig::default());
        }
        if record {
            if let Some(usage) = self.usage_emission() {
                request = request.with_usage(usage);
            }
        }
        Ok(request)
    }

    fn search_inner(
        &self,
        query: &str,
        top_k: usize,
        pool: Option<&[CandidateRow]>,
        scope: Option<&ScopeFilter>,
        record: bool,
    ) -> Result<SearchResult, ServerError> {
        let request = self.search_request(query, top_k, record)?;
        let pool = pool.filter(|rows| !rows.is_empty());
        if pool.is_none() && scope.is_none() {
            return Ok(self.retriever().search(&request));
        }
        let candidates: Vec<Candidate> = match pool {
            Some(rows) => {
                let mut kept = Vec::with_capacity(rows.len());
                for row in rows {
                    let canonical = self.store().get(&row.id, None)?;
                    if canonical
                        .as_ref()
                        .is_some_and(|record| !is_searchable(record))
                    {
                        // Caller-supplied candidates cannot resurrect hidden rows.
                        continue;
                    }
                    if let Some(filter) = scope {
                        let Some(record) = canonical else {
                            // A row whose canonical scope cannot be verified never
                            // widens past the filter: it is excluded.
                            continue;
                        };
                        if !filter.matches(&record.scope) {
                            continue;
                        }
                    }
                    kept.push(
                        Candidate::new(
                            row.id.clone(),
                            row.content.clone(),
                            rhizoma_domain::MemoryKind::Episodic,
                        )
                        .with_title(row.title.clone()),
                    );
                }
                kept
            }
            None => {
                let filter = scope.expect("scope filter present when no pool is supplied");
                let records = self.store().list(&RecordQuery {
                    agent: Some(self.local_agent().clone()),
                    ..RecordQuery::default()
                })?;
                records
                    .iter()
                    .filter(|record| is_searchable(record) && filter.matches(&record.scope))
                    .map(candidate_from_record)
                    .collect()
            }
        };
        let provider = RowPoolProvider::new(candidates);
        Ok(self.retriever_with(&provider).search(&request))
    }

    /// Searches and assembles the token-budgeted context packet through the
    /// composed context assembler.
    pub fn build_context(
        &self,
        query: &str,
        max_tokens: usize,
        top_k: usize,
    ) -> Result<Value, ServerError> {
        if max_tokens > MAX_CONTEXT_MAX_TOKENS {
            return Err(ServerError::BadRequest(format!(
                "max_tokens must be within 0..{MAX_CONTEXT_MAX_TOKENS}, got {max_tokens}"
            )));
        }
        let search = self.search_for_context(query, top_k)?;
        let usage = self.usage_emission();
        let bundle =
            self.context()
                .from_hits_with_usage(&search.results, max_tokens, usage.as_ref());
        let items = self.bundle_items_json(&bundle)?;
        let dropped = serde_json::to_value(&bundle.dropped)
            .map_err(|error| ServerError::Internal(error.to_string()))?;
        Ok(json!({
            "query": query,
            "path": "retrieval",
            "disclosure": "context assembled by the retrieval engine over the injected providers and packed by the context assembler under the requested token budget; hybrid_score is the only ordering key and the default keyword floor uses no provider and no network",
            "semantic_provider": self.has_semantic_provider(),
            "text": bundle.text,
            "items": items,
            "dropped": dropped,
            "tokens_used": bundle.tokens_used,
            "max_tokens": bundle.max_tokens,
            "truncated": bundle.truncated,
            "plan_id": search.plan_trace.plan_id.to_string(),
            "degraded_reason": serde_json::to_value(search.degraded_reason)
                .map_err(|error| ServerError::Internal(error.to_string()))?,
            "degraded_reasons": serde_json::to_value(&search.degraded_reasons)
                .map_err(|error| ServerError::Internal(error.to_string()))?,
        }))
    }

    /// The on-disk shape of the canonical store as data (the Studio stats
    /// readout), plus the local-only observability disclosure.
    pub fn stats(&self) -> Result<Value, ServerError> {
        let records: Vec<MemoryRecord> = self
            .store()
            .list(&RecordQuery::default())
            .map_err(ServerError::from)?
            .into_iter()
            .filter(is_active_record)
            .collect();
        let mut kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut statuses: BTreeMap<&'static str, usize> = BTreeMap::new();
        for record in &records {
            *kinds.entry(record.kind.as_str()).or_default() += 1;
            *statuses.entry(record.status.as_str()).or_default() += 1;
        }
        let path = self.store().path();
        let size_bytes = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
        Ok(json!({
            "path": path.display().to_string(),
            "present": path.is_file(),
            "schema_version": self.store().schema_version(),
            "size_bytes": size_bytes,
            "journal_mode": "wal",
            "foreign_keys": 1,
            "rows": records.len(),
            "vector_rows": 0,
            "vector_note": "the canonical store holds no embedding vectors; vector_rows is 0 and no semantic provider is configured by default",
            "content_fingerprint": self.store().content_fingerprint().value(),
            "kinds": kinds,
            "status": statuses,
            "observability": {
                "local_only": self.observer().is_local_only(),
                "export_enabled": self.observer().export_enabled(),
            },
        }))
    }

    /// The configuration readout: the resolved settings snapshot plus the
    /// admin disclosure. Credentials and environment variables never appear.
    pub fn config_report(&self, facts: &ServerFacts) -> Value {
        let settings = self.settings();
        json!({
            "settings": {
                "local_only": settings.local_only,
                "local_store_path": settings.local_store_path,
                "embed_base_url": settings.embed_base_url.as_deref().map(redact_url),
                "rerank_base_url": settings.rerank_base_url.as_deref().map(redact_url),
                "embed_model": settings.embed_model,
                "rerank_model": settings.rerank_model,
                "keyword_index": settings.keyword_index,
                "engram_bound": settings.engram_bound,
                "ann": settings.ann,
                "output_guardrail": settings.output_guardrail,
                "model_placement": settings.model_placement,
                "mode": settings.mode,
                "tool_switches": settings.tool_switches,
            },
            "admin": facts.admin,
            "server": server_facts_json(facts),
            "credentials": "credentials are never printed: keys are read from the environment only and no environment variable is included in this report",
        })
    }

    /// The System readout: store shape, table support, backups, recovery and
    /// static server facts (audited `StudioData.system`), plus the admin
    /// disclosure without the token.
    pub fn system_report(&self, facts: &ServerFacts) -> Result<Value, ServerError> {
        let stats = self.stats()?;
        let backups = self.backups()?;
        let bundles = backups
            .get("bundles")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        Ok(json!({
            "store": stats,
            "tables": {
                "available": false,
                "names": [],
                "reason": "the canonical store does not expose a table listing",
            },
            "backups": backups,
            "recovery": {
                "bundles": bundles,
                "known_kinds": [],
                "note": "studio lists backup bundles only; it never creates, inspects or restores them -- restoration goes through the dedicated restore surface.",
            },
            "server": server_facts_json(facts),
            "admin": facts.admin,
            "observability": {
                "local_only": self.observer().is_local_only(),
                "export_enabled": self.observer().export_enabled(),
                "route": "/api/doctor",
                "metrics_route": "/api/metrics",
            },
            "export": {
                "route": "/api/export/view",
                "alias": "/v1/export/view",
                "schema": crate::studio::VIEW_SCHEMA_ID,
                "legacy_schema_accepted": crate::studio::LEGACY_VIEW_SCHEMA_ID,
                "note": crate::studio::EXPORT_COMPAT_NOTE,
            },
        }))
    }

    /// Serializes the bundle items with the token share the packing charged.
    pub(crate) fn bundle_items_json(
        &self,
        bundle: &rhizoma_context::ContextBundle,
    ) -> Result<Vec<Value>, ServerError> {
        let mut items = Vec::with_capacity(bundle.items.len());
        for item in &bundle.items {
            let mut value = serde_json::to_value(item)
                .map_err(|error| ServerError::Internal(error.to_string()))?;
            if let Value::Object(map) = &mut value {
                map.insert(
                    "tokens".to_string(),
                    Value::from(self.context().item_share(item) as u64),
                );
            }
            items.push(value);
        }
        Ok(items)
    }
}

/// One caller-supplied candidate row (`{id,title,content}`), shared by the
/// `smart_search` `keyword_results` pool and the `find_related` `corpus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateRow {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Display title (empty when the caller supplied none).
    pub title: String,
    /// Canonical text content.
    pub content: String,
}

/// The validated candidate scope filter of `smart_search` / `find_related`.
///
/// The filter names the acting agent identity and/or a canonical domain
/// [`Scope`]: a record passes only when the agent may read its stored scope and
/// the scope equals the requested one. A filter naming another agent or a scope
/// the acting agent cannot read is refused (`scope denied`), never widened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeFilter {
    agent: AgentId,
    scope: Option<Scope>,
}

impl ScopeFilter {
    /// Parses and validates one `scope` argument against the acting agent.
    ///
    /// Absent, null and the empty object mean "no filter" (`Ok(None)`). An
    /// unknown field, a bad `agent` or a non-canonical `scope` is refused as
    /// `BadRequest`; a scope the acting agent cannot read, or another agent's
    /// identity, is refused as `Forbidden` (`scope denied`).
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::BadRequest`] for an invalid filter and
    /// [`ServerError::Forbidden`] for a scope denial.
    pub fn parse(
        tool: &str,
        local_agent: &AgentId,
        value: Option<&Value>,
    ) -> Result<Option<Self>, ServerError> {
        let Some(value) = value else {
            return Ok(None);
        };
        if value.is_null() {
            return Ok(None);
        }
        let Some(object) = value.as_object() else {
            return Err(ServerError::BadRequest(format!(
                "{tool}: scope must be an object, got {}",
                json_type_name(value)
            )));
        };
        if object.is_empty() {
            return Ok(None);
        }
        for key in object.keys() {
            if key != "agent" && key != "scope" {
                return Err(ServerError::BadRequest(format!(
                    "{tool}: scope has unknown field '{key}'; allowed: agent, scope"
                )));
            }
        }
        let mut agent = local_agent.clone();
        if let Some(raw) = object.get("agent") {
            let Some(text) = raw.as_str() else {
                return Err(ServerError::BadRequest(format!(
                    "{tool}: scope agent must be a string, got {}",
                    json_type_name(raw)
                )));
            };
            let requested = AgentId::new(text).map_err(|error| {
                ServerError::BadRequest(format!(
                    "{tool}: scope agent must be a valid agent id: {error}"
                ))
            })?;
            if requested != *local_agent {
                return Err(ServerError::Forbidden(format!(
                    "{tool}: scope denied: agent '{requested}' is not the acting agent '{local_agent}'"
                )));
            }
            agent = requested;
        }
        let mut scope = None;
        if let Some(raw) = object.get("scope") {
            let parsed: Scope = serde_json::from_value(raw.clone()).map_err(|error| {
                ServerError::BadRequest(format!(
                    "{tool}: scope must be a canonical scope (\"global\", {{\"private\":\"<agent>\"}} or {{\"shared\":[\"<agent>\"]}}): {error}"
                ))
            })?;
            if !parsed.can_read(local_agent) {
                return Err(ServerError::Forbidden(format!(
                    "{tool}: scope denied: agent '{local_agent}' cannot read scope {}",
                    json_repr(raw)
                )));
            }
            scope = Some(parsed);
        }
        Ok(Some(Self { agent, scope }))
    }

    /// Whether a stored record scope passes the filter: the acting agent must
    /// be able to read it and, when a scope was named, it must equal it.
    pub fn matches(&self, scope: &Scope) -> bool {
        scope.can_read(&self.agent) && self.scope.as_ref().is_none_or(|wanted| wanted == scope)
    }
}

/// The Python type name of a JSON value, used by the refusal texts.
fn json_type_name(value: &Value) -> &'static str {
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

/// The Python-style repr of a JSON value, used by the refusal texts.
fn json_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(json_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, item)| format!("'{key}': {}", json_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// One optional string field of a caller-supplied candidate row: absent or
/// null is the empty string, a string is taken verbatim, anything else is
/// refused naming the argument, the position and the field.
fn row_text(
    tool: &str,
    argument: &str,
    position: usize,
    object: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<String, ServerError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(ServerError::BadRequest(format!(
            "{tool}: {argument} row at position {position} {field} must be a string, got {}",
            json_repr(other)
        ))),
    }
}

/// Parses and validates a caller-supplied candidate-row array
/// (`keyword_results` or `corpus`). Absent, null and the empty array mean "no
/// rows" (`Ok(None)`); a non-empty invalid array is refused naming the
/// argument and the offending position.
///
/// # Errors
///
/// Returns [`ServerError::BadRequest`] for a non-array value or an invalid row.
pub fn parse_candidate_rows(
    tool: &str,
    argument: &str,
    value: Option<&Value>,
) -> Result<Option<Vec<CandidateRow>>, ServerError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(items) = value.as_array() else {
        return Err(ServerError::BadRequest(format!(
            "{tool}: {argument} must be an array, got {}",
            json_type_name(value)
        )));
    };
    if items.is_empty() {
        return Ok(None);
    }
    let mut rows = Vec::with_capacity(items.len());
    for (position, item) in items.iter().enumerate() {
        let Some(object) = item.as_object() else {
            return Err(ServerError::BadRequest(format!(
                "{tool}: {argument} row at position {position} must be an object, got {}",
                json_type_name(item)
            )));
        };
        let raw_id = match object.get("id") {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Number(number)) if number.is_i64() || number.is_u64() => number.to_string(),
            other => {
                let shown = other.map_or_else(|| "None".to_string(), json_repr);
                return Err(ServerError::BadRequest(format!(
                    "{tool}: {argument} row at position {position} needs a valid id, got {shown}"
                )));
            }
        };
        let id = MemoryId::new(raw_id).map_err(|error| {
            ServerError::BadRequest(format!(
                "{tool}: {argument} row at position {position} needs a valid id: {error}"
            ))
        })?;
        let content = row_text(tool, argument, position, object, "content")?;
        let title = row_text(tool, argument, position, object, "title")?;
        rows.push(CandidateRow { id, title, content });
    }
    Ok(Some(rows))
}

/// One request of the `find_related` service call.
#[derive(Debug, Clone, PartialEq)]
pub struct FindRelatedRequest {
    /// The observation id, normalized to its canonical text form.
    pub obs_id: String,
    /// Caller-supplied observation content (wins over every resolution).
    pub content: Option<String>,
    /// Caller-supplied candidate pool (wins over the canonical store pool).
    pub corpus: Option<Vec<CandidateRow>>,
    /// Requested neighbourhood width.
    pub top_k: usize,
    /// Validated candidate scope filter.
    pub scope: Option<ScopeFilter>,
}

/// One frozen `find_related` neighbourhood row (`{id,title,content,similarity}`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RelatedRow {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Display title of the row.
    pub title: String,
    /// Canonical text content of the row.
    pub content: String,
    /// Cosine similarity against the observation.
    pub similarity: f64,
}

impl RelatedRow {
    /// The frozen four-key object (`id`, `title`, `content`, `similarity`).
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id.as_str(),
            "title": self.title,
            "content": self.content,
            "similarity": self.similarity,
        })
    }
}

/// The outcome of `find_related`: the neighbourhood rows and, when the list is
/// empty, the closed reason why.
#[derive(Debug, Clone, PartialEq)]
pub struct RelatedResult {
    /// The ranked neighbourhood rows (empty on a degraded/empty outcome).
    pub rows: Vec<RelatedRow>,
    /// The closed degraded/empty reason, `None` when rows were returned.
    pub degraded_reason: Option<RelatedDegradedReason>,
}

impl RelatedResult {
    /// An empty outcome stating the closed reason.
    #[must_use]
    pub fn empty(reason: RelatedDegradedReason) -> Self {
        Self {
            rows: Vec::new(),
            degraded_reason: Some(reason),
        }
    }

    /// The frozen payload: the array of `{id,title,content,similarity}` rows.
    #[must_use]
    pub fn rows_json(&self) -> Value {
        Value::Array(self.rows.iter().map(RelatedRow::to_json).collect())
    }
}

impl AppState {
    /// The audited `find_related` semantic neighbourhood: resolves the
    /// observation content and the candidate pool, applies the validated scope
    /// filter, and ranks the neighbourhood through the injected
    /// [`crate::state::SimilarityPort`]. Every empty outcome names its closed
    /// [`RelatedDegradedReason`]; no row is ever fabricated.
    ///
    /// # Errors
    ///
    /// Returns a store error when the canonical pool cannot be read.
    pub fn find_related(&self, request: &FindRelatedRequest) -> Result<RelatedResult, ServerError> {
        if request.top_k == 0 {
            return Ok(RelatedResult::empty(RelatedDegradedReason::TopKZero));
        }
        let Some(port) = self.similarity() else {
            return Ok(RelatedResult::empty(RelatedDegradedReason::KeywordProvider));
        };
        let obs_id = MemoryId::new(request.obs_id.clone()).ok();
        // Supplying text or a corpus must not bypass a canonical quarantine.
        if let Some(id) = &obs_id {
            if self
                .store()
                .get(id, None)?
                .is_some_and(|row| !is_searchable(&row))
            {
                return Ok(RelatedResult::empty(
                    RelatedDegradedReason::ContentUnresolved,
                ));
            }
        }
        let target = match &request.content {
            Some(text) => Some(text.clone()),
            None => {
                let from_corpus = request.corpus.as_ref().and_then(|rows| {
                    rows.iter()
                        .find(|row| Some(&row.id) == obs_id.as_ref())
                        .map(|row| row.content.clone())
                });
                match from_corpus {
                    Some(text) => Some(text),
                    None => self
                        .get_record(&request.obs_id)
                        .ok()
                        .filter(is_searchable)
                        .map(|record| record.content),
                }
            }
        };
        let Some(target) = target else {
            return Ok(RelatedResult::empty(
                RelatedDegradedReason::ContentUnresolved,
            ));
        };
        let corpus: Vec<NeighbourCandidate> = match &request.corpus {
            Some(rows) if !rows.is_empty() => {
                let mut kept = Vec::with_capacity(rows.len());
                for row in rows {
                    let canonical = self.store().get(&row.id, None)?;
                    if canonical
                        .as_ref()
                        .is_some_and(|record| !is_searchable(record))
                    {
                        // A purged canonical row never surfaces in an active read.
                        continue;
                    }
                    if let Some(filter) = request.scope.as_ref() {
                        let Some(record) = canonical else {
                            continue;
                        };
                        if !filter.matches(&record.scope) {
                            continue;
                        }
                    }
                    kept.push(NeighbourCandidate {
                        id: row.id.clone(),
                        title: row.title.clone(),
                        content: row.content.clone(),
                    });
                }
                kept
            }
            _ => {
                let records = self.store().list(&RecordQuery {
                    agent: Some(self.local_agent().clone()),
                    ..RecordQuery::default()
                })?;
                records
                    .into_iter()
                    .filter(|record| {
                        is_searchable(record)
                            && request
                                .scope
                                .as_ref()
                                .is_none_or(|filter| filter.matches(&record.scope))
                    })
                    .map(|record| NeighbourCandidate {
                        id: record.id.clone(),
                        title: display_title(&record.content),
                        content: record.content.clone(),
                    })
                    .collect()
            }
        };
        match port.neighbourhood(&target, &corpus, obs_id.as_ref(), request.top_k) {
            Ok(scores) => {
                let mut rows = Vec::with_capacity(scores.len());
                for score in scores {
                    let Some(candidate) = corpus.iter().find(|row| row.id == score.id) else {
                        continue;
                    };
                    rows.push(RelatedRow {
                        id: score.id,
                        title: candidate.title.clone(),
                        content: candidate.content.clone(),
                        similarity: score.similarity,
                    });
                }
                if rows.is_empty() {
                    Ok(RelatedResult::empty(RelatedDegradedReason::OnlySelf))
                } else {
                    Ok(RelatedResult {
                        rows,
                        degraded_reason: None,
                    })
                }
            }
            Err(reason) => Ok(RelatedResult::empty(reason)),
        }
    }
}

pub(crate) fn server_facts_json(facts: &ServerFacts) -> Value {
    let admin = facts.admin.enabled;
    json!({
        "host": facts.host,
        "bind": "loopback only",
        "methods": if admin { vec!["GET", "POST"] } else { vec!["GET"] },
        "read_only": !admin,
        "write_methods_refused": if admin {
            vec!["PUT", "DELETE", "PATCH"]
        } else {
            vec!["POST", "PUT", "DELETE", "PATCH"]
        },
        "stdlib_only": true,
        "network": "none",
    })
}

/// Strips any userinfo credentials from a configured URL before disclosure.
pub(crate) fn redact_url(raw: &str) -> String {
    let Some((scheme, rest)) = raw.split_once("://") else {
        return raw.to_string();
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let Some(at) = authority.rfind('@') else {
        return raw.to_string();
    };
    format!("{scheme}://{REDACTED}@{}", &rest[at + 1..])
}
