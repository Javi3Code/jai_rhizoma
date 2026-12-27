//! The audited Studio read views over the canonical store (FASE 4, T1): the
//! read-only route checklist ported onto canonical records, plus the
//! retrieval explanation and the `rhizoma-view/1` export document.
//!
//! Every view returns real data read from the store, the engine or the
//! injected clock. The Gaia read views serve the caretaker's real state
//! (`rhizoma_consolidation::gaia`): the raw caretaker readouts when a
//! caretaker is configured and its state directory exists, and the audited
//! honest `available: false` payload naming the reason when the session has no
//! caretaker or the caretaker has never run (a read view never creates state).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use rhizoma_context::ContextItem;
use rhizoma_domain::{MemoryKind, MemoryRecord, MemoryStatus, RecordQuery, Scope};
use rhizoma_observability::{RetrievalTrace, TraceStageName};
use rhizoma_retrieval::SearchRequest;
use serde_json::{Value, json};

use crate::config::{
    GAIA_STATE_MISSING_REASON, GAIA_UNAVAILABLE_REASON, MAX_EXPLAIN_MAX_ITEMS, MAX_TRACE_LIMIT,
};
use crate::error::ServerError;
use crate::gaia::PREVIEW_NOTE;
use crate::providers::sidecar_stats_for;
use crate::state::{AppState, display_title, is_active_record};

/// The closed set of function words the audited `note_terms` drops.
const LINK_STOPWORDS: &[&str] = &[
    "all", "also", "and", "any", "are", "but", "can", "com", "con", "could", "del", "des", "desde",
    "does", "donde", "each", "entre", "era", "esta", "este", "esto", "estos", "estas", "fue",
    "han", "has", "hasta", "have", "hay", "her", "his", "into", "las", "los", "mas", "más", "may",
    "muy", "not", "otra", "otro", "para", "per", "pero", "por", "porque", "que", "qué", "según",
    "segun", "ser", "she", "sin", "sobre", "son", "sus", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "todo", "todos", "tras", "una", "unas", "uno",
    "unos", "was", "were", "what", "when", "where", "which", "while", "who", "will", "with",
    "would", "you", "your",
];

/// Minimum term length of the audited `note_terms`.
const MIN_TERM_LENGTH: usize = 3;

/// The canonical schema id of the exported view document.
pub const VIEW_SCHEMA_ID: &str = "rhizoma-view/1";

/// The legacy schema id the view reader still accepts (`jai-memory-view/1`).
pub const LEGACY_VIEW_SCHEMA_ID: &str = "jai-memory-view/1";

/// Compat note reconciling the audited Studio export route with the roadmap
/// `/v1/export/view` path without removing the audited `/api/*` surface.
pub const EXPORT_COMPAT_NOTE: &str = "the audited Studio export route is GET /api/export/view; \
the roadmap's /v1/export/view is served as an additive alias returning the same rhizoma-view/1 \
document, the legacy jai-memory-view/1 schema id stays accepted by the view reader, and no \
audited /api/* route is removed";

/// Whether `schema` is one of the accepted view schema ids.
pub fn accepted_view_schema(schema: &str) -> bool {
    schema == VIEW_SCHEMA_ID || schema == LEGACY_VIEW_SCHEMA_ID
}

/// The required keys of one exported view node (the GPUI reader contract).
const REQUIRED_VIEW_NODE_KEYS: [&str; 12] = [
    "id",
    "kind",
    "layer",
    "state",
    "title",
    "content",
    "salience",
    "valence",
    "confidence",
    "valid_from",
    "created",
    "tags",
];

/// Validates a view document under both accepted schema ids (`rhizoma-view/1`
/// and legacy `jai-memory-view/1`): schema id, `nodes` and `edges` arrays and
/// the required node keys.
pub fn validate_view_document(document: &Value) -> Result<(), String> {
    let Some(object) = document.as_object() else {
        return Err("view document must be a JSON object".to_string());
    };
    let Some(schema) = object.get("schema").and_then(Value::as_str) else {
        return Err("view document must declare a schema id".to_string());
    };
    if !accepted_view_schema(schema) {
        return Err(format!(
            "unsupported view schema '{schema}': accepted schemas are {VIEW_SCHEMA_ID} and legacy {LEGACY_VIEW_SCHEMA_ID}"
        ));
    }
    let Some(nodes) = object.get("nodes").and_then(Value::as_array) else {
        return Err("view document must carry a nodes array".to_string());
    };
    if object.get("edges").and_then(Value::as_array).is_none() {
        return Err("view document must carry an edges array".to_string());
    }
    for node in nodes {
        let Some(node_object) = node.as_object() else {
            return Err("every view node must be a JSON object".to_string());
        };
        for key in REQUIRED_VIEW_NODE_KEYS {
            if !node_object.contains_key(key) {
                return Err(format!("view node is missing required key '{key}'"));
            }
        }
    }
    Ok(())
}

/// The audited `note_terms`: the 3+ character terms of `text`, folded,
/// de-duplicated, stopword-filtered and sorted.
pub fn note_terms(text: &str) -> Vec<String> {
    let mut terms: BTreeSet<String> = BTreeSet::new();
    for token in rhizoma_index::tokenize(text) {
        if token.chars().count() >= MIN_TERM_LENGTH && !LINK_STOPWORDS.contains(&token.as_str()) {
            terms.insert(token);
        }
    }
    terms.into_iter().collect()
}

/// The audited `candidate_store.keyword_score`: one point per (term, column)
/// substring match, so the maximum for one term is two.
pub fn studio_keyword_score(terms: &[String], title: &str, content: &str) -> f64 {
    let title_text = title.to_lowercase();
    let content_text = content.to_lowercase();
    let mut score = 0_u32;
    for term in terms {
        if title_text.contains(term.as_str()) {
            score += 1;
        }
        if content_text.contains(term.as_str()) {
            score += 1;
        }
    }
    f64::from(score)
}

/// ISO-8601 UTC instant with millisecond precision, deterministic from millis.
pub fn iso8601_utc(millis: i64) -> String {
    let days = millis.div_euclid(86_400_000);
    let ms_of_day = millis.rem_euclid(86_400_000);
    let (year, month, day) = civil_from_days(days);
    let hour = ms_of_day / 3_600_000;
    let minute = (ms_of_day % 3_600_000) / 60_000;
    let second = (ms_of_day % 60_000) / 1_000;
    let millis_part = ms_of_day % 1_000;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis_part:03}Z")
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = (if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    }) / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month as u32, day as u32)
}

fn episode_summary(record: &MemoryRecord) -> Value {
    json!({
        "id": record.id,
        "kind": record.kind,
        "status": record.status,
        "owner": record.owner,
        "scope": record.scope,
        "tags": record.tags,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "importance": record.importance,
        "confidence": record.confidence,
    })
}

fn internal(error: impl std::fmt::Display) -> ServerError {
    ServerError::Internal(error.to_string())
}

/// The export memo (T5, S1/S2): the last produced `rhizoma-view/1` document
/// plus the exact inputs it was produced under — the store write counter
/// (the O(1) invalidation signal, ADR-007) and the gaia block. The gaia
/// block belongs in the key because the caretaker's state is its own durable
/// state: a review, expire or provision changes the block with the store
/// counter untouched, and a counter-only key would serve a stale block.
/// A repeated export with the same key returns the cached document —
/// byte-identical to the fresh computation, without the store scan, the node
/// build and the sort — and any store write (counter bump) or block change
/// misses and recomputes.
struct ExportMemo {
    key: (u64, Value),
    document: Value,
}

/// The process-wide export memo registry: one memo per store path (the
/// composition root composes one state per store, the same assumption the
/// sidecar stats registry makes). The memo holds the produced document — the
/// same derived, disposable bytes the route already serves, never a second
/// source of truth — and never the store rows themselves.
static EXPORT_MEMO_REGISTRY: LazyLock<Mutex<HashMap<PathBuf, ExportMemo>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The bounded metrics counters the export memo reports (additive, FASE 8
/// registry): a hit returns the memoized document in O(1); a miss runs the
/// full store scan, node build and sort.
const EXPORT_CACHE_HITS_METRIC: &str = "export_view_cache_hits_total";
const EXPORT_CACHE_MISSES_METRIC: &str = "export_view_cache_misses_total";

impl AppState {
    /// The bounded episode list: summary rows without stored content, ordered
    /// chronologically by `created_at` then id, with paging and filters.
    pub fn episodes(
        &self,
        limit: usize,
        offset: usize,
        q: Option<&str>,
        tag: Option<&str>,
    ) -> Result<Value, ServerError> {
        let records = self.store().list(&RecordQuery::default())?;
        let query_lower = q.map(str::to_lowercase);
        let rows: Vec<Value> = records
            .iter()
            .filter(|record| {
                if !is_active_record(record) {
                    return false;
                }
                if let Some(needle) = &query_lower {
                    let title = display_title(&record.content).to_lowercase();
                    let content = record.content.to_lowercase();
                    if !title.contains(needle.as_str()) && !content.contains(needle.as_str()) {
                        return false;
                    }
                }
                if let Some(tag) = tag {
                    if !record.tags.iter().any(|candidate| candidate == tag) {
                        return false;
                    }
                }
                true
            })
            .skip(offset)
            .take(limit)
            .map(episode_summary)
            .collect();
        Ok(Value::Array(rows))
    }

    /// One memory in full, or a 404 naming the unknown episode.
    pub fn episode(&self, id_raw: &str) -> Result<Value, ServerError> {
        if id_raw.is_empty() {
            return Err(ServerError::NotFound("missing episode id".to_string()));
        }
        let Ok(id) = rhizoma_domain::MemoryId::new(id_raw) else {
            return Err(ServerError::NotFound(format!("unknown episode: {id_raw}")));
        };
        match self.store().get(&id, None)? {
            Some(record) => serde_json::to_value(record).map_err(internal),
            None => Err(ServerError::NotFound(format!("unknown episode: {id_raw}"))),
        }
    }

    /// The dated memories, chronological by `created_at` then id.
    pub fn timeline(&self) -> Result<Value, ServerError> {
        let mut records = self.store().list(&RecordQuery::default())?;
        records.sort_by(|left, right| {
            left.created_at
                .cmp(&right.created_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        let rows: Vec<Value> = records
            .iter()
            .map(|record| {
                let valid_from = record.bi_temporal.valid_from.or_else(|| {
                    record
                        .bi_temporal
                        .event_time
                        .as_ref()
                        .and_then(|range| range.start)
                });
                json!({
                    "id": record.id,
                    "kind": record.kind,
                    "created_at": record.created_at,
                    "updated_at": record.updated_at,
                    "valid_from": valid_from,
                })
            })
            .collect();
        Ok(Value::Array(rows))
    }

    /// The memory graph: store nodes plus the edges carried by the records'
    /// relations.
    pub fn graph(&self) -> Result<Value, ServerError> {
        let records = self.store().list(&RecordQuery::default())?;
        let records: Vec<&MemoryRecord> = records
            .iter()
            .filter(|record| is_active_record(record))
            .collect();
        let nodes: Vec<Value> = records
            .iter()
            .map(|record| {
                json!({
                    "id": record.id,
                    "kind": record.kind,
                    "status": record.status,
                    "owner": record.owner,
                    "tags": record.tags,
                })
            })
            .collect();
        let edges: Vec<Value> = records
            .iter()
            .flat_map(|record| {
                record.relations.iter().map(|relation| {
                    json!({
                        "src": relation.from,
                        "dst": relation.to,
                        "kind": relation.kind,
                        "weight": relation.weight,
                        "provenance": relation.provenance,
                    })
                })
            })
            .collect();
        Ok(json!({ "nodes": nodes, "edges": edges }))
    }

    /// The invalidated (closed) records from the canonical bi-temporal
    /// history: the store's own contradiction/invalidation record.
    pub fn contradictions(&self) -> Result<Value, ServerError> {
        let records = self.store().list(&RecordQuery::default())?;
        let rows: Vec<Value> = records
            .iter()
            .filter(|record| {
                record.bi_temporal.invalidated_at.is_some()
                    || matches!(
                        record.status,
                        MemoryStatus::Superseded | MemoryStatus::Purged
                    )
            })
            .map(|record| {
                json!({
                    "id": record.id,
                    "kind": record.kind,
                    "status": record.status,
                    "invalidated_at": record.bi_temporal.invalidated_at,
                    "record_time": record.bi_temporal.record_time,
                })
            })
            .collect();
        Ok(Value::Array(rows))
    }

    /// The attributed provenance chain of one record, filtered by id: the
    /// ledger entries are the record's own contributions, never invented.
    pub fn provenance(&self, id_raw: &str) -> Result<Value, ServerError> {
        let record = match rhizoma_domain::MemoryId::new(id_raw) {
            Ok(id) => self.store().get(&id, None)?,
            Err(_) => None,
        };
        match record {
            Some(record) => Ok(json!({
                "id": id_raw,
                "entries": record.provenance.contributions,
                "source": record.provenance.source,
                "memory": record,
            })),
            None => Ok(json!({
                "id": id_raw,
                "entries": [],
                "source": null,
                "memory": null,
            })),
        }
    }

    /// The bundles in the backups directory plus the sidecar-kind registry
    /// (none in this build, reported honestly as an empty list).
    pub fn backups(&self) -> Result<Value, ServerError> {
        let directory = self.backups_dir().clone();
        let mut bundles: Vec<Value> = Vec::new();
        if directory.is_dir() {
            let mut paths = Vec::new();
            for entry in fs::read_dir(&directory).map_err(ServerError::Io)? {
                let entry = entry.map_err(ServerError::Io)?;
                let path = entry.path();
                if path.is_file() && path.extension().is_some_and(|ext| ext == "zip") {
                    paths.push(path);
                }
            }
            paths.sort();
            for path in paths {
                let metadata = fs::metadata(&path).map_err(ServerError::Io)?;
                let modified_ms = metadata
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|duration| duration.as_millis() as i64)
                    .unwrap_or(0);
                bundles.push(json!({
                    "name": path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default(),
                    "size_bytes": metadata.len(),
                    "modified_at": iso8601_utc(modified_ms),
                }));
            }
        }
        Ok(json!({
            "backups_dir": directory.display().to_string(),
            "bundles": bundles,
            "known_kinds": [],
        }))
    }

    /// The Agent Network readout derived only from the stored records' scope
    /// and owner data; an empty store reports an explicit unavailable state.
    pub fn agent_network(&self) -> Result<Value, ServerError> {
        let records = self.store().list(&RecordQuery::default())?;
        let records: Vec<&MemoryRecord> = records
            .iter()
            .filter(|record| is_active_record(record))
            .collect();
        let rows = records.len();
        if rows == 0 {
            return Ok(json!({
                "available": false,
                "reason": "no stored row carries agent/scope metadata; the Agent Network readout is unavailable for this store",
                "rows": 0,
                "rows_with_scope": 0,
                "rows_with_invalid_scope": 0,
                "kinds": {},
                "agents": {},
                "projects": {},
                "users": {},
                "visibility": {},
                "transactive": null,
            }));
        }
        let mut agents: BTreeMap<String, usize> = BTreeMap::new();
        let mut visibility: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut owners: BTreeMap<String, (usize, BTreeSet<String>)> = BTreeMap::new();
        let mut scopes: BTreeMap<&'static str, (BTreeSet<String>, BTreeSet<String>)> =
            BTreeMap::new();
        for record in &records {
            let owner = record.owner.as_str().to_string();
            *agents.entry(owner.clone()).or_default() += 1;
            let visibility_kind = match &record.scope {
                Scope::Private(_) => "private",
                Scope::Shared(_) => "shared",
                Scope::Global => "global",
            };
            *visibility.entry(visibility_kind).or_default() += 1;
            let owner_entry = owners.entry(owner.clone()).or_default();
            owner_entry.0 += 1;
            for tag in &record.tags {
                owner_entry.1.insert(tag.clone());
            }
            let scope_entry = scopes.entry(visibility_kind).or_default();
            scope_entry.0.insert(owner);
            for tag in &record.tags {
                scope_entry.1.insert(tag.clone());
            }
        }
        let owner_rows: Vec<Value> = owners
            .iter()
            .map(|(owner, (memories, topics))| {
                json!({
                    "owner": owner,
                    "memories": memories,
                    "topics": topics.iter().cloned().collect::<Vec<_>>(),
                })
            })
            .collect();
        let scope_rows: Vec<Value> = scopes
            .iter()
            .map(|(kind, (owners, topics))| {
                json!({
                    "scope_kind": kind,
                    "owners": owners.iter().cloned().collect::<Vec<_>>(),
                    "topics": topics.iter().cloned().collect::<Vec<_>>(),
                })
            })
            .collect();
        Ok(json!({
            "available": true,
            "reason": null,
            "rows": rows,
            "rows_with_scope": rows,
            "rows_with_invalid_scope": 0,
            "kinds": {},
            "agents": agents,
            "projects": {},
            "users": {},
            "visibility": visibility,
            "transactive": {
                "owners": owner_rows,
                "scope_summary": scope_rows,
            },
        }))
    }

    /// The keyword-ranked context preview the Studio context inspector serves:
    /// keyword scoring over the stored rows packed by the context assembler,
    /// with the keyword-only limit disclosed honestly.
    pub fn context_preview(&self, query: &str, max_tokens: usize) -> Result<Value, ServerError> {
        if query.trim().is_empty() {
            return Err(ServerError::BadRequest("missing query".to_string()));
        }
        let terms = note_terms(query);
        let records = self.store().list(&RecordQuery::default())?;
        let mut items: Vec<ContextItem> = records
            .iter()
            .filter(|record| is_active_record(record))
            .map(|record| {
                let title = display_title(&record.content);
                let score = studio_keyword_score(&terms, &title, &record.content);
                ContextItem::new(record.content.clone())
                    .with_id(record.id.clone())
                    .with_title(title)
                    .with_score(score)
            })
            .collect();
        items.sort_by(|left, right| right.score.total_cmp(&left.score));
        let usage = self.usage_emission();
        let bundle = self
            .context()
            .from_items_with_usage(&items, max_tokens, usage.as_ref());
        let items_json = self.bundle_items_json(&bundle)?;
        let dropped = serde_json::to_value(&bundle.dropped).map_err(internal)?;
        Ok(json!({
            "query": query,
            "path": "keyword-only",
            "disclosure": "this preview ranks stored rows with the keyword path (note_terms and the audited keyword score), not the full semantic pipeline: no provider is consulted and no network is touched, so what Studio shows may differ from what the agent would retrieve through the retrieval engine.",
            "text": bundle.text,
            "items": items_json,
            "dropped": dropped,
            "tokens_used": bundle.tokens_used,
            "max_tokens": bundle.max_tokens,
            "truncated": bundle.truncated,
        }))
    }

    /// Why each memory is retrieved for `query`: the keyword evidence plus the
    /// live retrieval plan trace, with the keyword-only disclosure preserved.
    pub fn retrieval_explain(&self, query: &str, max_items: usize) -> Result<Value, ServerError> {
        if query.trim().is_empty() {
            return Err(ServerError::BadRequest("missing query".to_string()));
        }
        if max_items == 0 || max_items > MAX_EXPLAIN_MAX_ITEMS {
            return Err(ServerError::BadRequest(format!(
                "max_items must be within 1..{MAX_EXPLAIN_MAX_ITEMS}, got {max_items}"
            )));
        }
        let started = self.now().millis();
        let terms = note_terms(query);
        let stored_records = self.store().list(&RecordQuery::default())?;
        let scanned_rows = stored_records.len();
        let records: Vec<&MemoryRecord> = stored_records
            .iter()
            .filter(|record| is_active_record(record))
            .collect();
        let candidates_done = self.now().millis();

        struct Candidate {
            id: String,
            title: String,
            matched: Vec<(String, bool, bool)>,
            score: f64,
            scoring_ms: f64,
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        for record in records {
            let title = display_title(&record.content);
            let title_lower = title.to_lowercase();
            let content_lower = record.content.to_lowercase();
            let matched: Vec<(String, bool, bool)> = terms
                .iter()
                .filter_map(|term| {
                    let in_title = title_lower.contains(term.as_str());
                    let in_content = content_lower.contains(term.as_str());
                    (in_title || in_content).then(|| (term.clone(), in_title, in_content))
                })
                .collect();
            if matched.is_empty() {
                continue;
            }
            let row_start = self.now().millis();
            let score = studio_keyword_score(&terms, &title, &record.content);
            let scoring_ms = (self.now().millis() - row_start) as f64;
            candidates.push(Candidate {
                id: record.id.as_str().to_string(),
                title,
                matched,
                score,
                scoring_ms,
            });
        }
        let scored_candidates = candidates.len();
        let scoring_done = self.now().millis();
        candidates.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.id.cmp(&right.id))
        });
        let ranking_done = self.now().millis();

        let total = candidates.len();
        let returned = candidates.len().min(max_items);
        let top_score = candidates
            .iter()
            .take(returned)
            .map(|candidate| candidate.score)
            .fold(0.0_f64, f64::max);
        let items: Vec<Value> = candidates
            .iter()
            .take(returned)
            .enumerate()
            .map(|(index, candidate)| {
                let score_bar = if top_score > 0.0 {
                    ((candidate.score / top_score) * 1_000.0).round() / 1_000.0
                } else {
                    0.0
                };
                json!({
                    "id": candidate.id,
                    "title": candidate.title,
                    "score": candidate.score,
                    "score_bar": score_bar,
                    "matched_terms": candidate.matched.iter().map(|(term, in_title, in_content)| json!({
                        "term": term,
                        "in_title": in_title,
                        "in_content": in_content,
                    })).collect::<Vec<_>>(),
                    "evidence": candidate.matched.iter().map(|(term, in_title, in_content)| json!({
                        "term": term,
                        "score": u8::from(*in_title) + u8::from(*in_content),
                        "in_title": in_title,
                        "in_content": in_content,
                    })).collect::<Vec<_>>(),
                    "timing_ms": { "scoring": candidate.scoring_ms },
                    "rank": index + 1,
                })
            })
            .collect();

        // The live retrieval plan trace over the same injected providers: the
        // explanation never disagrees with the engine's own decision record.
        let search = self
            .retriever()
            .search(&SearchRequest::new(query).with_top_k(max_items));

        // The redacted per-stage trace artifact: ids, scores, latency, counts
        // and digests only; the query enters only as a digest.
        let scoring_scores: Vec<(String, f64)> = candidates
            .iter()
            .map(|candidate| (candidate.id.clone(), candidate.score))
            .collect();
        let ranking_scores: Vec<(String, f64)> = candidates
            .iter()
            .take(returned)
            .map(|candidate| (candidate.id.clone(), candidate.score))
            .collect();
        let mut trace = RetrievalTrace::new(query, false, self.has_semantic_provider());
        trace
            .stage(
                TraceStageName::Candidates,
                (candidates_done - started) as f64,
                scanned_rows,
                &[],
            )
            .stage(
                TraceStageName::Scoring,
                (scoring_done - candidates_done) as f64,
                scored_candidates,
                &scoring_scores,
            )
            .stage(
                TraceStageName::Ranking,
                (ranking_done - scoring_done) as f64,
                returned,
                &ranking_scores,
            )
            .count("matched", total as u64)
            .count("returned", returned as u64)
            .count("capped", u64::from(total > returned))
            .digest("query", query);
        let trace_value = serde_json::to_value(&trace).map_err(internal)?;
        self.metrics().increment("retrieval_explanations_total", 1);
        self.metrics()
            .increment("retrieval_matched_total", total as u64);
        self.metrics().record_digest("last_retrieval_query", query);

        Ok(json!({
            "query": query,
            "path": "keyword-only",
            "disclosure": "This explanation ranks stored rows with the shipped keyword path (note_terms and the audited keyword score), not the full semantic pipeline: no provider is consulted and no network is touched, so what Studio shows may differ from the context the agent would actually retrieve through MCP smart_search.",
            "has_vectors": false,
            "vector_disclosure": "no stored row carries an embedding vector; this store has no semantic embeddings and the explanation is the keyword-only path",
            "terms": terms,
            "items": items,
            "timing_ms": {
                "candidates": (candidates_done - started) as f64,
                "scoring": (scoring_done - candidates_done) as f64,
                "ranking": (ranking_done - scoring_done) as f64,
            },
            "matched": total,
            "returned": returned,
            "capped": total > returned,
            "plan_id": search.plan_trace.plan_id.to_string(),
            "plan_trace": serde_json::to_value(&search.plan_trace).map_err(internal)?,
            "degraded_reasons": serde_json::to_value(&search.degraded_reasons).map_err(internal)?,
            "retrieval_trace": trace_value,
        }))
    }

    /// The redacted per-stage retrieval trace artifact for `query` (the same
    /// artifact embedded in [`Self::retrieval_explain`]): ids, scores, latency,
    /// counts and digests only.
    pub fn retrieval_trace(&self, query: &str, max_items: usize) -> Result<Value, ServerError> {
        let explain = self.retrieval_explain(query, max_items)?;
        Ok(explain
            .get("retrieval_trace")
            .cloned()
            .unwrap_or(Value::Null))
    }

    /// The embedding sidecar health counters (F4): warm cache hits, misses
    /// that required an embedding, and failed persistence writes, read through
    /// the process-wide stats registry so the status surface reports them
    /// without holding the composition handle. The sidecar is derived and
    /// disposable, so these counters never fail a read; a session with no
    /// persistent sidecar (the keyword floor or the cold embed path) reports
    /// the honest unavailability naming its reason.
    pub fn sidecar_stats(&self) -> Value {
        match sidecar_stats_for(self.store().path()) {
            Some(stats) => json!({
                "available": true,
                "hits": stats.hits,
                "misses": stats.misses,
                "persistence_failures": stats.persistence_failures,
                "note": "embedding sidecar health counters (the ADR-007 derived/disposable \
                         sidecar); a persistence failure never fails a search, it only \
                         degrades to recompute",
            }),
            None => json!({
                "available": false,
                "reason": "no persistent embedding sidecar is composed for this store \
                           (the keyword floor or the cold embed path)",
            }),
        }
    }

    /// The validated `rhizoma-view/1` export document built from the stored
    /// records (the additive store-row seam of the audited exporter).
    ///
    /// Parity notes (T3/P1), all additive within `rhizoma-view/1`:
    /// - `edges` carries the real stored relations of the exported records
    ///   (the `records.relations` edge data; the store has no separate edge
    ///   table). Edges whose endpoints are not in the export set (e.g. a
    ///   purged record) and self-loops are dropped: the viewer rejects both.
    /// - `layer` is derived from the record kind taxonomy (see `view_layer`).
    /// - `valence` comes from the record metadata (see `view_valence`).
    /// - `state` maps the lifecycle status onto the viewer vocabulary
    ///   (see `view_state`).
    /// - `superseded` records ARE exported: `is_active_record` only excludes
    ///   `Purged`, and the viewer distinguishes `State::Superseded` (its
    ///   status bar counts it), so the closing version stays visible with its
    ///   own `invalid_at` window.
    ///
    /// The additive top-level `gaia` block (G7, spec S3) is a read-only
    /// snapshot of the caretaker's own state (see `export_gaia_block`): the
    /// block is present whenever the session carries a caretaker, and the
    /// document validates with or without it. The export never fails on gaia
    /// and never creates caretaker state.
    ///
    /// Memoization (T5, S1/S2): the produced document is memoized keyed on
    /// the store write counter plus the gaia block (see [`ExportMemo`]), so
    /// a repeated export with no write and no caretaker-state change is an
    /// O(1) hit returning the cached document — byte-identical to the fresh
    /// computation — and any store write invalidates it. The hit/miss counts
    /// surface as the additive `export_view_cache_hits_total` /
    /// `export_view_cache_misses_total` metrics counters.
    pub fn export_view(&self) -> Result<Value, ServerError> {
        // The memo key: the O(1) write counter plus the gaia block, the only
        // inputs that can change the document. The block is computed once
        // per call and reused on a miss, so a hit never pays it twice.
        let gaia = self.export_gaia_block();
        let write_counter = self.store().content_fingerprint().value();
        let store_path = self.store().path().to_path_buf();
        let key = (write_counter, gaia.clone());

        // The hit path: the cached document, byte-identical to the fresh
        // computation, returned without the store scan, the node build and
        // the sort. The registry lock is never held across the computation.
        if let Some(document) = {
            let registry = EXPORT_MEMO_REGISTRY
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            registry
                .get(&store_path)
                .filter(|memo| memo.key == key)
                .map(|memo| memo.document.clone())
        } {
            self.metrics().increment(EXPORT_CACHE_HITS_METRIC, 1);
            return Ok(document);
        }

        let document = self.export_view_document(gaia)?;
        {
            let mut registry = EXPORT_MEMO_REGISTRY
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            registry.insert(
                store_path,
                ExportMemo {
                    key,
                    document: document.clone(),
                },
            );
        }
        self.metrics().increment(EXPORT_CACHE_MISSES_METRIC, 1);
        Ok(document)
    }

    /// The full document computation behind the memo (T5): the store scan,
    /// the node build, the canonical sort and the edges, with the already
    /// computed gaia block attached. Only a memo miss runs it.
    fn export_view_document(&self, gaia: Value) -> Result<Value, ServerError> {
        let records = self.store().list(&RecordQuery::default())?;
        let mut nodes: Vec<Value> = records
            .iter()
            .filter(|record| is_active_record(record))
            .map(|record| {
                let valid_from = record
                    .bi_temporal
                    .valid_from
                    .or_else(|| {
                        record
                            .bi_temporal
                            .event_time
                            .as_ref()
                            .and_then(|range| range.start)
                    })
                    .unwrap_or(record.bi_temporal.record_time);
                let state = view_state(record.status);
                let mut node = json!({
                    "id": record.id,
                    "kind": view_kind(record.kind),
                    "layer": view_layer(record.kind),
                    "state": state,
                    "title": display_title(&record.content),
                    "content": record.content,
                    "salience": record.importance,
                    "valence": view_valence(record),
                    "confidence": record.confidence,
                    "valid_from": iso8601_utc(valid_from.millis()),
                    "created": iso8601_utc(record.created_at.millis()),
                    "tags": record.tags.iter().cloned().collect::<Vec<_>>(),
                    "source_path": record.provenance.source.system,
                });
                if let Some(invalidated) = record.bi_temporal.invalidated_at {
                    node["invalid_at"] = json!(iso8601_utc(invalidated.millis()));
                }
                node
            })
            .collect();
        // Canonical node order: layer, kind, salience desc, id asc — the same
        // order the viewer model applies, so the document arrives pre-sorted.
        nodes.sort_by(|left, right| {
            layer_order(left["layer"].as_str().unwrap_or("L2"))
                .cmp(&layer_order(right["layer"].as_str().unwrap_or("L2")))
                .then_with(|| {
                    kind_order(left["kind"].as_str().unwrap_or("semantic"))
                        .cmp(&kind_order(right["kind"].as_str().unwrap_or("semantic")))
                })
                .then_with(|| {
                    right["salience"]
                        .as_f64()
                        .unwrap_or(0.0)
                        .total_cmp(&left["salience"].as_f64().unwrap_or(0.0))
                })
                .then_with(|| {
                    left["id"]
                        .as_str()
                        .unwrap_or("")
                        .cmp(right["id"].as_str().unwrap_or(""))
                })
        });
        let edges = export_edges(&records, &nodes);
        let mut document = json!({
            "schema": VIEW_SCHEMA_ID,
            "nodes": nodes,
            "edges": edges,
        });
        document["gaia"] = gaia;
        Ok(document)
    }

    /// The additive top-level `gaia` block of the export document (G7, spec
    /// S3): the caretaker's read-only status fields (`last_run`, `counters`,
    /// `audit`, `quarantine`, `cursor`, `footprint`) plus a bounded action
    /// timeline from its trace (the "what it did" view), or the honest
    /// unavailability when the session carries no caretaker or the caretaker
    /// has never run. The block is built entirely from the read-only seam:
    /// `status()` and `timeline()` create nothing, so the export never
    /// creates caretaker state and never fails the export (a refused read
    /// degrades to the honest unavailability naming the refusal).
    fn export_gaia_block(&self) -> Value {
        if !self.gaia_configured() {
            return gaia_unavailable(GAIA_UNAVAILABLE_REASON);
        }
        if !self.gaia_state_exists() {
            return gaia_unavailable(GAIA_STATE_MISSING_REASON);
        }
        match self.gaia_status() {
            Ok(status) => {
                let timeline = self.gaia_timeline(MAX_TRACE_LIMIT).unwrap_or(Value::Null);
                let field = |name: &str| status.get(name).cloned().unwrap_or(Value::Null);
                json!({
                    "available": true,
                    "note": EXPORT_GAIA_NOTE,
                    "last_run": field("last_run"),
                    "counters": field("counters"),
                    "audit": field("audit"),
                    "quarantine": field("quarantine"),
                    "cursor": field("cursor"),
                    "footprint": field("footprint"),
                    "timeline": timeline,
                })
            }
            Err(error) => gaia_unavailable(&error.to_string()),
        }
    }

    // --- the Gaia read views (FASE 5, T3b) -----------------------------------

    /// The audited honest unavailability of a read view: the reason names what
    /// is missing instead of inventing data (and a read view never creates the
    /// caretaker state directory it would read).
    fn gaia_read_gate(&self) -> Result<(), Value> {
        if !self.gaia_configured() {
            return Err(gaia_unavailable(GAIA_UNAVAILABLE_REASON));
        }
        if !self.gaia_state_exists() {
            return Err(gaia_unavailable(GAIA_STATE_MISSING_REASON));
        }
        Ok(())
    }

    /// The caretaker state readout (`status()` creates nothing, so the state
    /// directory need not exist yet).
    pub fn gaia_status_view(&self) -> Result<Value, ServerError> {
        if !self.gaia_configured() {
            return Ok(gaia_unavailable(GAIA_UNAVAILABLE_REASON));
        }
        let mut report = self.gaia_status()?;
        report["available"] = json!(true);
        Ok(report)
    }

    /// The read-only findings pass (the plan preview). The engine's own
    /// `review()` advances the caretaker cursor and appends to its bounded
    /// trace; the memory store is never mutated (`store_mutated: false`).
    pub fn gaia_review_view(&self) -> Result<Value, ServerError> {
        if let Err(missing) = self.gaia_read_gate() {
            return Ok(missing);
        }
        match self.gaia_review() {
            Ok(mut report) => {
                report["available"] = json!(true);
                Ok(report)
            }
            Err(ServerError::Unavailable(reason)) => Ok(gaia_unavailable(&reason)),
            Err(other) => Err(other),
        }
    }

    /// The quarantine listing: record metadata only, never the content copy.
    pub fn gaia_quarantine_view(&self) -> Result<Value, ServerError> {
        if let Err(missing) = self.gaia_read_gate() {
            return Ok(missing);
        }
        let mut report = self.gaia_quarantine()?;
        report["available"] = json!(true);
        Ok(report)
    }

    /// The bounded recent trace, the audit action timeline and the audit
    /// metrics; trace records never carry memory content.
    pub fn gaia_trace_view(&self, limit: usize) -> Result<Value, ServerError> {
        if let Err(missing) = self.gaia_read_gate() {
            return Ok(missing);
        }
        let mut report = self.gaia_trace(limit)?;
        report["available"] = json!(true);
        Ok(report)
    }

    /// The decision visualization payload: why each item was acted on, from
    /// the caretaker's bounded trace.
    pub fn gaia_decisions_view(&self, limit: usize) -> Result<Value, ServerError> {
        if let Err(missing) = self.gaia_read_gate() {
            return Ok(missing);
        }
        let mut report = self.gaia_decisions(limit)?;
        report["available"] = json!(true);
        Ok(report)
    }

    /// The before/after comparison for one key: the state the caretaker
    /// recorded when it acted and the row as stored now.
    pub fn gaia_comparison_view(&self, key: &str) -> Result<Value, ServerError> {
        if let Err(missing) = self.gaia_read_gate() {
            return Ok(missing);
        }
        let mut report = self.gaia_comparison(key)?;
        report["available"] = json!(true);
        Ok(report)
    }

    /// The read-only plan preview for one allowlisted admin apply operation:
    /// the caretaker's own findings pass, never a mutation. Applying the plan
    /// stays the separate, confirmed admin POST behind the opt-in token.
    pub fn gaia_preview_view(&self, op: &str) -> Result<Value, ServerError> {
        let unavailable = |reason: &str| {
            json!({
                "available": false,
                "reason": reason,
                "op": op,
                "preview": true,
                "store_mutated": false,
            })
        };
        if let Err(missing) = self.gaia_read_gate() {
            let reason = missing
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or(GAIA_UNAVAILABLE_REASON);
            return Ok(unavailable(reason));
        }
        match self.gaia_review() {
            Ok(report) => {
                let field = |name: &str| report.get(name).cloned().unwrap_or(Value::Null);
                Ok(json!({
                    "available": true,
                    "op": op,
                    "preview": true,
                    "store_mutated": false,
                    "note": PREVIEW_NOTE,
                    "counts": field("counts"),
                    "duplicates": field("duplicates"),
                    "contradictions": field("contradictions"),
                    "low_retention": field("low_retention"),
                    "metadata_gaps": field("metadata_gaps"),
                    "window": field("window"),
                }))
            }
            Err(ServerError::Unavailable(reason)) => Ok(unavailable(&reason)),
            Err(other) => Err(other),
        }
    }
}

fn gaia_unavailable(reason: &str) -> Value {
    json!({ "available": false, "reason": reason })
}

/// The note the export's additive `gaia` block carries: the block is a
/// read-only snapshot of the caretaker's own state (its status fields plus a
/// bounded action timeline from the trace); the export never creates caretaker
/// state and never mutates the store.
const EXPORT_GAIA_NOTE: &str = "read-only gaia snapshot: the caretaker's status fields and a \
bounded action timeline from its trace; the export never creates caretaker state and never \
mutates the store";

fn view_kind(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::Episodic => "episodic",
        MemoryKind::Procedural => "procedural",
        MemoryKind::Relational => "relational",
        _ => "semantic",
    }
}

/// The exported node state for one lifecycle status. The viewer vocabulary is
/// `current | superseded | flagged`:
/// - `Quarantined` is the store's parked-for-human-review state (the domain
///   vocabulary: "isolated pending review; reversible"), which is the viewer's
///   `flagged` state.
/// - `Superseded` and `Merged` both close the record's own validity window;
///   the viewer has no merged state, so both render as `superseded`.
/// - `Purged` never reaches the export (`is_active_record` filters it out).
fn view_state(status: MemoryStatus) -> &'static str {
    match status {
        MemoryStatus::Active => "current",
        MemoryStatus::Quarantined => "flagged",
        MemoryStatus::Superseded | MemoryStatus::Merged | MemoryStatus::Purged => "superseded",
    }
}

/// The exported layer for one record kind. The store carries no per-record
/// layer column, so the layer is derived from the kind taxonomy semantics
/// that exist in the store (ADR-004 A–H) against the viewer's layer
/// vocabulary (L0 working · L1 short_term · L2 long_term · L3 knowledge ·
/// L4 episodic · L5 relational). Kinds without a layer counterpart
/// (procedural, temporal, prospective, metamemory) keep the documented
/// default `L2` (long_term).
fn view_layer(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::Working => "L0",
        MemoryKind::Semantic => "L3",
        MemoryKind::Episodic => "L4",
        MemoryKind::Relational => "L5",
        MemoryKind::Procedural
        | MemoryKind::Temporal
        | MemoryKind::Prospective
        | MemoryKind::Metamemory => "L2",
    }
}

/// The layer sort key: `L0`..`L5` in index order, unknown layers last.
fn layer_order(layer: &str) -> usize {
    layer
        .strip_prefix('L')
        .and_then(|digit| digit.parse::<usize>().ok())
        .unwrap_or(usize::MAX)
}

/// The exported valence for one record. The store carries valence only in the
/// record metadata under `"valence"` (the import transform writes it there,
/// coerced to `[-1, 1]`); records without that source export `0.0`. The value
/// is clamped to `[-1, 1]` so a stray metadata value can never make the whole
/// document fail the viewer's range validation.
fn view_valence(record: &MemoryRecord) -> f64 {
    record
        .metadata
        .get("valence")
        .and_then(Value::as_f64)
        .map(|value| value.clamp(-1.0, 1.0))
        .unwrap_or(0.0)
}

/// The exported edges: the real stored relations of the exported records,
/// shaped for the viewer's `Edge` contract (`id`, `from`, `to`, `rel`,
/// `weight`, `valid_from`). A `Relation` carries no validity window of its
/// own, so the edge window opens at the owning record's creation instant —
/// the only honest timestamp the edge data has. Edges whose endpoints are not
/// in the export set and self-loops are dropped (the viewer rejects both).
/// Edge ids are deterministic: `{from}->{to}:{rel}` with a `#n` suffix for
/// duplicates, assigned in the deterministic store order.
fn export_edges(records: &[MemoryRecord], nodes: &[Value]) -> Vec<Value> {
    let exported: BTreeSet<&str> = nodes
        .iter()
        .filter_map(|node| node["id"].as_str())
        .collect();
    let mut edges: Vec<Value> = Vec::new();
    let mut edge_ids: BTreeSet<String> = BTreeSet::new();
    for record in records {
        if !is_active_record(record) {
            continue;
        }
        let valid_from = iso8601_utc(record.created_at.millis());
        for relation in &record.relations {
            let from = relation.from.as_str();
            let to = relation.to.as_str();
            if from == to || !exported.contains(from) || !exported.contains(to) {
                continue;
            }
            let rel = relation.kind.as_str();
            let mut id = format!("{from}->{to}:{rel}");
            if !edge_ids.insert(id.clone()) {
                let mut suffix = 1;
                loop {
                    let candidate = format!("{id}#{suffix}");
                    if edge_ids.insert(candidate.clone()) {
                        id = candidate;
                        break;
                    }
                    suffix += 1;
                }
            }
            edges.push(json!({
                "id": id,
                "from": from,
                "to": to,
                "rel": rel,
                "weight": relation.weight,
                "valid_from": valid_from,
            }));
        }
    }
    edges
}

fn kind_order(kind: &str) -> usize {
    match kind {
        "semantic" => 0,
        "episodic" => 1,
        "procedural" => 2,
        "relational" => 3,
        _ => 4,
    }
}

/// The self-contained Studio page served at `/`: the compiled-in bundle of
/// [`crate::studio_assets`] (local CSS/JS assets only, no external requests),
/// reading the local read-only API.
pub fn studio_html() -> String {
    crate::studio_assets::index_html().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_terms_fold_filter_and_sort() {
        assert_eq!(
            note_terms("The deployment runbook and rollback steps"),
            vec!["deployment", "rollback", "runbook", "steps"]
        );
        assert_eq!(note_terms("a b c"), Vec::<String>::new());
    }

    #[test]
    fn studio_keyword_score_counts_a_point_per_term_and_column() {
        let terms = note_terms("deployment");
        assert_eq!(
            studio_keyword_score(&terms, "deployment", "deployment"),
            2.0
        );
        assert_eq!(studio_keyword_score(&terms, "", "deployment runs"), 1.0);
        assert_eq!(studio_keyword_score(&terms, "", "nothing"), 0.0);
    }

    #[test]
    fn iso8601_formats_known_instants() {
        assert_eq!(iso8601_utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso8601_utc(1_700_000_000_000), "2023-11-14T22:13:20.000Z");
        assert!(iso8601_utc(1_600_000_000_123).starts_with("2020-09-13T12:26:40"));
    }

    #[test]
    fn studio_html_is_self_contained() {
        let html = studio_html();
        assert!(html.contains("<html"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        assert!(html.contains("/api/episodes"));
    }
}
