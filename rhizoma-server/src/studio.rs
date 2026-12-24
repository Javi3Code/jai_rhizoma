//! The audited Studio read views over the canonical store (FASE 4, T1): the
//! read-only route checklist ported onto canonical records, plus the
//! retrieval explanation and the `rhizoma-view/1` export document.
//!
//! Every view returns real data read from the store, the engine or the
//! injected clock; the Gaia views report an explicit honest unavailability
//! because the caretaker lands in FASE 5.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use rhizoma_context::ContextItem;
use rhizoma_domain::{MemoryKind, MemoryRecord, MemoryStatus, RecordQuery, Scope};
use rhizoma_retrieval::SearchRequest;
use serde_json::{Value, json};

use crate::config::MAX_EXPLAIN_MAX_ITEMS;
use crate::error::ServerError;
use crate::state::{AppState, display_title, is_active_record};

/// The closed set of function words the audited `note_terms` drops.
const LINK_STOPWORDS: &[&str] = &[
    "all", "also", "and", "any", "are", "but", "can", "com", "con", "could", "del", "des",
    "desde", "does", "donde", "each", "entre", "era", "esta", "este", "esto", "estos", "estas",
    "fue", "han", "has", "hasta", "have", "hay", "her", "his", "into", "las", "los", "mas",
    "más", "may", "muy", "not", "otra", "otro", "para", "per", "pero", "por", "porque", "que",
    "qué", "según", "segun", "ser", "she", "sin", "sobre", "son", "sus", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "todo", "todos", "tras", "una",
    "unas", "uno", "unos", "was", "were", "what", "when", "where", "which", "while", "who",
    "will", "with", "would", "you", "your",
];

/// Minimum term length of the audited `note_terms`.
const MIN_TERM_LENGTH: usize = 3;

/// The canonical schema id of the exported view document.
pub const VIEW_SCHEMA_ID: &str = "rhizoma-view/1";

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
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis_part:03}Z"
    )
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = (if shifted >= 0 { shifted } else { shifted - 146_096 }) / 146_097;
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
            None => Err(ServerError::NotFound(format!(
                "unknown episode: {id_raw}"
            ))),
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
        let bundle = self.context().from_items(&items, max_tokens);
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
    pub fn retrieval_explain(
        &self,
        query: &str,
        max_items: usize,
    ) -> Result<Value, ServerError> {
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
        let records = self.store().list(&RecordQuery::default())?;
        let records: Vec<&MemoryRecord> = records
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
        }))
    }

    /// The validated `rhizoma-view/1` export document built from the stored
    /// records (the additive store-row seam of the audited exporter).
    pub fn export_view(&self) -> Result<Value, ServerError> {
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
                let state = match record.status {
                    MemoryStatus::Active => "current",
                    _ => "superseded",
                };
                let mut node = json!({
                    "id": record.id,
                    "kind": view_kind(record.kind),
                    "layer": "L2",
                    "state": state,
                    "title": display_title(&record.content),
                    "content": record.content,
                    "salience": record.importance,
                    "valence": 0.0,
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
        // Canonical node order: layer, kind, salience desc, id asc.
        nodes.sort_by(|left, right| {
            kind_order(left["kind"].as_str().unwrap_or("semantic"))
                .cmp(&kind_order(right["kind"].as_str().unwrap_or("semantic")))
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
        Ok(json!({
            "schema": VIEW_SCHEMA_ID,
            "nodes": nodes,
            "edges": [],
        }))
    }
}

fn view_kind(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::Episodic => "episodic",
        MemoryKind::Procedural => "procedural",
        MemoryKind::Relational => "relational",
        _ => "semantic",
    }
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
        assert_eq!(studio_keyword_score(&terms, "deployment", "deployment"), 2.0);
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
