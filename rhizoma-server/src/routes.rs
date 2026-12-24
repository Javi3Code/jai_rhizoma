//! The service-layer route table: every path and method maps onto one service
//! call and one closed reply. The transport only parses the HTTP envelope,
//! enforces the security gates and serializes the returned reply.

use rhizoma_domain::MemoryRecord;
use serde_json::{Map, Value, json};

use crate::config::{
    ADMIN_APPLY_OPS, ADMIN_MUTATION_ROUTES, DEFAULT_CONTEXT_MAX_TOKENS,
    DEFAULT_EPISODE_LIMIT, DEFAULT_EXPLAIN_MAX_ITEMS, DEFAULT_SEARCH_TOP_K,
    GAIA_UNAVAILABLE_ADMIN_ERROR, GAIA_UNAVAILABLE_REASON, MAX_CONTEXT_MAX_TOKENS,
    MAX_EPISODE_FILTER_LENGTH, MAX_EPISODE_LIMIT, MAX_EPISODE_OFFSET, MAX_EXPLAIN_MAX_ITEMS,
    MAX_KEY_LENGTH, MAX_SEARCH_TOP_K, MAX_TRACE_LIMIT, ServerFacts,
};
use crate::error::ServerError;
use crate::params::{
    QueryParams, body_int, body_required_text, bounded_int, bounded_text, percent_decode,
};
use crate::state::AppState;
use crate::studio::studio_html;
use crate::studio_assets;
use crate::studio_assets::Asset;

/// One service-layer reply: the HTTP transport serializes it without deciding
/// anything.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    /// A JSON body with its status code.
    Json {
        /// HTTP status code.
        status: u16,
        /// JSON body.
        body: Value,
    },
    /// An HTML body with its status code.
    Html {
        /// HTTP status code.
        status: u16,
        /// HTML text.
        body: String,
    },
    /// A compiled-in static asset with its exact Content-Type.
    Asset {
        /// HTTP status code.
        status: u16,
        /// The exact Content-Type header value.
        content_type: &'static str,
        /// The embedded asset body.
        body: &'static str,
    },
}

impl Reply {
    /// A `200 OK` JSON reply.
    pub fn json(body: Value) -> Self {
        Self::Json { status: 200, body }
    }

    /// A `201 Created` JSON reply.
    pub fn created(body: Value) -> Self {
        Self::Json { status: 201, body }
    }

    /// A `200 OK` HTML reply.
    pub fn html(body: String) -> Self {
        Self::Html { status: 200, body }
    }

    /// A `200 OK` static asset reply carrying its exact Content-Type.
    pub fn asset(asset: Asset) -> Self {
        Self::Asset {
            status: 200,
            content_type: asset.content_type,
            body: asset.body,
        }
    }

    /// The reply's status code.
    pub fn status(&self) -> u16 {
        match self {
            Self::Json { status, .. }
            | Self::Html { status, .. }
            | Self::Asset { status, .. } => *status,
        }
    }
}

fn to_value<T: serde::Serialize>(value: T) -> Result<Value, ServerError> {
    serde_json::to_value(value).map_err(|error| ServerError::Internal(error.to_string()))
}

fn gaia_unavailable() -> Reply {
    Reply::json(json!({
        "available": false,
        "reason": GAIA_UNAVAILABLE_REASON,
    }))
}

/// The closed read-only GET route table (Studio checklist plus the REST reads).
pub fn dispatch_get(
    state: &AppState,
    path: &str,
    params: &QueryParams,
    facts: &ServerFacts,
) -> Result<Reply, ServerError> {
    if path == "/" {
        return Ok(Reply::html(studio_html()));
    }
    if let Some(asset) = studio_assets::asset(path) {
        return Ok(Reply::asset(asset));
    }
    if let Some(id) = path.strip_prefix("/api/records/") {
        let id = percent_decode(id, false);
        return Ok(Reply::json(to_value(state.get_record(&id)?)?));
    }
    if let Some(rest) = path.strip_prefix("/api/episodes/") {
        let id = percent_decode(rest, false);
        return Ok(Reply::json(state.episode(&id)?));
    }
    if let Some(rest) = path.strip_prefix("/api/provenance/") {
        let id = percent_decode(rest, false);
        return Ok(Reply::json(state.provenance(&id)?));
    }
    match path {
        "/api/search" => {
            let query = params.get("query").unwrap_or("");
            let top_k = bounded_int(
                params,
                "top_k",
                DEFAULT_SEARCH_TOP_K,
                MAX_SEARCH_TOP_K,
                1,
            )?;
            let result = state.search(query, top_k)?;
            Ok(Reply::json(to_value(result)?))
        }
        "/api/context" => {
            let query = params.get("query").unwrap_or("");
            let max_tokens = bounded_int(
                params,
                "max_tokens",
                DEFAULT_CONTEXT_MAX_TOKENS,
                MAX_CONTEXT_MAX_TOKENS,
                0,
            )?;
            Ok(Reply::json(state.context_preview(query, max_tokens)?))
        }
        "/api/config" => Ok(Reply::json(state.config_report(facts))),
        "/api/stats" => Ok(Reply::json(state.stats()?)),
        "/api/system" => Ok(Reply::json(state.system_report(facts)?)),
        "/api/graph" => Ok(Reply::json(state.graph()?)),
        "/api/episodes" => {
            let limit = bounded_int(
                params,
                "limit",
                DEFAULT_EPISODE_LIMIT,
                MAX_EPISODE_LIMIT,
                1,
            )?;
            let offset = bounded_int(params, "offset", 0, MAX_EPISODE_OFFSET, 0)?;
            let q = bounded_text(params, "q", MAX_EPISODE_FILTER_LENGTH)?;
            let tag = bounded_text(params, "tag", MAX_EPISODE_FILTER_LENGTH)?;
            let q = (!q.is_empty()).then_some(q.as_str());
            let tag = (!tag.is_empty()).then_some(tag.as_str());
            Ok(Reply::json(state.episodes(limit, offset, q, tag)?))
        }
        "/api/timeline" => Ok(Reply::json(state.timeline()?)),
        "/api/contradictions" => Ok(Reply::json(state.contradictions()?)),
        "/api/backups" => Ok(Reply::json(state.backups()?)),
        "/api/agent-network" => Ok(Reply::json(state.agent_network()?)),
        "/api/export/view" => Ok(Reply::json(state.export_view()?)),
        "/api/retrieval-explain" => {
            let query = params.get("query").unwrap_or("");
            let max_items = bounded_int(
                params,
                "max_items",
                DEFAULT_EXPLAIN_MAX_ITEMS,
                MAX_EXPLAIN_MAX_ITEMS,
                1,
            )?;
            Ok(Reply::json(state.retrieval_explain(query, max_items)?))
        }
        "/api/gaia/status" | "/api/gaia/review" | "/api/gaia/quarantine" => Ok(gaia_unavailable()),
        "/api/gaia/trace" => {
            let _limit = bounded_int(params, "limit", 20, MAX_TRACE_LIMIT, 1)?;
            Ok(gaia_unavailable())
        }
        "/api/gaia/decisions" => {
            let _limit = bounded_int(params, "limit", 50, MAX_TRACE_LIMIT, 1)?;
            Ok(gaia_unavailable())
        }
        "/api/gaia/comparison" => {
            let key = params.get("key").unwrap_or("");
            if key.trim().is_empty() {
                return Err(ServerError::BadRequest("missing key".to_string()));
            }
            if key.chars().count() > MAX_KEY_LENGTH {
                return Err(ServerError::BadRequest(format!(
                    "key is limited to {MAX_KEY_LENGTH} characters"
                )));
            }
            Ok(gaia_unavailable())
        }
        "/api/admin/gaia/preview" => {
            let op = params.get("op").unwrap_or("");
            if !ADMIN_APPLY_OPS.contains(&op) {
                return Err(ServerError::BadRequest(format!(
                    "op must be one of {}, got '{op}'",
                    ADMIN_APPLY_OPS.join(", ")
                )));
            }
            Ok(Reply::json(json!({
                "available": false,
                "reason": GAIA_UNAVAILABLE_REASON,
                "op": op,
                "preview": true,
                "store_mutated": false,
            })))
        }
        _ => Err(ServerError::NotFound(format!("no route: {path}"))),
    }
}

/// The POST route table; only reachable through the admin allowlist gate.
pub fn dispatch_post(
    state: &AppState,
    path: &str,
    body: &Map<String, Value>,
) -> Result<Reply, ServerError> {
    match path {
        "/api/records" => {
            let value = Value::Object(body.clone());
            let record: MemoryRecord = serde_json::from_value(value).map_err(|error| {
                ServerError::BadRequest(format!(
                    "request body must be a canonical memory record: {error}"
                ))
            })?;
            let write = state.write_record(record)?;
            let stored = to_value(&write.record)?;
            Ok(if write.created {
                Reply::created(stored)
            } else {
                Reply::json(stored)
            })
        }
        "/api/context" => {
            let query = body_required_text(body, "query")?;
            let max_tokens = body_int(
                body,
                "max_tokens",
                DEFAULT_CONTEXT_MAX_TOKENS,
                MAX_CONTEXT_MAX_TOKENS,
                0,
            )?;
            let top_k = body_int(
                body,
                "top_k",
                DEFAULT_SEARCH_TOP_K,
                MAX_SEARCH_TOP_K,
                1,
            )?;
            Ok(Reply::json(state.build_context(&query, max_tokens, top_k)?))
        }
        "/api/admin/gaia/apply" | "/api/admin/gaia/restore" => {
            Err(ServerError::Unavailable(
                GAIA_UNAVAILABLE_ADMIN_ERROR.to_string(),
            ))
        }
        _ => Err(ServerError::Forbidden(format!(
            "{path} is not an allowlisted admin mutation; allowed: {}",
            ADMIN_MUTATION_ROUTES.join(", ")
        ))),
    }
}
