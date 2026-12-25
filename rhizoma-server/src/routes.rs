//! The service-layer route table: every path and method maps onto one service
//! call and one closed reply. The transport only parses the HTTP envelope,
//! enforces the security gates and serializes the returned reply.
//!
//! **Export compatibility (FASE 8, ADR-012).** The audited Studio export route
//! stays `/api/export/view`; the roadmap's `/v1/export/view` is served as an
//! additive alias returning the same `rhizoma-view/1` document, and no audited
//! `/api/*` route is removed (`studio::EXPORT_COMPAT_NOTE`).

use rhizoma_domain::{AgentId, MemoryRecord};
use rhizoma_storage::{AgentRow, EnvelopeAuditRow, SharePermission, ShareRow, WorkspaceRow};
use serde_json::{Map, Value, json};

use crate::config::{
    ADMIN_APPLY_OPS, ADMIN_MUTATION_ROUTES, DEFAULT_CONTEXT_MAX_TOKENS,
    DEFAULT_EPISODE_LIMIT, DEFAULT_EXPLAIN_MAX_ITEMS, DEFAULT_SEARCH_TOP_K,
    GAIA_UNAVAILABLE_ADMIN_ERROR, MAX_CONTEXT_MAX_TOKENS, MAX_EPISODE_FILTER_LENGTH,
    MAX_EPISODE_LIMIT, MAX_EPISODE_OFFSET, MAX_EXPLAIN_MAX_ITEMS, MAX_KEY_LENGTH,
    MAX_RESTORE_KEYS, MAX_SEARCH_TOP_K, MAX_TRACE_LIMIT, ServerFacts,
};
use crate::error::ServerError;
use crate::params::{
    QueryParams, body_int, body_required_text, bounded_int, bounded_text, percent_decode,
};
use crate::multi_agent::MultiAgentService;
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

/// A validated agent id body or query value.
fn agent_value(raw: &str) -> Result<AgentId, ServerError> {
    AgentId::new(raw).map_err(|error| ServerError::BadRequest(format!("invalid agent id: {error}")))
}

/// A closed multi-agent permission name.
fn permission_value(raw: &str) -> Result<SharePermission, ServerError> {
    SharePermission::parse(raw).ok_or_else(|| {
        ServerError::BadRequest(format!(
            "permission must be one of read, write, share, admin, got {raw:?}"
        ))
    })
}

fn agent_json(row: &AgentRow) -> Value {
    json!({ "id": row.id, "created_at_ms": row.created_at_ms })
}

fn workspace_json(
    service: &MultiAgentService,
    row: &WorkspaceRow,
) -> Result<Value, ServerError> {
    Ok(json!({
        "id": row.id,
        "created_at_ms": row.created_at_ms,
        "members": service.workspace_members(&row.id)?,
        "records": service.workspace_records(&row.id)?,
    }))
}

fn share_json(row: &ShareRow) -> Value {
    json!({
        "record_id": row.record_id,
        "grantee": row.grantee,
        "permission": row.permission,
        "granted_by": row.granted_by,
        "granted_at_ms": row.granted_at_ms,
    })
}

fn envelope_audit_json(row: &EnvelopeAuditRow) -> Value {
    json!({
        "audit_id": row.audit_id,
        "sender": row.sender,
        "receiver": row.receiver,
        "action": row.action,
        "payload": serde_json::from_str::<Value>(&row.payload_json).unwrap_or(Value::Null),
        "provenance": serde_json::from_str::<Value>(&row.provenance_json).unwrap_or(Value::Null),
        "created_at_ms": row.created_at_ms,
    })
}

/// Adds the audited admin attribution to one applied operation report.
fn with_admin_note(mut report: Value, op: &str) -> Value {
    report["admin"] = json!({ "applied_via": "studio", "op": op });
    report
}

/// The strictly validated restore body: a non-empty bounded key list and/or a
/// backup path (the audit `_admin_restore` rules preserved verbatim).
fn restore_request(
    body: &Map<String, Value>,
) -> Result<(Option<Vec<String>>, Option<String>), ServerError> {
    let keys = match body.get("keys") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(ServerError::BadRequest(
                    "keys must be a non-empty list of memory ids".to_string(),
                ));
            }
            if items.len() > MAX_RESTORE_KEYS {
                return Err(ServerError::BadRequest(format!(
                    "keys carries more than {MAX_RESTORE_KEYS} ids"
                )));
            }
            let mut cleaned: Vec<String> = Vec::new();
            for item in items {
                let Value::String(key) = item else {
                    return Err(ServerError::BadRequest(
                        "every restore key must be a non-empty string".to_string(),
                    ));
                };
                if key.trim().is_empty() {
                    return Err(ServerError::BadRequest(
                        "every restore key must be a non-empty string".to_string(),
                    ));
                }
                if key.chars().count() > MAX_KEY_LENGTH {
                    return Err(ServerError::BadRequest(format!(
                        "restore keys are limited to {MAX_KEY_LENGTH} characters"
                    )));
                }
                if key.contains(['\0', '/', '\\']) {
                    return Err(ServerError::BadRequest(
                        "restore keys carry path characters; refused".to_string(),
                    ));
                }
                if !cleaned.contains(key) {
                    cleaned.push(key.clone());
                }
            }
            Some(cleaned)
        }
        Some(_) => {
            return Err(ServerError::BadRequest(
                "keys must be a non-empty list of memory ids".to_string(),
            ));
        }
    };
    let backup_path = match body.get("backup_path") {
        None | Some(Value::Null) => None,
        Some(Value::String(path)) => {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return Err(ServerError::BadRequest(
                    "backup_path must be a non-empty string".to_string(),
                ));
            }
            Some(trimmed.to_string())
        }
        Some(_) => {
            return Err(ServerError::BadRequest(
                "backup_path must be a string".to_string(),
            ));
        }
    };
    if keys.is_none() && backup_path.is_none() {
        return Err(ServerError::BadRequest(
            "keys must be a non-empty list of memory ids".to_string(),
        ));
    }
    Ok((keys, backup_path))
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
        if let Some(raw_agent) = params.get("agent") {
            let agent = agent_value(raw_agent)?;
            let record = state
                .multi_agent()
                .read_record(&agent, &id)?
                .ok_or_else(|| ServerError::NotFound(format!("unknown record: {id}")))?;
            return Ok(Reply::json(to_value(record)?));
        }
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
        "/api/agents" => {
            let service = state.multi_agent();
            let agents: Vec<Value> = service.list_agents()?.iter().map(agent_json).collect();
            Ok(Reply::json(json!({
                "count": agents.len(),
                "agents": agents,
            })))
        }
        "/api/workspaces" => {
            let filter = bounded_text(params, "workspace", MAX_KEY_LENGTH)?;
            let service = state.multi_agent();
            let mut rows = service.list_workspaces()?;
            if !filter.is_empty() {
                rows.retain(|row| row.id == filter);
            }
            let workspaces = rows
                .iter()
                .map(|row| workspace_json(&service, row))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Reply::json(json!({
                "count": workspaces.len(),
                "workspaces": workspaces,
            })))
        }
        "/api/shares" => {
            let record_filter = bounded_text(params, "record_id", MAX_KEY_LENGTH)?;
            let filter = (!record_filter.is_empty()).then_some(record_filter.as_str());
            let service = state.multi_agent();
            let shares: Vec<Value> = service.list_shares(filter)?.iter().map(share_json).collect();
            let envelopes: Vec<Value> = service
                .audit_log()?
                .iter()
                .map(envelope_audit_json)
                .collect();
            Ok(Reply::json(json!({
                "count": shares.len(),
                "shares": shares,
                "envelopes": envelopes,
            })))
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
        "/api/export/view" | "/v1/export/view" => Ok(Reply::json(state.export_view()?)),
        "/api/metrics" => Ok(Reply::json(state.metrics_export())),
        "/api/doctor" => Ok(Reply::json(state.doctor_report(facts)?)),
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
        "/api/retrieval-trace" => {
            let query = params.get("query").unwrap_or("");
            let max_items = bounded_int(
                params,
                "max_items",
                DEFAULT_EXPLAIN_MAX_ITEMS,
                MAX_EXPLAIN_MAX_ITEMS,
                1,
            )?;
            Ok(Reply::json(state.retrieval_trace(query, max_items)?))
        }
        "/api/gaia/status" => Ok(Reply::json(state.gaia_status_view()?)),
        "/api/gaia/review" => Ok(Reply::json(state.gaia_review_view()?)),
        "/api/gaia/quarantine" => Ok(Reply::json(state.gaia_quarantine_view()?)),
        "/api/gaia/trace" => {
            let limit = bounded_int(params, "limit", 20, MAX_TRACE_LIMIT, 1)?;
            Ok(Reply::json(state.gaia_trace_view(limit)?))
        }
        "/api/gaia/decisions" => {
            let limit = bounded_int(params, "limit", 50, MAX_TRACE_LIMIT, 1)?;
            Ok(Reply::json(state.gaia_decisions_view(limit)?))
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
            Ok(Reply::json(state.gaia_comparison_view(key)?))
        }
        "/api/admin/gaia/preview" => {
            let op = params.get("op").unwrap_or("");
            if !ADMIN_APPLY_OPS.contains(&op) {
                return Err(ServerError::BadRequest(format!(
                    "op must be one of {}, got '{op}'",
                    ADMIN_APPLY_OPS.join(", ")
                )));
            }
            Ok(Reply::json(state.gaia_preview_view(op)?))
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
        "/api/agents" => {
            let agent = agent_value(&body_required_text(body, "agent")?)?;
            let (row, created) = state.multi_agent().register_agent(&agent)?;
            let payload = json!({ "agent": agent_json(&row), "created": created });
            Ok(if created {
                Reply::created(payload)
            } else {
                Reply::json(payload)
            })
        }
        "/api/workspaces" => {
            let action = match body.get("action") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => Some(text.clone()),
                Some(_) => {
                    return Err(ServerError::BadRequest(
                        "action must be a string".to_string(),
                    ));
                }
            };
            match action.as_deref() {
                None | Some("create") => {
                    let workspace = body_required_text(body, "workspace")?;
                    let service = state.multi_agent();
                    let (row, created) = service.create_workspace(&workspace)?;
                    let payload = json!({
                        "workspace": workspace_json(&service, &row)?,
                        "created": created,
                    });
                    Ok(if created {
                        Reply::created(payload)
                    } else {
                        Reply::json(payload)
                    })
                }
                Some("add_member") => {
                    let workspace = body_required_text(body, "workspace")?;
                    let agent = agent_value(&body_required_text(body, "agent")?)?;
                    let service = state.multi_agent();
                    let added = service.add_member(&workspace, &agent)?;
                    let row = service
                        .list_workspaces()?
                        .into_iter()
                        .find(|row| row.id == workspace)
                        .ok_or_else(|| {
                            ServerError::NotFound(format!("unknown workspace: {workspace}"))
                        })?;
                    Ok(Reply::json(json!({
                        "workspace": workspace_json(&service, &row)?,
                        "added": added,
                    })))
                }
                Some(other) => Err(ServerError::BadRequest(format!(
                    "unknown workspaces action {other:?}; expected create or add_member"
                ))),
            }
        }
        "/api/shares" => {
            let action = body_required_text(body, "action")?;
            let service = state.multi_agent();
            match action.as_str() {
                "grant" => {
                    let actor = agent_value(&body_required_text(body, "by")?)?;
                    let record_id = body_required_text(body, "record_id")?;
                    let grantee = agent_value(&body_required_text(body, "grantee")?)?;
                    let permission = permission_value(&body_required_text(body, "permission")?)?;
                    let report = service.grant_share(&actor, &record_id, &grantee, permission)?;
                    let payload = json!({
                        "granted": report.granted,
                        "share": share_json(&report.share),
                        "record": to_value(report.record)?,
                    });
                    Ok(if report.granted {
                        Reply::created(payload)
                    } else {
                        Reply::json(payload)
                    })
                }
                "revoke" => {
                    let actor = agent_value(&body_required_text(body, "by")?)?;
                    let record_id = body_required_text(body, "record_id")?;
                    let grantee = agent_value(&body_required_text(body, "grantee")?)?;
                    let permission = permission_value(&body_required_text(body, "permission")?)?;
                    let revoked = service.revoke_share(&actor, &record_id, &grantee, permission)?;
                    Ok(Reply::json(json!({ "revoked": revoked })))
                }
                "transfer" => {
                    let actor = agent_value(&body_required_text(body, "by")?)?;
                    let record_id = body_required_text(body, "record_id")?;
                    let receiver = agent_value(&body_required_text(body, "to")?)?;
                    let workspace = match body.get("workspace") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(text)) if text.trim().is_empty() => None,
                        Some(Value::String(text)) => Some(text.trim().to_string()),
                        Some(_) => {
                            return Err(ServerError::BadRequest(
                                "workspace must be a string".to_string(),
                            ));
                        }
                    };
                    let report =
                        service.transfer(&actor, &record_id, &receiver, workspace.as_deref())?;
                    let payload = json!({
                        "envelope": to_value(&report.envelope)?,
                        "audit_inserted": report.audit_inserted,
                        "share_inserted": report.share_inserted,
                        "workspace_assigned": report.workspace_assigned,
                        "record": to_value(&report.record)?,
                    });
                    Ok(Reply::created(payload))
                }
                other => Err(ServerError::BadRequest(format!(
                    "unknown shares action {other:?}; expected grant, revoke or transfer"
                ))),
            }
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
        "/api/admin/gaia/apply" => {
            if !state.gaia_configured() {
                return Err(ServerError::Unavailable(
                    GAIA_UNAVAILABLE_ADMIN_ERROR.to_string(),
                ));
            }
            let op = body_required_text(body, "op")?;
            if !ADMIN_APPLY_OPS.contains(&op.as_str()) {
                return Err(ServerError::BadRequest(format!(
                    "op must be one of {}, got '{op}'",
                    ADMIN_APPLY_OPS.join(", ")
                )));
            }
            let report = state.gaia_apply(&op)?;
            Ok(Reply::json(with_admin_note(report, &op)))
        }
        "/api/admin/gaia/restore" => {
            if !state.gaia_configured() {
                return Err(ServerError::Unavailable(
                    GAIA_UNAVAILABLE_ADMIN_ERROR.to_string(),
                ));
            }
            let (keys, backup_path) = restore_request(body)?;
            Ok(Reply::json(state.gaia_restore(
                keys.as_deref(),
                backup_path.as_deref(),
            )?))
        }
        _ => Err(ServerError::Forbidden(format!(
            "{path} is not an allowlisted admin mutation; allowed: {}",
            ADMIN_MUTATION_ROUTES.join(", ")
        ))),
    }
}
