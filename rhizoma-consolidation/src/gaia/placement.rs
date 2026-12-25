//! The placement plan of `reorder`: deterministic by default, optionally
//! proposed by an injected model hook and validated against the contract.
//!
//! The caretaker never constructs a provider client: `complete` is injected,
//! validated and mapped back to the deterministic planner on any error,
//! unparseable output or invalid plan. The closed placement vocabulary is
//! `keep`, `archive`, `promote`, `merge`, `supersede`, `evict`; `merge` and
//! `supersede` name their `target` and are refused when it is missing, equal to
//! the entry id or outside the window.

use std::collections::BTreeMap;

use rhizoma_domain::MemoryRecord;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::gaia::error::GaiaResult;
use crate::gaia::retention;

/// Schema version of the placement plan document.
pub const PLACEMENT_PLAN_VERSION: u32 = 1;

/// The closed placement action vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementAction {
    /// Leave the record untouched.
    Keep,
    /// Mark the record archived (retention eviction, never a delete).
    Archive,
    /// Mark the record promoted.
    Promote,
    /// Fuse the record into `target` (logical supersession with provenance).
    Merge,
    /// Close the record as superseded by `target`.
    Supersede,
    /// Alias of `archive`: relocate to the archive layer.
    Evict,
}

impl PlacementAction {
    /// Closed serialized name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Archive => "archive",
            Self::Promote => "promote",
            Self::Merge => "merge",
            Self::Supersede => "supersede",
            Self::Evict => "evict",
        }
    }

    /// Parses the closed name.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "keep" => Some(Self::Keep),
            "archive" => Some(Self::Archive),
            "promote" => Some(Self::Promote),
            "merge" => Some(Self::Merge),
            "supersede" => Some(Self::Supersede),
            "evict" => Some(Self::Evict),
            _ => None,
        }
    }

    /// Whether the action needs a `target` record id.
    #[must_use]
    pub const fn needs_target(self) -> bool {
        matches!(self, Self::Merge | Self::Supersede)
    }
}

/// One placement entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementEntry {
    /// Record the entry decides on.
    pub id: String,
    /// Closed placement action.
    pub action: PlacementAction,
    /// Target record of `merge` and `supersede`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Reason the entry states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The placement plan document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementPlan {
    /// Plan schema version ([`PLACEMENT_PLAN_VERSION`]).
    pub version: u32,
    /// Ordered placement entries.
    pub entries: Vec<PlacementEntry>,
    /// Free-form summary the planner may carry.
    #[serde(default)]
    pub summary: BTreeMap<String, Value>,
}

/// Why a raw model output was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanRejection {
    /// The output is not a JSON placement plan document.
    Unparseable,
    /// The document parsed but violates the placement contract.
    Invalid,
}

/// The prompt sent to the optional injected model hook. It carries record ids,
/// content and metadata of the bounded window — the caller owns provider
/// configuration and `localOnly`.
pub fn plan_prompt(window: &[MemoryRecord]) -> GaiaResult<String> {
    let records: Vec<Value> = window
        .iter()
        .map(|record| {
            json!({
                "id": record.id.to_string(),
                "content": record.content,
                "kind": record.kind.as_str(),
                "importance": record.importance,
                "tags": record.tags.iter().cloned().collect::<Vec<String>>(),
                "created_at": record.created_at.millis(),
            })
        })
        .collect();
    let payload = serde_json::to_string(&json!({ "records": records }))
        .map_err(|error| crate::gaia::error::GaiaError::invalid(format!("plan prompt: {error}")))?;
    Ok(format!(
        "Decide the placement plan for these memory records. Return ONLY a JSON object \
         {{\"version\": 1, \"entries\": [...], \"summary\": {{...}}}} following the placement \
         plan contract (actions: keep, archive, promote, merge, supersede, evict; every entry \
         carries id, action and, for merge/supersede, target).\n{payload}"
    ))
}

/// Parses and validates a raw model output against the window's records.
pub fn parse_plan(raw: &str, window: &[MemoryRecord]) -> Result<PlacementPlan, PlanRejection> {
    let payload: Value = serde_json::from_str(raw).map_err(|_| PlanRejection::Unparseable)?;
    let Some(object) = payload.as_object() else {
        return Err(PlanRejection::Unparseable);
    };
    let version = object
        .get("version")
        .and_then(Value::as_u64)
        .ok_or(PlanRejection::Invalid)?;
    if version != u64::from(PLACEMENT_PLAN_VERSION) {
        return Err(PlanRejection::Invalid);
    }
    let Some(entries_value) = object.get("entries") else {
        return Err(PlanRejection::Invalid);
    };
    let Value::Array(raw_entries) = entries_value else {
        return Err(PlanRejection::Invalid);
    };
    let mut entries = Vec::with_capacity(raw_entries.len());
    for raw_entry in raw_entries {
        let Some(fields) = raw_entry.as_object() else {
            return Err(PlanRejection::Invalid);
        };
        let Some(id) = fields.get("id").and_then(Value::as_str) else {
            return Err(PlanRejection::Invalid);
        };
        let Some(action_raw) = fields.get("action").and_then(Value::as_str) else {
            return Err(PlanRejection::Invalid);
        };
        let Some(action) = PlacementAction::parse(action_raw) else {
            return Err(PlanRejection::Invalid);
        };
        let target = fields
            .get("target")
            .and_then(Value::as_str)
            .map(str::to_string);
        let reason = fields
            .get("reason")
            .and_then(Value::as_str)
            .map(str::to_string);
        entries.push(PlacementEntry {
            id: id.to_string(),
            action,
            target,
            reason,
        });
    }
    let plan = PlacementPlan {
        version: PLACEMENT_PLAN_VERSION,
        entries,
        summary: BTreeMap::new(),
    };
    validate_plan(&plan, window)?;
    Ok(plan)
}

/// Validates a placement plan against the window's records: every entry names
/// a distinct record of the window and every `merge`/`supersede` names a
/// distinct target of the window.
pub fn validate_plan(plan: &PlacementPlan, window: &[MemoryRecord]) -> Result<(), PlanRejection> {
    if plan.version != PLACEMENT_PLAN_VERSION {
        return Err(PlanRejection::Invalid);
    }
    let ids: Vec<String> = window.iter().map(|record| record.id.to_string()).collect();
    let mut seen: Vec<&str> = Vec::new();
    for entry in &plan.entries {
        if !ids.iter().any(|id| id == &entry.id) {
            return Err(PlanRejection::Invalid);
        }
        if seen.contains(&entry.id.as_str()) {
            return Err(PlanRejection::Invalid);
        }
        seen.push(entry.id.as_str());
        if entry.action.needs_target() {
            let Some(target) = entry.target.as_deref() else {
                return Err(PlanRejection::Invalid);
            };
            if target == entry.id || !ids.iter().any(|id| id == target) {
                return Err(PlanRejection::Invalid);
            }
        }
    }
    Ok(())
}

/// The deterministic placement plan over the window: retention archiving only,
/// so a re-run over unchanged data is a no-op.
#[must_use]
pub fn deterministic_plan(window: &[MemoryRecord], threshold: f64, now_ms: i64) -> PlacementPlan {
    let mut entries = Vec::with_capacity(window.len());
    for record in window {
        let score = retention::retention_score(record, now_ms);
        if retention::is_archived(record) {
            entries.push(PlacementEntry {
                id: record.id.to_string(),
                action: PlacementAction::Keep,
                target: None,
                reason: Some("already-archived".to_string()),
            });
        } else if score < threshold {
            entries.push(PlacementEntry {
                id: record.id.to_string(),
                action: PlacementAction::Archive,
                target: None,
                reason: Some("retention-low".to_string()),
            });
        } else {
            entries.push(PlacementEntry {
                id: record.id.to_string(),
                action: PlacementAction::Keep,
                target: None,
                reason: Some("retained".to_string()),
            });
        }
    }
    entries.sort_by(|left, right| left.id.cmp(&right.id));
    PlacementPlan {
        version: PLACEMENT_PLAN_VERSION,
        entries,
        summary: BTreeMap::new(),
    }
}
