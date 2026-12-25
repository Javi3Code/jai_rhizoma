//! The local multi-agent service (FASE 7 T3, ADR-011): agents, workspaces,
//! explicit share grants, visibility changes, attributed writes and the
//! audited A2A-equivalent envelope used to share or transfer records between
//! agents.
//!
//! **Enforcement lives in the storage query layer.** Every read goes through
//! [`Store::get_authorized`] / [`Store::list_authorized`] (the visibility x
//! share-grant predicate runs inside the SQL query), every write through
//! [`Store::put_authorized`], every delete through [`Store::delete_authorized`]
//! and every grant through [`Store::grant_share`]. This service never filters
//! records itself, so no surface (REST, CLI, MCP) can read around the
//! isolation.
//!
//! **Every write is attributed.** A create contributes `Create`, a version
//! append `Update`, a share grant, visibility change or transfer `Share`; the
//! contribution names the acting agent, the injected-clock instant and the
//! source, and the chain is append-only. The owner and kind of a record never
//! change on a version append.
//!
//! **A concurrent write is data, never a silent overwrite.** Callers that read
//! a version and write with that `seen_version` get a conflict record on the
//! additive `conflicts` table (the same table and `[{actor, counter, value}]`
//! JSON shape `rhizoma-sync` writes) carrying both competing versions when the
//! stored version moved on: the stored record is kept untouched and the
//! incoming content survives in the conflict row.

use std::sync::Arc;

use rhizoma_domain::{
    AgentId, Clock, Contribution, MemoryId, MemoryRecord, MemoryStatus, OpKind, RecordQuery, Scope,
    ScopeAction, Timestamp,
};
use rhizoma_storage::{
    AccessDecision, AccessError, AgentRow, EnvelopeAuditRow, SharePermission, ShareRow,
    StorageError, Store, WorkspaceRow,
};
use serde::Serialize;

use crate::envelope::{AgentEnvelope, EnvelopeAction, EnvelopeError, EnvelopePayload};
use crate::error::ServerError;

/// Maps one storage failure onto the closed server error shapes: an invalid
/// input is a 400, a version conflict a 409 and the rest stay storage errors.
fn map_storage(error: StorageError) -> ServerError {
    match error {
        StorageError::InvalidInput(message) => ServerError::BadRequest(message),
        StorageError::Conflict(message) => ServerError::Conflict(message),
        other => ServerError::Storage(other),
    }
}

fn map_access(error: AccessError) -> ServerError {
    match error {
        AccessError::Denied { agent, action } => {
            ServerError::Forbidden(format!("scope denied: agent {agent} may not {action}"))
        }
        AccessError::Storage(error) => map_storage(error),
    }
}

fn map_envelope(error: EnvelopeError) -> ServerError {
    match error {
        EnvelopeError::Json(message) => ServerError::Internal(message),
        other => ServerError::BadRequest(other.to_string()),
    }
}

/// One parsed record id: an invalid id is a loud 400.
fn memory_id(raw: &str) -> Result<MemoryId, ServerError> {
    MemoryId::new(raw)
        .map_err(|error| ServerError::BadRequest(format!("invalid memory id: {error}")))
}

/// Report of one share grant: whether the grant row was inserted, the grant
/// itself and the record version whose provenance now attributes the share.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShareGrantReport {
    /// Whether the grant row was inserted (`false` on an idempotent repeat).
    pub granted: bool,
    /// The persisted share grant row.
    pub share: ShareRow,
    /// The record version with the attributed `Share` contribution.
    pub record: MemoryRecord,
}

/// One competing version of a concurrent write, serialized with the exact
/// `rhizoma-sync` conflict shape (`{actor, counter, value}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConflictVersionView {
    /// Writer of the competing version.
    pub actor: String,
    /// Counter of the competing write.
    pub counter: u64,
    /// Written content.
    pub value: String,
}

/// Outcome of one attributed multi-agent write.
#[derive(Debug, Clone, PartialEq)]
pub enum WriteOutcome {
    /// The version was appended (or created); the record carries its attributed
    /// provenance chain.
    Written {
        /// The stored version (boxed: the enum stays small on the stack).
        record: Box<MemoryRecord>,
        /// Whether the write created a brand-new record.
        created: bool,
    },
    /// The write was concurrent with a newer stored version: a conflict record
    /// carries both competing versions and the stored record is untouched.
    Conflict {
        /// Record the conflict belongs to.
        record_id: String,
        /// Field in conflict (always `content`).
        field: &'static str,
        /// Both competing versions, deterministically ordered.
        versions: Vec<ConflictVersionView>,
    },
}

/// Report of one audited transfer.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferReport {
    /// The typed, validated, audited envelope.
    pub envelope: AgentEnvelope,
    /// Whether a new audit row was persisted (`false` on a repeat).
    pub audit_inserted: bool,
    /// Whether a new explicit write grant to the receiver was inserted.
    pub share_inserted: bool,
    /// Whether the record was assigned to the target workspace.
    pub workspace_assigned: bool,
    /// The record version with the attributed `Share` contribution.
    pub record: MemoryRecord,
}

/// The local multi-agent service: one shared store plus the injected clock.
#[derive(Clone)]
pub struct MultiAgentService {
    store: Arc<Store>,
    clock: Arc<dyn Clock>,
}

impl MultiAgentService {
    /// Builds the service over the canonical store and the injected clock.
    #[must_use]
    pub fn new(store: Arc<Store>, clock: Arc<dyn Clock>) -> Self {
        Self { store, clock }
    }

    /// The canonical store the service enforces over.
    #[must_use]
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// Registers an agent identity; returns the row and whether it was new.
    pub fn register_agent(&self, agent: &AgentId) -> Result<(AgentRow, bool), ServerError> {
        let at_ms = self.clock.now().millis();
        let created = self
            .store
            .register_agent(agent, at_ms)
            .map_err(map_storage)?;
        let row = self
            .store
            .agent(agent.as_str())
            .map_err(map_storage)?
            .ok_or_else(|| ServerError::Internal(format!("agent {} disappeared", agent)))?;
        Ok((row, created))
    }

    /// Every registered agent, ordered by id.
    pub fn list_agents(&self) -> Result<Vec<AgentRow>, ServerError> {
        self.store.agents().map_err(map_storage)
    }

    /// Creates a workspace; returns the row and whether it was new.
    pub fn create_workspace(
        &self,
        workspace_id: &str,
    ) -> Result<(WorkspaceRow, bool), ServerError> {
        let at_ms = self.clock.now().millis();
        let created = self
            .store
            .create_workspace(workspace_id, at_ms)
            .map_err(map_storage)?;
        let row = self
            .store
            .workspace(workspace_id)
            .map_err(map_storage)?
            .ok_or_else(|| {
                ServerError::Internal(format!("workspace {workspace_id} disappeared"))
            })?;
        Ok((row, created))
    }

    /// Every workspace, ordered by id.
    pub fn list_workspaces(&self) -> Result<Vec<WorkspaceRow>, ServerError> {
        self.store.workspaces().map_err(map_storage)
    }

    /// Adds a registered agent to an existing workspace (idempotent).
    pub fn add_member(&self, workspace_id: &str, agent: &AgentId) -> Result<bool, ServerError> {
        let at_ms = self.clock.now().millis();
        self.store
            .add_workspace_member(workspace_id, agent, at_ms)
            .map_err(map_storage)
    }

    /// Member agent ids of one workspace, ordered by id.
    pub fn workspace_members(&self, workspace_id: &str) -> Result<Vec<String>, ServerError> {
        self.store
            .workspace_members(workspace_id)
            .map_err(map_storage)
    }

    /// Assigns a record to a workspace (idempotent).
    pub fn assign_to_workspace(
        &self,
        workspace_id: &str,
        record_id: &str,
    ) -> Result<bool, ServerError> {
        let at_ms = self.clock.now().millis();
        self.store
            .assign_record_to_workspace(workspace_id, record_id, at_ms)
            .map_err(map_storage)
    }

    /// Record ids assigned to one workspace, ordered by id.
    pub fn workspace_records(&self, workspace_id: &str) -> Result<Vec<String>, ServerError> {
        self.store
            .workspace_records(workspace_id)
            .map_err(map_storage)
    }

    /// Explicit share grants, optionally filtered by record id.
    pub fn list_shares(&self, record_id: Option<&str>) -> Result<Vec<ShareRow>, ServerError> {
        self.store.shares(record_id).map_err(map_storage)
    }

    /// Every audited envelope row, ordered by audit id.
    pub fn audit_log(&self) -> Result<Vec<EnvelopeAuditRow>, ServerError> {
        self.store.envelope_audits().map_err(map_storage)
    }

    /// Reads one record only when the acting agent is authorized; an
    /// unauthorized record is `None`, indistinguishable from a missing one.
    pub fn read_record(
        &self,
        agent: &AgentId,
        record_id: &str,
    ) -> Result<Option<MemoryRecord>, ServerError> {
        let id = memory_id(record_id)?;
        self.store
            .get_authorized(agent, &id, None)
            .map_err(map_storage)
    }

    /// Lists the records the acting agent may read (the visibility x share
    /// predicate runs in the SQL query).
    pub fn list_records(
        &self,
        agent: &AgentId,
        query: &RecordQuery,
    ) -> Result<Vec<MemoryRecord>, ServerError> {
        self.store
            .list_authorized(agent, query)
            .map_err(map_storage)
    }

    /// Issues an explicit share grant on behalf of `actor` and attributes it as
    /// a `Share` contribution on the record's provenance chain.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::Forbidden`] with the closed
    /// `scope denied: agent A may not share` message when the actor does not
    /// hold the `Share` permission, and a loud 400 for unknown agents/records.
    pub fn grant_share(
        &self,
        actor: &AgentId,
        record_id: &str,
        grantee: &AgentId,
        permission: SharePermission,
    ) -> Result<ShareGrantReport, ServerError> {
        let now = self.clock.now();
        let granted = self
            .store
            .grant_share(record_id, grantee, permission, actor, now.millis())
            .map_err(map_access)?;
        let record = if granted {
            self.append_contribution(actor, record_id, OpKind::Share, now)?
        } else {
            self.read_record(actor, record_id)?
                .ok_or_else(|| ServerError::NotFound(format!("unknown record: {record_id}")))?
        };
        let share = self
            .store
            .shares(Some(record_id))
            .map_err(map_storage)?
            .into_iter()
            .find(|row| row.grantee == grantee.as_str() && row.permission == permission.as_str())
            .ok_or_else(|| {
                ServerError::Internal(format!("share row disappeared after grant on {record_id}"))
            })?;
        Ok(ShareGrantReport {
            granted,
            share,
            record,
        })
    }

    /// Revokes one explicit share grant on behalf of `actor`.
    pub fn revoke_share(
        &self,
        actor: &AgentId,
        record_id: &str,
        grantee: &AgentId,
        permission: SharePermission,
    ) -> Result<bool, ServerError> {
        self.store
            .revoke_share(record_id, grantee, permission, actor)
            .map_err(map_access)
    }

    /// Changes the visibility scope of a record: the actor must hold the
    /// `Share` permission, the previous versions stay in the append-only
    /// history and the new version attributes a `Share` contribution.
    pub fn set_visibility(
        &self,
        actor: &AgentId,
        record_id: &str,
        scope: Scope,
    ) -> Result<MemoryRecord, ServerError> {
        scope.validate().map_err(ServerError::Domain)?;
        let now = self.clock.now();
        match self
            .store
            .authorize_action(actor, record_id, ScopeAction::Share)
            .map_err(map_storage)?
        {
            Some(AccessDecision::Allowed) => {}
            Some(AccessDecision::Denied { action }) => {
                return Err(ServerError::Forbidden(format!(
                    "scope denied: agent {actor} may not {action}"
                )));
            }
            None => {
                return Err(ServerError::NotFound(format!(
                    "unknown record: {record_id}"
                )));
            }
        }
        let current = self
            .store
            .get(&memory_id(record_id)?, None)
            .map_err(map_storage)?
            .ok_or_else(|| ServerError::NotFound(format!("unknown record: {record_id}")))?;
        let mut next = current.clone();
        next.scope = scope;
        self.attribute_and_put(actor, &current, next, OpKind::Share, now)
    }

    /// Deletes (logical purge) a record on behalf of `actor`; the actor must
    /// hold the `Admin` permission. History is kept.
    pub fn delete_record(&self, agent: &AgentId, record_id: &str) -> Result<bool, ServerError> {
        let id = memory_id(record_id)?;
        let now = self.clock.now();
        self.store
            .delete_authorized(agent, &id, now)
            .map_err(map_access)
    }

    /// Writes a record on behalf of `agent` with attribution and conflict
    /// detection.
    ///
    /// A brand-new record requires the actor to own it and to be permitted to
    /// write its own scope. An update requires the `Write` permission on the
    /// existing record (baseline scope or an explicit share grant) and keeps the
    /// owner, the kind and the accumulated provenance chain. When
    /// `seen_version` names a stored version that is no longer current, the
    /// write is a concurrent write: both versions land on the `conflicts` table
    /// as data, the stored record is untouched and nothing is lost.
    pub fn write_record(
        &self,
        agent: &AgentId,
        record: MemoryRecord,
        seen_version: Option<i64>,
    ) -> Result<WriteOutcome, ServerError> {
        record.validate().map_err(ServerError::Domain)?;
        let now = self.clock.now();
        let id = record.id.clone();
        let current_version = self.store.record_version(&id).map_err(map_storage)?;

        let Some(version) = current_version else {
            let mut next = record;
            next.updated_at = now;
            next.bi_temporal.record_time = now;
            let source = Some(next.provenance.source.clone());
            next.provenance.contributions.push(Contribution::new(
                agent.clone(),
                now,
                OpKind::Create,
                source,
            ));
            next.validate().map_err(ServerError::Domain)?;
            self.store
                .put_authorized(agent, &next, ScopeAction::Write)
                .map_err(map_access)?;
            return Ok(WriteOutcome::Written {
                record: Box::new(next),
                created: true,
            });
        };

        // Authorize the write on the existing record before reading anything,
        // so a denied caller learns nothing about the record.
        match self
            .store
            .authorize_action(agent, id.as_str(), ScopeAction::Write)
            .map_err(map_storage)?
        {
            Some(AccessDecision::Allowed) => {}
            Some(AccessDecision::Denied { action }) => {
                return Err(ServerError::Forbidden(format!(
                    "scope denied: agent {agent} may not {action}"
                )));
            }
            None => return Err(ServerError::NotFound(format!("unknown record: {id}"))),
        }

        if let Some(seen) = seen_version {
            if seen != version {
                let current = self
                    .store
                    .get(&id, None)
                    .map_err(map_storage)?
                    .ok_or_else(|| ServerError::NotFound(format!("unknown record: {id}")))?;
                let local_actor = current
                    .provenance
                    .contributions
                    .last()
                    .map(|contribution| contribution.actor.to_string())
                    .unwrap_or_else(|| current.owner.to_string());
                let mut versions = vec![
                    ConflictVersionView {
                        actor: local_actor,
                        counter: u64::try_from(version).unwrap_or(0),
                        value: current.content.clone(),
                    },
                    ConflictVersionView {
                        actor: agent.to_string(),
                        counter: u64::try_from(seen.saturating_add(1)).unwrap_or(0),
                        value: record.content.clone(),
                    },
                ];
                versions.sort_by(|left, right| {
                    (left.counter, &left.actor).cmp(&(right.counter, &right.actor))
                });
                let versions_json = serde_json::to_string(&versions)
                    .map_err(|error| ServerError::Internal(error.to_string()))?;
                self.store
                    .upsert_conflict(id.as_str(), "content", &versions_json, now.millis())
                    .map_err(map_storage)?;
                return Ok(WriteOutcome::Conflict {
                    record_id: id.as_str().to_string(),
                    field: "content",
                    versions,
                });
            }
        }

        let current = self
            .store
            .get(&id, None)
            .map_err(map_storage)?
            .ok_or_else(|| ServerError::NotFound(format!("unknown record: {id}")))?;
        if record.owner != current.owner {
            return Err(ServerError::Conflict(format!(
                "record {id} owner may not change on a version append"
            )));
        }
        if record.kind != current.kind {
            return Err(ServerError::Conflict(format!(
                "record {id} kind may not change on a version append"
            )));
        }
        let mut next = record;
        next.created_at = current.created_at;
        let stored = self.attribute_and_put(agent, &current, next, OpKind::Update, now)?;
        Ok(WriteOutcome::Written {
            record: Box::new(stored),
            created: false,
        })
    }

    /// Transfers (or shares) a record with another agent through the typed,
    /// audited A2A-equivalent envelope (version 1).
    ///
    /// The actor must hold the `Share` permission on the record. The operation
    /// validates and persists the envelope on the `envelope_audit` table, grants
    /// the receiver an explicit `write` share, optionally moves the record to
    /// `target_workspace` (removing the previous assignment) and attributes a
    /// `Share` contribution on the record provenance. No network is involved.
    pub fn transfer(
        &self,
        actor: &AgentId,
        record_id: &str,
        receiver: &AgentId,
        target_workspace: Option<&str>,
    ) -> Result<TransferReport, ServerError> {
        let now = self.clock.now();
        let id = memory_id(record_id)?;
        match self
            .store
            .authorize_action(actor, record_id, ScopeAction::Share)
            .map_err(map_storage)?
        {
            Some(AccessDecision::Allowed) => {}
            Some(AccessDecision::Denied { action }) => {
                return Err(ServerError::Forbidden(format!(
                    "scope denied: agent {actor} may not {action}"
                )));
            }
            None => {
                return Err(ServerError::NotFound(format!(
                    "unknown record: {record_id}"
                )));
            }
        }
        if self
            .store
            .agent(receiver.as_str())
            .map_err(map_storage)?
            .is_none()
        {
            return Err(ServerError::BadRequest(format!(
                "unknown agent: {receiver}"
            )));
        }
        if let Some(workspace) = target_workspace {
            if self
                .store
                .workspace(workspace)
                .map_err(map_storage)?
                .is_none()
            {
                return Err(ServerError::BadRequest(format!(
                    "unknown workspace: {workspace}"
                )));
            }
        }
        let current = self
            .store
            .get(&id, None)
            .map_err(map_storage)?
            .ok_or_else(|| ServerError::NotFound(format!("unknown record: {record_id}")))?;
        let source_workspace = self.workspace_of(record_id)?;
        let audit_id = AgentEnvelope::derive_audit_id(
            actor,
            receiver,
            EnvelopeAction::Transfer,
            record_id,
            now.millis(),
        );
        let mut provenance = current.provenance.clone();
        let source = Some(provenance.source.clone());
        provenance
            .contributions
            .push(Contribution::new(actor.clone(), now, OpKind::Share, source));
        let payload = EnvelopePayload {
            record_id: record_id.to_string(),
            source_workspace,
            target_workspace: target_workspace.map(str::to_string),
            permission: Some(SharePermission::Write.as_str().to_string()),
        };
        let envelope = AgentEnvelope::new(
            audit_id,
            actor.clone(),
            receiver.clone(),
            EnvelopeAction::Transfer,
            payload,
            provenance,
            now.millis(),
        )
        .map_err(map_envelope)?;
        let audit_row = EnvelopeAuditRow {
            audit_id: envelope.audit_id.clone(),
            sender: actor.to_string(),
            receiver: receiver.to_string(),
            action: envelope.action.as_str().to_string(),
            payload_json: serde_json::to_string(&envelope.payload)
                .map_err(|error| ServerError::Internal(error.to_string()))?,
            provenance_json: serde_json::to_string(&envelope.provenance)
                .map_err(|error| ServerError::Internal(error.to_string()))?,
            created_at_ms: now.millis(),
        };
        let audit_inserted = self
            .store
            .record_envelope_audit(&audit_row)
            .map_err(map_storage)?;
        let share_inserted = self
            .store
            .grant_share(
                record_id,
                receiver,
                SharePermission::Write,
                actor,
                now.millis(),
            )
            .map_err(map_access)?;
        let workspace_assigned = match target_workspace {
            Some(workspace) => {
                if let Some(previous) = &envelope.payload.source_workspace {
                    if previous != workspace {
                        self.store
                            .remove_record_from_workspace(previous, record_id)
                            .map_err(map_storage)?;
                    }
                }
                self.store
                    .assign_record_to_workspace(workspace, record_id, now.millis())
                    .map_err(map_storage)?
            }
            None => false,
        };
        let record = if audit_inserted || share_inserted {
            self.append_contribution(actor, record_id, OpKind::Share, now)?
        } else {
            current
        };
        Ok(TransferReport {
            envelope,
            audit_inserted,
            share_inserted,
            workspace_assigned,
            record,
        })
    }

    /// The first workspace (ordered by id) the record is assigned to, when any.
    fn workspace_of(&self, record_id: &str) -> Result<Option<String>, ServerError> {
        for workspace in self.store.workspaces().map_err(map_storage)? {
            let records = self
                .store
                .workspace_records(&workspace.id)
                .map_err(map_storage)?;
            if records.iter().any(|candidate| candidate == record_id) {
                return Ok(Some(workspace.id));
            }
        }
        Ok(None)
    }

    /// Appends one attributed contribution to the current open record version.
    fn append_contribution(
        &self,
        actor: &AgentId,
        record_id: &str,
        operation: OpKind,
        at: Timestamp,
    ) -> Result<MemoryRecord, ServerError> {
        let current = self
            .read_record(actor, record_id)?
            .ok_or_else(|| ServerError::NotFound(format!("unknown record: {record_id}")))?;
        let next = current.clone();
        self.attribute_and_put(actor, &current, next, operation, at)
    }

    /// Stamps and attributes the next open version of `current` and appends it
    /// through the authorized write path, enforcing the same invariants the
    /// memory engine's lifecycle helpers enforce: the current record must be
    /// open, the version timestamp strictly increases, the accumulated
    /// provenance chain is kept and the new contribution is attributed to the
    /// acting agent.
    fn attribute_and_put(
        &self,
        actor: &AgentId,
        current: &MemoryRecord,
        mut next: MemoryRecord,
        operation: OpKind,
        at: Timestamp,
    ) -> Result<MemoryRecord, ServerError> {
        if current.bi_temporal.invalidated_at.is_some()
            || matches!(
                current.status,
                MemoryStatus::Superseded | MemoryStatus::Purged
            )
        {
            return Err(ServerError::Conflict(format!(
                "record {} is closed; use a fresh record to write again",
                current.id
            )));
        }
        let next_ms = at
            .millis()
            .max(current.bi_temporal.record_time.millis().saturating_add(1));
        let next_at = Timestamp::from_millis(next_ms).map_err(ServerError::Domain)?;
        next.updated_at = next_at;
        next.bi_temporal.record_time = next_at;
        next.provenance = current.provenance.clone();
        let source = Some(next.provenance.source.clone());
        next.provenance.contributions.push(Contribution::new(
            actor.clone(),
            next_at,
            operation,
            source,
        ));
        next.validate().map_err(ServerError::Domain)?;
        self.store
            .put_authorized(actor, &next, ScopeAction::Write)
            .map_err(map_access)?;
        Ok(next)
    }
}
