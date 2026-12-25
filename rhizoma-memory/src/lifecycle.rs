//! Write-path lifecycle helpers shared by the engine and the repository adapter.
//!
//! Every rule that turns a caller-provided record into the version that is
//! appended to the canonical store lives here, in one place:
//!
//! - scope and owner authorization (ADR-011) on every write;
//! - the injected clock stamping `updated_at` and `record_time` (ADR-005);
//! - the append-only provenance chain: a create attributes `Create`, a version
//!   append keeps the accumulated contributions and attributes `Update`, and a
//!   close (`Invalidate`/`Purge`) attributes its own operation;
//! - non-mutating invalidation through [`MemoryRecord::with_invalidation`].

use rhizoma_domain::{
    AgentId, Contribution, MemoryRecord, MemoryStatus, OpKind, Scope, ScopeAction, SourceRef,
    Timestamp,
};

use crate::error::{MemoryError, MemoryResult};

/// Enforces [`Scope::authorize`], returning the typed [`MemoryError::ScopeDenied`].
pub fn authorize(scope: &Scope, agent: &AgentId, action: ScopeAction) -> MemoryResult<()> {
    scope.authorize(agent, action).map_err(MemoryError::from)
}

/// Rejects a closed record on the open write path: closing a version has its
/// own attributed operations (`invalidate`, `delete`).
pub fn check_open(record: &MemoryRecord) -> MemoryResult<()> {
    if record.bi_temporal.invalidated_at.is_some() {
        return Err(MemoryError::Conflict(format!(
            "record {} carries an invalidation instant; use invalidate or delete to close a version",
            record.id
        )));
    }
    if matches!(
        record.status,
        MemoryStatus::Superseded | MemoryStatus::Purged
    ) {
        return Err(MemoryError::Conflict(format!(
            "record {} status {} is closed; use invalidate or delete to close a version",
            record.id,
            record.status.as_str()
        )));
    }
    Ok(())
}

/// Appends one attributed write to the record's provenance chain.
fn attribute(
    mut record: MemoryRecord,
    actor: &AgentId,
    at: Timestamp,
    operation: OpKind,
    source: Option<SourceRef>,
) -> MemoryRecord {
    record
        .provenance
        .contributions
        .push(Contribution::new(actor.clone(), at, operation, source));
    record
}

/// Prepares a brand-new record at `now`.
///
/// The actor must be authorized to write the record's scope and must own the
/// record (an agent never creates a record on behalf of another agent). The
/// injected clock stamps `updated_at` and `record_time`; `created_at` is kept
/// as provided so an importer can preserve the original instant, and a
/// `created_at` later than the clock is refused by [`MemoryRecord::validate`].
pub fn prepare_create(
    record: &MemoryRecord,
    actor: &AgentId,
    now: Timestamp,
) -> MemoryResult<MemoryRecord> {
    authorize(&record.scope, actor, ScopeAction::Write)?;
    if record.owner != *actor {
        return Err(MemoryError::ScopeDenied {
            agent: actor.to_string(),
            action: "create a record owned by another agent",
        });
    }
    check_open(record)?;

    let mut next = record.clone();
    next.updated_at = now;
    next.bi_temporal.record_time = now;
    let source = Some(next.provenance.source.clone());
    let next = attribute(next, actor, now, OpKind::Create, source);
    next.validate()?;
    Ok(next)
}

/// Prepares the next open version of `current` at `now`.
///
/// The actor must be authorized on both the current version's scope (no
/// takeover of another agent's record) and the new record's scope (no
/// visibility widening it is not permitted to make). The creation instant, the
/// owner, the kind and the accumulated provenance chain are immutable across
/// versions; the clock stamps `updated_at` and `record_time`.
pub fn prepare_update(
    current: &MemoryRecord,
    next: &MemoryRecord,
    actor: &AgentId,
    now: Timestamp,
) -> MemoryResult<MemoryRecord> {
    authorize(&current.scope, actor, ScopeAction::Write)?;
    authorize(&next.scope, actor, ScopeAction::Write)?;
    if next.owner != current.owner {
        return Err(MemoryError::Conflict(format!(
            "record {} owner may not change on a version append",
            current.id
        )));
    }
    if next.kind != current.kind {
        return Err(MemoryError::Conflict(format!(
            "record {} kind may not change on a version append",
            current.id
        )));
    }
    check_open(next)?;

    let mut record = next.clone();
    record.created_at = current.created_at;
    record.updated_at = now;
    record.bi_temporal.record_time = now;
    record.provenance = current.provenance.clone();
    let source = Some(record.provenance.source.clone());
    let record = attribute(record, actor, now, OpKind::Update, source);
    record.validate()?;
    Ok(record)
}

/// Builds the closing version of `current` at `at` through
/// [`MemoryRecord::with_invalidation`]: the previous state is left untouched so
/// history is never mutated in place. The closing version is recorded at `at`
/// on the record-time axis.
pub fn closing_version(current: &MemoryRecord, at: Timestamp) -> MemoryResult<MemoryRecord> {
    let mut next = current.with_invalidation(at)?;
    next.bi_temporal.record_time = at;
    if at > next.updated_at {
        next.updated_at = at;
    }
    next.validate()?;
    Ok(next)
}

/// Attributes a closing version (`OpKind::Invalidate` or `OpKind::Purge`).
pub fn attribute_closing(
    record: MemoryRecord,
    actor: &AgentId,
    at: Timestamp,
    operation: OpKind,
) -> MemoryResult<MemoryRecord> {
    let source = Some(record.provenance.source.clone());
    let record = attribute(record, actor, at, operation, source);
    record.validate()?;
    Ok(record)
}
