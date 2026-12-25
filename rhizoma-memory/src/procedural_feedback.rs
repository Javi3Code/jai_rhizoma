//! Procedural memory and success feedback (T34, S7), migrated from the audited
//! `memory_procedural.py`, plus the bounded outcome proposals and revision
//! suggestions over the canonical memory record.
//!
//! What this is: the "how to do it" surface — the procedures a being has
//! learned, each an ordered list of steps and a running record of how often it
//! worked. It is a pure-data module: two validated values ([`Step`],
//! [`Procedure`]) and a handful of pure deterministic functions over slices of
//! the procedure record.
//!
//! **Inert by default.** Nothing in the default retrieval path calls this
//! module; it is explicit curation only, reads no environment knob and never
//! reads the system clock. Every time-aware function takes the injected
//! [`Timestamp`].
//!
//! **The records.**
//!
//! - [`Step`]: an explicit integer `order` (never derived from position),
//!   a non-empty `instruction` and an optional non-empty `tool` name.
//! - [`Procedure`]: non-empty `id` and `name`, a non-empty sequence of steps
//!   with unique `order` values kept in the caller's tuple order, optional
//!   non-empty `tags`, optional `created_at`, non-negative `successes` and
//!   `failures` counters and an optional `last_outcome_at` stamped by the most
//!   recent recorded trial.
//!
//! Every violation is a loud [`MemoryError::Configuration`]; nothing is
//! silently coerced.
//!
//! **The functions.**
//!
//! - [`record_outcome`]: bumps `successes` or `failures` by exactly one and
//!   stamps `last_outcome_at` with the injected `now`. Not idempotent — every
//!   call is one trial. An unknown id, a duplicate id in the input and a blank
//!   id each refuse loudly naming the id.
//! - [`success_rate`]: `successes / (successes + failures)`, and exactly `0.0`
//!   when there are no trials (an untried procedure is not a perfect one).
//! - [`rank_procedures`]: deterministic relevance — overlap count of distinct
//!   query tokens with the procedure's name, tags and step instructions
//!   (lowercase `[a-z0-9_]+` tokens minus the documented stopword list), total
//!   order overlap desc, success rate desc, id asc. Zero-overlap procedures are
//!   never filtered out. `limit` truncates the ranked result.
//! - [`ProcedureMemory`]: an immutable container over procedures; `add` returns
//!   a new container and refuses duplicate ids, `record_outcome` returns a new
//!   container through the pure function, `rank` and `best` delegate to
//!   [`rank_procedures`], and nothing is ever deleted.
//!
//! **Memory-engine integration.** A kind-C [`MemoryRecord`] maps onto a
//! [`Procedure`] through [`Procedure::from_record`]; [`propose_record_outcome`]
//! turns one trial into a bounded, reversible, provenance-preserving confidence
//! and importance proposal ([`OutcomeProposal`]) that the caller may apply or
//! revert exactly; and [`suggest_revisions`] derives deterministic procedure
//! revision suggestions from the recorded failure counters. None of these
//! mutates a record implicitly and none needs a model.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use rhizoma_domain::{
    KindBody, MemoryId, MemoryKind, MemoryRecord, Provenance, Timestamp,
};
use serde::{Deserialize, Serialize};

use crate::error::{MemoryError, MemoryResult};

/// Default bounded confidence step of an outcome proposal (stated prior).
pub const DEFAULT_CONFIDENCE_STEP: f64 = 0.05;

/// Default bounded importance step of an outcome proposal (stated prior).
pub const DEFAULT_IMPORTANCE_STEP: f64 = 0.05;

/// Default minimum trials before a procedure revision is suggested.
pub const DEFAULT_REVISION_MIN_TRIALS: u64 = 3;

/// Default minimum success rate below which a revision is suggested.
pub const DEFAULT_REVISION_MIN_SUCCESS_RATE: f64 = 0.5;

/// The audited tokenisation convention: lowercase alphanumeric tokens (plus
/// `_`) minus the small English/Spanish stopword list.
const STOPWORDS: [&str; 59] = [
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "without", "how",
    "what", "why", "when", "is", "are", "was", "were", "be", "been", "it", "its", "this",
    "that", "these", "those", "from", "by", "as", "at", "de", "la", "el", "los", "las",
    "un", "una", "unos", "unas", "y", "o", "que", "como", "para", "con", "sin", "por",
    "en", "al", "del", "se", "su", "sus", "es", "son", "fue", "era",
];

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::Configuration(message.into())
}

fn is_stopword(token: &str) -> bool {
    STOPWORDS.contains(&token)
}

/// The documented tokenizer: lowercase alphanumeric tokens (plus `_`) minus the
/// stopword list.
fn tokens(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    let mut out = Vec::new();
    let mut current = String::new();
    for character in lowered.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            current.push(character);
        } else if !current.is_empty() {
            let token = std::mem::take(&mut current);
            if !is_stopword(&token) {
                out.push(token);
            }
        }
    }
    if !current.is_empty() && !is_stopword(&current) {
        out.push(current);
    }
    out
}

/// One ordered step of a procedure: explicit position, instruction, optional tool.
///
/// `order` is the documented explicit-position approach: an integer field,
/// never derived from the sequence position and unique within its procedure
/// (validated at [`Procedure`] construction). Fields are private: a validated
/// value is never rewritten behind another caller's back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    order: i64,
    instruction: String,
    tool: Option<String>,
}

impl Step {
    /// Builds a step, refusing a blank instruction.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `instruction` is blank.
    pub fn new(order: i64, instruction: impl Into<String>) -> MemoryResult<Self> {
        let instruction = instruction.into();
        if instruction.trim().is_empty() {
            return Err(invalid(format!(
                "Step instruction must be a non-empty string, got {instruction:?}"
            )));
        }
        Ok(Self {
            order,
            instruction,
            tool: None,
        })
    }

    /// Sets the optional tool/skill name, refusing a blank name.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `tool` is blank.
    pub fn with_tool(mut self, tool: impl Into<String>) -> MemoryResult<Self> {
        let tool = tool.into();
        if tool.trim().is_empty() {
            return Err(invalid(format!(
                "Step tool must be a non-empty string or None, got {tool:?}"
            )));
        }
        self.tool = Some(tool);
        Ok(self)
    }

    /// The explicit position of the step inside its procedure.
    pub fn order(&self) -> i64 {
        self.order
    }

    /// The non-empty step instruction.
    pub fn instruction(&self) -> &str {
        &self.instruction
    }

    /// The optional tool/skill name.
    pub fn tool(&self) -> Option<&str> {
        self.tool.as_deref()
    }
}

/// One procedure record: identity, ordered steps and success feedback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Procedure {
    id: String,
    name: String,
    steps: Vec<Step>,
    tags: Vec<String>,
    created_at: Option<Timestamp>,
    successes: u64,
    failures: u64,
    last_outcome_at: Option<Timestamp>,
}

impl Procedure {
    /// Builds a procedure record with no tags, no stamps and zero trials.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when the id or name is blank,
    /// the steps are empty, or two steps share the same `order`.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        steps: Vec<Step>,
    ) -> MemoryResult<Self> {
        let id = id.into();
        let name = name.into();
        if id.trim().is_empty() {
            return Err(invalid(format!(
                "Procedure id must be a non-empty string, got {id:?}"
            )));
        }
        if name.trim().is_empty() {
            return Err(invalid(format!(
                "Procedure name must be a non-empty string, got {name:?}"
            )));
        }
        validate_steps(&steps)?;
        Ok(Self {
            id,
            name,
            steps,
            tags: Vec::new(),
            created_at: None,
            successes: 0,
            failures: 0,
            last_outcome_at: None,
        })
    }

    /// Sets the tags, refusing any blank tag.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when any tag is blank.
    pub fn with_tags(mut self, tags: Vec<String>) -> MemoryResult<Self> {
        if tags.iter().any(|tag| tag.trim().is_empty()) {
            return Err(invalid(format!(
                "Procedure tags must be a tuple of non-empty strings, got {tags:?}"
            )));
        }
        self.tags = tags;
        Ok(self)
    }

    /// Sets the creation instant.
    pub fn with_created_at(mut self, created_at: Timestamp) -> Self {
        self.created_at = Some(created_at);
        self
    }

    /// Sets the recorded trial counters.
    pub fn with_counters(mut self, successes: u64, failures: u64) -> Self {
        self.successes = successes;
        self.failures = failures;
        self
    }

    /// Sets the last outcome stamp.
    pub fn with_last_outcome_at(mut self, last_outcome_at: Timestamp) -> Self {
        self.last_outcome_at = Some(last_outcome_at);
        self
    }

    /// The procedure identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The procedure name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The ordered steps, kept in the sequence the caller wrote.
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// The tags.
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    /// The creation instant, when recorded.
    pub fn created_at(&self) -> Option<Timestamp> {
        self.created_at
    }

    /// Number of recorded successful trials.
    pub fn successes(&self) -> u64 {
        self.successes
    }

    /// Number of recorded failed trials.
    pub fn failures(&self) -> u64 {
        self.failures
    }

    /// Instant stamped by the most recent recorded trial, when any.
    pub fn last_outcome_at(&self) -> Option<Timestamp> {
        self.last_outcome_at
    }

    /// Maps a kind-C [`MemoryRecord`] onto a procedure record.
    ///
    /// The record's content becomes the procedure name, its `Procedural` steps
    /// become ordered steps (`1..=n`, keeping the body's step order), its tags
    /// become the procedure tags and its creation instant becomes `created_at`.
    /// The record carries no trial counters, so they start at zero.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when the record is not a
    /// `Procedural` record or a body step is blank.
    pub fn from_record(record: &MemoryRecord) -> MemoryResult<Self> {
        if record.kind != MemoryKind::Procedural {
            return Err(invalid(format!(
                "Procedure::from_record needs a Procedural record, got {}",
                record.kind.as_str()
            )));
        }
        let KindBody::Procedural(body) = &record.body else {
            return Err(invalid(format!(
                "Procedure::from_record needs a Procedural body, got {}",
                record.body.variant_name()
            )));
        };
        let mut steps = Vec::with_capacity(body.steps.len());
        for (position, instruction) in body.steps.iter().enumerate() {
            let order = i64::try_from(position + 1).map_err(|_| {
                invalid("Procedure::from_record step count exceeds the supported range")
            })?;
            steps.push(Step::new(order, instruction.clone())?);
        }
        let procedure = Self::new(record.id.to_string(), record.content.clone(), steps)?;
        let tags: Vec<String> = record.tags.iter().cloned().collect();
        Ok(procedure
            .with_tags(tags)?
            .with_created_at(record.created_at))
    }
}

fn validate_steps(steps: &[Step]) -> MemoryResult<()> {
    if steps.is_empty() {
        return Err(invalid(
            "Procedure steps must be a non-empty tuple of Step, got []",
        ));
    }
    let mut seen_orders: BTreeSet<i64> = BTreeSet::new();
    for step in steps {
        if !seen_orders.insert(step.order()) {
            return Err(invalid(format!(
                "Procedure steps must have unique order values, got duplicate order {}",
                step.order()
            )));
        }
    }
    Ok(())
}

/// Records one trial on the unique procedure carrying `procedure_id`.
///
/// `success` bumps `successes` by exactly one, a failure bumps `failures` by
/// exactly one, and `last_outcome_at` takes the injected `now`. Not idempotent
/// — every call is one trial. The input is never mutated and the result keeps
/// every other procedure by value and position.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] naming the id when `procedure_id` is
/// blank, unknown, or duplicated in the input.
pub fn record_outcome(
    procedures: &[Procedure],
    procedure_id: &str,
    success: bool,
    now: Timestamp,
) -> MemoryResult<Vec<Procedure>> {
    if procedure_id.trim().is_empty() {
        return Err(invalid(format!(
            "record_outcome: procedure_id must be a non-empty string, got {procedure_id:?}"
        )));
    }
    let mut matched: Option<usize> = None;
    let mut matches = 0usize;
    for (position, item) in procedures.iter().enumerate() {
        if item.id() == procedure_id {
            matched = Some(position);
            matches += 1;
        }
    }
    if matches == 0 {
        return Err(invalid(format!(
            "record_outcome: unknown procedure id {procedure_id:?}"
        )));
    }
    if matches > 1 {
        return Err(invalid(format!(
            "record_outcome: duplicate procedure id {procedure_id:?}; procedure ids must be unique"
        )));
    }
    let Some(position) = matched else {
        return Err(invalid(format!(
            "record_outcome: unknown procedure id {procedure_id:?}"
        )));
    };
    let mut updated = procedures.to_vec();
    let target = &mut updated[position];
    if success {
        target.successes = target.successes.checked_add(1).ok_or_else(|| {
            invalid("record_outcome: procedure successes overflowed")
        })?;
    } else {
        target.failures = target.failures.checked_add(1).ok_or_else(|| {
            invalid("record_outcome: procedure failures overflowed")
        })?;
    }
    target.last_outcome_at = Some(now);
    Ok(updated)
}

/// `successes / (successes + failures)`, and exactly `0.0` with no trials.
///
/// An untried procedure is not a perfect one: the boundary is `0.0`, never
/// `1.0` or `None`, so a ranking tie-break can compare it without a special
/// case.
pub fn success_rate(procedure: &Procedure) -> f64 {
    let trials = procedure.successes as f64 + procedure.failures as f64;
    if trials == 0.0 {
        0.0
    } else {
        procedure.successes as f64 / trials
    }
}

fn procedure_tokens(procedure: &Procedure) -> BTreeSet<String> {
    let mut out: BTreeSet<String> = BTreeSet::new();
    for part in std::iter::once(procedure.name())
        .chain(procedure.tags().iter().map(String::as_str))
        .chain(procedure.steps().iter().map(Step::instruction))
    {
        for token in tokens(part) {
            out.insert(token);
        }
    }
    out
}

/// Deterministic relevance over keyword overlap, by one total order.
///
/// A procedure's score is the number of distinct query tokens appearing in its
/// name, tags and step instructions. The total order is overlap count desc,
/// then `success_rate` desc, then id asc, so two insertion orders cannot
/// disagree. Zero-overlap procedures are never filtered out; `query = None`
/// ranks purely by the tie-breaks. `limit` truncates the ranked result.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `query` is `Some` but blank.
pub fn rank_procedures(
    procedures: &[Procedure],
    query: Option<&str>,
    limit: Option<usize>,
) -> MemoryResult<Vec<Procedure>> {
    if let Some(text) = query {
        if text.trim().is_empty() {
            return Err(invalid(format!(
                "rank_procedures needs a non-empty query string or None, got {text:?}"
            )));
        }
    }
    let query_tokens: BTreeSet<String> = query
        .map(|text| tokens(text).into_iter().collect())
        .unwrap_or_default();
    let mut scored: Vec<(usize, f64, &Procedure)> = procedures
        .iter()
        .map(|item| {
            let overlap = if query_tokens.is_empty() {
                0
            } else {
                query_tokens.intersection(&procedure_tokens(item)).count()
            };
            (overlap, success_rate(item), item)
        })
        .collect();
    scored.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| right.1.partial_cmp(&left.1).unwrap_or(Ordering::Equal))
            .then_with(|| left.2.id().cmp(right.2.id()))
    });
    let mut ranked: Vec<Procedure> = scored
        .into_iter()
        .map(|(_, _, procedure)| procedure.clone())
        .collect();
    if let Some(limit) = limit {
        ranked.truncate(limit);
    }
    Ok(ranked)
}

/// An immutable container of procedures: the explicit curation surface.
///
/// The constructor and [`ProcedureMemory::add`] refuse duplicate ids because an
/// ambiguous id is exactly what the feedback surface refuses to act on.
/// Nothing is ever deleted: curation changes a counter and the container keeps
/// every procedure it was given.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProcedureMemory {
    procedures: Vec<Procedure>,
}

impl ProcedureMemory {
    /// Builds a container, refusing duplicate procedure ids.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when two procedures share an id.
    pub fn new(procedures: Vec<Procedure>) -> MemoryResult<Self> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for procedure in &procedures {
            if !seen.insert(procedure.id()) {
                return Err(invalid(format!(
                    "duplicate procedure id {:?}; procedure ids must be unique",
                    procedure.id()
                )));
            }
        }
        Ok(Self { procedures })
    }

    /// The empty container.
    pub fn empty() -> Self {
        Self::default()
    }

    /// The procedures, in insertion order.
    pub fn procedures(&self) -> &[Procedure] {
        &self.procedures
    }

    /// Number of procedures in the container.
    pub fn len(&self) -> usize {
        self.procedures.len()
    }

    /// Whether the container holds no procedures.
    pub fn is_empty(&self) -> bool {
        self.procedures.is_empty()
    }

    /// A new container with `procedure` appended; duplicate ids refuse.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when the id already exists.
    pub fn add(&self, procedure: Procedure) -> MemoryResult<Self> {
        if self
            .procedures
            .iter()
            .any(|item| item.id() == procedure.id())
        {
            return Err(invalid(format!(
                "duplicate procedure id {:?}; procedure ids must be unique",
                procedure.id()
            )));
        }
        let mut procedures = self.procedures.clone();
        procedures.push(procedure);
        Ok(Self { procedures })
    }

    /// A new container with one trial recorded through the pure function.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when the id is unknown or blank.
    pub fn record_outcome(
        &self,
        procedure_id: &str,
        success: bool,
        now: Timestamp,
    ) -> MemoryResult<Self> {
        let procedures = record_outcome(&self.procedures, procedure_id, success, now)?;
        Ok(Self { procedures })
    }

    /// The relevance surface: the documented total order over the procedures.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `query` is `Some` but blank.
    pub fn rank(
        &self,
        query: Option<&str>,
        limit: Option<usize>,
    ) -> MemoryResult<Vec<Procedure>> {
        rank_procedures(&self.procedures, query, limit)
    }

    /// The top of the ranking, or `None` when the container is empty.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `query` is `Some` but blank.
    pub fn best(&self, query: Option<&str>) -> MemoryResult<Option<Procedure>> {
        Ok(rank_procedures(&self.procedures, query, Some(1))?
            .into_iter()
            .next())
    }

    /// Deterministic procedure revision suggestions over this container.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `config` is out of contract.
    pub fn revision_suggestions(
        &self,
        config: &RevisionConfig,
    ) -> MemoryResult<Vec<RevisionSuggestion>> {
        suggest_revisions(&self.procedures, config)
    }
}

/// Bounded-step knobs of an outcome proposal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OutcomeConfig {
    /// Step applied to a record's confidence on a trial, within `[0.0, 1.0]`.
    pub confidence_step: f64,
    /// Step applied to a record's importance on a trial, within `[0.0, 1.0]`.
    pub importance_step: f64,
}

impl Default for OutcomeConfig {
    fn default() -> Self {
        Self {
            confidence_step: DEFAULT_CONFIDENCE_STEP,
            importance_step: DEFAULT_IMPORTANCE_STEP,
        }
    }
}

impl OutcomeConfig {
    /// Builds and validates an outcome-proposal configuration.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when a step is not finite or
    /// outside `[0.0, 1.0]`.
    pub fn new(confidence_step: f64, importance_step: f64) -> MemoryResult<Self> {
        let config = Self {
            confidence_step,
            importance_step,
        };
        config.validate()?;
        Ok(config)
    }

    /// Rejects non-finite or out-of-range steps.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] naming the invalid step.
    pub fn validate(&self) -> MemoryResult<()> {
        if !self.confidence_step.is_finite() || !(0.0..=1.0).contains(&self.confidence_step) {
            return Err(invalid(format!(
                "OutcomeConfig confidence_step must be a finite number within [0.0, 1.0], got {:?}",
                self.confidence_step
            )));
        }
        if !self.importance_step.is_finite() || !(0.0..=1.0).contains(&self.importance_step) {
            return Err(invalid(format!(
                "OutcomeConfig importance_step must be a finite number within [0.0, 1.0], got {:?}",
                self.importance_step
            )));
        }
        Ok(())
    }
}

/// A bounded, reversible confidence/importance proposal for one record trial.
///
/// The proposal keeps the before and after scores and the record's provenance,
/// so [`OutcomeProposal::apply`] and [`OutcomeProposal::revert`] are exact
/// inverses and a record's provenance chain is never rewritten.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutcomeProposal {
    /// Record the proposal targets.
    pub record_id: MemoryId,
    /// Whether the trial succeeded.
    pub success: bool,
    /// Injected instant of the trial.
    pub at: Timestamp,
    /// Confidence before the trial.
    pub confidence_before: f64,
    /// Proposed confidence after the trial.
    pub confidence_after: f64,
    /// Importance before the trial.
    pub importance_before: f64,
    /// Proposed importance after the trial.
    pub importance_after: f64,
    /// Provenance the proposal was derived against, kept unchanged.
    pub provenance: Provenance,
}

impl OutcomeProposal {
    /// Applies the proposed scores to `record`, keeping provenance untouched.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `record` is not the target
    /// the proposal was derived from or its provenance changed, and propagates
    /// any domain validation failure.
    pub fn apply(&self, record: &MemoryRecord) -> MemoryResult<MemoryRecord> {
        self.check_target(record)?;
        let mut next = record.clone();
        next.confidence = self.confidence_after;
        next.importance = self.importance_after;
        next.validate()?;
        Ok(next)
    }

    /// Reverts the proposal, restoring the exact before scores.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `record` is not the target
    /// the proposal was derived from or its provenance changed, and propagates
    /// any domain validation failure.
    pub fn revert(&self, record: &MemoryRecord) -> MemoryResult<MemoryRecord> {
        self.check_target(record)?;
        let mut previous = record.clone();
        previous.confidence = self.confidence_before;
        previous.importance = self.importance_before;
        previous.validate()?;
        Ok(previous)
    }

    fn check_target(&self, record: &MemoryRecord) -> MemoryResult<()> {
        if record.id != self.record_id {
            return Err(invalid(format!(
                "outcome proposal targets record {}, got {}",
                self.record_id, record.id
            )));
        }
        if record.provenance != self.provenance {
            return Err(invalid(format!(
                "outcome proposal provenance for record {} is stale",
                self.record_id
            )));
        }
        Ok(())
    }
}

/// Builds the bounded, reversible outcome proposal for one procedure trial.
///
/// A success moves confidence and importance up by their configured steps, a
/// failure moves both down; every proposed value is clamped to `[0.0, 1.0]`.
/// The input record is never mutated and its provenance is captured for the
/// reversal check.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `config` is out of contract,
/// `record` is not a `Procedural` record or its scores are out of range.
pub fn propose_record_outcome(
    record: &MemoryRecord,
    success: bool,
    at: Timestamp,
    config: &OutcomeConfig,
) -> MemoryResult<OutcomeProposal> {
    config.validate()?;
    if record.kind != MemoryKind::Procedural || !matches!(record.body, KindBody::Procedural(_)) {
        return Err(invalid(format!(
            "propose_record_outcome needs a Procedural record, got {}",
            record.kind.as_str()
        )));
    }
    if !record.confidence.is_finite() || !(0.0..=1.0).contains(&record.confidence) {
        return Err(invalid(format!(
            "propose_record_outcome: record confidence must be finite and within [0, 1], got {:?}",
            record.confidence
        )));
    }
    if !record.importance.is_finite() || !(0.0..=1.0).contains(&record.importance) {
        return Err(invalid(format!(
            "propose_record_outcome: record importance must be finite and within [0, 1], got {:?}",
            record.importance
        )));
    }
    let sign = if success { 1.0 } else { -1.0 };
    let confidence_after =
        (record.confidence + sign * config.confidence_step).clamp(0.0, 1.0);
    let importance_after =
        (record.importance + sign * config.importance_step).clamp(0.0, 1.0);
    Ok(OutcomeProposal {
        record_id: record.id.clone(),
        success,
        at,
        confidence_before: record.confidence,
        confidence_after,
        importance_before: record.importance,
        importance_after,
        provenance: record.provenance.clone(),
    })
}

/// Knobs of the deterministic procedure revision-suggestion rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RevisionConfig {
    /// Minimum recorded trials before a revision may be suggested.
    pub min_trials: u64,
    /// Minimum success rate below which a revision is suggested, within
    /// `[0.0, 1.0]`.
    pub min_success_rate: f64,
}

impl Default for RevisionConfig {
    fn default() -> Self {
        Self {
            min_trials: DEFAULT_REVISION_MIN_TRIALS,
            min_success_rate: DEFAULT_REVISION_MIN_SUCCESS_RATE,
        }
    }
}

impl RevisionConfig {
    /// Rejects a zero trial floor or an out-of-range success rate.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] naming the invalid knob.
    pub fn validate(&self) -> MemoryResult<()> {
        if self.min_trials == 0 {
            return Err(invalid(format!(
                "RevisionConfig min_trials must be a positive integer, got {}",
                self.min_trials
            )));
        }
        if !self.min_success_rate.is_finite() || !(0.0..=1.0).contains(&self.min_success_rate) {
            return Err(invalid(format!(
                "RevisionConfig min_success_rate must be a finite number within [0.0, 1.0], got {:?}",
                self.min_success_rate
            )));
        }
        Ok(())
    }
}

/// Why a procedure was flagged for revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RevisionReason {
    /// Every recorded trial failed once the minimum trial floor was reached.
    NoSuccess,
    /// The success rate fell below the configured floor.
    HighFailureRate,
}

impl RevisionReason {
    /// Closed serialized name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NoSuccess => "no_success",
            Self::HighFailureRate => "high_failure_rate",
        }
    }
}

/// One deterministic procedure revision suggestion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionSuggestion {
    /// Procedure the suggestion targets.
    pub procedure_id: String,
    /// Why the procedure was flagged.
    pub reason: RevisionReason,
    /// Successful trials recorded.
    pub successes: u64,
    /// Failed trials recorded.
    pub failures: u64,
    /// Success rate at suggestion time.
    pub success_rate: f64,
    /// Explicit step orders to review, kept in the procedure's sequence order.
    pub steps_to_review: Vec<i64>,
}

/// Suggests procedure revisions from the recorded success feedback.
///
/// Pure and deterministic: procedures below `min_trials` are never flagged; a
/// procedure with zero successes and enough trials yields
/// [`RevisionReason::NoSuccess`], and a non-zero but below-floor success rate
/// yields [`RevisionReason::HighFailureRate`]. Suggestions are ordered by
/// `procedure_id` ascending so input order cannot change the result.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `config` is out of contract.
pub fn suggest_revisions(
    procedures: &[Procedure],
    config: &RevisionConfig,
) -> MemoryResult<Vec<RevisionSuggestion>> {
    config.validate()?;
    let mut suggestions = Vec::new();
    for procedure in procedures {
        let trials = procedure.successes().saturating_add(procedure.failures());
        if trials < config.min_trials {
            continue;
        }
        let rate = success_rate(procedure);
        let reason = if procedure.successes() == 0 {
            RevisionReason::NoSuccess
        } else if rate < config.min_success_rate {
            RevisionReason::HighFailureRate
        } else {
            continue;
        };
        suggestions.push(RevisionSuggestion {
            procedure_id: procedure.id().to_string(),
            reason,
            successes: procedure.successes(),
            failures: procedure.failures(),
            success_rate: rate,
            steps_to_review: procedure.steps().iter().map(Step::order).collect(),
        });
    }
    suggestions.sort_by(|left, right| left.procedure_id.cmp(&right.procedure_id));
    Ok(suggestions)
}
