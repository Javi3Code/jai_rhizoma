//! Prospective memory: intentions with time or event triggers (T33, S6),
//! migrated from the audited `src/rhizoma/memory/memory_prospective.py`.
//!
//! What this is: the "remembering to remember" surface — the intentions a
//! being holds for later, each fired by a time trigger or an event trigger. It
//! is a pure-data module: one validated record ([`Intention`]) and a handful of
//! pure deterministic functions over slices of that record.
//!
//! **Inert by default.** Nothing in the default retrieval path calls this
//! module; it is explicit curation only, reads no environment knob and never
//! reads the system clock — every time-aware function takes `now` as a
//! timezone-aware ISO-8601 instant string and validates it loudly.
//!
//! **The record.** An [`Intention`] carries a non-empty `id` and `content`, a
//! [`TriggerKind`] (`at` carried by `due_at`, `event` carried by `event`, never
//! both), an [`IntentionStatus`] (`pending`, `done`, `cancelled`), an optional
//! non-empty `scope`, and optional timezone-aware ISO-8601 instants
//! (`created_at`, `completed_at`, `due_at`). `done` requires `completed_at`;
//! every other status forbids it. Every violation is a loud
//! [`MemoryError::Configuration`] with the audited message; nothing is silently
//! coerced, and instants are kept verbatim so a curation stamp is the caller's
//! own string.
//!
//! **The functions.**
//!
//! - [`due_intentions`]: pending `at` intentions whose `due_at <= now` (the
//!   boundary is inclusive);
//! - [`trigger_event`]: pending `event` intentions whose `event` equals the
//!   event name exactly (no case folding, no stripping);
//! - [`complete_intention`]: marks one intention `done` and stamps
//!   `completed_at` with `now` verbatim; idempotent, refusing a cancelled
//!   intention;
//! - [`cancel_intention`]: retires a pending intention without stamping
//!   `completed_at`; idempotent, refusing a done intention;
//! - [`pending_intentions`]: every pending intention;
//! - [`upcoming_intentions`]: pending `at` intentions strictly after `now`.
//!
//! One documented total order for every result, so two runs — or two insertion
//! orders — cannot disagree: time-triggered intentions first, ordered by their
//! due instant; then event-triggered intentions, ordered by `created_at` (a
//! missing stamp sorts as earliest); ties broken by `id`. Instants compare as
//! parsed values, never as strings, so a mixed offset form cannot reorder
//! anything.
//!
//! [`ProspectiveMemory`] is an immutable container over intentions — the `due()`
//! query surface in object form: `add` returns a new container and refuses
//! duplicate ids, `complete`/`cancel` return new containers through the pure
//! functions, and nothing is ever deleted.

use rhizoma_domain::MIN_TIMESTAMP_MILLIS;

use crate::activation::parse_aware_instant;
use crate::error::{MemoryError, MemoryResult};

/// The closed trigger vocabulary: `at` is a time trigger carried by `due_at`,
/// `event` is an event trigger carried by `event`. Nothing else fires an
/// intention, and no shape crosses between the two.
pub const TRIGGER_KINDS: [&str; 2] = ["at", "event"];

/// The closed status vocabulary: `pending` is the only firing status; `done`
/// and `cancelled` are terminal and refuse each other's curation verbs.
pub const STATUSES: [&str; 3] = ["pending", "done", "cancelled"];

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::Configuration(message.into())
}

/// Renders a raw optional field value the way the audited messages do: the
/// quoted value when present, `None` when absent.
fn got(value: Option<&str>) -> String {
    match value {
        Some(raw) => format!("{raw:?}"),
        None => "None".to_string(),
    }
}

/// One instant validation: a timezone-aware ISO-8601 instant or the caller's
/// exact message. Naive instants and dates alone are refused.
fn require_instant(raw: &str, message: impl FnOnce() -> String) -> MemoryResult<()> {
    match parse_aware_instant(raw) {
        Ok(_) => Ok(()),
        Err(_) => Err(invalid(message())),
    }
}

/// The parsed instant of an already-validated field, in Unix milliseconds.
fn instant_millis(raw: &str) -> i64 {
    parse_aware_instant(raw)
        .map(rhizoma_domain::Timestamp::millis)
        .unwrap_or(MIN_TIMESTAMP_MILLIS)
}

/// The injected clock of every time-aware function: a timezone-aware ISO-8601
/// instant, validated loudly.
fn now_instant(now: &str) -> MemoryResult<i64> {
    parse_aware_instant(now)
        .map(rhizoma_domain::Timestamp::millis)
        .map_err(|_| {
            invalid(format!(
                "now must be a timezone-aware ISO-8601 instant, got {now:?}"
            ))
        })
}

/// What fires one intention: a time trigger or an event trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TriggerKind {
    /// A time trigger, carried by `due_at`.
    At,
    /// An event trigger, carried by `event`.
    Event,
}

impl TriggerKind {
    /// Every trigger kind, in vocabulary order.
    pub const ALL: [Self; 2] = [Self::At, Self::Event];

    /// The closed name of the trigger kind.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::At => "at",
            Self::Event => "event",
        }
    }

    /// Parses the closed vocabulary, refusing anything else loudly.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] with the audited message when
    /// `raw` is not `at` or `event`.
    pub fn parse(raw: &str) -> MemoryResult<Self> {
        match raw {
            "at" => Ok(Self::At),
            "event" => Ok(Self::Event),
            other => Err(invalid(format!(
                "Intention trigger_kind must be 'at' or 'event', got {other:?}"
            ))),
        }
    }
}

/// The closed lifecycle vocabulary of one intention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntentionStatus {
    /// Waiting to fire.
    Pending,
    /// Fulfilled, stamped with `completed_at`.
    Done,
    /// Retired without being fulfilled.
    Cancelled,
}

impl IntentionStatus {
    /// Every status, in vocabulary order.
    pub const ALL: [Self; 3] = [Self::Pending, Self::Done, Self::Cancelled];

    /// The closed name of the status.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Done => "done",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether this status still fires.
    #[must_use]
    pub fn is_pending(self) -> bool {
        matches!(self, Self::Pending)
    }

    /// Parses the closed vocabulary, refusing anything else loudly.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] with the audited message when
    /// `raw` is not `pending`, `done` or `cancelled`.
    pub fn parse(raw: &str) -> MemoryResult<Self> {
        match raw {
            "pending" => Ok(Self::Pending),
            "done" => Ok(Self::Done),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(invalid(format!(
                "Intention status must be 'pending', 'done' or 'cancelled', got {other:?}"
            ))),
        }
    }
}

/// The raw, unvalidated parts of one intention — the audited field shape a
/// JSON object or a Rust caller supplies. [`Intention::from_draft`] validates
/// it in the audited order and is the only way to obtain an [`Intention`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IntentionDraft {
    /// Identity; must be non-empty.
    pub id: String,
    /// Canonical content; must be non-empty.
    pub content: String,
    /// `at` or `event`; absent or unknown is refused.
    pub trigger_kind: Option<String>,
    /// The due instant of an `at` trigger.
    pub due_at: Option<String>,
    /// The event name of an `event` trigger.
    pub event: Option<String>,
    /// `pending` (the default when absent), `done` or `cancelled`.
    pub status: Option<String>,
    /// Optional non-empty scope name.
    pub scope: Option<String>,
    /// Optional creation instant.
    pub created_at: Option<String>,
    /// The completion instant; required for `done`, forbidden otherwise.
    pub completed_at: Option<String>,
}

/// One prospective intention: identity, content, trigger, status and stamps.
///
/// Fields are private: a validated intention is never rewritten behind another
/// caller's back. Curation goes through [`complete_intention`] and
/// [`cancel_intention`], both of which return new values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Intention {
    id: String,
    content: String,
    trigger_kind: TriggerKind,
    due_at: Option<String>,
    event: Option<String>,
    status: IntentionStatus,
    scope: Option<String>,
    created_at: Option<String>,
    completed_at: Option<String>,
}

impl Intention {
    /// Builds and validates an intention from its raw parts.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] with the audited message for the
    /// first violated rule, in the audited order: identity, content, trigger
    /// kind, trigger shape, status, completion stamp, scope, creation instant.
    pub fn from_draft(draft: IntentionDraft) -> MemoryResult<Self> {
        if draft.id.trim().is_empty() {
            return Err(invalid(format!(
                "Intention id must be a non-empty string, got {:?}",
                draft.id
            )));
        }
        if draft.content.trim().is_empty() {
            return Err(invalid(format!(
                "Intention content must be a non-empty string, got {:?}",
                draft.content
            )));
        }
        let trigger_kind = match draft.trigger_kind.as_deref() {
            Some(raw) => TriggerKind::parse(raw)?,
            None => {
                return Err(invalid(format!(
                    "Intention trigger_kind must be 'at' or 'event', got {}",
                    got(None)
                )));
            }
        };
        match trigger_kind {
            TriggerKind::At => {
                if let Some(event) = &draft.event {
                    return Err(invalid(format!(
                        "Intention 'at' trigger must not carry an event, got {event:?}"
                    )));
                }
                let Some(due_at) = &draft.due_at else {
                    return Err(invalid(
                        "Intention 'at' trigger needs a due_at instant, got None",
                    ));
                };
                require_instant(due_at, || {
                    format!(
                        "Intention due_at must be a timezone-aware ISO-8601 instant, got {due_at:?}"
                    )
                })?;
            }
            TriggerKind::Event => {
                if draft
                    .event
                    .as_deref()
                    .is_none_or(|name| name.trim().is_empty())
                {
                    return Err(invalid(format!(
                        "Intention 'event' trigger needs a non-empty event name, got {}",
                        got(draft.event.as_deref())
                    )));
                }
                if let Some(due_at) = &draft.due_at {
                    return Err(invalid(format!(
                        "Intention 'event' trigger must not carry a due_at, got {due_at:?}"
                    )));
                }
            }
        }
        let status = match draft.status.as_deref() {
            Some(raw) => IntentionStatus::parse(raw)?,
            None => IntentionStatus::Pending,
        };
        if status == IntentionStatus::Done {
            let Some(completed_at) = &draft.completed_at else {
                return Err(invalid(
                    "Intention completed_at must be a timezone-aware ISO-8601 instant when \
status is 'done', got None",
                ));
            };
            require_instant(completed_at, || {
                format!(
                    "Intention completed_at must be a timezone-aware ISO-8601 instant when \
status is 'done', got {completed_at:?}"
                )
            })?;
        } else if let Some(completed_at) = &draft.completed_at {
            return Err(invalid(format!(
                "Intention completed_at must be None unless status is 'done', got {completed_at:?}"
            )));
        }
        if let Some(scope) = &draft.scope {
            if scope.trim().is_empty() {
                return Err(invalid(format!(
                    "Intention scope must be a non-empty string or None, got {scope:?}"
                )));
            }
        }
        if let Some(created_at) = &draft.created_at {
            require_instant(created_at, || {
                format!(
                    "Intention created_at must be a timezone-aware ISO-8601 instant, got \
{created_at:?}"
                )
            })?;
        }
        Ok(Self {
            id: draft.id,
            content: draft.content,
            trigger_kind,
            due_at: draft.due_at,
            event: draft.event,
            status,
            scope: draft.scope,
            created_at: draft.created_at,
            completed_at: draft.completed_at,
        })
    }

    /// Builds a pending time-triggered intention due at `due_at`.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `id`, `content` or `due_at`
    /// is refused by the audited validation.
    pub fn at(
        id: impl Into<String>,
        content: impl Into<String>,
        due_at: impl Into<String>,
    ) -> MemoryResult<Self> {
        Self::from_draft(IntentionDraft {
            id: id.into(),
            content: content.into(),
            trigger_kind: Some(TriggerKind::At.as_str().to_string()),
            due_at: Some(due_at.into()),
            ..IntentionDraft::default()
        })
    }

    /// Builds a pending event-triggered intention fired by `event`.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `id`, `content` or `event`
    /// is refused by the audited validation.
    pub fn on_event(
        id: impl Into<String>,
        content: impl Into<String>,
        event: impl Into<String>,
    ) -> MemoryResult<Self> {
        Self::from_draft(IntentionDraft {
            id: id.into(),
            content: content.into(),
            trigger_kind: Some(TriggerKind::Event.as_str().to_string()),
            event: Some(event.into()),
            ..IntentionDraft::default()
        })
    }

    /// The raw parts of this intention, for building a variant or revalidating.
    #[must_use]
    pub fn draft(&self) -> IntentionDraft {
        IntentionDraft {
            id: self.id.clone(),
            content: self.content.clone(),
            trigger_kind: Some(self.trigger_kind.as_str().to_string()),
            due_at: self.due_at.clone(),
            event: self.event.clone(),
            status: Some(self.status.as_str().to_string()),
            scope: self.scope.clone(),
            created_at: self.created_at.clone(),
            completed_at: self.completed_at.clone(),
        }
    }

    /// Sets the status and completion stamp together, revalidating the pair.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when the status/completed_at
    /// invariant is violated.
    pub fn with_status(
        self,
        status: IntentionStatus,
        completed_at: Option<String>,
    ) -> MemoryResult<Self> {
        Self::from_draft(IntentionDraft {
            status: Some(status.as_str().to_string()),
            completed_at,
            ..self.draft()
        })
    }

    /// Sets the optional scope, refusing a blank name.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `scope` is blank.
    pub fn with_scope(self, scope: impl Into<String>) -> MemoryResult<Self> {
        Self::from_draft(IntentionDraft {
            scope: Some(scope.into()),
            ..self.draft()
        })
    }

    /// Sets the creation instant.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when `created_at` is not a
    /// timezone-aware ISO-8601 instant.
    pub fn with_created_at(self, created_at: impl Into<String>) -> MemoryResult<Self> {
        Self::from_draft(IntentionDraft {
            created_at: Some(created_at.into()),
            ..self.draft()
        })
    }

    /// The intention identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The intention content.
    #[must_use]
    pub fn content(&self) -> &str {
        &self.content
    }

    /// What fires this intention.
    #[must_use]
    pub fn trigger_kind(&self) -> TriggerKind {
        self.trigger_kind
    }

    /// The due instant of a time trigger, verbatim.
    #[must_use]
    pub fn due_at(&self) -> Option<&str> {
        self.due_at.as_deref()
    }

    /// The event name of an event trigger, verbatim.
    #[must_use]
    pub fn event(&self) -> Option<&str> {
        self.event.as_deref()
    }

    /// The lifecycle status.
    #[must_use]
    pub fn status(&self) -> IntentionStatus {
        self.status
    }

    /// The optional scope name.
    #[must_use]
    pub fn scope(&self) -> Option<&str> {
        self.scope.as_deref()
    }

    /// The creation instant, verbatim.
    #[must_use]
    pub fn created_at(&self) -> Option<&str> {
        self.created_at.as_deref()
    }

    /// The completion instant, verbatim.
    #[must_use]
    pub fn completed_at(&self) -> Option<&str> {
        self.completed_at.as_deref()
    }
}

/// The one documented total order, defined once for every result:
/// `(due_at is None, due_instant, created_instant, id)`. Time-triggered
/// intentions come first ordered by their due instant; event-triggered ones
/// follow ordered by `created_at` (a missing stamp sorts as earliest); every
/// tie breaks by `id`.
fn order_key(intention: &Intention) -> (bool, i64, i64, &str) {
    let due = intention
        .due_at
        .as_deref()
        .map(instant_millis)
        .unwrap_or(MIN_TIMESTAMP_MILLIS);
    let created = intention
        .created_at
        .as_deref()
        .map(instant_millis)
        .unwrap_or(MIN_TIMESTAMP_MILLIS);
    (
        intention.due_at.is_none(),
        due,
        created,
        intention.id.as_str(),
    )
}

fn ordered(intentions: &[Intention]) -> Vec<Intention> {
    let mut out = intentions.to_vec();
    out.sort_by(|left, right| order_key(left).cmp(&order_key(right)));
    out
}

/// Pending time-triggered intentions whose `due_at <= now`.
///
/// The boundary is inclusive (an intention due exactly at `now` is due);
/// event-triggered and non-pending intentions never appear, and the result
/// follows the documented total order regardless of the input order.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `now` is not a timezone-aware
/// ISO-8601 instant.
pub fn due_intentions(intentions: &[Intention], now: &str) -> MemoryResult<Vec<Intention>> {
    let instant = now_instant(now)?;
    let matched: Vec<Intention> = intentions
        .iter()
        .filter(|item| {
            item.status.is_pending()
                && item.trigger_kind == TriggerKind::At
                && item
                    .due_at
                    .as_deref()
                    .is_some_and(|due| instant_millis(due) <= instant)
        })
        .cloned()
        .collect();
    Ok(ordered(&matched))
}

/// Pending event-triggered intentions whose `event` equals `event` exactly.
///
/// Matching is exact string equality — no case folding, no stripping. `now` is
/// validated for interface consistency; event matching is time-independent.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `now` is not a timezone-aware
/// ISO-8601 instant or `event` is blank.
pub fn trigger_event(
    intentions: &[Intention],
    event: &str,
    now: &str,
) -> MemoryResult<Vec<Intention>> {
    now_instant(now)?;
    if event.trim().is_empty() {
        return Err(invalid(format!(
            "trigger_event needs a non-empty event name, got {event:?}"
        )));
    }
    let matched: Vec<Intention> = intentions
        .iter()
        .filter(|item| {
            item.status.is_pending()
                && item.trigger_kind == TriggerKind::Event
                && item.event.as_deref() == Some(event)
        })
        .cloned()
        .collect();
    Ok(ordered(&matched))
}

/// The unique intention carrying `intention_id`, or a loud refusal naming the
/// id: an unknown id, a duplicate id and a blank id each refuse.
fn resolve<'a>(
    intentions: &'a [Intention],
    intention_id: &str,
    context: &str,
) -> MemoryResult<&'a Intention> {
    if intention_id.trim().is_empty() {
        return Err(invalid(format!(
            "{context}: intention_id must be a non-empty string, got {intention_id:?}"
        )));
    }
    let mut matches = intentions.iter().filter(|item| item.id == intention_id);
    let Some(found) = matches.next() else {
        return Err(invalid(format!(
            "{context}: unknown intention id {intention_id:?}"
        )));
    };
    if matches.next().is_some() {
        return Err(invalid(format!(
            "{context}: duplicate intention id {intention_id:?}; intention ids must be unique"
        )));
    }
    Ok(found)
}

/// Replaces the curated copy of `target` in place, keeping its position.
fn curate(
    intentions: &[Intention],
    target: &Intention,
    status: IntentionStatus,
    completed_at: Option<String>,
) -> MemoryResult<Vec<Intention>> {
    let updated = target.clone().with_status(status, completed_at)?;
    Ok(intentions
        .iter()
        .map(|item| {
            if item.id == updated.id {
                updated.clone()
            } else {
                item.clone()
            }
        })
        .collect())
}

/// Marks one intention done, stamping `completed_at` with `now` verbatim.
///
/// Idempotent: completing an already-done intention returns an equivalent
/// vector and preserves the original `completed_at`. Completing a cancelled
/// intention refuses loudly. The input is never mutated.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `now` is refused, when the id is
/// blank, unknown or duplicated in the input, or when the target is cancelled.
pub fn complete_intention(
    intentions: &[Intention],
    intention_id: &str,
    now: &str,
) -> MemoryResult<Vec<Intention>> {
    now_instant(now)?;
    let target = resolve(intentions, intention_id, "complete_intention")?;
    if target.status == IntentionStatus::Cancelled {
        return Err(invalid(format!(
            "complete_intention: intention {intention_id:?} is cancelled and cannot be completed"
        )));
    }
    if target.status == IntentionStatus::Done {
        return Ok(intentions.to_vec());
    }
    curate(
        intentions,
        target,
        IntentionStatus::Done,
        Some(now.to_string()),
    )
}

/// Cancels one pending intention; `completed_at` stays `None`.
///
/// Cancelling is not completing: the intention is retired, not fulfilled, so no
/// `completed_at` stamp is written. Idempotent: cancelling an already-cancelled
/// intention returns an equivalent vector. Cancelling a done intention refuses
/// loudly. The input is never mutated.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `now` is refused, when the id is
/// blank, unknown or duplicated in the input, or when the target is done.
pub fn cancel_intention(
    intentions: &[Intention],
    intention_id: &str,
    now: &str,
) -> MemoryResult<Vec<Intention>> {
    now_instant(now)?;
    let target = resolve(intentions, intention_id, "cancel_intention")?;
    if target.status == IntentionStatus::Done {
        return Err(invalid(format!(
            "cancel_intention: intention {intention_id:?} is done and cannot be cancelled"
        )));
    }
    if target.status == IntentionStatus::Cancelled {
        return Ok(intentions.to_vec());
    }
    curate(intentions, target, IntentionStatus::Cancelled, None)
}

/// Every pending intention, in the documented total order.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when the curated copy is refused
/// (cannot happen for validated inputs).
pub fn pending_intentions(intentions: &[Intention]) -> MemoryResult<Vec<Intention>> {
    let matched: Vec<Intention> = intentions
        .iter()
        .filter(|item| item.status.is_pending())
        .cloned()
        .collect();
    Ok(ordered(&matched))
}

/// Pending time-triggered intentions whose `due_at` is strictly after `now`.
///
/// The complement of [`due_intentions`] inside the pending time surface: what
/// is not due yet, in the same documented total order.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `now` is not a timezone-aware
/// ISO-8601 instant.
pub fn upcoming_intentions(intentions: &[Intention], now: &str) -> MemoryResult<Vec<Intention>> {
    let instant = now_instant(now)?;
    let matched: Vec<Intention> = intentions
        .iter()
        .filter(|item| {
            item.status.is_pending()
                && item.trigger_kind == TriggerKind::At
                && item
                    .due_at
                    .as_deref()
                    .is_some_and(|due| instant_millis(due) > instant)
        })
        .cloned()
        .collect();
    Ok(ordered(&matched))
}

/// An immutable container of intentions: the `due()` query surface in object
/// form.
///
/// A small convenience over the pure functions: [`ProspectiveMemory::add`]
/// returns a new container and refuses duplicate ids, `complete`/`cancel`
/// return new containers through the pure functions, and `due`, `triggered`,
/// `pending` and `upcoming` delegate to them. The constructor refuses duplicate
/// ids too, because an ambiguous id is exactly what the curation verbs refuse
/// to act on. Nothing is ever deleted.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProspectiveMemory {
    intentions: Vec<Intention>,
}

impl ProspectiveMemory {
    /// Builds a container, refusing a duplicated intention id.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when two intentions share an id.
    pub fn new(intentions: Vec<Intention>) -> MemoryResult<Self> {
        for (position, item) in intentions.iter().enumerate() {
            if intentions[..position]
                .iter()
                .any(|earlier| earlier.id == item.id)
            {
                return Err(invalid(format!(
                    "duplicate intention id {:?}; intention ids must be unique",
                    item.id
                )));
            }
        }
        Ok(Self { intentions })
    }

    /// The intentions held, in the order they were stored.
    #[must_use]
    pub fn intentions(&self) -> &[Intention] {
        &self.intentions
    }

    /// Number of intentions held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.intentions.len()
    }

    /// Whether the container holds no intention.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.intentions.is_empty()
    }

    /// A new container with `intention` appended; a duplicate id refuses.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::Configuration`] when the id is already present.
    pub fn add(&self, intention: Intention) -> MemoryResult<Self> {
        if self.intentions.iter().any(|item| item.id == intention.id) {
            return Err(invalid(format!(
                "duplicate intention id {:?}; intention ids must be unique",
                intention.id
            )));
        }
        let mut next = self.intentions.clone();
        next.push(intention);
        Ok(Self { intentions: next })
    }

    /// A new container with `intention_id` completed through the pure function.
    ///
    /// # Errors
    ///
    /// Returns whatever [`complete_intention`] refuses.
    pub fn complete(&self, intention_id: &str, now: &str) -> MemoryResult<Self> {
        Ok(Self {
            intentions: complete_intention(&self.intentions, intention_id, now)?,
        })
    }

    /// A new container with `intention_id` cancelled through the pure function.
    ///
    /// # Errors
    ///
    /// Returns whatever [`cancel_intention`] refuses.
    pub fn cancel(&self, intention_id: &str, now: &str) -> MemoryResult<Self> {
        Ok(Self {
            intentions: cancel_intention(&self.intentions, intention_id, now)?,
        })
    }

    /// The time surface: pending time-triggered intentions due at `now`.
    ///
    /// # Errors
    ///
    /// Returns whatever [`due_intentions`] refuses.
    pub fn due(&self, now: &str) -> MemoryResult<Vec<Intention>> {
        due_intentions(&self.intentions, now)
    }

    /// The event surface: pending event-triggered intentions matching `event`.
    ///
    /// # Errors
    ///
    /// Returns whatever [`trigger_event`] refuses.
    pub fn triggered(&self, event: &str, now: &str) -> MemoryResult<Vec<Intention>> {
        trigger_event(&self.intentions, event, now)
    }

    /// Every pending intention, in the documented total order.
    ///
    /// # Errors
    ///
    /// Returns whatever [`pending_intentions`] refuses.
    pub fn pending(&self) -> MemoryResult<Vec<Intention>> {
        pending_intentions(&self.intentions)
    }

    /// Pending time-triggered intentions due strictly after `now`.
    ///
    /// # Errors
    ///
    /// Returns whatever [`upcoming_intentions`] refuses.
    pub fn upcoming(&self, now: &str) -> MemoryResult<Vec<Intention>> {
        upcoming_intentions(&self.intentions, now)
    }
}
