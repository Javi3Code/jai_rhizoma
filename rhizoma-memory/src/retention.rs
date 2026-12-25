//! Controlled forgetting (6.4): a deterministic retention policy engine.
//!
//! Automation is **off by default** ([`RetentionConfig::default`] has
//! `enabled: false`), so every decision is [`RetentionDecision::Keep`] until an
//! explicit policy turns it on. When enabled, the decision ladder is:
//!
//! 1. **Working-memory TTL** (kind `F`): a `Working` record carries a mandatory
//!    TTL in its body (ADR-004), so its expiry is an explicit, domain-mandated
//!    policy and decides [`RetentionDecision::Delete`].
//! 2. **Canonical knowledge** ([`RetentionClass::Canonical`]) is never lowered
//!    and never forgotten automatically: it always decides `Keep`, even when it
//!    carries an explicit TTL, is older than any configured age or sits below
//!    the importance floor.
//! 3. **Important records** (`importance >= importance_floor`) are protected by
//!    the floor and decide `Keep`.
//! 4. **TTL expiry** (`RetentionPolicy::ttl` elapsed since the last write)
//!    decides `Delete`.
//! 5. **Configured max age** (`created_at` older than `max_age_ms`) decides
//!    `Delete`.
//! 6. **Compression** (`RetentionPolicy::compress_after` elapsed) decides
//!    `Archive`.
//! 7. **Summarization** (`summarize_after_ms` elapsed) decides `Summarize`.
//! 8. Otherwise `Keep`.
//!
//! `Delete` here is a **logical purge**: the record moves to
//! [`rhizoma_domain::MemoryStatus::Purged`] through an append-only version and
//! its history stays reconstructable, matching the audited Python rule that
//! physical deletion is never performed (S6 rule 7). `Summarize` and `Archive`
//! are decisions for the caller (consolidation, FASE 5); this engine never
//! rewrites content.

use rhizoma_domain::{KindBody, MemoryKind, MemoryRecord, RetentionClass, Timestamp};

use crate::error::{MemoryError, MemoryResult};

/// Default importance floor: a record at or above it is never forgotten
/// automatically. Matches the neutral importance of a freshly created record.
pub const DEFAULT_IMPORTANCE_FLOOR: f64 = 0.5;

/// The typed retention decision for one record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetentionDecision {
    /// The record is retained unchanged.
    Keep,
    /// The record should be summarized by the caller.
    Summarize,
    /// The record may be compressed/archived by the caller.
    Archive,
    /// The record is logically purged (append-only history preserved).
    Delete,
}

impl RetentionDecision {
    /// Every decision, in escalation order.
    pub const ALL: [RetentionDecision; 4] = [
        RetentionDecision::Keep,
        RetentionDecision::Summarize,
        RetentionDecision::Archive,
        RetentionDecision::Delete,
    ];

    /// Closed serialized name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Summarize => "summarize",
            Self::Archive => "archive",
            Self::Delete => "delete",
        }
    }
}

/// Knobs of the controlled-forgetting policy. Defaults keep the audited inert
/// behaviour: automation off (`enabled: false`).
#[derive(Debug, Clone, PartialEq)]
pub struct RetentionConfig {
    /// Whether retention automation is enabled at all (default `false`).
    pub enabled: bool,
    /// Minimum importance that protects a record from any forgetting decision.
    pub importance_floor: f64,
    /// Maximum age since creation, in milliseconds, before a below-floor record
    /// is deleted. `None` means no max-age rule.
    pub max_age_ms: Option<i64>,
    /// Age since the last write, in milliseconds, after which a below-floor
    /// record is a `Summarize` candidate. `None` disables summarization.
    pub summarize_after_ms: Option<i64>,
}

impl Default for RetentionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            importance_floor: DEFAULT_IMPORTANCE_FLOOR,
            max_age_ms: None,
            summarize_after_ms: None,
        }
    }
}

impl RetentionConfig {
    /// An enabled configuration with the default floor and no age rules.
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Rejects a non-finite or out-of-range floor and non-positive ages.
    pub fn validate(&self) -> MemoryResult<()> {
        if !self.importance_floor.is_finite() || !(0.0..=1.0).contains(&self.importance_floor) {
            return Err(MemoryError::Configuration(format!(
                "importance_floor must be finite and within [0, 1], got {}",
                self.importance_floor
            )));
        }
        for (name, value) in [
            ("max_age_ms", self.max_age_ms),
            ("summarize_after_ms", self.summarize_after_ms),
        ] {
            if let Some(ms) = value {
                if ms <= 0 {
                    return Err(MemoryError::Configuration(format!(
                        "{name} must be greater than zero, got {ms}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// One row of a retention report: the id and the decision taken for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetentionEntry {
    /// The record the decision applies to.
    pub id: rhizoma_domain::MemoryId,
    /// The decision the policy engine reached.
    pub decision: RetentionDecision,
}

/// Outcome of one retention pass (6.4 `RetentionReport`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetentionReport {
    /// Whether automation was enabled for this pass.
    pub enabled: bool,
    /// Number of records the actor may write that were evaluated.
    pub evaluated: usize,
    /// Every decision reached, in deterministic record order.
    pub decisions: Vec<RetentionEntry>,
    /// Ids logically purged by this pass.
    pub deleted: Vec<rhizoma_domain::MemoryId>,
}

impl RetentionReport {
    /// The inert report returned when automation is disabled.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            evaluated: 0,
            decisions: Vec::new(),
            deleted: Vec::new(),
        }
    }

    /// How many records received `decision`.
    pub fn count(&self, decision: RetentionDecision) -> usize {
        self.decisions
            .iter()
            .filter(|entry| entry.decision == decision)
            .count()
    }
}

/// Pure retention policy engine: deterministic over record state and the
/// injected `now`.
#[derive(Debug, Clone, PartialEq)]
pub struct RetentionPolicyEngine {
    config: RetentionConfig,
}

impl RetentionPolicyEngine {
    /// Builds a policy engine, validating the configuration.
    pub fn new(config: RetentionConfig) -> MemoryResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// The inert policy: automation off, nothing is ever decided but `Keep`.
    pub fn neutral() -> Self {
        Self {
            config: RetentionConfig::default(),
        }
    }

    /// The effective configuration.
    pub fn config(&self) -> &RetentionConfig {
        &self.config
    }

    /// Whether automation is enabled.
    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    /// Evaluates the retention decision for `record` at the injected `now`.
    pub fn evaluate(&self, record: &MemoryRecord, now: Timestamp) -> RetentionDecision {
        if !self.config.enabled {
            return RetentionDecision::Keep;
        }

        let age_since_update = now.millis().saturating_sub(record.updated_at.millis());
        let age_since_create = now.millis().saturating_sub(record.created_at.millis());

        // 1. Working memory: the mandatory body TTL is the explicit policy.
        if let Some(ttl_ms) = working_ttl_ms(record) {
            if age_since_update >= ttl_ms {
                return RetentionDecision::Delete;
            }
        }

        // 2. Canonical knowledge is never lowered or forgotten automatically.
        if record.retention_policy.class == RetentionClass::Canonical {
            return RetentionDecision::Keep;
        }

        // 3. The importance floor protects important records.
        if record.importance >= self.config.importance_floor {
            return RetentionDecision::Keep;
        }

        // 4. The record's own retention TTL.
        if let Some(ttl) = record.retention_policy.ttl {
            if age_since_update >= duration_ms(ttl) {
                return RetentionDecision::Delete;
            }
        }

        // 5. Configured maximum age since creation.
        if let Some(max_age_ms) = self.config.max_age_ms {
            if age_since_create >= max_age_ms {
                return RetentionDecision::Delete;
            }
        }

        // 6. Compression delay.
        if let Some(compress_after) = record.retention_policy.compress_after {
            if age_since_update >= duration_ms(compress_after) {
                return RetentionDecision::Archive;
            }
        }

        // 7. Summarization delay.
        if let Some(summarize_after_ms) = self.config.summarize_after_ms {
            if age_since_update >= summarize_after_ms {
                return RetentionDecision::Summarize;
            }
        }

        RetentionDecision::Keep
    }
}

/// The `Working` body's mandatory TTL in milliseconds, when the record is a
/// `Working` record.
fn working_ttl_ms(record: &MemoryRecord) -> Option<i64> {
    if record.kind != MemoryKind::Working {
        return None;
    }
    match &record.body {
        KindBody::Working(body) => Some(i64::try_from(body.ttl_ms).unwrap_or(i64::MAX)),
        _ => None,
    }
}

fn duration_ms(duration: std::time::Duration) -> i64 {
    i64::try_from(duration.as_millis()).unwrap_or(i64::MAX)
}
