//! Product-health metric surface (T5, S6): a pure, deterministic panel
//! composed from sources the caller hands in — the durable usage ledger
//! snapshot ([`rhizoma_observability::LedgerSnapshot`]), the memory-health
//! counts derived from the consolidation/memory surfaces, the Gaia caretaker
//! state ([`crate::gaia`] audit counters, counters, last run and quarantine
//! readout) and the doctor diagnostics
//! ([`rhizoma_observability::ObservabilityDoctorReport`]).
//!
//! The panel composes over what already exists: every Gaia field derives from
//! values the caretaker already computes — no new counter is invented. Rates
//! are computed safely (an empty ledger reports absent rates, never `0/0` or
//! NaN) and an absent source is reported as an absent section, never as zero.
//! No I/O, no clock and no randomness live here; instants and state arrive as
//! data.

use std::collections::BTreeMap;

use serde::{Serialize, Serializer};

use rhizoma_observability::{LedgerSnapshot, ObservabilityDoctorReport, RecordOutcome};

use crate::gaia::{GaiaAuditCounters, GaiaCounters, LastRun, QuarantineStatus};

/// Canonical schema id of a product-health panel.
pub const HEALTH_SCHEMA_ID: &str = "rhizoma-health-panel/1";

/// Plain-language disclosure repeated by the panel and its readers.
pub const HEALTH_DISCLOSURE: &str = "product-health panel: pure composition of \
caller-hand-in sources (usage ledger snapshot, memory-health counts, Gaia \
caretaker state, doctor report); absent sources are reported absent, never as \
zero; no I/O, clock or randomness is involved and no record content ever \
enters the panel";

/// Where a health section's numbers come from.
///
/// The serialized names have one source: [`HealthSource::as_str`]. The
/// [`Serialize`] impl writes `as_str`, so the two can never drift
/// (usage-telemetry T5 R2-001).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HealthSource {
    /// The durable usage ledger snapshot.
    UsageLedger,
    /// Counts from the consolidation/memory health surfaces.
    MemoryHealth,
    /// The Gaia caretaker state (audit counters, counters, quarantine).
    GaiaCaretaker,
    /// The observability doctor diagnostics report.
    DoctorReport,
}

impl HealthSource {
    /// Closed serialized source name: the one source of the names, written
    /// verbatim by the [`Serialize`] impl below.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UsageLedger => "usage_ledger",
            Self::MemoryHealth => "memory_health",
            Self::GaiaCaretaker => "gaia_caretaker",
            Self::DoctorReport => "doctor_report",
        }
    }
}

impl Serialize for HealthSource {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Memory-health counts the caller derives from the existing surfaces:
/// contradiction cases ([`crate::contradiction::detect_claims`]), duplicate
/// proposals ([`crate::merge::propose_merges`]), retention decisions
/// ([`rhizoma_memory::RetentionReport`]) and quarantine entries
/// ([`crate::gaia::quarantine_entries`]). The panel never recomputes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct MemoryHealthCounts {
    /// Contradiction/succession cases detected.
    pub contradictions: u64,
    /// Duplicate groups proposed for fusion.
    pub duplicates: u64,
    /// Stale records flagged by the retention policy.
    pub stale: u64,
    /// Records currently in the quarantine.
    pub quarantined: u64,
}

/// Caretaker state the caller hands in, composed from the existing Gaia
/// surfaces (`GaiaService::status` / `metrics`): the six audit metrics, the
/// persisted counters, the last run summary and the quarantine readout. Every
/// field is a value the caretaker already computes.
///
/// Precedence over the persisted counters (usage-telemetry T5 R2-002): the
/// panel's `expired` and `pending` come from the live `quarantine` readout,
/// not from the persisted `counters.expired` / `counters.quarantined`. The
/// persisted counters are lifetime running totals that survive across runs
/// and quarantine cycles, while the panel reports the current state of the
/// quarantine — the readout is the authoritative source for the present
/// state. From the persisted counters the panel takes only the
/// `actions_taken` fallback (the lifetime cure-action count while no run
/// summary exists).
#[derive(Debug, Clone, Copy)]
pub struct GaiaHealthInput<'a> {
    /// The six running audit metrics.
    pub audit: &'a GaiaAuditCounters,
    /// Caretaker counters persisted across runs.
    pub counters: &'a GaiaCounters,
    /// Last run summary, when a cycle ran.
    pub last_run: Option<&'a LastRun>,
    /// Quarantine readout.
    pub quarantine: &'a QuarantineStatus,
}

/// The sources the caller hands in. `None` means the source is absent: the
/// panel reports the section as absent, never as zero.
#[derive(Debug, Clone, Copy)]
pub struct HealthInputs<'a> {
    /// Durable usage ledger snapshot, when the caller has one.
    pub ledger: Option<&'a LedgerSnapshot>,
    /// Memory-health counts from the consolidation/memory surfaces.
    pub memory: Option<&'a MemoryHealthCounts>,
    /// Caretaker state from the Gaia surfaces.
    pub gaia: Option<GaiaHealthInput<'a>>,
    /// Doctor diagnostics report.
    pub doctor: Option<&'a ObservabilityDoctorReport>,
}

/// Retrieval quality from the usage ledger: record counts by outcome and the
/// hit/abstain/degraded rates. Every rate is `None` while the ledger holds no
/// records (absent, never `0/0`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RetrievalQuality {
    /// Source of these numbers.
    pub source: HealthSource,
    /// Record counts by outcome, in canonical key order.
    pub outcome_counts: BTreeMap<RecordOutcome, u64>,
    /// Total records composed across the ledger's epoch aggregates.
    pub total: u64,
    /// Share of records that completed successfully (`ok`); `None` with no records.
    pub hit_rate: Option<f64>,
    /// Share of records that abstained by design; `None` with no records.
    pub abstain_rate: Option<f64>,
    /// Share of records completed in a degraded mode; `None` with no records.
    pub degraded_rate: Option<f64>,
}

/// Memory health: the contradiction, duplicate, stale and quarantine counts
/// the caller derived from the existing consolidation/memory surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct MemoryHealth {
    /// Source of these numbers.
    pub source: HealthSource,
    /// Contradiction/succession cases detected.
    pub contradictions: u64,
    /// Duplicate groups proposed for fusion.
    pub duplicates: u64,
    /// Stale records flagged by the retention policy.
    pub stale: u64,
    /// Records currently in the quarantine.
    pub quarantined: u64,
}

/// Gaia health: the audit counters, actions taken, expired and pending
/// quarantine state, all derived from caretaker-computed values.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GaiaHealth {
    /// Source of these numbers.
    pub source: HealthSource,
    /// The six running audit metrics.
    pub audit: GaiaAuditCounters,
    /// Mutating actions taken: the last run's action count, or the lifetime
    /// cure-action count while no run summary exists.
    pub actions_taken: u64,
    /// Quarantine records whose expiry reached the injected clock.
    pub expired: u64,
    /// Quarantine records pending expiry (records minus expired, saturated).
    pub pending: u64,
}

/// One product check from the doctor report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProductCheck {
    /// Stable check name.
    pub name: &'static str,
    /// Whether the invariant holds.
    pub ok: bool,
    /// Bounded plain-language detail of the observed configuration.
    pub detail: String,
}

/// Product checks: the doctor checks with their names and pass/fail verdicts.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProductChecks {
    /// Source of these numbers.
    pub source: HealthSource,
    /// Doctor checks in declaration order.
    pub checks: Vec<ProductCheck>,
    /// Whether every check passed.
    pub all_ok: bool,
}

/// The product-health panel: one typed section per source, each carrying its
/// source. A section is `None` exactly when its source was absent.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HealthPanel {
    /// Canonical schema id.
    pub schema: &'static str,
    /// Retrieval quality from the usage ledger; `None` when the source is absent.
    pub retrieval: Option<RetrievalQuality>,
    /// Memory health; `None` when the source is absent.
    pub memory: Option<MemoryHealth>,
    /// Gaia health; `None` when the source is absent.
    pub gaia: Option<GaiaHealth>,
    /// Product checks; `None` when the doctor report is absent.
    pub product_checks: Option<ProductChecks>,
    /// Plain-language disclosure of the panel limits.
    pub disclosure: &'static str,
}

/// Safe share: `None` when the denominator is zero, never `0/0` or NaN.
fn rate(part: u64, total: u64) -> Option<f64> {
    if total == 0 {
        None
    } else {
        Some(part as f64 / total as f64)
    }
}

fn retrieval_quality(snapshot: &LedgerSnapshot) -> RetrievalQuality {
    let mut outcome_counts: BTreeMap<RecordOutcome, u64> = BTreeMap::new();
    let mut total = 0u64;
    for aggregate in snapshot.aggregates() {
        for (outcome, count) in aggregate.counts_by_outcome() {
            *outcome_counts.entry(*outcome).or_insert(0) += *count;
        }
        total = total.saturating_add(aggregate.total());
    }
    let ok = outcome_counts.get(&RecordOutcome::Ok).copied().unwrap_or(0);
    let abstain = outcome_counts
        .get(&RecordOutcome::Abstain)
        .copied()
        .unwrap_or(0);
    let degraded = outcome_counts
        .get(&RecordOutcome::Degraded)
        .copied()
        .unwrap_or(0);
    RetrievalQuality {
        source: HealthSource::UsageLedger,
        outcome_counts,
        total,
        hit_rate: rate(ok, total),
        abstain_rate: rate(abstain, total),
        degraded_rate: rate(degraded, total),
    }
}

fn gaia_health(input: GaiaHealthInput<'_>) -> GaiaHealth {
    let actions_taken = input
        .last_run
        .map(|run| run.actions as u64)
        .unwrap_or(input.counters.cure_actions);
    // The live quarantine readout wins over the persisted counters: the
    // panel reports the current state, the counters are lifetime totals
    // (usage-telemetry T5 R2-002; see [`GaiaHealthInput`]).
    let expired = input.quarantine.expired as u64;
    let records = input.quarantine.records as u64;
    GaiaHealth {
        source: HealthSource::GaiaCaretaker,
        audit: input.audit.clone(),
        actions_taken,
        expired,
        pending: records.saturating_sub(expired),
    }
}

fn product_checks(report: &ObservabilityDoctorReport) -> ProductChecks {
    let checks = report
        .checks
        .iter()
        .map(|check| ProductCheck {
            name: check.name,
            ok: check.ok,
            detail: check.detail.clone(),
        })
        .collect();
    let all_ok = report.checks.iter().all(|check| check.ok);
    ProductChecks {
        source: HealthSource::DoctorReport,
        checks,
        all_ok,
    }
}

impl HealthPanel {
    /// Composes the panel from the sources the caller hands in. Pure: no I/O,
    /// no clock, no randomness; an absent source is reported as an absent
    /// section, never as zero.
    #[must_use]
    pub fn compose(inputs: HealthInputs<'_>) -> Self {
        Self {
            schema: HEALTH_SCHEMA_ID,
            retrieval: inputs.ledger.map(retrieval_quality),
            memory: inputs.memory.map(|counts| MemoryHealth {
                source: HealthSource::MemoryHealth,
                contradictions: counts.contradictions,
                duplicates: counts.duplicates,
                stale: counts.stale,
                quarantined: counts.quarantined,
            }),
            gaia: inputs.gaia.map(gaia_health),
            product_checks: inputs.doctor.map(product_checks),
            disclosure: HEALTH_DISCLOSURE,
        }
    }
}
