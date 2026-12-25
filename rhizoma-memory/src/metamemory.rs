//! Metamemory facts (kind H): what the system knows, what it ignores and how
//! well calibrated it is — read back from the stored records only.
//!
//! Nothing here is invented: every topic, every calibration number and every
//! confidence is read from a stored record, and `provenance` names the exact
//! records that contributed. An empty store yields an empty readback with
//! `None` numbers rather than a plausible default.

use std::collections::BTreeSet;

use rhizoma_domain::{KindBody, MemoryId, MemoryRecord, MemoryStatus, Timestamp};

/// Confidence/ECE readback over the stored records an agent may read.
#[derive(Debug, Clone, PartialEq)]
pub struct MetamemoryReadback {
    /// Known topics, sorted and de-duplicated, read from `Metamemory` bodies.
    pub known: Vec<String>,
    /// Known gaps, sorted and de-duplicated, read from `Metamemory` bodies.
    pub unknown: Vec<String>,
    /// The most recently recorded measured calibration error, when one exists.
    pub calibration_ece: Option<f64>,
    /// Mean reported confidence of the open records considered, when any exist.
    pub mean_confidence: Option<f64>,
    /// Ids of every open record that contributed, sorted.
    pub provenance: Vec<MemoryId>,
    /// Number of open records considered.
    pub records_considered: usize,
}

/// Reads metamemory facts back from `records`.
///
/// Closed versions (`Superseded`, `Purged`) are historical and never counted.
/// `known`/`unknown` come from the `Metamemory` bodies; `calibration_ece` is
/// the value recorded by the most recently recorded `Metamemory` record that
/// states one (ties broken by record id); `mean_confidence` is the mean of the
/// `confidence` each open record states.
pub fn readback(records: &[MemoryRecord]) -> MetamemoryReadback {
    let mut open: Vec<&MemoryRecord> = records
        .iter()
        .filter(|record| !is_closed(record.status))
        .collect();
    open.sort_by(|left, right| left.id.cmp(&right.id));

    let mut known: BTreeSet<String> = BTreeSet::new();
    let mut unknown: BTreeSet<String> = BTreeSet::new();
    let mut provenance: Vec<MemoryId> = Vec::with_capacity(open.len());
    let mut confidence_sum = 0.0_f64;
    let mut confidence_count = 0usize;
    let mut latest_ece: Option<(Timestamp, MemoryId, f64)> = None;

    for record in &open {
        provenance.push(record.id.clone());
        if record.confidence.is_finite() {
            confidence_sum += record.confidence;
            confidence_count += 1;
        }
        let KindBody::Metamemory(body) = &record.body else {
            continue;
        };
        for topic in &body.known {
            known.insert(topic.clone());
        }
        for gap in &body.unknown {
            unknown.insert(gap.clone());
        }
        if let Some(ece) = body.calibration_ece {
            let candidate = (record.bi_temporal.record_time, record.id.clone(), ece);
            let replace = match &latest_ece {
                None => true,
                Some((record_time, record_id, _)) => {
                    (candidate.0, &candidate.1) > (*record_time, record_id)
                }
            };
            if replace {
                latest_ece = Some(candidate);
            }
        }
    }

    let mean_confidence = if confidence_count == 0 {
        None
    } else {
        Some(confidence_sum / confidence_count as f64)
    };

    MetamemoryReadback {
        known: known.into_iter().collect(),
        unknown: unknown.into_iter().collect(),
        calibration_ece: latest_ece.map(|(_, _, ece)| ece),
        mean_confidence,
        provenance,
        records_considered: open.len(),
    }
}

fn is_closed(status: MemoryStatus) -> bool {
    matches!(status, MemoryStatus::Superseded | MemoryStatus::Purged)
}
