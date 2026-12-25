//! Per-stage retrieval trace artifact (FASE 8): ids, scores, latency, counts
//! and digests only.
//!
//! Redaction is structural: the type has slots for ids, scores, latency,
//! counts and digests — never for query text, titles or record content. The
//! query is accepted only as a digest and stored content can only enter as a
//! digest. Where no semantic provider is configured the trace carries the
//! keyword-only disclosure.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::config::truncate_utf8;
use crate::metrics::{digest_hex, is_valid_name};

/// Canonical schema id of a retrieval trace artifact.
pub const TRACE_SCHEMA_ID: &str = "rhizoma-trace/1";

/// Maximum number of score rows retained per stage.
pub const MAX_TRACE_SCORES: usize = 64;

/// Maximum length of a traced id in bytes.
pub const MAX_TRACE_ID_BYTES: usize = 128;

/// Maximum number of score-bearing stages retained.
pub const MAX_TRACE_STAGES: usize = 8;

/// Maximum number of count and digest entries retained.
pub const MAX_TRACE_ENTRIES: usize = 16;

/// Disclosure carried where no semantic provider is configured.
pub const KEYWORD_ONLY_DISCLOSURE: &str = "keyword-only disclosure: no semantic provider is \
consulted and no stored vector is read; scores and latency come from the keyword path and may \
differ from a semantic pipeline";

/// Disclosure carried when a semantic provider is configured.
pub const SEMANTIC_DISCLOSURE: &str = "semantic disclosure: scores and latency come from the \
configured providers; the trace carries ids, scores, latency, counts and digests only";

/// Closed stage vocabulary of a retrieval trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceStageName {
    /// Candidate selection / scan stage.
    Candidates,
    /// Per-candidate scoring stage.
    Scoring,
    /// Final ranking and truncation stage.
    Ranking,
    /// Context selection stage.
    Selection,
}

impl TraceStageName {
    /// Closed serialized stage name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Candidates => "candidates",
            Self::Scoring => "scoring",
            Self::Ranking => "ranking",
            Self::Selection => "selection",
        }
    }
}

/// One scored id in a trace stage: the id plus its score, never its content.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TraceScore {
    id: String,
    score: f64,
}

impl TraceScore {
    /// Bounded traced record id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Finite score clamped to the accepted numeric range.
    pub fn score(&self) -> f64 {
        self.score
    }
}

/// One stage of a retrieval trace: latency, counts and bounded scores.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TraceStage {
    stage: TraceStageName,
    latency_ms: f64,
    count: usize,
    scores_total: usize,
    scores_truncated: bool,
    scores: Vec<TraceScore>,
}

impl TraceStage {
    /// Closed stage name.
    pub fn name(&self) -> TraceStageName {
        self.stage
    }

    /// Stage latency in milliseconds (finite, non-negative).
    pub fn latency_ms(&self) -> f64 {
        self.latency_ms
    }

    /// Number of rows the stage processed.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Total number of score rows offered to the stage before bounding.
    pub fn scores_total(&self) -> usize {
        self.scores_total
    }

    /// Whether the offered scores exceeded [`MAX_TRACE_SCORES`].
    pub fn scores_truncated(&self) -> bool {
        self.scores_truncated
    }

    /// Bounded score rows in canonical order.
    pub fn scores(&self) -> &[TraceScore] {
        &self.scores
    }
}

/// A per-stage retrieval trace artifact.
///
/// Fields are private and only constructible through the bounded builders, so
/// raw query text or record content has no slot to enter.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RetrievalTrace {
    schema: &'static str,
    query_digest: String,
    disclosure: &'static str,
    has_vectors: bool,
    stages: Vec<TraceStage>,
    counts: BTreeMap<String, u64>,
    digests: BTreeMap<String, String>,
}

fn sanitize_latency(latency_ms: f64) -> f64 {
    if latency_ms.is_finite() {
        latency_ms.max(0.0)
    } else {
        0.0
    }
}

fn sanitize_score(score: f64) -> f64 {
    if score.is_finite() { score } else { 0.0 }
}

impl RetrievalTrace {
    /// Starts a trace for `query`; the query is kept only as a hex digest.
    ///
    /// `has_vectors` discloses stored-vector availability and
    /// `has_semantic_provider` selects the semantic or keyword-only disclosure.
    pub fn new(query: &str, has_vectors: bool, has_semantic_provider: bool) -> Self {
        Self {
            schema: TRACE_SCHEMA_ID,
            query_digest: digest_hex(query),
            disclosure: if has_semantic_provider {
                SEMANTIC_DISCLOSURE
            } else {
                KEYWORD_ONLY_DISCLOSURE
            },
            has_vectors,
            stages: Vec::new(),
            counts: BTreeMap::new(),
            digests: BTreeMap::new(),
        }
    }

    /// Canonical schema id.
    pub fn schema(&self) -> &'static str {
        self.schema
    }

    /// Hex digest of the query (the query text is never retained).
    pub fn query_digest(&self) -> &str {
        &self.query_digest
    }

    /// Disclosure of the configured retrieval path.
    pub fn disclosure(&self) -> &'static str {
        self.disclosure
    }

    /// Whether stored vectors are available for this trace.
    pub fn has_vectors(&self) -> bool {
        self.has_vectors
    }

    /// Recorded stages in insertion order.
    pub fn stages(&self) -> &[TraceStage] {
        &self.stages
    }

    /// Counts recorded by name.
    pub fn counts(&self) -> &BTreeMap<String, u64> {
        &self.counts
    }

    /// Digests recorded by name.
    pub fn digests(&self) -> &BTreeMap<String, String> {
        &self.digests
    }

    /// Appends one bounded stage: finite non-negative latency, a count and at
    /// most [`MAX_TRACE_SCORES`] scored ids. Stages past
    /// [`MAX_TRACE_STAGES`] are dropped.
    pub fn stage(
        &mut self,
        name: TraceStageName,
        latency_ms: f64,
        count: usize,
        scores: &[(String, f64)],
    ) -> &mut Self {
        if self.stages.len() >= MAX_TRACE_STAGES {
            return self;
        }
        let scores_total = scores.len();
        let scores_truncated = scores_total > MAX_TRACE_SCORES;
        let bounded: Vec<TraceScore> = scores
            .iter()
            .take(MAX_TRACE_SCORES)
            .map(|(id, score)| TraceScore {
                id: truncate_utf8(id, MAX_TRACE_ID_BYTES),
                score: sanitize_score(*score),
            })
            .collect();
        self.stages.push(TraceStage {
            stage: name,
            latency_ms: sanitize_latency(latency_ms),
            count,
            scores_total,
            scores_truncated,
            scores: bounded,
        });
        self
    }

    /// Records a count under a validated name; invalid names are ignored.
    pub fn count(&mut self, name: &str, value: u64) -> &mut Self {
        if is_valid_name(name) && self.counts.len() < MAX_TRACE_ENTRIES {
            self.counts.insert(name.to_string(), value);
        }
        self
    }

    /// Records the hex digest of `data` under a validated name; `data` is
    /// never retained and invalid names are ignored.
    pub fn digest(&mut self, name: &str, data: &str) -> &mut Self {
        if is_valid_name(name) && self.digests.len() < MAX_TRACE_ENTRIES {
            self.digests
                .insert(name.to_string(), digest_hex(data));
        }
        self
    }
}
