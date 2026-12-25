//! Differential compatibility suite against the audited Python baseline.
//!
//! Scope of what this suite proves, stated honestly: it pins the **deterministic
//! stages** of the retrieval engine to the audited Python implementation, whose
//! reference values were read from `src/rhizoma/core/` at this branch:
//!
//! * the frozen result contract (`_apply_contract_keys` in
//!   `src/rhizoma/core/rhizoma_core.py`): the ten mandatory keys and
//!   `hybrid_score` as the only ordering key;
//! * the closed `degraded_reason` vocabulary (`MEMORY_REASONS` plus the
//!   retrieval/provider names) and its semantics: keyword-only with no provider,
//!   empty pool, provider error and lexical-gate abstention;
//! * exact parity rows for `query_features.analyze`, `fusion`
//!   (`WeightedFusion`, `RRFFusion`, `normalize_convex`, `normalize_logodds`),
//!   `dedup` (`normalize_tokens`, `shingles`, `jaccard`, `find_duplicates`),
//!   `tiering.tiers` and `gating.should_use_semantics`.
//!
//! What it does **not** prove: recall parity on the published 79-query corpus
//! (`bench/queries.jsonl`). That gate needs the corpus actually embedded and
//! run end to end; no number in `bench/results/summary.json` (published
//! recall@1 0.430 keyword / 0.665 semantic, 70 docs / 79 queries) is asserted
//! or implied here. The engine has no embedding provider in this workspace
//! (FASE 3 `rhizoma-ai` tier) and the corpus was not run.
//!
//! Additive Rust-only rules that intentionally differ from the Python record
//! are listed next to the test that covers them, never silently folded into the
//! parity rows.

mod common;

use rhizoma_domain::{DegradedReason, MemoryKind};
use rhizoma_intelligence::AbstainReason;
use rhizoma_retrieval::{
    Capabilities, DedupCandidate, DedupConfig, FusionMode, PlanSelector, RecordSet, Retriever,
    RulePlanSelector, SearchHit, SearchRequest, Strategy, Tier, WeightedFusion, analyze,
    find_duplicates, fuse, jaccard, keep_indices, lexical_gate_opens, normalize_convex,
    normalize_logodds, normalize_tokens, shingles, tiers,
};

use common::{BagEmbedder, OrderReranker, SteppingClock, TableVectors, candidate, id};

/// The ten mandatory keys of `_apply_contract_keys`
/// (`src/rhizoma/core/rhizoma_core.py:958-970`), verbatim.
const MANDATORY_HIT_KEYS: [&str; 10] = [
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
];

fn sorted_keys(value: &serde_json::Value) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .expect("a serialized object")
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

fn records() -> RecordSet {
    RecordSet::new(vec![
        candidate(
            "r1",
            "el servidor reinicia la cache del servidor",
            MemoryKind::Semantic,
        ),
        candidate(
            "r2",
            "el servidor reinicia la cache lentamente",
            MemoryKind::Semantic,
        ),
    ])
}

/// A healthy, non-degraded search: every capability available and working.
fn healthy_result() -> rhizoma_retrieval::SearchResult {
    let records = records();
    let embedder = BagEmbedder::working();
    let reranker = OrderReranker::descending();
    let vectors = TableVectors::new(vec![
        (id("r1"), vec![1.0, 1.0, 0.0]),
        (id("r2"), vec![0.5, 0.5, 0.0]),
    ]);
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: Some(&reranker),
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };
    retriever.search(&SearchRequest::new("servidor reinicia la cache"))
}

// ---------------------------------------------------------------------------
// 1. Frozen result contract
// ---------------------------------------------------------------------------

#[test]
fn every_hit_carries_the_ten_mandatory_keys_and_nothing_from_a_lower_layer() {
    let result = healthy_result();
    assert!(!result.results.is_empty(), "a healthy search returns rows");
    assert_eq!(
        result.degraded_reason, None,
        "a healthy search is not degraded"
    );

    for hit in &result.results {
        let value = serde_json::to_value(hit).expect("SearchHit serializes");
        for key in MANDATORY_HIT_KEYS {
            assert!(
                value.get(key).is_some(),
                "mandatory contract key {key} is present"
            );
        }
        // The one additive key: the typed closed reason. It is always present
        // (null when the row did not degrade), which is the Rust type-safe
        // spelling of the audited "a degraded row carries degraded_reason on top
        // of the ten keys" rule (`_keyword_result_row`).
        assert_eq!(
            sorted_keys(&value),
            {
                let mut keys: Vec<String> = MANDATORY_HIT_KEYS
                    .iter()
                    .map(|key| key.to_string())
                    .collect();
                keys.push("degraded_reason".to_string());
                keys.sort();
                keys
            },
            "no internal field (tags, created_at/updated_at view, score_parts) leaks into a hit"
        );
        assert!(
            value
                .get("degraded_reason")
                .is_some_and(serde_json::Value::is_null),
            "a healthy row carries degraded_reason = null"
        );
    }

    // `hybrid_score` is the only ordering key: the pool is descending in it.
    for pair in result.results.windows(2) {
        assert!(
            pair[0].hybrid_score >= pair[1].hybrid_score,
            "results are ordered by hybrid_score descending"
        );
    }
    // And the ten numeric keys are numbers, not strings.
    let value = serde_json::to_value(&result.results[0]).expect("SearchHit serializes");
    for key in [
        "keyword_score",
        "semantic_score",
        "rerank_score",
        "fusion_score",
        "hybrid_score",
    ] {
        assert!(value[key].is_number(), "{key} stays a JSON number");
    }
    assert!(value["id"].is_string(), "id is the record id string");
}

#[test]
fn a_degraded_row_states_the_closed_reason_on_top_of_the_ten_keys() {
    let records = records();
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    let hit: &SearchHit = &result.results[0];
    let value = serde_json::to_value(hit).expect("SearchHit serializes");
    for key in MANDATORY_HIT_KEYS {
        assert!(value.get(key).is_some(), "mandatory key {key} survives");
    }
    assert_eq!(
        value["degraded_reason"],
        serde_json::json!("no_semantic_provider"),
        "the audited `_auto_fallback_reason` string verbatim"
    );
}

#[test]
fn the_result_envelope_has_the_documented_key_set() {
    let result = healthy_result();
    let value = serde_json::to_value(&result).expect("SearchResult serializes");
    let mut keys = sorted_keys(&value);
    keys.sort();
    let mut expected = vec![
        "abstained",
        "abstain_reason",
        "degraded_reason",
        "degraded_reasons",
        "explanations",
        "features",
        "plan_trace",
        "results",
    ];
    expected.sort_unstable();
    assert_eq!(keys, expected);

    let trace = serde_json::to_value(&result.plan_trace).expect("PlanTrace serializes");
    for key in [
        "plan_id",
        "rule_id",
        "rule_reason",
        "plan_reason",
        "strategies",
        "fusion_name",
        "pool_width",
        "top_k",
        "rerank_depth",
        "plan_version",
        "degraded_reasons",
        "abstained",
        "stages",
        "total_duration_ms",
        "analyzer_version",
    ] {
        assert!(
            trace.get(key).is_some(),
            "plan trace carries the explainable decision field {key}"
        );
    }
    assert_eq!(
        result.explanations.len(),
        result.results.len(),
        "one explanation per returned hit"
    );
    assert_eq!(
        result.plan_trace.pool_width.max(result.plan_trace.top_k),
        result.plan_trace.pool_width,
        "pool_width is never narrower than top_k"
    );
    assert_eq!(
        result.plan_trace.rerank_depth, 20,
        "the audited default rerank depth `[Declarado]`"
    );
}

// ---------------------------------------------------------------------------
// 2. Closed `degraded_reason` vocabulary and its semantics
// ---------------------------------------------------------------------------

/// The closed vocabulary: the audited `MEMORY_REASONS` verbatim
/// (`docs/architecture-evolution/MEMORY_INTELLIGENCE.md:206`) followed by the
/// audited retrieval/provider names (`RELATED_REASONS` in
/// `src/rhizoma/core/rhizoma_core.py:1741` plus the fusion/cache names this
/// design adds on top).
const CLOSED_VOCABULARY: [&str; 17] = [
    "memory_unavailable",
    "no_embeddings",
    "empty_content",
    "dimension_mismatch",
    "no_temporal_fields",
    "no_access_history",
    "unknown_pair_kind",
    "llm_budget_exhausted",
    "no_semantic_provider",
    "graph_provider_unavailable",
    "provider_without_token_vectors",
    "engram_unavailable",
    "empty_corpus_embedding",
    "provider_error",
    "no_candidates",
    "degraded_fusion",
    "cache_corrupt",
];

#[test]
fn the_degraded_reason_vocabulary_is_closed_and_matches_the_audited_names() {
    let names: Vec<&str> = DegradedReason::ALL.iter().map(|r| r.as_str()).collect();
    assert_eq!(
        names, CLOSED_VOCABULARY,
        "exactly these names, in this order"
    );
    // The first eight are `MEMORY_REASONS`, verbatim and in the same order.
    assert_eq!(
        &names[..8],
        &[
            "memory_unavailable",
            "no_embeddings",
            "empty_content",
            "dimension_mismatch",
            "no_temporal_fields",
            "no_access_history",
            "unknown_pair_kind",
            "llm_budget_exhausted",
        ]
    );
    // Serialization is the closed string, and every name round-trips.
    for reason in DegradedReason::ALL {
        let json = serde_json::to_value(reason).expect("DegradedReason serializes");
        assert_eq!(json, serde_json::json!(reason.as_str()));
        let parsed: DegradedReason =
            serde_json::from_value(json).expect("DegradedReason deserializes");
        assert_eq!(parsed, reason);
    }
}

#[test]
fn no_provider_answers_on_the_keyword_path_and_says_no_semantic_provider() {
    let records = records();
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));

    // Semantic parity with the audited keyword fallback: the answer exists, the
    // reason is the audited string, the ordering key is the keyword score.
    assert_eq!(result.results.len(), 2);
    assert_eq!(
        result.degraded_reason,
        Some(DegradedReason::NoSemanticProvider)
    );
    assert_eq!(
        result.plan_trace.degraded_reasons,
        vec![DegradedReason::NoSemanticProvider]
    );
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
    for hit in &result.results {
        assert_eq!(
            hit.degraded_reason,
            Some(DegradedReason::NoSemanticProvider)
        );
        assert_eq!(hit.semantic_score, 0.0);
        assert_eq!(hit.rerank_score, 0.0);
        assert_eq!(hit.fusion_score, hit.keyword_score);
        assert_eq!(hit.hybrid_score, hit.keyword_score);
        assert!(hit.keyword_score > 0.0);
    }
}

#[test]
fn an_empty_pool_is_an_explainable_empty_with_no_candidates() {
    let empty = RecordSet::new(Vec::new());
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &empty,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(result.results.is_empty());
    assert_eq!(result.degraded_reason, Some(DegradedReason::NoCandidates));
    assert!(
        result
            .degraded_reasons
            .contains(&DegradedReason::NoCandidates)
    );
    assert!(result.abstained, "an empty pool abstains");
    assert_eq!(result.abstain_reason, Some(AbstainReason::LowLexicalSignal));
}

#[test]
fn a_provider_error_degrades_to_the_keyword_floor_and_names_provider_error() {
    let records = records();
    let embedder = BagEmbedder::failing();
    let vectors = TableVectors::new(vec![
        (id("r1"), vec![1.0, 1.0, 0.0]),
        (id("r2"), vec![0.5, 0.5, 0.0]),
    ]);
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &records,
        embedder: Some(&embedder),
        reranker: None,
        vectors: Some(&vectors),
        graph: None,
        capabilities: Capabilities::full(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor reinicia la cache"));
    assert_eq!(
        result.results.len(),
        2,
        "never fails hard: the keyword pool is still returned"
    );
    assert_eq!(result.degraded_reason, Some(DegradedReason::ProviderError));
    assert_eq!(result.plan_trace.fusion_name, "Keyword-Only");
    for hit in &result.results {
        assert_eq!(hit.semantic_score, 0.0);
        assert_eq!(hit.hybrid_score, hit.keyword_score);
    }
}

#[test]
fn the_lexical_gate_abstains_where_the_audited_gate_opens() {
    // Audited `should_use_semantics` reference rows (see §4): a flat pool opens
    // the gate, so the engine records an abstention with the closed reason; a
    // clear lexical winner closes it and the engine records none.
    let flat = RecordSet::new(vec![
        candidate("r1", "servidor", MemoryKind::Semantic),
        candidate("r2", "servidor", MemoryKind::Semantic),
    ]);
    let clock = SteppingClock::new(1_000, 5);
    let selector = RulePlanSelector::new();
    let retriever = Retriever {
        selector: &selector,
        records: &flat,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(result.abstained, "a flat lexical pool is inconclusive");
    assert_eq!(result.abstain_reason, Some(AbstainReason::LowLexicalSignal));
    assert!(result.plan_trace.abstained);
    // Abstention is an explainable empty-free answer: results are still served.
    assert_eq!(result.results.len(), 2);

    let confident = RecordSet::new(vec![
        candidate("r1", "servidor servidor servidor", MemoryKind::Semantic),
        candidate("r2", "grafo", MemoryKind::Semantic),
        candidate("r3", "cache", MemoryKind::Semantic),
    ]);
    let retriever = Retriever {
        selector: &selector,
        records: &confident,
        embedder: None,
        reranker: None,
        vectors: None,
        graph: None,
        capabilities: Capabilities::keyword_only(),
        clock: &clock,
    };
    let result = retriever.search(&SearchRequest::new("servidor"));
    assert!(!result.abstained);
    assert_eq!(result.abstain_reason, None);
    assert!(!result.plan_trace.abstained);
}

// ---------------------------------------------------------------------------
// 3. Query-feature reference rows (`query_features.analyze`)
// ---------------------------------------------------------------------------

struct QueryRow {
    query: &'static str,
    /// Python reference `normalized`.
    normalized: &'static str,
    /// Python reference `n_terms`.
    n_terms: usize,
    has_identifier: bool,
    identifiers: &'static [&'static str],
    has_quoted_term: bool,
    quoted_terms: &'static [&'static str],
    paraphrase_score: f64,
    temporal_cues: &'static [&'static str],
    relational_cues: &'static [&'static str],
    breadth_cues: &'static [&'static str],
    ambiguity: f64,
    /// Python reference `expected_candidate_count`.
    expected_candidate_count: &'static str,
    query_class: &'static str,
}

/// Observed Python reference rows (`analyze` from
/// `src/rhizoma/core/query_features.py`, analyzer version `"1"`): the five
/// reference queries of `docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md` §3
/// plus an accent-folding row, a quoted-term row, two underscore-identifier
/// rows and the empty query.
///
/// Every version-1 field below is asserted for exact equality. The Rust
/// analyser is `ANALYZER_VERSION = "2"`: it adds the two Rust-only cue vectors
/// `episodic_cues` and `intent_cues` (see the test after this table) and leaves
/// every version-1 field untouched — which is why the recorded rows carry no
/// `episodic_cues`/`intent_cues` expectation and the version field is asserted
/// separately rather than compared to the Python `"1"`.
const QUERY_ROWS: [QueryRow; 10] = [
    QueryRow {
        query: "¿Qué significa configurar la API key?",
        normalized: "que significa configurar la api key",
        n_terms: 4,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.6,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "medium",
        query_class: "paraphrase",
    },
    QueryRow {
        query: "¿Dónde está definida NAN_API_KEY?",
        normalized: "donde esta definida nan_api_key",
        n_terms: 3,
        has_identifier: true,
        identifiers: &["NAN_API_KEY"],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "low",
        query_class: "lexical",
    },
    QueryRow {
        query: "¿Qué cambió en la configuración desde octubre?",
        normalized: "que cambio en la configuracion desde octubre",
        n_terms: 4,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &["desde", "octubre"],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "medium",
        query_class: "temporal",
    },
    QueryRow {
        query: "¿Qué proyectos utilizan el mismo proveedor?",
        normalized: "que proyectos utilizan el mismo proveedor",
        n_terms: 4,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.8,
        temporal_cues: &[],
        relational_cues: &["utilizan", "mismo"],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "medium",
        query_class: "relational",
    },
    QueryRow {
        query: "Encuentra todos los recuerdos relacionados con este proyecto.",
        normalized: "encuentra todos los recuerdos relacionados con este proyecto",
        n_terms: 5,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &["relacionados"],
        breadth_cues: &["todos"],
        ambiguity: 0.0,
        expected_candidate_count: "high",
        query_class: "relational",
    },
    QueryRow {
        query: "configuración",
        normalized: "configuracion",
        n_terms: 1,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "low",
        query_class: "conceptual",
    },
    QueryRow {
        query: "buscar \"cache del servidor\"",
        normalized: "buscar cache del servidor",
        n_terms: 3,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: true,
        quoted_terms: &["cache del servidor"],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "low",
        query_class: "lexical",
    },
    // Underscore identifiers stay one token, like Python `dedup._WORD = r"\w+"`.
    QueryRow {
        query: "foo_bar baz_qux",
        normalized: "foo_bar baz_qux",
        n_terms: 2,
        has_identifier: true,
        identifiers: &["foo_bar", "baz_qux"],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "low",
        query_class: "lexical",
    },
    // The tag marker is dropped before tokenizing; the underscore stays inside
    // the token, exactly as the Python analyser reports it.
    QueryRow {
        query: "NAN_API_KEY #rust_lang",
        normalized: "nan_api_key rust_lang",
        n_terms: 2,
        has_identifier: true,
        identifiers: &["NAN_API_KEY", "rust_lang"],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 0.0,
        expected_candidate_count: "low",
        query_class: "lexical",
    },
    QueryRow {
        query: "",
        normalized: "",
        n_terms: 0,
        has_identifier: false,
        identifiers: &[],
        has_quoted_term: false,
        quoted_terms: &[],
        paraphrase_score: 0.0,
        temporal_cues: &[],
        relational_cues: &[],
        breadth_cues: &[],
        ambiguity: 1.0,
        expected_candidate_count: "low",
        query_class: "unknown",
    },
];

fn owned(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

#[test]
fn query_features_match_the_audited_python_reference_rows() {
    for row in &QUERY_ROWS {
        let features = analyze(row.query);
        assert_eq!(features.query, row.query, "query text is kept verbatim");
        assert_eq!(features.normalized, row.normalized, "row {}", row.query);
        assert_eq!(features.n_terms, row.n_terms, "row {}", row.query);
        assert_eq!(
            features.has_identifier, row.has_identifier,
            "row {}",
            row.query
        );
        assert_eq!(
            features.identifiers,
            owned(row.identifiers),
            "row {}",
            row.query
        );
        assert_eq!(
            features.has_quoted_term, row.has_quoted_term,
            "row {}",
            row.query
        );
        assert_eq!(
            features.quoted_terms,
            owned(row.quoted_terms),
            "row {}",
            row.query
        );
        assert_eq!(
            features.paraphrase_score, row.paraphrase_score,
            "row {}",
            row.query
        );
        assert_eq!(
            features.temporal_cues,
            owned(row.temporal_cues),
            "row {}",
            row.query
        );
        assert_eq!(
            features.relational_cues,
            owned(row.relational_cues),
            "row {}",
            row.query
        );
        assert_eq!(
            features.breadth_cues,
            owned(row.breadth_cues),
            "row {}",
            row.query
        );
        assert_eq!(features.ambiguity, row.ambiguity, "row {}", row.query);
        assert_eq!(
            features.expected_candidate_count.as_str(),
            row.expected_candidate_count,
            "row {}",
            row.query
        );
        assert_eq!(
            features.query_class.as_str(),
            row.query_class,
            "row {}",
            row.query
        );
    }
}

/// Exact parity on the identifier row that used to diverge: the Rust analyser
/// now normalizes `NAN_API_KEY` exactly as the audited Python
/// `query_features.analyze` does, because `rhizoma_index::tokenize` keeps `_`
/// as a word character like Python's `dedup._WORD = re.compile(r"\w+", re.UNICODE)`.
///
/// `normalized` and `n_terms` are the two fields the old divergence moved; the
/// identifier, the class, every cue vector and the R1 decision match too.
#[test]
fn the_underscore_identifier_row_matches_the_python_tokenizer_exactly() {
    let features = analyze("¿Dónde está definida NAN_API_KEY?");
    assert_eq!(features.normalized, "donde esta definida nan_api_key");
    assert_eq!(features.n_terms, 3);
    assert_eq!(features.expected_candidate_count.as_str(), "low");

    assert_eq!(features.identifiers, owned(&["NAN_API_KEY"]));
    assert!(features.has_identifier);
    assert_eq!(features.query_class.as_str(), "lexical");
    assert_eq!(features.paraphrase_score, 0.0);
    assert_eq!(features.ambiguity, 0.0);
    assert!(features.temporal_cues.is_empty());
    assert!(features.relational_cues.is_empty());
    assert!(features.breadth_cues.is_empty());
    // The router still takes R1 (identifier lookup), exactly as the audited
    // §3 row 2 requires.
    let plan = RulePlanSelector::new().select(
        &rhizoma_retrieval::Query::with_default_top_k("¿Dónde está definida NAN_API_KEY?"),
        &features,
        &Capabilities::full(),
    );
    assert_eq!(plan.rule_id, rhizoma_retrieval::RuleId::R1);
    assert_eq!(plan.strategies, vec![Strategy::LexicalOnly]);
}

#[test]
fn the_analyzer_version_is_the_additive_rust_version_two() {
    // Documented divergence, not a silent drift: the Python reference rows are
    // analyzer version "1"; the Rust analyser is "2" because it adds two cue
    // vectors the Python extractor does not have. A decision recorded under one
    // version must not be compared with one recorded under the other.
    let features = analyze("¿Dónde está definida NAN_API_KEY?");
    assert_eq!(features.analyzer_version, "2");
    assert_eq!(rhizoma_retrieval::ANALYZER_VERSION, "2");
    // The additive cues are empty on every Python reference row (checked here on
    // one row and in the loop above through the version-1 equality).
    for row in &QUERY_ROWS {
        let features = analyze(row.query);
        assert!(
            features.episodic_cues.is_empty(),
            "no episodic cue on Python reference row {}",
            row.query
        );
        assert!(
            features.intent_cues.is_empty(),
            "no intent cue on Python reference row {}",
            row.query
        );
    }
}

#[test]
fn the_additive_rust_only_cues_are_documented_and_deterministic() {
    // Rust-only additive rule (analyzer version 2, not present in the audited
    // Python version 1). Recorded here so the divergence is explicit: these two
    // vectors come from a vocabulary the Python extractor does not run, and
    // nothing else about the row moves.
    let episodic = analyze("cuándo ocurrió la sesión");
    assert_eq!(
        episodic.episodic_cues,
        owned(&["cuando", "ocurrio", "sesion"])
    );
    assert_eq!(episodic.intent_cues, Vec::<String>::new());
    let first = analyze("cuándo ocurrió la sesión");
    assert_eq!(
        episodic, first,
        "the analyser is deterministic over identical input"
    );

    let intent = analyze("tengo que terminar la tarea pendiente");
    assert_eq!(
        intent.intent_cues,
        owned(&["tengo que", "tarea", "pendiente"]),
        "longest marker first, query order preserved"
    );
    assert_eq!(intent.episodic_cues, Vec::<String>::new());
}

// ---------------------------------------------------------------------------
// 4. Fusion reference rows (`fusion.py`)
// ---------------------------------------------------------------------------

const ROW_KEYWORD: [f64; 4] = [0.9, 0.6, 0.3, 0.0];
const ROW_SEMANTIC: [f64; 4] = [0.2, 0.8, 0.5, 0.1];
const ROW_RERANK: [f64; 4] = [0.4, 0.9, 0.1, 0.7];

#[test]
fn weighted_fusion_matches_the_audited_reference_row_bit_for_bit() {
    let weights = WeightedFusion::default();
    assert_eq!(weights.w_keyword, 0.2);
    assert_eq!(weights.w_semantic, 0.5);
    assert_eq!(weights.w_rerank, 0.3);
    assert_eq!(weights.name(), "Weighted(k=0.2, s=0.5, r=0.3)");

    let fused = weights.fuse(&ROW_KEYWORD, &ROW_SEMANTIC, &ROW_RERANK);
    // Observed `WeightedFusion().fuse(...)` from `src/rhizoma/core/fusion.py`.
    assert_eq!(
        fused,
        vec![0.4, 0.79, 0.33999999999999997, 0.26],
        "the audited default weights 0.2/0.5/0.3, bit for bit"
    );

    // And the same row through the mode dispatcher the engine uses.
    let dispatched = fuse(
        FusionMode::Weighted,
        &weights,
        &ROW_KEYWORD,
        &ROW_SEMANTIC,
        &ROW_RERANK,
    )
    .expect("weighted fusion");
    assert_eq!(dispatched, fused);
}

#[test]
fn reciprocal_rank_fusion_matches_the_audited_reference_row_bit_for_bit() {
    let weights = WeightedFusion::default();
    let fused = fuse(
        FusionMode::ReciprocalRank,
        &weights,
        &ROW_KEYWORD,
        &ROW_SEMANTIC,
        &ROW_RERANK,
    )
    .expect("rrf fusion");
    // Observed `RRFFusion().fuse(...)` from `src/rhizoma/core/fusion.py`
    // (k = 60, one-based ranks, descending stable sort).
    assert_eq!(
        fused,
        vec![
            0.04813947436898257,
            0.048915917503966164,
            0.04762704813108039,
            0.047379032258064516,
        ]
    );
    assert_eq!(rhizoma_retrieval::RRFFusion::default().name(), "RRF(k=60)");
    assert_eq!(rhizoma_retrieval::DEFAULT_RRF_K, 60);
}

#[test]
fn the_normalisers_match_the_audited_reference_rows() {
    // Observed `normalize_convex([0.9, 0.6, 0.3, 0.0])` and the flat pool.
    assert_eq!(
        normalize_convex(&ROW_KEYWORD),
        vec![1.0, 0.6666666666666666, 0.3333333333333333, 0.0]
    );
    assert_eq!(
        normalize_convex(&[0.5, 0.5]),
        vec![0.5, 0.5],
        "a collapsed range is neutral, never a division by zero"
    );
    assert_eq!(normalize_convex(&[]), Vec::<f64>::new());

    // Observed `normalize_logodds([0.9, 0.6, 0.3, 0.0], 1.0)`.
    let logodds = normalize_logodds(&ROW_KEYWORD, 1.0).expect("positive k");
    assert_eq!(
        logodds,
        vec![
            0.7927596386881282,
            0.609976537442338,
            0.39002346255766196,
            0.20724036131187187,
        ]
    );
    // The audited refusal: `k <= 0` is rejected, never silently reversed.
    assert!(normalize_logodds(&ROW_KEYWORD, 0.0).is_err());
    assert!(normalize_logodds(&ROW_KEYWORD, -1.0).is_err());
    assert_eq!(
        fuse(
            FusionMode::Convex,
            &WeightedFusion::default(),
            &ROW_KEYWORD,
            &ROW_SEMANTIC,
            &ROW_RERANK
        )
        .expect("convex fusion")
        .len(),
        4
    );
    assert_eq!(
        fuse(
            FusionMode::LogOdds,
            &WeightedFusion::default(),
            &ROW_KEYWORD,
            &ROW_SEMANTIC,
            &ROW_RERANK
        )
        .expect("log-odds fusion")
        .len(),
        4
    );
}

// ---------------------------------------------------------------------------
// 5. Dedup reference rows (`dedup.py`)
// ---------------------------------------------------------------------------

#[test]
fn dedup_tokenisation_shingles_and_jaccard_match_the_audited_reference_rows() {
    assert_eq!(
        normalize_tokens("Configuración del servidor!"),
        owned(&["configuracion", "del", "servidor"]),
        "case, accents and punctuation folded through one tokenizer"
    );
    let tokens = normalize_tokens("el servidor reinicia la cache del servidor");
    assert_eq!(
        shingles(&tokens, 3).expect("3-shingles"),
        owned(&[
            "cache del servidor",
            "el servidor reinicia",
            "la cache del",
            "reinicia la cache",
            "servidor reinicia la",
        ]),
        "sorted set of overlapping 3-token windows"
    );

    let cases: [(&str, &str, f64); 4] = [
        // identical text
        (
            "el servidor reinicia la cache del servidor",
            "el servidor reinicia la cache del servidor",
            1.0,
        ),
        // one clause changed
        (
            "el servidor reinicia la cache del servidor",
            "el servidor reinicia la cache lentamente",
            0.5,
        ),
        // same bag of words, different order: a bag is not a sentence
        (
            "la cache reinicia el servidor",
            "el servidor reinicia la cache",
            0.0,
        ),
        // no evidence is not duplication
        ("", "el servidor", 0.0),
    ];
    for (left, right, expected) in cases {
        let left_shingles = shingles(&normalize_tokens(left), 3).expect("left shingles");
        let right_shingles = shingles(&normalize_tokens(right), 3).expect("right shingles");
        assert_eq!(
            jaccard(&left_shingles, &right_shingles),
            expected,
            "jaccard({left:?}, {right:?})"
        );
    }
    assert_eq!(jaccard(&[], &[]), 0.0);
}

#[test]
fn find_duplicates_matches_the_audited_reference_group() {
    let config = DedupConfig::default();
    assert_eq!(config.threshold, 0.8);
    assert_eq!(config.shingle_size, 3);
    assert_eq!(rhizoma_retrieval::DEFAULT_DEDUP_THRESHOLD, 0.8);

    let pool = vec![
        DedupCandidate {
            id: id("r1"),
            content: "el servidor reinicia la cache del servidor".to_string(),
            hybrid_score: 0.42,
        },
        DedupCandidate {
            id: id("r2"),
            content: "el servidor reinicia la cache del servidor".to_string(),
            hybrid_score: 0.91,
        },
        DedupCandidate {
            id: id("r3"),
            content: "la cache reinicia el servidor".to_string(),
            hybrid_score: 0.50,
        },
        DedupCandidate {
            id: id("r4"),
            content: "el grafo conecta entidades".to_string(),
            hybrid_score: 0.77,
        },
    ];

    // Observed `find_duplicates(pool)` from `src/rhizoma/core/dedup.py`: one
    // group, winner index 1 (highest hybrid_score), suppressed index 0.
    //
    // Honest difference: the Python module uses banded LSH to *propose* pairs
    // and then decides every proposed pair with the same explicit jaccard rule.
    // This port compares every pair of the bounded pool directly, so its
    // decision set is the documented rule's without the LSH false-negative
    // risk. On this row both agree exactly.
    let groups = find_duplicates(&pool, &config).expect("valid config");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].winner_index, 1);
    assert_eq!(groups[0].suppressed_indices, vec![0]);
    assert_eq!(groups[0].similarity, 1.0);
    assert_eq!(groups[0].winner_id, id("r2"));
    assert_eq!(groups[0].suppressed_ids, vec![id("r1")]);

    // The engine-facing view of the same decision.
    assert_eq!(
        keep_indices(&pool, &config).expect("keep indices"),
        vec![1, 2, 3]
    );
    // Tie on hybrid_score goes to the earlier arrival, deterministically.
    let tie = vec![
        DedupCandidate {
            id: id("a"),
            content: "el servidor reinicia la cache".to_string(),
            hybrid_score: 0.5,
        },
        DedupCandidate {
            id: id("b"),
            content: "el servidor reinicia la cache".to_string(),
            hybrid_score: 0.5,
        },
    ];
    let groups = find_duplicates(&tie, &config).expect("valid config");
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].winner_index, 0);
    assert_eq!(groups[0].suppressed_indices, vec![1]);
}

// ---------------------------------------------------------------------------
// 6. Tiering reference rows (`tiering.py`)
// ---------------------------------------------------------------------------

#[test]
fn tiering_matches_the_audited_reference_rows() {
    let cases: [(&[f64], &[&str]); 5] = [
        (
            &[0.9, 0.5, 0.4, 0.3, 0.2],
            &["smart", "weak", "weak", "weak", "weak"],
        ),
        (&[0.3, 0.3, 0.3], &["weak", "weak", "weak"]),
        (&[0.7], &["weak"]),
        (&[0.9, 0.1], &["smart", "weak"]),
        (&[], &[]),
    ];
    for (scores, expected) in cases {
        let labels: Vec<&str> = tiers(scores, 1).iter().map(|tier| tier.as_str()).collect();
        assert_eq!(labels, expected, "tiers({scores:?})");
    }
    // The serialized tier strings are the audited vocabulary.
    assert_eq!(Tier::Smart.as_str(), "smart");
    assert_eq!(Tier::Soft.as_str(), "soft");
    assert_eq!(Tier::Weak.as_str(), "weak");
    assert_eq!(
        serde_json::to_value(Tier::Smart).expect("Tier serializes"),
        serde_json::json!("smart")
    );
    // `min_results` floors how many results a query returns, never a tier.
    let base: Vec<Tier> = tiers(&[0.9, 0.5, 0.5], 1);
    let floored: Vec<Tier> = tiers(&[0.9, 0.5, 0.5], 10);
    assert_eq!(base, floored);
}

#[test]
fn a_soft_tier_row_exists_and_is_stable() {
    // A pool with a clear but non-outlier leader: the middle row falls in
    // `soft` (z > 0.5) while the leader takes `smart` by margin.
    let scores = [1.0, 0.99, 0.70, 0.40, 0.30, 0.20, 0.10];
    let labels: Vec<Tier> = tiers(&scores, 1);
    assert_eq!(labels[0], Tier::Smart, "the leader wins by margin");
    assert!(
        labels.contains(&Tier::Soft),
        "a middle row sits above the pool mean"
    );
    assert!(labels.contains(&Tier::Weak), "the tail stays weak");
    // Deterministic: the same pool twice is the same labels.
    assert_eq!(labels, tiers(&scores, 1));
}

// ---------------------------------------------------------------------------
// 7. Gating reference rows (`gating.should_use_semantics`)
// ---------------------------------------------------------------------------

#[test]
fn gating_matches_the_audited_reference_rows() {
    let cases: [(&[f64], bool); 5] = [
        // Observed `should_use_semantics` rows from
        // `src/rhizoma/core/gating.py` (min_margin 0.1, min_top_score 0.1).
        (&[0.4, 0.4, 0.4], true),
        (&[0.9, 0.1, 0.1], false),
        (&[], true),
        (&[0.9], false),
        (&[0.2, 0.1], true),
    ];
    for (scores, expected) in cases {
        assert_eq!(
            lexical_gate_opens(scores),
            expected,
            "should_use_semantics({scores:?})"
        );
    }
    // The thresholds are the audited public constants, not numbers in a body.
    assert_eq!(rhizoma_intelligence::DEFAULT_MIN_MARGIN, 0.1);
    assert_eq!(rhizoma_intelligence::DEFAULT_MIN_TOP_SCORE, 0.1);
}

// ---------------------------------------------------------------------------
// 8. Keyword-only engine path parity (deterministic, no provider, no network)
// ---------------------------------------------------------------------------

#[test]
fn the_keyword_only_engine_path_is_deterministic_across_runs() {
    let query = "servidor reinicia la cache";
    let run = || {
        let records = RecordSet::new(vec![
            candidate(
                "r1",
                "el servidor reinicia la cache del servidor",
                MemoryKind::Semantic,
            ),
            candidate(
                "r2",
                "el servidor reinicia la cache lentamente",
                MemoryKind::Semantic,
            ),
            candidate("r3", "el grafo conecta entidades", MemoryKind::Semantic),
        ]);
        let clock = SteppingClock::new(1_000, 5);
        let selector = RulePlanSelector::new();
        let retriever = Retriever {
            selector: &selector,
            records: &records,
            embedder: None,
            reranker: None,
            vectors: None,
            graph: None,
            capabilities: Capabilities::keyword_only(),
            clock: &clock,
        };
        retriever.search(&SearchRequest::new(query))
    };
    let first = run();
    let second = run();
    // Everything except the injected-clock latencies is byte-identical.
    assert_eq!(first.results, second.results);
    assert_eq!(first.features, second.features);
    assert_eq!(first.explanations, second.explanations);
    assert_eq!(first.plan_trace.plan_id, second.plan_trace.plan_id);
    assert_eq!(first.plan_trace.rule_id, second.plan_trace.rule_id);
    assert_eq!(
        first.plan_trace.degraded_reasons,
        second.plan_trace.degraded_reasons
    );
    // And the keyword scores match the lexical layer's own coefficient.
    for hit in &first.results {
        assert_eq!(
            hit.keyword_score,
            rhizoma_index::keyword_score(query, &hit.content)
        );
    }
}
