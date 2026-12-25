//! Shared test doubles for the retrieval tests: an advancing clock and
//! deterministic provider doubles. No test double claims to be a model: the
//! embedder/re-ranker/vector/graph ports are declared by the crate and
//! implemented here only to observe that the engine calls them and how it
//! degrades when they fail.

#![allow(dead_code)]

use std::sync::Mutex;

use rhizoma_domain::{Clock, MemoryId, MemoryKind, Timestamp};
use rhizoma_retrieval::{
    Candidate, EmbedRole, Embedder, GraphProvider, GraphRelation, GraphRequest, RetrievalError,
    RetrievalResult, Reranker, VectorEntry, VectorSource,
};

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

pub fn ts(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis).expect("valid timestamp")
}

pub fn candidate(raw_id: &str, content: &str, kind: MemoryKind) -> Candidate {
    Candidate::new(id(raw_id), content, kind)
}

/// Advances by a fixed step on every read, so reported latencies are observable.
pub struct SteppingClock {
    current: Mutex<i64>,
    step: i64,
}

impl SteppingClock {
    pub fn new(start_ms: i64, step: i64) -> Self {
        Self {
            current: Mutex::new(start_ms),
            step,
        }
    }
}

impl Clock for SteppingClock {
    fn now(&self) -> Timestamp {
        let mut guard = self.current.lock().expect("clock lock");
        let value = *guard;
        *guard += self.step;
        ts(value)
    }
}

/// Deterministic bag-of-words embedding over three dimensions.
pub struct BagEmbedder {
    pub fail: bool,
}

impl BagEmbedder {
    pub fn working() -> Self {
        Self { fail: false }
    }

    pub fn failing() -> Self {
        Self { fail: true }
    }

    fn vector(text: &str) -> Vec<f32> {
        let tokens = rhizoma_index::tokenize(text);
        let count = |needle: &str| {
            tokens
                .iter()
                .filter(|token| token.as_str() == needle)
                .count() as f32
        };
        vec![count("cache") + 0.5, count("servidor"), count("grafo")]
    }
}

impl Embedder for BagEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if self.fail {
            return Err(RetrievalError::EmbedderFailed("boom".to_string()));
        }
        Ok(texts.iter().map(|text| Self::vector(text)).collect())
    }

    fn name(&self) -> String {
        "bag".to_string()
    }
}

/// Reranker returning descending scores in document order, recording each call.
pub struct OrderReranker {
    pub mode: RerankMode,
    pub calls: Mutex<Vec<Vec<String>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RerankMode {
    Descending,
    Empty,
    Fail,
    Mismatched,
}

impl OrderReranker {
    pub fn descending() -> Self {
        Self {
            mode: RerankMode::Descending,
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn new(mode: RerankMode) -> Self {
        Self {
            mode,
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn recorded(&self) -> Vec<Vec<String>> {
        self.calls.lock().expect("calls lock").clone()
    }
}

impl Reranker for OrderReranker {
    fn rerank(&self, _query: &str, documents: &[String]) -> RetrievalResult<Vec<f64>> {
        self.calls
            .lock()
            .expect("calls lock")
            .push(documents.to_vec());
        match self.mode {
            RerankMode::Descending => Ok((0..documents.len())
                .map(|index| 1.0 - (index as f64 * 0.1))
                .collect()),
            RerankMode::Empty => Ok(Vec::new()),
            RerankMode::Fail => Err(RetrievalError::RerankerFailed("boom".to_string())),
            RerankMode::Mismatched => Ok(vec![0.5]),
        }
    }

    fn name(&self) -> String {
        "order".to_string()
    }
}

/// Vector source backed by a fixed table.
pub struct TableVectors {
    entries: Vec<VectorEntry>,
    pub fail: bool,
}

impl TableVectors {
    pub fn new(entries: Vec<(MemoryId, Vec<f32>)>) -> Self {
        Self {
            entries: entries
                .into_iter()
                .map(|(id, vector)| VectorEntry::new(id, vector).expect("valid vector"))
                .collect(),
            fail: false,
        }
    }

    pub fn failing() -> Self {
        Self {
            entries: Vec::new(),
            fail: true,
        }
    }

    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            fail: false,
        }
    }
}

impl VectorSource for TableVectors {
    fn vectors(&self, ids: &[MemoryId]) -> RetrievalResult<Vec<VectorEntry>> {
        if self.fail {
            return Err(RetrievalError::VectorFailed("boom".to_string()));
        }
        Ok(self
            .entries
            .iter()
            .filter(|entry| ids.contains(&entry.id))
            .cloned()
            .collect())
    }
}

/// Graph provider backed by a fixed relation list, recording each call.
pub struct TableGraph {
    relations: Vec<GraphRelation>,
    pub fail: bool,
    pub calls: Mutex<Vec<GraphRequest>>,
}

impl TableGraph {
    pub fn new(relations: Vec<(MemoryId, f64)>) -> Self {
        Self {
            relations: relations
                .into_iter()
                .map(|(id, weight)| GraphRelation { id, weight })
                .collect(),
            fail: false,
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn failing() -> Self {
        Self {
            relations: Vec::new(),
            fail: true,
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn recorded(&self) -> Vec<GraphRequest> {
        self.calls.lock().expect("graph lock").clone()
    }
}

impl GraphProvider for TableGraph {
    fn related(&self, request: &GraphRequest) -> RetrievalResult<Vec<GraphRelation>> {
        self.calls
            .lock()
            .expect("graph lock")
            .push(request.clone());
        if self.fail {
            return Err(RetrievalError::GraphFailed("boom".to_string()));
        }
        Ok(self.relations.clone())
    }
}

/// Record provider that always fails, to prove the engine never fails hard.
pub struct FailingRecords;

impl rhizoma_retrieval::RecordProvider for FailingRecords {
    fn candidates(
        &self,
        _request: &rhizoma_retrieval::CandidateRequest,
    ) -> RetrievalResult<Vec<Candidate>> {
        Err(RetrievalError::SourceFailed("boom".to_string()))
    }
}

/// Record provider that records the request it received (pool width checks).
pub struct RecordingRecords {
    inner: rhizoma_retrieval::RecordSet,
    pub requests: Mutex<Vec<rhizoma_retrieval::CandidateRequest>>,
}

impl RecordingRecords {
    pub fn new(inner: rhizoma_retrieval::RecordSet) -> Self {
        Self {
            inner,
            requests: Mutex::new(Vec::new()),
        }
    }

    pub fn recorded(&self) -> Vec<rhizoma_retrieval::CandidateRequest> {
        self.requests.lock().expect("requests lock").clone()
    }
}

impl rhizoma_retrieval::RecordProvider for RecordingRecords {
    fn candidates(
        &self,
        request: &rhizoma_retrieval::CandidateRequest,
    ) -> RetrievalResult<Vec<Candidate>> {
        self.requests
            .lock()
            .expect("requests lock")
            .push(request.clone());
        self.inner.candidates(request)
    }
}
