//! The process-level bounded candidate-pool cache (FIFO, four entries).
//!
//! The audited MCP transport built a fresh retriever per call, so every query
//! re-paid the candidate-pool construction the retrieval index exists to guard.
//! This cache amortizes the one expensive step both retrieval tools share — the
//! candidate pool the record provider builds from the canonical store — and
//! nothing else:
//!
//! - **Lifetime:** this process. The MCP server is a long-lived stdio process;
//!   the cache dies with it and nothing is persisted (no file is written).
//! - **Key:** the store's O(1) content fingerprint ([`rhizoma_storage::Store::content_fingerprint`])
//!   plus every argument the pool depends on (the query text, the analysed term
//!   count, the pool width and the kind filter), so only a different
//!   configuration is a different entry and a committed write is a miss by
//!   construction — a stale pool can never be served.
//! - **Bounded:** at most [`MAX_CACHE_ENTRIES`] entries; the oldest inserted
//!   entry is evicted first.
//! - **Concurrency:** a short critical section over a mutex; a poisoned lock is
//!   recovered rather than propagated (no library path panics).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use rhizoma_retrieval::{
    Candidate, CandidateRequest, RecordProvider, RetrievalResult,
};
use rhizoma_storage::Store;

/// The hard bound on the process-level cache: at most this many entries, oldest
/// inserted evicted first.
pub const MAX_CACHE_ENTRIES: usize = 4;

/// What one cache key is made of: every input the candidate pool depends on.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CacheKey {
    fingerprint: u64,
    query: String,
    n_terms: usize,
    pool_width: usize,
    kinds: Vec<String>,
}

#[derive(Debug, Clone)]
struct Entry {
    key: CacheKey,
    candidates: Arc<Vec<Candidate>>,
}

/// The observable counters of one cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// Entries currently held (`<= MAX_CACHE_ENTRIES`).
    pub entries: usize,
    /// Lookups answered from the cache.
    pub hits: u64,
    /// Lookups that had to build the pool.
    pub misses: u64,
    /// Entries evicted because the bound was reached.
    pub evictions: u64,
}

#[derive(Debug, Default)]
struct CacheState {
    entries: VecDeque<Entry>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// The bounded FIFO cache of built candidate pools.
#[derive(Debug, Clone, Default)]
pub struct CandidateCache {
    state: Arc<Mutex<CacheState>>,
}

impl CandidateCache {
    /// Builds an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, CacheState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The counters as of now.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        let state = self.lock();
        CacheStats {
            entries: state.entries.len(),
            hits: state.hits,
            misses: state.misses,
            evictions: state.evictions,
        }
    }

    fn lookup(&self, key: &CacheKey) -> Option<Arc<Vec<Candidate>>> {
        let mut state = self.lock();
        let found = state
            .entries
            .iter()
            .find(|entry| &entry.key == key)
            .map(|entry| Arc::clone(&entry.candidates));
        if found.is_some() {
            state.hits += 1;
        }
        found
    }

    fn note_miss(&self) {
        self.lock().misses += 1;
    }

    fn insert(&self, key: CacheKey, candidates: Arc<Vec<Candidate>>) {
        let mut state = self.lock();
        if state.entries.iter().any(|entry| entry.key == key) {
            return;
        }
        while state.entries.len() >= MAX_CACHE_ENTRIES {
            state.entries.pop_front();
            state.evictions += 1;
        }
        state.entries.push_back(Entry { key, candidates });
    }
}

/// The record provider the MCP composition injects: the canonical store's
/// provider behind the bounded pool cache.
///
/// The cache is transparent: a hit returns exactly the candidates a fresh build
/// would have produced (the pool is a function of the store content and the
/// request), and a miss falls through to the untouched provider.
pub struct CachedRecordProvider {
    inner: Arc<dyn RecordProvider>,
    store: Arc<Store>,
    cache: CandidateCache,
}

impl CachedRecordProvider {
    /// Wraps `inner` with the pool cache keyed by `store`'s content fingerprint.
    #[must_use]
    pub fn new(
        store: Arc<Store>,
        inner: Arc<dyn RecordProvider>,
        cache: CandidateCache,
    ) -> Self {
        Self {
            inner,
            store,
            cache,
        }
    }

    fn key_for(&self, request: &CandidateRequest) -> CacheKey {
        CacheKey {
            fingerprint: self.store.content_fingerprint().value(),
            query: request.query.clone(),
            n_terms: request.features.n_terms,
            pool_width: request.pool_width,
            kinds: request
                .kinds
                .iter()
                .map(|kind| kind.as_str().to_string())
                .collect(),
        }
    }
}

impl RecordProvider for CachedRecordProvider {
    fn candidates(&self, request: &CandidateRequest) -> RetrievalResult<Vec<Candidate>> {
        let key = self.key_for(request);
        if let Some(cached) = self.cache.lookup(&key) {
            return Ok((*cached).clone());
        }
        self.cache.note_miss();
        let built = Arc::new(self.inner.candidates(request)?);
        self.cache.insert(key, Arc::clone(&built));
        Ok((*built).clone())
    }
}
