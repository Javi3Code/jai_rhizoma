//! Entity identity canonicalisation (resolve-only, never invents a node).
//!
//! The rule mirrors the shipped Python identity layer (`memory_identity.py`):
//! casefold the surface form, then trim and collapse every whitespace run to a
//! single space. The result is deterministic, idempotent and platform
//! independent; a blank surface form is refused loudly and never cached.
//!
//! Unicode NFKC normalisation is intentionally **not** applied: it requires an
//! external dependency this crate is not allowed to add. Casefolding covers
//! Unicode lowercase plus the two multi-character folds that matter in practice
//! (`ß`/`ẞ` to `ss`, final sigma `ς` to `σ`).

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use crate::error::{GraphError, GraphResult};

/// Default bound of the memoized canonicalisation cache.
pub const CANONICAL_KEY_CACHE_SIZE: usize = 4096;

/// The deterministic canonical entity key of `raw`.
///
/// Casefolds the input and trims/collapses whitespace. A blank input (empty or
/// whitespace-only) is refused with [`GraphError::BlankKey`]; the rule never
/// registers, merges or invents an identity (resolve-only).
pub fn canonical_key(raw: &str) -> GraphResult<String> {
    if raw.trim().is_empty() {
        return Err(GraphError::BlankKey);
    }
    Ok(normalize_unchecked(raw))
}

/// Pure normalization core shared by [`canonical_key`] and the cache.
fn normalize_unchecked(raw: &str) -> String {
    let folded = casefold(raw);
    folded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Unicode-aware casefold (`to_lowercase` plus `ß`/`ẞ` to `ss` and final sigma
/// `ς` to `σ`, which is what the shipped Python `str.casefold` produces for the
/// common multi-character cases).
pub(crate) fn casefold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for lowered in text.to_lowercase().chars() {
        match lowered {
            '\u{00df}' => folded.push_str("ss"),
            '\u{03c2}' => folded.push('\u{03c3}'),
            other => folded.push(other),
        }
    }
    folded
}

/// Trimmed and casefolded ontology name (internal characters preserved: a name
/// is one logical token). Blank names are refused with the exact context.
pub(crate) fn normalize_name(raw: &str, context: &'static str) -> GraphResult<String> {
    let name = casefold(raw.trim());
    if name.is_empty() {
        return Err(GraphError::BlankName { context });
    }
    Ok(name)
}

/// Bounded LRU memo of [`canonical_key`] over raw surface forms.
///
/// The rule stays a pure function of its input, so eviction never changes any
/// result, error message or determinism guarantee; error inputs are never
/// cached. `capacity == 0` disables caching.
#[derive(Debug)]
pub struct CanonicalKeyCache {
    capacity: usize,
    inner: Mutex<LruState>,
}

#[derive(Debug, Default)]
struct LruState {
    entries: HashMap<String, String>,
    /// Front is the most recently used raw input.
    recency: VecDeque<String>,
}

impl CanonicalKeyCache {
    /// Creates a cache bounded to `capacity` entries.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            inner: Mutex::new(LruState::default()),
        }
    }

    /// Configured entry bound.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of cached entries (never exceeds [`Self::capacity`]).
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// True when the cache holds no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Memoized [`canonical_key`]: blank refusal runs before the cache, so
    /// error inputs are never stored.
    pub fn canonical_key(&self, raw: &str) -> GraphResult<String> {
        if raw.trim().is_empty() {
            return Err(GraphError::BlankKey);
        }
        if self.capacity == 0 {
            return Ok(normalize_unchecked(raw));
        }
        let mut state = self.lock();
        if let Some(hit) = state.entries.get(raw).cloned() {
            state.touch(raw);
            return Ok(hit);
        }
        let key = normalize_unchecked(raw);
        state.insert(raw.to_string(), key.clone(), self.capacity);
        Ok(key)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, LruState> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Default for CanonicalKeyCache {
    fn default() -> Self {
        Self::new(CANONICAL_KEY_CACHE_SIZE)
    }
}

impl LruState {
    fn touch(&mut self, raw: &str) {
        if let Some(position) = self.recency.iter().position(|entry| entry == raw) {
            self.recency.remove(position);
        }
        self.recency.push_front(raw.to_string());
    }

    fn insert(&mut self, raw: String, key: String, capacity: usize) {
        self.touch(&raw);
        self.entries.insert(raw, key);
        while self.entries.len() > capacity {
            let Some(evicted) = self.recency.pop_back() else {
                break;
            };
            self.entries.remove(&evicted);
        }
    }
}
