//! The retrieval provider composition from the resolved settings
//! (usage-telemetry F3, spec S2): the composition boundary that decides
//! whether a search engages a semantic provider or stays on the audited
//! keyword floor.
//!
//! Before this seam `AppState::open` always composed
//! [`RetrievalProviders::keyword_only`], so the plan selector took `R0`
//! (`no_semantic_provider`) on every search even when the settings named a
//! reachable loopback embed endpoint — the degraded flag hid whether the local
//! model was used at all. The gate here is the resolved settings themselves:
//! `resolve_settings` already folds the `RHIZOMA_*` > `JAI_CTX_*` > `NAN_*`
//! environment chain into [`RhizomaSettings`], so a `Some` endpoint value is
//! the operator's explicit configuration; nothing configures the provider by
//! default and the audited keyword floor ("no provider and no network") is
//! preserved byte for byte.
//!
//! The semantic path over the canonical store needs corpus vectors, and the
//! canonical store holds none (the import classifies the Engram embeddings
//! sidecar as `cache_not_canonical` and skips it; ADR-007 keeps the embedding
//! cache derived and disposable). The read path embeds on demand through the
//! existing provider seam and persists the result in the ADR-007 embedding
//! sidecar: [`LiveEmbeddingSource`] is the cold path (every row embedded
//! fresh), and [`PersistentEmbeddingSource`] — the composed default — wires
//! the versioned [`EmbeddingCache`] formats to disk next to the store (RZCS
//! snapshot + RZJC journal). A repeated identical search therefore serves the
//! cached corpus vectors with zero embedding computations; a record edit is
//! invalidated by a content fingerprint (no stale vectors), and a corrupt or
//! missing sidecar degrades to a recompute — the sidecar is derived and
//! disposable, so deleting it never loses canonical data. The query side is
//! served by [`CachedQueryEmbedder`], an in-memory cache of the query-role
//! embeddings, so a repeated identical search embeds nothing at all.
//!
//! A provider configuration the local-only guard refuses never composes: the
//! composition degrades to the keyword floor and the plan records
//! `no_semantic_provider` — the engine's contract is to never fail hard, and
//! the doctor surface is the place the refusal is reported loudly.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use rhizoma_ai::{
    EmbedRequest as AiEmbedRequest, EmbedRole as AiEmbedRole, Embedder as AiEmbedder,
    LoopbackProvider, RerankRequest as AiRerankRequest, Reranker as AiReranker,
};
use rhizoma_domain::{CapabilityState, MemoryId, ProcessEnv, RhizomaSettings};
use rhizoma_retrieval::{
    Candidate, Capabilities, EmbedRole, Embedder, Reranker, RetrievalError, RetrievalResult,
    VectorSource,
};
use rhizoma_storage::Store;
use rhizoma_vector::{CacheEntry, CacheOp, EmbeddingCache, VectorEntry, append_journal};

use crate::state::{RetrievalProviders, StoreRecordProvider};

/// Adapter of the loopback AI provider onto the retrieval crate's
/// [`Embedder`] port: the role mapping (`Query`/`Document`) is one to one and
/// a provider refusal becomes the closed [`RetrievalError::EmbedderFailed`].
#[derive(Debug, Clone)]
pub struct LoopbackEmbedderAdapter {
    provider: Arc<LoopbackProvider>,
}

impl LoopbackEmbedderAdapter {
    /// Builds the adapter over a composed loopback provider.
    #[must_use]
    pub fn new(provider: Arc<LoopbackProvider>) -> Self {
        Self { provider }
    }
}

impl Embedder for LoopbackEmbedderAdapter {
    fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        let role = match role {
            EmbedRole::Query => AiEmbedRole::Query,
            EmbedRole::Document => AiEmbedRole::Document,
        };
        let embeddings = self
            .provider
            .embed(&AiEmbedRequest::new(texts, role))
            .map_err(|error| RetrievalError::EmbedderFailed(error.to_string()))?;
        // The port contract is one vector per requested text: a cardinality
        // mismatch refuses loudly as the typed embed failure instead of
        // dropping trailing vectors silently (usage-telemetry F3
        // R2-002/R3-001).
        if embeddings.len() != texts.len() {
            return Err(RetrievalError::EmbedderFailed(format!(
                "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                texts.len(),
                embeddings.len()
            )));
        }
        Ok(embeddings
            .into_iter()
            .map(|embedding| embedding.values().to_vec())
            .collect())
    }

    fn name(&self) -> String {
        self.provider.name()
    }
}

/// Adapter of the loopback AI provider onto the retrieval crate's
/// [`Reranker`] port: the scores come back aligned with the request's
/// documents (the provider sorts them by document index) and a refusal
/// becomes the closed [`RetrievalError::RerankerFailed`].
#[derive(Debug, Clone)]
pub struct LoopbackRerankerAdapter {
    provider: Arc<LoopbackProvider>,
}

impl LoopbackRerankerAdapter {
    /// Builds the adapter over a composed loopback provider.
    #[must_use]
    pub fn new(provider: Arc<LoopbackProvider>) -> Self {
        Self { provider }
    }
}

impl Reranker for LoopbackRerankerAdapter {
    fn rerank(&self, query: &str, documents: &[String]) -> RetrievalResult<Vec<f64>> {
        let scores = self
            .provider
            .rerank(&AiRerankRequest::new(query, documents.to_vec()))
            .map_err(|error| RetrievalError::RerankerFailed(error.to_string()))?;
        Ok(scores.into_iter().map(|score| score.score).collect())
    }

    fn name(&self) -> String {
        self.provider.name()
    }
}

/// The read-path vector source: the corpus vectors the semantic strategy
/// scans, embedded on demand through the provider seam over the canonical
/// store.
///
/// The canonical store holds no embedding vectors (the imported Engram
/// embeddings sidecar is classified `cache_not_canonical` and skipped, and
/// ADR-007 keeps any cache derived and disposable), so a search embeds its own
/// candidate pool fresh through the same provider the query side uses: no
/// invented vectors, no stale vectors after a record edit, and no new engine.
/// A record that is purged or carries no content contributes no vector (the
/// engine simply scores it through the lexical path).
///
/// This is the cold path: every call re-embeds every row. The composed
/// default is [`PersistentEmbeddingSource`], which persists the same vectors
/// in the ADR-007 sidecar so a repeated identical search does not recompute;
/// this type stays the explicit "embed fresh" seam (and its tests pin the
/// cold-path contract).
///
/// The embedder is the retrieval crate's [`Embedder`] port, not a concrete
/// provider, so the source embeds through the same seam the query side uses
/// and a cardinality mismatch is observable (usage-telemetry F3
/// R2-002/R3-001).
#[derive(Clone)]
pub struct LiveEmbeddingSource {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
}

impl std::fmt::Debug for LiveEmbeddingSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveEmbeddingSource")
            .field("embedder", &self.embedder.name())
            .finish_non_exhaustive()
    }
}

impl LiveEmbeddingSource {
    /// Builds the read-path source over the canonical store and the embedder
    /// port it embeds through.
    #[must_use]
    pub fn new(store: Arc<Store>, embedder: Arc<dyn Embedder>) -> Self {
        Self { store, embedder }
    }
}

impl VectorSource for LiveEmbeddingSource {
    fn vectors(&self, ids: &[MemoryId]) -> RetrievalResult<Vec<VectorEntry>> {
        let mut rows: Vec<(MemoryId, String)> = Vec::with_capacity(ids.len());
        for id in ids {
            let record = self
                .store
                .get(id, None)
                .map_err(|error| RetrievalError::SourceFailed(error.to_string()))?;
            if let Some(record) = record.filter(|record| {
                crate::state::is_searchable(record) && !record.content.trim().is_empty()
            }) {
                rows.push((id.clone(), record.content));
            }
        }
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = rows.iter().map(|(_, content)| content.clone()).collect();
        let embeddings = self.embedder.embed(&texts, EmbedRole::Document)?;
        // One vector per row, aligned by position: a cardinality mismatch
        // refuses loudly as the typed embed failure instead of silently
        // dropping the trailing vectors (usage-telemetry F3
        // R2-002/R3-001).
        if embeddings.len() != texts.len() {
            return Err(RetrievalError::EmbedderFailed(format!(
                "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                texts.len(),
                embeddings.len()
            )));
        }
        let mut entries = Vec::with_capacity(rows.len());
        for ((id, _), embedding) in rows.into_iter().zip(embeddings) {
            entries.push(VectorEntry::new(id, embedding).map_err(|_| {
                RetrievalError::VectorFailed(
                    "the provider returned an invalid embedding vector".to_string(),
                )
            })?);
        }
        Ok(entries)
    }
}

/// The file-name suffix of the snapshot sidecar, appended to the store path.
const SIDECAR_SNAPSHOT_SUFFIX: &str = ".embeddings.rzcs";
/// The file-name suffix of the journal sidecar, appended to the store path.
const SIDECAR_JOURNAL_SUFFIX: &str = ".embeddings.rzjc";
/// The journal frame count at which the sidecar compacts into a fresh
/// snapshot and clears the journal (the journal is the crash-safe incremental
/// state between compactions).
const JOURNAL_COMPACT_THRESHOLD: usize = 64;
/// The bounded size of the in-memory query-embedding cache; the cache clears
/// as a whole when it would exceed the bound (a derived session cache, never
/// a store of record).
const QUERY_CACHE_MAX_ENTRIES: usize = 256;
/// The bounded wait for the single-flight embed gate (F5): a caller that
/// cannot take the gate within this bound degrades to the typed embed failure
/// (the engine's lexical floor) instead of stalling forever behind a hung
/// embed. The wait never holds the gate or the state lock, and never panics.
// Keep contention bounded independently of slow network requests.
const EMBED_GATE_TIMEOUT: Duration = Duration::from_secs(2);
/// The poll interval of the bounded gate wait (F5): the wait retries the gate
/// acquisition at this cadence until the bound elapses, so it never parks a
/// thread on the mutex itself.
const EMBED_GATE_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// The sidecar file paths derived from the canonical store path: the snapshot
/// and the journal sit next to the store file with an explicit suffix, so the
/// sidecar is local, derived and disposable (ADR-007) and deleting it never
/// touches canonical data.
fn sidecar_paths(store_path: &Path) -> (PathBuf, PathBuf) {
    let mut snapshot = store_path.as_os_str().to_os_string();
    snapshot.push(SIDECAR_SNAPSHOT_SUFFIX);
    let mut journal = store_path.as_os_str().to_os_string();
    journal.push(SIDECAR_JOURNAL_SUFFIX);
    (PathBuf::from(snapshot), PathBuf::from(journal))
}

/// A process-unique sequence for the atomic-write temp names: two processes
/// sharing a store path must never rename each other's partial bytes
/// (R1-002).
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to `path` atomically: a temporary file beside the target is
/// written first and renamed over it, so a crash never leaves a half-written
/// sidecar behind. The temp name carries the process id and a per-process
/// counter, so two processes sharing a store path cannot clobber each other's
/// partial bytes (R1-002). A failed write reclaims its own temp file
/// best-effort (F1/A4): the sidecar is derived and disposable, so repeated
/// persistence failures never accumulate leftovers without bound.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut temp = path.as_os_str().to_os_string();
    temp.push(format!(".tmp.{}.{}", std::process::id(), seq));
    let temp_path = PathBuf::from(temp);
    let result = std::fs::write(&temp_path, bytes).and_then(|()| std::fs::rename(&temp_path, path));
    if result.is_err() {
        // Best effort: the remove error is ignored — there is nothing better
        // to do from here, and a leftover temp is only disk noise in the
        // disposable sidecar directory.
        let _ = std::fs::remove_file(&temp_path);
    }
    result
}

/// The FNV-1a 64-bit digest of the content bytes, as 16 hex digits: the local
/// content fingerprint the cache invalidation keys on (no external hash crate;
/// a collision only ever costs one stale hit inside a disposable cache, and
/// the length is carried alongside to make accidental collisions implausible).
fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The cache-entry provider tag: the embedding-function identity plus the
/// content fingerprint and length. A hit requires the tag to match exactly, so
/// a record edit, a provider/model change or a different embedding function
/// all miss and recompute — a stale embedding is never served.
fn cache_tag(identity: &str, content: &str) -> String {
    format!(
        "{identity}|fp:{}|len:{}",
        fnv1a_hex(content.as_bytes()),
        content.len()
    )
}

/// One per-record fingerprint-cache entry (big-o-o1-wave T2): the record
/// version the cached tag was computed at, plus the tag itself.
struct FingerprintEntry {
    /// The record version (`bi_temporal.record_time`) the tag was computed
    /// at. The store enforces a strictly increasing record time per id on
    /// every version append (duplicate and regressing record times are
    /// refused with a `Conflict`), so this value identifies the content
    /// version the tag describes.
    record_time: i64,
    /// The cache tag the record's content produced at that version.
    tag: String,
}

/// The cache tag for one record row, served from the per-record fingerprint
/// cache while the record version is unchanged — O(1) per row instead of
/// re-hashing the full content bytes — and recomputed only when the record
/// changed (big-o-o1-wave T2).
///
/// The change signal is the record's own `bi_temporal.record_time`, which
/// travels atomically with the fetched record: the same id at the same record
/// time is always the same content version, and a changed record always
/// carries a later one. The store's in-memory write counter is deliberately
/// NOT the hook: it is incremented after the write transaction commits
/// (`put_record`: `tx.commit()?; counter.fetch_add(1)`), so a counter read
/// taken apart from the data read has a window where the data is visible but
/// the counter still lags — a stale-tag window the per-record version axis
/// does not have (and the version axis is also sound across processes, which
/// the per-process in-memory counter is not).
fn cached_cache_tag(
    state: &mut CacheState,
    id: &MemoryId,
    record_time: i64,
    content: &str,
) -> String {
    if let Some(entry) = state.fingerprints.get(id) {
        if entry.record_time == record_time {
            return entry.tag.clone();
        }
    }
    let tag = cache_tag(&state.identity, content);
    state.fingerprint_recomputes += 1;
    state.fingerprints.insert(
        id.clone(),
        FingerprintEntry {
            record_time,
            tag: tag.clone(),
        },
    );
    tag
}

/// The observable sidecar health counters (R4-silent): the sidecar is derived
/// and disposable, so a persistence failure never fails a search — these
/// counters make that silent degradation observable instead of invisible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SidecarStats {
    /// Cache entries served from the sidecar without an embedding.
    pub hits: u64,
    /// Cache misses that required an embedding computation.
    pub misses: u64,
    /// Failed sidecar persistence writes (best effort; never fail a search).
    pub persistence_failures: u64,
}

/// The shared counter cell behind [`SidecarStats`] (F4): hits, misses and
/// persistence failures live here as atoms so the process-wide stats registry
/// and [`PersistentEmbeddingSource::stats`] read the same values, with no
/// second bookkeeping that could drift. The cell is created when a source is
/// opened and registered under the store path; the registry keeps it alive, so
/// the status surface can still report the last counters of a sidecar that has
/// been recomposed.
#[derive(Debug, Default)]
struct SidecarStatsCell {
    hits: AtomicU64,
    misses: AtomicU64,
    persistence_failures: AtomicU64,
}

impl SidecarStatsCell {
    /// The current counters as a [`SidecarStats`] snapshot.
    fn snapshot(&self) -> SidecarStats {
        SidecarStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            persistence_failures: self.persistence_failures.load(Ordering::Relaxed),
        }
    }
}

/// The process-wide sidecar stats registry (F4): each composed
/// [`PersistentEmbeddingSource`] registers its counter cell here under the
/// store path when it opens, so the status surface can read the sidecar health
/// counters without the composition root threading a handle through every
/// layer. Keyed by store path; the most recently opened source for a path wins
/// (production composes one source per store). The registry only ever holds
/// small counter cells, never record content.
static SIDECAR_STATS_REGISTRY: LazyLock<Mutex<HashMap<PathBuf, Arc<SidecarStatsCell>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Registers `cell` under `store_path` in the process-wide stats registry
/// (F4). Best effort: a poisoned registry never blocks the sidecar.
fn register_sidecar_stats(store_path: &Path, cell: &Arc<SidecarStatsCell>) {
    if let Ok(mut registry) = SIDECAR_STATS_REGISTRY.lock() {
        registry.insert(store_path.to_path_buf(), Arc::clone(cell));
    }
}

/// The sidecar health counters registered for `store_path` (F4), or `None`
/// when no persistent sidecar is composed for that store (the keyword floor or
/// the cold [`LiveEmbeddingSource`] path). These are the live counters of the
/// most recently opened source for the path; they never fail a search.
#[must_use]
pub fn sidecar_stats_for(store_path: &Path) -> Option<SidecarStats> {
    let registry = SIDECAR_STATS_REGISTRY.lock().ok()?;
    registry.get(store_path).map(|cell| cell.snapshot())
}

/// The in-memory sidecar state: the decoded cache, the journal bytes awaiting
/// persistence, the frame count and the sidecar paths.
struct CacheState {
    cache: EmbeddingCache,
    journal: Vec<u8>,
    journal_ops: usize,
    identity: String,
    snapshot_path: PathBuf,
    journal_path: PathBuf,
    /// The shared counter cell (F4): hits, misses and persistence failures
    /// live here so the registry and [`PersistentEmbeddingSource::stats`] read
    /// the same atoms.
    stats: Arc<SidecarStatsCell>,
    /// Whether the journal carries operations the last persist did not write
    /// (the journal-dirty gate): a persist is scheduled only while this is
    /// true, so a clean single-flight early return never holds the state lock
    /// across a pointless write. Every successful journal append sets it; a
    /// successful journal write clears it.
    journal_dirty: bool,
    /// Once-per-burst gate for the persistence-failure surfacing (R4-silent):
    /// true while the most recent persist had a failure, so a run of
    /// consecutive failures logs once instead of per call; a successful persist
    /// re-arms it.
    last_persist_failed: bool,
    /// The per-record content-fingerprint cache (big-o-o1-wave T2): the tag
    /// each record's content produced at its current version, so a repeated
    /// identical search serves the tag in O(1) per row instead of re-hashing
    /// every record's content bytes. Derived and in-memory only: it never
    /// persists, and the record version axis gates every reuse, so an entry
    /// can never describe a different content version.
    fingerprints: HashMap<MemoryId, FingerprintEntry>,
    /// The number of content fingerprints recomputed since open (big-o-o1-wave
    /// T2 seam): flat across warm searches, moves only when a record changed.
    fingerprint_recomputes: u64,
}

/// Loads the sidecar: the snapshot when it decodes, then the journal replayed
/// on top (the journal may carry operations newer than the snapshot after a
/// crash between the two writes).
///
/// Returns the decoded cache, the valid journal prefix to retain for the next
/// persistence and the number of journal operations replayed. Retaining the
/// loaded frames is what keeps the persistence guarantee below the compaction
/// threshold: the next `persist` re-writes them instead of overwriting the
/// journal with only the new operations (R4-journal-reload-overwrite). Every
/// failure degrades silently — a corrupt or missing sidecar is a recompute,
/// never an error (ADR-007: derived and disposable).
fn load_sidecar(snapshot_path: &Path, journal_path: &Path) -> (EmbeddingCache, Vec<u8>, usize) {
    let mut cache = EmbeddingCache::new();
    if let Ok(bytes) = std::fs::read(snapshot_path) {
        if let Ok(decoded) = EmbeddingCache::decode_snapshot(&bytes) {
            cache = decoded;
        }
    }
    let mut journal = Vec::new();
    let mut journal_ops = 0;
    if let Ok(bytes) = std::fs::read(journal_path) {
        // A corrupt or truncated tail is dropped inside `apply_journal`,
        // keeping every committed frame; a malformed header or an unknown
        // version leaves the cache as it is (the snapshot, if any). Only the
        // valid prefix is retained, so a dropped tail is never re-persisted.
        if let Ok(stats) = cache.apply_journal(&bytes) {
            if stats.applied > 0 {
                let valid = bytes.len().saturating_sub(stats.dropped_tail_bytes);
                journal = bytes[..valid].to_vec();
                journal_ops = stats.applied;
            }
        }
    }
    (cache, journal, journal_ops)
}

/// Persists the cache after an update batch: the journal first (the
/// crash-safe incremental state), then a compacted snapshot once the journal
/// reaches the threshold. Every write is best effort: the sidecar is derived
/// and disposable, so a write failure never fails the search — it only skips
/// persistence for this batch and counts as an observable persistence failure
/// (R4-silent).
///
/// Returns `Some` with the failure count when the once-per-burst gate says the
/// caller should surface a warning (F2): the gate is decided here under the
/// state lock, but the warning itself is emitted by the caller AFTER the lock
/// is released, so a slow tracing subscriber never serializes the search path
/// behind the mutex.
fn persist(state: &mut CacheState) -> Option<u64> {
    let mut failed = false;
    if write_atomic(&state.journal_path, &state.journal).is_err() {
        state
            .stats
            .persistence_failures
            .fetch_add(1, Ordering::Relaxed);
        failed = true;
    } else {
        // The journal is on disk: it is no longer dirty until the next append.
        state.journal_dirty = false;
    }
    if state.journal_ops >= JOURNAL_COMPACT_THRESHOLD {
        match state.cache.encode_snapshot() {
            Ok(snapshot) => {
                if write_atomic(&state.snapshot_path, &snapshot).is_ok() {
                    state.journal.clear();
                    state.journal_ops = 0;
                    // The journal is empty after compaction: nothing new to
                    // persist until the next append (the journal-dirty gate).
                    state.journal_dirty = false;
                    if write_atomic(&state.journal_path, &[]).is_err() {
                        state
                            .stats
                            .persistence_failures
                            .fetch_add(1, Ordering::Relaxed);
                        failed = true;
                    }
                } else {
                    state
                        .stats
                        .persistence_failures
                        .fetch_add(1, Ordering::Relaxed);
                    failed = true;
                }
            }
            Err(_) => {
                state
                    .stats
                    .persistence_failures
                    .fetch_add(1, Ordering::Relaxed);
                failed = true;
            }
        }
    }
    // Decide the once-per-burst gate under the lock (R4-silent): the first
    // failure of a consecutive-failure run is surfaced, later ones are not,
    // and a successful persist re-arms the gate. The returned counter is the
    // warning payload; the caller emits the warning after releasing the state
    // lock (F2). The counters stay exact and the search path is never failed.
    if failed {
        let should_warn = !state.last_persist_failed;
        state.last_persist_failed = true;
        if should_warn {
            return Some(state.stats.persistence_failures.load(Ordering::Relaxed));
        }
        None
    } else {
        state.last_persist_failed = false;
        None
    }
}

/// Emits the once-per-burst persistence-failure warning (R4-silent). Callers
/// invoke it only after the state lock is released (F2): a slow tracing
/// subscriber must never serialize the search path behind the mutex.
fn warn_persistence_failures(persistence_failures: u64) {
    tracing::warn!(
        persistence_failures,
        "embedding sidecar persistence failed; the derived sidecar degrades to \
         recompute and searches are unaffected"
    );
}

/// The tag prefix every entry of this identity carries (`{identity}|fp:`): an
/// entry whose provider tag lacks the prefix belongs to a different embedding
/// function and can never be a hit under this identity.
fn identity_tag_prefix(identity: &str) -> String {
    format!("{identity}|fp:")
}

/// Prunes the cache entries whose provider tag belongs to a different
/// embedding function, journaling each removal, and returns the number of
/// pruned entries. Identity-change invalidation (verifier V1): a foreign
/// entry can never be served, so it is removed instead of persisting forever.
/// The sidecar is derived and disposable — a pruned entry only ever costs one
/// recompute if the identity returns.
fn prune_foreign_identity(state: &mut CacheState) -> usize {
    let prefix = identity_tag_prefix(&state.identity);
    let stale: Vec<MemoryId> = state
        .cache
        .iter()
        .filter(|(_id, entry)| !entry.provider.starts_with(&prefix))
        .map(|(id, _entry)| id.clone())
        .collect();
    for id in &stale {
        state.cache.remove(id);
        // Best effort: a failed journal append leaves the entry pruned in
        // memory only; the next open prunes it again (idempotent). A
        // successful append makes the journal dirty so the removal is
        // persisted by the journal-dirty gate.
        if append_journal(&mut state.journal, &CacheOp::Remove(id.clone())).is_ok() {
            state.journal_dirty = true;
        }
    }
    stale.len()
}

/// Takes the single-flight gate with a bounded wait (F5): the gate is never
/// held across the wait (the wait polls `try_lock` and sleeps between
/// attempts), so a hung embed behind the gate degrades the caller instead of
/// stalling it forever. Returns `None` when the bound elapses with the gate
/// still held; a poisoned gate is recovered exactly as the `Mutex::lock`
/// recovery used elsewhere here does.
fn lock_gate(gate: &Mutex<()>, timeout: Duration) -> Option<MutexGuard<'_, ()>> {
    let start = Instant::now();
    loop {
        match gate.try_lock() {
            Ok(guard) => return Some(guard),
            // A poisoned gate is recovered exactly as the `Mutex::lock`
            // recovery used elsewhere here does.
            Err(TryLockError::Poisoned(poisoned)) => return Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => {
                let remaining = timeout.checked_sub(start.elapsed())?;
                std::thread::sleep(EMBED_GATE_POLL_INTERVAL.min(remaining));
                if start.elapsed() >= timeout {
                    return None;
                }
            }
        }
    }
}

/// The persistent read-path vector source: the ADR-007 embedding sidecar
/// (versioned RZCS snapshot + RZJC journal, derived and disposable) wired to
/// disk next to the canonical store, so a repeated identical search serves the
/// cached corpus vectors with zero embedding computations.
///
/// Invalidation is by content fingerprint: every cache entry carries the
/// embedding-function identity plus an FNV-1a digest of the record content it
/// was embedded from, so an edited record, a purged-and-reused id or a changed
/// provider/model all miss and recompute — a stale embedding is never served.
/// The tag itself is served from a per-record fingerprint cache (big-o-o1-wave
/// T2), keyed by the record's version axis, so a repeated identical search
/// hashes no content bytes and a changed record recomputes only its own tag.
/// Invalidation also removes: a requested id whose record is gone, purged or
/// contentless is dropped from the sidecar, and entries tagged with a
/// different embedding function are pruned on open, so the sidecar does not
/// grow monotonically with churn (verifier V1).
///
/// Concurrency: the state lock is never held across the blocking embed call —
/// the cache is snapshotted under the lock, the misses are embedded outside
/// it behind a single-flight gate (a batch another thread already filled is
/// re-checked and skipped, never re-embedded), and the results are merged
/// back under the lock. A warm cache hit is therefore never serialized behind
/// a slow or hung embed (R1-001/R3-lock/R4-lock). The gate wait is bounded
/// (F5): a caller that cannot take the gate within [`EMBED_GATE_TIMEOUT`]
/// degrades to the typed embed failure (the engine's lexical floor) instead
/// of stalling forever behind a hung embed.
///
/// Within-batch dedup (agent-memory-hot-paths T2, S1): one pending batch
/// embeds each unique document text once instead of once per pending record;
/// every row still owns its own cache entry, journal frame and per-ID tag, so
/// the cache, the journal and the returned vector mapping are unchanged
/// (see [`Self::embed_misses`] for the exact scope).
///
/// Observability: [`PersistentEmbeddingSource::stats`] exposes the hit, miss
/// and persistence-failure counters, and the process-wide stats registry
/// ([`sidecar_stats_for`]) makes them readable through the status surface
/// without holding the composition handle (F4). A persistence failure never
/// fails a search (the sidecar is derived and disposable) but is no longer
/// invisible (R4-silent).
///
/// A corrupt or missing sidecar degrades to a recompute and never surfaces an
/// error to the caller; deleting the sidecar files never loses canonical data
/// (the sidecar is derived, the store is the record).
///
/// The embedder is the retrieval crate's [`Embedder`] port, not a concrete
/// provider: the miss path embeds through the same seam the query side uses
/// and a cardinality mismatch is observable (usage-telemetry F3
/// R2-002/R3-001).
pub struct PersistentEmbeddingSource {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
    state: Mutex<CacheState>,
    /// The single-flight gate: held only across the blocking embed call, never
    /// across the cache snapshot or the merge, so a warm cache hit is never
    /// serialized behind a slow or hung embed (R1-001/R3-lock/R4-lock).
    embed_gate: Mutex<()>,
    /// The bounded wait for the single-flight gate (F5); the production
    /// default is [`EMBED_GATE_TIMEOUT`].
    embed_gate_timeout: Duration,
    /// The shared counter cell (F4): the same atoms the process-wide stats
    /// registry reads, so [`Self::stats`] and the status surface agree.
    stats: Arc<SidecarStatsCell>,
}

impl std::fmt::Debug for PersistentEmbeddingSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentEmbeddingSource")
            .field("embedder", &self.embedder.name())
            .finish_non_exhaustive()
    }
}

impl PersistentEmbeddingSource {
    /// Opens the sidecar next to the canonical store, keyed by the embedder's
    /// reported name, and loads whatever persisted state decodes.
    #[must_use]
    pub fn open(store: Arc<Store>, embedder: Arc<dyn Embedder>) -> Self {
        let identity = embedder.name();
        Self::open_with_identity(store, embedder, identity)
    }

    /// Opens the sidecar next to the canonical store under an explicit
    /// embedding-function identity (the composition passes the provider's
    /// `embed_fingerprint`, so a model or endpoint change invalidates the
    /// cache even when the reported name stays the same).
    #[must_use]
    pub fn open_with_identity(
        store: Arc<Store>,
        embedder: Arc<dyn Embedder>,
        identity: String,
    ) -> Self {
        let (snapshot_path, journal_path) = sidecar_paths(store.path());
        let (cache, journal, journal_ops) = load_sidecar(&snapshot_path, &journal_path);
        // The counter cell (F4): created here, registered under the store path
        // so the status surface can read it, and shared with the cache state.
        let stats = Arc::new(SidecarStatsCell::default());
        register_sidecar_stats(store.path(), &stats);
        let mut state = CacheState {
            cache,
            journal,
            journal_ops,
            identity,
            snapshot_path,
            journal_path,
            stats: Arc::clone(&stats),
            journal_dirty: false,
            last_persist_failed: false,
            fingerprints: HashMap::new(),
            fingerprint_recomputes: 0,
        };
        // Identity-change invalidation: entries tagged with a different
        // embedding function can never be a hit under this identity, so prune
        // them and journal the removals instead of letting the sidecar grow
        // monotonically with churn (verifier V1).
        let pruned = prune_foreign_identity(&mut state);
        state.journal_ops += pruned;
        Self {
            store,
            embedder,
            embed_gate: Mutex::new(()),
            embed_gate_timeout: EMBED_GATE_TIMEOUT,
            stats,
            state: Mutex::new(state),
        }
    }

    /// The observable sidecar health counters: warm cache hits, misses that
    /// required an embedding, and failed persistence writes. The sidecar is
    /// derived and disposable, so these counters never fail a search; they
    /// make silent persistence degradation observable (R4-silent). The same
    /// atoms are readable through the status surface via [`sidecar_stats_for`]
    /// (F4).
    #[must_use]
    pub fn stats(&self) -> SidecarStats {
        self.stats.snapshot()
    }

    /// The number of content fingerprints recomputed since open (big-o-o1-wave
    /// T2 test seam): the fingerprint cache serves a repeated identical search
    /// in O(1) per row, so this counter stays flat across warm searches and
    /// moves only when a record changed or the source reopened.
    #[must_use]
    pub fn fingerprint_recompute_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .fingerprint_recomputes
    }

    /// Overrides the bounded wait for the single-flight embed gate (F5): the
    /// test seam for the timeout. The production default is
    /// [`EMBED_GATE_TIMEOUT`]; a shorter bound only changes how quickly a
    /// caller degrades behind a hung embed, never the sidecar's correctness.
    #[must_use]
    pub fn with_embed_gate_timeout(mut self, timeout: Duration) -> Self {
        self.embed_gate_timeout = timeout;
        self
    }

    /// Whether the journal carries operations the last persist did not write
    /// (the journal-dirty gate): the single-flight early return persists only
    /// while this is true, so a clean early return never holds the state lock
    /// across a pointless write.
    fn journal_dirty(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .journal_dirty
    }
}

impl PersistentEmbeddingSource {
    /// Embeds the miss batch outside the state lock, single-flight: the gate
    /// is held only across the embed call, and a batch another thread already
    /// filled is re-checked and skipped, so concurrent searches never stampede
    /// duplicate embeds and warm hits never wait behind a slow embed
    /// (R1-001/R3-lock/R4-lock).
    ///
    /// Scope of the within-batch dedup (agent-memory-hot-paths T2, S1): the
    /// exact document texts of THIS pending batch are deduplicated before the
    /// embed call, so the provider embeds each unique text once instead of
    /// once per pending record. The dedup key is exact content equality
    /// within the batch only — no cross-request caching, no normalization, no
    /// query-path change, no new permission. Everything the batch owns stays
    /// per row: one cache entry and one journal frame per pending record, the
    /// per-ID fingerprint tag, the merge failure semantics (a mid-batch
    /// invalid vector or journal encode error breaks the loop and persists
    /// the entries merged before it), the durability gates and the returned
    /// vector mapping to the original row positions.
    fn embed_misses(
        &self,
        rows: &[(MemoryId, String, i64)],
        vectors: &mut [Option<Vec<f32>>],
        misses: &[usize],
    ) -> RetrievalResult<()> {
        let Some(_gate) = lock_gate(&self.embed_gate, self.embed_gate_timeout) else {
            // F5: the gate is held past the bound (a hung embed). Degrade to
            // the typed embed failure — the engine's existing lexical-floor
            // path — instead of stalling this caller forever. The wait never
            // held the gate or the state lock, and this caller journaled
            // nothing, so there is no partial state to clean up.
            return Err(RetrievalError::EmbedderFailed(format!(
                "the single-flight embed gate is held for over {:?} by another \
                 embed; degrading to the lexical floor instead of stalling",
                self.embed_gate_timeout
            )));
        };
        // Re-check under the state lock: another thread may have filled the
        // misses while this batch waited on the gate.
        let mut pending: Vec<usize> = Vec::new();
        {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            for &index in misses {
                let (id, content, record_time) = &rows[index];
                let tag = cached_cache_tag(&mut state, id, *record_time, content);
                match state.cache.get(id) {
                    Some(entry) if entry.provider == tag => {
                        vectors[index] = Some(entry.vector.clone());
                    }
                    _ => pending.push(index),
                }
            }
        }
        if pending.is_empty() {
            // F3/A2 + the journal-dirty gate: every miss was resolved by a
            // concurrent thread. Persist best effort before the early return
            // so removals journaled by this batch are durable even when the
            // resolving thread's persist raced ahead of them — but only when
            // the journal is dirty, so a clean early return never holds the
            // state lock across a pointless write. A batch that journaled
            // removals left the journal dirty, so the F3 durability guarantee
            // is preserved.
            if self.journal_dirty() {
                self.persist_and_surface();
            }
            return Ok(());
        }
        // T2 (agent-memory-hot-paths, S1): deduplicate the exact document
        // texts of this pending batch. `unique_of_slot[position]` maps every
        // pending row to its first-seen unique text, so the embed call carries
        // each unique text once (in first-seen order) and the merge below maps
        // the returned vectors back to every original row position. A
        // unique-only batch takes this path with no extra work beyond the map.
        let mut unique_texts: Vec<String> = Vec::new();
        let mut first_seen: HashMap<&str, usize> = HashMap::new();
        let mut unique_of_slot: Vec<usize> = Vec::with_capacity(pending.len());
        for &index in &pending {
            let content = rows[index].1.as_str();
            match first_seen.entry(content) {
                std::collections::hash_map::Entry::Occupied(occupied) => {
                    unique_of_slot.push(*occupied.get());
                }
                std::collections::hash_map::Entry::Vacant(vacant) => {
                    unique_of_slot.push(unique_texts.len());
                    unique_texts.push(content.to_string());
                    vacant.insert(unique_texts.len() - 1);
                }
            }
        }
        let mut embeddings = self.embedder.embed(&unique_texts, EmbedRole::Document)?;
        // One vector per unique text, aligned by position: a cardinality
        // mismatch refuses loudly as the typed embed failure instead of
        // silently dropping the trailing vectors (usage-telemetry F3
        // R2-002/R3-001). The expected count is the deduplicated batch the
        // provider was actually asked for.
        if embeddings.len() != unique_texts.len() {
            return Err(RetrievalError::EmbedderFailed(format!(
                "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                unique_texts.len(),
                embeddings.len()
            )));
        }
        // A unique-only text moves its vector out of the batch result (no
        // clone, parity with the pre-dedup path); a repeated text clones the
        // shared vector for every occurrence, because each row still owns its
        // own cache entry.
        let mut occurrences = vec![0usize; unique_texts.len()];
        for &unique in &unique_of_slot {
            occurrences[unique] += 1;
        }
        // Merge the batch back under the state lock.
        let (merge_error, warn_count) = {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            let mut merge_error: Option<RetrievalError> = None;
            for (position, &slot) in pending.iter().enumerate() {
                let (id, content, record_time) = &rows[slot];
                let unique = unique_of_slot[position];
                let vector = if occurrences[unique] == 1 {
                    std::mem::take(&mut embeddings[unique])
                } else {
                    embeddings[unique].clone()
                };
                let entry = match CacheEntry::new(
                    id.clone(),
                    cached_cache_tag(&mut state, id, *record_time, content),
                    vector,
                ) {
                    Ok(entry) => entry,
                    Err(_) => {
                        merge_error = Some(RetrievalError::VectorFailed(
                            "the provider returned an invalid embedding vector".to_string(),
                        ));
                        break;
                    }
                };
                vectors[slot] = Some(entry.vector.clone());
                state.cache.insert(entry.clone());
                if append_journal(&mut state.journal, &CacheOp::Put(entry)).is_err() {
                    merge_error = Some(RetrievalError::VectorFailed(
                        "the cache journal could not encode the entry".to_string(),
                    ));
                    break;
                }
                state.journal_ops += 1;
                state.journal_dirty = true;
            }
            // A1: a mid-batch failure (an invalid vector or a journal encode
            // error) still persists the entries inserted before it, best
            // effort, instead of leaving them journal-only in memory; the
            // typed error is returned after the persist.
            let warn_count = persist(&mut state);
            (merge_error, warn_count)
        };
        if let Some(persistence_failures) = warn_count {
            warn_persistence_failures(persistence_failures);
        }
        if let Some(error) = merge_error {
            return Err(error);
        }
        Ok(())
    }

    /// Persists the state best effort and surfaces a once-per-burst
    /// persistence-failure warning outside the state lock (F2): the gate is
    /// decided under the lock, the warning is emitted after the lock is
    /// released, so a slow tracing subscriber never serializes the search
    /// path behind the mutex.
    fn persist_and_surface(&self) {
        let warn_count = {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            persist(&mut state)
        };
        if let Some(persistence_failures) = warn_count {
            warn_persistence_failures(persistence_failures);
        }
    }
}

impl VectorSource for PersistentEmbeddingSource {
    fn vectors(&self, ids: &[MemoryId]) -> RetrievalResult<Vec<VectorEntry>> {
        self.load_vectors(ids, None)
    }

    fn snapshot_vectors(&self, rows: &[&Candidate]) -> RetrievalResult<Vec<VectorEntry>> {
        let ids: Vec<_> = rows.iter().map(|row| row.id.clone()).collect();
        self.load_vectors(&ids, Some(rows))
    }
}

impl PersistentEmbeddingSource {
    fn load_vectors(
        &self,
        ids: &[MemoryId],
        snapshot: Option<&[&Candidate]>,
    ) -> RetrievalResult<Vec<VectorEntry>> {
        let mut rows: Vec<(MemoryId, String, i64)> = Vec::with_capacity(ids.len());
        let mut stale_ids: Vec<MemoryId> = Vec::new();
        for (index, id) in ids.iter().enumerate() {
            let record = self
                .store
                .get(id, None)
                .map_err(|error| RetrievalError::SourceFailed(error.to_string()))?;
            if let Some(snapshot) = snapshot {
                let expected = snapshot[index];
                if !record.as_ref().is_some_and(|row| {
                    crate::state::is_searchable(row)
                        && row.content == expected.content
                        && Some(row.updated_at) == expected.updated_at
                }) {
                    return Err(RetrievalError::SourceFailed(
                        "authorized snapshot changed".into(),
                    ));
                }
            }
            match record {
                Some(record)
                    if crate::state::is_searchable(&record)
                        && !record.content.trim().is_empty() =>
                {
                    rows.push((
                        id.clone(),
                        record.content,
                        record.bi_temporal.record_time.millis(),
                    ));
                }
                _ => stale_ids.push(id.clone()),
            }
        }
        // Snapshot the cache under the lock; the blocking embed call happens
        // outside it, so a warm hit is never serialized behind a slow or hung
        // embed (R1-001/R3-lock/R4-lock).
        let mut vectors: Vec<Option<Vec<f32>>> = vec![None; rows.len()];
        let mut misses: Vec<usize> = Vec::new();
        let mut removals = 0;
        {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            for (index, (id, content, record_time)) in rows.iter().enumerate() {
                let tag = cached_cache_tag(&mut state, id, *record_time, content);
                match state.cache.get(id) {
                    Some(entry) if entry.provider == tag => {
                        vectors[index] = Some(entry.vector.clone());
                        state.stats.hits.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        misses.push(index);
                        state.stats.misses.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            // A requested id whose record is gone, purged or contentless can
            // never be served again: drop its cached entry and journal the
            // removal so the sidecar does not grow monotonically with churn
            // (verifier V1).
            for id in &stale_ids {
                // The fingerprint entry describes a record version that is no
                // longer served; drop it so the map does not grow with churn
                // (a reused id always carries a later record time and would
                // recompute anyway).
                state.fingerprints.remove(id);
                if state.cache.get(id).is_some() {
                    state.cache.remove(id);
                    if append_journal(&mut state.journal, &CacheOp::Remove(id.clone())).is_ok() {
                        state.journal_ops += 1;
                        state.journal_dirty = true;
                        removals += 1;
                    }
                }
            }
        }
        if !misses.is_empty() {
            let embed_result = self.embed_misses(&rows, &mut vectors, &misses);
            if embed_result.is_err() && removals > 0 {
                // F3/A2: the embed-failure and cardinality-mismatch early
                // returns must not lose the journaled removals: persist them
                // best effort before returning the typed error. (The
                // mid-batch invalid-vector path already persisted inside
                // `embed_misses`; the extra persist is idempotent.)
                self.persist_and_surface();
            }
            embed_result?;
        } else if removals > 0 {
            self.persist_and_surface();
        }
        let mut entries = Vec::with_capacity(rows.len());
        for ((id, _, _), vector) in rows.into_iter().zip(vectors) {
            let vector = vector.ok_or_else(|| {
                RetrievalError::VectorFailed("every requested row resolved to a vector".to_string())
            })?;
            entries.push(VectorEntry::new(id, vector).map_err(|_| {
                RetrievalError::VectorFailed(
                    "the provider returned an invalid embedding vector".to_string(),
                )
            })?);
        }
        Ok(entries)
    }
}

/// The in-memory query-embedding cache: the query-role embeddings of the
/// session, so a repeated identical search does not re-embed the query either
/// (the corpus side is the persistent [`PersistentEmbeddingSource`]). The
/// document role passes through untouched — corpus vectors belong to the
/// sidecar, never to this session cache — and the cache is bounded and
/// disposable: it clears as a whole when it would exceed
/// [`QUERY_CACHE_MAX_ENTRIES`].
pub struct CachedQueryEmbedder {
    inner: Arc<dyn Embedder>,
    cache: Mutex<HashMap<String, Vec<f32>>>,
    /// The single-flight gate: held only across the blocking embed call, so a
    /// warm cache hit is never serialized behind a slow embed and concurrent
    /// misses single-flight instead of stampeding duplicate embeds
    /// (R1-001/R3-lock/R4-lock).
    embed_gate: Mutex<()>,
    /// The bounded wait for the single-flight gate (F5); the production
    /// default is [`EMBED_GATE_TIMEOUT`].
    embed_gate_timeout: Duration,
}

impl std::fmt::Debug for CachedQueryEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedQueryEmbedder")
            .field("embedder", &self.inner.name())
            .finish_non_exhaustive()
    }
}

impl CachedQueryEmbedder {
    /// Wraps the embedder with the session query cache.
    #[must_use]
    pub fn new(inner: Arc<dyn Embedder>) -> Self {
        Self {
            inner,
            cache: Mutex::new(HashMap::new()),
            embed_gate: Mutex::new(()),
            embed_gate_timeout: EMBED_GATE_TIMEOUT,
        }
    }

    /// Overrides the bounded wait for the single-flight query embed gate
    /// (F5): the test seam for the timeout. The production default is
    /// [`EMBED_GATE_TIMEOUT`]; a shorter bound only changes how quickly a
    /// caller degrades behind a hung embed.
    #[must_use]
    pub fn with_embed_gate_timeout(mut self, timeout: Duration) -> Self {
        self.embed_gate_timeout = timeout;
        self
    }
}

impl Embedder for CachedQueryEmbedder {
    fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if role != EmbedRole::Query {
            return self.inner.embed(texts, role);
        }
        // Snapshot the cache under the lock; the blocking embed call happens
        // outside it, so a warm hit is never serialized behind a slow embed
        // (R1-001/R3-lock/R4-lock).
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut misses: Vec<usize> = Vec::new();
        {
            let cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
            for (index, text) in texts.iter().enumerate() {
                match cache.get(text) {
                    Some(vector) => results[index] = Some(vector.clone()),
                    None => misses.push(index),
                }
            }
        }
        if !misses.is_empty() {
            let Some(_gate) = lock_gate(&self.embed_gate, self.embed_gate_timeout) else {
                // F5: the gate is held past the bound (a hung embed). Degrade
                // to the typed embed failure instead of stalling this caller
                // forever. The wait never held the gate or the cache lock.
                return Err(RetrievalError::EmbedderFailed(format!(
                    "the single-flight query embed gate is held for over {:?} by \
                     another embed; degrading instead of stalling",
                    self.embed_gate_timeout
                )));
            };
            // Re-check under the cache lock: another thread may have embedded
            // the same texts while this batch waited on the gate.
            let mut pending: Vec<usize> = Vec::new();
            {
                let cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
                for &index in &misses {
                    match cache.get(&texts[index]) {
                        Some(vector) => results[index] = Some(vector.clone()),
                        None => pending.push(index),
                    }
                }
            }
            if !pending.is_empty() {
                let miss_texts: Vec<String> =
                    pending.iter().map(|index| texts[*index].clone()).collect();
                let vectors = self.inner.embed(&miss_texts, role)?;
                if vectors.len() != miss_texts.len() {
                    return Err(RetrievalError::EmbedderFailed(format!(
                        "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                        miss_texts.len(),
                        vectors.len()
                    )));
                }
                let mut cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
                if cache.len() + pending.len() > QUERY_CACHE_MAX_ENTRIES {
                    cache.clear();
                }
                for (slot, vector) in pending.iter().zip(vectors) {
                    cache.insert(texts[*slot].clone(), vector.clone());
                    results[*slot] = Some(vector);
                }
            }
        }
        results
            .into_iter()
            .map(|vector| {
                vector.ok_or_else(|| {
                    RetrievalError::VectorFailed(
                        "every requested slot resolved to a vector".to_string(),
                    )
                })
            })
            .collect()
    }

    fn name(&self) -> String {
        self.inner.name()
    }
}

/// Composes the retrieval providers over the canonical store from the resolved
/// settings (usage-telemetry F3).
///
/// * With a configured embed endpoint (the settings document or its folded
///   environment chain) the composition wires the loopback embed provider, a
///   rerank provider when a rerank endpoint is configured too, and the
///   read-path vector source, and the capability snapshot reports the semantic
///   capability so the plan selector never takes `R0`.
/// * Without a configured endpoint, or with a configuration the local-only
///   guard refuses at construction, the audited keyword floor stays: no
///   provider, no network, and the plan records `no_semantic_provider`.
#[must_use]
pub fn compose_retrieval_providers(
    store: Arc<Store>,
    settings: &RhizomaSettings,
) -> RetrievalProviders {
    let embed_configured = settings
        .embed_base_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    if !embed_configured {
        return RetrievalProviders::keyword_only(store);
    }
    // A refused configuration (the local-only guard, a malformed numeric knob)
    // degrades to the keyword floor: the engine never fails hard and the plan
    // records the closed reason; the doctor surface reports the refusal loudly.
    let Ok(provider) = LoopbackProvider::from_settings(settings, &ProcessEnv) else {
        return RetrievalProviders::keyword_only(store);
    };
    let provider = Arc::new(provider);
    // The cache identity is the provider's embedding fingerprint (endpoint +
    // model), so a model or endpoint change invalidates the sidecar even when
    // the reported provider name stays the same.
    let identity = provider.embed_fingerprint();
    // A waiter should not spend a second full request budget in the queue.
    let gate_timeout = (provider.embed_timeout() / 2).min(EMBED_GATE_TIMEOUT);
    let embedder: Arc<dyn Embedder> = Arc::new(
        CachedQueryEmbedder::new(Arc::new(LoopbackEmbedderAdapter::new(Arc::clone(
            &provider,
        ))))
        .with_embed_gate_timeout(gate_timeout),
    );
    let rerank_configured = settings
        .rerank_base_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    let reranker: Option<Arc<dyn Reranker>> =
        if rerank_configured && provider.config().rerank_is_available() {
            Some(Arc::new(LoopbackRerankerAdapter::new(Arc::clone(
                &provider,
            ))))
        } else {
            None
        };
    let reranker_state = if reranker.is_some() {
        CapabilityState::Available
    } else {
        CapabilityState::Unavailable
    };
    RetrievalProviders {
        records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
        embedder: Some(Arc::clone(&embedder)),
        reranker,
        vectors: Some(Arc::new(
            PersistentEmbeddingSource::open_with_identity(
                Arc::clone(&store),
                Arc::clone(&embedder),
                identity,
            )
            .with_embed_gate_timeout(gate_timeout),
        ) as Arc<dyn VectorSource>),
        graph: None,
        capabilities: Capabilities {
            embedder: CapabilityState::Available,
            reranker: reranker_state,
            graph: CapabilityState::Unavailable,
            vectors: CapabilityState::Available,
            temporal_fields: CapabilityState::Unavailable,
        },
    }
}
