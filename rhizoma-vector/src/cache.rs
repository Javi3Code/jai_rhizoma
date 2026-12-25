//! Embedding cache snapshot + append-only journal (ADR-007: derived, disposable
//! cache; versioned formats that refuse unknown versions loudly).
//!
//! Both formats are pure in-memory byte buffers (ADR-003 rule 3: no filesystem,
//! no network in this crate):
//!
//! - **Snapshot** (`RZCS`): magic, format version, CRC-32 and a zlib-compressed
//!   JSON body of entries sorted by id, so equal caches encode byte-identically.
//! - **Journal** (`RZJC`): magic and format version followed by append-only
//!   frames of `[len u32 LE][crc32 u32 LE][JSON op]`. Replay stops at the first
//!   corrupt or truncated frame and reports the dropped tail, keeping every
//!   entry committed before it.

use std::collections::BTreeMap;

use rhizoma_domain::MemoryId;
use serde::{Deserialize, Serialize};

use crate::codec::{crc32, decode_blob, encode_blob, from_json, to_json};
use crate::error::{VectorError, VectorResult};
use crate::math::validate_vector;

/// Version tag of the embedding cache snapshot format.
pub const SNAPSHOT_FORMAT_VERSION: u32 = 1;
/// Version tag of the append-only embedding cache journal format.
pub const JOURNAL_FORMAT_VERSION: u32 = 1;

const SNAPSHOT_MAGIC: [u8; 4] = *b"RZCS";
const JOURNAL_MAGIC: [u8; 4] = *b"RZJC";
const SNAPSHOT_KIND: &str = "cache snapshot";
const JOURNAL_KIND: &str = "embedding journal";
const JOURNAL_HEADER_LEN: usize = 8;
const FRAME_HEADER_LEN: usize = 8;

/// One cached embedding with its provenance identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheEntry {
    /// Stable record identifier the embedding belongs to.
    pub id: MemoryId,
    /// Provider/model identity that produced the vector.
    pub provider: String,
    /// Finite, non-empty embedding vector.
    pub vector: Vec<f32>,
}

impl CacheEntry {
    /// Builds a validated cache entry, refusing a blank provider or an invalid vector.
    pub fn new(id: MemoryId, provider: impl Into<String>, vector: Vec<f32>) -> VectorResult<Self> {
        let entry = Self {
            id,
            provider: provider.into(),
            vector,
        };
        entry.validate()?;
        Ok(entry)
    }

    /// Validates the provider identity and the vector.
    pub fn validate(&self) -> VectorResult<()> {
        if self.provider.trim().is_empty() {
            return Err(VectorError::InvalidInput(
                "embedding provider must not be blank".to_string(),
            ));
        }
        validate_vector(&self.vector)
    }
}

/// One journal operation; the journal is an append-only sequence of these.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CacheOp {
    /// Insert or replace the embedding for the entry id.
    Put(CacheEntry),
    /// Drop the cached embedding for the id.
    Remove(MemoryId),
}

/// In-memory embedding cache keyed by record id (ordered by id).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EmbeddingCache {
    entries: BTreeMap<MemoryId, CacheEntry>,
}

/// Outcome of replaying a journal: applied operations and dropped corrupt tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JournalStats {
    /// Number of operations applied before the replay stopped.
    pub applied: usize,
    /// Number of trailing bytes discarded because the frame was corrupt or truncated.
    pub dropped_tail_bytes: usize,
}

/// A cache replayed from scratch together with its replay statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalReplay {
    /// Cache state after applying every valid operation.
    pub cache: EmbeddingCache,
    /// Applied/dropped statistics of the replay.
    pub stats: JournalStats,
}

/// Snapshot body: entries sorted by id so encoding is byte-deterministic.
#[derive(Debug, Serialize, Deserialize)]
struct SnapshotPayload {
    entries: Vec<CacheEntry>,
}

impl EmbeddingCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an entry, returning the previous one when replaced.
    pub fn insert(&mut self, entry: CacheEntry) -> Option<CacheEntry> {
        self.entries.insert(entry.id.clone(), entry)
    }

    /// Removes the entry for the id, returning it when present.
    pub fn remove(&mut self, id: &MemoryId) -> Option<CacheEntry> {
        self.entries.remove(id)
    }

    /// Borrows the cached entry for the id.
    pub fn get(&self, id: &MemoryId) -> Option<&CacheEntry> {
        self.entries.get(id)
    }

    /// Number of cached entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates entries ordered by id ascending.
    pub fn iter(&self) -> impl Iterator<Item = (&MemoryId, &CacheEntry)> {
        self.entries.iter()
    }

    /// Applies one journal operation in memory.
    pub fn apply(&mut self, op: &CacheOp) {
        match op {
            CacheOp::Put(entry) => {
                self.entries.insert(entry.id.clone(), entry.clone());
            }
            CacheOp::Remove(id) => {
                self.entries.remove(id);
            }
        }
    }

    /// Encodes the cache into the versioned, checksummed snapshot blob.
    pub fn encode_snapshot(&self) -> VectorResult<Vec<u8>> {
        let payload = SnapshotPayload {
            entries: self.entries.values().cloned().collect(),
        };
        let json = to_json(&payload, SNAPSHOT_KIND)?;
        encode_blob(&SNAPSHOT_MAGIC, SNAPSHOT_FORMAT_VERSION, &json)
    }

    /// Decodes and re-validates a snapshot blob; unknown versions are refused loudly.
    pub fn decode_snapshot(bytes: &[u8]) -> VectorResult<Self> {
        let json = decode_blob(
            &SNAPSHOT_MAGIC,
            SNAPSHOT_KIND,
            SNAPSHOT_FORMAT_VERSION,
            bytes,
        )?;
        let payload: SnapshotPayload = from_json(&json, SNAPSHOT_KIND)?;
        let mut cache = Self::new();
        for entry in payload.entries {
            entry.validate().map_err(|error| VectorError::Corrupt {
                kind: SNAPSHOT_KIND,
                reason: format!("invalid cache entry: {error}"),
            })?;
            if cache.insert(entry).is_some() {
                return Err(VectorError::Corrupt {
                    kind: SNAPSHOT_KIND,
                    reason: "duplicate cache entry id".to_string(),
                });
            }
        }
        Ok(cache)
    }

    /// Replays an append-only journal on top of this cache.
    ///
    /// A truncated, checksum-failed or unparsable frame stops the replay and is
    /// reported in [`JournalStats::dropped_tail_bytes`]; every operation before
    /// it stays applied. A malformed header or an unknown journal version is a
    /// loud error instead.
    pub fn apply_journal(&mut self, journal: &[u8]) -> VectorResult<JournalStats> {
        if journal.is_empty() {
            return Ok(JournalStats::default());
        }
        if journal.len() < JOURNAL_HEADER_LEN {
            return Err(VectorError::Corrupt {
                kind: JOURNAL_KIND,
                reason: format!("truncated journal header: {} bytes", journal.len()),
            });
        }
        if journal.get(..4) != Some(JOURNAL_MAGIC.as_slice()) {
            return Err(VectorError::Corrupt {
                kind: JOURNAL_KIND,
                reason: "bad journal magic".to_string(),
            });
        }
        let version = u32::from_le_bytes([journal[4], journal[5], journal[6], journal[7]]);
        if version != JOURNAL_FORMAT_VERSION {
            return Err(VectorError::UnsupportedVersion {
                kind: JOURNAL_KIND,
                found: version,
            });
        }

        let mut offset = JOURNAL_HEADER_LEN;
        let mut applied = 0usize;
        while offset < journal.len() {
            let remaining = journal.len() - offset;
            if remaining < FRAME_HEADER_LEN {
                return Ok(JournalStats {
                    applied,
                    dropped_tail_bytes: remaining,
                });
            }
            let length = u32::from_le_bytes([
                journal[offset],
                journal[offset + 1],
                journal[offset + 2],
                journal[offset + 3],
            ]) as usize;
            let checksum = u32::from_le_bytes([
                journal[offset + 4],
                journal[offset + 5],
                journal[offset + 6],
                journal[offset + 7],
            ]);
            let payload_start = offset + FRAME_HEADER_LEN;
            let available = journal.len() - payload_start;
            if length == 0 || available < length {
                return Ok(JournalStats {
                    applied,
                    dropped_tail_bytes: remaining,
                });
            }
            let payload = &journal[payload_start..payload_start + length];
            if crc32(payload) != checksum {
                return Ok(JournalStats {
                    applied,
                    dropped_tail_bytes: remaining,
                });
            }
            match serde_json::from_slice::<CacheOp>(payload) {
                Ok(op) => {
                    self.apply(&op);
                    applied += 1;
                }
                Err(_) => {
                    return Ok(JournalStats {
                        applied,
                        dropped_tail_bytes: remaining,
                    });
                }
            }
            offset = payload_start + length;
        }
        Ok(JournalStats {
            applied,
            dropped_tail_bytes: 0,
        })
    }
}

impl<'a> IntoIterator for &'a EmbeddingCache {
    type Item = (&'a MemoryId, &'a CacheEntry);
    type IntoIter = std::collections::btree_map::Iter<'a, MemoryId, CacheEntry>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

/// Appends one checksummed frame to a journal byte buffer.
///
/// When the buffer is empty the journal header (magic + version) is written
/// first, so callers can append to an in-memory buffer without any I/O.
pub fn append_journal(journal: &mut Vec<u8>, op: &CacheOp) -> VectorResult<()> {
    if journal.is_empty() {
        journal.extend_from_slice(&JOURNAL_MAGIC);
        journal.extend_from_slice(&JOURNAL_FORMAT_VERSION.to_le_bytes());
    }
    let payload = to_json(op, JOURNAL_KIND)?;
    let length = u32::try_from(payload.len()).map_err(|_| {
        VectorError::InvalidInput("journal frame exceeds the u32 length limit".to_string())
    })?;
    let checksum = crc32(&payload);
    journal.extend_from_slice(&length.to_le_bytes());
    journal.extend_from_slice(&checksum.to_le_bytes());
    journal.extend_from_slice(&payload);
    Ok(())
}

/// Replays a journal into a fresh cache, recovering safely from a corrupt tail.
pub fn replay_journal(journal: &[u8]) -> VectorResult<JournalReplay> {
    let mut cache = EmbeddingCache::new();
    let stats = cache.apply_journal(journal)?;
    Ok(JournalReplay { cache, stats })
}
