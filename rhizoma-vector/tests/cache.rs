//! Embedding cache snapshot + journal contract: versioned, checksummed,
//! deterministic encoding and corrupt-tail recovery that never loses valid
//! entries (ADR-007: derived, disposable cache).

use rhizoma_domain::MemoryId;
use rhizoma_vector::{
    CacheEntry, CacheOp, EmbeddingCache, VectorError, append_journal, replay_journal,
};

fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("literal id is valid")
}

fn entry(raw: &str, provider: &str, vector: Vec<f32>) -> CacheEntry {
    CacheEntry::new(id(raw), provider, vector).expect("fixture entry is valid")
}

fn put(raw: &str, vector: Vec<f32>) -> CacheOp {
    CacheOp::Put(entry(raw, "model-a", vector))
}

fn error_of<T>(result: Result<T, VectorError>) -> VectorError {
    match result {
        Ok(_) => panic!("expected a failure, got Ok"),
        Err(error) => error,
    }
}

fn fixture_ops() -> Vec<CacheOp> {
    vec![
        put("b", vec![0.1, 0.2, 0.3]),
        put("a", vec![1.0, -1.0, 0.5]),
        put("b", vec![0.4, 0.5, 0.6]),
        CacheOp::Remove(id("a")),
        put("c", vec![2.0, 0.0, -2.0]),
    ]
}

fn integrated(ops: &[CacheOp]) -> EmbeddingCache {
    let mut cache = EmbeddingCache::new();
    for op in ops {
        cache.apply(op);
    }
    cache
}

fn journal_of(ops: &[CacheOp]) -> Vec<u8> {
    let mut journal = Vec::new();
    for op in ops {
        append_journal(&mut journal, op).expect("appends");
    }
    journal
}

#[test]
fn cache_entry_validates_provider_and_vector() {
    let error = error_of(CacheEntry::new(id("a"), "  ", vec![1.0]));
    assert!(
        matches!(error, VectorError::InvalidInput(_)),
        "unexpected error: {error:?}"
    );

    let error = error_of(CacheEntry::new(id("a"), "model-a", Vec::new()));
    assert!(matches!(error, VectorError::ZeroDimension));

    let error = error_of(CacheEntry::new(id("a"), "model-a", vec![f32::NAN]));
    assert!(matches!(error, VectorError::NonFinite { index: 0, .. }));

    let valid = CacheEntry::new(id("a"), "model-a", vec![0.5, -0.5]).expect("valid entry");
    assert_eq!(valid.id.as_str(), "a");
    assert_eq!(valid.provider, "model-a");
}

#[test]
fn cache_insert_get_remove_and_iteration_are_id_sorted() {
    let mut cache = EmbeddingCache::new();
    assert!(cache.is_empty());
    assert_eq!(cache.len(), 0);

    assert!(cache.insert(entry("b", "model-a", vec![1.0])).is_none());
    assert!(cache.insert(entry("a", "model-a", vec![2.0])).is_none());
    let replaced = cache
        .insert(entry("b", "model-a", vec![3.0]))
        .expect("replacing an existing id returns the previous entry");
    assert_eq!(replaced.vector, vec![1.0]);
    assert_eq!(cache.len(), 2);

    let ids: Vec<&str> = cache.iter().map(|(key, _)| key.as_str()).collect();
    assert_eq!(ids, vec!["a", "b"]);
    assert_eq!(cache.get(&id("b")).expect("present").vector, vec![3.0]);
    assert!(cache.get(&id("missing")).is_none());

    let removed = cache.remove(&id("a")).expect("present");
    assert_eq!(removed.id.as_str(), "a");
    assert!(cache.remove(&id("a")).is_none());
    assert_eq!(cache.len(), 1);
}

#[test]
fn snapshot_roundtrip_is_byte_deterministic() {
    let forward_ops = vec![
        put("b", vec![0.1, 0.2, 0.3]),
        put("a", vec![1.0, -1.0, 0.5]),
        put("c", vec![2.0, 0.0, -2.0]),
    ];
    let reverse_ops = vec![
        put("c", vec![2.0, 0.0, -2.0]),
        put("a", vec![1.0, -1.0, 0.5]),
        put("b", vec![0.1, 0.2, 0.3]),
    ];
    let forward = integrated(&forward_ops);
    let reverse = integrated(&reverse_ops);
    assert_eq!(
        forward, reverse,
        "insertion order must not change cache state"
    );

    let bytes = forward.encode_snapshot().expect("encodes");
    assert_eq!(
        reverse.encode_snapshot().expect("encodes"),
        bytes,
        "equal caches must encode to identical bytes"
    );

    let decoded = EmbeddingCache::decode_snapshot(&bytes).expect("decodes");
    assert_eq!(decoded, forward);
    assert_eq!(decoded.len(), forward.len());
    assert_eq!(decoded.encode_snapshot().expect("re-encodes"), bytes);

    let empty = EmbeddingCache::new();
    let empty_bytes = empty.encode_snapshot().expect("encodes empty cache");
    assert_eq!(
        EmbeddingCache::decode_snapshot(&empty_bytes).expect("decodes empty cache"),
        empty
    );
}

#[test]
fn snapshot_with_unknown_version_is_refused_loudly() {
    let cache = integrated(&fixture_ops());
    let mut bytes = cache.encode_snapshot().expect("encodes");
    bytes[4..8].copy_from_slice(&42u32.to_le_bytes());

    let error = error_of(EmbeddingCache::decode_snapshot(&bytes));
    assert!(
        matches!(
            error,
            VectorError::UnsupportedVersion {
                kind: "cache snapshot",
                found: 42
            }
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(error.to_string(), "unsupported cache snapshot version: 42");
}

#[test]
fn corrupt_snapshots_are_refused_without_panicking() {
    let cache = integrated(&fixture_ops());
    let valid = cache.encode_snapshot().expect("encodes");

    let mut flipped = valid.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0xFF;
    let error = error_of(EmbeddingCache::decode_snapshot(&flipped));
    assert!(
        matches!(
            error,
            VectorError::Corrupt {
                kind: "cache snapshot",
                ..
            }
        ),
        "unexpected error: {error:?}"
    );

    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    let error = error_of(EmbeddingCache::decode_snapshot(&bad_magic));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "cache snapshot",
            ..
        }
    ));

    let error = error_of(EmbeddingCache::decode_snapshot(&valid[..6]));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "cache snapshot",
            ..
        }
    ));

    let error = error_of(EmbeddingCache::decode_snapshot(&[]));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "cache snapshot",
            ..
        }
    ));
}

#[test]
fn journal_append_and_replay_reconstructs_the_cache() {
    let ops = fixture_ops();
    let cache = integrated(&ops);
    let journal = journal_of(&ops);
    assert!(
        journal.len() > 8,
        "journal must carry a header plus at least one frame"
    );
    assert_eq!(
        journal,
        journal_of(&ops),
        "the same ops must encode to identical journal bytes"
    );

    let replay = replay_journal(&journal).expect("replays clean journal");
    assert_eq!(replay.cache, cache);
    assert_eq!(replay.stats.applied, ops.len());
    assert_eq!(replay.stats.dropped_tail_bytes, 0);
}

#[test]
fn journal_replay_of_empty_bytes_is_an_empty_cache() {
    let replay = replay_journal(&[]).expect("empty journal replays");
    assert_eq!(replay.cache, EmbeddingCache::new());
    assert_eq!(replay.stats.applied, 0);
    assert_eq!(replay.stats.dropped_tail_bytes, 0);
}

#[test]
fn journal_recovery_drops_a_truncated_tail_without_losing_valid_entries() {
    let ops = fixture_ops();
    let journal = journal_of(&ops);

    let mut truncated = journal.clone();
    let cut = truncated.len() - 3;
    truncated.truncate(cut);
    let last_frame_start = journal_of(&ops[..ops.len() - 1]).len();
    let replay = replay_journal(&truncated).expect("truncated tail recovers");
    assert_eq!(replay.stats.applied, ops.len() - 1);
    assert_eq!(
        replay.stats.dropped_tail_bytes,
        truncated.len() - last_frame_start,
        "the whole unusable final frame is reported as dropped tail"
    );
    assert_eq!(
        replay.cache,
        integrated(&ops[..ops.len() - 1]),
        "every valid entry before the truncated frame must survive"
    );
}

#[test]
fn journal_recovery_drops_a_checksum_failed_frame_and_its_tail() {
    let ops = fixture_ops();
    let journal = journal_of(&ops);
    let last = journal.len() - 1;

    let mut flipped = journal.clone();
    flipped[last] ^= 0xFF;
    let replay = replay_journal(&flipped).expect("checksum failure recovers");
    assert_eq!(replay.stats.applied, ops.len() - 1);
    assert!(replay.stats.dropped_tail_bytes > 0);
    assert_eq!(replay.cache, integrated(&ops[..ops.len() - 1]));

    let mut garbage_tail = journal.clone();
    garbage_tail.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02]);
    let replay = replay_journal(&garbage_tail).expect("garbage tail recovers");
    assert_eq!(replay.stats.applied, ops.len());
    assert_eq!(replay.stats.dropped_tail_bytes, 6);
    assert_eq!(replay.cache, integrated(&ops));
}

#[test]
fn journal_recovery_keeps_entries_before_a_corrupted_middle_frame() {
    let ops = fixture_ops();
    let journal = journal_of(&ops);

    let first_two = journal_of(&ops[..2]);
    let mut corrupted = journal.clone();
    // Flip the last byte of the third frame, which is the frame right after `first_two.len()`.
    let third_frame_end = journal_of(&ops[..3]).len();
    corrupted[third_frame_end - 1] ^= 0xFF;
    assert!(third_frame_end > first_two.len());

    let replay = replay_journal(&corrupted).expect("middle corruption truncates the tail");
    assert_eq!(replay.stats.applied, 2);
    assert_eq!(
        replay.stats.dropped_tail_bytes,
        journal.len() - first_two.len()
    );
    assert_eq!(replay.cache, integrated(&ops[..2]));
}

#[test]
fn journal_with_unknown_version_is_refused_loudly() {
    let journal = journal_of(&fixture_ops());
    let mut bytes = journal.clone();
    bytes[4..8].copy_from_slice(&9u32.to_le_bytes());

    let error = error_of(replay_journal(&bytes));
    assert!(
        matches!(
            error,
            VectorError::UnsupportedVersion {
                kind: "embedding journal",
                found: 9
            }
        ),
        "unexpected error: {error:?}"
    );
    assert_eq!(
        error.to_string(),
        "unsupported embedding journal version: 9"
    );
}

#[test]
fn journal_with_a_bad_or_truncated_header_is_refused() {
    let error = error_of(replay_journal(b"NOPE\x01\x00\x00\x00"));
    assert!(
        matches!(
            error,
            VectorError::Corrupt {
                kind: "embedding journal",
                ..
            }
        ),
        "unexpected error: {error:?}"
    );

    let error = error_of(replay_journal(b"RZ"));
    assert!(matches!(
        error,
        VectorError::Corrupt {
            kind: "embedding journal",
            ..
        }
    ));
}

#[test]
fn snapshot_plus_journal_apply_matches_the_integrated_cache() {
    let ops = fixture_ops();
    let snapshot_cache = integrated(&ops[..2]);
    let snapshot = snapshot_cache.encode_snapshot().expect("encodes");
    let tail = journal_of(&ops[2..]);

    let mut restored = EmbeddingCache::decode_snapshot(&snapshot).expect("decodes snapshot");
    let stats = restored
        .apply_journal(&tail)
        .expect("applies valid journal tail");
    assert_eq!(stats.applied, ops.len() - 2);
    assert_eq!(stats.dropped_tail_bytes, 0);
    assert_eq!(restored, integrated(&ops));

    let replay = replay_journal(&tail).expect("replays tail from scratch");
    assert_eq!(replay.cache, integrated(&ops[2..]));
    assert_eq!(replay.stats.applied, ops.len() - 2);
}
