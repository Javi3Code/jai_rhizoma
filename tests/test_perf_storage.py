"""Focused contract tests for perf-040 T2 (S2): opt-in storage formats.

Spec: ``odd/tasks/perf-040.md`` S2 -- EmbeddingStore moves from JSON float
lists to a binary vector format behind an opt-in flag/env, with a reader that
transparently falls back to the JSON format so legacy caches keep working;
LocalStore offers opt-in int8 quantization of the ``vector`` BLOB (per-vector
scale, dequantization on read) and opt-in zlib compression of ``content``;
the stored format is version-gated (``PRAGMA user_version``) with a loud,
tested migration path (a version-1 store opened by an optimization-enabled
store migrates in place on a writable open; an unknown version refuses
loudly); and the default (no flags) produces the exact current format and
behavior -- byte-identical bytes, version 1, JSON cache.

Rules pinned here, through the public interface only:

* binary embedding cache: write->read round-trips identical vectors, the
  snapshot is not JSON text, a legacy JSON cache still reads with the flag
  on (and a binary snapshot reads with the flag off), the env var
  ``RHIZOMA_EMBEDDING_BINARY`` turns it on, an explicit ``binary=False``
  argument wins over the env, and a damaged binary snapshot is an empty
  cache, never an error in the retrieval path;
* default embedding cache: no flag and no env -> the snapshot is exactly the
  historical JSON document (``json.dumps(cache, indent=2)`` bytes);
* LocalStore int8 quantization: round-trips with bounded error (max abs
  error <= scale/2, the quantization grid half-step), and dequantized
  vectors rank identically on a small fixture;
* LocalStore zlib content: round-trips exactly, the stored column is a
  compressed BLOB smaller than the plain text for repetitive content;
* version gate: a default store is version 1 with the current row bytes;
  an optimized store is version 2; a version-1 store opened by an
  optimization-enabled store migrates in place on a writable open (old rows
  keep their content and their vector within the quantization bound); an
  unknown version refuses loudly with the shipped exact message; a version-2
  store reads with default flags (markers, not flags, drive decoding);
* default flags never migrate and never change the stored bytes.
"""

import json
import math
import os
import sqlite3
import struct
import sys
import zlib
from pathlib import Path

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import local_store  # noqa: E402
import stores  # noqa: E402
from local_store import (  # noqa: E402
    OPTIMIZED_SCHEMA_VERSION,
    SCHEMA_VERSION,
    LocalStore,
)
from stores import EMBED_SIDECAR_VERSION_KEY, EmbeddingStore  # noqa: E402


# --- helpers --------------------------------------------------------------


class FakeProvider:
    """A deterministic stand-in for an embeddings provider."""

    def __init__(self):
        self.calls = 0

    def name(self):
        return "fake"

    def embed(self, texts):
        self.calls += 1
        return [
            [float(len(text)), float(sum(ord(c) for c in text))]
            for text in texts
        ]


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def _sqlite_version(path):
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


# --- EmbeddingStore: binary snapshot ---------------------------------------


def test_binary_round_trip_returns_identical_vectors(tmp_path):
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()
    store = EmbeddingStore(str(path), binary=True)
    expected = provider.embed(["alpha", "beta"])
    vectors = store.vectors(provider, ["alpha", "beta"])
    assert vectors == expected

    reopened = EmbeddingStore(str(path), binary=True)
    calls_before_reopen = provider.calls
    assert reopened.vectors(provider, ["alpha", "beta"]) == vectors
    assert reopened.hits == 2
    assert reopened.misses == 0
    assert provider.calls == calls_before_reopen, "the warm cache must not re-embed"


def test_binary_snapshot_is_not_json_text(tmp_path):
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()
    EmbeddingStore(str(path), binary=True).vectors(provider, ["alpha"])
    raw = path.read_bytes()
    assert raw.startswith(stores.EMBEDDING_BINARY_MAGIC)
    with pytest.raises(ValueError):
        json.loads(raw.decode("utf-8"))


def test_legacy_json_cache_reads_with_binary_enabled_and_back(tmp_path):
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()
    plain = EmbeddingStore(str(path))
    vectors = plain.vectors(provider, ["alpha"])
    assert path.read_bytes().startswith(b"{"), "default write stays JSON"

    # The reader falls back to JSON: a legacy cache keeps working.
    with_env = EmbeddingStore(str(path), binary=True)
    assert with_env.vectors(provider, ["alpha"]) == vectors
    assert with_env.hits == 1

    # And the reverse: a binary snapshot reads with the flag off.
    binary = EmbeddingStore(str(path), binary=True)
    binary.vectors(provider, ["beta"])
    assert path.read_bytes().startswith(stores.EMBEDDING_BINARY_MAGIC)
    legacy_reader = EmbeddingStore(str(path))
    assert legacy_reader.vectors(provider, ["alpha", "beta"]) == (
        vectors + provider.embed(["beta"])
    )
    assert legacy_reader.hits == 2


def test_env_flag_turns_binary_on_and_off(tmp_path, monkeypatch):
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()

    monkeypatch.setenv("RHIZOMA_EMBEDDING_BINARY", "1")
    EmbeddingStore(str(path)).vectors(provider, ["alpha"])
    assert path.read_bytes().startswith(stores.EMBEDDING_BINARY_MAGIC)

    monkeypatch.setenv("RHIZOMA_EMBEDDING_BINARY", "0")
    EmbeddingStore(str(path)).vectors(provider, ["beta"])
    assert path.read_bytes().startswith(b"{")

    # An explicit argument wins over the environment.
    monkeypatch.setenv("RHIZOMA_EMBEDDING_BINARY", "1")
    EmbeddingStore(str(path), binary=False).vectors(provider, ["gamma"])
    assert path.read_bytes().startswith(b"{")


def test_default_embedding_snapshot_is_byte_identical_json(tmp_path, monkeypatch):
    monkeypatch.delenv("RHIZOMA_EMBEDDING_BINARY", raising=False)
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()
    store = EmbeddingStore(str(path))
    vectors = store.vectors(provider, ["alpha", "beta"])
    raw = path.read_bytes()
    loaded = json.loads(raw.decode("utf-8"))
    # The historical document shape: JSON, 2-space indent, no trailing newline.
    assert raw == json.dumps(loaded, indent=2).encode("utf-8")
    # T16: the snapshot now carries an additive version stamp beside the
    # vectors; the vectors themselves are exactly what the provider produced.
    assert loaded[EMBED_SIDECAR_VERSION_KEY] == 1
    entries = {k: v for k, v in loaded.items() if k != EMBED_SIDECAR_VERSION_KEY}
    assert sorted(entries.values()) == sorted(vectors)


def test_damaged_binary_snapshot_is_an_empty_cache(tmp_path):
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()
    path.write_bytes(stores.EMBEDDING_BINARY_MAGIC + b"\xff\xff\xff\xff")
    store = EmbeddingStore(str(path), binary=True)
    assert store.vectors(provider, ["alpha"]) == provider.embed(["alpha"])
    assert store.misses == 1
    assert store.hits == 0


def test_binary_snapshot_survives_journal_compaction(tmp_path):
    path = tmp_path / "embeddings.json"
    provider = FakeProvider()
    store = EmbeddingStore(
        str(path), binary=True, journal_from_entries=0, compact_entries=2
    )
    store.vectors(provider, ["a", "b"])
    store.vectors(provider, ["c", "d"])
    # The fold writes the merged cache in the opted-in format.
    assert path.read_bytes().startswith(stores.EMBEDDING_BINARY_MAGIC)
    reopened = EmbeddingStore(str(path), binary=True)
    expected = reopened.vectors(provider, ["a", "b", "c", "d"])
    assert reopened.hits == 4
    assert expected == [
        [float(len(t)), float(sum(ord(c) for c in t))]
        for t in ["a", "b", "c", "d"]
    ]


# --- LocalStore: int8 quantization ------------------------------------------


def test_int8_quantization_round_trip_has_bounded_error(tmp_path):
    path = tmp_path / "store.sqlite3"
    vector = [0.1, -0.5, 1.0, 0.25, -0.75, 0.0]
    store = LocalStore(path, quantize_vectors=True)
    assert store.write([{"id": "q", "content": "content", "vector": vector}]) == 1

    got = store.vector("q")
    assert len(got) == len(vector)
    scale = max(abs(v) for v in vector) / 127.0
    error = max(abs(a - b) for a, b in zip(vector, got))
    assert error <= scale / 2 + 1e-6, f"error {error} exceeds the grid half-step"

    # The stored blob carries the int8 marker, not a raw float32 list.
    conn = sqlite3.connect(str(path))
    try:
        blob = conn.execute(
            "SELECT vector FROM observations WHERE key = 'q'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert blob[0] == local_store.VECTOR_FORMAT_INT8
    assert len(blob) == 1 + 4 + len(vector)


def test_quantized_vectors_rank_identically_on_a_fixture(tmp_path):
    path = tmp_path / "store.sqlite3"
    query = [1.0, 0.0, 0.0, 0.0]
    docs = [
        [0.9, 0.1, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    store = LocalStore(path, quantize_vectors=True)
    store.write(
        [{"id": f"d{i}", "content": f"doc {i}", "vector": docs[i]} for i in range(3)]
    )
    before = sorted(range(3), key=lambda i: -_cosine(query, docs[i]))
    after = sorted(
        range(3), key=lambda i: -_cosine(query, list(store.vector(f"d{i}")))
    )
    assert before == [0, 1, 2]
    assert after == before


# --- LocalStore: zlib content ------------------------------------------------


def test_zlib_content_round_trips_and_shrinks_repetitive_text(tmp_path):
    path = tmp_path / "store.sqlite3"
    text = "lorem ipsum dolor sit amet " * 40
    store = LocalStore(path, compress_content=True)
    store.write([{"id": "z", "content": text}])

    assert store.read("z")[0].content == text
    conn = sqlite3.connect(str(path))
    try:
        raw = conn.execute(
            "SELECT content FROM observations WHERE key = 'z'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert isinstance(raw, bytes)
    assert raw.startswith(local_store.CONTENT_COMPRESSION_MAGIC)
    assert zlib.decompress(raw[len(local_store.CONTENT_COMPRESSION_MAGIC):]) == (
        text.encode("utf-8")
    )
    assert len(raw) < len(text.encode("utf-8"))


# --- LocalStore: version gate and migration ----------------------------------


def test_default_store_is_version_one_with_current_row_bytes(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([{"id": "a", "content": "hello", "vector": [1.0, 2.0, 3.0]}])
    assert SCHEMA_VERSION == 1
    assert _sqlite_version(path) == SCHEMA_VERSION
    conn = sqlite3.connect(str(path))
    try:
        row = conn.execute(
            "SELECT content, vector FROM observations WHERE key = 'a'"
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == "hello" and isinstance(row[0], str)
    assert row[1] == struct.pack("<3f", 1.0, 2.0, 3.0)


def test_optimized_store_is_version_two(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path, quantize_vectors=True)
    store.write([{"id": "a", "content": "hello", "vector": [1.0, 2.0]}])
    assert _sqlite_version(path) == OPTIMIZED_SCHEMA_VERSION == 2

    path2 = tmp_path / "compressed.sqlite3"
    LocalStore(path2, compress_content=True).write([{"id": "b", "content": "x"}])
    assert _sqlite_version(path2) == OPTIMIZED_SCHEMA_VERSION


def test_version_one_store_migrates_in_place_on_writable_open(tmp_path):
    path = tmp_path / "store.sqlite3"
    plain = LocalStore(path)
    plain.write(
        [
            {"id": "old", "content": "old content", "vector": [0.5, -0.25, 1.0]},
            {"id": "old2", "content": "second"},
        ]
    )
    assert _sqlite_version(path) == SCHEMA_VERSION

    optimized = LocalStore(path, quantize_vectors=True)
    optimized.write([{"id": "new", "content": "new row"}])
    assert _sqlite_version(path) == OPTIMIZED_SCHEMA_VERSION

    # The migrated rows keep their content exactly and their vector within
    # the quantization bound.
    assert optimized.read("old")[0].content == "old content"
    assert optimized.read("old2")[0].content == "second"
    got = optimized.vector("old")
    scale = max(abs(v) for v in [0.5, -0.25, 1.0]) / 127.0
    assert max(
        abs(a - b) for a, b in zip([0.5, -0.25, 1.0], got)
    ) <= scale / 2 + 1e-6
    assert optimized.read("new")[0].content == "new row"


def test_unknown_version_refuses_loudly_before_any_mutation(tmp_path):
    path = tmp_path / "store.sqlite3"
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA user_version = 99")
    conn.execute("CREATE TABLE observations (key TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()
    store = LocalStore(path)
    expected = (
        f"local store file {str(path)!r} has unsupported version 99; "
        f"this build reads version {SCHEMA_VERSION}"
    )
    with pytest.raises(ValueError) as excinfo:
        store.read("k")
    assert str(excinfo.value) == expected
    with pytest.raises(ValueError) as excinfo:
        store.write([{"id": "k", "content": "c"}])
    assert str(excinfo.value) == expected
    assert _sqlite_version(path) == 99


def test_version_two_store_reads_with_default_flags(tmp_path):
    path = tmp_path / "store.sqlite3"
    text = "lorem ipsum " * 20
    vector = [0.3, -0.8, 0.6]
    optimized = LocalStore(path, quantize_vectors=True, compress_content=True)
    optimized.write([{"id": "q", "content": text, "vector": vector}])

    # Decoding is driven by the stored markers, not by the constructor flags.
    plain = LocalStore(path)
    assert plain.stats().schema_version == OPTIMIZED_SCHEMA_VERSION
    assert plain.read("q")[0].content == text
    got = plain.vector("q")
    scale = max(abs(v) for v in vector) / 127.0
    assert max(abs(a - b) for a, b in zip(vector, got)) <= scale / 2 + 1e-6

    # A default-flags write into a version-2 store keeps the v2 envelope:
    # a tag-0 float32 vector and plain text content.
    plain.write([{"id": "w", "content": "plain", "vector": [1.0, 2.0]}])
    conn = sqlite3.connect(str(path))
    try:
        row = conn.execute(
            "SELECT content, vector FROM observations WHERE key = 'w'"
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == "plain" and isinstance(row[0], str)
    assert row[1] == b"\x00" + struct.pack("<2f", 1.0, 2.0)


def test_verify_reports_a_damaged_version_two_vector(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path, quantize_vectors=True)
    store.write([{"id": "q", "content": "c", "vector": [1.0, 2.0]}])
    assert store.verify().valid is True
    # A version-2 blob whose marker says int8 but carries no scale is damage.
    conn = sqlite3.connect(str(path))
    conn.execute("UPDATE observations SET vector = x'0102' WHERE key = 'q'")
    conn.commit()
    conn.close()
    report = store.verify()
    assert report.valid is False
    assert report.bad_vectors == 1


def test_default_flags_never_migrate_and_never_change_bytes(tmp_path):
    path = tmp_path / "store.sqlite3"
    store = LocalStore(path)
    store.write([{"id": "a", "content": "hello", "vector": [1.0, 2.0]}])

    again = LocalStore(path)
    again.write([{"id": "b", "content": "world"}])
    assert _sqlite_version(path) == SCHEMA_VERSION
    conn = sqlite3.connect(str(path))
    try:
        row = conn.execute(
            "SELECT content, vector FROM observations WHERE key = 'a'"
        ).fetchone()
    finally:
        conn.close()
    assert row[0] == "hello"
    assert row[1] == struct.pack("<2f", 1.0, 2.0)
    # The second write appended its row and left the first one's bytes alone.
    # (WAL keeps the main file's bytes stable until a checkpoint, so the row
    # count and the row bytes are the honest comparison here.)
    conn = sqlite3.connect(str(path))
    try:
        rows = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    finally:
        conn.close()
    assert rows == 2