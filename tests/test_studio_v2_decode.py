"""perf-040 T2c (S2 follow-up): the studio read view decodes version-2 rows.

T2b (commit 08ad638) widened the studio/CLI version gates so a version-2
store is accepted, but ``studio.SqliteStoreView`` still serves the raw
sqlite columns: a zlib-compressed ``content`` (magic ``RZC1``) arrives as
``bytes`` and an int8-quantized vector blob is never dequantized. The CLI
search path is correct because it goes through ``LocalStore.observations()``;
this unit makes the studio read view genuinely serve version-2 content:

* a version-2 store (``quantize_vectors`` / ``compress_content`` enabled,
  the T2 API) serves decoded text -- ``str``, never the stored blob -- and
  dequantized vectors within the T2 bounded error (max abs error <=
  scale/2, the quantization grid half-step);
* a version-2 store holding either kind (plain text content, a tag-0
  float32 vector) serves it unchanged -- decoding follows the stored
  markers, never the constructor flags;
* a version-1 store keeps serving plain content and raw float32 vectors
  byte-identically (the historical shape);
* an unknown-version store still refuses loudly on every read surface.

The raw-column assertions below prove the store really carries the
optimized format, so the decoded assertions are meaningful rather than
vacuous.
"""

import sqlite3
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import local_store  # noqa: E402
import rhizoma.surfaces.studio as studio  # noqa: E402
from local_store import (  # noqa: E402
    CONTENT_COMPRESSION_MAGIC,
    OPTIMIZED_SCHEMA_VERSION,
    SCHEMA_VERSION,
    VECTOR_FORMAT_FLOAT32,
    VECTOR_FORMAT_INT8,
    LocalStore,
)

# Repetitive text: zlib shrinks it, so the compressed blob is observably
# different from the plain text the view must serve.
TEXT = "lorem ipsum dolor sit amet " * 12

# A vector whose int8 quantization has a visible grid: scale = 1.0/127.
VECTOR = [0.1, -0.5, 1.0, 0.25, -0.75, 0.0]

# Values exactly representable in float32, so a tag-0 round-trip is exact.
EXACT_VECTOR = [0.5, -0.25, 1.0, 0.125, -0.75, 0.0]


def _sqlite_version(path):
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def _raw_column(path, key, column):
    """The stored column value for *key*, exactly as sqlite holds it."""
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(
            f"SELECT {column} FROM observations WHERE key = ?", (key,)
        ).fetchone()[0]
    finally:
        conn.close()


def _stamp_version(path, version):
    conn = sqlite3.connect(str(path))
    conn.execute(f"PRAGMA user_version={version}")
    conn.commit()
    conn.close()


def _seed_version_two(path, **flags):
    """A version-2 store seeded with one vectorized record."""
    store = LocalStore(path, **flags)
    store.write(
        [
            {
                "id": "quantized",
                "title": "Quantized",
                "content": TEXT,
                "vector": VECTOR,
            }
        ]
    )
    assert _sqlite_version(path) == OPTIMIZED_SCHEMA_VERSION
    return store


# --- the version-2 store: decoded content ------------------------------------


def test_version_two_store_serves_decoded_text_not_bytes(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two(db, quantize_vectors=True, compress_content=True)

    # The store really carries the compressed format: the raw column is a
    # magic-prefixed zlib blob, not text.
    raw = _raw_column(db, "quantized", "content")
    assert isinstance(raw, bytes)
    assert raw.startswith(CONTENT_COMPRESSION_MAGIC)

    view = studio.SqliteStoreView(db)
    one = view.row("quantized")
    assert one is not None
    assert isinstance(one["content"], str)
    assert one["content"] == TEXT

    rows = view.rows()
    assert len(rows) == 1
    assert all(isinstance(row["content"], str) for row in rows)
    assert rows[0]["content"] == TEXT


def test_version_two_store_serves_dequantized_vectors(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two(db, quantize_vectors=True, compress_content=True)

    # The stored blob carries the int8 marker, not a raw float32 payload.
    blob = _raw_column(db, "quantized", "vector")
    assert blob[0] == VECTOR_FORMAT_INT8
    assert len(blob) == 1 + 4 + len(VECTOR)

    view = studio.SqliteStoreView(db)
    got = view.vector("quantized")
    assert got is not None
    assert len(got) == len(VECTOR)
    scale = max(abs(value) for value in VECTOR) / 127.0
    error = max(abs(a - b) for a, b in zip(VECTOR, got))
    assert error <= scale / 2 + 1e-6, f"error {error} exceeds the grid half-step"

    # has_vector detection keeps working on the quantized format.
    assert view.row("quantized")["has_vector"] is True


def test_version_two_store_serves_either_kind_unchanged(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two(db, compress_content=True)  # quantization off

    # The quantized store holds a tag-0 float32 vector and compressed text.
    blob = _raw_column(db, "quantized", "vector")
    assert blob[0] == VECTOR_FORMAT_FLOAT32

    # A default-flags write into the same version-2 store keeps the v2
    # envelope: plain text content and a tag-0 vector (the stored markers,
    # not the constructor flags, decide the decode).
    plain = LocalStore(db)
    plain.write(
        [{"id": "plain", "title": "Plain", "content": "plain text",
          "vector": EXACT_VECTOR}]
    )

    view = studio.SqliteStoreView(db)
    one = view.row("plain")
    assert one["content"] == "plain text"
    assert isinstance(one["content"], str)
    assert view.vector("plain") == tuple(EXACT_VECTOR)
    assert one["has_vector"] is True

    # The compressed row of the same store still decodes to text.
    assert view.row("quantized")["content"] == TEXT
    assert view.vector("quantized") is not None


# --- the version-1 store: the historical shape, unchanged ---------------------


def test_version_one_store_serves_plain_content_and_vectors_unchanged(tmp_path):
    db = tmp_path / "store.sqlite3"
    store = LocalStore(db)  # default flags: version 1, the historical shape
    store.write(
        [
            {"id": "plain", "title": "Plain", "content": TEXT,
             "vector": EXACT_VECTOR},
            {"id": "bare", "title": "Bare", "content": "no vector here"},
        ]
    )
    assert _sqlite_version(db) == SCHEMA_VERSION

    # The raw columns are the historical bytes: plain text, raw float32.
    assert _raw_column(db, "plain", "content") == TEXT
    assert _raw_column(db, "plain", "vector") == struct.pack(
        f"<{len(EXACT_VECTOR)}f", *EXACT_VECTOR
    )

    view = studio.SqliteStoreView(db)
    one = view.row("plain")
    assert one["content"] == TEXT
    assert isinstance(one["content"], str)
    assert view.vector("plain") == tuple(EXACT_VECTOR)
    assert one["has_vector"] is True

    bare = view.row("bare")
    assert bare["content"] == "no vector here"
    assert bare["has_vector"] is False
    assert view.vector("bare") is None

    rows = view.rows()
    assert len(rows) == 2
    assert all(isinstance(row["content"], str) for row in rows)


# --- the unknown-version gate still refuses -----------------------------------


def test_unknown_version_store_still_refuses(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two(db, quantize_vectors=True, compress_content=True)
    _stamp_version(db, 99)
    view = studio.SqliteStoreView(db)

    with pytest.raises(ValueError, match="unsupported version 99"):
        view.rows()
    with pytest.raises(ValueError, match="unsupported version 99"):
        view.row("quantized")
    with pytest.raises(ValueError, match="unsupported version 99"):
        view.vector("quantized")