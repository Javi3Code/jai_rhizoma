"""T16: additive sidecar version stamps (consolidation-guarantees wave 3).

Spec: ``odd/tasks/consolidation-guarantees.md`` T16 -- the embedding, long-term
and embedding-journal sidecars were unversioned, so a future format change had
no gate. Every sidecar write now stamps an additive top-level
``sidecar_version: 1`` key (the journal stamps it as a header first line);
readers tolerate an unversioned sidecar by treating it as v1, so existing
stores keep working with byte-identical reads; an unknown/future version is
still refused loudly by the existing ``migrate_sidecar`` gate, which is not
weakened. The backup registry documents the three kinds as version 1.

Rules pinned here, through the public interface only:

(a) a fresh write stamps version 1 -- the embedding snapshot, the embedding
    journal (header first line) and the long-term sidecar each carry
    ``sidecar_version: 1`` after a write;
(b) an unversioned (legacy) sidecar still reads: the owning modules serve the
    stored data exactly as before, and the backup gate tolerates it as v1;
(c) a sidecar stamped with a future version (999) is refused loudly by
    ``detect_sidecar_version`` / ``migrate_sidecar`` / ``restore_backup``, and
    a refused restore leaves no partial debris;
(d) a backup/restore round-trip preserves the stamp byte-for-byte.

The wire format is asserted with literals (``"sidecar_version"``, ``1``), not
by importing the writer constants: the contract is the bytes on disk, not the
Python names that produce them.
"""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from memory_backup import (  # noqa: E402
    UnsupportedSidecarVersionError,
    create_backup,
    detect_sidecar_version,
    inspect_backup,
    migrate_sidecar,
    restore_backup,
)
from memory_stack import LongTermMemoryAdapter, Observation  # noqa: E402
from stores import EMBED_CACHE_JOURNAL_SUFFIX, EmbeddingStore  # noqa: E402

import rhizoma.memory.cache_maintenance as cache_maintenance  # noqa: E402

CREATED_AT = "2026-12-23T00:00:00+00:00"
STAMP_KEY = "sidecar_version"
STAMP_VERSION = 1
FUTURE_VERSION = 999


class FakeEmbedProvider:
    """Deterministic local double: one vector per text, no network at all."""

    def __init__(self):
        self.embed_calls = 0

    def name(self):
        return "fake-embed"

    def fingerprint(self):
        return "fake-embed:v1"

    def embed(self, texts, role="document"):
        self.embed_calls += 1
        return [[0.1 * (i + 1)] for i in range(len(texts))]


def _key(text):
    """The content-hash key the store computes for *text* under this provider."""
    return hashlib.sha256(f"fake-embed:v1:{text}".encode("utf-8")).hexdigest()


def _obs(id_):
    return Observation(
        id=id_, title=f"title-{id_}", content=f"content-{id_}", source="src"
    )


def _legacy_row(id_):
    """A valid long-term row in the shape ``_row_to_observation`` accepts."""
    return {"id": id_, "title": f"title-{id_}", "content": f"content-{id_}",
            "source": "src"}


def _rewrite_member(zip_path, member_name, new_bytes, new_version):
    """Rebuild a bundle with one member's bytes and manifest version replaced.

    Mirrors the tamper pattern the existing backup suite uses: the member bytes
    and the manifest's size/sha256/version are kept consistent so ``inspect``
    stays honest and ``restore`` is the gate that refuses.
    """
    with zipfile.ZipFile(zip_path) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    members[member_name] = new_bytes
    manifest = json.loads(members.pop("manifest.json"))
    for entry in manifest["entries"]:
        if entry["name"] == member_name:
            entry["sidecar_version"] = new_version
            entry["sha256"] = hashlib.sha256(new_bytes).hexdigest()
            entry["size"] = len(new_bytes)
    members["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


# --- (a) a fresh write stamps version 1 -------------------------------------


def test_a_fresh_embedding_snapshot_is_stamped_version_1(tmp_path):
    path = tmp_path / "embeddings.json"
    store = EmbeddingStore(str(path))
    served = store.vectors(FakeEmbedProvider(), ["alpha"])

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[STAMP_KEY] == STAMP_VERSION, (
        "a fresh snapshot carries the version stamp"
    )
    assert data[_key("alpha")] == served[0], (
        "the stamp sits beside the vectors, not instead of them"
    )


def test_a_fresh_journal_is_stamped_with_a_header_first_line(tmp_path):
    store = EmbeddingStore(
        str(tmp_path / "embeddings.json"), journal_from_entries=0
    )
    store.vectors(FakeEmbedProvider(), ["alpha"])

    journal = tmp_path / ("embeddings.json" + EMBED_CACHE_JOURNAL_SUFFIX)
    first_line = journal.read_text(encoding="utf-8").splitlines()[0]
    assert json.loads(first_line) == {STAMP_KEY: STAMP_VERSION}, (
        "a freshly created journal carries the stamp as its header first line"
    )


def test_a_fresh_long_term_sidecar_is_stamped_version_1(tmp_path):
    path = tmp_path / "long_term.json"
    adapter = LongTermMemoryAdapter(path=path)
    adapter.write([_obs("l1")])

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[STAMP_KEY] == STAMP_VERSION, (
        "a fresh long-term sidecar carries the version stamp"
    )
    assert data["l1"]["id"] == "l1", "the stamp sits beside the rows"


# --- (b) an unversioned sidecar still reads (backward compatibility) ---------


def test_an_unversioned_embedding_snapshot_still_reads(tmp_path):
    """Legacy flat {hash: vector} bytes (no stamp) are served, not re-embedded."""
    path = tmp_path / "embeddings.json"
    legacy = {_key("alpha"): [0.5], _key("beta"): [0.6]}
    path.write_text(json.dumps(legacy, indent=2), encoding="utf-8")

    store = EmbeddingStore(str(path))
    provider = FakeEmbedProvider()
    assert store.vectors(provider, ["alpha", "beta"]) == [[0.5], [0.6]]
    assert provider.embed_calls == 0, "the legacy cache is served, not re-embedded"


def test_an_unversioned_long_term_sidecar_still_reads(tmp_path):
    path = tmp_path / "long_term.json"
    legacy = {"l1": _legacy_row("l1")}
    path.write_text(json.dumps(legacy), encoding="utf-8")

    adapter = LongTermMemoryAdapter(path=path)
    (obs,) = adapter.read("l1")
    assert obs.id == "l1" and obs.content == "content-l1"


def test_an_unversioned_journal_still_replays(tmp_path):
    cache = tmp_path / "embeddings.json"
    journal = tmp_path / ("embeddings.json" + EMBED_CACHE_JOURNAL_SUFFIX)
    journal.write_text(
        json.dumps({"k": _key("alpha"), "v": [0.7]}) + "\n", encoding="utf-8"
    )

    store = EmbeddingStore(str(cache))
    provider = FakeEmbedProvider()
    assert store.vectors(provider, ["alpha"]) == [[0.7]]
    assert provider.embed_calls == 0, "the headerless legacy journal replays"


def test_the_backup_gate_tolerates_an_unversioned_sidecar_as_v1():
    """A missing marker on a tolerated kind reads as v1, never a refusal."""
    legacy_embedding = {_key("alpha"): [0.5]}
    assert detect_sidecar_version("embedding", legacy_embedding) == STAMP_VERSION

    legacy_long_term = {"l1": _legacy_row("l1")}
    assert detect_sidecar_version("long_term", legacy_long_term) == STAMP_VERSION

    legacy_journal = json.dumps({"k": "alpha", "v": [0.7]}) + "\n"
    assert detect_sidecar_version("embedding_journal", legacy_journal) == STAMP_VERSION

    # Migration of a tolerated-unversioned document is a pure copy.
    migrated = migrate_sidecar("embedding", legacy_embedding)
    assert migrated == legacy_embedding
    assert migrated is not legacy_embedding


# --- (c) a future version is refused loudly by the existing gate -------------


def test_a_future_versioned_embedding_snapshot_is_refused_loudly():
    future = {STAMP_KEY: FUTURE_VERSION, _key("alpha"): [0.5]}
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        detect_sidecar_version("embedding", future)
    assert "unsupported version 999" in str(excinfo.value)
    with pytest.raises(UnsupportedSidecarVersionError):
        migrate_sidecar("embedding", future)


def test_a_future_versioned_long_term_sidecar_is_refused_loudly():
    future = {STAMP_KEY: FUTURE_VERSION, "l1": _legacy_row("l1")}
    with pytest.raises(UnsupportedSidecarVersionError):
        detect_sidecar_version("long_term", future)
    with pytest.raises(UnsupportedSidecarVersionError):
        migrate_sidecar("long_term", future)


def test_a_future_versioned_journal_is_refused_loudly():
    future = (
        json.dumps({STAMP_KEY: FUTURE_VERSION}) + "\n"
        + json.dumps({"k": "alpha", "v": [1.0]}) + "\n"
    )
    with pytest.raises(UnsupportedSidecarVersionError):
        detect_sidecar_version("embedding_journal", future)
    with pytest.raises(UnsupportedSidecarVersionError):
        migrate_sidecar("embedding_journal", future)


def test_restore_refuses_a_future_versioned_sidecar_and_writes_nothing(tmp_path):
    path = tmp_path / "embeddings.json"
    store = EmbeddingStore(str(path))
    store.vectors(FakeEmbedProvider(), ["alpha"])
    bundle = tmp_path / "bundle.zip"
    create_backup(
        [path], bundle, created_at=CREATED_AT, kinds={str(path): "embedding"}
    )

    future = json.dumps({STAMP_KEY: FUTURE_VERSION, _key("alpha"): [0.5]}).encode(
        "utf-8"
    )
    _rewrite_member(bundle, "embeddings.json", future, FUTURE_VERSION)

    target = tmp_path / "restored"
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        restore_backup(bundle, target)
    assert "unsupported version 999" in str(excinfo.value)
    assert not target.exists() or list(target.iterdir()) == [], (
        "a refused restore leaves no partial debris"
    )


# --- (d) a backup/restore round-trip preserves the stamp ---------------------


def test_backup_restore_round_trip_preserves_the_stamp(tmp_path):
    root = tmp_path / "seed"
    root.mkdir()

    embedding = root / "embeddings.json"
    EmbeddingStore(str(embedding)).vectors(FakeEmbedProvider(), ["alpha"])

    long_term = root / "long_term.json"
    LongTermMemoryAdapter(path=long_term).write([_obs("l1")])

    journal_cache = root / "journal-cache.json"
    EmbeddingStore(str(journal_cache), journal_from_entries=0).vectors(
        FakeEmbedProvider(), ["alpha"]
    )
    journal = root / ("journal-cache.json" + EMBED_CACHE_JOURNAL_SUFFIX)

    bundle = tmp_path / "bundle.zip"
    create_backup(
        [embedding, journal, long_term],
        bundle,
        created_at=CREATED_AT,
        kinds={
            str(embedding): "embedding",
            str(journal): "embedding_journal",
            str(long_term): "long_term",
        },
    )

    manifest = inspect_backup(bundle)
    by_name = {entry.name: entry for entry in manifest.entries}
    assert by_name["embeddings.json"].sidecar_version == STAMP_VERSION
    assert by_name["long_term.json"].sidecar_version == STAMP_VERSION
    assert by_name["journal-cache.json.journal"].sidecar_version == STAMP_VERSION

    target = tmp_path / "restored"
    report = restore_backup(bundle, target)
    assert report.restored == 3

    # Byte-for-byte: the stamp survives the round-trip untouched.
    for src in (embedding, journal, long_term):
        assert (target / src.name).read_bytes() == src.read_bytes(), src.name

    # The restored files still carry the stamp and are readable by their owners.
    warm = EmbeddingStore(str(target / "embeddings.json"))
    assert warm.vectors(FakeEmbedProvider(), ["alpha"]) == [[0.1]]
    restored_lt = LongTermMemoryAdapter(path=target / "long_term.json")
    assert restored_lt.read("l1")[0].id == "l1"


# --- PRESERVE: the existing gate is not weakened -----------------------------


def test_the_existing_gate_still_refuses_a_missing_marker_for_non_tolerant_kinds():
    """Tolerance is per-kind: rerank (not tolerant) still refuses a missing marker."""
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        detect_sidecar_version("rerank", {"entries": {}})
    assert "has no 'version' marker" in str(excinfo.value)


def test_an_unversioned_sidecar_restores_byte_identically(tmp_path):
    """Legacy bytes round-trip byte-for-byte: existing data is never rewritten."""
    path = tmp_path / "embeddings.json"
    legacy = {_key("alpha"): [0.5]}
    path.write_text(json.dumps(legacy, indent=2), encoding="utf-8")

    bundle = tmp_path / "bundle.zip"
    create_backup(
        [path], bundle, created_at=CREATED_AT, kinds={str(path): "embedding"}
    )
    manifest = inspect_backup(bundle)
    (entry,) = manifest.entries
    assert entry.sidecar_version is None, (
        "the manifest records the bytes verbatim: a legacy file carries no marker"
    )

    target = tmp_path / "restored"
    restore_backup(bundle, target)
    assert (target / "embeddings.json").read_bytes() == path.read_bytes(), (
        "an unversioned store restores byte-identically"
    )


def test_maintenance_counts_exclude_the_stamp_in_the_journal_regime(tmp_path):
    """T16: stamp/header are metadata in every count; folded snapshot keeps the stamp."""
    path = tmp_path / "cache.json"
    store = EmbeddingStore(str(path), journal_from_entries=1)
    store.vectors(FakeEmbedProvider(), ["alpha", "beta"])  # flat regime: snapshot
    store.vectors(FakeEmbedProvider(), ["gamma"])          # past threshold: journal
    stats = cache_maintenance.cache_stats(path)
    assert stats.snapshot_entries == 2 and stats.journal_lines == 1
    report = cache_maintenance.verify_cache(path)
    assert report.snapshot_entries == 2 and report.entries == 3
    assert report.invalid_vectors == () and report.valid
    comp = cache_maintenance.compact_cache(path)
    assert comp.snapshot_entries_before == 2 and comp.entries_after == 3
    folded = json.loads(path.read_text(encoding="utf-8"))
    assert folded["sidecar_version"] == 1 and _key("gamma") in folded

def test_reset_cache_count_excludes_the_stamp(tmp_path):
    path = tmp_path / "cache.json"
    EmbeddingStore(str(path)).vectors(FakeEmbedProvider(), ["alpha", "beta"])
    assert cache_maintenance.reset_cache(path).entries_removed == 2

def test_legacy_bundle_restores_as_version_1_byte_identically(tmp_path):
    path = tmp_path / "embeddings.json"
    legacy = {_key("alpha"): [0.5]}
    path.write_text(json.dumps(legacy, indent=2), encoding="utf-8")
    bundle = tmp_path / "bundle.zip"
    create_backup([path], bundle, created_at=CREATED_AT, kinds={str(path): "embedding"})
    report = restore_backup(bundle, tmp_path / "out")
    assert report.files[0].version == 1
    assert (tmp_path / "out" / "embeddings.json").read_bytes() == path.read_bytes()