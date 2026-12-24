"""Focused contract tests for backup/restore and sidecar version migration (T50, S6).

Spec: ``odd/tasks/memory-os.md`` S6 -- backup/restore and sidecar schema version
migration: explicit version, loud on unknown version, never a silent empty loss.

The audit gap these rules close: a sidecar whose version marker does not match
currently reads as empty (silent loss), and there is no backup/restore at all.
Everything here is explicit and stdlib-only; no module in ``src/`` imports this
one by default.

Rules pinned here, through the public interface only:

* ``create_backup`` packs an explicit list of sidecar paths into a
  deterministic zip with a ``manifest.json`` (bundle_version=1, created_at,
  per-file name/kind/size/sha256/detected version); two backups of identical
  inputs with the same ``created_at`` produce byte-identical zips;
* missing files, duplicate member names and empty lists are refused loudly
  with exact messages; the zip is written atomically (temp + ``os.replace``);
* ``inspect_backup`` is read-only and validates the manifest plus every member
  checksum; a corrupt zip, a missing member or a checksum mismatch raises a
  loud ``BackupError`` with the exact message;
* ``restore_backup`` verifies checksums first, refuses to overwrite existing
  files unless ``overwrite=True`` (loud, names the file), validates every
  member's name and version before writing anything (no partial restore),
  writes atomically per file, and leaves no debris;
* JSON sidecar round-trips are byte-equal and readable by their owning module
  (rerank v2, ledger, episodic, envelope, invalidations, wiki/provenance/links,
  embedding snapshot, long-term); the sqlite sidecar round-trips byte-exact;
* ``detect_sidecar_version`` / ``migrate_sidecar`` cover every registered kind
  from code evidence; unknown versions raise ``UnsupportedSidecarVersionError``
  loudly -- never a silent empty; migrations are pure, deterministic and
  idempotent;
* the module is stdlib-only and inert: no other ``src/`` module imports it.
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

import rhizoma.memory.memory_backup as memory_backup  # noqa: E402
from memory_backup import (  # noqa: E402
    BACKUP_BUNDLE_VERSION,
    BackupError,
    UnsupportedSidecarVersionError,
    create_backup,
    detect_sidecar_version,
    inspect_backup,
    migrate_sidecar,
    read_sqlite_sidecar_version,
    restore_backup,
)

# --- owning-module imports used to seed real sidecar files ------------------

from contradiction import load_invalidations, save_invalidations  # noqa: E402
from rhizoma import (  # noqa: E402
    load_links,
    load_provenance,
    load_wiki,
    save_links,
    save_provenance,
    save_wiki,
)
from memory_envelope import export_envelope, parse_envelope, write_envelope  # noqa: E402
from memory_graph import MemoryGraph  # noqa: E402
from memory_manager import MemoryManager  # noqa: E402
from memory_stack import EpisodicMemoryAdapter, LongTermMemoryAdapter, Observation  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

CREATED_AT = "2026-12-17T00:00:00+00:00"


# --- seeding helpers: real files produced by the owning modules -------------


class FakeClock:
    def __init__(self, start=1_700_000_000.0):
        self.now = start

    def __call__(self):
        return self.now


class SpyPort:
    """A minimal structural adapter that records reads and writes."""

    def __init__(self, name, data=None):
        self._name = name
        self.data = {key: tuple(items) for key, items in (data or {}).items()}

    @property
    def name(self):
        return self._name

    def read(self, key):
        return tuple(self.data.get(key, ()))

    def write(self, items):
        batch = tuple(items)
        for observation in batch:
            self.data[observation.id] = (observation,)
        return len(batch)


class FakeRerankProvider:
    def __init__(self):
        self.calls = 0

    def name(self):
        return "fake"

    def rerank_fingerprint(self):
        return "fake:rerank:v1"

    @staticmethod
    def score(query, document):
        digest = hashlib.sha256(f"{query}|{document}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0x100000000

    def rerank(self, query, documents):
        self.calls += 1
        return [{"index": i, "score": self.score(query, doc)}
                for i, doc in enumerate(documents)]


class FakeEmbedProvider:
    def name(self):
        return "fake-embed"

    def fingerprint(self):
        return "fake-embed:v1"

    def embed(self, texts, role="document"):
        return [[0.1 * (i + 1)] for i in range(len(texts))]


def obs(id_, *, content="c", source="src", title=None):
    return Observation(
        id=id_,
        title=title if title is not None else f"title-{id_}",
        content=content,
        source=source,
    )


def seed_rerank(root: Path, name="rerank.json") -> Path:
    path = root / name
    store = RerankStore(cache_path=str(path))
    store.scores(FakeRerankProvider(), "q", ["alpha", "beta"])
    return path


def seed_ledger(root: Path, name="ledger.json") -> Path:
    path = root / name
    manager = MemoryManager(
        {"short_term": SpyPort("short_term")}, clock=FakeClock(), path=path
    )
    manager.save("short_term", [obs("a"), obs("b", content="second")])
    return path


def seed_episodic(root: Path, name="episodic.json") -> Path:
    path = root / name
    adapter = EpisodicMemoryAdapter(clock=FakeClock(), path=path)
    adapter.write([obs("e1"), obs("e2", content="third")])
    return path


def seed_envelope(root: Path, name="envelope.json") -> Path:
    path = root / name
    doc = export_envelope(
        [{"id": "r1", "title": "t-r1", "content": "c-r1"}],
        [],
        agent="alpha",
        created_at=CREATED_AT,
    )
    write_envelope(path, doc)
    return path


def seed_sqlite(root: Path, name="memory_graph.sqlite3") -> Path:
    path = root / name
    graph = MemoryGraph(path=str(path), env={})
    graph.add("f1", "f2", "mentions")
    graph.close()
    return path


def seed_invalidations(root: Path) -> Path:
    path = root / "invalidations.json"
    save_invalidations(str(path), [{"key": "k", "reason": "r"}])
    return path


def seed_embedding(root: Path, name="embeddings.json") -> Path:
    path = root / name
    store = EmbeddingStore(cache_path=str(path))
    store.vectors(FakeEmbedProvider(), ["a", "b"])
    return path


def seed_journal(root: Path, name="embeddings.json") -> Path:
    path = root / (name + ".journal")
    store = EmbeddingStore(cache_path=str(root / name), journal_from_entries=0)
    # A fresh text: a cache hit would append nothing.
    store.vectors(FakeEmbedProvider(), ["fresh-journal-text"])
    return path


def seed_long_term(root: Path, name="long_term.json") -> Path:
    path = root / name
    adapter = LongTermMemoryAdapter(path=path)
    adapter.write([obs("l1")])
    return path


def seed_text_sidecars(root: Path):
    wiki = root / "wiki.json"
    save_wiki(str(wiki), [{"id": "n1", "content": "note"}])
    provenance = root / "provenance.json"
    save_provenance(str(provenance), [{"id": "p1"}])
    links = root / "links.json"
    save_links(str(links), [{"id": "l1"}])
    return wiki, provenance, links


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


# --- detect_sidecar_version: every registered kind from real files ----------


def test_detect_version_for_rerank_v2(tmp_path):
    path = seed_rerank(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert detect_sidecar_version("rerank", data) == 2


def test_detect_version_for_ledger(tmp_path):
    path = seed_ledger(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert detect_sidecar_version("ledger", data) == 1


def test_detect_version_for_episodic(tmp_path):
    path = seed_episodic(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert detect_sidecar_version("episodic", data) == 1


def test_detect_version_for_invalidations(tmp_path):
    path = seed_invalidations(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert detect_sidecar_version("invalidations", data) == 1


def test_detect_version_for_wiki_provenance_links(tmp_path):
    wiki, provenance, links = seed_text_sidecars(tmp_path)
    assert detect_sidecar_version("wiki", json.loads(wiki.read_text())) == 1
    assert detect_sidecar_version(
        "provenance", json.loads(provenance.read_text())
    ) == 1
    assert detect_sidecar_version("links", json.loads(links.read_text())) == 1


def test_detect_version_for_envelope(tmp_path):
    path = seed_envelope(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert detect_sidecar_version("envelope", data) == 1


def test_detect_version_tolerates_unversioned_and_reads_stamped_kinds(tmp_path):
    """T16: the embedding/long-term/journal kinds are now versioned.

    The original guarantee -- an unversioned sidecar is handled, never refused
    or silently lost -- now reads as "tolerated as v1": a legacy file with no
    marker detects as version 1, and a stamped file reads its version. The
    loud refusal for an *unknown* version is unchanged (pinned elsewhere).
    """
    embedding = seed_embedding(tmp_path)
    stamped = json.loads(embedding.read_text(encoding="utf-8"))
    assert stamped["sidecar_version"] == 1, "a fresh snapshot carries the stamp"
    assert detect_sidecar_version("embedding", stamped) == 1
    legacy = {k: v for k, v in stamped.items() if k != "sidecar_version"}
    assert detect_sidecar_version("embedding", legacy) == 1, (
        "a legacy unversioned snapshot is tolerated as v1"
    )

    long_term = seed_long_term(tmp_path)
    stamped_lt = json.loads(long_term.read_text(encoding="utf-8"))
    assert detect_sidecar_version("long_term", stamped_lt) == 1
    legacy_lt = {k: v for k, v in stamped_lt.items() if k != "sidecar_version"}
    assert detect_sidecar_version("long_term", legacy_lt) == 1

    # The journal: a headerless file (legacy) is tolerated as v1.
    assert detect_sidecar_version("embedding_journal", "anything") == 1


def test_detect_version_reads_the_sqlite_meta_table(tmp_path):
    path = seed_sqlite(tmp_path)
    assert read_sqlite_sidecar_version(path) == 1
    assert read_sqlite_sidecar_version(tmp_path / "missing.sqlite3") is None


def test_detect_version_refuses_an_unknown_kind():
    with pytest.raises(ValueError) as excinfo:
        detect_sidecar_version("nope", {})
    assert "unknown sidecar kind: 'nope'; known kinds:" in str(excinfo.value)


def test_detect_version_refuses_a_missing_version_marker():
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        detect_sidecar_version("rerank", {"entries": {}})
    assert (
        "sidecar kind 'rerank' has no 'version' marker; "
        "this build reads version 2" in str(excinfo.value)
    )


def test_detect_version_refuses_an_unknown_version_loudly():
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        detect_sidecar_version("rerank", {"version": 3, "entries": {}})
    assert (
        "sidecar kind 'rerank' has unsupported version 3; "
        "this build reads version 2" in str(excinfo.value)
    )


def test_detect_version_refuses_a_non_object_top_level():
    with pytest.raises(BackupError) as excinfo:
        detect_sidecar_version("ledger", [1, 2])
    assert (
        "sidecar kind 'ledger' has an unexpected shape: "
        "the top level must be an object, got list" in str(excinfo.value)
    )


# --- migrate_sidecar: purity, idempotence, loud rejection -------------------


def test_migrate_sidecar_is_pure_and_idempotent():
    original = {"version": 2, "entries": {"q": {"scores": {"d": 0.5}, "order": ["d"]}}}
    migrated = migrate_sidecar("rerank", original)
    assert migrated == original
    assert migrated is not original
    # Mutating the result never touches the input.
    migrated["entries"]["q"]["scores"]["d"] = 99.0
    assert original["entries"]["q"]["scores"]["d"] == 0.5
    # Idempotence: migrating an already-migrated document is the same result.
    once = migrate_sidecar("rerank", original)
    twice = migrate_sidecar("rerank", once)
    assert once == twice


def test_migrate_sidecar_accepts_the_explicit_current_target():
    data = {"version": 1, "episodes": []}
    assert migrate_sidecar("episodic", data, target_version=1) == data


def test_migrate_sidecar_refuses_an_unknown_target_version():
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        migrate_sidecar("rerank", {"version": 2, "entries": {}}, target_version=1)
    assert "sidecar kind 'rerank' has no version 1; known versions: 2" in str(
        excinfo.value
    )


def test_migrate_sidecar_refuses_unknown_data_versions():
    with pytest.raises(UnsupportedSidecarVersionError):
        migrate_sidecar("ledger", {"version": 99, "records": {}, "history": {},
                                   "provenance": [], "decisions": []})


def test_the_documented_legacy_rerank_shape_is_refused_loudly_not_migrated():
    """The old whole-batch rerank file has no documented migratable shape.

    ``stores.py`` pins that an older file keyed whole batches and carries no
    per-document identity to migrate; reading it as an empty cache is the only
    honest option there. Here the honest option is a loud refusal, never a
    silent empty: the legacy shape carries no version marker, so migration
    raises instead of guessing.
    """
    legacy = {"some-old-key": [{"index": 0, "score": 0.5}]}
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        migrate_sidecar("rerank", legacy)
    assert "has no 'version' marker" in str(excinfo.value)


def test_migrate_sidecar_is_a_copy_for_unversioned_kinds():
    data = {"abc": [1, 2]}
    migrated = migrate_sidecar("embedding", data)
    assert migrated == data
    assert migrated is not data


# --- create_backup: determinism, refusals, atomicity -------------------------


def test_two_backups_of_identical_inputs_are_byte_identical(tmp_path):
    rerank = seed_rerank(tmp_path)
    ledger = seed_ledger(tmp_path)
    kinds = {str(rerank): "rerank", str(ledger): "ledger"}
    zip_a = tmp_path / "a.zip"
    zip_b = tmp_path / "b.zip"
    manifest_a = create_backup([rerank, ledger], zip_a, created_at=CREATED_AT, kinds=kinds)
    manifest_b = create_backup([rerank, ledger], zip_b, created_at=CREATED_AT, kinds=kinds)
    assert zip_a.read_bytes() == zip_b.read_bytes(), "byte-identical zips"
    assert manifest_a == manifest_b
    entries = {entry.name: entry for entry in manifest_a.entries}
    assert entries[rerank.name].kind == "rerank"
    assert entries[rerank.name].sidecar_version == 2
    assert entries[rerank.name].sha256 == sha256_file(rerank)
    assert entries[rerank.name].size == rerank.stat().st_size
    assert entries[ledger.name].sidecar_version == 1


def test_created_at_changes_the_manifest_and_nothing_else(tmp_path):
    rerank = seed_rerank(tmp_path)
    manifest_a = create_backup([rerank], tmp_path / "a.zip", created_at=CREATED_AT)
    manifest_b = create_backup([rerank], tmp_path / "b.zip", created_at="2027-01-01T00:00:00+00:00")
    assert manifest_a.created_at == CREATED_AT
    assert manifest_b.created_at == "2027-01-01T00:00:00+00:00"
    assert manifest_a.entries == manifest_b.entries


def test_created_at_must_be_a_non_empty_string(tmp_path):
    rerank = seed_rerank(tmp_path)
    with pytest.raises(BackupError) as excinfo:
        create_backup([rerank], tmp_path / "a.zip", created_at="")
    assert str(excinfo.value) == "created_at must be a non-empty string"


def test_backup_refuses_a_missing_file_loudly(tmp_path):
    rerank = seed_rerank(tmp_path)
    missing = tmp_path / "gone.json"
    with pytest.raises(BackupError) as excinfo:
        create_backup([rerank, missing], tmp_path / "a.zip", created_at=CREATED_AT)
    assert str(excinfo.value) == f"backup source missing: {missing}"


def test_backup_refuses_an_empty_source_list(tmp_path):
    with pytest.raises(BackupError) as excinfo:
        create_backup([], tmp_path / "a.zip", created_at=CREATED_AT)
    assert str(excinfo.value) == "backup source list is empty"


def test_backup_refuses_duplicate_member_names(tmp_path):
    rerank = seed_rerank(tmp_path)
    with pytest.raises(BackupError) as excinfo:
        create_backup([rerank, rerank], tmp_path / "a.zip", created_at=CREATED_AT)
    assert str(excinfo.value) == f"duplicate backup member name: {rerank.name}"


def test_backup_refuses_an_unknown_kind(tmp_path):
    rerank = seed_rerank(tmp_path)
    with pytest.raises(ValueError) as excinfo:
        create_backup(
            [rerank], tmp_path / "a.zip", created_at=CREATED_AT,
            kinds={str(rerank): "nope"},
        )
    assert "unknown sidecar kind: 'nope'; known kinds:" in str(excinfo.value)


def test_backup_infers_kinds_from_known_filenames(tmp_path):
    rerank = seed_rerank(tmp_path)
    sqlite_path = seed_sqlite(tmp_path)
    invalidations = seed_invalidations(tmp_path)
    opaque = tmp_path / "notes.txt"
    opaque.write_text("hello", encoding="utf-8")
    manifest = create_backup(
        [rerank, sqlite_path, invalidations, opaque],
        tmp_path / "a.zip",
        created_at=CREATED_AT,
    )
    kinds = {entry.name: entry.kind for entry in manifest.entries}
    assert kinds["rerank.json"] == "rerank"
    assert kinds["memory_graph.sqlite3"] == "memory_graph"
    assert kinds["invalidations.json"] == "invalidations"
    assert kinds["notes.txt"] == "file"
    versions = {entry.name: entry.sidecar_version for entry in manifest.entries}
    assert versions["rerank.json"] == 2
    assert versions["memory_graph.sqlite3"] == 1
    assert versions["invalidations.json"] == 1
    assert versions["notes.txt"] is None


def test_backup_leaves_no_temp_debris(tmp_path):
    rerank = seed_rerank(tmp_path)
    create_backup([rerank], tmp_path / "a.zip", created_at=CREATED_AT)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["a.zip", "rerank.json"], names


# --- inspect_backup: read-only validation, loud errors -----------------------


def test_inspect_returns_the_manifest_and_validates_checksums(tmp_path):
    rerank = seed_rerank(tmp_path)
    ledger = seed_ledger(tmp_path)
    create_backup(
        [rerank, ledger], tmp_path / "a.zip", created_at=CREATED_AT,
        kinds={str(rerank): "rerank", str(ledger): "ledger"},
    )
    manifest = inspect_backup(tmp_path / "a.zip")
    assert manifest.bundle_version == BACKUP_BUNDLE_VERSION
    assert manifest.created_at == CREATED_AT
    assert [entry.name for entry in manifest.entries] == ["ledger.json", "rerank.json"]
    by_name = {entry.name: entry for entry in manifest.entries}
    assert by_name["rerank.json"].sidecar_version == 2
    assert by_name["rerank.json"].sha256 == sha256_file(rerank)


def test_inspect_refuses_a_missing_bundle(tmp_path):
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "gone.zip")
    assert str(excinfo.value) == f"backup bundle not found: {tmp_path / 'gone.zip'}"


def test_inspect_refuses_a_non_zip(tmp_path):
    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"not a zip at all")
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(junk)
    assert str(excinfo.value).startswith(f"backup bundle is not a valid zip: {junk}:")


def _write_zip(path: Path, members: dict, manifest: dict | None = None):
    """Hand-build a zip for the corruption and traversal tests."""
    with zipfile.ZipFile(path, "w") as zf:
        if manifest is not None:
            zf.writestr("manifest.json", json.dumps(manifest))
        for name, data in members.items():
            zf.writestr(name, data)


def _manifest_for(entries: list, created_at: str = CREATED_AT) -> dict:
    return {"bundle_version": BACKUP_BUNDLE_VERSION, "created_at": created_at,
            "entries": entries}


def test_inspect_refuses_a_bundle_without_a_manifest(tmp_path):
    _write_zip(tmp_path / "a.zip", {"rerank.json": b"{}"})
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "a.zip")
    assert str(excinfo.value) == "backup bundle has no manifest.json"


def test_inspect_refuses_a_corrupt_manifest(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as zf:
        zf.writestr("manifest.json", "{not json")
        zf.writestr("x.json", b"{}")
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "a.zip")
    assert str(excinfo.value).startswith("backup bundle manifest is not valid JSON:")


def test_inspect_refuses_an_unknown_bundle_version(tmp_path):
    manifest = _manifest_for([])
    manifest["bundle_version"] = 2
    _write_zip(tmp_path / "a.zip", {}, manifest)
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "a.zip")
    assert (
        "backup bundle manifest has unsupported bundle_version 2; "
        "this build reads version 1" in str(excinfo.value)
    )


def test_inspect_refuses_a_manifest_with_a_missing_member(tmp_path):
    manifest = _manifest_for([
        {"name": "rerank.json", "kind": "rerank", "size": 2,
         "sha256": sha256_bytes(b"{}"), "sidecar_version": 2},
    ])
    _write_zip(tmp_path / "a.zip", {"other.json": b"{}"}, manifest)
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "a.zip")
    assert str(excinfo.value) == "backup member missing from bundle: rerank.json"


def test_inspect_refuses_a_checksum_mismatch(tmp_path):
    body = b'{"version": 2, "entries": {}}'
    manifest = _manifest_for([
        {"name": "rerank.json", "kind": "rerank", "size": len(body),
         "sha256": sha256_bytes(b"different bytes entirely"), "sidecar_version": 2},
    ])
    _write_zip(tmp_path / "a.zip", {"rerank.json": body}, manifest)
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "a.zip")
    assert str(excinfo.value) == (
        f"backup member checksum mismatch: rerank.json: "
        f"expected {sha256_bytes(b'different bytes entirely')}, got {sha256_bytes(body)}"
    )


def test_inspect_refuses_a_size_mismatch(tmp_path):
    body = b'{"version": 2, "entries": {}}'
    manifest = _manifest_for([
        {"name": "rerank.json", "kind": "rerank", "size": 999,
         "sha256": sha256_bytes(body), "sidecar_version": 2},
    ])
    _write_zip(tmp_path / "a.zip", {"rerank.json": body}, manifest)
    with pytest.raises(BackupError) as excinfo:
        inspect_backup(tmp_path / "a.zip")
    assert str(excinfo.value) == (
        "backup member size mismatch: rerank.json: manifest says 999, "
        f"zip holds {len(body)}"
    )


# --- restore_backup: round-trips, refusals, atomicity ------------------------


def test_restore_round_trips_every_json_sidecar_byte_equal(tmp_path):
    root = tmp_path / "seed"
    root.mkdir()
    rerank = seed_rerank(root)
    ledger = seed_ledger(root)
    episodic = seed_episodic(root)
    envelope = seed_envelope(root)
    invalidations = seed_invalidations(root)
    wiki, provenance, links = seed_text_sidecars(root)
    embedding = seed_embedding(root)
    journal = seed_journal(root)
    long_term = seed_long_term(root)
    sources = [
        rerank, ledger, episodic, envelope, invalidations,
        wiki, provenance, links, embedding, journal, long_term,
    ]
    kinds = {
        str(rerank): "rerank",
        str(ledger): "ledger",
        str(episodic): "episodic",
        str(envelope): "envelope",
        str(invalidations): "invalidations",
        str(wiki): "wiki",
        str(provenance): "provenance",
        str(links): "links",
        str(embedding): "embedding",
        str(journal): "embedding_journal",
        str(long_term): "long_term",
    }
    bundle = tmp_path / "bundle.zip"
    create_backup(sources, bundle, created_at=CREATED_AT, kinds=kinds)
    manifest = inspect_backup(bundle)
    assert manifest.bundle_version == BACKUP_BUNDLE_VERSION

    target = tmp_path / "restored"
    report = restore_backup(bundle, target)
    assert report.restored == len(sources)
    for entry in manifest.entries:
        restored_path = target / entry.name
        assert sha256_file(restored_path) == entry.sha256, entry.name
    # No debris: exactly the member files, nothing else.
    written = sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file())
    assert written == sorted(entry.name for entry in manifest.entries)

    # The owning modules read the restored files back.
    rerank_store = RerankStore(cache_path=str(target / "rerank.json"))
    assert rerank_store.stats()["size"] == 1
    provider = FakeRerankProvider()
    answer = rerank_store.scores(provider, "q", ["alpha", "beta"])
    assert provider.calls == 0, "the restored rerank cache serves every document"
    assert [item["score"] for item in answer] == [
        FakeRerankProvider.score("q", "alpha"),
        FakeRerankProvider.score("q", "beta"),
    ]

    manager = MemoryManager(
        {"short_term": SpyPort("short_term")}, clock=FakeClock(),
        path=target / "ledger.json",
    )
    (a,) = manager.read("short_term", "a")
    (b,) = manager.read("short_term", "b")
    assert a.content == "c" and b.content == "second"

    episodes = EpisodicMemoryAdapter(clock=FakeClock(), path=target / "episodic.json")
    assert [row.id for row in episodes.read("src")] == ["e2", "e1"]

    restored_envelope = parse_envelope(
        json.loads((target / "envelope.json").read_text(encoding="utf-8"))
    )
    assert restored_envelope.agent == "alpha"
    assert [record["id"] for record in restored_envelope.records] == ["r1"]

    assert load_invalidations(str(target / "invalidations.json")) == [
        {"key": "k", "reason": "r"}
    ]
    assert load_wiki(str(target / "wiki.json")) == [{"id": "n1", "content": "note"}]
    assert load_provenance(str(target / "provenance.json")) == [{"id": "p1"}]
    assert load_links(str(target / "links.json")) == [{"id": "l1"}]

    warm = EmbeddingStore(cache_path=str(target / "embeddings.json"))
    assert warm.vectors(FakeEmbedProvider(), ["a", "b"]) == [[0.1], [0.2]]

    long_term_restored = LongTermMemoryAdapter(path=target / "long_term.json")
    assert (long_term_restored.read("l1")[0].id) == "l1"


def test_restore_round_trips_the_sqlite_sidecar_byte_exact(tmp_path):
    root = tmp_path / "seed"
    root.mkdir()
    sqlite_path = seed_sqlite(root)
    bundle = tmp_path / "bundle.zip"
    create_backup([sqlite_path], bundle, created_at=CREATED_AT)
    target = tmp_path / "restored"
    restore_backup(bundle, target)
    restored = target / "memory_graph.sqlite3"
    assert sha256_file(restored) == sha256_file(sqlite_path)
    graph = MemoryGraph(path=str(restored), read_only=True, env={})
    assert graph.count() == 1
    graph.close()


def test_restore_refuses_to_overwrite_without_the_flag(tmp_path):
    rerank = seed_rerank(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup([rerank], bundle, created_at=CREATED_AT)
    target = tmp_path / "restored"
    restore_backup(bundle, target)
    before = sha256_file(target / "rerank.json")
    with pytest.raises(BackupError) as excinfo:
        restore_backup(bundle, target)
    assert str(excinfo.value) == (
        f"restore target exists: {target / 'rerank.json'}; "
        "pass overwrite=True to replace it"
    )
    # Nothing changed and nothing new appeared.
    assert sha256_file(target / "rerank.json") == before
    assert sorted(p.name for p in target.iterdir()) == ["rerank.json"]


def test_restore_with_overwrite_replaces_and_stays_byte_equal(tmp_path):
    rerank = seed_rerank(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup([rerank], bundle, created_at=CREATED_AT)
    target = tmp_path / "restored"
    restore_backup(bundle, target)
    (target / "rerank.json").write_text("stale", encoding="utf-8")
    report = restore_backup(bundle, target, overwrite=True)
    assert report.restored == 1
    assert sha256_file(target / "rerank.json") == sha256_file(rerank)


def test_restore_refuses_a_traversal_member_before_writing_anything(tmp_path):
    rerank = seed_rerank(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup([rerank], bundle, created_at=CREATED_AT)
    # Rebuild the bundle with the member renamed to a traversal path.
    with zipfile.ZipFile(bundle) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    manifest = json.loads(members.pop("manifest.json"))
    members["../evil.json"] = members.pop("rerank.json")
    manifest["entries"] = [
        {"name": "../evil.json", "kind": "file", "size": entry["size"],
         "sha256": entry["sha256"], "sidecar_version": None}
        for entry in manifest["entries"]
    ]
    _write_zip(bundle, members, manifest)
    target = tmp_path / "restored"
    with pytest.raises(BackupError) as excinfo:
        restore_backup(bundle, target)
    assert str(excinfo.value) == "backup member has unsafe path: ../evil.json"
    assert not target.exists() or list(target.iterdir()) == []


def test_restore_refuses_an_unknown_version_loudly_and_writes_nothing(tmp_path):
    rerank = seed_rerank(tmp_path)
    ledger = seed_ledger(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup(
        [rerank, ledger], bundle, created_at=CREATED_AT,
        kinds={str(rerank): "rerank", str(ledger): "ledger"},
    )
    # Rebuild with the rerank member's version rewritten to 99.
    with zipfile.ZipFile(bundle) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    tampered = json.loads(members["rerank.json"])
    tampered["version"] = 99
    members["rerank.json"] = json.dumps(tampered).encode("utf-8")
    manifest = json.loads(members.pop("manifest.json"))
    for entry in manifest["entries"]:
        if entry["name"] == "rerank.json":
            entry["sidecar_version"] = 99
            entry["sha256"] = sha256_bytes(members["rerank.json"])
            entry["size"] = len(members["rerank.json"])
    _write_zip(bundle, members, manifest)
    # Inspect stays honest about what the bundle holds; restore is the gate.
    inspected = inspect_backup(bundle)
    by_name = {entry.name: entry for entry in inspected.entries}
    assert by_name["rerank.json"].sidecar_version == 99
    target = tmp_path / "restored"
    with pytest.raises(UnsupportedSidecarVersionError) as excinfo:
        restore_backup(bundle, target)
    assert "sidecar kind 'rerank' has unsupported version 99" in str(excinfo.value)
    # No partial restore: not even the valid ledger was written.
    assert not target.exists() or list(target.iterdir()) == []


def test_restore_with_migrate_false_writes_verbatim_without_version_checks(tmp_path):
    rerank = seed_rerank(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup([rerank], bundle, created_at=CREATED_AT)
    with zipfile.ZipFile(bundle) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    tampered = json.loads(members["rerank.json"])
    tampered["version"] = 99
    members["rerank.json"] = json.dumps(tampered).encode("utf-8")
    manifest = json.loads(members.pop("manifest.json"))
    for entry in manifest["entries"]:
        if entry["name"] == "rerank.json":
            entry["sidecar_version"] = 99
            entry["sha256"] = sha256_bytes(members["rerank.json"])
            entry["size"] = len(members["rerank.json"])
    _write_zip(bundle, members, manifest)
    target = tmp_path / "restored"
    report = restore_backup(bundle, target, migrate=False)
    assert report.restored == 1
    assert sha256_file(target / "rerank.json") == sha256_bytes(members["rerank.json"])


def test_restore_report_carries_per_file_details(tmp_path):
    rerank = seed_rerank(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup([rerank], bundle, created_at=CREATED_AT)
    report = restore_backup(bundle, tmp_path / "restored")
    (restored,) = report.files
    assert restored.name == "rerank.json"
    assert restored.kind == "rerank"
    assert restored.version == 2
    assert restored.migrated_from is None


def test_restore_refuses_a_corrupt_manifest_member_json(tmp_path):
    rerank = seed_rerank(tmp_path)
    bundle = tmp_path / "bundle.zip"
    create_backup([rerank], bundle, created_at=CREATED_AT)
    with zipfile.ZipFile(bundle) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    members["rerank.json"] = b"{not json"
    manifest = json.loads(members.pop("manifest.json"))
    for entry in manifest["entries"]:
        entry["sha256"] = sha256_bytes(members["rerank.json"])
        entry["size"] = len(members["rerank.json"])
    _write_zip(bundle, members, manifest)
    target = tmp_path / "restored"
    with pytest.raises(BackupError) as excinfo:
        restore_backup(bundle, target)
    assert str(excinfo.value).startswith("backup member is not valid JSON: rerank.json:")
    assert not target.exists() or list(target.iterdir()) == []


# --- the measured scenario (numbers reported in the handoff) -----------------


def test_measured_scenario_backup_inspect_restore(tmp_path):
    """Seed 4 sidecars, back up, inspect, restore: N/N exact, 0 debris,
    repeat refused, overwrite succeeds."""
    root = tmp_path / "seed"
    root.mkdir()
    ledger = seed_ledger(root)
    episodic = seed_episodic(root)
    rerank = seed_rerank(root)
    sqlite_path = seed_sqlite(root)
    sources = [ledger, episodic, rerank, sqlite_path]
    kinds = {str(ledger): "ledger", str(episodic): "episodic",
             str(rerank): "rerank", str(sqlite_path): "memory_graph"}

    bundle = tmp_path / "bundle.zip"
    create_backup(sources, bundle, created_at=CREATED_AT, kinds=kinds)

    manifest = inspect_backup(bundle)
    assert manifest.bundle_version == BACKUP_BUNDLE_VERSION
    assert len(manifest.entries) == 4

    target = tmp_path / "restored"
    report = restore_backup(bundle, target)
    assert report.restored == 4
    exact = sum(
        1 for entry in manifest.entries
        if sha256_file(target / entry.name) == entry.sha256
    )
    assert exact == 4, "4/4 restored checksum-exact"
    debris = [p for p in target.rglob("*")
              if p.is_file() and (p.name.startswith(".") or p.name.endswith(".tmp"))]
    assert debris == [], "0 debris"

    # Repeated restore without the flag is refused, naming the first file.
    with pytest.raises(BackupError) as excinfo:
        restore_backup(bundle, target)
    assert "restore target exists:" in str(excinfo.value)
    assert "pass overwrite=True to replace it" in str(excinfo.value)

    report = restore_backup(bundle, target, overwrite=True)
    assert report.restored == 4
    for entry in manifest.entries:
        assert sha256_file(target / entry.name) == entry.sha256


# --- the S3 investigation pin: why LocalStore keeps its own restore ----------


def test_a_local_store_file_carries_no_version_the_bundle_can_record(tmp_path):
    """Investigation evidence for S3 (odd/tasks/audit-backlog-impl.md).

    A LocalStore file is a sqlite database whose version lives in ``PRAGMA
    user_version``, not in the ``memory_graph_meta`` table the bundle manifest
    reads; the kind registry has no LocalStore kind and ``restore_backup``
    version-gates only JSON kinds. So the standalone LocalStore path keeps its
    own ``LocalStore.backup``/``LocalStore.restore`` pair instead of delegating
    to this module: a bundle cannot carry or gate the LocalStore version.
    """
    from local_store import LocalStore  # local import: seeded via the owner

    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path)
    store.write([obs("alpha", content="standalone local store")])
    # The manifest-level reader cannot see LocalStore's version: no meta table.
    assert read_sqlite_sidecar_version(store_path) is None
    bundle = tmp_path / "bundle.zip"
    manifest = create_backup([store_path], bundle, created_at=CREATED_AT)
    (entry,) = manifest.entries
    # Inferred as the memory_graph sqlite kind (sqlite magic), version None:
    # the bundle records no LocalStore version, and restore would write the
    # file byte-verbatim with no version gate.
    assert entry.kind == "memory_graph"
    assert entry.sidecar_version is None


# --- hygiene: stdlib-only and inert ------------------------------------------


def test_memory_backup_is_stdlib_only():
    import ast
    source = Path(SRC, "rhizoma", "memory", "memory_backup.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    non_stdlib = sorted(
        name for name in imported
        if name not in sys.stdlib_module_names and name != "__future__"
    )
    assert non_stdlib == [], f"non-stdlib imports: {non_stdlib}"


def test_no_other_src_module_imports_memory_backup():
    """The module is never default-wired: nothing on the retrieval path imports it.

    rhizoma_cli.py is exempt: it is the explicit product CLI wrapper
    (odd/tasks/rhizoma-rebrand.md T1), not the retrieval path -- it imports this
    module only when an operator runs `rhiz backup/restore`, so the default
    wiring stays inert.

    gaia.py is exempt: it is the explicit opt-in G1 engine (odd/tasks/gaia.md),
    never on a default retrieval path, and its only use of this module is a
    lazy function-level fallback bundle for stores with no native backup -- the
    import never runs on the default wiring.
    """
    offenders = []
    for name in sorted(os.listdir(SRC)):
        if not name.endswith(".py") or name in (
            "memory_backup.py", "rhizoma_cli.py", "gaia.py",
        ):
            continue
        text = Path(SRC, name).read_text(encoding="utf-8")
        if "memory_backup" in text:
            offenders.append(name)
    assert offenders == [], f"src modules referencing memory_backup: {offenders}"
