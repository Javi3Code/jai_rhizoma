"""Opt-in, stdlib-only cache maintenance for the derived RNA caches (U3).

The embedding cache is derived RNA: every entry is a vector recomputable from
its text, so the snapshot + journal pair is disposable and maintenance is a
curation act, never a retrieval-path behaviour. These tests pin the four
operations through their public interface:

* ``cache_stats`` reports the on-disk shape as data -- missing, corrupt, or
  wrong-shaped files never raise and never create anything;
* ``verify_cache`` replays snapshot + journal (last-wins, torn lines skipped)
  read-only and reports entries, duplicates, invalid vectors and mismatches;
* ``compact_cache`` folds the journal into a deterministically serialized
  snapshot (sorted keys, 2-space indent, trailing newline) written atomically
  before the journal is removed, is a pinned no-op when the journal has no
  lines, and refuses loudly on a corrupt or versioned snapshot without
  destroying anything;
* ``reset_cache`` purges the RNA, refuses loudly when no file exists, moves
  the cache files to a caller-chosen backup location with sha256 verification
  first when asked (the repository's zip-bundle backup module is pinned inert
  by a blanket src scan, so this module stays clear of it -- see the module
  docstring), refuses to clobber an existing backup, and never touches sibling
  files such as ``rerank.json``.

The measured scenario (task item 8) walks one seeded cache -- 12 snapshot
entries + 3 journal lines (1 valid new key, 1 duplicate-key override, 1 torn
line) -- through every operation and pins the exact numbers: stats before,
verify entries 13 (12 + 2 valid journal records - 1 duplicate override),
compact entries_after 13 with the journal removed and byte-exact folded
output, an idempotent no-op second compact, and reset with a verified backup.

Seeding uses the real ``EmbeddingStore`` wherever a file can be produced
through its public interface; the two hand-appended journal lines (duplicate
override, torn line) mirror the store's own journal grammar exactly.

Hygiene pins: the module is stdlib-only (plus its one repo peer ``stores``),
inert (no ``src/`` module imports it), clear of the pinned-inert backup
module, ``prune_cache`` is omitted with the omission documented, registered in
``py-modules``, and the CLI works through ``python -m cache_maintenance`` with
JSON on stdout.
"""

import ast
import hashlib
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import rhizoma.memory.cache_maintenance as cache_maintenance  # noqa: E402
from cache_maintenance import (  # noqa: E402
    CacheMaintenanceError,
    cache_stats,
    compact_cache,
    reset_cache,
    verify_cache,
)
from stores import (  # noqa: E402
    EMBED_SIDECAR_VERSION_KEY,
    RERANK_CACHE_VERSION,
    EmbeddingStore,
)

JOURNAL_SUFFIX = ".journal"


class FakeProvider:
    """Deterministic local double: one 2-float vector per text, no network."""

    def __init__(self, name="fake"):
        self._name = name

    def name(self):
        return self._name

    def fingerprint(self):
        return f"{self._name}:v1"

    def is_available(self):
        return True

    def embed(self, texts):
        return [
            [float(len(text)), float(sum(map(ord, text)) % 97)]
            for text in texts
        ]


def key_for(provider, text):
    """The store's own key: sha256(fingerprint + ":" + sent_text)."""
    return hashlib.sha256(f"{provider.fingerprint()}:{text}".encode("utf-8")).hexdigest()


def seed_snapshot(path, count=12):
    """Real EmbeddingStore: one whole-file write of ``count`` entries, no journal.

    ``journal_from_entries=count`` makes the store rewrite the whole file while
    the snapshot stays below the threshold, which is exactly the flat shape the
    maintenance module targets.
    """
    cache = path / "embeddings.json"
    provider = FakeProvider()
    texts = [f"doc-{i}" for i in range(count)]
    store = EmbeddingStore(str(cache), journal_from_entries=count)
    store.vectors(provider, texts)
    return cache, provider, texts


def append_journal_line(cache, key, value):
    """One valid journal line in the store's exact grammar."""
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    with open(journal, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"k": key, "v": value}, separators=(",", ":")) + "\n")


def append_raw_journal_line(cache, raw):
    """One raw journal line (torn lines are not valid JSON by construction)."""
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    with open(journal, "a", encoding="utf-8") as fh:
        fh.write(raw + "\n")


def build_scenario(path):
    """12 snapshot entries + 3 journal lines: 1 valid new key (store-written),
    1 duplicate-key override (hand-appended, store grammar), 1 torn line.

    Returns ``(cache, provider, texts, first_snapshot_key)``.
    """
    cache, provider, texts = seed_snapshot(path, count=12)
    # A second store instance whose journal threshold is 0 writes one real
    # journal line through the public interface (snapshot is already at 12).
    writer = EmbeddingStore(str(cache), journal_from_entries=0)
    writer.vectors(provider, ["doc-12"])
    snapshot = json.loads(cache.read_text(encoding="utf-8"))
    # The first *vector* key: the additive version stamp (T16) is metadata
    # written first, not an entry, so the duplicate override must target a real
    # vector. Insertion order = the store's write order.
    first_key = next(k for k in snapshot if k != EMBED_SIDECAR_VERSION_KEY)
    # Duplicate-key override: the journal's last-wins replacement of a snapshot entry.
    append_journal_line(cache, first_key, [99.0, 99.0])
    # Torn line: a process killed mid-write leaves half a line behind.
    append_raw_journal_line(cache, '{"k": "' + "ab" * 32 + '", "v": [1.0')
    return cache, provider, texts, first_key


# --- cache_stats: data, never a raise ---------------------------------------


def test_stats_reports_a_missing_cache_as_data_and_creates_nothing(tmp_path):
    missing = tmp_path / "embeddings.json"
    stats = cache_stats(missing)
    assert stats.path == str(missing)
    assert stats.snapshot_present is False
    assert stats.snapshot_bytes is None
    assert stats.snapshot_entries == 0
    assert stats.snapshot_status == "missing"
    assert stats.snapshot_reason is None
    assert stats.journal_present is False
    assert stats.journal_bytes is None
    assert stats.journal_lines == 0
    assert stats.journal_valid_lines == 0
    assert stats.journal_torn_lines == 0
    assert stats.dims == ()
    # Read-only: the directory stays exactly as empty as it was.
    assert list(tmp_path.iterdir()) == []


def test_stats_counts_a_seeded_snapshot_exactly(tmp_path):
    cache, _provider, _texts = seed_snapshot(tmp_path)
    stats = cache_stats(cache)
    assert stats.snapshot_present is True
    assert stats.snapshot_bytes == cache.stat().st_size
    assert stats.snapshot_entries == 12
    assert stats.snapshot_status == "ok"
    assert stats.snapshot_reason is None
    assert stats.journal_present is False
    assert stats.dims == (2,)


def test_stats_counts_valid_and_torn_journal_lines(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    stats = cache_stats(cache)
    assert stats.snapshot_entries == 12
    assert stats.snapshot_status == "ok"
    assert stats.journal_present is True
    assert stats.journal_bytes == journal.stat().st_size
    assert stats.journal_lines == 3
    assert stats.journal_valid_lines == 2
    assert stats.journal_torn_lines == 1
    # Distinct dims across every usable vector on disk (snapshot + journal).
    assert stats.dims == (2,)


def test_the_tool_filters_the_additive_version_stamp(tmp_path):
    """T16: the stamp is metadata -- never an entry, never an invalid vector,
    and the journal header is neither a journal line nor a torn line."""
    cache, provider, _texts = seed_snapshot(tmp_path, count=3)
    snapshot = json.loads(cache.read_text(encoding="utf-8"))
    assert snapshot[EMBED_SIDECAR_VERSION_KEY] == 1, "the snapshot carries the stamp"

    stats = cache_stats(cache)
    assert stats.snapshot_entries == 3, "the stamp is not counted as an entry"

    report = verify_cache(cache)
    assert report.snapshot_entries == 3
    assert report.entries == 3
    assert report.invalid_vectors == (), "the stamp is not an invalid vector"

    # A store-written journal carries the stamp as a header first line: it is
    # neither a journal line nor a torn line, and the entry still replays.
    writer = EmbeddingStore(str(cache), journal_from_entries=0)
    writer.vectors(provider, ["brand-new-doc"])
    stats = cache_stats(cache)
    assert stats.journal_lines == 1, "the header is not a journal line"
    assert stats.journal_valid_lines == 1
    assert stats.journal_torn_lines == 0, "the header is not a torn line"
    assert verify_cache(cache).entries == 4, "the journal entry replays over the stamp"


def test_stats_reports_a_corrupt_snapshot_as_data_and_never_raises(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_bytes(b"not json{{{")
    stats = cache_stats(cache)
    assert stats.snapshot_present is True
    assert stats.snapshot_bytes == cache.stat().st_size
    assert stats.snapshot_status == "corrupt"
    assert stats.snapshot_reason
    assert stats.snapshot_entries == 0
    # The corrupt file is untouched and nothing was created beside it.
    assert cache.read_bytes() == b"not json{{{"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["embeddings.json"]


def test_stats_reports_a_non_object_snapshot_as_corrupt(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_text("[1, 2, 3]")
    stats = cache_stats(cache)
    assert stats.snapshot_status == "corrupt"
    assert "object" in stats.snapshot_reason


def test_stats_reports_a_snapshot_path_that_is_not_a_file(tmp_path):
    (tmp_path / "embeddings.json").mkdir()
    stats = cache_stats(tmp_path / "embeddings.json")
    assert stats.snapshot_present is True
    assert stats.snapshot_status == "corrupt"
    assert stats.snapshot_reason


def test_stats_reports_a_journal_that_is_not_a_file(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_text("{}")
    (tmp_path / "embeddings.json.journal").mkdir()
    stats = cache_stats(cache)
    assert stats.journal_present is True
    assert stats.journal_reason
    assert stats.journal_lines == 0
    assert stats.snapshot_status == "ok"
    # A journal that cannot be read is an error for verify and compact.
    report = verify_cache(cache)
    assert report.valid is False
    assert report.errors
    with pytest.raises(CacheMaintenanceError, match="journal"):
        compact_cache(cache)


# --- verify_cache: read-only replay -----------------------------------------


def test_verify_replays_the_journal_last_wins(tmp_path):
    cache, _provider, _texts, first_key = build_scenario(tmp_path)
    report = verify_cache(cache)
    assert report.snapshot_entries == 12
    assert report.journal_records == 2
    # 12 snapshot entries + 2 valid journal records - 1 duplicate override = 13.
    assert report.entries == 13
    assert report.torn_lines == 1
    assert report.shadowed_keys == (first_key,)
    assert report.repeated_keys == ()
    assert report.invalid_vectors == ()
    assert report.dims == (2,)
    assert report.length_mismatch is False
    assert report.valid is True
    assert report.errors == ()


def test_verify_flags_invalid_vectors_and_length_mismatch(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_text(
        json.dumps(
            {
                "a": [1.0, 2.0],
                "b": "nope",
                "c": [1.0, 2.0, 3.0],
                "d": [True, 1.0],
            }
        )
    )
    report = verify_cache(cache)
    assert report.invalid_vectors == ("b", "d")  # a string and a bool are not numbers
    assert report.dims == (2, 3)
    assert report.length_mismatch is True
    assert report.valid is True


def test_verify_flags_repeated_journal_keys(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_text(json.dumps({"a": [1.0], "b": [1.0]}))
    append_journal_line(cache, "a", [2.0])
    append_journal_line(cache, "a", [3.0])
    append_journal_line(cache, "b", [4.0])
    report = verify_cache(cache)
    assert report.repeated_keys == ("a",)
    assert report.shadowed_keys == ("a", "b")
    # Last wins: a=[3.0], b=[4.0] -> 2 effective entries.
    assert report.entries == 2
    assert report.valid is True


def test_verify_a_missing_cache_is_valid_and_empty(tmp_path):
    report = verify_cache(tmp_path / "embeddings.json")
    assert report.snapshot_entries == 0
    assert report.journal_records == 0
    assert report.entries == 0
    assert report.valid is True
    assert report.errors == ()
    assert list(tmp_path.iterdir()) == []


def test_verify_a_corrupt_snapshot_is_invalid_but_still_reports_the_journal(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_bytes(b"corrupt{{{")
    append_journal_line(cache, "a", [1.0])
    append_journal_line(cache, "b", [2.0])
    report = verify_cache(cache)
    assert report.valid is False
    assert report.errors and "snapshot" in report.errors[0]
    assert report.snapshot_entries == 0
    # The journal alone is still replayed and reported.
    assert report.entries == 2
    assert report.journal_records == 2


# --- read-only hygiene --------------------------------------------------------


def test_read_only_operations_never_write(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    before = {
        p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.iterdir()
    }
    cache_stats(cache)
    verify_cache(cache)
    after = {
        p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in tmp_path.iterdir()
    }
    assert before == after
    assert set(after) == set(before)


# --- compact_cache: the fold and its pinned edges -----------------------------


def test_compact_folds_the_journal_exactly(tmp_path):
    cache, provider, _texts, first_key = build_scenario(tmp_path)
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    original_snapshot = json.loads(cache.read_text(encoding="utf-8"))
    bytes_before = cache.stat().st_size + journal.stat().st_size

    report = compact_cache(cache)

    assert report.no_op is False
    assert report.snapshot_entries_before == 12
    assert report.journal_lines_folded == 3
    assert report.journal_torn_lines == 1
    # 12 snapshot + 2 valid journal - 1 duplicate override = 13 entries.
    assert report.entries_after == 13
    assert report.bytes_before == bytes_before
    assert report.journal_removed is True
    assert not journal.exists()

    folded = json.loads(cache.read_text(encoding="utf-8"))
    # T16: the additive version stamp survives compaction beside the entries;
    # the entry count itself is unchanged (12 + 2 valid - 1 override = 13).
    assert folded[EMBED_SIDECAR_VERSION_KEY] == 1
    assert len(
        {k: v for k, v in folded.items() if k != EMBED_SIDECAR_VERSION_KEY}
    ) == 13
    # The duplicate override won (last wins) and the torn line vanished.
    assert folded[first_key] == [99.0, 99.0]
    new_key = key_for(provider, "doc-12")
    assert folded[new_key] == provider.embed(["doc-12"])[0]

    # Byte-exact deterministic serialization: sorted keys, 2-space indent,
    # trailing newline (the repo's stable-document convention).
    effective = dict(original_snapshot)
    effective[first_key] = [99.0, 99.0]
    effective[new_key] = provider.embed(["doc-12"])[0]
    expected = (
        json.dumps(effective, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    assert cache.read_bytes() == expected
    assert report.bytes_after == len(expected)
    assert cache.stat().st_size == report.bytes_after


def test_compact_is_deterministic_across_identical_seeds(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    cache_a, _p, _t, _k = build_scenario(dir_a)
    cache_b, _p, _t, _k = build_scenario(dir_b)
    compact_cache(cache_a)
    compact_cache(cache_b)
    assert cache_a.read_bytes() == cache_b.read_bytes()


def test_compact_second_call_is_the_pinned_no_op(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    first = compact_cache(cache)
    bytes_after_first = cache.stat().st_size
    mtime_after_first = cache.stat().st_mtime_ns

    second = compact_cache(cache)

    assert second.no_op is True
    assert second.reason == "journal absent"
    assert second.journal_removed is False
    assert second.journal_lines_folded == 0
    assert second.entries_after == first.entries_after == 13
    assert second.bytes_after == bytes_after_first
    # The no-op wrote nothing at all: same bytes, same mtime.
    assert cache.stat().st_size == bytes_after_first
    assert cache.stat().st_mtime_ns == mtime_after_first


def test_compact_without_a_journal_is_a_no_op_that_writes_nothing(tmp_path):
    cache, _provider, _texts = seed_snapshot(tmp_path)
    before = cache.read_bytes()
    mtime = cache.stat().st_mtime_ns
    report = compact_cache(cache)
    assert report.no_op is True
    assert report.reason == "journal absent"
    assert report.entries_after == 12
    assert report.bytes_after == len(before)
    assert cache.read_bytes() == before
    assert cache.stat().st_mtime_ns == mtime
    assert not cache.with_name(cache.name + JOURNAL_SUFFIX).exists()


def test_compact_a_missing_cache_writes_nothing(tmp_path):
    report = compact_cache(tmp_path / "embeddings.json")
    assert report.no_op is True
    assert report.entries_after == 0
    assert report.bytes_after == 0
    assert list(tmp_path.iterdir()) == []


def test_compact_a_journal_only_cache_folds_into_a_new_snapshot(tmp_path):
    cache = tmp_path / "embeddings.json"
    writer = EmbeddingStore(str(cache), journal_from_entries=0)
    writer.vectors(FakeProvider(), ["t1", "t2"])
    report = compact_cache(cache)
    assert report.no_op is False
    assert report.snapshot_entries_before == 0
    assert report.journal_lines_folded == 2
    assert report.entries_after == 2
    assert report.journal_removed is True
    folded = json.loads(cache.read_text(encoding="utf-8"))
    assert len(folded) == 2
    assert not cache.with_name(cache.name + JOURNAL_SUFFIX).exists()


def test_compact_a_torn_only_journal_folds_to_empty_and_removes_the_journal(tmp_path):
    # Pinned no-op boundary: any non-blank journal line folds away, torn
    # included -- a damaged journal must not grow forever (stores.py's own
    # reason for counting lines nobody can apply).
    cache = tmp_path / "embeddings.json"
    append_raw_journal_line(cache, '{"k": "x", "v": [1.0')
    report = compact_cache(cache)
    assert report.no_op is False
    assert report.journal_lines_folded == 1
    assert report.journal_torn_lines == 1
    assert report.entries_after == 0
    assert cache.read_text(encoding="utf-8") == "{}\n"
    assert not cache.with_name(cache.name + JOURNAL_SUFFIX).exists()


def test_compact_a_corrupt_snapshot_raises_loudly_and_destroys_nothing(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_bytes(b"corrupt{{{")
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    journal.write_text(
        json.dumps({"k": "a", "v": [1.0]}, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CacheMaintenanceError, match="corrupt"):
        compact_cache(cache)
    # Both files are exactly as they were; no temp debris was left behind.
    assert cache.read_bytes() == b"corrupt{{{"
    assert journal.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "embeddings.json",
        "embeddings.json.journal",
    ]


def test_compact_a_corrupt_snapshot_raises_even_without_a_journal(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_bytes(b"corrupt{{{")
    with pytest.raises(CacheMaintenanceError, match="corrupt"):
        compact_cache(cache)
    assert cache.read_bytes() == b"corrupt{{{"


def test_compact_refuses_a_versioned_sidecar_shape(tmp_path):
    # rerank.json's family: {"version": int, "entries": {...}}. Folding or
    # counting its top-level keys as cache entries would misread it.
    cache = tmp_path / "rerank.json"
    cache.write_text(
        json.dumps(
            {"version": RERANK_CACHE_VERSION, "entries": {"q": {"scores": {"d": 1.0}, "order": ["d"]}}}
        )
    )
    with pytest.raises(CacheMaintenanceError, match="versioned"):
        compact_cache(cache)
    assert cache.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["rerank.json"]


# --- reset_cache: the explicit purge ------------------------------------------


def test_reset_without_backup_purges_and_spares_siblings(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    sibling = tmp_path / "rerank.json"
    sibling.write_text(
        json.dumps({"version": RERANK_CACHE_VERSION, "entries": {}}),
        encoding="utf-8",
    )
    notes = tmp_path / "notes.txt"
    notes.write_text("unrelated", encoding="utf-8")
    sibling_before = (sibling.read_bytes(), sibling.stat().st_mtime_ns)
    notes_before = (notes.read_bytes(), notes.stat().st_mtime_ns)
    bytes_freed_expected = cache.stat().st_size + journal.stat().st_size

    report = reset_cache(cache)

    assert report.backup_path is None
    assert report.removed == (str(cache), str(journal))
    assert report.bytes_freed == bytes_freed_expected
    assert report.entries_removed == 13
    assert report.journal_lines_removed == 3
    assert not cache.exists()
    assert not journal.exists()
    # Unrelated siblings are never touched.
    assert (sibling.read_bytes(), sibling.stat().st_mtime_ns) == sibling_before
    assert (notes.read_bytes(), notes.stat().st_mtime_ns) == notes_before


def test_reset_with_backup_moves_and_verifies_the_files(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    snapshot_bytes = cache.read_bytes()
    journal_bytes = journal.read_bytes()
    bytes_freed_expected = len(snapshot_bytes) + len(journal_bytes)
    backup = tmp_path / "cache-backup"
    backup_journal = tmp_path / "cache-backup.journal"

    report = reset_cache(cache, backup_path=backup)

    assert report.backup_path == str(backup)
    assert report.backup_journal_path == str(backup_journal)
    assert report.bytes_freed == bytes_freed_expected
    # The moved copies are byte-identical to the sources the purge removed.
    assert backup.read_bytes() == snapshot_bytes
    assert backup_journal.read_bytes() == journal_bytes
    assert not cache.exists()
    assert not journal.exists()


def test_reset_backup_creates_missing_parent_directories(tmp_path):
    cache, _provider, _texts = seed_snapshot(tmp_path)
    snapshot_bytes = cache.read_bytes()
    backup = tmp_path / "nested" / "dir" / "backup.bin"
    report = reset_cache(cache, backup_path=backup)
    assert report.backup_path == str(backup)
    assert backup.read_bytes() == snapshot_bytes
    assert not cache.exists()


def test_reset_missing_cache_refuses_loudly_and_creates_nothing(tmp_path):
    missing = tmp_path / "embeddings.json"
    with pytest.raises(CacheMaintenanceError, match="no cache files"):
        reset_cache(missing)
    assert list(tmp_path.iterdir()) == []


def test_reset_refuses_to_clobber_an_existing_backup_and_changes_nothing(tmp_path):
    cache, _provider, _texts = seed_snapshot(tmp_path)
    backup = tmp_path / "backup.bin"
    backup.write_bytes(b"previous backup")
    before = cache.read_bytes()
    with pytest.raises(CacheMaintenanceError, match="already exists"):
        reset_cache(cache, backup_path=backup)
    # The cache is untouched and the previous backup is intact.
    assert cache.exists()
    assert cache.read_bytes() == before
    assert backup.read_bytes() == b"previous backup"


def test_reset_refuses_an_existing_journal_backup_destination(tmp_path):
    # Both destinations are reserved: a stale journal destination refuses too,
    # even when this cache has no journal to move there.
    cache, _provider, _texts = seed_snapshot(tmp_path)
    before = cache.read_bytes()
    journal_dest = tmp_path / "backup.bin.journal"
    journal_dest.write_bytes(b"previous journal backup")
    with pytest.raises(CacheMaintenanceError, match="already exists"):
        reset_cache(cache, backup_path=tmp_path / "backup.bin")
    assert cache.exists()
    assert cache.read_bytes() == before
    assert journal_dest.read_bytes() == b"previous journal backup"


def test_reset_a_journal_only_cache(tmp_path):
    cache = tmp_path / "embeddings.json"
    writer = EmbeddingStore(str(cache), journal_from_entries=0)
    writer.vectors(FakeProvider(), ["a", "b"])
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    bytes_expected = journal.stat().st_size

    report = reset_cache(cache)

    assert report.removed == (str(journal),)
    assert report.entries_removed == 2
    assert report.bytes_freed == bytes_expected
    assert not journal.exists()
    assert not cache.exists()


def test_reset_on_a_corrupt_snapshot_still_purges_and_frees_its_bytes(tmp_path):
    # Reset is the purge: a corrupt cache is exactly what gets reset. The
    # corrupt snapshot contributes its bytes but no parseable entries.
    cache = tmp_path / "embeddings.json"
    cache.write_bytes(b"corrupt{{{")
    append_journal_line(cache, "a", [1.0])
    append_journal_line(cache, "b", [2.0])
    corrupt_size = cache.stat().st_size
    journal_size = cache.with_name(cache.name + JOURNAL_SUFFIX).stat().st_size

    report = reset_cache(cache)

    assert report.entries_removed == 2  # the journal alone is parseable
    assert report.journal_lines_removed == 2
    assert report.bytes_freed == corrupt_size + journal_size
    assert not cache.exists()
    assert not cache.with_name(cache.name + JOURNAL_SUFFIX).exists()


# --- module hygiene: inert, stdlib-only, prune omitted, packaged ---------------


def test_the_module_is_stdlib_only_plus_its_one_repo_peer():
    source = open(os.path.join(SRC, "rhizoma", "memory", "cache_maintenance.py"), encoding="utf-8").read()
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    allowed = set(sys.stdlib_module_names) | {"rhizoma.core.stores"}
    assert imported <= allowed, (
        f"non-stdlib, non-repo imports: {sorted(imported - allowed)}"
    )
    # The one reuse the module documents: the store's own journal grammar.
    assert "rhizoma.core.stores" in imported
    # The repository pins the zip-bundle backup module inert with a blanket
    # src scan (no src module may import or even mention it); this module
    # must stay clear of it, so its backup is the stdlib-only verified move.
    assert not any("memory_backup" in name for name in imported)
    assert "memory_backup" not in source


def test_no_retrieval_module_imports_cache_maintenance():
    src_dir = os.path.join(REPO, "src")
    for name in sorted(os.listdir(src_dir)):
        # rhizoma_cli.py is exempt: it is the explicit product CLI wrapper
        # (odd/tasks/rhizoma-rebrand.md T1), not the retrieval path -- it
        # imports this module only when an operator runs `rhiz cache ...`,
        # and the fresh-interpreter check below still proves the retrieval
        # path itself never pulls it in.
        if not name.endswith(".py") or name in (
            "cache_maintenance.py", "__init__.py", "rhizoma_cli.py"
        ):
            continue
        with open(os.path.join(src_dir, name), encoding="utf-8") as fh:
            assert "cache_maintenance" not in fh.read(), (
                f"{name} mentions cache_maintenance: the module must stay inert"
            )
    # And the import graph stays clean in a fresh interpreter.
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import stores, smart_retrieval; "
        "assert 'cache_maintenance' not in sys.modules, "
        "'a retrieval module pulled cache_maintenance into its imports'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, SRC],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr


def test_prune_is_omitted_and_the_omission_is_documented():
    assert not hasattr(cache_maintenance, "prune_cache")
    doc = cache_maintenance.__doc__ or ""
    lowered = doc.lower()
    assert "prune" in lowered
    assert "fingerprint" in lowered
    assert "insertion order" in lowered  # why recency is not derivable


def test_cache_maintenance_is_shipped_by_the_package():
    import tomllib

    with open(os.path.join(REPO, "pyproject.toml"), "rb") as fh:
        pyproject = tomllib.load(fh)
    assert "cache_maintenance" in pyproject["tool"]["setuptools"]["py-modules"]
    assert pyproject["project"]["dependencies"] == []


# --- the CLI: python -m cache_maintenance --------------------------------------


def _run_cli(args):
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC
    return subprocess.run(
        [sys.executable, "-m", "cache_maintenance", *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        cwd=REPO,
    )


def test_cli_stats_prints_json_and_exits_zero(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    result = _run_cli(["stats", str(cache)])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["snapshot_entries"] == 12
    assert payload["journal_lines"] == 3
    assert payload["journal_valid_lines"] == 2
    assert payload["journal_torn_lines"] == 1


def test_cli_verify_prints_json_and_exits_zero(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    result = _run_cli(["verify", str(cache)])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["entries"] == 13
    assert payload["valid"] is True


def test_cli_compact_folds_and_exits_zero(tmp_path):
    cache, _provider, _texts, _first_key = build_scenario(tmp_path)
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    result = _run_cli(["compact", str(cache)])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["no_op"] is False
    assert payload["entries_after"] == 13
    assert not journal.exists()


def test_cli_reset_with_backup_moves_the_cache_and_exits_zero(tmp_path):
    cache, _provider, _texts = seed_snapshot(tmp_path)
    snapshot_bytes = cache.read_bytes()
    backup = tmp_path / "backup.bin"
    result = _run_cli(["reset", str(cache), "--backup", str(backup)])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["backup_path"] == str(backup)
    assert backup.exists()
    assert backup.read_bytes() == snapshot_bytes
    assert not cache.exists()


def test_cli_stats_on_a_missing_cache_is_data_and_exits_zero(tmp_path):
    result = _run_cli(["stats", str(tmp_path / "embeddings.json")])
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["snapshot_status"] == "missing"


def test_cli_reset_on_a_missing_cache_exits_1_with_a_loud_message(tmp_path):
    result = _run_cli(["reset", str(tmp_path / "embeddings.json")])
    assert result.returncode == 1
    assert "no cache files" in result.stderr


def test_cli_compact_on_a_corrupt_snapshot_exits_1(tmp_path):
    cache = tmp_path / "embeddings.json"
    cache.write_bytes(b"corrupt{{{")
    result = _run_cli(["compact", str(cache)])
    assert result.returncode == 1
    assert "corrupt" in result.stderr
    assert cache.read_bytes() == b"corrupt{{{"


def test_cli_usage_errors_exit_2():
    assert _run_cli([]).returncode == 2
    assert _run_cli(["--help"]).returncode == 0


# --- the measured scenario (task item 8) ---------------------------------------


def test_measured_scenario_the_full_u3_walk(tmp_path):
    """Seeded 12 snapshot entries + 3 journal lines (1 valid new key, 1
    duplicate-key override, 1 torn line) walked through every operation, with
    the exact numbers this task asked to be reported."""
    cache, provider, _texts, first_key = build_scenario(tmp_path)
    journal = cache.with_name(cache.name + JOURNAL_SUFFIX)
    sibling = tmp_path / "rerank.json"
    sibling.write_text(
        json.dumps({"version": RERANK_CACHE_VERSION, "entries": {}}),
        encoding="utf-8",
    )
    sibling_bytes = sibling.read_bytes()
    sibling_mtime = sibling.stat().st_mtime_ns

    # --- stats before ---
    stats = cache_stats(cache)
    assert stats.snapshot_status == "ok"
    assert (stats.snapshot_present, stats.snapshot_entries) == (True, 12)
    assert stats.snapshot_bytes == cache.stat().st_size
    assert (stats.journal_lines, stats.journal_valid_lines, stats.journal_torn_lines) == (3, 2, 1)
    assert stats.dims == (2,)

    # --- verify ---
    report = verify_cache(cache)
    # 12 snapshot + 2 valid journal records - 1 duplicate override = 13.
    assert report.entries == 13
    assert report.torn_lines == 1
    assert report.shadowed_keys == (first_key,)
    assert report.valid is True
    assert report.errors == ()

    # --- compact ---
    original_snapshot = json.loads(cache.read_text(encoding="utf-8"))
    bytes_before = cache.stat().st_size + journal.stat().st_size
    compact = compact_cache(cache)
    assert compact.snapshot_entries_before == 12
    assert compact.journal_lines_folded == 3
    assert compact.journal_torn_lines == 1
    assert compact.entries_after == 13
    assert compact.bytes_before == bytes_before
    assert compact.journal_removed is True
    assert not journal.exists()

    effective = dict(original_snapshot)
    effective[first_key] = [99.0, 99.0]
    effective[key_for(provider, "doc-12")] = provider.embed(["doc-12"])[0]
    expected = (
        json.dumps(effective, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    assert cache.read_bytes() == expected
    assert compact.bytes_after == len(expected)

    # Idempotent second call: the pinned no-op.
    second = compact_cache(cache)
    assert second.no_op is True
    assert second.entries_after == 13

    # --- reset with backup ---
    freed_expected = compact.bytes_after
    backup = tmp_path / "backup.bin"
    reset = reset_cache(cache, backup_path=backup)
    assert reset.bytes_freed == freed_expected
    assert reset.entries_removed == 13
    assert reset.journal_lines_removed == 0  # the compact already folded it away
    assert reset.backup_journal_path is None  # no journal file left to move
    assert backup.exists()
    # The backup copy is byte-identical to the folded snapshot.
    assert backup.read_bytes() == expected
    assert not cache.exists()

    # Never-written files remain untouched through the whole walk.
    assert sibling.read_bytes() == sibling_bytes
    assert sibling.stat().st_mtime_ns == sibling_mtime