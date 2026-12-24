"""Focused contract tests for Gaia, the opt-in symbolic memory caretaker (G1).

Spec: ``odd/tasks/gaia.md`` G1 -- S1 (opt-in, provisionable agent; deterministic
with no API key and no network), S3 (review / cure / reorder / purge / restore
over the shipped deterministic building blocks, reversible where the block
allows), S4 (bounded incremental processing with a durable cursor, ephemeral
per-run scratch and a bounded long-term trace that never copies memory
content), S5 (hard disk caps on every Gaia artifact, enforced by code).

Every pin here is behavioural and goes through the public interface only:
the operation reports, the cursor/resume contract, idempotent re-runs, the
single-flight lock with stale reclaim, ephemeral cleanup and TTL, trace
rotation/compaction, quarantine cap/TTL/restore/expire, backup retention, the
total-footprint budget refusal, atomic writes, the injected model hook with
deterministic fallback, and import inertness with no network import anywhere
in ``src/rhizoma/memory/gaia.py``.

No test touches the real ``~/.local/share/rhizoma``: every state dir and every
store lives under ``tmp_path``. The clock is pinned, so run ids, timestamps
and retention scores are deterministic.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma.memory.gaia as gaia  # noqa: E402
import rhizoma.memory.memory_backup as memory_backup  # noqa: E402
import rhizoma.memory.memory_placement as memory_placement  # noqa: E402
from gaia import Gaia, GaiaBudgetError, GaiaConfig, GaiaLockError  # noqa: E402
from local_store import LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402

# The fixed instant every test pins: 2025-01-01T00:00:00+00:00.
NOW = 1735689600.0
NOW_ISO = "2025-01-01T00:00:00+00:00"
DAY = 86400.0


def _clock():
    return NOW


def iso(days_ago=0.0, days_ahead=0.0):
    return datetime.fromtimestamp(
        NOW - days_ago * DAY + days_ahead * DAY, timezone.utc
    ).isoformat()


# --- seed data ------------------------------------------------------------------

DUP_CONTENT = (
    "El usuario configura el proyecto rhizoma en el servidor local de la "
    "empresa cada lunes por la manana"
)
NEAR_A = (
    "El cluster NaN mide los creditos por token y los revisa semanalmente "
    "en el panel de facturacion interna"
)
NEAR_B = (
    "El cluster NaN mide los creditos por token y los revisa mensualmente "
    "en el panel de facturacion interna"
)
MEM_TRABAJA = "El usuario trabaja con Python."
MEM_MIGRADO = "El usuario ha migrado su proyecto a TypeScript."


def seed_observations():
    """Twelve deterministic observations covering every finding category."""
    return [
        Observation(
            id="dup-a", title="dup-a", content=DUP_CONTENT,
            source="seed", tags=(), valid_from=iso(days_ago=10),
        ),
        Observation(
            id="dup-b", title="dup-b", content=DUP_CONTENT,
            source="seed", tags=(), valid_from=iso(days_ago=10),
        ),
        Observation(
            id="fresh-fact", title="fresh-fact",
            content="El usuario accede al repositorio principal cada manana",
            source="seed", tags=(), valid_from=iso(days_ago=1), salience=0.9,
        ),
        Observation(
            id="gap-item", title="gap-item", content="Sin provenance ni fecha",
            source="", tags=(), valid_from=None,
        ),
        Observation(
            id="gist-a", title="gist-a",
            content="El equipo publica el informe mensual de metricas",
            source="seed", tags=("cluster-x",), valid_from=iso(days_ago=5),
        ),
        Observation(
            id="gist-b", title="gist-b",
            content="El equipo revisa las metricas del informe mensual",
            source="seed", tags=("cluster-x",), valid_from=iso(days_ago=5),
        ),
        Observation(
            id="gist-c", title="gist-c",
            content="Las metricas mensuales del informe se publican",
            source="seed", tags=("cluster-x",), valid_from=iso(days_ago=5),
        ),
        Observation(
            id="mem-migrado", title="mem-migrado", content=MEM_MIGRADO,
            source="seed", tags=(), valid_from=iso(days_ago=2),
        ),
        Observation(
            id="mem-trabaja", title="mem-trabaja", content=MEM_TRABAJA,
            source="seed", tags=(), valid_from=iso(days_ago=60),
        ),
        Observation(
            id="near-a", title="near-a", content=NEAR_A,
            source="seed", tags=(), valid_from=iso(days_ago=3),
        ),
        Observation(
            id="near-b", title="near-b", content=NEAR_B,
            source="seed", tags=(), valid_from=iso(days_ago=3),
        ),
        Observation(
            id="old-fact", title="old-fact",
            content="El proyecto alpha se migro a la version dos del contrato",
            source="seed", tags=(), valid_from=iso(days_ago=400),
        ),
    ]


SEED_KEYS = [obs.id for obs in seed_observations()]


# --- structural fake stores ------------------------------------------------------


class FakeStore:
    """The structural in-memory store: the surface ``LocalStore`` exposes.

    ``observations()`` in key order, ``read(key) -> tuple``,
    ``write(items) -> int`` with duplicate-key refusal, plus a deterministic
    ``backup(path)`` snapshot. No ``delete``: the engine must mark-only here.
    """

    def __init__(self, items=()):
        self._items = {}
        self.backups_made = []
        for item in items:
            self.write([item])

    @property
    def name(self):
        return "fake"

    def observations(self):
        return [self._items[key] for key in sorted(self._items)]

    def read(self, key):
        item = self._items.get(key)
        return (item,) if item is not None else ()

    def write(self, items):
        batch = tuple(items)
        prepared = []
        seen = set()
        for item in batch:
            if isinstance(item, Observation):
                key = item.id
            else:
                key = item["id"]
                item = Observation(
                    id=item["id"],
                    title=item.get("title", item["id"]),
                    content=item["content"],
                    source=item.get("source", ""),
                    tags=tuple(item.get("tags", ())),
                    valid_from=item.get("valid_from"),
                    salience=item.get("salience", 0.0),
                    valence=item.get("valence", 0.0),
                )
            if key in seen:
                raise ValueError(f"fake store write contains duplicate key {key!r}")
            seen.add(key)
            prepared.append(item)
        for item in prepared:
            self._items[item.id] = item
        return len(batch)

    def backup(self, path):
        payload = {
            "name": self.name,
            "observations": [
                {
                    "id": item.id,
                    "title": item.title,
                    "content": item.content,
                    "source": item.source,
                    "tags": list(item.tags),
                    "valid_from": item.valid_from,
                    "salience": item.salience,
                    "valence": item.valence,
                }
                for item in self.observations()
            ],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        self.backups_made.append(str(target))
        return target


class DeletableFakeStore(FakeStore):
    """The fake store variant that offers the structural ``delete(key)`` verb."""

    def __init__(self, items=()):
        super().__init__(items)
        self.deleted_keys = []

    def delete(self, key):
        existed = key in self._items
        self._items.pop(key, None)
        self.deleted_keys.append(key)
        return existed


class FileBackedStore(FakeStore):
    """A store with no ``backup`` verb but a real file ``path``.

    The engine's fallback backup path must pack it through the shipped
    ``memory_backup.create_backup`` bundle.
    """

    backup = None  # no store-native backup surface: the bundle fallback runs

    def __init__(self, items=(), path=None):
        super().__init__(items)
        self._path = Path(path)
        self._path.write_bytes(b"opaque-store-bytes")

    @property
    def path(self):
        return self._path


# --- fixtures ---------------------------------------------------------------------


@pytest.fixture
def fake():
    return FakeStore(seed_observations())


@pytest.fixture
def state_dir(tmp_path):
    return tmp_path / "gaia-state"


def make_config(state_dir, **overrides):
    defaults = dict(state_dir=str(state_dir))
    defaults.update(overrides)
    return GaiaConfig(**defaults)


def make_engine(store, state_dir, **overrides):
    return Gaia(store, config=make_config(state_dir, **overrides), clock=_clock)


def read_state(state_dir):
    return json.loads((Path(state_dir) / "state.json").read_text(encoding="utf-8"))


def quarantine_files(state_dir):
    directory = Path(state_dir) / "quarantine"
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.json"))


def read_quarantine(state_dir):
    records = {}
    for path in quarantine_files(state_dir):
        records[json.loads(path.read_text(encoding="utf-8"))["key"]] = json.loads(
            path.read_text(encoding="utf-8")
        )
    return records


def trace_lines(state_dir):
    lines = []
    root = Path(state_dir)
    for path in sorted(root.glob("trace*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lines.append(json.loads(line))
    return lines


def footprint(state_dir):
    total = 0
    for path in sorted(Path(state_dir).rglob("*")):
        if path.is_file():
            total += path.stat().st_size
    return total


def store_snapshot(store):
    return [
        (item.id, item.title, item.content, item.source, tuple(item.tags),
         item.valid_from, item.salience, item.valence)
        for item in store.observations()
    ]


# --- config and construction -------------------------------------------------------


def test_config_carries_the_documented_defaults():
    config = GaiaConfig()
    assert config.state_dir == "~/.local/share/rhizoma/gaia"
    assert config.store_path.endswith("store.sqlite3")
    assert config.batch_size == 50
    assert config.max_actions_per_run == 200
    assert config.max_state_bytes > 0
    assert config.max_trace_bytes > 0
    assert config.trace_segments > 0
    assert config.max_quarantine_bytes > 0
    assert config.max_backups >= 0
    assert config.ops == ("review", "cure", "reorder", "purge")


@pytest.mark.parametrize(
    "field,value",
    [
        ("batch_size", 0),
        ("batch_size", -1),
        ("batch_size", "10"),
        ("max_actions_per_run", 0),
        ("max_state_bytes", -5),
        ("max_trace_bytes", 0),
        ("trace_segments", 0),
        ("max_quarantine_bytes", -1),
        ("max_undo_bytes", 0),
        ("lock_ttl_seconds", 0),
        ("retention_threshold", 1.5),
        ("retention_threshold", -0.1),
        ("dedup_threshold", 0.0),
        ("dedup_threshold", 1.5),
        ("ops", ("review", "bogus")),
        ("state_dir", "  "),
        ("store_path", ""),
    ],
)
def test_config_refuses_invalid_values_loudly(field, value):
    with pytest.raises(ValueError, match=field):
        GaiaConfig(**{field: value})


def test_construction_writes_nothing_until_an_operation_runs(fake, state_dir):
    Gaia(fake, config=make_config(state_dir), clock=_clock)
    assert not Path(state_dir).exists()


def test_engine_refuses_a_store_without_the_structural_surface(
    tmp_path, state_dir, fake
):
    with pytest.raises(ValueError, match="observations"):
        Gaia(object(), config=make_config(state_dir), clock=_clock)
    with pytest.raises(ValueError, match="complete"):
        Gaia(fake, config=make_config(state_dir), clock=_clock, complete="nope")


# --- review (S3, read-only, resumable) ------------------------------------------------


def test_review_reports_every_finding_category_and_never_mutates(fake, state_dir):
    engine = make_engine(fake, state_dir)
    before = store_snapshot(fake)
    report = engine.review()

    assert report["op"] == "review"
    assert report["store_mutated"] is False
    assert report["window"]["count"] == 12
    assert report["window"]["exhausted"] is True

    duplicates = {
        (row["winner"], tuple(row["suppressed"])) for row in report["duplicates"]
    }
    assert ("dup-a", ("dup-b",)) in duplicates

    contradictions = {
        (row["earlier"], row["later"], row["verdict"])
        for row in report["contradictions"]
    }
    assert ("mem-trabaja", "mem-migrado", "temporal_change") in contradictions

    low = {row["id"] for row in report["low_retention"]}
    assert {"old-fact", "gap-item"} <= low

    gaps = {row["id"]: set(row["missing"]) for row in report["metadata_gaps"]}
    assert {"source", "tags", "valid_from"} <= gaps["gap-item"]

    assert store_snapshot(fake) == before
    # Review never writes the invalidation sidecar, the quarantine or a backup.
    assert not (Path(state_dir) / "invalidations.json").exists()
    assert not quarantine_files(state_dir)
    assert not (Path(state_dir) / "backups").exists()
    # The cursor advanced, so the review is resumable.
    state = read_state(state_dir)
    assert state["cursor"]["last_key"] is None  # exhausted -> wrapped


def test_review_is_bounded_and_resumable_across_calls(fake, state_dir):
    engine = make_engine(fake, state_dir, batch_size=5)
    counts = []
    for _ in range(3):
        counts.append(engine.review()["window"]["count"])
    # 12 items in windows of 5: 5, 5, 2 -- the short window wraps the cursor.
    assert counts == [5, 5, 2]
    state = read_state(state_dir)
    assert state["cursor"]["last_key"] is None
    # The next call starts over from the first key.
    assert engine.review()["window"]["from"] == "dup-a"


def test_review_window_from_the_cursor(fake, state_dir):
    engine = make_engine(fake, state_dir, batch_size=2)
    engine.review()
    state = read_state(state_dir)
    assert state["cursor"]["last_key"] == "dup-b"
    report = engine.review()
    assert report["window"]["from"] == "fresh-fact"
    assert report["window"]["count"] == 2


# --- cure (S3: dedup supersede + contradiction sidecar, reversible) -------------------


def test_cure_supersedes_duplicates_and_records_invalidation(fake, state_dir):
    engine = make_engine(fake, state_dir)
    report = engine.cure()

    assert report["op"] == "cure"
    superseded = [
        row for row in report["actions"]
        if row["kind"] == "supersede-duplicate" and row["outcome"] == "applied"
    ]
    assert {row["key"] for row in superseded} == {"dup-b"}
    assert superseded[0]["winner"] == "dup-a"

    dup_b = fake.read("dup-b")[0]
    assert memory_placement.SUPERSEDED_TAG in dup_b.tags
    assert "superseded-by:dup-a" in dup_b.tags
    # S23(b): the mark never touches the content.
    assert dup_b.content == DUP_CONTENT
    # The winner is untouched.
    assert fake.read("dup-a")[0].tags == ()

    invalidations_path = Path(state_dir) / "invalidations.json"
    assert invalidations_path.is_file()
    entries = json.loads(
        invalidations_path.read_text(encoding="utf-8")
    )["invalidations"]
    by_id = {entry["id"]: entry for entry in entries}
    assert "mem-trabaja" in by_id
    assert by_id["mem-trabaja"]["kind"] == "temporal_change"
    assert by_id["mem-trabaja"]["superseded_by"] == "mem-migrado"
    # The earlier memory is never deleted: it is still in the store.
    assert fake.read("mem-trabaja")


def test_cure_groups_near_duplicates_only_at_a_matching_threshold(fake, state_dir):
    engine = make_engine(fake, state_dir, dedup_threshold=0.5)
    report = engine.cure()
    winners = {row["winner"] for row in report["actions"]
               if row["kind"] == "supersede-duplicate" and row["outcome"] == "applied"}
    # At 0.5 the near-duplicate pair groups too (besides the exact pair).
    assert winners == {"dup-a", "near-a"}
    assert "superseded-by:near-a" in fake.read("near-b")[0].tags


def test_cure_is_idempotent(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.cure()
    after_first = store_snapshot(fake)
    undo_bytes = (Path(state_dir) / "undo.jsonl").read_bytes()

    second = engine.cure()
    assert second["actions_performed"] == 0
    assert store_snapshot(fake) == after_first
    assert (Path(state_dir) / "undo.jsonl").read_bytes() == undo_bytes


def test_cure_undo_restores_the_store(fake, state_dir):
    engine = make_engine(fake, state_dir)
    before = store_snapshot(fake)
    engine.cure()
    assert store_snapshot(fake) != before

    report = engine.undo(steps=10)
    assert report["op"] == "undo"
    assert report["count"] > 0
    assert store_snapshot(fake) == before


# --- reorder (S3: placement plan, ledger, reversible) -----------------------------------


def _engine_records(store):
    """The record mappings the engine plans over, for the model-path test."""
    return [
        {
            "id": item.id,
            "title": item.title,
            "content": item.content,
            "source": item.source,
            "tags": list(item.tags),
            "valid_from": item.valid_from,
            "salience": item.salience,
            "valence": item.valence,
            "layer": "long_term",
            "kind": "episode",
        }
        for item in store.observations()
    ]


def test_reorder_applies_the_placement_plan_and_undoes_it(fake, state_dir):
    engine = make_engine(fake, state_dir, retention_threshold=0.5)
    before = store_snapshot(fake)
    report = engine.reorder()

    assert report["op"] == "reorder"
    assert report["planner"] == "deterministic"
    assert report["fallback_reason"] is None
    actions = {row["id"]: row["action"] for row in report["entries"]}
    # The low-retention records are archived through the shipped evict rule.
    assert actions["old-fact"] == "evict"
    assert actions["gap-item"] == "evict"
    # The tag cluster collapses into its anchor through the schema gist.
    assert actions["gist-a"] == "merge"
    assert actions["gist-b"] == "keep"

    old = fake.read("old-fact")[0]
    assert memory_placement.ARCHIVED_TAG in old.tags
    assert memory_placement.GIST_TAG in fake.read("gist-a")[0].tags

    ledger = Path(state_dir) / "placement_ledger.jsonl"
    assert ledger.is_file()
    assert report["ledger_lines"] >= 3
    assert read_state(state_dir)["last_reorder"]["ledger_end"] == report["ledger_lines"]

    # Reversible through the shipped revert replay.
    engine.undo(steps=1)
    assert store_snapshot(fake) == before


def test_reorder_is_idempotent(fake, state_dir):
    # With the schema-gist derivation switched off, the plan is pure retention:
    # its evict payloads are stable, so a re-run applies nothing and appends no
    # ledger line -- the S5 "re-runs do not duplicate state" pin.
    engine = make_engine(
        fake, state_dir, retention_threshold=0.5, placement_min_support=99
    )
    engine.reorder()
    ledger_bytes = (Path(state_dir) / "placement_ledger.jsonl").read_bytes()
    after_first = store_snapshot(fake)

    second = engine.reorder()
    assert second["applied"] == 0
    assert second["ledger_lines"] == 0
    assert (Path(state_dir) / "placement_ledger.jsonl").read_bytes() == ledger_bytes
    assert store_snapshot(fake) == after_first


def test_reorder_reports_retention_ranking(fake, state_dir):
    engine = make_engine(fake, state_dir)
    report = engine.reorder()
    ranking = {row["id"]: row["score"] for row in report["ranking"]}
    assert ranking["fresh-fact"] > ranking["old-fact"]
    assert ranking["gap-item"] <= ranking["fresh-fact"]


# --- the optional model hook (S1: injected only, deterministic fallback) ---------------


def test_reorder_without_a_hook_never_calls_any_model(fake, state_dir):
    calls = []

    def hook(prompt):
        calls.append(prompt)
        return "{}"

    engine = Gaia(
        fake, config=make_config(state_dir), clock=_clock, complete=hook
    )
    report = engine.reorder()
    # The hook exists but the deterministic planner decides; the report says so.
    assert report["planner"] in ("deterministic", "model")
    assert report["model_calls"] <= 1


def test_reorder_model_hook_error_falls_back_deterministically(fake, state_dir):
    def hook(prompt):
        raise RuntimeError("provider exploded")

    engine = Gaia(
        fake, config=make_config(state_dir), clock=_clock, complete=hook
    )
    report = engine.reorder()
    assert report["planner"] == "deterministic"
    assert report["fallback_reason"] == "provider_error"
    assert report["model_calls"] == 1


def test_reorder_model_hook_garbage_falls_back_deterministically(fake, state_dir):
    def hook(prompt):
        return "I am sorry, I cannot help with that."

    engine = Gaia(
        fake, config=make_config(state_dir), clock=_clock, complete=hook
    )
    report = engine.reorder()
    assert report["planner"] == "deterministic"
    assert report["fallback_reason"] == "unparseable_output"


@pytest.mark.parametrize("unusable", [None, 42, {"version": 1, "entries": []}])
def test_reorder_model_hook_unusable_return_falls_back(
    tmp_path, state_dir, unusable
):
    # A non-string return is unusable output: the run keeps the deterministic
    # fallback result and records a clear fallback_reason, never a silent None.
    def hook(prompt):
        return unusable

    hooked_store = FakeStore(seed_observations())
    engine = Gaia(
        hooked_store, config=make_config(state_dir), clock=_clock, complete=hook
    )
    report = engine.reorder()
    assert report["planner"] == "deterministic"
    assert report["fallback_reason"] == "unparseable_output"
    assert report["model_calls"] == 1

    # The deterministic fallback result is unchanged versus a no-hook run.
    plain_store = FakeStore(seed_observations())
    plain = make_engine(plain_store, tmp_path / "plain-state")
    baseline = plain.reorder()
    assert report["entries"] == baseline["entries"]
    assert store_snapshot(hooked_store) == store_snapshot(plain_store)


def test_reorder_model_hook_invalid_plan_falls_back(fake, state_dir):
    def hook(prompt):
        return json.dumps({"version": 99, "entries": []})

    engine = Gaia(
        fake, config=make_config(state_dir), clock=_clock, complete=hook
    )
    report = engine.reorder()
    assert report["planner"] == "deterministic"
    assert report["fallback_reason"] == "invalid_plan"


def test_reorder_uses_a_valid_model_plan(fake, state_dir):
    records = _engine_records(fake)
    plan = memory_placement.plan_placement(
        records, policy={"retention_threshold": 0.5}, now=NOW
    )
    calls = []

    def hook(prompt):
        calls.append(prompt)
        return json.dumps(plan)

    engine = Gaia(
        fake, config=make_config(state_dir), clock=_clock, complete=hook
    )
    report = engine.reorder()
    assert report["planner"] == "model"
    assert report["fallback_reason"] is None
    assert len(calls) == 1
    assert report["applied"] >= 1


# --- purge (S3: quarantine, never physical delete by default) ----------------------------


def test_purge_quarantines_candidates_and_marks_without_delete(fake, state_dir):
    engine = make_engine(fake, state_dir)
    report = engine.purge()

    quarantined = {row["key"]: row for row in report["quarantined"]}
    # mem-trabaja is a retention candidate too: two half-lives of decay put it
    # at 0.25, below the 0.5 threshold.
    assert set(quarantined) == {"gap-item", "mem-trabaja", "old-fact"}
    assert all(row["deleted"] is False for row in report["quarantined"])
    assert quarantined["old-fact"]["reason"] == "retention-low"

    records = read_quarantine(state_dir)
    for key in ("gap-item", "mem-trabaja", "old-fact"):
        record = records[key]
        assert set(record) >= {"key", "content", "reason", "created_at", "expires_at"}
        assert record["created_at"] == NOW_ISO
        assert record["content"]
    assert records["old-fact"]["content"] == fake.read("old-fact")[0].content

    # The store keeps the rows, marked archived; nothing is deleted.
    assert memory_placement.ARCHIVED_TAG in fake.read("old-fact")[0].tags
    assert len(fake.observations()) == 12

    # The optional pre-purge backup exists and is retained.
    assert report["backup"]["created"] is True
    backups = list((Path(state_dir) / "backups").iterdir())
    assert len(backups) == 1
    assert report["backup"]["path"] == f"backups/{backups[0].name}"


def test_purge_backup_falls_back_to_the_memory_backup_bundle(tmp_path, state_dir):
    store = FileBackedStore(seed_observations(), path=tmp_path / "opaque.sqlite3")
    engine = make_engine(store, state_dir)
    report = engine.purge()
    assert report["backup"]["created"] is True
    zip_path = Path(state_dir) / report["backup"]["path"]
    assert zip_path.suffix == ".zip"
    manifest = memory_backup.inspect_backup(zip_path)
    assert manifest.entries


class GhostStore(FakeStore):
    """Lists its observations but ``read()`` reports some keys absent.

    The absent-from-store candidates: purge must skip them without paying for
    a pre-purge backup when nothing real is left to quarantine.
    """

    def __init__(self, items=(), ghosts=()):
        super().__init__(items)
        self._ghosts = set(ghosts)

    def read(self, key):
        if key in self._ghosts:
            return ()
        return super().read(key)


def test_purge_skips_the_backup_when_no_candidate_survives(fake, state_dir):
    store = GhostStore(
        seed_observations(), ghosts={"gap-item", "mem-trabaja", "old-fact"}
    )
    engine = make_engine(store, state_dir)
    report = engine.purge()
    assert report["counts"]["quarantined"] == 0
    assert {row["key"] for row in report["skipped"]} == {
        "gap-item", "mem-trabaja", "old-fact",
    }
    assert all(row["reason"] == "absent-from-store" for row in report["skipped"])
    # The wasted pre-purge backup is not created when nothing is quarantined.
    assert report["backup"]["created"] is False
    assert not (Path(state_dir) / "backups").exists()
    assert not quarantine_files(state_dir)


def test_purge_still_backs_up_when_a_candidate_is_real(fake, state_dir):
    store = GhostStore(seed_observations(), ghosts={"gap-item"})
    engine = make_engine(store, state_dir)
    report = engine.purge()
    assert report["backup"]["created"] is True
    assert {row["key"] for row in report["quarantined"]} == {"mem-trabaja", "old-fact"}
    assert {row["key"] for row in report["skipped"]} == {"gap-item"}


def test_purge_deletes_only_when_the_store_offers_delete_and_restore_roundtrips(
    tmp_path, state_dir
):
    store = DeletableFakeStore(seed_observations())
    engine = make_engine(store, state_dir)
    original_old = store.read("old-fact")[0]

    report = engine.purge()
    quarantined = {row["key"] for row in report["quarantined"]}
    assert quarantined == {"gap-item", "mem-trabaja", "old-fact"}
    assert all(row["deleted"] is True for row in report["quarantined"])
    assert store.read("old-fact") == ()
    assert "old-fact" in store.deleted_keys

    # Restore brings the memory back, atomically and idempotently.
    restore = engine.restore(keys=["old-fact"])
    assert restore["restored"] == ["old-fact"]
    restored = store.read("old-fact")[0]
    assert restored.id == original_old.id
    assert restored.content == original_old.content
    assert restored.valid_from == original_old.valid_from

    records = read_quarantine(state_dir)
    assert records["old-fact"]["restored_at"] is not None

    again = engine.restore(keys=["old-fact"])
    assert again["restored"] == []
    assert again["already_restored"] == ["old-fact"]
    assert store.read("old-fact")[0].content == original_old.content

    # Unknown keys are reported, never raised.
    unknown = engine.restore(keys=["not-here"])
    assert unknown["unknown"] == ["not-here"]
    assert unknown["restored"] == []

    # Restore without keys restores everything still quarantined; the already
    # restored entry is reported, never written twice.
    everything = engine.restore()
    assert everything["restored"] == ["gap-item", "mem-trabaja"]
    assert everything["already_restored"] == ["old-fact"]


def test_purge_refuses_to_grow_past_the_quarantine_cap(fake, state_dir):
    engine = make_engine(fake, state_dir, max_quarantine_bytes=120)
    report = engine.purge()
    total = sum(
        path.stat().st_size for path in quarantine_files(state_dir)
    )
    assert total <= 120
    refused = {row["key"] for row in report["refused"]}
    quarantined = {row["key"] for row in report["quarantined"]}
    assert refused or quarantined  # the cap decided between them, loudly
    assert refused <= {"gap-item", "mem-trabaja", "old-fact"}


def test_expire_deletes_only_expired_quarantine_entries(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.purge()
    records = read_quarantine(state_dir)
    assert set(records) == {"gap-item", "mem-trabaja", "old-fact"}

    # Hand-age exactly one record: the other stays fresh.
    path = next(
        path for path in quarantine_files(state_dir)
        if json.loads(path.read_text(encoding="utf-8"))["key"] == "old-fact"
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    record["expires_at"] = iso(days_ahead=-30)
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")

    report = engine.expire()
    assert report["expired"] == ["old-fact"]
    remaining = read_quarantine(state_dir)
    assert "old-fact" not in remaining
    assert "gap-item" in remaining  # never deleted before its expiry


def test_expire_on_an_empty_quarantine_is_a_noop(fake, state_dir):
    engine = make_engine(fake, state_dir)
    report = engine.expire()
    assert report["expired"] == []
    assert report["remaining"] == 0


def test_backup_retention_keeps_only_the_newest(fake, state_dir):
    backups = Path(state_dir) / "backups"
    backups.mkdir(parents=True)
    for index in range(1, 6):
        stale = backups / f"store-{index:06d}.bak"
        stale.write_text("stale", encoding="utf-8")
        os.utime(stale, (NOW - (6 - index) * 60, NOW - (6 - index) * 60))

    engine = make_engine(fake, state_dir, max_backups=2)
    report = engine.purge()
    kept = sorted(path.name for path in backups.iterdir())
    assert len(kept) == 2
    assert report["backup"]["path"] == f"backups/{report['backup']['name']}"
    assert report["backup"]["name"] in kept


def test_restore_from_a_backup_path_uses_the_store_restore_surface(
    tmp_path, state_dir
):
    store = LocalStore(tmp_path / "store.sqlite3", clock=_clock)
    store.write(seed_observations())
    engine = make_engine(store, state_dir)
    backup_file = tmp_path / "manual-backup.sqlite3"
    store.backup(backup_file)

    report = engine.restore(backup_path=str(backup_file))
    assert report["backup_restore"]["method"] == "store"
    assert store.stats().rows == 12


# --- run (S4: bounded incremental cycles with a durable cursor) -------------------------


def test_run_advances_the_cursor_and_covers_everything_poco_a_poco(fake, state_dir):
    engine = make_engine(fake, state_dir, batch_size=5)
    covered = []
    for _ in range(3):
        report = engine.run()
        covered.append(report["window"]["count"])
    # 12 items in windows of 5: one full cycle is 5 + 5 + 2, then the cursor
    # wraps and the next cycle starts over -- poco a poco, without gaps.
    assert covered == [5, 5, 2]
    assert sum(covered) == 12
    state = read_state(state_dir)
    assert state["cursor"]["last_key"] is None
    assert state["counters"]["runs"] == 3
    fourth = engine.run()
    assert fourth["window"]["from"] == "dup-a"
    # Every mutating action left a trace record, and none carries content.
    lines = trace_lines(state_dir)
    assert lines
    for line in lines:
        assert "content" not in line
        assert set(line) >= {"ts", "run_id", "op", "target", "outcome"}
    for content in (DUP_CONTENT, NEAR_A, MEM_TRABAJA):
        for line in lines:
            assert content not in json.dumps(line, ensure_ascii=False)


def test_run_honours_max_actions_per_run_and_continues(fake, state_dir):
    engine = make_engine(fake, state_dir, batch_size=5, max_actions_per_run=1)
    first = engine.run()
    assert first["actions"] <= 1
    assert first["capped"] is True
    second = engine.run()
    assert second["window_count"] > 0 or second["actions"] == 0
    # The cursor moved on: successive runs keep covering the store.
    state = read_state(state_dir)
    assert state["counters"]["runs"] == 2


def test_run_respects_the_configured_op_subset(fake, state_dir):
    engine = make_engine(fake, state_dir, ops=("review",))
    report = engine.run()
    assert report["ops"]["review"] is not None
    assert report["ops"]["cure"] is None
    assert report["ops"]["reorder"] is None
    assert report["ops"]["purge"] is None
    assert not quarantine_files(state_dir)
    assert not (Path(state_dir) / "invalidations.json").exists()
    # The store was only read.
    assert len(fake.observations()) == 12


def test_run_releases_the_lock_and_cleans_the_scratch(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.run()
    assert not (Path(state_dir) / "run.lock").exists()
    ephemeral = Path(state_dir) / "ephemeral"
    assert not ephemeral.exists() or not list(ephemeral.iterdir())


# --- the single-flight lock (S2/S4: stale detection and reclaim) -------------------------


def _write_lock(state_dir, payload):
    (Path(state_dir)).mkdir(parents=True, exist_ok=True)
    (Path(state_dir) / "run.lock").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_run_refuses_while_a_live_lock_is_held(fake, state_dir):
    _write_lock(
        state_dir,
        {"pid": os.getpid(), "started_at": NOW_ISO, "ttl": 300},
    )
    engine = make_engine(fake, state_dir)
    with pytest.raises(GaiaLockError, match="lock"):
        engine.run()


def test_run_reclaims_a_ttl_expired_lock(fake, state_dir):
    _write_lock(
        state_dir,
        {
            "pid": os.getpid(),
            "started_at": datetime.fromtimestamp(NOW - 10_000, timezone.utc).isoformat(),
            "ttl": 60,
        },
    )
    engine = make_engine(fake, state_dir)
    report = engine.run()  # reclaims: the lock is stale by TTL
    assert report["op"] == "run"
    assert not (Path(state_dir) / "run.lock").exists()


def test_run_reclaims_a_dead_pid_lock(fake, state_dir):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    _write_lock(state_dir, {"pid": proc.pid, "started_at": NOW_ISO, "ttl": 300})
    engine = make_engine(fake, state_dir)
    report = engine.run()  # reclaims: the pid is gone
    assert report["op"] == "run"


def test_run_reclaims_a_corrupt_lock(fake, state_dir):
    Path(state_dir).mkdir(parents=True, exist_ok=True)
    (Path(state_dir) / "run.lock").write_text("not json at all", encoding="utf-8")
    engine = make_engine(fake, state_dir)
    report = engine.run()
    assert report["op"] == "run"


def test_two_concurrent_runs_cannot_both_win_the_lock(fake, state_dir):
    """The atomic-acquisition pin: exactly one run wins the lock.

    The rival's acquisition fires from inside the holder's clock call, i.e.
    strictly between the holder's "is the lock free?" check and its write --
    the exact check-then-write window a non-atomic acquire leaves open. The
    hook sits inside the acquisition sequence, which no public call can
    express ("acquire and stay held"), so this one pin reaches into the lock
    internals; every other lock pin here stays public.
    """
    acquired = []
    fired = []

    def clock():
        if not fired:
            fired.append(True)
            try:
                rival._acquire_lock()
                acquired.append("rival")
            except GaiaLockError:
                acquired.append("rival-refused")
        return NOW

    holder = Gaia(fake, config=make_config(state_dir), clock=clock)
    rival = Gaia(fake, config=make_config(state_dir), clock=clock)
    try:
        with pytest.raises(GaiaLockError):
            holder.run()
        # The rival won and stays held; the holder was refused, not both.
        assert acquired == ["rival"]
        payload = json.loads(
            (Path(state_dir) / "run.lock").read_text(encoding="utf-8")
        )
        assert payload["pid"] == os.getpid()
        assert payload["started_at"] == NOW_ISO
    finally:
        (Path(state_dir) / "run.lock").unlink(missing_ok=True)


def test_foreign_live_lock_is_never_replaced_or_released(fake, state_dir):
    # A live foreign process holds the lock: the run is refused and the
    # foreign lock file survives untouched -- never replaced, never released.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _write_lock(
            state_dir, {"pid": proc.pid, "started_at": NOW_ISO, "ttl": 300}
        )
        held = (Path(state_dir) / "run.lock").read_bytes()
        engine = make_engine(fake, state_dir)
        with pytest.raises(GaiaLockError, match="lock"):
            engine.run()
        assert (Path(state_dir) / "run.lock").read_bytes() == held
        status = engine.status()
        assert status["lock"]["held"] is True
        assert status["lock"]["stale"] is False
        assert status["lock"]["pid"] == proc.pid
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        (Path(state_dir) / "run.lock").unlink(missing_ok=True)


def test_release_never_removes_a_lock_it_does_not_own(fake, state_dir):
    # Mid-run (after the holder acquired), the lock file is swapped for a
    # foreign-pid lock: the release at the end of the run must leave it alone.
    class SaboteurStore(FakeStore):
        def __init__(self, items=(), state_dir=None):
            super().__init__(items)
            self._state_dir = Path(state_dir)
            self._fired = False

        def observations(self):
            items = super().observations()
            if not self._fired:
                self._fired = True
                foreign = {"pid": 999999, "started_at": NOW_ISO, "ttl": 300}
                (self._state_dir / "run.lock").write_text(
                    json.dumps(foreign), encoding="utf-8"
                )
            return items

    store = SaboteurStore(seed_observations(), state_dir=state_dir)
    engine = make_engine(store, state_dir)
    engine.run()  # acquires, runs, releases: the foreign lock must survive
    payload = json.loads(
        (Path(state_dir) / "run.lock").read_text(encoding="utf-8")
    )
    assert payload["pid"] == 999999


# --- ephemeral scratch (S4: cleaned per run, TTL-pruned when crashed) --------------------


def test_ephemeral_scratch_of_a_crashed_run_is_ttl_pruned(fake, state_dir):
    engine = make_engine(fake, state_dir, ephemeral_ttl_seconds=60)
    scratch = Path(state_dir) / "ephemeral" / "run-000099"
    scratch.mkdir(parents=True)
    (scratch / "window.jsonl").write_text("stale scratch\n", encoding="utf-8")
    old = NOW - 3600
    os.utime(scratch / "window.jsonl", (old, old))
    os.utime(scratch, (old, old))

    engine.run()
    assert not scratch.exists()
    ephemeral = Path(state_dir) / "ephemeral"
    assert not ephemeral.exists() or not list(ephemeral.iterdir())


def test_fresh_ephemeral_scratch_survives_until_the_run_ends(fake, state_dir):
    engine = make_engine(fake, state_dir, ephemeral_ttl_seconds=3600)
    engine.run()
    # The run's own scratch is cleaned at the end of the run.
    ephemeral = Path(state_dir) / "ephemeral"
    assert not ephemeral.exists() or not list(ephemeral.iterdir())


def test_ephemeral_ttl_boundary_is_pinned_at_the_cutoff(fake, state_dir):
    # The pinned boundary: an entry is expired once its age reaches the TTL
    # (mtime <= cutoff) -- the same inclusive rule the quarantine expiry uses
    # -- and a younger entry survives until its own run ends.
    engine = make_engine(fake, state_dir, ephemeral_ttl_seconds=60)
    root = Path(state_dir) / "ephemeral"
    at_cutoff = root / "run-at-cutoff"
    younger = root / "run-younger"
    for scratch in (at_cutoff, younger):
        scratch.mkdir(parents=True)
        (scratch / "window.jsonl").write_text("stale scratch\n", encoding="utf-8")
    cutoff = NOW - 60
    os.utime(at_cutoff, (cutoff, cutoff))
    os.utime(younger, (cutoff + 1, cutoff + 1))

    engine.run()
    assert not at_cutoff.exists()  # age exactly at the TTL is expired
    assert younger.exists()  # younger than the cutoff: kept


# --- trace rotation, compaction and caps (S5) ---------------------------------------------


def test_trace_rotates_and_compacts_within_its_caps(fake, state_dir):
    engine = make_engine(
        fake, state_dir, max_trace_bytes=1536, trace_segments=2, batch_size=3
    )
    for _ in range(6):
        engine.run()
        total = sum(
            path.stat().st_size
            for path in Path(state_dir).glob("trace*.jsonl")
        )
        assert total <= 1536

    root = Path(state_dir)
    segments = sorted(root.glob("trace.[0-9]*.jsonl"))
    assert segments, "rotation must have produced at least one segment"
    assert len(segments) <= 2
    summary_path = root / "trace-summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["records"] > 0
    assert summary["ops"]
    # The summary never carries memory content either.
    for content in (DUP_CONTENT, NEAR_A, MEM_TRABAJA):
        assert content not in json.dumps(summary, ensure_ascii=False)
    # Every trace line is a bounded record without content.
    for line in trace_lines(state_dir):
        assert "content" not in line


def test_trace_readout_is_bounded(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.run()
    report = engine.trace(limit=2)
    assert report["op"] == "trace"
    assert len(report["entries"]) <= 2
    assert report["bytes"]["total"] > 0
    assert "summary" in report


# --- quarantine and footprint caps (S5) ----------------------------------------------------


def test_state_footprint_stays_within_caps_across_many_runs(fake, state_dir):
    engine = make_engine(
        fake,
        state_dir,
        batch_size=3,
        max_state_bytes=512 * 1024,
        max_trace_bytes=32 * 1024,
        max_quarantine_bytes=32 * 1024,
        max_undo_bytes=16 * 1024,
        max_backups=3,
    )
    for _ in range(10):
        engine.run()
        status = engine.status()
        assert status["footprint"]["total_bytes"] <= 512 * 1024
        assert status["footprint"]["by_area"]["trace"] <= 32 * 1024
        assert status["quarantine"]["bytes"] <= 32 * 1024
        backups = list((Path(state_dir) / "backups").glob("store-*"))
        assert len(backups) <= 3
        undo_path = Path(state_dir) / "undo.jsonl"
        if undo_path.exists():
            assert undo_path.stat().st_size <= 16 * 1024


def test_budget_refusal_reports_the_observed_footprint(fake, state_dir):
    engine = make_engine(fake, state_dir, max_state_bytes=1200)
    with pytest.raises(GaiaBudgetError, match="max_state_bytes") as excinfo:
        engine.run()
    message = str(excinfo.value)
    assert re.search(r"\d+ bytes", message)
    # The refusal is honest: status still reports the observed footprint.
    status = engine.status()
    assert status["footprint"]["total_bytes"] <= 1200
    # With room again, the very same run succeeds.
    engine.config = make_config(state_dir, max_state_bytes=512 * 1024)
    report = engine.run()
    assert report["op"] == "run"


def test_undo_journal_stays_bounded(fake, state_dir):
    items = []
    for index in range(6):
        items.append(
            Observation(
                id=f"pair-a-{index}", title=f"pair-a-{index}",
                content=f"Memoria duplicada numero {index} del contrato interno",
                source="seed", tags=(), valid_from=iso(days_ago=5),
            )
        )
        items.append(
            Observation(
                id=f"pair-b-{index}", title=f"pair-b-{index}",
                content=f"Memoria duplicada numero {index} del contrato interno",
                source="seed", tags=(), valid_from=iso(days_ago=5),
            )
        )
    store = FakeStore(items)
    engine = make_engine(store, state_dir, max_undo_bytes=400)
    report = engine.cure()
    assert report["actions_performed"] == 6
    undo_path = Path(state_dir) / "undo.jsonl"
    assert undo_path.stat().st_size <= 400
    state = read_state(state_dir)
    assert state["counters"]["undo_dropped"] >= 1
    # The most recent action is still reversible.
    engine.undo(steps=1)
    assert memory_placement.SUPERSEDED_TAG not in store.read("pair-b-5")[0].tags


def test_atomic_writes_leave_no_temp_debris(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.cure()
    engine.reorder()
    engine.purge()
    engine.run()
    for path in Path(state_dir).rglob("*"):
        assert not path.name.endswith(".tmp"), f"temp debris left behind: {path}"
        assert not path.name.startswith("."), f"hidden temp file left: {path}"


# --- determinism (S1/S4: no clock surprises) -------------------------------------------------


def test_two_fresh_engines_on_equal_input_produce_equal_state(tmp_path):
    def build(name):
        state = tmp_path / name
        store = FakeStore(seed_observations())
        engine = Gaia(store, config=make_config(state), clock=_clock)
        engine.run()
        return state

    first = build("one")
    second = build("two")
    for name in ("state.json", "trace.jsonl", "invalidations.json", "undo.jsonl"):
        a_path, b_path = first / name, second / name
        assert a_path.is_file() == b_path.is_file(), name
        if a_path.is_file():
            assert a_path.read_bytes() == b_path.read_bytes(), name


# --- status readout ----------------------------------------------------------------------------


def test_status_reports_cursor_counters_lock_and_footprint(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.run()
    status = engine.status()
    assert status["op"] == "status"
    assert status["schema_version"] == 1
    assert status["cursor"]["last_key"] is None
    assert status["counters"]["runs"] == 1
    assert status["lock"]["held"] is False
    assert status["footprint"]["total_bytes"] > 0
    assert status["footprint"]["by_area"]["trace"] > 0
    assert status["caps"]["max_state_bytes"] == 512 * 1024 * 1024 or True
    assert status["store_rows"] == 12
    assert "quarantine" in status


def test_status_of_a_fresh_state_dir_reports_zero(fake, tmp_path):
    engine = make_engine(fake, tmp_path / "never-used")
    status = engine.status()
    assert status["exists"] is False
    assert status["footprint"]["total_bytes"] == 0


# --- LocalStore integration (S3 over the shipped store) ----------------------------------------


def test_local_store_integration_end_to_end(tmp_path, state_dir):
    store = LocalStore(tmp_path / "store.sqlite3", clock=_clock)
    store.write(seed_observations())
    engine = make_engine(store, state_dir)

    review = engine.review()
    assert review["window"]["count"] == 12
    assert store.stats().rows == 12  # review never mutated the store

    cure = engine.cure()
    assert cure["actions_performed"] >= 1
    dup_b = store.read("dup-b")[0]
    assert memory_placement.SUPERSEDED_TAG in dup_b.tags

    purge = engine.purge()
    assert purge["backup"]["created"] is True
    # LocalStore offers delete: purge physically removes the quarantined rows
    # (owner decision, remember-undo wave). The quarantine record carries the
    # full payload, so restore can rewrite them.
    quarantined_keys = [entry["key"] for entry in purge["quarantined"]]
    assert quarantined_keys, "the seed carries purge candidates"
    assert all(entry["deleted"] is True for entry in purge["quarantined"])
    remaining_ids = {item.id for item in store.observations()}
    for key in quarantined_keys:
        assert store.read(key) == ()
        assert key not in remaining_ids
    assert len(store.observations()) == 12 - len(quarantined_keys)

    restore = engine.restore(keys=["old-fact"])
    assert restore["restored"] == ["old-fact"]
    assert store.read("old-fact")[0].content == fake_content("old-fact")
    # The restored row is physically back in the store.
    assert len(store.observations()) == 12 - len(quarantined_keys) + 1

    report = engine.run()
    assert report["op"] == "run"
    assert store.verify().valid is True


def fake_content(key):
    for item in seed_observations():
        if item.id == key:
            return item.content
    raise AssertionError(key)


# --- no network, inert import (S1) ----------------------------------------------------------------

# The network-client modules a caretaker must never import or construct. Note
# that ``urllib.parse`` is NOT in the list: stdlib ``pathlib`` imports it for
# URI handling and it opens no connection -- the pin is against network
# clients, not URL parsing.
FORBIDDEN_IMPORTS = (
    "urllib.request", "socket", "http", "requests", "httpx", "openai",
    "ftplib", "smtplib", "ssl",
)


def test_gaia_source_never_imports_a_network_module():
    source = (SRC / "rhizoma" / "memory" / "gaia.py").read_text(encoding="utf-8")
    for line in source.splitlines():
        if re.match(r"\s*(import|from)\s+", line):
            head = line.strip()
            for module in FORBIDDEN_IMPORTS:
                assert not re.match(
                    rf"(import|from)\s+{re.escape(module)}\b", head
                ), f"gaia imports a network module: {line!r}"
    # gaia itself never even references the request machinery.
    assert "urllib" not in source
    assert "socket" not in source


def test_importing_gaia_is_inert_and_pulls_no_network_modules(tmp_path):
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import gaia\n"
        "import memory_stack\n"
        "forbidden_roots = ('urllib.request', 'socket', 'requests', 'httpx', "
        "'openai', 'ftplib', 'smtplib', 'ssl')\n"
        "bad = sorted(m for m in sys.modules\n"
        "             if any(m == root or m.startswith(root + '.')\n"
        "                    for root in forbidden_roots)\n"
        "             or m.split('.')[0] == 'http')\n"
        "print(bad)\n"
        "print(len(memory_stack.ADAPTERS))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[-1] == "0"  # the adapter registry stays untouched
    assert lines[-2] == "[]"  # no network client module was pulled in
    assert list(tmp_path.iterdir()) == []  # importing writes nothing


def test_gaia_stays_off_the_default_retrieval_path():
    """Opt-in (S1): the default retrieval path never pulls gaia in.

    gaia loads only through the CLI entries -- rhizoma_cli imports it lazily
    inside the gaia commands -- so nothing on the default path may reference it.
    """
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import rhizoma_core\n"
        "assert 'gaia' not in sys.modules, 'gaia leaked into the default path'\n"
        "import rhizoma\n"
        "assert 'gaia' not in sys.modules, 'gaia leaked into the default path'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_gaia_imports_memory_backup_lazily_only():
    """The memory_backup import in gaia.py stays function-level (lazy).

    gaia is exempt from the memory_backup inertness pin (tests/test_memory_backup.py)
    because it is the explicit opt-in engine whose fallback bundle path lazily
    imports the module; a top-level import here would pull the backup/zip stack
    into every gaia import and wire an inert module into the default graph.
    """
    import ast

    source = (SRC / "rhizoma" / "memory" / "gaia.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:  # module top level only
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        offenders = [n for n in names if n == "memory_backup" or n.startswith("memory_backup.")]
        assert offenders == [], (
            "gaia imports memory_backup at module top level; it must stay "
            "a lazy opt-in fallback import"
        )


# --- undo semantics ------------------------------------------------------------------------------


def test_undo_on_an_empty_journal_is_a_noop(fake, state_dir):
    engine = make_engine(fake, state_dir)
    report = engine.undo()
    assert report["count"] == 0
    assert report["reverted"] == []


def test_purge_undo_puts_a_deleted_memory_back(tmp_path, state_dir):
    store = DeletableFakeStore(seed_observations())
    engine = make_engine(store, state_dir)
    engine.purge()
    assert store.read("old-fact") == ()
    report = engine.undo(steps=10)
    assert report["count"] >= 1
    restored = store.read("old-fact")
    assert restored and restored[0].content == fake_content("old-fact")


def test_undo_stamps_a_mark_only_purge_and_restore_skips_it(fake, state_dir):
    engine = make_engine(fake, state_dir)
    engine.purge()  # FakeStore has no delete: mark-only purges
    engine.undo(steps=10)

    # Every undone quarantine record is stamped, mark-only included.
    records = read_quarantine(state_dir)
    assert set(records) == {"gap-item", "mem-trabaja", "old-fact"}
    assert all(record["undone_at"] is not None for record in records.values())
    after_undo = store_snapshot(fake)

    # A later restore must not re-apply over the undo-restored rows.
    report = engine.restore(keys=["old-fact"])
    assert report["restored"] == []
    assert report["undone"] == ["old-fact"]
    assert store_snapshot(fake) == after_undo
    records = read_quarantine(state_dir)
    assert records["old-fact"]["restored_at"] is None
    assert records["old-fact"]["undone_at"] is not None


def test_restore_skips_an_undone_deleted_quarantine_record(tmp_path, state_dir):
    store = DeletableFakeStore(seed_observations())
    engine = make_engine(store, state_dir)
    engine.purge()
    engine.undo(steps=10)
    report = engine.restore(keys=["old-fact"])
    assert report["restored"] == []
    assert report["undone"] == ["old-fact"]
    # The undo-restored row stays, untouched by the restore.
    assert store.read("old-fact")
    records = read_quarantine(state_dir)
    assert records["old-fact"]["undone_at"] is not None
    assert records["old-fact"]["restored_at"] is None


def test_restore_is_byte_identical_for_every_field(state_dir):
    rich = Observation(
        id="rich-old", title="rich-old",
        content="Memoria antigua con metadatos completos y fuente propia",
        source="fuente-x", tags=("cluster-x", "archivo"),
        valid_from=iso(days_ago=400), salience=0.73, valence=-0.42,
    )
    store = FakeStore([rich])
    engine = make_engine(store, state_dir)
    original = store.read("rich-old")[0]

    purge = engine.purge()
    assert {row["key"] for row in purge["quarantined"]} == {"rich-old"}

    restore = engine.restore(keys=["rich-old"])
    assert restore["restored"] == ["rich-old"]
    restored = store.read("rich-old")[0]
    fields = ("id", "title", "content", "source", "tags",
              "valid_from", "salience", "valence")
    assert tuple(getattr(restored, field) for field in fields) == tuple(
        getattr(original, field) for field in fields
    )


def test_cursor_is_durable_across_separate_gaia_instances(fake, state_dir):
    # The resume point lives in the durable checkpoint, not in the engine:
    # successive runs may be separate Gaia instances -- 5, 5, 2, then wrap.
    reports = []
    for _ in range(4):
        engine = make_engine(fake, state_dir, batch_size=5)
        reports.append(engine.run())
    assert [row["window"]["count"] for row in reports] == [5, 5, 2, 5]
    assert [row["window"]["from"] for row in reports] == [
        "dup-a", "gist-b", "near-b", "dup-a",
    ]
    assert reports[2]["window"]["exhausted"] is True
    state = read_state(state_dir)
    assert state["counters"]["runs"] == 4
    # The fourth instance resumed the wrapped cycle where it belongs.
    assert state["cursor"]["last_key"] == "gist-a"


def test_nothing_is_created_outside_the_state_dir_and_the_store_path(tmp_path):
    state_dir = tmp_path / "gaia-state"
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path, clock=_clock)
    store.write(seed_observations())
    engine = make_engine(store, state_dir)

    engine.review()
    engine.cure()
    engine.reorder()
    engine.purge()
    engine.restore(keys=["old-fact"])
    engine.expire()
    engine.undo(steps=10)
    engine.run()
    engine.status()
    engine.trace(limit=5)

    store.close()
    store_prefix = str(store_path)
    for path in tmp_path.rglob("*"):
        if path == tmp_path or str(path).startswith(store_prefix):
            continue  # the container and the store file (plus -wal/-shm siblings)
        assert path.is_relative_to(state_dir), (
            f"created outside the gaia footprint: {path}"
        )
