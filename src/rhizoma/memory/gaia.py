"""Gaia — the opt-in symbolic memory caretaker (Mother Earth).

Spec: ``odd/tasks/gaia.md`` G1 -- S1 (a provisionable, opt-in agent: nothing
here runs on a default path, deterministic operation works with no API key and
no network, and the model path is an injected hook only), S3 (the caretaker
operations -- review, cure, reorder, purge, restore -- composed from the
shipped deterministic building blocks, reversible wherever the block allows),
S4 (bounded incremental processing: a durable cursor so successive runs cover
everything ``poco a poco``, ephemeral per-run scratch, and a bounded long-term
trace of its own actions that never copies memory content), S5 (hard disk caps
on every Gaia artifact, enforced by code -- compact, rotate, prune or refuse,
never silently grow).

What this module is: the caretaker the maintenance primitives were waiting
for. ``dedup``, ``contradiction``, ``memory_retention``, ``memory_placement``
(with its ledger and ``revert_plan``), ``memory_backup``, ``local_store`` and
``telemetry`` already ship as inert, tested surfaces; this module composes
their decisions into one incremental maintenance cycle and never re-implements
any of them. It is explicit maintenance only: a host constructs ``Gaia(store,
config=...)`` when it wants the caretaker, and no default path imports it.

The public API:

* ``GaiaConfig`` -- the explicit-default configuration: state dir, store path,
  ``batch_size`` (50), ``max_actions_per_run`` (200) and the caps (state,
  trace, quarantine, backups, undo journal, ephemeral TTL, lock TTL,
  retention/dedup thresholds, the run op subset).
* ``Gaia(store, *, config=None, clock=None, complete=None)`` -- the caretaker
  over any structural store (``observations()``, ``read(key)``, ``write(items)``,
  as ``local_store.LocalStore`` offers; the optional ``delete(key)`` verb
  decides whether purge physically removes a row or marks it). ``complete`` is
  the optional model hook, injected only, in the ``memory_placement_model``
  style: used only when supplied, validated, and mapped to the deterministic
  planner on any error, unparseable output or invalid plan. This module never
  constructs a network client -- the caller owns provider config and
  ``localOnly``.
* ``review()`` -- the read-only findings pass (duplicates, contradiction
  candidates, low-retention candidates, metadata gaps) over a bounded window;
  it never mutates the store and advances the resumable cursor.
* ``cure()`` -- the safe deterministic cleanups: duplicate groups collapse by
  superseding the suppressed members (S23(b): marked, never deleted, via
  ``memory_placement.SUPERSEDED_TAG``), and binding contradiction verdicts
  (``contradiction.decide`` -> ``invalidations_from_decisions``) are recorded in
  the invalidation sidecar. Every pre-state lands in the bounded undo journal.
* ``reorder()`` -- recompute importance (``memory_retention`` scores) and apply
  the ``memory_placement`` plan (gist merges, retention evictions) through
  ``apply_plan``'s JSONL ledger; reversible through ``revert_plan``.
* ``purge()`` -- move candidates (low retention, superseded) to the quarantine
  with an optional pre-purge backup (the store's own backup surface, else a
  ``memory_backup`` bundle), capped by retention; physical deletion only when
  the store offers ``delete``, otherwise an archived mark. Never irreversible
  by default.
* ``restore(keys=None, *, backup_path=None)`` -- quarantine records back into
  the store (and a backup file through the store's restore surface or
  ``memory_backup.restore_backup``), atomically and idempotently; records
  whose purge was undone are skipped, never re-applied over the undo-restored
  row.
* ``expire()`` -- permanently delete ONLY expired quarantine entries, and only
  when explicitly invoked.
* ``undo(steps=1)`` -- replay the inverse of the most recent journal entries.
* ``run()`` -- one bounded incremental cycle (review -> cure -> reorder ->
  purge as configured) over at most ``batch_size`` items and
  ``max_actions_per_run`` mutating actions, advancing and persisting the cursor.
* ``status()`` / ``trace(limit)`` -- bounded readouts with the observed
  footprint bytes.

State layout under ``state_dir`` (all writes atomic -- temp sibling plus
``os.replace``): ``state.json`` (versioned checkpoint: schema version, cursor,
last-run summary, counters), ``run.lock`` (single-flight lock with atomic
exclusive create, PID/TTL stale detection and reclaim), ``ephemeral/<run_id>/``
(per-run scratch, cleaned at run end, TTL-pruned when a run crashed: an entry
is expired once its age reaches the TTL, ``mtime <= cutoff``), ``trace.jsonl``
plus rotated segments
bounded by ``trace_segments`` and ``max_trace_bytes`` (the oldest segment is
compacted into a bounded ``trace-summary.json`` of counts and last ops -- never
memory content), ``quarantine/`` records ``{key, content, reason, created_at,
expires_at}`` bounded by ``max_quarantine_bytes``, ``backups/`` with a retention
cap, ``undo.jsonl`` (bounded undo journal), ``placement_ledger.jsonl`` (the
shipped apply/revert ledger) and ``invalidations.json`` (the shipped
contradiction sidecar). Every artifact has a hard cap; a run refuses to grow
past the total ``max_state_bytes`` budget and reports the observed footprint
instead of silently consuming disk.

The clock is injectable (any zero-argument callable returning POSIX seconds,
``time.time`` by default), so tests pin time and two engines on equal input
produce byte-identical state. Stdlib only; ``dependencies = []`` stays.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, is_dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import rhizoma.memory.contradiction as contradiction
import rhizoma.core.dedup as dedup
import rhizoma.memory.memory_placement as memory_placement
import rhizoma.memory.memory_retention as memory_retention
from rhizoma.memory.memory_stack import Observation

__all__ = [
    "DEFAULT_STATE_DIR",
    "DEFAULT_STORE_PATH",
    "FALLBACK_INVALID_PLAN",
    "FALLBACK_PROVIDER_ERROR",
    "FALLBACK_UNPARSEABLE_OUTPUT",
    "RUN_OPS",
    "STATE_SCHEMA_VERSION",
    "Gaia",
    "GaiaBudgetError",
    "GaiaConfig",
    "GaiaError",
    "GaiaLockError",
]

# The checkpoint document version: an unknown version refuses loudly.
STATE_SCHEMA_VERSION: int = 1

# The canonical cycle order; ``GaiaConfig.ops`` selects the subset.
RUN_OPS: Tuple[str, ...] = ("review", "cure", "reorder", "purge")

DEFAULT_STATE_DIR: str = "~/.local/share/rhizoma/gaia"
DEFAULT_STORE_PATH: str = "~/.local/share/rhizoma/store.sqlite3"

# The deterministic fallback reasons of the optional model hook.
FALLBACK_PROVIDER_ERROR: str = "provider_error"
FALLBACK_UNPARSEABLE_OUTPUT: str = "unparseable_output"
FALLBACK_INVALID_PLAN: str = "invalid_plan"

# The bounded shape of the trace summary's tail.
TRACE_SUMMARY_MAX_OPS: int = 20

# A conservative per-entry estimate for the placement ledger reservation.
LEDGER_LINE_ESTIMATE_BYTES: int = 1024

# The bounded retry budget of the exclusive lock create: a stale reclaim may
# race another process; after the budget the single-flight refusal stands.
_LOCK_ACQUIRE_ATTEMPTS: int = 3


class GaiaError(Exception):
    """The Gaia error base: every refusal carries an exact, reportable message."""


class GaiaLockError(GaiaError):
    """The single-flight refusal: a live run already holds the lock."""


class GaiaBudgetError(GaiaError):
    """The disk-budget refusal: a write would grow past a configured cap."""


# --- instants and small helpers ---------------------------------------------------------


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _parse_instant(value: Any) -> Optional[float]:
    """A POSIX number or an ISO-8601 instant, as seconds; ``None`` otherwise."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _require_tz_aware_instant(value: Any) -> Optional[str]:
    """The value when it is a timezone-aware ISO instant, else ``None``.

    The retention surface's documented handling: an instant without a timezone
    is no evidence instant, never a second reading of a date.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return value if parsed.tzinfo is not None else None


def _obs_mapping(observation: Observation) -> Dict[str, Any]:
    """One observation as the JSON-safe payload shape the journal and plan use."""
    return {
        "id": observation.id,
        "title": observation.title,
        "content": observation.content,
        "source": observation.source,
        "tags": list(observation.tags),
        "valid_from": observation.valid_from,
        "salience": observation.salience,
        "valence": observation.valence,
    }


def _observation_from_mapping(payload: Mapping[str, Any]) -> Observation:
    """The journal payload as an ``Observation`` (the shipped validation runs)."""
    return Observation(
        id=payload["id"],
        title=payload.get("title", payload["id"]),
        content=payload["content"],
        source=payload.get("source", ""),
        tags=tuple(payload.get("tags", ())),
        valid_from=payload.get("valid_from"),
        salience=payload.get("salience", 0.0),
        valence=payload.get("valence", 0.0),
    )


def _record_from_observation(observation: Observation) -> Dict[str, Any]:
    """One observation as a ``plan_placement`` record mapping.

    The layer is ``long_term`` -- the current layer the shipped planner reads
    as durable, so the reconciliation reflection pass does not fire over a
    caretaker batch: the plan decides through the schema gists and the
    retention policy only.
    """
    return {
        "id": observation.id,
        "title": observation.title,
        "content": observation.content,
        "source": observation.source,
        "tags": list(observation.tags),
        "valid_from": observation.valid_from,
        "salience": observation.salience,
        "valence": observation.valence,
        "layer": memory_placement.DEFAULT_TARGET_LAYER,
        "kind": "episode",
    }


class _CollapsedLayerStore:
    """The structural layered view ``apply_plan``/``revert_plan`` expect.

    Gaia's store is single-key (``local_store.LocalStore``'s shape), so every
    layer collapses onto the store's own key space: a promote/merge/evict
    destination write is an in-place rewrite of the same row. ``evict`` is
    therefore a documented no-op -- relocating onto the same key already left
    exactly one copy -- which keeps ``revert_plan``'s relocation replay correct
    (it writes the before-state back to the source, the one row that exists).
    """

    def __init__(self, store: Any) -> None:
        self._store = store

    def read(self, layer: str, key: str):
        return self._store.read(key)

    def write(self, layer: str, items: Iterable):
        return self._store.write(items)

    def evict(self, layer: str, keys: Iterable):
        return 0


# --- the configuration --------------------------------------------------------------------


@dataclass(frozen=True)
class GaiaConfig:
    """The explicit-default caretaker configuration (G1, S1/S5).

    Every cap is enforced by code; every threshold is a stated prior, not a
    fitted parameter. ``store_path`` names the conventional default store
    location for host wiring -- the engine itself is given the store object.
    """

    state_dir: str = DEFAULT_STATE_DIR
    store_path: str = DEFAULT_STORE_PATH
    batch_size: int = 50
    max_actions_per_run: int = 200
    max_state_bytes: int = 64 * 1024 * 1024
    max_trace_bytes: int = 512 * 1024
    trace_segments: int = 4
    max_quarantine_bytes: int = 8 * 1024 * 1024
    quarantine_ttl_days: int = 90
    max_backups: int = 5
    max_undo_bytes: int = 256 * 1024
    ephemeral_ttl_seconds: int = 3600
    lock_ttl_seconds: int = 300
    retention_threshold: float = 0.5
    dedup_threshold: float = 0.8
    placement_min_support: int = 2
    ops: Tuple[str, ...] = RUN_OPS

    def __post_init__(self) -> None:
        for field in ("state_dir", "store_path"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"gaia config {field} must be a non-empty string, got {value!r}"
                )
        object.__setattr__(self, "state_dir", self.state_dir.strip())
        object.__setattr__(self, "store_path", self.store_path.strip())
        for field in (
            "batch_size",
            "max_actions_per_run",
            "max_state_bytes",
            "max_trace_bytes",
            "trace_segments",
            "max_quarantine_bytes",
            "max_undo_bytes",
            "lock_ttl_seconds",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"gaia config {field} must be a positive integer, got {value!r}"
                )
        for field in ("max_backups", "quarantine_ttl_days", "ephemeral_ttl_seconds",
                      "placement_min_support"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"gaia config {field} must be a non-negative integer, "
                    f"got {value!r}"
                )
        threshold = self.retention_threshold
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or threshold < 0.0
            or threshold > 1.0
        ):
            raise ValueError(
                "gaia config retention_threshold must be a finite number within "
                f"[0.0, 1.0], got {threshold!r}"
            )
        dedup_threshold = self.dedup_threshold
        if (
            isinstance(dedup_threshold, bool)
            or not isinstance(dedup_threshold, (int, float))
            or not math.isfinite(dedup_threshold)
            or dedup_threshold <= 0.0
            or dedup_threshold > 1.0
        ):
            raise ValueError(
                "gaia config dedup_threshold must be a finite number within "
                f"(0.0, 1.0], got {dedup_threshold!r}"
            )
        ops = self.ops
        if isinstance(ops, (str, bytes)) or not hasattr(ops, "__iter__"):
            raise ValueError(f"gaia config ops must be a sequence, got {ops!r}")
        ops = tuple(ops)
        for op in ops:
            if op not in RUN_OPS:
                known = ", ".join(RUN_OPS)
                raise ValueError(
                    f"gaia config ops carries unknown operation {op!r}; "
                    f"expected one of {known}"
                )
        object.__setattr__(self, "ops", ops)


# --- the caretaker ------------------------------------------------------------------------


class Gaia:
    """The memory caretaker over one structural store.

    Constructing the caretaker writes nothing; every operation acquires the
    single-flight lock, works on a bounded window from the durable cursor,
    records its actions in the bounded trace, and releases the lock. The clock
    and the optional ``complete`` hook are injected; nothing here reads the
    environment for provider config and nothing here opens a network connection.
    """

    def __init__(
        self,
        store: Any,
        *,
        config: Optional[GaiaConfig] = None,
        clock: Optional[Callable[[], float]] = None,
        complete: Optional[Callable[[str], str]] = None,
    ) -> None:
        if not callable(getattr(store, "observations", None)) or not callable(
            getattr(store, "read", None)
        ) or not callable(getattr(store, "write", None)):
            raise ValueError(
                "gaia store must offer the structural surface "
                "observations(), read(key) and write(items)"
            )
        if complete is not None and not callable(complete):
            raise ValueError(
                "gaia complete hook must be a callable or None, got "
                f"{type(complete).__name__}"
            )
        if clock is not None and not callable(clock):
            raise ValueError("gaia clock must be a callable")
        self.store = store
        self.config = config if config is not None else GaiaConfig()
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._complete = complete

    # --- paths ---------------------------------------------------------------------

    @property
    def root(self) -> Path:
        return Path(self.config.state_dir).expanduser()

    @property
    def state_file(self) -> Path:
        return self.root / "state.json"

    @property
    def lock_file(self) -> Path:
        return self.root / "run.lock"

    @property
    def ephemeral_dir(self) -> Path:
        return self.root / "ephemeral"

    @property
    def trace_file(self) -> Path:
        return self.root / "trace.jsonl"

    @property
    def trace_summary_file(self) -> Path:
        return self.root / "trace-summary.json"

    @property
    def quarantine_dir(self) -> Path:
        return self.root / "quarantine"

    @property
    def backups_dir(self) -> Path:
        return self.root / "backups"

    @property
    def undo_file(self) -> Path:
        return self.root / "undo.jsonl"

    @property
    def ledger_file(self) -> Path:
        return self.root / "placement_ledger.jsonl"

    @property
    def invalidations_file(self) -> Path:
        return self.root / "invalidations.json"

    def _segment(self, index: int) -> Path:
        return self.root / f"trace.{index}.jsonl"

    def _segments(self) -> List[Path]:
        return [self._segment(index) for index in range(self.config.trace_segments)]

    # --- atomic writes and the budget -------------------------------------------------

    def _atomic_write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temp.write_bytes(data)
            os.replace(temp, path)
        except BaseException:
            try:
                os.unlink(temp)
            except OSError:
                pass
            raise

    def _footprint(self) -> Dict[str, Any]:
        """The observed footprint of the whole state dir, by area and total."""
        by_area: Dict[str, int] = {}
        total = 0
        if not self.root.is_dir():
            return {"by_area": {}, "total_bytes": 0}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            total += size
            area = self._area_of(path)
            by_area[area] = by_area.get(area, 0) + size
        return {"by_area": by_area, "total_bytes": total}

    @staticmethod
    def _area_of(path: Path) -> str:
        name = path.name
        if name == "state.json":
            return "state"
        if name == "run.lock":
            return "lock"
        if name.startswith("trace") or name == "trace-summary.json":
            return "trace"
        if name == "undo.jsonl":
            return "undo"
        if name == "placement_ledger.jsonl":
            return "ledger"
        if name == "invalidations.json":
            return "sidecar"
        top = path.parent.name
        if top in ("quarantine", "backups", "ephemeral", "restored-backups"):
            return top
        return "other"

    def _reserve(self, delta: int, what: str) -> None:
        """Refuse loudly before any write would grow past ``max_state_bytes``."""
        total = self._footprint()["total_bytes"]
        cap = self.config.max_state_bytes
        if total + delta > cap:
            raise GaiaBudgetError(
                f"gaia {what} ({delta} bytes) would grow the state footprint "
                f"from {total} bytes past max_state_bytes {cap}; refusing to "
                "grow (run 'status' for the observed footprint)"
            )

    # --- the checkpoint ------------------------------------------------------------------

    def _default_state(self) -> Dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "cursor": {"last_key": None},
            "last_run": None,
            "counters": {
                "runs": 0,
                "ops": 0,
                "cure_actions": 0,
                "reorder_entries": 0,
                "purged": 0,
                "restored": 0,
                "expired": 0,
                "quarantined": 0,
                "backups": 0,
                "backups_pruned": 0,
                "undo_dropped": 0,
            },
            "placement_ledger_lines": 0,
            "undo_lines": 0,
            "last_reorder": None,
        }

    def _load_state(self) -> Dict[str, Any]:
        if not self.state_file.is_file():
            return self._default_state()
        try:
            payload = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"gaia state file {str(self.state_file)!r} is corrupt: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"gaia state file {str(self.state_file)!r} is corrupt: the "
                "document is not an object"
            )
        version = payload.get("schema_version")
        if version != STATE_SCHEMA_VERSION:
            raise ValueError(
                f"gaia state file has unsupported version {version!r}; this "
                f"build reads version {STATE_SCHEMA_VERSION}"
            )
        state = self._default_state()
        for key in ("cursor", "last_run", "last_reorder"):
            if key in payload:
                state[key] = payload[key]
        counters = payload.get("counters")
        if isinstance(counters, Mapping):
            for key in state["counters"]:
                value = counters.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    state["counters"][key] = value
        for key in ("placement_ledger_lines", "undo_lines"):
            value = payload.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                state[key] = value
        return state

    def _save_state(self, state: Mapping[str, Any], *, check_budget: bool = True) -> None:
        data = (
            json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        if check_budget:
            previous = self.state_file.stat().st_size if self.state_file.is_file() else 0
            delta = max(0, len(data) - previous)
            if delta:
                self._reserve(delta, "state checkpoint")
        self._atomic_write(self.state_file, data)

    # --- the single-flight lock ------------------------------------------------------------

    @staticmethod
    def _pid_alive(pid: Any) -> bool:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def _acquire_lock(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "started_at": _iso(self._clock()),
                "ttl": self.config.lock_ttl_seconds,
            },
            sort_keys=True,
        ).encode("utf-8")
        self._reserve(len(payload), "run lock")
        # Atomic acquisition: exclusive create (O_CREAT|O_EXCL), so two
        # concurrent runs can never both win a check-then-write race. A stale
        # lock (TTL expired, pid gone, or corrupt shape) is reclaimed and the
        # exclusive create retried within the bounded attempt budget.
        for _ in range(_LOCK_ACQUIRE_ATTEMPTS):
            try:
                handle = os.open(
                    self.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                )
            except FileExistsError:
                self._reclaim_stale_lock()
                continue
            try:
                with os.fdopen(handle, "wb") as stream:
                    stream.write(payload)
            except BaseException:
                try:
                    self.lock_file.unlink()
                except OSError:
                    pass
                raise
            return
        raise GaiaLockError(
            "gaia run lock could not be acquired; single-flight refuses "
            "overlapping runs"
        )

    def _reclaim_stale_lock(self) -> None:
        """Unlink the lock when it is stale; refuse when a live run holds it.

        A lock is stale when its TTL expired, its pid is gone, or its shape is
        unknown (corrupt): those are reclaimed. A fresh lock with a live pid
        is held: the single-flight refusal raises instead.
        """
        payload: Any = None
        try:
            payload = json.loads(self.lock_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None  # a corrupt lock is stale: reclaim it
        if isinstance(payload, Mapping):
            started = _parse_instant(payload.get("started_at"))
            ttl = payload.get("ttl")
            ttl = ttl if isinstance(ttl, (int, float)) and not isinstance(
                ttl, bool
            ) and ttl > 0 else self.config.lock_ttl_seconds
            fresh = (
                started is not None
                and (self._clock() - started) < ttl
            )
            if fresh and self._pid_alive(payload.get("pid")):
                raise GaiaLockError(
                    f"gaia run lock is held by pid {payload.get('pid')!r}; "
                    "single-flight refuses overlapping runs"
                )
        try:
            self.lock_file.unlink()
        except FileNotFoundError:
            pass  # the holder already released; the retry re-checks by creating
        except OSError:
            raise

    def _release_lock(self) -> None:
        if self.lock_file.is_file():
            try:
                payload = json.loads(self.lock_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
            if isinstance(payload, Mapping) and payload.get("pid") == os.getpid():
                try:
                    self.lock_file.unlink()
                except OSError:
                    pass

    # --- ephemeral scratch -------------------------------------------------------------------

    def _prune_ephemeral(self) -> None:
        """TTL-prune the scratch of runs that crashed (clock-pinned, deterministic).

        The pinned boundary: an entry is expired once its age reaches the TTL
        (``mtime <= cutoff``), the same inclusive rule the quarantine expiry
        uses; a younger entry survives until its own run ends.
        """
        if not self.ephemeral_dir.is_dir():
            return
        cutoff = self._clock() - self.config.ephemeral_ttl_seconds
        for entry in sorted(self.ephemeral_dir.iterdir()):
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            if mtime <= cutoff:
                try:
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                except OSError:
                    pass

    @staticmethod
    def _clean_scratch(scratch: Path) -> None:
        if scratch.is_dir():
            shutil.rmtree(scratch)

    # --- the bounded window and the cursor ----------------------------------------------------

    def _all_observations(self) -> List[Observation]:
        items = list(self.store.observations())
        return sorted(items, key=lambda item: item.id)

    def _window(self, state: Mapping[str, Any]) -> Tuple[List[Observation], bool]:
        items = self._all_observations()
        last_key = state.get("cursor", {}).get("last_key")
        if isinstance(last_key, str) and last_key:
            items = [item for item in items if item.id > last_key]
        window = items[: self.config.batch_size]
        exhausted = len(items) < self.config.batch_size
        return window, exhausted

    def _advance_cursor(
        self, state: Dict[str, Any], window: List[Observation], exhausted: bool
    ) -> None:
        if exhausted or not window:
            state["cursor"]["last_key"] = None
        else:
            state["cursor"]["last_key"] = window[-1].id

    def _window_report(
        self, window: List[Observation], exhausted: bool
    ) -> Dict[str, Any]:
        return {
            "from": window[0].id if window else None,
            "to": window[-1].id if window else None,
            "count": len(window),
            "exhausted": exhausted,
        }

    # --- retention, invalidations and findings -------------------------------------------------

    def _invalidated_ids(self) -> set:
        entries = contradiction.load_invalidations(self.invalidations_file)
        return {
            entry["id"]
            for entry in entries
            if isinstance(entry.get("id"), str) and entry.get("id")
        }

    def _retention_items(self, window: List[Observation]) -> List[memory_retention.RetentionItem]:
        invalidated = self._invalidated_ids()
        items = []
        for observation in window:
            items.append(
                memory_retention.RetentionItem(
                    id=observation.id,
                    content=observation.content,
                    created_at=_require_tz_aware_instant(observation.valid_from),
                    salience=observation.salience,
                    invalidated=observation.id in invalidated,
                )
            )
        return items

    def _dedup_candidates(self, window: List[Observation]) -> List[Dict[str, Any]]:
        """The dedup pool: content plus the retention score as ``hybrid_score``.

        The shipped ``find_duplicates`` ranks a group's winner by
        ``hybrid_score`` (ties to the earlier candidate), so the most retained
        memory of a duplicate group survives -- one composition of the two
        shipped rules, no re-implementation.
        """
        now_iso = _iso(self._clock())
        candidates = []
        for observation in window:
            item = memory_retention.RetentionItem(
                id=observation.id,
                content=observation.content,
                created_at=_require_tz_aware_instant(observation.valid_from),
                salience=observation.salience,
                invalidated=observation.id in self._invalidated_ids(),
            )
            candidates.append(
                {
                    "id": observation.id,
                    "content": observation.content,
                    "hybrid_score": memory_retention.retention_score(item, now=now_iso),
                }
            )
        return candidates

    def _contradiction_pairs(
        self, window: List[Observation]
    ) -> List[contradiction.EdgeDecision]:
        items = [
            {
                "id": observation.id,
                "content": observation.content,
                "created_at": observation.valid_from,
            }
            for observation in window
        ]
        decisions: List[contradiction.EdgeDecision] = []
        for index, reference in enumerate(items):
            decisions.extend(
                contradiction.decide_against_candidates(
                    reference, items[index + 1 :], now=self._clock()
                )
            )
        return decisions

    def _metadata_gaps(self, window: List[Observation]) -> List[Dict[str, Any]]:
        gaps = []
        for observation in window:
            missing = []
            if not observation.source:
                missing.append("source")
            if not observation.tags:
                missing.append("tags")
            if observation.valid_from is None:
                missing.append("valid_from")
            if missing:
                gaps.append({"id": observation.id, "missing": missing})
        return gaps

    # --- the bounded trace ------------------------------------------------------------------------

    def _trace_budget(self) -> int:
        return max(1, self.config.max_trace_bytes // (self.config.trace_segments + 1))

    def _trace_append(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        size = len(line.encode("utf-8"))
        if size > self.config.max_trace_bytes:
            raise GaiaBudgetError(
                f"gaia trace record of {size} bytes exceeds max_trace_bytes "
                f"{self.config.max_trace_bytes}; refusing to grow"
            )
        self._reserve(size, "trace record")
        if (
            self.trace_file.is_file()
            and self.trace_file.stat().st_size + size > self._trace_budget()
        ):
            self._trace_rotate()
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.trace_file, "a", encoding="utf-8") as handle:
            handle.write(line)

    def _trace_rotate(self) -> None:
        segments = self._segments()
        if segments[-1].is_file():
            self._compact_trace_segment(segments[-1])
            segments[-1].unlink()
        for index in range(self.config.trace_segments - 1, 0, -1):
            if segments[index - 1].is_file():
                os.replace(segments[index - 1], segments[index])
        if self.trace_file.is_file():
            os.replace(self.trace_file, segments[0])

    def _compact_trace_segment(self, segment: Path) -> None:
        records: List[Dict[str, Any]] = []
        try:
            for line in segment.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, Mapping):
                    records.append(parsed)
        except OSError:
            return
        summary = self._load_trace_summary()
        summary["records"] = summary.get("records", 0) + len(records)
        ops = summary.setdefault("ops", {})
        outcomes = summary.setdefault("outcomes", {})
        last_ops = summary.setdefault("last_ops", [])
        for record in records:
            op = record.get("op") if isinstance(record.get("op"), str) else "unknown"
            outcome = (
                record.get("outcome") if isinstance(record.get("outcome"), str) else "unknown"
            )
            ops[op] = ops.get(op, 0) + 1
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            last_ops.append(
                {
                    "ts": record.get("ts"),
                    "run_id": record.get("run_id"),
                    "op": op,
                    "target": record.get("target"),
                    "outcome": outcome,
                }
            )
        summary["last_ops"] = last_ops[-TRACE_SUMMARY_MAX_OPS:]
        summary["generated_at"] = _iso(self._clock())
        summary["rotations"] = summary.get("rotations", 0) + 1
        # Bound the summary itself: trim the tail until the document fits.
        allowed = max(256, self.config.max_trace_bytes // 8)
        while len(
            json.dumps(summary, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ) > allowed and summary["last_ops"]:
            summary["last_ops"].pop(0)
        self._atomic_write(
            self.trace_summary_file,
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        )

    def _load_trace_summary(self) -> Dict[str, Any]:
        default = {
            "schema_version": STATE_SCHEMA_VERSION,
            "generated_at": None,
            "records": 0,
            "ops": {},
            "outcomes": {},
            "last_ops": [],
            "rotations": 0,
        }
        if not self.trace_summary_file.is_file():
            return default
        try:
            payload = json.loads(self.trace_summary_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default
        if not isinstance(payload, Mapping):
            return default
        summary = dict(default)
        summary.update(payload)
        return summary

    # --- the bounded undo journal ------------------------------------------------------------------

    def _undo_append(self, state: Dict[str, Any], entry: Mapping[str, Any]) -> int:
        """Append one journal entry, bounded by ``max_undo_bytes`` (drop oldest)."""
        record = dict(entry)
        record["seq"] = state["undo_lines"] + 1
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        size = len(line.encode("utf-8"))
        existing: List[str] = []
        if self.undo_file.is_file():
            existing = [
                item
                for item in self.undo_file.read_text(encoding="utf-8").splitlines()
                if item.strip()
            ]
        dropped = 0
        candidate = existing + [line.rstrip("\n")]
        while (
            len(candidate) > 1
            and sum(len(item.encode("utf-8")) + 1 for item in candidate)
            > self.config.max_undo_bytes
        ):
            candidate.pop(0)
            dropped += 1
        if (
            len(candidate) == 1
            and len(line.encode("utf-8")) > self.config.max_undo_bytes
        ):
            raise GaiaBudgetError(
                f"gaia undo journal entry of {size} bytes exceeds "
                f"max_undo_bytes {self.config.max_undo_bytes}; refusing to grow"
            )
        self._reserve(size, "undo journal entry")
        data = ("\n".join(candidate) + "\n").encode("utf-8")
        self._atomic_write(self.undo_file, data)
        state["undo_lines"] += 1 - dropped
        if dropped:
            state["counters"]["undo_dropped"] = (
                state["counters"].get("undo_dropped", 0) + dropped
            )
        return record["seq"]

    def _undo_entries(self) -> List[Dict[str, Any]]:
        if not self.undo_file.is_file():
            return []
        entries = []
        for line in self.undo_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, Mapping):
                entries.append(parsed)
        return entries

    # --- the quarantine --------------------------------------------------------------------------------

    def _quarantine_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.quarantine_dir / f"{digest}.json"

    def _quarantine_records(self) -> List[Tuple[Path, Dict[str, Any]]]:
        if not self.quarantine_dir.is_dir():
            return []
        records = []
        for path in sorted(self.quarantine_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, Mapping) and isinstance(payload.get("key"), str):
                records.append((path, payload))
        records.sort(key=lambda row: row[1]["key"])
        return records

    def _quarantine_bytes(self) -> int:
        return sum(path.stat().st_size for path, _ in self._quarantine_records())

    def _prune_expired_quarantine(self) -> List[str]:
        """Delete ONLY expired quarantine entries (the documented cap policy)."""
        now = self._clock()
        expired = []
        for path, record in self._quarantine_records():
            expires = _parse_instant(record.get("expires_at"))
            if expires is not None and expires <= now:
                try:
                    path.unlink()
                    expired.append(record["key"])
                except OSError:
                    pass
        return expired

    # --- the backups -----------------------------------------------------------------------------------

    def _create_backup(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """The optional pre-purge backup, capped by the backup retention policy."""
        info: Dict[str, Any] = {
            "created": False,
            "path": None,
            "name": None,
            "reason": None,
            "pruned": [],
        }
        backup = getattr(self.store, "backup", None)
        store_path = getattr(self.store, "path", None)
        seq = state["counters"].get("backups", 0) + 1
        name = f"store-{seq:06d}"
        now_iso = _iso(self._clock())
        try:
            if callable(backup):
                dest = self.backups_dir / f"{name}.bak"
                self._reserve(64 * 1024, "backup")
                backup(dest)
            elif store_path is not None and Path(store_path).is_file():
                # Lazy import: the bundle path is the only reason this module
                # exists here, and importing it must never pull the zip stack
                # into a default gaia import.
                import rhizoma.memory.memory_backup as memory_backup

                dest = self.backups_dir / f"{name}.zip"
                self._reserve(64 * 1024, "backup")
                memory_backup.create_backup([store_path], dest, created_at=now_iso)
            else:
                info["reason"] = "no backup surface"
                return info
        except GaiaBudgetError:
            raise
        except Exception as exc:
            info["reason"] = f"backup failed: {exc}"
            return info
        # The backup landed: check the total budget and roll back on overflow.
        total = self._footprint()["total_bytes"]
        if total > self.config.max_state_bytes:
            try:
                dest.unlink()
            except OSError:
                pass
            raise GaiaBudgetError(
                f"gaia backup would grow the state footprint to {total} bytes "
                f"past max_state_bytes {self.config.max_state_bytes}; refusing "
                "to grow"
            )
        state["counters"]["backups"] = seq
        info["created"] = True
        info["name"] = f"{name}.bak" if callable(backup) else f"{name}.zip"
        info["path"] = f"backups/{info['name']}"
        # Retention: keep only the newest ``max_backups`` store backups.
        backups = sorted(
            self.backups_dir.glob("store-*"),
            key=lambda path: (self._mtime_of(path), path.name),
        )
        keep = self.config.max_backups
        for path in backups[: max(0, len(backups) - keep)]:
            try:
                path.unlink()
                info["pruned"].append(path.name)
            except OSError:
                pass
        state["counters"]["backups_pruned"] = (
            state["counters"].get("backups_pruned", 0) + len(info["pruned"])
        )
        return info

    @staticmethod
    def _mtime_of(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    # --- review (S3: read-only findings) -------------------------------------------------------------

    def _review(self, window: List[Observation], run_id: str, exhausted: bool) -> Dict[str, Any]:
        candidates = self._dedup_candidates(window)
        groups = dedup.find_duplicates(candidates, threshold=self.config.dedup_threshold)
        duplicates = [
            {
                "winner": candidates[group.winner_index]["id"],
                "suppressed": [candidates[index]["id"] for index in group.suppressed_indices],
                "similarity": group.similarity,
            }
            for group in groups
        ]
        decisions = self._contradiction_pairs(window)
        reported_verdicts = set(contradiction.INVALIDATING_VERDICTS) | {"duplicate"}
        contradictions = [
            {
                "earlier": decision.src_id,
                "later": decision.dst_id,
                "verdict": decision.verdict,
                "relation": decision.relation,
            }
            for decision in decisions
            if decision.verdict in reported_verdicts
        ]
        now_iso = _iso(self._clock())
        _retained, archive = memory_retention.classify_retention(
            self._retention_items(window), now=now_iso, threshold=self.config.retention_threshold
        )
        low_retention = [
            {
                "id": item.id,
                "score": memory_retention.retention_score(item, now=now_iso),
            }
            for item in archive
        ]
        metadata_gaps = self._metadata_gaps(window)
        self._trace_append(
            {
                "ts": _iso(self._clock()),
                "run_id": run_id,
                "op": "review",
                "target": None,
                "outcome": "reviewed",
                "detail": {
                    "count": len(window),
                    "duplicates": len(duplicates),
                    "contradictions": len(contradictions),
                    "low_retention": len(low_retention),
                    "metadata_gaps": len(metadata_gaps),
                },
                "undo_seq": None,
                "backup": None,
            }
        )
        return {
            "op": "review",
            "run_id": run_id,
            "window": self._window_report(window, exhausted),
            "store_mutated": False,
            "duplicates": duplicates,
            "contradictions": contradictions,
            "low_retention": low_retention,
            "metadata_gaps": metadata_gaps,
            "counts": {
                "duplicates": len(duplicates),
                "contradictions": len(contradictions),
                "low_retention": len(low_retention),
                "metadata_gaps": len(metadata_gaps),
            },
        }

    # --- cure (S3: dedup supersede + invalidation sidecar) -------------------------------------------

    def _cure(
        self, window: List[Observation], run_id: str, actions_left: int, state: Dict[str, Any]
    ) -> Dict[str, Any]:
        actions: List[Dict[str, Any]] = []
        counts = {
            "superseded": 0,
            "invalidations_recorded": 0,
            "invalidations_already_recorded": 0,
            "skipped_already_superseded": 0,
        }
        # 1. Duplicate groups collapse by superseding the suppressed members.
        candidates = self._dedup_candidates(window)
        groups = dedup.find_duplicates(candidates, threshold=self.config.dedup_threshold)
        for group in groups:
            winner_id = candidates[group.winner_index]["id"]
            for index in group.suppressed_indices:
                if actions_left <= 0:
                    break
                key = candidates[index]["id"]
                stored = self.store.read(key)
                if not stored:
                    continue
                observation = stored[0]
                if memory_placement.SUPERSEDED_TAG in observation.tags:
                    counts["skipped_already_superseded"] += 1
                    actions.append(
                        {
                            "kind": "supersede-duplicate",
                            "key": key,
                            "winner": winner_id,
                            "outcome": "skipped",
                            "reason": "already-superseded",
                        }
                    )
                    continue
                new_tags = tuple(
                    dict.fromkeys(
                        (*observation.tags, memory_placement.SUPERSEDED_TAG,
                         f"superseded-by:{winner_id}")
                    )
                )
                marked = dataclass_replace(observation, tags=new_tags)
                seq = self._undo_append(
                    state,
                    {
                        "run_id": run_id,
                        "ts": _iso(self._clock()),
                        "kind": "cure-supersede",
                        "key": key,
                        "before": _obs_mapping(observation),
                        "deleted": None,
                    },
                )
                self.store.write([marked])
                self._trace_append(
                    {
                        "ts": _iso(self._clock()),
                        "run_id": run_id,
                        "op": "cure",
                        "target": key,
                        "outcome": "applied",
                        "detail": {"kind": "supersede-duplicate", "winner": winner_id},
                        "undo_seq": seq,
                        "backup": None,
                    }
                )
                actions.append(
                    {
                        "kind": "supersede-duplicate",
                        "key": key,
                        "winner": winner_id,
                        "outcome": "applied",
                    }
                )
                counts["superseded"] += 1
                actions_left -= 1
                state["counters"]["cure_actions"] += 1
        # 2. Binding contradiction verdicts record in the invalidation sidecar.
        decisions = self._contradiction_pairs(window)
        invalidating = [
            decision
            for decision in decisions
            if decision.verdict in contradiction.INVALIDATING_VERDICTS
        ]
        entries = contradiction.invalidations_from_decisions(invalidating, now=self._clock())
        existing = contradiction.load_invalidations(self.invalidations_file)
        known = {
            (entry.get("id"), entry.get("superseded_by"), entry.get("kind"))
            for entry in existing
        }
        fresh = [
            entry
            for entry in entries
            if (entry.get("id"), entry.get("superseded_by"), entry.get("kind")) not in known
        ]
        if fresh:
            take = min(len(fresh), max(0, actions_left))
            chosen = fresh[:take]
            if chosen:
                payload = {
                    "version": contradiction.INVALIDATIONS_VERSION,
                    "invalidations": [dict(entry) for entry in existing + chosen],
                }
                self._reserve(
                    len(json.dumps(payload, indent=2, sort_keys=True)) + 16,
                    "invalidation sidecar",
                )
                self._undo_append(
                    state,
                    {
                        "run_id": run_id,
                        "ts": _iso(self._clock()),
                        "kind": "cure-invalidation",
                        "key": None,
                        "before": None,
                        "before_entries": [dict(entry) for entry in existing],
                        "deleted": None,
                    },
                )
                contradiction.save_invalidations(self.invalidations_file, existing + chosen)
                for entry in chosen:
                    self._trace_append(
                        {
                            "ts": _iso(self._clock()),
                            "run_id": run_id,
                            "op": "cure",
                            "target": entry.get("id"),
                            "outcome": "applied",
                            "detail": {
                                "kind": "invalidation",
                                "verdict": entry.get("kind"),
                                "superseded_by": entry.get("superseded_by"),
                            },
                            "undo_seq": None,
                            "backup": None,
                        }
                    )
                    actions.append(
                        {
                            "kind": "invalidation",
                            "key": entry.get("id"),
                            "superseded_by": entry.get("superseded_by"),
                            "verdict": entry.get("kind"),
                            "outcome": "applied",
                        }
                    )
                    counts["invalidations_recorded"] += 1
                    actions_left -= 1
                    state["counters"]["cure_actions"] += 1
        counts["invalidations_already_recorded"] = len(entries) - len(fresh)
        return {
            "op": "cure",
            "run_id": run_id,
            "window_count": len(window),
            "actions": actions,
            "actions_performed": counts["superseded"] + counts["invalidations_recorded"],
            "counts": counts,
        }

    # --- reorder (S3: placement plan, ledger, reversible) ---------------------------------------------

    def _model_prompt(self, records: List[Dict[str, Any]]) -> str:
        return (
            "Decide the placement plan for these memory records. Return ONLY a "
            'JSON object {"version": 1, "entries": [...], "summary": {...}} '
            "following the placement plan contract (actions: keep, promote, "
            "merge, supersede, evict; every entry carries id, action, "
            "destination, reason, provenance, before, target, record).\n"
            + json.dumps({"records": records}, sort_keys=True, ensure_ascii=False)
        )

    def _reorder(
        self, window: List[Observation], run_id: str, actions_left: int,
        state: Dict[str, Any], scratch: Optional[Path],
    ) -> Dict[str, Any]:
        records = [_record_from_observation(observation) for observation in window]
        planner = "deterministic"
        fallback_reason: Optional[str] = None
        model_calls = 0
        plan: Optional[Dict[str, Any]] = None
        if self._complete is not None:
            model_calls = 1
            try:
                raw = self._complete(self._model_prompt(records))
            except Exception:
                fallback_reason = FALLBACK_PROVIDER_ERROR
            else:
                if plan is None and fallback_reason is None:
                    if not isinstance(raw, str):
                        # A non-string return is unusable output: the same
                        # fallback token as garbage text, never a silent None.
                        fallback_reason = FALLBACK_UNPARSEABLE_OUTPUT
                    else:
                        try:
                            plan = json.loads(raw)
                        except ValueError:
                            plan = None
                            fallback_reason = FALLBACK_UNPARSEABLE_OUTPUT
                if plan is not None:
                    try:
                        memory_placement.validate_plan(plan, records)
                        planner = "model"
                    except ValueError:
                        plan = None
                        fallback_reason = FALLBACK_INVALID_PLAN
        if plan is None:
            plan = memory_placement.plan_placement(
                records,
                policy={
                    "retention_threshold": self.config.retention_threshold,
                    "min_support": self.config.placement_min_support,
                },
                now=self._clock(),
            )
        if scratch is not None:
            self._atomic_write(
                scratch / "plan.json",
                json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            )
        non_keep = [
            entry for entry in plan.get("entries", []) if entry.get("action") != "keep"
        ]
        if actions_left <= 0 or not non_keep:
            # Nothing the budget allows: the plan is still reported, never applied.
            entries_report = [
                {"id": entry["id"], "action": entry["action"], "status": "not-attempted",
                 "reason": entry.get("reason")}
                for entry in plan.get("entries", [])
            ]
            return {
                "op": "reorder",
                "run_id": run_id,
                "window_count": len(window),
                "planner": planner,
                "fallback_reason": fallback_reason,
                "model_calls": model_calls,
                "entries": entries_report,
                "applied": 0,
                "no_op": 0,
                "ledger_lines": 0,
                "ranking": self._ranking(window),
            }
        self._reserve(LEDGER_LINE_ESTIMATE_BYTES * len(non_keep), "placement ledger")
        ledger_start = state["placement_ledger_lines"]
        result = memory_placement.apply_plan(
            _CollapsedLayerStore(self.store), plan, ledger=self.ledger_file
        )
        ledger_end = ledger_start + len(result["ledger"])
        state["placement_ledger_lines"] = ledger_end
        state["last_reorder"] = {
            "run_id": run_id,
            "ledger_start": ledger_start,
            "ledger_end": ledger_end,
        }
        entries_report = []
        applied = 0
        for row in result["applied"]:
            if row["status"] == "applied":
                applied += 1
                self._trace_append(
                    {
                        "ts": _iso(self._clock()),
                        "run_id": run_id,
                        "op": "reorder",
                        "target": row["id"],
                        "outcome": "applied",
                        "detail": {"action": row["action"],
                                   "destination": row["destination"]},
                        "undo_seq": None,
                        "backup": None,
                    }
                )
            entries_report.append(
                {"id": row["id"], "action": row["action"], "status": row["status"],
                 "reason": None}
            )
        # Reasons come from the plan entries, aligned by id.
        reasons = {entry["id"]: entry.get("reason") for entry in plan.get("entries", [])}
        for row in entries_report:
            row["reason"] = reasons.get(row["id"])
        seq = self._undo_append(
            state,
            {
                "run_id": run_id,
                "ts": _iso(self._clock()),
                "kind": "reorder",
                "key": None,
                "before": None,
                "deleted": None,
                "ledger_start": ledger_start,
                "ledger_end": ledger_end,
            },
        )
        state["counters"]["reorder_entries"] += len(result["ledger"])
        return {
            "op": "reorder",
            "run_id": run_id,
            "window_count": len(window),
            "planner": planner,
            "fallback_reason": fallback_reason,
            "model_calls": model_calls,
            "entries": entries_report,
            "applied": applied,
            "no_op": len(entries_report) - applied,
            "ledger_lines": len(result["ledger"]),
            "undo_seq": seq,
            "ranking": self._ranking(window),
        }

    def _ranking(self, window: List[Observation]) -> List[Dict[str, Any]]:
        now_iso = _iso(self._clock())
        scored = [
            (memory_retention.retention_score(item, now=now_iso), item.id)
            for item in self._retention_items(window)
        ]
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [{"id": item_id, "score": score} for score, item_id in scored]

    # --- purge (S3: quarantine, never irreversible by default) ------------------------------------------

    def _purge_candidates(self, window: List[Observation]) -> List[Tuple[str, str]]:
        now_iso = _iso(self._clock())
        _retained, archive = memory_retention.classify_retention(
            self._retention_items(window), now=now_iso, threshold=self.config.retention_threshold
        )
        candidates: Dict[str, str] = {item.id: "retention-low" for item in archive}
        for observation in window:
            if memory_placement.SUPERSEDED_TAG in observation.tags:
                candidates.setdefault(observation.id, "superseded")
        return sorted(candidates.items())

    def _purge(
        self, window: List[Observation], run_id: str, actions_left: int,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "op": "purge",
            "run_id": run_id,
            "window_count": len(window),
            "quarantined": [],
            "skipped": [],
            "refused": [],
            "backup": {"created": False, "path": None, "name": None, "reason": None,
                       "pruned": []},
            "counts": {"quarantined": 0, "skipped": 0, "refused": 0},
        }
        pending = self._purge_candidates(window)
        existing = {record["key"]: record for _, record in self._quarantine_records()}
        todo = []
        for key, reason in pending:
            record = existing.get(key)
            if record is not None and record.get("restored_at") is None:
                report["skipped"].append({"key": key, "reason": "already-quarantined"})
                report["counts"]["skipped"] += 1
                continue
            todo.append((key, reason))
        # The absent-from-store check runs before the backup: a pre-purge
        # backup is only worth creating when at least one candidate will
        # actually be quarantined.
        present = []
        for key, reason in todo:
            if self.store.read(key):
                present.append((key, reason))
            else:
                report["skipped"].append({"key": key, "reason": "absent-from-store"})
                report["counts"]["skipped"] += 1
        todo = present
        if not todo or actions_left <= 0:
            return report
        report["backup"] = self._create_backup(state)
        now = self._clock()
        now_iso = _iso(now)
        expires_iso = _iso(now + self.config.quarantine_ttl_days * 86400.0)
        deleter = getattr(self.store, "delete", None)
        can_delete = callable(deleter)
        for key, reason in todo:
            if actions_left <= 0:
                report["refused"].append({"key": key, "reason": "max actions reached"})
                report["counts"]["refused"] += 1
                continue
            stored = self.store.read(key)
            if not stored:
                report["skipped"].append({"key": key, "reason": "absent-from-store"})
                report["counts"]["skipped"] += 1
                continue
            observation = stored[0]
            record = {
                "key": key,
                "content": observation.content,
                "reason": reason,
                "created_at": now_iso,
                "expires_at": expires_iso,
                "observation": _obs_mapping(observation),
                "restored_at": None,
                "undone_at": None,
                "backup": report["backup"]["path"],
                "run_id": run_id,
            }
            data = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
            if self._quarantine_bytes() + len(data) > self.config.max_quarantine_bytes:
                # The cap policy: prune expired entries first; refuse if still over.
                self._prune_expired_quarantine()
                if self._quarantine_bytes() + len(data) > self.config.max_quarantine_bytes:
                    report["refused"].append(
                        {"key": key, "reason": "quarantine cap reached"}
                    )
                    report["counts"]["refused"] += 1
                    continue
            self._reserve(len(data), "quarantine record")
            self._quarantine_path(key).parent.mkdir(parents=True, exist_ok=True)
            self._atomic_write(self._quarantine_path(key), data)
            deleted = False
            if can_delete:
                deleted = bool(deleter(key))
            else:
                # No delete surface: mark archived, never silently leave it unmarked.
                marked_tags = tuple(
                    dict.fromkeys((*observation.tags, memory_placement.ARCHIVED_TAG))
                )
                self.store.write([dataclass_replace(observation, tags=marked_tags)])
            seq = self._undo_append(
                state,
                {
                    "run_id": run_id,
                    "ts": _iso(self._clock()),
                    "kind": "purge",
                    "key": key,
                    "before": _obs_mapping(observation),
                    "deleted": deleted,
                },
            )
            self._trace_append(
                {
                    "ts": _iso(self._clock()),
                    "run_id": run_id,
                    "op": "purge",
                    "target": key,
                    "outcome": "applied",
                    "detail": {"reason": reason, "deleted": deleted},
                    "undo_seq": seq,
                    "backup": report["backup"]["path"],
                }
            )
            report["quarantined"].append(
                {"key": key, "reason": reason, "deleted": deleted, "outcome": "applied"}
            )
            report["counts"]["quarantined"] += 1
            state["counters"]["purged"] += 1
            state["counters"]["quarantined"] += 1
            actions_left -= 1
        return report

    # --- restore (S3: quarantine back into the store, and backup paths) ----------------------------------

    def _restore(
        self, keys: Optional[List[str]], backup_path: Optional[str], run_id: str,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "op": "restore",
            "run_id": run_id,
            "restored": [],
            "already_restored": [],
            "undone": [],
            "unknown": [],
            "backup_restore": None,
        }
        records = self._quarantine_records()
        by_key = {record["key"]: (path, record) for path, record in records}
        if keys is not None:
            for key in keys:
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"gaia restore needs non-empty string keys, got {key!r}")
        selected = (
            list(by_key.items())
            if keys is None
            else [(key, by_key.get(key)) for key in keys]
        )
        now_iso = _iso(self._clock())
        for key, row in selected:
            if row is None:
                report["unknown"].append(key)
                continue
            path, record = row
            if record.get("undone_at") is not None:
                # The purge was undone: the row is already back; re-applying
                # would overwrite the undo-restored row. Reported, never silent.
                report["undone"].append(key)
                continue
            if record.get("restored_at") is not None:
                report["already_restored"].append(key)
                continue
            observation_payload = record.get("observation")
            if isinstance(observation_payload, Mapping):
                observation = _observation_from_mapping(observation_payload)
            else:
                observation = Observation(
                    id=key,
                    title=key,
                    content=record.get("content", ""),
                    valid_from=record.get("created_at"),
                )
            self.store.write([observation])
            record["restored_at"] = now_iso
            self._atomic_write(
                path,
                json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8"),
            )
            self._trace_append(
                {
                    "ts": _iso(self._clock()),
                    "run_id": run_id,
                    "op": "restore",
                    "target": key,
                    "outcome": "applied",
                    "detail": {"from": "quarantine"},
                    "undo_seq": None,
                    "backup": None,
                }
            )
            report["restored"].append(key)
            state["counters"]["restored"] += 1
        if backup_path is not None:
            report["backup_restore"] = self._restore_backup(backup_path, run_id)
        return report

    def _restore_backup(self, backup_path: str, run_id: str) -> Dict[str, Any]:
        path = Path(backup_path).expanduser()
        if not path.is_file():
            raise ValueError(
                f"gaia restore needs an existing backup file at {str(path)!r}"
            )
        store_restore = getattr(self.store, "restore", None)
        if callable(store_restore):
            result = store_restore(path)
            detail = asdict(result) if is_dataclass(result) else {"report": str(result)}
            method = "store"
        else:
            import rhizoma.memory.memory_backup as memory_backup

            manifest = memory_backup.inspect_backup(path)
            target = self.root / "restored-backups"
            result = memory_backup.restore_backup(path, target)
            detail = {
                "restored": result.restored,
                "files": [item.name for item in result.files],
                "target": str(target),
                "entries": len(manifest.entries),
            }
            method = "bundle"
        self._trace_append(
            {
                "ts": _iso(self._clock()),
                "run_id": run_id,
                "op": "restore",
                "target": None,
                "outcome": "applied",
                "detail": {"from": "backup", "method": method},
                "undo_seq": None,
                "backup": str(path),
            }
        )
        return {"method": method, "detail": detail}

    # --- expire (S3: explicit, only expired quarantine entries) -------------------------------------------

    def _expire(self, run_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
        expired = self._prune_expired_quarantine()
        remaining = len(self._quarantine_records())
        state["counters"]["expired"] += len(expired)
        self._trace_append(
            {
                "ts": _iso(self._clock()),
                "run_id": run_id,
                "op": "expire",
                "target": None,
                "outcome": "applied",
                "detail": {"deleted": len(expired), "remaining": remaining},
                "undo_seq": None,
                "backup": None,
            }
        )
        return {
            "op": "expire",
            "run_id": run_id,
            "expired": expired,
            "remaining": remaining,
            "counts": {"deleted": len(expired), "kept": remaining},
        }

    # --- undo (S3: reversible wherever the block allows) -------------------------------------------------

    def _undo(self, steps: int, run_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
        report: Dict[str, Any] = {"op": "undo", "run_id": run_id, "steps": steps,
                                  "reverted": [], "count": 0}
        entries = self._undo_entries()
        if steps <= 0:
            return report
        selected = entries[-steps:]
        view = _CollapsedLayerStore(self.store)
        for entry in reversed(selected):
            kind = entry.get("kind")
            if kind == "cure-supersede":
                before = entry.get("before")
                if isinstance(before, Mapping):
                    self.store.write([_observation_from_mapping(before)])
            elif kind == "cure-invalidation":
                before_entries = entry.get("before_entries")
                if isinstance(before_entries, list):
                    contradiction.save_invalidations(
                        self.invalidations_file,
                        [item for item in before_entries if isinstance(item, Mapping)],
                    )
            elif kind == "reorder":
                start = entry.get("ledger_start")
                end = entry.get("ledger_end")
                if isinstance(start, int) and isinstance(end, int) and end > start:
                    ledger_entries = self._ledger_lines()[start:end]
                    memory_placement.revert_plan(view, ledger_entries)
            elif kind == "purge":
                before = entry.get("before")
                if isinstance(before, Mapping):
                    self.store.write([_observation_from_mapping(before)])
                # Stamp every undone purge record (deleted or mark-only): the
                # row is already back, and a later restore() must never
                # re-apply over the undo-restored row.
                key = entry.get("key")
                for path, record in self._quarantine_records():
                    if record.get("key") == key:
                        record["undone_at"] = _iso(self._clock())
                        self._atomic_write(
                            path,
                            json.dumps(record, sort_keys=True,
                                       ensure_ascii=False).encode("utf-8"),
                        )
                        break
            report["reverted"].append(
                {"seq": entry.get("seq"), "kind": kind, "key": entry.get("key")}
            )
        report["count"] = len(report["reverted"])
        self._trace_append(
            {
                "ts": _iso(self._clock()),
                "run_id": run_id,
                "op": "undo",
                "target": None,
                "outcome": "applied",
                "detail": {"reverted": report["count"]},
                "undo_seq": None,
                "backup": None,
            }
        )
        return report

    def _ledger_lines(self) -> List[Dict[str, Any]]:
        if not self.ledger_file.is_file():
            return []
        lines = []
        for line in self.ledger_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, Mapping):
                lines.append(parsed)
        return lines

    # --- the public operations ------------------------------------------------------------------------------

    def review(self) -> Dict[str, Any]:
        """One read-only findings pass over the bounded window (S3, S4)."""
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            scratch = self.ephemeral_dir / run_id
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                window, exhausted = self._window(state)
                report = self._review(window, run_id, exhausted)
                self._advance_cursor(state, window, exhausted)
                self._save_state(state)
                return report
            finally:
                self._clean_scratch(scratch)
        finally:
            self._release_lock()

    def cure(self) -> Dict[str, Any]:
        """One bounded cleanup pass: dedup supersede + invalidation sidecar."""
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            scratch = self.ephemeral_dir / run_id
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                window, exhausted = self._window(state)
                report = self._cure(
                    window, run_id, self.config.max_actions_per_run, state
                )
                self._advance_cursor(state, window, exhausted)
                self._save_state(state)
                return report
            finally:
                self._clean_scratch(scratch)
        finally:
            self._release_lock()

    def reorder(self) -> Dict[str, Any]:
        """One bounded reorder: the placement plan, applied reversibly."""
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            scratch = self.ephemeral_dir / run_id
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                window, exhausted = self._window(state)
                report = self._reorder(
                    window, run_id, self.config.max_actions_per_run, state, scratch
                )
                self._advance_cursor(state, window, exhausted)
                self._save_state(state)
                return report
            finally:
                self._clean_scratch(scratch)
        finally:
            self._release_lock()

    def purge(self) -> Dict[str, Any]:
        """One bounded purge: candidates to quarantine, never irreversible by default."""
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            scratch = self.ephemeral_dir / run_id
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                window, exhausted = self._window(state)
                report = self._purge(
                    window, run_id, self.config.max_actions_per_run, state
                )
                self._advance_cursor(state, window, exhausted)
                self._save_state(state)
                return report
            finally:
                self._clean_scratch(scratch)
        finally:
            self._release_lock()

    def restore(
        self,
        keys: Optional[Iterable[str]] = None,
        *,
        backup_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Quarantined entries (and an optional backup path) back into the store."""
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            scratch = self.ephemeral_dir / run_id
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                key_list = None if keys is None else list(keys)
                report = self._restore(key_list, backup_path, run_id, state)
                self._save_state(state)
                return report
            finally:
                self._clean_scratch(scratch)
        finally:
            self._release_lock()

    def expire(self) -> Dict[str, Any]:
        """Permanently delete ONLY expired quarantine entries, explicitly invoked."""
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            report = self._expire(run_id, state)
            self._save_state(state)
            return report
        finally:
            self._release_lock()

    def undo(self, steps: int = 1) -> Dict[str, Any]:
        """Replay the inverse of the most recent ``steps`` journal entries."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(
                f"gaia undo steps must be a non-negative integer, got {steps!r}"
            )
        state = self._load_state()
        self._acquire_lock()
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "op")
            state["counters"]["ops"] += 1
            report = self._undo(steps, run_id, state)
            self._save_state(state)
            return report
        finally:
            self._release_lock()

    def run(self) -> Dict[str, Any]:
        """One bounded incremental cycle (S4): review -> cure -> reorder -> purge."""
        state = self._load_state()
        self._acquire_lock()
        scratch: Optional[Path] = None
        try:
            self._prune_ephemeral()
            run_id = self._next_run_id(state, "run")
            started_at = _iso(self._clock())
            window, exhausted = self._window(state)
            scratch = self.ephemeral_dir / run_id
            scratch.mkdir(parents=True, exist_ok=True)
            self._atomic_write(
                scratch / "window.jsonl",
                (
                    "\n".join(
                        json.dumps(_obs_mapping(item), sort_keys=True, ensure_ascii=False)
                        for item in window
                    ) + ("\n" if window else "")
                ).encode("utf-8"),
            )
            cursor_before = state["cursor"]["last_key"]
            actions = 0
            capped = False
            ops_report: Dict[str, Any] = {op: None for op in RUN_OPS}
            last_run_ops: Dict[str, Any] = {}
            for op in RUN_OPS:
                if op not in self.config.ops:
                    continue
                if op != "review" and actions >= self.config.max_actions_per_run:
                    capped = True
                    break
                if op == "review":
                    ops_report[op] = self._review(window, run_id, exhausted)
                    last_run_ops[op] = ops_report[op]["counts"]
                elif op == "cure":
                    ops_report[op] = self._cure(
                        window, run_id, self.config.max_actions_per_run - actions, state
                    )
                    actions += ops_report[op]["actions_performed"]
                    last_run_ops[op] = {"actions": ops_report[op]["actions_performed"]}
                elif op == "reorder":
                    ops_report[op] = self._reorder(
                        window, run_id, self.config.max_actions_per_run - actions,
                        state, scratch,
                    )
                    actions += ops_report[op]["applied"]
                    last_run_ops[op] = {"applied": ops_report[op]["applied"],
                                        "planner": ops_report[op]["planner"]}
                elif op == "purge":
                    ops_report[op] = self._purge(
                        window, run_id, self.config.max_actions_per_run - actions, state
                    )
                    actions += ops_report[op]["counts"]["quarantined"]
                    last_run_ops[op] = {"quarantined": ops_report[op]["counts"]["quarantined"],
                                        "refused": ops_report[op]["counts"]["refused"]}
            self._advance_cursor(state, window, exhausted)
            state["counters"]["runs"] += 1
            finished_at = _iso(self._clock())
            state["last_run"] = {
                "run_id": run_id,
                "started_at": started_at,
                "finished_at": finished_at,
                "cursor_before": cursor_before,
                "cursor_after": state["cursor"]["last_key"],
                "window_count": len(window),
                "actions": actions,
                "capped": capped,
                "ops": last_run_ops,
                "footprint_bytes": self._footprint()["total_bytes"],
            }
            self._save_state(state)
            self._trace_append(
                {
                    "ts": finished_at,
                    "run_id": run_id,
                    "op": "run",
                    "target": None,
                    "outcome": "completed",
                    "detail": {"window_count": len(window), "actions": actions,
                               "capped": capped},
                    "undo_seq": None,
                    "backup": None,
                }
            )
            return {
                "op": "run",
                "run_id": run_id,
                "started_at": started_at,
                "finished_at": finished_at,
                "cursor_before": cursor_before,
                "cursor_after": state["cursor"]["last_key"],
                "window": self._window_report(window, exhausted),
                "window_count": len(window),
                "ops": ops_report,
                "actions": actions,
                "capped": capped,
                "store_rows": len(self._all_observations()),
                "footprint_bytes": state["last_run"]["footprint_bytes"],
            }
        finally:
            if scratch is not None:
                self._clean_scratch(scratch)
            self._release_lock()

    def _next_run_id(self, state: Dict[str, Any], kind: str) -> str:
        counter = "runs" if kind == "run" else "ops"
        return f"{kind}-{state['counters'][counter] + 1:06d}"

    # --- the readouts ------------------------------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """The caretaker state, the lock, the caps and the observed footprint."""
        state = (
            self._load_state()
            if self.state_file.is_file()
            else self._default_state()
        )
        footprint = self._footprint()
        lock: Dict[str, Any] = {"held": False, "pid": None, "started_at": None, "stale": False}
        if self.lock_file.is_file():
            try:
                payload = json.loads(self.lock_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
            if isinstance(payload, Mapping):
                started = _parse_instant(payload.get("started_at"))
                ttl = payload.get("ttl")
                ttl = ttl if isinstance(ttl, (int, float)) and not isinstance(
                    ttl, bool
                ) and ttl > 0 else self.config.lock_ttl_seconds
                lock = {
                    "held": True,
                    "pid": payload.get("pid"),
                    "started_at": payload.get("started_at"),
                    "stale": not (
                        started is not None
                        and (self._clock() - started) < ttl
                        and self._pid_alive(payload.get("pid"))
                    ),
                }
        now = self._clock()
        records = self._quarantine_records()
        expired = sum(
            1
            for _, record in records
            if (_parse_instant(record.get("expires_at")) or now + 1) <= now
        )
        return {
            "op": "status",
            "state_dir": str(self.root),
            "exists": self.root.is_dir(),
            "schema_version": state["schema_version"],
            "cursor": state["cursor"],
            "last_run": state["last_run"],
            "counters": state["counters"],
            "lock": lock,
            "footprint": footprint,
            "caps": {
                "max_state_bytes": self.config.max_state_bytes,
                "max_trace_bytes": self.config.max_trace_bytes,
                "trace_segments": self.config.trace_segments,
                "max_quarantine_bytes": self.config.max_quarantine_bytes,
                "max_backups": self.config.max_backups,
                "max_undo_bytes": self.config.max_undo_bytes,
                "quarantine_ttl_days": self.config.quarantine_ttl_days,
                "ephemeral_ttl_seconds": self.config.ephemeral_ttl_seconds,
            },
            "quarantine": {
                "records": len(records),
                "expired": expired,
                "bytes": self._quarantine_bytes(),
            },
            "store_rows": len(self._all_observations()),
        }

    def trace(self, limit: int = 20) -> Dict[str, Any]:
        """The bounded recent trace entries, the compaction summary and the bytes."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"gaia trace limit must be a positive integer, got {limit!r}")
        entries: List[Dict[str, Any]] = []
        if self.trace_file.is_file():
            for line in self.trace_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, Mapping):
                    entries.append(parsed)
        recent = entries[-limit:]
        active_bytes = self.trace_file.stat().st_size if self.trace_file.is_file() else 0
        segment_bytes = sum(
            path.stat().st_size for path in self._segments() if path.is_file()
        )
        summary_bytes = (
            self.trace_summary_file.stat().st_size
            if self.trace_summary_file.is_file()
            else 0
        )
        return {
            "op": "trace",
            "entries": recent,
            "entry_count": len(recent),
            "summary": self._load_trace_summary()
            if self.trace_summary_file.is_file()
            else None,
            "bytes": {
                "active": active_bytes,
                "segments": segment_bytes,
                "summary": summary_bytes,
                "total": active_bytes + segment_bytes + summary_bytes,
            },
            "footprint_bytes": self._footprint()["total_bytes"],
        }
