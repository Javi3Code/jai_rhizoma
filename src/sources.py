import sqlite3
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Union


# The one prefix that owns recency metadata on a candidate. The view is projected
# so ``MemoryFactors.boost`` has a real instant to decay against and is dropped
# again before the result is assembled, so the result-dict contract does not grow
# a key: see ``smart_retrieval._apply_contract_keys``.
TEMPORAL_METADATA_PREFIX = "_temporal"

# What the two columns can hold in SQLite: ISO-8601 text, a numeric epoch, or
# NULL. Interpreted by ``memory.MemoryFactors``, which already parses both forms
# for the legacy ``timestamp`` key.
Timestamp = Union[str, float, int]


@dataclass(frozen=True)
class TemporalFields:
    """The recency metadata projected out of one observation.

    Two values, in the store's own representation: a missing column and a NULL
    both project to ``None``, so nothing here invents a date the store did not
    provide and an unparseable value stays neutral instead of becoming "now".

    ``updated_at`` wins over ``created_at`` when both are present: a memory that
    was edited is as fresh as its last edit. Interpretation belongs to
    ``MemoryFactors``; this type only carries what the row said.
    """

    created_at: Optional[Timestamp] = None
    updated_at: Optional[Timestamp] = None

    def effective(self) -> Optional[Timestamp]:
        """The instant the decay must use: ``updated_at``, else ``created_at``, else None."""
        if self.updated_at is not None:
            return self.updated_at
        return self.created_at


# The bounded-corpus knobs of the opt-in semantic candidate expansion
# (product-evolution E3b, S13/S14/S15). Both are documented constants with one
# new-head environment variable each: a new knob invents no legacy spelling
# (the E7 rule), blank is absent, and a malformed or non-positive value falls
# back to the documented default -- it never raises and never shrinks a read
# into failure (the ``resolve_pool_width`` convention in the MCP transport).
DEFAULT_EXPANSION_POOL = 200
DEFAULT_EXPANSION_LIMIT = 40
EXPANSION_POOL_ENV = "RHIZOMA_EXPANSION_POOL"
EXPANSION_LIMIT_ENV = "RHIZOMA_EXPANSION_LIMIT"


def _resolve_positive_knob(source: Mapping[str, str], variable: str, default: int) -> int:
    """The positive-integer reading of one expansion knob, or the default.

    Unset, blank, malformed or non-positive falls back to *default*: a bad
    value must not fail or shrink a read, it just stops overriding.
    """
    raw = source.get(variable)
    if raw is None:
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def resolve_expansion_pool(env=None) -> int:
    """How many corpus rows ``EngramSource.corpus`` may read by default.

    ``RHIZOMA_EXPANSION_POOL`` (the only spelling: a new knob invents no
    legacy entry) overrides ``DEFAULT_EXPANSION_POOL`` with a positive
    integer; blank, absent, malformed or non-positive falls back to the
    documented default, never raising.
    """
    source = os.environ if env is None else env
    return _resolve_positive_knob(source, EXPANSION_POOL_ENV, DEFAULT_EXPANSION_POOL)


def resolve_expansion_limit(env=None) -> int:
    """How many corpus rows the expansion may merge -- the wiring's
    ``expansion_limit``.

    Same convention as ``resolve_expansion_pool``, with
    ``RHIZOMA_EXPANSION_LIMIT`` and ``DEFAULT_EXPANSION_LIMIT`` (40: the
    measured limit at which the E3 paired evaluation reached the semantic
    arm's pool ceiling).
    """
    source = os.environ if env is None else env
    return _resolve_positive_knob(source, EXPANSION_LIMIT_ENV, DEFAULT_EXPANSION_LIMIT)


# The standalone candidate store (audit-2026-12 S4): the ``local_store.LocalStore``
# path that lets Rhizoma run without Engram. A new knob invents no legacy
# spelling (the E7 rule): the chain is the new head alone. Blank is absent, like
# every other knob here, so an unset variable leaves the shipped Engram path as
# the default.
LOCAL_STORE_PATH_ENV = "RHIZOMA_LOCAL_STORE_PATH"


def resolve_local_store_path(env=None) -> Optional[str]:
    """The configured standalone LocalStore path, or ``None``.

    ``RHIZOMA_LOCAL_STORE_PATH`` names the ``local_store.LocalStore`` file the
    MCP candidate path reads when Rhizoma runs standalone (no Engram). Blank,
    unset or whitespace-only is "not configured" (``None``), so the shipped
    Engram path stays the default; a value is expanded (``~``/``~user``) so a
    home-relative path resolves like every other shipped path. The settings key
    ``localStorePath`` (``tools/settings/settings_bridge.py``) maps to this same
    variable, so a settings file and the environment resolve identically.
    """
    source = os.environ if env is None else env
    raw = source.get(LOCAL_STORE_PATH_ENV)
    if raw is None:
        return None
    value = str(raw).strip()
    if not value:
        return None
    return os.path.expanduser(value)


class EngramSource:
    """
    Read-only access to the Engram SQLite database.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            self.db_path = os.path.expanduser("~/.engram/engram.db")
        else:
            self.db_path = os.path.expanduser(db_path)
        
        self._conn: Optional[sqlite3.Connection] = None
        # The observations columns as the store actually declares them, read from
        # PRAGMA once per instance. The schema is not ours: created_at is
        # documented, updated_at may not exist at all, and an older store may
        # carry neither. Cached because a search reads many rows, never because
        # the schema is trusted to be stable across instances.
        self._columns: Optional[frozenset] = None
        # Why the last read returned nothing. Cleared at the start of every
        # read; only set when the read itself failed (unable to open the
        # store, SQL error, row decoding). A legitimate empty result — an
        # absent id, no matching candidates — leaves it None, so callers can
        # tell "nothing found" from "the store is broken" without a raise.
        # Format: "<kind>: <detail>" where kind is engram_unavailable (the
        # store could not be opened at all) or engram_read_failed (an SQL or
        # decoding failure inside a read).
        self.last_error: Optional[str] = None

    def _fail(self, kind: str, message: str) -> None:
        """Record the cause of a failed read. Records only, never raises."""
        self.last_error = f"{kind}: {message}"

    def is_available(self) -> bool:
        """
        Checks if the database is accessible and has the expected schema.
        Must never raise.
        """
        if not os.path.exists(self.db_path):
            return False
        
        try:
            # Try to open in read-only mode
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            cursor = conn.cursor()
            # Check if 'observations' table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='observations';")
            if not cursor.fetchone():
                return False
            conn.close()
            return True
        except Exception:
            return False

    def _get_connection(self) -> Optional[sqlite3.Connection]:
        """Internal helper to get a read-only connection."""
        if self._conn is not None:
            return self._conn
        
        try:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            # Set row_factory to access columns by name
            conn.row_factory = lambda cursor, row: {
                col[0]: row[idx] for idx, col in enumerate(cursor.description)
            }
            self._conn = conn
            return self._conn
        except Exception:
            return None

    def _observation_columns(self) -> frozenset:
        """The columns ``observations`` actually has. Never raises.

        Unreadable PRAGMA output means "no temporal columns": the factor then
        degrades to neutral instead of a read inventing a column the store may
        not have. A missing temporal column must never turn a search into a
        failure, and a value must never be made up to keep a query valid.
        """
        if self._columns is not None:
            return self._columns

        columns: frozenset = frozenset()
        conn = self._get_connection()
        if conn is not None:
            try:
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(observations)")
                columns = frozenset(row["name"] for row in cursor.fetchall())
            except Exception:
                columns = frozenset()
        self._columns = columns
        return columns

    def _temporal_select(self, columns: frozenset) -> tuple:
        """The select-list suffix for *columns* and whether ``updated_at`` is in it."""
        has_updated_at = "updated_at" in columns
        select = ", created_at"
        if has_updated_at:
            select += ", updated_at"
        return select, has_updated_at

    def _attach_temporal_view(self, row: Dict[str, Any], has_updated_at: bool) -> None:
        """Project the row's raw temporal columns into the prefixed view.

        The raw columns are removed afterwards: a candidate must not gain a
        ``created_at``/``updated_at`` key it never had, and the result assembly
        drops the one prefixed key it does gain.
        """
        row[TEMPORAL_METADATA_PREFIX] = TemporalFields(
            created_at=row.get("created_at"),
            updated_at=row.get("updated_at") if has_updated_at else None,
        )
        row.pop("created_at", None)
        row.pop("updated_at", None)

    def candidates(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Returns a list of candidate observations matching the query.

        Terms are OR-joined: a whole-phrase LIKE almost never matches a
        natural-language query (the measured failure mode: the phrase must
        appear verbatim in title or content). Each term contributes a LIKE on
        title and content; more matching terms rank higher.

        Each candidate also carries its recency metadata under
        ``TEMPORAL_METADATA_PREFIX`` as a ``TemporalFields``: ``created_at``
        always, ``updated_at`` only when the schema declares that column. The
        raw columns are not left on the row — the view is the only temporal key,
        so a candidate dict gains one prefixed key and no data column it never
        asked for.

        Never raises. Returns [] both when there are no matches and when the
        read fails; the caller distinguishes the two through ``last_error``.
        """
        self.last_error = None
        conn = self._get_connection()
        if conn is None:
            self._fail("engram_unavailable", "could not open the database read-only")
            return []

        # Split on whitespace, keep alphanumeric core, drop noise words and
        # duplicates; cap the term count so a huge query cannot explode the SQL.
        stop = {"the", "a", "an", "of", "and", "or", "to", "in", "for", "on",
                "with", "is", "are", "how", "what", "de", "la", "el", "y", "en", "para"}
        terms = []
        seen = set()
        for raw in query.lower().split():
            term = "".join(ch for ch in raw if ch.isalnum())
            if not term or term in stop or term in seen or len(term) < 3:
                continue
            seen.add(term)
            terms.append(term)
        terms = terms[:8]
        if not terms:
            return []

        try:
            columns = self._observation_columns()
            temporal_sql, has_updated_at = self._temporal_select(columns)
            cursor = conn.cursor()
            # One LIKE per (term, column); every match adds 1 to the score, so
            # observations matching more terms rank first.
            matches = []
            params: list = []
            for term in terms:
                like = f"%{term}%"
                matches.append("(title LIKE ? OR content LIKE ?)")
                params.extend([like, like])
            where = " OR ".join(matches)
            score = " + ".join(
                f"(CASE WHEN title LIKE ? THEN 1 ELSE 0 END)"
                f" + (CASE WHEN content LIKE ? THEN 1 ELSE 0 END)"
                for _ in terms
            )
            score_params: list = []
            for term in terms:
                like = f"%{term}%"
                score_params.extend([like, like])
            # The pre-existing tie-break is the newest first. created_at is the
            # documented column this read has always ordered by, so it stays
            # mandatory: dropping it silently would hide the schema drift the
            # tool path reports as engram_read_failed.
            sql = f"""
                SELECT id, title, content, ({score}) AS keyword_score{temporal_sql}
                FROM observations
                WHERE deleted_at IS NULL
                  AND ({where})
                ORDER BY keyword_score DESC, created_at DESC
                LIMIT ?
            """
            cursor.execute(sql, params + score_params + [top_k])
            rows = cursor.fetchall()
            for r in rows:
                r.setdefault("keyword_score", 0.0)
                try:
                    r["keyword_score"] = float(r["keyword_score"])
                except (TypeError, ValueError):
                    r["keyword_score"] = 0.0
                self._attach_temporal_view(r, has_updated_at)
            return rows
        except Exception as e:
            self._fail("engram_read_failed", f"{type(e).__name__}: {e}")
            return []

    def corpus(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """The bounded, deterministic corpus read behind the opt-in semantic
        candidate expansion (product-evolution E3b, S13).

        Candidate-shaped rows -- exactly ``id``, ``title`` and ``content`` --
        from the non-deleted observations, ordered by ``id`` ascending (the
        store's own primary-key order: deterministic and stable across runs,
        so two reads of one store are byte-identical). The rows carry no
        temporal view: the expansion merge reads ``id``/``title``/``content``
        only, and a merged row must not gain a key the result contract does
        not carry.

        Cost bound: at most ``limit`` rows, enforced by SQL ``LIMIT`` -- the
        read never loads the whole store unbounded. ``limit`` ``None`` (the
        default) resolves ``DEFAULT_EXPANSION_POOL`` (200, the documented
        constant); callers that want the ``RHIZOMA_EXPANSION_POOL`` override
        pass ``resolve_expansion_pool()`` explicitly. A ``limit`` of 0 or
        below is an empty corpus: no expansion, no raise.

        Never raises: a failed read records ``last_error`` and returns ``[]``,
        exactly like ``candidates`` and ``get``.
        """
        self.last_error = None
        conn = self._get_connection()
        if conn is None:
            self._fail("engram_unavailable", "could not open the database read-only")
            return []
        if limit is None:
            limit = DEFAULT_EXPANSION_POOL
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            limit = DEFAULT_EXPANSION_POOL
        if limit <= 0:
            return []
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, title, content FROM observations "
                "WHERE deleted_at IS NULL "
                "ORDER BY id ASC "
                "LIMIT ?",
                (limit,),
            )
            return cursor.fetchall()
        except Exception as e:
            self._fail("engram_read_failed", f"{type(e).__name__}: {e}")
            return []

    def get(self, obs_id: int) -> Optional[Dict[str, Any]]:
        """
        Returns one observation by id, or None when absent or soft-deleted.

        Read-only and parameterised, same table and same deleted_at filter as
        candidates(); complements it with the single-row lookup find_related
        needs to resolve an observation it was given by id. Never raises.
        Returns None both for absent/soft-deleted ids and for failed reads;
        the caller distinguishes the two through ``last_error``.

        Deliberately unchanged by the temporal projection: its dict is exactly
        ``{id, title, content}``, which ``tests/test_find_related.py`` pins, and
        ``find_related`` resolves an observation's neighbours from content alone.
        The recency view belongs to ``candidates``, the read that feeds a ranking.
        """
        self.last_error = None
        conn = self._get_connection()
        if conn is None:
            self._fail("engram_unavailable", "could not open the database read-only")
            return None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, title, content FROM observations "
                "WHERE id = ? AND deleted_at IS NULL",
                (obs_id,),
            )
            return cursor.fetchone()
        except Exception as e:
            self._fail("engram_read_failed", f"{type(e).__name__}: {e}")
            return None

    def __del__(self):
        if self._conn:
            self._conn.close()
