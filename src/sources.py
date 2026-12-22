import sqlite3
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union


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


# The opt-in indexed bound of ``EngramSource.candidates`` (odd/tasks/s3-followups.md,
# T3 / S3): the LIKE OR-join replaced by a prebuilt inverted index when enabled.
# Same knob rule as ``RHIZOMA_ANN`` / ``RHIZOMA_KEYWORD_INDEX`` (rhizoma_core):
# only the literal ``1`` (surrounding whitespace ignored) turns it on, and an
# explicit constructor argument wins over the environment. No legacy alias: the
# knob is new, and the default (off) is the shipped LIKE OR-join path, byte for
# byte.
ENGRAM_BOUND_ENV: str = "RHIZOMA_ENGRAM_BOUND"


def resolve_engram_bound(
    env: Optional[Dict[str, str]] = None, explicit: Optional[bool] = None
) -> bool:
    """Whether ``EngramSource.candidates`` may answer through the indexed bound.

    The knob rule of ``RHIZOMA_ANN`` field for field: only the literal ``1``
    (whitespace ignored) in ``RHIZOMA_ENGRAM_BOUND`` turns it on, and an
    explicit argument wins over the environment. Every other value -- unset,
    blank, ``0``, ``true``, ``yes``, a typo -- leaves it off instead of
    raising: the shipped LIKE OR-join is the default path, and a mistyped
    diagnostic must not cost a query.
    """
    if explicit is not None:
        return bool(explicit)
    source = os.environ if env is None else env
    return str(source.get(ENGRAM_BOUND_ENV, "")).strip() == "1"


# The bound's token space: lowercase alphanumeric runs, the same shape
# ``EngramSource.candidates`` extracts from a query (its terms keep the
# alphanumeric core only). A query term the bound can represent is exactly a
# single token of this space; anything else (non-ASCII, punctuation-fused)
# declines to the LIKE OR-join. The bound is token-exact while the SQL path is
# a substring scan (``title LIKE '%term%'``), so a term that is a proper
# substring of some indexed token also declines (audit S1, odd/tasks/s4-a.md):
# the bound never silently narrows the search semantics to win speed.
_BOUND_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _bound_doc_tokens(text: str) -> List[str]:
    """The bound's tokens for one stored column: lowercase alphanumeric runs."""
    return _BOUND_TOKEN_RE.findall(text.lower())


def _bound_recency_key(row: Dict[str, Any]) -> tuple:
    """The ``ORDER BY created_at DESC`` reading of one row's stored value.

    SQLite orders stored values ASC as NULL < numeric < TEXT (BINARY collation,
    byte-wise); ``ORDER BY ... DESC`` reverses that order, and UTF-8 byte order
    equals codepoint order, so Python's string comparison reproduces SQLite's
    text order. The bound sorts ``(score, key)`` with ``reverse=True`` -- the
    full tuple descending -- which is exactly ``ORDER BY keyword_score DESC,
    created_at DESC``. A store whose schema has no ``created_at`` column never
    gets a bound: the build read fails there exactly as the default read does,
    the bound declines, and the LIKE OR-join records the same error.
    """
    value = row.get("created_at")
    if value is None:
        return (0, 0.0, "")
    if isinstance(value, (int, float)):
        return (1, float(value), "")
    return (2, 0.0, str(value))


class _EngramBound:
    """The prebuilt inverted index and its scoring payload (derived data).

    ``postings`` maps each document token to the set of row ids holding it --
    the inverted index the bound's candidate union walks, built in the shipped
    index's own token-exact pattern (the ``candidate_store`` bound's); the
    bound keeps its index local to this module because the shipped index's
    import hygiene pins it to the sanctioned opt-in hosts. ``tokens`` is the
    set of distinct indexed tokens. ``ambiguous`` is the precomputed
    substring-ambiguity set (T4, odd/tasks/s4-audit.md): every string of
    length >= 3 that is a *proper* substring of some indexed token -- the exact
    set of query terms the audit S1 decline rule must decline, because the
    bound is token-exact while the SQL path is a substring scan. The decline
    gate is a single O(1) membership test per term against this set instead of
    an O(vocabulary) substring scan per term (the measured natural-corpus
    regression, 0.94x). ``payload`` maps each row id to ``(row, title_tokens,
    content_tokens)``, the row as the store returned it plus the scorer's own
    column token sets (the lowercase alphanumeric runs of each column), so
    scoring a hit is a whole-token membership test -- exact for every accepted
    term, because the decline gate sends every term that is a proper substring
    of an indexed token to the SQL path (S2, odd/tasks/s5-big-o.md). Derived
    data: never persisted, rebuilt whenever the store's fingerprint changes.
    """

    __slots__ = ("postings", "payload", "tokens", "ambiguous", "has_updated_at")

    def __init__(self, postings: Dict[str, set],
                 payload: Dict[Any, Tuple[Any, frozenset, frozenset]],
                 tokens: set,
                 ambiguous: set,
                 has_updated_at: bool):
        self.postings = postings
        self.payload = payload
        self.tokens = tokens
        self.ambiguous = ambiguous
        self.has_updated_at = has_updated_at


class EngramSource:
    """
    Read-only access to the Engram SQLite database.
    """

    def __init__(self, db_path: Optional[str] = None, *,
                 bound: Optional[bool] = None):
        if db_path is None:
            self.db_path = os.path.expanduser("~/.engram/engram.db")
        else:
            self.db_path = os.path.expanduser(db_path)

        # The opt-in indexed bound (odd/tasks/s3-followups.md, T3 / S3),
        # resolved from ``RHIZOMA_ENGRAM_BOUND`` when the argument is ``None``
        # -- the ``ann``/``RHIZOMA_ANN`` knob rule field for field. Off by
        # default: the shipped LIKE OR-join is then exactly what it was. On,
        # ``candidates`` answers through the prebuilt inverted index whenever
        # the query is representable, and declines to the LIKE OR-join
        # otherwise (see ``_bound_candidates``).
        self.bound = resolve_engram_bound(explicit=bound)
        # Single-slot cache of the bound: ``(fingerprint, _EngramBound)``. The
        # fingerprint is the store file's O(1) stat signal; an entry is reused
        # only while it matches, so a search over an unchanged store never
        # re-enumerates the rows. A ``None`` fingerprint is never trusted.
        self._bound_cache: Optional[Tuple[Any, Any]] = None
        # Diagnostic: whether the last ``candidates`` call answered through the
        # bound. The bench and the tests read it to tell an engaged bound from
        # a silent decline; it is never part of the result contract.
        self._bound_last_used = False
        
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

        With the opt-in bound on (``bound=True`` or ``RHIZOMA_ENGRAM_BOUND=1``),
        a representable query answers through the prebuilt inverted index
        instead of the LIKE OR-join -- byte-identically, wherever the bound
        covers every match (see ``_bound_candidates`` for the contract and the
        decline rules). Off -- the shipped default -- the LIKE OR-join below is
        exactly what it was.
        """
        self.last_error = None
        self._bound_last_used = False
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

        if self.bound:
            # The opt-in indexed bound (T3 / S3): the postings union names the
            # rows to score, never the whole corpus; the scoring and ranking
            # are the LIKE OR-join's own, so the output is byte-identical
            # wherever the bound covers every match. A decline (``None``) runs
            # the LIKE OR-join below untouched -- the shipped path byte for
            # byte.
            selected = self._bound_candidates(terms, top_k)
            if selected is not None:
                self._bound_last_used = True
                return selected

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

    # --- the opt-in indexed bound (odd/tasks/s3-followups.md, T3 / S3) -------

    def _bound_fingerprint(self) -> Optional[Tuple[Any, ...]]:
        """The O(1) change signal of the store: the main file's stat plus the
        ``-wal`` file's stat.

        Engram is the system of record and writes out of process, so the bound
        cannot hook a write counter the way ``LocalStore.content_fingerprint``
        does; the file's stat is the O(1) fingerprint available from outside.
        ``None`` when the main file cannot be stat'ed -- a missing fingerprint
        is never trusted, so the cache rebuilds every call (correct, if slower).

        The WAL leg (audit S2, odd/tasks/s4-a.md): in WAL mode a committed
        write can sit in the ``-wal`` file without changing the main file's
        size or mtime, so the main file's stat alone is blind to it. The
        fingerprint therefore also carries the ``-wal`` file's
        ``(exists, mtime_ns, size)`` -- ``None`` when it is absent. A commit
        creates or grows the ``-wal`` file and changes the signal; a
        checkpoint moves the data back into the main file (its stat changes)
        and removes the ``-wal`` file (the signal changes back), so both
        directions invalidate. ``PRAGMA data_version`` would be a third
        signal, but the two stats are O(1) syscalls on every query while the
        pragma needs a connection round-trip; the stat legs cover the WAL
        blind spot the audit named.

        Caveat (documented, not hidden): a write inside the same mtime tick
        with the same file size is invisible to the signal; the next stat
        change rebuilds. The same best-effort posture as the ``None`` case of
        ``LocalStore.content_fingerprint``.
        """
        try:
            st = os.stat(self.db_path)
        except OSError:
            return None
        wal_stat: Optional[Tuple[int, int]] = None
        try:
            wst = os.stat(self.db_path + "-wal")
        except OSError:
            wst = None
        if wst is not None:
            wal_stat = (wst.st_mtime_ns, wst.st_size)
        return (st.st_mtime_ns, st.st_size, wal_stat)

    def _build_bound(self) -> Optional[_EngramBound]:
        """One pass over the non-deleted rows: the index plus the payload.

        Returns ``None`` when the pool cannot be represented exactly -- an
        unhashable or duplicate id, a title/content the store holds as neither
        text nor NULL -- and lets a failed read raise: the caller declines and
        the LIKE OR-join records the same error through ``last_error``.
        """
        conn = self._get_connection()
        if conn is None:
            return None
        columns = self._observation_columns()
        has_updated_at = "updated_at" in columns
        temporal_sql, _ = self._temporal_select(columns)
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT id, title, content{temporal_sql} FROM observations "
            "WHERE deleted_at IS NULL ORDER BY id ASC"
        )
        rows = cursor.fetchall()
        payload: Dict[Any, Tuple[Any, str, str]] = {}
        postings: Dict[str, set] = {}
        for row in rows:
            row_id = row["id"]
            try:
                hash(row_id)
            except TypeError:
                return None
            if row_id in payload:
                # The index is keyed by id; a duplicate id cannot be
                # represented, and the LIKE OR-join scores both rows.
                return None
            title = row["title"]
            content = row["content"]
            if title is not None and not isinstance(title, str):
                return None
            if content is not None and not isinstance(content, str):
                return None
            # A NULL column matches no LIKE and no substring: it normalizes to
            # the empty text the scorer reads, never to a value.
            title_norm = title if isinstance(title, str) else ""
            content_norm = content if isinstance(content, str) else ""
            # The scorer's own column token sets (S2, odd/tasks/s5-big-o.md):
            # the bound scores an accepted term with a whole-token membership
            # test -- O(h·T) instead of the O(h·T·L) per-(hit, term, column)
            # substring checks -- which is exact because the decline gate
            # sends every term that is a proper substring of an indexed token
            # to the LIKE OR-join.
            title_tokens = frozenset(_bound_doc_tokens(title_norm))
            content_tokens = frozenset(_bound_doc_tokens(content_norm))
            payload[row_id] = (row, title_tokens, content_tokens)
            for token in title_tokens:
                postings.setdefault(token, set()).add(row_id)
            for token in content_tokens:
                postings.setdefault(token, set()).add(row_id)
        # The substring-ambiguity set (T4, odd/tasks/s4-audit.md): every
        # string of length >= 3 that is a *proper* substring of some indexed
        # token. This is the exact set of query terms the audit S1 decline
        # rule must decline (the bound is token-exact, the SQL path is a
        # substring scan), precomputed once here so the per-query decline gate
        # is an O(1) membership test instead of an O(vocabulary) substring
        # scan -- the natural-corpus regression the bound must not have.
        # Length >= 3 because ``candidates`` drops every term shorter than 3,
        # so a shorter string can never be a query term; a token shorter than
        # 4 has no proper substring of length >= 3 and contributes nothing.
        ambiguous: set = set()
        for token in postings:
            length = len(token)
            if length < 4:
                continue
            for i in range(length):
                for j in range(i + 3, length + 1):
                    substring = token[i:j]
                    if substring != token:
                        ambiguous.add(substring)
        return _EngramBound(postings=postings, payload=payload,
                            tokens=set(postings), ambiguous=ambiguous,
                            has_updated_at=has_updated_at)

    def _bound_candidates(
        self, terms: List[str], top_k: int
    ) -> Optional[List[Dict[str, Any]]]:
        """The opt-in indexed bound of ``candidates``, or ``None`` to decline.

        Returns the exact rows the LIKE OR-join would return for these *terms*
        and *top_k*, in the same order, or ``None`` when the bound declines --
        every decline is an exactness guarantee, not a failure path: the caller
        then runs the untouched LIKE OR-join.

        The bound (the ``candidate_store._indexed_selection`` pattern, for the
        Engram read). One pass over the non-deleted rows builds the inverted
        index (token -> row ids) plus a per-id payload of the scorer's own
        column token sets; a query's candidate set is the union of its terms'
        postings -- never the full corpus -- each hit is scored with the SQL's
        own arithmetic (one point per ``title``/``content`` hit), and the hits
        are ranked with the SQL's own ``ORDER BY keyword_score DESC,
        created_at DESC`` reading.

        Whole-token scoring (S2, odd/tasks/s5-big-o.md): the bound scores a
        hit with a whole-token set membership test, O(h·T), instead of the
        per-(hit, term, column) substring checks, O(h·T·L). The two agree
        exactly on every accepted query: an accepted term is never a proper
        substring of any indexed token (the decline gate below sends those to
        the LIKE OR-join), so for an accepted term ``term in column`` (the
        SQL's substring reading) is exactly ``term in column_tokens`` (the
        bound's membership reading). The scoring arithmetic -- one point per
        (term, column) hit -- and the ``ORDER BY`` reading are unchanged.

        Substring equivalence (audit S1, odd/tasks/s4-a.md): the bound is
        token-exact while the SQL path is a substring scan (``title LIKE
        '%term%'``), so "deploy" matches "deployment" in SQL but not in the
        index. The bound therefore declines whenever a query term is a proper
        substring of some indexed token: substring semantics always fall back
        to the untouched LIKE OR-join, and the bound never silently narrows
        the search to win speed. The check is an O(1) membership test per term
        against the bound's precomputed ambiguity set (T4) -- the set of every
        proper substring (length >= 3) of every indexed token, built once with
        the index -- so a declining natural query pays the LIKE OR-join and
        nothing more (no regression), and whole-token queries -- the common
        case, and the one the bench measures -- keep the speedup.

        The O(1) invalidation (the ``LocalStore.content_fingerprint`` posture).
        Engram is the system of record and writes out of process, so the bound
        cannot hook a write counter; the store file's stat -- ``(mtime_ns,
        size)`` -- plus the ``-wal`` file's stat (audit S2: a committed write
        can sit in the WAL without touching the main file's stat) is the O(1)
        fingerprint available from outside. An unchanged store reuses the
        cached index and never re-enumerates the rows; a changed fingerprint
        rebuilds exactly once. A ``None`` fingerprint (the file cannot be
        stat'ed) is never trusted: the cache rebuilds every call, which is
        correct, if slower.

        Decline rules, each returning ``None`` (the cache is only ever
        refreshed with a valid index, never corrupted by a decline): a
        query term the bound's token space cannot represent as a single token
        (non-ASCII, punctuation-fused); a query term that is a proper
        substring of some indexed token (the LIKE OR-join's substring
        semantics stay the default path's); a non-positive ``top_k`` (the LIKE
        OR-join's ``LIMIT`` semantics stay the default path's); a row with an
        unhashable or duplicate id; a title/content the store holds as neither
        text nor NULL; a build read that fails (the LIKE OR-join then records
        the same error through ``last_error``).
        """
        # The term gate: every term must be a single bound token, or the bound
        # cannot represent the query and the LIKE OR-join runs instead.
        for term in terms:
            if _BOUND_TOKEN_RE.findall(term) != [term]:
                return None
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            # The LIKE OR-join's ``LIMIT`` semantics (0 -> no rows, negative
            # -> no limit, a non-integer -> the store's own error) stay the
            # default path's.
            return None
        fingerprint = self._bound_fingerprint()
        cache = self._bound_cache
        if fingerprint is not None and cache is not None and cache[0] == fingerprint:
            # O(1) hit: reuse the cached index and payload; never re-read.
            bound = cache[1]
        else:
            try:
                bound = self._build_bound()
            except Exception:
                # A build failure is the LIKE OR-join's to report: it runs
                # below and records the same error through ``last_error``.
                return None
            if bound is None:
                return None
            self._bound_cache = (fingerprint, bound)
        # The substring gate (audit S1, T4): the bound is token-exact, the SQL
        # path is a substring scan. A term that is a proper substring of some
        # indexed token ("deploy" vs "deployment") would silently drop the
        # substring matches, so the bound declines and the LIKE OR-join runs.
        # The check is an O(1) membership test per term against the precomputed
        # ambiguity set -- every proper substring (length >= 3) of every indexed
        # token, built once with the index -- so a declining natural query pays
        # the LIKE OR-join and nothing more (no regression), and whole-token
        # queries keep the speedup.
        for term in terms:
            if term in bound.ambiguous:
                return None
        # The candidate set: the union of the query terms' postings -- never
        # the full corpus. Sorted by id so a tie keeps a deterministic order.
        candidate_ids: set = set()
        for term in terms:
            candidate_ids.update(bound.postings.get(term, ()))
        scored: List[Tuple[float, Dict[str, Any]]] = []
        try:
            for row_id in sorted(candidate_ids):
                row, title_tokens, content_tokens = bound.payload[row_id]
                # The SQL's own arithmetic: one point per (term, column) hit,
                # exactly the ``keyword_score`` the LIKE OR-join computes.
                # Whole-token membership is exact for every accepted term:
                # the decline gate above sent every term that is a proper
                # substring of an indexed token to the LIKE OR-join (S2).
                score = 0
                for term in terms:
                    if term in title_tokens:
                        score += 1
                    if term in content_tokens:
                        score += 1
                if score <= 0:
                    continue
                scored.append((float(score), row))
        except TypeError:
            # Ids the sort cannot order (mixed types): decline, the LIKE OR-join
            # runs instead.
            return None
        if not scored:
            return []
        # ``ORDER BY keyword_score DESC, created_at DESC``: the full
        # ``(score, recency)`` tuple descending. Ties keep the id-ascending
        # order the candidate walk built (the stable sort); SQLite's own tie
        # order is unspecified, so the exactness contract covers tie-free
        # pools -- the bench and the tests measure at distinct recency.
        scored.sort(key=lambda item: (item[0], _bound_recency_key(item[1])),
                    reverse=True)
        results: List[Dict[str, Any]] = []
        for score, row in scored[:top_k]:
            # A copy: the payload's row is cached and must keep its raw
            # temporal columns for the next call.
            result = dict(row)
            result["keyword_score"] = score
            self._attach_temporal_view(result, bound.has_updated_at)
            results.append(result)
        return results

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
