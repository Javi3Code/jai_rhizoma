"""The opt-in indexed bound of ``EngramSource.candidates`` (T3 / S3).

Spec: `odd/tasks/s3-followups.md`, S3 -- «EngramSource.candidates hace un LIKE
OR-join sin FTS; darle su propio bound opt-in medido (mismo patrón que
KeywordIndex), con bench y byte-equality.»

What these tests pin:

* the knob ``RHIZOMA_ENGRAM_BOUND`` follows the ``RHIZOMA_ANN`` /
  ``RHIZOMA_KEYWORD_INDEX`` literal-1 rule field for field: only the literal
  ``1`` (surrounding whitespace ignored) turns it on, an explicit constructor
  argument wins over the environment, and every other value leaves the shipped
  LIKE OR-join as the default path;
* with the knob unset the bound never engages -- the LIKE OR-join path runs
  unchanged and its output is byte-identical;
* with the bound on, the indexed path engages on representable queries and its
  output is byte-identical to the LIKE OR-join on a fair like-for-like corpus
  (whole-token queries, distinct recency, no ties): same ids, same scores,
  same order, same temporal view;
* the bound declines the queries it cannot represent exactly (an index
  stopword, a non-ASCII term, a non-positive ``top_k``, a schema without
  ``created_at``) and the LIKE OR-join answers them, recording the same
  ``last_error``;
* O(1) invalidation: an unchanged store reuses the cached index (no rebuild,
  and the cached payload is never mutated by a result), a store mutation
  rebuilds exactly once, and the rebuilt index sees the new row;
* substring equivalence (audit S1): the bound declines whenever a query term
  is a proper substring of some indexed token ("deploy" vs "deployment"), so
  the LIKE OR-join's substring semantics are never silently changed -- the
  bound's output is byte-equal to the LIKE OR-join's on prefix, suffix,
  compound and partial queries, and whole-token queries still engage;
* WAL invalidation (audit S2): the fingerprint covers the ``-wal`` file, so a
  committed write sitting in the WAL (main file stat unchanged) rebuilds the
  index and the next query sees the new row immediately;
* the bound never raises: a missing store records the same ``last_error`` the
  default path records;
* S2 (odd/tasks/s5-big-o.md): the bound's scoring is a whole-token set
  membership test -- the payload carries each hit's column token sets, not the
  lowercased columns -- and is byte-identical to the per-(hit, term, column)
  substring scoring it replaces on every accepted (whole-token) query, while
  substring queries still decline to the LIKE OR-join.

Nothing here reads ``~/.engram``: every database is a synthetic SQLite file
built inside ``tmp_path``.
"""

import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "src"))

from rhizoma_core import resolve_keyword_index  # noqa: E402
from sources import (  # noqa: E402
    ENGRAM_BOUND_ENV,
    EngramSource,
    resolve_engram_bound,
)

# The literal-1 rule, case for case: only ``1`` (whitespace ignored) is on.
# The same table ``tests/test_knob_parity.py`` pins for the keyword knob.
KNOB_VALUES = [
    (None, False),  # unset
    ("", False),  # blank
    ("0", False),
    ("true", False),  # a spelling that looks set and is not
    ("yes", False),
    ("on", False),
    ("1", True),
    (" 1 ", True),  # surrounding whitespace ignored
    ("1\n", True),
    ("01", False),  # not the literal 1
    ("2", False),
    ("11", False),
]


def iso(seconds: int) -> str:
    """The ISO-8601 text form Engram stores, one second apart per call."""
    moment = datetime.fromtimestamp(1_700_000_000 + seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_db(tmp_path, rows, *, with_created_at=True, with_updated_at=False,
            wal=False):
    """Build a synthetic ``observations`` table and return its path.

    The same shape ``tests/test_temporal_relevance.py`` builds: the real
    Engram schema is not ours, and ``updated_at`` may not exist at all. With
    ``wal=True`` the store is put in WAL journal mode -- the mode the audit
    (S2) found the stat fingerprint blind to: a committed write can sit in
    the ``-wal`` file without changing the main file's size or mtime.
    """
    path = tmp_path / "engram.db"
    conn = sqlite3.connect(str(path))
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        column_sql = ["id INTEGER PRIMARY KEY", "title TEXT", "content TEXT"]
        if with_created_at:
            column_sql.append("created_at TEXT")
        if with_updated_at:
            column_sql.append("updated_at TEXT")
        column_sql.append("deleted_at TEXT")
        conn.execute(f"CREATE TABLE observations ({', '.join(column_sql)})")

        names = ["id", "title", "content"]
        if with_created_at:
            names.append("created_at")
        if with_updated_at:
            names.append("updated_at")
        names.append("deleted_at")
        placeholders = ", ".join("?" for _ in names)
        for row in rows:
            conn.execute(
                f"INSERT INTO observations ({', '.join(names)}) VALUES ({placeholders})",
                [row.get(name) for name in names],
            )
        conn.commit()
    finally:
        conn.close()
    return str(path)


def fair_rows():
    """A fair like-for-like pool: whole-token queries, distinct recency, no ties.

    Three query tokens (``q0000``..``q0002``), each naming exactly four rows;
    half of each block carries the token in both title and content (a
    two-point score), the rest title-only (one point). The filler vocabulary
    (``ftok000``..``ftok009``) is fixed-width and shares no characters with
    the query tokens, so no filler word contains a query token as a substring:
    the token-exact bound and the LIKE OR-join name exactly the same rows.
    Every ``created_at`` is distinct, so the ordering has no ties. One
    soft-deleted row carries a query token: both arms must exclude it.
    """
    rows = []
    for i in range(12):
        token = f"q{i // 4:04d}"
        title = f"{token} ftok{i % 10:03d}"
        if i % 2 == 0:
            content = f"{token} ftok{(i + 1) % 10:03d}"
        else:
            content = f"ftok{(i + 2) % 10:03d} ftok{(i + 3) % 10:03d}"
        rows.append({
            "id": i + 1,
            "title": title,
            "content": content,
            "created_at": iso(i),
        })
    rows.append({
        "id": 100,
        "title": "q0000 deleted",
        "content": "q0000 gone",
        "created_at": iso(500),
        "deleted_at": iso(400),
    })
    return rows


# --- the knob: the literal-1 rule, field for field --------------------------


@pytest.mark.parametrize("value,expected", KNOB_VALUES)
def test_knob_follows_the_ann_literal_1_rule(value, expected):
    """Only the literal ``1`` (whitespace ignored) in ``RHIZOMA_ENGRAM_BOUND``
    turns the bound on; every other value leaves it off instead of raising."""
    env = {} if value is None else {ENGRAM_BOUND_ENV: value}
    assert resolve_engram_bound(env=env) is expected


@pytest.mark.parametrize("value,expected", KNOB_VALUES)
def test_knob_parity_with_the_keyword_index_resolver(value, expected):
    """The bound's knob agrees with ``resolve_keyword_index`` on the same
    value: the same rule, field for field, each on its own variable."""
    bound_env = {} if value is None else {ENGRAM_BOUND_ENV: value}
    keyword_env = {} if value is None else {"RHIZOMA_KEYWORD_INDEX": value}
    assert resolve_engram_bound(env=bound_env) is resolve_keyword_index(env=keyword_env)
    assert resolve_engram_bound(env=bound_env) is expected


def test_explicit_argument_wins_over_the_environment():
    """An explicit ``bound`` argument wins over the environment, both ways --
    the rule ``resolve_keyword_index`` and ``resolve_ann_settings`` follow."""
    assert resolve_engram_bound(env={ENGRAM_BOUND_ENV: "1"}, explicit=False) is False
    assert resolve_engram_bound(env={}, explicit=True) is True


# --- the default path: off, byte-identical ----------------------------------


def test_default_path_is_off_and_never_touches_the_bound(tmp_path, monkeypatch):
    """With the knob unset the bound is off: the LIKE OR-join runs unchanged,
    its output is the shipped one, and no bound state is ever created."""
    monkeypatch.delenv(ENGRAM_BOUND_ENV, raising=False)
    db = make_db(tmp_path, fair_rows())
    source = EngramSource(db_path=db)
    assert source.bound is False
    rows = source.candidates("q0000", top_k=10)
    assert source._bound_last_used is False
    assert source._bound_cache is None
    # The shipped LIKE OR-join order: score desc, created_at desc.
    assert [r["id"] for r in rows] == [3, 1, 4, 2]
    assert [r["keyword_score"] for r in rows] == [2.0, 2.0, 1.0, 1.0]


# --- the bound: engaged, byte-identical -------------------------------------


def test_bound_engages_and_is_byte_identical_to_the_like_or_join(
    tmp_path, monkeypatch
):
    """With the knob on, the indexed path answers representable queries and
    its output is byte-identical to the LIKE OR-join: same ids, same scores,
    same order, same temporal view -- on every shape of query."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, fair_rows())
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)
    assert bound.bound is True

    # (query, top_k, engaged): the representable queries engage the bound;
    # the stopword-only query has no terms and the non-positive top_k declines.
    cases = [
        ("q0000", 10, True),
        ("q0000 q0001", 10, True),
        ("q0002", 2, True),
        ("zzznomatch", 10, True),  # a term the gate accepts, zero overlap
        ("the of", 10, False),  # no surviving term: no read at all
        ("q0000", 0, False),  # the LIMIT semantics stay the default's
    ]
    for query, top_k, engaged in cases:
        expected = default.candidates(query, top_k=top_k)
        actual = bound.candidates(query, top_k=top_k)
        assert actual == expected, f"bound output differs for {query!r}"
        assert bound._bound_last_used is engaged


def test_bound_declines_queries_it_cannot_represent(tmp_path, monkeypatch):
    """A term the bound's token space cannot represent (non-ASCII) declines
    the bound, and the LIKE OR-join answers it -- with the LIKE OR-join's own
    result, not an empty one. A term that is a proper substring of an indexed
    token ("por" vs "porque") also declines under the audit S1 rule, with the
    LIKE OR-join's own result. A plain whole-token query the bound can
    represent exactly ("ftok000", a token in the fixture and a substring of
    no other token) engages instead and stays byte-identical."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    rows = fair_rows() + [
        {
            "id": 200,
            "title": "por ftok000",
            "content": "porque ftok001",
            "created_at": iso(600),
        },
        {
            "id": 201,
            "title": "café ftok002",
            "content": "mañana ftok003",
            "created_at": iso(700),
        },
    ]
    db = make_db(tmp_path, rows)
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)
    # "café" keeps its non-ASCII core, which the bound's token space cannot
    # represent: the bound declines and the LIKE OR-join answers.
    query = "café latte"
    expected = default.candidates(query, top_k=10)
    assert expected, "the fixture must give the LIKE OR-join something to find"
    actual = bound.candidates(query, top_k=10)
    assert actual == expected, f"declined bound changed the output for {query!r}"
    assert bound._bound_last_used is False
    # "por" is a proper substring of the indexed token "porque": the audit S1
    # rule declines it (the LIKE OR-join's substring semantics stay the
    # default path's) and the LIKE OR-join answers byte-identically.
    query = "por"
    expected = default.candidates(query, top_k=10)
    assert expected, "the fixture must give the LIKE OR-join something to find"
    actual = bound.candidates(query, top_k=10)
    assert actual == expected, f"declined bound changed the output for {query!r}"
    assert bound._bound_last_used is False
    # "ftok000" is a plain whole-token query: the bound engages and is
    # byte-identical to the LIKE OR-join's own result.
    query = "ftok000"
    expected = default.candidates(query, top_k=10)
    assert expected, "the fixture must give the LIKE OR-join something to find"
    actual = bound.candidates(query, top_k=10)
    assert actual == expected, f"bound changed the output for {query!r}"
    assert bound._bound_last_used is True


def test_null_title_and_content_are_scored_identically(tmp_path, monkeypatch):
    """A NULL column matches no LIKE and no substring: both arms score the
    row identically, and the bound's normalized index agrees with the SQL."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    rows = [
        {"id": 1, "title": None, "content": "q0000 solo content", "created_at": iso(0)},
        {"id": 2, "title": "q0000 solo title", "content": None, "created_at": iso(1)},
        {"id": 3, "title": None, "content": None, "created_at": iso(2)},
    ]
    db = make_db(tmp_path, rows)
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)
    for query in ["q0000", "q0000 solo"]:
        assert bound.candidates(query, top_k=10) == default.candidates(query, top_k=10)


def test_bound_declines_when_the_schema_lacks_created_at(tmp_path, monkeypatch):
    """A store without the documented ``created_at`` column: the bound declines
    (its build read fails like the default's) and the LIKE OR-join records the
    same ``last_error`` it always did."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(
        tmp_path,
        [{"id": 1, "title": "q0000", "content": "q0000"}],
        with_created_at=False,
    )
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)
    expected = default.candidates("q0000", top_k=10)
    actual = bound.candidates("q0000", top_k=10)
    assert actual == expected == []
    assert bound._bound_last_used is False
    assert bound.last_error is not None
    assert bound.last_error.startswith("engram_read_failed")
    assert bound.last_error == default.last_error


def test_bound_on_a_missing_store_records_the_same_error(tmp_path, monkeypatch):
    """The bound never raises: a missing store records the same
    ``engram_unavailable`` the default path records."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    missing = str(tmp_path / "absent.db")
    default = EngramSource(db_path=missing)
    bound = EngramSource(db_path=missing)
    assert bound.candidates("q0000", top_k=10) == []
    assert default.candidates("q0000", top_k=10) == []
    assert bound.last_error == default.last_error
    assert bound.last_error is not None
    assert bound.last_error.startswith("engram_unavailable")
    assert bound._bound_last_used is False


# --- O(1) invalidation -------------------------------------------------------


def test_invalidation_reuses_the_cache_on_an_unchanged_store(tmp_path, monkeypatch):
    """An unchanged store answers from the cached index: the same cache object
    survives the next query (no rebuild), and the cached payload is never
    mutated by a result -- the second call is byte-identical to the first."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, fair_rows())
    bound = EngramSource(db_path=db)
    first = bound.candidates("q0000", top_k=10)
    assert bound._bound_last_used is True
    cached = bound._bound_cache
    assert cached is not None

    second = bound.candidates("q0001", top_k=10)
    assert bound._bound_last_used is True
    # The O(1) hit: the same cached entry, never re-enumerated.
    assert bound._bound_cache is cached
    # The default path agrees on the same query.
    assert second == EngramSource(db_path=db).candidates("q0001", top_k=10)

    # The cached payload survives a result: the temporal view is a copy, so
    # repeating the query is byte-identical (a mutated payload would return
    # an empty temporal view the second time).
    again = bound.candidates("q0000", top_k=10)
    assert again == first


def test_invalidation_rebuilds_after_a_store_mutation(tmp_path, monkeypatch):
    """Engram is the system of record and writes out of process: a mutation
    changes the store's fingerprint, the bound rebuilds exactly once, and the
    rebuilt index sees the new row -- byte-identically to the default path."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, fair_rows())
    bound = EngramSource(db_path=db)
    bound.candidates("q0000", top_k=10)
    cached = bound._bound_cache
    assert cached is not None

    # An external writer inserts a newer two-point row.
    conn = sqlite3.connect(db)
    conn.execute(
        "INSERT INTO observations (id, title, content, created_at) VALUES (?, ?, ?, ?)",
        (50, "q0000 nuevo", "q0000 nuevo", iso(900)),
    )
    conn.commit()
    conn.close()

    after = bound.candidates("q0000", top_k=10)
    assert bound._bound_last_used is True
    # The fingerprint changed: the index was rebuilt, not reused.
    assert bound._bound_cache is not cached
    # The new row leads (score 2, newest), then the old two-point rows by
    # created_at desc, then the one-point rows.
    assert [r["id"] for r in after] == [50, 3, 1, 4, 2]
    # The default path, reading the same store, agrees byte for byte.
    assert after == EngramSource(db_path=db).candidates("q0000", top_k=10)

    # The rebuild happened once: the next query reuses the new entry.
    rebuilt = bound._bound_cache
    bound.candidates("q0001", top_k=10)
    assert bound._bound_cache is rebuilt


# --- substring equivalence (audit S1): the bound never changes LIKE semantics


def substring_rows():
    """A pool where query terms are proper substrings of indexed tokens.

    "deploy" is a proper substring of "deployment", "deploying" and
    "redeploy"; "ploy" is a proper substring of "deployment" and "deploying"
    without being a token anywhere. The LIKE OR-join matches all of them by
    substring; the token-exact bound must decline every such query instead of
    silently dropping the substring matches.
    """
    return [
        {"id": 1, "title": "deployment plan", "content": "the deployment ships",
         "created_at": iso(0)},
        {"id": 2, "title": "deploying now", "content": "deploying the fix",
         "created_at": iso(1)},
        {"id": 3, "title": "redeploy the api", "content": "redeploy at noon",
         "created_at": iso(2)},
        {"id": 4, "title": "deploy the api", "content": "deploy today",
         "created_at": iso(3)},
        {"id": 5, "title": "unrelated", "content": "nothing here",
         "created_at": iso(4)},
    ]


@pytest.mark.parametrize("query", [
    "deploy",        # proper substring of deployment/deploying/redeploy
    "ploy",          # substring of tokens, not a token anywhere
    "deplo",         # prefix of several tokens
    "loyment",       # suffix of deployment
])
def test_bound_declines_substring_queries_and_matches_the_like_or_join(
    tmp_path, monkeypatch, query
):
    """Audit S1: the bound matches whole tokens, the SQL path matches
    substrings. Whenever a query term is a proper substring of some indexed
    token the bound declines, and the LIKE OR-join answers -- byte-equal to
    the default arm, never a silently narrowed result set."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, substring_rows())
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)
    expected = default.candidates(query, top_k=10)
    assert expected, f"the fixture must give the LIKE OR-join something to find for {query!r}"
    actual = bound.candidates(query, top_k=10)
    assert actual == expected, f"bound changed the output for {query!r}"
    assert bound._bound_last_used is False


def test_whole_token_queries_still_engage_the_bound(tmp_path, monkeypatch):
    """The decline rule is substring-only: a query term that is exactly an
    indexed token (never a proper substring of another) still engages the
    bound, byte-identically to the LIKE OR-join."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, substring_rows())
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)
    for query in ["deployment", "deploying", "redeploy", "unrelated"]:
        expected = default.candidates(query, top_k=10)
        assert expected, f"the fixture must give the LIKE OR-join something to find for {query!r}"
        actual = bound.candidates(query, top_k=10)
        assert actual == expected, f"bound changed the output for {query!r}"
        assert bound._bound_last_used is True, f"the bound must engage for {query!r}"


# --- the O(1) decline gate (T4, s4-audit): the precomputed ambiguity set


def test_bound_precomputes_an_exact_ambiguity_set_for_the_o1_decline_gate(
    tmp_path, monkeypatch
):
    """T4 (odd/tasks/s4-audit.md): the natural-corpus bench measured the
    opt-in bound REGRESSING on natural queries (on-arm p50 11.1ms vs off
    10.4ms, 0.94x) because 75/79 queries decline and each paid an
    O(vocabulary) substring scan -- a term tested against every indexed
    token -- on top of the LIKE OR-join it then runs.

    The fix is a precomputed *ambiguity set*: the exact set of query terms
    that are a proper substring of some indexed token, built once with the
    index. The per-query decline gate is then a single O(1) set membership
    test per term, so a declining natural query costs the LIKE OR-join and
    nothing more -- no regression -- while the audit S1 guarantee is
    untouched: a term that is a proper substring of a token still declines
    to the LIKE OR-join, and the bound never drops a LIKE match.

    The set must be exact in BOTH directions, and this test pins it against
    the bound's own token set and through the public decline/engage behavior:

    * it may not MISS a proper substring -- the bound would engage and
      silently drop the LIKE substring matches (an audit S1 violation);
    * it may not INCLUDE a term that is not a proper substring -- the bound
      would decline a query it could answer exactly, which is the regression
      this task exists to remove.

    A term is in the set exactly when it is a proper substring (length >= 3,
    the shortest term ``candidates`` keeps) of some indexed token; a whole
    token that no other token contains is not in the set and engages.
    """
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, substring_rows())
    bound = EngramSource(db_path=db)
    # Build the bound through the public read, then read its derived data.
    bound.candidates("deployment", top_k=10)
    cached = bound._bound_cache
    assert cached is not None, "the bound must be cached after a query"
    ambiguous = cached[1].ambiguous
    tokens = cached[1].tokens

    # The set is exactly the proper substrings (length >= 3) of the indexed
    # tokens -- recomputed here from the bound's own token set, the same
    # definition the gate relies on.
    expected = set()
    for token in tokens:
        length = len(token)
        for i in range(length):
            for j in range(i + 3, length + 1):
                substring = token[i:j]
                if substring != token:
                    expected.add(substring)
    assert isinstance(ambiguous, set)
    assert ambiguous == expected, (
        "the ambiguity set must be exactly the proper substrings (length>=3) "
        "of the indexed tokens"
    )

    # Through the public interface: a term IN the set declines (byte-equal to
    # the LIKE OR-join, never a narrowed result); a whole token OUTSIDE the
    # set engages (byte-equal). The fixture's proper substrings and whole
    # tokens are checked in both directions.
    default = EngramSource(db_path=db)
    for term in ("deploy", "ploy", "ployment", "deplo", "ployi"):
        assert term in ambiguous, f"{term!r} is a proper substring, must be in the set"
        expected_rows = default.candidates(term, top_k=10)
        assert expected_rows, f"the fixture must give the LIKE OR-join a match for {term!r}"
        assert bound.candidates(term, top_k=10) == expected_rows, (
            f"a declining bound changed the output for {term!r}"
        )
        assert bound._bound_last_used is False, f"{term!r} must decline"
    for term in ("deployment", "unrelated", "nothing", "ships", "redeploy"):
        assert term not in ambiguous, (
            f"{term!r} is not a proper substring of any token, must be outside the set"
        )
        expected_rows = default.candidates(term, top_k=10)
        assert expected_rows, f"the fixture must give the LIKE OR-join a match for {term!r}"
        assert bound.candidates(term, top_k=10) == expected_rows, (
            f"the bound changed the output for {term!r}"
        )
        assert bound._bound_last_used is True, f"{term!r} must engage"


# --- WAL invalidation (audit S2): the fingerprint covers the -wal file


def test_wal_committed_write_invalidates_the_cached_index(tmp_path, monkeypatch):
    """Audit S2: in WAL mode a committed write can sit in the ``-wal`` file
    without changing the main file's size or mtime. The fingerprint covers
    the WAL's presence/size/mtime, so the cached index is invalidated and the
    next query sees the new record immediately -- the two-process shape
    (process A queries, process B commits, A's next query sees it) simulated
    in one process with a separate writer connection."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, fair_rows(), wal=True)
    wal_path = db + "-wal"
    bound = EngramSource(db_path=db)
    first = bound.candidates("q0000", top_k=10)
    assert bound._bound_last_used is True
    cached = bound._bound_cache
    assert cached is not None

    main_stat = os.stat(db)

    # Process B: a separate connection commits a newer two-point row. In WAL
    # mode the commit lands in the -wal file; the main file's stat is
    # unchanged, which is exactly the blind spot the audit found.
    writer = sqlite3.connect(db)
    try:
        writer.execute(
            "INSERT INTO observations (id, title, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (50, "q0000 nuevo", "q0000 nuevo", iso(900)),
        )
        writer.commit()
    finally:
        writer.close()

    # The write is committed and visible to a fresh reader, yet the main
    # file's stat did not change: only the -wal file did.
    assert os.path.exists(wal_path), "the WAL-mode commit must leave a -wal file"
    after_stat = os.stat(db)
    assert (after_stat.st_mtime_ns, after_stat.st_size) == (
        main_stat.st_mtime_ns, main_stat.st_size
    ), "the WAL-mode commit must not touch the main file's stat"
    fresh = EngramSource(db_path=db)
    assert any(r["id"] == 50 for r in fresh.candidates("q0000", top_k=10)), \
        "the committed row must be visible to a fresh reader"

    # Process A's next query: the fingerprint changed (the -wal file appeared),
    # so the index rebuilds and the new record is seen immediately.
    after = bound.candidates("q0000", top_k=10)
    assert bound._bound_last_used is True
    assert bound._bound_cache is not cached, \
        "a WAL-committed write must invalidate the cached index"
    assert any(r["id"] == 50 for r in after), \
        "the next query must see the WAL-committed record immediately"
    # The default path, reading the same store, agrees byte for byte.
    assert after == fresh.candidates("q0000", top_k=10)

    # The rebuild happened once: the next query reuses the new entry.
    rebuilt = bound._bound_cache
    bound.candidates("q0001", top_k=10)
    assert bound._bound_cache is rebuilt


def test_wal_checkpoint_invalidates_the_cached_index(tmp_path, monkeypatch):
    """The mirror of the audit case: a checkpoint moves the committed data
    back into the main file and removes the ``-wal`` file. The main file's
    stat changes, so the fingerprint changes and the index rebuilds -- the
    WAL's disappearance is covered by the main file's stat, not missed."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    db = make_db(tmp_path, fair_rows(), wal=True)
    wal_path = db + "-wal"
    bound = EngramSource(db_path=db)
    bound.candidates("q0000", top_k=10)
    cached = bound._bound_cache
    assert cached is not None

    writer = sqlite3.connect(db)
    try:
        writer.execute(
            "INSERT INTO observations (id, title, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (50, "q0000 nuevo", "q0000 nuevo", iso(900)),
        )
        writer.commit()
        # Checkpoint: the WAL's contents move into the main file and the
        # -wal file goes away.
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.commit()
    finally:
        writer.close()

    after = bound.candidates("q0000", top_k=10)
    assert bound._bound_last_used is True
    assert bound._bound_cache is not cached, \
        "a checkpoint must invalidate the cached index"
    assert any(r["id"] == 50 for r in after)
    assert not os.path.exists(wal_path) or os.path.getsize(wal_path) == 0


# --- S2 (odd/tasks/s5-big-o.md): token-set scoring, O(h·T) ------------------

# The bound's token space, recomputed here independently of the implementation:
# lowercase alphanumeric runs, the same shape ``candidates`` extracts from a
# query.
_TOKEN_RUN_RE = re.compile(r"[a-z0-9]+")


def reference_substring_results(rows, terms, top_k):
    """The pre-S2 scoring arithmetic, verbatim: one point per (term, column)
    substring hit over the lowercased columns, hits ranked by
    ``(score, created_at)`` descending, truncated to *top_k*.

    This is the per-(hit, term, column) substring scoring the bound used
    before S2 replaced it with whole-token set lookups. Every accepted query
    term is provably never a proper substring of any indexed token (the
    decline gate sends those to the LIKE OR-join), so the two scorings must
    agree byte for byte on every query the bound accepts.
    """
    scored = []
    for row in rows:
        if row.get("deleted_at") is not None:
            continue
        title = (row.get("title") or "").lower()
        content = (row.get("content") or "").lower()
        score = 0
        for term in terms:
            if term in title:
                score += 1
            if term in content:
                score += 1
        if score <= 0:
            continue
        scored.append((float(score), row))
    scored.sort(key=lambda item: (item[0], item[1].get("created_at")),
                reverse=True)
    return scored[:top_k]


def test_token_set_scoring_is_byte_identical_to_substring_scoring(
    tmp_path, monkeypatch
):
    """S2 (odd/tasks/s5-big-o.md): the bound scores a hit with whole-token
    set membership instead of per-(hit, term, column) substring checks --
    O(h·T) instead of O(h·T·L) -- and the result is byte-identical to the
    substring scoring it replaces on every accepted (whole-token) query: same
    ids, same scores, same order, same truncation, and byte-identical to the
    LIKE OR-join arm. The payload must carry each hit's column token SETS
    (the mechanism the O(h·T) scoring rests on), and substring queries must
    still decline to the LIKE OR-join -- the exactness guarantee the
    equivalence rests on."""
    monkeypatch.setenv(ENGRAM_BOUND_ENV, "1")
    # The substring fixture's ids (1..5) collide with the fair fixture's, so
    # shift them above every fair id: the combined pool keeps a unique id and
    # the list order stays id-ascending (the bound's tie order).
    rows = fair_rows() + [
        {**row, "id": row["id"] + 1000} for row in substring_rows()
    ]
    db = make_db(tmp_path, rows)
    default = EngramSource(db_path=db)
    bound = EngramSource(db_path=db)

    # (query, terms, top_k): the accepted whole-token queries -- single and
    # multi-term, both scorer columns, a no-match term, top_k truncation.
    cases = [
        ("q0000", ["q0000"], 10),
        ("q0000 q0001", ["q0000", "q0001"], 10),
        ("q0000", ["q0000"], 2),  # top_k truncation
        ("deployment", ["deployment"], 10),
        ("redeploy ships", ["redeploy", "ships"], 10),
        ("ftok003", ["ftok003"], 10),
        ("zzznomatch", ["zzznomatch"], 10),  # accepted, zero overlap
    ]
    for query, terms, top_k in cases:
        expected = reference_substring_results(rows, terms, top_k)
        actual = bound.candidates(query, top_k=top_k)
        assert bound._bound_last_used is True, \
            f"the bound must engage for {query!r}"
        assert [r["id"] for r in actual] == [row["id"] for _, row in expected], \
            f"token-set scoring changed the result set for {query!r}"
        assert [r["keyword_score"] for r in actual] == \
            [score for score, _ in expected], \
            f"token-set scoring changed the scores for {query!r}"
        # Byte-identical to the LIKE OR-join arm as well: the flag is invisible.
        assert actual == default.candidates(query, top_k=top_k), \
            f"the bound changed the output for {query!r}"

    # The mechanism: the payload carries each hit's column token SETS -- the
    # data the O(h·T) membership scoring reads -- not the lowercased columns.
    bound.candidates("deployment", top_k=10)
    payload = bound._bound_cache[1].payload
    assert payload, "the fixture must populate the payload"
    for row_id, entry in payload.items():
        assert len(entry) == 3, f"payload entry for id {row_id!r} must be a 3-tuple"
        row, title_tokens, content_tokens = entry
        assert isinstance(title_tokens, (set, frozenset)), (
            "S2: the payload must carry the hit's column token SETS, not the "
            "lowercased columns -- scoring is a membership test"
        )
        assert isinstance(content_tokens, (set, frozenset)), (
            "S2: the payload must carry the hit's column token SETS, not the "
            "lowercased columns -- scoring is a membership test"
        )
        assert title_tokens == frozenset(
            _TOKEN_RUN_RE.findall((row.get("title") or "").lower())
        ), f"title token set for id {row_id!r} must be the column's tokens"
        assert content_tokens == frozenset(
            _TOKEN_RUN_RE.findall((row.get("content") or "").lower())
        ), f"content token set for id {row_id!r} must be the column's tokens"

    # Substring queries still decline: the exactness guarantee the equivalence
    # rests on. The LIKE OR-join answers them, byte-identically.
    for query, terms in [("deploy", ["deploy"]),
                         ("ploy", ["ploy"]),
                         ("ployment", ["ployment"])]:
        expected = reference_substring_results(rows, terms, 10)
        assert expected, \
            f"the fixture must give the substring scorer something to find for {query!r}"
        actual = bound.candidates(query, top_k=10)
        assert bound._bound_last_used is False, f"{query!r} must decline"
        assert actual == default.candidates(query, top_k=10), \
            f"a declining bound changed the output for {query!r}"