"""Source taxonomy and scope normalization/matching (audit S2, task T1).

Spec: ``odd/tasks/audit-improvements.md`` S2 -- separate memory from
knowledge -- with the derived permission and expiry rules from the task
contract. Rules pinned here, and nothing else:

* ``SOURCE_KINDS`` is the seven-kind taxonomy and ``VISIBILITY_LEVELS`` the
  three visibility levels, exactly;
* ``normalize_scope`` accepts a scope mapping or a candidate/item mapping
  carrying a nested ``scope`` and/or ``metadata``, returns the eight keys
  ``kind``, ``project``, ``user``, ``agent``, ``visibility``, ``trust``,
  ``created_at``, ``expires_at``; identities are stripped and empty becomes
  ``None``; ``trust`` clamps to [0.0, 1.0]; timestamps accept epoch numbers or
  ISO-8601 strings (UTC) and normalize to float epoch seconds; an unknown kind
  or visibility raises ``ValueError`` naming the allowed values;
* ``scope_matches`` applies every provided filter field (wildcard when
  absent): exact ``kind``/``project``/``user``/``agent``/``visibility``,
  ``min_trust`` (item >=), inclusive ``since``/``until`` on ``created_at``
  when the item has one, ``include_private`` and ``include_expired``;
* expiry: ``expires_at <= now`` is excluded unless ``include_expired``;
* the private rule: a ``private`` item matches only when the filter carries
  the same ``agent`` or the same ``user`` as the item declares; an item
  declaring neither identity matches only ``include_private=True``;
  ``shared``/``public``/no visibility are visible to any matching filter;
* no filter (``None`` or empty) matches plain items; items without scope
  metadata are unaffected.

Stdlib only; no test opens a socket or touches ``~/.engram/engram.db``.
"""

import os
import sys
from datetime import datetime, timezone

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
sys.path.append(SRC)

from candidate_store import (  # noqa: E402  (path setup must run first)
    SOURCE_KINDS,
    VISIBILITY_LEVELS,
    Candidate,
    normalize_scope,
    scope_matches,
)

SCOPE_KEYS = {
    "kind",
    "project",
    "user",
    "agent",
    "visibility",
    "trust",
    "created_at",
    "expires_at",
}


def _utc(text):
    """The epoch seconds of an ISO-8601 instant, interpreted as UTC."""
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


# --- the taxonomy itself --------------------------------------------------


def test_taxonomy_constants_are_exact():
    assert SOURCE_KINDS == (
        "personal",
        "project",
        "technical",
        "documentation",
        "conversation",
        "agent",
        "external",
    )
    assert VISIBILITY_LEVELS == ("private", "shared", "public")


# --- normalize_scope ------------------------------------------------------


def test_normalize_scope_from_a_direct_scope_mapping():
    scope = normalize_scope(
        {
            "kind": "project",
            "project": "ai_suite",
            "user": "javitxy",
            "agent": "coder",
            "visibility": "shared",
            "trust": 0.8,
            "created_at": 1700000000,
            "expires_at": None,
        }
    )
    assert set(scope) == SCOPE_KEYS
    assert scope["kind"] == "project"
    assert scope["project"] == "ai_suite"
    assert scope["user"] == "javitxy"
    assert scope["agent"] == "coder"
    assert scope["visibility"] == "shared"
    assert scope["trust"] == 0.8
    assert scope["created_at"] == 1700000000.0
    assert scope["expires_at"] is None


def test_normalize_scope_from_an_item_with_nested_scope():
    scope = normalize_scope({"id": 1, "title": "notes", "scope": {"kind": "technical"}})
    assert scope["kind"] == "technical"
    assert scope["project"] is None


def test_normalize_scope_from_an_item_with_metadata_scope():
    scope = normalize_scope(
        {"id": 1, "metadata": {"scope": {"kind": "documentation", "trust": 0.5}}}
    )
    assert scope["kind"] == "documentation"
    assert scope["trust"] == 0.5


def test_normalize_scope_from_a_candidate_with_scope_metadata():
    candidate = Candidate(id=7, metadata={"scope": {"kind": "conversation", "agent": "a1"}})
    scope = normalize_scope(candidate)
    assert scope["kind"] == "conversation"
    assert scope["agent"] == "a1"


def test_normalize_scope_of_a_plain_item_is_all_none():
    scope = normalize_scope({"id": 1, "title": "t", "content": "c"})
    assert set(scope) == SCOPE_KEYS
    assert all(value is None for value in scope.values())


def test_identities_are_stripped_and_empty_becomes_none():
    scope = normalize_scope(
        {"project": "  ai_suite  ", "user": "", "agent": "   "}
    )
    assert scope["project"] == "ai_suite"
    assert scope["user"] is None
    assert scope["agent"] is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        (1.5, 1.0),
        (-2.0, 0.0),
        (0.25, 0.25),
        (0, 0.0),
        (1, 1.0),
        ("0.7", 0.7),
        (None, None),
    ],
)
def test_trust_is_a_clamped_float(raw, expected):
    assert normalize_scope({"trust": raw})["trust"] == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        (1700000000, 1700000000.0),
        (1700000000.5, 1700000000.5),
        ("2023-11-14T22:13:20Z", _utc("2023-11-14T22:13:20")),
        ("2023-11-14T22:13:20", _utc("2023-11-14T22:13:20")),
        ("2023-11-14T22:13:20+00:00", _utc("2023-11-14T22:13:20")),
        ("", None),
        (None, None),
        ("not-a-date", None),
    ],
)
def test_timestamps_normalize_to_float_epoch_seconds(raw, expected):
    assert normalize_scope({"created_at": raw})["created_at"] == expected
    assert normalize_scope({"expires_at": raw})["expires_at"] == expected


def test_unknown_kind_raises_naming_the_allowed_values():
    with pytest.raises(ValueError) as exc:
        normalize_scope({"kind": "memoir"})
    message = str(exc.value)
    assert "memoir" in message
    for kind in SOURCE_KINDS:
        assert kind in message


def test_unknown_visibility_raises_naming_the_allowed_values():
    with pytest.raises(ValueError) as exc:
        normalize_scope({"visibility": "secret"})
    message = str(exc.value)
    assert "secret" in message
    for level in VISIBILITY_LEVELS:
        assert level in message


# --- scope_matches: no filter and plain items -----------------------------


@pytest.mark.parametrize("scope_filter", [None, {}])
def test_no_filter_matches_a_plain_item(scope_filter):
    item = {"id": 1, "title": "worktree notes", "content": "git worktree isolation"}
    assert scope_matches(item, scope_filter) is True


def test_no_filter_does_not_match_a_private_item_without_identity():
    item = {"id": 1, "scope": {"visibility": "private"}}
    assert scope_matches(item, None) is False
    assert scope_matches(item, {}) is False


# --- scope_matches: exact fields ------------------------------------------


def test_kind_filter_is_exact():
    item = {"id": 1, "scope": {"kind": "project"}}
    assert scope_matches(item, {"kind": "project"}) is True
    assert scope_matches(item, {"kind": "personal"}) is False


@pytest.mark.parametrize(
    "field,value",
    [("project", "alpha"), ("user", "alpha"), ("agent", "alpha"), ("visibility", "shared")],
)
def test_identity_and_visibility_filters_are_exact(field, value):
    item = {"id": 1, "scope": {field: value}}
    assert scope_matches(item, {field: value}) is True
    assert scope_matches(item, {field: "beta"}) is False
    # Wildcard: an absent field matches anything.
    assert scope_matches(item, None) is True


def test_min_trust_is_item_greater_or_equal():
    item = {"id": 1, "scope": {"trust": 0.5}}
    assert scope_matches(item, {"min_trust": 0.5}) is True  # boundary inclusive
    assert scope_matches(item, {"min_trust": 0.4}) is True
    assert scope_matches(item, {"min_trust": 0.6}) is False
    # An item without trust cannot satisfy a min_trust filter.
    plain = {"id": 2}
    assert scope_matches(plain, {"min_trust": 0.0}) is False


def test_since_and_until_are_inclusive_on_created_at():
    created = _utc("2026-01-15T12:00:00")
    item = {"id": 1, "scope": {"created_at": created}}
    assert scope_matches(item, {"since": created}) is True  # inclusive
    assert scope_matches(item, {"until": created}) is True  # inclusive
    assert scope_matches(item, {"since": created - 10}) is True
    assert scope_matches(item, {"until": created + 10}) is True
    assert scope_matches(item, {"since": created + 1}) is False
    assert scope_matches(item, {"until": created - 1}) is False


def test_date_filters_skip_an_item_without_created_at():
    """``since``/``until`` apply only when the item carries a ``created_at``."""
    item = {"id": 1, "scope": {"kind": "project"}}
    assert scope_matches(item, {"since": 1700000000}) is True
    assert scope_matches(item, {"until": 1700000000}) is True


# --- scope_matches: expiry -------------------------------------------------


def test_expired_items_are_excluded_unless_include_expired():
    now = _utc("2026-06-01T00:00:00")
    expired = {"id": 1, "scope": {"expires_at": now - 1}}
    boundary = {"id": 2, "scope": {"expires_at": now}}  # expires_at <= now: expired
    future = {"id": 3, "scope": {"expires_at": now + 1}}
    assert scope_matches(expired, None, now=now) is False
    assert scope_matches(boundary, None, now=now) is False
    assert scope_matches(future, None, now=now) is True
    assert scope_matches(expired, {"include_expired": True}, now=now) is True
    assert scope_matches(boundary, {"include_expired": True}, now=now) is True


def test_now_defaults_to_the_clock():
    """Without ``now`` an item expired a moment ago is excluded."""
    item = {"id": 1, "scope": {"expires_at": 0}}  # epoch 0 is always in the past
    assert scope_matches(item, None) is False
    assert scope_matches(item, {"include_expired": True}) is True


# --- scope_matches: the private rule ---------------------------------------


def test_private_item_matches_the_filter_that_declares_its_agent():
    item = {
        "id": 1,
        "scope": {"visibility": "private", "kind": "technical", "agent": "coder"},
    }
    assert scope_matches(item, {"agent": "coder"}) is True
    assert scope_matches(item, {"agent": "research"}) is False
    assert scope_matches(item, {"agent": "coder", "kind": "technical"}) is True
    assert scope_matches(item, {"agent": "coder", "kind": "personal"}) is False
    # No identity in the filter: no match, and include_private alone does not
    # override a declared identity that the filter does not carry.
    assert scope_matches(item, None) is False
    assert scope_matches(item, {"include_private": True}) is False


def test_private_item_matches_the_filter_that_declares_its_user():
    item = {"id": 1, "scope": {"visibility": "private", "user": "javitxy"}}
    assert scope_matches(item, {"user": "javitxy"}) is True
    assert scope_matches(item, {"user": "someone-else"}) is False
    assert scope_matches(item, None) is False


def test_private_item_without_identity_matches_only_include_private():
    item = {"id": 1, "scope": {"visibility": "private"}}
    assert scope_matches(item, None) is False
    assert scope_matches(item, {}) is False
    assert scope_matches(item, {"kind": "project"}) is False
    assert scope_matches(item, {"include_private": True}) is True


@pytest.mark.parametrize("visibility", ["shared", "public"])
def test_shared_and_public_items_are_visible_to_any_matching_filter(visibility):
    item = {
        "id": 1,
        "scope": {"visibility": visibility, "kind": "project", "user": "u1"},
    }
    assert scope_matches(item, None) is True
    # No identity requirement: the filter needs no agent or user at all.
    assert scope_matches(item, {"kind": "project"}) is True
    assert scope_matches(item, {"user": "u1"}) is True
    # Exact filters still apply: visibility is not a wildcard for other fields.
    assert scope_matches(item, {"kind": "personal"}) is False
    assert scope_matches(item, {"user": "someone-else"}) is False


# --- scope_matches: combined filters and item shapes -----------------------


def test_every_provided_filter_field_must_match():
    item = {
        "id": 1,
        "scope": {
            "kind": "technical",
            "project": "ai_suite",
            "agent": "coder",
            "visibility": "shared",
            "trust": 0.9,
            "created_at": _utc("2026-01-15T12:00:00"),
        },
    }
    full = {
        "kind": "technical",
        "project": "ai_suite",
        "agent": "coder",
        "visibility": "shared",
        "min_trust": 0.5,
        "since": _utc("2026-01-01T00:00:00"),
        "until": _utc("2026-02-01T00:00:00"),
    }
    assert scope_matches(item, full) is True
    # One mismatched field is enough to reject.
    for field, value in full.items():
        wrong = dict(full)
        wrong[field] = "nope" if field != "min_trust" else 0.99
        assert scope_matches(item, wrong) is False, field


def test_scope_matches_accepts_a_candidate_with_scope_metadata():
    candidate = Candidate(
        id=7, metadata={"scope": {"kind": "agent", "visibility": "private", "agent": "a1"}}
    )
    assert scope_matches(candidate, {"kind": "agent", "agent": "a1"}) is True
    assert scope_matches(candidate, {"kind": "agent", "agent": "a2"}) is False


def test_scope_matches_propagates_an_invalid_item_scope():
    item = {"id": 1, "scope": {"kind": "memoir"}}
    with pytest.raises(ValueError):
        scope_matches(item, {"kind": "technical"})