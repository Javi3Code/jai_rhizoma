"""Knob parity: the ``ContextRetrieval`` facade honours ``RHIZOMA_KEYWORD_INDEX``.

Spec: `odd/tasks/s3-followups.md`, T1 (S1).

``ContextRetrieval`` used to hand its default-constructed ``SmartRetrieval`` a
hardcoded ``keyword_index=False``, so the shipped knob ``RHIZOMA_KEYWORD_INDEX``
-- resolved by ``rhizoma_core.resolve_keyword_index`` on the ``RHIZOMA_ANN``
pattern, and mapped from the settings key ``keywordIndex`` -- never reached the
facade's retriever. These tests pin the fix:

* the facade resolves the knob with the SAME literal-1 rule as ``RHIZOMA_ANN``:
  only the literal ``1`` (surrounding whitespace ignored) turns it on; unset,
  blank, ``0``, ``true``, ``yes``, a typo all leave it off;
* the facade's resolution agrees field for field with
  ``resolve_keyword_index`` and with the ``enabled`` field of
  ``resolve_ann_settings`` for the same environment;
* with the knob unset the facade passes exactly ``keyword_index=False`` -- the
  default path is byte-identical to what shipped before the knob landed;
* an explicit ``keyword_index`` argument still wins over the environment.

The observation point is the constructor kwarg the facade hands the retriever:
``SmartRetrieval`` is swapped for a recorder, so no test needs a provider, a
store or the network, and nothing touches ``~/.engram``.
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "src"))

import rhizoma.facade  # noqa: E402
from rhizoma import ContextRetrieval  # noqa: E402
from rhizoma_core import (  # noqa: E402
    ANN_ENV,
    KEYWORD_INDEX_ENV,
    resolve_ann_settings,
    resolve_keyword_index,
)


class _RecordingRetriever:
    """Stands in for ``SmartRetrieval`` and records every constructor kwarg."""

    recorded = []

    def __init__(self, **kwargs):
        type(self).recorded.append(kwargs)


@pytest.fixture
def recording_retriever(monkeypatch):
    _RecordingRetriever.recorded = []
    # The facade constructor resolves ``SmartRetrieval`` from the facade
    # module's globals, so the recorder patches ``rhizoma.facade`` (the flat
    # ``rhizoma.py`` became ``rhizoma/facade.py`` in the package architecture).
    monkeypatch.setattr(rhizoma.facade, "SmartRetrieval", _RecordingRetriever)
    return _RecordingRetriever


def _facade_keyword_index_kwarg(tmp_path, env, **kwargs):
    """Build the facade's default retriever and return the ``keyword_index``
    kwarg it was constructed with."""
    _RecordingRetriever.recorded = []
    ContextRetrieval(
        env=env,
        wiki_path=tmp_path / "wiki.md",
        sidecar_path=tmp_path / "sidecar.json",
        **kwargs,
    )
    assert len(_RecordingRetriever.recorded) == 1
    return _RecordingRetriever.recorded[0]["keyword_index"]


# The literal-1 rule, case for case: only ``1`` (whitespace ignored) is on.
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


@pytest.mark.parametrize("value,expected", KNOB_VALUES)
def test_facade_keyword_index_knob_follows_the_ann_literal_1_rule(
    tmp_path, recording_retriever, value, expected
):
    """The facade's knob resolution is the ``RHIZOMA_ANN`` literal-1 rule:
    only ``1`` (whitespace ignored) reaches the retriever as ``True``."""
    env = {} if value is None else {KEYWORD_INDEX_ENV: value}
    assert _facade_keyword_index_kwarg(tmp_path, env) is expected


def test_facade_knob_parity_with_the_ann_and_keyword_resolvers(tmp_path, recording_retriever):
    """For every value the facade passes to its retriever exactly what
    ``resolve_keyword_index`` resolves, and the keyword knob agrees with the
    ``enabled`` field of ``resolve_ann_settings`` on the same environment."""
    for value, expected in KNOB_VALUES:
        env = {} if value is None else {KEYWORD_INDEX_ENV: value}
        ann_env = {} if value is None else {ANN_ENV: value}
        assert resolve_keyword_index(env=env) is expected
        assert resolve_ann_settings(env=ann_env)[0] is expected
        assert _facade_keyword_index_kwarg(tmp_path, env) is expected


def test_default_path_is_byte_identical_keyword_index_false(
    tmp_path, recording_retriever
):
    """With the knob unset the facade passes ``keyword_index=False`` -- the
    exact value it passed before the knob landed, so the default path is
    byte-identical."""
    assert _facade_keyword_index_kwarg(tmp_path, {}) is False


def test_explicit_argument_wins_over_the_environment(tmp_path, recording_retriever):
    """An explicit ``keyword_index`` argument still wins over the environment,
    in both directions -- the rule the integration tests already rely on."""
    env = {KEYWORD_INDEX_ENV: "1"}
    assert _facade_keyword_index_kwarg(tmp_path, env, keyword_index=False) is False
    assert _facade_keyword_index_kwarg(tmp_path, {}, keyword_index=True) is True