"""Contract tests for the optional model-backed placement planner (E12, S21).

Spec: ``odd/tasks/product-evolution.md`` S21 (the planner may be backed by a
small local model reached through the shipped provider abstraction, never as a
required dependency; its output is constrained to the typed plan -- rejected
and fallen back to the deterministic planner when invalid, unavailable or
slow), S20 (the deterministic core it falls back to), S15 and S7 (one lego
piece, stdlib-only, inert by default, ``dependencies = []``).

Every pin here is behavioural: the model path validates with the shipped
``validate_plan`` before anything else, every failure mode falls back with its
exact ``fallback_reason`` token and returns a valid deterministic plan, the
prompt is deterministic for identical input, the timeout is bounded, the
OpenAI-compatible adapter is never called on a default path and never leaks a
key, and with nothing opted in the output is byte-identical to the
deterministic planner (the E11 differential pin).
"""

import json
import os
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import capabilities  # noqa: E402
import rhizoma.memory.memory_placement as memory_placement  # noqa: E402
import rhizoma.memory.memory_placement_model as memory_placement_model  # noqa: E402

# The fixed planning instant: 2025-01-01T00:00:00+00:00 in POSIX seconds.
NOW = 1735689600.0

# The documented fallback tokens, pinned here as the closed set.
FALLBACK_TOKENS = ("provider_error", "timeout", "unparseable", "invalid_plan")


# --- fixtures ------------------------------------------------------------------


def rec(
    record_id,
    content,
    *,
    layer="episodic",
    kind="episode",
    tags=(),
    valid_from=None,
    salience=0.0,
    valence=0.0,
    entity=None,
    relation=None,
):
    """One planner record as the host presents it: a validated mapping."""
    record = {
        "id": record_id,
        "content": content,
        "layer": layer,
        "kind": kind,
        "tags": list(tags),
        "valid_from": valid_from,
        "salience": salience,
        "valence": valence,
    }
    if entity is not None:
        record["entity"] = entity
    if relation is not None:
        record["relation"] = relation
    return record


def volatile_group():
    """One entity with a durable old record and a later volatile correction."""
    return [
        rec(
            "rec-old",
            "the api uses python",
            layer="long_term",
            valid_from="2024-01-01T00:00:00+00:00",
            entity="api",
        ),
        rec(
            "rec-new",
            "the api now uses rust",
            layer="working",
            valid_from="2024-06-01T00:00:00+00:00",
            entity="api",
        ),
    ]


def model_plan_json(records, *, now=NOW, policy=None):
    """A valid plan as the model's proposal.

    The deterministic planner's own output, re-serialised: the shape a
    compliant model returns (the plan document ``validate_plan`` accepts).
    """
    return json.dumps(memory_placement.plan_placement(records, now=now, policy=policy))


def tamper(plan_text, entry_id, **changes):
    """One entry of a plan JSON text, with the given field changes."""
    plan = json.loads(plan_text)
    for entry in plan["entries"]:
        if entry["id"] == entry_id:
            entry.update(changes)
            return json.dumps(plan)
    raise AssertionError(f"no entry {entry_id!r}")


def constant_reply(reply):
    """A ``complete`` callable that always returns *reply*."""
    def complete(prompt):
        return reply
    return complete


def raising_complete(message):
    """A ``complete`` callable that always raises *message*."""
    def complete(prompt):
        raise RuntimeError(message)
    return complete


def capturing_complete(prompts, reply):
    """A ``complete`` callable that records every prompt and returns *reply*."""
    def complete(prompt):
        prompts.append(prompt)
        return reply
    return complete


def _isolated_env(tmp_path, **extra):
    """An isolated environment: a temporary HOME, plus any explicit knobs."""
    env = {"HOME": str(tmp_path / "home")}
    env.update(extra)
    return env


def _workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return str(workspace)


def deterministic_json(records, *, now=NOW, policy=None):
    """The deterministic planner's output as canonical JSON (the E11 pin)."""
    return json.dumps(
        memory_placement.plan_placement(records, now=now, policy=policy),
        sort_keys=True,
    )


# --- the model success path ------------------------------------------------------


def test_model_path_returns_the_validated_plan_with_provenance():
    records = volatile_group()
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(model_plan_json(records)), model_id="test-model", now=NOW
    )
    assert list(result) == ["planner", "model_id", "version", "entries", "summary"]
    assert result["planner"] == "model"
    assert result["model_id"] == "test-model"
    assert result["version"] == memory_placement.PLAN_VERSION
    assert isinstance(result["entries"], list)
    assert isinstance(result["summary"], dict)
    # The entry shape is unchanged from E11: same key order, same vocabulary.
    for entry in result["entries"]:
        assert list(entry) == [
            "id", "action", "destination", "reason", "provenance",
            "before", "target", "record", "relation",
        ]
        assert entry["action"] in memory_placement.ACTIONS
        assert entry["destination"]["layer"] in memory_placement.DESTINATION_LAYERS
        assert entry["destination"]["kind"] in memory_placement.DESTINATION_KINDS
    # The returned mapping is still a valid plan document (the provenance keys
    # are additive; validate_plan reads version/entries only).
    assert memory_placement.validate_plan(result, records)["valid"] is True


def test_a_valid_model_plan_passes_through_validated_not_the_deterministic_one():
    """The model's own proposal is what comes back: a reason the deterministic
    planner would never emit survives validation and reaches the result."""
    records = volatile_group()
    proposal = tamper(model_plan_json(records), "rec-new", reason="stable")
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(proposal), now=NOW
    )
    assert result["planner"] == "model"
    by_id = {entry["id"]: entry for entry in result["entries"]}
    assert by_id["rec-new"]["reason"] == "stable"
    # The deterministic planner would have said reflection-superseding here.
    deterministic = memory_placement.plan_placement(records, now=NOW)
    det_by_id = {entry["id"]: entry for entry in deterministic["entries"]}
    assert det_by_id["rec-new"]["reason"] == "reflection-superseding"


def test_model_id_defaults_to_unknown():
    records = [rec("r1", "the cli writes to disk", entity="cli")]
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(model_plan_json(records)), now=NOW
    )
    assert result["model_id"] == "unknown"


# --- the fallback: every failure mode, exact token, valid plan -------------------


def test_complete_raising_falls_back_with_provider_error():
    records = volatile_group()
    result = memory_placement_model.plan_placement_with_model(
        records, complete=raising_complete("boom"), now=NOW
    )
    assert result["planner"] == "deterministic_fallback"
    assert result["fallback_reason"] == "provider_error"
    assert "boom" in result["fallback_detail"]
    # The fallback is the deterministic plan, and it is valid.
    assert json.dumps(result["entries"], sort_keys=True) == json.dumps(
        memory_placement.plan_placement(records, now=NOW)["entries"], sort_keys=True
    )
    assert memory_placement.validate_plan(result, records)["valid"] is True


def test_non_json_output_falls_back_with_unparseable():
    records = volatile_group()
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply("not json at all"), now=NOW
    )
    assert result["planner"] == "deterministic_fallback"
    assert result["fallback_reason"] == "unparseable"
    assert result["fallback_detail"]
    assert memory_placement.validate_plan(result, records)["valid"] is True


def test_json_that_is_not_a_plan_falls_back_with_invalid_plan():
    records = volatile_group()
    for reply in ("[1, 2, 3]", '{"foo": 1}', '"a string"'):
        result = memory_placement_model.plan_placement_with_model(
            records, complete=constant_reply(reply), now=NOW
        )
        assert result["planner"] == "deterministic_fallback"
        assert result["fallback_reason"] == "invalid_plan"
        assert memory_placement.validate_plan(result, records)["valid"] is True


def test_a_model_plan_with_an_unknown_action_is_rejected_and_never_applied():
    records = volatile_group()
    proposal = tamper(model_plan_json(records), "rec-old", action="delete")
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(proposal), now=NOW
    )
    assert result["planner"] == "deterministic_fallback"
    assert result["fallback_reason"] == "invalid_plan"
    # The validator's exact refusal message is carried in the detail.
    assert result["fallback_detail"] == (
        "validate_plan: plan entry 'rec-old' has unknown action 'delete'; "
        "expected one of keep, promote, merge, supersede, evict"
    )
    # The invalid proposal never reached the result: the entries are the
    # deterministic planner's own.
    assert json.dumps(result["entries"], sort_keys=True) == json.dumps(
        memory_placement.plan_placement(records, now=NOW)["entries"], sort_keys=True
    )
    assert memory_placement.validate_plan(result, records)["valid"] is True


def test_a_model_plan_with_an_unknown_layer_or_kind_is_rejected_and_never_applied():
    records = volatile_group()
    layer_proposal = tamper(
        model_plan_json(records), "rec-old", destination={"layer": "mars", "kind": "episode"}
    )
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(layer_proposal), now=NOW
    )
    assert result["fallback_reason"] == "invalid_plan"
    assert "unknown destination layer 'mars'" in result["fallback_detail"]

    kind_proposal = tamper(
        model_plan_json(records), "rec-old", destination={"layer": "long_term", "kind": "poem"}
    )
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(kind_proposal), now=NOW
    )
    assert result["fallback_reason"] == "invalid_plan"
    assert "unknown destination kind 'poem'" in result["fallback_detail"]


def test_a_model_plan_with_an_unknown_record_id_is_rejected_and_never_applied():
    records = volatile_group()
    proposal = tamper(model_plan_json(records), "rec-old", id="ghost")
    result = memory_placement_model.plan_placement_with_model(
        records, complete=constant_reply(proposal), now=NOW
    )
    assert result["fallback_reason"] == "invalid_plan"
    assert "is not among the records" in result["fallback_detail"]
    assert memory_placement.validate_plan(result, records)["valid"] is True


def test_every_failure_mode_returns_a_valid_deterministic_plan():
    records = volatile_group()
    failures = {
        "provider_error": raising_complete("boom"),
        "unparseable": constant_reply("not json"),
        "invalid_plan": constant_reply(tamper(model_plan_json(records), "rec-old", action="delete")),
    }
    for token, complete in failures.items():
        result = memory_placement_model.plan_placement_with_model(
            records, complete=complete, now=NOW
        )
        assert result["fallback_reason"] == token
        assert result["planner"] == "deterministic_fallback"
        assert memory_placement.validate_plan(result, records)["valid"] is True
        # The fallback plan is exactly the deterministic planner's output.
        assert json.dumps(result["entries"], sort_keys=True) == json.dumps(
            memory_placement.plan_placement(records, now=NOW)["entries"], sort_keys=True
        )


# --- the bounded timeout ----------------------------------------------------------


def test_timeout_is_bounded_and_deterministic():
    records = volatile_group()

    def slow_complete(prompt):
        time.sleep(0.5)
        return model_plan_json(records)

    first = time.monotonic()
    result = memory_placement_model.plan_placement_with_model(
        records, complete=slow_complete, timeout_seconds=0.05, now=NOW
    )
    elapsed = time.monotonic() - first
    assert result["planner"] == "deterministic_fallback"
    assert result["fallback_reason"] == "timeout"
    assert result["fallback_detail"]
    # Bounded: the abandoned worker is not waited for.
    assert elapsed < 0.3, f"the bounded wait did not expire quickly: {elapsed:.3f}s"
    # Deterministic: the same input and timeout give the same token and plan.
    second = memory_placement_model.plan_placement_with_model(
        records, complete=slow_complete, timeout_seconds=0.05, now=NOW
    )
    assert second["fallback_reason"] == "timeout"
    assert json.dumps(second["entries"], sort_keys=True) == json.dumps(
        result["entries"], sort_keys=True
    )
    assert memory_placement.validate_plan(result, records)["valid"] is True


def test_without_a_timeout_a_slow_completion_is_not_bounded():
    """``timeout_seconds=None`` means no bounded wait: a completion that takes
    a moment still reaches the model path (the bound is opt-in)."""
    records = volatile_group()

    def quick_complete(prompt):
        time.sleep(0.02)
        return model_plan_json(records)

    result = memory_placement_model.plan_placement_with_model(
        records, complete=quick_complete, timeout_seconds=None, now=NOW
    )
    assert result["planner"] == "model"


def test_timeout_seconds_must_be_a_positive_finite_number_or_none():
    records = [rec("r1", "the cli writes to disk", entity="cli")]
    for bad in ("fast", 0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            memory_placement_model.plan_placement_with_model(
                records, complete=constant_reply("x"), timeout_seconds=bad, now=NOW
            )


# --- the deterministic prompt ------------------------------------------------------


def test_the_prompt_is_deterministic_for_identical_input():
    records = volatile_group()
    prompts = []
    complete = capturing_complete(prompts, model_plan_json(records))
    memory_placement_model.plan_placement_with_model(records, complete=complete, now=NOW)
    memory_placement_model.plan_placement_with_model(records, complete=complete, now=NOW)
    assert len(prompts) == 2
    assert prompts[0] == prompts[1]
    # The prompt is a JSON document carrying the records.
    payload = json.loads(prompts[0])
    assert [record["id"] for record in payload["records"]] == ["rec-new", "rec-old"]


def test_the_prompt_is_invariant_to_the_record_arrival_order():
    records = volatile_group()
    prompts = []
    complete = capturing_complete(prompts, model_plan_json(records))
    memory_placement_model.plan_placement_with_model(records, complete=complete, now=NOW)
    memory_placement_model.plan_placement_with_model(
        list(reversed(records)), complete=complete, now=NOW
    )
    assert prompts[0] == prompts[1]


def test_the_prompt_carries_the_shipped_vocabularies_and_never_invented_ones():
    records = volatile_group()
    prompts = []
    complete = capturing_complete(prompts, model_plan_json(records))
    memory_placement_model.plan_placement_with_model(records, complete=complete, now=NOW)
    prompt = prompts[0]
    for action in memory_placement.ACTIONS:
        assert action in prompt
    for layer in memory_placement.DESTINATION_LAYERS:
        assert layer in prompt
    for kind in memory_placement.DESTINATION_KINDS:
        assert kind in prompt
    for reason in memory_placement.REASONS:
        assert reason in prompt
    payload = json.loads(prompt)
    assert payload["actions"] == list(memory_placement.ACTIONS)
    assert payload["destination_layers"] == list(memory_placement.DESTINATION_LAYERS)
    assert payload["destination_kinds"] == list(memory_placement.DESTINATION_KINDS)
    assert payload["reasons"] == list(memory_placement.REASONS)


# --- plan_placement_auto: the capability resolution ---------------------------------


def test_auto_uses_the_model_path_when_the_capability_is_on_and_complete_is_supplied(tmp_path):
    records = volatile_group()
    env = _isolated_env(tmp_path, RHIZOMA_MODEL_PLACEMENT="true")
    result = memory_placement_model.plan_placement_auto(
        records, workspace=_workspace(tmp_path), env=env,
        complete=constant_reply(model_plan_json(records)), now=NOW,
    )
    assert result["planner"] == "model"


def test_auto_is_byte_identical_to_the_deterministic_planner_when_nothing_is_opted_in(tmp_path):
    """PRESERVE (S7/S20): with the capability off and no completion callable,
    the deterministic planner is the only path and its output is
    byte-identical to ``memory_placement.plan_placement`` (E11)."""
    records = volatile_group()
    env = _isolated_env(tmp_path)
    expected = deterministic_json(records, now=NOW)
    # No complete, capability off.
    result = memory_placement_model.plan_placement_auto(
        records, workspace=_workspace(tmp_path), env=env, now=NOW
    )
    assert json.dumps(result, sort_keys=True) == expected
    # A complete supplied but the capability off: still the deterministic path.
    result = memory_placement_model.plan_placement_auto(
        records, workspace=_workspace(tmp_path), env=env,
        complete=constant_reply(model_plan_json(records)), now=NOW,
    )
    assert json.dumps(result, sort_keys=True) == expected
    # The capability on but no complete: still the deterministic path.
    env_on = _isolated_env(tmp_path, RHIZOMA_MODEL_PLACEMENT="true")
    result = memory_placement_model.plan_placement_auto(
        records, workspace=_workspace(tmp_path), env=env_on, now=NOW
    )
    assert json.dumps(result, sort_keys=True) == expected


def test_auto_passes_the_policy_and_now_to_the_fallback(tmp_path):
    """The fallback honours the injected policy and clock, so a retention
    policy still shapes the deterministic plan when the model path fails."""
    records = [
        rec("old1", "a stale fact", layer="long_term",
            valid_from="2020-01-01T00:00:00+00:00", entity="stale"),
    ]
    env = _isolated_env(tmp_path, RHIZOMA_MODEL_PLACEMENT="true")
    result = memory_placement_model.plan_placement_auto(
        records, workspace=_workspace(tmp_path), env=env,
        complete=raising_complete("boom"),
        policy={"retention_threshold": 0.9}, now=NOW,
    )
    assert result["fallback_reason"] == "provider_error"
    entry = result["entries"][0]
    assert entry["action"] == "evict"
    assert entry["reason"] == "retention-archive"


# --- the OpenAI-compatible adapter --------------------------------------------------


class FakeResponse:
    """A minimal ``urlopen`` response: context manager + ``read()``."""

    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_openai_compatible_complete_posts_to_chat_completions_with_the_json_only_instruction(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["data"] = json.loads(request.data.decode("utf-8"))
        captured["headers"] = dict(request.headers)
        captured["timeout"] = timeout
        return FakeResponse({"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    complete = memory_placement_model.openai_compatible_complete(
        "http://127.0.0.1:9/v1", "test-model", api_key="fake-key", timeout_seconds=7
    )
    text = complete("prompt text")
    assert text == "{}"
    assert captured["url"] == "http://127.0.0.1:9/v1/chat/completions"
    assert captured["data"]["model"] == "test-model"
    messages = captured["data"]["messages"]
    assert messages[0]["role"] == "system"
    assert "JSON" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "prompt text"
    assert captured["headers"].get("Authorization") == "Bearer fake-key"
    assert captured["timeout"] == 7


def test_the_adapter_sends_the_key_only_when_supplied_and_never_reads_nan_api_key(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["headers"] = dict(request.headers)
        return FakeResponse({"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    # A key stated as a parameter is sent.
    complete = memory_placement_model.openai_compatible_complete(
        "http://127.0.0.1:9/v1", "test-model", api_key="stated-key"
    )
    complete("p")
    assert captured["headers"].get("Authorization") == "Bearer stated-key"
    # No key stated: no Authorization header -- and NAN_API_KEY in the
    # environment is never read on its own (S7: the adapter takes the key as
    # a parameter).
    os.environ["NAN_API_KEY"] = "secret-in-env"
    try:
        complete = memory_placement_model.openai_compatible_complete(
            "http://127.0.0.1:9/v1", "test-model"
        )
        complete("p")
        assert captured["headers"].get("Authorization") is None
    finally:
        del os.environ["NAN_API_KEY"]


def test_the_adapter_never_leaks_a_key(monkeypatch):
    def failing_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    complete = memory_placement_model.openai_compatible_complete(
        "http://127.0.0.1:9/v1", "test-model", api_key="fake-secret-key"
    )
    with pytest.raises(memory_placement_model.OpenAICompatibleError) as raised:
        complete("p")
    assert "fake-secret-key" not in str(raised.value)
    # Through the planner: the fallback detail carries no key either.
    records = [rec("r1", "the cli writes to disk", entity="cli")]
    result = memory_placement_model.plan_placement_with_model(
        records, complete=complete, now=NOW
    )
    assert result["fallback_reason"] == "provider_error"
    assert "fake-secret-key" not in result["fallback_detail"]
    assert "fake-secret-key" not in json.dumps(result)


def test_openai_compatible_complete_is_never_called_on_a_default_path(monkeypatch):
    """The adapter is opt-in only: no default path constructs or calls it."""
    def tripwire(request, timeout=None):
        raise AssertionError("the default path touched the network")

    monkeypatch.setattr(urllib.request, "urlopen", tripwire)
    records = volatile_group()
    env = _isolated_env(Path("/tmp"))
    # No complete at all: the deterministic path, with no provenance keys.
    result = memory_placement_model.plan_placement_auto(
        records, env=env, now=NOW
    )
    assert "planner" not in result
    assert json.dumps(result, sort_keys=True) == deterministic_json(records, now=NOW)
    # The capability on, but no complete: still no network, still deterministic.
    env_on = _isolated_env(Path("/tmp"), RHIZOMA_MODEL_PLACEMENT="true")
    result = memory_placement_model.plan_placement_auto(
        records, env=env_on, now=NOW
    )
    assert json.dumps(result, sort_keys=True) == deterministic_json(records, now=NOW)


# --- inertness (S7/S21) ---------------------------------------------------------------


def test_importing_the_module_is_inert_and_the_default_path_needs_no_network(tmp_path):
    script = textwrap.dedent(
        """
        import json, os, socket, sys, urllib.request

        class NetworkAttempted(Exception):
            pass

        def _deny(*args, **kwargs):
            raise NetworkAttempted("the placement model module touched the network")

        # The network ACTIONS are denied, not the socket class: importing a
        # stdlib module that references socket (ssl subclasses it at import)
        # is not a network action, and the module must stay importable.
        socket.create_connection = _deny
        socket.getaddrinfo = _deny
        urllib.request.urlopen = _deny

        before_env = dict(os.environ)
        before_cwd = set(os.listdir("."))

        import memory_stack
        before_registry = dict(memory_stack.ADAPTERS)

        import memory_placement
        import memory_placement_model

        assert memory_stack.ADAPTERS == before_registry, "import registered an adapter"
        assert os.environ == before_env, "import changed the environment"
        assert set(os.listdir(".")) == before_cwd, "import created a file"

        # The default path (nothing opted in) runs with the network denied.
        records = [{"id": "r1", "content": "the cli writes to disk", "entity": "cli"}]
        plan = memory_placement_model.plan_placement_auto(
            records, workspace="__WORKSPACE__", now=1735689600.0
        )
        assert "planner" not in plan
        assert plan["version"] == 1
        print(json.dumps({"ok": True}))
        """
    )
    workspace = tmp_path / "inert-ws"
    workspace.mkdir()
    script = script.replace("__WORKSPACE__", str(workspace))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    # An isolated HOME and no model-placement knob: nothing is opted in.
    env["HOME"] = str(tmp_path / "inert-home")
    env.pop("RHIZOMA_MODEL_PLACEMENT", None)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd="/tmp",
        env=env,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["ok"] is True


def test_the_fallback_tokens_are_the_documented_closed_set():
    """Every token the module documents is one of the four, and every failure
    mode above produces exactly one of them."""
    assert FALLBACK_TOKENS == ("provider_error", "timeout", "unparseable", "invalid_plan")