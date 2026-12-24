"""Optional model-backed memory placement planner: validation, fallback, subsumption.

Spec: ``odd/tasks/product-evolution.md`` E12 -- S21 (the planner may be backed
by a small local model reached through the shipped provider abstraction, never
as a required dependency; its output is constrained to the typed plan,
rejected and fallen back to the deterministic planner when invalid,
unavailable or slow; and a capability manifest can declare that an active
planner subsumes the pieces it replaces, resolved by the same capability
resolution as S15), S20 (the deterministic core it falls back to), S15 and S7
(one lego piece, stdlib-only, inert by default, ``dependencies = []``).

What this module is: the opt-in model arm of the E11 placement planner. The
deterministic ``memory_placement.plan_placement`` stays the only default path
and its output is byte-identical to the shipped planner; this module adds a
caller-supplied completion seam -- an injected ``complete(prompt) -> str``
callable, the provider boundary -- that proposes a typed plan which is
validated with ``memory_placement.validate_plan`` before anything else, and
every failure falls back to the deterministic plan without ever raising.

The public API, in the order a host uses it:

1. ``plan_placement_with_model(records, *, complete, model_id="unknown",
   policy=None, now=None, ontology=None, timeout_seconds=None) -> dict`` --
   the model-backed planner. It builds a deterministic prompt from the
   records and the allowed destination vocabulary (the shipped sets exported
   by ``memory_placement`` -- ``ACTIONS``, ``DESTINATION_LAYERS``,
   ``DESTINATION_KINDS``, ``REASONS`` -- never an invented list), calls
   ``complete(prompt)``, parses the returned JSON into a candidate plan and
   validates it with ``memory_placement.validate_plan`` before anything else.

   Success returns the validated plan plus the recorded provenance, in this
   exact key order::

       {"planner": "model", "model_id": <str>, "version": 1,
        "entries": [...], "summary": {...}}

   The entry shape is unchanged from E11 (same key order, same vocabulary);
   ``summary`` is the validated plan's own summary (``validate_plan`` does not
   police it, so a model that omits it yields ``null``).

   Any failure -- ``complete`` raises, the bounded wait times out (when
   ``timeout_seconds`` is given), the output is not JSON, the JSON is not a
   plan, or ``validate_plan`` rejects the plan -- NEVER raises to the caller:
   it falls back to ``memory_placement.plan_placement(...)`` and returns that
   plan with the fallback provenance appended, in this exact key order::

       {"version": 1, "entries": [...], "summary": {...},
        "planner": "deterministic_fallback", "fallback_reason": <token>,
        "fallback_detail": <str>}

   The documented machine tokens for ``fallback_reason``:

   * ``provider_error`` -- ``complete`` raised; ``fallback_detail`` carries
     the exception's message (or its type name when the message is empty);
   * ``timeout`` -- the bounded wait expired (see the mechanism below);
     ``fallback_detail`` describes the expired wait;
   * ``unparseable`` -- the output is not a JSON string or does not parse;
     ``fallback_detail`` carries the parse error;
   * ``invalid_plan`` -- the JSON is not a plan mapping, or
     ``memory_placement.validate_plan`` rejected it; ``fallback_detail``
     carries the validator's exact message (or the not-a-plan refusal).

   Malformed records or policy are refused loudly by the shipped planner's
   input contract (a ``ValueError``), before and after the model call alike;
   the never-raises contract covers the model call and its output.

2. ``plan_placement_auto(records, *, workspace=None, env=None, complete=None,
   model_id="unknown", policy=None, now=None, ontology=None,
   timeout_seconds=None) -> dict`` -- the resolver-driven arm. It resolves the
   ``model_placement`` capability (``src/capabilities.py``, env
   ``RHIZOMA_MODEL_PLACEMENT``, settings key ``modelPlacement``, default OFF):
   when the capability is ON and a ``complete`` callable was supplied it uses
   the model path; otherwise the deterministic path, whose output is
   byte-identical to ``memory_placement.plan_placement`` (the E11 pin).

3. ``openai_compatible_complete(base_url, model, *, api_key=None,
   timeout_seconds=None)`` -- the tiny stdlib adapter: a ``complete(prompt) ->
   str`` callable that POSTs to ``{base_url}/chat/completions`` over
   ``urllib`` with the model and a JSON-only instruction (a system message)
   and returns the assistant's content text. The bearer key is sent only when
   *api_key* is supplied -- the key is a parameter (the caller supplies it,
   typically from an environment variable of their choice); this module never
   reads ``NAN_API_KEY`` or any other key variable on its own. It never logs
   the key or the response body: nothing is printed, and the documented
   ``OpenAICompatibleError`` message carries neither. *timeout_seconds*
   bounds the HTTP call itself (``None``: no bound); the planner's own
   ``timeout_seconds`` bounds the wait on the call separately. Any failure
   raises ``OpenAICompatibleError``, which the planner maps to the
   ``provider_error`` fallback. This adapter is opt-in only: no default path
   constructs or calls it.

The bounded-wait mechanism (documented, stdlib only): when
``plan_placement_with_model`` is given a ``timeout_seconds``, the completion
call runs in a daemon worker thread and the caller waits at most that many
seconds on ``Thread.join``. When the wait expires the worker is abandoned -- a
Python thread cannot be killed, and the daemon flag keeps it from holding the
process open at exit -- and the planner falls back with the ``timeout`` token.
Without a timeout the call runs inline. The worker captures any exception and
re-raises it in the caller thread, so a raising ``complete`` behaves exactly
like an inline one.

Inert by default (S7/S21): importing this module registers nothing, opens
nothing, reads no environment knob, starts no thread and touches no file; the
model path runs only when a caller opts in by supplying a completion callable
AND the ``model_placement`` capability resolves ON. With nothing opted in the
deterministic planner is the only path. Standard library only;
``dependencies = []`` stays.
"""

import json
import math
import threading
import urllib.request
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import rhizoma.core.capabilities as capabilities
import rhizoma.memory.memory_placement as memory_placement
from rhizoma.memory.memory_stack import Observation

__all__ = [
    "OpenAICompatibleError",
    "openai_compatible_complete",
    "plan_placement_auto",
    "plan_placement_with_model",
]


# The documented fallback tokens (see the module docstring).
FALLBACK_PROVIDER_ERROR = "provider_error"
FALLBACK_TIMEOUT = "timeout"
FALLBACK_UNPARSEABLE = "unparseable"
FALLBACK_INVALID_PLAN = "invalid_plan"

# The planner's and the adapter's JSON-only instructions: the output contract
# travels with the prompt and the request, so even a bare completion callable
# is told what to return.
_JSON_ONLY_REPLY = (
    "Return exactly one JSON object and nothing else: no prose, no markdown "
    "fences, no commentary."
)
_JSON_ONLY_SYSTEM_INSTRUCTION = (
    "Respond with a single JSON object and nothing else: no prose, no "
    "markdown fences, no commentary."
)


class OpenAICompatibleError(RuntimeError):
    """The documented error of ``openai_compatible_complete``.

    Raised for any failure of the chat-completions call: a connection or HTTP
    error, an unparsable response, or a response that carries no assistant
    content. The message never carries the bearer key or the response body.
    ``plan_placement_with_model`` maps any exception raised by ``complete`` to
    the ``provider_error`` fallback token, so this error never reaches a
    caller as an exception from the planner.
    """


# --- the deterministic prompt ------------------------------------------------------


def _prompt_record(item: Any) -> Dict[str, Any]:
    """The prompt's view of one record: the fields the planner needs to see.

    A light extraction mirroring the shipped record contract's defaults
    (``layer`` defaults to ``memory_placement.DEFAULT_SOURCE_LAYER``, ``kind``
    to ``episode``, ``entity`` to the record id when absent); the shipped
    planner remains the one that validates records loudly.
    """
    if isinstance(item, Observation):
        source: Mapping[str, Any] = item
        layer = memory_placement.DEFAULT_SOURCE_LAYER
        kind = "episode"
        entity: Any = None
    else:
        source = item
        layer = item.get("layer", memory_placement.DEFAULT_SOURCE_LAYER)
        kind = item.get("kind", "episode")
        entity = item.get("entity", item.get("key"))
    record_id = source.get("id") if isinstance(source, Mapping) else source.id
    content = source.get("content") if isinstance(source, Mapping) else source.content
    valid_from = (
        source.get("valid_from") if isinstance(source, Mapping) else source.valid_from
    )
    return {
        "id": record_id,
        "content": content,
        "layer": layer,
        "kind": kind,
        "entity": entity if isinstance(entity, str) and entity.strip() else record_id,
        "valid_from": valid_from,
    }


def _build_prompt(records: Tuple[Any, ...]) -> str:
    """The deterministic prompt: the records plus the shipped vocabularies.

    Same input, same bytes: the records are rendered sorted by id and every
    list is a shipped set exported by ``memory_placement`` (never an invented
    one). The JSON-only reply instruction travels with the prompt so even a
    bare completion callable is told the output contract.
    """
    items = [_prompt_record(record) for record in records]
    items.sort(key=lambda item: item["id"])
    payload = {
        "task": "memory placement planning",
        "reply": _JSON_ONLY_REPLY,
        "version": memory_placement.PLAN_VERSION,
        "actions": list(memory_placement.ACTIONS),
        "destination_layers": list(memory_placement.DESTINATION_LAYERS),
        "destination_kinds": list(memory_placement.DESTINATION_KINDS),
        "reasons": list(memory_placement.REASONS),
        "records": items,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


# --- the bounded wait ------------------------------------------------------------------


class _BoundedWaitExpired(Exception):
    """The bounded wait expired: the completion call is still running."""


def _validate_timeout(timeout_seconds: Any) -> Optional[float]:
    """The bounded wait, validated loudly (the shipped argument convention)."""
    if timeout_seconds is None:
        return None
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(
            "plan_placement_with_model: timeout_seconds must be a positive "
            f"finite number or None, got {timeout_seconds!r}"
        )
    return float(timeout_seconds)


def _call_complete(
    complete: Callable[[str], str], prompt: str, timeout_seconds: Optional[float]
) -> str:
    """Invoke ``complete(prompt)``, bounded when *timeout_seconds* is given.

    The mechanism the module docstring documents: a daemon worker thread plus
    ``Thread.join(timeout)``, the worker abandoned when the wait expires, any
    exception captured and re-raised in the caller thread.
    """
    if timeout_seconds is None:
        return complete(prompt)
    box: Dict[str, Any] = {"value": None, "error": None}

    def worker() -> None:
        try:
            box["value"] = complete(prompt)
        except BaseException as exc:  # re-raised in the caller thread
            box["error"] = exc

    thread = threading.Thread(
        target=worker, name="rhizoma-model-placement", daemon=True
    )
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        raise _BoundedWaitExpired(
            f"the bounded wait expired after {timeout_seconds}s; the "
            "completion call is still running and was abandoned"
        )
    if box["error"] is not None:
        raise box["error"]
    return box["value"]


# --- the planner -------------------------------------------------------------------------


def _fallback(
    records: Tuple[Any, ...],
    *,
    policy: Optional[Mapping[str, Any]],
    now: Optional[Union[float, Callable[[], float]]],
    reason: str,
    detail: str,
) -> Dict[str, Any]:
    """The deterministic plan with the fallback provenance appended.

    The deterministic planner's own output -- always a valid plan per its E11
    contract -- plus ``planner``/``fallback_reason``/``fallback_detail``.
    """
    plan = memory_placement.plan_placement(records, policy=policy, now=now)
    result = dict(plan)
    result["planner"] = "deterministic_fallback"
    result["fallback_reason"] = reason
    result["fallback_detail"] = detail
    return result


def plan_placement_with_model(
    records: Iterable[Any],
    *,
    complete: Callable[[str], str],
    model_id: str = "unknown",
    policy: Optional[Mapping[str, Any]] = None,
    now: Optional[Union[float, Callable[[], float]]] = None,
    ontology: Optional[Any] = None,
    timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """The model-backed placement planner (see the module docstring).

    Builds the deterministic prompt, calls ``complete``, validates the parsed
    plan with ``memory_placement.validate_plan`` before anything else, and
    never raises for a model-call failure: every failure mode returns the
    deterministic plan with its ``fallback_reason`` token and
    ``fallback_detail``. Malformed records or policy are loud ``ValueError``s
    per the shipped input contract.
    """
    if not callable(complete):
        raise ValueError(
            "plan_placement_with_model: complete must be a callable "
            f"complete(prompt) -> str, got {type(complete).__name__}"
        )
    timeout = _validate_timeout(timeout_seconds)
    try:
        batch = tuple(records)
    except TypeError as exc:
        raise ValueError(
            "plan_placement_with_model: records must be an iterable of "
            f"records, got {records!r}"
        ) from exc

    prompt = _build_prompt(batch)
    try:
        raw = _call_complete(complete, prompt, timeout)
    except _BoundedWaitExpired as exc:
        return _fallback(
            batch, policy=policy, now=now, reason=FALLBACK_TIMEOUT, detail=str(exc)
        )
    except Exception as exc:
        return _fallback(
            batch,
            policy=policy,
            now=now,
            reason=FALLBACK_PROVIDER_ERROR,
            detail=str(exc) or type(exc).__name__,
        )

    if not isinstance(raw, str):
        return _fallback(
            batch,
            policy=policy,
            now=now,
            reason=FALLBACK_UNPARSEABLE,
            detail=(
                f"the completion returned {type(raw).__name__}, "
                "expected a JSON string"
            ),
        )
    try:
        candidate = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        return _fallback(
            batch,
            policy=policy,
            now=now,
            reason=FALLBACK_UNPARSEABLE,
            detail=str(exc),
        )

    if not isinstance(candidate, Mapping):
        return _fallback(
            batch,
            policy=policy,
            now=now,
            reason=FALLBACK_INVALID_PLAN,
            detail="the model output is not a plan mapping",
        )
    try:
        memory_placement.validate_plan(candidate, batch, ontology=ontology)
    except ValueError as exc:
        return _fallback(
            batch,
            policy=policy,
            now=now,
            reason=FALLBACK_INVALID_PLAN,
            detail=str(exc),
        )

    return {
        "planner": "model",
        "model_id": model_id,
        "version": candidate["version"],
        "entries": candidate["entries"],
        "summary": candidate.get("summary"),
    }


def plan_placement_auto(
    records: Iterable[Any],
    *,
    workspace: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    complete: Optional[Callable[[str], str]] = None,
    model_id: str = "unknown",
    policy: Optional[Mapping[str, Any]] = None,
    now: Optional[Union[float, Callable[[], float]]] = None,
    ontology: Optional[Any] = None,
    timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """The resolver-driven placement planner (see the module docstring).

    Resolves the ``model_placement`` capability: when it is ON and a
    ``complete`` callable was supplied, the model path runs; otherwise the
    deterministic path runs and its output is byte-identical to
    ``memory_placement.plan_placement``.
    """
    enabled, _source, _source_path = capabilities.resolve_model_placement(
        workspace=workspace, env=env
    )
    if enabled and complete is not None:
        return plan_placement_with_model(
            records,
            complete=complete,
            model_id=model_id,
            policy=policy,
            now=now,
            ontology=ontology,
            timeout_seconds=timeout_seconds,
        )
    return memory_placement.plan_placement(records, policy=policy, now=now)


# --- the OpenAI-compatible adapter --------------------------------------------------------


def openai_compatible_complete(
    base_url: str,
    model: str,
    *,
    api_key: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> Callable[[str], str]:
    """A ``complete(prompt) -> str`` callable over an OpenAI-compatible endpoint.

    The tiny stdlib adapter the optional model planner can be pointed at
    (see the module docstring for the full contract): POSTs to
    ``{base_url}/chat/completions`` with the model and a JSON-only
    instruction, sends the bearer key only when *api_key* is supplied (never
    reads ``NAN_API_KEY`` on its own), never logs the key or the response
    body, and raises ``OpenAICompatibleError`` on any failure -- which the
    planner maps to the ``provider_error`` fallback. Opt-in only: no default
    path constructs or calls it.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError(
            "openai_compatible_complete: base_url must be a non-blank string"
        )
    if not isinstance(model, str) or not model.strip():
        raise ValueError(
            "openai_compatible_complete: model must be a non-blank string"
        )
    url = base_url.rstrip("/") + "/chat/completions"

    def complete(prompt: str) -> str:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": _JSON_ONLY_SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            # The message carries neither the key nor the response body.
            raise OpenAICompatibleError(
                f"openai-compatible chat completion failed: {exc}"
            ) from exc
        content = None
        choices = payload.get("choices") if isinstance(payload, Mapping) else None
        if isinstance(choices, list) and choices:
            message = (
                choices[0].get("message") if isinstance(choices[0], Mapping) else None
            )
            if isinstance(message, Mapping):
                content = message.get("content")
        if not isinstance(content, str):
            raise OpenAICompatibleError(
                "openai-compatible chat completion response carries no "
                "assistant content"
            )
        return content

    return complete