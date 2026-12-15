"""Pluggable layered memory composition: ports, registry and stack.

Spec: ``odd/tasks/graph-mem-wiki-layers.md`` T4 (S4, S6).

This module is a seam, not a storage system. A memory layer is a
``MemoryPort``: a ``name``, ``read(key) -> tuple[Observation, ...]`` and
``write(items) -> int``. Any object with those members satisfies the protocol
structurally -- no base class, no import of this module needed by an adapter --
so a caller can inject its own implementation without coupling to a concrete
store. The standard library is the entire dependency list.

What the layers are: a cache-like hierarchy of hot and cold places, named by
``LAYER_ORDER`` and described by ``LAYERS``. ``brain_analogy`` is explicitly a
METAPHOR and never a biological claim: it says which familiar role a layer plays
so the names are readable, nothing more.

Configuration is inert by default. ``JAI_CTX_MEMORY_LAYERS`` is a
comma-separated list of layer names; blank, ``off``, ``-`` and whitespace mean
"no layers", and then ``stack_from_env`` returns an empty stack without
resolving or touching any adapter. Parsing is deterministic: names are
lowercased and stripped, empty segments are skipped, duplicates keep their
first occurrence, and an unknown layer name raises ``ValueError`` instead of
being silently dropped -- a typo must not look like a working configuration.

Operations compose over the ports:

* ``promote(src, dst, items)`` reads source keys (or accepts ``Observation``
  items directly) and writes the collected observations to the destination in
  input order;
* ``evict(layer, keys)`` delegates to the adapter's optional ``evict(keys)``
  verb, because the minimal read/write protocol has no delete operation; an
  adapter without it fails loudly with ``MemoryStackError``;
* ``consolidate(dst, key, sources=None)`` reads ``key`` from the source layers
  in composition order (or the explicit order given), merges observations
  deduplicating by ``id`` with the first occurrence winning, and writes the
  merged tuple to ``dst``.
"""

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

# The knob this module reads. It is always passed as a mapping by a caller;
# when the argument is omitted the process environment is the fallback.
MEMORY_LAYERS_ENV: str = "JAI_CTX_MEMORY_LAYERS"


@dataclass(frozen=True)
class Observation:
    """One memory item as a layer sees it: identity, text, provenance, time.

    Frozen so a stack can hand the same value between layers without a layer
    rewriting it behind the caller's back. ``tags`` is normalized to a tuple in
    ``__post_init__`` so a list passed by a caller cannot make the value
    unhashable later.
    """

    id: str
    title: str
    content: str
    source: str = ""
    tags: Tuple[str, ...] = ()
    valid_from: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.tags, tuple):
            object.__setattr__(self, "tags", tuple(self.tags))


@dataclass(frozen=True)
class LayerSpec:
    """What one layer is, in operational terms, with a labelled metaphor."""

    name: str
    residence: str
    volatility: str
    brain_analogy: str
    cost_hint: str


LAYER_ORDER: Tuple[str, ...] = ("l1", "l2", "ram", "gpu", "disk")

LAYERS: Mapping[str, LayerSpec] = MappingProxyType(
    {
        "l1": LayerSpec(
            name="l1",
            residence="process-local hot slot, smallest and fastest",
            volatility="volatile: lost when the process exits",
            brain_analogy=(
                "METAPHOR ONLY: sensory memory -- a brief perceptual buffer of "
                "what just arrived; not a biological claim"
            ),
            cost_hint="cheapest to read, smallest capacity",
        ),
        "l2": LayerSpec(
            name="l2",
            residence="process-local warm cache, second tier beside l1",
            volatility="volatile: cleared on restart",
            brain_analogy=(
                "METAPHOR ONLY: working memory -- the small attended set "
                "currently in use; not a biological claim"
            ),
            cost_hint="cheap, one step slower than l1",
        ),
        "ram": LayerSpec(
            name="ram",
            residence="host memory staging tier",
            volatility="volatile: cleared on host restart",
            brain_analogy=(
                "METAPHOR ONLY: hippocampal consolidation -- a staging area that "
                "gathers items before they move to long-term storage; not a "
                "biological claim"
            ),
            cost_hint="moderate latency, larger than the cache tiers",
        ),
        "gpu": LayerSpec(
            name="gpu",
            residence="accelerator memory for bulk and parallel work",
            volatility="volatile: faster but smaller than host memory",
            brain_analogy=(
                "METAPHOR ONLY: fast parallel activation -- a hot workspace for "
                "bulk recall, not a distinct organ; not a biological claim"
            ),
            cost_hint="high bandwidth, capacity bounded by the device",
        ),
        "disk": LayerSpec(
            name="disk",
            residence="durable local storage across sessions",
            volatility="durable: survives process and host restarts",
            brain_analogy=(
                "METAPHOR ONLY: neocortical long-term store -- durable storage "
                "where consolidated items live; not a biological claim"
            ),
            cost_hint="cheapest per byte, slowest to read",
        ),
    }
)


class MemoryStackError(Exception):
    """A stack operation was asked of an adapter that cannot perform it."""


@runtime_checkable
class MemoryPort(Protocol):
    """What a memory layer exposes to the stack, and nothing more.

    Structural on purpose: an adapter satisfies it by having these members,
    never by inheriting from anything in this module.
    """

    @property
    def name(self) -> str:
        """The adapter's own name, advisory for diagnostics."""

    def read(self, key: str) -> Tuple[Observation, ...]:
        """Observations stored under *key*, in the adapter's own order."""

    def write(self, items: Iterable[Observation]) -> int:
        """Accept *items* and return how many were written."""


ADAPTERS: Dict[str, MemoryPort] = {}


def _normalize_name(name: object, *, context: str) -> str:
    """One normalization for every name this module accepts."""
    if not isinstance(name, str):
        raise ValueError(
            f"{context} needs a non-empty string name, got {type(name).__name__}"
        )
    key = name.strip().lower()
    if not key:
        raise ValueError(f"{context} needs a non-empty name")
    return key


def _validate_adapter(adapter: object) -> None:
    """A structural conformance check with a loud error, never a wrapper class."""
    if adapter is None:
        raise ValueError("a memory adapter must implement read(key) and write(items)")
    if not callable(getattr(adapter, "read", None)) or not callable(
        getattr(adapter, "write", None)
    ):
        raise ValueError(
            f"adapter {type(adapter).__name__} must implement callable read and write"
        )
    try:
        adapter_name = getattr(adapter, "name")
    except AttributeError:
        raise ValueError("a memory adapter must expose a name property") from None
    if not isinstance(adapter_name, str) or not adapter_name.strip():
        raise ValueError("a memory adapter must expose a non-empty name")


def register_adapter(name: str, adapter: MemoryPort) -> None:
    """Put *adapter* in the registry under a normalized layer name.

    Refuses a blank name, an object that cannot read and write, and a duplicate
    name. Refusal happens before any mutation, so a rejected registration
    leaves the registry and every adapter exactly as they were.
    """
    key = _normalize_name(name, context="register_adapter")
    _validate_adapter(adapter)
    if key in ADAPTERS:
        raise ValueError(
            f"memory adapter {key!r} already exists; refusing to shadow it"
        )
    ADAPTERS[key] = adapter


def resolve_adapter(name: str) -> MemoryPort:
    """The registered adapter for *name*, or a loud ``ValueError``."""
    key = _normalize_name(name, context="resolve_adapter")
    if key not in ADAPTERS:
        known = ", ".join(sorted(ADAPTERS)) or "(none)"
        raise ValueError(
            f"unknown memory adapter {key!r}; registered adapters: {known}"
        )
    return ADAPTERS[key]


def configured_adapters(env: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The layer names configured in ``JAI_CTX_MEMORY_LAYERS``, in order.

    Blank, ``off``, ``-`` and whitespace-only values mean no layers. Otherwise
    the value is split on commas, each token is stripped and lowercased, empty
    tokens are skipped, duplicates keep their first occurrence, and a token
    outside ``LAYER_ORDER`` raises ``ValueError``. The caller's mapping is the
    only environment consulted when one is supplied.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get(MEMORY_LAYERS_ENV)
    if raw is None:
        return ()
    text = str(raw).strip().lower()
    if text in ("", "off", "-"):
        return ()
    ordered: List[str] = []
    seen = set()
    for segment in text.split(","):
        token = segment.strip().lower()
        if not token:
            continue
        if token not in LAYER_ORDER:
            known = ", ".join(LAYER_ORDER)
            raise ValueError(
                f"unknown memory layer {token!r} in {MEMORY_LAYERS_ENV}; "
                f"expected one of {known}"
            )
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return tuple(ordered)


class MemoryStack:
    """Adapters composed by layer name; no inheritance, no hidden state.

    The mapping passed to the constructor fixes the composition order, which
    is also the order ``consolidate`` reads sources in. Only layer names from
    ``LAYER_ORDER`` are composed. An empty stack has no adapters and every
    operation refuses before touching anything.
    """

    def __init__(self, adapters: Optional[Mapping[str, MemoryPort]] = None) -> None:
        composed: Dict[str, MemoryPort] = {}
        if adapters is not None:
            for raw_name, adapter in adapters.items():
                key = _normalize_name(raw_name, context="MemoryStack")
                if key not in LAYER_ORDER:
                    known = ", ".join(LAYER_ORDER)
                    raise ValueError(
                        f"unknown memory layer {key!r}; expected one of {known}"
                    )
                if key in composed:
                    raise ValueError(f"memory layer {key!r} was composed twice")
                _validate_adapter(adapter)
                composed[key] = adapter
        self._adapters: Dict[str, MemoryPort] = composed

    @property
    def layers(self) -> Tuple[str, ...]:
        """The composed layer names, in composition order."""
        return tuple(self._adapters)

    def __len__(self) -> int:
        return len(self._adapters)

    def __contains__(self, layer: object) -> bool:
        if not isinstance(layer, str):
            return False
        return layer.strip().lower() in self._adapters

    def _require(self, layer: str) -> Tuple[str, MemoryPort]:
        key = _normalize_name(layer, context="MemoryStack")
        if key not in self._adapters:
            known = ", ".join(self.layers) or "(none)"
            raise ValueError(
                f"layer {key!r} is not composed in this stack; "
                f"composed layers: {known}"
            )
        return key, self._adapters[key]

    def read(self, layer: str, key: str) -> Tuple[Observation, ...]:
        """Delegate a key read to the adapter composed at *layer*."""
        _, port = self._require(layer)
        return port.read(key)

    def write(self, layer: str, items: Iterable[Observation]) -> int:
        """Delegate an item write to the adapter composed at *layer*."""
        _, port = self._require(layer)
        return port.write(tuple(items))

    def promote(
        self,
        src: str,
        dst: str,
        items: Iterable[Union[Observation, str]],
    ) -> int:
        """Move *items* from *src* into *dst*, preserving order.

        An ``Observation`` item is written as-is; any other item is treated as
        a key and read from *src*. Both layers are validated before the first
        read, so a missing layer leaves the adapters untouched. The collected
        tuple is written to *dst* even when empty, and the destination's own
        write count is returned.
        """
        _, src_port = self._require(src)
        _, dst_port = self._require(dst)
        collected: List[Observation] = []
        for item in items:
            if isinstance(item, Observation):
                collected.append(item)
            else:
                collected.extend(src_port.read(item))
        return dst_port.write(tuple(collected))

    def evict(self, layer: str, keys: Iterable[str]) -> int:
        """Ask the adapter at *layer* to drop *keys*; return its count."""
        _, port = self._require(layer)
        evict = getattr(port, "evict", None)
        if not callable(evict):
            raise MemoryStackError(
                f"adapter for layer {layer!r} does not support eviction: "
                "it has no callable evict(keys)"
            )
        return evict(tuple(keys))

    def consolidate(
        self,
        dst: str,
        key: str,
        sources: Optional[Iterable[str]] = None,
    ) -> int:
        """Merge observations for *key* from sources into *dst*.

        With no explicit *sources*, every composed layer except *dst* is read
        in composition order. An explicit *sources* list is validated in full
        before the first read and then read in the given order. Observations
        are merged deduplicating by ``id`` with the first occurrence winning.
        With no source layers at all this returns ``0`` without touching an
        adapter; otherwise the merged tuple (possibly empty) is written to
        *dst* and its write count is returned.
        """
        dst_key, dst_port = self._require(dst)
        if sources is None:
            source_names = [
                name for name in self._adapters if name != dst_key
            ]
        else:
            source_names = []
            for raw in sources:
                source_key, _ = self._require(raw)
                source_names.append(source_key)
        if not source_names:
            return 0
        merged: List[Observation] = []
        seen_ids = set()
        for name in source_names:
            for obs in self._adapters[name].read(key):
                if obs.id in seen_ids:
                    continue
                seen_ids.add(obs.id)
                merged.append(obs)
        return dst_port.write(tuple(merged))


def stack_from_env(
    env: Optional[Mapping[str, str]] = None,
) -> MemoryStack:
    """Build a ``MemoryStack`` from ``JAI_CTX_MEMORY_LAYERS`` and the registry.

    With no configured layers this returns an empty stack and resolves no
    adapter at all. A configured layer with no registered adapter raises
    ``ValueError`` naming the missing layer, leaving every registered adapter
    untouched.
    """
    configured = configured_adapters(env)
    if not configured:
        return MemoryStack({})
    adapters: Dict[str, MemoryPort] = {}
    for layer in configured:
        adapters[layer] = resolve_adapter(layer)
    return MemoryStack(adapters)
