"""Deterministic exporter from the memory stack to the GPUI memory-view JSON.

Spec: ``odd/tasks/gpui-memory-view.md`` T44 (S6 "the zero-dependency rule
stays untouched", S7 "the Python exporter ships its own tests"). The document
this module produces is exactly what the Rust crate ``gpui-memory-view``
parses and validates (``gpui-memory-view/src/model.rs``, seeded by
``gpui-memory-view/fixtures/sample-graph.json``); the schema id is
``rhizoma-view/1`` since the Rhizoma rebrand (T1), with the Rust crate
accepting the legacy ``jai-memory-view/1`` on read (T4).

Contract, in one paragraph: ``export_graph(nodes, relations=(), *, now=None)``
maps shipped memory records (``memory_stack.Observation``-like objects or
mappings carrying any of the crate's node fields) plus relations
(``memory_graph.Relation``-like objects or mappings carrying the crate's edge
fields) into ``{"schema": ..., "nodes": [...], "edges": [...]}``, validated
with loud ``ValueError`` messages and ordered deterministically. Nothing is
ever dropped: superseded and flagged nodes and closed (``invalid_at``) edges
export exactly as they are. ``graph_to_json`` renders the same document as
stable pretty JSON text, ``write_graph`` validates first and then writes it
atomically, and ``python -m memory_view_export INPUT.json OUTPUT.json``
round-trips a document through the same validation.

Inputs and outputs
------------------

* Nodes: ``memory_stack.Observation`` instances, any mapping with the crate's
  node keys, or any object carrying ``id`` + ``title`` attributes. An
  ``Observation.source`` that is non-empty lands on ``source_path`` when the
  record carries no explicit ``source_path``; ``Observation.tags`` (a tuple)
  exports as a JSON list.
* Relations: ``memory_graph.Relation`` instances or mappings with the crate's
  edge keys. A ``Relation`` has no id of its own, so the exporter derives one
  deterministically: ``rel:<src>-><dst>:<kind>``. Integer endpoints (the
  ``memory_graph`` sidecar stores them as ``int``) stringify, because the
  crate's ids are strings.
* Mappings may carry keys outside the crate schema; they pass through
  untouched (the crate ignores unknown keys), so no data is ever dropped.

Documented defaults (every one validates in the crate)
------------------------------------------------------

* Node ``kind`` ``"semantic"``, ``layer`` ``"L2"``, ``state`` ``"current"``,
  ``salience`` ``0.0``, ``valence`` ``0.0``, ``confidence`` ``0.5``,
  ``tags`` ``[]``, ``history`` ``[]``.
* Node ``valid_from``: when absent it falls back to ``now``; with no ``now``
  the export raises (an invented instant would be a lie). ``created`` falls
  back to the resolved ``valid_from``.
* Edge ``weight``: ``0.5`` (``memory_graph.DEFAULT_WEIGHT``; this module must
  stay stdlib-only, so the constant is restated, not imported).
* Edge ``valid_from``: when absent it falls back to ``now``, same rule.
* ``invalid_at`` that is ``null``/absent/blank means an open window and is
  omitted from the output, matching the crate's ``None`` = "vigente".
* ``now`` accepts a string or anything with ``isoformat()`` (a ``datetime``).

Validation (mirrors ``model.rs`` wording; ranges are checked before the
``valid_from`` fallback because a bad number is the caller's defect, not a
missing instant)
--------------------------------------------------------------------------

Duplicate ids, empty or non-string ids, dangling endpoints, self-loops,
unknown ``kind``/``layer``/``state`` (the closed vocabularies), missing
``title``/``content``/``rel``, and out-of-range ``salience``/``valence``/
``confidence``/``trust``/``weight`` or non-finite numbers all raise
``ValueError``. ``rel`` also accepts the crate's ``kind`` alias.

Resolution order (pinned by the tests): node ids first, then the edges,
then the node fields. An edge defect is therefore reported as an edge defect
(a dangling endpoint never hides behind a node that is missing an instant),
and node ``valid_from`` resolution runs last, so the ``now=`` hint only
fires once every edge is known to be well formed.

Limits, stated so they are not mistaken for coverage
----------------------------------------------------

* ``rel`` and ``verdict`` are free strings here because the crate enforces no
  vocabulary on them (``verdict`` belongs to the upstream
  ``contradiction.decide`` contract); only ``kind``/``layer``/``state`` are
  closed.
* Deterministic ordering is the crate's own: nodes by
  ``(layer, kind order, salience desc, id asc)``, edges by
  ``(from, to, rel, id)`` — independent of the input permutation.
* Read-only by default: the module never touches the retrieval path, reads no
  environment knob, and imports stdlib only. ``write_graph`` is the single
  writer, validating before it writes and leaving no file (or temp file)
  behind when validation fails.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Union

__all__ = [
    "DEFAULT_WEIGHT",
    "KINDS",
    "LAYERS",
    "SCHEMA_ID",
    "STATES",
    "export_graph",
    "export_store_rows",
    "graph_to_json",
    "write_graph",
]

# The crate's schema id and closed vocabularies (model.rs, in design order).
# The Rhizoma rebrand (T1) stamps ``rhizoma-view/1``; the Rust crate accepts
# the legacy ``jai-memory-view/1`` on read (T4's surface).
SCHEMA_ID = "rhizoma-view/1"
KINDS = ("semantic", "episodic", "procedural", "relational")
LAYERS = ("L0", "L1", "L2", "L3", "L4", "L5")
STATES = ("current", "superseded", "flagged")

# memory_graph.DEFAULT_WEIGHT, restated because this module stays stdlib-only.
DEFAULT_WEIGHT = 0.5

# Documented defaults for absent optional node values.
_DEFAULT_KIND = "semantic"
_DEFAULT_LAYER = "L2"
_DEFAULT_STATE = "current"
_DEFAULT_SALIENCE = 0.0
_DEFAULT_VALENCE = 0.0
_DEFAULT_CONFIDENCE = 0.5

# The crate's node keys; anything else in a mapping passes through untouched.
_NODE_KEYS = (
    "id", "kind", "layer", "state", "title", "content", "salience",
    "valence", "confidence", "trust", "scope", "valid_from", "invalid_at",
    "created", "source_path", "hash", "ingested_at", "recorded_via",
    "history", "tags",
)

# The crate's edge keys plus its ``kind`` alias for ``rel``.
_EDGE_KEYS = (
    "id", "from", "to", "rel", "kind", "weight", "valid_from",
    "invalid_at", "verdict",
)

_USAGE = "usage: python -m memory_view_export INPUT.json OUTPUT.json"


# --- input extraction ----------------------------------------------------------


def _node_fields(value: Any) -> Any:
    """One node input as a plain mapping of the fields it carries."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "keys"):
        return dict(value)
    if hasattr(value, "id") and hasattr(value, "title"):
        fields: dict = {}
        for name in _NODE_KEYS:
            field = getattr(value, name, None)
            if field is not None:
                fields[name] = field
        source = getattr(value, "source", None)
        if source and "source_path" not in fields:
            fields["source_path"] = source
        return fields
    raise ValueError(
        "node must be a mapping or an Observation-like object, got "
        f"{type(value).__name__}"
    )


def _edge_fields(value: Any) -> Any:
    """One relation input as a plain mapping of the crate's edge fields."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "keys"):
        return dict(value)
    if hasattr(value, "src_id") and hasattr(value, "dst_id"):
        # A memory_graph.Relation: no id of its own, so derive a
        # deterministic one; int endpoints stringify (the crate's ids are
        # strings).
        src = str(value.src_id)
        dst = str(value.dst_id)
        kind = getattr(value, "kind", None)
        weight = getattr(value, "weight", None)
        return {
            "id": f"rel:{src}->{dst}:{kind}",
            "from": src,
            "to": dst,
            "rel": kind,
            "weight": DEFAULT_WEIGHT if weight is None else float(weight),
            "valid_from": getattr(value, "valid_from", None),
            "invalid_at": getattr(value, "invalid_at", None),
        }
    raise ValueError(
        "edge must be a mapping or a memory_graph.Relation, got "
        f"{type(value).__name__}"
    )


def _resolve_now(now: Any) -> Optional[str]:
    """The ``now`` fallback instant as text, or ``None`` when absent."""
    if now is None:
        return None
    if isinstance(now, str):
        if not now.strip():
            raise ValueError("now must not be empty")
        return now
    isoformat = getattr(now, "isoformat", None)
    if callable(isoformat):
        return str(isoformat())
    raise TypeError(f"now must be a string or a datetime, got {type(now).__name__}")


# --- validation ----------------------------------------------------------------


def _check_range(subject: str, name: str, value: Any, lo: int, hi: int) -> None:
    """One numeric field inside its closed range, or a loud ``ValueError``.

    The message mirrors ``model.rs``: ``{subject}: {name} {value} out of
    range [{lo}, {hi}]``. A non-number (or ``NaN``/``inf``/``bool``) is a
    different defect and gets its own message.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{subject}: {name} must be a finite number, got {value!r}"
        )
    if not (lo <= value <= hi):
        raise ValueError(
            f"{subject}: {name} {value} out of range [{lo}, {hi}]"
        )


def _resolve_instant(subject: str, name: str, value: Any, now: Optional[str]) -> str:
    """A required validity instant: supplied, else ``now``, else raise."""
    if value is None:
        if now is None:
            raise ValueError(
                f"{subject}: {name} missing; supply it or pass now= to "
                "export_graph"
            )
        return now
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{subject}: {name} must not be empty")
        return value
    raise ValueError(
        f"{subject}: {name} must be a string, got {value!r}"
    )


def _optional_instant(value: Any) -> Optional[str]:
    """An optional instant: ``null``/absent/blank means an open window."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


# --- node and edge export -------------------------------------------------------


def _export_node(record: Any, now: Optional[str]) -> dict:
    """Validate one node record and build its crate node dict."""
    node_id = record["id"]  # validated non-empty string in the first pass
    subject = f"node {node_id}"

    for name in ("title", "content"):
        if record.get(name) is None:
            raise ValueError(f"{subject}: {name} is required")

    kind = record.get("kind")
    if kind is None:
        kind = _DEFAULT_KIND
    elif kind not in KINDS:
        raise ValueError(
            f"unknown node kind {kind!r}; expected one of "
            + ", ".join(KINDS)
        )

    layer = record.get("layer")
    if layer is None:
        layer = _DEFAULT_LAYER
    elif layer not in LAYERS:
        raise ValueError(
            f"unknown node layer {layer!r}; expected one of "
            + ", ".join(LAYERS)
        )

    state = record.get("state")
    if state is None:
        state = _DEFAULT_STATE
    elif state not in STATES:
        raise ValueError(
            f"unknown node state {state!r}; expected one of "
            + ", ".join(STATES)
        )

    salience = record.get("salience")
    if salience is None:
        salience = _DEFAULT_SALIENCE
    else:
        _check_range(subject, "salience", salience, 0, 1)

    valence = record.get("valence")
    if valence is None:
        valence = _DEFAULT_VALENCE
    else:
        _check_range(subject, "valence", valence, -1, 1)

    confidence = record.get("confidence")
    if confidence is None:
        confidence = _DEFAULT_CONFIDENCE
    else:
        _check_range(subject, "confidence", confidence, 0, 1)

    trust = record.get("trust")
    if trust is not None:
        _check_range(subject, "trust", trust, 0, 1)

    valid_from = _resolve_instant(subject, "valid_from", record.get("valid_from"), now)
    created = record.get("created")
    if created is None:
        created = valid_from

    node: dict = {
        "id": node_id,
        "kind": kind,
        "layer": layer,
        "state": state,
        "title": record["title"],
        "content": record["content"],
        "salience": salience,
        "valence": valence,
        "confidence": confidence,
        "valid_from": valid_from,
        "created": created,
    }
    for name in (
        "trust", "scope", "source_path", "hash", "ingested_at",
        "recorded_via",
    ):
        value = record.get(name)
        if value is not None:
            node[name] = value
    invalid_at = _optional_instant(record.get("invalid_at"))
    if invalid_at is not None:
        node["invalid_at"] = invalid_at
    tags = record.get("tags")
    node["tags"] = list(tags) if tags is not None else []
    history = record.get("history")
    node["history"] = list(history) if history is not None else []
    for name, value in record.items():
        if name not in _NODE_KEYS:
            node[name] = value
    return node


def _export_edge(record: Any, node_ids: set, now: Optional[str]) -> dict:
    """Validate one relation record and build its crate edge dict."""
    edge_id = record["id"]  # validated non-empty string in the first pass
    subject = f"edge {edge_id}"

    for name in ("from", "to"):
        value = record.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{subject}: {name} must not be empty")
        if not isinstance(value, str):
            raise ValueError(
                f"{subject}: {name} must be a non-empty string, got {value}"
            )

    src = record["from"]
    dst = record["to"]
    if src not in node_ids:
        raise ValueError(f"{subject}: unknown endpoint {src}")
    if dst not in node_ids:
        raise ValueError(f"{subject}: unknown endpoint {dst}")
    if src == dst:
        raise ValueError(f"{subject}: self-loop on {src}")

    rel = record.get("rel")
    if rel is None:
        rel = record.get("kind")  # the crate's alias for exporters that spell it so
    if rel is None:
        raise ValueError(f"{subject}: rel missing; supply rel or kind")

    valid_from = _resolve_instant(subject, "valid_from", record.get("valid_from"), now)

    weight = record.get("weight")
    if weight is None:
        weight = DEFAULT_WEIGHT
    else:
        _check_range(subject, "weight", weight, 0, 1)

    edge: dict = {
        "id": edge_id,
        "from": src,
        "to": dst,
        "rel": rel,
        "weight": weight,
        "valid_from": valid_from,
    }
    invalid_at = _optional_instant(record.get("invalid_at"))
    if invalid_at is not None:
        edge["invalid_at"] = invalid_at
    verdict = record.get("verdict")
    if verdict is not None:
        edge["verdict"] = verdict
    for name, value in record.items():
        if name not in _EDGE_KEYS:
            edge[name] = value
    return edge


# --- public surface --------------------------------------------------------------


def export_graph(
    nodes: Iterable[Any],
    relations: Iterable[Any] = (),
    *,
    now: Optional[Any] = None,
) -> dict:
    """Map memory records and relations into the ``rhizoma-view/1`` document.

    Validated, deterministically ordered, read-only: the inputs are never
    mutated and nothing is dropped or invented. Raises ``ValueError`` with the
    documented messages on any invalid record (see the module docstring).
    """
    now_value = _resolve_now(now)
    node_records = [_node_fields(node) for node in nodes]
    edge_records = [_edge_fields(edge) for edge in relations]

    # First pass: node ids, before any field check, so a duplicate is reported
    # as a duplicate even when the records carry other defects.
    node_ids: set = set()
    for record in node_records:
        value = record.get("id")
        if not isinstance(value, str):
            raise ValueError(
                f"node id must be a non-empty string, got {value}"
            )
        if not value.strip():
            raise ValueError("node id must not be empty")
        if value in node_ids:
            raise ValueError(f"duplicate node id {value}")
        node_ids.add(value)

    # Second pass: edge ids, same reason.
    edge_ids: set = set()
    for record in edge_records:
        value = record.get("id")
        if not isinstance(value, str):
            raise ValueError(
                f"edge id must be a non-empty string, got {value}"
            )
        if not value.strip():
            raise ValueError("edge id must not be empty")
        if value in edge_ids:
            raise ValueError(f"duplicate edge id {value}")
        edge_ids.add(value)

    # Third pass: the edges, before the node fields, so an edge defect is
    # reported as an edge defect and never masked by a node missing an
    # instant (the resolution order the tests pin).
    exported_edges = [
        _export_edge(record, node_ids, now_value) for record in edge_records
    ]

    # Fourth pass: the nodes, with the ``valid_from``/``now`` resolution last.
    exported_nodes = [_export_node(record, now_value) for record in node_records]

    # The crate's canonical order (model.rs), independent of input permutation.
    exported_nodes.sort(
        key=lambda n: (
            LAYERS.index(n["layer"]),
            KINDS.index(n["kind"]),
            -n["salience"],
            n["id"],
        )
    )
    exported_edges.sort(key=lambda e: (e["from"], e["to"], e["rel"], e["id"]))

    return {"schema": SCHEMA_ID, "nodes": exported_nodes, "edges": exported_edges}


def export_store_rows(rows: Iterable[Any], *, now: Optional[Any] = None) -> dict:
    """The studio's stored rows as a ``rhizoma-view/1`` document.

    An additive seam for the studio's read-only export route: each stored row
    (the ``SqliteStoreView`` row shape -- ``id``/``title``/``content``/
    ``source``/``tags``/``valid_from``/``salience``/``valence``/
    ``created_at``) maps onto the crate's node fields -- ``id`` stringifies
    (the crate's ids are strings), ``source`` lands on ``source_path`` (the
    same mapping the ``Observation`` path uses), ``created_at`` on ``created``
    -- and the nodes go through ``export_graph``'s own validation and
    canonical ordering, so the document is the same validated schema with the
    same id. Existing export behavior is untouched: this function only feeds
    ``export_graph``; a row that cannot validate is a loud ``ValueError`` from
    it, never a silent drop.
    """
    nodes = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(
                "store row must be a mapping, got " + type(row).__name__
            )
        node: dict = {}
        if row.get("id") is not None:
            node["id"] = str(row["id"])
        for name in ("title", "content", "valid_from", "salience", "valence"):
            if row.get(name) is not None:
                node[name] = row[name]
        if row.get("created_at") is not None:
            node["created"] = row["created_at"]
        if row.get("tags"):
            node["tags"] = list(row["tags"])
        source = row.get("source")
        if source:
            node["source_path"] = source
        nodes.append(node)
    return export_graph(nodes, (), now=now)


def graph_to_json(
    nodes: Iterable[Any],
    relations: Iterable[Any] = (),
    *,
    now: Optional[Any] = None,
) -> str:
    """The exported document as stable pretty JSON text (trailing newline)."""
    graph = export_graph(nodes, relations, now=now)
    return json.dumps(graph, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_graph(
    path: Any,
    nodes: Iterable[Any],
    relations: Iterable[Any] = (),
    *,
    now: Optional[Any] = None,
) -> Path:
    """Validate, then write the document atomically; returns the target path.

    Validation runs before anything is created, so a rejected export leaves no
    file and no temp file behind. The write goes through a ``.tmp`` sibling and
    an atomic replace, so the bytes are stable across runs.
    """
    text = graph_to_json(nodes, relations, now=now)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target)
    return target


# --- the tiny CLI ------------------------------------------------------------------


def main(argv: Optional[list] = None) -> int:
    """``python -m memory_view_export INPUT.json OUTPUT.json``.

    Reads a ``rhizoma-view`` document (extra top-level keys such as
    ``schema`` are ignored), re-exports it through the same validation, and
    writes the stable pretty JSON. Exit codes: 0 success, 1 invalid input or
    document, 2 usage.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write(_USAGE + "\n")
        return 2
    source, target = args
    try:
        document = json.loads(Path(source).read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("input document must be a JSON object")
        text = graph_to_json(document.get("nodes", []), document.get("edges", []))
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"memory_view_export: {exc}\n")
        return 1
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp = target_path.with_name(target_path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())