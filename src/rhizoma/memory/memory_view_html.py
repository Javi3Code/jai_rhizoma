"""Deterministic renderer from the memory-view JSON to ONE static HTML file.

Spec: ``odd/tasks/product-evolution.md`` E4 (S4 "a read-only, self-contained
static HTML view produced from the shipped export", S11). The input is the
same document ``memory_view_export`` produces (``export_graph`` /
``graph_to_json``): ``{"schema": "rhizoma-view/1", "nodes": [...],
"edges": [...]}``. The output is one self-contained HTML file -- inline CSS
and inline JS only, ``lang="en"``, no external request, no inline credential,
byte-identical for identical input -- showing node cards (id, title, layer,
kind, salience and the export's provenance fields ``source_path``, ``hash``,
``ingested_at``, ``recorded_via``), edge rows (``from`` → ``to`` with the
relation), total counts, a labeled text filter (case-insensitive substring
over id, title and content), a layer select built from the layers present,
and a detail panel with the selected node's full fields.

Public API
----------

* ``render_html(graph, *, title=None) -> str`` -- validate *graph* (a
  ``Mapping`` with a ``nodes`` list and an ``edges`` list) and return the one
  HTML document as text (trailing newline). *title* is the document heading
  and ``<title>``; falsy titles fall back to ``"Rhizoma memory view"``.
* ``write_html(path, nodes, relations=(), *, now=None, title=None) -> Path``
  -- the writer, mirroring ``memory_view_export.write_graph``: validate the
  records through ``export_graph`` (which raises before any file exists),
  render, then write atomically through a ``.tmp`` sibling and replace, so a
  rejected export leaves no file and no temp file behind. Returns the target
  path. ``now`` is the ``export_graph`` instant fallback for records missing
  ``valid_from`` -- never a render-time clock: this module imports no clock,
  so the only date text in the document is the graph's own.

Schema acceptance (mirrors ``gpui-memory-view/src/model.rs``)
-------------------------------------------------------------

``rhizoma-view/1`` and the legacy ``jai-memory-view/1`` are accepted; an
absent or ``null`` schema is accepted (the crate reader defaults the optional
key); any other schema raises. Validation (loud ``ValueError``, exact
messages, pinned by the tests):

* ``graph must be a mapping, got {type}`` -- *graph* is not a ``Mapping``;
* ``unsupported schema {schema!r}: expected 'rhizoma-view/1' or the legacy
  'jai-memory-view/1'`` -- any other schema id;
* ``graph 'nodes' must be a list`` / ``graph 'edges' must be a list`` -- the
  key is missing or not a ``list``;
* ``graph 'nodes' entries must be mappings, got {type}`` /
  ``graph 'edges' entries must be mappings, got {type}`` -- an entry is not a
  ``Mapping``.

Escaping (pinned by the tests with hostile labels)
--------------------------------------------------

Every interpolated value is HTML-escaped (``& < > " '``). The JSON the page's
JS reads is embedded in a ``<script type="application/json">`` block with
``<`` escaped as ``\\u003c``, so neither ``</script>`` nor ``<!--`` can break
out of the block. No inline event-handler attributes exist: the script block
attaches its listeners, and the node cards are ``<button>`` elements, so the
view stays keyboard-reachable.

Credential rule
---------------

The exporter passes unknown mapping keys through untouched, so a graph can
carry key-like fields; a static view may be shared, so it must not leak them.
Top-level node/edge keys whose names contain any of (case-insensitive)
``api_key``, ``apikey``, ``api-key``, ``token``, ``secret``, ``password``,
``credential``, ``authorization``, ``bearer``, ``private_key``,
``access_key`` render as ``[redacted]`` -- in the markup and in the embedded
JSON alike. Over-redaction is preferred over leaking; no crate field matches
any hint.

Limits, stated so they are not mistaken for coverage
----------------------------------------------------

* Deterministic: no timestamp, no clock import, no environment read; two
  renders of the same graph are byte-identical.
* The filters hide node cards only; the edge list stays complete (the view is
  a reading surface, not the crate's live filter rail).
* Read-only by default: nothing is written unless ``write_html`` (or the CLI
  ``--html`` option) names a path; the module never touches the retrieval
  path and imports stdlib plus ``memory_view_export`` only.
"""

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from rhizoma.memory.memory_view_export import LAYERS, SCHEMA_ID, export_graph

__all__ = [
    "LEGACY_SCHEMA_ID",
    "SCHEMA_ID",
    "render_html",
    "write_html",
]

# The crate's legacy schema id (model.rs LEGACY_SCHEMA_ID): views exported
# before the Rhizoma rebrand still render through it.
LEGACY_SCHEMA_ID = "jai-memory-view/1"
ACCEPTED_SCHEMA_IDS = (SCHEMA_ID, LEGACY_SCHEMA_ID)

# The deterministic default heading when no title is passed.
DEFAULT_TITLE = "Rhizoma memory view"

# The provenance fields the shipped export carries (memory_view_export /
# model.rs Node): rendered on the node cards when present.
_PROVENANCE_KEYS = ("source_path", "hash", "ingested_at", "recorded_via")

# Top-level key hints whose values are never rendered (the credential rule).
_CREDENTIAL_KEY_HINTS = (
    "api_key", "apikey", "api-key", "token", "secret", "password",
    "credential", "authorization", "bearer", "private_key", "access_key",
)
_REDACTED = "[redacted]"

# The five characters every interpolated value is escaped for.
_ESCAPES = (
    ("&", "&amp;"),
    ("<", "&lt;"),
    (">", "&gt;"),
    ('"', "&quot;"),
    ("'", "&#39;"),
)

_CSS = """\
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 72rem; padding: 1.5rem; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.5; background: #ffffff; color: #111827; }
header h1 { font-size: 1.5rem; margin: 0 0 0.25rem; }
.counts { margin: 0 0 1rem; color: #4b5563; }
.controls { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.control { display: flex; flex-direction: column; gap: 0.25rem; margin: 0; }
.control label { font-size: 0.8rem; font-weight: 600; color: #374151; }
.control input, .control select { font: inherit; padding: 0.35rem 0.5rem; border: 1px solid #d1d5db; border-radius: 6px; background: #ffffff; color: inherit; }
main { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: 1.5rem; align-items: start; }
@media (max-width: 60rem) { main { grid-template-columns: 1fr; } }
h2 { font-size: 1.1rem; margin: 0 0 0.5rem; }
#node-list, #edge-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 0.5rem; }
.node-card { display: block; width: 100%; text-align: left; font: inherit; border: 1px solid #d1d5db; border-radius: 8px; background: #f9fafb; color: inherit; padding: 0.6rem 0.75rem; cursor: pointer; }
.node-card:hover, .node-card:focus-visible { border-color: #2563eb; outline: 2px solid #2563eb; outline-offset: 1px; }
.node-card[hidden] { display: none; }
.node-title { display: block; font-weight: 600; }
.node-id { display: block; font-family: ui-monospace, monospace; font-size: 0.8rem; color: #6b7280; }
.node-meta { display: block; font-size: 0.8rem; color: #4b5563; margin-top: 0.25rem; }
.node-prov { display: block; font-size: 0.75rem; color: #6b7280; font-family: ui-monospace, monospace; word-break: break-all; }
.edge-row { font-size: 0.85rem; border-bottom: 1px solid #e5e7eb; padding: 0.3rem 0; }
.edge-rel { font-weight: 600; color: #2563eb; margin-right: 0.5rem; }
.edge-path { font-family: ui-monospace, monospace; }
.edge-weight { color: #6b7280; margin-left: 0.5rem; }
#detail { border: 1px solid #d1d5db; border-radius: 8px; padding: 0.75rem; background: #f9fafb; position: sticky; top: 1rem; }
.detail-hint { color: #6b7280; font-size: 0.85rem; margin: 0; }
.detail-fields { margin: 0; }
.detail-fields dt { font-weight: 600; font-size: 0.8rem; margin-top: 0.5rem; }
.detail-fields dd { margin: 0; font-family: ui-monospace, monospace; font-size: 0.8rem; word-break: break-all; }
"""

# The page's behaviour: text + layer filters over the node cards and the
# detail panel, all fed from the embedded JSON block. No network call, no
# inline handler attribute, values rendered through textContent only.
_SCRIPT = """\
(function () {
  "use strict";
  var dataEl = document.getElementById("graph-data");
  if (!dataEl) { return; }
  var data = JSON.parse(dataEl.textContent);
  var nodes = data.nodes || [];
  var cards = Array.prototype.slice.call(document.querySelectorAll(".node-card"));
  var textInput = document.getElementById("filter-text");
  var layerSelect = document.getElementById("filter-layer");
  var detailBody = document.getElementById("detail-body");
  function nodeById(id) {
    for (var i = 0; i < nodes.length; i++) {
      if (nodes[i].id === id) { return nodes[i]; }
    }
    return null;
  }
  function haystack(node) {
    var parts = [node.id, node.title, node.content];
    var text = "";
    for (var i = 0; i < parts.length; i++) {
      if (parts[i] !== undefined && parts[i] !== null) { text += " " + String(parts[i]); }
    }
    return text.toLowerCase();
  }
  function applyFilters() {
    var query = textInput.value.trim().toLowerCase();
    var layer = layerSelect.value;
    cards.forEach(function (card) {
      var node = nodeById(card.getAttribute("data-node-id"));
      var visible = Boolean(node);
      if (node) {
        if (layer && node.layer !== layer) { visible = false; }
        if (query && haystack(node).indexOf(query) === -1) { visible = false; }
      }
      card.hidden = !visible;
    });
  }
  function renderDetail(node) {
    if (!detailBody) { return; }
    while (detailBody.firstChild) { detailBody.removeChild(detailBody.firstChild); }
    var list = document.createElement("dl");
    list.className = "detail-fields";
    for (var key in node) {
      if (!Object.prototype.hasOwnProperty.call(node, key)) { continue; }
      var dt = document.createElement("dt");
      dt.textContent = key;
      var dd = document.createElement("dd");
      var value = node[key];
      if (value !== null && typeof value === "object") {
        dd.textContent = JSON.stringify(value);
      } else {
        dd.textContent = String(value);
      }
      list.appendChild(dt);
      list.appendChild(dd);
    }
    detailBody.appendChild(list);
  }
  cards.forEach(function (card) {
    card.addEventListener("click", function () {
      renderDetail(nodeById(card.getAttribute("data-node-id")) || {});
    });
  });
  textInput.addEventListener("input", applyFilters);
  layerSelect.addEventListener("change", applyFilters);
})();\
"""


# --- validation ----------------------------------------------------------------


def _validate_graph(graph: Any):
    """The shipped document shape, or a loud ``ValueError``.

    Returns ``(nodes, edges, schema)``; ``schema`` is ``None`` when absent
    (the crate reader defaults the optional key).
    """
    if not isinstance(graph, Mapping):
        raise ValueError(f"graph must be a mapping, got {type(graph).__name__}")
    schema = graph.get("schema")
    if schema is not None and schema not in ACCEPTED_SCHEMA_IDS:
        raise ValueError(
            f"unsupported schema {schema!r}: expected {SCHEMA_ID!r} or the "
            f"legacy {LEGACY_SCHEMA_ID!r}"
        )
    for name in ("nodes", "edges"):
        if not isinstance(graph.get(name), list):
            raise ValueError(f"graph '{name}' must be a list")
    for name in ("nodes", "edges"):
        for entry in graph[name]:
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"graph '{name}' entries must be mappings, got "
                    f"{type(entry).__name__}"
                )
    return list(graph["nodes"]), list(graph["edges"]), schema


# --- escaping and redaction ------------------------------------------------------


def _escape(value: Any) -> str:
    """One interpolated value as HTML text: ``& < > " '`` all escaped."""
    text = value if isinstance(value, str) else str(value)
    for char, entity in _ESCAPES:
        text = text.replace(char, entity)
    return text


def _sanitize_record(record: Mapping) -> dict:
    """A copy of one node/edge record with credential-like values redacted.

    Only top-level keys are inspected (the exporter's pass-through keys are
    top-level); a matching key keeps its name and renders ``[redacted]``.
    """
    clean: dict = {}
    for key, value in record.items():
        name = str(key).lower()  # the hint match is case-insensitive
        if any(hint in name for hint in _CREDENTIAL_KEY_HINTS):
            clean[key] = _REDACTED
        else:
            clean[key] = value
    return clean


def _embedded_json(nodes: list, edges: list, schema: Optional[str]) -> str:
    """The JSON block payload: stable text with ``<`` escaped as ``\\u003c``.

    ``sort_keys`` + fixed separators keep the bytes deterministic, and the
    ``<`` escape makes ``</script>`` and ``<!--`` unbreakable inside the
    block.
    """
    payload = {"schema": schema, "nodes": nodes, "edges": edges}
    blob = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return blob.replace("<", "\\u003c")


# --- rendering -------------------------------------------------------------------


def _counts_text(nodes: list, edges: list) -> str:
    node_count = len(nodes)
    edge_count = len(edges)
    node_word = "node" if node_count == 1 else "nodes"
    edge_word = "edge" if edge_count == 1 else "edges"
    return f"{node_count} {node_word} · {edge_count} {edge_word}"


def _layer_options(nodes: list) -> list:
    """The layers present, in the crate's LAYERS order, extras sorted last."""
    seen = set()
    for node in nodes:
        layer = node.get("layer")
        if layer is not None:
            seen.add(layer)
    ordered = [layer for layer in LAYERS if layer in seen]
    ordered += sorted(seen - set(LAYERS))
    return ordered


def _node_card(node: Mapping) -> str:
    """One node card: a keyboard-reachable button with the required fields."""
    node_id = _escape(node.get("id", ""))
    layer = node.get("layer")
    layer_attr = _escape(layer) if layer is not None else ""
    parts = [
        f'<button type="button" class="node-card" data-node-id="{node_id}" '
        f'data-layer="{layer_attr}">',
        f'<span class="node-title">{_escape(node.get("title", ""))}</span>',
        f'<span class="node-id">{node_id}</span>',
    ]
    meta = []
    if layer is not None:
        meta.append(f'<span class="node-layer">{_escape(layer)}</span>')
    kind = node.get("kind")
    if kind is not None:
        meta.append(f'<span class="node-kind">{_escape(kind)}</span>')
    state = node.get("state")
    if state is not None:
        meta.append(f'<span class="node-state">{_escape(state)}</span>')
    salience = node.get("salience")
    if salience is not None:
        meta.append(f'<span class="node-salience">salience {_escape(salience)}</span>')
    if meta:
        parts.append(f'<span class="node-meta">{" · ".join(meta)}</span>')
    for key in _PROVENANCE_KEYS:
        value = node.get(key)
        if value is not None:
            parts.append(
                f'<span class="node-prov">{_escape(key)}: {_escape(value)}</span>'
            )
    parts.append("</button>")
    return "".join(parts)


def _edge_row(edge: Mapping) -> str:
    """One edge row: ``from`` → ``to`` with the relation (``rel``/``kind``)."""
    rel = edge.get("rel")
    if rel is None:
        rel = edge.get("kind")  # the crate's alias for legacy documents
    parts = ['<li class="edge-row">']
    if rel is not None:
        parts.append(f'<span class="edge-rel">{_escape(rel)}</span>')
    parts.append(
        f'<span class="edge-path">{_escape(edge.get("from", ""))} '
        f'→ {_escape(edge.get("to", ""))}</span>'
    )
    weight = edge.get("weight")
    if weight is not None:
        parts.append(f'<span class="edge-weight">weight {_escape(weight)}</span>')
    parts.append("</li>")
    return "".join(parts)


def render_html(graph: Mapping[str, Any], *, title: Optional[str] = None) -> str:
    """Render one exported ``rhizoma-view`` graph as a self-contained HTML page.

    Deterministic: the same *graph* always gives byte-identical text, with no
    render-time timestamp. Raises ``ValueError`` with the documented exact
    messages on a non-mapping graph, an unsupported schema, missing or
    non-list ``nodes``/``edges``, or non-mapping entries (module docstring).
    """
    nodes, edges, schema = _validate_graph(graph)
    clean_nodes = [_sanitize_record(node) for node in nodes]
    clean_edges = [_sanitize_record(edge) for edge in edges]
    heading = _escape(title) if title else _escape(DEFAULT_TITLE)

    layer_options = "".join(
        f'<option value="{_escape(layer)}">{_escape(layer)}</option>'
        for layer in _layer_options(nodes)
    )
    cards = "".join(f"<li>{_node_card(node)}</li>" for node in clean_nodes)
    rows = "".join(_edge_row(edge) for edge in clean_edges)
    blob = _embedded_json(clean_nodes, clean_edges, schema)

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{heading}</title>\n"
        "<style>\n"
        f"{_CSS}"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<header>\n"
        f"<h1>{heading}</h1>\n"
        f'<p id="counts" class="counts">{_escape(_counts_text(nodes, edges))}</p>\n'
        "</header>\n"
        '<div class="controls">\n'
        '<p class="control"><label for="filter-text">Filter by text</label>'
        '<input id="filter-text" type="search" placeholder="id, title or content"></p>\n'
        '<p class="control"><label for="filter-layer">Layer</label>'
        f'<select id="filter-layer"><option value="">All layers</option>'
        f"{layer_options}</select></p>\n"
        "</div>\n"
        "<main>\n"
        '<section aria-label="Memory nodes">\n'
        "<h2>Nodes</h2>\n"
        f'<ul id="node-list">\n{cards}</ul>\n'
        "</section>\n"
        '<section aria-label="Memory edges">\n'
        "<h2>Edges</h2>\n"
        f'<ul id="edge-list">\n{rows}</ul>\n'
        "</section>\n"
        "</main>\n"
        '<aside id="detail" aria-label="Node detail">\n'
        "<h2>Node detail</h2>\n"
        '<div id="detail-body">'
        '<p class="detail-hint">Select a node to inspect its fields.</p>'
        "</div>\n"
        "</aside>\n"
        f'<script type="application/json" id="graph-data">{blob}</script>\n'
        "<script>\n"
        f"{_SCRIPT}\n"
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )


def write_html(
    path: Any,
    nodes: Iterable[Any],
    relations: Iterable[Any] = (),
    *,
    now: Optional[Any] = None,
    title: Optional[str] = None,
) -> Path:
    """Validate the records, render, then write the HTML atomically.

    Mirrors ``memory_view_export.write_graph``: ``export_graph`` validates
    first (a rejected export leaves no file and no temp file behind), the
    render is deterministic, and the write goes through a ``.tmp`` sibling
    and an atomic replace. Returns the target path.
    """
    graph = export_graph(nodes, relations, now=now)
    text = render_html(graph, title=title)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target)
    return target