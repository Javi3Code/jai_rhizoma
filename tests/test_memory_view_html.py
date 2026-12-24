"""The static self-contained HTML memory view (feature product-evolution, E4).

Spec: ``odd/tasks/product-evolution.md`` E4 (S4 "a read-only, self-contained
static HTML view produced from the shipped export", S11, S7). The module
``src/rhizoma/memory/memory_view_html.py`` renders the same document ``memory_view_export``
produces (``rhizoma-view/1``, legacy ``jai-memory-view/1`` accepted) into ONE
self-contained HTML file: inline CSS and JS only, no external request, no
inline credential, deterministic for identical input, showing nodes with
layer/kind/salience/provenance, edges, a text filter and a layer filter; the
``rhiz export-view`` JSON path is unchanged when ``--html`` is not passed.

Rules pinned here, through the public interface only:

* the exact ``ValueError`` messages for a non-mapping graph, an unsupported
  schema, a missing/non-list ``nodes``/``edges`` and non-mapping entries;
* the legacy schema (and an absent/null schema, mirroring the crate reader)
  are accepted;
* determinism: two renders of the same graph are byte-identical, and the
  module imports no clock (no render-time timestamp can exist);
* self-containment: no ``src``/``href`` external origin, no ``http(s)://`` or
  protocol-relative URL anywhere in the rendered document, no network call in
  the script;
* escaping: hostile labels (``<img onerror=...>``, ``</script><script>``,
  ``<!--``, quotes) are escaped in the markup and in the embedded JSON block
  (``<`` as ``\u003c``), so no raw breakout sequence survives;
* content: node cards (id, title, layer, kind, salience, provenance), edge
  rows (``from → to`` with rel), total counts, a labeled text filter and a
  layer select built from the layers present, and the detail panel;
* credential-like top-level keys are redacted, never rendered;
* ``write_html`` validates before writing (via ``export_graph``), writes
  atomically (only the target, no temp file behind) and returns the target;
* the CLI ``--html`` flag writes the file and leaves the stdout report
  byte-identical to the run without it; without the flag nothing extra is
  written; ``--help`` lists the option.

Every test runs through the public API (``render_html`` / ``write_html`` /
``rhizoma_cli.main``) or the shipped fixture; no internal storage is read.
"""

import ast
import contextlib
import io
import json
import os
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import rhizoma.memory.memory_view_html as memory_view_html  # noqa: E402
import rhizoma_cli  # noqa: E402
from memory_view_export import SCHEMA_ID, export_graph  # noqa: E402
from memory_view_html import (  # noqa: E402
    LEGACY_SCHEMA_ID,
    render_html,
    write_html,
)

FIXTURE = REPO / "gpui-memory-view" / "fixtures" / "sample-graph.json"

_JSON_MARKER = '<script type="application/json" id="graph-data">'


@pytest.fixture(scope="module")
def fixture_doc():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fixture_graph(fixture_doc):
    """The shipped exported graph: exactly what export_graph produces."""
    return export_graph(fixture_doc["nodes"], fixture_doc["edges"])


def _node(identifier, **extra):
    node = {"id": identifier, "title": f"t-{identifier}", "content": f"c-{identifier}"}
    node.update(extra)
    return node


def _small_graph():
    nodes = [
        _node("n1", kind="episodic", layer="L1", salience=0.4,
              valid_from="2026-12-01", source_path="~/.engram/x.db#obs/n1",
              hash="sha256:deadbeef", ingested_at="2026-12-01T08:00:00Z",
              recorded_via="mem_save"),
        _node("n2", kind="semantic", layer="L3", salience=0.9,
              valid_from="2026-12-02"),
    ]
    edges = [
        {"id": "rel:n1->n2:mentions", "from": "n1", "to": "n2",
         "rel": "mentions", "weight": 0.7, "valid_from": "2026-12-01"},
    ]
    return export_graph(nodes, edges)


def _run(argv):
    """``rhizoma_cli.main(argv)`` with captured streams, as ``(code, out, err)``."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _json_blob(html):
    """The embedded ``<script type="application/json">`` payload text."""
    start = html.index(_JSON_MARKER) + len(_JSON_MARKER)
    end = html.index("</script>", start)
    return html[start:end]


class _TagCollector(HTMLParser):
    """Minimal well-formedness probe: every start tag must parse."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


# --- validation: the exact documented messages ---------------------------------


def test_non_mapping_graph_raises():
    with pytest.raises(ValueError) as exc:
        render_html(["nodes", "edges"])
    assert str(exc.value) == "graph must be a mapping, got list"


def test_non_mapping_string_graph_raises():
    with pytest.raises(ValueError) as exc:
        render_html("not a graph")
    assert str(exc.value) == "graph must be a mapping, got str"


def test_unsupported_schema_raises_with_the_documented_message():
    with pytest.raises(ValueError) as exc:
        render_html({"schema": "other/1", "nodes": [], "edges": []})
    assert str(exc.value) == (
        "unsupported schema 'other/1': expected 'rhizoma-view/1' or the "
        "legacy 'jai-memory-view/1'"
    )


def test_missing_nodes_list_raises():
    with pytest.raises(ValueError) as exc:
        render_html({"schema": SCHEMA_ID, "edges": []})
    assert str(exc.value) == "graph 'nodes' must be a list"


def test_missing_edges_list_raises():
    with pytest.raises(ValueError) as exc:
        render_html({"schema": SCHEMA_ID, "nodes": []})
    assert str(exc.value) == "graph 'edges' must be a list"


def test_non_list_nodes_raises():
    with pytest.raises(ValueError) as exc:
        render_html({"schema": SCHEMA_ID, "nodes": {"n1": {}}, "edges": []})
    assert str(exc.value) == "graph 'nodes' must be a list"


def test_non_mapping_node_entry_raises():
    with pytest.raises(ValueError) as exc:
        render_html({"schema": SCHEMA_ID, "nodes": ["n1"], "edges": []})
    assert str(exc.value) == "graph 'nodes' entries must be mappings, got str"


def test_non_mapping_edge_entry_raises():
    with pytest.raises(ValueError) as exc:
        render_html({"schema": SCHEMA_ID, "nodes": [], "edges": [7]})
    assert str(exc.value) == "graph 'edges' entries must be mappings, got int"


# --- schema acceptance -----------------------------------------------------------


def test_legacy_schema_is_accepted(fixture_graph):
    legacy = {"schema": LEGACY_SCHEMA_ID, "nodes": fixture_graph["nodes"],
              "edges": fixture_graph["edges"]}
    html = render_html(legacy)
    assert '<html lang="en">' in html
    assert 'data-node-id="mem_0101"' in html


def test_absent_schema_is_accepted():
    """The crate reader defaults the optional schema key: absent renders."""
    html = render_html({"nodes": [_node("n1")], "edges": []})
    assert 'data-node-id="n1"' in html


def test_null_schema_is_accepted():
    html = render_html({"schema": None, "nodes": [], "edges": []})
    assert "0 nodes · 0 edges" in html


# --- determinism ------------------------------------------------------------------


def test_render_is_byte_identical_for_identical_input(fixture_graph):
    assert render_html(fixture_graph) == render_html(fixture_graph)


def test_write_html_is_stable_across_runs(tmp_path, fixture_graph):
    first = tmp_path / "a.html"
    second = tmp_path / "b.html"
    assert write_html(first, fixture_graph["nodes"], fixture_graph["edges"]) == first
    assert write_html(second, fixture_graph["nodes"], fixture_graph["edges"]) == second
    assert first.read_bytes() == second.read_bytes()
    # Rewriting the same target reproduces the same bytes.
    before = first.read_bytes()
    write_html(first, fixture_graph["nodes"], fixture_graph["edges"])
    assert first.read_bytes() == before


def test_module_has_no_render_time_clock():
    """S11 determinism: the module imports no clock, so no timestamp can be
    invented at render time; the only date text is the graph's own."""
    source = (REPO / "src" / "rhizoma" / "memory" / "memory_view_html.py").read_text(encoding="utf-8")
    assert "datetime" not in source
    assert "time.time" not in source
    assert "time()" not in source


# --- self-containment ---------------------------------------------------------------


def test_document_is_self_contained(fixture_graph):
    html = render_html(fixture_graph)
    assert html.startswith("<!DOCTYPE html>")
    assert '<html lang="en">' in html
    assert '<meta charset="utf-8">' in html
    # Inline CSS and inline JS only.
    assert "<style>" in html and "</style>" in html
    assert "<script>" in html
    lowered = html.lower()
    for external in (
        "<script src=", "<link", "<img", "<iframe", "@import", "url(",
        '="//', "fetch(", "xmlhttprequest", "navigator.sendbeacon",
    ):
        assert external not in lowered, f"external surface {external!r} found"
    # No http/https URL anywhere in the rendered document (the fixture's own
    # data carries none; a resource URL could not be hidden in an attribute).
    assert "http://" not in html
    assert "https://" not in html


def test_document_parses_as_html(fixture_graph):
    collector = _TagCollector()
    collector.feed(render_html(fixture_graph))
    collector.close()
    assert "html" in collector.tags
    assert collector.tags.count("button") == len(fixture_graph["nodes"])


# --- escaping ------------------------------------------------------------------------


def test_hostile_labels_are_escaped_in_the_markup():
    nodes = [
        _node("evil", title="<img src=x onerror=alert(1)>",
              content='</script><script>alert(2)</script><!-- comment -->',
              valid_from="2026-12-01"),
        _node("quotes", title='He said "hi" & \'bye\'', valid_from="2026-12-01"),
    ]
    html = render_html(export_graph(nodes))
    # The title renders in the static markup: raw hostile sequence gone,
    # escaped form present.
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    # The content renders only through the embedded JSON block, where the
    # angle brackets are escaped as \u003c: no raw breakout sequence survives
    # anywhere in the document.
    blob = _json_blob(html)
    # Only "<" needs the escape (a breakout must start with "<"); ">" is
    # harmless inside the block and stays literal.
    assert "\\u003c/script>\\u003cscript>" in blob
    assert "</script><script>" not in html
    assert "<!--" not in html
    assert "&lt;!--" not in html  # the comment lives only in the JSON block
    assert "&quot;hi&quot;" in html
    assert "&#39;bye&#39;" in html
    assert "&amp;" in html
    # Only the two real script closers exist (the JSON block and the JS block).
    assert html.count("</script>") == 2


def test_embedded_json_block_escapes_angle_brackets():
    nodes = [
        _node("evil", title="a </script> b <!-- c --> d",
              content="<img onerror=alert(1)>", valid_from="2026-12-01"),
    ]
    html = render_html(export_graph(nodes))
    blob = _json_blob(html)
    assert "<" not in blob
    assert "\\u003c" in blob
    # The escaped JSON still round-trips to the original strings.
    payload = json.loads(blob)
    assert payload["nodes"][0]["title"] == "a </script> b <!-- c --> d"
    assert payload["nodes"][0]["content"] == "<img onerror=alert(1)>"


def test_embedded_json_block_round_trips_the_graph(fixture_graph):
    html = render_html(fixture_graph)
    payload = json.loads(_json_blob(html))
    assert payload == {
        "schema": SCHEMA_ID,
        "nodes": fixture_graph["nodes"],
        "edges": fixture_graph["edges"],
    }


def test_no_inline_event_attributes(fixture_graph):
    html = render_html(fixture_graph).lower()
    for handler in ("onclick=", "onchange=", "onload=", "oninput=", "onfocus="):
        assert handler not in html, f"inline handler {handler!r} found"
    # Events are attached from the script block instead.
    assert "addeventlistener" in html


# --- content: nodes, edges, counts, filters, detail ---------------------------------


def test_node_cards_show_the_required_fields(fixture_graph):
    html = render_html(fixture_graph)
    assert html.count('class="node-card"') == len(fixture_graph["nodes"])
    for node in fixture_graph["nodes"]:
        assert f'data-node-id="{node["id"]}"' in html
        assert node["title"] in html
        assert f'<span class="node-layer">{node["layer"]}</span>' in html
        assert f'<span class="node-kind">{node["kind"]}</span>' in html
        assert f'salience {node["salience"]}' in html


def test_node_cards_show_the_export_provenance_keys():
    """The shipped export carries source_path, hash, ingested_at and
    recorded_via (memory_view_export / model.rs Node provenance fields);
    the cards render them when present."""
    html = render_html(_small_graph())
    assert "source_path: ~/.engram/x.db#obs/n1" in html
    assert "hash: sha256:deadbeef" in html
    assert "ingested_at: 2026-12-01T08:00:00Z" in html
    assert "recorded_via: mem_save" in html


def test_edge_rows_show_from_to_with_the_relation():
    html = render_html(_small_graph())
    assert 'class="edge-row"' in html
    assert "n1 → n2" in html
    assert '<span class="edge-rel">mentions</span>' in html
    assert "weight 0.7" in html


def test_edge_rows_cover_every_exported_edge(fixture_graph):
    html = render_html(fixture_graph)
    assert html.count('class="edge-row"') == len(fixture_graph["edges"])
    for edge in fixture_graph["edges"]:
        assert f'{edge["from"]} → {edge["to"]}' in html
        assert edge["rel"] in html


def test_total_counts_are_rendered(fixture_graph):
    html = render_html(fixture_graph)
    assert "16 nodes · 15 edges" in html
    assert '<p id="counts" class="counts">' in html


def test_empty_graph_renders_zero_counts(tmp_path):
    html = render_html(export_graph([]))
    assert "0 nodes · 0 edges" in html


def test_text_filter_control_is_labeled_and_present(fixture_graph):
    html = render_html(fixture_graph)
    assert '<label for="filter-text">' in html
    assert '<input id="filter-text" type="search"' in html


def test_layer_filter_options_are_built_from_the_layers_present():
    nodes = [
        _node("a", layer="L3", valid_from="2026-12-01"),
        _node("b", layer="L1", valid_from="2026-12-01"),
        _node("c", layer="L3", valid_from="2026-12-01"),
    ]
    html = render_html(export_graph(nodes))
    assert '<label for="filter-layer">' in html
    assert '<select id="filter-layer">' in html
    assert '<option value="">All layers</option>' in html
    # LAYERS order (L0..L5), duplicates collapsed, only the layers present.
    assert '<option value="L1">L1</option>' in html
    assert '<option value="L3">L3</option>' in html
    assert html.count('<option value="L') == 2


def test_layer_options_cover_the_fixture_layers(fixture_graph):
    html = render_html(fixture_graph)
    assert html.count('<option value="L') == 6  # L0..L5, all present


def test_detail_panel_is_present(fixture_graph):
    html = render_html(fixture_graph)
    assert '<aside id="detail" aria-label="Node detail">' in html
    assert "Select a node to inspect its fields." in html


def test_node_cards_are_keyboard_reachable_buttons(fixture_graph):
    html = render_html(fixture_graph)
    # Every card is a <button type="button">: focusable and activatable with
    # the keyboard without any inline handler.
    assert html.count('<button type="button" class="node-card"') == len(
        fixture_graph["nodes"]
    )


def test_custom_title_is_escaped_and_rendered():
    html = render_html(export_graph([_node("n1", valid_from="2026-12-01")]),
                       title='View <b>"best"</b>')
    assert "<title>View &lt;b&gt;&quot;best&quot;&lt;/b&gt;</title>" in html
    assert "<h1>View &lt;b&gt;&quot;best&quot;&lt;/b&gt;</h1>" in html
    # The default title is deterministic when none is passed.
    default = render_html(export_graph([_node("n1", valid_from="2026-12-01")]))
    assert "<title>Rhizoma memory view</title>" in default


# --- write_html: atomicity, validation-first, now fallback ---------------------------


def test_write_html_leaves_only_the_target(tmp_path):
    target = tmp_path / "nested" / "view.html"
    assert write_html(target, _small_graph()["nodes"], _small_graph()["edges"]) == target
    assert target.is_file()
    assert not list(tmp_path.rglob("*.tmp"))
    assert sorted(p.name for p in (tmp_path / "nested").iterdir()) == ["view.html"]


def test_write_html_validates_before_writing_and_leaves_nothing(tmp_path):
    target = tmp_path / "view.html"
    with pytest.raises(ValueError) as exc:
        write_html(target, [_node("n1"), _node("n1")])
    assert str(exc.value) == "duplicate node id n1"
    assert not target.exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_write_html_missing_title_uses_the_exporters_message(tmp_path):
    target = tmp_path / "view.html"
    with pytest.raises(ValueError) as exc:
        write_html(target, [{"id": "n1", "content": "c"}])
    assert str(exc.value) == "node n1: title is required"
    assert not target.exists()


def test_write_html_now_fallback_feeds_the_document(tmp_path):
    """The only date text is derived exactly the way export_graph derives it:
    ``now`` fills the missing valid_from, and the render adds no timestamp."""
    nodes = [_node("n1"), _node("n2")]
    first = tmp_path / "a.html"
    second = tmp_path / "b.html"
    write_html(first, nodes, now="2026-12-19T00:00:00+00:00")
    write_html(second, nodes, now="2026-12-19T00:00:00+00:00")
    assert first.read_bytes() == second.read_bytes()
    text = first.read_text(encoding="utf-8")
    assert "2026-12-19T00:00:00+00:00" in text
    # Without now the exporter refuses to invent an instant, and nothing is
    # written.
    missing = tmp_path / "missing.html"
    with pytest.raises(ValueError) as exc:
        write_html(missing, [_node("n1")])
    assert str(exc.value) == (
        "node n1: valid_from missing; supply it or pass now= to export_graph"
    )
    assert not missing.exists()


# --- the credential rule ----------------------------------------------------------------


def test_credential_like_fields_are_redacted_never_rendered():
    sentinels = {
        "api_key": "SENTINEL-API-KEY",
        "token": "SENTINEL-TOKEN",
        "password": "SENTINEL-PASSWORD",
        "secret": "SENTINEL-SECRET",
    }
    node = _node("leaky", valid_from="2026-12-01", **sentinels)
    html = render_html(export_graph([node]))
    for sentinel in sentinels.values():
        assert sentinel not in html
    assert "[redacted]" in html
    # The embedded JSON block is sanitized too: the page's JS never sees a key.
    payload = json.loads(_json_blob(html))
    assert payload["nodes"][0]["api_key"] == "[redacted]"


def test_credential_redaction_does_not_touch_crate_fields():
    html = render_html(_small_graph())
    assert "recorded_via: mem_save" in html
    assert "sha256:deadbeef" in html


# --- stdlib-only and inert hygiene ------------------------------------------------------


def test_module_imports_only_stdlib_and_the_exporter():
    source = (REPO / "src" / "rhizoma" / "memory" / "memory_view_html.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module)
    allowed = {"json", "pathlib", "typing", "rhizoma.memory.memory_view_export"}
    assert imported <= allowed, f"non-stdlib imports: {sorted(imported - allowed)}"
    assert "os.environ" not in source
    assert "getenv" not in source
    # Nothing on the retrieval path imports the view module.
    for sibling in ("rhizoma/core/rhizoma_core.py",
                    "rhizoma/memory/memory_manager.py",
                    "rhizoma/memory/memory_stack.py",
                    "rhizoma/memory/memory_view_export.py"):
        text = (REPO / "src" / sibling).read_text(encoding="utf-8")
        assert "memory_view_html" not in text


def test_cli_imports_the_view_module_lazily():
    """S7 inertness: the CLI carries no top-level import of the view module;
    it is imported only inside the --html branch of export-view."""
    source = (REPO / "src" / "rhizoma_cli.py").read_text(encoding="utf-8")
    head = source.split("def _cmd_export_view")[0]
    assert "memory_view_html" not in head
    assert "memory_view_html" in source  # the lazy import exists


# --- the CLI: rhiz export-view --html ------------------------------------------------------


def _seed_records(tmp_path):
    records = tmp_path / "records.json"
    records.write_text(
        json.dumps([
            {"id": "n1", "kind": "episodic", "layer": "L1", "title": "First",
             "content": "the first record", "valid_from": "2026-01-01T00:00:00+00:00"},
            {"id": "n2", "kind": "semantic", "layer": "L2", "title": "Second",
             "content": "the second record", "valid_from": "2026-01-02T00:00:00+00:00"},
        ]),
        encoding="utf-8",
    )
    relations = tmp_path / "relations.json"
    relations.write_text(
        json.dumps([
            {"id": "rel:n1->n2:mentions", "from": "n1", "to": "n2",
             "rel": "mentions", "valid_from": "2026-01-01T00:00:00+00:00"},
        ]),
        encoding="utf-8",
    )
    return records, relations


def test_cli_html_flag_writes_the_file_and_keeps_stdout_identical(tmp_path):
    records, relations = _seed_records(tmp_path)
    out = tmp_path / "view.json"
    html_path = tmp_path / "view.html"
    base = ["export-view", "--out", str(out),
            "--from-file", str(records), "--relations-file", str(relations)]
    code1, out1, err1 = _run(base)
    assert code1 == 0 and err1 == ""
    code2, out2, err2 = _run(base + ["--html", str(html_path)])
    assert code2 == 0 and err2 == ""
    # The stdout report is byte-identical with and without the flag.
    assert out1 == out2
    report = json.loads(out2)
    assert set(report) == {"out", "schema", "nodes", "edges"}
    assert html_path.is_file()
    html = html_path.read_text(encoding="utf-8")
    assert "2 nodes · 1 edge" in html
    assert '"schema": "rhizoma-view/1"' in json.dumps(report)
    collector = _TagCollector()
    collector.feed(html)
    collector.close()


def test_cli_without_the_html_flag_writes_no_html(tmp_path):
    records, relations = _seed_records(tmp_path)
    out = tmp_path / "view.json"
    html_path = tmp_path / "view.html"
    code, out_text, err = _run(
        ["export-view", "--out", str(out),
         "--from-file", str(records), "--relations-file", str(relations)]
    )
    assert code == 0 and err == ""
    assert out.is_file()
    assert not html_path.exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_cli_html_flag_with_the_demo_graph(tmp_path):
    html_path = tmp_path / "demo.html"
    code, out_text, err = _run(
        ["export-view", "--out", str(tmp_path / "demo.json"),
         "--demo", "--html", str(html_path)]
    )
    assert code == 0 and err == ""
    html = html_path.read_text(encoding="utf-8")
    assert "2 nodes · 1 edge" in html
    collector = _TagCollector()
    collector.feed(html)
    collector.close()
    assert "html" in collector.tags


def test_cli_export_view_help_lists_the_html_option():
    code, out, err = _run(["export-view", "--help"])
    assert code == 0 and err == ""
    assert "--html" in out
    code, top, err = _run(["--help"])
    assert code == 0 and err == ""
    assert "html" in top.lower()


def test_cli_html_flag_keeps_the_usage_rule(tmp_path):
    code, out, err = _run(
        ["export-view", "--out", str(tmp_path / "view.json"),
         "--html", str(tmp_path / "view.html")]
    )
    assert code == 2
    assert out == ""
    assert "--from-file" in err or "--demo" in err


def test_cli_html_never_renders_a_credential(tmp_path):
    sentinel = "SENTINEL-CREDENTIAL-DO-NOT-RENDER"
    records = tmp_path / "records.json"
    records.write_text(
        json.dumps([
            {"id": "n1", "title": "Leaky", "content": "carries a key",
             "valid_from": "2026-01-01T00:00:00+00:00", "api_key": sentinel},
        ]),
        encoding="utf-8",
    )
    html_path = tmp_path / "view.html"
    code, out, err = _run(
        ["export-view", "--out", str(tmp_path / "view.json"),
         "--from-file", str(records), "--html", str(html_path)]
    )
    assert code == 0 and err == ""
    assert sentinel not in out and sentinel not in err
    html = html_path.read_text(encoding="utf-8")
    assert sentinel not in html
    assert "[redacted]" in html