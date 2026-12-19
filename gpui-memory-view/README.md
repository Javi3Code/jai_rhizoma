# rhizoma-view

Rhizoma — the root network that remembers. Embeddable GPUI memory-graph
visualization for Rhizoma: every memory as a node, every bitemporal
relation as an edge, drawn with native canvas painting — **no webview, no
HTML renderer, no external assets, no network at runtime**.

The crate is the implementation block of `odd/tasks/gpui-memory-view.md`
(T42/T43), built from the design contract in `design/memory-view/`
(`GPUI-NOTES.md` + the three artboards). It is a standalone package: it
never adopts a parent workspace, and the Python packaging surface of the
repository is untouched by it.

## Embedding

The view is a plain GPUI entity. The host owns the window and the outer
chrome; the module owns header strip, filter rail, canvas, inspector,
timeline strip and status bar. No host CSS, no global state — every colour
is a theme token.

```rust
use gpui_kit::*;
use rhizoma_view::{MemoryGraphModel, MemoryView, LayoutMode, Palette};

fn mount(cx: &mut App, model: MemoryGraphModel) {
    // Any sized container works — panel, tab, docked pane. The layout is
    // recomputed from the canvas bounds on every resize, so the view fits
    // containers of arbitrary size.
    let view = cx.new(|cx| {
        MemoryView::new(model, cx)
            .with_layout_mode(LayoutMode::LayerColumns) // 01 | 02 | 03
            .with_palette(Palette::observatory())       // observatory | cortex | graphite
    });
    div().size_full().child(view);
}
```

Public API (all read-only w.r.t. the corpus — "the view never writes"):

| Item | Role |
| --- | --- |
| `MemoryView::new(model, cx)` | build the entity from a validated model |
| `with_palette` / `with_layout_mode` / `with_compact` / `with_state` | builders (each resets the camera to the fitted default) |
| `session()` / `session_mut()` | the pure [`ViewSession`]: filters, selection, display state, layout mode |
| `select(id)` / `selected_id()` | selection independent of focus and hover |
| `set_layout_mode(mode)` / `set_palette(palette)` | switchers; reset the camera |
| `set_state_override(Some/None)` | force/release a display state (loading) |
| `replace_model(model)` | host refresh; clears a selection whose node vanished; resets the camera |
| `toggle_compact()` / `is_compact()` | collapse the left rail |
| `model()` | the validated corpus |

The pure modules (`model`, `layout`, `theme`, `state`) build and test
**without** the `ui` feature (`cargo test --no-default-features`).

## Demo binary

```text
cargo run --bin memory-view-demo -- [--fixture <path>] [--layout <columns|radial|swimlanes>]
                                    [--theme <observatory|cortex|graphite>]
                                    [--state <populated|loading|nomatch|empty>] [--compact]
                                    [legacy positional path]
```

With no arguments the built-in seeded fixture loads
(`fixtures/sample-graph.json`: 16 nodes, 15 edges — the design corpus).
The demo never launches from tests; verify the window live in a GUI
session.

## JSON schema (`rhizoma-view/1`)

Top-level object with `nodes` and `edges` arrays. An optional top-level
`schema` key must carry `rhizoma-view/1` (canonical) or the legacy
`jai-memory-view/1` — views exported before the Rhizoma rebrand keep
loading through the legacy id; any other id is rejected. Other unknown
top-level keys are ignored; closed vocabularies are enforced by serde; a
bad graph fails with a reason as data, never a panic.

```jsonc
{
  "schema": "rhizoma-view/1",
  "nodes": [
    {
      "id": "mem_0101",                      // required, unique, non-empty
      "kind": "semantic",                    // required: semantic|episodic|procedural|relational
      "layer": "L0",                         // required: L0..L5
      "state": "current",                    // required: current|superseded|flagged
      "title": "…",                          // required
      "content": "…",                        // required
      "salience": 0.55,                      // required, 0..1
      "valence": 0.2,                        // required, -1..1
      "confidence": 0.9,                     // required, 0..1
      "trust": 0.8,                          // optional, 0..1
      "scope": { "project": "…", "agent": "…", "user": "…", "visibility": "…" },
      "valid_from": "2026-09-14",            // required
      "invalid_at": null,                    // optional: null/absent = open ("vigente")
      "created": "2026-09-14T10:02:00Z",     // required (layout 03 + timeline input)
      "source_path": "…", "hash": "…", "ingested_at": "…", "recorded_via": "…",
      "history": [], "tags": ["sesión"]
    }
  ],
  "edges": [
    {
      "id": "e01",                           // required, unique
      "from": "mem_0101",                    // required, must exist, no self-loops
      "to": "mem_0102",                      // required, must exist
      "rel": "relates_to",                   // required (`kind` accepted as alias)
      "weight": 0.6,                         // required, 0..1
      "valid_from": "2026-09-14",            // required
      "invalid_at": null,                    // optional: set = closed (dashed, muted)
      "verdict": "temporal_change"           // optional: counted as a conflict
    }
  ]
}
```

Ordering is deterministic: nodes by `(layer, kind order, salience desc,
id asc)`, edges by `(from, to, rel, id)` — two parses of the same document
in any input order produce identical positions and counts.

## Layouts (GPUI-NOTES §4, deterministic, no RNG)

| Mode | Artboard | Encoding |
| --- | --- | --- |
| `LayerColumns` | 01 observatorio | X = layer L0→L5, Y = salience desc (id asc tie-break) |
| `RadialRings` | 02 corteza | radius = layer ring, angle = kind order then id |
| `SwimlaneTime` | 03 instrumento | row = kind, X = record date (`created`, anchored 2026-09-01, clamped 0–110 days), vertical slot `i mod 3` |

## Interactions (GPUI-NOTES §5–§6)

Click-select (hit radius `r + 12`), drag-pan, wheel-zoom about the cursor
(0.6×–2.4×), hover halo + tooltip, filter rail (layers L0–L5, kinds,
states, salience minimum, live visible counters), case-insensitive search
over `id`/`title`/`content`/`tags` with Enter-to-focus (one match → select
and centre; several → highest salience), inspector with metric bars,
provenance, validity window and incident-edge buttons (clicking one selects
the other endpoint), timeline strip (12 month cells, heat counts, closed
months marked `×`), layout/theme switchers, compact rail toggle, arrow-key
selection cycling on the focused canvas, and the populated / loading /
no-match / empty states. The no-match state never erases the user's
criteria; the clear buttons are the explicit reset.

Search box: click it to focus, then type (backspace, Enter, Escape).
Canvas: click it, then arrow keys cycle the selection through the visible
nodes. Controls are lightweight custom widgets — gpui-pre 0.3 has no button
element and the crate stays on the pinned `gpui-kit =0.9.0` stack without
the `component` feature.

## Stated limits

- Canvas text uses `window.text_system().shape_line` + `ShapedLine::paint`
  with the **system font** throughout; the design's 9 px mono node labels
  are a deviation (no bundled fonts, S3). Shaped lines are not cached
  across frames beyond the window text system's own per-frame cache.
- Layouts are computed per paint at demo scale; caching per
  `(dataset, layout, viewport)` is a later optimization.
- Keyboard: click-to-focus search + arrow-key cycling ship; the full Tab
  order of GPUI-NOTES §5 (roving tabindex over nodes) does not.
- Edge labels paint for edges incident to the selection only.
- The timeline window starts at the earliest `created` month of the corpus;
  records whose `created` prefix does not parse as `YYYY-MM` contribute to
  no cell.
- No network at runtime; the crate reads JSON from disk only.
- The Python exporter that produces this schema is T44
  (`src/memory_view_export.py`, separate task).

## Verification

```text
cargo check --offline
cargo test --offline                      # pure modules + ui feature
cargo test --offline --no-default-features # pure modules only
cargo build --offline                     # demo binary
```