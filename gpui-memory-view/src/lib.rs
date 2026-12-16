//! # jai-memory-view
//!
//! Embeddable GPUI memory-graph visualization for JAI Context Retrieval:
//! every memory as a node, every bitemporal relation as an edge, drawn
//! with native canvas painting — no webview, no HTML, no external assets.
//!
//! The crate is the implementation block of `odd/tasks/gpui-memory-view.md`
//! (T42), built from the design contract in `design/memory-view/`
//! (`GPUI-NOTES.md` + three artboards).
//!
//! ## Embedding API
//!
//! The view is a plain GPUI entity: the host owns the window and the
//! surrounding chrome; the module owns header strip, canvas, legend and
//! status bar. No global state, no host CSS — every colour is a theme
//! token. The host creates the entity with
//! `cx.new(|cx| MemoryView::new(model, cx))` and renders it in any sized
//! container (panel, tab, docked pane). See the [`view`] module docs for
//! the embedding snippet (available with the `ui` feature) and
//! `src/bin/memory-view-demo.rs` for a standalone host:
//! `cargo run --bin memory-view-demo [path/to/graph.json]` (falls back to
//! the seeded fixture in `fixtures/sample-graph.json`).
//!
//! ## JSON schema (`jai-memory-view/1`)
//!
//! Top-level object with `nodes` and `edges` arrays (see [`model`] for the
//! exact contract, required fields and validation rules). The seeded
//! fixture reproduces the design corpus: 16 nodes
//! (L0 1 · L1 2 · L2 7 · L3 2 · L4 2 · L5 2; semantic 7, episodic 3,
//! procedural 4, relational 2; 1 superseded, 1 flagged) and 15 edges
//! (1 closed with `temporal_change`, 1 conflict).
//!
//! ## Module map
//!
//! | Module | Role | Needs a window |
//! | --- | --- | --- |
//! | [`model`] | graph data contract: parse, validate, order, filter, selection/hover | no |
//! | [`layout`] | deterministic layouts (columns 01, radial 02), fit, radii, edge controls | no |
//! | [`theme`] | `0xRRGGBB` tokens + kind/layer/state/edge mappings | no |
//! | [`view`] | the embeddable `MemoryView` GPUI entity (`ui` feature) | yes |
//!
//! ## Stated limits (T42)
//!
//! - Layouts 01 and 02 ship; the swimlane×time layout (03) is a T43
//!   addition. Layouts are computed per paint at demo scale; caching per
//!   `(dataset, layout, viewport)` is a T43 optimization.
//! - Canvas text (node id labels, edge labels, tooltips) is T43: GPUI text
//!   shaping on canvas needs the window's text system; T42 paints glyphs
//!   (`×`, flagged triangle) as paths only.
//! - Interactions shipped: click-select, drag-pan, wheel-zoom about the
//!   cursor (0.6×–2.4×). Filter rail, search, inspector, timeline, keyboard
//!   focus and the loading/no-match/empty states are T43.
//! - No network at runtime; the crate reads JSON from disk only.
//! - The Python packaging surface (`pyproject.toml`, `tests/`) is untouched
//!   by this crate; the exporter that produces this schema is T44
//!   (`src/memory_view_export.py`).

pub mod layout;
pub mod model;
pub mod theme;

#[cfg(feature = "ui")]
pub mod view;

pub use layout::{Band, LayoutMode, Point, Transform, Viewport, compute_layout, layout_design};
pub use model::{
    Edge, Filter, Interaction, Kind, Layer, MemoryGraphModel, ModelError, Node, Scope, State,
    StatusCounts,
};
pub use theme::{NodePaint, Palette};

#[cfg(feature = "ui")]
pub use view::{Camera, MemoryView};