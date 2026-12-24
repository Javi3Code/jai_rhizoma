//! # rhizoma-view
//!
//! Rhizoma — the root network that remembers. Embeddable GPUI
//! memory-graph visualization for Rhizoma: every memory as a node,
//! every bitemporal relation as an edge, drawn with native canvas
//! painting — no webview, no HTML, no external assets.
//!
//! The crate is the implementation block of `odd/tasks/gpui-memory-view.md`
//! (T42 scaffold, T43 interactions), built from the design contract in
//! `design/memory-view/` (`GPUI-NOTES.md` + three artboards).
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
//! `cargo run --bin memory-view-demo [--fixture path/to/graph.json |
//! --url http://127.0.0.1:PORT/api/export/view]` (the `--url` live
//! loader needs the `live` feature; with neither flag the demo falls
//! back to the seeded fixture in `fixtures/sample-graph.json`).
//!
//! ## JSON schema (`rhizoma-view/1`)
//!
//! Top-level object with `nodes` and `edges` arrays (see [`model`] for the
//! exact contract, required fields and validation rules). An optional
//! `schema` key must be [`model::SCHEMA_ID`] or the legacy
//! [`model::LEGACY_SCHEMA_ID`] (`jai-memory-view/1`, so an old exported
//! view still loads); any other id is rejected. The seeded fixture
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
//! | [`layout`] | deterministic layouts (columns 01, radial 02, swimlane×time 03), fit, radii, edge controls | no |
//! | [`theme`] | `0xRRGGBB` tokens + kind/layer/state/edge mappings (observatory, cortex, graphite) | no |
//! | [`state`] | pure interaction session: display states, filters, inspector, timeline | no |
//! | crate root | live loader: [`parse_view_document`] (pure), [`fetch_view_document`] (`live` feature) | no |
//! | [`view`] | the embeddable `MemoryView` GPUI entity (`ui` feature) | yes |
//!
//! ## Stated limits (T43)
//!
//! - Layouts 01 (layer columns), 02 (radial rings) and 03 (kind swimlanes
//!   × record date) ship; positions are computed per paint at demo scale —
//!   caching per `(dataset, layout, viewport)` is a later optimization.
//! - Canvas text (node id labels, edge labels, tooltips, selection
//!   callout) is painted with the window text system
//!   (`window.text_system().shape_line` + `ShapedLine::paint`); the
//!   system font is used throughout — the design's 9 px mono node labels
//!   are a documented deviation.
//! - Interactions shipped: click-select, drag-pan, wheel-zoom about the
//!   cursor (0.6×–2.4×), hover halo + tooltip, filter rail (layers, kinds,
//!   states, salience minimum), case-insensitive search, inspector with
//!   incident-edge navigation, timeline strip, layout/theme switchers,
//!   compact rail toggle, click-to-focus search + arrow-key node cycling,
//!   and the populated/loading/no-match/empty states.
//! - No network by default: the crate reads JSON from disk only. The
//!   optional `live` feature adds the blocking HTTP loader
//!   ([`fetch_view_document`]) for the Studio bridge; the pure modules
//!   (model, layout, theme, state) stay network-free and build without
//!   `ui` and without `live`.
//! - The Python packaging surface (`pyproject.toml`, `tests/`) is untouched
//!   by this crate; the exporter that produces this schema is T44
//!   (`src/memory_view_export.py`).

pub mod layout;
pub mod model;
pub mod state;
pub mod theme;

#[cfg(feature = "ui")]
pub mod view;

use std::fmt;

pub use layout::{
    Band, KindBand, LayoutMode, Point, Transform, Viewport, compute_layout, layout_design,
};
pub use model::{
    Edge, Filter, Interaction, Kind, Layer, LEGACY_SCHEMA_ID, MemoryGraphModel, ModelError, Node,
    Scope, SCHEMA_ID, State, StatusCounts, VisibleCounts,
};
pub use state::{
    DisplayState, EdgeDirection, InspectorData, MonthCell, RelatedEdge, Timeline, ViewSession,
};
pub use theme::{NodePaint, Palette};

#[cfg(feature = "ui")]
pub use view::{Camera, MemoryView};

/// Failure of the live view-document loader: the fetch failed, the
/// server answered non-2xx, or the document failed validation. The
/// message is the reason the demo renders — there is no silent fallback
/// to the seed fixture.
#[derive(Debug, Clone)]
pub struct LoadError {
    pub message: String,
}

impl LoadError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "view document load failed: {}", self.message)
    }
}

impl std::error::Error for LoadError {}

impl From<ModelError> for LoadError {
    fn from(e: ModelError) -> Self {
        // Keep the model's full message (its Display carries the
        // "invalid memory graph" prefix) so the demo's reason is complete.
        LoadError::new(e.to_string())
    }
}

/// Parse and validate a view document — the `rhizoma-view/1` contract,
/// legacy `jai-memory-view/1` accepted — into the model the demo and the
/// view consume. Feature-independent: pure validation, no I/O, no
/// network. Validation failures carry the model's existing error
/// messages ([`ModelError`]).
pub fn parse_view_document(json: &str) -> Result<MemoryGraphModel, LoadError> {
    MemoryGraphModel::from_json_str(json).map_err(LoadError::from)
}

/// Fetch a view document over HTTP — the Studio endpoint
/// `GET /api/export/view` — and return its raw body. Blocking; available
/// with the `live` feature only (plain HTTP; https needs ureq's `rustls`
/// feature). Transport failures and non-2xx answers are honest errors
/// naming the reason: the caller renders them, never falls back to the
/// seed fixture.
#[cfg(feature = "live")]
pub fn fetch_view_document(url: &str) -> Result<String, LoadError> {
    let response = ureq::agent()
        .get(url)
        .call()
        .map_err(|e| LoadError::new(format!("GET {url}: {e}")))?;
    let status = response.status();
    if !status.is_success() {
        return Err(LoadError::new(format!(
            "GET {url}: unexpected status {status}"
        )));
    }
    let mut body = response.into_body();
    body.read_to_string()
        .map_err(|e| LoadError::new(format!("GET {url}: reading body: {e}")))
}