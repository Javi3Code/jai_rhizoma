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
//! --url http://127.0.0.1:PORT/api/export/view | --ledger path/to/ledger.jsonl]`
//! (the `--url` live loader needs the `live` feature; the three sources
//! are pairwise mutually exclusive; with none of them the demo falls
//! back to the seeded fixture in `fixtures/sample-graph.json`).
//! `--ledger` mounts the telemetry view ([`telemetry_view`]) over the
//! `rhizoma-usage-ledger/1` JSONL ledger instead of the memory view.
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
//! | [`cluster`] | no-relations aggregation: kind×layer / day clusters with counts | no |
//! | [`time`] | instant reading (ISO-8601 + epoch milliseconds) and calendar rendering | no |
//! | [`layout`] | deterministic layouts (columns 01, radial 02, swimlane×time 03), fit, radii, edge controls | no |
//! | [`theme`] | `0xRRGGBB` tokens + kind/layer/state/edge mappings (observatory, cortex, graphite) | no |
//! | [`state`] | pure interaction session: display states, filters, inspector, timeline | no |
//! | [`telemetry`] | usage-ledger data contract: parse, aggregates, decision-gate verdict | no |
//! | crate root | live loader: [`parse_view_document`] (pure), `fetch_view_document` (`live` feature) | no |
//! | [`view`] | the embeddable `MemoryView` GPUI entity (`ui` feature) | yes |
//! | [`telemetry_view`] | the embeddable `TelemetryView` GPUI entity (`ui` feature) | yes |
//!
//! ## Stated limits (T43)
//!
//! - Layouts 01 (layer columns), 02 (radial rings) and 03 (kind swimlanes
//!   × record date) ship; positions are cached per `(corpus identity,
//!   layout)` and reused while the corpus is unchanged — a cache miss
//!   computes exactly what a fresh layout would.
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
//!   (`fetch_view_document`) for the Studio bridge — plain HTTP with
//!   bounded connect/read timeouts and a capped response body; loopback
//!   is the documented endpoint — while the pure modules
//!   (model, layout, theme, state) stay network-free and build without
//!   `ui` and without `live`.
//! - The exporters that produce this schema are the `export-view` verb of
//!   `rhizoma-cli` and `rhizoma-server::studio::export_view`, served at
//!   `GET /api/export/view`.

pub mod cluster;
pub mod gaia;
pub mod layout;
pub mod model;
pub mod state;
pub mod telemetry;
pub mod text;
pub mod theme;
pub mod time;

#[cfg(feature = "ui")]
pub mod telemetry_view;
#[cfg(feature = "ui")]
pub mod view;

use std::fmt;
#[cfg(feature = "live")]
use std::io::Read;
#[cfg(feature = "live")]
use std::time::Duration;

pub use cluster::{Cluster, DayCluster, cluster_radius, clusters, clusters_by_day};
pub use gaia::{
    GaiaAction, GaiaAudit, GaiaCounters, GaiaLastRun, GaiaQuarantine, GaiaRunGroup, GaiaValue,
    format_action_ts,
};
pub use layout::{
    Band, KindBand, LabelPlacer, LayoutCache, LayoutMode, Point, SwimlaneDomain, Transform,
    Viewport, cluster_design_positions, compute_layout, corpus_identity, days_since_anchor,
    fit_transform, gridline_x, kind_band, layer_band, layout_design, node_radius, ring_radius,
    swimlane_domain, swimlane_gridlines, swimlane_x,
};
pub use model::{
    Edge, Filter, Interaction, Kind, LEGACY_SCHEMA_ID, Layer, MemoryGraphModel, ModelError, Node,
    SCHEMA_ID, Scope, State, StatusCounts, VisibleCounts,
};
pub use state::{
    DisplayState, EdgeDirection, InspectorData, MonthCell, RelatedEdge, Timeline, ViewSession,
};
pub use telemetry::{
    EpochMeta, LEDGER_SCHEMA_ID, RawPayload, RecordKind, RecordOutcome, TelemetryError,
    TelemetryModel, TelemetryRecord, TelemetrySummary, TelemetryVerdict,
};
pub use text::{metric_fill_fraction, strip_markdown};
pub use theme::{NodePaint, Palette};
pub use time::{
    MONTH_NAMES, civil_from_days, day_of_ms, days_between, days_from_civil, format_instant_ms,
    month_label, month_of_ms, parse_instant_ms,
};

#[cfg(feature = "ui")]
pub use telemetry_view::TelemetryView;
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

/// Failure of the demo's source-flag validation: two mutually exclusive
/// sources named together. The demo prints the message and exits 2 —
/// mirroring the Python CLI's mutual-exclusion wording.
#[derive(Debug, Clone)]
pub struct UsageError {
    pub message: String,
}

impl UsageError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for UsageError {}

/// Validate the demo's source flags: `--url` (the live endpoint) and
/// `--fixture` (a local document) are mutually exclusive — naming both is
/// a usage error, never a silent precedence. Feature-independent: pure
/// validation, no I/O.
pub fn validate_source_flags(url: Option<&str>, fixture: Option<&str>) -> Result<(), UsageError> {
    validate_source_flags_with_ledger(url, fixture, None)
}

/// [`validate_source_flags`] with the demo's `--ledger` source (the
/// telemetry view's JSONL ledger): all three sources are pairwise
/// mutually exclusive — naming two is a usage error, never a silent
/// precedence. Feature-independent: pure validation, no I/O.
pub fn validate_source_flags_with_ledger(
    url: Option<&str>,
    fixture: Option<&str>,
    ledger: Option<&str>,
) -> Result<(), UsageError> {
    if url.is_some() && fixture.is_some() {
        return Err(UsageError::new(
            "--url and --fixture are mutually exclusive: name the live endpoint or the fixture file, not both",
        ));
    }
    if ledger.is_some() && fixture.is_some() {
        return Err(UsageError::new(
            "--ledger and --fixture are mutually exclusive: name the usage ledger or the fixture file, not both",
        ));
    }
    if ledger.is_some() && url.is_some() {
        return Err(UsageError::new(
            "--ledger and --url are mutually exclusive: name the usage ledger or the live endpoint, not both",
        ));
    }
    Ok(())
}

/// True when *url* is a plain-HTTP (`http://`) URL whose host is the local
/// machine — `localhost` (case-insensitive), a valid IPv4 literal in
/// `127.0.0.0/8`, or the IPv6 loopback `::1`. The host is parsed strictly:
/// a hostname that merely starts with `127.` (a lookalike such as
/// `127.0.0.1.evil.com`) is not loopback. Any other URL (remote host,
/// another scheme, unparseable authority) is not loopback. The demo warns
/// on non-loopback `http://` URLs: the `live` loader speaks plain HTTP (no
/// TLS), and loopback is the documented endpoint.
pub fn is_loopback_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    // The authority runs to the first path/query/fragment delimiter.
    let authority = rest.find(['/', '?', '#']).map_or(rest, |i| &rest[..i]);
    // Drop userinfo (`user:pass@`), then the port.
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        // Bracketed IPv6 literal: the host is up to `]`.
        rest.split_once(']')
            .map_or(host_port, |(h, _)| h)
            .to_ascii_lowercase()
    } else {
        host_port
            .split_once(':')
            .map_or(host_port, |(h, _)| h)
            .to_ascii_lowercase()
    };
    host == "localhost"
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
        || host
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Bounded connect timeout for the live loader (review R3-001/R4-001): a
/// stalling server fails the fetch instead of hanging the demo forever.
#[cfg(feature = "live")]
pub const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Bounded read timeout for the live loader (review R3-001/R4-001): a
/// server that accepts and then stalls fails the fetch instead of hanging
/// the demo forever.
#[cfg(feature = "live")]
pub const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Cap on the response body (review R1-unbounded-body-read): `--url`
/// accepts any URL, so a hostile server must not be able to exhaust
/// memory. An over-cap body is an honest [`LoadError`], never a partial
/// document.
#[cfg(feature = "live")]
pub const MAX_BODY_BYTES: u64 = 64 * 1024 * 1024;

/// The live loader's agent: bounded connect and read timeouts applied
/// (review R3-001/R4-001). Exposed so the timeout configuration is
/// testable without a flaky live stall on connect.
#[cfg(feature = "live")]
pub fn build_agent() -> ureq::Agent {
    agent_with_timeouts(HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT)
}

#[cfg(feature = "live")]
fn agent_with_timeouts(connect_timeout: Duration, read_timeout: Duration) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .timeout_connect(Some(connect_timeout))
            // A server that accepts and never answers stalls on the
            // response headers; a stalling body stalls per read. Both are
            // bounded by the read timeout.
            .timeout_recv_response(Some(read_timeout))
            .timeout_per_read(Some(read_timeout))
            .build(),
    )
}

/// Fetch a view document over HTTP — the Studio endpoint
/// `GET /api/export/view` — and return its raw body. Blocking; available
/// with the `live` feature only (plain HTTP; https needs ureq's `rustls`
/// feature — loopback is the documented endpoint, and the demo warns on
/// non-loopback hosts). The connect and read timeouts are bounded
/// ([`HTTP_CONNECT_TIMEOUT`]/[`HTTP_READ_TIMEOUT`]) and the body is
/// capped at [`MAX_BODY_BYTES`], so a stalling or hostile server is an
/// honest error, never a hang or an exhausted memory. Transport failures,
/// non-2xx answers, over-cap bodies and validation failures are honest
/// errors naming the reason: the caller renders them, never falls back to
/// the seed fixture.
#[cfg(feature = "live")]
pub fn fetch_view_document(url: &str) -> Result<String, LoadError> {
    fetch_view_document_with_limits(url, HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT, MAX_BODY_BYTES)
}

/// [`fetch_view_document`] with the timeouts and body cap as parameters —
/// the seam the tests use to pin the over-cap and timeout paths over a
/// real listener without a 64 MiB payload or a 30-second wait.
#[cfg(feature = "live")]
pub fn fetch_view_document_with_limits(
    url: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
    max_body_bytes: u64,
) -> Result<String, LoadError> {
    let agent = agent_with_timeouts(connect_timeout, read_timeout);
    let response = agent
        .get(url)
        .call()
        .map_err(|e| LoadError::new(format!("GET {url}: {e}")))?;
    let status = response.status();
    if !status.is_success() {
        return Err(LoadError::new(format!(
            "GET {url}: unexpected status {status}"
        )));
    }
    // Bounded read (review R1-unbounded-body-read): one byte past the cap
    // is enough to know the body is over it; the over-cap answer is an
    // honest error, never a truncated document.
    let mut body = response.into_body();
    let mut reader = body.as_reader().take(max_body_bytes.saturating_add(1));
    let mut text = String::new();
    reader
        .read_to_string(&mut text)
        .map_err(|e| LoadError::new(format!("GET {url}: reading body: {e}")))?;
    if text.len() as u64 > max_body_bytes {
        return Err(LoadError::new(format!(
            "GET {url}: response body exceeds the {max_body_bytes}-byte limit"
        )));
    }
    Ok(text)
}
