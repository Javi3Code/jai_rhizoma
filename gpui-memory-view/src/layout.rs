//! Deterministic layouts from `design/memory-view/GPUI-NOTES.md` §4.
//!
//! Positions are computed once per `(dataset content, layout id, viewport
//! size)`, sorted with explicit tie-breakers and stored in a flat map —
//! never seeded by an RNG, no simulation. Two pure coordinate spaces:
//!
//! - **design space** — the artboard viewBox (01: 860×604, 02: 824×690);
//!   [`layout_design`] works here, so geometry tests read like the notes;
//! - **viewport space** — design space uniformly scaled to fit the host
//!   container and centred ([`compute_layout`], [`fit_transform`]).
//!
//! The two shipped directions:
//!
//! - [`LayoutMode::LayerColumns`] (artboard 01, "observatorio en capas"):
//!   X = layer L0→L5, Y = salience (desc, id asc tie-break).
//! - [`LayoutMode::RadialRings`] (artboard 02, "corteza radial"):
//!   radius = layer, angle = kind order then id.
//! - [`LayoutMode::SwimlaneTime`] (artboard 03, "instrumento embebido"):
//!   row = kind, X = record date (`created`), vertical slot `i mod 3`.

use std::collections::HashMap;
use std::rc::Rc;

use crate::cluster::Cluster;
use crate::model::{Kind, Layer, MemoryGraphModel, Node};
use crate::time::{
    DAY_MS, days_between, days_from_civil, month_label, month_of_ms, parse_instant_ms,
};

/// A point in layout space (design or viewport — the same struct; the
/// transform tells you which space a point lives in).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

/// The host container the layout is fitted into, in CSS pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub width: f32,
    pub height: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum LayoutMode {
    /// 01 — layer columns (dark observatory theme).
    #[default]
    LayerColumns,
    /// 02 — radial rings (light cortex theme).
    RadialRings,
    /// 03 — kind swimlanes × record date (graphite instrument theme).
    SwimlaneTime,
}

/// Artboard 01 viewBox.
pub const COLUMNS_VIEWBOX: (f32, f32) = (860.0, 604.0);
/// Column centres per layer (GPUI-NOTES §4, 01).
pub const COLUMN_X: [f32; 6] = [104.0, 232.0, 360.0, 488.0, 616.0, 744.0];
/// Artboard 02 viewBox.
pub const RADIAL_VIEWBOX: (f32, f32) = (824.0, 690.0);
/// Artboard 02 centre.
pub const RADIAL_CENTER: Point = Point { x: 412.0, y: 352.0 };
/// Ring radius per layer (GPUI-NOTES §4, 02).
pub const RING_RADIUS: [f32; 6] = [58.0, 100.0, 148.0, 196.0, 240.0, 282.0];

/// Artboard 03 viewBox.
pub const SWIMLANE_VIEWBOX: (f32, f32) = (664.0, 758.0);
/// Row centres per kind, in [`Kind::ALL`] order (GPUI-NOTES §4, 03).
pub const SWIMLANE_ROW_Y: [f32; 4] = [140.0, 290.0, 440.0, 590.0];
/// X origin of the time axis (day 0 of the anchor).
pub const SWIMLANE_X_ORIGIN: f32 = 64.0;
/// X span of the time axis (the corpus's real day span maps onto it).
pub const SWIMLANE_X_SPAN: f32 = 556.0;
/// Kind band geometry (03): `y = row − 62`, `x 8`, `648 × 124`, rx 7.
pub const SWIMLANE_BAND_X: f32 = 8.0;
pub const SWIMLANE_BAND_TOP_OFFSET: f32 = 62.0;
pub const SWIMLANE_BAND_W: f32 = 648.0;
pub const SWIMLANE_BAND_H: f32 = 124.0;
pub const SWIMLANE_BAND_RADIUS: f32 = 7.0;
/// Vertical slots per row: slot `i mod 3` sits `(slot − 1) × 34` px from
/// the row centre.
pub const SWIMLANE_SLOTS: i32 = 3;
pub const SWIMLANE_SLOT_OFFSET: f32 = 34.0;

/// One layer band of the columns layout (design space): `x − 58`,
/// `y 34`, `116 × 540`, rx 10.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub layer: Layer,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub radius: f32,
}

/// One kind swimlane band of the swimlane layout (design space): the row
/// centred on `SWIMLANE_ROW_Y[kind]`, band `y = row − 62`, `648 × 124`,
/// rx 7 (GPUI-NOTES §4, 03).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KindBand {
    pub kind: Kind,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub radius: f32,
}

/// Uniform design→viewport fit, centred in the viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Transform {
    pub fn apply(self, p: Point) -> Point {
        Point {
            x: p.x * self.scale + self.offset_x,
            y: p.y * self.scale + self.offset_y,
        }
    }
}

/// The fit transform for a mode and viewport. A degenerate viewport
/// (zero or negative side) yields scale 0 — [`compute_layout`] then
/// returns no positions at all.
pub fn fit_transform(mode: LayoutMode, viewport: Viewport) -> Transform {
    let (w, h) = match mode {
        LayoutMode::LayerColumns => COLUMNS_VIEWBOX,
        LayoutMode::RadialRings => RADIAL_VIEWBOX,
        LayoutMode::SwimlaneTime => SWIMLANE_VIEWBOX,
    };
    if viewport.width <= 0.0 || viewport.height <= 0.0 || w <= 0.0 || h <= 0.0 {
        return Transform {
            scale: 0.0,
            offset_x: 0.0,
            offset_y: 0.0,
        };
    }
    let scale = (viewport.width / w).min(viewport.height / h);
    Transform {
        scale,
        offset_x: (viewport.width - w * scale) / 2.0,
        offset_y: (viewport.height - h * scale) / 2.0,
    }
}

/// Node radius encoding (GPUI-NOTES §3): salience drives the radius;
/// `salience ≥ 0.85` additionally gets the inner ring
/// (see [`crate::theme::high_salience_threshold`]).
pub fn node_radius(mode: LayoutMode, salience: f32) -> f32 {
    match mode {
        LayoutMode::LayerColumns => 8.0 + salience * 11.0,
        LayoutMode::RadialRings => 6.5 + salience * 9.0,
        LayoutMode::SwimlaneTime => 6.5 + salience * 9.5,
    }
}

/// Ring radius for a layer (radial layout only).
pub fn ring_radius(layer: Layer) -> f32 {
    RING_RADIUS[layer.index() as usize]
}

/// The layer band of the columns layout; `None` for the radial layout.
pub fn layer_band(mode: LayoutMode, layer: Layer) -> Option<Band> {
    match mode {
        LayoutMode::LayerColumns => Some(Band {
            layer,
            x: COLUMN_X[layer.index() as usize] - 58.0,
            y: 34.0,
            w: 116.0,
            h: 540.0,
            radius: 10.0,
        }),
        LayoutMode::RadialRings => None,
        LayoutMode::SwimlaneTime => None,
    }
}

/// The kind swimlane band of the swimlane layout; `None` for the other
/// layouts.
pub fn kind_band(mode: LayoutMode, kind: Kind) -> Option<KindBand> {
    match mode {
        LayoutMode::SwimlaneTime => Some(KindBand {
            kind,
            x: SWIMLANE_BAND_X,
            y: SWIMLANE_ROW_Y[kind.order()] - SWIMLANE_BAND_TOP_OFFSET,
            w: SWIMLANE_BAND_W,
            h: SWIMLANE_BAND_H,
            radius: SWIMLANE_BAND_RADIUS,
        }),
        LayoutMode::LayerColumns | LayoutMode::RadialRings => None,
    }
}

/// Days from `anchor` to `date`, both read as instants (ISO-8601 or epoch
/// milliseconds, [`crate::time`]); `None` when either fails to parse.
/// Pure integer civil-day arithmetic — no crates, no RNG (GPUI-NOTES §4).
pub fn days_since_anchor(date: &str, anchor: &str) -> Option<i64> {
    let d = parse_instant_ms(date)?;
    let a = parse_instant_ms(anchor)?;
    Some(days_between(a, d))
}

/// The swimlane time-axis domain (G3): the corpus's real time span. The
/// axis maps `[anchor, anchor + span_days]` onto the design span, so a
/// corpus written over a year spreads across the whole axis instead of
/// clamping into one corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwimlaneDomain {
    /// Epoch milliseconds of the corpus minimum `created`.
    pub anchor_ms: i64,
    /// Civil days from the anchor to the corpus maximum `created`
    /// (`0` for a single-day corpus).
    pub span_days: i64,
}

/// The swimlane domain of a corpus (G3): the minimum and maximum parsed
/// `created` instant. `None` when no node's `created` parses; the layout
/// then spreads the nodes by index instead of piling them at the origin.
pub fn swimlane_domain(model: &MemoryGraphModel) -> Option<SwimlaneDomain> {
    let mut anchor: Option<i64> = None;
    let mut max_ms: Option<i64> = None;
    for n in model.nodes() {
        if let Some(ms) = parse_instant_ms(&n.created) {
            anchor = Some(anchor.map_or(ms, |a: i64| a.min(ms)));
            max_ms = Some(max_ms.map_or(ms, |m: i64| m.max(ms)));
        }
    }
    let anchor_ms = anchor?;
    let span_days = days_between(anchor_ms, max_ms.unwrap_or(anchor_ms));
    Some(SwimlaneDomain {
        anchor_ms,
        span_days,
    })
}

/// X position of a record date on the swimlane time axis relative to the
/// domain (GPUI-NOTES §4, 03, G3): `64 + clamp(days, 0, span) / span ×
/// 556`. An unparseable `created`, or no domain, sits at the axis origin.
pub fn swimlane_x(created: &str, domain: Option<&SwimlaneDomain>) -> f32 {
    let Some(d) = domain else {
        return SWIMLANE_X_ORIGIN;
    };
    if d.span_days <= 0 {
        return SWIMLANE_X_ORIGIN;
    }
    let Some(ms) = parse_instant_ms(created) else {
        return SWIMLANE_X_ORIGIN;
    };
    let days = days_between(d.anchor_ms, ms) as f32;
    SWIMLANE_X_ORIGIN + days.clamp(0.0, d.span_days as f32) / d.span_days as f32 * SWIMLANE_X_SPAN
}

/// Month gridlines of the swimlane time axis (03, G3): the real month
/// starts inside the corpus domain, each labelled with its month and
/// 2-digit year (`ene 26`). Long spans thin the grid (every 3 months
/// past a year, every 12 past two). A degenerate single-day domain
/// labels the origin once. Returns `(x, label)` in design space.
pub fn swimlane_gridlines(domain: Option<&SwimlaneDomain>) -> Vec<(f32, String)> {
    let Some(d) = domain else {
        return Vec::new();
    };
    if d.span_days <= 0 {
        return vec![(SWIMLANE_X_ORIGIN, month_label(d.anchor_ms))];
    }
    let Some((y0, m0)) = month_of_ms(d.anchor_ms) else {
        return Vec::new();
    };
    let end_ms = d.anchor_ms + d.span_days * DAY_MS;
    let Some((y1, m1)) = month_of_ms(end_ms) else {
        return Vec::new();
    };
    let step: i64 = if d.span_days <= 400 {
        1
    } else if d.span_days <= 366 * 2 {
        3
    } else {
        12
    };
    let end_index = y1 as i64 * 12 + m1 as i64 - 1;
    let mut out = Vec::new();
    let (mut cy, mut cm) = (y0 as i64, m0 as i64);
    let mut i = 0_i64;
    loop {
        let index = cy * 12 + cm - 1;
        if index > end_index {
            break;
        }
        if i % step == 0 {
            let month_start_ms = days_from_civil(cy, cm as u32, 1) * DAY_MS;
            let day_offset = days_between(d.anchor_ms, month_start_ms);
            if (0..=d.span_days).contains(&day_offset) {
                let x = gridline_x(day_offset as f32, d.span_days as f32);
                out.push((x, month_label(month_start_ms)));
            }
        }
        i += 1;
        cm += 1;
        if cm > 12 {
            cm = 1;
            cy += 1;
        }
    }
    out
}

/// X position of a day offset on the swimlane time axis, relative to the
/// domain's day span.
pub fn gridline_x(day: f32, span_days: f32) -> f32 {
    SWIMLANE_X_ORIGIN + day / span_days.max(1.0) * SWIMLANE_X_SPAN
}

/// Greedy label-collision handling (G3): node id labels are offered in
/// draw order; a label whose rect overlaps an already-placed one is
/// skipped. Deterministic — the same node order yields the same visible
/// labels, so the cluster no longer reads as an illegible smear.
#[derive(Default)]
pub struct LabelPlacer {
    placed: Vec<(f32, f32, f32, f32)>,
}

impl LabelPlacer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Try to place a label rect (`x0, y0` top-left, `x1, y1` bottom-
    /// right); `true` when placed (no overlap), `false` when skipped.
    pub fn try_place(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
        if self
            .placed
            .iter()
            .any(|&(a0, b0, a1, b1)| x0 < a1 && a0 < x1 && y0 < b1 && b0 < y1)
        {
            return false;
        }
        self.placed.push((x0, y0, x1, y1));
        true
    }

    /// Labels placed so far.
    pub fn len(&self) -> usize {
        self.placed.len()
    }

    /// Whether no label has been placed.
    pub fn is_empty(&self) -> bool {
        self.placed.is_empty()
    }
}

/// Design-space position of one cluster bubble (G4), per layout mode:
/// columns place it on the layer column at its kind slot, radial on the
/// layer ring at its kind angle, swimlanes on the kind row spread by
/// layer. Parallel to the [`clusters`](crate::cluster::clusters) slice.
pub fn cluster_design_positions(mode: LayoutMode, clusters: &[Cluster]) -> Vec<Point> {
    clusters.iter().map(|c| cluster_position(mode, c)).collect()
}

fn cluster_position(mode: LayoutMode, c: &Cluster) -> Point {
    match mode {
        LayoutMode::LayerColumns => {
            let x = COLUMN_X[c.layer.index() as usize];
            let y = 34.0 + 540.0 * (c.kind.order() as f32 + 0.5) / 4.0;
            Point { x, y }
        }
        LayoutMode::RadialRings => {
            let ring = RING_RADIUS[c.layer.index() as usize];
            let angle = (-90.0 + c.kind.order() as f32 * 90.0).to_radians();
            Point {
                x: RADIAL_CENTER.x + ring * angle.cos(),
                y: RADIAL_CENTER.y + ring * angle.sin(),
            }
        }
        LayoutMode::SwimlaneTime => {
            let y = SWIMLANE_ROW_Y[c.kind.order()];
            let x = SWIMLANE_X_ORIGIN + (c.layer.index() as f32 / 5.0) * SWIMLANE_X_SPAN;
            Point { x, y }
        }
    }
}

/// Control point of the quadratic edge curve between two points, per
/// GPUI-NOTES §4:
///
/// - columns: forward (`dx ≥ 14`) lifts the control 16 px above the
///   midpoint, backward drops it 60 px below, same-column pushes it 54 px
///   right;
/// - radial: the control is pulled 36% from the midpoint toward `centre`;
/// - swimlanes: `(mid_x, mid_y − bend)` with
///   `bend = sign(dy) × (22 + |dy| × 0.16)`, 30 when `dy = 0`
///   (GPUI-NOTES §4, 03).
///
/// `centre` is ignored by [`LayoutMode::LayerColumns`] and
/// [`LayoutMode::SwimlaneTime`]. The function is space-agnostic: pass
/// design-space points and transform the result with the same
/// [`Transform`] as the endpoints, or viewport-space points.
pub fn edge_control(mode: LayoutMode, from: Point, to: Point, centre: Point) -> Point {
    let mid = Point {
        x: (from.x + to.x) / 2.0,
        y: (from.y + to.y) / 2.0,
    };
    match mode {
        LayoutMode::LayerColumns => {
            let dx = to.x - from.x;
            if dx >= 14.0 {
                Point {
                    x: mid.x,
                    y: mid.y - 16.0,
                }
            } else if dx <= -14.0 {
                Point {
                    x: mid.x,
                    y: mid.y + 60.0,
                }
            } else {
                Point {
                    x: mid.x + 54.0,
                    y: mid.y,
                }
            }
        }
        LayoutMode::RadialRings => Point {
            x: mid.x + (centre.x - mid.x) * 0.36,
            y: mid.y + (centre.y - mid.y) * 0.36,
        },
        LayoutMode::SwimlaneTime => {
            let dy = to.y - from.y;
            let bend = if dy == 0.0 {
                30.0
            } else {
                let magnitude = 22.0 + dy.abs() * 0.16;
                if dy > 0.0 { magnitude } else { -magnitude }
            };
            Point {
                x: mid.x,
                y: mid.y - bend,
            }
        }
    }
}

/// Positions in the artboard's design space. Deterministic: per layer the
/// nodes are sorted with explicit tie-breakers — columns by
/// `(salience desc, id asc)`, radial by `(kind order, id asc)` — and every
/// formula is closed-form.
pub fn layout_design(model: &MemoryGraphModel, mode: LayoutMode) -> HashMap<String, Point> {
    let mut out = HashMap::with_capacity(model.nodes().len());

    // Swimlane layout (03) groups by kind, not by layer: row = kind,
    // X = record date on the corpus's real time domain (G3), vertical
    // slot `i mod 3`. A single-day (or fully unparseable) corpus spreads
    // its nodes by index instead of piling them at the origin.
    if mode == LayoutMode::SwimlaneTime {
        let domain = swimlane_domain(model);
        let spread_by_index = domain.as_ref().is_none_or(|d| d.span_days <= 0);
        let mut by_kind: [Vec<&Node>; 4] = Default::default();
        for n in model.nodes() {
            by_kind[n.kind.order()].push(n);
        }
        for (kind_index, group) in by_kind.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let mut sorted: Vec<&Node> = group.to_vec();
            sorted.sort_by(|a, b| {
                parse_instant_ms(&a.created)
                    .cmp(&parse_instant_ms(&b.created))
                    .then(a.created.cmp(&b.created))
                    .then(a.id.cmp(&b.id))
            });
            let row = SWIMLANE_ROW_Y[kind_index];
            let n = sorted.len();
            for (i, node) in sorted.iter().enumerate() {
                let x = if spread_by_index {
                    let denom = (n.saturating_sub(1)).max(1) as f32;
                    SWIMLANE_X_ORIGIN + (i as f32 / denom) * SWIMLANE_X_SPAN
                } else {
                    swimlane_x(&node.created, domain.as_ref())
                };
                let slot = (i as i32) % SWIMLANE_SLOTS;
                let y = row + (slot - 1) as f32 * SWIMLANE_SLOT_OFFSET;
                out.insert(node.id.clone(), Point { x, y });
            }
        }
        return out;
    }

    // Group node indices by layer, preserving nothing — each group is
    // sorted below with its own tie-breakers.
    let mut by_layer: [Vec<&Node>; 6] = Default::default();
    for n in model.nodes() {
        by_layer[n.layer.index() as usize].push(n);
    }

    for (layer_index, group) in by_layer.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let n = group.len();
        match mode {
            LayoutMode::LayerColumns => {
                let mut sorted: Vec<&Node> = group.to_vec();
                sorted.sort_by(|a, b| {
                    b.salience
                        .partial_cmp(&a.salience)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.id.cmp(&b.id))
                });
                let x = COLUMN_X[layer_index];
                for (i, node) in sorted.iter().enumerate() {
                    // n = 1 → y = 300 (band centre); else spread 96..506.
                    let y = if n == 1 {
                        300.0
                    } else {
                        96.0 + (i as f32) * 410.0 / (n as f32 - 1.0)
                    };
                    out.insert(node.id.clone(), Point { x, y });
                }
            }
            LayoutMode::RadialRings => {
                let mut sorted: Vec<&Node> = group.to_vec();
                sorted.sort_by(|a, b| a.kind.order().cmp(&b.kind.order()).then(a.id.cmp(&b.id)));
                let ring = RING_RADIUS[layer_index];
                let start = -90.0 + (layer_index as f32) * 17.0;
                for (i, node) in sorted.iter().enumerate() {
                    let angle = (start + (i as f32) * 360.0 / (n as f32)).to_radians();
                    let r = ring + (0.5 - node.salience) * 6.0;
                    out.insert(
                        node.id.clone(),
                        Point {
                            x: RADIAL_CENTER.x + r * angle.cos(),
                            y: RADIAL_CENTER.y + r * angle.sin(),
                        },
                    );
                }
            }
            // Swimlanes returned above, grouped by kind.
            LayoutMode::SwimlaneTime => unreachable!("swimlane layout groups by kind"),
        }
    }
    out
}

/// Viewport-space positions: [`layout_design`] fitted through
/// [`fit_transform`]. An empty model or a degenerate viewport yields an
/// empty map. This is the map the canvas paint layer consumes; the camera
/// (pan/zoom) is applied on top of it by the view.
pub fn compute_layout(
    model: &MemoryGraphModel,
    mode: LayoutMode,
    viewport: Viewport,
) -> HashMap<String, Point> {
    let design = layout_design(model, mode);
    if design.is_empty() {
        return design;
    }
    let t = fit_transform(mode, viewport);
    if t.scale <= 0.0 {
        return HashMap::new();
    }
    design.into_iter().map(|(id, p)| (id, t.apply(p))).collect()
}

/// Kind order helper re-exported for views that label rings/lanes.
pub fn kind_order(kind: Kind) -> usize {
    kind.order()
}

/// FNV-1a (64-bit) offset basis and prime — the digest of
/// [`corpus_identity`].
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a_bytes(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv1a_u64(hash: &mut u64, value: u64) {
    for i in 0..8 {
        fnv1a_bytes(hash, &[((value >> (i * 8)) & 0xff) as u8]);
    }
}

/// A deterministic identity for a corpus: a 64-bit FNV-1a digest over the
/// node fields the layouts read — id, kind, layer, salience and `created`
/// — in the model's deterministic order, each string length-prefixed so no
/// two corpora collide through field boundaries. Same corpus → same
/// identity; a change in any layout-relevant field → a different identity.
/// Fields the layouts never read (title, state, valence, …) do not move it.
///
/// A 64-bit digest can collide in principle; the digest covers every field
/// [`layout_design`] reads, so a collision would require two corpora
/// matching on all of them — the documented trade of caching by digest
/// instead of by corpus copy.
pub fn corpus_identity(model: &MemoryGraphModel) -> u64 {
    let mut hash = FNV_OFFSET;
    fnv1a_u64(&mut hash, model.nodes().len() as u64);
    for node in model.nodes() {
        fnv1a_u64(&mut hash, node.id.len() as u64);
        fnv1a_bytes(&mut hash, node.id.as_bytes());
        fnv1a_u64(&mut hash, node.kind.order() as u64);
        fnv1a_u64(&mut hash, node.layer.index() as u64);
        fnv1a_u64(&mut hash, node.salience.to_bits() as u64);
        fnv1a_u64(&mut hash, node.created.len() as u64);
        fnv1a_bytes(&mut hash, node.created.as_bytes());
    }
    hash
}

/// Cap on distinct `(corpus identity, layout)` entries; beyond it the
/// cache starts over (bounded memory, deterministic).
pub const LAYOUT_CACHE_MAX_ENTRIES: usize = 8;

/// The model reference [`LayoutCache::design`] accepts: the model itself
/// or an [`Rc`] handle to it.
///
/// The `Rc` form is the O(1) per-frame path — the view mounts its corpus
/// as an `Rc` ([`crate::state::ViewSession::model_rc`]) and the cache
/// pins the handle and checks identity by pointer, so the corpus digest
/// runs once per model object instead of once per call. A bare borrow
/// has no handle to pin, so it recomputes the digest exactly, as before.
pub trait ModelRef {
    /// The model the layout is computed from.
    fn model(&self) -> &MemoryGraphModel;

    /// A pinned handle to the model when the caller owns one behind an
    /// [`Rc`]; `None` for a bare borrow.
    fn pinned(&self) -> Option<Rc<MemoryGraphModel>> {
        None
    }
}

impl ModelRef for MemoryGraphModel {
    fn model(&self) -> &MemoryGraphModel {
        self
    }
}

impl ModelRef for Rc<MemoryGraphModel> {
    fn model(&self) -> &MemoryGraphModel {
        self
    }

    fn pinned(&self) -> Option<Rc<MemoryGraphModel>> {
        Some(Rc::clone(self))
    }
}

/// Deterministic cache of design-space positions keyed on
/// `(corpus_identity(model), mode)`: an unchanged corpus reuses the
/// computed positions instead of recomputing them per paint. A miss
/// computes exactly what [`layout_design`] would, so the cache never
/// changes a result.
///
/// Per-frame cost: a hit on a shared model (an [`Rc`] handle — the
/// view's path) is O(1). The digest memo below pins the handle and
/// checks identity by pointer, so [`corpus_identity`] runs once per
/// model object, never per frame. A bare borrow recomputes the digest
/// exactly, as before.
#[derive(Default)]
pub struct LayoutCache {
    entries: HashMap<(u64, LayoutMode), HashMap<String, Point>>,
    hits: u64,
    misses: u64,
    /// The digest memo: `(pinned model handle, digest)` pairs, most
    /// recent last. The handle pins the model's address for as long as
    /// the pair lives, so pointer equality is exact — a hit here never
    /// recomputes [`corpus_identity`]. Bounded like [`entries`]
    /// ([`LAYOUT_CACHE_MAX_ENTRIES`]).
    memo: Vec<(Rc<MemoryGraphModel>, u64)>,
    /// How many times [`corpus_identity`] has run — the observable
    /// proof that a hit did not recompute the digest.
    digest_computations: u64,
}

impl LayoutCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Design-space positions for (model, mode): computed on the first
    /// call for this corpus identity and mode, reused while both are
    /// unchanged.
    pub fn design<M: ModelRef>(&mut self, model: &M, mode: LayoutMode) -> &HashMap<String, Point> {
        let key = (self.digest_of(model), mode);
        if self.entries.contains_key(&key) {
            self.hits += 1;
        } else {
            self.misses += 1;
            if self.entries.len() >= LAYOUT_CACHE_MAX_ENTRIES {
                self.entries.clear();
            }
        }
        self.entries
            .entry(key)
            .or_insert_with(|| layout_design(model.model(), mode))
    }

    /// The corpus digest for `model`, O(1) on a memo hit.
    ///
    /// A pinned handle (the `Rc` path) is checked by pointer against the
    /// memo — the memo holds the handle, so its address cannot be reused
    /// while the pair lives, and pointer equality is exact. A bare
    /// borrow has nothing to pin, so the digest is recomputed exactly,
    /// as before.
    fn digest_of<M: ModelRef>(&mut self, model: &M) -> u64 {
        if let Some(pinned) = model.pinned() {
            if let Some(&(_, digest)) = self
                .memo
                .iter()
                .find(|(handle, _)| Rc::ptr_eq(handle, &pinned))
            {
                return digest;
            }
            let digest = corpus_identity(model.model());
            self.digest_computations += 1;
            if self.memo.len() >= LAYOUT_CACHE_MAX_ENTRIES {
                self.memo.clear();
            }
            self.memo.push((pinned, digest));
            return digest;
        }
        let digest = corpus_identity(model.model());
        self.digest_computations += 1;
        digest
    }

    /// Cache hits (calls that reused a stored layout).
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cache misses (calls that computed a layout).
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// How many times the corpus digest has been computed. A hit on a
    /// shared model never moves it; a bare borrow moves it per call
    /// (there is nothing to pin).
    pub fn digest_computations(&self) -> u64 {
        self.digest_computations
    }

    /// Distinct `(corpus identity, layout)` entries held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entry is held.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
