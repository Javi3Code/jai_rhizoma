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

use crate::model::{Kind, Layer, MemoryGraphModel, Node};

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
/// X span of the time axis (day [`SWIMLANE_MAX_DAYS`]).
pub const SWIMLANE_X_SPAN: f32 = 556.0;
/// Days after the anchor that clamp to the axis end.
pub const SWIMLANE_MAX_DAYS: f32 = 110.0;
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

/// Days from `anchor` to `date`, both read as an ISO `YYYY-MM-DD` prefix
/// (the first 10 characters); `None` when either fails to parse. Pure
/// integer civil-day arithmetic — no crates, no RNG (GPUI-NOTES §4).
pub fn days_since_anchor(date: &str, anchor: &str) -> Option<i64> {
    let d = parse_civil_day(date)?;
    let a = parse_civil_day(anchor)?;
    Some(d - a)
}

/// Parse the `YYYY-MM-DD` prefix of an ISO timestamp into a civil day
/// number. Rejects malformed prefixes and impossible months/days.
fn parse_civil_day(s: &str) -> Option<i64> {
    if s.len() < 10 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(days_from_civil(year, month, day))
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm,
/// public domain; reproduced here as pure integer arithmetic).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = (month as i64 + 9) % 12; // March = 0
    let day_of_year = (153 * month_prime + 2) / 5 + day as i64 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// The time-axis anchor of the swimlane layout (03): the corpus minimum
/// `created` date — the ISO `YYYY-MM-DD` prefix that parses as a civil
/// day, derived the same way the timeline strip derives its earliest
/// month. `None` when no node's `created` parses; every record then sits
/// at the axis origin, the place an unparseable date sits.
pub fn swimlane_anchor(model: &MemoryGraphModel) -> Option<&str> {
    model
        .nodes()
        .iter()
        .filter_map(|n| n.created.get(..10))
        .filter(|prefix| parse_civil_day(prefix).is_some())
        .min()
}

/// X position of a record date on the swimlane time axis relative to
/// `anchor` (GPUI-NOTES §4, 03): `64 + clamp(days_since(anchor), 0, 110)
/// / 110 × 556`. An unparseable `created`, or no anchor at all, sits at
/// the axis origin.
pub fn swimlane_x(created: &str, anchor: Option<&str>) -> f32 {
    match anchor.and_then(|a| days_since_anchor(created, a)) {
        Some(days) => {
            SWIMLANE_X_ORIGIN
                + (days as f32).clamp(0.0, SWIMLANE_MAX_DAYS) / SWIMLANE_MAX_DAYS * SWIMLANE_X_SPAN
        }
        None => SWIMLANE_X_ORIGIN,
    }
}

/// Month gridlines of the swimlane time axis (03): day 0, 30, 61, 91
/// (sept–dic) with their month labels.
pub fn swimlane_gridlines() -> [(f32, &'static str); 4] {
    [(0.0, "sep"), (30.0, "oct"), (61.0, "nov"), (91.0, "dic")]
}

/// X position of a day offset on the swimlane time axis.
pub fn gridline_x(day: f32) -> f32 {
    SWIMLANE_X_ORIGIN + day / SWIMLANE_MAX_DAYS * SWIMLANE_X_SPAN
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
    // X = record date anchored at the corpus minimum `created`, vertical
    // slot `i mod 3`.
    if mode == LayoutMode::SwimlaneTime {
        let anchor = swimlane_anchor(model);
        let mut by_kind: [Vec<&Node>; 4] = Default::default();
        for n in model.nodes() {
            by_kind[n.kind.order()].push(n);
        }
        for (kind_index, group) in by_kind.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let mut sorted: Vec<&Node> = group.to_vec();
            sorted.sort_by(|a, b| a.created.cmp(&b.created).then(a.id.cmp(&b.id)));
            let row = SWIMLANE_ROW_Y[kind_index];
            for (i, node) in sorted.iter().enumerate() {
                let slot = (i as i32) % SWIMLANE_SLOTS;
                let y = row + (slot - 1) as f32 * SWIMLANE_SLOT_OFFSET;
                out.insert(
                    node.id.clone(),
                    Point {
                        x: swimlane_x(&node.created, anchor),
                        y,
                    },
                );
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

/// Deterministic cache of design-space positions keyed on
/// `(corpus_identity(model), mode)`: an unchanged corpus reuses the
/// computed positions instead of recomputing them per paint. A miss
/// computes exactly what [`layout_design`] would, so the cache never
/// changes a result.
#[derive(Default)]
pub struct LayoutCache {
    entries: HashMap<(u64, LayoutMode), HashMap<String, Point>>,
    hits: u64,
    misses: u64,
}

impl LayoutCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Design-space positions for (model, mode): computed on the first
    /// call for this corpus identity and mode, reused while both are
    /// unchanged.
    pub fn design(
        &mut self,
        model: &MemoryGraphModel,
        mode: LayoutMode,
    ) -> &HashMap<String, Point> {
        let key = (corpus_identity(model), mode);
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
            .or_insert_with(|| layout_design(model, mode))
    }

    /// Cache hits (calls that reused a stored layout).
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cache misses (calls that computed a layout).
    pub fn misses(&self) -> u64 {
        self.misses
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
