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
//!
//! Artboard 03 (kind swimlanes × record date) is a T43 addition; the mode
//! enum and the transform are built to accept it without rework.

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LayoutMode {
    /// 01 — layer columns (dark observatory theme).
    #[default]
    LayerColumns,
    /// 02 — radial rings (light cortex theme).
    RadialRings,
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
/// (see [`theme::high_salience_threshold`]).
pub fn node_radius(mode: LayoutMode, salience: f32) -> f32 {
    match mode {
        LayoutMode::LayerColumns => 8.0 + salience * 11.0,
        LayoutMode::RadialRings => 6.5 + salience * 9.0,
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
    }
}

/// Control point of the quadratic edge curve between two points, per
/// GPUI-NOTES §4:
///
/// - columns: forward (`dx ≥ 14`) lifts the control 16 px above the
///   midpoint, backward drops it 60 px below, same-column pushes it 54 px
///   right;
/// - radial: the control is pulled 36% from the midpoint toward `centre`.
///
/// `centre` is ignored by [`LayoutMode::LayerColumns`]. The function is
/// space-agnostic: pass design-space points and transform the result with
/// the same [`Transform`] as the endpoints, or viewport-space points.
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
    }
}

/// Positions in the artboard's design space. Deterministic: per layer the
/// nodes are sorted with explicit tie-breakers — columns by
/// `(salience desc, id asc)`, radial by `(kind order, id asc)` — and every
/// formula is closed-form.
pub fn layout_design(model: &MemoryGraphModel, mode: LayoutMode) -> HashMap<String, Point> {
    let mut out = HashMap::with_capacity(model.nodes().len());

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
                sorted.sort_by(|a, b| {
                    a.kind.order().cmp(&b.kind.order()).then(a.id.cmp(&b.id))
                });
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