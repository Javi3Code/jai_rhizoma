//! The embeddable GPUI view: [`MemoryView`], a plain GPUI entity any host
//! app can mount in a sized container.
//!
//! ```no_run
//! use gpui_kit::*;
//! use rhizoma_view::{MemoryGraphModel, MemoryView};
//!
//! # fn mount(cx: &mut App, model: MemoryGraphModel) {
//! // The host owns the window; the view owns header, rail, canvas,
//! // inspector, timeline and status bar. Any container works — panel,
//! // tab, docked pane — and the layout recomputes on every resize:
//! let view = cx.new(|cx| MemoryView::new(model, cx));
//! div().size_full().child(view);
//! # };
//! ```
//!
//! The view is read-only (GPUI-NOTES §1: "the view never writes"): it
//! holds the [`MemoryGraphModel`] plus a [`ViewSession`] (filters,
//! selection, display state) as render inputs. Painting is native canvas
//! (`canvas` + `paint_quad` + [`PathBuilder`] + the window text system);
//! chrome panels are ordinary elements.
//!
//! Interactions (GPUI-NOTES §5): click-select (hit radius `r + 12`),
//! drag-pan, wheel-zoom about the cursor clamped to 0.6×–2.4×, hover halo
//! and tooltip, filter rail (layers, kinds, states, salience minimum),
//! case-insensitive search with Enter-to-focus, inspector with incident
//! edge navigation, timeline strip, layout/theme switchers, compact rail
//! toggle, arrow-key node cycling on the focused canvas, and the
//! populated/loading/no-match/empty states (GPUI-NOTES §6).
//!
//! Canvas text uses `window.text_system().shape_line` +
//! [`ShapedLine::paint`] — the system font throughout; the design's 9 px
//! mono node labels are a documented deviation (no bundled fonts, S3).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use gpui_kit::*;

use crate::cluster::ClusterCache;
use crate::layout::{
    self, Band, KindBand, LayoutCache, LayoutMode, Point as LayoutPoint, Viewport,
};
use crate::model::{Filter, Kind, Layer, MemoryGraphModel, Node, State};
use crate::state::{DisplayState, ViewSession};
use crate::theme::{self, Palette};

/// Pan/zoom camera applied on top of the fitted layout. Positions stay
/// fixed; only the transform changes (GPUI-NOTES §5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
        }
    }
}

/// Zoom range from GPUI-NOTES §5 (0.6×–2.4×).
pub const ZOOM_MIN: f32 = 0.6;
pub const ZOOM_MAX: f32 = 2.4;

/// A press that moves less than this (px) counts as a click, not a pan.
const CLICK_SLOP: f32 = 3.0;
/// Node hit-test padding (GPUI-NOTES §5: hit radius `r + 12`).
const HIT_PADDING: f32 = 12.0;
/// Rail and inspector widths (px), between the artboards' 176–248 and
/// 300–340 ranges.
const RAIL_WIDTH: f32 = 236.0;
const INSPECTOR_WIDTH: f32 = 320.0;
/// Timeline strip and status bar heights (px).
const TIMELINE_HEIGHT: f32 = 46.0;
/// Canvas node id label size (px).
const LABEL_SIZE: f32 = 9.0;
/// Tooltip / callout line height (px).
const TOOLTIP_LINE: f32 = 14.0;

fn col(hex: u32, alpha: f32) -> Hsla {
    let Rgba { r, g, b, .. } = rgb(hex);
    Hsla::from(Rgba { r, g, b, a: alpha })
}

/// Layout-space → canvas-local screen space: fit, then camera.
fn to_screen(
    p: LayoutPoint,
    transform: layout::Transform,
    camera: Camera,
    viewport: Viewport,
) -> Point<Pixels> {
    let base = transform.apply(p);
    let cx = viewport.width / 2.0;
    let cy = viewport.height / 2.0;
    point(
        px((base.x - cx) * camera.zoom + cx + camera.pan_x),
        px((base.y - cy) * camera.zoom + cy + camera.pan_y),
    )
}

/// Everything the paint layer and hit-testing need for one frame.
struct ScreenGeometry<'a> {
    /// Node centres, canvas-local.
    positions: HashMap<String, Point<Pixels>>,
    /// Node radii in screen px.
    radii: HashMap<String, f32>,
    /// Design-space positions (for edge control points), borrowed from the
    /// layout cache.
    design: &'a HashMap<String, LayoutPoint>,
    transform: layout::Transform,
    camera: Camera,
    viewport: Viewport,
    /// design→screen scale for insets (rings, halos, glyphs).
    inset_scale: f32,
}

fn screen_geometry<'a>(
    cache: &'a mut LayoutCache,
    model: &Rc<MemoryGraphModel>,
    mode: LayoutMode,
    viewport: Viewport,
    camera: Camera,
) -> ScreenGeometry<'a> {
    let transform = layout::fit_transform(mode, viewport);
    let design = cache.design(model, mode);
    let mut positions = HashMap::with_capacity(design.len());
    let mut radii = HashMap::with_capacity(design.len());
    for node in model.nodes() {
        let Some(&p) = design.get(&node.id) else {
            continue;
        };
        positions.insert(node.id.clone(), to_screen(p, transform, camera, viewport));
        radii.insert(
            node.id.clone(),
            layout::node_radius(mode, node.salience) * transform.scale * camera.zoom,
        );
    }
    ScreenGeometry {
        positions,
        radii,
        design,
        transform,
        camera,
        viewport,
        inset_scale: transform.scale * camera.zoom,
    }
}

/// Move `p` toward `target` by `dist` px (edge trimming).
fn trim(p: Point<Pixels>, target: Point<Pixels>, dist: f32) -> Point<Pixels> {
    let dx = f32::from(target.x) - f32::from(p.x);
    let dy = f32::from(target.y) - f32::from(p.y);
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-6 {
        return p;
    }
    point(
        px(f32::from(p.x) + dx / len * dist),
        px(f32::from(p.y) + dy / len * dist),
    )
}

/// A closed circle as a fill/stroke path (two half arcs).
fn circle_path(center: Point<Pixels>, radius: f32) -> PathBuilder {
    let r = px(radius);
    let mut pb = PathBuilder::fill();
    pb.move_to(point(center.x + r, center.y));
    pb.arc_to(
        point(r, r),
        px(0.0),
        false,
        true,
        point(center.x - r, center.y),
    );
    pb.arc_to(
        point(r, r),
        px(0.0),
        false,
        true,
        point(center.x + r, center.y),
    );
    pb
}

/// Append a full-circle subpath to an existing (stroke) builder.
fn circle_into(pb: &mut PathBuilder, center: Point<Pixels>, radius: f32) {
    let r = px(radius);
    pb.move_to(point(center.x + r, center.y));
    pb.arc_to(
        point(r, r),
        px(0.0),
        false,
        true,
        point(center.x - r, center.y),
    );
    pb.arc_to(
        point(r, r),
        px(0.0),
        false,
        true,
        point(center.x + r, center.y),
    );
}

/// Shape one line of canvas text with the window text system.
fn shape(window: &mut Window, text: &str, size: f32, color: Hsla) -> ShapedLine {
    let run = TextRun {
        len: text.len(),
        font: Font::default(),
        color,
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    window
        .text_system()
        .shape_line(SharedString::from(text), px(size), &[run], None)
}

/// Paint a shaped line left-aligned at `origin`.
fn paint_line(
    line: &ShapedLine,
    origin: Point<Pixels>,
    size: f32,
    window: &mut Window,
    app: &mut App,
) {
    let _ = line.paint(origin, px(size * 1.35), TextAlign::Left, None, window, app);
}

/// A rounded panel quad (tooltip / callout / halo backdrop).
fn panel_quad(bounds: Bounds<Pixels>, radius: f32, fill: Hsla, border: Hsla) -> PaintQuad {
    quad(
        bounds,
        Corners::all(px(radius)),
        fill,
        Edges::all(px(1.0)),
        border,
        BorderStyle::Solid,
    )
}

/// Paint one frame of the graph: background bands, edges (then nodes —
/// GPUI-NOTES §7 draw order), nodes with state encodings, canvas text
/// (id labels, edge labels, tooltip, selection callout). `origin` shifts
/// canvas-local coordinates into window space.
#[allow(clippy::too_many_arguments)]
fn draw_graph(
    window: &mut Window,
    app: &mut App,
    cache: &mut LayoutCache,
    cluster_cache: &mut ClusterCache,
    model: &Rc<MemoryGraphModel>,
    filter: &Filter,
    visible_nodes: &[&Node],
    visible_edges: &[&crate::model::Edge],
    mode: LayoutMode,
    viewport: Viewport,
    camera: Camera,
    selected: Option<&str>,
    hovered: Option<&str>,
    palette: Palette,
    origin: Point<Pixels>,
) {
    let mut geom = screen_geometry(cache, model, mode, viewport, camera);
    for p in geom.positions.values_mut() {
        *p = point(p.x + origin.x, p.y + origin.y);
    }

    // Background.
    window.paint_quad(fill(
        Bounds::from_corners(
            point(px(0.0) + origin.x, px(0.0) + origin.y),
            point(
                px(viewport.width) + origin.x,
                px(viewport.height) + origin.y,
            ),
        ),
        col(palette.background, 1.0),
    ));

    // Which layers / kinds still carry visible nodes: filtered-out bands
    // dim (artboard 03's lane opacity).
    let visible_layers: Vec<Layer> = Layer::ALL
        .iter()
        .copied()
        .filter(|l| visible_nodes.iter().any(|n| n.layer == *l))
        .collect();
    let visible_kinds: Vec<Kind> = Kind::ALL
        .iter()
        .copied()
        .filter(|k| visible_nodes.iter().any(|n| n.kind == *k))
        .collect();

    // Background bands.
    match mode {
        LayoutMode::LayerColumns => {
            for layer in Layer::ALL {
                if let Some(Band {
                    x, y, w, h, radius, ..
                }) = layout::layer_band(mode, layer)
                {
                    let alpha = if visible_layers.contains(&layer) {
                        0.35
                    } else {
                        0.12
                    };
                    let band_quad = quad(
                        Bounds::from_corners(
                            point(px(x) + origin.x, px(y) + origin.y),
                            point(px(x + w) + origin.x, px(y + h) + origin.y),
                        ),
                        Corners::all(px(radius)),
                        col(palette.panel, alpha),
                        Edges::all(px(1.0)),
                        col(palette.line_soft, 1.0),
                        BorderStyle::Solid,
                    );
                    window.paint_quad(band_quad);
                }
            }
        }
        LayoutMode::SwimlaneTime => {
            for kind in Kind::ALL {
                if let Some(KindBand {
                    x, y, w, h, radius, ..
                }) = layout::kind_band(mode, kind)
                {
                    let alpha = if visible_kinds.contains(&kind) {
                        0.9
                    } else {
                        0.3
                    };
                    let band_quad = quad(
                        Bounds::from_corners(
                            point(px(x) + origin.x, px(y) + origin.y),
                            point(px(x + w) + origin.x, px(y + h) + origin.y),
                        ),
                        Corners::all(px(radius)),
                        col(palette.panel2, alpha * 0.35),
                        Edges::all(px(1.0)),
                        col(palette.line_soft, 1.0),
                        BorderStyle::Solid,
                    );
                    window.paint_quad(band_quad);
                }
            }
            // Month gridlines under the plot (G3): the real month starts
            // of the corpus domain, labelled with month + 2-digit year.
            let domain = layout::swimlane_domain(model);
            for (x, label) in layout::swimlane_gridlines(domain.as_ref()) {
                let mut pb = PathBuilder::stroke(px(1.0));
                pb.move_to(point(px(x) + origin.x, px(78.0) + origin.y));
                pb.line_to(point(px(x) + origin.x, px(652.0) + origin.y));
                if let Ok(path) = pb.build() {
                    window.paint_path(path, solid_background(col(palette.line_soft, 1.0)));
                }
                let line = shape(window, &label, 9.0, col(palette.muted, 1.0));
                let w = f32::from(line.width());
                paint_line(
                    &line,
                    point(px(x - w / 2.0) + origin.x, px(656.0) + origin.y),
                    9.0,
                    window,
                    app,
                );
            }
        }
        LayoutMode::RadialRings => {}
    }

    // G4: the no-relations view. With zero edges the graph is a point
    // cloud, so aggregate the visible nodes into kind×layer clusters and
    // draw bubbles instead of every node on top of every other. The
    // banner (rendered as an overlay in `render`) says so on screen.
    if model.edges().is_empty() && !visible_nodes.is_empty() {
        let clusters = cluster_cache.clusters_for(model, filter, visible_nodes);
        let positions = layout::cluster_design_positions(mode, clusters);
        for (cluster, &center_design) in clusters.iter().zip(positions.iter()) {
            let base = geom.transform.apply(center_design);
            let cx = geom.viewport.width / 2.0;
            let cy = geom.viewport.height / 2.0;
            let center = point(
                px((base.x - cx) * geom.camera.zoom + cx + geom.camera.pan_x) + origin.x,
                px((base.y - cy) * geom.camera.zoom + cy + geom.camera.pan_y) + origin.y,
            );
            let radius = crate::cluster::cluster_radius(cluster.count) * geom.inset_scale;
            let kind_color = palette.kind_color(cluster.kind);

            // Body: kind fill @ node-fill alpha + solid kind stroke.
            let body = quad(
                Bounds::from_corners(
                    point(center.x - px(radius), center.y - px(radius)),
                    point(center.x + px(radius), center.y + px(radius)),
                ),
                Corners::all(px(radius)),
                solid_background(col(kind_color, theme::node_fill_alpha())),
                Edges::all(px(2.0)),
                col(kind_color, 1.0),
                BorderStyle::Solid,
            );
            window.paint_quad(body);

            // Count inside the bubble.
            let count_text = cluster.count.to_string();
            let count = shape(window, &count_text, 12.0, col(palette.ink, 1.0));
            let cw = f32::from(count.width());
            paint_line(
                &count,
                point(center.x - px(cw / 2.0), center.y - px(7.0)),
                12.0,
                window,
                app,
            );
            // `kind · layer` label above the bubble.
            let label = shape(window, &cluster.label, 10.0, col(palette.ink2, 1.0));
            let lw = f32::from(label.width());
            paint_line(
                &label,
                point(center.x - px(lw / 2.0), center.y - px(radius + 16.0)),
                10.0,
                window,
                app,
            );
        }
        return;
    }

    // Edges first, batched per edge (GPUI-NOTES §7).
    for edge in visible_edges {
        let (Some(&from_p), Some(&to_p)) =
            (geom.positions.get(&edge.from), geom.positions.get(&edge.to))
        else {
            continue;
        };
        let (Some(&r_from), Some(&r_to)) = (geom.radii.get(&edge.from), geom.radii.get(&edge.to))
        else {
            continue;
        };
        let (Some(&from_design), Some(&to_design)) =
            (geom.design.get(&edge.from), geom.design.get(&edge.to))
        else {
            continue;
        };

        let ctrl = to_screen(
            layout::edge_control(mode, from_design, to_design, layout::RADIAL_CENTER),
            geom.transform,
            geom.camera,
            geom.viewport,
        );
        let ctrl = point(ctrl.x + origin.x, ctrl.y + origin.y);

        // Trim the curve so the arrow tip lands outside the target circle.
        let start = trim(from_p, ctrl, r_from + 2.0 * geom.inset_scale);
        let end = trim(to_p, ctrl, r_to + 7.0 * geom.inset_scale);

        let open = edge.invalid_at.is_none();
        let incident = selected == Some(edge.from.as_str()) || selected == Some(edge.to.as_str());
        let (stroke_hex, width, dash) = if incident {
            (
                palette.selection_edge_stroke(),
                palette.selection_edge_width(),
                None,
            )
        } else if open {
            (palette.edge_open_stroke(), palette.edge_width_open(), None)
        } else {
            (
                palette.edge_closed_stroke(),
                palette.edge_width_closed(),
                palette.edge_dash(false),
            )
        };
        let alpha = if open || incident {
            1.0
        } else {
            palette.edge_closed_alpha()
        };

        let mut pb = PathBuilder::stroke(px(width));
        if let Some([d1, d2]) = dash {
            pb = pb.dash_array(&[px(d1), px(d2)]);
        }
        pb.move_to(start);
        pb.curve_to(end, ctrl);
        if let Ok(path) = pb.build() {
            window.paint_path(path, solid_background(col(stroke_hex, alpha)));
        }

        // Arrowhead at the target end.
        let dx = f32::from(end.x) - f32::from(ctrl.x);
        let dy = f32::from(end.y) - f32::from(ctrl.y);
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-6 {
            let ux = dx / len;
            let uy = dy / len;
            let arrow = 8.0 * geom.inset_scale;
            let tri = [
                point(end.x, end.y),
                point(
                    px(f32::from(end.x) - ux * arrow - uy * arrow * 0.4),
                    px(f32::from(end.y) - uy * arrow + ux * arrow * 0.4),
                ),
                point(
                    px(f32::from(end.x) - ux * arrow + uy * arrow * 0.4),
                    px(f32::from(end.y) - uy * arrow - ux * arrow * 0.4),
                ),
            ];
            let mut head = PathBuilder::fill();
            head.add_polygon(&tri, true);
            if let Ok(path) = head.build() {
                window.paint_path(path, solid_background(col(stroke_hex, alpha)));
            }
        }

        // Edge label for edges incident to the selection, halo'd so it
        // stays legible over the curve (GPUI-NOTES §3).
        if incident {
            let label = if open {
                format!("{} · vigente", edge.rel)
            } else {
                format!(
                    "{} · cerrada {}",
                    edge.rel,
                    edge.invalid_at.as_deref().unwrap_or("?")
                )
            };
            let line = shape(window, &label, 9.0, col(palette.ink2, 1.0));
            let w = f32::from(line.width()) + 8.0;
            let h = 14.0;
            let halo = Bounds::from_corners(
                point(
                    px(f32::from(ctrl.x) - w / 2.0) + origin.x,
                    px(f32::from(ctrl.y) - h / 2.0) + origin.y,
                ),
                point(
                    px(f32::from(ctrl.x) + w / 2.0) + origin.x,
                    px(f32::from(ctrl.y) + h / 2.0) + origin.y,
                ),
            );
            window.paint_quad(panel_quad(
                halo,
                4.0,
                col(palette.background, 0.92),
                col(palette.line, 0.6),
            ));
            paint_line(
                &line,
                point(
                    px(f32::from(ctrl.x) - w / 2.0 + 4.0) + origin.x,
                    px(f32::from(ctrl.y) - h / 2.0 + 1.0) + origin.y,
                ),
                9.0,
                window,
                app,
            );
        }
    }

    // Nodes on top.
    let mut label_placer = layout::LabelPlacer::new();
    for node in visible_nodes {
        let Some(&center) = geom.positions.get(&node.id) else {
            continue;
        };
        let Some(&radius) = geom.radii.get(&node.id) else {
            continue;
        };
        let kind_color = palette.kind_color(node.kind);
        let paint = palette.node_paint(node.kind, node.state);

        // Hover halo (r + 6, kind colour, low alpha).
        if hovered == Some(node.id.as_str()) {
            let halo = radius + theme::hover_halo_inset() * geom.inset_scale;
            if let Ok(path) = circle_path(center, halo).build() {
                window.paint_path(path, solid_background(col(kind_color, 0.18)));
            }
        }

        // Body: fill + stroke per the state encoding.
        let body = quad(
            Bounds::from_corners(
                point(center.x - px(radius), center.y - px(radius)),
                point(center.x + px(radius), center.y + px(radius)),
            ),
            Corners::all(px(radius)),
            match paint.fill {
                Some(hex) => solid_background(col(hex, paint.fill_alpha)),
                None => solid_background(transparent_black()),
            },
            Edges::all(px(paint.stroke_width)),
            col(paint.stroke, 1.0),
            if paint.dashed {
                BorderStyle::Dashed
            } else {
                BorderStyle::Solid
            },
        );
        window.paint_quad(body);

        // Inner ring for high salience (≥ 0.85): 1 px, 70% opacity.
        if node.salience >= theme::high_salience_threshold() {
            let rr = radius - theme::inner_ring_inset() * geom.inset_scale;
            if rr > 0.5 {
                let mut pb = PathBuilder::stroke(px(1.0));
                circle_into(&mut pb, center, rr);
                if let Ok(path) = pb.build() {
                    window.paint_path(path, solid_background(col(kind_color, 0.7)));
                }
            }
        }

        // Selection ring: solid accent at r + 4.5.
        if selected == Some(node.id.as_str()) {
            let sr = radius + theme::selection_ring_inset() * geom.inset_scale;
            let mut pb = PathBuilder::stroke(px(2.0));
            circle_into(&mut pb, center, sr);
            if let Ok(path) = pb.build() {
                window.paint_path(path, solid_background(col(palette.accent, 1.0)));
            }
        }

        // Superseded: `×` glyph inside (two strokes).
        if node.state == State::Superseded {
            let g = radius.min(10.0) * 0.5;
            let mut pb = PathBuilder::stroke(px(1.2));
            pb.move_to(point(center.x - px(g), center.y - px(g)));
            pb.line_to(point(center.x + px(g), center.y + px(g)));
            pb.move_to(point(center.x - px(g), center.y + px(g)));
            pb.line_to(point(center.x + px(g), center.y - px(g)));
            if let Ok(path) = pb.build() {
                window.paint_path(path, solid_background(col(kind_color, 0.85)));
            }
        }

        // Flagged: warn triangle above the node.
        if node.state == State::Flagged {
            let s = geom.inset_scale;
            let tri = [
                point(center.x, center.y - px(radius + 10.0 * s)),
                point(center.x - px(5.0 * s), center.y - px(radius + 2.0 * s)),
                point(center.x + px(5.0 * s), center.y - px(radius + 2.0 * s)),
            ];
            let mut pb = PathBuilder::fill();
            pb.add_polygon(&tri, true);
            if let Ok(path) = pb.build() {
                window.paint_path(path, solid_background(col(palette.warn, 1.0)));
            }
        }

        // Id label under the node (skip off-screen nodes — GPUI-NOTES
        // §7), with greedy collision handling (G3): a label that would
        // overlap an already-placed one is skipped, so a dense cluster
        // stays legible instead of smearing.
        let lx = f32::from(center.x);
        let ly = f32::from(center.y);
        if lx >= -40.0 && lx <= viewport.width + 40.0 && ly >= -40.0 && ly <= viewport.height + 40.0
        {
            let line = shape(window, &node.id, LABEL_SIZE, col(palette.muted, 1.0));
            let w = f32::from(line.width());
            let lx0 = f32::from(center.x) - w / 2.0;
            let ly0 = f32::from(center.y) + radius + 4.0;
            if label_placer.try_place(lx0, ly0, lx0 + w, ly0 + LABEL_SIZE * 1.35) {
                paint_line(
                    &line,
                    point(center.x - px(w / 2.0), center.y + px(radius + 4.0)),
                    LABEL_SIZE,
                    window,
                    app,
                );
            }
        }
    }

    // Selection title callout (GPUI-NOTES §3: chip offset 16 px right,
    // flipped left when it would overflow).
    if let Some(id) = selected {
        if let Some(node) = visible_nodes.iter().find(|n| n.id == id) {
            if let Some(&center) = geom.positions.get(id) {
                let radius = geom.radii[id];
                let line = shape(window, &node.title, 10.5, col(palette.ink, 1.0));
                let w = f32::from(line.width()) + 16.0;
                let h = 22.0;
                let mut x = f32::from(center.x) + radius + 16.0;
                if x + w > viewport.width - 4.0 {
                    x = f32::from(center.x) - radius - 16.0 - w;
                }
                let y = f32::from(center.y) - h / 2.0;
                let panel = Bounds::from_corners(
                    point(px(x) + origin.x, px(y) + origin.y),
                    point(px(x + w) + origin.x, px(y + h) + origin.y),
                );
                window.paint_quad(panel_quad(
                    panel,
                    6.0,
                    col(palette.panel, 0.95),
                    col(palette.accent, 0.8),
                ));
                paint_line(
                    &line,
                    point(px(x + 8.0) + origin.x, px(y + 4.0) + origin.y),
                    10.5,
                    window,
                    app,
                );
            }
        }
    }

    // Hover tooltip (GPUI-NOTES §5): title, `id · kind · layer · state`,
    // metrics; flips below the node when the top would be < 34 px and
    // stays inside the canvas.
    if let Some(id) = hovered {
        if let Some(node) = visible_nodes.iter().find(|n| n.id == id) {
            if let Some(&center) = geom.positions.get(id) {
                let radius = geom.radii[id];
                let l1 = shape(window, &node.title, 10.5, col(palette.ink, 1.0));
                let l2 = shape(
                    window,
                    &format!(
                        "{} · {} · {} · {}",
                        node.id, node.kind, node.layer, node.state
                    ),
                    9.0,
                    col(palette.muted, 1.0),
                );
                let l3 = shape(
                    window,
                    &format!(
                        "saliencia {:.2} · valencia {:.1} · confianza {:.2}",
                        node.salience, node.valence, node.confidence
                    ),
                    9.0,
                    col(palette.ink2, 1.0),
                );
                let w = f32::from(l1.width())
                    .max(f32::from(l2.width()))
                    .max(f32::from(l3.width()))
                    + 16.0;
                let h = TOOLTIP_LINE * 3.0 + 12.0;
                let mut x = f32::from(center.x) + radius + 12.0;
                let mut y = f32::from(center.y) - h / 2.0;
                if y < 34.0 {
                    y = f32::from(center.y) + radius + 12.0;
                }
                if x + w > viewport.width - 4.0 {
                    x = viewport.width - 4.0 - w;
                }
                if x < 4.0 {
                    x = 4.0;
                }
                let panel = Bounds::from_corners(
                    point(px(x) + origin.x, px(y) + origin.y),
                    point(px(x + w) + origin.x, px(y + h) + origin.y),
                );
                window.paint_quad(panel_quad(
                    panel,
                    8.0,
                    col(palette.panel, 0.95),
                    col(palette.line, 1.0),
                ));
                paint_line(
                    &l1,
                    point(px(x + 8.0) + origin.x, px(y + 6.0) + origin.y),
                    10.5,
                    window,
                    app,
                );
                paint_line(
                    &l2,
                    point(
                        px(x + 8.0) + origin.x,
                        px(y + 6.0 + TOOLTIP_LINE) + origin.y,
                    ),
                    9.0,
                    window,
                    app,
                );
                paint_line(
                    &l3,
                    point(
                        px(x + 8.0) + origin.x,
                        px(y + 6.0 + TOOLTIP_LINE * 2.0) + origin.y,
                    ),
                    9.0,
                    window,
                    app,
                );
            }
        }
    }
}

/// The embeddable memory-graph view. See the [module docs](self) for the
/// embedding snippet.
pub struct MemoryView {
    session: ViewSession,
    palette: Palette,
    camera: Camera,
    compact: bool,
    /// Canvas bounds in window space, published by prepaint for hit-testing.
    bounds_cell: Rc<RefCell<Option<Bounds<Pixels>>>>,
    drag_last: Option<Point<Pixels>>,
    drag_moved: f32,
    search_focus: FocusHandle,
    /// Whether the search box owns typing (click-to-focus; the keystroke
    /// observer routes characters to it).
    search_active: bool,
    /// Whether the canvas was clicked last (arrow keys cycle selection).
    canvas_active: bool,
    /// Deterministic layout cache: design-space positions are computed
    /// once per `(corpus identity, layout)` and reused while the corpus is
    /// unchanged (P11). A hit on the shared model handle is O(1): the
    /// corpus digest is memoized per model object, never recomputed per
    /// frame.
    layout_cache: Rc<RefCell<LayoutCache>>,
    /// Deterministic cluster cache: the no-relations aggregation is
    /// computed once per `(model, filter)` visible-set identity and
    /// reused by repeated frames instead of re-running the aggregation
    /// per frame.
    cluster_cache: Rc<RefCell<ClusterCache>>,
    /// Kept alive for as long as the view lives.
    _keystrokes: Option<Subscription>,
}

impl MemoryView {
    /// Build the view from a validated model. The host mounts it with
    /// `cx.new(|cx| MemoryView::new(model, cx))`.
    pub fn new(model: MemoryGraphModel, cx: &mut Context<Self>) -> Self {
        let search_focus = cx.focus_handle();
        let mut this = Self {
            session: ViewSession::new(model),
            palette: Palette::observatory(),
            camera: Camera::default(),
            compact: false,
            bounds_cell: Rc::new(RefCell::new(None)),
            drag_last: None,
            drag_moved: 0.0,
            search_focus,
            search_active: false,
            canvas_active: false,
            layout_cache: Rc::new(RefCell::new(LayoutCache::new())),
            cluster_cache: Rc::new(RefCell::new(ClusterCache::new())),
            _keystrokes: None,
        };
        this._keystrokes = Some(cx.observe_keystrokes(|this, event, _window, cx| {
            this.handle_keystroke(event, cx);
        }));
        this
    }

    /// Choose the theme token set (default: [`Palette::observatory`]).
    /// A theme change resets the camera to the fitted default.
    pub fn with_palette(mut self, palette: Palette) -> Self {
        self.palette = palette;
        self.camera = Camera::default();
        self
    }

    /// Choose the layout (default: [`LayoutMode::LayerColumns`]).
    pub fn with_layout_mode(mut self, mode: LayoutMode) -> Self {
        self.session.set_layout_mode(mode);
        self.camera = Camera::default();
        self
    }

    /// Force an initial display state (the demo's `--state` flag; hosts
    /// use [`Self::set_state_override`] live).
    pub fn with_state(mut self, state: DisplayState) -> Self {
        self.session.set_state_override(Some(state));
        self
    }

    /// Collapse the left rail (GPUI-NOTES §1: `compact`).
    pub fn with_compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }

    pub fn session(&self) -> &ViewSession {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut ViewSession {
        &mut self.session
    }

    pub fn selected_id(&self) -> Option<&str> {
        self.session.interaction().selected.as_deref()
    }

    pub fn select(&mut self, id: Option<String>) -> bool {
        self.session.select(id)
    }

    pub fn model(&self) -> &MemoryGraphModel {
        self.session.model()
    }

    /// Switch layout; resets the camera to the fitted default.
    pub fn set_layout_mode(&mut self, mode: LayoutMode) -> bool {
        let changed = self.session.set_layout_mode(mode);
        if changed {
            self.camera = Camera::default();
        }
        changed
    }

    /// Switch theme; resets the camera to the fitted default.
    pub fn set_palette(&mut self, palette: Palette) {
        self.palette = palette;
        self.camera = Camera::default();
    }

    /// Force (or release, with `None`) the display state — the loading
    /// state is driven by the host while it reads the catalogue.
    pub fn set_state_override(&mut self, state: Option<DisplayState>) {
        self.session.set_state_override(state);
    }

    /// Swap the corpus (host refresh); the camera resets to the fit.
    pub fn replace_model(&mut self, model: MemoryGraphModel) {
        self.session.replace_model(model);
        self.camera = Camera::default();
    }

    pub fn toggle_compact(&mut self) {
        self.compact = !self.compact;
    }

    pub fn is_compact(&self) -> bool {
        self.compact
    }

    fn viewport_from_bounds(bounds: Bounds<Pixels>) -> Viewport {
        Viewport {
            width: f32::from(bounds.size.width),
            height: f32::from(bounds.size.height),
        }
    }

    /// Hit-test a canvas-local position: nearest visible node within
    /// `r + 12`.
    fn hit_test(&self, local: Point<Pixels>) -> Option<String> {
        // G4: in the no-relations view the canvas draws clusters, not
        // nodes — nothing is selectable there.
        if self.session.model().edges().is_empty() {
            return None;
        }
        let bounds = self.bounds_cell.borrow();
        let bounds = bounds.as_ref()?;
        let viewport = Self::viewport_from_bounds(*bounds);
        let mut cache = self.layout_cache.borrow_mut();
        let geom = screen_geometry(
            &mut cache,
            self.session.model_rc(),
            self.session.layout_mode(),
            viewport,
            self.camera,
        );
        let mut best: Option<(String, f32)> = None;
        for node in self.session.visible_nodes() {
            let Some(&p) = geom.positions.get(&node.id) else {
                continue;
            };
            let r = geom.radii[&node.id] + HIT_PADDING * geom.inset_scale;
            let dx = f32::from(local.x) - f32::from(p.x);
            let dy = f32::from(local.y) - f32::from(p.y);
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= r && best.as_ref().is_none_or(|(_, d)| dist < *d) {
                best = Some((node.id.clone(), dist));
            }
        }
        best.map(|(id, _)| id)
    }

    /// Route keystrokes while the search box or the canvas owns input.
    fn handle_keystroke(&mut self, event: &KeystrokeEvent, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        // Let OS/app shortcuts through.
        if ks.modifiers.control || ks.modifiers.platform || ks.modifiers.alt {
            return;
        }
        if self.search_active {
            match ks.key.as_str() {
                "backspace" => {
                    let mut q = self.session.filter().query.clone().unwrap_or_default();
                    if q.pop().is_some() {
                        self.session.set_query(Some(q));
                        cx.notify();
                    }
                }
                "enter" => self.search_to_focus(cx),
                "escape" => {
                    self.search_active = false;
                    cx.notify();
                }
                _ => {
                    if let Some(c) = ks.key_char.as_deref() {
                        let mut q = self.session.filter().query.clone().unwrap_or_default();
                        q.push_str(c);
                        self.session.set_query(Some(q));
                        cx.notify();
                    }
                }
            }
        } else if self.canvas_active {
            match ks.key.as_str() {
                "left" | "up" => self.cycle_selection(-1, cx),
                "right" | "down" => self.cycle_selection(1, cx),
                _ => {
                    // Type-to-search (G2): a printable character typed on
                    // the canvas activates the search box and seeds the
                    // query, so typing always filters instead of doing
                    // nothing until the box is clicked first.
                    if let Some(c) = ks.key_char.as_deref() {
                        self.search_active = true;
                        self.canvas_active = false;
                        let mut q = self.session.filter().query.clone().unwrap_or_default();
                        q.push_str(c);
                        self.session.set_query(Some(q));
                        cx.notify();
                    }
                }
            }
        }
    }

    /// Enter in search: exactly one match → select and centre on it;
    /// several → select the highest salience (GPUI-NOTES §5).
    fn search_to_focus(&mut self, cx: &mut Context<Self>) {
        let best_id: String;
        {
            let visible = self.session.visible_nodes();
            if visible.is_empty() {
                return;
            }
            let best = if visible.len() == 1 {
                visible[0]
            } else {
                visible
                    .iter()
                    .max_by(|a, b| {
                        a.salience
                            .partial_cmp(&b.salience)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .copied()
                    .expect("non-empty")
            };
            best_id = best.id.clone();
        }
        self.session.select(Some(best_id.clone()));

        // Centre the viewport on the node: screen = (base − vc)·zoom + vc
        // + pan = vc  ⇒  pan = −(base − vc)·zoom.
        if let Some(bounds) = *self.bounds_cell.borrow() {
            let viewport = Self::viewport_from_bounds(bounds);
            let mut cache = self.layout_cache.borrow_mut();
            let design = cache.design(self.session.model_rc(), self.session.layout_mode());
            if let Some(&p) = design.get(&best_id) {
                let t = layout::fit_transform(self.session.layout_mode(), viewport);
                let base = t.apply(p);
                let vcx = viewport.width / 2.0;
                let vcy = viewport.height / 2.0;
                self.camera.pan_x = -(base.x - vcx) * self.camera.zoom;
                self.camera.pan_y = -(base.y - vcy) * self.camera.zoom;
            }
        }
        cx.notify();
    }

    /// Arrow keys on the canvas cycle the selection through the visible
    /// nodes in the model's deterministic order.
    fn cycle_selection(&mut self, dir: i32, cx: &mut Context<Self>) {
        let visible = self.session.visible_nodes();
        if visible.is_empty() {
            return;
        }
        let current = self.session.interaction().selected.as_deref();
        let idx = current.and_then(|c| visible.iter().position(|n| n.id == c));
        let n = visible.len() as i32;
        let next: usize = match idx {
            None => {
                if dir > 0 {
                    0
                } else {
                    (n - 1) as usize
                }
            }
            Some(i) => (i as i32 + dir).rem_euclid(n) as usize,
        };
        self.session.select(Some(visible[next].id.clone()));
        cx.notify();
    }
}

impl Render for MemoryView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = self.palette;
        let mode = self.session.layout_mode();
        let camera = self.camera;
        let bounds_cell = self.bounds_cell.clone();
        let layout_cache = self.layout_cache.clone();
        let cluster_cache = self.cluster_cache.clone();
        let search_focus = self.search_focus.clone();
        let compact = self.compact;
        let counts = self.session.model().status_counts();
        let visible_counts = self.session.visible_counts();
        let display_state = self.session.display_state();
        let query = self.session.filter().query.clone();
        let timeline = self.session.timeline();
        let session_snapshot = self.session.clone();

        let selected_label = self
            .session
            .interaction()
            .selected
            .as_deref()
            .and_then(|id| self.session.model().node(id))
            .map(|n| n.title.clone())
            .unwrap_or_else(|| "ninguna memoria seleccionada".to_string());

        // --- canvas -----------------------------------------------------
        let canvas_el = canvas(
            move |bounds, _, _| {
                *bounds_cell.borrow_mut() = Some(bounds);
            },
            move |bounds, (), window, app| {
                let viewport = Self::viewport_from_bounds(bounds);
                let visible_nodes = session_snapshot.visible_nodes();
                let visible_edges = session_snapshot.visible_edges();
                let mut cache = layout_cache.borrow_mut();
                let mut cluster_cache = cluster_cache.borrow_mut();
                draw_graph(
                    window,
                    app,
                    &mut cache,
                    &mut cluster_cache,
                    session_snapshot.model_rc(),
                    session_snapshot.filter(),
                    &visible_nodes,
                    &visible_edges,
                    session_snapshot.layout_mode(),
                    viewport,
                    camera,
                    session_snapshot.interaction().selected.as_deref(),
                    session_snapshot.interaction().hovered.as_deref(),
                    palette,
                    bounds.origin,
                );
            },
        )
        .absolute()
        .size_full();

        // --- state overlays (GPUI-NOTES §6) -----------------------------
        let overlay: Option<AnyElement> = match display_state {
            DisplayState::Populated => None,
            DisplayState::Loading => Some(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(col(palette.background, 0.6))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .p_4()
                            .rounded_lg()
                            .bg(col(palette.panel, 0.95))
                            .border_1()
                            .border_color(col(palette.line, 1.0))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(col(palette.ink, 1.0))
                                    .child("Cargando el grafo de memoria…"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(col(palette.muted, 1.0))
                                    .child("Leyendo el catálogo local en solo lectura"),
                            )
                            // Static skeleton: the information is the same
                            // under reduced motion (GPUI-NOTES §2.3).
                            .children((0..3).map(|i| {
                                div()
                                    .h(px(8.))
                                    .w(px(220. - (i as f32) * 40.))
                                    .rounded_full()
                                    .bg(col(palette.panel2, 1.0))
                            }))
                            .child(div().text_xs().text_color(col(palette.muted, 1.0)).child(
                                format!("{} memorias · {} relaciones", counts.nodes, counts.edges),
                            )),
                    )
                    .into_any_element(),
            ),
            DisplayState::NoMatch => {
                let q = query.clone().unwrap_or_default();
                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(col(palette.background, 0.6))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_2()
                                .p_4()
                                .rounded_lg()
                                .bg(col(palette.panel, 0.95))
                                .border_1()
                                .border_color(col(palette.line, 1.0))
                                .child(
                                    div()
                                        .text_sm()
                                        .text_color(col(palette.ink, 1.0))
                                        .child(format!("Ninguna memoria coincide con «{q}»")),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(col(palette.muted, 1.0))
                                        .child(format!(
                                            "{} memorias en el catálogo local · 0 coincidencias — los filtros se conservan",
                                            counts.nodes
                                        )),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap_2()
                                        .child(
                                            div()
                                                .id("mb-nomatch-clear-query")
                                                .px_2()
                                                .py_1()
                                                .rounded_md()
                                                .bg(col(palette.accent, 0.9))
                                                .text_xs()
                                                .text_color(col(palette.background, 1.0))
                                                .on_click(cx.listener(|this, _: &ClickEvent, _w, cx| {
                                                    this.session.filter_mut().query = None;
                                                    cx.notify();
                                                }))
                                                .child("Limpiar búsqueda"),
                                        )
                                        .child(
                                            div()
                                                .id("mb-nomatch-clear-all")
                                                .px_2()
                                                .py_1()
                                                .rounded_md()
                                                .border_1()
                                                .border_color(col(palette.line, 1.0))
                                                .text_xs()
                                                .text_color(col(palette.ink2, 1.0))
                                                .on_click(cx.listener(|this, _: &ClickEvent, _w, cx| {
                                                    this.session.clear_filters();
                                                    cx.notify();
                                                }))
                                                .child("Ampliar alcance"),
                                        ),
                                ),
                        )
                        .into_any_element(),
                )
            }
            DisplayState::Empty => Some(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .p_4()
                            .rounded_lg()
                            .bg(col(palette.panel, 0.95))
                            .border_1()
                            .border_color(col(palette.line, 1.0))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(col(palette.ink, 1.0))
                                    .child("Sin registros en este alcance"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(col(palette.muted, 1.0))
                                    .child("0 nodos · 0 aristas"),
                            ),
                    )
                    .into_any_element(),
            ),
        };

        // --- left rail (GPUI-NOTES §5) -----------------------------------
        // Rail chips, pre-built so each heterogeneous click listener
        // lands in a `Vec<Element>`.
        let layer_chips: Vec<AnyElement> = Layer::ALL
            .iter()
            .map(|layer| {
                chip(
                    layer.to_string(),
                    rail_active_layer(&self.session, *layer),
                    palette,
                    cx.listener(move |this, _: &ClickEvent, _w, cx| {
                        this.session.toggle_layer(*layer);
                        cx.notify();
                    }),
                )
                .into_any_element()
            })
            .collect();
        let kind_chips: Vec<AnyElement> = Kind::ALL
            .iter()
            .map(|kind| {
                chip(
                    kind.to_string(),
                    rail_active_kind(&self.session, *kind),
                    palette,
                    cx.listener(move |this, _: &ClickEvent, _w, cx| {
                        this.session.toggle_kind(*kind);
                        cx.notify();
                    }),
                )
                .into_any_element()
            })
            .collect();
        let state_chips: Vec<AnyElement> = [State::Current, State::Superseded, State::Flagged]
            .iter()
            .map(|state| {
                chip(
                    state.to_string(),
                    rail_active_state(&self.session, *state),
                    palette,
                    cx.listener(move |this, _: &ClickEvent, _w, cx| {
                        this.session.toggle_state(*state);
                        cx.notify();
                    }),
                )
                .into_any_element()
            })
            .collect();
        let min_salience = self.session.filter().min_salience;
        let salience_row: Vec<AnyElement> = vec![
            step_button(
                "−",
                palette,
                cx.listener(|this, _: &ClickEvent, _w, cx| {
                    let cur = this.session.filter().min_salience.unwrap_or(0.0);
                    this.session.set_min_salience(Some((cur - 0.05).max(0.0)));
                    cx.notify();
                }),
            )
            .into_any_element(),
            div()
                .text_xs()
                .font_family("monospace")
                .text_color(col(palette.ink2, 1.0))
                .child(match min_salience {
                    Some(m) => format!("{m:.2}"),
                    None => "—".to_string(),
                })
                .into_any_element(),
            step_button(
                "+",
                palette,
                cx.listener(|this, _: &ClickEvent, _w, cx| {
                    let cur = this.session.filter().min_salience.unwrap_or(-0.05);
                    this.session.set_min_salience(Some((cur + 0.05).min(1.0)));
                    cx.notify();
                }),
            )
            .into_any_element(),
            step_button(
                "todo",
                palette,
                cx.listener(|this, _: &ClickEvent, _w, cx| {
                    this.session.set_min_salience(None);
                    cx.notify();
                }),
            )
            .into_any_element(),
        ];

        // Match count (G2): while a search is active, show how many
        // nodes the query keeps visible — the owner's named bug was a
        // search box that gave no reliable feedback.
        let match_count: Option<AnyElement> = query.as_ref().map(|_| {
            div()
                .text_xs()
                .text_color(col(palette.accent, 1.0))
                .child(format!(
                    "{} coincidencia{}",
                    visible_counts.nodes,
                    if visible_counts.nodes == 1 { "" } else { "s" }
                ))
                .into_any_element()
        });

        // G8: the Gaia block, if the document carries one.
        let gaia = self.session.model().gaia();

        let rail = if compact {
            None
        } else {
            Some(
                div()
                    .id("mb-rail")
                    .w(px(RAIL_WIDTH))
                    .flex()
                    .flex_col()
                    .gap_2()
                    .p_3()
                    .overflow_y_scroll()
                    .bg(col(palette.panel, 0.95))
                    .border_r_1()
                    .border_color(col(palette.line, 1.0))
                    // Search box: click to focus; the keystroke observer
                    // routes typing while it owns input.
                    .child(
                        div()
                            .id("mb-search")
                            .track_focus(&search_focus)
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .border_1()
                            .border_color(if self.search_active {
                                col(palette.accent, 1.0)
                            } else {
                                col(palette.line, 1.0)
                            })
                            .bg(col(palette.panel2, 1.0))
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.search_active = true;
                                this.canvas_active = false;
                                window.focus(&this.search_focus, cx);
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(if query.is_some() {
                                        col(palette.ink, 1.0)
                                    } else {
                                        col(palette.muted, 1.0)
                                    })
                                    .child(match &query {
                                        Some(q) if !q.is_empty() => format!("{q}▏"),
                                        _ => "buscar…".to_string(),
                                    }),
                            ),
                    )
                    .children(match_count)
                    .child(rail_section("Capas", palette, layer_chips))
                    .child(rail_section("Kinds", palette, kind_chips))
                    .child(rail_section("Estados", palette, state_chips))
                    .child(rail_section("Saliencia mínima", palette, salience_row))
                    .child(
                        div()
                            .text_xs()
                            .text_color(col(palette.ink2, 1.0))
                            .child(format!(
                                "{} de {} memorias · {} aristas",
                                visible_counts.nodes,
                                visible_counts.total_nodes,
                                visible_counts.edges
                            )),
                    )
                    .child(
                        div()
                            .id("mb-clear-filters")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .border_1()
                            .border_color(col(palette.line, 1.0))
                            .text_xs()
                            .text_color(col(palette.ink2, 1.0))
                            .on_click(cx.listener(|this, _: &ClickEvent, _w, cx| {
                                this.session.clear_filters();
                                cx.notify();
                            }))
                            .child("Limpiar filtros"),
                    )
                    .child(gaia_rail_section(gaia, palette)),
            )
        };

        // --- right inspector (GPUI-NOTES §5) ------------------------------
        let inspector = div()
            .id("mb-inspector")
            .w(px(INSPECTOR_WIDTH))
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .overflow_y_scroll()
            .bg(col(palette.panel, 0.95))
            .border_l_1()
            .border_color(col(palette.line, 1.0))
            .child(inspector_panel(&self.session, palette, cx));

        // --- layout / theme switchers ------------------------------------
        let current_mode = self.session.layout_mode();
        let layout_chips: Vec<AnyElement> = [
            (LayoutMode::LayerColumns, "columnas"),
            (LayoutMode::RadialRings, "radial"),
            (LayoutMode::SwimlaneTime, "carriles"),
        ]
        .into_iter()
        .map(|(mode, label)| {
            chip(
                label.to_string(),
                mode == current_mode,
                palette,
                cx.listener(move |this, _: &ClickEvent, _w, cx| {
                    this.set_layout_mode(mode);
                    cx.notify();
                }),
            )
            .into_any_element()
        })
        .collect();
        let layout_switcher = div().flex().gap_1().children(layout_chips);
        let current_theme = self.palette.name;
        let theme_chips: Vec<AnyElement> = Palette::NAMES
            .into_iter()
            .map(|name| {
                chip(
                    name.to_string(),
                    name == current_theme,
                    palette,
                    cx.listener(move |this, _: &ClickEvent, _w, cx| {
                        if let Some(p) = Palette::by_name(name) {
                            this.set_palette(p);
                            cx.notify();
                        }
                    }),
                )
                .into_any_element()
            })
            .collect();
        let theme_switcher = div().flex().gap_1().children(theme_chips);

        let header = div()
            .flex()
            .items_center()
            .gap_2()
            .px_3()
            .py_2()
            .bg(col(palette.panel, 0.95))
            .border_b_1()
            .border_color(col(palette.line, 1.0))
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(col(palette.ink, 1.0))
                    .child("Memory Brain"),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(col(palette.muted, 1.0))
                    .child(format!(
                        "{} nodos · {} aristas · {} conflicto · {} invalidadas · {} marcadas",
                        counts.nodes,
                        counts.edges,
                        counts.conflict_edges,
                        counts.invalidated_edges,
                        counts.flagged
                    )),
            )
            .child(legend(palette))
            .child(div().flex_1())
            .child(layout_switcher)
            .child(theme_switcher)
            .child(
                chip(
                    "compacta".to_string(),
                    self.compact,
                    palette,
                    cx.listener(|this, _: &ClickEvent, _w, cx| {
                        this.toggle_compact();
                        cx.notify();
                    }),
                )
                .into_any_element(),
            );

        // G4 banner: say on screen that the store carries no relations
        // and the canvas is showing the aggregated cluster view.
        let no_relations_banner: Option<AnyElement> = if counts.edges == 0
            && visible_counts.nodes > 0
        {
            Some(
                    div()
                        .absolute()
                        .top_2()
                        .left_1()
                        .right_1()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .px_3()
                                .py_1()
                                .rounded_md()
                                .bg(col(palette.panel, 0.92))
                                .border_1()
                                .border_color(col(palette.warn, 0.7))
                                .text_xs()
                                .text_color(col(palette.ink2, 1.0))
                                .child(
                                    "el store no tiene relaciones · vista agregada por clústeres (kind · capa)",
                                ),
                        )
                        .into_any_element(),
                )
        } else {
            None
        };

        let mode_label = match mode {
            LayoutMode::LayerColumns => "columnas por capa",
            LayoutMode::RadialRings => "anillos radiales",
            LayoutMode::SwimlaneTime => "carriles por fecha",
        };
        let status = div()
            .flex()
            .items_center()
            .justify_between()
            .px_3()
            .py_1()
            .bg(col(palette.panel, 0.95))
            .border_t_1()
            .border_color(col(palette.line, 1.0))
            .child(
                div()
                    .text_xs()
                    .text_color(col(palette.muted, 1.0))
                    .child(format!("{mode_label} · zoom {:.1}×", camera.zoom)),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(col(palette.ink2, 1.0))
                    .child(selected_label),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(col(palette.ok, 1.0))
                    .child("● solo local"),
            );

        // --- timeline strip (GPUI-NOTES §5) --------------------------------
        let timeline_strip =
            div()
                .flex()
                .items_end()
                .gap_1()
                .px_3()
                .py_1()
                .h(px(TIMELINE_HEIGHT))
                .bg(col(palette.panel, 0.95))
                .border_t_1()
                .border_color(col(palette.line, 1.0))
                .children(timeline.months.iter().map(|cell| {
                    let max = timeline
                        .months
                        .iter()
                        .map(|c| c.count)
                        .max()
                        .unwrap_or(1)
                        .max(1);
                    let bar_h = (cell.count as f32 / max as f32) * 24.0;
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap_1()
                        .flex_1()
                        .child(div().w_full().h(px(bar_h.max(1.0))).rounded_sm().bg(
                            if cell.closed {
                                col(palette.warn, 0.8)
                            } else {
                                col(palette.accent, 0.75)
                            },
                        ))
                        .child(div().text_xs().text_color(col(palette.muted, 1.0)).child(
                            if cell.closed {
                                format!("{} ×", cell.label)
                            } else {
                                cell.label.clone()
                            },
                        ))
                }));

        div()
            .id("rhizoma-view")
            .size_full()
            .flex()
            .flex_col()
            .bg(col(palette.background, 1.0))
            .child(header)
            .child(
                div()
                    .flex_1()
                    .flex()
                    .overflow_hidden()
                    .children(rail)
                    .child(
                        div()
                            .id("rhizoma-view-canvas")
                            .flex_1()
                            .relative()
                            .overflow_hidden()
                            .on_click(cx.listener(|this, event: &ClickEvent, _window, cx| {
                                // A drag that moved is a pan, not a selection.
                                if this.drag_moved > CLICK_SLOP {
                                    return;
                                }
                                this.canvas_active = true;
                                this.search_active = false;
                                let position = match event {
                                    ClickEvent::Mouse(mouse) => mouse.down.position,
                                    _ => return,
                                };
                                let Some(bounds) = *this.bounds_cell.borrow() else {
                                    return;
                                };
                                let local = point(
                                    position.x - bounds.origin.x,
                                    position.y - bounds.origin.y,
                                );
                                let next = this.hit_test(local);
                                if this.session.select(next) {
                                    cx.notify();
                                }
                            }))
                            .on_scroll(cx.listener(|this, event: &ScrollEvent, _window, cx| {
                                let dy = match event.delta {
                                    ScrollDelta::Pixels(p) => f32::from(p.y),
                                    ScrollDelta::Lines(p) => p.y,
                                };
                                if dy == 0.0 {
                                    return;
                                }
                                let factor = if dy < 0.0 { 1.1 } else { 1.0 / 1.1 };
                                let new_zoom =
                                    (this.camera.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
                                if (new_zoom - this.camera.zoom).abs() < 1e-6 {
                                    return;
                                }
                                let Some(bounds) = *this.bounds_cell.borrow() else {
                                    return;
                                };
                                // Keep the layout point under the cursor fixed.
                                let viewport = Self::viewport_from_bounds(bounds);
                                let local_x =
                                    f32::from(event.position.x) - f32::from(bounds.origin.x);
                                let local_y =
                                    f32::from(event.position.y) - f32::from(bounds.origin.y);
                                let vcx = viewport.width / 2.0;
                                let vcy = viewport.height / 2.0;
                                let base_x =
                                    (local_x - vcx - this.camera.pan_x) / this.camera.zoom + vcx;
                                let base_y =
                                    (local_y - vcy - this.camera.pan_y) / this.camera.zoom + vcy;
                                this.camera.pan_x = local_x - vcx - (base_x - vcx) * new_zoom;
                                this.camera.pan_y = local_y - vcy - (base_y - vcy) * new_zoom;
                                this.camera.zoom = new_zoom;
                                cx.notify();
                            }))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, _window, _cx| {
                                    this.drag_last = Some(event.position);
                                    this.drag_moved = 0.0;
                                }),
                            )
                            .on_mouse_move(cx.listener(
                                |this, event: &MouseMoveEvent, _window, cx| {
                                    if event.pressed_button == Some(MouseButton::Left) {
                                        if let Some(last) = this.drag_last {
                                            let dx =
                                                f32::from(event.position.x) - f32::from(last.x);
                                            let dy =
                                                f32::from(event.position.y) - f32::from(last.y);
                                            this.drag_moved += (dx * dx + dy * dy).sqrt();
                                            this.camera.pan_x += dx;
                                            this.camera.pan_y += dy;
                                            this.drag_last = Some(event.position);
                                            cx.notify();
                                        }
                                    } else {
                                        let Some(bounds) = *this.bounds_cell.borrow() else {
                                            return;
                                        };
                                        let local = point(
                                            event.position.x - bounds.origin.x,
                                            event.position.y - bounds.origin.y,
                                        );
                                        let next = this.hit_test(local);
                                        if this.session.hover(next) {
                                            cx.notify();
                                        }
                                    }
                                },
                            ))
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|this, _event: &MouseUpEvent, _window, _cx| {
                                    this.drag_last = None;
                                }),
                            )
                            .child(canvas_el)
                            .children(no_relations_banner)
                            .children(overlay),
                    )
                    .child(inspector),
            )
            .child(timeline_strip)
            .child(status)
    }
}

// --- rail helpers ---------------------------------------------------------

fn rail_section(title: &str, palette: Palette, chips: Vec<AnyElement>) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_xs()
                .text_color(col(palette.muted, 1.0))
                .child(title.to_string()),
        )
        .children(chips)
        .into_any_element()
}

/// G8: the Gaia panel in the rail. An honest "Gaia no configurado"
/// state when the block is absent or unavailable; otherwise the last
/// run, cumulative counters, audit, quarantine and the bounded action
/// timeline grouped by run. Consistent with `theme.rs` (same text sizes
/// and palette roles as the rest of the rail).
fn gaia_rail_section(gaia: Option<&crate::gaia::GaiaValue>, palette: Palette) -> AnyElement {
    let mut rows: Vec<AnyElement> = Vec::new();

    match gaia {
        None => rows.push(gaia_row("Gaia no configurado", palette.ink2)),
        Some(g) if !g.is_available() => {
            rows.push(gaia_row("Gaia no configurado", palette.ink2));
            if let Some(reason) = g.reason.as_deref() {
                rows.push(gaia_row(reason, palette.muted));
            }
        }
        Some(g) => {
            // Last run.
            if let Some(last) = g.last_run.as_ref() {
                let mut line = last
                    .run_id
                    .clone()
                    .unwrap_or_else(|| "última corrida".into());
                if let Some(started) = last.started_at.as_deref() {
                    if let Some(ms) = crate::time::parse_instant_ms(started) {
                        line.push_str(&format!(" · {}", crate::gaia::format_action_ts(ms)));
                    }
                }
                rows.push(gaia_row(&format!("última: {line}"), palette.ink2));
                if let Some(actions) = last.actions {
                    rows.push(gaia_row(
                        &format!(
                            "{actions} acciones · {} ventanas",
                            last.window_count.unwrap_or(0)
                        ),
                        palette.muted,
                    ));
                }
            }
            // Cumulative counters.
            if let Some(c) = g.counters.as_ref() {
                rows.push(gaia_row(
                    &format!(
                        "acumulado: {} corridas · {} ops · {} cure",
                        c.runs.unwrap_or(0),
                        c.ops.unwrap_or(0),
                        c.cure_actions.unwrap_or(0)
                    ),
                    palette.ink2,
                ));
            }
            // Audit.
            if let Some(a) = g.audit.as_ref() {
                rows.push(gaia_row(
                    &format!(
                        "auditoría: {} dup · {} contradicción",
                        a.duplicates_removed.unwrap_or(0),
                        a.contradictions_detected.unwrap_or(0)
                    ),
                    palette.ink2,
                ));
            }
            // Quarantine.
            if let Some(q) = g.quarantine.as_ref() {
                rows.push(gaia_row(
                    &format!(
                        "cuarentena: {} registros · {} B",
                        q.records.unwrap_or(0),
                        q.bytes.unwrap_or(0)
                    ),
                    palette.ink2,
                ));
            }
            // Action timeline grouped by run (bounded display).
            let groups = g.runs_grouped();
            if !groups.is_empty() {
                rows.push(gaia_row("acciones", palette.muted));
                for group in groups.iter().take(8) {
                    let ops: Vec<&str> = group
                        .actions
                        .iter()
                        .filter_map(|a| a.op.as_deref())
                        .collect();
                    let ts = group
                        .actions
                        .first()
                        .map(|a| crate::gaia::format_action_ts(a.ts))
                        .unwrap_or_default();
                    let label = if group.run_id.is_empty() {
                        format!("• {ts}: {}", ops.join(", "))
                    } else {
                        format!("• {} ({}): {}", group.run_id, ts, ops.join(", "))
                    };
                    rows.push(gaia_row(&label, palette.ink2));
                }
            }
        }
    }

    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_xs()
                .text_color(col(palette.muted, 1.0))
                .child("Gaia"),
        )
        .children(rows)
        .into_any_element()
}

/// One compact text row of the Gaia panel.
fn gaia_row(text: &str, hex: u32) -> AnyElement {
    div()
        .text_xs()
        .text_color(col(hex, 1.0))
        .child(text.to_string())
        .into_any_element()
}

fn rail_active_layer(session: &ViewSession, layer: Layer) -> bool {
    let layers = &session.filter().layers;
    layers.is_empty() || layers.contains(&layer)
}

fn rail_active_kind(session: &ViewSession, kind: Kind) -> bool {
    let kinds = &session.filter().kinds;
    kinds.is_empty() || kinds.contains(&kind)
}

fn rail_active_state(session: &ViewSession, state: State) -> bool {
    let states = &session.filter().states;
    states.is_empty() || states.contains(&state)
}

/// A lightweight toggle chip (gpui-pre 0.3 has no button element; the
/// crate builds its own controls — GPUI-NOTES chrome is ordinary
/// elements). The listener is the `cx.listener(...)` shape gpui takes.
fn chip<L>(label: String, active: bool, palette: Palette, on_click: L) -> impl IntoElement
where
    L: 'static + Fn(&ClickEvent, &mut Window, &mut App),
{
    div()
        .id(format!("mb-chip-{label}"))
        .px_2()
        .py_1()
        .rounded_md()
        .text_xs()
        .bg(if active {
            col(palette.accent, 0.25)
        } else {
            col(palette.panel2, 1.0)
        })
        .border_1()
        .border_color(if active {
            col(palette.accent, 0.8)
        } else {
            col(palette.line, 1.0)
        })
        .text_color(if active {
            col(palette.ink, 1.0)
        } else {
            col(palette.muted, 1.0)
        })
        .on_click(on_click)
        .child(label)
}

fn step_button<L>(label: &'static str, palette: Palette, on_click: L) -> impl IntoElement
where
    L: 'static + Fn(&ClickEvent, &mut Window, &mut App),
{
    div()
        .id(format!("mb-step-{label}"))
        .px_1()
        .py_1()
        .rounded_sm()
        .text_xs()
        .bg(col(palette.panel2, 1.0))
        .border_1()
        .border_color(col(palette.line, 1.0))
        .text_color(col(palette.ink2, 1.0))
        .on_click(on_click)
        .child(label.to_string())
}

fn legend(palette: Palette) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_2()
        .children(Kind::ALL.iter().map(|kind| {
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(
                    div()
                        .w(px(8.))
                        .h(px(8.))
                        .rounded_full()
                        .bg(col(palette.kind_color(*kind), 1.0)),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(col(palette.muted, 1.0))
                        .child(kind.to_string()),
                )
        }))
}

/// The inspector payload panel: heading, content, metric bars,
/// provenance, validity window, incident-edge buttons (clicking one
/// selects the other endpoint) and tag chips.
fn inspector_panel(
    session: &ViewSession,
    palette: Palette,
    cx: &mut Context<MemoryView>,
) -> impl IntoElement {
    match session.inspector() {
        None => div()
            .text_xs()
            .text_color(col(palette.muted, 1.0))
            .child("ninguna memoria seleccionada")
            .into_any_element(),
        Some(data) => {
            let node = data.node;
            let mut el = div()
                .flex()
                .flex_col()
                .gap_2()
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(col(palette.ink, 1.0))
                        .child(node.title.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(col(palette.muted, 1.0))
                        .child(format!(
                            "{} · {} · {} · {}",
                            node.id, node.kind, node.layer, node.state
                        )),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(col(palette.ink2, 1.0))
                        // G5: render the record content as readable text,
                        // not raw markdown.
                        .child(crate::text::strip_markdown(&node.content)),
                );

            // Metric bars (salience, valence, confidence, trust).
            for (label, value, domain) in [
                ("saliencia", node.salience, (0.0, 1.0)),
                ("valencia", node.valence, (-1.0, 1.0)),
                ("confianza", node.confidence, (0.0, 1.0)),
            ] {
                el = el.child(metric_bar(label, value, domain, palette));
            }
            if let Some(trust) = node.trust {
                el = el.child(metric_bar("confianza fuente", trust, (0.0, 1.0), palette));
            }

            // Provenance + validity window.
            let mut provenance = format!("valid_from {}", node.valid_from);
            match &node.invalid_at {
                Some(at) => provenance.push_str(&format!(" → cerrada {at}")),
                None => provenance.push_str(" → vigente"),
            }
            if let Some(src) = &node.source_path {
                provenance.push_str(&format!("\n{src}"));
            }
            if let Some(via) = &node.recorded_via {
                provenance.push_str(&format!(" · vía {via}"));
            }
            el = el.child(
                div()
                    .text_xs()
                    .font_family("monospace")
                    .text_color(col(palette.muted, 1.0))
                    .child(provenance),
            );

            if !node.history.is_empty() {
                el = el.child(
                    div()
                        .text_xs()
                        .text_color(col(palette.muted, 1.0))
                        .child(format!("historial: {} entradas", node.history.len())),
                );
            }

            // Tag chips.
            if !node.tags.is_empty() {
                el = el.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .children(node.tags.iter().map(|t| {
                            div()
                                .px_1()
                                .rounded_sm()
                                .bg(col(palette.panel2, 1.0))
                                .text_xs()
                                .text_color(col(palette.ink2, 1.0))
                                .child(t.clone())
                        })),
                );
            }

            // Incident edges: clicking a row selects the other endpoint.
            if !data.related.is_empty() {
                el = el.child(
                    div()
                        .text_xs()
                        .text_color(col(palette.muted, 1.0))
                        .child("aristas incidentes"),
                );
                for related in data.related {
                    let other_id = related.other.id.clone();
                    let arrow = match related.direction {
                        crate::state::EdgeDirection::Outgoing => "→",
                        crate::state::EdgeDirection::Incoming => "←",
                    };
                    let window = if related.edge.invalid_at.is_some() {
                        format!(
                            "cerrada {}",
                            related.edge.invalid_at.as_deref().unwrap_or("?")
                        )
                    } else {
                        "vigente".to_string()
                    };
                    el = el.child(
                        div()
                            .id(format!("mb-edge-{}", related.edge.id))
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .border_1()
                            .border_color(col(palette.line, 1.0))
                            .text_xs()
                            .text_color(col(palette.ink2, 1.0))
                            .on_click(cx.listener(move |this, _: &ClickEvent, _w, cx| {
                                this.session.select(Some(other_id.clone()));
                                cx.notify();
                            }))
                            .child(format!(
                                "{arrow} {} · {} · w {:.2} · {window}",
                                related.edge.rel, related.other.id, related.edge.weight
                            )),
                    );
                }
            }
            el.into_any_element()
        }
    }
}

/// A 3 px metric bar (GPUI-NOTES §3: confidence/trust metrics with bar).
/// G5: the fill is a fraction of the track, so the bar lines up with the
/// number exactly (the old fixed-px fill did not track the track width).
fn metric_bar(label: &str, value: f32, domain: (f32, f32), palette: Palette) -> impl IntoElement {
    let t = crate::text::metric_fill_fraction(value, domain);
    let color = if label == "valencia" {
        if value >= 0.0 {
            palette.ok
        } else {
            palette.warn
        }
    } else {
        palette.accent
    };
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_xs()
                .text_color(col(palette.muted, 1.0))
                .child(format!("{label} {value:.2}")),
        )
        .child(
            div()
                .w_full()
                .h(px(3.))
                .rounded_full()
                .bg(col(palette.panel2, 1.0))
                .child(
                    div()
                        .h_full()
                        .w(DefiniteLength::Fraction(t))
                        .rounded_full()
                        .bg(col(color, 1.0)),
                ),
        )
}
