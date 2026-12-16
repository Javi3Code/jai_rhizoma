//! The embeddable GPUI view: [`MemoryView`], a plain GPUI entity any host
//! app can mount in a sized container.
//!
//! ```no_run
//! use gpui_kit::*;
//! use jai_memory_view::{MemoryGraphModel, MemoryView};
//!
//! # fn mount(cx: &mut App, model: MemoryGraphModel) {
//! // The host owns the window; the view owns header, canvas, legend and
//! // status bar. Any container works — panel, tab, docked pane:
//! let view = cx.new(|cx| MemoryView::new(model, cx));
//! div().size_full().child(view);
//! # };
//! ```
//!
//! The view is read-only (GPUI-NOTES §1: "the view never writes"): it holds
//! the [`MemoryGraphModel`] as a render input plus layout mode, camera and
//! selection state. Painting is native canvas (`canvas` + `paint_quad` +
//! [`PathBuilder`]); chrome panels are ordinary elements.
//!
//! Shipped interactions (T42 floor; the full GPUI-NOTES §5 set is T43):
//! click-select (hit radius `r + 12`), drag-pan, wheel-zoom about the
//! cursor clamped to 0.6×–2.4×, hover halo.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use gpui_kit::*;

use crate::layout::{self, Band, LayoutMode, Point as LayoutPoint, Viewport};
use crate::model::{Interaction, Kind, Layer, MemoryGraphModel};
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
struct ScreenGeometry {
    /// Node centres, canvas-local.
    positions: HashMap<String, Point<Pixels>>,
    /// Node radii in screen px.
    radii: HashMap<String, f32>,
    /// Design-space positions (for edge control points).
    design: HashMap<String, LayoutPoint>,
    transform: layout::Transform,
    camera: Camera,
    viewport: Viewport,
    /// design→screen scale for insets (rings, halos, glyphs).
    inset_scale: f32,
}

fn screen_geometry(
    model: &MemoryGraphModel,
    mode: LayoutMode,
    viewport: Viewport,
    camera: Camera,
) -> ScreenGeometry {
    let transform = layout::fit_transform(mode, viewport);
    let design = layout::layout_design(model, mode);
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
    pb.arc_to(point(r, r), px(0.0), false, true, point(center.x - r, center.y));
    pb.arc_to(point(r, r), px(0.0), false, true, point(center.x + r, center.y));
    pb
}

/// Paint one frame of the graph: background bands, edges (then nodes —
/// GPUI-NOTES §7 draw order), nodes with state encodings, selection/hover
/// chrome. `origin` shifts canvas-local coordinates into window space.
fn draw_graph(
    window: &mut Window,
    model: &MemoryGraphModel,
    mode: LayoutMode,
    viewport: Viewport,
    camera: Camera,
    selected: Option<&str>,
    hovered: Option<&str>,
    palette: Palette,
    origin: Point<Pixels>,
) {
    let mut geom = screen_geometry(model, mode, viewport, camera);
    for p in geom.positions.values_mut() {
        *p = point(p.x + origin.x, p.y + origin.y);
    }

    // Background.
    window.paint_quad(fill(
        Bounds::from_corners(
            point(px(0.0) + origin.x, px(0.0) + origin.y),
            point(px(viewport.width) + origin.x, px(viewport.height) + origin.y),
        ),
        col(palette.background, 1.0),
    ));

    // Layer bands (columns layout only).
    if mode == LayoutMode::LayerColumns {
        for layer in Layer::ALL {
            if let Some(Band {
                x, y, w, h, radius, ..
            }) = layout::layer_band(mode, layer)
            {
                let band_quad = quad(
                    Bounds::from_corners(
                        point(px(x) + origin.x, px(y) + origin.y),
                        point(px(x + w) + origin.x, px(y + h) + origin.y),
                    ),
                    Corners::all(px(radius)),
                    col(palette.panel, 0.35),
                    Edges::all(px(1.0)),
                    col(palette.line_soft, 1.0),
                    BorderStyle::Solid,
                );
                window.paint_quad(band_quad);
            }
        }
    }

    // Edges first, batched per edge (GPUI-NOTES §7).
    for edge in model.edges() {
        let (Some(&from_p), Some(&to_p)) = (geom.positions.get(&edge.from), geom.positions.get(&edge.to))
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
            (
                palette.edge_open_stroke(),
                palette.edge_width_open(),
                None,
            )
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
    }

    // Nodes on top.
    for node in model.nodes() {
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
        if node.state == crate::model::State::Superseded {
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
        if node.state == crate::model::State::Flagged {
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
    }
}

/// Append a full-circle subpath to an existing (stroke) builder.
fn circle_into(pb: &mut PathBuilder, center: Point<Pixels>, radius: f32) {
    let r = px(radius);
    pb.move_to(point(center.x + r, center.y));
    pb.arc_to(point(r, r), px(0.0), false, true, point(center.x - r, center.y));
    pb.arc_to(point(r, r), px(0.0), false, true, point(center.x + r, center.y));
}

/// The embeddable memory-graph view. See the [module docs](self) for the
/// embedding snippet.
pub struct MemoryView {
    model: Rc<MemoryGraphModel>,
    palette: Palette,
    layout_mode: LayoutMode,
    camera: Camera,
    interaction: Interaction,
    /// Canvas bounds in window space, published by prepaint for hit-testing.
    bounds_cell: Rc<RefCell<Option<Bounds<Pixels>>>>,
    drag_last: Option<Point<Pixels>>,
    drag_moved: f32,
}

impl MemoryView {
    /// Build the view from a validated model. The host mounts it with
    /// `cx.new(|cx| MemoryView::new(model, cx))`.
    pub fn new(model: MemoryGraphModel, _cx: &mut Context<Self>) -> Self {
        Self {
            model: Rc::new(model),
            palette: Palette::observatory(),
            layout_mode: LayoutMode::default(),
            camera: Camera::default(),
            interaction: Interaction::default(),
            bounds_cell: Rc::new(RefCell::new(None)),
            drag_last: None,
            drag_moved: 0.0,
        }
    }

    /// Choose the theme token set (default: [`Palette::observatory`]).
    pub fn with_palette(mut self, palette: Palette) -> Self {
        self.palette = palette;
        self
    }

    /// Choose the layout (default: [`LayoutMode::LayerColumns`]).
    pub fn with_layout_mode(mut self, mode: LayoutMode) -> Self {
        self.layout_mode = mode;
        self
    }

    pub fn selected_id(&self) -> Option<&str> {
        self.interaction.selected.as_deref()
    }

    pub fn select(&mut self, id: Option<String>) -> bool {
        self.interaction.select(id)
    }

    pub fn model(&self) -> &MemoryGraphModel {
        &self.model
    }

    fn viewport_from_bounds(bounds: Bounds<Pixels>) -> Viewport {
        Viewport {
            width: f32::from(bounds.size.width),
            height: f32::from(bounds.size.height),
        }
    }

    /// Hit-test a canvas-local position: nearest node within `r + 12`.
    fn hit_test(&self, local: Point<Pixels>) -> Option<String> {
        let bounds = self.bounds_cell.borrow();
        let bounds = bounds.as_ref()?;
        let viewport = Self::viewport_from_bounds(*bounds);
        let geom = screen_geometry(&self.model, self.layout_mode, viewport, self.camera);
        let mut best: Option<(String, f32)> = None;
        for node in self.model.nodes() {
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
}

impl Render for MemoryView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = self.palette;
        let model = self.model.clone();
        let mode = self.layout_mode;
        let camera = self.camera;
        let selected = self.interaction.selected.clone();
        let hovered = self.interaction.hovered.clone();
        let bounds_cell = self.bounds_cell.clone();
        let counts = self.model.status_counts();

        let selected_label = self
            .interaction
            .selected
            .as_deref()
            .and_then(|id| self.model.node(id))
            .map(|n| n.title.clone())
            .unwrap_or_else(|| "ninguna memoria seleccionada".to_string());

        let canvas_el = canvas(
            move |bounds, _, _| {
                *bounds_cell.borrow_mut() = Some(bounds);
            },
            move |bounds, (), window, _| {
                let viewport = Self::viewport_from_bounds(bounds);
                draw_graph(
                    window,
                    &model,
                    mode,
                    viewport,
                    camera,
                    selected.as_deref(),
                    hovered.as_deref(),
                    palette,
                    bounds.origin,
                );
            },
        )
        .absolute()
        .size_full();

        let legend = div()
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
            }));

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
            .child(legend);

        let mode_label = match mode {
            LayoutMode::LayerColumns => "columnas por capa",
            LayoutMode::RadialRings => "anillos radiales",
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

        div()
            .id("jai-memory-view")
            .size_full()
            .flex()
            .flex_col()
            .bg(col(palette.background, 1.0))
            .child(header)
            .child(
                div()
                    .id("jai-memory-view-canvas")
                    .flex_1()
                    .relative()
                    .overflow_hidden()
                    .on_click(cx.listener(
                        |this, event: &ClickEvent, _window, cx| {
                            // A drag that moved is a pan, not a selection.
                            if this.drag_moved > CLICK_SLOP {
                                return;
                            }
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
                            if this.interaction.select(next) {
                                cx.notify();
                            }
                        },
                    ))
                    .on_scroll(cx.listener(
                        |this, event: &ScrollEvent, _window, cx| {
                            let dy = match event.delta {
                                ScrollDelta::Pixels(p) => f32::from(p.y),
                                ScrollDelta::Lines(p) => p.y,
                            };
                            if dy == 0.0 {
                                return;
                            }
                            let factor = if dy < 0.0 { 1.1 } else { 1.0 / 1.1 };
                            let new_zoom = (this.camera.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
                            if (new_zoom - this.camera.zoom).abs() < 1e-6 {
                                return;
                            }
                            let Some(bounds) = *this.bounds_cell.borrow() else {
                                return;
                            };
                            // Keep the layout point under the cursor fixed.
                            let viewport = Self::viewport_from_bounds(bounds);
                            let local_x = f32::from(event.position.x) - f32::from(bounds.origin.x);
                            let local_y = f32::from(event.position.y) - f32::from(bounds.origin.y);
                            let vcx = viewport.width / 2.0;
                            let vcy = viewport.height / 2.0;
                            let base_x = (local_x - vcx - this.camera.pan_x) / this.camera.zoom + vcx;
                            let base_y = (local_y - vcy - this.camera.pan_y) / this.camera.zoom + vcy;
                            this.camera.pan_x = local_x - vcx - (base_x - vcx) * new_zoom;
                            this.camera.pan_y = local_y - vcy - (base_y - vcy) * new_zoom;
                            this.camera.zoom = new_zoom;
                            cx.notify();
                        },
                    ))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, event: &MouseDownEvent, _window, _cx| {
                            this.drag_last = Some(event.position);
                            this.drag_moved = 0.0;
                        }),
                    )
                    .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _window, cx| {
                        if event.pressed_button == Some(MouseButton::Left) {
                            if let Some(last) = this.drag_last {
                                let dx = f32::from(event.position.x) - f32::from(last.x);
                                let dy = f32::from(event.position.y) - f32::from(last.y);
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
                            if this.interaction.hover(next) {
                                cx.notify();
                            }
                        }
                    }))
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _event: &MouseUpEvent, _window, _cx| {
                            this.drag_last = None;
                        }),
                    )
                    .child(canvas_el),
            )
            .child(status)
    }
}