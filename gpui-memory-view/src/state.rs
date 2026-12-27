//! Pure interaction session for the memory view (T43): the state the
//! canvas and the chrome panels consume, with no window and no GPUI
//! types. The view (`crate::view`, `ui` feature) owns a [`ViewSession`]
//! and repaints when it changes; hosts and tests drive the same public
//! API.
//!
//! Covers GPUI-NOTES §5–§6 as pure data:
//!
//! - filters and search ([`crate::model::Filter`] toggles route through
//!   the session);
//! - selection and hover (independent from focus and from each other);
//! - the display state (`populated` / `loading` / `nomatch` / `empty`),
//!   data-driven from the corpus and the filter, with an explicit
//!   override — the no-match state never erases the user's criteria;
//! - the inspector payload for the selected memory, including incident
//!   edges with direction (a hidden selection stays in the inspector);
//! - the timeline strip buckets (month cells covering the corpus's real
//!   domain, heat counts, closed
//!   months marked).

use std::rc::Rc;

use crate::layout::LayoutMode;
use crate::model::{Edge, Filter, Interaction, MemoryGraphModel, Node, VisibleCounts};

/// The module state of GPUI-NOTES §1/§6. `Populated` and `Empty` are
/// data-driven; `NoMatch` appears when the filter hides every node while
/// criteria are still set; `Loading` is a manual override (the host
/// signals it while reading the catalogue).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DisplayState {
    #[default]
    Populated,
    Loading,
    NoMatch,
    Empty,
}

/// Direction of an incident edge relative to the selected node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeDirection {
    /// The selection is the edge's `from` endpoint.
    Outgoing,
    /// The selection is the edge's `to` endpoint.
    Incoming,
}

/// One incident edge of the inspector, with the other endpoint resolved.
#[derive(Clone, Copy, Debug)]
pub struct RelatedEdge<'a> {
    pub edge: &'a Edge,
    pub direction: EdgeDirection,
    /// The endpoint the selection is not.
    pub other: &'a Node,
}

/// Everything the right inspector panel renders for the selected memory
/// (GPUI-NOTES §5): content, metric inputs on the node, provenance,
/// validity window and incident edges.
#[derive(Clone, Debug)]
pub struct InspectorData<'a> {
    pub node: &'a Node,
    /// Incident edges in the model's deterministic edge order.
    pub related: Vec<RelatedEdge<'a>>,
}

/// One month cell of the timeline strip.
#[derive(Clone, Debug, PartialEq)]
pub struct MonthCell {
    pub year: i32,
    /// 1–12.
    pub month: u32,
    /// Short display label, e.g. `sep 26`.
    pub label: String,
    /// Records created that month (heat input).
    pub count: usize,
    /// True when a validity window closes that month (`invalid_at` on a
    /// node or an edge): the cell is marked with `×` and a dashed outline.
    pub closed: bool,
}

/// The timeline strip payload: month cells starting at the earliest
/// created month of the corpus — 12 cells, or one more per month when the
/// corpus spans more than 12 months, so the strip always covers the real
/// domain (empty corpus → no cells; zeros are real zeros, never
/// fabricated).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timeline {
    pub months: Vec<MonthCell>,
}

const MONTH_NAMES: [&str; 12] = [
    "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic",
];

/// The pure state of one mounted view: corpus, filters, selection/hover,
/// layout mode and display state. Read-only w.r.t. the corpus — the view
/// never writes (GPUI-NOTES §1).
#[derive(Clone)]
pub struct ViewSession {
    model: Rc<MemoryGraphModel>,
    filter: Filter,
    interaction: Interaction,
    layout_mode: LayoutMode,
    state_override: Option<DisplayState>,
}

impl ViewSession {
    pub fn new(model: MemoryGraphModel) -> Self {
        Self {
            model: Rc::new(model),
            filter: Filter::default(),
            interaction: Interaction::default(),
            layout_mode: LayoutMode::default(),
            state_override: None,
        }
    }

    /// Build a session around an already-shared model (the view shares its
    /// `Rc` with the canvas paint closures).
    pub fn from_rc(model: Rc<MemoryGraphModel>) -> Self {
        Self {
            model,
            filter: Filter::default(),
            interaction: Interaction::default(),
            layout_mode: LayoutMode::default(),
            state_override: None,
        }
    }

    pub fn model(&self) -> &MemoryGraphModel {
        &self.model
    }

    pub fn model_rc(&self) -> &Rc<MemoryGraphModel> {
        &self.model
    }

    /// Swap the corpus (host refresh). Selection survives only when the
    /// selected id still exists; the camera reset is the view's job.
    pub fn replace_model(&mut self, model: MemoryGraphModel) {
        self.model = Rc::new(model);
        let gone = self
            .interaction
            .selected
            .as_deref()
            .map(|id| self.model.node(id).is_none())
            .unwrap_or(false);
        if gone {
            self.interaction.clear();
        }
    }

    pub fn filter(&self) -> &Filter {
        &self.filter
    }

    pub fn filter_mut(&mut self) -> &mut Filter {
        &mut self.filter
    }

    pub fn interaction(&self) -> &Interaction {
        &self.interaction
    }

    pub fn layout_mode(&self) -> LayoutMode {
        self.layout_mode
    }

    /// Switch layout; reports whether anything changed. The view resets
    /// its camera to the fitted default on a change (GPUI-NOTES §5:
    /// `fit` resets to viewBox 100%).
    pub fn set_layout_mode(&mut self, mode: LayoutMode) -> bool {
        if self.layout_mode == mode {
            return false;
        }
        self.layout_mode = mode;
        true
    }

    pub fn state_override(&self) -> Option<DisplayState> {
        self.state_override
    }

    /// Force (or release, with `None`) a display state — the loading
    /// state is driven by the host while it reads the catalogue.
    pub fn set_state_override(&mut self, state: Option<DisplayState>) {
        self.state_override = state;
    }

    /// The state the chrome renders (GPUI-NOTES §6). An explicit override
    /// wins; otherwise the corpus and the filter decide.
    pub fn display_state(&self) -> DisplayState {
        if let Some(state) = self.state_override {
            return state;
        }
        if self.model.nodes().is_empty() {
            return DisplayState::Empty;
        }
        if self.filter.visible_nodes(&self.model).is_empty() {
            return DisplayState::NoMatch;
        }
        DisplayState::Populated
    }

    pub fn visible_nodes(&self) -> Vec<&Node> {
        self.filter.visible_nodes(&self.model)
    }

    pub fn visible_edges(&self) -> Vec<&Edge> {
        self.filter.visible_edges(&self.model)
    }

    pub fn visible_counts(&self) -> VisibleCounts {
        self.filter.visible_counts(&self.model)
    }

    /// Toggle a layer in the rail filter; reports whether it changed.
    pub fn toggle_layer(&mut self, layer: crate::model::Layer) -> bool {
        self.filter.toggle_layer(layer)
    }

    /// Toggle a kind in the rail filter; reports whether it changed.
    pub fn toggle_kind(&mut self, kind: crate::model::Kind) -> bool {
        self.filter.toggle_kind(kind)
    }

    /// Toggle a state in the rail filter; reports whether it changed.
    pub fn toggle_state(&mut self, state: crate::model::State) -> bool {
        self.filter.toggle_state(state)
    }

    /// Set (or clear) the salience minimum; reports whether it changed.
    pub fn set_min_salience(&mut self, min: Option<f32>) -> bool {
        self.filter.set_min_salience(min)
    }

    /// Set (or clear) the search query; reports whether it changed.
    pub fn set_query(&mut self, query: Option<String>) -> bool {
        self.filter.set_query(query)
    }

    /// Reset every filter criterion (the explicit no-match reset).
    pub fn clear_filters(&mut self) {
        self.filter.clear();
    }

    /// Select a node; reports whether the selection changed.
    pub fn select(&mut self, id: Option<String>) -> bool {
        self.interaction.select(id)
    }

    /// Hover a node; reports whether the hover changed.
    pub fn hover(&mut self, id: Option<String>) -> bool {
        self.interaction.hover(id)
    }

    /// Clear selection and hover.
    pub fn clear_selection(&mut self) {
        self.interaction.clear();
    }

    /// The inspector payload for the selected memory — kept even when the
    /// selection is hidden by the filter (GPUI-NOTES §5). `None` when
    /// nothing is selected.
    pub fn inspector(&self) -> Option<InspectorData<'_>> {
        let selected = self.interaction.selected.as_deref()?;
        let node = self.model.node(selected)?;
        let mut related = Vec::new();
        for edge in self.model.edges() {
            let (direction, other_id) = if edge.from == selected {
                (EdgeDirection::Outgoing, edge.to.as_str())
            } else if edge.to == selected {
                (EdgeDirection::Incoming, edge.from.as_str())
            } else {
                continue;
            };
            // Validation guarantees both endpoints exist.
            let Some(other) = self.model.node(other_id) else {
                continue;
            };
            related.push(RelatedEdge {
                edge,
                direction,
                other,
            });
        }
        Some(InspectorData { node, related })
    }

    /// The timeline strip payload: month cells starting at the earliest
    /// created month — 12 cells for a corpus spanning 12 months or fewer,
    /// one more cell per month beyond that so the strip always shows the
    /// corpus's real domain (G1: a Dec 2025 – Dec 2026 corpus shows every
    /// month of it, never a truncated 1970 window). Records whose
    /// `created` does not parse as an instant contribute to no cell; a
    /// month is `closed` when a node or edge `invalid_at` falls in it.
    pub fn timeline(&self) -> Timeline {
        let mut start: Option<(i32, u32)> = None;
        let mut end: Option<(i32, u32)> = None;
        let mut counts: Vec<((i32, u32), usize)> = Vec::new();
        for node in self.model.nodes() {
            if let Some(key) = month_of(&node.created) {
                start = Some(start.map_or(key, |s: (i32, u32)| if key < s { key } else { s }));
                end = Some(end.map_or(key, |e: (i32, u32)| if key > e { key } else { e }));
                counts.push((key, 1));
            }
        }
        let Some(start) = start else {
            return Timeline::default();
        };
        let end = end.unwrap_or(start);

        // Closed months: any node or edge whose invalid_at falls in them.
        let mut closed: Vec<(i32, u32)> = Vec::new();
        for node in self.model.nodes() {
            if let Some(at) = node.invalid_at.as_deref().and_then(month_of) {
                closed.push(at);
            }
        }
        for edge in self.model.edges() {
            if let Some(at) = edge.invalid_at.as_deref().and_then(month_of) {
                closed.push(at);
            }
        }

        // The strip covers the real domain: at least 12 cells, one more
        // per month when the corpus spans more.
        let span = (end.0 as i64 * 12 + end.1 as i64) - (start.0 as i64 * 12 + start.1 as i64) + 1;
        let cells = 12.max(span as usize);

        let months = (0..cells)
            .map(|i| {
                let (year, month) = add_months(start, i as u32);
                let count = counts
                    .iter()
                    .filter(|((y, m), _)| (*y, *m) == (year, month))
                    .count();
                MonthCell {
                    label: format!("{} {y:02}", MONTH_NAMES[(month - 1) as usize], y = year),
                    year,
                    month,
                    count,
                    closed: closed.contains(&(year, month)),
                }
            })
            .collect();
        Timeline { months }
    }
}

/// Parse a record instant into its UTC `(year, month)` (G1): the instant
/// is read through [`crate::time`], so ISO-8601 strings and epoch
/// milliseconds alike contribute to their real month. Instants that do
/// not parse contribute to no cell.
fn month_of(s: &str) -> Option<(i32, u32)> {
    crate::time::month_of_ms(crate::time::parse_instant_ms(s)?)
}

/// The `i`-th month after `(year, month)`.
fn add_months(start: (i32, u32), i: u32) -> (i32, u32) {
    let total = start.0 as i64 * 12 + start.1 as i64 - 1 + i as i64;
    ((total / 12) as i32, (total % 12 + 1) as u32)
}
