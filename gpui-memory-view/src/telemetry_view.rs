//! The embeddable telemetry view: [`TelemetryView`], a plain GPUI entity
//! any host app can mount in a sized container, reading a
//! [`TelemetryModel`] (the parsed `rhizoma-usage-ledger/1` ledger).
//!
//! ```no_run
//! use gpui_kit::*;
//! use rhizoma_view::{TelemetryModel, TelemetryView};
//!
//! # fn mount(cx: &mut App, model: TelemetryModel) {
//! // The host owns the window; the view owns the header, the key
//! // numbers, the breakdown and the per-day series. Any container works:
//! let view = cx.new(|cx| TelemetryView::new(model, cx));
//! div().size_full().child(view);
//! # };
//! ```
//!
//! The view is read-only, like [`crate::view::MemoryView`]: it holds the
//! model plus a [`crate::theme::Palette`] as render inputs and paints
//! ordinary elements (no canvas) with the theme tokens — the same colors
//! as the memory view, so the two views sit side by side coherently.
//! Layout: a header with the schema id and the decision-gate verdict, a
//! row of key numbers (calls, days, p95, empty/degraded rates, malformed
//! lines), the kind/outcome breakdown, and a per-day bar series scaled to
//! the busiest day. It stays readable at small sizes: the numbers are the
//! content, the bars are the shape.

use gpui_kit::*;

use crate::telemetry::{LEDGER_SCHEMA_ID, TelemetryModel, TelemetryVerdict};
use crate::theme::Palette;

/// Tallest per-day bar (px); the busiest day fills it, others scale.
const BAR_MAX_HEIGHT: f32 = 64.0;
/// Tallest per-day bar for an empty day (px) — a stub, never zero height.
const BAR_MIN_HEIGHT: f32 = 2.0;
/// Per-day bar width (px).
const BAR_WIDTH: f32 = 14.0;

fn col(hex: u32, alpha: f32) -> Hsla {
    let Rgba { r, g, b, .. } = rgb(hex);
    Hsla::from(Rgba { r, g, b, a: alpha })
}

/// The verdict chip colour: accept = ok green, improve = warn,
/// insufficient = muted.
fn verdict_color(palette: Palette, verdict: TelemetryVerdict) -> u32 {
    match verdict {
        TelemetryVerdict::Accept => palette.ok,
        TelemetryVerdict::Improve => palette.warn,
        TelemetryVerdict::Insufficient => palette.muted,
    }
}

/// One key-number panel: a muted label over a monospace value.
fn stat(palette: Palette, label: &str, value: String) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .px_3()
        .py_2()
        .rounded_md()
        .bg(col(palette.panel2, 1.0))
        .border_1()
        .border_color(col(palette.line, 1.0))
        .child(
            div()
                .text_xs()
                .text_color(col(palette.muted, 1.0))
                .child(label.to_string()),
        )
        .child(
            div()
                .text_sm()
                .font_family("monospace")
                .text_color(col(palette.ink, 1.0))
                .child(value),
        )
}

/// One breakdown panel: a title over `name … count` rows.
fn breakdown_panel(palette: Palette, title: &str, rows: Vec<(String, usize)>) -> impl IntoElement {
    let mut panel = div()
        .flex()
        .flex_col()
        .gap_1()
        .p_3()
        .rounded_md()
        .bg(col(palette.panel, 0.95))
        .border_1()
        .border_color(col(palette.line, 1.0))
        .child(
            div()
                .text_xs()
                .text_color(col(palette.muted, 1.0))
                .child(title.to_string()),
        );
    if rows.is_empty() {
        panel = panel.child(
            div()
                .text_sm()
                .text_color(col(palette.muted, 1.0))
                .child("—".to_string()),
        );
    }
    for (name, count) in rows {
        panel = panel.child(
            div()
                .flex()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .text_sm()
                        .text_color(col(palette.ink2, 1.0))
                        .child(name),
                )
                .child(
                    div()
                        .text_sm()
                        .font_family("monospace")
                        .text_color(col(palette.ink, 1.0))
                        .child(count.to_string()),
                ),
        );
    }
    panel
}

/// The embeddable telemetry view. See the [module docs](self) for the
/// embedding snippet.
pub struct TelemetryView {
    model: TelemetryModel,
    palette: Palette,
}

impl TelemetryView {
    /// Build the view from a parsed ledger model. The host mounts it with
    /// `cx.new(|cx| TelemetryView::new(model, cx))`.
    pub fn new(model: TelemetryModel, _cx: &mut Context<Self>) -> Self {
        Self {
            model,
            palette: Palette::observatory(),
        }
    }

    /// Choose the theme token set (default: [`Palette::observatory`]).
    pub fn with_palette(mut self, palette: Palette) -> Self {
        self.palette = palette;
        self
    }

    pub fn model(&self) -> &TelemetryModel {
        &self.model
    }

    /// Swap the ledger (host refresh).
    pub fn replace_model(&mut self, model: TelemetryModel) {
        self.model = model;
    }
}

impl Render for TelemetryView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let palette = self.palette;
        let summary = self.model.summary();
        let verdict = summary.verdict();
        let verdict_color_hex = verdict_color(palette, verdict);

        let root = div()
            .id("rhizoma-telemetry-view")
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .overflow_y_scroll()
            .bg(col(palette.background, 1.0));

        // --- header: title, schema id, verdict chip -------------------
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_sm()
                            .text_color(col(palette.ink, 1.0))
                            .child("Telemetry"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_family("monospace")
                            .text_color(col(palette.muted, 1.0))
                            .child(LEDGER_SCHEMA_ID.to_string()),
                    ),
            )
            .child(
                div()
                    .px_2()
                    .py_1()
                    .rounded_full()
                    .bg(col(verdict_color_hex, 0.18))
                    .border_1()
                    .border_color(col(verdict_color_hex, 0.8))
                    .text_xs()
                    .text_color(col(verdict_color_hex, 1.0))
                    .child(verdict.to_string()),
            );

        // --- key numbers ----------------------------------------------
        let p95 = summary
            .p95_total_ms
            .map(|p95| format!("{p95:.0} ms"))
            .unwrap_or_else(|| "—".to_string());
        let day_range = summary
            .day_range
            .map(|(first, last)| format!("{} → {}", &first[5..], &last[5..]))
            .unwrap_or_else(|| "—".to_string());
        let key_numbers = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .child(stat(palette, "llamadas", summary.total_calls.to_string()))
            .child(stat(
                palette,
                "días",
                format!("{} ({day_range})", summary.days),
            ))
            .child(stat(palette, "p95 total", p95))
            .child(stat(
                palette,
                "vacías",
                format!("{:.1}%", summary.empty_rate * 100.0),
            ))
            .child(stat(
                palette,
                "degradadas",
                format!("{:.1}%", summary.degraded_rate * 100.0),
            ))
            .child(stat(
                palette,
                "líneas malformadas",
                self.model.malformed_lines().to_string(),
            ));

        // --- breakdown: kinds and outcomes -----------------------------
        let kind_rows: Vec<(String, usize)> = summary
            .counts_by_kind
            .iter()
            .map(|(kind, count)| (kind.to_string(), *count))
            .collect();
        let outcome_rows: Vec<(String, usize)> = summary
            .counts_by_outcome
            .iter()
            .map(|(outcome, count)| (outcome.to_string(), *count))
            .collect();
        let breakdown = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .child(breakdown_panel(palette, "por kind", kind_rows))
            .child(breakdown_panel(palette, "por outcome", outcome_rows));

        // --- per-day bar series ----------------------------------------
        let max_calls = summary.per_day.iter().map(|d| d.calls).max().unwrap_or(0);
        let bars: Vec<AnyElement> = summary
            .per_day
            .iter()
            .map(|day| {
                let height = if max_calls == 0 {
                    BAR_MIN_HEIGHT
                } else {
                    BAR_MIN_HEIGHT
                        + (BAR_MAX_HEIGHT - BAR_MIN_HEIGHT) * day.calls as f32 / max_calls as f32
                };
                let bar_color = if day.degraded > 0 {
                    palette.warn
                } else if day.empty > 0 {
                    palette.episodic
                } else {
                    palette.accent
                };
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .w(px(BAR_WIDTH))
                            .h(px(height))
                            .rounded_sm()
                            .bg(col(bar_color, 0.85)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_family("monospace")
                            .text_color(col(palette.muted, 1.0))
                            .child(format!("{}·{}", &day.day[5..], day.calls)),
                    )
                    .into_any_element()
            })
            .collect();
        let series = if summary.per_day.is_empty() {
            div()
                .text_sm()
                .text_color(col(palette.muted, 1.0))
                .child("Sin registros en el ledger".to_string())
                .into_any_element()
        } else {
            div()
                .flex()
                .items_end()
                .gap_1()
                .children(bars)
                .into_any_element()
        };
        let series_panel = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(col(palette.panel, 0.95))
            .border_1()
            .border_color(col(palette.line, 1.0))
            .child(
                div()
                    .text_xs()
                    .text_color(col(palette.muted, 1.0))
                    .child("llamadas por día (UTC) · acento ok · ámbar vacías · rojo degradadas")
                    .into_any_element(),
            )
            .child(series);

        // --- data-quality disclosure -----------------------------------
        let disclosure = if self.model.malformed_lines() > 0 || self.model.unparsed_payloads() > 0
        {
            Some(
                div()
                    .text_xs()
                    .text_color(col(palette.muted, 1.0))
                    .child(format!(
                        "{} líneas malformadas omitidas · {} payloads ilegibles · {} líneas leídas",
                        self.model.malformed_lines(),
                        self.model.unparsed_payloads(),
                        self.model.total_lines()
                    ))
                    .into_any_element(),
            )
        } else {
            None
        };

        let mut root = root
            .child(header.into_any_element())
            .child(key_numbers.into_any_element())
            .child(breakdown.into_any_element())
            .child(series_panel);
        if let Some(disclosure) = disclosure {
            root = root.child(disclosure);
        }
        root
    }
}