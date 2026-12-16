//! Behavior tests for the theme tokens and their mapping helpers:
//! the two token sets of GPUI-NOTES §2.1 and the kind/layer/state/edge
//! mappings the canvas paint layer consumes. Pure — no window needed.

use jai_memory_view::model::{Kind, State};
use jai_memory_view::theme::*;

#[test]
fn observatory_dark_tokens() {
    let p = Palette::observatory();
    assert_eq!(p.background, 0x0a1220);
    assert_eq!(p.panel, 0x0d1728);
    assert_eq!(p.panel2, 0x122036);
    assert_eq!(p.line, 0x1f3250);
    assert_eq!(p.line_soft, 0x16253c);
    assert_eq!(p.ink, 0xe8eef8);
    assert_eq!(p.ink2, 0xb7c6dc);
    assert_eq!(p.muted, 0x90a2bc);
    assert_eq!(p.accent, 0x63b3ff);
    assert_eq!(p.semantic, 0x5aa9ff);
    assert_eq!(p.episodic, 0xf0b24a);
    assert_eq!(p.procedural, 0x4fd1a1);
    assert_eq!(p.relational, 0xc08cff);
    assert_eq!(p.ok, 0x4fd1a1);
    assert_eq!(p.warn, 0xff8a7a);
    assert_eq!(p.closed, 0x7d8ea9);
    assert_eq!(p.flagged_fill, 0x3a1e1b);
}

#[test]
fn cortex_light_tokens() {
    let p = Palette::cortex();
    assert_eq!(p.background, 0xf6f0e3);
    assert_eq!(p.panel, 0xfbf8f1);
    assert_eq!(p.panel2, 0xefe8d8);
    assert_eq!(p.line, 0xd9d0bd);
    assert_eq!(p.line_soft, 0xe7dfcd);
    assert_eq!(p.ink, 0x1e2430);
    assert_eq!(p.ink2, 0x3d4656);
    assert_eq!(p.muted, 0x68614f);
    assert_eq!(p.accent, 0xb03a22);
    assert_eq!(p.semantic, 0x2a62c4);
    assert_eq!(p.episodic, 0xa1660a);
    assert_eq!(p.procedural, 0x11705b);
    assert_eq!(p.relational, 0x6d3fc0);
    assert_eq!(p.ok, 0x11705b);
    assert_eq!(p.warn, 0xb3261e);
    assert_eq!(p.closed, 0x7d7668);
    assert_eq!(p.flagged_fill, 0xfbeceb);
}

#[test]
fn kind_colour_mapping() {
    let obs = Palette::observatory();
    assert_eq!(obs.kind_color(Kind::Semantic), 0x5aa9ff);
    assert_eq!(obs.kind_color(Kind::Episodic), 0xf0b24a);
    assert_eq!(obs.kind_color(Kind::Procedural), 0x4fd1a1);
    assert_eq!(obs.kind_color(Kind::Relational), 0xc08cff);

    let cor = Palette::cortex();
    assert_eq!(cor.kind_color(Kind::Semantic), 0x2a62c4);
    assert_eq!(cor.kind_color(Kind::Episodic), 0xa1660a);
    assert_eq!(cor.kind_color(Kind::Procedural), 0x11705b);
    assert_eq!(cor.kind_color(Kind::Relational), 0x6d3fc0);
}

#[test]
fn state_encodings() {
    let obs = Palette::observatory();
    let cor = Palette::cortex();

    // current: solid kind stroke, kind fill at 20% alpha.
    let paint = obs.node_paint(Kind::Semantic, State::Current);
    assert_eq!(paint.fill, Some(0x5aa9ff));
    assert!(approx(paint.fill_alpha, 0.20));
    assert_eq!(paint.stroke, 0x5aa9ff);
    assert!(approx(paint.stroke_width, 2.0));
    assert!(!paint.dashed);

    // superseded: hollow fill, dashed kind stroke.
    let paint = obs.node_paint(Kind::Episodic, State::Superseded);
    assert_eq!(paint.fill, None, "hollow");
    assert_eq!(paint.stroke, 0xf0b24a);
    assert!(paint.dashed);

    // flagged: dedicated fill, warn stroke.
    let paint = obs.node_paint(Kind::Procedural, State::Flagged);
    assert_eq!(paint.fill, Some(0x3a1e1b));
    assert!(approx(paint.fill_alpha, 1.0));
    assert_eq!(paint.stroke, 0xff8a7a);
    assert!(!paint.dashed);

    // The light theme keeps the same structure with its own tokens.
    let paint = cor.node_paint(Kind::Relational, State::Flagged);
    assert_eq!(paint.fill, Some(0xfbeceb));
    assert_eq!(paint.stroke, 0xb3261e);
    assert!(cor.node_paint(Kind::Semantic, State::Superseded).dashed);
    assert!(!cor.node_paint(Kind::Semantic, State::Current).dashed);
}

#[test]
fn edge_styles_open_vs_closed() {
    let obs = Palette::observatory();

    // Open edge: closed-colour family, 1.3 px, solid.
    assert_eq!(obs.edge_open_stroke(), 0x7d8ea9);
    assert!(approx(obs.edge_width_open(), 1.3));
    assert_eq!(obs.edge_dash(true), None);

    // Closed edge (invalid_at set): muted, 1 px, dashed 3 4, 65% opacity.
    assert_eq!(obs.edge_closed_stroke(), 0x90a2bc);
    assert!(approx(obs.edge_width_closed(), 1.0));
    assert_eq!(obs.edge_dash(false), Some([3.0, 4.0]));
    assert!(approx(obs.edge_closed_alpha(), 0.65));

    // Selection-incident edges use the accent.
    assert_eq!(obs.selection_edge_stroke(), 0x63b3ff);
    assert!(approx(obs.selection_edge_width(), 1.75));
}

#[test]
fn high_salience_inner_ring_threshold() {
    assert!(approx(high_salience_threshold(), 0.85));
    assert_eq!(inner_ring_inset(), 4.5);
}

#[test]
fn hex_helpers() {
    assert_eq!(hex_to_rgb8(0x0a1220), (0x0a, 0x12, 0x20));
    assert_eq!(hex_to_rgb8(0xf6f0e3), (0xf6, 0xf0, 0xe3));
    assert_eq!(hex_to_rgb8(0xffffff), (255, 255, 255));
}

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}
#[test]
fn graphite_tokens() {
    let p = Palette::graphite();
    assert_eq!(p.name, "graphite");
    assert_eq!(p.background, 0x15181d);
    assert_eq!(p.panel, 0x1b1f25);
    assert_eq!(p.panel2, 0x21262e);
    assert_eq!(p.line, 0x323a46);
    assert_eq!(p.line_soft, 0x262d37);
    assert_eq!(p.ink, 0xeef1e6);
    assert_eq!(p.ink2, 0xbcc4b6);
    assert_eq!(p.muted, 0x8e988a);
    assert_eq!(p.accent, 0xb8f06a);
    assert_eq!(p.semantic, 0x7fb8ff);
    assert_eq!(p.episodic, 0xffb454);
    assert_eq!(p.procedural, 0x6fe0a8);
    assert_eq!(p.relational, 0xd2a1ff);
    assert_eq!(p.ok, 0x6fe0a8);
    assert_eq!(p.warn, 0xff7b6b);
    assert_eq!(p.closed, 0x8b93a1);
    // Dark set: the flagged fill stays the dark token.
    assert_eq!(p.flagged_fill, 0x3a1e1b);
}

#[test]
fn palette_lookup_by_name() {
    assert_eq!(Palette::by_name("observatory").unwrap().name, "observatory");
    assert_eq!(Palette::by_name("cortex").unwrap().name, "cortex");
    assert_eq!(Palette::by_name("graphite").unwrap().name, "graphite");
    assert!(Palette::by_name("nope").is_none());
    assert!(Palette::by_name("").is_none());
}
