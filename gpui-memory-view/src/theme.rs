//! Theme tokens from `design/memory-view/GPUI-NOTES.md` §2.1 and the
//! mapping helpers the canvas paint layer consumes (GPUI-NOTES §3).
//!
//! Pure data — `0xRRGGBB` constants, no GPUI types. The view converts a
//! token to an `Hsla` with its own helper. Three token sets ship, one per
//! artboard:
//!
//! - [`Palette::observatory`] — artboard 01, dark ("observatorio en capas");
//! - [`Palette::cortex`] — artboard 02, light editorial ("corteza radial");
//! - [`Palette::graphite`] — artboard 03, dense graphite ("instrumento
//!   embebido").
//!
//! [`Palette::by_name`] resolves a theme name for the switcher and the
//! demo binary's `--theme` flag.

use crate::model::{Kind, State};

/// Node fill alpha over the canvas background: 18–20% (GPUI-NOTES §2.1).
pub fn node_fill_alpha() -> f32 {
    0.20
}

/// Salience at/above which a node gets the inner ring (§3): 0.85.
pub fn high_salience_threshold() -> f32 {
    0.85
}

/// Inner-ring inset below the node radius (§3): `r − 4.5`.
pub fn inner_ring_inset() -> f32 {
    4.5
}

/// Selection ring inset (§3): `r + 4.5`.
pub fn selection_ring_inset() -> f32 {
    4.5
}

/// Hover halo inset (§3): `r + 6`.
pub fn hover_halo_inset() -> f32 {
    6.0
}

/// How the paint layer should draw one node state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodePaint {
    /// Fill colour; `None` = hollow (superseded).
    pub fill: Option<u32>,
    /// Fill alpha (1.0 for the opaque flagged fill).
    pub fill_alpha: f32,
    /// Stroke colour.
    pub stroke: u32,
    pub stroke_width: f32,
    /// Dashed stroke (`4 3` for superseded, §3).
    pub dashed: bool,
}

/// `0xRRGGBB` → (r, g, b).
pub const fn hex_to_rgb8(hex: u32) -> (u8, u8, u8) {
    (((hex >> 16) & 0xff) as u8, ((hex >> 8) & 0xff) as u8, (hex & 0xff) as u8)
}

/// The full token set of one visual direction (GPUI-NOTES §2.1).
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub name: &'static str,
    pub background: u32,
    pub panel: u32,
    pub panel2: u32,
    pub line: u32,
    pub line_soft: u32,
    pub ink: u32,
    pub ink2: u32,
    pub muted: u32,
    pub accent: u32,
    pub semantic: u32,
    pub episodic: u32,
    pub procedural: u32,
    pub relational: u32,
    pub ok: u32,
    pub warn: u32,
    pub closed: u32,
    /// Flagged node fill: `#3a1e1b` dark / `#fbeceb` light (§3).
    pub flagged_fill: u32,
}

impl Palette {
    /// Artboard 01 — dark observatory.
    pub const fn observatory() -> Self {
        Self {
            name: "observatory",
            background: 0x0a1220,
            panel: 0x0d1728,
            panel2: 0x122036,
            line: 0x1f3250,
            line_soft: 0x16253c,
            ink: 0xe8eef8,
            ink2: 0xb7c6dc,
            muted: 0x90a2bc,
            accent: 0x63b3ff,
            semantic: 0x5aa9ff,
            episodic: 0xf0b24a,
            procedural: 0x4fd1a1,
            relational: 0xc08cff,
            ok: 0x4fd1a1,
            warn: 0xff8a7a,
            closed: 0x7d8ea9,
            flagged_fill: 0x3a1e1b,
        }
    }

    /// Artboard 02 — light cortex.
    pub const fn cortex() -> Self {
        Self {
            name: "cortex",
            background: 0xf6f0e3,
            panel: 0xfbf8f1,
            panel2: 0xefe8d8,
            line: 0xd9d0bd,
            line_soft: 0xe7dfcd,
            ink: 0x1e2430,
            ink2: 0x3d4656,
            muted: 0x68614f,
            accent: 0xb03a22,
            semantic: 0x2a62c4,
            episodic: 0xa1660a,
            procedural: 0x11705b,
            relational: 0x6d3fc0,
            ok: 0x11705b,
            warn: 0xb3261e,
            closed: 0x7d7668,
            flagged_fill: 0xfbeceb,
        }
    }

    /// Artboard 03 — graphite instrument.
    pub const fn graphite() -> Self {
        Self {
            name: "graphite",
            background: 0x15181d,
            panel: 0x1b1f25,
            panel2: 0x21262e,
            line: 0x323a46,
            line_soft: 0x262d37,
            ink: 0xeef1e6,
            ink2: 0xbcc4b6,
            muted: 0x8e988a,
            accent: 0xb8f06a,
            semantic: 0x7fb8ff,
            episodic: 0xffb454,
            procedural: 0x6fe0a8,
            relational: 0xd2a1ff,
            ok: 0x6fe0a8,
            warn: 0xff7b6b,
            closed: 0x8b93a1,
            // Dark set: the flagged fill stays the dark token (§3).
            flagged_fill: 0x3a1e1b,
        }
    }

    /// Every theme name the switcher and `--theme` accept, in artboard
    /// order.
    pub const NAMES: [&'static str; 3] = ["observatory", "cortex", "graphite"];

    /// Resolve a theme by name (case-sensitive, as the artboards spell
    /// them).
    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "observatory" => Some(Self::observatory()),
            "cortex" => Some(Self::cortex()),
            "graphite" => Some(Self::graphite()),
            _ => None,
        }
    }

    /// Kind → colour (the only hue axis on the canvas, §3).
    pub fn kind_color(self, kind: Kind) -> u32 {
        match kind {
            Kind::Semantic => self.semantic,
            Kind::Episodic => self.episodic,
            Kind::Procedural => self.procedural,
            Kind::Relational => self.relational,
        }
    }

    /// Full paint description for a node state (§3):
    /// current = kind fill @ 20% + solid 2 px kind stroke;
    /// superseded = hollow + dashed 2 px kind stroke;
    /// flagged = dedicated fill + solid 2 px warn stroke.
    pub fn node_paint(self, kind: Kind, state: State) -> NodePaint {
        let stroke = match state {
            State::Flagged => self.warn,
            _ => self.kind_color(kind),
        };
        match state {
            State::Current => NodePaint {
                fill: Some(self.kind_color(kind)),
                fill_alpha: node_fill_alpha(),
                stroke,
                stroke_width: 2.0,
                dashed: false,
            },
            State::Superseded => NodePaint {
                fill: None,
                fill_alpha: 0.0,
                stroke,
                stroke_width: 2.0,
                dashed: true,
            },
            State::Flagged => NodePaint {
                fill: Some(self.flagged_fill),
                fill_alpha: 1.0,
                stroke,
                stroke_width: 2.0,
                dashed: false,
            },
        }
    }

    /// Open edge: `closed` colour family, solid (§3).
    pub fn edge_open_stroke(self) -> u32 {
        self.closed
    }

    pub fn edge_width_open(self) -> f32 {
        1.3
    }

    /// Closed edge (`invalid_at` set): muted, dashed `3 4`, 60–70% opacity.
    pub fn edge_closed_stroke(self) -> u32 {
        self.muted
    }

    pub fn edge_width_closed(self) -> f32 {
        1.0
    }

    pub fn edge_closed_alpha(self) -> f32 {
        0.65
    }

    /// Dash pattern for an edge: `None` solid, `Some([3, 4])` closed.
    pub fn edge_dash(self, open: bool) -> Option<[f32; 2]> {
        if open {
            None
        } else {
            Some([3.0, 4.0])
        }
    }

    /// Edge incident to the selection: accent, 1.7–1.8 px (§3).
    pub fn selection_edge_stroke(self) -> u32 {
        self.accent
    }

    pub fn selection_edge_width(self) -> f32 {
        1.75
    }
}