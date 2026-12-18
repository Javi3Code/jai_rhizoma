---
version: alpha
name: Rhizoma promo hero
description: >-
  Design-system contract for a 30-second, five-shot silent product hero
  rendered from a deterministic 1920x1080 web scene. Tokens and prose only;
  this document does not measure a render.
colors:
  bg: "#070B12"
  panel: "#0D1420"
  line: "#1C2839"
  ink: "#E8EEF7"
  muted: "#8B9BB0"
  dim: "#7385A0"
  primary: "#3EE6C4"
  teal: "#3EE6C4"
  blue: "#7AA2FF"
  amber: "#F6B73C"
  red: "#FF4D6D"
  violet: "#B48CFF"
typography:
  display:
    fontFamily: 'system-ui, sans-serif'
    fontSize: 128px
    fontWeight: 800
    lineHeight: "1.05"
  hero:
    fontFamily: 'system-ui, sans-serif'
    fontSize: 104px
    fontWeight: 760
    lineHeight: "1.02"
  title:
    fontFamily: 'system-ui, sans-serif'
    fontSize: 88px
    fontWeight: 780
    lineHeight: "1.1"
  big:
    fontFamily: 'ui-monospace, monospace'
    fontSize: 76px
    fontWeight: 800
    lineHeight: "1.1"
  headline:
    fontFamily: 'system-ui, sans-serif'
    fontSize: 60px
    fontWeight: 760
    lineHeight: "1.2"
  body:
    fontFamily: 'system-ui, sans-serif'
    fontSize: 34px
    fontWeight: 400
    lineHeight: "1.4"
  label:
    fontFamily: 'ui-monospace, monospace'
    fontSize: 29px
    fontWeight: 400
    lineHeight: "1.5"
rounded:
  chip: 14px
  card: 18px
  tile: 20px
  pill: 999px
spacing:
  safe-margin: 64px
  grid: 64px
  sm: 16px
  md: 32px
  lg: 64px
---

# Design-system contract — Rhizoma promo hero

## Declared universe and recipe stack

- **Universe (dominant):** Technological — terminal ground, data hue, structure
  hue, lattice, state-change accent; every moving element maps to a datum or a
  state. No accent universe is mixed.
- **Recipe stack:**
  - composition: `editorial-grid-lockup` — grid-first layout on a 64 px lattice;
    headline, kicker, rules and data blocks lock to declared margins.
  - typography: `kinetic-type-stagger` — staged arrivals (kicker → headline →
    query → seal → nodes → arrows → tail → terminal lines → counters → badges →
    closing lockup) with easeOut settles.
  - motion: `chart-race-sweep` — ordered data reveals: flow dots travel the
    semantic chain, terminal lines type on, benchmark counters count up, tiles
    enter in cascade. Parameter variation per shot, same order-as-motion idea.
  - motion (identity layer): the ambient rhizome root network — 13 seeded cubic
    paths that grow outward from a centre that owns no centre, plus data pulses
    travelling their length; seeded once (`20261218`), deterministic in `t`.
  - transition: `luminance-wipe` (S8 id `luminance-wipe`): a light band crosses
    the frame at each shot cut, paired with the crossfade that the shot exits on.
  - finishing: flat screen-emissive finishing — declared deviation: no
    `grain-vignette-halation` pass is applied, because the S8 border-band check
    (`SC-01`, 8 px band occupancy <= 0.005) requires the frame edge to stay the
    flat background token; grain or vignette at the edge would fail it.
  - sound: none — the brief requires a muted piece (`audio.cues = []`, no audio
    track in the MP4).

## Palette

Palette tokens in the `Name (#hex) for role` shape the spec consumes:

- Background (#070B12) for the backdrop of every shot and the border band
- Panel (#0D1420) for terminal window, benchmark tiles and node surfaces
- Line (#1C2839) for structural strokes and node outlines
- Ink (#E8EEF7) for headline and primary text
- Muted (#8B9BB0) for secondary text and captions
- Dim (#7385A0) for tertiary labels and terminal metadata
- Teal (#3EE6C4) for the brand wordmark, data accent and primary state (also declared as primary)
- Blue (#7AA2FF) for structure accent and the root glyph tips
- Amber (#F6B73C) for state changes and commands
- Red (#FF4D6D) for the miss seal ("0 resultados")
- Violet (#B48CFF) reserved palette accent, unused on this piece

Text pairs are declared in `video-spec.json` and measured by gate 2, never
claimed here.

## Type scale

- display — 128 px, closing wordmark
- hero — 104 px, opening headline
- title — 88 px, semantic-layer title
- big — 76 px, benchmark counters and 0-result seal
- headline — 60 px, benchmark title
- body — 34 px, section sub-lines and closing tagline
- label — 29 px floor, terminal lines, captions, badges, metadata

The static rule floor is ceil(0.026 * 1080) = 29 px; every text element in the
spec is at or above it. Large text (px >= 0.06 * 1080 = 64.8) takes the 3.0
contrast threshold, normal text the 4.5 one; both are measured by gate 2.

## Motion tokens

- easing vocabulary in the spec: easeOut (entrances), linear (flow dots, root
  pulses and counters); all within the S8 enum.
- speed ceiling: 24 px per frame (S8 maximum); every element declares <= 6 px
  per frame.
- transition budget: 15 frames per shot exit, below half of the shortest
  non-final shot (37 frames).
- identity layer: the root network is inset 64 px — the same safe margin the
  text obeys — masked radially so its strokes fade before the margin, and its
  gain is a declared piecewise function of `t` (0.8 hook, 0.4 semantic layer,
  0.2 terminal, 0.34 benchmark, 0.8 close) so data shots stay quiet.
- frame content is a pure function of `t = frame / fps`: no wall clock, no
  random source in the render path; the only randomness is a seeded LCG
  (`20261218`) evaluated once at load.

## What this contract does not cover

Composition balance, motion feel, legibility as experienced, and visual
quality are judgement observations recorded in `verdict.md`; no token here
measures them.
