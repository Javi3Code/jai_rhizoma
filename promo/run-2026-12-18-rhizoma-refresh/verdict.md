# Verdict — Rhizoma promo hero (30 s), closure refresh

Run: `promo/run-2026-12-18-rhizoma-refresh/` (Rhizoma repository, `main` at `ebcf336`)
First line, missing gate: **gate 4 (`headless`) is `gate_unavailable`** — no pinned browser MCP
is registered for the video front; the local Playwright `chrome-headless-shell` 1255 used for
capture is not that MCP. Never folded into a pass.

Piece: Rhizoma promotional hero loop — 30 s at 30 fps = 900 frames, 1920x1080, silent (no audio
track), five shots.
Engine stack: scene source `promo/scene.html` (canvas-svg, deterministic `window.__renderAt(t)`)
captured frame by frame through `chrome-headless-shell` 1255 over CDP
(`promo/render/capture.mjs`), PNG sequence encoded to H.264/MP4 by the local
`promo/render/encode` binary (Swift `AVAssetWriter`, `promo/render/encode.swift`). No installs,
no network in the render path, no paid calls.

## Checks executed

### Gate 1 — contract (script)

- Command: `npx -y @google/design.md@0.4.0 lint promo/run-2026-12-18-rhizoma-refresh/DESIGN.md`
- Observed: exit 0, `summary: {errors: 0, warnings: 0, infos: 1}`, single info `token-summary`
  ("12 colors, 7 typography scales, 4 rounding levels, 5 spacing tokens").
  Raw record: `gates/gate-1.json`, status `pass`.

### Gate 2 — spec/timing (script)

- Command: `node design/video/scripts/studio-spec.mjs promo/run-2026-12-18-rhizoma-refresh/video-spec.json --json`
  (run from the `ai_suite` workspace root, absolute spec path).
- Observed: exit 0, `ok: true`, `errors: []`, 10 checks pass, 59 declared elements over 5 shots.
  Raw record: `gates/gate-2.json`, status `pass`.
- Checks: `spec-schema`, `shots-ids-unique`, `shots-coverage` (5 shots, 900 frames),
  `audio-cues` (0 cues), `elements-safe-area`, `text-min-size`, `element-colours`,
  `motion-declaration`, `transitions`, `text-contrast`.

### Gate 3 — media/runtime (script)

- Command: `python3 design/video/scripts/studio-gates.py --spec promo/run-2026-12-18-rhizoma-refresh/video-spec.json --run promo/run-2026-12-18-rhizoma-refresh --json`
  (run from the `ai_suite` workspace root, absolute paths).
- Observed: exit 0, status `pass`, 10 checks pass. Raw record: `gates/gate-3.json`.
- MP4 probe: duration 30.0 s (threshold ±1 frame of 30.000 s); size 1920x1080 (matches spec);
  video track present; codec `avc1`; fps 30.0 (threshold ±0.5 fps of 30); audio track
  `skipped: no cues declared` (threshold: audio track present when cues exist; the delivered MP4
  has no audio track, matching the brief).
- Frame count on disk: 900 == `lengthFrames`.
- Sampled-frame content (gate 3's fixed set: 0, 450, 899 plus each shot's middle 97, 307, 540,
  742, 862):

  | frame | shot | non_bg ratio | border occ | lum min | lum max |
  |---:|---|---:|---:|---:|---:|
  | 0 | A | 0.05219 | 0.0 | 0.00303 | 0.85020 |
  | 97 | A | 0.10786 | 0.0 | 0.00235 | 0.85020 |
  | 307 | B | 0.13020 | 0.0 | 0.00303 | 0.85020 |
  | 450 | C | 0.03784 | 0.0 | 0.00180 | 0.85020 |
  | 540 | C | 0.05215 | 0.0 | 0.00180 | 0.85020 |
  | 742 | D | 0.17235 | 0.0 | 0.00303 | 0.85020 |
  | 862 | E | 0.06219 | 0.0 | 0.00303 | 0.85020 |
  | 899 | E | 0.06279 | 0.0 | 0.00303 | 0.85020 |

  Thresholds: non-background ratio >= 0.002 (empty frame), border occupancy <= 0.005. Minimum
  non-background ratio 0.03784 (frame 450); border occupancy 0.0 on all 8 sampled frames.
- Audio file: `skipped: no cues declared` (pass, no audio artifact required for a silent spec).
- Media artifacts measured: 3 (MP4, 900-frame sequence, frame samples).

### Gate 4 — live/headless (headless, conditional)

- Record: `gates/gate-4.json`, status `gate_unavailable`. Command recorded:
  `keyframe contrast, bounds and console checks through the pinned browser MCP`. The engine is
  web-based (canvas-svg) but no pinned browser MCP is registered for the front; the Playwright
  Chromium used for capture is not that MCP. Never folded into a pass.

### Gateway (design-full) checks

- `python3 .agents/skills/design-full/scripts/refresh_capability_index.py --check` → exit 0,
  `ok: design/.agents/skills/design-master/assets/capability-index.md is current (7 capabilities,
  8 suite capabilities)`; raw output in `gates/gateway-index.json`.
- `python3 .agents/skills/design-full/scripts/compose_stack.py --self-check` → exit 0,
  `passed: 3, failed: 0`.
- `python3 .agents/skills/design-full/scripts/compose_stack.py --check --declaration
  promo/run-2026-12-18-rhizoma-refresh/stack-declaration.json` → **exit 1, `E_UNRESOLVED_AXIS`**:
  `declared path does not exist: design/video/runs/2026-12-18-rhizoma-promo-refresh/verdict.md`.
  Reason: the gateway composer requires the deliverable path inside the front's write surface
  (`design/video/`), while this task bounds writes to `promo/` in the Rhizoma repository. The
  stack's other axes resolve (front `video`, skills, 6 refs, 7 roles, 4 gates); the deliverable
  axis stays unresolved and the run record therefore lives under `promo/` instead of
  `design/video/runs/`. Raw output: `gates/gateway-compose_stack.raw.txt`.

### Render

- Capture command: `node promo/render/capture.mjs promo/run-2026-12-18-rhizoma-refresh/render/frames --all --fps 30`
  — exit 0, 900 PNG frames (`frame-0000.png` … `frame-0899.png`), wall 1 m 41 s.
  Receipt: `render/capture-receipt.json` (`chrome-headless-shell` HeadlessChrome/159.0.8154.6).
- Encode command: `promo/render/encode promo/run-2026-12-18-rhizoma-refresh/render/frames 30 promo/run-2026-12-18-rhizoma-refresh/render/piece.mp4 1920 1080`
  — exit 0, `OK … frames=900 fps=30 1920x1080`, wall 9.6 s, 7,995,088 bytes, sha256
  `af07e0966c4a01d063f839c43b922ff1f3f0c7464ae05298134df3b3f0bff3ce`; byte-identical copy at
  `promo/piece.mp4`.
- DOM probe: `node promo/render/probe.mjs` → 0 page errors, 0 text elements whose content box
  exceeds its element box, 0 safe-area violations across the five shots.
- Determinism spot check (recapture frames 0, 450, 899 in a fresh browser session):
  frame 0 byte-identical; frame 450 differs on 32 px with max channel delta 1/255; frame 899
  differs on 52 px with max channel delta 1/255 (subpixel antialiasing, no content change).

## Corrections made in this round (one finding per fix)

1. **Brand (content).** Chrome brand, semantic-layer title, terminal window title and closing
   wordmark said `JAI Context Retrieval` / `jai-context-retrieval`; now `RHIZOMA` / `Rhizoma`
   with the root glyph, and the terminal title reads `smart_search — rhizoma`.
2. **Stale numbers (content).** Benchmark sub-line `1.628 tests` → `2521 tests · 197 subtests`
   (`README.md` T8 verification record); mutation instrument `0.583 / 0.333` → `1.0 / 0.917`
   re-measured after the harness fix (`bench/README.md`); env guard chip and terminal scope line
   now name `RHIZOMA_LOCAL_ONLY`; badges gain `CLI rhiz`.
3. **SC-01, rendered overflow in scene D.** With six badges the row measured `scrollWidth` 1829
   against a 1680 box, pushing the last badge past the 64 px safe margin. Fix: five badges
   (`MCP server`, `Plugin Pi`, `CLI rhiz`, `Telemetría opt-in`, `NaN sin costo`). New measured
   value from `probe.mjs`: no element with `scrollWidth > clientWidth` in any shot (the only
   remaining entries are vertical line-height descenders with equal width).
4. **SC-02 legibility, scene B node labels.** `z-score · margen` and `weighted · rrf` overflowed
   the 274 px nodes inherited from round 2. Fix: arrows 60 → 44 px, nodes 274 → 301 px; measured
   text boxes now 279 px inside a 301 px node (inner 285 px), no wrapped or clipped label.
5. **Identity layer.** New ambient root network (`#roots`): 13 seeded cubic paths + node dots +
   travelling pulses, inset 64 px (the same safe margin the text obeys) with a radial mask, gain
   piecewise in `t`. Deterministic (LCG seed `20261218`, no wall clock) and fades to 0 by 29.8 s
   so the loop seam carries no jump.
6. **Loop seam.** Re-verified: frame 0 non-background ratio 0.05219, frame 899 luminance max
   0.85 — the hook is visible at frame 0 and the closing lockup holds to the last frame.

## Results (measured)

Gate 1: errors 0, warnings 0, infos 1. Gate 2: `ok: true`, 10 checks, 0 errors. Gate 3: `pass`,
10 checks over 900 PNG frames and a 30.0 s / 1920x1080 / 30.0 fps / `avc1` / no-audio-track MP4;
sampled non-background min 0.03784; border occupancy 0.0 on all 8 sampled frames. Gate 4:
`gate_unavailable`. A gate number is not a quality claim.

## Observations (judgement, never blocking)

- **Composition.** Shot A centres kicker, headline, query chip, red seal and note on the vertical
  axis over a growing root network; shot B locks the glyph + wordmark to the 120 px left margin
  with five equal nodes on one row and six chips in two rows of three; shot C is a centred
  1560x700 terminal; shot D is a four-tile row, four instrument cards and one badge row; shot E
  is a centred wordmark + glyph lockup with three support lines.
- **Motion.** Root network grows for the first ~4 s of the hook and pulses travel its paths
  continuously; shot B chain dots and border pulse travel left to right; shot C types line by
  line with the block cursor at the typed edge; shot D counters tick and badges cascade; the
  close settles and holds.
- **Legibility in inspected frames** (0, 155, 378, 420, 642, 816, 894): the smallest text is the
  29 px terminal/caption/badge tier on the `#070b12` ground; the root layer sits under the
  translucent panels and reads as texture at gains <= 0.4.
- **Universe coherence.** Palette, monospace data, teal data accent and grid-first layout hold
  across all five shots; the root glyph and root layer carry the same teal/blue pair.
- **Not claimed.** Finishing is flat screen-emissive (no grain/vignette/halation pass);
  transitions are the luminance-wipe band paired with opacity crossfades; no audio exists.

## Blind spots

- Gate 4 (`headless`): `gate_unavailable` — no pinned browser MCP registered.
- Gateway deliverable axis: `E_UNRESOLVED_AXIS` — the deliverable lives outside the front's
  write surface by the task's `promo/` constraint; no resolved stack json or emitted agent was
  produced, so `emit_agent.py --check` did not run.
- Sampled frames only (8 of 900); frames outside the sampled set, motion in flight and
  transition fidelity are unmeasured by gates.
- The ambient root layer is a decorative SVG background. It carries no text and is not declared
  as a spec element; gate 2 does not measure its stroke motion, and gate 3 only measures its
  contribution to the sampled pixel ratios.
- Contrast is measured from declared token pairs; mixed-colour spans inside one text element
  (e.g. the teal `Rhizoma` title wordmark over ink glyph, or teal keywords inside terminal
  lines) are not measured as separate pairs in the gate.
- Glyph metrics are not re-checked per frame: element boxes in `video-spec.json` were measured
  once via DOM `getBoundingClientRect` at the settled probe time of each shot.
- No audio exists, so audio-level and cue-onset checks are skipped by design.
- Determinism is confirmed by spot check on 3 frames, not all 900; 2 of 3 showed subpixel
  antialiasing differences of 1/255 on <= 52 pixels.
- Gate 1 is a vocabulary check of `DESIGN.md`; it does not verify the build consumed the tokens.
- Visual quality, motion feel and the fit of the brand identity to the product are judgement
  observations, not gate results.

## Files in this run

- `brief.md`, `DESIGN.md`, `storyboard.md`, `video-spec.json`, `verdict.md`,
  `stack-declaration.json`
- `render/capture-receipt.json`, `render/piece.mp4`, `render/frames/frame-0000.png` …
  `frame-0899.png`
- `gates/gate-1.json`, `gates/gate-2.json`, `gates/gate-3.json`, `gates/gate-4.json`,
  `gates/gateway-index.json`, `gates/gateway-compose_stack.json`,
  `gates/gateway-compose_stack.raw.txt`
- Scene source and pipeline edited under `promo/`: `promo/scene.html`, `promo/render/capture.mjs`,
  `promo/render/probe.mjs` (new), `promo/storyboard.md`, `promo/piece.mp4`, `promo/stills/*.png`.
