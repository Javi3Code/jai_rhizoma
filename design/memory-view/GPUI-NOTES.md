# Memory Brain — GPUI implementation notes

Implementation-facing companion to the three artboards in this folder. The production target is a
Rust GPUI view (`<MemoryBrainView/>`) drawn with native canvas painting (`gpaint`-style paths, arcs,
text) — **no webview, no HTML renderer, no external assets**. Each artboard is a specification of
one visual direction for the same seeded corpus (16 nodes, 15 edges).

Artboards:
- `01-observatorio-en-capas.html` — dark, **layer-column** layout (X = layer, Y = salience).
- `02-corteza-radial.html` — light, **radial ring** layout (ring = layer, angle = kind).
- `03-instrumento-embebido.html` — graphite, **swimlane × time** layout inside a host dock.

All three share one data contract, one interaction model and one split between canvas-painted
surfaces and ordinary widget panels.

---

## 1. Module contract

```text
<MemoryBrainView
  theme   = "observatory" | "cortex" | "graphite"   // token sets below (maps to 01 / 02 / 03)
  compact = false                                    // true collapses the left rail
  scope   = { project, agent, user, visibility }     // shown in rail + inspector; filtering happens upstream
  mode    = "populated" | "loading" | "nomatch" | "empty"
  on_select(node_id)                                 // selection changed
/>
```

- Embedding: the module owns its header strip, rail, canvas, inspector, timeline strip and status
  bar; the host owns the outer window/tab/panel chrome (see 03, left `hostpane`). No host CSS is
  required: every colour is a token below, exposed as theme hooks `--mb-bg`, `--mb-panel`,
  `--mb-panel-2`, `--mb-line`, `--mb-ink`, `--mb-ink-2`, `--mb-muted`, `--mb-accent`,
  `--mb-semantic`, `--mb-episodic`, `--mb-procedural`, `--mb-relational`, `--mb-ok`, `--mb-warn`,
  `--mb-closed`, `--mb-radius`, `--mb-font`, `--mb-mono`.
- Read-only: the view never writes. All counts in the status bar are render inputs from the host
  (`nodes`, `edges`, `conflicts`, `invalidated`, `flagged`, `local_only`).

### Data contract (fields the artboards actually consume)

```text
Node  { id, kind: semantic|episodic|procedural|relational,
        layer: L0|L1|L2|L3|L4|L5, state: current|superseded|flagged,
        title, content, salience 0..1, valence -1..1, confidence 0..1, trust 0..1,
        valid_from, invalid_at?, created, source_path, hash, ingested_at,
        recorded_via, history, tags[] }
Edge  { id, from, to, rel, weight 0..1, valid_from, invalid_at?, verdict? }
Scope { project, agent, user, visibility }
Layers L0 working · L1 short_term · L2 long_term · L3 knowledge · L4 episodic · L5 relational
```

`invalid_at = null` means the window is open ("vigente"). `state=superseded` is a node whose own
validity window is closed; `flagged` is a candidate parked for human review; the `verdict` on an
edge is the closed `contradiction.decide` vocabulary (`temporal_change` in the seed).

---

## 2. Design tokens

### 2.1 Colour

| Token | 01 Observatorio (dark) | 02 Corteza (light) | 03 Instrumento (graphite) |
| --- | --- | --- | --- |
| background | `#0a1220` | `#f6f0e3` (rail `#fbf8f1`) | `#15181d` (host `#101317`) |
| panel / panel-2 | `#0d1728` / `#122036` | `#fbf8f1` / `#efe8d8` | `#1b1f25` / `#21262e` |
| line / line-soft | `#1f3250` / `#16253c` | `#d9d0bd` / `#e7dfcd` | `#323a46` / `#262d37` |
| ink / ink-2 / muted | `#e8eef8` / `#b7c6dc` / `#90a2bc` | `#1e2430` / `#3d4656` / `#68614f` | `#eef1e6` / `#bcc4b6` / `#8e988a` |
| accent | `#63b3ff` | `#b03a22` | `#b8f06a` |
| semantic | `#5aa9ff` | `#2a62c4` | `#7fb8ff` |
| episodic | `#f0b24a` | `#a1660a` | `#ffb454` |
| procedural | `#4fd1a1` | `#11705b` | `#6fe0a8` |
| relational | `#c08cff` | `#6d3fc0` | `#d2a1ff` |
| ok / warn / closed | `#4fd1a1` / `#ff8a7a` / `#7d8ea9` | `#11705b` / `#b3261e` / `#7d7668` | `#6fe0a8` / `#ff7b6b` / `#8b93a1` |

Node fills are the kind colour at 18–20 % alpha over the canvas background with a 2 px solid
stroke in the kind colour. Panel backgrounds of floating chrome use the panel colour at 92–95 %
alpha.

### 2.2 Type

- UI sans: `-apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif`; 02 headings use
  `Georgia, "Iowan Old Style", "Times New Roman", serif`.
- Mono (ids, dates, relations, provenance, counts): `ui-monospace, "SF Mono", Menlo, Consolas, monospace`.
- Scale (px): micro 9–10 · label 10.5–11.5 · body 12–12.5 · inspector heading 14.5–16 · 02 editorial
  heading 19–20. Line-height 1.3 headings, 1.45–1.6 body. Node id labels: 9 px mono (8.5 px in 02/03),
  centred under the node; edge labels 9–9.5 px mono with a 3.5 px canvas-coloured halo
  (`paint-order: stroke`) so they stay legible over edges.

### 2.3 Spacing, radius, focus, motion

- Spacing scale: 2, 4, 6, 8, 10, 12, 14, 16, 20, 24 px. Side panels are 12–14 px padded; list rows
  sit at 2–3 px vertical gap.
- Panel widths at 1440×900: rail 248 (01) / 236 (02) / 176 (03); inspector 332 / 340 / 300; header
  44 / 48 (module) / 42; timeline strip 72 / 76 / 46; status bar 28 / 28 / 24; canvas toolbar/hint
  30–36.
- Radii: 4–6 px controls and chips, 8–12 px floating cards, 20 px pills (02).
- Focus: 2 px accent outline, 2 px offset, 3–4 px radius. SVG nodes use a dashed `focusring`
  circle (radius + 9, accent stroke, 2 px dash `2 3`) instead of outline. Focus is distinct from
  selection (selection ring is solid, radius + 4–6).
- Motion: only state changes — hover `stroke-width`/halo opacity 120 ms; loading spinner rings
  (1.1–1.2 s linear) and skeleton pulse (1.4–1.5 s ease-in-out). Under `prefers-reduced-motion:
  reduce` all animation is dropped; loading shows the static skeleton (the information is the same).
  No layout animation; zoom/selection is immediate.

---

## 3. Visual encodings (shared by all three directions)

| Property | Encoding |
| --- | --- |
| kind | node colour (table above); kind legend always visible; lane/ring/sector grouping reinforces it |
| layer | position: column (01), concentric ring (02), row label + band (03); rail toggles filter visibility |
| salience | node radius `r = 8 + salience × 11` px (01), `6.5 + salience × 9` (02), `6.5 + salience × 9.5` (03); salience ≥ 0.85 gets an inner ring at `r − 4.5` (1 px, 70 % opacity) |
| valence | inspector metric only (positive = ok colour, negative = warn colour); no node hue shift |
| confidence / trust | inspector metrics with 3 px bar; no canvas encoding |
| state current | solid 2 px stroke, fill = kind @ 20 % |
| state superseded | hollow fill, **dashed stroke** (`4 3`), `×` glyph inside at `min(10, r)` px, node id dimmed |
| state flagged | fill `#3a1e1b` (dark) / `#fbeceb` (light), warn stroke 2 px, `?` glyph inside, warn triangle above the node (01/03) or `!` inside (02) |
| selected | solid accent ring at `r + 4.5`, title callout chip offset 16 px right/left of the node |
| hover | halo circle (`r + 6`, kind colour, 14–22 % opacity) intensifies; tooltip with title, id, kind, layer, state, salience/valence/confidence |
| edge open | 1.15–1.3 px stroke (`closed` colour family), arrowhead at target, quadratic Bézier |
| edge closed (`invalid_at`) | 1 px dashed `3 4` / `4 4`, muted colour, muted arrowhead, 60–70 % opacity |
| edge incident to selection | accent stroke 1.7–1.8 px, accent arrowhead, label `rel · dd mon → dd mon | vigente` at the curve midpoint; labels alternate a 12 px vertical offset to avoid stacking |
| edge weight | colour swatch `w 0.92` in the inspector; canvas width may scale `1.0 + weight × 0.5` if desired (artboards keep width constant so state reads first) |
| bitemporal | only `invalid_at` changes edge styling; `valid_from` is shown in labels/inspector, never styled differently |

Arrow geometry: trim the Bézier by `r_from + 2` at the start and `r_to + 7` at the end so the
marker tip lands outside the target circle.

---

## 4. Layout algorithms (deterministic, no simulation)

Compute positions **once** per `(dataset content hash, layout id, viewport size)`, sort with explicit
tie-breakers, store in a flat `Vec<Pos>`; never seed an RNG.

### 01 — layer columns (viewBox 860 × 604)
- Columns: `L0 104, L1 232, L2 360, L3 488, L4 616, L5 744`; band `x−58`, `y 34`, `116 × 540`, rx 10.
- Per layer: sort by `salience` desc, `id` asc. `i` of `n`: `y = 96 + i × 410 / (n − 1)`
  (`n = 1 → y = 300`). Radius from salience.
- Edge control: forward (`dx ≥ 14`) `(mid_x, mid_y − 16)`; backward `(mid_x, mid_y + 60)`;
  same column `(mid_x + 54, mid_y)`. Quadratic curve through the control point.
- Chrome: legend as a 30 px horizontal strip under the toolbar; zoom stack top-right; minimap
  docked in the bottom strip (no overlay over nodes).

### 02 — radial rings (viewBox 824 × 690, centre 412, 352)
- Ring radius: `L0 58, L1 100, L2 148, L3 196, L4 240, L5 282`.
- Per layer: sort by kind order `semantic, episodic, procedural, relational` then `id`; `i` of `n`:
  `angle = (−90° + layerIndex × 17°) + i × 360°/n`; `r = ring(layer) + (0.5 − salience) × 6`.
- Edge control pulled to the centre: `ctrl = mid + (centre − mid) × 0.36`.
- Ring labels sit on the left horizontal at 188° (`ring ←` reading order, anchored at the ring).
- Host chrome: window bar (traffic dots, host title, compact toggle) + module header row.

### 03 — kind swimlanes × record date (viewBox 664 × 758)
- Row centres: `semantic 140, episodic 290, procedural 440, relational 590`; bands at `y−62`,
  `648 × 124`; row label top-left of the band, count at `x 598` (clear of the zoom chrome).
- Per kind: sort by `created` asc, `id` asc. `x = 64 + clamp(days_since(2026-09-01), 0, 110) /
  110 × 556`. Vertical slot `i mod 3 → (slot − 1) × 34` px offset from the row centre.
- Month gridlines at day 0, 30, 61, 91 (sept–dic); labels under the plot.
- Edge control: `(mid_x, mid_y − bend)`, `bend = sign(dy) × (22 + |dy| × 0.16)`, `30` when `dy = 0`.
- Embedding: module docked right of a 300 px host pane; module header carries the props pill.

For graphs larger than the seed: keep the layout as the initial view; add a threshold (e.g. > 150
visible nodes) that switches 01 to multi-node columns and 02 to per-kind clamps, and document the
threshold in code rather than guessing in paint.

---

## 5. Interactions

| Interaction | Behaviour |
| --- | --- |
| hover node | tooltip (title, `id · kind · layer · state`, `saliencia · valencia · confianza`); node halo sharpens. Tooltip flips below the node when top < 34 px and stays inside the canvas |
| click / `Enter` / `Space` on node | select: re-render graph highlight + inspector, focus stays on the node. Selection is independent from focus |
| click related edge row in inspector | selects the other endpoint (same as clicking that node) |
| pan / zoom | drag empty canvas pans; wheel/pinch zooms about the cursor; zoom range 0.6×–2.4×; `+` / `−` / `fit` buttons replicate it; `fit` resets to viewBox 100%. Only the canvas layer repaints |
| filter rail | layers L0–L5 toggles, kind toggles, state toggles, salience minimum slider; filters hide nodes (and their incident edges) without recomputing positions; visible counters `n de 16 memorias · m aristas` update live |
| search | case-insensitive substring over `id`, `title`, `content`, joined `tags`; filtering is immediate; if the selected node is hidden the inspector keeps showing the selection; if zero matches remain, show the **no-match** state (see §6) with the query preserved |
| search-to-focus (production) | pressing Enter in search: if exactly one match, select it and centre the viewport on it with a short zoom-to-fit (120 ms, skipped under reduced motion); if several, select the highest salience |
| inspector | content, metric bars (salience, valence, confidence, trust), provenance, validity window, history note, incident edges with direction `→/←`, relation, other endpoint, window and weight, scope + tag chips |
| timeline strip | 12 month cells; bar height/heat by records created that month; closed-window month marked with `×` and a dashed outline; hover title lists the count |
| state controls | segmented `Poblado / Cargando / Sin coincidencias` (in the artboards and the docked state cards) switches the canvas + inspector between states |
| compact | `compact = true` collapses the left rail; canvas and inspector expand |
| keyboard | Tab order: header controls → rail (search, layer buttons, kind chips/checkboxes, state, slider, clear) → canvas nodes (roving tabindex by id order) → inspector (edge buttons) → timeline. Focus ring always visible |

Hit testing: nodes use circle hit radius `r + 12`. Edges are not hit-tested on canvas (too thin);
they are reached through the inspector list and the selected-node label.

---

## 6. States

| State | Canvas | Inspector / status |
| --- | --- | --- |
| populated | graph + legend + minimap + timeline | selected memory or "ninguna memoria seleccionada"; counts `16 nodos · 15 aristas · 1 conflicto · 1 invalidadas · 1 marcadas` |
| loading | fixed-size skeleton card centred over the dimmed canvas: title "Cargando el grafo de memoria…", source line "Leyendo el catálogo local en solo lectura (`~/.engram/engram.db`)", spinner/skeleton bars (static under reduced motion), counts line "16 memorias · 15 relaciones · caché de embeddings reutilizada (0 llamadas)" | inspector skeleton bars (stable height); status text "leyendo catálogo local…" |
| no-match | card over canvas: `Ninguna memoria coincide con «<query>»`, copy states the retained filters/scope, `16 memorias en el catálogo local · 0 coincidencias`, primary **Limpiar búsqueda**, secondary **Ampliar alcance a 16** | inspector: "Sin memoria seleccionada: la consulta actual no tiene coincidencias…"; counts show `0 nodos · 0 aristas` while global conflict/invalidated counts stay global |
| empty corpus | distinct message "Sin registros en este alcance" + first action when permitted (no fake failure) | zero values shown as real `0` |
| unavailable | e.g. damaged graph sidecar → "Relaciones no disponibles" chip, graph still lists nodes without edges (search is unaffected) | `last_error` surfaced, never a broken screen |

The no-match state must **never erase the user's criteria**: the query and rail filters stay exactly
as set, and the clear button is the explicit reset.

---

## 7. What a native-canvas GPUI view renders per frame vs static panels

**Canvas paint layer (repainted on any of: hover, selection, viewport pan/zoom, filter/search,
dataset change):**
- background bands/rings/swimlanes and month gridlines (static per dataset → cache as a
  `Path`/scene, repaint only on filter/layer toggle because band opacity changes);
- edges: quadratic Bézier paths, dashed when `invalid_at` set; arrowheads; halo'd edge labels for
  edges incident to selection (text layout cached per edge id);
- nodes: fill + stroke circle/arc, state glyphs (`×`, `?`, triangle), inner ring, selection ring,
  focus ring, id label, selected title callout;
- minimap: scaled node/edge dots + viewport rectangle;
- timeline heat bars (recomputed only on dataset change);
- loading skeleton spinner/pulse and any hover halo.

Per-frame rules: draw edges before nodes; batch by colour class; cull nodes/edges against the
viewport rectangle expanded by `2 × max_radius + 40`; skip edge/label painting for edges whose
bounding box is outside the viewport; cache shaped text (`id`, titles, labels) keyed by string +
font and invalidate on theme/size change; no text shaping for off-screen nodes. Hit testing uses a
grid hash of node bounds. Pan/zoom only updates the transform matrix — positions stay fixed.

**Static widget panels (normal GPUI elements / flex rows, re-rendered only on state change, not per
canvas frame):**
- host chrome (window bar, module header, tabs, embed pill, compact switch) — owned by the host;
- state segmented control / state cards;
- left rail: search field, layer list, scope rows, kind & state checkboxes/chips, salience slider,
  visible counters, clear-filters button;
- right inspector: heading, content, metric bars, provenance list/JSON block, validity window bar,
  related-edge buttons, tags;
- timeline strip container and axis labels (cell fills may come from canvas paint or plain rects);
- status bar: counts, layout/seed hint, local-only indicator (`RHIZOMA_LOCAL_ONLY=1`, legacy `JAI_CTX_LOCAL_ONLY=1`, green dot).

Repaint triggers for panels: selection change (inspector only), filter/search change (rail counters
+ inspector), mode change, dataset refresh, theme change. Pan/zoom must not touch panels.

---

## 8. Seeded corpus (same in all three artboards)

16 nodes: L0 1 · L1 2 · L2 7 · L3 2 · L4 2 · L5 2; kinds semantic 7, episodic 3, procedural 4,
relational 2; states current 14, superseded 1 (`mem_0296`), flagged 1 (`mem_0445`). 15 edges, 1
closed (`e03`, `invalid_at 2026-12-02`), 1 conflict (`temporal_change`, `mem_0417 → mem_0296` via
`supersedes`). Months: sep 1, nov 9, dic 6. Selected by default: `mem_0417`.

---

## 9. Verification performed on these artboards

- `node --check` on the inline script of each artboard: OK.
- Headless Chrome (1440×900, file://): screenshots of the populated state for all three; loading
  and no-match states checked by driving `setMode(...)` on temp copies of 01 and 03; 02's no-match
  and loading render through the same overlay/state functions.
- No `http(s)://` references, `@import`, remote fonts, scripts or images: grep clean.
- Not covered by any check: pointer/keyboard interaction in a live browser, text zoom to 200 %,
  contrast measured with a tool, and GPUI rendering itself (these are design artboards, not the
  Rust implementation).
