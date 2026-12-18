# Storyboard — Rhizoma promo hero (30 s, 900 frames at 30 fps)

Five shots tile `[0, 900)` with no gap and no overlap. Every shot exits on a `crossfade`
(15 frames) with a `luminance-wipe` band crossing the frame at the cut. Sampled frame set
(gate 3's fixed set: first, middle and last frame of the timeline plus each shot's middle):
0, 97, 307, 450, 540, 742, 862, 899.

## Shot A — `A-gancho`, frames 0–194 (0.0–6.5 s)

- **Composition.** Centred vertical axis; kicker, headline, query chip, red seal and
  abstention note, all inside the 64 px safe margin. The ambient root network grows behind
  the column at gain 0.8.
- **Copy.** `memoria de agente · búsqueda semántica` · `Tu agente lo recuerda.` ·
  `smart_search("cómo conectar el servicio semántico")` · `0 resultados` ·
  `Sin coincidencia léxica → respuesta vacía, no ruido.`
- **Motion.** Word-by-word stagger on the headline with a growing underline; query revealed
  by clip; red seal with overshoot and damped shake; note fades up. Roots grow from `t=0.1`
  (13 paths, 0.18 s stagger) and node dots fade in as their path tip arrives.

## Shot B — `B-semantica`, frames 195–419 (6.5–14.0 s)

- **Composition.** Left-locked title block (`Rhizoma` + root glyph, 88 px) and sub-line;
  five equal nodes on one row with 44 px arrows; fallback pill; three-tool tail line; six
  capability chips in two rows of three.
- **Copy.** `Rhizoma` · `embeddings + rerank sobre las listas que ya tienes` · chain
  `query → embeddings → rerank → fusión → tiers` (`consulta` · `qwen3 · 4096d` ·
  `top-N · 20` · `weighted · rrf` · `z-score · margen`) ·
  `fallback KeywordProvider (stdlib) · 0.1 ms · sin red · 0 dependencias` ·
  `smart_search reordena · find_related descubre · build_context empaqueta` ·
  chips `L0–L5 · MemoryManager` · `dreaming pass` · `build_context(max_tokens)` ·
  `scope filters` · `RHIZOMA_LOCAL_ONLY` · `rhiz · CLI`.
- **Motion.** Title, sub, nodes and arrows enter in cascade; two data dots per arrow flow
  left to right; a border pulse travels the chain; chips arrive staggered. Root gain drops
  to 0.4 so the chain reads first.

## Shot C — `C-terminal`, frames 420–659 (14.0–22.0 s)

- **Composition.** Centred 1560x700 terminal window, title bar `smart_search — rhizoma`,
  nine monospace lines; roots at gain 0.2 behind the window.
- **Copy.** `>>> smart_search("cómo conectar el servicio semántico")` · three tiers
  (`smart / soft / weak` with illustrative `hybrid 0.87 / 0.52 / 0.31` and their memory
  lines `NAN_API_KEY`, `proveedor NaN`, `providers registry`) ·
  `>>> build_context("errores de deploy", max_tokens=2000)` ·
  `scope: {"project": "ai_suite"} · RHIZOMA_LOCAL_ONLY → solo loopback` ·
  `text · items · dropped · tokens_used — presupuesto estricto` ·
  `provider: nan · cache: content-hash · degrada y lo dice` ·
  `fallback: KeywordProvider (stdlib) · 0.1 ms · sin red, nunca falla`.
- **Motion.** Typewriter reveal line by line by measured width; block cursor tracks the
  typed edge of the active line and blinks when idle.

## Shot D — `D-benchmark`, frames 660–824 (22.0–27.5 s)

- **Composition.** Title + sub-line; four tiles; four instrument cards; five badges.
- **Copy.** `Medido, no prometido.` ·
  `instrumentos offline · 2521 tests · 197 subtests · e2e 13/13` ·
  tiles `75` queries · `0` required dependencies · `0.1 ms` keyword fallback · `3 tiers` ·
  instruments `6/6` metamorphic · `10/10` seeded defects · `1.0 / 0.917` mutation score
  re-measured (`context_builder` / `candidate_store`) · `+0.240` paired bootstrap recall@1
  (CI 95% ±0.097) · badges `MCP server` · `Plugin Pi` · `CLI rhiz` · `Telemetría opt-in` ·
  `NaN sin costo`.
- **Motion.** Tiles enter in cascade with easeOut; the `75` counter ticks up; instrument
  cards then badges arrive in sequence. Root gain 0.34.

## Shot E — `E-cierre`, frames 825–899 (27.5–30.0 s)

- **Composition.** Centred brand lockup: root glyph + `Rhizoma` at 128 px, install chip,
  rule, brand tagline, retrieval line, tool line. Roots return to gain 0.8, then fade to 0
  at 28.8–29.8 s so the loop seam (frame 899 → frame 0) carries no jump.
- **Copy.** `Rhizoma` · `pip install -e .` · `El pensamiento en red.` ·
  `Recupera lo que quieres decir, no solo lo que escribes.` ·
  `smart_search · find_related · build_context · MCP · Pi · CLI rhiz · stdlib fallback`.
- **Motion.** Wordmark scales in with easeOut, then install chip, rule, tagline lines and
  tool line arrive in order and hold to the seam (the shot never fades out; frame 0 of the
  next loop already has the hook visible).
