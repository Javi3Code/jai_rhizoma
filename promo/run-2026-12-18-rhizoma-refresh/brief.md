# Brief — Rhizoma promo hero (30 s), closure refresh

## Decision this piece enables

Give AI engineers a 30-second silent hero loop they can watch with the sound off and still
understand **Rhizoma** — *el pensamiento en red*: keyword search returns nothing when no word
matches; Rhizoma layers embeddings + rerank over the candidate lists you already have; the
terminal demo shows the three tiers and the stdlib fallback; the benchmark close states the
measured facts; the last frame gives the install command.

This run is closure step 1 of `odd/tasks/rhizoma-rebrand.md` (wave closed to `main` at
`ebcf336`): refresh the existing `promo/` material to the new brand identity and the current
measured numbers, fix composition defects carried from round 2, and re-render under the video
front gates.

## Human-decided constraints (not reopened)

- Piece: 30 s promotional hero loop, 1920x1080, 30 fps, MP4, **no audio track** (muted).
- Style: hybrid — kinetic typography opening, real terminal demo, benchmark close.
- On-screen copy: Spanish. Identifiers, commands and tool names: English.
- Audience: AI engineers.
- Zero paid calls, zero installs, local tools only. Write surface bounded by the task to
  `promo/` in the Rhizoma repository; `promo/` is local, untracked material — never deleted,
  never committed, never moved out of the repository.
- Content rule: every number or claim on screen comes from `README.md`, `bench/README.md`,
  `design/audit-integration.md` or `promo/storyboard.md`. Illustrative UI values
  (`hybrid 0.87 / 0.52 / 0.31`, `{"project": "ai_suite"}`) come from the approved
  `promo/scene.html` demo and are not product claims.

## Creative direction

- **One-line concept.** The frame opens on a search that finds nothing for lack of a shared
  word, then turns the same query into a ranked chain of semantic evidence, proves it on
  measured numbers, and closes on the Rhizoma wordmark growing out of its own root network.
- **Emotional arc.** Sting (0 results, red seal over a growing root network) → release (the
  semantic chain lights up) → trust (the terminal ranks three tiers and names its fallback) →
  conviction (measured benchmark tiles) → call to action (brand, tagline, install command).
- **Surprise mechanism.** The "0 resultados" seal lands over the *same* query line the terminal
  later resolves into `tier: smart`; the miss and the hit share one query, so the fix is visible
  without narration. Second beat: the ambient root network that grows under the hook is the
  same network that frames the closing wordmark — the brand metaphor is the background layer,
  never a caption.
- **Universe (dominant).** Technological — the system itself is the visual: grid-first layout,
  terminal ground, monospace data, monospace/sans pairing, state changes in the accent hue.
  No accent universe is mixed.
- **Recipe stack skeleton.**
  `Technological × editorial-grid-lockup × kinetic-type-stagger × chart-race-sweep × luminance-wipe × flat screen-emissive finishing × no sound (silent per brief)`.
  Deviations and reasons are declared in `DESIGN.md`.

## What this closure changes

1. **Rebrand.** Chrome brand, semantic-layer title, terminal window title and closing wordmark
   move from `JAI Context Retrieval` to **Rhizoma**; the root-network glyph and the ambient
   seeded root layer are the new identity marks.
2. **Refreshed numbers.** Benchmark sub-line `2521 tests · 197 subtests · e2e 13/13`
   (`README.md` verification record); mutation tile `1.0 / 0.917` from `bench/README.md`
   §Seeded AST mutation check (re-measured after the harness fix); env guard named
   `RHIZOMA_LOCAL_ONLY` (`README.md` settings table); badges gain `CLI rhiz`.
3. **Composition fixes.** Scene B node tech labels no longer wrap or overflow their boxes
   (widened nodes, short arrows); scene D badge row was overflowing the safe area with six
   badges and now carries five; scene E gains the brand tagline line inside the vertical budget.

## Material and evidence

- `promo/storyboard.md` — Spanish timeline and verified facts (updated in this closure).
- `promo/scene.html` — self-contained 1920x1080 scene, deterministic `window.__renderAt(t)`.
- `README.md` — distribution `rhizoma`, CLI `rhiz`, `dependencies = []`, keyword fallback pure
  stdlib ~0.1 ms, tiers `smart / soft / weak / keyword`, fusion `weighted / rrf / gated`,
  rerank top-N default 20, `qwen3-embedding` 4096 dims unmetered, `RHIZOMA_LOCAL_ONLY`,
  2521 passed / 197 subtests, e2e 13/13, 75-query benchmark without lexical regression.
- `bench/README.md` — mutation scores `context_builder` 12/12 = 1.0, `candidate_store`
  11/12 = 0.917 with one documented genuine equivalent mutant; metamorphic 6/6; defect bank
  10/10 detection rate 1.0; paired bootstrap recall@1 +0.240 ± 0.097.
- `odd/tasks/rhizoma-rebrand.md` — S1 brand line, S2 rename scope, T8 verification numbers.

## Non-goals

- No audio track, no captions file, no voice-over.
- No new product claim and no benchmark claim beyond what `README.md` / `bench/README.md`
  record.
- No 3D, no generative models, no network calls, no package installs.
- No edit to the five-shot structure or the 30 s / 900-frame timeline.
