# Promo — JAI Context Retrieval

**Formato:** hero loop 30 s · 1920×1080 · 30 fps · mudo
**Estilo:** apertura kinética → capa semántica y memoria → terminal real → benchmark con
instrumentos → cierre de marca
**Copy:** español · identificadores, comandos y tokens en inglés
**Cromo fijo:** marca `JAI CONTEXT RETRIEVAL` arriba a la izquierda, capítulo activo
(`A · GANCHO` … `E · CIERRE`) arriba a la derecha, raíl de progreso abajo (1680 px) y rejilla de
64 px sobre fondo `#070b12`. Todos los elementos viven dentro del margen seguro de 64 px.
**Transiciones:** `luminance-wipe` (banda de luz que cruza el encuadre en cada corte) más
crossfade/deslizamiento de escena; se conserva el bucle sin negro: el cierre queda visible en el
último fotograma y el gancho ya está visible en el fotograma 0.

## Timeline (900 fotogramas a 30 fps)

| t (s) | Fotogramas | Escena | Copy en pantalla | Movimiento |
|---|---|---|---|---|
| 0.0–6.5 | 0–194 (195 f) | A · Gancho | "memoria de agente · búsqueda semántica" · "Tu agente lo recuerda." · `smart_search("cómo conectar el servicio semántico")` · "0 resultados" · "Sin coincidencia léxica → respuesta vacía, no ruido." | Stagger kinético por palabra con subrayado que crece; query en mono revelada por clip; sello rojo de 0 resultados con overshoot y sacudida amortiguada; nota de abstención. |
| 6.5–14.0 | 195–419 (225 f) | B · Capa semántica | "JAI Context Retrieval" · "embeddings + rerank sobre las listas que ya tienes" · cadena `query → embeddings → rerank → fusión → tiers` (consulta · qwen3 · 4096d · top-N · 20 · weighted · rrf · z-score · margen) · `fallback KeywordProvider (stdlib) · 0.1 ms · sin red · 0 dependencias` · "smart_search reordena · find_related descubre · build_context empaqueta" · chips: `L0–L5 · MemoryManager` · `dreaming pass` · `build_context(max_tokens)` · `scope filters` · `local-only guard` | Nodos entran en cascada; aristas con puntos de datos fluyendo en continuo; pulso de borde recorriendo la cadena; chips de memoria/capacidades aparecen escalonados. |
| 14.0–22.0 | 420–659 (240 f) | C · Terminal | Ventana `smart_search — jai-context-retrieval`: `smart_search("cómo conectar el servicio semántico")`; tres tiers `smart / soft / weak` con `hybrid_score` y su memoria (`NAN_API_KEY`, proveedor NaN, `providers registry`); `build_context("errores de deploy", max_tokens=2000)`; `scope: {"project": "ai_suite"} · local-only → solo loopback`; `text · items · dropped · tokens_used — presupuesto estricto`; `provider: nan · cache: content-hash · degrada y lo dice`; `fallback: KeywordProvider (stdlib) · 0.1 ms · sin red, nunca falla` | Máquina de escribir línea a línea por clip, cursor de bloque pegado al borde escrito que parpadea en reposo. |
| 22.0–27.6 | 660–827 (168 f) | D · Benchmark | "Medido, no prometido." · "instrumentos offline · 1.628 tests · e2e 13/13" · tiles: `75` queries sin regresión léxica · `0` dependencias requeridas · `0.1 ms` fallback keyword · `3 tiers` smart · soft · weak + keyword · instrumentos: `6/6` metamórficas · `10/10` defectos sembrados detectados · `0.583 / 0.333` mutation score + survivor backlog · `+0.240` bootstrap pareado recall@1 · CI 95% ±0.097 · badges: MCP server · Plugin Pi · Caché por hash · Telemetría opcional · NaN sin costo | Contadores de 75 ascendiendo; tiles, tarjetas de instrumentos y badges entran en cascada con easeOut. |
| 27.6–30.0 | 828–899 (72 f) | E · Cierre | "JAI Context Retrieval" · `pip install -e .` · "Recupera lo que quieres decir, no solo lo que escribes." · "smart_search · find_related · build_context · MCP · Pi · stdlib fallback" | Marca con asentamiento de escala, chip de instalación, regla, tagline y línea de herramientas; se mantiene hasta el corte de bucle. |

## Hechos usados (verificados en README.md y design/)

- `smart_search` / `find_related` / `build_context`; tiers `smart` / `soft` / `weak` / `keyword`;
  fusión `weighted` / `rrf` / `gated`; `qwen3-embedding` 4096 dims; rerank top-N por defecto 20.
- fallback keyword puro stdlib, ~0.1 ms; cero dependencias requeridas (`dependencies = []`).
- benchmark publicado de 75 queries (25 léxica / 25 paráfrasis / 25 conceptual) sin regresión de
  la clase léxica.
- abstención en consultas sin solape léxico (T30): el ranking keyword devuelve vacío cuando ningún
  candidato comparte token; `abstention_rate` 1.0 sobre 6 consultas, `strict_empty_ranking_rate`
  0.0 → 1.0 en el escenario propio; vacío = abstención, no fallo.
- memoria funcional L0–L5 (`working`, `short_term`, `long_term`, `knowledge`, `episodic`,
  `relational`) con `MemoryManager` (ciclo de vida, consolidación, `apply_reflection`), pase de
  ensoñación `memory_reflection.reflect` (promueve, omite, fusiona, supersede o marca revisión),
  `build_context` con presupuesto estricto `max_tokens`, filtros de `scope` y guarda
  `JAI_CTX_LOCAL_ONLY` (rechaza endpoints no loopback).
- instrumentos de automejora medidos offline: relaciones metamórficas 6/6
  (`bench/metamorphic_eval.py`), banco de defectos sembrados 10/10 con `detection_rate` 1.0
  (`bench/defect_bank.py`), mutation scores con Wilson CI y backlog de supervivientes:
  `context_builder` 0.583 (7/12), `candidate_store` 0.333 (4/12) (`bench/mutation_check.py`),
  bootstrap pareado de 10 000 remuestreos: recall@1 +0.240 ± 0.097 CI 95%
  (`bench/stats_compare.py`).
- suite: 1.628 tests pasan (186 subtests); e2e offline PASS 13/13; MCP server + plugin Pi + caché
  por hash de contenido + telemetría opcional (off por defecto); NaN sin costo (unmetered).
- `pip install -e .` instala el módulo; no hay dependencias obligatorias.

`hybrid 0.87 / 0.52 / 0.31` son valores ilustrativos de la demo de terminal (no son mediciones del
producto), igual que el `{"project": "ai_suite"}` de ejemplo para `scope`.

## Fuente y captura

- Escena: `promo/scene.html`, determinista en el tiempo (`window.__renderAt(t)`); se puede pedir
  cualquier instante y el estado visual depende solo de `t`.
- Captura: `node promo/render/capture.mjs <dir> --all --fps 30` (900 PNG por CDP con
  `chrome-headless-shell`).
- Codificación: `promo/render/encode <framesDir> 30 promo/piece.mp4 1920 1080` (H.264 silencioso
  sin pista de audio, `AVAssetWriter`).
