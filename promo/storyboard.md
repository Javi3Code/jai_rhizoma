# Promo — Rhizoma

**Formato:** hero loop 30 s · 1920×1080 · 30 fps · mudo
**Estilo:** apertura kinética → capa semántica y memoria → terminal real → benchmark con
instrumentos → cierre de marca
**Copy:** español · identificadores, comandos y tokens en inglés
**Marca:** `Rhizoma — el pensamiento en red` (tagline en inglés en README: *the root network
that remembers*). Cromo fijo: glifo de red de raíces + `RHIZOMA` arriba a la izquierda, raíl de progreso abajo
(1680 px) y rejilla de 64 px sobre fondo `#070b12`. Todos los elementos viven dentro del
margen seguro de 64 px.
**Capa de identidad:** red de raíces ambiental — 13 trazos cúbicos con semilla `20261218`
que crecen desde un centro que no manda sobre nada, con nodos y pulsos de datos viajando por
ellos. Inset 64 px (mismo margen seguro que el texto), máscara radial para que los trazos se
apaguen antes del borde, y ganancia por capítulo (0.8 gancho · 0.4 capa semántica · 0.2
terminal · 0.34 benchmark · 0.8 cierre) para que las tomas de datos queden tranquilas.
**Transiciones:** `luminance-wipe` (banda de luz que cruza el encuadre en cada corte) más
crossfade/deslizamiento de escena; se conserva el bucle sin negro: el cierre queda visible en
el último fotograma, la red de raíces se apaga en 28.8–29.8 s y el gancho ya está visible en
el fotograma 0.

## Timeline (900 fotogramas a 30 fps)

| t (s) | Fotogramas | Escena | Copy en pantalla | Movimiento |
|---|---|---|---|---|
| 0.0–6.5 | 0–194 (195 f) | Gancho | "memoria de agente · búsqueda semántica" · "Tu agente lo recuerda." · `smart_search("cómo conectar el servicio semántico")` · "0 resultados" · "Sin coincidencia léxica → respuesta vacía, no ruido." | Stagger kinético por palabra con subrayado que crece; query en mono revelada por clip; sello rojo de 0 resultados con overshoot y sacudida amortiguada; nota de abstención; la red de raíces crece detrás (13 trazos, stagger 0.18 s) y cada nodo aparece cuando su punta llega. |
| 6.5–14.0 | 195–419 (225 f) | Capa semántica | Glifo + "Rhizoma" · "embeddings + rerank sobre las listas que ya tienes" · cadena `query → embeddings → rerank → fusión → tiers` (consulta · qwen3 · 4096d · top-N · 20 · weighted · rrf · z-score · margen) · `fallback KeywordProvider (stdlib) · 0.1 ms · sin red · 0 dependencias` · "smart_search reordena · find_related descubre · build_context empaqueta" · chips: `L0–L5 · MemoryManager` · `dreaming pass` · `build_context(max_tokens)` · `scope filters` · `RHIZOMA_LOCAL_ONLY` · `rhiz · CLI` | Nodos entran en cascada; aristas de 44 px con dos puntos de datos fluyendo en continuo; pulso de borde recorriendo la cadena; chips de memoria y capacidades aparecen escalonados en dos filas de tres. |
| 14.0–22.0 | 420–659 (240 f) | Terminal | Ventana `smart_search — rhizoma`: `smart_search("cómo conectar el servicio semántico")`; tres tiers `smart / soft / weak` con `hybrid_score` y su memoria (`NAN_API_KEY`, proveedor NaN, `providers registry`); `build_context("errores de deploy", max_tokens=2000)`; `scope: {"project": "ai_suite"} · RHIZOMA_LOCAL_ONLY → solo loopback`; `text · items · dropped · tokens_used — presupuesto estricto`; `provider: nan · cache: content-hash · degrada y lo dice`; `fallback: KeywordProvider (stdlib) · 0.1 ms · sin red, nunca falla` | Máquina de escribir línea a línea por clip, cursor de bloque pegado al borde escrito que parpadea en reposo. |
| 22.0–27.5 | 660–824 (165 f) | Benchmark | "Medido, no prometido." · "instrumentos offline · 2521 tests · 197 subtests · e2e 13/13" · tiles: `75` queries sin regresión léxica · `0` dependencias requeridas · `0.1 ms` fallback keyword · `3 tiers` smart · soft · weak + keyword · instrumentos: `6/6` metamórficas · `10/10` defectos sembrados detectados · `1.0 / 0.917` mutation score re-medido (context_builder / candidate_store) · `+0.240` bootstrap pareado recall@1 · CI 95% ±0.097 · badges: MCP server · Plugin Pi · CLI rhiz · Telemetría opt-in · NaN sin costo | Contadores de 75 ascendiendo; tiles, tarjetas de instrumentos y badges entran en cascada con easeOut. |
| 27.5–30.0 | 825–899 (75 f) | Cierre | Glifo + "Rhizoma" · `pip install -e .` · "El pensamiento en red." · "Recupera lo que quieres decir, no solo lo que escribes." · "smart_search · find_related · build_context · MCP · Pi · CLI rhiz · stdlib fallback" | Marca con asentamiento de escala, chip de instalación, regla, tagline de marca, línea de recuperación y línea de herramientas; la red de raíces vuelve a 0.8 y se apaga antes del corte; se mantiene hasta el bucle. |

## Hechos usados (verificados en README.md, bench/README.md, design/audit-integration.md y odd/tasks/rhizoma-rebrand.md)

- Marca: **Rhizoma** — *el pensamiento en red*; distribución `rhizoma`, CLI `rhiz`, extensión Pi
  `pi/rhizoma/`, servidor MCP `tools/mcp/rhizoma_mcp.py`, clave de registro `rhizoma`
  (`mcp__rhizoma__`), familia de entorno `RHIZOMA_*`; los seis nombres de herramienta
  (`smart_search`, `find_related`, `build_context`, `prospective_due`, `transactive_who_knows`,
  `schema_derive`) no cambian.
- `smart_search` / `find_related` / `build_context`; tiers `smart` / `soft` / `weak` / `keyword`;
  fusión `weighted` / `rrf` / `gated`; `qwen3-embedding` 4096 dims; rerank top-N por defecto 20.
- fallback keyword puro stdlib, ~0.1 ms; cero dependencias requeridas (`dependencies = []`).
- guarda local-only `RHIZOMA_LOCAL_ONLY` (cadena legacy `JAI_CTX_LOCAL_ONLY` → `NAN_*`); valores
  truthy exigen endpoints loopback de embed/rerank.
- benchmark publicado de 75 queries (25 léxica / 25 paráfrasis / 25 conceptual) sin regresión de
  la clase léxica; el corpus actual de `bench/queries.jsonl` tiene 79 (las 75 más 4 escenarios
  juzgados).
- abstención en consultas sin solape léxico (T30): el ranking keyword devuelve vacío cuando ningún
  candidato comparte token; `abstention_rate` 1.0 sobre 6 consultas, `strict_empty_ranking_rate`
  0.0 → 1.0 en el escenario propio; vacío = abstención, no fallo.
- memoria funcional L0–L5 (`working`, `short_term`, `long_term`, `knowledge`, `episodic`,
  `relational`) con `MemoryManager` (ciclo de vida, consolidación, `apply_reflection`), pase de
  ensoñación `memory_reflection.reflect` (promueve, omite, fusiona, supersede o marca revisión),
  `build_context` con presupuesto estricto `max_tokens`, filtros de `scope` y guarda
  `RHIZOMA_LOCAL_ONLY` (rechaza endpoints no loopback).
- instrumentos de automejora medidos offline: relaciones metamórficas 6/6
  (`bench/metamorphic_eval.py`), banco de defectos sembrados 10/10 con `detection_rate` 1.0
  (`bench/defect_bank.py`), mutation scores con Wilson CI re-medidos tras el arreglo del arnés
  (`bench/README.md`, seed 42, max-mutants 12): `context_builder` 12/12 = **1.0** (sin
  supervivientes), `candidate_store` 11/12 = **0.917** (un superviviente documentado como mutante
  equivalente); bootstrap pareado de 10 000 remuestreos: recall@1 +0.240 ± 0.097 CI 95%
  (`bench/stats_compare.py`).
- suite: **2521 passed, 197 subtests passed** (verificación de T8 registrada en `README.md`); e2e offline PASS 13/13; MCP server + plugin Pi + caché por
  hash de contenido + telemetría opcional (off por defecto); NaN sin costo (unmetered).
- `pip install -e .` instala el módulo; no hay dependencias obligatorias.

`hybrid 0.87 / 0.52 / 0.31` son valores ilustrativos de la demo de terminal (no son mediciones del
producto), igual que el `{"project": "ai_suite"}` de ejemplo para `scope`.

## Fuente y captura

- Escena: `promo/scene.html`, determinista en el tiempo (`window.__renderAt(t)`); se puede pedir
  cualquier instante y el estado visual depende solo de `t`. La única aleatoriedad es un LCG con
  semilla `20261218` evaluado una vez al cargar.
- Medición de cajas y comprobación de desbordes: `node promo/render/probe.mjs` (CDP, solo lectura;
  imprime cajas por escena, desbordes de texto y violaciones del margen seguro).
- Captura: `node promo/render/capture.mjs <framesDir> --all --fps 30` (900 PNG `frame-0000.png` …
  `frame-0899.png` por CDP con `chrome-headless-shell` 1255; escribe `capture-receipt.json`).
- Codificación: `promo/render/encode <framesDir> 30 <out.mp4> 1920 1080` (H.264 silencioso sin
  pista de audio, `AVAssetWriter`; `promo/render/encode.swift` es su fuente).
- Entregable: el video final es `promo/piece.mp4` (30 s, 1920×1080, 30 fps, mudo); es el único
  artefacto de video conservado. Los fotogramas intermedios y los stills de esta pasada no se
  conservan: los fotogramas se regeneran con el comando de captura documentado arriba y el video
  con el de codificación.

## Registro de la pasada de cierre (2026-12-18)

Run: `promo/run-2026-12-18-rhizoma-refresh/` (brief.md, DESIGN.md, storyboard.md,
video-spec.json, gates/, verdict.md, stack-declaration.json). Numeros de gate y observaciones en
su `verdict.md`. El directorio `render/` de esa pasada no se conserva: el video vigente es
`promo/piece.mp4`.
