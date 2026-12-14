# JAI Context Retrieval — guía corta

Nombre visible del repositorio `jai-context-retrieval`. Este documento explica **qué añade** el módulo de contexto y
**qué no cambia**; el README es la referencia completa (instalación, ajustes, benchmarks) y no se repite aquí.

## Qué es

Un solo repositorio con las herramientas que ya usas — `smart_search` y `find_related` — más una fachada de
memoria/wiki que trabaja **encima** de ellas. La fachada es `src/jai_context_retrieval.py`, se importa como
`jai_context_retrieval` y convive con `smart_retrieval` en el mismo árbol: no lo sustituye, lo envuelve.

## Las tres capacidades

Ninguna de las tres añade una clave al resultado de una búsqueda: son canales laterales.

| Capacidad | Método | Qué devuelve | ¿Escribe? |
|---|---|---|---|
| Procedencia | `provenance(query_o_id)` | de dónde salió una nota: `source_path`, `content_hash`, `created_at`, `updated_at` | no |
| Enlaces | `context_links(nota_o_consulta)` | backlinks reales (`[[destino]]` que resuelve) y menciones sin enlace | solo en `full` |
| Invalidación | `record_invalidations()` | transcribe los marcadores `supersedes: <id>` de las notas al sidecar que el lector ya existente lee | solo en `full` |

La ingesta (`ingest_note(title, content)`) es idempotente por título y hash del contenido: reingestionar la
misma nota añade **0 filas** y no escribe un byte.

## Los dos modos

| `JAI_CTX_MODE` | Qué hace |
|---|---|
| `read` (por defecto) | delega en el recuperador y no hace nada más: ni escritura, ni caché, ni sidecar, ni directorio. Engram sigue siendo de solo lectura |
| `full` | el módulo puede mantener su propio estado, y solo bajo `JAI_CTX_WIKI_PATH` y `JAI_CTX_SIDECAR_PATH` |

Un valor distinto de `read` y `full` lanza `ValueError` en vez de caer al valor por defecto: una errata no puede
hacer que `full` parezca ejecutado. No se reclama ninguna mejora de calidad — es el mismo recuperador detrás de
un interruptor de modo, y el objetivo es que `read` no pueda haber cambiado.

## El contrato congelado

Lo que un llamador puede asumir, y que este rebranding **no toca**:

- Las herramientas se llaman `smart_search` y `find_related`, en el transporte nativo y en el MCP, con el
  prefijo de servidor `mcp__smart_retrieval__`.
- Una búsqueda devuelve las mismas diez claves y `find_related` las mismas cuatro. Ninguna capacidad de arriba
  añade, renombra ni quita ninguna.
- Las rutas se renuevan en fase 2: distribución `jai-context-retrieval`, fichero de ajustes
  `~/.pi/agent/jai-context-retrieval.json` (con fallback al legacy `~/.pi/agent/smart-retrieval.json`),
  extensión `pi/jai-context-retrieval/` y servidor MCP `tools/mcp/jai_context_retrieval_mcp.py`.
  Lo que no se mueve: los módulos `smart_retrieval` y `jai_context_retrieval`, y los nombres de variable de
  siempre (`JAI_CTX_*` con los alias `NAN_*`, campo por campo).
- Un despliegue que no configure nada corre como hoy: `read`, las dos herramientas activadas y sin estado
  propio.

## Dónde mirar

- `README.md` — instalación, la tabla completa de ajustes y los benchmarks.
- `docs/benchmark.md` — las medidas, con barras de error y retracciones.
- `pi/jai-context-retrieval/README.md` — los ajustes del plugin y la configuración del host.
- `tools/README.md` — el servidor MCP y el puente de ajustes.
- `python3 tools/settings/sync_installed_extension.py` — sincroniza las copias instaladas de la extensión, que
  son artefactos generados.
