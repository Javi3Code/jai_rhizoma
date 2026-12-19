# Rhizoma — Pi plugin

Plugin de Pi / Gentle Shell para **Rhizoma** — el pensamiento en red. Exposes `smart_search` and `find_related` to Pi / Gentle Shell. It does **not** reimplement retrieval: the
pieces live in `src/`, and this plugin decides how the capability is reached and how it is configured.

## Settings

Copy `settings.example.json` to `~/.pi/agent/rhizoma.json` and edit. Never put an API key in it — the
key belongs in the environment (`NAN_API_KEY`), and a key field is rejected outright. An install that
still carries a pre-rename settings file keeps working: the extension reads the new file first and
falls back to the legacy ones when the new file is absent — `~/.pi/agent/jai-context-retrieval.json`,
then `~/.pi/agent/smart-retrieval.json`. The settings file can also be pointed at explicitly with the
`RHIZOMA_SETTINGS` environment variable (the legacy `SMART_RETRIEVAL_SETTINGS` override still works,
behind the new one).

| Setting | Default | Effect |
| :--- | :--- | :--- |
| `enabled` | `true` | master switch; `false` registers nothing at all |
| `transport` | `"native"` | `native` = two Pi tools; `mcp` = one MCP server. **Never both** |
| `provider` | `"auto"` | `auto` / `nan` / `keyword` / `openai` |
| `fusion` | `"weighted"` | `weighted` / `rrf` / `gated` — the three measured in the ablation |
| `rerankDepth` | `20` | how many first-stage candidates reach the reranker |
| `topK` | `10` | results returned |
| `cachePath` | `"~/.engram/smart-retrieval/embeddings.json"` | embedding vector cache. The shipped preset persists vectors at this path explicitly (the same default the MCP/tool path resolves); `null` emits nothing and falls back to that tool-path default, while a bare library import stays in memory unless given a path. A path persists the vectors there |
| `rerankCachePath` | `null` | rerank score cache: `null` puts it beside the embedding cache (`NAN_RERANK_CACHE_PATH` unset), a path persists the scores there, `-` / `off` keeps them in memory |
| `engramDb` | `"~/.engram/engram.db"` | read-only candidate source |
| `useEngramCandidates` | `true` | `false` means only caller-supplied candidates are ranked |
| `timeoutSeconds` | `30` | per-request timeout |
| `maxRetries` | `2` | bounded retries on 429 / 5xx |
| `embedBaseUrl` | `"http://127.0.0.1:8082/v1"` | embeddings endpoint; the shipped example points embeddings at the local omlx embeddings server. `null` falls back to the shared base URL, so both capabilities stay on one server |
| `embedModel` | `"Qwen3-Embedding-8B-4bit-DWQ"` | embeddings model id of the shipped local preset; `null` keeps the module's own default |
| `embedInstruction` | `"Given a search query, retrieve relevant passages that answer the query"` | query-side task instruction sent with every text embedded as a **query** (and never with a document); `null` or blank leaves it off, which is byte-identical to no instruction at all |
| `embedMaxChars` | `null` | pre-embedding text cap in **characters**, applied per text — queries included, never the rerank texts; `null` leaves it off, and `0` or a negative value also mean off. It changes what a vector represents and therefore what the embedding cache stores, so it is a measurement knob rather than a default |
| `rerankBaseUrl` | `null` | rerank endpoint; `null` falls back to the shared base URL |
| `rerankModel` | `null` | rerank model id; `null` keeps the module's own default |
| `reviewMode` | `null` | **ignored by design** — see below |
| `enableSmartSearch` | `null` (enabled) | `false` retires `smart_search`; maps to `RHIZOMA_ENABLE_SMART_SEARCH` |
| `enableFindRelated` | `null` (enabled) | `false` retires `find_related`; maps to `RHIZOMA_ENABLE_FIND_RELATED` |
| `rhizomaMode` | `null` (`read`) | `read` (default) delegates and writes nothing; `full` lets `src/rhizoma.py` own its `jaiWikiPath` / `jaiSidecarPath` sidecars. Maps to `RHIZOMA_MODE`. Legacy key: `jaiContextMode` still works — when `rhizomaMode` is absent or null its value is read into `rhizomaMode` |
| `jaiWikiPath` | `null` | where `full` keeps its note rows; maps to `RHIZOMA_WIKI_PATH` |
| `jaiSidecarPath` | `null` | where `full` keeps its provenance ledger; maps to `RHIZOMA_SIDECAR_PATH` |
| `jaiProvider` / `jaiEmbedBaseUrl` / `jaiEmbedModel` / `jaiRerankBaseUrl` / `jaiRerankModel` / `jaiTimeoutSeconds` / `jaiMaxRetries` / `jaiMaxRetryWaitSeconds` / `jaiStrict` | `null` | the provider-neutral family: each key emits its `RHIZOMA_*` variable, and the legacy `JAI_CTX_*` / `NAN_*` names keep resolving through the chain |

## Moving one capability

`embedBaseUrl` / `rerankBaseUrl` and their models move the embeddings stage and the rerank stage
independently, so one of them can run on a local OpenAI-compatible server while the other stays remote.
The plugin converts these four settings to `RHIZOMA_EMBED_BASE_URL`, `RHIZOMA_EMBED_MODEL`,
`RHIZOMA_RERANK_BASE_URL` and `RHIZOMA_RERANK_MODEL` in the child process environment: the settings file is what you install, the
variables are the interface the Python module reads.

```json
{
  "embedBaseUrl": "http://127.0.0.1:8082/v1",
  "embedModel": "Qwen3-Embedding-8B-4bit-DWQ",
  "rerankBaseUrl": null,
  "rerankModel": null
}
```

That is what the shipped example already holds: a fresh install starts with embeddings on the local omlx
server and rerank on the shared fallback. `null` emits nothing, so that capability falls back to the shared
base URL and the module keeps its own model defaults: a settings file with these four keys set to `null`
behaves exactly like one that omits them.

Three rules the schema enforces, because a mistake here would cost a silent fallback instead of an error:

- **No credential lives in the settings file.** There is no `embedApiKey` or `rerankApiKey`, and a
  credential-shaped *name* is refused: `apikey` squashed of case and separators anywhere in the name
  (`embedApiKey`, `embedApikey`, `embed_apikey`, `apikeyPrefix`), `token` / `secret` / `password` / `passwd`
  as a whole snake or kebab segment, or a camelCase name whose trailing word is one of those
  (`accessToken`, `dbPassword`). A limit that only *carries* the word is **not** treated as a credential —
  `maxTokens` and `tokenBudget` fail as the unknown keys they are, which is the true reason. The one
  documented residual is the singular compound: `maxToken` ends in `Token` like `accessToken` does, so it is
  refused as a credential on purpose. Keys come from the environment: the shared key, or a per-capability
  key for the half that needs a different one.
- **A URL must be `http` or `https` with a host**, and must not carry user info —
  `http://user:key@127.0.0.1:8000/v1` is a credential, so it is refused. Anything else (`ftp://`, a bare
  `host:port`, an empty string) stops the extension from loading with a message naming the setting,
  instead of surfacing later as a malformed retrieval request.
- **Moving `embedBaseUrl` or `embedModel` starts a fresh set of cached embeddings**, while moving the
  rerank endpoint invalidates nothing, because rerank produces no vectors.

**Cache persistence.** The embedding cache is derived RNA: content-addressed vectors keyed on
`sha256(embedding fingerprint + text)`, where the fingerprint covers the embed model and endpoint — so
changing either invalidates the cache automatically, and a lost cache is rebuildable by recompute: it
costs time, never correctness. The shipped preset persists it explicitly at
`~/.engram/smart-retrieval/embeddings.json` (the same path the MCP/tool path resolves by default), and
`rerankCachePath: null` keeps the rerank score cache beside it. Measured locally on the shipped omlx
preset: the first query persisted 88 entries (+3.42 MB) and a repeat query was served entirely from
cache — 39.0 s cold → 3.4 s warm.

## Why `transport` exists

Registering both routes exposes the same capability twice (`smart_search` and
`mcp__rhizoma__smart_search`), and the model then calls whichever it notices first. Pick one:

- `native` — the tools appear like built-ins. Good default.
- `mcp` — one stdio server, registered under the key `rhizoma`, visible as `mcp__rhizoma__*`. Good when you also want `/mcp` inspection.

`enabled: false` is the clean way to turn the plugin off without uninstalling: nothing is registered and one line
says so.

## Why `reviewMode` is a no-op

The native review switch (receipt-driven development) is owned by `gentle-ai` and toggled from the desktop app —
the **Review on/off chip beside the permissions chip**, with default / this-repository / machine-wide scope. Its
state lives in provider-owned `review-mode/` directories, not in a user-editable config. A plugin that wrote
there would be inventing state, so this setting is accepted, ignored, and said out loud at load.

## Loadable tools and the provider-neutral keys

Las dos herramientas son **cargables**, y la configuración no está atada a un proveedor:

- **Interruptores.** `enableSmartSearch` y `enableFindRelated` deciden qué se publica en cada transporte. Los
  nombres no cambian (`smart_search`, `find_related`), el sobre de resultado tampoco: lo único que cambia es qué
  herramientas aparecen. Ausente o `null` significa activada, así que un fichero que nunca los menciona carga
  exactamente las dos de siempre. Un valor que no es booleano se rechaza al cargar; un valor booleano raro se
  trata como errata, deja la herramienta cargada y escribe un aviso en stderr.
- **Claves `RHIZOMA_*`.** La familia genérica viaja como `RHIZOMA_PROVIDER`, `RHIZOMA_EMBED_BASE_URL`,
  `RHIZOMA_EMBED_MODEL`, `RHIZOMA_RERANK_BASE_URL`, `RHIZOMA_RERANK_MODEL`, `RHIZOMA_TIMEOUT`,
  `RHIZOMA_MAX_RETRIES`, `RHIZOMA_MAX_RETRY_WAIT` y `RHIZOMA_STRICT`, más `RHIZOMA_MODE`,
  `RHIZOMA_ENABLE_SMART_SEARCH` y `RHIZOMA_ENABLE_FIND_RELATED`. Los nombres antiguos `JAI_CTX_*` y `NAN_*` siguen funcionando
  campo por campo a través de la cadena legacy, y un `RHIZOMA_*` explícito gana.
- **Modo.** `read` es el valor por defecto y el comportamiento de hoy: la fachada delega y no escribe nada. `full`
  permite que el módulo de contexto mantenga su propio estado, y solo bajo las dos rutas que le dés.

## Install

The installed copies are **generated artifacts**. The source of truth is `pi/rhizoma/` in this
repository, and one command copies it into every host, creating the installed directory if a host does not have
one yet:

```bash
python3 tools/settings/sync_installed_extension.py           # copy index.ts, settings.example.json, README.md
python3 tools/settings/sync_installed_extension.py --check   # compare only: OK / DRIFT, no writes
```

The script only ever touches those three files, never an installed `settings.json` (your live settings) and never
`scripts/`. A sync creates a missing installed extension directory (reported as `CREATED` on stderr, naming
`install.sh` for the full migration route); `--check` reports a missing directory as `DRIFT` and creates nothing.

Exit codes: `0` in sync (or, without `--check`, successfully synced); `1` `--check` found drift and nothing was
written; `2` a source file is missing, an installed directory could not be created, or a copy failed.

Editing an installed copy by hand makes it drift,
which is why the next step is a settings file and not a second implementation:

```bash
cp pi/rhizoma/settings.example.json ~/.pi/agent/rhizoma.json
```

Requires `python3` on PATH and this repository at a stable path (the extension resolves paths relative to its
own location, so a different working directory is fine).

## Verify

```bash
python3 tools/settings/settings_bridge.py ~/.pi/agent/rhizoma.json        # prints the env mapping, or an error
python3 tools/settings/settings_bridge.py ~/.pi/agent/rhizoma.json \
  --call smart_search --args '{"query":"git worktree"}'                  # one real call, no Pi needed
```

In Pi, the tools appear after the session reloads; `enabled: false` or an invalid settings file logs a clear
message instead of failing silently.