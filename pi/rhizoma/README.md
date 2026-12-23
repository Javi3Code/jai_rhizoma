# Rhizoma — Pi plugin

Pi / Gentle Shell plugin for **Rhizoma** — semantic retrieval over agent memory. It exposes `smart_search` and `find_related` to Pi / Gentle Shell. It does **not** reimplement retrieval: the pieces live in `src/`, and this plugin decides how the capability is reached and how it is configured.

## Settings

Copy `settings.example.json` to `~/.pi/agent/rhizoma.json` and edit. Never put an API key in it — the key belongs in the environment, and a credential-shaped key is rejected outright. Legacy settings files (`~/.pi/agent/jai-context-retrieval.json`, then `~/.pi/agent/smart-retrieval.json`) are still read when the new one is absent. The file can also be pointed at with the `RHIZOMA_SETTINGS` environment variable (legacy `SMART_RETRIEVAL_SETTINGS` still works, behind the new one).

| Setting | Default | Effect |
| :--- | :--- | :--- |
| `enabled` | `true` | master switch; `false` registers nothing at all |
| `transport` | `"native"` | `native` = two Pi tools; `mcp` = one MCP server. **Never both** |
| `provider` | `"auto"` | `auto` / `nan` / `keyword` / `openai` |
| `fusion` | `"weighted"` | `weighted` / `rrf` / `gated` |
| `rerankDepth` | `20` | how many first-stage candidates reach the reranker |
| `topK` | `10` | results returned |
| `cachePath` | `"~/.engram/smart-retrieval/embeddings.json"` | embedding vector cache; `null` emits nothing and falls back to the tool-path default |
| `rerankCachePath` | `null` | rerank score cache: `null` puts it beside the embedding cache, a path persists the scores there, `-` / `off` keeps them in memory |
| `engramDb` | `"~/.engram/engram.db"` | read-only candidate source |
| `useEngramCandidates` | `true` | `false` means only caller-supplied candidates are ranked |
| `localStorePath` | `null` | standalone mode (audit-2026-12 S4): the `LocalStore` SQLite file the MCP candidate path reads **instead of Engram** when set, so Rhizoma runs with no Engram, no API key and no network under `localOnly: true`; maps to `RHIZOMA_LOCAL_STORE_PATH`. The CLI reads the same key from this chain when the environment variable is absent (audit-v020 S4), so `rhiz search` / `context` / `backup` / `restore` / `doctor` resolve one config with the MCP route. Not a new candidate registry entry — the registry stays `{engram, memory, caller}` — and `null` keeps the Engram default. `rhiz init --local-only` writes it pointing at `~/.local/share/rhizoma/store.sqlite3` |
| `gaiaEnabled` | `null` (off) | the approval for Gaia, the opt-in memory caretaker (gaia.md G2): `true` lets `rhiz gaia run` and the caretaker operations run without re-provisioning; `rhiz gaia provision` writes it. Maps to `RHIZOMA_GAIA_ENABLED`; `null` keeps the caretaker off |
| `gaiaStorePath` / `gaiaStateDir` | `null` | where the caretaker keeps the `LocalStore` it maintains and its own bounded state; map to `RHIZOMA_GAIA_STORE_PATH` / `RHIZOMA_GAIA_STATE_DIR`. With both `null`, the caretaker falls back to the standalone `localStorePath` (if set) and the documented defaults `~/.local/share/rhizoma/store.sqlite3` / `~/.local/share/rhizoma/gaia` |
| `gaiaBatchSize` / `gaiaMaxStateBytes` | `null` | the caretaker's bounded window and total state budget; map to `RHIZOMA_GAIA_BATCH_SIZE` / `RHIZOMA_GAIA_MAX_STATE_BYTES`. `null` keeps the engine's documented defaults (50 items, 64 MiB); every cap is enforced by code and a run refuses to grow past its budget |
| `gaiaAgentModel` / `gaiaAgentBaseUrl` | `null` | the optional agent of the turn for the caretaker's placement planner; map to `RHIZOMA_GAIA_AGENT_MODEL` / `RHIZOMA_GAIA_AGENT_BASE_URL`. The agent's credential never ships here — it stays in the environment (`RHIZOMA_GAIA_AGENT_API_KEY`, legacy `NAN_API_KEY`). Under `localOnly: true` a non-loopback agent endpoint is refused and the caretaker falls back to its deterministic planner; with no agent configured the deterministic path needs no key and no network |
| `timeoutSeconds` | `30` | per-request timeout |
| `maxRetries` | `2` | bounded retries on 429 / 5xx |
| `embedBaseUrl` | `"http://127.0.0.1:8082/v1"` | embeddings endpoint; the shipped example points embeddings at the local Jai inference server (local omlx on loopback, keyless). `null` falls back to the shared base URL |
| `embedModel` | `"Qwen3-Embedding-8B-4bit-DWQ"` | embeddings model id of the shipped local preset; `null` keeps the module's own default |
| `embedInstruction` | `"Given a search query, retrieve relevant passages that answer the query"` | query-side task instruction sent with every text embedded as a **query** (never with a document); `null` or blank leaves it off |
| `embedMaxChars` | `null` | pre-embedding text cap in **characters**, per text (queries included, never the rerank texts); `null`, `0` or negative means off |
| `rerankBaseUrl` / `rerankModel` | `"http://127.0.0.1:8082/v1"` / `"Qwen3-Reranker-0.6B"` (shipped) | rerank endpoint and model; the shipped example completes the Jai inference integration — the local omlx loopback server at `http://127.0.0.1:8082/v1`, keyless (no API key), for **both** embeddings (`Qwen3-Embedding-8B-4bit-DWQ`) and rerank (`Qwen3-Reranker-0.6B`) — so a fresh install never mixes a local embedding endpoint with a remote rerank fallback and needs no credential. `null` falls back to the shared base URL; `rhiz init` still writes `rerankModel: null` and never invents a model name on your machine |
| `localOnly` | `true` (shipped) | the Local-First guard the shipped example sets: every non-loopback semantic endpoint — embeddings, rerank, provider auto and injected configs alike — is refused before any request leaves the machine, degrading to the keyword pool instead of sending data off-machine. To run remote endpoints, set `"localOnly": false` (or remove the key) and unset `RHIZOMA_LOCAL_ONLY` |
| `reviewMode` | `null` | accepted and ignored by design — the native review switch is owned by the host app, not by user config |
| `enableSmartSearch` | `null` (enabled) | `false` retires `smart_search`; maps to `RHIZOMA_ENABLE_SMART_SEARCH` |
| `enableFindRelated` | `null` (enabled) | `false` retires `find_related`; maps to `RHIZOMA_ENABLE_FIND_RELATED` |
| `enableBuildContext` | `null` (enabled) | `false` retires `build_context`; maps to `RHIZOMA_ENABLE_BUILD_CONTEXT` |
| `enableProspectiveDue` | `null` (enabled) | `false` retires `prospective_due`; maps to `RHIZOMA_ENABLE_PROSPECTIVE_DUE` |
| `enableTransactiveWhoKnows` | `null` (enabled) | `false` retires `transactive_who_knows`; maps to `RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS` |
| `enableSchemaDerive` | `null` (enabled) | `false` retires `schema_derive`; maps to `RHIZOMA_ENABLE_SCHEMA_DERIVE` |
| `candidateExpansion` | `null` (off) | `true` turns on the opt-in semantic candidate expansion for the MCP `smart_search` tool and the CLI; maps to `RHIZOMA_CANDIDATE_EXPANSION` |
| `modelPlacement` | `null` (off) | `true` turns on the optional model-backed placement planner; maps to `RHIZOMA_MODEL_PLACEMENT`, the env head `src/capabilities.py` resolves |
| `outputGuardrail` | `null` (off) | `true` turns on the MCP output guardrail; maps to `RHIZOMA_OUTPUT_GUARDRAIL`, the env head `src/capabilities.py` resolves |
| `rhizomaMode` | `null` (`read`) | `read` (default) delegates and writes nothing; `full` lets `src/rhizoma.py` own its `jaiWikiPath` / `jaiSidecarPath` sidecars. Maps to `RHIZOMA_MODE`; legacy key `jaiContextMode` still works |
| `jaiWikiPath` / `jaiSidecarPath` | `null` | where `full` keeps its note rows and provenance ledger; map to `RHIZOMA_WIKI_PATH` / `RHIZOMA_SIDECAR_PATH` |
| `jaiProvider` / `jaiEmbedBaseUrl` / `jaiEmbedModel` / `jaiRerankBaseUrl` / `jaiRerankModel` / `jaiTimeoutSeconds` / `jaiMaxRetries` / `jaiMaxRetryWaitSeconds` / `jaiStrict` | `null` | the provider-neutral family: each key emits its `RHIZOMA_*` variable, and the legacy `JAI_CTX_*` / `NAN_*` names keep resolving through the chain |

**Standalone mode.** Setting `localStorePath` (or `RHIZOMA_LOCAL_STORE_PATH`) makes the MCP candidate path read a local `LocalStore` instead of Engram, so Rhizoma runs with no Engram, no API key and no network under `localOnly: true`. It is not a new candidate registry entry — the registry stays `{engram, memory, caller}` — and a `null` value emits nothing, keeping the Engram-compatible default. `rhiz init --local-only` writes a coherent standalone-capable config; when Engram is unavailable and standalone is unconfigured, the retrieval tools return a clear error naming the remedy rather than a silent empty. See the repository [README — Standalone mode](../../README.md#standalone-mode-no-engram) for the full modality.

**The same experience on the CLI (audit-v020 S4).** The CLI resolves the same standalone config — environment `RHIZOMA_LOCAL_STORE_PATH` first, then this settings chain's `localStorePath` — so one config serves all three surfaces: `rhiz search` / `rhiz context` rank the LocalStore pool with the MCP route's term policy (the keyword fallback ranks with no API key and no network, honestly reported as `provider: "keyword"`), `rhiz backup` / `rhiz restore` work on the store through its own atomic, version-gated backup/restore (`--store PATH`, or the configured store with no flag), and `rhiz doctor` reports the store's state in its `local_store` section — configured, from where, readable, row count — with a configured-but-unavailable store a loud readiness failure, never a silent empty. The `localOnly` key here also reaches `rhiz doctor`'s report.

**What cannot be uniform offline, stated honestly.** `find_related` is semantic-only: with no semantic ranker it returns an empty result carrying its documented empty reason (`keyword_provider` — an explainable empty is neither degraded nor loud, and telemetry is opt-in), never a fake ranking; only a standalone-store read failure is recorded as a degradation (`local_store_unavailable`). The CLI has no `find_related` command, and its `search`/`context` degrade to the keyword fallback, which needs no provider. The CLI keeps provider and endpoint resolution environment-only: this settings file reaches the CLI through the standalone keys (`localStorePath`, `localOnly`) and the capability switches the resolver governs (`candidateExpansion`, which `search`'s expansion default honors), while every other settings key is translated into the environment by the bridge for the Pi and MCP surfaces — a process that needs the whole file translated goes through the extension or `settings_bridge.py`.

**Gaia, the memory caretaker.** The `gaia*` keys configure the opt-in caretaker (`rhiz gaia ...`, `odd/tasks/gaia.md` G2): `gaiaEnabled` is the approval `rhiz gaia provision` writes, the paths and budgets configure its bounded incremental cycles over the `LocalStore`, and the agent keys point its optional planner at the agent of the turn. The extension itself registers no Gaia tool — the caretaker is a CLI surface — and the bridge validates the family like every other key: `null` emits nothing, a credential-shaped name is refused, and an unknown key still fails validation. See the repository [README — Gaia, the memory caretaker](../../README.md#gaia-the-memory-caretaker) for the operations, the reversibility, the disk caps and the cron/kron line.

## Moving one capability

`embedBaseUrl` / `rerankBaseUrl` and their models move the embeddings stage and the rerank stage independently, so one can run on a local OpenAI-compatible server while the other stays remote. The plugin converts these settings to `RHIZOMA_EMBED_BASE_URL`, `RHIZOMA_EMBED_MODEL`, `RHIZOMA_RERANK_BASE_URL` and `RHIZOMA_RERANK_MODEL` in the child process environment: the settings file is what you install, the variables are the interface the Python module reads.

```json
{
  "embedBaseUrl": "http://127.0.0.1:8082/v1",
  "embedModel": "Qwen3-Embedding-8B-4bit-DWQ",
  "rerankBaseUrl": "http://127.0.0.1:8082/v1",
  "rerankModel": "Qwen3-Reranker-0.6B"
}
```

That is what the shipped example holds: Jai inference — the local omlx server on loopback, keyless — is the complete integration for both embeddings and rerank, with both models named (`Qwen3-Embedding-8B-4bit-DWQ`, `Qwen3-Reranker-0.6B`), so a Local-First install starts embedding and reranking locally with no credential at all and never mixes a local embedding endpoint with a remote rerank fallback, and the preset sets `"localOnly": true` so the guard is durable for every process reading the file. `rhiz init` writes the same loopback endpoints with `rerankModel: null` and never invents a model name on your machine. A `null` endpoint emits nothing, so that capability falls back to the shared base URL; under `localOnly: true` the guard then refuses the shared remote fallback whenever the capability carries a credential, which is exactly why the shipped preset names the loopback endpoint for both.

Three rules the schema enforces, because a mistake here would cost a silent fallback instead of an error:

- **No credential lives in the settings file.** A credential-shaped *name* is refused: `apikey` squashed of case and separators anywhere in the name, `token` / `secret` / `password` / `passwd` as a whole snake or kebab segment, or a camelCase name whose trailing word is one of those. Keys come from the environment — the bridge exports them into every Python subprocess: the shared key `NAN_API_KEY`, or a per-capability key (`NAN_EMBED_API_KEY` / `NAN_RERANK_API_KEY`) for the half that needs a different one. The shipped preset needs none: a loopback base URL (local Jai inference / omlx) is keyless. The `scripts/nan_api_key.sh` key helper is only for a remote keyed provider, and `scripts/` is local-only material kept out of version control by owner decision.
- **A URL must be `http` or `https` with a host**, and must not carry user info — `http://user:key@127.0.0.1:8000/v1` is a credential, so it is refused. Anything else stops the extension from loading with a message naming the setting.
- **Moving `embedBaseUrl` or `embedModel` starts a fresh set of cached embeddings**, while moving the rerank endpoint invalidates nothing, because rerank produces no vectors.

**Cache persistence.** The embedding cache is content-addressed vectors keyed on the embed model and endpoint, so changing either invalidates the cache automatically, and a lost cache is rebuildable by recompute: it costs time, never correctness. The shipped preset persists it explicitly at `~/.engram/smart-retrieval/embeddings.json`, and `rerankCachePath: null` keeps the rerank score cache beside it.

## Why `transport` exists

Registering both routes exposes the same capability twice (`smart_search` and `mcp__rhizoma__smart_search`), and the model then calls whichever it notices first. Pick one:

- `native` — the tools appear like built-ins. Good default.
- `mcp` — one stdio server, registered under the key `rhizoma`, visible as `mcp__rhizoma__*`. Good when you also want `/mcp` inspection.

`enabled: false` is the clean way to turn the plugin off without uninstalling: nothing is registered and one line says so.

## Loadable tools

`enableSmartSearch` and `enableFindRelated` decide what is published on each transport. The names never move (`smart_search`, `find_related`) and the result envelope is unchanged; the only thing that changes is which tools appear. Absent or `null` means enabled. A non-boolean value is rejected at load; a boolean-ish typo leaves the tool loaded and writes a stderr warning naming the variable.

The same switches generalise to all six published tools (`enableBuildContext`, `enableProspectiveDue`, `enableTransactiveWhoKnows`, `enableSchemaDerive`, table above): the MCP server publishes only the tools the resolved configuration enables for the workspace it serves, and a disabled tool is both hidden from `tools/list` and refused on call, with the shipped refusal text naming both surfaces ([tools/README.md](../tools/README.md)).

## Workspace settings (`.rhizoma.json`)

The capability resolver reads one more layer between the global settings file and the environment: a `.rhizoma.json` workspace file, found by walking up from the workspace directory to the nearest one, so a subdirectory inherits its parent's rule. Precedence, first layer that decides wins: **environment (`RHIZOMA_*`, including `RHIZOMA_ENABLE_*` and the per-session `RHIZOMA_TOOL_DENY`) beats workspace, workspace beats global**. A missing file is not an error; a malformed JSON file is a loud error naming the path. `rhiz capabilities` prints the honest readout of what was resolved for one workspace (per-capability `enabled` / `source` / `source_path`, denied tools, published tools) and never grants anything.

## Install

The installed copies are **generated artifacts**. The source of truth is `pi/rhizoma/` in this repository, and one command copies it into every host:

```bash
python3 tools/settings/sync_installed_extension.py           # copy index.ts, settings.example.json, README.md
python3 tools/settings/sync_installed_extension.py --check   # compare only: OK / DRIFT, no writes
```

The script only ever touches those three files, never an installed `settings.json` (your live settings) and never `scripts/`. A sync creates a missing installed extension directory; `--check` reports a missing directory as `DRIFT` and creates nothing.

`scripts/` — including the `scripts/nan_api_key.sh` key helper the extension looks up at `<ext>/scripts` (installed copy) or `repo scripts/` — is local-only material kept out of version control by owner decision. A clone ships none, `install.sh` copies the helper only when the repository carries it locally and reports it skipped otherwise, and the helper is only for a remote keyed provider: the default loopback Jai inference (`Qwen3-Embedding-8B-4bit-DWQ` + `Qwen3-Reranker-0.6B` on `http://127.0.0.1:8082/v1`) is keyless.

Exit codes: `0` in sync (or, without `--check`, successfully synced); `1` `--check` found drift and nothing was written; `2` a source file is missing, an installed directory could not be created, or a copy failed.

Editing an installed copy by hand makes it drift, which is why the next step is a settings file and not a second implementation:

```bash
cp pi/rhizoma/settings.example.json ~/.pi/agent/rhizoma.json
```

Requires `python3` on PATH and this repository at a stable path (the extension resolves paths relative to its own location).

## Verify

```bash
python3 tools/settings/settings_bridge.py ~/.pi/agent/rhizoma.json        # prints the env mapping, or an error
python3 tools/settings/settings_bridge.py ~/.pi/agent/rhizoma.json \
  --call smart_search --args '{"query":"git worktree"}'                  # one real call, no Pi needed
```

In Pi, the tools appear after the session reloads; `enabled: false` or an invalid settings file logs a clear message instead of failing silently.