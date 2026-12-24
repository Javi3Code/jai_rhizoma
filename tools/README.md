# Rhizoma tools

Standalone tooling for **Rhizoma**: the MCP server and the plugin settings bridge.

## Layout

| Directory | Contents |
|---|---|
| `tools/mcp/` | the MCP server (`rhizoma_mcp.py`) and its tests; `jai_context_retrieval_mcp.py` stays as a legacy re-export shim |
| `tools/settings/` | the plugin settings bridge (`settings_bridge.py`), the installed-extension sync (`sync_installed_extension.py`) and their tests |

## MCP server

The server exposes six tools over stdio: `smart_search`, `find_related`, `build_context`, `prospective_due`, `transactive_who_knows` and `schema_derive`. The first three are the retrieval surface; the last three are pure read-only memory-OS curation tools, always published.

Run it in your terminal:

```bash
python3 tools/mcp/rhizoma_mcp.py
echo '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}' | python3 tools/mcp/rhizoma_mcp.py
```

### Registration in Pi

Add the following to your `~/.pi/agent/mcp.json`:

```json
{
  "mcpServers": {
    "rhizoma": {
      "command": "python3",
      "args": ["/absolute/path/to/tools/mcp/rhizoma_mcp.py"],
      "env": {
        "NAN_API_KEY": "${NAN_API_KEY}"
      },
      "exposure": "direct",
      "timeout": 120,
      "description": "Semantic search and related-memory discovery over Engram memory."
    }
  }
}
```

The top-level key is `mcpServers`, not `mcp.servers`; Pi reads user-level servers from `~/.pi/agent/mcp.json` and project servers from `.pi/mcp.json` (project trust required). `${NAN_API_KEY}` is substituted from the environment by Pi — never paste a real key into the file.

Alternatively, from a shell: `pi mcp add rhizoma -- python3 /absolute/path/to/tools/mcp/rhizoma_mcp.py`. Tools then appear to the model under the `mcp__rhizoma__` prefix — `mcp__rhizoma__smart_search`, `mcp__rhizoma__find_related`, and so on.

## Where each capability points

`embed` and `rerank` are resolved independently — base URL, credential and model, first match wins — and the server reads them from the environment it inherits. The generic names are `RHIZOMA_*` (`RHIZOMA_EMBED_BASE_URL`, `RHIZOMA_EMBED_MODEL`, `RHIZOMA_EMBED_API_KEY`, `RHIZOMA_RERANK_BASE_URL`, `RHIZOMA_RERANK_MODEL`, `RHIZOMA_RERANK_API_KEY`, `RHIZOMA_PROVIDER`, `RHIZOMA_TIMEOUT`, `RHIZOMA_MAX_RETRIES`, `RHIZOMA_MAX_RETRY_WAIT`), and the legacy chain keeps working field by field: an explicit `RHIZOMA_*` wins, then `JAI_CTX_*`, then the `NAN_*` names below.

| Variable | Falls back to | Meaning |
|---|---|---|
| `NAN_EMBED_BASE_URL` | `NAN_BASE_URL` → `https://api.nan.builders/v1` | embeddings endpoint |
| `NAN_EMBED_API_KEY` | `NAN_API_KEY` | embeddings credential |
| `NAN_EMBED_MODEL` | `qwen3-embedding` | embeddings model |
| `NAN_EMBED_INSTRUCTION` | unset → off | query-side task instruction: `Instruct: <instruction>` + `Query: <text>` on texts embedded as a query, never on documents |
| `NAN_EMBED_MAX_CHARS` | unset → off | pre-embedding text cap, in **characters**, applied per text (queries included, never the rerank texts); unset, blank, `0` or negative means off |
| `NAN_RERANK_BASE_URL` | `NAN_BASE_URL` → `https://api.nan.builders/v1` | rerank endpoint |
| `NAN_RERANK_API_KEY` | `NAN_API_KEY` | rerank credential |
| `NAN_RERANK_MODEL` | `rerank` | rerank model |

**Local Jai inference is the complete local integration, for both capabilities.** A base URL on loopback (`localhost` / `127.0.0.1` / `::1`) needs **no API key** — the request goes out without an `Authorization` header — so the local omlx server at `http://127.0.0.1:8082/v1` covers embeddings and rerank end to end: `Qwen3-Embedding-8B-4bit-DWQ` for embeddings and `Qwen3-Reranker-0.6B` for rerank, the preset the shipped `pi/rhizoma/settings.example.json` pins (`localOnly: true`, both base URLs on loopback, both model ids, keyless). `scripts/` — including the `scripts/nan_api_key.sh` key helper — is local-only material kept out of version control by owner decision: a clone ships none and the install succeeds without it, and the helper is only for a remote keyed provider.

Local embeddings, remote rerank:

```bash
export NAN_BASE_URL="https://api.nan.builders/v1"          # what rerank falls back to
export NAN_EMBED_BASE_URL="http://127.0.0.1:8000/v1"        # embeddings: the local server
export NAN_EMBED_MODEL="qwen3-embedding"
export NAN_EMBED_API_KEY="<whatever key your local server expects>"
export NAN_RERANK_API_KEY="<rerank key>"
```

With only `NAN_BASE_URL` + `NAN_API_KEY` set, both capabilities use that single endpoint and that single key. `NAN_TIMEOUT`, `NAN_MAX_RETRIES` and `NAN_MAX_RETRY_WAIT` stay shared.

### From a plugin settings file

Nothing above has to be exported by hand when the capability is reached through the plugin: its settings file — `~/.pi/agent/rhizoma.json`, or whatever `RHIZOMA_SETTINGS` points at — carries the same split, and `tools/settings/settings_bridge.py` converts one key to one variable, so the two capabilities move independently. The bridge's `MAPPING` is the whole list and the single conversion, so the two routes cannot drift. `null` means "emit nothing", so the capability falls back exactly as if the variable were unset. The full settings table is in [pi/rhizoma/README.md](../pi/rhizoma/README.md).

The bridge refuses what does not belong in a settings file:

- **Credential-shaped names** are rejected (shape, not meaning): `apikey` squashed of case and separators anywhere in the name; `token`, `secret`, `password` or `passwd` as a whole snake/kebab segment; a camelCase name whose trailing word is `Key`, `Token`, `Secret`, `Password` or `Passwd`. A name that only *carries* the word (`maxTokens`, `tokenBudget`) is not refused as a credential — it fails as the unknown key it is. One documented residual: the singular compound `maxToken` is refused as a credential on purpose, and the test pins that.
- **URLs** must be `http(s)` with a host and must not carry user info.
- **Types are enforced**: a JSON `true`/`false` is refused wherever an integer is expected (`rerankDepth`, `topK`, `timeoutSeconds`, `maxRetries`, `embedMaxChars`), because `isinstance(True, int)` is true in Python.
- **String values stay on one line**: the bridge prints one `KEY=value` line per variable and the plugin splits that output on newlines, so a value carrying a line break or a NUL would inject another variable — including a credential — past every name check.

Both refusals exit non-zero with a `Validation Error` naming the setting, which the plugin reports instead of loading on defaults.

## Loadable tools and the context mode

| Variable | Settings key | Default | Effect |
|---|---|---|---|
| `RHIZOMA_ENABLE_SMART_SEARCH` | `enableSmartSearch` | enabled | `false` retires `smart_search` |
| `RHIZOMA_ENABLE_FIND_RELATED` | `enableFindRelated` | enabled | `false` retires `find_related` |
| `RHIZOMA_ENABLE_BUILD_CONTEXT` | `enableBuildContext` | enabled | `false` retires `build_context` |
| `RHIZOMA_ENABLE_PROSPECTIVE_DUE` | `enableProspectiveDue` | enabled | `false` retires `prospective_due` |
| `RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS` | `enableTransactiveWhoKnows` | enabled | `false` retires `transactive_who_knows` |
| `RHIZOMA_ENABLE_SCHEMA_DERIVE` | `enableSchemaDerive` | enabled | `false` retires `schema_derive` |
| `RHIZOMA_MODE` | `rhizomaMode` (legacy `jaiContextMode`) | `read` | `read` delegates and writes nothing; `full` lets `src/rhizoma.py` own its sidecars |
| `RHIZOMA_WIKI_PATH` | `jaiWikiPath` | `~/.engram/smart-retrieval/jai-context/wiki.json` | where `full` keeps its note rows |
| `RHIZOMA_SIDECAR_PATH` | `jaiSidecarPath` | `~/.engram/smart-retrieval/jai-context/provenance.json` | where `full` keeps its provenance ledger |

Absent or `null` means enabled, so nothing changes by default, and the result contracts are the same in both modes. `smart_search` and `find_related` keep their legacy env spellings (`JAI_CTX_ENABLE_SMART_SEARCH`, `JAI_CTX_ENABLE_FIND_RELATED`) behind the new heads; the four newer tools never had one, and none is invented.

### Per-scope publication and refusal

The server publishes only the tools the resolved configuration enables for the workspace it serves (`RHIZOMA_WORKSPACE`, else the process working directory). One decision feeds both surfaces: a disabled tool is **hidden from `tools/list` and refused on call** — a hard boundary, not just omission. Resolution order, first layer that decides wins: environment (`RHIZOMA_*`, including `RHIZOMA_ENABLE_*`) beats the workspace settings file, which beats the global settings file chain (`~/.pi/agent/rhizoma.json`, then the legacy files).

The workspace layer is `.rhizoma.json`, found by walking up from the workspace directory to the nearest one, so subdirectories inherit the rule. A per-session narrowing, `RHIZOMA_TOOL_DENY` (comma-separated tool names), removes tools for this process only and never edits any stored rule.

The refusal texts are shipped and byte-identical; the one additive extension names the workspace settings file when the workspace file is what decided, because that is the surface the caller may not have in hand:

```text
Tool '<name>' is disabled. Set RHIZOMA_ENABLE_<TOOL>=true in the environment, or "<enableKey>": true in the plugin settings file, to load it.
Disabled by the workspace settings file <path>.        <- appended only when the workspace file decided
```

A tool removed by the per-session narrowing gets its own text naming the session variable, because setting the stored switch would not bring the tool back:

```text
Tool '<name>' is not served in this session: RHIZOMA_TOOL_DENY denies it for this process only and never edits the stored rule. Remove '<name>' from RHIZOMA_TOOL_DENY (or unset it) to serve it again.
```

A typo never hides a tool: an unrecognised value for a switch is reported on stderr naming the variable and the accepted spellings, and the tool stays enabled. `rhiz capabilities` prints the machine readout of the same resolution — `kind: rhizoma.capabilities`, contract fingerprint, per-capability `enabled` / `source` / `source_path`, denied tools, published tools — and never grants anything.

### Output guardrail metadata

When the `outputGuardrail` capability (`RHIZOMA_OUTPUT_GUARDRAIL`, default off) is on, the MCP server runs the shipped stdlib guardrail (`src/rhizoma/surfaces/mcp_guardrail.py`) over a tool result's untrusted text: every string field is fenced in the documented delimiters `<<RHIZOMA-UNTRUSTED>> … <<RHIZOMA-UNTRUSTED-END>>` and the findings are recorded in a `guardrail` metadata key added to the result (the content keys become `content` + `guardrail`). With the capability off — the default — the result is exactly what it was: no `guardrail` key, byte-identical to the pre-guardrail server. A scan never raises into the tool path.

## Installed extension copies are generated artifacts

The extension that a host loads is a copy of `pi/rhizoma/` in this repository. Sync it instead of editing it, so the running tool can never be older than the source:

```bash
python3 tools/settings/sync_installed_extension.py           # copy, report OK
python3 tools/settings/sync_installed_extension.py --check   # compare only
```

The script copies exactly the three files the extension loads and documents (`index.ts`, `settings.example.json`, `README.md`) into `~/.gentle-shell/agent/extensions/rhizoma` and `~/.pi/agent/extensions/rhizoma`. It never reads or writes an installed `settings.json` and never touches `scripts/`. A sync creates a missing installed extension directory; under `--check` a missing directory is reported as `DRIFT` and nothing is created. `scripts/` is local-only material kept out of version control by owner decision (the `nan_api_key.sh` key helper is only for a remote keyed provider: the shipped loopback Jai inference is keyless), so no copy from this repository ships one.

Exit codes: `0` in sync (or, without `--check`, successfully synced); `1` `--check` found drift and nothing was written; `2` a source file is missing, an installed directory could not be created, or a copy failed.

## Caches

Embeddings and rerank scores are cached the same way, because both are content-addressed and persist across processes:

- **Embedding cache** — SHA-256 of the provider fingerprint + text. The fingerprint covers everything that changes the vector space (provider, embed model, embed base URL), so changing the embed model or endpoint starts a fresh set of entries, while changing the rerank endpoint or model leaves every stored vector valid. Default path `~/.engram/smart-retrieval/embeddings.json`; `NAN_CACHE_PATH=/some/file.json` moves it, `-` / `off` disables the disk cache (in-memory only). Saves are atomic and never raise; a corrupt cache file is treated as empty, so a damaged cache costs one re-embedding instead of a failed search.
- **Rerank score cache** — SHA-256 of the **rerank** fingerprint plus the query text and every document's content. A cache hit is quality-neutral by construction: it can only remove the latency, never change a number. Default is the embedding cache's sibling (`~/.engram/smart-retrieval/rerank.json`); `NAN_RERANK_CACHE_PATH` moves it, `-` / `off` disables it. Same atomic, never-raises contract.

No credential is part of any cache key or file. The plugin settings `cachePath` and `rerankCachePath` set the two variables; `settings_bridge.py` is the single mapping.

## Fallback story

- If no embed credential is available (`NAN_EMBED_API_KEY` or `NAN_API_KEY`) and the embed endpoint is not loopback, it falls back to `KeywordProvider` automatically. A loopback embed endpoint (local Jai inference / omlx) is available keyless, so it needs no credential at all.
- An unreachable embed endpoint still returns keyword-ranked rows with a `degraded_reason`, and the server keeps serving.
- If `src/sources.py` or the Engram DB is missing, `smart_search` returns an actionable error message instead of failing silently.

## Verification

Once registered, check it inside a Pi session using the `/mcp` command.