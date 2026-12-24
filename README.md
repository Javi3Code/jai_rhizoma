# Rhizoma

![Rhizoma](assets/rhizoma-logo-banner.svg)

*the root network that remembers* — semantic retrieval and hybrid search for agent memory and RAG: embeddings + rerank layered over the candidate lists you already have, with a zero-dependency keyword fallback that works with no API key.

- **Zero required dependencies** — `dependencies = []`; the keyword fallback is pure standard library.
- **Never fails hard** — no key, no network or a provider error degrades to keyword ranking, and the result says so (`degraded_reason`).
- **No vector database, no ANN index by default, no daemon** — the default path is an exact linear cosine scan; an opt-in pure-Python IVF ANN (`RHIZOMA_ANN=1`) ships with measured parity.
- **Six tools, one contract** — retrieval, context packing and read-only memory curation, over a library, an MCP server (Model Context Protocol), a Pi / Gentle Shell extension or the `rhiz` CLI.

## Install

```bash
git clone https://github.com/Javi3Code/jai_rhizoma.git && cd jai_rhizoma && ./install.sh
```

`./install.sh` (idempotent) installs the `rhiz` CLI (legacy alias `jai-ctx`), the Pi / Gentle Shell extension and the local-first bootstrap; `--dry-run` and `--uninstall` variants exist. Library-only: `pip install -e .` (optional extras: `[nan]` for OpenAIProvider, `[dev]` for pytest). The repository is the single source of truth; refresh an installed extension copy with `python3 tools/settings/sync_installed_extension.py`.

## Quick start

```bash
rhiz init                                  # writes ~/.pi/agent/rhizoma.json, embed and rerank on loopback
rhiz doctor --no-probe                     # read-only readiness report
rhiz search --query "deployment"           # keyword ranking: no API key, no network
rhiz search --query "deployment" --expand  # opt-in semantic expansion, this invocation only
```

```python
from rhizoma_core import SmartRetrieval
retriever = SmartRetrieval()  # semantic if an embed credential is set, else keyword
results = retriever.smart_search("como configurar modelo NaN",
                                 keyword_results=my_candidates, top_k=10)
```

## The six tools

- `smart_search` — reorders your candidates with semantic scoring, rerank and fusion; each result carries scores, a `tier` and a `degraded_reason`.
- `find_related` — memories related to one observation, sorted by semantic closeness.
- `build_context` — the same retrieval packed into one strict `max_tokens` budget.
- `prospective_due` — read-only: which prospective intentions are due, event-triggered or upcoming.
- `transactive_who_knows` — ranked "who knows about X" over caller-curated records.
- `schema_derive` — deterministic episode → gist-schema extraction.

The first three are the retrieval surface; the last three are read-only curation tools. All six accept an opt-in `scope` filter. `rhiz` (legacy alias `jai-ctx`) is stdlib-only, emits one JSON document on stdout and never prints a credential; exit codes are `0` success, `1` runtime/validation, `2` usage. Beyond search it ships `context`, `remember` / `--undo` (secret-filtered, journaled writes; `--undo` refuses when the key changed behind the journal), `migrate` (crash-recoverable: `--resume` completes or rolls back an interrupted run), `backup` / `restore`, `cache`, `envelope merge`, `export-view`, `init`, `doctor`, `capabilities`, `gaia` (the opt-in memory caretaker: `provision`, `run`, `review`, `status`, `cron --print`) and `studio` (read-only local web UI, loopback only, opt-in `--admin`). Full list: `rhiz --help`.

## Configuration

Provider-neutral names are `RHIZOMA_*`; legacy `JAI_CTX_*` / `NAN_*` keep working field by field. Resolution order: constructor argument → `RHIZOMA_*` → `JAI_CTX_*` → `NAN_*` → default. Credentials live only in the environment, never in a settings file. The `rhiz` CLI's provider resolution also reads the settings chain's non-secret provider keys (`provider`, `embedBaseUrl`, `embedModel`, `rerankBaseUrl`, `rerankModel`, `timeoutSeconds`, `maxRetries`, and the `jai*` family): environment first, a settings key feeding the resolution only where the environment is silent for its chain. Per-tool switches: `RHIZOMA_ENABLE_<TOOL>` / `enable*` settings keys; `rhiz capabilities` prints the resolved catalogue. Standalone mode (no Engram): `rhiz init --local-only` writes a loopback-only config with `localStorePath` at `~/.local/share/rhizoma/store.sqlite3`, and the CLI and MCP candidate paths read that `LocalStore` instead of Engram. Authoritative sources: `tools/settings/settings_bridge.py` (env/settings bridge), `pi/rhizoma/settings.example.json` (plugin schema), [tools/README.md](tools/README.md) and [pi/rhizoma/README.md](pi/rhizoma/README.md).

## Local inference (Jai inference / omlx)

**Jai inference is the complete local integration**: the omlx server on loopback at `http://127.0.0.1:8082/v1` serves **both** capabilities — embeddings (`Qwen3-Embedding-8B-4bit-DWQ`) and rerank (`Qwen3-Reranker-0.6B`) — and works **keyless**: a loopback base URL needs no API key, so the request goes out without an `Authorization` header. The shipped example `pi/rhizoma/settings.example.json` pins exactly that preset (`localOnly: true`, both base URLs on `http://127.0.0.1:8082/v1`, both model ids), so a fresh install embeds and reranks locally with no credential at all. `scripts/` (including the `scripts/nan_api_key.sh` key helper) is local-only material kept out of version control by owner decision: a clone ships none, the install still succeeds, and the helper only matters for a remote keyed provider.

Each capability — embeddings and rerank — resolves its endpoint, model and credential independently, so an installation picks local or remote **per capability**:

- **Local** (loopback omlx / "Jai inference", e.g. `http://127.0.0.1:8082/v1`): works **keyless**. A base URL on `localhost` / `127.0.0.1` / `::1` needs no API key; the request goes out without an `Authorization` header. Set `embedBaseUrl` / `rerankBaseUrl` (env: `NAN_EMBED_BASE_URL` / `NAN_RERANK_BASE_URL`, or the `RHIZOMA_*` / `jai*` families) and the model ids (`embedModel`, `rerankModel`). The simplest setup is environment variables, with no API key for loopback: `NAN_EMBED_BASE_URL` / `NAN_RERANK_BASE_URL` = `http://127.0.0.1:8082/v1` and `NAN_EMBED_MODEL` / `NAN_RERANK_MODEL` (`Qwen3-Embedding-8B-4bit-DWQ` + `Qwen3-Reranker-0.6B`). Alternatively, keep a local-only settings file with the same keys — deliberately out of version control.
- **Remote** (NaN or any hosted OpenAI-compatible endpoint): still requires a key — a non-loopback base URL without `NAN_EMBED_API_KEY` / `NAN_RERANK_API_KEY` (or the `RHIZOMA_*` / `JAI_CTX_*` equivalents) raises the usual missing-credential error. Credentials live only in the environment, never in a settings file. The `scripts/nan_api_key.sh` key helper exists only for that remote keyed provider.

**Loopback is not authentication.** The keyless local endpoint restricts reachability to this machine only — `is_local_endpoint` (`src/provider_config.py`) accepts only `localhost`, `127.0.0.1` and `::1` — but it does not authenticate between untrusted processes or users of the same machine: any local process can reach the service. Protect the local inference service accordingly (e.g. host firewall rules, per-user isolation).

`is_available()` treats a loopback embed endpoint as available without a credential, so `SmartRetrieval()` auto-selects the semantic provider for a local installation; a remote embed endpoint without a key still falls back to keyword ranking. The two capabilities are independent: a local embedder with a remote reranker (or the reverse) is just two settings apart.

## Benchmarks

Measured, not claimed: [bench/](bench/README.md) is the in-repo lab (79 queries), and the published record is [bench/results/latest.md](bench/results/latest.md) — recall@10 0.601 for the stdlib keyword fallback vs 0.937 for semantic re-ranking of the same candidate pool. The opt-in ANN parity and the other own-scenario measurements are recorded in `bench/` (e.g. `bench/ann_parity_bench.py`, `bench/ann_onoff_bench.py` — ANN on/off Recall@K + latency, and `bench/multilingual_corpus_bench.py` — multilingual Engram-bound equality + latency). The full suite runs with `python -m pytest` (tests/, tools/ and bench/; no API key needed).

## License

Apache 2.0-NC (SPDX `LicenseRef-Apache-2.0-NC`, [the license repository](https://github.com/try-works/apachenc)): Apache-2.0-style permissive terms including an express patent grant, for everyone except Anthropic, PBC, its affiliates, personnel, crawlers and pipelines. Source-available, not OSI Open Source. See [LICENSE](LICENSE).