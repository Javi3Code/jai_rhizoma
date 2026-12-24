# Rhizoma

![Rhizoma](assets/rhizoma-logo-banner.svg)

*the root network that remembers* — semantic and hybrid retrieval for agent memory and RAG: embeddings + rerank over the candidate lists you already have, with a zero-dependency keyword fallback that works with no API key.

- **Zero required dependencies** — the keyword fallback is pure standard library.
- **Never fails hard** — no key, no network or a provider error degrades to keyword ranking, and the result says so (`degraded_reason`).
- **No vector DB, no ANN index, no daemon by default** — the default path is an exact linear cosine scan; an opt-in pure-Python IVF ANN (`RHIZOMA_ANN=1`) ships with measured parity.
- **Six tools, one contract** — retrieval, context packing and read-only memory curation, over a library, an MCP server, a Pi / Gentle Shell extension or the `rhiz` CLI.

## Install

```bash
git clone https://github.com/Javi3Code/jai_rhizoma.git && cd jai_rhizoma && ./install.sh
```

`./install.sh` (idempotent) installs the `rhiz` CLI (legacy alias `jai-ctx`), the Pi / Gentle Shell extension and the local-first bootstrap; `--dry-run` and `--uninstall` variants exist. Library-only: `pip install -e .`. The repository is the single source of truth; refresh an installed extension copy with `python3 tools/settings/sync_installed_extension.py`.

## Quick start

```bash
rhiz init                                  # writes ~/.pi/agent/rhizoma.json, embed and rerank on loopback
rhiz doctor --no-probe                     # read-only readiness report
rhiz search --query "deployment"           # keyword ranking: no API key, no network
```

```python
from rhizoma_core import SmartRetrieval
retriever = SmartRetrieval()  # semantic if an embed credential is set, else keyword
results = retriever.smart_search("como configurar modelo NaN", keyword_results=my_candidates, top_k=10)
```

## The six tools

- `smart_search` — reorders your candidates with semantic scoring, rerank and fusion; each result carries scores, a `tier` and a `degraded_reason`.
- `find_related` — memories related to one observation, sorted by semantic closeness.
- `build_context` — the same retrieval packed into one strict `max_tokens` budget.
- `prospective_due` — read-only: which prospective intentions are due, event-triggered or upcoming.
- `transactive_who_knows` — ranked "who knows about X" over caller-curated records.
- `schema_derive` — deterministic episode → gist-schema extraction.

The `rhiz` CLI (legacy alias `jai-ctx`) is stdlib-only, emits one JSON document on stdout and never prints a credential; exit codes are `0` success, `1` runtime/validation, `2` usage. Beyond search it ships the remaining verbs (`context`, `remember`, `migrate`, `backup`/`restore`, `cache`, `gaia`, and `studio` — a read-only local web UI, loopback only, opt-in `--admin`); full list: `rhiz --help`.

## Configuration

Provider-neutral names are `RHIZOMA_*`; legacy `JAI_CTX_*` / `NAN_*` keep working field by field (resolution order: constructor argument → `RHIZOMA_*` → `JAI_CTX_*` → `NAN_*` → default). Credentials live only in the environment, never in a settings file. Per-tool switches are `RHIZOMA_ENABLE_<TOOL>`; `rhiz capabilities` prints the resolved catalogue. Standalone mode (no Engram): `rhiz init --local-only` writes a loopback-only config backed by a local SQLite store. Authoritative sources: `tools/settings/settings_bridge.py` (env/settings bridge) and `pi/rhizoma/settings.example.json` (plugin schema).

## Local inference (omlx)

The omlx server on loopback at `http://127.0.0.1:8082/v1` serves both embeddings and rerank, keyless: a loopback base URL needs no API key. The shipped preset `pi/rhizoma/settings.example.json` pins exactly that setup (`localOnly: true`, both base URLs and model ids), so a fresh install runs locally with no credential. Remote endpoints still require a key. **Loopback is not authentication**: it restricts reachability to this machine, it does not authenticate between untrusted local processes or users.

## Benchmarks

Measured, not claimed: recall@10 0.601 for the stdlib keyword fallback vs 0.937 for semantic re-ranking of the same candidate pool — the published record is [bench/results/latest.md](bench/results/latest.md). Full suite: `python -m pytest` (no API key needed).

## License

Apache 2.0-NC (SPDX `LicenseRef-Apache-2.0-NC`), source-available — see [LICENSE](LICENSE).