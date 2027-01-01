# Rhizoma

![Rhizoma](assets/rhizoma-logo-banner.png)

*The root network that remembers.* Rhizoma stores agent memories in SQLite,
searches them by keyword and packs results into a token budget. No model, API key
or network is needed for keyword search. Embeddings and reranking are optional.

[Release 2.7.0](CHANGELOG.md#270---2027-01-01) · [Unreleased changes](CHANGELOG.md#unreleased) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

## Try it without migrating anything

Use Rust 1.85 or newer for the default build and a populated Cargo cache or vendored dependencies.
These examples use the current source tree. Run them from the repository root.

```bash
cargo build --locked --offline -p rhizoma-cli --bin rhiz
rhiz=./target/debug/rhiz
store="$(mktemp -d)/demo.sqlite3"
"$rhiz" remember --store "$store" --type knowledge --content "The release decision is recorded in the changelog."
"$rhiz" search --store "$store" --query "release decision" --top-k 5
"$rhiz" context --store "$store" --query "release decision" --max-tokens 512
```

`--store` selects the database for these commands. Configured providers and
opt-in usage recording still apply. `remember --undo` reverses the latest
journalled write only if the store has not drifted. Use `rhiz COMMAND --help`
for options. Commands return JSON (JSONL for `search --batch`); exit codes are
`0` success, `1` validation or runtime error, `2` usage error.

## Install and connect

```bash
./install.sh --dry-run
./install.sh
./install.sh --check
rhiz version
rhiz doctor --no-probe
```

The installer builds offline with `--locked` and installs `rhiz`, its legacy
alias `jai-ctx` and `rhizoma-mcp` into `~/.local/bin`. Add this directory to
`PATH`. `--check` reports package versions; `rhiz version` identifies the build.
See `./install.sh --help` for `--prefix`, `--no-build`, explicit cache population
with `--allow-online-fetch` and `--uninstall`, which restores backed-up legacy shims.

| Interface | Start here |
| --- | --- |
| Pi or Gentle Shell | `./install.sh --extensions` installs the [extension](pi/rhizoma/README.md) without rewriting settings or migrating memories. Restart the host to load it. |
| MCP | Run `rhizoma-mcp` over stdio. `smart_search` returns ranked results in `content[0]` and per-hit evidence in `content[1]`. |
| Studio | `rhiz studio` starts a read-only UI at `http://127.0.0.1:8765` by default. |
| Graph viewer | `rhiz export-view` produces `rhizoma-view/1`. The [GPUI viewer](gpui-memory-view/README.md) also accepts `jai-memory-view/1`. |

## Search and privacy

For large candidate pools, Rhizoma can select just the prefix needed for reranking.
The reranker receives the same documents in the same order as a full sort, including ties.
This changes selection cost, not the relevance formula or the number of model calls.

- **Scope:** `search --expand` checks agent access and scope before ranking, even
  offline. Ordinary keyword search is not an access boundary. Project metadata
  alone does not isolate records.
- **Semantic expansion:** With consent, `--expand` can find matches without shared
  words (minimum cosine similarity 0.60). A cold search can send all readable,
  in-scope candidates to the embedder. Narrow with `--scope`. Above 256 documents
  or 512 KiB of text it falls back to keyword matches. Expanded and model-backed
  searches exclude quarantined records; Studio and local keyword review can inspect them.
- **Adaptive filtering:** `RHIZOMA_ADAPTIVE_FILTER=1` (settings `adaptiveFilter`, off by
  default) adds an opt-in stage behind search that thresholds candidates with
  `tau(q)=max(tau_min, mu_s - alpha*sigma_s)` and reuses the audited dedup rule. The
  default path is unchanged; when enabled, server search and `context --max-tokens`
  run the stage.
- **Providers:** Loopback endpoints can run without a key; remote endpoints require
  one. Set `RHIZOMA_LOCAL_ONLY=1` to reject non-loopback endpoints. `doctor` then
  skips disallowed probes before DNS resolution and checks resolved addresses.
  `--no-probe` skips all network checks. Models are never downloaded implicitly.
- **Studio:** Loopback is not authentication. Studio checks the host and origin.
  `rhiz studio --admin` enables allowlisted writes with a per-session token.
- **Validity:** `search --validity-at-ms` annotates visible versions without changing
  rank or reconstructing history. It cannot be combined with `--batch`.

## Imports and diagnostics

**Installation does not switch memory systems.** Keep Engram in place until an
explicit cutover. To inspect an export without importing it, use
`rhiz migrate-rust --stage probe --from export.json`. Omitting `--stage` starts
the full migration, including writes. Always specify the intended target with
`--store`; the migration default is `~/.local/share/rhizoma2/store.sqlite3`.

- **Drift:** `migrate-rust --stage drift --from export.json --store PATH` compares
  fingerprints, not individual rows. Keep the store closed. A pending WAL needs
  `--import-report` evidence or may yield `unknown`.
- **Usage:** Recording is opt-in and local. `rhiz version` and `doctor` report the
  first dated `X.Y.Z` release in the changelog plus the Git revision (`unknown`
  if unavailable). A change in that identity starts a new epoch. Uncommitted edits
  and builds from the same unversioned archive are indistinguishable. Legacy
  `0.1.0` epochs can contain multiple builds.
- **Coverage:** `rhiz usage queries --ledger PATH --enabled` counts matching rows
  with and without text by epoch, after pruning and test filters but before `--top`.
  `count` is the returned size. Tag synthetic probes with `NAN_TELEMETRY_MODE=test`.
- **Sync:** Authenticate senders independently. Before compaction, synchronize
  every peer or retain the required files from each author.

## Optional Rust features

[Gaia](rhizoma-consolidation/src/gaia/mod.rs) requires opt-in for writes. Its
planner is deterministic. A caller can inject a consented model hook; failed or
invalid proposals fall back to the planner. `rhizoma-ai/local-inference` and
`rhizoma-extensions/sandbox` are optional builds, not permission grants.

- [BatchPacer](rhizoma-ai/src/pacing.rs) limits sequential jobs per quota pool,
  not interactive search. Disable internal retries to count every attempt.
- [Planning preview](rhizoma-planning/src/preview.rs) orders authorized intentions
  without executing them. A shared scope is not a grant.
- [Checkpoint evaluation](rhizoma-retrieval/src/evaluation.rs) measures recall,
  contradictions, forgetting and relevant hits per 1,000 supplied tokens.
  A hit leaving the top k does not mean the underlying record was deleted.

## Verify locally

Use Rust 1.88 or newer for the current test dependencies. The optional Wasmtime
sandbox and `--all-features` require Rust 1.98 or newer.

```bash
cargo fmt --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
```

For an optional local measurement, see [Contributing](CONTRIBUTING.md). The loopback
harness reports `MEASURED` only when the cold search and all five warm searches
run the semantic stage. `SKIP` is not a latency result.

## License

Source-available under [Apache 2.0-NC](LICENSE) (SPDX `LicenseRef-Apache-2.0-NC`).
