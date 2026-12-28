# Rhizoma

![Rhizoma](assets/rhizoma-logo-banner.png)

*The root network that remembers.* Rhizoma gives agents a local SQLite memory store,
keyword search and token-budgeted context. It runs without a model, API key or network.
Embeddings and reranking are optional. Use the Rust CLI, a stdio MCP server or Studio.

[Latest release: 2.5.0](CHANGELOG.md#250---2026-12-27) · [Unreleased changes](CHANGELOG.md#unreleased) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

## Build and run

Use Rust 1.85 or newer. Offline builds need a populated Cargo cache or vendored
dependencies. The workspace uses the committed `Cargo.lock`.

```bash
cargo build --locked --offline -p rhizoma-cli --bin rhiz
./target/debug/rhiz --help
./target/debug/rhiz remember --help
./target/debug/rhiz search --help
```

With an existing store, replace the example path and query:

```bash
./target/debug/rhiz search --store ./store.sqlite3 --query "release decision" --top-k 5
```

Use `context` for a token budget, `remember` to write a validated memory, and
`remember --undo` to undo the latest journalled write if the store has not drifted.
CLI commands return JSON on stdout (JSONL for `search --batch`). Exit codes are
`0` for success, `1` for runtime or validation errors and `2` for usage errors.

## Check the evidence (unreleased)

These examples use the current source tree, not the 2.5.0 binaries.

```bash
./target/debug/rhiz migrate-rust --stage drift --from export.json --store ./store.sqlite3
./target/debug/rhiz search --store ./store.sqlite3 --query "release decision" --validity-at-ms 1798761600000
```

- **Has the source changed?** Drift compares an explicit source with a recorded
  import without importing anything. Keep the store closed throughout. Results are
  `matching`, `changed`, `not_imported` or `unknown`. A pending WAL needs explicit
  fallback evidence (`--import-report report.json`) or returns `unknown`. Matching
  fingerprints do not verify individual records.
- **Different wording?** With an embedding provider configured, try
  `rhiz search --query "fix my car" --expand`. Semantic plans also consider
  memories with no words in common (minimum cosine similarity 0.60).
  This can send the local agent's entire
  readable, in-scope candidate set to the configured embedder on a cold search.
  Use `--scope` to narrow it. Above 256 eligible documents or 512 KiB of text,
  expansion falls back to keyword matches. Even without a provider, `--expand`
  applies authorization and `--scope` before selecting the top results. It
  scans eligible rows without keeping the whole store in memory. Expanded
  and model-backed searches exclude quarantined records. Studio and ordinary
  local keyword search still support reviewing these records.
- **Is the decision current?** `--validity-at-ms` annotates visible versions at an
  explicit epoch millisecond without changing rank. It does not reconstruct past
  versions and cannot be combined with `--batch`.
- **Why this result?** MCP `smart_search` keeps the ranked array in `content[0]`.
  Read `content[1]` for per-hit signals and degradation reasons.
- **What can be planned?** Rust's opt-in [`preview_plan`](rhizoma-planning/src/preview.rs)
  orders pending intentions by dependency and reports omissions without executing
  anything. The caller must authorize the inputs first. A shared scope is not a grant.
- **How does recall change?** [`evaluate_checkpoints`](rhizoma-retrieval/src/evaluation.rs)
  compares labelled results for the same query over time. It reports recall@k,
  contradictions, forgetting and relevant hits per 1,000 supplied tokens. Forgetting
  means a previously recovered, still-relevant hit left the top k, not that it was deleted.

## Install and connect

`./install.sh --check` inspects the installation without changing it. `./install.sh`
builds offline and installs `rhiz`, the legacy `jai-ctx` alias and `rhizoma-mcp`
into `~/.local/bin`. See `./install.sh --help` for `--dry-run`, `--prefix`,
`--no-build`, explicit `--allow-online-fetch` and `--uninstall`. The installer backs
up replaced legacy shims and restores them on uninstall.

| Interface | How to start |
| --- | --- |
| Studio | `rhiz studio` starts the read-only UI at `http://127.0.0.1:8765` by default. |
| MCP | Configure your client to run `rhizoma-mcp` over stdio. Tool names and input schemas remain compatible. |
| Gentle Shell + Engram | `./install.sh --extensions` (alias `--gentle-shell`) installs the [Rust-backed extension](pi/rhizoma/README.md) without rewriting user settings. |
| Standalone viewer | `rhiz export-view` produces `rhizoma-view/1`. The [GPUI viewer](gpui-memory-view/README.md) also accepts `jai-memory-view/1`. |

`rhiz migrate-rust` reads Engram sources into the canonical store (default
`~/.local/share/rhizoma2/store.sqlite3`). Start with `--stage probe --from export.json`
to inspect a source. Omitting `--stage` runs the full migration, including writes.

## Privacy and optional features

- **Studio:** Loopback is not authentication. Studio checks the loopback host and
  origin. `rhiz studio --admin` enables an allowlist of write routes protected by
  a per-session token printed to the local console.
- **Inference:** Providers require consent. Loopback endpoints such as
  `http://127.0.0.1:8082/v1` can run without a key; remote endpoints require one.
  The deterministic keyword path remains available without a provider. Set
  `RHIZOMA_LOCAL_ONLY=1` to refuse non-loopback endpoints. No implicit model downloads.
- **Telemetry:** Redacted diagnostics stay local. The usage ledger is opt-in.
- **Sync:** For local file exchange, authenticate the sender independently. Before
  compaction, synchronize all peers or retain the required author files.
- **Build features:** `rhizoma-ai/local-inference` and `rhizoma-extensions/sandbox`
  are opt-in. The Wasmtime sandbox needs its own dependencies cached or vendored.

### Pacing sequential batch jobs

Use one [`BatchPacer`](rhizoma-ai/src/pacing.rs) per upstream quota pool.
At 120 requests/minute, starts are at least 500 ms apart. `try_start` never sleeps;
`run` returns the required delay without sending if it exceeds the wait budget.
`started()` includes failed calls and `waited()` measures local sleep only. Supply
cooldowns with `defer_for` and disable internal retries to count every attempt.
The helper does not read proxy limits or change interactive search.

## Verify locally

```bash
cargo fmt --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
```

See [Contributing](CONTRIBUTING.md) for standalone checks and benchmark guidance.

## License

Source-available under [Apache 2.0-NC](LICENSE) (SPDX `LicenseRef-Apache-2.0-NC`).
