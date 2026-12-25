# Rhizoma — Pi / Gentle Shell extension (Rust era)

Minimal host bridge for **Rhizoma 2.0**. `index.ts` registers the Rust
`rhizoma-mcp` binary as the stdio MCP server under the key `rhizoma`, so the
host exposes `mcp__rhizoma__smart_search`, `mcp__rhizoma__find_related`,
`mcp__rhizoma__build_context`, `mcp__rhizoma__prospective_due`,
`mcp__rhizoma__transactive_who_knows` and `mcp__rhizoma__schema_derive` (plus the additive multi-agent tools the Rust server publishes:
`agent_memory_list`, `agent_memory_read`, `agent_share_grant`). There
is no Python dependency, no Python shim and no settings bridge: retrieval,
storage, observability and tool schemas all live in the Rust workspace.

## Install (Gentle Shell and Pi)

The repository `pi/rhizoma/` is the single source of truth; the host copies
under `~/.gentle-shell/agent/extensions/rhizoma` and
`~/.pi/agent/extensions/rhizoma` are generated artifacts synced by the opt-in
installer flag:

```bash
./install.sh --extensions            # build/install rhiz + jai-ctx, then sync this extension
./install.sh --extensions --dry-run  # show the plan, touch nothing
./install.sh --check                 # report binary state and extension state
./install.sh --uninstall             # remove only installer-owned extension copies (foreign files are backed up/restored)
```

`--gentle-shell` is an alias of `--extensions`. The sync is idempotent,
writes each file atomically, never overwrites settings files such as
`~/.pi/agent/rhizoma.json`, and never touches skills, the Engram database or
Gaia state. A foreign file at an extension target is backed up under
`$XDG_DATA_HOME/rhizoma2/installer-backups/<UTC timestamp>/extensions/` before
being replaced; `--uninstall` restores that backup when it removes the
installer-owned copy.

The extension spawns `rhizoma-mcp`. `install.sh` installs `rhiz` and
`jai-ctx` into `~/.local/bin`; place `rhizoma-mcp` on `PATH` (for example
`install -m 755 target/release/rhizoma-mcp ~/.local/bin/rhizoma-mcp`) or point
`mcpBinary` at its absolute path.

## Settings

Copy `settings.example.json` to `~/.pi/agent/rhizoma.json` and edit it (the
installer never writes that file). The extension reads, in order:
`RHIZOMA_SETTINGS`, `~/.pi/agent/rhizoma.json`, the legacy
`jai-context-retrieval.json` / `smart-retrieval.json` files, then the bundled
`settings.example.json`.

The shipped preset is a keyless local configuration:

- `localOnly: true` — non-loopback endpoints are refused.
- `embedBaseUrl` / `rerankBaseUrl` = `http://127.0.0.1:8082/v1` (local
  omlx/Jai inference proxy, no API key).
- `localStorePath` = `~/.local/share/rhizoma2/store.sqlite3` — the canonical
  Rust store.
- `observability` documents the honest telemetry boundary: Rust
  `rhizoma-observability` is active in-process with redaction by construction,
  bounded local metrics/traces and read-only doctor diagnostics, while
  `export_enabled` remains `false` by architecture — there is no external
  telemetry exporter and no network path.

No credential belongs in a settings file. A credential-shaped key or a URL
with userinfo stops the extension from loading with an error naming the file;
credentials stay in the environment only.

## Engram → canonical store migration

The Rust runtime serves `~/.local/share/rhizoma2/store.sqlite3`; it does not
read Engram live. Production `rhiz migrate-rust` imported `~/.engram/engram.db`
read-only into the canonical store (904-record snapshot, `pending=0`,
`rejected=0`, 90 derived cache rows skipped, `verify.clean=true`). The Engram
database is never written by the migration pipeline.

Engram may keep growing elsewhere. To absorb later drift, re-run the
resumable pipeline, which takes a backup bundle before its first write:

```bash
rhiz migrate-rust --stage probe      # read-only probe of the local sources
rhiz migrate-rust                    # backup, batched import, index rebuild, verify, report
rhiz migrate-rust --resume           # resume an interrupted import
```
