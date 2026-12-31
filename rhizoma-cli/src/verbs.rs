//! `rhiz` verb implementations: every audited verb over the Rhizoma crates.
//!
//! The CLI is a composition surface, not a decision maker (ADR-003 rule 4):
//! every verb validates its own arguments, resolves the canonical store and
//! calls the shipped crate that owns the behaviour —
//!
//! * `search` / `context`: `rhizoma-server`'s service layer (`AppState::search`)
//!   and ranked-pool filtering over the canonical store, packed by the server's
//!   context assembler;
//! * `remember` / `remember --undo`: canonical [`MemoryRecord`] writes through
//!   the service layer's validated write path, a secret filter that refuses
//!   before anything is written, and an append-only undo journal
//!   (`<store>.undo.jsonl`) carrying the full inverse payload;
//! * `migrate`: the `rhizoma-storage` import pipeline (`import` /
//!   `resume_import`) and its integrity report;
//! * `export-view`: the server's `rhizoma-view/1` export document;
//! * `backup` / `restore`: `Store::backup` / `Store::restore` in store mode and
//!   the deterministic checksummed `rhizoma-bundle/1` archive in file mode;
//! * `cache`: the four audited maintenance operations over the derived
//!   embedding cache snapshot (a flat `{hash: vector}` JSON document) and its
//!   `.journal` sibling (JSONL `{"k": ..., "v": ...}` lines);
//! * `envelope merge`: the append-only, idempotent merge of two A2A portable
//!   memory envelopes (never drops an incoming record; conflicts are reported);
//! * `doctor`, `init`, `capabilities`: the local-first readiness report, the
//!   local-first settings writer and the capability readout over the resolved
//!   settings chain;
//! * `studio`: the loopback-only `rhizoma-server` transport and its Studio
//!   bundle, read-only by default, with the opt-in admin mode whose per-session
//!   token is printed to the local console (stderr) only;
//! * `gaia`: the caretaker surface. `provision` writes the caretaker's settings
//!   keys and provisions the state directory layout, `cron --print` prints the
//!   scheduler line (never the user's crontab), and every readout or mutation
//!   runs the real `rhizoma-consolidation` caretaker through the server's Gaia
//!   seam with the `gaiaEnabled` / `RHIZOMA_GAIA_ENABLED` opt-in gate for the
//!   writing operations: nothing is simulated;
//! * `usage`: the opt-in durable usage ledger surface over the T1 ledger file:
//!   `report` (the per-epoch and per-version aggregates), `epochs` (the
//!   recorded epochs with run_id, version and record counts), `bench` (the
//!   T4 benchmark harness: per-epoch and per-version latency percentiles of
//!   the recorded records, optionally a before/after comparison of two
//!   versions or epochs with `--compare BEFORE AFTER`), `queries` (the S5
//!   query-mining readout: mined query rows with outcome, counts and empty
//!   reason), `compact` (the S6 per-UTC-day × record-kind aggregation
//!   archive with the `--keep-days` purge) and `paths` (the S6 read-only
//!   ledger path / rotation / telemetry-env readout) and `prune` — all
//!   read-only views over `read_ledger` except `prune`, which strips old raw
//!   payloads and tombstones records matching the OR-combined S7 filters
//!   (`--test`, `--query`, `--before`, preview by default, `--yes` applies)
//!   through the T1 ledger API — the file is loaded on open and the state
//!   only changes after the rewrite succeeds — and except `compact`, which
//!   writes only the derived archive (the ledger and its rotation siblings
//!   are never touched) — all gated by the explicit `--enabled` opt-in
//!   approval, with a clean non-zero exit for a missing path, a missing or
//!   malformed ledger file, a storage failure and the unapproved ledger —
//!   never a panic.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rhizoma_domain::config::{
    EMBED_BASE_URL_ENV_CHAIN, LOCAL_ONLY_ENV_CHAIN, LOCAL_STORE_PATH_ENV,
    RERANK_BASE_URL_ENV_CHAIN, SETTINGS_OVERRIDE_ENV, SETTINGS_OVERRIDE_LEGACY_ENV,
};
use rhizoma_domain::{
    AgentId, Clock, DiskFs, EntityKey, EpisodicBody, KindBody, MAX_TIMESTAMP_MILLIS,
    MIN_TIMESTAMP_MILLIS, MemoryId, MemoryKind, MemoryRecord, MemoryStatus, MetamemoryBody,
    ProceduralBody, ProcessEnv, ProspectiveBody, RelationKind, RelationalBody, RhizomaSettings,
    Scope, SemanticBody, SourceRef, SystemClock, TemporalBody, TemporalState, Timestamp,
    WorkingBody, resolve_settings,
};
use rhizoma_observability::compact::{
    compact_days, default_archive_path, purge_compact_archives, write_compact_archive,
};
use rhizoma_observability::ledger::{
    DEFAULT_MAX_BYTES, LEDGER_SCHEMA_ID, QueryMineOptions, TombstoneFilter, aggregates_over,
    mine_queries,
};
use rhizoma_observability::telemetry_env::{
    SAMPLE_ENV, TEST_MODE_ENV, sample_rate_from_raw, test_mode_from_raw,
};
use rhizoma_observability::{
    BenchComparison, BenchTarget, EpochAggregate, EpochBenchmark, LEDGER_DISCLOSURE,
    LatencySummary, LedgerConfig, RecordKind, RecordOutcome, UsageLedger, VersionBenchmark,
    bench_target, benchmark_epochs, benchmark_versions, compare_bench_groups, read_ledger,
    resolve_bench_target,
};
use rhizoma_server::config::{
    DEFAULT_AGENT, GAIA_AGENT_BASE_URL_ENV, GAIA_AGENT_MODEL_ENV, GAIA_BATCH_SIZE_ENV,
    GAIA_ENABLED_ENV, GAIA_MAX_STATE_BYTES_ENV, GAIA_STATE_DIR_ENV, GAIA_STORE_PATH_ENV,
    GaiaSettings, LEDGER_PATH_ENV, LOOPBACK_HOSTS, UsageLedgerSettings,
};
use rhizoma_server::studio::{VIEW_SCHEMA_ID, iso8601_utc};
use rhizoma_server::{AppState, Server, ServerConfig};
use rhizoma_storage::import::{
    ImportConfig, ImportError, ImportReport, ImportSource, MigrationPlan, SidecarKind, import,
    plan_import, resume_import, stored_import_report,
};
use rhizoma_storage::{SCHEMA_VERSION, SharePermission, Store, StoreConfig};
use serde_json::{Map, Value, json};

use crate::parser::{CliError, Invocation};

/// The loopback server and embeddings model the shipped example preset points
/// at: `rhiz init`'s defaults.
pub const INIT_DEFAULT_BASE_URL: &str = "http://127.0.0.1:8082/v1";
/// The embeddings model the shipped preset names.
pub const INIT_DEFAULT_EMBED_MODEL: &str = "Qwen3-Embedding-8B-4bit-DWQ";
/// The documented standalone store path (`rhiz init --local-only` writes it).
pub const INIT_DEFAULT_LOCAL_STORE_PATH: &str = "~/.local/share/rhizoma/store.sqlite3";
/// The documented default store the studio and the CLI read.
pub const DEFAULT_STORE_PATH: &str = "~/.local/share/rhizoma/store.sqlite3";
/// The documented default Gaia state directory.
pub const DEFAULT_GAIA_STATE_DIR: &str = "~/.local/share/rhizoma/gaia";
/// The documented FASE 9 Rust data directory (never the Python paths).
pub const DEFAULT_RUST_STORE_PATH: &str = "~/.local/share/rhizoma2/store.sqlite3";
/// The default real Engram database read-only by the migration pipeline.
pub const DEFAULT_ENGRAM_DB_PATH: &str = "~/.engram/engram.db";
/// The default real memory graph sidecar read-only by the migration pipeline.
pub const DEFAULT_MEMORY_GRAPH_PATH: &str = "~/.engram/smart-retrieval/memory_graph.sqlite3";
/// The default real embedding cache sidecar (cache seed, not canonical truth).
pub const DEFAULT_EMBEDDINGS_PATH: &str = "~/.engram/smart-retrieval/embeddings.json";
/// The default real rerank cache sidecar (derived cache, not canonical truth).
pub const DEFAULT_RERANK_PATH: &str = "~/.engram/smart-retrieval/rerank.json";
/// Policy version of the deterministic migration mapping.
pub const MIGRATION_POLICY_VERSION: u32 = 1;
/// The default global settings file under the caller's home.
pub const DEFAULT_SETTINGS_PATH: &str = "~/.pi/agent/rhizoma.json";
/// The audited provider defaults `doctor` reports where nothing is configured.
const PROVIDER_DEFAULT_BASE_URL: &str = "https://api.nan.builders/v1";
const PROVIDER_DEFAULT_EMBED_MODEL: &str = "qwen3-embedding";
const PROVIDER_DEFAULT_RERANK_MODEL: &str = "rerank";
/// The bounded probe timeout of `doctor`.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// The default `search`/`context` result count.
const DEFAULT_TOP_K: i64 = 10;
/// The server's maximum result count.
const MAX_TOP_K: i64 = 100;
/// The server's maximum context token budget.
const MAX_CONTEXT_TOKENS: i64 = 200_000;
/// The default `gaia cron` schedule.
const GAIA_DEFAULT_SCHEDULE: &str = "*/30 * * * *";
/// The embedding cache journal suffix (audited `EMBED_CACHE_JOURNAL_SUFFIX`).
const CACHE_JOURNAL_SUFFIX: &str = ".journal";
/// The additive cache snapshot version stamp key.
const CACHE_SIDECAR_VERSION_KEY: &str = "sidecar_version";
/// The bundle format id of the deterministic file-mode archive.
const BUNDLE_FORMAT: &str = "rhizoma-bundle/1";
/// The bundle magic line.
const BUNDLE_MAGIC: &str = "RZB1 rhizoma-bundle/1";
/// The portable envelope version.
const ENVELOPE_VERSION: i64 = 1;
/// The closed relation kind vocabulary of the portable envelope.
const ENVELOPE_RELATION_KINDS: [&str; 7] = [
    "mentions",
    "about_person",
    "in_project",
    "precedes",
    "supersedes",
    "contradicts",
    "consolidated_into",
];
/// The closed scope kind vocabulary of the portable envelope.
const ENVELOPE_SCOPE_KINDS: [&str; 7] = [
    "personal",
    "project",
    "technical",
    "documentation",
    "conversation",
    "agent",
    "external",
];
/// The closed scope visibility vocabulary of the portable envelope.
const ENVELOPE_VISIBILITY_LEVELS: [&str; 3] = ["private", "shared", "public"];
/// The memory types `rhiz remember` accepts (the audited functional levels plus
/// the canonical kinds the deterministic adapter maps them onto).
const MEMORY_TYPE_NAMES: [&str; 11] = [
    "working",
    "short_term",
    "long_term",
    "knowledge",
    "episodic",
    "relational",
    "semantic",
    "procedural",
    "temporal",
    "prospective",
    "metamemory",
];
/// The limits `rhiz capabilities` states so a host cannot mistake the readout
/// for coverage.
const CAPABILITY_LIMITS: [&str; 5] = [
    "the readout decides what is offered and never grants anything",
    "workspace settings are inherited by subdirectories: the nearest .rhizoma.json above the workspace decides",
    "a missing settings file is not an error; a malformed one is refused loudly, naming the path",
    "settings files are re-read on every resolution and nothing is cached across processes",
    "every layer is attributed by the resolver's own chain: RHIZOMA_* > JAI_CTX_* > NAN_* environment > workspace .rhizoma.json > global settings chain > typed defaults",
];

/// What a verb emits on stdout.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// One JSON document on stdout.
    Json(Value),
    /// One JSONL line per entry (`search --batch`).
    JsonLines(Vec<Value>),
    /// One JSON document on stdout with exit code 1 (`doctor` readiness failure).
    JsonFail(Value),
    /// The command emitted its own output (the `studio` startup document).
    Nothing,
}

/// Runs one parsed invocation.
pub fn execute(invocation: &Invocation) -> Result<Outcome, CliError> {
    match invocation.verb() {
        "search" => cmd_search(invocation),
        "context" => cmd_context(invocation),
        "remember" => cmd_remember(invocation),
        "migrate" => cmd_migrate(invocation),
        "migrate-rust" => cmd_migrate_rust(invocation),
        "export-view" => cmd_export_view(invocation),
        "backup" => cmd_backup(invocation),
        "restore" => cmd_restore(invocation),
        "cache" => cmd_cache(invocation),
        "envelope" => cmd_envelope(invocation),
        "version" => Ok(Outcome::Json(
            json!({"command":"version", "build": rhizoma_server::state::BUILD_ID}),
        )),
        "doctor" => cmd_doctor(invocation),
        "init" => cmd_init(invocation),
        "studio" => cmd_studio(invocation),
        "capabilities" => cmd_capabilities(invocation),
        "gaia" => cmd_gaia(invocation),
        "usage" => cmd_usage(invocation),
        "agents" => cmd_agents(invocation),
        "workspaces" => cmd_workspaces(invocation),
        "shares" => cmd_shares(invocation),
        other => Err(CliError::usage(format!("unknown command {other:?}"))),
    }
}

fn runtime(error: impl std::fmt::Display) -> CliError {
    CliError::runtime(error.to_string())
}

fn cwd() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn now() -> Timestamp {
    SystemClock.now()
}

/// Expands a leading `~` against the caller's home; anything else is returned
/// unchanged — the shared home-expansion helper of the server config module
/// (usage-telemetry F1), over the one host home source, so the CLI path heads
/// and the settings-document heads resolve `~` the same way and the
/// advertised equivalence cannot drift (F1 R2-001).
pub fn expand_tilde(raw: &str) -> PathBuf {
    rhizoma_server::config::expand_tilde_host(raw)
}

/// A non-blank environment value, or `None` (blank is absent).
fn env_nonblank(key: &str) -> Option<String> {
    use rhizoma_domain::Env;
    ProcessEnv
        .get(key)
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn settings_snapshot(start: &Path) -> Result<RhizomaSettings, CliError> {
    resolve_settings(&ProcessEnv, &DiskFs, start).map_err(runtime)
}

/// The resolved settings file path: `RHIZOMA_SETTINGS`, the legacy override,
/// else the documented default.
fn settings_path(explicit: Option<&str>) -> PathBuf {
    if let Some(raw) = explicit {
        return expand_tilde(raw.trim());
    }
    if let Some(raw) = env_nonblank(SETTINGS_OVERRIDE_ENV) {
        return expand_tilde(&raw);
    }
    if let Some(raw) = env_nonblank(SETTINGS_OVERRIDE_LEGACY_ENV) {
        return expand_tilde(&raw);
    }
    expand_tilde(DEFAULT_SETTINGS_PATH)
}

/// The effective local-only guard: environment only, `1`/`true`/`yes`/`on`
/// turn it on (the audited truthy set), every other value is off.
fn local_only_guard() -> bool {
    for key in LOCAL_ONLY_ENV_CHAIN {
        if let Some(value) = env_nonblank(key) {
            return matches!(
                value.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            );
        }
    }
    false
}

struct StoreChoice {
    path: PathBuf,
    source: &'static str,
}

fn configured_store(invocation: &Invocation) -> Result<Option<StoreChoice>, CliError> {
    if let Some(raw) = invocation.value("store") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage("--store must be a non-empty path"));
        }
        return Ok(Some(StoreChoice {
            path: expand_tilde(trimmed),
            source: "flag",
        }));
    }
    let settings = settings_snapshot(&cwd())?;
    let Some(configured) = settings.local_store_path else {
        return Ok(None);
    };
    let trimmed = configured.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let source = if env_nonblank(LOCAL_STORE_PATH_ENV).is_some() {
        "env"
    } else {
        "settings"
    };
    Ok(Some(StoreChoice {
        path: expand_tilde(trimmed),
        source,
    }))
}

fn require_store(invocation: &Invocation, command: &str) -> Result<StoreChoice, CliError> {
    configured_store(invocation)?.ok_or_else(|| {
        CliError::usage(format!(
            "{command} needs --store PATH or a configured localStorePath \
             (RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        ))
    })
}

fn app_state(path: &Path) -> Result<Arc<AppState>, CliError> {
    app_state_with_gaia(path, GaiaSettings::default())
}

/// Opens the shared server state over `path` with the resolved caretaker
/// settings (the studio server's composition: the settings snapshot, the
/// usage ledger and the gaia keys of the settings chain).
fn app_state_with_gaia(path: &Path, gaia: GaiaSettings) -> Result<Arc<AppState>, CliError> {
    let settings = settings_snapshot(&cwd())?;
    let usage_ledger = usage_ledger_settings()?;
    let config = ServerConfig::new(path)
        .with_settings(settings)
        .with_gaia(gaia)
        .with_usage_ledger(usage_ledger);
    AppState::open(&config).map_err(runtime)
}

fn require_existing_store(path: &Path) -> Result<Arc<AppState>, CliError> {
    require_existing_store_with_gaia(path, GaiaSettings::default())
}

fn require_existing_store_with_gaia(
    path: &Path,
    gaia: GaiaSettings,
) -> Result<Arc<AppState>, CliError> {
    if !path.is_file() {
        return Err(CliError::runtime(format!(
            "store not found at {}: run `rhiz remember` or `rhiz migrate` to create it",
            path.display()
        )));
    }
    app_state_with_gaia(path, gaia)
}

/// The Gaia settings the export carries, resolved the same way the studio
/// server resolves them (`cmd_studio`): the `gaia*` keys of the settings
/// document chain, then the documented default state directory when the
/// session is configured. So `rhiz export-view --store` carries the additive
/// gaia block when gaia is configured, and the honest unavailability when it
/// is not; the export itself stays read-only (the block never creates the
/// state directory it reads).
fn export_gaia_settings() -> Result<GaiaSettings, CliError> {
    let document = settings_document(None)?;
    let gaia = GaiaSettings::from_document(&document).map_err(runtime)?;
    if !gaia.is_configured() {
        return Ok(GaiaSettings::default());
    }
    let state_dir = match &gaia.state_dir {
        Some(dir) => expand_tilde(&dir.display().to_string()),
        None => expand_tilde(DEFAULT_GAIA_STATE_DIR),
    };
    Ok(gaia.with_state_dir(state_dir))
}

fn local_agent() -> Result<AgentId, CliError> {
    AgentId::new(DEFAULT_AGENT).map_err(runtime)
}

/// Parses a `--scope` value as a canonical [`Scope`].
fn parse_scope(raw: Option<&str>) -> Result<Option<Scope>, CliError> {
    let Some(text) = raw else {
        return Ok(None);
    };
    let value: Value = serde_json::from_str(text)
        .map_err(|error| CliError::runtime(format!("--scope must be a JSON value: {error}")))?;
    let scope: Scope = serde_json::from_value(value).map_err(|error| {
        CliError::runtime(format!(
            "--scope must be a canonical scope (\"global\", {{\"private\":\"<agent>\"}} or \
             {{\"shared\":[\"<agent>\"]}}): {error}"
        ))
    })?;
    Ok(Some(scope))
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(runtime)?;
        }
    }
    let temp = temp_sibling(path);
    let written = (|| -> std::io::Result<()> {
        let mut file = fs::File::create(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temp, path)
    })();
    if let Err(error) = written {
        let _ = fs::remove_file(&temp);
        return Err(runtime(format!(
            "could not write {}: {error}",
            path.display()
        )));
    }
    Ok(())
}

fn temp_sibling(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "rhiz".to_string());
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!(".{name}.{}.tmp", std::process::id()))
}

fn pretty_json(value: &Value) -> Vec<u8> {
    let mut text = serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string());
    text.push('\n');
    text.into_bytes()
}

/// CRC-32 (IEEE 802.3), the checksum the deterministic bundle and the cache
/// backup verification carry.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn crc32_hex(bytes: &[u8]) -> String {
    format!("{:08x}", crc32(bytes))
}

/// The host (and optional port) of an `http(s)` URL, with any userinfo removed.
fn url_host(url: &str) -> Option<(String, Option<u16>)> {
    let (scheme, rest) = url.split_once("://")?;
    if scheme.is_empty() {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let hostport = match authority.rsplit_once('@') {
        Some((_, hostport)) => hostport,
        None => authority,
    };
    if let Some(stripped) = hostport.strip_prefix('[') {
        let (host, after) = stripped.split_once(']')?;
        let port = after
            .strip_prefix(':')
            .and_then(|port| port.parse::<u16>().ok());
        if host.is_empty() {
            return None;
        }
        return Some((host.to_string(), port));
    }
    let (host, port) = match hostport.rsplit_once(':') {
        Some((host, port)) => (host.to_string(), Some(port.parse::<u16>().ok()?)),
        None => (hostport.to_string(), None),
    };
    if host.is_empty() {
        return None;
    }
    Some((host, port))
}

fn url_has_userinfo(url: &str) -> bool {
    let Some((_, rest)) = url.split_once("://") else {
        return false;
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    rest[..end].contains('@')
}

/// Strips any userinfo credentials from a URL before disclosure.
fn redact_url(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_string();
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    match authority.rfind('@') {
        Some(at) => format!("{scheme}://***@{}", &rest[at + 1..]),
        None => url.to_string(),
    }
}

fn is_local_endpoint(url: &str) -> bool {
    match url_host(url) {
        Some((host, _)) => LOOPBACK_HOSTS.contains(&host.to_ascii_lowercase().as_str()),
        None => false,
    }
}

/// The audited local-only rejection sentence, verbatim in shape.
fn local_only_rejection(
    capability: &str,
    field: &str,
    url: &str,
    origin: &str,
    setting: &str,
) -> String {
    format!(
        "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint for {capability}: \
         {field} is '{url}' ({origin}); local-only mode accepts only localhost, 127.0.0.1 or \
         ::1. Set {setting} to a loopback endpoint, or unset RHIZOMA_LOCAL_ONLY."
    )
}

// --- the secret filter (the audited credential-pattern scan) ----------------------

fn is_word_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || character == '_'
}

fn boundary_before(chars: &[char], index: usize) -> bool {
    index == 0 || !is_word_char(chars[index - 1])
}

/// The length of the run of `allowed` characters starting at `start`.
fn run_length(chars: &[char], start: usize, allowed: &[char]) -> usize {
    let mut length = 0;
    let mut index = start;
    while index < chars.len() && allowed.contains(&chars[index]) {
        length += 1;
        index += 1;
    }
    length
}

fn has_prefixed_token(
    chars: &[char],
    prefix: &str,
    min_tail: usize,
    allowed: &[char],
    boundary_after: bool,
) -> bool {
    let prefix_chars: Vec<char> = prefix.chars().collect();
    if prefix_chars.len() >= chars.len() {
        return false;
    }
    for start in 0..=(chars.len() - prefix_chars.len()) {
        if chars[start..start + prefix_chars.len()] != prefix_chars[..] {
            continue;
        }
        if !boundary_before(chars, start) {
            continue;
        }
        let tail_start = start + prefix_chars.len();
        let tail = run_length(chars, tail_start, allowed);
        if tail < min_tail {
            continue;
        }
        if boundary_after {
            let after = tail_start + tail;
            if after < chars.len() && is_word_char(chars[after]) {
                continue;
            }
        }
        return true;
    }
    false
}

fn is_credential_body_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || "_-./+=".contains(character)
}

fn credential_assignment(chars: &[char]) -> bool {
    const KEYWORDS: [&str; 14] = [
        "api_key",
        "apikey",
        "api-key",
        "secret_key",
        "secret-key",
        "secret",
        "access_token",
        "access-token",
        "auth_token",
        "auth-token",
        "client_secret",
        "client-secret",
        "session_key",
        "session-key",
    ];
    const PLAIN: [&str; 5] = ["token", "password", "passwd", "pwd", "private_key"];
    let lowered: Vec<char> = chars.iter().map(|c| c.to_ascii_lowercase()).collect();
    let mut candidates: Vec<&str> = KEYWORDS.to_vec();
    candidates.extend(PLAIN.iter().copied());
    candidates.push("private-key");
    for keyword in candidates {
        let keyword_chars: Vec<char> = keyword.chars().collect();
        if keyword_chars.len() >= lowered.len() {
            continue;
        }
        for start in 0..=(lowered.len() - keyword_chars.len()) {
            if lowered[start..start + keyword_chars.len()] != keyword_chars[..] {
                continue;
            }
            if !boundary_before(&lowered, start) {
                continue;
            }
            let mut cursor = start + keyword_chars.len();
            if cursor < lowered.len() && is_word_char(lowered[cursor]) {
                continue;
            }
            while cursor < lowered.len() && lowered[cursor] == ' ' {
                cursor += 1;
            }
            if cursor >= lowered.len() || (lowered[cursor] != ':' && lowered[cursor] != '=') {
                continue;
            }
            cursor += 1;
            while cursor < lowered.len()
                && (lowered[cursor] == ' ' || lowered[cursor] == '"' || lowered[cursor] == '\'')
            {
                cursor += 1;
            }
            let mut run = 0;
            while cursor + run < chars.len() && is_credential_body_char(chars[cursor + run]) {
                run += 1;
            }
            if run >= 6 {
                return true;
            }
        }
    }
    false
}

fn credential_url(chars: &[char]) -> bool {
    for start in 0..chars.len() {
        if start + 2 >= chars.len()
            || chars[start] != ':'
            || chars[start + 1] != '/'
            || chars[start + 2] != '/'
        {
            continue;
        }
        // Walk the authority: a `:` before an `@` inside it is a user:password pair.
        let mut cursor = start + 3;
        let mut saw_colon = false;
        while cursor < chars.len() {
            let character = chars[cursor];
            if character == '/' || character.is_whitespace() || "'\"<>".contains(character) {
                break;
            }
            if character == ':' {
                saw_colon = true;
            }
            if character == '@' {
                if saw_colon {
                    return true;
                }
                break;
            }
            cursor += 1;
        }
    }
    false
}

/// The secret-pattern categories `text` matches — labels only, never a matched
/// fragment (the CLI never prints a credential).
pub fn secret_categories(text: &str) -> Vec<&'static str> {
    let chars: Vec<char> = text.chars().collect();
    let alnum: Vec<char> = ('a'..='z').chain('A'..='Z').chain('0'..='9').collect();
    let mut alnum_or_dash = alnum.clone();
    alnum_or_dash.extend(['_', '-']);
    let mut categories: Vec<&'static str> = Vec::new();
    let add = |category: &'static str, matched: bool, out: &mut Vec<&'static str>| {
        if matched && !out.contains(&category) {
            out.push(category);
        }
    };
    add(
        "private-key-block",
        text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----"),
        &mut categories,
    );
    add(
        "openai-style-key",
        has_prefixed_token(&chars, "sk-proj-", 16, &alnum_or_dash, false)
            || has_prefixed_token(&chars, "sk-ant-", 16, &alnum_or_dash, false)
            || has_prefixed_token(&chars, "sk-", 16, &alnum_or_dash, false),
        &mut categories,
    );
    let github = ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"]
        .iter()
        .any(|prefix| has_prefixed_token(&chars, prefix, 20, &alnum, true));
    let mut github_pat_chars = alnum.clone();
    github_pat_chars.push('_');
    add(
        "github-token",
        github || has_prefixed_token(&chars, "github_pat_", 20, &github_pat_chars, true),
        &mut categories,
    );
    let slack = ["xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-"]
        .iter()
        .any(|prefix| has_prefixed_token(&chars, prefix, 10, &alnum_or_dash, false));
    add("slack-token", slack, &mut categories);
    let aws = has_prefixed_token(&chars, "AKIA", 16, &alnum, true)
        || has_prefixed_token(&chars, "ASIA", 16, &alnum, true);
    add("aws-access-key-id", aws, &mut categories);
    add(
        "google-api-key",
        has_prefixed_token(&chars, "AIza", 35, &alnum_or_dash, false),
        &mut categories,
    );
    add(
        "gitlab-token",
        has_prefixed_token(&chars, "glpat-", 20, &alnum_or_dash, false),
        &mut categories,
    );
    add(
        "huggingface-token",
        has_prefixed_token(&chars, "hf_", 20, &alnum, false),
        &mut categories,
    );
    add(
        "npm-token",
        has_prefixed_token(&chars, "npm_", 20, &alnum, false),
        &mut categories,
    );
    add(
        "pypi-token",
        has_prefixed_token(&chars, "pypi-", 20, &alnum_or_dash, false),
        &mut categories,
    );
    let stripe = ["sk_live_", "rk_live_", "sk_test_", "rk_test_"]
        .iter()
        .any(|prefix| has_prefixed_token(&chars, prefix, 10, &alnum, false));
    add("stripe-live-key", stripe, &mut categories);
    add("jwt", looks_like_jwt(&chars), &mut categories);
    add(
        "credential-assignment",
        credential_assignment(&chars),
        &mut categories,
    );
    add("credential-url", credential_url(&chars), &mut categories);
    categories
}

fn looks_like_jwt(chars: &[char]) -> bool {
    let mut allowed: Vec<char> = ('a'..='z').chain('A'..='Z').chain('0'..='9').collect();
    allowed.extend(['_', '-']);
    for start in 0..chars.len() {
        if start + 3 > chars.len()
            || chars[start] != 'e'
            || chars[start + 1] != 'y'
            || chars[start + 2] != 'J'
        {
            continue;
        }
        let first_start = start + 3;
        let first = run_length(chars, first_start, &allowed);
        if first < 8 {
            continue;
        }
        let dot_one = first_start + first;
        if dot_one >= chars.len() || chars[dot_one] != '.' {
            continue;
        }
        let second = run_length(chars, dot_one + 1, &allowed);
        if second < 8 {
            continue;
        }
        let dot_two = dot_one + 1 + second;
        if dot_two >= chars.len() || chars[dot_two] != '.' {
            continue;
        }
        if run_length(chars, dot_two + 1, &allowed) >= 8 {
            return true;
        }
    }
    false
}

/// Refuses a write whose free text matches any credential shape; the refusal
/// names the categories only.
fn secret_filter(fields: &[&str]) -> Result<(), CliError> {
    let mut categories: BTreeSet<&'static str> = BTreeSet::new();
    for field in fields {
        for category in secret_categories(field) {
            categories.insert(category);
        }
    }
    if categories.is_empty() {
        return Ok(());
    }
    let names: Vec<&str> = categories.into_iter().collect();
    Err(CliError::runtime(format!(
        "remember refused: the memory matches secret patterns ({}); nothing was written -- remove the \
         credential and retry",
        names.join(", ")
    )))
}

// --- search / context --------------------------------------------------------------

fn record_scope_matches(state: &AppState, id: &str, scope: &Scope) -> Result<bool, CliError> {
    let id = MemoryId::new(id).map_err(runtime)?;
    let record = state.store().get(&id, None).map_err(runtime)?;
    Ok(record.is_some_and(|record| record.scope == *scope))
}

fn search_document(
    state: &AppState,
    query: &str,
    top_k: usize,
    scope: Option<&Scope>,
    validity_at_ms: Option<i64>,
    expand: bool,
) -> Result<Value, CliError> {
    let result = if expand {
        state.search_expanded(query, top_k, scope)
    } else {
        state.search(query, top_k)
    }
    .map_err(runtime)?;
    let mut value = serde_json::to_value(&result).map_err(runtime)?;
    if let Some(scope) = scope {
        let Some(hits) = value.get("results").and_then(Value::as_array).cloned() else {
            return Ok(value);
        };
        let mut mask = Vec::with_capacity(hits.len());
        let mut kept = Vec::new();
        for hit in &hits {
            let id = hit.get("id").and_then(Value::as_str).unwrap_or("");
            let matches = record_scope_matches(state, id, scope)?;
            mask.push(matches);
            if matches {
                kept.push(hit.clone());
            }
        }
        if let Some(explanations) = value.get("explanations").and_then(Value::as_array).cloned() {
            let filtered: Vec<Value> = explanations
                .into_iter()
                .enumerate()
                .filter(|(index, _)| mask.get(*index).copied().unwrap_or(false))
                .map(|(_, explanation)| explanation)
                .collect();
            value["explanations"] = Value::Array(filtered);
        }
        value["results"] = Value::Array(kept);
    }
    if let Some(at_ms) = validity_at_ms {
        annotate_validity(state, &mut value, at_ms)?;
    }
    Ok(value)
}

/// Read validity only for visible hits, after scope filtering. Do not expose
/// successor identifiers or change the ranked results.
fn annotate_validity(state: &AppState, value: &mut Value, at_ms: i64) -> Result<(), CliError> {
    let at = Timestamp::from_millis(at_ms).map_err(runtime)?;
    let Some(hits) = value.get_mut("results").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for hit in hits.iter_mut() {
        hit["validity"] = validity_annotation(state, hit, at)?;
    }
    Ok(())
}

/// The closed validity vocabulary of one hit at one reference instant:
/// `current`, `superseded` (explicit closure by a newer version),
/// `invalidated` (closed without the explicit supersession status),
/// `not_yet_recorded`, `not_yet_valid` (its own `valid_from` window starts
/// later), `expired` (that window ended) and `unknown` (missing record).
fn validity_annotation(state: &AppState, hit: &Value, at: Timestamp) -> Result<Value, CliError> {
    let raw = hit.get("id").and_then(Value::as_str).unwrap_or("");
    let Ok(id) = MemoryId::new(raw) else {
        return Ok(unknown_validity(at));
    };
    let Some(record) = state.store().get(&id, None).map_err(runtime)? else {
        return Ok(unknown_validity(at));
    };
    Ok(validity_state(&record, at))
}

fn unknown_validity(at: Timestamp) -> Value {
    json!({
        "at_ms": at.millis(),
        "state": "unknown",
        "record_time_ms": null,
        "valid_from_ms": null,
        "invalidated_at_ms": null,
    })
}

/// The domain record-time algebra over one authorized record: the half-open
/// window `[record_time, invalidated_at)` via [`MemoryRecord::is_valid_at`],
/// the inclusive `valid_from` boundary, and explicit supersession versus a
/// plain invalidation closure.
fn validity_state(record: &MemoryRecord, at: Timestamp) -> Value {
    let temporal = &record.bi_temporal;
    let valid_from_ms = temporal.valid_from.map(Timestamp::millis);
    let invalidated_at_ms = temporal.invalidated_at.map(Timestamp::millis);
    let Ok(window) = rhizoma_domain::TimeRange::new(
        temporal.valid_from,
        temporal.valid_until,
        rhizoma_domain::Granularity::Instant,
    ) else {
        return unknown_validity(at);
    };
    let state = if !record.is_valid_at(at) {
        if temporal.record_time > at {
            "not_yet_recorded"
        } else if record.status == MemoryStatus::Superseded {
            "superseded"
        } else {
            "invalidated"
        }
    } else if window.contains(at) {
        "current"
    } else if temporal.valid_from.is_some_and(|from| at < from) {
        "not_yet_valid"
    } else {
        "expired"
    };
    let mut annotation = json!({
        "at_ms": at.millis(),
        "state": state,
        "record_time_ms": temporal.record_time.millis(),
        "valid_from_ms": valid_from_ms,
        "invalidated_at_ms": invalidated_at_ms,
    });
    if let Some(end) = temporal.valid_until {
        annotation["valid_until_ms"] = json!(end.millis());
    }
    annotation
}

fn cmd_search(invocation: &Invocation) -> Result<Outcome, CliError> {
    if invocation.flag("batch") {
        return cmd_search_batch(invocation);
    }
    let query = invocation
        .value("query")
        .ok_or_else(|| {
            CliError::usage("search requires --query (or --batch to read JSONL queries from stdin)")
        })?
        .to_string();
    if query.trim().is_empty() {
        return Err(CliError::usage("--query must not be blank"));
    }
    let top_k = invocation
        .bounded_int("top-k", 1, MAX_TOP_K)?
        .unwrap_or(DEFAULT_TOP_K) as usize;
    let scope = parse_scope(invocation.value("scope"))?;
    let validity_at_ms =
        invocation.bounded_int("validity-at-ms", MIN_TIMESTAMP_MILLIS, MAX_TIMESTAMP_MILLIS)?;
    let store = require_store(invocation, "search")?;
    let state = require_existing_store(&store.path)?;
    let document = search_document(
        &state,
        &query,
        top_k,
        scope.as_ref(),
        validity_at_ms,
        invocation.flag("expand"),
    )?;
    Ok(Outcome::Json(document))
}

fn cmd_search_batch(invocation: &Invocation) -> Result<Outcome, CliError> {
    if invocation.value("query").is_some() {
        return Err(CliError::usage(
            "--batch reads queries from stdin and cannot be combined with --query",
        ));
    }
    if invocation.value("validity-at-ms").is_some() {
        return Err(CliError::usage(
            "--validity-at-ms annotates a single query and cannot be combined with --batch",
        ));
    }
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        return Err(CliError::usage(
            "--batch reads JSONL queries from stdin; no stdin was provided",
        ));
    }
    let default_top_k = invocation
        .bounded_int("top-k", 1, MAX_TOP_K)?
        .unwrap_or(DEFAULT_TOP_K) as usize;
    let default_scope = parse_scope(invocation.value("scope"))?;
    let store = require_store(invocation, "search --batch")?;
    let state = require_existing_store(&store.path)?;
    let mut raw = String::new();
    stdin
        .lock()
        .read_to_string(&mut raw)
        .map_err(|error| runtime(format!("could not read stdin: {error}")))?;
    let mut lines: Vec<Value> = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        let lineno = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        lines.push(batch_line(
            &state,
            lineno,
            line,
            default_top_k,
            default_scope.as_ref(),
            invocation.flag("expand"),
        ));
    }
    Ok(Outcome::JsonLines(lines))
}

fn batch_line(
    state: &AppState,
    lineno: usize,
    line: &str,
    default_top_k: usize,
    default_scope: Option<&Scope>,
    expand: bool,
) -> Value {
    let request: Value = match serde_json::from_str(line) {
        Ok(value) => value,
        Err(_) => {
            return json!({"line": lineno, "error": "invalid JSON: line is not a JSON document"});
        }
    };
    let Some(object) = request.as_object() else {
        return json!({"line": lineno, "error": "each line must be a JSON object"});
    };
    let Some(query) = object.get("query").and_then(Value::as_str) else {
        return json!({"line": lineno, "error": "each request needs a non-empty string 'query'"});
    };
    if query.trim().is_empty() {
        return json!({"line": lineno, "error": "each request needs a non-empty string 'query'"});
    }
    let top_k = match object.get("top_k") {
        None | Some(Value::Null) => default_top_k,
        Some(value) => match value.as_i64() {
            Some(number) if (1..=MAX_TOP_K).contains(&number) => number as usize,
            _ => {
                return json!({
                    "line": lineno,
                    "error": format!("top_k must be an integer within 1..={MAX_TOP_K}"),
                });
            }
        },
    };
    let scope_value = match object.get("scope") {
        None | Some(Value::Null) => None,
        Some(value) => match serde_json::from_value::<Scope>(value.clone()) {
            Ok(scope) => Some(scope),
            Err(_) => {
                return json!({
                    "line": lineno,
                    "error": "'scope' must be a canonical scope (\"global\", {\"private\":\"<agent>\"} or {\"shared\":[\"<agent>\"]})",
                });
            }
        },
    };
    let scope = scope_value.as_ref().or(default_scope);
    match search_document(state, query, top_k, scope, None, expand) {
        Ok(document) => json!({"query": query, "result": document}),
        Err(error) => json!({"line": lineno, "error": redact_env_secrets(error.message())}),
    }
}

/// Whether an environment variable name looks credential-shaped: batch error
/// isolation masks every non-blank value of a credential-shaped variable.
fn sensitive_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    ["API_KEY", "TOKEN", "SECRET", "PASSWORD"]
        .iter()
        .any(|hint| upper.contains(hint))
}

/// Masks every non-blank environment credential value in an error message so
/// per-line batch error isolation never echoes a secret.
fn redact_env_secrets(text: &str) -> String {
    let mut redacted = text.to_string();
    for (name, value) in std::env::vars() {
        if value.len() < 6 {
            continue;
        }
        if !sensitive_env_name(&name) {
            continue;
        }
        redacted = redacted.replace(&value, "[redacted]");
    }
    redacted
}

fn cmd_context(invocation: &Invocation) -> Result<Outcome, CliError> {
    let query = invocation.require_value("query", "context")?;
    if query.trim().is_empty() {
        return Err(CliError::usage("--query must not be blank"));
    }
    let max_tokens = invocation
        .bounded_int("max-tokens", 0, MAX_CONTEXT_TOKENS)?
        .ok_or_else(|| CliError::usage("context requires --max-tokens"))?
        as usize;
    let top_k = invocation
        .bounded_int("top-k", 1, MAX_TOP_K)?
        .unwrap_or(DEFAULT_TOP_K) as usize;
    let scope = parse_scope(invocation.value("scope"))?;
    let store = require_store(invocation, "context")?;
    let state = require_existing_store(&store.path)?;
    let usage = state.usage_emission();
    let search = state.search_for_context(&query, top_k).map_err(runtime)?;
    let hits: Vec<_> = match scope.as_ref() {
        Some(scope) => {
            let mut kept = Vec::new();
            for hit in &search.results {
                if record_scope_matches(&state, hit.id.as_str(), scope)? {
                    kept.push(hit.clone());
                }
            }
            kept
        }
        None => search.results.clone(),
    };
    let bundle = state
        .context()
        .from_hits_with_usage(&hits, max_tokens, usage.as_ref());
    let mut items = Vec::with_capacity(bundle.items.len());
    for item in &bundle.items {
        let mut value = serde_json::to_value(item).map_err(runtime)?;
        if let Value::Object(map) = &mut value {
            map.insert(
                "tokens".to_string(),
                Value::from(state.context().item_share(item) as u64),
            );
        }
        items.push(value);
    }
    Ok(Outcome::Json(json!({
        "command": "context",
        "query": query,
        "store": store.path.display().to_string(),
        "semantic_provider": state.has_semantic_provider(),
        "text": bundle.text,
        "items": items,
        "dropped": serde_json::to_value(&bundle.dropped).map_err(runtime)?,
        "tokens_used": bundle.tokens_used,
        "max_tokens": bundle.max_tokens,
        "truncated": bundle.truncated,
        "plan_id": search.plan_trace.plan_id.to_string(),
        "degraded_reason": serde_json::to_value(search.degraded_reason).map_err(runtime)?,
        "degraded_reasons": serde_json::to_value(&search.degraded_reasons).map_err(runtime)?,
    })))
}

// --- remember and remember --undo --------------------------------------------------

fn undo_journal_path(store_path: &Path) -> PathBuf {
    let mut raw = store_path.as_os_str().to_os_string();
    raw.push(".undo.jsonl");
    PathBuf::from(raw)
}

fn project_identity() -> Result<String, CliError> {
    let raw = env_nonblank("RHIZOMA_WORKSPACE").ok_or_else(|| {
        CliError::usage(
            "--provenance and --scope need a project identity: set RHIZOMA_WORKSPACE or run \
             from a named working directory",
        )
    })?;
    let name = expand_tilde(&raw)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.is_empty() {
        return Err(CliError::usage(
            "RHIZOMA_WORKSPACE names no project directory",
        ));
    }
    Ok(sanitize_token(&name))
}

fn sanitize_token(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let trimmed = cleaned.trim();
    let bounded: String = trimmed.chars().take(200).collect();
    if bounded.trim().is_empty() {
        "local".to_string()
    } else {
        bounded
    }
}

fn title_of(content: &str) -> String {
    let first = content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let title: String = first
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .take(120)
        .collect();
    let trimmed = title.trim();
    if trimmed.is_empty() {
        "note".to_string()
    } else {
        trimmed.to_string()
    }
}

fn resolve_memory_type(raw: &str) -> Result<(MemoryKind, String), CliError> {
    let normalized = raw.trim().to_ascii_lowercase();
    let kind = match normalized.as_str() {
        "working" | "short_term" => MemoryKind::Working,
        "long_term" | "knowledge" | "semantic" => MemoryKind::Semantic,
        "episodic" => MemoryKind::Episodic,
        "relational" => MemoryKind::Relational,
        "procedural" => MemoryKind::Procedural,
        "temporal" => MemoryKind::Temporal,
        "prospective" => MemoryKind::Prospective,
        "metamemory" => MemoryKind::Metamemory,
        _ => {
            return Err(CliError::runtime(format!(
                "unknown memory type {raw:?}; expected one of: {}",
                MEMORY_TYPE_NAMES.join(", ")
            )));
        }
    };
    Ok((kind, normalized))
}

fn build_body(
    kind: MemoryKind,
    level: &str,
    content: &str,
    project: &str,
    record_id: &str,
    owner: &AgentId,
) -> Result<KindBody, CliError> {
    match kind {
        MemoryKind::Working => {
            let ttl_ms = if level == "short_term" {
                600_000
            } else {
                86_400_000
            };
            Ok(KindBody::Working(
                WorkingBody::new(sanitize_token(project), ttl_ms, 2000).map_err(runtime)?,
            ))
        }
        MemoryKind::Semantic => Ok(KindBody::Semantic(
            SemanticBody::new(title_of(content), content, Some("rhiz-cli".to_string()))
                .map_err(runtime)?,
        )),
        MemoryKind::Episodic => Ok(KindBody::Episodic(
            EpisodicBody::new(
                sanitize_token(project),
                vec![owner.clone()],
                vec![content.to_string()],
                None,
            )
            .map_err(runtime)?,
        )),
        MemoryKind::Procedural => Ok(KindBody::Procedural(
            ProceduralBody::new(vec![content.to_string()], Vec::new(), None).map_err(runtime)?,
        )),
        MemoryKind::Temporal => Ok(KindBody::Temporal(
            TemporalBody::new(vec![TemporalState::new(content, None, None)]).map_err(runtime)?,
        )),
        MemoryKind::Prospective => Ok(KindBody::Prospective(
            ProspectiveBody::new("pending", None, Some("rhiz-cli".to_string()), None)
                .map_err(runtime)?,
        )),
        MemoryKind::Relational => {
            let from =
                EntityKey::new(format!("project:{}", sanitize_token(project))).map_err(runtime)?;
            let to = EntityKey::new(format!("record:{record_id}")).map_err(runtime)?;
            Ok(KindBody::Relational(
                RelationalBody::new((from, to), RelationKind::Mentions).map_err(runtime)?,
            ))
        }
        MemoryKind::Metamemory => Ok(KindBody::Metamemory(
            MetamemoryBody::new(vec![title_of(content)], Vec::new(), None, Vec::new())
                .map_err(runtime)?,
        )),
    }
}

fn read_journal_entries(path: &Path) -> Result<Vec<Value>, CliError> {
    let raw = match fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(runtime(format!(
                "could not read the undo journal {}: {error}",
                path.display()
            )));
        }
    };
    let mut entries = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|_| {
            CliError::runtime(format!(
                "the undo journal {} is corrupt at line {}",
                path.display(),
                index + 1
            ))
        })?;
        if !value.is_object() {
            return Err(CliError::runtime(format!(
                "the undo journal {} is corrupt at line {}",
                path.display(),
                index + 1
            )));
        }
        entries.push(value);
    }
    Ok(entries)
}

fn append_journal_entry(path: &Path, entry: &Value) -> Result<u64, CliError> {
    let existing = fs::read_to_string(path).unwrap_or_default();
    let seq = existing
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count() as u64
        + 1;
    let needs_newline = !existing.is_empty() && !existing.ends_with('\n');
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(runtime)?;
        }
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| runtime(format!("could not open {}: {error}", path.display())))?;
    let mut line = String::new();
    if needs_newline {
        line.push('\n');
    }
    line.push_str(&serde_json::to_string(entry).map_err(runtime)?);
    line.push('\n');
    file.write_all(line.as_bytes())
        .map_err(|error| runtime(format!("could not append {}: {error}", path.display())))?;
    file.sync_all()
        .map_err(|error| runtime(format!("could not sync {}: {error}", path.display())))?;
    Ok(seq)
}

fn generated_id() -> String {
    let mut bytes = [0_u8; 16];
    let filled = fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok();
    if !filled {
        use std::hash::{BuildHasher, Hasher};
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        for chunk in bytes.chunks_mut(8) {
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_u128(nanos);
            hasher.write_u32(std::process::id());
            let value = hasher.finish().to_le_bytes();
            for (slot, byte) in chunk.iter_mut().enumerate() {
                *byte = value[slot % 8];
            }
        }
    }
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("mem-{hex}")
}

fn cmd_remember(invocation: &Invocation) -> Result<Outcome, CliError> {
    if invocation.flag("undo") {
        return remember_undo(invocation);
    }
    let body = invocation.positionals().first().map(String::as_str);
    let content_flag = invocation.value("content");
    if body.is_some() && content_flag.is_some() {
        return Err(CliError::usage(
            "remember takes the content once: a positional argument or --content, not both",
        ));
    }
    let content = match body.or(content_flag) {
        Some(content) => Some(content.to_string()),
        None => {
            let stdin = std::io::stdin();
            if stdin.is_terminal() {
                None
            } else {
                let mut raw = String::new();
                stdin
                    .lock()
                    .read_to_string(&mut raw)
                    .map_err(|error| runtime(format!("could not read stdin: {error}")))?;
                Some(raw)
            }
        }
    };
    let Some(content) = content else {
        return Err(CliError::usage(
            "remember needs content: a positional argument, --content, or piped stdin",
        ));
    };
    if content.trim().is_empty() {
        return Err(CliError::usage(
            "remember needs content: a positional argument, --content, or piped stdin",
        ));
    }
    let store = require_store(invocation, "remember")?;
    let type_value = invocation.value("type").ok_or_else(|| {
        CliError::usage(format!(
            "remember needs --type, one of: {}",
            MEMORY_TYPE_NAMES.join(", ")
        ))
    })?;
    let (kind, level) = resolve_memory_type(type_value)?;

    let project = match project_identity() {
        Ok(project) => project,
        Err(_) => sanitize_token("local"),
    };
    let provenance_flag = invocation.value("provenance");
    let (provenance, provenance_source) = match provenance_flag {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--provenance must be a non-empty string"));
            }
            (trimmed.to_string(), "flag")
        }
        None => (format!("rhiz-cli:{project}"), "env"),
    };
    let scope_flag = parse_scope(invocation.value("scope"))?;
    let (scope, scope_source) = match scope_flag {
        Some(scope) => (scope, "flag"),
        None => {
            let agent = local_agent()?;
            (Scope::Private(agent), "env")
        }
    };
    let scope_text = serde_json::to_string(&scope).map_err(runtime)?;
    secret_filter(&[&content, &provenance, &scope_text])?;

    let record_id = match invocation.value("id") {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--id must be a non-empty string"));
            }
            MemoryId::new(trimmed).map_err(runtime)?
        }
        None => MemoryId::new(generated_id()).map_err(runtime)?,
    };
    let owner = local_agent()?;
    let source = SourceRef::new(
        "rhiz-cli",
        Some(sanitize_token(&provenance)),
        Some(record_id.to_string()),
    )
    .map_err(runtime)?;
    let body = build_body(kind, &level, &content, &project, record_id.as_str(), &owner)?;
    let mut record = MemoryRecord::new(
        record_id.clone(),
        content.clone(),
        kind,
        body,
        scope.clone(),
        owner,
        source,
        now(),
    )
    .map_err(runtime)?;
    record.metadata.insert("level".to_string(), json!(level));
    record
        .metadata
        .insert("provenance".to_string(), json!(provenance));
    record
        .metadata
        .insert("project".to_string(), json!(project));
    record.validate().map_err(runtime)?;

    let state = app_state(&store.path)?;
    let journal_path = undo_journal_path(&store.path);
    let prior = state.store().get(&record_id, None).map_err(runtime)?;
    let created = prior.is_none();
    let write = state.write_record(record).map_err(runtime)?;
    let stored = serde_json::to_value(&write.record).map_err(runtime)?;
    let journal_seq = append_journal_entry(
        &journal_path,
        &json!({
            "ts": iso8601_utc(now().millis()),
            "kind": "remember",
            "key": record_id.as_str(),
            "before": prior.map(|record| serde_json::to_value(&record)).transpose().map_err(runtime)?,
            "after": stored,
        }),
    )?;
    Ok(Outcome::Json(json!({
        "command": "remember",
        "id": record_id.as_str(),
        "store": store.path.display().to_string(),
        "type": level,
        "kind": write.record.kind.as_str(),
        "provenance": provenance,
        "project": project,
        "scope": scope,
        "provenance_source": provenance_source,
        "scope_source": scope_source,
        "created": created,
        "written": 1,
        "journal": journal_path.display().to_string(),
        "journal_seq": journal_seq,
    })))
}

/// The canonical state projection the undo drift check compares: a purged
/// record counts as absent (that is what an undo of a create produces).
fn stored_state(state: &AppState, id: &MemoryId) -> Result<Option<Value>, CliError> {
    let record = state.store().get(id, None).map_err(runtime)?;
    match record {
        Some(record) if record.status == MemoryStatus::Purged => Ok(None),
        Some(record) => Ok(Some(serde_json::to_value(&record).map_err(runtime)?)),
        None => Ok(None),
    }
}

fn remember_undo(invocation: &Invocation) -> Result<Outcome, CliError> {
    let mut conflicts: Vec<&str> = Vec::new();
    if !invocation.positionals().is_empty() {
        conflicts.push("the positional content argument");
    }
    for option in ["content", "type", "provenance", "scope", "id"] {
        if invocation.value(option).is_some() {
            conflicts.push(match option {
                "content" => "--content",
                "type" => "--type",
                "provenance" => "--provenance",
                "scope" => "--scope",
                _ => "--id",
            });
        }
    }
    if !conflicts.is_empty() {
        return Err(CliError::usage(format!(
            "remember --undo takes no write arguments; refused: {}",
            conflicts.join(", ")
        )));
    }
    let store = require_store(invocation, "remember --undo")?;
    let journal_path = undo_journal_path(&store.path);
    let entries = read_journal_entries(&journal_path)?;
    let Some(entry) = entries.last() else {
        return Ok(Outcome::Json(json!({
            "command": "remember",
            "action": "undo",
            "undone": false,
            "reason": "nothing to undo",
            "store": store.path.display().to_string(),
            "journal": journal_path.display().to_string(),
        })));
    };
    let key = entry
        .get("key")
        .and_then(Value::as_str)
        .filter(|key| !key.trim().is_empty())
        .ok_or_else(|| {
            CliError::runtime(
                "the most recent undo journal entry carries no key; the journal is corrupt",
            )
        })?;
    let id = MemoryId::new(key).map_err(runtime)?;
    let before = entry.get("before").cloned().unwrap_or(Value::Null);
    let after = entry.get("after").cloned().unwrap_or(Value::Null);

    let store_exists = store.path.is_file();
    let state = if store_exists {
        Some(app_state(&store.path)?)
    } else {
        None
    };
    let current = match &state {
        Some(state) => stored_state(state, &id)?,
        None => None,
    };
    let drift = drift_reason(key, &before, &after, &current);
    if let Some(drift) = drift {
        return Err(CliError::runtime(format!(
            "remember --undo refused: {drift}; the store and the journal are unchanged"
        )));
    }

    let agent = local_agent()?;
    let (inverse, removed, written) = if before.is_null() {
        let removed = match &state {
            Some(state) => {
                let removed = state.engine().delete(&agent, &id, now()).map_err(runtime)?;
                if removed { 1 } else { 0 }
            }
            None => 0,
        };
        ("delete", Some(removed), None)
    } else {
        let record: MemoryRecord = serde_json::from_value(before.clone()).map_err(|error| {
            CliError::runtime(format!(
                "the journaled prior state for key {key:?} cannot be decoded: {error}; the \
                 journal is corrupt"
            ))
        })?;
        if record.status != MemoryStatus::Active || record.bi_temporal.invalidated_at.is_some() {
            return Err(CliError::runtime(format!(
                "remember --undo refused: the journaled prior state for key {key:?} is closed \
                 (status {}); the store and the journal are unchanged",
                record.status.as_str()
            )));
        }
        let state = state.as_ref().ok_or_else(|| {
            CliError::runtime(format!(
                "remember --undo refused: the store {} no longer exists; the journal is \
                     unchanged",
                store.path.display()
            ))
        })?;
        state.write_record(record).map_err(runtime)?;
        ("write-back", None, Some(1))
    };

    let status_after = {
        let record = state
            .as_ref()
            .map(|state| state.store().get(&id, None).map_err(runtime))
            .transpose()?
            .flatten();
        record.map(|record| record.status.as_str().to_string())
    };
    let journal_seq = append_journal_entry(
        &journal_path,
        &json!({
            "ts": iso8601_utc(now().millis()),
            "kind": "remember-undo",
            "key": key,
            "before": after,
            "after": before,
        }),
    )?;
    Ok(Outcome::Json(json!({
        "command": "remember",
        "action": "undo",
        "undone": true,
        "key": key,
        "inverse": inverse,
        "removed": removed,
        "written": written,
        "present_after": status_after.is_some(),
        "status_after": status_after,
        "store": store.path.display().to_string(),
        "journal": journal_path.display().to_string(),
        "journal_seq": journal_seq,
    })))
}

fn drift_reason(
    key: &str,
    before: &Value,
    after: &Value,
    current: &Option<Value>,
) -> Option<String> {
    if before.is_null() && current.is_none() {
        return None;
    }
    if after.is_null() {
        if current.is_some() {
            return Some(format!(
                "the key {key:?} was recreated behind the journal's back (the journal expects it absent)"
            ));
        }
        return None;
    }
    if !after.is_object() {
        return Some(format!(
            "the journal entry for key {key:?} carries a malformed expected state; the journal is corrupt"
        ));
    }
    match current {
        None => Some(format!(
            "the key {key:?} was deleted behind the journal's back (the journal expects it present as journaled)"
        )),
        Some(current) if current != after => Some(format!(
            "the key {key:?} was changed behind the journal's back (the store no longer matches the journaled write)"
        )),
        Some(_) => None,
    }
}

// --- migrate -----------------------------------------------------------------------

fn import_source_for(path: &Path) -> ImportSource {
    if path.is_dir() {
        return ImportSource::GaiaState {
            dir: path.to_path_buf(),
        };
    }
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let extension = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    // Cache sidecars are recognized by their registered names before the
    // generic `.json` export extension, so an explicit sidecar path is
    // classified as skipped derived data, never as an export with no content.
    if name.contains("rerank") {
        return ImportSource::Sidecar {
            kind: SidecarKind::Rerank,
            path: path.to_path_buf(),
        };
    }
    if name.contains("ann_index") {
        return ImportSource::Sidecar {
            kind: SidecarKind::AnnIndex,
            path: path.to_path_buf(),
        };
    }
    if name.contains("embeddings") {
        return ImportSource::Sidecar {
            kind: SidecarKind::Embeddings,
            path: path.to_path_buf(),
        };
    }
    match extension.as_str() {
        "json" => ImportSource::JsonArray {
            path: path.to_path_buf(),
        },
        "jsonl" | "ndjson" => ImportSource::Jsonl {
            path: path.to_path_buf(),
        },
        "md" | "markdown" => ImportSource::Markdown {
            path: path.to_path_buf(),
        },
        "sqlite" | "sqlite3" | "db" => {
            if name.contains("memory_graph") {
                ImportSource::MemoryGraph {
                    path: path.to_path_buf(),
                }
            } else if name.contains("engram") {
                ImportSource::Engram {
                    path: path.to_path_buf(),
                }
            } else {
                ImportSource::LocalStore {
                    path: path.to_path_buf(),
                }
            }
        }
        "rerank" => ImportSource::Sidecar {
            kind: SidecarKind::Rerank,
            path: path.to_path_buf(),
        },
        _ => {
            // Content sniffing: a JSON document is read as an export array, an
            // opening `#` as Markdown, anything else as JSONL.
            let head = fs::read_to_string(path)
                .map(|text| text.trim_start().to_string())
                .unwrap_or_default();
            if head.starts_with('[') || head.starts_with('{') {
                ImportSource::JsonArray {
                    path: path.to_path_buf(),
                }
            } else if head.starts_with('#') {
                ImportSource::Markdown {
                    path: path.to_path_buf(),
                }
            } else {
                ImportSource::Jsonl {
                    path: path.to_path_buf(),
                }
            }
        }
    }
}

fn cmd_migrate(invocation: &Invocation) -> Result<Outcome, CliError> {
    for refused in ["type", "provenance", "scope"] {
        if invocation.value(refused).is_some() {
            return Err(CliError::usage(format!(
                "migrate refuses --{refused}: the deterministic import adapter assigns each \
                 record's kind, provenance and scope per row; the CLI holds no override"
            )));
        }
    }
    let source_raw = invocation.require_value("from", "migrate")?;
    let source = expand_tilde(source_raw.trim());
    if !source.exists() {
        return Err(CliError::runtime(format!(
            "the import source {} does not exist",
            source.display()
        )));
    }
    let store_choice = require_store(invocation, "migrate")?;
    let store = Store::open(&store_choice.path, StoreConfig::default()).map_err(|error| {
        CliError::runtime(format!(
            "could not open the canonical store {}: {error}",
            store_choice.path.display()
        ))
    })?;
    let sources = vec![import_source_for(&source)];
    let config = ImportConfig::default();
    let report = if invocation.flag("resume") {
        resume_import(&store, &sources, &config)
    } else {
        import(&store, &sources, &config)
    }
    .map_err(runtime)?;
    let mut report_value = serde_json::to_value(&report).map_err(runtime)?;
    if let Value::Object(map) = &mut report_value {
        map.insert("command".to_string(), json!("migrate"));
        map.insert("source".to_string(), json!(source.display().to_string()));
        map.insert(
            "store".to_string(),
            json!(store_choice.path.display().to_string()),
        );
    }
    Ok(Outcome::Json(report_value))
}

// --- migrate-rust (FASE 9 T1) -------------------------------------------------------

const MIGRATE_RUST_STAGES: [&str; 8] = [
    "all",
    "probe",
    "backup",
    "import",
    "verify",
    "report",
    "drift",
    "restore-rehearsal",
];

fn rust_store_path(invocation: &Invocation) -> Result<PathBuf, CliError> {
    if let Some(raw) = invocation.value("store") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage("--store must be a non-empty path"));
        }
        return Ok(expand_tilde(trimmed));
    }
    Ok(expand_tilde(DEFAULT_RUST_STORE_PATH))
}

fn rust_backup_dir(invocation: &Invocation, store: &Path) -> Result<PathBuf, CliError> {
    if let Some(raw) = invocation.value("backup-dir") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage(
                "migrate-rust refuses to import without a backup: pass --backup-dir PATH or \
                 the explicit --no-backup safety override",
            ));
        }
        return Ok(expand_tilde(trimmed));
    }
    let parent = store
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    Ok(parent.join("backups"))
}

fn rust_sources(invocation: &Invocation) -> Result<Vec<ImportSource>, CliError> {
    let explicit = invocation.values("from");
    let mut sources: Vec<ImportSource> = Vec::new();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    if !explicit.is_empty() {
        for raw in explicit {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--from must be a non-empty path"));
            }
            let path = expand_tilde(trimmed);
            if !path.exists() {
                return Err(CliError::runtime(format!(
                    "the import source {} does not exist",
                    path.display()
                )));
            }
            if seen.insert(path.clone()) {
                sources.push(import_source_for(&path));
            }
        }
        return Ok(sources);
    }

    // Discover the real local sources when present; each source is opened
    // read-only by the probe and the import pipeline.
    let settings = settings_snapshot(&cwd())?;
    let local_store = env_nonblank(LOCAL_STORE_PATH_ENV)
        .map(|raw| expand_tilde(raw.trim()))
        .or_else(|| {
            settings
                .local_store_path
                .as_deref()
                .map(str::trim)
                .filter(|raw| !raw.is_empty())
                .map(expand_tilde)
        })
        .unwrap_or_else(|| expand_tilde(DEFAULT_STORE_PATH));
    if local_store.is_file() && seen.insert(local_store.clone()) {
        sources.push(ImportSource::LocalStore { path: local_store });
    }
    let engram = expand_tilde(DEFAULT_ENGRAM_DB_PATH);
    if engram.is_file() && seen.insert(engram.clone()) {
        sources.push(ImportSource::Engram { path: engram });
    }
    let gaia = expand_tilde(DEFAULT_GAIA_STATE_DIR);
    if gaia.join("state.json").is_file() && seen.insert(gaia.clone()) {
        sources.push(ImportSource::GaiaState { dir: gaia });
    }
    let graph = expand_tilde(DEFAULT_MEMORY_GRAPH_PATH);
    if graph.is_file() && seen.insert(graph.clone()) {
        sources.push(ImportSource::MemoryGraph { path: graph });
    }
    let embeddings = expand_tilde(DEFAULT_EMBEDDINGS_PATH);
    if embeddings.is_file() && seen.insert(embeddings.clone()) {
        sources.push(ImportSource::Sidecar {
            kind: SidecarKind::Embeddings,
            path: embeddings,
        });
    }
    let rerank = expand_tilde(DEFAULT_RERANK_PATH);
    if rerank.is_file() && seen.insert(rerank.clone()) {
        sources.push(ImportSource::Sidecar {
            kind: SidecarKind::Rerank,
            path: rerank,
        });
    }
    if sources.is_empty() {
        return Err(CliError::runtime(
            "no migration source found: pass --from PATH or provide a local source under \
             ~/.local/share/rhizoma, ~/.engram or ~/.local/share/rhizoma/gaia",
        ));
    }
    Ok(sources)
}

fn ensure_rust_target_safe(store: &Path, sources: &[ImportSource]) -> Result<(), CliError> {
    for source in sources {
        if source.path() == store {
            return Err(CliError::runtime(format!(
                "the migration target {} is an import source: write to the new Rust data \
                 directory (default {DEFAULT_RUST_STORE_PATH})",
                store.display()
            )));
        }
    }
    Ok(())
}

fn verify_report_value(store: &Store) -> Result<Value, CliError> {
    let report = store.verify().map_err(runtime)?;
    Ok(json!({
        "clean": report.is_clean(),
        "checked_records": report.checked_records,
        "checked_history_rows": report.checked_history_rows,
        "write_counter": report.write_counter,
        "problems": report
            .problems
            .iter()
            .map(|problem| problem.detail.clone())
            .collect::<Vec<_>>(),
    }))
}

fn record_count(store: &Store) -> Result<usize, CliError> {
    store
        .list(&rhizoma_domain::RecordQuery::default())
        .map(|records| records.len())
        .map_err(runtime)
}

fn write_backup_manifest(
    bundle_dir: &Path,
    kind: &str,
    run_id: &str,
    extra: &Map<String, Value>,
) -> Result<PathBuf, CliError> {
    let backup_file = bundle_dir.join("store.sqlite3");
    let bytes = fs::read(&backup_file).map_err(|error| {
        runtime(format!(
            "could not read the backup {}: {error}",
            backup_file.display()
        ))
    })?;
    let mut manifest = Map::new();
    manifest.insert("bundle_version".to_string(), json!(1));
    manifest.insert("kind".to_string(), json!(kind));
    manifest.insert("run_id".to_string(), json!(run_id));
    manifest.insert("backup_file".to_string(), json!("store.sqlite3"));
    manifest.insert("backup_size".to_string(), json!(bytes.len()));
    manifest.insert("backup_crc32".to_string(), json!(crc32_hex(&bytes)));
    for (key, value) in extra {
        manifest.insert(key.clone(), value.clone());
    }
    let path = bundle_dir.join("manifest.json");
    atomic_write(&path, &pretty_json(&Value::Object(manifest)))?;
    Ok(path)
}

fn verify_backup_manifest(backup_sqlite: &Path) -> Result<Option<PathBuf>, CliError> {
    let Some(parent) = backup_sqlite.parent() else {
        return Ok(None);
    };
    let manifest_path = parent.join("manifest.json");
    if !manifest_path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&manifest_path).map_err(|error| {
        runtime(format!(
            "could not read the backup manifest {}: {error}",
            manifest_path.display()
        ))
    })?;
    let manifest: Value = serde_json::from_str(&text).map_err(|error| {
        runtime(format!(
            "the backup manifest {} is not valid JSON: {error}",
            manifest_path.display()
        ))
    })?;
    if let Some(expected) = manifest.get("backup_crc32").and_then(Value::as_str) {
        let bytes = fs::read(backup_sqlite).map_err(|error| {
            runtime(format!(
                "could not read the backup {}: {error}",
                backup_sqlite.display()
            ))
        })?;
        let actual = crc32_hex(&bytes);
        if actual != expected {
            return Err(CliError::runtime(format!(
                "backup checksum mismatch for {}: expected {expected}, got {actual}; the \
                 rehearsal refuses to restore a damaged bundle",
                backup_sqlite.display()
            )));
        }
    }
    Ok(Some(manifest_path))
}

fn resolve_backup_sqlite(
    invocation: &Invocation,
    backup_dir: &Path,
) -> Result<(PathBuf, Option<PathBuf>), CliError> {
    if let Some(raw) = invocation.value("backup") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage("--backup must be a non-empty path"));
        }
        let path = expand_tilde(trimmed);
        if path.is_dir() {
            let sqlite = path.join("store.sqlite3");
            if !sqlite.is_file() {
                return Err(CliError::runtime(format!(
                    "the backup bundle {} has no store.sqlite3",
                    path.display()
                )));
            }
            return Ok((sqlite, Some(path)));
        }
        if !path.is_file() {
            return Err(CliError::runtime(format!(
                "the backup {} does not exist",
                path.display()
            )));
        }
        let bundle = path.parent().map(Path::to_path_buf);
        return Ok((path, bundle));
    }
    if !backup_dir.is_dir() {
        return Err(CliError::runtime(format!(
            "no backup bundle found: {} does not exist",
            backup_dir.display()
        )));
    }
    let mut candidates: Vec<PathBuf> = fs::read_dir(backup_dir)
        .map_err(runtime)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_dir() && path.join("store.sqlite3").is_file())
        .collect();
    candidates.sort();
    let Some(bundle_dir) = candidates.pop() else {
        return Err(CliError::runtime(format!(
            "no backup bundle found under {}",
            backup_dir.display()
        )));
    };
    Ok((bundle_dir.join("store.sqlite3"), Some(bundle_dir)))
}

fn run_restore_rehearsal(
    invocation: &Invocation,
    store_path: &Path,
    backup_dir: &Path,
) -> Result<Value, CliError> {
    let (backup_sqlite, bundle_dir) = resolve_backup_sqlite(invocation, backup_dir)?;
    let backup_bundle = bundle_dir.unwrap_or_else(|| {
        backup_sqlite
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    });
    let manifest_path = verify_backup_manifest(&backup_sqlite)?;
    let label = backup_bundle
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "backup".to_string());
    let fresh = match invocation.value("rehearsal-store") {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage(
                    "--rehearsal-store must be a non-empty path",
                ));
            }
            expand_tilde(trimmed)
        }
        None => {
            let parent = store_path
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            parent
                .join("rehearsals")
                .join(format!("restore-{label}.sqlite3"))
        }
    };
    if fresh == backup_sqlite || fresh == store_path {
        return Err(CliError::runtime(format!(
            "the restore rehearsal target {} must be a fresh store, distinct from the backup \
             and the canonical store",
            fresh.display()
        )));
    }
    Store::restore(&backup_sqlite, &fresh).map_err(runtime)?;
    let restored = Store::open(&fresh, StoreConfig::default()).map_err(runtime)?;
    let verify = verify_report_value(&restored)?;
    let restored_records = record_count(&restored)?;
    Ok(json!({
        "restored": true,
        "backup": backup_sqlite.display().to_string(),
        "backup_bundle": backup_bundle.display().to_string(),
        "backup_manifest": manifest_path.map(|path| path.display().to_string()),
        "rehearsal_store": fresh.display().to_string(),
        "restored_records": restored_records,
        "verify": verify,
    }))
}

fn cmd_migrate_rust(invocation: &Invocation) -> Result<Outcome, CliError> {
    let stage_raw = invocation.value("stage").unwrap_or("all").trim();
    let stage = MIGRATE_RUST_STAGES
        .iter()
        .copied()
        .find(|name| name.eq_ignore_ascii_case(stage_raw))
        .ok_or_else(|| {
            CliError::usage(format!(
                "unknown --stage {stage_raw:?}: expected {}",
                MIGRATE_RUST_STAGES.join(", ")
            ))
        })?;
    // `--import-report` is drift-only evidence: refuse it on any other stage
    // before the invocation can fall through to the default import/all path.
    if invocation.value("import-report").is_some() && stage != "drift" {
        return Err(CliError::usage(
            "--import-report is only accepted with --stage drift",
        ));
    }
    if invocation
        .value("import-report")
        .is_some_and(|s| s.trim().is_empty())
    {
        return Err(CliError::usage("--import-report requires a non-blank path"));
    }
    let store_path = rust_store_path(invocation)?;
    let store_str = store_path.display().to_string();
    let no_backup = invocation.flag("no-backup");

    match stage {
        "probe" => {
            let sources = rust_sources(invocation)?;
            ensure_rust_target_safe(&store_path, &sources)?;
            let plan: MigrationPlan =
                plan_import(&sources, MIGRATION_POLICY_VERSION).map_err(runtime)?;
            let mut value = serde_json::to_value(&plan).map_err(runtime)?;
            if let Value::Object(map) = &mut value {
                map.insert("command".to_string(), json!("migrate-rust"));
                map.insert("stage".to_string(), json!("probe"));
                map.insert("dry_run".to_string(), json!(true));
                map.insert("wrote".to_string(), json!(false));
                map.insert("store".to_string(), json!(store_str));
            }
            Ok(Outcome::Json(value))
        }
        "verify" => {
            if !store_path.is_file() {
                return Err(CliError::runtime(format!(
                    "store not found at {}: run `rhiz migrate-rust` first",
                    store_path.display()
                )));
            }
            let store = Store::open(&store_path, StoreConfig::default()).map_err(runtime)?;
            let verify = verify_report_value(&store)?;
            let record_count = record_count(&store)?;
            let runs = store.import_runs().map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "migrate-rust",
                "stage": "verify",
                "store": store_str,
                "schema_version": store.schema_version(),
                "record_count": record_count,
                "import_runs": runs.len(),
                "verify": verify,
            })))
        }
        "report" => {
            if !store_path.is_file() {
                return Err(CliError::runtime(format!(
                    "store not found at {}: run `rhiz migrate-rust` first",
                    store_path.display()
                )));
            }
            let store = Store::open(&store_path, StoreConfig::default()).map_err(runtime)?;
            let runs = store.import_runs().map_err(runtime)?;
            let run = runs.last().ok_or_else(|| {
                CliError::runtime(format!(
                    "no import run recorded in {}: run `rhiz migrate-rust --stage import` first",
                    store_path.display()
                ))
            })?;
            let report: ImportReport = stored_import_report(&store, &run.run_id)
                .map_err(runtime)?
                .ok_or_else(|| CliError::runtime("the recorded import run has no report"))?;
            let mut value = serde_json::to_value(&report).map_err(runtime)?;
            if let Value::Object(map) = &mut value {
                map.insert("command".to_string(), json!("migrate-rust"));
                map.insert("stage".to_string(), json!("report"));
                map.insert("store".to_string(), json!(store_str));
                map.insert("import_runs".to_string(), json!(runs.len()));
            }
            Ok(Outcome::Json(value))
        }
        "backup" => {
            if !store_path.is_file() {
                return Err(CliError::runtime(format!(
                    "store not found at {}: run `rhiz migrate-rust` first",
                    store_path.display()
                )));
            }
            let backup_dir = rust_backup_dir(invocation, &store_path)?;
            let store = Store::open(&store_path, StoreConfig::default()).map_err(runtime)?;
            let runs = store.import_runs().map_err(runtime)?;
            let label = runs
                .last()
                .map(|run| run.run_id.clone())
                .unwrap_or_else(|| "store".to_string());
            let bundle_dir = backup_dir.join(&label);
            let backup_file = bundle_dir.join("store.sqlite3");
            store.backup(&backup_file).map_err(runtime)?;
            let mut extra = Map::new();
            extra.insert("store".to_string(), json!(store_str));
            extra.insert("sources".to_string(), json!([]));
            let manifest = write_backup_manifest(&bundle_dir, "rhizoma-backup/1", &label, &extra)?;
            Ok(Outcome::Json(json!({
                "command": "migrate-rust",
                "stage": "backup",
                "store": store_str,
                "run_id": label,
                "backup_bundle": bundle_dir.display().to_string(),
                "backup_path": backup_file.display().to_string(),
                "manifest": manifest.display().to_string(),
                "bytes": fs::metadata(&backup_file).map(|meta| meta.len()).unwrap_or(0),
            })))
        }
        "restore-rehearsal" => {
            let backup_dir = if invocation.value("backup").is_some() {
                match invocation.value("backup-dir") {
                    Some(raw) if !raw.trim().is_empty() => expand_tilde(raw.trim()),
                    _ => store_path
                        .parent()
                        .filter(|path| !path.as_os_str().is_empty())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from("."))
                        .join("backups"),
                }
            } else {
                rust_backup_dir(invocation, &store_path)?
            };
            let rehearsal = run_restore_rehearsal(invocation, &store_path, &backup_dir)?;
            Ok(Outcome::Json(json!({
                "command": "migrate-rust",
                "stage": "restore-rehearsal",
                "store": store_str,
                "rehearsal": rehearsal,
                "restored": rehearsal["restored"],
                "restored_records": rehearsal["restored_records"],
                "rehearsal_store": rehearsal["rehearsal_store"],
                "backup": rehearsal["backup"],
                "backup_bundle": rehearsal["backup_bundle"],
                "verify": rehearsal["verify"],
            })))
        }
        "drift" => cmd_migrate_rust_drift(invocation, &store_path, &store_str),
        "import" | "all" => {
            let sources = rust_sources(invocation)?;
            ensure_rust_target_safe(&store_path, &sources)?;
            let plan = plan_import(&sources, MIGRATION_POLICY_VERSION).map_err(runtime)?;
            let backup_dir = if no_backup {
                None
            } else {
                Some(rust_backup_dir(invocation, &store_path)?)
            };
            let bundle_dir = backup_dir.as_ref().map(|dir| dir.join(&plan.run_id));
            let backup_path = bundle_dir.as_ref().map(|dir| dir.join("store.sqlite3"));
            let store = Store::open(&store_path, StoreConfig::default()).map_err(|error| {
                CliError::runtime(format!(
                    "could not open the canonical store {}: {error}",
                    store_path.display()
                ))
            })?;
            let config = ImportConfig {
                policy_version: MIGRATION_POLICY_VERSION,
                backup_path: backup_path.clone(),
                skip_backup: no_backup,
                ..ImportConfig::default()
            };
            let report = if invocation.flag("resume") {
                resume_import(&store, &sources, &config)
            } else {
                import(&store, &sources, &config)
            }
            .map_err(|error| match error {
                ImportError::Interrupted(report) => CliError::runtime(format!(
                    "import interrupted before completion: {} pending row(s); re-run with \
                     --resume to continue",
                    report.pending
                )),
                other => runtime(other),
            })?;
            let mut manifest_path: Option<PathBuf> = None;
            if let (Some(bundle_dir), Some(backup_path)) = (&bundle_dir, &backup_path) {
                if backup_path.is_file() {
                    let mut extra = Map::new();
                    extra.insert("policy_version".to_string(), json!(report.policy_version));
                    extra.insert("rows_expected".to_string(), json!(plan.rows_expected));
                    extra.insert(
                        "sources".to_string(),
                        serde_json::to_value(&plan.sources).map_err(runtime)?,
                    );
                    extra.insert("imported".to_string(), json!(report.imported));
                    extra.insert("transformed".to_string(), json!(report.transformed));
                    extra.insert("rejected".to_string(), json!(report.rejected));
                    extra.insert("pending".to_string(), json!(report.pending));
                    extra.insert("skipped".to_string(), json!(report.skipped));
                    manifest_path = Some(write_backup_manifest(
                        bundle_dir,
                        "rhizoma-import-backup/1",
                        &report.run_id,
                        &extra,
                    )?);
                }
            }
            let rehearsal = if stage == "all" {
                if no_backup {
                    json!({"restored": false, "skipped": "no_backup"})
                } else {
                    let fresh = {
                        let parent = store_path
                            .parent()
                            .filter(|path| !path.as_os_str().is_empty())
                            .map(Path::to_path_buf)
                            .unwrap_or_else(|| PathBuf::from("."));
                        parent
                            .join("rehearsals")
                            .join(format!("restore-{}.sqlite3", plan.run_id))
                    };
                    let backup_sqlite = backup_path
                        .clone()
                        .expect("backup path is configured unless --no-backup");
                    verify_backup_manifest(&backup_sqlite)?;
                    Store::restore(&backup_sqlite, &fresh).map_err(runtime)?;
                    let restored = Store::open(&fresh, StoreConfig::default()).map_err(runtime)?;
                    let verify = verify_report_value(&restored)?;
                    let restored_records = record_count(&restored)?;
                    json!({
                        "restored": true,
                        "backup": backup_sqlite.display().to_string(),
                        "backup_bundle": bundle_dir.as_ref().map(|dir| dir.display().to_string()),
                        "rehearsal_store": fresh.display().to_string(),
                        "restored_records": restored_records,
                        "verify": verify,
                    })
                }
            } else {
                Value::Null
            };
            let mut value = serde_json::to_value(&report).map_err(runtime)?;
            if let Value::Object(map) = &mut value {
                map.insert("command".to_string(), json!("migrate-rust"));
                map.insert("stage".to_string(), json!(stage));
                map.insert("store".to_string(), json!(store_str));
                map.insert(
                    "plan".to_string(),
                    serde_json::to_value(&plan).map_err(runtime)?,
                );
                map.insert(
                    "backup_bundle".to_string(),
                    bundle_dir
                        .as_ref()
                        .map(|dir| json!(dir.display().to_string()))
                        .unwrap_or(Value::Null),
                );
                map.insert(
                    "backup_manifest".to_string(),
                    manifest_path
                        .as_ref()
                        .map(|path| json!(path.display().to_string()))
                        .unwrap_or(Value::Null),
                );
                if stage == "all" {
                    map.insert("restore_rehearsal".to_string(), rehearsal);
                }
            }
            Ok(Outcome::Json(value))
        }
        _ => unreachable!("stage list and match arms stay in sync"),
    }
}

// --- migrate-rust drift (read-only memory continuity check) --------------------------

/// The stable caveat every drift verdict carries: fingerprint agreement is
/// byte-level evidence about a source, never proof about stored memories.
const DRIFT_CAVEAT: &str = "fingerprint agreement shows the source bytes are unchanged since \
the recorded import; it is not proof that every stored memory is present";

/// True when `value` is a stable 128-bit hex source fingerprint.
fn is_stable_fingerprint(value: &str) -> bool {
    value.len() == 32 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// One recorded source slice of the prior import evidence.
struct RecordedSource {
    fingerprint: String,
    rows_total: u64,
}

/// The prior import evidence a drift verdict is computed from.
struct DriftEvidence {
    /// The evidence label reported in the document: `import_runs`,
    /// `import_report` or `none`.
    origin: &'static str,
    run_id: Option<String>,
    /// Recorded source slices keyed by `(kind, path)`.
    recorded: BTreeMap<(String, PathBuf), RecordedSource>,
    /// True when no prior import exists at all (verdict `not_imported`).
    not_imported: bool,
    /// `Some` when the evidence cannot support a `matching` verdict; the
    /// reason is reported verbatim and forces `unknown` unless a source is
    /// `changed`.
    reason: Option<String>,
}

/// The drift stage requires explicit sources: it never discovers local ones,
/// and a blank `--from` is refused before anything is probed.
fn drift_sources(invocation: &Invocation) -> Result<Vec<ImportSource>, CliError> {
    let explicit = invocation.values("from");
    if explicit.is_empty() {
        return Err(CliError::usage(
            "the drift stage requires explicit --from sources: it never discovers \
             local sources implicitly",
        ));
    }
    if explicit.iter().any(|raw| raw.trim().is_empty()) {
        return Err(CliError::usage("--from must be a non-empty path"));
    }
    rust_sources(invocation)
}

/// A read-only SQLite probe can still create or rewrite the WAL index.
fn sqlite_source_probe_is_safe(path: &Path) -> Result<(), String> {
    let path = path.canonicalize().map_err(|error| error.to_string())?;
    let sidecar = |suffix: &str| {
        let mut raw = path.as_os_str().to_os_string();
        raw.push(suffix);
        PathBuf::from(raw)
    };
    if sidecar("-journal").exists() {
        return Err("carries an active rollback journal".to_string());
    }
    let wal = sidecar("-wal").exists();
    let shm = sidecar("-shm").exists();
    if wal {
        if shm {
            return Err("carries a WAL and shared-memory index".to_string());
        }
        return Err("carries a WAL without its -shm index".to_string());
    }
    if shm {
        return Err("carries a shared-memory index without a WAL".to_string());
    }
    // No sidecars: safe only when the database is not in WAL mode, otherwise
    // the read-only probe would recreate `-wal`/`-shm` on the source.
    let mut header = [0u8; 20];
    fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .map_err(|error| format!("cannot read the database header: {error}"))?;
    if header[18] == 2 || header[19] == 2 {
        return Err(
            "is a cleanly closed WAL database; the read-only probe would recreate its \
             -wal/-shm sidecars"
                .to_string(),
        );
    }
    Ok(())
}

/// Parses the per-source cursor journal of one recorded import run.
fn recorded_sources_from_cursor(
    cursor_json: &str,
) -> Result<BTreeMap<(String, PathBuf), RecordedSource>, String> {
    let entries: Vec<Value> = serde_json::from_str(cursor_json)
        .map_err(|error| format!("invalid cursor journal: {error}"))?;
    let mut recorded = BTreeMap::new();
    for entry in entries {
        let kind = entry["kind"]
            .as_str()
            .ok_or("a recorded source carries no kind")?
            .to_string();
        let path = PathBuf::from(
            entry["path"]
                .as_str()
                .ok_or("a recorded source carries no path")?,
        );
        let fingerprint = entry["fingerprint"]
            .as_str()
            .ok_or("a recorded source carries no fingerprint")?;
        if !is_stable_fingerprint(fingerprint) {
            return Err(format!(
                "the recorded fingerprint of {kind} is not a stable 128-bit hex fingerprint"
            ));
        }
        let rows_total = entry["rows_total"]
            .as_u64()
            .ok_or("a recorded source carries no rows_total")?;
        if recorded
            .insert(
                (kind.clone(), path.clone()),
                RecordedSource {
                    fingerprint: fingerprint.to_string(),
                    rows_total,
                },
            )
            .is_some()
        {
            return Err(format!(
                "the recorded run carries duplicate evidence for {kind} at {}",
                path.display()
            ));
        }
    }
    Ok(recorded)
}

/// Reads an explicit prior integrity report as drift fallback evidence. A
/// missing or unreadable file is a runtime refusal; a malformed or
/// inconsistent report is `unknown` evidence, never a false current verdict.
fn read_import_report_evidence(path: &Path) -> Result<DriftEvidence, CliError> {
    if !path.is_file() {
        return Err(CliError::runtime(format!(
            "the import report {} does not exist",
            path.display()
        )));
    }
    let text = fs::read_to_string(path).map_err(|error| {
        runtime(format!(
            "could not read the import report {}: {error}",
            path.display()
        ))
    })?;
    let invalid = |reason: String| DriftEvidence {
        origin: "import_report",
        run_id: None,
        recorded: BTreeMap::new(),
        not_imported: false,
        reason: Some(reason),
    };
    let report: ImportReport = match serde_json::from_str(&text) {
        Ok(report) => report,
        Err(error) => {
            return Ok(invalid(format!(
                "the import report {} is not a valid integrity report: {error}",
                path.display()
            )));
        }
    };
    if report.pending > 0 {
        return Ok(invalid(format!(
            "the import report {} records an incomplete run ({} pending row(s))",
            path.display(),
            report.pending
        )));
    }
    if !report.verify.clean {
        return Ok(invalid(format!(
            "the import report {} records a failed integrity verification",
            path.display()
        )));
    }
    if report.sources.is_empty() {
        return Ok(invalid(format!(
            "the import report {} records no source",
            path.display()
        )));
    }
    let mut recorded = BTreeMap::new();
    for source in &report.sources {
        if !is_stable_fingerprint(&source.fingerprint) {
            return Ok(invalid(format!(
                "the import report {} carries an unstable fingerprint for {}",
                path.display(),
                source.path.display()
            )));
        }
        if recorded
            .insert(
                (source.kind.as_str().to_string(), source.path.clone()),
                RecordedSource {
                    fingerprint: source.fingerprint.clone(),
                    rows_total: source.rows_total,
                },
            )
            .is_some()
        {
            return Ok(invalid(format!(
                "the import report {} carries duplicate evidence for {} at {}",
                path.display(),
                source.kind.as_str(),
                source.path.display()
            )));
        }
    }
    Ok(DriftEvidence {
        origin: "import_report",
        run_id: Some(report.run_id),
        recorded,
        not_imported: false,
        reason: None,
    })
}

/// Resolves the prior import evidence of the drift check: the store's own
/// `import_runs` rows read through a truly read-only connection (never
/// [`Store::open`], which migrates and enables WAL); when the store is absent
/// or cannot be opened read-only, an explicit `--import-report` file is the
/// fallback evidence.
fn resolve_drift_evidence(
    invocation: &Invocation,
    store_path: &Path,
) -> Result<DriftEvidence, CliError> {
    match Store::read_import_runs_read_only(store_path) {
        Ok(rows) if rows.is_empty() => Ok(DriftEvidence {
            origin: "none",
            run_id: None,
            recorded: BTreeMap::new(),
            not_imported: true,
            reason: Some(format!(
                "no import run recorded in {}: run `rhiz migrate-rust --stage import` first",
                store_path.display()
            )),
        }),
        Ok(rows) => {
            let run = rows.last().expect("a non-empty run list has a last row");
            if !run.completed {
                let pending = serde_json::from_str::<Value>(&run.counts_json)
                    .ok()
                    .and_then(|counts| counts["pending"].as_u64())
                    .unwrap_or(0);
                return Ok(DriftEvidence {
                    origin: "import_runs",
                    run_id: Some(run.run_id.clone()),
                    recorded: BTreeMap::new(),
                    not_imported: false,
                    reason: Some(format!(
                        "the recorded import run {} is incomplete ({pending} pending row(s))",
                        run.run_id
                    )),
                });
            }
            match recorded_sources_from_cursor(&run.cursor_json) {
                Ok(recorded) => Ok(DriftEvidence {
                    origin: "import_runs",
                    run_id: Some(run.run_id.clone()),
                    recorded,
                    not_imported: false,
                    reason: None,
                }),
                Err(error) => Ok(DriftEvidence {
                    origin: "import_runs",
                    run_id: Some(run.run_id.clone()),
                    recorded: BTreeMap::new(),
                    not_imported: false,
                    reason: Some(format!(
                        "the recorded import run {} carries an unusable cursor journal: {error}",
                        run.run_id
                    )),
                }),
            }
        }
        Err(error) => {
            let report_path = invocation
                .value("import-report")
                .map(str::trim)
                .filter(|raw| !raw.is_empty())
                .map(expand_tilde);
            if let Some(path) = report_path {
                return read_import_report_evidence(&path);
            }
            if !store_path.is_file() {
                return Ok(DriftEvidence {
                    origin: "none",
                    run_id: None,
                    recorded: BTreeMap::new(),
                    not_imported: true,
                    reason: Some(format!(
                        "no canonical store at {}: nothing has been imported into it",
                        store_path.display()
                    )),
                });
            }
            Ok(DriftEvidence {
                origin: "none",
                run_id: None,
                recorded: BTreeMap::new(),
                not_imported: false,
                reason: Some(format!(
                    "could not read the import_runs of {} read-only: {error}; pass \
                     --import-report PATH with a prior integrity report",
                    store_path.display()
                )),
            })
        }
    }
}

/// The read-only drift check: probe the explicit sources, compare their
/// current fingerprints against the prior import evidence and report
/// `matching`, `changed`, `not_imported` or `unknown`. Never writes a store,
/// a source or a sidecar.
fn cmd_migrate_rust_drift(
    invocation: &Invocation,
    store_path: &Path,
    store_str: &str,
) -> Result<Outcome, CliError> {
    let sources = drift_sources(invocation)?;
    // Gate the SQLite-shaped sources: drift never opens a source whose
    // read-only probe would recreate sidecars on it (a rollback journal, a WAL
    // without its index, or a cleanly closed WAL database). Those are reported
    // as `unknown` instead of being probed.
    let mut probe_sources: Vec<ImportSource> = Vec::new();
    let mut unsafe_rows: Vec<(String, PathBuf, String)> = Vec::new();
    for source in &sources {
        let sqlite_path = match source {
            ImportSource::LocalStore { path }
            | ImportSource::Engram { path }
            | ImportSource::MemoryGraph { path } => Some(path),
            _ => None,
        };
        match sqlite_path {
            Some(path) => match sqlite_source_probe_is_safe(path) {
                Ok(()) => probe_sources.push(source.clone()),
                Err(reason) => {
                    unsafe_rows.push((source.kind().as_str().to_string(), path.clone(), reason))
                }
            },
            None => probe_sources.push(source.clone()),
        }
    }
    let plan = if probe_sources.is_empty() {
        None
    } else {
        Some(plan_import(&probe_sources, MIGRATION_POLICY_VERSION).map_err(runtime)?)
    };
    let evidence = resolve_drift_evidence(invocation, store_path)?;
    let mut reasons: Vec<String> = Vec::new();
    if let Some(reason) = &evidence.reason {
        reasons.push(reason.clone());
    }
    for (kind, path, reason) in &unsafe_rows {
        reasons.push(format!(
            "the source {kind} at {} cannot be probed read-only: {reason}",
            path.display()
        ));
    }
    let mut probed = BTreeSet::new();
    let mut source_rows = Vec::new();
    if let Some(plan) = &plan {
        for probe in &plan.sources {
            let key = (probe.kind.as_str().to_string(), probe.path.clone());
            probed.insert(key.clone());
            let recorded = evidence.recorded.get(&key);
            let status = match recorded {
                None => {
                    if evidence.reason.is_none() {
                        reasons.push(format!(
                            "no recorded fingerprint for {} at {} in run {}",
                            probe.kind.as_str(),
                            probe.path.display(),
                            evidence.run_id.as_deref().unwrap_or("unknown")
                        ));
                    }
                    "unknown"
                }
                Some(recorded) if recorded.fingerprint == probe.fingerprint => "matching",
                Some(_) => "changed",
            };
            source_rows.push(json!({
                "kind": probe.kind.as_str(),
                "path": probe.path.display().to_string(),
                "recorded_fingerprint": recorded.map(|row| json!(row.fingerprint)).unwrap_or(Value::Null),
                "current_fingerprint": probe.fingerprint,
                "recorded_rows": recorded.map(|row| json!(row.rows_total)).unwrap_or(Value::Null),
                "current_rows": probe.rows_expected,
                "status": status,
            }));
        }
    }
    for (kind, path, _) in &unsafe_rows {
        let recorded = evidence.recorded.get(&(kind.clone(), path.clone()));
        source_rows.push(json!({
            "kind": kind,
            "path": path.display().to_string(),
            "recorded_fingerprint": recorded.map(|row| json!(row.fingerprint)).unwrap_or(Value::Null),
            "current_fingerprint": Value::Null,
            "recorded_rows": recorded.map(|row| json!(row.rows_total)).unwrap_or(Value::Null),
            "current_rows": Value::Null,
            "status": "unknown",
        }));
    }
    let not_probed: Vec<Value> = evidence
        .recorded
        .keys()
        .filter(|key| !probed.contains(*key))
        .map(|(kind, path)| json!({"kind": kind, "path": path.display().to_string()}))
        .collect();
    if !not_probed.is_empty() {
        let labels: Vec<String> = not_probed
            .iter()
            .map(|entry| format!("{} at {}", entry["kind"], entry["path"]))
            .collect();
        reasons.push(format!(
            "the recorded run also covers source(s) not probed: {}",
            labels.join(", ")
        ));
    }
    let verdict = if evidence.not_imported {
        "not_imported"
    } else if source_rows.iter().any(|row| row["status"] == "changed") {
        "changed"
    } else if !reasons.is_empty() {
        "unknown"
    } else {
        "matching"
    };
    Ok(Outcome::Json(json!({
        "command": "migrate-rust",
        "stage": "drift",
        "store": store_str,
        "dry_run": true,
        "wrote": false,
        "verdict": verdict,
        "evidence": evidence.origin,
        "run_id": evidence.run_id,
        "reason": (!reasons.is_empty()).then(|| reasons.join("; ")),
        "sources": source_rows,
        "not_probed": not_probed,
        "caveat": DRIFT_CAVEAT,
    })))
}

// --- export-view -------------------------------------------------------------------

fn demo_nodes() -> Value {
    json!([
        {
            "id": "demo-deployment",
            "kind": "semantic",
            "layer": "L2",
            "state": "current",
            "title": "Deployment",
            "content": "The product ships as a zero-dependency wheel.",
            "salience": 0.5,
            "valence": 0.0,
            "confidence": 1.0,
            "valid_from": "2026-01-01T00:00:00.000Z",
            "created": "2026-01-01T00:00:00.000Z",
            "tags": [],
            "source_path": "demo",
        },
        {
            "id": "demo-scaling",
            "kind": "episodic",
            "layer": "L2",
            "state": "current",
            "title": "Scaling",
            "content": "The scaling bench measures retrieval latency at size.",
            "salience": 0.5,
            "valence": 0.0,
            "confidence": 1.0,
            "valid_from": "2026-01-01T00:00:00.000Z",
            "created": "2026-01-01T00:00:00.000Z",
            "tags": [],
            "source_path": "demo",
        },
    ])
}

fn demo_edges() -> Value {
    json!([{
        "id": "rel:demo-deployment->demo-scaling:mentions",
        "from": "demo-deployment",
        "to": "demo-scaling",
        "kind": "mentions",
        "weight": 0.5,
        "valid_from": "2026-01-01T00:00:00.000Z",
    }])
}

fn read_json_array(path: &Path, subject: &str) -> Result<Vec<Value>, CliError> {
    let text = fs::read_to_string(path).map_err(|error| {
        runtime(format!(
            "could not read {subject} {}: {error}",
            path.display()
        ))
    })?;
    let value: Value = serde_json::from_str(&text).map_err(|error| {
        runtime(format!(
            "{subject} {} is not valid JSON: {error}",
            path.display()
        ))
    })?;
    match value {
        Value::Array(items) => Ok(items),
        _ => Err(CliError::runtime(format!(
            "{subject} {} must contain a JSON array",
            path.display()
        ))),
    }
}

fn normalize_nodes(nodes: Vec<Value>) -> Result<Vec<Value>, CliError> {
    let mut normalized = Vec::with_capacity(nodes.len());
    for node in nodes {
        let Some(object) = node.as_object() else {
            return Err(CliError::runtime(
                "every node must be a JSON object carrying a string 'id'",
            ));
        };
        let Some(id) = object.get("id").and_then(Value::as_str) else {
            return Err(CliError::runtime(
                "every node must carry a non-empty string 'id'",
            ));
        };
        if id.trim().is_empty() {
            return Err(CliError::runtime(
                "every node must carry a non-empty string 'id'",
            ));
        }
        normalized.push(node);
    }
    normalized.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });
    Ok(normalized)
}

fn normalize_edges(edges: Vec<Value>) -> Result<Vec<Value>, CliError> {
    let mut normalized = Vec::with_capacity(edges.len());
    for edge in edges {
        let Some(object) = edge.as_object() else {
            return Err(CliError::runtime(
                "every relation must be a JSON object carrying 'from', 'to' and 'kind'",
            ));
        };
        for key in ["from", "to", "kind"] {
            let valid = object
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty());
            if !valid {
                return Err(CliError::runtime(format!(
                    "every relation must carry a non-empty string {key:?}"
                )));
            }
        }
        let mut edge = edge;
        if edge.get("id").is_none() {
            let derived = format!(
                "rel:{}->{}:{}",
                edge["from"].as_str().unwrap_or(""),
                edge["to"].as_str().unwrap_or(""),
                edge["kind"].as_str().unwrap_or("")
            );
            edge["id"] = json!(derived);
        }
        normalized.push(edge);
    }
    normalized.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });
    Ok(normalized)
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_html_view(document: &Value) -> String {
    let nodes = document
        .get("nodes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let edges = document
        .get("edges")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut rows = String::new();
    for node in &nodes {
        let id = escape_html(node.get("id").and_then(Value::as_str).unwrap_or(""));
        let kind = escape_html(node.get("kind").and_then(Value::as_str).unwrap_or(""));
        let title = escape_html(node.get("title").and_then(Value::as_str).unwrap_or(""));
        let content = escape_html(node.get("content").and_then(Value::as_str).unwrap_or(""));
        rows.push_str(&format!(
            "<tr><td>{id}</td><td>{kind}</td><td>{title}</td><td>{content}</td></tr>\n"
        ));
    }
    let mut edge_rows = String::new();
    for edge in &edges {
        let from = escape_html(edge.get("from").and_then(Value::as_str).unwrap_or(""));
        let to = escape_html(edge.get("to").and_then(Value::as_str).unwrap_or(""));
        let kind = escape_html(edge.get("kind").and_then(Value::as_str).unwrap_or(""));
        edge_rows.push_str(&format!(
            "<tr><td>{from}</td><td>{to}</td><td>{kind}</td></tr>\n"
        ));
    }
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <title>Rhizoma view</title>\n<style>\n\
         body{{font-family:system-ui,sans-serif;margin:2rem;background:#fafafa;color:#1b1b1b}}\n\
         table{{border-collapse:collapse;width:100%;margin-bottom:2rem}}\n\
         th,td{{border:1px solid #d0d0d0;padding:0.35rem 0.5rem;text-align:left;vertical-align:top}}\n\
         caption{{text-align:left;font-weight:600;padding-bottom:0.4rem}}\n\
         </style>\n</head>\n<body>\n<h1>Rhizoma view</h1>\n\
         <p>Self-contained static view: no scripts, no external requests.</p>\n\
         <table><caption>Nodes ({})</caption>\n\
         <tr><th>id</th><th>kind</th><th>title</th><th>content</th></tr>\n{}</table>\n\
         <table><caption>Edges ({})</caption>\n\
         <tr><th>from</th><th>to</th><th>kind</th></tr>\n{}</table>\n</body>\n</html>\n",
        nodes.len(),
        rows,
        edges.len(),
        edge_rows
    )
}

fn cmd_export_view(invocation: &Invocation) -> Result<Outcome, CliError> {
    let out_raw = invocation.require_value("out", "export-view")?;
    let out = expand_tilde(out_raw.trim());
    let store_flag = invocation.value("store");
    let from_file = invocation.value("from-file");
    let relations_file = invocation.value("relations-file");
    let demo = invocation.flag("demo");
    if store_flag.is_some() && (from_file.is_some() || demo) {
        return Err(CliError::usage(
            "export-view --store is mutually exclusive with --from-file and --demo: name the \
             store or the records, not both",
        ));
    }
    if relations_file.is_some() && from_file.is_none() {
        return Err(CliError::usage(
            "export-view --relations-file requires --from-file",
        ));
    }
    if demo && from_file.is_some() {
        return Err(CliError::usage(
            "export-view --demo is mutually exclusive with --from-file",
        ));
    }
    let mut store_reported: Option<String> = None;
    let document = if demo {
        json!({
            "schema": VIEW_SCHEMA_ID,
            "nodes": demo_nodes(),
            "edges": demo_edges(),
        })
    } else if let Some(file) = from_file {
        let nodes = normalize_nodes(read_json_array(&expand_tilde(file.trim()), "--from-file")?)?;
        let edges = match relations_file {
            Some(file) => normalize_edges(read_json_array(
                &expand_tilde(file.trim()),
                "--relations-file",
            )?)?,
            None => Vec::new(),
        };
        json!({
            "schema": VIEW_SCHEMA_ID,
            "nodes": nodes,
            "edges": edges,
        })
    } else {
        let store = require_store(invocation, "export-view")?;
        let gaia = export_gaia_settings()?;
        let state = require_existing_store_with_gaia(&store.path, gaia)?;
        store_reported = Some(store.path.display().to_string());
        state.export_view().map_err(runtime)?
    };
    if document.get("schema").and_then(Value::as_str) != Some(VIEW_SCHEMA_ID) {
        return Err(CliError::runtime(format!(
            "the exported document does not declare the {VIEW_SCHEMA_ID} schema"
        )));
    }
    atomic_write(&out, &pretty_json(&document))?;
    let html_flag = invocation.value("html");
    if let Some(html) = html_flag {
        let target = expand_tilde(html.trim());
        atomic_write(&target, render_html_view(&document).as_bytes())?;
    }
    let node_count = document["nodes"].as_array().map(Vec::len).unwrap_or(0);
    let edge_count = document["edges"].as_array().map(Vec::len).unwrap_or(0);
    let mut report = json!({
        "command": "export-view",
        "out": out.display().to_string(),
        "schema": VIEW_SCHEMA_ID,
        "nodes": node_count,
        "edges": edge_count,
    });
    if let Some(store) = store_reported {
        report["store"] = json!(store);
    }
    if let Some(html) = html_flag {
        report["html"] = json!(expand_tilde(html.trim()).display().to_string());
    }
    Ok(Outcome::Json(report))
}

// --- backup / restore ----------------------------------------------------------------

fn validate_member_path(member: &str) -> Result<PathBuf, CliError> {
    let path = Path::new(member);
    if path.is_absolute() {
        return Err(CliError::runtime(format!(
            "bundle member {member:?} must be a relative path"
        )));
    }
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(CliError::runtime(format!(
                    "bundle member {member:?} may not escape the target directory"
                )));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(CliError::runtime(format!(
            "bundle member {member:?} is not a usable path"
        )));
    }
    Ok(clean)
}

struct Bundle {
    created_at: String,
    files: Vec<(String, Vec<u8>)>,
}

fn encode_bundle(created_at: &str, files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let manifest: Vec<Value> = files
        .iter()
        .map(|(member, bytes)| {
            json!({
                "path": member,
                "size": bytes.len(),
                "crc32": crc32_hex(bytes),
            })
        })
        .collect();
    let header = json!({
        "format": BUNDLE_FORMAT,
        "created_at": created_at,
        "count": files.len(),
        "files": manifest,
    });
    let mut out = Vec::new();
    out.extend_from_slice(BUNDLE_MAGIC.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(
        serde_json::to_string(&header)
            .unwrap_or_default()
            .as_bytes(),
    );
    out.push(b'\n');
    for (_, bytes) in files {
        out.extend_from_slice(bytes);
    }
    out
}

fn decode_bundle(path: &Path) -> Result<Bundle, CliError> {
    let raw = fs::read(path).map_err(|error| {
        runtime(format!(
            "could not read the bundle {}: {error}",
            path.display()
        ))
    })?;
    let magic_end = raw.iter().position(|byte| *byte == b'\n').ok_or_else(|| {
        CliError::runtime(format!(
            "{} is not a {BUNDLE_FORMAT} bundle: no magic line",
            path.display()
        ))
    })?;
    if &raw[..magic_end] != BUNDLE_MAGIC.as_bytes() {
        return Err(CliError::runtime(format!(
            "{} is not a {BUNDLE_FORMAT} bundle: unknown magic",
            path.display()
        )));
    }
    let header_start = magic_end + 1;
    let header_end = raw[header_start..]
        .iter()
        .position(|byte| *byte == b'\n')
        .map(|offset| header_start + offset)
        .ok_or_else(|| {
            CliError::runtime(format!("{} is truncated: no bundle header", path.display()))
        })?;
    let header: Value =
        serde_json::from_slice(&raw[header_start..header_end]).map_err(|error| {
            CliError::runtime(format!(
                "{} carries a corrupt bundle header: {error}",
                path.display()
            ))
        })?;
    if header.get("format").and_then(Value::as_str) != Some(BUNDLE_FORMAT) {
        return Err(CliError::runtime(format!(
            "{} declares an unsupported bundle format",
            path.display()
        )));
    }
    let created_at = header
        .get("created_at")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let entries = header
        .get("files")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut cursor = header_end + 1;
    let mut files = Vec::with_capacity(entries.len());
    for entry in entries {
        let member = entry
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                CliError::runtime(format!("{} has a member without a path", path.display()))
            })?
            .to_string();
        validate_member_path(&member)?;
        let size = entry.get("size").and_then(Value::as_u64).ok_or_else(|| {
            CliError::runtime(format!("{} has a member without a size", path.display()))
        })? as usize;
        let expected = entry.get("crc32").and_then(Value::as_str).ok_or_else(|| {
            CliError::runtime(format!(
                "{} has a member without a checksum",
                path.display()
            ))
        })?;
        let end = cursor
            .checked_add(size)
            .filter(|end| *end <= raw.len())
            .ok_or_else(|| {
                CliError::runtime(format!(
                    "{} is truncated: member {member} is incomplete",
                    path.display()
                ))
            })?;
        let bytes = raw[cursor..end].to_vec();
        cursor = end;
        let actual = crc32_hex(&bytes);
        if actual != expected {
            return Err(CliError::runtime(format!(
                "checksum mismatch for member {member}: expected {expected}, got {actual}; the \
                 bundle is refused before any byte is written"
            )));
        }
        files.push((member, bytes));
    }
    if cursor != raw.len() {
        return Err(CliError::runtime(format!(
            "{} carries {} trailing byte(s) after the last member",
            path.display(),
            raw.len() - cursor
        )));
    }
    Ok(Bundle { created_at, files })
}

fn cmd_backup(invocation: &Invocation) -> Result<Outcome, CliError> {
    let out_raw = invocation.require_value("out", "backup")?;
    let out = expand_tilde(out_raw.trim());
    let store_flag = invocation.value("store");
    let files: Vec<String> = invocation.positionals().to_vec();
    if store_flag.is_some() && !files.is_empty() {
        return Err(CliError::usage(
            "--store and source files are mutually exclusive: name the store or the files to \
             pack, not both",
        ));
    }
    let choice = if store_flag.is_some() || files.is_empty() {
        Some(require_store(invocation, "backup")?)
    } else {
        None
    };
    if let Some(store) = choice {
        let state = require_existing_store(&store.path)?;
        state.store().backup(&out).map_err(runtime)?;
        return Ok(Outcome::Json(json!({
            "command": "backup",
            "mode": "local_store",
            "store": store.path.display().to_string(),
            "out": out.display().to_string(),
            "schema_version": SCHEMA_VERSION,
        })));
    }
    let mut members: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for file in &files {
        let source = expand_tilde(file.trim());
        let bytes = fs::read(&source)
            .map_err(|error| runtime(format!("could not read {}: {error}", source.display())))?;
        let member = file.trim().trim_start_matches("./").to_string();
        validate_member_path(&member)?;
        if members.insert(member.clone(), bytes).is_some() {
            return Err(CliError::usage(format!(
                "backup refuses the duplicate member {member:?}"
            )));
        }
    }
    let created_at = match invocation.value("created-at") {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage(
                    "--created-at must be a non-empty ISO-8601 instant",
                ));
            }
            trimmed.to_string()
        }
        None => iso8601_utc(now().millis()),
    };
    let ordered: Vec<(String, Vec<u8>)> = members.into_iter().collect();
    let manifest: Vec<Value> = ordered
        .iter()
        .map(|(member, bytes)| {
            json!({"path": member, "size": bytes.len(), "crc32": crc32_hex(bytes)})
        })
        .collect();
    let payload = encode_bundle(&created_at, &ordered);
    atomic_write(&out, &payload)?;
    Ok(Outcome::Json(json!({
        "command": "backup",
        "mode": "files",
        "format": BUNDLE_FORMAT,
        "bundle": out.display().to_string(),
        "created_at": created_at,
        "count": ordered.len(),
        "bytes": payload.len(),
        "files": manifest,
    })))
}

fn cmd_restore(invocation: &Invocation) -> Result<Outcome, CliError> {
    let bundle_raw = invocation
        .positionals()
        .first()
        .ok_or_else(|| CliError::usage("restore needs BUNDLE"))?;
    let bundle = expand_tilde(bundle_raw.trim());
    let store_flag = invocation.value("store");
    let target_flag = invocation.value("target");
    let overwrite = invocation.flag("overwrite");
    if store_flag.is_some() && target_flag.is_some() {
        return Err(CliError::usage(
            "--store and --target are mutually exclusive: restore into the store or unpack the \
             bundle into a directory, not both",
        ));
    }
    if store_flag.is_some() && overwrite {
        return Err(CliError::usage(
            "--overwrite applies to file-mode restore only: the store restore replaces the \
             contents atomically by design",
        ));
    }
    if store_flag.is_some() || target_flag.is_none() {
        let store = require_store(invocation, "restore")?;
        if !bundle.is_file() {
            return Err(CliError::runtime(format!(
                "the bundle {} does not exist",
                bundle.display()
            )));
        }
        Store::restore(&bundle, &store.path).map_err(runtime)?;
        let schema_version = Store::open(&store.path, StoreConfig::default())
            .map_err(runtime)?
            .schema_version();
        return Ok(Outcome::Json(json!({
            "command": "restore",
            "mode": "local_store",
            "store": store.path.display().to_string(),
            "bundle": bundle.display().to_string(),
            "restored": true,
            "schema_version": schema_version,
        })));
    }
    let target = expand_tilde(target_flag.unwrap_or("").trim());
    let decoded = decode_bundle(&bundle)?;
    for (member, _) in &decoded.files {
        let clean = validate_member_path(member)?;
        let dest = target.join(&clean);
        if dest.exists() && !overwrite {
            return Err(CliError::runtime(format!(
                "restore would overwrite {}: pass --overwrite to replace it; nothing was written",
                dest.display()
            )));
        }
    }
    let mut restored: Vec<Value> = Vec::with_capacity(decoded.files.len());
    for (member, bytes) in &decoded.files {
        let clean = validate_member_path(member)?;
        let dest = target.join(&clean);
        atomic_write(&dest, bytes)?;
        restored.push(json!({
            "path": member,
            "size": bytes.len(),
            "crc32": crc32_hex(bytes),
        }));
    }
    Ok(Outcome::Json(json!({
        "command": "restore",
        "mode": "files",
        "format": BUNDLE_FORMAT,
        "bundle": bundle.display().to_string(),
        "target": target.display().to_string(),
        "created_at": decoded.created_at,
        "restored": restored.len(),
        "files": restored,
    })))
}

// --- cache maintenance --------------------------------------------------------------

fn cache_journal_path(path: &Path) -> PathBuf {
    let mut raw = path.as_os_str().to_os_string();
    raw.push(CACHE_JOURNAL_SUFFIX);
    PathBuf::from(raw)
}

fn is_numeric_vector(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().all(Value::is_number),
        _ => false,
    }
}

fn entry_count(object: &Map<String, Value>) -> usize {
    object
        .keys()
        .filter(|key| key.as_str() != CACHE_SIDECAR_VERSION_KEY)
        .count()
}

struct SnapshotRead {
    present: bool,
    bytes: Option<u64>,
    status: &'static str,
    reason: Option<String>,
    loaded: Option<Map<String, Value>>,
}

fn read_snapshot(path: &Path) -> SnapshotRead {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(_) => {
            return SnapshotRead {
                present: false,
                bytes: None,
                status: "missing",
                reason: None,
                loaded: None,
            };
        }
    };
    if !metadata.is_file() {
        return SnapshotRead {
            present: true,
            bytes: None,
            status: "corrupt",
            reason: Some("path exists but is not a regular file".to_string()),
            loaded: None,
        };
    }
    let raw = match fs::read(path) {
        Ok(raw) => raw,
        Err(error) => {
            return SnapshotRead {
                present: true,
                bytes: Some(metadata.len()),
                status: "corrupt",
                reason: Some(format!("snapshot unreadable: {error}")),
                loaded: None,
            };
        }
    };
    let size = raw.len() as u64;
    match serde_json::from_slice::<Value>(&raw) {
        Ok(Value::Object(object)) => SnapshotRead {
            present: true,
            bytes: Some(size),
            status: "ok",
            reason: None,
            loaded: Some(object),
        },
        Ok(other) => SnapshotRead {
            present: true,
            bytes: Some(size),
            status: "corrupt",
            reason: Some(format!(
                "snapshot top level must be a JSON object, got {}",
                json_type_name(&other)
            )),
            loaded: None,
        },
        Err(_) => SnapshotRead {
            present: true,
            bytes: Some(size),
            status: "corrupt",
            reason: Some("snapshot is not valid JSON".to_string()),
            loaded: None,
        },
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

struct JournalRead {
    present: bool,
    bytes: Option<u64>,
    lines: usize,
    records: Vec<(String, Value)>,
    torn: usize,
    reason: Option<String>,
}

fn is_journal_header(value: &Value) -> bool {
    match value.as_object() {
        Some(object) => object.contains_key(CACHE_SIDECAR_VERSION_KEY) && !object.contains_key("k"),
        None => false,
    }
}

fn parse_journal_line(line: &str) -> Option<(String, Value)> {
    let value: Value = serde_json::from_str(line).ok()?;
    let object = value.as_object()?;
    let key = object.get("k").and_then(Value::as_str)?;
    if key.trim().is_empty() {
        return None;
    }
    let payload = object.get("v")?;
    Some((key.to_string(), payload.clone()))
}

fn read_journal(path: &Path) -> JournalRead {
    let journal = cache_journal_path(path);
    let metadata = match fs::metadata(&journal) {
        Ok(metadata) => metadata,
        Err(_) => {
            return JournalRead {
                present: false,
                bytes: None,
                lines: 0,
                records: Vec::new(),
                torn: 0,
                reason: None,
            };
        }
    };
    if !metadata.is_file() {
        return JournalRead {
            present: true,
            bytes: None,
            lines: 0,
            records: Vec::new(),
            torn: 0,
            reason: Some("journal exists but is not a regular file".to_string()),
        };
    }
    let raw = match fs::read(&journal) {
        Ok(raw) => raw,
        Err(error) => {
            return JournalRead {
                present: true,
                bytes: Some(metadata.len()),
                lines: 0,
                records: Vec::new(),
                torn: 0,
                reason: Some(format!("journal unreadable: {error}")),
            };
        }
    };
    let text = String::from_utf8_lossy(&raw).into_owned();
    let mut lines = 0;
    let mut torn = 0;
    let mut records = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(line) {
            if is_journal_header(&value) {
                continue;
            }
        }
        lines += 1;
        match parse_journal_line(line) {
            Some(record) => records.push(record),
            None => torn += 1,
        }
    }
    JournalRead {
        present: true,
        bytes: Some(raw.len() as u64),
        lines,
        records,
        torn,
        reason: None,
    }
}

fn vector_dims<'a>(values: impl Iterator<Item = &'a Value>) -> Vec<usize> {
    let mut dims: BTreeSet<usize> = BTreeSet::new();
    for value in values {
        if let Value::Array(items) = value {
            if items.iter().all(Value::is_number) {
                dims.insert(items.len());
            }
        }
    }
    dims.into_iter().collect()
}

fn cache_stats(path: &Path) -> Value {
    let snapshot = read_snapshot(path);
    let journal = read_journal(path);
    let snapshot_entries = snapshot
        .loaded
        .as_ref()
        .map(entry_count)
        .unwrap_or_default();
    let mut all_values: Vec<&Value> = Vec::new();
    if let Some(loaded) = &snapshot.loaded {
        all_values.extend(loaded.values());
    }
    all_values.extend(journal.records.iter().map(|(_, value)| value));
    let dims = vector_dims(all_values.into_iter());
    json!({
        "command": "cache",
        "operation": "stats",
        "path": path.display().to_string(),
        "snapshot_present": snapshot.present,
        "snapshot_bytes": snapshot.bytes,
        "snapshot_entries": snapshot_entries,
        "snapshot_status": snapshot.status,
        "snapshot_reason": snapshot.reason,
        "journal_present": journal.present,
        "journal_bytes": journal.bytes,
        "journal_lines": journal.lines,
        "journal_valid_lines": journal.records.len(),
        "journal_torn_lines": journal.torn,
        "journal_reason": journal.reason,
        "dims": dims,
    })
}

fn cache_verify(path: &Path) -> Value {
    let snapshot = read_snapshot(path);
    let journal = read_journal(path);
    let mut errors: Vec<String> = Vec::new();
    if snapshot.status == "corrupt" {
        errors.push(format!(
            "snapshot: {}",
            snapshot.reason.clone().unwrap_or_default()
        ));
    }
    if journal.present {
        if let Some(reason) = &journal.reason {
            errors.push(format!("journal: {reason}"));
        }
    }
    let snapshot_map = snapshot.loaded.clone().unwrap_or_default();
    let mut effective = snapshot_map.clone();
    let mut shadowed: BTreeSet<String> = BTreeSet::new();
    let mut repeated: BTreeSet<String> = BTreeSet::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (key, value) in &journal.records {
        if snapshot_map.contains_key(key) {
            shadowed.insert(key.clone());
        }
        if !seen.insert(key.clone()) {
            repeated.insert(key.clone());
        }
        effective.insert(key.clone(), value.clone());
    }
    let invalid: Vec<String> = effective
        .iter()
        .filter(|(key, value)| {
            key.as_str() != CACHE_SIDECAR_VERSION_KEY && !is_numeric_vector(value)
        })
        .map(|(key, _)| key.clone())
        .collect();
    let dims = vector_dims(effective.values());
    json!({
        "command": "cache",
        "operation": "verify",
        "path": path.display().to_string(),
        "snapshot_entries": entry_count(&snapshot_map),
        "journal_records": journal.records.len(),
        "entries": entry_count(&effective),
        "torn_lines": journal.torn,
        "shadowed_keys": shadowed.into_iter().collect::<Vec<_>>(),
        "repeated_keys": repeated.into_iter().collect::<Vec<_>>(),
        "invalid_vectors": invalid,
        "dims": dims,
        "length_mismatch": dims.len() > 1,
        "valid": errors.is_empty(),
        "errors": errors,
    })
}

fn is_versioned_envelope(loaded: &Map<String, Value>) -> bool {
    let version = loaded.get("version").and_then(Value::as_i64).is_some();
    let entries = loaded.get("entries").and_then(Value::as_object).is_some();
    version && entries
}

fn cache_compact(path: &Path) -> Result<Value, CliError> {
    let snapshot = read_snapshot(path);
    if snapshot.status == "corrupt" {
        return Err(CliError::runtime(format!(
            "corrupt snapshot at {}: {}; refusing to compact -- existing files are untouched",
            path.display(),
            snapshot.reason.unwrap_or_default()
        )));
    }
    if let Some(loaded) = &snapshot.loaded {
        if is_versioned_envelope(loaded) {
            return Err(CliError::runtime(format!(
                "snapshot at {} carries a versioned sidecar shape (version + entries); cache \
                 maintenance targets the flat embedding snapshot, refusing to fold into it",
                path.display()
            )));
        }
    }
    let journal = read_journal(path);
    if journal.present {
        if let Some(reason) = &journal.reason {
            return Err(CliError::runtime(format!(
                "journal at {} cannot be read ({reason}); refusing to fold -- existing files are \
                 untouched",
                cache_journal_path(path).display()
            )));
        }
    }
    let snapshot_map = snapshot.loaded.clone().unwrap_or_default();
    let snapshot_bytes = snapshot.bytes.unwrap_or(0);
    let journal_bytes = journal.bytes.unwrap_or(0);
    if !journal.present || journal.lines == 0 {
        return Ok(json!({
            "command": "cache",
            "operation": "compact",
            "path": path.display().to_string(),
            "no_op": true,
            "reason": if journal.present { "journal has no lines" } else { "journal absent" },
            "snapshot_entries_before": entry_count(&snapshot_map),
            "journal_lines_folded": 0,
            "journal_torn_lines": 0,
            "entries_after": entry_count(&snapshot_map),
            "bytes_before": snapshot_bytes + journal_bytes,
            "bytes_after": snapshot_bytes,
            "journal_removed": false,
        }));
    }
    let mut folded: BTreeMap<String, Value> = BTreeMap::new();
    for (key, value) in &snapshot_map {
        folded.insert(key.clone(), value.clone());
    }
    for (key, value) in &journal.records {
        folded.insert(key.clone(), value.clone());
    }
    let mut text = serde_json::to_string_pretty(&folded).map_err(runtime)?;
    text.push('\n');
    let payload = text.into_bytes();
    atomic_write(path, &payload)?;
    let journal_path = cache_journal_path(path);
    let journal_removed = match fs::remove_file(&journal_path) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    };
    let entries_after = folded
        .keys()
        .filter(|key| key.as_str() != CACHE_SIDECAR_VERSION_KEY)
        .count();
    Ok(json!({
        "command": "cache",
        "operation": "compact",
        "path": path.display().to_string(),
        "no_op": false,
        "reason": if journal_removed {
            Value::Null
        } else {
            json!("snapshot folded but the journal could not be removed; replaying it again is idempotent")
        },
        "snapshot_entries_before": entry_count(&snapshot_map),
        "journal_lines_folded": journal.lines,
        "journal_torn_lines": journal.torn,
        "entries_after": entries_after,
        "bytes_before": snapshot_bytes + journal_bytes,
        "bytes_after": payload.len(),
        "journal_removed": journal_removed,
    }))
}

fn copy_verified(source: &Path, dest: &Path) -> Result<(), CliError> {
    let bytes = fs::read(source)
        .map_err(|error| runtime(format!("could not read {}: {error}", source.display())))?;
    let digest = crc32(&bytes);
    atomic_write(dest, &bytes)?;
    let copied = fs::read(dest).map_err(|error| {
        runtime(format!(
            "could not read the backup {}: {error}",
            dest.display()
        ))
    })?;
    if copied.len() != bytes.len() || crc32(&copied) != digest {
        let _ = fs::remove_file(dest);
        return Err(CliError::runtime(format!(
            "backup verification failed for {}: the copy at {} does not match the source bytes; \
             the cache is untouched",
            source.display(),
            dest.display()
        )));
    }
    Ok(())
}

fn cache_reset(path: &Path, backup: Option<&str>) -> Result<Value, CliError> {
    let journal_path = cache_journal_path(path);
    let mut existing: Vec<(PathBuf, bool)> = Vec::new();
    if path.exists() {
        existing.push((path.to_path_buf(), false));
    }
    if journal_path.exists() {
        existing.push((journal_path.clone(), true));
    }
    if existing.is_empty() {
        return Err(CliError::runtime(format!(
            "no cache files to reset at {}; nothing to purge",
            path.display()
        )));
    }
    let snapshot = read_snapshot(path);
    let journal = read_journal(path);
    let mut effective = snapshot.loaded.clone().unwrap_or_default();
    for (key, value) in &journal.records {
        effective.insert(key.clone(), value.clone());
    }
    let entries_removed = entry_count(&effective);

    let mut backup_dest: Option<String> = None;
    let mut backup_journal_dest: Option<String> = None;
    if let Some(raw) = backup {
        let dest = expand_tilde(raw.trim());
        let dest_journal = cache_journal_path(&dest);
        for candidate in [&dest, &dest_journal] {
            if candidate.exists() {
                return Err(CliError::runtime(format!(
                    "backup path already exists: {}; refusing to overwrite a previous backup -- \
                     the cache is untouched",
                    candidate.display()
                )));
            }
        }
        for (source, is_journal) in &existing {
            let target = if *is_journal { &dest_journal } else { &dest };
            copy_verified(source, target)?;
        }
        backup_dest = Some(dest.display().to_string());
        if journal_path.exists() {
            backup_journal_dest = Some(dest_journal.display().to_string());
        }
    }

    let mut removed: Vec<String> = Vec::new();
    let mut bytes_freed = 0_u64;
    for (candidate, _) in &existing {
        let size = fs::metadata(candidate).map(|meta| meta.len()).unwrap_or(0);
        fs::remove_file(candidate).map_err(|error| {
            CliError::runtime(format!(
                "could not remove {}: {error}; cache partially reset",
                candidate.display()
            ))
        })?;
        bytes_freed += size;
        removed.push(candidate.display().to_string());
    }
    Ok(json!({
        "command": "cache",
        "operation": "reset",
        "path": path.display().to_string(),
        "backup_path": backup_dest,
        "backup_journal_path": backup_journal_dest,
        "removed": removed,
        "bytes_freed": bytes_freed,
        "entries_removed": entries_removed,
        "journal_lines_removed": journal.lines,
    }))
}

fn cmd_cache(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation.operation().ok_or_else(|| {
        CliError::usage("cache requires an operation: stats | verify | compact | reset")
    })?;
    let raw = invocation
        .positionals()
        .first()
        .ok_or_else(|| CliError::usage("cache requires PATH"))?;
    let path = expand_tilde(raw.trim());
    let report = match operation {
        "stats" => cache_stats(&path),
        "verify" => cache_verify(&path),
        "compact" => cache_compact(&path)?,
        "reset" => cache_reset(&path, invocation.value("backup"))?,
        other => {
            return Err(CliError::usage(format!(
                "unknown cache operation {other:?}"
            )));
        }
    };
    Ok(Outcome::Json(report))
}

// --- usage (T2, S1/S2/S3) -------------------------------------------------------------------

/// The resolved ledger path: `--ledger` is required and non-blank.
fn usage_ledger_path(invocation: &Invocation, operation: &str) -> Result<PathBuf, CliError> {
    let raw = invocation.require_value("ledger", &format!("usage {operation}"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage("--ledger must be a non-empty path"));
    }
    Ok(expand_tilde(trimmed))
}

/// The ledger config for this invocation: enabled when the host configuration
/// approves the opt-in — the resolved `ledger*` settings keys with the
/// `RHIZOMA_LEDGER_*` environment heads on top, the same resolution as the
/// search/context path — OR the caller passes `--enabled` as an additional
/// approval; refused loudly — with the T1 typed error — while neither does.
fn usage_ledger_config(invocation: &Invocation, path: &Path) -> Result<LedgerConfig, CliError> {
    let host = usage_ledger_settings()?;
    let enabled = host.enabled || invocation.flag("enabled");
    let config = LedgerConfig::new(path.to_path_buf()).with_enabled(enabled);
    config.require_enabled().map_err(runtime)?;
    config.validate().map_err(runtime)?;
    Ok(config)
}

/// A ledger that was never created is a clean runtime refusal naming the
/// path: the file appears on the first recorded write.
fn require_ledger_file(path: &Path) -> Result<(), CliError> {
    if !path.is_file() {
        return Err(CliError::runtime(format!(
            "usage ledger not found at {}: the ledger file is created on the first recorded write",
            path.display()
        )));
    }
    Ok(())
}

fn kind_counts_json(counts: &BTreeMap<RecordKind, u64>) -> Value {
    counts
        .iter()
        .map(|(kind, count)| (kind.as_str().to_string(), json!(count)))
        .collect::<Map<String, Value>>()
        .into()
}

fn outcome_counts_json(counts: &BTreeMap<RecordOutcome, u64>) -> Value {
    counts
        .iter()
        .map(|(outcome, count)| (outcome.as_str().to_string(), json!(count)))
        .collect::<Map<String, Value>>()
        .into()
}

/// The per-version rollup across the epochs: one entry per version with its
/// epoch count, record total and summed kind/outcome counts.
fn usage_versions_json(aggregates: &[EpochAggregate]) -> Value {
    #[derive(Default)]
    struct Rollup {
        epochs: u64,
        records: u64,
        kinds: BTreeMap<RecordKind, u64>,
        outcomes: BTreeMap<RecordOutcome, u64>,
    }
    let mut rollups: BTreeMap<&str, Rollup> = BTreeMap::new();
    for aggregate in aggregates {
        let entry = rollups.entry(aggregate.version()).or_default();
        entry.epochs += 1;
        entry.records += aggregate.total();
        for (kind, count) in aggregate.counts_by_kind() {
            *entry.kinds.entry(*kind).or_insert(0) += *count;
        }
        for (outcome, count) in aggregate.counts_by_outcome() {
            *entry.outcomes.entry(*outcome).or_insert(0) += *count;
        }
    }
    rollups
        .into_iter()
        .map(|(version, rollup)| {
            json!({
                "version": version,
                "epochs": rollup.epochs,
                "records": rollup.records,
                "counts_by_kind": kind_counts_json(&rollup.kinds),
                "counts_by_outcome": outcome_counts_json(&rollup.outcomes),
            })
        })
        .collect::<Vec<Value>>()
        .into()
}

fn usage_report(path: &Path) -> Result<Value, CliError> {
    require_ledger_file(path)?;
    let snapshot = read_ledger(path).map_err(runtime)?;
    // Pruned (tombstoned) records are skipped by every analysis consumer; an
    // unpruned ledger aggregates exactly as before.
    let unpruned = snapshot.unpruned_records();
    let aggregates = aggregates_over(snapshot.epochs(), &unpruned);
    let epochs: Vec<Value> = aggregates
        .iter()
        .map(|aggregate| {
            json!({
                "epoch": aggregate.epoch(),
                "run_id": aggregate.run_id(),
                "version": aggregate.version(),
                "started_at_ms": aggregate.started_at_ms(),
                "total": aggregate.total(),
                "counts_by_kind": kind_counts_json(aggregate.counts_by_kind()),
                "counts_by_outcome": outcome_counts_json(aggregate.counts_by_outcome()),
            })
        })
        .collect();
    Ok(json!({
        "command": "usage",
        "operation": "report",
        "schema": snapshot.schema(),
        "path": path.display().to_string(),
        "ledger_present": true,
        "epochs": epochs,
        "versions": usage_versions_json(&aggregates),
        "disclosure": LEDGER_DISCLOSURE,
    }))
}

/// One stage's latency summary as JSON.
fn latency_summary_json(summary: &LatencySummary) -> Value {
    json!({
        "samples": summary.samples(),
        "p50": summary.p50(),
        "p95": summary.p95(),
        "max": summary.max(),
    })
}

/// The per-stage latency map of a benchmark group as JSON.
fn stage_latency_json(stage_latency: &BTreeMap<String, LatencySummary>) -> Value {
    stage_latency
        .iter()
        .map(|(stage, summary)| (stage.clone(), latency_summary_json(summary)))
        .collect::<Map<String, Value>>()
        .into()
}

/// The benchmark harness (T4): the per-epoch and per-version latency
/// percentiles of the recorded records — nearest-rank p50, p95 and max of
/// every stage latency stored in the records — plus, with `--compare BEFORE
/// AFTER`, the before/after comparison of two versions or epochs with the
/// delta (`after - before`). Read-only over `read_ledger`: no clock, no
/// randomness, deterministic ordering.
fn usage_bench(path: &Path, invocation: &Invocation) -> Result<Value, CliError> {
    require_ledger_file(path)?;
    let snapshot = read_ledger(path).map_err(runtime)?;
    let epochs: Vec<Value> = benchmark_epochs(&snapshot)
        .iter()
        .map(epoch_bench_json)
        .collect();
    let versions: Vec<Value> = benchmark_versions(&snapshot)
        .iter()
        .map(version_bench_json)
        .collect();
    let mut report = json!({
        "command": "usage",
        "operation": "bench",
        "schema": snapshot.schema(),
        "path": path.display().to_string(),
        "ledger_present": true,
        "epochs": epochs,
        "versions": versions,
        "disclosure": LEDGER_DISCLOSURE,
    });
    let sides = invocation.values("compare");
    if !sides.is_empty() {
        if sides.len() != 2 {
            return Err(CliError::usage(format!(
                "--compare takes exactly two sides (BEFORE AFTER), got {}",
                sides.len()
            )));
        }
        let targets: Vec<BenchTarget> = sides
            .iter()
            .map(|side| {
                resolve_bench_target(&snapshot, side).ok_or_else(|| {
                    CliError::usage(format!(
                        "--compare side {side:?} names neither a recorded epoch index nor a \
                         version of the ledger at {}",
                        path.display()
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let before = bench_target(&snapshot, &targets[0])
            .ok_or_else(|| CliError::runtime("the resolved comparison target vanished"))?;
        let after = bench_target(&snapshot, &targets[1])
            .ok_or_else(|| CliError::runtime("the resolved comparison target vanished"))?;
        let comparison = compare_bench_groups(&before, &after);
        report["comparison"] = comparison_json(&snapshot, &targets[0], &targets[1], &comparison);
    }
    Ok(report)
}

fn epoch_bench_json(benchmark: &EpochBenchmark) -> Value {
    json!({
        "epoch": benchmark.epoch(),
        "run_id": benchmark.run_id(),
        "version": benchmark.version(),
        "started_at_ms": benchmark.started_at_ms(),
        "records": benchmark.records(),
        "payload_records": benchmark.payload_records(),
        "unparsed_payloads": benchmark.unparsed_payloads(),
        "counts_by_kind": kind_counts_json(benchmark.counts_by_kind()),
        "counts_by_outcome": outcome_counts_json(benchmark.counts_by_outcome()),
        "stage_latency_ms": stage_latency_json(benchmark.stage_latency()),
    })
}

fn version_bench_json(benchmark: &VersionBenchmark) -> Value {
    json!({
        "version": benchmark.version(),
        "epochs": benchmark.epochs(),
        "records": benchmark.records(),
        "payload_records": benchmark.payload_records(),
        "unparsed_payloads": benchmark.unparsed_payloads(),
        "counts_by_kind": kind_counts_json(benchmark.counts_by_kind()),
        "counts_by_outcome": outcome_counts_json(benchmark.counts_by_outcome()),
        "stage_latency_ms": stage_latency_json(benchmark.stage_latency()),
    })
}

/// The identity fields one comparison side carries: the epoch metadata for an
/// epoch target, the version string for a version target.
fn bench_side_identity(
    snapshot: &rhizoma_observability::LedgerSnapshot,
    target: &BenchTarget,
) -> Value {
    match target {
        BenchTarget::Epoch(index) => {
            let meta = snapshot.epochs().iter().find(|meta| meta.epoch() == *index);
            json!({
                "kind": "epoch",
                "epoch": index,
                "run_id": meta.map(|meta| meta.run_id().to_string()),
                "version": meta.map(|meta| meta.version().to_string()),
                "started_at_ms": meta.map(|meta| meta.started_at_ms()),
            })
        }
        BenchTarget::Version(version) => json!({
            "kind": "version",
            "version": version,
        }),
    }
}

fn comparison_json(
    snapshot: &rhizoma_observability::LedgerSnapshot,
    before_target: &BenchTarget,
    after_target: &BenchTarget,
    comparison: &BenchComparison,
) -> Value {
    let side = |group: &rhizoma_observability::BenchGroup| {
        json!({
            "records": group.records(),
            "payload_records": group.payload_records(),
            "unparsed_payloads": group.unparsed_payloads(),
            "counts_by_kind": kind_counts_json(group.counts_by_kind()),
            "counts_by_outcome": outcome_counts_json(group.counts_by_outcome()),
            "stage_latency_ms": stage_latency_json(group.stage_latency()),
        })
    };
    let mut before = bench_side_identity(snapshot, before_target);
    let mut after = bench_side_identity(snapshot, after_target);
    for (key, value) in side(comparison.before()).as_object().expect("side object") {
        before[key.clone()] = value.clone();
    }
    for (key, value) in side(comparison.after()).as_object().expect("side object") {
        after[key.clone()] = value.clone();
    }
    let delta_counts = |counts: &BTreeMap<RecordKind, rhizoma_observability::CountDelta>| -> Value {
        counts
            .iter()
            .map(|(kind, delta)| {
                (
                    kind.as_str().to_string(),
                    json!({
                        "before": delta.before(),
                        "after": delta.after(),
                        "delta": delta.delta(),
                    }),
                )
            })
            .collect::<Map<String, Value>>()
            .into()
    };
    let delta_outcomes =
        |counts: &BTreeMap<RecordOutcome, rhizoma_observability::CountDelta>| -> Value {
            counts
                .iter()
                .map(|(outcome, delta)| {
                    (
                        outcome.as_str().to_string(),
                        json!({
                            "before": delta.before(),
                            "after": delta.after(),
                            "delta": delta.delta(),
                        }),
                    )
                })
                .collect::<Map<String, Value>>()
                .into()
        };
    let stage_deltas: Map<String, Value> = comparison
        .delta()
        .stage_latency()
        .iter()
        .map(|(stage, delta)| {
            (
                stage.clone(),
                json!({
                    "before": delta.before().map(latency_summary_json),
                    "after": delta.after().map(latency_summary_json),
                    "delta": {
                        "p50": delta.p50(),
                        "p95": delta.p95(),
                        "max": delta.max(),
                    },
                }),
            )
        })
        .collect();
    json!({
        "before": before,
        "after": after,
        "delta": {
            "records": comparison.delta().records(),
            "payload_records": comparison.delta().payload_records(),
            "counts_by_kind": delta_counts(comparison.delta().counts_by_kind()),
            "counts_by_outcome": delta_outcomes(comparison.delta().counts_by_outcome()),
            "stage_latency_ms": Value::Object(stage_deltas),
        },
    })
}

fn usage_epochs(path: &Path) -> Result<Value, CliError> {
    require_ledger_file(path)?;
    let snapshot = read_ledger(path).map_err(runtime)?;
    let epochs: Vec<Value> = snapshot
        .epochs()
        .iter()
        .map(|meta| {
            let records = snapshot
                .records()
                .iter()
                .filter(|record| record.epoch() == meta.epoch())
                .count();
            json!({
                "epoch": meta.epoch(),
                "run_id": meta.run_id(),
                "version": meta.version(),
                "started_at_ms": meta.started_at_ms(),
                "records": records,
            })
        })
        .collect();
    Ok(json!({
        "command": "usage",
        "operation": "epochs",
        "schema": snapshot.schema(),
        "path": path.display().to_string(),
        "ledger_present": true,
        "epochs": epochs,
        "disclosure": LEDGER_DISCLOSURE,
    }))
}

/// The prune pass: open the ledger through the T1 API — which loads and
/// validates the persisted file — and run the combined pass: strip the raw
/// payloads below the explicit `--before-seq` boundary (the unchanged T1
/// behavior) and tombstone the records matching the OR-combined S7 filters
/// (`--test`, `--query`, `--before`). The filters preview by default — the
/// matching seqs are reported with a count and nothing is written — and
/// `--yes` applies. The default boundary 0 strips nothing: no record has
/// `seq < 0`, so a prune without an explicit boundary never removes anything.
fn usage_prune(
    config: &LedgerConfig,
    path: &Path,
    invocation: &Invocation,
) -> Result<Value, CliError> {
    let before_seq = invocation
        .bounded_int("before-seq", 0, i64::MAX)?
        .unwrap_or(0) as u64;
    let filter = tombstone_filter(invocation)?;
    require_ledger_file(path)?;
    let ledger = UsageLedger::new(config.clone()).map_err(runtime)?;
    let preview = !filter.is_empty() && !invocation.flag("yes");
    if preview {
        let seqs = ledger.tombstone_candidates(&filter);
        return Ok(json!({
            "command": "usage",
            "operation": "prune",
            "path": path.display().to_string(),
            "before_seq": before_seq,
            "preview": true,
            "pruned": 0,
            "tombstoned": seqs.len(),
            "tombstone_seqs": seqs,
            "records": ledger.records().len(),
            "epochs": ledger.epochs().len(),
            "disclosure": LEDGER_DISCLOSURE,
        }));
    }
    let report = ledger
        .prune_with_tombstones(before_seq, &filter)
        .map_err(runtime)?;
    Ok(json!({
        "command": "usage",
        "operation": "prune",
        "path": path.display().to_string(),
        "before_seq": before_seq,
        "preview": false,
        "pruned": report.pruned(),
        "tombstoned": report.tombstoned(),
        "records": report.records(),
        "epochs": report.epochs(),
        "disclosure": LEDGER_DISCLOSURE,
    }))
}

/// The OR-combined S7 tombstone filters from the invocation: `--test`
/// (test-tagged records), `--query <substring>` (payload query text) and
/// `--before <date>` (epoch start instant, a UTC date or instant).
fn tombstone_filter(invocation: &Invocation) -> Result<TombstoneFilter, CliError> {
    let query_substring = match invocation.value("query") {
        None => None,
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--query must be a non-empty substring"));
            }
            Some(trimmed.to_string())
        }
    };
    let before_started_at_ms = match invocation.value("before") {
        None => None,
        Some(raw) => Some(parse_utc_instant(raw).ok_or_else(|| {
            CliError::usage(format!(
                "--before must be a UTC date (YYYY-MM-DD) or instant (YYYY-MM-DDTHH:MM:SSZ), \
                 got {raw:?}"
            ))
        })?),
    };
    Ok(TombstoneFilter {
        test: invocation.flag("test"),
        query_substring,
        before_started_at_ms,
    })
}

/// Parse a UTC date or instant into epoch milliseconds: `YYYY-MM-DD` (UTC
/// midnight) or `YYYY-MM-DDTHH:MM:SSZ`. Strict (T8 item 5): the instant
/// form requires the trailing `Z` — UTC offsets (`+01:00`, `-05:00`) and a
/// missing `Z` are refused; any other shape is refused.
fn parse_utc_instant(raw: &str) -> Option<i64> {
    let (date, time) = match raw.split_once('T') {
        Some((date, time)) => (date, Some(time)),
        None => (raw, None),
    };
    let date_parts: Vec<&str> = date.split('-').collect();
    if date_parts.len() != 3
        || !date_parts
            .iter()
            .all(|part| part.len() == 4 || part.len() == 2)
        || !date_parts
            .iter()
            .all(|part| part.chars().all(|character| character.is_ascii_digit()))
    {
        return None;
    }
    let year: i64 = date_parts[0].parse().ok()?;
    let month: u32 = date_parts[1].parse().ok()?;
    let day: u32 = date_parts[2].parse().ok()?;
    if date_parts[0].len() != 4 || !(1000..=9999).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let days_in_month = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if day < 1 || day > days_in_month[(month - 1) as usize] {
        return None;
    }
    let mut millis = days_from_civil(year, month, day) * 86_400_000;
    if let Some(time) = time {
        // The instant form requires the trailing `Z` (T8 item 5): offsets
        // and a missing `Z` are refused, never silently accepted.
        let time = time.strip_suffix('Z')?;
        let time_parts: Vec<&str> = time.split(':').collect();
        if time_parts.len() != 3
            || !time_parts
                .iter()
                .all(|part| part.len() == 2 && part.chars().all(|c| c.is_ascii_digit()))
        {
            return None;
        }
        let hour: u32 = time_parts[0].parse().ok()?;
        let minute: u32 = time_parts[1].parse().ok()?;
        let second: u32 = time_parts[2].parse().ok()?;
        if hour > 23 || minute > 59 || second > 59 {
            return None;
        }
        millis += hour as i64 * 3_600_000 + minute as i64 * 60_000 + second as i64 * 1_000;
    }
    Some(millis)
}

/// Days from the Unix epoch to a proleptic Gregorian date (Howard Hinnant's
/// `days_from_civil`), std-only.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = (year - era * 400) as u64;
    let month_of_era = if month > 2 { month - 3 } else { month + 9 } as u64;
    let day_of_year = (153 * month_of_era + 2) / 5 + day as u64 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era as i64 - 719_468
}

/// The query-mining readout (S5): mined query rows carrying the outcome, the
/// result and candidate counts and the empty reason, so a reviewer can
/// classify a miss into corpus gap / candidate generation / ranking. Pruned
/// records are excluded; `--sort empty` puts empties first, `--top N` limits,
/// and the `test` tag is filtered with `--include-test` / `--test`.
fn usage_queries(path: &Path, invocation: &Invocation) -> Result<Value, CliError> {
    require_ledger_file(path)?;
    let snapshot = read_ledger(path).map_err(runtime)?;
    let sort_empty_first = match invocation.value("sort").map(str::trim) {
        None => false,
        Some("empty") => true,
        Some(other) => {
            return Err(CliError::usage(format!(
                "--sort must be \"empty\", got {other:?}"
            )));
        }
    };
    let top = invocation.bounded_int("top", 1, i64::MAX)?;
    let options = QueryMineOptions {
        sort_empty_first,
        top: None, // Coverage describes all matching records, not just the page.
        include_test: invocation.flag("include-test"),
        test_only: invocation.flag("test"),
    };
    let rows = mine_queries(snapshot.records(), &options);
    let mut by_epoch = BTreeMap::new();
    let mut with_text = 0;
    for row in &rows {
        let (total, present) = by_epoch.entry(row.epoch()).or_insert((0usize, 0usize));
        *total += 1;
        if row.query().is_some_and(|text| !text.trim().is_empty()) {
            *present += 1;
            with_text += 1usize;
        }
    }
    let epochs: Vec<_> = by_epoch.into_iter().map(|(epoch, (total, present))| json!({
        "epoch": epoch, "total": total, "with_text": present, "without_text": total - present
    })).collect();
    let queries: Vec<Value> = rows
        .iter()
        .take(
            top.and_then(|n| usize::try_from(n).ok())
                .unwrap_or(usize::MAX),
        )
        .map(|row| {
            json!({
                "seq": row.seq(),
                "epoch": row.epoch(),
                "started_at_ms": row.started_at_ms(),
                "outcome": row.outcome().as_str(),
                "test": row.is_test(),
                "query": row.query(),
                "n_results": row.n_results(),
                "empty_reason": row.empty_reason(),
                "n_candidates": row.n_candidates(),
            })
        })
        .collect();
    Ok(json!({
        "command": "usage",
        "operation": "queries",
        "schema": snapshot.schema(),
        "path": path.display().to_string(),
        "ledger_present": true,
        "coverage": {
            "total": rows.len(), "with_text": with_text,
            "without_text": rows.len() - with_text, "by_epoch": epochs,
        },
        "count": queries.len(),
        "queries": queries,
        "disclosure": LEDGER_DISCLOSURE,
    }))
}

/// The compact aggregation (T3, S6): aggregate the unpruned ledger records
/// per (UTC day × record kind) — per-day record counts, per-outcome counts,
/// empty (abstain) and degraded rates and the nearest-rank p50/p95 of
/// `total_ms` — and archive them as one JSON document at `--out` or the
/// default `<ledger-dir>/<ledger-stem>.compact-<YYYYMMDDTHHMMSSZ>.json`.
/// Pruned (tombstoned) records are excluded through `unpruned_records()`;
/// a malformed ledger is a loud refusal before any archive is written.
/// `--keep-days N` purges compact archives older than N days — derived data
/// only: the ledger itself and its rotation siblings are never touched.
fn usage_compact(path: &Path, invocation: &Invocation) -> Result<Value, CliError> {
    // Validate every option before any write: a bad --keep-days or --out
    // refuses without touching the disk.
    let keep_days = invocation.bounded_int("keep-days", 0, i64::MAX)?;
    let out_override = match invocation.value("out") {
        None => None,
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--out must be a non-empty path"));
            }
            Some(expand_tilde(trimmed))
        }
    };
    require_ledger_file(path)?;
    // Read first: a malformed ledger refuses before anything is written.
    let snapshot = read_ledger(path).map_err(runtime)?;
    let now_ms = rhizoma_observability::compact::now_ms();
    let out = match out_override {
        None => default_archive_path(path, now_ms),
        Some(out) => out,
    };
    write_compact_archive(&snapshot, path, &out).map_err(runtime)?;
    let purged = match keep_days {
        Some(keep_days) => purge_compact_archives(path, keep_days, now_ms).map_err(runtime)?,
        None => Vec::new(),
    };
    let days = compact_days(&snapshot);
    let records: u64 = days.iter().map(|day| day.records()).sum();
    Ok(json!({
        "command": "usage",
        "operation": "compact",
        "schema": snapshot.schema(),
        "path": path.display().to_string(),
        "archive": out.display().to_string(),
        "days": days.len(),
        "records": records,
        "keep_days": keep_days,
        "purged": purged
            .iter()
            .map(|purged| purged.display().to_string())
            .collect::<Vec<_>>(),
        "disclosure": LEDGER_DISCLOSURE,
    }))
}

// The telemetry environment contract strings and their effective readings
// are the shared `rhizoma-observability` telemetry-env helpers (T8 item
// 10): the emission side (`rhizoma-retrieval`'s telemetry seam) and this
// readout call the same rule, so the two can never drift. Read here for
// the `usage paths` readout only — the emission side lives in the
// retrieval telemetry.

/// The raw `NAN_TELEMETRY_MODE` value and its effective test-mode reading
/// (trimmed, case-insensitive `test`; unset means off), mirroring the
/// emission-side rule through the shared helper.
fn telemetry_mode_env() -> (Option<String>, bool) {
    match std::env::var(TEST_MODE_ENV) {
        Ok(raw) => {
            let test_mode = test_mode_from_raw(&raw);
            (Some(raw), test_mode)
        }
        Err(_) => (None, false),
    }
}

/// The raw `NAN_TELEMETRY_SAMPLE` value and its effective sample rate:
/// unset, blank, invalid or out-of-range means 1.0 (keep every event),
/// exactly the emission-side `_sample_rate` rule through the shared helper.
fn telemetry_sample_env() -> (Option<String>, f64) {
    match std::env::var(SAMPLE_ENV) {
        Ok(raw) => {
            let rate = sample_rate_from_raw(&raw);
            (Some(raw), rate)
        }
        Err(_) => (None, 1.0),
    }
}

/// Whether `stamp` is a `YYYYMMDDTHHMMSSZ` UTC stamp (16 characters).
fn is_utc_stamp(stamp: &str) -> bool {
    let bytes = stamp.as_bytes();
    bytes.len() == 16
        && bytes[8] == b'T'
        && bytes[15] == b'Z'
        && bytes.iter().enumerate().all(|(index, byte)| match index {
            0..=7 | 9..=14 => byte.is_ascii_digit(),
            _ => true,
        })
}

/// The dated rotation siblings of the ledger (`<stem>.<stamp>.jsonl` and
/// `<stem>.<stamp>.<n>.jsonl`), newest first, each with its file name, stamp
/// and size. Read-only: compact archives (`.json`), the ledger itself and
/// every other file never match.
fn rotation_siblings(ledger_path: &Path) -> Vec<Value> {
    let Some(dir) = ledger_path.parent() else {
        return Vec::new();
    };
    let Some(stem) = ledger_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
    else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let prefix = format!("{stem}.");
    let mut siblings: Vec<(String, String, u32, u64)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(prefix.as_str()) else {
            continue;
        };
        let Some(rest) = rest.strip_suffix(".jsonl") else {
            continue;
        };
        let (stamp, suffix) = match rest.split_once('.') {
            Some((stamp, suffix)) => (stamp, suffix.parse::<u32>().ok()),
            None => (rest, None),
        };
        if !is_utc_stamp(stamp) {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        let stamp = stamp.to_owned();
        siblings.push((name, stamp, suffix.unwrap_or(1), metadata.len()));
    }
    siblings.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| right.2.cmp(&left.2)));
    siblings
        .into_iter()
        .map(|(name, stamp, _suffix, size)| {
            json!({
                "file": name,
                "stamp": stamp,
                "size_bytes": size,
            })
        })
        .collect()
}

/// The ledger path readout (T3, S6): resolve the ledger path exactly like
/// every other usage verb and report, read-only, the active path, whether it
/// exists, its size, the rotation bound (`DEFAULT_MAX_BYTES`), the dated
/// rotation siblings newest first, the effective `NAN_TELEMETRY_MODE` /
/// `NAN_TELEMETRY_SAMPLE` values and the unpruned record count. Never
/// writes: a missing ledger reports `exists: false` rather than refusing.
fn usage_paths(path: &Path) -> Result<Value, CliError> {
    let exists = path.is_file();
    let size_bytes = if exists {
        fs::metadata(path).map_err(runtime)?.len()
    } else {
        0
    };
    // A missing ledger reads as an empty snapshot; a malformed one is a loud
    // refusal like every other readout.
    let records = if exists {
        read_ledger(path).map_err(runtime)?.unpruned_records().len() as u64
    } else {
        0
    };
    let (mode_raw, test_mode) = telemetry_mode_env();
    let (sample_raw, sample_rate) = telemetry_sample_env();
    Ok(json!({
        "command": "usage",
        "operation": "paths",
        "schema": LEDGER_SCHEMA_ID,
        "path": path.display().to_string(),
        "exists": exists,
        "size_bytes": size_bytes,
        "max_bytes": DEFAULT_MAX_BYTES,
        "rotation": {
            "siblings": rotation_siblings(path),
        },
        "telemetry_env": {
            "mode": {
                "env": TEST_MODE_ENV,
                "raw": mode_raw,
                "test_mode": test_mode,
            },
            "sample": {
                "env": SAMPLE_ENV,
                "raw": sample_raw,
                "rate": sample_rate,
            },
        },
        "records": records,
        "disclosure": LEDGER_DISCLOSURE,
    }))
}

fn cmd_usage(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation.operation().ok_or_else(|| {
        CliError::usage(
            "usage requires an operation: report | epochs | bench | prune | queries | compact | paths",
        )
    })?;
    let path = usage_ledger_path(invocation, operation)?;
    let config = usage_ledger_config(invocation, &path)?;
    let report = match operation {
        "report" => usage_report(&path)?,
        "epochs" => usage_epochs(&path)?,
        "bench" => usage_bench(&path, invocation)?,
        "prune" => usage_prune(&config, &path, invocation)?,
        "queries" => usage_queries(&path, invocation)?,
        "compact" => usage_compact(&path, invocation)?,
        "paths" => usage_paths(&path)?,
        other => {
            return Err(CliError::usage(format!(
                "unknown usage operation {other:?}"
            )));
        }
    };
    Ok(Outcome::Json(report))
}

// --- envelope merge -----------------------------------------------------------------

struct Envelope {
    agent: String,
    created_at: String,
    scope: Option<Value>,
    records: Vec<Value>,
    relations: Vec<Value>,
}

fn check_iso_instant(subject: &str, name: &str, value: &str) -> Result<(), CliError> {
    let bytes = value.as_bytes();
    let shaped = bytes.len() >= 20
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[10] == b'T'
        && bytes[13] == b':'
        && bytes[16] == b':'
        && value[..4]
            .chars()
            .all(|character| character.is_ascii_digit());
    if !shaped {
        return Err(CliError::runtime(format!(
            "{subject}: {name} must be an ISO-8601 instant, got {value:?}"
        )));
    }
    Ok(())
}

fn check_scope_document(subject: &str, scope: &Value) -> Result<(), CliError> {
    let Some(object) = scope.as_object() else {
        return Err(CliError::runtime(format!(
            "{subject}: scope must be a JSON object"
        )));
    };
    if let Some(kind) = object.get("kind").and_then(Value::as_str) {
        if !ENVELOPE_SCOPE_KINDS.contains(&kind) {
            return Err(CliError::runtime(format!(
                "{subject}: unknown scope kind {kind:?}; expected one of {}",
                ENVELOPE_SCOPE_KINDS
                    .iter()
                    .map(|kind| format!("'{kind}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }
    if let Some(visibility) = object.get("visibility").and_then(Value::as_str) {
        if !ENVELOPE_VISIBILITY_LEVELS.contains(&visibility) {
            return Err(CliError::runtime(format!(
                "{subject}: unknown scope visibility {visibility:?}; expected one of {}",
                ENVELOPE_VISIBILITY_LEVELS
                    .iter()
                    .map(|level| format!("'{level}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }
    Ok(())
}

fn check_unit_range(
    subject: &str,
    name: &str,
    value: f64,
    low: f64,
    high: f64,
) -> Result<(), CliError> {
    if !value.is_finite() || value < low || value > high {
        return Err(CliError::runtime(format!(
            "{subject}: {name} must be a finite number within [{low}, {high}], got {value}"
        )));
    }
    Ok(())
}

fn parse_envelope(value: &Value) -> Result<Envelope, CliError> {
    let Some(object) = value.as_object() else {
        return Err(CliError::runtime("the envelope must be a JSON object"));
    };
    match object.get("envelope_version").and_then(Value::as_i64) {
        Some(version) if version == ENVELOPE_VERSION => {}
        Some(other) => {
            return Err(CliError::runtime(format!(
                "unsupported envelope_version {other}; this build reads envelope_version {ENVELOPE_VERSION}"
            )));
        }
        None => {
            return Err(CliError::runtime(
                "the envelope requires an integer envelope_version",
            ));
        }
    }
    let agent = object
        .get("agent")
        .and_then(Value::as_str)
        .filter(|agent| !agent.trim().is_empty())
        .ok_or_else(|| CliError::runtime("the envelope requires a non-empty agent"))?
        .to_string();
    let created_at = object
        .get("created_at")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| CliError::runtime("the envelope requires a created_at instant"))?
        .to_string();
    check_iso_instant("the envelope", "created_at", &created_at)?;
    let scope = match object.get("scope") {
        None | Some(Value::Null) => None,
        Some(scope) => {
            check_scope_document("the envelope", scope)?;
            Some(scope.clone())
        }
    };
    let records_raw = object
        .get("records")
        .and_then(Value::as_array)
        .ok_or_else(|| CliError::runtime("the envelope requires a records array"))?;
    let relations_raw = object
        .get("relations")
        .and_then(Value::as_array)
        .ok_or_else(|| CliError::runtime("the envelope requires a relations array"))?;

    let mut records: Vec<Value> = Vec::with_capacity(records_raw.len());
    let mut record_ids: BTreeSet<String> = BTreeSet::new();
    for (index, record) in records_raw.iter().enumerate() {
        let subject = format!("record {index}");
        let Some(object) = record.as_object() else {
            return Err(CliError::runtime(format!(
                "{subject}: a record must be a JSON object"
            )));
        };
        for key in ["id", "title", "content"] {
            let valid = object
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty());
            if !valid {
                return Err(CliError::runtime(format!(
                    "{subject}: requires a non-empty string {key:?}"
                )));
            }
        }
        let id = object["id"].as_str().unwrap_or("").to_string();
        if !record_ids.insert(id.clone()) {
            return Err(CliError::runtime(format!(
                "duplicate record id {id:?} in the envelope"
            )));
        }
        let mut normalized = object.clone();
        if !normalized.contains_key("source") {
            normalized.insert("source".to_string(), json!(""));
        }
        if !normalized.contains_key("tags") {
            normalized.insert("tags".to_string(), json!([]));
        }
        let salience = normalized
            .get("salience")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        check_unit_range(&subject, "salience", salience, 0.0, 1.0)?;
        normalized
            .entry("salience".to_string())
            .or_insert(json!(0.0));
        let valence = normalized
            .get("valence")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        check_unit_range(&subject, "valence", valence, -1.0, 1.0)?;
        normalized
            .entry("valence".to_string())
            .or_insert(json!(0.0));
        for key in ["valid_from", "invalid_at"] {
            if let Some(instant) = normalized.get(key).and_then(Value::as_str) {
                check_iso_instant(&subject, key, instant)?;
            }
        }
        if let Some(scope) = normalized.get("scope") {
            if !scope.is_null() {
                check_scope_document(&subject, scope)?;
            }
        }
        records.push(Value::Object(normalized));
    }
    records.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });

    let mut relations: Vec<Value> = Vec::with_capacity(relations_raw.len());
    let mut relation_ids: BTreeSet<String> = BTreeSet::new();
    for (index, relation) in relations_raw.iter().enumerate() {
        let subject = format!("relation {index}");
        let Some(object) = relation.as_object() else {
            return Err(CliError::runtime(format!(
                "{subject}: a relation must be a JSON object"
            )));
        };
        let kind = object
            .get("kind")
            .and_then(Value::as_str)
            .filter(|kind| ENVELOPE_RELATION_KINDS.contains(kind))
            .ok_or_else(|| {
                CliError::runtime(format!(
                    "{subject}: kind must be one of {}",
                    ENVELOPE_RELATION_KINDS.join(", ")
                ))
            })?
            .to_string();
        for key in ["from", "to"] {
            let valid = object
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty());
            if !valid {
                return Err(CliError::runtime(format!(
                    "{subject}: requires a non-empty string {key:?}"
                )));
            }
        }
        let from = object["from"].as_str().unwrap_or("").to_string();
        let to = object["to"].as_str().unwrap_or("").to_string();
        if from == to {
            return Err(CliError::runtime(format!(
                "{subject}: self-loops are refused ({from:?})"
            )));
        }
        for endpoint in [&from, &to] {
            if !record_ids.contains(endpoint) {
                return Err(CliError::runtime(format!(
                    "{subject}: unknown endpoint {endpoint:?}"
                )));
            }
        }
        let mut normalized = object.clone();
        let id = match normalized.get("id").and_then(Value::as_str) {
            Some(id) if !id.trim().is_empty() => id.to_string(),
            _ => format!("rel:{from}->{to}:{kind}"),
        };
        if !relation_ids.insert(id.clone()) {
            return Err(CliError::runtime(format!(
                "duplicate relation id {id:?} in the envelope"
            )));
        }
        normalized.insert("id".to_string(), json!(id));
        let weight = normalized
            .get("weight")
            .and_then(Value::as_f64)
            .unwrap_or(0.5);
        check_unit_range(&subject, "weight", weight, 0.0, 1.0)?;
        normalized.entry("weight".to_string()).or_insert(json!(0.5));
        for key in ["valid_from", "invalid_at"] {
            if let Some(instant) = normalized.get(key).and_then(Value::as_str) {
                check_iso_instant(&subject, key, instant)?;
            }
        }
        relations.push(Value::Object(normalized));
    }
    relations.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });

    Ok(Envelope {
        agent,
        created_at,
        scope,
        records,
        relations,
    })
}

fn read_envelope(path: &Path) -> Result<Envelope, CliError> {
    let text = fs::read_to_string(path)
        .map_err(|error| runtime(format!("could not read {}: {error}", path.display())))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| runtime(format!("{} is not valid JSON: {error}", path.display())))?;
    parse_envelope(&value)
}

fn cmd_envelope(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation
        .operation()
        .ok_or_else(|| CliError::usage("envelope requires an operation: merge"))?;
    if operation != "merge" {
        return Err(CliError::usage(format!(
            "unknown envelope operation {operation:?}: merge"
        )));
    }
    let local = read_envelope(&expand_tilde(invocation.positionals()[0].trim()))?;
    let incoming = read_envelope(&expand_tilde(invocation.positionals()[1].trim()))?;

    let local_records: BTreeMap<String, Value> = local
        .records
        .iter()
        .map(|record| {
            (
                record["id"].as_str().unwrap_or("").to_string(),
                record.clone(),
            )
        })
        .collect();
    let local_relations: BTreeMap<String, Value> = local
        .relations
        .iter()
        .map(|relation| {
            (
                relation["id"].as_str().unwrap_or("").to_string(),
                relation.clone(),
            )
        })
        .collect();

    let mut added_records: BTreeMap<String, Value> = BTreeMap::new();
    let mut already_present_records = 0_u64;
    let mut conflicting_records: Vec<Value> = Vec::new();
    for record in &incoming.records {
        let id = record["id"].as_str().unwrap_or("").to_string();
        match local_records.get(&id) {
            Some(existing) if existing == record => already_present_records += 1,
            Some(_) => conflicting_records.push(json!({
                "kind": "record",
                "id": id,
                "incoming": record,
            })),
            None => {
                added_records.insert(id, record.clone());
            }
        }
    }
    let mut merged_record_ids: BTreeSet<String> = local_records.keys().cloned().collect();
    merged_record_ids.extend(added_records.keys().cloned());

    let mut added_relations: BTreeMap<String, Value> = BTreeMap::new();
    let mut already_present_relations = 0_u64;
    let mut conflicting_relations: Vec<Value> = Vec::new();
    for relation in &incoming.relations {
        let id = relation["id"].as_str().unwrap_or("").to_string();
        for endpoint in ["from", "to"] {
            let endpoint = relation[endpoint].as_str().unwrap_or("");
            if !merged_record_ids.contains(endpoint) {
                return Err(CliError::runtime(format!(
                    "relation {id}: unknown endpoint {endpoint}"
                )));
            }
        }
        match local_relations.get(&id) {
            Some(existing) if existing == relation => already_present_relations += 1,
            Some(_) => conflicting_relations.push(json!({
                "kind": "relation",
                "id": id,
                "incoming": relation,
            })),
            None => {
                added_relations.insert(id, relation.clone());
            }
        }
    }
    let mut conflicts: Vec<Value> = conflicting_records;
    conflicts.extend(conflicting_relations);
    conflicts.sort_by(|left, right| {
        left["kind"]
            .as_str()
            .unwrap_or("")
            .cmp(right["kind"].as_str().unwrap_or(""))
            .then_with(|| {
                left["id"]
                    .as_str()
                    .unwrap_or("")
                    .cmp(right["id"].as_str().unwrap_or(""))
            })
    });

    let mut merged_records: Vec<Value> = local_records.values().cloned().collect();
    merged_records.extend(added_records.values().cloned());
    merged_records.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });
    let mut merged_relations: Vec<Value> = local_relations.values().cloned().collect();
    merged_relations.extend(added_relations.values().cloned());
    merged_relations.sort_by(|left, right| {
        left["id"]
            .as_str()
            .unwrap_or("")
            .cmp(right["id"].as_str().unwrap_or(""))
    });

    let mut report = json!({
        "command": "envelope",
        "operation": "merge",
        "added_records": added_records.len(),
        "already_present_records": already_present_records,
        "conflicting_records": conflicts.iter().filter(|conflict| conflict["kind"] == "record").count(),
        "added_relations": added_relations.len(),
        "already_present_relations": already_present_relations,
        "conflicting_relations": conflicts.iter().filter(|conflict| conflict["kind"] == "relation").count(),
        "conflicts": conflicts,
        "records": merged_records,
        "relations": merged_relations,
    });
    if let Some(out_raw) = invocation.value("out") {
        let out = expand_tilde(out_raw.trim());
        let mut document = Map::new();
        document.insert("envelope_version".to_string(), json!(ENVELOPE_VERSION));
        document.insert("agent".to_string(), json!(local.agent));
        document.insert("created_at".to_string(), json!(local.created_at));
        if let Some(scope) = &local.scope {
            document.insert("scope".to_string(), scope.clone());
        }
        document.insert("records".to_string(), report["records"].clone());
        document.insert("relations".to_string(), report["relations"].clone());
        atomic_write(&out, &pretty_json(&Value::Object(document)))?;
        report["out"] = json!(out.display().to_string());
    }
    Ok(Outcome::Json(report))
}

// --- doctor --------------------------------------------------------------------------

#[cfg(test)]
#[test]
fn doctor_checks_the_resolved_address_before_connecting() {
    let url = "http://localhost:8082/v1";
    assert!(is_local_endpoint(url));
    let mut resolved = false;
    let result = probe_endpoint_with(
        url,
        true,
        |host, port| {
            resolved = true;
            assert_eq!((host, port), ("localhost", 8082));
            Some(([192, 0, 2, 1], port).into())
        },
        |_| panic!("a non-loopback address must never reach the connector"),
    );
    assert!(resolved, "the address guard must run after resolution");
    assert_eq!(result, (None, "probe skipped (local-only guard)".into()));
}

fn probe_endpoint(url: &str, local_only: bool) -> (Option<bool>, String) {
    probe_endpoint_with(
        url,
        local_only,
        |host, port| (host, port).to_socket_addrs().ok()?.next(),
        |addr| TcpStream::connect_timeout(addr, PROBE_TIMEOUT).map(drop),
    )
}

fn probe_endpoint_with(
    url: &str,
    local_only: bool,
    resolve: impl FnOnce(&str, u16) -> Option<SocketAddr>,
    connect: impl FnOnce(&SocketAddr) -> std::io::Result<()>,
) -> (Option<bool>, String) {
    let Some((host, port)) = url_host(url) else {
        return (Some(false), "the endpoint URL cannot be parsed".to_string());
    };
    if url_has_userinfo(url) {
        return (
            Some(false),
            "the endpoint URL carries user credentials; the probe refuses to send them".to_string(),
        );
    }
    let port = port.unwrap_or_else(|| if url.starts_with("https://") { 443 } else { 80 });
    let Some(addr) = resolve(&host, port) else {
        return (Some(false), format!("could not resolve {host}:{port}"));
    };
    if local_only && !addr.ip().is_loopback() {
        return (None, "probe skipped (local-only guard)".to_string());
    }
    match connect(&addr) {
        Ok(_) => (Some(true), format!("connected to {addr}")),
        Err(error) => (Some(false), format!("connection to {addr} failed: {error}")),
    }
}

/// Where one endpoint value came from, along the audited resolution chain: the
/// deciding key of the full environment chain, the settings document, or the
/// typed default. A settings-provided value never reads as the default.
fn provider_origin(env_chain: &[&str], settings_provided: bool) -> String {
    for key in env_chain {
        if env_nonblank(key).is_some() {
            return format!("set by {key}");
        }
    }
    if settings_provided {
        return "provided by the settings document".to_string();
    }
    "the unconfigured default".to_string()
}

fn endpoint_report(
    capability: &str,
    base_url: &str,
    model: &str,
    origin: String,
    no_probe: bool,
    local_only: bool,
) -> Value {
    let loopback = is_local_endpoint(base_url);
    let (reachable, detail) = if no_probe {
        (None, "probe skipped (--no-probe)".to_string())
    } else if local_only && !loopback {
        (None, "probe skipped (local-only guard)".to_string())
    } else {
        probe_endpoint(base_url, local_only)
    };
    json!({
        "capability": capability,
        "base_url": redact_url(base_url),
        "model": model,
        "loopback": loopback,
        "reachable": reachable,
        "detail": detail,
        "origin": origin,
    })
}

fn cmd_doctor(invocation: &Invocation) -> Result<Outcome, CliError> {
    let no_probe = invocation.flag("no-probe");
    let settings = settings_snapshot(&cwd())?;
    let local_only = local_only_guard();
    let provider = ["RHIZOMA_PROVIDER", "JAI_CTX_PROVIDER", "NAN_PROVIDER"]
        .iter()
        .find_map(|key| env_nonblank(key))
        .unwrap_or_else(|| "auto".to_string());
    let embed_url = settings
        .embed_base_url
        .clone()
        .unwrap_or_else(|| PROVIDER_DEFAULT_BASE_URL.to_string());
    let rerank_url = settings
        .rerank_base_url
        .clone()
        .unwrap_or_else(|| PROVIDER_DEFAULT_BASE_URL.to_string());
    let embed_model = settings
        .embed_model
        .clone()
        .unwrap_or_else(|| PROVIDER_DEFAULT_EMBED_MODEL.to_string());
    let rerank_model = settings
        .rerank_model
        .clone()
        .unwrap_or_else(|| PROVIDER_DEFAULT_RERANK_MODEL.to_string());

    let embed = endpoint_report(
        "embed",
        &embed_url,
        &embed_model,
        provider_origin(&EMBED_BASE_URL_ENV_CHAIN, settings.embed_base_url.is_some()),
        no_probe,
        local_only,
    );
    let rerank = endpoint_report(
        "rerank",
        &rerank_url,
        &rerank_model,
        provider_origin(
            &RERANK_BASE_URL_ENV_CHAIN,
            settings.rerank_base_url.is_some(),
        ),
        no_probe,
        local_only,
    );

    let mut violations: Vec<String> = Vec::new();
    if local_only {
        if !is_local_endpoint(&embed_url) {
            violations.push(local_only_rejection(
                "embed",
                "embed_base_url",
                &embed_url,
                embed["origin"]
                    .as_str()
                    .unwrap_or("the unconfigured default"),
                "RHIZOMA_EMBED_BASE_URL",
            ));
        }
        if !is_local_endpoint(&rerank_url) {
            violations.push(local_only_rejection(
                "rerank",
                "rerank_base_url",
                &rerank_url,
                rerank["origin"]
                    .as_str()
                    .unwrap_or("the unconfigured default"),
                "RHIZOMA_RERANK_BASE_URL",
            ));
        }
    }
    let rejection = if violations.is_empty() {
        None
    } else {
        Some(violations.join(" "))
    };

    let store_choice = configured_store(invocation)?;
    let mut local_store = json!({
        "configured": false,
        "source": Value::Null,
        "path": Value::Null,
        "available": false,
        "detail": "no localStorePath is configured",
    });
    let mut store_issue: Option<String> = None;
    let mut lexical_index = None;
    if let Some(choice) = &store_choice {
        let path = choice.path.display().to_string();
        let (available, detail) = if !choice.path.is_file() {
            (
                false,
                format!("the store file {} does not exist", choice.path.display()),
            )
        } else {
            match Store::diagnose(&choice.path) {
                Ok((report, health)) if report.is_clean() => {
                    lexical_index = Some(health);
                    (
                        true,
                        format!(
                            "the store is readable (schema version {})",
                            report.schema_version
                        ),
                    )
                }
                Ok((report, _)) => (
                    false,
                    format!(
                        "the store reports {} integrity problem(s)",
                        report.problems.len()
                    ),
                ),
                Err(error) => (false, format!("the store could not be opened: {error}")),
            }
        };
        local_store = json!({
            "configured": true,
            "source": choice.source,
            "path": path,
            "available": available,
            "lexical_index": lexical_index,
            "detail": detail,
        });
        if !available {
            store_issue = Some(format!(
                "the configured local store {path} is unavailable: {detail}; create it with \
                 `rhiz remember --store {path} ...` or point RHIZOMA_LOCAL_STORE_PATH at a \
                 readable store"
            ));
        }
    }

    let mut issues: Vec<String> = vec![
        "the rhiz CLI resolves provider configuration from the environment chain \
         (RHIZOMA_* > JAI_CTX_* > NAN_*) and the settings chain (workspace .rhizoma.json > \
         global settings file > typed defaults); credentials stay environment-only and are \
         never read from a settings file"
            .to_string(),
    ];
    if let Some(rejection) = &rejection {
        issues.push(rejection.clone());
    }
    if let Some(store_issue) = &store_issue {
        issues.push(store_issue.clone());
    }
    let ok = rejection.is_none() && store_issue.is_none();
    // The report tells the truth about the guard: the effective guard is the
    // environment one; a settings `localOnly` requirement arms nothing, so it
    // must never read as protection.
    let local_only_protected_by = if local_only {
        "the environment guard (RHIZOMA_LOCAL_ONLY / JAI_CTX_LOCAL_ONLY)"
    } else if settings.local_only {
        "nothing: the effective guard reads the environment only; the resolved settings \
         localOnly (settings document or typed default) does not arm it"
    } else {
        "nothing: local-only is not requested (resolved settings localOnly is false) and \
         the environment guard is not armed"
    };
    let report = json!({
        "command": "doctor",
        "build": rhizoma_server::state::BUILD_ID,
        "provider": provider,
        "local_only_guard": local_only,
        "settings_local_only": settings.local_only,
        "local_only_protected_by": local_only_protected_by,
        "embed": embed,
        "rerank": rerank,
        "local_store": local_store,
        "ok": ok,
        "issues": issues,
    });
    if let Some(rejection) = rejection {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "{rejection}");
        let _ = stderr.flush();
        return Ok(Outcome::JsonFail(report));
    }
    if let Some(store_issue) = store_issue {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "rhiz: {store_issue}");
        let _ = stderr.flush();
        return Ok(Outcome::JsonFail(report));
    }
    Ok(Outcome::Json(report))
}

// --- init ---------------------------------------------------------------------------

fn validate_endpoint_flag(name: &str, url: &str) -> Result<String, CliError> {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(CliError::usage(format!("--{name} must be a non-empty URL")));
    }
    if url_has_userinfo(trimmed) {
        return Err(CliError::runtime(format!(
            "--{name} must not carry a credential: put the key in the environment instead"
        )));
    }
    if url_host(trimmed).is_none() {
        return Err(CliError::runtime(format!(
            "--{name} must be an http(s) URL, got {trimmed:?}"
        )));
    }
    Ok(trimmed.to_string())
}

fn cmd_init(invocation: &Invocation) -> Result<Outcome, CliError> {
    let local_only_flag = invocation.flag("local-only");
    let local_only = local_only_flag || local_only_guard();
    let path = settings_path(invocation.value("path"));
    if path.exists() && !invocation.flag("force") {
        return Err(CliError::runtime(format!(
            "settings file already exists: {}",
            path.display()
        )));
    }
    let embed_url = match invocation.value("embed-url") {
        Some(url) => validate_endpoint_flag("embed-url", url)?,
        None => INIT_DEFAULT_BASE_URL.to_string(),
    };
    let rerank_url = match invocation.value("rerank-url") {
        Some(url) => validate_endpoint_flag("rerank-url", url)?,
        None => INIT_DEFAULT_BASE_URL.to_string(),
    };
    let embed_model = invocation
        .value("embed-model")
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty())
        .unwrap_or_else(|| INIT_DEFAULT_EMBED_MODEL.to_string());
    let rerank_model = invocation
        .value("rerank-model")
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty());
    if local_only {
        let mut violations: Vec<String> = Vec::new();
        if !is_local_endpoint(&embed_url) {
            violations.push(local_only_rejection(
                "embed",
                "embed_base_url",
                &embed_url,
                "set by --embed-url",
                "RHIZOMA_EMBED_BASE_URL",
            ));
        }
        if !is_local_endpoint(&rerank_url) {
            violations.push(local_only_rejection(
                "rerank",
                "rerank_base_url",
                &rerank_url,
                "set by --rerank-url",
                "RHIZOMA_RERANK_BASE_URL",
            ));
        }
        if !violations.is_empty() {
            return Err(CliError::runtime(violations.join(" ")));
        }
    }
    let mut document = Map::new();
    document.insert("embedBaseUrl".to_string(), json!(embed_url));
    document.insert("embedModel".to_string(), json!(embed_model));
    document.insert("rerankBaseUrl".to_string(), json!(rerank_url));
    document.insert(
        "rerankModel".to_string(),
        match &rerank_model {
            Some(model) => json!(model),
            None => Value::Null,
        },
    );
    if local_only_flag {
        document.insert("localOnly".to_string(), json!(true));
        document.insert(
            "localStorePath".to_string(),
            json!(INIT_DEFAULT_LOCAL_STORE_PATH),
        );
    }
    atomic_write(&path, &pretty_json(&Value::Object(document)))?;
    Ok(Outcome::Json(json!({
        "command": "init",
        "path": path.display().to_string(),
        "embed": {"base_url": embed_url, "model": embed_model},
        "rerank": {
            "base_url": rerank_url,
            "model": match &rerank_model { Some(model) => json!(model), None => Value::Null },
        },
        "local_only": local_only,
        "wrote_local_only": local_only_flag,
    })))
}

// --- capabilities ---------------------------------------------------------------------

fn cmd_capabilities(invocation: &Invocation) -> Result<Outcome, CliError> {
    let workspace = match invocation.value("workspace") {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--workspace must be a non-empty path"));
            }
            expand_tilde(trimmed)
        }
        None => match env_nonblank("RHIZOMA_WORKSPACE") {
            Some(raw) => expand_tilde(&raw),
            None => cwd(),
        },
    };
    if !workspace.is_dir() {
        return Err(CliError::runtime(format!(
            "the workspace {} is not a directory",
            workspace.display()
        )));
    }
    let settings = settings_snapshot(&workspace)?;
    let mut capabilities = Map::new();
    for (tool, enabled) in &settings.tool_switches {
        capabilities.insert(tool.clone(), json!({"enabled": enabled}));
    }
    let tools_published: Vec<String> = settings
        .tool_switches
        .iter()
        .filter(|(_, enabled)| **enabled)
        .map(|(tool, _)| tool.clone())
        .collect();
    let denied: Vec<String> = settings
        .tool_switches
        .iter()
        .filter(|(_, enabled)| !**enabled)
        .map(|(tool, _)| tool.clone())
        .collect();
    let catalogue = json!({
        "tools": settings.tool_switches,
        "keyword_index": settings.keyword_index,
        "engram_bound": settings.engram_bound,
        "ann": settings.ann,
        "output_guardrail": settings.output_guardrail,
        "mode": settings.mode,
        "model_placement": settings.model_placement,
    });
    let fingerprint = crc32_hex(
        serde_json::to_string(&catalogue)
            .unwrap_or_default()
            .as_bytes(),
    );
    Ok(Outcome::Json(json!({
        "command": "capabilities",
        "kind": "rhizoma-capabilities/1",
        "contract_fingerprint": format!("crc32:{fingerprint}"),
        "scope": {
            "workspace_root": workspace.display().to_string(),
            "start_dir": cwd().display().to_string(),
        },
        "capabilities": capabilities,
        "denied": denied,
        "tools_published": tools_published,
        "settings": {
            "local_only": settings.local_only,
            "local_store_path": settings.local_store_path,
            "embed_base_url": settings.embed_base_url.as_deref().map(redact_url),
            "rerank_base_url": settings.rerank_base_url.as_deref().map(redact_url),
            "embed_model": settings.embed_model,
            "rerank_model": settings.rerank_model,
            "keyword_index": settings.keyword_index,
            "engram_bound": settings.engram_bound,
            "ann": settings.ann,
            "output_guardrail": settings.output_guardrail,
            "model_placement": settings.model_placement,
            "mode": settings.mode,
        },
        "exit_codes": {"ok": 0, "error": 1, "usage": 2},
        "limits": CAPABILITY_LIMITS,
        "offline": true,
    })))
}

// --- studio ---------------------------------------------------------------------------

fn emit_stdout_line(value: &Value) -> Result<(), CliError> {
    let text = serde_json::to_string(value).map_err(runtime)?;
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{text}")
        .map_err(|error| runtime(format!("could not write stdout: {error}")))?;
    stdout
        .flush()
        .map_err(|error| runtime(format!("could not flush stdout: {error}")))
}

fn cmd_studio(invocation: &Invocation) -> Result<Outcome, CliError> {
    let port = invocation.bounded_int("port", 0, 65_535)?.unwrap_or(8765) as u16;
    let host = invocation
        .value("host")
        .map(str::trim)
        .filter(|host| !host.is_empty())
        .unwrap_or("127.0.0.1")
        .to_string();
    let store_path = match invocation.value("db") {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CliError::usage("--db must be a non-empty path"));
            }
            expand_tilde(trimmed)
        }
        None => expand_tilde(DEFAULT_STORE_PATH),
    };
    if let Some(state_dir) = invocation.value("gaia-state-dir") {
        if state_dir.trim().is_empty() {
            return Err(CliError::usage("--gaia-state-dir must be a non-empty path"));
        }
    }
    let admin = invocation.flag("admin");
    let settings = settings_snapshot(&cwd())?;
    // The caretaker seam: configured when the session states a state dir
    // (`--gaia-state-dir`) or the settings document already carries the gaia
    // keys (provisioned); otherwise the session stays caretaker-less and the
    // Studio read views report the honest unavailability.
    let document = gaia_settings_document(invocation)?;
    let gaia = GaiaSettings::from_document(&document).map_err(runtime)?;
    let gaia = if let Some(raw) = invocation.value("gaia-state-dir") {
        gaia.with_state_dir(expand_tilde(raw.trim()))
    } else if gaia.is_configured() {
        let state_dir = match &gaia.state_dir {
            Some(dir) => expand_tilde(&dir.display().to_string()),
            None => expand_tilde(DEFAULT_GAIA_STATE_DIR),
        };
        gaia.with_state_dir(state_dir)
    } else {
        GaiaSettings::default()
    };
    let config = ServerConfig::new(&store_path)
        .with_settings(settings)
        .with_host(host.clone())
        .with_port(port)
        .with_gaia(gaia)
        .with_usage_ledger(
            UsageLedgerSettings::resolve(&document, ledger_env_lookup).map_err(runtime)?,
        )
        .admin(admin);
    let state = AppState::open(&config).map_err(runtime)?;
    let mut server = match Server::bind(config, state) {
        Ok(server) => server,
        Err(error) => {
            let message = error.to_string();
            return match error {
                rhizoma_server::ServerError::NonLoopbackHost { .. } => {
                    Err(CliError::usage(message))
                }
                _ => Err(CliError::runtime(message)),
            };
        }
    };
    let bound = server.local_addr();
    emit_stdout_line(&json!({
        "command": "studio",
        "host": host,
        "port": bound.port(),
        "url": format!("http://{host}:{}/", bound.port()),
        "read_only": !admin,
        "admin": admin,
        "store": store_path.display().to_string(),
        "pid": std::process::id(),
    }))?;
    if let Some(token) = server.admin_token() {
        // The per-session token goes to the local console only: never into the
        // JSON document, never stored, never logged and never served.
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "admin mode: ON -- session token: {token}");
        let _ = stderr.flush();
    }
    // The transport runs its accept loop on its own thread; the CLI process is
    // the host and stays alive until it is interrupted.
    loop {
        std::thread::sleep(Duration::from_secs(3600));
        if server.local_addr().port() == 0 {
            server.shutdown();
            break;
        }
    }
    Ok(Outcome::Nothing)
}

// --- gaia -----------------------------------------------------------------------------

/// The spellings that turn the Gaia opt-in on (the audited truthy set).
const GAIA_TRUTHY: [&str; 4] = ["1", "true", "yes", "on"];

/// The operations that write Gaia state and therefore require the opt-in
/// approval (audited `GAIA_GATE_OPS`): `status`, `trace` and `cron` never gate
/// and `provision` is the act of approving itself.
const GAIA_GATE_OPS: [&str; 7] = [
    "review", "cure", "reorder", "purge", "restore", "expire", "run",
];

fn gaia_truthy(raw: &str) -> bool {
    GAIA_TRUTHY.contains(&raw.to_ascii_lowercase().as_str())
}

/// A positive integer environment knob of the Gaia family: blank is absence,
/// a non-integer or non-positive value is a loud refusal naming the variable.
fn gaia_env_number(name: &str) -> Result<Option<u64>, CliError> {
    let Some(raw) = env_nonblank(name) else {
        return Ok(None);
    };
    let value: i64 = raw
        .parse()
        .map_err(|_| CliError::runtime(format!("{name} must be an integer, got {raw:?}")))?;
    if value < 1 {
        return Err(CliError::runtime(format!(
            "{name} must be a positive integer, got {value}"
        )));
    }
    Ok(Some(value as u64))
}

/// The settings document the Gaia keys live in (the same file the settings
/// chain reads): `--path`, else `RHIZOMA_SETTINGS`, else the documented
/// default. A missing file reads as `{}`; a malformed one is a loud refusal
/// naming the path.
fn gaia_settings_document(invocation: &Invocation) -> Result<Map<String, Value>, CliError> {
    settings_document(invocation.value("path"))
}

/// The settings document of the host configuration chain: `explicit`, else
/// `RHIZOMA_SETTINGS`, else the legacy override, else the documented default.
/// A missing file reads as `{}`; a malformed one is a loud refusal naming the
/// path.
fn settings_document(explicit: Option<&str>) -> Result<Map<String, Value>, CliError> {
    let path = settings_path(explicit);
    match fs::read_to_string(&path) {
        Ok(text) => {
            let value: Value = serde_json::from_str(&text).map_err(|error| {
                CliError::runtime(format!(
                    "malformed settings file {}: {error}",
                    path.display()
                ))
            })?;
            match value {
                Value::Object(object) => Ok(object),
                _ => Err(CliError::runtime(format!(
                    "malformed settings file {}: the document must be a JSON object",
                    path.display()
                ))),
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(error) => Err(CliError::runtime(format!(
            "could not read the settings file {}: {error}",
            path.display()
        ))),
    }
}

/// The environment head lookup of the usage ledger settings: the path head
/// expands `~/`, the enabled head stays verbatim for the truthy gate.
fn ledger_env_lookup(key: &str) -> Option<String> {
    match key {
        LEDGER_PATH_ENV => {
            env_nonblank(key).map(|value| expand_tilde(&value).to_string_lossy().into_owned())
        }
        _ => env_nonblank(key),
    }
}

/// The host-level usage ledger settings (usage-telemetry T3b): the `ledger*`
/// keys of the settings document with the environment heads on top
/// (`RHIZOMA_LEDGER_ENABLED`, `RHIZOMA_LEDGER_PATH`). The ledger stays off
/// unless the host configuration asks for it; an enabled approval without a
/// path is a loud refusal.
fn usage_ledger_settings() -> Result<UsageLedgerSettings, CliError> {
    let document = settings_document(None)?;
    UsageLedgerSettings::resolve(&document, ledger_env_lookup).map_err(runtime)
}

/// One Gaia agent endpoint: http(s), never a credential (the refused value is
/// never echoed).
fn validate_gaia_agent_url(url: &str, origin: &str) -> Result<String, CliError> {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(CliError::usage(
            "the gaia agent endpoint must be a non-empty URL",
        ));
    }
    if url_has_userinfo(trimmed) {
        return Err(CliError::runtime(format!(
            "gaia agent endpoint ({origin}) must not carry a credential: put the key in the environment instead"
        )));
    }
    if url_host(trimmed).is_none() {
        return Err(CliError::runtime(format!(
            "gaia agent endpoint ({origin}) must be an http(s) URL"
        )));
    }
    Ok(trimmed.to_string())
}

/// The store chain: flag > `RHIZOMA_GAIA_STORE_PATH` > the settings
/// `gaiaStorePath` > `RHIZOMA_LOCAL_STORE_PATH` > the settings
/// `localStorePath` > the documented default.
fn gaia_store_choice(
    invocation: &Invocation,
    gaia_store: Option<&PathBuf>,
    settings: &RhizomaSettings,
) -> Result<PathBuf, CliError> {
    if let Some(raw) = invocation.value("store") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage("--store must be a non-empty path"));
        }
        return Ok(expand_tilde(trimmed));
    }
    if let Some(raw) = env_nonblank(GAIA_STORE_PATH_ENV) {
        return Ok(expand_tilde(&raw));
    }
    if let Some(path) = gaia_store {
        return Ok(expand_tilde(&path.display().to_string()));
    }
    if let Some(raw) = env_nonblank(LOCAL_STORE_PATH_ENV) {
        return Ok(expand_tilde(&raw));
    }
    if let Some(configured) = settings.local_store_path.as_deref() {
        let trimmed = configured.trim();
        if !trimmed.is_empty() {
            return Ok(expand_tilde(trimmed));
        }
    }
    Ok(expand_tilde(DEFAULT_STORE_PATH))
}

/// One caretaker resolution: the Gaia settings (flag > env > settings >
/// documented default), the canonical store the caretaker maintains and the
/// state directory.
fn gaia_resolve(
    invocation: &Invocation,
    document: &Map<String, Value>,
) -> Result<(GaiaSettings, PathBuf, PathBuf), CliError> {
    let gaia = GaiaSettings::from_document(document).map_err(runtime)?;
    let settings = settings_snapshot(&cwd())?;
    let enabled = match env_nonblank(GAIA_ENABLED_ENV) {
        Some(raw) => gaia_truthy(&raw),
        None => gaia.enabled,
    };
    let state_dir = if let Some(raw) = invocation.value("state-dir") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::usage("--state-dir must be a non-empty path"));
        }
        expand_tilde(trimmed)
    } else if let Some(raw) = env_nonblank(GAIA_STATE_DIR_ENV) {
        expand_tilde(&raw)
    } else if let Some(dir) = &gaia.state_dir {
        expand_tilde(&dir.display().to_string())
    } else {
        expand_tilde(DEFAULT_GAIA_STATE_DIR)
    };
    let store = gaia_store_choice(invocation, gaia.store_path.as_ref(), &settings)?;
    let batch_size = match invocation.bounded_int("batch-size", 1, 1_000_000)? {
        Some(value) => Some(value as usize),
        None => match gaia_env_number(GAIA_BATCH_SIZE_ENV)? {
            Some(value) => Some(usize::try_from(value).map_err(|_| {
                CliError::runtime(format!("{GAIA_BATCH_SIZE_ENV} is out of range"))
            })?),
            None => gaia.batch_size,
        },
    };
    let max_actions_per_run = invocation
        .bounded_int("max-actions-per-run", 1, 1_000_000)?
        .map(|value| value as usize);
    let max_state_bytes = match invocation.bounded_int("max-state-bytes", 1, i64::MAX)? {
        Some(value) => Some(value as u64),
        None => match gaia_env_number(GAIA_MAX_STATE_BYTES_ENV)? {
            Some(value) => Some(value),
            None => gaia.max_state_bytes,
        },
    };
    let agent_model = invocation
        .value("agent-model")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| env_nonblank(GAIA_AGENT_MODEL_ENV))
        .or_else(|| gaia.agent_model.clone());
    let agent_base_url = match invocation.value("agent-base-url") {
        Some(raw) => Some(validate_gaia_agent_url(
            raw,
            "stated explicitly as --agent-base-url",
        )?),
        None => match env_nonblank(GAIA_AGENT_BASE_URL_ENV) {
            Some(raw) => Some(validate_gaia_agent_url(
                &raw,
                &format!("set by {GAIA_AGENT_BASE_URL_ENV}"),
            )?),
            None => match gaia.agent_base_url.clone() {
                Some(raw) => Some(validate_gaia_agent_url(&raw, "set by gaiaAgentBaseUrl")?),
                None => None,
            },
        },
    };
    let mut resolved = GaiaSettings::default()
        .with_enabled(enabled)
        .with_state_dir(state_dir.clone())
        .with_store_path(store.clone());
    if let Some(value) = batch_size {
        resolved = resolved.with_batch_size(value);
    }
    if let Some(value) = max_actions_per_run {
        resolved = resolved.with_max_actions_per_run(value);
    }
    if let Some(value) = max_state_bytes {
        resolved = resolved.with_max_state_bytes(value);
    }
    if let Some(value) = agent_model {
        resolved = resolved.with_agent_model(value);
    }
    if let Some(value) = agent_base_url {
        resolved = resolved.with_agent_base_url(value);
    }
    Ok((resolved, store, state_dir))
}

/// Opens the shared server state with the resolved caretaker settings: every
/// operation goes through the server's Gaia seam.
fn gaia_open(store: &Path, gaia: GaiaSettings) -> Result<Arc<AppState>, CliError> {
    let settings = settings_snapshot(&cwd())?;
    let config = ServerConfig::new(store)
        .with_settings(settings)
        .with_gaia(gaia);
    AppState::open(&config).map_err(runtime)
}

/// Wraps one caretaker report in the CLI's one-JSON-document envelope.
fn gaia_document(report: Value, operation: &str, store: &Path, state_dir: &Path) -> Value {
    let mut document = match report {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    document.insert("command".to_string(), json!("gaia"));
    document.insert("operation".to_string(), json!(operation));
    document.insert("available".to_string(), json!(true));
    document.insert("store".to_string(), json!(store.display().to_string()));
    document.insert(
        "state_dir".to_string(),
        json!(state_dir.display().to_string()),
    );
    Value::Object(document)
}

fn gaia_provision(invocation: &Invocation) -> Result<Outcome, CliError> {
    let path = settings_path(invocation.value("path"));
    let mut document = gaia_settings_document(invocation)?;
    let mut changed: Vec<String> = Vec::new();
    document.insert("gaiaEnabled".to_string(), json!(true));
    changed.push("gaiaEnabled".to_string());
    if let Some(raw) = invocation.value("store-path") {
        document.insert("gaiaStorePath".to_string(), json!(raw.trim()));
        changed.push("gaiaStorePath".to_string());
    }
    if let Some(raw) = invocation.value("state-dir") {
        document.insert("gaiaStateDir".to_string(), json!(raw.trim()));
        changed.push("gaiaStateDir".to_string());
    }
    if let Some(raw) = invocation.value("agent-model") {
        document.insert("gaiaAgentModel".to_string(), json!(raw.trim()));
        changed.push("gaiaAgentModel".to_string());
    }
    if let Some(raw) = invocation.value("agent-base-url") {
        let url = validate_endpoint_flag("agent-base-url", raw)?;
        if local_only_guard() && !is_local_endpoint(&url) {
            return Err(CliError::runtime(local_only_rejection(
                "gaia agent",
                "gaiaAgentBaseUrl",
                &url,
                "set by --agent-base-url",
                "RHIZOMA_GAIA_AGENT_BASE_URL",
            )));
        }
        document.insert("gaiaAgentBaseUrl".to_string(), json!(url));
        changed.push("gaiaAgentBaseUrl".to_string());
    }
    if let Some(batch_size) = invocation.bounded_int("batch-size", 1, 1_000_000)? {
        document.insert("gaiaBatchSize".to_string(), json!(batch_size));
        changed.push("gaiaBatchSize".to_string());
    }
    if let Some(max_bytes) = invocation.bounded_int("max-state-bytes", 1, i64::MAX)? {
        document.insert("gaiaMaxStateBytes".to_string(), json!(max_bytes));
        changed.push("gaiaMaxStateBytes".to_string());
    }
    let dry_run = invocation.flag("dry-run");
    if !dry_run {
        atomic_write(&path, &pretty_json(&Value::Object(document.clone())))?;
    }
    let (gaia, store, state_dir) = gaia_resolve(invocation, &document)?;
    let gaia = gaia
        .with_enabled(true)
        .with_state_dir(state_dir.clone())
        .with_store_path(store.clone());
    let mut report = json!({
        "command": "gaia",
        "operation": "provision",
        "path": path.display().to_string(),
        "written": !dry_run,
        "dry_run": dry_run,
        "changed": changed,
        "store": store.display().to_string(),
        "state_dir": state_dir.display().to_string(),
        "available": true,
        "installed": false,
    });
    if !dry_run {
        // The caretaker's own provision approves the opt-in and ensures the
        // state directory layout (an existing checkpoint is kept as is).
        let provisioned =
            rhizoma_server::gaia::gaia_provision_for(&gaia, &store).map_err(runtime)?;
        for key in ["state_file", "schema_version", "created", "directories"] {
            report[key] = provisioned.get(key).cloned().unwrap_or(Value::Null);
        }
    }
    if let Some(schedule) = invocation.value("schedule") {
        let schedule = schedule.trim();
        let schedule = if schedule.is_empty() {
            GAIA_DEFAULT_SCHEDULE
        } else {
            schedule
        };
        let cron =
            rhizoma_server::gaia::gaia_cron_for(&gaia, &store, Some(schedule)).map_err(runtime)?;
        report["schedule"] = json!(schedule);
        report["cron"] = cron.get("line").cloned().unwrap_or(Value::Null);
    }
    Ok(Outcome::Json(report))
}

fn gaia_cron(invocation: &Invocation) -> Result<Outcome, CliError> {
    let schedule = invocation
        .value("schedule")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(GAIA_DEFAULT_SCHEDULE)
        .to_string();
    let document = gaia_settings_document(invocation)?;
    let (gaia, store, state_dir) = gaia_resolve(invocation, &document)?;
    let gaia = gaia
        .with_state_dir(state_dir.clone())
        .with_store_path(store.clone());
    let cron =
        rhizoma_server::gaia::gaia_cron_for(&gaia, &store, Some(&schedule)).map_err(runtime)?;
    let line = cron
        .get("line")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(Outcome::Json(json!({
        "command": "gaia",
        "operation": "cron",
        "schedule": schedule,
        "line": line,
        "cron_line": line,
        "store": store.display().to_string(),
        "state_dir": state_dir.display().to_string(),
        "installed": false,
        "written": false,
    })))
}

fn cmd_gaia(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation
        .operation()
        .ok_or_else(|| CliError::usage("gaia requires an operation"))?;
    for (name, max) in [
        ("batch-size", 1_000_000_i64),
        ("max-actions-per-run", 1_000_000),
        ("max-state-bytes", i64::MAX),
        ("limit", 200),
    ] {
        let _ = invocation.bounded_int(name, 1, max)?;
    }
    if let Some(raw) = invocation.value("agent-base-url") {
        let _ = validate_endpoint_flag("agent-base-url", raw)?;
    }
    match operation {
        "provision" => gaia_provision(invocation),
        "cron" => gaia_cron(invocation),
        other => gaia_operation(invocation, other),
    }
}

/// One caretaker operation over the resolved store and state directory through
/// the server's Gaia seam: the opt-in gate first, then the engine's own
/// operation (its guards, its reports) as the CLI's one JSON document.
fn gaia_operation(invocation: &Invocation, operation: &str) -> Result<Outcome, CliError> {
    match operation {
        "run" | "review" | "cure" | "reorder" | "purge" | "restore" | "expire" | "status"
        | "trace" => {}
        other => return Err(CliError::usage(format!("unknown gaia operation {other:?}"))),
    }
    let document = gaia_settings_document(invocation)?;
    let (gaia, store, state_dir) = gaia_resolve(invocation, &document)?;
    if GAIA_GATE_OPS.contains(&operation) && !gaia.enabled {
        return Err(CliError::runtime(
            "gaia is not enabled: run 'rhiz gaia provision' to approve the opt-in \
             (or set RHIZOMA_GAIA_ENABLED=1 for this invocation)",
        ));
    }
    if let Some(url) = gaia.agent_base_url.clone() {
        if local_only_guard() && !is_local_endpoint(&url) {
            return Err(CliError::runtime(local_only_rejection(
                "gaia-agent",
                "gaiaAgentBaseUrl",
                &url,
                "set by gaiaAgentBaseUrl",
                "RHIZOMA_GAIA_AGENT_BASE_URL",
            )));
        }
    }
    let state = gaia_open(&store, gaia)?;
    let report = match operation {
        "run" => state.gaia_run(),
        "review" => state.gaia_review(),
        "cure" | "reorder" | "purge" => state.gaia_apply(operation),
        "restore" => {
            let keys: Option<Vec<String>> = match invocation.value("key") {
                Some(raw) => {
                    let key = raw.trim();
                    if key.is_empty() {
                        return Err(CliError::usage("--key must be a non-empty quarantined key"));
                    }
                    Some(vec![key.to_string()])
                }
                None => None,
            };
            let backup_path = match invocation.value("backup-path") {
                Some(raw) if raw.trim().is_empty() => {
                    return Err(CliError::usage("--backup-path must be a non-empty path"));
                }
                Some(raw) => Some(raw.trim()),
                None => None,
            };
            state.gaia_restore(keys.as_deref(), backup_path)
        }
        "expire" => state.gaia_expire(),
        "status" => state.gaia_status(),
        _ => {
            let limit = invocation.bounded_int("limit", 1, 200)?.unwrap_or(20) as usize;
            state.gaia_trace(limit)
        }
    }
    .map_err(runtime)?;
    Ok(Outcome::Json(gaia_document(
        report, operation, &store, &state_dir,
    )))
}

// --- multi-agent surface (FASE 7 T3, ADR-011) --------------------------------------

fn parse_agent_flag(raw: &str, option: &str) -> Result<AgentId, CliError> {
    AgentId::new(raw)
        .map_err(|error| CliError::usage(format!("--{option} must be a valid agent id: {error}")))
}

fn parse_permission_flag(raw: &str) -> Result<SharePermission, CliError> {
    SharePermission::parse(raw.trim()).ok_or_else(|| {
        CliError::usage(format!(
            "--permission must be one of read, write, share, admin, got {raw:?}"
        ))
    })
}

fn multi_agent_state(
    invocation: &Invocation,
    command: &str,
    create: bool,
) -> Result<Arc<AppState>, CliError> {
    let choice = require_store(invocation, command)?;
    if create {
        app_state(&choice.path)
    } else {
        require_existing_store(&choice.path)
    }
}

fn share_value(row: &rhizoma_storage::ShareRow) -> Value {
    json!({
        "record_id": row.record_id,
        "grantee": row.grantee,
        "permission": row.permission,
        "granted_by": row.granted_by,
        "granted_at_ms": row.granted_at_ms,
    })
}

fn workspace_value(
    state: &AppState,
    row: &rhizoma_storage::WorkspaceRow,
) -> Result<Value, CliError> {
    let service = state.multi_agent();
    Ok(json!({
        "id": row.id,
        "created_at_ms": row.created_at_ms,
        "members": service.workspace_members(&row.id).map_err(runtime)?,
        "records": service.workspace_records(&row.id).map_err(runtime)?,
    }))
}

fn envelope_audit_value(row: &rhizoma_storage::EnvelopeAuditRow) -> Value {
    json!({
        "audit_id": row.audit_id,
        "sender": row.sender,
        "receiver": row.receiver,
        "action": row.action,
        "payload": serde_json::from_str::<Value>(&row.payload_json).unwrap_or(Value::Null),
        "provenance": serde_json::from_str::<Value>(&row.provenance_json).unwrap_or(Value::Null),
        "created_at_ms": row.created_at_ms,
    })
}

fn cmd_agents(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation
        .operation()
        .ok_or_else(|| CliError::usage("agents requires an operation: register | list"))?;
    match operation {
        "register" => {
            let raw = invocation.require_value("agent", "agents register")?;
            let agent = parse_agent_flag(&raw, "agent")?;
            let state = multi_agent_state(invocation, "agents register", true)?;
            let (row, created) = state
                .multi_agent()
                .register_agent(&agent)
                .map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "agents",
                "operation": "register",
                "store": state.store().path().display().to_string(),
                "created": created,
                "agent": { "id": row.id, "created_at_ms": row.created_at_ms },
            })))
        }
        "list" => {
            let state = multi_agent_state(invocation, "agents list", false)?;
            let agents: Vec<Value> = state
                .multi_agent()
                .list_agents()
                .map_err(runtime)?
                .iter()
                .map(|row| json!({ "id": row.id, "created_at_ms": row.created_at_ms }))
                .collect();
            Ok(Outcome::Json(json!({
                "command": "agents",
                "operation": "list",
                "store": state.store().path().display().to_string(),
                "count": agents.len(),
                "agents": agents,
            })))
        }
        other => Err(CliError::usage(format!(
            "unknown agents operation {other:?}: register | list"
        ))),
    }
}

fn cmd_workspaces(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation.operation().ok_or_else(|| {
        CliError::usage("workspaces requires an operation: create | add-member | assign | list")
    })?;
    match operation {
        "create" => {
            let workspace = invocation.require_value("workspace", "workspaces create")?;
            let state = multi_agent_state(invocation, "workspaces create", true)?;
            let (row, created) = state
                .multi_agent()
                .create_workspace(&workspace)
                .map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "workspaces",
                "operation": "create",
                "store": state.store().path().display().to_string(),
                "created": created,
                "workspace": workspace_value(&state, &row)?,
            })))
        }
        "add-member" => {
            let workspace = invocation.require_value("workspace", "workspaces add-member")?;
            let raw_agent = invocation.require_value("agent", "workspaces add-member")?;
            let agent = parse_agent_flag(&raw_agent, "agent")?;
            let state = multi_agent_state(invocation, "workspaces add-member", false)?;
            let service = state.multi_agent();
            let added = service.add_member(&workspace, &agent).map_err(runtime)?;
            let row = service
                .list_workspaces()
                .map_err(runtime)?
                .into_iter()
                .find(|row| row.id == workspace)
                .ok_or_else(|| runtime(format!("unknown workspace: {workspace}")))?;
            let members = service.workspace_members(&workspace).map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "workspaces",
                "operation": "add-member",
                "store": state.store().path().display().to_string(),
                "added": added,
                "workspace": workspace_value(&state, &row)?,
                "members": members,
            })))
        }
        "assign" => {
            let workspace = invocation.require_value("workspace", "workspaces assign")?;
            let record_id = invocation.require_value("record", "workspaces assign")?;
            let state = multi_agent_state(invocation, "workspaces assign", false)?;
            let service = state.multi_agent();
            let assigned = service
                .assign_to_workspace(&workspace, &record_id)
                .map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "workspaces",
                "operation": "assign",
                "store": state.store().path().display().to_string(),
                "assigned": assigned,
                "workspace": workspace,
                "record_id": record_id,
                "records": service.workspace_records(&workspace).map_err(runtime)?,
            })))
        }
        "list" => {
            let state = multi_agent_state(invocation, "workspaces list", false)?;
            let filter = invocation.value("workspace").map(str::to_string);
            let service = state.multi_agent();
            let mut rows = service.list_workspaces().map_err(runtime)?;
            if let Some(filter) = filter {
                rows.retain(|row| row.id == filter);
            }
            let workspaces = rows
                .iter()
                .map(|row| workspace_value(&state, row))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Outcome::Json(json!({
                "command": "workspaces",
                "operation": "list",
                "store": state.store().path().display().to_string(),
                "count": workspaces.len(),
                "workspaces": workspaces,
            })))
        }
        other => Err(CliError::usage(format!(
            "unknown workspaces operation {other:?}: create | add-member | assign | list"
        ))),
    }
}

fn cmd_shares(invocation: &Invocation) -> Result<Outcome, CliError> {
    let operation = invocation.operation().ok_or_else(|| {
        CliError::usage("shares requires an operation: grant | revoke | list | transfer | audit")
    })?;
    match operation {
        "grant" => {
            let by = parse_agent_flag(&invocation.require_value("by", "shares grant")?, "by")?;
            let record_id = invocation.require_value("record", "shares grant")?;
            let grantee = parse_agent_flag(
                &invocation.require_value("grantee", "shares grant")?,
                "grantee",
            )?;
            let permission =
                parse_permission_flag(&invocation.require_value("permission", "shares grant")?)?;
            let state = multi_agent_state(invocation, "shares grant", false)?;
            let report = state
                .multi_agent()
                .grant_share(&by, &record_id, &grantee, permission)
                .map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "shares",
                "operation": "grant",
                "store": state.store().path().display().to_string(),
                "granted": report.granted,
                "share": share_value(&report.share),
                "record": serde_json::to_value(&report.record).map_err(runtime)?,
            })))
        }
        "revoke" => {
            let by = parse_agent_flag(&invocation.require_value("by", "shares revoke")?, "by")?;
            let record_id = invocation.require_value("record", "shares revoke")?;
            let grantee = parse_agent_flag(
                &invocation.require_value("grantee", "shares revoke")?,
                "grantee",
            )?;
            let permission =
                parse_permission_flag(&invocation.require_value("permission", "shares revoke")?)?;
            let state = multi_agent_state(invocation, "shares revoke", false)?;
            let revoked = state
                .multi_agent()
                .revoke_share(&by, &record_id, &grantee, permission)
                .map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "shares",
                "operation": "revoke",
                "store": state.store().path().display().to_string(),
                "revoked": revoked,
            })))
        }
        "list" => {
            let state = multi_agent_state(invocation, "shares list", false)?;
            let filter = invocation.value("record").map(str::to_string);
            let shares: Vec<Value> = state
                .multi_agent()
                .list_shares(filter.as_deref())
                .map_err(runtime)?
                .iter()
                .map(share_value)
                .collect();
            Ok(Outcome::Json(json!({
                "command": "shares",
                "operation": "list",
                "store": state.store().path().display().to_string(),
                "count": shares.len(),
                "shares": shares,
            })))
        }
        "transfer" => {
            let by = parse_agent_flag(&invocation.require_value("by", "shares transfer")?, "by")?;
            let record_id = invocation.require_value("record", "shares transfer")?;
            let receiver =
                parse_agent_flag(&invocation.require_value("to", "shares transfer")?, "to")?;
            let workspace = invocation.value("workspace").map(str::to_string);
            let state = multi_agent_state(invocation, "shares transfer", false)?;
            let report = state
                .multi_agent()
                .transfer(&by, &record_id, &receiver, workspace.as_deref())
                .map_err(runtime)?;
            Ok(Outcome::Json(json!({
                "command": "shares",
                "operation": "transfer",
                "store": state.store().path().display().to_string(),
                "audit_inserted": report.audit_inserted,
                "share_inserted": report.share_inserted,
                "workspace_assigned": report.workspace_assigned,
                "envelope": serde_json::to_value(&report.envelope).map_err(runtime)?,
                "record": serde_json::to_value(&report.record).map_err(runtime)?,
            })))
        }
        "audit" => {
            let state = multi_agent_state(invocation, "shares audit", false)?;
            let envelopes: Vec<Value> = state
                .multi_agent()
                .audit_log()
                .map_err(runtime)?
                .iter()
                .map(envelope_audit_value)
                .collect();
            Ok(Outcome::Json(json!({
                "command": "shares",
                "operation": "audit",
                "store": state.store().path().display().to_string(),
                "count": envelopes.len(),
                "envelopes": envelopes,
            })))
        }
        other => Err(CliError::usage(format!(
            "unknown shares operation {other:?}: grant | revoke | list | transfer | audit"
        ))),
    }
}
