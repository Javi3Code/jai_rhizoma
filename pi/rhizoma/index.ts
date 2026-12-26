/**
 * rhizoma — Rust-era Pi / Gentle Shell extension.
 *
 * Registers the Rust `rhizoma-mcp` binary as the MCP server `rhizoma`, so the
 * host sees `mcp__rhizoma__*` for the six frozen tools (`smart_search`,
 * `find_related`, `build_context`, `prospective_due`, `transactive_who_knows`,
 * `schema_derive`). There is no Python dependency, no Python shim and no
 * settings bridge: the Rust binary speaks JSON-RPC over stdio and reads the
 * same Rhizoma settings chain (`RHIZOMA_*` > legacy env > workspace
 * `.rhizoma.json` > global settings file).
 *
 * The settings file is user state: `~/.pi/agent/rhizoma.json` when present,
 * else the legacy files in the same chain, else the bundled
 * `settings.example.json`. Credentials never belong in it — a
 * credential-shaped key or URL userinfo stops the extension from loading.
 */

import { accessSync, constants, existsSync, readFileSync, statSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HOME = process.env.HOME || os.homedir();
const AGENT_DIR = path.join(HOME, ".pi", "agent");
const USER_SETTINGS = path.join(AGENT_DIR, "rhizoma.json");
const LEGACY_JAI_CONTEXT_SETTINGS = path.join(AGENT_DIR, "jai-context-retrieval.json");
const LEGACY_SMART_RETRIEVAL_SETTINGS = path.join(AGENT_DIR, "smart-retrieval.json");
const BUNDLED_SETTINGS = path.join(HERE, "settings.example.json");
const DEFAULT_LOCAL_STORE = "~/.local/share/rhizoma2/store.sqlite3";
const EXPOSURES = ["direct", "codemode", "deferred", "hidden"] as const;

type Exposure = (typeof EXPOSURES)[number];

// The settings file also carries `ledgerEnabled` / `ledgerPath`, which this
// extension deliberately does not read or forward: the `rhiz` CLI and
// rhizoma-server usage ledger consume those keys directly from the settings
// document (rhizoma-server `UsageLedgerSettings::from_document`, env heads
// `RHIZOMA_LEDGER_ENABLED` / `RHIZOMA_LEDGER_PATH`), while the `rhizoma-mcp`
// child resolver (rhizoma-domain `config.rs`) has no ledger keys. The
// observability boundary is architectural, not a settings key: the child
// builds `ObservabilityConfig::default()` (local_only=true, export_enabled=false).

type Settings = {
  enabled: boolean;
  mcpBinary: string;
  mcpArgs: string[];
  exposure: Exposure;
  timeout: number | null;
  cwd: string | null;
  repoRoot: string | null;
  localStorePath: string | null;
  localOnly: boolean;
  embedBaseUrl: string | null;
  embedModel: string | null;
  rerankBaseUrl: string | null;
  rerankModel: string | null;
  keywordIndex: boolean | null;
  engramBound: boolean | null;
  outputGuardrail: boolean | null;
  modelPlacement: string | null;
  rhizomaMode: string | null;
  ann: boolean | null;
};

function expandTilde(value: string): string {
  if (value === "~") return HOME;
  if (value.startsWith("~/")) return path.join(HOME, value.slice(2));
  return value;
}

function settingsPath(): string {
  if (process.env.RHIZOMA_SETTINGS) return expandTilde(process.env.RHIZOMA_SETTINGS.trim());
  if (process.env.SMART_RETRIEVAL_SETTINGS) {
    return expandTilde(process.env.SMART_RETRIEVAL_SETTINGS.trim());
  }
  if (existsSync(USER_SETTINGS)) return USER_SETTINGS;
  if (existsSync(LEGACY_JAI_CONTEXT_SETTINGS)) return LEGACY_JAI_CONTEXT_SETTINGS;
  if (existsSync(LEGACY_SMART_RETRIEVAL_SETTINGS)) return LEGACY_SMART_RETRIEVAL_SETTINGS;
  return BUNDLED_SETTINGS;
}

/**
 * A credential-shaped *name* is refused wherever it appears in the file.
 *
 * Matching is case-insensitive: `apikey` is a substring test (it also catches
 * `openaiApiKey`, `X-Api-Key`, ...), while the credential words are matched as
 * whole words after camel/snake splitting. Whole-word matching keeps the guard
 * conservative without false positives on legitimate schema names such as
 * `keywordIndex` (word `keyword` != `key`). `private_key` / `privateKey` are
 * caught by the `key` word.
 */
function credentialShapedKey(key: string): boolean {
  const squashed = key.toLowerCase().replace(/[^a-z0-9]/g, "");
  if (squashed.includes("apikey")) return true;
  const words = key
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
  return words.some(
    (word) =>
      word === "token" ||
      word === "secret" ||
      word === "password" ||
      word === "passwd" ||
      word === "credential" ||
      word === "auth" ||
      word === "bearer" ||
      word === "key",
  );
}

function walkKeys(value: unknown, file: string, prefix: string): void {
  if (Array.isArray(value)) {
    value.forEach((item, index) => walkKeys(item, file, `${prefix}[${index}]`));
    return;
  }
  if (value === null || typeof value !== "object") return;
  for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
    if (credentialShapedKey(key)) {
      throw new Error(
        `rhizoma: settings must not contain a credential-shaped key (${prefix}${prefix ? "." : ""}${key}) in ${file}; credentials stay in the environment.`,
      );
    }
    walkKeys(child, file, `${prefix}${prefix ? "." : ""}${key}`);
  }
}

function validateUrl(name: string, value: string): void {
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new Error(`rhizoma: ${name} must be an http(s) URL with a host, got ${JSON.stringify(value)}`);
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(`rhizoma: ${name} must use http or https, got ${JSON.stringify(value)}`);
  }
  if (!url.hostname) {
    throw new Error(`rhizoma: ${name} must carry a host, got ${JSON.stringify(value)}`);
  }
  if (url.username || url.password) {
    throw new Error(`rhizoma: ${name} must not carry user info (credentials stay out of settings files).`);
  }
}

function asString(raw: Record<string, unknown>, key: string, file: string): string | null {
  const value = raw[key];
  if (value === undefined || value === null) return null;
  if (typeof value !== "string") {
    throw new Error(`rhizoma: ${key} must be a string or null in ${file}`);
  }
  const trimmed = value.trim();
  return trimmed === "" ? null : trimmed;
}

function asBoolean(raw: Record<string, unknown>, key: string, file: string): boolean | null {
  const value = raw[key];
  if (value === undefined || value === null) return null;
  if (typeof value !== "boolean") {
    throw new Error(`rhizoma: ${key} must be a boolean or null in ${file}`);
  }
  return value;
}

function loadSettings(file: string): Settings {
  if (!existsSync(file)) {
    throw new Error(`rhizoma: settings file not found: ${file}`);
  }
  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(file, "utf8"));
  } catch (error) {
    throw new Error(`rhizoma: invalid settings JSON in ${file}: ${(error as Error).message}`);
  }
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error(`rhizoma: settings must be a JSON object in ${file}`);
  }
  const data = raw as Record<string, unknown>;
  walkKeys(data, file, "");

  const enabled = asBoolean(data, "enabled", file) ?? true;
  const mcpBinary = asString(data, "mcpBinary", file) ?? "rhizoma-mcp";
  let mcpArgs: string[] = [];
  if (data.mcpArgs !== undefined && data.mcpArgs !== null) {
    if (!Array.isArray(data.mcpArgs) || !data.mcpArgs.every((item) => typeof item === "string")) {
      throw new Error(`rhizoma: mcpArgs must be an array of strings in ${file}`);
    }
    mcpArgs = data.mcpArgs as string[];
  }
  const exposureRaw = asString(data, "exposure", file) ?? "direct";
  if (!(EXPOSURES as readonly string[]).includes(exposureRaw)) {
    throw new Error(`rhizoma: exposure must be one of ${EXPOSURES.join(", ")} in ${file}`);
  }
  let timeout: number | null = null;
  if (data.timeout !== undefined && data.timeout !== null) {
    if (typeof data.timeout !== "number" || !Number.isFinite(data.timeout) || data.timeout <= 0) {
      throw new Error(`rhizoma: timeout must be a positive number of seconds in ${file}`);
    }
    timeout = data.timeout;
  }
  const cwd = asString(data, "cwd", file);
  const repoRoot = asString(data, "repoRoot", file);
  const localStorePath =
    data.localStorePath === undefined ? DEFAULT_LOCAL_STORE : asString(data, "localStorePath", file);
  const localOnly = asBoolean(data, "localOnly", file) ?? true;
  const embedBaseUrl = asString(data, "embedBaseUrl", file);
  const rerankBaseUrl = asString(data, "rerankBaseUrl", file);
  if (embedBaseUrl !== null) validateUrl("embedBaseUrl", embedBaseUrl);
  if (rerankBaseUrl !== null) validateUrl("rerankBaseUrl", rerankBaseUrl);

  return {
    enabled,
    mcpBinary,
    mcpArgs,
    exposure: exposureRaw as Exposure,
    timeout,
    cwd,
    repoRoot,
    localStorePath,
    localOnly,
    embedBaseUrl,
    embedModel: asString(data, "embedModel", file),
    rerankBaseUrl,
    rerankModel: asString(data, "rerankModel", file),
    keywordIndex: asBoolean(data, "keywordIndex", file),
    engramBound: asBoolean(data, "engramBound", file),
    outputGuardrail: asBoolean(data, "outputGuardrail", file),
    modelPlacement: asString(data, "modelPlacement", file),
    rhizomaMode: asString(data, "rhizomaMode", file),
    ann: asBoolean(data, "ann", file),
  };
}

function isExecutableFile(candidate: string): boolean {
  try {
    if (!statSync(candidate).isFile()) return false;
    accessSync(candidate, constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

/**
 * Resolve the `rhizoma-mcp` binary, or `null` when none is found.
 *
 * A missing binary never fails the extension load: `register()` degrades to
 * a one-line log and registers nothing (P9). The `repoRoot` fallback checks
 * `target/release` first, then `target/debug`.
 */
function resolveMcpBinary(settings: Settings): string | null {
  const configured = (process.env.RHIZOMA_MCP_BINARY || settings.mcpBinary).trim();
  if (configured.includes("/") || configured.startsWith("~")) {
    const candidate = expandTilde(configured);
    if (isExecutableFile(candidate)) return candidate;
    return null;
  }
  const pathDirs = (process.env.PATH ?? "").split(path.delimiter).filter(Boolean);
  const candidates = [
    ...pathDirs.map((dir) => path.join(dir, configured)),
    path.join(HOME, ".local", "bin", configured),
  ];
  const repoRoot = settings.repoRoot || process.env.RHIZOMA_REPO_ROOT;
  if (repoRoot && repoRoot.trim() !== "") {
    const root = expandTilde(repoRoot.trim());
    candidates.push(path.join(root, "target", "release", configured));
    candidates.push(path.join(root, "target", "debug", configured));
  }
  for (const candidate of candidates) {
    if (isExecutableFile(candidate)) return candidate;
  }
  return null;
}

/**
 * Allowlist for the environment handed to the `rhizoma-mcp` child.
 *
 * The child must never inherit the host's ambient secrets, so only the
 * Rhizoma env family and minimal system basics are forwarded:
 *
 * - `RHIZOMA_*` / legacy `JAI_CTX_*` / legacy `NAN_*` — the resolver's env
 *   head (rhizoma-domain `config.rs`: settings override, local-only, store
 *   path, embed/rerank URL+model chains, mode, keyword/engram/ann/guardrail
 *   knobs, model placement, gaia chain, `RHIZOMA_ENABLE_<TOOL>`,
 *   `RHIZOMA_WIKI_DIR`; `rhizoma-mcp` main.rs: `RHIZOMA_WORKSPACE`).
 * - `SMART_RETRIEVAL_SETTINGS` — legacy settings-path override the Rust
 *   resolver reads (`config.rs` `SETTINGS_OVERRIDE_LEGACY_ENV`).
 * - `HOME` (+ `USERPROFILE` on Windows) — default store path, tilde
 *   expansion (`config.rs` `DiskFs::home_dir`, `wiki_form.rs`, gaia layout).
 * - `PATH` — standard subprocess basic (binary resolution happens host-side,
 *   but the child keeps a sane lookup path).
 * - `LANG` / `LC_*` — locale basics.
 * - `TMPDIR` — temp-dir basic (`std::env::temp_dir` on Unix).
 *
 * No TLS/CA vars are needed: the workspace ships no HTTP client in the MCP
 * binary (`ureq` is optional and only in gpui-memory-view), so there is no
 * certificate or proxy surface to forward.
 */
const CHILD_ENV_EXACT_KEYS = new Set([
  "SMART_RETRIEVAL_SETTINGS",
  "PATH",
  "HOME",
  "USERPROFILE",
  "LANG",
  "TMPDIR",
]);
const CHILD_ENV_PREFIXES = ["RHIZOMA_", "JAI_CTX_", "NAN_", "LC_"];

function isChildEnvKey(key: string): boolean {
  if (CHILD_ENV_EXACT_KEYS.has(key)) return true;
  return CHILD_ENV_PREFIXES.some((prefix) => key.startsWith(prefix));
}

function buildChildEnv(settings: Settings, file: string): Record<string, string> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (typeof value === "string" && isChildEnvKey(key)) env[key] = value;
  }
  // Respect explicit environment overrides (the resolver's env head wins),
  // while making the bundled preset effective when no user file exists.
  const setDefault = (key: string, value: string | null): void => {
    if (value === null || value === "") return;
    if (env[key] !== undefined && env[key] !== "") return;
    env[key] = value;
  };
  setDefault("RHIZOMA_SETTINGS", file);
  if (settings.localStorePath) {
    setDefault("RHIZOMA_LOCAL_STORE_PATH", expandTilde(settings.localStorePath));
  }
  if (settings.localOnly) setDefault("RHIZOMA_LOCAL_ONLY", "1");
  setDefault("RHIZOMA_EMBED_BASE_URL", settings.embedBaseUrl);
  setDefault("RHIZOMA_EMBED_MODEL", settings.embedModel);
  setDefault("RHIZOMA_RERANK_BASE_URL", settings.rerankBaseUrl);
  setDefault("RHIZOMA_RERANK_MODEL", settings.rerankModel);
  // Boolean knobs are two-way (P6): when the settings key is present (true
  // or false) the emitted env value wins over any inherited `RHIZOMA_*`
  // value; when absent, inheritance is untouched. The Rust resolver
  // (rhizoma-domain `config.rs` `env_bool`) keeps the literal-`1` rule: only
  // the exact string `"1"` turns a knob on, a blank value is absence, and
  // every other non-empty value is a loud `InvalidLiteral` refusal — there
  // is no env literal that means "off". So `false` emits a blank: the child
  // reads it as absence and falls through to the settings layer, where the
  // same file (passed via `RHIZOMA_SETTINGS`) carries the user's `false`
  // and decides. Limitation: the workspace `.rhizoma.json` layer still
  // outranks the global settings file in the resolver chain, so a workspace
  // `true` would win over a global `false`; the env cannot express "off" to
  // override that.
  const setBool = (key: string, value: boolean | null): void => {
    if (value === null) return;
    env[key] = value ? "1" : "";
  };
  setBool("RHIZOMA_KEYWORD_INDEX", settings.keywordIndex);
  setBool("RHIZOMA_ENGRAM_BOUND", settings.engramBound);
  setBool("RHIZOMA_OUTPUT_GUARDRAIL", settings.outputGuardrail);
  setBool("RHIZOMA_ANN", settings.ann);
  setDefault("RHIZOMA_MODEL_PLACEMENT", settings.modelPlacement);
  setDefault("RHIZOMA_MODE", settings.rhizomaMode);
  const workspace = settings.cwd ?? process.env.RHIZOMA_WORKSPACE ?? null;
  if (workspace) setDefault("RHIZOMA_WORKSPACE", expandTilde(workspace));
  return env;
}

export default function register(pi: {
  registerMcpServer: (name: string, config: Record<string, unknown>) => void;
}): void {
  const file = settingsPath();
  const settings = loadSettings(file);

  if (!settings.enabled) {
    console.info(`rhizoma: disabled by ${file} (enabled=false); no MCP server registered.`);
    return;
  }

  const command = resolveMcpBinary(settings);
  if (command === null) {
    // Degrade instead of failing the extension load (P9): register nothing
    // and point at the repo's install route.
    const configured = (process.env.RHIZOMA_MCP_BINARY || settings.mcpBinary).trim();
    console.info(
      `rhizoma: MCP binary "${configured}" not found (PATH, ~/.local/bin, repoRoot target/release|target/debug); ` +
        `build it with 'cargo build --release --offline' and place it on PATH (for example ~/.local/bin/rhizoma-mcp), ` +
        `point "mcpBinary" (or RHIZOMA_MCP_BINARY) at it, or run ./install.sh --extensions. No MCP server registered.`,
    );
    return;
  }
  const env = buildChildEnv(settings, file);
  const config: Record<string, unknown> = {
    command,
    args: settings.mcpArgs,
    env,
    exposure: settings.exposure,
    description:
      "Rhizoma local-first memory and retrieval over the canonical SQLite store: semantic search, related-memory discovery, token-budgeted context and the frozen memory-OS tools.",
  };
  if (settings.timeout !== null) config.timeout = settings.timeout;
  const cwd = settings.cwd ?? process.env.RHIZOMA_WORKSPACE ?? null;
  if (cwd) config.cwd = expandTilde(cwd);

  pi.registerMcpServer("rhizoma", config);
  console.info(
    `rhizoma: registered MCP server 'rhizoma' (tools mcp__rhizoma__*) -> ${command} ` +
      `(settings=${file}, store=${settings.localStorePath ?? "(server default)"}, localOnly=${settings.localOnly}).`,
  );
  if (settings.localOnly) {
    console.info(
      "rhizoma: local-only observability — Rust rhizoma-observability keeps export_enabled=false " +
        "(redacted local metrics/traces/doctor only; no external telemetry export).",
    );
  }
}
