/**
 * rhizoma — Pi extension.
 *
 * Exposes `smart_search`, `find_related` and `build_context` to Pi / Gentle
 * Shell, configured by a single settings file. Composition, not duplication:
 * retrieval, fusion, providers and tiering all live in `src/`, and this file
 * only decides how the capability is reached.
 *
 * Three activation questions this answers explicitly:
 *   - `enabled`   master switch. When false, nothing is registered at all.
 *   - `transport` which route is used: native tools, or the MCP server. Never
 *                 both, because registering both exposes the same capability
 *                 twice (`smart_search` and `mcp__rhizoma__smart_search`)
 *                 and invites the model to call whichever it notices first.
 *   - `enableSmartSearch` / `enableFindRelated` which tools are loaded at all.
 *                 Both default to on; `false` removes that one tool from the
 *                 native registration, and the MCP server applies the same two
 *                 switches to its own `tools/list`.
 *
 * `build_context` (T15 / audit S6) has no switch and is always loaded, on both
 * transports: the two tool switches above cannot hide it.
 */

import { execSync, spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Type } from "typebox";

/** Resolve NaN API key via the local helper script (no external tool exposure in this file). */
function resolveNanKey(env: Record<string, string>): string | null {
  if ("NAN_API_KEY" in env) return env["NAN_API_KEY"];

  // Repo layout: pi/rhizoma/../../scripts; installed layout: <ext>/scripts.
  const scriptPath = [
    path.join(HERE, "..", "..", "scripts", "nan_api_key.sh"),
    path.join(HERE, "scripts", "nan_api_key.sh"),
  ].find((p) => existsSync(p));
  if (!scriptPath) return null;

  try {
    const output = execSync(`"${scriptPath}"`, { encoding: "utf8" }).trim();
    return output || null;
  } catch {
    return null;
  }
}

/** Extend the spawn env so every Python subprocess sees NAN_API_KEY. */
function extendEnv(env: Record<string, string>): void {
  const key = resolveNanKey(env);
  if (key) env["NAN_API_KEY"] = key;
}

/** Directory of this extension, so nothing depends on the caller's cwd. */
const HERE = path.dirname(fileURLToPath(import.meta.url));
const AGENT_DIR = path.join(process.env.HOME ?? "~", ".pi", "agent");
const USER_SETTINGS = path.join(AGENT_DIR, "rhizoma.json");
/** Legacy settings file from the jai-context-retrieval rename. settingsPath()
 *  reads this only when the new `rhizoma.json` is absent, so an install that
 *  never migrated keeps working (S4). */
const LEGACY_JAI_CONTEXT_SETTINGS = path.join(AGENT_DIR, "jai-context-retrieval.json");
/** Legacy settings file from the pre-rename smart-retrieval era. Read only
 *  when both newer files are absent, for the same reason. */
const LEGACY_SMART_RETRIEVAL_SETTINGS = path.join(AGENT_DIR, "smart-retrieval.json");
const BUNDLED_SETTINGS = path.join(HERE, "settings.example.json");

type Settings = {
  enabled: boolean;
  transport: "native" | "mcp";
  reviewMode: boolean | null;
  /** Absolute path to this repository. Required when the extension is copied
   *  rather than symlinked, because a copy has no relative route back. */
  repoRoot: string | null;
  /** Per-tool switches (T2). `false` is the only value that removes a tool;
   *  absent or `null` loads it, so an install that never mentions them
   *  registers exactly the two tools it registered before. The same two keys
   *  reach the MCP server through the bridge (RHIZOMA_ENABLE_*), so either
   *  transport publishes the same list. */
  enableSmartSearch: boolean | null;
  enableFindRelated: boolean | null;
  /** Capability switches the resolver declares (`src/capabilities.py`) and the
   *  settings bridge maps (audit-2026-12 S3). `modelPlacement` turns on the
   *  optional model-backed placement planner (`RHIZOMA_MODEL_PLACEMENT`);
   *  `outputGuardrail` turns on the MCP output guardrail
   *  (`RHIZOMA_OUTPUT_GUARDRAIL`). Both default to off; `null` or absent
   *  emits nothing. The extension reads neither key itself — it validates the
   *  file through the bridge, which is the single mapping. */
  modelPlacement?: boolean | null;
  outputGuardrail?: boolean | null;
  /** Standalone LocalStore path (audit-2026-12 S4). The bridge maps this key to
   *  `RHIZOMA_LOCAL_STORE_PATH`; when set, the MCP candidate path reads this
   *  `LocalStore` instead of Engram, so Rhizoma runs with no Engram, no API key
   *  and no network. The extension reads neither this key nor the variable
   *  itself — it validates the file through the bridge, which is the single
   *  mapping. `null` or absent emits nothing, keeping the Engram default. */
  localStorePath?: string | null;
  /** Gaia, the opt-in symbolic memory caretaker (``odd/tasks/gaia.md`` G2).
   *  The bridge maps the family to `RHIZOMA_GAIA_*`; the CLI (`rhiz gaia ...`)
   *  reads it. `gaiaEnabled` is the approval `rhiz gaia provision` writes;
   *  the rest configure the caretaker's store, state dir, budgets and the
   *  optional agent of the turn (the agent's credential never ships here — it
   *  stays in the environment as `RHIZOMA_GAIA_AGENT_API_KEY`, legacy
   *  `NAN_API_KEY`). The extension reads none of these keys itself — it
   *  validates the file through the bridge, which is the single mapping.
   *  `null` or absent emits nothing: the caretaker ships off and
   *  unprovisioned. */
  gaiaEnabled?: boolean | null;
  gaiaStorePath?: string | null;
  gaiaStateDir?: string | null;
  gaiaBatchSize?: number | null;
  gaiaMaxStateBytes?: number | null;
  gaiaAgentModel?: string | null;
  gaiaAgentBaseUrl?: string | null;
  /** The retrieval mode: `read` (default) delegates and writes nothing; `full`
   *  lets the module own its sidecars. The bridge maps this key, and the
   *  legacy `jaiContextMode` below, to `RHIZOMA_MODE`. */
  rhizomaMode: string | null;
  /** Legacy spelling of `rhizomaMode` (S4): an existing settings file keeps
   *  working, and loadSettings() reads it into `rhizomaMode` when the new key
   *  is absent or null. */
  jaiContextMode?: string | null;
  [key: string]: unknown;
};

function resolveRepoRoot(settings: Settings): string {
  if (settings.repoRoot) {
    return settings.repoRoot.startsWith("~")
      ? path.join(process.env.HOME ?? "~", settings.repoRoot.slice(1))
      : settings.repoRoot;
  }
  const guess = path.resolve(HERE, "..", "..");
  if (!existsSync(path.join(guess, "tools", "settings", "settings_bridge.py"))) {
    throw new Error(
      "rhizoma: cannot find the repository. Set \"repoRoot\" in the settings file to its absolute path.",
    );
  }
  return guess;
}

function settingsPath(): string {
  if (process.env.RHIZOMA_SETTINGS) return process.env.RHIZOMA_SETTINGS;
  // Legacy env override (S4): the pre-rename spelling keeps working, behind
  // the new one.
  if (process.env.SMART_RETRIEVAL_SETTINGS) return process.env.SMART_RETRIEVAL_SETTINGS;
  if (existsSync(USER_SETTINGS)) return USER_SETTINGS;
  // Legacy fallbacks: read only when the new settings file is absent, so an
  // install that never migrated keeps working. Each is a single live guard.
  if (existsSync(LEGACY_JAI_CONTEXT_SETTINGS)) return LEGACY_JAI_CONTEXT_SETTINGS;
  if (existsSync(LEGACY_SMART_RETRIEVAL_SETTINGS)) return LEGACY_SMART_RETRIEVAL_SETTINGS;
  return BUNDLED_SETTINGS;
}

/**
 * Validate and translate settings by asking the Python bridge, so the schema
 * check has exactly one implementation. A bad value must stop the extension
 * from loading rather than silently run on defaults.
 */
function loadSettings(file: string): { settings: Settings; env: Record<string, string> } {
  const raw = JSON.parse(readFileSync(file, "utf8")) as Settings;
  if ("apiKey" in raw || "NAN_API_KEY" in raw) {
    throw new Error(
      "rhizoma: settings must not contain an API key. Set NAN_API_KEY in the environment.",
    );
  }
  const settings: Settings = {
    enabled: true,
    transport: "native",
    reviewMode: null,
    repoRoot: null,
    rhizomaMode: null,
    enableSmartSearch: null,
    enableFindRelated: null,
    ...raw,
  };
  // Legacy fallback (S4): an existing settings file carries the pre-rename
  // `jaiContextMode`; the new head key is `rhizomaMode`. When the new key is
  // absent or null, the legacy value is read into it so one code path sees a
  // single key. The bridge maps either key to `RHIZOMA_MODE`, so an existing
  // file keeps working whether or not it was migrated.
  if (settings.rhizomaMode == null && settings.jaiContextMode != null) {
    settings.rhizomaMode = settings.jaiContextMode;
  }
  if (!["native", "mcp"].includes(settings.transport)) {
    throw new Error(
      `rhizoma: transport must be "native" or "mcp", got ${JSON.stringify(settings.transport)}`,
    );
  }

  const bridge = path.join(resolveRepoRoot(settings), "tools", "settings", "settings_bridge.py");
  const validation = spawnSync("python3", [bridge, file], { encoding: "utf8" });
  if (validation.status !== 0) {
    throw new Error(`rhizoma: invalid settings — ${(validation.stderr || "").trim()}`);
  }
  const env: Record<string, string> = {};
  for (const line of validation.stdout.split("\n")) {
    const eq = line.indexOf("=");
    if (eq > 0) env[line.slice(0, eq)] = line.slice(eq + 1);
  }
  return { settings, env };
}

/** Whether a per-tool switch loads its tool: absent or `null` means yes.
 *  Only an explicit `false` removes a tool, which is what keeps an install that
 *  never mentions the switches byte-identical to one from before they existed. */
function toolEnabled(setting: boolean | null | undefined): boolean {
  return setting !== false;
}

function callBridge(bridge: string, file: string, tool: string, args: unknown): string {
  const childEnv: Record<string, string> = { ...process.env };
  extendEnv(childEnv);
  const run = spawnSync(
    "python3",
    [bridge, file, "--call", tool, "--args", JSON.stringify(args)],
    { encoding: "utf8", env: childEnv },
  );
  if (run.status !== 0) {
    throw new Error(`${tool} failed: ${(run.stderr || "").trim() || `exit ${run.status}`}`);
  }
  return run.stdout.trim();
}

const smartSearchParams = Type.Object({
  query: Type.String({ description: "Natural-language query" }),
  keyword_results: Type.Optional(
    Type.Array(Type.Record(Type.String(), Type.Any()), {
      description: "Candidates from mem_search; omit to let EngramSource read ~/.engram/engram.db",
    }),
  ),
  top_k: Type.Optional(Type.Integer({ description: "How many results to return" })),
  scope: Type.Optional(Type.Record(Type.String(), Type.Any())),
});

const findRelatedParams = Type.Object({
  obs_id: Type.Integer({ description: "Observation to find neighbours for" }),
  content: Type.Optional(Type.String({ description: "Its content, if you already fetched it" })),
  corpus: Type.Optional(Type.Array(Type.Record(Type.String(), Type.Any()))),
  top_k: Type.Optional(Type.Integer()),
  scope: Type.Optional(Type.Record(Type.String(), Type.Any())),
});

const SMART_SEARCH_DESCRIPTION =
  "Re-rank memory results by meaning (embeddings, rerank, calibrated fusion). Use it after mem_search on a broad or ambiguous topic, or when mem_search returned too many plausible hits and you need the best few. Its first stage is keyword LIKE over terms of 3+ chars, max 8 terms, no stemming or synonyms: pass 3-8 distinctive terms, not a sentence. Omit keyword_results to let it read Engram's candidate pool read-only, unless that is disabled in settings.";

const SMART_SEARCH_PROMPT_SNIPPET = "smart_search: re-rank memories by meaning when keyword search is too broad";

const FIND_RELATED_DESCRIPTION =
  "Find memories semantically related to one observation. With a semantic provider available, give it obs_id and it resolves the observation and its candidate pool from Engram itself; pass content or corpus to supply your own instead. It returns an empty list when it has nothing to compare against — no semantic provider, an unknown observation, no candidates, or a failed Engram read or provider call — so an empty result is not proof that nothing related exists.";

const FIND_RELATED_PROMPT_SNIPPET = "find_related: semantic neighbours of one memory after reading it, or before saving a topic";

const BUILD_CONTEXT_DESCRIPTION =
  "Assemble the definitive token-budgeted context for one prompt from ranked memories. It runs the same retrieval as smart_search — embeddings, rerank, calibrated fusion, optional scope filter — and packs the results into a strict max_tokens budget, ordered by relevance, trust and recency, deduplicated by id and content. It returns the bundle text, the included items, the dropped ones and the token counts. Use it when a prompt needs one packed context instead of a ranked list.";

const BUILD_CONTEXT_PROMPT_SNIPPET = "build_context: assemble the token-budgeted context for one prompt from ranked memories, under a strict max_tokens budget";

const buildContextParams = Type.Object({
  query: Type.String({ description: "Natural-language query" }),
  max_tokens: Type.Integer({ description: "Strict token budget for the assembled context" }),
  top_k: Type.Optional(Type.Integer({ description: "How many results to retrieve" })),
  scope: Type.Optional(Type.Record(Type.String(), Type.Any())),
});

export default function register(pi: any): void {
  const file = settingsPath();
  const { settings, env } = loadSettings(file);
  const repoRoot = resolveRepoRoot(settings);
  const bridge = path.join(repoRoot, "tools", "settings", "settings_bridge.py");
  const mcpServer = path.join(repoRoot, "tools", "mcp", "rhizoma_mcp.py");

  if (settings.reviewMode !== null) {
    // The native review switch is owned by gentle-ai and toggled from the app's
    // Review chip. A plugin cannot honestly flip it, so say so instead of
    // pretending, and never let this setting break retrieval.
    console.warn(
      "rhizoma: reviewMode is ignored — the native review switch is human-owned " +
        "(Gentle Shell: the Review chip beside the permissions chip).",
    );
  }

  if (!settings.enabled) {
    console.info(`rhizoma: disabled by ${file} (enabled=false); no tools registered.`);
    return;
  }

  // Standalone uniformity (audit-v020 S4): say so when the settings file
  // configures a LocalStore, instead of letting the Engram-flavoured tool
  // descriptions imply a store that is not being read. The candidate path
  // (MCP and bridge alike) reads the configured LocalStore instead of Engram.
  if (settings.localStorePath) {
    console.info(
      `rhizoma: standalone mode — candidates read from the configured LocalStore ` +
        `(${settings.localStorePath}), not Engram; keyword fallback ranks with no ` +
        `API key, and find_related needs a semantic ranker — without one it returns ` +
        `an empty result carrying its documented empty reason (an explainable ` +
        `empty, not a degradation).`,
    );
  }

  if (settings.transport === "mcp") {
    pi.registerMcpServer("rhizoma", {
      command: "python3",
      args: [mcpServer],
      env,
      exposure: "direct",
      description: "Semantic search, related-memory discovery and token-budgeted context assembly over Engram memory.",
    });
    console.info("rhizoma: registered as an MCP server (transport=mcp).");
    return;
  }

  // Each tool is its own loadable unit (T2): a switch that is off removes the tool
  // from what Pi sees, instead of leaving a tool the model must be told not to
  // call. Declaration order is the order they are registered.
  const tools = [
    {
      name: "smart_search",
      enabled: toolEnabled(settings.enableSmartSearch),
      register: () =>
        pi.registerTool({
          name: "smart_search",
          label: "Smart Search",
          description: SMART_SEARCH_DESCRIPTION,
          parameters: smartSearchParams,
          promptSnippet: SMART_SEARCH_PROMPT_SNIPPET,
          execute: async (_id: string, params: Record<string, unknown>) => ({
            content: [{ type: "text", text: callBridge(bridge, file, "smart_search", params) }],
            details: {},
          }),
        }),
    },
    {
      name: "find_related",
      enabled: toolEnabled(settings.enableFindRelated),
      register: () =>
        pi.registerTool({
          name: "find_related",
          label: "Find Related Memories",
          description: FIND_RELATED_DESCRIPTION,
          parameters: findRelatedParams,
          promptSnippet: FIND_RELATED_PROMPT_SNIPPET,
          execute: async (_id: string, params: Record<string, unknown>) => ({
            content: [{ type: "text", text: callBridge(bridge, file, "find_related", params) }],
            details: {},
          }),
        }),
    },
    {
      // T15 / audit S6: no switch, always loaded — the two tool switches above
      // cannot hide it. The bridge runs the same instrumented path as MCP.
      name: "build_context",
      enabled: true,
      register: () =>
        pi.registerTool({
          name: "build_context",
          label: "Build Context",
          description: BUILD_CONTEXT_DESCRIPTION,
          parameters: buildContextParams,
          promptSnippet: BUILD_CONTEXT_PROMPT_SNIPPET,
          execute: async (_id: string, params: Record<string, unknown>) => ({
            content: [{ type: "text", text: callBridge(bridge, file, "build_context", params) }],
            details: {},
          }),
        }),
    },
  ];

  const loaded = tools.filter((tool) => tool.enabled);
  for (const tool of loaded) tool.register();

  console.info(
    `rhizoma: registered ${loaded.map((tool) => tool.name).join(", ")} ` +
      `(transport=native, settings=${file}).`,
  );
}