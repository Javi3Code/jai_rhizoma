//! `rhiz` argument parsing: std-only, table-driven and deterministic.
//!
//! The parser is the single place the audited CLI surface is declared: the
//! fourteen verbs, their options, their subcommands and the help text. It
//! reads `argv` as data and returns one typed [`Invocation`] (or the help
//! text); every refusal is a [`CliError::Usage`] carrying the documented exit
//! code 2. No option is ever silently ignored: an unknown option, an unknown
//! subcommand, a repeated single-value option or a positional arity violation
//! is a usage error naming the offending token.

use std::collections::{BTreeMap, BTreeSet};

/// The documented exit codes (audited `EXIT_OK`/`EXIT_ERROR`/`EXIT_USAGE`).
pub const EXIT_OK: i32 = 0;
/// A runtime or validation error: `rhiz: ...` on stderr, empty stdout.
pub const EXIT_ERROR: i32 = 1;
/// A usage error (rejected option, combination or arity): exit 2.
pub const EXIT_USAGE: i32 = 2;

/// A refused invocation: usage (exit 2) or runtime/validation (exit 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    /// A rejected option combination, arity or option value: exit 2.
    Usage(String),
    /// A runtime or validation refusal: exit 1.
    Runtime(String),
}

impl CliError {
    /// A usage refusal.
    pub fn usage(message: impl Into<String>) -> Self {
        Self::Usage(message.into())
    }

    /// A runtime refusal.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::Runtime(message.into())
    }

    /// The message without the `rhiz: ` prefix.
    pub fn message(&self) -> &str {
        match self {
            Self::Usage(message) | Self::Runtime(message) => message,
        }
    }

    /// The documented exit code of this refusal.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Usage(_) => EXIT_USAGE,
            Self::Runtime(_) => EXIT_ERROR,
        }
    }
}

/// One option of a verb (or subcommand).
#[derive(Debug, Clone)]
pub struct OptSpec {
    /// Long name without the leading `--`.
    pub name: &'static str,
    /// Whether the option carries a value.
    pub takes_value: bool,
    /// Whether the option may be repeated.
    pub repeatable: bool,
    /// How many consecutive value tokens the option consumes (1 for every
    /// option; 2 for the comparison pairs such as `--compare BEFORE AFTER`).
    pub value_count: usize,
    /// One-line help text.
    pub help: &'static str,
}

const fn flag(name: &'static str, help: &'static str) -> OptSpec {
    OptSpec {
        name,
        takes_value: false,
        repeatable: false,
        value_count: 1,
        help,
    }
}

const fn value(name: &'static str, help: &'static str) -> OptSpec {
    OptSpec {
        name,
        takes_value: true,
        repeatable: false,
        value_count: 1,
        help,
    }
}

const fn repeated(name: &'static str, help: &'static str) -> OptSpec {
    OptSpec {
        name,
        takes_value: true,
        repeatable: true,
        value_count: 1,
        help,
    }
}

/// A value option consuming exactly two consecutive tokens, like
/// `--compare BEFORE AFTER`.
const fn pair(name: &'static str, help: &'static str) -> OptSpec {
    OptSpec {
        name,
        takes_value: true,
        repeatable: false,
        value_count: 2,
        help,
    }
}

/// One subcommand (`cache`, `envelope`, `gaia`).
#[derive(Debug, Clone)]
pub struct SubSpec {
    /// Subcommand name.
    pub name: &'static str,
    /// One-line summary.
    pub summary: &'static str,
    /// Options accepted after the subcommand.
    pub opts: &'static [OptSpec],
    /// Positional usage, for the help text.
    pub positionals: &'static str,
    /// Minimum positional count.
    pub min_pos: usize,
    /// Maximum positional count.
    pub max_pos: usize,
}

/// One verb of the CLI.
#[derive(Debug, Clone)]
pub struct VerbSpec {
    /// Verb name.
    pub name: &'static str,
    /// One-line summary.
    pub summary: &'static str,
    /// Options accepted by the verb.
    pub opts: &'static [OptSpec],
    /// Subcommands, when the verb requires one.
    pub subs: &'static [SubSpec],
    /// Positional usage, for the help text.
    pub positionals: &'static str,
    /// Minimum positional count.
    pub min_pos: usize,
    /// Maximum positional count.
    pub max_pos: usize,
}

const NO_SUBS: &[SubSpec] = &[];
const NO_OPTS: &[OptSpec] = &[];

/// The shared `gaia` operation flags (flag > env > settings > default).
const GAIA_OP_OPTS: &[OptSpec] = &[
    value(
        "store",
        "the canonical store path (flag > RHIZOMA_GAIA_STORE_PATH > RHIZOMA_LOCAL_STORE_PATH > the settings chain > the documented default)",
    ),
    value(
        "state-dir",
        "the caretaker state directory (flag > RHIZOMA_GAIA_STATE_DIR > the documented default)",
    ),
    value("batch-size", "the bounded window size (positive integer)"),
    value(
        "max-actions-per-run",
        "the mutating-action cap per cycle (positive integer)",
    ),
    value(
        "max-state-bytes",
        "the total state budget in bytes (positive integer)",
    ),
    value("agent-model", "the optional agent model identity"),
    value(
        "agent-base-url",
        "the optional agent endpoint (http(s), no credential; refused under the local-only guard when not loopback)",
    ),
    flag(
        "json",
        "accepted for parity: the CLI always emits one JSON document",
    ),
];

const SEARCH_OPTS: &[OptSpec] = &[
    value("query", "the query text (required unless --batch)"),
    value("top-k", "maximum results, 1..=100 (default: 10)"),
    value(
        "scope",
        "a canonical scope filter JSON (\"global\", {\"private\":\"<agent>\"}, {\"shared\":[\"<agent>\"]}); ranked results are filtered to records whose stored scope equals it",
    ),
    flag(
        "expand",
        "filter authorized records by scope before ranking (also in --batch); semantic plans can add matches up to 256 documents / 512 KiB; keyword fallback above budget or without a provider",
    ),
    flag(
        "batch",
        "batch mode: one JSON request per line on stdin ({\"query\": \"...\", optional \"top_k\" and \"scope\"}) and one JSONL result line per request on stdout, with per-line error isolation; mutually exclusive with --query",
    ),
    value(
        "validity-at-ms",
        "explicit reference instant (integer epoch milliseconds) adding a `validity` annotation to every visible hit (current, superseded, invalidated, not_yet_recorded, not_yet_valid, expired, unknown); ranking, visibility and the default document are unchanged; cannot be combined with --batch",
    ),
    value(
        "store",
        "the canonical store to read (default: the configured localStorePath)",
    ),
];

const CONTEXT_OPTS: &[OptSpec] = &[
    value("query", "the query text"),
    value("max-tokens", "the strict token budget (0..=200000)"),
    value("top-k", "maximum candidates, 1..=100 (default: 10)"),
    value(
        "scope",
        "a canonical scope filter JSON; candidates are filtered to records whose stored scope equals it",
    ),
    value(
        "store",
        "the canonical store to read (default: the configured localStorePath)",
    ),
];

const REMEMBER_OPTS: &[OptSpec] = &[
    value(
        "content",
        "the memory body (mutually exclusive with the positional argument)",
    ),
    value(
        "type",
        "the memory type: working, short_term, long_term, knowledge, episodic, relational (the audited functional levels) or the canonical kinds semantic, procedural, temporal, prospective, metamemory",
    ),
    value(
        "provenance",
        "where the memory came from (default: rhiz-cli:<project>)",
    ),
    value(
        "scope",
        "the canonical scope JSON of the written record (default: {\"private\":\"local\"})",
    ),
    value(
        "store",
        "the canonical store to write (default: the configured localStorePath)",
    ),
    value("id", "the record id (default: a generated mem-<32 hex> id)"),
    flag(
        "undo",
        "undo the most recent journaled remember; mutually exclusive with every write argument and conditional on the key still matching the journaled write",
    ),
];

const MIGRATE_OPTS: &[OptSpec] = &[
    value(
        "from",
        "the external export to import: JSON array, JSONL, Markdown ## sections, a legacy SQLite source or a Gaia state directory",
    ),
    flag(
        "resume",
        "resume an interrupted import from its checkpoint journal",
    ),
    value(
        "store",
        "the canonical store to import into (default: the configured localStorePath)",
    ),
    value(
        "type",
        "refused: the deterministic import adapter assigns each record's canonical kind per row",
    ),
    value(
        "provenance",
        "refused: the deterministic import adapter attributes each record's provenance per row",
    ),
    value(
        "scope",
        "refused: the deterministic import adapter assigns each record's canonical scope per row",
    ),
];

const MIGRATE_RUST_OPTS: &[OptSpec] = &[
    repeated(
        "from",
        "an import source to probe/import: JSON array, JSONL, Markdown ## sections, a legacy SQLite source or a Gaia state directory (repeatable; default: discover the local real sources)",
    ),
    value(
        "store",
        "the Rust canonical store to write (default: ~/.local/share/rhizoma2/store.sqlite3; never the Python paths)",
    ),
    value(
        "stage",
        "pipeline stage: all | probe | backup | import | verify | report | drift | restore-rehearsal (default: all; read-only drift requires explicit --from and a closed snapshot, reports unknown for a pending WAL without fallback evidence)",
    ),
    value(
        "backup-dir",
        "directory retaining the backup bundle(s) (default: <store-dir>/backups)",
    ),
    flag(
        "no-backup",
        "explicit safety override: skip the mandatory backup bundle before the first write",
    ),
    flag(
        "resume",
        "resume an interrupted import from its import_runs checkpoint journal",
    ),
    value(
        "backup",
        "backup bundle directory or SQLite file for restore-rehearsal (default: latest bundle under --backup-dir)",
    ),
    value(
        "rehearsal-store",
        "fresh store path for the restore rehearsal (default: <store-dir>/rehearsals/restore-<bundle>.sqlite3)",
    ),
    value(
        "import-report",
        "a prior integrity report JSON file used as drift evidence when the store cannot be read read-only (fallback only: the store's own import_runs is authoritative)",
    ),
    flag(
        "json",
        "accepted for parity: the CLI always emits one JSON document",
    ),
];

const EXPORT_VIEW_OPTS: &[OptSpec] = &[
    value(
        "out",
        "the target rhizoma-view/1 graph JSON path (required)",
    ),
    value(
        "store",
        "export the canonical store (mutually exclusive with --from-file/--demo; with no source flag the configured localStorePath is read)",
    ),
    value(
        "html",
        "also write a self-contained static HTML view of the exported graph to PATH",
    ),
    value("from-file", "a JSON array of node records"),
    value(
        "relations-file",
        "a JSON array of relation records (with --from-file)",
    ),
    flag("demo", "emit the tiny seeded demo graph"),
];

const BACKUP_OPTS: &[OptSpec] = &[
    value("out", "the bundle path (required)"),
    value(
        "store",
        "back up the canonical store at PATH through the store's own atomic backup (mutually exclusive with the source files)",
    ),
    value(
        "created-at",
        "the bundle timestamp (ISO-8601; default: now, UTC)",
    ),
];

const RESTORE_OPTS: &[OptSpec] = &[
    value(
        "target",
        "the target directory (file mode; mutually exclusive with --store)",
    ),
    value(
        "store",
        "restore the backup file into the canonical store at PATH through the store's own version-gated atomic restore (mutually exclusive with --target)",
    ),
    flag(
        "overwrite",
        "replace existing target files (file mode only)",
    ),
];

const CACHE_SUBS: &[SubSpec] = &[
    SubSpec {
        name: "stats",
        summary: "report the on-disk shape as JSON (read-only, never raises)",
        opts: NO_OPTS,
        positionals: "PATH",
        min_pos: 1,
        max_pos: 1,
    },
    SubSpec {
        name: "verify",
        summary: "replay snapshot + journal and report consistency (read-only)",
        opts: NO_OPTS,
        positionals: "PATH",
        min_pos: 1,
        max_pos: 1,
    },
    SubSpec {
        name: "compact",
        summary: "fold the journal into a deterministic snapshot, atomically",
        opts: NO_OPTS,
        positionals: "PATH",
        min_pos: 1,
        max_pos: 1,
    },
    SubSpec {
        name: "reset",
        summary: "purge the derived cache, optionally after a verified backup",
        opts: &[value(
            "backup",
            "backup location: the cache files are copied there and verified (size + checksum) before a single source byte is removed",
        )],
        positionals: "PATH",
        min_pos: 1,
        max_pos: 1,
    },
];

const ENVELOPE_SUBS: &[SubSpec] = &[SubSpec {
    name: "merge",
    summary: "append-only merge of a local and an incoming envelope",
    opts: &[value(
        "out",
        "write the merged envelope here (inherits the local envelope's metadata)",
    )],
    positionals: "LOCAL INCOMING",
    min_pos: 2,
    max_pos: 2,
}];

const DOCTOR_OPTS: &[OptSpec] = &[flag(
    "no-probe",
    "skip the endpoint probe (every endpoint reports reachable: null)",
)];

const INIT_OPTS: &[OptSpec] = &[
    value(
        "path",
        "the settings file to write (default: RHIZOMA_SETTINGS, legacy SMART_RETRIEVAL_SETTINGS, else ~/.pi/agent/rhizoma.json)",
    ),
    value(
        "embed-url",
        "the embeddings endpoint (default: http://127.0.0.1:8082/v1)",
    ),
    value(
        "rerank-url",
        "the rerank endpoint (default: http://127.0.0.1:8082/v1)",
    ),
    value(
        "embed-model",
        "the embeddings model (default: Qwen3-Embedding-8B-4bit-DWQ)",
    ),
    value(
        "rerank-model",
        "the rerank model (default: null -- init never invents one)",
    ),
    flag(
        "local-only",
        "activate the local-only guarantee for the written configuration: refuse non-loopback embed/rerank endpoints and write the settings chain's localOnly key (and localStorePath) so the guarantee is durable for the file",
    ),
    flag("force", "overwrite an existing settings file"),
];

const STUDIO_OPTS: &[OptSpec] = &[
    value(
        "port",
        "the port to bind (default: 8765; 0 lets the OS pick one)",
    ),
    value(
        "host",
        "the host to bind (default: 127.0.0.1; only loopback hosts are accepted and a non-loopback host is refused before a socket exists)",
    ),
    value(
        "db",
        "the canonical store to read (default: ~/.local/share/rhizoma/store.sqlite3)",
    ),
    flag(
        "admin",
        "opt-in admin mode (never default): print a per-session random token to the local console (stderr) only -- never in the JSON document, never stored, never served",
    ),
    value(
        "gaia-state-dir",
        "the gaia caretaker state directory (default: ~/.local/share/rhizoma/gaia)",
    ),
];

const CAPABILITIES_OPTS: &[OptSpec] = &[value(
    "workspace",
    "the workspace directory to resolve (default: RHIZOMA_WORKSPACE or the process cwd)",
)];

/// The canonical store option shared by the multi-agent verbs.
const MULTI_AGENT_STORE_OPT: OptSpec = value(
    "store",
    "the canonical store path (default: the configured localStorePath)",
);

const AGENTS_SUBS: &[SubSpec] = &[
    SubSpec {
        name: "register",
        summary: "register a stable agent identity in the store (idempotent)",
        opts: &[
            value(
                "agent",
                "the agent id to register (non-blank, bounded, no control characters)",
            ),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "list",
        summary: "list the registered agent identities (read-only)",
        opts: &[MULTI_AGENT_STORE_OPT],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
];

const WORKSPACES_SUBS: &[SubSpec] = &[
    SubSpec {
        name: "create",
        summary: "create a workspace (idempotent)",
        opts: &[
            value("workspace", "the workspace id to create"),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "add-member",
        summary: "add a registered agent to an existing workspace (idempotent)",
        opts: &[
            value("workspace", "the workspace id"),
            value("agent", "the registered agent id to add"),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "assign",
        summary: "assign an existing record to an existing workspace (idempotent)",
        opts: &[
            value("workspace", "the workspace id"),
            value("record", "the record id to assign"),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "list",
        summary: "list workspaces with their members and records (read-only)",
        opts: &[
            value("workspace", "filter to one workspace id (read-only)"),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
];

const SHARES_SUBS: &[SubSpec] = &[
    SubSpec {
        name: "grant",
        summary: "issue an explicit share grant (read, write, share or admin) on a record",
        opts: &[
            value("by", "the acting agent that must hold the Share permission"),
            value("record", "the record id"),
            value("grantee", "the registered agent the grant is issued to"),
            value(
                "permission",
                "the closed permission: read, write, share or admin",
            ),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "revoke",
        summary: "revoke one explicit share grant",
        opts: &[
            value("by", "the acting agent that must hold the Share permission"),
            value("record", "the record id"),
            value("grantee", "the registered agent the grant was issued to"),
            value(
                "permission",
                "the closed permission: read, write, share or admin",
            ),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "list",
        summary: "list the explicit share grants, optionally for one record (read-only)",
        opts: &[
            value("record", "filter to one record id"),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "transfer",
        summary: "move/share a record with another agent through the audited A2A-equivalent envelope (no network)",
        opts: &[
            value("by", "the acting agent that must hold the Share permission"),
            value("record", "the record id"),
            value("to", "the registered receiver agent id"),
            value(
                "workspace",
                "the target workspace to move the record to (optional)",
            ),
            MULTI_AGENT_STORE_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "audit",
        summary: "list the persisted audited envelopes (read-only)",
        opts: &[MULTI_AGENT_STORE_OPT],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
];

const GAIA_SUBS: &[SubSpec] = &[
    SubSpec {
        name: "provision",
        summary: "write the caretaker settings keys non-destructively (never a credential) and report the caretaker's availability",
        opts: &[
            value(
                "path",
                "the settings file to write (default: RHIZOMA_SETTINGS, legacy SMART_RETRIEVAL_SETTINGS, else ~/.pi/agent/rhizoma.json)",
            ),
            value("store-path", "the gaiaStorePath value to write"),
            value("state-dir", "the gaiaStateDir value to write"),
            value("agent-model", "the gaiaAgentModel value to write"),
            value(
                "agent-base-url",
                "the gaiaAgentBaseUrl value to write (http(s), no credential; refused under the local-only guard when not loopback)",
            ),
            value(
                "batch-size",
                "the gaiaBatchSize value to write (positive integer)",
            ),
            value(
                "max-state-bytes",
                "the gaiaMaxStateBytes value to write (positive integer)",
            ),
            value(
                "schedule",
                "include a suggested cron line with this schedule in the report",
            ),
            flag("dry-run", "print the intended changes without writing"),
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "run",
        summary: "one bounded incremental cycle (review -> cure -> reorder -> purge), resuming from the durable cursor",
        opts: &[
            value("store", "the canonical store path"),
            value("state-dir", "the caretaker state directory"),
            value("batch-size", "the bounded window size (positive integer)"),
            value(
                "max-actions-per-run",
                "the mutating-action cap per cycle (positive integer)",
            ),
            value(
                "max-state-bytes",
                "the total state budget in bytes (positive integer)",
            ),
            value("agent-model", "the optional agent model identity"),
            value("agent-base-url", "the optional agent endpoint"),
            flag(
                "json",
                "accepted for parity: the CLI always emits one JSON document",
            ),
            flag("once", "one bounded cycle -- the default"),
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "review",
        summary: "the read-only findings pass over the bounded window (never mutates the store)",
        opts: GAIA_OP_OPTS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "cure",
        summary: "the safe deterministic cleanups: dedup supersede + invalidation sidecar",
        opts: GAIA_OP_OPTS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "reorder",
        summary: "the placement plan, applied reversibly through the ledger",
        opts: GAIA_OP_OPTS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "purge",
        summary: "candidates to the quarantine, never irreversible by default",
        opts: GAIA_OP_OPTS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "expire",
        summary: "permanently delete ONLY expired quarantine entries (explicit)",
        opts: GAIA_OP_OPTS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "restore",
        summary: "quarantined entries (and an optional backup file) back into the store",
        opts: &[
            value("store", "the canonical store path"),
            value("state-dir", "the caretaker state directory"),
            value("batch-size", "the bounded window size (positive integer)"),
            value(
                "max-actions-per-run",
                "the mutating-action cap per cycle (positive integer)",
            ),
            value(
                "max-state-bytes",
                "the total state budget in bytes (positive integer)",
            ),
            value("agent-model", "the optional agent model identity"),
            value("agent-base-url", "the optional agent endpoint"),
            flag(
                "json",
                "accepted for parity: the CLI always emits one JSON document",
            ),
            repeated("key", "a quarantined key to restore (repeatable)"),
            value(
                "backup-path",
                "a backup file to restore through the store's restore surface",
            ),
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "status",
        summary: "the caretaker state, the lock, the caps and the observed footprint (read-only, needs no opt-in)",
        opts: GAIA_OP_OPTS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "trace",
        summary: "the bounded recent trace entries and their bytes (read-only)",
        opts: &[
            value("store", "the canonical store path"),
            value("state-dir", "the caretaker state directory"),
            value("batch-size", "the bounded window size (positive integer)"),
            value(
                "max-actions-per-run",
                "the mutating-action cap per cycle (positive integer)",
            ),
            value(
                "max-state-bytes",
                "the total state budget in bytes (positive integer)",
            ),
            value("agent-model", "the optional agent model identity"),
            value("agent-base-url", "the optional agent endpoint"),
            flag(
                "json",
                "accepted for parity: the CLI always emits one JSON document",
            ),
            value(
                "limit",
                "the number of recent entries to report (default: 20, 1..=200)",
            ),
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "cron",
        summary: "print a crontab/kron-compatible non-interactive invocation line (never installs it)",
        opts: &[
            value("store", "the store the printed line names"),
            value("state-dir", "the state dir the printed line names"),
            value("schedule", "the crontab schedule (default: */30 * * * *)"),
            flag(
                "print",
                "accepted for parity: the line is always carried in the JSON document",
            ),
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
];

/// The shared `usage` ledger options: the path is required and the ledger is
/// opt-in — every operation refuses loudly until the caller approves the
/// opt-in for this invocation (`--enabled`).
const USAGE_LEDGER_OPT: OptSpec = value(
    "ledger",
    "the durable usage ledger JSON Lines path to read (required; a leading ~ is expanded)",
);
const USAGE_ENABLED_OPT: OptSpec = flag(
    "enabled",
    "approve the usage ledger opt-in for this invocation: the ledger ships disabled and every usage operation refuses loudly with the typed disabled error without it",
);
const USAGE_BEFORE_SEQ_OPT: OptSpec = value(
    "before-seq",
    "prune the raw payloads of the records with seq < N (non-negative integer; default 0, which prunes nothing — no record has seq < 0, so the boundary is always explicit; aggregates and epoch metadata always survive pruning)",
);
const USAGE_COMPARE_OPT: OptSpec = pair(
    "compare",
    "the two sides of a before/after comparison (BEFORE AFTER, exactly two values): each side is a version string or a non-negative epoch index — an index naming a recorded epoch resolves first, then the exact version; the delta is after minus before",
);
const USAGE_SORT_OPT: OptSpec = value(
    "sort",
    "order the mined queries: \"empty\" puts empty queries (abstain outcome or zero results) first; the default is append order",
);
const USAGE_TOP_OPT: OptSpec = value(
    "top",
    "keep at most N mined query rows after the sort (integer >= 1)",
);
const USAGE_INCLUDE_TEST_OPT: OptSpec = flag(
    "include-test",
    "include test-tagged records in the mined queries (the default excludes them)",
);
const USAGE_TEST_OPT: OptSpec = flag(
    "test",
    "restrict to test-tagged records: prune tombstones them, queries keeps only them",
);
const USAGE_QUERY_OPT: OptSpec = value(
    "query",
    "prune: tombstone the records whose payload query text contains this non-empty substring",
);
const USAGE_BEFORE_OPT: OptSpec = value(
    "before",
    "prune: tombstone the records whose epoch started before this UTC date (YYYY-MM-DD) or instant (YYYY-MM-DDTHH:MM:SSZ)",
);
const USAGE_YES_OPT: OptSpec = flag(
    "yes",
    "apply the tombstone filters instead of previewing them (preview is the default whenever a filter is present; --before-seq alone keeps applying immediately)",
);
const USAGE_COMPACT_OUT_OPT: OptSpec = value(
    "out",
    "write the compact archive to this path instead of the default <ledger-dir>/<ledger-stem>.compact-<YYYYMMDDTHHMMSSZ>.json",
);
const USAGE_KEEP_DAYS_OPT: OptSpec = value(
    "keep-days",
    "purge compact archives older than N days (non-negative integer): archives are derived data, regenerable from the ledger, and only files matching the compact archive naming pattern in the ledger's directory are purged — never the ledger itself or its rotation siblings",
);

const USAGE_SUBS: &[SubSpec] = &[
    SubSpec {
        name: "report",
        summary: "the per-epoch and per-version aggregates of the usage ledger (read-only)",
        opts: &[USAGE_LEDGER_OPT, USAGE_ENABLED_OPT],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "epochs",
        summary: "the recorded epochs with their run_id, version and record count (read-only)",
        opts: &[USAGE_LEDGER_OPT, USAGE_ENABLED_OPT],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "bench",
        summary: "the benchmark harness: per-epoch and per-version latency percentiles of the recorded records, optionally a before/after comparison of two versions or epochs with the deltas (read-only)",
        opts: &[USAGE_LEDGER_OPT, USAGE_ENABLED_OPT, USAGE_COMPARE_OPT],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "prune",
        summary: "strip the raw payloads below an explicit seq boundary and tombstone the records matching the OR-combined filters (--test, --query, --before; preview by default, --yes applies), keeping every aggregate and epoch metadata (write; opt-in gated)",
        opts: &[
            USAGE_LEDGER_OPT,
            USAGE_ENABLED_OPT,
            USAGE_BEFORE_SEQ_OPT,
            USAGE_TEST_OPT,
            USAGE_QUERY_OPT,
            USAGE_BEFORE_OPT,
            USAGE_YES_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "queries",
        summary: "the query-mining readout: mined query rows with outcome, result and candidate counts and the empty reason, so a miss classifies into corpus gap / candidate generation / ranking (read-only)",
        opts: &[
            USAGE_LEDGER_OPT,
            USAGE_ENABLED_OPT,
            USAGE_SORT_OPT,
            USAGE_TOP_OPT,
            USAGE_INCLUDE_TEST_OPT,
            USAGE_TEST_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "compact",
        summary: "aggregate the ledger per (UTC day × record kind) into a JSON archive: per-day record counts, per-outcome counts, empty/degraded rates and nearest-rank p50/p95 of total_ms, pruned records excluded; --keep-days N purges older compact archives (write; the ledger and its rotation siblings are never touched)",
        opts: &[
            USAGE_LEDGER_OPT,
            USAGE_ENABLED_OPT,
            USAGE_COMPACT_OUT_OPT,
            USAGE_KEEP_DAYS_OPT,
        ],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    SubSpec {
        name: "paths",
        summary: "resolve the ledger path and report read-only JSON: active path, exists, size bytes, the rotation bound, dated rotation siblings newest first, the effective NAN_TELEMETRY_MODE / NAN_TELEMETRY_SAMPLE values and the unpruned record count (read-only; never writes)",
        opts: &[USAGE_LEDGER_OPT, USAGE_ENABLED_OPT],
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
];

/// The verb table: every audited verb with its options and subcommands.
pub const VERB_SPECS: &[VerbSpec] = &[
    VerbSpec {
        name: "search",
        summary: "rank the stored records for a query (keyword floor offline, no key, no network)",
        opts: SEARCH_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "context",
        summary: "a token-budgeted context bundle for a query",
        opts: CONTEXT_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "remember",
        summary: "write a validated memory to the canonical store (secret-filtered, journaled for reversibility); --undo undoes the most recent journaled write and refuses on drift",
        opts: REMEMBER_OPTS,
        subs: NO_SUBS,
        positionals: "[BODY]",
        min_pos: 0,
        max_pos: 1,
    },
    VerbSpec {
        name: "migrate",
        summary: "import external memory exports through the deterministic adapter into the canonical store with its integrity report and checkpoint resume",
        opts: MIGRATE_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "migrate-rust",
        summary: "FASE 9 migration pipeline: dry-run probe, mandatory backup bundle, batched import with the import_runs resume journal, index rebuild, verify, integrity report, restore rehearsal and a read-only drift check",
        opts: MIGRATE_RUST_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "export-view",
        summary: "write a rhizoma-view/1 graph JSON from the canonical store, a records file or the seeded demo, optionally a self-contained static HTML view",
        opts: EXPORT_VIEW_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "backup",
        summary: "back up the canonical store or pack files into a deterministic, checksummed bundle",
        opts: BACKUP_OPTS,
        subs: NO_SUBS,
        positionals: "[FILES...]",
        min_pos: 0,
        max_pos: usize::MAX,
    },
    VerbSpec {
        name: "restore",
        summary: "restore a bundle into a directory (file mode) or a store backup into the canonical store, checksum-verified",
        opts: RESTORE_OPTS,
        subs: NO_SUBS,
        positionals: "BUNDLE",
        min_pos: 1,
        max_pos: 1,
    },
    VerbSpec {
        name: "cache",
        summary: "maintenance for the derived embedding cache (stats, verify, compact, reset)",
        opts: NO_OPTS,
        subs: CACHE_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "envelope",
        summary: "A2A portable memory envelopes (merge)",
        opts: NO_OPTS,
        subs: ENVELOPE_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "version",
        summary: "show the product release and source revision used for usage epochs",
        opts: &[],
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "doctor",
        summary: "read-only readiness report for providers, local store and lexical index progress; local-only mode skips disallowed probes",
        opts: DOCTOR_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "init",
        summary: "write a local-first settings file with embed and rerank on loopback (--local-only makes the guard durable for the file)",
        opts: INIT_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "studio",
        summary: "serve the local web UI and API over the canonical store (loopback only, read-only by default, opt-in admin mode)",
        opts: STUDIO_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "capabilities",
        summary: "read-only machine envelope: the resolved capability catalogue for one workspace",
        opts: CAPABILITIES_OPTS,
        subs: NO_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "agents",
        summary: "the local multi-agent surface: register and list stable agent identities (FASE 7 T3)",
        opts: NO_OPTS,
        subs: AGENTS_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "workspaces",
        summary: "the local multi-agent surface: create, populate, assign and list workspaces",
        opts: NO_OPTS,
        subs: WORKSPACES_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "shares",
        summary: "the local multi-agent surface: explicit share grants, revocation, listing, audited transfer envelopes and their audit log",
        opts: NO_OPTS,
        subs: SHARES_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "gaia",
        summary: "the opt-in memory caretaker surface (provision, run, review, cure, reorder, purge, restore, expire, status, trace, cron)",
        opts: NO_OPTS,
        subs: GAIA_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
    VerbSpec {
        name: "usage",
        summary: "the opt-in durable usage ledger readout: per-epoch and per-version aggregates (report), the recorded epochs (epochs), the benchmark percentiles with a before/after comparison (bench), the query-mining readout (queries), the per-day compact archive with a keep-days purge (compact), the ledger path/rotation/telemetry-env readout (paths) and the payload-strip/tombstone prune (prune); report and bench exclude tombstoned/stripped records",
        opts: NO_OPTS,
        subs: USAGE_SUBS,
        positionals: "",
        min_pos: 0,
        max_pos: 0,
    },
];

/// One parsed invocation: verb, optional operation, option values, flags, positionals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    verb: &'static str,
    operation: Option<&'static str>,
    options: BTreeMap<&'static str, Vec<String>>,
    flags: BTreeSet<&'static str>,
    positionals: Vec<String>,
}

/// What `parse` decided: print help (exit 0) or run an invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Parsed {
    /// `--help` / `-h`: the text to print on stdout, exit 0.
    Help(String),
    /// A validated invocation.
    Run(Invocation),
}

impl Invocation {
    /// The verb name.
    pub fn verb(&self) -> &'static str {
        self.verb
    }

    /// The subcommand name, when the verb requires one.
    pub fn operation(&self) -> Option<&'static str> {
        self.operation
    }

    /// The single value of a value option.
    pub fn value(&self, name: &str) -> Option<&str> {
        self.options
            .get(name)
            .and_then(|values| values.last())
            .map(String::as_str)
    }

    /// Every value of a repeatable value option, in argument order.
    pub fn values(&self, name: &str) -> &[String] {
        self.options.get(name).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Whether a flag was given.
    pub fn flag(&self, name: &str) -> bool {
        self.flags.contains(name)
    }

    /// The positional arguments, in argument order.
    pub fn positionals(&self) -> &[String] {
        &self.positionals
    }

    /// A value option parsed as an integer: a bad value is a usage refusal.
    pub fn int(&self, name: &str) -> Result<Option<i64>, CliError> {
        let Some(raw) = self.value(name) else {
            return Ok(None);
        };
        raw.trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|_| CliError::usage(format!("--{name} must be an integer, got {raw:?}")))
    }

    /// A value option parsed as an integer inside `min..=max`: a bad or
    /// out-of-range value is a usage refusal naming the option and the range.
    pub fn bounded_int(&self, name: &str, min: i64, max: i64) -> Result<Option<i64>, CliError> {
        let Some(parsed) = self.int(name)? else {
            return Ok(None);
        };
        if parsed < min || parsed > max {
            return Err(CliError::usage(format!(
                "--{name} must be within {min}..={max}, got {parsed}"
            )));
        }
        Ok(Some(parsed))
    }

    /// A required value option: missing is a usage refusal naming the command.
    pub fn require_value(&self, name: &str, context: &str) -> Result<String, CliError> {
        self.value(name)
            .map(str::to_string)
            .ok_or_else(|| CliError::usage(format!("{context} requires --{name}")))
    }
}

/// The documented global help text: every verb, every subcommand and the
/// exit-code/credential contract.
pub fn help() -> String {
    let mut out = String::new();
    out.push_str(
        "rhiz -- the Rhizoma command line: one JSON document on stdout, exit codes 0/1/2.\n\n",
    );
    out.push_str("USAGE\n  rhiz COMMAND [OPTIONS]\n  rhiz COMMAND OPERATION [OPTIONS]\n  rhiz --help\n  rhiz COMMAND --help\n\n");
    out.push_str("COMMANDS\n");
    for spec in VERB_SPECS {
        out.push_str(&format!("  {:<12}  {}\n", spec.name, spec.summary));
        for sub in spec.subs {
            out.push_str(&format!("      {:<9} {}\n", sub.name, sub.summary));
        }
    }
    out.push('\n');
    out.push_str(EPILOG);
    out
}

/// The help text of one verb (`rhiz VERB --help`).
pub fn verb_help(spec: &VerbSpec) -> String {
    let mut out = String::new();
    let usage = if spec.subs.is_empty() {
        format!("rhiz {} [OPTIONS] {}", spec.name, spec.positionals)
    } else {
        let operations: Vec<&str> = spec.subs.iter().map(|sub| sub.name).collect();
        format!(
            "rhiz {} OPERATION [OPTIONS]  (OPERATION: {})",
            spec.name,
            operations.join(" | ")
        )
    };
    out.push_str(&format!("rhiz {} -- {}\n\n", spec.name, spec.summary));
    out.push_str(&format!("USAGE\n  {}\n", usage.trim_end()));
    if !spec.opts.is_empty() {
        out.push_str("\nOPTIONS\n");
        for opt in spec.opts {
            out.push_str(&format!("  {}\n", describe_opt(opt)));
        }
    }
    if !spec.subs.is_empty() {
        out.push_str("\nOPERATIONS\n");
        for sub in spec.subs {
            out.push_str(&format!("  {:<9} {}\n", sub.name, sub.summary));
            for opt in sub.opts {
                out.push_str(&format!("    {}\n", describe_opt(opt)));
            }
        }
    }
    out.push('\n');
    out.push_str(EPILOG);
    out
}

fn describe_opt(opt: &OptSpec) -> String {
    let meta = if opt.takes_value { "VALUE" } else { "" };
    let label = if meta.is_empty() {
        format!("--{}", opt.name)
    } else {
        format!("--{} {}", opt.name, meta)
    };
    format!("{label:<28} {}", opt.help)
}

/// The audited exit-code/credential epilog.
const EPILOG: &str = "EXIT CODES\n  0  success -- one JSON document on stdout (search --batch: one JSONL line per request)\n  1  runtime or validation error -- \"rhiz: ...\" on stderr, empty stdout\n  2  usage error (unknown option, rejected option combination or arity)\n\nNOTES\n  The CLI never prints a credential: settings values that carry user info are redacted and\n  the secret filter refuses a write that matches a credential shape without echoing it.\n  The local-only guard (RHIZOMA_LOCAL_ONLY=1) refuses a non-loopback endpoint.\n  Nothing is sent to an external service: the retrieval floor is keyword-only, with no key\n  and no network, and the studio binds loopback only.\n  rhiz gaia is the opt-in memory caretaker: provision (approve and write the settings keys),\n  run, review, cure, reorder, purge, restore, expire, status, trace and cron (prints a\n  crontab-compatible line and never installs it). Every writing operation is gated by the\n  gaiaEnabled / RHIZOMA_GAIA_ENABLED opt-in approval; status, trace and cron are read-only\n  and never gate, and provision is the act of approving itself.\n  rhiz agents | workspaces | shares are the local multi-agent surface (FASE 7 T3): agents\n  register/list, workspaces create/add-member/assign/list and shares grant/revoke/list/\n  transfer/audit. Isolation is enforced at the storage query layer and every refusal reports\n  the closed `scope denied: agent <id> may not <action>` message with exit code 1.\n  rhiz migrate-rust is the additive FASE 9 migration pipeline: --stage probe never writes; every\n  import takes a backup bundle into ~/.local/share/rhizoma2/ before the first write unless\n  --no-backup is explicit.\n  rhiz usage is the opt-in durable usage ledger surface: report (the per-epoch and\n  per-version aggregates), epochs (the recorded epochs with run_id, version and record counts),\n  bench (the benchmark harness: per-epoch and per-version latency percentiles of the recorded\n  records — p50, p95 and max of every stage latency stored in the records — plus a before/after\n  comparison of two versions or epochs with --compare BEFORE AFTER, whose delta is after minus\n  before), queries (the query-mining readout: mined query rows with outcome, result and candidate\n  counts and the empty reason — --sort empty puts empties first, --top N limits rows but not text coverage, and the test tag\n  is filtered with --include-test / --test), compact (aggregate the ledger per UTC day × record kind into a JSON archive — per-day record counts, per-outcome counts, empty/degraded rates and nearest-rank p50/p95 of total_ms, pruned records excluded; --keep-days N purges compact archives older than N days, never the ledger itself or its rotation siblings), paths (read-only resolution: active path, exists, size bytes, the rotation bound and dated siblings newest first, the effective NAN_TELEMETRY_MODE / NAN_TELEMETRY_SAMPLE values and the unpruned record count — never writes) and prune (remove the raw payloads of the records with\n  seq < --before-seq, default 0 which prunes nothing, and tombstone the records matching the\n  OR-combined filters --test, --query SUBSTRING and --before DATE — preview by default, --yes\n  applies; aggregates and epoch metadata always survive) over the JSON Lines ledger at\n  --ledger PATH. Every operation is gated by the explicit --enabled opt-in approval; a missing\n  path, a missing or malformed ledger file and the unapproved ledger each refuse loudly (exit\n  2 for usage, exit 1 for runtime) and never panic.\n  report and bench exclude tombstoned/stripped records from their aggregates — queries and\n  compact exclude them too: a tombstoned record never enters any aggregate, rate or percentile.\n";

/// Parses `argv` (without the program name) into a validated invocation or help.
pub fn parse(argv: &[String]) -> Result<Parsed, CliError> {
    let Some(first) = argv.first() else {
        return Err(CliError::usage(
            "missing command: run `rhiz --help` for the verb list",
        ));
    };
    if first == "-h" || first == "--help" || first == "help" {
        return Ok(Parsed::Help(help()));
    }
    let Some(spec) = VERB_SPECS.iter().find(|spec| spec.name == first) else {
        return Err(CliError::usage(format!(
            "unknown command {first:?}: run `rhiz --help` for the verb list"
        )));
    };
    let rest = &argv[1..];
    if let Some(second) = rest.first() {
        if second == "-h" || second == "--help" {
            return Ok(Parsed::Help(verb_help(spec)));
        }
    }
    let (operation, opts, positionals_spec, min_pos, max_pos, tail) = if spec.subs.is_empty() {
        (
            None,
            spec.opts,
            spec.positionals,
            spec.min_pos,
            spec.max_pos,
            rest,
        )
    } else {
        let Some(second) = rest.first() else {
            return Err(CliError::usage(format!(
                "{} requires an operation: {}",
                spec.name,
                sub_names(spec)
            )));
        };
        let Some(sub) = spec.subs.iter().find(|sub| sub.name == second) else {
            return Err(CliError::usage(format!(
                "unknown operation {second:?} for {}: {}",
                spec.name,
                sub_names(spec)
            )));
        };
        let tail = &rest[1..];
        if let Some(next) = tail.first() {
            if next == "-h" || next == "--help" {
                return Ok(Parsed::Help(verb_help(spec)));
            }
        }
        (
            Some(sub.name),
            sub.opts,
            sub.positionals,
            sub.min_pos,
            sub.max_pos,
            tail,
        )
    };

    let mut options: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    let mut flags: BTreeSet<&'static str> = BTreeSet::new();
    let mut positionals: Vec<String> = Vec::new();
    let mut index = 0;
    let mut only_positionals = false;
    while index < tail.len() {
        let token = &tail[index];
        index += 1;
        if only_positionals {
            positionals.push(token.clone());
            continue;
        }
        if token == "--" {
            only_positionals = true;
            continue;
        }
        if token == "-h" || token == "--help" {
            return Ok(Parsed::Help(verb_help(spec)));
        }
        let Some(name_part) = token.strip_prefix("--") else {
            if token.len() > 1 && token.starts_with('-') {
                return Err(CliError::usage(format!(
                    "unknown option {token:?} for {}",
                    context_name(spec.name, operation)
                )));
            }
            positionals.push(token.clone());
            continue;
        };
        let (name, inline_value) = match name_part.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (name_part, None),
        };
        let Some(opt) = opts.iter().find(|opt| opt.name == name) else {
            return Err(CliError::usage(format!(
                "unknown option --{name} for {}",
                context_name(spec.name, operation)
            )));
        };
        if opt.takes_value {
            let values = match inline_value {
                Some(value) => {
                    if opt.value_count != 1 {
                        return Err(CliError::usage(format!(
                            "--{name} takes {} values, not an inline --{name}=VALUE",
                            opt.value_count
                        )));
                    }
                    vec![value]
                }
                None => {
                    let mut collected = Vec::with_capacity(opt.value_count);
                    for _ in 0..opt.value_count {
                        let Some(next) = tail.get(index) else {
                            // The single-value wording is the audited one and
                            // stays byte-identical for every existing option.
                            return Err(CliError::usage(if opt.value_count == 1 {
                                format!("--{name} requires a value")
                            } else {
                                format!("--{name} requires {} value(s)", opt.value_count)
                            }));
                        };
                        index += 1;
                        collected.push(next.clone());
                    }
                    collected
                }
            };
            let slot = options.entry(opt.name).or_default();
            if !slot.is_empty() && !opt.repeatable {
                return Err(CliError::usage(format!("--{name} may be given once")));
            }
            slot.extend(values);
        } else {
            if inline_value.is_some() {
                return Err(CliError::usage(format!("--{name} takes no value")));
            }
            if !flags.insert(opt.name) && !opt.repeatable {
                return Err(CliError::usage(format!("--{name} may be given once")));
            }
        }
    }

    if positionals.len() < min_pos || positionals.len() > max_pos {
        let expected = if min_pos == max_pos {
            format!("{min_pos} positional argument(s)")
        } else if max_pos == usize::MAX {
            format!("at least {min_pos} positional argument(s)")
        } else {
            format!("between {min_pos} and {max_pos} positional argument(s)")
        };
        let usage_hint = if positionals_spec.is_empty() {
            String::new()
        } else {
            format!(" ({positionals_spec})")
        };
        return Err(CliError::usage(format!(
            "{} expects {expected}{usage_hint}, got {}",
            context_name(spec.name, operation),
            positionals.len()
        )));
    }

    Ok(Parsed::Run(Invocation {
        verb: spec.name,
        operation,
        options,
        flags,
        positionals,
    }))
}

fn sub_names(spec: &VerbSpec) -> String {
    spec.subs
        .iter()
        .map(|sub| sub.name)
        .collect::<Vec<_>>()
        .join(" | ")
}

fn context_name(verb: &str, operation: Option<&str>) -> String {
    match operation {
        Some(operation) => format!("{verb} {operation}"),
        None => verb.to_string(),
    }
}
