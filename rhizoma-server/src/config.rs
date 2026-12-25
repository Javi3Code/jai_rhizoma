//! Server configuration, audited limits and the admin-session disclosure.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rhizoma_domain::{AgentId, Clock, Fs, RhizomaSettings};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::ServerError;

/// The documented bind default: loopback, one fixed port.
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// The documented default studio port.
pub const DEFAULT_PORT: u16 = 8765;

/// The closed list of bindable hosts: loopback only.
pub const LOOPBACK_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "::1"];

/// The local agent identity the single-user loopback server acts as.
pub const DEFAULT_AGENT: &str = "local";

/// The per-session admin token header (audited `ADMIN_TOKEN_HEADER`).
pub const ADMIN_TOKEN_HEADER: &str = "X-Rhizoma-Admin-Token";

/// The two allowlisted Gaia admin mutations (audited `ADMIN_MUTATION_ROUTES`).
pub const ADMIN_MUTATION_ROUTES: [&str; 2] = ["/api/admin/gaia/apply", "/api/admin/gaia/restore"];

/// The REST API write routes served by the same opt-in admin session.
pub const API_WRITE_ROUTES: [&str; 2] = ["/api/records", "/api/context"];

/// The multi-agent write routes served by the same opt-in admin session
/// (FASE 7 T3): registering agents, managing workspaces and issuing/revoking/
/// transferring shares. Additive to the audited REST allowlist.
pub const MULTI_AGENT_WRITE_ROUTES: [&str; 3] = ["/api/agents", "/api/workspaces", "/api/shares"];

/// The closed set of admin apply operations (audited `ADMIN_APPLY_OPS`).
pub const ADMIN_APPLY_OPS: [&str; 3] = ["cure", "reorder", "purge"];

/// The admin request body cap (64 KiB, audited `MAX_ADMIN_BODY_BYTES`).
pub const MAX_ADMIN_BODY_BYTES: usize = 64 * 1024;
/// Maximum restore keys accepted by one request.
pub const MAX_RESTORE_KEYS: usize = 100;
/// Maximum length of a key string.
pub const MAX_KEY_LENGTH: usize = 256;
/// Maximum `limit` accepted by the trace and decision readouts.
pub const MAX_TRACE_LIMIT: usize = 200;
/// Default `max_items` of the retrieval explanation.
pub const DEFAULT_EXPLAIN_MAX_ITEMS: usize = 20;
/// Maximum `max_items` of the retrieval explanation.
pub const MAX_EXPLAIN_MAX_ITEMS: usize = 100;
/// Default page size of the episode explorer.
pub const DEFAULT_EPISODE_LIMIT: usize = 50;
/// Maximum page size of the episode explorer.
pub const MAX_EPISODE_LIMIT: usize = 500;
/// Maximum offset of the episode explorer.
pub const MAX_EPISODE_OFFSET: usize = 1_000_000;
/// Maximum length of the episode filter strings.
pub const MAX_EPISODE_FILTER_LENGTH: usize = 256;
/// Default context token budget.
pub const DEFAULT_CONTEXT_MAX_TOKENS: usize = 2000;
/// Maximum context token budget accepted over HTTP.
pub const MAX_CONTEXT_MAX_TOKENS: usize = 200_000;
/// Default search result count.
pub const DEFAULT_SEARCH_TOP_K: usize = 10;
/// Maximum search result count accepted over HTTP.
pub const MAX_SEARCH_TOP_K: usize = 100;
/// Maximum size of the HTTP request line.
pub const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
/// Maximum size of the HTTP header block.
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
/// Maximum number of HTTP headers.
pub const MAX_HEADER_COUNT: usize = 64;
/// Maximum concurrent connections handled by one server.
pub const MAX_CONNECTIONS: usize = 32;
/// Default socket read timeout.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(5);
/// Default socket write timeout.
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// The audited loopback client refusal (verbatim `LOOPBACK_CLIENT_ERROR`).
pub const LOOPBACK_CLIENT_ERROR: &str = "studio serves loopback clients only: the Host/Origin \
headers must name a loopback host";

/// The audited read-only refusal (verbatim `_refuse_write` message).
pub const READ_ONLY_REFUSAL_MESSAGE: &str = "studio is read-only: only GET is served";

/// The audited missing-token refusal.
pub const ADMIN_TOKEN_REQUIRED_ERROR: &str =
    "admin mode requires the per-session token in the X-Rhizoma-Admin-Token header";

/// The honest refusal when no Gaia caretaker is configured for this session:
/// the admin mutations refuse and the read views report the same reason
/// (audited `gaia is None` refusal of the Python Studio).
pub const GAIA_UNAVAILABLE_ADMIN_ERROR: &str =
    "the gaia caretaker is unavailable for this studio session; admin mutations refuse";

/// The honest unavailability reason of the Gaia read views when the session
/// carries no configured caretaker.
pub const GAIA_UNAVAILABLE_REASON: &str =
    "no gaia caretaker is configured for this studio session; the gaia readout is unavailable";

/// The honest unavailability reason of the Gaia read views when the state
/// directory does not exist yet: a read view never creates caretaker state.
pub const GAIA_STATE_MISSING_REASON: &str = "the gaia state directory does not exist yet; gaia has never run and read views never create \
state";

/// The environment head of the Gaia opt-in approval.
pub const GAIA_ENABLED_ENV: &str = "RHIZOMA_GAIA_ENABLED";
/// The environment head of the Gaia state directory.
pub const GAIA_STATE_DIR_ENV: &str = "RHIZOMA_GAIA_STATE_DIR";
/// The environment head of the Gaia store path.
pub const GAIA_STORE_PATH_ENV: &str = "RHIZOMA_GAIA_STORE_PATH";
/// The environment head of the bounded window size.
pub const GAIA_BATCH_SIZE_ENV: &str = "RHIZOMA_GAIA_BATCH_SIZE";
/// The environment head of the total state budget in bytes.
pub const GAIA_MAX_STATE_BYTES_ENV: &str = "RHIZOMA_GAIA_MAX_STATE_BYTES";
/// The environment head of the optional agent model identity.
pub const GAIA_AGENT_MODEL_ENV: &str = "RHIZOMA_GAIA_AGENT_MODEL";
/// The environment head of the optional agent endpoint.
pub const GAIA_AGENT_BASE_URL_ENV: &str = "RHIZOMA_GAIA_AGENT_BASE_URL";

/// The environment head of the usage ledger opt-in approval (above the
/// settings key `ledgerEnabled`; the ledger ships off in code).
pub const LEDGER_ENABLED_ENV: &str = "RHIZOMA_LEDGER_ENABLED";
/// The environment head of the usage ledger path (above the settings key
/// `ledgerPath`).
pub const LEDGER_PATH_ENV: &str = "RHIZOMA_LEDGER_PATH";

/// The spellings that turn an environment opt-in on (the audited truthy set).
const LEDGER_TRUTHY: [&str; 4] = ["1", "true", "yes", "on"];

/// Expands a leading `~` (and a bare `~`) against the caller's home; anything
/// else is returned unchanged. The one home-expansion helper of the host:
/// the CLI path heads and the settings-document heads share it, so a `~` in
/// any host configuration resolves the same way (usage-telemetry F1). A
/// `home` of `None` keeps `~` verbatim.
///
/// The expanded path always stays under `home`: the remainder of a `~/`
/// spelling never joins over it as an absolute path (`~//tmp/x` would
/// otherwise lose the home entirely, usage-telemetry F1 R3-001).
#[must_use]
pub fn expand_tilde(raw: &str, home: Option<&Path>) -> PathBuf {
    if raw == "~" {
        return home
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(raw));
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = home {
            return home.join(rest.trim_start_matches('/'));
        }
    }
    PathBuf::from(raw)
}

/// The one home lookup of the host configuration heads (usage-telemetry F1
/// R2-001): the CLI wrapper and the settings-document head both expand
/// through it, so the advertised equivalence rests on a single home source
/// and cannot drift.
#[must_use]
pub fn host_home_dir() -> Option<PathBuf> {
    rhizoma_domain::DiskFs.home_dir()
}

/// Expands a leading `~` against the host's one home source
/// ([`host_home_dir`]); anything else is returned unchanged.
pub fn expand_tilde_host(raw: &str) -> PathBuf {
    expand_tilde(raw, host_home_dir().as_deref())
}

/// The host-level usage ledger settings (usage-telemetry T3b, spec S3): the
/// explicit opt-in approval plus the JSON Lines ledger path, read from the
/// existing host configuration surface — the settings document keys
/// `ledgerEnabled` / `ledgerPath` with the environment heads
/// [`LEDGER_ENABLED_ENV`] / [`LEDGER_PATH_ENV`] on top (env wins over the
/// document; the shipped default is off with no path, the `gaia_enabled`
/// precedent). The ledger only activates when the host config asks for it.
///
/// Both heads expand a leading `~` through the one host home source
/// ([`expand_tilde_host`]), so the document and the environment resolve
/// `~` the same way.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageLedgerSettings {
    /// The opt-in approval (`ledgerEnabled` / `RHIZOMA_LEDGER_ENABLED`).
    pub enabled: bool,
    /// The JSON Lines ledger path (`ledgerPath` / `RHIZOMA_LEDGER_PATH`).
    pub path: Option<PathBuf>,
}

impl UsageLedgerSettings {
    /// Sets the opt-in approval.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the ledger path.
    #[must_use]
    pub fn with_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Reads the `ledger*` keys of one settings document with their
    /// documented shapes: a bool and a non-empty string. A wrong shape is a
    /// loud refusal naming the key, never a silent fall back to the default;
    /// an absent, `null` or blank key means "not stated here". A leading `~`
    /// in `ledgerPath` expands against the caller's home, exactly like the
    /// environment head does (usage-telemetry F1).
    pub fn from_document(document: &Map<String, Value>) -> Result<Self, ServerError> {
        let mut settings = Self::default();
        if let Some(value) = document.get("ledgerEnabled") {
            match value {
                Value::Null => {}
                Value::Bool(enabled) => settings.enabled = *enabled,
                other => {
                    return Err(ServerError::Configuration(format!(
                        "settings key 'ledgerEnabled' must be bool, got {}",
                        json_type_name(other)
                    )));
                }
            }
        }
        if let Some(value) = document.get("ledgerPath") {
            match value {
                Value::Null => {}
                Value::String(text) => {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        settings.path = Some(expand_tilde_host(trimmed));
                    }
                }
                other => {
                    return Err(ServerError::Configuration(format!(
                        "settings key 'ledgerPath' must be string, got {}",
                        json_type_name(other)
                    )));
                }
            }
        }
        Ok(settings)
    }

    /// The resolved host settings: the settings document with the environment
    /// heads applied on top. A non-blank `RHIZOMA_LEDGER_ENABLED` takes the
    /// audited truthy set (`1`/`true`/`yes`/`on`, case-insensitive) and every
    /// other non-blank value is an explicit off; a non-blank
    /// `RHIZOMA_LEDGER_PATH` names the path. The lookup receives the variable
    /// name and returns its non-blank value, so the host keeps its own env
    /// seam (and may expand it, e.g. `~/`). The document head expands a
    /// leading `~` itself, against the caller's home.
    pub fn resolve(
        document: &Map<String, Value>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, ServerError> {
        let mut settings = Self::from_document(document)?;
        if let Some(raw) = env(LEDGER_ENABLED_ENV) {
            settings.enabled = LEDGER_TRUTHY.contains(&raw.to_ascii_lowercase().as_str());
        }
        if let Some(raw) = env(LEDGER_PATH_ENV) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                settings.path = Some(PathBuf::from(trimmed));
            }
        }
        Ok(settings)
    }

    /// The T1 ledger config for this host state: `None` while the opt-in is
    /// off (the request paths stay untouched); an enabled approval without a
    /// path is a loud refusal, never a silent fall back to a default path.
    pub fn ledger_config(
        &self,
    ) -> Result<Option<rhizoma_observability::LedgerConfig>, ServerError> {
        if !self.enabled {
            return Ok(None);
        }
        let Some(path) = &self.path else {
            return Err(ServerError::Configuration(
                "the usage ledger is enabled but no ledger path is configured \
                 (settings key 'ledgerPath' or RHIZOMA_LEDGER_PATH)"
                    .to_string(),
            ));
        };
        Ok(Some(
            rhizoma_observability::LedgerConfig::new(path.clone()).with_enabled(true),
        ))
    }
}

/// Validates the bind host against the closed loopback list, before any socket.
pub fn validate_host(host: &str) -> Result<String, ServerError> {
    let trimmed = host.trim();
    if !LOOPBACK_HOSTS.contains(&trimmed.to_ascii_lowercase().as_str()) {
        return Err(ServerError::NonLoopbackHost {
            host: host.to_string(),
        });
    }
    Ok(trimmed.to_string())
}

/// The admin-mode disclosure served by `/api/system` and `/api/config`: the
/// mode and the allowlist, never the token itself (audited `_admin_report`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AdminReport {
    /// Whether the opt-in admin session is on for this server.
    pub enabled: bool,
    /// The header the client sends the per-session token in.
    pub token_header: &'static str,
    /// The two allowlisted Gaia admin mutations.
    pub mutation_routes: Vec<&'static str>,
    /// The closed admin apply operations.
    pub apply_ops: Vec<&'static str>,
    /// The REST API write routes served by the same opt-in session.
    pub api_write_routes: Vec<&'static str>,
    /// The multi-agent write routes served by the same opt-in session (additive).
    pub multi_agent_routes: Vec<&'static str>,
    /// Plain-language disclosure of the admin session limits.
    pub note: &'static str,
}

impl AdminReport {
    /// The disclosure for one admin mode state.
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            token_header: ADMIN_TOKEN_HEADER,
            mutation_routes: ADMIN_MUTATION_ROUTES.to_vec(),
            apply_ops: ADMIN_APPLY_OPS.to_vec(),
            api_write_routes: API_WRITE_ROUTES.to_vec(),
            multi_agent_routes: MULTI_AGENT_WRITE_ROUTES.to_vec(),
            note: "admin mode is opt-in per session: the per-session token is printed only to \
the local console, never stored, never logged and never served by any GET endpoint; only \
the allowlisted Gaia admin mutations and the REST API write routes accept it, and every \
other write stays refused. The Gaia admin mutations run the caretaker's own operations \
through the caretaker's guards.",
        }
    }
}

/// The Gaia caretaker settings the host resolved (flag > env > settings >
/// default): the audited `gaiaEnabled`, `gaiaStateDir`, `gaiaStorePath`,
/// `gaiaBatchSize`, `gaiaMaxStateBytes`, `gaiaAgentModel` and
/// `gaiaAgentBaseUrl` keys plus the flag-only action cap. `None` means "not
/// stated here": the engine's documented default decides.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GaiaSettings {
    /// The opt-in approval (`gaiaEnabled` / `RHIZOMA_GAIA_ENABLED`).
    pub enabled: bool,
    /// State directory (`gaiaStateDir`).
    pub state_dir: Option<PathBuf>,
    /// Conventional store path named by the printed scheduler line.
    pub store_path: Option<PathBuf>,
    /// Bounded window size (`gaiaBatchSize`).
    pub batch_size: Option<usize>,
    /// Mutating-action cap per cycle (flag only; no settings key ships).
    pub max_actions_per_run: Option<usize>,
    /// Total state-directory budget in bytes (`gaiaMaxStateBytes`).
    pub max_state_bytes: Option<u64>,
    /// Optional agent model identity (`gaiaAgentModel`).
    pub agent_model: Option<String>,
    /// Optional agent endpoint (`gaiaAgentBaseUrl`), validated, never a
    /// credential and never a client constructed inside the engine.
    pub agent_base_url: Option<String>,
}

impl GaiaSettings {
    /// Whether this session carries a caretaker at all: an opt-in approval or
    /// an explicit state directory. `false` keeps the read views on the
    /// honest unavailability and the admin mutations on the 503 refusal.
    #[must_use]
    pub fn is_configured(&self) -> bool {
        self.enabled || self.state_dir.is_some()
    }

    /// Sets the opt-in approval.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Sets the state directory.
    #[must_use]
    pub fn with_state_dir(mut self, state_dir: impl Into<PathBuf>) -> Self {
        self.state_dir = Some(state_dir.into());
        self
    }

    /// Sets the conventional store path.
    #[must_use]
    pub fn with_store_path(mut self, store_path: impl Into<PathBuf>) -> Self {
        self.store_path = Some(store_path.into());
        self
    }

    /// Sets the bounded window size.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Sets the mutating-action cap per cycle.
    #[must_use]
    pub fn with_max_actions_per_run(mut self, max_actions_per_run: usize) -> Self {
        self.max_actions_per_run = Some(max_actions_per_run);
        self
    }

    /// Sets the total state budget in bytes.
    #[must_use]
    pub fn with_max_state_bytes(mut self, max_state_bytes: u64) -> Self {
        self.max_state_bytes = Some(max_state_bytes);
        self
    }

    /// Sets the optional agent model identity.
    #[must_use]
    pub fn with_agent_model(mut self, agent_model: impl Into<String>) -> Self {
        self.agent_model = Some(agent_model.into());
        self
    }

    /// Sets the optional agent endpoint.
    #[must_use]
    pub fn with_agent_base_url(mut self, agent_base_url: impl Into<String>) -> Self {
        self.agent_base_url = Some(agent_base_url.into());
        self
    }

    /// Reads the audited `gaia*` keys of one settings document with their
    /// documented shapes: booleans, strings, positive integers. A wrong shape
    /// is a loud refusal naming the key, never a silent fall back to the
    /// default; an absent or `null` key means "not stated here".
    pub fn from_document(document: &Map<String, Value>) -> Result<Self, ServerError> {
        let mut settings = Self::default();
        if let Some(value) = document.get("gaiaEnabled") {
            match value {
                Value::Null => {}
                Value::Bool(enabled) => settings.enabled = *enabled,
                other => {
                    return Err(ServerError::Configuration(format!(
                        "settings key 'gaiaEnabled' must be bool, got {}",
                        json_type_name(other)
                    )));
                }
            }
        }
        for (key, slot) in [
            ("gaiaStateDir", 0_usize),
            ("gaiaStorePath", 1),
            ("gaiaAgentModel", 2),
            ("gaiaAgentBaseUrl", 3),
        ] {
            let Some(value) = document.get(key) else {
                continue;
            };
            match value {
                Value::Null => {}
                Value::String(text) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match slot {
                        0 => settings.state_dir = Some(PathBuf::from(trimmed)),
                        1 => settings.store_path = Some(PathBuf::from(trimmed)),
                        2 => settings.agent_model = Some(trimmed.to_string()),
                        _ => {
                            validate_agent_endpoint(trimmed, &format!("settings key '{key}'"))?;
                            settings.agent_base_url = Some(trimmed.to_string());
                        }
                    }
                }
                other => {
                    return Err(ServerError::Configuration(format!(
                        "settings key '{key}' must be string, got {}",
                        json_type_name(other)
                    )));
                }
            }
        }
        for (key, slot) in [("gaiaBatchSize", 0_usize), ("gaiaMaxStateBytes", 1)] {
            let Some(value) = document.get(key) else {
                continue;
            };
            match value {
                Value::Null => {}
                Value::Number(number) => {
                    let parsed = number.as_u64().filter(|value| *value >= 1);
                    let Some(parsed) = parsed else {
                        return Err(ServerError::Configuration(format!(
                            "settings key '{key}' must be a positive integer, got {number}"
                        )));
                    };
                    if slot == 0 {
                        settings.batch_size = Some(usize::try_from(parsed).map_err(|_| {
                            ServerError::Configuration(format!(
                                "settings key '{key}' must be a positive integer, got {number}"
                            ))
                        })?);
                    } else {
                        settings.max_state_bytes = Some(parsed);
                    }
                }
                other => {
                    return Err(ServerError::Configuration(format!(
                        "settings key '{key}' must be a positive integer, got {}",
                        render_json_value(other)
                    )));
                }
            }
        }
        Ok(settings)
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn render_json_value(value: &Value) -> String {
    match value {
        Value::String(text) => format!("'{text}'"),
        other => other.to_string(),
    }
}

/// Validates an http(s) endpoint that must never carry a credential: user
/// info in the URL is refused without echoing the rejected value.
pub fn validate_agent_endpoint(url: &str, origin: &str) -> Result<(), ServerError> {
    let trimmed = url.trim();
    let (scheme, rest) = trimmed.split_once("://").ok_or_else(|| {
        ServerError::Configuration(format!(
            "gaia agent endpoint ({origin}) must be an http(s) URL"
        ))
    })?;
    if !matches!(scheme, "http" | "https") {
        return Err(ServerError::Configuration(format!(
            "gaia agent endpoint ({origin}) must be an http(s) URL"
        )));
    }
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err(ServerError::Configuration(format!(
            "gaia agent endpoint ({origin}) must name a host"
        )));
    }
    if authority.contains('@') {
        return Err(ServerError::Configuration(format!(
            "gaia agent endpoint ({origin}) must not carry a credential"
        )));
    }
    Ok(())
}

/// Server facts the service layer discloses without touching transport state.
#[derive(Debug, Clone)]
pub struct ServerFacts {
    /// The validated loopback bind host.
    pub host: String,
    /// The admin-mode disclosure (never the token).
    pub admin: AdminReport,
}

/// One server session's configuration.
#[derive(Clone)]
pub struct ServerConfig {
    /// The canonical store path.
    pub store_path: PathBuf,
    /// The resolved settings snapshot; `None` resolves the typed defaults with
    /// `local_store_path` set to `store_path`.
    pub settings: Option<RhizomaSettings>,
    /// The bind host (loopback only, validated before any socket exists).
    pub host: String,
    /// The bind port (`0` lets the OS pick an ephemeral port).
    pub port: u16,
    /// Opt-in admin mode; never default.
    pub admin: bool,
    /// An explicit per-session admin token; `None` mints a random one when
    /// `admin` is on.
    pub admin_token: Option<String>,
    /// The local agent identity the server acts as.
    pub local_agent: AgentId,
    /// The backups directory listed by `/api/backups`; `None` resolves beside
    /// the store.
    pub backups_dir: Option<PathBuf>,
    /// Socket read timeout.
    pub read_timeout: Duration,
    /// Socket write timeout.
    pub write_timeout: Duration,
    /// The injected clock; `None` uses the system clock.
    pub clock: Option<Arc<dyn Clock>>,
    /// The resolved Gaia caretaker settings; the default carries no caretaker
    /// (the Studio read views report the honest unavailability and the admin
    /// mutations refuse with 503).
    pub gaia: GaiaSettings,
    /// The resolved host usage ledger settings; the default is off with no
    /// path, so the usage emission paths stay untouched unless the host
    /// configuration asks for the ledger.
    pub usage_ledger: UsageLedgerSettings,
}

impl ServerConfig {
    /// A read-only server configuration over `store_path` on the default
    /// loopback host and port.
    pub fn new(store_path: impl Into<PathBuf>) -> Self {
        Self {
            store_path: store_path.into(),
            settings: None,
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            admin: false,
            admin_token: None,
            local_agent: AgentId::new(DEFAULT_AGENT).expect("the default local agent id is valid"),
            backups_dir: None,
            read_timeout: DEFAULT_READ_TIMEOUT,
            write_timeout: DEFAULT_WRITE_TIMEOUT,
            clock: None,
            gaia: GaiaSettings::default(),
            usage_ledger: UsageLedgerSettings::default(),
        }
    }

    /// Sets the bind host (validated before binding).
    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = host.into();
        self
    }

    /// Sets the bind port.
    pub fn with_port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    /// Turns the opt-in admin mode on (or off).
    pub fn admin(mut self, admin: bool) -> Self {
        self.admin = admin;
        self
    }

    /// Sets an explicit per-session admin token (tests and hosts that print it).
    pub fn with_admin_token(mut self, token: impl Into<String>) -> Self {
        self.admin_token = Some(token.into());
        self
    }

    /// Sets the resolved settings snapshot.
    pub fn with_settings(mut self, settings: RhizomaSettings) -> Self {
        self.settings = Some(settings);
        self
    }

    /// Sets the local agent identity.
    pub fn with_local_agent(mut self, agent: AgentId) -> Self {
        self.local_agent = agent;
        self
    }

    /// Sets the backups directory.
    pub fn with_backups_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.backups_dir = Some(dir.into());
        self
    }

    /// Injects the clock (deterministic tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Sets the resolved Gaia caretaker settings.
    pub fn with_gaia(mut self, gaia: GaiaSettings) -> Self {
        self.gaia = gaia;
        self
    }

    /// Sets the resolved host usage ledger settings.
    pub fn with_usage_ledger(mut self, usage_ledger: UsageLedgerSettings) -> Self {
        self.usage_ledger = usage_ledger;
        self
    }

    /// Sets the socket read and write timeouts.
    pub fn with_timeouts(mut self, read: Duration, write: Duration) -> Self {
        self.read_timeout = read;
        self.write_timeout = write;
        self
    }

    /// The backups directory this server lists: the explicit one, else
    /// `backups/` beside the store file.
    pub fn resolved_backups_dir(&self) -> PathBuf {
        if let Some(dir) = &self.backups_dir {
            return dir.clone();
        }
        let parent = self
            .store_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        parent.join("backups")
    }
}

/// A fresh per-session random admin token (URL-safe base64, 32 random bytes).
///
/// Entropy comes from `/dev/urandom` where available with a `RandomState`
/// fallback; the token is never stored, never logged and never served by any
/// GET endpoint.
pub fn new_admin_token() -> String {
    let mut bytes = [0_u8; 32];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut file| {
            use std::io::Read;
            file.read_exact(&mut bytes)
        })
        .is_ok();
    if !filled {
        fallback_entropy(&mut bytes);
    }
    base64_url_no_pad(&bytes)
}

fn fallback_entropy(bytes: &mut [u8; 32]) {
    use std::hash::{BuildHasher, Hasher};
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    for (index, chunk) in bytes.chunks_mut(8).enumerate() {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_usize(index);
        hasher.write_u128(nanos);
        hasher.write_u32(std::process::id());
        let value = hasher.finish().to_le_bytes();
        for (slot, byte) in chunk.iter_mut().enumerate() {
            *byte = value[slot % 8];
        }
    }
}

fn base64_url_no_pad(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied().unwrap_or(0);
        let third = chunk.get(2).copied().unwrap_or(0);
        out.push(ALPHABET[(first >> 2) as usize] as char);
        out.push(ALPHABET[(((first & 0b11) << 4) | (second >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(((second & 0b1111) << 2) | (third >> 6)) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(third & 0b11_1111) as usize] as char);
        }
    }
    out
}
