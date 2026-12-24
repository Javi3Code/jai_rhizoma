//! Server configuration, audited limits and the admin-session disclosure.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rhizoma_domain::{AgentId, Clock, RhizomaSettings};
use serde::Serialize;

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

/// The honest refusal of an admin mutation while the caretaker lands in FASE 5.
pub const GAIA_UNAVAILABLE_ADMIN_ERROR: &str =
    "the gaia caretaker is unavailable for this studio session; admin mutations refuse";

/// The honest unavailability reason of the Gaia read views in FASE 4.
pub const GAIA_UNAVAILABLE_REASON: &str =
    "the gaia caretaker lands in FASE 5 and is not available in this build; the gaia readout \
is unavailable";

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
            note: "admin mode is opt-in per session: the per-session token is printed only to \
the local console, never stored, never logged and never served by any GET endpoint; only \
the allowlisted Gaia admin mutations and the REST API write routes accept it, and every \
other write stays refused. The Gaia caretaker lands in FASE 5, so the Gaia admin \
mutations report unavailable in this build.",
        }
    }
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
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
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
