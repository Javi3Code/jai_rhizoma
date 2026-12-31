//! Provider configuration, the local-only guard and the keyless-loopback
//! contract (ADR-009; audited against `src/rhizoma/core/provider_config.py`
//! and `src/rhizoma/core/providers.py`).
//!
//! Two rules are enforced here, in one place, for every client build path:
//!
//! * **Local-only guard.** While [`RhizomaSettings::local_only`] is on, any
//!   configured embed or rerank endpoint that is not loopback is refused with
//!   the audited `local_only_rejection` sentence, naming the capability, the
//!   offending URL and the variable to fix. The same check runs at the
//!   construction boundary, so an injected [`ProviderConfig`] cannot bypass it.
//! * **Credential rule, per capability.** A stated key always rides along; a
//!   keyless call is allowed only against a loopback endpoint (the local
//!   inference server serves embeddings and reranking with no key) and then
//!   sends no `Authorization` header at all; a remote endpoint without a key is
//!   refused loudly with the audited `missing_credential_message` wording.
//!
//! A credential is never rendered: [`ProviderConfig`]'s `Debug` output masks
//! every key and neither fingerprint contains one. Blank environment values are
//! "not set" and fall through to the next link of the chain. Keys are read
//! from the process environment only, never from a settings file.

use std::fmt;
use std::time::Duration;

use rhizoma_domain::{Env, RhizomaSettings};

use crate::error::{ProviderError, ProviderResult};
use crate::types::{CapabilityKind, ProviderKind};

/// The shipped default endpoint of the loopback tier (the local inference
/// server). The Rust default path is local-first; a remote endpoint is opt-in
/// and needs a credential.
pub const DEFAULT_LOOPBACK_BASE_URL: &str = "http://127.0.0.1:8082/v1";

/// Default embedding model identifier (the audited `DEFAULT_EMBED_MODEL`).
pub const DEFAULT_EMBED_MODEL: &str = "qwen3-embedding";

/// Default rerank model identifier (the audited `DEFAULT_RERANK_MODEL`).
pub const DEFAULT_RERANK_MODEL: &str = "rerank";

/// Default call timeout in seconds (the audited `DEFAULT_TIMEOUT`).
pub const DEFAULT_TIMEOUT_SECONDS: f64 = 30.0;

/// A four-second cutoff discarded valid slow loopback responses. Preserve
/// the historical thirty-second default until an explicit timeout is set.
pub const DEFAULT_EMBED_TIMEOUT: Duration = Duration::from_secs(30);

/// Default bounded retry count (the audited `DEFAULT_MAX_RETRIES`).
pub const DEFAULT_MAX_RETRIES: u32 = 2;

/// Default cap on one retry wait in seconds (the audited `DEFAULT_MAX_RETRY_WAIT`).
pub const DEFAULT_MAX_RETRY_WAIT_SECONDS: f64 = 5.0;

/// The local-only guard variable named in the audited refusal sentence.
pub const LOCAL_ONLY_ENV: &str = "RHIZOMA_LOCAL_ONLY";

/// The only hosts local-only mode accepts (the audited `LOOPBACK_HOSTS`).
pub const LOOPBACK_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

/// Embed credential chain, most specific first.
pub const EMBED_API_KEY_ENV_CHAIN: [&str; 4] = [
    "RHIZOMA_EMBED_API_KEY",
    "JAI_CTX_EMBED_API_KEY",
    "NAN_EMBED_API_KEY",
    "NAN_API_KEY",
];

/// Rerank credential chain, most specific first.
pub const RERANK_API_KEY_ENV_CHAIN: [&str; 4] = [
    "RHIZOMA_RERANK_API_KEY",
    "JAI_CTX_RERANK_API_KEY",
    "NAN_RERANK_API_KEY",
    "NAN_API_KEY",
];

/// Timeout chain in seconds.
pub const TIMEOUT_ENV_CHAIN: [&str; 3] = ["RHIZOMA_TIMEOUT", "JAI_CTX_TIMEOUT", "NAN_TIMEOUT"];

/// Retry-count chain.
pub const MAX_RETRIES_ENV_CHAIN: [&str; 3] = [
    "RHIZOMA_MAX_RETRIES",
    "JAI_CTX_MAX_RETRIES",
    "NAN_MAX_RETRIES",
];

/// Retry-wait cap chain in seconds.
pub const MAX_RETRY_WAIT_ENV_CHAIN: [&str; 3] = [
    "RHIZOMA_MAX_RETRY_WAIT",
    "JAI_CTX_MAX_RETRY_WAIT",
    "NAN_MAX_RETRY_WAIT",
];

/// The provider label every fingerprint starts with.
pub const PROVIDER_NAME: &str = "loopback";

/// The origin named in the resolution-path local-only refusal.
const ORIGIN_SETTINGS: &str = "resolved from the settings chain";

/// The origin named in the construction-boundary local-only refusal.
const ORIGIN_INJECTED: &str = "stated in the ProviderConfig";

/// The host part of `url`, lowercased, or `None` when `url` does not carry an
/// authority (`scheme://authority...`). Userinfo and port are stripped the way
/// `urllib.parse.urlparse` reports `hostname`; the bracketed IPv6 form is
/// reported without brackets.
#[must_use]
pub fn endpoint_host(url: &str) -> Option<String> {
    let (_scheme, rest) = url.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let host_port = match authority.rsplit_once('@') {
        Some((_userinfo, host_port)) => host_port,
        None => authority,
    };
    if host_port.is_empty() {
        return None;
    }
    if let Some(rest) = host_port.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        if host.is_empty() {
            return None;
        }
        return Some(host.to_ascii_lowercase());
    }
    let host = host_port.split(':').next()?;
    if host.is_empty() {
        return None;
    }
    Some(host.to_ascii_lowercase())
}

/// Whether `url` names a loopback endpoint: `localhost`, `127.0.0.1` or `::1`
/// (the bracketed IPv6 form included). Deliberately narrow, exactly like the
/// audited `is_local_endpoint`: empty and relative values, malformed URLs and
/// hosts that merely look like loopback (`localhost.evil.example`, `127.0.0.2`,
/// `0.0.0.0`) are false.
#[must_use]
pub fn is_loopback_endpoint(url: &str) -> bool {
    endpoint_host(url).is_some_and(|host| LOOPBACK_HOSTS.contains(&host.as_str()))
}

/// The provider tier that serves `url`: loopback HTTP for a loopback endpoint,
/// remote HTTP otherwise.
#[must_use]
pub fn provider_kind_for_endpoint(url: &str) -> ProviderKind {
    if is_loopback_endpoint(url) {
        ProviderKind::LoopbackHttp
    } else {
        ProviderKind::RemoteHttp
    }
}

/// One resolved configuration, for both capabilities (the audited
/// `ProviderConfig` field set plus the local-only flag the settings carry).
#[derive(Clone, PartialEq, Eq)]
pub struct ProviderConfig {
    /// Embed endpoint, trailing slash normalised away.
    pub embed_base_url: String,
    /// Embed model identifier.
    pub embed_model: String,
    /// Embed credential, read from the environment only.
    pub embed_api_key: Option<String>,
    /// Rerank endpoint, trailing slash normalised away.
    pub rerank_base_url: String,
    /// Rerank model identifier.
    pub rerank_model: String,
    /// Rerank credential, read from the environment only.
    pub rerank_api_key: Option<String>,
    /// Per-call timeout.
    pub timeout: Duration,
    /// Bounded retry count for transient HTTP statuses.
    pub max_retries: u32,
    /// Cap on one retry wait.
    pub max_retry_wait: Duration,
    /// Local-only guard state.
    pub local_only: bool,
}

impl ProviderConfig {
    /// The shipped local-first configuration: loopback endpoints, no
    /// credentials, the audited timeouts and the local-only guard on.
    #[must_use]
    pub fn default_local() -> Self {
        Self {
            embed_base_url: DEFAULT_LOOPBACK_BASE_URL.to_string(),
            embed_model: DEFAULT_EMBED_MODEL.to_string(),
            embed_api_key: None,
            rerank_base_url: DEFAULT_LOOPBACK_BASE_URL.to_string(),
            rerank_model: DEFAULT_RERANK_MODEL.to_string(),
            rerank_api_key: None,
            timeout: Duration::from_secs_f64(DEFAULT_TIMEOUT_SECONDS),
            max_retries: DEFAULT_MAX_RETRIES,
            max_retry_wait: Duration::from_secs_f64(DEFAULT_MAX_RETRY_WAIT_SECONDS),
            local_only: true,
        }
    }

    /// Resolves the configuration from the typed settings and the environment.
    ///
    /// Endpoints and models come from [`RhizomaSettings`] (which already
    /// applies the `RHIZOMA_*` > `JAI_CTX_*` > `NAN_*` > settings > default
    /// chain); credentials, the timeout and the retry policy come from the
    /// environment, keys only ever from there. The local-only guard is enforced
    /// on the resolved endpoints before the configuration is returned.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::LocalOnlyViolation`] when the guard is on and an
    /// endpoint is not loopback, and [`ProviderError::InvalidSetting`] when a
    /// numeric environment literal cannot be parsed (loudly, naming the
    /// variable — never a silent default).
    pub fn from_settings(settings: &RhizomaSettings, env: &dyn Env) -> ProviderResult<Self> {
        Self::resolve_timeouts(settings, env).map(|(config, _)| config)
    }

    /// Keep the explicit timeout and its provenance in one environment snapshot.
    pub(crate) fn resolve_timeouts(
        settings: &RhizomaSettings,
        env: &dyn Env,
    ) -> ProviderResult<(Self, Duration)> {
        let explicit = first_env_entry(env, &TIMEOUT_ENV_CHAIN);
        let overridden = explicit.is_some();
        let embed_base_url = normalise_base_url(
            settings
                .embed_base_url
                .clone()
                .unwrap_or_else(|| DEFAULT_LOOPBACK_BASE_URL.to_string()),
        );
        let rerank_base_url = normalise_base_url(
            settings
                .rerank_base_url
                .clone()
                .unwrap_or_else(|| DEFAULT_LOOPBACK_BASE_URL.to_string()),
        );
        let config = Self {
            embed_base_url,
            embed_model: settings
                .embed_model
                .clone()
                .unwrap_or_else(|| DEFAULT_EMBED_MODEL.to_string()),
            embed_api_key: first_env_value(env, &EMBED_API_KEY_ENV_CHAIN),
            rerank_base_url,
            rerank_model: settings
                .rerank_model
                .clone()
                .unwrap_or_else(|| DEFAULT_RERANK_MODEL.to_string()),
            rerank_api_key: first_env_value(env, &RERANK_API_KEY_ENV_CHAIN),
            timeout: parse_seconds(
                explicit,
                Duration::from_secs_f64(DEFAULT_TIMEOUT_SECONDS),
                false,
            )?,
            max_retries: parse_retries(env, &MAX_RETRIES_ENV_CHAIN)?,
            max_retry_wait: parse_seconds(
                first_env_entry(env, &MAX_RETRY_WAIT_ENV_CHAIN),
                Duration::from_secs_f64(DEFAULT_MAX_RETRY_WAIT_SECONDS),
                true,
            )?,
            local_only: settings.local_only,
        };
        config.validate()?;
        let embed_timeout = if overridden {
            config.timeout
        } else {
            DEFAULT_EMBED_TIMEOUT
        };
        Ok((config, embed_timeout))
    }

    /// The local-only guard over the resolved endpoints. A no-op with the guard
    /// off; with it on every non-loopback endpoint is refused, in capability
    /// order, joined into the audited refusal sentence.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::LocalOnlyViolation`] naming every refused
    /// endpoint.
    pub fn validate(&self) -> ProviderResult<()> {
        self.validate_with_origin(ORIGIN_SETTINGS)
    }

    /// The construction-boundary guard: a directly built [`ProviderConfig`]
    /// never passes through [`ProviderConfig::from_settings`], so client
    /// constructors run it before a client can exist.
    pub(crate) fn validate_as_injected(&self) -> ProviderResult<()> {
        self.validate_with_origin(ORIGIN_INJECTED)
    }

    fn validate_with_origin(&self, origin: &'static str) -> ProviderResult<()> {
        if !self.local_only {
            return Ok(());
        }
        let mut violations: Vec<(CapabilityKind, String)> = Vec::new();
        for (capability, field, url, setting) in [
            (
                CapabilityKind::Embed,
                "embed_base_url",
                self.embed_base_url.as_str(),
                "RHIZOMA_EMBED_BASE_URL",
            ),
            (
                CapabilityKind::Rerank,
                "rerank_base_url",
                self.rerank_base_url.as_str(),
                "RHIZOMA_RERANK_BASE_URL",
            ),
        ] {
            if is_loopback_endpoint(url) {
                continue;
            }
            violations.push((
                capability,
                format!(
                    "local-only mode ({LOCAL_ONLY_ENV}) requires a loopback endpoint for \
                     {capability}: {field} is '{url}' ({origin}); local-only mode accepts only \
                     localhost, 127.0.0.1 or ::1. Set {setting} to a loopback endpoint, or unset \
                     {LOCAL_ONLY_ENV}."
                ),
            ));
        }
        let Some((first_capability, _)) = violations.first() else {
            return Ok(());
        };
        let capability = *first_capability;
        let message = violations
            .into_iter()
            .map(|(_, message)| message)
            .collect::<Vec<_>>()
            .join(" ");
        Err(ProviderError::LocalOnlyViolation {
            capability,
            message,
        })
    }

    /// Whether the embed capability can be used right now: a stated credential
    /// or a loopback endpoint (the audited `NaNProvider.is_available`). Cheap
    /// and offline: it never performs a network probe.
    #[must_use]
    pub fn embed_is_available(&self) -> bool {
        self.embed_api_key.is_some() || is_loopback_endpoint(&self.embed_base_url)
    }

    /// Whether the rerank capability can be used right now, by the same rule.
    #[must_use]
    pub fn rerank_is_available(&self) -> bool {
        self.rerank_api_key.is_some() || is_loopback_endpoint(&self.rerank_base_url)
    }

    /// The capability snapshot resolved once and passed as a value (ADR-009).
    #[must_use]
    pub fn capabilities(&self) -> Capabilities {
        Capabilities {
            embedder: self
                .embed_is_available()
                .then(|| provider_kind_for_endpoint(&self.embed_base_url)),
            reranker: self
                .rerank_is_available()
                .then(|| provider_kind_for_endpoint(&self.rerank_base_url)),
            generation: None,
            entity_extractor: None,
            local_only: self.local_only,
        }
    }

    /// Identity of the embedding function for content-addressed caching: the
    /// provider label, the embed model and the embed endpoint. The credential
    /// and the rerank settings are deliberately absent.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        format!(
            "{PROVIDER_NAME}:{}:{}",
            self.embed_model, self.embed_base_url
        )
    }

    /// Identity of the rerank function: the provider label, the rerank model
    /// and the rerank endpoint. Never the credential.
    #[must_use]
    pub fn rerank_fingerprint(&self) -> String {
        format!(
            "{PROVIDER_NAME}:{}:{}",
            self.rerank_model, self.rerank_base_url
        )
    }
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self::default_local()
    }
}

impl fmt::Debug for ProviderConfig {
    /// The redacted form: there is no rendering that prints a key.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn masked(value: &Option<String>) -> &'static str {
            if value.is_some() { "***" } else { "None" }
        }
        formatter
            .debug_struct("ProviderConfig")
            .field("embed_base_url", &self.embed_base_url)
            .field("embed_model", &self.embed_model)
            .field("embed_api_key", &masked(&self.embed_api_key))
            .field("rerank_base_url", &self.rerank_base_url)
            .field("rerank_model", &self.rerank_model)
            .field("rerank_api_key", &masked(&self.rerank_api_key))
            .field("timeout", &self.timeout)
            .field("max_retries", &self.max_retries)
            .field("max_retry_wait", &self.max_retry_wait)
            .field("local_only", &self.local_only)
            .finish()
    }
}

/// The capability snapshot of ADR-009: one provider tier per capability (or
/// `None` when absent) and the local-only guard state. A pruned capability is
/// what lets a retrieval plan record its closed reason instead of failing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Tier of the embedding provider, when one can be used.
    pub embedder: Option<ProviderKind>,
    /// Tier of the rerank provider, when one can be used.
    pub reranker: Option<ProviderKind>,
    /// Tier of the generation provider (none in FASE 3).
    pub generation: Option<ProviderKind>,
    /// Tier of the entity extractor (none in FASE 3).
    pub entity_extractor: Option<ProviderKind>,
    /// Local-only guard state.
    pub local_only: bool,
}

impl Capabilities {
    /// The deterministic keyword floor: no provider at all, which is always a
    /// valid snapshot and must always answer.
    #[must_use]
    pub fn keyword_only() -> Self {
        Self {
            embedder: None,
            reranker: None,
            generation: None,
            entity_extractor: None,
            local_only: true,
        }
    }

    /// Whether every capability is absent (the keyword path answers alone).
    #[must_use]
    pub fn is_keyword_only(&self) -> bool {
        self.embedder.is_none()
            && self.reranker.is_none()
            && self.generation.is_none()
            && self.entity_extractor.is_none()
    }
}

fn normalise_base_url(url: String) -> String {
    url.trim().trim_end_matches('/').to_string()
}

/// The first non-blank value of `chain` in `env`.
fn first_env_value(env: &dyn Env, chain: &[&str]) -> Option<String> {
    first_env_entry(env, chain).map(|(_key, value)| value)
}

/// The first non-blank `(name, value)` of `chain` in `env` — the name is the
/// variable to fix when the value is later refused.
fn first_env_entry(env: &dyn Env, chain: &[&str]) -> Option<(String, String)> {
    for key in chain {
        if let Some(raw) = env.get(key) {
            let value = raw.trim();
            if !value.is_empty() {
                return Some(((*key).to_string(), value.to_string()));
            }
        }
    }
    None
}

/// A seconds literal, parsed loudly: a non-number names the variable as
/// "a number", a zero or negative value as "a positive number" (or
/// "a non-negative number" where zero is legal).
fn parse_seconds(
    entry: Option<(String, String)>,
    default: Duration,
    allow_zero: bool,
) -> ProviderResult<Duration> {
    let Some((key, raw)) = entry else {
        return Ok(default);
    };
    let Ok(value) = raw.parse::<f64>() else {
        return Err(ProviderError::InvalidSetting {
            key,
            value: raw,
            expected: "a number",
        });
    };
    let expected = if allow_zero {
        "a non-negative number"
    } else {
        "a positive number"
    };
    if !value.is_finite() || value < 0.0 || (!allow_zero && value == 0.0) {
        return Err(ProviderError::InvalidSetting {
            key,
            value: raw,
            expected,
        });
    }
    Duration::try_from_secs_f64(value).map_err(|_| ProviderError::InvalidSetting {
        key,
        value: raw,
        expected,
    })
}

/// A retry-count literal. A negative count behaves as zero retries, like the
/// audited `int()` resolution where `attempt >= max_retries` is immediately
/// true; anything that is not an integer is a loud refusal naming the variable.
fn parse_retries(env: &dyn Env, chain: &[&str]) -> ProviderResult<u32> {
    let Some((key, raw)) = first_env_entry(env, chain) else {
        return Ok(DEFAULT_MAX_RETRIES);
    };
    let Ok(value) = raw.parse::<i64>() else {
        return Err(ProviderError::InvalidSetting {
            key,
            value: raw,
            expected: "an integer",
        });
    };
    if value < 0 {
        return Ok(0);
    }
    Ok(u32::try_from(value).unwrap_or(u32::MAX))
}
