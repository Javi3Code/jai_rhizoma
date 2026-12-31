//! Provider configuration, local-only guard and credential rules (ADR-009),
//! audited against `src/rhizoma/core/provider_config.py` + `providers.py`.

use std::collections::BTreeMap;
use std::time::Duration;

use rhizoma_ai::{
    CapabilityKind, EmbedRequest, Embedder, LoopbackProvider, ProviderConfig, ProviderError,
    ProviderKind, RerankRequest, Reranker, is_loopback_endpoint,
};
use rhizoma_domain::{Env, RhizomaSettings};

struct MapEnv(BTreeMap<String, String>);

impl MapEnv {
    fn empty() -> Self {
        Self(BTreeMap::new())
    }

    fn new(pairs: &[(&str, &str)]) -> Self {
        Self(
            pairs
                .iter()
                .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
                .collect(),
        )
    }
}

impl Env for MapEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
}

#[test]
fn default_settings_resolve_to_a_keyless_loopback_config() {
    let config = ProviderConfig::from_settings(&RhizomaSettings::default(), &MapEnv::empty())
        .expect("the default local settings must resolve");

    assert_eq!(config.embed_base_url, "http://127.0.0.1:8082/v1");
    assert_eq!(config.rerank_base_url, "http://127.0.0.1:8082/v1");
    assert_eq!(config.embed_model, "qwen3-embedding");
    assert_eq!(config.rerank_model, "rerank");
    assert_eq!(config.timeout, Duration::from_secs(30));
    assert_eq!(config.max_retries, 2);
    assert_eq!(config.max_retry_wait, Duration::from_secs(5));
    assert!(config.local_only);
    assert_eq!(config.embed_api_key, None);
    assert_eq!(config.rerank_api_key, None);
    assert!(config.embed_is_available());
    assert!(config.rerank_is_available());

    let capabilities = config.capabilities();
    assert_eq!(capabilities.embedder, Some(ProviderKind::LoopbackHttp));
    assert_eq!(capabilities.reranker, Some(ProviderKind::LoopbackHttp));
    assert_eq!(capabilities.generation, None);
    assert_eq!(capabilities.entity_extractor, None);
    assert!(capabilities.local_only);
}

#[test]
fn is_loopback_endpoint_accepts_only_the_three_loopback_hosts() {
    for url in [
        "http://localhost:8082/v1",
        "http://127.0.0.1:8082/v1",
        "http://[::1]:8082/v1",
        "https://LOCALHOST/v1",
    ] {
        assert!(
            is_loopback_endpoint(url),
            "{url} must be a loopback endpoint"
        );
    }
    for url in [
        "",
        "localhost:8082",
        "api.nan.builders",
        "http://localhost.evil.example/v1",
        "http://127.0.0.2:8082/v1",
        "http://0.0.0.0:8082/v1",
        "http://[::2]:8082/v1",
        "https://api.nan.builders/v1",
    ] {
        assert!(
            !is_loopback_endpoint(url),
            "{url} must not be classified as loopback"
        );
    }
}

#[test]
fn local_only_guard_refuses_a_remote_endpoint_with_the_audited_message() {
    let settings = RhizomaSettings {
        local_only: true,
        embed_base_url: Some("https://api.nan.builders/v1".to_string()),
        ..RhizomaSettings::default()
    };

    let error = ProviderConfig::from_settings(&settings, &MapEnv::empty())
        .expect_err("local-only mode must refuse a remote embed endpoint");
    assert_eq!(
        error.to_string(),
        "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint for embed: \
         embed_base_url is 'https://api.nan.builders/v1' (resolved from the settings chain); \
         local-only mode accepts only localhost, 127.0.0.1 or ::1. Set RHIZOMA_EMBED_BASE_URL \
         to a loopback endpoint, or unset RHIZOMA_LOCAL_ONLY."
    );
    assert_eq!(error.capability(), CapabilityKind::Embed);
    assert_eq!(
        error.degraded_reason(),
        rhizoma_domain::DegradedReason::ProviderError
    );
}

#[test]
fn local_only_guard_reports_both_offending_capabilities_joined_by_a_space() {
    let settings = RhizomaSettings {
        local_only: true,
        embed_base_url: Some("https://api.nan.builders/v1".to_string()),
        rerank_base_url: Some("http://10.0.0.5:8082/v1".to_string()),
        ..RhizomaSettings::default()
    };

    let error = ProviderConfig::from_settings(&settings, &MapEnv::empty())
        .expect_err("local-only mode must refuse both remote endpoints");
    let message = error.to_string();
    assert!(
        message.contains(
            "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint for embed: \
             embed_base_url is 'https://api.nan.builders/v1'"
        ),
        "the embed violation must be named, got: {message}"
    );
    assert!(
        message.contains(
            "requires a loopback endpoint for rerank: rerank_base_url is 'http://10.0.0.5:8082/v1' \
             (resolved from the settings chain); local-only mode accepts only localhost, \
             127.0.0.1 or ::1. Set RHIZOMA_RERANK_BASE_URL to a loopback endpoint, or unset \
             RHIZOMA_LOCAL_ONLY."
        ),
        "the rerank violation must be named, got: {message}"
    );
}

#[test]
fn local_only_guard_is_enforced_at_the_provider_construction_boundary() {
    let mut config = ProviderConfig::default_local();
    config.local_only = true;
    config.embed_base_url = "https://api.nan.builders/v1".to_string();

    let error = LoopbackProvider::from_config(config)
        .expect_err("an injected config must be validated at construction");
    assert_eq!(
        error.to_string(),
        "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint for embed: \
         embed_base_url is 'https://api.nan.builders/v1' (stated in the ProviderConfig); \
         local-only mode accepts only localhost, 127.0.0.1 or ::1. Set RHIZOMA_EMBED_BASE_URL \
         to a loopback endpoint, or unset RHIZOMA_LOCAL_ONLY."
    );
}

#[test]
fn remote_endpoint_without_a_credential_is_refused_loudly_per_capability() {
    let settings = RhizomaSettings {
        local_only: false,
        embed_base_url: Some("https://api.nan.builders/v1".to_string()),
        rerank_base_url: Some("https://api.nan.builders/v1".to_string()),
        ..RhizomaSettings::default()
    };

    let config = ProviderConfig::from_settings(&settings, &MapEnv::empty())
        .expect("with the guard off a remote endpoint resolves");
    assert!(!config.embed_is_available());
    assert!(!config.rerank_is_available());
    let capabilities = config.capabilities();
    assert_eq!(capabilities.embedder, None);
    assert_eq!(capabilities.reranker, None);

    let provider = LoopbackProvider::from_config(config).expect("guard is off");
    assert!(!provider.is_available());

    let embed_error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("a remote keyless embed call must be refused");
    assert_eq!(
        embed_error.to_string(),
        "no credential for embed: set RHIZOMA_EMBED_API_KEY \
         (legacy: JAI_CTX_EMBED_API_KEY or NAN_EMBED_API_KEY or NAN_API_KEY)"
    );

    let rerank_error = provider
        .rerank(&RerankRequest::new("q", vec!["d".to_string()]))
        .expect_err("a remote keyless rerank call must be refused");
    assert_eq!(
        rerank_error.to_string(),
        "no credential for rerank: set RHIZOMA_RERANK_API_KEY \
         (legacy: JAI_CTX_RERANK_API_KEY or NAN_RERANK_API_KEY or NAN_API_KEY)"
    );
}

#[test]
fn a_stated_credential_makes_a_remote_endpoint_available_and_is_never_rendered() {
    let env = MapEnv::new(&[("NAN_API_KEY", "sk-secret-value")]);
    let settings = RhizomaSettings {
        local_only: false,
        embed_base_url: Some("https://api.nan.builders/v1".to_string()),
        rerank_base_url: Some("https://api.nan.builders/v1".to_string()),
        ..RhizomaSettings::default()
    };

    let config = ProviderConfig::from_settings(&settings, &env).expect("remote with key resolves");
    assert_eq!(config.embed_api_key.as_deref(), Some("sk-secret-value"));
    assert_eq!(config.rerank_api_key.as_deref(), Some("sk-secret-value"));
    assert!(config.embed_is_available());
    assert!(config.rerank_is_available());
    assert_eq!(
        config.capabilities().embedder,
        Some(ProviderKind::RemoteHttp)
    );

    let rendered = format!("{config:?}");
    assert!(
        !rendered.contains("sk-secret-value"),
        "a key is never rendered"
    );
    assert!(rendered.contains("***"));
    assert!(!config.fingerprint().contains("sk-secret-value"));
    assert!(!config.rerank_fingerprint().contains("sk-secret-value"));
    assert_eq!(
        config.fingerprint(),
        "loopback:qwen3-embedding:https://api.nan.builders/v1"
    );
    assert_eq!(
        config.rerank_fingerprint(),
        "loopback:rerank:https://api.nan.builders/v1"
    );
}

#[test]
fn credential_chain_prefers_the_rhizoma_head_and_treats_blank_as_unset() {
    let env = MapEnv::new(&[
        ("RHIZOMA_EMBED_API_KEY", "   "),
        ("JAI_CTX_EMBED_API_KEY", "sk-jai"),
        ("NAN_EMBED_API_KEY", "sk-nan"),
        ("NAN_API_KEY", "sk-shared"),
        ("RHIZOMA_RERANK_API_KEY", "sk-rerank-head"),
    ]);
    let config = ProviderConfig::from_settings(&RhizomaSettings::default(), &env)
        .expect("loopback default resolves with keys");
    assert_eq!(config.embed_api_key.as_deref(), Some("sk-jai"));
    assert_eq!(config.rerank_api_key.as_deref(), Some("sk-rerank-head"));
}

#[test]
fn timeout_and_retry_policy_resolve_from_the_audited_chains() {
    let env = MapEnv::new(&[
        ("RHIZOMA_TIMEOUT", "2.5"),
        ("NAN_MAX_RETRIES", "3"),
        ("JAI_CTX_MAX_RETRY_WAIT", "1.5"),
    ]);
    let config = ProviderConfig::from_settings(&RhizomaSettings::default(), &env)
        .expect("numeric settings parse");
    assert_eq!(config.timeout, Duration::from_millis(2_500));
    assert_eq!(config.max_retries, 3);
    assert_eq!(config.max_retry_wait, Duration::from_millis(1_500));

    let negative = MapEnv::new(&[("NAN_MAX_RETRIES", "-1")]);
    let config = ProviderConfig::from_settings(&RhizomaSettings::default(), &negative)
        .expect("a negative retry count behaves as zero retries");
    assert_eq!(config.max_retries, 0);
}

#[test]
fn a_malformed_numeric_setting_is_loud_and_names_the_variable() {
    let env = MapEnv::new(&[("RHIZOMA_TIMEOUT", "soon")]);
    let error = ProviderConfig::from_settings(&RhizomaSettings::default(), &env)
        .expect_err("a non-numeric timeout must be refused loudly");
    assert_eq!(
        error.to_string(),
        "RHIZOMA_TIMEOUT must be a number, got 'soon'"
    );
    assert_eq!(error.capability(), CapabilityKind::Embed);

    let env = MapEnv::new(&[("NAN_MAX_RETRIES", "many")]);
    let error = ProviderConfig::from_settings(&RhizomaSettings::default(), &env)
        .expect_err("a non-integer retry count must be refused loudly");
    assert_eq!(
        error.to_string(),
        "NAN_MAX_RETRIES must be an integer, got 'many'"
    );

    let env = MapEnv::new(&[("RHIZOMA_TIMEOUT", "-1")]);
    let error = ProviderConfig::from_settings(&RhizomaSettings::default(), &env)
        .expect_err("a negative timeout must be refused");
    assert_eq!(
        error.to_string(),
        "RHIZOMA_TIMEOUT must be a positive number, got '-1'"
    );
}

#[test]
fn provider_kind_names_the_four_tiers_of_adr009() {
    assert_eq!(ProviderKind::Deterministic.as_str(), "deterministic");
    assert_eq!(ProviderKind::LoopbackHttp.as_str(), "loopback_http");
    assert_eq!(ProviderKind::LocalInProcess.as_str(), "local_in_process");
    assert_eq!(ProviderKind::RemoteHttp.as_str(), "remote_http");
    assert_eq!(ProviderKind::ALL.len(), 4);
}

#[test]
fn error_capability_and_retryability_follow_the_documented_policy() {
    let timeout = ProviderError::Timeout {
        capability: CapabilityKind::Rerank,
        after_ms: 10,
        detail: "read".to_string(),
    };
    assert_eq!(timeout.capability(), CapabilityKind::Rerank);
    assert!(!timeout.is_retryable());

    let throttled = ProviderError::Status {
        capability: CapabilityKind::Embed,
        status: 429,
        detail: String::new(),
    };
    assert!(throttled.is_retryable());

    let server_error = ProviderError::Status {
        capability: CapabilityKind::Embed,
        status: 503,
        detail: String::new(),
    };
    assert!(server_error.is_retryable());

    let client_error = ProviderError::Status {
        capability: CapabilityKind::Embed,
        status: 400,
        detail: String::new(),
    };
    assert!(!client_error.is_retryable());
}

#[test]
fn four_seconds_is_opt_in_and_the_settings_default_preserves_slow_embeddings() {
    let settings = RhizomaSettings::default();
    let provider = LoopbackProvider::from_settings(&settings, &MapEnv::empty()).unwrap();
    assert_eq!(provider.embed_timeout(), Duration::from_secs(30));
    assert_eq!(provider.config().timeout, Duration::from_secs(30));
    for key in ["RHIZOMA_TIMEOUT", "JAI_CTX_TIMEOUT", "NAN_TIMEOUT"] {
        let short =
            LoopbackProvider::from_settings(&settings, &MapEnv::new(&[(key, "4")])).unwrap();
        assert_eq!(short.embed_timeout(), Duration::from_secs(4));
        let provider =
            LoopbackProvider::from_settings(&settings, &MapEnv::new(&[(key, "30")])).unwrap();
        assert_eq!(provider.embed_timeout(), Duration::from_secs(30));
    }
}

#[test]
fn timeout_provenance_uses_the_same_read_as_the_value() {
    struct ChangingEnv(std::sync::atomic::AtomicBool);
    impl Env for ChangingEnv {
        fn get(&self, key: &str) -> Option<String> {
            (key == "RHIZOMA_TIMEOUT" && !self.0.swap(true, std::sync::atomic::Ordering::SeqCst))
                .then(|| "7".to_owned())
        }
    }
    let provider =
        LoopbackProvider::from_settings(&RhizomaSettings::default(), &ChangingEnv(false.into()))
            .unwrap();
    assert_eq!(provider.embed_timeout(), Duration::from_secs(7));
}
