//! Behaviour tests for the audited configuration / environment resolution
//! chain (`rhizoma_domain::config`, FASE 1 / S1).

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use proptest::prelude::*;
use rhizoma_domain::config::{
    self, ConfigError, DiskFs, Env, Fs, ProcessEnv, RhizomaSettings, resolve_settings,
};

/// A test double for the process environment.
#[derive(Debug, Default, Clone)]
struct MapEnv {
    vars: BTreeMap<String, String>,
}

impl MapEnv {
    fn new() -> Self {
        Self::default()
    }

    fn set(mut self, key: &str, value: &str) -> Self {
        self.vars.insert(key.to_string(), value.to_string());
        self
    }
}

impl Env for MapEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.vars.get(key).cloned()
    }
}

/// A test double for the filesystem.
#[derive(Debug, Default, Clone)]
struct MemFs {
    files: BTreeMap<PathBuf, String>,
    home: Option<PathBuf>,
}

impl MemFs {
    fn new() -> Self {
        Self::default()
    }

    fn with_home(mut self, home: &str) -> Self {
        self.home = Some(PathBuf::from(home));
        self
    }

    fn file(mut self, path: &str, content: &str) -> Self {
        self.files.insert(PathBuf::from(path), content.to_string());
        self
    }
}

impl Fs for MemFs {
    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        self.files.get(path).cloned().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("no such file: {}", path.display()),
            )
        })
    }

    fn exists(&self, path: &Path) -> bool {
        self.files.contains_key(path)
    }

    fn home_dir(&self) -> Option<PathBuf> {
        self.home.clone()
    }
}

fn resolve(env: &MapEnv, fs: &MemFs, start_dir: &str) -> Result<RhizomaSettings, ConfigError> {
    resolve_settings(env, fs, Path::new(start_dir))
}

#[test]
fn defaults_are_the_typed_contract() {
    let settings = resolve(&MapEnv::new(), &MemFs::new(), "/repo").expect("defaults resolve");
    let mut expected_switches = BTreeMap::new();
    for tool in config::TOOL_ORDER {
        expected_switches.insert(tool.to_string(), true);
    }
    let expected = RhizomaSettings {
        local_only: true,
        local_store_path: None,
        embed_base_url: None,
        rerank_base_url: None,
        embed_model: None,
        rerank_model: None,
        keyword_index: false,
        engram_bound: false,
        ann: false,
        output_guardrail: false,
        adaptive_filter: false,
        anchor_links: false,
        model_placement: None,
        mode: None,
        gaia_enabled: false,
        gaia_store_path: None,
        gaia_state_dir: None,
        gaia_batch_size: None,
        gaia_max_state_bytes: None,
        gaia_agent_model: None,
        gaia_agent_base_url: None,
        tool_switches: expected_switches,
    };
    assert_eq!(settings, expected);
    assert_eq!(settings, RhizomaSettings::default());
}

#[test]
fn env_head_beats_every_lower_layer() {
    let env = MapEnv::new()
        .set("RHIZOMA_EMBED_MODEL", "head")
        .set("JAI_CTX_EMBED_MODEL", "jai-ctx")
        .set("NAN_EMBED_MODEL", "nan");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "workspace"}"#)
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"embedModel": "global"}"#,
        );
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("head"));
}

#[test]
fn legacy_jai_ctx_prefix_beats_nan_and_settings_layers() {
    let env = MapEnv::new()
        .set("JAI_CTX_EMBED_MODEL", "jai-ctx")
        .set("NAN_EMBED_MODEL", "nan");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "workspace"}"#)
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"embedModel": "global"}"#,
        );
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("jai-ctx"));
}

#[test]
fn legacy_nan_prefix_beats_settings_layers() {
    let env = MapEnv::new().set("NAN_EMBED_MODEL", "nan");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "workspace"}"#)
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"embedModel": "global"}"#,
        );
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("nan"));
}

#[test]
fn shared_nan_base_url_is_the_last_endpoint_fallback() {
    let env = MapEnv::new().set("NAN_BASE_URL", "http://127.0.0.1:9000/v1");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/repo/.rhizoma.json",
            r#"{"jaiEmbedBaseUrl": "http://workspace/v1", "jaiRerankBaseUrl": "http://workspace-rerank/v1"}"#,
        );

    // The environment layer outranks the workspace file, so the shared
    // `NAN_BASE_URL` fallback decides both endpoints while it is set.
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.embed_base_url.as_deref(),
        Some("http://127.0.0.1:9000/v1")
    );
    assert_eq!(
        settings.rerank_base_url.as_deref(),
        Some("http://127.0.0.1:9000/v1")
    );

    // Without the environment, the workspace endpoints apply.
    let workspace_only = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(
        workspace_only.embed_base_url.as_deref(),
        Some("http://workspace/v1")
    );
    assert_eq!(
        workspace_only.rerank_base_url.as_deref(),
        Some("http://workspace-rerank/v1")
    );

    // A capability-specific legacy variable beats the shared fallback.
    let specific = MapEnv::new()
        .set("NAN_BASE_URL", "http://shared/v1")
        .set("NAN_EMBED_BASE_URL", "http://embed/v1");
    let settings =
        resolve(&specific, &MemFs::new().with_home("/home/u"), "/repo").expect("resolves");
    assert_eq!(settings.embed_base_url.as_deref(), Some("http://embed/v1"));
    assert_eq!(
        settings.rerank_base_url.as_deref(),
        Some("http://shared/v1")
    );
}

#[test]
fn workspace_settings_beat_global_settings() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "workspace"}"#)
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"embedModel": "global"}"#,
        );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("workspace"));
}

#[test]
fn workspace_file_is_inherited_by_a_subdirectory() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "workspace"}"#);
    let settings = resolve(&MapEnv::new(), &fs, "/repo/a/b/c").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("workspace"));
}

#[test]
fn nearest_workspace_file_wins() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "outer"}"#)
        .file("/repo/a/.rhizoma.json", r#"{"embedModel": "inner"}"#);
    let settings = resolve(&MapEnv::new(), &fs, "/repo/a/b").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("inner"));
}

#[test]
fn global_chain_reads_the_first_existing_file() {
    let all = MemFs::new()
        .with_home("/home/u")
        .file("/home/u/.pi/agent/rhizoma.json", r#"{"embedModel": "new"}"#)
        .file(
            "/home/u/.pi/agent/jai-context-retrieval.json",
            r#"{"embedModel": "middle"}"#,
        )
        .file(
            "/home/u/.pi/agent/smart-retrieval.json",
            r#"{"embedModel": "oldest"}"#,
        );
    let settings = resolve(&MapEnv::new(), &all, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("new"));

    let legacy_first = MemFs::new()
        .with_home("/home/u")
        .file(
            "/home/u/.pi/agent/jai-context-retrieval.json",
            r#"{"embedModel": "middle"}"#,
        )
        .file(
            "/home/u/.pi/agent/smart-retrieval.json",
            r#"{"embedModel": "oldest"}"#,
        );
    let settings = resolve(&MapEnv::new(), &legacy_first, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("middle"));

    let oldest_only = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/smart-retrieval.json",
        r#"{"embedModel": "oldest"}"#,
    );
    let settings = resolve(&MapEnv::new(), &oldest_only, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("oldest"));
}

#[test]
fn settings_override_replaces_the_global_chain() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"embedModel": "chain"}"#,
        )
        .file("/etc/rhizoma.json", r#"{"embedModel": "override"}"#)
        .file("/etc/legacy.json", r#"{"embedModel": "legacy-override"}"#);

    let env = MapEnv::new().set("RHIZOMA_SETTINGS", "/etc/rhizoma.json");
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("override"));

    let both = env
        .clone()
        .set("SMART_RETRIEVAL_SETTINGS", "/etc/legacy.json");
    let settings = resolve(&both, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("override"));

    let legacy = MapEnv::new().set("SMART_RETRIEVAL_SETTINGS", "/etc/legacy.json");
    let settings = resolve(&legacy, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("legacy-override"));
}

#[test]
fn missing_override_path_is_absence_and_not_a_chain_fallback() {
    let fs = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/rhizoma.json",
        r#"{"embedModel": "chain"}"#,
    );
    let env = MapEnv::new().set("RHIZOMA_SETTINGS", "/etc/does-not-exist.json");
    let settings = resolve(&env, &fs, "/repo").expect("absence is not an error");
    assert_eq!(settings.embed_model, None);
}

#[test]
fn blank_env_values_are_absence_and_fall_through() {
    let env = MapEnv::new()
        .set("RHIZOMA_EMBED_MODEL", "   ")
        .set("JAI_CTX_EMBED_MODEL", "");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"embedModel": "workspace"}"#);
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("workspace"));

    let blank_knob = MapEnv::new().set("RHIZOMA_KEYWORD_INDEX", "  ");
    let settings = resolve(&blank_knob, &MemFs::new(), "/repo").expect("resolves");
    assert!(!settings.keyword_index);

    let blank_guard = MapEnv::new().set("RHIZOMA_LOCAL_ONLY", " ");
    let fs = MemFs::new().file("/repo/.rhizoma.json", r#"{"localOnly": false}"#);
    let settings = resolve(&blank_guard, &fs, "/repo").expect("resolves");
    assert!(!settings.local_only);
}

#[test]
fn literal_one_knobs_only_turn_on_for_the_exact_literal() {
    let env = MapEnv::new()
        .set("RHIZOMA_KEYWORD_INDEX", "1")
        .set("RHIZOMA_ENGRAM_BOUND", "1")
        .set("RHIZOMA_ANN", "1")
        .set("RHIZOMA_OUTPUT_GUARDRAIL", "1")
        .set("RHIZOMA_ADAPTIVE_FILTER", "1");
    let settings = resolve(&env, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.keyword_index);
    assert!(settings.engram_bound);
    assert!(settings.ann);
    assert!(settings.output_guardrail);
    assert!(settings.adaptive_filter);

    let padded = MapEnv::new().set("RHIZOMA_KEYWORD_INDEX", " 1 ");
    let settings = resolve(&padded, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.keyword_index);
}

#[test]
fn literal_one_knobs_refuse_any_other_non_empty_value() {
    let keys = [
        "RHIZOMA_LOCAL_ONLY",
        "JAI_CTX_LOCAL_ONLY",
        "RHIZOMA_KEYWORD_INDEX",
        "RHIZOMA_ENGRAM_BOUND",
        "RHIZOMA_ANN",
        "RHIZOMA_OUTPUT_GUARDRAIL",
        "RHIZOMA_ADAPTIVE_FILTER",
        "RHIZOMA_ENABLE_SMART_SEARCH",
        "JAI_CTX_ENABLE_FIND_RELATED",
    ];
    let values = ["yes", "true", "0", "on", "off", "2", "tru"];
    for key in keys {
        for value in values {
            let env = MapEnv::new().set(key, value);
            let err = resolve(&env, &MemFs::new(), "/repo")
                .expect_err("non-literal value must be a loud error");
            assert_eq!(
                err,
                ConfigError::InvalidLiteral {
                    key: key.to_string(),
                    value: value.to_string(),
                },
                "unexpected error for {key}={value}"
            );
            assert!(
                err.to_string().contains(key),
                "error text must name the key: {err}"
            );
        }
    }
}

#[test]
fn adaptive_filter_follows_the_literal_one_rule_and_the_settings_key() {
    // The knob is absent/off by default: the typed default is false.
    let settings = resolve(&MapEnv::new(), &MemFs::new(), "/repo").expect("resolves");
    assert!(!settings.adaptive_filter);

    // The exact literal (whitespace tolerated) turns it on.
    let on = MapEnv::new().set("RHIZOMA_ADAPTIVE_FILTER", " 1 ");
    let settings = resolve(&on, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.adaptive_filter);

    // A blank value is absence, not a decision: still off.
    let blank = MapEnv::new().set("RHIZOMA_ADAPTIVE_FILTER", "   ");
    let settings = resolve(&blank, &MemFs::new(), "/repo").expect("resolves");
    assert!(!settings.adaptive_filter);

    // Every other non-empty value is a loud refusal naming the key.
    for value in ["0", "true", "yes", "on", "2"] {
        let env = MapEnv::new().set("RHIZOMA_ADAPTIVE_FILTER", value);
        let err = resolve(&env, &MemFs::new(), "/repo")
            .expect_err("non-literal value must be a loud error");
        assert_eq!(
            err,
            ConfigError::InvalidLiteral {
                key: "RHIZOMA_ADAPTIVE_FILTER".to_string(),
                value: value.to_string(),
            },
            "unexpected error for RHIZOMA_ADAPTIVE_FILTER={value}"
        );
    }

    // With the environment absent, the settings-file key decides.
    let fs = MemFs::new().file("/repo/.rhizoma.json", r#"{"adaptiveFilter": true}"#);
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert!(settings.adaptive_filter);

    // A wrong-typed settings value is a loud refusal naming the path.
    let fs = MemFs::new().file("/repo/.rhizoma.json", r#"{"adaptiveFilter": "1"}"#);
    let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("wrong type must be loud");
    assert!(
        matches!(err, ConfigError::MalformedFile { .. }),
        "expected a malformed-file refusal: {err}"
    );
}

#[test]
fn anchor_links_follows_the_literal_one_rule_and_the_settings_key() {
    // The knob is absent/off by default: the typed default is false.
    let settings = resolve(&MapEnv::new(), &MemFs::new(), "/repo").expect("resolves");
    assert!(!settings.anchor_links);

    // The exact literal (whitespace tolerated) turns it on.
    let on = MapEnv::new().set("RHIZOMA_ANCHOR_LINKS", " 1 ");
    let settings = resolve(&on, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.anchor_links);

    // A blank value is absence, not a decision: still off.
    let blank = MapEnv::new().set("RHIZOMA_ANCHOR_LINKS", "   ");
    let settings = resolve(&blank, &MemFs::new(), "/repo").expect("resolves");
    assert!(!settings.anchor_links);

    // Every other non-empty value is a loud refusal naming the key.
    for value in ["0", "true", "yes", "on", "2"] {
        let env = MapEnv::new().set("RHIZOMA_ANCHOR_LINKS", value);
        let err = resolve(&env, &MemFs::new(), "/repo")
            .expect_err("non-literal value must be a loud error");
        assert_eq!(
            err,
            ConfigError::InvalidLiteral {
                key: "RHIZOMA_ANCHOR_LINKS".to_string(),
                value: value.to_string(),
            },
            "unexpected error for RHIZOMA_ANCHOR_LINKS={value}"
        );
    }

    // With the environment absent, the settings-file key decides.
    let fs = MemFs::new().file("/repo/.rhizoma.json", r#"{"anchorLinks": true}"#);
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert!(settings.anchor_links);

    // A wrong-typed settings value is a loud refusal naming the path.
    let fs = MemFs::new().file("/repo/.rhizoma.json", r#"{"anchorLinks": "1"}"#);
    let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("wrong type must be loud");
    assert!(
        matches!(err, ConfigError::MalformedFile { .. }),
        "expected a malformed-file refusal: {err}"
    );
}

#[test]
fn local_only_comes_from_env_legacy_prefix_and_settings() {
    let env = MapEnv::new().set("JAI_CTX_LOCAL_ONLY", "1");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"localOnly": false}"#);
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert!(settings.local_only);

    let workspace_off = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"localOnly": false}"#)
        .file("/home/u/.pi/agent/rhizoma.json", r#"{"localOnly": true}"#);
    let settings = resolve(&MapEnv::new(), &workspace_off, "/repo").expect("resolves");
    assert!(!settings.local_only);

    let global_only = MemFs::new()
        .with_home("/home/u")
        .file("/home/u/.pi/agent/rhizoma.json", r#"{"localOnly": false}"#);
    let settings = resolve(&MapEnv::new(), &global_only, "/repo").expect("resolves");
    assert!(!settings.local_only);
}

#[test]
fn null_settings_values_are_absence_not_a_decision() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/repo/.rhizoma.json",
            r#"{"embedModel": null, "localOnly": null, "enableSmartSearch": null}"#,
        )
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"embedModel": "global", "localOnly": false, "enableSmartSearch": false}"#,
        );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("global"));
    assert!(!settings.local_only);
    assert_eq!(settings.tool_switches.get("smart_search"), Some(&false));
}

#[test]
fn legacy_settings_keys_resolve_with_the_generic_head_winning() {
    let aliases = MemFs::new().file(
        "/repo/.rhizoma.json",
        r#"{"rhizomaMode": "full", "jaiContextMode": "read"}"#,
    );
    let settings = resolve(&MapEnv::new(), &aliases, "/repo").expect("resolves");
    assert_eq!(settings.mode.as_deref(), Some("full"));

    let legacy_only = MemFs::new().file("/repo/.rhizoma.json", r#"{"jaiContextMode": "full"}"#);
    let settings = resolve(&MapEnv::new(), &legacy_only, "/repo").expect("resolves");
    assert_eq!(settings.mode.as_deref(), Some("full"));

    let endpoints = MemFs::new().file(
        "/repo/.rhizoma.json",
        r#"{"embedModel": "legacy", "jaiEmbedModel": "generic", "embedBaseUrl": "http://legacy/v1", "jaiEmbedBaseUrl": "http://generic/v1"}"#,
    );
    let settings = resolve(&MapEnv::new(), &endpoints, "/repo").expect("resolves");
    assert_eq!(settings.embed_model.as_deref(), Some("generic"));
    assert_eq!(
        settings.embed_base_url.as_deref(),
        Some("http://generic/v1")
    );
}

#[test]
fn mode_env_chain_precedes_settings_and_honours_the_legacy_prefix() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", r#"{"rhizomaMode": "full"}"#);

    let head = MapEnv::new()
        .set("RHIZOMA_MODE", "read")
        .set("JAI_CTX_MODE", "full");
    let settings = resolve(&head, &fs, "/repo").expect("resolves");
    assert_eq!(settings.mode.as_deref(), Some("read"));

    let legacy = MapEnv::new().set("JAI_CTX_MODE", "read");
    let settings = resolve(&legacy, &fs, "/repo").expect("resolves");
    assert_eq!(settings.mode.as_deref(), Some("read"));

    let settings_only = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(settings_only.mode.as_deref(), Some("full"));
}

#[test]
fn malformed_workspace_file_is_a_loud_error_naming_the_exact_path() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/repo/.rhizoma.json", "{ not json");
    let err = resolve(&MapEnv::new(), &fs, "/repo/sub").expect_err("malformed file is loud");
    match &err {
        ConfigError::MalformedFile { path, reason } => {
            assert_eq!(path, &PathBuf::from("/repo/.rhizoma.json"));
            assert!(!reason.is_empty(), "reason must explain the refusal");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(
        err.to_string().contains("/repo/.rhizoma.json"),
        "error text must name the path: {err}"
    );
}

#[test]
fn malformed_global_file_is_a_loud_error_naming_the_exact_path() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file("/home/u/.pi/agent/rhizoma.json", "nope");
    let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("malformed file is loud");
    match &err {
        ConfigError::MalformedFile { path, .. } => {
            assert_eq!(path, &PathBuf::from("/home/u/.pi/agent/rhizoma.json"));
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn a_settings_file_must_hold_a_json_object() {
    for content in ["[]", "\"text\"", "42", "null", "true"] {
        let fs = MemFs::new().file("/repo/.rhizoma.json", content);
        let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("non-object is loud");
        match &err {
            ConfigError::MalformedFile { path, reason } => {
                assert_eq!(path, &PathBuf::from("/repo/.rhizoma.json"));
                assert!(
                    reason.contains("JSON object"),
                    "reason must state the expected shape: {reason}"
                );
            }
            other => panic!("unexpected error for {content}: {other:?}"),
        }
    }
}

#[test]
fn a_malformed_file_is_reported_even_when_the_environment_decides() {
    let env = MapEnv::new()
        .set("RHIZOMA_EMBED_MODEL", "head")
        .set("RHIZOMA_LOCAL_ONLY", "1");
    let fs = MemFs::new().file("/repo/.rhizoma.json", "{");
    let err = resolve(&env, &fs, "/repo").expect_err("malformed file is never ignored");
    assert!(matches!(err, ConfigError::MalformedFile { .. }));
}

#[test]
fn wrong_typed_settings_values_are_refused_naming_path_and_key() {
    let cases = [
        (r#"{"localOnly": "yes"}"#, "localOnly"),
        (r#"{"localOnly": 1}"#, "localOnly"),
        (r#"{"embedModel": 7}"#, "embedModel"),
        (r#"{"embedBaseUrl": true}"#, "embedBaseUrl"),
        (r#"{"enableSmartSearch": "no"}"#, "enableSmartSearch"),
        (r#"{"rhizomaMode": 3}"#, "rhizomaMode"),
    ];
    for (content, key) in cases {
        let fs = MemFs::new().file("/repo/.rhizoma.json", content);
        let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("wrong type is loud");
        match &err {
            ConfigError::MalformedFile { path, reason } => {
                assert_eq!(path, &PathBuf::from("/repo/.rhizoma.json"));
                assert!(
                    reason.contains(key),
                    "reason must name the key {key}: {reason}"
                );
            }
            other => panic!("unexpected error for {content}: {other:?}"),
        }
    }
}

#[test]
fn tool_switches_resolve_from_env_then_workspace_then_global_then_default() {
    let defaults = resolve(&MapEnv::new(), &MemFs::new(), "/repo").expect("resolves");
    assert_eq!(defaults.tool_switches.len(), config::TOOL_ORDER.len());
    for tool in config::TOOL_ORDER {
        assert_eq!(defaults.tool_switches.get(tool), Some(&true), "{tool}");
    }

    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/repo/.rhizoma.json",
            r#"{"enableSmartSearch": false, "enableFindRelated": false}"#,
        )
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"enableBuildContext": false, "enableSchemaDerive": false}"#,
        );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(settings.tool_switches.get("smart_search"), Some(&false));
    assert_eq!(settings.tool_switches.get("find_related"), Some(&false));
    assert_eq!(settings.tool_switches.get("build_context"), Some(&false));
    assert_eq!(settings.tool_switches.get("schema_derive"), Some(&false));
    assert_eq!(settings.tool_switches.get("prospective_due"), Some(&true));
    assert_eq!(
        settings.tool_switches.get("transactive_who_knows"),
        Some(&true)
    );

    let env = MapEnv::new()
        .set("RHIZOMA_ENABLE_SMART_SEARCH", "1")
        .set("JAI_CTX_ENABLE_FIND_RELATED", "1");
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(settings.tool_switches.get("smart_search"), Some(&true));
    assert_eq!(settings.tool_switches.get("find_related"), Some(&true));
    assert_eq!(settings.tool_switches.get("build_context"), Some(&false));
}

#[test]
fn tool_switch_head_is_consulted_before_its_legacy_spelling() {
    let env = MapEnv::new()
        .set("RHIZOMA_ENABLE_SMART_SEARCH", "on")
        .set("JAI_CTX_ENABLE_SMART_SEARCH", "1");
    let err = resolve(&env, &MemFs::new(), "/repo").expect_err("head decides first");
    assert_eq!(
        err,
        ConfigError::InvalidLiteral {
            key: "RHIZOMA_ENABLE_SMART_SEARCH".to_string(),
            value: "on".to_string(),
        }
    );
}

#[test]
fn optional_strings_and_planner_resolve_from_env_and_settings() {
    let env = MapEnv::new()
        .set("RHIZOMA_LOCAL_STORE_PATH", "/var/lib/rhizoma/store.sqlite3")
        .set("RHIZOMA_MODEL_PLACEMENT", "llm");
    let fs = MemFs::new().file(
        "/repo/.rhizoma.json",
        r#"{"localStorePath": "/workspace/store.sqlite3", "modelPlacement": "rules", "engramBound": true}"#,
    );
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/var/lib/rhizoma/store.sqlite3")
    );
    assert_eq!(settings.model_placement.as_deref(), Some("llm"));
    assert!(settings.engram_bound);

    let settings_only = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(
        settings_only.local_store_path.as_deref(),
        Some("/workspace/store.sqlite3")
    );
    assert_eq!(settings_only.model_placement.as_deref(), Some("rules"));
}

#[test]
fn tilde_local_store_path_expands_against_the_home() {
    // A tilde-prefixed localStorePath in the global settings file resolves
    // to the home-expanded absolute path, not the literal `~/...` string.
    let fs = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/rhizoma.json",
        r#"{"localStorePath": "~/.local/share/rhizoma2/store.sqlite3"}"#,
    );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/home/u/.local/share/rhizoma2/store.sqlite3")
    );
}

#[test]
fn tilde_env_local_store_path_expands_against_the_home() {
    // An env override with a tilde prefix also expands.
    let env = MapEnv::new().set(
        "RHIZOMA_LOCAL_STORE_PATH",
        "~/.local/share/rhizoma2/store.sqlite3",
    );
    let fs = MemFs::new().with_home("/home/u");
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/home/u/.local/share/rhizoma2/store.sqlite3")
    );
}

#[test]
fn absolute_local_store_path_is_unchanged_by_expansion() {
    // An absolute path passes through expansion unchanged.
    let fs = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/rhizoma.json",
        r#"{"localStorePath": "/var/lib/rhizoma/store.sqlite3"}"#,
    );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/var/lib/rhizoma/store.sqlite3")
    );
}

#[test]
fn env_override_wins_over_tilde_settings_path() {
    // The env chain precedence is unchanged: env beats settings.
    let env = MapEnv::new().set("RHIZOMA_LOCAL_STORE_PATH", "/env/store.sqlite3");
    let fs = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/rhizoma.json",
        r#"{"localStorePath": "~/.local/share/rhizoma2/store.sqlite3"}"#,
    );
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/env/store.sqlite3")
    );
}

#[test]
fn tilde_bare_home_local_store_path_expands() {
    // A bare `~` expands to the home directory.
    let fs = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/rhizoma.json",
        r#"{"localStorePath": "~"}"#,
    );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert_eq!(settings.local_store_path.as_deref(), Some("/home/u"));
}

#[test]
fn tilde_local_store_path_without_home_fails_loudly() {
    // When no home directory is known, a tilde-prefixed localStorePath cannot
    // be expanded: the resolution fails loudly instead of silently opening a
    // literal `~` store.
    let fs = MemFs::new().file(
        "/repo/.rhizoma.json",
        r#"{"localStorePath": "~/.local/share/rhizoma2/store.sqlite3"}"#,
    );
    let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("tilde path, home unknown");
    assert_eq!(
        err,
        ConfigError::TildeWithoutHome {
            key: "localStorePath".to_string(),
            value: "~/.local/share/rhizoma2/store.sqlite3".to_string(),
        }
    );
}

#[test]
fn bare_tilde_local_store_path_without_home_fails_loudly() {
    // The bare `~` case from the advisory: never a literal `~` store.
    let fs = MemFs::new().file("/repo/.rhizoma.json", r#"{"localStorePath": "~"}"#);
    let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("bare tilde, home unknown");
    assert_eq!(
        err,
        ConfigError::TildeWithoutHome {
            key: "localStorePath".to_string(),
            value: "~".to_string(),
        }
    );
}

#[test]
fn tilde_env_local_store_path_without_home_fails_loudly() {
    // The env override is a configured localStorePath too: same loud refusal.
    let env = MapEnv::new().set("RHIZOMA_LOCAL_STORE_PATH", "~/store.sqlite3");
    let err = resolve(&env, &MemFs::new(), "/repo").expect_err("env tilde, home unknown");
    assert_eq!(
        err,
        ConfigError::TildeWithoutHome {
            key: "RHIZOMA_LOCAL_STORE_PATH".to_string(),
            value: "~/store.sqlite3".to_string(),
        }
    );
}

#[test]
fn absolute_local_store_path_without_home_is_unchanged() {
    // Absolute paths need no home: unchanged by the loud-refusal rule.
    let fs = MemFs::new().file(
        "/repo/.rhizoma.json",
        r#"{"localStorePath": "/var/lib/rhizoma/store.sqlite3"}"#,
    );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("absolute path, no home needed");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/var/lib/rhizoma/store.sqlite3")
    );
}

#[test]
fn env_absolute_store_path_wins_without_home_over_tilde_settings() {
    // Env-override precedence is unchanged: the env head decides before the
    // tilde settings layer is ever expanded.
    let env = MapEnv::new().set("RHIZOMA_LOCAL_STORE_PATH", "/env/store.sqlite3");
    let fs = MemFs::new().file(
        "/repo/.rhizoma.json",
        r#"{"localStorePath": "~/.local/share/rhizoma2/store.sqlite3"}"#,
    );
    let settings = resolve(&env, &fs, "/repo").expect("env head decides, no expansion needed");
    assert_eq!(
        settings.local_store_path.as_deref(),
        Some("/env/store.sqlite3")
    );
}

#[test]
fn gaia_defaults_are_off_and_unset() {
    let settings = resolve(&MapEnv::new(), &MemFs::new(), "/repo").expect("defaults resolve");
    assert!(!settings.gaia_enabled);
    assert_eq!(settings.gaia_store_path, None);
    assert_eq!(settings.gaia_state_dir, None);
    assert_eq!(settings.gaia_batch_size, None);
    assert_eq!(settings.gaia_max_state_bytes, None);
    assert_eq!(settings.gaia_agent_model, None);
    assert_eq!(settings.gaia_agent_base_url, None);
}

#[test]
fn gaia_env_head_beats_legacy_nan_and_both_settings_layers() {
    let env = MapEnv::new()
        .set("RHIZOMA_GAIA_ENABLED", "1")
        .set("RHIZOMA_GAIA_STORE_PATH", "/head/store.db")
        .set("RHIZOMA_GAIA_STATE_DIR", "/head/gaia")
        .set("RHIZOMA_GAIA_BATCH_SIZE", "7")
        .set("RHIZOMA_GAIA_MAX_STATE_BYTES", "700")
        .set("RHIZOMA_GAIA_AGENT_MODEL", "head-model")
        .set("RHIZOMA_GAIA_AGENT_BASE_URL", "http://head/v1")
        .set("JAI_CTX_GAIA_ENABLED", "1")
        .set("JAI_CTX_GAIA_STORE_PATH", "/legacy/store.db")
        .set("JAI_CTX_GAIA_STATE_DIR", "/legacy/gaia")
        .set("JAI_CTX_GAIA_BATCH_SIZE", "8")
        .set("JAI_CTX_GAIA_MAX_STATE_BYTES", "800")
        .set("JAI_CTX_GAIA_AGENT_MODEL", "legacy-model")
        .set("JAI_CTX_GAIA_AGENT_BASE_URL", "http://legacy/v1")
        .set("NAN_GAIA_STORE_PATH", "/nan/store.db")
        .set("NAN_GAIA_STATE_DIR", "/nan/gaia")
        .set("NAN_GAIA_BATCH_SIZE", "9")
        .set("NAN_GAIA_MAX_STATE_BYTES", "900")
        .set("NAN_GAIA_AGENT_MODEL", "nan-model")
        .set("NAN_GAIA_AGENT_BASE_URL", "http://nan/v1");
    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/repo/.rhizoma.json",
            r#"{"gaiaEnabled": false, "gaiaStorePath": "/workspace/store.db", "gaiaStateDir": "/workspace/gaia", "gaiaBatchSize": 11, "gaiaMaxStateBytes": 111, "gaiaAgentModel": "workspace-model", "gaiaAgentBaseUrl": "http://workspace/v1"}"#,
        )
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"gaiaEnabled": false, "gaiaStorePath": "/global/store.db", "gaiaStateDir": "/global/gaia", "gaiaBatchSize": 12, "gaiaMaxStateBytes": 222, "gaiaAgentModel": "global-model", "gaiaAgentBaseUrl": "http://global/v1"}"#,
        );
    let settings = resolve(&env, &fs, "/repo").expect("resolves");
    assert!(settings.gaia_enabled);
    assert_eq!(settings.gaia_store_path.as_deref(), Some("/head/store.db"));
    assert_eq!(settings.gaia_state_dir.as_deref(), Some("/head/gaia"));
    assert_eq!(settings.gaia_batch_size, Some(7));
    assert_eq!(settings.gaia_max_state_bytes, Some(700));
    assert_eq!(settings.gaia_agent_model.as_deref(), Some("head-model"));
    assert_eq!(
        settings.gaia_agent_base_url.as_deref(),
        Some("http://head/v1")
    );
}

#[test]
fn gaia_legacy_and_nan_env_chains_precede_settings_layers() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/repo/.rhizoma.json",
            r#"{"gaiaStorePath": "/workspace/store.db", "gaiaStateDir": "/workspace/gaia", "gaiaBatchSize": 11, "gaiaMaxStateBytes": 111, "gaiaAgentModel": "workspace-model", "gaiaAgentBaseUrl": "http://workspace/v1"}"#,
        )
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"gaiaStorePath": "/global/store.db"}"#,
        );

    let legacy = MapEnv::new()
        .set("JAI_CTX_GAIA_STORE_PATH", "/legacy/store.db")
        .set("NAN_GAIA_STATE_DIR", "/nan/gaia")
        .set("JAI_CTX_GAIA_BATCH_SIZE", "8")
        .set("NAN_GAIA_MAX_STATE_BYTES", "900")
        .set("JAI_CTX_GAIA_AGENT_MODEL", "legacy-model")
        .set("NAN_GAIA_AGENT_BASE_URL", "http://nan/v1");
    let settings = resolve(&legacy, &fs, "/repo").expect("resolves");
    assert_eq!(
        settings.gaia_store_path.as_deref(),
        Some("/legacy/store.db")
    );
    assert_eq!(settings.gaia_state_dir.as_deref(), Some("/nan/gaia"));
    assert_eq!(settings.gaia_batch_size, Some(8));
    assert_eq!(settings.gaia_max_state_bytes, Some(900));
    assert_eq!(settings.gaia_agent_model.as_deref(), Some("legacy-model"));
    assert_eq!(
        settings.gaia_agent_base_url.as_deref(),
        Some("http://nan/v1")
    );
}

#[test]
fn gaia_settings_layers_workspace_beats_global_and_blank_env_is_absence() {
    let fs = MemFs::new()
        .with_home("/home/u")
        .file(
            "/repo/.rhizoma.json",
            r#"{"gaiaEnabled": true, "gaiaStorePath": "/workspace/store.db", "gaiaStateDir": "/workspace/gaia", "gaiaBatchSize": 11, "gaiaMaxStateBytes": 111, "gaiaAgentModel": "workspace-model", "gaiaAgentBaseUrl": "http://workspace/v1"}"#,
        )
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"gaiaEnabled": false, "gaiaStorePath": "/global/store.db", "gaiaStateDir": "/global/gaia", "gaiaBatchSize": 12, "gaiaMaxStateBytes": 222, "gaiaAgentModel": "global-model", "gaiaAgentBaseUrl": "http://global/v1"}"#,
        );
    let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
    assert!(settings.gaia_enabled);
    assert_eq!(
        settings.gaia_store_path.as_deref(),
        Some("/workspace/store.db")
    );
    assert_eq!(settings.gaia_state_dir.as_deref(), Some("/workspace/gaia"));
    assert_eq!(settings.gaia_batch_size, Some(11));
    assert_eq!(settings.gaia_max_state_bytes, Some(111));
    assert_eq!(
        settings.gaia_agent_model.as_deref(),
        Some("workspace-model")
    );
    assert_eq!(
        settings.gaia_agent_base_url.as_deref(),
        Some("http://workspace/v1")
    );

    let global_only = MemFs::new().with_home("/home/u").file(
        "/home/u/.pi/agent/rhizoma.json",
        r#"{"gaiaStateDir": "/global/gaia", "gaiaBatchSize": 12}"#,
    );
    let settings = resolve(&MapEnv::new(), &global_only, "/repo").expect("resolves");
    assert!(!settings.gaia_enabled);
    assert_eq!(settings.gaia_state_dir.as_deref(), Some("/global/gaia"));
    assert_eq!(settings.gaia_batch_size, Some(12));

    let blank = MapEnv::new()
        .set("RHIZOMA_GAIA_STATE_DIR", "   ")
        .set("JAI_CTX_GAIA_STATE_DIR", "")
        .set("RHIZOMA_GAIA_BATCH_SIZE", "  ");
    let settings = resolve(&blank, &fs, "/repo").expect("resolves");
    assert_eq!(settings.gaia_state_dir.as_deref(), Some("/workspace/gaia"));
    assert_eq!(settings.gaia_batch_size, Some(11));

    let nulls = MemFs::new()
        .file(
            "/repo/.rhizoma.json",
            r#"{"gaiaEnabled": null, "gaiaStateDir": null, "gaiaBatchSize": null}"#,
        )
        .with_home("/home/u")
        .file(
            "/home/u/.pi/agent/rhizoma.json",
            r#"{"gaiaEnabled": true, "gaiaStateDir": "/global/gaia", "gaiaBatchSize": 12}"#,
        );
    let settings = resolve(&MapEnv::new(), &nulls, "/repo").expect("resolves");
    assert!(settings.gaia_enabled);
    assert_eq!(settings.gaia_state_dir.as_deref(), Some("/global/gaia"));
    assert_eq!(settings.gaia_batch_size, Some(12));
}

#[test]
fn gaia_enabled_keeps_the_literal_one_rule() {
    let padded = MapEnv::new().set("RHIZOMA_GAIA_ENABLED", " 1 ");
    let settings = resolve(&padded, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.gaia_enabled);

    let legacy = MapEnv::new().set("JAI_CTX_GAIA_ENABLED", "1");
    let settings = resolve(&legacy, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.gaia_enabled);

    let nan = MapEnv::new().set("NAN_GAIA_ENABLED", "1");
    let settings = resolve(&nan, &MemFs::new(), "/repo").expect("resolves");
    assert!(settings.gaia_enabled);

    for key in [
        "RHIZOMA_GAIA_ENABLED",
        "JAI_CTX_GAIA_ENABLED",
        "NAN_GAIA_ENABLED",
    ] {
        for value in ["yes", "true", "0", "on", "off", "2", "tru"] {
            let env = MapEnv::new().set(key, value);
            let err = resolve(&env, &MemFs::new(), "/repo")
                .expect_err("non-literal value must be a loud error");
            assert_eq!(
                err,
                ConfigError::InvalidLiteral {
                    key: key.to_string(),
                    value: value.to_string(),
                },
                "unexpected error for {key}={value}"
            );
        }
    }
}

#[test]
fn gaia_integer_knobs_require_strict_positive_integers() {
    let padded = MapEnv::new()
        .set("RHIZOMA_GAIA_BATCH_SIZE", " 50 ")
        .set("RHIZOMA_GAIA_MAX_STATE_BYTES", "1048576");
    let settings = resolve(&padded, &MemFs::new(), "/repo").expect("resolves");
    assert_eq!(settings.gaia_batch_size, Some(50));
    assert_eq!(settings.gaia_max_state_bytes, Some(1_048_576));

    for (key, value) in [
        ("RHIZOMA_GAIA_BATCH_SIZE", "0"),
        ("RHIZOMA_GAIA_BATCH_SIZE", "-1"),
        ("RHIZOMA_GAIA_BATCH_SIZE", "1.5"),
        ("RHIZOMA_GAIA_BATCH_SIZE", "abc"),
        ("RHIZOMA_GAIA_BATCH_SIZE", "+5"),
        ("JAI_CTX_GAIA_BATCH_SIZE", "0"),
        ("NAN_GAIA_MAX_STATE_BYTES", "0"),
        ("JAI_CTX_GAIA_MAX_STATE_BYTES", "1.5"),
        ("NAN_GAIA_MAX_STATE_BYTES", "nope"),
    ] {
        let env = MapEnv::new().set(key, value);
        let err = resolve(&env, &MemFs::new(), "/repo")
            .expect_err("non-positive-integer value must be a loud error");
        assert_eq!(
            err,
            ConfigError::InvalidInteger {
                key: key.to_string(),
                value: value.to_string(),
            },
            "unexpected error for {key}={value}"
        );
        assert!(
            err.to_string().contains(key),
            "error text must name the key: {err}"
        );
    }
}

#[test]
fn gaia_settings_values_of_the_wrong_shape_are_refused_naming_path_and_key() {
    let cases = [
        (r#"{"gaiaEnabled": "yes"}"#, "gaiaEnabled"),
        (r#"{"gaiaEnabled": 1}"#, "gaiaEnabled"),
        (r#"{"gaiaStateDir": 7}"#, "gaiaStateDir"),
        (r#"{"gaiaStorePath": true}"#, "gaiaStorePath"),
        (r#"{"gaiaAgentModel": 3}"#, "gaiaAgentModel"),
        (r#"{"gaiaAgentBaseUrl": []}"#, "gaiaAgentBaseUrl"),
        (r#"{"gaiaBatchSize": "50"}"#, "gaiaBatchSize"),
        (r#"{"gaiaBatchSize": 0}"#, "gaiaBatchSize"),
        (r#"{"gaiaBatchSize": -1}"#, "gaiaBatchSize"),
        (r#"{"gaiaBatchSize": 1.5}"#, "gaiaBatchSize"),
        (r#"{"gaiaMaxStateBytes": 0}"#, "gaiaMaxStateBytes"),
        (r#"{"gaiaMaxStateBytes": "big"}"#, "gaiaMaxStateBytes"),
    ];
    for (content, key) in cases {
        let fs = MemFs::new().file("/repo/.rhizoma.json", content);
        let err = resolve(&MapEnv::new(), &fs, "/repo").expect_err("wrong shape is loud");
        match &err {
            ConfigError::MalformedFile { path, reason } => {
                assert_eq!(path, &PathBuf::from("/repo/.rhizoma.json"));
                assert!(
                    reason.contains(key),
                    "reason must name the key {key}: {reason}"
                );
            }
            other => panic!("unexpected error for {content}: {other:?}"),
        }
    }
}

#[test]
fn process_env_reads_the_process_environment() {
    let env = ProcessEnv;
    assert_eq!(
        env.get("PATH"),
        std::env::var("PATH").ok(),
        "ProcessEnv must mirror the process environment"
    );
    assert_eq!(env.get("RHIZOMA_PROBE_KEY_THAT_CANNOT_EXIST_7F3A"), None);
}

#[test]
fn disk_fs_reads_a_real_workspace_file_and_reports_the_home() {
    let root =
        std::env::temp_dir().join(format!("rhizoma-domain-config-test-{}", std::process::id()));
    let nested = root.join("nested");
    std::fs::create_dir_all(&nested).expect("temp dir");
    std::fs::write(
        root.join(".rhizoma.json"),
        r#"{"embedModel": "disk", "keywordIndex": true}"#,
    )
    .expect("temp settings file");

    let settings = resolve_settings(&ProcessEnv, &DiskFs, &nested).expect("resolves from disk");
    assert_eq!(settings.embed_model.as_deref(), Some("disk"));
    assert!(settings.keyword_index);

    let expected_home = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        });
    assert_eq!(DiskFs.home_dir(), expected_home);

    std::fs::remove_dir_all(&root).expect("temp teardown");
}

fn token() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop::sample::select(vec!['a', 'b', 'c', 'x', '0', '1', '-']),
        1..10,
    )
    .prop_map(|chars| chars.into_iter().collect::<String>())
}

proptest! {
    #[test]
    fn env_head_always_wins_and_resolution_is_deterministic(
        head in token(),
        legacy in token(),
        nan in token(),
        workspace in token(),
        global in token(),
    ) {
        let env = MapEnv::new()
            .set("RHIZOMA_EMBED_MODEL", &head)
            .set("JAI_CTX_EMBED_MODEL", &legacy)
            .set("NAN_EMBED_MODEL", &nan);
        let fs = MemFs::new()
            .with_home("/home/u")
            .file("/repo/.rhizoma.json", &format!(r#"{{"embedModel": "{workspace}"}}"#))
            .file(
                "/home/u/.pi/agent/rhizoma.json",
                &format!(r#"{{"embedModel": "{global}"}}"#),
            );
        let first = resolve(&env, &fs, "/repo").expect("resolves");
        let second = resolve(&env, &fs, "/repo").expect("resolves");
        prop_assert_eq!(&first, &second);
        prop_assert_eq!(first.embed_model.as_deref(), Some(head.as_str()));
    }

    #[test]
    fn workspace_always_beats_global_without_env(
        workspace in token(),
        global in token(),
    ) {
        let fs = MemFs::new()
            .with_home("/home/u")
            .file("/repo/.rhizoma.json", &format!(r#"{{"embedModel": "{workspace}"}}"#))
            .file(
                "/home/u/.pi/agent/rhizoma.json",
                &format!(r#"{{"embedModel": "{global}"}}"#),
            );
        let settings = resolve(&MapEnv::new(), &fs, "/repo").expect("resolves");
        prop_assert_eq!(settings.embed_model.as_deref(), Some(workspace.as_str()));
    }

    #[test]
    fn any_non_literal_knob_value_is_a_loud_error(value in "[A-Za-z0-9_.-]{1,8}") {
        prop_assume!(value.trim() != "1");
        let env = MapEnv::new().set("RHIZOMA_KEYWORD_INDEX", &value);
        let outcome = resolve(&env, &MemFs::new(), "/repo");
        prop_assert_eq!(
            outcome,
            Err(ConfigError::InvalidLiteral {
                key: "RHIZOMA_KEYWORD_INDEX".to_string(),
                value,
            })
        );
    }

    #[test]
    fn the_literal_one_always_turns_a_knob_on(
        knob in prop::sample::select(vec![
            "RHIZOMA_KEYWORD_INDEX",
            "RHIZOMA_ENGRAM_BOUND",
            "RHIZOMA_ANN",
            "RHIZOMA_OUTPUT_GUARDRAIL",
            "RHIZOMA_ADAPTIVE_FILTER",
            "RHIZOMA_ANCHOR_LINKS",
            "RHIZOMA_LOCAL_ONLY",
        ])
    ) {
        let env = MapEnv::new().set(knob, "1");
        let settings = resolve(&env, &MemFs::new(), "/repo").expect("resolves");
        let flags = [
            settings.keyword_index,
            settings.engram_bound,
            settings.ann,
            settings.output_guardrail,
            settings.adaptive_filter,
            settings.anchor_links,
            settings.local_only,
        ];
        prop_assert!(flags.iter().any(|flag| *flag));
    }
}
