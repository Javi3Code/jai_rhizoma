//! Configuration and environment resolution chain (FASE 1, S1).
//!
//! The chain is the audited one, preserved head for head: `RHIZOMA_*` >
//! legacy `JAI_CTX_*` > legacy `NAN_*` environment > workspace
//! `.rhizoma.json` (walked up from a start directory, inherited) > global
//! settings chain (`~/.pi/agent/rhizoma.json` -> legacy
//! `jai-context-retrieval.json` -> legacy `smart-retrieval.json`) > typed
//! defaults.
//!
//! Every boolean environment knob keeps the literal-`1` rule: only the exact
//! string `"1"` (surrounding whitespace ignored) turns it on, and every other
//! non-empty value is a loud [`ConfigError::InvalidLiteral`] naming the key
//! instead of a silent `false`. A malformed settings file is a loud
//! [`ConfigError::MalformedFile`] naming the path, never a silent default —
//! the `CapabilitiesError` contract of the audited Python resolver.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use thiserror::Error;

/// The workspace settings file, inherited by subdirectories.
pub const WORKSPACE_FILE_NAME: &str = ".rhizoma.json";

/// The global chain's directory under the caller's home.
pub const AGENT_SETTINGS_DIR: [&str; 2] = [".pi", "agent"];

/// The global file chain, in resolution order: the first existing file wins.
pub const GLOBAL_SETTINGS_FILES: [&str; 3] = [
    "rhizoma.json",
    "jai-context-retrieval.json",
    "smart-retrieval.json",
];

/// The settings-path override, head first (legacy `SMART_RETRIEVAL_SETTINGS`
/// keeps working behind the new one).
pub const SETTINGS_OVERRIDE_ENV: &str = "RHIZOMA_SETTINGS";

/// The legacy settings-path override.
pub const SETTINGS_OVERRIDE_LEGACY_ENV: &str = "SMART_RETRIEVAL_SETTINGS";

/// The one literal that turns a boolean environment knob on.
pub const LITERAL_ON: &str = "1";

/// Declaration order of the published tools whose switches are resolved.
pub const TOOL_ORDER: [&str; 6] = [
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
];

/// The local-only guard chain (S9).
pub const LOCAL_ONLY_ENV_CHAIN: [&str; 2] = ["RHIZOMA_LOCAL_ONLY", "JAI_CTX_LOCAL_ONLY"];

/// The local store path environment head.
pub const LOCAL_STORE_PATH_ENV: &str = "RHIZOMA_LOCAL_STORE_PATH";

/// The embed endpoint chain, most specific first.
pub const EMBED_BASE_URL_ENV_CHAIN: [&str; 4] = [
    "RHIZOMA_EMBED_BASE_URL",
    "JAI_CTX_EMBED_BASE_URL",
    "NAN_EMBED_BASE_URL",
    "NAN_BASE_URL",
];

/// The rerank endpoint chain, most specific first.
pub const RERANK_BASE_URL_ENV_CHAIN: [&str; 4] = [
    "RHIZOMA_RERANK_BASE_URL",
    "JAI_CTX_RERANK_BASE_URL",
    "NAN_RERANK_BASE_URL",
    "NAN_BASE_URL",
];

/// The embed model chain, most specific first.
pub const EMBED_MODEL_ENV_CHAIN: [&str; 3] = [
    "RHIZOMA_EMBED_MODEL",
    "JAI_CTX_EMBED_MODEL",
    "NAN_EMBED_MODEL",
];

/// The rerank model chain, most specific first.
pub const RERANK_MODEL_ENV_CHAIN: [&str; 3] = [
    "RHIZOMA_RERANK_MODEL",
    "JAI_CTX_RERANK_MODEL",
    "NAN_RERANK_MODEL",
];

/// The retrieval-mode chain (new head, then the pre-rename spelling).
pub const MODE_ENV_CHAIN: [&str; 2] = ["RHIZOMA_MODE", "JAI_CTX_MODE"];

/// The literal-`1` knob for the keyword index.
pub const KEYWORD_INDEX_ENV: &str = "RHIZOMA_KEYWORD_INDEX";

/// The literal-`1` knob for the indexed Engram bound.
pub const ENGRAM_BOUND_ENV: &str = "RHIZOMA_ENGRAM_BOUND";

/// The literal-`1` knob for the ANN sidecar.
pub const ANN_ENV: &str = "RHIZOMA_ANN";

/// The literal-`1` knob for the output guardrail.
pub const OUTPUT_GUARDRAIL_ENV: &str = "RHIZOMA_OUTPUT_GUARDRAIL";

/// The model-placement planner head.
pub const MODEL_PLACEMENT_ENV: &str = "RHIZOMA_MODEL_PLACEMENT";

/// The settings key behind each published tool switch — the same key in the
/// workspace and global files.
pub const TOOL_SETTINGS_KEYS: [(&str, &str); 6] = [
    ("smart_search", "enableSmartSearch"),
    ("find_related", "enableFindRelated"),
    ("build_context", "enableBuildContext"),
    ("prospective_due", "enableProspectiveDue"),
    ("transactive_who_knows", "enableTransactiveWhoKnows"),
    ("schema_derive", "enableSchemaDerive"),
];

/// The environment variable that heads one tool switch.
#[must_use]
pub fn tool_switch_env(tool: &str) -> String {
    format!("RHIZOMA_ENABLE_{}", tool.to_ascii_uppercase())
}

/// The legacy environment variable that used to head one tool switch.
#[must_use]
pub fn tool_switch_legacy_env(tool: &str) -> String {
    format!("JAI_CTX_ENABLE_{}", tool.to_ascii_uppercase())
}

/// The loud, documented configuration errors: a malformed settings file naming
/// the path, or a boolean environment knob that is neither absent, blank nor
/// the literal `"1"`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConfigError {
    /// A settings file exists but cannot be read, is not JSON, or does not
    /// hold the shape the contract states. Absence is never an error.
    #[error("malformed settings file {path}: {reason}", path = .path.display())]
    MalformedFile {
        /// The exact path of the offending file.
        path: PathBuf,
        /// Why the file was refused.
        reason: String,
    },
    /// A boolean environment knob carried a non-empty value that is not the
    /// literal `"1"`. Never silently `false`.
    #[error("invalid literal for {key}: {value:?} (expected the literal \"1\")")]
    InvalidLiteral {
        /// The environment key that carried the rejected value.
        key: String,
        /// The rejected raw value.
        value: String,
    },
}

/// The typed settings snapshot every surface reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RhizomaSettings {
    /// Local-only guard (default `true`).
    pub local_only: bool,
    /// Standalone local store path, when configured.
    pub local_store_path: Option<String>,
    /// Embed endpoint, when configured.
    pub embed_base_url: Option<String>,
    /// Rerank endpoint, when configured.
    pub rerank_base_url: Option<String>,
    /// Embed model, when configured.
    pub embed_model: Option<String>,
    /// Rerank model, when configured.
    pub rerank_model: Option<String>,
    /// Keyword-index opt-in (default `false`).
    pub keyword_index: bool,
    /// Indexed Engram bound opt-in (default `false`).
    pub engram_bound: bool,
    /// ANN sidecar opt-in (default `false`).
    pub ann: bool,
    /// Output guardrail opt-in (default `false`).
    pub output_guardrail: bool,
    /// Model-placement planner name, when configured.
    pub model_placement: Option<String>,
    /// Retrieval mode (`RHIZOMA_MODE`, legacy `JAI_CTX_MODE`, settings
    /// `rhizomaMode` / legacy `jaiContextMode`), when configured.
    pub mode: Option<String>,
    /// One resolved switch per published tool, keyed by tool name.
    pub tool_switches: BTreeMap<String, bool>,
}

impl Default for RhizomaSettings {
    fn default() -> Self {
        let mut tool_switches = BTreeMap::new();
        for tool in TOOL_ORDER {
            tool_switches.insert(tool.to_string(), true);
        }
        Self {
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
            model_placement: None,
            mode: None,
            tool_switches,
        }
    }
}

/// The process environment the resolver reads.
pub trait Env {
    /// The raw value of `key`, or `None` when it is unset.
    fn get(&self, key: &str) -> Option<String>;
}

/// The filesystem the resolver reads.
pub trait Fs {
    /// Read `path` as UTF-8 text.
    fn read_to_string(&self, path: &Path) -> io::Result<String>;
    /// Whether `path` names an existing regular file.
    fn exists(&self, path: &Path) -> bool;
    /// The caller's home directory, when one is known.
    fn home_dir(&self) -> Option<PathBuf>;
}

/// The real process environment.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessEnv;

impl Env for ProcessEnv {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var_os(key).map(|value| value.to_string_lossy().into_owned())
    }
}

/// The real filesystem.
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskFs;

impl Fs for DiskFs {
    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        std::fs::read_to_string(path)
    }

    fn exists(&self, path: &Path) -> bool {
        path.is_file()
    }

    fn home_dir(&self) -> Option<PathBuf> {
        std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .filter(|value| !value.is_empty())
                    .map(PathBuf::from)
            })
    }
}

/// Resolve the typed settings for one start directory.
///
/// The chain, first layer that decides wins: `RHIZOMA_*` > `JAI_CTX_*` >
/// `NAN_*` environment > workspace `.rhizoma.json` (walking up from
/// `start_dir`) > global settings chain > typed defaults.
///
/// # Errors
///
/// Returns [`ConfigError::MalformedFile`] when an existing settings file
/// cannot be read or does not hold the documented shape, and
/// [`ConfigError::InvalidLiteral`] when a boolean environment knob carries a
/// non-empty value other than `"1"`.
pub fn resolve_settings(
    env: &dyn Env,
    fs: &dyn Fs,
    start_dir: &Path,
) -> Result<RhizomaSettings, ConfigError> {
    // Both settings layers are loaded eagerly, so a malformed file is loud
    // even when a higher layer would have decided every field.
    let global = resolve_global_layer(env, fs)?;
    let workspace = resolve_workspace_layer(fs, start_dir)?;
    let layers = [&workspace, &global];

    let local_only = match env_bool(env, &LOCAL_ONLY_ENV_CHAIN)? {
        Some(value) => value,
        None => layer_bool(&layers, &["localOnly"])?.unwrap_or(true),
    };
    let local_store_path = match env_string(env, &[LOCAL_STORE_PATH_ENV]) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["localStorePath"])?,
    };
    let embed_base_url = match env_string(env, &EMBED_BASE_URL_ENV_CHAIN) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["jaiEmbedBaseUrl", "embedBaseUrl"])?,
    };
    let rerank_base_url = match env_string(env, &RERANK_BASE_URL_ENV_CHAIN) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["jaiRerankBaseUrl", "rerankBaseUrl"])?,
    };
    let embed_model = match env_string(env, &EMBED_MODEL_ENV_CHAIN) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["jaiEmbedModel", "embedModel"])?,
    };
    let rerank_model = match env_string(env, &RERANK_MODEL_ENV_CHAIN) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["jaiRerankModel", "rerankModel"])?,
    };
    let keyword_index = match env_bool(env, &[KEYWORD_INDEX_ENV])? {
        Some(value) => value,
        None => layer_bool(&layers, &["keywordIndex"])?.unwrap_or(false),
    };
    let engram_bound = match env_bool(env, &[ENGRAM_BOUND_ENV])? {
        Some(value) => value,
        None => layer_bool(&layers, &["engramBound"])?.unwrap_or(false),
    };
    let ann = env_bool(env, &[ANN_ENV])?.unwrap_or(false);
    let output_guardrail = match env_bool(env, &[OUTPUT_GUARDRAIL_ENV])? {
        Some(value) => value,
        None => layer_bool(&layers, &["outputGuardrail"])?.unwrap_or(false),
    };
    let model_placement = match env_string(env, &[MODEL_PLACEMENT_ENV]) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["modelPlacement"])?,
    };
    let mode = match env_string(env, &MODE_ENV_CHAIN) {
        Some(value) => Some(value),
        None => layer_string(&layers, &["rhizomaMode", "jaiContextMode"])?,
    };

    let mut tool_switches = BTreeMap::new();
    for (tool, settings_key) in TOOL_SETTINGS_KEYS {
        let head = tool_switch_env(tool);
        let legacy = tool_switch_legacy_env(tool);
        let enabled = match env_bool(env, &[head.as_str(), legacy.as_str()])? {
            Some(value) => value,
            None => layer_bool(&layers, &[settings_key])?.unwrap_or(true),
        };
        tool_switches.insert(tool.to_string(), enabled);
    }

    Ok(RhizomaSettings {
        local_only,
        local_store_path,
        embed_base_url,
        rerank_base_url,
        embed_model,
        rerank_model,
        keyword_index,
        engram_bound,
        ann,
        output_guardrail,
        model_placement,
        mode,
        tool_switches,
    })
}

/// One loaded settings layer: its path (when a file was found) and its JSON
/// object.
struct Layer {
    path: Option<PathBuf>,
    data: Map<String, Value>,
}

impl Layer {
    fn empty() -> Self {
        Self {
            path: None,
            data: Map::new(),
        }
    }

    /// The first boolean among `keys` that is a decision, `None` when every
    /// key is absent or `null`. A value of the wrong type is a loud refusal.
    fn bool(&self, keys: &[&str]) -> Result<Option<bool>, ConfigError> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        for key in keys {
            match self.data.get(*key) {
                None | Some(Value::Null) => continue,
                Some(Value::Bool(value)) => return Ok(Some(*value)),
                Some(other) => {
                    return Err(ConfigError::MalformedFile {
                        path: path.clone(),
                        reason: format!(
                            "{key} must be a boolean, got {}",
                            json_type_name(other)
                        ),
                    });
                }
            }
        }
        Ok(None)
    }

    /// The first non-blank string among `keys` that is a decision, `None`
    /// when every key is absent, `null` or blank. A value of the wrong type
    /// is a loud refusal.
    fn string(&self, keys: &[&str]) -> Result<Option<String>, ConfigError> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        for key in keys {
            match self.data.get(*key) {
                None | Some(Value::Null) => continue,
                Some(Value::String(value)) => {
                    let trimmed = value.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    return Ok(Some(trimmed.to_string()));
                }
                Some(other) => {
                    return Err(ConfigError::MalformedFile {
                        path: path.clone(),
                        reason: format!(
                            "{key} must be a string, got {}",
                            json_type_name(other)
                        ),
                    });
                }
            }
        }
        Ok(None)
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn load_settings_file(fs: &dyn Fs, path: &Path) -> Result<Option<Map<String, Value>>, ConfigError> {
    if !fs.exists(path) {
        return Ok(None);
    }
    let text = fs
        .read_to_string(path)
        .map_err(|err| ConfigError::MalformedFile {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
    let value: Value = serde_json::from_str(&text).map_err(|err| ConfigError::MalformedFile {
        path: path.to_path_buf(),
        reason: err.to_string(),
    })?;
    match value {
        Value::Object(map) => Ok(Some(map)),
        other => Err(ConfigError::MalformedFile {
            path: path.to_path_buf(),
            reason: format!("expected a JSON object, got {}", json_type_name(&other)),
        }),
    }
}

fn resolve_global_layer(env: &dyn Env, fs: &dyn Fs) -> Result<Layer, ConfigError> {
    let home = fs.home_dir();
    let candidates = match settings_override(env, home.as_deref()) {
        Some(path) => vec![path],
        None => match &home {
            Some(home) => GLOBAL_SETTINGS_FILES
                .iter()
                .map(|name| {
                    let mut path = home.clone();
                    for segment in AGENT_SETTINGS_DIR {
                        path.push(segment);
                    }
                    path.push(name);
                    path
                })
                .collect(),
            None => Vec::new(),
        },
    };
    for path in candidates {
        if let Some(data) = load_settings_file(fs, &path)? {
            return Ok(Layer {
                path: Some(path),
                data,
            });
        }
    }
    Ok(Layer::empty())
}

/// The `RHIZOMA_SETTINGS` override, legacy `SMART_RETRIEVAL_SETTINGS` behind
/// it; `None` when neither carries a non-blank value.
fn settings_override(env: &dyn Env, home: Option<&Path>) -> Option<PathBuf> {
    for key in [SETTINGS_OVERRIDE_ENV, SETTINGS_OVERRIDE_LEGACY_ENV] {
        if let Some(raw) = env.get(key) {
            let value = raw.trim();
            if !value.is_empty() {
                return Some(expand_tilde(value, home));
            }
        }
    }
    None
}

fn expand_tilde(value: &str, home: Option<&Path>) -> PathBuf {
    if let Some(home) = home {
        if value == "~" {
            return home.to_path_buf();
        }
        if let Some(rest) = value.strip_prefix("~/") {
            return home.join(rest);
        }
    }
    PathBuf::from(value)
}

fn resolve_workspace_layer(fs: &dyn Fs, start_dir: &Path) -> Result<Layer, ConfigError> {
    for dir in start_dir.ancestors() {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(WORKSPACE_FILE_NAME);
        if let Some(data) = load_settings_file(fs, &candidate)? {
            return Ok(Layer {
                path: Some(candidate),
                data,
            });
        }
    }
    Ok(Layer::empty())
}

/// The literal-`1` rule: only the exact string `"1"` (surrounding whitespace
/// ignored) turns a boolean knob on; blank is absence; every other non-empty
/// value is a loud refusal naming the key.
fn env_bool(env: &dyn Env, chain: &[&str]) -> Result<Option<bool>, ConfigError> {
    for key in chain {
        if let Some(raw) = env.get(key) {
            let value = raw.trim();
            if value.is_empty() {
                continue;
            }
            if value == LITERAL_ON {
                return Ok(Some(true));
            }
            return Err(ConfigError::InvalidLiteral {
                key: (*key).to_string(),
                value: raw,
            });
        }
    }
    Ok(None)
}

fn env_string(env: &dyn Env, chain: &[&str]) -> Option<String> {
    for key in chain {
        if let Some(raw) = env.get(key) {
            let value = raw.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn layer_bool(layers: &[&Layer], keys: &[&str]) -> Result<Option<bool>, ConfigError> {
    for layer in layers {
        if let Some(value) = layer.bool(keys)? {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

fn layer_string(layers: &[&Layer], keys: &[&str]) -> Result<Option<String>, ConfigError> {
    for layer in layers {
        if let Some(value) = layer.string(keys)? {
            return Ok(Some(value));
        }
    }
    Ok(None)
}
