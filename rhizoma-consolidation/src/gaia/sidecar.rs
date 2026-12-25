//! The contradiction invalidation sidecar (`invalidations.json`).
//!
//! The sidecar records the logical invalidations binding contradiction verdicts
//! justify: the earlier record keeps its history and its content, and is named
//! as invalidated by the later one with the closed verdict kind.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gaia::config::GaiaConfig;
use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::layout::GaiaLayout;

/// The closed sidecar document version.
pub const INVALIDATIONS_VERSION: u32 = 1;

/// One invalidation entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvalidationEntry {
    /// The record whose validity closed.
    pub id: String,
    /// The record that supersedes or contradicts it.
    pub superseded_by: String,
    /// Closed verdict kind (`temporal_change` or `contradiction`).
    pub kind: String,
    /// Lexical rule that fired, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_id: Option<String>,
    /// Deterministic confidence, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    /// ISO-8601 instant the verdict was recorded at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_at: Option<String>,
}

impl InvalidationEntry {
    /// The dedup identity of an entry.
    #[must_use]
    pub fn identity(&self) -> (&str, &str, &str) {
        (&self.id, &self.superseded_by, &self.kind)
    }
}

/// The sidecar document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SidecarDocument {
    version: u32,
    invalidations: Vec<InvalidationEntry>,
}

/// Loads the sidecar entries; a missing file is empty and an unreadable one is
/// treated as an empty cache sibling.
#[must_use]
pub fn load(layout: &GaiaLayout) -> Vec<InvalidationEntry> {
    let Ok(Some(text)) = GaiaLayout::read_text_if_present(&layout.invalidations_file()) else {
        return Vec::new();
    };
    let Ok(payload) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    let Some(invalidations) = payload.get("invalidations") else {
        return Vec::new();
    };
    serde_json::from_value::<Vec<InvalidationEntry>>(invalidations.clone()).unwrap_or_default()
}

/// The reserved bytes of a sidecar write, before the atomic write happens.
pub fn reserve_bytes(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    entries: &[InvalidationEntry],
) -> GaiaResult<()> {
    let document = SidecarDocument {
        version: INVALIDATIONS_VERSION,
        invalidations: entries.to_vec(),
    };
    let encoded = serde_json::to_vec_pretty(&document)
        .map_err(|error| GaiaError::invalid(format!("invalidation sidecar: {error}")))?;
    layout.reserve(config, encoded.len() as u64 + 16, "invalidation sidecar")
}

/// Writes the sidecar atomically under the total disk budget.
pub fn save(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    entries: &[InvalidationEntry],
) -> GaiaResult<()> {
    let document = SidecarDocument {
        version: INVALIDATIONS_VERSION,
        invalidations: entries.to_vec(),
    };
    let mut data = serde_json::to_vec_pretty(&document)
        .map_err(|error| GaiaError::invalid(format!("invalidation sidecar: {error}")))?;
    data.push(b'\n');
    let previous = std::fs::metadata(layout.invalidations_file())
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let delta = (data.len() as u64).saturating_sub(previous);
    if delta > 0 {
        layout.reserve(config, delta, "invalidation sidecar")?;
    }
    layout.atomic_write(&layout.invalidations_file(), &data)
}
