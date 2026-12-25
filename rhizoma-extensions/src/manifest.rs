//! Extension manifest: identity, version, ABI version, requested capabilities and
//! resource limits (ADR-010).
//!
//! `requested` is the plugin's *request*, never a grant: the host intersects it
//! with the operator's grant set (see [`crate::registry::ExtensionRegistry`]),
//! so an unknown or over-broad request yields nothing by itself.

use serde::{Deserialize, Serialize};

use crate::capability::CapabilitySet;
use crate::error::{ExtensionError, ExtensionResult, bounded_detail};
use crate::ids::{ExtensionId, SemVer};
use crate::limits::ResourceLimits;

/// Maximum accepted manifest JSON size, in bytes.
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024;

/// Declarative description of an extension, parsed from the plugin's manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtensionManifest {
    /// Validated extension identifier.
    pub id: ExtensionId,
    /// Extension version.
    pub version: SemVer,
    /// ABI version the plugin was built against.
    pub abi_version: u32,
    /// Capabilities the plugin declares it wants; the host grants a subset.
    pub requested: CapabilitySet,
    /// Resource limits the host enforces on every invocation.
    pub limits: ResourceLimits,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    id: String,
    version: String,
    abi_version: u32,
    #[serde(default)]
    requested: Vec<crate::capability::Capability>,
    #[serde(default)]
    limits: Option<ResourceLimits>,
}

impl ExtensionManifest {
    /// Builds a manifest from already-validated parts.
    pub fn new(
        id: ExtensionId,
        version: SemVer,
        abi_version: u32,
        requested: CapabilitySet,
        limits: ResourceLimits,
    ) -> Self {
        Self {
            id,
            version,
            abi_version,
            requested,
            limits,
        }
    }

    /// Parses and validates a manifest from its JSON document.
    ///
    /// Unknown fields, missing required fields, malformed identifiers and
    /// out-of-range limits are all refused with a typed error; a refused manifest
    /// never reaches the sandbox.
    pub fn from_json(source: &str) -> ExtensionResult<Self> {
        if source.len() > MAX_MANIFEST_BYTES {
            return Err(ExtensionError::InvalidManifest(format!(
                "manifest is {} bytes, above the {MAX_MANIFEST_BYTES}-byte ceiling",
                source.len()
            )));
        }
        let raw: RawManifest = serde_json::from_str(source).map_err(|error| {
            ExtensionError::InvalidManifest(bounded_detail(&error.to_string(), 256))
        })?;
        let id = ExtensionId::new(raw.id)?;
        let version = SemVer::parse(&raw.version)?;
        let requested = CapabilitySet::from_iter_capabilities(raw.requested);
        let manifest = Self {
            id,
            version,
            abi_version: raw.abi_version,
            requested,
            limits: raw.limits.unwrap_or_default(),
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Serializes the manifest back to its JSON document.
    pub fn to_json(&self) -> ExtensionResult<String> {
        serde_json::to_string(self)
            .map_err(|error| ExtensionError::InvalidManifest(error.to_string()))
    }

    /// Validates the invariants a parsed manifest must keep.
    pub fn validate(&self) -> ExtensionResult<()> {
        self.limits.validate()?;
        Ok(())
    }
}
