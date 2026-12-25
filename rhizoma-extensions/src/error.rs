//! Typed errors of the extension sandbox (ADR-010, ADR-015).
//!
//! Every variant is a closed, reportable condition. None of them carries record
//! content: only identifiers, capability names, limit names and bounded trap
//! details. A trap is a value returned to the caller, never a panic: the host
//! keeps running.

use thiserror::Error;

use crate::ids::ExtensionId;
use crate::limits::LimitKind;

/// Error returned by manifest validation, capability checks, the sandbox and the
/// extension registry.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ExtensionError {
    /// The manifest failed validation (unknown field, bad identifier, bad limits).
    #[error("invalid extension manifest: {0}")]
    InvalidManifest(String),
    /// An identifier-like value failed validation (blank, oversized, control chars).
    #[error("invalid {kind} identifier: {reason}")]
    InvalidId {
        /// The identifier field that failed validation.
        kind: &'static str,
        /// Why the value was rejected.
        reason: String,
    },
    /// The plugin declares an ABI version the host does not implement. Load is
    /// refused loudly before anything is compiled or registered.
    #[error(
        "ABI version mismatch for extension `{extension}`: plugin declares ABI {declared}, host supports ABI {expected}; refusing to load"
    )]
    AbiVersionMismatch {
        /// Extension that declared the mismatched ABI.
        extension: ExtensionId,
        /// ABI version declared by the plugin manifest.
        declared: u32,
        /// ABI version implemented by this host.
        expected: u32,
    },
    /// A host function was called without the capability that authorizes it.
    #[error("capability denied for extension `{extension}`: `{capability}` was not granted")]
    Denied {
        /// Extension that was denied.
        extension: ExtensionId,
        /// The capability that was missing, e.g. `read_memory`.
        capability: String,
    },
    /// A resource limit stopped the extension (fuel, memory, epoch deadline,
    /// global call budget or response size).
    #[error("resource limit exceeded for extension `{extension}`: {limit}")]
    LimitExceeded {
        /// Extension that hit the limit.
        extension: ExtensionId,
        /// Which limit stopped it.
        limit: LimitKind,
    },
    /// The guest trapped. The trap is contained to the call: the host and the
    /// extension registry stay usable.
    #[error("extension `{extension}` trapped: {detail}; the trap was contained to the call")]
    Trap {
        /// Extension that trapped.
        extension: ExtensionId,
        /// Bounded trap description from the Wasmtime error.
        detail: String,
    },
    /// The component could not be compiled or instantiated.
    #[error("extension `{extension}` could not be loaded: {detail}")]
    Load {
        /// Extension that failed to load.
        extension: ExtensionId,
        /// Bounded load failure detail.
        detail: String,
    },
    /// The Wasmtime engine could not be configured.
    #[error("could not configure the Wasmtime engine: {detail}")]
    Engine {
        /// Bounded engine configuration failure detail.
        detail: String,
    },
    /// The extension is not registered with the host.
    #[error("extension `{extension}` is not registered with this host")]
    NotRegistered {
        /// The unknown extension.
        extension: ExtensionId,
    },
    /// The extension is already registered with the host.
    #[error("extension `{extension}` is already registered with this host")]
    AlreadyRegistered {
        /// The duplicate extension.
        extension: ExtensionId,
    },
    /// A host-side service call failed (the backend rejected the operation).
    #[error("host service `{function}` failed: {detail}")]
    Host {
        /// The host function or backend method that failed.
        function: &'static str,
        /// Bounded failure detail reported by the backend.
        detail: String,
    },
}

/// Convenience result alias for this crate.
pub type ExtensionResult<T> = Result<T, ExtensionError>;

/// Bounds a detail string so errors never carry unbounded guest-controlled text.
pub(crate) fn bounded_detail(raw: &str, max: usize) -> String {
    if raw.len() <= max {
        return raw.to_string();
    }
    let mut end = max;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &raw[..end])
}
