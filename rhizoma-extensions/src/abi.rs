//! ABI version negotiation (ADR-010).
//!
//! The host implements exactly one extension ABI version. A manifest declaring a
//! different version is refused **loudly** at load time, before anything is
//! compiled, instantiated or registered — the same convention as the
//! version-gated sidecars: a mismatch is an error value, never a silent fallback.

use crate::error::{ExtensionError, ExtensionResult};
use crate::ids::ExtensionId;

/// The extension ABI version implemented by this host.
pub const ABI_VERSION: u32 = 1;

/// Checks the ABI version declared by a plugin against [`ABI_VERSION`].
///
/// Returns [`ExtensionError::AbiVersionMismatch`] when they differ, naming both
/// versions so the refusal is actionable.
pub fn check_abi_version(extension: &ExtensionId, declared: u32) -> ExtensionResult<()> {
    if declared == ABI_VERSION {
        return Ok(());
    }
    Err(ExtensionError::AbiVersionMismatch {
        extension: extension.clone(),
        declared,
        expected: ABI_VERSION,
    })
}
