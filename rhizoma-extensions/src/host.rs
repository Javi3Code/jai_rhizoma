//! Host-function surface of the extension sandbox (ADR-010, §2.14).
//!
//! Host functions are the **only** way an extension reaches the store: the
//! sandbox gives a plugin no filesystem, no sockets, no environment and no clock
//! beyond the host's injected one. This module declares the backend contract the
//! host functions call, the attributed write request, the audit vocabulary and the
//! provenance attribution that stamps every extension write with its
//! [`ExtensionId`].

use std::sync::{Arc, Mutex};

use rhizoma_domain::{AgentId, Contribution, OpKind, Provenance, SourceRef, Timestamp};

use crate::capability::ScopeFilter;
use crate::error::{ExtensionError, ExtensionResult};
use crate::ids::{ConnectorId, ExtensionId, KindId, StrategyId, ToolId};
use crate::limits::LimitKind;

/// Prefix used for the actor identity attributed to extension writes.
pub const EXTENSION_ACTOR_PREFIX: &str = "extension:";

/// The system name stamped on provenance written by an extension.
pub const EXTENSION_SOURCE_SYSTEM: &str = "extension";

/// The actor identity attributed in the provenance chain for an extension write.
pub fn extension_actor(extension: &ExtensionId) -> ExtensionResult<AgentId> {
    AgentId::new(format!("{EXTENSION_ACTOR_PREFIX}{extension}")).map_err(|error| {
        ExtensionError::Host {
            function: "provenance",
            detail: error.to_string(),
        }
    })
}

/// The source reference stamped on provenance written by an extension: the
/// source system and the `original_key` carrying the [`ExtensionId`].
pub fn extension_source(extension: &ExtensionId) -> ExtensionResult<SourceRef> {
    SourceRef::new(
        EXTENSION_SOURCE_SYSTEM,
        None,
        Some(extension.as_str().to_string()),
    )
    .map_err(|error| ExtensionError::Host {
        function: "provenance",
        detail: error.to_string(),
    })
}

/// Builds the provenance chain of a write performed by an extension: the
/// extension's [`ExtensionId`] is both the attributed actor and the source
/// `original_key`, so an extension write is always distinguishable in the chain.
pub fn extension_write_provenance(
    extension: &ExtensionId,
    at: Timestamp,
) -> ExtensionResult<Provenance> {
    let source = extension_source(extension)?;
    let actor = extension_actor(extension)?;
    let contribution = Contribution::new(actor, at, OpKind::Create, Some(source.clone()));
    let provenance = Provenance::new(source).with_contribution(contribution);
    provenance
        .validate()
        .map_err(|error| ExtensionError::Host {
            function: "provenance",
            detail: error.to_string(),
        })?;
    Ok(provenance)
}

/// A paged read request issued by the host on behalf of an extension.
///
/// The read is always bounded (`len` is capped by the manifest response ceiling)
/// and always filtered by the granted scope; there is no open cursor.
#[derive(Debug, Clone, Copy)]
pub struct ReadPageRequest<'a> {
    /// Extension that issued the read.
    pub extension: &'a ExtensionId,
    /// Page key.
    pub key: &'a str,
    /// Byte offset inside the page.
    pub offset: u32,
    /// Requested byte length (already checked against the response ceiling).
    pub len: u32,
    /// Scope filter of the granted `ReadMemory` capability.
    pub filter: &'a ScopeFilter,
}

/// A scoped write request issued by the host on behalf of an extension.
#[derive(Debug, Clone)]
pub struct WriteRecordRequest<'a> {
    /// Extension that issued the write.
    pub extension: &'a ExtensionId,
    /// Record payload supplied by the extension.
    pub payload: &'a str,
    /// Attributed provenance chain already stamped with the extension id.
    pub provenance: Provenance,
    /// Scope filter of the granted `WriteMemory` capability.
    pub filter: &'a ScopeFilter,
}

/// The host-side services the sandboxed host functions delegate to.
///
/// Implementations own the store, the retrieval strategies and the tool registry;
/// the sandbox only calls them after checking the granted capability. Every method
/// returns a bounded error string on failure; the host never panics on a backend
/// error.
pub trait ExtensionBackend: Send {
    /// Reads a bounded page of a record visible in the request's scope filter.
    fn read_page(&mut self, request: ReadPageRequest<'_>) -> Result<Vec<u8>, String>;
    /// Writes a record attributed to the extension in the request's provenance.
    fn write_record(&mut self, request: WriteRecordRequest<'_>) -> Result<String, String>;
    /// Registers a retrieval strategy contributed by an extension.
    fn register_strategy(
        &mut self,
        extension: &ExtensionId,
        strategy: &StrategyId,
    ) -> Result<(), String>;
    /// Registers a memory kind contributed by an extension.
    fn register_kind(&mut self, extension: &ExtensionId, kind: &KindId) -> Result<(), String>;
    /// Registers an agent tool provided by an extension.
    fn provide_tool(&mut self, extension: &ExtensionId, tool: &ToolId) -> Result<(), String>;
    /// Registers a connector provided by an extension.
    fn provide_connector(
        &mut self,
        extension: &ExtensionId,
        connector: &ConnectorId,
    ) -> Result<(), String>;
}

/// A backend shared between the sandbox host and its caller (tests, services).
pub type SharedBackend = Arc<Mutex<dyn ExtensionBackend + Send>>;

/// Decision recorded in the host audit log for one host-function call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditDecision {
    /// The capability was granted and the call reached the backend.
    Allowed,
    /// The capability was not granted; the call was refused before the backend.
    Denied(String),
    /// A resource limit stopped the call.
    Limited(LimitKind),
}

/// One host-function call attempt recorded in the audit log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostAuditEntry {
    /// Host function name (`read_page`, `write_record`, …).
    pub function: &'static str,
    /// What the host decided.
    pub decision: AuditDecision,
}
