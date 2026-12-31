//! `rhizoma-extensions` — the WebAssembly extension sandbox (ADR-010, §2.14).
//!
//! Extensions are **WebAssembly components executed by Wasmtime**, with no
//! ambient capability:
//!
//! - [`manifest::ExtensionManifest`] — identity, version, ABI version, the
//!   capabilities the plugin *requests* and the [`limits::ResourceLimits`] the
//!   host enforces;
//! - [`capability::Capability`] / [`capability::CapabilitySet`] — a closed
//!   capability vocabulary with **deny-by-default** grants (nothing is granted
//!   unless the operator granted it, and never more than the manifest requested);
//! - [`limits::ResourceLimits`] and [`limits::CallBudget`] — memory ceiling,
//!   per-invocation fuel and epoch deadline, response ceiling and the **global**
//!   extension call budget shared by every extension;
//! - [`abi::ABI_VERSION`] / [`abi::check_abi_version`] — version negotiation with
//!   loud refusal on mismatch;
//! - [`registry::ExtensionRegistry`] — registrations are inert until an explicit
//!   operator grant;
//! - [`host::ExtensionBackend`] — the host-function surface (`read_page`,
//!   `write_record`, `register_strategy`, `register_kind`, `provide_tool`): every
//!   call is checked against the granted capabilities, extension writes are
//!   attributed in the provenance chain with the [`ids::ExtensionId`], and a
//!   plugin error never aborts the host.
//!
//! **Build weight.** Default build: `rhizoma-domain`, `rhizoma-observability`,
//! `serde`, `serde_json` and `thiserror` only — no Wasmtime, no ML runtime. The
//! Wasmtime component sandbox (`sandbox`) is compiled behind the non-default
//! `sandbox` feature; the workspace policy (`rhizoma-domain/tests/workspace_dag.rs`)
//! refuses any default-enabled heavy dependency.

#![forbid(unsafe_code)]

pub mod abi;
pub mod capability;
pub mod error;
pub mod fixtures;
pub mod host;
pub mod ids;
pub mod limits;
pub mod manifest;
pub mod registry;

#[cfg(feature = "sandbox")]
pub mod sandbox;

pub use abi::{ABI_VERSION, check_abi_version};
pub use capability::{Capability, CapabilitySet, ScopeFilter, ScopeKind, Strategy};
pub use error::{ExtensionError, ExtensionResult};
pub use host::{
    AuditDecision, EXTENSION_ACTOR_PREFIX, EXTENSION_SOURCE_SYSTEM, ExtensionBackend,
    HostAuditEntry, ReadPageRequest, SharedBackend, WriteRecordRequest, extension_actor,
    extension_source, extension_write_provenance,
};
pub use ids::{ConnectorId, ExtensionId, KindId, MAX_EXTENSION_ID_LEN, SemVer, StrategyId, ToolId};
pub use limits::{
    CallBudget, DEFAULT_EPOCH_DEADLINE, DEFAULT_FUEL, DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MEMORY_BYTES, LimitKind, MAX_MEMORY_BYTES, MAX_RESPONSE_BYTES, MIN_MEMORY_BYTES,
    ResourceLimits,
};
pub use manifest::{ExtensionManifest, MAX_MANIFEST_BYTES};
pub use registry::{ExtensionRegistry, Registration, RegistrationState};

#[cfg(feature = "sandbox")]
pub use sandbox::{EpochTicker, ExtensionHost, ExtensionRunReport, Loaded, SandboxHost};
