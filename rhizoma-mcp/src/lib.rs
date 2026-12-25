//! `rhizoma-mcp` — the stdio JSON-RPC 2.0 MCP transport (FASE 4, task T2).
//!
//! The server exposes the six frozen tool names over stdio — `smart_search`,
//! `find_related`, `build_context`, `prospective_due`, `transactive_who_knows`
//! and `schema_derive` — with their frozen input schemas and frozen result
//! keys, the capability switches (`RHIZOMA_ENABLE_<TOOL>`, legacy
//! `JAI_CTX_ENABLE_<TOOL>`, then the settings files) and the inert-by-default
//! output guardrail hook.
//!
//! **Transport only (ADR-003 rule 4).** Every decision lives in
//! `rhizoma-domain` types and in the service layer / pure engines the tools
//! call:
//!
//! - `smart_search` and `build_context` → the `rhizoma-server` service layer
//!   (`AppState::search`, `AppState::build_context`), which owns the adaptive
//!   retrieval engine and the token-budgeted context assembler;
//! - `prospective_due` → `rhizoma_memory::prospective` (the pure intention
//!   engine);
//! - `transactive_who_knows` → `rhizoma_memory::transactive` (the pure
//!   who-knows-what index);
//! - `schema_derive` → `rhizoma_context::gist` + `rhizoma_context::schema_metrics`;
//! - `find_related` → the audited empty-result contract of a build without a
//!   semantic neighbourhood port, recorded read-only with its closed reason.
//!
//! **Process-level bounded cache.** The composed retrieval providers carry the
//! FIFO-4 candidate-pool cache ([`cache`]) keyed by the store's O(1) content
//! fingerprint, so a repeated query over an unchanged corpus reuses the built
//! pool and a committed write invalidates by construction. Nothing is
//! persisted.
//!
//! **Security and privacy.** No network, no listener, no daemon: the transport
//! reads stdin and writes stdout. Diagnostics go through the redacting
//! observer handle; stdout carries only JSON-RPC documents. The guardrail
//! ([`guardrail`]) is inert by default and, when enabled, fences every string
//! field of a result and reports each finding by field path and rule.

#![forbid(unsafe_code)]

pub mod cache;
pub mod error;
pub mod guardrail;
pub mod protocol;
pub mod server;
pub mod tools;

pub use cache::{CacheStats, CachedRecordProvider, CandidateCache, MAX_CACHE_ENTRIES};
pub use error::{
    INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, McpError, McpResult,
    PARSE_ERROR,
};
pub use guardrail::{
    EXCERPT_LIMIT, GuardFlag, GuardMetadata, GuardMode, Guarded, MODES, NEUTRALIZED_TOKEN,
    RULE_CONTROL_CHARS, RULE_CREDENTIAL, RULE_EXFILTRATION, RULE_FENCE_BREAKOUT,
    RULE_INSTRUCTION_OVERRIDE, RULE_ROLE_MARKER, STRIP_TOKEN, Sanitized, WRAPPER_CLOSE,
    WRAPPER_OPEN, guard_result, sanitize, scan,
};
pub use protocol::{
    LineOutcome, MAX_LINE_BYTES, PROTOCOL_VERSION, SERVER_NAME, SERVER_VERSION,
};
pub use server::McpServer;
pub use tools::{
    DEFAULT_FIND_RELATED_TOP_K, MULTI_AGENT_TOOL_ORDER, TOOL_ORDER, disabled_tool_message,
    enabled_descriptors, enabled_tool_names, multi_agent_descriptors, published_descriptors,
    tool_descriptors, tool_enabled,
};
