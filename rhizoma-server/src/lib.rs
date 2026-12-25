//! `rhizoma-server` — the composition root, application service layer and
//! loopback HTTP surface (FASE 4, T1).
//!
//! One crate carries the shared state every surface reads (`AppState`: the
//! canonical [`rhizoma_storage::Store`], the unified
//! [`rhizoma_memory::MemoryEngine`], the [`rhizoma_retrieval::Retriever`]
//! providers with the record-set adapter, the context assembler, the resolved
//! [`rhizoma_domain::RhizomaSettings`], the [`rhizoma_observability::ObserverHandle`]
//! and an injectable clock), the service route table (`routes`) and the
//! std-only HTTP/1.1 loopback server (`http::Server`).
//!
//! **Security model (audited Studio rules, preserved head for head).**
//!
//! - Bind: loopback only (`127.0.0.1`, `localhost`, `::1`); a non-loopback
//!   host is refused before any socket exists.
//! - Gate: every request must carry a loopback `Host` (and any `Origin` must
//!   be an `http`/`https` loopback origin), else `403` with the audited
//!   `LOOPBACK_CLIENT_ERROR`.
//! - Default mode: read-only by construction. Every non-GET method is refused
//!   with `405` and the audited `READ_ONLY_REFUSAL_MESSAGE` before routing.
//! - Opt-in admin mode (`ServerConfig::admin`, never default): a per-session
//!   random token (`Server::admin_token`, printed only to the local console by
//!   the host) is required in the `X-Rhizoma-Admin-Token` header (`403`
//!   otherwise). The closed write allowlist is the two audited Gaia admin
//!   mutations (`/api/admin/gaia/apply`, `/api/admin/gaia/restore`) plus the
//!   REST API write routes (`/api/records`, `/api/context`); every other POST
//!   is `403` naming the allowlist.
//! - Bounded: request line, header block, header count, 64 KiB admin body,
//!   socket read/write timeouts and a bounded connection count.
//! - Redaction: request events go through the observer handle, which redacts
//!   by construction; query strings are never recorded and the admin token is
//!   never logged, stored or served by any GET endpoint.
//!
//! **Gaia (FASE 5).** The caretaker (`rhizoma_consolidation::gaia`) is wired
//! through [`gaia`]: the Gaia read views serve the caretaker's real state when
//! a caretaker is configured and its state directory exists (and the audited
//! honest `available: false` payload naming the reason otherwise), and the
//! Gaia admin mutations run the caretaker's own operations behind the admin
//! token, the closed allowlist and the Host/Origin gate; a session with no
//! configured caretaker keeps the audited `503` refusal.
//!
//! **Route checklist.** REST: `GET /api/records/{id}`, `POST /api/records`,
//! `GET /api/search`, `GET|POST /api/context`, `GET /api/config`,
//! `GET /api/stats`, `GET /api/system`. Studio: `/`,
//! `/api/graph`, `/api/episodes`, `/api/episodes/{id}`, `/api/timeline`,
//! `/api/contradictions`, `/api/provenance/{id}`, `/api/backups`,
//! `/api/agent-network`, `/api/gaia/status|review|quarantine|trace|decisions|comparison`,
//! `/api/admin/gaia/preview`, `/api/retrieval-explain`, `/api/retrieval-trace`,
//! `/api/metrics`, `/api/doctor`, `/api/export/view` (plus the additive
//! `/v1/export/view` alias), `POST /api/admin/gaia/apply`,
//! `POST /api/admin/gaia/restore`.

#![forbid(unsafe_code)]

pub mod config;
pub mod envelope;
pub mod error;
pub mod gaia;
pub mod guard;
pub mod http;
pub mod multi_agent;
pub mod observability;
pub mod params;
pub mod providers;
pub mod routes;
pub mod service;
pub mod state;
pub mod studio;
pub mod studio_assets;

pub use config::{
    ADMIN_APPLY_OPS, ADMIN_MUTATION_ROUTES, ADMIN_TOKEN_HEADER, ADMIN_TOKEN_REQUIRED_ERROR,
    API_WRITE_ROUTES, AdminReport, DEFAULT_HOST, DEFAULT_PORT, GAIA_AGENT_BASE_URL_ENV,
    GAIA_AGENT_MODEL_ENV, GAIA_BATCH_SIZE_ENV, GAIA_ENABLED_ENV, GAIA_MAX_STATE_BYTES_ENV,
    GAIA_STATE_DIR_ENV, GAIA_STATE_MISSING_REASON, GAIA_STORE_PATH_ENV,
    GAIA_UNAVAILABLE_ADMIN_ERROR, GAIA_UNAVAILABLE_REASON, GaiaSettings, LEDGER_ENABLED_ENV,
    LEDGER_PATH_ENV, LOOPBACK_CLIENT_ERROR, LOOPBACK_HOSTS, MAX_ADMIN_BODY_BYTES,
    MULTI_AGENT_WRITE_ROUTES, READ_ONLY_REFUSAL_MESSAGE, ServerConfig, ServerFacts,
    UsageLedgerSettings, expand_tilde, expand_tilde_host, host_home_dir, new_admin_token,
    validate_agent_endpoint, validate_host,
};
pub use envelope::{
    AgentEnvelope, ENVELOPE_VERSION, EnvelopeAction, EnvelopeError, EnvelopePayload,
};
pub use error::{ServerError, ServerResult};
pub use gaia::{
    GaiaRuntime, gaia_config_from_settings, gaia_cron_for, gaia_provision_for, map_gaia_error,
};
pub use http::Server;
pub use multi_agent::{
    ConflictVersionView, MultiAgentService, ShareGrantReport, TransferReport, WriteOutcome,
};
pub use providers::{
    LiveEmbeddingSource, LoopbackEmbedderAdapter, LoopbackRerankerAdapter,
    compose_retrieval_providers,
};
pub use routes::Reply;
pub use state::{AppParts, AppState, ContextAssembler, RetrievalProviders, StoreRecordProvider};
