//! `rhizoma-ai` — the local-first AI provider layer (ADR-009, FASE 3).
//!
//! One capability-oriented trait family ([`Embedder`], [`Reranker`],
//! [`Completer`], [`EntityExtractor`]) with a provider **tier** model
//! ([`ProviderKind`]), the audited configuration and credential rules
//! ([`ProviderConfig`]), a deterministic offline floor ([`LocalHashEmbedder`],
//! [`PassthroughReranker`], [`ExtractiveCompleter`], [`RuleEntityExtractor`]),
//! the loopback HTTP tier ([`LoopbackProvider`]) and the consent-gated model
//! policy ([`ModelAcquisition`], [`ConsentRegistry`]).
//!
//! **The floor.** No trait here is ever required by the storage or memory path
//! and the keyword path answers with no provider and no network; a failed
//! provider call maps to a closed `DegradedReason` ([`degradation_of`]) and
//! never fails a basic operation.
//!
//! **Local-only, keyless loopback.** With the guard on, any non-loopback
//! endpoint is refused at resolution and again at the client's construction
//! boundary. A loopback endpoint (`localhost`, `127.0.0.1`, `::1`) is called
//! keyless with no `Authorization` header; a remote endpoint without a key is
//! refused loudly with the audited `missing_credential_message` wording. Keys
//! are read from the environment only and are never rendered.
//!
//! **No implicit downloads.** [`AUTOMATIC_DOWNLOADS`] is `false`: a model is
//! used only when present and listed in the [`ConsentRegistry`]; a granted
//! consent for an absent artifact yields a permit the caller must act on.
//!
//! **Build weight.** Default build: `rhizoma-domain`, `serde_json` and
//! `thiserror` only — no ML runtime, no HTTP crate. The loopback tier ships a
//! bounded std-only HTTP/1.1 client for loopback plain HTTP; an `https://`
//! endpoint or a non-loopback host is refused loudly, and the remote tier's TLS
//! transport is an opt-in build choice outside this crate's default features.
//!
//! **The local-model tier (FASE 6).** The non-default `local-inference` feature
//! adds `local_inference`: `ProviderKind::LocalInProcess`, formalised on the
//! local loopback proxy, consent-gated, CPU-first and keyless — still zero new
//! crates, and the default build stays byte-identical without it.

#![forbid(unsafe_code)]

pub mod config;
pub mod deterministic;
pub mod error;
#[cfg(feature = "local-inference")]
pub mod local_inference;
pub mod loopback;
pub mod models;
pub mod pacing;
pub mod provider;
pub mod types;

pub use config::{
    Capabilities, DEFAULT_EMBED_MODEL, DEFAULT_LOOPBACK_BASE_URL, DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_RETRY_WAIT_SECONDS, DEFAULT_RERANK_MODEL, DEFAULT_TIMEOUT_SECONDS,
    EMBED_API_KEY_ENV_CHAIN, LOCAL_ONLY_ENV, LOOPBACK_HOSTS, MAX_RETRIES_ENV_CHAIN,
    MAX_RETRY_WAIT_ENV_CHAIN, PROVIDER_NAME, ProviderConfig, RERANK_API_KEY_ENV_CHAIN,
    TIMEOUT_ENV_CHAIN, endpoint_host, is_loopback_endpoint, provider_kind_for_endpoint,
};
pub use deterministic::{
    CHARS_PER_TOKEN, DEFAULT_COMPLETION_MAX_TOKENS, EXTRACTIVE_COMPLETER_NAME, ExtractiveCompleter,
    LOCAL_HASH_EMBEDDER_NAME, LOCAL_HASH_EMBEDDING_DIM, LocalHashEmbedder,
    PASSTHROUGH_RERANKER_NAME, PassthroughReranker, RULE_ENTITY_EXTRACTOR_NAME,
    RuleEntityExtractor,
};
pub use error::{ProviderError, ProviderResult, degradation_of};
#[cfg(feature = "local-inference")]
pub use local_inference::{
    DEFAULT_LOCAL_EMBED_MODEL, DEFAULT_LOCAL_RERANK_MODEL, DEFAULT_MAX_BATCH,
    DEFAULT_MAX_DOCUMENTS, GPU_DETECTION_STATUS, GPU_OPT_IN_EMBED_MODEL, GpuDetection,
    LOCAL_ARTIFACT_SIZE_UNKNOWN, LOCAL_INFERENCE_NAME, LOCAL_MODEL_SOURCE, LocalInferenceConfig,
    LocalInferenceProvider, LocalModelSpec, MODEL_DIGEST_EMBED_CPU, MODEL_DIGEST_EMBED_GPU,
    MODEL_DIGEST_RERANK_CPU, ModelPlacement, TierResolution, known_local_models, local_model_spec,
    resolve_tier,
};
pub use loopback::{LoopbackProvider, MAX_BODY_BYTES, MAX_HEADER_BYTES, MAX_STATUS_EXCERPT};
pub use models::{
    AUTOMATIC_DOWNLOADS, AcquisitionDecision, ConsentRecord, ConsentRegistry, ConsentStatus,
    ModelAcquisition, ModelAvailability, ModelCapability, ModelManifest,
};
pub use provider::{
    Completer, Completion, CompletionRequest, EmbedRequest, Embedder, Entity, EntityExtractor,
    ExtractionRequest, RerankRequest, Reranker,
};
pub use types::{
    CapabilityKind, Degradation, EmbedRole, Embedding, ProviderKind, ProviderTier, RerankScore,
};
