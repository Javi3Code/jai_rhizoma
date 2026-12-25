//! The `LocalInProcess` tier (FASE 6, S1/S2/S3): the local-model tier behind
//! the non-default `local-inference` Cargo feature.
//!
//! **The backend decision, recorded honestly.** ADR-009 leaves the in-process
//! backend choice (ONNX Runtime via `ort`, Candle, Burn, GGUF) to a benchmark on
//! this repository's own scenario. On this host that benchmark decided against
//! an in-process ML runtime: there are no consented local model files (and
//! nothing is downloaded implicitly), an ML runtime adds a large dependency and
//! build-cost delta to a crate whose default build is three crates wide, and the
//! local `jai-inference` / omlx proxy at `http://127.0.0.1:8082/v1` already
//! serves the candidate models (`Qwen3-Embedding-0.6B-4bit-DWQ`,
//! `Qwen3-Embedding-8B-4bit-DWQ`, `Qwen3-Reranker-0.6B`) with CPU/GPU placement
//! handled by the proxy. So this feature formalises **the local proxy as the
//! local-model tier**: `ProviderKind::LocalInProcess`, keyless over loopback,
//! consent-gated, CPU-first, zero new crates. The trait boundary keeps a future
//! in-process runtime a reversible swap.
//!
//! **Consent gate.** A model is used only when it is recorded in the closed
//! manifest table below *and* present in the [`ConsentRegistry`] with a matching
//! digest, decided by the existing [`ModelAcquisition`] policy. Nothing is
//! downloaded; an unconsented or mismatched model is refused before any socket
//! is opened.
//!
//! **CPU-first.** The defaults are the smaller CPU models
//! ([`DEFAULT_LOCAL_EMBED_MODEL`], [`DEFAULT_LOCAL_RERANK_MODEL`]); the larger
//! embedding model is a GPU-opt-in tier model and is refused unless
//! `gpu_opt_in` is set. Device placement belongs to the proxy: this crate
//! performs no GPU probe and reports that status honestly
//! ([`GPU_DETECTION_STATUS`]).
//!
//! **Never fails hard.** Every refusal is a closed [`ProviderError`]; a call
//! failure degrades to the deterministic floor ([`LocalHashEmbedder`] /
//! [`PassthroughReranker`]) and reports a closed [`Degradation`]
//! (`embed_or_floor`, `rerank_or_floor`, [`resolve_tier`]). Every call carries
//! an explicit timeout and a per-call budget.

use std::path::PathBuf;
use std::time::Duration;

use crate::config::{
    DEFAULT_LOOPBACK_BASE_URL, DEFAULT_MAX_RETRIES, DEFAULT_MAX_RETRY_WAIT_SECONDS,
    DEFAULT_TIMEOUT_SECONDS, ProviderConfig, is_loopback_endpoint,
};
use crate::deterministic::{LocalHashEmbedder, PassthroughReranker};
use crate::error::{ProviderError, ProviderResult, degradation_of};
use crate::loopback::LoopbackProvider;
use crate::models::{
    ConsentRegistry, ModelAcquisition, ModelAvailability, ModelCapability, ModelManifest,
};
use crate::provider::{EmbedRequest, Embedder, RerankRequest, Reranker};
use crate::types::{CapabilityKind, Degradation, Embedding, ProviderKind, RerankScore};

/// The provider name the local tier reports in explanation traces.
pub const LOCAL_INFERENCE_NAME: &str = "local-inference";

/// The CPU-first default embedding model served by the local proxy.
pub const DEFAULT_LOCAL_EMBED_MODEL: &str = "Qwen3-Embedding-0.6B-4bit-DWQ";

/// The CPU-first default rerank model served by the local proxy.
pub const DEFAULT_LOCAL_RERANK_MODEL: &str = "Qwen3-Reranker-0.6B";

/// The larger embedding model: recorded, but a GPU-opt-in tier model that is
/// refused unless `gpu_opt_in` is explicitly set.
pub const GPU_OPT_IN_EMBED_MODEL: &str = "Qwen3-Embedding-8B-4bit-DWQ";

/// Where the recorded manifests come from: the local loopback proxy. Nothing is
/// downloaded, so the source names the serving endpoint, not a download URL.
pub const LOCAL_MODEL_SOURCE: &str = "loopback:omlx";

/// Default bound on the texts of one embedding call.
pub const DEFAULT_MAX_BATCH: usize = 32;

/// Default bound on the documents of one rerank call.
pub const DEFAULT_MAX_DOCUMENTS: usize = 64;

/// GPU detection status as this crate can honestly report it: device placement
/// is owned by the local proxy (omlx) and is never probed here.
pub const GPU_DETECTION_STATUS: &str = "omlx-owned; not probed by default";

/// Artifact size recorded when the size is not known to this crate: the
/// artifact lives behind the proxy, and this crate hashes and measures nothing,
/// so it claims no number rather than inventing one.
pub const LOCAL_ARTIFACT_SIZE_UNKNOWN: u64 = 0;

/// Identity digest of the proxy `/v1/models` entry for
/// `Qwen3-Embedding-0.6B-4bit-DWQ`: SHA-256 over
/// `omlx:v1:<id>:<owned_by>:<model_type>:<max_model_len>` (`sha256:6d1e4c8d…`).
pub const MODEL_DIGEST_EMBED_CPU: &str =
    "sha256:6d1e4c8dbb7cbe4aa9ac06ca1c9c4fd134c3abdafe1720ec665ee8674bad6eb4";

/// Identity digest of the proxy `/v1/models` entry for
/// `Qwen3-Embedding-8B-4bit-DWQ`.
pub const MODEL_DIGEST_EMBED_GPU: &str =
    "sha256:089c02e6157cbb2c04ebaf83eebecd73cfd9af1f938f544f45316ee43b58bae4";

/// Identity digest of the proxy `/v1/models` entry for `Qwen3-Reranker-0.6B`.
pub const MODEL_DIGEST_RERANK_CPU: &str =
    "sha256:136e3a127c7dc33670878ac1adaec6f316618163d4b5dfed1c9a64d3039a6e69";

/// Who owns device placement for a recorded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelPlacement {
    /// Runs on the CPU-first path: usable by the default configuration.
    CpuFirst,
    /// A GPU-opt-in tier model: refused unless `gpu_opt_in` is set explicitly.
    GpuOptIn,
}

impl ModelPlacement {
    /// Closed serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CpuFirst => "cpu_first",
            Self::GpuOptIn => "gpu_opt_in",
        }
    }
}

/// GPU detection status as reported by this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuDetection {
    /// The default: the proxy (omlx) owns device placement and this crate
    /// probes nothing.
    ProxyOwnedUnprobed,
    /// The operator opted into the GPU-class models; this crate still probes
    /// no device.
    OptInUnprobed,
}

impl GpuDetection {
    /// Closed serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ProxyOwnedUnprobed => "proxy_owned_unprobed",
            Self::OptInUnprobed => "opt_in_unprobed",
        }
    }
}

/// One recorded local model: its manifest and its placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalModelSpec {
    /// The recorded manifest: id, capability, digest, source and size.
    pub manifest: ModelManifest,
    /// Whether the model is usable by the CPU-first default.
    pub placement: ModelPlacement,
}

/// The closed table of models the local tier may ever use. A model that is not
/// here is refused even when the consent registry names it: a grant cannot
/// widen the recorded table, and nothing is downloaded implicitly.
#[must_use]
pub fn known_local_models() -> Vec<LocalModelSpec> {
    vec![
        LocalModelSpec {
            manifest: ModelManifest::new(
                DEFAULT_LOCAL_EMBED_MODEL,
                ModelCapability::Embedding,
                MODEL_DIGEST_EMBED_CPU,
                LOCAL_MODEL_SOURCE,
                LOCAL_ARTIFACT_SIZE_UNKNOWN,
            ),
            placement: ModelPlacement::CpuFirst,
        },
        LocalModelSpec {
            manifest: ModelManifest::new(
                GPU_OPT_IN_EMBED_MODEL,
                ModelCapability::Embedding,
                MODEL_DIGEST_EMBED_GPU,
                LOCAL_MODEL_SOURCE,
                LOCAL_ARTIFACT_SIZE_UNKNOWN,
            ),
            placement: ModelPlacement::GpuOptIn,
        },
        LocalModelSpec {
            manifest: ModelManifest::new(
                DEFAULT_LOCAL_RERANK_MODEL,
                ModelCapability::Rerank,
                MODEL_DIGEST_RERANK_CPU,
                LOCAL_MODEL_SOURCE,
                LOCAL_ARTIFACT_SIZE_UNKNOWN,
            ),
            placement: ModelPlacement::CpuFirst,
        },
    ]
}

/// The recorded specification of `model_id` for `capability`, when the closed
/// table carries one. A model serves only the capability it was recorded for.
#[must_use]
pub fn local_model_spec(model_id: &str, capability: ModelCapability) -> Option<LocalModelSpec> {
    known_local_models().into_iter().find(|spec| {
        spec.manifest.id == model_id && spec.manifest.capability == capability
    })
}

/// The configuration of the local tier: endpoint, model selection, timeout,
/// per-call budgets, the GPU opt-in and the retry policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalInferenceConfig {
    /// The loopback endpoint of the local proxy, trailing slash normalised away.
    pub base_url: String,
    /// Embedding model selection.
    pub embed_model: String,
    /// Rerank model selection.
    pub rerank_model: String,
    /// Per-call timeout.
    pub timeout: Duration,
    /// Bound on the texts of one embedding call.
    pub max_batch: usize,
    /// Bound on the documents of one rerank call.
    pub max_documents: usize,
    /// Explicit opt-in for the GPU-class models. Off by default: CPU-first.
    pub gpu_opt_in: bool,
    /// Bounded retry count for transient HTTP statuses.
    pub max_retries: u32,
    /// Cap on one retry wait.
    pub max_retry_wait: Duration,
}

impl LocalInferenceConfig {
    /// The shipped CPU-first configuration: the loopback proxy, the smaller
    /// embedding and rerank models, no GPU opt-in, the audited timeout and
    /// retry policy and the default per-call budgets.
    #[must_use]
    pub fn default_local() -> Self {
        Self {
            base_url: DEFAULT_LOOPBACK_BASE_URL.to_string(),
            embed_model: DEFAULT_LOCAL_EMBED_MODEL.to_string(),
            rerank_model: DEFAULT_LOCAL_RERANK_MODEL.to_string(),
            timeout: Duration::from_secs_f64(DEFAULT_TIMEOUT_SECONDS),
            max_batch: DEFAULT_MAX_BATCH,
            max_documents: DEFAULT_MAX_DOCUMENTS,
            gpu_opt_in: false,
            max_retries: DEFAULT_MAX_RETRIES,
            max_retry_wait: Duration::from_secs_f64(DEFAULT_MAX_RETRY_WAIT_SECONDS),
        }
    }

    /// Selects the embedding and rerank models explicitly.
    #[must_use]
    pub fn with_models(mut self, embed_model: &str, rerank_model: &str) -> Self {
        self.embed_model = embed_model.to_string();
        self.rerank_model = rerank_model.to_string();
        self
    }

    /// The explicit GPU opt-in for the GPU-class models.
    #[must_use]
    pub fn with_gpu_opt_in(mut self) -> Self {
        self.gpu_opt_in = true;
        self
    }

    /// The GPU detection status this configuration reports: never a probe.
    #[must_use]
    pub fn gpu_detection(&self) -> GpuDetection {
        if self.gpu_opt_in {
            GpuDetection::OptInUnprobed
        } else {
            GpuDetection::ProxyOwnedUnprobed
        }
    }
}

impl Default for LocalInferenceConfig {
    fn default() -> Self {
        Self::default_local()
    }
}

/// The local-model tier: consent-gated, CPU-first, keyless over loopback.
#[derive(Debug, Clone)]
pub struct LocalInferenceProvider {
    config: LocalInferenceConfig,
    embed_spec: LocalModelSpec,
    rerank_spec: LocalModelSpec,
    consent: ConsentRegistry,
    client: LoopbackProvider,
}

impl LocalInferenceProvider {
    /// Resolves the local tier from its configuration and the consent registry.
    ///
    /// # Errors
    ///
    /// * [`ProviderError::EndpointNotLoopback`] when the endpoint is not a
    ///   loopback host — the local tier speaks to a local endpoint only.
    /// * [`ProviderError::Unavailable`] when a configured model is not in the
    ///   recorded manifest table.
    /// * [`ProviderError::Unsupported`] when a GPU-opt-in model is configured
    ///   without the explicit opt-in.
    ///
    /// Consent is a runtime gate, not a construction error: a provider with an
    /// unconsented model exists, reports `is_available() == false` and refuses
    /// every call with [`ProviderError::ConsentRequired`].
    pub fn from_config(
        config: LocalInferenceConfig,
        consent: ConsentRegistry,
    ) -> ProviderResult<Self> {
        if !is_loopback_endpoint(&config.base_url) {
            return Err(ProviderError::EndpointNotLoopback {
                capability: CapabilityKind::Embed,
                url: config.base_url.clone(),
            });
        }
        let embed_spec = resolve_spec(
            CapabilityKind::Embed,
            &config.embed_model,
            ModelCapability::Embedding,
            &config,
        )?;
        let rerank_spec = resolve_spec(
            CapabilityKind::Rerank,
            &config.rerank_model,
            ModelCapability::Rerank,
            &config,
        )?;
        let client = LoopbackProvider::from_config(client_config(&config))?;
        Ok(Self {
            config,
            embed_spec,
            rerank_spec,
            consent,
            client,
        })
    }

    /// The resolved configuration.
    #[must_use]
    pub fn config(&self) -> &LocalInferenceConfig {
        &self.config
    }

    /// The embedding model in use.
    #[must_use]
    pub fn embed_model(&self) -> &str {
        &self.embed_spec.manifest.id
    }

    /// The rerank model in use.
    #[must_use]
    pub fn rerank_model(&self) -> &str {
        &self.rerank_spec.manifest.id
    }

    /// Human-readable provider name.
    #[must_use]
    pub fn name(&self) -> String {
        LOCAL_INFERENCE_NAME.to_string()
    }

    /// Whether the embedding model is usable right now: recorded, allowed by
    /// the placement policy and consented. Cheap and offline: no network probe.
    #[must_use]
    pub fn embed_is_available(&self) -> bool {
        self.gate(&self.embed_spec).is_ok()
    }

    /// Whether the rerank model is usable right now, by the same rule.
    #[must_use]
    pub fn rerank_is_available(&self) -> bool {
        self.gate(&self.rerank_spec).is_ok()
    }

    /// Whether the provider can be used right now (the embedding capability).
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.embed_is_available()
    }

    /// The consent gate over both capabilities, in capability order.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::ConsentRequired`] or
    /// [`ProviderError::ConsentDigestMismatch`] for the first model that is not
    /// consented with a matching digest.
    pub fn consent_gate(&self) -> ProviderResult<()> {
        self.gate(&self.embed_spec)?;
        self.gate(&self.rerank_spec)
    }

    /// The consent gate for one model: the recorded manifest must be consented
    /// with a matching digest. Never opens a socket and never downloads.
    fn gate(&self, spec: &LocalModelSpec) -> ProviderResult<()> {
        let availability = ModelAvailability::Present {
            path: endpoint_locator(&self.config.base_url, &spec.manifest.id),
        };
        ModelAcquisition::new(&self.consent)
            .decide(&spec.manifest, availability)
            .map(|_| ())
    }

    fn check_budget(
        &self,
        capability: CapabilityKind,
        count: usize,
        budget: usize,
        what: &str,
    ) -> ProviderResult<()> {
        if count > budget {
            return Err(ProviderError::BudgetExceeded {
                capability,
                detail: format!(
                    "{count} {what} exceed the per-call budget of {budget} for the local tier"
                ),
            });
        }
        Ok(())
    }

    /// Embeds, or answers with the deterministic floor and the closed reason of
    /// the failure. Never fails hard: the floor always answers.
    #[must_use]
    pub fn embed_or_floor(&self, request: &EmbedRequest) -> (Vec<Embedding>, Option<Degradation>) {
        match self.embed(request) {
            Ok(embeddings) => (embeddings, None),
            Err(error) => {
                let embeddings = LocalHashEmbedder::new()
                    .embed(request)
                    .unwrap_or_default();
                (
                    embeddings,
                    Some(degradation_for(CapabilityKind::Embed, &error)),
                )
            }
        }
    }

    /// Reranks, or answers with the deterministic floor and the closed reason
    /// of the failure. Never fails hard: the floor always answers.
    #[must_use]
    pub fn rerank_or_floor(&self, request: &RerankRequest) -> (Vec<RerankScore>, Option<Degradation>) {
        match self.rerank(request) {
            Ok(scores) => (scores, None),
            Err(error) => {
                let scores = PassthroughReranker.rerank(request).unwrap_or_default();
                (
                    scores,
                    Some(degradation_for(CapabilityKind::Rerank, &error)),
                )
            }
        }
    }

    fn embed(&self, request: &EmbedRequest) -> ProviderResult<Vec<Embedding>> {
        if request.texts.is_empty() {
            return Ok(Vec::new());
        }
        self.check_budget(
            CapabilityKind::Embed,
            request.texts.len(),
            self.config.max_batch,
            "texts",
        )?;
        self.gate(&self.embed_spec)?;
        self.client.embed(request)
    }

    fn rerank(&self, request: &RerankRequest) -> ProviderResult<Vec<RerankScore>> {
        if request.documents.is_empty() {
            return Ok(Vec::new());
        }
        self.check_budget(
            CapabilityKind::Rerank,
            request.documents.len(),
            self.config.max_documents,
            "documents",
        )?;
        self.gate(&self.rerank_spec)?;
        self.client.rerank(request)
    }
}

impl Embedder for LocalInferenceProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::LocalInProcess
    }

    fn name(&self) -> String {
        LocalInferenceProvider::name(self)
    }

    fn is_available(&self) -> bool {
        LocalInferenceProvider::is_available(self)
    }

    fn embed(&self, request: &EmbedRequest) -> ProviderResult<Vec<Embedding>> {
        LocalInferenceProvider::embed(self, request)
    }
}

impl Reranker for LocalInferenceProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::LocalInProcess
    }

    fn name(&self) -> String {
        LocalInferenceProvider::name(self)
    }

    fn is_available(&self) -> bool {
        LocalInferenceProvider::rerank_is_available(self)
    }

    fn rerank(&self, request: &RerankRequest) -> ProviderResult<Vec<RerankScore>> {
        LocalInferenceProvider::rerank(self, request)
    }
}

/// The resolved choice between the local tier and the deterministic floor: a
/// value, never a failure. [`TierResolution::Deterministic`] carries the closed
/// reason the local tier was not selected.
#[derive(Debug, Clone)]
pub enum TierResolution {
    /// The local tier is configured, allowed and consented.
    Local(Box<LocalInferenceProvider>),
    /// The deterministic floor answers and the closed reason is reported.
    Deterministic(Degradation),
}

/// Resolves the local tier, degrading to the deterministic floor with the
/// closed reason instead of failing. Never returns an error and never panics.
#[must_use]
pub fn resolve_tier(config: LocalInferenceConfig, consent: ConsentRegistry) -> TierResolution {
    let provider = match LocalInferenceProvider::from_config(config, consent) {
        Ok(provider) => provider,
        Err(error) => return TierResolution::Deterministic(degradation_of(&error)),
    };
    if let Err(error) = provider.gate(&provider.embed_spec) {
        return TierResolution::Deterministic(degradation_for(CapabilityKind::Embed, &error));
    }
    if let Err(error) = provider.gate(&provider.rerank_spec) {
        return TierResolution::Deterministic(degradation_for(CapabilityKind::Rerank, &error));
    }
    TierResolution::Local(Box::new(provider))
}

/// The recorded manifest of `model_id` for `model_capability`, refused when it
/// is not recorded or when the placement policy does not allow it.
fn resolve_spec(
    capability: CapabilityKind,
    model_id: &str,
    model_capability: ModelCapability,
    config: &LocalInferenceConfig,
) -> ProviderResult<LocalModelSpec> {
    let spec = local_model_spec(model_id, model_capability).ok_or_else(|| {
        ProviderError::Unavailable {
            capability,
            detail: format!(
                "local model `{model_id}` is not a recorded {} manifest: only a recorded and \
                 consented model can be used, and nothing is downloaded implicitly",
                model_capability.as_str()
            ),
        }
    })?;
    if spec.placement == ModelPlacement::GpuOptIn && !config.gpu_opt_in {
        return Err(ProviderError::Unsupported {
            capability,
            detail: format!(
                "local model `{model_id}` is a GPU-opt-in model: set gpu_opt_in to use it (the \
                 default is CPU-first)"
            ),
        });
    }
    Ok(spec)
}

/// The availability value of a model served by the configured loopback
/// endpoint: the artifact is already there (on the proxy), so no acquisition is
/// needed. The value is an endpoint locator, not a filesystem path — this crate
/// never probes the filesystem.
fn endpoint_locator(base_url: &str, model_id: &str) -> PathBuf {
    PathBuf::from(format!("{base_url}#model={model_id}"))
}

/// The inner client configuration of the local tier: the same loopback endpoint
/// for both capabilities, the selected models, keyless (no credential is ever
/// attached), the local-only guard on.
fn client_config(config: &LocalInferenceConfig) -> ProviderConfig {
    ProviderConfig {
        embed_base_url: config.base_url.clone(),
        embed_model: config.embed_model.clone(),
        embed_api_key: None,
        rerank_base_url: config.base_url.clone(),
        rerank_model: config.rerank_model.clone(),
        rerank_api_key: None,
        timeout: config.timeout,
        max_retries: config.max_retries,
        max_retry_wait: config.max_retry_wait,
        local_only: true,
    }
}

/// The degradation record of an error, stamped with the capability that was
/// asked for.
fn degradation_for(capability: CapabilityKind, error: &ProviderError) -> Degradation {
    let mut degradation = degradation_of(error);
    degradation.capability = capability;
    degradation
}
