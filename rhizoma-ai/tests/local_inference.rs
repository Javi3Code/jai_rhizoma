//! The `LocalInProcess` tier (FASE 6, S1/S2/S3): a non-default Cargo feature
//! (`local-inference`) formalises the local loopback proxy as the local-model
//! tier.
//!
//! Pinned here, all against loopback mocks (no external network):
//! provider conformance per tier (the same trait contract for the deterministic,
//! loopback-http and local tiers), the consent gate (no request and no download
//! without a grant, digest mismatch refused), CPU-first model policy with
//! explicit GPU opt-in, bounded timeout/budget, and degradation to the
//! deterministic floor with a closed reason (never a hard failure).

#![cfg(feature = "local-inference")]

mod common;

use std::time::{Duration, Instant};

use common::{MockServer, Reply};
use rhizoma_ai::local_inference::{
    DEFAULT_LOCAL_EMBED_MODEL, DEFAULT_LOCAL_RERANK_MODEL, GPU_DETECTION_STATUS,
    GPU_OPT_IN_EMBED_MODEL, GpuDetection, LOCAL_ARTIFACT_SIZE_UNKNOWN, LOCAL_INFERENCE_NAME,
    LOCAL_MODEL_SOURCE, LocalInferenceConfig, LocalInferenceProvider, ModelPlacement,
    TierResolution, known_local_models, local_model_spec, resolve_tier,
};
use rhizoma_ai::{
    AUTOMATIC_DOWNLOADS, Capabilities, CapabilityKind, ConsentRecord, ConsentRegistry,
    EmbedRequest, Embedder, LocalHashEmbedder, LoopbackProvider, MODEL_DIGEST_EMBED_CPU,
    MODEL_DIGEST_EMBED_GPU, MODEL_DIGEST_RERANK_CPU, PassthroughReranker, ProviderConfig,
    ProviderError, ProviderKind, RerankRequest, Reranker,
};
use rhizoma_domain::DegradedReason;

fn granted_registry() -> ConsentRegistry {
    let mut registry = ConsentRegistry::new();
    registry.grant(ConsentRecord::new(
        DEFAULT_LOCAL_EMBED_MODEL,
        MODEL_DIGEST_EMBED_CPU,
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    registry.grant(ConsentRecord::new(
        DEFAULT_LOCAL_RERANK_MODEL,
        MODEL_DIGEST_RERANK_CPU,
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    registry.grant(ConsentRecord::new(
        GPU_OPT_IN_EMBED_MODEL,
        MODEL_DIGEST_EMBED_GPU,
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    registry
}

fn local_config(base_url: String) -> LocalInferenceConfig {
    let mut config = LocalInferenceConfig::default_local();
    config.base_url = base_url;
    config
}

fn local_provider(
    base_url: String,
    mutate: impl FnOnce(&mut LocalInferenceConfig),
) -> LocalInferenceProvider {
    let mut config = local_config(base_url);
    mutate(&mut config);
    LocalInferenceProvider::from_config(config, granted_registry())
        .expect("the consented local config resolves")
}

fn embed_reply() -> Reply {
    Reply::ok_json(
        r#"{"data":[{"index":0,"embedding":[0.5,0.5]},{"index":1,"embedding":[1.0,0.0]}]}"#,
    )
}

fn rerank_reply() -> Reply {
    Reply::ok_json(r#"{"results":[{"index":1,"relevance_score":0.25},{"index":0,"score":0.75}]}"#)
}

// ---------------------------------------------------------------------------
// Provider conformance per tier: one trait contract, three implementations.
// ---------------------------------------------------------------------------

fn assert_embedder_conforms(embedder: &dyn Embedder, texts: &[String]) {
    assert!(
        embedder.kind() != ProviderKind::RemoteHttp,
        "no tier in this suite is the remote tier"
    );
    assert!(!embedder.name().is_empty());
    assert!(embedder.is_available(), "the tier must report availability");

    assert!(
        embedder
            .embed(&EmbedRequest::documents(&[]))
            .expect("an empty batch is a value")
            .is_empty(),
        "an empty batch yields no embedding"
    );
    let embeddings = embedder
        .embed(&EmbedRequest::documents(texts))
        .expect("the tier answers the contract");
    assert_eq!(
        embeddings.len(),
        texts.len(),
        "one vector per input, in order"
    );
    let dim = embeddings[0].dim();
    assert!(dim > 0, "an embedding is never empty");
    for embedding in &embeddings {
        assert_eq!(embedding.dim(), dim, "one shared dimension per batch");
        assert!(
            embedding.values().iter().all(|value| value.is_finite()),
            "every component is finite"
        );
    }
}

fn assert_reranker_conforms(reranker: &dyn Reranker, documents: &[String]) {
    assert!(!reranker.name().is_empty());
    assert!(reranker.is_available());

    assert!(
        reranker
            .rerank(&RerankRequest::new("q", Vec::new()))
            .expect("an empty document list is a value")
            .is_empty(),
        "an empty document list yields no score"
    );
    let scores = reranker
        .rerank(&RerankRequest::new("servidor local", documents.to_vec()))
        .expect("the tier answers the contract");
    assert_eq!(scores.len(), documents.len(), "one score per document");
    let mut indices: Vec<usize> = scores.iter().map(|score| score.index).collect();
    indices.sort_unstable();
    indices.dedup();
    assert_eq!(
        indices.len(),
        documents.len(),
        "indices are unique and in range"
    );
    assert!(
        scores.iter().all(|score| score.score.is_finite()),
        "every score is finite"
    );
}

#[test]
fn the_deterministic_loopback_and_local_tiers_share_one_trait_contract() {
    let texts: Vec<String> = ["servidor local", "receta de paella"]
        .map(String::from)
        .to_vec();
    let documents: Vec<String> = ["un documento", "otro documento"]
        .map(String::from)
        .to_vec();

    // Tier Deterministic.
    assert_eq!(LocalHashEmbedder::new().kind(), ProviderKind::Deterministic);
    assert_embedder_conforms(&LocalHashEmbedder::new(), &texts);
    assert_reranker_conforms(&PassthroughReranker, &documents);

    // Tier LoopbackHttp.
    let loopback_server = MockServer::start(vec![embed_reply(), rerank_reply()]);
    let mut loopback_config = ProviderConfig::default_local();
    loopback_config.embed_base_url = loopback_server.base_url();
    loopback_config.rerank_base_url = loopback_server.base_url();
    let loopback = LoopbackProvider::from_config(loopback_config).expect("valid config");
    assert_eq!(Embedder::kind(&loopback), ProviderKind::LoopbackHttp);
    assert_embedder_conforms(&loopback, &texts);
    assert_reranker_conforms(&loopback, &documents);

    // Tier LocalInProcess.
    let local_server = MockServer::start(vec![embed_reply(), rerank_reply()]);
    let local = local_provider(local_server.base_url(), |_| {});
    assert_eq!(Embedder::kind(&local), ProviderKind::LocalInProcess);
    assert_eq!(Reranker::kind(&local), ProviderKind::LocalInProcess);
    assert_embedder_conforms(&local, &texts);
    assert_reranker_conforms(&local, &documents);
}

// ---------------------------------------------------------------------------
// The local tier speaks keyless to the configured loopback endpoint.
// ---------------------------------------------------------------------------

#[test]
fn the_local_tier_is_named_and_reports_the_local_in_process_kind() {
    let provider = local_provider("http://127.0.0.1:8082/v1".to_string(), |_| {});
    assert_eq!(Embedder::kind(&provider), ProviderKind::LocalInProcess);
    assert_eq!(Reranker::kind(&provider), ProviderKind::LocalInProcess);
    assert_eq!(Embedder::name(&provider), LOCAL_INFERENCE_NAME);
    assert_eq!(Reranker::name(&provider), LOCAL_INFERENCE_NAME);
    assert!(provider.is_available());
}

#[test]
fn local_embed_posts_the_cpu_first_model_keylessly_to_the_loopback_proxy() {
    let server = MockServer::start(vec![embed_reply()]);
    let provider = local_provider(server.base_url(), |_| {});
    let embeddings = provider
        .embed(&EmbedRequest::documents(&[
            "uno".to_string(),
            "dos".to_string(),
        ]))
        .expect("the loopback proxy answers");

    assert_eq!(embeddings[0].values(), &[0.5, 0.5]);
    assert_eq!(embeddings[1].values(), &[1.0, 0.0]);

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/v1/embeddings");
    assert_eq!(
        requests[0].header("authorization"),
        None,
        "the loopback proxy is called with no Authorization header at all"
    );
    let body = requests[0].body_json();
    assert_eq!(body["model"], "Qwen3-Embedding-0.6B-4bit-DWQ");
    assert_eq!(body["input"][0], "uno");
    assert_eq!(body["input"][1], "dos");
}

#[test]
fn local_rerank_posts_the_cpu_first_reranker_keylessly() {
    let server = MockServer::start(vec![rerank_reply()]);
    let provider = local_provider(server.base_url(), |_| {});
    let scores = provider
        .rerank(&RerankRequest::new(
            "servidor",
            vec!["uno".to_string(), "dos".to_string()],
        ))
        .expect("the loopback proxy answers");
    assert_eq!((scores[0].index, scores[0].score), (0, 0.75));
    assert_eq!((scores[1].index, scores[1].score), (1, 0.25));

    let requests = server.requests();
    assert_eq!(requests[0].path, "/v1/rerank");
    assert_eq!(requests[0].header("authorization"), None);
    assert_eq!(requests[0].body_json()["model"], "Qwen3-Reranker-0.6B");
}

// ---------------------------------------------------------------------------
// Consent gate: no request, no download, without a matching grant.
// ---------------------------------------------------------------------------

#[test]
fn nothing_is_downloaded_and_no_request_leaves_the_client_without_a_grant() {
    let automatic_downloads = AUTOMATIC_DOWNLOADS;
    assert!(!automatic_downloads, "this crate never downloads a model");

    let server = MockServer::start(vec![embed_reply()]);
    let provider = LocalInferenceProvider::from_config(
        local_config(server.base_url()),
        ConsentRegistry::new(),
    )
    .expect("the shipped config resolves; consent is a runtime gate");
    assert!(
        !provider.is_available(),
        "an unconsented model is not usable"
    );

    let error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("an unconsented model is never called");
    assert_eq!(
        error.to_string(),
        "model `Qwen3-Embedding-0.6B-4bit-DWQ` requires explicit consent before use; nothing is \
         downloaded implicitly"
    );
    assert_eq!(error.degraded_reason(), DegradedReason::ProviderError);
    assert_eq!(server.request_count(), 0, "no request leaves the client");

    let rerank_error = provider
        .rerank(&RerankRequest::new("q", vec!["uno".to_string()]))
        .expect_err("an unconsented reranker is never called");
    assert!(
        rerank_error
            .to_string()
            .contains("requires explicit consent"),
        "got: {rerank_error}"
    );
    assert_eq!(server.request_count(), 0);
}

#[test]
fn a_consent_digest_mismatch_is_refused_and_makes_no_request() {
    let server = MockServer::start(vec![embed_reply()]);
    let mut registry = ConsentRegistry::new();
    registry.grant(ConsentRecord::new(
        DEFAULT_LOCAL_EMBED_MODEL,
        "sha256:0000000000000000000000000000000000000000000000000000000000000000",
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    let provider = LocalInferenceProvider::from_config(local_config(server.base_url()), registry)
        .expect("the shipped config resolves");
    let error = provider
        .embed(&EmbedRequest::documents(&["uno".to_string()]))
        .expect_err("a different artifact was never consented");
    assert_eq!(
        error.to_string(),
        "model `Qwen3-Embedding-0.6B-4bit-DWQ` consent digest does not match the requested artifact"
    );
    assert_eq!(server.request_count(), 0);
}

#[test]
fn a_grant_cannot_widen_the_recorded_manifest_table() {
    let server = MockServer::start(vec![embed_reply()]);
    let mut registry = granted_registry();
    registry.grant(ConsentRecord::new(
        "some-unrecorded-model",
        "sha256:1111",
        LOCAL_MODEL_SOURCE,
        1_796_000_000,
    ));
    let mut config = local_config(server.base_url());
    config.embed_model = "some-unrecorded-model".to_string();
    let error = LocalInferenceProvider::from_config(config, registry)
        .expect_err("a model that is not in the recorded table is never used");
    assert_eq!(error.capability(), CapabilityKind::Embed);
    assert!(
        error.to_string().contains("some-unrecorded-model"),
        "the refused model is named: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("nothing is downloaded implicitly"),
        "the refusal states the no-download rule: {error}"
    );
    assert_eq!(server.request_count(), 0);
}

#[test]
fn the_shipped_manifests_record_digests_and_a_cpu_first_placement() {
    let models = known_local_models();
    assert_eq!(models.len(), 3, "two CPU-first models and one GPU opt-in");

    let embed = local_model_spec(
        DEFAULT_LOCAL_EMBED_MODEL,
        rhizoma_ai::ModelCapability::Embedding,
    )
    .expect("the CPU-first embedder is recorded");
    assert_eq!(embed.placement, ModelPlacement::CpuFirst);
    assert_eq!(embed.manifest.digest, MODEL_DIGEST_EMBED_CPU);
    assert_eq!(embed.manifest.source, LOCAL_MODEL_SOURCE);
    assert_eq!(
        embed.manifest.capability,
        rhizoma_ai::ModelCapability::Embedding
    );

    let rerank = local_model_spec(
        DEFAULT_LOCAL_RERANK_MODEL,
        rhizoma_ai::ModelCapability::Rerank,
    )
    .expect("the CPU-first reranker is recorded");
    assert_eq!(rerank.placement, ModelPlacement::CpuFirst);
    assert_eq!(rerank.manifest.digest, MODEL_DIGEST_RERANK_CPU);

    let gpu = local_model_spec(
        GPU_OPT_IN_EMBED_MODEL,
        rhizoma_ai::ModelCapability::Embedding,
    )
    .expect("the opt-in embedder is recorded");
    assert_eq!(gpu.placement, ModelPlacement::GpuOptIn);
    assert_eq!(gpu.manifest.digest, MODEL_DIGEST_EMBED_GPU);

    for spec in models {
        assert!(
            !spec.manifest.digest.is_empty(),
            "a digest is always recorded"
        );
        assert!(spec.manifest.digest.starts_with("sha256:"));
        assert_eq!(
            spec.manifest.size_bytes, LOCAL_ARTIFACT_SIZE_UNKNOWN,
            "no artifact size is claimed: the artifact lives behind the proxy and nothing is \
             downloaded or hashed here"
        );
    }
    assert_eq!(ModelPlacement::CpuFirst.as_str(), "cpu_first");
    assert_eq!(ModelPlacement::GpuOptIn.as_str(), "gpu_opt_in");
    assert!(local_model_spec("not-a-model", rhizoma_ai::ModelCapability::Embedding).is_none());
    assert!(
        local_model_spec(
            DEFAULT_LOCAL_EMBED_MODEL,
            rhizoma_ai::ModelCapability::Rerank
        )
        .is_none(),
        "a model serves only the capability it was recorded for"
    );
}

// ---------------------------------------------------------------------------
// CPU-first: default models, explicit GPU opt-in, honest GPU status.
// ---------------------------------------------------------------------------

#[test]
fn the_default_config_is_cpu_first_and_gpu_use_needs_an_explicit_opt_in() {
    let default = LocalInferenceConfig::default_local();
    assert_eq!(default.embed_model, DEFAULT_LOCAL_EMBED_MODEL);
    assert_eq!(default.rerank_model, DEFAULT_LOCAL_RERANK_MODEL);
    assert!(!default.gpu_opt_in, "GPU use is never assumed");
    assert_eq!(default.gpu_detection(), GpuDetection::ProxyOwnedUnprobed);
    assert_eq!(GPU_DETECTION_STATUS, "omlx-owned; not probed by default");
    assert_eq!(
        GpuDetection::ProxyOwnedUnprobed.as_str(),
        "proxy_owned_unprobed",
        "device placement belongs to the proxy and is not probed here"
    );
    assert_eq!(GpuDetection::OptInUnprobed.as_str(), "opt_in_unprobed");

    // Selecting the 8B model without the opt-in is refused, never silently used.
    let mut config = local_config("http://127.0.0.1:8082/v1".to_string());
    config.embed_model = GPU_OPT_IN_EMBED_MODEL.to_string();
    let error = LocalInferenceProvider::from_config(config.clone(), granted_registry())
        .expect_err("a GPU-opt-in model needs the explicit opt-in");
    assert_eq!(error.capability(), CapabilityKind::Embed);
    assert!(
        error.to_string().contains("gpu_opt_in"),
        "the refusal names the opt-in knob: {error}"
    );

    // With the opt-in, model selection is configurable and resolves.
    let mut opted_in = config;
    opted_in.gpu_opt_in = true;
    assert_eq!(opted_in.gpu_detection(), GpuDetection::OptInUnprobed);
    let provider =
        LocalInferenceProvider::from_config(opted_in, granted_registry()).expect("opt-in resolves");
    assert_eq!(provider.embed_model(), GPU_OPT_IN_EMBED_MODEL);
    assert_eq!(provider.rerank_model(), DEFAULT_LOCAL_RERANK_MODEL);
}

// ---------------------------------------------------------------------------
// Bounded timeout and budget.
// ---------------------------------------------------------------------------

#[test]
fn a_stalled_local_proxy_times_out_within_the_budget_and_degrades() {
    let server = MockServer::start(vec![Reply::Hang {
        hold: Duration::from_millis(600),
    }]);
    let provider = local_provider(server.base_url(), |config| {
        config.timeout = Duration::from_millis(120);
        config.max_retries = 0;
    });
    let started = Instant::now();
    let (embeddings, degradation) = provider.embed_or_floor(&EmbedRequest::documents(&[
        "uno".to_string(),
        "dos".to_string(),
    ]));
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "the configured timeout bounds the call, took {elapsed:?}"
    );
    let degradation = degradation.expect("a stalled call reports a closed reason");
    assert_eq!(degradation.reason, DegradedReason::ProviderError);
    assert_eq!(degradation.capability, CapabilityKind::Embed);
    assert!(
        degradation.detail.contains("timed out"),
        "got: {}",
        degradation.detail
    );

    // The deterministic floor answered instead: the exact hashing embeddings.
    let floor = LocalHashEmbedder::new()
        .embed(&EmbedRequest::documents(&[
            "uno".to_string(),
            "dos".to_string(),
        ]))
        .expect("the floor never fails");
    assert_eq!(embeddings, floor);
}

#[test]
fn a_batch_over_the_budget_is_refused_with_the_budget_reason_and_degrades() {
    let server = MockServer::start(vec![embed_reply()]);
    let provider = local_provider(server.base_url(), |config| {
        config.max_batch = 2;
        config.max_documents = 1;
    });
    let texts: Vec<String> = ["uno", "dos", "tres"].map(String::from).to_vec();
    let error = provider
        .embed(&EmbedRequest::documents(&texts))
        .expect_err("an over-budget batch is refused");
    assert_eq!(error.capability(), CapabilityKind::Embed);
    assert_eq!(error.degraded_reason(), DegradedReason::LlmBudgetExhausted);
    assert!(error.to_string().contains("budget"), "got: {error}");
    assert_eq!(
        server.request_count(),
        0,
        "an over-budget call makes no request"
    );

    let (embeddings, degradation) = provider.embed_or_floor(&EmbedRequest::documents(&texts));
    let degradation = degradation.expect("the budget refusal is reported");
    assert_eq!(degradation.reason, DegradedReason::LlmBudgetExhausted);
    assert_eq!(embeddings.len(), texts.len(), "the floor still answers");

    let documents: Vec<String> = ["uno", "dos"].map(String::from).to_vec();
    let rerank_error = provider
        .rerank(&RerankRequest::new("q", documents))
        .expect_err("an over-budget document list is refused");
    assert_eq!(rerank_error.capability(), CapabilityKind::Rerank);
    assert_eq!(
        rerank_error.degraded_reason(),
        DegradedReason::LlmBudgetExhausted
    );
    assert_eq!(server.request_count(), 0);
}

// ---------------------------------------------------------------------------
// Degradation: a failing local model maps to a closed reason, never a panic.
// ---------------------------------------------------------------------------

#[test]
fn a_failing_local_proxy_degrades_to_the_deterministic_floor() {
    let server = MockServer::start(vec![Reply::status(500, r#"{"error":"boom"}"#)]);
    let provider = local_provider(server.base_url(), |config| {
        config.max_retries = 0;
    });
    let texts: Vec<String> = ["uno", "dos"].map(String::from).to_vec();
    let (embeddings, degradation) = provider.embed_or_floor(&EmbedRequest::documents(&texts));
    let degradation = degradation.expect("a failing call reports a closed reason");
    assert_eq!(degradation.reason, DegradedReason::ProviderError);
    assert_eq!(degradation.capability, CapabilityKind::Embed);
    assert!(
        degradation.detail.contains("500"),
        "got: {}",
        degradation.detail
    );
    assert_eq!(
        embeddings,
        LocalHashEmbedder::new()
            .embed(&EmbedRequest::documents(&texts))
            .expect("the floor never fails")
    );
}

#[test]
fn an_unconsented_local_model_degrades_to_the_deterministic_floor() {
    let provider = LocalInferenceProvider::from_config(
        local_config("http://127.0.0.1:8082/v1".to_string()),
        ConsentRegistry::new(),
    )
    .expect("the shipped config resolves");

    let documents: Vec<String> = ["uno", "dos"].map(String::from).to_vec();
    let (scores, degradation) =
        provider.rerank_or_floor(&RerankRequest::new("q", documents.clone()));
    let degradation = degradation.expect("an unconsented model reports a closed reason");
    assert_eq!(degradation.reason, DegradedReason::ProviderError);
    assert_eq!(
        degradation.capability,
        CapabilityKind::Rerank,
        "the degraded capability is the one that was asked for"
    );
    assert!(degradation.detail.contains("requires explicit consent"));
    assert_eq!(
        scores,
        PassthroughReranker
            .rerank(&RerankRequest::new("q", documents))
            .expect("the floor never fails")
    );
}

#[test]
fn resolve_tier_never_fails_hard_and_names_the_closed_reason() {
    // An unconsented install: the deterministic floor, no hard failure.
    match resolve_tier(
        local_config("http://127.0.0.1:8082/v1".to_string()),
        ConsentRegistry::new(),
    ) {
        TierResolution::Deterministic(degradation) => {
            assert_eq!(degradation.reason, DegradedReason::ProviderError);
            assert!(degradation.detail.contains("requires explicit consent"));
        }
        TierResolution::Local(_) => panic!("an unconsented model must not be selected"),
    }

    // An unknown model: the deterministic floor, no hard failure.
    let mut config = local_config("http://127.0.0.1:8082/v1".to_string());
    config.embed_model = "not-a-model".to_string();
    match resolve_tier(config, granted_registry()) {
        TierResolution::Deterministic(degradation) => {
            assert!(degradation.detail.contains("not-a-model"));
        }
        TierResolution::Local(_) => panic!("an unrecorded model must not be selected"),
    }

    // A non-loopback endpoint: the deterministic floor, no hard failure.
    match resolve_tier(
        local_config("https://models.example.invalid/v1".to_string()),
        granted_registry(),
    ) {
        TierResolution::Deterministic(degradation) => {
            assert_eq!(degradation.capability, CapabilityKind::Embed);
            assert!(
                degradation.detail.contains("models.example.invalid"),
                "got: {}",
                degradation.detail
            );
        }
        TierResolution::Local(_) => panic!("a non-loopback endpoint must not be selected"),
    }

    // A consented, shipped, loopback config resolves to the local tier.
    match resolve_tier(
        local_config("http://127.0.0.1:8082/v1".to_string()),
        granted_registry(),
    ) {
        TierResolution::Local(provider) => {
            assert_eq!(
                Embedder::kind(provider.as_ref()),
                ProviderKind::LocalInProcess
            );
            assert!(provider.is_available());
        }
        TierResolution::Deterministic(degradation) => {
            panic!("a consented local config must resolve: {degradation:?}")
        }
    }
}

// ---------------------------------------------------------------------------
// ADR-013 invariant: with no model and no consent the floor still answers.
// ---------------------------------------------------------------------------

#[test]
fn the_adr013_floor_still_answers_with_no_model_and_no_grant() {
    let capabilities = Capabilities::keyword_only();
    assert!(capabilities.is_keyword_only());
    assert_eq!(capabilities.embedder, None);
    assert_eq!(capabilities.reranker, None);

    let texts: Vec<String> = ["servidor local"].map(String::from).to_vec();
    let floor_embeddings = LocalHashEmbedder::new()
        .embed(&EmbedRequest::documents(&texts))
        .expect("the floor answers without a model");
    assert_eq!(floor_embeddings.len(), 1);
    assert!(!floor_embeddings[0].is_zero());

    let floor_scores = PassthroughReranker
        .rerank(&RerankRequest::new("servidor", texts.clone()))
        .expect("the floor answers without a reranker model");
    assert_eq!(floor_scores.len(), 1);
}

#[test]
fn a_non_loopback_endpoint_is_refused_at_construction() {
    let error = LocalInferenceProvider::from_config(
        local_config("https://api.nan.builders/v1".to_string()),
        granted_registry(),
    )
    .expect_err("the local tier speaks to a loopback endpoint only");
    assert!(
        matches!(
            error,
            ProviderError::EndpointNotLoopback {
                capability: CapabilityKind::Embed,
                ..
            }
        ),
        "expected a loopback-only refusal, got {error:?}"
    );
}
