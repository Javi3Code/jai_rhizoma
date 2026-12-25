//! Degradation reporting (ADR-009, ADR-015): every provider failure maps to a
//! closed `DegradedReason` value and a capability, never to a hard failure of a
//! basic operation; the keyword floor answers with no provider at all.

use rhizoma_ai::{Capabilities, CapabilityKind, ProviderError, ProviderKind, degradation_of};
use rhizoma_domain::DegradedReason;

fn every_error() -> Vec<(ProviderError, DegradedReason, CapabilityKind)> {
    vec![
        (
            ProviderError::MissingCredential {
                capability: CapabilityKind::Embed,
                generic: "RHIZOMA_EMBED_API_KEY",
                legacy: "NAN_API_KEY",
            },
            DegradedReason::NoSemanticProvider,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::MissingCredential {
                capability: CapabilityKind::Rerank,
                generic: "RHIZOMA_RERANK_API_KEY",
                legacy: "NAN_API_KEY",
            },
            DegradedReason::NoSemanticProvider,
            CapabilityKind::Rerank,
        ),
        (
            ProviderError::LocalOnlyViolation {
                capability: CapabilityKind::Embed,
                message: "local-only".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::Timeout {
                capability: CapabilityKind::Embed,
                after_ms: 30_000,
                detail: "read".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::Transport {
                capability: CapabilityKind::Rerank,
                detail: "refused".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Rerank,
        ),
        (
            ProviderError::Status {
                capability: CapabilityKind::Embed,
                status: 500,
                detail: "boom".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::MalformedResponse {
                capability: CapabilityKind::Embed,
                detail: "bad body".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::Unavailable {
                capability: CapabilityKind::Complete,
                detail: "no model".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Complete,
        ),
        (
            ProviderError::Unsupported {
                capability: CapabilityKind::Embed,
                detail: "https".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::EndpointNotLoopback {
                capability: CapabilityKind::Embed,
                url: "https://api.nan.builders/v1".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::InvalidSetting {
                key: "RHIZOMA_TIMEOUT".to_string(),
                value: "soon".to_string(),
                expected: "a number",
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::BudgetExceeded {
                capability: CapabilityKind::Embed,
                detail: "3 texts > 2 per call".to_string(),
            },
            DegradedReason::LlmBudgetExhausted,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::BudgetExceeded {
                capability: CapabilityKind::Rerank,
                detail: "9 documents > 8 per call".to_string(),
            },
            DegradedReason::LlmBudgetExhausted,
            CapabilityKind::Rerank,
        ),
        (
            ProviderError::ConsentRequired {
                model_id: "qwen3-embedding".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
        (
            ProviderError::ConsentDigestMismatch {
                model_id: "qwen3-embedding".to_string(),
            },
            DegradedReason::ProviderError,
            CapabilityKind::Embed,
        ),
    ]
}

#[test]
fn every_provider_error_maps_to_the_closed_degradation_vocabulary() {
    for (error, expected_reason, expected_capability) in every_error() {
        assert_eq!(
            error.degraded_reason(),
            expected_reason,
            "unexpected reason for {error}"
        );
        assert_eq!(error.capability(), expected_capability);

        let degradation = degradation_of(&error);
        assert_eq!(degradation.reason, expected_reason);
        assert_eq!(degradation.capability, expected_capability);
        assert_eq!(degradation.detail, error.to_string());
        assert!(
            DegradedReason::ALL.contains(&degradation.reason),
            "the reason must belong to the closed vocabulary"
        );
    }
}

#[test]
fn only_transient_http_statuses_are_retryable() {
    for (error, _, _) in every_error() {
        if matches!(error, ProviderError::Status { .. }) {
            continue;
        }
        assert!(
            !error.is_retryable(),
            "only 429/5xx statuses are retryable, got {error:?}"
        );
    }
    for status in [429, 500, 502, 503, 599] {
        assert!(
            ProviderError::Status {
                capability: CapabilityKind::Embed,
                status,
                detail: String::new(),
            }
            .is_retryable()
        );
    }
    for status in [200, 400, 404, 422] {
        assert!(
            !ProviderError::Status {
                capability: CapabilityKind::Embed,
                status,
                detail: String::new(),
            }
            .is_retryable()
        );
    }
}

#[test]
fn the_keyword_floor_answers_with_no_provider_at_all() {
    let capabilities = Capabilities::keyword_only();
    assert_eq!(capabilities.embedder, None);
    assert_eq!(capabilities.reranker, None);
    assert_eq!(capabilities.generation, None);
    assert_eq!(capabilities.entity_extractor, None);
    assert!(capabilities.local_only);
    assert!(capabilities.is_keyword_only());
}

#[test]
fn capability_kinds_and_roles_have_closed_names() {
    assert_eq!(CapabilityKind::Embed.as_str(), "embed");
    assert_eq!(CapabilityKind::Rerank.as_str(), "rerank");
    assert_eq!(CapabilityKind::Complete.as_str(), "complete");
    assert_eq!(CapabilityKind::Extract.as_str(), "extract");
    assert_eq!(CapabilityKind::ALL.len(), 4);
}

#[test]
fn a_deterministic_floor_provider_needs_no_network_and_no_model() {
    use rhizoma_ai::{Embedder, LocalHashEmbedder};
    let embedder = LocalHashEmbedder::new();
    assert_eq!(embedder.kind(), ProviderKind::Deterministic);
    assert!(embedder.is_available());
}
