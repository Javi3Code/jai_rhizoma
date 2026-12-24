//! Consent-gated model acquisition (ADR-009): nothing downloads implicitly, a
//! model is used only when it is present and listed in the consent registry.

use std::path::PathBuf;

use rhizoma_ai::{
    AUTOMATIC_DOWNLOADS, AcquisitionDecision, ConsentRecord, ConsentRegistry, ConsentStatus,
    ModelAcquisition, ModelAvailability, ModelCapability, ModelManifest,
};

fn manifest() -> ModelManifest {
    ModelManifest::new(
        "qwen3-embedding",
        ModelCapability::Embedding,
        "sha256:6f1c0f0a",
        "https://models.example.invalid/qwen3-embedding",
        512_000_000,
    )
}

fn record(digest: &str) -> ConsentRecord {
    ConsentRecord::new(
        "qwen3-embedding",
        digest,
        "https://models.example.invalid/qwen3-embedding",
        1_700_000_000,
    )
}

#[test]
fn automatic_downloads_are_off_by_contract() {
    let automatic_downloads = AUTOMATIC_DOWNLOADS;
    assert!(
        !automatic_downloads,
        "the provider layer never downloads a model implicitly"
    );
    let registry = ConsentRegistry::new();
    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);
}

#[test]
fn an_absent_model_without_consent_is_refused_and_nothing_is_downloaded() {
    let registry = ConsentRegistry::new();
    let acquisition = ModelAcquisition::new(&registry);
    let error = acquisition
        .decide(&manifest(), ModelAvailability::Absent)
        .expect_err("an unconsented model is never acquired");
    assert_eq!(
        error.to_string(),
        "model `qwen3-embedding` requires explicit consent before use; nothing is downloaded \
         implicitly"
    );
}

#[test]
fn a_present_model_without_consent_is_still_refused() {
    let registry = ConsentRegistry::new();
    let acquisition = ModelAcquisition::new(&registry);
    let error = acquisition
        .decide(
            &manifest(),
            ModelAvailability::Present {
                path: PathBuf::from("/models/qwen3-embedding"),
            },
        )
        .expect_err("presence does not replace consent");
    assert!(error.to_string().contains("requires explicit consent"));
}

#[test]
fn a_present_consented_model_is_ready_to_use() {
    let mut registry = ConsentRegistry::new();
    registry.grant(record("sha256:6f1c0f0a"));
    let acquisition = ModelAcquisition::new(&registry);
    let path = PathBuf::from("/models/qwen3-embedding");
    let decision = acquisition
        .decide(
            &manifest(),
            ModelAvailability::Present { path: path.clone() },
        )
        .expect("a present consented model is usable");
    assert_eq!(
        decision,
        AcquisitionDecision::Ready {
            model_id: "qwen3-embedding".to_string(),
            path,
        }
    );
    assert!(!decision.requires_download());
}

#[test]
fn an_absent_consented_model_yields_a_permit_and_never_a_download() {
    let mut registry = ConsentRegistry::new();
    registry.grant(record("sha256:6f1c0f0a"));
    let acquisition = ModelAcquisition::new(&registry);
    let decision = acquisition
        .decide(&manifest(), ModelAvailability::Absent)
        .expect("explicit consent permits a download the caller must perform itself");
    assert_eq!(
        decision,
        AcquisitionDecision::DownloadPermitted {
            model_id: "qwen3-embedding".to_string(),
            source: "https://models.example.invalid/qwen3-embedding".to_string(),
            digest: "sha256:6f1c0f0a".to_string(),
        }
    );
    assert!(decision.requires_download());
}

#[test]
fn a_consent_digest_mismatch_is_refused() {
    let mut registry = ConsentRegistry::new();
    registry.grant(record("sha256:different"));
    let acquisition = ModelAcquisition::new(&registry);
    let error = acquisition
        .decide(
            &manifest(),
            ModelAvailability::Present {
                path: PathBuf::from("/models/qwen3-embedding"),
            },
        )
        .expect_err("a different artifact was never consented");
    assert_eq!(
        error.to_string(),
        "model `qwen3-embedding` consent digest does not match the requested artifact"
    );
}

#[test]
fn the_consent_registry_grants_revokes_and_reports_status_in_order() {
    let mut registry = ConsentRegistry::new();
    registry.grant(record("sha256:6f1c0f0a"));
    registry.grant(ConsentRecord::new(
        "rerank",
        "sha256:aa11",
        "https://models.example.invalid/rerank",
        1_700_000_100,
    ));
    assert_eq!(registry.len(), 2);
    assert_eq!(registry.model_ids(), vec!["qwen3-embedding", "rerank"]);
    assert_eq!(registry.allows(&manifest()), ConsentStatus::Granted);

    let unconsented = ModelManifest::new(
        "other-model",
        ModelCapability::Generation,
        "sha256:00",
        "https://models.example.invalid/other-model",
        1,
    );
    assert_eq!(registry.allows(&unconsented), ConsentStatus::Absent);

    let mut mismatched = manifest();
    mismatched.digest = "sha256:other".to_string();
    assert_eq!(registry.allows(&mismatched), ConsentStatus::DigestMismatch);

    let revoked = registry
        .revoke("qwen3-embedding")
        .expect("the granted record comes back");
    assert_eq!(revoked.digest, "sha256:6f1c0f0a");
    assert_eq!(registry.allows(&manifest()), ConsentStatus::Absent);
    assert_eq!(registry.len(), 1);
    assert!(registry.revoke("qwen3-embedding").is_none());
}
