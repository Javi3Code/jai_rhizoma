//! Model identifiers, manifests and the consent registry (ADR-009, ADR-002
//! crate 14 merged into `rhizoma-ai::models`).
//!
//! Model acquisition is **consent-gated**: a model is used only when it is
//! present and listed in the consent registry, and nothing downloads
//! implicitly — [`AUTOMATIC_DOWNLOADS`] is `false` and this crate never opens a
//! socket to fetch a model. A granted consent for an absent model yields a
//! *permit* value the caller must act on itself; the policy makes the decision
//! and performs no I/O.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::error::{ProviderError, ProviderResult};

/// Whether the provider layer downloads a model on its own: never.
pub const AUTOMATIC_DOWNLOADS: bool = false;

/// The capability a model serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelCapability {
    /// Embeddings.
    Embedding,
    /// Reranking.
    Rerank,
    /// Text generation.
    Generation,
    /// Entity extraction.
    EntityExtraction,
}

impl ModelCapability {
    /// Closed serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
            Self::Generation => "generation",
            Self::EntityExtraction => "entity_extraction",
        }
    }
}

/// One model artifact: identity, capability, recorded digest, source and size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelManifest {
    /// Model identifier as the endpoint knows it.
    pub id: String,
    /// Capability the model serves.
    pub capability: ModelCapability,
    /// Recorded digest of the artifact (never empty).
    pub digest: String,
    /// Where the artifact comes from, when a download is ever permitted.
    pub source: String,
    /// Artifact size in bytes.
    pub size_bytes: u64,
}

impl ModelManifest {
    /// Builds a manifest.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        capability: ModelCapability,
        digest: impl Into<String>,
        source: impl Into<String>,
        size_bytes: u64,
    ) -> Self {
        Self {
            id: id.into(),
            capability,
            digest: digest.into(),
            source: source.into(),
            size_bytes,
        }
    }
}

/// One explicit consent, as recorded in the registry: model id, artifact
/// digest, source and the instant (milliseconds) the human granted it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsentRecord {
    /// Model identifier.
    pub model_id: String,
    /// Digest of the exact artifact that was consented to.
    pub digest: String,
    /// Source the artifact was consented from.
    pub source: String,
    /// Consent instant in milliseconds.
    pub granted_at_ms: i64,
}

impl ConsentRecord {
    /// Builds a consent record.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        digest: impl Into<String>,
        source: impl Into<String>,
        granted_at_ms: i64,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            digest: digest.into(),
            source: source.into(),
            granted_at_ms,
        }
    }
}

/// The answer to "may this manifest be used?" — a closed status, not a boolean,
/// so a digest mismatch is never reported as a plain absence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsentStatus {
    /// A consent record exists for the model id and the digest matches.
    Granted,
    /// No consent record exists for the model id.
    Absent,
    /// A consent record exists but names a different artifact digest.
    DigestMismatch,
}

/// The canonical consent registry: model id -> consent record, iterated in
/// model-id order so every report is deterministic.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsentRegistry {
    records: BTreeMap<String, ConsentRecord>,
}

impl ConsentRegistry {
    /// An empty registry (nothing consented).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an explicit consent, replacing any previous record for the same
    /// model id.
    pub fn grant(&mut self, record: ConsentRecord) {
        self.records.insert(record.model_id.clone(), record);
    }

    /// Removes the consent for `model_id`, returning the record it revoked.
    pub fn revoke(&mut self, model_id: &str) -> Option<ConsentRecord> {
        self.records.remove(model_id)
    }

    /// The record for `model_id`, when one exists.
    #[must_use]
    pub fn get(&self, model_id: &str) -> Option<&ConsentRecord> {
        self.records.get(model_id)
    }

    /// Number of consented models.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether nothing is consented.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The consented model ids, sorted (the registry's own order).
    #[must_use]
    pub fn model_ids(&self) -> Vec<&str> {
        self.records.keys().map(String::as_str).collect()
    }

    /// The consent status of `manifest`: granted only when a record exists and
    /// names the same artifact digest.
    #[must_use]
    pub fn allows(&self, manifest: &ModelManifest) -> ConsentStatus {
        match self.records.get(&manifest.id) {
            None => ConsentStatus::Absent,
            Some(record) if record.digest == manifest.digest => ConsentStatus::Granted,
            Some(_) => ConsentStatus::DigestMismatch,
        }
    }
}

/// Whether the artifact is already on disk, as reported by the caller. The
/// policy never probes the filesystem itself: presence is a parameter, which
/// keeps the decision a pure function of its inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelAvailability {
    /// The artifact is present at `path`.
    Present {
        /// Where the artifact lives.
        path: PathBuf,
    },
    /// The artifact is not present.
    Absent,
}

/// What the acquisition policy decided. Only [`AcquisitionDecision::Ready`]
/// means "use it"; [`AcquisitionDecision::DownloadPermitted`] is a permit the
/// caller must act on explicitly, never a download this crate performs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcquisitionDecision {
    /// The artifact is present and consented.
    Ready {
        /// Model identifier.
        model_id: String,
        /// Artifact location.
        path: PathBuf,
    },
    /// The artifact is absent and its acquisition was explicitly consented: a
    /// download is permitted, and stays the caller's own action.
    DownloadPermitted {
        /// Model identifier.
        model_id: String,
        /// Consented source.
        source: String,
        /// Consented artifact digest.
        digest: String,
    },
}

impl AcquisitionDecision {
    /// Whether acting on this decision means performing a download.
    #[must_use]
    pub fn requires_download(&self) -> bool {
        matches!(self, Self::DownloadPermitted { .. })
    }
}

/// The consent-gated model acquisition policy: pure decision, no I/O, no
/// implicit download.
#[derive(Debug, Clone, Copy)]
pub struct ModelAcquisition<'a> {
    registry: &'a ConsentRegistry,
}

impl<'a> ModelAcquisition<'a> {
    /// Wraps a consent registry.
    #[must_use]
    pub fn new(registry: &'a ConsentRegistry) -> Self {
        Self { registry }
    }

    /// Decides whether `manifest` may be used given its `availability`.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError::ConsentRequired`] when no consent exists for the
    /// model, and [`ProviderError::ConsentDigestMismatch`] when the consented
    /// digest names a different artifact. Never downloads anything.
    pub fn decide(
        &self,
        manifest: &ModelManifest,
        availability: ModelAvailability,
    ) -> ProviderResult<AcquisitionDecision> {
        match self.registry.allows(manifest) {
            ConsentStatus::Absent => Err(ProviderError::ConsentRequired {
                model_id: manifest.id.clone(),
            }),
            ConsentStatus::DigestMismatch => Err(ProviderError::ConsentDigestMismatch {
                model_id: manifest.id.clone(),
            }),
            ConsentStatus::Granted => match availability {
                ModelAvailability::Present { path } => Ok(AcquisitionDecision::Ready {
                    model_id: manifest.id.clone(),
                    path,
                }),
                ModelAvailability::Absent => Ok(AcquisitionDecision::DownloadPermitted {
                    model_id: manifest.id.clone(),
                    source: manifest.source.clone(),
                    digest: manifest.digest.clone(),
                }),
            },
        }
    }
}
