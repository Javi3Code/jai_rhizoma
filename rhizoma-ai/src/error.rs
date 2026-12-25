//! Typed errors of the AI provider layer (ADR-009, ADR-015).
//!
//! Every variant is a closed, reportable condition: it names the capability it
//! belongs to and maps to a [`DegradedReason`], so a failed provider call
//! degrades to the deterministic path instead of failing a basic operation.

use rhizoma_domain::DegradedReason;

use crate::types::{CapabilityKind, Degradation};

/// Error of a provider configuration or call.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProviderError {
    /// A remote endpoint was called with no credential. The audited
    /// `missing_credential_message` wording, per capability.
    #[error("no credential for {capability}: set {generic} (legacy: {legacy})")]
    MissingCredential {
        /// Capability that has no credential.
        capability: CapabilityKind,
        /// The environment variable to set from now on.
        generic: &'static str,
        /// The legacy variables that still work.
        legacy: &'static str,
    },
    /// The local-only guard refused a non-loopback endpoint (the audited
    /// `local_only_rejection` wording, one or more capabilities joined by a
    /// space).
    #[error("{message}")]
    LocalOnlyViolation {
        /// Capability of the first refused endpoint.
        capability: CapabilityKind,
        /// The complete audited refusal message.
        message: String,
    },
    /// The call exceeded its explicit timeout.
    #[error("provider `{capability}` timed out after {after_ms} ms: {detail}")]
    Timeout {
        /// Capability that timed out.
        capability: CapabilityKind,
        /// The configured timeout in milliseconds.
        after_ms: u64,
        /// What timed out.
        detail: String,
    },
    /// The call carried more work than the configured per-call budget allows.
    /// Refused before any socket is opened, never truncated silently.
    #[error("provider `{capability}` exceeded its per-call budget: {detail}")]
    BudgetExceeded {
        /// Capability whose budget was exceeded.
        capability: CapabilityKind,
        /// Which budget was exceeded and by how much.
        detail: String,
    },
    /// The connection failed before a complete response was read.
    #[error("provider `{capability}` transport failed: {detail}")]
    Transport {
        /// Capability whose call failed.
        capability: CapabilityKind,
        /// The underlying failure.
        detail: String,
    },
    /// The endpoint answered with a non-2xx status.
    #[error("provider `{capability}` returned HTTP status {status}: {detail}")]
    Status {
        /// Capability whose call failed.
        capability: CapabilityKind,
        /// The HTTP status code.
        status: u16,
        /// A bounded excerpt of the response body.
        detail: String,
    },
    /// The response could not be read as the contract states.
    #[error("provider `{capability}` returned a malformed response: {detail}")]
    MalformedResponse {
        /// Capability whose call failed.
        capability: CapabilityKind,
        /// Why the response was refused.
        detail: String,
    },
    /// No provider is available for the capability right now.
    #[error("provider `{capability}` is unavailable: {detail}")]
    Unavailable {
        /// Capability that is unavailable.
        capability: CapabilityKind,
        /// Why it is unavailable.
        detail: String,
    },
    /// The requested transport is not supported by this build.
    #[error("provider `{capability}` is unsupported: {detail}")]
    Unsupported {
        /// Capability that was requested.
        capability: CapabilityKind,
        /// Why the transport is refused.
        detail: String,
    },
    /// The std loopback client was pointed at a non-loopback host.
    #[error(
        "provider `{capability}` refused endpoint '{url}': the std loopback client speaks only \
         to loopback hosts (localhost, 127.0.0.1, ::1)"
    )]
    EndpointNotLoopback {
        /// Capability that was requested.
        capability: CapabilityKind,
        /// The refused endpoint.
        url: String,
    },
    /// A setting carried an unusable literal (the audited `_number` refusal).
    #[error("{key} must be {expected}, got '{value}'")]
    InvalidSetting {
        /// The variable or field that carried the value.
        key: String,
        /// The rejected raw value.
        value: String,
        /// What was expected.
        expected: &'static str,
    },
    /// A model is not present and no explicit consent was recorded.
    #[error(
        "model `{model_id}` requires explicit consent before use; nothing is downloaded implicitly"
    )]
    ConsentRequired {
        /// The model that was requested.
        model_id: String,
    },
    /// The consented digest does not match the requested artifact.
    #[error("model `{model_id}` consent digest does not match the requested artifact")]
    ConsentDigestMismatch {
        /// The model that was requested.
        model_id: String,
    },
}

impl ProviderError {
    /// The capability this error belongs to.
    #[must_use]
    pub fn capability(&self) -> CapabilityKind {
        match self {
            Self::MissingCredential { capability, .. }
            | Self::LocalOnlyViolation { capability, .. }
            | Self::Timeout { capability, .. }
            | Self::BudgetExceeded { capability, .. }
            | Self::Transport { capability, .. }
            | Self::Status { capability, .. }
            | Self::MalformedResponse { capability, .. }
            | Self::Unavailable { capability, .. }
            | Self::Unsupported { capability, .. }
            | Self::EndpointNotLoopback { capability, .. } => *capability,
            Self::InvalidSetting { .. }
            | Self::ConsentRequired { .. }
            | Self::ConsentDigestMismatch { .. } => CapabilityKind::Embed,
        }
    }

    /// The closed degradation reason this error reports. A missing credential
    /// means the semantic provider is absent (the keyword path answers, the
    /// audited `no_semantic_provider` reason); an exhausted per-call budget
    /// reports `llm_budget_exhausted`; every other failure maps to
    /// `provider_error`.
    #[must_use]
    pub fn degraded_reason(&self) -> DegradedReason {
        match self {
            Self::MissingCredential { .. } => DegradedReason::NoSemanticProvider,
            Self::BudgetExceeded { .. } => DegradedReason::LlmBudgetExhausted,
            _ => DegradedReason::ProviderError,
        }
    }

    /// Whether this condition belongs to the transient class the retry policy
    /// covers: exactly the HTTP 429 and 5xx statuses (the audited `_request`
    /// retry rule). A timeout, a transport failure or a malformed response is
    /// reported at once instead of being retried.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Status { status, .. } if *status == 429 || (500..600).contains(status))
    }
}

/// Convenience alias for [`ProviderError`] results.
pub type ProviderResult<T> = Result<T, ProviderError>;

/// The degradation record of a provider error.
#[must_use]
pub fn degradation_of(error: &ProviderError) -> Degradation {
    Degradation {
        reason: error.degraded_reason(),
        capability: error.capability(),
        detail: error.to_string(),
    }
}
