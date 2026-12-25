//! A2A-equivalent audited envelope, version 1 (FASE 7 T3, ADR-011).
//!
//! The audited Python `src/rhizoma/memory/memory_envelope.py` is the v1
//! reference for a portable, versioned, loudly validated envelope document
//! that travels between agents with its scope and provenance. This module is
//! the Rust typed half for the local cross-agent share/transfer operations:
//! it carries the sender and receiver agent ids, the closed action, a typed
//! payload, a stable audit id and the attributed provenance chain, and it is
//! serialized as deterministic JSON.
//!
//! **What it is and is not.** It is a typed transport artifact, never an
//! identity proof: `sender`, `receiver` and `created_at_ms` are metadata the
//! sender asserts and the receiver does not trust. Every authorization decision
//! stays in the storage query layer; the envelope records what the operation
//! claimed and was audited as. No network, no signing, no encryption: the
//! envelope moves bytes between local surfaces and the `envelope_audit` table
//! persists each one. An unknown version is refused loudly, never guessed.

use rhizoma_domain::{AgentId, DomainError, MAX_ID_LEN, Provenance, Timestamp};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The envelope document version this build reads and writes.
pub const ENVELOPE_VERSION: u32 = 1;

/// Closed envelope action vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvelopeAction {
    /// A share grant or visibility change over a record.
    Share,
    /// Moving a record to another agent (and optionally another workspace).
    Transfer,
}

impl EnvelopeAction {
    /// Every action, in declaration order.
    pub const ALL: [Self; 2] = [Self::Share, Self::Transfer];

    /// Closed serialized name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Share => "share",
            Self::Transfer => "transfer",
        }
    }

    /// Parses a closed action name; an unknown name is `None`.
    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|action| action.as_str() == raw)
    }
}

/// Typed payload of one audited envelope: the record it addresses, the
/// workspaces it moves between and the permission it grants, when any.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvelopePayload {
    /// Record the envelope addresses.
    pub record_id: String,
    /// Workspace the record came from, when known.
    pub source_workspace: Option<String>,
    /// Workspace the record is delivered to, when any.
    pub target_workspace: Option<String>,
    /// Permission granted by a share/transfer, when any (closed name).
    pub permission: Option<String>,
}

/// One typed A2A-equivalent audited envelope (version 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentEnvelope {
    /// Envelope schema version; always [`ENVELOPE_VERSION`].
    pub envelope_version: u32,
    /// Stable audit identifier (`env:<hex>`).
    pub audit_id: String,
    /// Sending agent id.
    pub sender: AgentId,
    /// Receiving agent id.
    pub receiver: AgentId,
    /// Closed action of the envelope.
    pub action: EnvelopeAction,
    /// Addressable payload.
    pub payload: EnvelopePayload,
    /// Attributed provenance chain of the envelope.
    pub provenance: Provenance,
    /// Creation instant in Unix milliseconds.
    pub created_at_ms: i64,
}

/// Typed envelope validation error; every message names the offending field.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EnvelopeError {
    /// The document carried no `envelope_version`.
    #[error("envelope: envelope_version missing; this build reads version {ENVELOPE_VERSION}")]
    MissingVersion,
    /// The document declared a version this build does not read.
    #[error(
        "envelope: envelope_version {0} unsupported; this build reads version {ENVELOPE_VERSION}"
    )]
    UnsupportedVersion(u32),
    /// One field failed its closed validation; `field` names it.
    #[error("envelope: {field} {reason}")]
    InvalidField {
        /// Dotted field path (e.g. `payload.record_id`).
        field: &'static str,
        /// Why the value was rejected.
        reason: String,
    },
    /// The text was not a JSON envelope document.
    #[error("envelope: not a JSON object: {0}")]
    Json(String),
}

fn invalid(field: &'static str, reason: impl Into<String>) -> EnvelopeError {
    EnvelopeError::InvalidField {
        field,
        reason: reason.into(),
    }
}

fn check_token(field: &'static str, raw: &str) -> Result<(), EnvelopeError> {
    if raw.trim().is_empty() {
        return Err(invalid(field, "must be a non-empty string"));
    }
    if raw.len() > MAX_ID_LEN {
        return Err(invalid(field, format!("is longer than {MAX_ID_LEN} bytes")));
    }
    if raw.chars().any(char::is_control) {
        return Err(invalid(field, "must not contain control characters"));
    }
    Ok(())
}

fn check_agent(field: &'static str, raw: &str) -> Result<AgentId, EnvelopeError> {
    AgentId::new(raw).map_err(|error| invalid(field, format!("is not a valid agent id: {error}")))
}

/// FNV-1a 64-bit hash: deterministic, dependency-free audit id derivation.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

impl AgentEnvelope {
    /// Derives the stable audit id of one envelope identity: deterministic in
    /// `(sender, receiver, action, record_id, created_at_ms)` and distinct for
    /// a different record, action or sender.
    pub fn derive_audit_id(
        sender: &AgentId,
        receiver: &AgentId,
        action: EnvelopeAction,
        record_id: &str,
        created_at_ms: i64,
    ) -> String {
        let canonical = format!(
            "{}|{}|{}|{}|{}",
            sender,
            receiver,
            action.as_str(),
            record_id,
            created_at_ms
        );
        format!("env:{:016x}", fnv1a(canonical.as_bytes()))
    }

    /// Validated constructor: builds the envelope and validates every field.
    pub fn new(
        audit_id: impl Into<String>,
        sender: AgentId,
        receiver: AgentId,
        action: EnvelopeAction,
        payload: EnvelopePayload,
        provenance: Provenance,
        created_at_ms: i64,
    ) -> Result<Self, EnvelopeError> {
        let envelope = Self {
            envelope_version: ENVELOPE_VERSION,
            audit_id: audit_id.into(),
            sender,
            receiver,
            action,
            payload,
            provenance,
            created_at_ms,
        };
        envelope.validate()?;
        Ok(envelope)
    }

    /// Re-validates the closed fields and the provenance chain.
    pub fn validate(&self) -> Result<(), EnvelopeError> {
        if self.envelope_version != ENVELOPE_VERSION {
            return Err(EnvelopeError::UnsupportedVersion(self.envelope_version));
        }
        check_token("audit_id", &self.audit_id)?;
        self.validate_payload()?;
        self.provenance
            .validate()
            .map_err(|error| invalid("provenance", error.to_string()))?;
        Timestamp::from_millis(self.created_at_ms)
            .map_err(|error| invalid("created_at_ms", error.to_string()))?;
        Ok(())
    }

    fn validate_payload(&self) -> Result<(), EnvelopeError> {
        check_token("payload.record_id", &self.payload.record_id)?;
        if let Some(workspace) = &self.payload.source_workspace {
            check_token("payload.source_workspace", workspace)?;
        }
        if let Some(workspace) = &self.payload.target_workspace {
            check_token("payload.target_workspace", workspace)?;
        }
        if let Some(permission) = &self.payload.permission {
            if rhizoma_storage::SharePermission::parse(permission).is_none() {
                return Err(invalid(
                    "payload.permission",
                    format!("{permission:?} is not one of read, write, share, admin"),
                ));
            }
        }
        Ok(())
    }

    /// Deterministic JSON serialization of the validated envelope.
    pub fn to_json(&self) -> Result<String, EnvelopeError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| EnvelopeError::Json(error.to_string()))
    }

    /// Validates one envelope document loudly: header first, then the closed
    /// payload vocabulary and the provenance chain.
    pub fn parse(raw: &str) -> Result<Self, EnvelopeError> {
        let value: serde_json::Value =
            serde_json::from_str(raw).map_err(|error| EnvelopeError::Json(error.to_string()))?;
        let object = value.as_object().ok_or_else(|| {
            EnvelopeError::Json("envelope document must be a JSON object".to_string())
        })?;
        let version = match object.get("envelope_version") {
            None | Some(serde_json::Value::Null) => return Err(EnvelopeError::MissingVersion),
            Some(serde_json::Value::Number(number)) => number
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| invalid("envelope_version", "must be a non-negative integer"))?,
            Some(_) => {
                return Err(invalid(
                    "envelope_version",
                    "must be a non-negative integer",
                ));
            }
        };
        if version != ENVELOPE_VERSION {
            return Err(EnvelopeError::UnsupportedVersion(version));
        }
        let audit_id = match object.get("audit_id") {
            Some(serde_json::Value::String(text)) => text.clone(),
            Some(_) => return Err(invalid("audit_id", "must be a non-empty string")),
            None => return Err(invalid("audit_id", "must be a non-empty string")),
        };
        let sender = match object.get("sender") {
            Some(serde_json::Value::String(text)) => check_agent("sender", text)?,
            _ => return Err(invalid("sender", "must be a non-empty string")),
        };
        let receiver = match object.get("receiver") {
            Some(serde_json::Value::String(text)) => check_agent("receiver", text)?,
            _ => return Err(invalid("receiver", "must be a non-empty string")),
        };
        let action = match object.get("action") {
            Some(serde_json::Value::String(text)) => {
                EnvelopeAction::parse(text).ok_or_else(|| {
                    invalid("action", format!("{text:?} is not one of share, transfer"))
                })?
            }
            _ => return Err(invalid("action", "must be a non-empty string")),
        };
        let payload_value = object
            .get("payload")
            .ok_or_else(|| invalid("payload", "must be a JSON object"))?;
        let payload: EnvelopePayload = serde_json::from_value(payload_value.clone())
            .map_err(|error| invalid("payload", error.to_string()))?;
        let provenance_value = object
            .get("provenance")
            .ok_or_else(|| invalid("provenance", "must be a JSON object"))?;
        let provenance: Provenance = serde_json::from_value(provenance_value.clone())
            .map_err(|error| invalid("provenance", error.to_string()))?;
        let created_at_ms = match object.get("created_at_ms") {
            Some(serde_json::Value::Number(number)) => number
                .as_i64()
                .ok_or_else(|| invalid("created_at_ms", "must be an integer"))?,
            _ => return Err(invalid("created_at_ms", "must be an integer")),
        };
        Self::new(
            audit_id,
            sender,
            receiver,
            action,
            payload,
            provenance,
            created_at_ms,
        )
    }
}

/// Rejects a domain error coming from the provenance chain as a typed envelope error.
impl From<DomainError> for EnvelopeError {
    fn from(error: DomainError) -> Self {
        invalid("envelope", error.to_string())
    }
}
