//! Validated identifier newtypes.
//!
//! ADR-011 requires stable identities that are never free-form names: every id is
//! non-empty, bounded in length and free of control characters both at construction
//! and when deserialized.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{DomainError, DomainResult};

/// Maximum accepted length, in bytes, for [`MemoryId`] and [`AgentId`].
pub const MAX_ID_LEN: usize = 256;

/// Maximum accepted length, in bytes, for [`EntityKey`].
pub const MAX_ENTITY_KEY_LEN: usize = 512;

/// Shared validation for identifier-like tokens: non-blank, bounded, no control characters.
pub(crate) fn validate_token(raw: &str, kind: &'static str, max_len: usize) -> DomainResult<()> {
    if raw.trim().is_empty() {
        return Err(DomainError::InvalidId {
            kind,
            reason: "must not be empty".to_string(),
        });
    }
    if raw.len() > max_len {
        return Err(DomainError::InvalidId {
            kind,
            reason: format!("longer than {max_len} bytes"),
        });
    }
    if raw.chars().any(char::is_control) {
        return Err(DomainError::InvalidId {
            kind,
            reason: "must not contain control characters".to_string(),
        });
    }
    Ok(())
}

macro_rules! define_id {
    ($name:ident, $kind:literal, $max:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            /// Validated constructor: rejects blank, oversized and control-character values.
            pub fn new(raw: impl Into<String>) -> DomainResult<Self> {
                let raw = raw.into();
                validate_token(&raw, $kind, $max)?;
                Ok(Self(raw))
            }

            /// Borrows the validated raw value.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = DomainError;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                Self::new(value)
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> String {
                value.0
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                self.as_str()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = DomainError;

            fn from_str(raw: &str) -> Result<Self, Self::Err> {
                Self::new(raw)
            }
        }
    };
}

define_id!(
    MemoryId,
    "memory",
    MAX_ID_LEN,
    "Stable, content-independent record identifier (ADR-011: ULID/UUIDv7 in FASE 2)."
);
define_id!(
    AgentId,
    "agent",
    MAX_ID_LEN,
    "Stable agent identity; never a free-form display name (ADR-011)."
);
define_id!(
    EntityKey,
    "entity",
    MAX_ENTITY_KEY_LEN,
    "Canonical entity key used to index records by entity (e.g. `person:ada`)."
);
