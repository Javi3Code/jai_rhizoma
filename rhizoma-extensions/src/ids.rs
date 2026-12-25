//! Identifiers and version tokens of the extension system.
//!
//! `rhizoma-domain` owns the shared id vocabulary; the extension types are
//! declared here (they are not yet in the domain crate) and follow the same
//! validation contract: non-empty, bounded in length, no control characters,
//! validated both at construction and when deserialized.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{ExtensionError, ExtensionResult};

/// Maximum accepted length, in bytes, for extension-side identifiers.
pub const MAX_EXTENSION_ID_LEN: usize = 128;

pub(crate) fn validate_token(raw: &str, kind: &'static str, max_len: usize) -> ExtensionResult<()> {
    if raw.trim().is_empty() {
        return Err(ExtensionError::InvalidId {
            kind,
            reason: "must not be empty".to_string(),
        });
    }
    if raw.len() > max_len {
        return Err(ExtensionError::InvalidId {
            kind,
            reason: format!("longer than {max_len} bytes"),
        });
    }
    if raw.chars().any(char::is_control) {
        return Err(ExtensionError::InvalidId {
            kind,
            reason: "must not contain control characters".to_string(),
        });
    }
    Ok(())
}

macro_rules! define_extension_id {
    ($name:ident, $kind:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            /// Validated constructor: rejects blank, oversized and control-character values.
            pub fn new(raw: impl Into<String>) -> ExtensionResult<Self> {
                let raw = raw.into();
                validate_token(&raw, $kind, MAX_EXTENSION_ID_LEN)?;
                Ok(Self(raw))
            }

            /// Borrows the validated raw value.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl TryFrom<String> for $name {
            type Error = ExtensionError;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                Self::new(value)
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                self.as_str()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&self.0)
            }
        }

        impl FromStr for $name {
            type Err = ExtensionError;

            fn from_str(raw: &str) -> Result<Self, Self::Err> {
                Self::new(raw)
            }
        }
    };
}

define_extension_id!(
    ExtensionId,
    "extension",
    "Validated identifier of an extension (its manifest id)."
);
define_extension_id!(
    StrategyId,
    "strategy",
    "Validated identifier of a retrieval strategy an extension may register."
);
define_extension_id!(
    KindId,
    "kind",
    "Validated identifier of a memory kind an extension may register."
);
define_extension_id!(
    ToolId,
    "tool",
    "Validated identifier of an agent tool an extension may provide."
);
define_extension_id!(
    ConnectorId,
    "connector",
    "Validated identifier of a connector an extension may provide."
);

/// Semantic version `major.minor.patch` of an extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SemVer {
    /// Major version.
    pub major: u64,
    /// Minor version.
    pub minor: u64,
    /// Patch version.
    pub patch: u64,
}

impl SemVer {
    /// Builds a version triple.
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parses `major.minor.patch`; pre-release and build metadata are refused so
    /// versions stay totally ordered and comparable.
    pub fn parse(raw: &str) -> ExtensionResult<Self> {
        let invalid = |reason: &str| ExtensionError::InvalidId {
            kind: "version",
            reason: reason.to_string(),
        };
        let mut parts = raw.split('.');
        let (Some(major), Some(minor), Some(patch), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(invalid("expected `major.minor.patch`"));
        };
        let parse_part = |part: &str| -> ExtensionResult<u64> {
            if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(invalid("version components must be decimal digits"));
            }
            part.parse::<u64>()
                .map_err(|_| invalid("version component is out of range"))
        };
        Ok(Self {
            major: parse_part(major)?,
            minor: parse_part(minor)?,
            patch: parse_part(patch)?,
        })
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

impl TryFrom<String> for SemVer {
    type Error = ExtensionError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<SemVer> for String {
    fn from(value: SemVer) -> Self {
        value.to_string()
    }
}

impl FromStr for SemVer {
    type Err = ExtensionError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse(raw)
    }
}
