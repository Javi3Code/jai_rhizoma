//! Typed server errors (ADR-015: `thiserror`, no panics on library paths, no
//! error ever carries record content).

use rhizoma_domain::DomainError;
use rhizoma_memory::MemoryError;
use rhizoma_storage::StorageError;
use thiserror::Error;

/// Every failure of the server library, the service layer and the transport.
#[derive(Debug, Error)]
pub enum ServerError {
    /// The configuration is unusable (missing path, bad admin token).
    #[error("invalid configuration: {0}")]
    Configuration(String),
    /// The bind host is not one of the loopback hosts; refused before any socket.
    #[error(
        "server binds loopback only; {host:?} is not a loopback host (allowed: 127.0.0.1, localhost, ::1)"
    )]
    NonLoopbackHost {
        /// The rejected host value.
        host: String,
    },
    /// A socket or filesystem operation failed.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// A request parameter or body was rejected.
    #[error("{0}")]
    BadRequest(String),
    /// The acting agent is not permitted to perform the requested action.
    #[error("{0}")]
    Forbidden(String),
    /// The requested resource does not exist.
    #[error("{0}")]
    NotFound(String),
    /// The HTTP method is not served.
    #[error("{0}")]
    MethodNotAllowed(String),
    /// An append-only version contract was violated.
    #[error("{0}")]
    Conflict(String),
    /// An opt-in capability is not available in this build.
    #[error("{0}")]
    Unavailable(String),
    /// Any other failure.
    #[error("{0}")]
    Internal(String),
    /// A domain invariant was violated.
    #[error(transparent)]
    Domain(#[from] DomainError),
    /// The memory engine refused.
    #[error(transparent)]
    Memory(MemoryError),
    /// The canonical store refused.
    #[error(transparent)]
    Storage(#[from] StorageError),
}

impl ServerError {
    /// The HTTP status code for this error (one place, transport reads it).
    pub fn status_code(&self) -> u16 {
        match self {
            Self::BadRequest(_) | Self::Domain(_) => 400,
            Self::Forbidden(_) => 403,
            Self::NotFound(_) | Self::Memory(MemoryError::NotFound(_)) => 404,
            Self::MethodNotAllowed(_) => 405,
            Self::Conflict(_) | Self::Memory(MemoryError::Conflict(_)) => 409,
            Self::Unavailable(_) => 503,
            Self::Configuration(_)
            | Self::NonLoopbackHost { .. }
            | Self::Io(_)
            | Self::Internal(_)
            | Self::Storage(_)
            | Self::Memory(_) => 500,
        }
    }

    /// Maps one [`MemoryError`] onto the closed server error shapes.
    pub fn from_memory(error: MemoryError) -> Self {
        match error {
            MemoryError::ScopeDenied { .. } => Self::Forbidden(error.to_string()),
            MemoryError::Conflict(message) => Self::Conflict(message),
            MemoryError::NotFound(message) => Self::NotFound(message),
            MemoryError::Domain(domain) => Self::BadRequest(domain.to_string()),
            other => Self::Memory(other),
        }
    }
}

impl From<MemoryError> for ServerError {
    fn from(error: MemoryError) -> Self {
        Self::from_memory(error)
    }
}

/// Convenience result alias of the crate.
pub type ServerResult<T> = Result<T, ServerError>;
