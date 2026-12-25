//! Typed MCP transport errors and the JSON-RPC codes they map onto.
//!
//! Two surfaces are distinguished exactly like the audited Python server:
//!
//! - a **JSON-RPC error** ([`McpError::code`]), for a malformed request, an
//!   unknown method, a missing required parameter or a disabled/unknown tool;
//! - a **structured tool result** (`{"error": …}` inside a successful
//!   result), used by the three read-only curation tools for a validation
//!   problem. That shape is produced by the tool dispatch directly, never by an
//!   error type, so the two can never be conflated.

use rhizoma_context::ContextError;
use rhizoma_memory::MemoryError;
use rhizoma_server::ServerError;
use thiserror::Error;

/// JSON-RPC 2.0 parse error.
pub const PARSE_ERROR: i32 = -32700;
/// JSON-RPC 2.0 invalid request.
pub const INVALID_REQUEST: i32 = -32600;
/// JSON-RPC 2.0 method not found.
pub const METHOD_NOT_FOUND: i32 = -32601;
/// JSON-RPC 2.0 invalid params.
pub const INVALID_PARAMS: i32 = -32602;
/// JSON-RPC 2.0 internal error (the audited code for a refused tool call).
pub const INTERNAL_ERROR: i32 = -32603;

/// Every failure of the MCP transport.
#[derive(Debug, Error)]
pub enum McpError {
    /// The line was not a JSON document.
    #[error("Parse error")]
    ParseError,
    /// The line was not a JSON-RPC request object.
    #[error("{0}")]
    InvalidRequest(String),
    /// The method is not served.
    #[error("Method '{method}' not found")]
    MethodNotFound {
        /// The refused method name.
        method: String,
    },
    /// The params object is malformed.
    #[error("{0}")]
    InvalidParams(String),
    /// The tool exists but the configuration switched it off.
    #[error("{0}")]
    DisabledTool(String),
    /// The tool does not exist.
    #[error("{0}")]
    ToolNotFound(String),
    /// A tool argument was refused by the audited validation.
    #[error("{0}")]
    BadArguments(String),
    /// The server could not be composed.
    #[error("{0}")]
    Configuration(String),
    /// Any other transport failure.
    #[error("{0}")]
    Internal(String),
    /// The service layer refused.
    #[error("{0}")]
    Server(ServerError),
}

impl McpError {
    /// The JSON-RPC error code this failure answers with.
    #[must_use]
    pub fn code(&self) -> i32 {
        match self {
            Self::ParseError => PARSE_ERROR,
            Self::InvalidRequest(_) => INVALID_REQUEST,
            Self::MethodNotFound { .. } => METHOD_NOT_FOUND,
            Self::InvalidParams(_) => INVALID_PARAMS,
            Self::DisabledTool(_)
            | Self::ToolNotFound(_)
            | Self::BadArguments(_)
            | Self::Configuration(_)
            | Self::Internal(_)
            | Self::Server(_) => INTERNAL_ERROR,
        }
    }

    /// The audited refusal of a required parameter that was not supplied.
    #[must_use]
    pub fn missing_parameter(name: &str) -> Self {
        Self::BadArguments(format!("Missing required parameter: {name}"))
    }

    /// The audited refusal text of a message from the memory engines.
    ///
    /// A [`MemoryError::Configuration`] is a validation refusal: its message is
    /// the pinned contract text, so it travels verbatim.
    #[must_use]
    pub fn memory_message(error: &MemoryError) -> String {
        match error {
            MemoryError::Configuration(message) => message.clone(),
            other => other.to_string(),
        }
    }
}

impl From<ServerError> for McpError {
    fn from(error: ServerError) -> Self {
        Self::Server(error)
    }
}

impl From<MemoryError> for McpError {
    fn from(error: MemoryError) -> Self {
        Self::BadArguments(Self::memory_message(&error))
    }
}

impl From<ContextError> for McpError {
    fn from(error: ContextError) -> Self {
        Self::BadArguments(error.to_string())
    }
}

/// Convenience result alias of the crate.
pub type McpResult<T> = Result<T, McpError>;
