//! JSON-RPC 2.0 framing for the stdio MCP transport: the bounded line reader,
//! the response shapes and the protocol constants.
//!
//! Framing is the audited subset every published protocol version shares:
//! one request document per line, one response document per line, nothing else
//! on stdout. A line longer than [`MAX_LINE_BYTES`] is refused without being
//! buffered, and the stream keeps serving the next line.

use std::io::{self, BufRead};

use serde_json::{Value, json};

/// The protocol version echoed when the client asks for none.
pub const PROTOCOL_VERSION: &str = "2025-06-18";

/// The server name reported by `initialize`.
pub const SERVER_NAME: &str = "rhizoma-mcp";

/// The server version reported by `initialize`.
pub const SERVER_VERSION: &str = "1.0.0";

/// The bound on one request line, in bytes (1 MiB).
pub const MAX_LINE_BYTES: usize = 1_048_576;

/// The result of reading one bounded line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LineOutcome {
    /// The stream ended with no pending bytes.
    Eof,
    /// One complete line (its trailing newline excluded).
    Line(String),
    /// A line exceeded the bound; its remaining bytes were drained.
    TooLong,
}

/// The `initialize` result: the version the client asked for (or the shipped
/// default), the tool capability and the server identity.
#[must_use]
pub fn initialize_result(requested: Option<&str>) -> Value {
    let negotiated = requested
        .filter(|version| !version.trim().is_empty())
        .unwrap_or(PROTOCOL_VERSION);
    json!({
        "protocolVersion": negotiated,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
    })
}

/// A successful JSON-RPC 2.0 response.
#[must_use]
pub fn ok_response(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// An error JSON-RPC 2.0 response.
#[must_use]
pub fn error_response(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": code, "message": message},
    })
}

/// Serializes one response document; never fails for a response this crate
/// builds (the fallback is a static internal-error document).
#[must_use]
pub fn serialize(response: &Value) -> String {
    serde_json::to_string(response).unwrap_or_else(|_| {
        String::from(
            r#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"Internal error"}}"#,
        )
    })
}

/// Reads one line bounded to `max` bytes, draining an over-long line to its
/// newline so the stream stays aligned.
///
/// # Errors
///
/// Returns the reader's I/O error.
pub fn read_bounded_line<R: BufRead>(reader: &mut R, max: usize) -> io::Result<LineOutcome> {
    let mut buffer: Vec<u8> = Vec::new();
    let mut too_long = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            if too_long {
                return Ok(LineOutcome::TooLong);
            }
            if buffer.is_empty() {
                return Ok(LineOutcome::Eof);
            }
            return Ok(LineOutcome::Line(decode(buffer)));
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let take = newline.unwrap_or(available.len());
        if !too_long {
            if buffer.len() + take > max {
                too_long = true;
            } else {
                buffer.extend_from_slice(&available[..take]);
            }
        }
        let consume = take + usize::from(newline.is_some());
        reader.consume(consume);
        if newline.is_some() {
            if too_long {
                return Ok(LineOutcome::TooLong);
            }
            return Ok(LineOutcome::Line(decode(buffer)));
        }
    }
}

fn decode(bytes: Vec<u8>) -> String {
    String::from_utf8_lossy(&bytes).into_owned()
}
