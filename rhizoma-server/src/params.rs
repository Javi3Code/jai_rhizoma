//! Query-string and JSON-body parameter parsing with the audited bounded
//! guards (`_bounded_int`, `_bounded_text` messages preserved verbatim).

use serde_json::{Map, Value};

use crate::error::ServerError;

/// The parsed query string of one request (first value wins, blank values
/// dropped — the audited `urllib.parse.parse_qs` default).
#[derive(Debug, Clone, Default)]
pub struct QueryParams {
    pairs: Vec<(String, String)>,
}

impl QueryParams {
    /// Parses `query` (the part after `?`, without the `?`).
    pub fn parse(query: Option<&str>) -> Self {
        let mut pairs = Vec::new();
        let Some(query) = query else {
            return Self { pairs };
        };
        for part in query.split('&') {
            if part.is_empty() {
                continue;
            }
            let (raw_key, raw_value) = part.split_once('=').unwrap_or((part, ""));
            let key = percent_decode(raw_key, true);
            let value = percent_decode(raw_value, true);
            if key.is_empty() || value.is_empty() {
                continue;
            }
            pairs.push((key, value));
        }
        Self { pairs }
    }

    /// The first value of `name`, or `None` when absent or blank.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Percent-decodes `input`; `+` becomes a space only when `plus_as_space`.
pub fn percent_decode(input: &str, plus_as_space: bool) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if plus_as_space && byte == b'+' {
            out.push(b' ');
            index += 1;
        } else if byte == b'%' && index + 2 < bytes.len() {
            let high = (bytes[index + 1] as char).to_digit(16);
            let low = (bytes[index + 2] as char).to_digit(16);
            match (high, low) {
                (Some(high), Some(low)) => {
                    out.push((high * 16 + low) as u8);
                    index += 3;
                }
                _ => {
                    out.push(byte);
                    index += 1;
                }
            }
        } else {
            out.push(byte);
            index += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A bounded integer query parameter (audited `_bounded_int`): the raw value
/// must parse as an integer within `minimum..=maximum`, else the exact
/// contract message is a 400.
pub fn bounded_int(
    params: &QueryParams,
    name: &str,
    default: usize,
    maximum: usize,
    minimum: usize,
) -> Result<usize, ServerError> {
    let raw = params
        .get(name)
        .map(str::to_string)
        .unwrap_or_else(|| default.to_string());
    let value = raw
        .trim()
        .parse::<i64>()
        .map_err(|_| ServerError::BadRequest(format!("{name} must be an integer, got '{raw}'")))?;
    if value < minimum as i64 || value > maximum as i64 {
        return Err(ServerError::BadRequest(format!(
            "{name} must be within {minimum}..{maximum}, got {value}"
        )));
    }
    Ok(value as usize)
}

/// A bounded text query parameter (audited `_bounded_text`): the value is
/// trimmed and an over-long value refuses with the exact contract message.
pub fn bounded_text(
    params: &QueryParams,
    name: &str,
    maximum: usize,
) -> Result<String, ServerError> {
    let value = params.get(name).unwrap_or("").trim().to_string();
    if value.chars().count() > maximum {
        return Err(ServerError::BadRequest(format!(
            "{name} is limited to {maximum} characters"
        )));
    }
    Ok(value)
}

/// A bounded integer JSON body field.
pub fn body_int(
    body: &Map<String, Value>,
    name: &str,
    default: usize,
    maximum: usize,
    minimum: usize,
) -> Result<usize, ServerError> {
    let Some(value) = body.get(name) else {
        return Ok(default);
    };
    let number = match value {
        Value::Number(number) => number.as_i64(),
        other => {
            return Err(ServerError::BadRequest(format!(
                "{name} must be an integer, got {}",
                render_json(other)
            )));
        }
    };
    let Some(number) = number else {
        return Err(ServerError::BadRequest(format!(
            "{name} must be an integer, got {}",
            render_json(value)
        )));
    };
    if number < minimum as i64 || number > maximum as i64 {
        return Err(ServerError::BadRequest(format!(
            "{name} must be within {minimum}..{maximum}, got {number}"
        )));
    }
    Ok(number as usize)
}

/// A required string JSON body field; a missing or blank value reports
/// `missing {name}`.
pub fn body_required_text(body: &Map<String, Value>, name: &str) -> Result<String, ServerError> {
    match body.get(name) {
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(value.trim().to_string()),
        Some(Value::String(_)) | None => Err(ServerError::BadRequest(format!("missing {name}"))),
        Some(other) => Err(ServerError::BadRequest(format!(
            "{name} must be a string, got {}",
            render_json(other)
        ))),
    }
}

fn render_json(value: &Value) -> String {
    match value {
        Value::String(text) => format!("'{text}'"),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_parsing_takes_first_value_and_drops_blank_values() {
        let params = QueryParams::parse(Some("q=deploy+notes&limit=5&limit=9&empty=&tag=%23ops"));
        assert_eq!(params.get("q"), Some("deploy notes"));
        assert_eq!(params.get("limit"), Some("5"));
        assert_eq!(params.get("empty"), None);
        assert_eq!(params.get("tag"), Some("#ops"));
        assert_eq!(QueryParams::parse(None).get("q"), None);
    }

    #[test]
    fn bounded_helpers_report_the_exact_contract_messages() {
        let params = QueryParams::parse(Some("limit=abc"));
        let error = bounded_int(&params, "limit", 50, 500, 1).expect_err("not an integer");
        assert_eq!(error.to_string(), "limit must be an integer, got 'abc'");

        let params = QueryParams::parse(Some("limit=0"));
        let error = bounded_int(&params, "limit", 50, 500, 1).expect_err("out of range");
        assert_eq!(error.to_string(), "limit must be within 1..500, got 0");

        let params = QueryParams::parse(Some(&format!("q={}", "x".repeat(257))));
        let error = bounded_text(&params, "q", 256).expect_err("too long");
        assert_eq!(error.to_string(), "q is limited to 256 characters");
    }

    #[test]
    fn body_helpers_render_python_style_messages() {
        let mut body = Map::new();
        body.insert("max_tokens".to_string(), Value::String("abc".to_string()));
        let error = body_int(&body, "max_tokens", 2000, 200_000, 0).expect_err("not an integer");
        assert_eq!(
            error.to_string(),
            "max_tokens must be an integer, got 'abc'"
        );

        let mut body = Map::new();
        body.insert("max_tokens".to_string(), Value::from(3.5));
        let error = body_int(&body, "max_tokens", 2000, 200_000, 0).expect_err("not an integer");
        assert_eq!(error.to_string(), "max_tokens must be an integer, got 3.5");
    }

    #[test]
    fn percent_decode_handles_escapes() {
        assert_eq!(percent_decode("a%2Fb", false), "a/b");
        assert_eq!(percent_decode("a+b", true), "a b");
        assert_eq!(percent_decode("a+b", false), "a+b");
        assert_eq!(percent_decode("100%", false), "100%");
    }
}
