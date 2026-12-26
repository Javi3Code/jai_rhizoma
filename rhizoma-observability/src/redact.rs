//! Content redaction by construction.
//!
//! Everything here is pure and deterministic: no I/O, no wall-clock reads, no
//! regex dependency. Secret-shaped content is replaced by [`REDACTED`] before an
//! [`crate::event::Event`] is stored or emitted.

use std::collections::BTreeMap;

/// Replacement text emitted for every redacted secret.
pub const REDACTED: &str = "[REDACTED]";

/// Field-name tokens whose values are always redacted regardless of shape.
pub const SENSITIVE_KEY_TOKENS: &[&str] =
    &["token", "secret", "password", "api_key", "authorization"];

/// Minimum length of a hex blob that is treated as a secret.
const MIN_HEX_BLOB_LEN: usize = 16;
/// Minimum length of a base64-like blob that is treated as a secret.
const MIN_BASE64_BLOB_LEN: usize = 24;
/// Minimum length of the suffix after a provider key prefix.
const MIN_PROVIDER_SUFFIX_LEN: usize = 8;

/// Returns `true` when `key` contains a sensitive field-name token.
///
/// Matching is case-insensitive; `-` and spaces are normalised to `_`, and a
/// separator-free form is also checked so camelCase names such as `apiKey` match.
pub fn is_sensitive_key(key: &str) -> bool {
    let normalized = key.to_ascii_lowercase().replace(['-', ' '], "_");
    let compact: String = normalized.chars().filter(|c| *c != '_').collect();
    SENSITIVE_KEY_TOKENS
        .iter()
        .any(|token| normalized.contains(token) || compact.contains(&token.replace('_', "")))
}

/// Deterministic content-redaction policy with default secret-shaped rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RedactionPolicy;

impl RedactionPolicy {
    /// Creates the default policy.
    pub const fn new() -> Self {
        Self
    }

    /// Returns `true` when `key` must have its value redacted regardless of shape.
    pub fn is_sensitive_key(&self, key: &str) -> bool {
        is_sensitive_key(key)
    }

    /// Redacts secret-shaped content from `input`.
    pub fn redact(&self, input: &str) -> String {
        redact_str(input)
    }

    /// Redacts every field; sensitive field names are redacted regardless of shape.
    pub fn redact_fields(&self, fields: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        fields
            .iter()
            .map(|(key, value)| {
                let redacted = if is_sensitive_key(key) {
                    REDACTED.to_owned()
                } else {
                    self.redact(value)
                };
                (key.clone(), redacted)
            })
            .collect()
    }
}

/// Convenience wrapper applying the default policy to a string.
pub fn redact(input: &str) -> String {
    RedactionPolicy::new().redact(input)
}

/// Convenience wrapper applying the default policy to a field map.
pub fn redact_fields(fields: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    RedactionPolicy::new().redact_fields(fields)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProviderKind {
    Sk,
    Ghp,
    Akia,
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_blob_core_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/'
}

fn is_value_delimiter(byte: u8) -> bool {
    byte.is_ascii_whitespace()
        || matches!(
            byte,
            b';' | b',' | b'&' | b'"' | b'\'' | b'(' | b')' | b'{' | b'}'
        )
}

fn is_bearer_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

fn provider_prefix(bytes: &[u8], at: usize) -> Option<(usize, ProviderKind)> {
    if bytes.get(at..).is_some_and(|rest| rest.starts_with(b"sk-")) {
        Some((3, ProviderKind::Sk))
    } else if bytes
        .get(at..)
        .is_some_and(|rest| rest.starts_with(b"ghp_"))
    {
        Some((4, ProviderKind::Ghp))
    } else if bytes
        .get(at..)
        .is_some_and(|rest| rest.starts_with(b"AKIA"))
    {
        Some((4, ProviderKind::Akia))
    } else {
        None
    }
}

fn provider_suffix_end(kind: ProviderKind, bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while end < bytes.len() {
        let byte = bytes[end];
        let accepted = match kind {
            ProviderKind::Sk => is_ident_byte(byte) || byte == b'-',
            ProviderKind::Ghp => byte.is_ascii_alphanumeric(),
            ProviderKind::Akia => byte.is_ascii_uppercase() || byte.is_ascii_digit(),
        };
        if !accepted {
            break;
        }
        end += 1;
    }
    end
}

fn blob_run_end(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while end < bytes.len() && is_blob_core_byte(bytes[end]) {
        end += 1;
    }
    end
}

fn blob_qualifies(core: &[u8]) -> bool {
    if core.len() >= MIN_HEX_BLOB_LEN
        && core.iter().all(|byte| byte.is_ascii_hexdigit())
        && core.iter().any(|byte| byte.is_ascii_alphabetic())
    {
        return true;
    }
    core.len() >= MIN_BASE64_BLOB_LEN
        && core.iter().any(|byte| byte.is_ascii_uppercase())
        && core.iter().any(|byte| byte.is_ascii_lowercase())
        && core.iter().any(|byte| byte.is_ascii_digit())
}

fn looks_secret_shaped(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if let Some((prefix_len, kind)) = provider_prefix(bytes, 0) {
        let suffix_len = provider_suffix_end(kind, bytes, prefix_len) - prefix_len;
        if suffix_len >= MIN_PROVIDER_SUFFIX_LEN {
            return true;
        }
    }
    let core_end = blob_run_end(bytes, 0);
    if core_end == 0 {
        return false;
    }
    blob_qualifies(&bytes[..core_end]) && bytes[core_end..].iter().all(|byte| *byte == b'=')
}

fn redact_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while cursor < input.len() {
        if let Some(next) = try_bearer(input, cursor, &mut out) {
            cursor = next;
            continue;
        }
        if let Some(next) = try_provider_key(input, cursor, &mut out) {
            cursor = next;
            continue;
        }
        if let Some(next) = try_env_pair(input, cursor, &mut out) {
            cursor = next;
            continue;
        }
        if let Some(next) = try_blob(input, cursor, &mut out) {
            cursor = next;
            continue;
        }
        let character = input[cursor..].chars().next().expect("valid char boundary");
        out.push(character);
        cursor += character.len_utf8();
    }
    out
}

fn try_bearer(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if bytes.get(at..at + 6)?.len() < 6 || !bytes[at..at + 6].eq_ignore_ascii_case(b"bearer") {
        return None;
    }
    if at > 0 && bytes[at - 1].is_ascii_alphanumeric() {
        return None;
    }
    let mut cursor = at + 6;
    if !matches!(bytes.get(cursor), Some(b' ' | b'\t')) {
        return None;
    }
    while matches!(bytes.get(cursor), Some(b' ' | b'\t')) {
        cursor += 1;
    }
    let token_start = cursor;
    while cursor < bytes.len() && is_bearer_token_byte(bytes[cursor]) {
        cursor += 1;
    }
    if cursor == token_start {
        return None;
    }
    out.push_str(&input[at..token_start]);
    out.push_str(REDACTED);
    Some(cursor)
}

fn try_provider_key(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if at > 0 && bytes[at - 1].is_ascii_alphanumeric() {
        return None;
    }
    let (prefix_len, kind) = provider_prefix(bytes, at)?;
    let suffix_start = at + prefix_len;
    let end = provider_suffix_end(kind, bytes, suffix_start);
    if end - suffix_start < MIN_PROVIDER_SUFFIX_LEN {
        return None;
    }
    out.push_str(REDACTED);
    Some(end)
}

fn try_env_pair(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if at > 0 && is_ident_byte(bytes[at - 1]) {
        return None;
    }
    if !bytes.get(at).is_some_and(|byte| is_ident_start(*byte)) {
        return None;
    }
    let mut key_end = at;
    while key_end < bytes.len() && is_ident_byte(bytes[key_end]) {
        key_end += 1;
    }
    if bytes.get(key_end) != Some(&b'=') {
        return None;
    }
    let key = &input[at..key_end];
    let value_start = key_end + 1;
    if value_start >= bytes.len() {
        return None;
    }

    let first = bytes[value_start];
    // JSON-escaped quoted value (T9, the T8 verifier's finding): a persisted
    // payload carries its string values JSON-escaped, so a quoted secret
    // arrives as `key=\"value\"`. Scan for the value's closing `\"` or the
    // JSON string's bare `"` terminator, whichever comes first, and redact
    // the value between them — the document stays parseable.
    if first == b'\\' && bytes.get(value_start + 1) == Some(&b'"') {
        let mut end = value_start + 2;
        let mut json_terminator: Option<usize> = None;
        // R2-002 (T15): track the backslash run so a `\"` whose backslash is
        // itself escaped — the second half of a `\\` escaped backslash — is
        // not read as the value's closing quote. After an EVEN backslash run
        // the quote is bare: it is the JSON string's terminator (a value
        // ending in an escaped backslash right before the terminator used to
        // have its terminator consumed, breaking the document in every field
        // order). After an ODD run the final backslash escapes the quote:
        // the value's closing `\"` (T9), and the scan stops on it.
        let mut backslash_run = 0usize;
        while end < bytes.len() {
            let byte = bytes[end];
            if byte == b'\\' {
                backslash_run += 1;
                end += 1;
                continue;
            }
            if byte == b'"' {
                if backslash_run % 2 == 1 {
                    // Odd run: the final backslash escapes this quote — the
                    // value's closing `\"` (T9). Step back onto the
                    // backslash so the pair stays out of `inner` and
                    // `consumed_end` covers both bytes, exactly as the
                    // pre-T15 scan did.
                    end -= 1;
                    break;
                }
                // Even run (including none): the bare quote is the JSON
                // string's terminator.
                json_terminator = Some(end);
                break;
            }
            backslash_run = 0;
            end += 1;
        }
        let inner = &input[value_start + 2..end];
        if inner.is_empty() {
            return None;
        }
        if !is_sensitive_key(key) && !looks_secret_shaped(inner) {
            return None;
        }
        let consumed_end = match json_terminator {
            // The JSON string ends here: leave the terminator in place so
            // the document stays parseable.
            Some(pos) => pos,
            // The value's closing `\"` stays; the scan stopped on it.
            None if end < bytes.len() => end + 2,
            // The value runs to the end of the input.
            None => bytes.len(),
        };
        out.push_str(&input[at..value_start]);
        out.push_str("\\\"");
        out.push_str(REDACTED);
        if json_terminator.is_none() && end < bytes.len() {
            out.push_str("\\\"");
        }
        return Some(consumed_end);
    }
    if first == b'"' || first == b'\'' {
        let quote = first;
        // R2-002 (T15): in a JSON payload the bare quote after `=` is a
        // string boundary, never a value quote — string values carry their
        // quotes JSON-escaped (`\"`, the branch above), so a bare `"` after
        // `=` is the JSON string's terminator (the query ended with `key=`)
        // and a bare `'` after `=` is the last content char of the string
        // value (json_escape does not escape `'`), followed by the
        // terminator. The terminator is followed by a JSON structural
        // character (`,`, `}`, `]`, `:`); the trailing `'` by the terminator
        // `"`. Whitespace between the boundary quote and the structural
        // character is valid JSON and is skipped. Leave the pair untouched
        // in those shapes: the pre-T15 scan consumed the terminator plus
        // the next field's opening quote and broke the document whenever
        // the query was not the last field (T9 only covered the query-last
        // order, where the scan runs into end-of-input).
        let mut probe = value_start + 1;
        while probe < bytes.len() && bytes[probe].is_ascii_whitespace() {
            probe += 1;
        }
        let string_boundary = match quote {
            b'"' => matches!(
                bytes.get(probe),
                Some(b',') | Some(b'}') | Some(b']') | Some(b':')
            ),
            _ => bytes.get(probe) == Some(&b'"'),
        };
        if string_boundary {
            return None;
        }
        let mut end = value_start + 1;
        while end < bytes.len() && bytes[end] != quote {
            end += 1;
        }
        // Unterminated quoted value (T9): the closing quote is missing. In
        // a JSON payload the `"` after `=` is the string terminator, not a
        // value quote — consuming it corrupts the document (the pre-T9
        // trailing-`key=` corruption). Leave the pair untouched; the
        // emission-side redaction and the provider/bearer/blob layers still
        // catch secret-shaped content.
        if end >= bytes.len() {
            return None;
        }
        let inner = &input[value_start + 1..end];
        if inner.is_empty() {
            return None;
        }
        if !is_sensitive_key(key) && !looks_secret_shaped(inner) {
            return None;
        }
        out.push_str(&input[at..value_start + 1]);
        out.push_str(REDACTED);
        out.push(quote as char);
        return Some(end + 1);
    }

    let mut value_end = value_start;
    while value_end < bytes.len() && !is_value_delimiter(bytes[value_end]) {
        value_end += 1;
    }
    if value_end == value_start {
        return None;
    }
    let value = &input[value_start..value_end];
    let sensitive = is_sensitive_key(key);
    if !sensitive && !looks_secret_shaped(value) {
        return None;
    }
    let mut consumed_end = value_end;
    if sensitive && value.eq_ignore_ascii_case("bearer") {
        let mut cursor = value_end;
        while matches!(bytes.get(cursor), Some(b' ' | b'\t')) {
            cursor += 1;
        }
        let token_start = cursor;
        while cursor < bytes.len() && is_bearer_token_byte(bytes[cursor]) {
            cursor += 1;
        }
        if cursor > token_start {
            consumed_end = cursor;
        }
    }
    out.push_str(&input[at..value_start]);
    out.push_str(REDACTED);
    Some(consumed_end)
}

fn try_blob(input: &str, at: usize, out: &mut String) -> Option<usize> {
    let bytes = input.as_bytes();
    if at > 0 && is_blob_core_byte(bytes[at - 1]) {
        return None;
    }
    let core_end = blob_run_end(bytes, at);
    if core_end == at || !blob_qualifies(&bytes[at..core_end]) {
        return None;
    }
    let mut end = core_end;
    while end < bytes.len() && bytes[end] == b'=' {
        end += 1;
    }
    out.push_str(REDACTED);
    Some(end)
}
