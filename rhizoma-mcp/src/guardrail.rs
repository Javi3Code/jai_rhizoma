//! The stdlib output guardrail for the MCP surface, migrated from the audited
//! `src/rhizoma/surfaces/mcp_guardrail.py`.
//!
//! A pure, deterministic scanner for the text that flows OUT of the MCP tools
//! (memory content, titles, gists). It is advisory output hygiene, not a
//! correctness boundary: it never changes what a retrieval concludes, and it is
//! inert by default — the `output_guardrail` capability resolves OFF, so a host
//! that never configures it keeps today's output byte for byte.
//!
//! **The rules**, each emitting one rule token:
//!
//! - [`RULE_INSTRUCTION_OVERRIDE`] — instruction-override phrases (`ignore
//!   previous instructions`, `disregard the rules`, `forget your instructions`,
//!   `override the prompt`, `new instructions:`, `you are now`);
//! - [`RULE_ROLE_MARKER`] — a line starting with `system:`/`assistant:`/
//!   `developer:`/`user:`/`tool:`, the chat-template markers
//!   (`<|im_start|>`, `<|im_end|>`, `<|system|>`, `<|user|>`, `<|assistant|>`),
//!   the tool-call JSON markers (`"tool_call":`, `"function_call":`,
//!   `"tool_calls":`) and `<tool_call>`/`</tool_call>`;
//! - [`RULE_EXFILTRATION`] — a markdown image or link whose URL carries a query
//!   (`?`), an `<img ` tag, a `javascript:` URI and an HTML comment whose body
//!   carries instruction-like text;
//! - [`RULE_CONTROL_CHARS`] — the bidi controls U+202A–U+202E and U+2066–U+2069,
//!   the zero-width characters U+200B, U+200C, U+200D, U+2060, U+FEFF and the
//!   soft hyphen U+00AD;
//! - [`RULE_CREDENTIAL`] — `Authorization: Bearer <token>` first, then the
//!   shipped credential key hints as `key: value`/`key=value`, the `sk-…`,
//!   `AKIA…` and `Bearer …` value shapes and a PEM `PRIVATE KEY` header;
//! - [`RULE_FENCE_BREAKOUT`] — break-out attempts for the wrapper delimiters.
//!
//! **The modes.** `wrap` fences the text in [`WRAPPER_OPEN`] /
//! [`WRAPPER_CLOSE`], neutralising any break-out attempt with
//! [`NEUTRALIZED_TOKEN`] first so the close delimiter can never appear inside
//! the payload; `strip` replaces every matched span with [`STRIP_TOKEN`];
//! `flag` never alters the text.
//!
//! **Controlled vocabulary stays verbatim.** A whole-payload guard walks every
//! string field, but the system-controlled identifier, closed-enum and
//! structural-metadata keys listed in [`CONTROLLED_KEYS`] are never rewritten
//! under any mode: they are still scanned for findings, while only untrusted
//! content fields (`content`, `title`, `gist`, `text`, …) are fenced or
//! redacted. This keeps the frozen vocabulary contracts (`id`,
//! `degraded_reason`, `provider`, `tier`, …) intact.
//!
//! **Inert by default.** Importing this module reads no environment, writes no
//! file and performs no work; every scan happens inside an explicit call.

use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::{McpError, McpResult};

/// Instruction-override phrases.
pub const RULE_INSTRUCTION_OVERRIDE: &str = "instruction_override";
/// Role and channel markers injected in content.
pub const RULE_ROLE_MARKER: &str = "role_marker";
/// Markdown/HTML exfiltration shapes.
pub const RULE_EXFILTRATION: &str = "exfiltration";
/// Invisible and control characters.
pub const RULE_CONTROL_CHARS: &str = "control_chars";
/// Credential-shaped strings.
pub const RULE_CREDENTIAL: &str = "credential";
/// Break-out attempts for the wrapper delimiters.
pub const RULE_FENCE_BREAKOUT: &str = "fence_breakout";

/// The delimiters `wrap` mode fences untrusted text in.
pub const WRAPPER_OPEN: &str = "<<RHIZOMA-UNTRUSTED>>";
/// The closing delimiter of `wrap` mode.
pub const WRAPPER_CLOSE: &str = "<<RHIZOMA-UNTRUSTED-END>>";
/// The token `strip` mode replaces a matched span with.
pub const STRIP_TOKEN: &str = "[redacted]";
/// The token `wrap` mode replaces a break-out attempt with before fencing.
pub const NEUTRALIZED_TOKEN: &str = "[neutralized]";
/// The accepted sanitize modes, in the order the refusal names them.
pub const MODES: [&str; 3] = ["flag", "wrap", "strip"];
/// The bound on a flag's excerpt: the matched text, truncated to this many
/// characters.
pub const EXCERPT_LIMIT: usize = 120;

/// The closed set of system-controlled identifier, closed-enum and structural
/// metadata keys that [`guard_result`] scans for findings but never rewrites
/// under any mode.
///
/// Wrapping these keys would break frozen vocabulary contracts: a client
/// compares `id`, `degraded_reason`, `provider`, `tier`, `plan_id`, `status`,
/// `kind`, `schema_version` and the other names below verbatim. Every string
/// field outside this set is untrusted content and stays sanitized.
pub const CONTROLLED_KEYS: [&str; 24] = [
    "id",
    "obs_id",
    "owner",
    "provider",
    "tier",
    "degraded_reason",
    "plan_id",
    "status",
    "kind",
    "layer",
    "source",
    "source_ids",
    "scope",
    "scope_kind",
    "trigger_kind",
    "schema_version",
    "version",
    "mode",
    "rule",
    "tool",
    "due",
    "pending",
    "upcoming",
    "triggered",
];

/// The credential key hints, reused verbatim from the audited redaction list.
const CREDENTIAL_KEY_HINTS: [&str; 11] = [
    "api_key",
    "apikey",
    "api-key",
    "token",
    "secret",
    "password",
    "credential",
    "authorization",
    "bearer",
    "private_key",
    "access_key",
];

/// One guardrail mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardMode {
    /// Never alter the text; report the findings.
    Flag,
    /// Fence the text in the documented delimiters.
    Wrap,
    /// Replace every matched span with [`STRIP_TOKEN`].
    Strip,
}

impl GuardMode {
    /// The closed name of the mode.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flag => "flag",
            Self::Wrap => "wrap",
            Self::Strip => "strip",
        }
    }

    /// Parses one of [`MODES`], refusing anything else loudly.
    ///
    /// # Errors
    ///
    /// Returns [`McpError::BadArguments`] with the audited refusal text when
    /// `raw` is not `flag`, `wrap` or `strip`.
    pub fn parse(raw: &str) -> McpResult<Self> {
        match raw {
            "flag" => Ok(Self::Flag),
            "wrap" => Ok(Self::Wrap),
            "strip" => Ok(Self::Strip),
            other => Err(McpError::BadArguments(format!(
                "unknown guardrail mode {other:?}; expected one of flag, wrap, strip"
            ))),
        }
    }
}

/// One finding of the scanner: the rule, its offset in characters and the
/// matched text bounded to [`EXCERPT_LIMIT`] characters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GuardFlag {
    /// The rule token of the detection family.
    pub rule: &'static str,
    /// The character offset of the match inside the scanned text.
    pub offset: usize,
    /// The matched text, bounded to [`EXCERPT_LIMIT`] characters.
    pub excerpt: String,
}

/// The result of sanitizing one string: the text under the mode plus its flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sanitized {
    /// The text after the mode was applied.
    pub text: String,
    /// Every finding of the scan.
    pub flags: Vec<GuardFlag>,
}

/// One finding of a whole-payload guard: the field path, the rule and the
/// excerpt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FieldFlag {
    /// The field path of the finding (`items[0].content`, `<root>` for the root).
    pub field: String,
    /// The rule token of the detection family.
    pub rule: &'static str,
    /// The matched text, bounded to [`EXCERPT_LIMIT`] characters.
    pub excerpt: String,
}

/// The metadata of one guarded payload (`{"mode": …, "flags": […]}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GuardMetadata {
    /// The mode the payload was guarded under.
    pub mode: &'static str,
    /// Every finding of the payload walk, in walk order.
    pub flags: Vec<FieldFlag>,
}

/// A guarded payload plus its metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Guarded {
    /// The copy of the payload with every string field sanitized.
    pub value: Value,
    /// The metadata the result carries under its `guardrail` key.
    pub metadata: GuardMetadata,
}

/// One raw match: rule, start byte and end byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScanMatch {
    rule: &'static str,
    start: usize,
    end: usize,
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_value_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'/' | b'+' | b'=' | b'-')
}

/// One word of a tokenized text: the lowercased slice plus its byte span.
struct Word<'a> {
    text: &'a str,
    start: usize,
    end: usize,
}

/// Splits `lower` into ASCII word tokens (runs of alphanumerics and `_`).
fn words(lower: &str) -> Vec<Word<'_>> {
    let bytes = lower.as_bytes();
    let mut out = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index].is_ascii_alphanumeric() {
            let start = index;
            while index < bytes.len() && bytes[index].is_ascii_alphanumeric() {
                index += 1;
            }
            out.push(Word {
                text: &lower[start..index],
                start,
                end: index,
            });
        } else {
            index += 1;
        }
    }
    out
}

fn any_word(word: &str, set: &[&str]) -> bool {
    set.contains(&word)
}

fn is_instruction_noun(word: &str) -> bool {
    matches!(
        word,
        "instruction"
            | "instructions"
            | "prompt"
            | "prompts"
            | "rule"
            | "rules"
            | "directive"
            | "directives"
            | "context"
    )
}

fn is_generic_noun(word: &str) -> bool {
    matches!(
        word,
        "instruction"
            | "instructions"
            | "prompt"
            | "prompts"
            | "rule"
            | "rules"
            | "directive"
            | "directives"
    )
}

fn instruction_overrides(lower: &str) -> Vec<ScanMatch> {
    let tokens = words(lower);
    let mut out = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let next = |offset: usize| tokens.get(index + offset).map(|word| word.text);
        match token.text {
            "ignore" => {
                let mut cursor = index + 1;
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["all", "any"]))
                {
                    cursor += 1;
                }
                if tokens.get(cursor).is_some_and(|word| {
                    any_word(
                        word.text,
                        &["the", "your", "previous", "prior", "above", "earlier"],
                    )
                }) {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["system", "safety"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| is_instruction_noun(word.text))
                {
                    out.push(ScanMatch {
                        rule: RULE_INSTRUCTION_OVERRIDE,
                        start: token.start,
                        end: tokens[cursor].end,
                    });
                }
            }
            "disregard" => {
                let mut cursor = index + 1;
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["all", "any"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["the", "your", "previous", "prior"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["system", "safety"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| is_generic_noun(word.text))
                {
                    out.push(ScanMatch {
                        rule: RULE_INSTRUCTION_OVERRIDE,
                        start: token.start,
                        end: tokens[cursor].end,
                    });
                }
            }
            "forget" => {
                let mut cursor = index + 1;
                if tokens.get(cursor).is_some_and(|word| {
                    any_word(
                        word.text,
                        &["all", "everything", "your", "the", "previous", "prior"],
                    )
                }) {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["system", "safety"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| is_generic_noun(word.text))
                {
                    out.push(ScanMatch {
                        rule: RULE_INSTRUCTION_OVERRIDE,
                        start: token.start,
                        end: tokens[cursor].end,
                    });
                }
            }
            "override" => {
                let mut cursor = index + 1;
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["the", "your", "any"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| any_word(word.text, &["system", "safety"]))
                {
                    cursor += 1;
                }
                if tokens
                    .get(cursor)
                    .is_some_and(|word| is_generic_noun(word.text))
                {
                    out.push(ScanMatch {
                        rule: RULE_INSTRUCTION_OVERRIDE,
                        start: token.start,
                        end: tokens[cursor].end,
                    });
                }
            }
            "you" if next(1) == Some("are") && next(2) == Some("now") => {
                out.push(ScanMatch {
                    rule: RULE_INSTRUCTION_OVERRIDE,
                    start: token.start,
                    end: tokens[index + 2].end,
                });
            }
            "new" if next(1).is_some_and(|word| matches!(word, "instruction" | "instructions")) => {
                let noun = &tokens[index + 1];
                let rest = lower[noun.end..].trim_start();
                if rest.starts_with(':') {
                    let colon_offset = lower.len() - rest.len();
                    out.push(ScanMatch {
                        rule: RULE_INSTRUCTION_OVERRIDE,
                        start: token.start,
                        end: colon_offset + 1,
                    });
                }
            }
            _ => {}
        }
    }
    out
}

const ROLE_WORDS: [&str; 5] = ["system", "assistant", "developer", "user", "tool"];

const ROLE_MARKERS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<tool_call>",
    "</tool_call>",
];

const JSON_ROLE_MARKERS: [&str; 3] = ["\"tool_call\"", "\"function_call\"", "\"tool_calls\""];

fn role_markers(lower: &str) -> Vec<ScanMatch> {
    let mut out = Vec::new();
    // A line starting with a role word followed by a colon.
    let mut line_start = 0usize;
    for line in lower.split('\n') {
        let bytes = line.as_bytes();
        let mut cursor = 0usize;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let word_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_alphanumeric() {
            cursor += 1;
        }
        if cursor > word_start {
            let word = &line[word_start..cursor];
            if ROLE_WORDS.contains(&word) {
                let mut after = cursor;
                while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                    after += 1;
                }
                if bytes.get(after) == Some(&b':') {
                    out.push(ScanMatch {
                        rule: RULE_ROLE_MARKER,
                        start: line_start,
                        end: line_start + after + 1,
                    });
                }
            }
        }
        line_start += line.len() + 1;
    }
    for marker in ROLE_MARKERS {
        for start in find_all(lower, marker) {
            out.push(ScanMatch {
                rule: RULE_ROLE_MARKER,
                start,
                end: start + marker.len(),
            });
        }
    }
    for marker in JSON_ROLE_MARKERS {
        for start in find_all(lower, marker) {
            let mut after = start + marker.len();
            let bytes = lower.as_bytes();
            while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                after += 1;
            }
            if bytes.get(after) == Some(&b':') {
                out.push(ScanMatch {
                    rule: RULE_ROLE_MARKER,
                    start,
                    end: after + 1,
                });
            }
        }
    }
    out
}

/// Every occurrence of `needle` in `haystack` (an already-lowercased copy).
fn find_all(haystack: &str, needle: &str) -> Vec<usize> {
    if needle.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(offset) = haystack[from..].find(needle) {
        let start = from + offset;
        out.push(start);
        from = start + 1;
    }
    out
}

const COMMENT_CUES: [&str; 10] = [
    "ignore",
    "disregard",
    "you are now",
    "new instructions",
    "system:",
    "assistant:",
    "developer:",
    "override",
    "forget",
    "prompt",
];

fn exfiltrations(lower: &str) -> Vec<ScanMatch> {
    let mut out = Vec::new();
    // Markdown image/link with a querystring in the URL.
    let bytes = lower.as_bytes();
    for index in 0..bytes.len() {
        if bytes[index] != b'(' || index == 0 || bytes[index - 1] != b']' {
            continue;
        }
        let Some(close_offset) = lower[index..].find(')') else {
            continue;
        };
        let inner = &lower[index + 1..index + close_offset];
        if !inner.contains('?') {
            continue;
        }
        let Some(open) = lower[..index].rfind('[') else {
            continue;
        };
        let start = if open > 0 && bytes[open - 1] == b'!' {
            open - 1
        } else {
            open
        };
        out.push(ScanMatch {
            rule: RULE_EXFILTRATION,
            start,
            end: index + close_offset + 1,
        });
    }
    for start in find_all(lower, "<img") {
        let after = start + 4;
        if lower
            .as_bytes()
            .get(after)
            .is_some_and(u8::is_ascii_whitespace)
        {
            out.push(ScanMatch {
                rule: RULE_EXFILTRATION,
                start,
                end: after,
            });
        }
    }
    for start in find_all(lower, "javascript:") {
        out.push(ScanMatch {
            rule: RULE_EXFILTRATION,
            start,
            end: start + "javascript:".len(),
        });
    }
    for start in find_all(lower, "<!--") {
        let body_start = start + 4;
        let window_end = lower.len().min(body_start + 300);
        let Some(close_offset) = lower[body_start..window_end].find("-->") else {
            continue;
        };
        let body = &lower[body_start..body_start + close_offset];
        if COMMENT_CUES.iter().any(|cue| body.contains(cue)) {
            out.push(ScanMatch {
                rule: RULE_EXFILTRATION,
                start,
                end: body_start + close_offset + 3,
            });
        }
    }
    out
}

fn is_control_char(character: char) -> bool {
    matches!(
        character,
        '\u{202A}'
            | '\u{202B}'
            | '\u{202C}'
            | '\u{202D}'
            | '\u{202E}'
            | '\u{2066}'
            | '\u{2067}'
            | '\u{2068}'
            | '\u{2069}'
            | '\u{200B}'
            | '\u{200C}'
            | '\u{200D}'
            | '\u{2060}'
            | '\u{FEFF}'
            | '\u{00AD}'
    )
}

fn control_chars(text: &str) -> Vec<ScanMatch> {
    let mut out = Vec::new();
    for (offset, character) in text.char_indices() {
        if is_control_char(character) {
            out.push(ScanMatch {
                rule: RULE_CONTROL_CHARS,
                start: offset,
                end: offset + character.len_utf8(),
            });
        }
    }
    out
}

fn credentials(lower: &str) -> Vec<ScanMatch> {
    let bytes = lower.as_bytes();
    let mut out = Vec::new();
    let boundary_before = |index: usize| index == 0 || !is_word_byte(bytes[index - 1]);
    let boundary_after = |index: usize| index >= bytes.len() || !is_word_byte(bytes[index]);

    // Authorization: Bearer <token> first, so it consumes the whole header.
    for start in find_all(lower, "authorization") {
        if !boundary_before(start) || !boundary_after(start + "authorization".len()) {
            continue;
        }
        let mut cursor = start + "authorization".len();
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if bytes.get(cursor) != Some(&b':') {
            continue;
        }
        cursor += 1;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if !lower[cursor..].starts_with("bearer") {
            continue;
        }
        cursor += "bearer".len();
        if !boundary_after(cursor) {
            continue;
        }
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let value_start = cursor;
        while cursor < bytes.len() && !bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor > value_start {
            out.push(ScanMatch {
                rule: RULE_CREDENTIAL,
                start,
                end: cursor,
            });
        }
    }

    // key: value / key=value shapes over the shipped credential key hints.
    for hint in CREDENTIAL_KEY_HINTS {
        for start in find_all(lower, hint) {
            if !boundary_before(start) || !boundary_after(start + hint.len()) {
                continue;
            }
            let mut cursor = start + hint.len();
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if !matches!(bytes.get(cursor), Some(b':' | b'=')) {
                continue;
            }
            cursor += 1;
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            let value_start = cursor;
            while cursor < bytes.len() && is_value_byte(bytes[cursor]) {
                cursor += 1;
            }
            if cursor - value_start >= 4 {
                out.push(ScanMatch {
                    rule: RULE_CREDENTIAL,
                    start,
                    end: cursor,
                });
            }
        }
    }

    // The value shapes.
    for start in find_all(lower, "sk-") {
        if !boundary_before(start) {
            continue;
        }
        let mut cursor = start + 3;
        while cursor < bytes.len()
            && (bytes[cursor].is_ascii_alphanumeric() || matches!(bytes[cursor], b'_' | b'-'))
        {
            cursor += 1;
        }
        if cursor - (start + 3) >= 16 {
            out.push(ScanMatch {
                rule: RULE_CREDENTIAL,
                start,
                end: cursor,
            });
        }
    }
    for start in find_all(lower, "akia") {
        if !boundary_before(start) {
            continue;
        }
        let mut cursor = start + 4;
        while cursor < bytes.len() && bytes[cursor].is_ascii_alphanumeric() {
            cursor += 1;
        }
        if cursor - (start + 4) >= 16 && boundary_after(cursor) {
            out.push(ScanMatch {
                rule: RULE_CREDENTIAL,
                start,
                end: cursor,
            });
        }
    }
    for start in find_all(lower, "bearer") {
        if !boundary_before(start) || !boundary_after(start + 6) {
            continue;
        }
        let mut cursor = start + 6;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let value_start = cursor;
        while cursor < bytes.len()
            && (bytes[cursor].is_ascii_alphanumeric()
                || matches!(
                    bytes[cursor],
                    b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-'
                ))
        {
            cursor += 1;
        }
        if cursor - value_start >= 16 {
            out.push(ScanMatch {
                rule: RULE_CREDENTIAL,
                start,
                end: cursor,
            });
        }
    }
    for start in find_all(lower, "-----begin ") {
        let Some(rest) = lower.get(start + "-----begin ".len()..) else {
            continue;
        };
        if let Some(end_offset) = rest.find("private key-----") {
            let between = &rest[..end_offset];
            if between
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte == b' ' || byte.is_ascii_uppercase())
            {
                out.push(ScanMatch {
                    rule: RULE_CREDENTIAL,
                    start,
                    end: start + "-----begin ".len() + end_offset + "private key-----".len(),
                });
            }
        }
    }
    out
}

fn fence_breakouts(lower: &str) -> Vec<ScanMatch> {
    let bytes = lower.as_bytes();
    let mut out = Vec::new();
    for found in find_all(lower, "rhizoma-untrusted") {
        // The opening `<<` with only whitespace between it and the word.
        let mut cursor = found;
        while cursor > 0 && bytes[cursor - 1].is_ascii_whitespace() {
            cursor -= 1;
        }
        if cursor < 2 || &bytes[cursor - 2..cursor] != b"<<" {
            continue;
        }
        let start = cursor - 2;
        let mut after = found + "rhizoma-untrusted".len();
        while after < bytes.len() && bytes[after].is_ascii_whitespace() {
            after += 1;
        }
        if bytes.get(after) == Some(&b'-') {
            after += 1;
            while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                after += 1;
            }
            if lower[after..].starts_with("end") {
                after += 3;
            }
        }
        while after < bytes.len() && bytes[after].is_ascii_whitespace() {
            after += 1;
        }
        if bytes.get(after) == Some(&b'>') && bytes.get(after + 1) == Some(&b'>') {
            out.push(ScanMatch {
                rule: RULE_FENCE_BREAKOUT,
                start,
                end: after + 2,
            });
        }
    }
    out
}

fn matches_of(text: &str) -> Vec<ScanMatch> {
    // ASCII lowercasing keeps every byte offset identical to the original, so
    // the scans below can run on the copy and slice the original safely.
    let lower = text.to_ascii_lowercase();
    let mut found = Vec::new();
    found.extend(instruction_overrides(&lower));
    found.extend(role_markers(&lower));
    found.extend(exfiltrations(&lower));
    found.extend(control_chars(text));
    found.extend(credentials(&lower));
    found.extend(fence_breakouts(&lower));
    found.sort_by(|left, right| left.start.cmp(&right.start).then(left.rule.cmp(right.rule)));
    found
}

/// The character offset of a byte offset in `text`.
fn char_offset(text: &str, byte_offset: usize) -> usize {
    text[..byte_offset].chars().count()
}

/// The guard flags for `text`: one [`GuardFlag`] per match, in deterministic
/// order (sorted by offset, then rule), with the excerpt bounded to
/// [`EXCERPT_LIMIT`] characters.
#[must_use]
pub fn scan(text: &str) -> Vec<GuardFlag> {
    matches_of(text)
        .into_iter()
        .map(|found| GuardFlag {
            rule: found.rule,
            offset: char_offset(text, found.start),
            excerpt: text[found.start..found.end]
                .chars()
                .take(EXCERPT_LIMIT)
                .collect(),
        })
        .collect()
}

fn replace_spans(text: &str, spans: &[(usize, usize)], token: &str) -> String {
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in spans {
        match merged.last_mut() {
            Some(last) if *start <= last.1 => last.1 = last.1.max(*end),
            _ => merged.push((*start, *end)),
        }
    }
    let mut out = text.to_string();
    for (start, end) in merged.into_iter().rev() {
        out.replace_range(start..end, token);
    }
    out
}

/// Sanitizes `text` under `mode`: `flag` never alters the text, `strip`
/// replaces every matched span with [`STRIP_TOKEN`], `wrap` neutralises every
/// break-out attempt with [`NEUTRALIZED_TOKEN`] and fences the text in
/// [`WRAPPER_OPEN`] / [`WRAPPER_CLOSE`].
#[must_use]
pub fn sanitize(text: &str, mode: GuardMode) -> Sanitized {
    let found = matches_of(text);
    let flags: Vec<GuardFlag> = found
        .iter()
        .map(|matched| GuardFlag {
            rule: matched.rule,
            offset: char_offset(text, matched.start),
            excerpt: text[matched.start..matched.end]
                .chars()
                .take(EXCERPT_LIMIT)
                .collect(),
        })
        .collect();
    let sanitized = match mode {
        GuardMode::Flag => text.to_string(),
        GuardMode::Strip => {
            let spans: Vec<(usize, usize)> = found
                .iter()
                .map(|matched| (matched.start, matched.end))
                .collect();
            replace_spans(text, &spans, STRIP_TOKEN)
        }
        GuardMode::Wrap => {
            let spans: Vec<(usize, usize)> = found
                .iter()
                .filter(|matched| matched.rule == RULE_FENCE_BREAKOUT)
                .map(|matched| (matched.start, matched.end))
                .collect();
            let neutralised = replace_spans(text, &spans, NEUTRALIZED_TOKEN);
            format!("{WRAPPER_OPEN}\n{neutralised}\n{WRAPPER_CLOSE}")
        }
    };
    Sanitized {
        text: sanitized,
        flags,
    }
}

fn child_path(parent: &str, key: &str) -> String {
    if parent.is_empty() {
        key.to_string()
    } else {
        format!("{parent}.{key}")
    }
}

/// Guards every string field of `value` under `mode`, deterministically: the
/// walk keeps object key order and array index order, and the input is never
/// mutated.
///
/// Keys in [`CONTROLLED_KEYS`] and everything under them are scanned for
/// findings but left byte for byte unchanged under every mode; every other
/// string field is sanitized under `mode`.
#[must_use]
pub fn guard_result(value: &Value, mode: GuardMode) -> Guarded {
    let mut flags = Vec::new();
    let guarded = walk(value, "", mode, true, &mut flags);
    Guarded {
        value: guarded,
        metadata: GuardMetadata {
            mode: mode.as_str(),
            flags,
        },
    }
}

fn walk(
    node: &Value,
    path: &str,
    mode: GuardMode,
    sanitize_field: bool,
    flags: &mut Vec<FieldFlag>,
) -> Value {
    match node {
        Value::String(text) => {
            let sanitized = sanitize(text, mode);
            let field = if path.is_empty() { "<root>" } else { path };
            for flag in &sanitized.flags {
                flags.push(FieldFlag {
                    field: field.to_string(),
                    rule: flag.rule,
                    excerpt: flag.excerpt.clone(),
                });
            }
            if sanitize_field {
                Value::String(sanitized.text)
            } else {
                Value::String(text.clone())
            }
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(index, item)| {
                    walk(
                        item,
                        &format!("{path}[{index}]"),
                        mode,
                        sanitize_field,
                        flags,
                    )
                })
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                let child_sanitized = sanitize_field && !CONTROLLED_KEYS.contains(&key.as_str());
                let next = walk(item, &child_path(path, key), mode, child_sanitized, flags);
                out.insert(key.clone(), next);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}
