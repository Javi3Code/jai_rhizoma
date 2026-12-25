//! Deterministic Unicode-aware tokenisation.
//!
//! [`tokenize`] is the single tokenizer of the lexical layer. It lowercases,
//! folds Latin diacritics to their base letters and keeps maximal runs of
//! Unicode alphanumeric characters plus `_` — the word shape of the audited
//! Python reference, where `dedup._WORD = re.compile(r"\w+", re.UNICODE)` and
//! `keyword_index.TOKEN_RE = re.compile(r"[a-z0-9_]+")` both treat `_` as a
//! word character. The exact inverted index and the FTS5 derived projection are
//! built from these tokens and decline substrings the same way.
//!
//! * **Deterministic**: the same input always yields the same token vector, in
//!   text order and keeping duplicates (positions and term frequencies depend on
//!   the full stream, not a set).
//! * **Tag handling**: tags are ordinary words once punctuation is stripped, so
//!   `#Rust`, `tag:Rust` and `RUST` all tokenize to `rust`, and `#rust_lang`
//!   keeps its underscore token. [`normalize_tag`] produces the canonical key
//!   used by tag facets.

use std::collections::BTreeSet;

/// Tokenizes `text` into lowercase, diacritic-folded word tokens.
///
/// A word is a maximal run of Unicode alphanumeric characters or `_` (Python's
/// `\w`), folded and lowercased; the token stream preserves text order and
/// duplicates. Punctuation, combining marks, whitespace and tag markers
/// (`#tag`, `tag:value`) are separators that contribute their value as a plain
/// token.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        for lowered in ch.to_lowercase() {
            let folded = fold_diacritic(lowered);
            if is_word_char(folded) {
                current.push(folded);
            } else if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Python's `\w` word class as used by `dedup._WORD = r"\w+"` and
/// `keyword_index.TOKEN_RE = r"[a-z0-9_]+"`: Unicode alphanumeric or `_`.
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// The distinct tokens of `text`, in first-occurrence order.
pub(crate) fn distinct_terms(text: &str) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut terms = Vec::new();
    for token in tokenize(text) {
        if seen.insert(token.clone()) {
            terms.push(token);
        }
    }
    terms
}

/// Canonical facet key for a tag: trims, drops a leading `#`, lowercases, folds
/// diacritics, keeps alphanumerics and single `-` separators, drops other
/// punctuation. Returns `None` when nothing alphanumeric remains.
///
/// `normalize_tag("#Rust Lang")` and `normalize_tag("rust-lang")` both produce
/// `Some("rust-lang")`, so `#memory`, `Memory` and `memory` share one facet.
pub fn normalize_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let trimmed = trimmed.strip_prefix('#').unwrap_or(trimmed).trim();

    let mut out = String::new();
    let mut pending_separator = false;
    for ch in trimmed.chars() {
        let lowered = ch.to_lowercase().next().unwrap_or(ch);
        let folded = fold_diacritic(lowered);
        if folded.is_alphanumeric() {
            if pending_separator && !out.is_empty() {
                out.push('-');
            }
            pending_separator = false;
            out.push(folded);
        } else if folded == '-' || folded == '_' || folded.is_whitespace() {
            pending_separator = true;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Folds a lowercase Latin character carrying a diacritic to its base letter.
///
/// Characters outside the Latin diacritic ranges pass through unchanged (no
/// transliteration: scripts keep their own code points).
fn fold_diacritic(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' | 'đ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'ĥ' | 'ħ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'ĵ' => 'j',
        'ķ' => 'k',
        'ĺ' | 'ļ' | 'ľ' | 'ł' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' | 'ŧ' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ŵ' => 'w',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    }
}
