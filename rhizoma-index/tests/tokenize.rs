//! Tokenisation determinism, Unicode word boundaries, diacritics and tag handling.

use rhizoma_index::{normalize_tag, tokenize};

#[test]
fn tokenize_is_deterministic_and_preserves_order_with_duplicates() {
    let text = "The quick brown fox the QUICK";
    let first = tokenize(text);
    let second = tokenize(text);
    assert_eq!(
        first, second,
        "the same input must always tokenize identically"
    );
    assert_eq!(first, vec!["the", "quick", "brown", "fox", "the", "quick"]);
}

#[test]
fn tokenize_is_unicode_aware_and_lowercases() {
    assert_eq!(
        tokenize("Rust, AGI — and café/naïve!"),
        vec!["rust", "agi", "and", "cafe", "naive"]
    );
    // Unicode word characters and `_` stay inside one token, like Python `\w+`.
    assert_eq!(tokenize("向量_测试"), vec!["向量_测试"]);
}

#[test]
fn tokenize_folds_diacritics_and_drops_combining_marks() {
    assert_eq!(
        tokenize("Café Ñoño über résumé"),
        vec!["cafe", "nono", "uber", "resume"]
    );
    // NFD-decomposed "cafe" plus a combining acute accent folds to the same token.
    assert_eq!(tokenize("cafe\u{301}"), vec!["cafe"]);
    // Diacritic folding applies inside an underscore identifier too.
    assert_eq!(
        tokenize("configuración_config"),
        vec!["configuracion_config"]
    );
}

#[test]
fn tokenize_handles_tags_as_plain_words() {
    assert_eq!(
        tokenize("#Rust #rust-lang tag:Memory"),
        vec!["rust", "rust", "lang", "tag", "memory"]
    );
    // Tag markers are still dropped and the underscore remains a word character.
    assert_eq!(
        tokenize("#rust_lang tag:nan_api_key"),
        vec!["rust_lang", "tag", "nan_api_key"]
    );
}

#[test]
fn tokenize_splits_punctuation_keeps_digits_and_underscore_words() {
    // `_` is a word character (Python `dedup._WORD = r"\w+"` keeps it inside
    // the token); only non-alphanumeric, non-underscore characters separate.
    assert_eq!(tokenize("foo_bar 42 v2"), vec!["foo_bar", "42", "v2"]);
    assert_eq!(
        tokenize("NAN_API_KEY snake_case SCREAMING_SNAKE"),
        vec!["nan_api_key", "snake_case", "screaming_snake"]
    );
    assert!(tokenize("").is_empty());
    assert!(tokenize("!!! ... ---").is_empty());
}

#[test]
fn normalize_tag_produces_canonical_facet_keys() {
    assert_eq!(
        normalize_tag("  #Rust Lang "),
        Some("rust-lang".to_string())
    );
    assert_eq!(normalize_tag("#café"), Some("cafe".to_string()));
    assert_eq!(normalize_tag("Rust"), Some("rust".to_string()));
    assert_eq!(normalize_tag("rust"), Some("rust".to_string()));
    assert_eq!(normalize_tag("   "), None);
    assert_eq!(normalize_tag("#"), None);
    assert_eq!(normalize_tag("!!!"), None);
}
