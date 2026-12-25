//! Entity identity canonicalisation (resolve-only, blank refusal).

mod common;

use rhizoma_graph::{CanonicalKeyCache, GraphError, canonical_key};

#[test]
fn canonical_key_normalizes_trim_casefold_and_whitespace() {
    assert_eq!(
        canonical_key("  Ada   Lovelace ").expect("valid key"),
        "ada lovelace"
    );
    assert_eq!(
        canonical_key("ADA\tLOVELACE").expect("valid key"),
        "ada lovelace"
    );
    assert_eq!(
        canonical_key("ada\n lovelace").expect("valid key"),
        "ada lovelace"
    );
    assert_eq!(
        canonical_key("Ada Lovelace").expect("valid key"),
        "ada lovelace"
    );
}

#[test]
fn canonical_key_casefolds_known_multi_character_forms() {
    assert_eq!(canonical_key("Straße").expect("valid key"), "strasse");
    assert_eq!(canonical_key("STRASSE").expect("valid key"), "strasse");
    assert_eq!(canonical_key("ΟΣ").expect("valid key"), "οσ");
    assert_eq!(canonical_key("ος").expect("valid key"), "οσ");
}

#[test]
fn canonical_key_is_deterministic_and_idempotent() {
    let raw = "  Person: Ada  Lovelace ";
    let once = canonical_key(raw).expect("valid key");
    assert_eq!(canonical_key(raw).expect("valid key"), once);
    assert_eq!(canonical_key(&once).expect("valid key"), once);
}

#[test]
fn canonical_key_refuses_blank_input() {
    for raw in ["", "   ", "\t\n\r "] {
        let error = canonical_key(raw).expect_err("blank input must be refused");
        assert!(matches!(error, GraphError::BlankKey), "got {error}");
        assert_eq!(error.to_string(), "canonical_key needs a non-blank string");
    }
}

#[test]
fn canonical_key_cache_is_bounded_lru_and_agrees_with_the_pure_function() {
    let cache = CanonicalKeyCache::new(2);
    assert_eq!(cache.canonical_key(" alpha ").expect("valid key"), "alpha");
    assert_eq!(cache.canonical_key("beta").expect("valid key"), "beta");
    assert_eq!(cache.len(), 2);
    // Touch " alpha " so "beta" becomes the least recently used entry.
    assert_eq!(cache.canonical_key(" alpha ").expect("valid key"), "alpha");
    // Inserting a third entry evicts the least recently used one, staying bounded.
    assert_eq!(cache.canonical_key("gamma").expect("valid key"), "gamma");
    assert_eq!(cache.len(), 2);
    // An evicted entry recomputes to the same pure result.
    assert_eq!(cache.canonical_key("beta").expect("valid key"), "beta");
    assert_eq!(cache.len(), 2);
    for raw in [" alpha ", "beta", "gamma", "Straße"] {
        assert_eq!(
            cache.canonical_key(raw).expect("valid key"),
            canonical_key(raw).expect("valid key")
        );
    }
}

#[test]
fn canonical_key_cache_refuses_blank_without_caching_it() {
    let cache = CanonicalKeyCache::new(4);
    let error = cache
        .canonical_key("   ")
        .expect_err("blank input must be refused through the cache");
    assert!(matches!(error, GraphError::BlankKey), "got {error}");
    assert_eq!(error.to_string(), "canonical_key needs a non-blank string");
    assert_eq!(cache.len(), 0);
}
