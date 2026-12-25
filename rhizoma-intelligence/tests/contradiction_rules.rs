//! Deterministic lexical contradiction rules (audited `contradiction.py`
//! C1–C5) over the closed `ConflictVerdict` vocabulary.

use rhizoma_domain::{ConflictVerdict, RelationKind};
use rhizoma_intelligence::{
    FunctionalSlot, PairVerdict, RuleId, classify_pair, classify_texts, extract_claim_features,
    normalize_tokens,
};

// The verbatim reference pair of MEMORY_INTELLIGENCE.md §5.2.
const MEMORY_A: &str = "El usuario trabaja con Python.";
const MEMORY_B: &str = "El usuario ha migrado su proyecto a TypeScript.";

#[test]
fn the_reference_pair_is_a_temporal_change_not_a_contradiction() {
    let verdict = classify_texts(MEMORY_A, MEMORY_B);
    assert_eq!(verdict.verdict, ConflictVerdict::TemporalChange);
    assert_eq!(verdict.rule_id, RuleId::C2);
    assert_eq!(verdict.weight, 1.0, "a temporal change binds state");
    assert_eq!(verdict.relation, Some(RelationKind::Supersedes));
    assert_eq!(
        verdict.secondary,
        Some(ConflictVerdict::Complementary),
        "the secondary reading names the earlier period, and never votes"
    );
    assert!(verdict.is_binding());
}

#[test]
fn the_reference_pair_reversed_without_a_change_marker_is_unknown() {
    let verdict = classify_texts(MEMORY_B, MEMORY_A);
    assert_eq!(
        verdict.verdict,
        ConflictVerdict::Unknown,
        "the change verb lives in B only; reversed, no lexical evidence is left"
    );
    assert_eq!(verdict.rule_id, RuleId::C5);
    assert_eq!(verdict.weight, 0.0);
    assert_eq!(verdict.relation, None);
    assert_eq!(verdict.secondary, None);
    assert!(!verdict.is_binding());
}

#[test]
fn negation_of_the_same_predicate_is_a_contradiction_in_both_orders() {
    let affirmed = "El usuario usa Redis para la cache.";
    let denied = "El usuario no usa Redis para la cache.";
    for (earlier, later) in [(affirmed, denied), (denied, affirmed)] {
        let verdict = classify_texts(earlier, later);
        assert_eq!(verdict.verdict, ConflictVerdict::Contradiction);
        assert_eq!(verdict.rule_id, RuleId::C1);
        assert_eq!(verdict.relation, Some(RelationKind::Contradicts));
        assert_eq!(verdict.weight, 1.0);
        assert_eq!(verdict.secondary, None);
    }
}

#[test]
fn an_exclusive_predicate_with_a_different_value_is_a_contradiction() {
    let verdict = classify_texts(
        "El usuario solo trabaja con Python.",
        "El usuario trabaja con TypeScript.",
    );
    assert_eq!(
        verdict.verdict,
        ConflictVerdict::Contradiction,
        "exclusivity is a logical conflict, not a transition"
    );
    assert_eq!(verdict.rule_id, RuleId::C1);
    assert_eq!(verdict.relation, Some(RelationKind::Contradicts));
}

#[test]
fn the_same_subject_and_same_asserted_value_is_a_duplicate() {
    let verdict = classify_texts(
        "El usuario trabaja con Python.",
        "El usuario trabaja con Python.",
    );
    assert_eq!(verdict.verdict, ConflictVerdict::Duplicate);
    assert_eq!(verdict.rule_id, RuleId::C4);
    assert_eq!(verdict.weight, 0.0, "a duplicate is a reading, not state");
    assert_eq!(verdict.relation, None);
    assert!(!verdict.is_binding());
}

#[test]
fn a_different_subject_is_complementary() {
    let verdict = classify_texts(
        "El proyecto Alpha usa la ruta /srv/alpha/config.py.",
        "El proyecto Beta usa la ruta /srv/beta/config.py.",
    );
    assert_eq!(verdict.verdict, ConflictVerdict::Complementary);
    assert_eq!(verdict.rule_id, RuleId::C3);
    assert_eq!(verdict.weight, 0.0);
    assert_eq!(verdict.relation, None);
}

#[test]
fn a_different_predicate_slot_is_complementary() {
    let verdict = classify_texts(
        "El usuario trabaja con Python.",
        "El usuario fija el endpoint https://127.0.0.1:8000/v1.",
    );
    assert_eq!(verdict.verdict, ConflictVerdict::Complementary);
    assert_eq!(verdict.rule_id, RuleId::C3);
}

#[test]
fn a_bare_value_difference_without_signals_is_unknown() {
    let verdict = classify_texts(
        "El usuario trabaja con Python.",
        "El usuario programa en TypeScript.",
    );
    assert_eq!(
        verdict.verdict,
        ConflictVerdict::Unknown,
        "without a change marker, exclusivity or temporal windows nothing decides it"
    );
    assert_eq!(verdict.rule_id, RuleId::C5);
}

#[test]
fn a_claim_without_a_predicate_or_a_subject_is_unknown() {
    assert_eq!(
        classify_texts("Python", "TypeScript").verdict,
        ConflictVerdict::Unknown,
        "no verb cue means no predicate, which decides nothing"
    );
    assert_eq!(
        classify_texts("usa Redis", "no usa Redis").verdict,
        ConflictVerdict::Unknown,
        "no subject token before the cue means no predicate key"
    );
    let empty = extract_claim_features("");
    assert_eq!(empty, None);
}

#[test]
fn the_lexical_features_read_subject_slot_and_signals() {
    let features = extract_claim_features(MEMORY_B).expect("B has a predicate cue");
    assert_eq!(features.cue, "migrado");
    assert_eq!(features.subject_key, vec!["usuario".to_string()]);
    assert_eq!(
        features.slot,
        Some(FunctionalSlot::Language),
        "typescript is a closed language value"
    );
    assert_eq!(features.value, vec!["typescript".to_string()]);
    assert_eq!(
        features.obj,
        vec!["proyecto".to_string(), "typescript".to_string()],
        "object phrase drops function words and is bounded"
    );
    assert_eq!(features.change_marker, Some("migrado".to_string()));
    assert!(!features.negated);
    assert!(!features.exclusive);
}

#[test]
fn the_slots_are_read_by_fixed_precedence() {
    let endpoint = extract_claim_features("El servicio corre en https://host:8000/v1/path.")
        .expect("has a cue");
    assert_eq!(endpoint.slot, Some(FunctionalSlot::Endpoint));
    assert_eq!(
        endpoint.value,
        vec!["https://host:8000/v1/path".to_string()],
        "an endpoint is read before a path and its trailing stop is trimmed"
    );

    let path =
        extract_claim_features("El servicio corre en /srv/app/config.py.").expect("has a cue");
    assert_eq!(path.slot, Some(FunctionalSlot::Path));
    assert_eq!(path.value, vec!["/srv/app/config.py".to_string()]);

    let version = extract_claim_features("El usuario fija la version 2.").expect("has a cue");
    assert_eq!(version.slot, Some(FunctionalSlot::Version));
    assert_eq!(version.value, vec!["2".to_string()]);

    let port = extract_claim_features("El servicio expone el puerto 8080.").expect("has a cue");
    assert_eq!(port.slot, Some(FunctionalSlot::Endpoint));
    assert_eq!(port.value, vec!["8080".to_string()]);

    let none = extract_claim_features("El usuario usa Redis para la cache.").expect("has a cue");
    assert_eq!(none.slot, None, "a text with no slot signal has no slot");
    assert_eq!(none.value, Vec::<String>::new());
}

#[test]
fn tokens_are_case_and_accent_folded() {
    assert_eq!(
        normalize_tokens("El usuario ha MIGRADO a TypeScript."),
        vec!["el", "usuario", "ha", "migrado", "a", "typescript"],
        "case folded, punctuation dropped"
    );
    assert_eq!(
        normalize_tokens("El usuário programa en Pythón."),
        vec!["el", "usuario", "programa", "en", "python"],
        "accents folded like the audited normalize_tokens"
    );
    assert_eq!(normalize_tokens(""), Vec::<String>::new());
    assert_eq!(
        extract_claim_features("El usuário programa en Pythón."),
        extract_claim_features("El usuario programa en Python."),
        "two spellings of one fact compare equal"
    );
}

#[test]
fn the_verdict_mapping_is_a_closed_vocabulary() {
    let pairs = [
        (MEMORY_A, MEMORY_B),
        (MEMORY_B, MEMORY_A),
        ("El usuario usa Redis.", "El usuario no usa Redis."),
        (
            "El usuario trabaja con Python.",
            "El usuario trabaja con Python.",
        ),
        (
            "El proyecto Alpha usa la ruta /a/b.py.",
            "El proyecto Beta usa la ruta /c/d.py.",
        ),
        ("Python", "TypeScript"),
    ];
    for (earlier, later) in pairs {
        let verdict: PairVerdict = classify_texts(earlier, later);
        assert!(
            ConflictVerdict::ALL.contains(&verdict.verdict),
            "every verdict is in the closed domain vocabulary"
        );
        let binding = matches!(
            verdict.verdict,
            ConflictVerdict::Contradiction | ConflictVerdict::TemporalChange
        );
        assert_eq!(
            verdict.is_binding(),
            binding,
            "only binding verdicts weigh 1"
        );
        assert_eq!(
            verdict.weight,
            if binding { 1.0 } else { 0.0 },
            "the weight is 1.0 exactly when the verdict binds state"
        );
        let expected_relation = match verdict.verdict {
            ConflictVerdict::Contradiction => Some(RelationKind::Contradicts),
            ConflictVerdict::TemporalChange => Some(RelationKind::Supersedes),
            _ => None,
        };
        assert_eq!(verdict.relation, expected_relation);
        assert_eq!(
            verdict.secondary,
            (verdict.verdict == ConflictVerdict::TemporalChange)
                .then_some(ConflictVerdict::Complementary)
        );
    }
}

#[test]
fn classification_is_pure_and_deterministic() {
    let first = classify_texts(MEMORY_A, MEMORY_B);
    let second = classify_texts(MEMORY_A, MEMORY_B);
    assert_eq!(first, second);

    let a = extract_claim_features(MEMORY_A).expect("has a cue");
    let b = extract_claim_features(MEMORY_B).expect("has a cue");
    assert_eq!(classify_pair(&a, &b), first);
}
