//! Typed ontology: subtype closure, cache invalidation on mutation, cycle
//! refusal, deterministic topological order.

mod common;

use rhizoma_graph::{GraphError, Ontology};

#[test]
fn subtype_closure_is_reflexive_transitive_and_multiple_inheritance_aware() {
    let mut ontology = Ontology::new();
    ontology
        .register_type("agent", &[])
        .expect("register agent");
    ontology
        .register_type("person", &["agent"])
        .expect("register person");
    ontology
        .register_type("organisation", &["agent"])
        .expect("register organisation");
    ontology
        .register_type("employee", &["person", "organisation"])
        .expect("register employee");

    // Reflexive.
    for name in ["agent", "person", "organisation", "employee"] {
        assert!(ontology.is_subtype(name, name).expect("known type"));
    }
    // Transitive through both parent chains.
    assert!(ontology.is_subtype("employee", "person").expect("known"));
    assert!(
        ontology
            .is_subtype("employee", "organisation")
            .expect("known")
    );
    assert!(ontology.is_subtype("employee", "agent").expect("known"));
    assert!(ontology.is_subtype("person", "agent").expect("known"));
    // Siblings and reverse direction are not subtypes.
    assert!(
        !ontology
            .is_subtype("person", "organisation")
            .expect("known")
    );
    assert!(!ontology.is_subtype("agent", "person").expect("known"));
    // Ancestors exclude the type itself, sorted.
    assert_eq!(
        ontology.ancestors("employee").expect("known type"),
        vec![
            "agent".to_string(),
            "organisation".to_string(),
            "person".to_string()
        ]
    );
    assert!(ontology.ancestors("agent").expect("known type").is_empty());
}

#[test]
fn names_are_normalized_trimmed_and_casefolded() {
    let mut ontology = Ontology::new();
    let registered = ontology.register_type("  Agent ", &[]).expect("register");
    assert_eq!(registered.name, "agent");
    ontology
        .register_type("Person", &["AGENT"])
        .expect("register");
    assert!(ontology.is_subtype("person", "agent").expect("known"));
    assert!(ontology.is_subtype(" PERSON ", " Agent ").expect("known"));
    assert!(ontology.contains("PERSON").expect("valid name"));
    assert!(!ontology.contains("ghost").expect("valid name"));
}

#[test]
fn ancestor_closure_cache_is_invalidated_on_schema_mutation() {
    let mut ontology = Ontology::new();
    ontology.register_type("root", &[]).expect("register root");
    ontology.register_type("leaf", &[]).expect("register leaf");
    // Prime the closure cache with a negative answer.
    assert!(!ontology.is_subtype("leaf", "root").expect("known"));

    // Redefining the type updates its parents and clears the cache.
    ontology
        .register_type("leaf", &["root"])
        .expect("redefine leaf");
    assert!(ontology.is_subtype("leaf", "root").expect("known"));
    assert_eq!(
        ontology.ancestors("leaf").expect("known"),
        vec!["root".to_string()]
    );
}

#[test]
fn topological_order_cache_is_invalidated_on_schema_mutation() {
    let mut ontology = Ontology::new();
    ontology.register_type("root", &[]).expect("register root");
    assert_eq!(ontology.types_in_order(), vec!["root".to_string()]);

    ontology
        .register_type("middle", &["root"])
        .expect("register middle");
    ontology
        .register_type("leaf", &["middle"])
        .expect("register leaf");
    assert_eq!(
        ontology.types_in_order(),
        vec!["root".to_string(), "middle".to_string(), "leaf".to_string()]
    );
    // Cached calls return the identical deterministic order.
    assert_eq!(ontology.types_in_order(), ontology.types_in_order());
}

#[test]
fn topological_order_breaks_ties_lexicographically() {
    let mut ontology = Ontology::new();
    ontology.register_type("zeta", &[]).expect("register zeta");
    ontology
        .register_type("alpha", &[])
        .expect("register alpha");
    ontology.register_type("beta", &[]).expect("register beta");
    ontology
        .register_type("child", &["zeta", "alpha"])
        .expect("register child");
    assert_eq!(
        ontology.types_in_order(),
        vec![
            "alpha".to_string(),
            "beta".to_string(),
            "zeta".to_string(),
            "child".to_string()
        ]
    );
}

#[test]
fn self_parent_and_cycle_registration_are_refused_without_mutation() {
    let mut ontology = Ontology::new();
    let error = ontology
        .register_type("a", &["a"])
        .expect_err("self parent must be refused");
    assert_eq!(
        error.to_string(),
        "ontology type registration: type \"a\" cannot be its own parent"
    );
    assert_eq!(ontology.type_count(), 0);

    ontology.register_type("a", &[]).expect("register a");
    ontology.register_type("b", &["a"]).expect("register b");
    ontology.register_type("c", &["b"]).expect("register c");
    let order_before = ontology.types_in_order();

    let error = ontology
        .register_type("a", &["c"])
        .expect_err("cycle must be refused");
    assert!(matches!(error, GraphError::Cycle { .. }), "got {error}");
    assert_eq!(
        error.to_string(),
        "ontology type registration: registering type \"a\" would create a cycle; refusing"
    );
    // Schema unchanged: refusal happens before any mutation.
    assert!(!ontology.is_subtype("a", "c").expect("known types"));
    assert_eq!(ontology.types_in_order(), order_before);
}

#[test]
fn identical_redefinition_is_a_noop_and_conflicting_update_is_checked() {
    let mut ontology = Ontology::new();
    ontology.register_type("root", &[]).expect("register root");
    let first = ontology
        .register_type("leaf", &["root"])
        .expect("register leaf");
    let again = ontology
        .register_type("leaf", &["root"])
        .expect("identical redefinition");
    assert_eq!(first, again);
    assert_eq!(ontology.type_count(), 2);

    let error = ontology
        .register_type("leaf", &["ghost"])
        .expect_err("unknown parent must be refused");
    assert_eq!(
        error.to_string(),
        "ontology type registration: unknown parent type \"ghost\""
    );
    // The refused redefinition left the schema untouched.
    assert!(ontology.is_subtype("leaf", "root").expect("known types"));
}

#[test]
fn unknown_parent_and_unknown_type_are_refused_loudly() {
    let mut ontology = Ontology::new();
    let error = ontology
        .register_type("person", &["ghost"])
        .expect_err("unknown parent must be refused");
    assert!(
        matches!(error, GraphError::UnknownParent { .. }),
        "got {error}"
    );
    assert_eq!(ontology.type_count(), 0);

    ontology
        .register_type("agent", &[])
        .expect("register agent");
    let error = ontology
        .is_subtype("ghost", "agent")
        .expect_err("unknown child must be refused");
    assert_eq!(
        error.to_string(),
        "ontology schema is_subtype: unknown type \"ghost\""
    );
    let error = ontology
        .is_subtype("agent", "ghost")
        .expect_err("unknown parent must be refused");
    assert_eq!(
        error.to_string(),
        "ontology schema is_subtype: unknown type \"ghost\""
    );
    let error = ontology
        .ancestors("ghost")
        .expect_err("unknown type must be refused");
    assert_eq!(
        error.to_string(),
        "ontology schema ancestors: unknown type \"ghost\""
    );
}

#[test]
fn blank_names_are_refused() {
    let mut ontology = Ontology::new();
    let error = ontology
        .register_type("   ", &[])
        .expect_err("blank type name must be refused");
    assert_eq!(
        error.to_string(),
        "ontology type name needs a non-blank string"
    );

    let error = ontology
        .register_type("person", &["  "])
        .expect_err("blank parent must be refused");
    assert_eq!(
        error.to_string(),
        "ontology type registration: parent needs a non-blank string"
    );
    assert_eq!(ontology.type_count(), 0);
}
