//! Property tests: canonicalisation idempotence, ontology closure invariants and
//! rebuild-equals-fresh-build (ADR-007).

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{edge_rows, insert_record, open_canonical, relation_json, semantic_body};
use proptest::prelude::*;
use rhizoma_domain::{RelationKind, SourceRef};
use rhizoma_graph::{
    GraphEdge, NodeRef, Ontology, canonical_key, ensure_graph_schema, rebuild_from_records,
    upsert_edge, verify_graph,
};

proptest! {
    #[test]
    fn canonical_key_is_idempotent_and_collapsed_for_every_input(
        chars in prop::collection::vec(any::<char>(), 0..40)
    ) {
        let raw: String = chars.into_iter().collect();
        match canonical_key(&raw) {
            Ok(key) => {
                prop_assert_eq!(canonical_key(&key).expect("canonical key of a canonical key"), key.clone());
                prop_assert_eq!(canonical_key(&raw).expect("deterministic"), key.clone());
                prop_assert!(!key.starts_with(' '));
                prop_assert!(!key.ends_with(' '));
                prop_assert!(!key.contains("  "));
                prop_assert!(!key.is_empty());
            }
            Err(error) => {
                prop_assert_eq!(error.to_string(), "canonical_key needs a non-blank string");
                prop_assert!(raw.split_whitespace().next().is_none());
            }
        }
    }
}

proptest! {
    #[test]
    fn ontology_subtype_closure_is_reflexive_transitive_and_ordered(
        parent_indices in prop::collection::vec(prop::collection::vec(0usize..8, 0..3), 8)
    ) {
        const COUNT: usize = 8;
        let names: Vec<String> = (0..COUNT).map(|index| format!("type-{index}")).collect();
        let mut ontology = Ontology::new();
        let mut declared_parents: Vec<Vec<String>> = Vec::new();

        for (index, raw_parents) in parent_indices.iter().enumerate() {
            // A DAG by construction: a type may only declare earlier types as parents.
            let mut parents: Vec<String> = raw_parents
                .iter()
                .filter(|parent| **parent < index)
                .map(|parent| names[*parent].clone())
                .collect();
            parents.sort();
            parents.dedup();
            let parent_refs: Vec<&str> = parents.iter().map(String::as_str).collect();
            let registered = ontology
                .register_type(&names[index], &parent_refs)
                .expect("acyclic registration");
            prop_assert_eq!(registered.parents, parents.clone());
            declared_parents.push(parents);
        }

        // Reflexive.
        for name in &names {
            prop_assert!(ontology.is_subtype(name, name).expect("known type"));
        }
        // Transitive.
        for a in &names {
            for b in &names {
                for c in &names {
                    if ontology.is_subtype(a, b).expect("known type")
                        && ontology.is_subtype(b, c).expect("known type")
                    {
                        prop_assert!(
                            ontology.is_subtype(a, c).expect("known type"),
                            "transitivity failed for {} <= {} <= {}",
                            a,
                            b,
                            c
                        );
                    }
                }
            }
        }
        // Every declared parent is an ancestor; the topological order puts every
        // parent before its children and is a permutation with stable caching.
        let order = ontology.types_in_order();
        prop_assert_eq!(order.len(), COUNT);
        let positions: BTreeMap<&str, usize> = order
            .iter()
            .enumerate()
            .map(|(position, name)| (name.as_str(), position))
            .collect();
        prop_assert_eq!(positions.len(), COUNT);
        for (index, parents) in declared_parents.iter().enumerate() {
            for parent in parents {
                prop_assert!(
                    positions[parent.as_str()] < positions[names[index].as_str()],
                    "parent {} must precede {}",
                    parent,
                    names[index]
                );
                prop_assert!(
                    ontology
                        .is_subtype(&names[index], parent)
                        .expect("known type")
                );
            }
        }
        prop_assert_eq!(ontology.types_in_order(), order);
    }
}

#[derive(Debug, Clone)]
struct GeneratedRecord {
    id: String,
    entities: Vec<String>,
    relations: Vec<(String, String, RelationKind, f64)>,
}

fn entity_pool() -> impl Strategy<Value = Vec<String>> {
    prop::collection::vec(
        prop::sample::select(vec![
            "Person:Ada".to_string(),
            "Project:Rhizoma".to_string(),
            "Tag:Rust".to_string(),
        ]),
        0..3,
    )
    .prop_map(|entities| {
        let unique: BTreeSet<String> = entities.into_iter().collect();
        unique.into_iter().collect()
    })
}

fn generated_corpus() -> impl Strategy<Value = Vec<GeneratedRecord>> {
    prop::collection::vec(
        (
            entity_pool(),
            prop::collection::vec(
                (
                    0usize..5,
                    0usize..5,
                    prop::sample::select(RelationKind::ALL.to_vec()),
                    1u32..=10u32,
                )
                    .prop_map(|(from, to, kind, tenths)| {
                        (from, to, kind, f64::from(tenths) / 10.0)
                    }),
                0..3,
            ),
        ),
        1..5,
    )
    .prop_map(|items| {
        let count = items.len();
        items
            .into_iter()
            .enumerate()
            .map(|(index, (entities, relations))| {
                let mut seen_kinds: BTreeSet<(usize, usize, &'static str)> = BTreeSet::new();
                let relations: Vec<(String, String, RelationKind, f64)> = relations
                    .into_iter()
                    .filter(|(from, to, kind, _)| {
                        *from < count
                            && *to < count
                            && seen_kinds.insert((*from, *to, kind.as_str()))
                    })
                    .map(|(from, to, kind, weight)| {
                        (format!("rec-{from}"), format!("rec-{to}"), kind, weight)
                    })
                    .collect();
                GeneratedRecord {
                    id: format!("rec-{index}"),
                    entities,
                    relations,
                }
            })
            .collect()
    })
}

fn fixture_edge(from: &NodeRef, to: &NodeRef, kind: RelationKind, weight: f64) -> GraphEdge {
    let source = SourceRef::new("rhizoma", None, None).expect("valid source");
    GraphEdge::new(from.clone(), to.clone(), kind, weight, source).expect("valid fixture edge")
}

proptest! {
    #[test]
    fn rebuild_from_records_equals_a_fresh_build(corpus in generated_corpus()) {
        let rebuilt = open_canonical();
        for record in &corpus {
            let entities: Vec<&str> = record.entities.iter().map(String::as_str).collect();
            let relations: Vec<serde_json::Value> = record
                .relations
                .iter()
                .map(|(from, to, kind, weight)| relation_json(from, to, kind.as_str(), *weight))
                .collect();
            insert_record(
                &rebuilt,
                &record.id,
                &entities,
                serde_json::json!(relations),
                "semantic",
                semantic_body(),
            );
        }
        let report = rebuild_from_records(&rebuilt).expect("rebuild");
        prop_assert_eq!(report.records_scanned, corpus.len());

        let fresh = open_canonical();
        ensure_graph_schema(&fresh).expect("ensure schema");
        for record in &corpus {
            let from = NodeRef::record_key(&record.id).expect("valid record key");
            for entity in &record.entities {
                let to = NodeRef::entity(entity).expect("valid entity key");
                upsert_edge(
                    &fresh,
                    &fixture_edge(&from, &to, RelationKind::Mentions, 1.0),
                )
                .expect("insert entity edge");
            }
            for (relation_from, relation_to, kind, weight) in &record.relations {
                let from = NodeRef::record_key(relation_from).expect("valid record key");
                let to = NodeRef::record_key(relation_to).expect("valid record key");
                upsert_edge(&fresh, &fixture_edge(&from, &to, *kind, *weight))
                    .expect("insert relation edge");
            }
        }

        prop_assert_eq!(edge_rows(&rebuilt), edge_rows(&fresh));
        let verify = verify_graph(&rebuilt).expect("verify");
        prop_assert!(verify.ok, "verify problems: {:?}", verify.problems);
        prop_assert_eq!(verify.edge_count, edge_rows(&fresh).len());
    }
}
