//! Typed ontology: concept types with a subtype hierarchy.
//!
//! Mirrors the shipped Python schema (`memory_ontology.py`): names are trimmed
//! and casefolded, multiple inheritance is allowed, registration refuses blank
//! names, self-parents, unknown parents and cycles before any mutation, an
//! identical redefinition is a no-op and a conflicting redefinition updates the
//! parents after validation. The ancestor closure and the deterministic
//! topological order are cached and invalidated on every schema mutation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};

use crate::canonical::normalize_name;
use crate::error::{GraphError, GraphResult};

/// One registered concept type: its normalized name and its sorted, unique
/// parent type names (each already validated as known at registration time).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConceptType {
    /// Normalized type name.
    pub name: String,
    /// Sorted parent type names (multiple inheritance supported).
    pub parents: Vec<String>,
}

#[derive(Debug, Default)]
struct OntologyCaches {
    /// Full strict ancestor closure per type key.
    closure: BTreeMap<String, BTreeSet<String>>,
    /// Cached deterministic topological order.
    order: Option<Vec<String>>,
}

/// Typed ontology with subtype closure, cycle refusal and cached queries.
#[derive(Debug, Default)]
pub struct Ontology {
    types: BTreeMap<String, ConceptType>,
    caches: Mutex<OntologyCaches>,
}

impl Ontology {
    /// Creates an empty ontology.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of registered types.
    pub fn type_count(&self) -> usize {
        self.types.len()
    }

    /// Registers (or redefines) a type with optional parents.
    ///
    /// Every refusal happens before any mutation, so a rejected call leaves the
    /// schema exactly as it was.
    pub fn register_type(&mut self, name: &str, parents: &[&str]) -> GraphResult<ConceptType> {
        let key = normalize_name(name, "ontology type name")?;
        let mut normalized: Vec<String> = Vec::with_capacity(parents.len());
        for parent in parents {
            normalized.push(normalize_name(
                parent,
                "ontology type registration: parent",
            )?);
        }
        normalized.sort();
        normalized.dedup();

        if normalized.iter().any(|parent| parent == &key) {
            return Err(GraphError::SelfParent { key });
        }
        if let Some(existing) = self.types.get(&key) {
            if existing.parents == normalized {
                return Ok(existing.clone());
            }
        }
        for parent in &normalized {
            if !self.types.contains_key(parent) {
                return Err(GraphError::UnknownParent {
                    parent: parent.clone(),
                });
            }
        }
        if would_create_cycle(&self.types, &key, &normalized) {
            return Err(GraphError::Cycle { key });
        }

        let stored = ConceptType {
            name: key.clone(),
            parents: normalized,
        };
        self.types.insert(key, stored.clone());
        self.invalidate_caches();
        Ok(stored)
    }

    /// Reflexive and transitive subtype check over the hierarchy.
    ///
    /// Reads the cached ancestor closure of `child` (built once per type per
    /// schema version), so `is_subtype(child, ancestor)` is a set lookup.
    pub fn is_subtype(&self, child: &str, parent: &str) -> GraphResult<bool> {
        let child_key = normalize_name(child, "ontology subtype name")?;
        let parent_key = normalize_name(parent, "ontology subtype name")?;
        for key in [&child_key, &parent_key] {
            if !self.types.contains_key(key) {
                return Err(GraphError::UnknownType {
                    context: "ontology schema is_subtype",
                    key: key.clone(),
                });
            }
        }
        if child_key == parent_key {
            return Ok(true);
        }
        let mut caches = self.caches();
        if let Some(closure) = caches.closure.get(&child_key) {
            return Ok(closure.contains(&parent_key));
        }
        let closure = ancestor_closure(&self.types, &child_key);
        let found = closure.contains(&parent_key);
        caches.closure.insert(child_key, closure);
        Ok(found)
    }

    /// Strict ancestors of `name` (transitive parents), sorted, cached.
    pub fn ancestors(&self, name: &str) -> GraphResult<Vec<String>> {
        let key = normalize_name(name, "ontology schema ancestors")?;
        if !self.types.contains_key(&key) {
            return Err(GraphError::UnknownType {
                context: "ontology schema ancestors",
                key,
            });
        }
        let mut caches = self.caches();
        if let Some(closure) = caches.closure.get(&key) {
            return Ok(closure.iter().cloned().collect());
        }
        let closure = ancestor_closure(&self.types, &key);
        let result: Vec<String> = closure.iter().cloned().collect();
        caches.closure.insert(key, closure);
        Ok(result)
    }

    /// Every type key in a deterministic topological order: parents before
    /// children, lexicographically smallest ready type first. Cached per schema
    /// version.
    pub fn types_in_order(&self) -> Vec<String> {
        let mut caches = self.caches();
        if let Some(order) = &caches.order {
            return order.clone();
        }
        let mut emitted: Vec<String> = Vec::with_capacity(self.types.len());
        let mut emitted_set: BTreeSet<String> = BTreeSet::new();
        let mut remaining: BTreeSet<String> = self.types.keys().cloned().collect();
        loop {
            // `remaining` is ordered, so the first ready entry is the
            // lexicographically smallest ready type.
            let ready = remaining
                .iter()
                .find(|key| {
                    self.types
                        .get(*key)
                        .is_some_and(|concept| {
                            concept
                                .parents
                                .iter()
                                .all(|parent| emitted_set.contains(parent))
                        })
                })
                .cloned();
            let Some(chosen) = ready else {
                break;
            };
            remaining.remove(&chosen);
            emitted_set.insert(chosen.clone());
            emitted.push(chosen);
        }
        caches.order = Some(emitted.clone());
        emitted
    }

    /// True when `name` (normalized) is a registered type.
    pub fn contains(&self, name: &str) -> GraphResult<bool> {
        let key = normalize_name(name, "ontology schema contains")?;
        Ok(self.types.contains_key(&key))
    }

    /// The registered concept type of `name`, when present.
    pub fn get(&self, name: &str) -> GraphResult<Option<ConceptType>> {
        let key = normalize_name(name, "ontology schema get")?;
        Ok(self.types.get(&key).cloned())
    }

    fn caches(&self) -> MutexGuard<'_, OntologyCaches> {
        self.caches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn invalidate_caches(&self) {
        let mut caches = self.caches();
        caches.closure.clear();
        caches.order = None;
    }
}

/// True when giving `key` the given parents would close a cycle `key -> parent
/// -> ... -> key`. The stored graph is acyclic by construction, so walking the
/// ancestors of each proposed parent is enough.
fn would_create_cycle(
    types: &BTreeMap<String, ConceptType>,
    key: &str,
    parents: &[String],
) -> bool {
    for parent in parents {
        let Some(concept) = types.get(parent) else {
            continue;
        };
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        seen.insert(parent.as_str());
        let mut stack: Vec<&str> = concept.parents.iter().map(String::as_str).collect();
        while let Some(current) = stack.pop() {
            if current == key {
                return true;
            }
            if seen.insert(current) {
                if let Some(next) = types.get(current) {
                    stack.extend(next.parents.iter().map(String::as_str));
                }
            }
        }
    }
    false
}

/// Strict ancestor closure of `key` (every transitive parent, excluding `key`).
fn ancestor_closure(types: &BTreeMap<String, ConceptType>, key: &str) -> BTreeSet<String> {
    let mut closure: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<String> = types
        .get(key)
        .map(|concept| concept.parents.clone())
        .unwrap_or_default();
    while let Some(current) = stack.pop() {
        if closure.insert(current.clone()) {
            if let Some(concept) = types.get(&current) {
                stack.extend(concept.parents.iter().cloned());
            }
        }
    }
    closure
}
