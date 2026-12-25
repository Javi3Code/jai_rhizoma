//! Observed-remove OR-Set for record tags (ADR-017).
//!
//! An add is identified by `(tag, actor, counter)`. A remove op carries the
//! exact observed add element ids it tombstones (never a bare counter), so a
//! remote remove replayed in any order removes only what its writer observed.

use std::collections::BTreeSet;

use rhizoma_domain::AgentId;
use serde::{Deserialize, Serialize};

use crate::error::{SyncError, SyncResult};

/// Stable identity of one tag add: the tag plus the add op's actor/counter.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TagElementId {
    /// Tag value added.
    pub tag: String,
    /// Actor that authored the add.
    pub actor: AgentId,
    /// Counter of the add op.
    pub counter: u64,
}

/// Observed-remove OR-Set: live tags are `adds - removed`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagOrSet {
    adds: BTreeSet<TagElementId>,
    removed: BTreeSet<TagElementId>,
}

impl TagOrSet {
    /// Empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an observed add element.
    pub fn add(&mut self, element: TagElementId) {
        self.adds.insert(element);
    }

    /// Records tombstones for the exact add elements a remove op observed.
    pub fn remove(&mut self, observed: &[TagElementId]) {
        for element in observed {
            self.removed.insert(element.clone());
        }
    }

    /// Live elements (`adds - removed`), in deterministic order.
    pub fn live_elements(&self) -> Vec<TagElementId> {
        self.adds
            .difference(&self.removed)
            .cloned()
            .collect::<Vec<_>>()
    }

    /// Live elements currently carrying `tag`.
    pub fn elements_for_tag(&self, tag: &str) -> Vec<TagElementId> {
        self.live_elements()
            .into_iter()
            .filter(|element| element.tag == tag)
            .collect()
    }

    /// Live tag value set.
    pub fn live_tags(&self) -> BTreeSet<String> {
        self.live_elements()
            .into_iter()
            .map(|element| element.tag)
            .collect()
    }

    /// Set-union merge of both halves (commutative, associative, idempotent).
    pub fn merge(&mut self, other: &TagOrSet) {
        self.adds.extend(other.adds.iter().cloned());
        self.removed.extend(other.removed.iter().cloned());
    }
}

/// Validates a tag token: non-blank, bounded and free of control characters.
pub(crate) fn validate_tag(tag: &str) -> SyncResult<()> {
    if tag.trim().is_empty() {
        return Err(SyncError::InvalidTagOp("tag must not be empty".to_string()));
    }
    if tag.len() > 256 {
        return Err(SyncError::InvalidTagOp(
            "tag longer than 256 bytes".to_string(),
        ));
    }
    if tag.chars().any(char::is_control) {
        return Err(SyncError::InvalidTagOp(
            "tag must not contain control characters".to_string(),
        ));
    }
    Ok(())
}
