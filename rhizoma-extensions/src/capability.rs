//! The closed capability vocabulary and the deny-by-default grant set (ADR-010).
//!
//! A plugin *requests* capabilities in its manifest; the operator *grants* a set
//! of them; the effective grant is the intersection, and the default for every
//! capability is **denied**. There is no ambient capability and no wildcard: a
//! capability is one of a closed set of variants, each naming the resource it
//! unlocks.

use std::collections::BTreeSet;
use std::fmt;

use rhizoma_domain::Scope;
use serde::{Deserialize, Serialize};

use crate::ids::{ConnectorId, KindId, StrategyId, ToolId};

/// Coarse scope family a `ScopeFilter` may permit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeKind {
    /// Global-scope records.
    Global,
    /// Shared-scope records.
    Shared,
    /// Private-scope records.
    Private,
}

impl ScopeKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Shared => "shared",
            Self::Private => "private",
        }
    }

    fn of(scope: &Scope) -> Self {
        match scope {
            Scope::Global => Self::Global,
            Scope::Shared(_) => Self::Shared,
            Scope::Private(_) => Self::Private,
        }
    }
}

/// Which visibility scopes a memory capability covers.
///
/// This is a genuine filter over `rhizoma_domain::Scope`, never a cursor: the
/// host applies it to every paged read and every scoped write.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopeFilter {
    kinds: BTreeSet<ScopeKind>,
}

impl ScopeFilter {
    /// Permits every scope.
    pub fn all() -> Self {
        Self {
            kinds: BTreeSet::from([ScopeKind::Global, ScopeKind::Shared, ScopeKind::Private]),
        }
    }

    /// Permits only global-scope records.
    pub fn global() -> Self {
        Self {
            kinds: BTreeSet::from([ScopeKind::Global]),
        }
    }

    /// Permits only shared-scope records.
    pub fn shared() -> Self {
        Self {
            kinds: BTreeSet::from([ScopeKind::Shared]),
        }
    }

    /// Permits only private-scope records.
    pub fn private() -> Self {
        Self {
            kinds: BTreeSet::from([ScopeKind::Private]),
        }
    }

    /// Builds a filter from a set of scope families (empty refuses everything).
    pub fn from_kinds(kinds: impl IntoIterator<Item = ScopeKind>) -> Self {
        Self {
            kinds: kinds.into_iter().collect(),
        }
    }

    /// The union of two filters.
    pub fn union(&self, other: &Self) -> Self {
        Self {
            kinds: self.kinds.union(&other.kinds).copied().collect(),
        }
    }

    /// Whether this filter covers every scope family.
    pub fn is_all(&self) -> bool {
        self.kinds.len() == 3
    }

    /// Whether this filter covers nothing (refuses every scope).
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// Whether a record in `scope` is inside this filter.
    pub fn permits(&self, scope: &Scope) -> bool {
        self.kinds.contains(&ScopeKind::of(scope))
    }

    /// Closed canonical name, used in manifests and audit messages.
    pub fn canonical_name(&self) -> String {
        if self.is_all() {
            return "all".to_string();
        }
        if self.is_empty() {
            return "none".to_string();
        }
        self.kinds
            .iter()
            .map(|kind| kind.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }

    /// Parses `all`, `global`, `shared`, `private` or a `+`-joined list.
    pub fn parse(raw: &str) -> Option<Self> {
        let mut kinds = BTreeSet::new();
        for part in raw.split('+') {
            match part.trim() {
                "all" => {
                    if raw.trim() != "all" {
                        return None;
                    }
                    return Some(Self::all());
                }
                "global" => {
                    kinds.insert(ScopeKind::Global);
                }
                "shared" => {
                    kinds.insert(ScopeKind::Shared);
                }
                "private" => {
                    kinds.insert(ScopeKind::Private);
                }
                _ => return None,
            }
        }
        if kinds.is_empty() {
            return None;
        }
        Some(Self { kinds })
    }
}

impl fmt::Display for ScopeFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.canonical_name())
    }
}

impl Serialize for ScopeFilter {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.canonical_name())
    }
}

impl<'de> Deserialize<'de> for ScopeFilter {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid scope filter `{raw}`")))
    }
}

/// Retrieval strategy an extension may invoke or register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    /// Keyword / BM25 strategy.
    Keyword,
    /// Vector similarity strategy.
    Semantic,
    /// Combined strategy.
    Hybrid,
}

impl Strategy {
    /// Closed name of the strategy.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Semantic => "semantic",
            Self::Hybrid => "hybrid",
        }
    }
}

/// The closed set of capabilities a host may grant to an extension (ADR-010).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Paged reads inside a scope filter; never an open cursor.
    ReadMemory(ScopeFilter),
    /// Scoped writes attributed in the provenance chain.
    WriteMemory(ScopeFilter),
    /// Invoke a registered retrieval strategy.
    Search(Strategy),
    /// Contribute a retrieval strategy.
    RegisterStrategy(StrategyId),
    /// Contribute a memory kind.
    RegisterMemoryKind(KindId),
    /// Provide a tool for agents.
    ProvideTool(ToolId),
    /// Provide a connector.
    ProvideConnector(ConnectorId),
}

impl Capability {
    /// Closed name of the capability family, used in audit messages.
    pub fn name(&self) -> String {
        match self {
            Self::ReadMemory(filter) => format!("read_memory({filter})"),
            Self::WriteMemory(filter) => format!("write_memory({filter})"),
            Self::Search(strategy) => format!("search({})", strategy.as_str()),
            Self::RegisterStrategy(id) => format!("register_strategy({id})"),
            Self::RegisterMemoryKind(id) => format!("register_memory_kind({id})"),
            Self::ProvideTool(id) => format!("provide_tool({id})"),
            Self::ProvideConnector(id) => format!("provide_connector({id})"),
        }
    }
}

/// Whether a granted scope filter covers a requested one.
fn filter_covers(granted: &ScopeFilter, requested: &ScopeFilter) -> bool {
    requested.kinds.is_subset(&granted.kinds)
}

/// A set of granted capabilities. Deny-by-default: the empty set grants nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CapabilitySet {
    granted: BTreeSet<Capability>,
}

impl CapabilitySet {
    /// The deny-by-default empty grant set.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Builds a grant set from an iterator of capabilities.
    pub fn from_iter_capabilities(capabilities: impl IntoIterator<Item = Capability>) -> Self {
        Self {
            granted: capabilities.into_iter().collect(),
        }
    }

    /// Adds a capability; returns whether it was newly granted.
    pub fn grant(&mut self, capability: Capability) -> bool {
        self.granted.insert(capability)
    }

    /// Whether exactly this capability is granted.
    pub fn contains(&self, capability: &Capability) -> bool {
        self.granted.contains(capability)
    }

    /// Number of granted capabilities.
    pub fn len(&self) -> usize {
        self.granted.len()
    }

    /// Whether nothing is granted.
    pub fn is_empty(&self) -> bool {
        self.granted.is_empty()
    }

    /// Iterates the granted capabilities in deterministic order.
    pub fn iter(&self) -> impl Iterator<Item = &Capability> {
        self.granted.iter()
    }

    /// The effective grant: the capabilities of `self` (the manifest request)
    /// that the operator's grant covers.
    ///
    /// The intersection never widens the request and never narrows what the
    /// operator denied: a requested capability survives only when the operator
    /// granted a capability that covers it. A `ReadMemory(all)` grant covers a
    /// requested `ReadMemory(global)`, while a `ReadMemory(global)` grant never
    /// covers a requested `ReadMemory(all)`.
    pub fn intersect(&self, operator_grant: &Self) -> Self {
        Self {
            granted: self
                .granted
                .iter()
                .filter(|capability| operator_grant.covers(capability))
                .cloned()
                .collect(),
        }
    }

    /// Whether this grant set covers a single requested capability.
    pub fn covers(&self, requested: &Capability) -> bool {
        self.granted
            .iter()
            .any(|granted| match (granted, requested) {
                (Capability::ReadMemory(grant), Capability::ReadMemory(request)) => {
                    filter_covers(grant, request)
                }
                (Capability::WriteMemory(grant), Capability::WriteMemory(request)) => {
                    filter_covers(grant, request)
                }
                (granted, requested) => granted == requested,
            })
    }

    /// The union of two grant sets.
    pub fn union(&self, other: &Self) -> Self {
        Self {
            granted: self.granted.union(&other.granted).cloned().collect(),
        }
    }

    /// The merged scope filter of every granted `ReadMemory` capability, if any.
    pub fn read_filter(&self) -> Option<ScopeFilter> {
        let mut merged: Option<ScopeFilter> = None;
        for capability in &self.granted {
            if let Capability::ReadMemory(filter) = capability {
                merged = Some(match merged {
                    Some(existing) => existing.union(filter),
                    None => filter.clone(),
                });
            }
        }
        merged
    }

    /// The merged scope filter of every granted `WriteMemory` capability, if any.
    pub fn write_filter(&self) -> Option<ScopeFilter> {
        let mut merged: Option<ScopeFilter> = None;
        for capability in &self.granted {
            if let Capability::WriteMemory(filter) = capability {
                merged = Some(match merged {
                    Some(existing) => existing.union(filter),
                    None => filter.clone(),
                });
            }
        }
        merged
    }

    /// Whether a read of a record in `scope` is authorized.
    pub fn permits_read(&self, scope: &Scope) -> bool {
        self.read_filter()
            .is_some_and(|filter| filter.permits(scope))
    }

    /// Whether a write of a record in `scope` is authorized.
    pub fn permits_write(&self, scope: &Scope) -> bool {
        self.write_filter()
            .is_some_and(|filter| filter.permits(scope))
    }

    /// Whether this strategy may be invoked.
    pub fn allows_search(&self, strategy: Strategy) -> bool {
        self.granted.contains(&Capability::Search(strategy))
    }

    /// Whether this strategy id may be registered.
    pub fn allows_register_strategy(&self, id: &StrategyId) -> bool {
        self.granted
            .contains(&Capability::RegisterStrategy(id.clone()))
    }

    /// Whether this memory kind id may be registered.
    pub fn allows_register_kind(&self, id: &KindId) -> bool {
        self.granted
            .contains(&Capability::RegisterMemoryKind(id.clone()))
    }

    /// Whether this tool id may be provided.
    pub fn allows_provide_tool(&self, id: &ToolId) -> bool {
        self.granted.contains(&Capability::ProvideTool(id.clone()))
    }
}
