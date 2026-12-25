//! Spreading activation / priming over memory relations (T36, S9), migrated
//! from the audited `memory_activation.py`.
//!
//! What this is: the "priming" surface — a deterministic, pure function that
//! spreads activation from a caller's seed ids across the relations a curation
//! step recorded, so a fact one or two edges away can be queried by how close
//! it is, not just by keyword overlap.
//!
//! **Inert by default.** Nothing in the default retrieval path calls this
//! module. [`spread_activation`] only runs when a caller explicitly invokes it,
//! and the higher-level [`prime_working_context`] is gated by
//! [`ActivationConfig::enabled`], which defaults to `false`: a disabled gate
//! reads nothing and returns an empty priming plan. No function here reads the
//! environment or the system clock; the clock is injected as a
//! [`Timestamp`].
//!
//! **The activation rule.** Every seed starts at exactly `1.0`. Each hop
//! multiplies a frontier node's activation into each neighbour by
//!
//! ```text
//! decay_per_hop * edge_weight * 0.5 ** (age_days / half_life_days)
//! ```
//!
//! where `age_days` comes from the edge's `valid_from` (absent, naive or
//! unparseable -> no time decay, never an error), an age before `now` is
//! clamped to zero days, and the edge weight is the relation's own strength.
//!
//! **Validity.** An edge whose `invalid_at` parses to a timezone-aware instant
//! at or before `now` is excluded and never traversed. A future, unparseable
//! or naive `invalid_at` leaves the edge traversable: a damaged optional field
//! costs an edge's reading, never the call.
//!
//! **Budget.** `weight >= min_weight` to be read at all, `per_fact` neighbours
//! per frontier node (heaviest-first, then kind, then id), and
//! `total_factor * len(seeds)` additions per hop. The total-budget cut assigns
//! in the deterministic order of the candidate ids (ints before strings, then
//! numeric/lexicographic), so the result is a function of the data, never of
//! the edge insertion order. Cycles terminate, self-loops reach nothing, and a
//! non-finite weight costs its edge instead of raising.
//!
//! **Aggregation.** Multiple seeds combine by max: within a hop, a node reached
//! from several frontier nodes keeps the strongest candidate activation, and a
//! seed is always exactly `1.0`. Every returned value is clamped to
//! `[0.0, 1.0]`.
//!
//! **Parity note.** The audited Python module takes ISO-8601 strings for the
//! edge instants because `memory_graph.Relation` carries `valid_from` and
//! `invalid_at` strings; the domain [`rhizoma_domain::Relation`] carries no
//! per-edge instants, so [`ActivationEdge`] carries them explicitly (raw
//! strings, tolerated exactly as the audited module tolerates damaged ones) and
//! [`ActivationEdge::from_relation`] projects the fields the domain relation
//! does carry. The injected clock is the typed [`Timestamp`]; an ISO-8601
//! boundary validator is exported as [`parse_aware_instant`].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use rhizoma_domain::{Relation, Timestamp};
use serde::{Deserialize, Serialize};

use crate::error::{MemoryError, MemoryResult};

/// Default number of spreading hops (stated prior).
pub const DEFAULT_HOPS: usize = 2;

/// Default per-hop decay factor (stated prior).
pub const DEFAULT_DECAY_PER_HOP: f64 = 0.5;

/// Default time-decay half-life in days (stated prior).
pub const DEFAULT_HALF_LIFE_DAYS: f64 = 30.0;

/// Default minimum edge weight read at all (§5.5 budget, stated prior).
pub const DEFAULT_MIN_WEIGHT: f64 = 0.5;

/// Default maximum neighbours read per frontier node (§5.5 budget, stated prior).
pub const DEFAULT_PER_FACT: usize = 3;

/// Default total additions per hop factor (§5.5 budget, stated prior).
pub const DEFAULT_TOTAL_FACTOR: usize = 2;

const MILLIS_PER_DAY: f64 = 86_400_000.0;

/// A relation endpoint id: the two id shapes the audited surface accepts.
///
/// The total order is pinned: integers sort before strings, each type keeps its
/// own natural order, so sorting never compares incompatible shapes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum NodeId {
    /// An integer id.
    Int(i64),
    /// A string id.
    Text(String),
}

impl NodeId {
    fn rank(&self) -> u8 {
        match self {
            Self::Int(_) => 0,
            Self::Text(_) => 1,
        }
    }
}

impl Ord for NodeId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank()
            .cmp(&other.rank())
            .then_with(|| match (self, other) {
                (Self::Int(left), Self::Int(right)) => left.cmp(right),
                (Self::Text(left), Self::Text(right)) => left.cmp(right),
                (Self::Int(_), Self::Text(_)) => Ordering::Less,
                (Self::Text(_), Self::Int(_)) => Ordering::Greater,
            })
    }
}

impl PartialOrd for NodeId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(value) => write!(formatter, "{value}"),
            Self::Text(value) => formatter.write_str(value),
        }
    }
}

impl From<i64> for NodeId {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<&str> for NodeId {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<String> for NodeId {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<rhizoma_domain::MemoryId> for NodeId {
    fn from(value: rhizoma_domain::MemoryId) -> Self {
        Self::Text(value.to_string())
    }
}

/// One weighted, optionally bitemporal edge of the activation walk.
///
/// It mirrors the audited `memory_graph.Relation` columns the activation rule
/// reads: endpoints, a closed kind label, a weight and the two optional
/// validity instants. `valid_from` and `invalid_at` are raw ISO-8601 strings
/// tolerated as damaged optional fields (absent, naive or unparseable costs
/// only that reading, never an error).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationEdge {
    /// Source endpoint.
    pub from: NodeId,
    /// Target endpoint.
    pub to: NodeId,
    /// Closed relation kind label (ordering tie-break).
    pub kind: String,
    /// Edge weight; a non-finite value costs the edge, never the call.
    pub weight: f64,
    /// When the relation started to hold, as an ISO-8601 instant string.
    pub valid_from: Option<String>,
    /// When the relation stopped holding, as an ISO-8601 instant string.
    pub invalid_at: Option<String>,
}

impl ActivationEdge {
    /// Builds an unbounded edge with no time decay instants.
    pub fn new(
        from: impl Into<NodeId>,
        to: impl Into<NodeId>,
        kind: impl Into<String>,
        weight: f64,
    ) -> Self {
        Self {
            from: from.into(),
            to: to.into(),
            kind: kind.into(),
            weight,
            valid_from: None,
            invalid_at: None,
        }
    }

    /// Sets the `valid_from` instant string.
    pub fn with_valid_from(mut self, valid_from: impl Into<String>) -> Self {
        self.valid_from = Some(valid_from.into());
        self
    }

    /// Sets the `invalid_at` instant string.
    pub fn with_invalid_at(mut self, invalid_at: impl Into<String>) -> Self {
        self.invalid_at = Some(invalid_at.into());
        self
    }

    /// Projects a canonical domain [`Relation`] onto the activation edge shape.
    ///
    /// The domain relation carries no per-edge validity instants, so the
    /// projection is an unbounded edge (factor `1.0`, always traversable).
    pub fn from_relation(relation: &Relation) -> Self {
        Self {
            from: NodeId::Text(relation.from.to_string()),
            to: NodeId::Text(relation.to.to_string()),
            kind: relation.kind.as_str().to_string(),
            weight: relation.weight,
            valid_from: None,
            invalid_at: None,
        }
    }
}

/// The activation curve knobs: stated priors, validated loudly before any walk.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActivationParams {
    /// Number of spreading hops (positive integer).
    pub hops: usize,
    /// Per-hop decay multiplier, within `[0.0, 1.0]`.
    pub decay_per_hop: f64,
    /// Time-decay half-life in days (positive finite).
    pub half_life_days: f64,
    /// Minimum edge weight read, within `[0.0, 1.0]`.
    pub min_weight: f64,
    /// Maximum neighbours read per frontier node (positive integer).
    pub per_fact: usize,
    /// Total additions per hop factor (positive integer).
    pub total_factor: usize,
}

impl Default for ActivationParams {
    fn default() -> Self {
        Self {
            hops: DEFAULT_HOPS,
            decay_per_hop: DEFAULT_DECAY_PER_HOP,
            half_life_days: DEFAULT_HALF_LIFE_DAYS,
            min_weight: DEFAULT_MIN_WEIGHT,
            per_fact: DEFAULT_PER_FACT,
            total_factor: DEFAULT_TOTAL_FACTOR,
        }
    }
}

impl ActivationParams {
    /// Rejects every out-of-contract scalar with the exact pinned message.
    pub fn validate(&self) -> MemoryResult<()> {
        if self.hops < 1 {
            return Err(invalid(format!(
                "spread_activation hops must be a positive integer, got {}",
                self.hops
            )));
        }
        if !self.decay_per_hop.is_finite()
            || !(0.0..=1.0).contains(&self.decay_per_hop)
        {
            return Err(invalid(format!(
                "spread_activation decay_per_hop must be a finite number within [0.0, 1.0], got {:?}",
                self.decay_per_hop
            )));
        }
        if !self.half_life_days.is_finite() || self.half_life_days <= 0.0 {
            return Err(invalid(format!(
                "spread_activation half_life_days must be a positive finite number, got {:?}",
                self.half_life_days
            )));
        }
        if !self.min_weight.is_finite() || !(0.0..=1.0).contains(&self.min_weight) {
            return Err(invalid(format!(
                "spread_activation min_weight must be a finite number within [0.0, 1.0], got {:?}",
                self.min_weight
            )));
        }
        if self.per_fact < 1 {
            return Err(invalid(format!(
                "spread_activation per_fact must be a positive integer, got {}",
                self.per_fact
            )));
        }
        if self.total_factor < 1 {
            return Err(invalid(format!(
                "spread_activation total_factor must be a positive integer, got {}",
                self.total_factor
            )));
        }
        Ok(())
    }
}

/// Explicit opt-in gate of the priming surface.
///
/// Defaults are inert (`enabled: false`, zero threshold): a disabled gate reads
/// nothing. Enabling it is the caller's explicit curation decision, and the
/// bounded top-`limit` activation plan is cut by `min_activation`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationConfig {
    /// Whether priming runs at all; off by default.
    pub enabled: bool,
    /// Activation curve and budget knobs.
    pub params: ActivationParams,
    /// Minimum activation a node must reach to be primed, within `[0.0, 1.0]`.
    pub min_activation: f64,
    /// Maximum number of primed ids, when bounded.
    pub limit: Option<usize>,
}

impl Default for ActivationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            params: ActivationParams::default(),
            min_activation: 0.0,
            limit: None,
        }
    }
}

impl ActivationConfig {
    /// An explicitly enabled configuration with the default knobs.
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Whether the opt-in gate is open.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Rejects out-of-contract priming parameters.
    pub fn validate(&self) -> MemoryResult<()> {
        self.params.validate()?;
        if !self.min_activation.is_finite() || !(0.0..=1.0).contains(&self.min_activation) {
            return Err(invalid(format!(
                "prime_working_context min_activation must be a finite number within [0.0, 1.0], got {:?}",
                self.min_activation
            )));
        }
        if self.limit == Some(0) {
            return Err(invalid(
                "prime_working_context limit must be a positive integer or None, got 0",
            ));
        }
        Ok(())
    }
}

/// One sorted adjacency entry of the valid, budget-eligible edges.
#[derive(Debug, Clone)]
struct Neighbour {
    other: NodeId,
    weight: f64,
    kind: String,
    time_factor: f64,
}

/// The deterministic activation map of a spreading-activation pass.
///
/// Seeds start at exactly `1.0`; each hop multiplies a frontier node's
/// activation into each neighbour by `decay_per_hop * weight * time_factor`.
/// Edges invalidated at or before `now` are excluded and never traversed; the
/// §5.5 budget constants gate every hop exactly (`per_fact` per frontier node,
/// `total_factor * len(seeds)` additions per hop, `weight >= min_weight`).
/// Cycles terminate, the input is never mutated, damaged optional fields never
/// raise, and multiple seeds combine by max aggregation. Every value is clamped
/// to `[0.0, 1.0]`. This is opt-in priming: no default retrieval path calls it.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] with the pinned message when a scalar
/// of `params` is out of contract.
pub fn spread_activation(
    edges: &[ActivationEdge],
    seeds: &[NodeId],
    params: &ActivationParams,
    now: Timestamp,
) -> MemoryResult<BTreeMap<NodeId, f64>> {
    params.validate()?;

    // Seeds keep the caller's rank order; duplicates are collapsed on first
    // occurrence (the audited `dict.fromkeys` rule).
    let mut direct: Vec<NodeId> = Vec::with_capacity(seeds.len());
    for seed in seeds {
        if !direct.contains(seed) {
            direct.push(seed.clone());
        }
    }
    if direct.is_empty() {
        return Ok(BTreeMap::new());
    }

    let adjacency = build_adjacency(edges, params, now);
    let mut activation: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut seen: BTreeSet<NodeId> = BTreeSet::new();
    for seed in &direct {
        activation.insert(seed.clone(), 1.0);
        seen.insert(seed.clone());
    }

    let budget_per_hop = params.total_factor.saturating_mul(direct.len());
    let mut frontier = direct;
    for _ in 0..params.hops {
        if frontier.is_empty() {
            break;
        }
        let mut candidates: BTreeMap<NodeId, f64> = BTreeMap::new();
        for node in &frontier {
            let Some(neighbours) = adjacency.get(node) else {
                continue;
            };
            let base = activation.get(node).copied().unwrap_or(0.0);
            let mut taken = 0usize;
            for neighbour in neighbours {
                if taken >= params.per_fact {
                    break;
                }
                if seen.contains(&neighbour.other) {
                    continue;
                }
                let value =
                    base * params.decay_per_hop * neighbour.weight * neighbour.time_factor;
                let entry = candidates.entry(neighbour.other.clone()).or_insert(0.0);
                if value > *entry {
                    *entry = value;
                }
                taken += 1;
            }
        }
        let mut added: Vec<NodeId> = Vec::new();
        // The total-budget cut assigns in the deterministic order of the
        // candidate ids, so the budget is a fact of the data, not of the
        // insertion order.
        for (other, value) in candidates {
            if added.len() >= budget_per_hop {
                break;
            }
            activation.insert(other.clone(), value.clamp(0.0, 1.0));
            seen.insert(other.clone());
            added.push(other);
        }
        if added.is_empty() {
            break;
        }
        frontier = added;
    }
    Ok(activation)
}

/// The deterministic undirected adjacency of the valid, budget-eligible edges,
/// sorted heaviest-first, then kind, then id.
fn build_adjacency(
    edges: &[ActivationEdge],
    params: &ActivationParams,
    now: Timestamp,
) -> BTreeMap<NodeId, Vec<Neighbour>> {
    let mut adjacency: BTreeMap<NodeId, Vec<Neighbour>> = BTreeMap::new();
    for edge in edges {
        if !edge.weight.is_finite() || edge.weight < params.min_weight {
            continue;
        }
        if edge.from == edge.to {
            continue;
        }
        if let Some(invalid_millis) = edge.invalid_at.as_deref().and_then(parse_instant_millis) {
            if invalid_millis <= now.millis() {
                continue;
            }
        }
        let time_factor = match edge.valid_from.as_deref().and_then(parse_instant_millis) {
            Some(valid_millis) => {
                let age_ms = i128::from(now.millis()) - i128::from(valid_millis);
                let age_days = (age_ms as f64 / MILLIS_PER_DAY).max(0.0);
                0.5_f64.powf(age_days / params.half_life_days)
            }
            None => 1.0,
        };
        for (from, to) in [
            (edge.from.clone(), edge.to.clone()),
            (edge.to.clone(), edge.from.clone()),
        ] {
            adjacency.entry(from).or_default().push(Neighbour {
                other: to,
                weight: edge.weight,
                kind: edge.kind.clone(),
                time_factor,
            });
        }
    }
    for neighbours in adjacency.values_mut() {
        neighbours.sort_by(|left, right| {
            right
                .weight
                .total_cmp(&left.weight)
                .then_with(|| left.kind.cmp(&right.kind))
                .then_with(|| left.other.cmp(&right.other))
        });
    }
    adjacency
}

/// Primes a working context from `cues`, behind the explicit opt-in gate.
///
/// A disabled [`ActivationConfig`] (the default) reads nothing and returns an
/// empty plan. When enabled, the deterministic [`spread_activation`] map is
/// filtered at `min_activation` (inclusive) and cut at `limit` in the pinned
/// total order of [`top_activated`] (score desc, id asc).
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when the enabled configuration or its
/// activation parameters are out of contract.
pub fn prime_working_context(
    edges: &[ActivationEdge],
    cues: &[NodeId],
    config: &ActivationConfig,
    now: Timestamp,
) -> MemoryResult<Vec<(NodeId, f64)>> {
    if !config.enabled {
        return Ok(Vec::new());
    }
    config.validate()?;
    let scores = spread_activation(edges, cues, &config.params, now)?;
    if scores.is_empty() {
        return Ok(Vec::new());
    }
    let filtered: BTreeMap<NodeId, f64> = scores
        .into_iter()
        .filter(|(_, score)| *score >= config.min_activation)
        .collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    let limit = config.limit.unwrap_or(filtered.len());
    top_activated(&filtered, limit)
}

/// An activation map as one documented total order: score desc, id asc.
///
/// Ints sort before strings and each type keeps its own order, so the result
/// is total even over mixed ids. `limit` cuts the order at the top; a limit
/// past the end returns everything.
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] with the pinned message when `limit`
/// is zero or an activation is not finite.
pub fn top_activated(
    scores: &BTreeMap<NodeId, f64>,
    limit: usize,
) -> MemoryResult<Vec<(NodeId, f64)>> {
    if limit < 1 {
        return Err(invalid(format!(
            "top_activated limit must be a positive integer, got {limit}"
        )));
    }
    let mut ordered: Vec<(NodeId, f64)> = Vec::with_capacity(scores.len());
    for (id, value) in scores {
        if !value.is_finite() {
            return Err(invalid(format!(
                "top_activated needs finite numeric activations, got {value:?} for id {id}"
            )));
        }
        ordered.push((id.clone(), *value));
    }
    ordered.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    ordered.truncate(limit);
    Ok(ordered)
}

/// Validates an injected clock string as a timezone-aware ISO-8601 instant.
///
/// A naive instant, a date alone, an unparseable string or an empty string is a
/// loud [`MemoryError::Configuration`] with the pinned message; nothing is
/// coerced. This is the boundary validator behind the typed [`Timestamp`].
///
/// # Errors
///
/// Returns [`MemoryError::Configuration`] when `raw` is not a timezone-aware
/// ISO-8601 instant within the domain timestamp range.
pub fn parse_aware_instant(raw: &str) -> MemoryResult<Timestamp> {
    let message = || {
        invalid(format!(
            "now must be a timezone-aware ISO-8601 instant, got {raw:?}"
        ))
    };
    let millis = parse_instant_millis(raw).ok_or_else(message)?;
    Timestamp::from_millis(millis).map_err(|_| message())
}

/// The optional-edge instant parser: `None` when absent, naive or unparseable.
fn parse_instant_millis(raw: &str) -> Option<i64> {
    if raw.len() < 20 {
        return None;
    }
    let bytes = raw.as_bytes();
    if bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year = digits(raw, 0, 4)?;
    if !(1..=9999).contains(&year) {
        return None;
    }
    let month = digits(raw, 5, 2)?;
    if !(1..=12).contains(&month) {
        return None;
    }
    let day = digits(raw, 8, 2)?;
    if day < 1 || day > i64::from(days_in_month(year, month)) {
        return None;
    }
    let separator = *bytes.get(10)?;
    if separator != b'T' && separator != b't' && separator != b' ' {
        return None;
    }
    if bytes.get(13) != Some(&b':') || bytes.get(16) != Some(&b':') {
        return None;
    }
    let hour = digits(raw, 11, 2)?;
    let minute = digits(raw, 14, 2)?;
    let second = digits(raw, 17, 2)?;
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }

    let mut cursor = 19usize;
    let mut millis = 0i64;
    if bytes.get(cursor) == Some(&b'.') {
        cursor += 1;
        let start = cursor;
        while let Some(byte) = bytes.get(cursor) {
            if byte.is_ascii_digit() {
                cursor += 1;
            } else {
                break;
            }
        }
        if cursor == start {
            return None;
        }
        let fraction = raw.get(start..cursor)?;
        let mut padded: String = fraction.chars().take(3).collect();
        while padded.len() < 3 {
            padded.push('0');
        }
        millis = padded.parse::<i64>().ok()?;
    }

    let tail = raw.get(cursor..)?;
    let offset_seconds = parse_offset(tail)?;
    let days = days_from_civil(year, month, day);
    let seconds = days
        .checked_mul(86_400)?
        .checked_add(hour * 3600 + minute * 60 + second)?
        .checked_sub(offset_seconds)?;
    seconds.checked_mul(1000)?.checked_add(millis)
}

fn digits(raw: &str, start: usize, len: usize) -> Option<i64> {
    let slice = raw.get(start..start + len)?;
    if !slice.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    slice.parse().ok()
}

fn parse_offset(tail: &str) -> Option<i64> {
    if tail == "Z" || tail == "z" {
        return Some(0);
    }
    let negative = match tail.as_bytes().first()? {
        b'+' => false,
        b'-' => true,
        _ => return None,
    };
    let rest = tail.get(1..)?;
    if rest.is_empty() {
        return None;
    }
    let (hours_text, minutes_text) = if let Some((hours, minutes)) = rest.split_once(':') {
        (hours, minutes)
    } else if rest.len() == 4 {
        (rest.get(0..2)?, rest.get(2..4)?)
    } else if rest.len() == 2 {
        (rest, "00")
    } else {
        return None;
    };
    let hours = ascii_digits(hours_text)?;
    let minutes = ascii_digits(minutes_text)?;
    if hours > 23 || minutes > 59 {
        return None;
    }
    let magnitude = hours * 3600 + minutes * 60;
    Some(if negative { -magnitude } else { magnitude })
}

fn ascii_digits(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn days_in_month(year: i64, month: i64) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Howard Hinnant's civil-date-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let adjusted_year = if month <= 2 { year - 1 } else { year };
    let era = if adjusted_year >= 0 {
        adjusted_year
    } else {
        adjusted_year - 399
    } / 400;
    let year_of_era = adjusted_year - era * 400;
    let shifted_month = (month + 9) % 12;
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::Configuration(message.into())
}
