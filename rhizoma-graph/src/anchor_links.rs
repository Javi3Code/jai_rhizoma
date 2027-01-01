//! Anchor-link construction mode (M6, absorption-promotion-2027-01): a
//! derived, disposable link structure over the canonical `records` table.
//!
//! Construction extracts lightweight anchors from each record with the
//! workspace's existing normalizers — keyword anchors from
//! [`rhizoma_index::tokenize`] and entity anchors from
//! [`crate::canonical_key`] — and links records through shared anchors. No
//! LLM call, no provider, no network: extraction is a pure deterministic
//! function of the canonical text. This is construction mode only; there is
//! no query-time propagation and no stateful reflection here.
//!
//! The layer mirrors the [`crate::graph`] derived-table pattern on an injected
//! `&rusqlite::Connection` (ADR-003 rule 1, ADR-007): it never depends on
//! `rhizoma-storage`, declares its own versioned tables (`anchor_link_meta`,
//! `anchor_link_postings`, `anchor_link_edges`), rebuilds them from the
//! canonical `records` projection byte-for-byte, and never writes the
//! canonical records. Every derived row is disposable: dropping the tables
//! loses nothing and [`rebuild_anchor_links`] restores them.
//!
//! The mode is opt-in at the composition layer behind the exact-`1` knob
//! `RHIZOMA_ANCHOR_LINKS` (settings `anchorLinks`, [`rhizoma_domain::config`]);
//! these functions stay inert until a caller invokes them, so an absent or off
//! knob leaves every existing behaviour and output byte-identical.
//!
//! Composition status (T9, advisory R3-anchor-knob-unconsumed): the knob
//! resolves through the config chain, but nothing consumes it yet, and that
//! is deliberate, not a pending oversight. There is no minimal composition
//! point under the task constraints: `Store` exposes no accessor for its
//! private writer connection, no crate composes graph anchor links, and a
//! real consumer would need a new dependency or a raw-connection seam. The
//! wiring that must land is a public serialized-writer job seam on `Store` or
//! an owning graph-maintenance path in the composition layer; until then the
//! intended non-effect is explicit and pinned — with the knob resolved on,
//! [`verify_anchor_links`] reports the missing derived schema and the read
//! surfaces refuse on it (`tests/anchor_links.rs`).
//!
//! Frequent-anchor fan-out is bounded by [`ANCHOR_FANOUT_CAP`]: an anchor
//! shared by more than that many records links only through its participant
//! window — the cap smallest record ids in sorted order — so derived link
//! rows, rebuild and link work, and peak memory stay bounded instead of
//! growing quadratically with the fan-out. Postings are never capped: every
//! record keeps its full anchor set. The bound is applied identically in
//! [`link_record`], [`rebuild_anchor_links`] and [`verify_anchor_links`],
//! and fan-outs within the cap are byte-identical to uncapped construction.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::MemoryId;
use rusqlite::{Connection, params};

use crate::canonical::canonical_key;
use crate::error::{GraphError, GraphResult};

/// Version of the derived anchor-link tables. A store declaring any other
/// version is refused loudly (the audited `PRAGMA user_version` convention,
/// mirrored per derived layer).
pub const ANCHOR_LINK_INDEX_VERSION: u32 = 1;

/// Maximum number of records an anchor may fan out to for link derivation.
///
/// When more than this many records post an anchor, only the first this-many
/// record ids in sorted order — the anchor's *participant window* —
/// participate in that anchor's links: pair enumeration, shared counts and
/// candidate discovery all restrict to the window. This bounds derived link
/// rows (at most `CAP * (CAP - 1) / 2` per anchor), rebuild and link work,
/// and peak memory instead of letting them grow quadratically with the
/// fan-out. Postings are never capped: every record keeps its full anchor
/// set, so [`anchors_of`] and the posting verification stay exact.
///
/// The window is a pure deterministic function of the anchor's posting set
/// (the cap smallest record ids, byte order), applied identically in
/// [`link_record`], [`rebuild_anchor_links`] and [`verify_anchor_links`],
/// so incremental construction and rebuild agree and verification stays
/// consistent. Fan-outs within the cap are byte-identical to uncapped
/// construction. Under the bound, incremental/rebuild parity additionally
/// requires sorted record-id construction order (see
/// [`rebuild_anchor_links`]).
pub const ANCHOR_FANOUT_CAP: usize = 64;

const ANCHOR_LINK_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS anchor_link_meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS anchor_link_postings (
    anchor TEXT NOT NULL,
    record_id TEXT NOT NULL,
    PRIMARY KEY (anchor, record_id)
);
CREATE INDEX IF NOT EXISTS idx_anchor_link_postings_record
    ON anchor_link_postings (record_id);
CREATE TABLE IF NOT EXISTS anchor_link_edges (
    record_a TEXT NOT NULL,
    record_b TEXT NOT NULL,
    shared_count INTEGER NOT NULL,
    PRIMARY KEY (record_a, record_b)
);
"#;

/// One derived link between two canonical records: the partner record id and
/// the number of distinct anchors the two share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorLink {
    /// The linked partner record (`records.id` verbatim).
    pub record: String,
    /// Distinct shared anchors between the two records (>= 1).
    pub shared_count: usize,
}

/// Outcome of [`link_record`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorLinkReport {
    /// Distinct anchors derived for the linked record.
    pub anchors: usize,
    /// Derived links touching the record after relinking.
    pub links_added: usize,
    /// Derived links touching the record cleared before relinking.
    pub links_removed: usize,
}

/// Outcome of [`rebuild_anchor_links`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorLinkRebuildReport {
    /// Canonical `records` rows scanned.
    pub records_scanned: usize,
    /// Derived anchor postings written.
    pub anchors_written: usize,
    /// Distinct derived links written.
    pub edges_written: usize,
    /// Derived links present before the rebuild and cleared.
    pub edges_cleared: usize,
}

/// Structured kind of one anchor-link verification problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorLinkProblemKind {
    /// The derived anchor-link tables are missing.
    MissingSchema,
    /// `anchor_link_meta.index_version` is missing, unreadable or not this
    /// build's.
    IndexVersionMismatch,
    /// A stored row could not be decoded (invalid record id, unsorted endpoint
    /// pair, impossible shared count).
    InvalidRow,
    /// A stored row references a record absent from the canonical `records`
    /// table.
    DanglingRecordEndpoint,
    /// A canonical anchor posting is absent from the derived table.
    MissingPosting,
    /// A derived anchor posting is not implied by any canonical record.
    ExtraPosting,
    /// A canonical link is absent from the derived table.
    MissingEdge,
    /// A derived link is not implied by any canonical record.
    ExtraEdge,
    /// A derived link diverges from the canonical one (shared count).
    DivergentEdge,
    /// The canonical `records` table is missing, so reconciliation is
    /// impossible.
    MissingCanonicalTable,
}

impl AnchorLinkProblemKind {
    /// Closed serialized name of the problem kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MissingSchema => "missing_schema",
            Self::IndexVersionMismatch => "index_version_mismatch",
            Self::InvalidRow => "invalid_row",
            Self::DanglingRecordEndpoint => "dangling_record_endpoint",
            Self::MissingPosting => "missing_posting",
            Self::ExtraPosting => "extra_posting",
            Self::MissingEdge => "missing_edge",
            Self::ExtraEdge => "extra_edge",
            Self::DivergentEdge => "divergent_edge",
            Self::MissingCanonicalTable => "missing_canonical_table",
        }
    }
}

/// One structured anchor-link verification problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorLinkProblem {
    /// Closed problem kind.
    pub kind: AnchorLinkProblemKind,
    /// Human- and machine-readable detail (never carries record content).
    pub detail: String,
}

/// Structured verification report of the derived anchor-link layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorLinkVerifyReport {
    /// True only when `problems` is empty.
    pub ok: bool,
    /// Number of stored derived anchor postings.
    pub posting_count: usize,
    /// Number of stored derived links.
    pub edge_count: usize,
    /// Every detected problem, in detection order.
    pub problems: Vec<AnchorLinkProblem>,
}

/// Derives the anchor set of one record: the distinct keyword tokens of
/// `content` (the workspace tokenizer — lowercase, diacritic-folded) plus the
/// canonical entity keys of `entities` (the crate's resolve-only
/// canonicalisation). No second normalizer, no model call: the result is a
/// pure deterministic function of its inputs, sorted and deduplicated.
///
/// # Errors
///
/// Refuses a blank entity surface loudly ([`GraphError::BlankKey`]); empty
/// content and empty entities yield an empty anchor set, not an error.
pub fn extract_anchors(content: &str, entities: &[&str]) -> GraphResult<Vec<String>> {
    let mut anchors: BTreeSet<String> = rhizoma_index::tokenize(content).into_iter().collect();
    for entity in entities {
        anchors.insert(canonical_key(entity)?);
    }
    Ok(anchors.into_iter().collect())
}

fn table_exists(conn: &Connection, name: &str) -> GraphResult<bool> {
    let count: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [name],
        |row| row.get(0),
    )?;
    Ok(count > 0)
}

fn require_anchor_link_schema(conn: &Connection) -> GraphResult<()> {
    for table in [
        "anchor_link_meta",
        "anchor_link_postings",
        "anchor_link_edges",
    ] {
        if !table_exists(conn, table)? {
            return Err(GraphError::MissingSchema);
        }
    }
    Ok(())
}

fn read_anchor_link_version(conn: &Connection) -> GraphResult<Option<String>> {
    match conn.query_row(
        "SELECT value FROM anchor_link_meta WHERE key = 'index_version'",
        [],
        |row| row.get(0),
    ) {
        Ok(value) => Ok(Some(value)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Creates the derived anchor-link tables (idempotent) and records the index
/// version. A store declaring a different `index_version` is refused with
/// [`GraphError::AnchorLinkVersionMismatch`].
pub fn ensure_anchor_link_schema(conn: &Connection) -> GraphResult<()> {
    conn.execute_batch(ANCHOR_LINK_SCHEMA_SQL)?;
    match read_anchor_link_version(conn)? {
        None => {
            conn.execute(
                "INSERT INTO anchor_link_meta (key, value) VALUES ('index_version', ?1)",
                [ANCHOR_LINK_INDEX_VERSION.to_string()],
            )?;
        }
        Some(raw) => {
            let found: u32 = raw.parse().map_err(|_| {
                GraphError::CorruptAnchorLink(format!(
                    "anchor-link index_version is not a number: {raw:?}"
                ))
            })?;
            if found != ANCHOR_LINK_INDEX_VERSION {
                return Err(GraphError::AnchorLinkVersionMismatch {
                    found,
                    expected: ANCHOR_LINK_INDEX_VERSION,
                });
            }
        }
    }
    Ok(())
}

fn validate_record_id(raw: &str) -> GraphResult<String> {
    Ok(MemoryId::new(raw)
        .map_err(|error| GraphError::InvalidKey {
            kind: "record",
            reason: error.to_string(),
        })?
        .as_str()
        .to_string())
}

/// The canonical ordered pair of two record ids: byte-sorted so both
/// construction paths and the verifier agree on one identity.
fn pair_of(left: &str, right: &str) -> (String, String) {
    if left <= right {
        (left.to_string(), right.to_string())
    } else {
        (right.to_string(), left.to_string())
    }
}

/// The participant window of one anchor: the first [`ANCHOR_FANOUT_CAP`]
/// record ids posting the anchor, in sorted order — the deterministic
/// fan-out bound, identical in construction, rebuild and verification.
fn anchor_window(conn: &Connection, anchor: &str) -> GraphResult<Vec<String>> {
    let mut rows = conn.prepare(
        "SELECT record_id FROM anchor_link_postings WHERE anchor = ?1 ORDER BY record_id LIMIT ?2",
    )?;
    let found = rows
        .query_map(params![anchor, ANCHOR_FANOUT_CAP as i64], |row| {
            row.get::<_, String>(0)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(found)
}

/// Clears every derived row touching one record and inserts its fresh anchor
/// postings, then links it with the prior records sharing anchors — read from
/// the current postings, so the touched record's own stale links are the only
/// ones removed. Nothing else is rebuilt or disturbed: this is a partial
/// operation by design, and [`rebuild_anchor_links`] is the reconciler of
/// stale rows of untouched records.
///
/// The caller writes the canonical record first and links it here; a record
/// absent from the canonical table is detected loudly by
/// [`verify_anchor_links`], not silently accepted.
///
/// # Errors
///
/// Refuses an invalid record id, a blank entity surface, a missing derived
/// schema or a corrupt derived row.
pub fn link_record(
    conn: &Connection,
    record_id: &str,
    content: &str,
    entities: &[&str],
) -> GraphResult<AnchorLinkReport> {
    require_anchor_link_schema(conn)?;
    let record_id = validate_record_id(record_id)?;
    let anchors = extract_anchors(content, entities)?;

    let transaction = conn.unchecked_transaction()?;
    let links_removed = transaction.execute(
        "DELETE FROM anchor_link_edges WHERE record_a = ?1 OR record_b = ?1",
        [&record_id],
    )?;
    transaction.execute(
        "DELETE FROM anchor_link_postings WHERE record_id = ?1",
        [&record_id],
    )?;
    for anchor in &anchors {
        transaction.execute(
            "INSERT INTO anchor_link_postings (anchor, record_id) VALUES (?1, ?2)",
            params![anchor, record_id],
        )?;
    }

    // Partners are discovered through the anchor postings of the *other*
    // records, which are untouched: only this record's rows changed. The
    // fan-out bound applies here: an anchor links only through its
    // participant window (the ANCHOR_FANOUT_CAP smallest record ids, sorted),
    // the touched record participates in an anchor only when it is inside
    // that window, and a shared anchor counts only when both records are
    // inside it — the same deterministic rule rebuild and verify derive
    // through.
    let mut windows: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for anchor in &anchors {
        windows.insert(anchor.as_str(), anchor_window(&transaction, anchor)?);
    }
    let in_window = |record: &str, anchor: &str| {
        windows
            .get(anchor)
            .is_some_and(|window| window.iter().any(|id| id == record))
    };

    let mut candidates: BTreeSet<String> = BTreeSet::new();
    for anchor in &anchors {
        if let Some(window) = windows.get(anchor.as_str()) {
            if window.iter().any(|id| id.as_str() == record_id.as_str()) {
                candidates.extend(
                    window
                        .iter()
                        .filter(|id| id.as_str() != record_id.as_str())
                        .cloned(),
                );
            }
        }
    }

    let anchor_set: BTreeSet<String> = anchors.iter().cloned().collect();
    let mut links_added = 0usize;
    for candidate in candidates {
        let mut rows =
            transaction.prepare("SELECT anchor FROM anchor_link_postings WHERE record_id = ?1")?;
        let partner_anchors: BTreeSet<String> = rows
            .query_map([&candidate], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .collect();
        let shared = anchor_set
            .iter()
            .filter(|anchor| partner_anchors.contains(*anchor))
            .filter(|anchor| {
                in_window(&record_id, anchor.as_str()) && in_window(&candidate, anchor.as_str())
            })
            .count();
        if shared == 0 {
            continue;
        }
        let (record_a, record_b) = pair_of(&record_id, &candidate);
        transaction.execute(
            "INSERT INTO anchor_link_edges (record_a, record_b, shared_count) \
             VALUES (?1, ?2, ?3)",
            params![record_a, record_b, shared as i64],
        )?;
        links_added += 1;
    }
    transaction.commit()?;

    Ok(AnchorLinkReport {
        anchors: anchors.len(),
        links_added,
        links_removed,
    })
}

/// Minimal projection of one canonical `records` row that the anchor-link
/// layer derives from.
struct AnchorRecordRow {
    id: String,
    content: String,
    entities: Vec<String>,
}

fn scan_canonical_records(conn: &Connection) -> GraphResult<Vec<AnchorRecordRow>> {
    if !table_exists(conn, "records")? {
        return Err(GraphError::MissingCanonicalTable("records"));
    }
    let mut statement = conn.prepare("SELECT id, content, entities FROM records ORDER BY id")?;
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut decoded: Vec<AnchorRecordRow> = Vec::with_capacity(rows.len());
    for (id, content, entities_raw) in rows {
        let entities: Vec<String> = serde_json::from_str(&entities_raw).map_err(|error| {
            GraphError::CorruptCanonical(format!("record {id:?}: corrupt entities: {error}"))
        })?;
        decoded.push(AnchorRecordRow {
            id,
            content,
            entities,
        });
    }
    Ok(decoded)
}

/// The anchor set every canonical row implies, keyed by record id.
fn expected_anchors(rows: &[AnchorRecordRow]) -> GraphResult<BTreeMap<String, BTreeSet<String>>> {
    let mut expected: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for row in rows {
        let id = validate_record_id(&row.id).map_err(|error| {
            GraphError::CorruptCanonical(format!("invalid record id {:?}: {error}", row.id))
        })?;
        let entities: Vec<&str> = row.entities.iter().map(String::as_str).collect();
        let anchors = extract_anchors(&row.content, &entities)
            .map_err(|error| GraphError::CorruptCanonical(format!("record {id:?}: {error}")))?;
        expected.insert(id, anchors.into_iter().collect());
    }
    Ok(expected)
}

/// The links the anchor postings imply, keyed by the canonical record pair.
/// Each anchor contributes pairs only within its participant window (the
/// [`ANCHOR_FANOUT_CAP`] smallest record ids, sorted), bounding the fan-out
/// of frequent anchors.
fn expected_links(
    anchors: &BTreeMap<String, BTreeSet<String>>,
) -> BTreeMap<(String, String), usize> {
    let mut by_anchor: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (record_id, record_anchors) in anchors {
        for anchor in record_anchors {
            by_anchor.entry(anchor).or_default().insert(record_id);
        }
    }
    let mut shared: BTreeMap<(String, String), usize> = BTreeMap::new();
    for members in by_anchor.values() {
        let members: Vec<&str> = members.iter().copied().collect();
        let window = members.len().min(ANCHOR_FANOUT_CAP);
        for (index, left) in members[..window].iter().enumerate() {
            for right in members[..window].iter().skip(index + 1) {
                let pair = pair_of(left, right);
                *shared.entry(pair).or_insert(0) += 1;
            }
        }
    }
    shared
}

/// Rebuilds the derived anchor-link tables from the canonical `records` table.
///
/// Atomic: clears and rewrites the postings and links inside one transaction,
/// so a failure leaves no partial structure behind. Idempotent: a second
/// rebuild produces byte-identical rows.
///
/// # Parity with incremental construction
///
/// This rebuild is the layer's deterministic reconciler: it derives the whole
/// structure — postings and links under the [`ANCHOR_FANOUT_CAP`] fan-out
/// bound — from the canonical table alone, whatever the prior derived state
/// was, so it always restores agreement with what the canonical records
/// imply.
///
/// [`link_record`], by contrast, is a partial operation: it recomputes only
/// the touched record and deliberately leaves every other derived row —
/// including stale ones — untouched. Parity between the two is therefore a
/// property of the construction contract, not of any single call: when every
/// canonical record is written and then linked with [`link_record`] (each
/// record's last link matching its last canonical write, starting from an
/// empty derived layer), the final incremental state is byte-identical to a
/// rebuild of the same canonical table. Under the fan-out bound the sorted
/// record-id order is additionally required for that parity: the window
/// selects the cap smallest ids, and sorted order makes each record's window
/// membership at link time equal to its final membership. A record whose
/// canonical row changed after its last link, a deleted record, or a
/// construction order that diverges under the bound leaves stale derived rows
/// behind; [`link_record`] does not reconcile those — the divergence stays
/// loud for [`verify_anchor_links`] (extra or missing postings and links,
/// dangling endpoints) until the touched records are re-linked or this
/// rebuild runs.
pub fn rebuild_anchor_links(conn: &Connection) -> GraphResult<AnchorLinkRebuildReport> {
    if !table_exists(conn, "records")? {
        return Err(GraphError::MissingCanonicalTable("records"));
    }
    ensure_anchor_link_schema(conn)?;
    let rows = scan_canonical_records(conn)?;
    let anchors = expected_anchors(&rows)?;
    let links = expected_links(&anchors);

    let transaction = conn.unchecked_transaction()?;
    let edges_cleared =
        transaction.query_row("SELECT count(*) FROM anchor_link_edges", [], |row| {
            row.get::<_, i64>(0)
        })?;
    transaction.execute("DELETE FROM anchor_link_postings", [])?;
    transaction.execute("DELETE FROM anchor_link_edges", [])?;
    let mut anchors_written = 0usize;
    for (record_id, record_anchors) in &anchors {
        for anchor in record_anchors {
            transaction.execute(
                "INSERT INTO anchor_link_postings (anchor, record_id) VALUES (?1, ?2)",
                params![anchor, record_id],
            )?;
            anchors_written += 1;
        }
    }
    for ((record_a, record_b), shared_count) in &links {
        transaction.execute(
            "INSERT INTO anchor_link_edges (record_a, record_b, shared_count) \
             VALUES (?1, ?2, ?3)",
            params![record_a, record_b, *shared_count as i64],
        )?;
    }
    transaction.commit()?;

    Ok(AnchorLinkRebuildReport {
        records_scanned: rows.len(),
        anchors_written,
        edges_written: links.len(),
        edges_cleared: usize::try_from(edges_cleared).unwrap_or(0),
    })
}

/// The anchor postings of one record, in sorted order. An unknown record
/// yields an empty list, not an error.
pub fn anchors_of(conn: &Connection, record_id: &str) -> GraphResult<Vec<String>> {
    require_anchor_link_schema(conn)?;
    let record_id = validate_record_id(record_id)?;
    let mut rows = conn
        .prepare("SELECT anchor FROM anchor_link_postings WHERE record_id = ?1 ORDER BY anchor")?;
    let anchors = rows
        .query_map([&record_id], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(anchors)
}

/// The links of one record — every partner sharing at least one anchor, with
/// the shared count — ordered by partner record id. An unknown record yields
/// an empty list, not an error.
///
/// # Errors
///
/// Refuses a corrupt stored row (invalid id, unsorted endpoint pair or an
/// impossible shared count) loudly; a corrupted derived row is never silently
/// fixed.
pub fn anchor_links_of(conn: &Connection, record_id: &str) -> GraphResult<Vec<AnchorLink>> {
    require_anchor_link_schema(conn)?;
    let record_id = validate_record_id(record_id)?;
    let mut rows = conn.prepare(
        "SELECT record_a, record_b, shared_count FROM anchor_link_edges \
         WHERE record_a = ?1 OR record_b = ?1",
    )?;
    let stored = rows
        .query_map([&record_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut links: Vec<AnchorLink> = Vec::new();
    for (record_a, record_b, shared_count) in stored {
        validate_record_id(&record_a)
            .map_err(|error| GraphError::CorruptAnchorLink(format!("{record_a:?}: {error}")))?;
        validate_record_id(&record_b)
            .map_err(|error| GraphError::CorruptAnchorLink(format!("{record_b:?}: {error}")))?;
        if record_a > record_b {
            return Err(GraphError::CorruptAnchorLink(format!(
                "unsorted endpoint pair {record_a:?} -> {record_b:?}"
            )));
        }
        if shared_count < 1 {
            return Err(GraphError::CorruptAnchorLink(format!(
                "shared count {shared_count} is not a link"
            )));
        }
        let partner = if record_a == record_id {
            record_b.clone()
        } else {
            record_a.clone()
        };
        links.push(AnchorLink {
            record: partner,
            shared_count: usize::try_from(shared_count)
                .map_err(|_| GraphError::CorruptAnchorLink("negative shared count".to_string()))?,
        });
    }
    links.sort_by(|left, right| left.record.cmp(&right.record));
    Ok(links)
}

fn problem(kind: AnchorLinkProblemKind, detail: impl Into<String>) -> AnchorLinkProblem {
    AnchorLinkProblem {
        kind,
        detail: detail.into(),
    }
}

/// Verifies the derived anchor-link layer against the canonical `records`
/// table: schema presence, index version, row validity, dangling record
/// endpoints and full count/content reconciliation of both the postings and
/// the links.
pub fn verify_anchor_links(conn: &Connection) -> GraphResult<AnchorLinkVerifyReport> {
    let mut problems: Vec<AnchorLinkProblem> = Vec::new();
    let mut present = true;
    for table in [
        "anchor_link_meta",
        "anchor_link_postings",
        "anchor_link_edges",
    ] {
        if !table_exists(conn, table)? {
            problems.push(problem(
                AnchorLinkProblemKind::MissingSchema,
                format!("the derived table {table} is missing"),
            ));
            present = false;
        }
    }
    if !present {
        return Ok(AnchorLinkVerifyReport {
            ok: false,
            posting_count: 0,
            edge_count: 0,
            problems,
        });
    }

    match read_anchor_link_version(conn)? {
        Some(raw) => match raw.parse::<u32>() {
            Ok(found) if found == ANCHOR_LINK_INDEX_VERSION => {}
            Ok(found) => problems.push(problem(
                AnchorLinkProblemKind::IndexVersionMismatch,
                format!(
                    "anchor-link index version {found}, expected {ANCHOR_LINK_INDEX_VERSION}"
                ),
            )),
            Err(_) => problems.push(problem(
                AnchorLinkProblemKind::IndexVersionMismatch,
                format!(
                    "anchor-link index version {raw:?} is unreadable, expected {ANCHOR_LINK_INDEX_VERSION}"
                ),
            )),
        },
        None => problems.push(problem(
            AnchorLinkProblemKind::IndexVersionMismatch,
            format!(
                "anchor-link index version is missing, expected {ANCHOR_LINK_INDEX_VERSION}"
            ),
        )),
    }

    // Stored postings: decode strictly, then check the endpoint exists.
    let mut postings: BTreeMap<(String, String), ()> = BTreeMap::new();
    let mut statement = conn
        .prepare("SELECT anchor, record_id FROM anchor_link_postings ORDER BY anchor, record_id")?;
    let posting_rows = statement
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let posting_count = posting_rows.len();
    for (anchor, record_id) in posting_rows {
        if anchor.trim().is_empty() {
            problems.push(problem(
                AnchorLinkProblemKind::InvalidRow,
                format!("posting for record {record_id:?} carries a blank anchor"),
            ));
            continue;
        }
        match validate_record_id(&record_id) {
            Ok(valid) => {
                postings.insert((anchor, valid), ());
            }
            Err(error) => problems.push(problem(
                AnchorLinkProblemKind::InvalidRow,
                format!("posting for record {record_id:?}: {error}"),
            )),
        }
    }

    // Stored links: decode strictly, check the canonical pair shape and the
    // shared count, then check both endpoints exist.
    let mut links: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut statement = conn.prepare(
        "SELECT record_a, record_b, shared_count FROM anchor_link_edges \
         ORDER BY record_a, record_b",
    )?;
    let edge_rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let edge_count = edge_rows.len();
    for (record_a, record_b, shared_count) in edge_rows {
        let detail = format!("{record_a:?} <-> {record_b:?}");
        let valid_a = match validate_record_id(&record_a) {
            Ok(valid) => valid,
            Err(error) => {
                problems.push(problem(
                    AnchorLinkProblemKind::InvalidRow,
                    format!("{detail}: {error}"),
                ));
                continue;
            }
        };
        let valid_b = match validate_record_id(&record_b) {
            Ok(valid) => valid,
            Err(error) => {
                problems.push(problem(
                    AnchorLinkProblemKind::InvalidRow,
                    format!("{detail}: {error}"),
                ));
                continue;
            }
        };
        if valid_a > valid_b {
            problems.push(problem(
                AnchorLinkProblemKind::InvalidRow,
                format!("{detail}: unsorted endpoint pair"),
            ));
            continue;
        }
        let shared_count = match usize::try_from(shared_count) {
            Ok(count) if count >= 1 => count,
            _ => {
                problems.push(problem(
                    AnchorLinkProblemKind::InvalidRow,
                    format!("{detail}: shared count {shared_count} is not a link"),
                ));
                continue;
            }
        };
        links.insert((valid_a, valid_b), shared_count);
    }

    if !table_exists(conn, "records")? {
        problems.push(problem(
            AnchorLinkProblemKind::MissingCanonicalTable,
            "canonical records table is missing",
        ));
        return Ok(AnchorLinkVerifyReport {
            ok: problems.is_empty(),
            posting_count,
            edge_count,
            problems,
        });
    }

    let rows = scan_canonical_records(conn)?;
    let record_ids: BTreeSet<String> = rows.iter().map(|row| row.id.clone()).collect();
    for (anchor, record_id) in postings.keys() {
        if !record_ids.contains(record_id) {
            problems.push(problem(
                AnchorLinkProblemKind::DanglingRecordEndpoint,
                format!("posting {anchor:?} for record {record_id:?} is absent from records"),
            ));
        }
    }
    for (record_a, record_b) in links.keys() {
        for record_id in [record_a, record_b] {
            if !record_ids.contains(record_id) {
                problems.push(problem(
                    AnchorLinkProblemKind::DanglingRecordEndpoint,
                    format!("link endpoint {record_id:?} is absent from records"),
                ));
            }
        }
    }

    match expected_anchors(&rows) {
        Ok(expected) => {
            for (record_id, record_anchors) in &expected {
                for anchor in record_anchors {
                    if !postings.contains_key(&(anchor.clone(), record_id.clone())) {
                        problems.push(problem(
                            AnchorLinkProblemKind::MissingPosting,
                            format!("posting {anchor:?} for record {record_id:?}"),
                        ));
                    }
                }
            }
            for (anchor, record_id) in postings.keys() {
                let implied = expected
                    .get(record_id)
                    .is_some_and(|record_anchors| record_anchors.contains(anchor));
                if !implied {
                    problems.push(problem(
                        AnchorLinkProblemKind::ExtraPosting,
                        format!("posting {anchor:?} for record {record_id:?}"),
                    ));
                }
            }
            let expected_links = expected_links(&expected);
            for (pair, shared_count) in &expected_links {
                match links.get(pair) {
                    None => problems.push(problem(
                        AnchorLinkProblemKind::MissingEdge,
                        format!("link {:?} <-> {:?}", pair.0, pair.1),
                    )),
                    Some(stored) if *stored != *shared_count => problems.push(problem(
                        AnchorLinkProblemKind::DivergentEdge,
                        format!(
                            "link {:?} <-> {:?}: shared count {stored}, expected {shared_count}",
                            pair.0, pair.1
                        ),
                    )),
                    Some(_) => {}
                }
            }
            for (pair, shared_count) in &links {
                if !expected_links.contains_key(pair) {
                    problems.push(problem(
                        AnchorLinkProblemKind::ExtraEdge,
                        format!("link {:?} <-> {:?} (shared {shared_count})", pair.0, pair.1),
                    ));
                }
            }
        }
        Err(error) => problems.push(problem(
            AnchorLinkProblemKind::InvalidRow,
            format!("canonical records unreadable: {error}"),
        )),
    }

    Ok(AnchorLinkVerifyReport {
        ok: problems.is_empty(),
        posting_count,
        edge_count,
        problems,
    })
}
