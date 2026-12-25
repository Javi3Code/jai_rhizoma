//! FTS5 derived tables in the canonical database (ADR-007).
//!
//! This module owns **only** its derived tables — `derived_fts_records` (the
//! FTS5 table), `derived_fts_id_map` (`record_id -> fts rowid`, so writes never
//! scan the UNINDEXED `record_id` column) and `derived_fts_meta` (the index
//! generation stamp). It never
//! touches a canonical table, never depends on `rhizoma-storage`, and receives
//! the `&rusqlite::Connection` at composition time (ADR-003 rule 1). Every row
//! can be deleted and rebuilt from the canonical [`MemoryRecord`] values with a
//! verified identical result (`rebuild_from` / `verify_index`).
//!
//! The indexed text is the record's tokenised projection (content tokens then
//! tag tokens, joined by spaces), so FTS5 `MATCH` sees exactly the vocabulary of
//! [`crate::tokenize`] and declines substrings the same way the in-memory index
//! does. The FTS5 `unicode61` tokenizer is declared with `tokenchars '_'` so
//! underscore identifiers (`nan_api_key`) stay one token, exactly as
//! [`crate::tokenize`] keeps them.

use std::collections::BTreeMap;

use rhizoma_domain::{MemoryId, MemoryRecord};
use rusqlite::{Connection, OptionalExtension, params};

use crate::error::IndexResult;
use crate::inverted::{IndexMismatch, IndexReport, RebuildReport, ScoredHit};
use crate::projection::{Projection, hex_fingerprint, project};
use crate::tokenize::distinct_terms;

/// Name of the FTS5 derived table (clearly derived, never canonical).
pub const FTS_TABLE: &str = "derived_fts_records";
/// Name of the derived index metadata table.
pub const FTS_META_TABLE: &str = "derived_fts_meta";
/// Name of the derived `record_id -> fts rowid` mapping table.
///
/// FTS5 `record_id` is `UNINDEXED`, so addressing rows by `record_id` scans the
/// whole table. This table maps each `record_id` (primary key) to the integer
/// rowid used by [`FTS_TABLE`], keeping every write O(log n) lookup + O(1) edit.
const FTS_ID_MAP_TABLE: &str = "derived_fts_id_map";
/// Generation stamp of the derived FTS5 layout.
///
/// * Version 2 added [`FTS_ID_MAP_TABLE`].
/// * Version 3 declares `tokenchars '_'` so FTS5 keeps underscore identifiers
///   (`nan_api_key`) as one token, like [`crate::tokenize`]. An older layout is
///   migrated once by [`ensure_fts5_schema`]: the derived FTS5 table is
///   recreated under the new tokenizer with every stored projection re-inserted
///   at its original `rowid` (so [`FTS_ID_MAP_TABLE`] and `verify_index` stay
///   valid) and `derived_fts_meta` records `rebuild_required = 'true'` until a
///   full [`rebuild_from`] clears it.
///
/// Derived artifacts are rebuildable by ADR-007: a migrated layout whose stored
/// projections predate the tokenizer change is only guaranteed canonical parity
/// after [`rebuild_from`] runs against the canonical records.
pub const FTS_INDEX_VERSION: u32 = 3;

/// Metadata key holding [`FTS_INDEX_VERSION`] in [`FTS_META_TABLE`].
const INDEX_VERSION_KEY: &str = "index_version";
/// Metadata key flagging that a migrated layout needs a canonical rebuild.
///
/// Set to `'true'` by the v2 -> v3 migration and cleared to `'false'` by
/// [`rebuild_from`].
const REBUILD_REQUIRED_KEY: &str = "rebuild_required";

/// FTS5 tokenizer declaration for [`FTS_TABLE`].
///
/// `unicode61 remove_diacritics 2` matches the Latin diacritic folding of
/// [`crate::tokenize`]; `tokenchars '_'` keeps underscore identifiers such as
/// `nan_api_key` as one token instead of splitting on `_`.
const FTS_TOKENIZE_OPTION: &str = "'unicode61 remove_diacritics 2 tokenchars ''_'''";

const FTS_SAVEPOINT: &str = "rhizoma_index_fts";

/// Creates the derived FTS5 table and its metadata table when absent.
///
/// Idempotent. Only `derived_fts_*` objects are created: the canonical schema
/// stays owned by `rhizoma-storage` (ADR-003 rule 1). A pre-existing layout
/// stamped with an older [`FTS_INDEX_VERSION`] is migrated once to the current
/// tokenizer by [`migrate_layout_to_current_version`].
pub fn ensure_fts5_schema(conn: &Connection) -> IndexResult<()> {
    let had_fts_table = table_exists(conn, FTS_TABLE)?;
    let stored_version = read_stored_version(conn)?;

    conn.execute_batch(&format!(
        "{};
        CREATE TABLE IF NOT EXISTS {FTS_META_TABLE} (
            key TEXT PRIMARY KEY NOT NULL,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS {FTS_ID_MAP_TABLE} (
            record_id TEXT PRIMARY KEY NOT NULL,
            fts_rowid INTEGER NOT NULL UNIQUE
        );
        INSERT OR IGNORE INTO {FTS_META_TABLE} (key, value)
            VALUES ('{INDEX_VERSION_KEY}', '{FTS_INDEX_VERSION}');
        INSERT OR IGNORE INTO {FTS_META_TABLE} (key, value)
            VALUES ('{REBUILD_REQUIRED_KEY}', 'false');",
        create_fts_table_sql()
    ))?;

    let current = stored_version.unwrap_or(0);
    if had_fts_table && current < FTS_INDEX_VERSION {
        return migrate_layout_to_current_version(conn);
    }
    if stored_version.is_some() && stored_version != Some(FTS_INDEX_VERSION) {
        // The derived table was absent and has just been created under the
        // current tokenizer, so only the stale stamp needs replacing.
        conn.execute(
            &format!("INSERT OR REPLACE INTO {FTS_META_TABLE} (key, value) VALUES (?1, ?2)"),
            params![INDEX_VERSION_KEY, FTS_INDEX_VERSION.to_string()],
        )?;
    }
    Ok(())
}

fn create_fts_table_sql() -> String {
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS {FTS_TABLE} USING fts5(
            record_id UNINDEXED,
            content,
            tags,
            updated_at_ms UNINDEXED,
            fingerprint UNINDEXED,
            tokenize = {FTS_TOKENIZE_OPTION}
        )"
    )
}

fn read_stored_version(conn: &Connection) -> IndexResult<Option<u32>> {
    if !table_exists(conn, FTS_META_TABLE)? {
        return Ok(None);
    }
    let stored: Option<String> = conn
        .query_row(
            &format!("SELECT value FROM {FTS_META_TABLE} WHERE key = '{INDEX_VERSION_KEY}'"),
            [],
            |row| row.get(0),
        )
        .optional()?;
    Ok(stored.as_deref().and_then(|value| value.parse::<u32>().ok()))
}

/// Migrates a pre-v3 derived layout to the current tokenizer.
///
/// SQLite FTS5 stores its tokenizer configuration in the virtual table
/// definition and cannot change it in place, so the derived [`FTS_TABLE`] (and
/// its FTS5 shadow tables) is dropped and recreated with
/// [`FTS_TOKENIZE_OPTION`]. Every stored projection is re-inserted with its
/// original `rowid`, which keeps [`FTS_ID_MAP_TABLE`] valid and leaves the
/// `verify_index` fingerprints untouched; a legacy version 1 layout without a
/// mapping table gets it backfilled from the preserved rowids.
///
/// The migration never reads or writes canonical tables (ADR-003 rule 1).
/// Because a pre-v3 layout may hold projections produced by the earlier
/// tokenizer (before `_` became a word character), the migration records
/// `rebuild_required = 'true'` in [`FTS_META_TABLE`]; [`rebuild_from`] restores
/// canonical parity and clears the marker (ADR-007: derived artifacts are
/// rebuildable). The whole migration runs inside one savepoint.
fn migrate_layout_to_current_version(conn: &Connection) -> IndexResult<()> {
    with_savepoint(conn, || {
        let rows = read_derived_rows(conn)?;
        conn.execute_batch(&format!("DROP TABLE {FTS_TABLE}"))?;
        conn.execute_batch(&create_fts_table_sql())?;
        for (rowid, record_id, content, tags, updated_at_ms, fingerprint) in rows {
            conn.execute(
                &format!(
                    "INSERT INTO {FTS_TABLE} (rowid, record_id, content, tags, updated_at_ms, fingerprint)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)"
                ),
                params![rowid, record_id, content, tags, updated_at_ms, fingerprint],
            )?;
        }
        conn.execute_batch(&format!(
            "INSERT OR IGNORE INTO {FTS_ID_MAP_TABLE} (record_id, fts_rowid)
                 SELECT record_id, rowid FROM {FTS_TABLE};
             INSERT OR REPLACE INTO {FTS_META_TABLE} (key, value)
                 VALUES ('{INDEX_VERSION_KEY}', '{FTS_INDEX_VERSION}');
             INSERT OR REPLACE INTO {FTS_META_TABLE} (key, value)
                 VALUES ('{REBUILD_REQUIRED_KEY}', 'true');"
        ))?;
        Ok(())
    })
}

/// One stored derived FTS5 row:
/// `(rowid, record_id, content, tags, updated_at_ms, fingerprint)`.
type DerivedRow = (i64, String, String, String, i64, i64);

fn read_derived_rows(conn: &Connection) -> IndexResult<Vec<DerivedRow>> {
    let mut statement = conn.prepare(&format!(
        "SELECT rowid, record_id, content, tags, updated_at_ms, fingerprint
         FROM {FTS_TABLE} ORDER BY rowid"
    ))?;
    let mapped = statement.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, i64>(4)?,
            row.get::<_, i64>(5)?,
        ))
    })?;
    let mut rows = Vec::new();
    for row in mapped {
        rows.push(row?);
    }
    Ok(rows)
}

/// Indexes (or re-indexes) one canonical record in the derived FTS5 table.
///
/// The write is atomic through a savepoint, so a failure leaves the previous
/// derived row untouched and a stored record is never partially indexed.
pub fn index_record(conn: &Connection, record: &MemoryRecord) -> IndexResult<()> {
    ensure_fts5_schema(conn)?;
    let projection = project(record);
    with_savepoint(conn, || write_projection(conn, record, &projection))
}

/// Removes one record from the derived FTS5 table; `false` when it was absent.
pub fn remove_record(conn: &Connection, id: &MemoryId) -> IndexResult<bool> {
    ensure_fts5_schema(conn)?;
    with_savepoint(conn, || {
        let Some(rowid) = lookup_rowid(conn, id.as_str())? else {
            return Ok(false);
        };
        let affected = conn.execute(
            &format!("DELETE FROM {FTS_TABLE} WHERE rowid = ?1"),
            [rowid],
        )?;
        conn.execute(
            &format!("DELETE FROM {FTS_ID_MAP_TABLE} WHERE record_id = ?1"),
            [id.as_str()],
        )?;
        Ok(affected > 0)
    })
}

/// BM25 search over the derived FTS5 table using `MATCH`.
///
/// The query string is tokenised with [`crate::tokenize`] and rebuilt as a
/// quoted `OR` expression, so user punctuation or FTS5 operators are never
/// executed as SQL syntax and substring-only matches decline. Hits are ordered
/// by the same total order as the in-memory index: FTS5 `bm25` score descending,
/// then `updated_at` descending, then record id ascending. `top_k = Some(0)`
/// returns no hits; a missing derived table is an empty index, not an error.
pub fn search_bm25(
    conn: &Connection,
    query: &str,
    top_k: Option<usize>,
) -> IndexResult<Vec<ScoredHit>> {
    if !table_exists(conn, FTS_TABLE)? {
        return Ok(Vec::new());
    }
    let terms = distinct_terms(query);
    if terms.is_empty() {
        return Ok(Vec::new());
    }
    let match_expression = terms
        .iter()
        .map(|term| format!("\"{}\"", term.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ");
    let limit = top_k.map_or(-1_i64, |value| i64::try_from(value).unwrap_or(i64::MAX));

    let sql = format!(
        "SELECT record_id, -bm25({FTS_TABLE}) AS score, updated_at_ms
         FROM {FTS_TABLE}
         WHERE {FTS_TABLE} MATCH ?1
         ORDER BY bm25({FTS_TABLE}) ASC, updated_at_ms DESC, record_id ASC
         LIMIT ?2"
    );
    let mut statement = conn.prepare(&sql)?;
    let rows = statement.query_map(params![match_expression, limit], |row| {
        Ok(ScoredHit {
            doc_id: row.get(0)?,
            score: row.get(1)?,
            updated_at_ms: row.get(2)?,
        })
    })?;
    let mut hits = Vec::new();
    for row in rows {
        hits.push(row?);
    }
    Ok(hits)
}

/// Deletes every derived row and rebuilds the derived table from `records`.
///
/// The whole rebuild is one savepoint: an interrupted rebuild rolls back to the
/// previous derived state instead of leaving a half-indexed table.
pub fn rebuild_from(conn: &Connection, records: &[MemoryRecord]) -> IndexResult<RebuildReport> {
    ensure_fts5_schema(conn)?;
    with_savepoint(conn, || {
        // Bulk clear (no per-row WHERE over the UNINDEXED record_id column).
        // A full canonical rebuild satisfies any pending rebuild requirement.
        conn.execute_batch(&format!(
            "DELETE FROM {FTS_TABLE}; DELETE FROM {FTS_ID_MAP_TABLE};
             INSERT OR REPLACE INTO {FTS_META_TABLE} (key, value)
                 VALUES ('{REBUILD_REQUIRED_KEY}', 'false');"
        ))?;
        let mut terms: BTreeMap<String, u32> = BTreeMap::new();
        let mut postings = 0usize;
        let mut tokens = 0u64;
        let mut next_rowid = 0_i64;
        let mut select_rowid = conn.prepare(&format!(
            "SELECT fts_rowid FROM {FTS_ID_MAP_TABLE} WHERE record_id = ?1"
        ))?;
        let mut delete_rowid = conn.prepare(&format!(
            "DELETE FROM {FTS_TABLE} WHERE rowid = ?1"
        ))?;
        let mut insert_map = conn.prepare(&format!(
            "INSERT INTO {FTS_ID_MAP_TABLE} (record_id, fts_rowid) VALUES (?1, ?2)"
        ))?;
        let mut insert_fts = conn.prepare(&format!(
            "INSERT INTO {FTS_TABLE} (rowid, record_id, content, tags, updated_at_ms, fingerprint)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)"
        ))?;
        for record in records {
            let projection = project(record);
            postings += projection.term_counts.len();
            tokens += projection.token_count() as u64;
            for (term, count) in &projection.term_counts {
                *terms.entry(term.clone()).or_insert(0) += *count;
            }
            let record_id = record.id.as_str();
            let existing: Option<i64> = select_rowid
                .query_row([record_id], |row| row.get(0))
                .optional()?;
            let rowid = match existing {
                Some(rowid) => {
                    // Duplicate canonical id: replace the previous row in place.
                    delete_rowid.execute([rowid])?;
                    rowid
                }
                None => {
                    next_rowid += 1;
                    insert_map.execute(params![record_id, next_rowid])?;
                    next_rowid
                }
            };
            insert_fts.execute(params![
                rowid,
                record_id,
                projection.content_tokens.join(" "),
                projection.tag_tokens.join(" "),
                record.updated_at.millis(),
                projection.fingerprint as i64
            ])?;
        }
        Ok(RebuildReport {
            documents: records.len(),
            terms: terms.len(),
            postings,
            tokens,
        })
    })
}

/// Verifies the derived FTS5 table against the canonical records.
///
/// Returns the structured [`IndexReport`]: rows currently indexed, canonical
/// ids `missing` from the derived table, derived ids with no canonical record
/// (`extra`) and ids whose indexed fields drifted (`mismatches`, comparing the
/// deterministic fingerprint of the indexed projection). Read-only: a missing
/// derived table is reported as an empty index and never created here.
pub fn verify_index(conn: &Connection, records: &[MemoryRecord]) -> IndexResult<IndexReport> {
    let mut canonical: BTreeMap<String, u64> = BTreeMap::new();
    for record in records {
        canonical.insert(record.id.as_str().to_string(), project(record).fingerprint);
    }

    if !table_exists(conn, FTS_TABLE)? {
        return Ok(IndexReport {
            indexed: 0,
            missing: canonical.into_keys().collect(),
            extra: Vec::new(),
            mismatches: Vec::new(),
        });
    }

    let mut rows: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut indexed = 0usize;
    {
        let mut statement = conn.prepare(&format!(
            "SELECT record_id, fingerprint FROM {FTS_TABLE}"
        ))?;
        let mapped = statement.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        for row in mapped {
            let (record_id, fingerprint) = row?;
            indexed += 1;
            rows.entry(record_id).or_default().push(fingerprint as u64);
        }
    }

    let mut missing = Vec::new();
    let mut mismatches = Vec::new();
    for (record_id, expected) in &canonical {
        match rows.get(record_id) {
            None => missing.push(record_id.clone()),
            Some(stored) if stored.len() > 1 => mismatches.push(IndexMismatch {
                record_id: record_id.clone(),
                expected: hex_fingerprint(*expected),
                actual: format!("duplicate_rows:{}", stored.len()),
            }),
            Some(stored) => {
                let actual = stored[0];
                if actual != *expected {
                    mismatches.push(IndexMismatch {
                        record_id: record_id.clone(),
                        expected: hex_fingerprint(*expected),
                        actual: hex_fingerprint(actual),
                    });
                }
            }
        }
    }
    let extra: Vec<String> = rows
        .keys()
        .filter(|record_id| !canonical.contains_key(*record_id))
        .cloned()
        .collect();

    Ok(IndexReport {
        indexed,
        missing,
        extra,
        mismatches,
    })
}

fn write_projection(
    conn: &Connection,
    record: &MemoryRecord,
    projection: &Projection,
) -> IndexResult<()> {
    let record_id = record.id.as_str();
    let rowid = match lookup_rowid(conn, record_id)? {
        Some(rowid) => {
            conn.execute(
                &format!("DELETE FROM {FTS_TABLE} WHERE rowid = ?1"),
                [rowid],
            )?;
            rowid
        }
        None => {
            let next: i64 = conn.query_row(
                &format!("SELECT COALESCE(MAX(fts_rowid), 0) + 1 FROM {FTS_ID_MAP_TABLE}"),
                [],
                |row| row.get(0),
            )?;
            conn.execute(
                &format!(
                    "INSERT INTO {FTS_ID_MAP_TABLE} (record_id, fts_rowid) VALUES (?1, ?2)"
                ),
                params![record_id, next],
            )?;
            next
        }
    };
    conn.execute(
        &format!(
            "INSERT INTO {FTS_TABLE} (rowid, record_id, content, tags, updated_at_ms, fingerprint)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)"
        ),
        params![
            rowid,
            record_id,
            projection.content_tokens.join(" "),
            projection.tag_tokens.join(" "),
            record.updated_at.millis(),
            projection.fingerprint as i64
        ],
    )?;
    Ok(())
}

fn lookup_rowid(conn: &Connection, record_id: &str) -> IndexResult<Option<i64>> {
    let rowid = conn
        .query_row(
            &format!("SELECT fts_rowid FROM {FTS_ID_MAP_TABLE} WHERE record_id = ?1"),
            [record_id],
            |row| row.get(0),
        )
        .optional()?;
    Ok(rowid)
}

fn table_exists(conn: &Connection, name: &str) -> IndexResult<bool> {
    let count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?1",
        [name],
        |row| row.get(0),
    )?;
    Ok(count > 0)
}

fn with_savepoint<T>(conn: &Connection, body: impl FnOnce() -> IndexResult<T>) -> IndexResult<T> {
    conn.execute_batch(&format!("SAVEPOINT {FTS_SAVEPOINT}"))?;
    match body() {
        Ok(value) => {
            conn.execute_batch(&format!("RELEASE {FTS_SAVEPOINT}"))?;
            Ok(value)
        }
        Err(error) => {
            let _ = conn.execute_batch(&format!(
                "ROLLBACK TO {FTS_SAVEPOINT}; RELEASE {FTS_SAVEPOINT}"
            ));
            Err(error)
        }
    }
}
