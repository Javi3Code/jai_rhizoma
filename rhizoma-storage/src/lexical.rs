//! Disposable content-only postings. A collision can add a candidate but cannot
//! remove one: the retriever always scores the canonical text again.

use std::collections::BTreeSet;

use rhizoma_domain::MemoryStatus;
use rusqlite::{Connection, Transaction, TransactionBehavior, params};

use crate::{StorageResult, codec};

// Bump when tokenization or key encoding changes. The compiler's Unicode
// tables also affect case folding and word boundaries.
fn generation() -> String {
    format!("content-v1-{:?}", std::char::UNICODE_VERSION)
}

fn terms(text: &str) -> BTreeSet<i64> {
    rhizoma_index::tokenize(text)
        .into_iter()
        .map(|term| codec::fnv1a(term.as_bytes()) as i64)
        .collect()
}

fn current(conn: &Connection) -> StorageResult<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM derived_lexical_state s JOIN meta m
         ON m.key = 'write_counter' AND m.value = s.source WHERE s.generation = ?1)",
        [generation()],
        |row| row.get(0),
    )?)
}

/// Initialize older stores or rebuild after a writer without this projection.
/// A second opener may already have completed the rebuild under the write lock.
pub(crate) fn ensure(conn: &mut Connection) -> StorageResult<()> {
    let ready = |conn: &Connection| -> StorageResult<bool> {
        let count: i64 = conn.query_row(
            "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN
             ('derived_lexical_state','derived_lexical_postings')",
            [],
            |row| row.get(0),
        )?;
        Ok(count == 2 && current(conn)?)
    };
    if ready(conn)? {
        return Ok(());
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if !ready(&tx)? {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS derived_lexical_state(generation TEXT, source TEXT);
             CREATE TABLE IF NOT EXISTS derived_lexical_postings(
                term INTEGER NOT NULL, record_id TEXT NOT NULL,
                PRIMARY KEY(term,record_id)) WITHOUT ROWID;
             CREATE INDEX IF NOT EXISTS derived_lexical_by_id ON derived_lexical_postings(record_id);
             DELETE FROM derived_lexical_state;
             DELETE FROM derived_lexical_postings;",
        )?;
        {
            let mut select = tx.prepare("SELECT id,content FROM records WHERE status != ?1")?;
            let mut rows = select.query([MemoryStatus::Purged.as_str()])?;
            while let Some(row) = rows.next()? {
                insert(&tx, &row.get::<_, String>(0)?, &row.get::<_, String>(1)?)?;
            }
        }
        tx.execute(
            "INSERT INTO derived_lexical_state SELECT ?1,value FROM meta WHERE key='write_counter'",
            [generation()],
        )?;
    }
    Ok(tx.commit()?)
}

fn insert(tx: &Transaction<'_>, id: &str, content: &str) -> StorageResult<()> {
    let mut statement =
        tx.prepare_cached("INSERT INTO derived_lexical_postings(term,record_id) VALUES (?1,?2)")?;
    for key in terms(content) {
        statement.execute(params![key, id])?;
    }
    Ok(())
}

/// Called just before the canonical counter advances. Never certify a gap
/// caused by an older binary, even after a subsequent new-format write.
pub(crate) fn replace(tx: &Transaction<'_>, row: &codec::RecordRow) -> StorageResult<()> {
    if row.version > 1 {
        tx.prepare_cached("DELETE FROM derived_lexical_postings WHERE record_id=?1")?
            .execute([&row.id])?;
    }
    if row.status != MemoryStatus::Purged.as_str() {
        insert(tx, &row.id, &row.content)?;
    }
    tx.prepare_cached(
        "UPDATE derived_lexical_state SET source=CAST(source AS INTEGER)+1
         WHERE generation=?1 AND source=(SELECT value FROM meta WHERE key='write_counter')",
    )?
    .execute([generation()])?;
    Ok(())
}

/// Bind all keys as a single JSON parameter, not one SQLite variable per term.
/// Check freshness in the very same snapshot as the subsequent record read.
pub(crate) fn filter(tx: &Transaction<'_>, query: Option<&str>) -> Option<String> {
    let keys = terms(query?);
    if keys.is_empty() || !current(tx).ok()? {
        return None;
    }
    serde_json::to_string(&keys).ok()
}

pub(crate) const MATCH_IDS: &str = "id IN (SELECT record_id FROM derived_lexical_postings
    WHERE term IN (SELECT value FROM json_each(:terms)))";
