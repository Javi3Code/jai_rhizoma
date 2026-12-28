//! Disposable content-only postings. A collision can add a candidate but cannot
//! remove one: the retriever always scores the canonical text again.

use std::collections::BTreeSet;

use rhizoma_domain::MemoryStatus;
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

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

fn has_postings(conn: &Connection) -> StorageResult<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='derived_lexical_postings')",
        [], |r| r.get(0),
    )?)
}

pub(crate) fn current(conn: &Connection) -> StorageResult<bool> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM derived_lexical_state s JOIN meta m
         ON m.key = 'write_counter' AND m.value = s.source WHERE s.generation = ?1)",
        [generation()],
        |row| row.get(0),
    )?)
}

/// Opening never tokenizes existing content. If the projection was dropped,
/// discard its checkpoint too: no prefix of the new table has been verified.
pub(crate) fn ensure(conn: &mut Connection) -> StorageResult<()> {
    let present = |conn: &Connection| -> StorageResult<i64> {
        Ok(conn.query_row(
            "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN
             ('derived_lexical_state','derived_lexical_postings','derived_lexical_progress')",
            [],
            |row| row.get(0),
        )?)
    };
    if present(conn)? == 3 {
        return Ok(());
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if present(&tx)? == 3 {
        return Ok(());
    }
    let had_postings = has_postings(&tx)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS derived_lexical_state(generation TEXT, source TEXT);
         CREATE TABLE IF NOT EXISTS derived_lexical_postings(
            term INTEGER NOT NULL, record_id TEXT NOT NULL,
            PRIMARY KEY(term,record_id)) WITHOUT ROWID;
         CREATE INDEX IF NOT EXISTS derived_lexical_by_id ON derived_lexical_postings(record_id);
         CREATE TABLE IF NOT EXISTS derived_lexical_progress(
            generation TEXT, source TEXT, last_id TEXT, scanned INTEGER);
         DELETE FROM derived_lexical_progress;",
    )?;
    if !had_postings {
        tx.execute("DELETE FROM derived_lexical_state", [])?;
    }
    if !tx.query_row("SELECT EXISTS(SELECT 1 FROM records)", [], |r| {
        r.get::<_, bool>(0)
    })? {
        publish(&tx)?;
    }
    Ok(tx.commit()?)
}

fn publish(tx: &Transaction<'_>) -> StorageResult<()> {
    tx.execute("DELETE FROM derived_lexical_state", [])?;
    tx.execute("DELETE FROM derived_lexical_progress", [])?;
    tx.execute(
        "INSERT INTO derived_lexical_state SELECT ?1,value FROM meta WHERE key='write_counter'",
        [generation()],
    )?;
    Ok(())
}

// The cursor is private. A write from an older binary invalidates it, even
// if a subsequent compatible writer updates a different record.
fn checkpoint(conn: &Connection) -> StorageResult<Option<(String, i64)>> {
    Ok(conn
        .query_row(
            "SELECT p.last_id,p.scanned FROM derived_lexical_progress p JOIN meta m
         ON m.key='write_counter' AND m.value=p.source WHERE p.generation=?1
         AND NOT EXISTS (SELECT 1 FROM derived_lexical_state)",
            [generation()],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?)
}

/// Content-free health of the local lexical prefilter.
#[derive(Debug, serde::Serialize)]
pub struct LexicalHealth {
    /// ready, stale, rebuilding or unavailable. Only ready permits narrowing.
    pub state: &'static str,
    /// Rows processed by this pass, not an estimate of current store size.
    pub scanned: Option<i64>,
}

pub(crate) fn health(conn: &Connection) -> LexicalHealth {
    let (state, scanned) = match current(conn) {
        _ if !has_postings(conn).unwrap_or(false) => ("unavailable", None),
        Ok(true) => ("ready", None),
        Ok(false) => match checkpoint(conn) {
            Ok(Some((_, count))) => ("rebuilding", Some(count)),
            Ok(None) => ("stale", None),
            Err(_) => ("unavailable", None),
        },
        Err(_) => ("unavailable", None),
    };
    LexicalHealth { state, scanned }
}

/// One cooperative page. A deferred transaction cannot promote a superseded
/// WAL snapshot to a writer: contention leaves the last committed page intact.
pub(crate) fn advance(conn: &mut Connection) -> StorageResult<()> {
    const PAGE: i64 = 64;
    const PAGE_BYTES: usize = 512 * 1024;
    let tx = conn.transaction()?;
    if current(&tx)? {
        return Ok(());
    }
    let (mut cursor, mut scanned) = checkpoint(&tx)?.unwrap_or_default();
    let mut bytes = 0;
    let mut done = true;
    {
        let mut select =
            tx.prepare("SELECT id,content,status FROM records WHERE id > ?1 ORDER BY id LIMIT ?2")?;
        let mut rows = select.query(params![cursor, PAGE + 1])?;
        let mut count = 0;
        while let Some(row) = rows.next()? {
            if count == PAGE || bytes >= PAGE_BYTES {
                done = false;
                break;
            }
            let content: String = row.get(1)?;
            // A single oversized row must still make progress.
            if count > 0 && bytes + content.len() > PAGE_BYTES {
                done = false;
                break;
            }
            cursor = row.get(0)?;
            clear(&tx, &cursor)?;
            if row.get::<_, String>(2)? != MemoryStatus::Purged.as_str() {
                insert(&tx, &cursor, &content)?;
            }
            bytes += content.len();
            count += 1;
            scanned = scanned.saturating_add(1);
        }
    }
    if done {
        publish(&tx)?;
    } else {
        // No other tokenizer generation may trust a partially rewritten table.
        tx.execute("DELETE FROM derived_lexical_state", [])?;
        tx.execute("DELETE FROM derived_lexical_progress", [])?;
        tx.execute(
            "INSERT INTO derived_lexical_progress
             SELECT ?1,value,?2,?3 FROM meta WHERE key='write_counter'",
            params![generation(), cursor, scanned],
        )?;
    }
    Ok(tx.commit()?)
}

fn clear(tx: &Transaction<'_>, id: &str) -> StorageResult<()> {
    tx.prepare_cached("DELETE FROM derived_lexical_postings WHERE record_id=?1")?
        .execute([id])?;
    Ok(())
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
        clear(tx, &row.id)?;
    }
    if row.status != MemoryStatus::Purged.as_str() {
        insert(tx, &row.id, &row.content)?;
    }
    let advanced = tx
        .prepare_cached(
            "UPDATE derived_lexical_state SET source=CAST(source AS INTEGER)+1
         WHERE generation=?1 AND source=(SELECT value FROM meta WHERE key='write_counter')",
        )?
        .execute([generation()])?;
    if advanced == 0 {
        tx.prepare_cached(
            "UPDATE derived_lexical_progress SET source=CAST(source AS INTEGER)+1
             WHERE generation=?1 AND source=(SELECT value FROM meta WHERE key='write_counter')",
        )?
        .execute([generation()])?;
    }
    Ok(())
}

/// Bind all keys as a single JSON parameter, not one SQLite variable per term.
pub(crate) fn filter(query: Option<&str>) -> Option<String> {
    let keys = terms(query?);
    if keys.is_empty() {
        return None;
    }
    serde_json::to_string(&keys).ok()
}

pub(crate) const MATCH_IDS: &str = "id IN (SELECT record_id FROM derived_lexical_postings
    WHERE term IN (SELECT value FROM json_each(?)))";
