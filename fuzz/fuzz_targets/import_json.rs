//! Fuzz target for the JSON export importer (ADR Part 5, "Fuzz": a crash or a
//! panic is a defect).
//!
//! The target feeds arbitrary bytes as a JSON export file through the real
//! probe and import pipeline. Malformed JSON or a refused shape is a valid
//! outcome (`Err`); a panic, an abort or a hang is the defect this target
//! hunts. Scratch state lives in a fresh system temp directory per iteration.

#![no_main]

use libfuzzer_sys::fuzz_target;
use rhizoma_storage::Store;
use rhizoma_storage::StoreConfig;
use rhizoma_storage::import::{ImportConfig, ImportSource, import};

fuzz_target!(|data: &[u8]| {
    let Ok(dir) = tempfile::tempdir() else {
        return;
    };
    let export = dir.path().join("export.json");
    if std::fs::write(&export, data).is_err() {
        return;
    }
    let source = ImportSource::JsonArray { path: export };
    // The probe refuses malformed or refused shapes loudly; that is valid.
    if source.probe().is_err() {
        return;
    }
    let store_path = dir.path().join("store").join("rhizoma.sqlite3");
    let Ok(store) = Store::open(&store_path, StoreConfig::default()) else {
        return;
    };
    // Import never panics: every row lands in a bucket or the run errors.
    let _ = import(&store, &[source], &ImportConfig::default());
});
