//! Structural boundary test: derived index crate vs canonical storage (ADR-003 rule 1).

use std::fs;
use std::path::Path;

#[test]
fn rhizoma_index_does_not_depend_on_rhizoma_storage() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let source = fs::read_to_string(&manifest).expect("read rhizoma-index manifest");
    assert!(
        !source.contains("rhizoma-storage"),
        "ADR-003 rule 1: rhizoma-index must receive a &rusqlite::Connection, never depend on rhizoma-storage"
    );
}
