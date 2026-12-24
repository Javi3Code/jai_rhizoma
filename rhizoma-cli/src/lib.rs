//! `rhizoma-cli` — the `rhiz`/`jai-ctx` command surface (FASE 4, task T3).
//!
//! The crate is declared now so the workspace dependency graph and the
//! ADR-003 boundary table carry the transport from FASE 4 onward; the verb
//! implementation (the fourteen audited verbs, exit codes 0/1/2, one JSON
//! document on stdout and the std-only deterministic argument parser) lands in
//! T3. This placeholder intentionally holds no behaviour: nothing here is a
//! simulation of a verb.

#![forbid(unsafe_code)]
