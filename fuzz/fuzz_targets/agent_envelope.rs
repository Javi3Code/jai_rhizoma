//! Fuzz target for the A2A-equivalent audited envelope (FASE 7 T3, T4).
//!
//! Arbitrary UTF-8 text is fed to `AgentEnvelope::parse`, the untrusted-input
//! entry point for the versioned cross-agent share/transfer envelope. A refused
//! document (`Err`) is a valid outcome; a panic, an abort or a hang is the
//! defect this target hunts. Any envelope the parser *accepts* must validate,
//! serialize deterministically and round-trip to an identical envelope — the
//! closed version 1 vocabulary (`share` | `transfer`, cumulative permission
//! lattice, valid provenance chain) must hold for whatever the fuzzer built.

#![no_main]

use libfuzzer_sys::fuzz_target;
use rhizoma_server::envelope::AgentEnvelope;

fuzz_target!(|data: &[u8]| {
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(envelope) = AgentEnvelope::parse(source) else {
        return;
    };
    envelope
        .validate()
        .expect("an accepted envelope must validate");
    let json = envelope
        .to_json()
        .expect("an accepted envelope must serialize");
    let reparsed = AgentEnvelope::parse(&json).expect("a serialized envelope must re-parse");
    assert_eq!(reparsed, envelope, "envelope JSON must round-trip");
    let json_again = reparsed
        .to_json()
        .expect("a re-parsed envelope must serialize");
    assert_eq!(json_again, json, "envelope serialization must be deterministic");

    // Version 1 is the only version this build reads; the audit id is a
    // non-empty token for whatever document the parser accepted.
    assert_eq!(
        envelope.envelope_version,
        1,
        "an accepted envelope must declare version 1"
    );
    assert!(
        !envelope.audit_id.trim().is_empty(),
        "an accepted envelope must carry a non-empty audit id"
    );
});
