//! Fuzz target for extension manifest parsing (ADR-010, FASE 6 T2).
//!
//! Arbitrary bytes are fed to `ExtensionManifest::from_json`. A refused manifest
//! (`Err`) is a valid outcome; a panic, an abort or a hang is the defect this
//! target hunts. Any manifest the parser *accepts* must validate, serialize and
//! round-trip losslessly, and the deny-by-default capability rule must hold for
//! whatever grant set the fuzzer produced.

#![no_main]

use libfuzzer_sys::fuzz_target;
use rhizoma_extensions::{CapabilitySet, ExtensionManifest};

fuzz_target!(|data: &[u8]| {
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(manifest) = ExtensionManifest::from_json(source) else {
        return;
    };
    manifest
        .validate()
        .expect("an accepted manifest must validate");
    let json = manifest
        .to_json()
        .expect("an accepted manifest must serialize");
    let reparsed =
        ExtensionManifest::from_json(&json).expect("a serialized manifest must re-parse");
    assert_eq!(reparsed, manifest, "manifest JSON must round-trip");

    // Deny-by-default: an empty operator grant leaves nothing effective, and a
    // manifest request alone never permits a read or a write.
    let empty = CapabilitySet::empty();
    assert!(
        manifest.requested.intersect(&empty).is_empty(),
        "no capability may be effective without an operator grant"
    );
    assert!(
        empty.read_filter().is_none() && empty.write_filter().is_none(),
        "the empty grant set permits neither a read nor a write"
    );
});
