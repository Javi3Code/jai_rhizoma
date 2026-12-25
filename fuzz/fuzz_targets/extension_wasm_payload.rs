//! Fuzz target for extension wasm payloads (ADR-010, FASE 6 T2).
//!
//! Arbitrary bytes are fed as a WebAssembly component payload to the real Wasmtime
//! sandbox (`SandboxHost::load`). A malformed, non-component or refused payload
//! (`Err`) is a valid outcome; a panic, an abort, a hang or an escaped trap is the
//! defect this target hunts. The extension is loaded with **no grant** and tight
//! limits (64 KiB of memory, 200 000 fuel, a 1 KiB response ceiling), so a payload
//! that does compile is also run once and must stay contained to the call.

#![no_main]

use std::sync::{Arc, Mutex};

use libfuzzer_sys::fuzz_target;
use rhizoma_domain::FixedClock;
use rhizoma_extensions::{
    ABI_VERSION, CallBudget, CapabilitySet, ConnectorId, ExtensionBackend, ExtensionHost,
    ExtensionId, ExtensionManifest, KindId, ReadPageRequest, ResourceLimits, SemVer, SharedBackend,
    StrategyId, ToolId, WriteRecordRequest,
};

/// A backend that accepts every call and records nothing: the point of this
/// target is that no payload can panic the host, not what it would write.
struct NullBackend;

impl ExtensionBackend for NullBackend {
    fn read_page(&mut self, request: ReadPageRequest<'_>) -> Result<Vec<u8>, String> {
        Ok(vec![0u8; request.len as usize])
    }

    fn write_record(&mut self, _request: WriteRecordRequest<'_>) -> Result<String, String> {
        Ok("ok".to_string())
    }

    fn register_strategy(
        &mut self,
        _extension: &ExtensionId,
        _strategy: &StrategyId,
    ) -> Result<(), String> {
        Ok(())
    }

    fn register_kind(&mut self, _extension: &ExtensionId, _kind: &KindId) -> Result<(), String> {
        Ok(())
    }

    fn provide_tool(&mut self, _extension: &ExtensionId, _tool: &ToolId) -> Result<(), String> {
        Ok(())
    }

    fn provide_connector(
        &mut self,
        _extension: &ExtensionId,
        _connector: &ConnectorId,
    ) -> Result<(), String> {
        Ok(())
    }
}

fuzz_target!(|data: &[u8]| {
    let backend: SharedBackend = Arc::new(Mutex::new(NullBackend));
    let clock = Arc::new(FixedClock::new(
        rhizoma_domain::Timestamp::from_millis(0).expect("zero timestamp is in range"),
    ));
    let Ok(host) =
        rhizoma_extensions::SandboxHost::new(backend, Arc::new(CallBudget::new(16)), clock)
    else {
        return;
    };
    let manifest = ExtensionManifest::new(
        ExtensionId::new("fuzz.payload").expect("static id is valid"),
        SemVer::new(1, 0, 0),
        ABI_VERSION,
        CapabilitySet::empty(),
        ResourceLimits {
            memory_bytes: rhizoma_extensions::MIN_MEMORY_BYTES,
            fuel: 200_000,
            epoch_deadline: 10,
            max_response_bytes: 1024,
        },
    );
    // Loading arbitrary bytes: `Err` is valid, a panic or abort is the defect.
    if let Ok(mut loaded) = host.load(&manifest, data) {
        // Running it under the deny-by-default grant and the fuel budget: every
        // outcome (guest error, denial, trap, limit) is contained to the call.
        let _ = loaded.run();
    }
});
