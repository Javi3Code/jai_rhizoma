//! Security tests of the Wasmtime component sandbox (ADR-010, §2.14).
//!
//! Every test compiles a real WebAssembly component fixture in-test from WAT text
//! ([`rhizoma_extensions::fixtures`]) — no external download and no prebuilt
//! binary — and runs it through the real `SandboxHost`.
//!
//! Covered here:
//! - an extension with no grant cannot read or write memory;
//! - a granted extension reaches the backend, with the write attributed in the
//!   provenance chain by its `ExtensionId`;
//! - a granted read never implies a write;
//! - strategy/kind/tool registration is denied without the exact grant and
//!   allowed with it;
//! - a trap is contained to the call and the host keeps serving;
//! - an ABI version mismatch refuses load loudly and registers nothing.

mod common;

use std::sync::Arc;

use rhizoma_extensions::fixtures;
use rhizoma_extensions::{
    ABI_VERSION, AuditDecision, CallBudget, Capability, CapabilitySet, ExtensionError,
    ExtensionHost, KindId, RegistrationState, ResourceLimits, SandboxHost, ScopeFilter, StrategyId,
    ToolId,
};

fn host() -> (
    SandboxHost,
    Arc<std::sync::Mutex<common::RecordingBackend>>,
    Arc<CallBudget>,
) {
    let (handle, backend) = common::backend_pair();
    let budget = Arc::new(CallBudget::new(100));
    let host = SandboxHost::new(backend, Arc::clone(&budget), common::fixed_clock())
        .expect("the sandbox host builds an engine");
    (host, handle, budget)
}

#[test]
fn no_grant_extension_cannot_read_or_write() {
    let (host, backend, budget) = host();
    let manifest = common::manifest(
        "ext.nogrant",
        [
            Capability::ReadMemory(ScopeFilter::global()),
            Capability::WriteMemory(ScopeFilter::global()),
        ],
        ResourceLimits::default(),
    );
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("a valid component loads");
    let report = loaded
        .run()
        .expect("denials are guest-visible, not host failures");
    assert_eq!(
        report.outcome,
        Ok(fixtures::GUEST_OK_RESULT.to_string()),
        "the guest keeps running and reports its own result"
    );
    assert_eq!(report.audit.len(), 2, "both host calls were audited");
    assert_eq!(report.audit[0].function, "read_page");
    match &report.audit[0].decision {
        AuditDecision::Denied(capability) => assert!(
            capability.contains("read_memory"),
            "the denial names the missing capability, got `{capability}`"
        ),
        other => panic!("read_page must be denied without a grant, got {other:?}"),
    }
    assert_eq!(report.audit[1].function, "write_record");
    match &report.audit[1].decision {
        AuditDecision::Denied(capability) => assert!(
            capability.contains("write_memory"),
            "the denial names the missing capability, got `{capability}`"
        ),
        other => panic!("write_record must be denied without a grant, got {other:?}"),
    }

    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(guard.reads.is_empty(), "no read reached the backend");
    assert!(guard.writes.is_empty(), "no write reached the backend");
    assert_eq!(
        host.registration(&manifest.id)
            .map(|registration| registration.state),
        Some(RegistrationState::Inert),
        "an extension without an operator grant stays inert"
    );
    assert_eq!(
        budget.used(),
        2,
        "every host call attempt consumes the global budget"
    );
}

#[test]
fn granted_extension_reads_and_writes_with_attributed_provenance() {
    let (host, backend, _budget) = host();
    let manifest = common::manifest(
        "ext.granted",
        [
            Capability::ReadMemory(ScopeFilter::global()),
            Capability::WriteMemory(ScopeFilter::global()),
        ],
        ResourceLimits::default(),
    );
    host.register(manifest.clone())
        .expect("registration succeeds");
    let grants = CapabilitySet::from_iter_capabilities([
        Capability::ReadMemory(ScopeFilter::all()),
        Capability::WriteMemory(ScopeFilter::all()),
    ]);
    host.grant(&manifest.id, &grants).expect("grant succeeds");
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("a granted component loads");
    let report = loaded.run().expect("a granted run succeeds");
    assert_eq!(report.outcome, Ok(fixtures::GUEST_OK_RESULT.to_string()));
    assert!(
        report
            .audit
            .iter()
            .all(|entry| entry.decision == AuditDecision::Allowed)
    );

    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(guard.reads.len(), 1, "one paged read reached the backend");
    let read = &guard.reads[0];
    assert_eq!(read.extension, "ext.granted");
    assert_eq!(read.key, fixtures::GUEST_READ_KEY);
    assert_eq!(read.offset, fixtures::GUEST_READ_OFFSET);
    assert_eq!(read.len, fixtures::GUEST_READ_LEN);
    assert_eq!(
        read.filter, "global",
        "the granted scope filter reaches the backend"
    );

    assert_eq!(
        guard.writes.len(),
        1,
        "one scoped write reached the backend"
    );
    let write = &guard.writes[0];
    assert_eq!(write.extension, "ext.granted");
    assert_eq!(write.payload, fixtures::GUEST_WRITE_PAYLOAD);
    assert_eq!(write.filter, "global");
    write
        .provenance
        .validate()
        .expect("attributed provenance is valid");
    assert_eq!(
        write.provenance.source.original_key.as_deref(),
        Some("ext.granted"),
        "the write provenance carries the ExtensionId"
    );
    assert_eq!(write.provenance.source.system, "extension");
    assert_eq!(write.provenance.contributions.len(), 1);
    assert_eq!(
        write.provenance.contributions[0].actor.as_str(),
        "extension:ext.granted",
        "the attributed actor is the extension identity"
    );
}

#[test]
fn granted_read_does_not_grant_write() {
    let (host, backend, _budget) = host();
    let manifest = common::manifest(
        "ext.readonly",
        [
            Capability::ReadMemory(ScopeFilter::global()),
            Capability::WriteMemory(ScopeFilter::global()),
        ],
        ResourceLimits::default(),
    );
    host.register(manifest.clone())
        .expect("registration succeeds");
    host.grant(
        &manifest.id,
        &CapabilitySet::from_iter_capabilities([Capability::ReadMemory(ScopeFilter::all())]),
    )
    .expect("grant succeeds");
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("component loads");
    let report = loaded.run().expect("run returns the guest result");
    assert_eq!(report.audit[0].decision, AuditDecision::Allowed);
    assert!(matches!(report.audit[1].decision, AuditDecision::Denied(_)));
    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(guard.reads.len(), 1);
    assert!(
        guard.writes.is_empty(),
        "a read grant must never allow a write"
    );
}

#[test]
fn registration_capabilities_are_denied_without_grant_and_allowed_with_grant() {
    let (host, backend, _budget) = host();
    let manifest = common::manifest(
        "ext.registrar",
        [
            Capability::RegisterStrategy(StrategyId::new(fixtures::GUEST_STRATEGY_ID).unwrap()),
            Capability::RegisterMemoryKind(KindId::new(fixtures::GUEST_KIND_ID).unwrap()),
            Capability::ProvideTool(ToolId::new(fixtures::GUEST_TOOL_ID).unwrap()),
        ],
        ResourceLimits::default(),
    );
    let mut loaded = host
        .load(&manifest, fixtures::registrars().as_bytes())
        .expect("component loads");
    let report = loaded.run().expect("run returns the guest result");
    assert_eq!(report.audit.len(), 3);
    for entry in &report.audit {
        assert!(
            matches!(entry.decision, AuditDecision::Denied(_)),
            "{} must be denied without a grant, got {:?}",
            entry.function,
            entry.decision
        );
    }
    {
        let guard = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(guard.strategies.is_empty());
        assert!(guard.kinds.is_empty());
        assert!(guard.tools.is_empty());
    }

    let grants = CapabilitySet::from_iter_capabilities([
        Capability::RegisterStrategy(StrategyId::new(fixtures::GUEST_STRATEGY_ID).unwrap()),
        Capability::RegisterMemoryKind(KindId::new(fixtures::GUEST_KIND_ID).unwrap()),
        Capability::ProvideTool(ToolId::new(fixtures::GUEST_TOOL_ID).unwrap()),
    ]);
    host.grant(&manifest.id, &grants).expect("grant succeeds");
    let mut loaded = host
        .load(&manifest, fixtures::registrars().as_bytes())
        .expect("component loads again");
    let report = loaded.run().expect("run returns the guest result");
    assert!(
        report
            .audit
            .iter()
            .all(|entry| entry.decision == AuditDecision::Allowed)
    );
    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(
        guard.strategies,
        vec![(
            "ext.registrar".to_string(),
            fixtures::GUEST_STRATEGY_ID.to_string()
        )]
    );
    assert_eq!(
        guard.kinds,
        vec![(
            "ext.registrar".to_string(),
            fixtures::GUEST_KIND_ID.to_string()
        )]
    );
    assert_eq!(
        guard.tools,
        vec![(
            "ext.registrar".to_string(),
            fixtures::GUEST_TOOL_ID.to_string()
        )]
    );
}

#[test]
fn trap_is_contained_to_the_call_and_the_host_keeps_serving() {
    let (host, _backend, _budget) = host();
    let trapping = common::manifest("ext.trapper", [], ResourceLimits::default());
    let mut loaded = host
        .load(&trapping, fixtures::trapper().as_bytes())
        .expect("a trapping component still loads");
    let error = loaded
        .run()
        .expect_err("a trap is reported as an error, never a panic");
    match &error {
        ExtensionError::Trap { extension, detail } => {
            assert_eq!(extension.as_str(), "ext.trapper");
            assert!(
                !detail.is_empty() && detail.len() <= 256,
                "the trap detail is bounded and non-empty, got {detail:?}"
            );
        }
        other => panic!("expected a contained trap, got {other:?}"),
    }
    assert!(
        error.to_string().contains("contained to the call"),
        "the error states the containment, got `{error}`"
    );
    assert_eq!(
        host.registration(&trapping.id)
            .map(|registration| registration.state),
        Some(RegistrationState::Inert),
        "the registry entry survives the trap"
    );

    // The host is still alive and serves another extension.
    let healthy = common::manifest(
        "ext.healthy",
        [Capability::ReadMemory(ScopeFilter::global())],
        ResourceLimits::default(),
    );
    host.register(healthy.clone())
        .expect("registration succeeds");
    host.grant(
        &healthy.id,
        &CapabilitySet::from_iter_capabilities([Capability::ReadMemory(ScopeFilter::all())]),
    )
    .expect("grant succeeds");
    let mut healthy_loaded = host
        .load(&healthy, fixtures::reader_writer().as_bytes())
        .expect("the host still loads components after a trap");
    let report = healthy_loaded
        .run()
        .expect("the host still serves after a trap");
    assert_eq!(report.outcome, Ok(fixtures::GUEST_OK_RESULT.to_string()));
}

#[test]
fn abi_version_mismatch_refuses_load_loudly() {
    let (host, _backend, budget) = host();
    let id = rhizoma_extensions::ExtensionId::new("ext.future").unwrap();
    let manifest = rhizoma_extensions::ExtensionManifest::new(
        id.clone(),
        rhizoma_extensions::SemVer::new(2, 0, 0),
        ABI_VERSION + 1,
        CapabilitySet::empty(),
        ResourceLimits::default(),
    );
    let error = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .err()
        .expect("an ABI mismatch must refuse the load");
    assert_eq!(
        error,
        ExtensionError::AbiVersionMismatch {
            extension: id.clone(),
            declared: ABI_VERSION + 1,
            expected: ABI_VERSION,
        }
    );
    let message = error.to_string();
    assert!(
        message.contains("ABI version mismatch") && message.contains("refusing to load"),
        "the refusal is loud and names the mismatch, got `{message}`"
    );
    assert!(
        host.registration(&id).is_none(),
        "a refused load leaves no registration behind"
    );
    assert_eq!(budget.used(), 0, "a refused load consumes no call budget");

    // A well-formed manifest still loads afterwards.
    let valid = common::manifest("ext.current", [], ResourceLimits::default());
    let mut loaded = host
        .load(&valid, fixtures::trapper().as_bytes())
        .expect("a matching ABI version loads");
    assert!(
        loaded.run().is_err(),
        "the fixture traps, proving the load was real"
    );
}

#[test]
fn host_call_decisions_are_reported_to_the_observability_facade() {
    let sink = Arc::new(rhizoma_observability::InMemorySink::new(16));
    let sink_port: Arc<dyn rhizoma_observability::EventSink> = sink.clone();
    let observer = Arc::new(
        rhizoma_observability::ObserverHandle::new(
            rhizoma_observability::ObservabilityConfig::default(),
            sink_port,
        )
        .expect("the local-only observability config is valid"),
    );
    let (_handle, backend) = common::backend_pair();
    let host = SandboxHost::new(
        backend,
        Arc::new(CallBudget::new(16)),
        common::fixed_clock(),
    )
    .expect("the sandbox host builds an engine")
    .with_observer(observer);
    let manifest = common::manifest(
        "ext.observed",
        [Capability::ReadMemory(ScopeFilter::global())],
        ResourceLimits::default(),
    );
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("component loads");
    let report = loaded.run().expect("run returns the guest result");
    assert_eq!(report.audit.len(), 2);

    let events = sink.events();
    assert_eq!(
        events.len(),
        2,
        "one observability event per host-call decision"
    );
    for event in &events {
        assert_eq!(event.target(), "rhizoma_extensions::sandbox");
        assert_eq!(event.fields()["extension"], "ext.observed");
        assert_eq!(event.fields()["decision"], "denied");
        assert!(
            !event.message().contains(fixtures::GUEST_WRITE_PAYLOAD)
                && event
                    .fields()
                    .values()
                    .all(|value| !value.contains(fixtures::GUEST_WRITE_PAYLOAD)),
            "no guest payload content may reach the observability facade"
        );
    }
    assert_eq!(events[0].fields()["function"], "read_page");
    assert_eq!(events[0].fields()["capability"], "read_memory");
    assert_eq!(events[1].fields()["function"], "write_record");
    assert_eq!(events[1].fields()["capability"], "write_memory");
}
