//! Policy tests for the extension manifest, the deny-by-default capability set,
//! the registry, ABI negotiation, the call budget and provenance attribution.
//!
//! These run in the default build (no Wasmtime): they cover every rule that does
//! not need a compiled component. The sandbox tests live in
//! `tests/sandbox_security.rs` and `tests/sandbox_limits.rs` behind the
//! non-default `sandbox` feature.

use rhizoma_domain::{Clock, FixedClock, Scope, Timestamp};
use rhizoma_extensions::{
    ABI_VERSION, CallBudget, Capability, CapabilitySet, ConnectorId, ExtensionError, ExtensionId,
    ExtensionManifest, ExtensionRegistry, KindId, LimitKind, RegistrationState, ResourceLimits,
    ScopeFilter, ScopeKind, SemVer, Strategy, StrategyId, ToolId, check_abi_version,
    extension_actor, extension_source, extension_write_provenance,
};

fn manifest_json(requested: &str) -> String {
    format!(
        r#"{{
  "id": "example.strategy",
  "version": "1.2.3",
  "abi_version": {ABI_VERSION},
  "requested": [{requested}],
  "limits": {{ "memory_bytes": 131072, "fuel": 5000, "epoch_deadline": 20, "max_response_bytes": 1024 }}
}}"#
    )
}

#[test]
fn manifest_parses_a_valid_document_and_round_trips() {
    let manifest = ExtensionManifest::from_json(&manifest_json(
        r#"{"read_memory": "global"}, {"write_memory": "private"}, {"register_strategy": "mine"}"#,
    ))
    .expect("a valid manifest must parse");
    assert_eq!(manifest.id.as_str(), "example.strategy");
    assert_eq!(manifest.version, SemVer::new(1, 2, 3));
    assert_eq!(manifest.abi_version, ABI_VERSION);
    assert_eq!(manifest.limits.memory_bytes, 131_072);
    assert_eq!(manifest.limits.fuel, 5_000);
    assert_eq!(manifest.limits.epoch_deadline, 20);
    assert_eq!(manifest.limits.max_response_bytes, 1_024);
    assert!(
        manifest
            .requested
            .contains(&Capability::ReadMemory(ScopeFilter::global()))
    );
    assert!(
        manifest
            .requested
            .contains(&Capability::WriteMemory(ScopeFilter::private()))
    );
    assert!(manifest.requested.contains(&Capability::RegisterStrategy(
        StrategyId::new("mine").unwrap()
    )));

    let json = manifest.to_json().expect("manifest must serialize");
    let reparsed = ExtensionManifest::from_json(&json).expect("round-tripped manifest must parse");
    assert_eq!(
        reparsed, manifest,
        "manifest JSON must round-trip losslessly"
    );
}

#[test]
fn manifest_defaults_limits_when_absent() {
    let source =
        format!(r#"{{"id": "minimal", "version": "0.1.0", "abi_version": {ABI_VERSION}}}"#);
    let manifest = ExtensionManifest::from_json(&source).expect("minimal manifest must parse");
    assert_eq!(manifest.limits, ResourceLimits::default());
    assert!(
        manifest.requested.is_empty(),
        "no requested capabilities by default"
    );
    assert!(
        !manifest.requested.permits_read(&Scope::Global),
        "an empty request grants nothing"
    );
}

#[test]
fn manifest_refuses_unknown_fields_malformed_ids_and_bad_limits() {
    let unknown = format!(
        r#"{{"id": "x", "version": "1.0.0", "abi_version": {ABI_VERSION}, "extra": true}}"#
    );
    let error = ExtensionManifest::from_json(&unknown).expect_err("unknown field must be refused");
    assert!(
        matches!(error, ExtensionError::InvalidManifest(_)),
        "unknown field must be an InvalidManifest error, got {error:?}"
    );

    let bad_id = format!(r#"{{"id": "  ", "version": "1.0.0", "abi_version": {ABI_VERSION}}}"#);
    let error = ExtensionManifest::from_json(&bad_id).expect_err("blank id must be refused");
    assert!(matches!(
        error,
        ExtensionError::InvalidId {
            kind: "extension",
            ..
        }
    ));

    let bad_version = format!(r#"{{"id": "x", "version": "1.0", "abi_version": {ABI_VERSION}}}"#);
    let error =
        ExtensionManifest::from_json(&bad_version).expect_err("short version must be refused");
    assert!(matches!(
        error,
        ExtensionError::InvalidId {
            kind: "version",
            ..
        }
    ));

    let zero_fuel = format!(
        r#"{{"id": "x", "version": "1.0.0", "abi_version": {ABI_VERSION}, "limits": {{"fuel": 0}}}}"#
    );
    let error = ExtensionManifest::from_json(&zero_fuel).expect_err("zero fuel must be refused");
    assert!(matches!(error, ExtensionError::InvalidManifest(_)));

    let tiny_memory = format!(
        r#"{{"id": "x", "version": "1.0.0", "abi_version": {ABI_VERSION}, "limits": {{"memory_bytes": 1024}}}}"#
    );
    let error =
        ExtensionManifest::from_json(&tiny_memory).expect_err("sub-page memory must be refused");
    assert!(matches!(error, ExtensionError::InvalidManifest(_)));
}

#[test]
fn capability_set_is_deny_by_default() {
    let empty = CapabilitySet::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.read_filter(), None, "no read capability by default");
    assert_eq!(empty.write_filter(), None, "no write capability by default");
    assert!(!empty.permits_read(&Scope::Global));
    assert!(!empty.permits_write(&Scope::Global));
    assert!(!empty.allows_search(Strategy::Keyword));
    assert!(!empty.allows_register_strategy(&StrategyId::new("s").unwrap()));
    assert!(!empty.allows_register_kind(&KindId::new("k").unwrap()));
    assert!(!empty.allows_provide_tool(&ToolId::new("t").unwrap()));

    let mut granted = CapabilitySet::empty();
    assert!(granted.grant(Capability::ReadMemory(ScopeFilter::global())));
    assert!(!granted.grant(Capability::ReadMemory(ScopeFilter::global())));
    assert!(granted.permits_read(&Scope::Global));
    assert!(
        !granted.permits_read(&Scope::Private("agent-a".parse().unwrap())),
        "a global filter must not permit a private scope"
    );
    assert!(
        !granted.permits_write(&Scope::Global),
        "granting read must never imply write"
    );
}

#[test]
fn scope_filter_merges_by_union_and_never_by_wildcard() {
    let merged = ScopeFilter::from_kinds([ScopeKind::Global, ScopeKind::Private]);
    assert!(!merged.is_all());
    assert_eq!(merged.canonical_name(), "global+private");
    assert!(merged.permits(&Scope::Global));
    assert!(merged.permits(&Scope::Private("agent-a".parse().unwrap())));
    assert!(!merged.permits(&Scope::Shared(vec!["agent-a".parse().unwrap()])));

    let union = ScopeFilter::global().union(&ScopeFilter::private());
    assert_eq!(union, merged);
    let all = ScopeFilter::all();
    assert_eq!(all.canonical_name(), "all");
    assert!(ScopeFilter::parse("all").unwrap().is_all());
    assert!(ScopeFilter::parse("bogus").is_none());
    assert!(ScopeFilter::parse("all+global").is_none());
}

#[test]
fn capability_set_intersection_never_widens_the_request() {
    let request = CapabilitySet::from_iter_capabilities([
        Capability::ReadMemory(ScopeFilter::global()),
        Capability::ProvideTool(ToolId::new("search").unwrap()),
    ]);
    let operator = CapabilitySet::from_iter_capabilities([
        Capability::ReadMemory(ScopeFilter::all()),
        Capability::WriteMemory(ScopeFilter::all()),
        Capability::Search(Strategy::Hybrid),
    ]);
    let effective = request.intersect(&operator);
    assert_eq!(
        effective.len(),
        1,
        "only the requested ∩ granted capability survives"
    );
    assert!(effective.contains(&Capability::ReadMemory(ScopeFilter::global())));
    assert!(
        !effective.contains(&Capability::WriteMemory(ScopeFilter::all())),
        "an operator grant the plugin never requested must not be effective"
    );
    assert!(
        !effective.allows_provide_tool(&ToolId::new("search").unwrap()),
        "an operator grant the plugin never requested must stay denied"
    );
}

#[test]
fn registry_registration_is_inert_until_granted_and_intersects() {
    let manifest = ExtensionManifest::from_json(&manifest_json(
        r#"{"read_memory": "global"}, {"provide_tool": "cli"}"#,
    ))
    .unwrap();
    let id = manifest.id.clone();
    let mut registry = ExtensionRegistry::new();
    registry
        .register(manifest.clone())
        .expect("first registration succeeds");
    assert_eq!(registry.state(&id), Some(RegistrationState::Inert));
    assert!(
        registry.effective(&id).unwrap().is_empty(),
        "an inert registration grants nothing"
    );
    assert_eq!(
        registry.register(manifest.clone()),
        Err(ExtensionError::AlreadyRegistered {
            extension: id.clone()
        })
    );

    let operator = CapabilitySet::from_iter_capabilities([
        Capability::ReadMemory(ScopeFilter::all()),
        Capability::ProvideTool(ToolId::new("cli").unwrap()),
        Capability::WriteMemory(ScopeFilter::all()),
    ]);
    registry.grant(&id, &operator).expect("grant succeeds");
    assert_eq!(registry.state(&id), Some(RegistrationState::Granted));
    let effective = registry.effective(&id).unwrap();
    assert!(effective.contains(&Capability::ReadMemory(ScopeFilter::global())));
    assert!(effective.allows_provide_tool(&ToolId::new("cli").unwrap()));
    assert!(
        !effective.contains(&Capability::WriteMemory(ScopeFilter::all())),
        "grant never exceeds the manifest request"
    );

    registry.revoke(&id).expect("revoke succeeds");
    assert_eq!(registry.state(&id), Some(RegistrationState::Inert));
    assert!(registry.effective(&id).unwrap().is_empty());

    assert_eq!(
        registry
            .grant(&ExtensionId::new("ghost").unwrap(), &operator)
            .unwrap_err(),
        ExtensionError::NotRegistered {
            extension: ExtensionId::new("ghost").unwrap()
        }
    );
}

#[test]
fn abi_version_mismatch_is_refused_loudly() {
    let id = ExtensionId::new("example.strategy").unwrap();
    assert_eq!(check_abi_version(&id, ABI_VERSION), Ok(()));
    let error = check_abi_version(&id, ABI_VERSION + 7).expect_err("a mismatch must be refused");
    assert_eq!(
        error,
        ExtensionError::AbiVersionMismatch {
            extension: id.clone(),
            declared: ABI_VERSION + 7,
            expected: ABI_VERSION,
        }
    );
    let message = error.to_string();
    assert!(
        message.contains("ABI version mismatch")
            && message.contains(&format!("ABI {}", ABI_VERSION + 7))
            && message.contains(&format!("ABI {ABI_VERSION}"))
            && message.contains("refusing to load"),
        "the refusal must name both versions and refuse the load, got `{message}`"
    );
}

#[test]
fn extension_write_provenance_attributes_the_extension_id() {
    let id = ExtensionId::new("example.strategy").unwrap();
    let at = Timestamp::from_millis(1_700_000_000_000).unwrap();
    let clock = FixedClock::new(at);
    let provenance = extension_write_provenance(&id, clock.now()).expect("provenance builds");
    provenance
        .validate()
        .expect("attributed provenance is valid");

    assert_eq!(
        provenance.source.system, "extension",
        "the source system names the extension origin"
    );
    assert_eq!(
        provenance.source.original_key.as_deref(),
        Some("example.strategy"),
        "the source original_key carries the ExtensionId"
    );
    assert_eq!(provenance.contributions.len(), 1);
    let contribution = &provenance.contributions[0];
    assert_eq!(
        contribution.actor,
        extension_actor(&id).unwrap(),
        "the attributed actor is the extension identity"
    );
    assert_eq!(contribution.actor.as_str(), "extension:example.strategy");
    assert_eq!(
        contribution.at, at,
        "the injected clock supplies the instant"
    );
    assert_eq!(
        contribution.source.as_ref(),
        Some(&extension_source(&id).unwrap())
    );

    let other = ExtensionId::new("other.ext").unwrap();
    assert_ne!(
        extension_actor(&id).unwrap(),
        extension_actor(&other).unwrap(),
        "two extensions never share an attributed actor"
    );
    assert_eq!(
        extension_source(&id).unwrap().original_key.as_deref(),
        Some("example.strategy")
    );
}

#[test]
fn connector_and_kind_ids_are_validated_like_every_other_id() {
    assert!(ConnectorId::new("connector-a").is_ok());
    assert!(ConnectorId::new("").is_err());
    assert!(ConnectorId::new("line\nbreak").is_err());
    assert!(KindId::new("x".repeat(200)).is_err());
    assert!(ToolId::new("tool").is_ok());
    assert!(SemVer::parse("1.2.3").is_ok());
    assert!(SemVer::parse("1.2.3-beta").is_err());
}

#[test]
fn call_budget_is_global_and_stops_at_the_limit() {
    let budget = CallBudget::new(3);
    assert_eq!(budget.limit(), 3);
    assert_eq!(budget.remaining(), 3);
    assert!(budget.try_consume());
    assert!(budget.try_consume());
    assert!(budget.try_consume());
    assert_eq!(budget.used(), 3);
    assert_eq!(budget.remaining(), 0);
    assert!(
        !budget.try_consume(),
        "the budget refuses the call past its limit"
    );
    assert_eq!(
        budget.used(),
        3,
        "a refused consume does not increment the counter"
    );

    let none = CallBudget::new(0);
    assert!(!none.try_consume(), "a zero budget allows no host calls");
    assert_eq!(LimitKind::CallBudget.as_str(), "call_budget");
    assert_eq!(LimitKind::Memory.as_str(), "memory");
    assert_eq!(LimitKind::Fuel.as_str(), "fuel");
    assert_eq!(LimitKind::Epoch.as_str(), "epoch");
    assert_eq!(LimitKind::ResponseSize.as_str(), "response_size");
}
