//! Observability doctor diagnostics (FASE 8): local-only, export-disabled and
//! redaction-by-construction checks with no content and no secrets.

use rhizoma_observability::{DOCTOR_SCHEMA_ID, ObservabilityConfig, ObservabilityDoctorReport};

#[test]
fn default_config_doctor_report_is_ok_and_local_only() {
    let report = ObservabilityDoctorReport::from_config(&ObservabilityConfig::default());
    assert_eq!(report.schema, DOCTOR_SCHEMA_ID);
    assert!(report.ok);
    assert!(report.local_only);
    assert!(!report.export_enabled);
    assert_eq!(report.max_field_bytes, 512);
    assert_eq!(report.max_message_bytes, 2048);
    assert_eq!(report.redaction, "by-construction");
    assert_eq!(report.exporter, "none");
    assert_eq!(report.network, "none");
    assert!(report.checks.iter().all(|check| check.ok));
}

#[test]
fn doctor_checks_name_every_observability_invariant() {
    let report = ObservabilityDoctorReport::from_config(&ObservabilityConfig::default());
    for required in [
        "local_only",
        "export_disabled",
        "field_bound",
        "message_bound",
        "redaction",
        "exporter",
        "network",
    ] {
        let check = report
            .checks
            .iter()
            .find(|check| check.name == required)
            .unwrap_or_else(|| panic!("missing doctor check {required}"));
        assert!(check.ok, "{required}: {}", check.detail);
        assert!(!check.detail.is_empty());
    }
}

#[test]
fn doctor_report_reflects_an_enabled_exporter_and_non_local_config() {
    let export_config = ObservabilityConfig {
        export_enabled: true,
        ..ObservabilityConfig::default()
    };
    let report = ObservabilityDoctorReport::from_config(&export_config);
    assert!(!report.ok);
    assert!(report.export_enabled);
    let export_check = report
        .checks
        .iter()
        .find(|check| check.name == "export_disabled")
        .expect("export check");
    assert!(!export_check.ok);

    let non_local = ObservabilityConfig {
        local_only: false,
        ..ObservabilityConfig::default()
    };
    let report = ObservabilityDoctorReport::from_config(&non_local);
    assert!(!report.ok);
    assert!(!report.local_only);
    let local_check = report
        .checks
        .iter()
        .find(|check| check.name == "local_only")
        .expect("local check");
    assert!(!local_check.ok);

    let bad_bounds = ObservabilityConfig {
        max_field_bytes: 0,
        max_message_bytes: 2_000_000,
        ..ObservabilityConfig::default()
    };
    let report = ObservabilityDoctorReport::from_config(&bad_bounds);
    assert!(!report.ok);
    let field_check = report
        .checks
        .iter()
        .find(|check| check.name == "field_bound")
        .expect("field bound check");
    assert!(!field_check.ok);
    let message_check = report
        .checks
        .iter()
        .find(|check| check.name == "message_bound")
        .expect("message bound check");
    assert!(!message_check.ok);
}

#[test]
fn doctor_report_serializes_without_content_or_secret_fields() {
    let report = ObservabilityDoctorReport::from_config(&ObservabilityConfig::default());
    let json = serde_json::to_value(&report).expect("doctor report serializes");
    assert_eq!(json["schema"], DOCTOR_SCHEMA_ID);
    assert_eq!(json["ok"], true);
    assert_eq!(json["local_only"], true);
    assert_eq!(json["export_enabled"], false);
    assert_eq!(json["redaction"], "by-construction");
    assert_eq!(json["checks"].as_array().map(Vec::len), Some(7));

    let rendered = serde_json::to_string(&report).expect("doctor report serializes");
    for forbidden in [
        "\"content\"",
        "\"title\"",
        "\"token\"",
        "\"password\"",
        "\"secret\"",
    ] {
        assert!(
            !rendered.contains(forbidden),
            "doctor report has no {forbidden} key"
        );
    }
    assert!(report.disclosure.contains("no record content"));
    assert!(report.disclosure.contains("exporter"));
}

#[test]
fn exporter_and_network_checks_stay_honest_for_the_default_bounds() {
    let report = ObservabilityDoctorReport::from_config(&ObservabilityConfig::default());
    let exporter = report
        .checks
        .iter()
        .find(|check| check.name == "exporter")
        .expect("exporter check");
    assert!(exporter.ok);
    assert!(exporter.detail.contains("export_enabled=false"));
    let network = report
        .checks
        .iter()
        .find(|check| check.name == "network")
        .expect("network check");
    assert!(network.ok);
    assert!(network.detail.contains("local_only"));
    let redaction = report
        .checks
        .iter()
        .find(|check| check.name == "redaction")
        .expect("redaction check");
    assert!(redaction.ok);
    assert!(redaction.detail.contains("by construction"));
}
