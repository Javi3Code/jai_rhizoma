//! Resource-limit tests of the Wasmtime component sandbox (ADR-010, §2.14).
//!
//! A plugin that tries to exceed its limits is stopped: fuel exhaustion, memory
//! ceiling, epoch deadline with cancellation, the per-request response ceiling and
//! the global extension call budget. Every fixture is a real component compiled
//! in-test from WAT text.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rhizoma_extensions::fixtures;
use rhizoma_extensions::{
    AuditDecision, CallBudget, Capability, CapabilitySet, ExtensionError, ExtensionHost,
    ExtensionManifest, LimitKind, ResourceLimits, SandboxHost, ScopeFilter,
};

fn host_with_budget(
    budget_limit: u64,
) -> (
    SandboxHost,
    Arc<Mutex<common::RecordingBackend>>,
    Arc<CallBudget>,
) {
    let (handle, backend) = common::backend_pair();
    let budget = Arc::new(CallBudget::new(budget_limit));
    let host = SandboxHost::new(backend, Arc::clone(&budget), common::fixed_clock())
        .expect("the sandbox host builds an engine");
    (host, handle, budget)
}

fn register_and_grant(host: &SandboxHost, manifest: &ExtensionManifest) {
    host.register(manifest.clone())
        .expect("registration succeeds");
    host.grant(
        &manifest.id,
        &CapabilitySet::from_iter_capabilities([
            Capability::ReadMemory(ScopeFilter::all()),
            Capability::WriteMemory(ScopeFilter::all()),
        ]),
    )
    .expect("grant succeeds");
}

fn reader_writer_manifest(id: &str, limits: ResourceLimits) -> ExtensionManifest {
    common::manifest(
        id,
        [
            Capability::ReadMemory(ScopeFilter::global()),
            Capability::WriteMemory(ScopeFilter::global()),
        ],
        limits,
    )
}

#[test]
fn over_fuel_extension_is_stopped() {
    let (host, _backend, _budget) = host_with_budget(100);
    let limits = ResourceLimits {
        fuel: 10_000,
        epoch_deadline: 1_000_000,
        ..ResourceLimits::default()
    };
    let manifest = common::manifest("ext.spinner", [], limits);
    let mut loaded = host
        .load(&manifest, fixtures::looper().as_bytes())
        .expect("the looping component loads");
    let error = loaded.run().expect_err("an over-fuel extension is stopped");
    assert_eq!(
        error,
        ExtensionError::LimitExceeded {
            extension: manifest.id.clone(),
            limit: LimitKind::Fuel,
        }
    );
    assert!(
        error.to_string().contains("fuel"),
        "the error names the limit: {error}"
    );
}

#[test]
fn over_memory_extension_is_stopped() {
    let (host, backend, _budget) = host_with_budget(100);
    let limits = ResourceLimits {
        memory_bytes: rhizoma_extensions::MIN_MEMORY_BYTES,
        ..ResourceLimits::default()
    };
    let manifest = common::manifest("ext.grower", [], limits);
    let mut loaded = host
        .load(&manifest, fixtures::memory_grower().as_bytes())
        .expect("the growing component loads");
    let error = loaded
        .run()
        .expect_err("an over-memory extension is stopped");
    assert_eq!(
        error,
        ExtensionError::LimitExceeded {
            extension: manifest.id.clone(),
            limit: LimitKind::Memory,
        }
    );
    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(
        guard.reads.is_empty() && guard.writes.is_empty(),
        "the stopped extension reached no backend state"
    );
}

#[test]
fn over_epoch_extension_is_stopped() {
    let (host, _backend, _budget) = host_with_budget(100);
    let limits = ResourceLimits {
        // Plenty of fuel so the deadline, not the fuel, is what stops the spin.
        fuel: 10_000_000_000_000,
        epoch_deadline: 1,
        ..ResourceLimits::default()
    };
    let manifest = common::manifest("ext.epoch", [], limits);
    let mut loaded = host
        .load(&manifest, fixtures::looper().as_bytes())
        .expect("the looping component loads");

    let engine = host.engine().clone();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let ticker = std::thread::spawn(move || {
        for _ in 0..2_000 {
            if stop_flag.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            engine.increment_epoch();
        }
    });
    let error = loaded
        .run()
        .expect_err("the epoch deadline stops the extension");
    stop.store(true, Ordering::SeqCst);
    ticker.join().expect("the epoch ticker thread ends cleanly");

    assert_eq!(
        error,
        ExtensionError::LimitExceeded {
            extension: manifest.id.clone(),
            limit: LimitKind::Epoch,
        }
    );
}

#[test]
fn global_call_budget_stops_every_extension() {
    let (host, backend, budget) = host_with_budget(1);
    let manifest = reader_writer_manifest("ext.budget.one", ResourceLimits::default());
    register_and_grant(&host, &manifest);
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("component loads");
    let error = loaded
        .run()
        .expect_err("the second host call is stopped by the exhausted budget");
    assert_eq!(
        error,
        ExtensionError::LimitExceeded {
            extension: manifest.id.clone(),
            limit: LimitKind::CallBudget,
        }
    );
    assert_eq!(
        budget.used(),
        1,
        "the refused call does not increment the counter"
    );
    {
        let guard = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(
            guard.reads.len(),
            1,
            "exactly one host call reached the backend"
        );
        assert!(
            guard.writes.is_empty(),
            "the budget stopped the write before the backend"
        );
    }

    // The budget is global: another extension gets no host call either.
    let second = reader_writer_manifest("ext.budget.two", ResourceLimits::default());
    register_and_grant(&host, &second);
    let mut second_loaded = host
        .load(&second, fixtures::reader_writer().as_bytes())
        .expect("second component loads");
    let error = second_loaded
        .run()
        .expect_err("the global budget blocks every extension");
    assert_eq!(
        error,
        ExtensionError::LimitExceeded {
            extension: second.id.clone(),
            limit: LimitKind::CallBudget,
        }
    );
    assert_eq!(budget.used(), 1);
    assert_eq!(budget.remaining(), 0);
    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(
        guard.reads.len(),
        1,
        "the second extension reached no backend state"
    );
}

#[test]
fn oversized_page_request_is_refused_before_the_backend() {
    let (host, backend, _budget) = host_with_budget(100);
    let manifest = reader_writer_manifest(
        "ext.tinyresponse",
        ResourceLimits {
            max_response_bytes: 8,
            ..ResourceLimits::default()
        },
    );
    register_and_grant(&host, &manifest);
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("component loads");
    let error = loaded
        .run()
        .expect_err("a page above the response ceiling is refused");
    assert_eq!(
        error,
        ExtensionError::LimitExceeded {
            extension: manifest.id.clone(),
            limit: LimitKind::ResponseSize,
        }
    );
    let guard = backend
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(
        guard.reads.is_empty(),
        "the oversized read never reached the backend"
    );
    assert!(
        guard.writes.is_empty(),
        "the oversized write never reached the backend"
    );
}

#[test]
fn denials_are_audited_as_denied_not_as_limited() {
    let (host, _backend, _budget) = host_with_budget(100);
    let manifest = common::manifest(
        "ext.audited",
        [Capability::ReadMemory(ScopeFilter::global())],
        ResourceLimits::default(),
    );
    let mut loaded = host
        .load(&manifest, fixtures::reader_writer().as_bytes())
        .expect("component loads");
    let report = loaded.run().expect("run succeeds");
    assert_eq!(report.audit.len(), 2);
    assert!(matches!(report.audit[0].decision, AuditDecision::Denied(_)));
    assert!(matches!(report.audit[1].decision, AuditDecision::Denied(_)));
}

#[test]
fn managed_epochs_interrupt_a_guest_without_an_external_clock() {
    let (host, _, _) = host_with_budget(100);
    let limits = ResourceLimits {
        fuel: 1_000_000_000,
        epoch_deadline: 1,
        ..ResourceLimits::default()
    };
    let manifest = common::manifest("ext.managed", [], limits);
    let mut loaded = host.load(&manifest, fixtures::looper().as_bytes()).unwrap();
    let _ticker = host
        .start_epoch_ticker(std::time::Duration::from_millis(5))
        .unwrap();
    assert_eq!(
        loaded.run().unwrap_err(),
        ExtensionError::LimitExceeded {
            extension: manifest.id,
            limit: LimitKind::Epoch,
        }
    );
}

#[test]
fn managed_epoch_clock_is_exclusive_interruptible_and_restartable() {
    use std::time::{Duration, Instant};
    let (host, _, _) = host_with_budget(100);
    assert!(host.start_epoch_ticker(Duration::ZERO).is_err());
    let interval = Duration::from_secs(10);
    let ticker = host.start_epoch_ticker(interval).unwrap();
    assert!(host.start_epoch_ticker(interval).is_err());
    let before = Instant::now();
    drop(ticker);
    assert!(before.elapsed() < Duration::from_secs(3));
    let _replacement = host.start_epoch_ticker(interval).unwrap();
}
