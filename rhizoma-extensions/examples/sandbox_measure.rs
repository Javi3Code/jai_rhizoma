//! Measurement harness for the FASE 6 T2 extension sandbox (ADR-010, §2.14).
//!
//! Run with `cargo run -p rhizoma-extensions --features sandbox --release --example sandbox_measure`
//! (or without `--release`; the numbers in `docs/extensions/sandbox.md` state the
//! profile that produced them).
//!
//! It measures, honestly and reproducibly on this machine:
//! - Wasmtime **cold start**: engine build, then component compile + instantiate;
//! - **per-call overhead**: a full `Loaded::run` on a no-host-call guest and on a
//!   guest that performs one allowed host call;
//! - the **memory ceiling** of a sandboxed extension: the manifest ceiling is
//!   enforced (a grow past it is denied) and the host-process RSS growth per
//!   loaded instance is reported.
//!
//! Every number is printed as `key=value` lines so the run is auditable.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use rhizoma_domain::{Clock, FixedClock, Timestamp};
use rhizoma_extensions::fixtures;
use rhizoma_extensions::{
    ABI_VERSION, CallBudget, Capability, CapabilitySet, ConnectorId, ExtensionBackend,
    ExtensionHost, ExtensionId, ExtensionManifest, KindId, LimitKind, ReadPageRequest,
    ResourceLimits, SandboxHost, ScopeFilter, SemVer, SharedBackend, StrategyId, ToolId,
    WriteRecordRequest,
};

const LOAD_SAMPLES: usize = 20;
const CALL_SAMPLES: usize = 500;
const INSTANCE_SAMPLES: usize = 40;

struct NullBackend;

impl ExtensionBackend for NullBackend {
    fn read_page(&mut self, request: ReadPageRequest<'_>) -> Result<Vec<u8>, String> {
        Ok(vec![b'p'; request.len as usize])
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

fn clock() -> Arc<dyn Clock> {
    Arc::new(FixedClock::new(
        Timestamp::from_millis(1_700_000_000_000).expect("timestamp in range"),
    ))
}

fn host() -> SandboxHost {
    let backend: SharedBackend = Arc::new(Mutex::new(NullBackend));
    SandboxHost::new(backend, Arc::new(CallBudget::new(1_000_000_000)), clock())
        .expect("the sandbox host builds an engine")
}

fn manifest(id: &str, requested: &[Capability], limits: ResourceLimits) -> ExtensionManifest {
    ExtensionManifest::new(
        ExtensionId::new(id).expect("valid measurement id"),
        SemVer::new(1, 0, 0),
        ABI_VERSION,
        CapabilitySet::from_iter_capabilities(requested.iter().cloned()),
        limits,
    )
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index]
}

/// Current process resident set size in KiB, when the platform can report it.
fn process_rss_kib() -> Option<u64> {
    let pid = std::process::id().to_string();
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
}

fn main() {
    // 1. Cold start: engine build, then compile + instantiate.
    let engine_start = Instant::now();
    let host = host();
    let engine_ms = engine_start.elapsed().as_secs_f64() * 1000.0;
    println!("engine_cold_start_ms={engine_ms:.3}");

    let wat = fixtures::ok_only();
    let mut load_ms: Vec<f64> = Vec::new();
    for index in 0..LOAD_SAMPLES {
        let manifest = manifest(
            &format!("measure.load.{index}"),
            &[],
            ResourceLimits::default(),
        );
        let start = Instant::now();
        let loaded = host
            .load(&manifest, wat.as_bytes())
            .expect("the fixture component loads");
        load_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        drop(loaded);
    }
    load_ms.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    println!(
        "component_load_cold_start_ms_median={:.3}",
        percentile(&load_ms, 0.5)
    );
    println!(
        "component_load_cold_start_ms_p95={:.3}",
        percentile(&load_ms, 0.95)
    );
    println!("component_load_samples={LOAD_SAMPLES}");

    // 2. Per-call overhead: no host call, then one allowed host call.
    let ok_manifest = manifest("measure.ok", &[], ResourceLimits::default());
    let mut ok_loaded = host
        .load(&ok_manifest, fixtures::ok_only().as_bytes())
        .expect("fixture loads");
    let mut call_us: Vec<f64> = Vec::new();
    for _ in 0..CALL_SAMPLES {
        let start = Instant::now();
        let report = ok_loaded.run().expect("a no-op guest runs");
        assert_eq!(report.outcome.as_deref(), Ok("done"));
        call_us.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    call_us.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    println!(
        "per_call_overhead_no_host_call_us_median={:.3}",
        percentile(&call_us, 0.5)
    );
    println!(
        "per_call_overhead_no_host_call_us_p95={:.3}",
        percentile(&call_us, 0.95)
    );

    let rw_manifest = manifest(
        "measure.rw",
        &[
            Capability::ReadMemory(ScopeFilter::global()),
            Capability::WriteMemory(ScopeFilter::global()),
        ],
        ResourceLimits::default(),
    );
    host.register(rw_manifest.clone()).expect("registration");
    host.grant(
        &rw_manifest.id,
        &CapabilitySet::from_iter_capabilities([
            Capability::ReadMemory(ScopeFilter::all()),
            Capability::WriteMemory(ScopeFilter::all()),
        ]),
    )
    .expect("grant");
    let mut rw_loaded = host
        .load(&rw_manifest, fixtures::reader_writer().as_bytes())
        .expect("fixture loads");
    let mut rw_us: Vec<f64> = Vec::new();
    for _ in 0..CALL_SAMPLES {
        let start = Instant::now();
        let report = rw_loaded.run().expect("a granted guest runs");
        assert_eq!(report.outcome.as_deref(), Ok("done"));
        rw_us.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    rw_us.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    println!(
        "per_call_overhead_two_host_calls_us_median={:.3}",
        percentile(&rw_us, 0.5)
    );
    println!(
        "per_call_overhead_two_host_calls_us_p95={:.3}",
        percentile(&rw_us, 0.95)
    );
    println!("per_call_samples={CALL_SAMPLES}");

    // 3. Memory ceiling: a grow past the manifest ceiling is refused, and the
    //    host-process RSS growth per loaded instance is reported.
    let ceiling = ResourceLimits {
        memory_bytes: rhizoma_extensions::MIN_MEMORY_BYTES,
        ..ResourceLimits::default()
    };
    let grow_manifest = manifest("measure.grow", &[], ceiling.clone());
    let mut grow_loaded = host
        .load(&grow_manifest, fixtures::memory_grower().as_bytes())
        .expect("fixture loads");
    let outcome = grow_loaded.run();
    let denied = matches!(
        outcome,
        Err(rhizoma_extensions::ExtensionError::LimitExceeded {
            limit: LimitKind::Memory,
            ..
        })
    );
    println!("memory_ceiling_bytes={}", ceiling.memory_bytes);
    println!("memory_grow_past_ceiling_refused={denied}");

    let rss_before = process_rss_kib();
    let mut instances = Vec::with_capacity(INSTANCE_SAMPLES);
    for index in 0..INSTANCE_SAMPLES {
        let manifest = manifest(
            &format!("measure.instance.{index}"),
            &[],
            ResourceLimits {
                memory_bytes: ceiling.memory_bytes,
                ..ResourceLimits::default()
            },
        );
        instances.push(
            host.load(&manifest, wat.as_bytes())
                .expect("fixture instance loads"),
        );
    }
    let rss_after = process_rss_kib();
    match (rss_before, rss_after) {
        (Some(before), Some(after)) => {
            let delta = after.saturating_sub(before);
            println!("host_rss_before_instances_kib={before}");
            println!("host_rss_after_instances_kib={after}");
            println!(
                "host_rss_delta_per_instance_kib={:.3}",
                delta as f64 / INSTANCE_SAMPLES as f64
            );
        }
        _ => println!("host_rss_delta_per_instance_kib=unavailable"),
    }
    println!("instance_samples={INSTANCE_SAMPLES}");
    drop(instances);
}
