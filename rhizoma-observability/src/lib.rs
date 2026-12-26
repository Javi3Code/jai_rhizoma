//! `rhizoma-observability` — tracing/logging facade with redaction by construction.
//!
//! Zero internal dependencies (ADR-003): every crate may depend on it without
//! creating a hub cycle. No telemetry exporter and no network path exists in this
//! phase; content is redacted before it is stored or emitted. The durable usage
//! ledger ([`ledger`]) is opt-in and ships disabled.

#![forbid(unsafe_code)]

pub mod bench;
pub mod compact;
pub mod config;
mod dates;
pub mod doctor;
pub mod event;
pub mod ledger;
pub mod metrics;
pub mod redact;
pub mod sinks;
pub mod telemetry_env;
pub mod trace;

pub use bench::{
    BenchComparison, BenchDelta, BenchGroup, BenchGroupKind, BenchTarget, CountDelta,
    EpochBenchmark, LatencySummary, StageLatencyDelta, VersionBenchmark, bench_target,
    benchmark_epochs, benchmark_versions, compare_bench_groups, resolve_bench_target,
};
pub use compact::{
    COMPACT_SCHEMA_ID, CompactDay, compact_days, default_archive_path, now_ms, purge_compact_archives,
    write_compact_archive,
};
pub use config::{
    DEFAULT_MAX_FIELD_BYTES, DEFAULT_MAX_MESSAGE_BYTES, MAX_BOUND_BYTES, ObservabilityConfig,
    ObservabilityError, ObservabilityResult, ObserverHandle, truncate_utf8,
};
pub use doctor::{DOCTOR_DISCLOSURE, DOCTOR_SCHEMA_ID, DoctorCheck, ObservabilityDoctorReport};
pub use event::{Event, EventSink, Level, Observer};
pub use ledger::{
    DEFAULT_MAX_RAW_PAYLOAD_BYTES, EpochAggregate, EpochMeta, LEDGER_DISCLOSURE, LEDGER_SCHEMA_ID,
    LedgerConfig, LedgerError, LedgerRecord, LedgerResult, LedgerSnapshot, PruneReport, RecordKind,
    RecordOutcome, TombstoneAudit, UsageLedger, read_ledger,
};
pub use metrics::{
    DEFAULT_MAX_METRICS, METRICS_DISCLOSURE, METRICS_SCHEMA_ID, MetricsExport, MetricsRegistry,
    digest_hex,
};
pub use redact::{REDACTED, RedactionPolicy, SENSITIVE_KEY_TOKENS};
pub use sinks::{DEFAULT_IN_MEMORY_CAPACITY, InMemorySink, NoopSink, TracingSink};
pub use trace::{
    KEYWORD_ONLY_DISCLOSURE, MAX_TRACE_ID_BYTES, MAX_TRACE_SCORES, MAX_TRACE_STAGES,
    RetrievalTrace, SEMANTIC_DISCLOSURE, TRACE_SCHEMA_ID, TraceScore, TraceStage, TraceStageName,
};
