//! Shared telemetry environment rules (T8 item 10): the retired Python
//! telemetry tool's contract strings and their effective readings, in one
//! place. The emission side (`rhizoma-retrieval`'s telemetry seam) and the
//! CLI readout (`rhizoma-cli`'s `usage paths`) both call these helpers, so
//! the enable/rule check can never drift between them. Behavior identical
//! to the two pre-consolidation copies.

/// Environment variable marking a test-mode process (the Python
/// `TEST_MODE_ENV` contract): when its value is `test` (trimmed,
/// case-insensitive), every emitted record is tagged as test.
pub const TEST_MODE_ENV: &str = "NAN_TELEMETRY_MODE";

/// Environment variable carrying the deterministic sample rate (the Python
/// `SAMPLE_ENV` contract): a float in `[0, 1]`; unset, blank or invalid
/// means 1.0 (keep every event).
pub const SAMPLE_ENV: &str = "NAN_TELEMETRY_SAMPLE";

/// The sample rate used when the environment carries none: keep everything.
const DEFAULT_SAMPLE_RATE: f64 = 1.0;

/// The effective test-mode reading of a raw `NAN_TELEMETRY_MODE` value:
/// trimmed, case-insensitive `test`; anything else is off.
pub fn test_mode_from_raw(raw: &str) -> bool {
    raw.trim().to_ascii_lowercase() == "test"
}

/// The effective sample rate of a raw `NAN_TELEMETRY_SAMPLE` value: unset,
/// blank, invalid or out-of-range (or non-finite) means 1.0 (keep every
/// event), exactly the Python `_sample_rate` rule.
pub fn sample_rate_from_raw(raw: &str) -> f64 {
    let rate = raw.trim().parse::<f64>().unwrap_or(DEFAULT_SAMPLE_RATE);
    if !rate.is_finite() || rate < 0.0 || rate > 1.0 {
        DEFAULT_SAMPLE_RATE
    } else {
        rate
    }
}

/// Whether events should be tagged `test` (the Python `is_test_mode`
/// contract): `NAN_TELEMETRY_MODE=test`, trimmed and case-insensitive. Read
/// at call time, never cached: the value is a per-process property.
pub fn is_test_mode() -> bool {
    std::env::var(TEST_MODE_ENV)
        .map(|value| test_mode_from_raw(&value))
        .unwrap_or(false)
}

/// The effective sample rate from `NAN_TELEMETRY_SAMPLE`: unset, blank,
/// invalid or out-of-range means 1.0 (keep every event), exactly the Python
/// `_sample_rate` rule. Read at call time, never cached.
pub fn sample_rate_from_env() -> f64 {
    std::env::var(SAMPLE_ENV)
        .map(|value| sample_rate_from_raw(&value))
        .unwrap_or(DEFAULT_SAMPLE_RATE)
}
