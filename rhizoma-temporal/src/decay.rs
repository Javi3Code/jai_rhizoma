//! Exponential recency/forgetting factor (ADR-005, section 6.3 knobs).
//!
//! Pure and clock-injected: the caller passes the reference instant and the
//! current instant (or an explicit age), so results are deterministic and
//! byte-reproducible (ADR-003 rule 3). Output is bounded to `[0.0, 1.0]`.

/// Default half-life used by retrieval ranking (30 days, matching the audited
/// `DEFAULT_HALF_LIFE_DAYS = 30.0`).
pub const DEFAULT_HALF_LIFE_MS: i64 = 30 * 24 * 60 * 60 * 1_000;

/// Exponential factor `0.5^(age / half_life)` bounded to `[0.0, 1.0]`.
///
/// - `age_ms <= 0` (future-dated evidence) is clamped to no decay (`1.0`).
/// - `half_life_ms <= 0` forgets any positive age (`0.0`).
pub fn decay_factor(age_ms: i64, half_life_ms: i64) -> f64 {
    if age_ms <= 0 {
        return 1.0;
    }
    if half_life_ms <= 0 {
        return 0.0;
    }
    let exponent = age_ms as f64 / half_life_ms as f64;
    let factor = 0.5_f64.powf(exponent);
    if factor.is_finite() {
        factor.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Decayed importance from an explicit age in milliseconds.
///
/// `importance` is clamped into `[0.0, 1.0]`; non-finite importance yields
/// `0.0`. The result is bounded to `[0.0, 1.0]`.
pub fn decay_by_age(importance: f64, age_ms: i64, half_life_ms: i64) -> f64 {
    if !importance.is_finite() {
        return 0.0;
    }
    let importance = importance.clamp(0.0, 1.0);
    (importance * decay_factor(age_ms, half_life_ms)).clamp(0.0, 1.0)
}

/// Decayed importance of a fact whose reference instant is `age_ms` (Unix
/// milliseconds) evaluated at the injected clock instant `now_ms`.
///
/// The effective age is `now_ms - age_ms`, clamped to zero so future-dated
/// facts never receive a boost above their base importance. Use
/// [`decay_by_age`] when an already-computed age is available.
pub fn decay(importance: f64, age_ms: i64, half_life_ms: i64, now_ms: i64) -> f64 {
    let elapsed = now_ms.saturating_sub(age_ms);
    decay_by_age(importance, elapsed, half_life_ms)
}
