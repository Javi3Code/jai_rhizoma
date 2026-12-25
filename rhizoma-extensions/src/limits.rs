//! Resource limits and the global extension call budget (ADR-010, §2.14).
//!
//! Every extension runs under its own store and limits: a memory ceiling applied
//! by the Wasmtime resource limiter, a fuel budget and an epoch deadline per
//! invocation, a bounded response size and a *global* call budget shared by every
//! extension the host serves.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{ExtensionError, ExtensionResult};

/// Default memory ceiling of one sandboxed extension, in bytes.
pub const DEFAULT_MEMORY_BYTES: usize = 16 * 1024 * 1024;
/// Smallest accepted memory ceiling (one WebAssembly page).
pub const MIN_MEMORY_BYTES: usize = 64 * 1024;
/// Largest accepted memory ceiling.
pub const MAX_MEMORY_BYTES: usize = 256 * 1024 * 1024;
/// Default fuel budget of one invocation.
pub const DEFAULT_FUEL: u64 = 1_000_000;
/// Default epoch deadline of one invocation, in engine ticks.
pub const DEFAULT_EPOCH_DEADLINE: u64 = 50;
/// Default response-size ceiling, in bytes.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024;
/// Largest accepted response-size ceiling.
pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Which limit stopped the extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitKind {
    /// Per-invocation fuel exhausted.
    Fuel,
    /// Memory ceiling exceeded.
    Memory,
    /// Epoch deadline exceeded with cancellation.
    Epoch,
    /// Global extension call budget exhausted.
    CallBudget,
    /// Response size ceiling exceeded.
    ResponseSize,
}

impl LimitKind {
    /// Closed name of the limit.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fuel => "fuel",
            Self::Memory => "memory",
            Self::Epoch => "epoch",
            Self::CallBudget => "call_budget",
            Self::ResponseSize => "response_size",
        }
    }
}

impl fmt::Display for LimitKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Resource limits declared in an extension manifest and enforced by the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceLimits {
    /// Linear-memory ceiling in bytes.
    #[serde(default = "default_memory_bytes")]
    pub memory_bytes: usize,
    /// Fuel budget per invocation.
    #[serde(default = "default_fuel")]
    pub fuel: u64,
    /// Epoch deadline per invocation, in engine ticks.
    #[serde(default = "default_epoch_deadline")]
    pub epoch_deadline: u64,
    /// Response-size ceiling in bytes (paged reads, guest result, write payload).
    #[serde(default = "default_max_response_bytes")]
    pub max_response_bytes: usize,
}

const fn default_memory_bytes() -> usize {
    DEFAULT_MEMORY_BYTES
}

const fn default_fuel() -> u64 {
    DEFAULT_FUEL
}

const fn default_epoch_deadline() -> u64 {
    DEFAULT_EPOCH_DEADLINE
}

const fn default_max_response_bytes() -> usize {
    DEFAULT_MAX_RESPONSE_BYTES
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            memory_bytes: DEFAULT_MEMORY_BYTES,
            fuel: DEFAULT_FUEL,
            epoch_deadline: DEFAULT_EPOCH_DEADLINE,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }
}

impl ResourceLimits {
    /// Rejects limits that could never bound a sandbox (zero fuel, no memory, no
    /// deadline, absurd ceilings).
    pub fn validate(&self) -> ExtensionResult<()> {
        let refuse = |reason: String| Err(ExtensionError::InvalidManifest(reason));
        if self.memory_bytes < MIN_MEMORY_BYTES || self.memory_bytes > MAX_MEMORY_BYTES {
            return refuse(format!(
                "limits.memory_bytes must be within [{MIN_MEMORY_BYTES}, {MAX_MEMORY_BYTES}], got {}",
                self.memory_bytes
            ));
        }
        if self.fuel == 0 {
            return refuse("limits.fuel must be greater than zero".to_string());
        }
        if self.epoch_deadline == 0 {
            return refuse("limits.epoch_deadline must be greater than zero".to_string());
        }
        if self.max_response_bytes == 0 || self.max_response_bytes > MAX_RESPONSE_BYTES {
            return refuse(format!(
                "limits.max_response_bytes must be within [1, {MAX_RESPONSE_BYTES}], got {}",
                self.max_response_bytes
            ));
        }
        Ok(())
    }
}

/// The global extension call budget: every extension→host call the host serves
/// consumes one unit, across every extension instance, from a single counter.
#[derive(Debug)]
pub struct CallBudget {
    limit: u64,
    used: AtomicU64,
}

impl CallBudget {
    /// Creates a budget of `limit` host calls.
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            used: AtomicU64::new(0),
        }
    }

    /// Total number of host calls allowed by this budget.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Host calls consumed so far.
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::SeqCst)
    }

    /// Remaining host calls, saturating at zero.
    pub fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.used())
    }

    /// Consumes one unit; returns `false` when the budget is exhausted.
    pub fn try_consume(&self) -> bool {
        let mut used = self.used.load(Ordering::SeqCst);
        loop {
            if used >= self.limit {
                return false;
            }
            match self.used.compare_exchange_weak(
                used,
                used + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(current) => used = current,
            }
        }
    }
}
