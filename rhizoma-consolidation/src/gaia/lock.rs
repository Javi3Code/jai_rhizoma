//! The single-flight run lock (`run.lock`).
//!
//! Acquisition is an atomic exclusive create (`O_CREAT|O_EXCL`, mode `0600`),
//! so two concurrent runs can never both win a check-then-write race. A stale
//! lock — TTL expired, owning PID gone, or a corrupt shape — is reclaimed and
//! the exclusive create retried within a bounded attempt budget; a fresh lock
//! with a live PID is held and the refusal is
//! [`GaiaError::Lock`]. Releasing never removes a lock this process does not
//! own.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::gaia::config::GaiaConfig;
use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::instant::{iso_utc, parse_instant};
use crate::gaia::layout::GaiaLayout;

/// The bounded retry budget of the exclusive create: a stale reclaim may race
/// another process; after the budget the single-flight refusal stands.
const LOCK_ACQUIRE_ATTEMPTS: usize = 3;

/// The lock file payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockPayload {
    /// Process holding the lock.
    pub pid: u32,
    /// Instant the lock was taken (POSIX milliseconds).
    pub started_at: i64,
    /// TTL in seconds.
    pub ttl: u64,
}

/// The observed lock state reported by `status()`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LockStatus {
    /// Whether a lock file exists.
    pub held: bool,
    /// Owning PID when the payload is readable.
    pub pid: Option<u32>,
    /// ISO-8601 instant the holder started at.
    pub started_at: Option<String>,
    /// Whether the lock is stale (TTL expired, PID gone or corrupt payload).
    pub stale: bool,
}

/// RAII token of an acquired single-flight lock; dropping it releases a lock
/// this process owns and leaves a foreign lock untouched.
#[derive(Debug)]
pub struct LockToken {
    layout: GaiaLayout,
    released: bool,
}

impl LockToken {
    /// Releases the lock explicitly; a foreign lock is never removed.
    pub fn release(mut self) -> GaiaResult<()> {
        self.released = true;
        release_lock(&self.layout)
    }
}

impl Drop for LockToken {
    fn drop(&mut self) {
        if !self.released {
            let _ = release_lock(&self.layout);
        }
    }
}

/// Acquires the single-flight lock, reclaiming a stale one.
pub fn acquire_lock(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    now_ms: i64,
) -> GaiaResult<LockToken> {
    let root = layout.root();
    std::fs::create_dir_all(root).map_err(|error| GaiaError::io(root, &error))?;
    let payload = LockPayload {
        pid: std::process::id(),
        started_at: now_ms,
        ttl: config.lock_ttl_seconds,
    };
    let bytes = serde_json::to_vec(&payload)
        .map_err(|error| GaiaError::lock(format!("gaia run lock payload: {error}")))?;
    layout.reserve(config, bytes.len() as u64, "run lock")?;
    let lock_file = layout.lock_file();
    for _ in 0..LOCK_ACQUIRE_ATTEMPTS {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&lock_file) {
            Ok(mut file) => {
                if let Err(error) = file.write_all(&bytes) {
                    let _ = std::fs::remove_file(&lock_file);
                    return Err(GaiaError::io(&lock_file, &error));
                }
                return Ok(LockToken {
                    layout: layout.clone(),
                    released: false,
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                reclaim_stale_lock(layout, config, now_ms)?;
            }
            Err(error) => return Err(GaiaError::io(&lock_file, &error)),
        }
    }
    Err(GaiaError::lock(
        "gaia run lock could not be acquired; single-flight refuses overlapping runs",
    ))
}

/// Unlinks the lock when it is stale; refuses when a live run holds it.
fn reclaim_stale_lock(layout: &GaiaLayout, config: &GaiaConfig, now_ms: i64) -> GaiaResult<()> {
    let lock_file = layout.lock_file();
    let payload = GaiaLayout::read_text_if_present(&lock_file)?
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    if let Some(serde_json::Value::Object(object)) = payload {
        let started = object.get("started_at").and_then(parse_instant);
        let ttl_ms = object
            .get("ttl")
            .and_then(serde_json::Value::as_u64)
            .filter(|ttl| *ttl > 0)
            .unwrap_or(config.lock_ttl_seconds)
            .saturating_mul(1_000);
        let fresh = started.is_some_and(|started| now_ms.saturating_sub(started) < ttl_ms as i64);
        let pid = object
            .get("pid")
            .and_then(serde_json::Value::as_u64)
            .and_then(|pid| u32::try_from(pid).ok())
            .unwrap_or(0);
        if fresh && pid_alive(pid) {
            return Err(GaiaError::lock(format!(
                "gaia run lock is held by pid {pid}; single-flight refuses overlapping runs"
            )));
        }
    }
    GaiaLayout::remove_file_if_present(&lock_file)
}

/// Releases the lock when this process owns it; a foreign lock survives.
pub fn release_lock(layout: &GaiaLayout) -> GaiaResult<()> {
    let lock_file = layout.lock_file();
    if !lock_file.is_file() {
        return Ok(());
    }
    let owned = GaiaLayout::read_text_if_present(&lock_file)?
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|payload| {
            payload
                .get("pid")
                .and_then(serde_json::Value::as_u64)
                .and_then(|pid| u32::try_from(pid).ok())
        })
        .is_some_and(|pid| pid == std::process::id());
    if owned {
        GaiaLayout::remove_file_if_present(&lock_file)?;
    }
    Ok(())
}

/// The observed lock state of the state directory.
#[must_use]
pub fn lock_status(layout: &GaiaLayout, config: &GaiaConfig, now_ms: i64) -> LockStatus {
    let lock_file = layout.lock_file();
    if !lock_file.is_file() {
        return LockStatus::default();
    }
    let Ok(Some(text)) = GaiaLayout::read_text_if_present(&lock_file) else {
        return LockStatus {
            held: true,
            pid: None,
            started_at: None,
            stale: true,
        };
    };
    let Ok(serde_json::Value::Object(object)) = serde_json::from_str::<serde_json::Value>(&text)
    else {
        return LockStatus {
            held: true,
            pid: None,
            started_at: None,
            stale: true,
        };
    };
    let started = object.get("started_at").and_then(parse_instant);
    let ttl_ms = object
        .get("ttl")
        .and_then(serde_json::Value::as_u64)
        .filter(|ttl| *ttl > 0)
        .unwrap_or(config.lock_ttl_seconds)
        .saturating_mul(1_000);
    let pid = object
        .get("pid")
        .and_then(serde_json::Value::as_u64)
        .and_then(|pid| u32::try_from(pid).ok());
    let fresh = started.is_some_and(|started| now_ms.saturating_sub(started) < ttl_ms as i64);
    LockStatus {
        held: true,
        pid,
        started_at: started.map(iso_utc),
        stale: !(fresh && pid.is_some_and(pid_alive)),
    }
}

/// Whether `pid` names a live process (a read-only `kill -0` probe; never a
/// signal delivery). An unprobeable PID is treated as alive so single-flight
/// fails closed.
#[must_use]
pub fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    Command::new("kill")
        .arg("-0")
        .arg(pid.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Writes a foreign lock payload for tests and diagnostics.
pub fn write_lock_payload(path: &Path, payload: &LockPayload) -> GaiaResult<()> {
    let text = serde_json::to_string(payload)
        .map_err(|error| GaiaError::lock(format!("gaia lock payload: {error}")))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| GaiaError::io(parent, &error))?;
    }
    std::fs::write(path, text).map_err(|error| GaiaError::io(path, &error))
}
