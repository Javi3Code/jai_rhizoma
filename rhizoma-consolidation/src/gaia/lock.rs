//! The single-flight run lock (`run.lock`).
//!
//! Acquisition is an atomic exclusive publication (`O_CREAT|O_EXCL` semantics,
//! mode `0600`): the payload is written completely to a private staging file
//! and hard-linked into `run.lock`, so a contender never observes an empty or
//! half-written lock and two concurrent runs can never both win. Stale-lock
//! reclamation is serialized through an exclusive claim marker: the claim
//! holder re-reads the lock, removes it only when still stale, and publishes
//! its own lock before releasing the claim. A fresh lock with a live PID is
//! held and the refusal is [`GaiaError::Lock`]. Releasing never removes a lock
//! this process does not own.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::gaia::config::GaiaConfig;
use crate::gaia::error::{GaiaError, GaiaResult};
use crate::gaia::instant::{iso_utc, parse_instant};
use crate::gaia::layout::GaiaLayout;

/// The bounded retry budget of the exclusive publish: a stale reclaim may race
/// another process; after the budget the single-flight refusal stands.
const LOCK_ACQUIRE_ATTEMPTS: usize = 3;

/// The private claim marker that serializes stale-lock reclamation.
const LOCK_CLAIM_FILE: &str = ".run.lock.claim";

/// The bounded retry budget for finding a free private staging name.
const STAGING_NAME_ATTEMPTS: usize = 32;

static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Removes a private staging file or claim marker on every exit path.
struct CleanupPath {
    path: PathBuf,
}

impl Drop for CleanupPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

enum LockObservation {
    Missing,
    Live(u32),
    Stale,
}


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
    // Publish only a fully-written owner-only payload: the hard link is the
    // atomic exclusive create, so no contender can ever see a partial lock.
    let staged = stage_lock_payload(root, &bytes)?;
    let lock_file = layout.lock_file();
    let claim_file = root.join(LOCK_CLAIM_FILE);
    for _ in 0..LOCK_ACQUIRE_ATTEMPTS {
        if claim_file
            .try_exists()
            .map_err(|error| GaiaError::io(&claim_file, &error))?
        {
            return Err(GaiaError::lock(
                "gaia run lock reclaim is in progress; single-flight refuses overlapping runs",
            ));
        }
        match std::fs::hard_link(&staged.path, &lock_file) {
            Ok(()) => {
                return Ok(LockToken {
                    layout: layout.clone(),
                    released: false,
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                match observe_lock(layout, config, now_ms)? {
                    LockObservation::Live(pid) => {
                        return Err(GaiaError::lock(format!(
                            "gaia run lock is held by pid {pid}; single-flight refuses \
                             overlapping runs"
                        )));
                    }
                    LockObservation::Missing | LockObservation::Stale => {
                        match reclaim_and_publish(
                            layout,
                            config,
                            now_ms,
                            &staged.path,
                            &claim_file,
                        )? {
                            ReclaimOutcome::Published => {
                                return Ok(LockToken {
                                    layout: layout.clone(),
                                    released: false,
                                });
                            }
                            ReclaimOutcome::Contended => {}
                        }
                    }
                }
            }
            Err(error) => return Err(GaiaError::io(&lock_file, &error)),
        }
    }
    Err(GaiaError::lock(
        "gaia run lock could not be acquired; single-flight refuses overlapping runs",
    ))
}

/// Writes the complete lock payload to a private sibling staging file.
fn stage_lock_payload(root: &Path, bytes: &[u8]) -> GaiaResult<CleanupPath> {
    for _ in 0..STAGING_NAME_ATTEMPTS {
        let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = root.join(format!(
            ".run.lock.{}.{sequence}.tmp",
            std::process::id()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(mut file) => {
                let cleanup = CleanupPath { path: path.clone() };
                if let Err(error) = file.write_all(bytes) {
                    return Err(GaiaError::io(&path, &error));
                }
                drop(file);
                return Ok(cleanup);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(GaiaError::io(&path, &error)),
        }
    }
    Err(GaiaError::lock(
        "gaia run lock staging name could not be created; refusing the overlapping run",
    ))
}

/// Observes the current lock payload without modifying it.
fn observe_lock(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    now_ms: i64,
) -> GaiaResult<LockObservation> {
    let lock_file = layout.lock_file();
    let Some(text) = GaiaLayout::read_text_if_present(&lock_file)? else {
        return Ok(LockObservation::Missing);
    };
    let Ok(serde_json::Value::Object(object)) = serde_json::from_str::<serde_json::Value>(&text)
    else {
        return Ok(LockObservation::Stale);
    };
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
        Ok(LockObservation::Live(pid))
    } else {
        Ok(LockObservation::Stale)
    }
}

enum ReclaimOutcome {
    Published,
    Contended,
}

/// Serializes stale-lock reclamation behind an exclusive claim marker, then
/// removes the lock only after re-reading it as stale and publishes the staged
/// payload while the claim is still held.
fn reclaim_and_publish(
    layout: &GaiaLayout,
    config: &GaiaConfig,
    now_ms: i64,
    staged: &Path,
    claim_file: &Path,
) -> GaiaResult<ReclaimOutcome> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let _claim = match options.open(claim_file) {
        Ok(file) => {
            drop(file);
            CleanupPath {
                path: claim_file.to_path_buf(),
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(GaiaError::lock(
                "gaia run lock reclaim is in progress; single-flight refuses overlapping runs",
            ));
        }
        Err(error) => return Err(GaiaError::io(claim_file, &error)),
    };
    let lock_file = layout.lock_file();
    match observe_lock(layout, config, now_ms)? {
        LockObservation::Live(pid) => {
            return Err(GaiaError::lock(format!(
                "gaia run lock is held by pid {pid}; single-flight refuses overlapping runs"
            )));
        }
        LockObservation::Missing => {}
        LockObservation::Stale => {
            GaiaLayout::remove_file_if_present(&lock_file)?;
        }
    }
    match std::fs::hard_link(staged, &lock_file) {
        Ok(()) => Ok(ReclaimOutcome::Published),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            Ok(ReclaimOutcome::Contended)
        }
        Err(error) => Err(GaiaError::io(&lock_file, &error)),
    }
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
