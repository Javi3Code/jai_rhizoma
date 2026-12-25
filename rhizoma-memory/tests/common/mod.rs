//! Shared helpers for the `rhizoma-memory` integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use rhizoma_domain::{
    AgentId, Clock, EntityKey, Env, EpisodicBody, Fs, KindBody, MemoryId, MemoryKind, MemoryRecord,
    MetamemoryBody, ProceduralBody, ProspectiveBody, RelationKind, RelationalBody, RetentionClass,
    RetentionPolicy, RhizomaSettings, Scope, SemanticBody, SourceRef, TemporalBody, TemporalState,
    Timestamp, WorkingBody,
};
use rhizoma_memory::{MemoryEngine, RetentionPolicyEngine};
use rhizoma_storage::{Store, StoreConfig};
use tempfile::TempDir;

pub fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

pub fn id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid record id")
}

pub fn entity(raw: &str) -> EntityKey {
    EntityKey::new(raw).expect("valid entity key")
}

pub fn ts(ms: i64) -> Timestamp {
    Timestamp::from_millis(ms).expect("valid timestamp")
}

pub fn source() -> SourceRef {
    SourceRef::new("rhizoma", None, None).expect("valid source")
}

/// A valid body for `kind`, exercising every variant of the taxonomy A–H.
pub fn body_for(kind: MemoryKind) -> KindBody {
    match kind {
        MemoryKind::Episodic => KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![agent("agent:ada")],
                vec!["first turn".to_string()],
                Some("gist".to_string()),
            )
            .expect("valid episodic body"),
        ),
        MemoryKind::Semantic => KindBody::Semantic(
            SemanticBody::new("concept", "definition", Some("domain".to_string()))
                .expect("valid semantic body"),
        ),
        MemoryKind::Procedural => KindBody::Procedural(
            ProceduralBody::new(
                vec!["step one".to_string()],
                vec!["precondition".to_string()],
                Some("outcome".to_string()),
            )
            .expect("valid procedural body"),
        ),
        MemoryKind::Temporal => KindBody::Temporal(
            TemporalBody::new(vec![
                TemporalState::new("state a", Some(ts(1_000)), Some(ts(2_000))),
                TemporalState::new("state b", Some(ts(2_000)), None),
            ])
            .expect("valid temporal body"),
        ),
        MemoryKind::Prospective => KindBody::Prospective(
            ProspectiveBody::new(
                "pending",
                Some(ts(90_000)),
                Some("release".to_string()),
                None,
            )
            .expect("valid prospective body"),
        ),
        MemoryKind::Working => KindBody::Working(
            WorkingBody::new("session-working", 60_000, 2048).expect("valid working body"),
        ),
        MemoryKind::Relational => KindBody::Relational(
            RelationalBody::new(
                (entity("person:ada"), entity("project:rhizoma")),
                RelationKind::InProject,
            )
            .expect("valid relational body"),
        ),
        MemoryKind::Metamemory => KindBody::Metamemory(
            MetamemoryBody::new(
                vec!["rust".to_string()],
                vec!["quantum gravity".to_string()],
                Some(0.25),
                Vec::new(),
            )
            .expect("valid metamemory body"),
        ),
    }
}

/// A minimal valid record of `kind` created at `at`.
pub fn record(
    kind: MemoryKind,
    id_raw: &str,
    scope: Scope,
    owner: &AgentId,
    at: Timestamp,
) -> MemoryRecord {
    MemoryRecord::new(
        id(id_raw),
        format!("content for {}", kind.as_str()),
        kind,
        body_for(kind),
        scope,
        owner.clone(),
        source(),
        at,
    )
    .expect("valid record")
}

/// Replaces the retention policy with a validated one.
pub fn with_retention(
    mut record: MemoryRecord,
    class: RetentionClass,
    ttl_ms: Option<u64>,
    compress_after_ms: Option<u64>,
) -> MemoryRecord {
    record.retention_policy = RetentionPolicy::new(
        class,
        ttl_ms.map(Duration::from_millis),
        compress_after_ms.map(Duration::from_millis),
    )
    .expect("valid retention policy");
    record
}

/// Sets the record importance.
pub fn with_importance(mut record: MemoryRecord, importance: f64) -> MemoryRecord {
    record.importance = importance;
    record
}

/// A stepping clock: every `now()` returns a strictly increasing instant.
pub struct StepClock {
    current: AtomicI64,
    step: i64,
}

impl StepClock {
    pub fn new(start: i64) -> Self {
        Self {
            current: AtomicI64::new(start),
            step: 1,
        }
    }

    /// Jumps the clock to `ms`; the next `now()` returns `ms`.
    pub fn set(&self, ms: i64) {
        self.current.store(ms, Ordering::SeqCst);
    }

    /// The value the next `now()` will return.
    pub fn peek(&self) -> i64 {
        self.current.load(Ordering::SeqCst)
    }
}

impl Clock for StepClock {
    fn now(&self) -> Timestamp {
        let ms = self.current.fetch_add(self.step, Ordering::SeqCst);
        ts(ms)
    }
}

/// Environment stub built from a fixed key/value map.
pub struct FakeEnv {
    values: BTreeMap<String, String>,
}

impl FakeEnv {
    pub fn empty() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }

    pub fn with(entries: &[(&str, &str)]) -> Self {
        let mut values = BTreeMap::new();
        for (key, value) in entries {
            values.insert((*key).to_string(), (*value).to_string());
        }
        Self { values }
    }
}

impl Env for FakeEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.values.get(key).cloned()
    }
}

/// Filesystem stub with no settings files and no home directory.
pub struct NoFiles;

impl Fs for NoFiles {
    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            path.display().to_string(),
        ))
    }

    fn exists(&self, _path: &Path) -> bool {
        false
    }

    fn home_dir(&self) -> Option<PathBuf> {
        None
    }
}

/// One engine fixture over a fresh temporary canonical store.
pub struct Fixture {
    pub dir: TempDir,
    pub store: Arc<Store>,
    pub clock: Arc<StepClock>,
    pub engine: MemoryEngine,
}

impl Fixture {
    /// A fixture whose retention automation is off (the documented default).
    pub fn new() -> Self {
        Self::with_retention(RetentionPolicyEngine::neutral())
    }

    /// A fixture with an explicit retention policy engine.
    pub fn with_retention(retention: RetentionPolicyEngine) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("data").join("rhizoma.sqlite3");
        let store =
            Arc::new(Store::open(&path, StoreConfig::default()).expect("open canonical store"));
        let clock = Arc::new(StepClock::new(1_000));
        let clock_dyn: Arc<dyn Clock> = clock.clone();
        let settings = RhizomaSettings {
            local_store_path: Some(path.to_string_lossy().to_string()),
            ..RhizomaSettings::default()
        };
        let engine =
            MemoryEngine::new(Arc::clone(&store), clock_dyn, settings).with_retention(retention);
        Fixture {
            dir,
            store,
            clock,
            engine,
        }
    }
}
