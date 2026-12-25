//! Shared test support for the sandbox integration tests: a recording host
//! backend and small constructors. No Wasmtime API is touched here beyond what
//! the sandbox tests hand to `SandboxHost`.

use std::sync::{Arc, Mutex};

use rhizoma_domain::{Clock, FixedClock, Provenance, Timestamp};
use rhizoma_extensions::{
    ABI_VERSION, Capability, CapabilitySet, ConnectorId, ExtensionBackend, ExtensionId,
    ExtensionManifest, KindId, ReadPageRequest, ResourceLimits, SemVer, SharedBackend, StrategyId,
    ToolId, WriteRecordRequest,
};

/// A read the host forwarded to the backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedRead {
    /// Extension that issued the read.
    pub extension: String,
    /// Page key.
    pub key: String,
    /// Byte offset.
    pub offset: u32,
    /// Requested length.
    pub len: u32,
    /// Scope filter of the granted capability.
    pub filter: String,
}

/// A write the host forwarded to the backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedWrite {
    /// Extension that issued the write.
    pub extension: String,
    /// Payload supplied by the guest.
    pub payload: String,
    /// Attributed provenance chain.
    pub provenance: Provenance,
    /// Scope filter of the granted capability.
    pub filter: String,
}

/// An in-memory backend that records every operation it receives.
#[derive(Debug, Default)]
pub struct RecordingBackend {
    /// Reads forwarded by the host.
    pub reads: Vec<RecordedRead>,
    /// Writes forwarded by the host.
    pub writes: Vec<RecordedWrite>,
    /// Registered strategies (`extension`, `strategy`).
    pub strategies: Vec<(String, String)>,
    /// Registered memory kinds (`extension`, `kind`).
    pub kinds: Vec<(String, String)>,
    /// Provided tools (`extension`, `tool`).
    pub tools: Vec<(String, String)>,
    /// Provided connectors (`extension`, `connector`).
    pub connectors: Vec<(String, String)>,
}

impl ExtensionBackend for RecordingBackend {
    fn read_page(&mut self, request: ReadPageRequest<'_>) -> Result<Vec<u8>, String> {
        self.reads.push(RecordedRead {
            extension: request.extension.to_string(),
            key: request.key.to_string(),
            offset: request.offset,
            len: request.len,
            filter: request.filter.canonical_name(),
        });
        let page = b"page-payload-bytes";
        let len = (request.len as usize).min(page.len());
        Ok(page[..len].to_vec())
    }

    fn write_record(&mut self, request: WriteRecordRequest<'_>) -> Result<String, String> {
        self.writes.push(RecordedWrite {
            extension: request.extension.to_string(),
            payload: request.payload.to_string(),
            provenance: request.provenance.clone(),
            filter: request.filter.canonical_name(),
        });
        Ok(format!("written:{}", request.payload.len()))
    }

    fn register_strategy(
        &mut self,
        extension: &ExtensionId,
        strategy: &StrategyId,
    ) -> Result<(), String> {
        self.strategies
            .push((extension.to_string(), strategy.to_string()));
        Ok(())
    }

    fn register_kind(&mut self, extension: &ExtensionId, kind: &KindId) -> Result<(), String> {
        self.kinds.push((extension.to_string(), kind.to_string()));
        Ok(())
    }

    fn provide_tool(&mut self, extension: &ExtensionId, tool: &ToolId) -> Result<(), String> {
        self.tools.push((extension.to_string(), tool.to_string()));
        Ok(())
    }

    fn provide_connector(
        &mut self,
        extension: &ExtensionId,
        connector: &ConnectorId,
    ) -> Result<(), String> {
        self.connectors
            .push((extension.to_string(), connector.to_string()));
        Ok(())
    }
}

/// A forwarding wrapper so tests keep their own handle on the recorded state.
#[derive(Debug)]
pub struct SharedRecording(pub Arc<Mutex<RecordingBackend>>);

impl ExtensionBackend for SharedRecording {
    fn read_page(&mut self, request: ReadPageRequest<'_>) -> Result<Vec<u8>, String> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .read_page(request)
    }

    fn write_record(&mut self, request: WriteRecordRequest<'_>) -> Result<String, String> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .write_record(request)
    }

    fn register_strategy(
        &mut self,
        extension: &ExtensionId,
        strategy: &StrategyId,
    ) -> Result<(), String> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .register_strategy(extension, strategy)
    }

    fn register_kind(&mut self, extension: &ExtensionId, kind: &KindId) -> Result<(), String> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .register_kind(extension, kind)
    }

    fn provide_tool(&mut self, extension: &ExtensionId, tool: &ToolId) -> Result<(), String> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .provide_tool(extension, tool)
    }

    fn provide_connector(
        &mut self,
        extension: &ExtensionId,
        connector: &ConnectorId,
    ) -> Result<(), String> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .provide_connector(extension, connector)
    }
}

/// Creates the shared recorded state and the backend handle the host receives.
pub fn backend_pair() -> (Arc<Mutex<RecordingBackend>>, SharedBackend) {
    let handle = Arc::new(Mutex::new(RecordingBackend::default()));
    let shared: SharedBackend = Arc::new(Mutex::new(SharedRecording(Arc::clone(&handle))));
    (handle, shared)
}

/// A deterministic clock for provenance timestamps.
pub fn fixed_clock() -> Arc<dyn Clock> {
    Arc::new(FixedClock::new(
        Timestamp::from_millis(1_700_000_000_000).expect("timestamp is in range"),
    ))
}

/// Builds a manifest at the current host ABI version.
pub fn manifest(
    id: &str,
    requested: impl IntoIterator<Item = Capability>,
    limits: ResourceLimits,
) -> ExtensionManifest {
    ExtensionManifest::new(
        ExtensionId::new(id).expect("valid test extension id"),
        SemVer::new(1, 0, 0),
        ABI_VERSION,
        CapabilitySet::from_iter_capabilities(requested),
        limits,
    )
}
