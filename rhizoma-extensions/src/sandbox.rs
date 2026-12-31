//! The Wasmtime component sandbox (ADR-010, §2.14) — compiled behind the
//! non-default `sandbox` feature.
//!
//! Extensions are WebAssembly components executed by Wasmtime with **no ambient
//! capability**:
//!
//! - host functions are the only way to reach the store — a plugin gets no
//!   filesystem, no sockets, no environment and no clock beyond the host's
//!   injected one;
//! - memory is bounded by the Wasmtime resource limiter ([`SandboxLimiter`]);
//! - fuel always bounds guest execution; epoch deadlines require a ticking engine
//!   (an external clock or [`SandboxHost::start_epoch_ticker`]);
//! - every host call is checked against the effective `CapabilitySet` (the
//!   operator grant ∩ the manifest request), and every decision is audited;
//! - a guest trap is contained to the call: it is returned as
//!   [`ExtensionError::Trap`] and the host keeps serving;
//! - an ABI version mismatch refuses load loudly before anything is compiled.
//!
//! The world is the single ABI surface of this crate:
//!
//! ```text
//! world plugin {
//!     import rhizoma:extension/host;   // read-page, write-record, register-strategy,
//!                                      // register-kind, provide-tool
//!     export run: func() -> result<string, string>;
//! }
//! ```

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use rhizoma_domain::Clock;
use rhizoma_observability::{Event, Level, Observer, ObserverHandle};
use wasmtime::component::{Component, HasSelf, Linker};
use wasmtime::{Config, Engine, ResourceLimiter, Store};

use crate::abi::check_abi_version;
use crate::capability::CapabilitySet;
use crate::error::{ExtensionError, ExtensionResult, bounded_detail};
use crate::host::{
    AuditDecision, HostAuditEntry, ReadPageRequest, SharedBackend, WriteRecordRequest,
    extension_write_provenance,
};
use crate::ids::{ExtensionId, KindId, StrategyId, ToolId};
use crate::limits::{CallBudget, LimitKind, ResourceLimits};
use crate::manifest::ExtensionManifest;
use crate::registry::{ExtensionRegistry, Registration};

wasmtime::component::bindgen!({
    world: "plugin",
    inline: r#"
package rhizoma:extension;

interface host {
  read-page: func(key: string, offset: u32, len: u32) -> result<list<u8>, string>;
  write-record: func(payload: string) -> result<string, string>;
  register-strategy: func(id: string) -> result<bool, string>;
  register-kind: func(kind: string) -> result<bool, string>;
  provide-tool: func(tool: string) -> result<bool, string>;
}

world plugin {
  import host;
  export run: func() -> result<string, string>;
}
"#,
});

/// Maximum length of a bounded error/trap detail carried in an error value.
const MAX_DETAIL_BYTES: usize = 512;

/// Observability event target of the extension sandbox.
pub const OBSERVABILITY_TARGET: &str = "rhizoma_extensions::sandbox";

/// The Wasmtime resource limiter: bounds linear memory at the manifest ceiling.
///
/// `denied_memory` records that the guest asked to grow past the ceiling, which
/// lets the host report [`LimitKind::Memory`] deterministically instead of
/// parsing error strings.
struct SandboxLimiter {
    ceiling_bytes: usize,
    denied_memory: bool,
}

impl ResourceLimiter for SandboxLimiter {
    fn memory_growing(
        &mut self,
        _current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        let allowed =
            desired <= self.ceiling_bytes && maximum.is_none_or(|maximum| desired <= maximum);
        if !allowed {
            self.denied_memory = true;
        }
        Ok(allowed)
    }

    fn memory_grow_failed(&mut self, _error: wasmtime::Error) -> wasmtime::Result<()> {
        self.denied_memory = true;
        Ok(())
    }

    fn table_growing(
        &mut self,
        _current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        Ok(desired <= 10_000 && maximum.is_none_or(|maximum| desired <= maximum))
    }

    fn instances(&self) -> usize {
        4
    }

    fn tables(&self) -> usize {
        4
    }

    fn memories(&self) -> usize {
        4
    }
}

/// The per-instance store data: identity, effective grant, limits, audit log and
/// the host services the host functions delegate to.
struct HostState {
    extension: ExtensionId,
    granted: CapabilitySet,
    limits: ResourceLimits,
    budget: Arc<CallBudget>,
    backend: SharedBackend,
    clock: Arc<dyn Clock>,
    observer: Option<Arc<ObserverHandle>>,
    limiter: SandboxLimiter,
    audit: Vec<HostAuditEntry>,
}

impl HostState {
    /// Charges one unit of the global call budget for a host-function attempt.
    fn charge_budget(&mut self, function: &'static str) -> Result<(), String> {
        if self.budget.try_consume() {
            return Ok(());
        }
        self.audit.push(HostAuditEntry {
            function,
            decision: AuditDecision::Limited(LimitKind::CallBudget),
        });
        Err(format!(
            "extension call budget exhausted (limit {} host calls)",
            self.budget.limit()
        ))
    }

    /// Records a denial and returns the guest-visible error message.
    fn deny(&mut self, function: &'static str, capability: String) -> String {
        self.audit.push(HostAuditEntry {
            function,
            decision: AuditDecision::Denied(capability.clone()),
        });
        self.emit(
            Level::Warn,
            "extension host call denied",
            function,
            "denied",
            Some(&capability),
        );
        format!("capability denied: `{capability}` was not granted")
    }

    /// Records a limit and returns the guest-visible error message.
    fn limit(&mut self, function: &'static str, kind: LimitKind, message: String) -> String {
        self.audit.push(HostAuditEntry {
            function,
            decision: AuditDecision::Limited(kind),
        });
        self.emit(
            Level::Warn,
            "extension host call stopped by a resource limit",
            function,
            "limited",
            Some(kind.as_str()),
        );
        message
    }

    /// Records an allowed call.
    fn allow(&mut self, function: &'static str) {
        self.audit.push(HostAuditEntry {
            function,
            decision: AuditDecision::Allowed,
        });
        self.emit(
            Level::Debug,
            "extension host call allowed",
            function,
            "allowed",
            None,
        );
    }

    /// Publishes one sandbox event to the observability facade, when the host was
    /// given one. Only identifiers, function names and closed decision names are
    /// emitted — never guest payload content.
    fn emit(
        &self,
        level: Level,
        message: &str,
        function: &'static str,
        decision: &str,
        capability: Option<&str>,
    ) {
        let Some(observer) = &self.observer else {
            return;
        };
        let mut fields = std::collections::BTreeMap::new();
        fields.insert("extension".to_string(), self.extension.to_string());
        fields.insert("function".to_string(), function.to_string());
        fields.insert("decision".to_string(), decision.to_string());
        if let Some(capability) = capability {
            fields.insert("capability".to_string(), capability.to_string());
        }
        let event = Event::new(
            level,
            OBSERVABILITY_TARGET,
            message,
            fields,
            u64::try_from(self.clock.now().millis()).unwrap_or(0),
        );
        observer.record(&event);
    }

    /// Checks that a request size stays under the manifest response ceiling.
    fn check_response_size(&mut self, function: &'static str, size: usize) -> Option<String> {
        if size <= self.limits.max_response_bytes {
            return None;
        }
        Some(self.limit(
            function,
            LimitKind::ResponseSize,
            format!(
                "request of {size} bytes exceeds the response ceiling of {} bytes",
                self.limits.max_response_bytes
            ),
        ))
    }
}

impl HostState {
    fn host_read_page(&mut self, key: String, offset: u32, len: u32) -> Result<Vec<u8>, String> {
        self.charge_budget("read_page")?;
        let Some(filter) = self.granted.read_filter() else {
            return Err(self.deny("read_page", "read_memory".to_string()));
        };
        if let Some(message) = self.check_response_size("read_page", len as usize) {
            return Err(message);
        }
        self.allow("read_page");
        let extension = self.extension.clone();
        let backend = Arc::clone(&self.backend);
        let request = ReadPageRequest {
            extension: &extension,
            key: &key,
            offset,
            len,
            filter: &filter,
        };
        let result = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .read_page(request);
        result.map_err(|detail| bounded_detail(&detail, MAX_DETAIL_BYTES))
    }

    fn host_write_record(&mut self, payload: String) -> Result<String, String> {
        self.charge_budget("write_record")?;
        let Some(filter) = self.granted.write_filter() else {
            return Err(self.deny("write_record", "write_memory".to_string()));
        };
        if let Some(message) = self.check_response_size("write_record", payload.len()) {
            return Err(message);
        }
        let provenance = match extension_write_provenance(&self.extension, self.clock.now()) {
            Ok(provenance) => provenance,
            Err(error) => return Err(bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES)),
        };
        self.allow("write_record");
        let extension = self.extension.clone();
        let backend = Arc::clone(&self.backend);
        let request = WriteRecordRequest {
            extension: &extension,
            payload: &payload,
            provenance,
            filter: &filter,
        };
        let result = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .write_record(request);
        result.map_err(|detail| bounded_detail(&detail, MAX_DETAIL_BYTES))
    }

    fn host_register_strategy(&mut self, id: String) -> Result<bool, String> {
        self.charge_budget("register_strategy")?;
        let strategy = StrategyId::new(id).map_err(|error| error.to_string())?;
        if !self.granted.allows_register_strategy(&strategy) {
            return Err(self.deny(
                "register_strategy",
                format!("register_strategy({strategy})"),
            ));
        }
        self.allow("register_strategy");
        let backend = Arc::clone(&self.backend);
        let result = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .register_strategy(&self.extension, &strategy);
        result
            .map(|()| true)
            .map_err(|detail| bounded_detail(&detail, MAX_DETAIL_BYTES))
    }

    fn host_register_kind(&mut self, kind: String) -> Result<bool, String> {
        self.charge_budget("register_kind")?;
        let kind_id = KindId::new(kind).map_err(|error| error.to_string())?;
        if !self.granted.allows_register_kind(&kind_id) {
            return Err(self.deny("register_kind", format!("register_memory_kind({kind_id})")));
        }
        self.allow("register_kind");
        let backend = Arc::clone(&self.backend);
        let result = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .register_kind(&self.extension, &kind_id);
        result
            .map(|()| true)
            .map_err(|detail| bounded_detail(&detail, MAX_DETAIL_BYTES))
    }

    fn host_provide_tool(&mut self, tool: String) -> Result<bool, String> {
        self.charge_budget("provide_tool")?;
        let tool_id = ToolId::new(tool).map_err(|error| error.to_string())?;
        if !self.granted.allows_provide_tool(&tool_id) {
            return Err(self.deny("provide_tool", format!("provide_tool({tool_id})")));
        }
        self.allow("provide_tool");
        let backend = Arc::clone(&self.backend);
        let result = backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .provide_tool(&self.extension, &tool_id);
        result
            .map(|()| true)
            .map_err(|detail| bounded_detail(&detail, MAX_DETAIL_BYTES))
    }
}

impl rhizoma::extension::host::Host for HostState {
    fn read_page(&mut self, key: String, offset: u32, len: u32) -> Result<Vec<u8>, String> {
        self.host_read_page(key, offset, len)
    }

    fn write_record(&mut self, payload: String) -> Result<String, String> {
        self.host_write_record(payload)
    }

    fn register_strategy(&mut self, id: String) -> Result<bool, String> {
        self.host_register_strategy(id)
    }

    fn register_kind(&mut self, kind: String) -> Result<bool, String> {
        self.host_register_kind(kind)
    }

    fn provide_tool(&mut self, tool: String) -> Result<bool, String> {
        self.host_provide_tool(tool)
    }
}

/// What one sandboxed invocation produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionRunReport {
    /// The guest-visible result of `run` (a guest error is an outcome, not a
    /// host failure).
    pub outcome: Result<String, String>,
    /// Every host-function call attempt of this invocation, in order.
    pub audit: Vec<HostAuditEntry>,
    /// Fuel consumed by this invocation.
    pub fuel_used: u64,
}

/// An extension instance loaded into the sandbox, with its own store and limits.
pub struct Loaded {
    extension: ExtensionId,
    limits: ResourceLimits,
    store: Store<HostState>,
    instance: Plugin,
}

impl Loaded {
    /// The extension this instance runs.
    pub fn extension_id(&self) -> &ExtensionId {
        &self.extension
    }

    /// Invokes the guest `run` export under the manifest limits.
    ///
    /// Fuel is reset and the epoch deadline is re-armed for every invocation; a
    /// guest trap is contained to this call and returned as
    /// [`ExtensionError::Trap`], never a panic and never a host abort.
    pub fn run(&mut self) -> ExtensionResult<ExtensionRunReport> {
        {
            let data = self.store.data_mut();
            data.audit.clear();
            data.limiter.denied_memory = false;
        }
        self.store
            .set_fuel(self.limits.fuel)
            .map_err(|error| ExtensionError::Engine {
                detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
            })?;
        self.store.set_epoch_deadline(self.limits.epoch_deadline);

        let result = self.instance.call_run(&mut self.store);
        let fuel_remaining = self.store.get_fuel().unwrap_or(0);
        let fuel_used = self.limits.fuel.saturating_sub(fuel_remaining);
        let extension = self.extension.clone();
        let max_response_bytes = self.limits.max_response_bytes;

        let data = self.store.data_mut();
        let audit = std::mem::take(&mut data.audit);
        let memory_denied = data.limiter.denied_memory;

        match result {
            Ok(guest_result) => {
                let outcome =
                    guest_result.map_err(|error| bounded_detail(&error, MAX_DETAIL_BYTES));
                if let Some(kind) = audit.iter().find_map(|entry| match entry.decision {
                    AuditDecision::Limited(kind) => Some(kind),
                    _ => None,
                }) {
                    return Err(ExtensionError::LimitExceeded {
                        extension,
                        limit: kind,
                    });
                }
                if memory_denied {
                    return Err(ExtensionError::LimitExceeded {
                        extension,
                        limit: LimitKind::Memory,
                    });
                }
                if let Ok(value) = &outcome {
                    if value.len() > max_response_bytes {
                        return Err(ExtensionError::LimitExceeded {
                            extension,
                            limit: LimitKind::ResponseSize,
                        });
                    }
                }
                Ok(ExtensionRunReport {
                    outcome,
                    audit,
                    fuel_used,
                })
            }
            Err(error) => {
                let limit = if fuel_remaining == 0 {
                    Some(LimitKind::Fuel)
                } else if memory_denied {
                    Some(LimitKind::Memory)
                } else if is_epoch_interrupt(&error) {
                    Some(LimitKind::Epoch)
                } else {
                    None
                };
                match limit {
                    Some(limit) => Err(ExtensionError::LimitExceeded { extension, limit }),
                    None => Err(ExtensionError::Trap {
                        extension,
                        detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
                    }),
                }
            }
        }
    }
}

/// Whether a Wasmtime error is the epoch-deadline interrupt trap.
fn is_epoch_interrupt(error: &wasmtime::Error) -> bool {
    error
        .downcast_ref::<wasmtime::Trap>()
        .is_some_and(|trap| matches!(trap, wasmtime::Trap::Interrupt))
}

/// Drives epoch deadlines until dropped. Dropping wakes and joins the worker
/// before another managed ticker can start on the same host.
#[must_use = "keep the ticker alive for the duration of guest execution"]
pub struct EpochTicker<'host> {
    active: &'host AtomicBool,
    stop: mpsc::Sender<()>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for EpochTicker<'_> {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.active.store(false, Ordering::Release);
    }
}

/// The host that loads extensions into the Wasmtime component sandbox.
///
/// One engine serves every extension; every loaded instance gets its own store,
/// resource limiter, fuel and epoch deadline, while the [`CallBudget`] is global.
pub struct SandboxHost {
    engine: Engine,
    ticker_active: AtomicBool,
    backend: SharedBackend,
    budget: Arc<CallBudget>,
    clock: Arc<dyn Clock>,
    observer: Option<Arc<ObserverHandle>>,
    registry: Mutex<ExtensionRegistry>,
}

impl SandboxHost {
    /// Builds the sandbox host, configuring the Wasmtime engine with fuel
    /// metering, epoch interruption and the component model.
    pub fn new(
        backend: SharedBackend,
        budget: Arc<CallBudget>,
        clock: Arc<dyn Clock>,
    ) -> ExtensionResult<Self> {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.epoch_interruption(true);
        config.wasm_component_model(true);
        let engine = Engine::new(&config).map_err(|error| ExtensionError::Engine {
            detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
        })?;
        Ok(Self {
            engine,
            ticker_active: AtomicBool::new(false),
            backend,
            budget,
            clock,
            observer: None,
            registry: Mutex::new(ExtensionRegistry::new()),
        })
    }

    /// Attaches the observability facade that receives one redacted event per
    /// host-call decision (allowed at `debug`, denied or limited at `warn`).
    pub fn with_observer(mut self, observer: Arc<ObserverHandle>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Advance the shared engine by one epoch per interval. No clock starts by
    /// default. Keep the guard alive across loading and running guests. Do not
    /// combine it with an external epoch driver: both advance the same clock.
    /// Epochs interrupt guest code, not blocking host calls, and are not a
    /// wall-clock guarantee.
    ///
    /// # Errors
    /// Returns an I/O error for a zero interval, an existing managed ticker,
    /// or failure to spawn the worker. A duplicate start leaves the existing
    /// ticker untouched. A spawn failure releases the newly acquired slot.
    pub fn start_epoch_ticker(&self, interval: Duration) -> std::io::Result<EpochTicker<'_>> {
        use std::io::{Error, ErrorKind};
        if interval.is_zero() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "epoch interval must be positive",
            ));
        }
        let engine = self.engine.clone();
        let (stop, receiver) = mpsc::channel();
        if self.ticker_active.swap(true, Ordering::AcqRel) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                "epoch ticker already running",
            ));
        }
        // Construct the guard first: a spawn error also releases the slot.
        let mut guard = EpochTicker {
            active: &self.ticker_active,
            stop,
            worker: None,
        };
        guard.worker = Some(
            std::thread::Builder::new()
                .name("rhizoma-epoch".into())
                .spawn(move || {
                    while let Err(mpsc::RecvTimeoutError::Timeout) = receiver.recv_timeout(interval)
                    {
                        engine.increment_epoch();
                    }
                })?,
        );
        Ok(guard)
    }

    /// The Wasmtime engine shared by every extension instance (used to tick the
    /// epoch clock that drives the deadline cancellation).
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The global extension call budget.
    pub fn budget(&self) -> &Arc<CallBudget> {
        &self.budget
    }

    /// Registers a manifest in the **inert** state.
    pub fn register(&self, manifest: ExtensionManifest) -> ExtensionResult<()> {
        let mut registry = self
            .registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.register(manifest)
    }

    /// Operator grant: activates a registered extension with
    /// `granted ∩ requested`.
    pub fn grant(
        &self,
        id: &ExtensionId,
        granted: &CapabilitySet,
    ) -> ExtensionResult<Registration> {
        let mut registry = self
            .registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.grant(id, granted).cloned()
    }

    /// Returns an extension to inert (empty effective grant).
    pub fn revoke(&self, id: &ExtensionId) -> ExtensionResult<()> {
        let mut registry = self
            .registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.revoke(id)
    }

    /// Looks up a registration.
    pub fn registration(&self, id: &ExtensionId) -> Option<Registration> {
        self.registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(id)
            .cloned()
    }
}

impl ExtensionHost for SandboxHost {
    /// Loads a component into the sandbox.
    ///
    /// Order of checks: manifest validation, then ABI negotiation (a mismatch is
    /// refused loudly before anything is compiled or registered), then
    /// registration as *inert* unless the operator already granted it, then
    /// compilation and instantiation under the manifest limits. Any failure after
    /// registration rolls the registration back, so a refused load leaves the
    /// registry and the call budget unchanged.
    fn load(&self, manifest: &ExtensionManifest, wasm: &[u8]) -> ExtensionResult<Loaded> {
        manifest.validate()?;
        check_abi_version(&manifest.id, manifest.abi_version)?;

        let mut created_registration = false;
        let granted = {
            let mut registry = self
                .registry
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match registry.get(&manifest.id) {
                None => {
                    registry.register(manifest.clone())?;
                    created_registration = true;
                }
                Some(existing) if existing.manifest != *manifest => {
                    return Err(ExtensionError::InvalidManifest(format!(
                        "extension `{}` is already registered with a different manifest",
                        manifest.id
                    )));
                }
                Some(_) => {}
            }
            registry.effective(&manifest.id)?
        };
        let rollback = |result: ExtensionResult<Loaded>| -> ExtensionResult<Loaded> {
            if result.is_err() && created_registration {
                let mut registry = self
                    .registry
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                registry.remove(&manifest.id);
            }
            result
        };

        let component = match Component::new(&self.engine, wasm) {
            Ok(component) => component,
            Err(error) => {
                return rollback(Err(ExtensionError::Load {
                    extension: manifest.id.clone(),
                    detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
                }));
            }
        };
        let mut linker: Linker<HostState> = Linker::new(&self.engine);
        if let Err(error) = rhizoma::extension::host::add_to_linker::<_, HasSelf<HostState>>(
            &mut linker,
            |state: &mut HostState| state,
        ) {
            return rollback(Err(ExtensionError::Engine {
                detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
            }));
        }

        let mut store = Store::new(
            &self.engine,
            HostState {
                extension: manifest.id.clone(),
                granted,
                limits: manifest.limits.clone(),
                budget: Arc::clone(&self.budget),
                backend: Arc::clone(&self.backend),
                clock: Arc::clone(&self.clock),
                observer: self.observer.clone(),
                limiter: SandboxLimiter {
                    ceiling_bytes: manifest.limits.memory_bytes,
                    denied_memory: false,
                },
                audit: Vec::new(),
            },
        );
        store.limiter(|state| &mut state.limiter);
        store.set_epoch_deadline(manifest.limits.epoch_deadline);
        if let Err(error) = store.set_fuel(manifest.limits.fuel) {
            return rollback(Err(ExtensionError::Engine {
                detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
            }));
        }

        let instance = match Plugin::instantiate(&mut store, &component, &linker) {
            Ok(instance) => instance,
            Err(error) => {
                if store.data().limiter.denied_memory {
                    return rollback(Err(ExtensionError::LimitExceeded {
                        extension: manifest.id.clone(),
                        limit: LimitKind::Memory,
                    }));
                }
                return rollback(Err(ExtensionError::Load {
                    extension: manifest.id.clone(),
                    detail: bounded_detail(&format!("{error:#}"), MAX_DETAIL_BYTES),
                }));
            }
        };
        Ok(Loaded {
            extension: manifest.id.clone(),
            limits: manifest.limits.clone(),
            store,
            instance,
        })
    }
}

/// The host-function load contract of §2.14.
///
/// A host that loads extensions implements this trait; the Wasmtime sandbox
/// ([`SandboxHost`]) is the implementation that ships in this crate.
pub trait ExtensionHost {
    /// Loads a component under its manifest, returning the runnable instance.
    fn load(&self, manifest: &ExtensionManifest, wasm: &[u8]) -> ExtensionResult<Loaded>;
}
