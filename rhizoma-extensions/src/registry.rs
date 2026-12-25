//! The extension registry (ADR-010, §2.14).
//!
//! Registering an extension makes it **inert**: it is recorded, and it receives an
//! empty capability grant. Only an explicit operator `grant` activates it, and the
//! effective grant is always the intersection of what the plugin requested and
//! what the operator granted. `revoke` returns an extension to inert.

use std::collections::BTreeMap;

use crate::capability::CapabilitySet;
use crate::error::{ExtensionError, ExtensionResult};
use crate::ids::ExtensionId;
use crate::manifest::ExtensionManifest;

/// Lifecycle state of a registered extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegistrationState {
    /// Registered but not granted anything: every host call is denied.
    Inert,
    /// Explicitly granted by the operator: host calls within `effective` succeed.
    Granted,
}

/// One registry entry: the manifest plus the operator decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registration {
    /// The validated manifest the extension was registered with.
    pub manifest: ExtensionManifest,
    /// Whether the operator granted the registration.
    pub state: RegistrationState,
    /// Effective capabilities (requested ∩ granted; empty while inert).
    pub effective: CapabilitySet,
}

/// The host's table of registered extensions.
#[derive(Debug, Default)]
pub struct ExtensionRegistry {
    entries: BTreeMap<ExtensionId, Registration>,
}

impl ExtensionRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a manifest as **inert**. A duplicate id is refused.
    pub fn register(&mut self, manifest: ExtensionManifest) -> ExtensionResult<()> {
        manifest.validate()?;
        if self.entries.contains_key(&manifest.id) {
            return Err(ExtensionError::AlreadyRegistered {
                extension: manifest.id,
            });
        }
        let id = manifest.id.clone();
        self.entries.insert(
            id,
            Registration {
                manifest,
                state: RegistrationState::Inert,
                effective: CapabilitySet::empty(),
            },
        );
        Ok(())
    }

    /// Removes a registration (used when a load fails after registration).
    pub fn remove(&mut self, id: &ExtensionId) -> Option<Registration> {
        self.entries.remove(id)
    }

    /// Operator grant: activates the extension with `granted ∩ requested`.
    ///
    /// Granting a registration that was never registered is refused; granting a
    /// capability the plugin did not request is silently ineffective (the
    /// intersection never widens the manifest request).
    pub fn grant(
        &mut self,
        id: &ExtensionId,
        granted: &CapabilitySet,
    ) -> ExtensionResult<&Registration> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| ExtensionError::NotRegistered {
                extension: id.clone(),
            })?;
        entry.effective = entry.manifest.requested.intersect(granted);
        entry.state = RegistrationState::Granted;
        Ok(entry)
    }

    /// Returns an extension to inert (empty effective grant).
    pub fn revoke(&mut self, id: &ExtensionId) -> ExtensionResult<()> {
        let entry = self
            .entries
            .get_mut(id)
            .ok_or_else(|| ExtensionError::NotRegistered {
                extension: id.clone(),
            })?;
        entry.effective = CapabilitySet::empty();
        entry.state = RegistrationState::Inert;
        Ok(())
    }

    /// Effective capability grant of a registered extension (empty while inert).
    pub fn effective(&self, id: &ExtensionId) -> ExtensionResult<CapabilitySet> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| ExtensionError::NotRegistered {
                extension: id.clone(),
            })?;
        Ok(entry.effective.clone())
    }

    /// Lifecycle state of a registered extension.
    pub fn state(&self, id: &ExtensionId) -> Option<RegistrationState> {
        self.entries.get(id).map(|entry| entry.state)
    }

    /// Looks up a registration.
    pub fn get(&self, id: &ExtensionId) -> Option<&Registration> {
        self.entries.get(id)
    }

    /// Number of registered extensions.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no extension is registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Registered extension ids in deterministic order.
    pub fn ids(&self) -> Vec<ExtensionId> {
        self.entries.keys().cloned().collect()
    }
}
