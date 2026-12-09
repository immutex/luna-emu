//! Unified streamed texture & mip residency subsystem.
//!
//! Consolidates `texevents` ([`events`]), `mips`, `texheap` ([`heap`]),
//! `streamed`, and the graphics-queue submission drain ([`send`]) behind
//! explicit, testable seams:
//! - [`MipStreamEvent`]: inbound domain events describing mip uploads, card
//!   copies, handle bindings, and releases.
//! - [`TextureCopySink`]: outbound seam for submitting texture subresource
//!   copies.
//! - [`DescriptorMirror`]: outbound seam for remaking/nulling descriptor slots
//!   when a handle's resident texture changes or retires.
//! - [`TextureStreamer`]: instantiable, single-lock state machine coordinating
//!   handle residency, flight-fenced linger/retirement, and VRAM-budget
//!   eviction.

pub mod events;
pub(crate) mod heap;
pub mod mips;
pub(crate) mod send;
pub mod streamed;

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Inbound event delivered to [`TextureStreamer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MipStreamEvent {
    /// A new texture resource `resource_id` (`bytes` of VRAM) is uploaded and
    /// ready to back `handle` at flight `flight`.
    UploadAndBind {
        handle: u64,
        resource_id: u64,
        bytes: u64,
        flight: u64,
    },
    /// The title released `handle`'s backing memory at flight `flight`; any
    /// descriptor slot still showing the old resource must linger until
    /// `flight` retires on the GPU.
    ReleaseHandle {
        handle: u64,
        flight: u64,
    },
}

/// Outbound seam for executing GPU texture subresource uploads/copies.
pub trait TextureCopySink: Send + Sync {
    fn enqueue_upload(&self, handle: u64, resource_id: u64, bytes: u64);
}

/// Outbound seam for mirroring or nulling descriptor slots referencing a handle.
pub trait DescriptorMirror: Send + Sync {
    fn mirror_handle(&self, handle: u64, resource_id: u64);
    fn null_handle(&self, handle: u64, resource_id: u64);
}

#[derive(Debug, Clone)]
struct ResidentEntry {
    resource_id: u64,
    bytes: u64,
    last_flight: u64,
}

#[derive(Debug, Clone)]
struct LingerEntry {
    handle: u64,
    resource_id: u64,
    bytes: u64,
    retire_after_flight: u64,
}

#[derive(Default)]
struct StreamerState {
    resident: HashMap<u64, ResidentEntry>,
    lingering: Vec<LingerEntry>,
    resident_bytes: u64,
    lingering_bytes: u64,
}

/// Instantiable streamed-texture residency coordinator with a single internal
/// lock hierarchy, flight-fenced linger retirement, and LRU budget eviction.
pub struct TextureStreamer {
    budget_bytes: u64,
    state: Mutex<StreamerState>,
}

impl TextureStreamer {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            state: Mutex::new(StreamerState::default()),
        }
    }

    /// Applies an inbound [`MipStreamEvent`] and emits corresponding outbound
    /// copy/descriptor calls outside the internal lock.
    pub fn apply(
        &self,
        event: MipStreamEvent,
        copy_sink: &dyn TextureCopySink,
        mirror: &dyn DescriptorMirror,
    ) {
        match event {
            MipStreamEvent::UploadAndBind { handle, resource_id, bytes, flight } => {
                copy_sink.enqueue_upload(handle, resource_id, bytes);
                {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(prev) = st.resident.insert(
                        handle,
                        ResidentEntry { resource_id, bytes, last_flight: flight },
                    ) {
                        st.resident_bytes = st.resident_bytes.saturating_sub(prev.bytes);
                        st.lingering_bytes = st.lingering_bytes.saturating_add(prev.bytes);
                        st.lingering.push(LingerEntry {
                            handle,
                            resource_id: prev.resource_id,
                            bytes: prev.bytes,
                            retire_after_flight: flight,
                        });
                    }
                    st.resident_bytes = st.resident_bytes.saturating_add(bytes);
                }
                mirror.mirror_handle(handle, resource_id);
            }
            MipStreamEvent::ReleaseHandle { handle, flight } => {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(prev) = st.resident.remove(&handle) {
                    st.resident_bytes = st.resident_bytes.saturating_sub(prev.bytes);
                    st.lingering_bytes = st.lingering_bytes.saturating_add(prev.bytes);
                    st.lingering.push(LingerEntry {
                        handle,
                        resource_id: prev.resource_id,
                        bytes: prev.bytes,
                        retire_after_flight: flight,
                    });
                }
            }
        }
    }

    /// Retires lingering texture bindings whose flights have completed on the
    /// GPU (`retire_after_flight <= completed_flight`), nulling descriptor
    /// slots for handles that are no longer resident.
    pub fn retire_completed(&self, completed_flight: u64, mirror: &dyn DescriptorMirror) -> usize {
        let mut to_null = Vec::new();
        let mut retired = 0usize;
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut keep = Vec::with_capacity(st.lingering.len());
            for entry in std::mem::take(&mut st.lingering) {
                if entry.retire_after_flight <= completed_flight {
                    st.lingering_bytes = st.lingering_bytes.saturating_sub(entry.bytes);
                    retired += 1;
                    if !st.resident.contains_key(&entry.handle) {
                        to_null.push((entry.handle, entry.resource_id));
                    }
                } else {
                    keep.push(entry);
                }
            }
            st.lingering = keep;
        }
        for (handle, resource_id) in to_null {
            mirror.null_handle(handle, resource_id);
        }
        retired
    }

    /// Evicts oldest resident textures when total resident VRAM exceeds
    /// `budget_bytes`, staging them onto the linger queue fenced at `flight`.
    pub fn enforce_budget(&self, flight: u64) -> usize {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.resident_bytes <= self.budget_bytes {
            return 0;
        }
        // Order candidates oldest-flight first, then lowest handle for determinism.
        let mut by_age: BTreeMap<(u64, u64), u64> = BTreeMap::new();
        for (&handle, entry) in &st.resident {
            by_age.insert((entry.last_flight, handle), handle);
        }
        let mut evicted = 0usize;
        for handle in by_age.into_values() {
            if st.resident_bytes <= self.budget_bytes {
                break;
            }
            if let Some(entry) = st.resident.remove(&handle) {
                st.resident_bytes = st.resident_bytes.saturating_sub(entry.bytes);
                st.lingering_bytes = st.lingering_bytes.saturating_add(entry.bytes);
                st.lingering.push(LingerEntry {
                    handle,
                    resource_id: entry.resource_id,
                    bytes: entry.bytes,
                    retire_after_flight: flight,
                });
                evicted += 1;
            }
        }
        evicted
    }

    /// Returns `(resident_bytes, lingering_bytes)`.
    pub fn memory_usage(&self) -> (u64, u64) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.resident_bytes, st.lingering_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockTexSinks {
        uploads: Mutex<Vec<(u64, u64, u64)>>,
        mirrored: Mutex<Vec<(u64, u64)>>,
        nulled: Mutex<Vec<(u64, u64)>>,
    }

    impl TextureCopySink for MockTexSinks {
        fn enqueue_upload(&self, handle: u64, resource_id: u64, bytes: u64) {
            self.uploads.lock().unwrap().push((handle, resource_id, bytes));
        }
    }

    impl DescriptorMirror for MockTexSinks {
        fn mirror_handle(&self, handle: u64, resource_id: u64) {
            self.mirrored.lock().unwrap().push((handle, resource_id));
        }

        fn null_handle(&self, handle: u64, resource_id: u64) {
            self.nulled.lock().unwrap().push((handle, resource_id));
        }
    }

    #[test]
    fn texture_streamer_lingers_replaces_evicts_and_retires_in_flight_order() {
        let streamer = TextureStreamer::new(1024);
        let sinks = MockTexSinks::default();

        // Bind handle 1 (600B) at flight 1, then handle 2 (600B) at flight 2 -> exceeds 1024B budget.
        streamer.apply(
            MipStreamEvent::UploadAndBind { handle: 1, resource_id: 101, bytes: 600, flight: 1 },
            &sinks,
            &sinks,
        );
        streamer.apply(
            MipStreamEvent::UploadAndBind { handle: 2, resource_id: 201, bytes: 600, flight: 2 },
            &sinks,
            &sinks,
        );
        assert_eq!(streamer.memory_usage(), (1200, 0));

        // Enforce budget at flight 3 -> oldest handle (1) moves to linger queue.
        assert_eq!(streamer.enforce_budget(3), 1);
        assert_eq!(streamer.memory_usage(), (600, 600));

        // Flight 2 completes -> handle 1 still lingers until flight 3 completes.
        assert_eq!(streamer.retire_completed(2, &sinks), 0);
        assert!(sinks.nulled.lock().unwrap().is_empty());

        // Flight 3 completes -> handle 1 retires and its descriptor slot is nulled.
        assert_eq!(streamer.retire_completed(3, &sinks), 1);
        assert_eq!(streamer.memory_usage(), (600, 0));
        assert_eq!(*sinks.nulled.lock().unwrap(), vec![(1, 101)]);

        // Replacing handle 2 with resource 202 lingers 201 but does NOT null handle 2 upon retirement.
        streamer.apply(
            MipStreamEvent::UploadAndBind { handle: 2, resource_id: 202, bytes: 500, flight: 4 },
            &sinks,
            &sinks,
        );
        assert_eq!(streamer.retire_completed(4, &sinks), 1);
        assert_eq!(*sinks.nulled.lock().unwrap(), vec![(1, 101)]);
        assert_eq!(streamer.memory_usage(), (500, 0));
    }
}
