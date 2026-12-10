use super::init::*;
use super::*;

impl super::HostHeap {
    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock_or_poison();
        buffers.iter().copied().collect()
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        let buffers = self.buffers.lock_or_poison();
        buffers.range(from..).take(most).copied().collect()
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffers.lock_or_poison().len()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut changed = self.changed.lock_or_poison();
        changed.drain().collect()
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.changed.lock_or_poison().contains(&index)
    }

    /// The title gave title slot `index` back to its view pool
    /// (`super::super::view_slot_freed`): if the slot is among those holding
    /// buffer views, the next [`HostHeap::buffer_changes`] gives it, as it
    /// does a slot written, and whatever looks at it then finds no view
    /// there. Counted.
    pub(crate) fn buffer_slot_freed(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        if self.sampler {
            return;
        }
        if !is_buffer_slot_set(&self.is_buffer, index) {
            return;
        }
        if self.buffers.lock_or_poison().contains(&index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
            self.changed.lock_or_poison().insert(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    pub(crate) fn note_buffer(&self, index: u32, view: Option<&View>) {
        if self.sampler {
            return;
        }
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(View::Shader(r, _))
                if crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
            {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {}
        }
        let stride = view.and_then(view_stride);
        // The stride, and in the bits above `VIEW_STRIDE_BITS` whether the
        // view is a typed one of an integer format (its d16 accesses move
        // bits); readers of the stride mask them off.
        let kind = view.map_or(0, view_kind);
        let stride_val = stride.unwrap_or(0) | kind;
        if let Some((_, _, data)) = &self.strides
            && index < luna_shader::emit::SLOT_STRIDES_COUNT
        {
            let write_wc = self.strides_held.get(index as usize).is_none_or(|held| {
                held.swap(stride_val, std::sync::atomic::Ordering::Relaxed) != stride_val
            });
            if write_wc {
                // SAFETY: inside the mapping; shaders read it while we write (a
                // dword, either value is one the slot had).
                unsafe {
                    (*data as *mut u32)
                        .add(index as usize)
                        .write_volatile(stride_val)
                };
            }
        }
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        if stride.is_none() && !is_buffer_slot_set(&self.is_buffer, index) {
            return;
        }
        let was = {
            let mut buffers = self.buffers.lock_or_poison();
            if stride.is_some() {
                buffers.insert(index);
                if let Some(w) = self.is_buffer.get(word) {
                    w.fetch_or(bit, std::sync::atomic::Ordering::Release);
                }
                true
            } else {
                let removed = buffers.remove(&index);
                if let Some(w) = self.is_buffer.get(word) {
                    w.fetch_and(!bit, std::sync::atomic::Ordering::Release);
                }
                removed
            }
        };
        if was {
            self.changed.lock_or_poison().insert(index);
        }
    }
}
