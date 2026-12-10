use super::access::*;
use super::*;

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) first: This,
    pub(super) second: u64,
    pub(super) last: u64,
}

pub(super) enum LegacyBarrierHost<T, H> {
    Null,
    Owned(This, H),
    Twin(This, T),
}

/// Resolves a legacy aliasing (`kind == 1`) or UAV (`kind == 2`) barrier to
/// host resource pointers and commits list retention (`hold_twin` / `hold_owned`)
/// only if every non-null resource on the barrier resolves.
pub(super) fn resolve_legacy_barrier<T, H>(
    b: &Barrier,
    mut resolve: impl FnMut(This, bool) -> Option<LegacyBarrierHost<T, H>>,
    mut hold_twin: impl FnMut(T),
    mut hold_owned: impl FnMut(H),
) -> Option<Barrier> {
    let mut commit = |resolved: Option<LegacyBarrierHost<T, H>>, fallback: This| -> This {
        match resolved {
            None => fallback,
            Some(LegacyBarrierHost::Null) => std::ptr::null(),
            Some(LegacyBarrierHost::Owned(ptr, owned)) => {
                hold_owned(owned);
                ptr
            }
            Some(LegacyBarrierHost::Twin(ptr, twin)) => {
                hold_twin(twin);
                ptr
            }
        }
    };
    match b.kind {
        1 => {
            let first = if b.first.is_null() {
                None
            } else {
                Some(resolve(b.first, false)?)
            };
            let second = if b.second == 0 {
                None
            } else {
                Some(resolve(b.second as This, false)?)
            };
            Some(Barrier {
                first: commit(first, b.first),
                second: commit(second, std::ptr::null()) as u64,
                ..*b
            })
        }
        2 => {
            let first = if b.first.is_null() {
                None
            } else {
                Some(resolve(b.first, true)?)
            };
            Some(Barrier {
                first: commit(first, b.first),
                ..*b
            })
        }
        _ => None,
    }
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far), or is a transition of a texture:
/// recorded here as the texture barrier it stands for
/// (`crate::barriers::title_transition`).
pub(super) fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    if b.kind == 0 {
        // A split barrier's first half: its second half transitions.
        const BEGIN_ONLY: u32 = 1;
        if b.flags & BEGIN_ONLY != 0 {
            return None;
        }
        if crate::resource::host_copy(b.first).is_some() {
            let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
            crate::barriers::title_transition(
                list,
                b.first as usize,
                subresource,
                before,
                b.last as u32,
            );
        }
        return None;
    }
    // A title texture's host texture is named by enhanced barriers alone
    // (`crate::barriers`): a legacy barrier that names one names no
    // resource on the host. A texture of the layer's own (an object at a
    // loaded handle) or a depth texture's colour twin is retained on the
    // host list until reset so the host resource outlives any title release.
    let resolve = |r: This,
                   prefer_twin: bool|
     -> Option<
        LegacyBarrierHost<
            std::sync::Arc<crate::resource::Twin>,
            std::sync::Arc<crate::resource::HostTexture>,
        >,
    > {
        let crate::resource::Made { copy, twin, .. } = crate::resource::host_side(r, prefer_twin)?;
        if prefer_twin && let Some(twin) = twin {
            #[cfg(feature = "diagnostics")]
            let _ = crate::resource::twin_resource(r);
            return Some(LegacyBarrierHost::Twin(
                twin.colour.texture.as_raw().cast_const().cast(),
                twin,
            ));
        }
        if copy.rest().is_some() {
            Some(LegacyBarrierHost::Owned(
                copy.texture.as_raw().cast_const().cast(),
                copy,
            ))
        } else {
            Some(LegacyBarrierHost::Null)
        }
    };
    if b.kind == 2
        && !b.first.is_null()
        && let Some(made) = crate::resource::host_side(b.first, true)
        && let Some(twin) = &made.twin
        && twin.enhanced
    {
        // Enhanced-barrier twin: emit scoped Enhanced Texture barriers
        // rather than mixing legacy ResourceBarrier on it.
        list.holds_twin(twin);
        twin.note_uav();
        crate::barriers::record_twin_uav(list, &twin.colour.texture);
        if let Some(plane) = &twin.plane {
            crate::barriers::record_twin_uav(list, &plane.texture);
        }
        return None;
    }
    resolve_legacy_barrier(
        b,
        resolve,
        |twin| list.holds_twin(&twin),
        |copy| list.hold(Box::new(copy)),
    )
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
pub(super) const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
pub(super) extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _zone = luna_tracy::zone_fine!("list: barrier");
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            list.noted_barrier();
            #[cfg(feature = "diagnostics")]
            crate::barriers::other_barrier(list);
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}
