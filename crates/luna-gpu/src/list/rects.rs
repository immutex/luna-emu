use super::access::*;
use super::copies::*;
use super::*;

#[repr(C)]
pub(crate) struct Rect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

pub(super) extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = luna_tracy::zone_fine!("list: clear");
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
    else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    // SAFETY: the title passes four floats (null is tolerated).
    let Some(color) = (unsafe { color.as_ref() }) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear colour of {:#x} {}x{} f{} to {color:?}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || {
        format!("colour to {color:?}, {count} rectangles")
    });
    const RENDER_TARGET: u32 = 0x4;
    let (rtv, real) = host.rtv(0, Some(texture), record.desc().as_ref());
    if !real {
        // Guarded-out view: neither clear it nor transition for it.
        return;
    }
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        uses(list, record.resource, RENDER_TARGET);
        list.list.ClearRenderTargetView(rtv, color, rects);
    }
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
pub(super) extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _zone = luna_tracy::zone_fine!("list: clear");
    use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
    else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || {
        format!("depth flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles")
    });
    if crate::resource::depth_and_unordered(record.resource) {
        crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let (dsv, real, view_format) = host.dsv(Some(texture), record.depth_desc().as_ref());
    if !real {
        // Guarded-out view: neither clear it nor transition for it.
        return;
    }
    const DEPTH_WRITE: u32 = 0x10;
    uses(list, record.resource, DEPTH_WRITE);
    // A stencil clear of a stencil-less format is refused: mask it out.
    let flags = if matches!(crate::resource::family(view_format), 44 | 53) {
        flags & 3
    } else {
        flags & 1
    };
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32), depth, stencil, rects)
    };
}

pub(super) fn resource_allows_uav(resource: This) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let Some(made) = crate::resource::host_side(resource, false) else {
        return false;
    };
    made.copy.flags() & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32) != 0
        || made.has_twin()
}

pub(super) fn resolve_clear_uav_from(
    view: Option<crate::descriptor::View>,
    resource: This,
    allow_resource_uav: impl Fn(This) -> bool,
    resolve_placed: impl FnOnce(&crate::descriptor::View) -> Option<crate::descriptor::View>,
) -> Option<(crate::descriptor::View, This)> {
    const BUFFER: u32 = 1;
    let resolved = view.or_else(|| {
        (!resource.is_null() && allow_resource_uav(resource)).then_some(
            crate::descriptor::View::Unordered(resource as usize, 0, None),
        )
    })?;
    match resolved {
        crate::descriptor::View::Placed(true, res, desc) if res[0] != BUFFER => {
            if !resource.is_null() && allow_resource_uav(resource) {
                let words = crate::descriptor::host::placed_uav_desc_words(&res, &desc)?;
                return Some((
                    crate::descriptor::View::Unordered(resource as usize, 0, Some(words)),
                    resource,
                ));
            }
            let placed = resolve_placed(&resolved)?;
            let track = match placed {
                crate::descriptor::View::Unordered(r, ..) => r as This,
                _ => return None,
            };
            Some((placed, track))
        }
        crate::descriptor::View::Placed(true, ..) => Some((resolved, resource)),
        crate::descriptor::View::Unordered(r, ..) => {
            let track = if !resource.is_null() {
                resource
            } else {
                r as This
            };
            Some((resolved, track))
        }
        _ => None,
    }
}

pub(super) fn resolve_clear_uav_view(
    cpu: u64,
    gpu: u64,
    resource: This,
) -> Option<(crate::descriptor::View, This)> {
    let view = crate::descriptor::view(cpu)
        .or_else(|| crate::descriptor::view(gpu))
        .filter(|v| {
            matches!(
                v,
                crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
            )
        });
    resolve_clear_uav_from(
        view,
        resource,
        resource_allows_uav,
        crate::descriptor::host::placed_texture,
    )
}

pub(super) fn note_uav_clear_use(
    list: &crate::host::HostList,
    view: &crate::descriptor::View,
    track: This,
    host_res: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    const UNORDERED_ACCESS: u32 = 0x8;
    if !track.is_null()
        && let Some(made) = crate::resource::host_side(track, true)
    {
        list.uses(track, &made.copy, UNORDERED_ACCESS);
        if let Some(twin) = made.twin {
            list.holds_twin(&twin);
        }
    } else if let Some((shadow, addr, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(
            list,
            addr,
            len,
            crate::askwhy::Ask::sized(crate::askwhy::Who::TableUav, len),
        );
        shadow.gpu_writes(list, addr, len);
    }
    list.keep(host_res);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn clear_uav_with<T: Copy + Send + 'static>(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [T; 4],
    count: u32,
    rects: *const Rect,
    record_clear: impl FnOnce(
        &crate::host::HostList,
        windows::Win32::Graphics::Direct3D12::D3D12_GPU_DESCRIPTOR_HANDLE,
        windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE,
        &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        &[T; 4],
        &[windows::Win32::Foundation::RECT],
    ) + Send
    + 'static,
) {
    // SAFETY: the title passes four scalar clear values (null is tolerated).
    let Some(values) = (unsafe { values.as_ref() }) else {
        return;
    };
    if count > 0 && rects.is_null() {
        return;
    }
    let Some(_list) = host_list(this) else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some((view, track)) = resolve_clear_uav_view(cpu, gpu, resource) else {
        return;
    };
    let host_cpu = host.uav_slot();
    let Some(host_res) = crate::descriptor::host::make_uav(&view, host_cpu) else {
        return;
    };
    // Direct calls borrow the title's values and rects; the queued form
    // below owns copies of them.
    if defer() == Defer::Off {
        let rects: &[windows::Win32::Foundation::RECT] = if count > 0 && !rects.is_null() {
            // SAFETY: the title passes `count` rectangles, laid out as `RECT`.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        } else {
            &[]
        };
        with_state_now(this, |list, state| {
            let Some(host_gpu) = state.stage_clear_uav(list, gpu, host_cpu, &host_res) else {
                return;
            };
            note_uav_clear_use(list, &view, track, &host_res);
            record_clear(list, host_gpu, host_cpu, &host_res, values, rects);
        });
        return;
    }
    let rects = if count > 0 && !rects.is_null() {
        // SAFETY: the title passes `count` rectangles, laid out as `RECT`.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }.to_vec()
    } else {
        Vec::new()
    };
    let values = *values;
    let track = super::access::Carried(track);
    with_state(this, move |list, state| {
        let Some(host_gpu) = state.stage_clear_uav(list, gpu, host_cpu, &host_res) else {
            return;
        };
        note_uav_clear_use(list, &view, track.take(), &host_res);
        record_clear(list, host_gpu, host_cpu, &host_res, &values, &rects);
    });
}

pub(super) extern "system" fn clear_uav_uint(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = luna_tracy::zone_fine!("list: clear uav uint");
    clear_uav_with(
        this,
        gpu,
        cpu,
        resource,
        values,
        count,
        rects,
        |list, host_gpu, host_cpu, host_res, values, rects| {
            // SAFETY: an open list; matching shader-visible and non-shader-visible UAV handles for `host_res`.
            unsafe {
                list.list
                    .ClearUnorderedAccessViewUint(host_gpu, host_cpu, host_res, values, rects);
            }
        },
    );
}

pub(super) extern "system" fn clear_uav_float(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = luna_tracy::zone_fine!("list: clear uav float");
    clear_uav_with(
        this,
        gpu,
        cpu,
        resource,
        values,
        count,
        rects,
        |list, host_gpu, host_cpu, host_res, values, rects| {
            // SAFETY: an open list; matching shader-visible and non-shader-visible UAV handles for `host_res`.
            unsafe {
                list.list
                    .ClearUnorderedAccessViewFloat(host_gpu, host_cpu, host_res, values, rects);
            }
        },
    );
}

#[repr(C)]
pub(super) struct DiscardRegion {
    pub(super) num_rects: u32,
    pub(super) rects: *const Rect,
    pub(super) first_subresource: u32,
    pub(super) num_subresources: u32,
}

pub(super) fn clamp_discard_region(
    r: &DiscardRegion,
    total: u32,
) -> Option<(
    windows::Win32::Graphics::Direct3D12::D3D12_DISCARD_REGION,
    bool,
)> {
    if (r.num_rects > 0) != (!r.rects.is_null())
        || r.num_subresources == 0
        || r.first_subresource >= total
    {
        return None;
    }
    let has_rects = r.num_rects > 0;
    let num_subresources = r.num_subresources.min(total - r.first_subresource);
    Some((
        windows::Win32::Graphics::Direct3D12::D3D12_DISCARD_REGION {
            NumRects: r.num_rects,
            pRects: r.rects.cast(),
            FirstSubresource: r.first_subresource,
            NumSubresources: num_subresources,
        },
        has_rects,
    ))
}

pub(super) fn discard_subresource_ranges(first: u32, count: u32, total: u32) -> Vec<[u32; 6]> {
    if first == 0 && count >= total {
        vec![[u32::MAX, 0, 0, 0, 0, 0]]
    } else {
        let end = first.saturating_add(count).min(total);
        (first..end).map(|s| [s, 0, 0, 0, 0, 0]).collect()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum DiscardStep {
    Api { first: u32, count: u32, whole: bool },
    Barriers(Vec<([u32; 6], u32)>),
}

pub(super) fn is_writable_discard_layout(layout: u32) -> bool {
    matches!(
        layout,
        crate::barriers::LAYOUT_RENDER_TARGET
            | crate::barriers::LAYOUT_UNORDERED_ACCESS
            | crate::barriers::LAYOUT_DEPTH_STENCIL_WRITE
    )
}

pub(super) fn plan_discard(
    layouts: &crate::resource::Layouts,
    first: u32,
    count: u32,
    total: u32,
    region_is_null: bool,
    has_rects: bool,
) -> Vec<DiscardStep> {
    if count == 0 || first >= total || count > total - first {
        return Vec::new();
    }
    if let Some(layout) = layouts.uniform_in(first, count) {
        if is_writable_discard_layout(layout) && !has_rects {
            // Discarded by barrier to the same layout (from UNDEFINED):
            // ordered, and no legacy DiscardResource in an enhanced
            // scope (the two do not mix on the host).
            return vec![DiscardStep::Barriers(
                discard_subresource_ranges(first, count, total)
                    .into_iter()
                    .map(|sub| (sub, layout))
                    .collect(),
            )];
        }
        if is_writable_discard_layout(layout) {
            return vec![DiscardStep::Api {
                first,
                count,
                whole: region_is_null,
            }];
        }
        if layout != crate::barriers::LAYOUT_UNDEFINED && !has_rects {
            let barriers = discard_subresource_ranges(first, count, total)
                .into_iter()
                .map(|sub| (sub, layout))
                .collect();
            return vec![DiscardStep::Barriers(barriers)];
        }
        return Vec::new();
    }

    let mut steps = Vec::new();
    let mut barriers = Vec::new();
    let mut run: Option<(u32, u32)> = None;
    for s in first..first + count {
        let Some(layout) = layouts.layout_of(s) else {
            continue;
        };
        if is_writable_discard_layout(layout) && has_rects {
            run = match run {
                Some((start, len)) => Some((start, len + 1)),
                None => Some((s, 1)),
            };
        } else {
            if let Some((start, len)) = run.take() {
                steps.push(DiscardStep::Api {
                    first: start,
                    count: len,
                    whole: false,
                });
            }
            if layout != crate::barriers::LAYOUT_UNDEFINED && !has_rects {
                barriers.push(([s, 0, 0, 0, 0, 0], layout));
            }
        }
    }
    if let Some((start, len)) = run {
        steps.push(DiscardStep::Api {
            first: start,
            count: len,
            whole: false,
        });
    }
    if !barriers.is_empty() {
        steps.push(DiscardStep::Barriers(barriers));
    }
    steps
}

pub(super) extern "system" fn discard_resource(
    this: This,
    resource: This,
    region: *const DiscardRegion,
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_DISCARD_REGION, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let _zone = luna_tracy::zone_fine!("list: discard resource");
    let (Some(list), Some(copy)) = (
        host_list(this),
        (!resource.is_null())
            .then(|| crate::resource::host_copy(resource))
            .flatten(),
    ) else {
        return;
    };
    if copy.rest().is_some() {
        return;
    }
    let allow = (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32;
    if copy.flags() & allow == 0 {
        return;
    }
    // Reuse `resource::shape_of(&texture, &desc)` cached on `HostTexture` (`[mips, slices, planes]`).
    let Some(total) = crate::resource::subresource_total(copy.shape()) else {
        return;
    };
    if total == 0 {
        return;
    }
    let mut clamped: Option<D3D12_DISCARD_REGION> = None;
    let mut has_rects = false;
    let (first, count) = if !region.is_null() {
        // SAFETY: the title passes a `DiscardRegion`.
        let Some((c, rects)) = clamp_discard_region(unsafe { &*region }, total) else {
            return;
        };
        let range = (c.FirstSubresource, c.NumSubresources);
        clamped = Some(c);
        has_rects = rects;
        range
    } else {
        (0, total)
    };
    let layouts = list.layouts_now(&copy);
    let steps = plan_discard(&layouts, first, count, total, region.is_null(), has_rects);
    // Instrumentation (loading-crash hunt): did the title discard at all,
    // and did any discard take the legacy `Api` step? First few of each.
    {
        use std::sync::atomic::Ordering::Relaxed;
        static DISCARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static API_DISCARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let api = steps
            .iter()
            .filter(|s| matches!(s, DiscardStep::Api { .. }))
            .count();
        let shown = DISCARDS.fetch_add(1, Relaxed) < 16
            || (api > 0 && API_DISCARDS.fetch_add(1, Relaxed) < 16);
        if shown {
            tracing::warn!(
                first,
                count,
                total,
                has_rects,
                whole = region.is_null(),
                api_steps = api,
                steps = format!("{steps:?}").chars().take(300).collect::<String>(),
                "list: discard resource from the title"
            );
        }
    }
    if steps.is_empty() {
        return;
    }
    list.keep(&copy.texture);
    for step in steps {
        match step {
            DiscardStep::Api {
                first,
                count,
                whole,
            } => {
                let sub_region = (!whole).then(|| D3D12_DISCARD_REGION {
                    NumRects: clamped.as_ref().map_or(0, |c| c.NumRects),
                    pRects: clamped.as_ref().map_or(std::ptr::null(), |c| c.pRects),
                    FirstSubresource: first,
                    NumSubresources: count,
                });
                // SAFETY: an open list, a live discardable texture with target subresources in a writable layout, and validated region.
                unsafe {
                    list.list
                        .DiscardResource(&copy.texture, sub_region.as_ref().map(std::ptr::from_ref))
                };
                // The legacy discard is invisible to the enhanced-barrier
                // tracking and acts as a discard in the submission scope:
                // split after this list, and record the discarded
                // subresources UNDEFINED so no later barrier derives its
                // LayoutBefore from the stale writable layout against the
                // driver's post-discard state (a silent device removal).
                list.mark_discarded();
                for sub in discard_subresource_ranges(first, count, total) {
                    list.stated(&copy, sub, crate::barriers::LAYOUT_UNDEFINED, false);
                }
            }
            DiscardStep::Barriers(subs) => {
                crate::barriers::discard_textures_with_layouts(list, &copy.texture, &subs);
            }
        }
    }
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
pub(super) extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _zone = luna_tracy::zone_fine!("list: copy memory");
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
        && !copy_owned(list, dst, src, len)
    {
        let len = len as usize;
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
pub(super) extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX` calls since the last report line, by the value of their
/// flags.
#[cfg(feature = "diagnostics")]
pub(super) static DISPATCH_X: std::sync::Mutex<std::collections::BTreeMap<u32, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Of the `DispatchX` calls with [`USE_THREAD_DIMENSIONS`] that reached the
/// host since the last report line: the threads they asked for and the
/// groups dispatched for them.
#[cfg(feature = "diagnostics")]
pub(super) static DISPATCH_X_RUN: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A `DispatchX` call with [`USE_THREAD_DIMENSIONS`] goes to the host: the
/// threads it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(threads: u64, groups: u64) {
    DISPATCH_X_RUN[0].fetch_add(threads, std::sync::atomic::Ordering::Relaxed);
    DISPATCH_X_RUN[1].fetch_add(groups, std::sync::atomic::Ordering::Relaxed);
}

/// The report's line of `DispatchX` calls by flags.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frames: f64) {
    let by = std::mem::take(&mut *DISPATCH_X.lock_or_poison());
    let by: Vec<String> = by
        .iter()
        .map(|(flags, n)| format!("{flags:#x}: {:.1}", *n as f64 / frames))
        .collect();
    let [threads, groups] = [0, 1]
        .map(|k| DISPATCH_X_RUN[k].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for \
         {threads:.1} threads and {groups:.1} groups were dispatched (each count divided by the program's group size, \
         rounded up)",
        by.join(", ")
    );
}
