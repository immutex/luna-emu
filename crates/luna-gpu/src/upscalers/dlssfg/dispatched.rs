use super::camera::*;
use super::consts::*;
use super::generator::*;
use super::inputs::*;
use super::running::*;
use super::*;

pub(super) fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            None,
            &mut made,
        )
    } {
        Ok(()) => made.inspect(|t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
pub(super) fn input_copies(
    depth: &ID3D12Resource,
    vectors: &ID3D12Resource,
) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let mut slot = held(&COPIES);
    if let Some(copies) = slot
        .as_ref()
        .filter(|c| c.made_for == [depth_key, vectors_key])
    {
        return Some(copies.clone());
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: [depth_key, vectors_key],
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!(
            "{}x{} format {}",
            vectors_key.0, vectors_key.1, vectors_key.2
        ),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    *slot = Some(made.clone());
    Some(made)
}

/// What the card's time in [`dispatched`]'s copies goes under
/// (`crate::cardzones`).
pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) {
        return;
    }
    let _zone = luna_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth_copy), Some(vectors_copy)) = (
        crate::resource::host_copy(d.depth),
        crate::resource::host_copy(d.vectors),
    ) else {
        return;
    };
    let (depth, vectors) = (&depth_copy.texture, &vectors_copy.texture);
    let Some(copies) = input_copies(depth, vectors) else {
        return;
    };
    const COPY_SOURCE: u32 = 0x800;
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    // Title textures (`rest().is_none()`) are bracketed into `LAYOUT_COPY_SOURCE`
    // below; report the shader-read state the title left them in so diagnostics
    // layout checks do not treat `LAYOUT_SHADER_RESOURCE` as a mismatch.
    list.uses(
        d.depth,
        &depth_copy,
        if depth_copy.rest().is_some() {
            COPY_SOURCE
        } else {
            NON_PIXEL_SHADER_RESOURCE
        },
    );
    list.uses(
        d.vectors,
        &vectors_copy,
        if vectors_copy.rest().is_some() {
            COPY_SOURCE
        } else {
            NON_PIXEL_SHADER_RESOURCE
        },
    );
    crate::cardzones::own(list, CARD_INPUTS);
    // Bracket only `depth` and `vectors` to `LAYOUT_COPY_SOURCE` and back
    // around these two copies when their current layout does not hold
    // `COPY_SOURCE` (only executed when FG is actively on).
    let fallback_for = |title_res: This, ffx_state: u32| -> u32 {
        let legacy = crate::fsr::legacy_state(ffx_state);
        let title_layout = if ffx_state == 0 {
            crate::barriers::LAYOUT_SHADER_RESOURCE
        } else {
            crate::barriers::state_layout(legacy)
        };
        crate::barriers::made_in(
            title_layout,
            crate::resource::depth_and_unordered(title_res),
        )
    };
    let (mut to_copy, mut back_from_copy) = crate::barriers::bracket_in_list(
        list,
        &depth_copy,
        fallback_for(d.depth, d.depth_state),
        crate::barriers::ACCESS_COPY_SOURCE,
    );
    let (v_to, v_back) = crate::barriers::bracket_in_list(
        list,
        &vectors_copy,
        fallback_for(d.vectors, d.vectors_state),
        crate::barriers::ACCESS_COPY_SOURCE,
    );
    to_copy.extend(v_to);
    back_from_copy.extend(v_back);
    // SAFETY: an open host list; the title's two textures are bracketed into a
    // copy-source layout when needed; our two copies rest in `INPUT_REST`.
    unsafe {
        crate::barriers::record_textures(&list.list, &to_copy);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
        crate::barriers::record_textures(&list.list, &back_from_copy);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output {
            d.upscale
        } else {
            d.render
        },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

pub(super) fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue until its waits are met
/// or that queue presents.
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

#[cfg(test)]
#[test]
pub(super) fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}
