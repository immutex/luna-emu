use super::after::*;
#[cfg(not(feature = "diagnostics"))]
use super::alloc::*;
use super::config::*;
use super::constants::*;
#[cfg(not(feature = "diagnostics"))]
use super::consts::*;
use super::counts::*;
use super::frames::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
#[cfg(not(feature = "diagnostics"))]
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
use super::*;

/// A view a table of the bound pipeline names: the stage, root parameter,
/// entry and the title's record.
pub(crate) struct Named {
    pub(crate) stage: &'static str,
    pub(crate) slot: u8,
    pub(crate) entry: u32,
    pub(crate) view: View,
}

/// What [`after`] copies of an execution [`before`] took.
pub(crate) struct Token {
    pub(super) list: u64,
    pub(super) id: u64,
    pub(super) record_frame: u64,
    pub(super) outputs: Vec<(Arc<crate::resource::HostTexture>, String, usize)>,
}

/// The texture a view shows: the title's resource and whether it is
/// unordered access.
pub(super) fn texture_of(view: &View) -> Option<(usize, bool)> {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    let texture = |r: &usize| crate::resource::buffer_bytes(*r as This).is_none();
    match view {
        View::Shader(r, _) if texture(r) => Some((*r, false)),
        View::Unordered(r, _, _) if texture(r) => Some((*r, true)),
        _ => None,
    }
}

/// The host texture a use of title texture `resource` reaches: the colour
/// twin for unordered access to a depth texture.
pub(super) fn host_texture(
    resource: usize,
    uav: bool,
) -> Option<Arc<crate::resource::HostTexture>> {
    const DEPTH_STENCIL: u32 = 0x2;
    let copy = crate::resource::host_copy_made(resource as This)?;
    if uav
        && copy.flags() & DEPTH_STENCIL != 0
        && let Some(twin) =
            crate::resource::host_side(resource as This, true).and_then(|made| made.twin)
    {
        return Some(twin.colour.clone());
    }
    Some(copy)
}

/// Before an execution of `p` on `list` (`what`: the command and its
/// counts as recorded), with the views its tables name (`views`), its
/// render targets and its depth target (and whether it writes it). Records
/// what it reads; [`after`] what it wrote.
pub(crate) fn before(
    list: &HostList,
    p: &HostPipeline,
    what: impl FnOnce() -> String,
    views: impl FnOnce() -> Vec<Named>,
    targets: &[usize],
    depth: Option<(usize, bool)>,
) -> Option<Token> {
    let c = config()?;
    let (entry, textures) = watched(p)?;
    add(at::WATCHED, 1);
    let record_frame = crate::queue::presented() + 1;
    let full = {
        let mut firsts = lock(&FIRSTS);
        if firsts.len() < c.watch.len() {
            firsts.resize(c.watch.len(), (0, 0));
        }
        let f = &mut firsts[entry];
        // A thread still recording for the frame before counts into this one.
        if f.0 < record_frame {
            *f = (record_frame, 0);
        }
        f.1 += 1;
        f.1 <= c.first
    };
    let id = NEXT.fetch_add(1, Relaxed);
    let list_id = list.id();
    let program = p
        .stages
        .iter()
        .map(|s| format!("{}:{}", s.shader.stage, s.shader.hash))
        .collect::<Vec<_>>()
        .join(",");
    let toggle = TOGGLE.load(Relaxed);
    let mut exec = Exec {
        id,
        program,
        what: what(),
        list: list_id,
        pos: 0,
        record_frame,
        toggle,
        submission: 0,
        in_submission: 0,
        frame: 0,
        full,
        copies: Vec::new(),
        consts: Vec::new(),
    };
    let mut outputs = Vec::new();
    if full {
        add(at::FULL, 1);
        let named = views();
        let mut waited = false;
        let mut seen: Vec<(u64, u32)> = Vec::new();
        for n in &named {
            if let View::Constant(address, size) = n.view
                && !seen.contains(&(address, size))
            {
                seen.push((address, size));
                let place = format!("{} t{}+{} cbv", n.stage, n.slot, n.entry);
                constants(list, c, &mut exec, place, address, size, &mut waited);
            }
        }
        if waited {
            // The copies' reads done before the execution may write the bytes.
            crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        }
        if textures {
            let mut inputs: Vec<(Arc<crate::resource::HostTexture>, String, usize)> = Vec::new();
            let named_twice =
                |list: &[(Arc<crate::resource::HostTexture>, String, usize)],
                 tex: &Arc<crate::resource::HostTexture>| {
                    list.iter().any(|t| Arc::ptr_eq(&t.0, tex))
                };
            for n in &named {
                let Some((resource, uav)) = texture_of(&n.view) else {
                    continue;
                };
                let Some(tex) = host_texture(resource, uav) else {
                    continue;
                };
                let place = format!(
                    "{} t{}+{} {}",
                    n.stage,
                    n.slot,
                    n.entry,
                    if uav { "uav" } else { "srv" }
                );
                if !named_twice(&inputs, &tex) {
                    inputs.push((tex.clone(), place.clone(), resource));
                }
                if uav && !named_twice(&outputs, &tex) {
                    outputs.push((tex, place, resource));
                }
            }
            for (i, &t) in targets.iter().enumerate().filter(|(_, t)| **t != 0) {
                if let Some(tex) = crate::resource::host_copy_made(t as This) {
                    outputs.push((tex, format!("target {i}"), t));
                }
            }
            if let Some((d, written)) = depth.filter(|d| d.0 != 0)
                && let Some(tex) = crate::resource::host_copy_made(d as This)
            {
                if written {
                    outputs.push((tex, "depth".to_owned(), d));
                } else {
                    inputs.push((tex, "depth (tested)".to_owned(), d));
                }
            }
            for (tex, place, resource) in inputs {
                let copy = texture(list, c, &tex, "in", place, resource, id, record_frame);
                exec.copies.push(copy);
            }
        }
    } else {
        add(at::COUNTED, 1);
    }
    let mut pending = lock(&PENDING);
    let execs = pending
        .get_or_insert_with(HashMap::new)
        .entry(list_id)
        .or_default();
    exec.pos = execs.len() as u32;
    execs.push(exec);
    drop(pending);
    Some(Token {
        list: list_id,
        id,
        record_frame,
        outputs,
    })
}
