//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, FxHashMap, Rmw, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Reordered, Structured};

#[path = "lower/alu.rs"]
mod alu;
mod analysis;
/// `v_dot4_i32_i8` and `v_dot4c_i32_i8` lowering, a child module likewise.
#[path = "lower/dot.rs"]
mod dot;
/// Typed buffer accesses that move 16-bit halves, a child module likewise.
#[path = "halves.rs"]
mod halves;
mod hostcfg;
mod inputs;
mod inst;
/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;
mod lanes;
mod loads;
mod meshcone;
use meshcone::{MeshAllocPlan, MeshBoolNode, MeshCone, MeshExprNode};
mod operands;
mod packed;
mod setup;
mod sop;
mod tail;
mod waves;
mod writes;

pub(super) use analysis::{LANE_MASK, MASK_ELSEWHERE, branches_around_of};
use analysis::{
    LIVE_QUADS, LdsLeft, MEETING_MODE, Made, MaskData, Meetings, SPLIT_JOINS, half_lane,
    lane_constant_masks, lds_left_out, lds_meetings, need, scalar_made,
};
pub(super) use analysis::{
    LOOP_LIMIT, all_lane_blocks, branch_regions, lane_regions, lane_uniform, needs_every_lane,
    own_loop_tests, quad_blocks, scalar_escapes, take_live_quads, take_needs, wave_local,
    with_split_joins,
};
pub(super) use hostcfg::ONLY_DATA;
#[cfg(test)]
pub(crate) use hostcfg::TEST_HOST_WAVE;
#[cfg(test)]
pub(crate) use hostcfg::TEST_PS_KEEP_WATERFALL;
pub(crate) use hostcfg::host_max_wave;
#[cfg(test)]
pub(crate) use hostcfg::ps_keep_waterfall_for;
#[cfg(test)]
pub(crate) use hostcfg::resolve_host_float_bits;
#[cfg(test)]
pub(crate) use hostcfg::set_test_f16_rtz_native;
#[cfg(test)]
pub(crate) use hostcfg::set_test_host_float_bits;
#[cfg(test)]
pub(crate) use hostcfg::set_test_pack_table_shifts;
use hostcfg::{
    CONSOLE_BRANCHES, IDLE_LDS_READS, LANE_PAIRS, LISTS, LOCAL_ANY, LOCAL_WAVES, MADE, MEASURED,
    QUAD_MASK, implicit_derivatives, pack_table_shifts_on, quad_swizzle, user_zero_wanted,
};
#[cfg(test)]
use hostcfg::{TEST_HOST_NATIVE_F16, TEST_HOST_NVIDIA, TEST_USER_ZERO, user_zero_for};
pub use hostcfg::{
    f16_rtz_native, host_float_bits, host_nvidia, host_uses_native_f16, host_uses_wave32,
    host_waves_of_64, lds_meet_all_enabled, ps_keep_waterfall_enabled, set_host_max_wave,
    set_host_nvidia, set_host_uses_native_f16, set_pack_table_shifts,
    set_ps_keep_waterfall_default,
};
pub(super) use hostcfg::{
    lane_reads, made_on, reads_mask_as_data, with_console_branches, with_idle_lds_reads,
    with_lane_pairs, with_lists, with_local_waves, with_local_waves_any, with_made,
    with_measured_descriptors, with_quad_mask,
};
pub(super) use packed::early_depth;
use packed::{half_outputs, input_packs, packed_half, unsupported};
#[cfg(test)]
use tail::rcp_rounded_bits;
use tail::{
    RCP_CARRIERS, RCP_EXP_MAX, RCP_QUANT_DEPTH, RCP_QUANTIZERS, interp_mode, is_int_only_consumer,
    is_type_neutral_passthrough,
};
#[path = "lower/mem.rs"]
mod mem;
/// `v_perm_b32` and `v_movrels_b32` lowering, a child module likewise.
#[path = "lower/perm.rs"]
mod perm;
/// Host ray queries in place of structure walks (`emit::sites`), a child module likewise.
#[path = "rayquery.rs"]
pub(super) mod rayquery;
#[path = "lower/tex.rs"]
mod tex;

type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    #[cfg(all(test, windows))]
    pub(super) typed_buffer_accesses: Vec<(String, [i64; 2], Option<i64>)>,
    /// For tests: each user-data `cbufferLoadLegacy` of the lowered IR, before clean-up, as
    /// (constant row, the value added to it if any; see `bitcode::Module::cbuffer_rows`).
    #[cfg(test)]
    pub(super) user_rows: Vec<(i64, Option<V>)>,
    /// Bit n: immediate sampler n is used for comparisons.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    /// See [`super::HostShader::half_views`].
    pub half_views: Vec<(u8, u32)>,
    /// See [`super::HostShader::half_accesses`].
    pub half_accesses: u32,
    /// See [`super::HostShader::constant_reads`].
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// See [`super::HostShader::slot_views`].
    pub slot_views: Vec<(u8, u32)>,
    /// See [`super::HostShader::direct_constants`].
    pub direct_constants: Vec<super::DirectConstant>,
    /// See [`super::HostShader::lds_meetings`].
    pub lds_meetings: [u32; 2],
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    /// One or more phis could not be filled and must be lowered as missing on retry.
    Retry(Vec<(Value, Why)>),
    /// Branches a stripped form left out (by block) with a meeting of the group behind
    /// them: redo with the whole group asked there whether a lane is left ([`Lower::gone`]);
    /// and those behind which lanes may not leave loops on their own ([`Lower::exit`]);
    /// and those of the first where each console wave can answer for itself
    /// ([`Lower::gone`]).
    Ask(Vec<usize>, Vec<usize>, Vec<usize>),
    Fail(ShaderError),
}

#[cfg(test)]
thread_local! {
    /// Number of `Stop::Retry` restarts in the last `lower()` call on this thread.
    static RETRY_ROUNDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    let _zone = luna_tracy::zone!("shader: lower");
    #[cfg(test)]
    RETRY_ROUNDS.set(0);
    let fixed = Fixed::new(parts);
    let mut bad = HashMap::new();
    let (mut ask, mut together, mut wavewise) = (HashSet::new(), HashSet::new(), HashSet::new());
    // The table constant views read as root SRVs, best first: the first `keep`.
    let mut candidates = if LISTS.get() {
        Vec::new()
    } else {
        direct_candidates(parts, &fixed.scalar)
    };
    #[cfg(test)]
    candidates.splice(0..0, FORCED_DIRECT.take());
    let mut keep = candidates
        .len()
        .min(usize::from(super::shader::MAX_DIRECT_SLOTS));
    loop {
        // The kills are counted for the attempt that stands, not for each one tried.
        LIVE_QUADS.set([0; 2]);
        let direct = Direct::of(&candidates[..keep]);
        let result = Lower::new(parts, &fixed, &bad, &ask, &together, &wavewise, &direct).run();
        // A view the code reads otherwise after all: read through the lists, from the start.
        if let Some(place) = direct.clash.take() {
            candidates.retain(|c| c.0 != place);
            keep = keep.min(candidates.len());
            continue;
        }
        match result {
            Ok(l) => {
                let over = root_dwords(&l).saturating_sub(direct_budget(parts.native.stage));
                if over > 0 && !l.direct_constants.is_empty() {
                    // Each view given up frees two dwords (less if the lists or its table's
                    // user data come back: then the next attempt gives up more).
                    keep = keep.saturating_sub((over as usize).div_ceil(2));
                    continue;
                }
                return Ok(l);
            }
            Err(Stop::Retry(items)) => {
                #[cfg(test)]
                RETRY_ROUNDS.set(RETRY_ROUNDS.get() + 1);
                let mut added = false;
                for (v, why) in items {
                    if bad.insert(v, why).is_none() {
                        added = true;
                    }
                }
                if !added {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Ask(sites, held, own)) => {
                let before = ask.len() + together.len() + wavewise.len();
                ask.extend(sites);
                together.extend(held);
                wavewise.extend(own);
                if ask.len() + together.len() + wavewise.len() == before {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "branches left out that do not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: a view [`lower`] tries first as if [`direct_candidates`] had found it.
    pub(super) static FORCED_DIRECT: std::cell::Cell<Option<((u8, u32), u32, u32)>> = const { std::cell::Cell::new(None) };
}

/// The table constant views an attempt of [`lower`] reads through root SRVs of their own
/// ([`super::DirectConstant`]), by place (root parameter, entry); and the first one it found
/// read otherwise ([`Lower::clash`]), which the next attempt reads through the lists.
struct Direct {
    places: HashMap<(u8, u32), super::DirectConstant>,
    clash: std::cell::Cell<Option<(u8, u32)>>,
}

impl Direct {
    /// `candidates` ([`direct_candidates`]) at `t<SLOT_DIRECT_BASE + k>` in their order.
    fn of(candidates: &[((u8, u32), u32, u32)]) -> Direct {
        let places = candidates
            .iter()
            .enumerate()
            .map(|(k, &((table_param, entry), end, _))| {
                let root_slot = super::shader::SLOT_DIRECT_BASE + k as u8;
                (
                    (table_param, entry),
                    super::DirectConstant {
                        root_slot,
                        table_param,
                        entry,
                        end,
                    },
                )
            })
            .collect();
        Direct {
            places,
            clash: std::cell::Cell::new(None),
        }
    }
}

/// The places (root parameter, entry) of the tables' constant views the program reads only by
/// scalar buffer loads at offsets fixed in its code below 64 KiB, each from a descriptor loaded
/// from that fixed place alone (no choice, no lane's own, not read as numbers or as any other
/// kind of view, nothing of the table read at a place the code computes): with the end of the
/// bytes read and the count of loads, most loads first (then by place, so a translation is
/// the same every time). [`lower`] reads the first of them through root SRVs of their own.
fn direct_candidates(x: &Parts, scalar: &HashMap<Site, Address>) -> Vec<((u8, u32), u32, u32)> {
    let table = |load: &Site| {
        let a = *scalar.get(load)?;
        let rp = x
            .native
            .layout
            .get(a.param)
            .filter(|p| p.root == RootType::Table)?;
        Some((a, rp))
    };
    // The end of what the scalar buffer load at `site` reads, at a fixed offset.
    let fixed_end = |site: Site| {
        let inst = &x.p.blocks[site.0].insts[site.1];
        let count = match inst.name().strip_prefix("s_buffer_load_dword")? {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return None,
        };
        let Fields::Smem {
            offset,
            soffset: Operand::Scalar { code: NULL, .. },
            ..
        } = inst.fields
        else {
            return None;
        };
        let end = u32::try_from(offset).ok()?.checked_add(4 * count)?;
        (end <= 1 << 16).then_some(end)
    };
    // Tables read at a place the code computes, and the places' reads (None: one not so).
    let mut whole = HashSet::new();
    let mut places: BTreeMap<(u8, u32), Option<(u32, u32)>> = BTreeMap::new();
    for d in &x.res.descriptors {
        for leaf in d.source.leaves() {
            if let Source::Built { address, .. } = leaf
                && let Some(rp) = x
                    .native
                    .layout
                    .get(address.param)
                    .filter(|p| p.root == RootType::Table)
            {
                whole.insert(rp.slot);
            }
            let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
                continue;
            };
            let Some((a, rp)) = table(load) else {
                continue;
            };
            if a.dynamic.is_some() || x.res.waterfall.loads.contains(load) {
                whole.insert(rp.slot);
                continue;
            }
            let dword = a.offset / 4 + u32::from(*first);
            // A view the program reads as raw bytes (`Lower::smem`) by its used-resource entry.
            let srv = x
                .native
                .used
                .iter()
                .filter(|u| {
                    u.root == RootType::Table
                        && u.user_data == rp.user_data
                        && u.table_offset_dwords <= dword
                })
                .max_by_key(|u| u.table_offset_dwords)
                .is_some_and(|u| u.kind == ResourceType::Srv);
            let read =
                (d.role == Role::Resource && matches!(d.source, Source::Loaded { .. }) && !srv)
                    .then(|| fixed_end(d.site))
                    .flatten();
            let e = places.entry((rp.slot, dword / 8)).or_insert(Some((0, 0)));
            *e = e.zip(read).map(|((end, n), r)| (end.max(r), n + 1));
        }
    }
    let mut found: Vec<_> = places
        .into_iter()
        .filter(|(place, _)| !whole.contains(&place.0))
        .filter_map(|(place, e)| e.map(|(end, n)| (place, end, n)))
        .collect();
    found.sort_by_key(|&(place, _, n)| (std::cmp::Reverse(n), place));
    found
}

/// The root signature dwords the host spends on `l`'s bindings (`luna-gpu`'s `HostPipeline`):
/// its user data, two a root view, one the lists' table; two a root UAV (some are one-view
/// tables, one).
fn root_dwords(l: &Lowered) -> u32 {
    let user = l
        .user_data
        .iter()
        .map(|u| u.index + 1)
        .max()
        .unwrap_or(0)
        .next_multiple_of(4);
    let srvs: u32 = l
        .root_srvs
        .iter()
        .map(|&s| {
            if s == super::shader::SLOT_TABLES {
                1
            } else {
                2
            }
        })
        .sum();
    user + srvs + 2 * (l.root_cbvs.len() + l.root_uavs.len()) as u32
}

/// The most root signature dwords ([`root_dwords`]) a program may reach with views read
/// through root SRVs of their own: D3D12 allows 64 to a root signature, which a graphics
/// pipeline's stages share (a vertex or mesh stage and a pixel stage, 30 each, with room for
/// the quad mask stage's); a compute one has it alone.
fn direct_budget(stage: HwStage) -> u32 {
    if stage == HwStage::Cs { 56 } else { 30 }
}

const TWO_PI: f32 = std::f32::consts::TAU;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// Whether an instruction writes a UAV that needs fencing at `s_barrier`.
///
/// FLAT/GLOBAL/SCRATCH share `Fields::Flat`; only GLOBAL accesses here target
/// title memory. LDS-backed flat operations are not UAV writes.
fn writes_uav(fields: &Fields, name: &str) -> bool {
    let uav = matches!(fields, Fields::Image { .. } | Fields::Buffer { .. })
        || (matches!(fields, Fields::Flat { lds: false, .. }) && name.starts_with("global_"));
    uav && (name.contains("store") || name.contains("atomic"))
}

/// DXIL barrier mode: group synchronization, plus a UAV memory fence for writes.
const fn barrier_mode(writes_uavs: bool) -> u32 {
    if writes_uavs { 1 | 2 | 8 } else { 1 | 8 }
}

/// Abstract identity of a memory view for per-barrier UAV fence reachability analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ViewId {
    /// Descriptor loaded from root table `param` at static byte offset `byte_off`.
    TableSlot(usize, u32),
    /// Descriptor loaded from root table `param` at a dynamic offset.
    DynamicTable(usize),
    /// Root descriptor built around root parameter `param`.
    Root(usize),
    /// Flat/global address (`global_*`) or an unresolved descriptor: conservatively aliases all views.
    Any,
}

fn views_may_alias(a: ViewId, b: ViewId) -> bool {
    match (a, b) {
        (ViewId::Any, _) | (_, ViewId::Any) => true,
        (ViewId::TableSlot(p1, o1), ViewId::TableSlot(p2, o2)) => p1 == p2 && o1 == o2,
        (ViewId::DynamicTable(p1), ViewId::TableSlot(p2, _))
        | (ViewId::TableSlot(p1, _), ViewId::DynamicTable(p2))
        | (ViewId::DynamicTable(p1), ViewId::DynamicTable(p2)) => p1 == p2,
        (ViewId::Root(p1), ViewId::Root(p2)) => p1 == p2,
        _ => false,
    }
}

fn collect_view_ids(src: &Source, scalar: &HashMap<Site, Address>, out: &mut Vec<ViewId>) {
    match src {
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            if let Some(addr) = scalar.get(load) {
                if addr.dynamic.is_none() {
                    out.push(ViewId::TableSlot(
                        addr.param,
                        addr.offset.wrapping_add(4 * u32::from(*first)),
                    ));
                } else {
                    out.push(ViewId::DynamicTable(addr.param));
                }
            } else {
                out.push(ViewId::Any);
            }
        }
        Source::Built { address, .. } => out.push(ViewId::Root(address.param)),
        Source::Constant(_) => {}
        Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
            for a in args {
                collect_view_ids(a, scalar, out);
            }
        }
        Source::LanePhi { args, .. } => {
            for a in args.iter().flatten() {
                collect_view_ids(a, scalar, out);
            }
        }
    }
}

fn is_static_cbv(src: &Source, scalar: &HashMap<Site, Address>, native: &NativeProgram) -> bool {
    let (param, dword) = match src {
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            let Some(addr) = scalar.get(load) else {
                return false;
            };
            if addr.dynamic.is_some() {
                return false;
            }
            (
                addr.param,
                addr.offset.wrapping_add(4 * u32::from(*first)) / 4,
            )
        }
        Source::Built { address, .. } => {
            let Some(rp) = native.layout.get(address.param) else {
                return false;
            };
            if rp.root != RootType::Descriptor {
                return false;
            }
            return native
                .used
                .iter()
                .find(|u| u.user_data == rp.user_data)
                .is_some_and(|u| u.kind == ResourceType::Cbv);
        }
        _ => return false,
    };
    let Some(rp) = native.layout.get(param) else {
        return false;
    };
    if rp.root != RootType::Table {
        return false;
    }
    native.used.iter().any(|u| {
        u.root == RootType::Table
            && u.user_data == rp.user_data
            && dword >= u.table_offset_dwords
            && dword < u.table_offset_dwords.saturating_add(u32::from(u.dwords))
            && u.kind == ResourceType::Cbv
    })
}

/// Per-barrier CFG reachability analysis for `s_barrier` UAV fences.
///
/// Returns the set of `s_barrier` sites that must include `UAVMemoryFenceGlobal`
/// (`1 | 2 | 8`): barriers reachable from a prior UAV write (including flat
/// `global_*` stores/atomics) that can reach a subsequent aliasing memory read,
/// any atomic (e.g. inter-workgroup release), or another UAV write (including
/// across loop backedges).
fn analyze_barrier_uav_fences(
    p: &Program,
    descriptors: &HashMap<(Site, bool), &Source>,
    scalar: &HashMap<Site, Address>,
    native: &NativeProgram,
) -> HashSet<Site> {
    let mut out = HashSet::new();
    let mut barriers: Vec<Site> = Vec::new();
    let mut writes: Vec<(Site, Vec<ViewId>)> = Vec::new();
    // (site, views, is_atomic, is_uav_write)
    let mut after_ops: Vec<(Site, Vec<ViewId>, bool, bool)> = Vec::new();

    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_barrier" {
                barriers.push((b, i));
                continue;
            }
            let site = (b, i);
            let is_write = writes_uav(&inst.fields, name);
            let is_atomic = name.contains("atomic");
            let is_flat_global = matches!(inst.fields, Fields::Flat { lds: false, .. })
                && name.starts_with("global_");
            let is_smem_memory = matches!(inst.fields, Fields::Smem { .. })
                && scalar.get(&site).is_some_and(|a| a.param == MEMORY);
            let is_read = match &inst.fields {
                Fields::Image { .. } => {
                    name.contains("load")
                        || name.contains("sample")
                        || name.contains("gather")
                        || name.contains("atomic")
                        || name.starts_with("image_bvh")
                }
                Fields::Buffer { .. } => name.contains("load") || name.contains("atomic"),
                Fields::Smem { .. } => name.starts_with("s_buffer_load") || is_smem_memory,
                Fields::Flat { lds: false, .. } if name.starts_with("global_") => {
                    name.contains("load") || name.contains("atomic")
                }
                _ => false,
            };
            if !is_write && !is_read {
                continue;
            }
            let mut views = Vec::new();
            let mut static_cbv = false;
            if is_flat_global || is_smem_memory {
                views.push(ViewId::Any);
            } else if let Some(&src) = descriptors.get(&(site, false)) {
                if !is_write && is_static_cbv(src, scalar, native) {
                    static_cbv = true;
                }
                collect_view_ids(src, scalar, &mut views);
                if views.is_empty() {
                    views.push(ViewId::Any);
                }
            } else {
                views.push(ViewId::Any);
            }
            if is_write {
                writes.push((site, views.clone()));
            }
            if !static_cbv {
                after_ops.push((site, views, is_atomic, is_write));
            }
        }
    }

    if barriers.is_empty() || writes.is_empty() || after_ops.is_empty() {
        return out;
    }

    // Build non-empty CFG reachability: reach[u] contains v iff u ->+ v (1 or more edges).
    let n = p.blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (v, blk) in p.blocks.iter().enumerate() {
        for &u in &blk.preds {
            if u < n {
                succs[u].push(v);
            }
        }
    }
    let words = n.div_ceil(64);
    let mut reach: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
    let mut stack = Vec::new();
    for u in 0..n {
        stack.clear();
        for &s in &succs[u] {
            let mask = 1u64 << (s & 63);
            if reach[u][s >> 6] & mask == 0 {
                reach[u][s >> 6] |= mask;
                stack.push(s);
            }
        }
        while let Some(cur) = stack.pop() {
            for &nxt in &succs[cur] {
                let mask = 1u64 << (nxt & 63);
                if reach[u][nxt >> 6] & mask == 0 {
                    reach[u][nxt >> 6] |= mask;
                    stack.push(nxt);
                }
            }
        }
    }
    let can_reach =
        |from: usize, to: usize| -> bool { (reach[from][to >> 6] >> (to & 63)) & 1 != 0 };

    for &(bb, bi) in &barriers {
        let mut before_writes: Vec<&[ViewId]> = Vec::new();
        for ((wb, wi), wv) in &writes {
            if (*wb == bb && *wi < bi) || can_reach(*wb, bb) {
                before_writes.push(wv.as_slice());
            }
        }
        if before_writes.is_empty() {
            continue;
        }
        let mut need_fence = false;
        'ops: for ((rb, ri), rv, is_atomic, is_uav_write) in &after_ops {
            if !((*rb == bb && *ri > bi) || can_reach(bb, *rb)) {
                continue;
            }
            for wv in &before_writes {
                let aliases = wv
                    .iter()
                    .any(|&w| rv.iter().any(|&r| views_may_alias(w, r)));
                if aliases || *is_atomic || *is_uav_write {
                    need_fence = true;
                    break 'ops;
                }
            }
        }
        if need_fence {
            out.insert((bb, bi));
        }
    }
    out
}

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

/// The bits of inline constant `c` as a 64-bit operand reads it: the integers
/// (128..=208) sign-extended, the floats (240..=248) as doubles, not as the f32
/// bits a 32-bit operand reads (`s_mov_b64 s[0:1], 1.0` sets s1 to 0x3FF00000;
/// LLVM's `getInlineImmVal64`). The hardware's 1/(2 pi) is 0x3FC45F306DC9C882,
/// one below the nearest double.
fn inline64(c: u8) -> Option<u64> {
    const FLOATS: [u64; 9] = [
        0x3FE0_0000_0000_0000,
        0xBFE0_0000_0000_0000,
        0x3FF0_0000_0000_0000,
        0xBFF0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xC000_0000_0000_0000,
        0x4010_0000_0000_0000,
        0xC010_0000_0000_0000,
        0x3FC4_5F30_6DC9_C882,
    ];
    match c {
        128..=208 => crate::resource::inline(c).map(|x| i64::from(x as i32) as u64),
        240..=248 => Some(FLOATS[usize::from(c - 240)]),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

/// Who reads each value of a program, and which descriptors each load's dwords make; built once
/// per lowering for [`Lower::read_as_numbers`], which asks it at every descriptor load. Walking
/// the whole program there instead (every phi until nothing changes, then every descriptor and
/// every instruction) made the question grow with the square of the program's size: over half of
/// all translation time.
pub(super) struct Readers {
    /// The phis a value is an argument of.
    pub(super) phis: FxHashMap<Value, Vec<Value>>,
    /// The instructions that read a value.
    pub(super) insts: FxHashMap<Value, Vec<Site>>,
    /// The descriptors built from what a load loads.
    taken: HashMap<Site, HashSet<Site>>,
    /// Per scalar load, the resource descriptors with a leaf made of its dwords: (descriptor,
    /// first dword of its first such leaf), in descriptor order ([`Lower::descriptor_data`]).
    pub(super) loaded_uses: HashMap<Site, Vec<(Site, u8)>>,
    /// The scalar loads whose dwords make a leaf of a sampler's descriptor.
    pub(super) sampler_loads: HashSet<Site>,
}

impl Readers {
    fn of(p: &Program, res: &Resources) -> Self {
        let mut r = Readers {
            phis: FxHashMap::default(),
            insts: FxHashMap::default(),
            taken: HashMap::new(),
            loaded_uses: HashMap::new(),
            sampler_loads: HashSet::new(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, at) in block.insts.iter().enumerate() {
                for &(_, v) in &at.reads {
                    r.insts.entry(v).or_default().push((b, i));
                }
            }
        }
        for d in &res.descriptors {
            let mut mine: Vec<Site> = Vec::new();
            for leaf in d.source.leaves() {
                if let Source::Loaded { load, .. } | Source::Fetched { load, .. } = leaf {
                    r.taken.entry(*load).or_default().insert(d.site);
                }
                if let Source::Loaded { load, first } = *leaf {
                    match d.role {
                        Role::Resource if !mine.contains(&load) => {
                            mine.push(load);
                            r.loaded_uses.entry(load).or_default().push((d.site, first));
                        }
                        Role::Sampler => {
                            r.sampler_loads.insert(load);
                        }
                        _ => {}
                    }
                }
            }
        }
        r
    }

    #[cfg(test)]
    pub(super) fn from_program(p: &Program) -> Self {
        let mut r = Readers {
            phis: FxHashMap::default(),
            insts: FxHashMap::default(),
            taken: HashMap::new(),
            loaded_uses: HashMap::new(),
            sampler_loads: HashSet::new(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    r.phis.entry(a).or_default().push(phi.value);
                }
            }
            for (i, at) in block.insts.iter().enumerate() {
                for &(_, v) in &at.reads {
                    r.insts.entry(v).or_default().push((b, i));
                }
            }
        }
        r
    }
}

/// What [`Lower::new`] takes from the program alone: the same for every attempt of [`lower`],
/// which differ only in what the attempts before found (`bad`, `ask`, `together`, `wavewise`),
/// so made once and borrowed by each (each field is the [`Lower`] field of its name). A program
/// that needs many attempts spent a large part of its lowering building these again for each.
struct Fixed<'a> {
    phi_at: FxHashMap<Value, (usize, usize)>,
    readers: Readers,
    params: FxHashMap<Value, (usize, u32)>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    color_outputs: [Option<usize>; 8],
    interps: HashMap<Site, &'a Interp>,
    def_block: FxHashMap<Value, usize>,
    round16: Vec<Option<u8>>,
    /// [`all_lane_blocks`], made at the first attempt that needs it ([`Fixed::whole_blocks`]):
    /// a program with no descriptor join and no left-out branch never pays for it.
    whole_blocks: std::cell::OnceCell<Option<Vec<bool>>>,
    every: Option<Vec<bool>>,
    left: Vec<crate::ir::Left>,
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    barrier_uav_fence: HashSet<Site>,
}

/// DXIL signature element for each hardware color export. The full-width
/// patches can number EXPs densely across the nonzero CB_SHADER_MASK nibbles.
/// Decide for the whole program: a compact slot can itself be a valid row.
///
/// The compact mapping is taken only when the exports cover exactly
/// `mrt0..mrtN-1` for the N enabled rows. A program that exports a strict
/// subset of its enabled rows (e.g. the mask enables rows 0 and 2 but only
/// `mrt0` is written) deliberately keeps the direct mapping: such slots fit
/// either numbering, and the direct one is what every program used before,
/// so an ambiguous program translates as it always did.
fn color_outputs(
    stage: &StageIo,
    outputs: &[SigElement],
    exports: &[Export],
) -> [Option<usize>; 8] {
    let mut direct = [None; 8];
    let StageIo::Ps { cb_shader_mask, .. } = stage else {
        return direct;
    };
    for (id, output) in outputs.iter().enumerate() {
        if output.kind == 16
            && let Some(row @ 0..=7) = output.row
        {
            direct[row as usize].get_or_insert(id);
        }
    }
    let mut compact = [None; 8];
    let mut count = 0;
    for (row, id) in direct.iter().enumerate() {
        if (cb_shader_mask >> (4 * row)) & 0xf != 0 {
            let Some(id) = *id else { return direct };
            compact[count] = Some(id);
            count += 1;
        }
    }
    let mut slots = 0u16;
    for export in exports {
        if let Target::Color(n @ 0..=7) = export.target {
            slots |= 1 << n;
        }
    }
    if slots == (1 << count) - 1 {
        compact
    } else {
        direct
    }
}

impl<'a> Fixed<'a> {
    fn new(x: &'a Parts<'a>) -> Self {
        let p = x.p;
        let mut phi_at = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let whole_blocks = std::cell::OnceCell::new();
        let left = crate::ir::left(p);
        let descriptors: HashMap<(Site, bool), &Source> = x
            .res
            .descriptors
            .iter()
            .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
            .collect();
        let scalar: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
        let barrier_uav_fence = analyze_barrier_uav_fences(p, &descriptors, &scalar, x.native);
        Fixed {
            phi_at,
            readers: Readers::of(p, x.res),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            descriptors,
            scalar,
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            color_outputs: color_outputs(&x.native.io, &x.outputs, &x.io.exports),
            interps: {
                let mut m: HashMap<Site, &Interp> =
                    x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                for (_, i) in &x.io.interps {
                    if let Interp::Interpolated { first, .. } = i {
                        for s in first {
                            m.entry(*s).or_insert(i);
                        }
                    }
                }
                m
            },
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            round16: round16(p),
            every: if left.is_empty() {
                None
            } else {
                whole_blocks.get_or_init(|| all_lane_blocks(x.st)).clone()
            },
            whole_blocks,
            left: if crate::ir::gone_on() {
                left
            } else {
                Vec::new()
            },
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            barrier_uav_fence,
        }
    }

    /// [`all_lane_blocks`] of `st` (the program's structure), made once for every attempt.
    fn whole_blocks(&self, st: &Structured) -> Option<&[bool]> {
        self.whole_blocks
            .get_or_init(|| all_lane_blocks(st))
            .as_deref()
    }
}

/// Conditions [`Lower::live_edges`] keeps on its way back from a join (the last ones).
const MAX_KNOWN: usize = 4;

/// The sets of conditions [`Lower::live_edges`] has walked back from each join with, each
/// sorted and without repeats (`None` past its end).
struct Walked<C> {
    sets: HashSet<
        (Value, [Option<C>; MAX_KNOWN]),
        std::hash::BuildHasherDefault<super::bitcode::FxHasher>,
    >,
}

impl<C> Default for Walked<C> {
    fn default() -> Self {
        Walked {
            sets: HashSet::default(),
        }
    }
}

impl<C: Copy + Ord + std::hash::Hash> Walked<C> {
    /// Whether a walk back from join `v` knowing `known` (at most [`MAX_KNOWN`] conditions,
    /// as a set) is new, which it records: not when every condition of a set walked from `v`
    /// before is among them (these lanes are some of those).
    fn first(&mut self, v: Value, known: &[C]) -> bool {
        debug_assert!(known.len() <= MAX_KNOWN);
        let mut set = [None; MAX_KNOWN];
        let mut n = 0;
        for &c in known {
            if !set[..n].contains(&Some(c)) {
                set[n] = Some(c);
                n += 1;
            }
        }
        set[..n].sort_unstable();
        // (each subset of `set`, in its order: how a set walked before is kept; the whole
        // set first, as a walk that comes again is the likeliest)
        let seen = (0u32..1 << n).rev().any(|pick| {
            let mut sub = [None; MAX_KNOWN];
            let mut m = 0;
            for (j, &c) in set[..n].iter().enumerate() {
                if pick >> j & 1 != 0 {
                    sub[m] = c;
                    m += 1;
                }
            }
            self.sets.contains(&(v, sub))
        });
        if !seen {
            self.sets.insert((v, set));
        }
        !seen
    }
}

pub(super) fn computed_with_readers(p: &Program, readers: &Readers, v: Value, depth: u32) -> bool {
    let Some(sites) = readers.insts.get(&v) else {
        return false;
    };
    let mut prev = None;
    for &(b, idx) in sites {
        if prev == Some((b, idx)) {
            continue;
        }
        prev = Some((b, idx));
        let i = &p.blocks[b].insts[idx];
        let name = i.name();
        let moves = matches!(
            name,
            "s_mov_b32"
                | "s_mov_b64"
                | "v_mov_b32"
                | "v_readfirstlane_b32"
                | "v_readlane_b32"
                | "v_writelane_b32"
                | "v_cndmask_b32"
        );
        let hit = match &i.fields {
            Fields::Sop { .. } | Fields::Valu(_) if moves => {
                depth > 0
                    && i.writes
                        .iter()
                        .any(|w| computed_with_readers(p, readers, w.1, depth - 1))
            }
            Fields::Sop { .. } | Fields::Valu(_) => {
                !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: FxHashMap<Value, Why>,
    vals: FxHashMap<Value, Val>,
    floats: FxHashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    /// The code of lane booleans by DXIL block, by node of [`Self::reordered`] (`true`)
    /// or of the structurisation's table ([`Self::lowered`]).
    bools: HashMap<(usize, bool, Bool), V>,
    /// The lane booleans as they are lowered ([`Self::boolean`]).
    reordered: Reordered,
    lane_bits: FxHashMap<Value, V>,
    /// IR phi location by value.
    phi_at: &'a FxHashMap<Value, (usize, usize)>,
    /// Who reads each value, for [`Self::read_as_numbers`].
    readers: &'a Readers,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    mask_phis: FxHashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: &'a FxHashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    /// Table places the code moves halves through
    /// ([`super::HostShader::half_views`]), as lowered so far, and the
    /// accesses lowered so.
    half_views: std::collections::BTreeSet<(u8, u32)>,
    half_accesses: u32,
    /// Tables' constant views read, by table place
    /// ([`super::HostShader::constant_reads`]): the end of the bytes read
    /// at fixed offsets, and the reads at computed ones.
    constant_reads: BTreeMap<(u8, u32), (u32, u32)>,
    /// Table entries (root parameter, entry) whose word the code takes as
    /// a view's slot alone, as lowered so far: a handle that does not take
    /// a list's word either way ([`Self::listed`]) was made of it; every
    /// entry of a table ([`super::EVERY_ENTRY`]) where one was made at a
    /// place the code does not fix. ([`super::HostShader::slot_views`].)
    slot_entries: std::collections::BTreeSet<(u8, u32)>,
    /// The constant views read through root SRVs of their own ([`Direct`]).
    direct: &'a Direct,
    /// [`Self::places_read_as_halves`], found before the code is lowered.
    halves_only: std::collections::BTreeSet<(u8, u32)>,
    samplers: Vec<[u32; 4]>,
    descriptors: &'a HashMap<(Site, bool), &'a Source>,
    scalar: &'a HashMap<Site, Address>,
    exports: &'a HashMap<Site, &'a Export>,
    color_outputs: &'a [Option<usize>; 8],
    interps: &'a HashMap<Site, &'a Interp>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// View shifts read from the host's table by heap slot
    /// ([`super::shader::SLOT_SHIFTS`]), by block and descriptor load.
    shifts: HashMap<(usize, Site, u8), V>,
    /// The handle and first byte of a table's constant view
    /// ([`Self::table_constants`]), by block and descriptor load.
    constants: HashMap<(usize, Site, u8), (V, V)>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// `s_barrier` sites that bridge a UAV write and require `UAVMemoryFenceGlobal`.
    barrier_uav_fence: &'a HashSet<Site>,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: verified deferred `SetMeshOutputCounts` plan (None: static entry prologue).
    mesh_alloc: Option<meshcone::MeshAllocPlan>,
    /// Mesh: dynamic `(out_v, out_p)` passed to `setMeshOutputCounts`, dominating all exports.
    mesh_counts: Option<(V, V)>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// A group barrier before every LDS access (a console wave run as two host waves), but where
    /// `lds_left` leaves it out.
    split_lds: bool,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and where the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<(Vec<bool>, Vec<Meetings>)>,
    /// With `split_lds`: the meetings left out where no LDS write can lie since the halves last
    /// met ([`lds_left_out`]).
    lds_left: LdsLeft,
    /// With `split_lds`: the LDS meetings made and those left out, for the log.
    lds_counts: [u32; 2],
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// Second 2-dword-per-console-wave exchange slot for paired exchanges (`exchange_halves_pair`),
    /// reserved only when total compute LDS stays `<= 8192` dwords (32 KiB).
    exchange_extra: Option<u32>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// Per IR block whether every lane runs it ([`all_lane_blocks`]); None with an indirect
    /// exit. Made lazily on the first descriptor join, so programs without descriptor phis
    /// pay no post-dominator cost, and once for every attempt ([`Fixed::whole_blocks`]).
    whole_blocks: &'a std::cell::OnceCell<Option<Vec<bool>>>,
    /// Memoized [`Self::joined_alike`] results by `Source` pointer so shared DAG nodes are O(1).
    joined_alike_memo: std::cell::RefCell<HashMap<*const Source, bool>>,
    /// Set by [`Self::split_join`] when at least one widenable descriptor join was recorded via
    /// [`need`]; checked after lowering all blocks (before `self.s.finish()`) so every split-join
    /// site in the program is collected in a single pass.
    split_join_needed: std::cell::Cell<bool>,
    /// With `exchange` and `by_hash::ALIKE`: what every lane of the console wave holds
    /// alike and where the wave stands together ([`super::alike`]), instead of `uniform`.
    alike: Option<super::alike::Alike>,
    /// With `exchange` and `by_hash::BATCHED_LANE_READS`: LDS dwords for the lane reads of one block
    /// (the first, and how many per console wave), and the reads already fetched with an
    /// earlier one of their block, by IR block and machine offset ([`Self::lane_reads`]).
    batch_slots: Option<(u32, u32)>,
    lane_batch: HashMap<(usize, usize), V>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// The first dword of the second exchange slot for this thread's console wave.
    pair_extra: Option<V>,
    /// Cached Wave64-emulated ballots `(lo_u32, hi_u32)` by `(ir_block, bool, negated)`,
    /// populated only on the unguarded top-level spine (`span.is_none() && guard_depth == 0`)
    /// or finished `tail[b]` / `entry`.
    wave64_ballots: HashMap<(Option<usize>, Bool, bool), (V, V)>,
    /// Nesting depth inside `begin_guarded` / `end_guarded` blocks.
    guard_depth: u32,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: &'a HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: FxHashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: &'a FxHashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// The console instruction being lowered: its block and index there.
    cur_site: (usize, usize),
    /// [`with_console_branches`]: the VGPR values made of scalars ([`scalar_made`]), the number
    /// each was made as (the same in every lane of the console wave), and the joins of such
    /// numbers still to fill (the phi, the IR block and its phi).
    made_of: Made,
    made: FxHashMap<Value, V>,
    made_phis: Vec<(V, usize, usize)>,
    /// An instruction is being evaluated for every lane, whatever EXEC ([`Self::make`]).
    unguarded: bool,
    /// Index of the instruction being lowered in its IR block.
    cur_inst: usize,
    /// With `exchange` and [`with_made`]: the values made of scalars alone and the first-lane
    /// reads they serve ([`super::made`]).
    scalars: super::made::Made,
    /// For the values of `scalars`: what the scalars make, computed by every thread whether or
    /// not its lane is in EXEC (the instruction's result before its guard picks between it
    /// and the register's old value).
    free: FxHashMap<Value, V>,
    /// The instruction being lowered is one of `scalars`: its VGPR operands are read as what
    /// the scalars make ([`Self::get`]).
    free_on: bool,
    /// The joins of `free` values, filled like the other joins: (phi, IR block, phi index).
    free_phis: Vec<(V, usize, usize)>,
    /// Lane masks (low dwords) written by a compare of `scalars.compares` lowered that way:
    /// `lane_bits` holds the compare's answer for them in every thread.
    free_bits: HashSet<Value>,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// What is overridden for this one program ([`super::by_hash`]).
    rules: super::by_hash::Rules,
    /// IR blocks in which the lowering put a group barrier.
    meets: Vec<usize>,
    /// The branches a stripped form left out ([`crate::ir::left`]): where the console's
    /// wave leaves (or skips a region) when it has no lane left, and every lane goes on
    /// here. See [`Self::gone`].
    left: &'a [crate::ir::Left],
    /// Per IR block: the innermost of `left` whose region holds it.
    inner: Vec<Option<usize>>,
    /// Per IR block: the way a wave with no lane left takes at its branch
    /// ([`crate::ir::ways`]).
    ways: Vec<Option<crate::ir::Way>>,
    /// Per branch of `left` asked so far: [`Gone`].
    gone: HashMap<usize, Gone>,
    /// The branches of `left` (by block) where the whole thread group answers together.
    ask: &'a HashSet<usize>,
    /// The branches of `left` (by block) behind which a lane leaves loops only with its
    /// wave ([`Self::exit`]).
    together: &'a HashSet<usize>,
    /// The branches of `ask` where each console wave of the group answers for itself
    /// ([`Self::gone`]).
    wavewise: &'a HashSet<usize>,
    /// The first of the LDS dwords the host waves of a group answer through, one each.
    gone_slot: Option<u32>,
    /// This thread's dword of those (made in the entry block).
    gone_own: Option<V>,
    /// Per IR block: every lane runs it ([`all_lane_blocks`]); with `left` only.
    every: &'a Option<Vec<bool>>,
    /// Each [`Atom::QuadLive`] as its kill's branch takes it ([`Self::quad_live`]), and
    /// those taken as true there.
    quad_live: HashMap<Value, V>,
    /// By console block: it lies on a cycle of the control flow
    /// ([`Self::in_loop`]).
    looped: HashMap<usize, bool>,
    quad_live_on: HashSet<Value>,
    /// [`quad_blocks`], made at the first kill.
    quad_whole: Option<Option<Vec<bool>>>,
    /// A pixel lane's position in its quad, once asked ([`Self::quad_position`]).
    quad_pos: Option<V>,
    /// [`all_lane_blocks`], made at a compute program's first sample with derivatives
    /// ([`Self::quad_lanes`]).
    quad_every: Option<Option<Vec<bool>>>,
    /// Loads being lowered behind `gone`: see [`Span`].
    span: Option<Span>,
    /// A guard and "the wave is not gone" together, by DXIL block and guard.
    live_guards: HashMap<(usize, V), V>,
    /// The round mode of 16-bit float results (MODE bits 3:2) each IR block starts with, and
    /// the one in force at the instruction being lowered ([`round16`]).
    round16: &'a [Option<u8>],
    mode16: Option<u8>,
    /// The queries of the sites with a candidate body, by site ordinal
    /// ([`rayquery::OpenQuery`]).
    ray_queries: HashMap<u32, rayquery::OpenQuery>,
    /// The [`super::shader::USER_ZERO`] dword once loaded, and whether it is
    /// being loaded ([`Self::user_at`]).
    user_zero: Option<V>,
    user_zero_loading: bool,
}

/// The round mode of 16-bit float results (MODE bits 3:2: 0 nearest even, 3 toward zero)
/// after `inst`, from `mode` before it (`None`: not known). The title writes that field
/// alone, with a constant (`s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2)`, 0 or 3).
fn round16_after(inst: &Inst, mode: Option<u8>) -> Option<u8> {
    match (inst.name(), &inst.fields) {
        ("s_round_mode", Fields::Sopp { imm }) => Some((imm >> 2 & 3) as u8),
        (
            "s_setreg_imm32_b32" | "s_setreg_b32",
            Fields::Sop {
                src, imm: Some(h), ..
            },
        ) => {
            let (id, off, size) = (h & 0x3F, h >> 6 & 0x1F, (h >> 11 & 0x1F) + 1);
            // (register 1 is MODE; a write that misses bits 3:2 leaves them)
            if id != 1 || off >= 4 || off + size <= 2 {
                return mode;
            }
            match src.first() {
                Some(&Operand::Literal(x)) if off <= 2 && off + size >= 4 => {
                    Some((x >> (2 - off) & 3) as u8)
                }
                _ => None,
            }
        }
        _ => mode,
    }
}

/// The round mode of 16-bit float results each block starts with: nearest even at the
/// program's start, then as the MODE writes on the way set it; `None` where paths that set
/// it differently join (or a write is not a constant). (The start: every program record of
/// the title holds 0xC0 at +0x44, read as its FLOAT_MODE: every rounding to nearest even.)
fn round16(p: &Program) -> Vec<Option<u8>> {
    // None: not reached yet; Some(m): the mode (m None: not known).
    let mut entry: Vec<Option<Option<u8>>> = vec![None; p.blocks.len()];
    entry[0] = Some(Some(0));
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let mut changed = false;
        for &b in &order {
            let Some(mut m) = entry[b] else { continue };
            for inst in &p.blocks[b].insts {
                m = round16_after(inst, m);
            }
            for s in p.blocks[b].exit.successors() {
                let new = match entry[s] {
                    None => Some(m),
                    Some(old) if old == m => continue,
                    Some(_) => Some(None),
                };
                if entry[s] != new {
                    entry[s] = new;
                    changed = true;
                }
            }
        }
        if !changed {
            return entry.into_iter().map(Option::flatten).collect();
        }
    }
}

/// What a thread knows behind a branch a stripped form left out ([`Lower::gone`]).
#[derive(Debug, Clone, Copy)]
struct Gone {
    /// No lane of the wave (the host wave, or every wave of the group) was left in EXEC
    /// at the branch, and that some was.
    gone: V,
    live: V,
    /// This lane was not in EXEC at the branch (or at one around it), and that it was.
    leaves: V,
    stays: V,
    /// The branch is an early-out and a gone wave ended there, as on the console: behind
    /// it the wave is never gone, and nothing needs keeping from it.
    ended: bool,
}

/// A run of memory loads in a region a stripped form's branch would have skipped
/// ([`Lower::gone`]): lowered into a block of their own that a wave with no lane left
/// does not enter.
struct Span {
    /// The block that branches around the loads, and where both ways join.
    head: usize,
    join: usize,
    /// What the loads wrote, with what a wave that did not run them holds instead: the
    /// register's old value for a VGPR (its lanes keep it), zero for a scalar.
    written: Vec<(Value, V)>,
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) fn dxil_ret_count(dxil: &[u8]) -> usize {
    let mut n = 0;
    dxil_records_for_test(dxil, |blk, code, _| {
        n += usize::from(blk == Some(12) && code == 10)
    });
    n
}

#[cfg(test)]
/// Calls `record` with the enclosing block's id, the code and the operands of
/// every record of a DXIL bitcode stream produced by `emit::bitcode::Module`
/// (unabbreviated LLVM 3.7 records).
fn dxil_records_for_test(dxil: &[u8], mut record: impl FnMut(Option<u64>, u64, &[u64])) {
    // Bitcode begins at the `BC\xc0\xde` magic inside the DXIL part.
    let start = dxil
        .windows(4)
        .position(|w| w == b"BC\xc0\xde")
        .expect("BC magic in DXIL");
    let bc = &dxil[start + 4..];
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Bits<'_> {
        fn read(&mut self, n: usize) -> u64 {
            let mut v = 0u64;
            for i in 0..n {
                let byte = self.data[self.pos / 8];
                let bit = (byte >> (self.pos % 8)) & 1;
                v |= u64::from(bit) << i;
                self.pos += 1;
            }
            v
        }
        fn vbr(&mut self, width: usize) -> u64 {
            let mask = (1u64 << (width - 1)) - 1;
            let mut v = 0u64;
            let mut shift = 0;
            loop {
                let chunk = self.read(width);
                v |= (chunk & mask) << shift;
                if chunk >> (width - 1) == 0 {
                    return v;
                }
                shift += width - 1;
            }
        }
        fn align32(&mut self) {
            let rem = self.pos % 32;
            if rem != 0 {
                self.pos += 32 - rem;
            }
        }
    }
    let mut b = Bits { data: bc, pos: 0 };
    let mut stack: Vec<(u64, usize)> = Vec::new();
    while b.pos + 2 <= bc.len() * 8 {
        let width = stack.last().map_or(2, |s| s.1);
        let abbrev = b.read(width);
        match abbrev {
            0 => {
                b.align32();
                if stack.pop().is_none() {
                    break;
                }
            }
            1 => {
                let id = b.vbr(8);
                let new_width = b.vbr(4) as usize;
                b.align32();
                let _len_words = b.read(32);
                stack.push((id, new_width));
            }
            3 => {
                let code = b.vbr(6);
                let n = b.vbr(6) as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(b.vbr(6));
                }
                record(stack.last().map(|s| s.0), code, &ops);
            }
            _ => break,
        }
    }
}
