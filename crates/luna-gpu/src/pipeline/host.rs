//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`luna_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use luna_core::{LockOrPoison as _, RwLockOrPoison as _};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use luna_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated, TranslationKind};
use crate::host::host;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

/// One input element's fields as `[semantic_index, format, input_slot,
/// aligned_byte_offset, input_slot_class, instance_data_step_rate]`, the
/// records [`GraphicsState::set_input_layout`] takes (its name excluded:
/// it points into the title's strings).
pub(crate) fn element_fields(e: &D3D12_INPUT_ELEMENT_DESC) -> [u32; 6] {
    [
        e.SemanticIndex,
        e.Format.0 as u32,
        e.InputSlot,
        e.AlignedByteOffset,
        e.InputSlotClass.0 as u32,
        e.InstanceDataStepRate,
    ]
}

impl GraphicsState {
    /// Whether a draw can set the quad sample mask with this pipeline (the
    /// title's dithered fade-in, `super::quad_pipeline`): depth-tested,
    /// depth format 20, triangles, one sample. Every quad mask variant seen
    /// in a catalog was of such a pipeline, but most pipelines of that kind
    /// never get one asked for.
    pub(crate) fn takes_quad_mask(&self) -> bool {
        self.depth.DepthEnable.as_bool()
            && self.depth_format.0 == 20
            && self.topology.0 == 3
            && self.samples.Count == 1
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    let names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.set_input_layout(names, elements.iter().map(element_fields));
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(f.0 as u32))
                            as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex,
                    e.Format.0,
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0,
                    e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// Keep per-vertex inputs contiguous by slot so rectangle draws can borrow
/// each slot's inputs without rebuilding a filtered heap vector. D3D12 limits
/// input layouts to 32 elements, so compact byte ranges are sufficient.
fn input_layout(mut inputs: Vec<Input>) -> (Arc<[Input]>, [(u8, u8); 32]) {
    inputs.retain(|input| !input.per_instance);
    inputs.sort_by_key(|input| input.slot);

    let mut ranges = [(0, 0); 32];
    let mut cursor = 0;
    for (slot, range) in ranges.iter_mut().enumerate() {
        let start = cursor;
        while cursor < inputs.len() && inputs[cursor].slot == slot as u32 {
            cursor += 1;
        }
        *range = (start as u8, cursor as u8);
    }

    (inputs.into(), ranges)
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`luna_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// Which of its program's translations the stage runs: its quad mask
    /// variant, the one reading every table constant view through the
    /// lists (its pipeline's root SRVs of them passed 64 dwords), or its
    /// own (`TranslationKind`).
    pub(crate) kind: TranslationKind,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
#[derive(Debug, PartialEq)]
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; luna_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<luna_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// The table constant views it reads through root SRVs of their own
    /// (`direct_constants`): their entries are in no list of `tables`.
    pub(crate) direct: Vec<luna_shader::emit::DirectConstant>,
}

/// One table of a [`Plan`].
#[derive(Debug, PartialEq)]
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<luna_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<luna_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<luna_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use luna_shader::RootType;
        use luna_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_VIEW_BIAS))
        {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        // (A constant view read through a root SRV of its own is no list's.)
        let direct_set: HashSet<(u8, u32)> = host
            .direct_constants
            .iter()
            .map(|d| (d.table_param, d.entry))
            .collect();
        let table_used: Vec<_> = t
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && !(u.kind == luna_shader::ResourceType::Cbv
                        && direct_set.contains(&(u.slot, u.table_offset_dwords / 8)))
            })
            .copied()
            .collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        // One pass per source into per-slot groups (each in source order),
        // so assembling a table touches only its own entries.
        let mut used_by_slot: HashMap<u8, Vec<luna_shader::UsedResource>> = HashMap::new();
        for u in &table_used {
            used_by_slot.entry(u.slot).or_default().push(*u);
        }
        let mut half_by_slot: HashMap<u8, Vec<u32>> = HashMap::new();
        for &(slot, dword) in &host.half_views {
            half_by_slot.entry(slot).or_default().push(dword);
        }
        let mut indexed_by_slot: HashMap<u8, Vec<luna_shader::resource::RootIndexedView>> =
            HashMap::new();
        for v in &host.root_indexed_views {
            indexed_by_slot.entry(v.table_slot).or_default().push(*v);
        }
        let mut views_by_slot: HashMap<u8, Vec<u32>> = HashMap::new();
        for &(slot, entry) in &host.slot_views {
            views_by_slot.entry(slot).or_default().push(entry);
        }
        #[cfg(feature = "diagnostics")]
        let mut constant_by_slot: HashMap<u8, Vec<(u32, u32, u32)>> = HashMap::new();
        #[cfg(feature = "diagnostics")]
        for &(slot, dword, end, computed) in &host.constant_reads {
            constant_by_slot
                .entry(slot)
                .or_default()
                .push((dword, end, computed));
        }
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = used_by_slot.remove(&slot).unwrap_or_default();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = half_by_slot.remove(&slot).unwrap_or_default();
                let views = views_by_slot.remove(&slot).unwrap_or_default();
                let every_slot = views.contains(&luna_shader::emit::EVERY_ENTRY);
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: indexed_by_slot.remove(&slot).unwrap_or_default(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for &entry in views
                            .iter()
                            .filter(|&&entry| entry != luna_shader::emit::EVERY_ENTRY)
                        {
                            let at = entry as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (entry % 64);
                        }
                        bits
                    },
                    every_slot,
                    #[cfg(feature = "diagnostics")]
                    constant_reads: constant_by_slot.remove(&slot).unwrap_or_default(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
            direct: host.direct_constants.clone(),
        }
    }

    /// [`Plan::of`]'s former per-slot-filter body, kept as the reference
    /// the single-pass grouping is tested against.
    #[cfg(test)]
    fn of_reference(t: &Translated) -> Plan {
        use luna_shader::RootType;
        use luna_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_VIEW_BIAS))
        {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        // (A constant view read through a root SRV of its own is no list's.)
        let direct = |u: &luna_shader::UsedResource| {
            u.kind == luna_shader::ResourceType::Cbv
                && host
                    .direct_constants
                    .iter()
                    .any(|d| (d.table_param, d.entry) == (u.slot, u.table_offset_dwords / 8))
        };
        let table_used: Vec<_> = t
            .used
            .iter()
            .filter(|u| u.root == RootType::Table && !direct(u))
            .copied()
            .collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used
                    .iter()
                    .filter(|u| u.slot == slot)
                    .copied()
                    .collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host
                    .half_views
                    .iter()
                    .filter(|h| h.0 == slot)
                    .map(|h| h.1)
                    .collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host
                        .root_indexed_views
                        .iter()
                        .filter(|v| v.table_slot == slot)
                        .copied()
                        .collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host
                            .slot_views
                            .iter()
                            .filter(|v| v.0 == slot && v.1 != luna_shader::emit::EVERY_ENTRY)
                        {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host
                        .slot_views
                        .contains(&(slot, luna_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
            direct: host.direct_constants.clone(),
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        translation(&self.shader, self.kind)
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Created on the first indirect dispatch that needs a group base.
    pub(crate) split_signature: std::sync::OnceLock<Option<ID3D12CommandSignature>>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Arc<[Input]>,
    pub(crate) input_ranges: [(u8, u8); 32],
    /// Has the geometry stage that completes the console's rectangles
    /// (`luna_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Render target formats the pipeline declares: their count and
    /// formats (`DXGI_FORMAT` values, 0 unknown; `(0, [0; 8])` for
    /// compute), for dropping draws whose declared target is not bound
    /// (`State::prepare_for`).
    pub(crate) rts: (u32, [u32; 8]),
    /// The depth format it declares (0 for none and for compute): a draw
    /// may not run without a real depth view of it bound
    /// (`State::prepare_for` drops it; D3D12 removes the device).
    pub(crate) dsv_format: u32,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
}

/// The parts of a [`HostPipeline`] being made, with the defaults every
/// kind shares (then overridden per kind): `made` adds the fresh locks.
struct PartsDraft {
    compute: bool,
    mesh: bool,
    pso: ID3D12PipelineState,
    root: ID3D12RootSignature,
    stages: Vec<Stage>,
    name: String,
    slots: u32,
    inputs: Arc<[Input]>,
    input_ranges: [(u8, u8); 32],
    rects: bool,
    rts: (u32, [u32; 8]),
    dsv_format: u32,
    state: String,
    samples: u32,
    sample_mask: u32,
    quad_stage: bool,
}

impl PartsDraft {
    fn new(
        compute: bool,
        mesh: bool,
        pso: ID3D12PipelineState,
        root: ID3D12RootSignature,
        stages: Vec<Stage>,
        name: String,
    ) -> PartsDraft {
        PartsDraft {
            compute,
            mesh,
            pso,
            root,
            stages,
            name,
            slots: 0,
            inputs: Vec::new().into(),
            input_ranges: [(0, 0); 32],
            rects: false,
            rts: (0, [0; 8]),
            dsv_format: 0,
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            quad_stage: false,
        }
    }

    /// The graphics fields every graphics kind (mesh and ordinary) takes
    /// from the state `g`: its render targets and depth format, its sample
    /// count, the title's own sample mask (not a quad variant's all-enabled
    /// local), and whether a made quad stage stands in for the pixel stage.
    fn apply_graphics_fields(&mut self, g: &GraphicsState, quad_stage: bool) {
        self.rts = (
            g.targets.NumRenderTargets,
            std::array::from_fn(|i| g.targets.RTFormats[i].0 as u32),
        );
        self.dsv_format = g.depth_format.0 as u32;
        self.samples = g.samples.Count.max(1);
        self.sample_mask = g.sample_mask;
        self.quad_stage = quad_stage;
    }

    fn made(self) -> HostPipeline {
        HostPipeline {
            compute: self.compute,
            mesh: self.mesh,
            pso: self.pso,
            root: self.root,
            stages: self.stages,
            name: self.name,
            slots: self.slots,
            inputs: self.inputs,
            input_ranges: self.input_ranges,
            rects: self.rects,
            rts: self.rts,
            dsv_format: self.dsv_format,
            state: self.state,
            samples: self.samples,
            sample_mask: self.sample_mask,
            quad_stage: self.quad_stage,
            split_signature: std::sync::OnceLock::new(),
            card_name: std::sync::OnceLock::new(),
        }
    }
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        // Out of memory: the relief retry already happened inside the
        // create (`blobs::pipeline`); without the geometry stage would
        // only spend the same again.
        Err(e) if gs && e.code() == windows::core::HRESULT(crate::object::E_OUTOFMEMORY) => {
            (Err(e), gs)
        }
        Err(_) if gs => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock_or_poison();
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
    ) -> Option<HostPipeline> {
        let _zone = luna_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and which of its program's translations it runs.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, TranslationKind::Plain)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, TranslationKind::Plain),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, TranslationKind::Plain),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| {
                (
                    ps,
                    D3D12_SHADER_VISIBILITY_PIXEL,
                    if quad {
                        TranslationKind::Quad
                    } else {
                        TranslationKind::Plain
                    },
                )
            }));
            stages.extend(
                quad_stage
                    .as_ref()
                    .map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, TranslationKind::Plain)),
            );
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
                shaders,
            );
        }
        for &(s, _, kind) in &stages {
            translation(s, kind)?;
        }
        let host = host()?;
        // The adapter does not change for the process: `Host::is_amd`
        // asks DXGI once for the run.
        let is_amd = host.is_amd();

        let (params, _ranges, bound) = bindings(&stages, constants_first(is_amd))?;
        // The translation each stage runs.
        let picked: Vec<&Translated> = stages
            .iter()
            .zip(&bound)
            .map(|(&(s, _, _), b)| translation(s, b.kind))
            .collect::<Option<_>>()?;
        // Each stage's DXIL, held or reloaded from the shader cache once
        // shed after warmup (`Shader::dxil_bytes`); the guard sheds again
        // what this making reloaded, on every exit below.
        let dxils: Vec<Option<Arc<[u8]>>> = stages
            .iter()
            .zip(&bound)
            .map(|(&(s, _, _), b)| s.dxil_bytes(b.kind))
            .collect();
        if dxils.iter().any(Option::is_none) {
            tracing::warn!(?shaders, "host pipeline: shader DXIL unavailable");
            return None;
        }
        struct ShedAfter<'a>(Vec<(&'a Arc<Shader>, TranslationKind)>);
        impl Drop for ShedAfter<'_> {
            fn drop(&mut self) {
                if super::warmup_shed_active() {
                    for &(s, kind) in &self.0 {
                        let _ = s.shed_dxil_if_safe(kind);
                    }
                }
            }
        }
        let _shed_after = ShedAfter(
            stages
                .iter()
                .zip(&bound)
                .map(|(&(s, _, _), b)| (s, b.kind))
                .collect(),
        );
        let (samplers, places) = static_samplers(&host.device, &picked, &stages);
        // (Each stage keeps its root SRVs of table constant views within its share,
        // `luna_shader::emit::DirectConstant`; past 64 `bindings` read them through the lists,
        // so only stages that passed 64 before they had them still pass.)
        let dwords = root_dwords(&params);
        if dwords > 64 {
            let direct = bound.iter().map(|s| s.plan.direct.len()).sum::<usize>();
            tracing::warn!(
                dwords,
                direct,
                ?shaders,
                "host root signature: refused, its stages' bindings pass 64 dwords"
            );
            return None;
        }
        if is_amd {
            note_root_cost(&params);
        }
        let visible: Vec<D3D12_SHADER_VISIBILITY> = stages.iter().map(|&(_, v, _)| v).collect();
        let deny = if compute.is_some() || !deny_unused_stages(is_amd) {
            D3D12_ROOT_SIGNATURE_FLAG_NONE
        } else {
            denied_stages(&visible)
        };
        let (root, root_blob_arc) =
            match root_signature(&host.device, &params, &samplers, compute.is_some(), deny) {
                Ok(root) => root,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                    return None;
                }
            };
        // Only names the cached blobs from here on: avoid cloning `root_blob_arc` when `places` is empty.
        let root_blob_owned;
        let root_blob: &[u8] = if places.is_empty() {
            &root_blob_arc
        } else {
            let mut v = Vec::with_capacity(root_blob_arc.len() + places.len());
            v.extend_from_slice(&root_blob_arc);
            v.extend_from_slice(&places);
            root_blob_owned = v;
            &root_blob_owned
        };
        let code = |i: usize| {
            dxils.get(i).and_then(|o| o.as_deref()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |bytes| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
            )
        };
        // The same code as bytes for the pipeline's name on disk, borrowed
        // (a stage's DXIL runs to hundreds of kilobytes).
        let dxil = |i: usize| dxils.get(i).and_then(|o| o.as_deref()).unwrap_or(&[]);
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", root_blob, &[dxil(0)], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device
                        .CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| {
                            d.CachedPSO = c
                        }))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(
                PartsDraft::new(true, false, pso, root, bound, format!("{shaders:?}")).made(),
            );
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad {
            format!("{} quad mask", g.describe())
        } else {
            g.describe()
        };
        if mesh.is_some() {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name("mesh triangles", root_blob, &[dxil(0), dxil(1)], &state);
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(
                &host.device,
                &root,
                code(0),
                code(1),
                g,
                sample_mask,
                depth_bounds,
                &name,
            ) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let mut draft = PartsDraft::new(false, true, pso, root, bound, format!("{shaders:?}"));
            draft.apply_graphics_fields(g, quad_stage.is_some());
            return Some(draft.made());
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs: Option<Arc<[u8]>> = None;
        if g.topology.0 == RECTANGLES {
            rect_gs = rect_geometry(&picked, &stages, &dxils, shaders);
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs
                .as_ref()
                .map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                    D3D12_SHADER_BYTECODE {
                        pShaderBytecode: gs.as_ptr().cast(),
                        BytecodeLength: gs.len(),
                    }
                }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Arc<[u8]>>| match gs {
            Some(gs) => super::blobs::name(
                "graphics rectangles",
                root_blob,
                &[dxil(0), dxil(1), &gs[..]],
                &state,
            ),
            None => super::blobs::name("graphics", root_blob, &[dxil(0), dxil(1)], &state),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    host.device
                        .CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| {
                            d.CachedPSO = c
                        }))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                make(&desc, &name(rect_gs.as_ref().filter(|_| with_gs)))
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(
                    ?shaders,
                    "host pipeline: refused with the rectangle geometry stage, made again without it"
                );
                host.log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return None,
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        let (inputs, input_ranges) = input_layout(g.elements());
        let mut draft = PartsDraft::new(false, false, pso, root, bound, format!("{shaders:?}"));
        draft.slots = g.slots();
        draft.inputs = inputs;
        draft.input_ranges = input_ranges;
        draft.rects = rect_gs.is_some();
        draft.apply_graphics_fields(g, quad_stage.is_some());
        draft.state = {
            let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
            let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                format!(
                    "fail {} depth-fail {} pass {} func {}",
                    f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                )
            };
            let bounds = if depth_bounds { " bounds true" } else { "" };
            format!(
                "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                d.DepthEnable.as_bool(),
                d.DepthWriteMask.0,
                d.DepthFunc.0,
                d.StencilEnable.as_bool(),
                d.StencilReadMask,
                d.StencilWriteMask,
                face(&d.FrontFace),
                face(&d.BackFace),
                r.CullMode.0,
                r.FrontCounterClockwise.as_bool(),
                b.BlendEnable.as_bool(),
                b.SrcBlend.0,
                b.DestBlend.0,
                b.BlendOp.0,
                b.RenderTargetWriteMask
            )
        };
        Some(draft.made())
    }
}

/// The static sampler descriptions of `picked`'s stages (by their
/// visibilities in `stages`), and where the driver keeps them
/// (`super::samplers`): the places naming their own static samplers in
/// the root blob.
fn static_samplers(
    device: &ID3D12Device,
    picked: &[&Translated],
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, TranslationKind)],
) -> (Vec<D3D12_STATIC_SAMPLER_DESC>, Vec<u8>) {
    let mut samplers = Vec::new();
    let mut places = Vec::new();
    for (translated, &(_, visibility, _)) in picked.iter().zip(stages) {
        let t = &translated.host;
        places.extend(super::samplers::places(device, &t.static_samplers));
        for (n, s) in t.static_samplers.iter().enumerate() {
            samplers.push(D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: s.mip_lod_bias,
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: s.min_lod,
                MaxLOD: s.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: SAMPLER_SPACE,
                ShaderVisibility: visibility,
            });
        }
    }
    (samplers, places)
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| {
        D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: bytes.as_ptr().cast(),
            CachedBlobSizeInBytes: bytes.len(),
        }
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    super::blobs::pipeline(name, kind, |cached| match cached {
        // SAFETY: the stream holds whole subobjects pointing at live data.
        None => unsafe { device.CreatePipelineState(&desc) },
        Some(_) => {
            let mut with = Cached {
                // SAFETY: subobjects of plain data and borrowed
                // pointers, copied bit for bit and never dropped.
                stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                cached: Sub(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
                    cached_pso(cached),
                ),
            };
            let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: size_of::<Cached<S>>(),
                pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
            };
            // SAFETY: as above; the cached blob outlives the call.
            unsafe { device.CreatePipelineState(&desc) }
        }
    })
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) =
        DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw {
        device2.as_ref().map(|d| &d.0)
    } else {
        None
    }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            d.SampleMask,
        ),
        raster: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            d.RasterizerState,
        ),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            d.InputLayout,
        ),
        strip_cut: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
            d.IBStripCutValue,
        ),
        topology: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            d.PrimitiveTopologyType,
        ),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            targets,
        ),
        dsv: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            d.DSVFormat,
        ),
        samples: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            d.SampleDesc,
        ),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
#[allow(clippy::too_many_arguments)]
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    fn build<D>(
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        ms: D3D12_SHADER_BYTECODE,
        ps: D3D12_SHADER_BYTECODE,
        g: &GraphicsState,
        sample_mask: u32,
        depth: Sub<D>,
        name: &str,
    ) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::Interface;
        #[repr(C)]
        struct Stream<D> {
            root: Sub<*mut std::ffi::c_void>,
            ms: Sub<D3D12_SHADER_BYTECODE>,
            ps: Sub<D3D12_SHADER_BYTECODE>,
            blend: Sub<D3D12_BLEND_DESC>,
            mask: Sub<u32>,
            raster: Sub<D3D12_RASTERIZER_DESC>,
            depth: Sub<D>,
            targets: Sub<D3D12_RT_FORMAT_ARRAY>,
            dsv: Sub<DXGI_FORMAT>,
            samples: Sub<DXGI_SAMPLE_DESC>,
            topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        }
        let mut stream = Stream {
            root: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
                root.as_raw(),
            ),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
                host_blend(&g.blend, &g.targets),
            ),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                g.targets,
            ),
            dsv: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                g.depth_format,
            ),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    }
    if depth_bounds {
        build(
            device,
            root,
            ms,
            ps,
            g,
            sample_mask,
            Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                g.depth1(),
            ),
            name,
        )
    } else {
        build(
            device,
            root,
            ms,
            ps,
            g,
            sample_mask,
            Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth),
            name,
        )
    }
}

type RectGsKey = ([u8; 32], Option<[u8; 32]>, bool);
type RectGsCache = RwLock<HashMap<RectGsKey, Arc<[u8]>>>;
const RECT_GS_CACHE_LIMIT: usize = 4096;

/// The geometry stage completing a rectangle pipeline's three vertices
/// into each rectangle, made from its stages' DXIL (`picked`, `dxils`) or
/// from the cache; `None` where it cannot be made (the draws fall back).
fn rect_geometry(
    picked: &[&Translated],
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, TranslationKind)],
    dxils: &[Option<Arc<[u8]>>],
    shaders: &[Arc<Shader>],
) -> Option<Arc<[u8]>> {
    let ps = picked.get(1);
    let vs = dxils[0].as_deref().unwrap_or(&[]);
    // The rect geometry stage factorizes through signatures:
    // `rect_list_gs` parses the translated VS/PS DXIL and builds
    // only from the VS output signature (OSG1) and the PS input
    // signature (ISG1, for a declared primitive id), so equal
    // signatures give equal stages. The cache key need only be
    // finer than that factorization, never coarser: the VS/PS
    // full hashes (the same container gives the same signature)
    // plus the pixel quad-variant bit (it selects a different
    // translated PS, whose ISG1 may differ). Replaced stages are
    // never cached or served from the cache: a replacement's DXIL
    // varies by name, beyond those hashes.
    let replaced = picked[0].replaced || ps.is_some_and(|t| t.replaced);
    let key = (
        stages[0].0.full_hash,
        stages.get(1).map(|(shader, _, _)| shader.full_hash),
        stages
            .get(1)
            .is_some_and(|&(_, _, kind)| kind == TranslationKind::Quad),
    );
    let cached = (!replaced)
        .then(|| rect_gs_cache().read_or_poison().get(&key).cloned())
        .flatten();
    if let Some(cached) = cached {
        return Some(cached);
    }
    match luna_shader::emit::rect_list_gs(vs, dxils.get(1).and_then(|o| o.as_deref())) {
        Ok(gs) => {
            let gs: Arc<[u8]> = Arc::from(gs);
            if !replaced {
                remember_rect_gs(key, gs.clone());
            }
            Some(gs)
        }
        Err(e) => {
            tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back");
            None
        }
    }
}

fn rect_gs_cache() -> &'static RectGsCache {
    static CACHE: OnceLock<RectGsCache> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn remember_rect_gs(key: RectGsKey, shader: Arc<[u8]>) {
    let mut cache = rect_gs_cache().write_or_poison();
    insert_rect_gs(&mut cache, key, shader, RECT_GS_CACHE_LIMIT);
}

fn insert_rect_gs(
    cache: &mut HashMap<RectGsKey, Arc<[u8]>>,
    key: RectGsKey,
    shader: Arc<[u8]>,
    limit: usize,
) {
    if cache.len() >= limit && !cache.contains_key(&key) {
        cache.clear();
    }
    cache.insert(key, shader);
}

/// Structural hash of a versioned D3D12 root-signature description (computed
/// before `D3D12SerializeVersionedRootSignature` so duplicate layouts skip COM
/// serialization, blob allocation, and `Vec<u8>` copying entirely).
fn root_signature_key(
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&(flags.0 as u32).to_le_bytes());
    h.update(&(params.len() as u32).to_le_bytes());
    for p in params {
        h.update(&p.ParameterType.0.to_le_bytes());
        h.update(&p.ShaderVisibility.0.to_le_bytes());
        // SAFETY: union arm is selected strictly by `p.ParameterType`.
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    h.update(&t.NumDescriptorRanges.to_le_bytes());
                    if t.NumDescriptorRanges > 0 && !t.pDescriptorRanges.is_null() {
                        let rs = std::slice::from_raw_parts(
                            t.pDescriptorRanges,
                            t.NumDescriptorRanges as usize,
                        );
                        for r in rs {
                            for v in [
                                r.RangeType.0 as u32,
                                r.NumDescriptors,
                                r.BaseShaderRegister,
                                r.RegisterSpace,
                                r.Flags.0 as u32,
                                r.OffsetInDescriptorsFromTableStart,
                            ] {
                                h.update(&v.to_le_bytes());
                            }
                        }
                    }
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let c = p.Anonymous.Constants;
                    for v in [c.ShaderRegister, c.RegisterSpace, c.Num32BitValues] {
                        h.update(&v.to_le_bytes());
                    }
                }
                _ => {
                    let d = p.Anonymous.Descriptor;
                    for v in [d.ShaderRegister, d.RegisterSpace, d.Flags.0 as u32] {
                        h.update(&v.to_le_bytes());
                    }
                }
            }
        }
    }
    h.update(&(samplers.len() as u32).to_le_bytes());
    for s in samplers {
        for v in [
            s.Filter.0 as u32,
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
            s.MipLODBias.to_bits(),
            s.MaxAnisotropy,
            s.ComparisonFunc.0 as u32,
            s.BorderColor.0 as u32,
            s.MinLOD.to_bits(),
            s.MaxLOD.to_bits(),
            s.ShaderRegister,
            s.RegisterSpace,
            s.ShaderVisibility.0 as u32,
        ] {
            h.update(&v.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

struct SharedRootWithBytes(ID3D12RootSignature, std::sync::Arc<[u8]>);
// SAFETY: D3D12 root signatures are free-threaded immutable COM objects.
unsafe impl Send for SharedRootWithBytes {}
unsafe impl Sync for SharedRootWithBytes {}

/// A stage's translation: its program's quad mask variant, the one that reads
/// every table constant view through the lists, or its own.
fn translation(s: &Shader, kind: TranslationKind) -> Option<&Translated> {
    match kind {
        TranslationKind::Quad => s.quad_translated(),
        TranslationKind::Lists => s.lists_translated(),
        TranslationKind::Plain => s.translated(),
    }
}

/// The root parameters of `stages`' bindings, the ranges their tables point at
/// (alive until the root signature is made) and the stages bound. Past 64 dwords
/// the stages with root SRVs of table constant views read those through the
/// lists instead, as before they had them: a pipeline that fit then still fits.
fn bindings(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, TranslationKind)],
    hoist: bool,
) -> Option<(
    Vec<D3D12_ROOT_PARAMETER1>,
    Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    Vec<Stage>,
)> {
    let made = bindings_as(stages, &vec![false; stages.len()], hoist)?;
    let promoted: Vec<bool> = made.2.iter().map(|s| !s.plan.direct.is_empty()).collect();
    if root_dwords(&made.0) <= 64 || !promoted.contains(&true) {
        return Some(made);
    }
    bindings_as(stages, &promoted, hoist).or(Some(made))
}

/// [`bindings`] with the stages `lists` names reading through the lists.
fn bindings_as(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, TranslationKind)],
    lists: &[bool],
    hoist: bool,
) -> Option<(
    Vec<D3D12_ROOT_PARAMETER1>,
    Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    Vec<Stage>,
)> {
    // The root signature the translated shaders' bindings define.
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
    let mut bound = Vec::new();
    // On AMD, place every stage's user-data root constants ahead of all
    // root views so hot per-draw constants stay in the first user-data
    // SGPRs instead of spilling behind another stage's descriptors.
    let hoisted = if hoist {
        let wanted = stages
            .iter()
            .zip(lists)
            .map(|(&(shader, visibility, kind), &lists)| {
                Some((
                    translation(shader, kind.with_lists(lists))?
                        .host
                        .user_data_dwords(),
                    visibility,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        hoist_user_data(&mut params, &wanted)
    } else {
        vec![None; stages.len()]
    };
    for (k, (&(shader, visibility, base_kind), &lists)) in stages.iter().zip(lists).enumerate() {
        let kind = base_kind.with_lists(lists);
        let translated = translation(shader, kind)?;
        let t = &translated.host;
        let mut stage = Stage {
            shader: shader.clone(),
            user_data: hoisted[k],
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            walks_listed: !t
                .root_srvs
                .iter()
                .any(|&s| luna_shader::emit::sites::is_rtas_slot(s))
                && u64::from_str_radix(&shader.hash, 16)
                    .is_ok_and(luna_shader::emit::sites::listed),
            heap_structures: crate::shader_replace::heap_structures(&shader.hash),
            kind,
            plan: Plan::of(translated),
        };
        let dwords = t.user_data_dwords();
        if dwords > 0 && stage.user_data.is_none() {
            stage.user_data = Some((params.len() as u32, dwords));
            params.push(user_data_param(dwords, visibility));
        }
        for (slots, kind, out) in [
            (
                &t.root_cbvs,
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &mut stage.root_cbvs,
            ),
            (
                &t.root_srvs,
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &mut stage.root_srvs,
            ),
            (
                &t.root_uavs,
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &mut stage.root_uavs,
            ),
        ] {
            for &slot in slots {
                let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                // A one-view table: the title's root UAVs, a view of
                // the buffer's host copy whose size bounds the shader's
                // writes, and our table lists (`SLOT_TABLES`), which the
                // view of the scratch chunk bounds. Everything else is a
                // root descriptor: the title's root SRVs and constant
                // views, at their bytes in the host copy
                // (`crate::draw`), and ours (the tables of strides and
                // of raw view shifts, the directory of title memory by
                // address and its fault notes, ray tracing's).
                let tabled = if uav {
                    !(slot == luna_shader::emit::SLOT_FAULTS
                        || slot == luna_shader::emit::sites::SLOT_RT_COUNTS
                        || crate::rt::is_positions_slot(slot))
                } else {
                    kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == luna_shader::emit::SLOT_TABLES
                };
                if tabled {
                    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: if uav {
                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                        } else {
                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                        },
                        NumDescriptors: 1,
                        BaseShaderRegister: u32::from(slot),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                        OffsetInDescriptorsFromTableStart: 0,
                    }));
                    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                NumDescriptorRanges: 1,
                                pDescriptorRanges: range,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    continue;
                }
                out.push((slot, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: root_descriptor_flags(kind, slot),
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
        }
        bound.push(stage);
    }
    Some((params, ranges, bound))
}

/// The dwords one root parameter takes (D3D12 allows 64 in all): a table
/// one, a root view two, root constants their count.
fn root_param_cost(p: &D3D12_ROOT_PARAMETER1) -> u32 {
    match p.ParameterType {
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
        // SAFETY: the member of the union a parameter of that type has.
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => unsafe {
            p.Anonymous.Constants.Num32BitValues
        },
        _ => 2,
    }
}

/// The dwords `params` take of a root signature.
fn root_dwords(params: &[D3D12_ROOT_PARAMETER1]) -> u32 {
    params.iter().map(root_param_cost).sum()
}

/// Root-descriptor flags for a non-tabled root parameter:
/// - Provably read-only layer metadata root SRVs (`SLOT_STRIDES`, `SLOT_SHIFTS`)
///   use `DATA_STATIC_WHILE_SET_AT_EXECUTE` (their entries cannot mutate while an
///   executing command list reads them without racing the descriptor heap itself),
///   letting drivers (notably AMD `amdxc64`) cache metadata loads in scalar cache
///   without volatile coherence overhead.
/// - Title root CBVs (`D3D12_ROOT_PARAMETER_TYPE_CBV`) stay `DATA_VOLATILE`
///   because 256B-aligned title CBVs can bind GPU-owned `shadow.buffer` memory
///   written by compute/copies while graphics root CBVs stay bound across `Sent`
///   deduplication.
/// - `SLOT_MEMORY` stays `DATA_VOLATILE` because `memory.rs` mutates the shared
///   CPU-mapped directory buffer concurrently while earlier lists run.
/// - Title root SRVs, ray-tracing TLAS SRVs (`SLOT_RTAS + k`), and all UAVs
///   stay `DATA_VOLATILE`.
fn root_descriptor_flags(kind: D3D12_ROOT_PARAMETER_TYPE, slot: u8) -> D3D12_ROOT_DESCRIPTOR_FLAGS {
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_SRV
            if matches!(
                slot,
                luna_shader::emit::SLOT_STRIDES | luna_shader::emit::SLOT_SHIFTS
            ) =>
        {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
        _ => D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    }
}

fn user_data_param(dwords: u32, visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: USER_DATA_SPACE,
                Num32BitValues: dwords,
            },
        },
        ShaderVisibility: visibility,
    }
}

/// Pushes one user-data root constants parameter per stage of `stages`
/// (`(dwords, visibility)`, none where `dwords == 0`) onto `params`, before
/// any root view, and returns each stage's `(root index, dwords)`.
pub(crate) fn hoist_user_data(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    stages: &[(u32, D3D12_SHADER_VISIBILITY)],
) -> Vec<Option<(u32, u32)>> {
    stages
        .iter()
        .map(|&(dwords, visibility)| {
            (dwords > 0).then(|| {
                let at = params.len() as u32;
                params.push(user_data_param(dwords, visibility));
                (at, dwords)
            })
        })
        .collect()
}

/// On AMD (`is_amd()`), place every stage's user-data root constants ahead of
/// any stage's root views. Temporary A/B kill-switch `LARP_ROOT_CONSTANTS_FIRST=0`
/// disables this for comparison; remove the env var once RX 9070 XT A/B confirms
/// the win. Never enabled when `!is_amd`.
fn constants_first(is_amd: bool) -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    is_amd
        && !*DISABLED
            .get_or_init(|| std::env::var_os("LARP_ROOT_CONSTANTS_FIRST").is_some_and(|v| v == "0"))
}

/// On AMD (`is_amd()`), set `D3D12_ROOT_SIGNATURE_FLAG_DENY_*_SHADER_ROOT_ACCESS`
/// for graphics stages absent from the pipeline. Temporary A/B kill-switch
/// `LARP_ROOT_DENY_UNUSED=0` disables this for comparison; remove the env var
/// once RX 9070 XT A/B confirms the win. Never enabled when `!is_amd`.
fn deny_unused_stages(is_amd: bool) -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    is_amd
        && !*DISABLED
            .get_or_init(|| std::env::var_os("LARP_ROOT_DENY_UNUSED").is_some_and(|v| v == "0"))
}

/// Root dwords one AMD graphics stage can take before the driver spills the
/// rest of its root arguments to memory: an estimate of the user-data SGPRs
/// left after the ones the driver keeps for itself (heap bases, spill table
/// pointer), not a documented limit. It only drives the debug note in
/// `note_root_cost`.
const ROOT_DWORD_BUDGET: u32 = 13;

/// `(total_dwords, max_stage_dwords)` across `params` using D3D12 root cost
/// rules (constants = `Num32BitValues`, descriptor table = 1, root view = 2).
pub(crate) fn root_cost(params: &[D3D12_ROOT_PARAMETER1]) -> (u32, u32) {
    let mut total = 0u32;
    let mut all = 0u32;
    let mut vs = 0u32;
    let mut ms = 0u32;
    let mut ps = 0u32;
    for p in params {
        let cost = root_param_cost(p);
        total += cost;
        match p.ShaderVisibility {
            D3D12_SHADER_VISIBILITY_ALL => all += cost,
            D3D12_SHADER_VISIBILITY_VERTEX => vs += cost,
            D3D12_SHADER_VISIBILITY_MESH => ms += cost,
            D3D12_SHADER_VISIBILITY_PIXEL => ps += cost,
            // Translated pipelines give geometry, hull, domain and
            // amplification no root parameter of their own, so the
            // per-stage maximum leaves them out; they still count in `total`.
            _ => {}
        }
    }
    let most = all + vs.max(ms).max(ps);
    (total, most)
}

fn note_root_cost(params: &[D3D12_ROOT_PARAMETER1]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static PIPELINES: AtomicU64 = AtomicU64::new(0);
    static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
    let n = PIPELINES.fetch_add(1, Ordering::Relaxed) + 1;
    let (total, most) = root_cost(params);
    if most > ROOT_DWORD_BUDGET {
        let over = OVER_BUDGET.fetch_add(1, Ordering::Relaxed) + 1;
        if over.is_power_of_two() {
            tracing::debug!(
                total_dwords = total,
                max_stage_dwords = most,
                budget = ROOT_DWORD_BUDGET,
                over_budget = over,
                pipelines = n,
                "amd root signature exceeds 13-dword user-data budget"
            );
        }
    }
}

/// The stages a graphics root signature denies root access to: those no
/// translated pipeline runs (hull, domain, amplification), plus any of vertex,
/// mesh, and pixel absent from `visible`. Geometry access is kept because
/// `rect_list_gs` may be attached after the root signature is created.
pub(crate) fn denied_stages(visible: &[D3D12_SHADER_VISIBILITY]) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let mut deny = D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
    for (stage, flag) in [
        (
            D3D12_SHADER_VISIBILITY_VERTEX,
            D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS,
        ),
        (
            D3D12_SHADER_VISIBILITY_MESH,
            D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS,
        ),
        (
            D3D12_SHADER_VISIBILITY_PIXEL,
            D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS,
        ),
    ] {
        if !visible.contains(&stage) {
            deny |= flag;
        }
    }
    deny
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
    deny: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, std::sync::Arc<[u8]>)> {
    use windows::core::Interface;
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let flags = input
        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
        | deny;

    // Fast path: match the structural description BEFORE calling
    // `D3D12SerializeVersionedRootSignature`, avoiding redundant COM serialization
    // and per-pipeline `Vec<u8>` copies (device raw address stays unique because
    // cached root signatures retain a device reference for process lifetime).
    type StructuralRoots = HashMap<(usize, [u8; 32]), SharedRootWithBytes>;
    static STRUCTURAL_ROOTS: LazyLock<RwLock<StructuralRoots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    let skey = root_signature_key(flags, params, samplers);
    if let Some(hit) = STRUCTURAL_ROOTS.read_or_poison().get(&(raw, skey)) {
        return Ok((hit.0.clone(), hit.1.clone()));
    }

    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!(
                    "host root signature: not serialized: {}",
                    String::from_utf8_lossy(text)
                );
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root = cached_root(device, bytes)?;
        let bytes_arc: std::sync::Arc<[u8]> = std::sync::Arc::from(bytes);
        let mut map = STRUCTURAL_ROOTS.write_or_poison();
        let kept = map
            .entry((raw, skey))
            .or_insert_with(|| SharedRootWithBytes(root, bytes_arc));
        Ok((kept.0.clone(), kept.1.clone()))
    }
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS
        .read_or_poison()
        .get(&raw)
        .and_then(|roots| roots.get(bytes))
    {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = ROOTS.write_or_poison();
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots
        .entry(raw)
        .or_default()
        .entry(bytes.to_vec())
        .or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn structural_root_signature_key_distinguishes_flags_params_and_samplers() {
        let range = [D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 4,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
            OffsetInDescriptorsFromTableStart: 0,
        }];
        let table = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: range.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        };
        let consts = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxAnisotropy: 1,
            ShaderRegister: 0,
            RegisterSpace: 1,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let k_base =
            root_signature_key(D3D12_ROOT_SIGNATURE_FLAG_NONE, &[table, consts], &[sampler]);
        let k_same =
            root_signature_key(D3D12_ROOT_SIGNATURE_FLAG_NONE, &[table, consts], &[sampler]);
        assert_eq!(k_base, k_same);

        let k_flags = root_signature_key(
            D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
            &[table, consts],
            &[sampler],
        );
        assert_ne!(k_base, k_flags);

        let mut sampler_diff = sampler;
        sampler_diff.MaxAnisotropy = 8;
        let k_sampler = root_signature_key(
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
            &[table, consts],
            &[sampler_diff],
        );
        assert_ne!(k_base, k_sampler);

        let mut consts_diff = consts;
        consts_diff.Anonymous.Constants.Num32BitValues = 8;
        let k_consts = root_signature_key(
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
            &[table, consts_diff],
            &[sampler],
        );
        assert_ne!(k_base, k_consts);
    }

    #[test]
    #[ignore = "requires a native D3D12 GPU"]
    fn structural_root_signature_cache_benchmark_on_gpu() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::core::Interface;
        let mut dev: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }
            .expect("D3D12CreateDevice");
        let dev = dev.expect("device");

        let ranges = [D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 8,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
            OffsetInDescriptorsFromTableStart: 0,
        }];
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 16,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let samplers = [D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 1,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        }];

        let (r0, b0) = root_signature(
            &dev,
            &params,
            &samplers,
            false,
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        )
        .expect("first root_signature");
        let (r1, b1) = root_signature(
            &dev,
            &params,
            &samplers,
            false,
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        )
        .expect("cached root_signature");
        assert_eq!(r0.as_raw(), r1.as_raw());
        assert_eq!(&*b0, &*b1);

        const N: usize = 20_000;
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: samplers.len() as u32,
                    pStaticSamplers: samplers.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        let t_before = std::time::Instant::now();
        for _ in 0..N {
            unsafe {
                let mut blob: Option<ID3DBlob> = None;
                D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).unwrap();
                let blob = blob.unwrap();
                let bytes = std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                );
                let _ = cached_root(&dev, bytes).unwrap();
            }
        }
        let before_ms = t_before.elapsed().as_secs_f64() * 1000.0;

        let t_after = std::time::Instant::now();
        for _ in 0..N {
            let _ = root_signature(
                &dev,
                &params,
                &samplers,
                false,
                D3D12_ROOT_SIGNATURE_FLAG_NONE,
            )
            .unwrap();
        }
        let after_ms = t_after.elapsed().as_secs_f64() * 1000.0;
        println!(
            "20,000 root_signature calls: serialize+cached_root = {before_ms:.2} ms | structural cache = {after_ms:.2} ms ({:.1}x)",
            before_ms / after_ms.max(1e-6)
        );
        assert!(after_ms < before_ms);
    }

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: c.as_ptr().cast(),
                    BytecodeLength: c.len(),
                }
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe {
                std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength)
            }
            .to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            (
                "mesh triangles",
                vec![Some(&ps[..]), Some(&vs[..])],
                "mesh state",
            ),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &borrowed, state),
                super::super::blobs::name(kind, &root, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &with_gs, state),
                super::super::blobs::name(kind, &root, &copies_gs, state),
            );
        }
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: constants,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: &param,
                    ..Default::default()
                },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                .to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }
                .expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>()
                .expect("factory")
                .EnumWarpAdapter()
        }
        .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (larp under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(
            a.as_raw(),
            b.as_raw(),
            "one root signature per device and bytes"
        );
        assert_ne!(
            a.as_raw(),
            cached_root(&hardware, &eight).expect("made").as_raw()
        );
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(
            cached_root(&hardware, b"not a root signature").is_err(),
            "a failure is not kept"
        );

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }
}

#[cfg(test)]
mod quad_mask_tests {
    use super::*;

    /// A state that takes the quad mask: depth test on, depth format 20
    /// (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT`), triangles, one sample.
    fn eligible() -> GraphicsState {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = true.into();
        g.depth_format = DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(3);
        g.samples.Count = 1;
        g
    }

    #[test]
    fn takes_quad_mask_accepts_depth_tested_single_sample_triangles() {
        assert!(eligible().takes_quad_mask());
    }

    #[test]
    fn takes_quad_mask_rejects_each_other_case() {
        let mut g = eligible();
        g.depth.DepthEnable = false.into();
        assert!(!g.takes_quad_mask(), "depth test off");

        let mut g = eligible();
        g.depth_format = DXGI_FORMAT(40); // D32_FLOAT
        assert!(!g.takes_quad_mask(), "other depth format");
        g.depth_format = DXGI_FORMAT(0);
        assert!(!g.takes_quad_mask(), "no depth format");

        for topology in [0, 1, 2, 4] {
            let mut g = eligible();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.takes_quad_mask(), "topology type {topology}");
        }

        for count in [2, 4, 8] {
            let mut g = eligible();
            g.samples.Count = count;
            assert!(!g.takes_quad_mask(), "{count} samples");
        }
    }

    #[test]
    fn the_default_state_does_not_take_the_quad_mask() {
        // Topology undefined and no depth format: not prewarmed.
        assert!(!GraphicsState::default().takes_quad_mask());
    }
}

#[cfg(test)]
mod input_layout_tests {
    use super::{Input, input_layout};

    #[test]
    fn groups_per_vertex_inputs_by_slot_and_preserves_order() {
        let (inputs, ranges) = input_layout(vec![
            Input {
                slot: 2,
                offset: 20,
                format: 1,
                per_instance: false,
            },
            Input {
                slot: 0,
                offset: 0,
                format: 1,
                per_instance: false,
            },
            Input {
                slot: 1,
                offset: 8,
                format: 1,
                per_instance: true,
            },
            Input {
                slot: 2,
                offset: 24,
                format: 1,
                per_instance: false,
            },
            Input {
                slot: 1,
                offset: 12,
                format: 1,
                per_instance: false,
            },
        ]);

        assert_eq!(ranges[0], (0, 1));
        assert_eq!(ranges[1], (1, 2));
        assert_eq!(ranges[2], (2, 4));
        assert_eq!(ranges[3], (4, 4));
        let slot_two = usize::from(ranges[2].0);
        assert_eq!(inputs[slot_two].offset, 20);
        assert_eq!(inputs[slot_two + 1].offset, 24);
    }
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    use luna_shader::emit::{DirectConstant, SLOT_DIRECT_BASE, SLOT_TABLES};
    use luna_shader::{ResourceType, UsedResource};

    #[test]
    fn root_dwords_count_constants_tables_and_root_views() {
        let param = |kind, values| D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: values,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            param(D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, 8),
            param(D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
            param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        assert_eq!(root_dwords(&params), 8 + 1 + 2 + 2 + 2);
        assert_eq!(root_cost(&params).0, root_dwords(&params));
    }

    /// The single-pass [`Plan::of`] grouping agrees with the former
    /// per-slot-filter body ([`Plan::of_reference`]) on LCG fixtures.
    #[test]
    fn plan_of_matches_reference_on_lcg_fixtures() {
        use luna_shader::RootType;
        use luna_shader::emit::sites;
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        for case in 0..200 {
            let mut host = luna_shader::emit::host::stub_ps();
            host.user_data = (0..next() % 24)
                .map(|_| {
                    let pick = next() % 5;
                    luna_shader::emit::UserData {
                        index: next() % 64,
                        slot: (next() % 6) as u8,
                        root: match pick {
                            0 => RootType::Table,
                            1 => RootType::Constants,
                            2 => RootType::Other(luna_shader::emit::USER_VIEW_BIAS),
                            3 => RootType::Other(
                                sites::USER_RTAS + next() % u32::from(sites::RTAS_VIEWS),
                            ),
                            _ => RootType::Other(9),
                        },
                        dword: next() % 8,
                    }
                })
                .collect();
            host.root_srvs = (0..next() % 5)
                .map(|_| match next() % 4 {
                    0 => luna_shader::emit::SLOT_TABLES,
                    1 => luna_shader::emit::SLOT_MEMORY,
                    2 => sites::SLOT_RTAS,
                    _ => (next() % 250) as u8,
                })
                .collect();
            host.direct_constants = (0..next() % 6)
                .map(|_| DirectConstant {
                    root_slot: SLOT_DIRECT_BASE + (next() % 4) as u8,
                    table_param: (next() % 6) as u8,
                    entry: next() % 5,
                    end: 40,
                })
                .collect();
            host.half_views = (0..next() % 10)
                .map(|_| ((next() % 6) as u8, (next() % 8) * 8))
                .collect();
            host.root_indexed_views = (0..next() % 8)
                .map(|_| luna_shader::resource::RootIndexedView {
                    table_slot: (next() % 6) as u8,
                    constant_slot: (next() % 4) as u8,
                    constant_dword: next() % 32,
                    byte_offset: (next() % 8) * 32,
                    shift: (next() % 8) as u8,
                })
                .collect();
            host.slot_views = (0..next() % 12)
                .map(|_| {
                    (
                        (next() % 6) as u8,
                        if next() % 7 == 0 {
                            luna_shader::emit::EVERY_ENTRY
                        } else {
                            next() % 150
                        },
                    )
                })
                .collect();
            host.constant_reads = (0..next() % 8)
                .map(|_| ((next() % 6) as u8, next() % 256, next() % 64, next() % 4))
                .collect();
            let kinds = [
                ResourceType::Srv,
                ResourceType::Cbv,
                ResourceType::Uav,
                ResourceType::Sampler,
                ResourceType::Other(3),
            ];
            let used = (0..next() % 30)
                .map(|_| {
                    let slot = (next() % 6) as u8;
                    UsedResource {
                        kind: kinds[(next() % 5) as usize],
                        root: if next() % 4 == 0 {
                            RootType::Constants
                        } else {
                            RootType::Table
                        },
                        table_offset_dwords: (next() % 6) * 8,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 4,
                        user_data: (next() % 8) as u8,
                        slot,
                    }
                })
                .collect();
            let t = Translated {
                host,
                used,
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced: false,
                dxil: std::sync::Mutex::new(None),
            };
            assert_eq!(Plan::of(&t), Plan::of_reference(&t), "case {case}");
        }
    }

    /// A stage's plan keeps its root SRVs of table constant views, and names
    /// their entries in no table's list: a table read only so has none.
    #[test]
    fn a_plan_lists_no_entry_read_through_a_root_srv_of_its_own() {
        let used = |slot, dwords, kind| UsedResource {
            kind,
            root: luna_shader::RootType::Table,
            table_offset_dwords: dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: slot,
            slot,
        };
        let mut host = luna_shader::emit::host::stub_ps();
        let d = DirectConstant {
            root_slot: SLOT_DIRECT_BASE,
            table_param: 1,
            entry: 2,
            end: 48,
        };
        host.root_srvs = vec![SLOT_TABLES, SLOT_DIRECT_BASE];
        host.direct_constants = vec![d];
        let t = Translated {
            host,
            used: vec![
                used(1, 0, ResourceType::Srv),
                used(1, 16, ResourceType::Cbv),
                used(2, 16, ResourceType::Cbv),
            ],
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            dxil: std::sync::Mutex::new(None),
        };
        let plan = Plan::of(&t);
        assert_eq!(plan.direct, [d]);
        assert!(plan.lists);
        assert_eq!(
            plan.tables.iter().map(|t| t.slot).collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(plan.tables[0].named, [Some(ResourceType::Srv)]);
        assert_eq!(plan.tables[1].named, [None, None, Some(ResourceType::Cbv)]);
        // Read through its root SRV alone: no table to list.
        let mut t = t;
        t.used
            .retain(|u| u.slot == 1 && u.kind == ResourceType::Cbv);
        t.host.root_srvs = vec![SLOT_DIRECT_BASE];
        let plan = Plan::of(&t);
        assert!(!plan.lists && plan.tables.is_empty() && plan.table_used.is_empty());
        assert_eq!(plan.direct, [d]);
    }

    /// A stage of 40 dwords beside one whose root SRVs of table constant views
    /// take 30 passes 64: that one reads them through the lists instead, as
    /// before they had root SRVs, and the pipeline fits. One that fits keeps them.
    #[test]
    fn stages_past_64_dwords_read_their_constant_views_through_the_lists() {
        let translated = |host| {
            let cell = OnceLock::new();
            let _ = cell.set(Some(Translated {
                host,
                used: Vec::new(),
                stores: false,
                stores_by_address: false,
                stores_images: false,
                threads: None,
                replaced: false,
                dxil: std::sync::Mutex::new(None),
            }));
            cell
        };
        let shader = |stage, host, lists| {
            Arc::new(Shader {
                stage,
                cull: false,
                hash: stage.to_owned(),
                full_hash: *blake3::hash(stage.as_bytes()).as_bytes(),
                stores_any: OnceLock::new(),
                builder_shader: OnceLock::new(),
                container: crate::pipeline::ContainerSlot::empty(),
                translated: translated(host),
                quad: OnceLock::new(),
                translation_state: std::sync::atomic::AtomicU8::new(
                    crate::pipeline::TRANSLATION_DONE,
                ),
                prequeued: std::sync::atomic::AtomicBool::new(true),
                lists: translated(lists),
            })
        };
        let user_data = |dwords: u32| {
            let mut s = luna_shader::emit::host::stub_ps();
            s.user_data = vec![luna_shader::emit::UserData {
                index: dwords - 1,
                slot: 0,
                root: luna_shader::RootType::Constants,
                dword: dwords - 1,
            }];
            s
        };
        let mut promoted = luna_shader::emit::host::stub_ps();
        promoted.root_srvs = (0..15).map(|k| SLOT_DIRECT_BASE + k).collect();
        promoted.direct_constants = (0..15)
            .map(|k| DirectConstant {
                root_slot: SLOT_DIRECT_BASE + k,
                table_param: 0,
                entry: u32::from(k),
                end: 16,
            })
            .collect();
        let mut lists = luna_shader::emit::host::stub_ps();
        lists.root_srvs = vec![SLOT_TABLES];
        let ps = shader("pixel", promoted, lists);

        let vs = shader("vertex", user_data(40), luna_shader::emit::host::stub_ps());
        let (params, _ranges, bound) = bindings(
            &[
                (&vs, D3D12_SHADER_VISIBILITY_VERTEX, TranslationKind::Plain),
                (&ps, D3D12_SHADER_VISIBILITY_PIXEL, TranslationKind::Plain),
            ],
            false,
        )
        .expect("translated");
        assert_eq!(root_dwords(&params), 40 + 1);
        assert_eq!(
            bound
                .iter()
                .map(|s| s.kind == TranslationKind::Lists)
                .collect::<Vec<_>>(),
            [false, true]
        );
        assert!(
            bound[1].plan.direct.is_empty()
                && bound[1].translated().host.root_srvs == [SLOT_TABLES]
        );

        let vs = shader("vertex", user_data(32), luna_shader::emit::host::stub_ps());
        let (params, _ranges, bound) = bindings(
            &[
                (&vs, D3D12_SHADER_VISIBILITY_VERTEX, TranslationKind::Plain),
                (&ps, D3D12_SHADER_VISIBILITY_PIXEL, TranslationKind::Plain),
            ],
            false,
        )
        .expect("translated");
        assert_eq!(root_dwords(&params), 32 + 30);
        assert!(bound[1].kind != TranslationKind::Lists && bound[1].plan.direct.len() == 15);
    }
}
