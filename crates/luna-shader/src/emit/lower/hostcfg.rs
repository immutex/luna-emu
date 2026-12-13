use super::*;

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
pub(super) static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Whether the host GPU supports SM 6.2 native 16-bit floating-point shader ops
/// (`D3D12_FEATURE_DATA_D3D12_OPTIONS4::Native16BitShaderOpsSupported`) on real
/// hardware (excluding WARP, whose `fptrunc float to half` truncates toward zero
/// and flushes subnormals).
pub(super) static HOST_NATIVE_F16: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    pub(super) static TEST_HOST_FLOAT_BITS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: override [`host_uses_native_f16`].
    pub(super) static TEST_HOST_NATIVE_F16: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_host_float_bits(bits: Option<u32>) -> Option<u32> {
    TEST_HOST_FLOAT_BITS.replace(bits)
}

pub(crate) fn resolve_host_float_bits(raw_bits: u32, is_nvidia: bool) -> u32 {
    if is_nvidia { raw_bits & 0b1111 } else { 0 }
}

/// Bitmask of enabled host float fast-paths (bit 0: FMax/FMin, bit 1: legacy_mul,
/// bit 2: two-constant med3 clamp, bit 3: hardware f32->f16 RTZ/RNE, native f16
/// min/max/med3, and dynamic med3 without NaN-payload checks). Opt-in on NVIDIA via
/// `LARP_HOST_FLOAT=1` (or bitmask `1..15`); defaults to `0` (off).
pub fn host_float_bits() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_HOST_FLOAT_BITS.get() {
        return bits & 0b1111;
    }
    pub(super) static ASKED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let bits = *ASKED.get_or_init(|| {
        crate::env_var("HOST_FLOAT")
            .ok()
            .and_then(|v| {
                let s = v.trim();
                if s == "0" || s.eq_ignore_ascii_case("off") {
                    Some(0)
                } else if s == "1" || s.eq_ignore_ascii_case("on") {
                    Some(0b1111)
                } else {
                    s.parse::<u32>().ok().map(|b| b & 0b1111)
                }
            })
            .unwrap_or(0)
    });
    resolve_host_float_bits(bits, HOST_NVIDIA.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether every host-wave meeting of a split wave64 program is kept, disabling the
/// `lds_left_out` optimization that leaves out a meeting where its dataflow believes no LDS
/// write lies since the halves last met. That drop is unsound when the analysis misses a
/// cross-half dependency, which leaves one host wave reading stale LDS the other half should
/// have supplied (RT-resolve dark-area glow and similar). Off by default (stock behaviour: the
/// drop stays on); `LARP_LDS_MEET_ALL=1` forces every meeting, as the Darner translator does
/// (it has no such drop). Slower but correct where the drop is wrong.
pub fn lds_meet_all_enabled() -> bool {
    pub(super) static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| resolve_lds_meet_all(crate::env_var("LDS_MEET_ALL").ok()))
}

/// `1`/`on` (trimmed, case-insensitive) enables [`lds_meet_all_enabled`]; anything else,
/// or unset, leaves the `lds_left_out` drop on.
pub(super) fn resolve_lds_meet_all(raw: Option<String>) -> bool {
    raw.is_some_and(|v| {
        let s = v.trim();
        s == "1" || s.eq_ignore_ascii_case("on")
    })
}

/// Whether the host GPU is NVIDIA's; see [`set_host_nvidia`].
pub(super) static HOST_NVIDIA: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// For tests on this thread: whether user-data rows add the host's zero
    /// ([`user_zero_wanted`]), whatever the host and the stage.
    pub(super) static TEST_USER_ZERO: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// For tests on this thread: whether the host is NVIDIA's for [`user_zero_wanted`], whatever
    /// [`set_host_nvidia`] said (the stage still decides, as on a real host).
    pub(super) static TEST_HOST_NVIDIA: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the host GPU is NVIDIA's: its graphics stages add the host's zero to their
/// user-data rows (`super::shader::USER_ZERO` says why).
pub fn set_host_nvidia(nvidia: bool) {
    HOST_NVIDIA.store(nvidia, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host packs each raw view's shift into bits `28..29` of its
/// non-`BYTES_IN_HEAP` `t252` (`SLOT_TABLES`) word (`lower::listed_shift` then
/// decodes it there instead of loading `t253`/`SLOT_SHIFTS` per raw access).
/// Off by default until `luna-gpu` writes those bits (`pack_table_word` in its
/// `draw.rs` list building, `HostHeap::shift_of` in `descriptors/host.rs`): a
/// translation made with it on reads shift 0 from an unpacked word. The host
/// must call [`set_pack_table_shifts`] once at device startup, before any
/// translation, and keep it set for the process; the shader cache otherwise
/// cannot tell the two forms apart.
pub(super) static PACK_TABLE_SHIFTS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`pack_table_shifts_on`], whatever the setter said.
    pub(super) static TEST_PACK_TABLE_SHIFTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tells the translator the host packs raw-view shifts into `t252` words
/// ([`PACK_TABLE_SHIFTS`]); see there for when to call it.
pub fn set_pack_table_shifts(on: bool) {
    PACK_TABLE_SHIFTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_pack_table_shifts`] is in effect (in a test, what it set for
/// its thread alone in [`TEST_PACK_TABLE_SHIFTS`]).
pub(super) fn pack_table_shifts_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PACK_TABLE_SHIFTS.get() {
        return on;
    }
    PACK_TABLE_SHIFTS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn set_test_pack_table_shifts(on: Option<bool>) -> Option<bool> {
    TEST_PACK_TABLE_SHIFTS.replace(on)
}

/// Whether the host GPU is NVIDIA's ([`set_host_nvidia`]).
pub fn host_nvidia() -> bool {
    HOST_NVIDIA.load(std::sync::atomic::Ordering::Relaxed)
}

/// Default for [`ps_keep_waterfall_enabled`]; set once at device startup
/// (`true` only on Windows AMD GPUs without native `SV_Barycentrics`, i.e.
/// RDNA 1 / RX 5000).
pub(super) static PS_KEEP_WATERFALL_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_PS_KEEP_WATERFALL: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Sets the host default for [`ps_keep_waterfall_enabled`].
pub fn set_ps_keep_waterfall_default(on: bool) {
    PS_KEEP_WATERFALL_DEFAULT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether pixel shaders keep the console's own bounded waterfall loops instead
/// of collapsing `offset_at` loops into `createHandleFromHeap(..., nonUniform=true)`.
///
/// On Windows AMD RDNA 1 (`amdxc64.dll`), `createHandleFromHeap(..., nonUniform=true)`
/// feeding implicit-LOD `dx.op.sample` / `sampleBias` triggers a WQM waterfall
/// deadlock (`DXGI_ERROR_DEVICE_HUNG` `0x887A0006`, `PAGE FAULT: NONE`, #417).
/// Keeping the console's bounded waterfall loop keeps `nonUniform=false` with
/// pixel-exact per-lane sampling. Default ON on Windows AMD without native
/// `SV_Barycentrics` (RDNA 1), OFF elsewhere, overrideable via
/// `LARP_PS_KEEP_WATERFALL=0|1`.
pub fn ps_keep_waterfall_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_PS_KEEP_WATERFALL.get() {
        return v;
    }
    // The env override is parsed once (like the sibling flags): this is
    // read per heap handle. The device-startup default stays live.
    static OVERRIDE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let override_val = OVERRIDE.get_or_init(|| {
        crate::env_var_os("PS_KEEP_WATERFALL").and_then(|v| v.to_str().map(str::to_owned))
    });
    ps_keep_waterfall_for(
        PS_KEEP_WATERFALL_DEFAULT.load(std::sync::atomic::Ordering::Relaxed),
        override_val.as_deref(),
    )
}

pub(crate) fn ps_keep_waterfall_for(default: bool, override_val: Option<&str>) -> bool {
    match override_val.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") => {
            true
        }
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => {
            false
        }
        _ => default,
    }
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`f16_rtz_native`] on or off, whatever the environment and host.
    static TEST_F16_RTZ_NATIVE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_f16_rtz_native(on: Option<bool>) -> Option<bool> {
    TEST_F16_RTZ_NATIVE.replace(on)
}

/// Whether f32 -> f16 conversions rounded toward zero (`v_cvt_pkrtz_f16_f32`, and
/// 16-bit results where MODE says toward zero) use the host's own
/// `dx.op.legacyF32ToF16` instead of ~25 integer instructions on the bits
/// (`LUNA_F16_RTZ_NATIVE=1` or `on`; off by default; NVIDIA only). D3D lets
/// `f32tof16` round toward zero and NVIDIA's does; a NaN's payload is put back as the
/// bit path keeps it. One of [`crate::SWITCHES`].
pub fn f16_rtz_native() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_RTZ_NATIVE.get() {
        return on;
    }
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        crate::env_var("F16_RTZ_NATIVE").is_ok_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("on")
        })
    }) && host_nvidia()
}

/// Whether a program of `stage` adds the host's zero to its user-data rows: on NVIDIA, in the
/// stages of a graphics pipeline (`super::shader::USER_ZERO`); compute programs and other
/// GPUs read their rows as before.
pub(super) fn user_zero_wanted(stage: HwStage) -> bool {
    #[cfg(test)]
    if let Some(wanted) = TEST_USER_ZERO.get() {
        return wanted;
    }
    #[cfg(test)]
    if let Some(nvidia) = TEST_HOST_NVIDIA.get() {
        return user_zero_for(nvidia, stage);
    }
    user_zero_for(host_nvidia(), stage)
}

/// [`user_zero_wanted`] on a host that is NVIDIA's (`nvidia`) or not.
pub(super) fn user_zero_for(nvidia: bool, stage: HwStage) -> bool {
    nvidia && stage != HwStage::Cs
}
/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

/// What [`set_host_max_wave`] set (in a test, what it set for its thread
/// alone in [`TEST_HOST_WAVE`]).
pub(crate) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: the host's widest wave, whatever [`set_host_max_wave`]
    /// said. Both [`host_max_wave`] and [`host_uses_wave32`] read it, so they agree.
    pub(crate) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Enables or disables SM 6.2 native `half` (`f16`) lowering for round-to-nearest-even
/// 16-bit floating-point arithmetic and conversions.
pub fn set_host_uses_native_f16(enabled: bool) {
    HOST_NATIVE_F16.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether lowering emits SM 6.2 native `half` (`f16`) operations.
pub fn host_uses_native_f16() -> bool {
    #[cfg(test)]
    if let Some(native) = TEST_HOST_NATIVE_F16.get() {
        return native;
    }
    HOST_NATIVE_F16.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    /// See [`take_needs`].
    pub(super) static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_console_branches`].
    pub(super) static CONSOLE_BRANCHES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves`].
    pub(super) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_idle_lds_reads`].
    pub(super) static IDLE_LDS_READS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(super) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_made`].
    pub(super) static MADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with their first-lane
/// reads of values made of scalars alone given as what the scalars make ([`super::made`]):
/// no wave operation and no exchange between the two host waves for those. Exact; asked for
/// per program (`super::by_hash`), so that every other program's translation stays as it is.
pub(crate) fn with_made<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&MADE, true, f)
}

/// Whether [`with_made`] holds on this thread.
pub(crate) fn made_on() -> bool {
    MADE.get()
}

/// Runs `f` with the lowering of a program taken as the console runs it
/// ([`super::by_hash::Rule::ConsoleBranches`]): a console wave as two host waves that exchange,
/// with the rules that keep the exchanges (two group barriers each) to the values that do
/// depend on the other half. Those rules are only on here, so every other program is lowered
/// as before.
pub(crate) fn with_console_branches<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&CONSOLE_BRANCHES, true, f)
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(crate) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&LOCAL_ANY, true, || with_local_waves(f))
}

/// Runs `f` with (`on`) the LDS reads of lanes outside EXEC kept inside the group's memory:
/// such a lane reads dword 0, where it otherwise reads at whatever its address register
/// holds (the result is dropped either way; `Lower::ds`). For the programs
/// [`super::by_hash::idle_lds_reads`] names, so that every other program is lowered as
/// before.
pub(crate) fn with_idle_lds_reads<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&IDLE_LDS_READS, on, f)
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(crate) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&LOCAL_WAVES, true, f)
}

/// The refusal of a descriptor load that no instruction uses.
pub(crate) const ONLY_DATA: &str = "a descriptor read only as data";

thread_local! {
    /// See [`with_measured_descriptors`].
    pub(super) static MEASURED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with descriptor loads no instruction uses taken for what the program reads
/// them as: eight-dword loads as 2D images whose size it reads (Trexies/VIwork
/// c62ce6f6, 5b18c7ed: the title's PS_PuddleDetect programs), four-dword loads as
/// buffers whose record count or title address it reads (the title's
/// CS_TraceShadowRays programs, which take a buffer descriptor's address at a computed
/// table index and read through it). Only for programs refused otherwise: a refused
/// load is harmless where nothing needs its dwords, and those programs must keep
/// translating as they did.
pub(crate) fn with_measured_descriptors<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&MEASURED, true, f)
}

thread_local! {
    /// See [`with_lane_pairs`].
    pub(super) static LANE_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_quad_mask`].
    pub(super) static QUAD_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_lists`].
    pub(super) static LISTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with every table's constant view read through the lists
/// ([`super::translate_with_lists`]): none through a root SRV of its own ([`Direct`]).
pub(crate) fn with_lists<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&LISTS, true, f)
}

/// Runs `f` with pixel programs lowered as their quad mask variant
/// ([`super::translate_quad_masked`]): the program begins by killing the pixel
/// whose bit of the [`super::shader::USER_QUAD_MASK`] dword is clear, reads
/// `SV_Position` for it (declared if the program does not), and is not
/// depth-tested before it runs (a killed pixel must not write depth or
/// stencil). Every table's constant view is read through the lists
/// ([`with_lists`]): a quad mask stage has no other translation to fall back
/// to past the root signature's 64 dwords (`luna-gpu`'s `host::bindings`).
/// Every other translation is as before.
pub(crate) fn with_quad_mask<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&QUAD_MASK, true, || with_lists(f))
}

/// Runs `f` with console wave64 compute programs lowered as for a host of 64-lane waves and
/// then rewritten so that every host thread carries console lanes `n` and `n + 32`
/// ([`super::shader::Shader::pair_lanes`]): a host wave of 32 then is a whole console wave.
/// For the program as the console runs it (every branch on a lane mask taken by the wave,
/// [`crate::structure::structure_wide`]); other programs are refused by the rewrite.
pub(crate) fn with_lane_pairs<R>(f: impl FnOnce() -> R) -> R {
    crate::ir::with_flag(&LANE_PAIRS, true, f)
}

/// Whether an instruction of this name samples with implicit derivatives, which the console
/// takes from the lanes of a quad (in a compute program: [`Lower::quad_lanes`]).
pub(super) fn implicit_derivatives(name: &str) -> bool {
    matches!(
        name,
        "image_sample"
            | "image_sample_o"
            | "image_sample_cl"
            | "image_sample_b"
            | "image_sample_b_cl"
    )
}

/// Whether a `ds_swizzle_b32` of this offset reads within each quad: its 2-bit selectors, or
/// and/or/xor masks that keep a lane's quad bits (2..4) and change only the two below.
pub(super) fn quad_swizzle(offset: u32) -> bool {
    offset & 0x8000 != 0 || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4
}

/// The instructions of `p` (a program of `stage`) that read other lanes as the console's
/// lanes, by kind: a pixel program's reads within its quads (`ds_swizzle` and DPP quad
/// permutations: [`Lower::quad_read`]); a compute program's samples with implicit derivatives
/// ([`Lower::quad_lanes`]); its `ds_bpermute_b32` in a wave of 64 (each half on its own).
pub(crate) fn lane_reads(p: &Program, stage: HwStage, wave64: bool) -> [usize; 3] {
    let mut n = [0; 3];
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let name = inst.name();
        match (stage, &inst.fields) {
            (
                HwStage::Ps,
                Fields::Ds {
                    offset0, offset1, ..
                },
            ) if name == "ds_swizzle_b32" => {
                n[0] += usize::from(quad_swizzle(u32::from(*offset0) | u32::from(*offset1) << 8));
            }
            (HwStage::Ps, Fields::Valu(v)) => {
                n[0] += usize::from(matches!(v.dpp, Some(Dpp::Row { ctrl: 0..=0xFF, .. })));
            }
            (HwStage::Cs, _) if implicit_derivatives(name) => n[1] += 1,
            (HwStage::Cs, _) if wave64 && name == "ds_bpermute_b32" => n[2] += 1,
            _ => {}
        }
    }
    n
}

/// Whether lowering uses the forms for an adapter limited to 32 lanes.
pub fn host_uses_wave32() -> bool {
    // (lane pairs: lowered for waves of 64, which the pairing then makes of the host's)
    if LANE_PAIRS.get() {
        return false;
    }
    host_max_wave() == 32
}

/// Whether the host's waves are not of 32 lanes (AMD's are of 64; not yet
/// known, as in `larp translate` without a device, counts as 64), whatever
/// lane pairing makes of them. The constant-read changes measured only on
/// waves of 64 (RADV) apply there alone: [`Lower::shifted`]'s skipped wrap
/// check, [`Lower::raw_dwords`]' groups of four, [`Lower::helper_reads_own`]
/// outside loops and `Shader::bound`. Waves of 32 (NVIDIA, Intel) keep the
/// translation they had until those are measured there.
pub fn host_waves_of_64() -> bool {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes != 32;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed) != 32
}

pub(crate) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lds_meet_all_parses_only_1_and_on() {
        for (raw, want) in [
            (None, false),
            (Some(String::new()), false),
            (Some("0".into()), false),
            (Some("off".into()), false),
            (Some("yes".into()), false),
            (Some("2".into()), false),
            (Some("1".into()), true),
            (Some(" 1 ".into()), true),
            (Some("on".into()), true),
            (Some("ON".into()), true),
            (Some(" On ".into()), true),
        ] {
            assert_eq!(resolve_lds_meet_all(raw), want);
        }
    }
}
