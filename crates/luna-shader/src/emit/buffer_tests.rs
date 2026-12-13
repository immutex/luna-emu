//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient_f32`; VIctory da82e444). The method itself
//!   is checked for every code of every width it takes, on the CPU, by a
//!   model of the emitted exact-product split arithmetic.
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// A model of `Lower::norm_quotient_f32` (`w` in 2..=16): the exact-product
/// split `fa * hi + fa * lo` with unfused mul+add (the fused form is checked
/// bit-exact separately, in `lower/mem.rs` `norm_quotient_tests`).
fn model_norm(a: u32, w: u32) -> u32 {
    let d = (1u64 << w) - 1;
    let inv = 1.0_f64 / (d as f64);
    let hi_bits = (inv as f32).to_bits() & !((1u32 << w) - 1);
    let hi = f32::from_bits(hi_bits);
    let lo = (inv - f64::from(hi)) as f32;
    let fa = a as f32;
    ((fa * hi) + (fa * lo)).to_bits()
}

/// The bits of the float nearest to `a / d`, ties to even, by exact
/// integer comparison of the candidates around the host's quotient.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let f = (f64::from(a) / f64::from(d)) as f32;
    // |m * 2^e * d - a| as an exact rational over 2^-e: compare
    // |m * d - a * 2^-e| at a common scale (the floats here lie in (0, 1)).
    let error = |bits: u32| -> u128 {
        let (exp, frac) = (bits >> 23 & 0xFF, bits & 0x7F_FFFF);
        let m = u128::from(frac | 0x80_0000);
        let k = 150 - exp; // value = m / 2^k
        let lhs = m * u128::from(d);
        let rhs = u128::from(a) << k;
        lhs.abs_diff(rhs)
    };
    let b = f.to_bits();
    let mut best = b;
    for c in [b - 1, b + 1] {
        let (ec, eb) = (error(c), error(best));
        if ec < eb || (ec == eb && c & 1 == 0) {
            best = c;
        }
    }
    best
}

/// Every code of every width from 2 to 16 gives the nearest float by the
/// exact-product split (`norm_quotient_f32`).
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 2..=16u32 {
        let d = (1u32 << w) - 1;
        for a in 0..d {
            let want = nearest(a, d);
            let got = model_norm(a, w);
            assert_eq!(
                got, want,
                "norm_quotient_f32: {w}-bit code {a}: {got:#010x}, want {want:#010x}"
            );
        }
    }
}

/// A model of `Lower::f16_bits` to nearest even, on the bits as it emits them.
fn model_f16_bits(x: u32) -> u32 {
    let sign = x >> 16 & 0x8000;
    let a = x & 0x7FFF_FFFF;
    if a > 0x7F80_0000 {
        return sign | 0x7E00 | (a >> 13 & 0x3FF);
    }
    let r = if a < 0x3880_0000 {
        let e = a >> 23;
        let s = (126 - e).min(31);
        let mant = if e == 0 { 0 } else { a & 0x7F_FFFF | 0x80_0000 };
        let q = mant >> s;
        let half = mant >> (s - 1) & 1;
        let rest = u32::from(mant & ((1 << (s - 1)) - 1) != 0);
        q + (half & (rest | q & 1))
    } else if a == 0x7F80_0000 {
        0x7C00
    } else {
        let rebased = a.wrapping_sub(0x3800_0000);
        let normal = rebased.wrapping_add(0xFFF).wrapping_add(rebased >> 13 & 1) >> 13;
        normal.min(0x7C00)
    };
    r | sign
}

/// The f16 IEEE 754 rounds `x` to, ties to even (in f64, exact for these), a
/// NaN as RDNA2 quiets it: the top of its payload, its sign.
fn ieee_f16(x: u32) -> u32 {
    let sign = x >> 16 & 0x8000;
    let f = f32::from_bits(x);
    if f.is_nan() {
        return sign | 0x7E00 | (x >> 13 & 0x3FF);
    }
    // The half's binade (subnormals that of 2^-14), and its unit in the last place.
    let exp = ((x >> 23 & 0xFF) as i32 - 127).max(-14);
    if exp > 15 {
        return sign | 0x7C00;
    }
    let units = (f64::from(f.abs()) / 2f64.powi(exp - 10)).round_ties_even() as u32;
    let bits = if exp == -14 && units < 1024 {
        units
    } else if units == 2048 {
        ((exp + 16) as u32) << 10
    } else {
        ((exp + 15) as u32) << 10 | (units - 1024)
    };
    sign | bits.min(0x7C00)
}

/// f32 bits for the f16 conversions: a stride over all of them, and in every
/// binade and sign the mantissas about the bits a half rounds off.
fn f16_cases() -> Vec<u32> {
    let mut xs: Vec<u32> = (0..=u32::MAX).step_by(65_521).collect();
    for sign in [0, 0x8000_0000] {
        for e in 0..=255u32 {
            for j in 0..23 {
                for m in [
                    1u32 << j,
                    (1 << j) - 1,
                    (1 << j) | 1,
                    3 << j,
                    0x7F_FFFF >> j,
                    0x7F_FFFF ^ (1 << j),
                ] {
                    xs.push(sign | e << 23 | (m & 0x7F_FFFF));
                }
            }
        }
    }
    xs
}

/// A model of `Lower::f16_bits` to nearest even as it emits it: the half's
/// units in the last place of the f32's binade (2^-24 below 2^-14) by an exact
/// power-of-two scale and `round_ne`, under the binade's exponent bits.
fn model_f16_bits_scaled(x: u32) -> u32 {
    let sign = x >> 16 & 0x8000;
    let a = x & 0x7FFF_FFFF;
    if a > 0x7F80_0000 {
        return sign | 0x7E00 | (a >> 13 & 0x3FF);
    }
    if a >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    let e = (a >> 23).max(113);
    let scale = f32::from_bits((264 - e) << 23);
    let units = (f32::from_bits(a) * scale).round_ties_even() as u32;
    sign | (((e - 113) << 10) + units)
}

/// `f16_bits`'s nearest-even bits, on the bits as before and by `round_ne` as
/// now, are IEEE 754's for every class: normals, half subnormals, f32
/// denormals, overflow, infinities and NaNs.
#[test]
fn f16_bits_to_nearest_even_are_ieee_754s() {
    for x in f16_cases() {
        let want = ieee_f16(x);
        assert_eq!(
            model_f16_bits(x),
            want,
            "on the bits: {x:#010x} ({})",
            f32::from_bits(x)
        );
        assert_eq!(
            model_f16_bits_scaled(x),
            want,
            "by round_ne: {x:#010x} ({})",
            f32::from_bits(x)
        );
    }
    for (f, want) in [
        (65504.0f32, 0x7BFF),
        (65519.99, 0x7BFF),
        (65520.0, 0x7C00),
        (2f32.powi(-24), 1),
        (2f32.powi(-25), 0),
    ] {
        assert_eq!(ieee_f16(f.to_bits()), want, "{f}");
    }
    assert_eq!(
        ieee_f16(0x8000_0001),
        0x8000,
        "an f32 denormal is a zero of its sign"
    );
    assert_eq!(
        ieee_f16(0xFFC0_1234),
        0xFE00,
        "a NaN keeps its sign and payload's top"
    );
}

#[cfg(windows)]
mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24
                | (op as u32 >> 3 & 1) << 21
                | (srsrc as u32 >> 2 & 0x1F) << 16
                | (vdata as u32) << 8,
        ]
    }

    /// VOP2 `op vdst, src0, vsrc1`.
    const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// f32 bit patterns for f16 conversion tests: a sweep of all of them, and per
    /// exponent and sign the mantissas at each bit edge (ties, denormal and overflow edges).
    fn f16_rtz_cases() -> Vec<u32> {
        let mut xs: Vec<u32> = (0..=u32::MAX).step_by(65_521).collect();
        for sign in [0, 0x8000_0000] {
            for e in 0..=255u32 {
                for j in 0..23 {
                    for m in [
                        1u32 << j,
                        (1 << j) - 1,
                        (1 << j) | 1,
                        3 << j,
                        0x7F_FFFF >> j,
                        0x7F_FFFF ^ (1 << j),
                    ] {
                        xs.push(sign | e << 23 | (m & 0x7F_FFFF));
                    }
                }
            }
        }
        xs
    }

    /// Whether the default hardware adapter is NVIDIA's (PCI vendor 0x10DE).
    fn hardware_is_nvidia() -> bool {
        // SAFETY: plain DXGI calls with valid out pointers.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return false;
            };
            factory
                .EnumAdapters1(0)
                .and_then(|a| a.GetDesc1())
                .is_ok_and(|d| d.VendorId == 0x10DE)
        }
    }

    /// `LUNA_F16_RTZ_NATIVE`: the host's `legacyF32ToF16` gives the bits the bit path
    /// gives toward zero (`v_cvt_pkrtz_f16_f32`), on the hardware (and WARP), for every
    /// class of f32.
    #[test]
    fn f16_rtz_native_matches_the_bit_path() {
        let body = [vop2(0x02f, 0, vgpr(1), 2)];
        let cases: Vec<[u32; 4]> = f16_rtz_cases()
            .chunks(2)
            .map(|p| [p[0], *p.get(1).unwrap_or(&0), 0, 0])
            .collect();
        let bits = build_valu_cs(&body);
        let was = lower::set_test_f16_rtz_native(Some(true));
        let native = build_valu_cs(&body);
        lower::set_test_f16_rtz_native(was);
        assert_ne!(bits.dxil, native.dxil, "the switch changes nothing");
        // The switch only acts on NVIDIA (`host_nvidia`); another vendor's conversion may
        // round to nearest (D3D leaves it to the hardware), so only NVIDIA's hardware and
        // WARP are compared.
        let compared = |backend: &str| backend != "hardware" || hardware_is_nvidia();
        let mut want = std::collections::HashMap::new();
        run_cases(&bits, &cases, |backend, case, got| {
            want.insert((backend.to_owned(), case), got);
        });
        let mut bad: Vec<String> = Vec::new();
        run_cases(&native, &cases, |backend, case, got| {
            if !compared(backend) {
                return;
            }
            let w = want[&(backend.to_owned(), case)];
            for (half, x) in [(0, case[0]), (16, case[1])] {
                let (g, e) = (got >> half & 0xFFFF, w >> half & 0xFFFF);
                if g != e && bad.len() < 40 {
                    bad.push(format!(
                        "{backend}: {x:#010x} ({}) native {g:#06x} bits {e:#06x}",
                        f32::from_bits(x)
                    ));
                }
            }
        });
        assert!(
            bad.is_empty(),
            "{} mismatches:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(
        op: u8,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        idxen: bool,
        byte_off: u16,
    ) -> [u32; 2] {
        [
            0x38 << 26
                | (op as u32 >> 7 & 1) << 25
                | (op as u32 & 0x7F) << 18
                | (idxen as u32) << 13
                | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            (soffset as u32) << 25,
        ]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, None, |_| {})
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
    ) -> HostShader {
        build_cs_full(body, heap, threads, wave64, emitted, None, |_| {})
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(
            body,
            heap,
            [1, 1, 1],
            false,
            false,
            extra_uav.map(|d| (d, ResourceType::Uav)),
            check,
        )
    }

    fn build_cs_full(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
        extra: Option<(u32, ResourceType)>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some((table_offset_dwords, kind)) = extra {
            native.used.push(UsedResource {
                table_offset_dwords,
                kind,
                ..native.used[0]
            });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads,
            });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        if emitted {
            let c = crate::dxbc::Container {
                digest: [0; 16],
                version: (0, 0),
                size: 0,
                parts: Vec::new(),
                raw: &[],
            };
            let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
        let l = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        check(&l);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views.clone(),
            half_views: l.half_views,
            half_accesses: l.half_accesses,
            lds_meetings: l.lds_meetings,
            constant_reads: l.constant_reads,
            slot_views: l.slot_views,
            direct_constants: l.direct_constants,
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, UINT_BUFFER, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some(UINT_BUFFER[0].1),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some(480), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (
                            format!("dx.op.bufferStore.{ty}"),
                            [0x100a, format],
                            Some(15)
                        ),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// One GPU test at a time (several at once on WARP have hung or
    /// crashed the test process in cool_fox's runs).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) =
                        factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of_val(&sm) as u32,
                )
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    fn buffer(
        device: &ID3D12Device,
        bytes: u64,
        heap: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES {
            Type: heap,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe {
            device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)
        }
        .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    fn transition(
        r: &ID3D12Resource,
        from: D3D12_RESOURCE_STATES,
        to: D3D12_RESOURCE_STATES,
    ) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a view of `format` (`view` says which), and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there.
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        elements: u32,
        stride: u32,
        view: TestView,
    }

    /// The view at [`Typed::slot`].
    #[derive(Clone, Copy)]
    enum TestView {
        /// An unordered view of the buffer from byte 64 (for stores; the
        /// translation reads a view the program picks from the heap and does
        /// not write as a shader resource).
        Store,
        /// A shader resource view of other memory whose first dwords are these.
        Read([u32; 4]),
        /// A shader resource view of a one-row texture `width` wide at level
        /// 0, with `levels` levels, whose texel x holds x at every level (so a
        /// sample tells which texel it read).
        Texture { width: u32, levels: u16 },
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(
        host: &Host,
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
    ) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(
                device,
                256,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let zeros = buffer(
                device,
                1 << 16,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let back = buffer(
                device,
                4 * n.max(1),
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + k * step,
                };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(
                device,
                1 << 16,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut p = std::ptr::null_mut();
            strides
                .Map(0, None, Some(&mut p))
                .map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = Vec::new();
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + t.slot as usize * step,
                };
                match t.view {
                    TestView::Texture { width, levels } => {
                        let desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(width),
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: levels,
                            Format: t.format,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            ..Default::default()
                        };
                        let props = D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        };
                        let mut tex: Option<ID3D12Resource> = None;
                        device
                            .CreateCommittedResource(
                                &props,
                                D3D12_HEAP_FLAG_NONE,
                                &desc,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                None,
                                &mut tex,
                            )
                            .map_err(|e| e.to_string())?;
                        let tex = tex.ok_or("a texture")?;
                        for mip in 0..levels {
                            let width = (width >> mip).max(1);
                            let pitch = (4 * width).next_multiple_of(256);
                            let up = buffer(
                                device,
                                u64::from(pitch),
                                D3D12_HEAP_TYPE_UPLOAD,
                                D3D12_RESOURCE_STATE_GENERIC_READ,
                            );
                            let mut q = std::ptr::null_mut();
                            up.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                            for x in 0..width {
                                q.cast::<f32>().add(x as usize).write(x as f32);
                            }
                            up.Unmap(0, None);
                            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: t.format,
                                    Width: width,
                                    Height: 1,
                                    Depth: 1,
                                    RowPitch: pitch,
                                },
                            };
                            let src = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: borrowed pointers the copy never releases.
                                pResource: std::mem::transmute_copy(&up),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    PlacedFootprint: footprint,
                                },
                            };
                            let dst = D3D12_TEXTURE_COPY_LOCATION {
                                // SAFETY: as above.
                                pResource: std::mem::transmute_copy(&tex),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    SubresourceIndex: mip.into(),
                                },
                            };
                            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                            _source.push(up);
                        }
                        list.ResourceBarrier(&[transition(
                            &tex,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        )]);
                        device.CreateShaderResourceView(&tex, None, at);
                        _source.push(tex);
                    }
                    TestView::Store => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV {
                                    FirstElement: 8,
                                    NumElements: t.elements,
                                    ..Default::default()
                                },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    TestView::Read(words) => {
                        let b = buffer(
                            device,
                            256,
                            D3D12_HEAP_TYPE_UPLOAD,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                        );
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 4);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV {
                                    FirstElement: 0,
                                    NumElements: t.elements,
                                    Flags: if t.format == DXGI_FORMAT_R32_TYPELESS {
                                        D3D12_BUFFER_SRV_FLAG_RAW
                                    } else {
                                        D3D12_BUFFER_SRV_FLAG_NONE
                                    },
                                    ..Default::default()
                                },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source.push(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(
                            device,
                            1 << 16,
                            D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        );
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 4 * i as u64, &target, 0, 4);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
        let _one = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        if ran == 0 {
            // Skipping silently on a machine without a device is fine
            // locally; in CI it must fail loud instead of passing empty.
            assert!(
                std::env::var_os("CI").is_none(),
                "no SM 6.6 device ran any case in CI"
            );
            eprintln!("no SM 6.6 device; skipped");
        }
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [
            1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE,
            0xFFFF,
        ];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(
                    got,
                    want.to_bits(),
                    "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}"
                );
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [
            (1u8, 8u32, false),
            (7, 16, false),
            (2, 8, true),
            (8, 16, true),
            (50, 10, false),
            (51, 10, true),
        ] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits)
                .iter()
                .map(|&a| [a, 0, 0, 0])
                .collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d {
                    1.0f32.to_bits()
                } else {
                    super::nearest(m, d)
                };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(
                    got, want,
                    "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}"
                );
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits)
                .iter()
                .map(|&a| [a, 0, 0, 0])
                .collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [
            mubuf(0x0C, 0, 0, 8, false, 64),
            mubuf(0x0C, 0, 0, 8, false, 68),
        ];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (
                DXGI_FORMAT_R16G16B16A16_UINT,
                8 | VIEW_INTEGER,
                [0xBEEF_1234u32, 0x8001_7FFF],
            ),
            (
                DXGI_FORMAT_R16G16B16A16_SINT,
                8 | VIEW_INTEGER | VIEW_SIGNED,
                [0xBEEF_1234, 0x8001_7FFF],
            ),
            (
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                8,
                [0x4000_3C00, 0x3555_C200],
            ),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, view) in [
                    ("stored", 1u32, store, stores[k], TestView::Store),
                    (
                        "loaded",
                        2,
                        load,
                        loads[k],
                        TestView::Read([data[0], data[1], 0, 0]),
                    ),
                ] {
                    let typed = Typed {
                        slot,
                        format,
                        elements: 4,
                        stride,
                        view,
                    };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(
                        &program(access, out),
                        &[case],
                        Some(typed),
                        |backend, _, got| {
                            let want = data[k];
                            if got != want {
                                wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                            }
                        },
                    );
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// In a program `by_hash::ROUNDED_POINT_SAMPLES` names (the test stands in for one with
    /// an override), a point sample through an immediate sampler whose truncation bit is clear
    /// reads the texel a 1/256 grid of a texel rounds to (ties to even, then truncated): at
    /// u = n * (1 / w), the corners the title's shadow min/max mips read (the host read n - 1
    /// there for most n on NVIDIA), and below each edge by 1/1024 and 1/560 of a texel (texel
    /// n) and by 1/480 and 1/256 (texel n - 1). Any truncating host, WARP too, reads n - 1 at
    /// the first two without the move, and a step outside 1/560 to 1/480 misses one pair. Each
    /// at the level the host reads: named (`image_sample_l`) or 0 (`image_sample_lz`), with the
    /// sampler's bias, within the sampler's levels, and within a view of fewer levels.
    /// (Upstream #4426.)
    #[test]
    fn point_samples_on_a_texel_edge_read_the_texel_after_it() {
        use super::super::by_hash::{Lowering, set_test_lowering};

        struct Restore(Option<Lowering>);
        impl Drop for Restore {
            fn drop(&mut self) {
                set_test_lowering(self.0);
            }
        }
        let listed = Lowering {
            rounded_points: true,
            ..Lowering::default()
        };
        let _restore = Restore(set_test_lowering(Some(listed)));
        // A 1D row in a 2D texture. Its mips have widths 80, 40 and 20.
        let typed = Typed {
            slot: 1,
            format: DXGI_FORMAT_R32_FLOAT,
            elements: 4,
            stride: 0,
            view: TestView::Texture {
                width: 80,
                levels: 3,
            },
        };
        let mut wrong = Vec::new();
        // (`_lz`, named LOD, bias in 1/256 units, minimum mip, maximum mip, expected mip).
        for (lz, lod, bias, min_mip, max_mip, mip) in [
            (false, 0.0f32, 0, 0, 2, 0),
            (false, 2.0, 0, 0, 2, 2),
            (false, 0.5, 0, 0, 2, 1),
            (false, 0.0, 512, 0, 2, 2),
            (false, 0.0, 0, 2, 2, 2),
            (false, 2.0, 0, 0, 1, 1),
            (false, 8.0, 0, 0, 12, 2),
            (true, 0.0, 0, 0, 2, 0),
            (true, 0.0, 512, 0, 2, 2),
            (true, 0.0, 0, 2, 2, 2),
        ] {
            // Load the image from the heap, then sample at (v1, v2), level v3 unless `_lz`,
            // through an immediate clamp sampler with point filters.
            let mut body = vec![s_mov_b32(7, 0x80)];
            body.extend([0x3D << 26 | 0x03 << 18 | 12 << 6 | 6 >> 1, 3 << 25]);
            let words = [
                (20, 0x92),
                (21, min_mip << 8 | max_mip << 20),
                (22, 1 << 26 | bias),
            ];
            for (reg, word) in words {
                body.extend([s_mov_b32(reg, 0xFF), word]);
            }
            body.push(s_mov_b32(23, 0x80));
            let op: u32 = if lz { 0x27 } else { 0x24 };
            body.extend([0x3C << 26 | op << 18 | 0x108, 1 | 3 << 16 | 5 << 21]);
            let shader = build_cs_full(&body, true, [1, 1, 1], false, true, None, |_| {});

            let width = (80 >> mip) as u32;
            let w = width as f32;
            let case = |u: f32| [u.to_bits(), 0.5f32.to_bits(), lod.to_bits(), 32];
            let below = [1024.0, 560.0, 480.0, 256.0];
            let cases: Vec<_> = (0..width)
                .map(|n| case(n as f32 * (1.0 / w)))
                .chain((1..width).flat_map(|n| below.map(|d| case((n as f32 - 1.0 / d) / w))))
                .collect();
            let name = if lz { "_lz" } else { "_l" };
            run_cases_with(&shader, &cases, Some(typed), |backend, [u, ..], got| {
                let u = f32::from_bits(u);
                let scaled = f64::from(u) * f64::from(width);
                let texel = ((scaled * 256.0).round_ties_even() / 256.0).floor() as f32;
                if got != texel.to_bits() {
                    let got = f32::from_bits(got);
                    wrong.push(format!(
                        "{backend}: image_sample{name} lod={lod} bias={bias}/256 \
                         range={min_mip}..{max_mip} mip={mip} u={u}: read {got}, expected {texel}"
                    ));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A four-dword scalar buffer load (`s_buffer_load_dwordx4`, one
    /// `rawBufferLoad` of mask 0xF, `lower.rs` `raw_dwords`) through a raw
    /// view the program picks from the heap, of 1 to 4 dwords, reads what
    /// four one-dword loads (`s_buffer_load_dword`, one `rawBufferLoad` of
    /// mask 1 each, as before the grouping) read on the same device. The
    /// memory past the view holds more data. SM 5 `ld_raw`, which DXIL
    /// `RawBufferLoad` follows, has each dword past the view's end read
    /// zero. RADV under vkd3d-proton does, both ways. WARP (in CI) does for
    /// one-dword loads, but its four-dword load past a view of 1 to 3
    /// dwords reads the memory there: WARP is named in the test's output,
    /// not failed, as is any device that differs from SM 5.
    #[test]
    fn a_raw_load_partly_past_its_view_reads_as_one_dword_loads_do() {
        // A distinct byte per dword: their XOR tells which dwords came back.
        let data = [0x0000_0011u32, 0x0000_2200, 0x0033_0000, 0x4400_0000];
        // s7 = 0; s[12:15] the descriptor at byte s3 of the view heap; the
        // loads into s[16:19]; v0 = s16 ^ s17 ^ s18 ^ s19.
        let program = |loads: &[[u32; 2]]| {
            let mut body = vec![s_mov_b32(7, 0x80)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            for l in loads {
                body.extend(l);
            }
            body.push(vop1(0x001, 0, sgpr(16)));
            for s in 17..20 {
                body.push(vop2(0x1D, 0, sgpr(s), 0)); // v_xor_b32
            }
            build_cs(&body, true)
        };
        // s_buffer_load_dword(x4) s[dst..], s[12:15], offset (soffset = null).
        let load = |op: u32, dst: u32, offset: u32| {
            [
                0x3D << 26 | op << 18 | dst << 6 | 12 >> 1,
                125 << 25 | offset,
            ]
        };
        let grouped = program(&[load(0x0A, 16, 0)]);
        let split = program(&[0, 1, 2, 3].map(|k| load(0x08, 16 + k, 4 * k)));
        let mut wrong = Vec::new();
        for elements in 1..=4u32 {
            let typed = Typed {
                slot: 2,
                format: DXGI_FORMAT_R32_TYPELESS,
                elements,
                stride: 4,
                view: TestView::Read(data),
            };
            let case = [[0, 0, 0, 64]];
            let mut each = Vec::new();
            run_cases_with(&split, &case, Some(typed), |backend, _, got| {
                each.push((backend.to_owned(), got))
            });
            let spec = data[..elements as usize].iter().fold(0, |a, b| a ^ b);
            let mut at = each.iter();
            run_cases_with(&grouped, &case, Some(typed), |backend, _, got| {
                let (_, want) = at.next().expect("the same devices");
                if got != *want && backend != "warp" {
                    wrong.push(format!(
                        "{backend}: a view of {elements} dwords: {got:#010x}, one-dword loads {want:#010x}"
                    ));
                }
                if got != spec {
                    eprintln!(
                        "{backend}: a view of {elements} dwords reads {got:#010x}, SM 5 says {spec:#010x}"
                    );
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    mod host_float_tests {
        use super::*;

        struct ResetFloatBits(Option<u32>);
        impl Drop for ResetFloatBits {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }

        fn with_float_bits<R>(bits: u32, f: impl FnOnce() -> R) -> R {
            let prev = crate::emit::lower::set_test_host_float_bits(Some(bits));
            let _guard = ResetFloatBits(prev);
            f()
        }

        const fn vop2(op: u32, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
            (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | (src0 as u32 & 0x1FF)
        }

        const fn v_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
            [vop1(0x01, vdst, 0xFF), lit]
        }

        const fn vop3_med3(vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | (0x157 << 16) | (vdst as u32),
                ((src2 as u32) << 18) | ((src1 as u32) << 9) | (src0 as u32),
            ]
        }

        fn eval_shader(
            bits: u32,
            body: &[u32],
            cases: &[[u32; 4]],
        ) -> Vec<(&'static str, Vec<u32>)> {
            let shader = with_float_bits(bits, || build_valu_cs(body));
            let mut by_backend: Vec<(&'static str, Vec<u32>)> = Vec::new();
            run_cases(&shader, cases, |label, _, got| {
                let static_label: &'static str = match label {
                    "hardware" => "hardware",
                    "warp" => "warp",
                    other => panic!("unexpected backend {other}"),
                };
                if let Some((_, vec)) = by_backend.iter_mut().find(|(l, _)| *l == static_label) {
                    vec.push(got);
                } else {
                    let mut vec = Vec::with_capacity(cases.len());
                    vec.push(got);
                    by_backend.push((static_label, vec));
                }
            });
            by_backend
        }

        const EDGE_F32: [u32; 13] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x3F80_0000, // 1.0
            0xBF80_0000, // -1.0
            0x3F00_0000, // 0.5
            0x4000_0000, // 2.0
            f32::MIN_POSITIVE.to_bits(),
            0x0000_0001, // +subnormal
            0x8000_0001, // -subnormal
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            0x7FC0_0000, // +qNaN
            0xFFC0_0001, // -qNaN
        ];

        fn bits_match_nan_aware(got: u32, want: u32) -> bool {
            if f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan() {
                true
            } else {
                got == want
            }
        }

        #[test]
        fn bitmask_isolates_each_fast_path_in_emitted_dxil() {
            // 1. FMax/FMin: only bit 0 changes emitted DXIL.
            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let dxil_0 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let dxil_1 = with_float_bits(1, || build_valu_cs(&max_body).dxil);
            let dxil_2 = with_float_bits(2, || build_valu_cs(&max_body).dxil);
            let dxil_4 = with_float_bits(4, || build_valu_cs(&max_body).dxil);
            assert_ne!(dxil_0, dxil_1, "bit 0 must affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_2, "bit 1 must not affect v_max_f32 lowering");
            assert_eq!(dxil_0, dxil_4, "bit 2 must not affect v_max_f32 lowering");

            // 2. legacy_mul (dynamic): bit 1 only optimizes constant factors; two dynamic operands stay unchanged.
            let mul_body = [vop2(0x07, 0, 2, vgpr(1))];
            let m0 = with_float_bits(0, || build_valu_cs(&mul_body).dxil);
            let m1 = with_float_bits(1, || build_valu_cs(&mul_body).dxil);
            let m2 = with_float_bits(2, || build_valu_cs(&mul_body).dxil);
            let m4 = with_float_bits(4, || build_valu_cs(&mul_body).dxil);
            assert_eq!(m0, m1, "bit 0 must not affect v_mul_legacy_f32 lowering");
            assert_eq!(
                m0, m2,
                "bit 1 must leave dynamic v_mul_legacy_f32 unchanged"
            );
            assert_eq!(m0, m4, "bit 2 must not affect v_mul_legacy_f32 lowering");

            // 3. legacy_mul with inline normal constant vs subnormal literal:
            // normal constant skips its own zero check; subnormal literal must NOT.
            let sub_const_body = [vop2(0x07, 0, 1, 0xFF), 0x0000_0001];
            let norm_const_body = [vop2(0x07, 0, 1, 244)]; // 2.0 inline float
            let sub_dxil = with_float_bits(2, || build_valu_cs(&sub_const_body).dxil);
            let norm_base = with_float_bits(0, || build_valu_cs(&norm_const_body).dxil);
            let norm_dxil = with_float_bits(2, || build_valu_cs(&norm_const_body).dxil);
            assert_ne!(
                sub_dxil, norm_dxil,
                "subnormal constant must not use normal-constant shortcut"
            );
            assert!(
                norm_dxil.len() <= norm_base.len(),
                "bit 1 constant shortcut must not bloat DXIL"
            );

            // 4. med3 with two non-NaN inline constants in all 3 permutations: only bit 2 changes emitted DXIL.
            for perm in [
                [vgpr(1), 128u16, 242u16], // (v, 0.0, 1.0)
                [128u16, vgpr(1), 242u16], // (0.0, v, 1.0)
                [128u16, 242u16, vgpr(1)], // (0.0, 1.0, v)
            ] {
                let med_body = vop3_med3(0, perm[0], perm[1], perm[2]);
                let d0 = with_float_bits(0, || build_valu_cs(&med_body).dxil);
                let d1 = with_float_bits(1, || build_valu_cs(&med_body).dxil);
                let d2 = with_float_bits(2, || build_valu_cs(&med_body).dxil);
                let d4 = with_float_bits(4, || build_valu_cs(&med_body).dxil);
                assert_eq!(d0, d1, "bit 0 must not affect med3 lowering");
                assert_eq!(d0, d2, "bit 1 must not affect med3 lowering");
                assert_ne!(d0, d4, "bit 2 must affect two-constant med3 lowering");
            }

            // 5. med3 with a NaN constant or 3 dynamic operands stays byte-identical under bit 2.
            let mut nan_med = v_mov_lit(2, 0x7FC0_0000).to_vec();
            nan_med.extend_from_slice(&v_mov_lit(3, 1.0f32.to_bits()));
            nan_med.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), vgpr(3)));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&nan_med).dxil),
                with_float_bits(4, || build_valu_cs(&nan_med).dxil),
                "NaN constant in med3 must fall back to baseline lowering"
            );
            let dyn_med = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));
            assert_eq!(
                with_float_bits(0, || build_valu_cs(&dyn_med).dxil),
                with_float_bits(4, || build_valu_cs(&dyn_med).dxil),
                "dynamic med3 must fall back to baseline lowering"
            );
        }

        #[test]
        fn fmax_fmin_bit0_matches_baseline_across_edge_cases() {
            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            for (op, name) in [(0x10u32, "v_max_f32"), (0x0F, "v_min_f32")] {
                let body = [vop2(op, 0, 2, vgpr(1))];
                let base = eval_shader(0, &body, &cases);
                let fast = eval_shader(1, &body, &cases);
                for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                    assert_eq!(label_b, label_f);
                    for (idx, (&[a, b, ..], (&g0, &g1))) in
                        cases.iter().zip(b_res.iter().zip(f_res.iter())).enumerate()
                    {
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *label_f == "warp" {
                            // DXIL FMax/FMin leaves +0 vs -0 sign unspecified when both inputs are zero;
                            // verify both results are zero.
                            assert_eq!(
                                g1 & 0x7FFF_FFFF,
                                0,
                                "warp {name} case {idx} ({a:#010x}, {b:#010x}): got {g1:#010x}"
                            );
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{label_f} {name} mismatch at ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn legacy_mul_bit1_matches_baseline_across_edge_cases_and_constants() {
            let mut pair_cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    pair_cases.push([a, b, 0, 0]);
                }
            }
            let dyn_body = [vop2(0x07, 0, 2, vgpr(1))];
            let base = eval_shader(0, &dyn_body, &pair_cases);
            let fast = eval_shader(2, &dyn_body, &pair_cases);
            for ((label_b, b_res), (label_f, f_res)) in base.iter().zip(fast.iter()) {
                assert_eq!(label_b, label_f);
                for (&[a, b, ..], (&g0, &g1)) in
                    pair_cases.iter().zip(b_res.iter().zip(f_res.iter()))
                {
                    assert!(
                        bits_match_nan_aware(g1, g0),
                        "{label_f} dynamic legacy_mul ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                    );
                }
            }

            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            for (cname, cbits) in [
                ("normal +2.0", 2.0f32.to_bits()),
                ("normal -0.5", (-0.5f32).to_bits()),
                ("subnormal", 0x0000_0001),
                ("zero", 0.0f32.to_bits()),
                ("inf", f32::INFINITY.to_bits()),
                ("qNaN", 0x7FC0_0000),
            ] {
                let body = [vop2(0x07, 0, 1, 0xFF), cbits];
                let base_c = eval_shader(0, &body, &single_cases);
                let fast_c = eval_shader(2, &body, &single_cases);
                for ((_, b_res), (label_f, f_res)) in base_c.iter().zip(fast_c.iter()) {
                    for (&[a, ..], (&g0, &g1)) in
                        single_cases.iter().zip(b_res.iter().zip(f_res.iter()))
                    {
                        assert!(
                            bits_match_nan_aware(g1, g0),
                            "{label_f} const({cname}) legacy_mul ({a:#010x}): fast={g1:#010x}, base={g0:#010x}"
                        );
                    }
                }
            }
        }

        #[test]
        fn med3_bit2_matches_baseline_for_all_permutations_and_edge_cases() {
            let single_cases: Vec<[u32; 4]> = EDGE_F32.iter().map(|&a| [a, 0, 0, 0]).collect();
            let configs: [(&str, u32, u32, [u32; 2]); 5] = [
                (
                    "perm0 (v, 0, 1)",
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    vop3_med3(0, vgpr(1), 128, 242),
                ),
                (
                    "perm1 (0, v, 1)",
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    vop3_med3(0, 128, vgpr(1), 242),
                ),
                (
                    "perm2 (0, 1, v)",
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    vop3_med3(0, 128, 242, vgpr(1)),
                ),
                (
                    "reversed (v, 1, -1)",
                    1.0f32.to_bits(),
                    (-1.0f32).to_bits(),
                    vop3_med3(0, vgpr(1), 242, 243),
                ),
                (
                    "signed zeros (v, -0, +0)",
                    0x8000_0000,
                    0x0000_0000,
                    vop3_med3(0, vgpr(1), 240, 128),
                ),
            ];
            for (label, c1, c2, body) in configs {
                // For the signed-zeros check use v_mov_lit(-0.0) + inline +0.0 (`128`);
                // for the first four inline-constant configs, emit `vop3_med3` directly.
                let body_vec: Vec<u32> = if c1 == 0x8000_0000 {
                    let mut v = v_mov_lit(2, 0x8000_0000).to_vec();
                    v.extend_from_slice(&vop3_med3(0, vgpr(1), vgpr(2), 128));
                    v
                } else {
                    body.to_vec()
                };
                let base = eval_shader(0, &body_vec, &single_cases);
                let fast = eval_shader(4, &body_vec, &single_cases);
                let lo_bits = if f32::from_bits(c1).total_cmp(&f32::from_bits(c2)).is_le() {
                    c1
                } else {
                    c2
                };
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, ..], (&g0, &g1)) in
                        single_cases.iter().zip(b_res.iter().zip(f_res.iter()))
                    {
                        if f32::from_bits(a).is_nan() {
                            if (lo_bits & 0x7FFF_FFFF) == 0
                                && (c2 & 0x7FFF_FFFF) == 0
                                && *backend == "warp"
                            {
                                assert_eq!(
                                    g1 & 0x7FFF_FFFF,
                                    0,
                                    "warp med3 {label} NaN input {a:#010x}: got {g1:#010x}"
                                );
                            } else {
                                // For med3(NaN, lo, hi), clamp yields lo (the non-NaN minimum), matching RDNA2.
                                assert_eq!(
                                    g1, lo_bits,
                                    "{backend} med3 {label} NaN input {a:#010x}: expected lo={lo_bits:#010x}, got {g1:#010x}"
                                );
                            }
                        } else if (g0 & 0x7FFF_FFFF) == 0
                            && (g1 & 0x7FFF_FFFF) == 0
                            && (*backend == "warp"
                                || ((c1 & 0x7FFF_FFFF) == 0 && (c2 & 0x7FFF_FFFF) == 0))
                        {
                            // WARP's DXIL FMax/FMin and raw hardware FMin(FMax)/FMax(FMin) on (-0.0, +0.0)
                            // may differ in zero sign.
                        } else {
                            assert_eq!(
                                g1, g0,
                                "{backend} med3 {label} input {a:#010x}: fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn all_bitmask_combinations_match_baseline_on_combined_shader() {
            // Exercises v_max_f32, v_min_f32, v_mul_legacy_f32, and med3(x, -1.0, 1.0) together.
            let body = [
                vop2(0x10, 5, 2, vgpr(1)),          // v5 = max(v1, v2)
                vop2(0x0F, 6, 2, vgpr(1)),          // v6 = min(v1, v2)
                vop2(0x07, 7, 6, vgpr(5)),          // v7 = legacy_mul(v5, v6)
                vop3_med3(0, vgpr(7), 243, 242)[0], // v0 = med3(v7, -1.0, 1.0)
                vop3_med3(0, vgpr(7), 243, 242)[1],
            ];

            let mut cases = Vec::new();
            for &a in &EDGE_F32 {
                for &b in &EDGE_F32 {
                    cases.push([a, b, 0, 0]);
                }
            }
            let base = eval_shader(0, &body, &cases);
            for mask in 1..=7u32 {
                let fast = eval_shader(mask, &body, &cases);
                for ((_, b_res), (backend, f_res)) in base.iter().zip(fast.iter()) {
                    for (&[a, b, ..], (&g0, &g1)) in
                        cases.iter().zip(b_res.iter().zip(f_res.iter()))
                    {
                        // When bit 2 is set and v7 is NaN, clamp produces -1.0 while baseline returns min = -1.0 too;
                        // if WARP leaves +/-0 sign unspecified under bit 0, check magnitude for all-zero pairs.
                        let both_zero = (a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0;
                        if both_zero && *backend == "warp" && (mask & 1 != 0) {
                            assert_eq!(g1 & 0x7FFF_FFFF, 0);
                        } else if f32::from_bits(g0).is_nan() && (mask & 4 != 0) {
                            assert_eq!(g1, (-1.0f32).to_bits());
                        } else {
                            assert!(
                                bits_match_nan_aware(g1, g0),
                                "{backend} combined mask={mask} ({a:#010x}, {b:#010x}): fast={g1:#010x}, base={g0:#010x}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn wave32_non_nvidia_keeps_host_float_disabled_while_nvidia_enables_it() {
            assert_eq!(crate::emit::lower::resolve_host_float_bits(0b111, false), 0);
            assert_eq!(
                crate::emit::lower::resolve_host_float_bits(0b111, true),
                0b111
            );
            assert_eq!(
                crate::emit::lower::resolve_host_float_bits(0b101, true),
                0b101
            );

            let max_body = [vop2(0x10, 0, 2, vgpr(1))];
            let prev_wave = crate::emit::lower::TEST_HOST_WAVE.replace(Some(32));
            let base_w32 = with_float_bits(0, || build_valu_cs(&max_body).dxil);
            let non_nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, false),
                || build_valu_cs(&max_body).dxil,
            );
            let nv_w32 = with_float_bits(
                crate::emit::lower::resolve_host_float_bits(0b111, true),
                || build_valu_cs(&max_body).dxil,
            );
            crate::emit::lower::TEST_HOST_WAVE.set(prev_wave);

            assert_eq!(
                base_w32, non_nv_w32,
                "wave32 non-NVIDIA must match baseline DXIL"
            );
            assert_ne!(
                base_w32, nv_w32,
                "wave32 NVIDIA with LARP_HOST_FLOAT must emit optimized DXIL"
            );
        }

        #[test]
        fn bit3_fast_f16_pkrtz_and_dynamic_med3_shrink_dxil_and_match_gpu() {
            // VOP2 `v_cvt_pkrtz_f16_f32 v0, v1, v2` (GFX10 VOP2 opcode 0x2F).
            let pkrtz_body = [vop2(0x2F, 0, 2, vgpr(1))];
            let dxil_base = with_float_bits(0, || build_valu_cs(&pkrtz_body).dxil);
            let dxil_bit3 = with_float_bits(8, || build_valu_cs(&pkrtz_body).dxil);
            assert!(
                dxil_bit3.len() < dxil_base.len(),
                "bit 3 legacyF32ToF16 must shrink v_cvt_pkrtz_f16_f32 DXIL: {} vs {}",
                dxil_bit3.len(),
                dxil_base.len()
            );

            // Dynamic `v_med3_f32 v0, v1, v2, v3` keeps NaN-safe RDNA2 semantics (`min(a,b)` on NaN)
            // even under bit 3.
            let dyn_med = vop3_med3(0, vgpr(1), vgpr(2), vgpr(3));

            // Evaluate v_cvt_pkrtz_f16_f32 on finite, zero, subnormal, overflow, and infinity pairs.
            let finite_vals: &[u32] = &[
                0.0f32.to_bits(),
                (-0.0f32).to_bits(),
                1.0f32.to_bits(),
                (-1.0f32).to_bits(),
                0.5f32.to_bits(),
                std::f32::consts::PI.to_bits(),
                65504.0f32.to_bits(),
                65520.0f32.to_bits(),
                100000.0f32.to_bits(),
                (-100000.0f32).to_bits(),
                1e-6f32.to_bits(),
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
            ];
            let mut pk_cases = Vec::new();
            for &a in finite_vals {
                for &b in finite_vals {
                    pk_cases.push([a, b, 0, 0]);
                }
            }
            let pk_b = eval_shader(0, &pkrtz_body, &pk_cases);
            let pk_f = eval_shader(8, &pkrtz_body, &pk_cases);
            for ((_, b_res), (backend, f_res)) in pk_b.iter().zip(pk_f.iter()) {
                for (&[a, b, ..], (&g0, &g1)) in pk_cases.iter().zip(b_res.iter().zip(f_res.iter()))
                {
                    assert_eq!(
                        g1, g0,
                        "{backend} pkrtz bit3 mismatch on ({a:#010x}, {b:#010x}): fast={g1:#010x} base={g0:#010x}"
                    );
                }
            }

            // Evaluate dynamic v_med3_f32 on non-NaN triples.
            let tri_vals: &[u32] = &[
                (-10.0f32).to_bits(),
                (-1.0f32).to_bits(),
                0.0f32.to_bits(),
                0.5f32.to_bits(),
                1.0f32.to_bits(),
                10.0f32.to_bits(),
                f32::INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
            ];
            let mut m_cases = Vec::new();
            for &a in tri_vals {
                for &b in tri_vals {
                    for &c in tri_vals {
                        m_cases.push([a, b, c, 0]);
                    }
                }
            }
            let mb = eval_shader(0, &dyn_med, &m_cases);
            let mf = eval_shader(8, &dyn_med, &m_cases);
            for ((_, b_res), (backend, f_res)) in mb.iter().zip(mf.iter()) {
                for (&[a, b, c, ..], (&g0, &g1)) in
                    m_cases.iter().zip(b_res.iter().zip(f_res.iter()))
                {
                    assert_eq!(
                        g1, g0,
                        "{backend} dyn med3 bit3 mismatch on ({a:#010x}, {b:#010x}, {c:#010x}): fast={g1:#010x} base={g0:#010x}"
                    );
                }
            }
        }

        #[test]
        fn phase7_mad_f32_u24_int_min_max_med3_and_f16_unary_match_gpu() {
            // VOP3 `v_mad_f32 v0, v1, v2, v3` (opcode 0x141) keeps unfused mul+add semantics
            // even under bit 3 to preserve exact RDNA2 cancellation behavior.
            let vop3_3 = |op: u32, dst: u8, s0: u16, s1: u16, s2: u16| -> [u32; 2] {
                [
                    0xD400_0000 | (op << 16) | dst as u32,
                    s0 as u32 | ((s1 as u32) << 9) | ((s2 as u32) << 18),
                ]
            };
            let mad_body = vop3_3(0x141, 0, vgpr(1), vgpr(2), vgpr(3));
            let (_, ops_bit3) =
                crate::emit::shader::recording(|| with_float_bits(8, || build_valu_cs(&mad_body)));
            assert!(
                !ops_bit3.iter().any(|o| o == "tertiary.f32"),
                "v_mad_f32 must stay unfused mul+add: {ops_bit3:?}"
            );

            // Exact-representable f32 triples match bit-for-bit across RTX 5060 and WARP.
            let mad_cases: Vec<[u32; 4]> = [
                (1.5f32, 2.0f32, 3.25f32),
                (-4.0, 0.5, 1.0),
                (0.0, 123.0, -0.0),
                (7.0, 11.0, -77.0),
                (1024.0, 0.125, 0.5),
            ]
            .into_iter()
            .map(|(a, b, c)| [a.to_bits(), b.to_bits(), c.to_bits(), 0])
            .collect();
            let mb = eval_shader(0, &mad_body, &mad_cases);
            let mf = eval_shader(8, &mad_body, &mad_cases);
            for ((_, b_res), (backend, f_res)) in mb.iter().zip(mf.iter()) {
                for (&[a, b, c, ..], (&g0, &g1)) in
                    mad_cases.iter().zip(b_res.iter().zip(f_res.iter()))
                {
                    assert_eq!(
                        g1, g0,
                        "{backend} v_mad_f32 bit3 mismatch ({a:#x},{b:#x},{c:#x}): {g1:#x} vs {g0:#x}"
                    );
                }
            }

            // VOP2 `v_mul_u32_u24` (0x00b), `v_max_i32` (0x012), VOP3 `v_med3_u32` (0x159).
            let u24_body = [vop2(0x00b, 0, 2, vgpr(1))];
            let u24_cases: Vec<[u32; 4]> = [
                (0xFF00_0003u32, 0xAA00_0007u32),
                (0xFFFF_FFFF, 0x0000_0002),
                (0x00FF_FFFF, 0x0000_0010),
                (0x1234_5678, 0x9ABC_DEF0),
                (0, 0xFFFF_FFFF),
            ]
            .into_iter()
            .map(|(a, b)| [a, b, 0, 0])
            .collect();
            let (u24_shader, u24_ops) = crate::emit::shader::recording(|| build_valu_cs(&u24_body));
            let base_bin_i32 = u24_ops.iter().filter(|o| *o == "binary.i32").count();
            run_cases(&u24_shader, &u24_cases, |backend, case, got| {
                let want = (case[0] & 0x00FF_FFFF).wrapping_mul(case[1] & 0x00FF_FFFF);
                assert_eq!(
                    got, want,
                    "{backend} v_mul_u32_u24({:#x}, {:#x})",
                    case[0], case[1]
                );
            });

            let (max_shader, max_ops) =
                crate::emit::shader::recording(|| build_valu_cs(&[vop2(0x012, 0, 2, vgpr(1))]));
            assert_eq!(
                max_ops.iter().filter(|o| *o == "binary.i32").count() - base_bin_i32,
                1,
                "v_max_i32 should add 1 native binary.i32 op: {max_ops:?}"
            );
            let max_cases: Vec<[u32; 4]> = [
                (i32::MIN as u32, i32::MAX as u32),
                ((-5i32) as u32, (-10i32) as u32),
                (0, (-1i32) as u32),
                (42, 42),
            ]
            .into_iter()
            .map(|(a, b)| [a, b, 0, 0])
            .collect();
            run_cases(&max_shader, &max_cases, |backend, case, got| {
                let want = (case[0] as i32).max(case[1] as i32) as u32;
                assert_eq!(
                    got, want,
                    "{backend} v_max_i32({:#x}, {:#x})",
                    case[0], case[1]
                );
            });

            let med3_u32 = vop3_3(0x159, 0, vgpr(1), vgpr(2), vgpr(3));
            let (med_shader, med_ops) = crate::emit::shader::recording(|| build_valu_cs(&med3_u32));
            assert_eq!(
                med_ops.iter().filter(|o| *o == "binary.i32").count() - base_bin_i32,
                4,
                "v_med3_u32 should add 4 native binary.i32 ops: {med_ops:?}"
            );
            let med_cases: Vec<[u32; 4]> = [
                (0u32, 10, 5),
                (u32::MAX, 1, 0x8000_0000),
                (7, 7, 2),
                (100, 50, 200),
            ]
            .into_iter()
            .map(|(a, b, c)| [a, b, c, 0])
            .collect();
            run_cases(&med_shader, &med_cases, |backend, case, got| {
                let mut v = [case[0], case[1], case[2]];
                v.sort();
                assert_eq!(
                    got, v[1],
                    "{backend} v_med3_u32({:#x},{:#x},{:#x})",
                    case[0], case[1], case[2]
                );
            });

            // Native SM 6.2 `v_floor_f16` (VOP1 0x5b) + `v_sqrt_f16` (VOP1 0x55) validate and run cleanly.
            let f16_body = [vop1(0x05b, 0, vgpr(1)), vop1(0x055, 0, vgpr(0))];
            let f16_shader = with_float_bits(8, || build_valu_cs(&f16_body));
            // Half-precision encodings: 4.75 -> floor=4.0 -> sqrt=2.0 (0x4000); 9.5 -> floor=9.0 -> sqrt=3.0 (0x4200); 1.25 -> floor=1.0 -> sqrt=1.0 (0x3c00).
            let f16_cases = [[0x44c0u32, 0, 0, 0], [0x48c0, 0, 0, 0], [0x3d00, 0, 0, 0]];
            let f16_want = [0x4000u32, 0x4200, 0x3c00];
            run_cases(&f16_shader, &f16_cases, |backend, case, got| {
                let idx = f16_cases.iter().position(|c| *c == case).unwrap();
                assert_eq!(
                    got & 0xFFFF,
                    f16_want[idx],
                    "{backend} floor+sqrt f16({:#06x})",
                    case[0]
                );
            });
        }

        #[test]
        fn constant_bfe_specialization_is_bit_exact_exhaustively() {
            fn ref_bfe(a: u32, off: u32, width: u32, signed: bool) -> u32 {
                let o = off & 31;
                let shifted = if signed {
                    ((a as i32) >> o) as u32
                } else {
                    a >> o
                };
                let full = width >= 32;
                let w = width & 31;
                let mask = if full {
                    u32::MAX
                } else {
                    (1u32 << w).wrapping_sub(1)
                };
                let r = shifted & mask;
                if !signed || full || w == 0 {
                    return r;
                }
                let left = (32 - w) & 31;
                (((r << left) as i32) >> left) as u32
            }
            fn opt_bfe(a: u32, off: u32, width: u32, signed: bool) -> u32 {
                let o = off & 31;
                if width == 0 {
                    return 0;
                }
                if width >= 32 {
                    if o == 0 {
                        return a;
                    }
                    return if signed {
                        ((a as i32) >> o) as u32
                    } else {
                        a >> o
                    };
                }
                if !signed {
                    if o == 0 {
                        a & ((1u32 << width) - 1)
                    } else if o + width >= 32 {
                        a >> o
                    } else {
                        (a >> o) & ((1u32 << width) - 1)
                    }
                } else if o + width >= 32 {
                    ((a as i32) >> o) as u32
                } else {
                    (((a << (32 - (o + width))) as i32) >> (32 - width)) as u32
                }
            }
            let samples: &[u32] = &[
                0,
                1,
                u32::MAX,
                0x8000_0000,
                0x7FFF_FFFF,
                0xDEAD_BEEF,
                0x1234_5678,
                0xA5A5_5A5A,
                0x00FF_00FF,
            ];
            for &a in samples {
                for off in 0..=40u32 {
                    for width in 0..=40u32 {
                        for signed in [false, true] {
                            assert_eq!(
                                opt_bfe(a, off, width, signed),
                                ref_bfe(a, off, width, signed),
                                "bfe mismatch a={a:#010x} off={off} width={width} signed={signed}"
                            );
                        }
                    }
                }
            }
        }
    }

    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOPP `s_barrier`.
    const S_BARRIER: u32 = 0xBF8A_0000;
    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }

    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    fn translated(
        body: &[u32],
        threads: u32,
        wave64: bool,
        host_wave32: bool,
    ) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE.replace(Some(if host_wave32 { 32 } else { 64 }));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// A console mesh program of `threads` lanes (waves of 64 lanes with `wave64`) that
    /// numbers its lanes with `v_mbcnt_lo/hi_u32_b32 v0, -1, ...` and exports `v0` as its
    /// position and as its primitive's indices, translated as `emit` does on a host whose
    /// widest wave is 32 lanes (`host_wave32`) or 64, and validated where `dxil.dll` is.
    /// Whether the translation folded it to one wave of 32 (`Shader::try_fold_mesh_wave32`).
    fn mesh_export_folds(threads: u32, wave64: bool, host_wave32: bool) -> bool {
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        let mut words = vec![0xD765_0000, 193 | 128 << 9];
        if wave64 {
            // v_mbcnt_hi_u32_b32 v0, -1, v0
            words.extend([0xD766_0000, 193 | 256 << 9]);
        }
        // exp pos0 v0, v0, v0, v0 done; exp prim v0 done
        let exp = |target: u32, en: u32| [0xF800_0000 | 1 << 11 | target << 4 | en, 0];
        words.extend(exp(12, 0xF));
        words.extend(exp(20, 0x1));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads,
                max_vertices: threads,
                max_primitives: threads,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let was = lower::TEST_HOST_WAVE.replace(Some(if host_wave32 { 32 } else { 64 }));
        let folds_before = super::super::shader::MESH_FOLDS.get();
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res);
        lower::TEST_HOST_WAVE.set(was);
        let shader = shader.expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        super::super::shader::MESH_FOLDS.get() > folds_before
    }

    /// A 128-lane console mesh program goes through `emit` into the fold on waves of 32, for
    /// console waves of 32 and of 64 (both arms of the `v_mbcnt` shortcut), and stays as it
    /// is on waves of 64; a group of one host wave has nothing to fold.
    #[test]
    fn a_console_mesh_program_of_128_lanes_folds_through_emit_on_waves_of_32() {
        for wave64 in [false, true] {
            assert!(
                mesh_export_folds(128, wave64, true),
                "wave64 {wave64}, host wave32"
            );
            assert!(
                !mesh_export_folds(128, wave64, false),
                "wave64 {wave64}, host wave64"
            );
        }
        assert!(!mesh_export_folds(32, false, true), "one host wave");
    }

    /// A buffer descriptor a program picks from its table at an index it computes
    /// (`s_load_dwordx4 s[16:19], s[4:5], s0`) and reads only as data -- here its first
    /// dword, computed with (`s_and_b32`) and stored: the title's CS_TraceShadowRays
    /// programs take such a descriptor's address that way and read through it. Refused
    /// ("a descriptor read only as data") before, the measured retry now takes the load
    /// as a buffer: the address dwords come from the host's table by heap slot
    /// (`SLOT_VIEW_ADDR` listed among the root SRVs).
    #[test]
    fn a_buffer_descriptor_read_only_as_data_at_a_computed_index_translates() {
        // SOP2 `s_and_b32 s16, s16, s16`; `s20 = s0 & s0` first, so the load's offset
        // is a computed index, not a root parameter itself.
        let s_and = |dst: u32, a: u32, b: u32| 0x2u32 << 30 | 0x10 << 23 | dst << 16 | b << 8 | a;
        let s_and_self = s_and(16, 16, 16);
        let mut body = vec![s_and(20, 0, 0)];
        body.extend_from_slice(&s_load_dwordx4_at(16, 4, 20));
        body.push(s_and_self);
        body.push(vop1(0x001, 0, sgpr(16)));
        let sh = build_cs_with(&body, false, [1, 1, 1], false, true);
        assert!(
            sh.root_srvs.contains(&super::super::shader::SLOT_VIEW_ADDR),
            "no SLOT_VIEW_ADDR root SRV: {:?}",
            sh.root_srvs
        );
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of one wave: the console wave is the
    /// host's, the skip is taken wave-wide.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip(), 32, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves in a group of one wave: the console wave is
    /// the host's, the skip is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 64, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// The same joins in groups of several console waves (four of 32 lanes, on either host;
    /// two of 64 on a wave64 host): each wave would take the skip on its own, so it is not
    /// taken wave-wide. Each lane keeps its own descriptor (non-uniform), nothing is asked of
    /// the retry, and the program is still translated.
    #[test]
    fn a_join_in_a_group_of_several_waves_falls_back_to_non_uniform() {
        for (body, threads, wave64, host_wave32) in [
            (per_lane_skip(), 128, false, true),
            (per_lane_skip(), 128, false, false),
            (per_lane_skip64(), 128, true, false),
        ] {
            let (handles, widened) = translated(&body, threads, wave64, host_wave32);
            let case = format!("{threads} threads, wave64 {wave64}, wave32 host {host_wave32}");
            assert_eq!(widened, 0, "{case}: {handles:?}");
            assert!(all_non_uniform(&handles), "{case}: {handles:?}");
        }
    }

    /// [`per_lane_skip`] with a group barrier (`s_barrier`) in the skipped region, in a group of
    /// four waves: taking the skip wave-wide would leave the barrier to the waves with a lane
    /// in the region, and the group would wait for the others forever. Not widened: each
    /// lane's own descriptor, non-uniform, and still a translation.
    #[test]
    fn a_join_after_a_skip_holding_a_group_barrier_in_several_waves_falls_back_to_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([S_BARRIER, s_or_exec(20)]);
        for host_wave32 in [true, false] {
            let (handles, widened) = translated(&body, 128, false, host_wave32);
            assert_eq!(widened, 0, "wave32 host {host_wave32}: {handles:?}");
            assert!(
                all_non_uniform(&handles),
                "wave32 host {host_wave32}: {handles:?}"
            );
        }
    }

    /// A panic inside [`lower::with_split_joins`] (caught, as a compile worker does) leaves the
    /// setting it found: the next program on the thread is widened again, and inside an outer
    /// `with_split_joins` it stays per-lane.
    #[test]
    fn a_panic_inside_with_split_joins_restores_the_setting_before() {
        let caught = std::panic::catch_unwind(|| {
            lower::with_split_joins(|| panic!("a lowering that panics"))
        });
        assert!(caught.is_err());
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
        lower::with_split_joins(|| {
            let caught = std::panic::catch_unwind(|| {
                lower::with_split_joins(|| panic!("a lowering that panics"))
            });
            assert!(caught.is_err());
            let (handles, widened) = handles_of(&per_lane_skip());
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        });
    }

    /// Every `with_*` mode wrapper restores its thread-local setting on
    /// unwind (the shared `ir::with_flag` guard): a caught lowering panic
    /// leaves the next program on the thread with the setting it found.
    #[test]
    fn a_panic_inside_with_made_or_with_gone_restores_the_setting_before() {
        let caught =
            std::panic::catch_unwind(|| lower::with_made(|| panic!("a lowering that panics")));
        assert!(caught.is_err());
        assert!(!lower::made_on());
        lower::with_made(|| {
            let caught = std::panic::catch_unwind(|| lower::with_made(|| panic!("again")));
            assert!(caught.is_err());
            assert!(lower::made_on(), "outer setting survives inner panic");
        });
        assert!(!lower::made_on());
        let caught = std::panic::catch_unwind(|| {
            crate::ir::with_gone(true, || panic!("a lowering that panics"))
        });
        assert!(caught.is_err());
        assert!(!crate::ir::gone_on());
        crate::ir::with_gone(true, || {
            let caught =
                std::panic::catch_unwind(|| crate::ir::with_gone(false, || panic!("again")));
            assert!(caught.is_err());
            assert!(crate::ir::gone_on(), "outer setting survives inner panic");
        });
        assert!(!crate::ir::gone_on());
    }

    /// A console mesh program of one wave of 32 lanes with a raw buffer view in its table (user
    /// data 0, so `s8` after the 8 system SGPRs: [`HwStage::user_sgpr`]): `s[12:15]` holds the
    /// view's descriptor, the lane's number is in `v0`, then `body` runs and every lane stores
    /// `v0` through `s[12:15]`. It exports nothing. Translated as `emit` does, and validated
    /// where `dxil.dll` is. The heap handles it made.
    fn mesh_handles_of(body: &[u32]) -> Vec<(bool, bool)> {
        let handles = mesh_translated(body).1;
        assert!(!handles.is_empty(), "no heap handle made");
        handles
    }

    /// [`mesh_handles_of`]'s program, translated, and the heap handles it made.
    fn mesh_translated(body: &[u32]) -> (HostShader, Vec<(bool, bool)>) {
        let mut words = vec![s_mov_b32(9, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(12, 8));
        // v_mbcnt_lo_u32_b32 v0, -1, 0
        words.extend([0xD765_0000, 193 | 128 << 9]);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 12, 0));
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        };
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(shader.stage, HwStage::Ms);
        assert_eq!(
            super::super::WIDENED.get(),
            0,
            "a mesh program is not widened"
        );
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        (shader, handles)
    }

    /// [`per_lane_skip`] in a mesh program (the descriptor `s[12:15]`, loaded again in the
    /// region from the table at `s[8:9]`): only compute programs take a skip wave-wide, so each
    /// lane keeps its own descriptor (non-uniform) and the mesh program still translates.
    #[test]
    fn a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(12, 8));
        body.push(s_or_exec(20));
        let handles = mesh_handles_of(&body);
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The control for [`a_descriptor_joined_after_a_per_lane_skip_in_a_mesh_program_is_non_uniform`]:
    /// the same mesh program without the skip makes a uniform handle.
    #[test]
    fn a_descriptor_loaded_once_in_a_mesh_program_is_uniform() {
        let handles = mesh_handles_of(&[]);
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// SMEM `op s[dst..], s[base:base+1], offset` with SGPR `soffset` (125: none).
    const fn smem(op: u8, dst: u8, base: u8, offset: u32, soffset: u8) -> [u32; 2] {
        [
            0x3D << 26 | (op as u32) << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            (soffset as u32) << 25 | (offset & 0x1F_FFFF),
        ]
    }
    const S_LOAD_DWORDX4: u8 = 0x02;
    const S_BUFFER_LOAD_DWORD: u8 = 0x08;
    const S_BUFFER_LOAD_DWORDX4: u8 = 0x0A;
    const NO_SOFFSET: u8 = 125;

    /// [`build_cs_full`] (through `emit`) with a constant view at entry 1 of the table: the
    /// translation and how many heap handles it made (the stored-to view's is one).
    fn constants_cs(body: &[u32]) -> (HostShader, usize) {
        let shader = build_cs_full(
            body,
            false,
            [1, 1, 1],
            false,
            true,
            Some((8, ResourceType::Cbv)),
            |_| {},
        );
        (
            shader,
            super::super::shader::HEAP_HANDLES.with(|h| h.take()).len(),
        )
    }

    /// The root signature dwords of `s`'s bindings, as `luna-gpu`'s host pipeline lays them
    /// out (a root UAV taken as two).
    fn root_dwords(s: &HostShader) -> u32 {
        let srvs: u32 = s
            .root_srvs
            .iter()
            .map(|&r| if r == super::super::SLOT_TABLES { 1 } else { 2 })
            .sum();
        s.user_data_dwords() + srvs + 2 * (s.root_cbvs.len() + s.root_uavs.len()) as u32
    }

    /// A table's constant view read only at offsets fixed in the code is read through a root
    /// SRV of its own at byte 0: no heap handle (no list word) is made for it.
    #[test]
    fn a_constant_view_read_at_fixed_offsets_is_a_root_srv_of_its_own() {
        use super::super::{DirectConstant, SLOT_DIRECT_BASE};
        // s[12:15] = entry 1's descriptor; s[16:19] = its bytes 16..32; v0 = s17.
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        let (shader, handles) = constants_cs(&body);
        assert_eq!(
            shader.direct_constants,
            [DirectConstant {
                root_slot: SLOT_DIRECT_BASE,
                table_param: 1,
                entry: 1,
                end: 32
            }]
        );
        assert!(
            shader.root_srvs.contains(&SLOT_DIRECT_BASE),
            "{:?}",
            shader.root_srvs
        );
        assert_eq!(handles, 1, "the stored-to view's heap handle alone");
        // Read through the lists, as a replacement's interface has it.
        let (lists, handles) = lower::with_lists(|| constants_cs(&body));
        assert!(lists.direct_constants.is_empty() && !lists.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 2);
        // The quad mask variant too: its root SRVs must not push a pipeline that fit past 64
        // dwords, and its stage cannot fall back to the lists (`luna-gpu`'s `host::bindings`).
        let (quad, handles) = lower::with_quad_mask(|| constants_cs(&body));
        assert!(quad.direct_constants.is_empty() && !quad.root_srvs.contains(&SLOT_DIRECT_BASE));
        assert_eq!(handles, 2);
    }

    /// With packed table shifts on (`lower::set_pack_table_shifts`), a raw buffer read
    /// through a table's list decodes its shift from bits `28..29` of the `t252` word
    /// and never loads `t253` (`SLOT_SHIFTS` is not among the root SRVs); off (the
    /// default, until `luna-gpu` packs), the `t253` load stands.
    #[test]
    fn packed_table_shift_eliminates_the_t253_load() {
        // Entry 1 (dword 8) an SRV; s[12:15] its descriptor, s[16:19] its first
        // 16 bytes, v0 = s17 (the harness's store writes v0 to the entry-0 UAV).
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 0, NO_SOFFSET));
        body.push(vop1(0x001, 0, sgpr(17)));
        let build = || {
            build_cs_full(
                &body,
                false,
                [1, 1, 1],
                false,
                true,
                Some((8, ResourceType::Srv)),
                |_| {},
            )
        };
        let was = lower::set_test_pack_table_shifts(Some(false));
        let unpacked = build();
        assert!(
            unpacked.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "unpacked keeps the t253 load: {:?}",
            unpacked.root_srvs
        );
        lower::set_test_pack_table_shifts(Some(true));
        let packed = build();
        lower::set_test_pack_table_shifts(was);
        assert!(
            !packed.root_srvs.contains(&super::super::SLOT_SHIFTS),
            "packed must not load t253: {:?}",
            packed.root_srvs
        );
        assert_ne!(
            packed.dxil, unpacked.dxil,
            "packing changes the emitted code"
        );
    }

    /// A constant view read at an offset the code computes, read as a buffer too, or in a
    /// table the code also reads at a place it computes stays in the lists.
    #[test]
    fn a_constant_view_read_otherwise_stays_in_the_lists() {
        let load = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET);
        // At s0, a root constant.
        let computed = [
            &load[..],
            &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 0, 0),
            &[vop1(0x001, 0, sgpr(17))],
        ]
        .concat();
        // At 16, and as a buffer (`buffer_load_dword v0, off, s[12:15], 0`).
        let as_buffer = [
            &load[..],
            &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET),
            &mubuf(0x0C, 0, 0, 12, false, 0),
        ]
        .concat();
        // At 16, beside a descriptor of the table at s7 = s0 << 5 (`s_lshl_b32 s7, s0, 5`).
        let picked = [
            &load[..],
            &smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET),
            &[0x8000_0000 | 0x1E << 23 | 7 << 16 | 133 << 8],
            &smem(S_LOAD_DWORDX4, 20, 4, 0, 7),
            &smem(S_BUFFER_LOAD_DWORD, 24, 20, 0, NO_SOFFSET),
            &[vop1(0x001, 0, sgpr(24))],
        ]
        .concat();
        for (what, body) in [
            ("computed", computed),
            ("as a buffer", as_buffer),
            ("picked", picked),
        ] {
            let (shader, handles) = constants_cs(&body);
            assert!(
                shader.direct_constants.is_empty(),
                "{what}: {:?}",
                shader.direct_constants
            );
            assert!(
                !shader
                    .root_srvs
                    .iter()
                    .any(|&s| super::super::is_direct_constant_slot(s)),
                "{what}"
            );
            assert!(handles >= 2, "{what}: the view's heap handle too");
        }
    }

    /// A view read through a root SRV of its own that the code reads otherwise too (here as a
    /// buffer, which [`lower`]'s own search would not have taken) is read through the lists at
    /// the attempt after: the translation stands, with no root SRV of its own.
    #[test]
    fn a_root_srv_view_found_read_otherwise_goes_back_to_the_lists() {
        let mut body = smem(S_LOAD_DWORDX4, 12, 4, 32, NO_SOFFSET).to_vec();
        body.extend(smem(S_BUFFER_LOAD_DWORDX4, 16, 12, 16, NO_SOFFSET));
        body.extend(mubuf(0x0C, 0, 0, 12, false, 0));
        lower::FORCED_DIRECT.set(Some(((1, 1), 32, 1)));
        let (shader, handles) = constants_cs(&body);
        assert_eq!(lower::FORCED_DIRECT.take(), None, "taken");
        assert!(
            shader.direct_constants.is_empty(),
            "{:?}",
            shader.direct_constants
        );
        assert!(
            !shader
                .root_srvs
                .iter()
                .any(|&s| super::super::is_direct_constant_slot(s))
        );
        assert!(handles >= 2);
    }

    /// Sixteen constant views, entry 16 read three times and entry 15 twice: a mesh program
    /// reads as many through root SRVs of their own as keep its bindings within 30 dwords,
    /// most read first, then by place; a compute program all sixteen, within 56.
    #[test]
    fn root_srvs_of_constant_views_keep_within_the_stages_budget() {
        let views = |table: u8| {
            let mut body = Vec::new();
            for entry in 1..=16u32 {
                body.extend(smem(S_LOAD_DWORDX4, 16, table, 32 * entry, NO_SOFFSET));
                for k in 0..entry.saturating_sub(13).max(1) {
                    body.extend(smem(
                        S_BUFFER_LOAD_DWORD,
                        20 + k as u8,
                        16,
                        4 * k,
                        NO_SOFFSET,
                    ));
                }
            }
            body
        };
        let order = |s: &HostShader| {
            s.direct_constants
                .iter()
                .map(|d| (d.root_slot, d.entry))
                .collect::<Vec<_>>()
        };
        let (mesh, _) = mesh_translated(&views(8));
        let kept = mesh.direct_constants.len();
        assert!((3..16).contains(&kept), "{:?}", order(&mesh));
        assert!(
            root_dwords(&mesh) <= 30,
            "{} dwords: {:?}",
            root_dwords(&mesh),
            order(&mesh)
        );
        let want: Vec<(u8, u32)> = [16, 15]
            .into_iter()
            .chain(1..)
            .take(kept)
            .enumerate()
            .map(|(k, e)| (128 + k as u8, e))
            .collect();
        assert_eq!(order(&mesh), want);
        let compute = build_cs_full(&views(4), false, [1, 1, 1], false, true, None, |_| {});
        assert_eq!(compute.direct_constants.len(), 16, "{:?}", order(&compute));
        assert!(
            root_dwords(&compute) <= 56,
            "{} dwords",
            root_dwords(&compute)
        );
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![
            s_mov_b32(12, 128),
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            s_cbranch_execz(3),
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![
            v_cmp_eq_v0(0),
            s_and_saveexec_vcc(20),
            0xBF80_0000 | 9 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A device as [`device`] makes it, with the debug layer and GPU-based validation on when
    /// `LARP_TEST_GBV` is set: then an error if either cannot be turned on or the device has no
    /// info queue (no debug layer on it), rather than a device without them.
    fn checked_device(warp: bool) -> Result<Host, String> {
        let gbv = crate::env_var_os("TEST_GBV").is_some();
        if gbv {
            // SAFETY: a plain D3D12 call with a valid out pointer, before any device is made.
            unsafe {
                let mut debug: Option<ID3D12Debug1> = None;
                D3D12GetDebugInterface(&mut debug)
                    .map_err(|e| format!("LARP_TEST_GBV: no debug interface: {}", e.message()))?;
                let d = debug.ok_or("LARP_TEST_GBV: no ID3D12Debug1 for GPU-based validation")?;
                d.EnableDebugLayer();
                d.SetEnableGPUBasedValidation(true);
            }
        }
        let host = device(warp)?;
        if gbv {
            host.device.cast::<ID3D12InfoQueue>().map_err(|e| {
                format!(
                    "LARP_TEST_GBV: the device has no info queue: {}",
                    e.message()
                )
            })?;
        }
        Ok(host)
    }

    /// Forgets the debug layer's stored messages on `host`'s device.
    fn clear_debug_messages(host: &Host) {
        if let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() {
            // SAFETY: a plain call on a live info queue.
            unsafe { queue.ClearStoredMessages() };
        }
    }

    /// The debug layer's stored messages on `host`'s device (none without it), each with its
    /// severity (`D3D12_MESSAGE_SEVERITY`: 0 corruption, 1 error, 2 warning, 3 info, 4 message).
    /// An error if the device has no info queue (no debug layer).
    fn debug_messages(host: &Host) -> Result<Vec<(i32, String)>, String> {
        let queue = host
            .device
            .cast::<ID3D12InfoQueue>()
            .map_err(|e| format!("no info queue: {}", e.message()))?;
        let mut out = Vec::new();
        // SAFETY: the message is read into a buffer of the length the queue reports.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let b = std::slice::from_raw_parts(
                        m.pDescription,
                        m.DescriptionByteLength.saturating_sub(1),
                    );
                    out.push((m.Severity.0, String::from_utf8_lossy(b).into_owned()));
                }
            }
        }
        Ok(out)
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(
                device,
                512,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let zeros = buffer(
                device,
                1 << 16,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let back = buffer(
                device,
                512,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            // (the root signature indexes the sampler heap too: one must be bound)
            let samplers: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + k as usize * step,
                };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(
                device,
                256,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let mut p = std::ptr::null_mut();
            lists
                .Map(0, None, Some(&mut p))
                .map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            let zero_va = zeros.GetGPUVirtualAddress();
            let mut scratch = Vec::new();
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => {
                        list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(
                            device,
                            1 << 16,
                            D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_STATE_COMMON,
                        );
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    (RootType::Other(crate::emit::USER_ZERO), 0) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(
                &target,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through. With
    /// `LARP_TEST_GBV` (the debug layer and GPU-based validation) the hardware backend must run
    /// and the debug layer must report no corruption, error or warning; WARP may refuse the
    /// console's wave size.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        let gbv = crate::env_var_os("TEST_GBV").is_some();
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        let mut ran = Vec::new();
        let mut skipped = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let host = match checked_device(warp) {
                Ok(host) => host,
                Err(e) => {
                    eprintln!("{backend}: no device: {e}");
                    skipped.push(format!("{backend}: no device: {e}"));
                    continue;
                }
            };
            // (what the debug layer said of making the device, such as CheckFeatureSupport being
            // superseded under the Agility SDK, is not this program's)
            clear_debug_messages(&host);
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                skipped.push(format!("{backend}: no pipeline: {e}"));
                continue;
            }
            let got = run_two_views(&host, &shader);
            let messages = match debug_messages(&host) {
                Ok(messages) => messages,
                Err(e) if gbv => panic!("{backend}: LARP_TEST_GBV: {e}"),
                Err(_) => Vec::new(),
            };
            for (severity, m) in messages {
                eprintln!("{backend} debug layer ({severity}): {m}");
                if gbv && severity <= 2 {
                    wrong.push(format!(
                        "{backend}: debug layer message of severity {severity}: {m}"
                    ));
                }
            }
            ran.push(backend);
            let words = match got {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!(
                    "{backend}: a lane that skipped the region stored through another view: {by}"
                ));
            }
        }
        if gbv {
            assert!(
                ran.contains(&"hardware"),
                "LARP_TEST_GBV: the hardware backend did not run ({})",
                skipped.join("; ")
            );
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(
        op: u8,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        idxen: bool,
        glc: bool,
    ) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![
            s_mov_b32(7, 0x80),
            vop1(0x001, 5, 129),
            vop1(0x001, 0, 135),
            vop1(0x001, 1, 131),
        ];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops
            .iter()
            .position(|o| o == handle)
            .unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [
            (0x32, "atomicBinOp.i32"),
            (0x31, "atomicCompareExchange.i32"),
        ] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(
                    typed.iter().find(|o| o.starts_with("atomic")),
                    Some(&name),
                    "{handle}: {ops:?}"
                );
            }
            assert_eq!(
                ops.iter().filter(|o| *o == name).count(),
                3,
                "two typed and a raw {name}: {ops:?}"
            );
            assert!(
                ops.iter().any(|o| o == "handle 0x100b 0x0"),
                "the raw handle: {ops:?}"
            );

            let ops = atomic_ops(op, false);
            assert!(
                !ops.iter().any(|o| o.starts_with("handle 0x100a")),
                "no typed handle: {ops:?}"
            );
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    /// `v_cvt_f16_f32 v0, v1`, rounding to nearest even.
    const CVT_F16: u32 = vop1(0x00a, 0, vgpr(1));

    /// A conversion to f16 to nearest even scales to the half's units and rounds them with
    /// the host's `round_ne` (no bit arithmetic for the rounding), and gives IEEE 754's bits
    /// on the hardware adapter and on WARP, whose own `fptrunc float to half` truncates.
    #[test]
    fn round_to_nearest_f16_is_ieee_754s_on_every_host() {
        let (shader, ops) = super::super::shader::recording(|| build_valu_cs(&[CVT_F16]));
        assert_eq!(
            ops.iter().filter(|o| *o == "unary.f32").count(),
            1,
            "one round_ne: {ops:?}"
        );
        let cases: Vec<[u32; 4]> = super::f16_cases()
            .into_iter()
            .step_by(64)
            .map(|x| [x, 0, 0, 0])
            .collect();
        run_cases(&shader, &cases, |backend, case, got| {
            let want = super::ieee_f16(case[0]);
            assert_eq!(
                got & 0xFFFF,
                want,
                "{backend}: {:#010x} ({})",
                case[0],
                f32::from_bits(case[0])
            );
        });
    }

    /// Toward zero (`v_cvt_pkrtz_f16_f32`) stays on the bits, as before.
    #[test]
    fn round_toward_zero_f16_stays_on_the_bits() {
        let (_, ops) =
            super::super::shader::recording(|| build_valu_cs(&[vop2(0x02f, 0, vgpr(1), 2)]));
        assert!(!ops.iter().any(|o| o == "unary.f32"), "{ops:?}");
    }

    mod bfe_tests {
        use super::*;
        use crate::emit::{HostShader, host};

        const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | vdst as u32,
                ((src2 as u32 & 0x1FF) << 18)
                    | ((src1 as u32 & 0x1FF) << 9)
                    | (src0 as u32 & 0x1FF),
            ]
        }
        const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
            (0x2 << 30)
                | ((op as u32 & 0x7F) << 23)
                | ((sdst as u32 & 0x7F) << 16)
                | ((src1 as u32) << 8)
                | src0 as u32
        }

        fn run_both_backends(sh: &HostShader, cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let _one = host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (warp, label) in [(false, "hardware"), (true, "warp")] {
                if let Ok(host) = device(warp) {
                    let res = run(&host, sh, cases, None)
                        .unwrap_or_else(|e| panic!("{label} dispatch failed: {e}"));
                    out.push((label, res));
                }
            }
            assert!(
                !out.is_empty(),
                "neither hardware nor WARP D3D12 device available"
            );
            out
        }

        #[test]
        fn bfe_ubfe_ibfe_and_sbfe_match_rdna2_on_gpu() {
            // Test v_bfe_u32 (0x148), v_bfe_i32 (0x149), s_bfe_u32 (0x27), s_bfe_i32 (0x28),
            // including dynamic and literal src1 forms for s_bfe.
            let ref_bfe = |a: u32, off: u32, w: u32, signed: bool| -> u32 {
                let off = off & 31;
                if w >= 32 {
                    if signed {
                        ((a as i32) >> off) as u32
                    } else {
                        a >> off
                    }
                } else if w == 0 {
                    0
                } else if w + off < 32 {
                    if signed {
                        (((a << (32 - w - off)) as i32) >> (32 - w)) as u32
                    } else {
                        (a << (32 - w - off)) >> (32 - w)
                    }
                } else if signed {
                    ((a as i32) >> off) as u32
                } else {
                    a >> off
                }
            };

            let cases: Vec<[u32; 4]> = vec![
                [0xDEAD_BEEF, 0, 8, 0],
                [0xDEAD_BEEF, 4, 12, 0],
                [0xDEAD_BEEF, 24, 10, 0], // w + off >= 32, bit31=1
                [0x7EAD_BEEF, 24, 10, 0], // w + off >= 32, bit31=0
                [0x8000_0001, 0, 1, 0],
                [0x8000_0001, 31, 1, 0],
                [0xABCD_1234, 5, 0, 0], // w == 0
                [0xABCD_1234, 3, 31, 0],
                [0xABCD_1234, 5, 32, 0], // v_bfe wraps 32 -> 0; s_bfe keeps all bits
                [0xF000_0000, 4, 48, 0], // v_bfe wraps 48 -> 16; s_bfe keeps all bits
            ];

            // 1. v_bfe_u32 & v_bfe_i32
            for (op, signed, label) in [
                (0x148u16, false, "v_bfe_u32"),
                (0x149u16, true, "v_bfe_i32"),
            ] {
                let body = vop3(op, 0, vgpr(1), vgpr(2), vgpr(3));
                let sh = build_valu_cs(&body);
                for (backend, res) in run_both_backends(&sh, &cases) {
                    for (&[a, off, w, _], &got) in cases.iter().zip(res.iter()) {
                        let want = ref_bfe(a, off, w & 31, signed);
                        assert_eq!(got, want, "{label} ({backend}) a={a:#x} off={off} w={w}");
                    }
                }
            }

            // 2. Dynamic s_bfe_u32 & s_bfe_i32 (src1 = (w << 16) | off passed in s1)
            let s_cases: Vec<[u32; 4]> = cases
                .iter()
                .map(|&[a, off, w, _]| [a, (w << 16) | (off & 31), 0, 0])
                .collect();
            for (op, signed, label) in [(0x27u8, false, "s_bfe_u32"), (0x28u8, true, "s_bfe_i32")] {
                let body = [sop2(op, 12, 0, 1), vop1(0x001, 0, sgpr(12))];
                let sh = build_valu_cs(&body);
                for (backend, res) in run_both_backends(&sh, &s_cases) {
                    for (&[a, off, w, _], &got) in cases.iter().zip(res.iter()) {
                        let want = ref_bfe(a, off, w & 0x7F, signed);
                        assert_eq!(got, want, "{label} ({backend}) a={a:#x} off={off} w={w}");
                    }
                }
            }

            // 3. Literal-operand s_bfe_u32 & s_bfe_i32 (tests both w < 32 and w >= 32 constant paths)
            let inputs: Vec<[u32; 4]> = vec![
                [0xDEAD_BEEF, 0, 0, 0],
                [0x7EAD_BEEF, 0, 0, 0],
                [0x8000_0001, 0, 0, 0],
                [0x0000_0000, 0, 0, 0],
            ];
            for (off, w) in [(5u32, 0u32), (24, 10), (5, 32), (4, 48)] {
                let lit = (w << 16) | (off & 31);
                for (op, signed, label) in [
                    (0x27u8, false, "s_bfe_u32_lit"),
                    (0x28u8, true, "s_bfe_i32_lit"),
                ] {
                    let body = [sop2(op, 12, 0, 0xFF), lit, vop1(0x001, 0, sgpr(12))];
                    let sh = build_valu_cs(&body);
                    for (backend, res) in run_both_backends(&sh, &inputs) {
                        for (&[a, ..], &got) in inputs.iter().zip(res.iter()) {
                            let want = ref_bfe(a, off, w, signed);
                            assert_eq!(got, want, "{label} ({backend}) a={a:#x} off={off} w={w}");
                        }
                    }
                }
            }
        }
    }

    mod ushort_mod4_tests {
        use super::*;
        use crate::emit::{HostShader, host};

        const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
            ((op & 0x3F) << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | (src0 as u32 & 0x1FF)
        }

        fn run_both_backends(sh: &HostShader, cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let _one = host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (warp, label) in [(false, "hardware"), (true, "warp")] {
                if let Ok(host) = device(warp) {
                    let res = run(&host, sh, cases, None)
                        .unwrap_or_else(|e| panic!("{label} dispatch failed: {e}"));
                    out.push((label, res));
                }
            }
            assert!(
                !out.is_empty(),
                "neither hardware nor WARP D3D12 device available"
            );
            out
        }

        #[test]
        fn buffer_load_ushort_aligned_and_straddling_match_on_gpu() {
            // MUBUF op=0x0A (buffer_load_ushort), offen=bit 12
            const fn buffer_load_ushort_offen(vdst: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
                [
                    0x38 << 26 | 0x0A << 18 | 1 << 12,
                    0x80 << 24
                        | ((srsrc as u32 >> 2) & 0x1F) << 16
                        | (vdst as u32) << 8
                        | vaddr as u32,
                ]
            }

            // 1. Provably even dynamic offset `(v1 << 1)` has smaller DXIL than arbitrary `v1`.
            let mut body_even = vec![vop2(0x1a, 5, 128 + 1, 1)]; // v5 = v1 << 1
            body_even.extend_from_slice(&buffer_load_ushort_offen(0, 5, 8));
            let body_any = buffer_load_ushort_offen(0, 1, 8);
            let sh_even = build_valu_cs(&body_even);
            let sh_any = build_valu_cs(&body_any);
            assert!(
                sh_even.dxil.len() < sh_any.dxil.len(),
                "provably even buffer_load_ushort should elide 2nd rawBufferLoad: even={} any={}",
                sh_even.dxil.len(),
                sh_any.dxil.len()
            );

            // 2. Live GPU + WARP check of even (off=0,2) and straddling (off=3) ushort loads:
            // Pre-store 0x3322_1100 at off 4 and 0x7766_5544 at off 8, then read at
            // off = 4 + (v1 << 1) (provably even) and off = 4 + v2 (may straddle).
            let mut body_live = Vec::new();
            body_live.extend_from_slice(&[vop1(0x001, 5, 0xFF), 0x3322_1100]);
            body_live.extend_from_slice(&[vop1(0x001, 6, 0xFF), 0x7766_5544]);
            body_live.extend_from_slice(&buffer_store_dword(5, 8, 4));
            body_live.extend_from_slice(&buffer_store_dword(6, 8, 8));
            // v5 = (v1 << 1) + 4  (provably even)
            body_live.push(vop2(0x1a, 5, 128 + 1, 1));
            body_live.push(vop2(0x25, 5, 128 + 4, 5));
            body_live.extend_from_slice(&buffer_load_ushort_offen(7, 5, 8));
            // v6 = v2 + 4  (may straddle at v2 == 3)
            body_live.push(vop2(0x25, 6, 128 + 4, 2));
            body_live.extend_from_slice(&buffer_load_ushort_offen(8, 6, 8));
            // v0 = v7 | (v8 << 16)
            body_live.push(vop2(0x1a, 8, 128 + 16, 8));
            body_live.push(vop2(0x1c, 0, vgpr(7), 8));
            let sh_live = build_valu_cs(&body_live);
            // Memory at [4..12]: bytes [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77]
            // v1=0 -> byte 4 -> 0x1100; v2=1 -> byte 5 -> 0x2211
            // v1=1 -> byte 6 -> 0x3322; v2=3 -> byte 7 (straddles) -> 0x4433
            // v1=2 -> byte 8 -> 0x5544; v2=2 -> byte 6 -> 0x3322
            let cases = [[0, 1, 0, 0], [1, 3, 0, 0], [2, 2, 0, 0]];
            let wants = [0x2211_1100u32, 0x4433_3322u32, 0x3322_5544u32];
            for (backend, res) in run_both_backends(&sh_live, &cases) {
                assert_eq!(res, wants, "buffer_load_ushort ({backend}) mismatch");
            }
        }
    }

    mod div_chain_tests {
        use super::*;
        use crate::emit::{HostShader, host};

        const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
            ((op & 0x3F) << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | (src0 as u32 & 0x1FF)
        }
        const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | vdst as u32,
                ((src2 as u32 & 0x1FF) << 18)
                    | ((src1 as u32 & 0x1FF) << 9)
                    | (src0 as u32 & 0x1FF),
            ]
        }
        const fn vop3_neg(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, neg: u8) -> [u32; 2] {
            [
                (0x35 << 26) | ((op as u32 & 0x3FF) << 16) | vdst as u32,
                ((neg as u32 & 7) << 29)
                    | ((src2 as u32 & 0x1FF) << 18)
                    | ((src1 as u32 & 0x1FF) << 9)
                    | (src0 as u32 & 0x1FF),
            ]
        }
        const fn vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
            [
                (0x35 << 26)
                    | ((op as u32 & 0x3FF) << 16)
                    | ((sdst as u32 & 0x7F) << 8)
                    | vdst as u32,
                ((src2 as u32 & 0x1FF) << 18)
                    | ((src1 as u32 & 0x1FF) << 9)
                    | (src0 as u32 & 0x1FF),
            ]
        }

        fn run_both_backends(sh: &HostShader, cases: &[[u32; 4]]) -> Vec<(&'static str, Vec<u32>)> {
            let _one = host::GPU_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (warp, label) in [(false, "hardware"), (true, "warp")] {
                if let Ok(host) = device(warp) {
                    let res = run(&host, sh, cases, None)
                        .unwrap_or_else(|e| panic!("{label} dispatch failed: {e}"));
                    out.push((label, res));
                }
            }
            assert!(
                !out.is_empty(),
                "neither hardware nor WARP D3D12 device available"
            );
            out
        }

        #[test]
        fn div_chain_fold_matches_ieee_on_gpu() {
            // Full console RDNA 2 IEEE fdiv sequence: num = v1, den = v2 -> v0 = v1 / v2.
            // v5 = v_div_scale_f32(num, den, num) -> s12
            // v6 = v_div_scale_f32(den, den, num) -> vcc (106)
            // v7 = v_rcp_f32(v6)
            // v8 = v_fma_f32(-v6, v7, 1.0)
            // v7 = v_fma_f32(v8, v7, v7)
            // v8 = v_mul_f32(v5, v7)
            // v9 = v_fma_f32(-v6, v8, v5)
            // v8 = v_div_fmas_f32(v9, v7, v8) [reads vcc]
            // v0 = v_div_fixup_f32(v8, v2, v1)
            let mut body = Vec::new();
            body.extend_from_slice(&vop3b(0x16d, 5, 12, vgpr(1), vgpr(2), vgpr(1)));
            body.extend_from_slice(&vop3b(0x16d, 6, 106, vgpr(2), vgpr(2), vgpr(1)));
            body.push(vop1(0x02a, 7, vgpr(6)));
            body.extend_from_slice(&vop3_neg(0x14b, 8, vgpr(6), vgpr(7), 242, 1));
            body.extend_from_slice(&vop3(0x14b, 7, vgpr(8), vgpr(7), vgpr(7)));
            body.push(vop2(0x08, 8, vgpr(5), 7));
            body.extend_from_slice(&vop3_neg(0x14b, 9, vgpr(6), vgpr(8), vgpr(5), 1));
            body.extend_from_slice(&vop3(0x16f, 8, vgpr(9), vgpr(7), vgpr(8)));
            body.extend_from_slice(&vop3(0x15f, 0, vgpr(8), vgpr(2), vgpr(1)));

            // Unfolded control: breaks `v_div_scale` verification by feeding `v_div_fixup`
            // a perturbed `v_div_fmas` operand (extra `v_add_f32 v8, v8, 0.0` before fixup),
            // so it executes the exact software sequence without folding.
            let mut body_unfolded = body[..body.len() - 2].to_vec();
            body_unfolded.push(vop2(0x03, 8, 128, 8)); // v_add_f32 v8, 0.0, v8
            body_unfolded.extend_from_slice(&vop3(0x15f, 0, vgpr(8), vgpr(2), vgpr(1)));

            let sh_fold = build_valu_cs(&body);
            let sh_unfolded = build_valu_cs(&body_unfolded);
            assert!(
                sh_fold.dxil.len() + 400 < sh_unfolded.dxil.len(),
                "folded fdiv should shrink DXIL significantly: fold={} unfolded={}",
                sh_fold.dxil.len(),
                sh_unfolded.dxil.len()
            );

            let cases: Vec<[u32; 4]> = vec![
                [1.0f32.to_bits(), 3.0f32.to_bits(), 0, 0],
                [(-7.5f32).to_bits(), 2.25f32.to_bits(), 0, 0],
                [1e35f32.to_bits(), 1e-35f32.to_bits(), 0, 0], // overflow -> +Inf
                [(-1e35f32).to_bits(), 1e-35f32.to_bits(), 0, 0], // overflow -> -Inf
                [1e-35f32.to_bits(), 1e35f32.to_bits(), 0, 0], // underflow -> +0
                [(-1e-35f32).to_bits(), 1e35f32.to_bits(), 0, 0], // underflow -> -0
                [0x0040_0000, 2.0f32.to_bits(), 0, 0],         // subnormal / 2.0
                [0x0080_0000, 4.0f32.to_bits(), 0, 0],         // min normal -> subnormal
                [1.0f32.to_bits(), 0x0040_0000, 0, 0],         // 1.0 / subnormal
                [0.0f32.to_bits(), 0.0f32.to_bits(), 0, 0],    // 0 / 0 -> NaN
                [f32::INFINITY.to_bits(), f32::INFINITY.to_bits(), 0, 0], // Inf / Inf -> NaN
                [1.0f32.to_bits(), 0.0f32.to_bits(), 0, 0],    // +1 / +0 -> +Inf
                [(-1.0f32).to_bits(), 0.0f32.to_bits(), 0, 0], // -1 / +0 -> -Inf
                [1.0f32.to_bits(), (-0.0f32).to_bits(), 0, 0], // +1 / -0 -> -Inf
                [0.0f32.to_bits(), (-2.0f32).to_bits(), 0, 0], // +0 / -2 -> -0
                [(-0.0f32).to_bits(), (-2.0f32).to_bits(), 0, 0], // -0 / -2 -> +0
                [1.0f32.to_bits(), f32::INFINITY.to_bits(), 0, 0], // 1 / Inf -> +0
                [f32::INFINITY.to_bits(), (-2.0f32).to_bits(), 0, 0], // Inf / -2 -> -Inf
                [0x7FC0_0000, 1.0f32.to_bits(), 0, 0],         // NaN / 1 -> NaN
                [1.0f32.to_bits(), 0x7FC0_0000, 0, 0],         // 1 / NaN -> NaN
            ];
            let base = run_both_backends(&sh_unfolded, &cases);
            let fold = run_both_backends(&sh_fold, &cases);
            for ((label, rb), (_, rf)) in base.iter().zip(fold.iter()) {
                for (&[n, d, ..], (&gb, &gf)) in cases.iter().zip(rb.iter().zip(rf.iter())) {
                    let fb = f32::from_bits(gb);
                    let ff = f32::from_bits(gf);
                    if fb.is_nan() {
                        assert!(
                            ff.is_nan(),
                            "{label} {n:#x}/{d:#x}: expected NaN, got {gf:#x}"
                        );
                    } else if fb.is_infinite() || gb == 0 || gb == 0x8000_0000 {
                        assert_eq!(gf, gb, "{label} {n:#x}/{d:#x}: got {gf:#x}, want {gb:#x}");
                    } else {
                        let ulp = gb.abs_diff(gf);
                        assert!(
                            ulp <= 2,
                            "{label} {n:#x}/{d:#x}: ulp={ulp} got {gf:#x} want {gb:#x}"
                        );
                    }
                }
            }
        }
    }

    /// The console's integer dot product of four signed bytes: `acc` plus the
    /// products of the bytes of `a` and `b`, wrapping at 32 bits.
    fn dot4_i8_reference(a: u32, b: u32, acc: u32) -> u32 {
        let byte = |x: u32, i: u32| i32::from((x >> (8 * i)) as u8 as i8);
        (0..4).fold(acc as i32, |s, i| s.wrapping_add(byte(a, i) * byte(b, i))) as u32
    }

    /// `v_dot4c_i32_i8` (VOP2: the destination is the accumulator) and
    /// `v_dot4_i32_i8` (VOP3P) add the four signed byte products of the two
    /// sources, wrapping at 32 bits: the float form is exact here (the sum
    /// reaches 2^16), including the halves `op_sel`/`op_sel_hi` pick.
    #[test]
    fn integer_dot4_adds_signed_byte_products_with_wraparound() {
        // v_mov_b32 v0, v3; v_dot4c_i32_i8 v0, v1, v2 (VOP2 opcode 0x0D: the
        // destination is the accumulator).
        let dot4c = build_valu_cs(&[vop1(0x001, 0, vgpr(3)), 0x1A00_0501]);
        // v_dot4_i32_i8 v0, v1, v2, v3 (VOP3P opcode 0x16, op_sel_hi:[1,1,1]).
        let dot4 = build_valu_cs(&[0xCC16_4000, 0x1C0E_0501]);
        // The same, op_sel:[0,1,0] op_sel_hi:[1,0,1]: the halves of v2 swapped.
        let swapped = build_valu_cs(&[0xCC16_5000, 0x0C0E_0501]);
        // The same, op_sel_hi:[1,0,1]: the low half of v2 twice.
        let low_twice = build_valu_cs(&[0xCC16_4000, 0x0C0E_0501]);
        let cases: &[[u32; 4]] = &[
            [0x0102_0304, 0x0506_0708, 10, 0],
            [0x80FF_7F01, 0x80FF_7F01, 0, 0],
            [0x7F7F_7F7F, 0x7F7F_7F7F, 0x7FFF_FFFF, 0],
            [0x8080_8080, 0x7F7F_7F7F, 5, 0],
            [0x12F3_C47A, 0xE5D6_0B91, 0xFFFF_FF00, 0],
            // The largest sum, 4 x (-128 x -128) = 2^16, the exactness limit
            // of the float path.
            [0x8080_8080, 0x8080_8080, 0, 0],
            [0x8080_8080, 0x8080_8080, 0x7FFF_FFFF, 0],
            [0x8000_0080, 0x80FF_8001, 0xFFFF_0000, 0],
        ];
        let shaders: [(&str, &HostShader, fn(u32) -> u32); 4] = [
            ("v_dot4c_i32_i8", &dot4c, |b| b),
            ("v_dot4_i32_i8", &dot4, |b| b),
            ("v_dot4_i32_i8 swapped", &swapped, |b| b.rotate_left(16)),
            ("v_dot4_i32_i8 low twice", &low_twice, |b| {
                b & 0xFFFF | b << 16
            }),
        ];
        for (label, shader, src1) in shaders {
            run_cases(shader, cases, |backend, [a, b, acc, _], got| {
                let want = dot4_i8_reference(a, src1(b), acc);
                assert_eq!(
                    got, want,
                    "{backend}: {label}({a:#010x}, {b:#010x}, {acc:#010x}) = {got:#010x}, want {want:#010x}",
                );
            });
        }
    }
    #[test]
    fn m1_dynamic_deferred_mesh_alloc_and_fallback() {
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let lower_mesh = |verts_sgpr: u8, prims_sgpr: u8| -> (lower::Lowered, Vec<String>) {
            let words: &[u32] = &[
                // BB0 (idom, uniform across all 128 threads):
                // s_lshr_b32 s10, s3 (MergedWaveInfo), 24
                sop2(0x20, 10, 3, 128 + 24),
                // s_cmp_eq_u32 s10, 0
                sopc(0x06, 10, 128),
                // s_cbranch_scc0 +4 (waves 1..3 skip BB_alloc's 4 dwords)
                0xBF84_0004,
                // BB1 (BB_alloc, wave 0 only):
                // s_lshl_b32 s11, s<prims>, 12
                sop2(0x1E, 11, prims_sgpr, 128 + 12),
                // s_or_b32 s11, s11, s<verts>
                sop2(0x10, 11, 11, verts_sgpr),
                // s_mov_b32 m0 (124), s11
                s_mov_b32(124, 11),
                // s_sendmsg sendmsg(GS_ALLOC_REQ = 9)
                0xBF90_0009,
                // BB2 (exports):
                // v_mov_b32 v0, 0 (prim indices = 0,0,0)
                vop1(0x001, 0, 128),
                // v_mov_b32 v1, 1.0 (inline 242)
                vop1(0x001, 1, 242),
                // exp prim v0, off, off, off (target 20, en=1)
                0xF800_0141,
                0x0000_0000,
                // exp pos0 v1, v1, v1, v1 done (target 12, done=1, en=0xF)
                0xF800_08CF,
                0x0101_0101,
                S_ENDPGM,
            ];
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 4,
                layout: vec![RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: Vec::new(),
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: Vec::new(),
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res =
                resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            let pos = super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: vec![pos],
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
                .expect("lower mesh")
            })
        };

        // 1. Uniform user-data counts (s8, s9): M1 activates -> deferred dynamic SetMeshOutputCounts!
        let (dyn_mesh, dyn_ops) = lower_mesh(8, 9);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = dyn_mesh.dxil.clone();
            v.validate(&mut copy)
                .expect("M1 dynamic deferred mesh shader must pass DXIL validator");
        }
        let cbuf_pos = dyn_ops
            .iter()
            .position(|o| o == "cbufferLoadLegacy.i32")
            .expect("user-data cbuffer load");
        let counts_pos = dyn_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        let emit_pos = dyn_ops
            .iter()
            .position(|o| o == "emitIndices")
            .expect("emitIndices");
        assert!(
            counts_pos > cbuf_pos,
            "M1 must defer setMeshOutputCounts until after user-data counts are loaded: {dyn_ops:?}"
        );
        assert!(
            emit_pos > counts_pos,
            "emitIndices must follow dynamic setMeshOutputCounts: {dyn_ops:?}"
        );
        // Dynamic counts emit two UMin clamps (`binary.i32`) before `setMeshOutputCounts`.
        let umins_before = dyn_ops[..counts_pos]
            .iter()
            .filter(|o| *o == "binary.i32")
            .count();
        assert_eq!(
            umins_before, 2,
            "M1 must clamp dynamic out_v and out_p against declared maxima before setMeshOutputCounts: {dyn_ops:?}"
        );

        // 2. Non-uniform count (`s3` MergedWaveInfo): M1 MUST reject and fall back to static prologue!
        let (fb_mesh, fb_ops) = lower_mesh(3, 9);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = fb_mesh.dxil.clone();
            v.validate(&mut copy)
                .expect("M1 fallback mesh shader must pass DXIL validator");
        }
        let fb_counts = fb_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("fallback setMeshOutputCounts");
        let fb_umins_before = fb_ops[..fb_counts]
            .iter()
            .filter(|o| *o == "binary.i32")
            .count();
        assert_eq!(
            fb_umins_before, 0,
            "non-uniform MergedWaveInfo count must fall back to static mesh_prologue: {fb_ops:?}"
        );
    }

    #[test]
    fn m1_gta6_mesh_alloc_oob_phase_b_and_lds_broadcast() {
        let sop1 = |op: u32, sdst: u8, src0: u8| -> u32 {
            0xBE80_0000 | (u32::from(sdst) << 16) | (op << 8) | u32::from(src0)
        };
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopk = |op: u32, sdst: u8, imm: u16| -> u32 {
            (0xBu32 << 28) | (op << 23) | (u32::from(sdst) << 16) | u32::from(imm)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let sopp = |op: u32, imm: u16| -> u32 { 0xBF80_0000 | (op << 16) | u32::from(imm) };
        let vopc = |op: u32, vsrc1: u8, src0: u16| -> u32 {
            0x7C00_0000 | (op << 17) | (u32::from(vsrc1) << 9) | (u32::from(src0) & 0x1FF)
        };
        let vop3 = |op: u32, vdst: u8, src0: u16, src1: u16, src2: u16| -> [u32; 2] {
            [
                0xD400_0000 | (op << 16) | u32::from(vdst),
                (u32::from(src2) << 18) | (u32::from(src1) << 9) | u32::from(src0),
            ]
        };

        let lower_gta6_mesh = |non_uniform_counts: bool| -> (lower::Lowered, Vec<String>) {
            let mut w: Vec<u32> = Vec::new();
            // Compute flat thread ID in v0 (exact GTA 6 wave64 pattern):
            //   s_bfe_u32 s10, s3 (MergedWaveInfo), (4 << 16) | 24
            //   v_mbcnt_lo_u32_b32 v0, -1, 0
            //   v_mbcnt_hi_u32_b32 v0, -1, v0
            //   v_lshl_add_u32 v0, s10, 6, v0
            w.push(sop2(0x27, 10, 3, 0xFF));
            w.push((4u32 << 16) | 24);
            w.extend(vop3(0x365, 0, 193, 128, 0));
            w.extend(vop3(0x366, 0, 193, 256, 0));
            w.extend(vop3(0x346, 0, 10, 128 + 6, 256));
            // v1 = 1.0 (vertex pos), v3 = 0 (prim indices)
            w.push(vop1(0x001, 1, 242));
            w.push(vop1(0x001, 3, 128));
            // Read MeshGroup (v5) via v_readfirstlane_b32 s12, v5 (exact GTA 6 pattern).
            w.push(vop1(0x002, 12, 256 + 5));
            if non_uniform_counts {
                // Multi-instance style: count cone touches v0 (flat) via v_readfirstlane_b32.
                w.extend(vop3(0x125, 2, 256, 8, 0)); // v_add_nc_u32 v2, v0, s8
                w.push(vop1(0x002, 22, 256 + 2)); // v_readfirstlane_b32 s22, v2
                w.push(s_mov_b32(28, 9));
            } else {
                // Standard GTA 6: counts derived from MeshGroup (v5) + user data (s8, s9).
                w.push(sop2(0x10, 22, 8, 12)); // s_or_b32 s22, s8, s12
                w.push(s_mov_b32(28, 9));
            }
            // Exact GTA 6 BB_idom `oob` check + (1, 1) workaround + `tid == 0` guard:
            //   s_cmp_eq_u32 s22, 0; s_movk_i32 s14, 128; s_cselect_b64 s[0:1], EXEC, 0
            //   s_cmp_eq_u32 s28, 0; s_cselect_b64 s[2:3], EXEC, 0
            //   s_cmp_lt_u32 s14, s22; s_cselect_b64 s[4:5], EXEC, 0
            //   s_cmp_lt_u32 s14, s28; s_cselect_b64 s[6:7], EXEC, 0
            w.push(sopc(0x06, 22, 128));
            w.push(sopk(0x00, 14, 128));
            w.push(sop2(0x0B, 0, 126, 128));
            w.push(sopc(0x06, 28, 128));
            w.push(sop2(0x0B, 2, 126, 128));
            w.push(sopc(0x0A, 14, 22));
            w.push(sop2(0x0B, 4, 126, 128));
            w.push(sopc(0x0A, 14, 28));
            w.push(sop2(0x0B, 6, 126, 128));
            // Combine masks -> v_cndmask_b32 -> v_readfirstlane_b32 -> s[2:3] = oob ? EXEC : 0
            w.push(sop2(0x11, 0, 0, 2)); // s_or_b64 s[0:1], s[0:1], s[2:3]
            w.push(sop2(0x11, 2, 4, 6)); // s_or_b64 s[2:3], s[4:5], s[6:7]
            w.push(sop2(0x11, 0, 2, 0)); // s_or_b64 s[0:1], s[2:3], s[0:1]
            w.extend(vop3(0x101, 6, 128, 129, 0)); // v_cndmask_b32 v6, 0, 1, s[0:1]
            w.push(vop1(0x002, 0, 256 + 6)); // v_readfirstlane_b32 s0, v6
            w.push(sop2(0x0E, 0, 129, 0)); // s_and_b32 s0, 1, s0
            w.push(sopc(0x06, 0, 129)); // s_cmp_eq_u32 s0, 1
            w.push(sop1(0x04, 0, 126)); // s_mov_b64 s[0:1], EXEC
            w.push(sop2(0x0B, 2, 126, 128)); // s_cselect_b64 s[2:3], EXEC, 0
            w.extend(vop3(0x101, 6, 22, 129, 2)); // v_cndmask_b32 v6, s22, 1, s[2:3]
            w.extend(vop3(0x101, 7, 28, 129, 2)); // v_cndmask_b32 v7, s28, 1, s[2:3]
            w.push(sop2(0x13, 4, 2, 193)); // s_xor_b64 s[4:5], s[2:3], -1
            w.push(vop1(0x002, 6, 256 + 6)); // v_readfirstlane_b32 s6, v6
            w.push(vop1(0x002, 7, 256 + 7)); // v_readfirstlane_b32 s7, v7
            w.push(vopc(0xD2, 0, 128)); // v_cmpx_eq_u32 0, v0
            let br_skip_alloc = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz BB_join (patched below)

            // Exact GTA 6 BB_alloc 6-inst template:
            w.push(sop2(0x1E, 7, 7, 128 + 12)); // s_lshl_b32 s7, s7, 12
            w.push(sop2(0x15, 106, 126, 2)); // s_andn2_b64 vcc, EXEC, s[2:3]
            w.push(sop2(0x10, 6, 7, 6)); // s_or_b32 s6, s7, s6
            w.push(s_mov_b32(124, 6)); // s_mov_b32 m0, s6
            w.push(sopp(0x10, 9)); // s_sendmsg GS_ALLOC_REQ (9)
            let br_skip_oob = w.len();
            w.push(sopp(0x07, 0)); // s_cbranch_vccnz BB_join (patched below)

            // Exact GTA 6 BB_oob (tid == 0 && oob):
            w.push(sopp(0x0A, 0)); // s_barrier
            w.push(vop1(0x038, 6, 129)); // v_bfrev_b32 v6, 1 -> 0x80000000
            w.extend([0xF800_08C0, 0x0000_0000]); // exp pos0 off, done
            w.extend([0xF800_0941, 0x0000_0006]); // exp prim v6, done

            // Exact GTA 6 BB_join (BB_real prim guard):
            let bb_join = w.len();
            w.push(sop1(0x04, 126, 0)); // s_mov_b64 EXEC, s[0:1]
            w.push(sopp(0x0A, 0)); // s_barrier
            w.push(vopc(0xC4, 0, 28)); // v_cmp_gt_u32 vcc, s28, v0
            w.push(sop2(0x0F, 0, 106, 4)); // s_and_b64 s[0:1], vcc, s[4:5]
            w.push(sop1(0x24, 6, 0)); // s_and_saveexec_b64 s[6:7], s[0:1]
            let br_skip_prim = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz BB_vert_chk (patched below)

            // BB_real prim export:
            w.extend([0xF800_0941, 0x0000_0003]); // exp prim v3, done

            // BB_vert_chk (BB_real vert guard):
            let bb_vert_chk = w.len();
            w.push(sop1(0x04, 126, 6)); // s_mov_b64 EXEC, s[6:7]
            w.push(vopc(0xC4, 0, 22)); // v_cmp_gt_u32 vcc, s22, v0
            w.push(sop2(0x0F, 0, 106, 4)); // s_and_b64 s[0:1], vcc, s[4:5]
            w.push(sop1(0x24, 0, 0)); // s_and_saveexec_b64 s[0:1], s[0:1]
            let br_skip_vert = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz BB_end (patched below)

            // BB_real vert export:
            w.extend([0xF800_08CF, 0x0101_0101]); // exp pos0 v1, v1, v1, v1, done

            // BB_end:
            let bb_end = w.len();
            w.push(S_ENDPGM);

            // Patch relative dword branch targets.
            let patch = |words: &mut [u32], at: usize, target: usize| {
                let rel = (target as isize - (at as isize + 1)) as i16 as u16;
                words[at] = (words[at] & 0xFFFF_0000) | u32::from(rel);
            };
            patch(&mut w, br_skip_alloc, bb_join);
            patch(&mut w, br_skip_oob, bb_join);
            patch(&mut w, br_skip_prim, bb_vert_chk);
            patch(&mut w, br_skip_vert, bb_end);

            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: true,
                vgprs: 8,
                layout: vec![RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: Vec::new(),
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: Vec::new(),
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res =
                resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            let pos = super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: vec![pos],
                    prims: Vec::new(),
                    mesh_stride: 128,
                })
                .expect("lower GTA 6 mesh")
            })
        };

        // 1. Standard GTA 6 mesh shader: pure group-uniform counts via MeshGroup (v5) +
        //    user data + v_cndmask_b32/v_readfirstlane_b32 `oob` (1,1)->(0,0) + Phase B!
        let (std_mesh, std_ops) = lower_gta6_mesh(false);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = std_mesh.dxil.clone();
            v.validate(&mut copy)
                .expect("GTA 6 M1 standard mesh shader must pass DXIL validator");
        }
        let std_cbuf = std_ops
            .iter()
            .position(|o| o == "cbufferLoadLegacy.i32")
            .expect("user-data cbuffer load");
        let std_counts = std_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        assert!(
            std_counts > std_cbuf,
            "GTA 6 M1 must defer setMeshOutputCounts after user-data & compute: {std_ops:?}"
        );
        let std_umins_before = std_ops[..std_counts]
            .iter()
            .filter(|o| *o == "binary.i32")
            .count();
        assert!(
            std_umins_before >= 2,
            "GTA 6 M1 must clamp dynamic out_v/out_p before setMeshOutputCounts: {std_ops:?}"
        );
        assert!(
            !std_ops.iter().any(|o| o == "barrier"),
            "Pure uniform GTA 6 M1 must not emit an LDS broadcast barrier: {std_ops:?}"
        );
        let std_emits = std_ops.iter().filter(|o| *o == "emitIndices").count();
        assert_eq!(
            std_emits, 2,
            "Phase B must omit Phase-A pre-init emitIndices (leaving only BB_oob + BB_real): {std_ops:?}"
        );

        // 2. Multi-instance GTA 6 mesh shader: non-uniform `flat`-derived count cone
        //    with `tid == 0` guard -> M1 activates via Thread-0 LDS Broadcast + Phase A!
        let (inst_mesh, inst_ops) = lower_gta6_mesh(true);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = inst_mesh.dxil.clone();
            v.validate(&mut copy)
                .expect("GTA 6 M1 LDS-broadcast mesh shader must pass DXIL validator");
        }
        let inst_barrier = inst_ops
            .iter()
            .position(|o| o == "barrier")
            .expect("LDS broadcast barrier before setMeshOutputCounts");
        let inst_counts = inst_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        assert!(
            inst_barrier < inst_counts,
            "Thread-0 LDS broadcast barrier must precede setMeshOutputCounts: {inst_ops:?}"
        );
        let inst_emits = inst_ops.iter().filter(|o| *o == "emitIndices").count();
        assert_eq!(
            inst_emits, 3,
            "LDS-broadcast M1 must keep Phase-A emitIndices pre-init (Phase A + BB_oob + BB_real): {inst_ops:?}"
        );
    }

    #[test]
    fn p4_1_hoisted_mesh_alloc_pure_cone_and_empty_early_return() {
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };

        let lower_hoisted_mesh = |with_global_store: bool| -> (lower::Lowered, Vec<String>) {
            let mut words: Vec<u32> = vec![
                // Early compute BEFORE late-scheduled `prims = s9 + 1` and `GS_ALLOC_REQ`:
                vop1(0x001, 1, 242),     // v_mov_b32 v1, 1.0
                vop1(0x036, 1, vgpr(1)), // v_cos_f32 v1, v1 (`unary.f32`)
                vop1(0x001, 0, 128),     // v_mov_b32 v0, 0
            ];
            if with_global_store {
                // `Fields::Buffer` `buffer_store_dword` via Table UAV at s10 (external side effect!)
                words.push(s_mov_b32(11, 0x80));
                words.extend_from_slice(&s_load_dwordx4(16, 10));
                words.extend_from_slice(&buffer_store_dword(1, 16, 0));
            }
            // Late-scheduled `prims = prims_minus_1 + 1` (`s_add_u32 s12, s9, 1`)
            // right before the wave-0 `GS_ALLOC_REQ` branch:
            words.extend_from_slice(&[
                sop2(0x00, 12, 9, 129),      // s_add_u32 s12, s9, 1
                sop2(0x20, 10, 3, 128 + 24), // s_lshr_b32 s10, s3 (MergedWaveInfo), 24
                sopc(0x06, 10, 128),         // s_cmp_eq_u32 s10, 0
                0xBF84_0004,                 // s_cbranch_scc0 +4
                // BB_alloc (wave 0 only):
                sop2(0x1E, 11, 12, 128 + 12), // s_lshl_b32 s11, s12, 12
                sop2(0x10, 11, 11, 8),        // s_or_b32 s11, s11, s8
                s_mov_b32(124, 11),           // s_mov_b32 m0, s11
                0xBF90_0009,                  // s_sendmsg GS_ALLOC_REQ (9)
                // BB_export:
                0xF800_0141,
                0x0000_0000, // exp prim v0
                0xF800_08CF,
                0x0101_0101, // exp pos0 v1, v1, v1, v1, done
                S_ENDPGM,
            ]);
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 4,
                layout: vec![
                    RootParam {
                        root: RootType::Constants,
                        table_offset_dwords: 0,
                        sgprs: 2,
                        base_register: 0,
                        user_data: 0,
                        slot: 0,
                    },
                    RootParam {
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 2,
                        slot: 1,
                    },
                ],
                used: vec![UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 1,
                }],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: Vec::new(),
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res =
                resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource");
            let stage_io = io::raise(&p, &native).expect("io");
            let pos = super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            super::super::shader::recording(|| {
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &stage_io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: vec![pos],
                    prims: Vec::new(),
                    mesh_stride: 0,
                })
                .expect("lower P4-1 mesh")
            })
        };

        // 1. Pure mesh shader: `add(prims_minus_1, 1)` hoists ABOVE `v_cos_f32` (`unary.f32`)
        //    AND emits `if (out_v == 0) ret void` early return (`dxil_ret_count >= 2`).
        let (pure_mesh, pure_ops) = lower_hoisted_mesh(false);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = pure_mesh.dxil.clone();
            v.validate(&mut copy)
                .expect("P4-1 hoisted pure mesh shader must pass DXIL validator");
        }
        let counts_pos = pure_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        let cos_pos = pure_ops
            .iter()
            .position(|o| o == "unary.f32")
            .expect("v_cos_f32 unary.f32");
        assert!(
            counts_pos < cos_pos,
            "P4-1 pure-cone hoist must emit setMeshOutputCounts before vertex compute (counts={counts_pos}, cos={cos_pos}): {pure_ops:?}"
        );
        let pure_rets = lower::dxil_ret_count(&pure_mesh.dxil);
        assert!(
            pure_rets >= 2,
            "P4-1 pure mesh shader must emit early-return `ret void` for empty meshlets (rets={pure_rets})"
        );

        // 2. Mesh shader with `Fields::Flat` `global_store_dword`:
        //    still hoists `setMeshOutputCounts`, but MUST disable early return (`rets == 1`)!
        let (store_mesh, store_ops) = lower_hoisted_mesh(true);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = store_mesh.dxil.clone();
            v.validate(&mut copy)
                .expect("P4-1 global_store mesh shader must pass DXIL validator");
        }
        let store_counts = store_ops
            .iter()
            .position(|o| o == "setMeshOutputCounts")
            .expect("setMeshOutputCounts");
        let store_cos = store_ops
            .iter()
            .position(|o| o == "unary.f32")
            .expect("v_cos_f32 unary.f32");
        assert!(
            store_counts < store_cos,
            "P4-1 global_store mesh shader should still hoist setMeshOutputCounts before compute: {store_ops:?}"
        );
        let store_rets = lower::dxil_ret_count(&store_mesh.dxil);
        assert_eq!(
            store_rets, 1,
            "P4-1 mesh shader with Fields::Flat global_store MUST disable early return (rets={store_rets})"
        );
    }

    #[test]
    fn p4_3_bdd_picker_avoids_reordered_blowup() {
        use crate::ir::Value;
        use crate::structure::{Atom, Bools, Reordered};

        let mut b = Bools::test_new();
        // Selectors born FIRST (0..4), 16 data inputs born AFTER (4..20).
        // Forward order: 16-way MUX has 31 nodes. Reversed order: ~65,535 nodes!
        let sels: Vec<_> = (0..4u32)
            .map(|k| b.test_atom(Atom::Lane(Value(k)), k as usize))
            .collect();
        let data: Vec<_> = (0..16u32)
            .map(|k| b.test_atom(Atom::Lane(Value(100 + k)), (4 + k) as usize))
            .collect();

        // Build 4-way MUX (`s0, s1` over `d0..d3`): 7 forward nodes, > 7 reversed nodes.
        let m4_lo = b.test_ite(sels[1], data[1], data[0]);
        let m4_hi = b.test_ite(sels[1], data[3], data[2]);
        let mux4 = b.test_ite(sels[0], m4_hi, m4_lo);

        // Build 16-way MUX (`s0..s3` over `d0..d15`): 31 forward nodes, ~65,535 reversed nodes.
        let mut level = data.clone();
        for &sel in sels.iter().rev() {
            let mut next = Vec::with_capacity(level.len() / 2);
            for pair in level.chunks_exact(2) {
                next.push(b.test_ite(sel, pair[1], pair[0]));
            }
            level = next;
        }
        let mux16 = level[0];
        let orig16 = b.uncached_ops(mux16, 512, |_| false);
        assert_eq!(orig16, 31, "16-way MUX in forward order must have 31 nodes");

        let small = b.and(sels[0], sels[1]);

        let mut reordered = Reordered::new(&b);
        // 1. Exponential blowup on `mux16` MUST abort via per-call budget -> `None`.
        assert_eq!(
            reordered.import(&b, mux16),
            None,
            "Reordered::import must abort exponential MUX blowup within per-call budget"
        );
        // 2. Repeated import of the same blown-up node also returns `None` immediately.
        assert_eq!(reordered.import(&b, mux16), None);
        // 3. Budget abort MUST NOT poison `reordered`: importing `small` afterwards succeeds!
        let r_small = reordered
            .import(&b, small)
            .expect("per-call budget abort must NOT poison Reordered for subsequent small nodes");
        assert_eq!(reordered.uncached_ops(r_small, 64, |_| false), 2);

        // 4. For `mux4` (fits in budget 64), `reordered` has strictly MORE uncached ops than
        //    `st.bools`, so `lower.rs::boolean`'s `reordered_ops <= orig_ops` picker chooses `st.bools`.
        let orig4 = b.uncached_ops(mux4, 64, |_| false);
        assert_eq!(orig4, 7);
        let r_mux4 = reordered
            .import(&b, mux4)
            .expect("small 4-way MUX fits in per-call budget");
        let reord4 = reordered.uncached_ops(r_mux4, orig4 + 1, |_| false);
        assert!(
            reord4 > orig4,
            "reversed 4-way MUX should have more ops than original ({reord4} vs {orig4})"
        );
    }
    #[test]
    fn p4_4_wave64_emulation_readfirstlane_pair_and_ballot_dedup() {
        let _gpu_lock = super::super::host::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sop1 = |op: u32, sdst: u8, src0: u8| -> u32 {
            0xBE80_0000 | (u32::from(sdst) << 16) | (op << 8) | u32::from(src0)
        };
        let sop2 = |op: u32, sdst: u8, src0: u8, src1: u8| -> u32 {
            (2u32 << 30)
                | (op << 23)
                | (u32::from(sdst) << 16)
                | (u32::from(src1) << 8)
                | u32::from(src0)
        };
        let sopc = |op: u32, src0: u8, src1: u8| -> u32 {
            0xBF00_0000 | (op << 16) | (u32::from(src1) << 8) | u32::from(src0)
        };
        let vopc = |op: u32, vsrc1: u8, src0: u16| -> u32 {
            0x7C00_0000 | (op << 17) | (u32::from(vsrc1) << 9) | (u32::from(src0) & 0x1FF)
        };

        // 1. Wave64-emulated compute shader (`threads = [64, 1, 1]`, `TEST_HOST_WAVE32 = true`)
        //    combining guarded `v_readfirstlane_b32` (4.1: 4 -> 2 barriers + caches ballot)
        //    with `s_bcnt1_i32_b64` (`mask_dword` on `vcc`) and `s_cmp_lg_u64` on a distinct
        //    mask SSA value `s[24:25] = vcc & exec` with the SAME `Bool` `m` (`v0 >= s0`)
        //    in BB0 (4.4: 0 extra barriers each!).
        let body: Vec<u32> = vec![
            vopc(0xC3, 0, 0),             // v_cmp_le_u32 vcc, s0, v0  (m: v0 >= s0)
            s_and_saveexec_vcc64(20),     // s_and_saveexec_b64 s[20:21], vcc
            vop1(0x002, 22, vgpr(0)), // v_readfirstlane_b32 s22, v0 (guarded by m -> 2 bars + cache)
            sop1(0x04, 126, 20),      // s_mov_b64 exec, s[20:21]
            sop1(0x10, 23, 106),      // s_bcnt1_i32_b64 s23, vcc (`wave64_ballots` hit -> 0 bars)
            sop2(0x0F, 24, 106, 126), // s_and_b64 s[24:25], vcc, exec (distinct Value, same Bool m)
            sopc(0x13, 24, 128),      // s_cmp_lg_u64 s[24:25], 0 (`wave64_ballots` hit -> 0 bars)
            sop2(0x0A, 24, 129, 128), // s_cselect_b32 s24, 1, 0
            sop2(0x1E, 23, 23, 128 + 8), // s_lshl_b32 s23, s23, 8
            sop2(0x1E, 24, 24, 128 + 16), // s_lshl_b32 s24, s24, 16
            sop2(0x10, 22, 22, 23),   // s_or_b32 s22, s22, s23
            sop2(0x10, 22, 22, 24),   // s_or_b32 s22, s22, s24
            vop1(0x001, 0, sgpr(22)), // v_mov_b32 v0, s22
        ];
        struct ResetWave32(Option<u32>);
        impl Drop for ResetWave32 {
            fn drop(&mut self) {
                lower::TEST_HOST_WAVE.set(self.0);
            }
        }
        let _wave_reset = ResetWave32(lower::TEST_HOST_WAVE.replace(Some(32)));
        let (shader, ops) = super::super::shader::recording(|| {
            build_cs_with(&body, false, [64, 1, 1], true, false)
        });
        let barriers = ops.iter().filter(|o| *o == "barrier").count();
        assert!(
            barriers <= 3,
            "P4-4 must reduce 9 barriers (1 wave_base + 4 readfirstlane + 2 mask_dword + 2 scc_some) to <= 3, got {barriers}: {ops:?}"
        );

        // 2. Partial-wave (`threads = [48, 1, 1]`, `group % 64 != 0`) `wave_wide(any = false)`
        //    via `structure_wide` on `s_cbranch_execz`:
        //    must test `(lo_not | hi_not) == 0`, NEVER `(lo & hi) == u32::MAX`!
        let mut partial_words = vec![s_mov_b32(5, 0x80)];
        partial_words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            partial_words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        partial_words.extend_from_slice(&[
            s_mov_b32(22, 128),       // s_mov_b32 s22, 0
            vopc(0xC3, 0, 0),         // v_cmp_le_u32 vcc, s0, v0 (v0 >= s0)
            s_and_saveexec_vcc64(20), // s_and_saveexec_b64 s[20:21], vcc
            s_cbranch_execz(1),       // skip s_mov_b32 s22, 7 when exec == 0 across wave
            s_mov_b32(22, 128 + 7),   // s_mov_b32 s22, 7
            s_or_exec64(20),          // s_or_b64 exec, exec, s[20:21]
            vop1(0x001, 0, sgpr(22)), // v_mov_b32 v0, s22
        ]);
        partial_words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        partial_words.push(S_ENDPGM);
        let partial_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [48, 1, 1],
            }),
            code: partial_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let pp = ir::build(&partial_native.code, true, partial_native.vgprs).expect("ir::build");
        let wide: std::collections::HashSet<usize> = [0].into_iter().collect();
        let pst = structure::structure_wide(&pp, &wide).expect("structure_wide");
        assert_eq!(
            pst.wave_any.first().copied().flatten(),
            Some(false),
            "block 0 s_cbranch_execz must have wave_any == Some(false)"
        );
        let pres =
            resource::track(&pp, &partial_native.layout, HwStage::Cs, Some(&pst)).expect("res");
        let pio = io::raise(&pp, &partial_native).expect("io");
        let pl = lower::lower(&lower::Parts {
            native: &partial_native,
            p: &pp,
            st: &pst,
            io: &pio,
            res: &pres,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower partial-wave wave_wide(any=false)");
        let partial_shader = HostShader {
            stage: HwStage::Cs,
            dxil: pl.dxil,
            user_data: pl.user_data,
            static_samplers: Vec::new(),
            samplers: pl.samplers,
            root_cbvs: pl.root_cbvs,
            root_srvs: pl.root_srvs,
            root_uavs: pl.root_uavs,
            root_indexed_views: pres.root_indexed_views,
            half_views: pl.half_views,
            half_accesses: pl.half_accesses,
            lds_meetings: pl.lds_meetings,
            constant_reads: pl.constant_reads,
            slot_views: pl.slot_views,
            direct_constants: pl.direct_constants,
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = partial_shader.dxil.clone();
            v.validate(&mut copy)
                .expect("partial_shader DXIL validation failed");
        }

        // 3. Execute BOTH shaders bit-exact on hardware GPU and WARP.
        let cases = [
            [10u32, 0, 0, 0], // both halves active: first=10, count=54, some=1
            [40u32, 0, 0, 0], // upper half only: first=40, count=24, some=1
            [64u32, 0, 0, 0], // neither half active: first=0 (lane 0), count=0, some=0
        ];
        let expected = [
            10u32 | (54 << 8) | (1 << 16),
            40u32 | (24 << 8) | (1 << 16),
            0u32,
        ];
        let partial_cases = [
            [0u32, 0, 0, 0],  // all 48 lanes active -> branch not taken -> 7
            [40u32, 0, 0, 0], // lanes 40..47 active -> branch not taken -> 7
            [48u32, 0, 0, 0], // 0 of 48 lanes active (partial wave!) -> branch taken -> 0
        ];
        let partial_expected = [7u32, 7, 0];
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let host = match device(warp) {
                Ok(h) => h,
                Err(_) => continue,
            };
            // These shaders are compiled for wave32 hosts (`WaveSize(32)`); skip adapters
            // (such as WARP, whose wave size is 4..16) that cannot run WaveSize(32) PSOs.
            let mut opts1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            let supports_wave32 = unsafe {
                host.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS1,
                        std::ptr::from_mut(&mut opts1).cast(),
                        std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS1>() as u32,
                    )
                    .is_ok()
            } && opts1.WaveLaneCountMin <= 32
                && opts1.WaveLaneCountMax >= 32;
            if !supports_wave32 {
                continue;
            }
            let got = run(&host, &shader, &cases, None)
                .unwrap_or_else(|e| panic!("{label} P4-4 readfirstlane/ballot: {e}"));
            assert_eq!(
                got, expected,
                "{label}: P4-4 readfirstlane_pair + ballot_dedup mismatch"
            );
            let got_partial = run(&host, &partial_shader, &partial_cases, None)
                .unwrap_or_else(|e| panic!("{label} P4-4 partial-wave wave_wide: {e}"));
            assert_eq!(
                got_partial, partial_expected,
                "{label}: P4-4 partial-wave wave_wide(any=false) mismatch"
            );
        }
    }

    #[test]
    fn scoped_reachability_witness() {
        let plain: Vec<u32> = Vec::new();
        let skip32 = per_lane_skip();
        let skip64 = per_lane_skip64();
        // `v_mbcnt_lo_u32_b32 v1, -1, 0`: crosses 32-lane halves so wave64>32 on a
        // wave32 host enters split-wave lowering and calls `own_bits::find`.
        let cross_half = [0xD765_0001u32, 193 | (128 << 9)];
        let mut saw_own_positive = false;
        let mut saw_superset = false;
        for wave64 in [false, true] {
            let skip = if wave64 { &skip64 } else { &skip32 };
            let bodies: [(&str, &[u32]); 3] = [
                ("plain", &plain),
                ("per_lane_skip", skip),
                ("cross_half", &cross_half),
            ];
            for threads in [32u32, 64, 128] {
                for host_wave32 in [false, true] {
                    for (label, body) in bodies {
                        super::super::own_bits::FIND_HITS.set(0);
                        super::super::alike::FIND_HITS.set(0);
                        lower::rayquery::SYNTHETIC_HITS.set(0);
                        let was =
                            lower::TEST_HOST_WAVE.replace(Some(if host_wave32 { 32 } else { 64 }));
                        let _ = build_cs_with(body, false, [threads, 1, 1], wave64, true);
                        lower::TEST_HOST_WAVE.set(was);

                        let program = NativeProgram {
                            stage: HwStage::Cs,
                            wave64,
                            vgprs: 8,
                            layout: Vec::new(),
                            used: Vec::new(),
                            io: StageIo::Cs(ComputeIo {
                                rsrc2: 0,
                                threads: [threads, 1, 1],
                            }),
                            code: Vec::new(),
                        };
                        let gate13 = super::super::by_hash::tag13_gate(&program, host_wave32);
                        let own_hits = super::super::own_bits::FIND_HITS.get();
                        let alike_hits = super::super::alike::FIND_HITS.get();
                        let syn_hits = lower::rayquery::SYNTHETIC_HITS.get();
                        assert!(
                            own_hits == 0 || gate13,
                            "own_bits ran without tag 13 gate ({label}, wave64={wave64}, threads={threads}, host32={host_wave32})"
                        );
                        if own_hits > 0 {
                            saw_own_positive = true;
                        }
                        if gate13 && own_hits == 0 {
                            saw_superset = true;
                        }
                        assert_eq!(alike_hits, 0, "alike ran for unlisted shader");
                        assert_eq!(syn_hits, 0, "synthetic ran for unlisted shader");
                    }
                }
            }
        }
        assert!(
            saw_own_positive,
            "expected at least one wave64>32 on wave32-host case to run own_bits::find"
        );
        assert!(
            saw_superset,
            "expected tag 13's gate to admit a case own_bits::find never runs (it is a superset)"
        );
    }
}
