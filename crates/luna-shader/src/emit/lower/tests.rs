use super::*;

#[cfg(test)]
mod rcp_tests {
    use super::rcp_rounded_bits;

    /// The rounded reciprocal, through f64: rounding twice is exact here (53 bits are more
    /// than twice 24 and two).
    fn rounded(a: f32) -> u32 {
        ((1.0 / f64::from(a)) as f32).to_bits()
    }

    #[test]
    fn a_quotient_a_few_ulps_off_is_moved_to_the_rounded_reciprocal() {
        // The widths that went wrong (984: a 1968 wide render) and their neighbours, powers
        // of two and their neighbours (where the reciprocal's ULP changes), the ends of the
        // range, and a spread of others.
        let mut values = vec![984.0f32, 992.0, 1000.0, 1.0, 2.0, 0.5, 3.0, 0.1, -7.3];
        values.extend([1.0f32.next_up(), 2.0f32.next_down(), 2.0f32.next_up()]);
        values.extend([
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE * 1.5,
            2.0f32.powi(124) * 1.7,
        ]);
        let mut x = 0x1234_5678u32;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let e = 1 + x % 251;
            values.push(f32::from_bits(x & 0x807F_FFFF | e << 23));
        }
        for a in values {
            let want = rounded(a);
            // Every normal quotient within 2.5 ULP of `1 / a`, the ULP taken at `1 / a`
            // (below a power of two that is half the one above, so up to 5 bit steps).
            let exact = 1.0 / f64::from(a);
            let ulp = f64::from_bits(exact.abs().to_bits() >> 52 << 52) / f64::from(1 << 23);
            for off in -6i32..=6 {
                let r = want.wrapping_add_signed(off);
                let err = (f64::from(f32::from_bits(r)) - exact).abs();
                if r & 0x7F80_0000 != 0 && err <= 2.5 * ulp {
                    assert_eq!(rcp_rounded_bits(a.to_bits(), r), want, "1/{a:e}, {off} off");
                }
            }
        }
        assert_eq!(
            rcp_rounded_bits(984.0f32.to_bits(), 0x3A85_3409),
            0x3A85_3408
        );
        assert_eq!(rcp_rounded_bits(2.0f32.to_bits(), 0x3EFF_FFFB), 0x3F00_0000);
    }

    #[test]
    fn zero_denormals_infinities_and_nans_keep_the_quotient() {
        for a in [
            0.0f32,
            -0.0,
            1e-40,
            f32::INFINITY,
            f32::NAN,
            2.0f32.powi(125),
            f32::MAX,
        ] {
            let r = (1.0 / a).to_bits();
            assert_eq!(rcp_rounded_bits(a.to_bits(), r), r, "1/{a:e}");
        }
        // Just past the gate a quotient a step off stays off (its reciprocal is inexact).
        let a = 1.5 * 2.0f32.powi(125);
        let r = rounded(a) + 1;
        assert_eq!(rcp_rounded_bits(a.to_bits(), r), r, "1/{a:e}, one off");
    }
}

#[cfg(test)]
mod int_image_load_tests {
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn s_load_dwordx8(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }

    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
        ]
    }

    const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | 0x06 << 16 | (src1 as u32) << 8 | src0 as u32
    }

    const fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
        0xBF80_0000 | 0x04 << 16 | (rel_dwords as u16) as u32
    }

    const fn image_load_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
        [
            0x3C << 26 | (dmask as u32 & 0xF) << 8 | 1 << 3,
            ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn image_load_mip_2d(vdata: u8, vaddr: u8, srsrc: u8, dmask: u8) -> [u32; 2] {
        [
            0x3C << 26 | 1 << 18 | (dmask as u32 & 0xF) << 8 | 1 << 3,
            ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    fn emit_image_load_cs_with(load: [u32; 2], body: &[u32]) -> Vec<u8> {
        lower_image_load_cs_with(load, body).dxil
    }

    fn lower_image_load_cs_with(load: [u32; 2], body: &[u32]) -> super::Lowered {
        lower_image_cs_with(&[], load, body)
    }

    fn lower_image_cs_with(prelude: &[u32], load: [u32; 2], body: &[u32]) -> super::Lowered {
        // s0..s3: root constants -> v1..v4 (v1,v2 = 2D coords, v3 = mip/aux, v4 = aux2)
        // s4: UAV output table -> s[8:11]
        // s6: SRV image table  -> s[16:23]
        let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&s_load_dwordx8(16, 6));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, i as u16));
        }
        words.extend_from_slice(prelude);
        words.extend_from_slice(&load);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);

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
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 6,
                    slot: 2,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 6,
                    slot: 2,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        super::lower(&super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower")
    }

    /// The program's user data and DXIL, lowered with user-data rows adding the host's zero
    /// (`wanted`) or not.
    fn lower_with_user_zero(wanted: bool) -> (Vec<super::UserData>, Vec<u8>) {
        super::TEST_USER_ZERO.set(Some(wanted));
        let lowered =
            lower_image_load_cs_with(image_load_2d(5, 1, 16, 1), &[vop1(0x006, 0, 256 + 5)]);
        super::TEST_USER_ZERO.set(None);
        (lowered.user_data, lowered.dxil)
    }

    #[test]
    fn user_data_rows_add_the_host_zero() {
        // When wanted, every user-data read adds the host's zero dword to its row (`USER_ZERO`,
        // #433): the program reads several user-data dwords and asks for the zero once.
        let zero = RootType::Other(crate::emit::USER_ZERO);
        let (user_data, _) = lower_with_user_zero(true);
        assert_eq!(
            user_data.iter().filter(|u| u.root == zero).count(),
            1,
            "{user_data:?}"
        );
        assert!(user_data.iter().any(|u| u.root != zero), "{user_data:?}");
        // Otherwise the translation is the one without it: no zero dword, the same DXIL as
        // with the host's own choice for a compute program (never wanted).
        let (user_data, dxil) = lower_with_user_zero(false);
        assert!(user_data.iter().all(|u| u.root != zero), "{user_data:?}");
        assert_eq!(
            dxil,
            emit_image_load_cs_with(image_load_2d(5, 1, 16, 1), &[vop1(0x006, 0, 256 + 5)])
        );
    }

    /// A pixel program that reads its four root constants (user data 0 to 3, `s0..s3`) and
    /// writes them to its target, lowered on a host that is NVIDIA's (`nvidia`) or not: the
    /// stage and vendor go through [`super::user_zero_wanted`] as on a real host.
    fn lower_user_data_ps(nvidia: bool) -> super::Lowered {
        // v_mov_b32 v4..v7, s0..s3; exp mrt0 v4, v5, v6, v7 done vm
        let mut words: Vec<u32> = (0..4u8).map(|i| vop1(0x001, 4 + i, i as u16)).collect();
        words.extend_from_slice(&[0xF800_180F, 0x0706_0504, S_ENDPGM]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                cb_shader_mask: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let target = super::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        super::TEST_HOST_NVIDIA.set(Some(nvidia));
        let lowered = super::lower(&super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: vec![target],
            prims: Vec::new(),
            mesh_stride: 0,
        });
        super::TEST_HOST_NVIDIA.set(None);
        lowered.expect("lower")
    }

    /// The user-data reads of `l` (its loads but the zero's own), as (row, whether the row is
    /// `row + USER_ZERO`), checking that every added value is the same one (the zero, loaded
    /// once, at a constant row).
    fn user_reads(l: &super::Lowered) -> Vec<(i64, bool)> {
        let added: std::collections::BTreeSet<_> =
            l.user_rows.iter().filter_map(|&(_, z)| z).collect();
        assert!(
            added.len() <= 1,
            "one zero, added to each row: {:?}",
            l.user_rows
        );
        let zero_loads = l.user_rows.iter().filter(|&&(_, z)| z.is_none()).count();
        let mut reads: Vec<_> = l
            .user_rows
            .iter()
            .map(|&(row, z)| (row, z.is_some()))
            .collect();
        if !added.is_empty() {
            assert!(zero_loads >= 1, "{:?}", l.user_rows);
            // The zero's own load is the one at a constant row (and only that one).
            assert_eq!(
                zero_loads, 1,
                "a read left at its constant row: {:?}",
                l.user_rows
            );
            reads.retain(|&(_, adds)| adds);
        }
        reads
    }

    #[test]
    fn each_user_data_row_adds_the_host_zero() {
        // The rows themselves, not only the zero dword being asked for: with the zero wanted,
        // every user-data read of the lowered IR loads at `row + USER_ZERO`, and none does
        // without it. Without the `add` the reads would stay at the constant rows the driver
        // can see (#433). (The IR is checked before its clean-up, which folds `0 + zero` and
        // merges equal loads, so the emitted DXIL no longer shows one `add` per read.)
        let load = |wanted| {
            super::TEST_USER_ZERO.set(Some(wanted));
            let lowered =
                lower_image_load_cs_with(image_load_2d(5, 1, 16, 1), &[vop1(0x006, 0, 256 + 5)]);
            super::TEST_USER_ZERO.set(None);
            lowered
        };
        let (on, off) = (load(true), load(false));
        let (on, off) = (user_reads(&on), user_reads(&off));
        let rows = |r: &[(i64, bool)]| r.iter().map(|&(row, _)| row).collect::<Vec<_>>();
        assert!(
            rows(&on)
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                >= 2,
            "reads on more than one row: {on:?}"
        );
        assert!(on.iter().all(|&(_, adds)| adds), "{on:?}");
        assert_eq!(rows(&on), rows(&off));
        assert!(off.iter().all(|&(_, adds)| !adds), "{off:?}");
    }

    #[test]
    fn an_nvidia_pixel_program_adds_the_host_zero_to_each_row() {
        // A graphics stage through the real predicate: on an NVIDIA host the pixel program
        // asks for the zero once and loads each of its four root constants at `row + zero`;
        // on another host it is translated as before, with no zero and no `add`.
        let zero = RootType::Other(crate::emit::USER_ZERO);
        let (nv, other) = (lower_user_data_ps(true), lower_user_data_ps(false));
        assert_eq!(
            nv.user_data.iter().filter(|u| u.root == zero).count(),
            1,
            "{:?}",
            nv.user_data
        );
        assert_eq!(user_reads(&nv), [(0, true); 4], "{:?}", nv.user_rows);
        assert!(
            other.user_data.iter().all(|u| u.root != zero),
            "{:?}",
            other.user_data
        );
        assert_eq!(user_reads(&other), [(0, false); 4], "{:?}", other.user_rows);
        // The vendor alone does not turn it on for compute: the same NVIDIA predicate leaves
        // a compute program as it was.
        super::TEST_HOST_NVIDIA.set(Some(true));
        let cs = lower_image_load_cs_with(image_load_2d(5, 1, 16, 1), &[vop1(0x006, 0, 256 + 5)]);
        super::TEST_HOST_NVIDIA.set(None);
        assert!(
            cs.user_data.iter().all(|u| u.root != zero),
            "{:?}",
            cs.user_data
        );
        assert!(
            cs.user_rows.iter().all(|&(_, z)| z.is_none()),
            "{:?}",
            cs.user_rows
        );
    }

    #[test]
    fn user_zero_is_for_nvidia_graphics_stages_only() {
        for (nvidia, stage, wanted) in [
            (true, HwStage::Ps, true),
            (true, HwStage::Ms, true),
            (true, HwStage::Vs, true),
            (true, HwStage::Cs, false),
            (false, HwStage::Ps, false),
            (false, HwStage::Ms, false),
            (false, HwStage::Cs, false),
        ] {
            assert_eq!(
                super::user_zero_for(nvidia, stage),
                wanted,
                "nvidia {nvidia}, {stage:?}"
            );
        }
    }

    fn emit_image_load_cs(body: &[u32]) -> Vec<u8> {
        emit_image_load_cs_with(image_load_2d(5, 1, 16, 1), body)
    }

    /// An `image_sample_lz` (2D) through an immediate sampler is lowered with one division per
    /// spatial coordinate (the move toward the texel after an edge) only in a program
    /// `by_hash::ROUNDED_POINT_SAMPLES` names and only when the sampler rounds its point samples,
    /// so on any host, without a GPU. (Upstream #4426.)
    #[test]
    fn only_rounding_point_samplers_move_both_coordinates() {
        use crate::emit::by_hash::{Lowering, enter_lowering};

        let divisions = |listed: bool, word0, word2| {
            let lowering = Lowering {
                rounded_points: listed,
                ..Lowering::default()
            };
            let _lowering = enter_lowering(lowering);
            let mut prelude = Vec::new();
            for (reg, word) in [(24, word0), (25, 0), (26, word2), (27, 0)] {
                prelude.extend([s_mov_b32(reg, 0xFF), word]);
            }
            // image_sample_lz v5, v[1:2], s[16:23], s[24:27] dmask:0x1
            let sample = [
                0x3C << 26 | 0x27 << 18 | 1 << 8 | 1 << 3,
                6 << 21 | 4 << 16 | 5 << 8 | 1,
            ];
            let lowered = lower_image_cs_with(&prelude, sample, &[vop1(0x001, 0, 256 + 5)]);
            let mut count = 0;
            dxil_records(&lowered.dxil, |block, code, operands| {
                // LLVM function block, BINOP record, fdiv of a spatial coordinate.
                if block == Some(12) && code == 2 && operands.get(2) == Some(&4) {
                    count += 1;
                }
            });
            count
        };
        let clamp = 2 | 2 << 3 | 2 << 6;
        assert_eq!(divisions(true, clamp, 0), 2);
        assert_eq!(divisions(false, clamp, 0), 0, "program not listed");
        assert_eq!(divisions(true, clamp | 1 << 27, 0), 0, "truncating sampler");
        assert_eq!(divisions(true, clamp, 1 << 20), 0, "linear magnification");
        assert_eq!(divisions(true, clamp, 1 << 22), 0, "linear minification");
        assert_eq!(divisions(true, clamp, 2 << 26), 0, "linear mip filter");
    }

    /// Calls `record` with the enclosing block's id, the code and the operands of
    /// every record of a DXIL bitcode stream produced by `emit::bitcode::Module`
    /// (unabbreviated LLVM 3.7 records).
    fn dxil_records(dxil: &[u8], mut record: impl FnMut(Option<u64>, u64, &[u64])) {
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

    /// Binary operations in the emitted function (FUNCTION_BLOCK `INST_BINOP` records): the
    /// reciprocal correction ([`super::Lower::rcp_rounded`]) adds about twenty (its compares,
    /// casts and selects are other records).
    fn binops(dxil: &[u8]) -> usize {
        let mut n = 0;
        dxil_records(dxil, |blk, code, _| {
            n += usize::from(blk == Some(12) && code == 2)
        });
        n
    }

    #[test]
    fn a_reciprocal_is_corrected_only_where_a_rounding_reads_it_soon() {
        const V: u16 = 256;
        let rcp = |op| vop1(op, 6, V + 1); // v6 = rcp(v1)
        let mul = vop2(0x08, 6, 2, V + 6); // v6 = v6 * v2
        let ceil = vop1(0x22, 0, V + 6); // v0 = ceil(v6)
        let mov = vop1(0x01, 0, V + 6); // v0 = v6
        let ceiled = binops(&emit_image_load_cs(&[rcp(0x2A), mul, ceil]));
        let plain = binops(&emit_image_load_cs(&[rcp(0x2A), mul, mov]));
        let far = binops(&emit_image_load_cs(&[rcp(0x2A), mul, mul, ceil]));
        let iflag = binops(&emit_image_load_cs(&[rcp(0x2B), mul, ceil]));
        // v6 = v6 * v2 + 0.5 (the literal follows the instruction)
        let mk = vop2(0x21, 6, 2, V + 6);
        let madak = binops(&emit_image_load_cs(&[rcp(0x2A), mk, 0x3F00_0000, ceil]));
        let madak_plain = binops(&emit_image_load_cs(&[rcp(0x2A), mk, 0x3F00_0000, mov]));
        // vcc = v1 > v2; v6 = vcc ? v7 : v6 around the multiply: the shape at the bug site
        let cmp = 0x7C00_0000 | 0x04 << 17 | 2 << 9 | (V + 1) as u32;
        let sel = vop2(0x01, 6, 7, V + 6);
        let selected = binops(&emit_image_load_cs(&[cmp, rcp(0x2A), sel, mul, sel, ceil]));
        let sel_plain = binops(&emit_image_load_cs(&[cmp, rcp(0x2A), sel, mul, sel, mov]));
        // The correction's own binary operations: the estimate and the check.
        const CORRECTION: usize = 21;
        assert_eq!(
            ceiled - plain,
            CORRECTION,
            "ceil(x * rcp(y)): {ceiled} vs {plain} binops"
        );
        assert_eq!(
            selected - sel_plain,
            CORRECTION,
            "rcp, select, mul, select, ceil"
        );
        assert!(
            far <= plain + 2,
            "two multiplies before the ceil: {far} vs {plain}"
        );
        assert!(iflag <= plain + 2, "v_rcp_iflag_f32: {iflag} vs {plain}");
        let k = madak - madak_plain;
        assert_eq!(
            k, CORRECTION,
            "ceil(x * rcp(y) + k): {madak} vs {madak_plain}"
        );
    }

    /// Extract symbol and named-struct strings from a DXIL bitcode stream
    /// ([`dxil_records`]).
    fn dxil_names(dxil: &[u8]) -> Vec<String> {
        let mut names = Vec::new();
        dxil_records(dxil, |blk, code, ops| {
            if blk == Some(14) && code == 1 && ops.len() > 1 {
                // VALUE_SYMTAB_BLOCK: [val_id, chars...]
                let s: String = ops[1..].iter().map(|&c| c as u8 as char).collect();
                names.push(s);
            } else if blk == Some(17) && code == 19 && !ops.is_empty() {
                // TYPE_BLOCK STRUCT_NAME: [chars...]
                let s: String = ops.iter().map(|&c| c as u8 as char).collect();
                names.push(s);
            }
        });
        names
    }

    /// The `and` instructions of the emitted function.
    fn dxil_ands(dxil: &[u8]) -> usize {
        let mut ands = 0;
        dxil_records(dxil, |blk, code, ops| {
            // FUNCTION_BLOCK INST_BINOP: [lhs, rhs, opcode(, flags)], opcode 10 = and
            if blk == Some(12) && code == 2 && ops.get(2) == Some(&10) {
                ands += 1;
            }
        });
        ands
    }

    /// A pixel program that writes its lane's own number to its target, as a
    /// console wave of 32 or of 64 lanes: the count of all lanes below this one
    /// in the wave's low half (`lo`), in its high half (`hi`), or in both, which
    /// is how the number of a lane of a 64-lane wave is taken.
    fn emit_lane_number_ps(wave64: bool, lo: bool, hi: bool) -> Vec<u8> {
        // (v_mbcnt_lo_u32_b32 v4, -1, 0;) (v_mbcnt_hi_u32_b32 v4, -1, 0 or v4;)
        // v_cvt_f32_u32 v4, v4; exp mrt0 v4, v4, v4, v4 done vm
        let mut words = Vec::new();
        if lo {
            words.extend_from_slice(&vop3(0x365, 4, 193, 128, 128));
        }
        if hi {
            words.extend_from_slice(&vop3(0x366, 4, 193, if lo { 256 + 4 } else { 128 }, 128));
        }
        words.extend_from_slice(&[vop1(0x006, 4, 256 + 4), 0xF800_180F, 0x0404_0404, S_ENDPGM]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                cb_shader_mask: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let target = super::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let lowered = super::lower(&super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: vec![target],
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lowered.dxil
    }

    #[test]
    fn wave32_pixel_lane_number_stays_in_the_console_wave() {
        // A pixel program cannot declare its wave size, and the host may run a
        // wave32 one in waves of 64 lanes (RADV does). Its lane's own number,
        // `v_mbcnt_lo_u32_b32 vN, -1, x`, is 0 to 31 on the console, so the host
        // lane is masked to the console's wave: one `and` more than the same
        // program as wave64, whose lanes count to 63. Without it lanes 32 to 63
        // all get 32, and glass that dithers by lane number shows bands.
        let ands = |wave64, lo, hi| dxil_ands(&emit_lane_number_ps(wave64, lo, hi));
        let (wave32, wave64) = (ands(false, true, false), ands(true, true, false));
        assert_eq!(
            wave32,
            wave64 + 1,
            "`and`s, low half: wave32 {wave32}, wave64 {wave64}"
        );
        // `v_mbcnt_hi_u32_b32 vN, -1, x` counts the lanes below from lane 32 on.
        // It takes the same masked lane (`lane & 31`, upper bound 31 < 32), so the
        // DXIL integer folder proves the high half is always 0 and eliminates the
        // whole `waveGetLaneIndex` + mask + compare chain (whereas wave64 keeps it).
        let hi_wave32 = emit_lane_number_ps(false, false, true);
        let hi_wave64 = emit_lane_number_ps(true, false, true);
        assert!(
            !dxil_names(&hi_wave32)
                .iter()
                .any(|n| n == "dx.op.waveGetLaneIndex"),
            "wave32 high half should fold away waveGetLaneIndex completely"
        );
        assert!(
            dxil_names(&hi_wave64)
                .iter()
                .any(|n| n == "dx.op.waveGetLaneIndex"),
            "wave64 high half must still read waveGetLaneIndex"
        );
        // The pair, low half then high half added to it, is how a 64-lane wave's
        // lane number is taken. Both instructions use the one masked lane: one
        // `and` more for the two of them.
        let (wave32, wave64) = (ands(false, true, true), ands(true, true, true));
        assert_eq!(
            wave32,
            wave64 + 1,
            "`and`s, the pair: wave32 {wave32}, wave64 {wave64}"
        );
    }

    #[test]
    fn int_image_load_emits_texture_load_i32() {
        // v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[vop1(0x006, 0, 256 + 5)]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            names.iter().any(|n| n == "dx.types.ResRet.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    #[test]
    fn int_image_load_signed_cvt_emits_texture_load_i32() {
        // v_cvt_f32_i32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[vop1(0x005, 0, 256 + 5)]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    const fn vop3_omod(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, omod: u8) -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
            (omod as u32 & 3) << 27
                | (src2 as u32 & 0x1FF) << 18
                | (src1 as u32 & 0x1FF) << 9
                | (src0 as u32 & 0x1FF),
        ]
    }

    fn with_native_f16<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
        let prev = super::TEST_HOST_NATIVE_F16.replace(Some(enabled));
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        super::TEST_HOST_NATIVE_F16.set(prev);
        match out {
            Ok(v) => v,
            Err(e) => std::panic::resume_unwind(e),
        }
    }

    /// Inspects FP16/FP32 multiply and cast records plus float/half constants in emitted DXIL.
    fn inspect_f16_ops(dxil: &[u8]) -> (usize, usize, usize, Vec<u32>, Vec<u16>) {
        let mut float_ty: Option<u64> = None;
        let mut half_ty: Option<u64> = None;
        let mut ty_idx = 0u64;
        let mut cur_const_ty = None;
        let mut f32_consts = Vec::new();
        let mut f16_consts = Vec::new();
        let (mut muls, mut fpexts, mut fptruncs) = (0usize, 0usize, 0usize);
        dxil_records(dxil, |block, code, ops| match (block, code) {
            (Some(17), 1) => {} // TYPE_CODE_NUMENTRY
            (Some(17), 3) => {
                float_ty = Some(ty_idx);
                ty_idx += 1;
            }
            (Some(17), 10) => {
                half_ty = Some(ty_idx);
                ty_idx += 1;
            }
            (Some(17), c) if c != 19 => {
                // Skip TYPE_CODE_STRUCT_NAME (19); every other record defines one type entry.
                ty_idx += 1;
            }
            (Some(11), 1) if !ops.is_empty() => cur_const_ty = Some(ops[0]),
            (Some(11), 6) if !ops.is_empty() => {
                if cur_const_ty == float_ty {
                    f32_consts.push(ops[0] as u32);
                } else if cur_const_ty == half_ty {
                    f16_consts.push(ops[0] as u16);
                }
            }
            (Some(12), 2) if ops.get(2) == Some(&2) => muls += 1, // Bin::Mul
            (Some(12), 3) if ops.get(2) == Some(&8) => fpexts += 1, // Cast::FpExt
            (Some(12), 3) if ops.get(2) == Some(&7) => fptruncs += 1, // Cast::FpTrunc
            _ => {}
        });
        (muls, fpexts, fptruncs, f32_consts, f16_consts)
    }

    /// Reference IEEE-754 half-precision helpers for boundary value checks.
    fn f16_to_f32_ref(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let frac = u32::from(bits & 0x3FF);
        let f = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let v = (frac as f32) * 2.0f32.powi(-24);
                return if sign != 0 { -v } else { v };
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (frac << 13)
        } else {
            sign | ((exp + 112) << 23) | (frac << 13)
        };
        f32::from_bits(f)
    }

    fn f32_to_f16_rne_ref(v: f32) -> u16 {
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let abs = x & 0x7FFF_FFFF;
        if abs > 0x7F80_0000 {
            return sign | 0x7E00 | ((abs >> 13) as u16 & 0x3FF);
        }
        if abs >= 0x4780_0000 {
            return sign | 0x7C00;
        }
        if abs < 0x3880_0000 {
            let e = (abs >> 23) as i32;
            if e == 0 {
                return sign;
            }
            let mant = (abs & 0x7F_FFFF) | 0x80_0000;
            let shift = (126 - e).min(31) as u32;
            let q = mant >> shift;
            let half_bit = (mant >> (shift - 1)) & 1;
            let sticky = u32::from((mant & ((1u32 << (shift - 1)) - 1)) != 0);
            let up = half_bit & (sticky | (q & 1));
            return sign | (q + up) as u16;
        }
        let exp = abs - 0x3800_0000;
        let round = exp + 0x0FFF + ((exp >> 13) & 1);
        sign | (round >> 13) as u16
    }

    #[test]
    fn native_f16_omod_overflow_boundary_preserves_f32_order() {
        // Concrete overflow boundary: 350.0h (0x5D78) * 200.0h (0x5A40) with omod = 0.5 (div:2).
        // Operation -> omod -> half-round yields 70,000 * 0.5 = 35,000.0 (finite 0x7846), whereas
        // rounding to half before omod overflows 70,000 to +inf (0x7C00) and stays +inf.
        let (a_h, b_h) = (0x5D78u16, 0x5A40u16);
        assert_eq!(f16_to_f32_ref(a_h), 350.0);
        assert_eq!(f16_to_f32_ref(b_h), 200.0);
        let f32_then_omod = f32_to_f16_rne_ref(f16_to_f32_ref(a_h) * f16_to_f32_ref(b_h) * 0.5);
        let half_then_omod = f32_to_f16_rne_ref(
            f16_to_f32_ref(f32_to_f16_rne_ref(
                f16_to_f32_ref(a_h) * f16_to_f32_ref(b_h),
            )) * 0.5,
        );
        assert_eq!(f32_then_omod, 0x7846);
        assert_eq!(half_then_omod, 0x7C00);

        // v_mul_f16_e64 v0, v1, v2 div:2 (VOP3 opcode 0x135, omod = 3 -> * 0.5).
        let body = vop3_omod(0x135, 0, 256 + 1, 256 + 2, 0, 3);
        let dxil = with_native_f16(true, || emit_image_load_cs(&body));
        let (muls, fpexts, fptruncs, f32_consts, f16_consts) = inspect_f16_ops(&dxil);
        assert_eq!(
            fpexts, 2,
            "expected 2 fpext half->float before f32 mul+omod"
        );
        assert_eq!(muls, 2, "expected f32 product mul + f32 omod mul");
        assert_eq!(
            fptruncs, 1,
            "expected single final fptrunc float->half after omod"
        );
        assert!(
            f32_consts.contains(&0.5f32.to_bits()),
            "expected f32 0.5 omod constant: {f32_consts:?}"
        );
        assert!(
            !f16_consts.contains(&0x3800),
            "must not apply omod in half: {f16_consts:?}"
        );
    }

    #[test]
    fn native_f16_omod_subnormal_boundary_preserves_f32_order() {
        // Concrete subnormal boundary: 2^-8 (0x1C00) * ((1 + 2^-10) * 2^-8) (0x1C01) with omod = 4.0 (mul:4).
        // Exact product (1 + 2^-10) * 2^-16 is a half subnormal; scaling by 4.0 in f32 before narrowing
        // yields normal half (1 + 2^-10) * 2^-14 (0x0401), whereas rounding to half first truncates the
        // 2^-26 bit and yields 0x0400.
        let (a_h, b_h) = (0x1C00u16, 0x1C01u16);
        let f32_then_omod = f32_to_f16_rne_ref(f16_to_f32_ref(a_h) * f16_to_f32_ref(b_h) * 4.0);
        let half_then_omod = f32_to_f16_rne_ref(
            f16_to_f32_ref(f32_to_f16_rne_ref(
                f16_to_f32_ref(a_h) * f16_to_f32_ref(b_h),
            )) * 4.0,
        );
        assert_eq!(f32_then_omod, 0x0401);
        assert_eq!(half_then_omod, 0x0400);

        // v_mul_f16_e64 v0, v1, v2 mul:4 (VOP3 opcode 0x135, omod = 2 -> * 4.0).
        let body = vop3_omod(0x135, 0, 256 + 1, 256 + 2, 0, 2);
        let dxil = with_native_f16(true, || emit_image_load_cs(&body));
        let (muls, fpexts, fptruncs, f32_consts, f16_consts) = inspect_f16_ops(&dxil);
        assert_eq!(
            fpexts, 2,
            "expected 2 fpext half->float before f32 mul+omod"
        );
        assert_eq!(muls, 2, "expected f32 product mul + f32 omod mul");
        assert_eq!(
            fptruncs, 1,
            "expected single final fptrunc float->half after omod"
        );
        assert!(
            f32_consts.contains(&4.0f32.to_bits()),
            "expected f32 4.0 omod constant: {f32_consts:?}"
        );
        assert!(
            !f16_consts.contains(&0x4400),
            "must not apply omod in half: {f16_consts:?}"
        );
    }

    #[test]
    fn native_f16_zero_omod_uses_native_half_mul() {
        // Positive control: v_mul_f16_e64 v0, v1, v2 with omod = 0 lowers directly in native half.
        let body = vop3_omod(0x135, 0, 256 + 1, 256 + 2, 0, 0);
        let dxil = with_native_f16(true, || emit_image_load_cs(&body));
        let (muls, fpexts, fptruncs, _, _) = inspect_f16_ops(&dxil);
        assert_eq!(
            fpexts, 0,
            "omod = 0 should stay in native half without fpext"
        );
        assert_eq!(
            fptruncs, 0,
            "omod = 0 should stay in native half without fptrunc"
        );
        assert_eq!(muls, 1, "omod = 0 should emit one native half mul");
    }

    #[test]
    fn native_f16_cvt_preserves_nan_payload_via_select() {
        // v_cvt_f16_f32 v0, v1 (VOP1 opcode 0x00a): hardware fptrunc plus integer NaN
        // payload preservation select (sign | 0x7E00 | ((abs >> 13) & 0x3FF)).
        let dxil = with_native_f16(true, || emit_image_load_cs(&[vop1(0x00a, 0, 256 + 1)]));
        let (_, _, fptruncs, _, _) = inspect_f16_ops(&dxil);
        assert_eq!(fptruncs, 1, "expected native fptrunc float->half");
        let (mut iugt_cmps, mut selects) = (0usize, 0usize);
        let mut i32_consts = Vec::new();
        let mut i32_ty: Option<u64> = None;
        let mut ty_idx = 0u64;
        let mut cur_const_ty = None;
        dxil_records(&dxil, |block, code, ops| match (block, code) {
            (Some(17), 1) => {}
            (Some(17), 7) if ops.first() == Some(&32) => {
                i32_ty = Some(ty_idx);
                ty_idx += 1;
            }
            (Some(17), c) if c != 19 => ty_idx += 1,
            (Some(11), 1) if !ops.is_empty() => cur_const_ty = Some(ops[0]),
            (Some(11), 4) if cur_const_ty == i32_ty && !ops.is_empty() => {
                // Decode LLVM signed VBR encoding: even = positive, odd = negative.
                let raw = ops[0];
                let val = if raw & 1 == 0 {
                    (raw >> 1) as i64
                } else {
                    -((raw >> 1) as i64)
                };
                i32_consts.push(val as u32);
            }
            (Some(12), 28) if ops.get(2) == Some(&34) => iugt_cmps += 1, // pred::IUGT = 34
            (Some(12), 29) => selects += 1,                              // Op::Select
            _ => {}
        });
        assert!(
            iugt_cmps >= 1,
            "expected integer IUGT NaN check against 0x7F80_0000"
        );
        assert!(selects >= 1, "expected NaN-preserving select");
        assert!(
            i32_consts.contains(&0x7F80_0000),
            "missing infinity threshold: {i32_consts:#x?}"
        );
        assert!(
            i32_consts.contains(&0x7E00),
            "missing quiet NaN mask: {i32_consts:#x?}"
        );
        assert!(
            i32_consts.contains(&0x3FF),
            "missing 10-bit payload mask: {i32_consts:#x?}"
        );
    }

    #[test]
    fn int_image_load_mip_emits_texture_load_i32() {
        // image_load_mip v5, v[1:3], s[16:23] dmask:0x1; v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs_with(
            image_load_mip_2d(5, 1, 16, 1),
            &[vop1(0x006, 0, 256 + 5)],
        ));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    #[test]
    fn int_image_load_sparse_dmask_emits_texture_load_i32() {
        // image_load v[5:6], v[1:2], s[16:23] dmask:0xA (G, A); v_add_nc_u32 v0, v5, v6
        let names = dxil_names(&emit_image_load_cs_with(
            image_load_2d(5, 1, 16, 0xA),
            &[vop2(0x25, 0, 6, 256 + 5)],
        ));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    #[test]
    fn int_image_load_through_bitwise_mask_emits_texture_load_i32() {
        // v_and_b32 v6, 0xff, v5 (literal); v_cvt_f32_u32 v0, v6
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0xff,
            vop1(0x006, 0, 256 + 6),
        ]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    #[test]
    fn int_image_load_through_permlanex16_wave_or_emits_texture_load_i32() {
        // Matches deferred PBR 3D light-grid bitmask reduction:
        // v_or_b32 v6, v5, v3; v_permlanex16_b32 v7, v6, 0, 0;
        // v_or_b32 v6, v7, v6; v_readlane_b32 s2, v6, 0;
        // s_cmp_eq_u32 s2, 0; v_cvt_f32_u32 v0, s2
        let mut body = vec![vop2(0x1c, 6, 3, 256 + 5)];
        body.extend_from_slice(&vop3(0x378, 7, 256 + 6, 128, 128));
        body.push(vop2(0x1c, 6, 6, 256 + 7));
        body.extend_from_slice(&vop3(0x360, 2, 256 + 6, 128, 0));
        body.push(s_cmp_eq_u32(2, 128));
        body.push(vop1(0x006, 0, 2));
        let names = dxil_names(&emit_image_load_cs(&body));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    #[test]
    fn int_image_load_through_branch_phi_emits_texture_load_i32() {
        // s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +1; v_mov_b32 v5, v3;
        // (phi on v5) -> v_cvt_f32_u32 v0, v5
        let names = dxil_names(&emit_image_load_cs(&[
            s_cmp_eq_u32(0, 128),
            s_cbranch_scc0(1),
            vop1(0x001, 5, 256 + 3),
            vop1(0x006, 0, 256 + 5),
        ]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
    }

    #[test]
    fn float_image_load_stays_texture_load_f32() {
        // v_add_f32 v0, v5, v3
        let names = dxil_names(&emit_image_load_cs(&[vop2(0x03, 0, 3, 256 + 5)]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
    }

    #[test]
    fn float_abs_bit_hack_stays_texture_load_f32() {
        // v_and_b32 v6, 0x7fffffff, v5; v_add_f32 v0, v6, v3
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x1b, 6, 5, 255),
            0x7fff_ffff,
            vop2(0x03, 0, 3, 256 + 6),
        ]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
    }

    #[test]
    fn float_bfi_and_or_sign_ops_stay_texture_load_f32() {
        // copysign idiom: v_bfi_b32 v6, 0x7fffffff, v5, v3; v_add_f32 v0, v6, v4
        let mut bfi_body = Vec::new();
        bfi_body.extend_from_slice(&vop3(0x14a, 6, 255, 256 + 5, 256 + 3));
        bfi_body.push(0x7fff_ffff);
        bfi_body.push(vop2(0x03, 0, 4, 256 + 6));
        let names = dxil_names(&emit_image_load_cs(&bfi_body));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );

        // sign-bit injection: v_and_or_b32 v6, v5, 0x7fffffff, v3; v_add_f32 v0, v6, v4
        let mut and_or_body = Vec::new();
        and_or_body.extend_from_slice(&vop3(0x371, 6, 256 + 5, 255, 256 + 3));
        and_or_body.push(0x7fff_ffff);
        and_or_body.push(vop2(0x03, 0, 4, 256 + 6));
        let names = dxil_names(&emit_image_load_cs(&and_or_body));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
    }

    #[test]
    fn mixed_shift_and_float_stays_texture_load_f32() {
        // v_lshrrev_b32 v6, 16, v5; v_add_f32 v0, v5, v6
        let names = dxil_names(&emit_image_load_cs(&[
            vop2(0x16, 6, 5, 128 + 16),
            vop2(0x03, 0, 6, 256 + 5),
        ]));
        assert!(
            names.iter().any(|n| n == "dx.op.textureLoad.f32"),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "dx.op.textureLoad.i32"),
            "{names:?}"
        );
    }

    #[test]
    fn lane_uniform_rejects_v_fmac_with_per_lane_accumulator() {
        // v_fmac_f32 v0, s0, v1 (VOP2 opcode 0x2b): v0 is an implicit VGPR read
        // (initial per-lane thread ID). Even if src0/src1 were uniform, v0 is
        // per-lane so the output of v_fmac_f32 must NOT be marked wave-uniform.
        // Here: v_mov_b32 v1, 1.0 (uniform); v_fmac_f32 v0, 1.0, v1; s_endpgm
        // VOP1 v_mov_b32 v1, 1.0 (inline const 0xf2 = 242):
        let mov_uniform = vop1(0x001, 1, 242);
        // VOP2 v_fmac_f32 v0, 1.0 (242), v1:
        let fmac = vop2(0x2b, 0, 1, 242);
        let bytes: Vec<u8> = [mov_uniform, fmac, S_ENDPGM]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let program = crate::ir::build(&bytes, true, 8).expect("ir");
        let st = crate::structure::structure(&program).expect("structure");
        let all = vec![true; program.blocks.len()];
        let uniform = super::lane_uniform(&program, &st, &all);
        let mov_val = program.blocks[0].insts[0].writes[0].1;
        let fmac_val = program.blocks[0].insts[1].writes[0].1;
        assert!(
            uniform.contains(&mov_val),
            "v_mov_b32 of constant should be uniform"
        );
        assert!(
            !uniform.contains(&fmac_val),
            "v_fmac_f32 reading per-lane accumulator v0 must not be marked uniform"
        );
    }

    /// A pixel program that interpolates a 16-bit input (attribute 0's x, at the
    /// perspective center: i and j in v0 and v1) into a half of v3, whose old value is
    /// v1, and writes v3 to its target. `opsel`, `clamp` and `omod` are the
    /// `v_interp_p2_f16`'s VOP3 fields.
    fn emit_interp_f16_ps(opsel: u8, clamp: bool, omod: u8) -> Vec<u8> {
        // v_mov_b32 v3, v1
        // v_interp_p1ll_f16 v2, v0, attr0.x
        // v_interp_p2_f16 v3, v1, attr0.x, v2 (op_sel, clamp, omod)
        // exp mrt0 v3, v3, v3, v3 done vm
        let mut words = vec![vop1(0x001, 3, 256 + 1)];
        words.extend_from_slice(&vop3(0x342, 2, 0, 256, 0));
        let mut p2 = vop3(0x35a, 3, 0, 256 + 1, 256 + 2);
        p2[0] |= u32::from(clamp) << 15 | u32::from(opsel & 0xF) << 11;
        p2[1] |= u32::from(omod & 3) << 27;
        words.extend_from_slice(&p2);
        words.extend_from_slice(&[0xF800_180F, 0x0303_0303, S_ENDPGM]);
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 1,
                    attr: 0,
                    flat: false,
                    fp16: true,
                    pack2: false,
                    row2: 0,
                }],
                // PERSP_CENTER_ENA: i and j in v0 and v1.
                input_addr: 1 << 1,
                db_shader_control: 0,
                cb_shader_mask: 0,
                patches: Vec::new(),
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let element = |name: &str, kind, interp, usage| super::SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp,
            row: Some(0),
            col: 0,
            cols: 4,
            usage,
            half: false,
        };
        let lowered = super::lower(&super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: vec![element("TEXCOORD", 0, 2, 1)],
            outputs: vec![element("SV_Target", 16, 0, 15)],
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        lowered.dxil
    }

    /// The integer constants of the emitted module (CONSTANTS_BLOCK `CST_CODE_INTEGER`
    /// records, signed VBR), as their low 32 bits.
    fn dxil_int_constants(dxil: &[u8]) -> Vec<u32> {
        let mut ks = Vec::new();
        dxil_records(dxil, |blk, code, ops| {
            if blk == Some(11) && code == 4 && !ops.is_empty() {
                let v = ops[0] >> 1;
                ks.push(if ops[0] & 1 != 0 { v.wrapping_neg() } else { v } as u32);
            }
        });
        ks
    }

    /// The binary operations of the emitted function with LLVM opcode `op` (7 `shl`).
    fn dxil_binops(dxil: &[u8], op: u64) -> usize {
        let mut n = 0;
        dxil_records(dxil, |blk, code, ops| {
            n += usize::from(blk == Some(12) && code == 2 && ops.get(2) == Some(&op))
        });
        n
    }

    /// The calls of the emitted function (FUNCTION_BLOCK `INST_CALL` records).
    fn dxil_calls(dxil: &[u8]) -> usize {
        let mut n = 0;
        dxil_records(dxil, |blk, code, _| {
            n += usize::from(blk == Some(12) && code == 34)
        });
        n
    }

    #[test]
    fn interp_p2_f16_op_sel_writes_the_high_half_and_keeps_the_low() {
        // op_sel[3] of `v_interp_p2_f16` puts the f16 result in the destination's high
        // half and keeps its low half, as every other 16-bit VOP3 result does
        // (`write_half`). It used to be ignored: the result always went to the low half
        // and the high half was kept, so both forms translated alike.
        let (low, high) = (
            emit_interp_f16_ps(0, false, 0),
            emit_interp_f16_ps(8, false, 0),
        );
        assert_ne!(low, high, "op_sel[3] changes nothing");
        let (kl, kh) = (dxil_int_constants(&low), dxil_int_constants(&high));
        // The low half written: the old value's high half kept (`& 0xFFFF0000`).
        assert!(kl.contains(&0xFFFF_0000), "low: {kl:x?}");
        // The high half written: the old value's low half kept (`& 0xFFFF`), the result
        // moved up 16 bits, and no mask that keeps the old high half.
        assert!(!kh.contains(&0xFFFF_0000), "high: {kh:x?}");
        assert!(kh.contains(&0xFFFF) && kh.contains(&16), "high: {kh:x?}");
        let shl = |d: &[u8]| dxil_binops(d, 7);
        assert_eq!(
            shl(&high),
            shl(&low) + 1,
            "`shl`s: high {}, low {}",
            shl(&high),
            shl(&low)
        );
    }

    #[test]
    fn interp_p2_f16_clamp_and_omod_apply_before_the_rounding() {
        // clamp saturates the f32 sum before it is rounded to 16 bits (one
        // `dx.op.unary.f32` saturate call); omod scales it first (one `fmul` more).
        let plain = emit_interp_f16_ps(0, false, 0);
        let clamped = emit_interp_f16_ps(0, true, 0);
        // Our interp lowering already declares `dx.op.unary.f32` for the
        // perspective reciprocal, so clamp is pinned by call count (one more
        // saturate call), not by the name's presence.
        assert_eq!(dxil_calls(&clamped), dxil_calls(&plain) + 1);
        // FMul is LLVM binop 2 on floats (the same code as `mul`).
        let doubled = emit_interp_f16_ps(0, false, 1);
        assert_eq!(dxil_binops(&doubled, 2), dxil_binops(&plain, 2) + 1);
        // Clamp and the high half together.
        let both = emit_interp_f16_ps(8, true, 0);
        assert_eq!(dxil_calls(&both), dxil_calls(&plain) + 1);
        assert!(!dxil_int_constants(&both).contains(&0xFFFF_0000));
    }

    #[test]
    fn a_16_bit_integer_operand_reads_an_inline_float_as_its_f32_bits() {
        // An inline float constant of a 16-bit integer instruction is the f32's bits, as
        // for packed integer instructions (LLVM's `getInlineEncodingV216`); only f16
        // instructions see the f16 value. `v_add_nc_u16 v0, 1.0, 0` adds 0x0000, the low
        // half of 0x3F800000, and with op_sel[0] the high half, 0x3F80. It used to add
        // the f16 1.0 (0x3C00), and 0 with op_sel.
        const V_ADD_NC_U16: u16 = 0x303;
        const ONE: u16 = 242;
        let low = dxil_int_constants(&emit_image_load_cs(&vop3(V_ADD_NC_U16, 0, ONE, 128, 0)));
        assert!(!low.contains(&0x3C00), "low half of 1.0: {low:x?}");
        let [lo, hi] = vop3(V_ADD_NC_U16, 0, ONE, 128, 0);
        let high = dxil_int_constants(&emit_image_load_cs(&[lo | 1 << 11, hi]));
        assert!(high.contains(&0x3F80), "high half of 1.0: {high:x?}");
    }

    #[test]
    fn memory_fault_ring_urem_is_hoisted_into_cold_missing_page_branch() {
        // FLAT (0x37) seg=2 (GLOBAL, bits 15:14), op=0x0C (load_dword), saddr=0x7D (NULL/off):
        // global_load_dword v0, v[1:2], off
        let global_load: [u32; 2] = [0x37 << 26 | 0x0C << 18 | 2 << 14, 0x7D << 16 | 1];
        let mut dxil = emit_image_load_cs(&global_load);
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path()
            && let Ok(mut val) = crate::emit::validator::Validator::load(Some(&path))
        {
            assert!(
                val.validate(&mut dxil).is_ok(),
                "hoisted memory() DXIL must validate"
            );
        }

        // Split FUNCTION_BLOCK records by terminators (RET=10, BR=11) into basic blocks
        // and verify URem (BINOP opcode 5) never appears on the hot non-faulting path.
        let mut blocks: Vec<(usize, Option<Vec<u64>>)> = vec![(0, None)];
        dxil_records(&dxil, |blk, code, ops| {
            if blk != Some(12) {
                return;
            }
            if code == 2 && ops.get(2) == Some(&5) {
                blocks.last_mut().unwrap().0 += 1;
            } else if code == 10 || code == 11 {
                if code == 11 {
                    blocks.last_mut().unwrap().1 = Some(ops.to_vec());
                }
                blocks.push((0, None));
            }
        });
        // Drop trailing empty sentinel after the final terminator.
        if blocks
            .last()
            .is_some_and(|&(u, ref br)| u == 0 && br.is_none())
        {
            blocks.pop();
        }

        // Entry block (block 0) is the hot path before the conditional branch on `missing`.
        assert_eq!(
            blocks[0].0, 0,
            "hot entry block must contain zero URem: {blocks:?}"
        );
        // Find the conditional branch [then_bb, else_bb, cond] guarding the cold fault store.
        let cond_br = blocks[0]
            .1
            .as_deref()
            .expect("entry block must end with conditional branch to cold fault block");
        assert_eq!(
            cond_br.len(),
            3,
            "expected conditional branch [then, else, cond]: {cond_br:?}"
        );
        let (cold_bb, hot_merge_bb) = (cond_br[0] as usize, cond_br[1] as usize);
        assert_eq!(
            blocks[cold_bb].0, 1,
            "cold missing-page block {cold_bb} must contain the fault-ring URem: {blocks:?}"
        );
        assert_eq!(
            blocks[hot_merge_bb].0, 0,
            "hot non-faulting continuation block {hot_merge_bb} must contain zero URem: {blocks:?}"
        );
        let total_urems: usize = blocks.iter().map(|b| b.0).sum();
        assert_eq!(
            total_urems, 1,
            "expected exactly 1 URem total across the shader: {blocks:?}"
        );
    }

    #[test]
    fn cmp_class_const_lowering_shrinks_and_validates() {
        // VOP3 v_cmp_class_f32 (op 0x088) -> VCC (sdst=106):
        // Compare constant mask 0x1F8 (finite) vs dynamic mask in v2, then v_cndmask_b32 v0, 0, 1, vcc.
        let v_cndmask = vop2(0x01, 0, 128, 1); // v_cndmask_b32 v0, 0, v1 (uses vcc)
        let mut const_body = Vec::new();
        // VOP3 v_cmp_class_f32 vcc, v1, literal(0x1F8): encode via vop3 with literal (src1=0xFF)
        const_body.extend_from_slice(&vop3(0x088, 106, 256 + 1, 0xFF, 0));
        const_body.push(0x1F8);
        const_body.push(v_cndmask);

        let mut dyn_body = Vec::new();
        dyn_body.extend_from_slice(&vop3(0x088, 106, 256 + 1, 256 + 2, 0));
        dyn_body.push(v_cndmask);

        let mut dx_const = emit_image_load_cs(&const_body);
        let dx_dyn = emit_image_load_cs(&dyn_body);
        assert!(
            binops(&dx_const) + 5 < binops(&dx_dyn),
            "constant v_cmp_class_f32 should emit far fewer binops: const={} dyn={}",
            binops(&dx_const),
            binops(&dx_dyn)
        );
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path()
            && let Ok(mut val) = crate::emit::validator::Validator::load(Some(&path))
        {
            assert!(
                val.validate(&mut dx_const).is_ok(),
                "fast cmp_class DXIL must validate"
            );
        }
    }

    #[test]
    fn trunc24_narrows_unsigned_with_single_and_and_folds_constants() {
        // v_mul_u32_u24 (VOP2 0x0B): dynamic*dynamic uses 2 `and 0x00FF_FFFF` (no `shl`/`lshr`);
        // constant literal 0xFF80_1234 folds directly to 0x0080_1234.
        let u24_dyn = [vop2(0x0B, 0, 2, 256 + 1)];
        let u24_lit = [vop2(0x0B, 0, 1, 0xFF), 0xFF80_1234];
        // v_mul_i32_i24 (VOP2 0x09): constant literal 0x0080_0000 sign-extends to 0xFF80_0000 (-8388608).
        let i24_lit = [vop2(0x09, 0, 1, 0xFF), 0x0080_0000];
        // v_mad_u32_u24 (VOP3 0x143) and v_mad_i32_i24 (VOP3 0x142)
        let mad_u24 = vop3(0x143, 0, 256 + 1, 256 + 2, 256 + 3);
        let mad_i24 = vop3(0x142, 0, 256 + 1, 256 + 2, 256 + 3);

        let dx_u24_dyn = emit_image_load_cs(&u24_dyn);
        let dx_u24_lit = emit_image_load_cs(&u24_lit);
        let dx_i24_lit = emit_image_load_cs(&i24_lit);
        let dx_mad_u24 = emit_image_load_cs(&mad_u24);
        let dx_mad_i24 = emit_image_load_cs(&mad_i24);

        let count_op = |dxil: &[u8], op: u64| {
            let mut n = 0;
            dxil_records(dxil, |blk, code, ops| {
                n += usize::from(blk == Some(12) && code == 2 && ops.get(2) == Some(&op));
            });
            n
        };
        let int_consts = |dxil: &[u8]| {
            let mut ks = Vec::new();
            dxil_records(dxil, |blk, code, ops| {
                if blk == Some(11) && code == 4 && !ops.is_empty() {
                    let v = ops[0] >> 1;
                    ks.push(if ops[0] & 1 != 0 { v.wrapping_neg() } else { v } as u32);
                }
            });
            ks
        };

        // Unsigned 24-bit narrowing uses `and 0x00FF_FFFF` (2 ops vs 4 shifts for two dynamic operands).
        assert!(int_consts(&dx_u24_dyn).contains(&0x00FF_FFFF));
        assert!(int_consts(&dx_mad_u24).contains(&0x00FF_FFFF));
        assert!(
            binops(&dx_u24_lit) < binops(&dx_u24_dyn),
            "literal u24 operand should fold with fewer binops: lit={} dyn={}",
            binops(&dx_u24_lit),
            binops(&dx_u24_dyn)
        );
        assert!(int_consts(&dx_u24_lit).contains(&0x0080_1234));
        assert!(int_consts(&dx_i24_lit).contains(&0xFF80_0000));
        // Signed dynamic mad_i24 still uses AShr (opcode 9) for sign extension.
        assert!(count_op(&dx_mad_i24, 9) >= 2);

        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path()
            && let Ok(mut val) = crate::emit::validator::Validator::load(Some(&path))
        {
            for mut dx in [dx_u24_dyn, dx_u24_lit, dx_i24_lit, dx_mad_u24, dx_mad_i24] {
                assert!(
                    val.validate(&mut dx).is_ok(),
                    "24-bit narrowed DXIL must validate"
                );
            }
        }
    }
}

#[cfg(test)]
mod cmp_class_tests {
    fn ref_cmp_class(x: u32, f16: bool, mask: u32) -> bool {
        let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
            (10, 15, 0x1F, 0x03FF, 0x0200)
        } else {
            (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
        };
        let e = (x >> exp_sh) & exp_mask;
        let m = x & mant_mask;
        let neg = (x >> sign_sh) & 1 != 0;
        let class = if e == exp_mask && m != 0 {
            if x & quiet_bit != 0 { 1 } else { 0 }
        } else {
            let pos = if e == exp_mask {
                9
            } else if e == 0 {
                if m == 0 { 6 } else { 7 }
            } else {
                8
            };
            if neg { 11 - pos } else { pos }
        };
        ((mask >> class) & 1) != 0
    }

    fn fast_cmp_class_model(x: u32, f16: bool, raw_mask: u32) -> Option<bool> {
        let m = raw_mask & 0x3FF;
        let (sign_bit, abs_mask, inf, min_norm, quiet_bit) = if f16 {
            (0x8000u32, 0x7FFFu32, 0x7C00u32, 0x0400u32, 0x0200u32)
        } else {
            (
                0x8000_0000u32,
                0x7FFF_FFFFu32,
                0x7F80_0000u32,
                0x0080_0000u32,
                0x0040_0000u32,
            )
        };
        let a = x & abs_mask;
        match m {
            0x000 => return Some(false),
            0x3FF => return Some(true),
            0x3FC => return Some(a <= inf),
            0x1F8 => return Some(a < inf),
            0x1FB => return Some(a != inf),
            0x39F => return Some(a != 0),
            _ => {}
        }
        let pos = |mask: u32| -> Option<bool> {
            Some(match mask {
                0x003 => a > inf,
                0x002 => a >= (inf | quiet_bit),
                0x001 => a.wrapping_sub(inf + 1) < quiet_bit - 1,
                0x204 => a == inf,
                0x207 => a >= inf,
                0x060 => a == 0,
                0x040 => x == 0,
                0x020 => x == sign_bit,
                0x200 => x == inf,
                0x004 => x == (sign_bit | inf),
                0x108 => a.wrapping_sub(min_norm) < inf - min_norm,
                0x090 => a.wrapping_sub(1) < min_norm - 1,
                0x0F0 => a < min_norm,
                0x30C => a.wrapping_sub(min_norm) <= inf - min_norm,
                0x1C0 => x < inf,
                0x3C0 => x <= inf,
                0x180 => x.wrapping_sub(1) < inf - 1,
                0x380 => x.wrapping_sub(1) < inf,
                0x100 => x.wrapping_sub(min_norm) < inf - min_norm,
                0x080 => x.wrapping_sub(1) < min_norm - 1,
                0x0C0 => x < min_norm,
                0x038 => x.wrapping_sub(sign_bit) < inf,
                0x03C => x.wrapping_sub(sign_bit) <= inf,
                0x018 => x.wrapping_sub(sign_bit + 1) < inf - 1,
                0x01C => x.wrapping_sub(sign_bit + 1) < inf,
                0x008 => x.wrapping_sub(sign_bit | min_norm) < inf - min_norm,
                0x010 => x.wrapping_sub(sign_bit + 1) < min_norm - 1,
                0x030 => x.wrapping_sub(sign_bit) < min_norm,
                _ => return None,
            })
        };
        pos(m).or_else(|| pos(0x3FF ^ m).map(|r| !r))
    }

    #[test]
    fn cmp_class_const_fast_paths_match_reference_exhaustively() {
        let mut fast_masks = 0usize;
        for m in 0..=0x3FFu32 {
            if fast_cmp_class_model(0, true, m).is_none() {
                continue;
            }
            fast_masks += 1;
            // All 65,536 f16 bit patterns
            for bits in 0..=0xFFFFu32 {
                assert_eq!(
                    fast_cmp_class_model(bits, true, m),
                    Some(ref_cmp_class(bits, true, m)),
                    "f16 mismatch for mask={m:#05x} bits={bits:#06x}"
                );
            }
            // Boundary & representative f32 bit patterns
            let f32_cases = [
                0x0000_0000,
                0x0000_0001,
                0x0040_0000,
                0x007F_FFFF,
                0x0080_0000,
                0x3F80_0000,
                0x7F7F_FFFF,
                0x7F80_0000,
                0x7F80_0001,
                0x7FBF_FFFF,
                0x7FC0_0000,
                0x7FFF_FFFF,
                0x8000_0000,
                0x8000_0001,
                0x8040_0000,
                0x807F_FFFF,
                0x8080_0000,
                0xBF80_0000,
                0xFF7F_FFFF,
                0xFF80_0000,
                0xFF80_0001,
                0xFFBF_FFFF,
                0xFFC0_0000,
                0xFFFF_FFFF,
            ];
            for bits in f32_cases {
                assert_eq!(
                    fast_cmp_class_model(bits, false, m),
                    Some(ref_cmp_class(bits, false, m)),
                    "f32 mismatch for mask={m:#05x} bits={bits:#010x}"
                );
            }
        }
        assert!(
            fast_masks >= 56,
            "expected >= 56 fast masks, got {fast_masks}"
        );
    }
}

#[cfg(test)]
mod walked_tests {
    use super::{MAX_KNOWN, Walked};
    use crate::ir::Value;
    use std::collections::HashMap;

    /// A small xorshift generator: the same walks on every run.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// [`Walked`] answers as the lists it replaced: a walk is old when every condition of a
    /// list walked from its join before is among its own, repeats and order aside.
    #[test]
    fn walked_is_the_subset_test_of_every_list_kept() {
        let mut state = 0x2545_F491_4F6C_DD1D;
        let mut walked = Walked::default();
        let mut lists: HashMap<Value, Vec<Vec<(u32, bool)>>> = HashMap::new();
        let (mut new, mut old) = (0, 0);
        for _ in 0..20_000 {
            let v = Value(next(&mut state) as u32 % 64);
            // (now and then no condition at all, which every later walk from the join is under)
            let r = next(&mut state) as usize;
            let len = if r.is_multiple_of(64) {
                0
            } else {
                1 + r % MAX_KNOWN
            };
            let known: Vec<(u32, bool)> = (0..len)
                .map(|_| {
                    let r = next(&mut state);
                    (r as u32 % 8, r >> 32 & 1 != 0)
                })
                .collect();
            let done = lists.entry(v).or_default();
            let expected = !done.iter().any(|d| d.iter().all(|c| known.contains(c)));
            if expected {
                done.push(known.clone());
                new += 1;
            } else {
                old += 1;
            }
            assert_eq!(walked.first(v, &known), expected, "{v:?} {known:?}");
        }
        // (both answers came up often)
        assert!(new > 100 && old > 100, "{new} new, {old} old");
    }

    #[test]
    fn walked_takes_a_set() {
        let mut walked = Walked::default();
        assert!(walked.first(Value(1), &[(3, true), (1, false)]));
        // the same conditions in another order, and with a repeat: walked
        assert!(!walked.first(Value(1), &[(1, false), (3, true), (1, false)]));
        // more conditions (fewer lanes): walked; another join: not
        assert!(!walked.first(Value(1), &[(1, false), (2, true), (3, true)]));
        assert!(walked.first(Value(2), &[(1, false), (3, true)]));
        // fewer conditions (more lanes): new, and then it covers what it is part of
        assert!(walked.first(Value(1), &[(3, true)]));
        assert!(!walked.first(Value(1), &[(3, true), (0, true)]));
        // no condition: new once, then every walk from that join is old
        assert!(walked.first(Value(1), &[]));
        assert!(!walked.first(Value(1), &[(0, false)]));
    }

    #[test]
    fn batch_phi_retries_settles_multiple_bad_phis_in_one_round() {
        use crate::ir;
        use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
        use crate::{io, resource, structure};

        // SOPC: s_cmp_eq_u32 s0, 0  (op=0, ssrc0=0, ssrc1=128)
        let s_cmp_eq_u32 = |a: u32, b: u32| (0b1011_1111_0u32 << 23) | (0 << 16) | (b << 8) | a;
        // SOPP: op in bits 22..16, simm16 in bits 15..0
        let sopp =
            |op: u32, simm: i16| (0b1011_1111_1u32 << 23) | (op << 16) | (simm as u16 as u32);
        // SOP1: s_mov_b32 sd, ssrc0 (op=3)
        let s_mov_b32 = |sd: u32, src: u32| (0b1011_1110_1u32 << 23) | (sd << 16) | (3 << 8) | src;
        // SOP2: s_add_u32 sd, ssrc0, ssrc1 (op=0)
        let s_add_u32 =
            |sd: u32, a: u32, b: u32| (0b10u32 << 30) | (0 << 23) | (sd << 16) | (b << 8) | a;
        // SOP1: s_mov_b32 s4, scc (253) — joins an SCC bit with an SGPR integer so fill_round
        // triggers Stop::Retry on all three independent phis (s4, s5, s6).
        let words: Vec<u32> = vec![
            s_cmp_eq_u32(0, 128), // 0: s_cmp_eq_u32 s0, 0
            sopp(4, 4),           // 1: s_cbranch_scc0 +4 -> word 6
            s_mov_b32(4, 129),    // 2: s_mov_b32 s4, 1
            s_mov_b32(5, 130),    // 3: s_mov_b32 s5, 2
            s_mov_b32(6, 131),    // 4: s_mov_b32 s6, 3
            sopp(2, 3),           // 5: s_branch +3 -> word 9
            s_mov_b32(4, 253),    // 6: s_mov_b32 s4, scc
            s_mov_b32(5, 253),    // 7: s_mov_b32 s5, scc
            s_mov_b32(6, 253),    // 8: s_mov_b32 s6, scc
            s_add_u32(7, 4, 5),   // 9: read s4 and s5 at merge
            s_add_u32(8, 6, 129), // 10: read s6 at merge
            sopp(1, 0),           // 11: s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let res = super::lower(&super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        });
        assert!(
            res.is_ok(),
            "lower should succeed once dead mismatched phis settle: {:?}",
            res.err()
        );
        assert_eq!(
            super::RETRY_ROUNDS.get(),
            1,
            "all three bad phis should be batched into a single retry round"
        );
    }
}

#[cfg(test)]
mod uav_fence_tests {
    use super::{Fixed, Parts, barrier_mode, lower, writes_uav};
    use crate::gfx10::{Cache, Fields};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::resource::Site;
    use crate::{io, ir, resource, structure};
    use std::collections::HashSet;

    fn flat(lds: bool) -> Fields {
        Fields::Flat {
            dst: None,
            addr: None,
            data: None,
            saddr: None,
            offset: 0,
            lds,
            cache: Cache::default(),
        }
    }

    #[test]
    fn global_flat_stores_and_atomics_request_uav_fence() {
        let fields = flat(false);
        assert!(writes_uav(&fields, "global_store_dword"));
        assert!(writes_uav(&fields, "global_atomic_add"));
        assert!(!writes_uav(&fields, "global_load_dword"));
        assert!(!writes_uav(&fields, "flat_store_dword"));
        assert!(!writes_uav(&fields, "scratch_store_dword"));

        assert_eq!(
            barrier_mode(writes_uav(&fields, "global_store_dword")),
            1 | 2 | 8
        );
        assert_eq!(
            barrier_mode(writes_uav(&fields, "global_load_dword")),
            1 | 8
        );
    }

    #[test]
    fn lds_backed_flat_store_does_not_request_uav_fence() {
        assert!(!writes_uav(&flat(true), "global_store_dword"));
    }

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_BARRIER: u32 = 0xBF8A_0000;
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }
    const fn s_load_dwordx4_off(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | (byte_off & 0x1F_FFFF),
        ]
    }
    const fn buffer_load_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x0C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }
    const fn buffer_atomic_add(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x32 << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }
    const fn global_store_dword(vaddr: u8, vdata: u8) -> [u32; 2] {
        [
            0x37 << 26 | 0x1C << 18 | 2 << 14,
            0x7D << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }
    const fn global_load_dword(vdst: u8, vaddr: u8) -> [u32; 2] {
        [
            0x37 << 26 | 0x0C << 18 | 2 << 14,
            (vdst as u32) << 24 | 0x7D << 16 | vaddr as u32,
        ]
    }

    #[test]
    fn per_barrier_uav_fences_preserve_hazards_and_drop_unneeded() {
        let make_cs = |body: &[u32]| -> (HashSet<Site>, Vec<u8>) {
            // Table param at user_data 4 (s[4:5]):
            //   off 0  (dwords 0..4): SRV  -> loaded into s[8:11]
            //   off 16 (dwords 4..8): UAV0 -> loaded into s[12:15]
            //   off 32 (dwords 8..12): UAV1 -> loaded into s[16:19]
            let mut words = vec![s_mov_b32(5, 0x80)];
            words.extend_from_slice(&s_load_dwordx4_off(8, 4, 0));
            words.extend_from_slice(&s_load_dwordx4_off(12, 4, 16));
            words.extend_from_slice(&s_load_dwordx4_off(16, 4, 32));
            words.extend_from_slice(body);
            words.push(S_ENDPGM);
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
                used: vec![
                    UsedResource {
                        kind: ResourceType::Srv,
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 4,
                        user_data: 4,
                        slot: 1,
                    },
                    UsedResource {
                        kind: ResourceType::Uav,
                        root: RootType::Table,
                        table_offset_dwords: 4,
                        lower_bound: 0,
                        stride: 0,
                        dwords: 4,
                        user_data: 4,
                        slot: 1,
                    },
                    UsedResource {
                        kind: ResourceType::Uav,
                        root: RootType::Table,
                        table_offset_dwords: 8,
                        lower_bound: 1,
                        stride: 0,
                        dwords: 4,
                        user_data: 4,
                        slot: 1,
                    },
                ],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 5 << 1,
                    threads: [64, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            let parts = Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            };
            let fixed = Fixed::new(&parts);
            let mut dxil = lower(&parts).expect("lower").dxil;
            #[cfg(windows)]
            if let Some(path) = crate::emit::validator::Validator::default_path()
                && let Ok(mut val) = crate::emit::validator::Validator::load(Some(&path))
            {
                assert!(
                    val.validate(&mut dxil).is_ok(),
                    "barrier-fenced CS DXIL must validate"
                );
            }
            (fixed.barrier_uav_fence, dxil)
        };

        // Case 1: SRV load -> s_barrier -> UAV0 store: no UAV write reaches the barrier.
        let mut c1 = Vec::new();
        c1.extend_from_slice(&buffer_load_dword(1, 8, 0));
        c1.push(S_BARRIER);
        c1.extend_from_slice(&buffer_store_dword(1, 12, 0));
        let (fences1, _) = make_cs(&c1);
        assert!(
            fences1.is_empty(),
            "barrier before any UAV store needs no UAV fence"
        );

        // Case 2: SRV load -> B1 -> UAV0 store -> B2 -> UAV0 load -> UAV1 store:
        // only B2 bridges a UAV write.
        let mut c2 = Vec::new();
        c2.extend_from_slice(&buffer_load_dword(1, 8, 0));
        c2.push(S_BARRIER);
        c2.extend_from_slice(&buffer_store_dword(1, 12, 0));
        c2.push(S_BARRIER);
        c2.extend_from_slice(&buffer_load_dword(2, 12, 0));
        c2.extend_from_slice(&buffer_store_dword(2, 16, 0));
        let (fences2, _) = make_cs(&c2);
        assert_eq!(fences2.len(), 1, "only B2 bridges a UAV write");

        // Case 3: Inter-workgroup release: UAV0 store -> s_barrier -> UAV1 atomic.
        let mut c3 = Vec::new();
        c3.extend_from_slice(&buffer_store_dword(1, 12, 0));
        c3.push(S_BARRIER);
        c3.extend_from_slice(&buffer_atomic_add(1, 16, 0));
        let (fences3, _) = make_cs(&c3);
        assert_eq!(
            fences3.len(),
            1,
            "barrier before release atomic must fence UAVs"
        );

        // Case 4: Flat global_store -> s_barrier -> global_load.
        let mut c4 = Vec::new();
        c4.extend_from_slice(&global_store_dword(0, 1));
        c4.push(S_BARRIER);
        c4.extend_from_slice(&global_load_dword(2, 0));
        let (fences4, _) = make_cs(&c4);
        assert_eq!(
            fences4.len(),
            1,
            "flat global_store across barrier must fence"
        );

        // Case 5: Loop backedge: loop { UAV0 load -> UAV0 store -> s_barrier }.
        let mut c5 = Vec::new();
        c5.extend_from_slice(&buffer_load_dword(1, 12, 0));
        c5.extend_from_slice(&buffer_store_dword(1, 12, 0));
        c5.push(S_BARRIER);
        // s_branch -6 (loops back to buffer_load_dword: 2+2+1+1 = 6 dwords back)
        c5.push(0xBF82_0000 | ((-6i16 as u16) as u32));
        let (fences5, _) = make_cs(&c5);
        assert_eq!(fences5.len(), 1, "loop backedge barrier must fence UAV");
    }
}

#[cfg(test)]
mod color_output_tests {
    use super::*;

    fn routes(rows: &[u32], cb_shader_mask: u32, slots: &[u8]) -> [Option<usize>; 8] {
        let stage = StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask,
            patches: vec![],
        };
        // Put a non-color element first so an element ID cannot be mistaken for a row.
        let output = |kind, row: Option<u32>| SigElement {
            name: String::new(),
            index: row.unwrap_or(0),
            kind,
            comp: 9,
            interp: 0,
            row,
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let outputs: Vec<_> = std::iter::once(output(17, None))
            .chain(rows.iter().map(|&row| output(16, Some(row))))
            .collect();
        let exports: Vec<_> = slots
            .iter()
            .copied()
            .map(Target::Color)
            .chain([Target::Depth, Target::Null])
            .map(|target| Export {
                site: (0, 0),
                target,
                values: [None; 4],
                compressed: false,
                done: false,
            })
            .collect();
        color_outputs(&stage, &outputs, &exports)
    }

    #[test]
    fn compact_and_direct_exports_for_every_target_mask() {
        for mask in 0u16..256 {
            // Deliberately reverse the signature and instruction order. Only the
            // hardware slot number and the logical target's row determine routing.
            let rows: Vec<u32> = (0..8).rev().filter(|r| mask & (1 << r) != 0).collect();
            let channels = rows.iter().fold(0, |m, r| m | (0x5 << (4 * r)));
            let count = rows.len();
            let dense: Vec<_> = (0..count as u8).rev().collect();
            let direct: Vec<_> = rows.iter().map(|&row| row as u8).collect();
            let compact_routes = routes(&rows, channels, &dense);
            let direct_routes = routes(&rows, channels, &direct);
            for (n, &row) in rows.iter().rev().enumerate() {
                assert_eq!(compact_routes[n], Some(count - n), "compact {mask:#x}");
                assert_eq!(
                    direct_routes[row as usize],
                    Some(count - n),
                    "direct {mask:#x}"
                );
            }
        }
    }

    #[test]
    fn ambiguous_exports_keep_direct_rows() {
        let rows = [0, 2, 4];
        for (mask, slots) in [(0xf0f0f, &[0, 2][..]), (0xf000f0f, &[0, 1, 2])] {
            let map = routes(&rows, mask, slots);
            assert_eq!(
                map,
                [Some(1), None, Some(2), None, Some(3), None, None, None]
            );
        }
        // A dual-source PS exposes two output semantics for one blended attachment.
        assert_eq!(&routes(&[0, 1], 0xf, &[0, 1])[..2], &[Some(1), Some(2)]);
    }

    #[test]
    fn repeated_exports_and_declared_but_disabled_rows() {
        let map = routes(&[0, 1, 2, 3, 4], 0xf0f0f, &[2, 0, 1, 2]);
        assert_eq!(&map[..3], &[Some(1), Some(3), Some(5)]);
    }
}
