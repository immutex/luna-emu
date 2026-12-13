use super::super::bitcode::{Attr, Term};
use super::super::container::SigElement;
use super::super::shader::*;

#[test]
fn a_mesh_whose_lanes_never_meet_folds_to_one_wave_of_32() {
    use super::super::lower::TEST_HOST_WAVE;
    struct ResetWave(Option<u32>);
    impl Drop for ResetWave {
        fn drop(&mut self) {
            TEST_HOST_WAVE.set(self.0);
        }
    }
    let _guard = ResetWave(TEST_HOST_WAVE.replace(Some(32)));

    let make_mesh = |out_rows: u32,
                     with_lds: bool,
                     with_barrier: bool,
                     with_quad: bool,
                     with_uav_store: bool| {
        let mut s = Shader::new(false);
        s.threads = Some([128, 1, 1]);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        for row in 0..out_rows {
            s.outputs.push(SigElement {
                name: if row == 0 {
                    "SV_Position".into()
                } else {
                    "TEXCOORD".into()
                },
                index: if row == 0 { 0 } else { row - 1 },
                kind: if row == 0 { 3 } else { 0 },
                comp: 9,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            });
        }
        if with_lds {
            s.lds_dwords = 16;
            let _ = s.lds();
        }
        let b = s.entry;
        let void = s.t.void;
        let i32t = s.t.i32;
        let c128 = s.m.i32(128);
        s.op(
            b,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            void,
            168,
            &[c128, c128],
        );
        let tid = s.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        if with_barrier {
            let m9 = s.m.i32(9);
            s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[m9]);
        }
        if with_quad {
            let lane0 = s.m.i32(0);
            let _ = s.op(
                b,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                122,
                &[tid, lane0],
            );
        }
        if with_uav_store {
            let uav = s.root_uav_handle(0);
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32t);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[uav, zero, undef, tid, undef, undef, undef, mask, align],
            );
        }
        let z = s.m.i32(0);
        let zero_f = s.m.f32(0);
        for col in 0..4u8 {
            let col = s.m.i8(col);
            let args = [z, z, col, zero_f, tid];
            s.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &args);
        }
        s.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[tid, z, z, z]);
        s.m.terminate(b, Term::Ret);
        s
    };
    // Every row the 32 lanes write over their passes: each of the 128 exactly once,
    // as the vertex of its SV_Position and as its primitive.
    let rows_written = |s: &Shader| {
        let mut vertices = Vec::new();
        let mut primitives = Vec::new();
        for lane in 0..32 {
            for (code, row) in s.m.mesh_rows_of_lane(lane) {
                if code == 171 {
                    vertices.push(row);
                } else {
                    primitives.push(row);
                }
            }
        }
        vertices.sort_unstable();
        vertices.dedup();
        primitives.sort_unstable();
        (vertices, primitives)
    };
    let validate = |dxil: Vec<u8>, what: &str| {
        use super::super::validator::Validator;
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            let mut copy = dxil;
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("{what}: DXIL validation failed: {e:?}"));
        }
    };

    // 1. Waves of 64 (AMD): left as it is.
    TEST_HOST_WAVE.set(Some(64));
    let mut s_wave64 = make_mesh(1, false, false, false, false);
    assert!(!s_wave64.try_fold_mesh_wave32());
    assert_eq!(s_wave64.threads, Some([128, 1, 1]));
    TEST_HOST_WAVE.set(Some(32));

    // 2. Waves of 32: folds, whatever its outputs' size.
    for rows in [1, 9, 16] {
        let mut s = make_mesh(rows, false, false, false, false);
        assert!(s.try_fold_mesh_wave32(), "{rows} rows");
        assert_eq!(s.threads, Some([32, 1, 1]));
        let (counts_b0, counts_all, flat_calls, reached) = s.m.mesh_fold_summary();
        assert_eq!(
            (counts_b0, counts_all),
            (1, 1),
            "setMeshOutputCounts once, in block 0"
        );
        assert_eq!(flat_calls, 1, "flattenedThreadIdInGroup once, in block 0");
        assert!(reached >= 4, "entry, loop header, body, latch, exit");
        let (vertices, primitives) = rows_written(&s);
        let all: Vec<i64> = (0..128).collect();
        assert_eq!(
            vertices, all,
            "{rows} rows: each pass writes its own 32 vertices"
        );
        assert_eq!(primitives, all, "{rows} rows: each primitive exactly once");
        let dxil = s.finish();
        assert!(!dxil.is_empty());
        validate(dxil, "folded");
    }

    // The control: unfolded, one lane writes only its own row.
    let unfolded = make_mesh(1, false, false, false, false);
    let five = vec![(171, 5), (171, 5), (171, 5), (171, 5), (169, 5)];
    assert_eq!(unfolded.m.mesh_rows_of_lane(5), five);
    validate(unfolded.finish(), "unfolded");

    // An early return beside waveReadLaneFirst: refused (the returning lane could start
    // its next pass before the others reconverge). Without waveReadLaneFirst it folds.
    let early_return = |read_first: bool| {
        let mut s = make_mesh(1, false, false, false, false);
        let i32t = s.t.i32;
        let entry = s.entry;
        let tid = s.op(
            entry,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        if read_first {
            let _ = s.op(
                entry,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                i32t,
                118,
                &[tid],
            );
        }
        // entry: if tid < 64 { early: ret } else { rest: ret }
        assert!(
            matches!(s.m.term(entry), Some(Term::Ret)),
            "the fixture ends in Ret"
        );
        let rest = s.m.new_block();
        let early = s.m.new_block();
        let k64 = s.m.i32(64);
        let low = s.m.cmp(entry, super::super::bitcode::pred::IULT, tid, k64);
        s.m.terminate(entry, Term::CondBr(low, early, rest));
        s.m.terminate(early, Term::Ret);
        s.m.terminate(rest, Term::Ret);
        s
    };
    let mut refused = early_return(true);
    assert!(
        !refused.try_fold_mesh_wave32(),
        "early return + waveReadLaneFirst: no fold"
    );
    assert_eq!(refused.threads, Some([128, 1, 1]));
    let mut folds = early_return(false);
    assert!(
        folds.try_fold_mesh_wave32(),
        "an early return alone still folds"
    );

    // 3. Never folded: LDS, barrier, quad ops, UAV stores,
    //    stateful RayQuery intrinsics, and WaveSize(64) declarations must all be rejected.
    let mut bad_rayquery = make_mesh(1, false, false, false, false);
    {
        let b = bad_rayquery.entry;
        let i32t = bad_rayquery.t.i32;
        let zero = bad_rayquery.m.i32(0);
        // Insert allocateRayQuery (178, Effect::Writes) before Ret.
        let _ = bad_rayquery.op(b, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[zero]);
    }
    let mut bad_wave64 = make_mesh(1, false, false, false, false);
    bad_wave64.wave_size = Some(64);

    for (label, mut bad) in [
        ("lds", make_mesh(1, true, false, false, false)),
        ("barrier", make_mesh(1, false, true, false, false)),
        ("quad", make_mesh(1, false, false, true, false)),
        ("uav_store", make_mesh(1, false, false, false, true)),
        ("allocateRayQuery", bad_rayquery),
        ("wave_size_64", bad_wave64),
    ] {
        assert!(
            !bad.try_fold_mesh_wave32(),
            "{label} mesh must NEVER fold to LS=32"
        );
        assert_eq!(
            bad.threads,
            Some([128, 1, 1]),
            "{label} must preserve threads=[128,1,1]"
        );
    }
}
