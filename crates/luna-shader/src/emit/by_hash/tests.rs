use super::*;

/// Each program once per table: of a hash [`TABLE`], [`WHOLE`] or [`OWN_BARRIERS`] names
/// twice only the first entry would be read, and a list that names one twice holds a copy
/// meant for another program. ([`CODE`] may hold several stretches of one program's code.)
/// The tables are grouped by program family, not sorted; lookups and [`rules_for`] do not
/// depend on the order.
#[test]
fn ssr_ray_pre_passes_run_wave_wide() {
    // #2935: their stripped forms leave 4x4 squares in reflections on paint and glass.
    for h in [0x7168_dd78_1ca7_efb9, 0xd2b1_69b8_2f67_ec5b] {
        assert_eq!(rule_of(h), Some(Rule::WaveWide), "{h:016x}");
    }
}

/// Each program [`ROUNDED_POINT_SAMPLES`] names gets the move in its lowering details, and
/// a program it does not name does not.
#[test]
fn rounded_point_samples_reach_the_lowering() {
    assert!(!ROUNDED_POINT_SAMPLES.is_empty());
    for &h in ROUNDED_POINT_SAMPLES {
        assert!(lowering_of(h).rounded_points, "{h:016x}");
    }
    assert!(!lowering_of(0).rounded_points);
}

#[test]
fn tables_name_each_program_once() {
    let tables: [(&str, Vec<u64>); 13] = [
        ("TABLE", TABLE.iter().map(|e| e.0).collect()),
        ("WHOLE", WHOLE.iter().map(|e| e.0).collect()),
        ("OWN_BARRIERS", OWN_BARRIERS.iter().map(|e| e.0).collect()),
        ("IDLE_LDS_READS", IDLE_LDS_READS.to_vec()),
        ("ALIKE", ALIKE.to_vec()),
        ("HALF_WAVE_LDS", HALF_WAVE_LDS.to_vec()),
        ("BATCHED_LANE_READS", BATCHED_LANE_READS.to_vec()),
        ("COUNTED_VIEWS", COUNTED_VIEWS.to_vec()),
        ("CHOSEN_SAMPLERS", CHOSEN_SAMPLERS.to_vec()),
        ("ORDERED_VIEWS", ORDERED_VIEWS.to_vec()),
        ("EXCHANGED_ADDS", EXCHANGED_ADDS.to_vec()),
        ("ROUNDED_POINT_SAMPLES", ROUNDED_POINT_SAMPLES.to_vec()),
        ("STRIPPED_GONE", STRIPPED_GONE.to_vec()),
    ];
    for (name, table) in tables {
        let mut seen = std::collections::HashSet::new();
        let twice: Vec<String> = table
            .iter()
            .filter(|&&h| !seen.insert(h))
            .map(|h| format!("{h:016x}"))
            .collect();
        assert!(twice.is_empty(), "{name} names {twice:?} more than once");
    }
}

#[test]
fn scoped_and_core_sources_are_disjoint_and_unparsed_rules_stay_empty() {
    // Luna keys core sources by `TRANSLATOR_DIGEST` (build.rs), not a list;
    // the scoped/aux buckets must still be disjoint from each other, and
    // `tests/sources.rs` proves neither bucket is in the digest's file set.
    let scoped = crate::scoped_sources();
    let aux = crate::aux_sources();
    assert_eq!(scoped.len(), 3);
    assert_eq!(aux.len(), 4);
    for s in scoped {
        assert!(!aux.contains(s), "scoped source overlapped aux sources");
    }
    assert_eq!(rules_for(b"not-a-dxbc"), NO_RULES);
}

fn cs_program(wave64: bool, threads: [u32; 3]) -> crate::native::NativeProgram {
    crate::native::NativeProgram {
        stage: crate::native::HwStage::Cs,
        wave64,
        vgprs: 0,
        layout: Vec::new(),
        used: Vec::new(),
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads }),
        code: Vec::new(),
    }
}

#[test]
fn tag13_gate_respects_wave64_cs_threads_and_host() {
    const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0001;
    assert_eq!(rule_of(UNLISTED), None);
    for threads in [[64, 1, 1], [8, 8, 1], [128, 1, 1]] {
        let p = cs_program(true, threads);
        let mut tags = Vec::new();
        let d = rules_digest(UNLISTED, Some(&p), Rules::default(), true, Some(&mut tags));
        assert!(
            tags.contains(&13),
            "threads {threads:?} on wave32 host must emit tag 13"
        );
        assert_ne!(d, NO_RULES);

        tags.clear();
        let d_off = rules_digest(UNLISTED, Some(&p), Rules::default(), false, Some(&mut tags));
        assert!(!tags.contains(&13), "wave64 host must not emit tag 13");
        assert_eq!(d_off, NO_RULES);
    }

    let small = cs_program(true, [32, 1, 1]);
    let mut tags = Vec::new();
    let d_small = rules_digest(
        UNLISTED,
        Some(&small),
        Rules::default(),
        true,
        Some(&mut tags),
    );
    assert!(!tags.contains(&13));
    assert_eq!(d_small, NO_RULES);

    let w32 = cs_program(false, [64, 1, 1]);
    tags.clear();
    let _ = rules_digest(
        UNLISTED,
        Some(&w32),
        Rules::default(),
        true,
        Some(&mut tags),
    );
    assert!(!tags.contains(&13));

    for stage in [crate::native::HwStage::Ps, crate::native::HwStage::Vs] {
        let mut gfx = cs_program(true, [64, 1, 1]);
        gfx.stage = stage;
        gfx.io = crate::native::StageIo::None;
        tags.clear();
        let _ = rules_digest(
            UNLISTED,
            Some(&gfx),
            Rules::default(),
            true,
            Some(&mut tags),
        );
        assert!(!tags.contains(&13), "{stage:?} must not emit tag 13");
    }
}

#[test]
fn tag13_includes_local_waves() {
    // `0x1aa247ed3653b616` has `Rule::LocalWaves` which falls back to `own_bits::find`.
    const H: u64 = 0x1aa247ed3653b616;
    assert_eq!(rule_of(H), Some(Rule::LocalWaves));
    let p = cs_program(true, [128, 1, 1]);
    let mut tags = Vec::new();
    let _ = rules_digest(H, Some(&p), Rules::default(), true, Some(&mut tags));
    assert!(tags.contains(&3));
    assert!(tags.contains(&13), "LocalWaves fallback must keep tag 13");
}

#[test]
fn tag12_iff_alike() {
    let p = cs_program(true, [32, 1, 1]);
    let mut tags = Vec::new();
    let _ = rules_digest(ALIKE[0], Some(&p), Rules::default(), false, Some(&mut tags));
    assert!(tags.contains(&4));
    assert!(tags.contains(&12), "ALIKE entry must emit tag 12: {tags:?}");

    tags.clear();
    let _ = rules_digest(
        0xDEAD_BEEF_CAFE_0002,
        Some(&p),
        Rules::default(),
        false,
        Some(&mut tags),
    );
    assert!(!tags.contains(&12));
}

#[test]
fn tag11_iff_sites() {
    let h_site = super::super::sites::first_table_hash();
    let p = cs_program(false, [64, 1, 1]);
    let mut tags = Vec::new();
    let _ = rules_digest(h_site, Some(&p), Rules::default(), false, Some(&mut tags));
    assert!(
        tags.contains(&7) && tags.contains(&11),
        "sites entry must emit tags 7 and 11: {tags:?}"
    );

    tags.clear();
    let _ = rules_digest(
        0xDEAD_BEEF_CAFE_0003,
        Some(&p),
        Rules::default(),
        false,
        Some(&mut tags),
    );
    assert!(!tags.contains(&7) && !tags.contains(&11));
}

#[test]
fn flipping_each_scoped_digest_changes_only_matching_programs() {
    const UNLISTED: u64 = 0xDEAD_BEEF_CAFE_0010;
    let h_site = super::super::sites::first_table_hash();
    let h_alike = ALIKE[0];
    let p_w32 = cs_program(false, [64, 1, 1]);
    let p_own_off = cs_program(true, [32, 1, 1]);
    let p_own_on = cs_program(true, [64, 1, 1]);

    let d_rq0 = [0x11u8; 32];
    let d_al0 = [0x22u8; 32];
    let d_ob0 = [0x33u8; 32];
    let flip = |mut d: [u8; 32]| {
        d[0] ^= 1;
        d
    };
    let compute =
        |h, p: &crate::native::NativeProgram, hw32, rq: &[u8; 32], al: &[u8; 32], ob: &[u8; 32]| {
            rules_digest_with_scoped(h, Some(p), Rules::default(), hw32, rq, al, ob, None)
        };
    let baseline = [
        compute(h_site, &p_w32, true, &d_rq0, &d_al0, &d_ob0),
        compute(h_alike, &p_own_off, true, &d_rq0, &d_al0, &d_ob0),
        compute(UNLISTED, &p_own_on, true, &d_rq0, &d_al0, &d_ob0),
        compute(UNLISTED, &p_w32, true, &d_rq0, &d_al0, &d_ob0),
    ];

    let after_rq = [
        compute(h_site, &p_w32, true, &flip(d_rq0), &d_al0, &d_ob0),
        compute(h_alike, &p_own_off, true, &flip(d_rq0), &d_al0, &d_ob0),
        compute(UNLISTED, &p_own_on, true, &flip(d_rq0), &d_al0, &d_ob0),
        compute(UNLISTED, &p_w32, true, &flip(d_rq0), &d_al0, &d_ob0),
    ];
    assert_ne!(after_rq[0], baseline[0]);
    assert_eq!(after_rq[1..], baseline[1..]);

    let after_al = [
        compute(h_site, &p_w32, true, &d_rq0, &flip(d_al0), &d_ob0),
        compute(h_alike, &p_own_off, true, &d_rq0, &flip(d_al0), &d_ob0),
        compute(UNLISTED, &p_own_on, true, &d_rq0, &flip(d_al0), &d_ob0),
        compute(UNLISTED, &p_w32, true, &d_rq0, &flip(d_al0), &d_ob0),
    ];
    assert_ne!(after_al[1], baseline[1]);
    assert_eq!(after_al[0], baseline[0]);
    assert_eq!(after_al[2..], baseline[2..]);

    let after_ob = [
        compute(h_site, &p_w32, true, &d_rq0, &d_al0, &flip(d_ob0)),
        compute(h_alike, &p_own_off, true, &d_rq0, &d_al0, &flip(d_ob0)),
        compute(UNLISTED, &p_own_on, true, &d_rq0, &d_al0, &flip(d_ob0)),
        compute(UNLISTED, &p_w32, true, &d_rq0, &d_al0, &flip(d_ob0)),
    ];
    assert_ne!(after_ob[2], baseline[2]);
    assert_eq!(after_ob[..2], baseline[..2]);
    assert_eq!(after_ob[3], baseline[3]);

    let w64_base = compute(UNLISTED, &p_own_on, false, &d_rq0, &d_al0, &d_ob0);
    let w64_flip = compute(UNLISTED, &p_own_on, false, &d_rq0, &d_al0, &flip(d_ob0));
    assert_eq!(w64_flip, w64_base);
}

#[test]
fn digest_injective_over_tables() {
    let mut all_hashes: Vec<u64> = WHOLE
        .iter()
        .map(|e| e.0)
        .chain(OWN_BARRIERS.iter().map(|e| e.0))
        .chain(IDLE_LDS_READS.iter().copied())
        .chain(ALIKE.iter().copied())
        .chain(HALF_WAVE_LDS.iter().copied())
        .chain(BATCHED_LANE_READS.iter().copied())
        .chain(COUNTED_VIEWS.iter().copied())
        .chain(CHOSEN_SAMPLERS.iter().copied())
        .chain(ORDERED_VIEWS.iter().copied())
        .chain(EXCHANGED_ADDS.iter().copied())
        .chain(STRIPPED_GONE.iter().copied())
        .chain(ROUNDED_POINT_SAMPLES.iter().copied())
        .chain([0x9991e29feaa26e3e, 0x67353810417f6c19, 0x4e9b58cc637d9272])
        .chain(super::super::sites::table_hashes())
        .collect();
    all_hashes.sort_unstable();
    all_hashes.dedup();

    let site_digest = |h: u64| -> Option<[u8; 32]> {
        let mut f = Feed(blake3::Hasher::new());
        super::super::sites::feed(h, &mut f).then(|| *f.0.finalize().as_bytes())
    };
    let mut rows: Vec<(u64, [u8; 32])> = all_hashes
        .into_iter()
        .map(|h| (h, rules_digest(h, None, Rules::default(), false, None)))
        .collect();
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let (h1, d1) = rows[i];
            let (h2, d2) = rows[j];
            let eq_vals = rule_of(h1) == rule_of(h2)
                && lowering_of(h1) == lowering_of(h2)
                && idle_lds_reads_of(h1) == idle_lds_reads_of(h2)
                && stripped_gone_of(h1) == stripped_gone_of(h2)
                && site_digest(h1) == site_digest(h2);
            assert_eq!(
                d1 == d2,
                eq_vals,
                "digest equality mismatch for {h1:#018x} vs {h2:#018x}"
            );
        }
    }
}
