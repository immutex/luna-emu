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

/// Every [`UINT_BUFFER`] row names the same view, so tests may derive the view from
/// `UINT_BUFFER[0]` (`emit::buffer_tests` does).
#[test]
fn uint_buffer_rows_are_uniform() {
    assert!(!UINT_BUFFER.is_empty());
    for &(h, view) in UINT_BUFFER {
        assert_eq!(view, UINT_BUFFER[0].1, "{h:016x}");
        assert_eq!(lowering_of(h).uint_buffer, Some(view), "{h:016x}");
    }
    assert_eq!(lowering_of(0).uint_buffer, None);
}

#[test]
fn code_rules_are_well_formed() {
    let mut keys: Vec<(usize, u64)> = Vec::new();
    // Collected in the same `CODE` iteration: a fresh `CODE` evaluation is a
    // fresh const materialisation whose inner pointers need not match a
    // separately evaluated `DEFRAG_SCAN`.
    let mut defrag_ptrs: Vec<*const u32> = Vec::new();
    for r in CODE {
        if r.words == DEFRAG_SCAN {
            defrag_ptrs.push(r.words.as_ptr());
        }
        let at = || format!("{} {:#018x} {}..{}", r.len, r.fnv, r.from, r.to);
        assert!(r.from < r.to, "{}", at());
        assert_eq!(r.from % 4, 0, "{}", at());
        assert_eq!(r.to % 4, 0, "{}", at());
        assert!(r.to <= r.len, "{}", at());
        assert!(
            r.words.len() * 4 <= r.to - r.from,
            "{}: {} words in a {}-byte stretch",
            at(),
            r.words.len(),
            r.to - r.from
        );
        if !keys.contains(&(r.len, r.fnv)) {
            keys.push((r.len, r.fnv));
        }
    }
    assert_eq!(keys.len(), 26, "distinct (len, fnv) keys in CODE");
    for &(len, fnv) in &keys {
        let mut spans: Vec<(usize, usize)> = CODE
            .iter()
            .filter(|r| r.len == len && r.fnv == fnv)
            .map(|r| (r.from, r.to))
            .collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "overlapping stretches for ({len}, {fnv:#018x}): {spans:?}"
            );
        }
    }
    assert_eq!(defrag_ptrs.len(), 2, "DEFRAG_SCAN shared by exactly two rules");
    assert!(
        defrag_ptrs.windows(2).all(|w| w[0] == w[1]),
        "DEFRAG_SCAN rules share one pointer"
    );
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

/// The [`TABLE`] rules for `h`, or the default when no row names it.
fn table_rules_of(h: u64) -> Rules {
    TABLE
        .iter()
        .find(|row| row.0 == h)
        .map(|row| row.1)
        .unwrap_or_default()
}

#[test]
fn table_rules_digest_frozen() {
    const FROZEN: [&str; 11] = [
        "325b31aada34daceab29f873c0d055ce807cc9934fe1851f3c48cf8a2c52a762",
        "da95ad21749176d51f25b024eafdc596fcf267bc4df940295e8caeac7fd5a89c",
        "93cdf47a47c1ba637e73748fe369629310005cd6ddbdfa44b925feac9d69923d",
        "7fe5317026285d6470e13f08354e5de94277bf80940ab8902d923af791f3fd68",
        "6e3d3e434057a02ea41fcace1ed644791fa9cacf136d6d0e4e4f64f02437b852",
        "de69f5a0dc424055fe7bc9d2f6e443ed3c3a52c7a402d99dda6bdab0f5e501cf",
        "ff0fe4fabb3ece2b11cca4d24d9e985346ecad813a8f9ef13dcfdb8657c7c40d",
        "e64fe110d8e0585eb905f10ff59ae7e430959a5aaf22fe7cb75366a6e1560d51",
        "acd3b0003a8fcab3db46bf4b49e1fc3a07992d2123d8f61cfe5bfb59cb949590",
        "25b8094f3278ec8b3e32bb0baec6e09773b4eea482397cea2ec2befd1082a0ba",
        "73c7327ef046743467cda02da2108df776a49e90a381a13c681d3d29928fd7d8"
    ];
    assert_eq!(TABLE.len(), 11);
    for (row, want) in TABLE.iter().zip(FROZEN) {
        assert_ne!(row.1, Rules::default(), "{:016x}", row.0);
        let mut tags = Vec::new();
        let d = rules_digest(row.0, None, row.1, false, Some(&mut tags));
        assert!(tags.contains(&2), "{:016x}: tag 2 not fed: {tags:?}", row.0);
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, want, "{:016x}", row.0);
    }
}

#[test]
fn code_golden_digest() {
    // Frozen from the unmodified `CODE` table: for each distinct (len, fnv)
    // key in first-appearance order, the tag-1+tag-9 digest (field-for-field
    // as `rules_digest_with_scoped` feeds them), first for a wave64 host
    // (`host32 == false`), then for a wave32 host. Any CODE refactor must
    // reproduce these byte-identically (golden criterion for F3 helpers).
    const GOLDEN: [&str; 52] = [
        "97ea13e3e76ef57244f15889dc85fc95c35582364e587ed57e9928eea2f48bef",
        "64f0bfe29d13073cb90f47e8a45eac5a668de7e7e2604807bc47aeb926c3ac3d",
        "3210af33d8da95f2f94b28831ca902198995ff019d32fe0364fe1517a8a6a1ba",
        "052d92a4e24e055de35de67c001b62f36f2e6c46fb9212c517d995ae966d7ee2",
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000000",
        "84ba9b6ecb089425c9b1fff39ec98ff8ec93d586c9b4f58d224a8fd6f1e7b7bf",
        "b6e56f4d46af31cdc527def275f94814535fe1cbdc31c49f62e52fe48c428f7c",
        "c1e8ee7338d98e48c943d43c48bf37e17c482278fe5dda9a49e7df6047b16442",
        "deb9cdfb4fcaef30c301ea5e8911de4245da24acd1e18f280bc9cd878d6e3005",
        "4244a3ed1ebb2188cce494bb800b51357f917ccc4a44df33684009aeaaf07b7a",
        "6ab3ab645a673021d444f303b016fa19c654e35891a8606bd43e55007d090551",
        "eb3318faa32dd7fdfd638ef42c577cbf41d00c132c9af545ad6e230a7fafda55",
        "7873695350956bec87b8e48c0df5a39a92601387fa24650c66088b4c36cf2f4a",
        "4fe79cdc6003f9300a297c5337be809df4a83e21006c6abf02cd2d6b54f30c5b",
        "ce410c65245afd127ba2aa62aec63b32779f2fd75612f32af63fa2548d6bfb6a",
        "89fab1e390812034264355313219c36e11bdd6fe808029d61963652eb443a633",
        "bff901f1f74f79e6242c83a8dce6a84415cc20973012545c920dafca6c59c2d3",
        "752360c4ce8199ec8553ec1bafe83c62d5f4ebdc639e82d1665ff3713b72acbb",
        "d33f7ac88eb3c4d3baa992b84a68a99d71b6fa97bf4b783a757efb9ab2536fa7",
        "e0acfbb783238d6157447cc1b95d0ad58c58d15434a064b667c16ab1b452fa6a",
        "34a08dfe0f6b3857ee92290b6272924d9c311ac9a1503f608c1c889bad6ff6e4",
        "5052ca8db6c128cdf141fa8f2dab3bbcbd0f39e92664299a6578ab34d3c46dd2",
        "39e77ecba8d6aa58e9cef5da6b203c1448d9bb0f946033e832dd1b47ce48f86a",
        "9cdb1453ec40d167c42d96e2aa1cff9324f23f102be707d874610fd22069e480",
        "7c219911155e8b84183666056d9f2fc695ed4ea505eefc299bde08df4bd138ae",
        "97ea13e3e76ef57244f15889dc85fc95c35582364e587ed57e9928eea2f48bef",
        "64f0bfe29d13073cb90f47e8a45eac5a668de7e7e2604807bc47aeb926c3ac3d",
        "3210af33d8da95f2f94b28831ca902198995ff019d32fe0364fe1517a8a6a1ba",
        "052d92a4e24e055de35de67c001b62f36f2e6c46fb9212c517d995ae966d7ee2",
        "a6f8cb19066f56e2ee18f0e8b4f754aa9b961e1786d38b17f9c04a408f7c97fb",
        "694ae4fda08ed585f71eb36c870b79bb8ca690c19ff79e1fd6d39a1aebce3b38",
        "84ba9b6ecb089425c9b1fff39ec98ff8ec93d586c9b4f58d224a8fd6f1e7b7bf",
        "b6e56f4d46af31cdc527def275f94814535fe1cbdc31c49f62e52fe48c428f7c",
        "c1e8ee7338d98e48c943d43c48bf37e17c482278fe5dda9a49e7df6047b16442",
        "deb9cdfb4fcaef30c301ea5e8911de4245da24acd1e18f280bc9cd878d6e3005",
        "4244a3ed1ebb2188cce494bb800b51357f917ccc4a44df33684009aeaaf07b7a",
        "6ab3ab645a673021d444f303b016fa19c654e35891a8606bd43e55007d090551",
        "eb3318faa32dd7fdfd638ef42c577cbf41d00c132c9af545ad6e230a7fafda55",
        "7873695350956bec87b8e48c0df5a39a92601387fa24650c66088b4c36cf2f4a",
        "4fe79cdc6003f9300a297c5337be809df4a83e21006c6abf02cd2d6b54f30c5b",
        "ce410c65245afd127ba2aa62aec63b32779f2fd75612f32af63fa2548d6bfb6a",
        "89fab1e390812034264355313219c36e11bdd6fe808029d61963652eb443a633",
        "bff901f1f74f79e6242c83a8dce6a84415cc20973012545c920dafca6c59c2d3",
        "752360c4ce8199ec8553ec1bafe83c62d5f4ebdc639e82d1665ff3713b72acbb",
        "b929a89058142de4d1ff7cab95275f6c587d4337719430c9e37f080475cab982",
        "e0acfbb783238d6157447cc1b95d0ad58c58d15434a064b667c16ab1b452fa6a",
        "34a08dfe0f6b3857ee92290b6272924d9c311ac9a1503f608c1c889bad6ff6e4",
        "5052ca8db6c128cdf141fa8f2dab3bbcbd0f39e92664299a6578ab34d3c46dd2",
        "39e77ecba8d6aa58e9cef5da6b203c1448d9bb0f946033e832dd1b47ce48f86a",
        "9cdb1453ec40d167c42d96e2aa1cff9324f23f102be707d874610fd22069e480",
        "7c219911155e8b84183666056d9f2fc695ed4ea505eefc299bde08df4bd138ae"
    ];
    let mut keys: Vec<(usize, u64)> = Vec::new();
    for r in CODE {
        if !keys.contains(&(r.len, r.fnv)) {
            keys.push((r.len, r.fnv));
        }
    }
    assert_eq!(keys.len(), 26);
    let mut rows: Vec<String> = Vec::new();
    for host32 in [false, true] {
        for &(len, fnv) in &keys {
            let mut f = Feed(blake3::Hasher::new());
            let mut any = false;
            for rule in CODE
                .iter()
                .filter(|r| r.len == len && r.fnv == fnv && (r.every_host || host32))
            {
                f.u64(1);
                f.usize(rule.len);
                f.u64(rule.fnv);
                f.usize(rule.from);
                f.usize(rule.to);
                f.list(rule.words, |f, &w| f.u32(w));
                f.bool(rule.every_host);
                any = true;
            }
            if let Some(bytes) = LDS_BYTES
                .iter()
                .find(|e| e.0 == len && e.1 == fnv)
                .map(|e| e.2)
            {
                f.u64(9);
                f.u32(bytes);
                any = true;
            }
            rows.push(if any {
                f.0.finalize().as_bytes().iter().map(|b| format!("{b:02x}")).collect()
            } else {
                NO_RULES.iter().map(|b| format!("{b:02x}")).collect()
            });
        }
    }
    let want: Vec<String> = GOLDEN.iter().map(|s| s.to_string()).collect();
    assert_eq!(rows, want);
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
        .chain(UINT_BUFFER.iter().map(|e| e.0))
        .chain(super::super::sites::table_hashes())
        .collect();
    all_hashes.extend(TABLE.iter().map(|e| e.0));
    all_hashes.sort_unstable();
    all_hashes.dedup();

    let site_digest = |h: u64| -> Option<[u8; 32]> {
        let mut f = Feed(blake3::Hasher::new());
        super::super::sites::feed(h, &mut f).then(|| *f.0.finalize().as_bytes())
    };
    let rows: Vec<(u64, [u8; 32])> = all_hashes
        .into_iter()
        .map(|h| {
            (
                h,
                rules_digest(h, None, table_rules_of(h), false, None),
            )
        })
        .collect();
    for i in 0..rows.len() {
        for j in (i + 1)..rows.len() {
            let (h1, d1) = rows[i];
            let (h2, d2) = rows[j];
            let eq_vals = table_rules_of(h1) == table_rules_of(h2)
                && rule_of(h1) == rule_of(h2)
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

/// The `CODE` rules whose key's FNV is `fnv`, in table order: the typed form of the
/// text scrapers the reflection and shadow-atlas integration tests used to run over
/// `code.rs`.
fn code_rules_of(fnv: u64) -> Vec<&'static Code> {
    CODE.iter().filter(|r| r.fnv == fnv).collect()
}

/// The words of every `CODE` rule whose FNV is `fnv`, flattened in table order.
fn code_words_of(fnv: u64) -> Vec<u32> {
    let rules = code_rules_of(fnv);
    assert!(!rules.is_empty(), "no rule with fnv {fnv:016x}");
    rules
        .iter()
        .flat_map(|r| r.words.iter().copied())
        .collect()
}

// --- Ported from `tests/reflection_cache.rs` (its text scraper of `code.rs` /
// `lds_bytes.rs` replaced by the typed tables above; the assertions are unchanged).

const OPAQUE: u64 = 0x425f_4f8e_ab8c_7578; // 71883e40620a567a
const ALPHA: u64 = 0x4a91_3b36_d8c4_f41d; // 34992f2b65a789a5

/// `words` in SP3 syntax (both programs are of 64-lane waves).
fn rc_text(words: &[u32]) -> Vec<String> {
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes()); // s_endpgm, so the decoder ends there
    let insts = crate::gfx10::decode(&bytes).unwrap();
    insts[..insts.len() - 1]
        .iter()
        .map(|i| i.text(true))
        .collect()
}

/// The LDS `LDS_BYTES` gives the program whose code has `fnv`.
fn rc_lds_bytes(fnv: u64) -> u32 {
    LDS_BYTES
        .iter()
        .find(|e| e.1 == fnv)
        .unwrap_or_else(|| panic!("no LDS for fnv {fnv:016x}"))
        .2
}

#[test]
fn the_cache_has_sixteen_entries_a_column() {
    // 71883e40620a567a: the fill's (x, y) and entry, the position's store and the
    // test of three passes, then the reads (the pixel's own entry, a column's, and
    // the five positions).
    assert_eq!(
        rc_text(&code_words_of(OPAQUE)),
        [
            "v_and_b32 v11, 15, v7",
            "v_lshrrev_b32 v12, 4, v7",
            "v_lshl_add_u32 v11, v11, 4, v12",
            "ds_write_b32 v19, v12 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v7",
            "v_lshl_add_u32 v6, v12, 4, v11",
            "v_add_lshl_u32 v39, s12, v12, 4",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v43, v43 offset:3332",
            "ds_read_b32 v42, v42 offset:3332",
        ]
    );
    // The words they replace: the title's 8 entries a column, positions at 4, one pass.
    assert_eq!(
        rc_text(&[
            0x3616_0E87,
            0x2C18_0E83,
            0xD746_000B,
            0x0431_070B,
            0xD834_0004,
            0x0000_0C13,
            0x7DA8_0EFF,
            0xFFFF_FFC0,
        ]),
        [
            "v_and_b32 v11, 7, v7",
            "v_lshrrev_b32 v12, 3, v7",
            "v_lshl_add_u32 v11, v11, 3, v12",
            "ds_write_b32 v19, v12 offset:4",
            "v_cmpx_gt_u32 exec, lit(0xffffffc0), v7",
        ]
    );
    // 34992f2b65a789a5: the same, with its nine `<< 3` of an x.
    assert_eq!(
        rc_text(&code_words_of(ALPHA)),
        [
            "v_and_b32 v14, 15, v6",
            "v_lshrrev_b32 v15, 4, v6",
            "v_lshl_add_u32 v14, v14, 4, v15",
            "ds_write_b32 v21, v15 offset:3332",
            "v_cmpx_le_u32 exec, lit(0x00000080), v6",
            "v_lshl_add_u32 v9, v7, 4, v8",
            "v_add_lshl_u32 v27, v27, v7, 4",
            "ds_read_b32 v30, v30 offset:3332",
            "v_lshl_add_u32 v30, v27, 4, v8",
            "ds_read_b32 v30, v30 offset:3332",
            "v_add_lshl_u32 v28, v28, v7, 4",
            "ds_read_b32 v30, v30 offset:3332",
            "v_lshlrev_b32 v26, 4, v23",
            "v_lshlrev_b32 v25, 4, v24",
            "v_lshlrev_b32 v31, 4, v31",
            "ds_read_b32 v27, v27 offset:3332",
            "v_lshlrev_b32 v31, 4, v31",
            "ds_read_b32 v27, v27 offset:3332",
        ]
    );
}

/// The positions start behind the colours of entries 0..255 (three dwords each from
/// byte 260, which the rules leave where they are) and end inside the program's LDS.
#[test]
fn the_cache_fits_its_lds() {
    for fnv in [OPAQUE, ALPHA] {
        let offsets: Vec<u32> = rc_text(&code_words_of(fnv))
            .iter()
            .filter(|t| t.starts_with("ds_"))
            .map(|t| t.rsplit("offset:").next().unwrap().parse().unwrap())
            .collect();
        let positions = offsets[0];
        assert_eq!(
            offsets.len(),
            6,
            "{fnv:016x}: one store and five reads of a position"
        );
        assert!(
            offsets.iter().all(|&o| o == positions),
            "{fnv:016x}: {offsets:?}"
        );
        assert!(
            positions.is_multiple_of(4) && positions >= 260 + 12 * 256,
            "{fnv:016x}: positions at {positions}"
        );
        assert!(
            positions + 4 * 256 <= rc_lds_bytes(fnv),
            "{fnv:016x}: {} bytes of LDS",
            rc_lds_bytes(fnv)
        );
    }
}

// --- Ported from `tests/reflection_filter.rs` (its text scraper of `code.rs`
// replaced by `code_rules_of` over `CODE` below; the interpreter (`Lane`,
// `coordinates`) and the assertions are unchanged).

const STD: u64 = 0x5760_82ff_a6c8_171c; // 63381c3250b287fa
const FULL: u64 = 0x0af3_8db4_05c5_9ec3; // ff6fdf23ce0b9048

/// The rules of `CODE` whose `fnv` is `fnv`, in table order: where each starts in
/// the program and its words.
fn rf_rules_of(fnv: u64) -> Vec<(usize, Vec<u32>)> {
    let rules = code_rules_of(fnv);
    assert!(!rules.is_empty(), "no rule with fnv {fnv:016x}");
    rules
        .iter()
        .map(|r| (r.from, r.words.to_vec()))
        .collect()
}

/// Whether a rule is one of the stores': it names `s90`.
fn of_the_stores(words: &[u32]) -> bool {
    rf_text(words).iter().any(|t| t.contains("s90"))
}

/// The words of the rules of the stores (`s90`), in table order.
fn rule_words(fnv: u64) -> Vec<u32> {
    rf_rules_of(fnv)
        .into_iter()
        .filter(|(_, w)| of_the_stores(w))
        .flat_map(|(_, w)| w)
        .collect()
}

/// The rules of the tiles: where each starts, and its instructions ([`text_at`]).
fn tile_rules(fnv: u64) -> Vec<(usize, Vec<String>)> {
    rf_rules_of(fnv)
        .into_iter()
        .filter(|(_, w)| !of_the_stores(w))
        .map(|(at, w)| (at, text_at(at, &w)))
        .collect()
}

/// `words` in SP3 syntax (both programs are of 64-lane waves).
fn rf_text(words: &[u32]) -> Vec<String> {
    text_at(0, words)
}

/// `words`, which start at `at` in their program, in SP3 syntax, with a branch as its
/// name and its target's place in the program (`s_branch 0xc0`): a branch's word holds
/// the distance in words from the instruction after it.
fn text_at(at: usize, words: &[u32]) -> Vec<String> {
    const S_NOP: u32 = 0xBF80_0000;
    let own = |w: u32| matches!(w >> 16, 0xBF81 | 0xBF82 | 0xBF84 | 0xBF85);
    // None of these rules' words is an instruction's second: each is decoded alone.
    let plain: Vec<u32> = words
        .iter()
        .map(|&w| if own(w) { S_NOP } else { w })
        .collect();
    let mut bytes: Vec<u8> = plain.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes()); // s_endpgm, so the decoder ends there
    let insts = crate::gfx10::decode(&bytes).unwrap();
    let mut out: Vec<String> = insts[..insts.len() - 1]
        .iter()
        .map(|i| i.text(true))
        .collect();
    // A word of the decoder's own text for each word that is an instruction of its own;
    // a two-word instruction (the stores' rules have them) is one line, and none of
    // those rules has a branch.
    if words.iter().any(|&w| own(w)) {
        assert_eq!(
            out.len(),
            words.len(),
            "a branch among instructions of two words"
        );
        for (k, &w) in words.iter().enumerate().filter(|(_, w)| own(**w)) {
            let to = (at + 4 * k + 4).wrapping_add_signed(4 * isize::from(w as u16 as i16));
            out[k] = match w >> 16 {
                0xBF81 => "s_endpgm".to_owned(),
                0xBF82 => format!("s_branch {to:#x}"),
                0xBF84 => format!("s_cbranch_scc0 {to:#x}"),
                _ => format!("s_cbranch_scc1 {to:#x}"),
            };
        }
    }
    out
}

/// What the rules' coordinate instructions give a texel `(v0, v1)` when `s90` is
/// `s`: the destination register and its value, in the rules' order. (The only
/// instructions of the rules besides the one that makes `s90`.)
fn coordinates(rule: &[String], s: u32, v0: u32, v1: u32) -> Vec<(String, u32)> {
    let value = |op: &str| match op {
        "v0" => v0,
        "v1" => v1,
        "s90" => s,
        _ => panic!("operand {op}"),
    };
    rule.iter()
        .filter(|t| !t.starts_with("s_sub_i32"))
        .map(|t| {
            let (name, ops) = t.split_once(' ').unwrap();
            let ops: Vec<&str> = ops.split(", ").collect();
            let r = match name {
                // dst = (a << b) | c
                "v_lshl_or_b32" => (value(ops[1]) << value(ops[2])) | value(ops[3]),
                // dst = b << a
                "v_lshlrev_b32" => value(ops[2]) << value(ops[1]),
                _ => panic!("instruction {t}"),
            };
            (ops[0].to_owned(), r)
        })
        .collect()
}

#[test]
fn the_stores_shift_by_s90() {
    // 63381c3250b287fa: `s90`, then the coordinates of the four stores, each y then
    // x: the pixels (0, 1), (1, 1), (1, 0) and (0, 0) of the texel.
    assert_eq!(
        rf_text(&rule_words(STD)),
        [
            "s_sub_i32 s90, 2, s6",
            "v_lshl_or_b32 v8, v1, s90, s90",
            "v_lshlrev_b32 v7, s90, v0",
            "v_lshl_or_b32 v3, v1, s90, s90",
            "v_lshl_or_b32 v2, v0, s90, s90",
            "v_lshlrev_b32 v3, s90, v1",
            "v_lshl_or_b32 v2, v0, s90, s90",
            "v_lshlrev_b32 v3, s90, v1",
            "v_lshlrev_b32 v2, s90, v0",
        ]
    );
    // The words they replace: a wait, and the title's shifts by 1.
    assert_eq!(
        rf_text(&[
            0xBF8C_3F70,
            0xD76F_0008,
            0x0205_0301,
            0x340E_0081,
            0xD76F_0003,
            0x0205_0301,
            0xD76F_0002,
            0x0205_0300,
            0x3406_0281,
            0xD76F_0002,
            0x0205_0300,
            0x3406_0281,
            0x3404_0081,
        ]),
        [
            "s_waitcnt vmcnt(0)",
            "v_lshl_or_b32 v8, v1, 1, 1",
            "v_lshlrev_b32 v7, 1, v0",
            "v_lshl_or_b32 v3, v1, 1, 1",
            "v_lshl_or_b32 v2, v0, 1, 1",
            "v_lshlrev_b32 v3, 1, v1",
            "v_lshl_or_b32 v2, v0, 1, 1",
            "v_lshlrev_b32 v3, 1, v1",
            "v_lshlrev_b32 v2, 1, v0",
        ]
    );
    // ff6fdf23ce0b9048: the same, with its first store's registers.
    assert_eq!(
        rf_text(&rule_words(FULL)),
        [
            "s_sub_i32 s90, 2, s6",
            "v_lshl_or_b32 v12, v1, s90, s90",
            "v_lshlrev_b32 v11, s90, v0",
            "v_lshl_or_b32 v3, v1, s90, s90",
            "v_lshl_or_b32 v2, v0, s90, s90",
            "v_lshlrev_b32 v3, s90, v1",
            "v_lshl_or_b32 v2, v0, s90, s90",
            "v_lshlrev_b32 v3, s90, v1",
            "v_lshlrev_b32 v2, s90, v0",
        ]
    );
}

/// With `s90` = 1 (half resolution: `s6` is 1) the four stores are at the texel's four
/// pixels, as in the title's code; with `s90` = 0 (full: `s6` is 2) all four are at the
/// texel.
#[test]
fn a_texel_is_stored_at_its_pixels() {
    for fnv in [STD, FULL] {
        let rule = rf_text(&rule_words(fnv));
        for (x, y) in [(0, 0), (1, 0), (257, 129), (1327, 551), (2655, 1103)] {
            let pairs = |s| -> Vec<(u32, u32)> {
                let c = coordinates(&rule, s, x, y);
                assert_eq!(c.len(), 8, "{fnv:016x}: four stores' coordinates");
                // A store's y, then its x: (x, y).
                c.chunks(2)
                    .map(|p| {
                        assert!(
                            ["v8", "v12", "v3"].contains(&p[0].0.as_str()),
                            "{fnv:016x}: y in {p:?}"
                        );
                        assert!(
                            ["v7", "v11", "v2"].contains(&p[1].0.as_str()),
                            "{fnv:016x}: x in {p:?}"
                        );
                        (p[1].1, p[0].1)
                    })
                    .collect()
            };
            assert_eq!(
                pairs(1),
                [
                    (2 * x, 2 * y + 1),
                    (2 * x + 1, 2 * y + 1),
                    (2 * x + 1, 2 * y),
                    (2 * x, 2 * y)
                ],
                "{fnv:016x}: half resolution"
            );
            assert_eq!(pairs(0), [(x, y); 4], "{fnv:016x}: full resolution");
        }
    }
}

/// The tiles' rules, as instructions: the head that keeps what a pass needs, the tile
/// and the passes with what follows a pass, the group in the tile and the corner in
/// texels, and the program's two ends.
#[test]
fn a_group_is_a_tile_and_four_passes() {
    for (fnv, table, early, last) in [(STD, 64, 0x29c, 0x14dc), (FULL, 76, 0x2a8, 0x376c)] {
        let rules = tile_rules(fnv);
        let at: Vec<usize> = rules.iter().map(|r| r.0).collect();
        assert_eq!(at, [0x0, 0x64, 0xf0, early, last], "{fnv:016x}");
        assert_eq!(
            rules[0].1,
            [
                format!("s_mov_b32 s{table}, s5").as_str(),
                "s_mov_b32 s5, 0",
                format!("s_mov_b32 s{}, 0", table + 1).as_str(),
                "s_mov_b32 s96, s4",
                "s_mov_b64 s[94:95], exec",
                "s_mov_b32 s92, s10",
                "s_mov_b32 s91, 0",
            ],
            "{fnv:016x}"
        );
        assert_eq!(
            rules[1].1,
            [
                "s_mul_i32 s93, s6, s6",
                "s_mov_b32 s9, s92",
                "s_branch 0xc0",
                "s_add_i32 s91, s91, 1",
                "s_cmp_lt_u32 s91, s93",
                "s_cbranch_scc0 0x94",
                "s_mov_b64 exec, s[94:95]",
                "v_and_b32 v0, 7, v0",
                "v_and_b32 v1, 7, v1",
                "s_mov_b32 s4, s96",
                "s_mov_b32 s5, 0",
                "s_branch 0x28",
                "s_endpgm",
            ],
            "{fnv:016x}"
        );
        // The program's end is the word at 0x94 and what follows a pass starts at 0x70.
        assert_eq!(rules[1].0 + 4 * 12, 0x94, "{fnv:016x}");
        assert_eq!(rules[1].0 + 4 * 3, 0x70, "{fnv:016x}");
        assert_eq!(
            rules[2].1,
            [
                "s_mov_b32 s0, s91",
                "s_add_i32 s6, s6, -1",
                "s_lshl_b32 s3, s3, s6",
                "s_lshl_b32 s2, s2, s6"
            ],
            "{fnv:016x}"
        );
        assert_eq!(rules[3].1, ["s_branch 0x70"], "{fnv:016x}");
        assert_eq!(rules[4].1, ["s_branch 0x70"], "{fnv:016x}");
    }
    // What the rules replace, where it is not `s_nop` or an end: the title's head of
    // SpatialFilter_Std from 0x1c (SpatialFilter's has `s76`, `s77` for `s64`, `s65`), its
    // division of the group's number by `s6 * s6`, and the remainder's last step with `s6 - 1`.
    assert_eq!(
        rf_text(&[0xBEC0_0305, 0xBE85_0380, 0xBEC1_0380]),
        ["s_mov_b32 s64, s5", "s_mov_b32 s5, 0", "s_mov_b32 s65, 0"]
    );
    assert_eq!(
        rf_text(&[
            0x9307_0606,
            0x7E04_0C07,
            0x8189_0780,
            0x7E04_5702,
            0x0E04_04FF,
            0x4F7F_FFFE,
            0x7E04_0F02,
            0x7E10_0502,
            0x9309_0809,
            0x9A89_0908,
            0x8108_0908,
            0x9A89_080A,
            0x9308_0709,
            0x8188_080A,
            0x810A_8109,
            0xBF0B_0807,
            0x8509_090A,
            0x818A_0708,
            0xBF0B_0807,
            0x8508_080A,
            0x810A_8109,
            0xBF0B_0807,
            0x8509_090A,
        ]),
        [
            "s_mul_i32 s7, s6, s6",
            "v_cvt_f32_u32 v2, s7",
            "s_sub_i32 s9, 0, s7",
            "v_rcp_iflag_f32 v2, v2",
            "v_mul_legacy_f32 v2, lit(0x4f7ffffe), v2",
            "v_cvt_u32_f32 v2, v2",
            "v_readfirstlane_b32 s8, v2",
            "s_mul_i32 s9, s9, s8",
            "s_mul_hi_u32 s9, s8, s9",
            "s_add_i32 s8, s8, s9",
            "s_mul_hi_u32 s9, s10, s8",
            "s_mul_i32 s8, s9, s7",
            "s_sub_i32 s8, s10, s8",
            "s_add_i32 s10, s9, 1",
            "s_cmp_le_u32 s7, s8",
            "s_cselect_b32 s9, s10, s9",
            "s_sub_i32 s10, s8, s7",
            "s_cmp_le_u32 s7, s8",
            "s_cselect_b32 s8, s10, s8",
            "s_add_i32 s10, s9, 1",
            "s_cmp_le_u32 s7, s8",
            "s_cselect_b32 s9, s10, s9",
        ]
    );
    assert_eq!(
        rf_text(&[0x8180_0708, 0xBF0B_0807, 0x8500_0800, 0x8106_C106]),
        [
            "s_sub_i32 s0, s8, s7",
            "s_cmp_le_u32 s7, s8",
            "s_cselect_b32 s0, s0, s8",
            "s_add_i32 s6, s6, -1"
        ]
    );
}

/// The registers of a wave as a pass's scalar code and one thread's `v0`, `v1`, `v3` see
/// them, and the few instructions of the rules and of the title's code after them.
#[derive(Default)]
struct Lane {
    r: std::collections::HashMap<String, u32>,
    scc: bool,
}

impl Lane {
    fn get(&self, op: &str) -> u32 {
        match op.parse::<i64>() {
            Ok(n) => n as u32,
            Err(_) => *self
                .r
                .get(op)
                .unwrap_or_else(|| panic!("{op} read before it is written")),
        }
    }

    fn run(&mut self, text: &str) {
        let (name, ops) = text.split_once(' ').unwrap();
        let ops: Vec<&str> = ops.split(", ").collect();
        if name == "s_mov_b64" {
            // The masks: nothing of a lane's own.
            return;
        }
        let (a, b) = (
            ops.get(1).map(|o| self.get(o)),
            ops.get(2).map(|o| self.get(o)),
        );
        let value = match name {
            "s_mov_b32" => a.unwrap(),
            "s_mul_i32" => a.unwrap().wrapping_mul(b.unwrap()),
            "s_add_i32" | "v_add_nc_u32" => a.unwrap().wrapping_add(b.unwrap()),
            "s_lshl_b32" => a.unwrap() << b.unwrap(),
            "s_and_b32" | "v_and_b32" => a.unwrap() & b.unwrap(),
            // dst = b << a, dst = b >> a
            "v_lshlrev_b32" => b.unwrap() << a.unwrap(),
            "v_lshrrev_b32" => b.unwrap() >> a.unwrap(),
            "s_cmp_lt_u32" => {
                self.scc = self.get(ops[0]) < a.unwrap();
                return;
            }
            _ => panic!("instruction {text}"),
        };
        self.r.insert(ops[0].to_owned(), value);
    }
}

/// A group of the title's dispatch filters its tile, the one the list names at the
/// group's number: at half resolution in one pass, the 8 x 8 texels at the list's
/// corner; at full resolution in four, the 16 x 16 texels at twice it, each once.
#[test]
fn a_group_filters_its_tile() {
    // The title's code between the rules and the texel, SpatialFilter_Std's 0x100-0x124
    // without the conversion at 0x120 (SpatialFilter's is the same): `v3` is 1 at full
    // resolution and 0 at half (0xe0-0xe8), `s3, s2` the tile's corner from the list
    // (0xd4, 0xdc).
    let title = rf_text(&[
        0xD516_0003,
        0x0000_0103,
        0x8701_0600,
        0x8F01_8301,
        0x3406_0683,
        0x8101_0301,
        0x4A00_0001,
        0x4A06_0602,
        0x4A02_0303,
    ]);
    assert_eq!(
        title,
        [
            "v_lshrrev_b32 v3, v3, s0",
            "s_and_b32 s1, s0, s6",
            "s_lshl_b32 s1, s1, 3",
            "v_lshlrev_b32 v3, 3, v3",
            "s_add_i32 s1, s1, s3",
            "v_add_nc_u32 v0, s1, v0",
            "v_add_nc_u32 v3, s2, v3",
            "v_add_nc_u32 v1, v3, v1",
        ]
    );
    for fnv in [STD, FULL] {
        let rules = tile_rules(fnv);
        let (head, tile, corner) = (&rules[0].1, &rules[1].1, &rules[2].1);
        for (s6, group, (x, y)) in [
            (1u32, 7u32, (40u32, 16u32)),
            (2, 7, (40, 16)),
            (2, 0, (0, 0)),
            (2, 11_453, (1320, 544)),
        ] {
            let mut texels = Vec::new();
            for thread in 0..64u32 {
                let mut lane = Lane::default();
                for (reg, value) in [
                    ("s4", 0x1000),
                    ("s5", 0x2000),
                    ("s10", group),
                    ("v0", thread & 7),
                    ("v1", thread >> 3),
                ] {
                    lane.r.insert(reg.to_owned(), value);
                }
                head.iter().for_each(|t| lane.run(t));
                let mut passes = 0;
                loop {
                    // 0x28-0x60, the title's: `s6`.
                    lane.r.insert("s6".to_owned(), s6);
                    lane.run(&tile[0]);
                    lane.run(&tile[1]);
                    assert_eq!(tile[2], "s_branch 0xc0");
                    // 0xc0-0xec, the title's: the list's entry at `s9`, and `v3`.
                    assert_eq!(
                        lane.get("s9"),
                        group,
                        "{fnv:016x}: the list's entry is the group's"
                    );
                    for (reg, value) in [("s3", x), ("s2", y), ("v3", s6 - 1)] {
                        lane.r.insert(reg.to_owned(), value);
                    }
                    corner.iter().chain(&title).for_each(|t| lane.run(t));
                    texels.push((lane.get("v0"), lane.get("v1")));
                    passes += 1;
                    // The body loads over `s4`, `s5` and the group's number.
                    for reg in ["s4", "s5", "s10"] {
                        lane.r.insert(reg.to_owned(), 0xDEAD_BEEF);
                    }
                    // The program's end: 0x70.
                    lane.run(&tile[3]);
                    lane.run(&tile[4]);
                    assert_eq!(tile[5], "s_cbranch_scc0 0x94");
                    if !lane.scc {
                        assert_eq!(tile[12], "s_endpgm");
                        break;
                    }
                    tile[6..11].iter().for_each(|t| lane.run(t));
                    assert_eq!(tile[11], "s_branch 0x28");
                    assert_eq!(
                        (lane.get("v0"), lane.get("v1")),
                        (thread & 7, thread >> 3),
                        "{fnv:016x}: the thread again"
                    );
                    assert_eq!(
                        (lane.get("s4"), lane.get("s5")),
                        (0x1000, 0),
                        "{fnv:016x}: the head's"
                    );
                }
                assert_eq!(passes, s6 * s6, "{fnv:016x}: passes");
            }
            let side = 8 * s6;
            let (x0, y0) = (x << (s6 - 1), y << (s6 - 1));
            let mut want: Vec<(u32, u32)> = (0..side)
                .flat_map(|j| (0..side).map(move |i| (x0 + i, y0 + j)))
                .collect();
            want.sort_unstable();
            texels.sort_unstable();
            assert_eq!(
                texels, want,
                "{fnv:016x}: s6 {s6}, group {group}, corner ({x}, {y})"
            );
        }
    }
}

// --- Ported from `tests/shadow_atlas.rs` (its `code.rs` text scraper replaced by
// `code_words_of`; the HLSL replacement test stays in `tests/shadow_atlas.rs`).

/// `words` in SP3 syntax, as the shadow-atlas test read them.
fn sa_text(words: &[u32]) -> Vec<String> {
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xBF81_0000u32.to_le_bytes()); // s_endpgm, so the decoder ends there
    let insts = crate::gfx10::decode(&bytes).unwrap();
    insts[..insts.len() - 1]
        .iter()
        .map(|i| i.text(false))
        .collect()
}

#[test]
fn translated_writers_keep_the_visibility_in_the_high_bits() {
    // e6ac855a4cddb16d (ScreenSpaceOnlyCheckerboard) shifts the value it
    // stores with class 0 and puts the value above the class in the one it
    // encodes.
    assert_eq!(
        sa_text(&code_words_of(0x342a_9848_c7dc_1377)),
        [
            "s_and_b32 s39, s80, exec_lo",
            "s_mov_b32 s36, exec_lo",
            "v_fma_f32 v9, lit(0x427c0000), v9, 0.5",
            "v_cvt_u32_f32 v5, v9",
            "v_lshlrev_b32 v5, 2, v5",
            "v_lshl_or_b32 v6, v6, 2, v7",
        ]
    );
    // The Checkerboard rule merges two `s_and_b32`: the title's words it
    // replaces decode as s0 = s80 & exec_lo, s36 = exec_lo, s39 = exec_lo & s0,
    // so s39 (and SCC, s39 != 0) is s80 & exec_lo, what the merged one computes.
    assert_eq!(
        sa_text(&[0x8700_7E50, 0xBEA4_037E, 0x8727_007E]),
        [
            "s_and_b32 s0, s80, exec_lo",
            "s_mov_b32 s36, exec_lo",
            "s_and_b32 s39, exec_lo, s0",
        ]
    );
    // eb9a057a81d18c42 (ScreenSpaceOnlyFullRes) shifts the value it stores
    // with class 0, with the exec save it drops read from the one it keeps.
    assert_eq!(
        sa_text(&code_words_of(0x40c3_10aa_bce1_82f4)),
        [
            "s_mov_b64 s[36:37], exec",
            "v_fma_f32 v5, lit(0x427c0000), v5, 0.5",
            "v_cvt_u32_f32 v5, v5",
            "v_lshlrev_b32 v5, 2, v5",
            "s_mov_b64 exec, s[36:37]",
        ]
    );
}
