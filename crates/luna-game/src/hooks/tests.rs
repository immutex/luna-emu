use super::hookstable::*;
use super::*;

/// The early return's `je` is retargeted from the plain epilogue to the
/// unlocking exit, and nothing else about the instruction changes.
#[test]
fn the_audio_mix_early_return_goes_to_the_unlocking_exit() {
    for h in HOOKS {
        let Some(p) = h.audio_mix_unlock else {
            continue;
        };
        let next = p.rva as i64 + 6;
        let old = i32::from_le_bytes(p.bytes[2..].try_into().unwrap()) as i64;
        assert_eq!(p.bytes[..2], [0x0F, 0x84], "a je rel32");
        assert!(
            next + old > p.tail as i64,
            "the plain epilogue follows the unlocking exit"
        );
        let new = p.patched().expect("in reach");
        assert_eq!(new[..2], [0x0F, 0x84]);
        let rel = i32::from_le_bytes(new[2..].try_into().unwrap()) as i64;
        assert_eq!(next + rel, p.tail as i64);
    }
    let p = hooks(crate::RETAIL_BLAKE3)
        .and_then(|h| h.audio_mix_unlock)
        .expect("the build's entry");
    assert_eq!(p.patched(), Some([0x0F, 0x84, 0x32, 0x05, 0x00, 0x00]));
}

#[test]
fn spatial_audio_init_prologue_meets_detour_invariants() {
    for h in HOOKS {
        let Some(s) = h.spatial_audio_init else {
            continue;
        };
        assert!(
            (5..=19).contains(&s.init.entry.len()),
            "detour prologue length must be in 5..=19, got {}",
            s.init.entry.len()
        );
        assert!(
            s.init.rip_relative.is_empty(),
            "spatial_audio_init prologue must have no RIP-relative operands"
        );
        assert_ne!(s.force_stereo_rva, 0, "force_stereo_rva must be non-zero");
    }
    let s = hooks(crate::RETAIL_BLAKE3)
        .and_then(|h| h.spatial_audio_init)
        .expect("1.0.2.1 spatial_audio_init entry");
    assert_eq!(s.init.rva, 0x1E7_F580);
    assert_eq!(
        s.init.entry,
        &[
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53
        ]
    );
    assert_eq!(s.force_stereo_rva, 0x9AE_A534);
}

/// The turn limit is one `ja rel32` made nops of the same length: the way
/// of a slow turn, with nothing else in the function moved.
#[test]
fn the_turn_limit_is_a_ja_made_nops_of_its_length() {
    for h in HOOKS {
        let Some(l) = h.turn_limit else { continue };
        assert_eq!(l.old.len(), l.new.len());
        assert_eq!(l.old[..2], [0x0F, 0x87], "a ja rel32");
        assert!(l.new.iter().all(|&b| b == 0x90));
    }
    let l = hooks(crate::RETAIL_BLAKE3)
        .and_then(|h| h.turn_limit)
        .expect("1.0.2.1 turn_limit entry");
    assert_eq!(l.rva, 0x87_52D4);
    assert_eq!(l.old, [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00]);
}

#[test]
fn retail_render_phases_include_decoded_labels_in_sorted_order() {
    let phases = hooks(crate::RETAIL_BLAKE3)
        .and_then(|h| h.render_phases.as_ref())
        .expect("build 1.0.2.1 render phases");
    assert!(phases.names.contains(&(36, "sky and environment prepass")));
    assert!(phases.names.contains(&(67, "g-buffer, opaque")));
    assert!(
        phases
            .names
            .contains(&(78, "g-buffer, ray-tracing structures"))
    );
    for pair in phases.names.windows(2) {
        assert!(
            pair[0].0 < pair[1].0,
            "phase IDs must stay strictly sorted and unique"
        );
    }
}

// ---------------------------------------------------------- retail tables

/// A detoured function's invariants: a real entry (no zero RVA), a
/// displaced prologue a jump fits in (5..=19 bytes), and every
/// RIP-relative displacement whole inside that prologue.
fn check_function(name: &str, f: &Function) {
    assert_ne!(f.rva, 0, "{name}: rva is 0");
    assert!(
        (5..=19).contains(&f.entry.len()),
        "{name}: entry is {} bytes, not 5..=19",
        f.entry.len()
    );
    for &rip in f.rip_relative {
        assert!(
            rip + 4 <= f.entry.len(),
            "{name}: rip-relative disp32 at {rip} runs past the {}-byte entry",
            f.entry.len()
        );
    }
}

/// A rewritten load's invariants: both forms there, the same length.
fn check_load(name: &str, l: &Load) {
    assert_ne!(l.rva, 0, "{name}: rva is 0");
    assert!(
        !l.old.is_empty() && !l.new.is_empty(),
        "{name}: an empty form"
    );
    assert_eq!(l.old.len(), l.new.len(), "{name}: old/new lengths differ");
}

/// A direct call site's invariants: there, and a call (`0xE8`).
fn check_call_site(name: &str, c: &crate::mips::CallSite) {
    assert_ne!(c.rva, 0, "{name}: rva is 0");
    assert_eq!(c.bytes[0], 0xE8, "{name}: not a direct call");
}

/// Every `Function` of one `Hooks` entry, field by field: naming each
/// field here is what makes a rename fail to compile, and the count is
/// pinned by the retail test below.
fn hookstable_functions(h: &Hooks) -> Vec<(&'static str, Function)> {
    let mut out: Vec<(&'static str, Function)> = Vec::new();
    let mut push = |name: &'static str, f: Function| out.push((name, f));
    if let Some(fence) = h.fence_wait {
        push("fence_wait.wait", fence.wait);
    }
    if let Some(pieces) = h.pieces {
        push("pieces.create", pieces.create);
        push("pieces.lock", pieces.lock);
        push("pieces.graphics_root_view", pieces.graphics_root_view);
        push("pieces.compute_root_view", pieces.compute_root_view);
        push("pieces.bvh_geometry", pieces.bvh_geometry);
        push("pieces.uav_alias", pieces.uav_alias);
    }
    if let Some(streamed) = h.streamed {
        push("streamed.place", streamed.place);
        push("streamed.release", streamed.release);
        push("streamed.release_map", streamed.release_map);
        for (i, f) in streamed.vertex_copy_fills.iter().enumerate() {
            match i {
                0 => push("streamed.vertex_copy_fills[0]", *f),
                1 => push("streamed.vertex_copy_fills[1]", *f),
                2 => push("streamed.vertex_copy_fills[2]", *f),
                _ => unreachable!("vertex_copy_fills has 3 entries"),
            }
        }
    }
    if let Some(pager) = h.stream_pager {
        push("stream_pager.init", pager.init);
        push("stream_pager.alloc_map", pager.alloc_map);
        push("stream_pager.free_map", pager.free_map);
        push("stream_pager.span_encode", pager.span_encode);
        push("stream_pager.readback_dest", pager.readback_dest);
    }
    if let Some(phases) = h.render_phases {
        push("render_phases.invoke", phases.invoke);
    }
    if let Some(f) = h.render_phases_create {
        push("render_phases_create", f);
    }
    if let Some(f) = h.ingame_tick {
        push("ingame_tick", f);
    }
    if let Some(f) = h.post_frame_token {
        push("post_frame_token", f);
    }
    if let Some(tables) = h.global_tables {
        push("global_tables.binds[0]", tables.binds[0]);
        push("global_tables.binds[1]", tables.binds[1]);
    }
    if let Some(tables) = h.descriptor_tables {
        push("descriptor_tables.fills[0]", tables.fills[0]);
        push("descriptor_tables.fills[1]", tables.fills[1]);
    }
    if let Some(wcheap) = h.wcheap {
        push("wcheap.ring_lock", wcheap.ring_lock);
        push("wcheap.unlock", wcheap.unlock);
        push("wcheap.release", wcheap.release);
        push("wcheap.ring_fill", wcheap.ring_fill);
        push("wcheap.taken_rings[0]", wcheap.taken_rings[0]);
        push("wcheap.taken_rings[1]", wcheap.taken_rings[1]);
        push("wcheap.taken_rings[2]", wcheap.taken_rings[2]);
        push("wcheap.taken_rings[3]", wcheap.taken_rings[3]);
        push("wcheap.object_rings[0]", wcheap.object_rings[0]);
        push("wcheap.buffer_release", wcheap.buffer_release);
    }
    if let Some(upscaler) = h.upscaler_mode {
        push("upscaler_mode.pick", upscaler.pick);
        push("upscaler_mode.render_size", upscaler.render_size);
        push("upscaler_mode.reset_sizes", upscaler.reset_sizes);
        push("upscaler_mode.own_render_size", upscaler.own_render_size);
        push("upscaler_mode.own_resolve_size", upscaler.own_resolve_size);
    }
    if let Some(capacities) = h.capacities {
        push("capacities.wc_heap_alloc", capacities.wc_heap_alloc);
        push("capacities.wc_heap_free", capacities.wc_heap_free);
    }
    if let Some(range) = h.range_allocator {
        push("range_allocator.slot_ensure", range.slot_ensure);
    }
    if let Some(f) = h.bvh_alloc {
        push("bvh_alloc", f);
    }
    if let Some(f) = h.bvh_free {
        push("bvh_free", f);
    }
    if let Some(f) = h.view_pool_free {
        push("view_pool_free", f);
    }
    if let Some(f) = h.stream_band {
        push("stream_band", f);
    }
    if let Some(settings) = h.settings {
        push("settings.apply", settings.apply);
        push("settings.update", settings.update);
        push("settings.needs_update", settings.needs_update);
    }
    if let Some(copy_back) = h.copy_back {
        push("copy_back.view_init", copy_back.view_init);
        push("copy_back.views_setup", copy_back.views_setup);
        push("copy_back.target_create", copy_back.target_create);
        push("copy_back.targets_a_clear", copy_back.targets_a_clear);
        push("copy_back.copy_from_texture", copy_back.copy_from_texture);
        push("copy_back.free_copy_dest", copy_back.free_copy_dest);
        push("copy_back.query_item_create", copy_back.query_item_create);
        push("copy_back.region_sample", copy_back.region_sample);
        push("copy_back.set_b_sample", copy_back.set_b_sample);
        push("copy_back.set_a_sample", copy_back.set_a_sample);
    }
    if let Some(counts) = h.mip_counts {
        push("mip_counts.add_entry", counts.add_entry);
        push("mip_counts.eligible", counts.eligible);
        push("mip_counts.lower_caps", counts.lower_caps);
        push("mip_counts.expire", counts.expire);
        push("mip_counts.release", counts.release);
        push("mip_counts.record_init", counts.record_init);
        push("mip_counts.set_band", counts.set_band);
    }
    if let Some(video) = h.video_planes {
        push("video_planes.writeback", video.writeback);
    }
    if let Some(events) = h.heap_events {
        push("heap_events.writeback", events.writeback);
        push("heap_events.flip", events.flip);
        push("heap_events.enqueue_lists", events.enqueue_lists);
        push("heap_events.enqueue_batch", events.enqueue_batch);
        push("heap_events.discard_batch", events.discard_batch);
        push("heap_events.kick", events.kick);
        push("heap_events.kick_async", events.kick_async);
        push("heap_events.end_phase_submit", events.end_phase_submit);
        push("heap_events.material_create", events.material_create);
        push("heap_events.material_set_param", events.material_set_param);
        push(
            "heap_events.material_copy_param",
            events.material_copy_param,
        );
        push(
            "heap_events.material_set_texture",
            events.material_set_texture,
        );
        push(
            "heap_events.material_rebuild_textures",
            events.material_rebuild_textures,
        );
        push("heap_events.material_bind", events.material_bind);
        push("heap_events.hit_record", events.hit_record);
        push("heap_events.record_rebuild", events.record_rebuild);
        push("heap_events.drawpacket_build", events.drawpacket_build);
        push("heap_events.view_finish", events.view_finish);
    }
    if let Some(rain) = h.rain_height_range {
        push("rain_height_range.prepare", rain.prepare);
    }
    if let Some(speech) = h.speech {
        push("speech.line_play", speech.line_play);
        push("speech.prepare_sound", speech.prepare_sound);
        push("speech.prepare_with_dsp", speech.prepare_with_dsp);
    }
    if let Some(audio) = h.audio_mix_unlock {
        push("audio_mix_unlock.no_output", audio.no_output);
    }
    if let Some(spatial) = h.spatial_audio_init {
        push("spatial_audio_init.init", spatial.init);
    }
    if let Some(first_person) = h.first_person {
        push("first_person.select", first_person.select);
    }
    if let Some(population) = h.population {
        push("population.ped_desired_scale", population.ped_desired_scale);
        push("population.ped_density", population.ped_density);
        push(
            "population.ped_scenario_density",
            population.ped_scenario_density,
        );
        push("population.vehicle_density", population.vehicle_density);
        push(
            "population.vehicle_parked_density",
            population.vehicle_parked_density,
        );
    }
    out
}

/// Every rewritten load of one `Hooks` entry.
fn hookstable_loads(h: &Hooks) -> Vec<(&'static str, Load)> {
    let mut out = Vec::new();
    if let Some(pieces) = h.pieces {
        out.extend(pieces.loads.iter().map(|l| ("pieces.loads", *l)));
    }
    if let Some(range) = h.range_allocator {
        out.push(("range_allocator.is_free_node_head", range.is_free_node_head));
    }
    if let Some(turn) = h.turn_limit {
        out.push(("turn_limit", turn));
    }
    out
}

/// Every direct call site of one `Hooks` entry.
fn hookstable_call_sites(h: &Hooks) -> Vec<(&'static str, crate::mips::CallSite)> {
    let mut out = Vec::new();
    if let Some(copy_back) = h.copy_back {
        out.push(("copy_back.query_read", copy_back.query_read));
    }
    if let Some(rain) = h.rain_height_range {
        out.push(("rain_height_range.reads[0]", rain.reads[0]));
        out.push(("rain_height_range.reads[1]", rain.reads[1]));
    }
    out
}

#[test]
fn every_hookstable_function_and_load_meets_its_invariants() {
    for h in HOOKS {
        for (name, f) in hookstable_functions(h) {
            check_function(name, &f);
        }
        for (name, l) in hookstable_loads(h) {
            check_load(name, &l);
        }
        for (name, c) in hookstable_call_sites(h) {
            check_call_site(name, &c);
        }
    }
    let retail = hooks(crate::RETAIL_BLAKE3).expect("the retail entry");
    assert_eq!(
        hookstable_functions(retail).len(),
        99,
        "the retail hookstable function's count changed"
    );
    assert_eq!(
        hookstable_call_sites(retail).len(),
        3,
        "copy_back.query_read + rain_height_range.reads[2]"
    );
}

#[test]
fn every_mip_function_and_call_site_meets_its_invariants() {
    let mips = crate::mips::mips(crate::RETAIL_BLAKE3).expect("the retail mips");
    let functions: Vec<(&str, Function)> = vec![
        ("mips.residency_update", mips.residency_update),
        ("mips.release_levels", mips.release_levels),
        ("mips.release_ready", mips.release_ready),
        ("mips.drop_ready", mips.drop_ready),
        ("mips.swap_in", mips.swap_in),
        ("mips.slot_free_memory", mips.slot_free_memory),
        ("mips.gpu_address", mips.gpu_address),
        ("mips.write_view", mips.write_view),
        ("mips.rewrite_view", mips.rewrite_view),
        ("mips.readback_once", mips.readback_once),
        ("mips.init_loaded", mips.init_loaded),
        ("mips.release", mips.release),
        ("mips.bc_level0", mips.bc_level0),
        ("mips.wind_levels", mips.wind_levels),
        ("mips.rows_from_memory", mips.rows_from_memory),
    ];
    assert_eq!(functions.len(), 15, "15 named mip functions");
    for (name, f) in &functions {
        check_function(name, f);
    }
    assert_eq!(mips.fills.len(), 8, "8 view fills");
    for (i, fill) in mips.fills.iter().enumerate() {
        check_function(&format!("mips.fills[{i}]"), &fill.function);
    }
    check_call_site("mips.ramp_address", &mips.ramp_address);
    check_call_site("mips.ramp_layout", &mips.ramp_layout);
    // 15 named + 8 fills = 23 mip functions (pinned with the hookstable
    // count by `the_retail_tables_hold_122_functions`).
    assert_eq!(functions.len() + mips.fills.len(), 23);
}

#[test]
fn every_subrender_call_site_is_a_direct_call() {
    let s = crate::subrender::SUBRENDER;
    check_call_site("subrender.track_made", &s.track_made);
    check_call_site("subrender.async_queue.construct", &s.async_queue.construct);
    assert_eq!(s.built.len(), 18, "18 built-array call sites");
    for (i, built) in s.built.iter().enumerate() {
        check_call_site(&format!("subrender.built[{i}]"), &built.call);
    }
    // track_made + construct + 18 built = 20 call sites.
}

/// The build's element count of a table by its addressing, as
/// `apps/luna` `run::subrender::elements` counts them: six by slot (the
/// render thread's and five workers'), five by worker, thread or rank.
fn built_elements(by: crate::subrender::By) -> usize {
    match by {
        crate::subrender::By::Slot => 6,
        crate::subrender::By::Worker
        | crate::subrender::By::Thread
        | crate::subrender::By::Rank => 5,
    }
}

#[test]
fn subrender_table_rows_fit_and_do_not_overlap() {
    let s = crate::subrender::SUBRENDER;
    // Slack is `len - need`, `need` being the last row's end with every
    // built element in it. Three tables' slack is pinned exactly:
    // subrender_table.rs line 7 (0x87669C0, six 8-byte slot pointers in
    // 0x38 bytes: one pointer of slack), line 12 (0x75EAC00, three rows
    // of six 4-byte masks in 0x58 bytes: 8 bytes of slack), and line 21
    // (0x7658960, six slot bytes in 6 bytes: exact, no slack at all).
    // A stride or rows edit that eats a spare element, or pads the
    // exact-fit table, moves one of these and fails here.
    let pins: [(usize, usize); 3] = [(0x876_69C0, 8), (0x75E_AC00, 8), (0x765_8960, 0)];
    for t in s.tables {
        let built = built_elements(t.by);
        let need = |row: usize| row + built * t.stride;
        assert!(
            t.rows.windows(2).all(|w| w[0] < w[1]),
            "{:#x}: rows not increasing",
            t.rva
        );
        for w in t.rows.windows(2) {
            assert!(
                need(w[0]) <= w[1],
                "{:#x}: row {}'s elements run into row {}",
                t.rva,
                w[0],
                w[1]
            );
        }
        let last = *t.rows.last().expect("every table has a row");
        assert!(
            need(last) <= t.len,
            "{:#x}: row {last} + {}*{} exceeds len {:#x}",
            t.rva,
            built,
            t.stride,
            t.len
        );
        if let Some(&(_, slack)) = pins.iter().find(|&&(rva, _)| rva == t.rva) {
            assert_eq!(t.len - need(last), slack, "{:#x}: pinned slack", t.rva);
        }
    }
    for &(rva, _) in &pins {
        assert!(
            s.tables.iter().any(|t| t.rva == rva),
            "{rva:#x}: pinned table is gone"
        );
    }
}

#[test]
fn the_retail_tables_hold_122_functions() {
    let retail = hooks(crate::RETAIL_BLAKE3).expect("the retail entry");
    let mips = crate::mips::mips(crate::RETAIL_BLAKE3).expect("the retail mips");
    let total = hookstable_functions(retail).len() + 15 + mips.fills.len();
    assert_eq!(total, 122, "99 hookstable + 23 mips functions");
}
