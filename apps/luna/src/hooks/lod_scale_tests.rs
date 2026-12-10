use super::uipool::RETAIL_BUILD;

/// The two globals are where T0's sweep found every write and read of
/// them: the scale the LOD start-up resets and the metres the apply
/// makes of it.
#[test]
fn the_globals_are_where_the_title_keeps_them() {
    let r = luna_game::hooks::hooks(RETAIL_BUILD)
        .and_then(|h| h.lod_scale)
        .expect("the build's entry");
    assert_eq!(r.scale, 0x0a15_e200);
    assert_eq!(r.metres, 0x06b5_20b0);
}
