use super::held::*;
use super::hosted::*;
use super::linger::*;
use super::*;

use super::{READ, with_runs};

#[test]
fn with_runs_shrinks_oversized_tls_read_buffer() {
    let (len, _) = with_runs(0, 5 << 20, &[], super::Reader::Thread, |buf| buf.len());
    assert_eq!(len, 5 << 20);
    READ.with(|read| assert!(read.borrow().capacity() <= (4 << 20)));

    let (small_len, _) = with_runs(0, 1024, &[], super::Reader::Thread, |buf| buf.len());
    assert_eq!(small_len, 1024);
    READ.with(|read| {
        let cap = read.borrow().capacity();
        assert!((1024..=(4 << 20)).contains(&cap), "unexpected cap {cap}");
    });
}

// ---------------------------------------------------------------------------
// Scenario tests: a slot freed while held, a release while lingering, and
// the drain-vs-event makings judged by `same_texture` / `same_but_place`.
// Pure comparisons over fabricated descriptions; the freed/linger checks
// use handles no other test names and clean up after themselves.

fn desc_key(levels: u32) -> [u32; 14] {
    let mut k = [0u32; 14];
    k[7] = (levels << 16) | 1;
    k
}

fn view16(dim: u32, first_mip: u32) -> [u32; 16] {
    let mut v = [0u32; 16];
    v[1] = dim;
    v[4] = first_mip;
    v
}

fn view10(dim: u32, first_mip: u32) -> [u32; 10] {
    let mut v = [0u32; 10];
    v[1] = dim;
    v[4] = first_mip;
    v
}

#[test]
fn same_texture_after_a_level_rewrite_only() {
    let key = desc_key(4);
    // Same description, the first shown level moved (a mip swap-in's
    // rewrite): the slot's texture is the same.
    assert!(same_texture(&key, &view10(4, 0), &key, &view16(4, 2)));
    // Same description and same first level: not a rewrite, not "same".
    assert!(!same_texture(&key, &view10(4, 0), &key, &view16(4, 0)));
    // A different dimension is another texture.
    assert!(!same_texture(&key, &view10(4, 0), &key, &view16(5, 2)));
    // 1D views are never compared.
    assert!(!same_texture(&key, &view10(1, 0), &key, &view16(1, 1)));
    // Array views: a different first slice is another texture.
    let mut a = view10(5, 0);
    let mut b = view16(5, 1);
    a[6] = 1;
    b[6] = 2;
    assert!(!same_texture(&key, &a, &key, &b));
    b[6] = 1;
    assert!(same_texture(&key, &a, &key, &b));
}

#[test]
fn same_texture_across_a_level_count_change_needs_the_shifted_size() {
    // 256x256 with 4 levels rewritten at 2 levels: 64x64 (shift 2).
    let mut big_key = desc_key(4);
    big_key[4] = 256;
    big_key[6] = 256;
    let mut small_key = desc_key(2);
    small_key[4] = 64;
    small_key[6] = 64;
    assert!(same_texture(
        &big_key,
        &view10(4, 0),
        &small_key,
        &view16(4, 0)
    ));
    // Width not the shifted one: another texture (a slot freed and given
    // to a different texture of a different size must not be held).
    let mut wrong = small_key;
    wrong[4] = 128;
    assert!(!same_texture(
        &big_key,
        &view10(4, 0),
        &wrong,
        &view16(4, 0)
    ));
    // A format-word change in the compared words: another texture.
    let mut fmt = big_key;
    fmt[0] = 99;
    assert!(!same_texture(
        &fmt,
        &view10(4, 0),
        &small_key,
        &view16(4, 0)
    ));
}

#[test]
fn same_but_place_needs_the_same_key_and_first_level() {
    let key = desc_key(4);
    // Same key and first level, at another place: the same texture.
    assert!(same_but_place(&key, &view10(4, 1), &key, &view16(4, 1)));
    // The first level moved: a level rewrite, not a move.
    assert!(!same_but_place(&key, &view10(4, 1), &key, &view16(4, 2)));
    // Another key (another residency's description): not the same place's.
    assert!(!same_but_place(
        &key,
        &view10(4, 1),
        &desc_key(2),
        &view16(4, 1)
    ));
    // Cube-array slice changed: another view.
    let mut a = view10(10, 0);
    let mut b = view16(10, 0);
    a[6] = 3;
    b[6] = 4;
    assert!(!same_but_place(&key, &a, &key, &b));
}

fn fabricated_hosted() -> std::sync::Arc<Hosted> {
    std::sync::Arc::new(Hosted {
        desc: Default::default(),
        title: [0; 14],
        made: std::sync::OnceLock::new(),
        kind: 0,
        ready: std::sync::atomic::AtomicBool::new(false),
        sent: std::sync::atomic::AtomicU64::new(0),
        queued: Default::default(),
        left: std::sync::atomic::AtomicBool::new(false),
        entries: Default::default(),
        rest: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(0),
        present: std::sync::atomic::AtomicU32::new(0),
    })
}

#[test]
fn a_slot_freed_while_held_shows_nothing_and_ends_on_a_write() {
    const HANDLE: u64 = 0xE75_0001;
    // Not freed: no hold, and the linger is over (nothing shows there).
    assert!(!freed_held(HANDLE, None, false));
    assert!(linger_over(HANDLE));

    // The title freed the slot while it showed a released texture: the
    // host slot keeps showing it, so the linger is not over.
    let freed_before = FREED_COUNT.load(Relaxed);
    {
        let mut freed = freed();
        freed.insert(
            HANDLE,
            Freed {
                began: 0,
                frame: 0,
                showed: fabricated_hosted(),
            },
        );
        FREED_COUNT.fetch_add(1, Relaxed);
    }
    assert!(freed_held(HANDLE, None, false));
    assert!(!linger_over(HANDLE));
    // A write into the freed slot ends the hold at once (the record there
    // is another view's, made as from nothing) and the linger is over.
    assert!(!freed_held(HANDLE, Some(&View::Shader(0, None)), false));
    assert!(
        FREED_COUNT.load(Relaxed) <= freed_before,
        "releasing the freed slot must decrement FREED_COUNT back to baseline"
    );
    assert!(linger_over(HANDLE));
    assert!(!freed_held(HANDLE, None, false));
}

#[test]
fn a_shown_slot_notes_the_found_hosted() {
    const HANDLE: u64 = 0xE75_0002;
    const AT: u64 = 0xE75_1000;
    let hosted = fabricated_hosted();
    let mut desc = [0u32; 16];
    desc[10] = AT as u32;
    desc[11] = (AT >> 32) as u32;
    let view = View::Placed(false, [0; 14], desc);
    let found = super::lookup::Found {
        texture: Ok((hosted.clone(), [0; 10])),
        miss: None,
        clamped: false,
    };
    super::registry::with_registry(|r| {
        r.show(HANDLE, &view, &found);
        let shown = r.by_handle.get(&HANDLE).expect("the slot is noted");
        assert!(
            Arc::ptr_eq(&shown.hosted, &hosted),
            "Shown holds the found hosted"
        );
        let by_address = r
            .by_address
            .get(&AT)
            .and_then(|v| v.iter().find(|(h, _)| *h == HANDLE))
            .map(|(_, h)| h)
            .expect("the slot is noted by address");
        assert!(
            Arc::ptr_eq(by_address, &shown.hosted),
            "both notes are one hosted"
        );
        r.forget_slot(HANDLE);
    });
}

#[test]
fn size_classes_bound_every_texture_size() {
    assert_eq!(size_class(0), 0);
    assert_eq!(size_class(16 << 10), 0);
    assert_eq!(size_class((16 << 10) + 1), 1);
    assert_eq!(size_class(4 << 20), SIZES.len() - 1);
    assert_eq!(size_class((4 << 20) + 1), SIZES.len());
}
