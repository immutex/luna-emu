#[cfg(not(test))]
use super::dropheap::*;
#[cfg(not(test))]
use super::ended::*;
#[cfg(not(test))]
use super::heapimpl::*;
#[cfg(not(test))]
use super::hostcell::*;
#[cfg(not(test))]
use super::named::*;
#[cfg(not(test))]
use super::placedrec::*;
#[cfg(not(test))]
use super::record::*;
#[cfg(not(test))]
use super::records::*;
#[cfg(not(test))]
use super::rtv::*;
#[cfg(not(test))]
use super::shaderheaps::*;
#[cfg(not(test))]
use super::stripes::*;
#[cfg(not(test))]
use super::tagged::*;
#[cfg(not(test))]
use super::viewimpl2::*;
#[cfg(not(test))]
use super::viewsimpl::*;
#[cfg(not(test))]
use super::viewsmeta::*;
#[cfg(not(test))]
use super::viewtypes::*;
use super::waiting::*;
#[cfg(not(test))]
use super::wordsfor::*;
use super::{
    ENDED_LOG, SHAPES, due, ended_from, fill_text, log_ended, normalize_placed_desc, shape_of,
};

#[test]
fn fill_line_is_due_once_per_interval() {
    let next = std::sync::atomic::AtomicU64::new(0);
    assert!(due(&next, 10, 300_000));
    assert!(!due(&next, 10, 300_000));
    assert!(!due(&next, 300_009, 300_000));
    assert!(due(&next, 300_010, 300_000));
    assert!(!due(&next, 300_011, 300_000));
}

#[test]
fn a_failed_host_heap_make_is_not_cached() {
    // A sampler heap of u32::MAX descriptors cannot be made (with or
    // without a device), so host() gives up - and must not cache the
    // failure: the cell stays empty and the next call tries again.
    let heap = super::Heap {
        object: super::Object::new(&super::FUNCTIONS),
        desc: super::HeapDesc {
            kind: super::SAMPLERS,
            count: u32::MAX,
            flags: super::SHADER_VISIBLE,
            nodes: 0,
        },
        start: 0,
        memory: None,
        host: super::HostCell::new(),
        pending: Default::default(),
    };
    // A write queued before the failing makes stays queued afterwards
    // (the retry replays it; mirror() would dedup a repeat push).
    heap.pending.lock().unwrap().push(42);
    assert!(heap.host().is_none());
    assert!(heap.host.get().is_none());
    assert!(heap.host().is_none());
    assert!(heap.host.get().is_none());
    assert_eq!(
        *heap.pending.lock().unwrap(),
        [42],
        "queued writes survive failed makes"
    );
}

#[test]
fn a_failed_make_retries_and_replays_pending_writes() {
    // Deterministic fail-then-success through the same slow path
    // host() uses, with the replayed slots standing in for the writes
    // mirror() would make into a real host heap: a failed make leaves
    // the cell unpublished and the queue intact; the retry drains it.
    let cell = super::HostCell::<Vec<u32>>::new();
    let mut pending = vec![3, 7];
    let attempts = std::cell::Cell::new(0);
    let first = super::make_or_retry(&cell, &mut pending, 100, |_| {
        attempts.set(attempts.get() + 1);
        None
    });
    assert!(first.is_none());
    assert!(cell.get().is_none(), "a failed make must not be cached");
    assert_eq!(pending, [3, 7], "queued writes survive a failed make");
    // Inside the rest (1s) the make is not even attempted.
    let resting = super::make_or_retry(&cell, &mut pending, 200, |_| {
        attempts.set(attempts.get() + 1);
        None
    });
    assert!(resting.is_none());
    assert_eq!(attempts.get(), 1, "no retry during the cooldown");
    assert_eq!(pending, [3, 7], "queued writes survive the rest too");
    let second = super::make_or_retry(&cell, &mut pending, 1100, |pending| {
        attempts.set(attempts.get() + 1);
        Some(std::mem::take(pending))
    });
    assert_eq!(
        second,
        Some(&vec![3, 7]),
        "the retry replays the queued writes"
    );
    assert!(pending.is_empty());
    let third = super::make_or_retry(&cell, &mut pending, 1200, |_| {
        panic!("make must not run once published")
    });
    assert_eq!(
        third,
        Some(&vec![3, 7]),
        "a published heap is reused, not remade"
    );
    assert_eq!(attempts.get(), 2);
}

/// A frame of a streaming burst ends more entries than the old log's
/// 16,384: the next pass still hears of every one, and the oldest go
/// once the log is full (upstream #3919/#4910).
#[test]
fn ended_log_keeps_a_burst_and_says_when_it_lost_some() {
    let mut log = std::collections::VecDeque::new();
    let burst = 3 * (1u64 << 14);
    for count in 1..=burst {
        log_ended(&mut log, (count, count as u32));
    }
    let all = ended_from(&log, 0, burst).expect("the whole burst is kept");
    assert_eq!(all.len() as u64, burst);
    assert_eq!((all[0], all[all.len() - 1]), (burst as u32, 1));
    assert_eq!(
        ended_from(&log, burst - 2, burst - 1),
        Some(vec![(burst - 1) as u32])
    );
    let full = ENDED_LOG as u64 + 10;
    for count in burst + 1..=full {
        log_ended(&mut log, (count, count as u32));
    }
    assert_eq!(log.len(), ENDED_LOG);
    assert_eq!(ended_from(&log, 9, full), None);
    assert_eq!(ended_from(&log, 10, full).map(|v| v.len()), Some(ENDED_LOG));
}

#[test]
fn fill_text_names_counts_and_cap() {
    let full = fill_text(SHAPES as u64, 1 << 20, 1 << 20, 42);
    assert!(
        full.contains(&format!("shapes {SHAPES} of {SHAPES} (100.0%)")),
        "{full}"
    );
    assert!(
        full.contains("entries without a resource 1048576 (cap 1048576)"),
        "{full}"
    );
    assert!(full.ends_with("since the last line: 42"), "{full}");
    let empty = fill_text(0, 0, 0, 0);
    assert!(
        empty.contains("(0.0%)") && empty.contains("(no cap)"),
        "{empty}"
    );
}

#[test]
fn normalize_placed_desc_preserves_tex1d_array_srv_min_lod_clamp() {
    let mut a = [0xDEAD_BEEF; 16];
    a[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    a[1] = 3; // D3D12_SRV_DIMENSION_TEXTURE1DARRAY
    a[2] = 0x1688; // Shader4ComponentMapping
    a[3] = 0xCAFE_BABE; // alignment padding (must be zeroed)
    a[4] = 0; // MostDetailedMip
    a[5] = 4; // MipLevels
    a[6] = 1; // FirstArraySlice
    a[7] = 2; // ArraySize
    a[8] = 2.0f32.to_bits(); // ResourceMinLODClamp (must survive)
    a[9] = 0xBAAD_F00D; // union tail padding (must be zeroed)
    a[10] = 0x1111_2222; // placed address lo
    a[11] = 0x0000_0001; // placed address hi
    // a[12..16] stay 0xDEAD_BEEF (console trailing fields, must be zeroed)

    let norm_a = normalize_placed_desc(false, &a);
    assert_eq!(norm_a[3], 0, "SRV alignment padding word 3 must be zeroed");
    assert_eq!(
        norm_a[8],
        2.0f32.to_bits(),
        "Texture1DArray SRV ResourceMinLODClamp (word 8) must be preserved"
    );
    assert_eq!(norm_a[9], 0, "SRV union tail word 9 must be zeroed");
    assert_eq!(norm_a[10], a[10]);
    assert_eq!(norm_a[11], a[11]);
    assert_eq!(
        &norm_a[12..],
        &[0, 0, 0, 0],
        "console trailing words 12..16 must be zeroed"
    );

    let mut b = a;
    b[8] = 3.0f32.to_bits();
    let resource = [0u32; 14];
    assert_ne!(
        shape_of(false, &resource, &a).0,
        shape_of(false, &resource, &b).0,
        "Texture1DArray SRVs with different ResourceMinLODClamp must produce distinct Shape keys"
    );

    let mut a_dirty = a;
    a_dirty[3] = 0x1234_5678;
    a_dirty[9] = 0x8765_4321;
    a_dirty[12] = 0xAAAA_BBBB;
    assert_eq!(
        shape_of(false, &resource, &a).0,
        shape_of(false, &resource, &a_dirty).0,
        "identical Texture1DArray SRVs with different padding/tail garbage must produce the same Shape key"
    );

    // UAV Texture1DArray uses 5 words (0..5); words 5..10 remain zeroed.
    let mut uav = [0xDEAD_BEEF; 16];
    uav[0] = 28;
    uav[1] = 3; // D3D12_UAV_DIMENSION_TEXTURE1DARRAY
    uav[2] = 0; // MipSlice
    uav[3] = 1; // FirstArraySlice
    uav[4] = 2; // ArraySize
    uav[10] = 0x3333_4444;
    uav[11] = 0x0000_0002;
    let norm_uav = normalize_placed_desc(true, &uav);
    assert_eq!(&norm_uav[..5], &uav[..5]);
    assert_eq!(&norm_uav[5..10], &[0; 5]);
    assert_eq!(norm_uav[10], uav[10]);
    assert_eq!(norm_uav[11], uav[11]);
    assert_eq!(&norm_uav[12..], &[0; 4]);
}

#[test]
fn raw_slot_matches_staged_record_and_view_helpers() {
    #[cfg(not(test))]
    use super::record;
    use super::{RawSlot, View, staged_record, view};
    let mut buf = [0u32; 8];
    let handle = buf.as_mut_ptr() as u64;
    // Empty/untagged slot yields None for both staged_record and view.
    let empty = RawSlot::read(handle);
    assert!(empty.staged_record().is_none());
    assert!(empty.view().is_none());

    // Constant buffer view record: staged_record must be None, view must decode the CBV.
    record(handle, View::Constant(0x1234_5600, 256));
    let cbv = RawSlot::read(handle);
    assert!(cbv.staged_record().is_none());
    assert!(staged_record(handle).is_none());
    match (cbv.view(), view(handle)) {
        (Some(View::Constant(a1, s1)), Some(View::Constant(a2, s2))) => {
            assert_eq!((a1, s1), (0x1234_5600, 256));
            assert_eq!((a1, s1), (a2, s2));
        }
        _ => panic!("expected identical Constant view from RawSlot::view and view()"),
    }
}
