#[cfg(not(test))]
use super::carried::*;
#[cfg(not(test))]
use super::carry::*;
use super::consts::*;
use super::counts::*;
#[cfg(not(test))]
use super::frameset::*;
#[cfg(not(test))]
use super::got::*;
#[cfg(any(
    all(not(test), not(feature = "diagnostics")),
    all(not(test), feature = "diagnostics"),
    all(test, feature = "diagnostics")
))]
use super::heap::*;
#[cfg(not(test))]
use super::kept::*;
use super::live::*;
use super::mine::*;
use super::order::*;
use super::ranged::*;
use super::shared::*;
#[cfg(not(test))]
use super::staged::*;
use super::sweep::*;
use super::table::*;
use super::takekept::*;
#[cfg(not(test))]
use super::taken::*;
use super::*;

fn placed_view(unordered: bool, dimension: u32, address: u64, len: u64) -> View {
    let mut resource = [0u32; 14];
    resource[0] = dimension;
    resource[4] = len as u32;
    resource[5] = (len >> 32) as u32;
    let mut desc = [0u32; 16];
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(unordered, resource, desc)
}

fn test_kept(view: View, key: u64, stamp: u64) -> Arc<Kept> {
    let view_range = range(&view);
    Arc::new(Kept {
        staged: Staged {
            slot: 0,
            index: 0,
            resource: None,
            #[cfg(feature = "diagnostics")]
            why: 0,
        },
        view,
        key,
        range: view_range,
        stamp,
        met: AtomicBool::new(false),
        resolved: None,
        texture: None,
        used: AtomicU64::new(0),
    })
}

/// A frame of a streaming burst tells more changes than the old log's
/// 4,096: the heap pass still hears of every one (`changes_in`), where
/// it looked at every slot of the heap before (upstream #3919/#4910).
/// `met_since` reads no more of the log than it could then.
#[test]
fn change_log_keeps_a_burst_and_met_since_reads_as_before() {
    let mut log = std::collections::VecDeque::new();
    let burst = 4 * 4096u64;
    for seq in 1..=burst {
        log_change(&mut log, (seq, seq << 8, (seq << 8) + 16));
    }
    let all = changes_from(&log, 0, burst).expect("the whole burst is kept");
    assert_eq!(all.len() as u64, burst);
    assert_eq!(all[0], (burst << 8, (burst << 8) + 16));
    assert_eq!(
        changes_from(&log, 7, 8),
        Some(vec![(8 << 8, (8 << 8) + 16)])
    );
    // Within the last `MET_LOOK` changes: what met the range alone.
    let recent = burst - 100;
    assert!(met_in(
        &log,
        recent,
        ((burst - 50) << 8, ((burst - 50) << 8) + 1)
    ));
    assert!(!met_in(&log, recent, (recent << 8, (recent << 8) + 16)));
    // Further back: true, as the 4,096 the log kept said, whatever met.
    let stale = burst - MET_LOOK - 1;
    assert!(met_in(&log, stale, (1, 2)));
    assert!(!met_in(&log, burst - MET_LOOK, (1, 2)));
    // Once full, the oldest go and an ask from before them is told so.
    let full = LOG as u64 + 10;
    for seq in burst + 1..=full {
        log_change(&mut log, (seq, seq << 8, (seq << 8) + 16));
    }
    assert_eq!(log.len(), LOG);
    assert_eq!(changes_from(&log, 9, full), None);
    assert_eq!(changes_from(&log, 10, full).map(|v| v.len()), Some(LOG));
}

fn fake_kept(key: u64, range: Option<(u64, u64)>) -> Arc<Kept> {
    Arc::new(Kept {
        staged: Staged {
            slot: 0,
            index: 0,
            resource: None,
            #[cfg(feature = "diagnostics")]
            why: 0,
        },
        view: View::Constant(0, 256),
        key,
        range,
        stamp: 0,
        met: AtomicBool::new(false),
        resolved: None,
        texture: None,
        used: AtomicU64::new(0),
    })
}

#[test]
fn placed_texture_uav_has_address_range_and_is_not_classified_as_buffer() {
    let addr2d = 0x0000_6D00_1000_0000u64;
    let view2d = placed_view(true, 3, addr2d, 64);
    assert_eq!(range(&view2d), Some((addr2d, addr2d + 1)));
    assert!(is_placed_texture(&view2d));
    assert!(!is_buffer_kept(&view2d, range(&view2d)));

    let addr3d = 0x0000_6D00_2000_0000u64;
    let view3d = placed_view(true, 4, addr3d, 16);
    assert_eq!(range(&view3d), Some((addr3d, addr3d + 1)));
    assert!(is_placed_texture(&view3d));
    assert!(!is_buffer_kept(&view3d, range(&view3d)));

    let addr_srv = 0x0000_6D00_3000_0000u64;
    let view_srv = placed_view(false, 3, addr_srv, 64);
    assert_eq!(range(&view_srv), Some((addr_srv, addr_srv + 1)));
    assert!(is_placed_texture(&view_srv));
    assert!(!is_buffer_kept(&view_srv, range(&view_srv)));

    let addr_buf = 0x0000_6D00_4000_0000u64;
    let view_buf = placed_view(true, BUFFER, addr_buf, 256);
    assert_eq!(range(&view_buf), Some((addr_buf, addr_buf + 256)));
    assert!(!is_placed_texture(&view_buf));
    assert!(is_buffer_kept(&view_buf, range(&view_buf)));
}

#[test]
fn placed_texture_uav_kept_is_invalidated_on_address_change_and_concurrent_change() {
    let mut live = Live::default();
    live.begin();

    let addr = 0x0000_6D00_5000_0000u64;
    let view = placed_view(true, 3, addr, 64);
    let key1 = 0xD165_2001_0000_0001u64;
    let now = now();
    let kept = test_kept(view.clone(), key1, SEQ.load(SeqCst));

    let got = {
        let mut guard = shard(key1).lock_or_poison();
        let shared = guard.get_or_insert_with(Map::default);
        cache_shared_kept(shared, kept.clone(), key1, now)
    };
    assert!(matches!(got, Got::Staged(_)));

    // Unchanged address continues to serve the cached Kept.
    let hit = {
        let mut guard = shard(key1).lock_or_poison();
        let shared = guard.get_or_insert_with(Map::default);
        lookup_shared(shared, key1, now)
    };
    assert!(matches!(hit, Some(Got::Staged(_))));
    assert!(!kept.met.load(Acquire));

    // Dropping/replacing a TARGETS_AT Resource at `addr` calls changed(addr, addr + 1).
    let moved_before = moved();
    changed(addr, addr + 1);
    assert!(
        kept.met.load(Acquire),
        "RANGED_PLACED must invalidate placed texture UAV Kept"
    );
    assert!(moved() > moved_before);

    // Next lookup evicts the stale Kept from SHARED and RANGED_PLACED.
    let after = {
        let mut guard = shard(key1).lock_or_poison();
        let shared = guard.get_or_insert_with(Map::default);
        let got = lookup_shared(shared, key1, now);
        assert!(!shared.contains_key(&key1));
        got
    };
    assert!(after.is_none());
    assert!(unranged(key1).is_none());

    // Concurrent change between make_kept stamp and RANGED_PLACED registration refuses caching.
    let key2 = 0xD165_2001_0000_0002u64;
    let stamp_before = SEQ.load(SeqCst);
    changed(addr, addr + 1);
    let kept2 = test_kept(view, key2, stamp_before);
    let got2 = {
        let mut guard = shard(key2).lock_or_poison();
        let shared = guard.get_or_insert_with(Map::default);
        let got = cache_shared_kept(shared, kept2, key2, now);
        assert!(!shared.contains_key(&key2));
        got
    };
    assert!(matches!(got2, Got::Staged(_)));
    assert!(unranged(key2).is_none());

    live.end();
}

fn init_page(table: &Table, page_idx: usize) {
    let _ = table.0[page_idx].get_or_init(|| (0..PAGE).map(|_| Entry::default()).collect());
}

fn put_entry(
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    idx: u32,
    used: u64,
    key_val: u64,
    range: Option<(u64, u64)>,
) {
    let e = table.entry(idx).expect("valid page index");
    e.used.store(used, Relaxed);
    if let Some((a, b)) = range {
        ranged
            .lock()
            .unwrap()
            .get_or_insert_with(Ranged::default)
            .insert(idx, 1, a, b);
    }
    let kept = fake_kept(key_val, range);
    // As `put_kept` writes them: the kept view, then its place.
    *e.kept.lock().unwrap() = Some(kept);
    e.view.store(
        e.kept
            .lock()
            .unwrap()
            .as_ref()
            .map_or(std::ptr::null_mut(), |k| Arc::as_ptr(k).cast_mut()),
        Release,
    );
    // The place before the key, as `put_kept` writes it: a bind that
    // reads the key finds the place already there.
    e.key.store(key_val, Release);
}

#[test]
fn forgot_retires_the_kept_view_at_once_instead_of_waiting_for_sweep() {
    let table = Table([const { OnceLock::new() }; PAGES]);
    let ranged = Mutex::new(None);
    let idx = 7u32;
    let generation = 3u32;
    // As `put_kept`/`take_kept` encode it: the generation above, the
    // staged slot's heap index below (`fake_kept`'s is 0).
    let key_val = u64::from(generation) << 32;
    init_page(&table, idx as usize / PAGE);
    // As `take_kept` would leave it: `used` fresh (just bound), the
    // key answering `generation`, a range so the ranged index is
    // exercised too (`#4810`: the host destroyed an object while a
    // staged view, not yet retired by `sweep`, still showed it).
    put_entry(&table, &ranged, idx, 10, key_val, Some((0x2000, 0x2100)));
    let e = table.made(idx).expect("page just initialized");
    assert!(
        !e.view.load(Acquire).is_null(),
        "put_entry must leave a view in place"
    );

    // The wrong generation, or the key already moved on: nothing to
    // retire, the entry stands.
    assert!(forgot_in(&table, &ranged, idx, generation + 1).is_none());
    assert!(e.kept.lock().unwrap().is_some());

    // The title released the resource: the view is retired now, not
    // left pinned (and the host's reference beside it, `Staged`,
    // held back) until `sweep` next visits this entry.
    let ended = forgot_in(&table, &ranged, idx, generation)
        .expect("the generation answers, there is a view to retire");
    assert!(matches!(ended, Ended::Kept(_)));
    assert_eq!(
        e.key.load(Acquire),
        0,
        "a bind must find it answers no more"
    );
    assert!(
        e.view.load(Acquire).is_null(),
        "a bind with no lock must find no view either"
    );
    assert!(
        e.kept.lock().unwrap().is_none(),
        "the kept view (and the resource reference beside it) must be gone"
    );
    assert_eq!(
        ranged.lock().unwrap().as_ref().map_or(0, |r| r.by_id.len()),
        0,
        "its range must be out of the index too"
    );

    // Once retired, forgetting it again finds nothing (idempotent:
    // `descriptor::forget` only calls this once per release, but a
    // racing second call must not panic or retire another entry's
    // view).
    assert!(forgot_in(&table, &ranged, idx, generation).is_none());
}

#[test]
fn sweep_incremental_cursor_sweeps_a_sixteenth_and_wraps_cleanly() {
    let table = Table([const { OnceLock::new() }; PAGES]);
    let ranged = Mutex::new(None);
    let cursor = AtomicUsize::new(0);

    // Empty table returns 0 and leaves cursor unchanged.
    let mut retired = Vec::new();
    assert_eq!(
        sweep_table_incremental(&table, &ranged, N::LetGo, &cursor, 100, &mut retired),
        0
    );
    assert!(retired.is_empty());

    // Sparse non-contiguous pages including the last page (`PAGES - 1`):
    // 8 allocated pages -> 8.div_ceil(16) = 1 page swept per call.
    let pages = [0, 3, 7, 15, 31, 64, 512, PAGES - 1];
    for &p in &pages {
        init_page(&table, p);
        let idx = (p * PAGE) as u32;
        put_entry(
            &table,
            &ranged,
            idx,
            10,
            1,
            Some((0x1000 + p as u64 * 0x100, 0x1080 + p as u64 * 0x100)),
        );
    }

    // 8 calls sweep 1 page each = all 8 pages, wrapping cursor back to 0 after `PAGES - 1`.
    let expected_batches = [[0], [3], [7], [15], [31], [64], [512], [PAGES - 1]];
    for (step, expected) in expected_batches.iter().enumerate() {
        retired.clear();
        let swept = sweep_table_incremental(&table, &ranged, N::LetGo, &cursor, 100, &mut retired);
        assert_eq!(swept, 1, "step {step} swept wrong page count");
        assert_eq!(retired.len(), 1, "step {step} retired wrong entries");
        for &p in expected {
            let idx = (p * PAGE) as u32;
            assert!(
                table.made(idx).unwrap().kept.lock().unwrap().is_none(),
                "page {p} not swept"
            );
        }
    }
    // After sweeping `PAGES - 1`, cursor wrapped cleanly to 0.
    assert_eq!(cursor.load(Relaxed), 0);
    assert_eq!(
        ranged.lock().unwrap().as_ref().map_or(0, |r| r.by_id.len()),
        0
    );

    // Repopulate page 0 and page 3: next sweep starts at 0 again and cleans them.
    put_entry(&table, &ranged, 0, 10, 2, None);
    put_entry(&table, &ranged, (3 * PAGE) as u32, 10, 2, None);
    retired.clear();
    assert_eq!(
        sweep_table_incremental(&table, &ranged, N::LetGo, &cursor, 100, &mut retired),
        1
    );
    assert_eq!(retired.len(), 1);
    assert_eq!(cursor.load(Relaxed), 1);
}

#[test]
fn sweep_skips_ranged_lock_when_range_none_and_batches_past_reaped_from() {
    let table_a = Table([const { OnceLock::new() }; PAGES]);
    let table_b = Table([const { OnceLock::new() }; PAGES]);
    let ranged_a = Mutex::new(None);
    let ranged_b = Mutex::new(None);
    let cursor_a = AtomicUsize::new(0);
    let cursor_b = AtomicUsize::new(0);

    // 20 expired entries with `range == None` in `table_a`, and 20 in `table_b`.
    for i in 0..20u32 {
        put_entry(&table_a, &ranged_a, i, 10, 1, None);
        put_entry(&table_b, &ranged_b, i, 10, 1, None);
    }

    // Hold `ranged_a` across `sweep_table_incremental`: proves `range.is_none()` entries
    // do NOT attempt to acquire `ranged.lock()`.
    let _ranged_guard = ranged_a.lock().unwrap();
    let mut retired = Vec::new();
    assert_eq!(
        sweep_table_incremental(&table_a, &ranged_a, N::LetGo, &cursor_a, 100, &mut retired),
        1
    );
    assert_eq!(
        sweep_table_incremental(
            &table_b,
            &ranged_b,
            N::LetGoPlaced,
            &cursor_b,
            100,
            &mut retired
        ),
        1
    );
    drop(_ranged_guard);

    assert_eq!(retired.len(), 40);
    assert!(retired.len() >= REAPED_FROM);

    // Single batched `Order::retire_batch` produces all 40 in one `ready` Vec >= REAPED_FROM.
    let mut order = Order {
        serial: 5,
        live: BTreeSet::new(),
        ended: VecDeque::new(),
    };
    // While a live list exists, the batch waits together.
    order.live.insert(5);
    let ready_while_live = order.retire_batch(retired);
    assert!(ready_while_live.is_empty());
    assert_eq!(order.ended.len(), 40);

    // When the live list ends, all 40 become ready as one batch >= REAPED_FROM.
    order.live.remove(&5);
    let ready = order.ready();
    assert_eq!(ready.len(), 40);
    assert!(ready.len() >= REAPED_FROM);
}

#[cfg(feature = "diagnostics")]
#[test]
#[ignore = "requires a D3D12 device and its own process for the staging heap"]
fn retired_slots_clear_the_descriptor_after_the_last_list() {
    use windows::core::Interface;
    let device = &crate::host::host().expect("D3D12 host").device;
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 3,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        ..Default::default()
    };
    // SAFETY: the heap has one reserved slot followed by our two staging slots.
    let heap_obj: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.unwrap();
    let base = unsafe { heap_obj.GetCPUDescriptorHandleForHeapStart() };
    let step = unsafe { device.GetDescriptorHandleIncrementSize(desc.Type) };
    use_region(&heap_obj, base.ptr, step, 1, 2, None, None);
    let heap = heap().unwrap();
    assert!(region_in(&heap_obj));
    let buffer = crate::host::host()
        .unwrap()
        .upload_buffer(crate::hostmem::Pool::Bind, 256)
        .unwrap()
        .0;
    let object = buffer.as_raw() as usize;
    let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 64,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    let mut live = Live::default();
    live.begin();
    for slot in 0..2 {
        crate::byteviews::srv(device, &buffer, &raw, 4, cpu(heap, slot));
    }
    let mut kept = fake_kept(0, None);
    let k = Arc::get_mut(&mut kept).unwrap();
    k.view = View::Shader(0, None);
    k.staged.index = heap.base;
    k.staged.resource = Some(buffer.clone());
    retire(Ended::Kept(kept));

    let mut placed = [0; 14];
    placed[0] = BUFFER;
    let set = FrameSet::new();
    set.add(
        heap,
        Framed {
            view: View::Placed(false, placed, [0; 16]),
            slot: 1,
            index: heap.base + 1,
            range: (0, 256),
            stamp: 0,
            resolved: None,
            why: 0,
        },
        Some(buffer.clone()),
    );
    drop(set);
    assert!(heap.free.lock().unwrap().is_empty());
    let shown = || [0, 1].map(|slot| crate::shows::shown_object(cpu(heap, slot).ptr));
    assert_eq!(shown(), [Some(object); 2]);
    live.end();
    assert_eq!(*heap.free.lock().unwrap(), [0, 1]);
    assert_eq!(
        shown(),
        [None; 2],
        "free kept and per-frame slots still show a resource"
    );
}
