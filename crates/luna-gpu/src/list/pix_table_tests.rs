use super::*;
use crate::host::pix_test_support::{MockListPixOp, mock_host_list};
use crate::pix::{DecodedMarker, EventKind, MAX_LIST_EVENT_DEPTH, MarkerColor};

fn test_list(host: crate::host::HostList) -> Box<List> {
    Box::new(List {
        object: Object::new(&NEWER_LIST_FUNCTIONS),
        kind: 0,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host: Some(host),
        state: Default::default(),
        earlier: Vec::new(),
        gate: Vec::new(),
        taken: std::sync::atomic::AtomicBool::new(false),
        worked: std::sync::atomic::AtomicBool::new(false),
        syncs: std::sync::atomic::AtomicU32::new(0),
        open_events: std::sync::Mutex::new(OpenEvents::default()),
    })
}

fn marker(kind: EventKind, name: &str) -> DecodedMarker {
    DecodedMarker {
        kind,
        name: name.to_owned(),
        color: MarkerColor::None,
        timestamp: 0,
    }
}

#[test]
fn old_and_newer_list_marker_slots_match_title_layout() {
    let older = list_table(false);
    assert_eq!(older[56], set_marker as *const ());
    assert_eq!(older[57], begin_event as *const ());
    assert_eq!(older[58], end_event as *const ());
    assert_eq!(older[59], execute_indirect as *const ());
    assert_eq!(older[60], copy_memory as *const ());

    let newer = list_table(true);
    assert_eq!(newer[56], set_marker as *const ());
    assert_eq!(newer[57], begin_event as *const ());
    assert_eq!(newer[58], end_event as *const ());
    assert_eq!(newer[59], insert_gpu_marker as *const ());
    assert_eq!(newer[60], insert_timing_marker as *const ());
    assert_eq!(newer[61], execute_indirect as *const ());
    assert_eq!(newer[62], copy_memory as *const ());
    assert_eq!(newer[142], state::quad_mask as *const ());
    assert_eq!(newer[146], barrier_groups as *const ());
    assert_eq!(newer[148], allocate_upload as *const ());
}

#[test]
fn replay_open_pix_restores_scopes_across_cut_and_end_at_write() {
    let (part0, log0) = mock_host_list();
    let mut list = test_list(part0);
    let this: This = std::ptr::from_mut::<List>(&mut *list).cast();

    apply_pix_marker_if(this, marker(EventKind::BeginEvent, "Frame"), true);
    apply_pix_marker_if(this, marker(EventKind::BeginEvent, "Shadows"), true);
    apply_pix_marker_if(this, marker(EventKind::SetMarker, "Cascade0"), true);

    // Touch part0 so `cut` splits the recording instead of merging into `gate`.
    let mut scratch_word: u64 = 0;
    let scratch_addr = (&raw mut scratch_word) as u64;
    list.host
        .as_ref()
        .unwrap()
        .defer_write(scratch_addr as *mut u8, Written::Value(1), 4);

    let (part1, log1) = mock_host_list();
    let zero_wait = ValueWait {
        address: 0,
        comparison: 0,
        reference: 0,
        mask: None,
    };
    cut_with(this, zero_wait, true, || Some(part1));

    // Part 0 closed with 2 balanced EndEvents; Part 1 immediately replayed
    // both open BeginEvent scopes in stack order.
    log0.assert_no_failures();
    assert_eq!(
        *log0.ops.lock().unwrap(),
        vec![
            MockListPixOp::BeginEvent("Frame".to_owned()),
            MockListPixOp::BeginEvent("Shadows".to_owned()),
            MockListPixOp::SetMarker("Cascade0".to_owned()),
            MockListPixOp::EndEvent,
            MockListPixOp::EndEvent,
            MockListPixOp::Close,
        ]
    );
    assert_eq!(list.host.as_ref().unwrap().pix_depth(), 2);
    log1.assert_no_failures();
    assert_eq!(
        *log1.ops.lock().unwrap(),
        vec![
            MockListPixOp::BeginEvent("Frame".to_owned()),
            MockListPixOp::BeginEvent("Shadows".to_owned()),
        ]
    );

    // Close "Shadows" and open "Lighting" on Part 1, then split via `end_at_write`.
    apply_pix_marker_if(this, DecodedMarker::end_event(), true);
    apply_pix_marker_if(this, marker(EventKind::BeginEvent, "Lighting"), true);
    let (part2, log2) = mock_host_list();
    end_at_write_with(this, scratch_addr, Written::Value(2), 4, true, || {
        Some(part2)
    });

    log1.assert_no_failures();
    assert_eq!(
        *log1.ops.lock().unwrap(),
        vec![
            MockListPixOp::BeginEvent("Frame".to_owned()),
            MockListPixOp::BeginEvent("Shadows".to_owned()),
            MockListPixOp::EndEvent,
            MockListPixOp::BeginEvent("Lighting".to_owned()),
            MockListPixOp::EndEvent,
            MockListPixOp::EndEvent,
            MockListPixOp::Close,
        ]
    );
    assert_eq!(list.host.as_ref().unwrap().pix_depth(), 2);
    log2.assert_no_failures();
    assert_eq!(
        *log2.ops.lock().unwrap(),
        vec![
            MockListPixOp::BeginEvent("Frame".to_owned()),
            MockListPixOp::BeginEvent("Lighting".to_owned()),
        ]
    );

    // Final close balances the 2 open scopes on Part 2.
    assert_eq!(close(this), S_OK);
    assert_eq!(list.host.as_ref().unwrap().pix_depth(), 0);
    log2.assert_no_failures();
    assert_eq!(
        *log2.ops.lock().unwrap(),
        vec![
            MockListPixOp::BeginEvent("Frame".to_owned()),
            MockListPixOp::BeginEvent("Lighting".to_owned()),
            MockListPixOp::EndEvent,
            MockListPixOp::EndEvent,
            MockListPixOp::Close,
        ]
    );
}

#[test]
fn list_event_cap_keeps_open_events_and_host_pix_depth_in_sync() {
    let (host, log) = mock_host_list();
    let mut list = test_list(host);
    let this: This = std::ptr::from_mut::<List>(&mut *list).cast();

    // Stray EndEvent on an empty list must never reach the host.
    apply_pix_marker_if(this, DecodedMarker::end_event(), true);
    assert!(log.ops.lock().unwrap().is_empty());

    for i in 0..(MAX_LIST_EVENT_DEPTH + 8) {
        apply_pix_marker_if(this, marker(EventKind::BeginEvent, &format!("s-{i}")), true);
    }

    {
        let open = list.open_events.lock().unwrap();
        assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
        assert_eq!(open.overflow, 8);
    }
    assert_eq!(
        list.host.as_ref().unwrap().pix_depth() as usize,
        MAX_LIST_EVENT_DEPTH
    );
    assert_eq!(log.ops.lock().unwrap().len(), MAX_LIST_EVENT_DEPTH);

    // First 8 EndEvents consume the overflowed BeginEvents with zero host EndEvents.
    for _ in 0..8 {
        apply_pix_marker_if(this, DecodedMarker::end_event(), true);
    }
    {
        let open = list.open_events.lock().unwrap();
        assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
        assert_eq!(open.overflow, 0);
    }
    assert_eq!(
        list.host.as_ref().unwrap().pix_depth() as usize,
        MAX_LIST_EVENT_DEPTH
    );
    assert_eq!(log.ops.lock().unwrap().len(), MAX_LIST_EVENT_DEPTH);

    // One more EndEvent now closes exactly one real scope.
    apply_pix_marker_if(this, DecodedMarker::end_event(), true);
    assert_eq!(
        list.open_events.lock().unwrap().names.len(),
        MAX_LIST_EVENT_DEPTH - 1
    );
    assert_eq!(
        list.host.as_ref().unwrap().pix_depth() as usize,
        MAX_LIST_EVENT_DEPTH - 1
    );
    assert_eq!(
        log.ops.lock().unwrap().last(),
        Some(&MockListPixOp::EndEvent)
    );

    // Reopen 1 to reach cap, then overflow by 2, then close those 2 overflowed scopes.
    for i in 0..3 {
        apply_pix_marker_if(
            this,
            marker(EventKind::BeginEvent, &format!("reopen-{i}")),
            true,
        );
    }
    {
        let open = list.open_events.lock().unwrap();
        assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
        assert_eq!(open.overflow, 2);
    }
    assert_eq!(
        list.host.as_ref().unwrap().pix_depth() as usize,
        MAX_LIST_EVENT_DEPTH
    );

    for _ in 0..2 {
        apply_pix_marker_if(this, DecodedMarker::end_event(), true);
    }
    {
        let open = list.open_events.lock().unwrap();
        assert_eq!(open.names.len(), MAX_LIST_EVENT_DEPTH);
        assert_eq!(open.overflow, 0);
    }
    assert_eq!(
        list.host.as_ref().unwrap().pix_depth() as usize,
        MAX_LIST_EVENT_DEPTH
    );

    assert_eq!(close(this), S_OK);
    assert_eq!(list.host.as_ref().unwrap().pix_depth(), 0);
    log.assert_no_failures();
    let recorded = log.ops.lock().unwrap();
    let begins = recorded
        .iter()
        .filter(|op| matches!(op, MockListPixOp::BeginEvent(_)))
        .count();
    let ends = recorded
        .iter()
        .filter(|op| matches!(op, MockListPixOp::EndEvent))
        .count();
    assert_eq!(begins, MAX_LIST_EVENT_DEPTH + 1);
    assert_eq!(begins, ends);
}

#[test]
fn take_host_drains_gate_only_when_requested_and_replaces_host_list() {
    let (part0, _log0) = mock_host_list();
    let mut list = test_list(part0);
    list.uploads.push(vec![1, 2, 3]);
    list.gate
        .push(ValueWait::for_test(0x1000, 0, 7, Some(u32::MAX)));
    let this: This = std::ptr::from_mut::<List>(&mut *list).cast();

    // take_gate = false leaves list.gate intact while taking uploads and swapping host.
    let (fresh1, _log1) = mock_host_list();
    let taken = detach::take_host(this, false, || Some(fresh1)).expect("taken");
    assert!(taken.gate.is_empty());
    assert_eq!(taken.uploads.len(), 1);
    assert_eq!(list.gate.len(), 1);
    assert!(list.uploads.is_empty());

    // take_gate = true drains list.gate.
    let (fresh2, _log2) = mock_host_list();
    let taken2 = detach::take_host(this, true, || Some(fresh2)).expect("taken with gate");
    assert_eq!(taken2.gate.len(), 1);
    assert!(list.gate.is_empty());

    // Missing spare returns None without mutating list.
    assert!(detach::take_host(this, true, || None).is_none());
}
