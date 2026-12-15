//! Integration and regression tests for host execution, switches, PIX scopes, and fault diagnostics.

use super::*;
#[cfg(not(test))]
use luna_core::{LockOrPoison as _, RwLockOrPoison as _};

#[cfg(test)]
mod lazy_touch_and_submit_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn meet_orders_cross_queue_rt_writes_without_serializing_non_rt_work() {
        let none = Touch::default();
        let read = Touch {
            rt_read: true,
            ..Touch::default()
        };
        let write = Touch {
            rt_write: true,
            ..Touch::default()
        };
        let both = Touch {
            rt_read: true,
            rt_write: true,
            ..Touch::default()
        };

        // RT write meets RT read or RT write in either direction.
        assert!(meet(&write, &read).order);
        assert!(meet(&read, &write).order);
        assert!(meet(&write, &write).order);
        assert!(meet(&both, &read).order);
        assert!(meet(&read, &both).order);

        // Concurrent RT reads and non-RT compute still overlap freely.
        assert!(!meet(&read, &read).order);
        assert!(!meet(&write, &none).order);
        assert!(!meet(&none, &write).order);
        assert!(!meet(&read, &none).order);
        assert!(!meet(&none, &none).order);
    }

    fn linear_push_declared(
        out: &mut Vec<(usize, Vec<(usize, usize)>)>,
        key: usize,
        range: (usize, usize),
    ) {
        match out.iter_mut().find(|(k, _)| *k == key) {
            Some((_, ranges)) => {
                if !ranges.contains(&range) {
                    ranges.push(range);
                }
            }
            None => out.push((key, vec![range])),
        }
    }

    #[test]
    fn declared_writes_dedup_matches_linear_reference() {
        let fixed = [
            (0x100usize, (0usize, 64usize)),
            (0x200, (128, 256)),
            (0x100, (0, 64)),
            (0x100, (0, 128)),
            (0x300, (64, 96)),
            (0x200, (128, 256)),
            (0x200, (512, 640)),
            (0x100, (256, 512)),
        ];
        let mut fast: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut by_key: FastMap<usize, usize> = FastMap::default();
        let mut linear: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for &(key, range) in &fixed {
            push_declared_range(&mut fast, &mut by_key, key, || key, range);
            linear_push_declared(&mut linear, key, range);
        }
        assert_eq!(fast, linear);

        // Deterministic fuzz over interleaved keys and partially repeated ranges.
        let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next = || -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut fast_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut by_key_fuzz: FastMap<usize, usize> = FastMap::default();
        let mut linear_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for _ in 0..300 {
            let key = 0x1000 + (next() % 17) * 8;
            let addr = (next() % 12) * 64;
            let len = ((next() % 4) + 1) * 64;
            let range = (addr, addr + len);
            push_declared_range(&mut fast_fuzz, &mut by_key_fuzz, key, || key, range);
            linear_push_declared(&mut linear_fuzz, key, range);
        }
        assert_eq!(fast_fuzz, linear_fuzz);
    }

    #[test]
    fn flight_touch_pending_materializes_lazily_and_caches() {
        let touch = FlightTouch::Pending {
            noted: PreludeNotes {
                moves: vec![11, 22],
                read: vec![33, 44],
            },
            from: 42,
            built: std::sync::OnceLock::new(),
        };
        match &touch {
            FlightTouch::Pending { built, .. } => assert!(built.get().is_none()),
            FlightTouch::Ready(_) => panic!("expected Pending"),
        }
        let calls = AtomicUsize::new(0);
        let first = touch.get_or_build(|noted, from| {
            calls.fetch_add(1, Ordering::Relaxed);
            Touch::of(&[], None, noted, from)
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.from, 42);
        assert!(
            first
                .textures
                .get(&11)
                .is_some_and(|u| u.bracket && !u.write)
        );
        assert!(
            first
                .textures
                .get(&22)
                .is_some_and(|u| u.bracket && !u.write)
        );
        assert!(first.fills.contains(&33));
        assert!(first.fills.contains(&44));

        let second = touch.get_or_build(|_, _| panic!("builder must not run twice"));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn flight_touch_ready_returns_without_invoking_builder() {
        let touch = FlightTouch::Ready(Box::new(Touch {
            from: 99,
            ..Touch::default()
        }));
        let got = touch.get_or_build(|_, _| panic!("Ready touch must not invoke builder"));
        assert_eq!(got.from, 99);
    }

    #[test]
    fn clone_step_shadow_returns_none_for_out_of_bounds() {
        assert!(clone_step_shadow(&[], 0, 0).is_none());
    }
}

#[cfg(test)]
mod switch_tests {
    /// Set in the process [`child`] starts, to what that process expects
    /// the switches to read as: `on` or `off`.
    const EXPECT: &str = "LARP_SWITCH_TEST_EXPECT";

    /// The switches under test: read once per process, so each value is
    /// tried in a process of its own.
    const SWITCHES: [&str; 2] = ["LARP_D3D12_DRED", "LARP_NAME_OBJECTS"];

    /// Starts this test binary again for this test, with every switch set to
    /// `value`, and returns what it printed if it passed.
    fn child(value: &str, expect: &str) -> Result<(), String> {
        let mut envs: Vec<(&str, &str)> = vec![(EXPECT, expect)];
        envs.extend(SWITCHES.iter().map(|&name| (name, value)));
        crate::test_support::run_child_test(
            "host::tests::switch_tests::set_switches_read_by_their_words",
            &[],
            &envs,
        )
    }

    /// `=0`, `off`, `false`, `no` and an empty value leave the switches
    /// off, as unset does, where they once turned them on for any value;
    /// `=1` and `on` turn them on.
    #[test]
    fn set_switches_read_by_their_words() {
        match std::env::var(EXPECT).as_deref() {
            Ok("on") => {
                assert!(super::dred_on(), "LARP_D3D12_DRED");
                assert!(super::names_on(), "LARP_NAME_OBJECTS");
            }
            Ok("off") => {
                assert!(!super::dred_on(), "LARP_D3D12_DRED");
                assert!(!super::names_on(), "LARP_NAME_OBJECTS");
            }
            Ok(other) => panic!("{EXPECT} is {other:?}"),
            Err(_) => {
                for value in ["0", "off", "false", "no", ""] {
                    child(value, "off")
                        .unwrap_or_else(|said| panic!("{value:?} did not read as off:\n{said}"));
                }
                for value in ["1", "on"] {
                    child(value, "on")
                        .unwrap_or_else(|said| panic!("{value:?} did not read as on:\n{said}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod timing_switch_tests {
    /// Set in the process [`child`] starts, to what that process expects
    /// `LARP_GPU_TIMING` to read as: `on` or `off`.
    const EXPECT: &str = "LARP_SWITCH_TEST_EXPECT";

    /// Starts this test binary again for this test, with `LARP_GPU_TIMING`
    /// set to `value` (the switch is read once per process, so each value is
    /// tried in a process of its own), and returns what it printed if it
    /// did not pass.
    fn child(value: &str, expect: &str) -> Result<(), String> {
        crate::test_support::run_child_test(
            "host::tests::timing_switch_tests::timing_reads_its_words",
            &[],
            &[(EXPECT, expect), ("LARP_GPU_TIMING", value)],
        )
    }

    /// `LARP_GPU_TIMING=0`, `off`, `false`, `no` and an empty value leave
    /// late submission on, as unset does, where they once turned it off in
    /// every build; `1` and `on` turn it off.
    #[test]
    fn timing_reads_its_words() {
        match std::env::var(EXPECT).as_deref() {
            Ok("on") => {
                assert!(super::timing_on(), "timing_on");
                assert!(!super::late(), "late");
            }
            Ok("off") => {
                assert!(!super::timing_on(), "timing_on");
                assert!(super::late(), "late");
            }
            Ok(other) => panic!("{EXPECT} is {other:?}"),
            Err(_) => {
                for value in ["0", "off", "false", "no", ""] {
                    child(value, "off")
                        .unwrap_or_else(|said| panic!("{value:?} did not read as off:\n{said}"));
                }
                for value in ["1", "on"] {
                    child(value, "on")
                        .unwrap_or_else(|said| panic!("{value:?} did not read as on:\n{said}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod initialized_host_tests {
    use super::initialized;
    use std::sync::OnceLock;

    #[test]
    fn optional_lookup_does_not_initialize_the_cell() {
        let cell = OnceLock::<Option<u8>>::new();
        assert_eq!(initialized(&cell), None);
        assert!(cell.get().is_none());
        cell.set(Some(7)).expect("set test host");
        assert_eq!(initialized(&cell), Some(&7));
    }
}

#[cfg(test)]
pub(crate) mod pix_test_support {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{offset_of, size_of};
    use std::sync::Arc;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum MockListPixOp {
        SetMarker(String),
        BeginEvent(String),
        EndEvent,
        Close,
    }

    const VTBL_SLOTS: usize = size_of::<ID3D12GraphicsCommandList7_Vtbl>() / size_of::<*const ()>();
    const SLOT_ADD_REF: usize = 1;
    const SLOT_RELEASE: usize = 2;
    const SLOT_CLOSE: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, Close) / size_of::<*const ()>();
    const SLOT_OM_SET_RENDER_TARGETS: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, OMSetRenderTargets) / size_of::<*const ()>();
    const SLOT_SET_MARKER: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, SetMarker) / size_of::<*const ()>();
    const SLOT_BEGIN_EVENT: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, BeginEvent) / size_of::<*const ()>();
    const SLOT_END_EVENT: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, EndEvent) / size_of::<*const ()>();

    #[repr(C)]
    struct MockD3D12List {
        vtbl: *const [*const (); VTBL_SLOTS],
        refs: AtomicU32,
        ops: Arc<Mutex<Vec<MockListPixOp>>>,
        failures: Arc<Mutex<Vec<String>>>,
    }

    pub(crate) struct MockListLog {
        pub(crate) ops: Arc<Mutex<Vec<MockListPixOp>>>,
        pub(crate) failures: Arc<Mutex<Vec<String>>>,
    }

    impl MockListLog {
        pub(crate) fn assert_no_failures(&self) {
            let failures = self.failures.lock_or_poison();
            assert!(
                failures.is_empty(),
                "mock D3D12 command list failures: {failures:?}"
            );
        }
    }

    fn decode_wide_arg(metadata: u32, data: *const c_void, size: u32) -> Result<String, String> {
        if metadata != 0 {
            return Err(format!(
                "host list must forward UTF-16LE (metadata 0), got {metadata}"
            ));
        }
        if data.is_null() || size < 2 || !size.is_multiple_of(2) {
            return Err(format!(
                "invalid wide marker buffer: is_null={}, size={size}",
                data.is_null()
            ));
        }
        // SAFETY: checked non-null and even `size >= 2` matching UTF-16LE buffer.
        let units = unsafe { std::slice::from_raw_parts(data.cast::<u16>(), (size / 2) as usize) };
        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        Ok(String::from_utf16_lossy(&units[..end]))
    }

    unsafe extern "system" fn mock_add_ref(this: *mut c_void) -> u32 {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        obj.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn mock_release(this: *mut c_void) -> u32 {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(unsafe { Box::from_raw(this.cast::<MockD3D12List>()) });
        }
        prev - 1
    }

    unsafe extern "system" fn mock_close(this: *mut c_void) -> windows::core::HRESULT {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        obj.ops.lock_or_poison().push(MockListPixOp::Close);
        windows::core::HRESULT(0)
    }

    unsafe extern "system" fn mock_om_set_render_targets(
        _this: *mut c_void,
        _num: u32,
        _rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        _single_handle: i32,
        _dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
    }

    unsafe extern "system" fn mock_set_marker(
        this: *mut c_void,
        metadata: u32,
        data: *const c_void,
        size: u32,
    ) {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        match decode_wide_arg(metadata, data, size) {
            Ok(text) => obj
                .ops
                .lock_or_poison()
                .push(MockListPixOp::SetMarker(text)),
            Err(err) => obj
                .failures
                .lock_or_poison()
                .push(format!("SetMarker: {err}")),
        }
    }

    unsafe extern "system" fn mock_begin_event(
        this: *mut c_void,
        metadata: u32,
        data: *const c_void,
        size: u32,
    ) {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        match decode_wide_arg(metadata, data, size) {
            Ok(text) => obj
                .ops
                .lock_or_poison()
                .push(MockListPixOp::BeginEvent(text)),
            Err(err) => obj
                .failures
                .lock_or_poison()
                .push(format!("BeginEvent: {err}")),
        }
    }

    unsafe extern "system" fn mock_end_event(this: *mut c_void) {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        obj.ops.lock_or_poison().push(MockListPixOp::EndEvent);
    }

    unsafe extern "system" fn mock_unexpected(this: *mut c_void) -> usize {
        if !this.is_null() {
            let obj = unsafe { &*this.cast::<MockD3D12List>() };
            obj.failures
                .lock_or_poison()
                .push("unexpected D3D12 command list vtable call in unit test".to_owned());
        }
        0
    }

    const fn build_mock_vtbl() -> [*const (); VTBL_SLOTS] {
        let mut t = [mock_unexpected as *const (); VTBL_SLOTS];
        t[SLOT_ADD_REF] = mock_add_ref as *const ();
        t[SLOT_RELEASE] = mock_release as *const ();
        t[SLOT_CLOSE] = mock_close as *const ();
        t[SLOT_OM_SET_RENDER_TARGETS] = mock_om_set_render_targets as *const ();
        t[SLOT_SET_MARKER] = mock_set_marker as *const ();
        t[SLOT_BEGIN_EVENT] = mock_begin_event as *const ();
        t[SLOT_END_EVENT] = mock_end_event as *const ();
        t
    }

    #[repr(C)]
    struct SyncVtbl([*const (); VTBL_SLOTS]);
    unsafe impl Sync for SyncVtbl {}

    static MOCK_VTBL: SyncVtbl = SyncVtbl(build_mock_vtbl());

    /// Builds a standalone [`HostList`] backed by an in-memory COM vtable so
    /// list PIX marker/depth/close unit tests never create a hardware D3D12 device.
    pub(crate) fn mock_host_list() -> (HostList, MockListLog) {
        let ops = Arc::new(Mutex::new(Vec::new()));
        let failures = Arc::new(Mutex::new(Vec::new()));
        let raw = Box::into_raw(Box::new(MockD3D12List {
            vtbl: &raw const MOCK_VTBL.0,
            refs: AtomicU32::new(3),
            ops: Arc::clone(&ops),
            failures: Arc::clone(&failures),
        }));
        let list = unsafe { ID3D12GraphicsCommandList::from_raw(raw.cast()) };
        let list_base = unsafe { ID3D12CommandList::from_raw(raw.cast()) };
        let list7 = unsafe { ID3D12GraphicsCommandList7::from_raw(raw.cast()) };
        let host_list = HostList {
            list,
            list_base,
            list7,
            deferred: Mutex::default(),
            held_lately: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            scratch: Mutex::default(),
            named: Mutex::default(),
            entries: Mutex::default(),
            away: Mutex::default(),
            has_away: std::sync::atomic::AtomicBool::new(false),
            has_barrier: std::sync::atomic::AtomicBool::new(false),
            discarded: std::sync::atomic::AtomicBool::new(false),
            entered_pooled_unsynced: std::sync::atomic::AtomicBool::new(false),
            entered_pooled: Mutex::default(),
            heap_stamp: std::sync::atomic::AtomicU64::new(0),
            title: false,
            dirty: std::sync::atomic::AtomicBool::new(false),
            twins: Mutex::default(),
            pass_state: std::sync::atomic::AtomicBool::new(false),
            uses_changed: std::sync::atomic::AtomicU64::new(0),
            texture_writes: std::sync::atomic::AtomicU64::new(0),
            prelude: OnceLock::new(),
            behind: OnceLock::new(),
            leases: Mutex::new([None, None, None]),
            has_list_lease: std::sync::atomic::AtomicBool::new(false),
            pipelines: Mutex::default(),
            budget: Mutex::default(),
            indirect_args: Mutex::default(),
            card_constants: Mutex::default(),
            card_reads: Mutex::default(),
            rt_read: std::sync::atomic::AtomicBool::new(false),
            rt_write: std::sync::atomic::AtomicBool::new(false),
            repeat: std::sync::atomic::AtomicU8::new(0),
            hudless: std::sync::atomic::AtomicU64::new(0),
            card_fills: Mutex::default(),
            card_declared: Mutex::default(),
            card_closed: Mutex::default(),
            id: std::sync::atomic::AtomicU64::new(fresh_id()),
            refresh_epoch: std::sync::atomic::AtomicU64::new(0),
            _alive: Counted::new(),
            queries: crate::query::OnList::default(),
            zones: crate::cardzones::OnList::default(),
            notes: Mutex::default(),
            pix_depth: AtomicU32::new(0),
            sparse_flags: std::sync::atomic::AtomicU16::new(0),
            #[cfg(feature = "diagnostics")]
            stamps: OnceLock::new(),
            #[cfg(feature = "diagnostics")]
            barrier_marks: Mutex::default(),
        };
        (host_list, MockListLog { ops, failures })
    }

    #[test]
    fn host_list_pix_depth_tracks_scopes_and_balances_unclosed_begins_on_close() {
        let (host_list, log) = mock_host_list();
        assert_eq!(host_list.pix_depth(), 0);

        // Unmatched EndEvent at depth 0 is a no-op and never underflows.
        host_list.pix_end_event();
        assert_eq!(host_list.pix_depth(), 0);
        assert!(log.ops.lock().unwrap().is_empty());

        host_list.pix_begin_event("Frame");
        host_list.pix_set_marker("Checkpoint");
        host_list.pix_begin_event("GBuffer");
        host_list.pix_begin_event("Opaque");
        assert_eq!(host_list.pix_depth(), 3);

        // Close one inner scope explicitly, leaving 2 unclosed BeginEvents.
        host_list.pix_end_event();
        assert_eq!(host_list.pix_depth(), 2);

        // Closing the HostList emits 2 matching EndEvents right before Close
        // and resets pix_depth to 0.
        host_list.close();
        assert_eq!(host_list.pix_depth(), 0);
        log.assert_no_failures();
        assert_eq!(
            *log.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::SetMarker("Checkpoint".to_owned()),
                MockListPixOp::BeginEvent("GBuffer".to_owned()),
                MockListPixOp::BeginEvent("Opaque".to_owned()),
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::Close,
            ]
        );
    }

    #[test]
    fn skippable_after_steps_guards_barriers_queries_and_preserves_untouched() {
        let (mut host_list, _log) = mock_host_list();
        assert!(!host_list.is_title());
        assert!(host_list.untouched());
        assert!(host_list.skippable_after_steps());

        host_list.mark_title();
        assert!(host_list.is_title());

        // Buffer/global barriers guard `skippable_after_steps()` without altering
        // `untouched()` (so `list.rs` cut/end_at_write/taking keep main's semantics).
        host_list.noted_barrier();
        assert!(host_list.untouched());
        assert!(!host_list.skippable_after_steps());

        host_list.clear();
        assert!(host_list.skippable_after_steps());

        // Occlusion query activity guards `skippable_after_steps()` without altering
        // `untouched()`, and clears on query reset.
        host_list.queries().mark_touched_for_test();
        assert!(host_list.untouched());
        assert!(!host_list.skippable_after_steps());

        crate::query::reset(&host_list);
        assert!(host_list.skippable_after_steps());

        // Atomic lease presence mirrors `leases[LEASE_LIST]`.
        assert!(host_list.released());
        host_list.has_list_lease.store(true, Ordering::Release);
        assert!(!host_list.released());
        host_list.release();
        assert!(host_list.released());

        // LIST_SPARSE_NAMED guards both `untouched()` and `skippable_after_steps()`,
        // and clears cleanly on `clear()`.
        host_list
            .sparse_flags
            .fetch_or(LIST_SPARSE_NAMED | LIST_SPARSE_ENTRIES, Ordering::Release);
        assert!(!host_list.untouched());
        assert!(!host_list.skippable_after_steps());
        host_list.clear();
        assert!(host_list.untouched());
        assert!(host_list.skippable_after_steps());
        assert_eq!(
            host_list.sparse_flags.load(Ordering::Acquire)
                & (LIST_SPARSE_NAMED | LIST_SPARSE_ENTRIES),
            0
        );
    }

    #[test]
    fn spare_pool_enforces_bound_bucket_matching_and_idle_trim() {
        let mut spare = Spare::<u32>::new();
        assert!(spare.give(1, 64 << 10, 128 << 10, 1_000).is_none());
        assert!(spare.give(2, 64 << 10, 128 << 10, 2_000).is_none());
        assert_eq!(spare.give(3, 64 << 10, 128 << 10, 3_000), Some(3));
        assert_eq!(spare.bytes, 128 << 10);

        assert_eq!(spare.take(64 << 10), Some(2));
        assert!(spare.give(4, 128 << 10, 256 << 10, 5_000).is_none());
        assert_eq!(spare.take_bucket(64 << 10, 64 << 10), Some((1, 64 << 10)));
        assert_eq!(spare.take_bucket(64 << 10, 64 << 10), Some((4, 128 << 10)));
        assert_eq!(spare.bytes, 0);

        assert!(spare.give(10, 1 << 20, 4 << 20, 1_000).is_none());
        assert!(spare.give(20, 1 << 20, 4 << 20, 15_000).is_none());
        let trimmed = spare.trim_idle(16_000, 10_000);
        assert_eq!(trimmed, vec![10]);
        assert_eq!(spare.bytes, 1 << 20);
        assert_eq!(spare.take_any(), Some(20));
    }

    #[test]
    fn host_list_release_into_resets_scratch_cursor_without_leaving_chunks_behind() {
        let (host_list, _log) = mock_host_list();
        {
            let mut scratch = host_list.scratch.lock().unwrap();
            scratch.current = 3;
            scratch.used = 4096;
        }
        host_list.mark_sparse(LIST_SPARSE_SCRATCH, Ordering::Release);
        let mut batched = Vec::new();
        let mut leases = Vec::new();
        host_list.release_into(&mut batched, &mut leases);
        let scratch = host_list.scratch.lock().unwrap();
        assert_eq!(scratch.current, 0);
        assert_eq!(scratch.used, 0);
        assert!(scratch.chunks.is_empty());
        assert!(batched.is_empty());
        assert!(leases.is_empty());
        assert_eq!(host_list.scratch_kept(), 0);
    }

    #[test]
    fn host_list_mark_sparse_guards_deferred_and_scratch_flags() {
        let (host_list, _log) = mock_host_list();
        assert_eq!(host_list.sparse_flags.load(Ordering::Acquire), 0);
        assert!(!host_list.ends_at_write());
        assert!(host_list.wrote().is_empty());
        assert!(host_list.readback_writes().is_empty());
        assert_eq!(host_list.scratch_kept(), 0);
        // Read-only queries must not dirty LIST_SPARSE_DEFERRED.
        assert_eq!(
            host_list.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED,
            0
        );

        host_list.end_at_write();
        assert_ne!(
            host_list.sparse_flags.load(Ordering::Acquire) & LIST_SPARSE_DEFERRED,
            0
        );
        assert!(host_list.ends_at_write());
        host_list.clear();
        assert_eq!(host_list.sparse_flags.load(Ordering::Acquire), 0);
        assert!(!host_list.ends_at_write());
    }

    #[test]
    fn host_list_clear_reuses_small_containers_and_shrinks_oversized_ones() {
        let (host_list, _log) = mock_host_list();

        let over_entries = (KEEP_BYTES / std::mem::size_of::<(usize, usize, usize)>()) + 64;
        host_list
            .card_reads
            .lock()
            .unwrap()
            .extend((0..over_entries).map(|i| (i, i, i + 1)));
        assert!(
            host_list.card_reads.lock().unwrap().capacity()
                * std::mem::size_of::<(usize, usize, usize)>()
                > KEEP_BYTES
        );

        let over_notes = (KEEP_BYTES / std::mem::size_of::<Note>()) + 64;
        host_list
            .notes
            .lock()
            .unwrap()
            .extend((0..over_notes).map(|i| (format!("draw_{i}"), None)));
        assert!(
            host_list.notes.lock().unwrap().capacity() * std::mem::size_of::<Note>() > KEEP_BYTES
        );

        let away_cap = {
            let mut away = host_list.away.lock().unwrap();
            away.reserve(8);
            away.capacity()
        };
        host_list.pipelines.lock().unwrap().insert("pso_a".into());
        host_list.sparse_flags.fetch_or(
            LIST_SPARSE_CARD_READS | LIST_SPARSE_NOTES | LIST_SPARSE_PIPELINES,
            Ordering::Relaxed,
        );

        host_list.clear();

        assert_eq!(host_list.card_reads.lock().unwrap().capacity(), 0);
        assert_eq!(host_list.notes.lock().unwrap().capacity(), 0);
        assert_eq!(host_list.away.lock().unwrap().capacity(), away_cap);
        assert!(host_list.pipelines.lock().unwrap().is_empty());

        host_list.card_reads.lock().unwrap().reserve(16);
        let retained_cap = host_list.card_reads.lock().unwrap().capacity();
        host_list.card_reads.lock().unwrap().push((1, 2, 3));
        host_list
            .sparse_flags
            .fetch_or(LIST_SPARSE_CARD_READS, Ordering::Relaxed);
        host_list.clear();
        assert_eq!(
            host_list.card_reads.lock().unwrap().capacity(),
            retained_cap
        );
        assert!(host_list.card_reads.lock().unwrap().is_empty());

        // Verify FastMap/BTreeSet `Reuse` threshold behavior directly as well.
        let mut small_map: FastMap<usize, u64> = FastMap::default();
        small_map.reserve(16);
        let small_map_cap = small_map.capacity();
        small_map.insert(1, 2);
        small_map.reuse();
        assert!(small_map.is_empty());
        assert_eq!(small_map.capacity(), small_map_cap);

        let mut huge_map: FastMap<usize, [u64; 4]> = FastMap::default();
        let over_map = (KEEP_BYTES / std::mem::size_of::<(usize, [u64; 4])>()) + 64;
        for i in 0..over_map {
            huge_map.insert(i, [i as u64; 4]);
        }
        assert!(huge_map.capacity() * std::mem::size_of::<(usize, [u64; 4])>() > KEEP_BYTES);
        huge_map.reuse();
        assert_eq!(huge_map.capacity(), 0);
    }

    #[test]
    fn harvest_and_zero_budget_collects_telemetry_and_clears_words() {
        let mut words = [0u32; 10];
        words[0] = 42;
        words[1] = 17;
        words[2] = 99;
        words[5] = 3;
        words[6] = 4;
        words[7] = 5;
        words[8] = 6;
        words[9] = 7;

        let _serial = crate::host::wait_test_support::harvest_serial();
        let prev_mesh_all = MESH_GROUPS[1].load(Ordering::Relaxed);
        let prev_note0 = CLAMP_NOTES[0].load(Ordering::Relaxed);
        let prev_note1 = CLAMP_NOTES[1].load(Ordering::Relaxed);

        // SAFETY: `words` is valid for 10 `u32` words.
        unsafe { harvest_and_zero_budget(words.as_mut_ptr() as usize) };

        assert_eq!(words, [0u32; 10]);
        assert!(MESH_GROUPS[0].load(Ordering::Relaxed) >= 17);
        assert!(MESH_GROUPS[1].load(Ordering::Relaxed) >= prev_mesh_all + 99);
        assert!(BUDGET_SPENT[0].load(Ordering::Relaxed) >= 42);
        assert!(CLAMP_NOTES[0].load(Ordering::Relaxed) >= prev_note0 + 3);
        assert!(CLAMP_NOTES[1].load(Ordering::Relaxed) >= prev_note1 + 4);

        // Second call on all-zero words leaves everything zero without panics.
        unsafe { harvest_and_zero_budget(words.as_mut_ptr() as usize) };
        assert_eq!(words, [0u32; 10]);
    }
}

#[cfg(test)]
mod nvidia_driver_version_tests {
    use super::Host;

    #[test]
    fn decodes_the_public_version_from_the_umd_build_components() {
        // UMD 32.0.15.7628 is NVIDIA public driver version 576.28.
        assert_eq!(
            Host::nvidia_driver_version_from_umd(0x0020_0000_000f_1dcc),
            57_628
        );
        // UMD 31.0.15.4617 is NVIDIA public driver version 546.17.
        assert_eq!(
            Host::nvidia_driver_version_from_umd(0x001f_0000_000f_1209),
            54_617
        );
        // UMD 32.0.16.1664 is NVIDIA public driver version 616.64 (pins the build digit).
        assert_eq!(
            Host::nvidia_driver_version_from_umd(0x0020_0000_0010_0680),
            61_664
        );
    }
}

#[cfg(test)]
mod fault_address_tests {
    use super::*;

    #[test]
    fn a_fault_cut_to_48_bits_reads_as_the_sign_extended_address() {
        // The B580 report in #2246: DRED lists the allocation at the full
        // address and gives the fault without its top 16 bits.
        assert_eq!(
            sign_extended_fault(0xb802_1004_0000),
            Some(0xffff_b802_1004_0000)
        );
        assert_eq!(
            sign_extended_fault(0x8000_0000_0000),
            Some(0xffff_8000_0000_0000)
        );
        assert_eq!(sign_extended_fault(0xffff_ffff_ffff), Some(u64::MAX));
    }

    #[test]
    fn other_faults_are_taken_as_they_are() {
        // Below bit 47 (NVIDIA, AMD), already sign-extended, or past
        // 48 bits without the extension: nothing to undo.
        for va in [
            0x1_2345_6000,
            0x7fff_ffff_ffff,
            0xffff_b802_1004_0000,
            0x1_8000_0000_0000,
        ] {
            assert_eq!(sign_extended_fault(va), None, "{va:#x}");
        }
    }

    #[test]
    fn the_extended_fault_lands_inside_the_source_it_was_cut_from() {
        let source = (0xffff_b802_1000_0000, 0x10_0000);
        let raw = 0xb802_1004_0000;
        assert!(fault_in(raw, source).ends_with("below its source)"));
        let va = sign_extended_fault(raw).unwrap_or(raw);
        assert_eq!(fault_in(va, source), " (fault at source +0x40000)");
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn gpu_upload_uav_heap_supports_lead_and_aliased_grid_placement() {
        let Some(host) = super::host() else {
            assert!(
                std::env::var_os("CI").is_none(),
                "D3D12 host unavailable in CI"
            );
            return;
        };
        const LEAD: u64 = 2 << 16;
        const SIZE: u64 = 4 << 16;
        let Some((main_buf, heap, mapped)) =
            host.uav_gpu_upload_buffer_in_heap(crate::hostmem::Pool::FedHeap, SIZE, LEAD)
        else {
            // Adapter does not advertise native `D3D12_HEAP_TYPE_GPU_UPLOAD`.
            return;
        };
        // Write a known pattern at offset 0x100 of `main_buf` (which sits at heap offset LEAD + 0x100).
        let sentinel: [u8; 32] = std::array::from_fn(|i| 0xA0u8.wrapping_add(i as u8));
        // SAFETY: `mapped` covers `SIZE` bytes of the mapped `GPU_UPLOAD` buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(sentinel.as_ptr(), mapped.add(0x100), sentinel.len());
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
        }
        // Place an aliased UAV buffer at heap offset `1 << 16` (matching `Shadow::on_element`),
        // so `main_buf + 0x100` lies at `alias + (1 << 16) + 0x100`.
        let alias = host
            .uav_buffer_from(&heap, 1 << 16, SIZE + (1 << 16))
            .expect("aliased UAV buffer placement in GPU_UPLOAD heap must succeed");

        // Copy those 32 bytes from `alias` into a readback buffer on the GPU and verify visibility.
        let readback = host
            .read_back_buffer(crate::hostmem::Pool::ReadBack, 64)
            .expect("readback buffer");
        let list = host
            .closed_list(crate::allocators::DIRECT)
            .expect("direct list");
        let lease = crate::allocators::open(crate::allocators::DIRECT, &list).expect("open list");
        // SAFETY: valid open list and live buffers.
        let fence_val = unsafe {
            list.CopyBufferRegion(
                &readback,
                0,
                &alias,
                (1 << 16) + 0x100,
                sentinel.len() as u64,
            );
            list.Close().expect("close list");
            let mut submitted = host.submitted.lock_or_poison();
            host.send_lists(&mut submitted, crate::queues::GRAPHICS, &[list.cast().ok()])
                .expect("execute list")
        };
        let fence = &host.fences[crate::queues::GRAPHICS];
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        // SAFETY: plain fence completion query.
        while unsafe { fence.GetCompletedValue() } < fence_val {
            assert!(std::time::Instant::now() < deadline, "GPU copy timed out");
            std::thread::yield_now();
        }
        let mut rb_ptr = std::ptr::null_mut();
        let read_range = D3D12_RANGE {
            Begin: 0,
            End: sentinel.len(),
        };
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        let mut got = [0u8; 32];
        // SAFETY: GPU finished copying into `readback`; mapping and unmapping `read_range`.
        unsafe {
            readback
                .Map(0, Some(&read_range), Some(&mut rb_ptr))
                .expect("map readback");
            std::ptr::copy_nonoverlapping(rb_ptr as *const u8, got.as_mut_ptr(), got.len());
            readback.Unmap(0, Some(&empty));
        }
        assert_eq!(
            got, sentinel,
            "CPU write into GPU_UPLOAD fed heap must be visible via aliased placed UAV buffer"
        );
        drop(lease);
        drop(list);
        drop(readback);
        drop(alias);
        drop(main_buf);
        drop(heap);
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn ownedslab_gpu_upload_placement_maps_and_is_gpu_visible() {
        let Some(host) = super::host() else {
            assert!(
                std::env::var_os("CI").is_none(),
                "D3D12 host unavailable in CI"
            );
            return;
        };
        if !host.gpu_upload_supported() {
            return;
        }
        const SIZE: u64 = 1 << 16;
        let (heap, offset, _needs_zero, placed) = crate::ownedslab::place_gpu_upload(SIZE)
            .expect("place_gpu_upload must succeed on GPU_UPLOAD adapter");
        let buf = host
            .uav_buffer_from(&heap, offset, SIZE)
            .expect("uav_buffer_from on GPU_UPLOAD ownedslab");
        assert!(crate::poolheap::hold(&buf, &heap));
        let ptr =
            Host::map_write_only(&buf).expect("map_write_only on GPU_UPLOAD ownedslab buffer");
        crate::ownedslab::attach(&buf, placed);

        let sentinel: [u8; 32] = std::array::from_fn(|i| 0x5Au8 ^ (i as u8));
        // SAFETY: `ptr` maps `SIZE` writable bytes of `buf`.
        unsafe {
            std::ptr::copy_nonoverlapping(sentinel.as_ptr(), ptr.add(0x40), sentinel.len());
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
        }

        let readback = host
            .read_back_buffer(crate::hostmem::Pool::ReadBack, 64)
            .expect("readback buffer");
        let list = host
            .closed_list(crate::allocators::DIRECT)
            .expect("direct list");
        let lease = crate::allocators::open(crate::allocators::DIRECT, &list).expect("open list");
        // SAFETY: valid open list and live buffers.
        let fence_val = unsafe {
            list.CopyBufferRegion(&readback, 0, &buf, 0x40, sentinel.len() as u64);
            list.Close().expect("close list");
            let mut submitted = host.submitted.lock_or_poison();
            host.send_lists(&mut submitted, crate::queues::GRAPHICS, &[list.cast().ok()])
                .expect("execute list")
        };
        let fence = &host.fences[crate::queues::GRAPHICS];
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        // SAFETY: plain fence query.
        while unsafe { fence.GetCompletedValue() } < fence_val {
            assert!(std::time::Instant::now() < deadline, "GPU copy timed out");
            std::thread::yield_now();
        }
        let mut rb_ptr = std::ptr::null_mut();
        let read_range = D3D12_RANGE {
            Begin: 0,
            End: sentinel.len(),
        };
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        let mut got = [0u8; 32];
        // SAFETY: GPU finished copying into `readback`.
        unsafe {
            readback
                .Map(0, Some(&read_range), Some(&mut rb_ptr))
                .expect("map readback");
            std::ptr::copy_nonoverlapping(rb_ptr as *const u8, got.as_mut_ptr(), got.len());
            readback.Unmap(0, Some(&empty));
        }
        assert_eq!(
            got, sentinel,
            "CPU write into GPU_UPLOAD ownedslab buffer must be visible to GPU"
        );
        drop(lease);
        drop(list);
        drop(readback);
        drop(buf);
        drop(heap);
    }
}
