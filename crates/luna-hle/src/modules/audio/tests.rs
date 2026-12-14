use super::*;

#[test]
fn heap_range_check_rejects_overflow_and_out_of_bounds() {
    assert!(heap_range_fits(16, 8, 8));
    assert!(heap_range_fits(16, 16, 0));
    assert!(!heap_range_fits(16, 8, 9));
    assert!(!heap_range_fits(16, usize::MAX - 7, 16));
}

#[test]
fn heap_failed_reserve_leaves_a_bare_heap_uncreated() {
    let mut heap = Heap::default();
    // No range fits a size that wraps past the device address space.
    assert_eq!(heap.reserve(u32::MAX, 16), None);
    assert!(!heap.created, "a failed reserve must not create the heap");
    assert!(heap.free.is_empty(), "nor seed the free ranges");
}

#[test]
fn heap_reserve_rollback_merges_the_range_back() {
    let mut heap = Heap::default();
    let apu = heap
        .reserve(0x1000, 0x1000)
        .expect("the virtual range fits");
    assert!(heap.created);
    heap.rollback(apu, 0x1000);
    // The rolled-back range merges with what followed it: one range.
    assert_eq!(
        heap.free.iter().collect::<Vec<_>>(),
        vec![(&APU_BASE, &u32::MAX)]
    );
}

#[test]
fn heap_double_reserve_of_the_whole_range_finds_no_second_range() {
    let mut heap = Heap::default();
    let whole = u32::MAX - APU_BASE;
    assert_eq!(heap.reserve(whole, 16), Some(APU_BASE));
    // Nothing is left: a second reserve finds no range.
    assert_eq!(heap.reserve(16, 16), None);
    assert!(heap.created);
}

#[test]
fn audio_lock_is_off_until_asked() {
    assert_eq!(AUDIO_LOCK_ENV, "AUDIO_LOCK");
    assert!(!luna_core::config::parse_bool_default_off(None));
    assert!(!luna_core::config::parse_bool_default_off(Some("")));
    assert!(!luna_core::config::parse_bool_default_off(Some("0")));
    assert!(!luna_core::config::parse_bool_default_off(Some(" off ")));
    assert!(!luna_core::config::parse_bool_default_off(Some("False")));
    assert!(luna_core::config::parse_bool_default_off(Some("1")));
    assert!(luna_core::config::parse_bool_default_off(Some("on")));
    assert!(luna_core::config::parse_bool_default_off(Some("TRUE")));
}

#[test]
fn the_coprocessor_table_has_room_after_its_last_method() {
    let bytes = size_of::<AcpMethods>();
    assert!(bytes >= (6 + 8) * 8, "{bytes} bytes of table");
    let table = std::ptr::from_ref(&ACP_METHODS).cast::<*const ()>();
    let mut seen = Vec::new();
    for index in 6..6 + 8 {
        // SAFETY: a `repr(C)` table of function pointers, of at least this many.
        let entry = unsafe { table.add(index).read() };
        assert!(!entry.is_null(), "entry {index}");
        assert!(!seen.contains(&entry), "entry {index} repeats");
        seen.push(entry);
        type Spare = extern "system" fn(*mut Acp) -> HRESULT;
        // SAFETY: a spare entry, which takes the object and returns a result.
        let spare: Spare = unsafe { std::mem::transmute(entry) };
        assert_eq!(
            spare(std::ptr::null_mut()),
            crate::modules::xasync::E_NOTIMPL
        );
    }
}

#[test]
fn heap_maps_every_byte_of_a_block() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
    assert!(apu != 0 && apu.is_multiple_of(128));
    let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
    assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
    assert!(ApuIsVirtualAddressValid(ptr, 128));
    assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
    ApuFree(ptr);
    assert_eq!(ApuMapVirtualAddress(ptr), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
}

/// The context arrays and the heap exist once per process: tests that
/// allocate from them run one at a time (a concurrent allocation could
/// take a freed range a test expects back).
static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

#[test]
fn heap_reuses_freed_addresses() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut a, mut b, mut c) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
    assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
    assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
    ApuFree(a);
    assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
    // First fit takes the freed range from its start, exactly.
    assert_eq!(apu_c, apu_a);
    assert_eq!(
        ApuMapApuAddress(apu_b + 8),
        b.cast::<u8>().wrapping_add(8).cast()
    );
    assert!(ApuMapApuAddress(0).is_null());
    assert_eq!(
        ApuCreateHeap(64 << 20, 0),
        0x8ACA_0001_u32 as i32,
        "too late"
    );
    ApuFree(b);
    ApuFree(c);
}

/// The state of each heap counts what was allocated from it. (Other
/// tests share the heap, so the counts are lower bounds.)
#[test]
fn heap_state_counts_each_heap() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut ptr = std::ptr::null_mut();
    assert_eq!(ApuAlloc(&mut ptr, std::ptr::null_mut(), 100, 64, 2), S_OK);
    let mut state = ApuHeapState::default();
    assert_eq!(ApuHeapGetState(&mut state, 2), S_OK);
    assert!(
        state.allocations >= 1 && state.bytes_allocated >= 100,
        "{state:?}"
    );
    assert_eq!(ApuHeapGetState(&mut state, 3), E_INVALIDARG);
    assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
    assert_eq!(size_of::<ApuHeapState>(), 20);
    ApuFree(ptr);
}

/// Two packets of three silent mono frames each: a fixed one-subframe
/// layout, no transmitted coefficients.
fn silent_stream() -> Vec<u8> {
    let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
    let mut put = |at: usize, value: u32, width: usize| {
        for i in 0..width {
            let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    for packet in 0..2 {
        let base = packet * xma::PACKET_BYTES * 8;
        put(base, 3 << 26, 32);
        for frame in 0..3 {
            let at = base + 32 + frame * 31;
            put(at, 31, 15); // length
            put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
            put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
        }
    }
    data
}

fn observed_context(index: u32) -> ContextWords {
    let xma = xma();
    let ring = lock(&xma.slots[index as usize].ring);
    xma.context(index).unwrap().snapshot(&ring)
}

fn set_context_field(index: u32, word: usize, shift: u32, bits: u32, value: u32) {
    let xma = xma();
    let _ring = lock(&xma.slots[index as usize].ring);
    xma.context(index)
        .unwrap()
        .set_field(word, shift, bits, value);
}

/// Run real decoding while the mixer's read command updates the same
/// context. Also run this under ThreadSanitizer: progress alone does
/// not detect unsynchronized volatile reads/writes of shared words.
#[test]
fn xma_decode_and_mixer_reads_share_context_safely() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: the input allocation holds both packets.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(
        ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2),
        S_OK
    );
    let mut voice = queued_voice(0);
    voice.ended = false;
    let state = std::sync::Arc::new(Xma {
        array: words.as_mut_ptr() as usize,
        slots: vec![Slot {
            voice: Mutex::new(Some(voice)),
            ring: Mutex::new(Taken::default()),
            state: AtomicU8::new(SLOT_ACTIVE),
        }],
    });
    let context = state.context(0).unwrap();
    context.set(0, 2 | 20 << 12 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, 63);
    context.set(5, input_apu);
    context.set(7, output_apu);
    let start = std::sync::Arc::new(std::sync::Barrier::new(2));
    let decoder = state.clone();
    let decoder_start = start.clone();
    let worker = std::thread::spawn(move || {
        decoder_start.wait();
        let mut busy = Vec::new();
        for _ in 0..1000 {
            decoder.pump(&mut busy);
            #[cfg(feature = "diagnostics")]
            voice_log(&decoder);
            std::thread::yield_now();
        }
    });
    start.wait();
    for _ in 0..1000 {
        state.advance_read(0, 1);
        std::thread::yield_now();
    }
    worker.join().unwrap();
    assert_eq!(lock(&state.slots[0].ring).blocks, 1000);
    assert!(lock(&state.slots[0].voice).as_ref().unwrap().trace.frames > 0);
    ApuFree(input);
    ApuFree(output);
}

#[test]
fn xma_snapshot_keeps_format_and_merges_only_changed_fields() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = Xma {
        array: words.as_mut_ptr() as usize,
        slots: vec![Slot::default()],
    };
    let mut context = state.context(0).unwrap();
    context.set(0, 2 | 1 << 20 | 4 << 22 | 3 << 27);
    // Input 1 size, loop end/start skips, initial skip, 48 kHz stereo;
    // the output starts full (writable is clear).
    context.set(1, 3 | 2 << 12 | 5 << 17 | 2 << 24 | 3 << 27 | 1 << 29);
    let mut decoding = DecoderContext::new(context, &state.slots[0].ring);
    // The snapshot is alive, but holds no ring guard: the mixer can
    // free a block and set writable immediately.
    state.advance_read(0, 1);
    {
        let _ring = lock(&state.slots[0].ring);
        // Model live changes after the snapshot was taken.
        context.set_field(0, 0, 12, 9);
        context.set_field(0, 27, 5, 2);
    }
    decoding.set_field(0, 20, 1, 0);
    let live = context.snapshot(&lock(&state.slots[0].ring));
    assert_eq!(decoding.channels(), 2);
    assert_eq!(decoding.rate(), 48_000);
    assert_eq!(decoding.field(1, 0, 12), 3);
    assert_eq!(decoding.field(1, 12, 2), 2);
    assert_eq!(decoding.field(1, 17, 3), 5);
    assert_eq!(decoding.field(1, 24, 3), 2);
    assert_eq!(
        decoding.field(1, 31, 1),
        0,
        "format reads use the private snapshot"
    );
    assert_eq!(live.field(1, 31, 1), 1, "the mixer's update survives");
    assert_eq!(live.field(9, 0, 5), 1);
    assert_eq!(live.field(0, 20, 1), 0, "decoder change was applied");
    assert_eq!(
        live.field(0, 0, 12),
        9,
        "unrelated live fields were not overwritten"
    );
    assert_eq!(live.field(0, 27, 5), 2);
}

#[test]
fn xma_publication_uses_the_live_read_position() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = Xma {
        array: words.as_mut_ptr() as usize,
        slots: vec![Slot::default()],
    };
    let context = state.context(0).unwrap();
    context.set(0, 4 << 22 | 3 << 27);
    context.set(1, 1 << 31);
    let ring = &state.slots[0].ring;
    let decoding = DecoderContext::new(context, ring);
    assert_eq!(decoding.field(9, 0, 5), 0);
    // A write wrapping to 0 would fill the ring against the snapshot's
    // old read position. A mixer read during decoding makes room.
    state.advance_read(0, 1);
    publish(context, 4, 0, ring);
    let live = context.snapshot(&lock(ring));
    assert_eq!(live.field(0, 27, 5), 0);
    assert_eq!(live.field(9, 0, 5), 1);
    assert_eq!(
        live.field(1, 31, 1),
        1,
        "do not lose the mixer's freed space"
    );
    // Publication still marks a ring full when its LIVE positions meet.
    state.advance_read(0, 3);
    publish(context, 4, 0, ring);
    assert_eq!(context.snapshot(&lock(ring)).field(1, 31, 1), 0);
}

#[test]
fn xma_read_commands_do_not_wait_for_decoder_state() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 16];
    let state = std::sync::Arc::new(Xma {
        array: words.as_mut_ptr() as usize,
        slots: vec![Slot::default()],
    });
    let context = state.context(0).unwrap();
    context.set(0, 4 << 22);
    let decoding = lock(&state.slots[0].voice);
    let reader = state.clone();
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        reader.advance_read(0, 1);
        done.send(()).unwrap();
    });
    let completed = finished
        .recv_timeout(std::time::Duration::from_secs(5))
        .is_ok();
    // Always release/join before asserting, so a regression does not
    // leave a thread using the context after its storage is released.
    drop(decoding);
    worker.join().unwrap();
    assert!(completed, "the mixer waited for the decoder's voice lock");
    assert_eq!(context.field(9, 0, 5), 1);
    assert_eq!(context.field(1, 31, 1), 1);
    assert_eq!(lock(&state.slots[0].ring).blocks, 1);
}

fn queued_voice(blocks: usize) -> Voice {
    Voice {
        decoder: None,
        pcm: std::iter::repeat_n(0, blocks * SAMPLES_PER_BLOCK).collect(),
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: true,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    }
}

#[test]
fn xma_visits_the_next_voice_before_refilling_the_first() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut words = [0u32; 32];
    let state = std::sync::Arc::new(Xma {
        array: words.as_mut_ptr() as usize,
        slots: (0..2)
            .map(|_| Slot {
                voice: Mutex::new(Some(queued_voice(4))),
                ring: Mutex::new(Taken::default()),
                state: AtomicU8::new(SLOT_ACTIVE),
            })
            .collect(),
    });
    let mut outputs = Vec::new();
    for i in 0..2 {
        let (mut output, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut apu, 4 * BLOCK_BYTES as u32, 256, 2),
            S_OK
        );
        outputs.push(output);
        let context = state.context(i).unwrap();
        context.set(0, 4 << 22);
        context.set(1, 1 << 31);
        context.set(7, apu);
    }
    // Block voice 1. Voice 0 must publish only its first block before
    // the scheduler visits voice 1, regardless of CPU timing.
    let second = lock(&state.slots[1].voice);
    let decoder = state.clone();
    let worker = std::thread::spawn(move || decoder.pump(&mut Vec::new()));
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let first = loop {
        let produced = state.slots[0]
            .voice
            .try_lock()
            .ok()
            .and_then(|v| v.as_ref().map(|v| v.trace.produced));
        if produced.is_some_and(|n| n > 0) || Instant::now() >= deadline {
            break produced;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    drop(second);
    worker.join().unwrap();
    outputs.into_iter().for_each(|p| ApuFree(p));
    assert_eq!(
        first,
        Some(SAMPLES_PER_BLOCK),
        "one voice filled before the next got a turn"
    );
}

/// The setup three XMA tests shared: four XMA contexts (the second
/// is the test's), a silent input, a `0x55`-filled output ring of
/// `output_bytes`, and a connected coprocessor. Teardown order is
/// preserved: disable, release the coprocessor, free input then
/// output, release the contexts ([`XmaFixture::disable`] +
/// [`XmaFixture::finish`]).
struct XmaFixture {
    acp: *mut Acp,
    methods: &'static AcpMethods,
    context: Context,
    input: *mut u8,
    input_apu: u32,
    output: *mut u8,
    output_apu: u32,
}

impl XmaFixture {
    fn new(output_bytes: u32) -> Self {
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, output_bytes, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, output_bytes as usize) };
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let methods = unsafe { (*acp).vtable };
        assert_eq!((methods.connect)(acp, 0x1000, 0x1000), S_OK);
        Self {
            acp,
            methods,
            context,
            input: input.cast(),
            input_apu,
            output: output.cast(),
            output_apu,
        }
    }

    fn context(&self) -> Context {
        self.context
    }

    fn submit(&self, command: u32, words: &[u32]) {
        assert_eq!(
            (self.methods.submit)(self.acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
            S_OK
        );
    }

    /// One decoding pass on a thread of its own (the decoding thread
    /// runs them too), so a pass that never ends fails the test
    /// instead of hanging it; on a timeout the ring is sealed as a
    /// full ring would, to release the contexts below. True when
    /// the pass ended on its own.
    fn pump_timed(&self) -> bool {
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump(&mut Vec::new());
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let ended = passed.recv_timeout(five).is_ok();
        if !ended {
            set_context_field(1, 1, 31, 1, 0);
            assert!(
                passed.recv_timeout(five).is_ok(),
                "the XMA pass did not end on a full ring either"
            );
        }
        ended
    }

    fn disable(&self) {
        self.submit(DISABLE_XMA, &[1]);
    }

    fn finish(self) {
        (self.methods.release)(self.acp);
        ApuFree(self.input.cast());
        ApuFree(self.output.cast());
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }
}

/// A read block past the end of the ring (6 on a ring of four) is block
/// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
/// pass ends. It used to fill the ring for good, holding the voice.
#[test]
fn xma_read_blocks_past_the_ring_end_wrap() {
    let _serial = lock(&CONTEXT_TESTS);
    let fixture = XmaFixture::new(0x400);
    let context = fixture.context();
    let (input_apu, output_apu, output) = (fixture.input_apu, fixture.output_apu, fixture.output);

    // As in `xma_contexts_decode_into_their_output_rings`, but looping
    // forever from the first frame to the last, and read block 6.
    context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
    context.set(5, input_apu);
    context.set(7, output_apu);
    context.set(9, 6);

    fixture.submit(ENABLE_XMA, &[1]);
    let ended = fixture.pump_timed();
    let words = observed_context(1);
    let (write, writable) = (words.field(0, 27, 5), words.field(1, 31, 1));
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

    fixture.disable();
    fixture.finish();
    assert!(ended, "the XMA pass never ended");
    // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
    assert_eq!((write, writable), (2, 0));
    assert!(ring[..0x200].iter().all(|&b| b == 0));
    assert!(ring[0x200..].iter().all(|&b| b == 0x55));
}

/// A write block past the end of the ring (6 on a ring of four) is block
/// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
/// used to write block 6 first, past the ring's end.
#[test]
fn xma_write_blocks_past_the_ring_end_wrap() {
    let _serial = lock(&CONTEXT_TESTS);
    // The ring (four blocks) and a guard area after it, which the
    // pass must not touch: 0x800 bytes, filled alike.
    let fixture = XmaFixture::new(0x800);
    let context = fixture.context();
    let (input_apu, output_apu, output) = (fixture.input_apu, fixture.output_apu, fixture.output);

    // As in `xma_contexts_decode_into_their_output_rings`, but looping
    // forever from the first frame to the last; write block 6, read block 1.
    context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
    context.set(5, input_apu);
    context.set(7, output_apu);
    context.set(9, 1);

    fixture.submit(ENABLE_XMA, &[1]);
    let ended = fixture.pump_timed();
    let words = observed_context(1);
    let (write, writable) = (words.field(0, 27, 5), words.field(1, 31, 1));
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

    fixture.disable();
    fixture.finish();
    assert!(ended, "the XMA pass never ended");
    // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
    // nothing past the ring.
    assert_eq!((write, writable), (1, 0));
    assert!(
        ring[0x400..].iter().all(|&b| b == 0x55),
        "written past the ring"
    );
    let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
    assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
    assert!(block(1).iter().all(|&b| b == 0x55));
}

#[test]
fn xma_contexts_decode_into_their_output_rings() {
    let _serial = lock(&CONTEXT_TESTS);
    let fixture = XmaFixture::new(0x400);
    let mut context = fixture.context();
    let (input_apu, output_apu, output) = (fixture.input_apu, fixture.output_apu, fixture.output);

    // As the title sets one up: two packets, input 0 valid, a ring of
    // four blocks, writable, 48 kHz mono, reading from the first frame.
    context.set(0, 2 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(5, input_apu);
    context.set(7, output_apu);

    fixture.submit(ENABLE_XMA, &[1]);
    xma().pump(&mut Vec::new());
    // Full: all four blocks written (silence), the write block wrapped
    // onto the read block, and the ring no longer writable.
    assert_eq!(observed_context(1).field(0, 27, 5), 0);
    assert_eq!(observed_context(1).field(1, 31, 1), 0);
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
    assert!(ring.iter().all(|&b| b == 0));

    // Read four blocks at a time until the input has run out and the
    // ring keeps room (the decoding thread may fill it too).
    for _ in 0..20 {
        fixture.submit(ADVANCE_XMA_READ, &[1, 4]);
        xma().pump(&mut Vec::new());
        let words = observed_context(1);
        if words.field(2, 31, 1) == 1 && words.field(1, 31, 1) == 1 {
            break;
        }
    }
    // Six frames and the flushed tail: 3,328 samples, 26 blocks.
    let produced = |x: &Xma| lock(&x.slots[1].voice).as_ref().map(|v| v.trace.produced);
    assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
    assert_eq!(observed_context(1).field(0, 20, 2), 0, "input used up");
    assert_eq!(observed_context(1).field(2, 26, 5), INPUT_INVALID);

    // A count near `u32::MAX` wraps the read block like any other
    // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
    // used to overflow.
    set_context_field(1, 9, 0, 5, 3);
    fixture.submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
    assert_eq!(observed_context(1).field(9, 0, 5), 2);

    // Refill the other input without disabling the voice. The next
    // block must take a fresh snapshot, notice the new valid bit and
    // packet count, and clear the old input-exhaustion flags.
    {
        let state = xma();
        let _ring = lock(&state.slots[1].ring);
        context.set(6, input_apu);
        context.set_field(1, 0, 12, 2);
        context.set_field(0, 21, 1, 1);
    }
    xma().pump(&mut Vec::new());
    assert!(produced(&xma()).unwrap() > 26 * SAMPLES_PER_BLOCK);
    let words = observed_context(1);
    assert_eq!(words.field(4, 31, 1), 1, "switched to the refilled input");
    assert_eq!(words.field(2, 26, 6), 0, "input exhaustion flags cleared");

    fixture.disable();
    assert_eq!(produced(&xma()), None);
    fixture.finish();
}

/// A context with an overlap buffer keeps its carry there when its
/// input runs out, instead of flushing it; the next context of the voice
/// goes on from it, once.
#[test]
fn consecutive_contexts_go_on_through_the_overlap_buffer() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: two packets were allocated.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
    // A small buffer in a block of its own, smaller than the whole
    // carry: it used to be refused there, so the carry was never kept.
    let (mut overlap, mut overlap_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(
        ApuAlloc(&mut overlap, &mut overlap_apu, 0x100, 0x80, 2),
        S_OK
    );
    // SAFETY: the buffer just allocated.
    unsafe { overlap.cast::<u8>().write_bytes(0x55, 0x100) };

    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // Two packets, input 0 valid, 48 kHz mono, an overlap buffer.
    context.set(0, 2 | 1 << 20 | 4 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(2, 32);
    context.set(5, input_apu);
    context.set(8, overlap_apu);
    let mut voice = Voice {
        decoder: None,
        pcm: VecDeque::new(),
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: false,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    };
    let ring = Mutex::new(Taken::default());
    let mut decoding = DecoderContext::new(context, &ring);
    for _ in 0..32 {
        if !decode(&mut decoding, &mut voice) || voice.ended {
            break;
        }
    }
    assert!(voice.ended);
    // Six frames, and no tail: it went to the buffer.
    assert_eq!(voice.pcm.len(), 6 * xma::FRAME_SAMPLES);
    // SAFETY: the buffer just allocated.
    let kept = unsafe { std::slice::from_raw_parts(overlap.cast::<u8>(), 0x100) }.to_vec();
    assert_eq!((&kept[..4], kept[4]), (&CARRY_TAG[..], 1));
    assert!(
        kept[CARRY_MARK_BYTES..].iter().all(|&b| b == 0x55),
        "written past the marker"
    );

    // The next context, given the same buffer, goes on from it; once.
    let mut next = [0u32; 16];
    let following = Context(next.as_mut_ptr());
    following.set(1, 3 << 27);
    following.set(8, overlap_apu);
    let following = following.snapshot(&lock(&ring));
    assert!(resume_carry(following, 1, following.rate()).is_some());
    assert!(
        resume_carry(following, 1, following.rate()).is_none(),
        "gone on from once"
    );
    // A context of other channels does not take it.
    assert!(save_carry(decoding.words, voice.decoder.as_ref().unwrap()));
    assert!(resume_carry(following, 2, 48_000).is_none());

    // A title that copies the buffer's bytes to another buffer: the
    // marker goes with them, and the carry with it.
    let (mut copy, mut copy_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut copy, &mut copy_apu, 0x100, 0x80, 2), S_OK);
    // SAFETY: both buffers are 0x100 bytes.
    unsafe { std::ptr::copy_nonoverlapping(overlap.cast::<u8>(), copy.cast::<u8>(), 0x100) };
    let following = overlap_context(copy_apu);
    assert!(
        resume_carry(following, 1, following.rate()).is_some(),
        "went on from the copy"
    );
    ApuFree(input);
    ApuFree(overlap);
    ApuFree(copy);
}

/// A context of 48 kHz mono reading its overlap from `apu`, as a
/// worker sees it.
fn overlap_context(apu: u32) -> ContextWords {
    let mut words = [0u32; 16];
    words[1] = 3 << 27;
    words[8] = apu;
    ContextWords(words)
}

/// Past `CARRIES_KEPT` carries the oldest is dropped: its marker then
/// names nothing, so the context starts afresh rather than going on
/// from a carry of another voice; newer markers still go on.
#[test]
fn the_oldest_carry_is_dropped_and_its_marker_fails_closed() {
    let _serial = lock(&CONTEXT_TESTS);
    let decoder = xma::Decoder::new(1, 48_000);
    let (mut a, mut a_apu) = (std::ptr::null_mut(), 0);
    let (mut b, mut b_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut a, &mut a_apu, 0x100, 0x80, 2), S_OK);
    assert_eq!(ApuAlloc(&mut b, &mut b_apu, 0x100, 0x80, 2), S_OK);
    lock(&CARRIES).kept.clear();
    let (context_a, context_b) = (overlap_context(a_apu), overlap_context(b_apu));

    assert!(save_carry(context_a, &decoder));
    // Each save into `b` over a cleared marker leaves the one before
    // behind, as a buffer the title reused for something else would.
    for _ in 0..CARRIES_KEPT {
        // SAFETY: the buffer just allocated.
        unsafe { b.cast::<u8>().write_bytes(0, CARRY_MARK_BYTES) };
        assert!(save_carry(context_b, &decoder));
    }
    assert_eq!(lock(&CARRIES).kept.len(), CARRIES_KEPT);

    let kept_before = lock(&CARRIES).kept.len();
    assert!(resume_carry(context_a, 1, 48_000).is_none(), "dropped");
    // SAFETY: the buffer just allocated.
    let tag = unsafe { std::slice::from_raw_parts(a.cast::<u8>(), 4) };
    assert_eq!(tag, [0; 4], "the stale marker is cleared");
    assert_eq!(
        lock(&CARRIES).kept.len(),
        kept_before,
        "no other carry taken"
    );
    assert!(resume_carry(context_a, 1, 48_000).is_none());

    // The newest goes on, once.
    assert!(resume_carry(context_b, 1, 48_000).is_some());
    assert!(resume_carry(context_b, 1, 48_000).is_none());
    lock(&CARRIES).kept.clear();
    ApuFree(a);
    ApuFree(b);
}

/// Releasing the contexts drops every kept carry: a marker left in a
/// buffer from before does not go on in the contexts allocated after.
#[test]
fn releasing_the_contexts_drops_the_carries() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut request = ShapeContexts {
        counts: [0, 0, 0, 0, 1, 0],
        arrays: [std::ptr::null_mut(); 6],
        apu: [0; 6],
    };
    assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
    let (mut buffer, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut buffer, &mut apu, 0x100, 0x80, 2), S_OK);
    let context = overlap_context(apu);
    assert!(save_carry(context, &xma::Decoder::new(1, 48_000)));
    assert!(!lock(&CARRIES).kept.is_empty());

    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    assert!(lock(&CARRIES).kept.is_empty());
    assert!(resume_carry(context, 1, 48_000).is_none());
    ApuFree(buffer);
}

/// A loop over the first two frames, which ends after the second
/// frame's second subframe and starts two subframes into the first.
/// Each end of the loop is cut in its own frame.
#[test]
fn a_loop_skips_subframes_of_its_first_frame() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
    let stream = silent_stream();
    // SAFETY: two packets were allocated.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

    // Frames start at bits 32, 63 and 94 of each packet.
    let (first, second, third) = (32, 63, 94);
    let (end_subframe, skip_subframes) = (1, 2);
    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // Two packets, one loop, input 0 valid; 48 kHz mono.
    context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
    context.set(
        1,
        1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
    );
    context.set(2, first);
    context.set(3, first);
    context.set(4, second);
    context.set(5, input_apu);
    let mut voice = Voice {
        decoder: None,
        pcm: VecDeque::new(),
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: false,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    };
    let ring = Mutex::new(Taken::default());
    let mut decoding = DecoderContext::new(context, &ring);
    let mut step = |expect_next: u32| {
        let before = voice.pcm.len();
        assert!(decode(&mut decoding, &mut voice));
        assert_eq!(context.field(2, 0, 26), expect_next);
        voice.pcm.len() - before
    };
    let subframe = xma::SUBFRAME_SAMPLES;
    // Before the loop: the first frame whole.
    assert_eq!(step(second), 4 * subframe);
    // The loop's last frame: its first two subframes, then back.
    assert_eq!(step(first), 2 * subframe, "the loop's last frame");
    assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
    // The loop's first frame again: without its first two subframes.
    assert_eq!(step(second), 2 * subframe, "the loop's first frame");
    // No loops left: both frames whole, and on to the third.
    assert_eq!(step(third), 4 * subframe);
    ApuFree(input);
}

#[test]
fn each_unprocessed_audio_flowgraph_is_reported_once() {
    let mut seen = BTreeSet::new();
    assert!(should_report_flowgraph(&mut seen, 0x1234));
    assert!(!should_report_flowgraph(&mut seen, 0x1234));
    assert!(should_report_flowgraph(&mut seen, 0x5678));
}

#[test]
fn full_message_queues_count_drops() {
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: just created.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 16, 2), S_OK);
    let mask = COMMAND_COMPLETED;
    assert_eq!(
        (m.submit)(
            acp,
            REGISTER_MESSAGES,
            0,
            u32::MAX,
            (&raw const mask).cast(),
            0
        ),
        S_OK
    );
    for id in 1..=4 {
        assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
    }
    assert_eq!((m.message_count)(acp), 2);
    let mut message = Message {
        kind: 0,
        dropped: 0,
        usec: 0,
        data: [0; 16],
    };
    assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
    assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
    assert!((m.pop_message)(acp, &mut message));
    let dropped = message.dropped;
    assert_eq!(dropped, 2);
    (m.release)(acp);
}

#[test]
fn startup_as_fmod_does_it() {
    let _serial = lock(&CONTEXT_TESTS);
    // Context arrays: rate conversion, DMA and XMA.
    let mut request = ShapeContexts {
        counts: [0x200, 0, 0, 0x400, 0x200, 0],
        arrays: [std::ptr::null_mut(); 6],
        apu: [0; 6],
    };
    assert_eq!(size_of::<ShapeContexts>(), 0x60);
    assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
    let arrays = request.arrays;
    assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
    assert!(arrays[1].is_null());
    // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
    unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

    // Connect, register every message but frame starts, then wait for
    // the registration to be acknowledged.
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: just created.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
    let mask = 0xfe_u32;
    let data = (&raw const mask).cast();
    assert_eq!(
        (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
        S_OK
    );
    let mut message = Message {
        kind: 0,
        dropped: 0,
        usec: 0,
        data: [0; 16],
    };
    assert!((m.pop_message)(acp, &mut message));
    let (kind, dropped) = (message.kind, message.dropped);
    assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
    assert_eq!(
        u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
        1
    );
    assert!(!(m.pop_message)(acp, &mut message));
    assert_eq!((m.disconnect)(acp), S_OK);
    assert_eq!((m.message_count)(acp), 1, "disconnected");
    (m.release)(acp);
    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
}

#[test]
fn step_copies_wrapped_pcm_ring_via_as_slices() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(
        ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
        S_OK
    );

    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // 2 output blocks, writable, 48 kHz mono, no valid input (ended=true tail drain).
    context.set(0, 2 << 22);
    context.set(1, 1 << 31 | 3 << 27);
    context.set(7, output_apu);
    context.set(9, 1);

    let mut pcm = VecDeque::with_capacity(SAMPLES_PER_BLOCK + 16);
    let cap = pcm.capacity();
    let keep_first = 16usize;
    let pop_count = cap - 32;
    for _ in 0..pop_count {
        pcm.push_back(0);
    }
    for i in 0..keep_first as i16 {
        pcm.push_back((i - 64) * 10);
    }
    for _ in 0..pop_count {
        pcm.pop_front();
    }
    for i in keep_first as i16..SAMPLES_PER_BLOCK as i16 {
        pcm.push_back((i - 64) * 10);
    }
    let (s0, s1) = pcm.as_slices();
    assert!(
        !s0.is_empty() && !s1.is_empty(),
        "expected wrapped VecDeque slices"
    );

    let mut voice = Voice {
        decoder: None,
        pcm,
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: true,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    };
    let ring = Mutex::new(Taken::default());
    assert!(step(context, &mut voice, &ring));
    assert!(voice.pcm.is_empty());
    assert_eq!(voice.trace.peak, 640);
    // SAFETY: output holds at least one 256-byte block.
    let written = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), BLOCK_BYTES) };
    for (i, chunk) in written.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(i16::from_le_bytes(*chunk), (i as i16 - 64) * 10);
    }
    ApuFree(output);
}

/// A decoder thread that does not start leaves no decoder to wake. It
/// used to be replaced by the calling thread, which never decodes, so
/// every XMA voice stayed silent and nothing said why.
#[test]
fn a_decoder_thread_that_does_not_start_is_not_the_caller() {
    let failed: std::io::Result<std::thread::JoinHandle<()>> =
        Err(std::io::Error::other("injected spawn failure"));
    assert!(decoder_thread(failed).is_none());
    let handle = std::thread::Builder::new().spawn(|| {}).unwrap();
    let id = handle.thread().id();
    let started = decoder_thread(Ok(handle)).expect("a started thread is the decoder");
    assert_eq!(started.id(), id);
    assert_ne!(started.id(), std::thread::current().id());
}

#[test]
fn step_output_address_rejects_u32_overflow_wraparound() {
    assert_eq!(step_output_address(0x1_0000, 0), Some(0x1_0000));
    assert_eq!(
        step_output_address(0x1_0000, 3),
        Some(0x1_0000 + 3 * BLOCK_BYTES as u32)
    );
    // Previously `(base as usize + write * BLOCK_BYTES) as u32` wrapped around u32::MAX.
    assert_eq!(step_output_address(0xFFFF_FE00, 2), None);
    assert_eq!(step_output_address(0xFFFF_FF00, 1), None);

    let _serial = lock(&CONTEXT_TESTS);
    let (mut base_ptr, mut base_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut base_ptr, &mut base_apu, 0x200, 256, 1), S_OK);
    let mut words = [0u32; 16];
    let context = Context(words.as_mut_ptr());
    // Output size = 2 blocks, write block = 1, valid output buffer = 1.
    context.set(0, (2 << 22) | (1 << 27));
    context.set(1, 1 << 31);
    context.set(7, 0xFFFF_FF00);
    context.set(9, 0);

    let mut voice = Voice {
        decoder: None,
        pcm: VecDeque::from(vec![123i16; SAMPLES_PER_BLOCK]),
        scratch: Vec::new(),
        frame_buf: Vec::new(),
        skip: 0,
        ended: true,
        trace: Trace {
            since: Instant::now(),
            produced: 0,
            frames: 0,
            bad_frames: 0,
            peak: 0,
            ended_ms: None,
        },
    };
    let ring = Mutex::new(Taken::default());
    assert!(!step(context, &mut voice, &ring));
    assert_eq!(voice.pcm.len(), SAMPLES_PER_BLOCK);
    // SAFETY: `base_ptr` still holds 0x200 zeroed bytes.
    assert!(
        unsafe { std::slice::from_raw_parts(base_ptr.cast::<u8>(), 0x200) }
            .iter()
            .all(|&b| b == 0)
    );
    ApuFree(base_ptr);
}

#[test]
fn write_notification_rejects_unaligned_and_tail_out_of_bounds() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 10, 16, 1), S_OK);
    let read = |ptr: *mut c_void| -> [u8; 10] {
        let mut buf = [0u8; 10];
        // SAFETY: 10 bytes owned by this allocation until `ApuFree`.
        unsafe { std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), buf.as_mut_ptr(), 10) };
        buf
    };

    assert!(!write_notification(0));
    // Unaligned offset inside the block is rejected without writing.
    assert!(!write_notification(apu + 1));
    assert_eq!(read(ptr), [0; 10]);
    // Tail write `apu + 8..apu + 12` overflows `size == 10` by 2 bytes: rejected.
    assert!(!write_notification(apu + 8));
    assert_eq!(read(ptr), [0; 10]);

    // Aligned 4-byte write completely inside the block succeeds.
    assert!(write_notification(apu + 4));
    let bytes = read(ptr);
    assert_eq!(&bytes[..4], &[0, 0, 0, 0]);
    assert_eq!(&bytes[4..8], &1u32.to_le_bytes());
    assert_eq!(&bytes[8..10], &[0, 0]);

    ApuFree(ptr);
    assert!(!write_notification(apu + 4));
}

#[test]
fn retained_heap_slice_survives_concurrent_apu_free() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
    assert_eq!(ApuAlloc(&mut ptr, &mut apu, 512, 16, 1), S_OK);

    let slice = heap_slice(apu, BLOCK_BYTES).expect("live slice inside block");
    let weak = Arc::downgrade(&slice._backing);

    // Concurrent `ApuFree` unregisters the APU mapping and returns the address
    // range immediately, while the backing host buffer stays alive until `slice` drops.
    ApuFree(ptr);
    assert_eq!(ApuMapVirtualAddress(ptr), 0);
    assert!(ApuMapApuAddress(apu).is_null());
    assert!(weak.upgrade().is_some());

    let payload = [0x5Au8; BLOCK_BYTES];
    slice.write_at(0, &payload);
    assert_eq!(slice.as_bytes(), &payload);

    drop(slice);
    assert!(weak.upgrade().is_none());
}

/// A step that panics for one voice drops only that voice: warned,
/// inactive, and the pass goes on to publish the next voice's block.
#[test]
fn xma_pump_drops_only_the_panicking_voice() {
    let _serial = lock(&CONTEXT_TESTS);
    let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
    assert_eq!(
        ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 256, 2),
        S_OK
    );
    // SAFETY: the ring was just allocated.
    unsafe { output.cast::<u8>().write_bytes(0x55, 4 * BLOCK_BYTES) };
    let mut words = [0u32; 32];
    let first = words.as_mut_ptr().cast::<u32>();
    let state = Xma {
        array: words.as_mut_ptr() as usize,
        slots: (0..2)
            .map(|_| Slot {
                // One block queued: the surviving voice publishes
                // exactly that block (see the assertion below).
                voice: Mutex::new(Some(queued_voice(1))),
                ring: Mutex::new(Taken::default()),
                state: AtomicU8::new(SLOT_ACTIVE),
            })
            .collect(),
    };
    // Only the second voice can publish: ring of four, writable, output.
    let second = state.context(1).unwrap();
    second.set(0, 4 << 22);
    second.set(1, 1 << 31 | 3 << 27);
    second.set(7, output_apu);
    let mut busy = Vec::new();
    state.pump_with(&mut busy, &|context, voice, ring| {
        if context.0 == first {
            panic!("injected XMA step failure");
        }
        step(context, voice, ring)
    });
    assert!(busy.is_empty(), "the pass ended for both voices");
    // Slot 0 panicked: voice gone, slot inactive.
    assert!(state.slots[0].voice.lock_or_poison().is_none());
    assert_eq!(state.slots[0].state.load(Ordering::Acquire), SLOT_INACTIVE);
    // Slot 1 published its first block (silence over the 0x55 fill).
    let produced = state.slots[1]
        .voice
        .lock_or_poison()
        .as_ref()
        .map(|v| v.trace.produced);
    assert_eq!(produced, Some(SAMPLES_PER_BLOCK));
    // SAFETY: the ring.
    let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), BLOCK_BYTES) };
    assert!(ring.iter().all(|&b| b == 0), "slot 1 was not published");
    ApuFree(output);
}

/// `submit` of an XMA command runs unlocked: while enabling a voice
/// waits on its held voice lock, `pop_message` still returns, and
/// after the release exactly one completion is posted.
#[test]
fn xma_submit_does_not_hold_the_state_lock_while_enabling() {
    let _serial = lock(&CONTEXT_TESTS);
    let mut request = ShapeContexts {
        counts: [0, 0, 0, 0, 1, 0],
        arrays: [std::ptr::null_mut(); 6],
        apu: [0; 6],
    };
    assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
    let mut acp = std::ptr::null_mut();
    assert_eq!(AcpHalCreate(&mut acp), S_OK);
    // SAFETY: just created.
    let m = unsafe { (*acp).vtable };
    assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
    let mask = COMMAND_COMPLETED;
    assert_eq!(
        (m.submit)(
            acp,
            REGISTER_MESSAGES,
            0,
            u32::MAX,
            (&raw const mask).cast(),
            0
        ),
        S_OK
    );

    // Hold the one slot's voice lock (via a boxed read guard of the
    // global XMA, reclaimed below before the contexts are released).
    let guard_box = Box::into_raw(Box::new(xma()));
    let voice_guard = unsafe { &*guard_box }.slots[0].voice.lock_or_poison();

    let words = [0u32];
    let (submitted, submit_rx) = std::sync::mpsc::channel();
    let submit_acp = acp as usize;
    let submitter = std::thread::spawn(move || {
        // SAFETY: the Acp outlives this call (released below, after join).
        let this = submit_acp as *mut Acp;
        let hr = (m.submit)(this, ENABLE_XMA, 0xf1, u32::MAX, words.as_ptr().cast(), 0);
        let _ = submitted.send(hr);
    });
    // `pop_message` must return (empty, no completion yet) within 5 s
    // even though the submitter is blocked enabling the voice.
    let acp_addr = acp as usize;
    let (popped, pop_rx) = std::sync::mpsc::channel();
    let popper = std::thread::spawn(move || {
        // SAFETY: the Acp outlives this call (released below, after join).
        let this = acp_addr as *mut Acp;
        let got = (m.pop_message)(this, std::ptr::null_mut());
        let _ = popped.send(got);
    });
    let popped_done = pop_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .is_ok();
    popper.join().unwrap();
    assert!(
        !submit_rx.try_recv().is_ok(),
        "submit should block on the voice"
    );
    drop(voice_guard);
    drop(unsafe { Box::from_raw(guard_box) });
    submitter.join().unwrap();
    assert!(popped_done, "pop_message waited behind the XMA enable");

    // Exactly one completion, for the enable.
    let mut message = Message {
        kind: 0,
        dropped: 0,
        usec: 0,
        data: [0; 16],
    };
    assert!((m.pop_message)(acp, &mut message));
    assert_eq!({ message.kind }, COMMAND_COMPLETED);
    assert_eq!(message.data[4..12], 0xf1u64.to_le_bytes());
    assert!(!(m.pop_message)(acp, &mut message), "a second completion");

    (m.release)(acp);
    assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
}
