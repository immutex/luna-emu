use super::*;

/// The first 64 KiB of the address space: never mapped on Windows (nor
/// under Wine), and no title memory on the console.
///
/// An ask for title memory there outside any buffer gets no copy, nor an
/// ask outside buffers whose window would begin there (`loose`): the caller
/// then does what it does for memory with no copy (a view is left null, a
/// vertex buffer unbound, an indexed draw dropped), and a root constant
/// buffer or shader resource view there is bound to a buffer of zeros
/// (`crate::draw`, [`zeros`]): what a null view reads. Such an ask would
/// otherwise make the 4 MiB window at 0, whose bytes are whatever the host
/// has from 0x10000 on (on Wine a thread's stack, read through its guard
/// page).
///
/// One run: the window at 0 refreshed 0.4-3.1 times a frame, each time all
/// 4 MiB from 0 (1.6-13 MB a frame, 1-45 ms): only a root shader
/// resource view brings a copy up to date from its address to the copy's
/// end (`crate::draw`'s `root_view`), so that is a root view at address 0.
/// The asks the diagnostics named were at 0 (lengths 0, 1, 32, 80, 96 and
/// 480), at 2 (480) and at 7 (48).
pub(super) const NULL_PAGE: u64 = 0x1_0000;

/// Asks for a copy of memory in the first 64 KiB outside any buffer since
/// the start.
pub(crate) static NULL_ASKS: AtomicU64 = AtomicU64::new(0);

/// Whether `address` lies in the first 64 KiB, where nothing is mapped.
pub(crate) fn in_null_page(address: u64) -> bool {
    address < NULL_PAGE
}

/// A buffer of zeros of 64 KiB, made once, that nothing writes: what a
/// root view at a null address reads ([`NULL_PAGE`]). Its GPU address,
/// or `None` if it could not be made.
pub(crate) fn zeros() -> Option<u64> {
    static ZEROS: std::sync::OnceLock<Option<(ID3D12Resource, u64)>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            // A committed resource starts zeroed.
            let (buffer, _) = host()?.shared_buffer(crate::hostmem::Pool::Copies, NULL_PAGE)?;
            crate::host::name(&buffer, || "zeros for views at a null address".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, gpu))
        })
        .as_ref()
        .map(|z| z.1)
}

/// Diagnostics: asks in the first 64 KiB outside any buffer, by where in
/// our code they were made (`std::panic::Location` of the caller of
/// `find`; s1's backtraces had no symbols): the first of each
/// place said with its address and length, then every power of two.
#[cfg(feature = "diagnostics")]
pub(super) fn say_null_ask(address: u64, len: u64, at: &'static std::panic::Location<'static>) {
    static SAID: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut said = SAID.lock_or_poison();
        match said.iter_mut().find(|s| s.0 == at) {
            Some(s) => {
                s.1 += 1;
                s.1
            }
            None => {
                said.push((at, 1));
                1
            }
        }
    };
    if !times.is_power_of_two() {
        return;
    }
    tracing::warn!(
        address = format_args!("{address:#x}"),
        len,
        times,
        asked_at = %at,
        "host copy: of title memory asked for in the first 64 KiB, or outside buffers where its window would begin there, \
         none is made"
    );
}

/// The innermost title buffer holding `[address, end)`: as [`lookup`]
/// finds it, among the 64 that start at or below `address`. A non-taken
/// holder wins over a taken one: overlapping entries of both classes
/// arise when a taken buffer was registered over a live title buffer's
/// range (its release was never seen, so the title buffer was never
/// re-registered either), and the taken copy's bytes are never refreshed
/// from title memory — the title buffer's are.
pub(super) fn holding(map: &Buffers, address: u64, end: u64) -> Option<(u64, usize)> {
    #[cfg(feature = "diagnostics")]
    if map.range(..=(address, usize::MAX)).rev().nth(64).is_some() {
        crate::shadow::registry::cap_hit(5);
    }
    let mut taken = None;
    for (k, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
        if e.end >= end {
            if e.taken {
                taken.get_or_insert(*k);
                continue;
            }
            // A taken holder first (nearer start) loses to this one only
            // when it started strictly inside this buffer's range; at the
            // same start the first holder in table order stands, as before.
            return Some(match taken {
                Some(t) if t.0 == k.0 => t,
                _ => *k,
            });
        }
    }
    taken
}

/// The outermost registered title buffer of the graphics heap that holds
/// the buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// title's resource over its transient pool, frame heaps and pools), inside
/// which every other buffer of the heap lies. `None` if `key` is not in the
/// graphics heap.
pub(super) fn heap_buffer(map: &Buffers, key: (u64, usize)) -> Option<(u64, u64)> {
    let end = map.get(&key)?.end;
    if !crate::regions::in_graphics_heap(key.0 as usize, end as usize) {
        return None;
    }
    map.range(..=(key.0, usize::MAX))
        .filter(|(k, e)| {
            e.end >= end && crate::regions::in_graphics_heap(k.0 as usize, e.end as usize)
        })
        .map(|(k, e)| (k.0, e.end))
        .min_by_key(|&(start, end)| (start, std::cmp::Reverse(end)))
}

/// [`holding`], with the span of addresses whose asks ending at or below
/// the holder's end find the same holder while the table is as it is
/// ([`Kept`]): from the start of the first buffer at or below `address`, or
/// the furthest end of the buffers passed over if that is higher, up to the
/// start of the next buffer above `address`.
pub(super) fn holding_span(
    map: &Buffers,
    address: u64,
    end: u64,
) -> Option<((u64, usize), u64, u64)> {
    let until = || {
        map.range((
            std::ops::Bound::Excluded((address, usize::MAX)),
            std::ops::Bound::Unbounded,
        ))
        .next()
        .map_or(u64::MAX, |(k, _)| k.0)
    };
    #[cfg(feature = "diagnostics")]
    if map.range(..=(address, usize::MAX)).rev().nth(64).is_some() {
        crate::shadow::registry::cap_hit(6);
    }
    let mut from = None;
    let mut passed = 0;
    let mut taken: Option<(u64, usize)> = None;
    for (k, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
        let first = *from.get_or_insert(k.0);
        if e.end >= end && !e.taken {
            // As [`holding`]: a taken holder at the same start stands.
            if let Some(t) = taken
                && t.0 == k.0
            {
                return Some((t, address, address + 1));
            }
            return Some((*k, first.max(passed), until()));
        }
        if e.end >= end && taken.is_none() {
            taken = Some(*k);
        }
        passed = passed.max(e.end);
    }
    // A taken holder: the span covers this ask alone. A later non-taken
    // entry below it might cover a shorter ask at a nearby address, so
    // no wider span guarantees the same holder (kept answers are only
    // taken for fed entries, which are never taken, so this costs none).
    taken.map(|k| (k, address, address + 1))
}

/// The bytes from `base` a buffer view described as `[base, base + width)`
/// is found by, the view's elements ending at `read_end`: `width`, or the
/// size of the buffer registered at `base` where the description pads it.
///
/// The title describes the placed views of its vertex and index buffers
/// with the buffer's count x stride rounded up to 16 B
/// (`desc_create_buffer_srv_r16_q` 0x1415E6C70, `desc_create_buffer_srv_raw_q`
/// 0x144EC5A70; `gbuf_create_resource` 0x14006DC20 sizes their API resource
/// so too), while their memory is count x stride, allocated on 16 B, and
/// such a buffer with no API resource is registered with count x stride
/// (`crate::bufobj`). The view's elements end inside count x stride; the 4
/// to 12 bytes past it are the allocation's alignment. Found by the padded
/// width, no registered buffer held the view and the lookup made a window
/// outside buffers over it. So when
/// no registered buffer holds `[base, base + width)`, `width` is the
/// longest buffer at `base` rounded up to 16 B and the view's elements end
/// inside that buffer, the view is that buffer's.
pub(crate) fn view_extent(base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else {
        return width;
    };
    // (A kept answer: a registered buffer holds it.)
    if kept(base, end, |_| ()).is_some() {
        return width;
    }
    let map = buffers();
    if holding(&map, base, end).is_some() {
        return width;
    }
    let Some((_, entry)) = map
        .range((base, 0)..=(base, usize::MAX))
        .max_by_key(|(_, e)| e.end)
    else {
        return width;
    };
    let len = entry.end - base;
    let padded = len.next_multiple_of(16) == width;
    let inside = read_end <= entry.end;
    #[cfg(feature = "diagnostics")]
    {
        // Another buffer registered in the bytes the cut leaves out: they
        // would not be the allocation's alignment (must be 0).
        let tail_held = map.range((entry.end, 0)..(end, 0)).next().is_some();
        let chain = entry.object.as_ref().map(|o| o.chain());
        drop(map);
        padded::seen(base, len, width, padded, inside, tail_held, chain);
    }
    if padded && inside { len } else { width }
}
