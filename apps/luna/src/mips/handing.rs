use super::at::*;
use super::entries::*;
use super::levels::*;
use super::*;

/// The size each small whole handle was counted at.
pub(super) static SMALL: LazyLock<Mutex<HashMap<u64, u32>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The handles handed out for the title's CPU reader.
pub(super) static CPU_READ: LazyLock<Mutex<HashSet<u64>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// The title's test at a release: a rounded size that is not a multiple
/// of 64 KiB is a small range (`(u16)size != 0`).
pub(super) fn small(size: u32) -> bool {
    size as u16 != 0
}

/// A handle for the class's texture at `texinfo`: `kind`, from level entry
/// `first`, of `size` bytes asked; `hash` the texinfo's name hash.
pub(super) fn hand_out(
    t: &At,
    kind: Kind,
    texinfo: usize,
    class: Class,
    first: u32,
    size: u32,
    hash: u64,
) -> u64 {
    let mut desc = Block::<56>::new();
    t.d3d_desc(&mut desc, class.desc(), 8);
    let cpu_read = hash == t.m.globals.readback_hash;
    // The title's view of a cube in a whole range names level 0 of the
    // description shifted to the range's first level
    // (`desc_rewrite_texture_srv_mip_range` 0x144ECC67F, 0x144ECC6C6): the
    // range's bytes are that image. The description's array size (+4), kind
    // (+6, 2 a cube), levels (+0xA) and flags (+0xC, +0xD), as the view
    // writer reads them from the texture's copy.
    let d = class.desc();
    // SAFETY: the class entry's description.
    let (array, dim, levels, flags12, flags13) = unsafe {
        (
            get::<u16>(d + 4),
            get::<u8>(d + 6),
            get::<u8>(d + 0xA),
            get::<u8>(d + 0xC),
            get::<i8>(d + 0xD),
        )
    };
    let shifted = kind == Kind::Whole
        && dim == 2
        && array < 7
        && flags13 >= 0
        && flags12 & 0x10 == 0
        && first != u32::from(levels).wrapping_sub(1);
    let range = Range {
        kind,
        texinfo,
        // SAFETY: the class entry's first qword.
        class: unsafe { get(class.0) },
        desc: std::array::from_fn(|i| desc.get32(4 * i)),
        first,
        size: u64::from(size),
        cpu_read,
        shifted,
        content: t.content(texinfo),
    };
    let handle = layer::hand_out(&range);
    if cpu_read {
        CPU_READ.lock_or_poison().insert(handle);
    }
    handle
}

/// A whole handle of `size` (rounded) bytes, counted: a small one at its
/// size into `counter`.
pub(super) fn hand_out_whole(
    t: &At,
    texinfo: usize,
    class: Class,
    first: u32,
    size: u32,
    hash: u64,
    counter: &mut i32,
) -> u64 {
    let handle = hand_out(t, Kind::Whole, texinfo, class, first, size, hash);
    if small(size) {
        SMALL.lock_or_poison().insert(handle, size);
        *counter = counter.wrapping_add(size as i32);
    }
    handle
}

/// Releases `handle`, a whole range the title gives back at `size`
/// (rounded) bytes: the bytes it was counted at if it is small, None if
/// not.
pub(super) fn release_whole(handle: u64, size: u32) -> Option<u32> {
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || {
            format!("a whole range given back is no handle ({handle:#x})")
        });
        return None;
    }
    let counted = SMALL.lock_or_poison().remove(&handle);
    CPU_READ.lock_or_poison().remove(&handle);
    layer::release(handle);
    match counted {
        Some(bytes) if bytes != size => {
            warn(Warn::SmallCount, || {
                format!("a small handle given back at {size:#x} bytes was counted at {bytes:#x}")
            });
            Some(bytes)
        }
        Some(bytes) => Some(bytes),
        None if small(size) => {
            warn(Warn::SmallCount, || {
                format!("a small handle given back at {size:#x} bytes was not counted")
            });
            Some(size)
        }
        None => None,
    }
}

/// Releases an in-place handle.
pub(super) fn release_in_place(handle: u64) {
    if !layer::is_handle(handle) {
        warn(Warn::NotHandle, || {
            format!("an in-place range given back is no handle ({handle:#x})")
        });
        return;
    }
    CPU_READ.lock_or_poison().remove(&handle);
    layer::release(handle);
}

/// Opens a change to the levels from `first` on and returns the exclusive
/// end of the read range.
pub(super) fn set_levels(handle: u64, first: u32) -> Option<u32> {
    if layer::is_handle(handle) {
        layer::set_levels(handle, first)
    } else {
        warn(Warn::NotHandle, || {
            format!("an in-place texture's memory is no handle ({handle:#x})")
        });
        None
    }
}

/// In place of `tex_mip_residency_update_q(job) -> issued seq` 0x140122CE0,
/// with `tex_mip_drop_levels_q`, `tex_mip_commit_levels_q` and
/// `tex_mip_create_texture_fresh_range_q`, which only it calls: the job's
/// drops, then its loads, then the count and the job moved to the reading
/// list, stamped with the reader's issued sequence.
pub(super) extern "system" fn residency_update(job: u64) -> u64 {
    let t = at();
    let job = job as usize;
    let mut counter: i32 = 0;
    // SAFETY: the title's job, its ring and entries, its lists; under the
    // title's lock.
    unsafe {
        let (read_at, write_at) = (get::<u32>(job + 0x68), get::<u32>(job + 0x6C));
        if write_at != read_at {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            let mut i = read_at;
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let levels = entry.levels();
                // 0x140122D5C: drops (cur > w) to none, or of an in-place set.
                if (levels & 7) as u8 > (levels >> 61) as u8 {
                    let texinfo = entry.texinfo();
                    if levels < 1 << 61 || u64::from(t.class(texinfo).n()) < levels >> 61 {
                        drop_levels(t, texinfo, entry, &mut counter);
                    }
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        let out = get::<i32>(job + 0x7C);
        if out < 0 {
            // 0x140122DBB
            t.pool_release(out.wrapping_mul(-65536) as i64 as u64);
        }
        let mut i = get::<u32>(job + 0x68);
        let write_at = get::<u32>(job + 0x6C);
        if write_at != i {
            let ring = get::<usize>(job + 0x60);
            let (capacity, entries) = (get::<u32>(ring + 0x10), get::<usize>(ring));
            loop {
                let entry = Entry(entries + 16 * i as usize);
                let texinfo = entry.texinfo();
                let class = t.class(texinfo);
                let (cur, w, n) = (entry.cur(), entry.wanted(), class.n());
                if cur >= w {
                    // 0x140122E98: a drop to a coarser whole set (or the
                    // same): one read of the set into a new whole range.
                    if w >= 1 && n >= w {
                        let first = class.first(w);
                        let bytes = u32::from(class.pages(first)) << 12;
                        let size = t.round_size(bytes);
                        let handle = hand_out_whole(
                            t,
                            texinfo,
                            class,
                            first,
                            size,
                            t.name_hash(texinfo),
                            &mut counter,
                        );
                        entry.set_memory(handle);
                        // 0x140122F1B (none for a set the layer has on
                        // the card)
                        t.read_for(
                            handle,
                            layer::wants_reads(handle),
                            texinfo,
                            first,
                            0,
                            0,
                            bytes,
                        );
                        layer::issued(handle);
                        t.slot(texinfo).set_requested(entry.wanted());
                    }
                } else {
                    if cur == 0 {
                        let texture = if n >= w {
                            // 0x140123043: the first residency, whole.
                            let size = t.round_size(u32::from(class.pages(class.first(w))) << 12);
                            fresh_range(
                                t,
                                texinfo,
                                class.first(w),
                                size,
                                class.size(),
                                &mut counter,
                            )
                        } else {
                            // 0x140122F52: the first residency, in place. The
                            // title placed the texture at its range plus
                            // class+48; nothing is added to a handle.
                            let hash = t.name_hash(texinfo);
                            let handle = hand_out(
                                t,
                                Kind::InPlace,
                                texinfo,
                                class,
                                class.first(w),
                                class.size(),
                                hash,
                            );
                            let view =
                                u64::from(class.size().wrapping_sub(u32::from(class.base())));
                            // 0x140122FF3
                            t.create_texture(hash, class, handle, view)
                        };
                        if texture == 0 {
                            unreached(0x1_4012_3060, "tex_create gave no texture for a mip slot");
                        }
                        entry.set_memory(texture);
                    } else if n >= w {
                        // 0x140123015: whole -> whole.
                        let size = t.round_size(u32::from(class.pages(class.first(w))) << 12);
                        let handle = hand_out_whole(
                            t,
                            texinfo,
                            class,
                            class.first(w),
                            size,
                            t.name_hash(texinfo),
                            &mut counter,
                        );
                        entry.set_memory(handle);
                    } else if n >= cur {
                        // 0x140122E62: whole -> in place.
                        let hash = t.name_hash(texinfo);
                        let handle = hand_out(
                            t,
                            Kind::InPlace,
                            texinfo,
                            class,
                            class.first(w),
                            class.size(),
                            hash,
                        );
                        entry.set_memory(handle);
                    }
                    // 0x14012306D (in place -> in place: the memory as it is).
                    commit_levels(t, entry.texinfo(), entry);
                }
                i += 1;
                if i == capacity {
                    i = 0;
                }
                if write_at == i {
                    break;
                }
            }
        }
        // 0x14012308B
        let pages_in = get::<i32>(job + 0x78);
        t.pool_release(
            (i64::from(pages_in.wrapping_shl(16))).wrapping_sub(i64::from(counter)) as u64,
        );
        put::<u64>(job + 0x58, u64::MAX);
        let pending = t.g(t.m.globals.jobs_pending);
        put::<usize>(pending, get::<usize>(get::<usize>(pending)));
        put::<usize>(job, 0);
        let reading = t.g(t.m.globals.jobs_reading);
        let tail = t.g(t.m.globals.jobs_reading_tail);
        let last = if get::<usize>(reading) != 0 {
            get::<usize>(tail)
        } else {
            reading
        };
        put::<usize>(last, job);
        put::<usize>(tail, job);
        let seq = t.call0(t.m.calls.issued_seq);
        put::<u64>(job + 0x58, seq);
        seq
    }
}
