use super::*;

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
pub(super) fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Option<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return crate::shadow::zeros();
    }
    let shadow = memo.find(address, 1, Asker::RootCbv)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 {
        Ask::sized(Who::RootCbv, size)
    } else {
        Ask::sizeless(Who::RootCbv)
    };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Some(gpu);
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        if let Some(gpu) = list.card_constants(&shadow, address, len) {
            count_constant_view!(crate::host::CARD_CONSTANTS[6]);
            return Some(gpu);
        }
        crate::regions::refused(
            crate::regions::Refused::Constants,
            address as usize,
            len as usize,
        );
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(
        to,
        address as *const u8,
        len as usize,
        crate::host::StepFrom::FillRoot,
    );
    Some(gpu)
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `find` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
pub(super) fn view_bias(
    roots: &[Root],
    blocks: &[UploadBlock],
    slot: u8,
    find: impl FnOnce(u64) -> Option<std::sync::Arc<crate::shadow::Shadow>>,
) -> u32 {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return 0;
    };
    if blocks
        .iter()
        .any(|b| b.start <= address && address - b.start < b.len)
    {
        return (address & 15) as u32;
    }
    find(address).map_or(0, |s| (s.gpu_offset(address) & 15) as u32)
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
pub(super) fn refresh_root_srv(
    list: &HostList,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    size: u64,
    len: u64,
) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

/// Binds host address `gpu` as the root view (`Arg::Srv` or `Arg::Cbv`) at `param`,
/// or falls back to `crate::shadow::zeros` when `gpu` is `None`. False if unavailable.
pub(super) fn root_at(
    sent: &mut Sent,
    list: &HostList,
    kind: Arg,
    gpu: Option<u64>,
    param: u32,
    compute: bool,
) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return record_guard_drop(
            GuardDrop::NoZerosBuffer,
            "draw: dropped, root view zeros fallback buffer unavailable",
        );
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, kind, gpu) };
    true
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
pub(super) fn root_srv_at(
    sent: &mut Sent,
    list: &HostList,
    gpu: Option<u64>,
    param: u32,
    compute: bool,
) -> bool {
    root_at(sent, list, Arg::Srv, gpu, param, compute)
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// One root parameter's argument as the host list has it.
#[derive(Default)]
pub(super) struct Had {
    /// 0 while not known, else the [`Arg`].
    pub(super) kind: u8,
    /// A view's address or a table's handle.
    pub(super) value: u64,
    /// A block of constants.
    pub(super) words: Vec<u32>,
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and vkd3d-proton does not compare
/// them: every set marks its parameter dirty, and the next draw sends the
/// driver what is dirty (the constants, the tables' offsets, the root
/// descriptors), equal or not.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
pub(super) struct Sent {
    pub(super) had: [Vec<Had>; 2],
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    pub(super) fn begin(&mut self, compute: bool) {
        self.had[usize::from(compute)]
            .iter_mut()
            .for_each(|h| h.kind = 0);
    }

    pub(super) fn forget(&mut self, compute: bool, param: u32) {
        if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = 0;
        }
    }

    pub(super) fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        &mut had[param as usize]
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    pub(super) unsafe fn set(
        &mut self,
        list: &HostList,
        compute: bool,
        param: u32,
        kind: Arg,
        value: u64,
    ) {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let had = self.at(compute, param);
        if (had.kind, had.value) == (kind as u8, value) {
            add(
                if table {
                    N::RootTablesSame
                } else {
                    N::RootViewsSame
                },
                1,
            );
            return;
        }
        (had.kind, had.value) = (kind as u8, value);
        add(if table { N::RootTables } else { N::RootViews }, 1);
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(
                    param,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value },
                ),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(
                    param,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value },
                ),
                (Arg::Constants, _) => unreachable!("constants use Sent::constants"),
            }
        }
    }

    /// Update the same per-list state used by begin and forget, returning
    /// the word range the caller must write at this bind point.
    pub(super) fn update_constants(
        &mut self,
        compute: bool,
        param: u32,
        values: &[u32],
    ) -> std::ops::Range<usize> {
        let had = self.at(compute, param);
        let previous = (had.kind == Arg::Constants as u8).then_some(had.words.as_slice());
        let range = constant_span(previous, values);
        if range.is_empty() {
            return range;
        }
        had.kind = Arg::Constants as u8;
        let changed = &values[range.clone()];
        if had.words.len() == values.len() {
            had.words[range.clone()].copy_from_slice(changed);
        } else {
            had.words.clear();
            had.words.extend_from_slice(values);
        }
        range
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    pub(super) unsafe fn constants(
        &mut self,
        list: &HostList,
        compute: bool,
        param: u32,
        values: &[u32],
    ) {
        use crate::tablefill::{N, add};
        let range = self.update_constants(compute, param, values);
        if range.is_empty() {
            add(N::RootConstantsSame, 1);
            return;
        }
        let changed = &values[range.clone()];
        add(N::RootConstants, 1);
        let (l, count, offset) = (&list.list, changed.len() as u32, range.start as u32);
        // SAFETY: the caller covers the parameter. Words outside the span are
        // already set on this list for this signature and bind point.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            }
        }
    }
}

// D3D12 preserves untouched root constants. Keep one call even when
// unchanged words separate the first and last changed word.
pub(super) fn constant_span(old: Option<&[u32]>, new: &[u32]) -> std::ops::Range<usize> {
    let Some(old) = old.filter(|v| v.len() == new.len()) else {
        return 0..new.len();
    };
    if old == new {
        return 0..0;
    }
    let first = old.iter().zip(new).position(|(a, b)| a != b).unwrap();
    let tail = old[first + 1..]
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    first..new.len() - tail
}
/// The bytes at `offset` of a buffer `width` long that a table's constant view's
/// root SRV may read in place: for a view of `filled` bytes the CPU filled, what
/// its raw view in a list read (`raw_at`, each source holds them on 256 bytes);
/// for bytes on the card (`None`), on to the buffer's end, as the heap view reads.
/// shortcut: past a card view's 256-byte rounding that reads the buffer's next
/// bytes where a list read zeros; copy on the card if a title is found to read there.
pub(super) fn constants_in_place(width: u64, offset: u64, filled: Option<u32>) -> u64 {
    let room = width.saturating_sub(offset);
    filled.map_or(room, |size| room.min(u64::from(size).next_multiple_of(256)))
}

/// The title bytes (address, size) a root SRV of a table's constant entry reads
/// that holds `view`, for a shader reading `end` bytes: a constant view's, or a
/// buffer view's from its first element, as a list's raw read of its slot read
/// them (`list_entry`), no more than `end`. None for a view of another kind.
pub(super) fn direct_bytes(view: &View, end: u32) -> Option<(u64, u32)> {
    match *view {
        View::Constant(address, size) => Some((address, size)),
        _ => crate::descriptor::host::buffer_range(view)
            .map(|(address, len)| (address, len.min(u64::from(end)) as u32)),
    }
}

/// Where a host list's root SRVs of table constant views read
/// ([`State::direct_constants`]), by (address, size, end): resolved once per
/// epoch (list id, refresh epoch, stage sequence, first title view heap);
/// emptied when any component moves (another list, its reset/refreshes, a
/// title copy changing what the stage find answers, or a heap swap). A copy
/// on the card is never kept ([`Constants::Copied`]).
pub(super) type DirectEpoch = (u64, u64, u64, usize);

#[derive(Default)]
pub(super) struct DirectMemo {
    pub(super) list: DirectEpoch,
    pub(super) at: crate::host::FastMap<(u64, u32, u32), Option<u64>>,
}

impl DirectMemo {
    /// What `epoch` resolved `key` to, if it did.
    pub(super) fn get(&mut self, epoch: DirectEpoch, key: (u64, u32, u32)) -> Option<Option<u64>> {
        if self.list != epoch {
            self.list = epoch;
            self.at.clear();
        }
        self.at.get(&key).copied()
    }

    /// Records `gpu` for `key` only if `epoch` is still current: a resolution
    /// begun before a heap/copy change must not poison the newer epoch.
    pub(super) fn put(&mut self, epoch: DirectEpoch, key: (u64, u32, u32), gpu: Option<u64>) {
        if self.list == epoch {
            self.at.insert(key, gpu);
        }
    }
}

/// A root SRV of a table's constant view reads in place what the view's raw
/// view in a list read (`raw_at`): its size rounded up to 256 bytes, within
/// the buffer; past those, zeros.
#[test]
pub(super) fn direct_constants_read_in_place_what_a_list_read() {
    // 16 bytes of view filled on the CPU, a shader reading 512: past 256 the list read zeros.
    assert_eq!(constants_in_place(1 << 20, 0, Some(16)), 256);
    assert_eq!(constants_in_place(1 << 20, 4096, Some(300)), 512);
    // The buffer's end comes first.
    assert_eq!(constants_in_place(4096 + 100, 4096, Some(300)), 100);
    assert_eq!(constants_in_place(4096, 8192, Some(300)), 0);
    // Bytes on the card read on to the buffer's end (title memory's could be stale).
    assert_eq!(constants_in_place(1 << 20, 4096, None), (1 << 20) - 4096);
    assert_eq!(constants_in_place(4096, 8192, None), 0);
}

/// A root SRV of a table's constant entry reads a constant view's bytes, or a
/// buffer view's from its first element as a list's raw read of its slot did,
/// no more than the shader reads; nothing for a view of another kind.
#[test]
pub(super) fn direct_constants_read_a_buffer_view_at_a_constant_entry_raw() {
    assert_eq!(
        direct_bytes(&View::Constant(0x2000, 512), 48),
        Some((0x2000, 512))
    );
    // A raw view of title memory at 0x10000, from element 4 (16 bytes in), 64 elements.
    let mut desc = [0u32; 16];
    desc[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
    (desc[4], desc[6], desc[8]) = (4, 64, D3D12_BUFFER_SRV_FLAG_RAW.0 as u32);
    desc[10] = 0x10000;
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let view = View::Placed(false, resource, desc);
    assert_eq!(direct_bytes(&view, 48), Some((0x10010, 48)));
    assert_eq!(direct_bytes(&view, 1024), Some((0x10010, 256)));
    assert_eq!(direct_bytes(&View::Sampler([0; 13]), 48), None);
}

/// A root SRV of a table's constant view is resolved once per host list
/// refresh epoch (`HostList::refresh_key`), and again for another list, after
/// the list's reset (a fresh id), or once its refreshes were emptied (a title
/// copy, deferred work: bytes it read may have moved).
#[test]
pub(super) fn direct_constants_resolve_once_per_host_list() {
    let mut memo = DirectMemo::default();
    let key = (0x2000, 512, 48);
    let epoch = (7, 0, 0, 0);
    assert_eq!(memo.get(epoch, key), None);
    memo.put(epoch, key, Some(0xA000));
    assert_eq!(memo.get(epoch, key), Some(Some(0xA000)));
    assert_eq!(memo.get(epoch, (0x2000, 512, 64)), None);
    memo.put(epoch, (0x3000, 16, 16), None);
    assert_eq!(memo.get(epoch, (0x3000, 16, 16)), Some(None));
    assert_eq!(memo.get((8, 0, 0, 0), key), None);
    assert_eq!(memo.get(epoch, key), None);
    // The same list at a new refresh epoch resolves again.
    memo.put(epoch, key, Some(0xA000));
    assert_eq!(memo.get((7, 1, 0, 0), key), None);
    memo.put((7, 1, 0, 0), key, Some(0xB000));
    assert_eq!(memo.get((7, 1, 0, 0), key), Some(Some(0xB000)));
    // A stage-sequence or heap change also clears.
    assert_eq!(memo.get((7, 1, 1, 0), key), None);
    memo.put((7, 1, 1, 0), key, Some(0xC000));
    assert_eq!(memo.get((7, 1, 1, 9), key), None);
    // A put begun under an old epoch is dropped, never poisons the new one.
    memo.put((7, 1, 1, 0), key, Some(0xD000));
    assert_eq!(memo.get((7, 1, 1, 9), key), None);
    memo.put((7, 1, 1, 9), key, Some(0xD000));
    assert_eq!(memo.get((7, 1, 1, 9), key), Some(Some(0xD000)));
}
