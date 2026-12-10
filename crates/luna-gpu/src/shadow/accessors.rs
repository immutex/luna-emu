use super::*;

impl super::Shadow {
    /// The host GPU address of a title address inside the buffer.
    /// GPU virtual address of the start of `self.buffer` (`self.start`).
    pub(crate) fn gpu_base(&self) -> u64 {
        self.gpu
    }

    /// Byte offset of title `address` from the start of `self.buffer`.
    pub(crate) fn gpu_offset(&self, address: u64) -> u64 {
        address - self.start
    }

    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Bytes from a title address to the end of the host buffer: a copy in
    /// the card's memory is made on 64 KiB ([`Shadow::owned_copy`],
    /// [`Shadow::uploaded_copy`]), so a view the host wants on 256 bytes
    /// has room past the title's last byte.
    pub(crate) fn room(&self, address: u64) -> u64 {
        let width = if self.owned {
            self.len.next_multiple_of(1 << 16)
        } else {
            self.len
        };
        (self.start + width).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// An answer of [`find`] the bind path kept (`crate::draw`) is used again: a window's use is noted
    /// as [`loose`] notes each ask, so that [`let_go_idle`] lets it go only
    /// after the idle time from its last use.
    pub(crate) fn used_again(&self) {
        if self.window {
            crate::host::note_used(&self.used);
        }
    }

    /// A use by `list` of `len` bytes at `address` of a copy it asked for
    /// already ([`Shadow::refresh`]) with nothing emptied since
    /// (`HostList::refresh_key`): the list holds the copy and brings it up
    /// to date, so what is left of the ask is the window's use noted
    /// ([`Shadow::used_again`]) and, for a buffer object's copy, the list's
    /// use of it while a write lock on it is open (a lock may open between
    /// two uses).
    pub(crate) fn used_by(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        len: u64,
        ask: crate::askwhy::Ask,
    ) {
        self.used_again();
        if let Some(object) = &self.uploaded
            && object.lock_open()
            && list.note_open_use(object)
        {
            #[cfg(feature = "diagnostics")]
            crate::bufobj::rings::used(
                object,
                address,
                len,
                len.min(self.start + self.len - address),
                ask.who_words(),
            );
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len, ask);
    }

    /// Whether the copy is a window of memory in no known buffer.
    pub(crate) fn window(&self) -> bool {
        self.window
    }

    /// Whether the copy is of a taken buffer (`crate::wcheap`).
    pub(crate) fn taken(&self) -> bool {
        self.taken
    }

    /// Diagnostic peek (rate-limited callers only): the copy's CPU-mapped
    /// bytes at `address` into `out`, if the copy has a CPU mapping there.
    /// A racing read is accepted: the caller compares title memory against
    /// it after the fact.
    pub(crate) fn peek(&self, address: u64, out: &mut [u8]) -> bool {
        let Some(at) = self.offset_in(address) else {
            return false;
        };
        // An owned copy's bytes live behind `direct_data` (GPU-upload
        // mapping), a mirrored one's behind `data`.
        let base = if !self.data.is_null() {
            self.data
        } else {
            self.direct_data
        };
        if base.is_null() || at as usize + out.len() > self.len as usize {
            return false;
        }
        // SAFETY: bounds checked above, inside this copy's mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(at as usize), out.as_mut_ptr(), out.len())
        };
        true
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }
}
