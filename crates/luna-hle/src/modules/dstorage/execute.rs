use super::command::*;
use super::factory::*;
use super::file::*;
use super::request::*;
use super::scratch::*;
use super::unpack::*;
use super::*;

/// A short actionable hint for common source-data failures.
fn failure_hint(hr: HRESULT) -> Option<&'static str> {
    match hr {
        INVALID_DATA => Some(
            "the compressed source was rejected as invalid; if this repeats for one title, verify its game files",
        ),
        END_OF_FILE => Some(
            "the requested range extends past the source length; check the request offset and file size",
        ),
        _ => None,
    }
}

/// Says why a request failed; its result.
pub(super) fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        hint = ?failure_hint(hr),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
pub(super) fn execute(request: &Request, into: Option<&Destination>) -> Result<Served, HRESULT> {
    let _zone = luna_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = text(request.name),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        let bytes = if options & MEMORY_SOURCE == 0 {
            let mut data = ScratchBuf::take(ScratchSlot::Source, size);
            read_into(request, data.as_mut_slice())
                .map_err(|hr| fail(hr, "reading the plain source"))?;
            Some(data)
        } else {
            None
        };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes {
                    out.copy_from_slice(data);
                } else {
                    read_into(request, out)?;
                }
                Ok(size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 {
        Some(bcpack_tables()?)
    } else {
        None
    };
    // The store: a BCPack request from a file it holds is written from
    // there, through the same destination path as a decode.
    let wanted = store::wanted(request, file_id(request));
    let stored = wanted
        .as_ref()
        .and_then(|w| stats::timed(Phase::Store, || w.get()));
    if let (Some(wanted), Some(stored)) = (&wanted, stored) {
        let bytes = stored.bytes();
        if store::check() {
            let mut decoded = vec![0; size];
            let n = unpacked_source(request, bc)
                .and_then(|source| unpack(request, bc, tables, &source, &mut decoded))
                .ok();
            wanted.checked(request, bytes, n.map(|n| &decoded[..n]));
        }
        let n = bytes.len().min(size);
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                out[..n].copy_from_slice(&bytes[..n]);
                Ok(n)
            })
        })?;
        return Ok(Served::Stored);
    }
    let source = unpacked_source(request, bc)?;
    let mut kept = None;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            let n = unpack(request, bc, tables, &source, out)?;
            if let Some(wanted) = &wanted {
                kept = stats::timed(Phase::Store, || wanted.keep(&out[..n]));
            }
            Ok(n)
        })
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The store's name for a request's file (none for a memory source).
pub(super) fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; `QueuedRequest` holds a reference on
    // it until the request finishes.
    // request completes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

#[cfg(test)]
mod failure_hint_tests {
    use super::*;

    #[test]
    fn invalid_source_errors_include_a_repair_hint() {
        assert!(failure_hint(INVALID_DATA).is_some_and(|hint| {
            hint.contains("compressed source") && hint.contains("verify its game files")
        }));
        assert!(failure_hint(END_OF_FILE).is_some_and(|hint| {
            hint.contains("requested range") && hint.contains("file size")
        }));
        assert_eq!(failure_hint(E_INVALIDARG), None);
    }
}
