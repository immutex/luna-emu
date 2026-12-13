#[cfg(feature = "diagnostics")]
use super::check::{check, settle};
use super::drawn::told;
use super::hosted::*;
use super::queue::*;
use super::registry::*;
use super::reporting::*;
use super::shapes::*;
use super::*;

#[cfg(feature = "diagnostics")]
use super::lookup::*;

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory, offset of its bytes, staging arena index, and shape;
    /// none: no copy.
    pub(super) from: Option<(ID3D12Resource, u64, Option<usize>, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<ID3D12Resource> {
        self.from.as_ref().map(|(buffer, ..)| buffer.clone())
    }

    /// The staging arena index, or `None` for an own buffer.
    pub(crate) fn arena(&self) -> Option<usize> {
        self.from.as_ref().and_then(|(_, _, arena, _)| *arena)
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(
        &self,
    ) -> Option<(
        &ID3D12Resource,
        Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    )> {
        let (buffer, offset, _, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(|(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.Offset += offset;
                (sub, footprint)
            })
            .collect();
        Some((buffer, copies))
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Vec<u64>,
    /// Slots made again whatever their record (`LARP_FILLED_LEVELS`).
    pub(crate) remakes: Vec<u64>,
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
pub(crate) fn take() -> Option<Drained> {
    let _zone = luna_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame();
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    if filled_on() {
        filled_watch();
    }
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture workers have not reached yet (in parallel when >= 2 wait),
    // and only then waits for uploads a worker is already reading so head-of-line
    // reads never block waiting detiles.
    let (pending, mirrors, unbind, remakes) = loop {
        let (waiting, reading) = with_queue(|q| {
            let mut waiting = Vec::new();
            let mut reading = Vec::new();
            for p in &q.uploads {
                match *p.late.state() {
                    Bytes::Waiting => waiting.push(p.late.clone()),
                    Bytes::Reading => reading.push(p.late.clone()),
                    _ => {}
                }
            }
            (waiting, reading)
        });
        if waiting.len() >= 2 {
            let jobs: Vec<Box<dyn FnOnce() + Send>> = waiting
                .into_iter()
                .map(|late| Box::new(move || read_late(&late, true)) as Box<dyn FnOnce() + Send>)
                .collect();
            crate::shadow::wide_run(jobs);
        } else {
            for late in &waiting {
                read_late(late, true);
            }
        }
        for late in &reading {
            read_late(late, true);
        }
        let taken = with_queue(|q| {
            if q.uploads
                .iter()
                .any(|p| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading))
            {
                return None;
            }
            if q.uploads.is_empty()
                && q.mirrors.is_empty()
                && q.unbind.is_empty()
                && q.remakes.is_empty()
            {
                return Some(None);
            }
            q.bytes = 0;
            Some(Some((
                std::mem::take(&mut q.uploads),
                std::mem::take(&mut q.mirrors),
                std::mem::take(&mut q.unbind),
                std::mem::take(&mut q.remakes),
            )))
        });
        match taken {
            Some(taken) => break taken?,
            None => continue,
        }
    };
    add(DRAINS, 1);
    let mut uploads = Vec::with_capacity(pending.len());
    // Uploads that brought no copy: their entries leave below, where they
    // are still the very texture that was uploaded.
    let mut uncoppied: Vec<(u64, Arc<Hosted>)> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset, arena)), _) => {
                Some((buffer, offset, arena, late.shape.clone()))
            }
            _ => None,
        };
        if let Some((_, _, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        if from.is_none() {
            uncoppied.push((late.address, late.hosted.clone()));
        }
        uploads.push(Upload {
            hosted: late.hosted.clone(),
            from,
        });
    }
    // What brought no copy leaves the registry where it is still the
    // entry's texture — one pass over all of them: another texture there
    // by now stands.
    if !uncoppied.is_empty() {
        with_registry(|r| {
            for (address, hosted) in &uncoppied {
                if r.entries
                    .get(address)
                    .is_some_and(|e| Arc::ptr_eq(&e.hosted, hosted))
                {
                    r.unplace(*address);
                    told(*address);
                }
            }
        });
    }
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained {
        unbind,
        uploads,
        mirrors,
        remakes,
    })
}

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}
