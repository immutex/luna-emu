use super::meter::*;
use super::*;

pub(crate) struct Presenter {
    pub(super) swap_chain: IDXGISwapChain3,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: DXGI_FORMAT,
    pub(super) copy: HostList,
    /// With presents sent ahead ([`late`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    pub(super) ahead: Vec<(HostList, u64)>,
    /// Submission numbers of previously presented frames kept to bound GPU
    /// frame latency (`LARP_MAX_FRAME_LATENCY`) when Reflex pre-tick sleep is
    /// disabled (`LARP_REFLEX_SLEEP=0`).
    pub(super) present_flights: std::collections::VecDeque<u64>,
    pub(super) hwnd: HWND,
    pub(super) meter: Meter,
}

/// The profiler's plots (`luna_tracy`), at each present: the frame's
/// time and its share of counters, some of which the lines below take
/// every second (`Second`) or every five (`Lines`, diagnostics builds).
/// Each is read at every present and the difference plotted; a counter
/// taken by a line counts from 0 again.
pub(crate) struct Plots {
    pub(super) at: Option<std::time::Instant>,
    pub(super) last: [u64; PLOTTED],
}

/// [`Plots::read`]'s figures, and those of them the one-second lines take.
pub(crate) const PLOTTED: usize = 17;
pub(crate) const TAKEN_EACH_SECOND: [usize; 7] = [2, 4, 5, 6, 7, 8, 9];
#[cfg(feature = "diagnostics")]
pub(crate) const TAKEN_BY_LINES: [usize; 7] = [10, 11, 12, 13, 14, 15, 16];

impl Plots {
    pub(crate) fn new() -> Plots {
        Plots {
            at: None,
            last: Plots::read(),
        }
    }

    pub(crate) fn read() -> [u64; PLOTTED] {
        let mut v = [0; PLOTTED];
        if !luna_tracy::ON {
            return v;
        }
        v[0] = crate::draw::drawn();
        v[1] = crate::draw::dispatched();
        v[2] = crate::draw::dropped_now();
        v[3] = STARTED.load(Ordering::Relaxed);
        v[4] = SUBMISSION_US[0].load(Ordering::Relaxed);
        v[5] = SUBMISSION_US[1].load(Ordering::Relaxed);
        for i in 0..2 {
            v[6 + i] = PREPARING[i].load(Ordering::Relaxed);
        }
        v[8] = COPY_BACK[0].load(Ordering::Relaxed);
        v[9] = COPY_BACK[1].load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, count};
            for (i, c) in [
                C::Copies,
                C::CopyBytes,
                C::Refreshes,
                C::RefreshBytes,
                C::RecordCalls,
                C::RecordNs,
                C::WatchUs,
            ]
            .into_iter()
            .enumerate()
            {
                v[10 + i] = count(c);
            }
        }
        v
    }

    /// A frame was presented: its plots.
    pub(crate) fn frame(&mut self) {
        if !luna_tracy::ON {
            return;
        }
        let now = Plots::read();
        let d: [f64; PLOTTED] = std::array::from_fn(|i| now[i].saturating_sub(self.last[i]) as f64);
        self.last = now;
        let at = std::time::Instant::now();
        if let Some(before) = self.at.replace(at) {
            luna_tracy::plot!("frame ms", (at - before).as_secs_f64() * 1e3);
        }
        luna_tracy::plot!("draws", d[0]);
        luna_tracy::plot!("dispatches", d[1]);
        luna_tracy::plot!("draws dropped", d[2]);
        luna_tracy::plot!("pipelines being made", crate::pipeline::making() as f64);
        luna_tracy::plot!("submissions", d[3]);
        luna_tracy::plot!("submissions: preparing ms", d[4] / 1e3);
        luna_tracy::plot!("submissions: waiting for the card ms", d[5] / 1e3);
        luna_tracy::plot!("copies ms", d[6] / 1e6);
        luna_tracy::plot!("copies MB", d[7] / 1e6);
        luna_tracy::plot!("copying back ms", d[8] / 1e3);
        luna_tracy::plot!("copying back MB", d[9] / 1e6);
        #[cfg(feature = "diagnostics")]
        {
            luna_tracy::plot!("title copies", d[10]);
            luna_tracy::plot!("title copies MB", d[11] / 1e6);
            luna_tracy::plot!("refreshes", d[12]);
            luna_tracy::plot!("refreshes MB", d[13] / 1e6);
            luna_tracy::plot!("list calls", d[14]);
            luna_tracy::plot!("list calls ms", d[15] / 1e6);
            luna_tracy::plot!("write-watch askings ms", d[16] / 1e3);
        }
    }

    /// The counters `which` were taken (set to 0) by a line.
    pub(crate) fn taken(&mut self, which: &[usize]) {
        for &i in which {
            self.last[i] = 0;
        }
    }
}
