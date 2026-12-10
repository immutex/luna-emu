use super::lists::*;
use super::presentings::*;
use super::running::*;
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::Release};

/// Graphics command lists sent to the queue since the last present armed
/// the midframe pacer (`graphics_submitted` counts them).
pub(super) static MIDFRAME_LISTS: AtomicUsize = AtomicUsize::new(0);
/// The list count at which the waiting title picture is injected early
/// (0: not armed).
pub(super) static MIDFRAME_TARGET: AtomicUsize = AtomicUsize::new(0);

impl Drop for Presenting {
    fn drop(&mut self) {
        MIDFRAME_TARGET.store(0, Release);
    }
}

/// Whether single-queue GPU-work-midpoint pacing is enabled for 2x FG
/// (`LARP_FG_MIDFRAME`: `1` enables anywhere, `0` disables anywhere;
/// unset defaults to on under Wine/Proton where drivers such as RADV expose a
/// single graphics queue, and off on native Windows).
pub(super) fn midframe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match luna_core::config::env_var_result("FG_MIDFRAME") {
            Ok(v) if v.trim() == "1" => true,
            Ok(v) if v.trim() == "0" => false,
            _ => crate::host::on_wine(),
        };
        if on {
            tracing::info!("frame generation: GPU-work-midpoint pacing on (LARP_FG_MIDFRAME)");
        }
        on
    })
}

/// The closed-loop state of the GPU-work-midpoint pacer, behind
/// [`Presenting`]'s lock.
pub(super) struct Midframe {
    prev_lists: f64,
    pub(super) split_frac: f64,
    /// Pending GPU fence observations: `(fence_value, is_generated, was_injected)`.
    observe: VecDeque<(u64, bool, bool)>,
    last_gpu_gen: Option<Instant>,
    last_gpu_kept: Option<Instant>,
    last_dt_gen_to_kept: Option<(f64, bool)>,
}

impl Midframe {
    pub(super) fn new() -> Self {
        Self {
            prev_lists: 0.0,
            split_frac: 0.50,
            observe: VecDeque::new(),
            last_gpu_gen: None,
            last_gpu_kept: None,
            last_dt_gen_to_kept: None,
        }
    }

    /// Updates the smoothed command-list count from the completed frame and
    /// returns the next frame's injection threshold (0 when midframe pacing
    /// should not arm).
    pub(super) fn arm_for_next_frame(&mut self, prev: usize, each: u32) -> usize {
        if prev > 0 {
            self.prev_lists = if self.prev_lists == 0.0 {
                prev as f64
            } else {
                self.prev_lists * 0.85 + prev as f64 * 0.15
            };
        }
        if each == 1 && self.prev_lists >= 4.0 {
            (self.prev_lists * self.split_frac)
                .round()
                .clamp(1.0, self.prev_lists) as usize
        } else {
            0
        }
    }

    pub(super) fn push_observe(&mut self, fence: u64, is_gen: bool, injected: bool) {
        if self.observe.len() >= 12 {
            self.observe.pop_front();
        }
        self.observe.push_back((fence, is_gen, injected));
    }

    /// Records one completed GPU present timestamp and nudges `split_frac` so
    /// `Gen -> Kept` and `Kept -> Gen` converge to an equal 50/50 split.
    pub(super) fn record_gpu_completion(&mut self, now: Instant, is_gen: bool, injected: bool) {
        if is_gen {
            if let Some(t_kept) = self.last_gpu_kept {
                let dt2 = now.saturating_duration_since(t_kept).as_secs_f64() * 1e3;
                if (0.1..=150.0).contains(&dt2)
                    && let Some((dt1, was_injected)) = self.last_dt_gen_to_kept.take()
                    && was_injected
                {
                    let total = dt1 + dt2;
                    if (4.0..=150.0).contains(&total) {
                        let ratio = dt1 / total;
                        let err = (ratio - 0.50).clamp(-0.20, 0.20);
                        self.split_frac = (self.split_frac - 0.10 * err).clamp(0.10, 0.90);
                    }
                }
            }
            self.last_gpu_gen = Some(now);
        } else {
            if let Some(t_gen) = self.last_gpu_gen {
                let dt1 = now.saturating_duration_since(t_gen).as_secs_f64() * 1e3;
                if (0.1..=150.0).contains(&dt1) {
                    self.last_dt_gen_to_kept = Some((dt1, injected));
                }
            }
            self.last_gpu_kept = Some(now);
        }
    }

    pub(super) fn drain_completed(&mut self, fence: &ID3D12Fence) {
        // SAFETY: our fence.
        let done = unsafe { fence.GetCompletedValue() };
        let now = Instant::now();
        while let Some(&(val, is_gen, injected)) = self.observe.front() {
            if done < val {
                break;
            }
            self.observe.pop_front();
            self.record_gpu_completion(now, is_gen, injected);
        }
    }

    pub(super) fn clear_observe(&mut self) {
        self.observe.clear();
    }

    pub(super) fn observing(&self) -> bool {
        !self.observe.is_empty()
    }
}

/// Called on the graphics submission thread right after a batch of `n_lists`
/// command lists has been sent to `GRAPHICS` (with no `Host` lock held).
/// When `LARP_FG_MIDFRAME` is active and `Kept(N)` is still waiting while
/// Frame N+1 crosses the self-calibrated GPU-work midpoint, injects
/// `Kept(N)` directly onto `GRAPHICS` so `Gen(N) -> Kept(N)` and
/// `Kept(N) -> Gen(N+1)` split the GPU frame evenly on a single graphics
/// queue.
pub(crate) fn graphics_submitted(host: &Host, n_lists: usize) {
    if !midframe_on() || n_lists == 0 {
        return;
    }
    let total = MIDFRAME_LISTS.fetch_add(n_lists, Relaxed) + n_lists;
    let target = MIDFRAME_TARGET.load(std::sync::atomic::Ordering::Acquire);
    if target == 0 || total < target {
        return;
    }
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else {
        MIDFRAME_TARGET.store(0, Release);
        return;
    };
    let target = MIDFRAME_TARGET.load(std::sync::atomic::Ordering::Acquire);
    if target == 0 || total < target {
        return;
    }
    MIDFRAME_TARGET.store(0, Release);
    if let Some((_, shown)) = p.waiting.pop_front() {
        p.anchor = None;
        let before = p.sent;
        p.show(host, shown, ShowFrom::Pacer);
        if p.sent > before {
            p.mid.push_observe(p.sent, false, true);
        }
        drop(presenting);
        WAITING.notify_one();
    }
}
