/// The figures of the logged frame-rate line, summed over every second
/// since it was last logged ([`Meter::frame`]): each second adds its totals,
/// so the line is of all those seconds and not of the last one alone.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Headline {
    pub(super) secs: f64,
    pub(super) frames: f64,
    /// Per [`HEADLINE_FIGURES`]: the totals.
    pub(super) sums: [f64; HEADLINE_FIGURES],
    /// The card's busy percent times the seconds it was counted for, and
    /// those seconds.
    pub(super) busy: f64,
    pub(super) busy_secs: f64,
}

/// The per-frame figures of the line, in order: ms preparing, ms waiting
/// for the GPU, ms of copies and their MB, ms copying back and its MB,
/// draws, draws dropped, indirect executions.
pub(crate) const HEADLINE_FIGURES: usize = 9;

impl Headline {
    /// A second `secs` long of `frames` frames, with these per-frame
    /// figures and the card's busy percent where it was counted.
    pub(crate) fn add(
        &mut self,
        secs: f64,
        frames: f64,
        per_frame: [f64; HEADLINE_FIGURES],
        busy: Option<f64>,
    ) {
        self.secs += secs;
        self.frames += frames;
        for (sum, figure) in self.sums.iter_mut().zip(per_frame) {
            *sum += figure * frames;
        }
        if let Some(busy) = busy {
            self.busy += busy * secs;
            self.busy_secs += secs;
        }
    }

    /// Over all its seconds: frames a second, ms a frame, the per-frame
    /// figures, the card's busy percent (if any second counted it).
    pub(crate) fn figures(&self) -> (f64, f64, [f64; HEADLINE_FIGURES], Option<f64>) {
        let frames = self.frames.max(1.0);
        let fps = if self.secs > 0.0 {
            self.frames / self.secs
        } else {
            0.0
        };
        let ms = self.secs * 1000.0 / frames;
        let busy = (self.busy_secs > 0.0).then(|| self.busy / self.busy_secs);
        (fps, ms, self.sums.map(|sum| sum / frames), busy)
    }
}

/// The release this executable was built as, for the window's caption and the log: what
/// `LARP_BUILD` said when it was compiled (a release build sets it, as `v1.2.4-amd`), or
/// "dev" for any other build.
pub fn build_name() -> &'static str {
    match option_env!("LARP_BUILD") {
        Some(name) if !name.trim().is_empty() => name.trim(),
        _ => "dev",
    }
}
