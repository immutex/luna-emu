#[cfg(not(feature = "diagnostics"))]
use super::after::*;
#[cfg(not(feature = "diagnostics"))]
use super::alloc::*;
#[cfg(not(feature = "diagnostics"))]
use super::before::*;
#[cfg(not(feature = "diagnostics"))]
use super::config::*;
#[cfg(not(feature = "diagnostics"))]
use super::constants::*;
#[cfg(not(feature = "diagnostics"))]
use super::consts::*;
use super::counts::*;
#[cfg(not(feature = "diagnostics"))]
use super::line::*;
#[cfg(not(feature = "diagnostics"))]
use super::rows::*;
#[cfg(not(feature = "diagnostics"))]
use super::saver::*;
#[cfg(not(feature = "diagnostics"))]
use super::session::*;
#[cfg(not(feature = "diagnostics"))]
use super::writer::*;
use super::*;

pub(super) struct ConstRange {
    pub(super) place: String,
    pub(super) address: u64,
    /// The bytes kept, and the view's size.
    pub(super) size: u32,
    pub(super) view: u32,
    pub(super) bind: Vec<u8>,
    pub(super) submit: Option<Vec<u8>>,
    pub(super) card: Result<Dest, &'static str>,
}

pub(super) struct Exec {
    pub(super) id: u64,
    pub(super) program: String,
    pub(super) what: String,
    pub(super) list: u64,
    /// Its place among the list's watched executions.
    pub(super) pos: u32,
    pub(super) record_frame: u64,
    pub(super) toggle: bool,
    /// Set at the list's submission: the run's submission ordinal, the
    /// list's place in it, the frame.
    pub(super) submission: u64,
    pub(super) in_submission: u32,
    pub(super) frame: u64,
    pub(super) full: bool,
    pub(super) copies: Vec<TexCopy>,
    pub(super) consts: Vec<ConstRange>,
}

#[derive(Default)]
pub(super) struct Frame {
    pub(super) frame: u64,
    /// Submission ordinals at the title's heap flips, at its present, and
    /// after the host's present.
    pub(super) flips: Vec<u64>,
    pub(super) present: Option<u64>,
    pub(super) host_present: Option<u64>,
    pub(super) execs: Vec<Exec>,
    /// Executions counted only: program, count, first and last submission.
    pub(super) counted: Vec<(String, u64, u64, u64)>,
}

#[derive(Default)]
pub(super) struct Frames {
    pub(super) ring: VecDeque<Frame>,
    pub(super) toggle: VecDeque<Frame>,
}

pub(super) fn frame_in(frames: &mut VecDeque<Frame>, frame: u64) -> &mut Frame {
    let at = match frames.iter().rposition(|f| f.frame == frame) {
        Some(at) => at,
        None => {
            let at = frames
                .iter()
                .rposition(|f| f.frame < frame)
                .map_or(0, |i| i + 1);
            frames.insert(
                at,
                Frame {
                    frame,
                    ..Frame::default()
                },
            );
            at
        }
    };
    &mut frames[at]
}

pub(super) static FRAMES: Mutex<Frames> = Mutex::new(Frames {
    ring: VecDeque::new(),
    toggle: VecDeque::new(),
});
/// Watched executions of lists not yet submitted, by list id.
pub(super) static PENDING: Mutex<Option<HashMap<u64, Vec<Exec>>>> = Mutex::new(None);
pub(super) static NEXT: AtomicU64 = AtomicU64::new(1);
/// Per watched entry: the frame and the executions of it so far.
pub(super) static FIRSTS: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());

pub(super) fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock_or_poison()
}

// ----------------------------------------------------------------------------
// The card's side: the ring and the pool
