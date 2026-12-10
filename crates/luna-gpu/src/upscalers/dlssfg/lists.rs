use super::generator::*;
use super::*;

/// A list of ours and its allocator, our fence's value behind its last
/// run, and that run's marks for the card's time.
pub(super) struct OwnList {
    pub(super) allocator: ID3D12CommandAllocator,
    pub(super) list: ID3D12GraphicsCommandList,
    pub(super) sent: u64,
    pub(super) zones: crate::cardzones::OwnerLanded,
}

/// What the card's time goes under (`crate::cardzones`) in the list that
/// generates, before the generation; and in a list that shows a picture.
pub(super) const CARD_KEPT: &str = "layer: frame generation's copies of the title's picture";
pub(super) const CARD_SHOWN: &str = "layer: frame generation's pictures into the window";

/// Of lists whose last runs our fence was signalled `sent` behind (0: never
/// run), the places of those that have run by the fence's value `finished`,
/// in the order they ran.
pub(super) fn ran_in_order(sent: impl Iterator<Item = u64>, finished: u64) -> Vec<usize> {
    let mut ran: Vec<(u64, usize)> = sent
        .enumerate()
        .filter(|&(_, sent)| sent != 0 && sent <= finished)
        .map(|(place, sent)| (sent, place))
        .collect();
    ran.sort_unstable();
    ran.into_iter().map(|(_, place)| place).collect()
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
pub(super) struct Pictures {
    pub(super) kept: ID3D12Resource,
    pub(super) generated: Vec<ID3D12Resource>,
    pub(super) over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    pub(super) made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    pub(super) over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Made {
    pub(super) generator: Generator,
    /// The pictures' width, height and format.
    pub(super) picture: (u32, u32, i32),
    pub(super) render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    pub(super) flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
pub(super) struct Feature {
    pub(super) of: Of,
    pub(super) made_for: Made,
}

pub(super) enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
pub(super) struct NgxFeature {
    pub(super) handle: usize,
    pub(super) params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else {
            return;
        };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Shown {
    Generated(usize),
    Kept,
}

pub(super) enum ShowFrom {
    Title,
    Pacer,
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
pub(super) fn take_due(
    waiting: &mut VecDeque<(Instant, Shown)>,
    now: Instant,
) -> Option<(Shown, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown)) = waiting.front() {
        if at > now {
            break;
        }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some((shown, skipped));
        }
        skipped += 1;
    }
    None
}
