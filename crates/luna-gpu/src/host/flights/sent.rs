use super::ranges::*;
use super::touch::*;
use super::*;

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
pub(crate) fn release(flight: &Flight) {
    // Borrow ranges in the common case; allocate only when ranges from
    // back and closed need to be merged for the same shadow.
    let mut all: Vec<(
        &std::sync::Arc<crate::shadow::Shadow>,
        std::borrow::Cow<'_, [(usize, usize)]>,
    )> = flight
        .back
        .iter()
        .map(|(shadow, ranges)| (shadow, std::borrow::Cow::Borrowed(ranges.as_slice())))
        .collect();
    for (shadow, ranges, _) in &flight.closed {
        match all
            .iter_mut()
            .find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow))
        {
            Some((_, list)) => {
                let number = flight.number;
                merge_release_ranges(list, ranges, |range| {
                    crate::shadow::race(1, || {
                        format!(
                            "flight {number}: {range:x?} both written and closed, or closed twice"
                        )
                    });
                });
            }
            None => all.push((shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (*shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back
                        .iter()
                        .any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| {
                            std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)
                        }) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || {
                    format!(
                        "flight {number} released {range:x?}, which flight {later} in the air declared"
                    )
                });
            }
        }
    }
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
pub(crate) struct Sent {
    /// Its number among the submissions started.
    pub(crate) number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    pub(crate) queue: usize,
    pub(crate) fence: u64,
    pub(crate) card: Option<CardPlan>,
    pub(crate) back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    pub(crate) closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    pub(crate) backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    pub(crate) writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run.
    pub(crate) touch: Option<FlightTouch>,
    /// The marks of its lists of the layer's own (`crate::cardzones`).
    pub(crate) layers: Vec<crate::cardzones::Layer>,
    /// How its lists were sent (`crate::cardzones::sent_at`).
    pub(crate) sent_at: crate::cardzones::Sending,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
pub(crate) struct Flight {
    pub(crate) number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    pub(crate) queue: usize,
    pub(crate) fence: u64,
    pub(crate) lists: Vec<crate::list::Detached>,
    pub(crate) order: Vec<usize>,
    pub(crate) card: Option<CardPlan>,
    pub(crate) back: Vec<Declared>,
    pub(crate) closed: Vec<Closed>,
    pub(crate) backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    pub(crate) touch: Option<FlightTouch>,
    /// As [`Sent`]'s, landed with its lists.
    pub(crate) layers: Vec<crate::cardzones::Layer>,
    /// As [`Sent`]'s.
    pub(crate) sent_at: crate::cardzones::Sending,
}

impl Flight {
    /// What this flight touches, materialized once on first cross-queue query.
    pub(crate) fn touch_ref(&self) -> Option<&Touch> {
        Some(self.touch.as_ref()?.get_or_build(|noted, from| {
            let runs: Vec<&HostList> = self.order.iter().map(|&i| self.lists[i].host()).collect();
            Touch::of(&runs, self.card.as_ref(), noted, from)
        }))
    }
}
