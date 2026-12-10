use super::avail::*;
use super::camera::*;
use super::consts::*;
use super::dispatched::*;
use super::feature::*;
use super::generator::*;
use super::giveup::*;
use super::inputs::*;
use super::lists::*;
use super::lists::{CARD_KEPT, CARD_SHOWN, ran_in_order};
use super::pacing::*;
use super::present::*;
use super::presentings::*;
use super::running::*;
use super::streamline::*;
use super::versions::*;
use super::view::*;

/// The card's time is summed by a mark's name: two kinds of work under
/// one name are one row, and a name changed changes the rows a report
/// is read by.
#[test]
fn each_generator_and_each_list_of_ours_has_a_card_name_of_its_own() {
    let mut names: Vec<&str> = Generator::ALL.iter().map(|g| g.card_name()).collect();
    names.extend([CARD_KEPT, CARD_SHOWN]);
    let wanted = [
        "layer: DLSS frame generation",
        "layer: FSR frame generation",
        "layer: MVFG frame generation",
        "layer: DittoSR frame generation",
        "layer: frame generation's copies of the title's picture",
        "layer: frame generation's pictures into the window",
    ];
    assert_eq!(names, wanted);
}

/// The profiler's row takes zones in the order the card ran them.
#[test]
fn lists_that_have_run_land_in_the_order_they_ran() {
    // By place: run fifth, never run, run third, still to run, run fourth.
    let sent = [5, 0, 3, 7, 4];
    assert_eq!(ran_in_order(sent.into_iter(), 6), [2, 4, 0]);
    assert_eq!(ran_in_order(sent.into_iter(), 7), [2, 4, 0, 3]);
    assert_eq!(ran_in_order(sent.into_iter(), 2), [0usize; 0]);
}
