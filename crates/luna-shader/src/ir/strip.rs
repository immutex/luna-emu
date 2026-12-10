use super::order::*;
use super::rename::*;
use super::types::*;
use super::ways::*;

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left
/// walk the body with EXEC clear. The body is then code every lane runs,
/// which a console wave run as two host waves needs for the barriers of its
/// exchanges and LDS accesses.
/// Vector instructions and every effect are masked by EXEC, as on the
/// console. Scalar code is not: the console takes the branch when no lane of
/// the wave is left and then runs none of the body, while here such a wave
/// would walk the body's scalar loads and loops on whatever its registers
/// hold. So the branch instruction stays where it was, as the last of a
/// block that only goes on ([`left`]): the lowering asks there whether the
/// wave has a lane left, and a wave that has none loads and stores nothing
/// behind it and leaves every loop at its next test ([`ways`]). A branch
/// whose region that cannot be done for is not left out ([`unfit`]).
/// A program too long for the branch to reach its end has the other form of the same
/// early-out: `s_cbranch_execnz` over a far jump to that end ([`early_out_continuation`]).
/// That one has no mark: the instruction goes, as it did before the marks.
/// `None` if the program has no such branch.
pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    let which = (0..p.blocks.len())
        .filter_map(|b| Some((b, early_out_continuation(p, b)?)))
        .collect();
    strip(p, which)
}

/// `p` with the branches closing the blocks of `which` left out (each with the block it
/// goes on to): an `s_cbranch_execz` keeps its instruction as the mark of where a wave would
/// have left ([`left`]); the other branch (an `s_cbranch_execnz` over a far jump, see
/// [`early_out_continuation`]) has no mark and goes. Branches that turn out [`unfit`] are
/// put back, until none is. `None` if no branch is left out.
pub(super) fn strip(p: &Program, mut which: Vec<(usize, usize)>) -> Option<Program> {
    loop {
        if which.is_empty() {
            return None;
        }
        let mut blocks = p.blocks.clone();
        for &(b, next) in &which {
            leave_out(p, &mut blocks, b, next);
        }
        for block in &mut blocks {
            block.phis.clear();
        }
        link(&mut blocks);
        split_irreducible(&mut blocks).ok()?;
        let stripped = rename(blocks, p.wave64, p.vgprs);
        if !gone_on() {
            return Some(stripped);
        }
        let bad = unfit(&stripped);
        if bad.is_empty() {
            return Some(stripped);
        }
        let mark = |b: usize| p.blocks[b].insts.last().map(|i| i.machine.offset);
        let before = which.len();
        which.retain(|&(b, _)| mark(b).is_none_or(|m| !bad.contains(&m)));
        if which.len() == before {
            return None;
        }
    }
}

/// Leaves out the branch that closes block `b` of `p`: the block goes on to `next`. The
/// instruction goes, unless it is a mark ([`is_mark`]) of a program that keeps them
/// ([`gone_on`]; without the repair it always went). The far jump of an `s_cbranch_execnz`
/// early-out that no one reaches now is emptied, for its values are the program's before.
pub(super) fn leave_out(p: &Program, blocks: &mut [Block], b: usize, next: usize) {
    blocks[b].exit = Exit::Jump(next);
    if !gone_on() || !is_mark(p, b) {
        blocks[b].insts.pop();
    }
    if let Exit::Branch { taken, not_taken } = p.blocks[b].exit
        && next == taken
        && p.blocks[not_taken].preds == [b]
    {
        blocks[not_taken].insts.clear();
        blocks[not_taken].exit = Exit::End;
    }
}

/// Whether the stripped forms of the program being translated keep the `s_cbranch_execz`
/// branches they leave out as marks and keep a wave with no lane left there from the region
/// behind them: for the programs `emit::by_hash::STRIPPED_GONE` names ([`with_gone`]). The
/// stripped forms of other programs leave such a wave to walk the region like any other (its
/// scalar loads and loops on whatever its registers hold). An early-out over a far jump
/// (`s_cbranch_execnz`, [`early_out_continuation`]) has no mark either way: a wave with no
/// lane left there walks the rest of the program.
pub(crate) fn gone_on() -> bool {
    GONE.get()
}

thread_local! {
    /// See [`gone_on`].
    static GONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// See [`stall_guard_off`].
    static STALL_GUARD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`note_still_wide`].
    static STILL_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`without_skips`] leaves out the cautious half of its stall guard (the skips kept
/// in front of a region that reads lanes and has any loop): for a console wave64 compute
/// program that the guard leaves at 64 lanes on a host of 32-lane waves, which refuses its
/// pipeline, so the program would not run at all ([`without_stall_guard`]). A skip in front
/// of a loop that provably never ends for a wave with no lane is kept either way.
pub(crate) fn stall_guard_off() -> bool {
    STALL_GUARD_OFF.get()
}

/// Runs `f` with [`stall_guard_off`]; says whether the program was still left at 64 lanes
/// ([`note_still_wide`]).
pub(crate) fn without_stall_guard<R>(f: impl FnOnce() -> R) -> (R, bool) {
    struct Restore(bool, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            STALL_GUARD_OFF.set(self.0);
            STILL_WIDE.set(self.1);
        }
    }
    let _restore = Restore(STALL_GUARD_OFF.replace(true), STILL_WIDE.replace(false));
    let r = f();
    (r, STILL_WIDE.get())
}

/// The program translated under [`without_stall_guard`] is left at 64 lanes all the same.
pub(crate) fn note_still_wide() {
    STILL_WIDE.set(true);
}

/// Runs `f` with `slot` set to `on`, restoring the setting before when `f`
/// returns *or unwinds*: a compile worker that catches a panic goes on with
/// the setting it found, never the panicked program's.
pub(crate) fn with_flag<R>(
    slot: &'static std::thread::LocalKey<std::cell::Cell<bool>>,
    on: bool,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(&'static std::thread::LocalKey<std::cell::Cell<bool>>, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _restore = Restore(slot, slot.replace(on));
    f()
}

/// Runs `f` with [`gone_on`] for the program being translated on this thread.
pub(crate) fn with_gone<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_flag(&GONE, on, f)
}
