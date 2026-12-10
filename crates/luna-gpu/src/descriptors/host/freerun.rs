/// The first of `n` free slots in a row in `taken`, searched from `next`
/// round the ring (a run does not wrap past the end).
pub(super) fn free_run(taken: &[bool], next: usize, n: usize) -> Option<usize> {
    let len = taken.len();
    if n == 0 || n > len {
        return None;
    }
    let (mut run, mut last) = (0, usize::MAX);
    for at in search_order(len, next, n) {
        if at != last.wrapping_add(1) {
            run = 0;
        }
        last = at;
        run = if taken[at] { 0 } else { run + 1 };
        if run == n {
            return Some(at + 1 - n);
        }
    }
    None
}

/// The slots [`free_run`] looks at, in order: from `next` to the end, then
/// from the start up to `n - 1` slots past `next`, so a free run that lies
/// across `next` is found too. From `next == 0` the first part is the whole
/// ring and there is nothing before `next` to come back for.
pub(super) fn search_order(len: usize, next: usize, n: usize) -> impl Iterator<Item = usize> {
    let next = next.min(len);
    let back = if next == 0 {
        0
    } else {
        (next + n - 1).min(len)
    };
    (next..len).chain(0..back)
}
