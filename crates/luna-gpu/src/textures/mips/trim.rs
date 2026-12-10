/// The free space the trim drops kept textures to (`Store::trim`), with
/// `free` the heaps' free space (the bytes dropped and maybe not gone yet
/// counted), `kept` the kept textures' bytes, `asked` the trim's ask and
/// `floor` its floor ([`trim_floor`]); and whether the ask is in reach:
/// `free + kept >= asked`.
///
/// In reach, the goal is the ask, as before. Out of reach, dropping the
/// whole store does not get the heaps to the ask either: a dropped texture
/// only frees its piece, and what holds the heaps' space is textures in
/// use. The v1 trim emptied the store there at every look all the same
/// (the forced bench at `--card-budget 8704`: about 420 MB free against an
/// ask of 544, the store at 0 MB, the trim short on 83% of looks and 95% of
/// the textures not found made again after their drop). With `v2`
/// (`LARP_TRIM_V2=1`, off by default) the goal there is the floor: the store
/// is kept while the heaps hold the floor's free space, and dropped only
/// as far as the floor needs. The store grows back into reach as the title
/// lets textures go, and the ask holds again from then.
///
/// So at the same look v2 never drops more than v1, drops the same where
/// v1 reaches its ask, and less only where v1 emptied the store and still
/// fell short of it.
pub(super) fn trim_goal(free: u64, kept: u64, asked: u64, floor: u64, v2: bool) -> (u64, bool) {
    let in_reach = free.saturating_add(kept) >= asked;
    if in_reach || !v2 {
        (asked, in_reach)
    } else {
        (floor.min(asked), false)
    }
}

/// The trim's floor for an ask of `asked` with the budget's `reserve` and
/// the kept textures' `limit` ([`trim_goal`]): the reserve (or the ask, if
/// less) less the limit, so that the store never holds more of the room the
/// reserve is for than it may hold at all; at least one heap ([`BLOCK`]:
/// with a limit past the reserve, `LARP_KEPT_MIPS_MB`), at most the ask.
/// `--card-budget 8704`: 544 - 255 = 289 MB; 9216: 576 - 256 = 320 MB.
///
/// [`BLOCK`]: crate::texheap::BLOCK
pub(super) fn trim_floor(asked: u64, reserve: u64, limit: u64) -> u64 {
    asked
        .min(reserve)
        .saturating_sub(limit)
        .max(crate::texheap::BLOCK)
        .min(asked)
}

/// The trim's floor at `f` (the budget's line, `crate::cardmem`).
pub(crate) fn trim_floor_now(f: &crate::cardmem::Figures) -> u64 {
    let asked = f.trim_asked(crate::cardmem::trim_capped());
    trim_floor(asked, f.reserve(), kept_limit(Some(f.target()), kept_cap()))
}

/// An explicit launch limit takes precedence over the target-based ceiling,
/// with a budget for the card's memory (`target`) or without one (then
/// nothing is kept unless the limit asks for it).
pub(super) fn kept_limit(target: Option<u64>, cap: Option<u64>) -> u64 {
    match (cap, target) {
        (Some(cap), _) => cap,
        // Small cards keep less: target/32 clamped to 128..256 MiB under
        // 11 GiB (MiniXS), target/24 clamped to 128..512 MiB above it.
        (None, Some(target)) if target < (11 << 30) => (target / 32).clamp(128 << 20, 256 << 20),
        (None, Some(target)) => (target / 24).clamp(128 << 20, 512 << 20),
        (None, None) => 0,
    }
}

/// `LARP_KEPT_MIPS_MB=<n>`: an optional override of [`kept_limit`], in MiB.
pub(super) fn kept_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_kept_cap(
            luna_core::config::env_var_result("KEPT_MIPS_MB")
                .ok()
                .as_deref(),
        );
        if let Some(bytes) = cap {
            tracing::info!(
                mb = bytes >> 20,
                "kept mip levels: no more than this kept (LARP_KEPT_MIPS_MB)"
            );
        }
        cap
    })
}

pub(super) fn parse_kept_cap(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}
