use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{TextureUse, View, drawstat};

/// `kept`, a staged view's of `view`, against what a use finds now.
pub(crate) fn compare(view: &View, kept: &TextureUse) {
    drawstat::add(drawstat::TEXTURE_CHECK_COMPARED, 1);
    let fresh = super::texture_use(view);
    if fresh
        .as_ref()
        .is_some_and(|f| f.placed == kept.placed && f.side.same(&kept.side))
    {
        return;
    }
    drawstat::add(drawstat::TEXTURE_CHECK_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        let describe = |t: Option<&TextureUse>| match t {
            Some(t) => format!(
                "placed {:?}, cast {}, copy {:?}, twin {}, alias {:x?}",
                t.placed,
                t.side.cast,
                t.side.copy.as_ref().map(std::sync::Arc::as_ptr),
                t.side.twin.is_some(),
                t.side.alias,
            ),
            None => "no texture".into(),
        };
        tracing::warn!(
            ?view,
            "bind path check: a staged view kept another texture than a use finds now: kept {}, found {} \
             (the first 16 are said)",
            describe(Some(kept)),
            describe(fresh.as_ref()),
        );
    }
}
