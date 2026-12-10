use super::effects::*;

/// Where the title's `pad` class apply lives in the 1.0.2.1 image, and the
/// vtable slot that holds it (also the base vtable's slot 22).
#[cfg(windows)]
pub(super) const APPLY_RVA: usize = 0xc16250;
#[cfg(windows)]
pub(super) const APPLY_SLOT_RVA: usize = 0x65f1cf0;
/// Upper bound on the mapped image, for validating pointers the title passes.
#[cfg(windows)]
pub(super) const IMAGE_MAX: usize = 0xb06c200;

/// The light bar colour the title's own effects asked for last (target 4 of
/// its effect objects: type 1 sets the colour from the bytes at +0x10, type 2
/// puts the default back), as the PS5 build shows it (police lights and the
/// like). From lobomfz/VIctory-xmem#273 (`pad_effects.rs`). `None`: the pad's
/// own colour, or `LARP_DS_LIGHTBAR`'s.
pub(super) static TITLE_LIGHTBAR: std::sync::Mutex<Option<[u8; 3]>> = std::sync::Mutex::new(None);

/// Optional live override set from the F10 settings menu:
/// - `None`: no menu override yet (follow `LARP_DS_LIGHTBAR` env, else title)
/// - `Some(None)`: menu explicitly picked `dynamic` (follow title)
/// - `Some(Some(rgb))`: menu picked a fixed color (or `off`)
pub(super) static LIVE_LIGHTBAR: std::sync::Mutex<Option<Option<[u8; 3]>>> =
    std::sync::Mutex::new(None);

/// Updates the DualSense light bar live from the F10 settings menu (`None` or
/// `"dynamic"` returns control to the title's live PS5 light bar effects).
pub(crate) fn set_live_lightbar(spec: Option<&str>) {
    let parsed = spec.and_then(|s| {
        let s = s.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("dynamic") {
            None
        } else {
            parse_lightbar_color(s)
        }
    });
    if parsed.is_none() {
        let mut title = TITLE_LIGHTBAR
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if title.is_none() {
            *title = Some(LIGHTBAR_DEFAULT);
        }
    }
    *LIVE_LIGHTBAR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(parsed);
}

/// The light bar to show: live F10 override when chosen, else `LARP_DS_LIGHTBAR`,
/// else the title's live PS5 light bar colour.
pub(crate) fn lightbar() -> Option<[u8; 3]> {
    let live = *LIVE_LIGHTBAR
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match live {
        Some(Some(rgb)) => Some(rgb),
        Some(None) => *TITLE_LIGHTBAR
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        None => configured_lightbar().or_else(|| {
            *TITLE_LIGHTBAR
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }),
    }
}

/// The colour the PS5 build puts back with a type 2 effect on the light bar.
pub(super) const LIGHTBAR_DEFAULT: [u8; 3] = [0, 0, 0x40];
