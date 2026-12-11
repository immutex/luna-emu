//! Title-agnostic contracts inverting title-specific hooks, settings schemas,
//! and detour descriptors out of generic `luna-hle` and `luna-gpu` crates.
//!
//! `luna-game` supplies concrete build-specific definitions implementing
//! [`TitleAdapter`], while `apps/luna` wires the active adapter into
//! `luna-hle` at startup.

/// One native x86-64 function entry point described for safe detouring.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what the detour's
    /// jump displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative operands.
    pub rip_relative: &'static [usize],
}

/// Hook specification for a title's frame-settings manager.
#[derive(Debug, Clone, Copy)]
pub struct SettingsManagerSpec {
    pub apply: Function,
    pub update: Function,
    pub needs_update: Function,
    pub current_at: usize,
    pub pending_flag_at: usize,
    pub restart_flag_at: usize,
    pub set_slot: usize,
}

/// Hook specification for a title's spatial audio endpoint initializer.
#[derive(Debug, Clone, Copy)]
pub struct SpatialAudioSpec {
    pub init: Function,
    pub force_stereo_rva: usize,
}

/// How a field is stored inside a title's settings block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One byte, 0 or 1.
    Bool,
    U32,
    I32,
    F32,
}

/// What an option sets (either a raw offset in the title's settings block or
/// one of the layer's own runtime controls).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Field {
        at: usize,
        kind: Kind,
    },
    UpscalerScale,
    Reflex,
    Upscaler,
    Sharpening,
    /// Whether the owned add-on durables' licences are valid (Ultimate).
    UltimateUnlock,
    Exposure,
    /// HDR10 output (`luna_gpu::hdr`): 0 off, 1 on.
    HdrOutput,
    /// The SDR picture's white on an HDR10 output, in nits
    /// (`luna_gpu::hdr`): 80 to 500.
    HdrPaperWhite,
    /// The peak luminance the title is told the display has, in nits
    /// (`luna_gpu::hdr`): 200 to 10000.
    HdrPeakNits,
    HudPlacement,
    HudScale,
    FrameGeneration,
    FrameGenerator,
    TextureDetail,
    NvapiCvv,
    FirstPerson,
    /// The title's vignette (`luna_hle::screenfx`): 0 left out, 1 as the
    /// title draws it.
    Vignette,
    /// The title's film grain (`luna_hle::screenfx`): 0 left out, 1 as the
    /// title draws it.
    FilmGrain,
    /// The title's lens flares (`luna_hle::screenfx`): 0 left out, 1 as
    /// the title draws them.
    LensFlares,
    /// The gameplay camera's horizontal field of view at 16:9 in one view,
    /// degrees (`luna_hle::fov`).
    Fov(FovView),
    /// The title's stuck weather put right (`luna_hle::weather`): 0 off,
    /// 1 on.
    WeatherFix,
    Language,
    OutputSize {
        width_at: usize,
        height_at: usize,
    },
    DrawScale,
    CrowdDensity,
    TrafficDensity,
}

impl Target {
    /// The text of what the layer does with one of its own options left at
    /// default; `None` for a field of the title's, whose default is the
    /// title's value.
    pub const fn layer_default(self) -> Option<&'static str> {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => None,
            Target::Upscaler => Some("DLSS where the card has it, else FSR"),
            Target::UpscalerScale => Some("performance"),
            Target::Sharpening => Some("off"),
            Target::UltimateUnlock => Some("on"),
            Target::Exposure => Some("0.0 EV"),
            Target::HdrOutput => Some("off"),
            Target::HdrPaperWhite => Some("150 nits"),
            Target::HdrPeakNits => Some("the display's own"),
            Target::HudPlacement => Some("centered"),
            Target::HudScale => Some("100%"),
            Target::Reflex => Some("on"),
            Target::FrameGeneration => Some("off"),
            Target::FrameGenerator => Some("DLSS where the card has it, else FSR"),
            Target::TextureDetail => Some("full"),
            Target::NvapiCvv => Some("off"),
            Target::Language => Some("auto"),
            Target::FirstPerson => Some("off"),
            Target::Vignette | Target::FilmGrain | Target::LensFlares => Some("on"),
            Target::Fov(_) => Some("the title's own"),
            Target::WeatherFix => Some("off"),
            Target::DrawScale | Target::CrowdDensity | Target::TrafficDensity => Some("100%"),
        }
    }

    /// Whether it sets fields of the title's settings block (else it is one of
    /// the layer's own options).
    pub const fn in_block(self) -> bool {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } | Target::DrawScale => true,
            Target::UpscalerScale
            | Target::Reflex
            | Target::Upscaler
            | Target::Sharpening
            | Target::UltimateUnlock
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::HdrOutput
            | Target::HdrPaperWhite
            | Target::HdrPeakNits
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::NvapiCvv
            | Target::FirstPerson
            | Target::Vignette
            | Target::FilmGrain
            | Target::LensFlares
            | Target::Fov(_)
            | Target::WeatherFix
            | Target::Language
            | Target::CrowdDensity
            | Target::TrafficDensity => false,
        }
    }
}

/// The gameplay views that each have a field of view of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FovView {
    ThirdOnFoot,
    ThirdVehicle,
    FirstOnFoot,
    FirstVehicle,
}

/// A size packed as one number (`width * 65536 + height`) for [`Target::OutputSize`].
pub const fn size(width: u32, height: u32) -> f64 {
    (width as u64 * 65536 + height as u64) as f64
}

/// Unpacks `(width, height)` from a value created by [`size`].
pub fn size_of(v: f64) -> (u32, u32) {
    let n = v as u64;
    ((n >> 16) as u32, (n & 0xFFFF) as u32)
}

/// When a changed setting reaches the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    Now,
    Reset,
    Start(&'static str),
}

/// Page of the settings menu and section of `settings.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Picture,
    Untested,
}

/// One offered choice for a [`Setting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub text: &'static str,
    pub value: f64,
}

/// One option of the settings file and F10 menu.
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    pub key: &'static str,
    pub page: Page,
    pub label: &'static str,
    pub about: &'static str,
    pub target: Target,
    pub choices: &'static [Choice],
    pub when: When,
    pub env: Option<&'static str>,
}

/// The title's quality levels offered in the file and menu. Its enum table
/// (`0x146D70D18`) also has `Custom` (4) and `Special` (5), kept in
/// `QUALITY_EXTRA` so they are named when read from the title without being
/// offered as selectable choices. Mirrored by the catalog's own `QUALITY`
/// (`luna_game::settings`); the two must agree, and the catalog's tests
/// check the naming through this one.
const QUALITY_CHOICES: &[Choice] = &[
    Choice {
        text: "low",
        value: 0.0,
    },
    Choice {
        text: "medium",
        value: 1.0,
    },
    Choice {
        text: "high",
        value: 2.0,
    },
    Choice {
        text: "ultra",
        value: 3.0,
    },
];
const QUALITY_EXTRA: &[Choice] = &[
    Choice {
        text: "custom",
        value: 4.0,
    },
    Choice {
        text: "special",
        value: 5.0,
    },
];

impl Setting {
    /// Text of a value this setting's field can carry in the title's own
    /// settings block even though it is not offered in [`Self::choices`].
    pub fn title_only_choice(&self, value: f64) -> Option<&'static str> {
        if self.choices == QUALITY_CHOICES {
            QUALITY_EXTRA
                .iter()
                .find(|c| (c.value - value).abs() < 1e-4)
                .map(|c| c.text)
        } else {
            None
        }
    }
}

/// Complete title-supplied settings schema injected into `luna-hle::settings`.
#[derive(Clone, Copy)]
pub struct SettingsCatalog {
    pub block_size: usize,
    pub settings: &'static [Setting],
    pub renamed_key: fn(&str) -> Option<&'static str>,
}

impl SettingsCatalog {
    pub const EMPTY: Self = Self {
        block_size: 0,
        settings: &[],
        renamed_key: |_| None,
    };
}

/// Title profile contract supplying build-specific settings catalogs without
/// inverting crate dependencies from `luna-hle` into `luna-game`.
pub trait TitleAdapter: Send + Sync {
    fn name(&self) -> &'static str;
    fn settings_catalog(&self) -> &'static SettingsCatalog;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_pack_and_unpack_roundtrip() {
        for (w, h) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(size_of(size(w, h)), (w, h));
        }
    }
}
