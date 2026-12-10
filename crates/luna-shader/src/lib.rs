//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
#[path = "container/dxbc.rs"]
pub mod dxbc;
#[path = "container/dxil.rs"]
pub mod dxil;
pub mod emit;
pub mod gfx10;
#[path = "container/io.rs"]
pub mod io;
pub mod ir;
#[path = "container/native.rs"]
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;
pub mod target;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};
pub use target::CompileTarget;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

include!(concat!(env!("OUT_DIR"), "/sources.rs"));

/// Reads `LUNA_<suffix>` first, falling back transparently to `LARP_<suffix>`.
/// Accepts plain suffixes (`"HOST_FLOAT"`) as well as prefixed names.
pub(crate) fn env_var_os(name: &str) -> Option<std::ffi::OsString> {
    let suffix = name
        .strip_prefix("LUNA_")
        .or_else(|| name.strip_prefix("LARP_"))
        .unwrap_or(name);
    std::env::var_os(format!("LUNA_{suffix}"))
        .or_else(|| std::env::var_os(format!("LARP_{suffix}")))
}

/// String version of [`env_var_os`].
pub(crate) fn env_var(name: &str) -> Result<String, std::env::VarError> {
    match env_var_os(name) {
        Some(v) => v.into_string().map_err(std::env::VarError::NotUnicode),
        None => Err(std::env::VarError::NotPresent),
    }
}

/// The switches the translation of a shader reads (`LUNA_...` / `LARP_...`): part of
/// what a kept translation was made with.
pub const SWITCHES: &[&str] = &[
    "LUNA_F16_RTZ_NATIVE",
    "LUNA_LDS_MEET_ALL",
    "LUNA_HOST_FLOAT",
    "LUNA_LOOP_REPORT",
    "LUNA_MESH_EDGE_FLAGS",
    "LUNA_PS_KEEP_WATERFALL",
    "LUNA_SHADER_LOOP_LIMIT",
    "LUNA_SHADER_OPT",
];
