//! Emits `BCPACK_DIGEST`: a BLAKE3 over the decoder source (LF-normalised)
//! and its tables, so the decoded-texture store's identity changes exactly
//! when decoder behavior can — including comment-only source edits, as the
//! previous source-text embedding did — without embedding the source text
//! itself in the binary.

use std::path::PathBuf;

fn main() {
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let mut hash = blake3::Hasher::new();
    for name in ["bcpack.rs", "bcpack-tables.bin"] {
        let path = manifest.join("src").join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes =
            std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        // LF-normalise the source so checkout line endings cannot bust the store.
        let bytes = if name.ends_with(".rs") {
            String::from_utf8_lossy(&bytes)
                .replace("\r\n", "\n")
                .into_bytes()
        } else {
            bytes
        };
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    let hex: Vec<String> = hash
        .finalize()
        .as_bytes()
        .iter()
        .map(|b| format!("{b:#04x}"))
        .collect();
    let generated = format!(
        "/// BLAKE3 of the BCPack decoder source and tables (see `build.rs`).\n\
         pub const BCPACK_DIGEST: [u8; 32] = [{}];\n",
        hex.join(", ")
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out.join("bcpack_digest.rs"), generated).expect("write bcpack_digest.rs");
}
