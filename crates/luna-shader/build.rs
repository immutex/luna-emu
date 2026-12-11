//! Build script for `luna-shader`: computes `TRANSLATOR_DIGEST`, a BLAKE3 over
//! the translator's non-test sources, emitted to `$OUT_DIR/sources.rs` as
//! `luna_shader::TRANSLATOR_DIGEST`.
//!
//! The digest is part of every kept translation's cache key, so it must change
//! exactly when the translator's behavior can change — and never for test-only
//! edits. Excluded by path (not by file content): the per-program data tables
//! (`emit/by_hash/*.rs`, `emit/sites/table.rs`), whose own digest already
//! enters each program's key (`emit::rules_for`); the scoped subsystems
//! (`emit/alike.rs`, `emit/own_bits.rs`, `emit/rayquery.rs`), keyed per
//! program there too; the aux sources (`emit/host.rs`, `emit/rect.rs`,
//! `emit/validator.rs`, `emit/buffer_tests.rs`); any file whose name
//! contains `test`; and any module its parent declares only for tests.
//! File contents are LF-normalised before hashing, so the
//! digest is stable across checkout line-ending settings.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            println!("cargo:rerun-if-changed={}", path.display());
            out.push(path);
        }
    }
}

/// Whether `rel` (slash-separated, relative to `src/`) is a module its parent
/// declares only for tests: `#[cfg(test)]` on the line before `mod <stem>;`.
/// Such a file is never compiled into the translator, so editing it must not
/// change every kept translation's key (upstream #3099). Nothing else is
/// exempt: a file the translator compiles, `#[cfg(test)]` blocks inside it
/// included, stays hashed. Mirrored by `tests/sources.rs`.
fn test_only(src_dir: &Path, rel: &str) -> bool {
    let path = Path::new(rel);
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    // The parent module: `dir/mod.rs`, or `dir.rs` beside the folder, or
    // `lib.rs` for a file at the top.
    let parents = if dir.as_os_str().is_empty() {
        vec![src_dir.join("lib.rs")]
    } else {
        vec![
            src_dir.join(dir).join("mod.rs"),
            src_dir.join(dir.with_extension("rs")),
        ]
    };
    let decl = format!("#[cfg(test)]\nmod {stem};");
    parents
        .iter()
        .filter_map(|p| fs::read_to_string(p).ok())
        .any(|t| {
            t.replace("\r\n", "\n")
                .lines()
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("\n")
                .contains(&decl)
        })
}

/// Per-program scoped subsystems (`crate::scoped_sources`, keyed in
/// `emit::rules_for`), slash-separated relative to `src/`, in the order
/// `scoped_sources` includes them. Emitted as `luna_shader::SCOPED_PATHS`
/// below: the one list `included` and the tests share.
const SCOPED: &[&str] = &["emit/alike.rs", "emit/own_bits.rs", "emit/rayquery.rs"];
/// Aux sources (`crate::aux_sources`), in the order `aux_sources` includes
/// them. Emitted as `luna_shader::AUX_PATHS`.
const AUX: &[&str] = &[
    "emit/buffer_tests.rs",
    "emit/host.rs",
    "emit/rect.rs",
    "emit/validator.rs",
];

/// Whether `rel` (slash-separated, relative to `src/`) is hashed into the
/// translator digest. Mirrored by `tests/sources.rs`.
fn included(src_dir: &Path, rel: &str) -> bool {
    // The scoped subsystems and aux sources stay out of the global digest,
    // as the data tables do.
    if rel.starts_with("emit/by_hash/")
        || rel == "emit/sites/table.rs"
        || SCOPED.contains(&rel)
        || AUX.contains(&rel)
    {
        return false;
    }
    let name = rel.rsplit('/').next().unwrap_or(rel);
    !name.contains("test") && !test_only(src_dir, rel)
}

fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");
    let mut files = Vec::new();
    collect_rs(&src_dir, &mut files);

    let mut rel_paths: Vec<(String, PathBuf)> = Vec::new();
    for path in files {
        let rel = path
            .strip_prefix(&src_dir)
            .expect("under src/")
            .to_string_lossy()
            .replace('\\', "/");
        if included(&src_dir, &rel) {
            rel_paths.push((rel, path));
        }
    }
    rel_paths.sort();

    let mut hash = blake3::Hasher::new();
    for (rel, path) in &rel_paths {
        let text = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let normalized = text.replace("\r\n", "\n");
        hash.update(rel.as_bytes());
        hash.update(&[0]);
        hash.update(&(normalized.len() as u64).to_le_bytes());
        hash.update(normalized.as_bytes());
    }
    let digest = hash.finalize();
    let hex: Vec<String> = digest
        .as_bytes()
        .iter()
        .map(|b| format!("{b:#04x}"))
        .collect();
    let quoted = |paths: &[&str]| {
        paths
            .iter()
            .map(|p| format!("{p:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let generated = format!(
        "/// BLAKE3 of the translator sources (see `build.rs`): part of every\n\
         /// kept translation's cache key. Test files and the per-program data\n\
         /// tables are excluded by path; contents are LF-normalised.\n\
         pub const TRANSLATOR_DIGEST: [u8; 32] = [{}];\n\
         /// The scoped subsystems excluded from the digest (`SCOPED` in\n\
         /// `build.rs`), in the order [`crate::scoped_sources`] includes them.\n\
         pub const SCOPED_PATHS: &[&str] = &[{}];\n\
         /// The aux sources excluded from the digest (`AUX` in `build.rs`),\n\
         /// in the order [`crate::aux_sources`] includes them.\n\
         pub const AUX_PATHS: &[&str] = &[{}];\n",
        hex.join(", "),
        quoted(SCOPED),
        quoted(AUX)
    );

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let out_file = out_dir.join("sources.rs");
    let unchanged = fs::read_to_string(&out_file).is_ok_and(|prev| prev == generated);
    if !unchanged {
        fs::write(&out_file, generated)
            .unwrap_or_else(|e| panic!("cannot write {}: {e}", out_file.display()));
    }
}
