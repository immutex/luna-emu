//! `luna_shader::TRANSLATOR_DIGEST` is the BLAKE3 over the translator's
//! non-test sources (path-based exclusion, LF-normalised), recomputed here
//! from disk: the test is the oracle that `build.rs` hashes exactly the
//! files it claims, so a new module can never be silently left out (stale
//! translations reused) nor a test file silently included (every test edit
//! busting every cache).
//!
//! Here, not in `src/`: `lib.rs` is among the sources, and a test added to
//! it would change the key of every kept translation.

use std::path::{Path, PathBuf};

/// Mirrors `build.rs`: per-program data tables and test files are excluded.
fn included(rel: &str) -> bool {
    if rel.starts_with("emit/by_hash/") || rel == "emit/sites/table.rs" {
        return false;
    }
    let name = rel.rsplit('/').next().unwrap_or(rel);
    !name.contains("test") && !rel.starts_with("tests/")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn translator_digest_matches_the_sources_on_disk() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    let mut rel_paths: Vec<(String, PathBuf)> = files
        .iter()
        .filter_map(|path| {
            let rel = path
                .strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            included(&rel).then_some((rel, path.clone()))
        })
        .collect();
    rel_paths.sort();
    assert!(!rel_paths.is_empty());
    let mut hash = blake3::Hasher::new();
    for (rel, path) in &rel_paths {
        let text = std::fs::read_to_string(path).unwrap();
        let normalized = text.replace("\r\n", "\n");
        hash.update(rel.as_bytes());
        hash.update(&[0]);
        hash.update(&(normalized.len() as u64).to_le_bytes());
        hash.update(normalized.as_bytes());
    }
    assert_eq!(
        hash.finalize().as_bytes(),
        &luna_shader::TRANSLATOR_DIGEST,
        "TRANSLATOR_DIGEST is stale: build.rs and this test disagree on the source set"
    );
}
