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

/// Whether `rel` (slash-separated, relative to `src/`) is a module its parent
/// declares only for tests: `#[cfg(test)]` on the line before `mod <stem>;`.
/// Mirrors `build.rs` (upstream #3099).
fn test_only(src: &Path, rel: &str) -> bool {
    let path = Path::new(rel);
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    let parents = if dir.as_os_str().is_empty() {
        vec![src.join("lib.rs")]
    } else {
        vec![
            src.join(dir).join("mod.rs"),
            src.join(dir.with_extension("rs")),
        ]
    };
    let decl = format!("#[cfg(test)]\nmod {stem};");
    parents
        .iter()
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .any(|t| {
            t.replace("\r\n", "\n")
                .lines()
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("\n")
                .contains(&decl)
        })
}

/// Mirrors `build.rs`: per-program data tables, scoped subsystems, aux
/// sources and test files are excluded. The scoped/aux lists are the
/// generated `luna_shader::SCOPED_PATHS` / `AUX_PATHS` themselves.
fn included(src: &Path, rel: &str) -> bool {
    if rel.starts_with("emit/by_hash/")
        || rel == "emit/sites/table.rs"
        || luna_shader::SCOPED_PATHS.contains(&rel)
        || luna_shader::AUX_PATHS.contains(&rel)
    {
        return false;
    }
    let name = rel.rsplit('/').next().unwrap_or(rel);
    !name.contains("test") && !rel.starts_with("tests/") && !test_only(src, rel)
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
            included(&src, &rel).then_some((rel, path.clone()))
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

/// The scoped buckets (`luna_shader::scoped_sources` /
/// `luna_shader::aux_sources`) are disjoint, and none of their files is in
/// the digest's file set (`included` mirrors `build.rs`).
#[test]
fn scoped_and_aux_sources_are_out_of_the_digest() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let scoped = luna_shader::scoped_sources();
    let aux = luna_shader::aux_sources();
    assert_eq!(scoped.len(), 3);
    assert_eq!(aux.len(), 4);
    for s in scoped {
        assert!(!aux.contains(s), "scoped source overlapped aux sources");
    }
    for name in luna_shader::SCOPED_PATHS
        .iter()
        .chain(luna_shader::AUX_PATHS.iter())
    {
        assert!(!included(&src, name), "{name} in the translator digest");
    }
    // build.rs's lists name exactly the files `lib.rs` includes, in order:
    // the three lists cannot drift apart silently.
    let on_disk = |rel: &str| {
        std::fs::read_to_string(src.join(rel))
            .unwrap()
            .replace("\r\n", "\n")
    };
    assert_eq!(luna_shader::SCOPED_PATHS.len(), scoped.len());
    for (path, contents) in luna_shader::SCOPED_PATHS.iter().zip(scoped) {
        assert_eq!(on_disk(path), contents.replace("\r\n", "\n"), "{path}");
    }
    assert_eq!(luna_shader::AUX_PATHS.len(), aux.len());
    for (path, contents) in luna_shader::AUX_PATHS.iter().zip(aux) {
        assert_eq!(on_disk(path), contents.replace("\r\n", "\n"), "{path}");
    }
}

/// Core files reference the scoped subsystems only at the known sites
/// (upstream #3683, adapted to the split `lower/` files).
#[test]
fn core_reaches_scoped_only_at_known_sites() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();

    let mut actual_refs: Vec<(String, String)> = Vec::new();
    for path in &files {
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if luna_shader::SCOPED_PATHS.contains(&name.as_str())
            || luna_shader::AUX_PATHS.contains(&name.as_str())
            || name.starts_with("emit/by_hash/")
            || name == "emit/sites/table.rs"
        {
            continue;
        }
        let text = std::fs::read_to_string(path).unwrap();
        for raw_line in text.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            // `.synthetic(inst, ..)` is `rayquery::OpenQuery::synthetic`'s
            // one core call; `planned.synthetic(..)` is the sites planner's
            // own API, not the scoped subsystem. Declaration and import lines
            // are also pinned so a core file cannot alias a scoped module
            // (`use super::alike as a;`) and bypass the `name::` scan.
            let is_decl_or_import = trimmed.starts_with("use ")
                || trimmed.starts_with("mod ")
                || trimmed.starts_with("#[path")
                || (trimmed.starts_with("pub")
                    && (trimmed.contains(" use ") || trimmed.contains(" mod ")));
            let mentions_scoped = |s: &str| {
                ["own_bits", "alike", "rayquery"].iter().any(|ident| {
                    s.match_indices(ident).any(|(idx, _)| {
                        let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
                        let prev = s[..idx].chars().next_back();
                        let next = s[idx + ident.len()..].chars().next();
                        !prev.is_some_and(is_ident) && !next.is_some_and(is_ident)
                    })
                })
            };
            if trimmed.contains("own_bits::")
                || trimmed.contains("alike::")
                || trimmed.contains("rayquery::")
                || trimmed.contains(".synthetic(inst,")
                || (is_decl_or_import && mentions_scoped(trimmed))
            {
                actual_refs.push((name.clone(), trimmed.to_owned()));
            }
        }
    }

    let expected_refs: Vec<(String, String)> = vec![
        (
            "emit/lower/analysis.rs",
            "return super::super::alike::find(p, st, &res.waterfall.reads)?",
        ),
        ("emit/lower/inst.rs", ".synthetic(inst, b, i, s)"),
        (
            "emit/lower/setup.rs",
            "let mut alike: Option<super::super::alike::Alike> = None;",
        ),
        (
            "emit/lower/setup.rs",
            "alike = super::super::alike::find(p, x.st, &x.res.waterfall.reads);",
        ),
        (
            "emit/lower/setup.rs",
            "let own_bits: super::super::own_bits::OwnBits = match &exchange {",
        ),
        (
            "emit/lower/setup.rs",
            "Some((_, false, _)) if !LOCAL_WAVES.get() => super::super::own_bits::find(p, x.st),",
        ),
        ("emit/lower.rs", "#[path = \"rayquery.rs\"]"),
        ("emit/lower.rs", "pub(super) mod rayquery;"),
        ("emit/lower.rs", "alike: Option<super::alike::Alike>,"),
        ("emit/lower.rs", "own_bits: super::own_bits::OwnBits,"),
        (
            "emit/lower.rs",
            "ray_queries: HashMap<u32, rayquery::OpenQuery>,",
        ),
        ("emit/mod.rs", "mod alike;"),
        ("emit/mod.rs", "mod own_bits;"),
    ]
    .into_iter()
    .map(|(f, s)| (f.to_owned(), s.to_owned()))
    .collect();
    assert_eq!(
        actual_refs, expected_refs,
        "core references to scoped subsystems changed; audit cache keys!"
    );

    let extract_exports = |rel: &str| -> Vec<String> {
        let text = std::fs::read_to_string(src.join(rel)).unwrap();
        let mut items = Vec::new();
        let mut prev_cfg_test = false;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed == "#[cfg(test)]" {
                prev_cfg_test = true;
                continue;
            }
            if trimmed.starts_with("mod tests") {
                break;
            }
            let exported = trimmed
                .strip_prefix("pub(super) ")
                .or_else(|| trimmed.strip_prefix("pub(crate) "))
                .or_else(|| trimmed.strip_prefix("pub "));
            if let Some(rest) = exported {
                let is_item = rest.starts_with("fn ")
                    || rest.starts_with("struct ")
                    || rest.starts_with("enum ")
                    || rest.starts_with("static ")
                    || rest.starts_with("const ")
                    || rest.starts_with("type ");
                if is_item {
                    if prev_cfg_test {
                        prev_cfg_test = false;
                        continue;
                    }
                    let sig = rest.split(['{', '(']).next().unwrap().trim().to_owned();
                    items.push(sig);
                } else {
                    prev_cfg_test = false;
                }
            } else if !trimmed.starts_with("//") && !trimmed.is_empty() {
                prev_cfg_test = false;
            }
        }
        items
    };

    assert_eq!(
        extract_exports("emit/alike.rs"),
        vec!["struct Alike", "fn holds", "fn branches_around", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/own_bits.rs"),
        vec!["struct OwnBits", "fn find"]
    );
    assert_eq!(
        extract_exports("emit/rayquery.rs"),
        vec!["struct OpenQuery", "fn synthetic"]
    );
}

/// Only a module its parent declares with `#[cfg(test)]` is exempt: the
/// buffer tests are; a module the translator compiles is not, even one that
/// holds `#[cfg(test)]` blocks of its own (`emit/lower.rs`).
#[test]
fn only_modules_declared_for_tests_are_left_out() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(test_only(&src, "emit/buffer_tests.rs"));
    for name in [
        "emit/lower.rs",
        "emit/mod.rs",
        "lib.rs",
        "emit/bitcode/opt.rs",
    ] {
        assert!(!test_only(&src, name), "{name}");
    }
    assert!(
        !included(&src, "emit/buffer_tests.rs"),
        "buffer tests in the translator's key"
    );
    // The relocated test modules: each declared `#[cfg(test)]` by its parent
    // at that parent's end (`emit/shader.rs`, `emit/bitcode.rs`, `pairs.rs`).
    for name in [
        "emit/shader/bound_tests.rs",
        "emit/bitcode/tests.rs",
        "emit/bitcode/mesh_test_helpers.rs",
        "emit/bitcode/pairs/tests.rs",
    ] {
        assert!(test_only(&src, name), "{name}");
        assert!(!included(&src, name), "{name} in the translator's key");
    }
}
