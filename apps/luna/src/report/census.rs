//! Which imports do titles need, and which do we cover?

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::Result;
use luna_hle::{HleResolver, HostPolicy};
use luna_loader::Provenance;
use luna_pe::{ImageInfo, ImportSymbol};

#[derive(Default)]
struct DllStats {
    functions: BTreeSet<ImportSymbol>,
    hle: usize,
    host: usize,
    missing: usize,
    images: BTreeSet<PathBuf>,
}

pub fn run(paths: Vec<PathBuf>, strict: bool, list_missing: bool) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });

    let mut images = 0usize;
    let mut failed = Vec::new();
    let mut dlls: BTreeMap<String, DllStats> = BTreeMap::new();
    let mut missing: BTreeMap<(String, String), BTreeSet<PathBuf>> = BTreeMap::new();

    for root in &paths {
        for entry in walkdir::WalkDir::new(root) {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => {
                    failed.push((
                        e.path()
                            .map(Path::to_path_buf)
                            .unwrap_or_else(|| root.clone()),
                        e.to_string(),
                    ));
                    continue;
                }
            };
            let path = entry.path();
            if !entry.file_type().is_file() {
                continue;
            }
            match looks_like_pe(path) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(e) => {
                    failed.push((path.to_path_buf(), e.to_string()));
                    continue;
                }
            }
            let info = match std::fs::read(path)
                .map_err(anyhow::Error::from)
                .and_then(|d| ImageInfo::parse(&d).map_err(anyhow::Error::from))
            {
                Ok(info) => info,
                Err(e) => {
                    failed.push((path.to_path_buf(), e.to_string()));
                    continue;
                }
            };
            images += 1;
            for module in info.imports.iter().chain(&info.delay_imports) {
                let key = module.dll.to_ascii_lowercase();
                let stats = dlls.entry(key.clone()).or_default();
                stats.images.insert(path.to_path_buf());
                for e in &module.entries {
                    let class = resolver.classify(&module.dll, &e.symbol);
                    if class.is_none() {
                        missing
                            .entry((key.clone(), e.symbol.to_string()))
                            .or_default()
                            .insert(path.to_path_buf());
                    }
                    // Count each dll!function once across all images.
                    if stats.functions.insert(e.symbol.clone()) {
                        match class {
                            Some(Provenance::Hle) => stats.hle += 1,
                            Some(Provenance::Host) => stats.host += 1,
                            Some(Provenance::Title) => unreachable!("census maps no title DLLs"),
                            None => stats.missing += 1,
                        }
                    }
                }
            }
        }
    }

    println!("{images} images scanned, {} unreadable", failed.len());
    for (p, e) in &failed {
        println!("  skipped {}: {e}", p.display());
    }
    println!(
        "\n{:<56} {:>6} {:>6} {:>6} {:>8} {:>7}",
        "dll", "funcs", "hle", "host", "missing", "images"
    );
    let (mut f, mut h, mut o, mut m) = (0, 0, 0, 0);
    for (dll, s) in &dlls {
        println!(
            "{dll:<56} {:>6} {:>6} {:>6} {:>8} {:>7}",
            s.functions.len(),
            s.hle,
            s.host,
            s.missing,
            s.images.len()
        );
        f += s.functions.len();
        h += s.hle;
        o += s.host;
        m += s.missing;
    }
    println!("{:<56} {f:>6} {h:>6} {o:>6} {m:>8}", "TOTAL");

    if list_missing {
        let mut rows: Vec<_> = missing.into_iter().collect();
        rows.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        println!("\nmissing (by number of images using it)");
        for ((dll, sym), users) in rows {
            println!("  {:>4}  {dll}!{sym}", users.len());
        }
    }
    Ok(())
}

/// Cheap pre-filter: an `MZ` header, regardless of extension (console
/// packages do not always use .exe/.dll). A file too short for a header
/// is simply not a PE; any other failure to read it is the caller's to
/// count as unreadable.
fn looks_like_pe(path: &Path) -> std::io::Result<bool> {
    let mut magic = [0u8; 2];
    match std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)) {
        Ok(()) => Ok(&magic == b"MZ"),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::{looks_like_pe, run};
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-census-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        dir
    }

    #[test]
    fn a_one_byte_file_is_not_a_pe_and_not_an_error() {
        let dir = scratch("one-byte");
        let path = dir.join("tiny.bin");
        std::fs::write(&path, *b"M").expect("written");
        assert!(!looks_like_pe(&path).expect("read"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_file_is_an_error_not_a_pe() {
        let dir = scratch("missing");
        let path = dir.join("missing.bin");
        let err = looks_like_pe(&path).expect_err("a missing file cannot be read");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scan_root_that_does_not_exist_is_reported() {
        let dir = scratch("root");
        let missing = dir.join("no-such-root");
        let err = run(vec![missing.clone()], false, false)
            .expect_err("a missing scan root must be reported, not silently skipped");
        assert!(
            err.to_string().contains(&*missing.to_string_lossy()),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_file_is_an_error() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("unreadable");
        let path = dir.join("locked.bin");
        std::fs::write(&path, b"MZ").expect("written");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).expect("chmod");
        let result = looks_like_pe(&path);
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            result.is_err(),
            "an unreadable file must error, got {result:?}"
        );
    }
}
