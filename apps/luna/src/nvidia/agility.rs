//! Microsoft's Agility SDK runtime for the host device.
//!
//! The D3D12 loader reads two data exports of the program,
//! `D3D12SDKVersion` and `D3D12SDKPath`, and loads that version's
//! `D3D12Core.dll` (and `d3d12SDKLayers.dll`, the debug layer of the same
//! version) from the path, relative to the program, in place of the
//! system's. `build.rs` exports them. The layer needs it for buffer views
//! by byte offset (`luna_gpu` `byteviews`): the system's runtime of
//! Windows 11 24H2 has no `ID3D12Device15`.
//!
//! With the exports and no such folder the loader makes no device, so the
//! two files (the package `Microsoft.Direct3D.D3D12` on nuget.org, its
//! `build/native/bin/x64`; both redistributable) go into `D3D12\` beside
//! `larp.exe`. vkd3d-proton reads neither export.

use std::sync::atomic::{AtomicU32, Ordering};

/// The version of the runtime in `D3D12\` (`D3D12_SDK_VERSION` of package
/// 1.620.2), or what [`choose`] puts in its place before Direct3D 12 is
/// loaded. (An atomic: the same bytes as a `u32`, in memory that can be
/// written.)
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(620);

/// Windows reads [`D3D12SDKVersion`] when `d3d12.dll` is loaded; `build.rs`
/// has that load wait for its first use, so this, first thing in `main`,
/// sets the version Windows reads:
///
/// - `LARP_AGILITY=0`: Windows' own runtime (System32's `D3D12Core.dll`,
///   by the version it exports), so a device removal that goes with the
///   Agility SDK's runtime can be told from one that does not. Buffer views
///   are then made by element (that runtime has no `ID3D12Device15`).
/// - no `D3D12\D3D12Core.dll` beside the program: Windows' own, in place
///   of a loader that makes no device.
/// - a `D3D12Core.dll` there of another version than 620: that version
///   (asking for 620 of a 1.618 or 1.614 file makes Windows refuse
///   Direct3D 12 altogether, 0x887E0003).
pub fn choose() {
    let off = luna_core::config::env_var_result("AGILITY")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "system"));
    let core = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("D3D12").join("D3D12Core.dll")));
    let bytes = core.as_ref().and_then(|c| std::fs::read(c).ok());
    let (version, why) = match (off, bytes.as_deref().map(agility_version)) {
        (true, _) => (os_runtime(), "LARP_AGILITY=0"),
        (false, None) => (os_runtime(), "no D3D12\\D3D12Core.dll beside larp.exe"),
        (false, Some(None)) => (
            os_runtime(),
            "D3D12\\D3D12Core.dll is no Agility SDK runtime",
        ),
        (false, Some(Some(620))) => return,
        (false, Some(Some(v))) => (v, "the version of D3D12\\D3D12Core.dll"),
    };
    D3D12SDKVersion.store(version, Ordering::Relaxed);
    eprintln!("D3D12 runtime: asking Windows for SDK version {version} ({why})");
}

/// The Agility SDK version of a `D3D12Core.dll` (its file version is
/// `1.<sdk>.<patch>.0`, e.g. 1.620.2.0): from its `VS_FIXEDFILEINFO`.
fn agility_version(dll: &[u8]) -> Option<u32> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let most = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let (major, minor) = (most >> 16, most & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

/// The version Windows' own runtime exports (System32's `D3D12Core.dll`);
/// asking for it, or less, keeps that runtime. 4 (the first Agility SDK's)
/// where the file is missing or unreadable.
fn os_runtime() -> u32 {
    let system = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| r"C:\Windows".into());
    std::fs::read(system.join("System32").join("D3D12Core.dll"))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        // Wine's own exports the name as code, not as the version.
        .filter(|v| (4..10_000).contains(v))
        .unwrap_or(4)
}

/// The `D3D12SDKVersion` a `D3D12Core.dll` exports (a PE32+ data export).
fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let u16_at = |at: usize| {
        let end = at.checked_add(2)?;
        Some(u16::from_le_bytes(dll.get(at..end)?.try_into().ok()?))
    };
    let u32_at = |at: usize| {
        let end = at.checked_add(4)?;
        Some(u32::from_le_bytes(dll.get(at..end)?.try_into().ok()?))
    };
    let u16_in = |bytes: &[u8], at: usize| {
        Some(u16::from_le_bytes(
            bytes.get(at..at.checked_add(2)?)?.try_into().ok()?,
        ))
    };
    let u32_in = |bytes: &[u8], at: usize| {
        Some(u32::from_le_bytes(
            bytes.get(at..at.checked_add(4)?)?.try_into().ok()?,
        ))
    };
    let pe = u32_at(0x3c)? as usize;
    (dll.get(pe..pe.checked_add(4)?)? == b"PE\0\0").then_some(())?;
    let sections = usize::from(u16_at(pe.checked_add(6)?)?);
    let opt_size = usize::from(u16_at(pe.checked_add(20)?)?);
    let optional = pe.checked_add(24)?;
    let table = optional.checked_add(opt_size)?;
    // PE32+ only: the export directory is the first data directory, at 112.
    (opt_size >= 120 && u16_at(optional)? == 0x20b).then_some(())?;
    (u32_at(optional.checked_add(108)?)? >= 1).then_some(())?;
    let sections = sections.min(dll.len().saturating_sub(table) / 40);
    // Maps `rva` to the remaining file-backed bytes of its section. Raw
    // padding beyond a nonzero VirtualSize is not mapped into memory, and
    // virtual bytes past SizeOfRawData are zero-filled (absent from the
    // file), so bounding each lookup to the section's backed span stops an
    // RVA or multi-byte read from spilling into an adjacent section.
    let slice_at = |rva: u32| -> Option<&[u8]> {
        (0..sections).find_map(|i| {
            let s = table.checked_add(i * 40)?;
            let (size, va, raw_size, raw) = (
                u32_at(s.checked_add(8)?)?,
                u32_at(s.checked_add(12)?)?,
                u32_at(s.checked_add(16)?)?,
                u32_at(s.checked_add(20)?)?,
            );
            // A corrupt or hostile header can hold an `va` near `u32::MAX`
            // whose end wraps; checked arithmetic treats that as no match.
            let _ = va.checked_add(size.max(raw_size))?;
            let backed = if size != 0 {
                size.min(raw_size)
            } else {
                raw_size
            };
            let delta = rva.checked_sub(va)?;
            if delta >= backed {
                return None;
            }
            let start = usize::try_from(raw.checked_add(delta)?).ok()?;
            let len = usize::try_from(backed - delta).ok()?;
            dll.get(start..start.checked_add(len)?)
        })
    };
    let export_rva = u32_at(optional.checked_add(112)?)?;
    let export_size = u32_at(optional.checked_add(116)?)?;
    (export_rva != 0 && export_size != 0).then_some(())?;
    let exports = slice_at(export_rva)?;
    exports.get(..40)?;
    let export_end = export_rva.checked_add(export_size)?;
    // NumberOfFunctions, NumberOfNames, AddressOfFunctions, AddressOfNames,
    // AddressOfNameOrdinals. Names may alias the same function, so
    // NumberOfNames can exceed NumberOfFunctions. Bound the walk by the
    // mapped name and ordinal tables so a hostile count cannot spin past
    // the table when the export is absent; the ordinal check bounds the
    // selected function slot.
    let num_functions = u32_in(exports, 20)? as usize;
    let raw_count = u32_in(exports, 24)? as usize;
    let functions_table = slice_at(u32_in(exports, 28)?)?;
    let names_table = slice_at(u32_in(exports, 32)?)?;
    let ordinals_table = slice_at(u32_in(exports, 36)?)?;
    let count = raw_count
        .min(names_table.len() / 4)
        .min(ordinals_table.len() / 2);
    (0..count).find_map(|i| {
        let name = slice_at(u32_in(names_table, 4 * i)?)?;
        if name.get(..16)? != b"D3D12SDKVersion\0" {
            return None;
        }
        let ordinal = usize::from(u16_in(ordinals_table, 2 * i)?);
        (ordinal < num_functions).then_some(())?;
        let target_rva = u32_in(functions_table, ordinal.checked_mul(4)?)?;
        // Per PE/COFF §6.3.2, an export RVA inside the export directory is a forwarder string.
        (!(export_rva..export_end).contains(&target_rva)).then_some(())?;
        u32_in(slice_at(target_rva)?, 0)
    })
}

/// A pointer to a constant string, as the export is declared in C
/// (`const char*`).
#[repr(transparent)]
pub struct Path(*const u8);
// SAFETY: it points to a constant.
unsafe impl Sync for Path {}

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: Path = Path(c".\\D3D12\\".as_ptr().cast());

#[cfg(test)]
mod tests {
    use super::*;

    /// A file version `1.<sdk>.2.0` as `VS_FIXEDFILEINFO` holds it.
    fn fixed(major: u32, minor: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; 32];
        bytes.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&((major << 16) | minor).to_le_bytes());
        bytes.extend_from_slice(&0x0002_0000_u32.to_le_bytes());
        bytes
    }

    #[test]
    fn agility_runtimes_are_read_by_their_file_version() {
        assert_eq!(agility_version(&fixed(1, 620)), Some(620));
        assert_eq!(agility_version(&fixed(1, 614)), Some(614));
    }

    #[test]
    fn a_system_file_version_is_no_agility_runtime() {
        assert_eq!(agility_version(&fixed(10, 0)), None);
        assert_eq!(agility_version(b"no version here"), None);
    }

    #[test]
    fn a_file_that_is_no_pe_exports_no_version() {
        assert_eq!(exported_sdk_version(&[0u8; 256]), None);
        assert_eq!(exported_sdk_version(b"MZ"), None);
    }

    /// A synthetic minimal PE32+ with one section mapping rva `va` (and the
    /// export directory built at it) to file offset 0x200, `size` bytes.
    fn synthetic_pe(va: u32, size: u32) -> Vec<u8> {
        let (pe, raw) = (0x80usize, 0x200usize);
        let optional = pe + 24;
        let table = optional + 120; // SizeOfOptionalHeader
        // The export directory is the first data directory, at rva `va`.
        let at = |rva: u32| raw + (rva.wrapping_sub(va)) as usize;
        let mut dll = vec![0u8; raw + size as usize];
        // The bytes to write, at rvas from `va`, as (rva, bytes) pairs.
        let mut writes: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut put = |rva: u32, bytes: Vec<u8>| writes.push((rva, bytes));
        dll[0x3c..0x40].copy_from_slice(&(pe as u32).to_le_bytes());
        dll[pe..pe + 4].copy_from_slice(b"PE\0\0");
        dll[pe + 6..pe + 8].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        dll[pe + 20..pe + 22].copy_from_slice(&120u16.to_le_bytes()); // SizeOfOptionalHeader
        dll[optional..optional + 2].copy_from_slice(&0x20bu16.to_le_bytes()); // PE32+
        dll[optional + 108..optional + 112].copy_from_slice(&1u32.to_le_bytes()); // NumberOfRvaAndSizes
        dll[optional + 112..optional + 116].copy_from_slice(&va.to_le_bytes());
        // The export directory's size: the 40-byte directory itself, so the
        // version value past it is not mistaken for a forwarder string.
        dll[optional + 116..optional + 120].copy_from_slice(&40u32.to_le_bytes());
        // One name, "D3D12SDKVersion", whose function points at the value.
        // (Wrapping: a section whose end wraps u32 holds no export data.)
        put(va.wrapping_add(20), (1u32).to_le_bytes().to_vec()); // NumberOfFunctions
        put(va.wrapping_add(24), (1u32).to_le_bytes().to_vec()); // NumberOfNames
        put(
            va.wrapping_add(28),
            va.wrapping_add(0x28).to_le_bytes().to_vec(),
        ); // AddressOfFunctions
        put(
            va.wrapping_add(32),
            va.wrapping_add(0x2c).to_le_bytes().to_vec(),
        ); // AddressOfNames
        put(
            va.wrapping_add(36),
            va.wrapping_add(0x30).to_le_bytes().to_vec(),
        ); // AddressOfNameOrdinals
        put(
            va.wrapping_add(0x28),
            va.wrapping_add(0x42).to_le_bytes().to_vec(),
        );
        put(
            va.wrapping_add(0x2c),
            va.wrapping_add(0x32).to_le_bytes().to_vec(),
        );
        put(va.wrapping_add(0x30), (0u16).to_le_bytes().to_vec()); // ordinal 0
        put(va.wrapping_add(0x32), b"D3D12SDKVersion\0".to_vec());
        put(va.wrapping_add(0x42), (620u32).to_le_bytes().to_vec());
        // Only write what fits inside the section: a section whose end
        // wraps u32 holds no export data, and the parser must reject it.
        for (rva, bytes) in writes {
            let start = at(rva);
            if start + bytes.len() <= dll.len() {
                dll[start..start + bytes.len()].copy_from_slice(&bytes);
            }
        }
        // The single section header: VirtualSize, VirtualAddress,
        // SizeOfRawData, PointerToRawData.
        dll[table + 8..table + 12].copy_from_slice(&size.to_le_bytes());
        dll[table + 12..table + 16].copy_from_slice(&va.to_le_bytes());
        dll[table + 16..table + 20].copy_from_slice(&size.to_le_bytes());
        dll[table + 20..table + 24].copy_from_slice(&(raw as u32).to_le_bytes());
        dll
    }

    #[test]
    fn a_well_formed_synthetic_pe32_exports_its_version() {
        assert_eq!(exported_sdk_version(&synthetic_pe(0x1000, 0x60)), Some(620));
    }

    #[test]
    fn a_section_whose_end_wraps_u32_exports_no_version() {
        // `va + size` overflows u32: checked arithmetic treats it as no
        // match rather than panicking (debug) or wrapping (release).
        assert_eq!(exported_sdk_version(&synthetic_pe(u32::MAX - 8, 16)), None);
    }

    #[test]
    fn missing_or_short_export_data_directory_exports_no_version() {
        let pe = 0x80usize;
        let optional = pe + 24;

        let mut no_dirs = synthetic_pe(0x1000, 0x60);
        no_dirs[optional + 108..optional + 112].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(exported_sdk_version(&no_dirs), None);

        let mut short_opt = synthetic_pe(0x1000, 0x60);
        short_opt[pe + 20..pe + 22].copy_from_slice(&112u16.to_le_bytes());
        assert_eq!(exported_sdk_version(&short_opt), None);
    }

    #[test]
    fn inflated_name_count_does_not_spin_past_buffer() {
        let mut dll = synthetic_pe(0x1000, 0x60);
        // Set NumberOfNames to u32::MAX and overwrite the single name so the loop scans all names.
        dll[0x200 + 24..0x200 + 28].copy_from_slice(&u32::MAX.to_le_bytes());
        dll[0x200 + 0x32..0x200 + 0x32 + 16].copy_from_slice(b"OtherExportName\0");
        assert_eq!(exported_sdk_version(&dll), None);
    }

    #[test]
    fn ordinal_past_number_of_functions_exports_no_version() {
        let mut dll = synthetic_pe(0x1000, 0x80);
        // Relocate AddressOfNames[0] to 0x1050 (pointing to D3D12SDKVersion at 0x1032)
        // so 0x22c can act as AddressOfFunctions[1] pointing to the valid version at 0x1042.
        dll[0x200 + 32..0x200 + 36].copy_from_slice(&0x1050u32.to_le_bytes());
        dll[0x200 + 0x50..0x200 + 0x54].copy_from_slice(&0x1032u32.to_le_bytes());
        dll[0x200 + 0x2c..0x200 + 0x30].copy_from_slice(&0x1042u32.to_le_bytes());
        dll[0x200 + 0x30..0x200 + 0x32].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(exported_sdk_version(&dll), None);
    }

    #[test]
    fn forwarded_export_inside_export_directory_exports_no_version() {
        let pe = 0x80usize;
        let optional = pe + 24;
        let mut dll = synthetic_pe(0x1000, 0x60);
        // Expand export directory size (0x46) so the target RVA 0x1042 falls inside 0x1000..0x1046.
        dll[optional + 116..optional + 120].copy_from_slice(&0x46u32.to_le_bytes());
        assert_eq!(exported_sdk_version(&dll), None);
    }

    #[test]
    fn an_inflated_name_count_without_the_export_stops_at_the_table_end() {
        // Pre-fix, `(0..u32::MAX).find_map(...)` walked all 4,294,967,295
        // iterations whenever `D3D12SDKVersion` was absent.
        let mut dll = synthetic_pe(0x1000, 0x60);
        dll[0x200 + 24..0x200 + 28].copy_from_slice(&u32::MAX.to_le_bytes());
        dll[0x200 + 0x32..0x200 + 0x42].copy_from_slice(b"OtherExportName\0");
        assert_eq!(exported_sdk_version(&dll), None);
    }

    #[test]
    fn a_target_in_a_sections_unbacked_virtual_tail_does_not_read_the_next_section() {
        // Section 0 has VirtualSize (0x100) > SizeOfRawData (0x60), followed on
        // disk by section 1 at file offset 0x260 holding `620u32`. An export
        // target at `va + 0x60` lies in section 0's zero-filled BSS tail and
        // must not map onto section 1's raw bytes.
        let mut dll = synthetic_pe(0x1000, 0x60);
        let table = 0x80 + 24 + 120;
        dll[0x80 + 6..0x80 + 8].copy_from_slice(&2u16.to_le_bytes()); // NumberOfSections
        dll[table + 8..table + 12].copy_from_slice(&0x100u32.to_le_bytes()); // sec 0 VirtualSize
        // Second section header at `table + 40`: va=0x2000, size=0x40, raw_size=0x40, raw=0x260.
        let sec1 = table + 40;
        dll[sec1 + 8..sec1 + 12].copy_from_slice(&0x40u32.to_le_bytes());
        dll[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        dll[sec1 + 16..sec1 + 20].copy_from_slice(&0x40u32.to_le_bytes());
        dll[sec1 + 20..sec1 + 24].copy_from_slice(&0x260u32.to_le_bytes());
        let mut sec1_bytes = vec![0u8; 0x40];
        sec1_bytes[0..4].copy_from_slice(&620u32.to_le_bytes());
        dll.extend_from_slice(&sec1_bytes);
        // Point function 0 into section 0's unbacked virtual tail (0x1060).
        dll[0x200 + 0x28..0x200 + 0x2c].copy_from_slice(&0x1060u32.to_le_bytes());
        assert_eq!(exported_sdk_version(&dll), None);
    }

    #[test]
    fn a_target_straddling_section_end_does_not_read_the_next_section() {
        // A 4-byte value starting 2 bytes before the end of section 0 must not
        // combine its trailing 2 bytes with the first 2 bytes of section 1.
        let mut dll = synthetic_pe(0x1000, 0x60);
        let table = 0x80 + 24 + 120;
        dll[0x80 + 6..0x80 + 8].copy_from_slice(&2u16.to_le_bytes());
        let sec1 = table + 40;
        dll[sec1 + 8..sec1 + 12].copy_from_slice(&0x40u32.to_le_bytes());
        dll[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        dll[sec1 + 16..sec1 + 20].copy_from_slice(&0x40u32.to_le_bytes());
        dll[sec1 + 20..sec1 + 24].copy_from_slice(&0x260u32.to_le_bytes());
        let val = 620u32.to_le_bytes();
        dll[0x25e..0x260].copy_from_slice(&val[0..2]);
        let mut sec1_bytes = vec![0u8; 0x40];
        sec1_bytes[0..2].copy_from_slice(&val[2..4]);
        dll.extend_from_slice(&sec1_bytes);
        dll[0x200 + 0x28..0x200 + 0x2c].copy_from_slice(&0x105eu32.to_le_bytes());
        assert_eq!(exported_sdk_version(&dll), None);
    }

    #[test]
    fn raw_padding_and_zero_virtual_size_sections_follow_pe_bounds() {
        let table = 0x80 + 24 + 120;
        // VirtualSize == 0 falls back to SizeOfRawData.
        let mut zero_vsize = synthetic_pe(0x1000, 0x60);
        zero_vsize[table + 8..table + 12].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(exported_sdk_version(&zero_vsize), Some(620));

        // SizeOfRawData > VirtualSize (file alignment padding, as in real
        // Windows DLLs): exports inside VirtualSize work, while targets in the
        // raw padding past VirtualSize are refused.
        let mut padded = synthetic_pe(0x1000, 0x60);
        padded.resize(0x200 + 0x200, 0);
        padded[table + 16..table + 20].copy_from_slice(&0x200u32.to_le_bytes());
        assert_eq!(exported_sdk_version(&padded), Some(620));
        padded[0x260..0x264].copy_from_slice(&620u32.to_le_bytes());
        padded[0x200 + 0x28..0x200 + 0x2c].copy_from_slice(&0x1060u32.to_le_bytes());
        assert_eq!(exported_sdk_version(&padded), None);
    }
}
