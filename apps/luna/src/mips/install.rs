use super::at::*;
use super::give::*;
use super::handing::*;
use super::levels::*;
use super::ramp::*;
use super::readback::*;
use super::tls::*;
use super::views::*;
use super::*;

/// Replaces streamed textures' functions that name memory (mip streaming's
/// and loaded textures') in the image at `base` (`luna_game::mips`). All
/// or none: every entry is compared before the first is written. The layer
/// serves mip levels and loaded textures only under handles, so a build
/// with no table, or an image whose entries are not the code the table
/// names, is an error that stops the run. Call before the title runs, after
/// [`crate::hooks::stream_pager`].
pub fn install(blake3_hex: &str, base: usize) -> Result<(), String> {
    let Some(m) = luna_game::mips::mips(blake3_hex) else {
        return Err("no table of mip streaming's functions for this build (mips): the layer serves mip levels only \
                    under handles, through their replacements"
            .into());
    };
    let mut replacements: Vec<(&str, &Function, usize)> = vec![
        (
            "tex_mip_residency_update_q",
            &m.residency_update,
            residency_update as *const () as usize,
        ),
        (
            "tex_mip_release_levels_q",
            &m.release_levels,
            release_levels as *const () as usize,
        ),
        (
            "tex_mip_release_ready_q",
            &m.release_ready,
            release_ready as *const () as usize,
        ),
        (
            "tex_mip_drop_ready_q",
            &m.drop_ready,
            drop_ready as *const () as usize,
        ),
        (
            "tex_mip_swap_in_levels",
            &m.swap_in,
            swap_in as *const () as usize,
        ),
        (
            "tex_mip_slot_free_memory_q",
            &m.slot_free_memory,
            slot_free_memory as *const () as usize,
        ),
        (
            "tex_get_gpu_address",
            &m.gpu_address,
            gpu_address as *const () as usize,
        ),
        (
            "desc_write_texture_srv",
            &m.write_view,
            write_view as *const () as usize,
        ),
        (
            "desc_rewrite_texture_srv_mip_range",
            &m.rewrite_view,
            rewrite_view as *const () as usize,
        ),
        (
            "tex_hashed_texture_readback_once_q",
            &m.readback_once,
            readback_once as *const () as usize,
        ),
        (
            "tex_init_loaded_q",
            &m.init_loaded,
            init_loaded as *const () as usize,
        ),
        ("tex_release", &m.release, release as *const () as usize),
        (
            "tex_bc_readback_sync_level0_q",
            &m.bc_level0,
            bc_level0 as *const () as usize,
        ),
        (
            "tex_wind_entry_level_readbacks_create_q",
            &m.wind_levels,
            wind_levels as *const () as usize,
        ),
        (
            "tex_rows_u32_read_from_memory_q",
            &m.rows_from_memory,
            rows_from_memory as *const () as usize,
        ),
    ];
    for ((name, hook), f) in FILLS.iter().zip(&m.fills) {
        replacements.push((*name, &f.function, *hook as *const () as usize));
    }
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(_, f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f, _)) = differs {
        return Err(format!(
            "{name} at title+{:#x} is not the code the table names (mips): the layer serves mip levels only under \
             handles, through their replacements",
            f.rva
        ));
    }
    let sites = [
        (
            "tex_cpu_address_of_q",
            &m.ramp_address,
            ramp_address as *const () as usize,
        ),
        (
            "tex_xg_layout_create_q",
            &m.ramp_layout,
            ramp_layout as *const () as usize,
        ),
    ];
    // SAFETY: as above.
    if let Some((name, site, _)) =
        sites.iter().find(|(_, s, _)| unsafe { std::slice::from_raw_parts((base + s.rva) as *const u8, 5) } != s.bytes)
    {
        return Err(format!(
            "the colour ramp's call of {name} at title+{:#x} is not the code the table names (mips): the layer serves \
             mip levels only under handles, through their replacements",
            site.rva
        ));
    }
    let _ = AT.set(At { m, base });
    for (name, site, hook) in sites {
        // SAFETY: a direct call of this exact image, compared above; the
        // hook has the called function's signature; no title code runs yet.
        match unsafe { luna_loader::call_site(base + site.rva, &site.bytes, hook) } {
            Ok(()) => tracing::debug!(
                "hook: the colour ramp's call of {name} at title+{:#x} calls the layer (mips)",
                site.rva
            ),
            Err(e) => panic!(
                "the colour ramp's call of {name} at title+{:#x} not changed after it was compared: {e}",
                site.rva
            ),
        }
    }
    for (name, f, hook) in replacements {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        match unsafe { luna_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} replaced (mips)", f.rva),
            // With some replaced and not all, a handle would reach title
            // code that takes it for an address.
            Err(e) => panic!(
                "{name} at title+{:#x} not replaced after its entry was compared: {e}; mip streaming \
                              would be half replaced",
                f.rva
            ),
        }
    }
    Ok(())
}
