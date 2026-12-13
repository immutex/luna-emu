use super::*;

pub(super) static ORIG_PED_DESIRED_SCALE: AtomicUsize = AtomicUsize::new(0);
pub(super) static ORIG_PED_DENSITY: AtomicUsize = AtomicUsize::new(0);
pub(super) static ORIG_PED_SCENARIO_DENSITY: AtomicUsize = AtomicUsize::new(0);
pub(super) static ORIG_VEHICLE_DENSITY: AtomicUsize = AtomicUsize::new(0);
pub(super) static ORIG_VEHICLE_PARKED_DENSITY: AtomicUsize = AtomicUsize::new(0);

pub(super) static HOOK_CROWD_CAP: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());
pub(super) static HOOK_CROWD: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());
pub(super) static HOOK_TRAFFIC: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());

macro_rules! pop_density_hook {
    ($name:ident, $orig:ident, $scale:ident) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            core::arch::naked_asm!(
                "pushfq",
                "sub rsp, 0x20",
                "call qword ptr [rip + {orig}]",
                "vmulss xmm0, xmm0, dword ptr [rip + {scale}]",
                "add rsp, 0x20",
                "popfq",
                "ret",
                orig = sym $orig,
                scale = sym $scale,
            )
        }
    };
}

pop_density_hook!(
    ped_desired_scale_hook,
    ORIG_PED_DESIRED_SCALE,
    HOOK_CROWD_CAP
);
pop_density_hook!(ped_density_hook, ORIG_PED_DENSITY, HOOK_CROWD);
pop_density_hook!(
    ped_scenario_density_hook,
    ORIG_PED_SCENARIO_DENSITY,
    HOOK_CROWD
);
pop_density_hook!(vehicle_density_hook, ORIG_VEHICLE_DENSITY, HOOK_TRAFFIC);
pop_density_hook!(
    vehicle_parked_density_hook,
    ORIG_VEHICLE_PARKED_DENSITY,
    HOOK_TRAFFIC
);

pub(super) fn install_population_group(
    specs: &[(&str, &luna_game::hooks::Function, usize, &AtomicUsize)],
    mut place: impl FnMut(&str, &luna_game::hooks::Function, usize, &AtomicUsize) -> bool,
) -> bool {
    let mut placed = 0usize;
    for &(name, f, hook, slot) in specs {
        if place(name, f, hook, slot) {
            placed += 1;
        }
    }
    placed == specs.len()
}

/// Detours the title's population density getters in the image at `base` so
/// the crowd and traffic density sliders adjust ambient spawns live.
pub fn population(blake3_hex: &str, base: usize) {
    let Some(p) = luna_game::hooks::hooks(blake3_hex).and_then(|h| h.population.as_ref()) else {
        tracing::warn!("hook: none for this build (population): crowd/traffic sliders do nothing");
        luna_hle::population::mark_hooked(false, false);
        return;
    };
    let mut place =
        |name: &str, f: &luna_game::hooks::Function, hook: usize, slot: &AtomicUsize| -> bool {
            // SAFETY: exact verified prologues in mapped image `base` before title execution starts.
            match unsafe { luna_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, slot) }
            {
                Ok(()) => {
                    tracing::debug!("hook: {name} at title+{:#x}", f.rva);
                    true
                }
                Err(e) => {
                    tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                    false
                }
            }
        };
    let crowd_specs = [
        (
            "ped desired scale",
            &p.ped_desired_scale,
            ped_desired_scale_hook as *const () as usize,
            &ORIG_PED_DESIRED_SCALE,
        ),
        (
            "ped density",
            &p.ped_density,
            ped_density_hook as *const () as usize,
            &ORIG_PED_DENSITY,
        ),
        (
            "ped scenario density",
            &p.ped_scenario_density,
            ped_scenario_density_hook as *const () as usize,
            &ORIG_PED_SCENARIO_DENSITY,
        ),
    ];
    let traffic_specs = [
        (
            "vehicle density",
            &p.vehicle_density,
            vehicle_density_hook as *const () as usize,
            &ORIG_VEHICLE_DENSITY,
        ),
        (
            "vehicle parked density",
            &p.vehicle_parked_density,
            vehicle_parked_density_hook as *const () as usize,
            &ORIG_VEHICLE_PARKED_DENSITY,
        ),
    ];
    let crowd_ok = install_population_group(&crowd_specs, &mut place);
    let traffic_ok = install_population_group(&traffic_specs, &mut place);
    if !crowd_ok {
        tracing::warn!(
            "hook: crowd population hooks incomplete; crowd_density stays locked at 1.0"
        );
    }
    if !traffic_ok {
        tracing::warn!(
            "hook: traffic population hooks incomplete; traffic_density stays locked at 1.0"
        );
    }
    luna_hle::population::mark_hooked(crowd_ok, traffic_ok);
    // The scaled-density hooks read these atomics; with neither group
    // placed there is nothing for them to scale, and the targets stay unset.
    if crowd_ok || traffic_ok {
        luna_hle::population::set_hook_targets(&HOOK_CROWD_CAP, &HOOK_CROWD, &HOOK_TRAFFIC);
    }
}
