use super::meta::*;
use super::profile::*;
use super::save::*;
use super::store::*;
use super::vk::*;
use super::*;

pub(crate) fn format_binding(control_key: &str) -> String {
    let guard = store().lock_or_poison();
    let Some(meta) = CONTROLS.iter().find(|m| m.key == control_key) else {
        return "(unknown)".to_owned();
    };
    let lookup = std::iter::once(meta.key)
        .chain(meta.aliases.iter().copied())
        .find_map(|k| guard.entries.get(k));
    match lookup {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("unbound") {
                "(unbound)".to_owned()
            } else {
                let names: Vec<String> = trimmed
                    .split(',')
                    .filter_map(|p| parse_vk(p.trim()).map(vk_name))
                    .collect();
                if names.is_empty() {
                    meta.default_text.to_owned()
                } else {
                    names.join(", ")
                }
            }
        }
        None if meta.key == "walk" => {
            let names: Vec<String> = guard
                .bindings
                .walk_vks
                .iter()
                .map(|&vk| vk_name(vk))
                .collect();
            if names.is_empty() {
                "(unbound)".to_owned()
            } else {
                names.join(", ")
            }
        }
        None if meta.default_text == "none" => "(unbound)".to_owned(),
        None => meta.default_text.to_owned(),
    }
}

pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let path = mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), name.clone());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, &name);
        mark_custom(s);
    })?;
    Ok((name, path))
}

pub(crate) fn clear_control(control_key: &str) -> Result<PathBuf, String> {
    let meta = CONTROLS
        .iter()
        .find(|m| m.key == control_key)
        .ok_or_else(|| format!("unknown control: {control_key}"))?;
    mutate_and_save(|s| {
        for &alias in meta.aliases {
            s.entries.remove(alias);
        }
        s.entries.insert(meta.key.to_owned(), "none".to_owned());
        s.raw_text = upsert_ini_key(&s.raw_text, meta.key, meta.aliases, "none");
        mark_custom(s);
    })
}

/// The key text of a control as the F10 Controls tab has it now, for the
/// settings export: key names joined by `, `, or `none` when unbound.
pub(crate) fn binding_text(control_key: &str) -> Option<String> {
    let shown = format_binding(control_key);
    match shown.as_str() {
        "(unknown)" => None,
        "(unbound)" => Some("none".to_owned()),
        _ => Some(shown),
    }
}

/// A key text from a settings file checked and written the way the file
/// keeps it: each key name known (`none` for unbound), none otherwise.
pub(crate) fn clean_binding(text: &str) -> Option<String> {
    let t = text.trim();
    if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("unbound") {
        return Some("none".to_owned());
    }
    let names: Option<Vec<String>> = t
        .split(',')
        .map(|p| parse_vk(p.trim()).map(vk_name))
        .collect();
    names.filter(|n| !n.is_empty()).map(|n| n.join(", "))
}
