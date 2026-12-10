//! Immutable, hashable snapshot of host shader-translation capabilities and
//! compiler switches.
//!
//! Both `luna-gpu`'s `shader_cache` and `pipeline::manifest` hash
//! [`CompileTarget`] directly instead of querying individual global getters,
//! eliminating cache-key drift whenever a target parameter changes.

use crate::emit;

/// Complete shader-translation target configuration for a single host GPU +
/// compiler option set.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompileTarget {
    pub view_heap_limit: u32,
    pub view_title_limit: u32,
    pub wave32: bool,
    pub waves_of_64: bool,
    pub nvidia: bool,
    pub native_f16: bool,
    pub host_float_bits: u32,
    pub loop_limit: u32,
    pub shader_opt: u32,
    /// The resolved loop-report switch (`emit::loop_report`): feature-gated
    /// in effect, so it must be hashed resolved, not as the raw env value —
    /// a diagnostics and a release build would otherwise share cache entries
    /// whose translations differ.
    pub loop_report: bool,
    /// Whether pixel shaders keep the console's waterfall loops
    /// (`emit::ps_keep_waterfall_enabled`, RDNA 1 hang avoidance).
    pub ps_keep_waterfall: bool,
    pub switches: Vec<(String, Option<Vec<u8>>)>,
}

impl CompileTarget {
    /// Snapshots the active process-global host capabilities and shader
    /// switches (`LUNA_*` with transparent `LARP_*` fallback).
    pub fn current() -> Self {
        Self::with_host_float_bits(emit::host_float_bits())
    }

    /// Snapshots the active host capabilities with an explicit `host_float_bits`
    /// override (used by cache/manifest identity tests).
    pub fn with_host_float_bits(host_float_bits: u32) -> Self {
        let switches = crate::SWITCHES
            .iter()
            .map(|&name| {
                let value = crate::env_var_os(name).map(|v| v.as_encoded_bytes().to_vec());
                (name.to_owned(), value)
            })
            .collect();
        Self {
            view_heap_limit: emit::view_heap_limit(),
            view_title_limit: emit::view_title_limit(),
            wave32: emit::host_uses_wave32(),
            waves_of_64: emit::host_waves_of_64(),
            nvidia: emit::host_nvidia(),
            native_f16: emit::host_uses_native_f16(),
            host_float_bits,
            loop_limit: emit::loop_limit(),
            shader_opt: emit::shader_opt(),
            loop_report: emit::loop_report(),
            ps_keep_waterfall: emit::ps_keep_waterfall_enabled(),
            switches,
        }
    }

    /// Feeds every capability and switch field deterministically into `hash`
    /// with length-prefixed framing.
    pub fn hash_into(&self, hash: &mut blake3::Hasher) {
        hash.update(&self.loop_limit.to_le_bytes());
        hash.update(&self.view_heap_limit.to_le_bytes());
        hash.update(&self.view_title_limit.to_le_bytes());
        hash.update(&[
            u8::from(self.wave32),
            u8::from(self.waves_of_64),
            u8::from(self.nvidia),
            u8::from(self.native_f16),
        ]);
        hash.update(&self.host_float_bits.to_le_bytes());
        hash.update(&self.shader_opt.to_le_bytes());
        hash.update(&[u8::from(self.loop_report), u8::from(self.ps_keep_waterfall)]);
        hash.update(&(self.switches.len() as u64).to_le_bytes());
        for (name, value) in &self.switches {
            hash.update(&(name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            match value {
                Some(bytes) => {
                    hash.update(&[1]);
                    hash.update(&(bytes.len() as u64).to_le_bytes());
                    hash.update(bytes);
                }
                None => {
                    hash.update(&[0]);
                }
            }
        }
    }

    /// Computes a 32-byte BLAKE3 fingerprint uniquely identifying this target.
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut hash = blake3::Hasher::new();
        hash.update(b"luna-compile-target-v1");
        self.hash_into(&mut hash);
        *hash.finalize().as_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_field_changes_compile_target_fingerprint() {
        let base = CompileTarget {
            view_heap_limit: 500_000,
            view_title_limit: 400_000,
            wave32: true,
            waves_of_64: false,
            nvidia: true,
            native_f16: true,
            host_float_bits: 0x7,
            loop_limit: 1 << 20,
            shader_opt: 0xff,
            loop_report: false,
            ps_keep_waterfall: false,
            switches: vec![
                ("LUNA_SHADER_OPT".into(), None),
                ("LUNA_LOOP_REPORT".into(), Some(b"0".to_vec())),
            ],
        };
        let fp = base.fingerprint();
        assert_eq!(fp, base.clone().fingerprint());

        let mut mutated = base.clone();
        mutated.wave32 = false;
        assert_ne!(fp, mutated.fingerprint());

        let mut mutated = base.clone();
        mutated.loop_report = true;
        assert_ne!(
            fp,
            mutated.fingerprint(),
            "loop_report must change the fingerprint"
        );

        let mut mutated = base.clone();
        mutated.ps_keep_waterfall = true;
        assert_ne!(
            fp,
            mutated.fingerprint(),
            "ps_keep_waterfall must change the fingerprint"
        );

        let mut mutated = base.clone();
        mutated.native_f16 = false;
        assert_ne!(fp, mutated.fingerprint());

        let mut mutated = base.clone();
        mutated.host_float_bits = 0x3;
        assert_ne!(fp, mutated.fingerprint());

        let mut mutated = base.clone();
        mutated.switches[0].1 = Some(b"1".to_vec());
        assert_ne!(fp, mutated.fingerprint());
    }
}
