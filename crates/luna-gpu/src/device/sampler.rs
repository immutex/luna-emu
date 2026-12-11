//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let mut desc = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        };
        sanitize(&mut desc);
        desc
    }
}

/// Clamps a sampler description to what the host accepts: the console
/// allows any field values, the host refuses (and removes the device
/// for) address modes outside 1..=5, comparison functions outside
/// 0..=8, non-finite or inverted LODs, and unnamed filter encodings.
/// Applied to both forms (console fields above, raw host-layout words
/// in `descriptors::host::maker`).
pub(crate) fn sanitize(desc: &mut D3D12_SAMPLER_DESC) {
    for mode in [&mut desc.AddressU, &mut desc.AddressV, &mut desc.AddressW] {
        if !(1..=5).contains(&mode.0) {
            *mode = D3D12_TEXTURE_ADDRESS_MODE(3); // CLAMP
        }
    }
    if !(0..=8).contains(&desc.ComparisonFunc.0) {
        desc.ComparisonFunc = D3D12_COMPARISON_FUNC(desc.ComparisonFunc.0.clamp(0, 8));
    }
    let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
    desc.MinLOD = finite(desc.MinLOD, 0.0);
    desc.MaxLOD = finite(desc.MaxLOD, desc.MinLOD);
    if desc.MaxLOD < desc.MinLOD {
        desc.MaxLOD = desc.MinLOD;
    }
    desc.MipLODBias = finite(desc.MipLODBias, 0.0);
    for c in &mut desc.BorderColor {
        *c = finite(*c, 0.0);
    }
    desc.MaxAnisotropy = desc.MaxAnisotropy.clamp(1, 16);
    let f = desc.Filter.0;
    let base = f & 0x7F;
    if f < 0
        || (f >> 9) != 0
        || !matches!(
            base,
            0x00 | 0x01 | 0x04 | 0x05 | 0x10 | 0x11 | 0x14 | 0x15 | 0x54 | 0x55
        )
    {
        desc.Filter = D3D12_FILTER(0x15); // MIN_LINEAR_MAG_LINEAR_MIP_LINEAR
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

#[cfg(test)]
mod sanitize_tests {
    use super::*;

    fn garbage() -> D3D12_SAMPLER_DESC {
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(0x7777),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(99),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(0),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(-1),
            MipLODBias: f32::NAN,
            MaxAnisotropy: 0,
            ComparisonFunc: D3D12_COMPARISON_FUNC(42),
            BorderColor: [f32::NAN, f32::INFINITY, 0.5, 1.0],
            MinLOD: 3.0,
            MaxLOD: 1.0,
        }
    }

    #[test]
    fn sanitize_clamps_every_field_the_host_refuses() {
        let mut desc = garbage();
        sanitize(&mut desc);
        assert_eq!(desc.Filter, D3D12_FILTER(0x15));
        assert_eq!(desc.AddressU, D3D12_TEXTURE_ADDRESS_MODE(3));
        assert_eq!(desc.AddressV, D3D12_TEXTURE_ADDRESS_MODE(3));
        assert_eq!(desc.AddressW, D3D12_TEXTURE_ADDRESS_MODE(3));
        assert_eq!(desc.ComparisonFunc, D3D12_COMPARISON_FUNC(8));
        assert_eq!(desc.MinLOD, 3.0);
        assert_eq!(desc.MaxLOD, 3.0, "inverted LODs ordered");
        assert_eq!(desc.MipLODBias, 0.0);
        assert_eq!(desc.BorderColor, [0.0, 0.0, 0.5, 1.0]);
        assert_eq!(desc.MaxAnisotropy, 1);
    }

    #[test]
    fn sanitize_keeps_named_filters_and_valid_fields() {
        for filter in [0x00, 0x15, 0x55, 0x80, 0x100, 0x180, 0x195, 0x1D5] {
            let mut desc = garbage();
            desc.Filter = D3D12_FILTER(filter);
            desc.AddressU = D3D12_TEXTURE_ADDRESS_MODE(1);
            desc.AddressV = D3D12_TEXTURE_ADDRESS_MODE(5);
            desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE(3);
            desc.ComparisonFunc = D3D12_COMPARISON_FUNC(2);
            desc.MinLOD = 0.0;
            desc.MaxLOD = 4.0;
            desc.MaxAnisotropy = 16;
            sanitize(&mut desc);
            assert_eq!(desc.Filter, D3D12_FILTER(filter), "filter {filter:#x} kept");
            assert_eq!(desc.MaxAnisotropy, 16);
        }
    }

    #[test]
    fn console_form_is_sanitized_too() {
        let mut words = [0u32; 27];
        words[6] = 99; // address U
        words[7] = 0; // address V
        words[8] = 7; // address W
        words[9] = f32::NAN.to_bits();
        words[10] = f32::INFINITY.to_bits();
        words[11] = f32::NAN.to_bits();
        words[13] = 9000; // anisotropy
        words[16] = 1234; // compare
        words[17] = f32::NAN.to_bits();
        let desc = console(&words);
        assert_eq!(desc.AddressU, D3D12_TEXTURE_ADDRESS_MODE(3));
        assert_eq!(desc.AddressV, D3D12_TEXTURE_ADDRESS_MODE(3));
        assert_eq!(desc.AddressW, D3D12_TEXTURE_ADDRESS_MODE(3));
        assert_eq!(desc.ComparisonFunc, D3D12_COMPARISON_FUNC(8));
        assert_eq!(desc.MinLOD, 0.0);
        assert!(desc.MaxLOD >= desc.MinLOD && desc.MaxLOD.is_finite());
        assert_eq!(desc.MipLODBias, 0.0);
        assert_eq!(desc.BorderColor[0], 0.0);
    }
}
