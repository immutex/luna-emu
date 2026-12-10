use super::consts::*;
use super::*;

pub(super) const QUANT_MIN: i32 = -64;
pub(super) const QUANT_LEN: usize = 320;

pub(super) fn quant_table() -> &'static [f32; QUANT_LEN] {
    static QUANT: OnceLock<[f32; QUANT_LEN]> = OnceLock::new();
    QUANT.get_or_init(|| std::array::from_fn(|i| 10f32.powf((i as i32 + QUANT_MIN) as f32 / 20.0)))
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
pub(super) fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

#[derive(Clone)]
pub(super) struct Channel {
    pub(super) prev_block_len: usize,
    pub(super) transmit_coefs: bool,
    pub(super) num_subframes: usize,
    pub(super) subframe_len: [usize; MAX_SUBFRAMES],
    pub(super) cur_subframe: usize,
    pub(super) decoded_samples: usize,
    pub(super) quant_step: i32,
    pub(super) reuse_sf: bool,
    pub(super) scale_factor_step: i32,
    pub(super) max_scale_factor: i32,
    pub(super) saved_scale_factors: [[i32; MAX_BANDS]; 2],
    pub(super) scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    pub(super) scale_factors: usize,
    pub(super) table_idx: usize,
    pub(super) num_vec_coeffs: usize,
    pub(super) coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    pub(super) out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    pub(super) fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}
