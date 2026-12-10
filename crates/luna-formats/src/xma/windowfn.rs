use super::quant::*;
use super::*;

/// Sine windows for blocks of 128, 256 and 512 samples.
pub(super) fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [sine_window(128), sine_window(256), sine_window(512)])
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
pub(super) fn window_overlap(block: &mut [f32], window: &[f32]) {
    let len = block.len() / 2;
    let (b0, b1) = block[..len * 2].split_at_mut(len);
    let (w0, w1) = window[..len * 2].split_at(len);
    for (((s0, s1), &wi), &wj) in b0
        .iter_mut()
        .zip(b1.iter_mut().rev())
        .zip(w0.iter())
        .zip(w1.iter().rev())
    {
        let (a, b) = (*s0, *s1);
        *s0 = a * wj - b * wi;
        *s1 = a * wi + b * wj;
    }
}

pub(super) fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}
