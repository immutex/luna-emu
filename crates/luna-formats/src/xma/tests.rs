use super::bits::*;
use super::consts::*;
use super::cursor::*;
use super::deccoeff::*;
use super::decframe::*;
use super::decnew::*;
use super::decsub::*;
use super::imdct::*;
use super::quant::*;
use super::windowfn::*;
use super::*;

/// A decoder resumed from another's carry goes on as that one would:
/// the same overlap and block lengths, so the same tail; other channel
/// counts and bad block lengths are refused.
#[test]
fn a_carried_stream_goes_on_in_another_decoder() {
    let mut first = Decoder::new(2, 48_000);
    for c in 0..2 {
        first.ch[c].prev_block_len = 256 >> c;
        for i in 0..FRAME_SAMPLES / 2 {
            first.ch[c].out[i] = ((i as f32 / 40.0).sin() * 0.5) * if c == 0 { 1.0 } else { -0.25 };
        }
    }
    let carry = first.carry();
    assert_eq!(
        (carry.block_len, carry.samples.len()),
        ([256, 128], FRAME_SAMPLES)
    );
    let mut next = Decoder::new(2, 48_000);
    assert!(next.resume(&carry));
    assert_eq!(
        (next.ch[0].prev_block_len, next.ch[1].prev_block_len),
        (256, 128)
    );
    let (mut a, mut b) = (Vec::new(), Vec::new());
    first.flush(&mut a);
    next.flush(&mut b);
    assert_eq!(a, b, "the same tail");
    assert!(a.iter().any(|&s| s != 0));

    assert!(
        !Decoder::new(1, 48_000).resume(&carry),
        "another channel count"
    );
    let bad = Carry {
        block_len: [100, 256],
        ..carry
    };
    assert!(!Decoder::new(2, 48_000).resume(&bad), "not a block length");
}

/// Writes `value` as `n` bits, MSB first, at bit `pos`.
fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
    for i in 0..n as usize {
        if value >> (n as usize - 1 - i) & 1 == 1 {
            data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
        }
    }
}

/// A damaged packet whose first frame says it is 0 bits long: finding
/// the frame after a later one must give up, not walk in place forever
/// (found by random-input testing).
#[test]
fn a_zero_length_frame_before_the_start_ends_the_search() {
    let mut data = vec![0u8; PACKET_BYTES];
    // Two frames, the first at payload bit 0; its 15-bit length stays 0.
    put_bits(&mut data, 0, 32, 2 << 26);
    let start = HEADER_BITS + 100;
    put_bits(&mut data, start, LENGTH_BITS, 200);
    let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
    assert_eq!(frame.bits, 200);
    assert_eq!(frame.next, None);
}

/// A frame that crosses a packet where no frame begins (a full
/// continuation) and ends in another such packet, followed by padding: the
/// next frame is the first one of the next packet that has frames, not the
/// padding the frame ended in.
#[test]
fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
    let mut data = vec![0u8; 4 * PACKET_BYTES];
    let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
    put_bits(&mut data, 0, 32, header(2, 0));
    // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
    put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
    put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
    put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
    // A first frame of 16000 bits, then one from the end of its payload
    // through packets 1 and 2.
    let second = HEADER_BITS + 16000;
    put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
    let tail = PACKET_BITS - second;
    let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
    put_bits(&mut data, second, LENGTH_BITS, bits as u32);
    put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
    let first = read_frame(&data, HEADER_BITS).unwrap();
    assert_eq!(first.next, Some(second));
    let frame = read_frame(&data, second).unwrap();
    assert_eq!(frame.bits, bits);
    assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
    assert_eq!(
        read_frame(&data, 3 * PACKET_BITS + HEADER_BITS)
            .unwrap()
            .next,
        None
    );
}

/// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
/// the standard formula, negated).
fn imdct_reference(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    (0..n)
        .map(|j| {
            let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
            -(input
                .iter()
                .enumerate()
                .map(|(k, &x)| {
                    x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                })
                .sum::<f64>() as f32)
        })
        .collect()
}

#[test]
fn fast_imdct_matches_the_direct_sum() {
    for n in [128usize, 256, 512] {
        let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
        let mut fast = vec![0f32; n];
        imdct_half(&input, &mut fast, 1.0);
        let reference = imdct_reference(&input);
        for (a, b) in fast.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
        }
    }
}

/// The transform as it was before [`Rotations`]: every rotation worked
/// out again on each call, the FFT on two fresh buffers.
fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    let m = n / 2;
    let mut re = vec![0f64; m];
    let mut im = vec![0f64; m];
    for k in 0..m {
        let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
        let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
        (re[k], im[k]) = (a * c - b * s, a * s + b * c);
    }
    let mut j = 0;
    for i in 1..m {
        let mut bit = m >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= m {
        let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
        for start in (0..m).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
        }
        len <<= 1;
    }
    for k in 0..m {
        let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
        let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
        out[n - 1 - 2 * k] = (wr as f32) * scale;
        out[2 * k] = -(wi as f32) * scale;
    }
}

/// Pseudo-random coefficients spread over many magnitudes, as dequantised
/// subframes are.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            mantissa * 2f32.powi((state % 24) as i32 - 4)
        })
        .collect()
}

/// The tables change nothing: every subframe size (and sizes the decoder
/// never uses, which build their tables on the spot) gives the bits the
/// untabled transform gives.
#[test]
fn tabled_imdct_gives_the_same_bits() {
    for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
        for seed in 0..16 {
            let input = noise(n, seed * 7919 + n as u64);
            let scale = 2.0 / n as f32 / 32768.0;
            let mut tabled = vec![0f32; n];
            let mut untabled = vec![0f32; n];
            imdct_half(&input, &mut tabled, scale);
            imdct_half_untabled(&input, &mut untabled, scale);
            let tabled: Vec<u32> = tabled.iter().map(|v| v.to_bits()).collect();
            let untabled: Vec<u32> = untabled.iter().map(|v| v.to_bits()).collect();
            assert_eq!(tabled, untabled, "n {n}, seed {seed}");
        }
    }
    let mut out = [0f32; 0];
    imdct_half(&[], &mut out, 1.0);
}

/// The cached tables are the ones the sizes ask for.
#[test]
fn cached_rotations_match_their_sizes() {
    for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
        let fresh = Rotations::new(n);
        assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
        assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
        assert_eq!(r.reversed, fresh.reversed);
        assert_eq!(
            (&r.twiddle_re, &r.twiddle_im),
            (&fresh.twiddle_re, &fresh.twiddle_im)
        );
        assert_eq!(r.pre_re.len(), n / 2);
        assert_eq!(r.twiddle_re.len(), n / 2 - 1);
        // The order is a permutation that undoes itself.
        for (i, &to) in r.reversed.iter().enumerate() {
            assert_eq!(r.reversed[to as usize] as usize, i);
        }
    }
}

/// Release benchmark of one inverse transform per subframe size, tabled
/// against untabled:
/// `cargo test --release -p luna-formats imdct_throughput -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn imdct_throughput() {
    for n in [128usize, 256, 512] {
        let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
        let mut out = vec![0f32; n];
        let rounds = 20_000;
        let mut time = |f: fn(&[f32], &mut [f32], f32)| {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let started = std::time::Instant::now();
                for i in 0..rounds {
                    f(
                        std::hint::black_box(&inputs[i % inputs.len()]),
                        &mut out,
                        1.0,
                    );
                    std::hint::black_box(&out);
                }
                best = best.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
            }
            best
        };
        let before = time(imdct_half_untabled);
        let after = time(imdct_half);
        println!(
            "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
            before / after
        );
    }
}

/// Every 2-level O(1) VLC table gives the exact same symbol and bit length
/// as prefix binary search on every code boundary and across random inputs.
#[test]
fn vlc_tables_match_prefix_binary_search() {
    let c = codes();
    let tables = [
        &c.scale,
        &c.scale_rl,
        &c.coef[0],
        &c.coef[1],
        &c.vec4,
        &c.vec2,
        &c.vec1,
    ];
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    for t in tables {
        let mut probes = Vec::with_capacity(t.codes.len() * 3 + 4096);
        for &(code, _, _) in &t.codes {
            probes.push(code.wrapping_sub(1));
            probes.push(code);
            probes.push(code.wrapping_add(1));
        }
        for _ in 0..4096 {
            probes.push(noise.next() as u32);
        }
        for v in probes {
            let i = t.codes.partition_point(|entry| entry.0 <= v) - 1;
            let (_, exp_len, exp_sym) = t.codes[i];
            let data = v.to_be_bytes();
            let mut bits = Bits {
                data: &data,
                pos: 0,
                end: 32,
            };
            let got_sym = t.read(&mut bits);
            assert_eq!(
                (got_sym, bits.pos),
                (exp_sym, exp_len as usize),
                "v={v:#010x}"
            );
        }
    }
}

/// A valid 512-sample stereo frame exercising the tile header, scale
/// factors, vec4 and coefficient codes, the stereo transform and the
/// IMDCT: the decoder for it, the frame and its bits.
fn stereo_frame() -> (Decoder, Vec<u8>, usize) {
    stereo_frame_with_step(0)
}

/// [`stereo_frame`] with quantisation step `step` (dB, below 31).
fn stereo_frame_with_step(step: i32) -> (Decoder, Vec<u8>, usize) {
    let c = codes();
    let mut frame = vec![0u8; 512];
    let mut bw = 0usize;
    let put_at = |buf: &mut [u8], pos: &mut usize, bits: u32, n: u32| {
        set_bits(buf, *pos, n, bits);
        *pos += n as usize;
    };
    put_at(&mut frame, &mut bw, 0, LENGTH_BITS);
    put_at(&mut frame, &mut bw, 1, 1); // fixed
    put_at(&mut frame, &mut bw, 0, 1); // 512
    put_at(&mut frame, &mut bw, 0, 1); // post_proc_transform=false
    put_at(&mut frame, &mut bw, 0, 8); // drc
    put_at(&mut frame, &mut bw, 0, 1); // trim
    put_at(&mut frame, &mut bw, 0, 1); // ext fill
    put_at(&mut frame, &mut bw, 0, 1); // reserved
    put_at(&mut frame, &mut bw, 0, 1); // chan_xform outer
    put_at(&mut frame, &mut bw, 0, 1); // transform=true
    put_at(&mut frame, &mut bw, 1, 1); // transform_band all true
    put_at(&mut frame, &mut bw, 1, 1); // ch0 transmit_coefs
    put_at(&mut frame, &mut bw, 1, 1); // ch1 transmit_coefs
    put_at(&mut frame, &mut bw, 1, 1); // transmit_num_vec_coeffs=true
    put_at(&mut frame, &mut bw, 16, 8); // ch0 num_vec_coeffs = 64
    put_at(&mut frame, &mut bw, 16, 8); // ch1 num_vec_coeffs = 64
    put_at(&mut frame, &mut bw, step as u32 & 0x3f, 6); // quant_step delta
    put_at(&mut frame, &mut bw, 0, 3); // modifier_len=0
    put_at(&mut frame, &mut bw, 0, 1); // ch0 mod=false
    put_at(&mut frame, &mut bw, 0, 1); // ch1 mod=false
    let decoder = Decoder::new(2, 48_000);
    let bands = decoder.num_sfb[0];
    // Scale factors: 2 channels x `bands` bands, code 1 is delta=0.
    put_at(&mut frame, &mut bw, 0, 2); // ch0 sf step=1
    put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
    put_at(&mut frame, &mut bw, 0, 2); // ch1 sf step=1
    put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
    let &(c0_end, c0_end_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 1).unwrap();
    let &(c0_nz, c0_nz_len, _) = c.coef[0].codes.iter().find(|c| c.2 > 1).unwrap();
    let &(v4_nz, v4_nz_len, v4_sym) = c.vec4.codes.iter().find(|c| c.2 > 0).unwrap();
    let nz_v4: u32 = [0, 4, 8, 12]
        .into_iter()
        .filter(|sh| (v4_sym >> sh) & 0xf != 0)
        .count() as u32;
    for _ in 0..2 {
        put_at(&mut frame, &mut bw, 0, 1); // table=0
        for _ in 0..16 {
            put_at(
                &mut frame,
                &mut bw,
                v4_nz >> (32 - v4_nz_len),
                v4_nz_len as u32,
            );
            put_at(&mut frame, &mut bw, 0xA & ((1 << nz_v4) - 1), nz_v4);
        }
        for _ in 0..16 {
            put_at(
                &mut frame,
                &mut bw,
                c0_nz >> (32 - c0_nz_len),
                c0_nz_len as u32,
            );
            put_at(&mut frame, &mut bw, 1, 1);
        }
        put_at(
            &mut frame,
            &mut bw,
            c0_end >> (32 - c0_end_len),
            c0_end_len as u32,
        );
    }
    let total_bits = bw + 8;
    set_bits(&mut frame, 0, LENGTH_BITS, total_bits as u32);
    (decoder, frame, total_bits)
}

/// What a hand-built stereo frame decodes to, pinned in source: the
/// other decode tests check sizes and that noise does not panic, so a
/// wrong scale, quantiser step or stereo transform still passed them.
/// The second decode of the frame is a whole one (the first overlaps
/// silence). Its channels are compared by their energy and a few
/// samples, with room for float rounding.
#[test]
fn a_stereo_frame_decodes_to_its_pinned_samples() {
    let (mut decoder, frame, bits) = stereo_frame();
    let mut pcm = Vec::new();
    decoder.decode(&frame, bits, &mut pcm).unwrap();
    pcm.clear();
    decoder.decode(&frame, bits, &mut pcm).unwrap();
    assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
    let energy = |ch: usize| {
        pcm.iter()
            .skip(ch)
            .step_by(2)
            .map(|&s| i64::from(s).pow(2))
            .sum::<i64>()
    };
    // The two channels carry the same coefficients: the stereo transform
    // (`(l - r, l + r)`) leaves the first silent and doubles the second.
    assert_eq!(energy(0), 0);
    let (got, want) = (energy(1), 1_250_019_378i64);
    assert!(
        (got - want).abs() <= want / 1000,
        "energy {got}, pinned {want}"
    );
    for (i, want) in [
        (0, -5),
        (1, 9),
        (64, -10),
        (255, 1645),
        (256, 3816),
        (511, 12),
    ] {
        let got = pcm[2 * i + 1];
        assert!(
            (i32::from(got) - want).abs() <= 2,
            "sample {i}: {got}, pinned {want}"
        );
    }
}

/// Mono frames of `signal` (one 512-sample block each, `signal` of
/// `frames + 1` blocks): each block's MDCT over its 1024-sample sine
/// window, quantised in steps of 60 dB (1000) and written as escape
/// codes, so the decoder gives the signal back from the second frame on.
fn mono_frames(signal: &[f32], frames: usize) -> Vec<(Vec<u8>, usize)> {
    let c = codes();
    let n = FRAME_SAMPLES;
    let &(escape, escape_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 0).unwrap();
    let &(same, same_len, _) = c.scale.codes.iter().find(|c| c.2 == 0).unwrap();
    let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
    let bands = Decoder::new(1, 48_000).num_sfb[0];
    (0..frames)
        .map(|block| {
            let mut frame = vec![0u8; 4096];
            let mut bw = 0usize;
            let mut put = |bits: u32, len: u32| {
                set_bits(&mut frame, bw, len, bits);
                bw += len as usize;
            };
            put(0, LENGTH_BITS);
            put(1, 1); // fixed layout
            put(0, 1); // one 512-sample subframe
            put(0, 8); // drc
            put(0, 1); // no trim
            put(0, 1); // no fill
            put(0, 1); // reserved
            put(1, 1); // transmit coefficients
            put(1, 1); // with a vector coefficient count,
            put(0, 8); // of none
            put((60 - 90i32) as u32 & 0x3f, 6); // quantisation step 60
            put(0, 2); // scale factor step 1, every band the same
            for _ in 0..bands {
                put(same >> (32 - same_len), same_len as u32);
            }
            put(0, 1); // coefficient table 0
            let base = block * n;
            for k in 0..n {
                let x: f64 = (0..2 * n)
                    .map(|i| {
                        let t = i as f64 + 0.5 + n as f64 / 2.0;
                        -f64::from(signal[base + i])
                            * window(i)
                            * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                    })
                    .sum();
                let q = (x * 32768.0 / 1000.0).round() as i32;
                let v = q.unsigned_abs();
                put(escape >> (32 - escape_len), escape_len as u32);
                match v {
                    0..256 => put(v, 9),
                    256..65536 => {
                        put(0b10, 2);
                        put(v, 16);
                    }
                    _ => unreachable!("level {v}"),
                }
                put(0, 1); // no run
                put(u32::from(q >= 0), 1);
            }
            let bits = bw + 8;
            set_bits(&mut frame, 0, LENGTH_BITS, bits as u32);
            (frame, bits)
        })
        .collect()
}

/// A voice moved to another context goes on exactly as it would have
/// in its own. The overlap it carries is the last block's tail before
/// its window, which for loud audio (here a sine peaking at 0.9 of full
/// scale, -1 dBFS) goes past full scale: kept as 16-bit samples it was
/// clipped, and the first half frame of the next context came out
/// wrong by hundreds of steps, a click at every seam.
#[test]
fn a_loud_stream_goes_on_in_another_decoder_unchanged() {
    let blocks = 6;
    let signal: Vec<f32> = (0..(blocks + 1) * FRAME_SAMPLES)
        .map(|i| (i as f32 * 2.0 * std::f32::consts::PI / 1000.0).sin() * 0.9)
        .collect();
    let frames = mono_frames(&signal, blocks);
    let mut whole = Decoder::new(1, 48_000);
    let mut pcm = Vec::new();
    for (frame, bits) in &frames[..3] {
        whole.decode(frame, *bits, &mut pcm).unwrap();
    }
    // The stream is decoded right and is not clipped.
    for (i, &s) in pcm.iter().enumerate().skip(FRAME_SAMPLES) {
        let want = signal[i] * 32768.0;
        assert!(
            (f32::from(s) - want).abs() < 64.0,
            "sample {i}: {s}, want {want}"
        );
    }
    let tail = whole.ch[0].out[..FRAME_SAMPLES / 2]
        .iter()
        .fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        tail > 1.0,
        "the carried tail peaks at {tail}, within full scale"
    );

    let mut next = Decoder::new(1, 48_000);
    assert!(next.resume(&whole.carry()));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (frame, bits) in &frames[3..] {
        whole.decode(frame, *bits, &mut a).unwrap();
        next.decode(frame, *bits, &mut b).unwrap();
    }
    assert!(a.iter().all(|&s| s.unsigned_abs() < 32767), "not clipped");
    let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    assert_eq!(worst, 0, "the resumed decoder is off by up to {worst}");
}

/// Baseline/comparison benchmark for XMA frame extraction, VLC lookups,
/// and valid stereo frame decoding:
/// `cargo test --release -p luna-formats xma_throughput -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn xma_throughput() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let (stream, written) = noise_stream(&mut noise, 64, 0);
    let first_at = HEADER_BITS + packet(&stream, 0).unwrap().first_frame_bit as usize;
    let rounds = 400;
    let mut best_walk = f64::MAX;
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            let mut at = Some(first_at);
            let mut n = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&stream, bit)) {
                std::hint::black_box(frame.data.len());
                n += 1;
                at = frame.next;
            }
            assert_eq!(n, written);
        }
        best_walk =
            best_walk.min(started.elapsed().as_secs_f64() * 1e9 / (rounds * written) as f64);
    }

    // VLC hot loop benchmark over pseudo-random 32-bit prefixes across all 7 tables.
    let c = codes();
    let tables = [
        &c.scale,
        &c.scale_rl,
        &c.coef[0],
        &c.coef[1],
        &c.vec4,
        &c.vec2,
        &c.vec1,
    ];
    let vlc_buf = noise.bytes(4096, 0);
    let vlc_iters = 50_000;
    let mut best_vlc = f64::MAX;
    for _ in 0..5 {
        let mut sum = 0i64;
        let started = std::time::Instant::now();
        for step in 0..vlc_iters {
            let mut b = Bits {
                data: &vlc_buf,
                pos: (step * 17) % ((vlc_buf.len() - 8) * 8),
                end: vlc_buf.len() * 8,
            };
            for t in tables {
                sum = sum.wrapping_add(i64::from(t.read(&mut b)));
            }
        }
        std::hint::black_box(sum);
        best_vlc =
            best_vlc.min(started.elapsed().as_secs_f64() * 1e9 / (vlc_iters * tables.len()) as f64);
    }

    let (mut decoder, frame, total_bits) = stereo_frame();
    let mut pcm = Vec::with_capacity(FRAME_SAMPLES * 2);
    decoder.decode(&frame, total_bits, &mut pcm).unwrap();

    let decode_rounds = 10_000;
    let mut best_dec = f64::MAX;
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..decode_rounds {
            pcm.clear();
            let _ = decoder.decode(std::hint::black_box(&frame), total_bits, &mut pcm);
            std::hint::black_box(&pcm);
        }
        best_dec = best_dec.min(started.elapsed().as_secs_f64() * 1e9 / decode_rounds as f64);
    }
    println!(
        "xma: read_frame {best_walk:.1} ns/frame | vlc {best_vlc:.2} ns/sym | decode {best_dec:.0} ns/frame"
    );
}

/// Windowed MDCT blocks of a signal, put back together the way the
/// decoder does (half IMDCT, then window and overlap), give the signal.
#[test]
fn imdct_and_window_reconstruct_a_signal() {
    let n = 256;
    let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    // The 2n-sample sine window; its rising half is `sine_window(n)`.
    let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
    let mut out = vec![0f32; n * 7];
    for block in 0..5 {
        let base = block * n;
        let coeffs: Vec<f32> = (0..n)
            .map(|k| {
                (0..2 * n)
                    .map(|i| {
                        let t = i as f64 + 0.5 + n as f64 / 2.0;
                        // FFmpeg's forward MDCT pairs with its inverse
                        // by sign.
                        -signal[base + i] as f64
                            * window(i)
                            * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        // The half output is the middle of the 2n window.
        let at = base + n / 2;
        imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
        if block > 0 {
            window_overlap(&mut out[at - n / 2..at + n / 2], &sine_window(n));
        }
    }
    for i in n..5 * n {
        assert!(
            (out[i] - signal[i]).abs() < 1e-3,
            "{i}: {} vs {}",
            out[i],
            signal[i]
        );
    }
}

#[test]
fn packet_rejects_out_of_range_indices_and_partial_headers() {
    assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
    assert!(packet(&[0; 3], 0).is_none());
}

#[test]
fn payload_bytes_match_bit_reads_at_packet_edges() {
    let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
    data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
    data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
    for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
        for pos in edge - 8..=edge {
            let mut bytes = Cursor { data: &data, pos };
            let mut bits = Cursor { data: &data, pos };
            let expected = bits.bits(8).map(|v| v as u8);
            assert_eq!(bytes.byte(), expected, "bit {pos}");
            if expected.is_some() {
                assert_eq!(bytes.pos, bits.pos);
            }
        }
    }
}

#[test]
fn packet_headers_and_frame_walk() {
    // Two packets: frame A (100 bits) and B (16300 bits, crossing into
    // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
    // padding.
    let mut data = vec![0xffu8; 2 * PACKET_BYTES];
    let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
    let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
    let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
        for i in 0..width as usize {
            let bit = (value >> (width as usize - 1 - i)) & 1;
            let p = at + i;
            data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    };
    for &(at, v, w) in &bits {
        put(&mut data, at, v, w);
    }
    put(&mut data, 32, 100, 15);
    put(&mut data, 132, 16300, 15);
    let c_start = PACKET_BITS + 32 + 48;
    put(&mut data, c_start, 60, 15);
    let a = read_frame(&data, 32).unwrap();
    assert_eq!((a.bits, a.next), (100, Some(132)));
    let b = read_frame(&data, 132).unwrap();
    assert_eq!((b.bits, b.next), (16300, Some(c_start)));
    // Its last bits come from after packet 1's header.
    assert_eq!(b.data.len(), 16300usize.div_ceil(8));
    assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
    let c = read_frame(&data, c_start).unwrap();
    assert_eq!(c.bits, 60);
    // C was packet 1's only frame: the next would be in packet 2.
    assert_eq!(c.next, None);
}

/// Deterministic noise: xorshift64, as in BCPack's noise test.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
    /// mostly ones (2), which take other paths through a frame.
    fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                let r = self.next();
                let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                match density {
                    0 => a,
                    1 => a & b & c,
                    _ => a | b | c,
                }
            })
            .collect()
    }
}

/// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
    for i in 0..n as usize {
        let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
        data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
    }
}

/// `packets` packets of one stream: back-to-back frames of noise after
/// their length fields, 300 to 4299 bits long (so every packet but the
/// last has a frame start, and at most 55 do), then padding of ones.
/// The headers count the frames that begin in each packet. Also gives
/// the number of frames.
fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
    const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
    let mut data = noise.bytes(packets * PACKET_BYTES, density);
    // Where payload bit `q` of the stream is in the buffer.
    let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
    let mut headers = vec![(0u32, 0u32); packets];
    let (mut q, mut frames) = (0, 0);
    loop {
        let len = 300 + noise.below(4000);
        if q + len > packets * PAYLOAD {
            break;
        }
        let header = &mut headers[q / PAYLOAD];
        if header.0 == 0 {
            header.1 = (q % PAYLOAD) as u32;
        }
        header.0 += 1;
        for i in 0..LENGTH_BITS {
            let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
            set_bits(&mut data, at(q + i as usize), 1, bit);
        }
        q += len;
        frames += 1;
    }
    for padding in q..packets * PAYLOAD {
        set_bits(&mut data, at(padding), 1, 1);
    }
    for (p, &(count, first)) in headers.iter().enumerate() {
        set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
    }
    (data, frames)
}

/// Packets of noise, streams of frames of noise, and such streams with
/// headers and bits damaged: walking the frames from the first packet
/// and decoding each, mono and stereo, gives a frame of samples per
/// frame and ends within the frames the buffer can hold (each is over
/// 15 bits and the walk only moves on).
#[test]
fn noise_packets_walk_and_decode() {
    let mut noise = Noise(0x2545_f491_4f6c_dd1d);
    for round in 0..60 {
        let packets = 1 + round % 4;
        let density = [0, 0, 1, 2][round / 3 % 4];
        let (mut data, written) = match round % 3 {
            0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
            _ => noise_stream(&mut noise, packets, density),
        };
        if round % 3 == 2 {
            for _ in 0..1 + noise.below(3) {
                let p = noise.below(packets);
                set_bits(&mut data, p * PACKET_BITS, 32, noise.next() as u32);
            }
            for _ in 0..noise.below(16) {
                let bit = noise.below(data.len() * 8);
                data[bit / 8] ^= 0x80 >> (bit % 8);
            }
        }
        let budget = data.len() * 8 / 16;
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let per_frame = FRAME_SAMPLES * channels;
            let (mut pcm, mut frames) = (Vec::new(), 0);
            let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                frames += 1;
                let moves_on = frame.next.is_none_or(|next| next > frame.start);
                assert!(frames <= budget && moves_on, "round {round}");
                let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                at = frame.next;
            }
            if round % 3 == 1 {
                // A clean stream: every frame is walked.
                assert_eq!(frames, written, "round {round}");
            }
            decoder.flush(&mut pcm);
            assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
        }
    }
}

/// Frames of noise, mono and stereo at each sample rate, with bit
/// counts up to the end of the data: every decode gives one frame of
/// samples, whether the frame decodes or not.
#[test]
fn noise_frames_decode_to_a_frame_of_samples() {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    for channels in [1, 2] {
        for rate in [24_000, 32_000, 44_100, 48_000] {
            let mut decoder = Decoder::new(channels, rate);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                let bits = match round % 2 {
                    0 => data.len() * 8,
                    _ => noise.below(data.len() * 8 + 1),
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, {rate} Hz, round {round}"
                );
                if round % 16 == 15 {
                    decoder.reset();
                }
            }
            pcm.clear();
            decoder.flush(&mut pcm);
            assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
        }
    }
}

/// Bit counts past the end of a frame's data, up to `usize::MAX`: the
/// decoding ends, with a frame of samples. A stereo tile header that ran
/// out of data used to loop on the zeros past it for good (found by
/// this test).
#[test]
fn noise_frames_with_bit_counts_past_the_data() {
    let mut noise = Noise(0xd1b5_4a32_d192_ed03);
    for channels in [1, 2] {
        let mut decoder = Decoder::new(channels, 48_000);
        let mut pcm = Vec::new();
        for round in 0..48 {
            let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
            let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
            let bits = match round % 3 {
                0 => data.len() * 8 + 1 + noise.below(1 << 16),
                1 => usize::MAX / 2 + noise.below(1 << 20),
                _ => usize::MAX,
            };
            pcm.clear();
            let _ = decoder.decode(&data, bits, &mut pcm);
            assert_eq!(
                pcm.len(),
                FRAME_SAMPLES * channels,
                "{channels} channels, round {round}"
            );
        }
    }
}

/// `read_frame` from any bit of a buffer of noise and past it, and
/// `packet` at any index: a frame read stays inside its limits.
#[test]
fn noise_offsets_read_a_frame_or_nothing() {
    let mut noise = Noise(0x6a09_e667_f3bc_c908);
    for round in 0..24 {
        let packets = 1 + round % 3;
        let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
        let all = data.len() * 8;
        let edges = [
            0,
            1,
            HEADER_BITS - 1,
            HEADER_BITS,
            PACKET_BITS - LENGTH_BITS as usize,
            PACKET_BITS - 1,
            PACKET_BITS,
            all - 1,
            all,
            all + 1,
            usize::MAX / 2,
            usize::MAX - PACKET_BITS + 1,
            usize::MAX,
        ];
        let mut starts = edges.to_vec();
        starts.extend((0..32).map(|_| noise.below(all)));
        for start in starts {
            if let Some(frame) = read_frame(&data, start) {
                let lengths = LENGTH_BITS as usize + 1..0x7fff;
                assert!(lengths.contains(&frame.bits), "start {start}");
                assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                if let Some(next) = frame.next {
                    assert!(next > start && next / 8 < data.len(), "start {start}");
                }
            }
        }
        let far = usize::MAX / PACKET_BYTES;
        for index in [0, packets - 1, packets, far, usize::MAX] {
            assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
        }
    }
}

/// Walks and decodes saved input buffers (`LARP_XMA_STREAMS=<dir>` of
/// `*.xma` files with their `*.ctx` context words, made outside the
/// repository): the frames walked from the first packet must be the
/// frames the packet headers count, and every frame must decode.
#[test]
#[ignore = "needs streams outside the repository"]
fn walks_saved_streams() {
    let dir = std::env::var("LARP_XMA_STREAMS").unwrap();
    let mut bad = 0;
    let mut streams = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "xma") {
            continue;
        }
        streams += 1;
        let data = std::fs::read(&path).unwrap();
        let counted: u32 = (0..data.len() / PACKET_BYTES)
            .map(|i| packet(&data, i).unwrap().frames)
            .sum();
        // Context word 1: sample rate in bits 27-28, stereo in bit 29.
        let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
        let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
        let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
        let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
        let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
        let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
        while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
            pcm.clear();
            errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
            peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
            walked += 1;
            at = frame.next;
        }
        println!(
            "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
            path.display(),
            data.len() / PACKET_BYTES
        );
        bad += u32::from(walked != counted || errors > 0);
    }
    assert!(streams > 0, "LARP_XMA_STREAMS contains no .xma files");
    assert_eq!(bad, 0);
}

/// Decodes a stream's packets and compares with a reference decode of
/// the same file (16-bit PCM): `LARP_XMA_REFERENCE=<dir>` holding
/// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
/// outside the repository).
#[test]
#[ignore = "needs reference files outside the repository"]
fn matches_a_reference_decoder() {
    let dir = std::path::PathBuf::from(std::env::var("LARP_XMA_REFERENCE").unwrap());
    for (name, channels) in [("mono", 1), ("stereo", 2)] {
        let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
        let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect();
        let mut decoder = Decoder::new(channels, 48_000);
        let mut pcm = Vec::new();
        let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
        let mut errors = 0;
        while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
            errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
            at = frame.next;
        }
        // Find the decoder delay, then measure the error.
        let best = (0..2048 / channels)
            .map(|d| {
                let n = reference.len().min(pcm.len() - d * channels);
                let e: f64 = (0..n)
                    .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                    .sum();
                (e, d, n)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
        let snr = 10.0 * (signal / best.0.max(1.0)).log10();
        println!(
            "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
            pcm.len() / channels,
            best.1
        );
        assert!(errors == 0 && snr > 40.0);
    }
}

#[test]
fn read_frame_into_reuses_buffer_and_matches_read_frame() {
    let mut data = vec![0u8; 2 * PACKET_BYTES];
    // Two packets with header frames=2, first_frame_bit=0, skip=0.
    data[0..4].copy_from_slice(&(2u32 << 26).to_be_bytes());
    data[PACKET_BYTES..PACKET_BYTES + 4].copy_from_slice(&(1u32 << 26).to_be_bytes());
    // Write two simple frames in packet 0 at bit 32 (40 bits) and bit 72 (48 bits).
    let write_len = |buf: &mut [u8], bit_pos: usize, len: u16| {
        for b in 0..15 {
            let bit = ((len >> (14 - b)) & 1) as u8;
            let p = bit_pos + b;
            buf[p / 8] |= bit << (7 - (p % 8));
        }
    };
    write_len(&mut data, 32, 40);
    data[6] = 0xAB;
    write_len(&mut data, 72, 48);
    data[12] = 0xCD;
    let mut scratch = Vec::new();
    let m0 = read_frame_into(&data, 32, &mut scratch).unwrap();
    let f0 = read_frame(&data, 32).unwrap();
    assert_eq!((m0.bits, m0.start, m0.next), (f0.bits, f0.start, f0.next));
    assert_eq!(scratch, f0.data);
    let cap = scratch.capacity();
    let m1 = read_frame_into(&data, m0.next.unwrap(), &mut scratch).unwrap();
    let f1 = read_frame(&data, f0.next.unwrap()).unwrap();
    assert_eq!((m1.bits, m1.start, m1.next), (f1.bits, f1.start, f1.next));
    assert_eq!(scratch, f1.data);
    assert_eq!(scratch.capacity(), cap);
}

#[test]
fn read_frame_into_reserves_need_before_reading_bytes() {
    // Truncated buffer with a valid 512-bit (64-byte) frame header at bit 32:
    // byte reading fails before pushing all 64 bytes, so `scratch.capacity() >= 64`
    // proves `read_frame_into` reserved `need` up front rather than `need - cap`.
    let mut truncated = vec![0u8; 8];
    put_bits(&mut truncated, HEADER_BITS, LENGTH_BITS, 512);
    let need = 512usize.div_ceil(8);
    let mut scratch = vec![0x5Au8; 40];
    let cap = scratch.capacity();
    assert!(cap > 0 && cap < need && need - cap < cap);
    assert!(read_frame_into(&truncated, HEADER_BITS, &mut scratch).is_none());
    assert!(scratch.is_empty());
    assert!(scratch.capacity() >= need);

    // Verify a valid 512-bit (64-byte) frame starting from cap=40 < need=64.
    let mut data = vec![0u8; PACKET_BYTES];
    put_bits(&mut data, 0, 32, 1 << 26);
    put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 512);
    data[6..68].fill(0x5A);
    let mut scratch = Vec::with_capacity(40);
    let cap = scratch.capacity();
    assert!(cap > 0 && cap < need && need - cap < cap);
    let meta = read_frame_into(&data, HEADER_BITS, &mut scratch).unwrap();
    let frame = read_frame(&data, HEADER_BITS).unwrap();
    assert_eq!(
        (meta.bits, meta.start, meta.next),
        (frame.bits, frame.start, frame.next)
    );
    assert_eq!(scratch, frame.data);
    assert!(scratch.capacity() >= need);
}

#[test]
fn bad_frame_in_later_subframe_outputs_silence() {
    let c = codes();
    let mut frame = vec![0u8; 64];
    let mut bw = 0usize;
    let put_at = |buf: &mut [u8], pos: &mut usize, bits: u32, n: u32| {
        set_bits(buf, *pos, n, bits);
        *pos += n as usize;
    };
    put_at(&mut frame, &mut bw, 0, LENGTH_BITS);
    put_at(&mut frame, &mut bw, 1, 1); // fixed
    put_at(&mut frame, &mut bw, 1, 1);
    put_at(&mut frame, &mut bw, 0, 1); // subframe 0 = 256 samples
    put_at(&mut frame, &mut bw, 1, 1);
    put_at(&mut frame, &mut bw, 0, 1); // subframe 1 = 256 samples
    put_at(&mut frame, &mut bw, 0, 8); // drc
    put_at(&mut frame, &mut bw, 0, 1); // trim
    // Subframe 0: valid 256-sample subframe with a non-zero coefficient so
    // `window_overlap` writes non-zero samples into `ch[0].out[..FRAME_SAMPLES / 2]`.
    put_at(&mut frame, &mut bw, 0, 1); // ext fill
    put_at(&mut frame, &mut bw, 0, 1); // reserved = 0
    put_at(&mut frame, &mut bw, 1, 1); // transmit_coefs = true
    put_at(&mut frame, &mut bw, 1, 1); // transmit_num_vec_coeffs = true
    let vec_bits = log2(256usize.div_ceil(4)) + 1;
    put_at(&mut frame, &mut bw, 0, vec_bits); // num_vec_coeffs = 0
    put_at(&mut frame, &mut bw, 20, 6); // quant_step delta = +20
    let mut dec = Decoder::new(1, 48_000);
    let bands = dec.num_sfb[1];
    put_at(&mut frame, &mut bw, 0, 2); // sf step = 1
    put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32); // all deltas = 0
    let &(c0_nz, c0_nz_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 2).unwrap();
    let &(c0_end, c0_end_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 1).unwrap();
    put_at(&mut frame, &mut bw, 0, 1); // table = 0
    put_at(
        &mut frame,
        &mut bw,
        c0_nz >> (32 - c0_nz_len),
        c0_nz_len as u32,
    );
    put_at(&mut frame, &mut bw, 1, 1); // positive sign
    put_at(
        &mut frame,
        &mut bw,
        c0_end >> (32 - c0_end_len),
        c0_end_len as u32,
    );
    // Subframe 1: fail on the reserved bit after subframe 0 already ran.
    put_at(&mut frame, &mut bw, 0, 1); // ext fill
    put_at(&mut frame, &mut bw, 1, 1); // reserved = 1 -> Err("reserved bit")
    let total_bits = bw + 8;
    set_bits(&mut frame, 0, LENGTH_BITS, total_bits as u32);

    let mut out = Vec::new();
    assert!(dec.decode(&frame, total_bits, &mut out).is_err());
    assert_eq!((dec.ch[0].cur_subframe, dec.ch[0].prev_block_len), (1, 256));
    assert_eq!(out.len(), FRAME_SAMPLES);
    assert!(out.iter().all(|&s| s == 0));

    out.clear();
    dec.flush(&mut out);
    assert_eq!(out.len(), FRAME_SAMPLES / 2);
    assert!(out.iter().all(|&s| s == 0));

    // Even with non-zero prior overlap, a failing frame clears the whole channel output.
    let mut dec = Decoder::new(1, 48_000);
    dec.ch[0].out[..FRAME_SAMPLES / 2].fill(0.25);
    out.clear();
    assert!(dec.decode(&frame, total_bits, &mut out).is_err());
    assert_eq!(out.len(), FRAME_SAMPLES);
    assert!(out.iter().all(|&s| s == 0));
}

#[test]
fn resume_rejects_invalid_block_len_without_clobbering_state() {
    let mut dec = Decoder::new(2, 48_000);
    let initial = Carry {
        block_len: [128, 256],
        samples: (0..FRAME_SAMPLES)
            .map(|i| (i % 100) as f32 / 100.0)
            .collect(),
    };
    assert!(dec.resume(&initial));
    let before = dec.carry();

    let bad = Carry {
        block_len: [256, 100],
        samples: vec![0.125; FRAME_SAMPLES],
    };
    assert!(!dec.resume(&bad));
    assert_eq!(dec.carry(), before);
}

#[test]
fn next_frame_stops_on_end_sentinel_before_start() {
    let mut data = vec![0u8; 2 * PACKET_BYTES];
    data[0..4].copy_from_slice(&(3u32 << 26).to_be_bytes());
    data[PACKET_BYTES..PACKET_BYTES + 4].copy_from_slice(&(1u32 << 26).to_be_bytes());
    put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 0x7fff);
    put_bits(&mut data, HEADER_BITS + 64, LENGTH_BITS, 40);

    assert_eq!(next_frame(&data, HEADER_BITS + 64, HEADER_BITS + 104), None);
    assert_eq!(read_frame(&data, HEADER_BITS + 64).unwrap().next, None);
}

#[test]
fn resume_rejects_non_finite_samples_without_clobbering_state() {
    let mut dec = Decoder::new(1, 48_000);
    let valid = Carry {
        block_len: [128, 128],
        samples: vec![0.125; FRAME_SAMPLES / 2],
    };
    assert!(dec.resume(&valid));
    let before = dec.carry();

    let mut bad = valid;
    bad.samples[0] = f32::NAN;
    assert!(!dec.resume(&bad));
    assert_eq!(dec.carry(), before);

    bad.samples[0] = f32::INFINITY;
    assert!(!dec.resume(&bad));
    assert_eq!(dec.carry(), before);
}
