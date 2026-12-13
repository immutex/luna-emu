//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. A convolution block runs on one of our own threads (the same
//! thread for every block of a stream, so its blocks run in order;
//! `LARP_AUDIO_ASYNC=0` runs it on the title's thread when submitted), and
//! completes there; other blocks complete when submitted.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution ([`convolution`]) with a 1024-point
//! real-to-complex and complex-to-real FFT ([`fft`]). Unsupported stream kinds,
//! channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use luna_core::LockOrPoison as _;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, OnceLock};

mod convolution;
mod fft;

use convolution::ConvolutionState;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;

/// The `LARP_DSP_REVERB` switch's name, so its test names what it reads.
const DSP_REVERB_ENV: &str = "DSP_REVERB";

/// Whether the CPU convolution reverb is enabled. Read once so the audio
/// command path does not query the process environment for every block.
fn reverb_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = luna_core::config::parse_bool_default_on(
            luna_core::config::env_var_result(DSP_REVERB_ENV)
                .ok()
                .as_deref(),
        );
        if !enabled {
            tracing::info!("audio DSP: CPU convolution reverb disabled; passing dry input through");
        }
        enabled
    })
}

/// The per-sample gain step of a block's ramp from `gains[0]` to
/// `gains[1]`, computed once per block by each caller.
pub(super) fn gain_step(gains: [f32; 2]) -> f32 {
    (gains[1] - gains[0]) / (BLOCK_SIZE as f32)
}

/// The gain at sample `i` of a ramp: `start + step * i`.
pub(super) fn gain_at(start: f32, step: f32, i: usize) -> f32 {
    start + step * i as f32
}

/// Dry bypass for a convolution stream, preserving the DSP command's gain ramp.
fn dry_passthrough(input: &[f32], output: &mut [f32], gains: [f32; 2]) {
    let step = gain_step(gains);
    for i in 0..BLOCK_SIZE {
        output[i] = input[i] * gain_at(gains[0], step, i);
    }
}

pub struct Dsp {
    max_streams: u32,
    /// The limits `XDspConnectWithMaximumStreamLimit` was given:
    /// seconds of impulse response, channels a stream may have, and
    /// the title memory's length.
    ir_seconds: u32,
    max_channels: u32,
    base_length: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    /// Written by whichever thread completes a block, read by the title.
    status: Box<UnsafeCell<Status>>,
    /// Which of our threads runs this stream's blocks.
    id: u32,
    /// Convolved on our threads (`LARP_AUDIO_ASYNC`); tests switch it per stream.
    asynchronous: bool,
    /// Blocks submitted and not yet completed: deactivating waits for them.
    in_flight: AtomicU32,
    convolution: Mutex<Option<ConvolutionState>>,
    /// Input blocks to copy into (the title may reuse its input buffer).
    spare: Mutex<Vec<Vec<f32>>>,
}

/// Blocks submitted while the stream's block before was still running.
static LATE: AtomicU64 = AtomicU64::new(0);

/// `LARP_AUDIO_ASYNC` (default on), as the one switch in `audio` reads it.
fn asynchronous() -> bool {
    super::audio::asynchronous()
}

/// Threads of ours for it (2).
fn threads() -> usize {
    2
}

struct Job {
    stream: *const Stream,
    /// The input copied (on our threads), or else the title's own.
    input: Option<Vec<f32>>,
    title_input: *const f32,
    gains: [f32; 2],
    output: *mut f32,
    ticket: u32,
}

// SAFETY: the stream outlives its blocks (deactivation waits), and `output`
// is the title's buffer for this block.
unsafe impl Send for Job {}

fn workers() -> &'static [Sender<Job>] {
    static WORKERS: OnceLock<Vec<Sender<Job>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        super::audio::spawn_workers(threads(), "larp-dsp", std::sync::Arc::new(run) as _)
    })
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    let dsp = Box::new(Dsp {
        max_streams,
        ir_seconds,
        max_channels,
        base_length,
        active: Mutex::new(0),
    });
    tracing::debug!(
        base_length = dsp.base_length,
        ir_seconds = dsp.ir_seconds,
        max_streams = dsp.max_streams,
        max_channels = dsp.max_channels,
        "audio DSP: connected"
    );
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    // The connection's channel limit, stored at connect, binds here.
    // SAFETY: checked non-null above; a connection we made.
    if channels > unsafe { &*dsp }.max_channels {
        return E_INVALIDARG;
    }
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock_or_poison();
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    static IDS: AtomicU32 = AtomicU32::new(0);
    let convolution = ConvolutionState::from_desc(desc);
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        })),
        id: IDS.fetch_add(1, Ordering::Relaxed),
        asynchronous: convolution.is_some() && asynchronous(),
        in_flight: AtomicU32::new(0),
        convolution: Mutex::new(convolution),
        spare: Mutex::new(Vec::new()),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(new.status.get().cast_const());
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // Blocks still running use the stream: wait for them.
    // SAFETY: made by `XDspActivate`, not yet deactivated.
    let in_flight = unsafe { &(*stream).in_flight };
    if !super::audio::wait_in_flight(
        in_flight,
        "audio DSP: a stream's blocks still running after 5 s; the stream is left in place",
    ) {
        return S_OK;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock_or_poison() -= 1;
    S_OK
}

/// Takes one block: mono 1024-sample convolution runs on our threads (or
/// here, `LARP_AUDIO_ASYNC=0`) and publishes its completion there; other modes
/// write silence and complete at once.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (s, command) = unsafe { (&*stream, &*command) };
    let status = s.status.get();
    // SAFETY: only the submitting thread writes `submitted`.
    let next = unsafe { std::ptr::read_volatile(&raw const (*status).submitted) }.wrapping_add(1);
    // The input is copied now: the title may reuse its buffer (or it may be
    // the output) once this returns.
    let input =
        (s.asynchronous && !command.output.is_null() && !command.input.is_null()).then(|| {
            // SAFETY: a convolution stream's input is one `BLOCK_SIZE` block.
            let raw = unsafe { std::slice::from_raw_parts(command.input, BLOCK_SIZE) };
            let mut block = s.spare.lock_or_poison().pop().unwrap_or_default();
            block.clear();
            block.extend_from_slice(raw);
            block
        });
    let job = Job {
        stream: s,
        input,
        title_input: command.input,
        gains: command.gains,
        output: command.output,
        ticket: next,
    };
    // SAFETY: the status block is read by title code on other threads.
    unsafe { std::ptr::write_volatile(&raw mut (*status).submitted, next) };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    if s.asynchronous {
        if s.in_flight.fetch_add(1, Ordering::AcqRel) != 0 {
            let late = LATE.fetch_add(1, Ordering::Relaxed);
            if late < 5 {
                tracing::warn!(
                    ticket = next,
                    "audio DSP: a block submitted while the stream's one before still runs on our threads (the title sees it late)"
                );
            }
        }
        let workers = workers();
        if workers.is_empty() {
            // No pool: run here, in this stream's order, as a send would.
            run(job);
        } else if let Err(back) = workers[s.id as usize % workers.len()].send(job) {
            run(back.0);
        }
    } else {
        run(job);
    }
    S_OK
}

/// Runs one block and publishes its completion.
fn run(job: Job) {
    let Job {
        stream,
        input,
        title_input,
        gains,
        output,
        ticket,
    } = job;
    // SAFETY: the stream outlives its blocks (deactivation waits).
    let s = unsafe { &*stream };
    if !output.is_null() {
        let mut convolution = s.convolution.lock_or_poison();
        let given = match input.as_deref() {
            Some(copied) => Some(copied),
            // SAFETY: on the title's thread, its input block, still in place.
            None if !title_input.is_null() && convolution.is_some() => {
                Some(unsafe { std::slice::from_raw_parts(title_input, BLOCK_SIZE) })
            }
            None => None,
        };
        match (convolution.as_mut(), given) {
            (Some(conv), Some(input)) => {
                // SAFETY: mono 1024-sample convolution stream; the title's
                // output holds one `BLOCK_SIZE` block.
                let output = unsafe { std::slice::from_raw_parts_mut(output, BLOCK_SIZE) };
                if reverb_enabled() {
                    conv.process(input, output, gains);
                } else {
                    dry_passthrough(input, output, gains);
                }
            }
            _ => {
                let samples = (s.frames * s.channels) as usize;
                // SAFETY: the title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, samples) };
            }
        }
    }
    if let Some(block) = input {
        s.spare.lock_or_poison().push(block);
    }
    let status = s.status.get();
    // SAFETY: the status block is read by title code on other threads; the
    // release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&raw mut (*status).result, S_OK);
        fence(Ordering::Release);
        std::ptr::write_volatile(&raw mut (*status).completed, ticket);
    }
    if s.asynchronous {
        s.in_flight.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
pub(super) fn test_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    StreamDesc {
        kind,
        options: 0,
        frames,
        channels,
        ir_floats: ir.len() as u32,
        ir: if ir.is_empty() {
            std::ptr::null()
        } else {
            ir.as_ptr()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::fft::FFT_SIZE;
    use super::*;

    #[test]
    fn reverb_switch_defaults_on_and_accepts_off_values() {
        assert_eq!(DSP_REVERB_ENV, "DSP_REVERB");
        assert!(luna_core::config::parse_bool_default_on(None));
        assert!(luna_core::config::parse_bool_default_on(Some("1")));
        assert!(luna_core::config::parse_bool_default_on(Some("true")));
        assert!(!luna_core::config::parse_bool_default_on(Some("0")));
        assert!(!luna_core::config::parse_bool_default_on(Some("off")));
        assert!(!luna_core::config::parse_bool_default_on(Some(" false ")));
    }

    #[test]
    fn dry_bypass_preserves_input_and_gain_ramp() {
        let input = vec![1.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];
        dry_passthrough(&input, &mut output, [0.25, 0.75]);
        assert!((output[0] - 0.25).abs() < 1e-6);
        assert!((output[BLOCK_SIZE - 1] - (0.25 + 0.5 * 1023.0 / 1024.0)).abs() < 1e-6);
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        let dummy_ir = vec![1.0f32; FFT_SIZE];
        for (kind, frames, channels, ir) in [
            (CONVOLUTION, BLOCK_SIZE as u32, 2, &[][..]),
            (CONVOLUTION, 0x200, 1, dummy_ir.as_slice()),
            (2, BLOCK_SIZE as u32, 1, &[][..]),
        ] {
            let desc = test_desc(kind, frames, channels, ir);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = (frames * channels) as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples + 16];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output[..samples].iter().all(|&s| s == 0.0));
            assert!(output[samples..].iter().all(|&s| s == 1.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted, 1);
            assert_eq!(status.completed, 1);
            assert_eq!(status.result, S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn active_mono_convolution_runs_through_submit_command() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                4,
                2,
                &mut dsp,
            ),
            S_OK
        );

        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];
        let cmd = Command {
            gains: [0.25, 0.75],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(ticket, 1);

        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        let status = unsafe { &*status_ptr };
        assert_eq!(
            (status.submitted, status.completed, status.result),
            (1, 1, S_OK)
        );

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected = 2.0
                * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                * 0.0009765625
                * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: {sample} vs {expected}"
            );
        }

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// On our threads a stream convolves to the same samples as at once.
    #[test]
    fn convolves_on_our_threads_as_at_once() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                8,
                2,
                &mut dsp
            ),
            S_OK
        );
        // Eight partitions of a decaying, noisy response.
        let ir: Vec<f32> = (0..8 * FFT_SIZE)
            .map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * (-(i as f32) / 4000.0).exp())
            .collect();
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let blocks = 40;
        let mut outputs = Vec::new();
        for on_threads in [false, true] {
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            // SAFETY: just activated, nothing submitted.
            unsafe { (*stream).asynchronous = on_threads };
            assert!(
                unsafe { &(*stream).convolution }.lock().unwrap().is_some(),
                "not convolved"
            );
            let mut all = Vec::new();
            for b in 0..blocks {
                // The output over the input, as the title can pass it.
                let mut block: Vec<f32> = (0..BLOCK_SIZE)
                    .map(|i| {
                        (((i + 13 * b) * 7919 % 211) as f32 / 211.0 - 0.5)
                            * if b % 9 == 4 { 0.0 } else { 1.0 }
                    })
                    .collect();
                let command = Command {
                    gains: [(b % 3) as f32 / 2.0, ((b + 1) % 3) as f32 / 2.0],
                    input: block.as_ptr(),
                    output: block.as_mut_ptr(),
                    reserved: 0,
                };
                let mut ticket = 0;
                assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
                assert_eq!(ticket, b as u32 + 1);
                let since = std::time::Instant::now();
                // SAFETY: the stream's live status block.
                while unsafe { std::ptr::read_volatile(&raw const (*status).completed) } != ticket {
                    assert!(since.elapsed().as_secs() < 10, "block {b} never completed");
                    std::thread::yield_now();
                }
                fence(Ordering::Acquire);
                all.extend_from_slice(&block);
            }
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert!(all.iter().any(|v| v.abs() > 1e-4), "silent");
            outputs.push(all);
        }
        assert!(
            outputs[0]
                .iter()
                .map(|v| v.to_bits())
                .eq(outputs[1].iter().map(|v| v.to_bits())),
            "differs on our threads"
        );
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// Depth > 1 on our threads: three blocks submitted back to back
    /// (the title reuses its input buffer at once, mutating it after
    /// each submit) complete in order, bit-equal to the synchronous
    /// reference, with `completed == 3`.
    #[test]
    fn back_to_back_blocks_complete_in_order_bit_equal_to_sync() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), 0x10_0000, 24, 8, 2, &mut dsp),
            S_OK
        );
        let ir: Vec<f32> = (0..4 * FFT_SIZE)
            .map(|i| ((i * 53 % 89) as f32 / 89.0 - 0.5) * (-(i as f32) / 3000.0).exp())
            .collect();
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let gains = [[0.2, 0.4], [0.9, 0.3], [0.0, 1.0]];
        let inputs: Vec<Vec<f32>> = (0..3)
            .map(|b| {
                (0..BLOCK_SIZE)
                    .map(|i| ((i + 31 * b) * 104729 % 197) as f32 / 197.0 - 0.5)
                    .collect()
            })
            .collect();

        // The synchronous reference, on its own stream.
        let (mut ref_status, mut ref_stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut ref_status, &mut ref_stream), S_OK);
        let mut reference = Vec::new();
        for (b, input) in inputs.iter().enumerate() {
            let mut output = vec![0.0f32; BLOCK_SIZE];
            let command = Command {
                gains: gains[b],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0;
            assert_eq!(XDspSubmitCommand(ref_stream, &command, &mut ticket), S_OK);
            assert_eq!(ticket, b as u32 + 1);
            reference.push(output);
        }
        assert_eq!(XDspDeactivate(ref_stream), S_OK);

        // Three blocks back to back on our threads, no waiting
        // between submits; the shared input buffer is overwritten
        // after each submit, as a title reusing it would.
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        // SAFETY: just activated, nothing submitted.
        unsafe { (*stream).asynchronous = true };
        let mut reused = vec![0.0f32; BLOCK_SIZE];
        let mut outputs: Vec<Vec<f32>> = (0..3).map(|_| vec![0.0f32; BLOCK_SIZE]).collect();
        for b in 0..3 {
            reused.copy_from_slice(&inputs[b]);
            let command = Command {
                gains: gains[b],
                input: reused.as_ptr(),
                output: outputs[b].as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0;
            assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
            assert_eq!(ticket, b as u32 + 1);
            reused.fill(123.0); // the title's next use of the buffer
        }
        let since = std::time::Instant::now();
        loop {
            // SAFETY: the stream's live status block.
            let completed = unsafe { std::ptr::read_volatile(&raw const (*status).completed) };
            if completed == 3 {
                break;
            }
            assert!(since.elapsed().as_secs() < 10, "completed stalled at {completed}");
            std::thread::yield_now();
        }
        fence(Ordering::Acquire);
        // SAFETY: the stream's live status block.
        let status = unsafe { &*status };
        assert_eq!((status.submitted, status.completed, status.result), (3, 3, S_OK));
        for b in 0..3 {
            assert!(
                outputs[b].iter().map(|v| v.to_bits()).eq(reference[b].iter().map(|v| v.to_bits())),
                "block {b} differs from the synchronous reference or ran out of order"
            );
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}

/// Sizes and offsets matching GDK `xdspaudio.h`.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(StreamDesc, 28, {
            kind: 0,
            options: 4,
            frames: 8,
            channels: 12,
            ir_floats: 16,
            ir: 20,
        });
        assert_layout!(Status, 16, {
            submitted: 0,
            completed: 4,
            reserved: 8,
            result: 12,
        });
        assert_layout!(Command, 32, {
            gains: 0,
            input: 8,
            output: 16,
            reserved: 24,
        });
    }
}
