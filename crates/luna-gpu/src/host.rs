//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own ([`late`]);
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

use luna_core::{LockOrPoison as _, RwLockOrPoison as _};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Devices::Display::{
    DISPLAYCONFIG_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
    DISPLAYCONFIG_DEVICE_INFO_HEADER, DisplayConfigGetDeviceInfo,
};
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::askwhy::{Ask, Who};
use crate::hostmem::Pool;
use crate::pipeline::{WindowsIdentity, set_windows_identity};

mod clock;
mod copies;
mod copy_stream;
mod make;
mod report;
mod send;
mod submit;

#[cfg(test)]
use clock::CARD_CLOCK_WATCHED;
use clock::{
    CARD_CLOCK_US, COPY_BACK, CardClock, ClockState, SUBMISSION_US, busy_text, card_clock_held,
    card_clock_line, card_clock_watch, card_memory_line, clock_both, present_ahead,
    presents_ahead_line, presents_landed, stood, submitting, worked, working,
};
pub(crate) use clock::{
    log_removal_context, now_us, submitting_now, thread_id, trail, trail_group, trail_sent,
};
use copies::{
    COPIES_UNSIGNALLED, COPY_CLASSES, COPY_COUNTS, COPY_LISTS, COPY_SIGNAL_COUNT, COPY_WAITS,
    SMALL_LISTS, copy_runs, flush_copy_counts, held_shadow_bytes, keep_copy, take_finished_small,
};
pub(crate) use copies::{CopyClass, CopyRef, CopyUp, copy_line, keep_small};
use report::ON_EVERY_REPORT;
pub(crate) use report::{
    ALIVE, LISTS, MADE, PREPARING, commit_fields, fail, frame_thread, private_bytes,
    private_resident, system_commit,
};
pub use report::{on_every_report, on_failure, on_frame_thread, on_report};
mod buffers;
mod caps;
mod cardmapped;
pub mod device;
mod faults;
pub mod flights;
mod list;
pub mod present;
pub mod retirement;
mod scratch;
mod seh;
mod uavbuf;
mod videomem;

use faults::{fault_in, in_flight, last_notes, sign_extended_fault};
pub(crate) use faults::{transition, uav_barrier_for};
#[cfg(test)]
mod tests;

pub(crate) use device::*;
pub(crate) use flights::*;
pub(crate) use list::*;
pub(crate) use present::*;
pub use present::{
    WindowMessageHandler, alt_enter, build_name, dispatch_presenter_message, on_alt_enter,
    on_presenter_message, set_borderless,
};
pub(crate) use retirement::*;
pub(crate) use seh::*;
#[cfg(test)]
pub(crate) use tests::pix_test_support;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// A thread's own host target views ([`Host::rtv`], [`Host::dsv`]):
/// [`TARGET_SLOTS`] render target slots and one depth slot, in heaps made
/// at the thread's first view. A view lives only until the command that
/// names it is recorded (`OMSetRenderTargets` or a `Clear*View`: D3D12
/// copies the descriptors at that call), and only the thread that owns a
/// slot writes it, so no other thread's view can take its place between
/// the making and the recording. Every caller records before it makes
/// another view at the same slot: the targets of a draw take one slot each,
/// by their place; a clear and a layer pass make one view and record it at
/// once. The heaps are released when the thread ends; the host device,
/// static, outlives them.
struct TargetViews {
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
    uavs: ID3D12DescriptorHeap,
}

thread_local! {
    static TARGET_VIEWS: std::cell::OnceCell<TargetViews> = const { std::cell::OnceCell::new() };
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    pub(crate) queues: [ID3D12CommandQueue; 2],
    /// Leaf lock serializing host `ExecuteCommandLists`, `Signal`, `Wait`,
    /// `UpdateTileMappings`, and swap-chain `Present` calls on
    /// `queues[GRAPHICS]` across the title submission thread and the
    /// frame-generation pacer thread (`dlssfg::Presenting::show`). Never
    /// held across CPU preparation.
    graphics_queue_lock: Mutex<()>,
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: copies from upload memory into buffers in the
    /// card's memory, run beside the host queues ([`Host::copy_send`]); its
    /// fence, signalled behind each send.
    copy_queue: ID3D12CommandQueue,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`]).
    copy_waited: Mutex<[u64; 2]>,
    /// Signalled on the graphics queue behind each send that maps chunks
    /// of the pieces' buffers ([`Host::geometry_tiles_sent`]): the last
    /// value signalled, and the value the copy queue was told to wait for
    /// last ([`Host::copies_behind_tiles`]). Both under the submission lock.
    tiles_fence: ID3D12Fence,
    tiles_sent: std::sync::atomic::AtomicU64,
    tiles_waited: std::sync::atomic::AtomicU64,
    /// Waited on under the submission lock, for `fences[GRAPHICS]`.
    event: HANDLE,
    /// The size of a render target descriptor, for the slots of the
    /// threads' own view heaps ([`TargetViews`]; the depth heap has one).
    rtv_size: u32,
    /// With `LARP_D3D12_DEBUG` on: the debug layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// Per-host-queue stack of open PIX `BeginEvent` scopes tagged by
    /// originating title queue owner ID (`GRAPHICS` / `COMPUTE`).
    pix_queue_events: [Mutex<crate::pix::QueueEventStack>; 2],
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// Harvests the 10 telemetry `u32` words from a list's mapped `budget` buffer
/// and zeros any non-zero words before returning it to [`SPARE_BUDGET`].
///
/// # Safety
/// `data` must point to at least 40 bytes (10 `u32`s) of mapped memory that no
/// in-flight GPU work is reading or writing.
unsafe fn harvest_and_zero_budget(data: usize) {
    let words = data as *mut u32;
    let mut raw = [0u32; 10];
    let mut any_nonzero = false;
    for (k, slot) in raw.iter_mut().enumerate() {
        // SAFETY: caller guarantees `words` has 10 valid `u32` words.
        let v = unsafe { words.add(k).read_volatile() };
        *slot = v;
        any_nonzero |= v != 0;
    }
    if !any_nonzero {
        return;
    }
    let spent = u64::from(raw[0]);
    let largest = u64::from(raw[1]);
    let all = u64::from(raw[2]);
    if largest != 0 {
        MESH_GROUPS[0].fetch_max(largest, Ordering::Relaxed);
    }
    if all != 0 {
        MESH_GROUPS[1].fetch_add(all, Ordering::Relaxed);
    }
    if spent != 0 {
        BUDGET_SPENT[0].fetch_max(spent, Ordering::Relaxed);
        if spent >= 1 << 27 {
            BUDGET_SPENT[1].fetch_add(1, Ordering::Relaxed);
        }
    }
    for (k, note) in CLAMP_NOTES.iter().enumerate() {
        let v = u64::from(raw[5 + k]);
        if v != 0 {
            note.fetch_add(v, Ordering::Relaxed);
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let asked = &crate::indirect::EXEMPT_ASKED;
        let w7 = u64::from(raw[7]);
        let w8 = u64::from(raw[8]);
        let w9 = u64::from(raw[9]);
        if w7 != 0 {
            asked[0].fetch_add(w7, Ordering::Relaxed);
        }
        if w8 != 0 {
            asked[1].fetch_max(w8, Ordering::Relaxed);
        }
        if w9 != 0 {
            asked[2].fetch_max(w9, Ordering::Relaxed);
        }
    }
    for (k, &v) in raw.iter().enumerate() {
        if v != 0 {
            // SAFETY: caller guarantees `words` has 10 valid `u32` words.
            unsafe { words.add(k).write_volatile(0) };
        }
    }
}

#[cfg(test)]
pub(crate) mod wait_test_support;
