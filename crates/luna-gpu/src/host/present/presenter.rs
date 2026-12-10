use super::borderless::*;
use super::meter::*;
use super::plots::*;
use super::sizes::*;
use super::swapcfg::*;
use super::winproc::*;
use super::winstate::*;
use super::*;

impl super::super::Host {
    pub(crate) fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Presents that the screen's refresh does not hold, where the
            // system has them ([`TEARING`]).
            let mut tearing = windows::core::BOOL(0);
            let asked = factory.cast::<IDXGIFactory5>().and_then(|f| {
                f.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    std::ptr::from_mut(&mut tearing).cast(),
                    std::mem::size_of::<windows::core::BOOL>() as u32,
                )
            });
            let no_tearing = luna_core::config::env_var("NO_TEARING").is_some_and(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
            });
            // Also disable ALLOW_TEARING automatically if swap chain exceeds monitor resolution
            // (e.g., 3840x2160 on a 2560x1440@240Hz DSC display) to prevent No Signal on Alt+Enter.
            let oversized = {
                use windows::Win32::Graphics::Gdi::{
                    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
                };
                #[link(name = "user32")]
                unsafe extern "system" {
                    pub(super) fn SetThreadDpiAwarenessContext(context: isize) -> isize;
                }
                /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
                const PER_MONITOR: isize = -4;
                // The monitor in its own pixels, as the swap chain's are, whatever
                // the process declared of itself (one that declared nothing is told
                // a monitor scaled by its DPI).
                let mut mi = MONITORINFO {
                    cbSize: size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                let was = SetThreadDpiAwarenessContext(PER_MONITOR);
                let known =
                    GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut mi)
                        .as_bool();
                if was != 0 {
                    SetThreadDpiAwarenessContext(was);
                }
                if known {
                    let mw = (mi.rcMonitor.right - mi.rcMonitor.left).max(0) as u32;
                    let mh = (mi.rcMonitor.bottom - mi.rcMonitor.top).max(0) as u32;
                    tracing::info!(
                        "swap chain {width}x{height} on a {mw}x{mh} monitor{}",
                        if width > mw || height > mh {
                            " (larger than the monitor: scaled down to show)"
                        } else {
                            ""
                        }
                    );
                    width > mw || height > mh
                } else {
                    false
                }
            };
            OVERSIZED_SWAPCHAIN.store(oversized, Ordering::Relaxed);
            PRESENT_WINDOW.store(hwnd.0 as isize, Ordering::Relaxed);
            OUTPUT_SIZE.store(
                u64::from(width) << 32 | u64::from(height),
                Ordering::Relaxed,
            );
            TEARING.store(
                !no_tearing && !oversized && asked.is_ok() && tearing.as_bool(),
                Ordering::Relaxed,
            );
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: buffers(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_chain_flags().0 as u32,
                ..Default::default()
            };
            // With Streamline's frame generation: through its factory proxy
            // and on its queue proxy, so the swap chain is its proxy.
            let proxied = crate::slfg::swap_chain_factory(&factory).map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            let swap_chain = match proxied {
                Some(Ok(swap_chain)) => {
                    crate::slfg::swap_chain_made(true, None);
                    swap_chain
                }
                Some(Err(e)) => {
                    crate::slfg::swap_chain_made(false, Some(&e));
                    factory
                        .CreateSwapChainForHwnd(
                            &self.queues[crate::queues::GRAPHICS],
                            hwnd,
                            &desc,
                            None,
                            None,
                        )?
                        .cast::<IDXGISwapChain3>()?
                }
                None => factory
                    .CreateSwapChainForHwnd(
                        &self.queues[crate::queues::GRAPHICS],
                        hwnd,
                        &desc,
                        None,
                        None,
                    )?
                    .cast::<IDXGISwapChain3>()?,
            };
            crate::hdr::apply_swap_chain(&swap_chain, format);
            // DXGI's own Alt+Enter puts the swap chain into its full-screen
            // state, where a flip-model swap chain presents nothing until
            // its buffers are made again for the screen; ours follow the
            // title's picture. The layer takes the key itself
            // ([`alt_enter`]). On the factory the swap chain names as its
            // parent, which is the one whose association counts.
            let associated = swap_chain
                .GetParent::<IDXGIFactory1>()
                .and_then(|parent| parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
            if let Err(e) = associated {
                tracing::warn!(error = %e, "window: DXGI still handles Alt+Enter (its full-screen state shows nothing)");
            }
            SHOWN_IN.store(hwnd.0 as usize, Ordering::Release);
            // Apply startup display mode (`LARP_DISPLAY_MODE=borderless|fullscreen|windowed`)
            // asynchronously via PostMessageW to the window thread so we never deadlock the
            // Win32 message loop from the render thread (Issue #31 & Wine PR #23).
            let display_mode = luna_core::config::env_var_result("DISPLAY_MODE")
                .or_else(|_| std::env::var("DARNER_DISPLAY_MODE"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            match display_mode.as_str() {
                "borderless"
                | "borderless-fullscreen"
                | "borderless_fullscreen"
                | "fullscreen"
                | "exclusive" => {
                    let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                        Some(hwnd),
                        WM_APP_BORDERLESS,
                        windows::Win32::Foundation::WPARAM(0),
                        windows::Win32::Foundation::LPARAM(0),
                    );
                    tracing::info!(
                        mode = %display_mode,
                        "display mode: borderless fullscreen queued on window thread"
                    );
                }
                _ => {}
            }
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(
                width,
                height,
                format = format.0,
                tearing = TEARING.load(Ordering::Relaxed),
                "swap chain: presenting to a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                present_flights: std::collections::VecDeque::new(),
                hwnd,
                meter: Meter::new(),
            })
        }
    }
}
