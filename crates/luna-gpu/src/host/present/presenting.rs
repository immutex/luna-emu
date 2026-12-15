use super::backtrans::*;
use super::borderless::WM_APP_REFRESH_BORDERLESS;
use super::sizes::*;
use super::swapcfg::*;
use super::winstate::*;
use super::*;

/// The planes laid over the first, each with the format it is read in:
/// its own as the window has it. A plane of a format that cannot be
/// presented is left out (said once). Lock-free, before the presenter's
/// lock in `Host::present`.
fn presentable_planes(
    over: &[std::sync::Arc<crate::resource::HostTexture>],
) -> Vec<(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)> {
    over.iter()
        .filter_map(|plane| {
            // SAFETY: a live resource.
            let of = unsafe { plane.texture.GetDesc() };
            let Some(viewed) = swap_format(of.Format) else {
                static ONCE: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !ONCE.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        format = of.Format.0,
                        "present: a plane of this format is not shown (said once)"
                    );
                }
                return None;
            };
            Some((&**plane, viewed, of.Width as u32, of.Height))
        })
        .collect()
}

impl super::super::Host {
    /// Shows `shown`, a title texture's host copy, as frame `frame` (saved
    /// if captures are on), with the planes `over` laid over it in their
    /// order (`crate::planes`), at the selected output size or, without an
    /// override, the size of the largest plane. The title has handed them to the display, which
    /// on the host is the common layout (`crate::barriers`): the copy and
    /// the draws read them there, bracketed like any of the layer's own at
    /// a submission if they are not. `None` if nothing was shown; else, in
    /// diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        shown: &crate::resource::HostTexture,
        over: &[std::sync::Arc<crate::resource::HostTexture>],
        frame: u64,
    ) -> Option<bool> {
        let _zone = luna_tracy::zone!("present: copy and Present");
        let texture = &shown.texture;
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(
                format = desc.Format.0,
                "present: a picture of this format cannot be presented"
            );
            return None;
        };
        // The planes laid over the first, each with the format it is read
        // in: its own as the window has it.
        let over = presentable_planes(over);
        let own = (desc.Width as u32, desc.Height);
        let (width, height) = crate::output_mode::for_planes(own, over.iter().map(|p| (p.2, p.3)));
        if luna_core::NATIVE_OUTPUT.get() == Some(&own) {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                println!(
                    "resolution     title presented a {}x{} primary plane",
                    own.0, own.1
                )
            });
        }
        // The first plane is copied where it has the picture's size and no
        // exposure adjustment is active; otherwise it is drawn through `planes`.
        let whole = own == (width, height)
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport([width, height]).is_none();
        if !over.is_empty() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    first = ?own,
                    over = ?over.iter().map(|plane| (plane.2, plane.3)).collect::<Vec<_>>(),
                    picture = ?(width, height),
                    frame,
                    "present: the title presents more than one plane; the later ones are blended over the first"
                );
            }
        }
        let mut presenter = self.presenter.lock_or_poison();
        // The window the swap chain was made for can be destroyed after it
        // (#1325: the title's first window went at frame 3 and another took
        // its place). Presents to a dead window show nothing, so the visible
        // one stayed white: make the swap chain again for the current window.
        if let Some(p) = presenter.as_ref()
            && !window_alive(p.hwnd)
        {
            tracing::warn!(
                hwnd = format_args!("{:p}", p.hwnd.0),
                frame,
                "swap chain: its window was destroyed; making it again for the title's current window"
            );
            // As before a resize: nothing of ours still holds a back buffer.
            settle_now(WHY_SYNC);
            crate::dlssfg::before_resize();
            if crate::slfg::resizing() {
                self.drain_graphics_queue();
            }
            // Not the window shown in any more: until a swap chain is made
            // for another, the helpers that read it find none.
            SHOWN_IN.store(0, Ordering::Release);
            *presenter = None;
        }
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "swap chain: not made");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            p.present_flights.clear();
            crate::dlssfg::before_resize();
            if crate::slfg::resizing() {
                self.drain_graphics_queue();
            }
            let buffer_count = buffers();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(buffer_count, width, height, format, swap_chain_flags())
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    OUTPUT_SIZE.store(
                        u64::from(width) << 32 | u64::from(height),
                        Ordering::Relaxed,
                    );
                    // The resize may have changed whether a borderless
                    // window stays a pixel short: refresh it on the window
                    // thread, never under the presenter's lock here.
                    // SAFETY: a plain post to the swap chain's window.
                    unsafe {
                        let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                            Some(p.hwnd),
                            WM_APP_REFRESH_BORDERLESS,
                            windows::Win32::Foundation::WPARAM(0),
                            windows::Win32::Foundation::LPARAM(0),
                        );
                    }
                    crate::hdr::apply_swap_chain(&p.swap_chain, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "swap chain: buffers made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    static LAST_ERR: Mutex<Option<(u32, u32, i32, i32)>> = Mutex::new(None);
                    let key = (width, height, format.0, e.code().0);
                    let mut last = LAST_ERR.lock_or_poison();
                    if *last != Some(key) {
                        *last = Some(key);
                        tracing::warn!(error = %e, width, height, "swap chain: not resized");
                    }
                    return None;
                }
            }
        }
        // Frame generation shows the frame itself, behind the frames it
        // generates before it, unless the frame is read back at once.
        let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
        let laid: Vec<crate::dlssfg::Over> = over.iter().map(|plane| (plane.0, plane.1)).collect();
        // Streamline's frame generation (`crate::slfg`): the swap chain is
        // its own and generates at our present; larp's own stays out.
        let streamline = crate::slfg::live();
        if !streamline
            && crate::dlssfg::present(
                self,
                &p.swap_chain,
                shown,
                &laid,
                [own.0, own.1],
                [width, height],
                format,
                read_now,
            )
        {
            p.meter.frame(p.hwnd);
            return Some(false);
        }
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            let mut air = 0;
            let slot = if late() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                air = p
                    .ahead
                    .iter()
                    .filter(|(_, flown)| *flown > finished)
                    .count() as u64;
                p.ahead
                    .iter()
                    .position(|(_, flown)| *flown <= finished)
                    .or_else(|| {
                        let list = self.new_list().ok()?;
                        list.close();
                        p.ahead.push((list, 0));
                        Some(p.ahead.len() - 1)
                    })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            let list = &copy.list;
            // Its card time under its own name; it goes with the
            // submission made of it below (`crate::cardzones::layer`).
            crate::cardzones::layer(list, false, "layer: the present's copy");
            let reads = if whole {
                crate::barriers::ACCESS_COPY_SOURCE
            } else {
                crate::barriers::ACCESS_SHADER_RESOURCE
            };
            let (mut read, mut unread) = crate::barriers::bracket(shown, reads);
            for plane in &over {
                let (there, from) =
                    crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            // The picture: the first plane, then the others over it. With
            // planes drawn, a saved frame is read from the picture.
            let drawn = !whole || !over.is_empty();
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            };
            if whole {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyResource(&back, texture);
            }
            if drawn {
                to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                if !whole {
                    crate::planes::record(
                        self,
                        list,
                        &back,
                        [width, height],
                        format,
                        texture,
                        format,
                        false,
                    );
                }
                for plane in &over {
                    crate::planes::record(
                        self,
                        list,
                        &back,
                        [width, height],
                        format,
                        &plane.0.texture,
                        plane.1,
                        true,
                    );
                }
            }
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if drawn {
                        to(&mut state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        crate::capture::read_back(&self.device, list, &back)
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            let overlay_shown = crate::overlay::shown();
            let (to_overlay, to_present) = present_back_end_transitions(state, overlay_shown);
            if let Some((before, after)) = to_overlay {
                debug_assert_eq!(before, state);
                list.ResourceBarrier(&[transition(&back, before, after)]);
            }
            // The layer's panel over the frame, if one shows.
            let overlay = if overlay_shown {
                crate::overlay::record(self, list, &back, format, width, height)
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            // Diagnostics: rows for the pass recorder's flash detector.
            #[cfg(feature = "diagnostics")]
            let rows = crate::passrec::rows(list, texture, frame);
            // Under Streamline's frame generation, the frame without the
            // interface, drawn by the same pass as the window's picture
            // (`crate::slfg::draw_hudless`), for DLSS-G to keep the
            // interface out of what it generates. Taken every present.
            if streamline {
                let copy = crate::hudless::presented(texture);
                crate::slfg::draw_hudless(
                    self,
                    list,
                    [width, height],
                    format,
                    texture,
                    format,
                    !whole && !over.is_empty(),
                    copy,
                );
            }
            crate::barriers::record_textures(list, &unread);
            if let Some((before, after)) = to_present {
                list.ResourceBarrier(&[transition(&back, before, after)]);
            }
            crate::cardzones::layer_close(list);
            copy.close();
            let flown = match slot {
                Some(i) => {
                    let textures = std::iter::once(std::ptr::from_ref(shown) as usize).chain(
                        over.iter()
                            .map(|plane| std::ptr::from_ref(plane.0) as usize),
                    );
                    let flown = self.execute_own(copy, textures);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::passrec::rows_sent(rows, flown);
            if let Some(panel) = overlay {
                // Until the list that copies from it has run.
                retire(panel);
            }
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            {
                let max_in_flight = (!streamline && crate::dlssfg::asked_count() == 0)
                    .then(max_frame_latency)
                    .flatten();
                if let Some(max_in_flight) = max_in_flight {
                    loop {
                        let finished = FINISHED.load(Ordering::Acquire);
                        let Some(oldest) = pop_excess_present_flight(
                            &mut p.present_flights,
                            finished,
                            max_in_flight,
                        ) else {
                            break;
                        };
                        relay_wait(WHY_SYNC, |_| FINISHED.load(Ordering::Acquire) >= oldest);
                    }
                } else {
                    p.present_flights.clear();
                }
                let _zone = luna_tracy::zone!("swap chain Present");
                let called = std::time::Instant::now();
                if streamline {
                    crate::slfg::before_present(crate::reflex::presenting(), [width, height]);
                }
                presented(self.present_swap_chain(&p.swap_chain));
                if streamline {
                    crate::slfg::after_present();
                }
                if max_in_flight.is_some() && flown != 0 {
                    p.present_flights.push_back(flown);
                }
                if flown != 0 {
                    present_ahead(flown, air, called.elapsed());
                }
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }
}
