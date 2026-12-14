use super::*;

impl super::State {
    /// With frame generation (`crate::hudless`), before a draw into one
    /// colour target without depth: if the target is one the title
    /// presents, the draw is told there, where the colour without the
    /// interface is copied in front of the title's interface composite.
    /// `triangle`: one triangle, one instance (the composite's shape).
    /// Only copies and barriers are recorded; the target is moved back to
    /// a render target by the draw's own preparation.
    pub(crate) fn before_shown_target(&mut self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        // One *bound* target, not one real one: with a placeholder second
        // target the draw is dropped by `rt_unbound`, so nothing may be
        // copied for it here.
        if self.bound_rtvs != 1 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = self.cached_host_pipeline() else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::hudless::before_target_draw(list, target as This, &p, triangle);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::hudless::wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("draw {count}x{instances} from {from} instance {first_instance}")
            });
            let hud = self.hud_viewport();
            let frontend = hud.or_else(|| {
                if count == 3 && instances == 1 {
                    self.native_frontend_viewport()
                } else {
                    None
                }
            });
            if let Some(viewport) = hud {
                self.set_hud_scissors(list, viewport);
            }
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            let half = hud.is_none() && frontend.is_none() && self.half_ui(list);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if half {
                scissors(list, &self.scissors);
                viewports(list, &self.viewports);
            }
            if hud.is_some() {
                scissors(list, &self.scissors);
            }
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            self.drawn_here += 1;
        }
        self.finish_call(list, ran);
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&mut self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match self.cached_host_pipeline() {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() {
                    "no state"
                } else {
                    &p.state
                },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// After a draw or mesh dispatch on `list`: its occlusion queries
    /// noted ([`State::queried`]), and, if it did not run, the draw
    /// counted dropped.
    pub(crate) fn finish_call(&mut self, list: &HostList, ran: bool) {
        self.queried(list, ran);
        if !ran {
            self.dropped_here += 1;
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    pub(crate) fn completes_rects(&mut self) -> bool {
        self.cached_host_pipeline().is_some_and(|p| p.rects)
    }

    /// Whether the first bound colour target (or, with none, the depth
    /// target) is a half-size interface/depth copy
    /// (`crate::output_mode::ui_half`, upstream #5694): asked per draw
    /// past the cheap gates (a copy was halved at all, and this draw's
    /// viewports reach past the half copy), with the verdict cached per
    /// bound targets (`State::half_cache`).
    pub(crate) fn half_target(&mut self) -> bool {
        if !crate::output_mode::ui_half::any()
            || !crate::output_mode::ui_half::exceeds(&self.viewports)
        {
            return false;
        }
        let key = (self.targets_key, self.depth);
        if let Some((k, hit)) = self.half_cache
            && k == key
        {
            return hit;
        }
        let this = if !self.targets.is_empty() {
            self.targets[0]
        } else if self.depth != 0 {
            self.depth
        } else {
            self.half_cache = Some((key, false));
            return false;
        };
        let hit = crate::resource::host_copy_made(this as This)
            .is_some_and(|copy| crate::output_mode::ui_half::is_halved(&copy.texture));
        self.half_cache = Some((key, hit));
        hit
    }

    /// A draw into a half-size interface copy with the title's 4K
    /// viewport: its viewports and scissors set halved, for the draw
    /// (`crate::output_mode::ui_half`). Whether they were (the caller
    /// puts them back).
    pub(crate) fn half_ui(&mut self, list: &HostList) -> bool {
        if !self.half_target() {
            return false;
        }
        let mut halved = std::mem::take(&mut self.hud_scissors);
        halved.clear();
        halved.extend(
            self.scissors
                .iter()
                .map(crate::output_mode::ui_half::scissor),
        );
        scissors(list, &halved);
        self.hud_scissors = halved;
        let mut vps = [D3D12_VIEWPORT::default(); 16];
        let n = self.viewports.len().min(16);
        for (to, v) in vps.iter_mut().zip(&self.viewports) {
            *to = crate::output_mode::ui_half::viewport(v);
        }
        viewports(list, &vps[..n]);
        true
    }

    /// Draw the legacy frontend projection on its authored canvas (Darner / DexNom).
    pub(crate) fn set_hud_scissors(&mut self, list: &HostList, viewport: D3D12_VIEWPORT) {
        map_hud_scissors_into(&mut self.hud_scissors, &self.scissors, viewport);
        scissors(list, &self.hud_scissors);
    }

    pub(crate) fn hud_viewport(&mut self) -> Option<D3D12_VIEWPORT> {
        if !crate::hud_layout::active() {
            return None;
        }
        let &[target] = self.targets.as_slice() else {
            return None;
        };
        let resource = crate::resource::host_copy_made(target as This)?;
        // SAFETY: the shared host copy remains live for this query.
        let desc = unsafe { resource.texture.GetDesc() };
        // Copied out: the pipeline cache below borrows the state mutably.
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        let viewport = *viewport;
        if (desc.Width, desc.Height, desc.Format.0) != (3840, 2160, 28)
            || (
                viewport.TopLeftX,
                viewport.TopLeftY,
                viewport.Width,
                viewport.Height,
            ) != (0.0, 0.0, 3840.0, 2160.0)
        {
            return None;
        }
        let pipeline = self.cached_host_pipeline()?;
        // A stencil quad begins the radar background group. Identify its
        // geometry as well as its shader, since menus use the same shader.
        if pipeline
            .stages
            .iter()
            .any(|s| s.shader.hash == "2372f66e8b65736f")
        {
            self.hud_radar_group = (|| {
                let Root::Table(table) = self.roots_ref(false).first()? else {
                    return None;
                };
                let View::Constant(address, 768) = crate::descriptor::view(*table)? else {
                    return None;
                };
                let mut bytes = [0u8; 16];
                if !crate::host::read_into(address as *const u8, &mut bytes) {
                    return None;
                }
                let x = f32::from_le_bytes(bytes[..4].try_into().ok()?);
                let translation = f32::from_le_bytes(bytes[12..].try_into().ok()?);
                Some((x - 0.3229167).abs() < 0.0001 && (translation + 0.97083336).abs() < 0.0001)
            })()
            .is_some_and(|matched| matched) as u8;
        }
        let minimap = (|| {
            if !pipeline
                .stages
                .iter()
                .any(|s| s.shader.hash == "67e814f3c3be6dac")
                || !pipeline
                    .stages
                    .iter()
                    .any(|s| s.shader.hash == "46447d58f4954cd1")
            {
                return None;
            }
            let Root::Table(table) = self.roots_ref(false).first()? else {
                return None;
            };
            let View::Shader(source, _) = crate::descriptor::view(*table)? else {
                return None;
            };
            let source = crate::resource::host_copy_made(source as This)?;
            // SAFETY: the shared host copy remains live for this query.
            let source = unsafe { source.texture.GetDesc() };
            // The isolated radar surface observed in the retail Series X capture.
            Some((source.Width, source.Height, source.Format.0) == (994, 624, 87))
        })()
        .unwrap_or(false);
        let radar_group = self.hud_radar_group != 0;
        if minimap {
            // The adjacent clock and mouse glyph are submitted after the
            // radar texture, until the next stencil group starts.
            self.hud_radar_group = 2;
        }
        crate::hud_layout::viewport(viewport, minimap || radar_group)
    }

    pub(crate) fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        let &(width, height) = luna_core::NATIVE_OUTPUT.get()?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (
            viewport.TopLeftX,
            viewport.TopLeftY,
            viewport.Width,
            viewport.Height,
        ) != (0.0, 0.0, width as f32, height as f32)
        {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline
            .stages
            .iter()
            .any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline
                .stages
                .iter()
                .any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix
            .as_chunks::<4>()
            .0
            .iter()
            .zip(legacy_projection)
            .all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target")
        });
        Some(D3D12_VIEWPORT {
            Width: 3840.0,
            Height: 2160.0,
            ..*viewport
        })
    }
}
