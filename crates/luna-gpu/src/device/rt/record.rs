use super::build::*;
use super::counters::*;
use super::passes::*;
use super::pool::*;
use super::registry::*;
use super::shown::*;
use super::slabs::*;
use super::*;

/// [`record`] on the host list `l`; whether a pass of ours ran.
pub(super) fn record_jobs(
    ready: &Ready,
    l: &HostList,
    mut jobs: Vec<Job>,
    rehydrate: bool,
) -> bool {
    let _zone = luna_tracy::zone!("ray tracing: host structure builds recorded");
    let Ok(l4) = l.list.cast::<ID3D12GraphicsCommandList4>() else {
        return false;
    };
    place_transforms(l, &mut jobs);
    if jobs.is_empty() {
        return false;
    }
    crate::host::trail(|| format!("rt record_jobs jobs={} rehydrate={rehydrate}", jobs.len()));
    // Decoded indices ([`decoded_indices`]) and positions (12 bytes a vertex): one buffer for
    // the call.
    let decoded: u64 = jobs
        .iter()
        .flat_map(|j| {
            let indices = j.decodes.iter().map(|d| decoded_indices(d.2));
            indices.chain(
                j.positions
                    .iter()
                    .map(|p| (u64::from(p.2) * 12).next_multiple_of(256)),
            )
        })
        .sum();
    let mut passes = false;
    let mut written: Vec<ID3D12Resource> = Vec::new();
    if decoded > 0
        && let Some(out) = buffer(
            decoded,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing decoded inputs",
        )
    {
        // SAFETY: a live buffer.
        let base = unsafe { out.GetGPUVirtualAddress() };
        let mut at = 0u64;
        if jobs.iter().any(|j| !j.decodes.is_empty()) {
            ready.decode.bind(l);
        }
        for job in &mut jobs {
            for &(g, (source, bias), triangles, swap) in &job.decodes {
                // SAFETY: an open list, live buffers (the copy is held by the list).
                unsafe {
                    let constants = [triangles, u32::from(swap), bias as u32, 0];
                    l.list
                        .SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list.SetComputeRootShaderResourceView(1, source);
                    l.list.SetComputeRootUnorderedAccessView(2, base + at);
                    l.list
                        .Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    job.geometries[g].Anonymous.Triangles.IndexBuffer = base + at;
                }
                at += decoded_indices(triangles);
                C[C_DECODED].fetch_add(1, Ordering::Relaxed);
            }
        }
        if jobs.iter().any(|j| !j.positions.is_empty()) {
            ready.positions.bind(l);
        }
        for job in &mut jobs {
            for &(g, (source, bias), vertices, stride) in &job.positions {
                // SAFETY: an open list, live buffers (the copy is held by the list).
                unsafe {
                    let constants = [vertices, stride, bias as u32, 0];
                    l.list
                        .SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list.SetComputeRootShaderResourceView(1, source);
                    l.list.SetComputeRootUnorderedAccessView(2, base + at);
                    l.list.Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                    job.geometries[g]
                        .Anonymous
                        .Triangles
                        .VertexBuffer
                        .StartAddress = base + at;
                }
                at += (u64::from(vertices) * 12).next_multiple_of(256);
                C[C_POSITIONS].fetch_add(1, Ordering::Relaxed);
                C[C_POSITION_VERTICES].fetch_add(u64::from(vertices), Ordering::Relaxed);
            }
        }
        passes = true;
        written.push(out);
    } else if decoded > 0 {
        // No buffer: the structures with packed indices or quantised positions get none.
        jobs.retain(|j| {
            if j.decodes.is_empty() && j.positions.is_empty() {
                return true;
            }
            map().as_mut().and_then(|m| gone(m, j.dest));
            false
        });
    }
    // Top levels: the instances with host addresses, and each instance's copy in the top
    // level's instance array. Entries stay in job-index order for the cursor below.
    type InstanceTable = (ID3D12Resource, Arc<Holds>, Arc<Vec<Arc<Range>>>);
    let mut tables: Vec<(usize, InstanceTable)> = Vec::new();
    for (k, job) in jobs.iter_mut().enumerate() {
        // (an empty top level has its array too: a list recorded while it was empty binds it, and
        // may run after a build with instances)
        if job.top {
            job.array = instance_array(job);
        }
        let Some((source, bias)) = job.instances else {
            continue;
        };
        let Some(array) = job.array.clone() else {
            // No room for its instance array: the top level gets no host structure.
            continue;
        };
        let Some(out) = buffer(
            u64::from(job.count) * 64,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing instances",
        ) else {
            continue;
        };
        let live = live();
        let (table, offsets, holds) = (&live.table, &live.offsets, live.holds.clone());
        let ranges = live.ranges.clone();
        // The cached upload (`Live::upload`): the same GPU addresses on
        // every build while the bottom levels are unchanged, and no
        // per-build scratch copies; the list holds the buffer until it
        // has run. `None` (no buffer could be made): upload per build.
        let (table_gpu, offsets_gpu) = if let Some((upload, offsets_at)) = &live.upload {
            if l.first(Arc::as_ptr(upload) as usize) {
                l.hold(Box::new(upload.clone()));
            }
            (upload.gpu, upload.gpu + *offsets_at)
        } else {
            let bytes = (table.len() as u64 * 8).max(16);
            let Some((table_gpu, data)) = l.scratch(bytes) else {
                continue;
            };
            // SAFETY: `bytes` of upload memory the list holds; the table fits.
            unsafe {
                std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), data, table.len() * 8)
            };
            let bytes = (offsets.len() as u64 * 4).max(16);
            let Some((offsets_gpu, data)) = l.scratch(bytes) else {
                continue;
            };
            // SAFETY: `bytes` of upload memory the list holds; the offsets fit.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    offsets.as_ptr().cast::<u8>(),
                    data,
                    offsets.len() * 4,
                )
            };
            (table_gpu, offsets_gpu)
        };
        ready.copies.instances.bind(l);
        l.hold(Box::new(array.clone()));
        #[cfg(feature = "diagnostics")]
        count_instances(&job.described, table, offsets);
        let array_gpu = ready.copies.gpu + array.at;
        // SAFETY: an open list, live buffers.
        unsafe {
            let constants = [job.count, (table.len() / 2) as u32, bias, 0];
            l.list
                .SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list
                .SetComputeRootShaderResourceView(1, source - u64::from(bias));
            l.list.SetComputeRootShaderResourceView(2, table_gpu);
            l.list.SetComputeRootShaderResourceView(3, offsets_gpu);
            l.list
                .SetComputeRootUnorderedAccessView(4, out.GetGPUVirtualAddress());
            l.list.SetComputeRootUnorderedAccessView(
                5,
                ready.counts_gpu + u64::from(luna_shader::emit::sites::RT_COUNTS) * 4,
            );
            l.list.SetComputeRootUnorderedAccessView(6, array_gpu);
            // The array may be written again in place: after any dispatch on this list that
            // read it.
            l.list
                .ResourceBarrier(&[uav_barrier_for(&ready.copies._pool)]);
            l.list.Dispatch(job.count.div_ceil(64), 1, 1);
        }
        l.keep(&ready.counts);
        POS[X_ARRAYS].fetch_add(1, Ordering::Relaxed);
        passes = true;
        tables.push((k, (out.clone(), holds, ranges)));
        written.push(out);
    }
    if !written.is_empty() {
        let mut barriers =
            Vec::with_capacity(written.len() + if tables.is_empty() { 0 } else { 2 });
        if !tables.is_empty() {
            barriers.push(uav_barrier_for(&ready.counts));
            barriers.push(uav_barrier_for(&ready.copies._pool));
        }
        barriers.extend(written.iter().map(|w| {
            transition(
                w,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )
        }));
        // SAFETY: an open list, live buffers in unordered access.
        unsafe { l.list.ResourceBarrier(&barriers) };
        for w in &written {
            l.keep(w);
        }
    }
    // The builds.
    let mut descs = Vec::new();
    // Each build's scratch: the title's (a host address) or a range of the layer's buffer (an
    // offset in it, for a rehydrate).
    // Each built structure's scratch position (Ok(title_gpu) or Err(layer_offset)),
    // scratch byte size, and destination byte size, paired with `descs`.
    let mut scratch_at: Vec<(Result<u64, u64>, u64, u64)> = Vec::new();
    // Distinct written resources for the targeted UAV barriers before and
    // after the builds (instead of full-GPU NULL UAV drains).
    let mut dest_resources: Vec<ID3D12Resource> = Vec::new();
    let mut scratch_resources: Vec<ID3D12Resource> = Vec::new();
    let mut has_bottom_level = false;
    let mut scratch_len = 0u64;
    // The bottom levels' copies to write (job, range).
    let mut writes: Vec<(usize, Arc<Range>)> = Vec::new();
    // A qword of the call's post-build buffer for each structure built with ALLOW_COMPACTION
    // (one taken by a structure skipped below stays unused).
    let post = {
        let compactable = jobs
            .iter()
            .filter(|j| j.flags & ALLOW_COMPACTION != 0)
            .count() as u64;
        (compactable > 0).then(|| post_build(compactable)).flatten()
    };
    let mut slots = 0u32;
    // The top levels built (dest, buffer, address, span, holds): the heap slots that show them
    // ([`shown_built`]), once the builds are recorded.
    #[allow(clippy::type_complexity)]
    let mut tops: Vec<(
        u64,
        ID3D12Resource,
        u64,
        Option<Arc<Span>>,
        Option<Arc<Holds>>,
    )> = Vec::new();
    {
        let mut table_cursor = 0;
        for (k, job) in jobs.iter_mut().enumerate() {
            let instances = next_indexed(&tables, &mut table_cursor, k);
            if job.top && job.count > 0 && job.array.is_none() {
                // No room for its instance array (counted).
                map().as_mut().and_then(|m| gone(m, job.dest));
                continue;
            }
            if job.top && job.count > 0 && instances.is_none() {
                Refusal::NoCopy.count();
                map().as_mut().and_then(|m| gone(m, job.dest));
                continue;
            }
            // The structure mapped there now (its level, whether it takes updates, its size,
            // buffer and address, its range of a slab, and the flags + geometry signature it was
            // built with): the map is not locked over the host's calls below.
            let mapped = map_read().as_ref().and_then(|m| m.get(&job.dest)).map(|s| {
                (
                    s.top,
                    s.updatable,
                    s.size,
                    s.resource.clone(),
                    s.gpu,
                    s.lease.clone(),
                    s.build_flags,
                    s.geom_sig,
                )
            });
            let mut flags = job.flags;
            let geom_sig = geom_signature(job.top, job.count, &job.geometries);
            let update = flags & 0x20 != 0;
            if update
                && !mapped.as_ref().is_some_and(|s| {
                    update_compatible((s.0, s.1, s.6, s.7), job.top, flags, geom_sig)
                })
            {
                C[C_UPDATE_WITHOUT].fetch_add(1, Ordering::Relaxed);
                flags &= !0x20;
            }
            // SAFETY: a live buffer.
            let instance_descs = instances.map_or(0, |t| unsafe { t.0.GetGPUVirtualAddress() });
            let inputs = host_inputs(job.top, flags, job.count, &job.geometries, instance_descs);
            let info = job.info;
            let updating = flags & 0x20 != 0;
            let compactable = flags & ALLOW_COMPACTION != 0;
            // (buffer, address, the structure's range of a slab) it is built into. One the
            // title allocated: at its destination, in its block ([`placed`]), the console's
            // structure the same bytes; an update is in place there. A rehydrate's (a prebuilt
            // structure, [`Lease`]): into the mapped one's range where that is one and large
            // enough (the console's rehydrate is in place too, at the same address), else into
            // a new range, and the mapped one's goes back when the new one replaces it.
            let placed = match &job.block {
                Some(block) => Some((block.clone(), job.dest, None)),
                None => match mapped.filter(|s| {
                    s.0 == job.top && s.2 >= info.ResultDataMaxSizeInBytes && s.5.is_some()
                }) {
                    Some(s) => {
                        C[C_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                        Some((s.3, s.4, s.5))
                    }
                    None => Lease::take(info.ResultDataMaxSizeInBytes)
                        .map(|l| (l.resource.clone(), l.gpu, Some(Arc::new(l)))),
                },
            };
            let mut m = map();
            let m = m.get_or_insert_with(BTreeMap::new);
            let Some((resource, gpu, lease)) = placed else {
                gone(m, job.dest);
                continue;
            };
            // In a reserved block the build writes only bytes its span was taken for at the call
            // ([`built`]): an update the structure there no longer takes is a full build here,
            // larger than the standing structure the span covers, and is refused as a structure
            // larger than its range.
            if let Some((_, spanned)) = &job.span {
                let full = info.ResultDataMaxSizeInBytes;
                let writes = if updating {
                    m.get(&job.dest).map_or(full, |s| s.size)
                } else {
                    full
                };
                if writes > *spanned {
                    C[C_LARGER].fetch_add(1, Ordering::Relaxed);
                    gone(m, job.dest);
                    continue;
                }
            }
            let need = if updating {
                info.UpdateScratchDataSizeInBytes
            } else {
                info.ScratchDataSizeInBytes
            };
            let scratch_pos = match &job.scratch {
                // (an update the layer makes a full build needs the full build's scratch, more
                // than the title gave it)
                Some((_, range, _)) if need > *range => {
                    C[C_SCRATCH_SHORT].fetch_add(1, Ordering::Relaxed);
                    gone(m, job.dest);
                    continue;
                }
                Some((at, _, scratch_res)) => {
                    push_unique_resource(&mut scratch_resources, scratch_res.clone(), |a, b| {
                        a.as_raw() == b.as_raw()
                    });
                    Ok(*at)
                }
                None => {
                    let offset = scratch_len;
                    scratch_len += need.max(1).next_multiple_of(256);
                    Err(offset)
                }
            };
            push_unique_resource(&mut dest_resources, resource.clone(), |a, b| {
                a.as_raw() == b.as_raw()
            });
            if !job.top {
                has_bottom_level = true;
            }
            // (a range of a slab keeps its size; an update keeps the structure's)
            let size = match &lease {
                Some(l) => l.len,
                None if updating => m
                    .get(&job.dest)
                    .map_or(info.ResultDataMaxSizeInBytes, |s| s.size),
                None => info.ResultDataMaxSizeInBytes,
            };
            scratch_at.push((scratch_pos, need.max(1), size.max(1)));
            l.keep(&resource);
            let span = job.span.as_ref().map(|s| s.0.clone());
            keep_span(l, &span);
            // (a prebuilt structure's range: not handed out again before this list has run,
            // should its memory be taken back first)
            if let Some(lease) = &lease {
                l.hold(Box::new(lease.clone()));
            }
            let holds = instances.map(|t| t.1.clone());
            if let Some(h) = &holds {
                keep_holds(l, h);
            }
            let ranges = instances.map(|t| t.2.clone());
            if let Some(r) = &ranges {
                l.hold(Box::new(r.clone()));
            }
            // A bottom level's copy: in its own range again where its structure is built in
            // place (an update always is) and the range is large enough, else in a new one. A
            // top level built before keeps the range it was built with, so a structure built
            // in place whose copy moved is read through its old copy until the next top-level
            // build: positions of before, bounded by that copy's own counts.
            let range = if job.top {
                job.array.clone().map(OwnedRange::new_exclusive)
            } else {
                let (len, triangles) = copy_len(&job.geometries);
                // Check exclusive BLAS ownership via `OwnedRange::is_exclusive()` (independent
                // of `LIVE.ranges`, TLAS `ranges`, and in-flight command lists). Sharing while
                // `m` is locked keeps `old.range` intact for `put()`'s `BOTTOMS` diff check,
                // then drops `old` inside `put()` bringing `blas_owners` right back to 1.
                let own = m
                    .get(&job.dest)
                    .filter(|s| s.gpu == gpu)
                    .and_then(|s| s.range.as_ref())
                    .filter(|r| r.arc().len >= len && r.is_exclusive())
                    .map(OwnedRange::share);
                let range = if triangles == 0 {
                    None
                } else if let Some(own) = own {
                    POS[X_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                    Some(own)
                } else {
                    allocate(len, triangles, false).map(OwnedRange::new_exclusive)
                };
                if let Some(r) = &range {
                    writes.push((k, r.arc().clone()));
                }
                range
            };
            // Its compacted size's qword.
            let slot = post.as_ref().filter(|_| compactable).map(|p| {
                slots += 1;
                (p.clone(), slots - 1)
            });
            let at = slot.as_ref().map(|s| s.1);
            if job.top {
                tops.push((job.dest, resource.clone(), gpu, span.clone(), holds.clone()));
            }
            // (an update keeps the full build's qword of the structure it updates, and its own
            // is its newest update's, [`Structure::compacted_size`])
            if updating && m.get(&job.dest).is_some_and(Structure::resized) {
                C[C_UPDATE_RESIZED].fetch_add(1, Ordering::Relaxed);
            }
            let (compacted, updated) = if updating {
                (m.get(&job.dest).and_then(|s| s.compacted.clone()), slot)
            } else {
                (slot, None)
            };
            put(
                m,
                job.dest,
                Structure {
                    resource,
                    gpu,
                    size,
                    lease,
                    span,
                    top: job.top,
                    updatable: flags & 0x1 != 0,
                    build_flags: flags & !0x20,
                    geom_sig,
                    holds,
                    range,
                    ranges,
                    compactable,
                    compacted,
                    updated,
                },
            );
            descs.push((
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: if updating { gpu } else { 0 },
                    ScratchAccelerationStructureData: 0,
                },
                k,
                at,
            ));
            let counter = match (rehydrate, job.top, updating) {
                (true, ..) => C_REHYDRATES,
                (_, true, _) => C_TOPS,
                (_, _, true) => C_UPDATES,
                _ => C_BUILDS,
            };
            C[counter].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if job.top {
                let described = Arc::new(std::mem::take(&mut job.described));
                with(&TOPS, |m| {
                    let builds = m.entry(job.dest).or_default();
                    builds.push_front(described);
                    builds.truncate(KEPT_BUILDS);
                });
            } else {
                let how = match (rehydrate, updating, job.flags & 0x20 != 0) {
                    (true, ..) => "rehydrated",
                    (_, true, _) => "updated",
                    (_, false, true) => "built (an update without a structure)",
                    _ => "built",
                };
                let geometries = job
                    .geometries
                    .iter()
                    .enumerate()
                    .map(|(g, d)| {
                        // SAFETY: triangle descriptions (`geometry` makes only those).
                        let t = unsafe { d.Anonymous.Triangles };
                        Geometry {
                            vertex_format: t.VertexFormat.0 as u32,
                            stride: t.VertexBuffer.StrideInBytes,
                            vertices: t.VertexCount,
                            index_format: t.IndexFormat.0 as u32,
                            indices: t.IndexCount,
                            transform: t.Transform3x4 != 0,
                            packed: job.decodes.iter().any(|x| x.0 == g),
                            quantised: job.positions.iter().any(|x| x.0 == g),
                            opaque: d.Flags.0 & 1 != 0,
                            source: job.sources[g],
                        }
                    })
                    .collect();
                with(&MADE, |m| {
                    m.insert(
                        job.dest,
                        Made {
                            how: how.to_owned(),
                            geometries,
                        },
                    )
                });
            }
        }
    }
    if descs.is_empty() {
        return passes;
    }
    // The layer's scratch, for a rehydrate call's builds.
    SCRATCH_MOST.fetch_max(scratch_len, Ordering::Relaxed);
    let scratch = if scratch_len == 0 {
        None
    } else {
        let Some(scratch) = buffer(
            scratch_len,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing scratch",
        ) else {
            // The structures stay mapped but unbuilt this time: they are taken out.
            let mut m = map();
            for (_, k, _) in &descs {
                m.as_mut().and_then(|m| gone(m, jobs[*k].dest));
            }
            return passes;
        };
        Some(scratch)
    };
    // SAFETY: a live buffer.
    let base = scratch
        .as_ref()
        .map_or(0, |s| unsafe { s.GetGPUVirtualAddress() });
    // Pre-build barrier:
    // - Non-rehydrate BLAS builds may read skinned vertices written by title shaders earlier on
    //   this list, so keep a global UAV barrier there.
    // - TLAS-only batches and static rehydrates only need targeted UAV barriers on the resources
    //   they write (dest AS, title scratch, and `_pool` if `write_copies` runs and `tables` did
    //   not already barrier `_pool` immediately above), plus the `post` transition.
    let mut before = if pre_build_needs_global_uav(rehydrate, has_bottom_level) {
        vec![uav_barrier()]
    } else {
        targeted_uav_barriers(
            (!writes.is_empty() && tables.is_empty()).then_some(&ready.copies._pool),
            &dest_resources,
            &scratch_resources,
        )
    };
    if let Some(p) = &post {
        before.push(transition(
            &p.resource,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }
    if !before.is_empty() {
        // SAFETY: an open list; the post-build buffer is new, in the common state.
        unsafe { l4.ResourceBarrier(&before) };
    }
    l.note_rt_write();
    l.used_pipeline("[layer: host ray-tracing builds]");
    // The copies of the positions, from what the builds read.
    if !writes.is_empty() {
        write_copies(&ready.copies, l, &jobs, &writes);
        passes = true;
    }
    crate::cardzones::own(l, "layer: ray-tracing structure builds");
    // SAFETY: an open list; the structures, scratch and inputs live while the list holds
    // them; the geometry descriptions live through the calls.
    unsafe {
        // (the post-build buffer's GPU address: a live buffer)
        let post_gpu = post
            .as_ref()
            .map_or(0, |p| p.resource.GetGPUVirtualAddress());
        // Track scratch and destination intervals written since the last UAV barrier in this
        // batch. When the title supplies overlapping scratch ranges (or two builds in one batch
        // target overlapping destinations), insert a UAV barrier so back-to-back AS builds do not
        // race on shared scratch or BVH memory. Disjoint builds emit zero extra barriers.
        let mut active_scratch: Vec<(u64, u64)> = Vec::new();
        let mut active_dest: Vec<(u64, u64)> = Vec::new();
        for ((desc, _, slot), &(at, need, dest_size)) in descs.iter_mut().zip(&scratch_at) {
            let s_addr = match at {
                Ok(title) => title,
                Err(offset) => base + offset,
            };
            let s_range = (s_addr, s_addr.saturating_add(need));
            let d_addr = desc.DestAccelerationStructureData;
            let d_range = (d_addr, d_addr.saturating_add(dest_size));
            if batch_needs_barrier(&mut active_scratch, &mut active_dest, s_range, d_range) {
                l4.ResourceBarrier(&[uav_barrier()]);
            }
            desc.ScratchAccelerationStructureData = s_addr;
            let info = slot.map(
                |s| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: post_gpu + 8 * u64::from(s),
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                },
            );
            l4.BuildRaytracingAccelerationStructure(desc, info.as_ref().map(std::slice::from_ref));
        }
        // Single post-build barrier batch: targeted UAV barriers on the written AS buffers, title
        // scratch, and positions pool (if written), merged with `post`'s UAV -> COPY_SOURCE
        // transition (no redundant back-to-back global NULL UAV barrier in `give_sizes`).
        let mut after = targeted_uav_barriers(
            (!writes.is_empty()).then_some(&ready.copies._pool),
            &dest_resources,
            &scratch_resources,
        );
        if let Some(p) = &post {
            after.push(transition(
                &p.resource,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
            l.keep(&p.resource);
        }
        if !after.is_empty() {
            // SAFETY: an open list; all written buffers live while the list holds them.
            l4.ResourceBarrier(&after);
        }
    }
    for (dest, resource, gpu, span, holds) in &tops {
        shown_built(l, *dest, resource, *gpu, span, holds);
    }
    give_sizes(l, post.as_ref(), &jobs, &descs);
    if let Some(scratch) = &scratch {
        l.keep(scratch);
    }
    drop(jobs);
    passes
}

/// Whether the pre-build barrier in [`record_jobs`] needs a global NULL UAV barrier (dynamic/title
/// BLAS builds that may read skinned vertices written by earlier shaders on the same list) rather
/// than targeted UAV barriers on the written AS/scratch/pool resources.
pub(super) fn pre_build_needs_global_uav(rehydrate: bool, has_bottom_level: bool) -> bool {
    !rehydrate && has_bottom_level
}

/// D3D12's (and the title's build descriptions') AS build flags.
pub(super) const ALLOW_UPDATE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
pub(super) const ALLOW_COMPACTION: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
pub(super) const PREFER_FAST_TRACE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
pub(super) const PREFER_FAST_BUILD: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;
pub(super) const PERFORM_UPDATE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;

/// Normalizes title AS build flags for host D3D12: static / non-updating BLASes
/// (including rehydrated world geometry) use `PREFER_FAST_TRACE` (clearing
/// `PREFER_FAST_BUILD`, as D3D12 forbids combining the two), while TLASes and
/// `ALLOW_UPDATE` / `PERFORM_UPDATE` dynamic BLASes keep their original flags.
///
/// Applied uniformly in `header()` (shared by `prebuild()`, `built()`, and
/// `rehydrated()`) and after stripping `PERFORM_UPDATE` in `rehydrated()`, so
/// prebuild sizes and actual builds always agree.
pub(super) fn effective_build_flags(top: bool, flags: u32) -> u32 {
    let mut f = flags & 0x3F;
    if !top && (f & (ALLOW_UPDATE | PERFORM_UPDATE)) == 0 {
        f = (f & !PREFER_FAST_BUILD) | PREFER_FAST_TRACE;
        debug_assert!(f & (PREFER_FAST_TRACE | PREFER_FAST_BUILD) == PREFER_FAST_TRACE);
    }
    f
}

/// A [`PostBuild`] of `qwords` qwords, zeroed; `None` (counted: no buffer) when it cannot be
/// made, and then the call's structures have no compacted size.
pub(super) fn post_build(qwords: u64) -> Option<Arc<PostBuild>> {
    let (resource, data) = host()?
        .shared_scratch(crate::hostmem::Pool::RayTracing, qwords * 8)
        .or_else(|| {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            None
        })?;
    crate::host::name(&resource, || "host ray tracing: compacted sizes".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, qwords as usize * 8) };
    Some(Arc::new(PostBuild { resource, data }))
}

/// After the builds of [`record_jobs`] on `l` (their post-build information
/// written into `post`, in unordered access), each title ask for a compacted size of a
/// structure built here is answered: the qword copied from `post` into the host copy of the
/// title's destination, declared written, so that the layer puts it back into title memory
/// after the submission, where the title reads it (`gbuf_readback_size_qword_then_alloc_q`,
/// two BVH frames later). As a title copy into that memory is (`list.rs` `copy_owned`): a
/// buffer object there leaves its class first; a destination whose copy is the GPU's own
/// memory, or that has no copy, is not answered (counted).
pub(super) fn give_sizes(
    l: &HostList,
    post: Option<&Arc<PostBuild>>,
    jobs: &[Job],
    descs: &[(
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        usize,
        Option<u32>,
    )],
) {
    let mut copied_uav: Vec<ID3D12Resource> = Vec::new();
    for (_, k, slot) in descs {
        let job = &jobs[*k];
        if job.posts.is_empty() {
            continue;
        }
        let (Some(post), Some(slot)) = (post, slot) else {
            // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be
            // made.
            let why = if job.flags & ALLOW_COMPACTION == 0 {
                C_POST_UNFLAGGED
            } else {
                C_POST_NO_BUFFER
            };
            C[why].fetch_add(job.posts.len() as u64, Ordering::Relaxed);
            continue;
        };
        for &dest in &job.posts {
            // At a piece's address (`crate::pieces`): not memory; refused.
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            // The destination is a slot of the title's staging buffer, memory the GPU owns
            // (the write-combined heap): the size is stored there when the list has run, and
            // the slot remembers its answer for the title's own copy of it into the entry's
            // readback buffer ([`size_copied`]), which is what its CPU reads.
            if crate::regions::owned(dest as usize, 8) {
                let from = post.data as usize + 8 * *slot as usize;
                l.defer_write(dest as *mut u8, crate::queue::Written::Mapped(from), 8);
                SLOTS.lock_or_poison().insert(dest, (post.clone(), from));
                continue;
            }
            let Some(copy) = crate::shadow::find(dest, 8)
                .filter(|c| c.left(dest) >= 8 && !c.owned() && !c.uploaded())
            else {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            copy.refresh(l, dest, 8, Ask::sized(Who::RtRange, 8));
            copy.gpu_writes(l, dest, 8);
            // SAFETY: an open list; both buffers live while the list holds them (the copy is
            // kept by its refresh).
            unsafe {
                l.list.CopyBufferRegion(
                    &copy.buffer,
                    copy.offset(dest),
                    &post.resource,
                    8 * u64::from(*slot),
                    8,
                )
            };
            if copy
                .host_shape()
                .1
                .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            {
                push_unique_resource(&mut copied_uav, copy.buffer.clone(), |a, b| {
                    a.as_raw() == b.as_raw()
                });
            }
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
        }
    }
    if !copied_uav.is_empty() {
        let barriers: Vec<D3D12_RESOURCE_BARRIER> =
            copied_uav.iter().map(uav_barrier_for).collect();
        // SAFETY: an open list; every resource in `copied_uav` is alive and allows UAV access.
        unsafe { l.list.ResourceBarrier(&barriers) };
    }
}

/// Thread groups a pass of ours dispatches at most in x; its threads step by the threads
/// dispatched (D3D12's limit is 65535).
pub(super) const MOST_GROUPS: u32 = 65535;

/// The instance counts the title asked top-level sizes for ([`prebuild`]): the host's size to
/// the largest count answered with it. The title sizes a top level's memory once, by a
/// prebuild of its capacity (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
pub(super) static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

pub(super) fn top_asks() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS.lock_or_poison()
}

/// The top levels' instance arrays by the structure's name, from its first build until the
/// title gives the memory at that name back ([`arrays_end`]). Taken with no other lock of this
/// module held but the pool's inside it.
pub(super) static ARRAYS: Mutex<BTreeMap<u64, Arc<Range>>> = Mutex::new(BTreeMap::new());

pub(super) fn arrays() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Range>>> {
    ARRAYS.lock_or_poison()
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the
/// top levels named there go (a list or record that holds one keeps it until it is reset or
/// replaced).
pub(super) fn arrays_end(at: u64, len: u64) {
    let ended: Vec<Arc<Range>> = {
        let mut a = arrays();
        let names: Vec<u64> = a.range(at..at + len.max(1)).map(|(&n, _)| n).collect();
        names.into_iter().filter_map(|n| a.remove(&n)).collect()
    };
    drop(ended);
}

/// The range of top-level `job`'s instance array: one for the structure's name, at one place
/// from its first build on. The structure is built in place at its name, so a list recorded
/// before a build and run after it traces the new structure: the array it bound when it was
/// recorded ([`structure`]) must be the one that build writes, in the same list order. So the
/// array is made for every count the title can build there: the largest count it asked a
/// top-level size for that fits the range it gave the structure ([`TOP_ASKS`]: its capacity),
/// and no less than this build's. A build of more instances than the array holds gets a new
/// one at another place (counted: must be 0; a list recorded before then reads the old one,
/// which is short of the new structure's instances). `None` when the pool has no room
/// (counted): the top level gets no host structure.
pub(super) fn instance_array(job: &Job) -> Option<Arc<Range>> {
    let len = u64::from(job.count) * 4;
    if let Some(r) = arrays().get(&job.dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    // (the title's arena entries take a lock of its own: with none of ours held)
    let given = range_at(job.dest).map_or(0, |r| r.1);
    let most = top_asks()
        .range(..=given)
        .map(|(_, &count)| count)
        .max()
        .unwrap_or(0);
    let made = allocate(u64::from(most.max(job.count)) * 4, 0, true);
    match &made {
        Some(r) => {
            if arrays().insert(job.dest, r.clone()).is_some() {
                POS[X_ARRAYS_MOVED].fetch_add(1, Ordering::Relaxed);
            }
        }
        None => {
            map().as_mut().and_then(|m| gone(m, job.dest));
        }
    }
    made
}

/// Records [`TRIANGLES`] for each bottom level of `writes` (its job in `jobs`, its range):
/// one dispatch a geometry, from the geometry descriptions as the build takes them (the
/// decoded indices and positions in place of the console's formats).
pub(super) fn write_copies(
    copies: &Copies,
    l: &HostList,
    jobs: &[Job],
    writes: &[(usize, Arc<Range>)],
) {
    l.used_pipeline("[layer: position copies]");
    crate::cardzones::own(l, "layer: position copies for the builds");
    copies.triangles.bind(l);
    let align = |a: u64| (a & !15, (a & 15) as u32);
    for (k, range) in writes {
        let job = &jobs[*k];
        let geometries = job.geometries.len() as u32;
        let mut first = 0u32;
        for (g, d) in job.geometries.iter().enumerate() {
            let triangles = triangles_of(d);
            // SAFETY: triangle descriptions (`geometry` makes only those).
            let t = unsafe { d.Anonymous.Triangles };
            let index_size = match t.IndexFormat {
                DXGI_FORMAT_R16_UINT => 2,
                DXGI_FORMAT_R32_UINT => 4,
                _ => 0,
            };
            // (a view nothing reads, where a geometry has no such buffer: the vertices', or the
            // pool's)
            let any = if t.VertexBuffer.StartAddress != 0 {
                t.VertexBuffer.StartAddress
            } else {
                copies.gpu
            };
            let (vb, vbias) = align(any);
            let (ib, ibias) = align(if index_size != 0 && t.IndexBuffer != 0 {
                t.IndexBuffer
            } else {
                any
            });
            let (tf, tbias) = align(if t.Transform3x4 != 0 {
                t.Transform3x4
            } else {
                any
            });
            let groups = triangles.div_ceil(64).clamp(1, MOST_GROUPS);
            let constants = [
                triangles,
                first,
                g as u32,
                geometries,
                t.VertexFormat.0 as u32,
                t.VertexBuffer.StrideInBytes as u32,
                t.VertexCount,
                vbias,
                index_size,
                ibias,
                u32::from(t.Transform3x4 != 0),
                tbias,
                groups * 64,
                0,
                0,
                0,
            ];
            // SAFETY: an open list; the inputs live while the list holds them (their copies, the
            // call's decode buffer), the pool as long as the process.
            unsafe {
                l.list.SetComputeRoot32BitConstants(
                    0,
                    constants.len() as u32,
                    constants.as_ptr().cast(),
                    0,
                );
                l.list.SetComputeRootShaderResourceView(1, vb);
                l.list.SetComputeRootShaderResourceView(2, ib);
                l.list.SetComputeRootShaderResourceView(3, tf);
                l.list
                    .SetComputeRootUnorderedAccessView(4, copies.gpu + range.at);
                l.list.Dispatch(groups, 1, 1);
            }
            first += triangles;
        }
        l.hold(Box::new(range.clone()));
        POS[X_WRITTEN].fetch_add(1, Ordering::Relaxed);
        POS[X_TRIANGLES].fetch_add(u64::from(first), Ordering::Relaxed);
    }
}

/// Counts (diagnostics) the instances of a top-level build (`described`, as the call read them)
/// whose bottom level has a copy, and those whose bottom level has a host structure without
/// one, by the instance pass's table of (title, host) pairs and the copies' offsets beside it;
/// and those that name no host structure at an address whose structure ended with its memory
/// ([`ENDED`]).
#[cfg(feature = "diagnostics")]
pub(super) fn count_instances(described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    let (mut with, mut without) = (0u64, 0u64);
    let mut unnamed: Vec<u64> = Vec::new();
    for d in described {
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        if bottom == 0 {
            continue;
        }
        // (the table's title addresses are sorted, as the pass searches them)
        let (mut lo, mut hi) = (0, offsets.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if table[2 * mid] < bottom {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < offsets.len() && table[2 * lo] == bottom {
            if offsets[lo] != NONE {
                with += 1;
            } else {
                without += 1;
            }
        } else {
            unnamed.push(bottom);
        }
    }
    POS[X_WITH].fetch_add(with, Ordering::Relaxed);
    POS[X_WITHOUT].fetch_add(without, Ordering::Relaxed);
    if !unnamed.is_empty() {
        let n = self::with(&ENDED, |e| {
            unnamed.iter().filter(|a| e.contains_key(a)).count()
        });
        C[C_NAMED_ENDED].fetch_add(n as u64, Ordering::Relaxed);
    }
}

#[inline]
fn ranges_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Returns `true` when the next acceleration-structure build in a batch overlaps any scratch or
/// destination interval written since the previous UAV barrier, resetting the active sets to this
/// build so callers emit a `uav_barrier()` before recording it.
fn batch_needs_barrier(
    active_scratch: &mut Vec<(u64, u64)>,
    active_dest: &mut Vec<(u64, u64)>,
    scratch: (u64, u64),
    dest: (u64, u64),
) -> bool {
    let overlaps = active_scratch.iter().any(|&r| ranges_overlap(scratch, r))
        || active_dest.iter().any(|&r| ranges_overlap(dest, r));
    if overlaps {
        active_scratch.clear();
        active_dest.clear();
    }
    active_scratch.push(scratch);
    active_dest.push(dest);
    overlaps
}

/// Checks whether an existing structure `(top, updatable, build_flags, geom_sig)` can legally be
/// updated in place with `PERFORM_UPDATE` (`flags` and `geom_sig`).
///
/// D3D12 and Vulkan (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`, including
/// `VUID-vkCmdBuildAccelerationStructuresKHR-primitiveCount-03769`) require the non-update build
/// flags, level, geometry count/types/flags/formats/counts, transform presence, and primitive or
/// instance counts to match the original build.
#[inline]
fn update_compatible(
    existing: (bool, bool, u32, u64),
    top: bool,
    flags: u32,
    geom_sig: u64,
) -> bool {
    existing.0 == top && existing.1 && existing.2 == (flags & !0x20) && existing.3 == geom_sig
}

/// Stable signature of an RT structure's geometry/instance layout for validating in-place
/// `PERFORM_UPDATE` compatibility.
fn geom_signature(top: bool, count: u32, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    top.hash(&mut h);
    count.hash(&mut h);
    if !top {
        geometries.len().hash(&mut h);
        for d in geometries {
            d.Type.0.hash(&mut h);
            d.Flags.0.hash(&mut h);
            if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES`.
                let t = unsafe { d.Anonymous.Triangles };
                t.VertexFormat.0.hash(&mut h);
                t.VertexCount.hash(&mut h);
                t.IndexFormat.0.hash(&mut h);
                t.IndexCount.hash(&mut h);
                (t.Transform3x4 != 0).hash(&mut h);
            } else if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS`.
                let a = unsafe { d.Anonymous.AABBs };
                a.AABBCount.hash(&mut h);
            }
        }
    }
    h.finish()
}

pub(super) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// Deduplicated resources that need a UAV barrier ahead of
/// `CopyRaytracingAccelerationStructure` and its accompanying positions-pool
/// copy dispatch in `copied`: always `from`, `dest` when distinct from `from`
/// (ordering against prior reads/writes to a reused destination buffer on the
/// same list), and `pool` when the positions copy dispatch runs (RAW/WAR on
/// the copies pool).
pub(super) fn pre_copy_uav_targets<'a, T: PartialEq>(
    from: &'a T,
    dest: &'a T,
    pool: Option<&'a T>,
) -> ([&'a T; 3], usize) {
    let mut out = [from, from, from];
    let mut len = 1;
    if dest != from {
        out[len] = dest;
        len += 1;
    }
    if let Some(p) = pool
        && !out[..len].contains(&p)
    {
        out[len] = p;
        len += 1;
    }
    (out, len)
}

pub(super) fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed pointer; barrier does not release it (same as host::transition).
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

/// The targeted UAV barrier batch over the written resources, in order:
/// the positions pool (when an instance pass wrote it), the destination
/// structures, the scratch buffers.
pub(super) fn targeted_uav_barriers(
    pool: Option<&ID3D12Resource>,
    dests: &[ID3D12Resource],
    scratches: &[ID3D12Resource],
) -> Vec<D3D12_RESOURCE_BARRIER> {
    let mut out = Vec::with_capacity(dests.len() + scratches.len() + usize::from(pool.is_some()));
    if let Some(pool) = pool {
        out.push(uav_barrier_for(pool));
    }
    out.extend(dests.iter().map(uav_barrier_for));
    out.extend(scratches.iter().map(uav_barrier_for));
    out
}

// ---- our passes ----

#[cfg(test)]
mod record_tests {
    #[test]
    fn barrier_skip_predicates_match_spec_requirements() {
        use super::{live_upload_layout, pre_build_needs_global_uav};

        // Pre-build global NULL UAV barrier only needed for non-rehydrate BLAS builds (skinned vertices).
        assert!(pre_build_needs_global_uav(false, true));
        assert!(!pre_build_needs_global_uav(false, false)); // TLAS-only
        assert!(!pre_build_needs_global_uav(true, true)); // rehydrate BLAS
        assert!(!pre_build_needs_global_uav(true, false));

        // Live table packed layout keeps both sections >= 16 B and 256-byte aligned.
        let (off0, tot0) = live_upload_layout(0, 0);
        assert_eq!((off0, tot0), (256, 512));
        let (off1, tot1) = live_upload_layout(100, 50);
        assert_eq!(off1 % 256, 0);
        assert!(off1 >= 100 * 8);
        assert_eq!(tot1 % 256, 0);
        assert!(tot1 >= off1 + 50 * 4);
    }

    #[test]
    fn batch_needs_barrier_only_on_scratch_or_dest_overlap() {
        use super::batch_needs_barrier;

        let mut scratch = Vec::new();
        let mut dest = Vec::new();

        // Disjoint scratch and destination ranges emit zero barriers.
        assert!(!batch_needs_barrier(
            &mut scratch,
            &mut dest,
            (0x1000, 0x2000),
            (0x10000, 0x11000)
        ));
        assert!(!batch_needs_barrier(
            &mut scratch,
            &mut dest,
            (0x2000, 0x3000),
            (0x11000, 0x12000)
        ));
        assert_eq!(scratch.len(), 2);
        assert_eq!(dest.len(), 2);

        // Overlapping title-supplied scratch range triggers a barrier and resets active sets.
        assert!(batch_needs_barrier(
            &mut scratch,
            &mut dest,
            (0x1800, 0x2800),
            (0x12000, 0x13000)
        ));
        assert_eq!(scratch, vec![(0x1800, 0x2800)]);
        assert_eq!(dest, vec![(0x12000, 0x13000)]);

        // Previous ranges before the barrier no longer collide.
        assert!(!batch_needs_barrier(
            &mut scratch,
            &mut dest,
            (0x1000, 0x1800),
            (0x10000, 0x11000)
        ));

        // Overlapping destination range (e.g. build + update on same AS) triggers a barrier.
        assert!(batch_needs_barrier(
            &mut scratch,
            &mut dest,
            (0x4000, 0x5000),
            (0x12800, 0x13800)
        ));
        assert_eq!(scratch, vec![(0x4000, 0x5000)]);
        assert_eq!(dest, vec![(0x12800, 0x13800)]);
    }

    #[test]
    fn update_compatible_rejects_flag_and_geometry_mismatches() {
        use super::{
            D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT,
            geom_signature, update_compatible,
        };

        let make_tri = |vcount, icount, ifmt, transform, flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: ifmt,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: icount,
                    VertexCount: vcount,
                    IndexBuffer: 0,
                    VertexBuffer: Default::default(),
                },
            },
        };

        let base_geom = [make_tri(
            100,
            300,
            DXGI_FORMAT_R16_UINT,
            0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        )];
        let sig_base = geom_signature(false, 1, &base_geom);
        let existing = (false, true, 0x05, sig_base); // ALLOW_UPDATE | PREFER_FAST_TRACE

        // Exact match with PERFORM_UPDATE (0x20) set is allowed.
        assert!(update_compatible(existing, false, 0x25, sig_base));
        // Moving vertex/index addresses (not hashed) with identical topology stays compatible.
        assert!(update_compatible(
            existing,
            false,
            0x25,
            geom_signature(false, 1, &base_geom)
        ));
        // Mismatched non-update build flags (e.g. PREFER_FAST_BUILD vs PREFER_FAST_TRACE) rejected.
        assert!(!update_compatible(existing, false, 0x29, sig_base));
        // Mismatched level or non-updatable structure rejected.
        assert!(!update_compatible(existing, true, 0x25, sig_base));
        assert!(!update_compatible(
            (false, false, 0x05, sig_base),
            false,
            0x25,
            sig_base
        ));
        // Any topology/format/flag/transform-presence change invalidates the signature.
        let diff_vcount = [make_tri(
            101,
            300,
            DXGI_FORMAT_R16_UINT,
            0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        )];
        let diff_icount = [make_tri(
            100,
            303,
            DXGI_FORMAT_R16_UINT,
            0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        )];
        let diff_ifmt = [make_tri(
            100,
            300,
            DXGI_FORMAT_R32_UINT,
            0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        )];
        let diff_xform = [make_tri(
            100,
            300,
            DXGI_FORMAT_R16_UINT,
            0x1000,
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        )];
        let diff_gflag = [make_tri(
            100,
            300,
            DXGI_FORMAT_R16_UINT,
            0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        )];
        for alt in [
            &diff_vcount,
            &diff_icount,
            &diff_ifmt,
            &diff_xform,
            &diff_gflag,
        ] {
            let sig = geom_signature(false, 1, alt);
            assert!(!update_compatible(existing, false, 0x25, sig));
        }
        // TLAS instance count mismatch also rejected (VUID-vkCmdBuildAccelerationStructuresKHR-primitiveCount-03769).
        let tlas_sig_10 = geom_signature(true, 10, &[]);
        let tlas_sig_11 = geom_signature(true, 11, &[]);
        assert!(update_compatible(
            (true, true, 0x01, tlas_sig_10),
            true,
            0x21,
            tlas_sig_10
        ));
        assert!(!update_compatible(
            (true, true, 0x01, tlas_sig_10),
            true,
            0x21,
            tlas_sig_11
        ));
    }

    #[test]
    fn pre_copy_uav_targets_includes_dest_and_positions_pool_without_duplicates() {
        use super::pre_copy_uav_targets;

        // Distinct AS buffers + positions copy: barriers all three in one batch.
        let (targets, len) = pre_copy_uav_targets(&1u32, &2, Some(&3));
        let got: Vec<u32> = targets[..len].iter().map(|t| **t).collect();
        assert_eq!(got, vec![1, 2, 3]);

        // Distinct AS buffers without positions copy: barriers source and destination.
        let none: Option<&u32> = None;
        let (targets, len) = pre_copy_uav_targets(&1u32, &2, none);
        let got: Vec<u32> = targets[..len].iter().map(|t| **t).collect();
        assert_eq!(got, vec![1, 2]);

        // Suballocated source and destination in the same buffer + positions copy: deduplicates AS buffer.
        let (targets, len) = pre_copy_uav_targets(&1u32, &1, Some(&3));
        let got: Vec<u32> = targets[..len].iter().map(|t| **t).collect();
        assert_eq!(got, vec![1, 3]);

        // Same AS buffer and no positions copy: single barrier.
        let (targets, len) = pre_copy_uav_targets(&1u32, &1, none);
        let got: Vec<u32> = targets[..len].iter().map(|t| **t).collect();
        assert_eq!(got, vec![1]);
    }

    #[test]
    fn prefer_fast_trace_applies_only_to_static_blases_and_never_combines_fast_build() {
        use super::{
            ALLOW_COMPACTION, ALLOW_UPDATE, PERFORM_UPDATE, PREFER_FAST_BUILD, PREFER_FAST_TRACE,
            effective_build_flags,
        };

        // Static / rehydrated BLASes get PREFER_FAST_TRACE and clear PREFER_FAST_BUILD.
        assert_eq!(effective_build_flags(false, 0), PREFER_FAST_TRACE);
        assert_eq!(
            effective_build_flags(false, PREFER_FAST_BUILD),
            PREFER_FAST_TRACE
        );
        assert_eq!(
            effective_build_flags(false, ALLOW_COMPACTION | PREFER_FAST_BUILD),
            ALLOW_COMPACTION | PREFER_FAST_TRACE
        );
        // Never combine PREFER_FAST_TRACE | PREFER_FAST_BUILD, and drop title bits above 0x3F.
        for raw in 0u32..=0x3F {
            let out = effective_build_flags(false, raw | 0xFF00);
            assert_eq!(out & !0x3F, 0);
            if raw & (ALLOW_UPDATE | PERFORM_UPDATE) == 0 {
                assert_eq!(
                    out & (PREFER_FAST_TRACE | PREFER_FAST_BUILD),
                    PREFER_FAST_TRACE,
                    "raw={raw:#x} produced illegal flag combo {out:#x}"
                );
            } else {
                assert_eq!(out, raw);
            }
        }
        // Dynamic / updatable BLASes (`ALLOW_UPDATE` or `PERFORM_UPDATE`) stay untouched.
        assert_eq!(
            effective_build_flags(false, ALLOW_UPDATE | PREFER_FAST_BUILD),
            ALLOW_UPDATE | PREFER_FAST_BUILD
        );
        assert_eq!(
            effective_build_flags(false, ALLOW_UPDATE | PERFORM_UPDATE | PREFER_FAST_BUILD),
            ALLOW_UPDATE | PERFORM_UPDATE | PREFER_FAST_BUILD
        );
        // TLASes (rebuilt every frame) stay untouched (still masked to 0x3F).
        assert_eq!(
            effective_build_flags(true, PREFER_FAST_BUILD),
            PREFER_FAST_BUILD
        );
        assert_eq!(effective_build_flags(true, 0), 0);
        assert_eq!(
            effective_build_flags(true, 0xFF00 | PREFER_FAST_BUILD),
            PREFER_FAST_BUILD
        );
    }
}
