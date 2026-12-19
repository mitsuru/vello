// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(feature = "multithreading")]
pub(crate) mod multi_threaded;
pub(crate) mod single_threaded;

use crate::RasterizerSettings;
use crate::coarse::CommandBucketer;
use crate::filter::context::{FilterContext, ScratchBuffer};
use crate::fine::{FineKernel, FineRenderParams, FineResources};
use crate::kurbo::{Affine, BezPath, Rect, Stroke};
use crate::peniko::{BlendMode, Fill};
use crate::record::RecordedFill;
use crate::region::Regions;
use core::fmt::Debug;
use vello_common::TargetInit;
use vello_common::color::AlphaColor;
use vello_common::encode::EncodedPaint;
use vello_common::fearless_simd::Simd;
use vello_common::filter::FilterData;
use vello_common::geometry::RectU16;
use vello_common::mask::OwnedMask;
use vello_common::paint::{ImageResolver, PaintHandle, PremulColor};
use vello_common::pixmap::{Pixmap, PixmapMut};
use vello_common::record::{CommandRecorder, Node, RecordedLayerKind};
use vello_common::strip_generator::StripStorage;

pub(crate) trait Dispatcher: Debug + Send {
    fn has_layers(&self) -> bool;
    fn fill_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        paint: PaintHandle,
        blend_mode: BlendMode,
        aliasing_threshold: Option<u8>,
        mask: Option<OwnedMask>,
    );
    fn stroke_path(
        &mut self,
        path: &BezPath,
        stroke: &Stroke,
        transform: Affine,
        paint: PaintHandle,
        blend_mode: BlendMode,
        aliasing_threshold: Option<u8>,
        mask: Option<OwnedMask>,
    );
    /// Fill a pixel-aligned rectangle with `paint`.
    fn fill_rect_fast(
        &mut self,
        rect: &Rect,
        paint: PaintHandle,
        blend_mode: BlendMode,
        mask: Option<OwnedMask>,
    );
    fn push_clip_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    );
    fn push_clip_rect(&mut self, rect: &Rect);
    fn pop_clip(&mut self);
    fn push_layer(
        &mut self,
        clip_path: Option<&BezPath>,
        fill_rule: Fill,
        clip_transform: Affine,
        blend_mode: BlendMode,
        opacity: f32,
        aliasing_threshold: Option<u8>,
        mask: Option<OwnedMask>,
        filter_data: Option<FilterData>,
    );
    fn pop_layer(&mut self);
    fn reset(&mut self, width: u16, height: u16);
    fn flush(&mut self);
    fn rasterize(
        &self,
        target: PixmapMut<'_>,
        scene_width: u16,
        scene_height: u16,
        settings: RasterizerSettings,
        encoded_paints: &[EncodedPaint],
        image_resolver: &dyn ImageResolver,
    );
    fn is_multi_threaded(&self) -> bool;
    fn root_transform(&self) -> Affine;

    /// Shift `mask` by the root transform, like the geometry drawn inside filter layers.
    fn shift_mask(&self, mask: Option<OwnedMask>) -> Option<OwnedMask> {
        let shift = self.root_transform().translation();
        mask.map(|mask| OwnedMask {
            x: mask.x.saturating_add(shift.x as i32),
            y: mask.y.saturating_add(shift.y as i32),
            ..mask
        })
    }
}

fn rasterize_scene<S: Simd, F: FineKernel<S>, const PARALLEL: bool>(
    recorder: &CommandRecorder<RecordedFill>,
    bucketer: &mut CommandBucketer,
    strips: &[StripStorage],
    alpha_buffers: &[&[u8]],
    target: PixmapMut<'_>,
    scene_width: u16,
    scene_height: u16,
    settings: RasterizerSettings,
    encoded_paints: &[EncodedPaint],
    image_resolver: &dyn ImageResolver,
    rasterize_target: impl Fn(
        &CommandBucketer,
        FineResources<'_>,
        &mut Regions<'_>,
        TargetInit<PremulColor>,
        bool,
    ) + Sync,
) {
    let bucket_and_rasterize = |bucketer: &mut CommandBucketer,
                                cmds: &[Node],
                                viewport: RectU16,
                                filter_ctx: &FilterContext<'_>,
                                mut target: PixmapMut<'_>,
                                params: FineRenderParams,
                                target_init,
                                root_is_blend_target| {
        bucketer.reset(viewport);
        bucketer.bucket_commands(
            cmds,
            &recorder.draws,
            &recorder.layers,
            strips,
            encoded_paints,
            filter_ctx,
        );

        let resources = FineResources {
            alpha_buffers,
            encoded_paints,
            filter_paints: &bucketer.filter_paints,
            image_resolver,
        };
        let mut regions = Regions::new(
            &mut target,
            params.scene_size,
            params.target_offset,
            bucketer.rows().len(),
        );
        rasterize_target(
            bucketer,
            resources,
            &mut regions,
            target_init,
            root_is_blend_target,
        );
    };

    let render_filter = |id: u32,
                         filter_ctx: &mut FilterContext<'_>,
                         bucketer: &mut CommandBucketer,
                         scratch: &mut ScratchBuffer| {
        let RecordedLayerKind::Filter {
            filter_data: filter_plan,
            placement,
        } = &recorder.layers[id as usize].kind
        else {
            unreachable!("filter_layers only contains filter layers");
        };
        let pixmap_bbox = placement.pixmap_bbox();
        if pixmap_bbox.is_empty() {
            return;
        }

        let width = pixmap_bbox.width();
        let height = pixmap_bbox.height();
        // TODO: See https://github.com/linebender/vello/pull/1701#discussion_r3400709986, explore
        // using pools for more resources.
        let mut pixmap = Pixmap::new(width, height);
        let params = FineRenderParams {
            scene_size: (width, height),
            target_offset: (0, 0),
        };

        bucket_and_rasterize(
            bucketer,
            &recorder.layers[id as usize].nodes,
            pixmap_bbox,
            filter_ctx,
            (&mut pixmap).into(),
            params,
            TargetInit::Clear(PremulColor::from_alpha_color(AlphaColor::TRANSPARENT)),
            false,
        );

        F::filter_layer(
            &mut pixmap,
            &filter_plan.filter,
            scratch,
            filter_plan.transform,
        );

        // Save the filtered pixmap to disk for debugging.
        // #[cfg(all(debug_assertions, feature = "std", feature = "png"))]
        // save_filtered_layer_debug(&pixmap, id);

        filter_ctx.set_layer(id as usize, pixmap);
    };

    let mut slots = if recorder.filter_layers.is_empty() {
        alloc::vec::Vec::new()
    } else {
        alloc::vec![None; recorder.layers.len()]
    };
    let mut scratch = ScratchBuffer::new();
    scratch.parallel = PARALLEL;
    match PARALLEL {
        #[cfg(feature = "multithreading")]
        true if recorder.filter_layers.len() > 1 && rayon::current_num_threads() > 1 => {
            for_each_filter_group(
                &recorder.filter_layers,
                &recorder.layers,
                recorder.max_layer_depth,
                |group| {
                    let mut ctx = FilterContext::new(&mut slots);
                    if let &[id] = group {
                        render_filter(id, &mut ctx, bucketer, &mut scratch);
                    } else {
                        render_filter_layers_parallel(group, ctx, render_filter);
                    }
                },
            );
        }
        _ => {
            let mut ctx = FilterContext::new(&mut slots);
            // Filters are recorded on push, so children follow their parents.
            for &id in recorder.filter_layers.iter().rev() {
                render_filter(id, &mut ctx, bucketer, &mut scratch);
            }
        }
    }

    let target_init = settings.target_init.map(PremulColor::from_alpha_color);
    let params = FineRenderParams {
        scene_size: (scene_width, scene_height),
        target_offset: settings.offset,
    };

    bucket_and_rasterize(
        bucketer,
        &recorder.nodes,
        RectU16::new(0, 0, scene_width, scene_height),
        &FilterContext::new(&mut slots),
        target,
        params,
        target_init,
        recorder.root_is_blend_target,
    );
}

#[cfg(feature = "multithreading")]
fn render_filter_layers_parallel(
    ids: &[u32],
    ctx: FilterContext<'_>,
    render: impl Fn(u32, &mut FilterContext<'_>, &mut CommandBucketer, &mut ScratchBuffer) + Sync + Send,
) {
    use rayon::prelude::*;

    // IDs are assigned in preorder and grouping is stable. At a fixed depth,
    // every descendant precedes the next ID in the group, even across regular
    // layers. Splitting there keeps each output with all the inputs it reads.
    rayon::iter::split((ids, ctx), |(ids, ctx)| {
        if ids.len() <= 1 {
            return ((ids, ctx), None);
        }
        let (left, right) = ids.split_at(ids.len() / 2);
        let (a, b) = ctx.split_at(right[0] as usize);
        ((left, a), Some((right, b)))
    })
    .for_each_init(
        || {
            let mut scratch = ScratchBuffer::new();
            scratch.parallel = true;
            (CommandBucketer::from_wh(0, 0), scratch)
        },
        |(bucketer, scratch), (ids, mut ctx)| {
            for &id in ids {
                render(id, &mut ctx, bucketer, scratch);
            }
        },
    );
}

// Only reorder offscreen work. Compositing still follows the recorded nodes.
#[cfg(feature = "multithreading")]
fn for_each_filter_group(
    ids: &[u32],
    layers: &[vello_common::record::RecordedLayer],
    max_depth: usize,
    mut visit: impl FnMut(&[u32]),
) {
    let layer = |&id: &u32| &layers[id as usize];
    let mut previous = 0;
    if ids.iter().all(|id| {
        let current = layer(id);
        let ordered = current.depth >= previous;
        previous = current.depth;
        ordered && !current.bbox.is_empty()
    }) {
        for group in ids.chunk_by(|a, b| layer(a).depth == layer(b).depth).rev() {
            visit(group);
        }
        return;
    }

    let visible = || ids.iter().filter(|id| !layer(id).bbox.is_empty());
    let mut offsets = alloc::vec![0_usize; max_depth + 1];
    for id in visible() {
        offsets[layer(id).depth] += 1;
    }
    let mut end = 0;
    for count in &mut offsets {
        end += *count;
        *count = end;
    }
    if end == 0 {
        return;
    }

    // Filling backwards turns each exclusive end into the start of its group.
    let mut sorted = alloc::vec![0; end];
    for id in visible().rev() {
        let offset = &mut offsets[layer(id).depth];
        *offset -= 1;
        sorted[*offset] = *id;
    }
    for start in offsets.into_iter().rev() {
        if start < end {
            visit(&sorted[start..end]);
            end = start;
        }
    }
}

/// Saves a filtered pixmap to disk for debugging purposes.
/// Only available in debug builds with `std` and `png` features enabled.
#[allow(
    dead_code,
    reason = "useful debug utility, can be enabled by uncommenting the call site"
)]
#[cfg(all(debug_assertions, feature = "std", feature = "png"))]
fn save_filtered_layer_debug(pixmap: &Pixmap, layer_id: usize) {
    use std::path::PathBuf;

    let diffs_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../vello_tests/diffs");
    let _ = std::fs::create_dir_all(&diffs_path);
    let filename = diffs_path.join(alloc::format!("filtered_layer_{layer_id}.png"));

    if let Ok(png_data) = pixmap.clone().into_png() {
        let _ = std::fs::write(&filename, &png_data);
    }
}

#[cfg(all(test, feature = "multithreading"))]
mod tests {
    use super::*;
    use vello_common::filter_effects::{Filter, FilterPrimitive};
    use vello_common::record::LayerProps;

    #[test]
    fn filter_groups_skip_empty_layers_and_depths() {
        let mut recorder = CommandRecorder::<RecordedFill>::new(32, 32);
        for _ in 0..4 {
            recorder.push_layer(
                LayerProps {
                    blend_mode: BlendMode::default(),
                    opacity: 1.0,
                    mask: None,
                    clip_path: None,
                },
                None,
            );
        }
        for _ in 0..4 {
            recorder.pop_layer();
        }
        let mut groups = alloc::vec::Vec::new();
        let mut collect = |layers: &[vello_common::record::RecordedLayer]| {
            for_each_filter_group(&[0, 1, 2, 3], layers, 4, |group| {
                groups.push(group.to_vec());
            });
        };
        collect(&recorder.layers);
        recorder.layers[0].bbox = RectU16::new(0, 0, 1, 1);
        recorder.layers[3].bbox = RectU16::new(0, 0, 1, 1);
        collect(&recorder.layers);
        assert_eq!(groups, [[3], [0]]);
    }

    #[test]
    fn nested_filters_are_ready_before_their_parents() {
        let mut recorder = CommandRecorder::<RecordedFill>::new(32, 32);
        let props = || LayerProps {
            blend_mode: BlendMode::default(),
            opacity: 1.0,
            mask: None,
            clip_path: None,
        };
        let filter = || {
            FilterData::new(
                Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 }),
                Affine::IDENTITY,
            )
        };
        for _ in 0..8 {
            recorder.push_layer(props(), Some(filter()));
            recorder.push_layer(props(), None);
            recorder.push_layer(props(), Some(filter()));
            recorder.pop_layer();
            recorder.pop_layer();
            recorder.pop_layer();
        }
        for layer in &mut recorder.layers {
            layer.bbox = RectU16::new(0, 0, 1, 1);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let mut slots = alloc::vec![None; recorder.layers.len()];
            for_each_filter_group(
                &recorder.filter_layers,
                &recorder.layers,
                recorder.max_layer_depth,
                |group| {
                    render_filter_layers_parallel(
                        group,
                        FilterContext::new(&mut slots),
                        |id, ctx, _, _| {
                            if id % 3 == 0 {
                                assert_eq!(
                                    ctx.filter_layer(id as usize + 2).unwrap().width(),
                                    id as u16 + 3
                                );
                            }
                            assert!(ctx.filter_layer(id as usize).is_none());
                            ctx.set_layer(id as usize, Pixmap::new(id as u16 + 1, 1));
                        },
                    );
                },
            );
            let ctx = FilterContext::new(&mut slots);
            for id in 0..24 {
                assert_eq!(
                    ctx.filter_layer(id).map(|p| p.width()),
                    (id % 3 != 1).then_some(id as u16 + 1)
                );
            }
        });
    }
}
