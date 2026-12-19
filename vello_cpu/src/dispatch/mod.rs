// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(feature = "multithreading")]
pub(crate) mod multi_threaded;
pub(crate) mod single_threaded;

use crate::RasterizerSettings;
use crate::coarse::CommandBucketer;
use crate::filter::context::FilterContext;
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
use vello_common::strip::Strip;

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
    strips: &[Strip],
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
    ),
) {
    let mut bucket_and_rasterize = |cmds: &[Node],
                                    viewport: RectU16,
                                    filter_ctx: &FilterContext,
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

    // TODO: Reuse across frames so that pixmaps can be reused.
    let mut filter_ctx = if recorder.filter_layers.is_empty() {
        FilterContext::default()
    } else {
        FilterContext::new(recorder.layers.len())
    };
    filter_ctx.scratch().parallel = PARALLEL;
    // We record filter layers upon "push", so nested filter layers get added after their
    // parents. Subsequent sibling filter layers also get added after the previous layer they
    // are composited into. Therefore, iterating in reverse order is enough to ensure that all
    // dependencies have been rendered before they are invoked.
    for id in recorder.filter_layers.iter().rev().copied() {
        let RecordedLayerKind::Filter {
            filter_data: filter_plan,
            placement,
        } = &recorder.layers[id as usize].kind
        else {
            unreachable!("filter_layers only contains filter layers");
        };
        let pixmap_bbox = placement.pixmap_bbox();
        if pixmap_bbox.is_empty() {
            continue;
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
            &recorder.layers[id as usize].nodes,
            pixmap_bbox,
            &filter_ctx,
            (&mut pixmap).into(),
            params,
            TargetInit::Clear(PremulColor::from_alpha_color(AlphaColor::TRANSPARENT)),
            false,
        );

        F::filter_layer(
            &mut pixmap,
            &filter_plan.filter,
            filter_ctx.scratch(),
            filter_plan.transform,
        );

        // Save the filtered pixmap to disk for debugging.
        // #[cfg(all(debug_assertions, feature = "std", feature = "png"))]
        // save_filtered_layer_debug(&pixmap, id);

        filter_ctx.set_layer(id as usize, pixmap);
    }

    let target_init = settings.target_init.map(PremulColor::from_alpha_color);
    let params = FineRenderParams {
        scene_size: (scene_width, scene_height),
        target_offset: settings.offset,
    };

    bucket_and_rasterize(
        &recorder.nodes,
        RectU16::new(0, 0, scene_width, scene_height),
        &filter_ctx,
        target,
        params,
        target_init,
        recorder.root_is_blend_target,
    );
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
