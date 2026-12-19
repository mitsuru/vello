// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Filter effects implementation for `vello_cpu`.
//!
//! This module provides CPU-based implementations of SVG filter effects,
//! supporting both low-precision (u8) and high-precision (f32) rendering paths.
//! Filters are applied to rendered layer pixmaps and may use scratch storage for
//! intermediate buffers.

pub(crate) mod context;
mod drop_shadow;
mod flood;
mod gaussian_blur;
mod offset;
mod shift;

use context::ScratchBuffer;
use vello_common::filter::PreparedFilter;
use vello_common::filter_effects::Filter;
use vello_common::kurbo::Affine;
use vello_common::peniko::color::PremulRgba8;
use vello_common::pixmap::Pixmap;

/// Trait for filter effects that can be applied to layers.
///
/// Each filter implements this trait with both u8 and f32 variants
/// to support different rendering backends and precision requirements.
/// The low-precision path (`execute_lowp`) uses 8-bit color channels for
/// better performance, while the high-precision path (`execute_highp`)
/// uses 32-bit floating-point for higher quality at the cost of speed.
pub(crate) trait FilterEffect {
    /// Apply the low-precision (u8) version of the filter.
    ///
    /// # Arguments
    /// * `pixmap` - The target pixmap containing rendering metadata
    /// * `filter_scratch` - Reusable scratch storage for intermediate buffers
    fn execute_lowp(&self, pixmap: &mut Pixmap, filter_scratch: &mut ScratchBuffer);

    /// Apply the high-precision (f32) version of the filter.
    ///
    /// # Arguments
    /// * `pixmap` - The target pixmap containing rendering metadata
    /// * `filter_scratch` - Reusable scratch storage for intermediate buffers
    fn execute_highp(&self, pixmap: &mut Pixmap, filter_scratch: &mut ScratchBuffer);
}

/// Apply the low-precision (u8) version of a filter effect to a layer.
///
/// This function dispatches filter primitives from a filter graph to their
/// corresponding CPU implementations using 8-bit color channels.
///
/// # Arguments
/// * `filter` - The filter containing the graph of primitives to apply
/// * `pixmap` - The target pixmap containing rendering metadata
/// * `filter_scratch` - Reusable scratch storage for intermediate buffers
/// * `transform` - The transformation matrix to extract scale from for filter parameters
pub(crate) fn filter_lowp(
    filter: &Filter,
    pixmap: &mut Pixmap,
    filter_scratch: &mut ScratchBuffer,
    transform: Affine,
) {
    for prepared in PreparedFilter::chain(filter, &transform) {
        match prepared {
            PreparedFilter::Flood(flood) => {
                flood.execute_lowp(pixmap, filter_scratch);
            }
            PreparedFilter::GaussianBlur(blur) => {
                blur.execute_lowp(pixmap, filter_scratch);
            }
            PreparedFilter::Offset(offset) => {
                offset.execute_lowp(pixmap, filter_scratch);
            }
            PreparedFilter::DropShadow(drop_shadow) => {
                drop_shadow.execute_lowp(pixmap, filter_scratch);
            }
        }
    }
}

/// Apply the high-precision (f32) version of a filter effect to a layer.
///
/// This function dispatches filter primitives from a filter graph to their
/// corresponding CPU implementations using 32-bit floating-point color channels.
///
/// # Arguments
/// * `filter` - The filter containing the graph of primitives to apply
/// * `pixmap` - The target pixmap containing rendering metadata
/// * `filter_scratch` - Reusable scratch storage for intermediate buffers
/// * `transform` - The transformation matrix to extract scale from for filter parameters
pub(crate) fn filter_highp(
    filter: &Filter,
    pixmap: &mut Pixmap,
    filter_scratch: &mut ScratchBuffer,
    transform: Affine,
) {
    for prepared in PreparedFilter::chain(filter, &transform) {
        match prepared {
            PreparedFilter::Flood(flood) => {
                flood.execute_highp(pixmap, filter_scratch);
            }
            PreparedFilter::GaussianBlur(blur) => {
                blur.execute_highp(pixmap, filter_scratch);
            }
            PreparedFilter::Offset(offset) => {
                offset.execute_highp(pixmap, filter_scratch);
            }
            PreparedFilter::DropShadow(drop_shadow) => {
                drop_shadow.execute_highp(pixmap, filter_scratch);
            }
        }
    }
}

const MIN_PARALLEL_PIXELS: usize = 1024;

/// Only the logical rectangle is active after decimation. The reusable scratch
/// pixmap may have a larger row stride than the layer being filtered.
fn for_each_row(
    dst: &mut Pixmap,
    width: u16,
    height: u16,
    parallel: bool,
    f: impl Fn(u16, &mut [PremulRgba8]) + Send + Sync,
) {
    if width == 0 || height == 0 {
        return;
    }
    let stride = usize::from(dst.width());
    let pixels = &mut dst.data_mut()[..stride * usize::from(height)];
    let parallel = parallel && usize::from(width) * usize::from(height) >= MIN_PARALLEL_PIXELS;
    for_each_chunk(pixels, stride, parallel, |y, row| {
        f(y as u16, &mut row[..usize::from(width)]);
    });
}

fn for_each_chunk(
    pixels: &mut [PremulRgba8],
    chunk_size: usize,
    parallel: bool,
    f: impl Fn(usize, &mut [PremulRgba8]) + Send + Sync,
) {
    let chunk = |(i, pixels): (usize, &mut [PremulRgba8])| f(i, pixels);
    #[cfg(feature = "multithreading")]
    if parallel && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        pixels
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(chunk);
        return;
    }
    #[cfg(not(feature = "multithreading"))]
    let _ = parallel;
    pixels.chunks_mut(chunk_size).enumerate().for_each(chunk);
}
