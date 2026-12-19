// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use alloc::sync::Arc;
use vello_common::pixmap::Pixmap;

#[derive(Debug)]
pub(crate) struct FilterContext<'a> {
    first: usize,
    layers: &'a mut [Option<Arc<Pixmap>>],
}

impl<'a> FilterContext<'a> {
    pub(crate) fn new(layers: &'a mut [Option<Arc<Pixmap>>]) -> Self {
        Self { first: 0, layers }
    }

    #[cfg(feature = "multithreading")]
    pub(crate) fn split_at(self, id: usize) -> (Self, Self) {
        let (left, right) = self.layers.split_at_mut(id - self.first);
        (
            Self {
                first: self.first,
                layers: left,
            },
            Self {
                first: id,
                layers: right,
            },
        )
    }

    pub(crate) fn set_layer(&mut self, id: usize, pixmap: Pixmap) {
        self.layers[id - self.first] = Some(Arc::new(pixmap));
    }

    pub(crate) fn filter_layer(&self, id: usize) -> Option<Arc<Pixmap>> {
        self.layers[id - self.first].clone()
    }
}

#[derive(Debug, Default)]
pub(crate) struct ScratchBuffer {
    /// Only enabled inside the multi-threaded dispatcher's Rayon pool.
    pub(crate) parallel: bool,
    scratch_buffer: Option<Pixmap>,
}

impl ScratchBuffer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get_scratch_buffer(&mut self, width: u16, height: u16) -> &mut Pixmap {
        match &mut self.scratch_buffer {
            None => {
                self.scratch_buffer = Some(Pixmap::new(width, height));
            }
            Some(buf) if buf.width() < width || buf.height() < height => {
                buf.resize(width, height);
            }
            Some(_) => {}
        }

        self.scratch_buffer.as_mut().unwrap()
    }
}
